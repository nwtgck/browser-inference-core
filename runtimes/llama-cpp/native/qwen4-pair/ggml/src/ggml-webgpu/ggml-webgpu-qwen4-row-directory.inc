#include "ggml-webgpu-qwen4-row-directory-wgsl.inc"

#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
#include <emscripten.h>

EM_JS(void, bicore_profile_ple_upload, (int event, double bytes), {
    const host = Module['hostGpuBufferOwnershipObserver'];
    if (host && typeof host['pleUpload'] === 'function') {
        try { host['pleUpload']({ event, bytes }); } catch {}
    }
});

// Private diagnostics protocol. Only byte counts and fixed event IDs cross
// into the host; scope and drain operations retain their existing ordering.
enum class ggml_webgpu_ple_profile_event {
    begin = 0, allocate = 1, allocate_failure = 2, allocate_oom = 3,
    staging = 4, staging_oom = 5, read = 6, read_failure = 7,
    write = 8, drain_start = 9, drain_end = 10, drain_failure = 11,
    completed_window = 12, rejected_window = 13, uploaded = 14,
    cancelled = 15, upload_cleanup = 16, committed = 17, device_limits = 18,
    upload_oom = 19, unsupported = 20,
    commit_start = 21, commit_failure = 22, commit_oom = 23,
};
#define GGML_WEBGPU_PLE_TRACE(event, bytes) \
    bicore_profile_ple_upload(static_cast<int>(ggml_webgpu_ple_profile_event::event), double(bytes))

struct ggml_webgpu_profile_ple_cleanup {
    ~ggml_webgpu_profile_ple_cleanup() {
        GGML_WEBGPU_PLE_TRACE(upload_cleanup, 0);
    }
};

template<class Attempt>
static bool ggml_webgpu_profile_ple_scope_oom(const Attempt & attempt) {
    return std::any_of(attempt.scopes.begin(), attempt.scopes.end(), [](const auto & scope) {
        return scope && scope->done.load(std::memory_order_acquire) &&
               scope->status == wgpu::PopErrorScopeStatus::Success && scope->error == wgpu::ErrorType::OutOfMemory;
    });
}

struct ggml_webgpu_profile_ple_commit {
    bool pending;
    explicit ggml_webgpu_profile_ple_commit(bool active) : pending(active) {
        if (pending) {
            GGML_WEBGPU_PLE_TRACE(commit_start, 0);
        }
    }
    ~ggml_webgpu_profile_ple_commit() {
        if (pending) {
            GGML_WEBGPU_PLE_TRACE(commit_failure, 0);
        }
    }
};
#else
#define GGML_WEBGPU_PLE_TRACE(event, bytes) ((void) 0)
#endif

static uint32_t ggml_webgpu_qwen4_packed_ple_row_bytes(ggml_webgpu_qwen4_ple_storage storage) {
    using type = ggml_webgpu_qwen4_ple_storage;
    switch (storage) {
        case type::q5_0_128: return GGML_WEBGPU_QWEN4_PLE_Q5_0_ROW_BYTES;
        case type::q8_0_128: return GGML_WEBGPU_QWEN4_PLE_Q8_0_ROW_BYTES;
        case type::iq4_nl_128: return GGML_WEBGPU_QWEN4_PLE_IQ4_NL_ROW_BYTES;
        case type::f32: return 0;
    }
    return 0;
}

static ggml_webgpu_qwen4_ple_upload ggml_webgpu_qwen4_upload_ple(
        ggml_webgpu_qwen4_exact_result * state, const void * owner, const ggml_webgpu_qwen4_row_config & config,
        ggml_webgpu_qwen4_ple_storage storage, const ggml_webgpu_qwen4_ple_source & source) {
    using setup = ggml_webgpu_qwen4_ple_setup;
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
    const ggml_webgpu_profile_ple_cleanup trace_cleanup;
    uint64_t trace_window_bytes = 0;
    GGML_WEBGPU_PLE_TRACE(begin, 0);
#endif
    constexpr uint64_t model_budget = 24ull * 1024 * 1024 * 1024;
    constexpr uint64_t upload_chunk = 4 * 1024 * 1024;
    constexpr uint64_t upload_window = 64 * 1024 * 1024;
    const uint64_t row_bytes = ggml_webgpu_qwen4_packed_ple_row_bytes(storage);
    if (!state || !source.read || !config.physical_ple_rows || config.ple_words != 128 || !row_bytes) {
        GGML_WEBGPU_PLE_TRACE(unsupported, 0);
        return {setup::unsupported, {}};
    }
    auto & global = *state->context->global_ctx;
    if (!state->matches(owner)) {
        GGML_WEBGPU_PLE_TRACE(unsupported, 0);
        return {setup::upload_failure, {}};
    }

    using format = ggml_webgpu_qwen4_embedding_format;
    const auto & embedding = source.embedding;
    const bool full = embedding.format != format::none;
    if (full) {
        const auto type = embedding.format == format::q4_k ? GGML_TYPE_Q4_K
                        : embedding.format == format::q8_0 ? GGML_TYPE_Q8_0
                        : embedding.format == format::bf16 ? GGML_TYPE_BF16
                                                            : GGML_TYPE_COUNT;
        if (type == GGML_TYPE_COUNT || !embedding.data || !embedding.bytes || !config.embedding_words ||
            config.embedding_words % ggml_blck_size(type) != 0) {
            GGML_WEBGPU_PLE_TRACE(unsupported, 0);
            return {setup::unsupported, {}};
        }
        const uint64_t embedding_row_bytes = ggml_row_size(type, config.embedding_words);
        if (!embedding_row_bytes || embedding_row_bytes % 4 || embedding.bytes % embedding_row_bytes ||
            embedding.bytes / embedding_row_bytes != state->vocabulary) {
            GGML_WEBGPU_PLE_TRACE(unsupported, 0);
            return {setup::unsupported, {}};
        }
    } else if (embedding.data || embedding.bytes) {
        GGML_WEBGPU_PLE_TRACE(unsupported, 0);
        return {setup::unsupported, {}};
    }

    const auto & limits = global.capabilities.limits;
    const uint64_t byte_limit = std::min<uint64_t>({limits.maxStorageBufferBindingSize, limits.maxBufferSize, UINT32_MAX});
    const uint64_t rows = config.physical_ple_rows;
    const uint64_t rows_per_shard = std::min(rows, byte_limit / row_bytes);
    const uint64_t bytes = rows * row_bytes;
    if (!rows_per_shard || bytes > model_budget) {
        GGML_WEBGPU_PLE_TRACE(device_limits, bytes + embedding.bytes);
        return {setup::device_limits, {}};
    }
    const uint64_t shard_count = (rows + rows_per_shard - 1) / rows_per_shard;
    const uint64_t tail_bytes = (rows - (shard_count - 1) * rows_per_shard) * row_bytes;
    if (shard_count > qwen4_provider_window::max_ple_shards ||
        limits.maxStorageBuffersPerShaderStage < (full ? 4 : 6) + shard_count ||
        limits.maxBindingsPerBindGroup < 7 + shard_count ||
        embedding.bytes > std::min(byte_limit - tail_bytes, model_budget - bytes)) {
        GGML_WEBGPU_PLE_TRACE(device_limits, bytes + embedding.bytes);
        return {setup::device_limits, {}};
    }

    const auto cancelled = [&] { return source.abort && source.abort(source.abort_data); };
    if (cancelled()) {
        GGML_WEBGPU_PLE_TRACE(cancelled, 0);
        return {setup::cancelled, {}};
    }

    // These immutable weights have no GPU producer. Check allocations before
    // staging any bytes, and bound the pending uploads independently of shard size.
    GGML_WEBGPU_PLE_TRACE(allocate, bytes + embedding.bytes);
    auto allocation = ggml_webgpu_checked_create(global, [&]() -> std::shared_ptr<ggml_webgpu_qwen4_resident_ple> {
        auto resident = std::make_shared<ggml_webgpu_qwen4_resident_ple>();
        resident->device = global.device;
        resident->epoch = state->device_epoch;
        resident->rows = uint32_t(rows);
        resident->rows_per_shard = uint32_t(rows_per_shard);
        resident->shard_count = uint32_t(shard_count);
        resident->storage = storage;
        resident->embedding_format = embedding.format;
        resident->embedding_base_words = full ? uint32_t(tail_bytes / 4) : 0;
        resident->embedding_bytes = embedding.bytes;
        for (uint64_t i = 0; i < shard_count; ++i) {
            const uint64_t count = std::min(rows_per_shard, rows - i * rows_per_shard);
            const uint64_t allocation_bytes = count * row_bytes + (i + 1 == shard_count ? embedding.bytes : 0);
            auto & buffer = resident->buffers[i];
            ggml_webgpu_create_buffer(global.device, buffer, allocation_bytes,
                                      wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst, "qwen4 resident PLE");
            if (!buffer) {
                return {};
            }
        }
        return resident;
    });
    if (allocation.host_exception || allocation.outcome != ggml_webgpu_optional::Outcome::ready ||
        !allocation.pipeline || !state->matches(owner)) {
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
        if (ggml_webgpu_profile_ple_scope_oom(allocation)) {
            GGML_WEBGPU_PLE_TRACE(allocate_oom, bytes + embedding.bytes);
        } else {
            GGML_WEBGPU_PLE_TRACE(allocate_failure, bytes + embedding.bytes);
        }
#endif
        return {setup::upload_failure, {}};
    }

    const uint64_t chunk_rows = std::min(rows, upload_chunk / row_bytes);
    const uint64_t window_rows = upload_window / row_bytes;
    std::vector<uint8_t> staging;
    try {
        staging.resize(chunk_rows * row_bytes);
        GGML_WEBGPU_PLE_TRACE(staging, staging.capacity());
    } catch (const std::bad_alloc &) {
        GGML_WEBGPU_PLE_TRACE(staging_oom, chunk_rows * row_bytes);
        return {setup::upload_failure, {}};
    }
    const auto upload = [&](auto write) {
        bool queued = false;
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
        trace_window_bytes = 0;
#endif
        const auto writes = ggml_webgpu_checked_create(global, [&]() { return write(queued); });
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
        if (queued) {
            GGML_WEBGPU_PLE_TRACE(write, trace_window_bytes);
            GGML_WEBGPU_PLE_TRACE(drain_start, trace_window_bytes);
        }
#endif
        const bool drained = !queued || ggml_webgpu_drain_context_storage(ggml_backend_get_device(state->producer));
        const bool accepted = !writes.host_exception && writes.outcome == ggml_webgpu_optional::Outcome::ready &&
                              writes.pipeline && drained && state->matches(owner);
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
        if (queued) {
            if (drained) {
                GGML_WEBGPU_PLE_TRACE(drain_end, trace_window_bytes);
            } else {
                GGML_WEBGPU_PLE_TRACE(drain_failure, trace_window_bytes);
            }
        }
        if (accepted) {
            GGML_WEBGPU_PLE_TRACE(completed_window, trace_window_bytes);
        } else if (ggml_webgpu_profile_ple_scope_oom(writes)) {
            GGML_WEBGPU_PLE_TRACE(upload_oom, trace_window_bytes);
        } else {
            GGML_WEBGPU_PLE_TRACE(rejected_window, trace_window_bytes);
        }
#endif
        return accepted;
    };
    for (uint64_t first = 0; first < rows;) {
        if (cancelled()) {
            GGML_WEBGPU_PLE_TRACE(cancelled, 0);
            return {setup::cancelled, {}};
        }
        if (!upload([&](bool & queued) {
            const uint64_t last = std::min(rows, first + window_rows);
            while (first < last) {
                const uint64_t shard = first / rows_per_shard;
                const uint64_t local = first % rows_per_shard;
                const uint64_t count = std::min({chunk_rows, last - first, rows_per_shard - local});
                const size_t length = size_t(count * row_bytes);
                if (!source.read(source.user, uint32_t(first), staging.data(), length)) {
                    GGML_WEBGPU_PLE_TRACE(read_failure, length);
                    return false;
                }
                GGML_WEBGPU_PLE_TRACE(read, length);
                queued = true;
                global.queue.WriteBuffer(allocation.pipeline->buffers[shard], local * row_bytes, staging.data(), length);
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
                trace_window_bytes += length;
#endif
                first += count;
            }
            return true;
        })) {
            return {setup::upload_failure, {}};
        }
    }
    // Borrow immutable model-owned bytes for the tail, without copying them
    // through the file-backed staging buffer or holding extra queued windows.
    for (uint64_t offset = 0; offset < embedding.bytes;) {
        if (cancelled()) {
            GGML_WEBGPU_PLE_TRACE(cancelled, 0);
            return {setup::cancelled, {}};
        }
        if (!upload([&](bool & queued) {
            const uint64_t end = std::min(embedding.bytes, offset + upload_window);
            while (offset < end) {
                const size_t length = size_t(std::min(upload_chunk, end - offset));
                queued = true;
                global.queue.WriteBuffer(allocation.pipeline->buffers[shard_count - 1], tail_bytes + offset,
                                         embedding.data + offset, length);
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
                trace_window_bytes += length;
#endif
                offset += length;
            }
            return true;
        })) {
            return {setup::upload_failure, {}};
        }
    }
    if (cancelled()) {
        GGML_WEBGPU_PLE_TRACE(cancelled, 0);
        return {setup::cancelled, {}};
    }
    GGML_WEBGPU_PLE_TRACE(uploaded, bytes + embedding.bytes);
    return {setup::ready, std::move(allocation.pipeline), bytes, embedding.bytes};
}

static bool ggml_webgpu_qwen4_configure_rows(ggml_webgpu_qwen4_exact_result * state, const void * owner,
                                             const ggml_webgpu_qwen4_row_config & config,
                                             const std::shared_ptr<const ggml_webgpu_qwen4_resident_ple> & resident,
                                             ggml_abort_callback abort, void * abort_data, uint64_t & embedding_bytes) {
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
    ggml_webgpu_profile_ple_commit trace_commit{bool(resident)};
#endif
    if (!state || !config.embedding_words || !config.ple_words || !config.heads_per_ngram ||
        config.heads_per_ngram > 8 || config.eos >= state->vocabulary || !config.physical_ple_rows) return false;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner) || state->rows) return false;
    using storage = ggml_webgpu_qwen4_ple_storage;
    if (resident && (resident->device.Get() != global.device.Get() || resident->epoch != state->device_epoch ||
                     resident->rows != config.physical_ple_rows)) {
        return false;
    }
    const auto row_storage = resident ? resident->storage : config.ple_storage;
    const bool full = resident && resident->embedding_bytes != 0;
    const uint32_t shard_count = resident ? resident->shard_count : 0;
    const bool q5_0 = row_storage == storage::q5_0_128;
    const uint32_t packed_row_bytes = ggml_webgpu_qwen4_packed_ple_row_bytes(row_storage);
    if (packed_row_bytes && config.ple_words != 128) return false;
    const uint32_t heads = 2 * config.heads_per_ngram;
    for (uint32_t i = 0; i < heads; ++i) {
        if (!config.modulus[i] || config.modulus[i] > 0x1000000 || config.offset[i] >= config.physical_ple_rows ||
            config.modulus[i] > config.physical_ple_rows - config.offset[i]) return false;
    }

    using cache_type = ggml_webgpu_qwen4_row_directory;
    const uint32_t embeddings = full ? 0u : (state->vocabulary <= 128 ?
        cache_type::embedding_slots_small : cache_type::embedding_slots);
    const uint32_t cached_ple = config.physical_ple_rows <= 512
                                   ? cache_type::ple_slots_small
                                   : (q5_0 ? cache_type::ple_slots_q5_0 : cache_type::ple_slots);
    const uint32_t ple = resident ? 0u : cached_ple;
    const uint32_t ple_payload_words = packed_row_bytes ? packed_row_bytes / 4 : config.ple_words;
    const uint64_t keys_bytes = full ? 0u :
        cache_type::directory_header + uint64_t(embeddings + ple) * cache_type::directory_entry;
    const uint64_t values_bytes = (uint64_t(embeddings) * config.embedding_words + uint64_t(ple) * ple_payload_words) * 4;
    const uint64_t total_bytes = keys_bytes + values_bytes + uint64_t(embeddings + ple) * sizeof(cache_type::row) +
                                 cache_type::uniform_bytes + (full ? 0u : cache_type::directory_entry);
    const auto & limits = global.capabilities.limits;
    const auto storage_limit = std::min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    if (total_bytes > cache_type::max_bytes || keys_bytes > storage_limit || values_bytes > storage_limit ||
        limits.maxBindingsPerBindGroup < 7 + shard_count ||
        limits.maxStorageBuffersPerShaderStage < (full ? 4 : 6) + shard_count ||
        limits.maxUniformBufferBindingSize < cache_type::uniform_bytes || limits.maxComputeWorkgroupSizeX < 64 ||
        limits.maxComputeInvocationsPerWorkgroup < 64) return false;

    auto attempt = ggml_webgpu_checked_create(global, [&]() -> std::unique_ptr<cache_type> {
        auto result = std::make_unique<cache_type>();
        result->config = config;
        result->resident = resident;
        result->vocabulary = state->vocabulary;
        result->embeddings = embeddings;
        result->ple = ple;
        result->ple_payload_words = ple_payload_words;
        result->rows.resize(embeddings + ple);
        std::vector<wgpu::ConstantEntry> constants{
            {{}, "heads", double(heads)},
            {{}, "heads_per_ngram", double(config.heads_per_ngram)},
            {{}, "embedding_words", double(config.embedding_words)},
            {{}, "ple_words", double(config.ple_words)},
            {{}, "ple_q5_0", q5_0 ? 1.0 : 0.0},
        };
        if (resident) {
            constants.push_back({{}, "ple_rows_per_shard", double(resident->rows_per_shard)});
            constants.push_back({{}, "ple_q8_0", row_storage == storage::q8_0_128 ? 1.0 : 0.0});
            constants.push_back({{}, "ple_iq4_nl", row_storage == storage::iq4_nl_128 ? 1.0 : 0.0});
        }
        if (full) {
            constants.push_back({{}, "embedding_format", double(resident->embedding_format)});
            constants.push_back({{}, "embedding_base_words", double(resident->embedding_base_words)});
            constants.push_back({{}, "resident_ple_rows", double(resident->rows)});
            constants.push_back({{}, "resident_generation", double(cache_type::generation)});
        }
        const auto shader = qwen4_row_directory_shader(shard_count, full);
        result->pipeline = ggml_webgpu_create_pipeline(global.device, shader.c_str(),
                                                      "qwen4 GPU row directory", constants).pipeline;
        const auto storage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        if (!full) {
            ggml_webgpu_create_buffer(global.device, result->directory, keys_bytes, storage, "qwen4 row keys");
            ggml_webgpu_create_buffer(global.device, result->payload, values_bytes, storage, "qwen4 row values");
            ggml_webgpu_create_buffer(global.device, result->key_upload, cache_type::directory_entry,
                                     wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst, "qwen4 row key upload");
            if (!result->directory || !result->payload || !result->key_upload) return nullptr;
        }
        ggml_webgpu_create_buffer(global.device, result->uniform, cache_type::uniform_bytes,
                                 wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "qwen4 row lookup parameters");
        if (!result->pipeline || !result->uniform) return nullptr;
        return result;
    });
    if (attempt.host_exception || attempt.outcome != ggml_webgpu_optional::Outcome::ready || !attempt.pipeline ||
        !state->matches(owner) || (resident && abort && abort(abort_data))) {
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
        if (trace_commit.pending && ggml_webgpu_profile_ple_scope_oom(attempt)) {
            GGML_WEBGPU_PLE_TRACE(commit_oom, 0);
            trace_commit.pending = false;
        }
#endif
        return false;
    }
    if (!full) {
        const std::array<uint32_t, 4> header{cache_type::generation, cache_type::generation, embeddings, ple};
        global.queue.WriteBuffer(attempt.pipeline->directory, 0, header.data(), sizeof(header));
    }
    state->rows = std::move(attempt.pipeline);
    embedding_bytes = full ? resident->embedding_bytes : 0;
#if defined(__EMSCRIPTEN__) && defined(GGML_WEBGPU_GPU_PROFILE)
    if (resident) {
        GGML_WEBGPU_PLE_TRACE(committed, resident->embedding_bytes);
        trace_commit.pending = false;
    }
#endif
    return true;
}
#undef GGML_WEBGPU_PLE_TRACE

template<class Upload>
static bool ggml_webgpu_qwen4_refill_row(ggml_webgpu_qwen4_row_directory & cache, wgpu::Queue & queue,
                                        bool ple, uint32_t key, bool refresh, Upload upload) {
    using cache_type = ggml_webgpu_qwen4_row_directory;
    uint32_t hash = (key ^ (key >> 16)) * 0x7feb352du;
    hash = (hash ^ (hash >> 15)) * 0x846ca68bu;
    hash ^= hash >> 16;
    const uint32_t first_slot = ple ? cache.embeddings : 0;
    const uint32_t slots = ple ? cache.ple : cache.embeddings;
    const uint32_t set = first_slot + (hash & (slots / 4 - 1)) * 4;
    uint32_t selected = set;
    for (uint32_t slot = set; slot < set + 4; ++slot) {
        if (cache.rows[slot].key == key) {
            selected = slot;
            break;
        }
        if (cache.rows[slot].last_fill < cache.rows[selected].last_fill) selected = slot;
    }
    auto & entry = cache.rows[selected];
    entry.last_fill = ++cache.clock;
    if (entry.key == key && !refresh) return true;
    const uint64_t words = (ple ? uint64_t(cache.embeddings) * cache.config.embedding_words : 0) +
                           uint64_t(selected - first_slot) * (ple ? cache.ple_payload_words : cache.config.embedding_words);
    const std::array<uint32_t, 3> metadata{key, cache_type::generation, cache_type::generation};
    const auto key_offset = cache_type::directory_header + uint64_t(selected) * cache_type::directory_entry;
    if (entry.key != UINT32_MAX) {
        const std::array<uint32_t, 3> empty{};
        queue.WriteBuffer(cache.directory, key_offset, empty.data(), sizeof(empty));
        entry.key = UINT32_MAX;
    }
    if (!upload(words * 4, key_offset, metadata)) return false;
    entry.key = key;
    return true;
}

static bool ggml_webgpu_qwen4_refill_rows(ggml_webgpu_qwen4_exact_result * state, const void * owner,
                                          const ggml_webgpu_qwen4_row_refill * refills, size_t count) {
    if (!state || (!refills && count)) return false;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner) || !state->rows) return false;
    auto & cache = *state->rows;
    if (!cache.embeddings) return true;
    for (size_t i = 0; i < count; ++i) {
        const auto & row = refills[i];
        if (row.ple && cache.resident) continue;
        const bool packed = row.ple && cache.config.ple_storage == ggml_webgpu_qwen4_ple_storage::q5_0_128;
        if (row.key >= (row.ple ? cache.config.physical_ple_rows : cache.vocabulary)) return false;
        if (packed ? (!row.packed || row.packed_bytes != cache.ple_payload_words * sizeof(uint32_t) || row.values || row.count)
                   : (!row.values || row.count != (row.ple ? cache.config.ple_words : cache.config.embedding_words) ||
                      row.packed || row.packed_bytes)) return false;
    }

    for (size_t i = 0; i < count; ++i) {
        const auto & row = refills[i];
        if (row.ple && cache.resident) continue;
        const void * values = row.packed ? static_cast<const void *>(row.packed) : row.values;
        const size_t bytes = row.packed ? row.packed_bytes : row.count * sizeof(float);
        ggml_webgpu_qwen4_refill_row(cache, global.queue, row.ple, row.key, false,
            [&](uint64_t offset, uint64_t key_offset, const std::array<uint32_t, 3> & metadata) {
                global.queue.WriteBuffer(cache.payload, offset, values, bytes);
                global.queue.WriteBuffer(cache.directory, key_offset, metadata.data(), sizeof(metadata));
                return true;
            });
    }
    return true;
}

static bool ggml_webgpu_qwen4_refill_embedding(ggml_webgpu_qwen4_exact_result * state, const void * owner,
                                               ggml_backend_t producer, uint32_t key, const ggml_tensor * embedding,
                                               bool refresh) {
    using namespace webgpu_checked_tensor_binding;
    if (!state || !producer || !embedding || embedding->type != GGML_TYPE_F32 ||
        !embedding->buffer || !embedding->data || !ggml_is_contiguous(embedding) || ggml_nrows(embedding) != 1) return false;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner) || !state->rows) return false;
    auto & cache = *state->rows;
    if (!cache.embeddings) return true;
    if (key >= cache.vocabulary || embedding->ne[0] != cache.config.embedding_words ||
        (cache.embedding_producer && cache.embedding_producer != producer)) return false;

    const bool host = ggml_backend_buffer_is_host(embedding->buffer);
    const auto device = ggml_backend_get_device(producer);
    if (host && (!device || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU)) return false;
    std::array<buffer_facts, 1> facts{};
    binding source;
    if (!host && (producer != state->producer || !get_binding(state->context, embedding, facts, source) ||
                  !(source.buffer.GetUsage() & wgpu::BufferUsage::CopySrc))) return false;
    const bool published = ggml_webgpu_qwen4_refill_row(
        cache, global.queue, false, key, refresh,
        [&](uint64_t offset, uint64_t key_offset, const std::array<uint32_t, 3> & metadata) {
            if (host) {
                global.queue.WriteBuffer(cache.payload, offset, embedding->data, ggml_nbytes(embedding));
                global.queue.WriteBuffer(cache.directory, key_offset, metadata.data(), sizeof(metadata));
                return true;
            }
            const auto encoder = global.device.CreateCommandEncoder();
            if (!encoder) return false;
            encoder.CopyBufferToBuffer(source.buffer, source.offset + uint64_t(source.element_offset) * 4,
                                       cache.payload, offset, ggml_nbytes(embedding));
            encoder.CopyBufferToBuffer(cache.key_upload, 0, cache.directory, key_offset, sizeof(metadata));
            const auto command = encoder.Finish();
            if (!command) return false;
            global.queue.WriteBuffer(cache.key_upload, 0, metadata.data(), sizeof(metadata));
            global.queue.Submit(1, &command);
            return true;
        });
    if (published) cache.embedding_producer = producer;
    return published;
}

static bool ggml_webgpu_qwen4_stage_rows(ggml_webgpu_qwen4_exact_result * state, ggml_backend_t consumer,
                                         const void * owner, uint64_t generation, uint32_t previous, uint32_t older,
                                         ggml_tensor * embedding, ggml_tensor * ple) {
    using namespace webgpu_checked_tensor_binding;
    using cache_type = ggml_webgpu_qwen4_row_directory;
    if (!state || consumer != state->producer) return false;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner) || !state->rows || state->backup_generation != generation ||
        state->staged_generation == generation) return false;
    const auto token = state->output.after_enqueue(state->version(generation));
    if (!token) return false;
    const auto & cache = *state->rows;
    const auto & config = cache.config;
    if (!embedding || !ple || embedding->type != GGML_TYPE_F32 || ple->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(embedding) || !ggml_is_contiguous(ple) ||
        embedding->ne[0] != config.embedding_words || ggml_nrows(embedding) != 1 ||
        ple->ne[0] != config.ple_words || ggml_nrows(ple) != 2 * config.heads_per_ngram) return false;
    std::array<buffer_facts, 2> facts{};
    binding dst_embedding, dst_ple;
    if (!get_binding(state->context, embedding, facts, dst_embedding) ||
        !get_binding(state->context, ple, facts, dst_ple) ||
        dst_embedding.buffer.Get() != dst_ple.buffer.Get() || bindings_overlap(dst_embedding, dst_ple)) return false;
    const uint64_t begin = std::min(dst_embedding.offset, dst_ple.offset);
    const uint64_t bytes = std::max(dst_embedding.offset + dst_embedding.size, dst_ple.offset + dst_ple.size) - begin;
    if (bytes > global.capabilities.limits.maxStorageBufferBindingSize || bytes > UINT32_MAX) return false;
    const auto word = [begin](const binding & range) { return uint32_t((range.offset - begin) / 4) + range.element_offset; };
    std::array<uint32_t, 52> params {
        token->tag, token->vocab, cache_type::generation, cache_type::generation,
        previous, older, config.eos, config.physical_ple_rows,
        word(dst_embedding), word(dst_ple), 1, 0,
    };
    for (size_t i = 0; i < 3; ++i) {
        params[12 + 2 * i] = uint32_t(config.multiplier[i]);
        params[13 + 2 * i] = uint32_t(config.multiplier[i] >> 32);
    }
    std::copy_n(config.offset, 16, params.begin() + 20);
    std::copy_n(config.modulus, 16, params.begin() + 36);
    const auto directory = cache.bindings();
    if (directory.aliases(dst_embedding.buffer)) return false;
    const auto entries = qwen4_provider_window::row_directory_entries(
        directory, {token->values, 0, 8}, {dst_embedding.buffer, begin, bytes}, {cache.uniform, 0, sizeof(params)},
        {state->scatter_header, 0, 16}, {state->progress, 0, 4});
    wgpu::BindGroupDescriptor desc;
    desc.layout = cache.pipeline.GetBindGroupLayout(0);
    desc.entryCount = entries.count;
    desc.entries = entries.entries.data();
    const auto bindings = global.device.CreateBindGroup(&desc);
    const auto commands = global.device.CreateCommandEncoder();
    if (!bindings || !commands) return false;
    global.queue.WriteBuffer(cache.uniform, 0, params.data(), sizeof(params));
    const auto pass = commands.BeginComputePass();
    if (!pass) return false;
    pass.SetPipeline(cache.pipeline);
    pass.SetBindGroup(0, bindings);
    pass.DispatchWorkgroups(1);
    pass.End();
    const auto command = commands.Finish();
    if (!command) return false;
    global.queue.Submit(1, &command);
    state->staged_generation = generation;
    return true;
}
