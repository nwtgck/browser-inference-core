#include "ggml-webgpu-qwen4-backend.hpp"

#ifdef GGML_WEBGPU_QWEN4_ROUTE

#include "ggml-impl.h"
#include "ggml-webgpu-qwen4-exact-output.hpp"
#include "ggml-webgpu-qwen4-shaders.h"
#include "ggml-webgpu-qwen4-window-provider.hpp"

#include <array>
#include <cctype>
#include <cstring>
#include <new>
#include <string>
#include <vector>

using webgpu_context = qwen4_webgpu_backend::context;

template<class Allocate>
static auto ggml_webgpu_checked_create(const qwen4_webgpu_backend::context_view & global, Allocate allocate) {
    return ggml_webgpu_checked_create(global.device, global.instance, global.optional_device->control, allocate, false);
}

namespace webgpu_checked_tensor_binding {
static bool get_binding(const webgpu_context & ctx, const ggml_tensor * tensor,
                        std::span<buffer_facts> facts, binding & result) {
    uint64_t bytes;
    return packed_bytes(tensor, bytes) && qwen4_webgpu_backend::get_binding_for_span(ctx, tensor, bytes, facts, result);
}

using qwen4_webgpu_backend::get_binding_for_span;
} // namespace webgpu_checked_tensor_binding

struct ggml_webgpu_qwen4_resident_ple {
    wgpu::Device device;
    uint64_t epoch = 0;
    uint32_t rows = 0, rows_per_shard = 0, shard_count = 0;
    ggml_webgpu_qwen4_ple_storage storage = ggml_webgpu_qwen4_ple_storage::f32;
    ggml_webgpu_qwen4_embedding_format embedding_format = ggml_webgpu_qwen4_embedding_format::none;
    uint32_t embedding_base_words = 0;
    uint64_t embedding_bytes = 0;
    std::array<wgpu::Buffer, qwen4_provider_window::max_ple_shards> buffers;

    ~ggml_webgpu_qwen4_resident_ple() {
        for (auto & buffer : buffers) {
            if (buffer) {
                buffer.Destroy();
            }
        }
    }
};

struct ggml_webgpu_qwen4_row_directory {
    struct row {
        uint32_t key = UINT32_MAX;
        uint64_t last_fill = 0;
    };

    static constexpr uint32_t embedding_slots = 512;
    static constexpr uint32_t ple_slots = 16384;
    static constexpr uint32_t ple_slots_q5_0 = 65536;
    static constexpr uint32_t embedding_slots_small = 2048;
    static constexpr uint32_t ple_slots_small = 4096;
    static constexpr uint32_t directory_header = 4 * sizeof(uint32_t);
    static constexpr uint32_t directory_entry = 3 * sizeof(uint32_t);
    static constexpr uint32_t uniform_bytes = 52 * sizeof(uint32_t);
    static constexpr uint32_t generation = 1;
    static constexpr size_t max_bytes = 16 * 1024 * 1024;

    ggml_webgpu_qwen4_row_config config{};
    uint32_t vocabulary = 0, embeddings = 0, ple = 0;
    uint32_t ple_payload_words = 0;
    uint64_t clock = 0;
    ggml_backend_t embedding_producer = nullptr;
    std::vector<row> rows;
    std::shared_ptr<const ggml_webgpu_qwen4_resident_ple> resident;
    wgpu::ComputePipeline pipeline;
    wgpu::Buffer directory, payload, uniform, key_upload;

    qwen4_provider_window::directory_binding bindings() const {
        qwen4_provider_window::directory_binding binding;
        binding.pipeline = pipeline;
        if (directory) binding.keys = {directory, 0, directory.GetSize()};
        if (payload) binding.values = {payload, 0, payload.GetSize()};
        if (resident) {
            binding.ple_shards = {resident->buffers.data(), resident->shard_count};
            binding.resident_embedding = resident->embedding_bytes != 0;
        }
        return binding;
    }
};

struct ggml_webgpu_qwen4_exact_result {
    ggml_backend_t producer;
    webgpu_context context;
    const qwen4_webgpu_backend::context_view resources;
    const void * owner;
    uint64_t device_epoch;
    qwen4_exact_greedy::output_row output;
    wgpu::ComputePipeline scatter_pipeline;
    wgpu::Buffer scatter_uniform;
    wgpu::Buffer scatter_header;
    wgpu::Buffer scatter_mailbox;
    wgpu::Buffer progress;
    uint64_t backup_generation = 0;
    uint64_t staged_generation = 0;
    uint64_t submitted_generation = 0;
    uint64_t captured_generation = 0;
    uint32_t submitted_batches = 0;
    uint32_t vocabulary = 0;
    bool compact_attempted = false;
    bool compact_ready = false;
    bool staged_compact_attempted = false;
    bool staged_compact_ready = false;
    std::unique_ptr<ggml_webgpu_qwen4_row_directory> rows{};
    std::unique_ptr<qwen4_provider_window::queue_window> idle_window;
    const void * window_owner = nullptr;

    bool matches(const void * candidate) const {
        return candidate == owner && resources.healthy() && resources.optional_device->generation == device_epoch;
    }

    qwen4_exact_greedy::generation version(uint64_t generation) const {
        return {owner, resources.device.Get(), device_epoch, generation};
    }
};

// The cache owns one payload. On a miss the receipt clears execution and
// the candidate's input tensors are left untouched.

static ggml_webgpu_qwen4_exact_result * ggml_webgpu_qwen4_exact_create(
        ggml_backend_t backend, const void * owner, uint32_t capacity) {
    if (!owner || !capacity || capacity > 248320) return nullptr;
    const auto context = qwen4_webgpu_backend::lookup(backend);
    if (!context) return nullptr;
    const auto global = qwen4_webgpu_backend::view(context);
    if (!global.optional_device) return nullptr;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    const auto created = [&] () -> std::unique_ptr<ggml_webgpu_qwen4_exact_result> {
        auto result = std::unique_ptr<ggml_webgpu_qwen4_exact_result>(new (std::nothrow)
            ggml_webgpu_qwen4_exact_result{
                backend, context, global, owner, global.optional_device->generation, {}, {}, {}, {}, {}, {}});
        if (!result || !result->output.prepare(owner, result->device_epoch, global.instance, global.device, capacity,
                                               ggml_webgpu_runtime_wait_timeout_ns, wgsl_qwen4_exact)) return nullptr;
        result->vocabulary = capacity;
        wgpu::ShaderSourceWGSL code;
        code.code = wgsl_qwen4_exact_scatter;
        wgpu::ShaderModuleDescriptor module;
        module.nextInChain = &code;
        wgpu::ComputePipelineDescriptor pipeline;
        pipeline.label = "qwen4 queued cached rows";
        pipeline.compute.module = global.device.CreateShaderModule(&module);
        pipeline.compute.entryPoint = "main";
        result->scatter_pipeline = global.device.CreateComputePipeline(&pipeline);
        wgpu::BufferDescriptor config;
        config.label = "qwen4 queued row descriptors";
        config.size = 48;
        config.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
        result->scatter_uniform = global.device.CreateBuffer(&config);
        config.label = "qwen4 speculative admission header";
        config.size = 16;
        config.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage |
                       wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
        result->scatter_header = global.device.CreateBuffer(&config);
        config.label = "qwen4 speculative completion mailbox";
        config.size = (5 + qwen4_exact_greedy::completion_word_limit) * sizeof(uint32_t);
        config.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        result->scatter_mailbox = global.device.CreateBuffer(&config);
        config.label = "qwen4 speculative batch progress";
        config.size = qwen4_exact_greedy::completion_word_limit * sizeof(uint32_t);
        config.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
        result->progress = global.device.CreateBuffer(&config);
        if (!result->scatter_pipeline || !result->scatter_uniform || !result->scatter_header ||
            !result->scatter_mailbox || !result->progress) return nullptr;
        return result;
    };
    auto attempt = ggml_webgpu_checked_create(global, created);
    if (attempt.outcome != ggml_webgpu_optional::Outcome::ready || attempt.host_exception) return nullptr;
    return attempt.pipeline.release();
}

struct qwen4_exact_logits_range {
    wgpu::Buffer storage;
    size_t offset;
    uint32_t vocab;
};

static std::optional<qwen4_exact_logits_range> ggml_webgpu_qwen4_exact_range(
        ggml_webgpu_qwen4_exact_result * state, ggml_backend_t producer, const ggml_tensor * logits) {
    if (!state || producer != state->producer || !logits || !logits->data ||
        logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) || ggml_nrows(logits) != 1 ||
        logits->ne[0] <= 0 || logits->ne[0] > 248320) return std::nullopt;
    auto range = qwen4_webgpu_backend::exact_logits_range(state->context, logits);
    if (!range) return std::nullopt;
    return qwen4_exact_logits_range{std::move(range->buffer), range->offset, uint32_t(logits->ne[0])};
}

static bool ggml_webgpu_qwen4_exact_enqueue(ggml_webgpu_qwen4_exact_result * state,
        ggml_backend_t producer, const void * owner, const ggml_tensor * logits, uint64_t generation) {
    const auto range = ggml_webgpu_qwen4_exact_range(state, producer, logits);
    if (!range) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    const auto version = state->version(generation);
    return state->output.enqueue(version, range->storage, range->offset, range->vocab);
}

// Caller holds the provider mutex and has checked the device and owner.
static bool ggml_webgpu_qwen4_prepare_compact_ranker(ggml_webgpu_qwen4_exact_result & state) {
    if (!state.compact_attempted) {
        state.compact_attempted = true;
        auto attempt = ggml_webgpu_checked_create(state.resources, [&] { return state.output.prepare_compact(); });
        state.compact_ready = attempt.outcome == ggml_webgpu_optional::Outcome::ready &&
                              !attempt.host_exception && attempt.pipeline;
        if (!state.compact_ready) state.output.discard_compact_resources();
    }
    return state.compact_ready;
}

static bool ggml_webgpu_qwen4_exact_compact(ggml_webgpu_qwen4_exact_result * state,
        ggml_backend_t producer, const void * owner, const ggml_tensor * logits, uint64_t generation,
        ggml_webgpu_qwen4_compact_entry * entries) {
    const auto range = ggml_webgpu_qwen4_exact_range(state, producer, logits);
    if (!range || !entries) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    return ggml_webgpu_qwen4_prepare_compact_ranker(*state) && state->matches(owner) && state->output.select_compact(
        state->version(generation), range->storage, range->offset, range->vocab, entries);
}

static bool ggml_webgpu_qwen4_exact_prepare_staged_compact(ggml_webgpu_qwen4_exact_result * state, const void * owner) {
    if (!state) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner) || !ggml_webgpu_qwen4_prepare_compact_ranker(*state) || !state->matches(owner)) return false;
    if (!state->staged_compact_attempted) {
        state->staged_compact_attempted = true;
        auto attempt = ggml_webgpu_checked_create(global, [&] { return state->output.prepare_staged_compact(); });
        state->staged_compact_ready = attempt.outcome == ggml_webgpu_optional::Outcome::ready &&
                                      !attempt.host_exception && attempt.pipeline;
        if (!state->staged_compact_ready) state->output.discard_staged_compact_resources();
    }
    return state->staged_compact_ready && state->matches(owner);
}

static bool ggml_webgpu_qwen4_exact_enqueue_staged_compact(ggml_webgpu_qwen4_exact_result * state,
        ggml_backend_t producer, const void * owner, const ggml_tensor * logits, uint64_t generation) {
    const auto range = ggml_webgpu_qwen4_exact_range(state, producer, logits);
    if (!range) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    return state->staged_compact_ready && state->matches(owner) &&
        state->output.enqueue(state->version(generation), range->storage, range->offset, range->vocab, true);
}

static bool ggml_webgpu_qwen4_exact_collect(ggml_webgpu_qwen4_exact_result * state,
        const void * owner, uint64_t generation, uint32_t * token) {
    if (!state || !token) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    const auto version = state->version(generation);
    if (!state->output.collect(version)) return false;
    const auto chosen = state->output.greedy(version, true);
    if (!chosen) return false;
    *token = *chosen;
    return true;
}

static bool ggml_webgpu_qwen4_exact_select(ggml_webgpu_qwen4_exact_result * state,
        ggml_backend_t producer, const void * owner, const ggml_tensor * logits, uint64_t generation, uint32_t * token) {
    return token && ggml_webgpu_qwen4_exact_enqueue(state, producer, owner, logits, generation) &&
           ggml_webgpu_qwen4_exact_collect(state, owner, generation, token);
}

static bool ggml_webgpu_qwen4_exact_stage(ggml_webgpu_qwen4_exact_result * state,
        ggml_backend_t consumer, const void * owner, uint64_t generation, uint32_t cache_token,
        const ggml_tensor * cache_embedding, const ggml_tensor * cache_ple, ggml_tensor * embedding, ggml_tensor * ple) {
    using namespace webgpu_checked_tensor_binding;
    if (!state || consumer != state->producer) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    const auto token = state->output.after_enqueue(state->version(generation));
    if (!token || cache_token >= token->vocab || state->staged_generation == generation) return false;

    const auto & limits = global.limits;
    if (limits.maxBindingsPerBindGroup < 6 || limits.maxStorageBuffersPerShaderStage < 5 ||
        limits.maxComputeWorkgroupSizeX < 64 || limits.maxComputeInvocationsPerWorkgroup < 64) return false;

    std::array<buffer_facts, 4> facts{};
    binding src_embedding, src_ple, dst_embedding, dst_ple;
    if (!cache_embedding || !cache_ple || !embedding || !ple ||
        cache_embedding->type != GGML_TYPE_F32 || cache_ple->type != GGML_TYPE_F32 ||
        embedding->type != GGML_TYPE_F32 || ple->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(cache_embedding, embedding) || !ggml_are_same_shape(cache_ple, ple) ||
        !get_binding(state->context, cache_embedding, facts, src_embedding) ||
        !get_binding(state->context, cache_ple, facts, src_ple) ||
        !get_binding(state->context, embedding, facts, dst_embedding) ||
        !get_binding(state->context, ple, facts, dst_ple) ||
        src_embedding.buffer.Get() != src_ple.buffer.Get() || dst_embedding.buffer.Get() != dst_ple.buffer.Get() ||
        src_embedding.buffer.Get() == dst_embedding.buffer.Get() || bindings_overlap(dst_embedding, dst_ple)) {
        return false;
    }
    const uint64_t src_begin = std::min(src_embedding.offset, src_ple.offset);
    const uint64_t src_size = std::max(src_embedding.offset + src_embedding.size, src_ple.offset + src_ple.size) - src_begin;
    const uint64_t dst_begin = std::min(dst_embedding.offset, dst_ple.offset);
    const uint64_t dst_size = std::max(dst_embedding.offset + dst_embedding.size, dst_ple.offset + dst_ple.size) - dst_begin;
    if (src_size > limits.maxStorageBufferBindingSize || dst_size > limits.maxStorageBufferBindingSize ||
        src_size > UINT32_MAX || dst_size > UINT32_MAX) return false;
    const auto word = [](const binding & range, uint64_t begin) {
        return uint32_t((range.offset - begin) / 4) + range.element_offset;
    };
    const auto n_embedding = uint32_t(ggml_nelements(embedding));
    const auto n_ple = uint32_t(ggml_nelements(ple));
    const auto groups = (std::max(n_embedding, n_ple) - 1) / 64 + 1;
    if (groups > limits.maxComputeWorkgroupsPerDimension) return false;
    const std::array<uint32_t, 12> params {
        (token->tag << 18) | cache_token, cache_token, n_embedding, n_ple,
        word(src_embedding, src_begin), word(src_ple, src_begin), word(dst_embedding, dst_begin), word(dst_ple, dst_begin),
        uint32_t(state->backup_generation == generation), 0, 0, 0,
    };
    const std::array<wgpu::BindGroupEntry, 6> entries {
        ggml_webgpu_make_bind_group_entry(0, token->values, 0, 8),
        ggml_webgpu_make_bind_group_entry(1, src_embedding.buffer, src_begin, src_size),
        ggml_webgpu_make_bind_group_entry(2, dst_embedding.buffer, dst_begin, dst_size),
        ggml_webgpu_make_bind_group_entry(3, state->scatter_uniform, 0, sizeof(params)),
        ggml_webgpu_make_bind_group_entry(4, state->scatter_header, 0, 16),
        ggml_webgpu_make_bind_group_entry(5, state->progress, 0, 4),
    };
    wgpu::BindGroupDescriptor desc;
    desc.layout = state->scatter_pipeline.GetBindGroupLayout(0);
    desc.entryCount = entries.size();
    desc.entries = entries.data();
    const auto binding_group = global.device.CreateBindGroup(&desc);
    if (!binding_group) return false;
    global.queue.WriteBuffer(state->scatter_uniform, 0, params.data(), sizeof(params));
    const auto commands = global.device.CreateCommandEncoder();
    const auto pass = commands.BeginComputePass();
    pass.SetPipeline(state->scatter_pipeline);
    pass.SetBindGroup(0, binding_group);
    pass.DispatchWorkgroups(groups);
    pass.End();
    const auto command = commands.Finish();
    global.queue.Submit(1, &command);
    state->staged_generation = generation;
    return true;
}

static enum ggml_status ggml_webgpu_qwen4_exact_dispatch_staged(
        ggml_webgpu_qwen4_exact_result * state, ggml_backend_t consumer, const void * owner,
        uint64_t generation, ggml_cgraph * graph) {
    if (!state || consumer != state->producer || !graph) return GGML_STATUS_FAILED;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner) || state->staged_generation != generation || state->backup_generation != generation ||
        state->submitted_generation == generation || !state->output.after_enqueue(state->version(generation))) {
        return GGML_STATUS_FAILED;
    }
    const qwen4_gpu_admission::selection_range ready{global.device.Get(), state->scatter_header, 0, state->progress, 4};
    state->submitted_batches = 0;
    const auto result = qwen4_webgpu_backend::compute_guarded(consumer, graph, ready, &state->submitted_batches);
    if (result == GGML_STATUS_SUCCESS) {
        if (state->submitted_batches == 0 || state->submitted_batches + 2 > qwen4_exact_greedy::completion_word_limit) {
            return GGML_STATUS_FAILED;
        }
        state->submitted_generation = generation;
    }
    return result;
}

static bool ggml_webgpu_qwen4_exact_collect_staged(ggml_webgpu_qwen4_exact_result * state,
        const void * owner, uint64_t generation, ggml_webgpu_qwen4_staged_selection * result) {
    if (!state || !result) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    return state->matches(owner) && state->submitted_generation == generation && state->captured_generation == generation &&
        state->output.collect_staged(state->version(generation), state->scatter_header, state->progress,
                                     state->submitted_batches + 2, state->scatter_mailbox, *result);
}

static bool ggml_webgpu_qwen4_exact_read(ggml_webgpu_qwen4_exact_result * state,
        const void * owner, uint64_t generation, float * destination, size_t bytes) {
    if (!state) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    const auto staging = global.get_tensor_staging_buf;
    return state->output.read_raw(state->version(generation), destination, bytes, staging);
}

static bool ggml_webgpu_qwen4_exact_completed(ggml_webgpu_qwen4_exact_result * state,
        const void * owner, uint64_t generation) {
    if (!state) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    return state->matches(owner) && state->output.completed(state->version(generation));
}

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
    const auto & global = state->resources;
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

    const auto & limits = global.limits;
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
    if (source.progress)
        source.progress(0, bytes + embedding.bytes);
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
            qwen4_webgpu_backend::create_buffer(global.device, buffer, allocation_bytes,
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
        const bool drained = !queued || qwen4_webgpu_backend::drain_context_storage(ggml_backend_get_device(state->producer));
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
        if (source.progress)
            source.progress(first * row_bytes, bytes + embedding.bytes);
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
        if (source.progress)
            source.progress(bytes + offset, bytes + embedding.bytes);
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
    const auto & global = state->resources;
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
    const auto & limits = global.limits;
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
        result->pipeline = qwen4_webgpu_backend::create_pipeline(global.device, shader.c_str(),
                                                                "qwen4 GPU row directory", constants);
        const auto storage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        if (!full) {
            qwen4_webgpu_backend::create_buffer(global.device, result->directory, keys_bytes, storage, "qwen4 row keys");
            qwen4_webgpu_backend::create_buffer(global.device, result->payload, values_bytes, storage, "qwen4 row values");
            qwen4_webgpu_backend::create_buffer(global.device, result->key_upload, cache_type::directory_entry,
                                     wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst, "qwen4 row key upload");
            if (!result->directory || !result->payload || !result->key_upload) return nullptr;
        }
        qwen4_webgpu_backend::create_buffer(global.device, result->uniform, cache_type::uniform_bytes,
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
    const auto & global = state->resources;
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
    const auto & global = state->resources;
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
    const auto & global = state->resources;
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
    if (bytes > global.limits.maxStorageBufferBindingSize || bytes > UINT32_MAX) return false;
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

#include "ggml-webgpu-qwen4-shaders.h"

namespace qwen4_provider_window {

struct graph_stage {
    ggml_cgraph * graph;
    const ggml_tensor * embedding;
    const ggml_tensor * ple;
    const ggml_tensor * logits;
    bool (*upload_inputs)(void * user, ggml_backend_t producer);
    void * upload_user;
    ggml_webgpu_qwen4_recorded_stage * recorded;
};

// Provider-private. The context serializes this lease against v1 selector
// operations and owns the published memory/undo policy. No registry ABI changes.
class exact_window {
  public:
    using snapshot_fn = bool (*)(void *, const wgpu::CommandEncoder &);
    using current_fn = bool (*)(void *, const identity &);

    explicit exact_window(ggml_webgpu_qwen4_exact_result & state) : exact(state) {}

    bool prepare(const identity & current) {
        const auto & global = exact.resources;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (window || !matches(current)) return false;
        if (exact.idle_window) {
            window = std::move(exact.idle_window);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            reused_profile_window = true;
#endif
            return true;
        }
        auto attempt = ggml_webgpu_checked_create(global, [&]() -> std::unique_ptr<queue_window> {
            auto created = std::make_unique<queue_window>();
            return created->prepare(global.device, global.limits, wgsl_qwen4_window_shader, wgsl_qwen4_exact, exact.vocabulary)
                ? std::move(created) : nullptr;
        });
        if (attempt.outcome != ggml_webgpu_optional::Outcome::ready || attempt.host_exception || !attempt.pipeline || !matches(current))
            return false;
        window = std::move(attempt.pipeline);
        return true;
    }

    // Called while releasing the exclusive registry lease. Keep initialized
    // pipelines, control buffers and the monotonic transaction in the same
    // selector. Only idle commands may be loaned to the next window.
    void recycle(const identity & scope) noexcept {
        if (window && window->idle() && !queued_seed && !exact.idle_window && matches(scope)) {
            exact.idle_window = std::move(window);
        }
    }

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    bool profile_window_reused() const {
        return reused_profile_window;
    }

#endif
    queue_window::submission submit(
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        qwen4_window_profile::provider & profile,
#endif
        plan request, uint64_t seed_generation, std::span<const graph_stage> graphs, snapshot_fn snapshot,
        current_fn live, void * user, const wgpu::Buffer & isolated) {
        using status = queue_window::submission;
        const auto & global = exact.resources;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (!window || !live || !matches(request.key) || !live(user, request.key) || request.count > max_steps ||
            !exact.resources.idle() ||
            graphs.size() != request.count || (request.count && (!snapshot || !exact.rows)) ||
            exact.backup_generation == seed_generation || exact.staged_generation == seed_generation ||
            exact.submitted_generation == seed_generation) return status::rejected;
        const auto seed = exact.output.after_enqueue(exact.version(seed_generation));
        if (!seed || seed->ranked != request.ranking.has_value() ||
            (request.seed_tag && seed->tag != request.seed_tag) || seed->vocab != request.vocabulary)
            return status::rejected;
        const auto ranked = request.ranking ? exact.output.after_ranked_enqueue(exact.version(seed_generation)) : std::nullopt;
        if (request.ranking && (!ranked || request.ranking->seed_generation != seed_generation)) return status::rejected;
        request.seed_tag = seed->tag;
        for (unsigned i = 0; i < request.count; ++i) {
            if (!request.phases[i].tag) request.phases[i].tag = (seed->tag + i) % ((1u << 14) - 1) + 1;
        }
        if (!admissible(request)) return status::rejected;

        if (ranked && window->begin_ranked_setup()) {
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            qwen4_window_profile::phase ranked_setup(profile, profile.ranked_setup_us);
#endif
            auto attempt = ggml_webgpu_checked_create(global, [&] {
                auto storage = window->make_ranked();
                if (!storage || !ranked->ranker->prepare_proposals(global.device))
                    return decltype(storage){};
                return storage;
            });
            if (attempt.outcome == ggml_webgpu_optional::Outcome::ready && !attempt.host_exception && attempt.pipeline) {
                window->attach_ranked(std::move(attempt.pipeline));
            } else {
                ranked->ranker->discard_proposals();
                exact.output.disable_ranked_window();
                return status::rejected;
            }
            if (!matches(request.key) || !live(user, request.key)) return status::rejected;
        }

        if (request.count && window->begin_capture_setup()) {
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            qwen4_window_profile::phase retention_setup(profile, profile.retention_setup_us);
#endif
            // Recoverable optional creation errors leave the stock settlement available.
            auto attempt = ggml_webgpu_checked_create(global, [&] { return window->make_retention(); });
            if (!matches(request.key) || !live(user, request.key)) return status::rejected;
            if (attempt.outcome == ggml_webgpu_optional::Outcome::ready && !attempt.host_exception)
                window->attach_retention(std::move(attempt.pipeline));
        }

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        qwen4_window_profile::phase bind(profile, profile.bind_us);
#endif
        directory_binding directory;
        std::array<phase_binding, max_steps> bindings{};
        if (request.count) {
            const auto & cache = *exact.rows;
            directory = cache.bindings();
            for (unsigned i = 0; i < request.count; ++i) {
                const auto & graph = graphs[i];
                auto binding = bind_graph(request, i, graph, cache);
                if (!binding || !graph.recorded || qwen4_webgpu_backend::stage_batches(*graph.recorded) != request.phases[i].batches ||
                    !qwen4_webgpu_backend::prepare_stage(exact.producer, *graph.recorded, graph.graph,
                                                            request.phases[i].graph_generation, window->gate_for(i))) {
                    return status::rejected;
                }
                bindings[i] = std::move(*binding);
            }
            // Validate every final packet together before the first checkpoint
            // submission. Resource changes after that point need retirement.
            for (unsigned i = 0; i < request.count; ++i) {
                const auto & graph = graphs[i];
                if (!qwen4_webgpu_backend::stage_current(exact.context, *graph.recorded, exact.producer,
                                                            graph.graph, request.phases[i].graph_generation)) {
                    return status::rejected;
                }
            }
        }

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        bind.finish();
        qwen4_window_profile::phase encode_submit(profile, profile.encode_submit_us);
#endif
        const auto submitted = window->submit(request, {seed->values, 0, 8}, directory, {bindings.data(), request.count},
            [&](const wgpu::CommandEncoder & encoder) { return snapshot && snapshot(user, encoder); },
            [&](unsigned i, const phase & phase, const qwen4_gpu_admission::selection_range & gate) -> uint32_t {
                const auto & graph = graphs[i];
                if (!graph.upload_inputs(graph.upload_user, exact.producer)) return 0;
                return qwen4_webgpu_backend::execute_stage(exact.producer, *graph.recorded, graph.graph,
                                                               phase.graph_generation, gate);
            },
            [&] { return matches(request.key) && live(user, request.key); }, isolated,
            ranked ? ranked->ranker : nullptr, ranked ? ranked->packets : wgpu::Buffer{});
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        encode_submit.finish();
#endif
        if (submitted == status::pending) queued_seed = {seed_generation, seed->tag};
        return submitted;
    }

    result collect(
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        qwen4_window_profile::provider & profile,
#endif
        const identity & current, current_fn live, void * user) {
        const auto & global = exact.resources;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (!window || !live || !queued_seed) return {};
        auto result = window->collect(
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            profile,
#endif
            current, global.instance, ggml_webgpu_runtime_wait_timeout_ns,
            [&] { return matches(current) && live(user, current); });
        if (!result.base) return {};
        const auto seed = *queued_seed;
        queued_seed.reset();
        return exact.output.finish(exact.version(seed.generation), stamp(seed.tag, *result.base)) ? result : qwen4_provider_window::result{};
    }

    bool retire(const identity & issued) {
        const auto & global = exact.resources;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (!window || !window->retire(issued)) return false;
        queued_seed.reset();
        return true;
    }

    bool checkpoint_ordered(const identity & issued) const { return window && window->checkpoint_ordered(issued); }
    bool checkpoint_confirmed(const identity & issued) const { return window && window->checkpoint_confirmed(issued); }
    bool owns(const identity & issued) const { return window && window->owns(issued); }
    bool encode_capture_stamp(const identity & issued, const wgpu::CommandEncoder & encoder) const {
        return window && window->encode_capture_stamp(issued, encoder);
    }
    const wgpu::Buffer & capture_stamp() const { return window->capture_stamp(); }

  private:
    bool matches(const identity & id) const {
        return exact.matches(id.owner) && id.device_epoch == exact.device_epoch && id.queue == exact.resources.queue.Get() &&
               id.model_generation == ggml_webgpu_qwen4_row_directory::generation &&
               id.cache_generation == ggml_webgpu_qwen4_row_directory::generation;
    }

    std::optional<phase_binding> bind_graph(const plan & request, unsigned i, const graph_stage & stage,
                                            const ggml_webgpu_qwen4_row_directory & cache) const {
        using namespace webgpu_checked_tensor_binding;
        const auto & config = cache.config;
        if (!stage.graph || stage.graph->bicore_qwen4_t1_generation != request.phases[i].graph_generation ||
            !stage.embedding || !stage.ple || !stage.logits || stage.embedding->type != GGML_TYPE_F32 ||
            stage.ple->type != GGML_TYPE_F32 || stage.logits->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(stage.embedding) || !ggml_is_contiguous(stage.ple) || !ggml_is_contiguous(stage.logits) ||
            stage.embedding->ne[0] != config.embedding_words || ggml_nrows(stage.embedding) != 1 ||
            stage.ple->ne[0] != config.ple_words || ggml_nrows(stage.ple) != 2 * config.heads_per_ngram ||
            stage.logits->ne[0] != request.vocabulary || ggml_nrows(stage.logits) != 1) return std::nullopt;
        std::array<buffer_facts, 3> facts{};
        binding embedding, ple, logits;
        if (!get_binding(exact.context, stage.embedding, facts, embedding) || !get_binding(exact.context, stage.ple, facts, ple) ||
            !get_binding(exact.context, stage.logits, facts, logits) || embedding.buffer.Get() != ple.buffer.Get() ||
            bindings_overlap(embedding, ple)) return std::nullopt;
        const auto start = std::min(embedding.offset, ple.offset);
        const auto extent = std::max(embedding.offset + embedding.size, ple.offset + ple.size) - start;
        if (extent > UINT32_MAX) return std::nullopt;
        const auto word = [start](const binding & r) { return uint32_t((r.offset - start) / 4) + r.element_offset; };
        phase_binding binding{{embedding.buffer, start, extent}, {logits.buffer, logits.offset, logits.size}, logits.element_offset,
            {request.phases[i].tag, request.vocabulary, request.key.model_generation, request.key.cache_generation,
             uint32_t(request.previous), uint32_t(request.older), config.eos, config.physical_ple_rows,
             word(embedding), word(ple), 1, 0}};
        for (size_t j = 0; j < 3; ++j) {
            binding.lookup_params[12 + 2 * j] = uint32_t(config.multiplier[j]);
            binding.lookup_params[13 + 2 * j] = uint32_t(config.multiplier[j] >> 32);
        }
        std::copy_n(config.offset, 16, binding.lookup_params.begin() + 20);
        std::copy_n(config.modulus, 16, binding.lookup_params.begin() + 36);
        return binding;
    }

    ggml_webgpu_qwen4_exact_result & exact;
    std::unique_ptr<queue_window> window;
    struct seed_hold { uint64_t generation; uint32_t tag; };
    std::optional<seed_hold> queued_seed;
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    bool reused_profile_window = false;
#endif
};

} // namespace qwen4_provider_window

const ggml_webgpu_qwen4_exact_v1 * ggml_webgpu_qwen4_exact() {
    static const ggml_webgpu_qwen4_exact_v1 functions{
        ggml_webgpu_qwen4_exact_create,
        +[](ggml_webgpu_qwen4_exact_result * state) { delete state; },
        ggml_webgpu_qwen4_exact_select,
        ggml_webgpu_qwen4_exact_read,
        ggml_webgpu_qwen4_exact_enqueue,
        ggml_webgpu_qwen4_exact_collect,
        ggml_webgpu_qwen4_exact_stage,
        ggml_webgpu_qwen4_exact_dispatch_staged,
        ggml_webgpu_qwen4_exact_collect_staged,
        ggml_webgpu_qwen4_configure_rows,
        ggml_webgpu_qwen4_refill_rows,
        ggml_webgpu_qwen4_refill_embedding,
        ggml_webgpu_qwen4_stage_rows,
        ggml_webgpu_qwen4_exact_compact,
        ggml_webgpu_qwen4_exact_completed,
        ggml_webgpu_qwen4_exact_prepare_staged_compact,
        ggml_webgpu_qwen4_exact_enqueue_staged_compact,
        ggml_webgpu_qwen4_upload_ple,
    };
    return &functions;
}

struct ggml_webgpu_qwen4_device_storage {
    static constexpr size_t max_rows = 64;
    static constexpr size_t max_undo_bytes = 64 * 1024;
    static constexpr size_t max_window_rows = qwen4_provider_window::max_steps * max_rows;
    static constexpr size_t max_window_undo_bytes = qwen4_provider_window::max_steps * max_undo_bytes;
    static constexpr size_t max_checkpoint_bytes = max_window_undo_bytes + max_window_rows * sizeof(uint32_t);
    static constexpr size_t max_vocab = 248320;

    enum class phase { empty, backed_up, captured, restored, accepted };
    struct row_copy {
        wgpu::Buffer buffer;
        size_t offset;
        size_t bytes;
        size_t undo_offset;
    };

    ggml_backend_t producer;
    webgpu_context context;
    const qwen4_webgpu_backend::context_view resources;
    uint64_t epoch;
    WGPUDevice device;
    WGPUQueue queue;
    size_t logits_bytes;
    wgpu::Buffer logits;
    wgpu::Buffer undo;
    wgpu::Buffer read_marker;
    std::array<row_copy, max_window_rows> rows{};
    size_t row_count = 0;
    phase state = phase::empty;
    uint64_t read_sequence = 0;
    wgpu::Buffer published;
    uint64_t published_generation = 0;
    bool captured_ranked = false;
    bool published_ranked = false;
    const void * window_owner = nullptr;
    std::vector<webgpu_finite_kv::checkpoint_copy> finite_checkpoint{};

    bool healthy() const {
        return resources.healthy() && resources.optional_device->generation == epoch &&
            resources.device.Get() == device && resources.queue.Get() == queue;
    }

    bool can_encode(ggml_backend_t candidate) const {
        return candidate == producer && healthy() && resources.idle();
    }
};

namespace webgpu_qwen4_device_storage {

using storage = ggml_webgpu_qwen4_device_storage;

static constexpr wgpu::BufferUsage copy_both = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;

static wgpu::Buffer allocate(wgpu::Device device, const char * label, size_t bytes, wgpu::BufferUsage usage) {
    wgpu::BufferDescriptor descriptor;
    descriptor.label = label;
    descriptor.size = bytes;
    descriptor.usage = usage;
    return device.CreateBuffer(&descriptor);
}

static storage * create(ggml_backend_t producer, size_t n_vocab) {
    if (!n_vocab || n_vocab > storage::max_vocab) return nullptr;
    const auto ctx = qwen4_webgpu_backend::lookup(producer);
    if (!ctx) return nullptr;
    const auto global = qwen4_webgpu_backend::view(ctx);
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    const size_t bytes = n_vocab * sizeof(float);
    const auto & limits = global.limits;
    if (!global.healthy() || !global.optional_device->generation || !global.device || !global.queue ||
        bytes > std::min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) || storage::max_undo_bytes > limits.maxBufferSize) {
        return nullptr;
    }
    auto attempt = ggml_webgpu_checked_create(global, [&] {
        return std::unique_ptr<storage>(new (std::nothrow) storage{
            producer, ctx, global, global.optional_device->generation, global.device.Get(), global.queue.Get(), bytes,
            allocate(global.device, "qwen4 isolated logits", bytes, copy_both | wgpu::BufferUsage::Storage),
            allocate(global.device, "qwen4 attention row backup", storage::max_undo_bytes, copy_both),
            allocate(global.device, "qwen4 isolated row read marker", sizeof(uint64_t), copy_both),
        });
    });
    if (attempt.outcome != ggml_webgpu_optional::Outcome::ready || attempt.host_exception || !attempt.pipeline ||
        !attempt.pipeline->logits || !attempt.pipeline->undo || !attempt.pipeline->read_marker || !attempt.pipeline->healthy()) {
        return nullptr;
    }
    return attempt.pipeline.release();
}

// CopyBufferToBuffer needs the payload's physical range, independent of the
// alignment of the region used by a shader's storage binding.
static bool get_range(const storage & state, const ggml_tensor * tensor, size_t offset, size_t bytes,
                      wgpu::BufferUsage usage, storage::row_copy & range) {
    qwen4_webgpu_backend::buffer_range resolved{};
    if (!qwen4_webgpu_backend::copy_range(state.context, tensor, offset, bytes, usage, resolved)) return false;
    range = {std::move(resolved.buffer), resolved.offset, bytes, 0};
    return true;
}

static bool finish_copy(storage & state, wgpu::CommandEncoder commands) {
    const auto command = commands.Finish();
    if (!command || !state.healthy()) {
        return false;
    }
    state.resources.queue.Submit(1, &command);
    return true;
}

static bool check_snapshot_rows(const storage * state, const ggml_webgpu_qwen4_kv_row * rows, size_t count,
                                std::span<storage::row_copy> checked, size_t max_bytes) {
    if (!state || !rows || !count || count > checked.size()) return false;
    size_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto & request = rows[i];
        const auto * tensor = request.tensor;
        auto & row = checked[i];
        if (!tensor || tensor->type != GGML_TYPE_F16 || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
            !request.bytes || request.bytes != tensor->nb[1] || request.offset % request.bytes != 0 ||
            request.bytes > max_bytes - used ||
            !get_range(*state, tensor, request.offset, request.bytes, copy_both, row) ||
            row.buffer.Get() == state->undo.Get() || row.buffer.Get() == state->logits.Get()) {
            return false;
        }
        if (std::any_of(checked.begin(), checked.begin() + i, [&](const storage::row_copy & prior) {
                return prior.buffer.Get() == row.buffer.Get() && prior.offset < row.offset + row.bytes &&
                    row.offset < prior.offset + prior.bytes;
            })) {
            return false;
        }
        row.undo_offset = used;
        used += row.bytes;
    }

    return true;
}

static bool check_finite_checkpoint(const storage & state, std::span<const storage::row_copy> rows,
                                    std::vector<webgpu_finite_kv::checkpoint_copy> & sidecar, size_t & bytes) try {
    if (rows.empty()) return false;
    bytes = rows.back().undo_offset + rows.back().bytes;
    const auto & finite = state.resources.finite_kv;
    if (finite.empty()) {
        return true;
    }
    for (const auto & row : rows) {
        webgpu_finite_kv::checkpoint_copy copy;
        if (!finite.checkpoint_for_row(row.buffer.Get(), {row.offset, row.bytes}, state.epoch, copy)) {
            return false;
        }
        if (!copy.backing || std::any_of(sidecar.begin(), sidecar.end(), [&](const auto & prior) {
                return prior.state.flags.Get() == copy.state.flags.Get() && prior.state.word == copy.state.word;
            })) {
            continue;
        }
        if ((copy.state.flags.GetUsage() & copy_both) != copy_both) {
            return false;
        }
        copy.undo_offset = bytes;
        sidecar.push_back(std::move(copy));
        bytes += sizeof(uint32_t);
    }
    return true;
} catch (const std::bad_alloc &) {
    return false;
}

static void encode_checkpoint(const storage & state, const wgpu::CommandEncoder & encoder,
                              std::span<const storage::row_copy> rows,
                              std::span<const webgpu_finite_kv::checkpoint_copy> sidecar) {
    for (const auto & row : rows) {
        encoder.CopyBufferToBuffer(row.buffer, row.offset, state.undo, row.undo_offset, row.bytes);
    }
    for (const auto & copy : sidecar) {
        encoder.CopyBufferToBuffer(copy.state.flags, uint64_t(copy.state.word) * sizeof(uint32_t),
                                   state.undo, copy.undo_offset, sizeof(uint32_t));
    }
}

static bool ensure_undo(storage & state, size_t bytes) {
    if (bytes <= state.undo.GetSize()) return true;
    const auto & global = state.resources;
    if (state.state != storage::phase::empty || !state.can_encode(state.producer) ||
        bytes > std::min<uint64_t>(storage::max_checkpoint_bytes, global.limits.maxBufferSize)) return false;
    auto attempt = ggml_webgpu_checked_create(global, [&] {
        return allocate(global.device, "qwen4 attention row backup", bytes, copy_both);
    });
    if (attempt.outcome != ggml_webgpu_optional::Outcome::ready || attempt.host_exception || !attempt.pipeline ||
        !state.healthy()) return false;
    state.undo = std::move(attempt.pipeline);
    return true;
}

static bool snapshot(storage * state, ggml_backend_t producer, const ggml_webgpu_qwen4_kv_row * rows, size_t count,
                     ggml_webgpu_qwen4_exact_result * selector, const void * owner, uint64_t generation) {
    if (!state || !rows || !count || count > storage::max_rows) {
        return false;
    }
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->can_encode(producer) || state->state != storage::phase::empty) {
        return false;
    }
    std::array<storage::row_copy, storage::max_rows> checked{};
    std::vector<webgpu_finite_kv::checkpoint_copy> sidecar;
    size_t bytes;
    if (!check_snapshot_rows(state, rows, count, checked, storage::max_undo_bytes) ||
        !check_finite_checkpoint(*state, {checked.data(), count}, sidecar, bytes) || !ensure_undo(*state, bytes)) return false;
    const auto encoder = global.device.CreateCommandEncoder();
    if (!encoder) return false;
    encode_checkpoint(*state, encoder, {checked.data(), count}, sidecar);
    if (selector) {
        if (selector->producer != producer || !selector->matches(owner) || selector->backup_generation == generation ||
            selector->resources.identity != state->resources.identity ||
            !selector->output.can_exchange_snapshot(state->logits, state->logits_bytes)) return false;
        const auto token = selector->output.after_enqueue(selector->version(generation));
        if (!token) return false;
        const std::array<uint32_t, qwen4_exact_greedy::completion_word_limit> cleared{};
        global.queue.WriteBuffer(selector->progress, 0, cleared.data(), sizeof(cleared));
        global.queue.WriteBuffer(selector->scatter_header, 0, cleared.data(), 4 * sizeof(uint32_t));
        global.queue.WriteBuffer(selector->scatter_mailbox, 0, cleared.data(), 4 * sizeof(uint32_t));
        selector->output.clear_following();
        encoder.CopyBufferToBuffer(token->values, 4, selector->progress, 0, 4);
    }
    if (!finish_copy(*state, encoder)) return false;
    if (selector) selector->backup_generation = generation;
    std::move(checked.begin(), checked.begin() + count, state->rows.begin());
    state->row_count = count;
    state->finite_checkpoint = std::move(sidecar);
    state->state = storage::phase::backed_up;
    return true;
}

static bool capture_logits(storage * state, ggml_backend_t producer, const ggml_tensor * logits,
                            ggml_webgpu_qwen4_exact_result * selector, const void * owner, uint64_t generation) {
    if (!state || !logits || logits->type != GGML_TYPE_F32 || logits->ne[1] != 1 || logits->ne[2] != 1 || logits->ne[3] != 1 ||
        logits->ne[0] != int64_t(state->logits_bytes / sizeof(float))) {
        return false;
    }
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    storage::row_copy source;
    if (!state->can_encode(producer) || state->state != storage::phase::backed_up ||
        !get_range(*state, logits, 0, state->logits_bytes, wgpu::BufferUsage::CopySrc, source) ||
        source.buffer.Get() == state->logits.Get() || source.buffer.Get() == state->undo.Get()) {
        return false;
    }
    const auto encoder = global.device.CreateCommandEncoder();
    if (!encoder) return false;
    encoder.CopyBufferToBuffer(source.buffer, source.offset, state->logits, 0, source.bytes);
    if (selector) {
        if (selector->producer != producer || !selector->matches(owner) || selector->submitted_generation != generation ||
            selector->captured_generation == generation || selector->resources.identity != state->resources.identity) return false;
        const uint64_t marker_offset = (selector->submitted_batches + 1) * sizeof(uint32_t);
        encoder.CopyBufferToBuffer(selector->scatter_header, 4, selector->progress, marker_offset, 4);
        selector->output.encode_following(selector->version(generation), encoder, state->logits, selector->scatter_header);
    }
    if (!finish_copy(*state, encoder)) return false;
    if (selector) {
        const auto queued = selector->output.after_enqueue(selector->version(generation));
        GGML_ASSERT(queued);
        state->captured_ranked = queued->ranked;
        selector->captured_generation = generation;
    }
    state->state = storage::phase::captured;
    return true;
}

static void release_rows(storage & state) {
    // Submitted commands retain their resources. Do not Destroy() a buffer
    // that an ordered copy can still be using.
    std::fill_n(state.rows.begin(), state.row_count, storage::row_copy{});
    state.row_count = 0;
    state.finite_checkpoint.clear();
}

static bool begin_use(storage * state, ggml_backend_t producer) {
    if (!state) return false;
    std::lock_guard<std::recursive_mutex> lock(state->resources.mutex);
    if (!state->can_encode(producer) || state->logits.Get() == state->published.Get() || state->row_count != 0 ||
        state->state == storage::phase::backed_up || state->state == storage::phase::captured) return false;
    state->state = storage::phase::empty;
    return true;
}

static bool retire_suppressed(storage * state, ggml_backend_t producer) {
    if (!state) return false;
    std::lock_guard<std::recursive_mutex> lock(state->resources.mutex);
    if (!state->can_encode(producer) || state->state != storage::phase::captured) return false;
    release_rows(*state);
    state->state = storage::phase::restored;
    return true;
}

static bool restore(storage * state, ggml_backend_t producer) {
    if (!state || producer != state->producer) return false;
    const auto & global = state->resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->healthy()) return false;
    if (state->state == storage::phase::empty || state->state == storage::phase::restored) return true;
    if (state->state == storage::phase::accepted || !state->can_encode(producer)) return false;
    const auto encoder = global.device.CreateCommandEncoder();
    if (!encoder) return false;
    for (size_t i = 0; i < state->row_count; ++i) {
        const auto & row = state->rows[i];
        encoder.CopyBufferToBuffer(state->undo, row.undo_offset, row.buffer, row.offset, row.bytes);
    }
    if (!global.finite_kv.restore_checkpoint(state->finite_checkpoint, state->undo, encoder,
                                             [&] { return finish_copy(*state, encoder); })) return false;
    release_rows(*state);
    state->state = storage::phase::restored;
    return true;
}

static void release_undo(storage * state) {
    if (!state) return;
    std::lock_guard<std::recursive_mutex> lock(state->resources.mutex);
    if (state->state == storage::phase::captured) {
        release_rows(*state);
        state->state = storage::phase::accepted;
    }
}

static void publish_logits(storage * state, ggml_webgpu_qwen4_exact_result * selector, uint64_t generation) {
    GGML_ASSERT(state && selector && generation);
    std::lock_guard<std::recursive_mutex> lock(state->resources.mutex);
    GGML_ASSERT(state->state == storage::phase::captured && selector->captured_generation == generation);
    state->published = state->logits;
    state->published_ranked = state->captured_ranked;
    state->published_generation = generation;
    selector->output.exchange_snapshot(state->logits);
    release_rows(*state);
    state->state = storage::phase::accepted;
}

static bool resume_published(storage * state, ggml_webgpu_qwen4_exact_result * selector,
                             const void * owner, uint64_t generation, uint64_t next_generation) {
    if (!state || !selector || !generation || next_generation <= generation) return false;
    std::lock_guard<std::recursive_mutex> lock(state->resources.mutex);
    return state->can_encode(state->producer) && selector->matches(owner) && selector->producer == state->producer &&
        state->published_generation == generation &&
        selector->output.resume_snapshot(selector->version(next_generation), state->published, state->published_ranked);
}

static bool read_buffer(storage * state, const wgpu::Buffer & source, float * dst, size_t count,
                        const wgpu::Buffer * capture_marker = nullptr, uint64_t transaction = 0) {
    const auto & global = state->resources;
    if (!source || !dst || count != state->logits_bytes / sizeof(float) ||
        !state->can_encode(state->producer) || state->read_sequence == UINT64_MAX) return false;
    try {
        const auto bytes = state->logits_bytes;
        const size_t marker_offset = (bytes + 7) & ~size_t(7);
        const size_t marker_bytes = (capture_marker ? 2 : 1) * sizeof(uint64_t);
        const size_t transfer_bytes = marker_offset + marker_bytes;
        auto attempt = ggml_webgpu_checked_create(global, [&] {
            return allocate(global.device, "qwen4 isolated logits readback", transfer_bytes,
                            wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead);
        });
        if (attempt.outcome != ggml_webgpu_optional::Outcome::ready || attempt.host_exception || !attempt.pipeline || !state->healthy()) {
            return false;
        }
        const auto & staging = attempt.pipeline;
        const auto encoder = global.device.CreateCommandEncoder();
        if (!encoder) return false;
        encoder.CopyBufferToBuffer(source, 0, staging, 0, bytes);
        encoder.CopyBufferToBuffer(state->read_marker, 0, staging, marker_offset, sizeof(uint64_t));
        if (capture_marker) {
            encoder.CopyBufferToBuffer(*capture_marker, 0, staging, marker_offset + sizeof(uint64_t), sizeof(uint64_t));
        }
        const uint64_t stamp = ++state->read_sequence;
        global.queue.WriteBuffer(state->read_marker, 0, &stamp, sizeof(stamp));
        if (!finish_copy(*state, encoder)) return false;
        const auto mapped = std::make_shared<wgpu::MapAsyncStatus>(wgpu::MapAsyncStatus::Error);
        const auto mapping = staging.MapAsync(wgpu::MapMode::Read, 0, transfer_bytes, wgpu::CallbackMode::AllowSpontaneous,
            [mapped](wgpu::MapAsyncStatus status, wgpu::StringView) { *mapped = status; });
        if (global.instance.WaitAny(mapping, ggml_webgpu_runtime_wait_timeout_ns) != wgpu::WaitStatus::Success) {
            staging.Unmap();
            return false;
        }
        if (*mapped != wgpu::MapAsyncStatus::Success) return false;
        std::array<uint64_t, 2> actual{};
        const bool ok = state->healthy() &&
            staging.ReadMappedRange(marker_offset, actual.data(), marker_bytes) == wgpu::Status::Success &&
            actual[0] == stamp && (!capture_marker || actual[1] == transaction) &&
            staging.ReadMappedRange(0, dst, bytes) == wgpu::Status::Success;
        staging.Unmap();
        return ok;
    } catch (...) {
        return false;
    }
}

static bool read_logits(storage * state, float * dst, size_t count) {
    if (!state) return false;
    std::lock_guard<std::recursive_mutex> lock(state->resources.mutex);
    return state->state == storage::phase::accepted && read_buffer(state, state->logits, dst, count);
}

static bool read_published(storage * state, uint64_t generation, float * dst, size_t count) {
    if (!state || !generation) return false;
    std::lock_guard<std::recursive_mutex> lock(state->resources.mutex);
    return state->published_generation == generation && read_buffer(state, state->published, dst, count);
}

} // namespace webgpu_qwen4_device_storage

const ggml_webgpu_qwen4_device_storage_v1 * ggml_webgpu_qwen4_device_storage_api() {
    using namespace webgpu_qwen4_device_storage;
    static const ggml_webgpu_qwen4_device_storage_v1 functions {
        create,
        +[](storage * state) { delete state; },
        +[](const storage * state) -> uint64_t { return state && state->healthy() ? state->epoch : 0; },
        +[](const storage * state, ggml_webgpu_qwen4_device_logits_span * span) {
            if (!state || !span || !state->healthy()) return false;
            *span = {state->logits.Get(), 0, state->logits_bytes};
            return true;
        },
        +[](storage * state, ggml_backend_t backend, const ggml_webgpu_qwen4_kv_row * rows, size_t count) {
            return snapshot(state, backend, rows, count, nullptr, nullptr, 0);
        },
        +[](storage * state, ggml_backend_t backend, const ggml_tensor * logits) {
            return capture_logits(state, backend, logits, nullptr, nullptr, 0);
        },
        restore,
        release_undo,
        read_logits,
        snapshot,
        capture_logits,
        begin_use,
        retire_suppressed,
        publish_logits,
        read_published,
        resume_published,
    };
    return &functions;
}

struct ggml_webgpu_qwen4_window {
    using storage = ggml_webgpu_qwen4_device_storage;

    ggml_webgpu_qwen4_window(ggml_webgpu_qwen4_exact_result & selector, storage & buffers, const void * owner)
        : exact(selector), buffers(buffers), owner(owner), commands(selector) {}

    qwen4_provider_window::identity key(uint64_t transaction, uint64_t prefix_revision) const {
        const auto & global = buffers.resources;
        return {transaction, buffers.epoch, prefix_revision, owner, global.queue.Get(),
                ggml_webgpu_qwen4_row_directory::generation, ggml_webgpu_qwen4_row_directory::generation};
    }

    ggml_webgpu_qwen4_exact_result & exact;
    storage & buffers;
    const void * owner;
    qwen4_provider_window::exact_window commands;
    std::optional<qwen4_provider_window::identity> issued;
    std::array<storage::row_copy, qwen4_provider_window::max_steps> outputs{};
    bool (*is_current)(void *, uint64_t) = nullptr;
    void * user = nullptr;
    uint32_t scheduled = 0;
    uint32_t evaluated = 0;
    uint32_t captured = 0;
    bool certified = false;
    bool backup_ordered = false;
    uint64_t retained = 0;
    wgpu::Buffer retained_buffer;
};

namespace webgpu_qwen4_window_registry {
using window = ggml_webgpu_qwen4_window;
using storage = ggml_webgpu_qwen4_device_storage;
using qwen4_provider_window::max_steps;
using status = ggml_webgpu_qwen4_window_status;
using settled = ggml_webgpu_qwen4_window_settled;

static window * create(ggml_backend_t producer, ggml_webgpu_qwen4_exact_result * selector, storage * buffers, const void * owner) {
    if (!selector || !buffers || producer != selector->producer || producer != buffers->producer ||
        buffers->resources.identity != selector->resources.identity) return nullptr;
    std::lock_guard<std::recursive_mutex> lock(buffers->resources.mutex);
    if (!selector->matches(owner) || !buffers->healthy() || buffers->epoch != selector->device_epoch ||
        selector->window_owner || buffers->window_owner) return nullptr;
    try {
        auto state = std::make_unique<window>(*selector, *buffers, owner);
        if (!state->commands.prepare(state->key(1, 0))) return nullptr;
        selector->window_owner = buffers->window_owner = state.get();
        return state.release();
    } catch (const std::exception &) {
        return nullptr;
    }
}

struct snapshot_request {
    storage & buffers;
    const std::array<storage::row_copy, storage::max_window_rows> & rows;
    size_t count;
    std::span<const webgpu_finite_kv::checkpoint_copy> sidecar;
    const ggml_webgpu_qwen4_window_request & request;
};

static status submit_and_wait(window * state, const ggml_webgpu_qwen4_window_request * request,
                              const ggml_webgpu_qwen4_window_stage * stages, ggml_webgpu_qwen4_window_receipt * result) {
    using namespace qwen4_provider_window;
    using namespace webgpu_qwen4_device_storage;
    if (!result) return status::declined;
    *result = {0, 0, 0, 0, {-1, -1, -1, -1}, ggml_webgpu_qwen4_window_end::complete};
    if (!state || !request || !request->is_current || request->count > max_steps || request->n_eog > max_eog ||
        (request->n_eog && !request->eog_tokens) || (request->count && (!stages || !request->undo_rows || !request->n_undo)))
        return status::declined;
    auto & buffers = state->buffers;
    const auto & global = buffers.resources;
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    qwen4_window_profile::provider profile(request->transaction, request->count);
#endif
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    profile.reused = state->commands.profile_window_reused();
#endif
    if (!buffers.healthy()) return status::device_lost;
    if (state->issued || !request->is_current(request->user, request->prefix_revision)) return status::declined;

    const auto id = state->key(request->transaction, request->prefix_revision);
    const auto & selector = state->exact;
    plan schedule{id, {}, request->count, selector.vocabulary, 0, request->older, request->previous, request->n_eog, {}};
    if (request->sampling) {
        schedule.ranking = ranked_plan{request->seed_generation, request->sampling->top_p, request->sampling->temperature,
                                        request->sampling->draws};
    }
    if (request->n_eog) std::copy_n(request->eog_tokens, request->n_eog, schedule.eog_tokens.begin());
    std::array<graph_stage, max_steps> graphs{};
    std::array<storage::row_copy, max_steps> outputs{};
    std::array<storage::row_copy, storage::max_window_rows> rows{};
    std::vector<webgpu_finite_kv::checkpoint_copy> sidecar;
    for (unsigned i = 0; i < request->count; ++i) {
        const auto & stage = stages[i];
        if (stage.position < 0 || !stage.upload_inputs ||
            !get_range(buffers, stage.logits, 0, buffers.logits_bytes, wgpu::BufferUsage::CopySrc,
                                           outputs[i]) || outputs[i].buffer.Get() == buffers.logits.Get() ||
            outputs[i].buffer.Get() == buffers.undo.Get()) return status::declined;
        schedule.phases[i] = {stage.graph_generation, uint32_t(stage.position), 0, stage.expected_batches};
        graphs[i] = {stage.graph, stage.embedding, stage.ple, stage.logits,
                     stage.upload_inputs, stage.upload_user, stage.recorded};
    }
    if (request->count) {
        size_t undo_bytes;
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        qwen4_window_profile::phase undo(profile, profile.undo_us);
#endif
        if (!check_snapshot_rows(&buffers, request->undo_rows, request->n_undo, rows, storage::max_window_undo_bytes) ||
            !check_finite_checkpoint(buffers, {rows.data(), request->n_undo}, sidecar, undo_bytes) ||
            !begin_use(&buffers, buffers.producer)) return status::declined;
        if (!ensure_undo(buffers, undo_bytes)) return status::declined;
    }

    snapshot_request snapshot{buffers, rows, request->n_undo, sidecar, *request};
    const auto is_live = +[](void * user, const identity & current) -> bool {
        const auto & input = static_cast<const snapshot_request *>(user)->request;
        return input.is_current(input.user, current.prefix_revision);
    };
    queue_window::submission submitted = queue_window::submission::rejected;
    try {
        submitted = state->commands.submit(
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            profile,
#endif
            schedule, request->seed_generation, {graphs.data(), request->count},
            +[](void * user, const wgpu::CommandEncoder & encoder) -> bool {
                const auto & input = *static_cast<const snapshot_request *>(user);
                encode_checkpoint(input.buffers, encoder, {input.rows.data(), input.count}, input.sidecar);
                return true;
            },
            is_live, &snapshot, buffers.logits);
    } catch (const std::exception &) {
        if (state->commands.checkpoint_ordered(id)) submitted = queue_window::submission::needs_retirement;
        else state->commands.retire(id);
    }
    if (submitted == queue_window::submission::rejected) return buffers.healthy() ? status::declined : status::device_lost;

    state->issued = id;
    state->is_current = request->is_current;
    state->user = request->user;
    state->outputs = std::move(outputs);
    state->backup_ordered = state->commands.checkpoint_ordered(id);
    state->certified = false;
    state->scheduled = request->count;
    state->evaluated = 0;
    state->captured = 0;
    state->retained = 0;
    state->retained_buffer = {};
    if (state->backup_ordered) {
        buffers.rows = std::move(rows);
        buffers.row_count = request->n_undo;
        buffers.finite_checkpoint = std::move(sidecar);
        buffers.state = storage::phase::backed_up;
    }
    result->device_epoch = id.device_epoch;
    result->transaction = id.transaction;
    result->seed_generation = request->seed_generation;

    if (submitted == queue_window::submission::pending) {
        try {
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            qwen4_window_profile::phase collect(profile, profile.collect_us);
#endif
            const auto outcome = state->commands.collect(
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
                profile,
#endif
                id, is_live, &snapshot);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            collect.finish();
#endif
            if (outcome.base) result->base_token = result->ids[0] = int32_t(*outcome.base);
            if (outcome.prefix) {
                const auto & prefix = *outcome.prefix;
                state->certified = true;
                state->evaluated = result->evaluated = prefix.completed;
                state->captured = outcome.captured;
                for (unsigned i = 0; i < prefix.completed; ++i) result->ids[i] = int32_t(prefix.inputs[i]);
                result->ids[prefix.completed] = int32_t(prefix.next);
                if (outcome.ranks) {
                    result->ids[prefix.completed] = -1;
                    for (unsigned i = 0; i <= prefix.completed; ++i) {
                        const auto & packet = (*outcome.ranks)[i];
                        auto & row = result->ranks[i];
                        row.count = packet[2];
                        for (unsigned j = 0; j < row.count; ++j)
                            row.entries[j] = {packet[4 + j * 2], packet[5 + j * 2]};
                    }
                }
                result->end = static_cast<ggml_webgpu_qwen4_window_end>(prefix.terminal);
                return status::ready;
            }
        } catch (const std::exception &) {
            // The physical checkpoint remains owned by this lease.
        }
    }
    return buffers.healthy() ? status::invalid_receipt : status::device_lost;
}

static void retire_issued(window & state) {
    GGML_ASSERT(state.issued && state.commands.retire(*state.issued));
    state.issued.reset();
    state.outputs = {};
    state.is_current = nullptr;
    state.user = nullptr;
    state.backup_ordered = false;
}

static settled settle_impl(window * state, uint64_t transaction, uint32_t accepted) {
    using namespace webgpu_qwen4_device_storage;
    if (!state) return settled::failed;
    auto & buffers = state->buffers;
    const auto & global = buffers.resources;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->issued || state->issued->transaction != transaction || !state->commands.owns(*state->issued) || !buffers.healthy() ||
        (state->backup_ordered && !state->commands.checkpoint_confirmed(*state->issued)) ||
        !state->is_current(state->user, state->issued->prefix_revision) ||
        (accepted && (state->retained || !state->certified || accepted > state->evaluated))) return settled::failed;

    if (accepted && (accepted == state->captured || accepted == state->scheduled)) {
        if (!buffers.can_encode(buffers.producer) || buffers.state != storage::phase::backed_up ||
            buffers.logits.Get() == buffers.published.Get()) return settled::failed;
        if (accepted != state->captured) {
            // The verified final scheduled row cannot have been overwritten
            // by another stage's frozen inputs. Keep the original fallback.
            const auto & row = state->outputs[accepted - 1];
            const auto encoder = global.device.CreateCommandEncoder();
            if (!encoder) return settled::failed;
            encoder.CopyBufferToBuffer(row.buffer, row.offset, buffers.logits, 0, row.bytes);
            if (!state->commands.encode_capture_stamp(*state->issued, encoder) || !finish_copy(buffers, encoder))
                return settled::failed;
        }
        // Retain provisionally. CPU validation and metadata publication can
        // still fail, so keep the live checkpoint and its bindings until accept.
        state->retained = transaction;
        state->retained_buffer = buffers.logits;
        return settled::retained;
    }
    if (state->backup_ordered && !restore(&buffers, buffers.producer)) return settled::failed;
    retire_issued(*state);
    state->retained = 0;
    state->retained_buffer = {};
    return accepted ? settled::replay_required : settled::restored;
}

static settled settle(window * state, uint64_t transaction, uint32_t accepted) {
    try {
        return settle_impl(state, transaction, accepted);
    } catch (const std::exception &) {
        return settled::failed;
    }
}

static void publish_retained(window * state, uint64_t transaction) noexcept {
    using namespace webgpu_qwen4_device_storage;
    GGML_ASSERT(state);
    auto & buffers = state->buffers;
    std::lock_guard<std::recursive_mutex> lock(buffers.resources.mutex);
    // The context has just published CPU metadata under its exclusive lease.
    // No GPU work or callback into those now-advanced positions belongs here.
    GGML_ASSERT(state->issued && state->issued->transaction == transaction && state->retained == transaction &&
                state->retained_buffer && buffers.state == storage::phase::backed_up);
    release_rows(buffers);
    buffers.state = storage::phase::accepted;
    retire_issued(*state);
}

static bool destroy(window * state) {
    if (!state) return true;
    const std::unique_ptr<window> owned(state);
    std::lock_guard<std::recursive_mutex> lock(state->buffers.resources.mutex);
    if (state->exact.window_owner != state || state->buffers.window_owner != state) return false;
    const bool retired = !state->issued || settle(state, state->issued->transaction, 0) == settled::restored;
    if (retired) {
        state->commands.recycle(state->key(1, 0));
    }
    state->exact.window_owner = state->buffers.window_owner = nullptr;
    return retired;
}

static uint64_t device_epoch(const window * state) {
    if (!state) return 0;
    std::lock_guard<std::recursive_mutex> lock(state->buffers.resources.mutex);
    return state->buffers.healthy() && state->exact.matches(state->owner) ? state->buffers.epoch : 0;
}

static bool supports_ranked(const ggml_webgpu_qwen4_exact_result * selector) {
    return selector && selector->output.supports_ranked_window();
}

static bool has_retained(const window & state, uint64_t transaction) {
    return transaction && state.retained == transaction && state.retained_buffer &&
           state.retained_buffer.Get() == state.buffers.logits.Get() && state.buffers.healthy() && state.exact.matches(state.owner);
}

static bool retained_span(const window * state, uint64_t transaction, ggml_webgpu_qwen4_device_logits_span * span) {
    if (!span) return false;
    *span = {};
    if (!state) return false;
    std::lock_guard<std::recursive_mutex> lock(state->buffers.resources.mutex);
    if (!has_retained(*state, transaction) || !state->issued || state->issued->transaction != transaction ||
        state->buffers.state != storage::phase::backed_up ||
        !state->is_current(state->user, state->issued->prefix_revision)) return false;
    *span = {state->retained_buffer.Get(), 0, state->buffers.logits_bytes};
    return true;
}

static bool read_retained(window * state, uint64_t transaction, float * dst, size_t count) {
    if (!state || !dst) return false;
    std::lock_guard<std::recursive_mutex> lock(state->buffers.resources.mutex);
    return !state->issued && state->buffers.state == storage::phase::accepted && has_retained(*state, transaction) &&
           webgpu_qwen4_device_storage::read_buffer(&state->buffers, state->retained_buffer, dst, count,
                                                    &state->commands.capture_stamp(), transaction);
}

} // namespace webgpu_qwen4_window_registry

const ggml_webgpu_qwen4_window_v4 * ggml_webgpu_qwen4_window_api() {
    using namespace webgpu_qwen4_window_registry;
    static const ggml_webgpu_qwen4_window_v4 api{
        create, destroy, device_epoch, submit_and_wait, settle, retained_span, read_retained,
        qwen4_webgpu_backend::record_stage, qwen4_webgpu_backend::recorded_current,
        qwen4_webgpu_backend::release_stage, publish_retained, supports_ranked,
    };
    return &api;
}

#endif
