#if defined(GGML_WEBGPU_QWEN4_EXACT_GREEDY) && defined(__EMSCRIPTEN__) && defined(__wasm64__) && \
    defined(GGML_WEBGPU_QWEN4_T1_PLAN)
#include "ggml-webgpu-qwen4-exact.h"
#include "ggml-webgpu-qwen4-exact-output.hpp"
#include "ggml-webgpu-qwen4-exact-wgsl.inc"
#include "ggml-webgpu-qwen4-window-provider.hpp"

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
        const auto & global = *context->global_ctx;
        return candidate == owner && global.optional_device && global.optional_device->control.healthy() &&
               global.optional_device->generation == device_epoch;
    }

    qwen4_exact_greedy::generation version(uint64_t generation) const {
        return {owner, context->global_ctx->device.Get(), device_epoch, generation};
    }
};

// The cache owns one payload. On a miss the receipt clears execution and
// the candidate's input tensors are left untouched.
static constexpr const char * qwen4_exact_scatter = R"WGSL(
struct Params {
    stamp: u32, expected: u32, embd_count: u32, ple_count: u32,
    src_embd: u32, src_ple: u32, dst_embd: u32, dst_ple: u32,
    verify_backup: u32, pad1: u32, pad2: u32, pad3: u32,
}
@group(0) @binding(0) var<storage, read> selector: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> dest: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read_write> receipt: array<u32>;
@group(0) @binding(5) var<storage, read> progress: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let backed_up = params.verify_backup == 0u || progress[0] == selector[1];
    let valid = backed_up && selector[0] == params.expected && selector[1] == params.stamp;
    let column = gid.x;
    if (column == 0u) {
        receipt[0] = selector[0];
        receipt[1] = selector[1];
        receipt[2] = u32(valid);
        receipt[3] = u32(valid);
    }
    if (!valid) { return; }
    if (column < params.embd_count) {
        dest[params.dst_embd + column] = source[params.src_embd + column];
    }
    if (column < params.ple_count) {
        dest[params.dst_ple + column] = source[params.src_ple + column];
    }
}
)WGSL";

static ggml_webgpu_qwen4_exact_result * ggml_webgpu_qwen4_exact_create(
        ggml_backend_t backend, const void * owner, uint32_t capacity) {
    if (!backend || backend->iface.get_name != ggml_backend_webgpu_name || !backend->context ||
        !owner || !capacity || capacity > 248320) return nullptr;
    const auto context = static_cast<ggml_backend_webgpu_context *>(backend->context)->webgpu_ctx;
    if (!context || !context->global_ctx || !context->global_ctx->optional_device) return nullptr;
    auto & global = *context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    const auto created = [&] () -> std::unique_ptr<ggml_webgpu_qwen4_exact_result> {
        auto result = std::unique_ptr<ggml_webgpu_qwen4_exact_result>(new (std::nothrow)
            ggml_webgpu_qwen4_exact_result{
                backend, context, owner, global.optional_device->generation, {}, {}, {}, {}, {}, {}});
        if (!result || !result->output.prepare(owner, result->device_epoch, global.instance, global.device, capacity,
                                               WEBGPU_RUNTIME_WAIT_TIMEOUT_NS, exact_shader)) return nullptr;
        result->vocabulary = capacity;
        wgpu::ShaderSourceWGSL code;
        code.code = qwen4_exact_scatter;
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
    const auto buffer = logits->view_src ? logits->view_src->buffer : logits->buffer;
    if (!buffer || !buffer->context || buffer->iface.get_tensor != ggml_backend_webgpu_buffer_get_tensor) return std::nullopt;
    const auto * allocation = static_cast<const ggml_backend_webgpu_buffer_context *>(buffer->context);
    if (allocation->global_ctx != state->context->global_ctx) return std::nullopt;

    const size_t offset = ggml_webgpu_tensor_offset(logits);
    const size_t bytes = ggml_nbytes(logits);
    if (offset < logits->view_offs || offset > buffer->size || bytes > buffer->size - offset) return std::nullopt;
    return qwen4_exact_logits_range{allocation->buffer, offset, uint32_t(logits->ne[0])};
}

static bool ggml_webgpu_qwen4_exact_enqueue(ggml_webgpu_qwen4_exact_result * state,
        ggml_backend_t producer, const void * owner, const ggml_tensor * logits, uint64_t generation) {
    const auto range = ggml_webgpu_qwen4_exact_range(state, producer, logits);
    if (!range) return false;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    const auto version = state->version(generation);
    return state->output.enqueue(version, range->storage, range->offset, range->vocab);
}

// Caller holds the provider mutex and has checked the device and owner.
static bool ggml_webgpu_qwen4_prepare_compact_ranker(ggml_webgpu_qwen4_exact_result & state) {
    if (!state.compact_attempted) {
        state.compact_attempted = true;
        auto attempt = ggml_webgpu_checked_create(*state.context->global_ctx, [&] { return state.output.prepare_compact(); });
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
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    return ggml_webgpu_qwen4_prepare_compact_ranker(*state) && state->matches(owner) && state->output.select_compact(
        state->version(generation), range->storage, range->offset, range->vocab, entries);
}

static bool ggml_webgpu_qwen4_exact_prepare_staged_compact(ggml_webgpu_qwen4_exact_result * state, const void * owner) {
    if (!state) return false;
    auto & global = *state->context->global_ctx;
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
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    return state->staged_compact_ready && state->matches(owner) &&
        state->output.enqueue(state->version(generation), range->storage, range->offset, range->vocab, true);
}

static bool ggml_webgpu_qwen4_exact_collect(ggml_webgpu_qwen4_exact_result * state,
        const void * owner, uint64_t generation, uint32_t * token) {
    if (!state || !token) return false;
    auto & global = *state->context->global_ctx;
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
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    const auto token = state->output.after_enqueue(state->version(generation));
    if (!token || cache_token >= token->vocab || state->staged_generation == generation) return false;

    const auto & limits = global.capabilities.limits;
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
#if defined(GGML_WEBGPU_QWEN4_GUARDED_CALL)
    if (!state || consumer != state->producer || !graph) return GGML_STATUS_FAILED;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner) || state->staged_generation != generation || state->backup_generation != generation ||
        state->submitted_generation == generation || !state->output.after_enqueue(state->version(generation))) {
        return GGML_STATUS_FAILED;
    }
    const qwen4_gpu_admission::selection_range ready{global.device.Get(), state->scatter_header, 0, state->progress, 4};
    state->submitted_batches = 0;
    const auto result = ggml_backend_webgpu_graph_compute_guarded(
        consumer, graph, ready, graph->bicore_qwen4_t1_generation, &state->submitted_batches);
    if (result == GGML_STATUS_SUCCESS) {
        if (state->submitted_batches == 0 || state->submitted_batches + 2 > qwen4_exact_greedy::completion_word_limit) {
            return GGML_STATUS_FAILED;
        }
        state->submitted_generation = generation;
    }
    return result;
#else
    GGML_UNUSED(state);
    GGML_UNUSED(consumer);
    GGML_UNUSED(owner);
    GGML_UNUSED(generation);
    GGML_UNUSED(graph);
    return GGML_STATUS_FAILED;
#endif
}

static bool ggml_webgpu_qwen4_exact_collect_staged(ggml_webgpu_qwen4_exact_result * state,
        const void * owner, uint64_t generation, ggml_webgpu_qwen4_staged_selection * result) {
    if (!state || !result) return false;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    return state->matches(owner) && state->submitted_generation == generation && state->captured_generation == generation &&
        state->output.collect_staged(state->version(generation), state->scatter_header, state->progress,
                                     state->submitted_batches + 2, state->scatter_mailbox, *result);
}

static bool ggml_webgpu_qwen4_exact_read(ggml_webgpu_qwen4_exact_result * state,
        const void * owner, uint64_t generation, float * destination, size_t bytes) {
    if (!state) return false;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    if (!state->matches(owner)) return false;
    const auto staging = global.get_tensor_staging_buf;
    return state->output.read_raw(state->version(generation), destination, bytes, staging);
}

static bool ggml_webgpu_qwen4_exact_completed(ggml_webgpu_qwen4_exact_result * state,
        const void * owner, uint64_t generation) {
    if (!state) return false;
    auto & global = *state->context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    return state->matches(owner) && state->output.completed(state->version(generation));
}

#include "ggml-webgpu-qwen4-row-directory.inc"
#include "ggml-webgpu-qwen4-window-adapter.inc"

static const ggml_webgpu_qwen4_exact_v1 * ggml_webgpu_qwen4_exact() {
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
#endif
