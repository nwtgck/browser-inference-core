#include "ggml-webgpu-qwen4-device-storage.h"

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
        const auto & global = *context->global_ctx;
        return ggml_webgpu_device_is_healthy(context->global_ctx) && global.optional_device->generation == epoch &&
            global.device.Get() == device && global.queue.Get() == queue;
    }

    bool can_encode(ggml_backend_t candidate) const {
        return candidate == producer && healthy() && !context->active_command_encoder && !context->active_compute_pass;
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
    if (!producer || producer->iface.get_name != ggml_backend_webgpu_name || !producer->context ||
        !n_vocab || n_vocab > storage::max_vocab) {
        return nullptr;
    }
    const auto ctx = static_cast<ggml_backend_webgpu_context *>(producer->context)->webgpu_ctx;
    if (!ctx || !ctx->global_ctx) {
        return nullptr;
    }
    auto & global = *ctx->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    const size_t bytes = n_vocab * sizeof(float);
    const auto & limits = global.capabilities.limits;
    if (!ggml_webgpu_device_is_healthy(ctx->global_ctx) || !global.optional_device->generation || !global.device || !global.queue ||
        bytes > std::min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) || storage::max_undo_bytes > limits.maxBufferSize) {
        return nullptr;
    }
    auto attempt = ggml_webgpu_checked_create(global, [&] {
        return std::unique_ptr<storage>(new (std::nothrow) storage{
            producer, ctx, global.optional_device->generation, global.device.Get(), global.queue.Get(), bytes,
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
    if (!tensor || !tensor->buffer || !tensor->buffer->context ||
        tensor->buffer->iface.get_base != ggml_backend_webgpu_buffer_get_base || !bytes || bytes % 4 != 0) {
        return false;
    }
    uint64_t logical_bytes;
    using webgpu_checked_tensor_binding::packed_bytes;
    if (!packed_bytes(tensor, logical_bytes) || offset > logical_bytes || bytes > logical_bytes - offset) {
        return false;
    }
    const auto * root = tensor->view_src ? tensor->view_src : tensor;
    const auto fake_base = reinterpret_cast<uintptr_t>(webgpu_ptr_base);
    const auto root_data = reinterpret_cast<uintptr_t>(root->data);
    if (root->buffer != tensor->buffer || root->view_src || root->view_offs || root_data < fake_base ||
        root->type != tensor->type || tensor->view_offs > UINTPTR_MAX - root_data ||
        reinterpret_cast<uintptr_t>(tensor->data) != root_data + tensor->view_offs) {
        return false;
    }
    uint64_t root_bytes;
    if (root != tensor && (!packed_bytes(root, root_bytes) || tensor->view_offs > root_bytes ||
                           logical_bytes > root_bytes - tensor->view_offs)) {
        return false;
    }
    const auto start = root_data + tensor->view_offs - fake_base;
    const auto * allocation = static_cast<const ggml_backend_webgpu_buffer_context *>(tensor->buffer->context);
    const auto & buffer = allocation->buffer;
    if (allocation->global_ctx != state.context->global_ctx || !buffer || (buffer.GetUsage() & usage) != usage ||
        start > tensor->buffer->size || offset > tensor->buffer->size - start) {
        return false;
    }
    const size_t physical = start + offset;
    if (physical % 4 != 0 || bytes > tensor->buffer->size - physical ||
        physical > buffer.GetSize() || bytes > buffer.GetSize() - physical) {
        return false;
    }
    range = {buffer, physical, bytes, 0};
    return true;
}

static bool finish_copy(storage & state, wgpu::CommandEncoder commands) {
    const auto command = commands.Finish();
    if (!command || !state.healthy()) {
        return false;
    }
    state.context->global_ctx->queue.Submit(1, &command);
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
    const auto & finite = state.context->global_ctx->finite_kv;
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
    auto & global = *state.context->global_ctx;
    if (state.state != storage::phase::empty || !state.can_encode(state.producer) ||
        bytes > std::min<uint64_t>(storage::max_checkpoint_bytes, global.capabilities.limits.maxBufferSize)) return false;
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
    auto & global = *state->context->global_ctx;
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
            selector->context->global_ctx != state->context->global_ctx ||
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
    auto & global = *state->context->global_ctx;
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
            selector->captured_generation == generation || selector->context->global_ctx != state->context->global_ctx) return false;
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
    std::lock_guard<std::recursive_mutex> lock(state->context->global_ctx->mutex);
    if (!state->can_encode(producer) || state->logits.Get() == state->published.Get() || state->row_count != 0 ||
        state->state == storage::phase::backed_up || state->state == storage::phase::captured) return false;
    state->state = storage::phase::empty;
    return true;
}

static bool retire_suppressed(storage * state, ggml_backend_t producer) {
    if (!state) return false;
    std::lock_guard<std::recursive_mutex> lock(state->context->global_ctx->mutex);
    if (!state->can_encode(producer) || state->state != storage::phase::captured) return false;
    release_rows(*state);
    state->state = storage::phase::restored;
    return true;
}

static bool restore(storage * state, ggml_backend_t producer) {
    if (!state || producer != state->producer) return false;
    auto & global = *state->context->global_ctx;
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
    std::lock_guard<std::recursive_mutex> lock(state->context->global_ctx->mutex);
    if (state->state == storage::phase::captured) {
        release_rows(*state);
        state->state = storage::phase::accepted;
    }
}

static void publish_logits(storage * state, ggml_webgpu_qwen4_exact_result * selector, uint64_t generation) {
    GGML_ASSERT(state && selector && generation);
    std::lock_guard<std::recursive_mutex> lock(state->context->global_ctx->mutex);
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
    std::lock_guard<std::recursive_mutex> lock(state->context->global_ctx->mutex);
    return state->can_encode(state->producer) && selector->matches(owner) && selector->producer == state->producer &&
        state->published_generation == generation &&
        selector->output.resume_snapshot(selector->version(next_generation), state->published, state->published_ranked);
}

static bool read_buffer(storage * state, const wgpu::Buffer & source, float * dst, size_t count,
                        const wgpu::Buffer * capture_marker = nullptr, uint64_t transaction = 0) {
    auto & global = *state->context->global_ctx;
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
        if (global.instance.WaitAny(mapping, WEBGPU_RUNTIME_WAIT_TIMEOUT_NS) != wgpu::WaitStatus::Success) {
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
    std::lock_guard<std::recursive_mutex> lock(state->context->global_ctx->mutex);
    return state->state == storage::phase::accepted && read_buffer(state, state->logits, dst, count);
}

static bool read_published(storage * state, uint64_t generation, float * dst, size_t count) {
    if (!state || !generation) return false;
    std::lock_guard<std::recursive_mutex> lock(state->context->global_ctx->mutex);
    return state->published_generation == generation && read_buffer(state, state->published, dst, count);
}

} // namespace webgpu_qwen4_device_storage

static const ggml_webgpu_qwen4_device_storage_v1 * ggml_webgpu_qwen4_device_storage_api() {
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

#include "ggml-webgpu-qwen4-window-registry.inc"
