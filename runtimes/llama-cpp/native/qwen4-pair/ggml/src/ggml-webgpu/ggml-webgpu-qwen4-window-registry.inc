#include "ggml-webgpu-qwen4-window.h"

struct ggml_webgpu_qwen4_window {
    using storage = ggml_webgpu_qwen4_device_storage;

    ggml_webgpu_qwen4_window(ggml_webgpu_qwen4_exact_result & selector, storage & buffers, const void * owner)
        : exact(selector), buffers(buffers), owner(owner), commands(selector) {}

    qwen4_provider_window::identity key(uint64_t transaction, uint64_t prefix_revision) const {
        const auto & global = *buffers.context->global_ctx;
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
        buffers->context->global_ctx != selector->context->global_ctx) return nullptr;
    std::lock_guard<std::recursive_mutex> lock(buffers->context->global_ctx->mutex);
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
    auto & global = *buffers.context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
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
        submitted = state->commands.submit(schedule, request->seed_generation, {graphs.data(), request->count},
            +[](void * user, const wgpu::CommandEncoder & encoder) -> bool {
                const auto & input = *static_cast<const snapshot_request *>(user);
                encode_checkpoint(input.buffers, encoder, {input.rows.data(), input.count}, input.sidecar);
                return true;
            }, is_live, &snapshot, buffers.logits);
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
            const auto outcome = state->commands.collect(id, is_live, &snapshot);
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
    auto & global = *buffers.context->global_ctx;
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
    std::lock_guard<std::recursive_mutex> lock(buffers.context->global_ctx->mutex);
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
    std::lock_guard<std::recursive_mutex> lock(state->buffers.context->global_ctx->mutex);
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
    std::lock_guard<std::recursive_mutex> lock(state->buffers.context->global_ctx->mutex);
    return state->buffers.healthy() && state->exact.matches(state->owner) ? state->buffers.epoch : 0;
}

static uint32_t record_stage(ggml_backend_t producer, ggml_cgraph * graph, uint64_t generation,
                              ggml_webgpu_qwen4_recorded_stage ** result) {
    if (!result) return 0;
    *result = nullptr;
    try {
        auto stage = ggml_backend_webgpu_qwen4_capture_stage(producer, graph, generation);
        if (!stage) return 0;
        const auto batches = stage->batches;
        *result = stage.release();
        return batches;
    } catch (const std::exception &) {
        return 0;
    }
}

static bool recorded_current(ggml_backend_t producer, const ggml_cgraph * graph, uint64_t generation,
                             const ggml_webgpu_qwen4_recorded_stage * stage) {
    if (!producer || !stage || producer != stage->producer) return false;
    auto & ctx = static_cast<ggml_backend_webgpu_context *>(producer->context)->webgpu_ctx;
    std::lock_guard<std::recursive_mutex> lock(ctx->global_ctx->mutex);
    return ggml_backend_webgpu_qwen4_stage_current(ctx, *stage, producer, graph, generation);
}

static void release_stage(ggml_webgpu_qwen4_recorded_stage * stage) { delete stage; }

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
    std::lock_guard<std::recursive_mutex> lock(state->buffers.context->global_ctx->mutex);
    if (!has_retained(*state, transaction) || !state->issued || state->issued->transaction != transaction ||
        state->buffers.state != storage::phase::backed_up ||
        !state->is_current(state->user, state->issued->prefix_revision)) return false;
    *span = {state->retained_buffer.Get(), 0, state->buffers.logits_bytes};
    return true;
}

static bool read_retained(window * state, uint64_t transaction, float * dst, size_t count) {
    if (!state || !dst) return false;
    std::lock_guard<std::recursive_mutex> lock(state->buffers.context->global_ctx->mutex);
    return !state->issued && state->buffers.state == storage::phase::accepted && has_retained(*state, transaction) &&
           webgpu_qwen4_device_storage::read_buffer(&state->buffers, state->retained_buffer, dst, count,
                                                    &state->commands.capture_stamp(), transaction);
}

} // namespace webgpu_qwen4_window_registry

static const ggml_webgpu_qwen4_window_v4 * ggml_webgpu_qwen4_window_api() {
    using namespace webgpu_qwen4_window_registry;
    static const ggml_webgpu_qwen4_window_v4 api{
        create, destroy, device_epoch, submit_and_wait, settle, retained_span, read_retained,
        record_stage, recorded_current, release_stage, publish_retained, supports_ranked,
    };
    return &api;
}
