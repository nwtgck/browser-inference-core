#if defined(GGML_WEBGPU_QWEN4_GUARDED_CALL)
#include "ggml-webgpu-qwen4-window-wgsl.inc"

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
        auto & global = *exact.context->global_ctx;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (window || !matches(current)) return false;
        if (exact.idle_window) {
            window = std::move(exact.idle_window);
            return true;
        }
        auto attempt = ggml_webgpu_checked_create(global, [&]() -> std::unique_ptr<queue_window> {
            auto created = std::make_unique<queue_window>();
            return created->prepare(global.device, global.capabilities.limits, qwen4_window_shader, exact_shader, exact.vocabulary)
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

    queue_window::submission submit(plan request, uint64_t seed_generation, std::span<const graph_stage> graphs,
                                    snapshot_fn snapshot, current_fn live, void * user, const wgpu::Buffer & isolated) {
        using status = queue_window::submission;
        auto & global = *exact.context->global_ctx;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (!window || !live || !matches(request.key) || !live(user, request.key) || request.count > max_steps ||
            exact.context->active_command_encoder || exact.context->active_compute_pass ||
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
            // Recoverable optional creation errors leave the stock settlement available.
            auto attempt = ggml_webgpu_checked_create(global, [&] { return window->make_retention(); });
            if (!matches(request.key) || !live(user, request.key)) return status::rejected;
            if (attempt.outcome == ggml_webgpu_optional::Outcome::ready && !attempt.host_exception)
                window->attach_retention(std::move(attempt.pipeline));
        }

        directory_binding directory;
        std::array<phase_binding, max_steps> bindings{};
        if (request.count) {
            const auto & cache = *exact.rows;
            directory = {cache.pipeline, {cache.directory, 0, cache.directory.GetSize()}, {cache.payload, 0, cache.payload.GetSize()}};
            if (cache.resident) {
                directory.ple_shards = {cache.resident->buffers.data(), cache.resident->shard_count};
            }
            for (unsigned i = 0; i < request.count; ++i) {
                const auto & graph = graphs[i];
                auto binding = bind_graph(request, i, graph, cache);
                if (!binding || !graph.recorded || graph.recorded->batches != request.phases[i].batches ||
                    !ggml_backend_webgpu_qwen4_prepare_stage(exact.producer, *graph.recorded, graph.graph,
                                                            request.phases[i].graph_generation, window->gate_for(i))) {
                    return status::rejected;
                }
                bindings[i] = std::move(*binding);
            }
            // Validate every final packet together before the first checkpoint
            // submission. Resource changes after that point need retirement.
            for (unsigned i = 0; i < request.count; ++i) {
                const auto & graph = graphs[i];
                if (!ggml_backend_webgpu_qwen4_stage_current(exact.context, *graph.recorded, exact.producer,
                                                            graph.graph, request.phases[i].graph_generation)) {
                    return status::rejected;
                }
            }
        }

        const auto submitted = window->submit(request, {seed->values, 0, 8}, directory, {bindings.data(), request.count},
            [&](const wgpu::CommandEncoder & encoder) { return snapshot && snapshot(user, encoder); },
            [&](unsigned i, const phase & phase, const qwen4_gpu_admission::selection_range & gate) -> uint32_t {
                const auto & graph = graphs[i];
                if (!graph.upload_inputs(graph.upload_user, exact.producer)) return 0;
                return ggml_backend_webgpu_qwen4_execute_stage(exact.producer, *graph.recorded, graph.graph,
                                                               phase.graph_generation, gate);
            },
            [&] { return matches(request.key) && live(user, request.key); }, isolated,
            ranked ? ranked->ranker : nullptr, ranked ? ranked->packets : wgpu::Buffer{});
        if (submitted == status::pending) queued_seed = {seed_generation, seed->tag};
        return submitted;
    }

    result collect(const identity & current, current_fn live, void * user) {
        auto & global = *exact.context->global_ctx;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (!window || !live || !queued_seed) return {};
        auto result = window->collect(current, global.instance, WEBGPU_RUNTIME_WAIT_TIMEOUT_NS,
            [&] { return matches(current) && live(user, current); });
        if (!result.base) return {};
        const auto seed = *queued_seed;
        queued_seed.reset();
        return exact.output.finish(exact.version(seed.generation), stamp(seed.tag, *result.base)) ? result : qwen4_provider_window::result{};
    }

    bool retire(const identity & issued) {
        auto & global = *exact.context->global_ctx;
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
        return exact.matches(id.owner) && id.device_epoch == exact.device_epoch && id.queue == exact.context->global_ctx->queue.Get() &&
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
};

} // namespace qwen4_provider_window
#endif
