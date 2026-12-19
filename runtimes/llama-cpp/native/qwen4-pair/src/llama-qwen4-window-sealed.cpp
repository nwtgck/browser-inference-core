#if defined(LCB_QWEN4_WINDOW_REGISTRY) && defined(LCB_QWEN4_WINDOW_SEALED_SCHEDULER)

#include "llama-qwen4-context-internal.hpp"

#include "ggml-backend-qwen4-t1.h"
#include "llama-model.h"
#include "llama-qwen4-window-webgpu.h"

#include <algorithm>
#include <array>
#include <memory>

namespace {

struct sealed_scheduler_window final : llama_qwen4_window_plan {
    using frozen_ptr = std::unique_ptr<ggml_backend_qwen4_frozen_stage, decltype(&ggml_backend_qwen4_frozen_free)>;
    using recorded_ptr = std::unique_ptr<ggml_webgpu_qwen4_recorded_stage, void (*)(ggml_webgpu_qwen4_recorded_stage *)>;
    struct lane {
        llm_graph_result_ptr graph;
        frozen_ptr split{nullptr, ggml_backend_qwen4_frozen_free};
        recorded_ptr recorded{nullptr, nullptr};
    };
    std::array<lane, llama_qwen4_window_depth> lanes;
    uint32_t count = 0;

    bool bindings_current() const noexcept override {
        for (uint32_t i = 0; i < count; ++i) {
            if (!ggml_backend_qwen4_frozen_bindings_current(lanes[i].split.get())) return false;
        }
        return count != 0;
    }

    bool undo(const llama_memory_hybrid_idx & memory, const llama_memory_hybrid_idx_context & first, uint32_t count) {
        const auto * attention = memory.get_mem_attn();
        const auto * indexer = memory.get_mem_idx();
        const auto & base_layers = attention->get_layer_ids();
        const auto & index_layers = indexer->get_layer_ids();
        const auto first_slot = attention->get_cells(0).used_max_p1();
        const auto ratio = memory.get_kpool();
        ggml_context_ptr views(ggml_init({ggml_tensor_overhead() * (2 * base_layers.size() + 1), nullptr, true}));
        if (!views || first_slot != indexer->get_cells(0).used_max_p1() || ratio != 4) return false;
        attention_undo.reserve(count * 2 * (base_layers.size() + index_layers.size()));
        const auto append = [&](const ggml_tensor * tensor, uint32_t row) {
            while (tensor && tensor->view_src) tensor = tensor->view_src;
            if (!tensor || tensor->type != GGML_TYPE_F16 || !ggml_is_contiguous(tensor) ||
                tensor->ne[2] != 1 || tensor->ne[3] != 1 || row >= uint64_t(tensor->ne[1])) return false;
            const auto offset = row * tensor->nb[1];
            const bool already_saved = std::any_of(attention_undo.begin(), attention_undo.end(),
                [&](const auto & saved) { return tensor == saved.tensor && offset == saved.offset; });
            if (!already_saved) attention_undo.push_back({tensor, offset, tensor->nb[1]});
            return true;
        };
        for (const auto layer : base_layers) {
            auto * v = first.get_attn()->get_v(views.get(), layer);
            for (uint32_t i = 0; i < count; ++i) {
                if (!append(attention->get_k_storage(layer), first_slot + i) || !append(v, first_slot + i)) {
                    return false;
                }
            }
        }
        for (const auto layer : index_layers) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t row = first_slot + i;
                const uint32_t pool = (row + 1) % ratio ? memory.compact_pool_capacity() : row / ratio;
                if (!append(indexer->get_k_storage(layer), row) || !append(memory.get_compact_pool(layer), pool)) {
                    return false;
                }
            }
        }
        return !attention_undo.empty();
    }
};

} // namespace

std::unique_ptr<llama_qwen4_window_plan> llama_context::seal_qwen4_window_graphs(
        ggml_backend_t producer, const llama_qwen4_window_request & request) {
    if (!qwen4_pending || !qwen4_pending->executing || request.stamp.ticket != qwen4_pending->ticket ||
        request.stamp.epoch != qwen4_device_epoch || !request.count || request.count > llama_qwen4_window_depth ||
        request.views[0] != qwen4_pending->owner.get() || producer != exact_output.backend || n_outputs != 1) {
        return {};
    }
    auto * memory = dynamic_cast<llama_memory_hybrid_idx *>(this->memory.get());
    if (!memory || !memory->has_compact_pool() || !request.views[0]->can_commit_qwen4_kv_append()) return {};
    auto * device = ggml_backend_get_device(producer);
    auto * registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    const auto get = registry ? reinterpret_cast<ggml_webgpu_get_qwen4_window_v4_t>(
        ggml_backend_reg_get_proc_address(registry, GGML_WEBGPU_QWEN4_WINDOW_V4)) : nullptr;
    const auto * provider = get ? get() : nullptr;
    if (!provider || !provider->record_stage || !provider->recorded_current || !provider->release_stage) return {};

    constexpr size_t eog_limit = 16;
    if (!qwen4_window_eog_ready) {
        qwen4_window_eog_ids.clear();
        for (uint32_t id = 0; id < model.vocab.n_tokens(); ++id) {
            if (model.vocab.is_eog(static_cast<llama_token>(id))) {
                qwen4_window_eog_ids.push_back(id);
                if (qwen4_window_eog_ids.size() > eog_limit) break;
            }
        }
        qwen4_window_eog_ready = true;
    }
    if (qwen4_window_eog_ids.size() > eog_limit) return {};

    auto plan = std::make_unique<sealed_scheduler_window>();
    plan->eog = qwen4_window_eog_ids;
    if (!plan->undo(*memory, *request.views[0], request.count)) return {};
    gf_res_prev_active = nullptr;
    for (uint32_t i = 0; i < request.count; ++i) {
        auto * view = request.views[i];
        const auto position = request.stamp.position + static_cast<llama_pos>(i);
        if (!view || view->get_status() != LLAMA_MEMORY_STATUS_SUCCESS || view->get_ubatch().pos[0] != position) return {};
        auto & lane = plan->lanes[i];
        lane.graph = std::make_unique<llm_graph_result>(graph_max_nodes());
        auto * result = lane.graph.get();
        ggml_backend_sched_reset(sched.get());
        auto params = graph_params(result, view->get_ubatch(), view, LLM_GRAPH_TYPE_DEFAULT);
        params.qwen4_input_backend = producer;
        params.qwen4_capture_rows = false;
        auto * graph = model.build_graph(params);
        if (!graph) return {};
        lane.split.reset(ggml_backend_sched_qwen4_freeze(sched.get(), graph, producer));
        if (!lane.split) return {};
        result->set_inputs(&view->get_ubatch());
        if (!result->t_inp_embd || !result->t_qwen4_device_ple || !result->get_logits() ||
            ggml_backend_sched_get_tensor_backend(sched.get(), result->t_inp_embd) != producer ||
            ggml_backend_sched_get_tensor_backend(sched.get(), result->t_qwen4_device_ple) != producer ||
            ggml_backend_sched_get_tensor_backend(sched.get(), result->get_logits()) != producer ||
            !ggml_backend_qwen4_freeze_inputs(lane.split.get())) return {};

        auto & stage = plan->stages[i];
        stage.graph = ggml_backend_qwen4_frozen_graph(lane.split.get());
        stage.embedding = result->t_inp_embd;
        stage.ple = result->t_qwen4_device_ple;
        stage.logits = result->get_logits();
        stage.graph_generation = ggml_backend_qwen4_frozen_generation(lane.split.get());
        stage.position = position;
        stage.upload_inputs = +[](void * user, ggml_backend_t backend) {
            return ggml_backend_qwen4_frozen_upload(static_cast<ggml_backend_qwen4_frozen_stage *>(user), backend);
        };
        stage.upload_user = lane.split.get();
        ++plan->count;
    }
    // A cold shader/resource created for a later stage can invalidate earlier
    // captures. Keep current stages and make one bounded stabilization pass.
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (uint32_t i = 0; i < plan->count; ++i) {
            auto & stage = plan->stages[i];
            if (stage.recorded && provider->recorded_current(producer, stage.graph, stage.graph_generation,
                                                             stage.recorded)) continue;
            auto & owner = plan->lanes[i].recorded;
            owner.reset();
            stage.recorded = nullptr;
            stage.expected_batches = provider->record_stage(producer, stage.graph, stage.graph_generation,
                                                             &stage.recorded);
            owner = sealed_scheduler_window::recorded_ptr(stage.recorded, provider->release_stage);
            if (!stage.recorded || !stage.expected_batches || stage.expected_batches > 67) return {};
        }
        const auto stage_end = plan->stages.begin() + plan->count;
        if (std::all_of(plan->stages.begin(), stage_end, [&](const auto & stage) {
                return provider->recorded_current(producer, stage.graph, stage.graph_generation, stage.recorded);
            })) return plan;
    }
    return {};
}

std::unique_ptr<llama_qwen4_window_device> llama_make_qwen4_window_device(
        llama_context & context, ggml_backend_t producer, ggml_webgpu_qwen4_exact_result * selector) {
    if (!producer || !selector) return {};
    return context.make_qwen4_registry_window(+[](llama_context & ctx, ggml_backend_t backend,
                                                const llama_qwen4_window_request & request) {
        return ctx.seal_qwen4_window_graphs(backend, request);
    });
}

#endif
