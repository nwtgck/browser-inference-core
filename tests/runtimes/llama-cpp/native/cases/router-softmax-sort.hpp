#pragma once

namespace router_softmax_sort_cases {

enum class Layout { adjacent, reshape, separate, width_512, ascending, changed_scale, reject_pipeline, cold_change };

static void run(Layout layout, const std::filesystem::path & shaders) {
    constexpr int experts = 256;
    constexpr std::string_view fused_name = "router_softmax_sort_inplace";
    const bool fused = layout == Layout::adjacent || layout == Layout::reshape;
    const bool inplace = layout != Layout::separate;
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & limits = gpu.context->global_ctx->capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 128u * 1024 * 1024;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX =
        layout == Layout::width_512 ? 512 : 1024;
    limits.maxComputeWorkgroupStorageSize = 4096;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 64u * 1024 * 1024; };
    transfer_cases::Memory memory(ggml_init({64u * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * m = memory.get();
    auto * logits = ggml_new_tensor_1d(m, GGML_TYPE_F32, experts);
    ggml_set_input(logits);
    if (!inplace) {
        ggml_set_output(logits); // Keep the allocator from reusing the input range.
    }
    auto * prob = inplace ? ggml_soft_max_inplace(m, logits) : ggml_soft_max(m, logits);
    if (layout == Layout::changed_scale) {
        ggml_set_op_params_f32(prob, 0, 0.5f);
    }
    const auto order = layout == Layout::ascending ? GGML_SORT_ORDER_ASC : GGML_SORT_ORDER_DESC;
    auto * sorted = ggml_argsort(m, prob, order);
    auto * graph = ggml_new_graph_custom(m, 32, false);
    auto * ids = ggml_view_2d(m, sorted, 8, 1, sorted->nb[1], 0);
    ggml_set_output(prob);
    ggml_set_output(sorted);
    if (layout == Layout::adjacent) {
        ggml_build_forward_expand(graph, sorted);
    } else {
        auto * view = ggml_reshape_3d(m, prob, 1, experts, 1);
        auto * selected = ggml_get_rows(m, view, ids);
        ggml_set_output(selected);
        ggml_build_forward_expand(graph, selected);
    }
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));
    BICORE_CHECK(ggml_webgpu_tensor_equal(logits, prob) == inplace);
    if (layout == Layout::cold_change) {
        on_wait_once = [&] { ggml_set_op_params_f32(prob, 0, 0.5f); };
    }
    unsigned attempts = 0;
    resources.before_compute_pipeline_create = [&](const std::string & name) {
        if (name == fused_name) {
            ++attempts;
            if (layout == Layout::reject_pipeline) {
                inject = WGPUErrorType_Validation;
            }
        }
    };

    const auto compute = [&] {
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == commands.executed);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.timestamp_pairs.size() == commands.executed);
#endif
        std::vector<std::string_view> stages;
        bool selected = false;
        for (const auto & dispatch : commands.dispatches) {
            const auto & slots = gpu.context->bind_group_cache.slots;
            const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
                return entry.group && entry.group.Get()->id == dispatch.group;
            });
            BICORE_CHECK(slot != slots.end() && slot->pipeline.Get()->id == dispatch.pipeline);
            const auto pipeline = slot->pipeline.Get();
            const std::string_view name = pipeline->name;
            if (name == fused_name) {
                BICORE_CHECK(fused && !selected && slot->bindings.size() == 3);
                BICORE_CHECK(!dispatch.arguments && dispatch.x == 1 && dispatch.y == 1 && dispatch.z == 1);
                const auto check_binding = [&](const ggml_tensor * tensor, uint32_t index) {
                    const auto & binding = slot->bindings[index];
                    BICORE_CHECK(binding.binding_index == index &&
                                 binding.buffer.Get() == ggml_webgpu_tensor_buf(tensor).Get());
                    BICORE_CHECK(binding.offset == ggml_webgpu_tensor_offset(tensor) &&
                                 binding.size == ggml_nbytes(tensor));
                };
                check_binding(prob, 0);
                check_binding(sorted, 1);
                stages.push_back(name);
                if (!shaders.empty()) {
                    std::ofstream(shaders / "router-softmax-sort.wgsl") << pipeline->code;
                }
            } else if (name.starts_with("soft_max") || name.starts_with("argsort_")) {
                stages.push_back(name);
                if (!shaders.empty() && layout == Layout::reject_pipeline) {
                    std::ofstream(shaders /
                                  (name.starts_with("soft_max") ? "soft-max-stock.wgsl" : "arg-sort-stock.wgsl"))
                        << pipeline->code;
                }
            } else if (name.starts_with("get_rows_f32")) {
                BICORE_CHECK(!selected && slot->bindings[0].buffer.Get() == ggml_webgpu_tensor_buf(prob).Get() &&
                             slot->bindings[0].offset == ggml_webgpu_tensor_offset(prob) &&
                             slot->bindings[1].offset == ggml_webgpu_tensor_offset(ids));
                selected = true;
            }
        }
        BICORE_CHECK(selected == (layout != Layout::adjacent));
        if (fused) {
            BICORE_CHECK(stages == std::vector<std::string_view>{fused_name});
        } else {
            BICORE_CHECK(stages.size() == 2 && stages[0].starts_with("soft_max") && stages[1].starts_with("argsort_"));
        }
    };
    compute();
    if (layout == Layout::cold_change || layout == Layout::reject_pipeline) {
        BICORE_CHECK(!on_wait_once);
        compute();
    }
    resources.before_compute_pipeline_create = {};
    BICORE_CHECK(attempts == (fused || layout == Layout::cold_change || layout == Layout::reject_pipeline ? 1u : 0u));
}

static void all(const std::filesystem::path & shaders) {
    for (const auto layout : {Layout::adjacent, Layout::reshape, Layout::separate, Layout::width_512, Layout::ascending,
                              Layout::changed_scale, Layout::reject_pipeline, Layout::cold_change}) {
        run(layout, shaders);
    }
}

} // namespace router_softmax_sort_cases
