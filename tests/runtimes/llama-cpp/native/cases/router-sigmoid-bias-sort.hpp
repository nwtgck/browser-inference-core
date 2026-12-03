#pragma once

namespace router_sigmoid_bias_sort_cases {

enum class Test {
    separate,
    inplace,
    add_reader,
    add_output,
    raw_view,
    cold_consumer,
    low_shared_memory,
    equal_inputs,
    rejected_pipeline,
};

static void run(Test test) {
    constexpr int experts = 128, selected_experts = 8;
    constexpr uint64_t shared_bytes = experts * (sizeof(float) + sizeof(uint32_t));
    constexpr std::string_view separate_name = "router_sigmoid_bias_sort";
    constexpr std::string_view inplace_name = "router_sigmoid_bias_sort_inplace";
    const bool inplace = test == Test::inplace;
    const bool fused = test == Test::separate || inplace;
    const auto expected_name = inplace ? inplace_name : separate_name;

    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & limits = gpu.context->global_ctx->capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 128u * 1024 * 1024;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 1024;
    limits.maxComputeWorkgroupStorageSize = test == Test::low_shared_memory ? shared_bytes - 1 : shared_bytes;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 64u * 1024 * 1024; };
    transfer_cases::Memory weights(ggml_init({64u * 1024, nullptr, true}), ggml_free);
    transfer_cases::Memory memory(ggml_init({64u * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(weights && memory);
    auto * input = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, experts);
    auto * bias = test == Test::equal_inputs ? input : ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, experts);
    ggml_set_input(input);
    ggml_set_input(bias);
    transfer_cases::Buffer fixed(ggml_backend_alloc_ctx_tensors(weights.get(), &gpu.backend), ggml_backend_buffer_free);
    BICORE_CHECK(fixed);

    auto * m = memory.get();
    auto * logits = inplace ? ggml_cont(m, input) : input;
    auto * probability = ggml_sigmoid(m, logits);
    auto * biased = ggml_add(m, probability, bias);
    auto * sorted = ggml_argsort(m, biased, GGML_SORT_ORDER_DESC);
    auto * ids = ggml_view_2d(m, sorted, selected_experts, 1, sorted->nb[1], 0);
    auto * selected = ggml_get_rows(m, ggml_reshape_3d(m, probability, 1, experts, 1), ids);
    ggml_set_output(probability);
    ggml_set_output(sorted);
    ggml_set_output(selected);
    if (test == Test::add_output) {
        ggml_set_output(biased);
    }
    auto * graph = ggml_new_graph_custom(m, 64, false);
    ggml_build_forward_expand(graph, selected);
    ggml_tensor * copy = nullptr;
    if (test == Test::add_reader || test == Test::raw_view || test == Test::cold_consumer) {
        auto * reader = test == Test::cold_consumer ? input : biased;
        if (test == Test::raw_view) {
            reader = ggml_view_tensor(m, biased);
            reader->op = GGML_OP_NONE;
            reader->src[0] = nullptr;
        }
        copy = ggml_dup(m, reader);
        ggml_set_output(copy);
        ggml_build_forward_expand(graph, copy);
        if (test == Test::raw_view) {
            BICORE_CHECK(reader->view_src == biased && ggml_hash_contains(&graph->visited_hash_set, reader));
        }
    }
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));
    const bool exact_inplace = ggml_webgpu_tensor_buf(logits).Get() == ggml_webgpu_tensor_buf(probability).Get() &&
                               ggml_webgpu_tensor_offset(logits) == ggml_webgpu_tensor_offset(probability);
    BICORE_CHECK(exact_inplace == inplace);

    unsigned attempts = 0;
    if (test == Test::cold_consumer) {
        on_wait_once = [&] { copy->src[0] = biased; };
    }
    resources.before_compute_pipeline_create = [&](const std::string & name) {
        if (name == separate_name || name == inplace_name) {
            ++attempts;
            if (test == Test::rejected_pipeline) {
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

        const auto bound = [](const webgpu_bind_group_cache::slot & slot, size_t index, const ggml_tensor * tensor) {
            const auto & binding = slot.bindings.at(index);
            BICORE_CHECK(binding.binding_index == index &&
                         binding.buffer.Get() == ggml_webgpu_tensor_buf(tensor).Get());
            BICORE_CHECK(binding.offset == ggml_webgpu_tensor_offset(tensor) && binding.size == ggml_nbytes(tensor));
        };
        const auto & slots = gpu.context->bind_group_cache.slots;
        std::vector<std::string_view> stages;
        bool saw_selected = false;
        for (const auto & dispatch : commands.dispatches) {
            const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
                return entry.group && entry.group.Get()->id == dispatch.group;
            });
            BICORE_CHECK(slot != slots.end() && slot->pipeline.Get()->id == dispatch.pipeline);
            const std::string_view name = slot->pipeline.Get()->name;
            if (name == separate_name || name == inplace_name) {
                BICORE_CHECK(fused && name == expected_name && !saw_selected);
                BICORE_CHECK(!dispatch.arguments && dispatch.x == 1 && dispatch.y == 1 && dispatch.z == 1);
                BICORE_CHECK(slot->bindings.size() == (inplace ? 4u : 5u));
                bound(*slot, 0, logits);
                bound(*slot, 1, bias);
                if (!inplace) {
                    bound(*slot, 2, probability);
                }
                bound(*slot, inplace ? 2 : 3, sorted);
                stages.push_back(name);
            } else if (name.starts_with("SIGMOID_f32") || name.starts_with("ADD_f32") || name.starts_with("argsort_")) {
                stages.push_back(name);
            } else if (name.starts_with("get_rows_f32")) {
                BICORE_CHECK(!saw_selected);
                bound(*slot, 0, probability);
                bound(*slot, 1, ids);
                bound(*slot, 2, selected);
                saw_selected = true;
            }
        }
        BICORE_CHECK(saw_selected);
        if (fused) {
            BICORE_CHECK(stages == std::vector<std::string_view>{expected_name});
        } else {
            BICORE_CHECK(stages.size() == 3 && stages[0].starts_with("SIGMOID_f32") &&
                         stages[1].starts_with("ADD_f32") && stages[2].starts_with("argsort_"));
        }
    };
    compute();
    if (test == Test::cold_consumer) {
        BICORE_CHECK(!on_wait_once && copy->src[0] == biased);
    }
    if (test == Test::rejected_pipeline || test == Test::cold_consumer) {
        compute(); // Reuse the pipeline decision without dropping a live input edge.
    }
    resources.before_compute_pipeline_create = {};
    BICORE_CHECK(attempts == (fused || test == Test::rejected_pipeline || test == Test::cold_consumer ? 1u : 0u));
}

static void all() {
    for (const auto test :
         {Test::separate, Test::inplace, Test::add_reader, Test::add_output, Test::raw_view, Test::cold_consumer,
          Test::low_shared_memory, Test::equal_inputs, Test::rejected_pipeline}) {
        run(test);
    }
}

} // namespace router_sigmoid_bias_sort_cases
