#pragma once

namespace qwen4_attention_gate_cases {

static void encoded(bool strided, const std::filesystem::path & shader_directory) {
    constexpr int width = 256;
    constexpr int heads = 16;
    constexpr int values = width * heads;
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    ggml_context_ptr ctx{
        ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true})};
    BICORE_CHECK(ctx);
    auto * projection = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2 * values, 1);
    auto * attention = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, values, 1);
    ggml_set_input(projection);
    ggml_set_input(attention);
    auto * gate = ggml_view_3d(ctx.get(), projection, width, heads, 1, 2 * width * sizeof(float),
                               2 * values * sizeof(float), width * sizeof(float));
    if (!strided) {
        gate = ggml_cont_2d(ctx.get(), gate, values, 1);
    }
    auto * sigmoid = ggml_sigmoid(ctx.get(), gate);
    auto * flattened = strided ? ggml_reshape_2d(ctx.get(), sigmoid, values, 1) : sigmoid;
    auto * result = ggml_mul(ctx.get(), attention, flattened);
    ggml_set_output(result);
    auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, result);
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{ggml_gallocr_new(&gpu.type),
                                                                                ggml_gallocr_free};
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));

    commands = {};
    commands.validate_storage_usage = true;
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
    drain_queue(gpu.context->global_ctx->queue.Get());
    BICORE_CHECK(commands.dispatches.size() == (strided ? 2 : 3));

    const auto & dispatch = commands.dispatches[strided ? 0 : 1];
    const auto & groups = gpu.context->bind_group_cache.slots;
    const auto packet = std::find_if(groups.begin(), groups.end(), [&](const auto & slot) {
        return slot.group && slot.group.Get()->id == dispatch.group;
    });
    BICORE_CHECK(packet != groups.end());
    if (strided) {
        BICORE_CHECK(packet->bindings.size() == 3);
        BICORE_CHECK(packet->bindings[0].buffer.Get() == ggml_webgpu_tensor_buf(projection).Get());
        const auto & uniform = packet->bindings.back();
        std::array<uint32_t, 10> words{};
        std::memcpy(words.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(words));
        BICORE_CHECK(words[0] == values &&
                     words[1] == ggml_webgpu_tensor_misalignment(gpu.context, gate) / sizeof(float));
        BICORE_CHECK(words[3] == 1 && words[4] == 2 * width && words[5] == 2 * values);
        BICORE_CHECK(words[7] == width && words[8] == heads && words[9] == 1);
    }
    std::ofstream shader(shader_directory / (strided ? "qwen4-gate-strided.wgsl" : "qwen4-gate-contiguous.wgsl"));
    shader << packet->pipeline.Get()->code;
    BICORE_CHECK(shader.good());
}

enum class Layout { separate, inplace, partial_overlap, observed, cold_reader, unmarked, rejected };

static void fused(Layout layout, const std::filesystem::path & shader_directory = {}) {
    constexpr int width = 256;
    constexpr int heads = 16;
    constexpr int values = width * heads;
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    const auto memory = transfer_cases::Memory(ggml_init({128 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2 * values);
    auto * activation = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    auto * projection = ggml_mul_mat(ctx, weights, activation);
    auto * attention = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, values, 1);
    auto * gate = ggml_view_3d(ctx, projection, width, heads, 1, 2 * width * sizeof(float), 2 * values * sizeof(float),
                               width * sizeof(float));
    auto * sigmoid = ggml_sigmoid(ctx, gate);
    if (layout != Layout::unmarked) {
        sigmoid->op_params[1] = webgpu_qwen4_attention_gate::sigmoid_hint;
    }
    auto * flattened = ggml_reshape_2d(ctx, sigmoid, values, 1);
    auto * result = ggml_mul(ctx, attention, flattened);
    if (layout != Layout::unmarked) {
        result->src[2] = gate;
    }
    ggml_set_output(result);
    if (layout == Layout::observed) {
        ggml_set_output(flattened);
    }
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, result);
    const int stop = graph->n_nodes;
    const int start = stop - 3;
    BICORE_CHECK(graph->nodes[start] == sigmoid && graph->nodes[start + 1] == flattened &&
                 graph->nodes[start + 2] == result);
    if (layout == Layout::cold_reader) {
        auto * reader = ggml_dup(ctx, attention);
        ggml_set_output(reader);
        ggml_build_forward_expand(graph, reader);
        on_wait_once = [reader, flattened] { reader->src[0] = flattened; };
    }
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    ggml_backend_buffer_set_usage(storage.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (layout == Layout::inplace) {
        result->data = attention->data;
    } else if (layout == Layout::partial_overlap) {
        result->data = static_cast<char *>(attention->data) + sizeof(float);
    }
    auto slice = ggml_graph_view(graph, start, graph->n_nodes);
    if (layout == Layout::partial_overlap) {
        webgpu_fusion_view_sources views(slice);
        BICORE_CHECK(!webgpu_qwen4_attention_gate::plan(gpu.context, slice, 0, views));
        return;
    }
    if (layout == Layout::rejected) {
        inject = WGPUErrorType_Validation;
    }
    const auto compute = [&] {
        commands = {};
        commands.validate_storage_usage = true;
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
    };
    compute();
    const bool combined = layout == Layout::inplace || layout == Layout::separate;
    const size_t expected = combined ? 1 : layout == Layout::cold_reader ? 3 : 2;
    BICORE_CHECK(commands.dispatches.size() == expected);
    BICORE_CHECK(!on_wait_once && inject == WGPUErrorType_NoError);
    if (layout == Layout::cold_reader || layout == Layout::rejected) {
        const auto previous_pushes = pushes;
        compute();
        BICORE_CHECK(commands.dispatches.size() == expected && pushes == previous_pushes);
    }
    const auto & slots = gpu.context->bind_group_cache.slots;
    for (const auto & dispatch : commands.dispatches) {
        const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
            return slot.group && slot.group.Get()->id == dispatch.group;
        });
        BICORE_CHECK(packet != slots.end());
        if (combined) {
            BICORE_CHECK(packet->pipeline.Get()->name == "qwen4_attention_gate" && packet->bindings.size() == 2);
            const auto & arena = packet->bindings.front();
            const auto & uniform = packet->bindings.back();
            BICORE_CHECK(arena.buffer.Get() == ggml_webgpu_tensor_buf(projection).Get());
            std::array<uint32_t, 3> offsets{};
            std::memcpy(offsets.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(offsets));
            const ggml_tensor * tensors[] = {gate, attention, result};
            for (size_t i = 0; i < std::size(tensors); ++i) {
                BICORE_CHECK(arena.offset + offsets[i] * sizeof(float) == ggml_webgpu_tensor_offset(tensors[i]));
            }
            BICORE_CHECK(dispatch.x == values / 64 && dispatch.y == 1 && dispatch.z == 1);
        }
        if (!shader_directory.empty()) {
            const auto prefix = combined ? "qwen4-gate-fused-" : "qwen4-gate-unfused-";
            const auto index = &dispatch - commands.dispatches.data();
            std::ofstream shader(shader_directory / (prefix + std::to_string(index) + ".wgsl"));
            shader << packet->pipeline.Get()->code;
            BICORE_CHECK(shader.good());
        }
    }
}

static void fusion(const std::filesystem::path & shader_directory) {
    fused(Layout::separate, shader_directory);
    fused(Layout::unmarked, shader_directory);
    for (const auto layout :
         {Layout::inplace, Layout::partial_overlap, Layout::observed, Layout::cold_reader, Layout::rejected}) {
        fused(layout);
    }
}

} // namespace qwen4_attention_gate_cases
