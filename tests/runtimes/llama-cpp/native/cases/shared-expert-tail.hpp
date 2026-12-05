#pragma once

namespace shared_expert_tail_cases {

enum class Layout { inplace, separate, partial_overlap, exposed_gate, cold_reader, persistent, rejected };

static void run(Layout layout, const std::filesystem::path & shader_directory = {}) {
    constexpr int64_t width = 2048;
    constexpr int64_t inputs = 16;
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & global = *gpu.context->global_ctx;
    global.capabilities.limits.minUniformBufferOffsetAlignment = 256;
    gpu.context->param_arena.cleanup();
    gpu.context->param_arena.init(global.device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74,
                                  global.capabilities.limits.minUniformBufferOffsetAlignment);
    const auto memory = transfer_cases::Memory(ggml_init({128 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * activation = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inputs);
    auto * gate_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inputs, 1);
    auto * shared_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inputs, width);
    auto * gated = ggml_mul_mat(ctx, gate_weights, activation);
    auto * shared = ggml_mul_mat(ctx, shared_weights, activation);
    auto * routed = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto * sigmoid = ggml_sigmoid(ctx, gated);
    auto * scaled = ggml_mul(ctx, shared, sigmoid);
    auto * output = ggml_add(ctx, routed, scaled);
    ggml_set_output(output);
    if (layout == Layout::exposed_gate) {
        ggml_set_output(gated);
    }
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    const int stop = graph->n_nodes;
    if (layout == Layout::cold_reader) {
        auto * sibling = ggml_dup(ctx, routed);
        ggml_set_output(sibling);
        ggml_build_forward_expand(graph, sibling);
        on_wait_once = [sibling, shared] { sibling->src[0] = shared; };
    }
    const int first = stop - 3;
    BICORE_CHECK(graph->nodes[first] == sigmoid && graph->nodes[first + 1] == scaled &&
                 graph->nodes[first + 2] == output);
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage && sigmoid->buffer == gated->buffer && scaled->buffer == shared->buffer &&
                 output->buffer == routed->buffer);
    if (layout != Layout::persistent) {
        ggml_backend_buffer_set_usage(storage.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    }

    sigmoid->data = gated->data;
    scaled->data = shared->data;
    if (layout == Layout::inplace) {
        output->data = routed->data;
    } else if (layout == Layout::partial_overlap) {
        output->data = static_cast<char *>(routed->data) + sizeof(float);
    }
    if (layout == Layout::rejected) {
        inject = WGPUErrorType_Validation;
    }
    auto slice = ggml_graph_view(graph, first, stop);
    if (layout == Layout::partial_overlap) {
        webgpu_fusion_view_sources views(slice);
        BICORE_CHECK(!webgpu_shared_expert_tail::plan(gpu.context, slice, 0, views));
        return;
    }
    const auto compute = [&] {
        commands = {};
        commands.validate_storage_usage = true;
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
    };
    compute();
    if (layout != Layout::inplace && layout != Layout::separate) {
        BICORE_CHECK(commands.dispatches.size() == 3 && commands.executed == 3);
        BICORE_CHECK(!on_wait_once && inject == WGPUErrorType_NoError);
        if (layout == Layout::cold_reader || layout == Layout::rejected) {
            const auto previous_pushes = pushes;
            compute();
            BICORE_CHECK(commands.dispatches.size() == 3 && commands.executed == 3 && pushes == previous_pushes);
        }
        return;
    }

    BICORE_CHECK(commands.dispatches.size() == 1 && commands.executed == 1);
    const auto & command = commands.dispatches.front();
    BICORE_CHECK(command.x == 32 && command.y == 1 && command.z == 1);
    const auto & slots = gpu.context->bind_group_cache.slots;
    const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
        return slot.group && slot.group.Get()->id == command.group;
    });
    BICORE_CHECK(packet != slots.end() && packet->pipeline.Get()->name == "shared_expert_tail" &&
                 packet->bindings.size() == 2);
    const auto & arena = packet->bindings.front();
    const auto & uniform = packet->bindings.back();
    BICORE_CHECK(arena.buffer.Get() == ggml_webgpu_tensor_buf(routed).Get() && uniform.binding_index == 1);
    std::array<uint32_t, 4> offsets{};
    std::memcpy(offsets.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(offsets));
    const ggml_tensor * tensors[] = {gated, shared, routed, output};
    for (size_t i = 0; i < std::size(tensors); ++i) {
        BICORE_CHECK(arena.offset + offsets[i] * sizeof(float) == ggml_webgpu_tensor_offset(tensors[i]));
        BICORE_CHECK(offsets[i] * sizeof(float) + ggml_nbytes(tensors[i]) <= arena.size);
    }
    if (!shader_directory.empty()) {
        std::ofstream file(shader_directory / "shared-expert-tail.wgsl");
        file << packet->pipeline.Get()->code;
        file.close();
        BICORE_CHECK(file.good());
    }
}

static void all(const std::filesystem::path & shader_directory) {
    run(Layout::inplace, shader_directory);
    for (const auto layout : {Layout::separate, Layout::partial_overlap, Layout::exposed_gate, Layout::cold_reader,
                              Layout::persistent, Layout::rejected}) {
        run(layout);
    }
}

} // namespace shared_expert_tail_cases
