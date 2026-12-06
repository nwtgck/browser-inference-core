#pragma once

namespace gdn_projection_cases {

struct Graph {
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    transfer_cases::Memory memory{ggml_init({65536, nullptr, true}), ggml_free};
    transfer_cases::Buffer buffer{nullptr, ggml_backend_buffer_free};
    ggml_cgraph * graph;
    ggml_tensor * weight;
    ggml_tensor * input;
    ggml_tensor * bias;
    ggml_tensor * scale;
    ggml_tensor * projection;
    ggml_tensor * alpha;
    ggml_tensor * gate;
    ggml_tensor * beta;
    ggml_tensor * reader = nullptr;

    explicit Graph(uint32_t subgroup = 32, bool late_reader = false, uint32_t columns = 1) {
        auto & caps = gpu.context->global_ctx->capabilities;
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.subgroup_size = caps.max_subgroup_size = subgroup;
        caps.limits.maxComputeInvocationsPerWorkgroup = caps.limits.maxComputeWorkgroupSizeX = 256;
        auto * ctx = memory.get();
        weight = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2048, 64);
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, columns);
        bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
        scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
        projection = ggml_mul_mat(ctx, weight, input);
        alpha = ggml_view_3d(ctx, projection, 32, columns, 1, 256, columns * 256, 128);
        auto * add = ggml_add(ctx, alpha, bias);
        auto * softplus = ggml_softplus(ctx, add);
        gate = ggml_mul(ctx, softplus, scale);
        auto * gate_view = ggml_reshape_4d(ctx, gate, 1, 32, columns, 1);
        auto * beta_view = ggml_view_4d(ctx, projection, 1, 32, columns, 1, 4, 256, columns * 256, 0);
        beta = ggml_sigmoid(ctx, beta_view);
        graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_set_output(gate_view);
        ggml_set_output(beta);
        ggml_build_forward_expand(graph, gate_view);
        ggml_build_forward_expand(graph, beta);
        BICORE_CHECK(graph->n_nodes == webgpu_gdn_projection::operations);
        if (late_reader) {
            auto * independent = ggml_dup_tensor(ctx, alpha);
            reader = ggml_dup(ctx, independent);
            ggml_build_forward_expand(graph, reader);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type));
        BICORE_CHECK(buffer);
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        // In the live graph, gallocr reuses this slot for all three decay nodes.
        add->data = gate->data;
        softplus->data = gate->data;
    }

    void run(unsigned expected) {
        auto active = ggml_graph_view(graph, 0, webgpu_gdn_projection::operations);
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &active) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
    }
};

static void accepts(uint32_t subgroup, const std::filesystem::path & shader_output, uint32_t columns) {
    Graph test(subgroup, false, columns);
    if (columns == 4) {
        test.run(5);
        webgpu_qwen4_verification::mark_projection(*test.projection);
    }
    test.run(1);
    const auto & dispatch = commands.dispatches.front();
    BICORE_CHECK(dispatch.x == 16 && dispatch.y == 1 && dispatch.z == 1);
    const auto & slots = test.gpu.context->bind_group_cache.slots;
    const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
        return slot.group && slot.group.Get()->id == dispatch.group;
    });
    BICORE_CHECK(packet != slots.end() && packet->bindings.size() == 7);
    const auto label = std::string("mul_mat_vec_bf16_f32_sg_reduce_gdn_beta_alpha") + (columns == 4 ? "_cols4" : "");
    BICORE_CHECK(packet->pipeline.Get()->name == label);
    const auto & code = packet->pipeline.Get()->code;
    BICORE_CHECK((code.find("var<workgroup> column_partials:") != std::string::npos) == (columns == 4));
    const auto & uniform = packet->bindings.back();
    std::array<uint32_t, 19> words;
    std::memcpy(words.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(words));
    BICORE_CHECK(words[3] == 64 && words[4] == columns && words[5] == 2048);
    const auto & beta = packet->bindings[2];
    const auto & gate = packet->bindings[5];
    BICORE_CHECK(beta.buffer.Get() == ggml_webgpu_tensor_buf(test.beta).Get() &&
                 gate.buffer.Get() == ggml_webgpu_tensor_buf(test.gate).Get());
    BICORE_CHECK(beta.offset + sizeof(float) * words[2] == ggml_webgpu_tensor_offset(test.beta));
    BICORE_CHECK(gate.offset + sizeof(float) * words[16] == ggml_webgpu_tensor_offset(test.gate));
    BICORE_CHECK(packet->bindings[3].offset + sizeof(float) * words[17] == ggml_webgpu_tensor_offset(test.bias));
    BICORE_CHECK(packet->bindings[4].offset + sizeof(float) * words[18] == ggml_webgpu_tensor_offset(test.scale));
    const auto before = pushes;
    test.run(1);
    BICORE_CHECK(pushes == before);
    if (!shader_output.empty()) {
        std::filesystem::create_directories(shader_output);
        std::ofstream shader(shader_output / ("gdn-beta-alpha-sg" + std::to_string(subgroup) +
                                              (columns == 4 ? "-cols4" : "") + ".wgsl"));
        // The warm dispatch reuses the same immutable source.
        shader << packet->pipeline.Get()->code;
        BICORE_CHECK(shader.good());
    }
}

static void all(const std::filesystem::path & shader_output) {
    for (const uint32_t columns : {1, 4}) {
        accepts(16, shader_output, columns);
        accepts(32, shader_output, columns);
    }
    {
        Graph test(16, false, 4);
        webgpu_qwen4_verification::mark_projection(*test.projection);
        auto & storage = test.gpu.context->global_ctx->capabilities.limits.maxComputeWorkgroupStorageSize;
        storage = 16383;
        test.run(5);
        storage = 16384;
        test.run(1);
    }
    for (const int intermediate : {1, 3}) {
        Graph test(32, true, 4);
        webgpu_qwen4_verification::mark_projection(*test.projection);
        auto * observed = test.graph->nodes[intermediate];
        on_wait_once = [&] { test.reader->src[0] = observed; };
        test.run(5);
        BICORE_CHECK(!on_wait_once && test.reader->src[0] == observed);
        test.run(5);
    }
    {
        Graph test;
        ggml_set_output(test.projection);
        test.run(3);
    }
    {
        Graph test;
        test.gpu.context->global_ctx->capabilities.limits.maxStorageBuffersPerShaderStage = 5;
        test.run(3);
    }
    {
        Graph test;
        inject = WGPUErrorType_Validation;
        test.run(3);
        BICORE_CHECK(inject == WGPUErrorType_NoError);
        const auto attempts = pushes;
        test.run(3);
        BICORE_CHECK(pushes == attempts);
    }
    {
        Graph test(32, true);
        const auto old = ggml_node_get_use_count(test.graph, 1);
        on_wait_once = [&] { test.reader->src[0] = test.alpha; };
        test.run(3);
        BICORE_CHECK(!on_wait_once && test.reader->src[0] == test.alpha &&
                     ggml_node_get_use_count(test.graph, 1) == old);
        test.run(3);
    }
}

} // namespace gdn_projection_cases
