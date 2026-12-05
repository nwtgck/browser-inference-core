namespace qwen4_attention_gate_cases {

static void encoded(bool strided, const std::filesystem::path & shader_directory) {
    constexpr int width = 256;
    constexpr int heads = 16;
    constexpr int values = width * heads;
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    ggml_context_ptr ctx{ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true})};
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
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{
        ggml_gallocr_new(&gpu.type), ggml_gallocr_free};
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
        BICORE_CHECK(words[0] == values && words[1] == ggml_webgpu_tensor_misalignment(gpu.context, gate) / sizeof(float));
        BICORE_CHECK(words[3] == 1 && words[4] == 2 * width && words[5] == 2 * values);
        BICORE_CHECK(words[7] == width && words[8] == heads && words[9] == 1);
    }
    std::ofstream shader(shader_directory / (strided ? "qwen4-gate-strided.wgsl" : "qwen4-gate-contiguous.wgsl"));
    shader << packet->pipeline.Get()->code;
    BICORE_CHECK(shader.good());
}

} // namespace qwen4_attention_gate_cases
