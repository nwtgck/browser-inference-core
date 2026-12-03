#pragma once

namespace relative_bias_cases {
enum class Test {
    normal,
    preexpanded,
    split,
    raw_reader,
    cold_pad_consumer,
    cold_projection_consumer,
    exposed,
    rcur_alias,
    table_alias,
    precomputed_sink_alias,
    quantized_prefix,
    low_bindings,
    rejected_pipeline,
};

static void run(Test test, bool tau = false) {
    constexpr int embd = 2304, k = 16, heads = 24, buckets = 1024;
    constexpr std::string_view fused_name = "relative_bias_f32_k16";
    const bool preexpanded = test == Test::preexpanded || test == Test::precomputed_sink_alias;
    const bool fused = test == Test::normal || test == Test::preexpanded;
    const bool cold_consumer = test == Test::cold_pad_consumer || test == Test::cold_projection_consumer;
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & ctx = *gpu.context;
    auto & global = *ctx.global_ctx;
    global.command_submit_batch_size = 1; // The sink and fused output straddle a submit boundary.
    auto & caps = global.capabilities;
    caps.limits.maxBufferSize = caps.limits.maxStorageBufferBindingSize = 4 * 1024 * 1024;
    caps.limits.maxStorageBuffersPerShaderStage = test == Test::low_bindings ? 3 : 8;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 4 * 1024 * 1024; };
#ifdef GGML_WEBGPU_GPU_PROFILE
    if (test == Test::normal) {
        ctx.param_arena.cleanup();
        ctx.param_arena.init(global.device, 128, WEBGPU_MAX_PROFILE_QUERY_COUNT / 2, 256);
    }
#endif

    transfer_cases::Memory weights(ggml_init({1u << 16, nullptr, true}), ggml_free);
    transfer_cases::Memory memory(ggml_init({1u << 16, nullptr, true}), ggml_free);
    BICORE_CHECK(weights && memory);
    auto * cur = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd);
    const auto relative_type = test == Test::quantized_prefix ? GGML_TYPE_Q4_0 : GGML_TYPE_BF16;
    auto * relative_weight = ggml_new_tensor_2d(weights.get(), relative_type, embd, k * heads);
    auto * sink_weight = ggml_new_tensor_2d(weights.get(), GGML_TYPE_BF16, embd, heads);
    auto * clip = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, k, heads);
    auto * table = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, k, buckets);
    auto * multiplier = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 1);
    for (auto * input : {cur, relative_weight, sink_weight, clip, table, multiplier})
        ggml_set_input(input);
    transfer_cases::Buffer persistent(ggml_backend_alloc_ctx_tensors(weights.get(), &gpu.backend),
                                      ggml_backend_buffer_free);
    BICORE_CHECK(persistent);

    auto * m = memory.get();
    auto * graph = ggml_new_graph_custom(m, 128, false);
    auto * rcur = ggml_mul_mat(m, relative_weight, cur);
    rcur = ggml_reshape_3d(m, rcur, k, heads, 1);
    auto * clipped = ggml_mul(m, rcur, clip);
    rcur = clipped;
    rcur = ggml_scale(m, ggml_l2_norm(m, rcur, 1.0f), 1.0f);
    if (tau)
        rcur = ggml_mul(m, rcur, multiplier);
    auto * sinks = ggml_mul_mat(m, sink_weight, cur);
    auto * sink = ggml_reshape_3d(m, sinks, 1, heads, 1);
    if (preexpanded) {
        ggml_build_forward_expand(graph, rcur);
        ggml_build_forward_expand(graph, sink);
    }
    auto * padded = ggml_pad(m, table, 0, 1, 0, 0);
    auto * projection = ggml_mul_mat(m, padded, rcur);
    auto * result = ggml_sub(m, projection, sink);
    if (test == Test::exposed)
        ggml_set_output(projection);
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    const int split = graph->n_nodes - 1;
    BICORE_CHECK(graph->nodes[split] == result);
    if (test == Test::raw_reader) {
        auto * reader = ggml_view_tensor(m, projection);
        reader->op = GGML_OP_NONE;
        reader->src[0] = nullptr;
        ggml_build_forward_expand(graph, ggml_dup(m, reader));
        BICORE_CHECK(reader->view_src == projection && ggml_hash_contains(&graph->visited_hash_set, reader));
    }
    ggml_tensor * copy = nullptr;
    ggml_tensor * observed = nullptr;
    if (cold_consumer) {
        observed = test == Test::cold_pad_consumer ? padded : projection;
        auto * input = ggml_new_tensor_2d(m, GGML_TYPE_F32, observed->ne[0], observed->ne[1]);
        ggml_set_input(input);
        copy = ggml_dup(m, input);
        ggml_set_output(copy);
        ggml_build_forward_expand(graph, copy);
        on_wait_once = [&] { copy->src[0] = observed; };
    }
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));
    if (test == Test::rcur_alias) {
        BICORE_CHECK(sinks->buffer == rcur->buffer);
        sinks->data = sink->data = rcur->data; // Legal until the relative projection is delayed past this write.
    }
    if (test == Test::table_alias) {
        BICORE_CHECK(clipped->buffer != table->buffer && rcur->buffer != table->buffer);
        clipped->buffer = table->buffer; // The stock PAD has already read the table before this write.
        clipped->data = table->data;
    }
    if (test == Test::precomputed_sink_alias) {
        BICORE_CHECK(sinks->buffer == padded->buffer);
        // Preserve what stock SUB reads after PAD overwrites an explicitly aliased sink.
        sinks->data = sink->data = padded->data;
    }
    int attempts = 0;
    bool pad = false, mat = false, subtract = false;
    commands = {};
    resources.before_compute_pipeline_create = [&](const std::string & name) {
        pad |= name == "pad";
        mat |= name == "mul_mat_reg_tile_f32_f32";
        subtract |= name.starts_with("SUB_f32");
        if (name == fused_name) {
            ++attempts;
            if (test == Test::rejected_pipeline)
                inject = WGPUErrorType_Validation;
        }
    };
    int matched_table = 0;
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
        if (group.bindings.size() != 5 || group.bindings[0].buffer != ggml_webgpu_tensor_buf(table).Get())
            return;
        const auto & original_table = group.bindings[0];
        if (original_table.offset != ggml_webgpu_tensor_offset(table))
            return;
        BICORE_CHECK(original_table.size == ggml_nbytes(table));
        BICORE_CHECK(group.bindings[1].offset == ggml_webgpu_tensor_offset(rcur));
        BICORE_CHECK(group.bindings[2].offset == ggml_webgpu_tensor_offset(result));
        BICORE_CHECK(group.bindings[3].offset == ggml_webgpu_tensor_offset(sink));
        const auto & uniform = group.bindings.back();
        const std::array<uint32_t, 17> expected{
            0,         0, 0, buckets + 1, heads, k, k, k, k * (buckets + 1), k * heads, k * (buckets + 1),
            k * heads, 1, 1, 1,           1,     0};
        BICORE_CHECK(std::memcmp(uniform.buffer->bytes.data() + uniform.offset, expected.data(), sizeof(expected)) ==
                     0);
        ++matched_table;
    };
    const auto compute = [&](ggml_cgraph & view) {
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &view) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
    };
    if (test == Test::split || test == Test::raw_reader) {
        const int boundary = test == Test::split ? split : split + 1;
        auto first = ggml_graph_view(graph, 0, boundary);
        auto second = ggml_graph_view(graph, boundary, graph->n_nodes);
        compute(first);
        compute(second);
    } else {
        compute(*graph);
    }
    if (cold_consumer) {
        BICORE_CHECK(!on_wait_once && copy->src[0] == observed);
        compute(*graph);
    }
    resources.before_compute_pipeline_create = {};
    commands.on_direct_dispatch = {};
    BICORE_CHECK(attempts == (fused || cold_consumer || test == Test::rejected_pipeline ? 1 : 0));
    BICORE_CHECK(pad == !fused && mat == !fused && subtract == !fused);
    BICORE_CHECK(matched_table == (fused ? 1 : 0));
    BICORE_CHECK(commands.dispatches.size() == commands.executed);
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.timestamp_pairs.size() == commands.executed);
    if (test == Test::normal) {
        BICORE_CHECK(commands.resolved_queries.size() == commands.executed);
        for (auto count : commands.resolved_queries)
            BICORE_CHECK(count == 2);
    }
#endif
}

static void all() {
    run(Test::normal);
    run(Test::normal, true);
    run(Test::preexpanded, true);
    for (const auto test : {Test::split, Test::raw_reader, Test::cold_pad_consumer, Test::cold_projection_consumer,
                            Test::exposed, Test::rcur_alias, Test::table_alias, Test::precomputed_sink_alias,
                            Test::quantized_prefix, Test::low_bindings, Test::rejected_pipeline}) {
        run(test, true);
    }
}
} // namespace relative_bias_cases
