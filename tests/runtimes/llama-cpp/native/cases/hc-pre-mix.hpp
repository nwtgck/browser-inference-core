#pragma once

static void hc_pre_mix(const std::filesystem::path & output) {
    using namespace webgpu_hc_pre_mix;
    struct Case {
        ggml_type type;
        uint32_t width;
        uint32_t cols;
        uint32_t max_workgroup_x = 256;
        bool reject_wider = false;
    };
    constexpr Case cases[]{
        {GGML_TYPE_BF16, 16, 1}, {GGML_TYPE_BF16, 32, 1}, {GGML_TYPE_Q8_0, 16, 1}, {GGML_TYPE_Q8_0, 32, 1},
        {GGML_TYPE_BF16, 32, 2}, {GGML_TYPE_BF16, 32, 3}, {GGML_TYPE_BF16, 32, 4}, {GGML_TYPE_BF16, 16, 2},
        {GGML_TYPE_BF16, 32, 5}, {GGML_TYPE_Q8_0, 32, 2},
        {GGML_TYPE_BF16, 32, 1, 64}, {GGML_TYPE_BF16, 32, 1, 256, true},
    };
    for (const auto [type, width, cols, max_workgroup_x, reject_wider] : cases) {
        const bool bf16 = type == GGML_TYPE_BF16;
        const bool fused_columns = bf16 && width == 32 && cols <= 4;
        const bool fuse = cols == 1 || fused_columns;
        const bool paired = bf16 && width == 32 && cols == 1 && max_workgroup_x >= 128 && !reject_wider;
        const uint32_t wg_size = bf16 && !paired ? 64 : 128;
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        auto & ctx = gpu.context;
        auto & caps = ctx->global_ctx->capabilities;
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.max_subgroup_size = width;
        caps.limits.maxComputeInvocationsPerWorkgroup = 256;
        caps.limits.maxComputeWorkgroupSizeX = max_workgroup_x;
        caps.limits.minStorageBufferOffsetAlignment = 256;
        caps.limits.maxStorageBufferBindingSize = caps.limits.maxBufferSize = 8 * 1024 * 1024;
        caps.limits.maxComputeWorkgroupsPerDimension = 96;
        ctx->global_ctx->vendor = "apple";

        transfer_cases::Memory mem(ggml_init({64 * 1024, nullptr, true}), ggml_free);
        auto * weight = ggml_new_tensor_2d(mem.get(), type, input_width, gate_rows);
        auto * act = ggml_new_tensor_2d(mem.get(), GGML_TYPE_F32, input_width, cols);
        auto * normalized = ggml_new_tensor_3d(mem.get(), GGML_TYPE_F32, stream_width, stream_count, cols);
        auto * gate = ggml_mul_mat(mem.get(), weight, act);
        auto * reshaped = ggml_reshape_3d(mem.get(), gate, stream_width, stream_count, cols);
        auto * mix = ggml_dsv4_hc_pre_gated(mem.get(), normalized, reshaped, 0.25f);
        auto * graph = ggml_new_graph_custom(mem.get(), 32, false);
        ggml_set_output(mix);
        ggml_build_forward_expand(graph, mix);
        BICORE_CHECK(graph->n_nodes == operations && graph->nodes[0] == gate && graph->nodes[2] == mix);

        auto * spare = ggml_new_tensor_3d(mem.get(), GGML_TYPE_F32, stream_width, stream_count, cols);
        auto * outside = ggml_dup(mem.get(), spare);
        ggml_build_forward_expand(graph, outside);
        auto slice = ggml_graph_view(graph, 0, operations);

        const uint32_t prefix = bf16 ? 0 : 2 * ggml_type_size(type);
        transfer_cases::Buffer weights(ggml_backend_buft_alloc_buffer(&gpu.type, ggml_nbytes(weight) + 256 + prefix),
                                       ggml_backend_buffer_free);
        const uint64_t normalized_offset = 8192;
        const uint64_t gate_offset = normalized_offset + ggml_nbytes(normalized) + 8192;
        const uint64_t mix_offset = gate_offset + ggml_nbytes(gate) + 8192;
        transfer_cases::Buffer arena(ggml_backend_buft_alloc_buffer(&gpu.type, mix_offset + ggml_nbytes(mix) + 256),
                                     ggml_backend_buffer_free);
        const auto allocate = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, size_t offset) {
            auto * address = static_cast<char *>(ggml_backend_buffer_get_base(buffer)) + offset;
            BICORE_CHECK(ggml_backend_tensor_alloc(buffer, tensor, address) == GGML_STATUS_SUCCESS);
        };
        allocate(weights.get(), weight, 256 + prefix);
        allocate(arena.get(), act, 256 + 16);
        allocate(arena.get(), normalized, normalized_offset + 48);
        allocate(arena.get(), gate, gate_offset + 64);
        const uint32_t result_prefix = paired ? 100 : 96;
        allocate(arena.get(), mix, mix_offset + result_prefix);
        BICORE_CHECK(ggml_backend_view_init(reshaped) == GGML_STATUS_SUCCESS);

        ctx->param_arena.cleanup();
        ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, 256);
        const auto run = [&](unsigned expected_dispatches) {
            commands = {};
            BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(&gpu.backend);
            BICORE_CHECK(commands.dispatches.size() == expected_dispatches && commands.executed == expected_dispatches);
        };

        webgpu_fusion_view_sources views(slice);
        const auto planned = prepare(ctx, slice, 0, views);
        if (!fuse) {
            run(2);
            continue;
        }
        BICORE_CHECK(planned && planned->params[0] == prefix / ggml_type_size(type) &&
                     planned->params[6] == input_width / ggml_blck_size(type) && planned->params[1] == 4 &&
                     planned->params[2] == result_prefix / sizeof(float) && planned->params[4] == cols &&
                     planned->params[7] == input_width &&
                     planned->params[9] == input_width * cols && planned->params[16] == 12);
        if (bf16 && (width == 16 || cols == 3)) {
            resources.before_compute_pipeline_create = [&](const std::string & name) {
                if (name.find("_hc_pre_mix") != std::string::npos) {
                    on_wait_once = [&] { outside->src[0] = reshaped; };
                }
            };
            run(2);
            resources.before_compute_pipeline_create = {};
            BICORE_CHECK(!on_wait_once && outside->src[0] == reshaped);
            run(2);
            outside->src[0] = spare;
        }
        if (!bf16 && width == 32) {
            // The shape survives the optional pipeline wait, but the old
            // shader would now interpret a different storage format.
            auto * other = ggml_new_tensor_2d(mem.get(), GGML_TYPE_BF16, input_width, gate_rows);
            transfer_cases::Buffer other_buffer(ggml_backend_buft_alloc_buffer(&gpu.type, ggml_nbytes(other)),
                                                ggml_backend_buffer_free);
            allocate(other_buffer.get(), other, 0);
            resources.before_compute_pipeline_create = [&](const std::string & name) {
                if (name.find("_hc_pre_mix") != std::string::npos) {
                    on_wait_once = [&] { gate->src[0] = other; };
                }
            };
            run(2);
            resources.before_compute_pipeline_create = {};
            BICORE_CHECK(!on_wait_once && gate->src[0] == other);
            gate->src[0] = weight;
        }
        if (reject_wider) {
            inject = WGPUErrorType_Validation;
            run(2);
        }
        run(1);
        const auto dispatch = commands.dispatches.front();
        uint32_t gx, gy;
        compute_2d_workgroups(stream_width / (wg_size / width * (paired ? 2 : 1)), 96, gx, gy);
        BICORE_CHECK(dispatch.x == gx && dispatch.y == gy);
        run(1);
        BICORE_CHECK(commands.dispatches.front().pipeline == dispatch.pipeline);

        const auto mat = ggml_webgpu_mat_context(ctx, weight, act, gate);
        bool created = false;
        const auto fused = ctx->shader_lib->get_hc_pre_mix_pipeline(mat, created);
        BICORE_CHECK(fused.pipeline && !created);
        const auto & config = *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(fused.context.get());
        BICORE_CHECK(config.wg_size == wg_size && config.outputs_per_wg == 4 * (wg_size / width) * (paired ? 2 : 1));
        const std::string label = bf16 ? "hc-pre-mix-" : "hc-pre-mix-q8-";
        const auto suffix = reject_wider ? "-rejected" : max_workgroup_x < 128 ? "-limited" :
                            cols == 1 ? "" : "-t" + std::to_string(cols);
        if (!output.empty()) {
            std::ofstream shader(output / (label + std::to_string(width) + suffix + ".wgsl"));
            BICORE_CHECK(bool(shader << fused.pipeline.Get()->code));
        }

        ggml_set_output(reshaped);
        run(2);
        reshaped->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
        auto * old = mix->data;
        mix->data = normalized->data;
        BICORE_CHECK(!prepare(ctx, slice, 0, views));
        mix->data = old;
        mix->src[0] = reshaped;
        BICORE_CHECK(!prepare(ctx, slice, 0, views));
        mix->src[0] = normalized;
    }
}
