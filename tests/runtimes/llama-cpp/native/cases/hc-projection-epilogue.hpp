#pragma once

#include "support/transfer-backend.hpp"

static void hc_projection_epilogue(const std::filesystem::path & output) {
    using namespace webgpu_hc_projection_epilogue;
    for (const auto [type, columns] :
         {std::pair{GGML_TYPE_BF16, 1}, std::pair{GGML_TYPE_Q8_0, 1}, std::pair{GGML_TYPE_BF16, 4}}) {
        const bool verification = columns == 4;
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        auto & caps = gpu.context->global_ctx->capabilities;
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.max_subgroup_size = 32;
        caps.limits.maxComputeInvocationsPerWorkgroup = caps.limits.maxComputeWorkgroupSizeX = 256;
        caps.limits.minStorageBufferOffsetAlignment = 256;
        caps.limits.maxStorageBufferBindingSize = caps.limits.maxBufferSize = 8 * 1024 * 1024;
        gpu.context->global_ctx->vendor = "apple";
        transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
        auto * weight = ggml_new_tensor_2d(memory.get(), type, input_width, rows);
        auto * input = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, input_width, columns);
        auto * raw = ggml_mul_mat(memory.get(), weight, input);
        if (verification) {
            webgpu_qwen4_verification::mark_projection(*raw);
        }
        auto * scaled = ggml_scale(memory.get(), raw, 0.25f);
        auto * prefix = ggml_view_2d(memory.get(), scaled, gate_rows, columns, scaled->nb[1], 0);
        auto * silu = ggml_silu(memory.get(), prefix);
        auto * inject = ggml_view_2d(memory.get(), scaled, rows - gate_rows, columns, scaled->nb[1], gate_rows * 4);
        auto * graph = ggml_new_graph_custom(memory.get(), 32, false);
        ggml_set_output(silu);
        ggml_set_output(inject);
        ggml_build_forward_expand(graph, silu);
        ggml_build_forward_expand(graph, inject);
        BICORE_CHECK(graph->n_nodes == operations + 1 && graph->nodes[0] == raw);
        transfer_cases::Buffer weights(ggml_backend_buft_alloc_buffer(&gpu.type, ggml_nbytes(weight) + 256),
                                       ggml_backend_buffer_free);
        transfer_cases::Buffer arena(ggml_backend_buft_alloc_buffer(&gpu.type, 262144), ggml_backend_buffer_free);
        const auto allocate = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, size_t offset) {
            auto * address = static_cast<char *>(ggml_backend_buffer_get_base(buffer)) + offset;
            BICORE_CHECK(ggml_backend_tensor_alloc(buffer, tensor, address) == GGML_STATUS_SUCCESS);
        };
        allocate(weights.get(), weight, 256);
        allocate(arena.get(), input, (verification ? 16384 : 4096) + 16);
        allocate(arena.get(), raw, 256 + 16);
        allocate(arena.get(), scaled, 256 + 16);
        const size_t silu_offset = (verification ? 8192 : 2304) + 32;
        allocate(arena.get(), silu, silu_offset);
        BICORE_CHECK(ggml_backend_view_init(prefix) == GGML_STATUS_SUCCESS);
        BICORE_CHECK(ggml_backend_view_init(inject) == GGML_STATUS_SUCCESS);

        auto & ctx = gpu.context;
        ctx->param_arena.cleanup();
        ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, 256);
        const auto run = [&](unsigned dispatches) {
            commands = {};
            BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(&gpu.backend);
            BICORE_CHECK(commands.dispatches.size() == dispatches && commands.executed == dispatches);
        };
        webgpu_fusion_view_sources views(*graph);
        const auto planned = prepare(ctx, *graph, 0, views);
        BICORE_CHECK(planned && planned->bindings[2].offset == 256 &&
                     planned->bindings[2].size == silu_offset + ggml_nbytes(silu) - 256);
        BICORE_CHECK(planned->params[2] == 4 && planned->params[4] == uint32_t(columns) &&
                     planned->params[7] == input_width && planned->params[16] == (silu_offset - 256) / sizeof(float));
        if (type == GGML_TYPE_BF16) {
            auto interleaved_type = gpu.type;
            interleaved_type.iface.get_name = ggml_backend_webgpu_qwen4_hc_name;
            bool changed_during_creation = false;
            resources.before_compute_pipeline_create = [&](const std::string & name) {
                if (name.ends_with("_hc_scale_silu")) {
                    if (verification) {
                        weights->buft = &interleaved_type;
                    } else {
                        raw->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                    }
                    changed_during_creation = true;
                }
            };
            int consumed = 1;
            bool created = false;
            // The fixture changes only the buffer's layout tag. Test the fusion's
            // refusal before the dispatcher tries the new layout's ordinary matvec.
            const auto stale = verification ? encode(ctx, *graph, 0, views, consumed, created)
                                            : ggml_webgpu_encode(ctx, graph, 0, views, consumed);
            resources.before_compute_pipeline_create = {};
            BICORE_CHECK(changed_during_creation && !stale && consumed == 1);
            weights->buft = &gpu.type;
            raw->flags |= GGML_TENSOR_FLAG_COMPUTE;
        }
        run(1);
        const auto dispatch = commands.dispatches.front();
        BICORE_CHECK(dispatch.x == (type == GGML_TYPE_BF16 ? 33 : 65) && dispatch.y == 1);
        run(1);
        BICORE_CHECK(commands.dispatches.front().pipeline == dispatch.pipeline);

        const auto save = [&](const webgpu_pipeline & pipeline, const char * name) {
            BICORE_CHECK(pipeline.pipeline);
            const std::string suffix = verification ? "-cols4-" : "-";
            std::ofstream shader(output /
                                 (std::string("hc-projection-") + ggml_type_name(type) + suffix + name + ".wgsl"));
            shader << pipeline.pipeline.Get()->code;
            BICORE_CHECK(bool(shader));
        };
        auto mat_context = ggml_webgpu_mat_context(ctx, weight, input, raw);
        bool compiled = false;
        save(ctx->shader_lib->get_hc_scale_silu_pipeline(mat_context, compiled), "fused");
        BICORE_CHECK(!compiled);
        save(ctx->shader_lib->get_mul_mat_vec_pipeline(mat_context, false, type == GGML_TYPE_BF16), "projection");
        ggml_webgpu_shader_lib_context elementwise{};
        elementwise.max_wg_size = caps.limits.maxComputeInvocationsPerWorkgroup;
        elementwise.src0 = raw;
        elementwise.dst = scaled;
        save(ctx->shader_lib->get_scale_pipeline(elementwise), "scale");
        elementwise.src0 = prefix;
        elementwise.dst = silu;
        save(ctx->shader_lib->get_unary_pipeline(elementwise), "silu");

        if (type == GGML_TYPE_BF16) {
            // Both graph widths can use R4 on the production schedule. The
            // native recorder checks geometry and fallback through the encoder.
            auto interleaved_type = gpu.type;
            interleaved_type.iface.get_name = ggml_backend_webgpu_qwen4_hc_name;
            weights->buft = &interleaved_type;
            const bool original_batch = ctx->batch_compute_passes;
            ctx->batch_compute_passes = true;
            auto interleaved = ggml_webgpu_mat_context(ctx, weight, input, raw);
            BICORE_CHECK(interleaved.qwen4_hc_interleaved);
            run(1);
            const auto r4 = commands.dispatches.front();
            BICORE_CHECK(r4.x == 65 && r4.y == 1 && r4.pipeline != dispatch.pipeline);
            save(ctx->shader_lib->get_hc_scale_silu_pipeline(interleaved, compiled, true), "apple-r4");
            BICORE_CHECK(!compiled);
            ctx->global_ctx->vendor = "other";
            run(1);
            BICORE_CHECK(commands.dispatches.front().x == 33 && commands.dispatches.front().pipeline != r4.pipeline);
            ctx->global_ctx->vendor = "apple";
#ifdef GGML_WEBGPU_GPU_PROFILE
            ctx->batch_compute_passes = false;
            run(1);
            BICORE_CHECK(commands.dispatches.front().x == 33 && commands.dispatches.front().pipeline != r4.pipeline);
#endif
            ctx->batch_compute_passes = true;
            const auto reset_shader_cache = [&] {
                ctx->shader_lib = std::make_unique<ggml_webgpu_shader_lib>(
                    ctx->global_ctx->device, ctx->global_ctx->instance, ctx->global_ctx->optional_device);
            };
            if (verification) {
                reset_shader_cache();
                auto * const original_silu_data = silu->data;
                bool moved_during_creation = false;
                resources.before_compute_pipeline_create = [&](const std::string & name) {
                    if (name.find("_hc_k8192_u4_r4_cols4") != std::string::npos) {
                        silu->data = scaled->data;
                        moved_during_creation = true;
                    }
                };
                int consumed = 1;
                bool created = false;
                const auto stale = encode(ctx, *graph, 0, views, consumed, created);
                resources.before_compute_pipeline_create = {};
                silu->data = original_silu_data;
                BICORE_CHECK(created && moved_during_creation && !stale && consumed == 1);
                run(1);
                BICORE_CHECK(commands.dispatches.front().x == 65);
            }
            reset_shader_cache();
            unsigned r4_attempts = 0;
            resources.before_compute_pipeline_create = [&](const std::string & name) {
                if (name.find("_hc_k8192_u4_r4") != std::string::npos) {
                    ++r4_attempts;
                    ::inject = WGPUErrorType_Validation;
                }
            };
            // A cold rejection must rediscover the graph before selecting R8 on later calls.
            run(3);
            run(1);
            BICORE_CHECK(commands.dispatches.front().x == 33 && r4_attempts == 1 && ::inject == WGPUErrorType_NoError);
            resources.before_compute_pipeline_create = {};
            ctx->batch_compute_passes = original_batch;
            weights->buft = &gpu.type;
        }

        ggml_set_output(raw);
        run(3);
        raw->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
        auto * old = silu->data;
        silu->data = scaled->data;
        BICORE_CHECK(!prepare(ctx, *graph, 0, views));
        silu->data = old;
        old = prefix->data;
        prefix->data = silu->data;
        BICORE_CHECK(!prepare(ctx, *graph, 0, views));
        prefix->data = old;
        BICORE_CHECK(!prepare(ctx, ggml_graph_view(graph, 0, 3), 0, views));
        if (verification) {
            using namespace webgpu_qwen4_verification;
            auto & hint = raw->op_params[projection_hint_slot];
            hint = 0;
            BICORE_CHECK(!prepare(ctx, *graph, 0, views));
            hint = projection_hint;
            prefix->nb[1] = gate_rows * sizeof(float);
            BICORE_CHECK(!prepare(ctx, *graph, 0, views));
            prefix->nb[1] = scaled->nb[1];
            caps.min_subgroup_size = caps.max_subgroup_size = 16;
            BICORE_CHECK(!prepare(ctx, *graph, 0, views));
            caps.min_subgroup_size = caps.max_subgroup_size = 32;
            // A reader in another graph slice can appear after a suspended pipeline creation.
            inject->src[1] = raw;
            views.invalidate();
            BICORE_CHECK(!prepare(ctx, *graph, 0, views));
            inject->src[1] = nullptr;
            views.invalidate();
            BICORE_CHECK(prepare(ctx, *graph, 0, views));
        }
    }
}
