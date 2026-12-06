#pragma once

namespace expert_cases {

static void indexed_q8_m64(const std::filesystem::path & output) {
    constexpr uint32_t shared_bytes = 12544;
    constexpr uint32_t n_experts = 256, selected = 8, tokens = 128, tiles = 280;
    constexpr uint64_t weight_bytes = 272u * 1024u * 1024u;
    struct Shape {
        int64_t k;
        int64_t m;
        int64_t input_columns;
        bool down;
    };
    struct Adapter {
        const char * vendor;
        uint32_t shared;
    };
    for (const auto shape : {Shape{2048, 512, 1, false}, Shape{512, 2048, 8, true}}) {
        auto ctx = recording_context();
        auto & limits = ctx->global_ctx->capabilities.limits;
        limits.maxBufferSize = limits.maxStorageBufferBindingSize = UINT64_C(4294967292);
        limits.maxBindingsPerBindGroup = 32;
        limits.maxUniformBuffersPerShaderStage = 12;
        limits.maxUniformBufferBindingSize = 65536;
        limits.minStorageBufferOffsetAlignment = 256;
        limits.maxStorageBuffersPerShaderStage = 8;
        limits.maxComputeWorkgroupSizeX = limits.maxComputeInvocationsPerWorkgroup = 1024;
        limits.maxComputeWorkgroupsPerDimension = 65535;

        const auto graph = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
            ggml_init({ggml_tensor_overhead() * 5, nullptr, true}), &ggml_free);
        auto * weights = ggml_new_tensor_3d(graph.get(), GGML_TYPE_Q8_0, shape.k, shape.m, n_experts);
        auto * input = ggml_new_tensor_3d(graph.get(), GGML_TYPE_F32, shape.k, shape.input_columns, tokens);
        auto * ids = ggml_new_tensor_2d(graph.get(), GGML_TYPE_I32, selected, tokens);
        auto * dst = ggml_mul_mat_id(graph.get(), weights, input, ids);
        auto * scale = ggml_new_tensor_1d(graph.get(), GGML_TYPE_F32, 1);
        ids->nb[1] = n_experts * sizeof(int32_t);
        ids->nb[2] = ids->nb[3] = ids->nb[1] * tokens;

        ggml_backend_webgpu_device_context device_context{};
        device_context.webgpu_global_ctx = ctx->global_ctx;
        ggml_backend_device device{};
        device.context = &device_context;
        ggml_backend_buffer_type buffer_type{};
        buffer_type.device = &device;
        const std::array operands{weights, input, ids, dst};
        std::array<ggml_backend_buffer, operands.size()> buffers{};
        std::vector<ggml_backend_webgpu_buffer_context> backing;
        backing.reserve(operands.size());
        for (size_t i = 0; i < operands.size(); ++i) {
            const uint32_t prefix = i == 1 ? 16 : 0;
            auto * tensor = operands[i];
            backing.emplace_back(wgpu::Buffer::Acquire(new WGPUBufferImpl), "metadata-only binding", ctx->global_ctx);
            buffers[i].context = &backing.back();
            buffers[i].size = prefix + ggml_backend_webgpu_buffer_type_get_alloc_size(&buffer_type, tensor);
            buffers[i].buft = &buffer_type;
            buffers[i].iface.get_base = ggml_backend_webgpu_buffer_get_base;
            backing.back().buffer.Get()->logical_size = buffers[i].size;
            tensor->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + prefix);
            tensor->buffer = &buffers[i];
        }
        BICORE_CHECK(ggml_webgpu_mul_mat_id_max_tiles(dst) == tiles);

        ggml_webgpu_shader_lib_context selection{};
        selection.src0 = weights;
        selection.src1 = input;
        selection.src2 = ids;
        selection.dst = dst;
        selection.max_wg_size = 1024;
        selection.indexed_src0_aligned = true;
        const auto pipeline = [&] { return ctx->shader_lib->get_mul_mat_id_pipeline(selection, false); };

        std::vector<uint8_t> narrow_params;
        for (const auto [vendor, shared] : {
                 Adapter{"intel", shared_bytes - 1},
                 Adapter{"intel", shared_bytes},
                 Adapter{"apple", 32768},
             }) {
            ctx->global_ctx->vendor = vendor;
            selection.prefer_narrow_indexed_k = ctx->global_ctx->vendor == "apple";
            const bool enough_shared = shared >= shared_bytes;
            const bool wide = enough_shared && shape.down && !selection.prefer_narrow_indexed_k;
            limits.maxComputeWorkgroupStorageSize = shared;
            selection.wg_mem_limit_bytes = shared;
            BICORE_CHECK(ggml_backend_webgpu_device_supports_op(&device, dst));
            const auto chosen = pipeline();
            const auto & tune = *static_cast<const ggml_webgpu_mul_mat_shader_decisions *>(chosen.context.get());
            const uint32_t rows = wide ? 64 : 32;
            BICORE_CHECK(tune.wg_size == 64 && tune.tile_k == rows && tune.tile_m * tune.wg_size_m == rows &&
                         tune.tile_n * tune.wg_size_n == 32);
            BICORE_CHECK(chosen.name == (wide ? "mul_mat_id_q8_0_f32_tk64_tm8" : "mul_mat_id_q8_0_f32"));

            commands = {};
            std::vector<std::vector<WGPUBindGroupEntry>> bindings;
            commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & bind_group) {
                bindings.push_back(bind_group.bindings);
            };
            ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
            ctx->bind_group_cache.begin_graph(enough_shared);
#ifndef GGML_WEBGPU_GPU_PROFILE
            ctx->batch_compute_passes = true;
            ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
            const auto encoded = ggml_webgpu_mul_mat_id(ctx, weights, input, ids, dst);
#ifndef GGML_WEBGPU_GPU_PROFILE
            ctx->active_compute_pass.End();
            ctx->active_compute_pass = nullptr;
#endif
            ctx->bind_group_cache.end_graph();
            ctx->param_arena.flush(ctx->global_ctx->queue);
            BICORE_CHECK(encoded.num_kernels == 2 && commands.dispatches.size() == 2 && commands.writes.size() == 1);
            const auto & gather = commands.dispatches.front();
            const auto & matrix = commands.dispatches.back();
            BICORE_CHECK(gather.x == 1 && gather.y == 1 && gather.z == 1 && !gather.arguments);
            BICORE_CHECK(matrix.x == tiles * shape.m / rows && matrix.y == 1 && matrix.z == 1 && !matrix.arguments);
            BICORE_CHECK(matrix.pipeline == chosen.pipeline.Get()->id);
            const auto & uniforms = commands.writes.front().bytes;
            BICORE_CHECK(uniforms.size() == 512);
            if (enough_shared) {
                BICORE_CHECK(uniforms == narrow_params);
            } else {
                narrow_params = uniforms;
            }
            uint32_t ids_stride = 0;
            std::memcpy(&ids_stride, uniforms.data() + 5 * sizeof(uint32_t), sizeof(ids_stride));
            BICORE_CHECK(ids_stride == n_experts);
            std::array<uint32_t, 13> matrix_uniform{};
            std::memcpy(matrix_uniform.data(), uniforms.data() + 256, sizeof(matrix_uniform));
            const uint32_t k = shape.k, m = shape.m, x_cols = shape.input_columns;
            const std::array<uint32_t, 13> expected = {
                0, 4, 0, k, m, n_experts, selected, tokens, x_cols, k / 32, k, k * m / 32, k * x_cols,
            };
            BICORE_CHECK(matrix_uniform == expected);
#ifdef GGML_WEBGPU_GPU_PROFILE
            BICORE_CHECK(commands.timestamp_pairs.size() == 2);
#endif
            const auto finished = ctx->active_command_encoder.Finish();
            ctx->global_ctx->queue.Submit(1, &finished);
            drain_queue(ctx->global_ctx->queue.Get());
            BICORE_CHECK(commands.executed == 2 && commands.submissions == 1 && bindings.size() == 2);
            BICORE_CHECK(bindings[0].size() == 5 && bindings[1].size() == 6);
            BICORE_CHECK(bindings[1][0].offset == 0 && bindings[1][0].size == weight_bytes);
            for (uint32_t i = 0; i < 2; ++i) {
                const auto & from = bindings[0][i + 1];
                const auto & to = bindings[1][i + 3];
                BICORE_CHECK(from.buffer == to.buffer && from.offset == to.offset && from.size == to.size);
            }
            commands.on_direct_dispatch = {};
            ctx->param_arena.reset();
            const char * suffix = wide ? "-q8-indexed-m64-k64.wgsl" : "-q8-indexed-m32-k32.wgsl";
            std::ofstream shader(output / (std::to_string(shape.k) + suffix));
            shader << chosen.pipeline.Get()->code;
            BICORE_CHECK(bool(shader));
        }

        ctx->global_ctx->vendor = "intel";
        selection.prefer_narrow_indexed_k = false;
        const auto selected_pipeline = pipeline().pipeline.Get();
        const auto falls_back = [&] { BICORE_CHECK(pipeline().name == "mul_mat_id_q8_0_f32"); };
        selection.max_wg_size = 63;
        falls_back();
        selection.max_wg_size = 64;
        BICORE_CHECK(pipeline().pipeline.Get() == selected_pipeline);
        selection.indexed_src0_aligned = false;
        falls_back();
        selection.indexed_src0_aligned = true;
        dst->ne[2] = 127;
        falls_back();
        dst->ne[2] = tokens;
        weights->ne[2] = 128;
        falls_back();
        weights->ne[2] = n_experts;
        input->nb[2] += sizeof(float);
        falls_back();
        input->nb[2] -= sizeof(float);
        BICORE_CHECK(ggml_prec_set_acc(dst, GGML_PREC_F32));
        falls_back();
        BICORE_CHECK(ggml_prec_set_acc(dst, GGML_PREC_UNDEFINED));
        BICORE_CHECK(ggml_prec_set_src(dst, GGML_PREC_F32, 1));
        falls_back();
        BICORE_CHECK(ggml_prec_set_src(dst, GGML_PREC_UNDEFINED, 1));
        dst->src[3] = scale;
        BICORE_CHECK(pipeline().name == "mul_mat_id_q8_0_f32_acc_f32");
        dst->src[3] = nullptr;
        dst->src[4] = scale;
        falls_back();
        dst->src[4] = nullptr;
        BICORE_CHECK(pipeline().pipeline.Get() == selected_pipeline);
        limits.maxStorageBufferBindingSize = 128u * 1024u * 1024u;
        BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, dst));
    }
}

} // namespace expert_cases
