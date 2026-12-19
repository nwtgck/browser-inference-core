#pragma once

namespace expert_cases {

static void indexed_q4_k_m64(const std::filesystem::path & output, bool split = false) {
    constexpr uint32_t shared_bytes = 12560;
    struct Shape {
        int64_t k;
        int64_t m;
        int64_t input_columns;
    };
    struct Arm {
        int64_t tokens;
        uint32_t tiles;
        uint32_t workgroup_storage;
        uint32_t activation_prefix;
        uint32_t activation_padding;
        bool transposed;
        uint32_t max_groups = 65535;
        bool gate_only = false;
    };
    constexpr Arm arms[] = {
        {128, 280, shared_bytes - 1, 16, 0, false},
        {128, 280, shared_bytes, 16, 0, true},
        {128, 280, shared_bytes, 4, 0, false},
        {128, 280, shared_bytes, 16, 4, false},
        {60, 263, shared_bytes, 16, 0, false},
        {61, 263, shared_bytes, 16, 0, true},
        {61, 263, shared_bytes, 16, 0, false, 191},
        {128, 280, shared_bytes, 16, 0, false, 191},
        {80, 268, shared_bytes, 16, 0, true},
        {128, 280, 32768, 0, 0, true},
        {129, 280, 32768, 0, 0, false},
        {16, 128, shared_bytes, 16, 0, false},
        {17, 136, shared_bytes, 16, 0, true, 1088, true},
        {17, 136, shared_bytes, 16, 0, false, 1087},
        {17, 136, shared_bytes - 1, 16, 0, false},
        {17, 136, shared_bytes, 4, 0, false},
        {18, 144, shared_bytes, 16, 0, false},
        {33, 256, shared_bytes, 16, 0, false},
        {34, 256, shared_bytes, 16, 0, false},
        {35, 256, shared_bytes, 16, 0, true, 2048, true},
        {35, 256, shared_bytes, 16, 0, false, 2047},
        {35, 256, shared_bytes - 1, 16, 0, false},
        {35, 256, shared_bytes, 4, 0, false},
        {35, 256, shared_bytes, 16, 4, false},
        {36, 257, shared_bytes, 16, 0, false},
    };
    for (const auto shape : {Shape{2048, 512, 1}, Shape{512, 2048, 8}}) {
        auto ctx = recording_context();
        auto & caps = ctx->global_ctx->capabilities;
        auto & limits = caps.limits;
        constexpr uint64_t total_weight_bytes = 144u * 1024u * 1024u;
        constexpr uint64_t split_weight_bytes = total_weight_bytes / 2;
        limits.maxBufferSize = split ? 256u * 1024u * 1024u : UINT64_C(4294967292);
        limits.maxStorageBufferBindingSize = split ? 128u * 1024u * 1024u : limits.maxBufferSize;
        limits.maxBindingsPerBindGroup = 32;
        limits.maxUniformBuffersPerShaderStage = 12;
        limits.maxUniformBufferBindingSize = 65536;
        limits.minStorageBufferOffsetAlignment = 256;
        limits.maxStorageBuffersPerShaderStage = 8;
        limits.maxComputeWorkgroupSizeX = limits.maxComputeInvocationsPerWorkgroup = 256;
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.max_subgroup_size = 32;
        ctx->global_ctx->vendor = "apple";

        ggml_backend_webgpu_device_context device_context{};
        device_context.webgpu_global_ctx = ctx->global_ctx;
        ggml_backend_device device{};
        device.context = &device_context;
        ggml_backend_buffer_type buffer_type{};
        buffer_type.device = &device;
        unsigned shared_pipeline = 0;
        std::vector<uint8_t> first_params;
        for (uint32_t i = 0; i < std::size(arms); ++i) {
            const auto & arm = arms[i];
            const bool transposed = arm.transposed && (!arm.gate_only || shape.k == 2048);
            limits.maxComputeWorkgroupsPerDimension = arm.max_groups;
            limits.maxComputeWorkgroupStorageSize = arm.workgroup_storage;
            std::unique_ptr<ggml_context, decltype(&ggml_free)> graph(
                ggml_init({ggml_tensor_overhead() * 5, nullptr, true}), &ggml_free);
            auto * weights = ggml_new_tensor_3d(graph.get(), GGML_TYPE_Q4_K, shape.k, shape.m, 256);
            auto * input = ggml_new_tensor_3d(graph.get(), GGML_TYPE_F32, shape.k, shape.input_columns, arm.tokens);
            auto * ids = ggml_new_tensor_2d(graph.get(), GGML_TYPE_I32, 8, arm.tokens);
            auto * dst = ggml_mul_mat_id(graph.get(), weights, input, ids);
            input->nb[2] += arm.activation_padding;
            input->nb[3] = input->nb[2] * arm.tokens;
            // The router can supply a top-eight view of a full expert ranking.
            ids->nb[1] = 256 * sizeof(int32_t);
            ids->nb[2] = ids->nb[3] = ids->nb[1] * arm.tokens;

            const std::array operands{weights, input, ids, dst};
            std::array<ggml_backend_buffer, operands.size()> buffers{};
            std::vector<ggml_backend_webgpu_buffer_context> backing;
            backing.reserve(operands.size());
            for (size_t j = 0; j < operands.size(); ++j) {
                const uint32_t prefix = j == 1 ? arm.activation_prefix : j == 0 && split ? 256u : 0u;
                auto * tensor = operands[j];
                backing.emplace_back(wgpu::Buffer::Acquire(new WGPUBufferImpl), "metadata-only binding",
                                     ctx->global_ctx);
                buffers[j].context = &backing.back();
                buffers[j].size = prefix + ggml_backend_webgpu_buffer_type_get_alloc_size(&buffer_type, tensor);
                buffers[j].buft = &buffer_type;
                buffers[j].iface.get_base = ggml_backend_webgpu_buffer_get_base;
                backing.back().buffer.Get()->logical_size = buffers[j].size;
                tensor->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + prefix);
                tensor->buffer = &buffers[j];
            }
            BICORE_CHECK(ggml_backend_webgpu_device_supports_op(&device, dst));
            const uint32_t tiles = ggml_webgpu_mul_mat_id_max_tiles(dst);
            BICORE_CHECK(tiles == arm.tiles);

            commands = {};
            std::vector<std::vector<WGPUBindGroupEntry>> bindings;
            commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) { bindings.push_back(group.bindings); };
            ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
            ctx->bind_group_cache.begin_graph(i);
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
            const auto groups = tiles * shape.m / (transposed ? 64 : 32);
            const auto grid_y = (groups + arm.max_groups - 1) / arm.max_groups;
            const auto grid_x = (groups + grid_y - 1) / grid_y;
            BICORE_CHECK(matrix.x == grid_x && matrix.y == grid_y && matrix.z == 1 && !matrix.arguments);
            if (transposed) {
                BICORE_CHECK(matrix.y == 1 && matrix.x == groups);
            }
            if (arm.gate_only && transposed) {
                BICORE_CHECK(matrix.x == arm.max_groups && matrix.y == 1);
            }
            const auto & ubo = commands.writes.front().bytes;
            BICORE_CHECK(ubo.size() == 512);
            if (i == 0) {
                first_params = ubo;
            }
            if (i == 1) {
                BICORE_CHECK(ubo == first_params);
            }
            uint32_t input_offset = 0;
            uint32_t ids_stride = 0;
            uint32_t main_tokens = 0;
            std::memcpy(&input_offset, ubo.data() + 256 + sizeof(uint32_t), sizeof(input_offset));
            std::memcpy(&ids_stride, ubo.data() + 5 * sizeof(uint32_t), sizeof(ids_stride));
            std::memcpy(&main_tokens, ubo.data() + 256 + 7 * sizeof(uint32_t), sizeof(main_tokens));
            BICORE_CHECK(input_offset == arm.activation_prefix / sizeof(float) && ids_stride == 256);
            BICORE_CHECK(main_tokens == arm.tokens);
#ifdef GGML_WEBGPU_GPU_PROFILE
            BICORE_CHECK(commands.timestamp_pairs.size() == 2);
#endif
            const auto finished = ctx->active_command_encoder.Finish();
            ctx->global_ctx->queue.Submit(1, &finished);
            drain_queue(ctx->global_ctx->queue.Get());
            BICORE_CHECK(commands.executed == 2 && commands.submissions == 1 && bindings.size() == 2);
            BICORE_CHECK(bindings[0].size() == 5 && bindings[1].size() == (split ? 7u : 6u));
            BICORE_CHECK(bindings[1][0].offset == (split ? 256u : 0u));
            BICORE_CHECK(bindings[1][0].size == (split ? split_weight_bytes : total_weight_bytes));
            if (split) {
                const auto & first = bindings[1][0];
                const auto & second = bindings[1][5];
                BICORE_CHECK(second.buffer == first.buffer && second.offset == first.offset + first.size &&
                             second.size == split_weight_bytes);
                uint32_t split_word = 0;
                std::memcpy(&split_word, ubo.data() + 256 + 13 * sizeof(uint32_t), sizeof(split_word));
                BICORE_CHECK(split_word == split_weight_bytes / sizeof(uint32_t));
            }
            BICORE_CHECK(bindings[0][1].buffer == bindings[1][3].buffer &&
                         bindings[0][1].offset == bindings[1][3].offset && bindings[0][1].size == bindings[1][3].size);
            BICORE_CHECK(bindings[0][2].buffer == bindings[1][4].buffer &&
                         bindings[0][2].offset == bindings[1][4].offset && bindings[0][2].size == bindings[1][4].size);
            ctx->param_arena.reset();

            ggml_webgpu_shader_lib_context selection{};
            selection.src0 = weights;
            selection.src1 = input;
            selection.src2 = ids;
            selection.dst = dst;
            selection.max_wg_size = limits.maxComputeWorkgroupSizeX;
            selection.wg_mem_limit_bytes = arm.workgroup_storage;
            selection.max_workgroups_per_dim = arm.max_groups;
            selection.indexed_src0_aligned = true;
            selection.indexed_src1_vec4_aligned = (arm.activation_prefix % 16 == 0 && arm.activation_padding % 16 == 0);
            selection.indexed_extra_weight_bindings = split ? 1 : 0;
            const auto pipeline = ctx->shader_lib->get_mul_mat_id_pipeline(selection, false);
            BICORE_CHECK(matrix.pipeline == pipeline.pipeline.Get()->id);
            const std::string suffix = split ? "_split_weights" : "";
            BICORE_CHECK((pipeline.name == "mul_mat_id_q4_K_f32_tk64_m64_transposed" + suffix) == transposed);
            const auto & code = pipeline.pipeline.Get()->code;
            BICORE_CHECK((code.find("tiled_few_columns(thread, row_base, bank, columns)") != std::string::npos) ==
                         transposed);
            if (transposed) {
                BICORE_CHECK(!shared_pipeline || shared_pipeline == matrix.pipeline);
                BICORE_CHECK(code.find("#ifdef") == std::string::npos && code.find("#include") == std::string::npos);
                shared_pipeline = matrix.pipeline;
                const std::string stem = arm.gate_only ? "-q4-k-m64-t" + std::to_string(arm.tokens) : "-q4-k-m64";
                const std::string ending = split ? "-split.wgsl" : ".wgsl";
                std::ofstream shader(output / (std::to_string(shape.k) + stem + ending));
                shader << code;
                BICORE_CHECK(bool(shader));
            } else if (i == 0 && split) {
                std::ofstream shader(output / (std::to_string(shape.k) + "-q4-k-paired-split.wgsl"));
                shader << code;
                BICORE_CHECK(bool(shader));
            }
            if (arm.tokens == 61 || (arm.gate_only && transposed)) {
                const auto select = [&] { return ctx->shader_lib->get_mul_mat_id_pipeline(selection, false); };
                BICORE_CHECK(ggml_prec_set_acc(dst, GGML_PREC_F32));
                BICORE_CHECK(select().name == "mul_mat_id_q4_K_f32_tk64_paired" + suffix);
                BICORE_CHECK(ggml_prec_set_acc(dst, GGML_PREC_UNDEFINED));
                BICORE_CHECK(ggml_prec_set_src(dst, GGML_PREC_F32, 1));
                BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, dst));
                BICORE_CHECK(ggml_prec_set_src(dst, GGML_PREC_UNDEFINED, 1));
                auto * scale = ggml_new_tensor_1d(graph.get(), GGML_TYPE_F32, 1);
                dst->src[3] = scale;
                BICORE_CHECK(select().name == "mul_mat_id_q4_K_f32_acc_f32_tk64_paired" + suffix);
                dst->src[3] = nullptr;
                dst->src[4] = scale;
                BICORE_CHECK(select().name == "mul_mat_id_q4_K_f32_tk64_paired" + suffix);
                dst->src[4] = nullptr;
                BICORE_CHECK(select().pipeline.Get() == pipeline.pipeline.Get());
            }
            commands.on_direct_dispatch = {};
        }
    }
}

} // namespace expert_cases
