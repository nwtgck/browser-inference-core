#pragma once

namespace attention_cases {
enum class MaskLayout { standard, per_head, padded_row, absent };

struct Case {
    int64_t width = 128;
    int64_t queries = 128;
    int64_t keys = 1280;
    float max_bias = 0;
    ggml_type kv_type = GGML_TYPE_F16;
    bool overlap = false;
    bool subgroup_matrix = false;
    size_t shared_limit = 32768;
    MaskLayout mask_layout = MaskLayout::standard;
    uint32_t min_subgroup_size = 16;
    uint32_t max_subgroup_size = 16;
    int32_t indexed_mode = 0;
};

static webgpu_pipeline select(const webgpu_context & context, const Case & input) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(ggml_init({32768, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(metadata));
    ggml_webgpu_shader_lib_context shader{};
    shader.src0 = ggml_new_tensor_4d(metadata.get(), GGML_TYPE_F32, input.width, input.queries, 32, 1);
    shader.src1 = ggml_new_tensor_4d(metadata.get(), input.kv_type, input.width, input.keys, 2, 1);
    shader.src2 = ggml_new_tensor_4d(metadata.get(), input.kv_type, input.width, input.keys, 2, 1);
    shader.dst = ggml_flash_attn_ext(metadata.get(), shader.src0, shader.src1, shader.src2, nullptr, 1.0f, 0.0f, 0.0f);
    ggml_set_op_params_f32(shader.dst, 1, input.max_bias);
    if (input.mask_layout != MaskLayout::absent) {
        const auto heads = input.mask_layout == MaskLayout::per_head ? 32 : 1;
        auto * mask = ggml_new_tensor_4d(metadata.get(), GGML_TYPE_F16, input.keys, input.queries, heads, 1);
        if (input.mask_layout == MaskLayout::padded_row) {
            mask->nb[1] += sizeof(uint16_t);
        }
        shader.dst->src[3] = shader.src3 = mask;
    }
    if (input.indexed_mode != 0) {
        shader.dst->src[6] = ggml_new_tensor_3d(metadata.get(), GGML_TYPE_F32, 1025, shader.src0->ne[2], input.queries);
        shader.dst->src[7] = input.indexed_mode == GGML_WEBGPU_FLASH_INDEXED_HALF_POSITIONS
                                 ? ggml_new_tensor_1d(metadata.get(), GGML_TYPE_I32, input.keys + input.queries)
                                 : ggml_new_tensor_2d(metadata.get(), GGML_TYPE_I32, input.keys, input.queries);
        ggml_set_op_params_i32(shader.dst, 5, input.indexed_mode);
    }
    shader.supports_subgroups = true;
    shader.supports_subgroup_matrix = input.subgroup_matrix;
    shader.sg_mat_m = shader.sg_mat_n = shader.sg_mat_k = 8;
    shader.min_subgroup_size = input.min_subgroup_size;
    shader.max_subgroup_size = input.max_subgroup_size;
    shader.max_wg_size = 128;
    shader.wg_mem_limit_bytes = input.shared_limit;
    return context->shader_lib->get_flash_attn_pipeline(shader, input.overlap);
}

static bool skips_masked_tiles(const webgpu_pipeline & pipeline) {
    return pipeline.name.find("_maskskip") != std::string::npos;
}

static uint32_t kv_tile(const webgpu_pipeline & pipeline) {
    return static_cast<const ggml_webgpu_flash_attn_decisions *>(pipeline.context.get())->kv_tile;
}

static void apple_d256_tiles(const std::filesystem::path & output) {
    auto context = recording_context();
    const auto choose = [&](int64_t heads, int64_t queries, int64_t keys,
                            void (*adjust)(ggml_webgpu_shader_lib_context &) = nullptr, bool overlap = false) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({16384, nullptr, true}), ggml_free);
        const auto input = [&](ggml_type type, int64_t h, int64_t n) {
            return ggml_permute(meta.get(), ggml_new_tensor_3d(meta.get(), type, 256, h, n), 0, 2, 1, 3);
        };
        ggml_webgpu_shader_lib_context shader{};
        shader.src0 = input(GGML_TYPE_F32, heads, queries);
        shader.src1 = input(GGML_TYPE_F16, 2, keys);
        shader.src2 = input(GGML_TYPE_F16, 2, keys);
        shader.src3 = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F16, keys, queries);
        shader.dst =
            ggml_flash_attn_ext(meta.get(), shader.src0, shader.src1, shader.src2, shader.src3, 1.0f / 16, 0.0f, 0.0f);
        shader.vendor = "apple";
        shader.supports_subgroups = true;
        shader.sg_mat_m = shader.sg_mat_n = shader.sg_mat_k = 8;
        shader.min_subgroup_size = shader.max_subgroup_size = 32;
        shader.max_wg_size = 128;
        shader.wg_mem_limit_bytes = 32768;
        if (adjust) {
            adjust(shader);
        }
        return context->shader_lib->get_flash_attn_pipeline(shader, overlap);
    };
    const auto stock = choose(16, 64, 512);
    const auto retained = choose(24, 128, 512);
    BICORE_CHECK(kv_tile(stock) == 24 && kv_tile(retained) == 23);
    BICORE_CHECK(!skips_masked_tiles(stock) && !skips_masked_tiles(retained));
    BICORE_CHECK(stock.pipeline.Get() != retained.pipeline.Get() && retained.name.ends_with("_kv23"));
    for (const auto keys : {256, 512}) {
        for (const auto queries : {31, 32, 64, 127, 128}) {
            BICORE_CHECK(choose(24, queries, keys).pipeline.Get() == retained.pipeline.Get());
            const auto & expected = queries >= 127 ? retained : stock;
            BICORE_CHECK(choose(16, queries, keys).pipeline.Get() == expected.pipeline.Get());
        }
    }
    BICORE_CHECK(choose(24, 31, 768).pipeline.Get() == retained.pipeline.Get());
    BICORE_CHECK(choose(16, 31, 768).pipeline.Get() == stock.pipeline.Get());
    BICORE_CHECK(kv_tile(choose(24, 32, 768)) == 54 && skips_masked_tiles(choose(24, 32, 768)));
    for (const auto queries : {30, 33, 63, 65, 126, 129}) {
        BICORE_CHECK(choose(24, queries, 512).pipeline.Get() == stock.pipeline.Get());
    }
    for (const auto keys : {255, 257, 511, 513, 767, 769}) {
        BICORE_CHECK(choose(24, 31, keys).pipeline.Get() == stock.pipeline.Get());
    }
    BICORE_CHECK(kv_tile(choose(32, 128, 512)) == 24 && kv_tile(choose(24, 128, 512, nullptr, true)) == 24);
    const auto unchanged = [&](void (*adjust)(ggml_webgpu_shader_lib_context &)) {
        BICORE_CHECK(kv_tile(choose(24, 128, 512, adjust)) == 24);
    };
    unchanged([](auto & s) { s.vendor = "amd"; });
    unchanged([](auto & s) { s.min_subgroup_size = 16; });
    unchanged([](auto & s) { s.min_subgroup_size = s.max_subgroup_size = 16; });
    unchanged([](auto & s) { s.wg_mem_limit_bytes = 32767; });
    unchanged([](auto & s) { s.wg_mem_limit_bytes = 32769; });
    unchanged([](auto & s) { s.src0->ne[3] = 2; });
    unchanged([](auto & s) { s.src1->ne[2] = s.src2->ne[2] = 4; });
    unchanged([](auto & s) { s.src1->nb[1] *= 2; });
    unchanged([](auto & s) { s.dst->src[3] = s.src3 = nullptr; });
    unchanged([](auto & s) { s.src3->ne[2] = 24; });
    unchanged([](auto & s) { s.dst->src[4] = s.src4 = s.src0; });
    unchanged([](auto & s) { s.dst->src[6] = s.src0; });
    unchanged([](auto & s) { ggml_set_op_params_f32(s.dst, 0, 1.0f); });
    unchanged([](auto & s) { ggml_set_op_params_f32(s.dst, 1, 8.0f); });
    unchanged([](auto & s) { ggml_set_op_params_f32(s.dst, 2, 2.0f); });
    const auto matrix = choose(24, 128, 512, [](auto & s) { s.supports_subgroup_matrix = true; });
    BICORE_CHECK(kv_tile(matrix) != 23);
    for (const auto & pipeline : {stock, retained}) {
        std::ofstream shader(output / ("flash-attn-d256-kv" + std::to_string(kv_tile(pipeline)) + ".wgsl"));
        BICORE_CHECK(bool(shader << pipeline.pipeline.Get()->code));
    }
}

static void compact_flash_query_reuse() {
    constexpr int32_t positions = GGML_WEBGPU_FLASH_INDEXED_HALF_POSITIONS;
    auto context = recording_context();
    const Case target{.indexed_mode = positions};
    const Case fixed32{.min_subgroup_size = 32, .max_subgroup_size = 32, .indexed_mode = positions};
    const auto baseline = select(context, fixed32);
    const auto paired = select(context, target);
    const auto uses_reuse = [](const webgpu_pipeline & pipeline) { return pipeline.name.ends_with("_reuse_q"); };
    BICORE_CHECK(kv_tile(baseline) == 64 && kv_tile(paired) == 64);
    BICORE_CHECK(uses_reuse(paired) && !uses_reuse(baseline));
    const auto below_limit = select(recording_context(), {.shared_limit = 32767, .indexed_mode = positions});
    BICORE_CHECK(kv_tile(below_limit) == 64 && !uses_reuse(below_limit));
    BICORE_CHECK(paired.pipeline.Get() != baseline.pipeline.Get());
    BICORE_CHECK(select(context, target).pipeline.Get() == paired.pipeline.Get());
    BICORE_CHECK(select(context, fixed32).pipeline.Get() == baseline.pipeline.Get());
    const auto & code = paired.pipeline.Get()->code;
    BICORE_CHECK(code.find("kv_count == 64u && subgroup_size == 16u && score_slots == 4u && full_subgroup") !=
                 std::string::npos);
    BICORE_CHECK(code.find("dots.w += dot") != std::string::npos);
    BICORE_CHECK(code.find("dot_val += dot(vec4<f32>(qv), vec4<f32>(kv))") != std::string::npos);
    BICORE_CHECK(code.find("dot_val += slope * f32(mask_values[slot])") != std::string::npos);

    const auto variable_context = recording_context();
    const auto variable = select(variable_context, {.max_subgroup_size = 32, .indexed_mode = positions});
    BICORE_CHECK(variable.name.find("_tile_sg16_32") != std::string::npos && !uses_reuse(variable));

    for (const auto & input : std::array{
             Case{}, Case{.indexed_mode = GGML_WEBGPU_FLASH_INDEXED_HALF_BIAS},
             Case{.shared_limit = 21536, .indexed_mode = positions}, Case{.queries = 31, .indexed_mode = positions},
             Case{.keys = 767, .indexed_mode = positions}, Case{.width = 256, .indexed_mode = positions}}) {
        const auto stock = select(context, input);
        BICORE_CHECK(!uses_reuse(stock));
        BICORE_CHECK(stock.pipeline.Get()->code.find("dots.w += dot") == std::string::npos);
    }
}

static void packed_f16_tile_storage(const std::filesystem::path & output) {
    constexpr std::string_view word_storage = "var<workgroup> kv_shmem: array<u32, kv_shmem_size / 2u>;";
    for (const uint32_t subgroup : {16u, 32u}) {
        for (const int64_t keys : {2048, 4096}) {
            auto context = recording_context();
            const Case input{.width = 256,
                             .queries = 32,
                             .keys = keys,
                             .min_subgroup_size = subgroup,
                             .max_subgroup_size = subgroup};
            const auto pipeline = select(context, input);
            const auto * decisions = static_cast<const ggml_webgpu_flash_attn_decisions *>(pipeline.context.get());
            BICORE_CHECK(!decisions->use_sg_matrix && decisions->q_tile == 4 && decisions->kv_tile == 54 &&
                         decisions->wg_size == 128);
            BICORE_CHECK(skips_masked_tiles(pipeline));
            const auto & code = pipeline.pipeline.Get()->code;
            BICORE_CHECK(code.find(word_storage) != std::string::npos);
            BICORE_CHECK(code.find("var<workgroup> kv_shmem: array<f16, kv_shmem_size>;") == std::string::npos);
            std::ofstream shader(output / ("flash-attn-packed-stock-sg" + std::to_string(subgroup) + "-kv" +
                                           std::to_string(keys) + ".wgsl"));
            shader << code;
            BICORE_CHECK(bool(shader));
        }
    }
    for (const auto & input : std::array{
             Case{.width = 256, .queries = 32, .keys = 2048, .max_subgroup_size = 32},
             Case{.width = 256, .queries = 32, .keys = 2048, .min_subgroup_size = 8, .max_subgroup_size = 32},
             Case{.width = 128, .queries = 32, .keys = 2048}, Case{.width = 256, .queries = 31, .keys = 2048},
             Case{.width = 256, .queries = 32, .keys = 767},
             Case{.width = 256, .queries = 32, .keys = 2048, .kv_type = GGML_TYPE_Q8_0},
             Case{.width = 256, .queries = 32, .keys = 2048, .mask_layout = MaskLayout::absent},
             Case{.width = 256, .queries = 32, .keys = 2048, .indexed_mode = GGML_WEBGPU_FLASH_INDEXED_HALF_BIAS}}) {
        auto context = recording_context();
        BICORE_CHECK(select(context, input).pipeline.Get()->code.find(word_storage) == std::string::npos);
    }
}

static void vector_mask_dispatch(const std::filesystem::path & output) {
    auto ctx = recording_context();
    auto & capabilities = ctx->global_ctx->capabilities;
    auto & limits = capabilities.limits;
    capabilities.supports_subgroups = true;
    capabilities.min_subgroup_size = capabilities.max_subgroup_size = 32;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 1024;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 1024 * 1024 * 1024;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 8,
                          limits.minStorageBufferOffsetAlignment);

    ggml_webgpu_shader_lib_context block{};
    block.max_wg_size = limits.maxComputeInvocationsPerWorkgroup;
    const auto chosen = ctx->shader_lib->get_flash_attn_blk_pipeline(block, 32);
    BICORE_CHECK(chosen.name == "flash_attn_vec_blk_kvt32_wg32");
    const auto partial = ctx->shader_lib->get_flash_attn_blk_pipeline(block, 19);
    BICORE_CHECK(partial.name == "flash_attn_vec_blk_kvt19_wg32" && partial.pipeline.Get() != chosen.pipeline.Get());
    block.max_wg_size = 16;
    const auto lower = ctx->shader_lib->get_flash_attn_blk_pipeline(block, 32);
    BICORE_CHECK(lower.name == "flash_attn_vec_blk_kvt32_wg16" && lower.pipeline.Get() != chosen.pipeline.Get());
    block.max_wg_size = 256;
    BICORE_CHECK(ctx->shader_lib->get_flash_attn_blk_pipeline(block, 32).pipeline.Get() == chosen.pipeline.Get());

    ggml_backend_webgpu_device_context bridge{};
    bridge.webgpu_global_ctx = ctx->global_ctx;
    ggml_backend_device device{};
    device.context = &bridge;
    ggml_backend_buffer_type buffer_type{};
    buffer_type.device = &device;
    struct Panel {
        uint32_t keys;
        bool masked;
        bool bitset;
    };
    uint64_t short_pipeline = 0;
    uint64_t bitset_pipeline = 0;
    for (const auto [keys, masked, bitset] :
         {Panel{256, true, false}, Panel{256, false, false}, Panel{16128, true, false}, Panel{16384, true, true},
          Panel{16384, false, false}, Panel{32768, true, true}}) {
        // Exercise upstream's 2D split and reduce on the same tensors as the single-row dispatch.
        const bool wrap_grid = !masked && keys == 256;
        limits.maxComputeWorkgroupsPerDimension = wrap_grid ? 15 : 65535;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(ggml_init({32768, nullptr, true}), ggml_free);
        auto * q = ggml_new_tensor_4d(metadata.get(), GGML_TYPE_F32, 128, 1, 24, 1);
        auto * k = ggml_new_tensor_4d(metadata.get(), GGML_TYPE_F16, 128, keys, 8, 1);
        auto * v = ggml_new_tensor_4d(metadata.get(), GGML_TYPE_F16, 128, keys, 8, 1);
        auto * mask = masked ? ggml_new_tensor_4d(metadata.get(), GGML_TYPE_F16, keys, 1, 24, 1) : nullptr;
        auto * dst = ggml_flash_attn_ext(metadata.get(), q, k, v, mask, 1.0f, 0.0f, 0.0f);
        const auto operands = std::array{q, k, v, mask, dst};
        std::array<ggml_backend_buffer, operands.size()> buffers{};
        std::vector<ggml_backend_webgpu_buffer_context> backing;
        backing.reserve(operands.size());
        for (size_t i = 0; i < operands.size(); ++i) {
            if (!operands[i])
                continue;
            backing.emplace_back(wgpu::Buffer::Acquire(new WGPUBufferImpl), "attention test", ctx->global_ctx);
            buffers[i].context = &backing.back();
            buffers[i].size = ggml_backend_webgpu_buffer_type_get_alloc_size(&buffer_type, operands[i]);
            operands[i]->data = webgpu_ptr_base;
            operands[i]->buffer = &buffers[i];
        }
        const auto op = ggml_webgpu_flash_attn_prepare(ctx, q, k, v, mask, nullptr, dst);
        const auto split = ctx->shader_lib->get_flash_attn_vec_pipeline(op.shader_lib_ctx, op.kv_overlap);
        BICORE_CHECK(split.name.ends_with("_block_bitset") == bitset);
        BICORE_CHECK((split.pipeline.Get()->code.find("workgroupUniformLoad(&block_states)") != std::string::npos) ==
                     bitset);
        if (keys == 256 && masked) {
            short_pipeline = split.pipeline.Get()->id;
        }
        if (keys == 16128) {
            BICORE_CHECK(split.pipeline.Get()->id == short_pipeline);
        }
        if (keys == 16384 && bitset) {
            bitset_pipeline = split.pipeline.Get()->id;
            BICORE_CHECK(bitset_pipeline != short_pipeline);
        }
        if (keys == 32768) {
            BICORE_CHECK(split.pipeline.Get()->id == bitset_pipeline);
        }
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
        commands = {};
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->batch_compute_passes = true;
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        const auto encoded = ggml_webgpu_flash_attn(ctx, q, k, v, mask, nullptr, dst);
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
#endif
        BICORE_CHECK(encoded.num_kernels == (masked ? 3u : 2u) && commands.dispatches.size() == encoded.num_kernels);
        const auto & split_dispatch = commands.dispatches[masked ? 1u : 0u];
        BICORE_CHECK(split_dispatch.pipeline == split.pipeline.Get()->id);
        const auto & reduce_dispatch = commands.dispatches.back();
        if (wrap_grid) {
            // 96 splits fit into a padded 14 x 7 grid, then 24 rows fit into 12 x 2.
            BICORE_CHECK(split_dispatch.x == 14u && split_dispatch.y == 7u);
            BICORE_CHECK(reduce_dispatch.x == 12u && reduce_dispatch.y == 2u);
        } else {
            BICORE_CHECK(split_dispatch.x == 24u * ggml_webgpu_flash_attn_vec_nwg(32u, 32u, keys) &&
                         split_dispatch.y == 1u);
            BICORE_CHECK(reduce_dispatch.x == 24u && reduce_dispatch.y == 1u);
        }
        ctx->param_arena.flush(ctx->global_ctx->queue);
        if (masked) {
            const auto & dispatch = commands.dispatches[0];
            BICORE_CHECK(dispatch.pipeline == chosen.pipeline.Get()->id && dispatch.x == keys / 32u &&
                         dispatch.y == 24);
            BICORE_CHECK(commands.writes.size() == 1 && commands.writes[0].bytes.size() >= 32);
            std::array<uint32_t, 8> params{};
            std::memcpy(params.data(), commands.writes[0].bytes.data(), sizeof(params));
            BICORE_CHECK((params == std::array<uint32_t, 8>{0, 1, keys, keys * 24u, keys, 24, keys / 32u, 1}));
        } else {
            BICORE_CHECK(commands.dispatches[0].pipeline != chosen.pipeline.Get()->id);
        }
        const auto finished = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &finished);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(commands.executed == encoded.num_kernels);
        ctx->param_arena.reset();
    }
    for (const auto & pipeline : {chosen, partial}) {
        std::ofstream shader(output / (pipeline.name + ".wgsl"));
        shader << pipeline.pipeline.Get()->code;
        BICORE_CHECK(bool(shader));
    }
}

enum class HeadPairRejection { none, masked_dot, both, grouped_four, grouped_eight, two_key_rows };

#ifdef GGML_WEBGPU_GPU_PROFILE
static void check_topology_capture(webgpu_context & ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                   ggml_tensor * mask, ggml_tensor * dst) {
    using samples = webgpu_profile_distributions;
    auto & global = *ctx->global_ctx;
    auto & limits = global.capabilities.limits;
    limits.maxBindingsPerBindGroup = 9;
    ctx->batch_compute_passes = false;
    ggml_webgpu_create_buffer(global.device, ctx->profile_timestamp_dev_buf, samples::topology_device_bytes,
                              wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc |
                                  wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Storage,
                              "topology test source");
    ggml_webgpu_create_buffer(global.device, ctx->profile_timestamp_host_buf, samples::host_bytes,
                              wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "topology test readback");
    mask->op = GGML_OP_TOP_K_MASK;
    ggml_set_op_params_i32(mask, 0, 1);
    ggml_set_op_params_i32(dst, 4, 2051);
    for (uint32_t step = 0; step < 4; ++step) {
        if (step > 1)
            ctx->profile_distributions = {};
        limits.maxStorageBuffersPerShaderStage = step == 2 ? 7u : 8u;
        const bool expected = step == 0 || step == 3;
        commands = {};
        commands.validate_storage_usage = true;
        bool sampled = false;
        commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
            if (group.bindings.size() != 9)
                return;
            const auto & binding = group.bindings[7];
            BICORE_CHECK(binding.buffer == ctx->profile_timestamp_dev_buf.Get());
            BICORE_CHECK(binding.offset == samples::topology_device_offset && binding.size == samples::topology_bytes);
            auto * bytes = binding.buffer->bytes.data() + binding.offset;
            BICORE_CHECK(std::all_of(bytes, bytes + binding.size, [](uint8_t byte) { return byte == 0; }));
            std::array<uint32_t, 64> payload{};
            payload[0] = payload[7] = 32;
            payload[1] = payload[8] = 2;
            payload[2] = payload[4] = payload[5] = payload[9] = payload[10] = 16;
            payload[41] = k->ne[1];
            payload[42] = q->ne[2];
            std::memcpy(bytes, payload.data(), sizeof(payload));
            sampled = true;
        };
        ctx->active_command_encoder = global.device.CreateCommandEncoder();
        ctx->profile_timestamp_query_count = 0;
        ctx->bind_group_cache.begin_graph(global.buffer_generation.load());
        const auto encoded = ggml_webgpu_flash_attn(ctx, q, k, v, mask, nullptr, dst);
        ctx->bind_group_cache.end_graph();
        BICORE_CHECK(encoded.num_kernels == 3 && commands.dispatches.size() == 3);
        const auto & split = ctx->bind_group_cache.slots[1];
        BICORE_CHECK(split.pipeline.Get()->name.ends_with("_profile_qsa_t1_topology") == expected);
        BICORE_CHECK((split.pipeline.Get()->name.find("_two_key_rows") != std::string::npos) == (k->ne[1] >= 16384));
        BICORE_CHECK(split.bindings.size() == (expected ? 9 : 8));
        ctx->param_arena.flush(global.queue);
        const auto command = ctx->active_command_encoder.Finish();
        global.queue.Submit(1, &command);
        uint32_t inflight = 1;
        ggml_backend_webgpu_collect_profile_results(ctx, encoded.pipeline_names, inflight);
        BICORE_CHECK(commands.maps == 1 && commands.unmaps == 1 && commands.submissions == 2 && sampled == expected);
        BICORE_CHECK(ctx->profile_distributions.can_capture_topology(ctx->profile_timestamp_host_buf) == (step == 2));
        ctx->param_arena.reset();
        commands.on_direct_dispatch = {};
    }
}
#endif

static void vector_head_pair_dispatch(const std::filesystem::path & output, uint32_t subgroup,
                                      HeadPairRejection rejection = HeadPairRejection::none, uint32_t keys = 16384,
                                      bool topology = false) {
    constexpr int64_t dim = 256, heads = 16, kv_heads = 2;
    constexpr uint32_t shared_bytes = 5520;
    constexpr uint32_t four_head_bytes = 9872, eight_head_bytes = 18576;
    constexpr int32_t visible_limit = 2051;
    auto ctx = recording_context();
    auto & caps = ctx->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = subgroup;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 64 * 1024 * 1024;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 8,
                          limits.minStorageBufferOffsetAlignment);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({32768, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(meta));
    auto * q = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, dim, 1, heads);
    auto * k_root = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F16, dim, kv_heads, keys);
    auto * v_root = ggml_dup_tensor(meta.get(), k_root);
    auto * k = ggml_permute(meta.get(), k_root, 0, 2, 1, 3);
    auto * v = ggml_permute(meta.get(), v_root, 0, 2, 1, 3);
    auto * mask = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F16, keys, 1);
    auto * dst = ggml_flash_attn_ext(meta.get(), q, k, v, mask, 1.0f / 16.0f, 0.0f, 0.0f);

    auto * raw = new WGPUBufferImpl;
    raw->logical_size = limits.maxBufferSize;
    raw->usage = WGPUBufferUsage_Storage;
    ggml_backend_webgpu_buffer_context backing(wgpu::Buffer::Acquire(raw), "Vector attention arena", ctx->global_ctx);
    ggml_backend_buffer arena{};
    arena.context = &backing;
    arena.iface.get_base = ggml_backend_webgpu_buffer_get_base;
    arena.size = raw->logical_size;
    constexpr size_t mib = 1024 * 1024;
    const std::array roots{q, k_root, v_root, mask, dst};
    constexpr std::array<size_t, roots.size()> offsets{32, mib + 16, 18 * mib + 24, 35 * mib + 4, 36 * mib + 16};
    for (size_t i = 0; i < roots.size(); ++i) {
        BICORE_CHECK(offsets[i] + ggml_nbytes(roots[i]) <= (i + 1 < roots.size() ? offsets[i + 1] : arena.size));
        roots[i]->buffer = &arena;
        roots[i]->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offsets[i]);
    }
    BICORE_CHECK(ggml_backend_view_init(k) == GGML_STATUS_SUCCESS);
    BICORE_CHECK(ggml_backend_view_init(v) == GGML_STATUS_SUCCESS);

#ifdef GGML_WEBGPU_GPU_PROFILE
    if (topology) {
        check_topology_capture(ctx, q, k, v, mask, dst);
        return;
    }
#else
    GGML_UNUSED(topology);
#endif

    using Region = std::pair<uint64_t, uint64_t>;
    struct Dispatch {
        wgpu::ComputePipeline pipeline;
        std::vector<Region> buffers;
        std::vector<uint32_t> params;
    };
    const auto suffix = "_head_pair_sg" + std::to_string(subgroup);
    const auto save = [&](const char * suffix_name, const Dispatch & item) {
        if (output.empty()) {
            return;
        }
        std::string stem = "vec-head-pair-sg" + std::to_string(subgroup);
        if (keys < 16384) {
            stem += "-k" + std::to_string(keys);
        }
        std::ofstream shader_file(output / (stem + suffix_name + ".wgsl"));
        std::ofstream params_file(output / (stem + suffix_name + ".params"), std::ios::binary);
        shader_file << item.pipeline.Get()->code;
        params_file.write(reinterpret_cast<const char *>(item.params.data()), item.params.size() * sizeof(uint32_t));
        BICORE_CHECK(bool(shader_file) && bool(params_file));
    };
    auto encode_heads = [&](uint32_t head_group, bool cold = false) {
        auto generation = ctx->global_ctx->buffer_generation.load(std::memory_order_relaxed);
        ctx->bind_group_cache.begin_graph(generation);
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
        commands = {};
        commands.validate_storage_usage = keys < 16384;
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->batch_compute_passes = true;
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        bool attempted = false;
        const auto encoded = ggml_webgpu_flash_attn(ctx, q, k, v, mask, nullptr, dst, &attempted);
        BICORE_CHECK(attempted == cold);
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
#endif
        ctx->bind_group_cache.end_graph();
        ctx->param_arena.flush(ctx->global_ctx->queue);
        const auto finished = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &finished);
        drain_queue(ctx->global_ctx->queue.Get());
        const auto & slots = ctx->bind_group_cache.slots;
        BICORE_CHECK(encoded.num_kernels == 3 && commands.dispatches.size() == 3 && commands.executed == 3 &&
                     slots.size() == 3);
        // The two cases at the lower boundary use half the full split count.
        const uint32_t splits = keys <= subgroup * 32u ? subgroup / 2u : subgroup;
        const std::array<uint32_t, 3> dispatch_x{keys / 32u, uint32_t(heads) * splits / head_group, heads};
        constexpr std::array<size_t, 3> uniform_words{8, 36, 7};
        constexpr std::array<size_t, 3> storage_bindings{2, 7, 2};
        std::array<Dispatch, 3> result;
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto & slot = slots[i];
            const auto & dispatch = commands.dispatches[i];
            BICORE_CHECK(slot.pipeline.Get()->id == dispatch.pipeline);
            BICORE_CHECK(dispatch.x == dispatch_x[i] && dispatch.y == 1 && dispatch.z == 1);
            BICORE_CHECK(slot.bindings.size() == storage_bindings[i] + 1);
            result[i].pipeline = slot.pipeline;
            for (size_t j = 0; j < storage_bindings[i]; ++j) {
                const auto & binding = slot.bindings[j];
                BICORE_CHECK(binding.binding_index == j && binding.buffer.Get() == raw);
                result[i].buffers.emplace_back(binding.offset, binding.size);
            }
            const auto & uniform = slot.bindings.back();
            BICORE_CHECK(uniform.binding_index == storage_bindings[i] && uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
            const auto & data = uniform.buffer.Get()->bytes;
            BICORE_CHECK(uniform.offset + uniform.size <= data.size());
            result[i].params.resize(uniform_words[i]);
            std::memcpy(result[i].params.data(), data.data() + uniform.offset, uniform_words[i] * sizeof(uint32_t));
        }
        ctx->param_arena.reset();
        return result;
    };
    const auto encode = [&](bool paired, bool cold = false) { return encode_heads(paired ? 2u : 1u, cold); };
    const auto same_bindings = [&](const auto & baseline, const auto & grouped) {
        BICORE_CHECK(grouped[0].pipeline.Get() == baseline[0].pipeline.Get() &&
                     grouped[2].pipeline.Get() == baseline[2].pipeline.Get());
        for (size_t i = 0; i < grouped.size(); ++i) {
            BICORE_CHECK(grouped[i].buffers == baseline[i].buffers && grouped[i].params == baseline[i].params);
        }
    };

    limits.maxComputeWorkgroupStorageSize = shared_bytes - 1;
    const auto stock = encode(false);
    limits.maxComputeWorkgroupStorageSize = shared_bytes;
    const auto pushes_before = pushes;
    if (keys < 16384) {
        limits.maxComputeWorkgroupStorageSize = eight_head_bytes;
        if (keys <= subgroup * 32u) {
            ggml_set_op_params_i32(dst, 4, visible_limit);
            BICORE_CHECK(encode(false)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
            return;
        }
        BICORE_CHECK(encode(false)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
        ggml_set_op_params_i32(dst, 4, visible_limit + 1);
        BICORE_CHECK(encode(false)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
        ggml_set_op_params_i32(dst, 4, visible_limit);
        limits.maxComputeWorkgroupStorageSize = four_head_bytes - 1;
        BICORE_CHECK(encode(false)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
        limits.maxComputeWorkgroupStorageSize = four_head_bytes;

        if (rejection == HeadPairRejection::grouped_four) {
            inject = WGPUErrorType_Validation;
            BICORE_CHECK(encode(false, true)[1].pipeline.Get() == stock[1].pipeline.Get());
            BICORE_CHECK(inject == WGPUErrorType_NoError && pushes == pushes_before + 3);
            BICORE_CHECK(encode(false)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before + 3);
            return;
        }

        on_wait_once = [&] { ggml_set_op_params_i32(dst, 4, visible_limit + 1); };
        BICORE_CHECK(encode(false, true)[1].pipeline.Get() == stock[1].pipeline.Get() && !on_wait_once);
        ggml_set_op_params_i32(dst, 4, visible_limit);
        limits.maxComputeWorkgroupStorageSize = eight_head_bytes - 1;
        const auto four = encode_heads(4);
        BICORE_CHECK(four[1].pipeline.Get()->name.ends_with("_masked_dot_q4"));
        same_bindings(stock, four);
        limits.maxComputeWorkgroupStorageSize = eight_head_bytes;
        if (rejection == HeadPairRejection::grouped_eight) {
            inject = WGPUErrorType_Validation;
            BICORE_CHECK(encode_heads(4, true)[1].pipeline.Get() == four[1].pipeline.Get());
            BICORE_CHECK(inject == WGPUErrorType_NoError && pushes == pushes_before + 6);
            return;
        }
        const auto eight = encode_heads(8, true);
        BICORE_CHECK(eight[1].pipeline.Get()->name.ends_with("_masked_dot_q8") && pushes == pushes_before + 6);
        same_bindings(stock, eight);
        save("-stock", stock[1]);
        save("-q4", four[1]);
        save("-q8", eight[1]);
        save("-reduce", stock[2]);
        return;
    }
    if (rejection == HeadPairRejection::two_key_rows) {
        BICORE_CHECK(subgroup == 32u);
        ggml_set_op_params_i32(dst, 4, visible_limit);
        limits.maxComputeWorkgroupStorageSize = eight_head_bytes;
        inject = WGPUErrorType_Validation;
        const auto fallback = encode_heads(8, true);
        BICORE_CHECK(fallback[1].pipeline.Get()->name.ends_with("_masked_dot_q8"));
        same_bindings(stock, fallback);
        BICORE_CHECK(inject == WGPUErrorType_NoError && pushes == pushes_before + 6);
        BICORE_CHECK(encode_heads(8)[1].pipeline.Get() == fallback[1].pipeline.Get() && pushes == pushes_before + 6);
        return;
    }
    if (rejection == HeadPairRejection::grouped_four || rejection == HeadPairRejection::grouped_eight) {
        const bool reject_eight = rejection == HeadPairRejection::grouped_eight;
        ggml_set_op_params_i32(dst, 4, 1);
        limits.maxComputeWorkgroupStorageSize = reject_eight ? eight_head_bytes : four_head_bytes;
        inject = WGPUErrorType_Validation;
        const bool reject_two_key_rows = reject_eight && subgroup == 32u;
        if (reject_two_key_rows) {
            on_wait_once = [] { inject = WGPUErrorType_Validation; };
        }
        const uint32_t fallback_heads = reject_eight ? 4u : 2u;
        const auto fallback = encode_heads(fallback_heads, true);
        const auto suffix = reject_eight ? "_masked_dot_q4" : "_masked_dot";
        const auto pushes_after = pushes_before + (reject_two_key_rows ? 9 : 6);
        BICORE_CHECK(fallback[1].pipeline.Get()->name.ends_with(suffix));
        same_bindings(stock, fallback);
        BICORE_CHECK(!on_wait_once && inject == WGPUErrorType_NoError && pushes == pushes_after);
        BICORE_CHECK(encode_heads(fallback_heads)[1].pipeline.Get() == fallback[1].pipeline.Get() &&
                     pushes == pushes_after);
        return;
    }
    if (rejection != HeadPairRejection::none) {
        const bool paired_fallback = rejection == HeadPairRejection::masked_dot;
        inject = WGPUErrorType_Validation;
        if (!paired_fallback) {
            on_wait_once = [] { inject = WGPUErrorType_Validation; };
        }
        const auto fallback = encode(paired_fallback, true);
        const auto pushes_after = pushes_before + 6;
        BICORE_CHECK(!on_wait_once && inject == WGPUErrorType_NoError && pushes == pushes_after);
        if (paired_fallback) {
            BICORE_CHECK(fallback[1].pipeline.Get()->name.ends_with(suffix));
            save("-main", fallback[1]);
        } else {
            BICORE_CHECK(fallback[1].pipeline.Get() == stock[1].pipeline.Get());
        }
        for (size_t i = 0; i < stock.size(); ++i) {
            BICORE_CHECK(fallback[i].buffers == stock[i].buffers && fallback[i].params == stock[i].params);
        }
        BICORE_CHECK(encode(paired_fallback)[1].pipeline.Get() == fallback[1].pipeline.Get() && pushes == pushes_after);
        return;
    }
    auto moved_q = *q;
    moved_q.data = static_cast<uint8_t *>(q->data) + 16;
    on_wait_once = [&] { dst->src[0] = &moved_q; };
    const auto moved = encode(true, true);
    BICORE_CHECK(!on_wait_once && dst->src[0] == &moved_q && pushes == pushes_before + 3);
    BICORE_CHECK(moved[1].params[0] == stock[1].params[0] + 4);
    dst->src[0] = q;
    const auto paired = encode(true);
    BICORE_CHECK(
        paired[1].pipeline.Get()->name.ends_with(suffix + (subgroup == 16u ? "_masked_dot" : "_partial_masked_dot")) &&
        stock[1].pipeline.Get() != paired[1].pipeline.Get());
    BICORE_CHECK(paired[0].pipeline.Get() == stock[0].pipeline.Get() &&
                 paired[2].pipeline.Get() == stock[2].pipeline.Get());
    for (size_t i = 0; i < stock.size(); ++i) {
        BICORE_CHECK(stock[i].buffers == paired[i].buffers && stock[i].params == paired[i].params);
    }
    BICORE_CHECK(paired[1].params[6] == heads && paired[1].params[7] == 1 && paired[1].params[35] == subgroup);
    BICORE_CHECK(paired[2].params[0] == heads && paired[2].params[4] == subgroup);
    BICORE_CHECK(encode(true)[1].pipeline.Get() == paired[1].pipeline.Get());
    limits.maxComputeWorkgroupSizeX = subgroup - 1;
    BICORE_CHECK(encode(false)[1].pipeline.Get() == stock[1].pipeline.Get());
    limits.maxComputeWorkgroupSizeX = 256;

    const auto op = ggml_webgpu_flash_attn_prepare(ctx, q, k, v, mask, nullptr, dst);
    auto reduce_shape = op.shader_lib_ctx;
    BICORE_CHECK(ctx->shader_lib->get_flash_attn_vec_reduce_pipeline(reduce_shape).pipeline.Get() ==
                 paired[2].pipeline.Get());
    reduce_shape.min_subgroup_size /= 2u;
    const auto varying_reduce = ctx->shader_lib->get_flash_attn_vec_reduce_pipeline(reduce_shape);
    BICORE_CHECK(varying_reduce.pipeline.Get() != paired[2].pipeline.Get());
    BICORE_CHECK(ctx->shader_lib->get_flash_attn_vec_reduce_pipeline(reduce_shape).pipeline.Get() ==
                 varying_reduce.pipeline.Get());
    auto shape = op.shader_lib_ctx;
    auto head_mask = *mask;
    head_mask.ne[2] = heads;
    shape.src3 = &head_mask;
    const auto ineligible = [&](bool overlap = false) {
        // The common pipeline key reads graph inputs, while the paired selector also checks the shader context.
        auto node = *shape.dst;
        node.src[1] = shape.src1;
        node.src[2] = shape.src2;
        node.src[3] = shape.src3;
        node.src[4] = shape.src4;
        auto candidate = shape;
        candidate.dst = &node;
        for (const bool prefer_masked_dot : {false, true}) {
            bool created = false;
            const auto selected =
                ctx->shader_lib->get_flash_attn_vec_head_pair_pipeline(candidate, overlap, created, prefer_masked_dot);
            BICORE_CHECK(!selected.pipeline && !created && pushes == pushes_before + 3);
        }
    };
    ineligible();
    shape = op.shader_lib_ctx;
    ineligible(true);
    shape.min_subgroup_size /= 2u;
    ineligible();
    if (subgroup == 32u) {
        shape.min_subgroup_size = 8u;
        ineligible();
    }
    shape = op.shader_lib_ctx;
    ggml_set_op_params_f32(dst, 1, 8.0f);
    ineligible();
    ggml_set_op_params_f32(dst, 1, 0.0f);
    ggml_set_op_params_f32(dst, 2, 2.0f);
    ineligible();
    ggml_set_op_params_f32(dst, 2, 0.0f);
    shape.src4 = ggml_new_tensor_1d(meta.get(), GGML_TYPE_F32, heads);
    ineligible();
    shape = op.shader_lib_ctx;
    auto short_k = *k;
    auto short_v = *v;
    auto short_mask = *mask;
    short_k.ne[1] = short_v.ne[1] = short_mask.ne[0] = keys - 256;
    shape.src1 = &short_k;
    shape.src2 = &short_v;
    shape.src3 = &short_mask;
    ineligible();

    save("-stock", stock[1]);
    save(subgroup == 16u ? "-masked-dot" : "-partial-masked-dot", paired[1]);
    save("-reduce", paired[2]);

    ggml_set_op_params_i32(dst, 4, visible_limit);
    limits.maxComputeWorkgroupStorageSize = four_head_bytes - 1;
    BICORE_CHECK(encode(true)[1].pipeline.Get() == paired[1].pipeline.Get());
    limits.maxComputeWorkgroupStorageSize = four_head_bytes;
    on_wait_once = [&] { ggml_set_op_params_i32(dst, 4, visible_limit + 1); };
    BICORE_CHECK(encode(true, true)[1].pipeline.Get() == paired[1].pipeline.Get() && !on_wait_once);

    ggml_set_op_params_i32(dst, 4, visible_limit);
    const auto four = encode_heads(4);
    BICORE_CHECK(four[1].pipeline.Get()->name.ends_with("_masked_dot_q4"));
    same_bindings(paired, four);
    save("-q4", four[1]);
    ggml_set_op_params_i32(dst, 4, 0);
    BICORE_CHECK(encode(true)[1].pipeline.Get() == paired[1].pipeline.Get());
    ggml_set_op_params_i32(dst, 4, 1);
    limits.maxComputeWorkgroupStorageSize = eight_head_bytes - 1;
    BICORE_CHECK(encode_heads(4)[1].pipeline.Get() == four[1].pipeline.Get());
    limits.maxComputeWorkgroupStorageSize = eight_head_bytes;
    const auto eight = encode_heads(8, true);
    const auto grouped_suffix = subgroup == 32u ? "_masked_dot_q8_two_key_rows" : "_masked_dot_q8";
    BICORE_CHECK(eight[1].pipeline.Get()->name.ends_with(grouped_suffix));
    same_bindings(paired, eight);
    save("-q8", eight[1]);
    ggml_set_op_params_i32(dst, 4, 0);
    limits.maxComputeWorkgroupStorageSize = shared_bytes;

#ifdef GGML_WEBGPU_GPU_PROFILE
    if (subgroup == 32) {
        // The model passes a single-stream reshape of the ranked producer.
        auto * keep = ggml_new_tensor_1d(meta.get(), GGML_TYPE_F16, keys);
        auto * top_k = ggml_new_tensor_1d(meta.get(), GGML_TYPE_I32, 1);
        auto * ranked = ggml_top_k_mask(meta.get(), keep, top_k, nullptr, nullptr, nullptr);
        ggml_set_op_params_i32(ranked, 0, 1);
        constexpr size_t ranked_offset = 256;
        const size_t ranked_bytes = ggml_nbytes(ranked);
        wgpu::Buffer ranked_buffer;
        ggml_webgpu_create_buffer(ctx->global_ctx->device, ranked_buffer, ranked_offset + ranked_bytes,
                                  wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc, "Ranked attention mask");
        ggml_backend_webgpu_buffer_context ranked_backing(ranked_buffer, "Ranked mask", ctx->global_ctx);
        ggml_backend_buffer ranked_allocation{};
        ranked_allocation.context = &ranked_backing;
        ranked_allocation.size = ranked_offset + ranked_bytes;
        ranked->buffer = &ranked_allocation;
        ranked->data = static_cast<uint8_t *>(webgpu_ptr_base) + ranked_offset;
        auto * ranked_view = ggml_reshape_4d(meta.get(), ranked, keys, 1, 1, 1);
        BICORE_CHECK(ggml_backend_view_init(ranked_view) == GGML_STATUS_SUCCESS);
        auto & ranked_data = ranked_buffer.Get()->bytes;
        std::fill_n(ranked_data.begin(), ranked_offset, 0xff);
        constexpr uint16_t hidden = 0xfc00;
        std::memcpy(ranked_data.data() + ranked_offset, &hidden, sizeof(hidden));

        ggml_webgpu_create_buffer(ctx->global_ctx->device, ctx->profile_timestamp_dev_buf,
                                  WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES,
                                  wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc, "timestamp device");
        ggml_webgpu_create_buffer(ctx->global_ctx->device, ctx->profile_timestamp_host_buf,
                                  webgpu_profile_distributions::host_bytes,
                                  wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, "timestamp host");
        const auto sample = [&](ggml_tensor * input, bool expected) {
            ctx->profile_timestamp_query_count = 0;
            ctx->profile_distributions = {};
            ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
            commands = {};
            dst->src[3] = input;
            ctx->bind_group_cache.begin_graph(ctx->global_ctx->buffer_generation.load(std::memory_order_relaxed));
            const auto encoded = ggml_webgpu_flash_attn(ctx, q, k, v, input, nullptr, dst);
            ctx->bind_group_cache.end_graph();
            dst->src[3] = mask;
            BICORE_CHECK(encoded.num_kernels == 3 && commands.copies == unsigned(expected) && commands.maps == 0);
            ctx->param_arena.flush(ctx->global_ctx->queue);
            const auto finished = ctx->active_command_encoder.Finish();
            ctx->global_ctx->queue.Submit(1, &finished);
            uint32_t in_flight = 0;
            ggml_backend_webgpu_collect_profile_results(ctx, encoded.pipeline_names, in_flight);
            BICORE_CHECK(commands.copies == 1 + unsigned(expected) && commands.maps == 1);
            if (expected) {
                const auto & host_data = ctx->profile_timestamp_host_buf.Get()->bytes;
                BICORE_CHECK(commands.last_map_size == WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES + ranked_bytes);
                BICORE_CHECK(std::memcmp(host_data.data() + WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES,
                                         ranked_data.data() + ranked_offset, ranked_bytes) == 0);
            } else {
                BICORE_CHECK(commands.last_map_size == 2 * encoded.num_kernels * sizeof(uint64_t));
            }
            ctx->param_arena.reset();
        };
        sample(ranked_view, true);
        auto unproven = *ranked_view;
        unproven.op = GGML_OP_VIEW;
        sample(&unproven, false);
        unproven = *ranked_view;
        unproven.src[0] = keep;
        sample(&unproven, false);
        auto * second_view = ggml_reshape_4d(meta.get(), ranked_view, keys, 1, 1, 1);
        BICORE_CHECK(ggml_backend_view_init(second_view) == GGML_STATUS_SUCCESS);
        sample(second_view, false);
        unproven = *ranked_view;
        unproven.view_offs = 4;
        BICORE_CHECK(!webgpu_profile_distributions::is_ranked_mask(&unproven));
        ++ranked->ne[1];
        sample(ranked_view, false);
        --ranked->ne[1];
        ++ranked->nb[1];
        sample(ranked_view, false);
        --ranked->nb[1];
        ggml_set_op_params_i32(ranked, 0, 0);
        sample(ranked_view, false);
    }
#endif
}

static void gqa_paired_dispatch(const std::filesystem::path & output, uint32_t keys, uint32_t tile,
                                bool reject_pipeline = false) {
    auto ctx = recording_context();
    ctx->global_ctx->vendor = "apple";
    auto & caps = ctx->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = 16;
    caps.supports_subgroup_matrix = false;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 128;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 16 * 1024 * 1024;
    limits.maxStorageBuffersPerShaderStage = 5;
    limits.maxBindingsPerBindGroup = 6;
    limits.maxUniformBuffersPerShaderStage = 1;
    limits.maxUniformBufferBindingSize = WEBGPU_PARAMS_BUF_SIZE_BYTES;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 8, 256);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(ggml_init({32768, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(metadata));
    auto * q_root = ggml_new_tensor_4d(metadata.get(), GGML_TYPE_F32, 256, 24, 128, 1);
    auto * q = ggml_permute(metadata.get(), q_root, 0, 2, 1, 3);
    auto * k_root = ggml_new_tensor_2d(metadata.get(), GGML_TYPE_F16, 512, 2048);
    auto * v_root = ggml_new_tensor_2d(metadata.get(), GGML_TYPE_F16, 512, 2048);
    auto cache_view = [&](ggml_tensor * root, uint64_t offset) {
        auto * view = ggml_view_4d(metadata.get(), root, 256, 2, keys, 1, 512, 1024, 2 * 1024 * 1024, offset);
        return ggml_permute(metadata.get(), view, 0, 2, 1, 3);
    };
    auto * k = cache_view(k_root, 4 * 1024);
    auto * v = cache_view(v_root, 8 * 1024);
    auto * k_later = cache_view(k_root, 5 * 1024 + 8);
    auto * mask = ggml_new_tensor_4d(metadata.get(), GGML_TYPE_F16, keys, 128, 1, 1);
    auto * dst = ggml_flash_attn_ext(metadata.get(), q, k, v, mask, 1.0f / 16.0f, 0.0f, 0.0f);
    const std::array roots{q_root, k_root, v_root, mask, dst};
    constexpr size_t mib = 1024 * 1024;
    constexpr std::array<size_t, 5> offsets{16, 4 * mib + 16, 6 * mib + 32, 8 * mib + 264, 9 * mib + 48};
    auto * raw = new WGPUBufferImpl;
    raw->logical_size = limits.maxBufferSize;
    raw->usage = WGPUBufferUsage_Storage;
    ggml_backend_webgpu_buffer_context backing(wgpu::Buffer::Acquire(raw), "GQA cache arena", ctx->global_ctx);
    ggml_backend_buffer arena{};
    arena.context = &backing;
    arena.iface.get_base = ggml_backend_webgpu_buffer_get_base;
    arena.size = limits.maxBufferSize;
    for (size_t i = 0; i < roots.size(); ++i) {
        BICORE_CHECK(offsets[i] + ggml_nbytes(roots[i]) <= arena.size);
        roots[i]->buffer = &arena;
        roots[i]->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offsets[i]);
    }
    for (auto * view : {q, k, v, k_later}) {
        BICORE_CHECK(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
    }

    auto encode = [&](ggml_tensor * cache_key, bool paired, bool move_on_wait = false) {
        dst->src[1] = cache_key;
        const auto op =
            ggml_webgpu_flash_attn_prepare(ctx, q, move_on_wait ? k_later : cache_key, v, mask, nullptr, dst);
        if (move_on_wait) {
            const auto initial = ggml_webgpu_flash_attn_prepare(ctx, q, cache_key, v, mask, nullptr, dst);
            BICORE_CHECK(initial.entries[1].offset != op.entries[1].offset && initial.params[1] != op.params[1]);
            on_wait_once = [&] { dst->src[1] = k_later; };
        }
        BICORE_CHECK(op.params.size() == 30 && op.entries.size() == 5 && !op.kv_overlap);
        BICORE_CHECK((std::array{op.params[6], op.params[7], op.params[8], op.params[9], op.params[10], op.params[11],
                                 op.params[13], op.params[14], op.params[15], op.params[23]} ==
                      std::array<uint32_t, 10>{24, 1, 128, keys, 6144, 256, 512, 256, 512 * 2048, 12}));
        commands = {};
        const auto generation = ctx->global_ctx->buffer_generation.load(std::memory_order_relaxed);
        ctx->bind_group_cache.begin_graph(generation);
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->batch_compute_passes = true;
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        bool cold_attempt = false;
        const auto encoded = ggml_webgpu_flash_attn(ctx, q, cache_key, v, mask, nullptr, dst, &cold_attempt);
        if (move_on_wait) {
            BICORE_CHECK(cold_attempt && !on_wait_once && dst->src[1] == k_later);
        }
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
#endif
        ctx->bind_group_cache.end_graph();
        BICORE_CHECK(encoded.num_kernels == 1 && commands.dispatches.size() == 1);
        const auto & dispatch = commands.dispatches[0];
        if (limits.maxComputeWorkgroupsPerDimension < 768) {
            BICORE_CHECK(!paired && dispatch.x == 256 && dispatch.y == 3 && dispatch.z == 1);
        } else {
            BICORE_CHECK(dispatch.x == (paired ? 384 : 768) && dispatch.y == 1 && dispatch.z == 1);
        }
        const auto & slot = ctx->bind_group_cache.slots.front();
        const auto & label = slot.pipeline.Get()->name;
        BICORE_CHECK((label.find("_gqa_pair_sg16_") != std::string::npos) == paired);
        if (paired) {
            BICORE_CHECK(label.ends_with("_kv" + std::to_string(tile)));
        } else if (keys <= 512) {
            BICORE_CHECK(label.ends_with("_kv23") == (caps.min_subgroup_size == 32));
        } else if (keys >= 768) {
            BICORE_CHECK(
                label.ends_with(limits.maxComputeWorkgroupStorageSize == 32768 ? "_maskskip_kv54" : "_maskskip"));
        }
        BICORE_CHECK(slot.bindings.size() == 6);
        for (size_t i = 0; i < op.entries.size(); ++i) {
            const auto & entry = op.entries[i];
            const auto & bound = slot.bindings[i];
            BICORE_CHECK(bound.binding_index == i && bound.buffer.Get() == entry.buffer.Get() &&
                         bound.offset == entry.offset && bound.size == entry.size);
        }
        ctx->param_arena.flush(ctx->global_ctx->queue);
        const auto & uniform = slot.bindings.back();
        BICORE_CHECK(uniform.binding_index == 5 && uniform.buffer.Get() == ctx->param_arena.buffer.Get());
        BICORE_CHECK(uniform.offset == 0 && uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
        BICORE_CHECK(commands.writes.size() == 1);
        const auto & upload = commands.writes.front();
        BICORE_CHECK(upload.offset == uniform.offset && upload.bytes.size() >= uniform.size);
        BICORE_CHECK(std::memcmp(op.params.data(), upload.bytes.data(), op.params.size() * sizeof(uint32_t)) == 0);
        const auto finished = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &finished);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(commands.executed == 1);
        ctx->param_arena.reset();
        return std::pair{slot.pipeline, slot.group};
    };
    if (tile == 0) {
        encode(k, false);
        limits.maxComputeWorkgroupsPerDimension = 300;
        encode(k, false);
        return;
    }
    if (reject_pipeline) {
        const auto before = pushes;
        inject = WGPUErrorType_Validation;
        const auto first = encode(k, false, true);
        const auto second = encode(k_later, false);
        BICORE_CHECK(pushes == before + 3 && inject == WGPUErrorType_NoError);
        BICORE_CHECK(first.first.Get() == second.first.Get());
        return;
    }
    const auto first = encode(k, true, true);
    const auto repeat = encode(k_later, true);
    BICORE_CHECK(first.first.Get() == repeat.first.Get() && first.second.Get() == repeat.second.Get());
    const auto moved = encode(k, true);
    BICORE_CHECK(first.first.Get() == moved.first.Get() && first.second.Get() != moved.second.Get());
    const auto rebuilt = encode(k_later, true);
    BICORE_CHECK(first.first.Get() == rebuilt.first.Get() && moved.second.Get() != rebuilt.second.Get());

    const auto op = ggml_webgpu_flash_attn_prepare(ctx, q, k, v, mask, nullptr, dst);
    BICORE_CHECK(ggml_webgpu_flash_gqa_paired_kv_tile(ctx, op) == tile);
    ggml_backend_buffer alias_arena = arena;
    const auto old_v_root = v_root->data;
    const auto old_v = v->data;
    v_root->buffer = v->buffer = &alias_arena;
    v_root->data = k_root->data;
    v->data = static_cast<char *>(v_root->data) + v->view_offs;
    const auto native_alias = ggml_webgpu_flash_attn_prepare(ctx, q, k, v, mask, nullptr, dst);
    BICORE_CHECK(!native_alias.kv_overlap);
    BICORE_CHECK(!ggml_webgpu_flash_gqa_paired_kv_tile(ctx, native_alias));
    v_root->buffer = v->buffer = &arena;
    v_root->data = old_v_root;
    v->data = old_v;
    limits.maxComputeWorkgroupSizeX = 127;
    BICORE_CHECK(!ggml_webgpu_flash_gqa_paired_kv_tile(ctx, op));
    limits.maxComputeWorkgroupSizeX = 128;
    limits.maxComputeWorkgroupsPerDimension = 767;
    BICORE_CHECK(!ggml_webgpu_flash_gqa_paired_kv_tile(ctx, op));
    limits.maxComputeWorkgroupsPerDimension = 768;
    BICORE_CHECK(ggml_webgpu_flash_gqa_paired_kv_tile(ctx, op) == tile);
    if (keys <= 512) {
        for (const auto [bytes, expected] :
             std::array{std::pair{32511u, 0u}, std::pair{32512u, 23u}, std::pair{33567u, 23u}, std::pair{33568u, 0u}}) {
            limits.maxComputeWorkgroupStorageSize = bytes;
            BICORE_CHECK(ggml_webgpu_flash_gqa_paired_kv_tile(ctx, op) == expected);
        }
        limits.maxComputeWorkgroupStorageSize = 32768;
    }
    if (keys == 1280) {
        limits.maxComputeWorkgroupStorageSize = 32767;
        BICORE_CHECK(!ggml_webgpu_flash_gqa_paired_kv_tile(ctx, op));
        encode(k, false);
        limits.maxComputeWorkgroupStorageSize = 32768;
        limits.maxComputeWorkgroupsPerDimension = 768;
        BICORE_CHECK(ggml_webgpu_flash_gqa_paired_kv_tile(ctx, op) == 46);
        encode(k, true);
    }
    caps.max_subgroup_size = 32;
    encode(k, false);
    if (keys <= 512) {
        caps.min_subgroup_size = 32;
        encode(k, false);
        caps.min_subgroup_size = 16;
    }
    caps.max_subgroup_size = 16;
    BICORE_CHECK(encode(k, true).first.Get() == first.first.Get());
    std::ofstream shader(output / ("flash-attn-gqa-kv" + std::to_string(tile) + ".wgsl"));
    shader << first.first.Get()->code;
    BICORE_CHECK(bool(shader));
}

static void gqa_cache_keys(uint32_t rejected_tile, uint32_t healthy_tile, bool reject_first) {
    auto ctx = recording_context();
    bool made;
    auto reject = [&] {
        const auto before = pushes;
        inject = WGPUErrorType_Validation;
        BICORE_CHECK(!ctx->shader_lib->get_flash_attn_gqa_pipeline(rejected_tile, made).pipeline && made);
        BICORE_CHECK(pushes == before + 3 && inject == WGPUErrorType_NoError);
        BICORE_CHECK(!ctx->shader_lib->get_flash_attn_gqa_pipeline(rejected_tile, made).pipeline && !made);
        BICORE_CHECK(pushes == before + 3);
    };
    if (reject_first) {
        reject();
    }
    const auto healthy = ctx->shader_lib->get_flash_attn_gqa_pipeline(healthy_tile, made);
    BICORE_CHECK(healthy.pipeline && made);
    if (!reject_first) {
        reject();
    }
    BICORE_CHECK(ctx->shader_lib->get_flash_attn_gqa_pipeline(healthy_tile, made).pipeline.Get() ==
                 healthy.pipeline.Get());
    BICORE_CHECK(!made);
}

enum class SparseMaskColdTest { success, rejected, hint_changed };

static void sparse_mask_dispatch(const std::filesystem::path & output, uint32_t subgroup,
                                 SparseMaskColdTest cold_test) {
    constexpr int64_t width = 256, queries = 32, keys = 16384, heads = 16, kv_heads = 2;
    constexpr int32_t visible = 2051;
    auto ctx = recording_context();
    auto & caps = ctx->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = true;
    caps.supports_subgroup_matrix = false;
    caps.min_subgroup_size = caps.max_subgroup_size = subgroup;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 128;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.maxComputeWorkgroupsPerDimension = 128;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 32 * 1024 * 1024;

    std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(ggml_init({32768, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(metadata));
    auto * q = ggml_new_tensor_3d(metadata.get(), GGML_TYPE_F32, width, queries, heads);
    auto * k = ggml_new_tensor_3d(metadata.get(), GGML_TYPE_F16, width, keys, kv_heads);
    auto * v = ggml_new_tensor_3d(metadata.get(), GGML_TYPE_F16, width, keys, kv_heads);
    auto * mask = ggml_new_tensor_2d(metadata.get(), GGML_TYPE_F16, keys, queries);
    auto * dst = ggml_flash_attn_ext(metadata.get(), q, k, v, mask, 1.0f / 16.0f, 0.0f, 0.0f);
    constexpr std::array<size_t, 5> offsets{32, 16, 24, 4, 16};
    const std::array tensors{q, k, v, mask, dst};
    std::array<ggml_backend_buffer, tensors.size()> buffers{};
    std::vector<ggml_backend_webgpu_buffer_context> backing;
    backing.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * physical = new WGPUBufferImpl;
        physical->logical_size = ggml_nbytes(tensors[i]) + 1024;
        physical->usage = WGPUBufferUsage_Storage;
        backing.emplace_back(wgpu::Buffer::Acquire(physical), "sparse mask test binding", ctx->global_ctx);
        buffers[i].context = &backing.back();
        buffers[i].size = physical->logical_size;
        tensors[i]->buffer = &buffers[i];
        tensors[i]->data = static_cast<uint8_t *>(webgpu_ptr_base) + offsets[i];
    }
    ggml_tensor moved_k = *k;
    moved_k.data = static_cast<uint8_t *>(k->data) + 256 + 8;

    auto encode = [&](bool sparse, bool move_on_wait) {
        if (move_on_wait) {
            on_wait_once = [&] {
                dst->src[1] = &moved_k;
                if (cold_test == SparseMaskColdTest::hint_changed) {
                    ggml_flash_attn_ext_set_n_kv_max(dst, visible + 1);
                }
            };
        }
        commands = {};
        ctx->bind_group_cache.begin_graph(ctx->global_ctx->buffer_generation.load(std::memory_order_relaxed));
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->batch_compute_passes = true;
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        bool cold = false;
        const auto encoded = ggml_webgpu_flash_attn(ctx, q, dst->src[1], v, mask, nullptr, dst, &cold);
        BICORE_CHECK(cold == move_on_wait && !on_wait_once);
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
#endif
        ctx->bind_group_cache.end_graph();
        BICORE_CHECK(encoded.num_kernels == 1 && commands.dispatches.size() == 1);
        const auto & dispatch = commands.dispatches[0];
        const bool wrap_grid = limits.maxComputeWorkgroupsPerDimension < 128;
        BICORE_CHECK(dispatch.x == (wrap_grid ? 64 : 128) && dispatch.y == (wrap_grid ? 2 : 1) && dispatch.z == 1);
        const auto & slot = ctx->bind_group_cache.slots.front();
        const auto pipeline = slot.pipeline;
        BICORE_CHECK(
            pipeline.Get()->name.ends_with(sparse ? "_sparse_mask_sg" + std::to_string(subgroup) : "_maskskip_kv54"));
        const auto expected = ggml_webgpu_flash_attn_prepare(ctx, q, dst->src[1], v, mask, nullptr, dst);
        BICORE_CHECK(slot.bindings.size() == 6 && expected.entries.size() == 5 && expected.params.size() == 30);
        for (size_t i = 0; i < expected.entries.size(); ++i) {
            const auto & actual = slot.bindings[i];
            const auto & entry = expected.entries[i];
            BICORE_CHECK(actual.buffer.Get() == entry.buffer.Get() && actual.offset == entry.offset &&
                         actual.size == entry.size);
        }
        ctx->param_arena.flush(ctx->global_ctx->queue);
        BICORE_CHECK(commands.writes.size() == 1);
        const auto & written = commands.writes.front().bytes;
        BICORE_CHECK(written.size() >= expected.params.size() * sizeof(uint32_t));
        BICORE_CHECK(std::memcmp(written.data(), expected.params.data(), expected.params.size() * sizeof(uint32_t)) ==
                     0);
        const auto command = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &command);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(commands.executed == 1);
        ctx->param_arena.reset();
        return pipeline;
    };

    const auto before = pushes;
    const auto stock = encode(false, false);
    ggml_flash_attn_ext_set_n_kv_max(dst, visible + 1);
    BICORE_CHECK(encode(false, false).Get() == stock.Get() && pushes == before);
    ggml_flash_attn_ext_set_n_kv_max(dst, visible);
    limits.maxComputeWorkgroupSizeX = 127;
    BICORE_CHECK(encode(false, false).Get() == stock.Get() && pushes == before);
    limits.maxComputeWorkgroupSizeX = 128;
    limits.maxComputeWorkgroupsPerDimension = 127;
    BICORE_CHECK(encode(false, false).Get() == stock.Get() && pushes == before);
    limits.maxComputeWorkgroupsPerDimension = 128;
    if (cold_test == SparseMaskColdTest::rejected) {
        inject = WGPUErrorType_Validation;
    }
    const auto first = encode(cold_test == SparseMaskColdTest::success, true);
    BICORE_CHECK(dst->src[1] == &moved_k && inject == WGPUErrorType_NoError && pushes == before + 3);
    if (cold_test == SparseMaskColdTest::hint_changed) {
        BICORE_CHECK(first.Get() == stock.Get());
        ggml_flash_attn_ext_set_n_kv_max(dst, visible);
    }
    const auto selected = encode(cold_test != SparseMaskColdTest::rejected, false);
    BICORE_CHECK(pushes == before + 3);
    if (cold_test != SparseMaskColdTest::hint_changed) {
        BICORE_CHECK(selected.Get() == first.Get());
    }
    if (cold_test == SparseMaskColdTest::success) {
        BICORE_CHECK(selected.Get()->code.find("var<workgroup> kv_shmem: array<u32, kv_shmem_size / 2u>;") !=
                     std::string::npos);
        std::ofstream shader(output / ("flash-attn-sparse-sg" + std::to_string(subgroup) + ".wgsl"));
        shader << selected.Get()->code;
        BICORE_CHECK(bool(shader));
    }
}

static void vector_qk_pair_factory(const std::filesystem::path & output) {
    struct Geometry {
        int64_t keys = 1280;
        int64_t queries = 1;
        int64_t heads = 24;
        uint32_t subgroup_min = 16;
        uint32_t subgroup_max = 16;
        bool indexed = true;
        bool sinks = true;
        bool overlap = false;
        float max_bias = 0.0f;
        float softcap = 0.0f;
    };
    const auto select_vec = [](const webgpu_context & context, const Geometry & shape) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({32768, nullptr, true}), ggml_free);
        BICORE_CHECK(bool(meta));
        auto * q = ggml_new_tensor_4d(meta.get(), GGML_TYPE_F32, 128, shape.queries, shape.heads, 1);
        auto * k = ggml_new_tensor_4d(meta.get(), GGML_TYPE_F16, 128, shape.keys, 8, 1);
        auto * v = ggml_new_tensor_4d(meta.get(), GGML_TYPE_F16, 128, shape.keys, 8, 1);
        auto * raw = ggml_new_tensor_4d(meta.get(), GGML_TYPE_F16, shape.keys, shape.queries, 1, 1);
        auto * dense = ggml_new_tensor_4d(meta.get(), GGML_TYPE_F16, shape.keys, shape.queries, shape.heads, 1);
        auto * dst = ggml_flash_attn_ext(meta.get(), q, k, v, raw, 1.0f, shape.max_bias, shape.softcap);
        if (shape.indexed) {
            dst->src[6] = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, 1025, shape.heads, shape.queries);
            dst->src[7] = ggml_new_tensor_2d(meta.get(), GGML_TYPE_I32, shape.keys, shape.queries);
            ggml_set_op_params_i32(dst, 5, GGML_WEBGPU_FLASH_INDEXED_HALF_BIAS);
        }
        auto * sinks = shape.sinks ? ggml_new_tensor_1d(meta.get(), GGML_TYPE_F32, shape.heads) : nullptr;
        ggml_flash_attn_ext_set_sinks(dst, sinks);
        ggml_webgpu_shader_lib_context config{};
        config.src0 = q;
        config.src1 = k;
        config.src2 = v;
        config.src3 = dense;
        config.src4 = sinks;
        config.dst = dst;
        config.supports_subgroups = true;
        config.min_subgroup_size = shape.subgroup_min;
        config.max_subgroup_size = shape.subgroup_max;
        config.wg_mem_limit_bytes = 32768;
        return context->shader_lib->get_flash_attn_vec_pipeline(config, shape.overlap);
    };
    const Geometry matched{};
    const Geometry generic{.indexed = false};
    for (bool candidate_first : {false, true}) {
        const auto ctx = recording_context();
        const auto first = select_vec(ctx, candidate_first ? matched : generic);
        const auto second = select_vec(ctx, candidate_first ? generic : matched);
        const auto & selected = candidate_first ? first : second;
        const auto & stock = candidate_first ? second : first;
        BICORE_CHECK(selected.name.ends_with("_pair_qk"));
        BICORE_CHECK(selected.pipeline.Get() != stock.pipeline.Get());
        BICORE_CHECK(select_vec(ctx, matched).pipeline.Get() == selected.pipeline.Get());
        for (int64_t keys : {3072, 4096}) {
            BICORE_CHECK(select_vec(ctx, {.keys = keys}).pipeline.Get() == selected.pipeline.Get());
        }
        for (int64_t keys : {1536, 2816, 3328, 3840, 4352}) {
            BICORE_CHECK(select_vec(ctx, {.keys = keys}).pipeline.Get() == stock.pipeline.Get());
        }
        const auto bitset = select_vec(ctx, {.keys = 16384});
        BICORE_CHECK(bitset.name.ends_with("_block_bitset") && bitset.pipeline.Get() != stock.pipeline.Get() &&
                     bitset.pipeline.Get() != selected.pipeline.Get());
        BICORE_CHECK(select_vec(ctx, {.keys = 3072}).pipeline.Get() == selected.pipeline.Get() &&
                     select_vec(ctx, {.keys = 1536}).pipeline.Get() == stock.pipeline.Get());
        const auto & emitted = selected.pipeline.Get()->code;
        BICORE_CHECK(emitted.find("num_subgroups == 1u && reported_subgroup_size == 16") != std::string::npos);
        BICORE_CHECK(emitted.find("pair_qk_full_width = full_subgroup && subgroup_size == 16u") != std::string::npos);
        BICORE_CHECK(emitted.find("let kv_second = kv_first + stripe;") != std::string::npos);
        BICORE_CHECK(emitted.find("subgroupShuffle(sum, first_lane + num_of_threads * ty)") != std::string::npos);
        for (const auto & shape :
             std::array{Geometry{.keys = 1024}, Geometry{.keys = 1792}, Geometry{.queries = 2}, Geometry{.heads = 32},
                        Geometry{.sinks = false}, Geometry{.overlap = true}, Geometry{.max_bias = 8.0f},
                        Geometry{.softcap = 30.0f}, Geometry{.subgroup_max = 32},
                        Geometry{.subgroup_min = 32, .subgroup_max = 32}}) {
            // A real device keeps one subgroup range for the lifetime of its cache.
            const auto rejected = select_vec(recording_context(), shape);
            BICORE_CHECK(!rejected.name.ends_with("_pair_qk"));
        }
        if (!candidate_first && !output.empty()) {
            std::ofstream stock_out(output / "vec-qk-pair-stock.wgsl");
            std::ofstream selected_out(output / "vec-qk-pair-selected.wgsl");
            stock_out << stock.pipeline.Get()->code;
            selected_out << emitted;
            BICORE_CHECK(bool(stock_out) && bool(selected_out));
        }
    }
}

static void vector_qk_pair_dispatch(const std::filesystem::path & output, uint32_t keys, bool paired) {
    auto ctx = recording_context();
    auto & caps = ctx->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = 16;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 32 * 1024 * 1024;
    limits.maxStorageBuffersPerShaderStage = 8;
    limits.maxBindingsPerBindGroup = 9;
    limits.maxUniformBuffersPerShaderStage = 1;
    limits.maxUniformBufferBindingSize = WEBGPU_PARAMS_BUF_SIZE_BYTES;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 8, 256);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({32768, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(meta));
    constexpr uint32_t heads = 24, kv_heads = 8, dim = 128, splits = 16, buckets = 1025;
    constexpr float scale = 0.08838835f;
    auto * q = ggml_new_tensor_4d(meta.get(), GGML_TYPE_F32, dim, 1, heads, 1);
    auto * k_root = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F16, dim, kv_heads, keys);
    auto * v_root = ggml_dup_tensor(meta.get(), k_root);
    auto * k = ggml_permute(meta.get(), k_root, 0, 2, 1, 3);
    auto * v = ggml_permute(meta.get(), v_root, 0, 2, 1, 3);
    auto * raw_mask = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F16, keys, 1);
    auto * sinks = ggml_new_tensor_1d(meta.get(), GGML_TYPE_F32, heads);
    auto * table = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, buckets, heads, 1);
    auto * ids = ggml_new_tensor_2d(meta.get(), GGML_TYPE_I32, keys, 1);
    auto * dst = ggml_flash_attn_ext(meta.get(), q, k, v, raw_mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_bias(dst, table, ids);
    ggml_flash_attn_ext_set_sinks(dst, sinks);
    ggml_set_op_params_i32(dst, 5, GGML_WEBGPU_FLASH_INDEXED_HALF_BIAS);
    BICORE_CHECK(ggml_prec_set_acc(dst, GGML_PREC_F32));

    auto * raw = new WGPUBufferImpl;
    raw->logical_size = limits.maxBufferSize;
    raw->usage = WGPUBufferUsage_Storage;
    ggml_backend_webgpu_buffer_context backing(wgpu::Buffer::Acquire(raw), "Vector attention arena", ctx->global_ctx);
    ggml_backend_buffer arena{};
    arena.context = &backing;
    arena.iface.get_base = ggml_backend_webgpu_buffer_get_base;
    arena.size = limits.maxBufferSize;
    const std::array roots{q, k_root, v_root, raw_mask, sinks, table, ids, dst};
    constexpr size_t mib = 1024 * 1024;
    constexpr std::array<size_t, roots.size()> offsets{0,        mib,      10 * mib, 19 * mib,
                                                       20 * mib, 21 * mib, 22 * mib, 23 * mib};
    for (size_t i = 0; i < roots.size(); ++i) {
        const auto end = offsets[i] + ggml_nbytes(roots[i]);
        BICORE_CHECK(end <= arena.size && (i + 1 == roots.size() || end <= offsets[i + 1]));
        roots[i]->buffer = &arena;
        roots[i]->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offsets[i]);
    }
    for (auto * view : {k, v}) {
        BICORE_CHECK(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
    }
    BICORE_CHECK(ggml_webgpu_flash_supports_indexed_half_bias(ctx->global_ctx, dst));

    const uint32_t block_count = keys / 32;
    constexpr uint32_t stats_base = heads * dim * splits;
    constexpr size_t dst_bytes = heads * dim * sizeof(float);
    constexpr size_t tmp_bytes = (stats_base + heads * splits * 2) * sizeof(float);
    const size_t block_bytes = heads * block_count * sizeof(uint32_t);
    const size_t mask_bytes = heads * keys * sizeof(uint16_t);
    constexpr size_t tmp_offset = offsets[7] + dst_bytes;
    constexpr size_t block_offset = tmp_offset + tmp_bytes;
    const size_t mask_offset = block_offset + block_bytes;
    const auto layout = ggml_webgpu_flash_indexed_vec_layout(ctx->global_ctx, dst, 1);
    BICORE_CHECK(layout && layout->mask_offset == mask_offset - offsets[7] &&
                 layout->bytes == layout->mask_offset + mask_bytes && offsets[7] + layout->bytes <= arena.size);

    using Region = std::pair<size_t, size_t>;
    const Region tmp{tmp_offset, tmp_bytes}, blocks{block_offset, block_bytes}, mask{mask_offset, mask_bytes};
    const Region dst_region{offsets[7], dst_bytes};
    const auto region = [&](size_t i) -> Region { return {offsets[i], ggml_nbytes(roots[i])}; };
    const std::array expected_regions{
        std::vector<Region>{region(5), region(6), region(3), mask, blocks},
        std::vector<Region>{region(0), region(1), region(2), mask, region(4), blocks, tmp, dst_region},
        std::vector<Region>{tmp, dst_region},
    };
    const auto word = ggml_webgpu_u32_from_f32;
    const std::array expected_params{
        std::vector<uint32_t>{keys, 1, heads, heads, 0, buckets, keys * heads / 2, 0, 0, 0, 0},
        std::vector<uint32_t>{0,
                              0,
                              0,
                              0,
                              0,
                              0,
                              heads,
                              1,
                              1,
                              keys,
                              dim,
                              dim,
                              dim * heads,
                              dim * kv_heads,
                              dim,
                              dim * kv_heads * keys,
                              dim * kv_heads,
                              dim,
                              dim * kv_heads * keys,
                              keys * heads,
                              keys,
                              heads,
                              1,
                              heads / kv_heads,
                              word(scale),
                              0,
                              0,
                              word(16.0f),
                              word(1.0f),
                              word(1.0f),
                              0,
                              block_count,
                              1,
                              0,
                              stats_base,
                              splits},
        std::vector<uint32_t>{heads, 1, heads, 0, splits, 0, stats_base},
    };
    const std::array<uint32_t, 3> expected_x{keys * heads / 256, heads * splits, heads};
    const auto main_label =
        std::string("flash_attn_vec_kf16_vf16_qf32_dstf32_mask_sinks_k_direct_v_direct_hsqk128_h_mask_blk_dsplit4");
    const std::array<std::string, 3> expected_labels{
        "indexed_vec_mask_block",
        main_label + (paired ? "_pair_qk" : ""),
        "flash_attn_vec_reduce_dstf32_hsv128_wg256",
    };

    const auto generation = ctx->global_ctx->buffer_generation.load(std::memory_order_relaxed);
    ctx->bind_group_cache.begin_graph(generation);
    ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
    commands = {};
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->batch_compute_passes = true;
    ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
    const auto encoded = ggml_webgpu_flash_attn(ctx, q, k, v, raw_mask, sinks, dst);
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass.End();
    ctx->active_compute_pass = nullptr;
#endif
    ctx->bind_group_cache.end_graph();
    ctx->param_arena.flush(ctx->global_ctx->queue);
    const auto finished = ctx->active_command_encoder.Finish();
    ctx->global_ctx->queue.Submit(1, &finished);
    drain_queue(ctx->global_ctx->queue.Get());
    const auto & slots = ctx->bind_group_cache.slots;
    BICORE_CHECK(encoded.num_kernels == 3 && commands.dispatches.size() == 3 && commands.executed == 3 &&
                 slots.size() == 3);
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto & slot = slots[i];
        const auto & pipeline = *slot.pipeline.Get();
        const auto & dispatch = commands.dispatches[i];
        BICORE_CHECK(pipeline.id == dispatch.pipeline && pipeline.name == expected_labels[i]);
        BICORE_CHECK(dispatch.x == expected_x[i] && dispatch.y == 1 && dispatch.z == 1);
        BICORE_CHECK(slot.bindings.size() == expected_regions[i].size() + 1u);
        for (size_t j = 0; j < expected_regions[i].size(); ++j) {
            const auto & binding = slot.bindings[j];
            const auto [offset, size] = expected_regions[i][j];
            BICORE_CHECK(binding.binding_index == j && binding.offset == offset && binding.size == size);
            BICORE_CHECK(binding.buffer.Get() == raw);
        }
        const auto & uniform = slot.bindings.back();
        BICORE_CHECK(uniform.binding_index == expected_regions[i].size() &&
                     uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
        const auto & data = uniform.buffer.Get()->bytes;
        BICORE_CHECK(uniform.offset + uniform.size <= data.size());
        const auto param_bytes = expected_params[i].size() * sizeof(uint32_t);
        BICORE_CHECK(std::memcmp(data.data() + uniform.offset, expected_params[i].data(), param_bytes) == 0);
        if (!output.empty()) {
            const auto prefix = keys == 1280 ? "vec-qk-pair" : "vec-qk-pair-" + std::to_string(keys);
            const auto stem = prefix + "-dispatch-" + std::to_string(i);
            std::ofstream shader_file(output / (stem + ".wgsl"));
            std::ofstream params_file(output / (stem + ".params"), std::ios::binary);
            shader_file << pipeline.code;
            params_file.write(reinterpret_cast<const char *>(data.data() + uniform.offset), param_bytes);
            BICORE_CHECK(bool(shader_file) && bool(params_file));
        }
    }
}

static void all(const std::filesystem::path & output) {
    vector_head_pair_dispatch(output, 16);
    vector_head_pair_dispatch(output, 32);
    vector_head_pair_dispatch(output, 16, HeadPairRejection::masked_dot);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::masked_dot);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::both);
    vector_head_pair_dispatch(output, 16, HeadPairRejection::grouped_four);
    vector_head_pair_dispatch(output, 16, HeadPairRejection::grouped_eight);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::grouped_eight);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::two_key_rows);
    vector_head_pair_dispatch(output, 16, HeadPairRejection::none, 512);
    vector_head_pair_dispatch(output, 16, HeadPairRejection::none, 768);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::none, 1024);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::none, 1280);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::none, 2048);
    for (const uint32_t subgroup : {16u, 32u}) {
        vector_head_pair_dispatch(output, subgroup, HeadPairRejection::none, 2304);
        vector_head_pair_dispatch(output, subgroup, HeadPairRejection::none, 8192);
        vector_head_pair_dispatch(output, subgroup, HeadPairRejection::none, 8448);
    }
    vector_head_pair_dispatch(output, 32, HeadPairRejection::none, 7936);
    vector_head_pair_dispatch(output, 16, HeadPairRejection::none, 8704);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::none, 12288);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::none, 16128);
    vector_head_pair_dispatch(output, 16, HeadPairRejection::grouped_four, 8192);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::grouped_eight, 8448);
    vector_head_pair_dispatch(output, 16, HeadPairRejection::grouped_four, 8704);
#ifdef GGML_WEBGPU_GPU_PROFILE
    vector_head_pair_dispatch(output, 32, HeadPairRejection::none, 12288, true);
    vector_head_pair_dispatch(output, 32, HeadPairRejection::none, 16384, true);
#endif
    vector_qk_pair_factory(output);
    vector_qk_pair_dispatch(output, 1280, true);
    vector_qk_pair_dispatch(output, 1536, false);
    vector_qk_pair_dispatch(output, 3072, true);
    vector_qk_pair_dispatch(output, 4096, true);
    gqa_paired_dispatch(output, 256, 23);
    gqa_paired_dispatch(output, 512, 23);
    gqa_paired_dispatch(output, 512, 23, true);
    gqa_paired_dispatch(output, 640, 0);
    gqa_paired_dispatch(output, 768, 46);
    gqa_paired_dispatch(output, 1024, 46);
    gqa_paired_dispatch(output, 1280, 46);
    gqa_paired_dispatch(output, 1280, 46, true);
    gqa_cache_keys(23, 46, true);
    gqa_cache_keys(46, 23, false);
    sparse_mask_dispatch(output, 16, SparseMaskColdTest::success);
    sparse_mask_dispatch(output, 32, SparseMaskColdTest::success);
    sparse_mask_dispatch(output, 16, SparseMaskColdTest::rejected);
    sparse_mask_dispatch(output, 16, SparseMaskColdTest::hint_changed);
    vector_mask_dispatch(output);
    compact_flash_query_reuse();
    apple_d256_tiles(output);
    packed_f16_tile_storage(output);
    auto context = recording_context();
    const auto short_kv = select(context, {.keys = 767});
    const auto long_kv = select(context, {.keys = 768});
    BICORE_CHECK(!skips_masked_tiles(short_kv) && skips_masked_tiles(long_kv));
    BICORE_CHECK(select(context, {.queries = 31}).pipeline.Get() == short_kv.pipeline.Get());
    BICORE_CHECK(select(context, {.queries = 32}).pipeline.Get() == long_kv.pipeline.Get());
    BICORE_CHECK(select(context, {.mask_layout = MaskLayout::per_head}).pipeline.Get() == long_kv.pipeline.Get());
    const auto alibi = select(context, {.max_bias = 8.0f});
    BICORE_CHECK(!skips_masked_tiles(alibi) && kv_tile(alibi) == kv_tile(long_kv));
    // max_bias is a uniform. At this geometry only the masked-tile specialization changes the compiled program.
    BICORE_CHECK(long_kv.pipeline.Get()->code != alibi.pipeline.Get()->code);
    BICORE_CHECK(!skips_masked_tiles(select(context, {.kv_type = GGML_TYPE_Q8_0})));
    BICORE_CHECK(!skips_masked_tiles(select(context, {.overlap = true})));
    BICORE_CHECK(!skips_masked_tiles(select(context, {.subgroup_matrix = true})));
    BICORE_CHECK(!skips_masked_tiles(select(context, {.mask_layout = MaskLayout::padded_row})));

    for (const auto [width, base, wider] :
         std::array<std::array<uint32_t, 3>, 3>{{{128, 64, 64}, {256, 24, 54}, {512, 16, 23}}}) {
        const auto masked = select(context, {.width = width});
        const auto unmasked = select(context, {.width = width, .mask_layout = MaskLayout::absent});
        const auto narrow = select(context, {.width = width, .keys = 767, .mask_layout = MaskLayout::absent});
        const auto lower_limit = select(context, {.width = width, .shared_limit = 24576});
        BICORE_CHECK(kv_tile(masked) == wider && kv_tile(unmasked) == wider);
        BICORE_CHECK(kv_tile(narrow) == base && kv_tile(lower_limit) <= base);
        BICORE_CHECK(!skips_masked_tiles(unmasked));
        // The upstream D128 tile already reaches the maximum. Only distinct widths need separate pipelines.
        BICORE_CHECK((unmasked.pipeline.Get() == narrow.pipeline.Get()) == (base == wider));
        BICORE_CHECK(
            select(context, {.width = width, .queries = 31, .mask_layout = MaskLayout::absent}).pipeline.Get() ==
            narrow.pipeline.Get());
        BICORE_CHECK(
            select(context, {.width = width, .queries = 53, .mask_layout = MaskLayout::absent}).pipeline.Get() ==
            unmasked.pipeline.Get());
    }

    // At width 256, KV57 needs 34,016 bytes with padded K rows and separate allocation rounding.
    BICORE_CHECK(kv_tile(select(context, {.width = 256, .shared_limit = 33984})) == 56);
    BICORE_CHECK(kv_tile(select(context, {.width = 256, .shared_limit = 34015})) == 56);
    BICORE_CHECK(kv_tile(select(context, {.width = 256, .shared_limit = 34016})) == 57);
    BICORE_CHECK(kv_tile(select(context, {.width = 256, .shared_limit = 33984, .mask_layout = MaskLayout::absent})) ==
                 57);
}
} // namespace attention_cases
