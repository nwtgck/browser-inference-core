#pragma once

namespace vector_verification_attention_cases {

enum class GroupedExpectation { selected, rejected, ineligible };

static void compare(const std::filesystem::path & output, uint32_t subgroup, uint32_t keys, uint32_t queries,
                    GroupedExpectation expected = GroupedExpectation::selected) {
    constexpr int64_t dim = 256, heads = 16, kv_heads = 2;
    constexpr uint32_t shared_bytes = 5520;
    constexpr uint32_t eight_head_bytes = 18576;
    auto ctx = recording_context();
    auto & caps = ctx->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = subgroup;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 96 * 1024 * 1024;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 8,
                          limits.minStorageBufferOffsetAlignment);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({32768, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(meta));
    auto * q_root = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, dim, queries > 1 ? heads : queries,
                                       queries > 1 ? queries : heads);
    auto * q = queries > 1 ? ggml_permute(meta.get(), q_root, 0, 2, 1, 3) : q_root;
    auto * k_root = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F16, dim, kv_heads, keys);
    auto * v_root = ggml_dup_tensor(meta.get(), k_root);
    auto * k = ggml_permute(meta.get(), k_root, 0, 2, 1, 3);
    auto * v = ggml_permute(meta.get(), v_root, 0, 2, 1, 3);
    auto * mask = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F16, keys, queries);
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
    const std::array roots{q_root, k_root, v_root, mask, dst};
    const std::array<size_t, roots.size()> offsets =
        keys <= 16384 ? std::array<size_t, roots.size()>{32, mib + 16, 18 * mib + 24, 35 * mib + 4, 36 * mib + 16}
                      : std::array<size_t, roots.size()>{32, mib + 16, 34 * mib + 24, 67 * mib + 4, 68 * mib + 16};
    for (size_t i = 0; i < roots.size(); ++i) {
        BICORE_CHECK(offsets[i] + ggml_nbytes(roots[i]) <= (i + 1 < roots.size() ? offsets[i + 1] : arena.size));
        roots[i]->buffer = &arena;
        roots[i]->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offsets[i]);
    }
    BICORE_CHECK(ggml_backend_view_init(k) == GGML_STATUS_SUCCESS);
    BICORE_CHECK(ggml_backend_view_init(v) == GGML_STATUS_SUCCESS);
    if (q != q_root) {
        BICORE_CHECK(ggml_backend_view_init(q) == GGML_STATUS_SUCCESS);
    }

    using Region = std::pair<uint64_t, uint64_t>;
    struct Dispatch {
        wgpu::ComputePipeline pipeline;
        std::vector<Region> buffers;
        std::vector<uint32_t> params;
    };
    const auto save = [&](const char * suffix_name, const Dispatch & item) {
        if (output.empty()) {
            return;
        }
        const auto stem = "vec-head-pair-sg" + std::to_string(subgroup) + "-k" + std::to_string(keys) + "-t" +
                          std::to_string(queries);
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
        commands.validate_storage_usage = true;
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
        const std::array<uint32_t, 3> dispatch_x{keys / 32u, uint32_t(heads) * queries * subgroup / head_group,
                                                 uint32_t(heads) * queries};
        constexpr std::array<size_t, 3> uniform_words{8, 36, 7};
        constexpr std::array<size_t, 3> storage_bindings{2, 7, 2};
        std::array<Dispatch, 3> result;
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto & slot = slots[i];
            const auto & dispatch = commands.dispatches[i];
            BICORE_CHECK(slot.pipeline.Get()->id == dispatch.pipeline);
            BICORE_CHECK(dispatch.x == dispatch_x[i] && dispatch.y == (i == 0 ? queries : 1) && dispatch.z == 1);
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
    const auto same_bindings = [&](const auto & baseline, const auto & grouped) {
        BICORE_CHECK(grouped[0].pipeline.Get() == baseline[0].pipeline.Get() &&
                     grouped[2].pipeline.Get() == baseline[2].pipeline.Get());
        for (size_t i = 0; i < grouped.size(); ++i) {
            BICORE_CHECK(grouped[i].buffers == baseline[i].buffers && grouped[i].params == baseline[i].params);
        }
    };

    limits.maxComputeWorkgroupStorageSize = shared_bytes - 1;
    const auto stock = encode_heads(1);
    limits.maxComputeWorkgroupStorageSize = shared_bytes;
    const auto pushes_before = pushes;
    if (queries > 1) {
        limits.maxComputeWorkgroupStorageSize = eight_head_bytes;
        ggml_tensor scores{};
        scores.op = GGML_OP_LIGHTNING_INDEXER;
        ggml_tensor ranked_mask{};
        ranked_mask.op = GGML_OP_TOP_K_MASK;
        ranked_mask.op_params[0] = 1;
        ranked_mask.src[2] = &scores;
        ggml_tensor reshaped_mask{};
        reshaped_mask.op = GGML_OP_RESHAPE;
        reshaped_mask.src[0] = &ranked_mask;
        ggml_set_op_params_i32(dst, 4, 2051);
        webgpu_qwen4_verification::mark_attention(*dst, &reshaped_mask);
        BICORE_CHECK(encode_heads(1)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
        scores.op_params[2] = 1;
        webgpu_qwen4_verification::mark_attention(*dst, &reshaped_mask);
        ggml_set_op_params_i32(dst, 4, 0);
        BICORE_CHECK(encode_heads(1)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
        ggml_set_op_params_i32(dst, 4, keys / 8u + 4u);
        BICORE_CHECK(encode_heads(1)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
        ggml_set_op_params_i32(dst, 4, 2051);
        limits.maxComputeWorkgroupStorageSize = eight_head_bytes - 1;
        BICORE_CHECK(encode_heads(1)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
        limits.maxComputeWorkgroupStorageSize = eight_head_bytes;
        auto shape = ggml_webgpu_flash_attn_prepare(ctx, q, k, v, mask, nullptr, dst).shader_lib_ctx;
        auto short_mask = *mask;
        short_mask.ne[1] = queries - 1;
        auto short_dst = *dst;
        short_dst.src[3] = shape.src3 = &short_mask;
        shape.dst = &short_dst;
        bool created = false;
        BICORE_CHECK(!ctx->shader_lib->get_flash_attn_vec_head_pair_pipeline(shape, false, created, true).pipeline &&
                     !created && pushes == pushes_before);
    }
    ggml_set_op_params_i32(dst, 4, 2051);
    limits.maxComputeWorkgroupStorageSize = eight_head_bytes;
    if (expected == GroupedExpectation::ineligible) {
        const auto fallback = encode_heads(1);
        BICORE_CHECK(fallback[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before);
        same_bindings(stock, fallback);
        return;
    }
    if (expected == GroupedExpectation::rejected) {
        inject = WGPUErrorType_Validation;
        const auto fallback = encode_heads(1, true);
        BICORE_CHECK(fallback[1].pipeline.Get() == stock[1].pipeline.Get());
        BICORE_CHECK(inject == WGPUErrorType_NoError && pushes == pushes_before + 3);
        same_bindings(stock, fallback);
        BICORE_CHECK(encode_heads(1)[1].pipeline.Get() == stock[1].pipeline.Get() && pushes == pushes_before + 3);
        return;
    }
    const auto eight = encode_heads(8, true);
    std::string suffix = subgroup == 32 ? "_partial_masked_dot_q8" : "_masked_dot_q8";
    if (subgroup == 32 && queries == 1 && keys >= 16384) {
        suffix += "_two_key_rows";
    }
    BICORE_CHECK(eight[1].pipeline.Get()->name.ends_with(suffix) && pushes == pushes_before + 3);
    same_bindings(stock, eight);
    BICORE_CHECK(eight[1].params[7] == 1 && eight[1].params[8] == queries && eight[1].params[32] == queries);
    BICORE_CHECK(eight[2].params[0] == uint32_t(heads) * queries && eight[2].params[1] == queries);
    BICORE_CHECK(encode_heads(8)[1].pipeline.Get() == eight[1].pipeline.Get() && pushes == pushes_before + 3);
    save("-stock", stock[1]);
    save("-main", eight[1]);
    save("-blk", eight[0]);
    save("-reduce", eight[2]);
    std::cout << "vector attention batch queries=" << queries << " keys=" << keys << " SG" << subgroup << " split "
              << uint32_t(heads) * queries * subgroup << " -> " << 2u * queries * subgroup << '\n';
}
static void all(const std::filesystem::path & output) {
    compare(output, 16, 16384, 4);
    compare(output, 32, 32768, 4);
    compare(output, 32, 32768, 1);
    compare({}, 32, 32768, 4, GroupedExpectation::rejected);
    compare({}, 32, 4096, 4, GroupedExpectation::ineligible);
    compare({}, 32, 12288, 4, GroupedExpectation::ineligible);
}

} // namespace vector_verification_attention_cases
