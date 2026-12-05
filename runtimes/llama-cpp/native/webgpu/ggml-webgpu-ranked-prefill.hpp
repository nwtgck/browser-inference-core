#pragma once

namespace webgpu_qsa_prefill {

// Issued once for this backend context. WebGPU callbacks retain only the
// independent error-scope records until all allocations are validated.
static void issue(webgpu_context & ctx, uint32_t subgroup_width);

static void issue_after_submit(webgpu_context & ctx) {
    if (!ctx->ranked_prefill_requested) {
        return;
    }
    ctx->ranked_prefill_requested = false;
    // Submit the ordinary batch before asking the driver to compile optional
    // pipelines. The admitted device subgroup width is fixed for this context.
    issue(ctx, ctx->global_ctx->capabilities.min_subgroup_size);
    // The last batch may return directly without creating another encoder.
    ctx->shader_lib->require_healthy_device();
}

static const webgpu_ranked_prefill_resources * ready(webgpu_context & ctx) {
    using ggml_webgpu_optional::Outcome;
    if (!ctx->ranked_prefill) {
        ctx->ranked_prefill_requested = true;
        return nullptr;
    }
    auto & attempt = *ctx->ranked_prefill;
    if (attempt.outcome == Outcome::pending) {
        if (std::any_of(attempt.scopes.begin(), attempt.scopes.end(),
                        [](const auto & scope) { return !scope->done.load(std::memory_order_acquire); })) {
            return nullptr;
        }
        // The shared factory records host exceptions and still closes every
        // scope. Honor terminal device results, while a host-side failure with
        // valid scope completion falls back before any dispatch.
        ggml_webgpu_optional::finish_optional(
            attempt, ctx->global_ctx->optional_device->control,
            [&](const auto & resources) { return attempt.host_exception || resources.valid(); });
        attempt.scopes = {};
    }
    if (attempt.host_exception && attempt.outcome == Outcome::ready) {
        attempt.outcome = Outcome::rejected;
    }
    if (attempt.outcome != Outcome::ready) {
        attempt.pipeline = {};
        ctx->shader_lib->require_healthy_device();
        return nullptr;
    }
    return &attempt.pipeline;
}

struct launch {
    const wgpu::Buffer & args;

    // Keep each selection separate from the previous op's consumers of the
    // same args. Split again before the indirect scan and before attention.
    static bool split_before(size_t index) {
        return index == 0 || index == indirect_first || index == indirect_first + 1;
    }

    void operator()(wgpu::ComputePassEncoder & pass, const std::pair<uint32_t, uint32_t> & groups, size_t index) const {
        if (index < indirect_first) {
            webgpu_dispatch_direct{}(pass, groups, index);
        } else {
            constexpr std::array offsets{indirect_stride, size_t(0), 2 * indirect_stride};
            pass.DispatchWorkgroupsIndirect(args, offsets[index - indirect_first]);
        }
    }
};

static bool stock_supported(const ggml_webgpu_flash_attn_op & op, const webgpu_pipeline & stock, bool stock_sparse) {
    if (stock_sparse) {
        // The existing sparse picker already requires the same 4x54 tile.
        return true;
    }
    const auto * decisions = static_cast<const ggml_webgpu_flash_attn_decisions *>(stock.context.get());
    if (!decisions || decisions->use_sg_matrix || decisions->q_tile != query_tile || decisions->kv_tile != key_tile ||
        decisions->wg_size != GGML_WEBGPU_FLASH_ATTN_SPARSE_WG_SIZE) {
        return false;
    }
    const auto key = ggml_webgpu_flash_attn_make_common_pipeline_key(op.shader_lib_ctx, 1, false);
    return ggml_webgpu_flash_attn_skip_masked_tiles(op.shader_lib_ctx, *decisions, key);
}

static bool bindings_supported(webgpu_context & ctx, const ggml_webgpu_flash_attn_op & op) {
    using namespace webgpu_checked_tensor_binding;
    const auto & shader = op.shader_lib_ctx;
    const auto * q = shader.src0;
    const auto * k = shader.src1;
    const auto * v = shader.src2;
    const auto * mask = shader.src3;
    const auto * dst = shader.dst;
    std::array<uint64_t, 5> spans{};
    if (!ggml_webgpu_flash_gqa_tensor_span(q, GGML_TYPE_F32, 256, q->ne[1], query_heads, spans[0]) ||
        !ggml_webgpu_flash_gqa_tensor_span(k, GGML_TYPE_F16, 256, k->ne[1], 2, spans[1]) ||
        !ggml_webgpu_flash_gqa_tensor_span(v, GGML_TYPE_F16, 256, k->ne[1], 2, spans[2]) ||
        !shape(mask, GGML_TYPE_F16, k->ne[1], q->ne[1]) || !shape(dst, GGML_TYPE_F32, 256, query_heads, q->ne[1]) ||
        !packed_bytes(mask, spans[3]) || !packed_bytes(dst, spans[4])) {
        return false;
    }

    std::array<buffer_facts, 5> facts{};
    std::array<binding, 5> checked{};
    const std::array<const ggml_tensor *, 5> tensors{q, k, v, mask, dst};
    constexpr std::array<size_t, 5> offsets{0, 1, 2, 3, 5};
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto & actual = checked[i];
        if (!get_binding_for_span(ctx, tensors[i], spans[i], facts, actual)) {
            return false;
        }
        const auto & entry = op.entries[i];
        if (entry.binding != i || entry.buffer.Get() != actual.buffer.Get() || entry.offset != actual.offset ||
            entry.size != actual.size || op.params[offsets[i]] != actual.element_offset ||
            ((i == 1 || i == 2 || i == 4) && actual.element_offset % 4 != 0)) {
            return false;
        }
        for (size_t prev = 0; prev < i; ++prev) {
            if (bindings_overlap(checked[prev], actual)) {
                return false;
            }
        }
    }
    return true;
}

static bool can_dispatch(webgpu_context & ctx, const ggml_webgpu_flash_attn_op & op, const layout & buffer) {
    const auto & shader = op.shader_lib_ctx;
    const auto & device = *ctx->global_ctx;
    const auto & limits = device.capabilities.limits;
    const auto & arena = ctx->param_arena;
    constexpr auto workgroup_size = GGML_WEBGPU_FLASH_ATTN_SPARSE_WG_SIZE;
    constexpr size_t extra_shared = 32 + 16 + 16 + 32;
    const size_t shared =
        ggml_webgpu_flash_attn_scalar_tile_shared_bytes(query_tile, key_tile, 256, 256, true) + extra_shared;
    const auto hint = ggml_get_op_params_i32(shader.dst, 4);
    // This is a cost hint from the operation, not a mask correctness proof.
    // The selector reads the real mask and the shader takes its exact fallback.
    if (hint <= 0 || hint > shader.src1->ne[1] / 4 + 3 || !op.has_mask || op.has_sinks || op.kv_overlap ||
        op.entries.size() != 5 || op.params.size() != 29 || shader.supports_subgroup_matrix ||
        !shader.supports_subgroups || shader.min_subgroup_size != shader.max_subgroup_size ||
        (shader.min_subgroup_size != 16 && shader.min_subgroup_size != 32) || shader.dst->src[5] ||
        ggml_flash_attn_ext_has_bias(shader.dst) || ggml_webgpu_flash_indexed_half_bias(shader.dst) ||
        ggml_get_op_params_f32(shader.dst, 1) != 0.0f || ggml_get_op_params_f32(shader.dst, 2) != 0.0f ||
        limits.maxComputeInvocationsPerWorkgroup < workgroup_size || limits.maxComputeWorkgroupSizeX < workgroup_size ||
        limits.maxComputeWorkgroupStorageSize < shared ||
        limits.maxComputeWorkgroupsPerDimension < std::max(buffer.key_tiles, buffer.attention_groups()) ||
        limits.maxBindGroups < 1 || limits.maxStorageBuffersPerShaderStage < 6 || limits.maxBindingsPerBindGroup < 7 ||
        limits.maxUniformBuffersPerShaderStage < 1 || limits.maxBufferSize < scratch_bytes ||
        limits.maxStorageBufferBindingSize < scratch_bytes || arena.slot_size < 34 * sizeof(uint32_t) ||
        arena.slot_size > limits.maxUniformBufferBindingSize || arena.next_slot > arena.slot_count ||
        arena.slot_count - arena.next_slot < kernels || !ctx->active_command_encoder ||
        (ctx->batch_compute_passes && !ctx->active_compute_pass) || !device.optional_device) {
        return false;
    }
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    if (ctx->qwen4_t1 && ctx->qwen4_t1->is_recording()) {
        return false;
    }
#endif
#ifdef GGML_WEBGPU_GPU_PROFILE
    if (ctx->profile_timestamp_query_count > WEBGPU_MAX_PROFILE_QUERY_COUNT - 2 * kernels) {
        return false;
    }
#endif
    return true;
}

static std::optional<webgpu_encoded_op> encode(webgpu_context & ctx, const ggml_webgpu_flash_attn_op & op,
                                               const webgpu_pipeline & stock, bool stock_sparse) {
    const auto & shader = op.shader_lib_ctx;
    const auto geometry = plan(shader.src0->ne[1], shader.src1->ne[1]);
    if (!geometry || !can_dispatch(ctx, op, *geometry) || !stock_supported(op, stock, stock_sparse) ||
        !bindings_supported(ctx, op)) {
        return std::nullopt;
    }
    const auto * resources = ready(ctx);
    if (!resources) {
        return std::nullopt;
    }

    const auto & g = *geometry;
    const auto & p = op.params;
    const std::array<uint32_t, 7> index_params{p[3], p[8], p[7], g.key_tiles, 0, g.list_offset, g.list_stride};
    const std::array<uint32_t, 5> select_params{g.list_offset, g.list_stride, g.key_tiles, g.query_groups,
                                                g.attention_groups()};
    const std::array<uint32_t, 8> finite_params{p[1], p[2], p[8], p[12], p[13], p[15], p[16], g.finite_offset};
    std::array<uint32_t, 34> indexed_params;
    std::copy(p.begin(), p.end(), indexed_params.begin());
    const std::array<uint32_t, 5> extension{0, g.list_offset, g.finite_offset, g.key_tiles, g.list_stride};
    std::copy(extension.begin(), extension.end(), indexed_params.begin() + p.size());

    const auto at = [&](size_t source, uint32_t binding) {
        auto entry = op.entries[source];
        entry.binding = binding;
        return entry;
    };
    const auto scratch = [&](uint32_t binding) {
        return ggml_webgpu_make_bind_group_entry(binding, resources->scratch, 0, g.bytes);
    };
    const std::array<wgpu::BindGroupEntry, 2> index_bindings{at(3, 0), scratch(1)};
    const std::array<wgpu::BindGroupEntry, 2> select_bindings{
        scratch(0), ggml_webgpu_make_bind_group_entry(1, resources->args, 0, args_bytes)};
    const std::array<wgpu::BindGroupEntry, 3> finite_bindings{at(1, 0), at(2, 1), scratch(2)};
    std::array<wgpu::BindGroupEntry, 6> indexed_bindings;
    std::copy(op.entries.begin(), op.entries.end(), indexed_bindings.begin());
    indexed_bindings[5] = scratch(5);

    const webgpu_dispatch_view dispatches[kernels] = {
        {resources->index, index_params, index_bindings, {g.query_groups, 1}},
        {resources->select, select_params, select_bindings, {1, 1}},
        {resources->finite, finite_params, finite_bindings, {g.key_tiles, 1}},
        {stock, p, op.entries, {g.attention_groups(), 1}},
        {resources->indexed, indexed_params, indexed_bindings, {g.attention_groups(), 1}},
    };
    auto encoded = ggml_backend_webgpu_build_impl<kernels>(ctx, dispatches, kernels, launch{resources->args});
#ifdef GGML_WEBGPU_GPU_PROFILE
    // The profiled builder closes its compute passes. Capture before another
    // eligible op on the same encoder can reuse these arguments.
    ctx->profile_distributions.capture_qsa_prefill(ctx->active_command_encoder, ctx->profile_timestamp_host_buf,
                                                   resources->args, p[8], p[7]);
#endif
    return encoded;
}

} // namespace webgpu_qsa_prefill
