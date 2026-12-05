#pragma once

#include "ggml-webgpu-hc-post-rms.hpp"
#include "ggml-webgpu-shared-expert-tail.hpp"

namespace webgpu_qwen4_shared_expert_hc {

using namespace webgpu_checked_tensor_binding;

constexpr int hc_start = 4;
constexpr int operations = hc_start + webgpu_hc_post_rms::operations;
constexpr uint32_t workgroup = webgpu_hc_post_rms::workgroup;
// The single workgroup scalar has a 16-byte allocation in the WebGPU limit.
constexpr uint32_t workgroup_bytes = webgpu_hc_post_rms::workgroup_bytes + 16;

struct dispatch_plan {
    std::array<wgpu::BindGroupEntry, 2> entries;
    std::array<uint32_t, 11> parameters;
};

static std::optional<dispatch_plan> plan(webgpu_context & ctx, const ggml_cgraph & graph, int index,
                                         webgpu_fusion_view_sources & views) {
    if (index < 0 || index > graph.n_nodes - operations ||
        ctx->global_ctx->capabilities.limits.maxComputeWorkgroupStorageSize < workgroup_bytes) {
        return std::nullopt;
    }
    const auto * const * nodes = graph.nodes + index;
    const auto * expert_result = nodes[2];
    const auto * injection = nodes[3];
    const auto * raw = nodes[hc_start + 2];
    if (injection->op != GGML_OP_VIEW || nodes[hc_start]->src[0] != injection || raw->src[0] != expert_result ||
        expert_result->op != GGML_OP_ADD || !expert_result->buffer ||
        expert_result->buffer->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        !webgpu_shared_expert_tail::private_tensor(graph, views, expert_result, raw) ||
        views.has_other_elementwise_consumer(expert_result, raw)) {
        return std::nullopt;
    }
    constexpr ggml_op ops[] = {
        GGML_OP_UNARY, GGML_OP_MUL,          GGML_OP_ADD,      GGML_OP_UNARY,
        GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    const int subgraph[] = {index, index + 1, index + 2, index + 4, index + 5, index + 6, index + 7, index + 8};
    const int outputs[] = {index + 6, index + 8};
    if (!ggml_can_fuse_subgraph_ext(&graph, subgraph, std::size(subgraph), ops, outputs, std::size(outputs))) {
        return std::nullopt;
    }

    const auto expert = webgpu_shared_expert_tail::plan(ctx, graph, index, views);
    const auto hc = webgpu_hc_post_rms::prepare(ctx, graph, index + hc_start, views);
    if (!expert || !hc || hc->tokens != 1 || expert->entries[0].buffer.Get() != hc->arena.buffer.Get()) {
        return std::nullopt;
    }

    // The existing expert tail can overwrite the routed vector in place.
    // Omit that write only while the routed tensor has no other observer.
    const auto * routed = expert_result->src[0];
    std::array<buffer_facts, 2> facts{};
    binding expert_result_range;
    binding routed_range;
    if (!get_binding(ctx, expert_result, facts, expert_result_range) ||
        !get_binding(ctx, routed, facts, routed_range) ||
        (bindings_overlap(expert_result_range, routed_range) &&
         (!webgpu_shared_expert_tail::private_tensor(graph, views, routed, expert_result) ||
          views.has_other_elementwise_consumer(routed, expert_result)))) {
        return std::nullopt;
    }

    const auto & expert_arena = expert->entries[0];
    const auto & hc_arena = hc->arena;
    const auto begin = std::min(expert_arena.offset, hc_arena.offset);
    const auto end = std::max(expert_arena.offset + expert_arena.size, hc_arena.offset + hc_arena.size);
    if (end - begin > ctx->global_ctx->capabilities.limits.maxStorageBufferBindingSize || end - begin > UINT32_MAX) {
        return std::nullopt;
    }
    const auto expert_base = uint32_t((expert_arena.offset - begin) / sizeof(float));
    const auto hc_base = uint32_t((hc_arena.offset - begin) / sizeof(float));
    const auto & e = expert->params;
    const auto & h = hc->params;
    return dispatch_plan{
        {ggml_webgpu_make_bind_group_entry(0, hc_arena.buffer, begin, end - begin),
         ggml_webgpu_make_bind_group_entry(1, hc->gamma.buffer, hc->gamma.offset, hc->gamma.size)},
        {expert_base + e[0], expert_base + e[1], expert_base + e[2], hc_base + h[1], hc_base + h[2], h[3],
         hc_base + h[4], hc_base + h[5], h[6], h[7], h[8]},
    };
}

static std::optional<webgpu_encoded_op> encode(webgpu_context & ctx, const ggml_cgraph & graph, int index,
                                               webgpu_fusion_view_sources & views, int & consumed, bool & created) {
    auto dispatch = plan(ctx, graph, index, views);
    if (!dispatch) {
        return std::nullopt;
    }
    const auto pipeline = ctx->shader_lib->get_qwen4_shared_expert_hc_pipeline(created);
    if (created) {
        views.invalidate();
        dispatch = plan(ctx, graph, index, views);
    }
    if (!pipeline.pipeline || !dispatch) {
        return std::nullopt;
    }
    auto encoded = ggml_backend_webgpu_build(ctx, pipeline, dispatch->parameters, dispatch->entries, 1);
    consumed = operations;
    return encoded;
}

} // namespace webgpu_qwen4_shared_expert_hc
