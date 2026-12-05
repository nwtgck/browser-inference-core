#pragma once

#include "ggml-webgpu-checked-tensor-binding.hpp"

namespace webgpu_shared_expert_tail {

using namespace webgpu_checked_tensor_binding;

constexpr uint32_t width = 2048;
constexpr uint32_t workgroup = 64;
constexpr int operations = 3;

struct dispatch_plan {
    std::array<wgpu::BindGroupEntry, 1> entries;
    std::array<uint32_t, 4> params;
};

static bool exact_binding(const binding & first, const binding & second) {
    return first.buffer.Get() == second.buffer.Get() && first.offset == second.offset && first.size == second.size &&
           first.element_offset == second.element_offset;
}

static bool private_tensor(const ggml_cgraph & graph, webgpu_fusion_view_sources & views, const ggml_tensor * tensor,
                           const ggml_tensor * consumer) {
    if (tensor->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT) || tensor->view_src ||
        views.contains(tensor) || views.has_other_shared_expert_tail_consumer(tensor, consumer)) {
        return false;
    }
    const auto & visited = graph.visited_hash_set;
    const size_t slot = ggml_hash_find(&visited, tensor);
    return graph.use_counts && slot < visited.size && ggml_bitset_get(visited.used, slot) &&
           graph.use_counts[slot] == 1;
}

static std::optional<dispatch_plan> plan(webgpu_context & ctx, const ggml_cgraph & graph, int index,
                                         webgpu_fusion_view_sources & views) {
    if (index < 0 || index > graph.n_nodes - operations) {
        return std::nullopt;
    }
    const auto * sigmoid = graph.nodes[index];
    const auto * scaled = graph.nodes[index + 1];
    const auto * output = graph.nodes[index + 2];
    const auto * gate = sigmoid->src[0];
    const auto * shared = scaled->src[0];
    const auto * routed = output->src[0];
    constexpr ggml_op ops[] = {GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD};
    const int outputs[] = {index + 2};
    if (sigmoid->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID ||
        scaled->op != GGML_OP_MUL || scaled->src[1] != sigmoid || output->op != GGML_OP_ADD ||
        output->src[1] != scaled || !shape(gate, GGML_TYPE_F32, 1, 1) || gate->op != GGML_OP_MUL_MAT ||
        !shape(shared, GGML_TYPE_F32, width, 1) || shared->op != GGML_OP_MUL_MAT ||
        !shape(routed, GGML_TYPE_F32, width, 1) || !shape(output, GGML_TYPE_F32, width, 1) ||
        !shape(sigmoid, GGML_TYPE_F32, 1, 1) || !shape(scaled, GGML_TYPE_F32, width, 1) || output->view_src ||
        (output->flags & GGML_TENSOR_FLAG_INPUT) ||
        !ggml_can_fuse_subgraph(&graph, index, operations, ops, outputs, 1) ||
        !private_tensor(graph, views, sigmoid, scaled) || !private_tensor(graph, views, scaled, output)) {
        return std::nullopt;
    }
    for (const auto * operation : {sigmoid, scaled, output}) {
        const size_t input_count = operation == sigmoid ? 1 : 2;
        if (std::any_of(std::begin(operation->src) + input_count, std::end(operation->src),
                        [](const auto * input) { return input != nullptr; }) ||
            std::any_of(std::begin(operation->op_params) + (operation == sigmoid ? 1 : 0),
                        std::end(operation->op_params), [](int32_t word) { return word != 0; })) {
            return std::nullopt;
        }
    }

    const auto & limits = ctx->global_ctx->capabilities.limits;
    if (limits.maxComputeInvocationsPerWorkgroup < workgroup || limits.maxComputeWorkgroupSizeX < workgroup ||
        limits.maxComputeWorkgroupsPerDimension < width / workgroup ||
        limits.maxComputeWorkgroupStorageSize < workgroup * sizeof(float) || !limits.maxStorageBuffersPerShaderStage ||
        !limits.maxUniformBuffersPerShaderStage || limits.maxBindingsPerBindGroup < 2 ||
        limits.maxUniformBufferBindingSize < WEBGPU_PARAMS_BUF_SIZE_BYTES ||
        ctx->param_arena.slot_size < WEBGPU_PARAMS_BUF_SIZE_BYTES) {
        return std::nullopt;
    }

    std::array<buffer_facts, 6> facts{};
    std::array<binding, 4> live;
    const std::array tensors{gate, shared, routed, output};
    for (size_t i = 0; i < live.size(); ++i) {
        if (!get_binding(ctx, tensors[i], facts, live[i]) || live[i].buffer.Get() != live[0].buffer.Get()) {
            return std::nullopt;
        }
    }
    if (bindings_overlap(live[3], live[0]) || bindings_overlap(live[3], live[1]) ||
        (bindings_overlap(live[3], live[2]) && !exact_binding(live[3], live[2]))) {
        return std::nullopt;
    }

    std::array<binding, 2> eliminated;
    if (!sigmoid->buffer || sigmoid->buffer->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE || !scaled->buffer ||
        scaled->buffer->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        !get_binding(ctx, sigmoid, facts, eliminated[0]) || !get_binding(ctx, scaled, facts, eliminated[1]) ||
        bindings_overlap(eliminated[0], eliminated[1])) {
        return std::nullopt;
    }
    // The original allocator can place each intermediate over its own last-use
    // input. Suppressing such a write is safe only while that input has no other
    // observer.
    const std::array consumers{sigmoid, scaled};
    for (size_t i = 0; i < eliminated.size(); ++i) {
        for (size_t j = 0; j < live.size() - 1; ++j) {
            if (bindings_overlap(eliminated[i], live[j]) && (i != j || !exact_binding(eliminated[i], live[j]) ||
                                                             !private_tensor(graph, views, tensors[i], consumers[i]))) {
                return std::nullopt;
            }
        }
    }

    uint64_t begin = live.front().offset;
    uint64_t end = begin + live.front().size;
    for (const auto & range : live) {
        begin = std::min(begin, range.offset);
        end = std::max(end, range.offset + range.size);
    }
    if (end - begin > limits.maxStorageBufferBindingSize || end - begin > UINT32_MAX) {
        return std::nullopt;
    }
    std::array<uint32_t, 4> params;
    for (size_t i = 0; i < live.size(); ++i) {
        params[i] = uint32_t((live[i].offset - begin) / sizeof(float)) + live[i].element_offset;
    }
    return dispatch_plan{{ggml_webgpu_make_bind_group_entry(0, live.front().buffer, begin, end - begin)}, params};
}

static std::optional<webgpu_encoded_op> encode(webgpu_context & ctx, const ggml_cgraph & graph, int index,
                                               webgpu_fusion_view_sources & views, int & consumed, bool & created) {
    auto dispatch = plan(ctx, graph, index, views);
    if (!dispatch) {
        return std::nullopt;
    }
    const auto pipeline = ctx->shader_lib->get_shared_expert_tail_pipeline(created);
    if (created) {
        views.invalidate();
        dispatch = plan(ctx, graph, index, views);
    }
    if (!pipeline.pipeline || !dispatch) {
        return std::nullopt;
    }
    auto encoded = ggml_backend_webgpu_build(ctx, pipeline, dispatch->params, dispatch->entries, width / workgroup);
    consumed = operations;
    return encoded;
}

} // namespace webgpu_shared_expert_tail
