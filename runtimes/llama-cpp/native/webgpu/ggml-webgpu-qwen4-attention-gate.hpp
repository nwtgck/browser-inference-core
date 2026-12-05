#pragma once

#include "ggml-webgpu-checked-tensor-binding.hpp"
#include "ggml-webgpu-qwen4-attention-gate-hint.h"

namespace webgpu_qwen4_attention_gate {

using namespace webgpu_checked_tensor_binding;

constexpr uint32_t workgroup = 64;
constexpr int operations = 3;
using gate_params = std::array<uint32_t, 3>;

struct dispatch_plan {
    std::array<wgpu::BindGroupEntry, 1> entries;
    gate_params params;
};

static bool exact_binding(const binding & first, const binding & second) {
    return first.buffer.Get() == second.buffer.Get() && first.offset == second.offset && first.size == second.size &&
           first.element_offset == second.element_offset;
}

static std::optional<dispatch_plan> plan(webgpu_context & ctx, const ggml_cgraph & graph, int index,
                                         webgpu_fusion_view_sources & views) {
    if (index < 0 || index > graph.n_nodes - operations) {
        return std::nullopt;
    }
    const auto * sigmoid = graph.nodes[index];
    const auto * flattened = graph.nodes[index + 1];
    const auto * output = graph.nodes[index + 2];
    const auto * gate = sigmoid->src[0];
    const auto * attention = output->src[0];
    const auto * projection = gate ? gate->view_src : nullptr;
    constexpr ggml_op ops[] = {GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_MUL};
    const int outputs[] = {index + 2};
    if (sigmoid->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID ||
        sigmoid->op_params[1] != sigmoid_hint || !shape(sigmoid, GGML_TYPE_F32, head_width, heads) ||
        sigmoid->view_src || flattened->op != GGML_OP_RESHAPE || flattened->src[0] != sigmoid ||
        flattened->view_src != sigmoid || flattened->view_offs || !shape(flattened, GGML_TYPE_F32, values, 1) ||
        flattened->data != sigmoid->data || flattened->buffer != sigmoid->buffer || output->op != GGML_OP_MUL ||
        output->src[1] != flattened || output->src[2] != gate || !shape(attention, GGML_TYPE_F32, values, 1) ||
        !shape(output, GGML_TYPE_F32, values, 1) || output->view_src ||
        !shape(projection, GGML_TYPE_F32, 2 * values, 1) || projection->op != GGML_OP_MUL_MAT ||
        gate->op != GGML_OP_VIEW || gate->src[0] != projection || gate->type != GGML_TYPE_F32 ||
        gate->ne[0] != head_width || gate->ne[1] != heads || gate->ne[2] != 1 || gate->ne[3] != 1 ||
        gate->view_offs != head_width * sizeof(float) || gate->nb[0] != sizeof(float) ||
        gate->nb[1] != 2 * head_width * sizeof(float) || gate->nb[2] != 2 * values * sizeof(float) ||
        ((sigmoid->flags | flattened->flags | output->flags) & GGML_TENSOR_FLAG_INPUT) || !graph.use_counts ||
        !ggml_can_fuse_subgraph(&graph, index, operations, ops, outputs, 1) || views.contains(sigmoid) ||
        views.contains(flattened) || views.has_other_qwen4_attention_gate_consumer(sigmoid, flattened) ||
        views.has_other_qwen4_attention_gate_consumer(flattened, output)) {
        return std::nullopt;
    }
    for (const auto * operation : {sigmoid, flattened, output}) {
        const size_t input_count = operation == output ? 3 : 1;
        const size_t param_count = operation == sigmoid ? 2 : 0;
        if (std::any_of(std::begin(operation->src) + input_count, std::end(operation->src),
                        [](const auto * input) { return input != nullptr; }) ||
            std::any_of(std::begin(operation->op_params) + param_count, std::end(operation->op_params),
                        [](int32_t word) { return word != 0; })) {
            return std::nullopt;
        }
    }

    const auto & limits = ctx->global_ctx->capabilities.limits;
    if (limits.maxComputeInvocationsPerWorkgroup < workgroup || limits.maxComputeWorkgroupSizeX < workgroup ||
        limits.maxComputeWorkgroupsPerDimension < values / workgroup ||
        limits.maxComputeWorkgroupStorageSize < workgroup * sizeof(float) || !limits.maxStorageBuffersPerShaderStage ||
        !limits.maxUniformBuffersPerShaderStage || limits.maxBindingsPerBindGroup < 2 ||
        ctx->param_arena.slot_size < sizeof(gate_params) ||
        ctx->param_arena.slot_size > limits.maxUniformBufferBindingSize) {
        return std::nullopt;
    }

    std::array<buffer_facts, 4> facts{};
    binding input, gate_elements, result, intermediate;
    constexpr uint64_t gate_span = (2 * values - head_width) * sizeof(float);
    if (!get_binding(ctx, attention, facts, input) ||
        !get_binding_for_span(ctx, gate, gate_span, facts, gate_elements) || !get_binding(ctx, output, facts, result) ||
        !get_binding(ctx, sigmoid, facts, intermediate) ||
        sigmoid->buffer->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        input.buffer.Get() != gate_elements.buffer.Get() || result.buffer.Get() != input.buffer.Get() ||
        bindings_overlap(result, gate_elements) || (bindings_overlap(result, input) && !exact_binding(result, input)) ||
        bindings_overlap(intermediate, input) || bindings_overlap(intermediate, gate_elements) ||
        (bindings_overlap(intermediate, result) && !exact_binding(intermediate, result))) {
        return std::nullopt;
    }

    const auto begin = std::min({input.offset, gate_elements.offset, result.offset});
    const auto end =
        std::max({input.offset + input.size, gate_elements.offset + gate_elements.size, result.offset + result.size});
    if (end - begin > limits.maxStorageBufferBindingSize || end - begin > UINT32_MAX) {
        return std::nullopt;
    }
    const auto offset = [begin](const binding & range) {
        return uint32_t((range.offset - begin) / sizeof(float)) + range.element_offset;
    };
    return dispatch_plan{{ggml_webgpu_make_bind_group_entry(0, input.buffer, begin, end - begin)},
                         {offset(gate_elements), offset(input), offset(result)}};
}

static std::optional<webgpu_encoded_op> encode(webgpu_context & ctx, const ggml_cgraph & graph, int index,
                                               webgpu_fusion_view_sources & views, int & consumed, bool & created) {
    auto dispatch = plan(ctx, graph, index, views);
    if (!dispatch) {
        return std::nullopt;
    }
    const auto pipeline = ctx->shader_lib->get_qwen4_attention_gate_pipeline(created);
    if (created) {
        views.invalidate();
        dispatch = plan(ctx, graph, index, views);
    }
    if (!pipeline.pipeline || !dispatch) {
        return std::nullopt;
    }
    auto encoded = ggml_backend_webgpu_build(ctx, pipeline, dispatch->params, dispatch->entries, values / workgroup);
    consumed = operations;
    return encoded;
}

} // namespace webgpu_qwen4_attention_gate
