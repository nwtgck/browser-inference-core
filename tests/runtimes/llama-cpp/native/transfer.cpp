#define GGML_WEBGPU_TEST_IQ3S_PREFILL_ASYNC
#include <cstddef>
#include <string>
#include "support/check.hpp"
#include "support/webgpu-recorder.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.cpp"
#include "ggml-webgpu.cpp"
#include "ggml-webgpu-shader-lib.hpp"
#include "support/provider-context.hpp"
#include "support/transfer-backend.hpp"

namespace split_glu_cases {
enum class Preserve { none, gate, both };

// GGML can reuse either split GLU input. Preserve a projection while allocating
// if a synthetic reader will be added later. Reserve both projections for
// cases that require a separate GLU destination, possibly reusing the activation.
// Restore the flags before matching: output flags would independently veto fusion.
static void allocate(ggml_gallocr_t allocator, ggml_cgraph * graph, ggml_tensor * gate, ggml_tensor * up,
                     Preserve preserve) {
    const auto gate_flags = gate->flags;
    const auto up_flags = up->flags;
    if (preserve != Preserve::none)
        ggml_set_output(gate);
    if (preserve == Preserve::both)
        ggml_set_output(up);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator, graph));
    gate->flags = gate_flags;
    up->flags = up_flags;
}

// Check the exact fallback against the allocated tensors, including which
// binding receives the result and whether a separate destination is required.
static void check(webgpu_context & ctx, const webgpu_bind_group_cache::slot & slot, ggml_tensor * dst, bool swiglu) {
    auto * gate = dst->src[0];
    auto * up = dst->src[1];
    const bool reuse_gate = dst->buffer == gate->buffer && dst->data == gate->data;
    const bool reuse_up = dst->buffer == up->buffer && dst->data == up->data;
    BICORE_CHECK(!ggml_webgpu_tensor_binding_overlap(ctx->global_ctx, gate, up));

    ggml_webgpu_shader_lib_context input{};
    input.src0 = gate;
    input.src1 = up;
    input.dst = dst;
    input.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    const auto selected = ctx->shader_lib->get_glu_pipeline(input, false);
    BICORE_CHECK(selected.pipeline.Get() == slot.pipeline.Get() && selected.context);
    const auto & d = *static_cast<const ggml_webgpu_glu_shader_decisions *>(selected.context.get());
    BICORE_CHECK(!d.src_overlap && d.inplace == reuse_gate && d.overlap == reuse_up && d.wg_size == input.max_wg_size);
    const std::string base = swiglu ? "glu_swiglu_f32_split" : "glu_geglu_f32_split";
    BICORE_CHECK(selected.name == base + (reuse_gate ? "_inplace" : reuse_up ? "_overlap" : ""));

    const size_t count = reuse_gate || reuse_up ? 2 : 3;
    BICORE_CHECK(slot.bindings.size() == count + 1 && slot.bindings.back().binding_index == count);
    const auto check_binding = [&](size_t i, const ggml_tensor * tensor) {
        const auto & entry = slot.bindings[i];
        BICORE_CHECK(entry.binding_index == i && entry.buffer.Get() == ggml_webgpu_tensor_buf(tensor).Get() &&
                     entry.offset == ggml_webgpu_tensor_align_offset(ctx, tensor) &&
                     entry.size == ggml_webgpu_tensor_binding_size(ctx, tensor));
    };
    check_binding(0, gate);
    check_binding(1, up);
    check_binding(reuse_gate ? 0 : reuse_up ? 1 : 2, dst);
}
} // namespace split_glu_cases

#include "cases/paired-q6-storage.hpp"
#include "cases/qwen4-hc-storage.hpp"
#include "cases/scheduler.hpp"
#include "cases/split-batch-readback.hpp"
#include "cases/fusion.hpp"
#include "cases/fusion-span.hpp"
#include "cases/raw-view-fusions.hpp"
#include "cases/indexed-decode.hpp"
#include "cases/indexed-iq3s-coacc.hpp"
#include "cases/indexed-iq3s-swiglu.hpp"
#include "cases/indexed-q4-swiglu.hpp"
#include "cases/indexed-q4-prefill-swiglu.hpp"
#include "cases/indexed-iq3s-hybrid.hpp"
#include "cases/indexed-iq3s-hybrid-topology.hpp"
#include "cases/indexed-live-grid.hpp"
#include "cases/indexed-q2.hpp"
#include "cases/indexed-weight-windows.hpp"
#include "cases/expert-storage.hpp"
#include "cases/short-conv.hpp"
#include "cases/short-conv-dynamic.hpp"
#include "cases/ssm-conv-gate.hpp"
#include "cases/depth-mix.hpp"
#include "cases/depth-score-blend.hpp"
#include "cases/situ.hpp"
#include "cases/loop-controller.hpp"
#include "cases/dense-q4-swiglu.hpp"
#include "cases/q4-geglu.hpp"
#include "cases/q4-prefill-geglu.hpp"
#include "cases/q4-shared-prefill-swiglu.hpp"
#include "cases/relative-bias.hpp"
#include "cases/qsa-direct-indexer.hpp"
#include "cases/router-sigmoid-bias-sort.hpp"
#include "cases/router-softmax-sort.hpp"
#include "cases/rms-scale-mul.hpp"
#include "cases/rms-mul-add.hpp"
#include "cases/hc-post-rms.hpp"
#include "cases/gdn-projection.hpp"
#include "cases/q8-sigmoid-mul.hpp"
#include "cases/fwht-1024.hpp"
#include "cases/fwht-sign.hpp"
#include "cases/add-cast-f16.hpp"
#include "cases/flash-mask-binding.hpp"
#ifdef GGML_WEBGPU_GPU_PROFILE
#include "cases/q8-diagnostic.hpp"
#endif

int main(int argc, char ** argv) {
    paired_q6_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    qwen4_hc_storage_cases::all();
    transfer_cases::all();
    split_batch_cases::all();
    fusion_cases::all();
    fusion_span_cases::all();
    raw_view_fusion_cases::all();
    indexed_decode_cases::all();
    indexed_iq3s_coacc_cases::all();
    indexed_iq3s_swiglu_cases::all(argc > 1 ? std::filesystem::path(argv[1]) / "indexed-iq3s-swiglu"
                                            : std::filesystem::path{});
    indexed_q4_swiglu_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    indexed_q4_prefill_swiglu_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    indexed_iq3s_hybrid_cases::all();
    indexed_iq3s_hybrid_topology::all();
    indexed_live_grid_cases::all();
    indexed_q2_cases::all();
    indexed_weight_window_cases::all();
    expert_storage_cases::all();
    short_conv_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    short_conv_dynamic_cases::all();
    ssm_conv_gate_cases::all();
    depth_mix_cases::all();
    depth_score_blend_cases::all();
    situ_cases::all();
    loop_controller_cases::all();
    dense_q4_swiglu_cases::all();
    q4_geglu_cases::all();
    q4_prefill_geglu_cases::all();
    q4_shared_prefill_swiglu_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    relative_bias_cases::all();
    qsa_direct_indexer_cases::all();
    router_sigmoid_bias_sort_cases::all();
    router_softmax_sort_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    rms_scale_mul_cases::all();
    rms_mul_add_cases::all({});
    hc_post_rms_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    gdn_projection_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    q8_sigmoid_mul_cases::all();
    fwht_1024_cases::all();
    fwht_sign_cases::all(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path{});
    add_cast_f16_cases::all();
    flash_mask_binding_cases::all();
#ifdef GGML_WEBGPU_GPU_PROFILE
    q8_diagnostic_cases::all();
#endif
    std::cout << "complete scheduler/provider contracts passed\n";
    return 0;
}
