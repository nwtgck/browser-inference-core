#pragma once

#include "ggml.h"

namespace webgpu_qwen4_verification {

// Flash Attention slots 4 and 5 hold the KV bound and relative bias mode.
inline constexpr unsigned attention_hint_slot = 6;
inline constexpr int32_t attention_hint = 0x51534134;

inline bool mask_from_verifier(const ggml_tensor * mask) {
    if (mask && mask->op == GGML_OP_RESHAPE) {
        mask = mask->src[0];
    }
    // A ranked mask keeps its score input, including the short verification
    // flag from the single-sequence rollback-capable graph construction.
    if (!mask || mask->op != GGML_OP_TOP_K_MASK || mask->op_params[0] != 1) {
        return false;
    }
    const auto * scores = mask->src[2];
    return scores && scores->op == GGML_OP_LIGHTNING_INDEXER && scores->op_params[2] == 1;
}

inline void mark_attention(ggml_tensor & dst, const ggml_tensor * mask) {
    if (mask_from_verifier(mask)) {
        dst.op_params[attention_hint_slot] = attention_hint;
    }
}

inline bool is_verifier_attention(const ggml_tensor & dst) {
    return dst.op_params[attention_hint_slot] == attention_hint;
}

// MUL_MAT reserves slots 0 and 3 for precision and slot 1 for the upstream hint.
inline constexpr unsigned projection_hint_slot = 6;
inline constexpr int32_t projection_hint = 0x51563450;

inline void mark_projection(ggml_tensor & dst) {
    dst.op_params[projection_hint_slot] = projection_hint;
}

inline bool is_verifier_projection(const ggml_tensor & dst) {
    return dst.op == GGML_OP_MUL_MAT && dst.op_params[projection_hint_slot] == projection_hint;
}

inline bool is_hc_down_projection(const ggml_tensor & dst) {
    return dst.ne[0] == 260 && dst.ne[1] == 4 && is_verifier_projection(dst) && dst.src[0] &&
           dst.src[0]->type == GGML_TYPE_BF16 && dst.src[0]->ne[0] == 8192;
}

// GLU uses the first two words for its operation and flags.
inline constexpr size_t shared_swiglu_hint_slot = 6;
inline constexpr int32_t shared_swiglu_hint = 0x51563447;

inline void mark_shared_swiglu(ggml_tensor & dst) {
    dst.op_params[shared_swiglu_hint_slot] = shared_swiglu_hint;
}

inline bool is_verifier_shared_swiglu(const ggml_tensor & dst) {
    return dst.op == GGML_OP_GLU && dst.op_params[shared_swiglu_hint_slot] == shared_swiglu_hint;
}

} // namespace webgpu_qwen4_verification
