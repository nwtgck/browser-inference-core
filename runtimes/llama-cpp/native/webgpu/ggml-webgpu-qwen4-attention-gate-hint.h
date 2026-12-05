#pragma once

#include <cstdint>

namespace webgpu_qwen4_attention_gate {
// GGML's ordinary sigmoid consumers only use op_params[0].
inline constexpr int32_t sigmoid_hint = 0x51414734;
inline constexpr uint32_t head_width = 256;
inline constexpr uint32_t heads = 16;
inline constexpr uint32_t values = head_width * heads;
} // namespace webgpu_qwen4_attention_gate
