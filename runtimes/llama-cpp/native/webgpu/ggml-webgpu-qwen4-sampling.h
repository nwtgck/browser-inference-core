#pragma once

#include "ggml-backend.h"

inline constexpr size_t GGML_WEBGPU_QWEN4_COMPACT_COUNT = 40;

struct ggml_webgpu_qwen4_sampling;

struct ggml_webgpu_qwen4_sampling_entry {
    uint32_t token;
    uint32_t logit_bits;
};

struct ggml_webgpu_qwen4_sampling_v1 {
    ggml_webgpu_qwen4_sampling * (*create)(ggml_backend_t backend, const void * owner, uint32_t capacity);
    void (*destroy)(ggml_webgpu_qwen4_sampling * state);
    bool (*compact)(ggml_webgpu_qwen4_sampling * state, const void * owner, const ggml_tensor * logits,
                    uint64_t generation, ggml_webgpu_qwen4_sampling_entry * entries);
    bool (*read)(ggml_webgpu_qwen4_sampling * state, const void * owner, uint64_t generation, float * destination,
                 size_t bytes);
    bool (*completed)(ggml_webgpu_qwen4_sampling * state, const void * owner, uint64_t generation);
};

inline constexpr char ggml_webgpu_qwen4_sampling_name[] = "ggml_webgpu_qwen4_sampling_v1";
using ggml_webgpu_get_qwen4_sampling_v1 = const ggml_webgpu_qwen4_sampling_v1 * (*)();
