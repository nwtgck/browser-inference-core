#pragma once

#include "ggml-backend.h"

#define GGML_WEBGPU_QWEN4_DEVICE_STORAGE_V1 "ggml_backend_webgpu_qwen4_device_storage_v1"

struct ggml_webgpu_qwen4_device_storage;
struct ggml_webgpu_qwen4_exact_result;

struct ggml_webgpu_qwen4_kv_row {
    const ggml_tensor * tensor;
    size_t offset;
    size_t bytes;
};

struct ggml_webgpu_qwen4_device_logits_span {
    const void * buffer;
    size_t offset;
    size_t bytes;
};

struct ggml_webgpu_qwen4_device_storage_v1 {
    ggml_webgpu_qwen4_device_storage * (*create)(ggml_backend_t producer, size_t n_vocab);
    void (*destroy)(ggml_webgpu_qwen4_device_storage * state);
    uint64_t (*device_epoch)(const ggml_webgpu_qwen4_device_storage * state);
    bool (*logits_span)(const ggml_webgpu_qwen4_device_storage * state, ggml_webgpu_qwen4_device_logits_span * span);

    // Submit only after every row is validated. Do not submit candidate writes
    // if snapshot failed. The caller owns the source KV buffers throughout.
    bool (*snapshot)(ggml_webgpu_qwen4_device_storage * state, ggml_backend_t producer,
                     const ggml_webgpu_qwen4_kv_row * rows, size_t count);
    // Queue this immediately after the candidate, while its output is live.
    bool (*capture_logits)(ggml_webgpu_qwen4_device_storage * state, ggml_backend_t producer,
                           const ggml_tensor * logits);

    // True means the restore is ordered before subsequent queue work, or the
    // snapshot never submitted. Queue completion separately certifies success.
    bool (*restore)(ggml_webgpu_qwen4_device_storage * state, ggml_backend_t producer);
    // Call only after successful completion and acceptance of the candidate.
    void (*release_undo)(ggml_webgpu_qwen4_device_storage * state);
    bool (*read_logits)(ggml_webgpu_qwen4_device_storage * state, float * dst, size_t count);
    bool (*snapshot_guarded)(ggml_webgpu_qwen4_device_storage * state, ggml_backend_t producer,
                             const ggml_webgpu_qwen4_kv_row * rows, size_t count,
                             ggml_webgpu_qwen4_exact_result * selector, const void * owner, uint64_t generation);
    bool (*capture_guarded_logits)(ggml_webgpu_qwen4_device_storage * state, ggml_backend_t producer,
                                   const ggml_tensor * logits, ggml_webgpu_qwen4_exact_result * selector,
                                   const void * owner, uint64_t generation);

    // The owning context serializes pending uses. Published logits are held separately from the writable row.
    bool (*begin_use)(ggml_webgpu_qwen4_device_storage * state, ggml_backend_t producer);
    // A valid terminal receipt proved that the guarded graph had no writes.
    bool (*retire_suppressed)(ggml_webgpu_qwen4_device_storage * state, ggml_backend_t producer);
    void (*publish_logits)(ggml_webgpu_qwen4_device_storage * state, ggml_webgpu_qwen4_exact_result * selector,
                           uint64_t generation);
    bool (*read_published)(ggml_webgpu_qwen4_device_storage * state, uint64_t generation, float * dst, size_t count);
    bool (*resume_published)(ggml_webgpu_qwen4_device_storage * state, ggml_webgpu_qwen4_exact_result * selector,
                             const void * owner, uint64_t generation, uint64_t next_generation);
};

using ggml_webgpu_get_qwen4_device_storage_v1_t = const ggml_webgpu_qwen4_device_storage_v1 * (*)();
