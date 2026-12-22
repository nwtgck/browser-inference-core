#pragma once

#include "ggml-backend.h"

#include <memory>

struct ggml_webgpu_qwen4_exact_result;
struct ggml_webgpu_qwen4_resident_ple;

inline constexpr size_t GGML_WEBGPU_QWEN4_COMPACT_COUNT = 40;

struct ggml_webgpu_qwen4_compact_entry {
    uint32_t token;
    uint32_t logit_bits;
};

struct ggml_webgpu_qwen4_staged_selection {
    // Strict greedy supplies a provisional graph input. A host sampler may choose differently.
    uint32_t token;
    bool ready;
    bool completed;
    uint32_t next_token = UINT32_MAX;
    size_t first_compact_count = 0;
    size_t next_compact_count = 0;
    ggml_webgpu_qwen4_compact_entry first_compact[GGML_WEBGPU_QWEN4_COMPACT_COUNT]{};
    ggml_webgpu_qwen4_compact_entry next_compact[GGML_WEBGPU_QWEN4_COMPACT_COUNT]{};
};

enum class ggml_webgpu_qwen4_ple_storage : uint8_t { f32, q5_0_128, q8_0_128, iq4_nl_128 };
enum class ggml_webgpu_qwen4_ple_setup : uint8_t { ready, unsupported, device_limits, upload_failure, cancelled };
enum class ggml_webgpu_qwen4_embedding_format : uint8_t { none = 0, q4_k = 1, q8_0 = 2, bf16 = 3 };
inline constexpr size_t GGML_WEBGPU_QWEN4_PLE_Q5_0_ROW_BYTES = 88;
inline constexpr size_t GGML_WEBGPU_QWEN4_PLE_Q8_0_ROW_BYTES = 136;
inline constexpr size_t GGML_WEBGPU_QWEN4_PLE_IQ4_NL_ROW_BYTES = 72;

struct ggml_webgpu_qwen4_embedding_source {
    ggml_webgpu_qwen4_embedding_format format = ggml_webgpu_qwen4_embedding_format::none;
    const uint8_t * data = nullptr;
    uint64_t bytes = 0;
};

struct ggml_webgpu_qwen4_ple_source {
    void * user;
    bool (*read)(void * user, uint32_t first, void * destination, size_t bytes);
    ggml_abort_callback abort;
    void * abort_data;
    ggml_webgpu_qwen4_embedding_source embedding;
    void (*progress)(uint64_t completed, uint64_t total) = nullptr;
};

struct ggml_webgpu_qwen4_ple_upload {
    ggml_webgpu_qwen4_ple_setup status;
    std::shared_ptr<const ggml_webgpu_qwen4_resident_ple> resource;
    uint64_t bytes = 0;
    uint64_t embedding_bytes = 0;
};

struct ggml_webgpu_qwen4_row_config {
    uint32_t embedding_words;
    uint32_t ple_words;
    uint32_t heads_per_ngram;
    uint32_t eos;
    uint32_t physical_ple_rows;
    uint64_t multiplier[3];
    uint32_t offset[16];
    uint32_t modulus[16];
    ggml_webgpu_qwen4_ple_storage ple_storage = ggml_webgpu_qwen4_ple_storage::f32;
};

// PLE keys are physical row indices. Embedding keys are vocabulary indices.
struct ggml_webgpu_qwen4_row_refill {
    bool ple;
    uint32_t key;
    const float * values;
    size_t count;
    const uint8_t * packed = nullptr;
    size_t packed_bytes = 0;
};

struct ggml_webgpu_qwen4_exact_v1 {
    ggml_webgpu_qwen4_exact_result * (*create)(ggml_backend_t backend, const void * owner, uint32_t capacity);
    void (*destroy)(ggml_webgpu_qwen4_exact_result * state);
    bool (*select)(ggml_webgpu_qwen4_exact_result * state, ggml_backend_t producer, const void * owner,
                   const ggml_tensor * logits, uint64_t generation, uint32_t * token);
    bool (*read)(ggml_webgpu_qwen4_exact_result * state, const void * owner, uint64_t generation, float * destination,
                 size_t bytes);
    bool (*enqueue)(ggml_webgpu_qwen4_exact_result * state, ggml_backend_t producer, const void * owner,
                    const ggml_tensor * logits, uint64_t generation);
    bool (*collect)(ggml_webgpu_qwen4_exact_result * state, const void * owner, uint64_t generation, uint32_t * token);
    bool (*stage_inputs)(ggml_webgpu_qwen4_exact_result * state, ggml_backend_t consumer, const void * owner,
                         uint64_t generation, uint32_t cache_token, const ggml_tensor * cache_embedding,
                         const ggml_tensor * cache_ple, ggml_tensor * embedding, ggml_tensor * ple);
    enum ggml_status (*dispatch_staged)(ggml_webgpu_qwen4_exact_result * state, ggml_backend_t consumer,
                                        const void * owner, uint64_t generation, ggml_cgraph * graph);
    bool (*collect_staged)(ggml_webgpu_qwen4_exact_result * state, const void * owner, uint64_t generation,
                           ggml_webgpu_qwen4_staged_selection * result);
    bool (*configure_rows)(ggml_webgpu_qwen4_exact_result * state, const void * owner,
                           const ggml_webgpu_qwen4_row_config & config,
                           const std::shared_ptr<const ggml_webgpu_qwen4_resident_ple> & resident,
                           ggml_abort_callback abort, void * abort_data, uint64_t & embedding_bytes);
    bool (*refill_rows)(ggml_webgpu_qwen4_exact_result * state, const void * owner,
                        const ggml_webgpu_qwen4_row_refill * rows, size_t count);
    bool (*refill_embedding)(ggml_webgpu_qwen4_exact_result * state, const void * owner, ggml_backend_t producer,
                             uint32_t key, const ggml_tensor * embedding, bool refresh);
    bool (*stage_rows)(ggml_webgpu_qwen4_exact_result * state, ggml_backend_t consumer, const void * owner,
                       uint64_t generation, uint32_t previous, uint32_t older, ggml_tensor * embedding,
                       ggml_tensor * ple);
    bool (*compact)(ggml_webgpu_qwen4_exact_result * state, ggml_backend_t producer, const void * owner,
                    const ggml_tensor * logits, uint64_t generation, ggml_webgpu_qwen4_compact_entry * entries);
    bool (*completed)(ggml_webgpu_qwen4_exact_result * state, const void * owner, uint64_t generation);
    bool (*prepare_staged_compact)(ggml_webgpu_qwen4_exact_result * state, const void * owner);
    bool (*enqueue_staged_compact)(ggml_webgpu_qwen4_exact_result * state, ggml_backend_t producer, const void * owner,
                                   const ggml_tensor * logits, uint64_t generation);
    ggml_webgpu_qwen4_ple_upload (*upload_ple)(ggml_webgpu_qwen4_exact_result * state, const void * owner,
                                               const ggml_webgpu_qwen4_row_config & config,
                                               ggml_webgpu_qwen4_ple_storage storage,
                                               const ggml_webgpu_qwen4_ple_source & source);
};

inline constexpr char ggml_webgpu_qwen4_exact_name[] = "ggml_webgpu_qwen4_exact_v1";
using ggml_webgpu_get_qwen4_exact_v1 = const ggml_webgpu_qwen4_exact_v1 * (*)();
