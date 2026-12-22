#pragma once

#include "llama-context-progress.h"
#include <stdint.h>

struct llama_model;
struct llama_context;

#ifdef __cplusplus
extern "C" {
#endif

uint32_t bicore_file_backed_rows_version(void);
int32_t bicore_model_file_backed_shard(const struct llama_model * model);

enum llama_bicore_sequence_removal_v1 {
    LLAMA_BICORE_REMOVAL_UNKNOWN_V1 = 0,
    LLAMA_BICORE_REMOVAL_PARTIAL_V1 = 1,
    LLAMA_BICORE_REMOVAL_FULL_ONLY_V1 = 2,
};

// Query an exclusively owned, newly initialized decoder context before any writes.
// Predicts whether removing the last of two successfully decoded tokens on sequence
// zero would succeed. UNKNOWN requires the caller's usual probe. This checks neither
// buffer contents nor prior use and makes no guarantee that decoding will succeed.
int32_t bicore_llama_sequence_removal_v1(const struct llama_context * context);

// Sum host-backed GGML weights, state and scratch buffers only. Borrow the
// idle model and optional context for this call. A zero return leaves out
// unchanged. The caller owns an aligned uint64_t output cell.
int32_t bicore_llama_get_host_memory_v1(const struct llama_model * model, const struct llama_context * context,
                                        uint64_t * out);

enum llama_webgpu_memory_fields_v1 {
    LLAMA_WEBGPU_MEMORY_WEIGHTS_V1 = 1,
    LLAMA_WEBGPU_MEMORY_STATE_V1 = 2,
    LLAMA_WEBGPU_MEMORY_COMPUTE_V1 = 4,
    LLAMA_WEBGPU_MEMORY_KV_CACHE_V1 = 8,
};

enum llama_webgpu_memory_flags_v1 {
    LLAMA_WEBGPU_MEMORY_UNCLASSIFIED_BUFFERS_V1 = 1,
};

struct llama_webgpu_memory_v1 {
    uint32_t version;
    uint32_t struct_size;
    uint32_t available_bits;
    uint32_t flags;
    uint64_t weights_bytes;
    uint64_t state_bytes;
    uint64_t compute_bytes;
    uint64_t kv_cache_bytes;
};

// Borrowed live objects. Serialize with all other calls into this instance.
// A null context queries an already-loaded model with no context of its own.
// The result describes allocated GGML buffers. KV is a subset of state.
// Returns 1 for a report, or 0 without writing to out when unavailable.
int32_t bicore_llama_get_webgpu_memory_v1(const struct llama_model * model, const struct llama_context * context,
                                          struct llama_webgpu_memory_v1 * out, uint32_t out_size);

#ifdef __cplusplus
}
#endif
