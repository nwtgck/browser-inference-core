#pragma once

#include "ggml.h"

struct ggml_backend_finite_kv_pair_v1 {
    struct ggml_tensor * key;
    struct ggml_tensor * value;
};

// Only the cache constructor may register a fresh, zeroed and unpublished
// allocation. A backend may decline without changing the existing route.
#define GGML_BACKEND_REGISTER_FRESH_FINITE_KV_V1 "ggml_backend_register_fresh_finite_kv_v1"
typedef bool (*ggml_backend_register_fresh_finite_kv_v1_t)(
    const struct ggml_backend_finite_kv_pair_v1 * pairs, size_t count);
