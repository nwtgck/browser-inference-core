#pragma once

#include "llama.h"
#include "ggml-backend.h"
#include "ggml-backend-qwen4-t1.h"

// The provider fills both allocated GPU leaves on its own queue, after the
// model graph has been built and before any node consumes them.
struct llama_qwen4_input_plan {
    ggml_backend_dev_t device;
    bool (*stage)(void * user, ggml_backend_t backend, ggml_tensor * embedding, ggml_tensor * ple);
    void * user;
    ggml_backend_qwen4_following_compute compute = nullptr;
};

struct llama_qwen4_cached_input {
    llama_token token;
    llama_token previous;
    llama_token older;
    const ggml_tensor * embedding;
    const ggml_tensor * ple;
};

enum class llama_qwen4_pick { ordinary, immediate, queued, compact, queued_compact };

int32_t llama_decode_qwen4_compact_sampling(llama_context * context, llama_batch batch, const llama_sampler * sampler);

int32_t llama_decode_qwen4_test_device_inputs(llama_context * context, llama_batch batch,
                                              const llama_qwen4_input_plan & inputs);
