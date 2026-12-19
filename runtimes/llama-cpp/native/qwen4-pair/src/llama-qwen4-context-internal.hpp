#pragma once

#include "llama-context.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-qwen4-device-t1.h"
#include "llama-qwen4-window.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct llama_context::qwen4_pending_t1 {
    struct saved_attention_row {
        ggml_tensor * tensor;
        size_t offset;
        std::vector<uint8_t> data;
    };

    std::unique_ptr<llama_memory_hybrid_idx_context> owner;
    std::vector<saved_attention_row> attention;
    std::vector<float> logits;
    uint64_t ticket = 0;
    bool executing = false;
    std::unique_ptr<llama_qwen4_device_t1> device;
    std::unique_ptr<llama_qwen4_window_pending> window;
    uint64_t selector_generation = 0;
    uint64_t device_epoch = 0;
    llama_qwen4_device_t1_receipt receipt;
    const ggml_cgraph * terminal_graph = nullptr;
    uint64_t terminal_graph_generation = 0;
    const llama_sampler * guarded_sampler = nullptr;
    llama_token sampled = LLAMA_TOKEN_NULL;
    uint8_t sample_count = 0;
    int64_t begin_us = 0;
    int64_t independent_eval_us = 0;
};
