#pragma once

#include "llama-qwen4-window.h"
#include "../ggml/src/ggml-webgpu-qwen4-window.h"

#include <utility>
#include <vector>

// The graph builder owns the sealed splits and every referenced allocation
// through settlement. Input snapshots for different positions must be
// private, or copied to shared destinations in queue order per stage.
struct llama_qwen4_window_plan {
    virtual ~llama_qwen4_window_plan() = default;
    virtual bool bindings_current() const noexcept = 0;

    std::array<ggml_webgpu_qwen4_window_stage, llama_qwen4_window_depth> stages{};
    std::vector<ggml_webgpu_qwen4_kv_row> attention_undo;
    std::vector<uint32_t> eog;
};
