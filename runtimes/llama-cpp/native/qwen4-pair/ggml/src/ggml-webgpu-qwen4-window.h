#pragma once

#include "ggml-webgpu-qwen4-device-storage.h"
#include "ggml-webgpu-qwen4-exact.h"
#include <array>

#define GGML_WEBGPU_QWEN4_WINDOW_V4 "ggml_backend_webgpu_qwen4_window_v4"

struct ggml_webgpu_qwen4_window;
struct ggml_webgpu_qwen4_recorded_stage;

struct ggml_webgpu_qwen4_window_sampling {
    float top_p;
    float temperature;
    std::array<float, 3> draws;
};

struct ggml_webgpu_qwen4_window_rank {
    uint32_t count = 0;
    std::array<ggml_webgpu_qwen4_compact_entry, GGML_WEBGPU_QWEN4_COMPACT_COUNT> entries;
};

struct ggml_webgpu_qwen4_window_stage {
    ggml_cgraph * graph;
    const ggml_tensor * embedding;
    const ggml_tensor * ple;
    const ggml_tensor * logits;
    uint64_t graph_generation;
    int32_t position;
    uint32_t expected_batches;
    // Queue the frozen host inputs on the producer after GPU row selection.
    // Embedding and PLE bindings already belong to the GPU lookup.
    bool (*upload_inputs)(void * user, ggml_backend_t producer);
    void * upload_user;
    ggml_webgpu_qwen4_recorded_stage * recorded;
};

struct ggml_webgpu_qwen4_window_request {
    uint64_t transaction;
    uint64_t seed_generation;
    uint64_t prefix_revision;
    int32_t older;
    int32_t previous;
    uint32_t count;
    const uint32_t * eog_tokens;
    uint32_t n_eog;
    const ggml_webgpu_qwen4_kv_row * undo_rows;
    size_t n_undo;
    // The callback and user remain live through settlement or destruction.
    bool (*is_current)(void * user, uint64_t prefix_revision);
    void * user;
    const ggml_webgpu_qwen4_window_sampling * sampling = nullptr;
};

enum class ggml_webgpu_qwen4_window_status : int32_t {
    declined = 0,
    ready = 1,
    invalid_receipt = -1,
    device_lost = -2
};
enum class ggml_webgpu_qwen4_window_end : uint32_t { complete = 1, missing_row = 2, eog = 3 };
enum class ggml_webgpu_qwen4_window_settled : int32_t { restored = 0, retained = 1, replay_required = 2, failed = -1 };

struct ggml_webgpu_qwen4_window_receipt {
    uint64_t device_epoch;
    uint64_t transaction;
    uint64_t seed_generation;
    uint32_t evaluated;
    // The final entry is the next candidate. On invalid_receipt only ids[0]
    // can be valid, if the independent GPU base selector was authenticated.
    int32_t ids[4];
    ggml_webgpu_qwen4_window_end end;
    int32_t base_token = -1;
    std::array<ggml_webgpu_qwen4_window_rank, 4> ranks{};
};

struct ggml_webgpu_qwen4_window_v4 {
    // All three dependencies must outlive the window. The context serializes
    // the selector and sealed schedule against other operations until settle.
    ggml_webgpu_qwen4_window * (*create)(ggml_backend_t producer, ggml_webgpu_qwen4_exact_result * selector,
                                         ggml_webgpu_qwen4_device_storage * storage, const void * owner);
    bool (*destroy)(ggml_webgpu_qwen4_window * state);
    uint64_t (*device_epoch)(const ggml_webgpu_qwen4_window * state);
    // ids[0] >= 0 means the base selector was consumed by the terminal read.
    // Otherwise any pending base selector stays available to the v1 fallback.
    ggml_webgpu_qwen4_window_status (*submit_and_wait)(ggml_webgpu_qwen4_window * state,
                                                       const ggml_webgpu_qwen4_window_request * request,
                                                       const ggml_webgpu_qwen4_window_stage * stages,
                                                       ggml_webgpu_qwen4_window_receipt * result);
    ggml_webgpu_qwen4_window_settled (*settle)(ggml_webgpu_qwen4_window * state, uint64_t transaction,
                                               uint32_t accepted);
    bool (*retained_span)(const ggml_webgpu_qwen4_window * state, uint64_t transaction,
                          ggml_webgpu_qwen4_device_logits_span * span);
    bool (*read_retained)(ggml_webgpu_qwen4_window * state, uint64_t transaction, float * dst, size_t count);
    // Keep the original scheduler graph alive until release_stage. Recording
    // retains the exact launches and inputs, with no queue submission or upload.
    uint32_t (*record_stage)(ggml_backend_t producer, ggml_cgraph * graph, uint64_t graph_generation,
                             ggml_webgpu_qwen4_recorded_stage ** stage);
    bool (*recorded_current)(ggml_backend_t producer, const ggml_cgraph * graph, uint64_t graph_generation,
                             const ggml_webgpu_qwen4_recorded_stage * stage);
    void (*release_stage)(ggml_webgpu_qwen4_recorded_stage * stage);
    // Commit a provisionally retained row after the caller publishes the CPU
    // prefix. Until this point settle(0) still restores the same checkpoint.
    void (*publish_retained)(ggml_webgpu_qwen4_window * state, uint64_t transaction) noexcept;
    bool (*supports_ranked)(const ggml_webgpu_qwen4_exact_result * selector);
};

using ggml_webgpu_get_qwen4_window_v4_t = const ggml_webgpu_qwen4_window_v4 * (*)();
