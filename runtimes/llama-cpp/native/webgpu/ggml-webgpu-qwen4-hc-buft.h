#pragma once

#include "ggml-backend.h"

#define GGML_WEBGPU_QWEN4_HC_BUFT_V1 "ggml_webgpu_qwen4_hc_buft_v1"
#define GGML_WEBGPU_PRIVATE_UPLOAD_ALIGNMENT_V1 "ggml_webgpu_private_upload_alignment_v1"

// Select the physical layout for an already placed model weight.
typedef ggml_backend_buffer_type_t (*ggml_webgpu_qwen4_hc_buft_v1_t)(ggml_backend_buffer_type_t original,
                                                                     const struct ggml_tensor * weight);

// Return the transfer granularity for a tensor in an owned private layout, or
// zero. The loader retains its ordinary file-read and queue budgets.
typedef size_t (*ggml_webgpu_private_upload_alignment_v1_t)(const struct ggml_tensor * weight);
