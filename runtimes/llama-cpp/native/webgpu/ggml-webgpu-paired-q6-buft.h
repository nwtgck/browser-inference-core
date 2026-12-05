#pragma once

#include "ggml-backend.h"

// Optional backend registration. Both the admission decision and the physical
// storage remain owned by the device, while the loader chooses the tensor.
#define GGML_WEBGPU_PAIRED_Q6_BUFT_V1 "ggml_backend_webgpu_paired_q6_buft_v1"
using ggml_webgpu_paired_q6_buft_v1_t = ggml_backend_buffer_type_t (*)(ggml_backend_buffer_type_t, const ggml_tensor *);
