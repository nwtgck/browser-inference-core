#pragma once

#include "ggml.h"
#include "ggml-webgpu-optional-pipeline.hpp"

#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <utility>

inline constexpr unsigned ggml_webgpu_runtime_wait_timeout_ms = 30000u;
inline constexpr uint64_t ggml_webgpu_runtime_wait_timeout_ns = ggml_webgpu_runtime_wait_timeout_ms * uint64_t{1000000};

template<class Allocate>
static auto ggml_webgpu_checked_create(wgpu::Device & device, wgpu::Instance & instance,
                                       ggml_webgpu_optional::DeviceState & control, Allocate & allocate, bool defer) {
    using resource_type = decltype(allocate());
    struct ops {
        using Pipeline = resource_type;
        wgpu::Device & device;
        wgpu::Instance & instance;
        Allocate & run;
        std::exception_ptr exception;

        uint64_t now_ns() const noexcept {
            return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        }
        void push(wgpu::ErrorFilter filter) { device.PushErrorScope(filter); }
        Pipeline create() {
            try {
                return run();
            } catch (...) {
                exception = std::current_exception();
                return {};
            }
        }
        wgpu::Future pop(wgpu::CallbackMode mode,
                        void (*callback)(wgpu::PopErrorScopeStatus, wgpu::ErrorType, wgpu::StringView,
                                         ggml_webgpu_optional::Ticket *) noexcept,
                        ggml_webgpu_optional::Ticket * ticket) {
            return device.PopErrorScope(mode, callback, ticket);
        }
        wgpu::WaitStatus wait(wgpu::Future future, uint64_t timeout) { return instance.WaitAny(future, timeout); }
        bool valid(const Pipeline &) { return true; }
    } api{device, instance, allocate, {}};

    using namespace ggml_webgpu_optional;
    auto result = create_optional(api, control, ggml_webgpu_runtime_wait_timeout_ns,
                                  defer, WaitBudget::after_issue);
    if (api.exception) {
        result.host_exception = api.exception;
    }
    return result;
}

static inline wgpu::BindGroupEntry ggml_webgpu_make_bind_group_entry(uint32_t     binding,
                                                              wgpu::Buffer buffer,
                                                              uint64_t     offset,
                                                              uint64_t     size) {
    wgpu::BindGroupEntry entry = {};
    entry.binding              = binding;
    entry.buffer               = std::move(buffer);
    entry.offset               = offset;
    entry.size                 = size;
    return entry;
}

namespace webgpu_checked_tensor_binding {

static bool packed_bytes(const ggml_tensor * tensor, uint64_t & bytes) {
    const uint64_t block = ggml_blck_size(tensor->type);
    const uint64_t unit = ggml_type_size(tensor->type);
    if (tensor->ne[0] <= 0 || uint64_t(tensor->ne[0]) % block != 0 ||
        uint64_t(tensor->ne[0]) / block > UINT32_MAX / unit || tensor->nb[0] != unit) {
        return false;
    }
    bytes = uint64_t(tensor->ne[0]) / block * unit;
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        if (tensor->ne[axis] <= 0 || uint64_t(tensor->ne[axis]) > UINT32_MAX / bytes ||
            tensor->nb[axis] != bytes) {
            return false;
        }
        bytes *= uint64_t(tensor->ne[axis]);
    }
    return true;
}

static bool shape(const ggml_tensor * tensor, ggml_type type, int64_t width, int64_t rows, int64_t planes = 1) {
    uint64_t bytes;
    return tensor && tensor->type == type && tensor->ne[0] == width && tensor->ne[1] == rows &&
        tensor->ne[2] == planes && tensor->ne[3] == 1 && packed_bytes(tensor, bytes);
}

struct binding {
    wgpu::Buffer buffer;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t element_offset = 0;
};

struct buffer_facts {
    WGPUBuffer handle = nullptr;
    uint64_t size = 0;
    bool storage = false;
};

static bool bindings_overlap(const binding & first, const binding & second) {
    // The binding ranges include the payload. Reject overlap by physical
    // handle even when the ggml buffer wrappers are distinct.
    return first.buffer.Get() == second.buffer.Get() &&
        first.offset < second.offset + second.size && second.offset < first.offset + first.size;
}

} // namespace webgpu_checked_tensor_binding

// The route follows the guarded batch-plan build gate. Production-mode GPU
// profile builds compile the route too; the registry retains its runtime gate.
#if defined(GGML_WEBGPU_QWEN4_EXACT_GREEDY) && defined(__EMSCRIPTEN__) && defined(__wasm64__) && \
    defined(GGML_WEBGPU_BATCH_PARAM_UPLOADS) && (!defined(GGML_WEBGPU_GPU_PROFILE) || defined(LCB_WEBGPU_PRODUCTION_PROFILE)) && \
    !defined(GGML_WEBGPU_DEBUG)
#define GGML_WEBGPU_QWEN4_ROUTE

#include "ggml-webgpu-finite-kv.hpp"
#include "ggml-webgpu-qwen4-exact.h"
#include "ggml-webgpu-qwen4-device-storage.h"
#include "ggml-webgpu-qwen4-window.h"

#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

struct webgpu_context_struct;
struct webgpu_global_context_struct;
namespace qwen4_gpu_admission { struct selection_range; }

namespace qwen4_webgpu_backend {
using context = std::shared_ptr<webgpu_context_struct>;

// These handles belong to the context lease held by the route. Borrowing them
// preserves the backend mutex and does not retain a second device or buffer.
struct context_view {
    const webgpu_global_context_struct * identity;
    wgpu::Device & device;
    wgpu::Instance & instance;
    wgpu::Queue & queue;
    const wgpu::Limits & limits;
    std::recursive_mutex & mutex;
    const std::shared_ptr<ggml_webgpu_optional::DeviceGeneration> & optional_device;
    const wgpu::Buffer & get_tensor_staging_buf;
    const webgpu_finite_kv::registry & finite_kv;
    const wgpu::CommandEncoder & active_command_encoder;
    const wgpu::ComputePassEncoder & active_compute_pass;

    bool healthy() const { return optional_device && optional_device->control.healthy(); }
    bool idle() const { return !active_command_encoder && !active_compute_pass; }
};

struct buffer_range {
    wgpu::Buffer buffer;
    size_t offset;
};

context lookup(ggml_backend_t backend);
context_view view(const context & owner);

std::optional<buffer_range> exact_logits_range(const context & owner, const ggml_tensor * logits);
bool copy_range(const context & owner, const ggml_tensor * tensor, size_t offset, size_t bytes,
                wgpu::BufferUsage usage, buffer_range & range);
bool get_binding_for_span(const context & ctx, const ggml_tensor * tensor, uint64_t bytes,
                          std::span<webgpu_checked_tensor_binding::buffer_facts> facts,
                          webgpu_checked_tensor_binding::binding & result);

void create_buffer(wgpu::Device & device, wgpu::Buffer & buffer, size_t size, wgpu::BufferUsage usage,
                   const char * label);
wgpu::ComputePipeline create_pipeline(wgpu::Device & device, const char * code, const char * label,
                                      const std::vector<wgpu::ConstantEntry> & constants);
bool drain_context_storage(ggml_backend_dev_t device);

ggml_status compute_guarded(ggml_backend_t backend, ggml_cgraph * graph,
                            const qwen4_gpu_admission::selection_range & selection, uint32_t * batch_count);
uint32_t stage_batches(const ggml_webgpu_qwen4_recorded_stage & stage);
bool stage_current(context & ctx, const ggml_webgpu_qwen4_recorded_stage & stage,
                   ggml_backend_t backend, const ggml_cgraph * graph, uint64_t generation);
bool prepare_stage(ggml_backend_t backend, ggml_webgpu_qwen4_recorded_stage & stage, ggml_cgraph * graph,
                   uint64_t generation, const qwen4_gpu_admission::selection_range & gate);
uint32_t execute_stage(ggml_backend_t backend, ggml_webgpu_qwen4_recorded_stage & stage, ggml_cgraph * graph,
                       uint64_t generation, const qwen4_gpu_admission::selection_range & gate);
uint32_t record_stage(ggml_backend_t producer, ggml_cgraph * graph, uint64_t generation,
                      ggml_webgpu_qwen4_recorded_stage ** result);
bool recorded_current(ggml_backend_t producer, const ggml_cgraph * graph, uint64_t generation,
                      const ggml_webgpu_qwen4_recorded_stage * stage);
void release_stage(ggml_webgpu_qwen4_recorded_stage * stage);
} // namespace qwen4_webgpu_backend

const ggml_webgpu_qwen4_exact_v1 * ggml_webgpu_qwen4_exact();
const ggml_webgpu_qwen4_device_storage_v1 * ggml_webgpu_qwen4_device_storage_api();
const ggml_webgpu_qwen4_window_v4 * ggml_webgpu_qwen4_window_api();

#endif
