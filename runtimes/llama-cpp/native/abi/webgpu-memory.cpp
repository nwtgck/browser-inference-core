#include "metadata.h"

#include "ggml-backend.h"
#include "llama.h"
#include "src/llama-ext.h"
#include "src/llama-kv-cache-iswa.h"
#include "src/llama-kv-cache.h"
#include "src/llama-model.h"
#include <cstring>
#include <exception>
#include <typeinfo>

namespace {
bool add(uint64_t & total, uint64_t bytes) {
    if (bytes > UINT64_MAX - total) {
        return false;
    }
    total += bytes;
    return true;
}

#if SIZE_MAX == UINT64_MAX
enum class buffer_device { webgpu, other, unknown };

buffer_device classify(ggml_backend_buffer_type_t buft) {
    if (!buft) {
        return buffer_device::unknown;
    }
    if (ggml_backend_buft_is_host(buft)) {
        return buffer_device::other;
    }
    const auto device = ggml_backend_buft_get_device(buft);
    const auto registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    const auto name = registry ? ggml_backend_reg_name(registry) : nullptr;
    if (!name || !*name) {
        return buffer_device::unknown;
    }
    return std::strcmp(name, "WebGPU") == 0 ? buffer_device::webgpu : buffer_device::other;
}

bool read_buffer_sizes(const std::map<ggml_backend_buffer_type_t, size_t> & sizes, uint64_t & total, uint32_t & flags) {
    for (const auto & [buft, size] : sizes) {
        if (!size) {
            continue;
        }
        switch (classify(buft)) {
        case buffer_device::webgpu:
            if (!add(total, size)) {
                return false;
            }
            break;
        case buffer_device::other:
            break;
        case buffer_device::unknown:
            flags |= LLAMA_WEBGPU_MEMORY_UNCLASSIFIED_BUFFERS_V1;
            break;
        }
    }
    return true;
}

bool read_context(const llama_context * context, llama_webgpu_memory_v1 & report) {
    for (const auto & [buft, size] : llama_get_memory_breakdown(context)) {
        if (!size.model && !size.context && !size.compute) {
            continue;
        }
        switch (classify(buft)) {
        case buffer_device::webgpu:
            if (!add(report.weights_bytes, size.model) || !add(report.state_bytes, size.context) ||
                !add(report.compute_bytes, size.compute)) {
                return false;
            }
            break;
        case buffer_device::other:
            break;
        case buffer_device::unknown:
            report.flags |= LLAMA_WEBGPU_MEMORY_UNCLASSIFIED_BUFFERS_V1;
            break;
        }
    }

    const auto memory = llama_get_memory(context);
    if (memory && (typeid(*memory) == typeid(llama_kv_cache) || typeid(*memory) == typeid(llama_kv_cache_iswa))) {
        if (!read_buffer_sizes(memory->memory_breakdown(), report.kv_cache_bytes, report.flags)) {
            return false;
        }
        report.available_bits |= LLAMA_WEBGPU_MEMORY_KV_CACHE_V1;
    }
    return true;
}
#endif
} // namespace

extern "C" int32_t bicore_llama_get_host_memory_v1(const llama_model * model, const llama_context * context,
                                                   uint64_t * out) {
    if (!model || !out || model->no_alloc() || (context && llama_get_model(context) != model)) {
        return 0;
    }

    // On Wasm32 actual host allocations have to fit in one linear memory.
    // Never add device buffer totals or count the KV cache twice.
    uint64_t total = 0;
    try {
        if (context) {
            for (const auto & [buft, size] : llama_get_memory_breakdown(context)) {
                if (buft && ggml_backend_buft_is_host(buft) &&
                    (!add(total, size.model) || !add(total, size.context) || !add(total, size.compute))) {
                    return 0;
                }
            }
        } else {
            for (const auto & [buft, bytes] : model->memory_breakdown()) {
                if (buft && ggml_backend_buft_is_host(buft) && !add(total, bytes)) {
                    return 0;
                }
            }
        }
    } catch (const std::exception &) {
        return 0;
    }
    *out = total;
    return 1;
}

extern "C" int32_t bicore_llama_get_webgpu_memory_v1(const llama_model * model, const llama_context * context,
                                                     llama_webgpu_memory_v1 * out, uint32_t out_size) {
#if SIZE_MAX == UINT64_MAX
    if (!model || !out || out_size < sizeof(*out) || model->no_alloc() ||
        (context && llama_get_model(context) != model)) {
        return 0;
    }

    // Keep inference throughput unchanged. Collect existing allocation metadata
    // while idle, without GPU synchronization, readback, or device creation.
    llama_webgpu_memory_v1 report{};
    report.version = 1;
    report.struct_size = sizeof(report);
    report.available_bits =
        LLAMA_WEBGPU_MEMORY_WEIGHTS_V1 | LLAMA_WEBGPU_MEMORY_STATE_V1 | LLAMA_WEBGPU_MEMORY_COMPUTE_V1;
    try {
        if (context) {
            if (!read_context(context, report)) {
                return 0;
            }
        } else {
            if (!read_buffer_sizes(model->memory_breakdown(), report.weights_bytes, report.flags)) {
                return 0;
            }
            report.available_bits |= LLAMA_WEBGPU_MEMORY_KV_CACHE_V1;
        }
    } catch (const std::exception &) {
        return 0;
    }
    *out = report;
    return 1;
#else
    // Upstream sums split buffer sizes in size_t before exposing the breakdown.
    // Widening that result cannot recover the high bits on a 32-bit target.
    (void)model;
    (void)context;
    (void)out;
    (void)out_size;
    return 0;
#endif
}
