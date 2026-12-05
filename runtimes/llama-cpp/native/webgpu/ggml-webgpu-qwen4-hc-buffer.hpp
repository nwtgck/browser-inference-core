#pragma once

#include "ggml-webgpu-qwen4-hc-storage.hpp"

static bool ggml_webgpu_qwen4_hc_weight(const ggml_tensor * tensor) {
    using namespace webgpu_qwen4_hc_storage;
    return tensor && !tensor->view_src && tensor->type == GGML_TYPE_BF16 && ggml_is_matrix(tensor) &&
           ggml_is_contiguous(tensor) && tensor->ne[0] == width && tensor->ne[1] == rows;
}

static ggml_status ggml_backend_webgpu_qwen4_hc_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    const auto * root = tensor->view_src ? tensor->view_src : tensor;
    if (!ggml_webgpu_qwen4_hc_weight(root)) {
        return GGML_STATUS_FAILED;
    }
    const auto offset = ggml_webgpu_tensor_offset(root);
    const auto alignment = ggml_backend_buft_get_alignment(buffer->buft);
    return alignment >= 16 && offset % alignment == 0 && offset <= buffer->size &&
                   ggml_nbytes(root) <= buffer->size - offset
               ? GGML_STATUS_SUCCESS
               : GGML_STATUS_FAILED;
}

// Included after the raw transfer operations. Full bands use ordinary aligned
// WriteBuffer. Partial writes update the touched logical bytes in queue order.
static void ggml_backend_webgpu_qwen4_hc_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                    const void * data, size_t offset, size_t size) {
    using namespace webgpu_qwen4_hc_storage;
    auto * root = tensor->view_src ? tensor->view_src : tensor;
    const auto * input = static_cast<const std::byte *>(data);
    std::array<std::byte, band_bytes> packed;
    visit_bands(offset + tensor->view_offs, size, [&](size_t band, size_t at, size_t consumed, size_t count) {
        if (count == band_bytes) {
            pack_band(packed, input + consumed);
            ggml_backend_webgpu_buffer_set_tensor(buffer, root, packed.data(), band, count);
            return;
        }
        // Avoid reading or overwriting other logical rows in a partial update.
        visit_words(band + at, count, [&](size_t physical, size_t part, size_t bytes) {
            ggml_backend_webgpu_buffer_set_tensor(buffer, root, input + consumed + part, physical, bytes);
        });
    });
}

static void ggml_backend_webgpu_qwen4_hc_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                                                    void * data, size_t offset, size_t size) {
    using namespace webgpu_qwen4_hc_storage;
    const auto * root = tensor->view_src ? tensor->view_src : tensor;
    auto * output = static_cast<std::byte *>(data);
    std::array<std::byte, band_bytes> packed;
    visit_bands(offset + tensor->view_offs, size, [&](size_t band, size_t at, size_t consumed, size_t count) {
        ggml_backend_webgpu_buffer_get_tensor(buffer, root, packed.data(), band, band_bytes);
        visit_words(at, count, [&](size_t physical, size_t part, size_t bytes) {
            std::memcpy(output + consumed + part, packed.data() + physical, bytes);
        });
    });
}

static void ggml_backend_webgpu_qwen4_hc_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                       uint8_t value, size_t offset, size_t size) {
    using namespace webgpu_qwen4_hc_storage;
    auto * root = tensor->view_src ? tensor->view_src : tensor;
    visit_bands(offset + tensor->view_offs, size, [&](size_t band, size_t at, size_t, size_t count) {
        if (count == band_bytes) {
            ggml_backend_webgpu_buffer_memset_tensor(buffer, root, value, band, count);
            return;
        }
        visit_words(band + at, count, [&](size_t physical, size_t, size_t bytes) {
            ggml_backend_webgpu_buffer_memset_tensor(buffer, root, value, physical, bytes);
        });
    });
}

static bool ggml_backend_webgpu_qwen4_hc_copy_tensor(ggml_backend_buffer_t destination_buffer,
                                                     const ggml_tensor * source, ggml_tensor * destination) {
    using namespace webgpu_qwen4_hc_storage;
    auto * source_buffer = source->view_src ? source->view_src->buffer : source->buffer;
    if (!source_buffer || source_buffer->iface.get_base != ggml_backend_webgpu_buffer_get_base ||
        source->type != GGML_TYPE_BF16 || !ggml_are_same_layout(source, destination) || !ggml_is_contiguous(source)) {
        return false;
    }
    const auto size = ggml_nbytes(source);
    const auto source_offset = ggml_webgpu_tensor_offset(source);
    const auto destination_offset = ggml_webgpu_tensor_offset(destination);
    if (source_offset > source_buffer->size || size > source_buffer->size - source_offset ||
        destination_offset > destination_buffer->size || size > destination_buffer->size - destination_offset) {
        return false;
    }
    const bool source_interleaved = ggml_backend_webgpu_is_qwen4_hc_buffer(source_buffer);
    const bool destination_interleaved = ggml_backend_webgpu_is_qwen4_hc_buffer(destination_buffer);
    const bool complete_bands =
        source->view_offs % band_bytes == 0 && destination->view_offs % band_bytes == 0 && size % band_bytes == 0;
    if (source_interleaved && destination_interleaved && complete_bands &&
        ggml_backend_webgpu_buffer_copy_raw(destination_buffer, source, destination)) {
        return true;
    }
    // A view can address different bytes within an enclosing physical band.
    // Let the ordinary logical copy snapshot aliases with unknown overlap.
    auto * source_storage = static_cast<ggml_backend_webgpu_buffer_context *>(source_buffer->context);
    auto * destination_storage = static_cast<ggml_backend_webgpu_buffer_context *>(destination_buffer->context);
    if (source_storage->buffer.Get() == destination_storage->buffer.Get() &&
        (!complete_bands || (source_offset < destination_offset + size && destination_offset < source_offset + size))) {
        return false;
    }
    std::array<std::byte, band_bytes> staging;
    visit_bands(0, size, [&](size_t, size_t, size_t offset, size_t count) {
        ggml_backend_tensor_get(source, staging.data(), offset, count);
        ggml_backend_tensor_set(destination, staging.data(), offset, count);
    });
    return true;
}

static const ggml_backend_buffer_i ggml_backend_webgpu_qwen4_hc_buffer_interface = [] {
    auto result = ggml_backend_webgpu_buffer_interface;
    result.init_tensor = ggml_backend_webgpu_qwen4_hc_init_tensor;
    result.set_tensor = ggml_backend_webgpu_qwen4_hc_set_tensor;
    result.get_tensor = ggml_backend_webgpu_qwen4_hc_get_tensor;
    result.memset_tensor = ggml_backend_webgpu_qwen4_hc_memset_tensor;
    result.set_tensor_n = nullptr;
    result.get_tensor_n = nullptr;
    return result;
}();
