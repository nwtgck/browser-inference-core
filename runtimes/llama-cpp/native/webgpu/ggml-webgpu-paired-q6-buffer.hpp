#pragma once

#include "ggml-webgpu-paired-q6-storage.hpp"

// This file is included after the standard WebGPU buffer operations. Those
// operations own queue ordering, unaligned writes and bounded map lifetimes.
static void ggml_backend_webgpu_paired_q6_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                     const void * data, size_t offset, size_t size) {
    auto * root = tensor->view_src ? tensor->view_src : tensor;
    const auto input = std::span(static_cast<const std::byte *>(data), size);
    paired_q6_storage::set(offset + tensor->view_offs, input, [&](size_t physical, std::span<const std::byte> bytes) {
        ggml_backend_webgpu_buffer_set_tensor(buffer, root, bytes.data(), physical, bytes.size());
    });
}

static void ggml_backend_webgpu_paired_q6_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                                                     void * data, size_t offset, size_t size) {
    auto * root = tensor->view_src ? tensor->view_src : tensor;
    const auto output = std::span(static_cast<std::byte *>(data), size);
    paired_q6_storage::get(offset + tensor->view_offs, output, [&](size_t physical, std::span<std::byte> bytes) {
        ggml_backend_webgpu_buffer_get_tensor(buffer, root, bytes.data(), physical, bytes.size());
    });
}

static void ggml_backend_webgpu_paired_q6_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                        uint8_t value, size_t offset, size_t size) {
    if (offset == 0 && size == ggml_nbytes(tensor) && !tensor->view_src) {
        // A permutation of one repeated byte has the same representation.
        ggml_backend_webgpu_buffer_memset_tensor(buffer, tensor, value, offset, size);
        return;
    }
    auto * root = tensor->view_src ? tensor->view_src : tensor;
    const auto logical_offset = offset + tensor->view_offs;
    // Full pairs can be filled in place. Apply the logical address map only
    // to partial pairs, keeping a checked partial write in one bounded array.
    std::array<std::byte, paired_q6_storage::pair_bytes> bytes;
    bytes.fill(static_cast<std::byte>(value));
    paired_q6_storage::visit(
        logical_offset, size,
        [&](size_t physical, size_t, size_t count) {
            ggml_backend_webgpu_buffer_memset_tensor(buffer, root, value, physical, count);
        },
        [&](size_t, size_t, size_t consumed, size_t count) {
            ggml_backend_webgpu_paired_q6_set_tensor(buffer, tensor, bytes.data(), offset + consumed, count);
        });
}

static bool ggml_backend_webgpu_paired_q6_cpy_tensor(ggml_backend_buffer_t destination_buffer,
                                                     const ggml_tensor * source, ggml_tensor * destination) {
    auto * source_buffer = source->view_src ? source->view_src->buffer : source->buffer;
    const bool source_paired = ggml_backend_webgpu_is_paired_q6_buffer(source_buffer);
    const bool destination_paired = ggml_backend_webgpu_is_paired_q6_buffer(destination_buffer);
    if (!source_buffer || source_buffer->iface.get_base != ggml_backend_webgpu_buffer_get_base ||
        !ggml_are_same_layout(source, destination) || source->type != GGML_TYPE_Q6_K || !ggml_is_contiguous(source) ||
        !ggml_is_contiguous(destination)) {
        return false;
    }
    const auto bytes = ggml_nbytes(source);
    const auto source_offset = ggml_webgpu_tensor_offset(source);
    const auto destination_offset = ggml_webgpu_tensor_offset(destination);
    if (source_offset > source_buffer->size || bytes > source_buffer->size - source_offset ||
        destination_offset > destination_buffer->size || bytes > destination_buffer->size - destination_offset ||
        source->view_offs % paired_q6_storage::pair_bytes || destination->view_offs % paired_q6_storage::pair_bytes ||
        bytes % paired_q6_storage::pair_bytes) {
        return false;
    }
    if (source_paired == destination_paired &&
        ggml_backend_webgpu_buffer_copy_raw(destination_buffer, source, destination)) {
        return true;
    }
    auto * source_storage = static_cast<ggml_backend_webgpu_buffer_context *>(source_buffer->context);
    auto * destination_storage = static_cast<ggml_backend_webgpu_buffer_context *>(destination_buffer->context);
    if (source_storage->buffer.Get() == destination_storage->buffer.Get() &&
        source_offset < destination_offset + bytes && destination_offset < source_offset + bytes) {
        return false;
    }
    std::vector<std::byte> staging(std::min(bytes, paired_q6_storage::staging_bytes));
    for (std::size_t offset = 0; offset < bytes; offset += staging.size()) {
        auto part = std::span(staging).first(std::min(staging.size(), bytes - offset));
        ggml_backend_webgpu_buffer_get_tensor(source_buffer, source, part.data(), offset, part.size());
        if (source_paired != destination_paired) {
            paired_q6_storage::reorder(part, source_paired);
        }
        ggml_backend_webgpu_buffer_set_tensor(destination_buffer, destination, part.data(), offset, part.size());
    }
    return true;
}

static const ggml_backend_buffer_i ggml_backend_webgpu_paired_q6_buffer_interface = [] {
    auto result = ggml_backend_webgpu_buffer_interface;
    result.set_tensor = ggml_backend_webgpu_paired_q6_set_tensor;
    result.get_tensor = ggml_backend_webgpu_paired_q6_get_tensor;
    result.memset_tensor = ggml_backend_webgpu_paired_q6_memset_tensor;
    result.set_tensor_n = nullptr;
    result.get_tensor_n = nullptr;
    return result;
}();
