#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <span>

namespace webgpu_qwen4_hc_storage {

inline constexpr size_t width = 8192;
inline constexpr size_t rows = 260;
inline constexpr size_t word_bytes = 4;
inline constexpr size_t rows_per_band = 4;
inline constexpr size_t row_bytes = width * 2;
inline constexpr size_t band_bytes = row_bytes * rows_per_band;
inline constexpr size_t tensor_bytes = row_bytes * rows;

// One word holds the two adjacent BF16 values in one row. The physical
// order within a band is [K/2][4][word_bytes], without padding.
constexpr size_t physical_offset(size_t offset) {
    const size_t at = offset % band_bytes;
    const size_t row = at / row_bytes;
    const size_t row_offset = at % row_bytes;
    return offset - at + (row_offset / word_bytes * rows_per_band + row) * word_bytes + row_offset % word_bytes;
}

template <typename Visit> void visit_bands(size_t offset, size_t size, Visit visit) {
    for (size_t consumed = 0; consumed < size;) {
        const size_t band = offset / band_bytes * band_bytes;
        const size_t at = offset - band;
        const size_t count = std::min(size - consumed, band_bytes - at);
        visit(band, at, consumed, count);
        offset += count;
        consumed += count;
    }
}

template <typename Visit> void visit_words(size_t offset, size_t size, Visit visit) {
    for (size_t consumed = 0; consumed < size;) {
        const size_t count = std::min(size - consumed, word_bytes - offset % word_bytes);
        visit(physical_offset(offset), consumed, count);
        offset += count;
        consumed += count;
    }
}

inline void pack_band(std::span<std::byte, band_bytes> packed, const std::byte * logical) {
    // Traverse contiguous output and four input rows. memcpy allows unaligned
    // host input and preserves every BF16 bit pattern, including NaNs.
    for (size_t k = 0; k < row_bytes; k += word_bytes) {
        for (size_t row = 0; row < rows_per_band; ++row) {
            std::memcpy(packed.data() + k * rows_per_band + row * word_bytes, logical + row * row_bytes + k,
                        word_bytes);
        }
    }
}

} // namespace webgpu_qwen4_hc_storage
