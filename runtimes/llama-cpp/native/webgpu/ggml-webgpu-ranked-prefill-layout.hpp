#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace webgpu_qsa_prefill {

inline constexpr uint32_t query_tile = 4;
inline constexpr uint32_t key_tile = 54;
inline constexpr uint32_t max_queries = 128;
inline constexpr uint32_t max_keys = 32768;
inline constexpr uint32_t query_heads = 16;
inline constexpr uint32_t kernels = 5;
inline constexpr uint32_t paired_kernels = kernels + 1;
inline constexpr uint32_t paired_heads = 2;
inline constexpr uint32_t paired_subgroups = paired_heads * query_tile;
// Workgroup variables rounded individually to 16-byte boundaries.
inline constexpr size_t paired_shared_bytes = 13936 + 8192 + 864 + 16 + 16 + 16;
inline constexpr size_t indirect_stride = 3 * sizeof(uint32_t);
inline constexpr size_t indirect_bytes = 3 * indirect_stride;
#ifdef GGML_WEBGPU_GPU_PROFILE
inline constexpr size_t route_stats_bytes = 4 * sizeof(uint32_t);
inline constexpr size_t args_bytes = indirect_bytes + route_stats_bytes;
#else
inline constexpr size_t args_bytes = indirect_bytes;
#endif
inline constexpr uint32_t indirect_first = 2;

struct layout {
    uint32_t key_tiles;
    uint32_t query_groups;
    uint32_t list_offset;
    uint32_t list_stride;
    uint32_t finite_offset;
    uint32_t bytes;

    constexpr uint32_t attention_groups() const {
        return query_groups * query_heads;
    }
};

// The three shaders exchange word offsets. Use the same alignment for each
// span so a shared scratch buffer can also expose disjoint diagnostic copies.
constexpr uint32_t align_words(uint32_t words) {
    constexpr uint32_t words_per_boundary = 256 / sizeof(uint32_t);
    return (words + words_per_boundary - 1) & ~(words_per_boundary - 1);
}

constexpr std::optional<layout> plan(uint64_t queries, uint64_t keys) {
    if (queries < 32 || queries > max_queries || keys < 8192 || keys > max_keys) {
        return std::nullopt;
    }
    const auto key_tiles = uint32_t((keys + key_tile - 1) / key_tile);
    const auto query_groups = uint32_t((queries + query_tile - 1) / query_tile);
    const uint32_t list_offset = align_words(uint32_t(queries) * key_tiles * 2);
    const uint32_t list_stride = key_tiles + 4;
    const uint32_t finite_offset = align_words(list_offset + query_groups * list_stride);
    const uint32_t bytes = align_words(finite_offset + key_tiles) * sizeof(uint32_t);
    return layout{key_tiles, query_groups, list_offset, list_stride, finite_offset, bytes};
}

inline constexpr auto scratch_bytes = plan(max_queries, max_keys)->bytes;
static_assert(scratch_bytes <= 1024 * 1024);

} // namespace webgpu_qsa_prefill
