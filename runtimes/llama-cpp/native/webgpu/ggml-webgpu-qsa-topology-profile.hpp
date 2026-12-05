#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

namespace webgpu_qsa_topology_profile {
constexpr size_t bytes = 64 * sizeof(uint32_t);
struct record {
    uint32_t kv, heads, reported, subgroups, active, first_lane, run, full;
};
inline std::optional<record> parse(const void * data, size_t size, uint32_t expected_kv, uint32_t expected_heads,
                                   uint32_t workgroup) {
    if (!data || size < bytes || expected_kv < 8192 || expected_heads != 16 || workgroup != 32)
        return {};
    std::array<uint32_t, 64> v{};
    std::memcpy(v.data(), data, bytes);
    const auto reported = v[0], groups = v[1], active = v[2], first = v[3], run = v[4], power = v[5];
    if (v[41] != expected_kv || v[42] != expected_heads || !reported || reported > 128 || (reported & (reported - 1)) ||
        !groups || groups > 32 || !active || active > reported || !run || run > active || first >= reported ||
        run > reported - first || first >= 128 || run > 32 - first % 32 || !power || (power & (power - 1)) ||
        power > run || power <= run / 2 || v[6] > 1 || v[6] != uint32_t(groups == 1 && reported == workgroup) ||
        v[7] != workgroup || v[8] != groups)
        return {};
    uint32_t total = 0;
    bool query_found = false;
    for (uint32_t i = 0; i < groups; ++i) {
        const uint32_t population = v[9 + i];
        if (!population || population > reported || population > workgroup - total)
            return {};
        total += population;
        query_found |= population == active;
    }
    if (total != workgroup || !query_found)
        return {};
    return record{expected_kv, expected_heads, reported, groups, active, first, run, v[6]};
}
} // namespace webgpu_qsa_topology_profile
