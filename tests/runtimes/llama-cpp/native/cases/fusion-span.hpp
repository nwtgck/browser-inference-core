#pragma once

namespace fusion_span_cases {
// No allocation is needed to exercise the limits of a backing tensor.
static void all() {
    ggml_tensor tensor{};
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        tensor.ne[i] = 1;
        tensor.nb[i] = 4;
    }
    const auto check = [&](int64_t rows, size_t stride, bool dense, uint64_t expected) {
        tensor.ne[3] = rows;
        tensor.nb[3] = stride;
        tensor.type = GGML_TYPE_F32;
        uint64_t bytes = 0;
        BICORE_CHECK(ssm_conv_silu_layout(&tensor, dense, bytes) == (expected != 0));
        BICORE_CHECK(bytes == expected);
        for (auto type : {GGML_TYPE_F32, GGML_TYPE_I32}) {
            tensor.type = type;
            BICORE_CHECK(router_tail_span(&tensor, type, dense, bytes) == (expected != 0));
            BICORE_CHECK(bytes == expected);
        }
    };
    // The last complete word must fit in the host byte count and the shader word count.
    constexpr bool narrow = sizeof(size_t) == 4;
    constexpr size_t limit = narrow ? 0xfffffffcULL : 0x3fffffffcULL;
    check(2, limit - 4, false, limit);
    check(2, limit, false, 0);
    check(3, size_t{1} << 31, false, narrow ? 0 : 0x100000004ULL);
    check(int64_t{1} << 30, 4, true, narrow ? 0 : 0x100000000ULL);
}
} // namespace fusion_span_cases
