#include "ggml-backend-impl.h"
#include "ggml-bicore-buffers.h"

#include <cstdint>
#include <utility>
#include <vector>

using Sample = std::pair<uint64_t, uint64_t>;

static std::vector<Sample> samples;

static void observe(uint64_t device, uint64_t host) {
    samples.emplace_back(device, host);
}

int main() {
    BICORE_SET_BUFFER_CALLBACK(observe);
    auto * cpu = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 4096);
    if (!cpu) {
        return 1;
    }
    const uint64_t host = ggml_backend_buffer_get_size(cpu);
    // Exercise totals beyond 32 bits without actually reserving device memory.
    constexpr size_t size = size_t(3) << 30;
    ggml_backend_buffer_type type{};
    ggml_backend_buffer_i iface{};
    auto * borrowed = ggml_backend_buffer_init(&type, iface, nullptr, 123);
    iface.free_buffer = [](ggml_backend_buffer_t) {};
    ggml_backend_buffer_t parts[] = {
        ggml_backend_buffer_init(&type, iface, nullptr, size),
        ggml_backend_buffer_init(&type, iface, nullptr, size),
    };
    auto * multi = ggml_backend_multi_buffer_alloc_buffer(parts, 2);
    ggml_backend_buffer_free(borrowed);
    ggml_backend_buffer_free(cpu);
    ggml_backend_buffer_free(multi);
    BICORE_SET_BUFFER_CALLBACK(nullptr);
    ggml_backend_buffer_free(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64));
    const std::vector<Sample> expected = {
        {0, host}, {size, host}, {2ULL * size, host}, {2ULL * size, 0}, {size, 0}, {0, 0},
    };
    return samples == expected ? 0 : 2;
}
