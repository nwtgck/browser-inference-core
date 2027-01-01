#include "stable-diffusion.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <stdexcept>

namespace {
template <class T> T & record(T * value) {
    if (!value)
        throw std::invalid_argument("null record storage");
    return *value;
}
} // namespace

extern "C" {
void bicore_ggml_backend_graph_copy(struct ggml_backend_graph_copy * out, ggml_backend_t backend,
                                    struct ggml_cgraph * graph) {
    record(out) = ggml_backend_graph_copy(backend, graph);
}
void bicore_ggml_backend_graph_copy_free(const struct ggml_backend_graph_copy * copy) {
    ggml_backend_graph_copy_free(record(copy));
}
float bicore_ggml_bf16_to_fp32(const ggml_bf16_t * value) {
    return ggml_bf16_to_fp32(record(value));
}
void bicore_ggml_fp32_to_bf16(ggml_bf16_t * out, float value) {
    record(out) = ggml_fp32_to_bf16(value);
}
void bicore_ggml_graph_plan(struct ggml_cplan * out, const struct ggml_cgraph * graph, int threads,
                            struct ggml_threadpool * pool) {
    record(out) = ggml_graph_plan(graph, threads, pool);
}
struct ggml_context * bicore_ggml_init(const struct ggml_init_params * params) {
    return ggml_init(record(params));
}
void bicore_ggml_tallocr_new(struct ggml_tallocr * out, ggml_backend_buffer_t buffer) {
    record(out) = ggml_tallocr_new(buffer);
}
void bicore_ggml_threadpool_params_default(struct ggml_threadpool_params * out, int threads) {
    record(out) = ggml_threadpool_params_default(threads);
}
struct gguf_context * bicore_gguf_init_from_buffer(const void * data, size_t size,
                                                   const struct gguf_init_params * params) {
    return gguf_init_from_buffer(data, size, record(params));
}
struct gguf_context * bicore_gguf_init_from_callback(gguf_reader_callback_t callback, void * data, size_t chunk,
                                                     uint64_t maximum, const struct gguf_init_params * params) {
    return gguf_init_from_callback(callback, data, chunk, maximum, record(params));
}
struct gguf_context * bicore_gguf_init_from_file(const char * path, const struct gguf_init_params * params) {
    return gguf_init_from_file(path, record(params));
}
}
