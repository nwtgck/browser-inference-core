#include "support/check.hpp"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <cstdio>
#include <memory>
#include <string_view>
#include <vector>

static void check_unused_leaf(ggml_type type, bool multiple_buffers, std::string_view reuse) {
    auto * cpu_type = ggml_backend_cpu_buffer_type();
    // Distinct types make gallocr allocate two independent buffers.
    auto unused_type = *cpu_type;
    ggml_backend_buffer_type_t types[] = {cpu_type, &unused_type};
    const auto allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(
        ggml_gallocr_new_n(types, multiple_buffers ? 2 : 1), ggml_gallocr_free);
    BICORE_CHECK(allocator);
    const int unused_id = multiple_buffers ? 1 : 0;

    auto allocate = [&](int64_t elements, bool preallocated, bool needs_reserve, bool measure_only = false) {
        constexpr int graph_size = 16;
        const size_t metadata = 3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false);
        const auto ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
            ggml_init({.mem_size = metadata, .mem_buffer = nullptr, .no_alloc = true}), ggml_free);
        BICORE_CHECK(ctx);

        auto * graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
        auto * unused = ggml_new_tensor_1d(ctx.get(), type, elements);
        auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64);
        auto * output = ggml_scale(ctx.get(), input, 2.0f);
        std::vector<uint8_t> external(preallocated ? ggml_nbytes(unused) : 0);
        if (preallocated) {
            unused->data = external.data();
        }
        ggml_set_input(unused);
        ggml_set_input(input);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, unused);
        ggml_build_forward_expand(graph, output);
        BICORE_CHECK(graph->n_nodes == 1 && graph->nodes[0] == output && output->src[0] == input);
        BICORE_CHECK(graph->n_leafs == 2 && graph->leafs[0] == unused && graph->leafs[1] == input);

        const size_t before = ggml_gallocr_get_buffer_size(allocator.get(), unused_id);
        const size_t main_before = ggml_gallocr_get_buffer_size(allocator.get(), 0);
        const int node_ids[] = {0};
        const int leaf_ids[] = {unused_id, 0};
        if (measure_only) {
            size_t sizes[2] = {};
            ggml_gallocr_reserve_n_size(allocator.get(), graph, node_ids, leaf_ids, sizes);
            BICORE_CHECK(sizes[unused_id] > before);
            BICORE_CHECK(!unused->data && !input->data && !output->data);
            BICORE_CHECK(ggml_gallocr_get_buffer_size(allocator.get(), unused_id) <= before);
        }
        const bool allocated = ggml_gallocr_alloc_graph(allocator.get(), graph);
        if (multiple_buffers && needs_reserve) {
            BICORE_CHECK(!allocated);
            BICORE_CHECK(!output->data && !input->data && (preallocated || !unused->data));
            BICORE_CHECK(ggml_gallocr_reserve_n(allocator.get(), graph, node_ids, leaf_ids));
            BICORE_CHECK(ggml_gallocr_alloc_graph(allocator.get(), graph));
        } else {
            BICORE_CHECK(allocated);
        }

        BICORE_CHECK(output->buffer && ggml_backend_buffer_get_type(output->buffer) == cpu_type);
        BICORE_CHECK(input->buffer && ggml_backend_buffer_get_type(input->buffer) == cpu_type);
        const size_t after = ggml_gallocr_get_buffer_size(allocator.get(), unused_id);
        if (multiple_buffers && main_before != 0) {
            BICORE_CHECK(ggml_gallocr_get_buffer_size(allocator.get(), 0) == main_before);
        }
        if (preallocated) {
            BICORE_CHECK(unused->data == external.data() && !unused->buffer);
        } else {
            BICORE_CHECK(unused->data && unused->buffer &&
                         ggml_backend_buffer_get_type(unused->buffer) == types[unused_id]);
            BICORE_CHECK(after >= ggml_nbytes(unused));
            BICORE_CHECK(!needs_reserve || after > before);
        }
        BICORE_CHECK(needs_reserve || after == before);
    };

    if (reuse == "size-initial" || reuse == "size-growth") {
        if (reuse == "size-growth") {
            allocate(64, false, true);
        }
        allocate(4096, false, true, true);
        allocate(4096, false, false);
    } else if (reuse == "preallocated") {
        allocate(4096, true, true);
        allocate(4096, false, true);
        allocate(16384, true, false);
        allocate(4096, false, false);
    } else {
        allocate(64, false, true);
        allocate(32, false, false);
        allocate(4096, false, true);
        allocate(4096, false, false);
        allocate(8192, false, true);
    }
}

int main(int argc, char ** argv) {
    try {
        BICORE_CHECK(argc == 3);
        const std::string_view buffers = argv[1];
        const std::string_view reuse = argv[2];
        BICORE_CHECK(buffers == "single" || buffers == "multiple");
        BICORE_CHECK(reuse == "grow" || reuse == "preallocated" || reuse == "size-initial" || reuse == "size-growth");
        for (const auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            check_unused_leaf(type, buffers == "multiple", reuse);
        }
        std::printf("PASS unused leaf (%s, %s)\n", argv[1], argv[2]);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
