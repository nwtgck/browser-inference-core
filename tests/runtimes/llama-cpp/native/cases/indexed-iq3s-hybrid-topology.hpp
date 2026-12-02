#pragma once

namespace indexed_iq3s_hybrid_topology {

using indexed_iq3s_hybrid_cases::Fixture;
using indexed_iq3s_hybrid_cases::Guard;

static int gate_index(const Fixture & fixture, const ggml_cgraph & graph) {
    auto ** end = graph.nodes + graph.n_nodes;
    const auto gate = std::find(graph.nodes, end, fixture.projections[0].gate);
    BICORE_CHECK(gate != end);
    return int(gate - graph.nodes);
}

static void use_model_views(Fixture & fixture) {
    BICORE_CHECK(fixture.triplet_count == 1);
    auto * context = fixture.memory.get();
    auto * input_2d = fixture.place(ggml_new_tensor_2d(context, GGML_TYPE_F32, Fixture::k, fixture.tokens));
    fixture.input = ggml_reshape_3d(context, input_2d, Fixture::k, 1, fixture.tokens);
    BICORE_CHECK(fixture.input->op == GGML_OP_RESHAPE && fixture.input->view_src == input_2d);
    BICORE_CHECK(ggml_backend_view_init(fixture.input) == GGML_STATUS_SUCCESS);

    if (fixture.stride_ids == Fixture::experts) {
        auto * router = fixture.place(ggml_new_tensor_2d(context, GGML_TYPE_F32, Fixture::experts, fixture.tokens));
        fixture.ids = ggml_argsort_top_k(context, router, Fixture::used);
        BICORE_CHECK(fixture.ids->view_src && fixture.ids->view_src->op == GGML_OP_ARGSORT &&
                     fixture.ids->view_src->src[0] == router && fixture.ids->nb[1] == 512 * sizeof(int32_t) &&
                     ggml_nbytes(fixture.ids) ==
                         size_t((fixture.tokens - 1) * Fixture::experts + Fixture::used) * sizeof(int32_t));
        fixture.place(fixture.ids->view_src);
        BICORE_CHECK(ggml_backend_view_init(fixture.ids) == GGML_STATUS_SUCCESS);
    }
    auto & projected = fixture.projections[0];
    for (auto * projection : {projected.gate, projected.up}) {
        projection->src[1] = fixture.input;
        projection->src[2] = fixture.ids;
    }
    auto * complete = ggml_new_graph_custom(context, 64, false);
    ggml_build_forward_expand(complete, projected.dst);
    const int start = gate_index(fixture, *complete);
    BICORE_CHECK(start > 0 && start + 3 == complete->n_nodes && complete->nodes[start + 1] == projected.up &&
                 complete->nodes[start + 2] == projected.dst);
    // Earlier graph nodes provide already materialized activation and top-k IDs.
    fixture.slice = ggml_graph_view(complete, start, complete->n_nodes);
    fixture.graph = &fixture.slice;
}

static void model_views(int64_t tokens) {
    Fixture fixture(Guard::none);
    use_model_views(fixture);
    const auto before = pushes;
    fixture.ordinary(5);
    BICORE_CHECK(pushes == before + 3 && spontaneous_scopes.size() == 3);
    while (!spontaneous_scopes.empty()) {
        indexed_iq3s_hybrid_cases::complete_scope();
    }
    if (tokens != fixture.tokens) {
        fixture.rebuild_for_tokens(tokens);
        use_model_views(fixture);
    }
    fixture.hybrid();
    BICORE_CHECK(pushes == before + 3);
}

static void bank_ranges() {
    const auto before = pushes;
    Fixture fixture(Guard::none);
    use_model_views(fixture);
    const auto selected = [&] {
        webgpu_fusion_view_sources views(*fixture.graph);
        return webgpu_iq3s_prefill::plan(fixture.gpu.context, *fixture.graph, 0, views).has_value();
    };
    BICORE_CHECK(selected());

    auto & gate = fixture.storage[0].buffer;
    auto & up = fixture.storage[1].buffer;
    BICORE_CHECK(fixture.up_weight->buffer != fixture.gate_weight->buffer && up.Get() != gate.Get());
    const auto up_buffer = up;
    up = gate;
    BICORE_CHECK(!selected());
    fixture.ordinary(5);
    BICORE_CHECK(pushes == before && spontaneous_scopes.empty());
    up = up_buffer;

    // The ggml wrapper still reports the full bank. Only the physical GPUBuffer is short.
    const auto physical_size = up.Get()->logical_size;
    BICORE_CHECK(physical_size == Fixture::alignment + Fixture::weight_span);
    up.Get()->logical_size -= sizeof(uint32_t);
    BICORE_CHECK(!selected() && pushes == before);
    up.Get()->logical_size = physical_size;
    BICORE_CHECK(selected());
}

static void all() {
    model_views(128);
    model_views(90);
    bank_ranges();
}

} // namespace indexed_iq3s_hybrid_topology
