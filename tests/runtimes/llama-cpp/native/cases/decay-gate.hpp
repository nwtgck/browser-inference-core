#pragma once

namespace decay_gate_cases {

enum class path { separate, reused, exposed, raw_reader, inactive, late_reader, rejected };

static void exercise(path mode, int64_t width = 32) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const transfer_cases::Memory weights(ggml_init({65536, nullptr, true}), ggml_free);
    const transfer_cases::Memory scratch(ggml_init({65536, nullptr, true}), ggml_free);
    auto * ctx = scratch.get();
    auto * packed = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 2 * width);
    auto * alpha = ggml_view_3d(weights.get(), packed, width, 1, 1, 2 * width * sizeof(float),
                                2 * width * sizeof(float), width * sizeof(float));
    auto * bias = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    auto * multiplier = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);

    auto * input = mode == path::reused ? ggml_dup(ctx, alpha) : alpha;
    auto * add = ggml_add(ctx, input, bias);
    auto * softplus = ggml_softplus(ctx, add);
    auto * gate = ggml_mul(ctx, softplus, multiplier);
    ggml_set_output(gate);
    if (mode == path::exposed) {
        ggml_set_output(add);
    }
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, gate);
    const int stop = graph->n_nodes;
    ggml_tensor * late = nullptr;
    if (mode == path::raw_reader) {
        auto * raw = ggml_view_tensor(ctx, softplus);
        BICORE_CHECK(!raw->src[0] && raw->view_src == softplus);
        ggml_build_forward_expand(graph, ggml_dup(ctx, raw));
    } else if (mode == path::late_reader) {
        late = ggml_dup(ctx, bias);
        ggml_build_forward_expand(graph, late);
    }

    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(ggml_gallocr_new(&gpu.type),
                                                                          ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));
    if (mode == path::reused) {
        BICORE_CHECK(ggml_webgpu_tensor_equal(input, gate));
    }
    if (mode == path::inactive) {
        gate->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    }
    if (mode == path::late_reader) {
        on_wait_once = [&] { late->src[0] = add; };
    } else if (mode == path::rejected) {
        inject = WGPUErrorType_Validation;
        on_wait_once = [&] { add->src[1] = multiplier; };
    }

    const int first = int(std::find(graph->nodes, graph->nodes + stop, add) - graph->nodes);
    BICORE_CHECK(stop - first == 3);
    auto slice = ggml_graph_view(graph, first, stop);
    commands = {};
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    BICORE_CHECK(!on_wait_once);

    const bool fused = mode == path::separate || mode == path::reused;
    const size_t count = fused ? 1 : mode == path::inactive ? 2 : 3;
    BICORE_CHECK(commands.dispatches.size() == count && commands.executed == count);
    const auto & bindings = gpu.context->bind_group_cache.slots.front().bindings;
    if (fused) {
        BICORE_CHECK(gpu.context->bind_group_cache.slots.front().pipeline.Get()->name == "decay_gate");
        BICORE_CHECK(bindings.size() == (mode == path::reused ? 4 : 5));
        const auto & uniform = bindings.back();
        std::array<uint32_t, 12> words;
        std::memcpy(words.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(words));
        BICORE_CHECK(words[0] == width && words[1] == (mode == path::reused ? 0 : width));
        BICORE_CHECK(words[2] == 0 && words[10] == 0 && words[11] == 0);
        const auto pipelines_before = created;
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == 1 && created == pipelines_before);
    } else if (mode == path::rejected) {
        // A scoped rejection may yield before the ordinary ADD falls back.
        BICORE_CHECK(bindings[1].buffer.Get() == ggml_webgpu_tensor_buf(multiplier).Get() &&
                     bindings[1].offset == ggml_webgpu_tensor_align_offset(gpu.context, multiplier));
    } else if (mode == path::late_reader) {
        // This graph still has its original use counts after the callback.
        // A cached pipeline must also preserve the ADD result.
        const auto pipelines_before = created;
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == 3 && created == pipelines_before);
    }
}

static void all() {
    exercise(path::separate);
    exercise(path::reused, 48);
    exercise(path::exposed);
    exercise(path::raw_reader);
    exercise(path::inactive);
    exercise(path::late_reader);
    exercise(path::rejected);
}

} // namespace decay_gate_cases
