#pragma once

namespace dense_q4_swiglu_cases {

enum class Guard {
    ordinary,
    observed_projection,
    raw_view,
    final_view,
    live_alias,
    shape,
    subgroup_range,
    cold_raw_view,
    cold_shape_change,
    rejection,
    aligned_rejection
};

static void configure(transfer_cases::Backend & gpu, uint32_t subgroup, bool variable_subgroup = false) {
    auto & global = *gpu.context->global_ctx;
    auto & caps = global.capabilities;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = variable_subgroup ? 16 : subgroup;
    caps.max_subgroup_size = subgroup;
    caps.limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
    caps.limits.maxBufferSize = 256 * 1024 * 1024;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 128 * 1024 * 1024; };
    auto & arena = gpu.context->param_arena;
    arena.cleanup();
    arena.init(global.device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, 256);
}

static unsigned graph(transfer_cases::Backend & gpu, Guard guard, int64_t input_width, int64_t m,
                      unsigned warm_pipeline = 0) {
    const uint32_t subgroup = gpu.context->global_ctx->capabilities.max_subgroup_size;
    const int64_t k = guard == Guard::shape ? input_width - 256 : input_width;
    const bool live_alias = guard == Guard::live_alias;
    const auto weights = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(weights && memory);
    auto * w = weights.get();
    auto * ctx = memory.get();

    // A complete Q4_K block of nonzero prefix exercises the quantized rebase.
    auto * gate_storage = ggml_new_tensor_2d(w, GGML_TYPE_Q4_K, k, m + 1);
    const size_t prefix = ggml_type_size(GGML_TYPE_Q4_K);
    auto * gate_weight = ggml_view_2d(w, gate_storage, k, m, gate_storage->nb[1], prefix);
    auto * up_weight = ggml_new_tensor_2d(w, GGML_TYPE_Q4_K, k, m);
    auto * input = ggml_new_tensor_1d(w, GGML_TYPE_F32, live_alias ? m : k);
    const auto persistent =
        transfer_cases::Buffer(ggml_backend_alloc_ctx_tensors_from_buft(w, &gpu.type), ggml_backend_buffer_free);
    BICORE_CHECK(persistent);
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);

    auto * producer = ggml_dup(ctx, input);
    auto * x = live_alias ? ggml_view_1d(ctx, producer, k, 0) : producer;
    auto * gate = ggml_mul_mat(ctx, gate_weight, x);
    auto * up = ggml_mul_mat(ctx, up_weight, x);
    auto * y = ggml_swiglu_split(ctx, gate, up);
    auto * consumer = ggml_dup(ctx, y);
    ggml_set_output(consumer);
    if (guard == Guard::observed_projection) {
        ggml_set_output(gate);
    }
    auto * layout = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(layout, consumer);
    const int stop = ggml_graph_n_nodes(layout);
    const auto append_reader = [&](ggml_tensor * root) {
        auto * view = ggml_view_tensor(ctx, root);
        BICORE_CHECK(view->view_src == root && !view->src[0]);
        auto * observer = ggml_dup(ctx, view);
        ggml_set_output(observer);
        ggml_build_forward_expand(layout, observer);
    };
    if (guard == Guard::raw_view || guard == Guard::final_view) {
        append_reader(guard == Guard::raw_view ? gate : y);
    }

    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), layout));
    BICORE_CHECK(ggml_webgpu_tensor_buf(x).Get() == ggml_webgpu_tensor_buf(y).Get());
    const size_t x_begin = ggml_webgpu_tensor_offset(x);
    const size_t y_begin = ggml_webgpu_tensor_offset(y);
    BICORE_CHECK((x_begin < y_begin + ggml_nbytes(y) && y_begin < x_begin + ggml_nbytes(x)) == live_alias);

    const auto gate_node = std::find(layout->nodes, layout->nodes + stop, gate);
    BICORE_CHECK(gate_node != layout->nodes + stop);
    const int start = int(gate_node - layout->nodes);
    auto slice = ggml_graph_view(layout, start, stop);
    BICORE_CHECK(slice.n_nodes == 4 && slice.nodes[0] == gate && slice.nodes[1] == up && slice.nodes[2] == y);
    const auto append_late_reader = [&](ggml_tensor * root) {
        append_reader(root);
        // The slice still ends at consumer. The new reader has no src edge
        // to its raw storage root, so it does not change GGML use counts.
        const int indices[] = {0, 1, 2};
        const int outputs[] = {2};
        const ggml_op ops[] = {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU};
        BICORE_CHECK(ggml_graph_n_nodes(layout) > stop && slice.n_nodes == 4 &&
                     ggml_can_fuse_subgraph_ext(&slice, indices, 3, ops, outputs, 1) &&
                     webgpu_fusion_view_sources(slice).contains(root));
    };

    const auto run = [&](bool fused) {
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        const size_t expected = fused ? 2 : 4;
        BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.timestamp_pairs.size() == expected);
#endif
        const auto pipeline_at = [&](size_t index) -> const webgpu_bind_group_cache::slot & {
            const auto & dispatch = commands.dispatches[index];
            const auto & slots = gpu.context->bind_group_cache.slots;
            const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
                return entry.group && entry.group.Get()->id == dispatch.group;
            });
            BICORE_CHECK(slot != slots.end());
            return *slot;
        };
        const auto & first = pipeline_at(0);
        if (!fused) {
            BICORE_CHECK(first.pipeline.Get()->name.starts_with("mul_mat_vec_q4_K_f32_") &&
                         pipeline_at(1).pipeline.Get()->name.starts_with("mul_mat_vec_q4_K_f32_") &&
                         pipeline_at(2).pipeline.Get()->name == "glu_swiglu_f32_split");
            return 0u;
        }
        const auto & dispatch = commands.dispatches.front();
        const uint32_t rows_per_workgroup = subgroup == 16 ? 32 : 16;
        const bool aligned_header = input_width == 6656 && guard != Guard::aligned_rejection;
        const auto name =
            "dense_q4_swiglu_r4_sg" + std::to_string(subgroup) + (aligned_header ? "_aligned_header" : "");
        BICORE_CHECK(first.pipeline.Get()->name == name && dispatch.x == uint32_t(m) / rows_per_workgroup &&
                     dispatch.y == 1 && dispatch.z == 1);
        BICORE_CHECK(first.bindings.size() == 5);
        const ggml_tensor * tensors[] = {gate_weight, x, up_weight, y};
        uint32_t offsets[4] = {};
        for (size_t i = 0; i < std::size(tensors); ++i) {
            const auto * tensor = tensors[i];
            const auto & entry = first.bindings[i];
            BICORE_CHECK(entry.binding_index == i && entry.buffer.Get() == ggml_webgpu_tensor_buf(tensor).Get() &&
                         entry.offset == ggml_webgpu_tensor_align_offset(gpu.context, tensor) &&
                         entry.size == ggml_webgpu_tensor_binding_size(gpu.context, tensor));
            offsets[i] = ggml_webgpu_tensor_misalignment(gpu.context, tensor) / ggml_type_size(tensor->type);
        }
        const auto & uniform = first.bindings.back();
        BICORE_CHECK(uniform.binding_index == 4 && uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
        std::array<uint32_t, 20> params;
        std::memcpy(params.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(params));
        const uint32_t width = uint32_t(k);
        const uint32_t stride = width / 256;
        const uint32_t weight_blocks = stride * uint32_t(m);
        const std::array<uint32_t, 20> expected_params = {
            offsets[0],
            offsets[1],
            offsets[3],
            uint32_t(m),
            1,
            width,
            stride,
            width,
            weight_blocks,
            width,
            weight_blocks,
            width,
            1,
            1,
            1,
            1,
            offsets[2],
            0,
            0,
            0,
        };
        BICORE_CHECK(params == expected_params && offsets[0] == 1);
        return first.pipeline.Get()->id;
    };

    const auto before = pushes;
    unsigned pipeline = 0;
    if (guard == Guard::rejection) {
        webgpu_fusion_view_sources views(slice);
        BICORE_CHECK(!views.contains(x));
        on_wait_once = [&] { append_late_reader(x); };
        inject = WGPUErrorType_Validation;
        int consumed = 1;
        commands = {};
        BICORE_CHECK(!webgpu_dense_q4_swiglu::encode(gpu.context, slice, 0, views, consumed));
        BICORE_CHECK(commands.dispatches.empty() && consumed == 1 && views.contains(x));
        BICORE_CHECK(!on_wait_once && pushes == before + 3 && inject == WGPUErrorType_NoError);
        // The new reader observes an input, so the next eligible graph still
        // reaches the cached rejection.
        run(false);
        BICORE_CHECK(pushes == before + 3);
    } else if (guard == Guard::aligned_rejection) {
        inject = WGPUErrorType_Validation;
        pipeline = run(true);
        BICORE_CHECK(pushes == before + 6 && inject == WGPUErrorType_NoError);
        const auto created_after_cold = created;
        BICORE_CHECK(run(true) == pipeline && pushes == before + 6 && created == created_after_cold);
    } else if (guard == Guard::cold_raw_view) {
        on_wait_once = [&] { append_late_reader(gate); };
        run(false);
        BICORE_CHECK(!on_wait_once && pushes == before + 3);
        run(false);
        BICORE_CHECK(pushes == before + 3);
    } else if (guard == Guard::cold_shape_change) {
        webgpu_fusion_view_sources views(slice);
        on_wait_once = [&] {
            // The smaller shape fits the same buffers and is eligible on its own.
            const auto reshape = [](ggml_tensor * tensor, int64_t width, int64_t rows) {
                tensor->ne[0] = width;
                tensor->ne[1] = rows;
                tensor->nb[1] = ggml_row_size(tensor->type, width);
                tensor->nb[2] = tensor->nb[3] = tensor->nb[1] * rows;
            };
            for (auto * weight : {gate_weight, up_weight}) {
                reshape(weight, 2048, 10752);
            }
            reshape(x, 2048, 1);
            reshape(input, 2048, 1);
            for (auto * output : {gate, up, y, consumer}) {
                reshape(output, 10752, 1);
            }
            const auto replanned = webgpu_dense_q4_swiglu::plan(gpu.context, slice, 0, views);
            BICORE_CHECK(replanned && replanned->subgroup == subgroup && replanned->input_width == 2048);
        };
        int consumed = 1;
        commands = {};
        BICORE_CHECK(!webgpu_dense_q4_swiglu::encode(gpu.context, slice, 0, views, consumed));
        BICORE_CHECK(!on_wait_once && consumed == 1 && commands.dispatches.empty() && pushes == before + 3);
    } else {
        const bool fused = guard == Guard::ordinary || guard == Guard::final_view;
        pipeline = run(fused);
        const auto expected_pushes = before + (fused && !warm_pipeline ? 3 : 0);
        BICORE_CHECK(pushes == expected_pushes && (!warm_pipeline || pipeline == warm_pipeline));
        if (guard == Guard::ordinary) {
            const auto created_after_cold = created;
            BICORE_CHECK(run(true) == pipeline && pushes == expected_pushes && created == created_after_cold);
        }
    }
    BICORE_CHECK(futures.empty());
    return pipeline;
}

static void graph(uint32_t subgroup, Guard guard, int64_t input_width = 6656, int64_t m = 19968) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu, subgroup, guard == Guard::subgroup_range);
    graph(gpu, guard, input_width, m);
}

static void cache_lifecycle(uint32_t subgroup) {
    auto context = recording_context();
    auto & library = *context->shader_lib;
    const auto before = std::tuple{created, pushes, pops, waits};
    on_wait_once = [&] {
        const auto issuing = std::tuple{created, pushes, pops, waits};
        bool made = false;
        BICORE_CHECK(!library.get_dense_q4_swiglu_pipeline(subgroup, true, made).pipeline && !made);
        BICORE_CHECK((std::tuple{created, pushes, pops, waits} == issuing));
    };
    bool made = false;
    const auto ready = library.get_dense_q4_swiglu_pipeline(subgroup, true, made);
    BICORE_CHECK(ready.pipeline && made && !on_wait_once && futures.empty());
    BICORE_CHECK(
        (std::tuple{created, pushes, pops, waits} == std::tuple{std::get<0>(before) + 1, std::get<1>(before) + 3,
                                                                std::get<2>(before) + 3, std::get<3>(before) + 3}));

    auto cold = recording_context();
    const auto before_terminal = std::tuple{created, pushes, pops, waits};
    on_wait_once = [&] { cold->global_ctx->optional_device->control.lost.store(true); };
    bool aborted = false;
    try {
        (void)cold->shader_lib->get_dense_q4_swiglu_pipeline(subgroup, true, made);
    } catch (const std::runtime_error &) {
        aborted = true;
    }
    BICORE_CHECK(aborted && !on_wait_once && cold->global_ctx->optional_device->control.terminal && futures.empty());
    BICORE_CHECK((std::tuple{created, pushes, pops, waits} ==
                  std::tuple{std::get<0>(before_terminal) + 1, std::get<1>(before_terminal) + 3,
                             std::get<2>(before_terminal) + 3, std::get<3>(before_terminal) + 3}));
}

static void all() {
    for (const uint32_t subgroup : {16u, 32u}) {
        cache_lifecycle(subgroup);
        for (const bool long_first : {true, false}) {
            transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
            configure(gpu, subgroup);
            const auto [first_k, first_m] = long_first ? std::pair{6656, 19968} : std::pair{2048, 10752};
            const auto [second_k, second_m] = long_first ? std::pair{2048, 10752} : std::pair{6656, 19968};
            const auto first = graph(gpu, Guard::ordinary, first_k, first_m);
            const auto second = graph(gpu, Guard::ordinary, second_k, second_m);
            BICORE_CHECK(first != second);
            graph(gpu, Guard::ordinary, first_k, first_m, first);
        }
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        configure(gpu, subgroup);
        const auto stock = graph(gpu, Guard::aligned_rejection, 6656, 19968);
        graph(gpu, Guard::ordinary, 2048, 10752, stock);
    }
    for (const auto guard : {Guard::observed_projection, Guard::raw_view, Guard::final_view, Guard::live_alias,
                             Guard::shape, Guard::subgroup_range, Guard::cold_raw_view, Guard::cold_shape_change}) {
        graph(32, guard);
    }
    for (const auto guard : {Guard::shape, Guard::cold_raw_view, Guard::subgroup_range, Guard::rejection}) {
        graph(32, guard, 2048, 10752);
    }
}

} // namespace dense_q4_swiglu_cases
