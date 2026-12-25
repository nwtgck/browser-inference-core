#pragma once

namespace dense_q4_swiglu_cases {

enum class Guard {
    ordinary,
    reversed,
    different_input,
    halfword_weight_view,
    observed_projection,
    raw_view,
    final_view,
    live_alias,
    shape,
    rows_below,
    rows_above,
    precision,
    observer_prefix,
    cooperative_storage_limit,
    storage_binding_limit,
    physical_buffer_limit,
    subgroup_range,
    cold_raw_view,
    cold_input_change,
    cold_width_request_change,
    cold_shape_change,
    cold_cooperative_storage_limit,
    rejection,
    aligned_rejection,
    unmarked_verification,
    cold_direct_verification_reader
};

static void configure(transfer_cases::Backend & gpu, uint32_t subgroup, bool variable_subgroup = false) {
    auto & global = *gpu.context->global_ctx;
    auto & caps = global.capabilities;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = variable_subgroup ? 8 : subgroup;
    caps.max_subgroup_size = subgroup;
    caps.limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
    caps.limits.maxBufferSize = 256 * 1024 * 1024;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 128 * 1024 * 1024; };
    auto & arena = gpu.context->param_arena;
    arena.cleanup();
    arena.init(global.device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, 256);
}

static void configure_requested16(transfer_cases::Backend & gpu) {
    configure(gpu, 32, true);
    gpu.context->global_ctx->capabilities.subgroup_size_control_enabled = true;
}

static unsigned graph(transfer_cases::Backend & gpu, Guard guard, int64_t input_width, int64_t m,
                      unsigned warm_pipeline = 0, ggml_type weight_type = GGML_TYPE_Q4_K, uint32_t columns = 1) {
    const bool q2 = weight_type == GGML_TYPE_Q2_0;
    auto & caps = gpu.context->global_ctx->capabilities;
    const bool requested = !q2 && caps.subgroup_size_control_enabled;
    const uint32_t subgroup = requested ? 16 : caps.max_subgroup_size;
    const int64_t k = guard == Guard::shape ? input_width - 256 : input_width;
    const bool narrow_fixture = !q2 && input_width == 2048 && m == 512;
    if (guard == Guard::rows_below) {
        --m;
    }
    if (guard == Guard::rows_above) {
        ++m;
    }
    const bool cooperative = !q2 && k == 2048 && m == 512;
    const bool live_alias = guard == Guard::live_alias;
    const auto weights = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(weights && memory);
    auto * w = weights.get();
    auto * ctx = memory.get();

    // The Q2_0 candidate requires two complete blocks for a word-aligned view.
    const uint32_t prefix_blocks = q2 && guard != Guard::halfword_weight_view ? 2 : 1;
    const size_t prefix = ggml_type_size(weight_type) * prefix_blocks;
    auto * gate_storage = ggml_new_tensor_2d(w, weight_type, k, m + 1);
    auto * gate_weight = ggml_view_2d(w, gate_storage, k, m, gate_storage->nb[1], prefix);
    auto * up_weight = ggml_new_tensor_2d(w, weight_type, k, m);
    auto * input = ggml_new_tensor_2d(w, GGML_TYPE_F32, live_alias && !narrow_fixture ? m : k, columns);
    const auto persistent =
        transfer_cases::Buffer(ggml_backend_alloc_ctx_tensors_from_buft(w, &gpu.type), ggml_backend_buffer_free);
    BICORE_CHECK(persistent);
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);

    auto * producer = ggml_dup(ctx, input);
    auto * x = live_alias && !narrow_fixture ? ggml_view_1d(ctx, producer, k, 0) : producer;
    if (narrow_fixture) {
        // Keep a disjoint input allocation to exercise admission independently of allocator reuse.
        ggml_set_output(x);
    }
    auto * gate = ggml_mul_mat(ctx, gate_weight, x);
    auto * up = ggml_mul_mat(ctx, up_weight, guard == Guard::different_input ? input : x);
    if (guard == Guard::precision) {
        ggml_prec_set_acc(gate, GGML_PREC_F32);
    }
    auto * y = ggml_swiglu_split(ctx, gate, up);
    if (columns == 4 && guard != Guard::unmarked_verification) {
        webgpu_qwen4_verification::mark_shared_swiglu(*y);
    }
    auto * consumer = ggml_dup(ctx, y);
    ggml_set_output(consumer);
    if (guard == Guard::observed_projection) {
        ggml_set_output(gate);
    }
    auto * layout = ggml_new_graph_custom(ctx, 32, false);
    const bool reversed = guard == Guard::reversed;
    if (reversed) {
        // Schedule the weight view before either projection to keep the slice contiguous.
        ggml_build_forward_expand(layout, gate_weight);
        layout->order = GGML_CGRAPH_EVAL_ORDER_RIGHT_TO_LEFT;
    }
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

    using split_glu_cases::Preserve;
    const bool late_reader = guard == Guard::cold_raw_view || guard == Guard::cold_direct_verification_reader;
    split_glu_cases::allocate(allocator.get(), layout, gate, up,
                              live_alias    ? Preserve::both
                              : late_reader ? Preserve::gate
                                            : Preserve::none);
    BICORE_CHECK(ggml_webgpu_tensor_buf(x).Get() == ggml_webgpu_tensor_buf(y).Get());
    if (narrow_fixture && live_alias) {
        // The smaller output fits in the activation allocation. Reuse that
        // range explicitly to exercise refusal before encoding.
        y->data = x->data;
    }
    const size_t x_begin = ggml_webgpu_tensor_offset(x);
    const size_t y_begin = ggml_webgpu_tensor_offset(y);
    BICORE_CHECK((x_begin < y_begin + ggml_nbytes(y) && y_begin < x_begin + ggml_nbytes(x)) == live_alias);

    auto * first_projection = reversed ? up : gate;
    auto * second_projection = reversed ? gate : up;
    const auto first_node = std::find(layout->nodes, layout->nodes + stop, first_projection);
    BICORE_CHECK(first_node != layout->nodes + stop);
    const int start = int(first_node - layout->nodes);
    auto slice = ggml_graph_view(layout, start, stop);
    BICORE_CHECK(slice.n_nodes == 4 && slice.nodes[0] == first_projection && slice.nodes[1] == second_projection &&
                 slice.nodes[2] == y);
    if ((q2 || cooperative || (weight_type == GGML_TYPE_Q4_K && input_width == 2048 && m == 7680)) &&
        guard == Guard::ordinary) {
        using webgpu_dense_q4_swiglu::match;
        BICORE_CHECK(match(slice, 0));
        auto truncated = ggml_graph_view(layout, start, start + 2);
        BICORE_CHECK(!match(truncated, 0));
        auto * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        auto * scaled_gate = ggml_mul_mat_ext(ctx, gate_weight, x, scale, scale);
        // Exercise each edge independently while checking the actual matcher.
        for (const int source_slot : {2, 3}) {
            gate->src[source_slot] = scaled_gate->src[source_slot];
            BICORE_CHECK(!match(slice, 0));
            gate->src[source_slot] = nullptr;
        }
        auto * other_type = ggml_new_tensor_2d(ctx, q2 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0, k, m);
        up->src[0] = other_type;
        BICORE_CHECK(!match(slice, 0));
        up->src[0] = up_weight;
        BICORE_CHECK(match(slice, 0));
    }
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

    if (requested) {
        for (auto * projection : {gate, up}) {
            const auto ordinary =
                ggml_webgpu_mat_context(gpu.context, projection->src[0], projection->src[1], projection);
            const auto key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(ordinary, false, false);
            BICORE_CHECK(!key.use_mmvq && key.num_cols == 1 && key.workgroup_size == 128 && key.subgroup_size == 0 &&
                         key.requested_subgroup_size == 16);
        }
    }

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
        const uint32_t rows_per_workgroup = cooperative ? 4 : (subgroup == 16 ? 32 : 16);
        const uint32_t workgroups = uint32_t(m) / rows_per_workgroup;
        if (!fused) {
            const std::string prefix = q2 ? "mul_mat_vec_q2_0_f32_" : "mul_mat_vec_q4_K_f32_";
            BICORE_CHECK(first.pipeline.Get()->name.starts_with(prefix) &&
                         pipeline_at(1).pipeline.Get()->name.starts_with(prefix));
            split_glu_cases::check(gpu.context, pipeline_at(2), y, true);
            if (requested) {
                const auto expected = "mul_mat_vec_q4_K_f32_requested16_independent_sg16_wg128";
                for (size_t i = 0; i < 2; ++i) {
                    const auto & ordinary = commands.dispatches[i];
                    BICORE_CHECK(pipeline_at(i).pipeline.Get()->name == expected && ordinary.x == workgroups &&
                                 ordinary.y == 1 && ordinary.z == 1);
                }
            }
            if (guard == Guard::cold_input_change) {
                BICORE_CHECK(first.bindings[1].buffer.Get() == ggml_webgpu_tensor_buf(input).Get() &&
                             first.bindings[1].buffer.Get() != ggml_webgpu_tensor_buf(x).Get() &&
                             first.bindings[1].offset == ggml_webgpu_tensor_align_offset(gpu.context, input));
            }
            if (q2 && (guard == Guard::different_input || guard == Guard::observed_projection ||
                       guard == Guard::halfword_weight_view)) {
                const auto independent = prefix + "independent_sg" + std::to_string(subgroup) + "_wg128";
                for (size_t i = 0; i < 2; ++i) {
                    const auto & ordinary = commands.dispatches[i];
                    BICORE_CHECK(pipeline_at(i).pipeline.Get()->name == independent && ordinary.x == workgroups &&
                                 ordinary.y == 1 && ordinary.z == 1);
                }
            }
            return 0u;
        }
        const auto & dispatch = commands.dispatches.front();
        const bool aligned_header = !q2 && input_width == 6656 && guard != Guard::aligned_rejection;
        const std::string prefix = q2 ? "dense_q2_swiglu_r4_sg" : "dense_q4_swiglu_r4_sg";
        const auto name = prefix + std::to_string(subgroup) + (cooperative ? "_cooperative" : "") +
                          (columns == 4 ? "_cols4" : "") + (requested ? "_requested16" : "") +
                          (aligned_header ? "_aligned_header" : "");
        const auto & code = first.pipeline.Get()->code;
        BICORE_CHECK((code.find("@subgroup_size(16)") != std::string::npos) == requested);
        BICORE_CHECK(first.pipeline.Get()->name == name && dispatch.x == workgroups && dispatch.y == 1 &&
                     dispatch.z == 1);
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
        const uint32_t stride = width / ggml_blck_size(weight_type);
        const uint32_t weight_blocks = stride * uint32_t(m);
        const std::array<uint32_t, 20> expected_params = {
            offsets[0],
            offsets[1],
            offsets[3],
            uint32_t(m),
            columns,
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
        BICORE_CHECK(params == expected_params && offsets[0] == prefix_blocks);
        return first.pipeline.Get()->id;
    };

    const auto before = pushes;
    unsigned pipeline = 0;
    if (guard == Guard::observer_prefix) {
        // The scheduler submits graph prefixes ending at an output requested by
        // its evaluation callback. Both slices must keep their ordinary nodes.
        auto observed = ggml_graph_view(layout, start, start + 1);
        auto remainder = ggml_graph_view(layout, start + 1, stop);
        for (auto * range : {&observed, &remainder}) {
            commands = {};
            BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, range) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(&gpu.backend);
            BICORE_CHECK(commands.dispatches.size() == static_cast<size_t>(range->n_nodes));
            BICORE_CHECK(commands.executed == commands.dispatches.size());
        }
        BICORE_CHECK(pushes == before);
    } else if (guard == Guard::cooperative_storage_limit || guard == Guard::cold_cooperative_storage_limit) {
        auto & limit = caps.limits.maxComputeWorkgroupStorageSize;
        const auto saved = limit;
        const auto needed = webgpu_dense_q4_swiglu::cooperative_shared_bytes * columns;
        const auto too_small = [&] { limit = needed - 1; };
        if (guard == Guard::cold_cooperative_storage_limit) {
            on_wait_once = too_small;
        } else {
            too_small();
        }
        run(false);
        const auto expected = before + (guard == Guard::cold_cooperative_storage_limit ? 3 : 0);
        BICORE_CHECK(!on_wait_once && pushes == expected);
        limit = needed;
        pipeline = run(true);
        BICORE_CHECK(pipeline && pushes == before + 3);
        limit = saved;
    } else if (guard == Guard::storage_binding_limit || guard == Guard::physical_buffer_limit) {
        // Test refusal before dispatch; restoring the real limit makes the
        // same graph eligible without disturbing the optional cache.
        auto & limits = gpu.context->global_ctx->capabilities.limits;
        const auto original_limit = limits.maxStorageBufferBindingSize;
        auto buffer = ggml_webgpu_tensor_buf(gate_weight);
        const auto original_override = buffer.Get()->logical_size;
        const auto original_size = buffer.GetSize();
        const auto binding_offset = ggml_webgpu_tensor_align_offset(gpu.context, gate_weight);
        const auto binding_size = ggml_webgpu_tensor_binding_size(gpu.context, gate_weight);
        BICORE_CHECK(binding_size > 4 && binding_offset + binding_size <= original_size);
        if (guard == Guard::storage_binding_limit) {
            limits.maxStorageBufferBindingSize = binding_size - 4;
        } else {
            buffer.Get()->logical_size = binding_offset + binding_size - 4;
        }
        webgpu_fusion_view_sources views(slice);
        const auto previous_created = created;
        int consumed = 1;
        bool made = false;
        commands = {};
        BICORE_CHECK(!webgpu_dense_q4_swiglu::encode(gpu.context, slice, 0, views, consumed, made) && !made);
        BICORE_CHECK(commands.dispatches.empty() && consumed == 1 && pushes == before && created == previous_created);
        limits.maxStorageBufferBindingSize = original_limit;
        buffer.Get()->logical_size = original_override;
        pipeline = run(true);
        BICORE_CHECK(pipeline && pushes == before + 3);
    } else if (guard == Guard::rejection) {
        webgpu_fusion_view_sources views(slice);
        BICORE_CHECK(!views.contains(x));
        on_wait_once = [&] { append_late_reader(x); };
        inject = WGPUErrorType_Validation;
        int consumed = 1;
        bool made = false;
        commands = {};
        BICORE_CHECK(!webgpu_dense_q4_swiglu::encode(gpu.context, slice, 0, views, consumed, made) && made);
        BICORE_CHECK(commands.dispatches.empty() && consumed == 1 && views.contains(x));
        BICORE_CHECK(!on_wait_once && pushes == before + 3 && inject == WGPUErrorType_NoError);
        // The new reader observes an input, so the next eligible graph still
        // reaches the cached fusion rejection. The ordinary requested pipeline has its own first attempt.
        run(false);
        const auto after_fallback = before + (requested ? 6 : 3);
        BICORE_CHECK(pushes == after_fallback);
        if (requested) {
            run(false);
            BICORE_CHECK(pushes == after_fallback);
        }
    } else if (guard == Guard::aligned_rejection) {
        inject = WGPUErrorType_Validation;
        pipeline = run(true);
        BICORE_CHECK(pushes == before + 6 && inject == WGPUErrorType_NoError);
        const auto created_after_cold = created;
        BICORE_CHECK(run(true) == pipeline && pushes == before + 6 && created == created_after_cold);
    } else if (guard == Guard::cold_direct_verification_reader) {
        // Keep the original use count while a visited node switches to the projection.
        on_wait_once = [&] { consumer->src[0] = gate; };
        run(false);
        BICORE_CHECK(!on_wait_once && pushes == before + 3);
        run(false);
        BICORE_CHECK(pushes == before + 3);
    } else if (guard == Guard::cold_raw_view) {
        on_wait_once = [&] { append_late_reader(gate); };
        run(false);
        BICORE_CHECK(!on_wait_once && pushes == before + 3);
        run(false);
        BICORE_CHECK(pushes == before + 3);
    } else if (guard == Guard::cold_input_change) {
        BICORE_CHECK(requested && !reversed);
        on_wait_once = [&] { gate->src[1] = input; };
        inject = WGPUErrorType_Validation;
        run(false);
        BICORE_CHECK(!on_wait_once && gate->src[1] == input && pushes == before + 6);
        run(false);
        BICORE_CHECK(pushes == before + 6);
    } else if (guard == Guard::cold_width_request_change) {
        BICORE_CHECK(requested);
        webgpu_fusion_view_sources views(slice);
        on_wait_once = [&] {
            caps.min_subgroup_size = caps.max_subgroup_size = 16;
            caps.subgroup_size_control_enabled = false;
            const auto replanned = webgpu_dense_q4_swiglu::plan(gpu.context, slice, 0, views);
            BICORE_CHECK(replanned && replanned->subgroup == subgroup && !replanned->requested_subgroup);
        };
        int consumed = 1;
        bool made = false;
        commands = {};
        BICORE_CHECK(!webgpu_dense_q4_swiglu::encode(gpu.context, slice, 0, views, consumed, made) && made);
        BICORE_CHECK(!on_wait_once && consumed == 1 && commands.dispatches.empty() && pushes == before + 3);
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
        bool made = false;
        commands = {};
        BICORE_CHECK(!webgpu_dense_q4_swiglu::encode(gpu.context, slice, 0, views, consumed, made) && made);
        BICORE_CHECK(!on_wait_once && consumed == 1 && commands.dispatches.empty() && pushes == before + 3);
    } else {
        const bool fused = guard == Guard::ordinary || guard == Guard::reversed || guard == Guard::final_view;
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

static void graph(uint32_t subgroup, Guard guard, int64_t input_width = 6656, int64_t m = 19968,
                  ggml_type weight_type = GGML_TYPE_Q4_K) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu, subgroup, guard == Guard::subgroup_range);
    graph(gpu, guard, input_width, m, 0, weight_type);
}

static void cache_lifecycle(uint32_t subgroup, bool q2 = false, bool requested = false) {
    const auto get_pipeline = [&](ggml_webgpu_shader_lib & library, bool & made) {
        return q2 ? library.get_dense_q2_swiglu_pipeline(subgroup, made)
                  : library.get_dense_q4_swiglu_pipeline(subgroup, requested, true, made);
    };
    auto context = recording_context();
    auto & library = *context->shader_lib;
    const auto before = std::tuple{created, pushes, pops, waits};
    on_wait_once = [&] {
        const auto issuing = std::tuple{created, pushes, pops, waits};
        bool made = false;
        BICORE_CHECK(!get_pipeline(library, made).pipeline && !made);
        BICORE_CHECK((std::tuple{created, pushes, pops, waits} == issuing));
    };
    bool made = false;
    const auto ready = get_pipeline(library, made);
    BICORE_CHECK(ready.pipeline && made && !on_wait_once && futures.empty());
    BICORE_CHECK(
        (std::tuple{created, pushes, pops, waits} == std::tuple{std::get<0>(before) + 1, std::get<1>(before) + 3,
                                                                std::get<2>(before) + 3, std::get<3>(before) + 3}));

    auto cold = recording_context();
    const auto before_terminal = std::tuple{created, pushes, pops, waits};
    on_wait_once = [&] { cold->global_ctx->optional_device->control.lost.store(true); };
    bool aborted = false;
    try {
        (void)get_pipeline(*cold->shader_lib, made);
    } catch (const std::runtime_error &) {
        aborted = true;
    }
    BICORE_CHECK(aborted && !on_wait_once && cold->global_ctx->optional_device->control.terminal && futures.empty());
    BICORE_CHECK((std::tuple{created, pushes, pops, waits} ==
                  std::tuple{std::get<0>(before_terminal) + 1, std::get<1>(before_terminal) + 3,
                             std::get<2>(before_terminal) + 3, std::get<3>(before_terminal) + 3}));
}

static void q2_q4_cache_isolation(uint32_t subgroup) {
    auto context = recording_context();
    auto & library = *context->shader_lib;
    const std::string q4_name = "dense_q4_swiglu_r4_sg" + std::to_string(subgroup);
    const auto before = pushes;
    bool made = false;
    inject = WGPUErrorType_Validation;
    BICORE_CHECK(!library.get_dense_q2_swiglu_pipeline(subgroup, made).pipeline && made);
    BICORE_CHECK(pushes == before + 3 && inject == WGPUErrorType_NoError);
    made = false;
    BICORE_CHECK(!library.get_dense_q2_swiglu_pipeline(subgroup, made).pipeline && !made && pushes == before + 3);
    const auto q4_aligned = library.get_dense_q4_swiglu_pipeline(subgroup, false, true, made);
    BICORE_CHECK(q4_aligned.pipeline && made && q4_aligned.pipeline.Get()->name == q4_name + "_aligned_header");
    made = false;
    const auto q4_canonical = library.get_dense_q4_swiglu_pipeline(subgroup, false, false, made);
    BICORE_CHECK(q4_canonical.pipeline && made && q4_canonical.pipeline.Get()->name == q4_name);
    const uint32_t other_subgroup = subgroup == 16 ? 32 : 16;
    made = false;
    const auto q2_other = library.get_dense_q2_swiglu_pipeline(other_subgroup, made);
    BICORE_CHECK(q2_other.pipeline && made &&
                 q2_other.pipeline.Get()->name == "dense_q2_swiglu_r4_sg" + std::to_string(other_subgroup));

    auto reverse = recording_context();
    auto & reverse_library = *reverse->shader_lib;
    made = false;
    inject = WGPUErrorType_Validation;
    const auto q4_fallback = reverse_library.get_dense_q4_swiglu_pipeline(subgroup, false, true, made);
    BICORE_CHECK(q4_fallback.pipeline && made && q4_fallback.pipeline.Get()->name == q4_name);
    BICORE_CHECK(inject == WGPUErrorType_NoError);
    made = false;
    const auto q2 = reverse_library.get_dense_q2_swiglu_pipeline(subgroup, made);
    BICORE_CHECK(q2.pipeline && made && q2.pipeline.Get()->name == "dense_q2_swiglu_r4_sg" + std::to_string(subgroup));
    made = false;
    const auto q4_warm = reverse_library.get_dense_q4_swiglu_pipeline(subgroup, false, true, made);
    BICORE_CHECK(q4_warm.pipeline.Get() == q4_fallback.pipeline.Get() && !made && futures.empty());
}

static void requested_cache_isolation() {
    auto context = recording_context();
    auto & library = *context->shader_lib;
    bool made = false;
    const auto before = pushes;
    const auto fixed_standard = library.get_dense_q4_swiglu_pipeline(16, false, false, made);
    BICORE_CHECK(fixed_standard.pipeline && made);
    const auto fixed_aligned = library.get_dense_q4_swiglu_pipeline(16, false, true, made);
    BICORE_CHECK(fixed_aligned.pipeline && made && fixed_aligned.pipeline.Get() != fixed_standard.pipeline.Get());
    const auto requested_standard = library.get_dense_q4_swiglu_pipeline(16, true, false, made);
    BICORE_CHECK(requested_standard.pipeline && made &&
                 requested_standard.pipeline.Get()->name == "dense_q4_swiglu_r4_sg16_requested16");
    const auto requested_aligned = library.get_dense_q4_swiglu_pipeline(16, true, true, made);
    BICORE_CHECK(requested_aligned.pipeline && made &&
                 requested_aligned.pipeline.Get()->name == "dense_q4_swiglu_r4_sg16_requested16_aligned_header");
    BICORE_CHECK(pushes == before + 12);
    BICORE_CHECK(library.get_dense_q4_swiglu_pipeline(16, true, true, made).pipeline.Get() ==
                     requested_aligned.pipeline.Get() &&
                 !made);
    BICORE_CHECK(library.get_dense_q4_swiglu_pipeline(16, false, false, made).pipeline.Get() ==
                     fixed_standard.pipeline.Get() &&
                 !made && pushes == before + 12);

    auto rejected = recording_context();
    auto & rejected_library = *rejected->shader_lib;
    inject = WGPUErrorType_Validation;
    BICORE_CHECK(!rejected_library.get_dense_q4_swiglu_pipeline(16, true, false, made).pipeline && made);
    BICORE_CHECK(inject == WGPUErrorType_NoError && pushes == before + 15);
    inject = WGPUErrorType_Validation;
    BICORE_CHECK(!rejected_library.get_dense_q4_swiglu_pipeline(16, true, true, made).pipeline && made);
    BICORE_CHECK(inject == WGPUErrorType_NoError && pushes == before + 18);
    // Both requested entries were refused, even when the equivalent fixed entries exist.
    BICORE_CHECK(rejected_library.get_dense_q4_swiglu_pipeline(16, false, false, made).pipeline && made);
    BICORE_CHECK(rejected_library.get_dense_q4_swiglu_pipeline(16, false, true, made).pipeline && made);
    BICORE_CHECK(!rejected_library.get_dense_q4_swiglu_pipeline(16, true, true, made).pipeline && !made &&
                 pushes == before + 24 && futures.empty());
}

static void requested_graphs() {
    {
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        configure_requested16(gpu);
        const auto short_pipeline = graph(gpu, Guard::ordinary, 2048, 7680);
        BICORE_CHECK(short_pipeline && graph(gpu, Guard::ordinary, 2048, 10752, short_pipeline) == short_pipeline);
        BICORE_CHECK(graph(gpu, Guard::ordinary, 6656, 19968) != short_pipeline);
    }
    {
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        configure_requested16(gpu);
        const auto fallback = graph(gpu, Guard::aligned_rejection, 6656, 19968);
        BICORE_CHECK(fallback && graph(gpu, Guard::ordinary, 2048, 7680, fallback) == fallback);
    }
    {
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        configure_requested16(gpu);
        graph(gpu, Guard::rejection, 2048, 7680);
    }
    {
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        configure_requested16(gpu);
        graph(gpu, Guard::cold_input_change, 2048, 7680);
    }
    {
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        configure_requested16(gpu);
        graph(gpu, Guard::cold_width_request_change, 2048, 7680);
        graph(gpu, Guard::ordinary, 2048, 7680);
    }
    {
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        configure_requested16(gpu);
        graph(gpu, Guard::subgroup_range, 5120, 17408, 0, GGML_TYPE_Q2_0);
    }
}

static void all() {
    cache_lifecycle(16, false, true);
    requested_cache_isolation();
    requested_graphs();
    for (const uint32_t subgroup : {16u, 32u}) {
        {
            transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
            configure(gpu, subgroup);
            const auto ordinary = graph(gpu, Guard::ordinary, 2048, 512);
            graph(gpu, Guard::unmarked_verification, 2048, 512, 0, GGML_TYPE_Q4_K, 4);
            const auto verification = graph(gpu, Guard::ordinary, 2048, 512, 0, GGML_TYPE_Q4_K, 4);
            BICORE_CHECK(ordinary && verification && ordinary != verification);
            graph(gpu, Guard::ordinary, 2048, 512, verification, GGML_TYPE_Q4_K, 4);
            graph(gpu, Guard::ordinary, 2048, 512, ordinary);
        }
        {
            transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
            configure(gpu, subgroup);
            graph(gpu, Guard::cold_cooperative_storage_limit, 2048, 512, 0, GGML_TYPE_Q4_K, 4);
        }
        {
            transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
            configure(gpu, subgroup);
            graph(gpu, Guard::cold_direct_verification_reader, 2048, 512, 0, GGML_TYPE_Q4_K, 4);
        }
        {
            transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
            configure(gpu, subgroup);
            const auto cooperative = graph(gpu, Guard::ordinary, 2048, 512);
            const auto independent = graph(gpu, Guard::ordinary, 2048, 7680);
            BICORE_CHECK(cooperative && independent && cooperative != independent);
            graph(gpu, Guard::ordinary, 2048, 512, cooperative);
            graph(gpu, Guard::ordinary, 2048, 7680, independent);
        }
        for (const auto guard :
             {Guard::reversed, Guard::different_input, Guard::observed_projection, Guard::raw_view, Guard::live_alias,
              Guard::shape, Guard::rows_below, Guard::rows_above, Guard::precision, Guard::observer_prefix,
              Guard::subgroup_range, Guard::cooperative_storage_limit, Guard::cold_cooperative_storage_limit,
              Guard::cold_raw_view, Guard::rejection}) {
            graph(subgroup, guard, 2048, 512);
        }
        cache_lifecycle(subgroup);
        cache_lifecycle(subgroup, true);
        q2_q4_cache_isolation(subgroup);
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
    // The 2048/7680 shape uses the same ordinary Q4_K pipeline cache key
    // as 2048/10752. Exercise both creation orders with independent graphs.
    for (const uint32_t subgroup : {16u, 32u}) {
        for (const bool short_first : {false, true}) {
            transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
            configure(gpu, subgroup);
            const int64_t first_m = short_first ? 7680 : 10752;
            const int64_t second_m = short_first ? 10752 : 7680;
            const auto first = graph(gpu, Guard::ordinary, 2048, first_m);
            BICORE_CHECK(first && graph(gpu, Guard::ordinary, 2048, second_m, first) == first);
            BICORE_CHECK(graph(gpu, Guard::ordinary, 2048, first_m, first) == first);
        }
        graph(subgroup, Guard::reversed, 2048, 7680);
        graph(subgroup, Guard::final_view, 2048, 7680);
    }
    for (const auto guard :
         {Guard::different_input, Guard::observed_projection, Guard::raw_view, Guard::live_alias, Guard::shape,
          Guard::rows_below, Guard::rows_above, Guard::subgroup_range, Guard::storage_binding_limit,
          Guard::physical_buffer_limit, Guard::cold_raw_view, Guard::rejection}) {
        graph(32, guard, 2048, 7680);
    }
    graph(16, Guard::ordinary, 5120, 17408, GGML_TYPE_Q2_0);
    for (const auto guard : {Guard::ordinary, Guard::reversed, Guard::different_input, Guard::halfword_weight_view,
                             Guard::observed_projection, Guard::raw_view, Guard::final_view, Guard::live_alias,
                             Guard::shape, Guard::subgroup_range, Guard::cold_raw_view, Guard::rejection}) {
        graph(32, guard, 5120, 17408, GGML_TYPE_Q2_0);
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
