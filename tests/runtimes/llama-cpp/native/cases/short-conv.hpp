#pragma once

namespace short_conv_cases {
enum class Guard { ordinary, observed_convolution, dynamic_filter, observed_state_source, raw_convolution, raw_output };

static void graph(int64_t channels, int64_t width, bool natural, Guard guard) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    const int64_t past_width = width - 1;
    auto * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, past_width * channels, 4);
    auto * slot = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto * activation = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, 1);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, channels);
    for (auto * tensor : {state, slot, activation, weights})
        ggml_set_input(tensor);
    auto * snapshot = ggml_reshape_3d(ctx, ggml_get_rows(ctx, state, slot), past_width, channels, 1);
    auto * current = ggml_dup(ctx, activation);
    auto * history = ggml_concat(ctx, snapshot, ggml_transpose(ctx, ggml_reshape_3d(ctx, current, channels, 1, 1)), 0);
    auto * recent = ggml_view_3d(ctx, history, past_width, channels, 1, history->nb[1], history->nb[2], sizeof(float));
    auto * cell = ggml_view_2d(ctx, state, past_width * channels, 1, state->nb[1], state->nb[1]);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    auto * copy = ggml_cpy(ctx, recent, cell);
    ggml_build_forward_expand(graph, copy);
    auto * convolution = ggml_ssm_conv(ctx, history, weights);
    if (guard == Guard::observed_convolution)
        ggml_set_output(convolution);
    if (guard == Guard::observed_state_source)
        ggml_set_output(recent);
    auto * flat = ggml_reshape_2d(ctx, convolution, channels, 1);
    if (guard == Guard::dynamic_filter) {
        auto * tap = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, 1);
        flat = ggml_add(ctx, flat, ggml_mul(ctx, current, tap));
    }
    auto * output = ggml_scale(ctx, ggml_add(ctx, current, flat), 0.4472136f);
    auto * retained = ggml_dup(ctx, output);
    ggml_set_output(retained);
    ggml_build_forward_expand(graph, retained);
    const int stop = graph->n_nodes;
    const bool raw_reader = guard == Guard::raw_convolution || guard == Guard::raw_output;
    if (raw_reader) {
        auto * root = guard == Guard::raw_convolution ? convolution : output;
        auto * view = ggml_view_tensor(ctx, root);
        BICORE_CHECK(view->view_src == root && !view->src[0]);
        auto * reader = ggml_dup(ctx, view);
        ggml_set_output(reader);
        ggml_build_forward_expand(graph, reader);
    }
    const auto allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(
        natural ? ggml_gallocr_new(&gpu.type) : nullptr, ggml_gallocr_free);
    const auto storage =
        transfer_cases::Buffer(natural ? nullptr : ggml_backend_alloc_ctx_tensors_from_buft(memory.get(), &gpu.type),
                               ggml_backend_buffer_free);
    BICORE_CHECK(natural ? allocator && ggml_gallocr_alloc_graph(allocator.get(), graph) : bool(storage));
    const bool epilogue =
        width == 4 && (guard == Guard::ordinary || guard == Guard::observed_state_source || guard == Guard::raw_output);
    const bool supported_width = width == 3 || width == 4 || width == 7;
    const bool state_store = supported_width && guard != Guard::observed_state_source;
    const unsigned ordinary = guard == Guard::dynamic_filter ? 10u : 8u;
    const unsigned dispatches = ordinary - (epilogue ? 2 : 0) - (state_store ? 1 : 0);
    const auto compute = [&](ggml_cgraph * view, unsigned expected) {
        commands = {};
        readback = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, view) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == expected);
    };
    if (raw_reader) {
        auto slice = ggml_graph_view(graph, 0, stop);
        compute(&slice, dispatches);
    }
    compute(graph, dispatches + unsigned(raw_reader));
    const auto selected = [&](const webgpu_pipeline & pipeline) {
        return std::count_if(commands.dispatches.begin(), commands.dispatches.end(), [&](const auto & dispatch) {
            return dispatch.pipeline == pipeline.pipeline.Get()->id && dispatch.x == uint32_t((channels + 127) / 128) &&
                   dispatch.y == 1 && dispatch.z == 1;
        });
    };
    for (uint32_t candidate : {3u, 4u, 7u}) {
        const auto pipeline = gpu.context->shader_lib->get_short_conv_state_pipeline(candidate);
        BICORE_CHECK(selected(pipeline) == (state_store && candidate == width ? 1 : 0));
        BICORE_CHECK(gpu.context->shader_lib->get_short_conv_state_pipeline(candidate).pipeline.Get() ==
                     pipeline.pipeline.Get());
    }
    const auto residual_inplace = gpu.context->shader_lib->get_short_conv_residual_pipeline(true);
    const auto residual_disjoint = gpu.context->shader_lib->get_short_conv_residual_pipeline(false);
    BICORE_CHECK(selected(residual_inplace) == (epilogue && natural ? 1 : 0));
    BICORE_CHECK(selected(residual_disjoint) == (epilogue && !natural ? 1 : 0));

    if (guard == Guard::ordinary && natural && supported_width) {
        const auto index = [&](const ggml_tensor * tensor) {
            const auto * found = std::find(graph->nodes, graph->nodes + graph->n_nodes, tensor);
            BICORE_CHECK(found < graph->nodes + graph->n_nodes);
            return static_cast<int>(found - graph->nodes);
        };
        BICORE_CHECK(output->buffer == current->buffer && state->buffer == history->buffer);
        commands = {};
        int consumed = 1;
        const auto old_output = output->data;
        output->data = reinterpret_cast<void *>(uintptr_t(current->data) + sizeof(float));
        webgpu_fusion_view_sources views(*graph);
        const auto partial = ggml_webgpu_short_conv_residual(gpu.context, graph, index(convolution), views, consumed);
        output->data = old_output;
        BICORE_CHECK(!partial && consumed == 1 && commands.dispatches.empty());

        const auto old_state = state->data;
        const auto old_copy = copy->data;
        state->data = reinterpret_cast<void *>(uintptr_t(history->data) - copy->view_offs);
        copy->data = history->data;
        const auto overlap = ggml_webgpu_short_conv_state(gpu.context, graph, index(history), views, consumed);
        copy->data = old_copy;
        state->data = old_state;
        BICORE_CHECK(!overlap && consumed == 1 && commands.dispatches.empty());
    }
}

static void silu_graph(int64_t tokens, Guard guard) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    constexpr int64_t channels = 128;
    auto * history = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tokens + 3, channels, 2);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, channels);
    auto * convolution = ggml_ssm_conv(ctx, history, weights);
    auto * output = ggml_silu(ctx, convolution);
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, output);
    const int stop = graph->n_nodes;
    auto * root = guard == Guard::raw_convolution ? convolution : output;
    auto * view = ggml_view_tensor(ctx, root);
    BICORE_CHECK(view->view_src == root && !view->src[0]);
    auto * reader = ggml_dup(ctx, view);
    ggml_set_output(reader);
    ggml_build_forward_expand(graph, reader);
    const auto storage = transfer_cases::Buffer(ggml_backend_alloc_ctx_tensors_from_buft(memory.get(), &gpu.type),
                                                ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    const auto compute = [&](ggml_cgraph * slice, unsigned expected) {
        commands = {};
        readback = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == expected);
    };
    auto slice = ggml_graph_view(graph, 0, stop);
    const unsigned dispatches = guard == Guard::raw_convolution ? 2u : 1u;
    compute(&slice, dispatches);
    compute(graph, dispatches + 1u);
}

enum class StateAlias {
    exact,
    disjoint,
    shifted,
    different_root,
    current_overlap,
    current_prefix,
    packed_activation,
    packed_activation_shifted,
    packed_activation_wrong_address,
    observed_tail,
    storage_limit,
};

static void state_store_alias(uint32_t width, StateAlias alias) {
    constexpr uint32_t channels = 137;
    const uint32_t past_width = width - 1;
    const uint32_t slice = width == 4 ? 19 : 0;
    const uint32_t row = (channels + slice) * past_width;
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const auto memory = transfer_cases::Memory(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    auto * ctx = memory.get();
    auto * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row, 4);
    auto * source = alias == StateAlias::different_root ? ggml_dup_tensor(ctx, state) : state;
    const bool packed = alias == StateAlias::packed_activation || alias == StateAlias::packed_activation_shifted ||
                        alias == StateAlias::packed_activation_wrong_address;
    auto * current = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, packed ? channels + 53 : channels);
    const auto head = alias == StateAlias::disjoint ? 0 : 2;
    auto * cache_view = ggml_view_2d(ctx, source, row, 1, source->nb[1], head * source->nb[1]);
    auto * cache_history = ggml_reshape_3d(ctx, cache_view, past_width, channels + slice, 1);
    auto * past = width != 4 ? cache_history
                             : ggml_view_3d(ctx, cache_history, past_width, channels, 1, cache_history->nb[1],
                                            cache_history->nb[2], slice * cache_history->nb[1]);
    auto * current_rows = packed
        ? ggml_view_3d(ctx, current, channels, 1, 1, current->nb[1], current->nb[2],
                       alias == StateAlias::packed_activation_shifted ? sizeof(float) : 0)
        : ggml_reshape_3d(ctx, current, channels, 1, 1);
    auto * activation = ggml_transpose(ctx, current_rows);
    auto * history = ggml_concat(ctx, past, activation, 0);
    auto * recent = ggml_view_3d(ctx, history, past_width, channels, 1, history->nb[1], history->nb[2], sizeof(float));
    const auto cell_offset =
        2 * state->nb[1] + slice * past_width * sizeof(float) + (alias == StateAlias::shifted ? sizeof(float) : 0);
    auto * cell = ggml_view_2d(ctx, state, channels * past_width, 1, state->nb[1], cell_offset);
    auto * copy = ggml_cpy(ctx, recent, cell);
    ggml_set_output(history);
    if (alias == StateAlias::observed_tail) {
        ggml_set_output(recent);
    }
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, copy);
    if (alias == StateAlias::packed_activation) {
        auto * gate = ggml_view_1d(ctx, current, current->ne[0] - channels, channels * sizeof(float));
        auto * gate_result = ggml_scale(ctx, gate, 1.75f);
        ggml_set_output(gate_result);
        ggml_build_forward_expand(graph, gate_result);
    }
    const auto storage =
        transfer_cases::Buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type), ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    if (alias == StateAlias::packed_activation_wrong_address) {
        activation->data = static_cast<char *>(activation->data) + sizeof(float);
    }
    if (alias == StateAlias::different_root) {
        source->data = state->data;
        for (auto * tensor : {cache_view, cache_history, past}) {
            tensor->data = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(source->data) + tensor->view_offs);
        }
        BICORE_CHECK(past->data == cell->data && past->view_src != cell->view_src);
    }
    if (alias == StateAlias::current_overlap || alias == StateAlias::current_prefix) {
        const auto address = reinterpret_cast<uintptr_t>(cell->data);
        current->data =
            reinterpret_cast<void *>(alias == StateAlias::current_overlap ? address : address - ggml_nbytes(current));
        activation->data = current->data;
        if (alias == StateAlias::current_prefix) {
            webgpu_rms_scale_binding left, right;
            BICORE_CHECK(ggml_webgpu_rms_scale_binding(gpu.context, current, ggml_nbytes(current), left) &&
                         ggml_webgpu_rms_scale_binding(gpu.context, past, ggml_nbytes(past), right));
            BICORE_CHECK(left.tensor_offset + ggml_nbytes(current) == right.tensor_offset &&
                         !router_tail_disjoint(left.offset, left.size, right.offset, right.size));
        }
    }
    auto & limits = gpu.context->global_ctx->capabilities.limits;
    if (alias == StateAlias::exact || alias == StateAlias::storage_limit) {
        limits.maxStorageBuffersPerShaderStage = alias == StateAlias::exact ? 3 : 2;
        limits.maxBindingsPerBindGroup = 4;
        BICORE_CHECK(past->view_src == cell->view_src && past->view_offs == cell->view_offs &&
                     past->data == cell->data);
    }
    const auto * found = std::find(graph->nodes, graph->nodes + graph->n_nodes, history);
    BICORE_CHECK(found < graph->nodes + graph->n_nodes);
    const auto index = int(found - graph->nodes);
    short_conv_state_plan plan{};
    const bool shape_admitted = alias != StateAlias::observed_tail && alias != StateAlias::packed_activation_shifted;
    BICORE_CHECK(plan_short_conv_state(graph, index, plan) == shape_admitted);
    if (shape_admitted) {
        BICORE_CHECK(plan.current == activation && ggml_nbytes(plan.current) == channels * sizeof(float));
    }
    commands = {};
    const bool inplace = alias == StateAlias::exact || alias == StateAlias::packed_activation;
    if (!inplace && alias != StateAlias::disjoint) {
        int consumed = 1;
        webgpu_fusion_view_sources views(*graph);
        BICORE_CHECK(!ggml_webgpu_short_conv_state(gpu.context, graph, index, views, consumed));
        BICORE_CHECK(consumed == 1 && commands.dispatches.empty());
        return;
    }
    const auto pipeline = gpu.context->shader_lib->get_short_conv_state_pipeline(width, inplace);
    BICORE_CHECK(gpu.context->shader_lib->get_short_conv_state_pipeline(width, inplace).pipeline.Get() ==
                 pipeline.pipeline.Get());
    const auto counterpart = gpu.context->shader_lib->get_short_conv_state_pipeline(width, !inplace);
    BICORE_CHECK(counterpart.pipeline.Get() != pipeline.pipeline.Get());
    unsigned binds = 0;
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
        if (binds != 0) {
            return;
        }
        binds = group.bindings.size();
        if (packed) {
            const auto & live_activation = group.bindings.at(1);
            BICORE_CHECK(live_activation.offset + live_activation.size ==
                         ggml_webgpu_tensor_offset(current) + channels * sizeof(float));
        }
        for (unsigned a = 0; a < binds - 1; ++a) {
            for (unsigned b = 0; b < a; ++b) {
                const auto & left = group.bindings[a];
                const auto & right = group.bindings[b];
                BICORE_CHECK(left.buffer != right.buffer ||
                             router_tail_disjoint(left.offset, left.size, right.offset, right.size));
            }
        }
    };
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    commands.on_direct_dispatch = {};
    const auto expected_dispatches = alias == StateAlias::packed_activation ? 2u : 1u;
    BICORE_CHECK(binds == (inplace ? 4u : 5u) && commands.dispatches.size() == expected_dispatches);
    const auto & dispatch = commands.dispatches.front();
    BICORE_CHECK(dispatch.pipeline == pipeline.pipeline.Get()->id && dispatch.x == 2 && dispatch.y == 1 &&
                 dispatch.z == 1);
}

enum class JointGuard { ordinary, history_output, raw_history, raw_conv, wide_output, live_gap, disjoint_state, binding_limit };

static void state_store_silu(JointGuard guard) {
    constexpr int64_t channels = 137;
    constexpr int64_t row = 3 * channels;
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const auto memory = transfer_cases::Memory(ggml_init({128 * 1024, nullptr, true}), ggml_free);
    auto * ctx = memory.get();
    auto * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row, 3);
    auto * projection = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels + 53);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, guard == JointGuard::wide_output ? 2 : 4, channels);
    auto * past = ggml_view_3d(ctx, state, 3, channels, 1, 3 * sizeof(float), row * sizeof(float), state->nb[1]);
    auto * activation = ggml_transpose(ctx, ggml_view_3d(ctx, projection, channels, 1, 1,
                                                         projection->nb[1], projection->nb[2], 0));
    auto * history = ggml_concat(ctx, past, activation, 0);
    auto * recent = ggml_view_3d(ctx, history, 3, channels, 1, history->nb[1], history->nb[2], sizeof(float));
    const auto cell_offset = guard == JointGuard::disjoint_state ? 2 * state->nb[1] : state->nb[1];
    auto * cell = ggml_view_2d(ctx, state, row, 1, state->nb[1], cell_offset);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, ggml_cpy(ctx, recent, cell));

    auto * metadata = ggml_reshape_2d(ctx, projection, projection->ne[0], 1);
    ggml_build_forward_expand(graph, metadata);
    auto * gap = ggml_view_1d(ctx, metadata, guard == JointGuard::live_gap ? 1 : 0, 0);
    ggml_build_forward_expand(graph, ggml_scale(ctx, gap, 0.5f));

    if (guard == JointGuard::history_output) {
        ggml_set_output(history);
    }
    auto * conv = ggml_ssm_conv(ctx, history, weights);
    auto * output = ggml_silu(ctx, conv);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    const int output_end = graph->n_nodes;
    if (guard == JointGuard::raw_history || guard == JointGuard::raw_conv) {
        auto * raw = ggml_view_tensor(ctx, guard == JointGuard::raw_history ? history : conv);
        auto * reader = ggml_dup(ctx, raw);
        ggml_set_output(reader);
        ggml_build_forward_expand(graph, reader);
    }
    auto * gate = ggml_view_1d(ctx, projection, projection->ne[0] - channels, channels * sizeof(float));
    auto * gate_result = ggml_scale(ctx, gate, 1.75f);
    ggml_set_output(gate_result);
    ggml_build_forward_expand(graph, gate_result);
    const auto storage =
        transfer_cases::Buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type), ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    if (guard == JointGuard::binding_limit) {
        gpu.context->global_ctx->capabilities.limits.maxStorageBuffersPerShaderStage = 3;
    }

    const auto joint = gpu.context->shader_lib->get_short_conv_state_silu_pipeline();
    const auto selected = [&](const auto & dispatch) { return dispatch.pipeline == joint.pipeline.Get()->id; };
    commands = {};
    commands.validate_storage_usage = guard == JointGuard::ordinary;
    bool checked_bindings = false;
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
        if (guard != JointGuard::ordinary || checked_bindings) {
            return;
        }
        checked_bindings = true;
        BICORE_CHECK(group.bindings.size() == 5);
        const auto & state_binding = group.bindings.at(0);
        const auto & live_activation = group.bindings.at(1);
        BICORE_CHECK(state_binding.offset + state_binding.size == ggml_webgpu_tensor_offset(cell) + row * sizeof(float));
        BICORE_CHECK(live_activation.offset + live_activation.size == ggml_webgpu_tensor_offset(gate));
    };
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    commands.on_direct_dispatch = {};
    if (guard == JointGuard::ordinary) {
        BICORE_CHECK(checked_bindings && commands.dispatches.size() == 2);
        const auto & dispatch = commands.dispatches.front();
        BICORE_CHECK(selected(dispatch) && dispatch.x == 2 && dispatch.y == 1 && dispatch.z == 1);
    } else {
        BICORE_CHECK(commands.dispatches.size() >= 3);
        BICORE_CHECK(std::none_of(commands.dispatches.begin(), commands.dispatches.end(), selected));
    }
    if (guard == JointGuard::raw_history || guard == JointGuard::raw_conv) {
        auto slice = ggml_graph_view(graph, 0, output_end);
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(std::none_of(commands.dispatches.begin(), commands.dispatches.end(), selected));
    }
}

enum class ConvQkGuard {
    ordinary,
    query_reader,
    bad_view,
    overlap,
    binding_limit,
    rejection,
    cold_overlap,
    cold_query_reader,
    cold_conv_reader,
    cold_history_reader,
    separate,
    unguarded,
    other_device,
    short_limit,
    shifted_state,
    private_rejection,
    private_cold_overlap,
};

static void state_store_qk_norm(ConvQkGuard guard, const std::filesystem::path & output) {
    constexpr int64_t channels = 8192, width = 128, heads = 16, state_row = channels * 3;
    constexpr size_t head_bytes = width * sizeof(float), half_bytes = heads * head_bytes;
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const auto memory = transfer_cases::Memory(ggml_init({128 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    const bool separate = guard >= ConvQkGuard::separate;
    auto * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_row, 4);
    auto * projection = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 12288);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, channels);
    auto * past = ggml_view_3d(ctx, state, 3, channels, 1, 3 * sizeof(float), state->nb[1], state->nb[1]);
    auto * activation =
        ggml_transpose(ctx, ggml_view_3d(ctx, projection, channels, 1, 1, projection->nb[1], projection->nb[2], 0));
    auto * history = ggml_concat(ctx, past, activation, 0);
    auto * recent = ggml_view_3d(ctx, history, 3, channels, 1, history->nb[1], history->nb[2], sizeof(float));
    const size_t state_offset =
        separate ? 2 * state->nb[1] + (guard == ConvQkGuard::shifted_state ? sizeof(float) : 0) : state->nb[1];
    auto * cell = ggml_view_2d(ctx, state, state_row, 1, state->nb[1], state_offset);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, ggml_cpy(ctx, recent, cell));
    auto * conv = ggml_ssm_conv(ctx, history, weights);
    auto * silu = ggml_silu(ctx, conv);
    ggml_set_output(silu);
    auto * q_view = ggml_view_4d(ctx, silu, width, heads, 1, 1, head_bytes, silu->nb[1], silu->nb[1], 0);
    auto * k_view = ggml_view_4d(ctx, silu, width, heads, 1, 1, head_bytes, silu->nb[1], silu->nb[1],
                                 half_bytes + (guard == ConvQkGuard::bad_view ? 16u : 0u));
    auto * q_norm = ggml_rms_norm(ctx, q_view, 1e-6f);
    auto * k_norm = ggml_rms_norm(ctx, k_view, 2e-6f);
    auto * q = ggml_scale(ctx, q_norm, 0.125f);
    auto * k = ggml_scale(ctx, k_norm, 0.25f);
    if (guard == ConvQkGuard::query_reader) {
        ggml_set_output(q_norm);
    }
    ggml_set_output(q);
    ggml_set_output(k);
    ggml_build_forward_expand(graph, q);
    ggml_build_forward_expand(graph, k);
    const bool cold_query_reader = guard == ConvQkGuard::cold_query_reader;
    const bool cold_conv_reader = guard == ConvQkGuard::cold_conv_reader;
    const bool cold_history_reader = guard == ConvQkGuard::cold_history_reader;
    const bool cold_reader = cold_query_reader || cold_conv_reader || cold_history_reader;
    if (cold_reader) {
        auto * reader = ggml_dup(ctx, cold_query_reader ? q : cold_conv_reader ? silu : past);
        auto * changed_input = cold_query_reader ? q_norm : cold_conv_reader ? conv : recent;
        ggml_set_output(reader);
        ggml_build_forward_expand(graph, reader);
        on_wait_once = [reader, changed_input] { reader->src[0] = changed_input; };
    }
    const auto storage =
        transfer_cases::Buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type), ggml_backend_buffer_free);
    BICORE_CHECK(storage);

    if (separate) {
        auto & web = gpu.context;
        auto & caps = web->global_ctx->capabilities;
        web->global_ctx->vendor = guard == ConvQkGuard::other_device ? "other" : "apple";
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.max_subgroup_size = 32;
        if (guard == ConvQkGuard::short_limit) {
            caps.limits.maxStorageBuffersPerShaderStage = 6;
        }
        if (guard == ConvQkGuard::private_cold_overlap) {
            on_wait_once = [&] { k->data = projection->data; };
        }
        if (guard == ConvQkGuard::private_rejection) {
            inject = WGPUErrorType_Validation;
        }
        const auto * history_node = std::find(graph->nodes, graph->nodes + graph->n_nodes, history);
        BICORE_CHECK(history_node < graph->nodes + graph->n_nodes);
        const int index = int(history_node - graph->nodes);
        const bool expected = guard == ConvQkGuard::separate;
        const auto scoped_before = pushes;
        for (int pass = 0; pass < 2; ++pass) {
            commands = {};
            commands.validate_storage_usage = true;
            bool checked = false;
            commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
                BICORE_CHECK(!checked && group.bindings.size() == (expected ? 8 : 5));
                const auto & past_binding = group.bindings.at(0);
                const auto & state_binding = group.bindings.at(expected ? 6 : 3);
                BICORE_CHECK(past_binding.size == state_row * sizeof(float));
                BICORE_CHECK(past_binding.offset == ggml_webgpu_tensor_offset(past));
                BICORE_CHECK(state_binding.offset == ggml_webgpu_tensor_offset(cell) / 256 * 256);
                if (expected) {
                    BICORE_CHECK(state_binding.size == past_binding.size);
                    BICORE_CHECK(group.bindings.at(3).offset == ggml_webgpu_tensor_offset(silu));
                    BICORE_CHECK(group.bindings.at(4).offset == ggml_webgpu_tensor_offset(q));
                    BICORE_CHECK(group.bindings.at(5).offset == ggml_webgpu_tensor_offset(k));
                }
                checked = true;
            };
            web->active_command_encoder = web->global_ctx->device.CreateCommandEncoder();
#ifndef GGML_WEBGPU_GPU_PROFILE
            web->active_compute_pass = web->active_command_encoder.BeginComputePass();
#endif
            webgpu_fusion_view_sources views(*graph);
            int consumed = 0;
            const auto encoded =
                ggml_webgpu_short_conv_state(web, graph, index, views, consumed, guard != ConvQkGuard::unguarded);
            BICORE_CHECK(encoded && encoded->num_kernels == 1);
            BICORE_CHECK(consumed == (expected ? graph->n_nodes - index : 4));
            BICORE_CHECK(commands.dispatches.size() == 1 && commands.dispatches[0].x == 64);
#ifndef GGML_WEBGPU_GPU_PROFILE
            web->active_compute_pass.End();
            web->active_compute_pass = nullptr;
#endif
            web->param_arena.flush(web->global_ctx->queue);
            const auto finished = web->active_command_encoder.Finish();
            web->global_ctx->queue.Submit(1, &finished);
            drain_queue(web->global_ctx->queue.Get());
            BICORE_CHECK(checked && commands.executed == 1);
            web->param_arena.reset();
            commands.on_direct_dispatch = {};
            if (expected) {
                bool created = false;
                const auto candidate = web->shader_lib->get_short_conv_qk_norm_pipeline(true, created);
                BICORE_CHECK(!created && candidate.pipeline.Get()->id == commands.dispatches.front().pipeline);
                if (pass == 1 && !output.empty()) {
                    std::ofstream shader(output / (candidate.name + ".wgsl"));
                    shader << candidate.pipeline.Get()->code;
                    BICORE_CHECK(bool(shader));
                }
            }
            const bool attempted =
                expected || guard == ConvQkGuard::private_rejection || guard == ConvQkGuard::private_cold_overlap;
            BICORE_CHECK(pushes == scoped_before + (attempted ? 3 : 0));
            BICORE_CHECK(!on_wait_once && inject == WGPUErrorType_NoError);
        }
        if (expected) {
            bool created = false;
            const auto separate_pipeline = web->shader_lib->get_short_conv_qk_norm_pipeline(true, created);
            BICORE_CHECK(!created && separate_pipeline.pipeline);
            const auto inplace_pipeline = web->shader_lib->get_short_conv_qk_norm_pipeline(false, created);
            BICORE_CHECK(created && inplace_pipeline.pipeline &&
                         inplace_pipeline.pipeline.Get() != separate_pipeline.pipeline.Get());
            if (!output.empty()) {
                std::ofstream shader(output / (inplace_pipeline.name + ".wgsl"));
                shader << inplace_pipeline.pipeline.Get()->code;
                BICORE_CHECK(bool(shader));
            }
        }
        return;
    }
    if (guard == ConvQkGuard::binding_limit) {
        gpu.context->global_ctx->capabilities.limits.maxStorageBuffersPerShaderStage = 5;
    }
    if (guard == ConvQkGuard::overlap) {
        k->data = projection->data;
    }
    if (guard == ConvQkGuard::cold_overlap) {
        on_wait_once = [&] { k->data = projection->data; };
    }
    if (guard == ConvQkGuard::rejection) {
        inject = WGPUErrorType_Validation;
    }
    const auto scoped_before = pushes;
    for (int pass = 0; pass < 2; ++pass) {
        commands = {};
        commands.validate_storage_usage = guard == ConvQkGuard::ordinary;
        bool checked = false;
        commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
            if (guard == ConvQkGuard::ordinary) {
                BICORE_CHECK(!checked && group.bindings.size() == 7);
                BICORE_CHECK(group.bindings.at(3).size == channels * sizeof(float));
                BICORE_CHECK(group.bindings.at(4).size == half_bytes && group.bindings.at(5).size == half_bytes);
                checked = true;
            }
        };
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        commands.on_direct_dispatch = {};
        if (guard == ConvQkGuard::ordinary) {
            BICORE_CHECK(checked && commands.dispatches.size() == 1);
            BICORE_CHECK(commands.dispatches.front().x == 64 && commands.dispatches.front().y == 1);
        } else {
            unsigned expected = 3;
            if (guard == ConvQkGuard::query_reader || cold_reader) {
                ++expected;
            }
            if (cold_reader) {
                ++expected;
            }
            if (cold_conv_reader) {
                ++expected;
            }
            BICORE_CHECK(commands.dispatches.size() == expected);
        }
        const bool attempted = cold_reader || guard == ConvQkGuard::ordinary || guard == ConvQkGuard::rejection ||
                               guard == ConvQkGuard::cold_overlap;
        BICORE_CHECK(pushes == scoped_before + (attempted ? 3 : 0));
        BICORE_CHECK(!on_wait_once && inject == WGPUErrorType_NoError);
    }
}

static void all(const std::filesystem::path & output) {
    for (uint32_t width : {3u, 4u, 7u}) {
        for (StateAlias alias : {StateAlias::exact, StateAlias::disjoint, StateAlias::shifted,
                                 StateAlias::different_root, StateAlias::current_overlap, StateAlias::current_prefix,
                                 StateAlias::observed_tail, StateAlias::storage_limit}) {
            state_store_alias(width, alias);
        }
    }
    for (auto alias : {StateAlias::packed_activation, StateAlias::packed_activation_shifted,
                       StateAlias::packed_activation_wrong_address}) {
        state_store_alias(4, alias);
    }
    for (auto guard : {JointGuard::ordinary, JointGuard::history_output, JointGuard::raw_history, JointGuard::raw_conv,
                       JointGuard::wide_output, JointGuard::live_gap, JointGuard::disjoint_state, JointGuard::binding_limit}) {
        state_store_silu(guard);
    }
    for (auto guard :
         {ConvQkGuard::ordinary, ConvQkGuard::query_reader, ConvQkGuard::bad_view, ConvQkGuard::overlap,
          ConvQkGuard::binding_limit, ConvQkGuard::rejection, ConvQkGuard::cold_overlap, ConvQkGuard::cold_query_reader,
          ConvQkGuard::cold_conv_reader, ConvQkGuard::cold_history_reader, ConvQkGuard::separate,
          ConvQkGuard::unguarded, ConvQkGuard::other_device, ConvQkGuard::short_limit, ConvQkGuard::shifted_state,
          ConvQkGuard::private_rejection, ConvQkGuard::private_cold_overlap}) {
        state_store_qk_norm(guard, output);
    }
    for (int64_t channels : {1024, 2304})
        for (bool natural : {false, true})
            for (auto guard : {Guard::ordinary, Guard::observed_convolution, Guard::dynamic_filter,
                               Guard::observed_state_source, Guard::raw_convolution, Guard::raw_output})
                graph(channels, 4, natural, guard);
    for (int64_t width : {3, 7})
        for (bool natural : {false, true})
            for (auto guard : {Guard::ordinary, Guard::observed_state_source})
                graph(2048, width, natural, guard);
    graph(137, 3, false, Guard::ordinary);
    graph(137, 7, false, Guard::ordinary);
    graph(2048, 5, false, Guard::ordinary);
    for (int64_t tokens : {1, 17}) {
        silu_graph(tokens, Guard::raw_convolution);
        silu_graph(tokens, Guard::raw_output);
    }
}
} // namespace short_conv_cases
