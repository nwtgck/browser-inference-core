#pragma once

namespace q4_prefill_geglu_cases {

enum class Guard {
    ordinary,
    reverse,
    n127,
    n129,
    observed,
    raw_view,
    late_view,
    unequal_prefix,
    equal_prefix,
    shared_limit,
    invocation_limit,
    group_limit,
    binding_limit,
    uniform_limit,
    subgroup_matrix,
    overlap,
    rejection,
    cold_view,
    cold_consumer,
    cold_buffer
};

static void configure(transfer_cases::Backend & gpu) {
    auto & global = *gpu.context->global_ctx;
    global.capabilities.limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
    global.capabilities.limits.maxBufferSize = 256 * 1024 * 1024;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 128 * 1024 * 1024; };
    auto & arena = gpu.context->param_arena;
    arena.cleanup();
    arena.init(global.device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, 256);
}

static void graph(Guard guard) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    auto & caps = gpu.context->global_ctx->capabilities;
    auto & arena = gpu.context->param_arena;
    const auto weights = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(weights && memory);
    auto * w = weights.get();
    auto * ctx = memory.get();
    constexpr int64_t k = 2560, m = 10240;
    const int64_t n = guard == Guard::n127 ? 127 : guard == Guard::n129 ? 129 : 128;
    const bool shifted_gate = guard == Guard::unequal_prefix || guard == Guard::equal_prefix;
    auto * gate_storage = ggml_new_tensor_2d(w, GGML_TYPE_Q4_0, k, m + shifted_gate);
    auto * gate_weight =
        shifted_gate ? ggml_view_2d(w, gate_storage, k, m, gate_storage->nb[1], 2 * ggml_type_size(GGML_TYPE_Q4_0))
                     : gate_storage;
    auto * up_storage = ggml_new_tensor_2d(w, GGML_TYPE_Q4_0, k, m + (guard == Guard::equal_prefix));
    auto * up_weight = guard == Guard::equal_prefix
                           ? ggml_view_2d(w, up_storage, k, m, up_storage->nb[1], 2 * ggml_type_size(GGML_TYPE_Q4_0))
                           : up_storage;
    auto * input = ggml_new_tensor_2d(w, GGML_TYPE_F32, k, n);
    const auto persistent =
        transfer_cases::Buffer(ggml_backend_alloc_ctx_tensors_from_buft(w, &gpu.type), ggml_backend_buffer_free);
    BICORE_CHECK(persistent);
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    auto * x = ggml_dup(ctx, input);
    auto * gate = ggml_mul_mat(ctx, gate_weight, x);
    auto * up = ggml_mul_mat(ctx, up_weight, x);
    auto * output = ggml_geglu_split(ctx, gate, up);
    auto * consumer = ggml_dup(ctx, output);
    ggml_set_output(consumer);
    if (guard == Guard::observed) {
        ggml_set_output(gate);
    }
    auto * layout = ggml_new_graph_custom(ctx, 64, false);
    if (guard == Guard::equal_prefix) {
        ggml_build_forward_expand(layout, gate_weight);
        ggml_build_forward_expand(layout, up_weight);
    }
    if (guard == Guard::reverse) {
        ggml_build_forward_expand(layout, up);
    }
    ggml_build_forward_expand(layout, consumer);
    const int stop = ggml_graph_n_nodes(layout);
    const auto append_reader = [&] {
        auto * view = ggml_view_tensor(ctx, gate);
        BICORE_CHECK(view->view_src == gate && !view->src[0]);
        auto * reader = ggml_dup(ctx, view);
        ggml_set_output(reader);
        ggml_build_forward_expand(layout, reader);
    };
    if (guard == Guard::raw_view) {
        append_reader();
    }
    using split_glu_cases::Preserve;
    const bool late_reader = guard == Guard::late_view || guard == Guard::cold_view || guard == Guard::cold_consumer;
    split_glu_cases::allocate(allocator.get(), layout, gate, up, late_reader ? Preserve::gate : Preserve::none);
    const auto first = std::find(layout->nodes, layout->nodes + stop, guard == Guard::reverse ? up : gate);
    BICORE_CHECK(first != layout->nodes + stop);
    auto slice = ggml_graph_view(layout, int(first - layout->nodes), stop);
    BICORE_CHECK(slice.n_nodes == 4 && slice.nodes[2] == output);
    if (guard == Guard::late_view) {
        append_reader();
    }
    const auto original_caps = caps;
    if (guard == Guard::shared_limit) {
        caps.limits.maxComputeWorkgroupStorageSize = 10239;
    }
    if (guard == Guard::invocation_limit) {
        caps.limits.maxComputeInvocationsPerWorkgroup = 63;
    }
    if (guard == Guard::group_limit) {
        caps.limits.maxComputeWorkgroupsPerDimension = 639;
    }
    if (guard == Guard::binding_limit) {
        caps.limits.maxStorageBuffersPerShaderStage = 3;
    }
    if (guard == Guard::uniform_limit) {
        caps.limits.maxUniformBufferBindingSize = arena.slot_size - 1;
    }
    if (guard == Guard::subgroup_matrix) {
        caps.supports_subgroup_matrix = true;
    }
    void * saved_data = output->data;
    auto * saved_buffer = output->buffer;
    if (guard == Guard::overlap) {
        output->data = x->data;
        output->buffer = x->buffer;
    }
    webgpu_fusion_view_sources views(slice);
    const auto before = pushes;
    const bool capacity_guard = guard == Guard::shared_limit || guard == Guard::invocation_limit ||
                                guard == Guard::group_limit || guard == Guard::binding_limit ||
                                guard == Guard::uniform_limit || guard == Guard::subgroup_matrix ||
                                guard == Guard::overlap;
    if (capacity_guard) {
        BICORE_CHECK(!webgpu_q4_prefill_glu::plan(gpu.context, slice, 0, views));
        BICORE_CHECK(pushes == before);
        caps = original_caps;
        output->data = saved_data;
        output->buffer = saved_buffer;
        views.invalidate();
        BICORE_CHECK(webgpu_q4_prefill_glu::plan(gpu.context, slice, 0, views));
    }
    if (guard == Guard::rejection) {
        inject = WGPUErrorType_Validation;
    }
    if (guard == Guard::cold_view) {
        on_wait_once = append_reader;
    }
    if (guard == Guard::cold_consumer) {
        on_wait_once = [&] { consumer->src[0] = gate; };
    }
    if (guard == Guard::cold_buffer) {
        on_wait_once = [&] {
            gate->src[1] = input;
            up->src[1] = input;
        };
    }
    const bool expected = guard == Guard::ordinary || guard == Guard::reverse || guard == Guard::equal_prefix ||
                          guard == Guard::cold_buffer || capacity_guard;
    commands = {};
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    BICORE_CHECK(commands.dispatches.size() == (expected ? 2 : 4) && commands.executed == commands.dispatches.size());
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.timestamp_pairs.size() == commands.dispatches.size());
#endif
    const auto & slots = gpu.context->bind_group_cache.slots;
    const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
        return entry.group && entry.group.Get()->id == commands.dispatches[0].group;
    });
    BICORE_CHECK(slot != slots.end());
    BICORE_CHECK((slot->pipeline.Get()->name == "q4_0_prefill_geglu_m64_n32_k32") == expected);
    if (expected) {
        BICORE_CHECK(commands.dispatches[0].x == 640 && commands.dispatches[0].y == 1 && slot->bindings.size() == 5);
        const ggml_tensor * tensors[] = {gate_weight, guard == Guard::cold_buffer ? input : x, output, up_weight};
        std::array<uint32_t, 4> offsets{};
        for (size_t i = 0; i < std::size(tensors); ++i) {
            BICORE_CHECK(slot->bindings[i].binding_index == i &&
                         slot->bindings[i].buffer.Get() == ggml_webgpu_tensor_buf(tensors[i]).Get() &&
                         slot->bindings[i].offset == ggml_webgpu_tensor_align_offset(gpu.context, tensors[i]) &&
                         slot->bindings[i].size == ggml_webgpu_tensor_binding_size(gpu.context, tensors[i]));
            offsets[i] = ggml_webgpu_tensor_misalignment(gpu.context, tensors[i]) / ggml_type_size(tensors[i]->type);
        }
        const auto & u = slot->bindings.back();
        std::array<uint32_t, 16> params{};
        std::memcpy(params.data(), u.buffer.Get()->bytes.data() + u.offset, sizeof(params));
        const std::array<uint32_t, 16> expected_params = {
            offsets[0], offsets[1], offsets[2], m, uint32_t(n), k, 80, k, 819200, 327680, 819200, 327680, 1, 1, 1, 1};
        BICORE_CHECK(u.binding_index == 4 && u.size == WEBGPU_PARAMS_BUF_SIZE_BYTES && params == expected_params &&
                     offsets[0] == offsets[3] && (guard != Guard::equal_prefix || offsets[0] == 2));
    }
    if (guard == Guard::cold_view || guard == Guard::cold_consumer || guard == Guard::cold_buffer) {
        BICORE_CHECK(!on_wait_once);
    }
    if (guard == Guard::cold_consumer) {
        BICORE_CHECK(consumer->src[0] == gate && ggml_node_get_use_count(&slice, 0) == 1);
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == 4 && commands.executed == 4);
    }
}

struct PrefillGraph {
    transfer_cases::Memory weights{ggml_init({1024 * 1024, nullptr, true}), ggml_free};
    transfer_cases::Memory memory{ggml_init({1024 * 1024, nullptr, true}), ggml_free};
    transfer_cases::Buffer persistent{nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator;
    std::array<ggml_tensor *, 4> operands{}; // gate, input, output, up
    ggml_cgraph slice{};

    PrefillGraph(transfer_cases::Backend & gpu, ggml_type type, int64_t columns)
        : PrefillGraph(gpu, type, columns, type == GGML_TYPE_Q4_K ? 6656 : 2560,
                       type == GGML_TYPE_Q4_K ? 19968 : 10240) {}

    PrefillGraph(transfer_cases::Backend & gpu, ggml_type type, int64_t columns, int64_t k, int64_t m,
                 bool preserve_input = false, split_glu_cases::Preserve preserve = split_glu_cases::Preserve::none)
        : allocator(ggml_gallocr_new(&gpu.type), ggml_gallocr_free) {
        BICORE_CHECK(weights && memory && allocator);
        const bool swiglu = type == GGML_TYPE_Q4_K;
        auto * w = weights.get();
        auto * ctx = memory.get();
        const auto make_weight = [&](size_t prefix) {
            auto * storage = ggml_new_tensor_2d(w, type, k, m + (prefix != 0));
            return prefix ? ggml_view_2d(w, storage, k, m, storage->nb[1], prefix * ggml_type_size(type)) : storage;
        };
        auto * gate_weight = make_weight(swiglu ? 1 : 0);
        auto * up_weight = make_weight(swiglu ? 3 : 0);
        auto * input = ggml_new_tensor_2d(w, GGML_TYPE_F32, k, columns);
        persistent.reset(ggml_backend_alloc_ctx_tensors_from_buft(w, &gpu.type));
        BICORE_CHECK(persistent);

        auto * x = ggml_dup(ctx, input);
        if (preserve_input) {
            ggml_set_output(x);
        }
        auto * gate = ggml_mul_mat(ctx, gate_weight, x);
        auto * up = ggml_mul_mat(ctx, up_weight, x);
        auto * output = swiglu ? ggml_swiglu_split(ctx, gate, up) : ggml_geglu_split(ctx, gate, up);
        auto * consumer = ggml_dup(ctx, output);
        ggml_set_output(consumer);
        auto * layout = ggml_new_graph_custom(ctx, 64, false);
        if (swiglu) {
            ggml_build_forward_expand(layout, gate_weight);
            ggml_build_forward_expand(layout, up_weight);
        }
        ggml_build_forward_expand(layout, consumer);
        split_glu_cases::allocate(allocator.get(), layout, gate, up, preserve);
        const auto * end = layout->nodes + layout->n_nodes;
        const auto * first = std::find(layout->nodes, layout->nodes + layout->n_nodes, gate);
        BICORE_CHECK(first != end);
        slice = ggml_graph_view(layout, int(first - layout->nodes), layout->n_nodes);
        BICORE_CHECK(slice.n_nodes == 4 && slice.nodes[1] == up && slice.nodes[2] == output);
        operands = {gate_weight, x, output, up_weight};
    }
};

static const auto & run_prefill(transfer_cases::Backend & gpu, ggml_cgraph & slice, size_t expected_dispatches) {
    commands = {};
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    BICORE_CHECK(commands.dispatches.size() == expected_dispatches && commands.executed == expected_dispatches);
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.timestamp_pairs.size() == expected_dispatches);
#endif
    const auto & slots = gpu.context->bind_group_cache.slots;
    const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
        return entry.group && entry.group.Get()->id == commands.dispatches.front().group;
    });
    BICORE_CHECK(slot != slots.end());
    return *slot;
}

static void q4_k_swiglu(uint32_t n) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, n);
    const bool fused = n == 128;
    const auto before = pushes;
    const auto & slot = run_prefill(gpu, fixture.slice, fused ? 2 : 4);
    BICORE_CHECK((slot.pipeline.Get()->name == "q4_k_prefill_swiglu_m64_n32_k32") == fused);
    BICORE_CHECK(pushes == before + (fused ? 3 : 0));
    if (!fused) {
        return;
    }

    const auto & dispatch = commands.dispatches.front();
    BICORE_CHECK(dispatch.x == 1248 && dispatch.y == 1 && dispatch.z == 1 && slot.bindings.size() == 5);
    std::array<uint32_t, 4> offsets{};
    for (size_t i = 0; i < fixture.operands.size(); ++i) {
        const auto * tensor = fixture.operands[i];
        const auto & binding = slot.bindings[i];
        BICORE_CHECK(binding.binding_index == i && binding.buffer.Get() == ggml_webgpu_tensor_buf(tensor).Get() &&
                     binding.offset == ggml_webgpu_tensor_align_offset(gpu.context, tensor) &&
                     binding.size == ggml_webgpu_tensor_binding_size(gpu.context, tensor));
        offsets[i] = ggml_webgpu_tensor_misalignment(gpu.context, tensor) / ggml_type_size(tensor->type);
    }
    BICORE_CHECK(offsets[0] == 1 && offsets[3] == 3);
    constexpr uint32_t k = 6656, m = 19968, blocks_per_row = 26;
    const std::array<uint32_t, 20> expected = {1,
                                               offsets[1],
                                               offsets[2],
                                               m,
                                               n,
                                               k,
                                               blocks_per_row,
                                               k,
                                               blocks_per_row * m,
                                               k * n,
                                               blocks_per_row * m,
                                               k * n,
                                               1,
                                               1,
                                               1,
                                               1,
                                               3,
                                               0,
                                               0,
                                               0};
    const auto & uniform = slot.bindings.back();
    std::array<uint32_t, 20> params{};
    BICORE_CHECK(uniform.binding_index == 4 && uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
    std::memcpy(params.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(params));
    BICORE_CHECK(params == expected);
}

static void wide_q4_k_split() {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    auto & global = *gpu.context->global_ctx;
    auto & caps = global.capabilities;
    global.vendor = "apple";
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    caps.limits.maxComputeInvocationsPerWorkgroup = caps.limits.maxComputeWorkgroupSizeX = 1024;
    PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, 128);
    const auto before = pushes;
    const auto split = [&] {
        const auto & first = run_prefill(gpu, fixture.slice, 4);
        const auto & calls = commands.dispatches;
        BICORE_CHECK(first.pipeline.Get()->name == "mul_mat_reg_tile_q4_K_f32_half_pairs_m8_k4");
        BICORE_CHECK(calls[0].x == 1248 && calls[1].x == 1248 && calls[0].pipeline == calls[1].pipeline);
        const auto & slots = gpu.context->bind_group_cache.slots;
        BICORE_CHECK(slots.size() == 4 && calls[2].x == 2496);
        BICORE_CHECK(fixture.slice.nodes[2]->data == fixture.slice.nodes[0]->data);
        split_glu_cases::check(gpu.context, slots[2], fixture.slice.nodes[2], true);
        // Each projection writes the existing intermediate consumed by SwiGLU.
        for (size_t i = 0; i < 2; ++i) {
            const auto & written = slots[i].bindings.at(2);
            const auto & read = slots[2].bindings[i];
            BICORE_CHECK(written.buffer.Get() == read.buffer.Get() && written.offset == read.offset &&
                         written.size == read.size && written.size == 19968u * 128 * sizeof(float));
        }
        return first.pipeline.Get()->id;
    };
    const auto pipeline = split();
    BICORE_CHECK(pushes == before);
    const auto fused = [&] {
        BICORE_CHECK(run_prefill(gpu, fixture.slice, 2).pipeline.Get()->name == "q4_k_prefill_swiglu_m64_n32_k32");
    };
    global.vendor = "other";
    fused();
    global.vendor = "apple";
    caps.min_subgroup_size = 16;
    fused();
    caps.min_subgroup_size = 32;
    caps.limits.maxComputeInvocationsPerWorkgroup = 256;
    fused();
    caps.limits.maxComputeInvocationsPerWorkgroup = 1024;
    BICORE_CHECK(split() == pipeline && pushes == before + 3);
}

static void cold_mode_change() {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    PrefillGraph swiglu(gpu, GGML_TYPE_Q4_K, 128);
    PrefillGraph geglu(gpu, GGML_TYPE_Q4_0, 128);
    auto live = swiglu.slice;
    const auto before = pushes;
    on_wait_once = [&] { live = geglu.slice; };
    const auto & ordinary = run_prefill(gpu, live, 4);
    BICORE_CHECK(!on_wait_once && live.nodes == geglu.slice.nodes && pushes == before + 3);
    BICORE_CHECK(ordinary.pipeline.Get()->name != "q4_k_prefill_swiglu_m64_n32_k32" &&
                 ordinary.pipeline.Get()->name != "q4_0_prefill_geglu_m64_n32_k32");
    BICORE_CHECK(run_prefill(gpu, live, 2).pipeline.Get()->name == "q4_0_prefill_geglu_m64_n32_k32");
    BICORE_CHECK(pushes == before + 6);
    BICORE_CHECK(run_prefill(gpu, swiglu.slice, 2).pipeline.Get()->name == "q4_k_prefill_swiglu_m64_n32_k32");
    BICORE_CHECK(pushes == before + 6);
}

static void all() {
    for (const auto guard : {Guard::ordinary,      Guard::reverse,          Guard::n127,
                             Guard::n129,          Guard::observed,         Guard::raw_view,
                             Guard::late_view,     Guard::unequal_prefix,   Guard::equal_prefix,
                             Guard::shared_limit,  Guard::invocation_limit, Guard::group_limit,
                             Guard::binding_limit, Guard::uniform_limit,    Guard::subgroup_matrix,
                             Guard::overlap,       Guard::rejection,        Guard::cold_view,
                             Guard::cold_consumer, Guard::cold_buffer}) {
        graph(guard);
    }
    q4_k_swiglu(128);
    q4_k_swiglu(127);
    wide_q4_k_split();
    cold_mode_change();
}

} // namespace q4_prefill_geglu_cases
