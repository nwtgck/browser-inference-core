#pragma once

namespace indexed_iq3s_swiglu_cases {

enum class Guard {
    ordinary,
    independent_prefix,
    shared_bank,
    reverse,
    non_apple,
    output_flag,
    overlap,
    rejection,
    cold_output_flag,
    raw_reader,
    raw_view,
    cold_reader,
    cold_view,
};

static void run(Guard guard, const std::filesystem::path & directory) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    gpu.context->global_ctx->vendor = guard == Guard::non_apple ? "intel" : "apple";
    auto & caps = gpu.context->global_ctx->capabilities;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    caps.limits.maxComputeInvocationsPerWorkgroup = caps.limits.maxComputeWorkgroupSizeX = 1024;
    caps.limits.maxBufferSize = 256u * 1024 * 1024;
    caps.limits.maxStorageBufferBindingSize = 128u * 1024 * 1024;
    const auto memory = transfer_cases::Memory(ggml_init({256 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * gate_bank = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 2048, 512, 256);
    auto * up_bank = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 2048, 512, 256);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, 1);
    auto * router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    auto * ids = ggml_argsort_top_k(ctx, router, 8);
    auto * up = ggml_mul_mat_id(ctx, up_bank, input, ids);
    auto * gate = ggml_mul_mat_id(ctx, gate_bank, input, ids);
    auto * output = ggml_swiglu_split(ctx, gate, up);
    const std::array tensors{gate_bank, up_bank, input, ids->view_src, gate, up, output};
    const bool nonzero_prefix = guard == Guard::independent_prefix || guard == Guard::shared_bank;
    const std::array<uint32_t, 7> prefixes{0, nonzero_prefix ? 440u : 0u, 16, 12, 32, 48, 64};
    const uint64_t up_base = guard == Guard::shared_bank ? 115343360 : 0;
    std::array<ggml_backend_buffer, 7> buffers{};
    std::vector<ggml_backend_webgpu_buffer_context> storage;
    storage.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * raw = new WGPUBufferImpl;
        raw->logical_size = ggml_nbytes(tensors[i]) + prefixes[i];
        raw->usage = WGPUBufferUsage_Storage;
        storage.emplace_back(wgpu::Buffer::Acquire(raw), "metadata-only IQ3_S pair", gpu.context->global_ctx);
        buffers[i].size = raw->logical_size;
        buffers[i].buft = &gpu.type;
        buffers[i].iface.get_base = ggml_backend_webgpu_buffer_get_base;
        buffers[i].context = &storage.back();
        tensors[i]->buffer = &buffers[i];
        tensors[i]->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + prefixes[i]);
    }
    BICORE_CHECK(ggml_nbytes(gate_bank) == 115343360 && ggml_nbytes(up_bank) == 115343360);
    BICORE_CHECK(ggml_backend_view_init(ids) == GGML_STATUS_SUCCESS && ids->nb[1] == 1024);
    BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, gate) && ggml_backend_dev_supports_op(&gpu.device, up));
    auto * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);
    if (guard == Guard::output_flag) {
        ggml_set_output(gate);
    }
    if (guard == Guard::overlap) {
        storage[1].buffer = storage[0].buffer;
    }
    if (guard == Guard::shared_bank) {
        storage[0].buffer.Get()->logical_size = up_base + prefixes[1] + ggml_nbytes(up_bank);
        storage[1].buffer = storage[0].buffer;
        buffers[0].size = buffers[1].size = storage[0].buffer.Get()->logical_size;
        up_bank->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + up_base + prefixes[1]);
        BICORE_CHECK(gate_bank->buffer != up_bank->buffer);
        BICORE_CHECK(ggml_webgpu_tensor_buf(gate_bank).Get() == ggml_webgpu_tensor_buf(up_bank).Get());
    }
    if (guard == Guard::rejection) {
        inject = WGPUErrorType_Validation;
    }
    if (guard == Guard::cold_output_flag) {
        on_wait_once = [&] { ggml_set_output(gate); };
    }
    auto * observed = guard == Guard::raw_reader ? gate : output;
    const int graph_end = graph->n_nodes;
    const auto append_raw_view = [&] {
        auto * view = ggml_view_tensor(ctx, gate);
        BICORE_CHECK(view->view_src == gate && !view->src[0]);
        ggml_build_forward_expand(graph, ggml_dup(ctx, view));
    };
    if (guard == Guard::raw_reader || guard == Guard::cold_reader) {
        auto * observer = ggml_dup(ctx, observed);
        ggml_build_forward_expand(graph, observer);
        if (guard == Guard::cold_reader) {
            on_wait_once = [observer, gate] { observer->src[0] = gate; };
        }
    }
    if (guard == Guard::raw_view) {
        append_raw_view();
    }
    if (guard == Guard::cold_view) {
        on_wait_once = append_raw_view;
    }
    const auto * begin = std::find(graph->nodes, graph->nodes + graph_end, gate);
    BICORE_CHECK(begin != graph->nodes + graph_end && begin + 3 == graph->nodes + graph_end);
    BICORE_CHECK(begin[1] == up && begin[2] == output);
    auto slice = ggml_graph_view(graph, static_cast<int>(begin - graph->nodes), graph_end);
    if (guard == Guard::reverse) {
        std::swap(slice.nodes[0], slice.nodes[1]);
    }
    if (guard == Guard::ordinary) {
        webgpu_fusion_view_sources views(slice);
        using webgpu_indexed_iq3s_swiglu::make_launch;
        BICORE_CHECK(make_launch(gpu.context, slice, 0, views));
        const auto check_refusal = [&](auto & field, auto invalid) {
            const auto previous = field;
            field = invalid;
            BICORE_CHECK(!make_launch(gpu.context, slice, 0, views));
            field = previous;
        };
        check_refusal(up_bank->ne[2], 128);
        check_refusal(gate_bank->nb[1], size_t(884));
        check_refusal(ids->nb[0], size_t(8));
        check_refusal(caps.limits.maxStorageBufferBindingSize, uint64_t(115343356));
        check_refusal(caps.limits.maxComputeWorkgroupSizeX, uint32_t(127));
        BICORE_CHECK(make_launch(gpu.context, slice, 0, views));
    }
    const auto scopes_before = pushes;
    commands = {};
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    if (guard == Guard::ordinary || nonzero_prefix || guard == Guard::reverse) {
        BICORE_CHECK(commands.dispatches.size() == 1);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.timestamp_pairs.size() == 1);
#endif
        const auto & dispatch = commands.dispatches.front();
        const auto & slots = gpu.context->bind_group_cache.slots;
        const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
            return entry.group && entry.group.Get()->id == dispatch.group;
        });
        BICORE_CHECK(slot != slots.end());
        const auto & pipeline = *slot->pipeline.Get();
        BICORE_CHECK(pipeline.name == "indexed_iq3s_swiglu_sg32_wg128_k2048");
        BICORE_CHECK(dispatch.x == 256 && dispatch.y == 1 && dispatch.z == 1);
        BICORE_CHECK(slot->bindings.size() == 6);
        const std::array binding_tensors{gate_bank, input, ids, output, up_bank};
        for (size_t i = 0; i < binding_tensors.size(); ++i) {
            BICORE_CHECK(slot->bindings[i].buffer.Get() == ggml_webgpu_tensor_buf(binding_tensors[i]).Get());
        }
        BICORE_CHECK(slot->bindings[0].size == 115343360 && slot->bindings[2].size == 12 + 8 * sizeof(int32_t));
        BICORE_CHECK(slot->bindings[0].offset == 0 && slot->bindings[4].offset == up_base);
        BICORE_CHECK(slot->bindings[4].size == 115343360 + prefixes[1]);
        const auto & uniform = slot->bindings.back();
        const std::array<uint32_t, 14> expected{0, 4, 3, 16,   2048, 512,  256,
                                                8, 1, 8, 2048, 4096, 2048, prefixes[1] / 110};
        BICORE_CHECK(uniform.size >= sizeof(expected));
        BICORE_CHECK(
            std::memcmp(uniform.buffer.Get()->bytes.data() + uniform.offset, expected.data(), sizeof(expected)) == 0);

        BICORE_CHECK(pushes == scopes_before + 3);
        if (!directory.empty() && (guard == Guard::independent_prefix || guard == Guard::shared_bank)) {
            const auto path = directory / (guard == Guard::shared_bank ? "shared-bank" : "independent-banks");
            std::filesystem::create_directories(path);
            std::ofstream shader(path / "candidate.wgsl", std::ios::binary);
            shader << pipeline.code;
            BICORE_CHECK(shader);
        }
        // A warmed pipeline uses the same selection with no new error scopes.
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == 1 && pushes == scopes_before + 3);
        return;
    }

    const bool attempted = guard == Guard::rejection || guard == Guard::cold_output_flag ||
                           guard == Guard::cold_reader || guard == Guard::cold_view;
    BICORE_CHECK(pushes == scopes_before + (attempted ? 3 : 0));
    BICORE_CHECK(commands.dispatches.size() == 3);
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.timestamp_pairs.size() == 3);
#endif
    for (size_t i = 0; i < commands.dispatches.size(); ++i) {
        const auto & dispatch = commands.dispatches[i];
        const auto & slots = gpu.context->bind_group_cache.slots;
        const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
            return entry.group && entry.group.Get()->id == dispatch.group;
        });
        BICORE_CHECK(slot != slots.end());
        BICORE_CHECK(slot->pipeline.Get()->name ==
                     (i < 2 ? "mul_mat_id_vec_iq3_s_f32_independent_sg32_wg128" : "glu_swiglu_f32_split"));
        BICORE_CHECK(dispatch.x == (i < 2 ? 256u : 4u));
    }
}

static void all(const std::filesystem::path & directory = {}) {
    for (const auto guard :
         {Guard::ordinary, Guard::independent_prefix, Guard::shared_bank, Guard::reverse, Guard::non_apple,
          Guard::output_flag, Guard::overlap, Guard::rejection, Guard::cold_output_flag, Guard::raw_reader,
          Guard::raw_view, Guard::cold_reader, Guard::cold_view}) {
        run(guard, directory);
    }
}

} // namespace indexed_iq3s_swiglu_cases
