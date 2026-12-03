namespace indexed_iq3s_coacc_cases {

enum class guard { none, split, alias, storage_count, reject, cold_rebase };

static void run(uint32_t subgroup, guard mode) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & caps = gpu.context->global_ctx->capabilities;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = subgroup;
    caps.limits.maxStorageBufferBindingSize = 512u * 1024 * 1024;
    caps.limits.maxBufferSize = caps.limits.maxStorageBufferBindingSize;

    transfer_cases::Memory memory(ggml_init({256 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * wa = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 2560, 640, 512);
    auto * wb = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 2560, 640, 512);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2560, 1, 1);
    auto * late_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2560, 1, 1);
    auto * router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1);
    auto * ids = ggml_argsort_top_k(ctx, router, 10);
    auto * a = ggml_mul_mat_id(ctx, wa, x, ids);
    auto * b = ggml_mul_mat_id(ctx, wb, x, ids);
    BICORE_CHECK(ids->view_src && ids->nb[1] == 512 * sizeof(int32_t) && ggml_nbytes(ids) == 40);

    const std::array<ggml_tensor *, 7> roots{wa, wb, x, ids->view_src, a, b, late_x};
    const std::array<size_t, 7> prefixes{220, 440, 20, 12, 28, 52, 68};
    std::array<ggml_backend_buffer, roots.size()> wrappers{};
    std::vector<ggml_backend_webgpu_buffer_context> storage;
    storage.reserve(roots.size());
    const auto address = [](size_t offset) { return reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offset); };
    for (size_t i = 0; i < roots.size(); ++i) {
        auto * raw = new WGPUBufferImpl;
        raw->logical_size = ggml_nbytes(roots[i]) + 1024;
        raw->usage = WGPUBufferUsage_Storage;
        storage.emplace_back(wgpu::Buffer::Acquire(raw), "metadata-only IQ3_S pair", gpu.context->global_ctx);
        wrappers[i].buft = &gpu.type;
        wrappers[i].iface.get_base = ggml_backend_webgpu_buffer_get_base;
        wrappers[i].context = &storage.back();
        wrappers[i].size = raw->logical_size;
        roots[i]->buffer = &wrappers[i];
        roots[i]->data = address(prefixes[i]);
    }
    BICORE_CHECK(ggml_backend_view_init(ids) == GGML_STATUS_SUCCESS);
    auto * layout = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(layout, a);
    ggml_build_forward_expand(layout, b);
    const int end = ggml_graph_n_nodes(layout);
    const int start = end - 2;
    auto slice = ggml_graph_view(layout, start, mode == guard::split ? start + 1 : end);
    BICORE_CHECK(slice.nodes[0] == a && layout->nodes[start + 1] == b);
    if (mode == guard::alias) {
        storage[1].buffer = storage[0].buffer;
        BICORE_CHECK(wa->buffer != wb->buffer && storage[0].buffer.Get() == storage[1].buffer.Get());
    }
    if (mode == guard::storage_count) {
        caps.limits.maxStorageBuffersPerShaderStage = 5;
    }

    const unsigned scope_count = pushes;
    if (mode == guard::reject) {
        inject = WGPUErrorType_Validation;
        on_wait_once = [&] { a->src[1] = late_x; };
    }
    if (mode == guard::cold_rebase) {
        on_wait_once = [&] { wb->data = address(prefixes[1] + 220); };
    }

    const auto dispatch = [&](bool fused, bool reverse = false) {
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        const size_t expected = fused || mode == guard::split ? 1 : 2;
        BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.timestamp_pairs.size() == expected);
#endif
        const auto & slots = gpu.context->bind_group_cache.slots;
        const auto pipeline_at = [&](size_t index) -> const webgpu_bind_group_cache::slot & {
            const auto & command = commands.dispatches[index];
            const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
                return entry.group && entry.group.Get()->id == command.group;
            });
            BICORE_CHECK(slot != slots.end());
            uint32_t x_groups, y_groups;
            const uint32_t groups = subgroup == 16 ? 200 : 400;
            compute_2d_workgroups(groups, caps.limits.maxComputeWorkgroupsPerDimension, x_groups, y_groups);
            BICORE_CHECK(command.x == x_groups && command.y == y_groups && command.z == 1);
            return *slot;
        };
        const std::string suffix = "_sg" + std::to_string(subgroup) + "_wg128";
        const auto & slot = pipeline_at(0);
        if (!fused) {
            BICORE_CHECK(slot.bindings.size() == 5);
            for (size_t i = 0; i < expected; ++i) {
                BICORE_CHECK(pipeline_at(i).pipeline.Get()->name == "mul_mat_id_vec_iq3_s_f32_independent" + suffix);
            }
            const auto * actual_input = a->src[1];
            BICORE_CHECK(slot.bindings[1].buffer.Get() == ggml_webgpu_tensor_buf(actual_input).Get());
            return slot.pipeline.Get()->id;
        }

        BICORE_CHECK(slot.pipeline.Get()->name == "mul_mat_id_vec_iq3_s_f32_pair_r4" + suffix);
        BICORE_CHECK(slot.bindings.size() == 7);
        const std::array<const ggml_tensor *, 6> bound{reverse ? wb : wa, reverse ? wa : wb, x, ids,
                                                       reverse ? b : a,   reverse ? a : b};
        for (size_t i = 0; i < bound.size(); ++i) {
            const auto & entry = slot.bindings[i];
            BICORE_CHECK(entry.binding_index == i && entry.buffer.Get() == ggml_webgpu_tensor_buf(bound[i]).Get() &&
                         entry.offset == ggml_webgpu_tensor_align_offset(gpu.context, bound[i]) &&
                         entry.size == ggml_webgpu_tensor_binding_size(gpu.context, bound[i]));
        }
        BICORE_CHECK(slot.bindings[3].size == prefixes[3] + 40);
        const uint32_t wb_offset = mode == guard::cold_rebase ? 6 : 4;
        const std::array<uint32_t, 15> expected_params{
            reverse ? wb_offset : 2u,
            5,
            3,
            reverse ? 13u : 7u,
            2560,
            640,
            512,
            10,
            1,
            10,
            2560,
            6400,
            2560,
            reverse ? 2u : wb_offset,
            reverse ? 7u : 13u,
        };
        const auto & uniform = slot.bindings.back();
        const auto & bytes = uniform.buffer.Get()->bytes;
        BICORE_CHECK(uniform.binding_index == 6 && uniform.offset + sizeof(expected_params) <= bytes.size());
        BICORE_CHECK(std::memcmp(bytes.data() + uniform.offset, expected_params.data(), sizeof(expected_params)) == 0);
        return slot.pipeline.Get()->id;
    };

    const bool fused = mode == guard::none || mode == guard::cold_rebase;
    const auto first = dispatch(fused);
    BICORE_CHECK(!on_wait_once && futures.empty());
    if (fused || mode == guard::reject) {
        BICORE_CHECK(pushes == scope_count + 3);
        if (mode == guard::reject) {
            BICORE_CHECK(inject == WGPUErrorType_NoError && a->src[1] == late_x);
            a->src[1] = x;
        }
        if (fused) {
            caps.limits.maxComputeWorkgroupsPerDimension = 97;
            std::swap(slice.nodes[0], slice.nodes[1]);
        }
        BICORE_CHECK(dispatch(fused, fused) == first && pushes == scope_count + 3);
    } else {
        BICORE_CHECK(pushes == scope_count);
    }
}

static void all() {
    run(16, guard::none);
    run(32, guard::cold_rebase);
    run(16, guard::split);
    run(16, guard::alias);
    run(16, guard::storage_count);
    run(32, guard::reject);
}

} // namespace indexed_iq3s_coacc_cases
