#pragma once

namespace indexed_q4_swiglu_cases {

enum class Guard {
    ordinary,
    reverse,
    different_input,
    different_ids,
    observed_gate,
    raw_view,
    final_view,
    input_alias,
    weight_alias,
    disjoint_weights,
    split_weights,
    subgroup_range,
    truncated,
    rejection,
    cold_input,
    cold_raw_view,
    cold_reader,
    cold_rebase,
    cold_subgroup,
    cold_split,
    width_fallback,
    packed,
    packed_missing_feature,
    packed_rejected,
    packed_cold_unaligned,
    packed_non_apple,
    raw_misaligned_weight,
    raw_cold_misaligned_weight,
};

static void run(Guard guard, const std::filesystem::path & output, uint32_t tokens = 1) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & caps = gpu.context->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = true;
    caps.supports_dot_product = guard != Guard::packed_missing_feature;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 512u * 1024 * 1024;

    const auto memory = transfer_cases::Memory(ggml_init({256 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * gate_weight = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 2048, 512, 256);
    auto * up_weight = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 2048, 512, 256);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, tokens);
    auto * other_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, tokens);
    auto * router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, tokens);
    auto * ids = ggml_argsort_top_k(ctx, router, 8);
    auto * other_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, tokens);
    auto * gate = ggml_mul_mat_id(ctx, gate_weight, input, ids);
    auto * up = ggml_mul_mat_id(ctx, up_weight, guard == Guard::different_input ? other_input : input,
                                guard == Guard::different_ids ? other_ids : ids);
    auto * dst = ggml_swiglu_split(ctx, gate, up);
    ggml_set_output(dst);
    if (guard == Guard::observed_gate) {
        ggml_set_output(gate);
    }
    const uint64_t id_bytes = (tokens - 1) * 256 * sizeof(int32_t) + 8 * sizeof(int32_t);
    BICORE_CHECK(ids->view_src && ids->nb[1] == 256 * sizeof(int32_t) && ggml_nbytes(ids) == id_bytes);

    const std::array roots{gate_weight, up_weight, input, ids->view_src, gate, up, dst, other_input, other_ids};
    const bool aligned_input = guard == Guard::packed || guard == Guard::packed_missing_feature ||
                               guard == Guard::packed_rejected || guard == Guard::packed_cold_unaligned ||
                               guard == Guard::packed_non_apple || guard == Guard::raw_misaligned_weight ||
                               guard == Guard::raw_cold_misaligned_weight;
    if (aligned_input) {
        gpu.context->global_ctx->vendor = guard == Guard::packed_non_apple ? "intel" : "apple";
    }
    const size_t input_prefix = aligned_input ? 16 : 20;
    const std::array<size_t, roots.size()> prefixes{144, 288, input_prefix, 12, 28, 52, 84, 68, 36};
    std::array<ggml_backend_buffer, roots.size()> buffers{};
    std::vector<ggml_backend_webgpu_buffer_context> storage;
    storage.reserve(roots.size());
    const auto address = [](size_t offset) { return reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offset); };
    for (size_t i = 0; i < roots.size(); ++i) {
        auto * raw = new WGPUBufferImpl;
        raw->logical_size = std::max<size_t>(ggml_nbytes(roots[i]) + 1024, 64 * 1024);
        raw->usage = WGPUBufferUsage_Storage;
        storage.emplace_back(wgpu::Buffer::Acquire(raw), "metadata-only indexed Q4 SwiGLU", gpu.context->global_ctx);
        buffers[i].buft = &gpu.type;
        buffers[i].iface.get_base = ggml_backend_webgpu_buffer_get_base;
        buffers[i].context = &storage.back();
        buffers[i].size = raw->logical_size;
        roots[i]->buffer = &buffers[i];
        roots[i]->data = address(prefixes[i]);
    }
    BICORE_CHECK(ggml_backend_view_init(ids) == GGML_STATUS_SUCCESS);
    auto * layout = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(layout, dst);
    const auto * first = std::find(layout->nodes, layout->nodes + layout->n_nodes, gate);
    BICORE_CHECK(first != layout->nodes + layout->n_nodes);
    const int start = int(first - layout->nodes);
    const int stop = layout->n_nodes;
    auto slice = ggml_graph_view(layout, start, stop - int(guard == Guard::truncated));
    BICORE_CHECK(slice.nodes[0] == gate && slice.nodes[1] == up);
    if (guard == Guard::reverse) {
        std::swap(slice.nodes[0], slice.nodes[1]);
    }
    const auto append_reader = [&](ggml_tensor * root) {
        auto * view = ggml_view_tensor(ctx, root);
        BICORE_CHECK(view->view_src == root && !view->src[0]);
        auto * observer = ggml_dup(ctx, view);
        ggml_set_output(observer);
        ggml_build_forward_expand(layout, observer);
        BICORE_CHECK(ggml_graph_n_nodes(layout) > stop);
    };
    if (guard == Guard::raw_view || guard == Guard::final_view) {
        append_reader(guard == Guard::raw_view ? gate : dst);
    }
    ggml_tensor * outside_reader = nullptr;
    if (guard == Guard::cold_reader) {
        outside_reader = ggml_dup(ctx, dst);
        ggml_build_forward_expand(layout, outside_reader);
        BICORE_CHECK(ggml_graph_n_nodes(layout) > stop);
    }
    if (guard == Guard::input_alias) {
        storage[6].buffer = storage[2].buffer;
    }
    if (guard == Guard::weight_alias) {
        storage[1].buffer = storage[0].buffer;
    }
    if (guard == Guard::disjoint_weights) {
        // Loader banks can share one physical buffer. Keep the entire aligned
        // binding intervals disjoint, including each quantized rebase prefix.
        const size_t bank_bytes = ggml_nbytes(gate_weight);
        storage[0].buffer.Get()->logical_size = 2 * bank_bytes + 4096;
        storage[1].buffer = storage[0].buffer;
        buffers[0].size = buffers[1].size = storage[0].buffer.Get()->logical_size;
        up_weight->data = address(bank_bytes + 2304 + 288);
        BICORE_CHECK(gate_weight->buffer != up_weight->buffer &&
                     ggml_webgpu_tensor_buf(gate_weight).Get() == ggml_webgpu_tensor_buf(up_weight).Get());
    }
    const auto split_weights = [&] {
        limits.maxStorageBufferBindingSize = 128u * 1024 * 1024;
        gate_weight->data = address(tokens == 1 ? 0 : 256);
        up_weight->data = address(tokens == 1 ? 0 : 512);
    };
    if (guard == Guard::split_weights) {
        split_weights();
    }
    if (guard == Guard::subgroup_range) {
        caps.min_subgroup_size = 8;
    }

    if (guard == Guard::ordinary && tokens == 1) {
        using webgpu_indexed_q4_swiglu::match;
        BICORE_CHECK(match(slice, 0));
        for (const auto * node : {gate, up}) {
            BICORE_CHECK(!ggml_get_src_scale(node, 0) && !ggml_get_src_scale(node, 1));
        }
        auto * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        for (auto * projection : {gate, up}) {
            for (int source : {3, 4}) {
                projection->src[source] = scale;
                BICORE_CHECK(!match(slice, 0));
                projection->src[source] = nullptr;
            }
            projection->op_params[0] = 1;
            BICORE_CHECK(!match(slice, 0));
            projection->op_params[0] = 0;
        }
        const auto reject_dimension = [&](int64_t & field, int64_t value) {
            const auto before = field;
            field = value;
            BICORE_CHECK(!match(slice, 0));
            field = before;
        };
        reject_dimension(gate_weight->ne[0], 1792);
        reject_dimension(up_weight->ne[1], 508);
        reject_dimension(gate_weight->ne[2], 128);
        reject_dimension(up_weight->ne[3], 2);
        reject_dimension(input->ne[1], 8);
        reject_dimension(dst->ne[2], 2);
        reject_dimension(ids->ne[0], 7);
        const auto precision = ggml_get_op_params_i32(dst, 0);
        ggml_set_op_params_i32(dst, 0, GGML_GLU_OP_SWIGLU_OAI);
        BICORE_CHECK(!match(slice, 0));
        ggml_set_op_params_i32(dst, 0, precision);
        BICORE_CHECK(match(slice, 0));

        webgpu_fusion_view_sources views(slice);
        const auto check_plan = [&] { return webgpu_indexed_q4_swiglu::plan(gpu.context, slice, 0, views); };
        BICORE_CHECK(check_plan());
        const auto reject_limit = [&](auto & field, auto value) {
            const auto before = field;
            field = value;
            BICORE_CHECK(!check_plan());
            field = before;
        };
        reject_limit(limits.maxStorageBuffersPerShaderStage, 4u);
        reject_limit(limits.maxBindingsPerBindGroup, 5u);
        reject_limit(limits.maxComputeWorkgroupSizeX, 127u);
        reject_limit(limits.maxComputeInvocationsPerWorkgroup, 127u);
        reject_limit(limits.maxStorageBufferBindingSize, 128u * 1024 * 1024);
        reject_limit(limits.maxUniformBufferBindingSize, uint64_t(gpu.context->param_arena.slot_size - 1));
        const auto bank_size = storage[0].buffer.Get()->logical_size;
        storage[0].buffer.Get()->logical_size = prefixes[0] + ggml_nbytes(gate_weight) - 4;
        BICORE_CHECK(!check_plan());
        storage[0].buffer.Get()->logical_size = bank_size;
        const auto old_data = gate_weight->data;
        gate_weight->data = address(2);
        BICORE_CHECK(!check_plan());
        gate_weight->data = old_data;
        const auto stride = up_weight->nb[1];
        up_weight->nb[1] += 144;
        BICORE_CHECK(!check_plan());
        up_weight->nb[1] = stride;
        BICORE_CHECK(check_plan());
    }
    if (guard == Guard::ordinary && tokens > 1) {
        webgpu_fusion_view_sources views(slice);
        const auto check_plan = [&] { return webgpu_indexed_q4_swiglu::plan(gpu.context, slice, 0, views); };
        BICORE_CHECK(check_plan());
        for (const uint64_t invalid_stride : {uint64_t(28), uint64_t(33), uint64_t(UINT32_MAX - 3)}) {
            const auto saved_stride = ids->nb[1];
            ids->nb[1] = size_t(invalid_stride);
            BICORE_CHECK(!check_plan());
            ids->nb[1] = saved_stride;
        }
        const auto saved_size = storage[3].buffer.Get()->logical_size;
        storage[3].buffer.Get()->logical_size = prefixes[3] + id_bytes - 4;
        BICORE_CHECK(!check_plan());
        storage[3].buffer.Get()->logical_size = saved_size;
        BICORE_CHECK(check_plan());
    }
    if (guard == Guard::split_weights && tokens > 1) {
        webgpu_fusion_view_sources views(slice);
        const auto check_plan = [&] { return webgpu_indexed_q4_swiglu::plan(gpu.context, slice, 0, views); };
        BICORE_CHECK(check_plan());
        const auto saved_limit = limits.maxStorageBuffersPerShaderStage;
        limits.maxStorageBuffersPerShaderStage = 6;
        BICORE_CHECK(!check_plan());
        limits.maxStorageBuffersPerShaderStage = saved_limit;
        const auto saved_data = up_weight->data;
        up_weight->data = address(512 + 144);
        BICORE_CHECK(!check_plan());
        up_weight->data = saved_data;
        const auto saved_bank = storage[1].buffer;
        storage[1].buffer = storage[0].buffer;
        BICORE_CHECK(!check_plan());
        storage[1].buffer = saved_bank;
        const auto saved_size = saved_bank.Get()->logical_size;
        saved_bank.Get()->logical_size = 512 + ggml_nbytes(up_weight) - 4;
        BICORE_CHECK(!check_plan());
        saved_bank.Get()->logical_size = saved_size;
        BICORE_CHECK(check_plan());
    }

    if (guard == Guard::packed) {
        using namespace webgpu_indexed_q4_swiglu;
        webgpu_fusion_view_sources views(slice);
        const auto aligned = plan(gpu.context, slice, 0, views);
        BICORE_CHECK(aligned && aligned->can_use_raw_vec2(caps));
        const auto maximum = limits.maxComputeWorkgroupsPerDimension;
        limits.maxComputeWorkgroupsPerDimension = 31;
        BICORE_CHECK(!aligned->can_use_raw_vec2(caps) && aligned->can_use_packed_activation(caps));
        limits.maxComputeWorkgroupsPerDimension = 32;
        BICORE_CHECK(aligned->can_use_raw_vec2(caps));
        limits.maxComputeWorkgroupsPerDimension = maximum;
        for (const auto index : {0, 2}) {
            auto wrong_offset = *aligned;
            wrong_offset.bindings[index].offset += 4;
            BICORE_CHECK(wrong_offset.can_use_packed_activation(caps) && !wrong_offset.can_use_raw_vec2(caps));
            auto wrong_size = *aligned;
            wrong_size.bindings[index].size -= 4;
            BICORE_CHECK(wrong_size.can_use_packed_activation(caps) && !wrong_size.can_use_raw_vec2(caps));
        }
    }
    const auto misalign_weight = [&] {
        limits.minStorageBufferOffsetAlignment = 4;
        up_weight->data = address(292);
    };
    if (guard == Guard::raw_misaligned_weight) {
        misalign_weight();
    }
    if (guard == Guard::raw_cold_misaligned_weight) {
        on_wait_once = misalign_weight;
    }
    const auto before = pushes;
    if (guard == Guard::rejection || guard == Guard::packed_rejected) {
        inject = WGPUErrorType_Validation;
    }
    if (guard == Guard::packed_cold_unaligned) {
        on_wait_once = [&] { input->data = address(20); };
    }
    if (guard == Guard::cold_input) {
        on_wait_once = [&] { gate->src[1] = other_input; };
    }
    if (guard == Guard::cold_raw_view) {
        on_wait_once = [&] { append_reader(gate); };
    }
    if (guard == Guard::cold_reader) {
        on_wait_once = [&] { outside_reader->src[0] = up; };
    }
    if (guard == Guard::cold_rebase) {
        on_wait_once = [&] { up_weight->data = address(432); };
    }
    if (guard == Guard::cold_subgroup) {
        on_wait_once = [&] { caps.min_subgroup_size = 8; };
    }
    if (guard == Guard::cold_split) {
        on_wait_once = split_weights;
    }
    const bool ready = guard == Guard::ordinary || guard == Guard::reverse || guard == Guard::final_view ||
                       guard == Guard::cold_rebase || guard == Guard::disjoint_weights || aligned_input ||
                       (guard == Guard::split_weights && tokens > 1);
    unsigned fused_pipeline = 0;
    for (unsigned iteration = 0; iteration < 2; ++iteration) {
        if (iteration) {
            limits.maxComputeWorkgroupsPerDimension = 97;
        }
        commands = {};
        const bool fused = ready || (guard == Guard::cold_split && iteration > 0);
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        const size_t expected = fused ? 1 : tokens > 1 ? 5 : guard == Guard::truncated ? 2 : 3;
        BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
        BICORE_CHECK(!on_wait_once && futures.empty());
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.timestamp_pairs.size() == expected);
#endif
        const auto & slots = gpu.context->bind_group_cache.slots;
        for (size_t i = 0; i < commands.dispatches.size(); ++i) {
            const auto & command = commands.dispatches[i];
            const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & value) {
                return value.group && value.group.Get()->id == command.group;
            });
            BICORE_CHECK(slot != slots.end());
            if (!output.empty()) {
                std::ofstream shader(output / (slot->pipeline.Get()->name + ".wgsl"));
                shader << slot->pipeline.Get()->code;
                BICORE_CHECK(bool(shader));
            }
            if (!fused) {
                const auto & name = slot->pipeline.Get()->name;
                if (i == expected - 1 && guard != Guard::truncated) {
                    BICORE_CHECK(name == "glu_swiglu_f32_split");
                } else if (tokens > 1) {
                    BICORE_CHECK(name.starts_with(i % 2 == 0 ? "mul_mat_id_gather" : "mul_mat_id_q4_K_f32"));
                } else if (guard == Guard::split_weights) {
                    BICORE_CHECK(name == "mul_mat_id_vec_q4_K_f32_independent_sg32_wg128_split_weights");
                } else {
                    BICORE_CHECK(name == "mul_mat_id_vec_q4_K_f32_independent_sg32_wg128");
                }
                continue;
            }
            const bool split = guard == Guard::split_weights || guard == Guard::cold_split;
            const bool packed = guard == Guard::packed || guard == Guard::packed_rejected ||
                                guard == Guard::packed_non_apple || guard == Guard::raw_misaligned_weight ||
                                guard == Guard::raw_cold_misaligned_weight;
            std::string name = packed ? "indexed_q4_swiglu_r8_sg32_wg128_packed" : "indexed_q4_swiglu_r4_sg32_wg128";
            if (guard == Guard::packed) {
                name = "indexed_q4_swiglu_r2_sg32_wg64_packed_raw_vec2";
            }
            if (tokens > 1) {
                name += "_short_batch";
            }
            if (split) {
                name += "_split_weights";
            }
            BICORE_CHECK(slot->pipeline.Get()->name == name);
            const size_t storage_bindings = split ? 7 : 5;
            BICORE_CHECK(slot->bindings.size() == storage_bindings + 1);
            uint32_t gx, gy;
            const uint32_t groups = guard == Guard::packed ? 1024 : packed ? 128 : 256;
            compute_2d_workgroups(groups * tokens, limits.maxComputeWorkgroupsPerDimension, gx, gy);
            BICORE_CHECK(command.x == gx && command.y == gy && command.z == 1);
            if (iteration && ready) {
                BICORE_CHECK(slot->pipeline.Get()->id == fused_pipeline);
            }
            fused_pipeline = slot->pipeline.Get()->id;
            const std::array bound{gate_weight, input, up_weight, dst, ids};
            const size_t split_bytes = ggml_nbytes(gate_weight) / 2;
            for (size_t j = 0; j < bound.size(); ++j) {
                const auto & entry = slot->bindings[j];
                BICORE_CHECK(entry.binding_index == j && entry.buffer.Get() == ggml_webgpu_tensor_buf(bound[j]).Get());
                BICORE_CHECK(entry.offset == ggml_webgpu_tensor_align_offset(gpu.context, bound[j]));
                const bool split_bank = split && (j == 0 || j == 2);
                BICORE_CHECK(entry.size ==
                             (split_bank ? split_bytes : ggml_webgpu_tensor_binding_size(gpu.context, bound[j])));
                if (split_bank) {
                    const size_t high_index = j == 0 ? 5 : 6;
                    const auto & high = slot->bindings[high_index];
                    BICORE_CHECK(high.binding_index == high_index && high.buffer.Get() == entry.buffer.Get());
                    BICORE_CHECK(high.offset == entry.offset + split_bytes && high.size == split_bytes);
                }
            }
            const bool small_alignment =
                guard == Guard::raw_misaligned_weight || guard == Guard::raw_cold_misaligned_weight;
            const uint32_t up_offset = small_alignment ? 0u : guard == Guard::cold_rebase ? 3u : 2u;
            const uint32_t input_offset = small_alignment                         ? 0u
                                          : guard == Guard::packed_cold_unaligned ? 5u
                                                                                  : uint32_t(input_prefix / 4);
            const std::array<uint32_t, 15> expected_params{split || small_alignment ? 0u : 1u,
                                                           input_offset,
                                                           small_alignment ? 0u : 21u,
                                                           512,
                                                           8,
                                                           2048,
                                                           8,
                                                           2048,
                                                           4096,
                                                           split ? 0u : up_offset,
                                                           small_alignment ? 0u : 3u,
                                                           256,
                                                           tokens,
                                                           256,
                                                           uint32_t(split_bytes / 4)};
            const auto & uniform = slot->bindings.back();
            BICORE_CHECK(uniform.binding_index == storage_bindings);
            const size_t uniform_words = split ? 15 : tokens > 1 ? 14 : 12;
            BICORE_CHECK(std::memcmp(uniform.buffer.Get()->bytes.data() + uniform.offset, expected_params.data(),
                                     uniform_words * sizeof(uint32_t)) == 0);
        }
    }
    const bool attempted = ready || guard == Guard::rejection || guard == Guard::cold_input ||
                           guard == Guard::cold_raw_view || guard == Guard::cold_reader ||
                           guard == Guard::cold_subgroup;
    const bool two_attempts = guard == Guard::cold_split || guard == Guard::packed_rejected ||
                              guard == Guard::packed_cold_unaligned || guard == Guard::raw_cold_misaligned_weight;
    BICORE_CHECK(pushes == before + (two_attempts ? 6 : attempted ? 3 : 0));
}

static void all(const std::filesystem::path & output = {}) {
    if (!output.empty()) {
        std::filesystem::create_directories(output);
    }
    for (const auto guard :
         {Guard::ordinary, Guard::reverse, Guard::different_input, Guard::different_ids, Guard::observed_gate,
          Guard::raw_view, Guard::final_view, Guard::input_alias, Guard::weight_alias, Guard::disjoint_weights,
          Guard::split_weights, Guard::subgroup_range, Guard::truncated, Guard::rejection, Guard::cold_input,
          Guard::cold_raw_view, Guard::cold_rebase, Guard::cold_subgroup}) {
        run(guard, output);
    }
    for (const uint32_t tokens : {2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
        run(Guard::ordinary, output, tokens);
        run(Guard::split_weights, output, tokens);
    }
    run(Guard::width_fallback, output, 9);
    for (const auto guard : {Guard::different_ids, Guard::rejection, Guard::cold_split, Guard::cold_reader}) {
        run(guard, output, 4);
    }
    run(Guard::rejection, output, 8);
    run(Guard::cold_split, output, 8);
    run(Guard::packed, output);
    run(Guard::packed_missing_feature, output);
    run(Guard::packed_rejected, output);
    run(Guard::packed_cold_unaligned, output);
    run(Guard::packed_non_apple, output);
    run(Guard::raw_misaligned_weight, output);
    run(Guard::raw_cold_misaligned_weight, output);
    std::cout << "indexed Q4 SwiGLU closure, binding, cache, cold-yield and dispatch contracts passed\n";
}

} // namespace indexed_q4_swiglu_cases
