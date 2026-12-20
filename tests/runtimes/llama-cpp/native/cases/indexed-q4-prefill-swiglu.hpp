#pragma once

namespace indexed_q4_prefill_swiglu_cases {

enum class Guard {
    ordinary,
    reverse,
    split,
    non_apple,
    short_batch,
    long_batch,
    full_batch,
    shared_limit,
    input_alignment,
    input_alias,
    weight_alias,
    different_input,
    different_ids,
    raw_view,
    observed_gate,
    late_reader,
    cold_input,
    cold_subgroup,
    cold_split,
    cold_rebase,
    pipeline_reject,
    buffer_reject,
    precision,
    disjoint_weights,
    cold_width,
    variable_width,
    limited_x,
    cold_invocations,
    padded_grid,
};

static uint32_t expected_scratch_bytes(uint32_t tokens) {
    if (tokens == 32)
        return 4100;
    if (tokens == 36)
        return 4368;
    return 5208;
}

static void run(Guard guard, const std::filesystem::path & output, uint32_t requested_tokens,
                uint32_t workgroup = 256) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & global = *gpu.context->global_ctx;
    auto & caps = global.capabilities;
    auto & limits = caps.limits;
    global.vendor = guard == Guard::non_apple ? "intel" : "apple";
    caps.supports_subgroups = true;
    caps.supports_subgroup_matrix = false;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 512u * 1024 * 1024;
    limits.maxComputeWorkgroupSizeX = guard == Guard::limited_x ? 512 : workgroup;
    limits.maxComputeInvocationsPerWorkgroup = workgroup;
    limits.maxComputeWorkgroupStorageSize = guard == Guard::shared_limit ? 20736 : 32768;
    limits.maxStorageBuffersPerShaderStage = 8;
    limits.maxBindingsPerBindGroup = 16;
    limits.minStorageBufferOffsetAlignment = 256;
    const uint32_t count = guard == Guard::short_batch  ? 31
                           : guard == Guard::long_batch ? 33
                           : guard == Guard::full_batch ? 128
                                                        : requested_tokens;
    uint32_t live_tokens = count;
    const transfer_cases::Memory memory(ggml_init({256 * 1024, nullptr, true}), ggml_free);
    auto * ctx = memory.get();
    auto * gate_weight = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 2048, 512, 256);
    auto * up_weight = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 2048, 512, 256);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, count);
    auto * other_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, count);
    auto * router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, count);
    auto * ids = ggml_argsort_top_k(ctx, router, 8);
    auto * other_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, count);
    auto * gate = ggml_mul_mat_id(ctx, gate_weight, input, ids);
    auto * up = ggml_mul_mat_id(ctx, up_weight, guard == Guard::different_input ? other_input : input,
                                guard == Guard::different_ids ? other_ids : ids);
    auto * dst = ggml_swiglu_split(ctx, gate, up);
    ggml_set_output(dst);
    if (guard == Guard::observed_gate) {
        ggml_set_output(gate);
    }
    if (guard == Guard::precision) {
        BICORE_CHECK(ggml_prec_set_acc(gate, GGML_PREC_F32) && ggml_prec_set_acc(up, GGML_PREC_F32));
    }
    const auto address = [](size_t offset) { return reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offset); };
    const std::array roots{gate_weight, up_weight, input, ids->view_src, gate, up, dst, other_input, other_ids};
    const std::array<size_t, roots.size()> prefixes{144, 288, 16, 12, 28, 52, 84, 64, 36};
    std::array<ggml_backend_buffer, roots.size()> buffers{};
    std::vector<ggml_backend_webgpu_buffer_context> storage;
    storage.reserve(roots.size());
    for (size_t i = 0; i < roots.size(); ++i) {
        auto * raw = new WGPUBufferImpl;
        raw->logical_size = std::max<size_t>(ggml_nbytes(roots[i]) + 4096, 64 * 1024);
        raw->usage = WGPUBufferUsage_Storage;
        storage.emplace_back(wgpu::Buffer::Acquire(raw), "metadata-only indexed prefill", gpu.context->global_ctx);
        buffers[i].buft = &gpu.type;
        buffers[i].iface.get_base = ggml_backend_webgpu_buffer_get_base;
        buffers[i].context = &storage.back();
        buffers[i].size = raw->logical_size;
        roots[i]->buffer = &buffers[i];
        roots[i]->data = address(prefixes[i]);
    }
    BICORE_CHECK(ggml_backend_view_init(ids) == GGML_STATUS_SUCCESS);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, dst);
    const auto * first = std::find(graph->nodes, graph->nodes + graph->n_nodes, gate);
    BICORE_CHECK(first != graph->nodes + graph->n_nodes);
    const int start = int(first - graph->nodes), end = graph->n_nodes;
    auto slice = ggml_graph_view(graph, start, end);
    if (guard == Guard::reverse) {
        std::swap(slice.nodes[0], slice.nodes[1]);
    }
    const auto append_view = [&] {
        auto * view = ggml_view_tensor(ctx, gate);
        auto * observer = ggml_dup(ctx, view);
        ggml_set_output(observer);
        ggml_build_forward_expand(graph, observer);
    };
    if (guard == Guard::raw_view) {
        append_view();
    }
    auto * observer = guard == Guard::late_reader ? ggml_dup(ctx, dst) : nullptr;
    if (observer) {
        ggml_build_forward_expand(graph, observer);
    }
    const auto split = [&] {
        limits.maxStorageBufferBindingSize = 128u * 1024 * 1024;
        gate_weight->data = address(256);
        up_weight->data = address(512);
    };
    if (guard == Guard::split) {
        split();
    }
    if (guard == Guard::input_alignment) {
        input->data = address(20);
    }
    if (guard == Guard::input_alias) {
        storage[6].buffer = storage[2].buffer;
    }
    if (guard == Guard::weight_alias) {
        storage[1].buffer = storage[0].buffer;
    }
    if (guard == Guard::disjoint_weights) {
        const size_t bytes = ggml_nbytes(gate_weight);
        storage[0].buffer.Get()->logical_size = 2 * bytes + 4096;
        storage[1].buffer = storage[0].buffer;
        buffers[0].size = buffers[1].size = storage[0].buffer.Get()->logical_size;
        up_weight->data = address(bytes + 2304 + 288);
    }
    if (guard == Guard::cold_input) {
        on_wait_once = [&] { gate->src[1] = other_input; };
    }
    if (guard == Guard::cold_subgroup) {
        on_wait_once = [&] { caps.min_subgroup_size = 16; };
    }
    if (guard == Guard::cold_split) {
        on_wait_once = split;
    }
    if (guard == Guard::cold_rebase) {
        on_wait_once = [&] { up_weight->data = address(432); };
    }
    const auto resize = [&](uint32_t tokens) {
        BICORE_CHECK(tokens <= count);
        live_tokens = tokens;
        for (auto * tensor : {input, gate, up, dst}) {
            tensor->ne[2] = live_tokens;
            tensor->nb[3] = tensor->nb[2] * live_tokens;
        }
        ids->ne[1] = live_tokens;
    };
    if (guard == Guard::cold_width) {
        BICORE_CHECK(count == 36);
        on_wait_once = [&] { resize(32); };
    }
    if (guard == Guard::cold_invocations) {
        on_wait_once = [&] { limits.maxComputeInvocationsPerWorkgroup = 512; };
    }
    if (guard == Guard::late_reader) {
        on_wait_once = [&] { observer->src[0] = up; };
    }
    if (guard == Guard::pipeline_reject) {
        inject = WGPUErrorType_Validation;
    }
    if (guard == Guard::buffer_reject) {
        resources.buffer_error = [count](uint64_t bytes) {
            return bytes == expected_scratch_bytes(count) ? WGPUErrorType_OutOfMemory : WGPUErrorType_NoError;
        };
    }
    const bool supported =
        count == 32 || count == 36 || (workgroup == 1024 && count >= 9 && count <= 60 && count != 17 && count != 35);
    const bool eligible =
        supported && (guard == Guard::ordinary || guard == Guard::reverse || guard == Guard::cold_rebase ||
                      guard == Guard::disjoint_weights || guard == Guard::cold_width || guard == Guard::variable_width);
    WGPUBuffer scratch = nullptr;
    unsigned main_pipeline = 0, gather_pipeline = 0;
    // Prime with a short width, then reuse both pipelines and scratch at the largest width.
    constexpr uint32_t widths[] = {9, 60, 10, 18, 31, 33, 42, 43, 23, 24, 57, 12, 11, 9};
    const size_t attempts = guard == Guard::variable_width ? std::size(widths) : guard == Guard::cold_width ? 3 : 2;
    for (size_t iteration = 0; iteration < attempts; ++iteration) {
        if (guard == Guard::variable_width) {
            resize(widths[iteration]);
        }
        commands = {};
        if (guard == Guard::padded_grid) {
            // These widths would touch an extra descriptor on the final workgroup row.
            limits.maxComputeWorkgroupsPerDimension = 97;
        } else if (iteration) {
            // At eight workgroups per descriptor this makes a tight 2D rectangle.
            const uint32_t slots = live_tokens * 8;
            limits.maxComputeWorkgroupsPerDimension = slots <= 256 ? slots : 256 + (slots - 256) / 32;
        }
        const unsigned before_pushes = pushes;
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(!on_wait_once && futures.empty());
#ifndef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.maps == 0 && commands.copies == 0);
#endif
        const bool fused = eligible && (guard != Guard::cold_width || iteration > 0);
        const size_t expected = fused ? 2 : 5;
        if (commands.dispatches.size() != expected || commands.executed != expected) {
            std::cerr << "indexed prefill guard=" << int(guard) << " tokens=" << live_tokens
                      << " iteration=" << iteration << " expected=" << expected
                      << " recorded=" << commands.dispatches.size() << " executed=" << commands.executed << '\n';
        }
        BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.timestamp_pairs.size() == expected);
#endif
        if (guard == Guard::cold_width && iteration == 1) {
            BICORE_CHECK(pushes == before_pushes + 3 && commands.buffers_created == 1);
        } else if (iteration) {
            BICORE_CHECK(pushes == before_pushes && commands.buffers_created == 0);
        }
        const auto & cache = gpu.context->bind_group_cache.slots;
        for (size_t i = 0; i < commands.dispatches.size(); ++i) {
            const auto & command = commands.dispatches[i];
            const auto slot = std::find_if(cache.begin(), cache.end(), [&](const auto & value) {
                return value.group && value.group.Get()->id == command.group;
            });
            BICORE_CHECK(slot != cache.end());
            if (!output.empty()) {
                std::ofstream shader(output / (slot->pipeline.Get()->name + ".wgsl"));
                shader << slot->pipeline.Get()->code;
                BICORE_CHECK(bool(shader));
            }
            if (!fused) {
                BICORE_CHECK(!slot->pipeline.Get()->name.starts_with("indexed_q4_prefill_swiglu"));
                if (!output.empty() && guard == Guard::pipeline_reject && i == 1) {
                    std::ofstream shader(output /
                                         ("indexed-q4-prefill-stock-t" + std::to_string(live_tokens) + ".wgsl"));
                    shader << slot->pipeline.Get()->code;
                    BICORE_CHECK(bool(shader));
                }
                continue;
            }
            const bool gather = i == 0;
            const bool variable = live_tokens != 32 && live_tokens != 36;
            const std::string suffix = variable ? "e256_variable" : "e256_t" + std::to_string(live_tokens);
            BICORE_CHECK(slot->pipeline.Get()->name == (gather ? "indexed_q4_prefill_swiglu_gather_" + suffix
                                                               : "indexed_q4_prefill_swiglu_" + suffix + "_m64_wg128"));
            const auto & bindings = slot->bindings;
            BICORE_CHECK(bindings.size() == (gather ? 5 : 7));
            const auto & positions = bindings[gather ? 1 : 3];
            const auto & tiles = bindings[gather ? 2 : 4];
            const uint32_t slots = live_tokens * 8;
            const uint32_t max_tiles = slots <= 256 ? slots : 256 + (slots - 256) / 32;
            BICORE_CHECK(positions.buffer.Get() == tiles.buffer.Get() && positions.offset == 0 &&
                         positions.size == 4 * slots && tiles.offset == ((4 * slots + 255) / 256) * 256 &&
                         tiles.size == 4 + 12 * max_tiles &&
                         positions.buffer.Get()->bytes.size() == expected_scratch_bytes(live_tokens));
            BICORE_CHECK(!scratch || positions.buffer.Get() == scratch);
            scratch = positions.buffer.Get();
            if (gather) {
                BICORE_CHECK(!gather_pipeline || gather_pipeline == slot->pipeline.Get()->id);
                gather_pipeline = slot->pipeline.Get()->id;
                const auto header = variable ? "@workgroup_size(1024u)" : "@workgroup_size(256u)";
                BICORE_CHECK(slot->pipeline.Get()->code.find(header) != std::string::npos);
                BICORE_CHECK(command.x == 1 && command.y == 1 && command.z == 1);
                const std::array<uint32_t, 7> params{3, 21, 256, 8, live_tokens, 256, 512};
                const auto & uniform = bindings.back();
                BICORE_CHECK(std::memcmp(uniform.buffer.Get()->bytes.data() + uniform.offset, params.data(),
                                         sizeof(params)) == 0);
            } else {
                BICORE_CHECK(!main_pipeline || main_pipeline == slot->pipeline.Get()->id);
                main_pipeline = slot->pipeline.Get()->id;
                uint32_t x, y;
                compute_2d_workgroups(8 * max_tiles, limits.maxComputeWorkgroupsPerDimension, x, y);
                BICORE_CHECK(command.x == x && command.y == y && command.z == 1);
                BICORE_CHECK(command.x * command.y == 8 * max_tiles);
                if (iteration) {
                    BICORE_CHECK(command.y == 8);
                }
                const std::array bound{gate_weight, input, dst, up_weight};
                constexpr std::array<size_t, 4> indices{0, 1, 2, 5};
                for (size_t j = 0; j < bound.size(); ++j) {
                    const auto & actual = bindings[indices[j]];
                    BICORE_CHECK(actual.buffer.Get() == ggml_webgpu_tensor_buf(bound[j]).Get() &&
                                 actual.offset == ggml_webgpu_tensor_align_offset(gpu.context, bound[j]) &&
                                 actual.size == ggml_webgpu_tensor_binding_size(gpu.context, bound[j]));
                }
                const auto & uniform = bindings.back();
                const uint32_t up_offset = guard == Guard::cold_rebase ? 3 : 2;
                const std::array<uint32_t, 14> params{1,           4, 21, 2048, 512,  256,  8,
                                                      live_tokens, 1, 8,  2048, 4096, 2048, up_offset};
                BICORE_CHECK(std::memcmp(uniform.buffer.Get()->bytes.data() + uniform.offset, params.data(),
                                         sizeof(params)) == 0);
            }
        }
    }
    resources.buffer_error = {};
}

static void all(const std::filesystem::path & output) {
    if (!output.empty()) {
        std::filesystem::create_directories(output);
    }
    for (const auto guard :
         {Guard::ordinary,        Guard::reverse,       Guard::split,         Guard::non_apple,
          Guard::short_batch,     Guard::long_batch,    Guard::full_batch,    Guard::shared_limit,
          Guard::input_alignment, Guard::input_alias,   Guard::weight_alias,  Guard::different_input,
          Guard::different_ids,   Guard::raw_view,      Guard::observed_gate, Guard::late_reader,
          Guard::cold_input,      Guard::cold_subgroup, Guard::cold_split,    Guard::cold_rebase,
          Guard::pipeline_reject, Guard::buffer_reject, Guard::precision,     Guard::disjoint_weights}) {
        run(guard, output, 32);
        run(guard, output, 36);
    }
    for (const uint32_t tokens : {9u, 10u, 11u, 17u, 35u, 37u, 61u}) {
        run(Guard::ordinary, output, tokens);
    }
    run(Guard::cold_width, output, 36);
    BICORE_CHECK(!webgpu_indexed_q4_prefill_swiglu::supported_tokens(8));
    for (uint32_t tokens = 9; tokens <= 61; ++tokens) {
        run(Guard::ordinary, output, tokens, 1024);
    }
    run(Guard::variable_width, output, 60, 1024);
    run(Guard::padded_grid, output, 32);
    run(Guard::padded_grid, output, 36);
    run(Guard::padded_grid, output, 60, 1024);
    run(Guard::ordinary, output, 18, 512);
    for (const auto guard :
         {Guard::limited_x, Guard::cold_invocations, Guard::reverse, Guard::cold_rebase, Guard::non_apple,
          Guard::shared_limit, Guard::input_alignment, Guard::weight_alias, Guard::observed_gate, Guard::late_reader,
          Guard::cold_subgroup, Guard::precision, Guard::pipeline_reject, Guard::buffer_reject, Guard::split}) {
        run(guard, output, 18, 1024);
    }
    std::cout << "indexed Q4 prefill SwiGLU selection, reentry, resource and dispatch contracts passed\n";
}

} // namespace indexed_q4_prefill_swiglu_cases
