#pragma once

namespace depth_mix_cases {

enum class Guard { ordinary, graph_output, external_consumer };

struct Mix {
    ggml_tensor * normalized;
    ggml_tensor * probabilities;
    ggml_tensor * output;
};

static ggml_tensor * input(ggml_context * ctx, int rows) {
    auto * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2304, rows);
    ggml_set_input(tensor);
    return tensor;
}

static Mix mix(ggml_context * ctx, ggml_tensor * current, int depth, int queries) {
    auto * stack = ggml_reshape_3d(ctx, current, 2304, 1, 1);
    for (int i = 1; i < depth; ++i) {
        auto * earlier = ggml_reshape_3d(ctx, input(ctx, 1), 2304, 1, 1);
        stack = ggml_concat(ctx, earlier, stack, 1);
    }
    auto * normalized = ggml_rms_norm(ctx, stack, 1e-6f);
    auto * query = input(ctx, queries);
    auto * expanded = ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2304, queries, 1));
    auto * scores = ggml_mul_mat(ctx, normalized, expanded);
    auto * probabilities = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt(2304.0f), 0.0f);
    auto * output = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, normalized)), probabilities);
    ggml_set_output(output);
    return {normalized, probabilities, output};
}

static void check_grid(const RecordedDispatch & dispatch, const webgpu_pipeline & pipeline, uint32_t x, uint32_t y) {
    BICORE_CHECK(pipeline.pipeline && dispatch.pipeline == pipeline.pipeline.Get()->id && dispatch.x == x &&
                 dispatch.y == y && dispatch.z == 1);
}

static void graph(uint32_t subgroup, Guard guard) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & capabilities = gpu.context->global_ctx->capabilities;
    capabilities.supports_subgroups = subgroup != 0;
    capabilities.min_subgroup_size = subgroup;
    capabilities.max_subgroup_size = subgroup;
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * layout = ggml_new_graph_custom(ctx, 64, false);
    const auto first = mix(ctx, input(ctx, 1), 2, 1);
    const auto second = mix(ctx, first.output, 4, 3);
    if (guard == Guard::graph_output) {
        ggml_set_output(second.normalized);
    }
    ggml_build_forward_expand(layout, second.output);
    if (guard == Guard::external_consumer) {
        auto * consumer = ggml_sqr(ctx, second.normalized);
        ggml_set_output(consumer);
        ggml_build_forward_expand(layout, consumer);
    }
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), layout));
    const auto run = [&] {
        commands = {};
        readback = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, layout) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == commands.executed);
    };
    run();
    // An observed normalized stack blocks whole-mix fusion. The second
    // mix's score is still private and can use the score-softmax epilogue.
    const unsigned expected = guard == Guard::ordinary ? 6u : 11u + unsigned(guard == Guard::external_consumer);
    BICORE_CHECK(commands.executed == expected);
    const auto & first_pipelines = gpu.context->depth_mix_pipelines[0];
    const auto & second_pipelines = gpu.context->depth_mix_pipelines[2];
    const uint32_t blend_groups = subgroup ? 18 : 576;
    check_grid(commands.dispatches[0], first_pipelines[0], 2, 1);
    check_grid(commands.dispatches[1], first_pipelines[1], 1, 1);
    check_grid(commands.dispatches[2], first_pipelines[2], blend_groups, 1);
    if (guard != Guard::ordinary) {
        BICORE_CHECK(!second_pipelines[0].pipeline);
        return;
    }

#ifndef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.passes == 1 && commands.ends == 1 && commands.submissions == 1);
#endif
    check_grid(commands.dispatches[3], second_pipelines[0], 4, 1);
    check_grid(commands.dispatches[4], second_pipelines[1], 3, 1);
    check_grid(commands.dispatches[5], second_pipelines[2], blend_groups, 3);
    const auto values = gpu.context->depth_mix_values.Get();
    const auto probabilities = gpu.context->depth_mix_probabilities.Get();
    BICORE_CHECK(values && probabilities && values != probabilities);
    const auto pipelines_created = ::created;
    const auto groups_created = resources.groups_created;
    run();
    BICORE_CHECK(commands.executed == 6 && ::created == pipelines_created &&
                 resources.groups_created == groups_created);
    BICORE_CHECK(values == gpu.context->depth_mix_values.Get() &&
                 probabilities == gpu.context->depth_mix_probabilities.Get());
}

static void storage_limit(uint32_t subgroup, int depth, uint32_t limit) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & capabilities = gpu.context->global_ctx->capabilities;
    capabilities.supports_subgroups = subgroup != 0;
    capabilities.min_subgroup_size = subgroup;
    capabilities.max_subgroup_size = subgroup;
    capabilities.limits.maxComputeWorkgroupStorageSize = limit;
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * layout = ggml_new_graph_custom(ctx, 64, false);
    const auto selected = mix(ctx, input(ctx, 1), depth, 1);
    ggml_build_forward_expand(layout, selected.output);
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), layout));
    const auto run = [&](unsigned expected) {
        commands = {};
        readback = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, layout) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
    };
    --capabilities.limits.maxComputeWorkgroupStorageSize;
    run(unsigned(depth + 5));
    BICORE_CHECK(!gpu.context->depth_mix_values && !gpu.context->depth_mix_probabilities);
    ++capabilities.limits.maxComputeWorkgroupStorageSize;
    run(3);
}

static void view_reader(bool of_intermediate) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * layout = ggml_new_graph_custom(ctx, 64, false);
    const auto selected = mix(ctx, input(ctx, 1), 2, 1);
    ggml_build_forward_expand(layout, selected.output);
    const int mix_end = ggml_graph_n_nodes(layout);
    auto * source = of_intermediate ? selected.probabilities : selected.output;
    auto * alias = ggml_view_tensor(ctx, source);
    BICORE_CHECK(alias->view_src == source && !alias->src[0]);
    auto * reader = ggml_dup(ctx, alias);
    ggml_set_output(reader);
    ggml_build_forward_expand(layout, reader);
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), layout));
    const auto run = [&](ggml_cgraph * graph, unsigned expected) {
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.executed == expected && commands.dispatches.size() == expected);
    };
    // A scheduler slice can end before the reader and still shares the parent visit set.
    auto slice = ggml_graph_view(layout, 0, mix_end);
    // The observer reads the probabilities. The score that produces them
    // stays private, so only the narrower score-softmax fusion can run.
    const unsigned mix_dispatches = of_intermediate ? 6 : 3;
    run(&slice, mix_dispatches);
    run(layout, mix_dispatches + 1);
}

enum class StagedBlendGuard {
    none,
    first_row,
    last_row,
    partial_row,
    copy_grid,
    exported_copy,
    shared_copy,
    raw_view,
    storage_limit,
    subgroup_matrix
};
enum class StagedBlendPath { stock, direct, in_place, copy_back };

static void staged_blend(int depth, int query_count, StagedBlendGuard guard, StagedBlendPath expected, int tokens = 1) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & caps = gpu.context->global_ctx->capabilities;
    // The blend shares only the F32 probabilities for at most five depths and four queries.
    constexpr uint32_t probability_bytes = 5 * 4 * sizeof(float);
    caps.limits.maxComputeWorkgroupStorageSize =
        guard == StagedBlendGuard::storage_limit ? probability_bytes - 1 : probability_bytes;
    if (tokens > 1) {
        caps.limits.maxBufferSize = caps.limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
        gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 64 * 1024 * 1024; };
    }
    if (guard == StagedBlendGuard::copy_grid) {
        caps.limits.maxComputeWorkgroupsPerDimension = 48;
    }
    if (guard == StagedBlendGuard::subgroup_matrix) {
        caps.limits.maxComputeWorkgroupStorageSize = 32768;
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.max_subgroup_size = 32;
        caps.supports_subgroup_matrix = true;
        caps.sg_mat_m = caps.sg_mat_n = caps.sg_mat_k = 8;
    }
    const auto memory = transfer_cases::Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * ctx = memory.get();
    auto * layout = ggml_new_graph_custom(ctx, 128, false);
    auto normalized = [&] {
        return ggml_rms_norm(ctx, ggml_reshape_3d(ctx, input(ctx, tokens), 2304, 1, tokens), 1e-6f);
    };
    auto * states = normalized();
    for (int d = 1; d < depth; ++d) {
        states = ggml_concat(ctx, normalized(), states, 1);
    }
    auto probabilities = [&] {
        auto * query = input(ctx, query_count);
        if (tokens > 1) {
            query = ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2304, query_count, tokens));
        }
        auto * scores = ggml_mul_mat(ctx, states, query);
        return ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt(2304.0f), 0.0f);
    };
    auto * first_probabilities = probabilities();
    auto * copy = ggml_cont(ctx, ggml_transpose(ctx, states));
    auto * output = ggml_mul_mat(ctx, first_probabilities, copy);
    ggml_set_output(output);
    if (guard == StagedBlendGuard::exported_copy) {
        ggml_set_output(copy);
    }
    ggml_build_forward_expand(layout, output);
    if (guard == StagedBlendGuard::shared_copy) {
        // Another loop layer consumes this same transpose outside the first layer's graph slice.
        auto * second = ggml_mul_mat(ctx, probabilities(), copy);
        ggml_set_output(second);
        ggml_build_forward_expand(layout, second);
    }
    if (guard == StagedBlendGuard::raw_view) {
        auto * observer = ggml_dup(ctx, ggml_view_tensor(ctx, copy));
        ggml_set_output(observer);
        ggml_build_forward_expand(layout, observer);
    }
    int first = 0;
    while (first < layout->n_nodes && layout->nodes[first] != copy) {
        ++first;
    }
    BICORE_CHECK(first + 1 < layout->n_nodes && layout->nodes[first + 1] == output);
    if (guard == StagedBlendGuard::shared_copy) {
        BICORE_CHECK(ggml_node_get_use_count(layout, first) == 2);
    }
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), layout));
    if (guard == StagedBlendGuard::first_row || guard == StagedBlendGuard::copy_grid) {
        // A disjoint output needs no final copy and cannot exercise its grid limit.
        BICORE_CHECK(output->buffer == states->buffer && ggml_nbytes(output) <= ggml_nbytes(states));
        output->data = states->data;
    }
    if (guard == StagedBlendGuard::last_row || guard == StagedBlendGuard::partial_row) {
        // The last row is read and written at the same index by each lane.
        // A one-element shift instead introduces a cross-workgroup dependency.
        BICORE_CHECK(output->buffer == states->buffer);
        const size_t offset = guard == StagedBlendGuard::last_row ? (depth - 1) * states->nb[1] : sizeof(float);
        output->data = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(states->data) + offset);
    }
    auto tail = ggml_graph_view(layout, first, first + 2);
    const auto run = [&] {
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &tail) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == commands.executed);
    };
    run();
    const bool direct = expected == StagedBlendPath::direct;
    const bool in_place = expected == StagedBlendPath::in_place;
    const bool copy_back = expected == StagedBlendPath::copy_back;
    const bool batched = tokens > 1 && (direct || copy_back);
    BICORE_CHECK(commands.executed == (direct || in_place ? 1 : 2));
    const auto & regular = gpu.context->depth_blend_staged_pipeline;
    const auto & aliased = gpu.context->depth_blend_in_place_pipeline;
    const auto & final_copy = gpu.context->depth_blend_copy_pipeline;
    const auto & batch = gpu.context->depth_blend_batched_pipeline;
    BICORE_CHECK(bool(regular.pipeline) == (!batched && (direct || copy_back)));
    BICORE_CHECK(bool(batch.pipeline) == batched);
    BICORE_CHECK(bool(aliased.pipeline) == in_place && bool(final_copy.pipeline) == copy_back);
    BICORE_CHECK(!gpu.context->depth_mix_values && !gpu.context->depth_mix_probabilities);
    if (expected != StagedBlendPath::stock) {
        const auto check_dispatches = [&] {
            check_grid(commands.dispatches.front(), batched ? batch : (in_place ? aliased : regular), 18, tokens);
            if (copy_back) {
                check_grid(commands.dispatches.back(), final_copy, 18 * query_count * tokens, 1);
            }
        };
        check_dispatches();
        const auto groups = resources.groups_created;
        const auto pipelines = ::created;
        run();
        check_dispatches();
        BICORE_CHECK(resources.groups_created == groups && ::created == pipelines);
        BICORE_CHECK(commands.buffers_created == 0);
    }
}

static void staged_score() {
    enum class Guard { none, observed, extra_bias, storage_limit };
    struct Case {
        int depth;
        int queries;
        bool subgroups;
        bool fused;
        Guard guard;
    };
    for (const auto & test : {
             Case{2, 1, true, true, Guard::none},
             Case{3, 3, false, true, Guard::none},
             Case{4, 4, true, true, Guard::none},
             Case{5, 1, true, false, Guard::none},
             Case{2, 1, true, false, Guard::observed},
             Case{2, 4, true, false, Guard::extra_bias},
             Case{4, 3, true, false, Guard::storage_limit},
         }) {
        transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
        auto & capabilities = gpu.context->global_ctx->capabilities;
        capabilities.supports_subgroups = test.subgroups;
        capabilities.min_subgroup_size = capabilities.max_subgroup_size = test.subgroups ? 32 : 0;
        auto & limits = capabilities.limits;
        limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 1024;
        if (test.guard == Guard::storage_limit) {
            limits.maxComputeWorkgroupStorageSize = 4096;
        }
        const transfer_cases::Memory memory(ggml_init({128 * 1024, nullptr, true}), ggml_free);
        auto * ctx = memory.get();
        auto * state = input(ctx, test.depth);
        auto * query = input(ctx, test.queries);
        auto * score = ggml_mul_mat(ctx, state, query);
        BICORE_CHECK(score);
        constexpr float scale = 1.0f / 48.0f;
        auto * probabilities =
            ggml_soft_max_ext(ctx, score, nullptr, scale, test.guard == Guard::extra_bias ? -0.1f : 0.0f);
        ggml_set_output(probabilities);
        auto * graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, probabilities);
        if (test.guard == Guard::observed) {
            auto * observer = ggml_dup(ctx, ggml_view_tensor(ctx, score));
            ggml_set_output(observer);
            ggml_build_forward_expand(graph, observer);
        }
        const auto allocator =
            std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
        BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        const auto & slots = gpu.context->bind_group_cache.slots;
        BICORE_CHECK(slots[0].pipeline.Get()->name.ends_with("_depth_softmax") == test.fused);
        BICORE_CHECK(commands.executed == (test.fused ? 1u : 2u + unsigned(test.guard == Guard::observed)));
        if (test.fused) {
            BICORE_CHECK(slots.size() == 1 && slots[0].bindings.size() == 4);
            const auto & write = slots[0].bindings[2];
            BICORE_CHECK(write.buffer.Get() == ggml_webgpu_tensor_buf(probabilities).Get() &&
                         write.size >= ggml_nbytes(probabilities));
            const auto & ubo = slots[0].bindings.back();
            std::array<uint32_t, 17> words;
            std::memcpy(words.data(), ubo.buffer.Get()->bytes.data() + ubo.offset, sizeof(words));
            BICORE_CHECK(words[3] == test.depth && words[4] == test.queries &&
                         words[16] == std::bit_cast<uint32_t>(scale));
            BICORE_CHECK(commands.dispatches.front().x == 1 && commands.dispatches.front().y == 1);
        }
    }
}

static void all() {
    staged_score();
    graph(0, Guard::ordinary);
    graph(16, Guard::ordinary);
    graph(32, Guard::ordinary);
    graph(16, Guard::graph_output);
    graph(16, Guard::external_consumer);
    view_reader(true);
    view_reader(false);
    // The unoptimized blend has more workgroup memory than the score at D2 and D3.
    storage_limit(0, 2, 4096);
    storage_limit(0, 3, 4096);
    storage_limit(16, 2, 2096);
    storage_limit(32, 5, 5184);
    staged_blend(2, 1, StagedBlendGuard::none, StagedBlendPath::copy_back);
    staged_blend(4, 4, StagedBlendGuard::none, StagedBlendPath::direct);
    staged_blend(3, 1, StagedBlendGuard::none, StagedBlendPath::direct);
    staged_blend(3, 1, StagedBlendGuard::first_row, StagedBlendPath::in_place);
    staged_blend(2, 1, StagedBlendGuard::last_row, StagedBlendPath::in_place);
    staged_blend(2, 1, StagedBlendGuard::partial_row, StagedBlendPath::copy_back);
    staged_blend(3, 3, StagedBlendGuard::none, StagedBlendPath::direct);
    staged_blend(3, 3, StagedBlendGuard::first_row, StagedBlendPath::copy_back);
    staged_blend(5, 4, StagedBlendGuard::none, StagedBlendPath::copy_back);
    staged_blend(3, 3, StagedBlendGuard::copy_grid, StagedBlendPath::stock);
    staged_blend(3, 1, StagedBlendGuard::exported_copy, StagedBlendPath::stock);
    staged_blend(4, 4, StagedBlendGuard::shared_copy, StagedBlendPath::stock);
    staged_blend(4, 4, StagedBlendGuard::shared_copy, StagedBlendPath::stock, 19);
    staged_blend(3, 3, StagedBlendGuard::raw_view, StagedBlendPath::stock);
    staged_blend(2, 1, StagedBlendGuard::storage_limit, StagedBlendPath::stock);
    staged_blend(2, 1, StagedBlendGuard::subgroup_matrix, StagedBlendPath::stock);
    staged_blend(2, 1, StagedBlendGuard::none, StagedBlendPath::direct, 19);
    staged_blend(4, 1, StagedBlendGuard::none, StagedBlendPath::direct, 128);
    staged_blend(3, 3, StagedBlendGuard::none, StagedBlendPath::copy_back, 19);
    staged_blend(5, 4, StagedBlendGuard::none, StagedBlendPath::direct, 128);
    staged_blend(5, 4, StagedBlendGuard::first_row, StagedBlendPath::copy_back, 128);
    staged_blend(2, 1, StagedBlendGuard::none, StagedBlendPath::stock, 129);
}

} // namespace depth_mix_cases
