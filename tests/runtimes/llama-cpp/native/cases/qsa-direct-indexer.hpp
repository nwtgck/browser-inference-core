#pragma once

namespace qsa_direct_indexer_cases {

enum class Test {
    direct,
    missing_layout_marker,
    wrong_layout_marker,
    below_threshold,
    ordinary_prefill,
    interposed_fill,
    exposed_gather,
    external_view,
    cold_reader,
    cold_marker_removed,
    binding_alias,
    cell_score_alias,
    fill_cache_alias,
    offset_fill,
    insufficient_bindings,
    unsupported_subgroups,
    variable_subgroups,
    rejected_shared_queries,
    rejected_shared_queries_cold_reader,
    rejected
};

static void run(Test test, bool compact, int64_t tokens = 1, uint32_t subgroup = 32,
                int64_t pool_count = 0, bool middle_fill = false) {
    const bool try_shared_queries = tokens == 1 && test != Test::variable_subgroups;
    const bool reject_shared_queries =
        test == Test::rejected_shared_queries || test == Test::rejected_shared_queries_cold_reader;
    constexpr std::string_view stock_direct_label = "qsa_ranked_indexer_subgroup8_direct_f16";
    const std::string_view direct_label = try_shared_queries ? "qsa_ranked_indexer_subgroup8_direct_f16_shared_queries"
                                          : tokens == 1      ? stock_direct_label
                                          : tokens <= 4      ? "qsa_ranked_indexer_subgroup8_direct_f16_short_batch"
                                                             : "qsa_ranked_indexer_subgroup8_direct_f16_wide_batch";
    constexpr int64_t width = 128;
    const int64_t rows = compact ? 8226 : 8192;
    const int64_t pitch = compact ? width : 2 * width;
    const size_t pooled_offset = compact ? 0 : width * sizeof(ggml_fp16_t);
    // Padded candidates carry row IDs, so the candidate count can exceed the table height.
    const int64_t pools = pool_count ? pool_count : test == Test::below_threshold ? 4032 : (compact ? 8256 : 4096);
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & caps = gpu.context->global_ctx->capabilities;
    caps.supports_qsa_indexer_subgroups = test != Test::unsupported_subgroups;
    caps.min_subgroup_size = test == Test::variable_subgroups ? 16 : subgroup;
    caps.max_subgroup_size = subgroup;
    caps.limits.maxBufferSize = caps.limits.maxStorageBufferBindingSize = 16 * 1024 * 1024;
    caps.limits.maxStorageBuffersPerShaderStage = test == Test::insufficient_bindings ? 5 : 6;
    caps.limits.minStorageBufferOffsetAlignment = 512;
    caps.limits.maxComputeWorkgroupsPerDimension = 256;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 16 * 1024 * 1024; };
    gpu.type.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 512; };
    transfer_cases::Memory persistent(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    transfer_cases::Memory scratch(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(persistent && scratch);
    auto * cache = ggml_new_tensor_2d(persistent.get(), GGML_TYPE_F16, pitch, rows);
    auto * cells = ggml_new_tensor_1d(persistent.get(), GGML_TYPE_I32, pools);
    auto * query = ggml_new_tensor_3d(persistent.get(), GGML_TYPE_F32, width, 4, tokens);
    auto * visibility = ggml_new_tensor_2d(persistent.get(), GGML_TYPE_F16, pools, tokens);
    for (auto * input : {cache, cells, query, visibility}) {
        ggml_set_input(input);
    }
    transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors(persistent.get(), &gpu.backend),
                                   ggml_backend_buffer_free);
    BICORE_CHECK(storage);

    auto * mem = scratch.get();
    auto * graph = ggml_new_graph_custom(mem, 64, false);
    auto * weights = ggml_fill(mem, ggml_new_tensor_2d(mem, GGML_TYPE_F32, 4, tokens), 1.0f / sqrtf(float(width)));
    const bool early_fill = tokens == 1 && !middle_fill && test != Test::interposed_fill;
    if (early_fill) {
        // Production single-token placement expands this dependency first.
        ggml_build_forward_expand(graph, weights);
    }
    auto * pooled = ggml_view_2d(mem, cache, width, rows, cache->nb[1], pooled_offset);
    auto * gather = ggml_get_rows(mem, pooled, cells);
    if (test == Test::exposed_gather) {
        ggml_set_output(gather);
    }
    auto * gathered = ggml_reshape_3d(mem, gather, width, 1, pools);
    auto * score = ggml_lightning_indexer(mem, query, gathered, weights, visibility);
    score->op_params[0] = 1;
    if ((compact && test != Test::missing_layout_marker) || test == Test::wrong_layout_marker) {
        score->op_params[1] = 0x51534150;
    }
    if (tokens > 1 && test != Test::ordinary_prefill) {
        score->op_params[2] = 1;
    }
    ggml_set_output(score);
    ggml_build_forward_expand(graph, score);
    const int end = graph->n_nodes;
    if (early_fill) {
        BICORE_CHECK(graph->nodes[end - 3] == gather && graph->nodes[end - 2] == gathered &&
                     graph->nodes[end - 1] == score);
    } else {
        BICORE_CHECK(graph->nodes[end - 4] == gather && graph->nodes[end - 3] == gathered &&
                     graph->nodes[end - 2] == weights && graph->nodes[end - 1] == score);
    }
    ggml_tensor * late_reader = nullptr;
    if (test == Test::external_view) {
        auto * view = ggml_view_tensor(mem, gather);
        view->op = GGML_OP_NONE;
        view->src[0] = nullptr;
        ggml_build_forward_expand(graph, ggml_dup(mem, view));
        BICORE_CHECK(view->view_src == gather && ggml_hash_contains(&graph->visited_hash_set, view));
    } else if (test == Test::cold_reader || test == Test::rejected_shared_queries_cold_reader) {
        auto * input = ggml_new_tensor_2d(mem, GGML_TYPE_F32, width, pools);
        late_reader = ggml_dup(mem, input);
        ggml_build_forward_expand(graph, late_reader);
    }
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(ggml_gallocr_new(&gpu.type),
                                                                                ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));
    if (test == Test::binding_alias) {
        // The ordinary gather reads the cache before the score overwrites it.
        // A fused dispatch would bind the overlapping intervals together.
        score->buffer = cache->buffer;
        score->data = cache->data;
    }
    if (test == Test::cell_score_alias) {
        // The stock scorer can reuse the indices after the gather has finished.
        score->buffer = cells->buffer;
        score->data = cells->data;
    }
    if (test == Test::fill_cache_alias) {
        weights->buffer = cache->buffer;
        weights->data = cache->data;
    }
    const uint32_t weight_offset = test == Test::offset_fill ? 4 : 0;
    weights->data = static_cast<char *>(weights->data) + weight_offset * sizeof(float);

    unsigned attempts = 0;
    unsigned fallbacks = 0;
    bool stock_gather = false;
    const bool fused = ((test == Test::direct || test == Test::offset_fill) && tokens <= 8) ||
                       test == Test::rejected_shared_queries || (test == Test::variable_subgroups && tokens == 1);
    commands = {};
    commands.validate_storage_usage = middle_fill;
    resources.before_compute_pipeline_create = [&](const std::string & name) {
        stock_gather |= name.starts_with("get_rows_f16");
        if (name == direct_label) {
            ++attempts;
            if (test == Test::rejected || reject_shared_queries) {
                inject = WGPUErrorType_Validation;
            } else if (test == Test::cold_marker_removed) {
                on_wait_once = [&] { score->op_params[2] = 0; };
            } else if (late_reader) {
                on_wait_once = [&] { late_reader->src[0] = gather; };
            }
        } else if (try_shared_queries && name == stock_direct_label) {
            ++fallbacks;
            if (test == Test::rejected) {
                inject = WGPUErrorType_Validation;
            } else if (test == Test::rejected_shared_queries_cold_reader) {
                on_wait_once = [&] { late_reader->src[0] = gather; };
            }
        }
    };
    unsigned direct_dispatches = 0;
    unsigned checked_fills = 0;
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
        if (test == Test::offset_fill && group.bindings.size() == 2) {
            const auto & uniform = group.bindings[1];
            uint32_t fill_element_offset;
            std::memcpy(&fill_element_offset, uniform.buffer->bytes.data() + uniform.offset + sizeof(uint32_t),
                        sizeof(fill_element_offset));
            BICORE_CHECK(fill_element_offset == weight_offset);
            ++checked_fills;
        }
        if (group.bindings.size() != 7 || group.bindings[1].buffer != ggml_webgpu_tensor_buf(cache).Get()) {
            return;
        }
        const auto & key_binding = group.bindings[1];
        BICORE_CHECK(key_binding.binding == 1 && key_binding.offset == ggml_webgpu_tensor_offset(cache) &&
                     key_binding.size == ggml_nbytes(cache));
        BICORE_CHECK(group.bindings[5].binding == 5 && group.bindings[5].size == ggml_nbytes(cells));
        const auto & uniform = group.bindings[6];
        BICORE_CHECK(uniform.binding == 6);
        const std::array<uint32_t, 10> expected{0,
                                                uint32_t(pooled_offset / sizeof(ggml_fp16_t)),
                                                weight_offset,
                                                0,
                                                0,
                                                uint32_t(pools),
                                                uint32_t(tokens),
                                                0,
                                                uint32_t(pitch),
                                                uint32_t(rows)};
        BICORE_CHECK(std::memcmp(uniform.buffer->bytes.data() + uniform.offset, expected.data(), sizeof(expected)) ==
                     0);
        if (test == Test::offset_fill) {
            BICORE_CHECK(checked_fills == direct_dispatches + 1);
        }
        ++direct_dispatches;
    };
    // A reader in another split must still prevent the producer from being skipped.
    auto slice = ggml_graph_view(graph, 0, end);
    for (int i = 0; i < 2; ++i) {
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        if (fused) {
            const auto & score_dispatch = commands.dispatches.back();
            const uint32_t pool_tile = try_shared_queries && test != Test::rejected_shared_queries ? 32 : 8;
            const auto grid = webgpu_qsa_ranked::workgroups(caps.limits, uint32_t(pools) / pool_tile);
            BICORE_CHECK(score_dispatch.x == grid.first && score_dispatch.y == grid.second);
            BICORE_CHECK(commands.dispatches.size() == size_t(2 * (i + 1)));
        }
    }
    resources.before_compute_pipeline_create = {};
    commands.on_direct_dispatch = {};
    if (late_reader) {
        BICORE_CHECK(!on_wait_once && late_reader->src[0] == gather);
    }
    if (test == Test::cold_marker_removed) {
        BICORE_CHECK(!on_wait_once && score->op_params[2] == 0);
    }
    const bool attempted_fusion = fused || reject_shared_queries || test == Test::rejected ||
                                  test == Test::cold_reader || test == Test::cold_marker_removed;
    BICORE_CHECK(attempts == (attempted_fusion ? 1 : 0));
    BICORE_CHECK(fallbacks == (try_shared_queries && (reject_shared_queries || test == Test::rejected) ? 1 : 0));
    BICORE_CHECK(direct_dispatches == (fused ? 2 : 0) && stock_gather == !fused);
    BICORE_CHECK(checked_fills == (test == Test::offset_fill ? 2 : 0));
    BICORE_CHECK(commands.dispatches.size() == commands.executed);
}

static void all() {
    for (const auto test : {Test::direct, Test::below_threshold, Test::interposed_fill, Test::exposed_gather,
                            Test::external_view, Test::cold_reader, Test::binding_alias, Test::insufficient_bindings,
                            Test::unsupported_subgroups, Test::rejected}) {
        run(test, false);
        run(test, true);
    }
    run(Test::missing_layout_marker, true);
    run(Test::wrong_layout_marker, false);
    for (const auto tokens : {2, 3, 4, 5, 6, 7, 8, 9}) {
        run(Test::direct, false, tokens);
        run(Test::direct, true, tokens);
    }
    run(Test::ordinary_prefill, true, 4);
    run(Test::ordinary_prefill, true, 8);
    run(Test::direct, true, 1, 16);
    run(Test::variable_subgroups, true);
    run(Test::rejected_shared_queries, true);
    run(Test::rejected_shared_queries_cold_reader, true);
    for (const bool compact : {false, true}) {
        run(Test::interposed_fill, compact, 1, 32, 2048);
        run(Test::offset_fill, compact, 1, 32, 2112, true);
        run(Test::direct, compact, 1, 16, 4032, true);
        run(Test::interposed_fill, compact, 1, 32, 4096);
        run(Test::below_threshold, compact, 2, 32, 4032);
    }
    for (const auto test : {Test::cell_score_alias, Test::fill_cache_alias, Test::exposed_gather, Test::cold_reader,
                            Test::rejected_shared_queries, Test::rejected}) {
        run(test, true, 1, 32, 2112, true);
    }
    run(Test::direct, true, 8, 16);
    run(Test::variable_subgroups, true, 8);
    for (const auto test : {Test::external_view, Test::cold_reader, Test::cold_marker_removed, Test::fill_cache_alias,
                            Test::offset_fill, Test::insufficient_bindings, Test::rejected}) {
        run(test, true, 4);
        run(test, true, 8);
    }
}

} // namespace qsa_direct_indexer_cases
