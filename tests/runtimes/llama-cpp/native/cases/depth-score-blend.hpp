#pragma once

namespace depth_score_blend_cases {

enum class Shape {
    normal,
    raw_reader,
    live_reader,
    split,
    low_storage,
    query_alias,
    untested_alias,
    shifted_first_row,
    pipeline_rejection,
    raw_reader_after_pipeline_create,
    unforced_allocator,
    late_score_reader,
    late_probability_reader,
    late_cont_reader,
    late_transpose_reader,
};

static std::string run(int depth, bool subgroup, Shape shape) {
    constexpr int width = 2304;
    constexpr size_t row_bytes = width * sizeof(float);
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & global = *gpu.context->global_ctx;
    auto & caps = global.capabilities;
    caps.supports_subgroups = subgroup;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    global.command_submit_batch_size = 1;
    if (shape == Shape::low_storage || shape == Shape::normal || shape == Shape::unforced_allocator) {
        // All depths fit the ordinary score/softmax budget with F32 probabilities.
        constexpr uint32_t score_budget = (4 * 256 + 16) * sizeof(float);
        caps.limits.maxComputeWorkgroupStorageSize = shape == Shape::low_storage ? score_budget - 1 : score_budget;
    }
    transfer_cases::Memory memory(ggml_init({1u << 18, nullptr, true}), ggml_free);
    transfer_cases::Memory weights(ggml_init({1u << 14, nullptr, true}), ggml_free);
    BICORE_CHECK(memory && weights);
    auto * ctx = memory.get();
    auto * graph = ggml_new_graph_custom(ctx, 128, false);
    const auto normalized = [&]() {
        auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        ggml_set_input(input);
        return ggml_rms_norm(ctx, ggml_reshape_2d(ctx, input, width, 1), 1e-6f);
    };
    auto * states = normalized();
    for (int row = 1; row < depth; ++row) {
        states = ggml_concat(ctx, normalized(), states, 1);
    }
    auto * transpose = ggml_transpose(ctx, states);
    auto * transposed = ggml_cont(ctx, transpose);
    const bool transient_query = shape == Shape::query_alias;
    auto * query = ggml_new_tensor_2d(transient_query ? ctx : weights.get(), GGML_TYPE_F32, width, 1);
    transfer_cases::Buffer fixed_query(nullptr, ggml_backend_buffer_free);
    if (transient_query) {
        ggml_set_input(query);
    } else {
        fixed_query.reset(ggml_backend_alloc_ctx_tensors(weights.get(), &gpu.backend));
        BICORE_CHECK(fixed_query);
        ggml_backend_buffer_set_usage(fixed_query.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    auto * score = ggml_mul_mat(ctx, states, query);
    auto * probabilities = ggml_soft_max_ext(ctx, score, nullptr, 1.0f / std::sqrt(float(width)), 0.0f);
    auto * output = ggml_mul_mat(ctx, probabilities, transposed);
    transfer_cases::Buffer fixed_output(nullptr, ggml_backend_buffer_free);
    if (depth != 3 && shape != Shape::unforced_allocator) {
        // Exercise the physically disjoint contract independently of the
        // allocator's incidental reuse of this deliberately tiny graph.
        fixed_output.reset(ggml_backend_buft_alloc_buffer(&gpu.type, row_bytes));
        BICORE_CHECK(fixed_output);
        BICORE_CHECK(
            ggml_backend_tensor_alloc(fixed_output.get(), output, ggml_backend_buffer_get_base(fixed_output.get())) ==
            GGML_STATUS_SUCCESS);
    }
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    const int end = graph->n_nodes;
    const int first = end - 5;
    BICORE_CHECK(graph->nodes[first] == score && graph->nodes[first + 1] == probabilities &&
                 graph->nodes[first + 2] == transpose && graph->nodes[first + 3] == transposed &&
                 graph->nodes[first + 4] == output);
    const auto add_reader = [&](bool raw) {
        auto * source = probabilities;
        if (raw) {
            source = ggml_view_tensor(ctx, probabilities);
            BICORE_CHECK(source->op == GGML_OP_NONE && !source->src[0] && source->view_src == probabilities);
        }
        auto * reader = ggml_dup(ctx, source);
        ggml_set_output(reader);
        ggml_build_forward_expand(graph, reader);
    };
    if (shape == Shape::raw_reader || shape == Shape::live_reader) {
        add_reader(shape == Shape::raw_reader);
    }
    ggml_tensor * late_source = nullptr;
    if (shape == Shape::late_score_reader) {
        late_source = score;
    }
    if (shape == Shape::late_probability_reader) {
        late_source = probabilities;
    }
    if (shape == Shape::late_cont_reader) {
        late_source = transposed;
    }
    if (shape == Shape::late_transpose_reader) {
        late_source = transpose;
    }
    ggml_tensor * late_reader = nullptr;
    int late_index = -1;
    if (late_source) {
        // The observer already belongs to the original visit set but reads an
        // unrelated compatible input until optional pipeline creation yields.
        auto * unrelated = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, late_source->ne[0], late_source->ne[1],
                                              late_source->ne[2], late_source->ne[3]);
        ggml_set_input(unrelated);
        late_reader = ggml_dup(ctx, unrelated);
        ggml_set_output(late_reader);
        ggml_build_forward_expand(graph, late_reader);
        for (int i = first; i < end; ++i) {
            if (graph->nodes[i] == late_source) {
                late_index = i;
            }
        }
        BICORE_CHECK(late_index >= first && ggml_node_get_use_count(graph, late_index) == 1);
    }
    const auto allocator =
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(ggml_gallocr_new(&gpu.type), ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));
    if (depth == 3 || shape == Shape::query_alias || shape == Shape::untested_alias) {
        // Stock consumes the query before writing the output. A full state
        // row can also alias output and has its own tested legacy path.
        const auto * alias = shape == Shape::query_alias ? query : states;
        output->data = alias->data;
        output->buffer = alias->buffer;
        if (shape == Shape::shifted_first_row) {
            // Still vec4-aligned, but writing this row would overwrite another lane's input.
            BICORE_CHECK(depth == 3);
            output->data = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(states->data) + 4 * sizeof(float));
        }
    }

    using webgpu_checked_tensor_binding::binding;
    using webgpu_checked_tensor_binding::bindings_overlap;
    using webgpu_checked_tensor_binding::buffer_facts;
    using webgpu_checked_tensor_binding::get_binding;
    std::array<buffer_facts, 4> facts{};
    binding state_range, output_range, query_range, probability_range;
    BICORE_CHECK(get_binding(gpu.context, states, facts, state_range) &&
                 get_binding(gpu.context, output, facts, output_range) &&
                 get_binding(gpu.context, query, facts, query_range) &&
                 get_binding(gpu.context, probabilities, facts, probability_range));
    if (shape == Shape::normal) {
        BICORE_CHECK(bindings_overlap(state_range, output_range) == (depth == 3));
        BICORE_CHECK(!bindings_overlap(query_range, output_range));
        if (depth == 3) {
            BICORE_CHECK(state_range.offset == output_range.offset &&
                         state_range.element_offset == output_range.element_offset);
        }
    }

    if (shape == Shape::unforced_allocator) {
        BICORE_CHECK(depth == 2 || depth == 4);
        const auto begin = [](const binding & b) { return (unsigned long long)(b.offset + 4 * b.element_offset); };
        const auto end = [](const binding & b) { return (unsigned long long)(b.offset + b.size); };
        std::printf(
            "unforced allocator WEIGHTS-query D%d SG%d states=[%llu,%llu) query=[%llu,%llu) probabilities=[%llu,%llu) output=[%llu,%llu) state_same_buffer=%d query_same_buffer=%d exact_first_row=%d\n",
            depth, int(subgroup), begin(state_range), end(state_range), begin(query_range), end(query_range),
            begin(probability_range), end(probability_range), begin(output_range), end(output_range),
            int(state_range.buffer.Get() == output_range.buffer.Get()),
            int(query_range.buffer.Get() == output_range.buffer.Get()),
            int(state_range.buffer.Get() == output_range.buffer.Get() && state_range.offset == output_range.offset &&
                state_range.element_offset == output_range.element_offset &&
                output_range.size == 4 * output_range.element_offset + row_bytes));
        std::fflush(stdout);
    }
    const auto expected_label =
        std::string("depth_score_blend_") + (subgroup ? "sg_d" : "wg_d") + std::to_string(depth);
    bool score_stock = false;
    bool blend_stock = false;
    bool blend_copy_back = false;
    int attempts = 0;
    resources.before_compute_pipeline_create = [&](const std::string & label) {
        if (label == expected_label) {
            ++attempts;
            if (late_reader) {
                late_reader->src[0] = late_source;
                // Deliberately do not rebuild the graph/use counts.
                BICORE_CHECK(ggml_node_get_use_count(graph, late_index) == 1);
            }
            if (shape == Shape::pipeline_rejection) {
                inject = WGPUErrorType_Validation;
            }
            if (shape == Shape::raw_reader_after_pipeline_create) {
                add_reader(true);
            }
        }
        score_stock |= label.ends_with("_depth_softmax");
        blend_stock |= label == "depth_blend_staged" || label == "depth_blend_in_place";
        blend_copy_back |= label == "depth_blend_copy";
    };
    int exact_bindings = 0;
    commands = {};
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
        if (shape != Shape::normal) {
            return;
        }
        BICORE_CHECK(group.bindings.size() == (depth == 3 ? 3u : 4u));
        const auto check_range = [&](size_t index, const binding & range) {
            const auto & entry = group.bindings[index];
            BICORE_CHECK(entry.binding == index && entry.buffer == range.buffer.Get() && entry.offset == range.offset &&
                         entry.size == range.size);
        };
        check_range(0, state_range);
        check_range(1, query_range);
        if (depth != 3) {
            check_range(2, output_range);
        }
        const auto & uniform = group.bindings.back();
        const std::array<uint32_t, 17> expected{
            state_range.element_offset,
            query_range.element_offset,
            output_range.element_offset,
            uint32_t(depth),
            1,
            width,
            width,
            width,
            uint32_t(depth * width),
            width,
            uint32_t(depth * width),
            width,
            1,
            1,
            1,
            1,
            ggml_webgpu_u32_from_f32(1.0f / std::sqrt(float(width))),
        };
        BICORE_CHECK(uniform.size >= sizeof(expected) && row_bytes == ggml_nbytes(output) &&
                     std::memcmp(uniform.buffer->bytes.data() + uniform.offset, expected.data(), sizeof(expected)) ==
                         0);
        ++exact_bindings;
    };
    const auto dispatch = [&](int begin, int finish) {
        auto slice = ggml_graph_view(graph, begin, finish);
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
    };
    if (shape == Shape::split) {
        dispatch(first, first + 2);
        dispatch(first + 2, end);
    } else {
        dispatch(first, end);
    }
    resources.before_compute_pipeline_create = {};
    commands.on_direct_dispatch = {};
    if (shape == Shape::unforced_allocator) {
        const bool overlap = bindings_overlap(state_range, output_range);
        std::printf("unforced allocator result D%d SG%d attempts=%d dispatches=%zu score_stock=%d blend_stock=%d\n",
                    depth, int(subgroup), attempts, commands.dispatches.size(), int(score_stock), int(blend_stock));
        // Do not force an allocator outcome. In particular, a partial state
        // overlap must preserve the original writer/copy-back behavior.
        BICORE_CHECK(!bindings_overlap(query_range, output_range));
        BICORE_CHECK(commands.executed == commands.dispatches.size());
        if (overlap) {
            const uint64_t state_start = state_range.offset + uint64_t(state_range.element_offset) * sizeof(float);
            const uint64_t output_start = output_range.offset + uint64_t(output_range.element_offset) * sizeof(float);
            const bool whole_state_row = output_start >= state_start &&
                                         output_start - state_start <= ggml_nbytes(states) - row_bytes &&
                                         (output_start - state_start) % row_bytes == 0;
            BICORE_CHECK(attempts == 0 && score_stock && commands.dispatches.size() == (whole_state_row ? 2u : 3u));
            BICORE_CHECK(blend_copy_back == (blend_stock && !whole_state_row));
        } else {
            BICORE_CHECK(attempts == 1 && commands.dispatches.size() == 1);
        }
        return {};
    }
    const bool accepted = shape == Shape::normal;
    BICORE_CHECK(attempts == (accepted || shape == Shape::pipeline_rejection ||
                                      shape == Shape::raw_reader_after_pipeline_create || late_reader
                                  ? 1
                                  : 0));
    const bool score_separate = shape == Shape::late_score_reader || shape == Shape::low_storage;
    BICORE_CHECK(score_stock == (!accepted && !score_separate) &&
                 blend_stock == (!accepted && shape != Shape::late_cont_reader));
    if (shape == Shape::shifted_first_row) {
        BICORE_CHECK(blend_copy_back);
    }
    const size_t expected_dispatches =
        accepted ? 1u
                 : (score_separate || shape == Shape::late_cont_reader || shape == Shape::shifted_first_row ? 3u : 2u);
    BICORE_CHECK(commands.dispatches.size() == expected_dispatches && commands.executed == commands.dispatches.size());
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.timestamp_pairs.size() == commands.dispatches.size());
#endif
    if (accepted) {
        bool created = true;
        const auto pipeline = gpu.context->shader_lib->get_score_blend_pipeline(depth, subgroup, created);
        const auto & grid = commands.dispatches.front();
        BICORE_CHECK(!created && pipeline.name == expected_label && grid.pipeline == pipeline.pipeline.Get()->id &&
                     grid.x == 1 && grid.y == 1 && grid.z == 1 && exact_bindings == 1);
        return pipeline.pipeline.Get()->code;
    }
    return {};
}

static void all() {
    for (bool subgroup : {false, true}) {
        for (int depth : {2, 3, 4}) {
            run(depth, subgroup, Shape::normal);
        }
        run(3, subgroup, Shape::shifted_first_row);
    }
    for (auto shape : {Shape::raw_reader, Shape::live_reader, Shape::split, Shape::low_storage, Shape::query_alias,
                       Shape::untested_alias, Shape::pipeline_rejection, Shape::raw_reader_after_pipeline_create,
                       Shape::late_score_reader, Shape::late_probability_reader, Shape::late_cont_reader,
                       Shape::late_transpose_reader}) {
        run(4, true, shape);
    }
    for (bool subgroup : {false, true}) {
        for (int depth : {2, 4}) {
            run(depth, subgroup, Shape::unforced_allocator);
        }
    }
}
} // namespace depth_score_blend_cases
