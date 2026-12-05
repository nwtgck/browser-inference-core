#pragma once

namespace qwen4_t1_plan_cases {

struct Graph {
    static constexpr std::array<int64_t, 3> widths{16, 512, 1024};
    static constexpr uint32_t batch_size = 2;
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    transfer_cases::Memory memory{ggml_init({64 * 1024, nullptr, true}), ggml_free};
    std::vector<transfer_cases::Buffer> buffers;
    std::array<float, widths.size()> scales{1.25f, -2.5f, 3.75f};
    ggml_cgraph * graph = nullptr;

    Graph() {
        BICORE_CHECK(memory);
        gpu.context->global_ctx->command_submit_batch_size = batch_size;
        graph = ggml_new_graph_custom(memory.get(), 16, false);
        for (size_t i = 0; i < widths.size(); ++i) {
            auto * input = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, widths[i]);
            auto * output = ggml_scale(memory.get(), input, scales[i]);
            ggml_set_input(input);
            ggml_set_output(output);
            buffers.push_back(allocate(input));
            buffers.push_back(allocate(output));
            ggml_build_forward_expand(graph, output);
        }
        BICORE_CHECK(graph->n_nodes == int(widths.size()));
    }

    void set_scale(size_t index, float value) {
        scales[index] = value;
        ggml_set_op_params_f32(graph->nodes[index], 0, value);
    }

    void replace_output(size_t index) {
        auto * output = graph->nodes[index];
        output->buffer = nullptr;
        output->data = nullptr;
        // Allocate first so the old and new physical handles cannot be reused.
        buffers[2 * index + 1] = allocate(output);
    }

  private:
    transfer_cases::Buffer allocate(ggml_tensor * tensor) {
        const auto bytes = ggml_backend_buft_get_alloc_size(&gpu.type, tensor);
        transfer_cases::Buffer buffer{ggml_backend_buft_alloc_buffer(&gpu.type, bytes), ggml_backend_buffer_free};
        BICORE_CHECK(buffer);
        BICORE_CHECK(ggml_backend_tensor_alloc(buffer.get(), tensor, ggml_backend_buffer_get_base(buffer.get())) ==
                     GGML_STATUS_SUCCESS);
        return buffer;
    }
};

struct Binding {
    uint32_t index;
    WGPUBuffer buffer;
    uint64_t offset;
    uint64_t size;

    bool operator==(const Binding &) const = default;
};

struct Visit {
    unsigned pipeline;
    unsigned group;
    std::array<uint32_t, 3> grid;
    std::vector<Binding> bindings;
    std::vector<uint8_t> uniform;

    bool operator==(const Visit &) const = default;
};

struct Trace {
    std::vector<Visit> visits;
    std::vector<std::vector<uint8_t>> uploads;
    std::vector<char> order;

    bool operator==(const Trace &) const = default;
};

static Trace run(Graph & fixture) {
    auto & ctx = *fixture.gpu.context;
    auto queue = ctx.global_ctx->queue.Get();
    BICORE_CHECK(queue->pending.empty());
    commands = {};
    Trace result;
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
        const auto index = result.visits.size();
        BICORE_CHECK(index < Graph::widths.size() && index < commands.dispatches.size());
        const auto & dispatch = commands.dispatches[index];
        BICORE_CHECK(dispatch.group == group.id && !dispatch.arguments);
        BICORE_CHECK(dispatch.x > 0 && dispatch.y == 1 && dispatch.z == 1);
        BICORE_CHECK(group.bindings.size() == 3);
        auto * output = fixture.graph->nodes[index];
        const std::array tensors{output->src[0], output};
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto & binding = group.bindings[i];
            BICORE_CHECK(binding.binding == i && binding.buffer == ggml_webgpu_tensor_buf(tensors[i]).Get());
            BICORE_CHECK(binding.offset == 0 && binding.size == ggml_nbytes(tensors[i]));
        }
        const auto & uniform = group.bindings.back();
        BICORE_CHECK(uniform.binding == 2 && uniform.buffer == ctx.param_arena.buffer.Get());
        BICORE_CHECK(uniform.offset == (index % Graph::batch_size) * ctx.param_arena.slot_stride &&
                     uniform.size == ctx.param_arena.slot_size);
        BICORE_CHECK(uniform.offset + uniform.size <= uniform.buffer->bytes.size());
        const auto * first = uniform.buffer->bytes.data() + uniform.offset;
        constexpr size_t scale_word = 12; // Scale's first floating-point uniform follows its tensor geometry.
        float actual_scale = 0;
        std::memcpy(&actual_scale, first + scale_word * sizeof(uint32_t), sizeof(actual_scale));
        BICORE_CHECK(actual_scale == fixture.scales[index]);
        Visit visit{
            dispatch.pipeline, group.id, {dispatch.x, dispatch.y, dispatch.z}, {}, {first, first + uniform.size}};
        for (const auto & binding : group.bindings) {
            visit.bindings.push_back({binding.binding, binding.buffer, binding.offset, binding.size});
        }
        result.visits.push_back(std::move(visit));
    };
    BICORE_CHECK(ggml_backend_graph_compute_async(&fixture.gpu.backend, fixture.graph) == GGML_STATUS_SUCCESS);
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.passes == 3 && commands.ends == 3 && commands.submissions == 3);
    BICORE_CHECK((commands.timestamp_pairs == std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {2, 3}, {4, 5}}));
    BICORE_CHECK((commands.resolved_queries == std::vector<uint32_t>{6}));
    BICORE_CHECK(commands.maps == 1 && commands.unmaps == 1);
    BICORE_CHECK(std::string(commands.order.begin(), commands.order.end()) == "CPBDECPBDECPBDE");
#else
    BICORE_CHECK(commands.passes == 2 && commands.ends == 2 && commands.submissions == 2);
    BICORE_CHECK(commands.timestamp_pairs.empty() && commands.resolved_queries.empty() && commands.maps == 0);
    BICORE_CHECK(commands.executed == 0);
    BICORE_CHECK(std::string(commands.order.begin(), commands.order.end()) == "CPBDPBDECPBDE");
#endif
    BICORE_CHECK(commands.queue_waits == 0);
    drain_queue(queue);
    commands.on_direct_dispatch = {};
    BICORE_CHECK(commands.dispatches.size() == Graph::widths.size() && commands.executed == Graph::widths.size());
    BICORE_CHECK(result.visits.size() == Graph::widths.size());
    BICORE_CHECK(result.visits[0].grid != result.visits[1].grid && result.visits[1].grid != result.visits[2].grid);
    BICORE_CHECK(commands.writes.size() == 2);
    for (size_t i = 0; i < commands.writes.size(); ++i) {
        const auto & write = commands.writes[i];
        BICORE_CHECK(write.buffer == ctx.param_arena.buffer.Get() && write.offset == 0);
        BICORE_CHECK(write.bytes.size() == (i == 0 ? 2 : 1) * ctx.param_arena.slot_stride);
        result.uploads.push_back(write.bytes);
    }
    result.order = commands.order;
    return result;
}

static void all() {
    Graph fixture;
    auto & ctx = *fixture.gpu.context;
    const auto generic = run(fixture);
    fixture.graph->bicore_qwen4_t1_generation = 1;
    const auto capture = run(fixture);
    BICORE_CHECK(capture == generic);
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    BICORE_CHECK(ctx.qwen4_t1 && ctx.qwen4_t1->is_ready());
    BICORE_CHECK(ctx.bind_group_cache.cursor == Graph::widths.size());
#endif
    const auto replay = run(fixture);
    BICORE_CHECK(replay == capture);
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    // The same groups were replayed without passing through bind-group lookup.
    BICORE_CHECK(ctx.bind_group_cache.cursor == 0);
#endif

    fixture.graph->bicore_qwen4_t1_generation = 2;
    fixture.set_scale(1, -5.25f);
    const auto rebuilt = run(fixture);
    BICORE_CHECK(rebuilt.uploads != capture.uploads);
    BICORE_CHECK(rebuilt.visits[1].uniform != capture.visits[1].uniform);
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    BICORE_CHECK(ctx.qwen4_t1 && ctx.qwen4_t1->is_ready());
    BICORE_CHECK(ctx.bind_group_cache.cursor == Graph::widths.size());
#endif
    BICORE_CHECK(run(fixture) == rebuilt);

    const auto old_output = ggml_webgpu_tensor_buf(fixture.graph->nodes[1]);
    const auto previous_epoch = ctx.global_ctx->buffer_generation.load(std::memory_order_relaxed);
    fixture.replace_output(1);
    BICORE_CHECK(ctx.global_ctx->buffer_generation.load(std::memory_order_relaxed) > previous_epoch);
    const auto rebound = run(fixture);
    BICORE_CHECK(rebound.visits[1].bindings[1].buffer != old_output.Get());
    BICORE_CHECK(rebound.uploads == rebuilt.uploads);
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    BICORE_CHECK(ctx.qwen4_t1 && ctx.qwen4_t1->is_ready());
    BICORE_CHECK(ctx.bind_group_cache.cursor == Graph::widths.size());
#endif
    BICORE_CHECK(run(fixture) == rebound);

#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    // A scoped rejection can make the generic encoder try a lower tier on the
    // same graph. The prepared plan must not bypass that next encode.
    const auto prior_resources = ctx.shader_lib->scoped_resource_revision();
    inject = WGPUErrorType_Validation;
    bool created = false;
    const auto unavailable = ctx.shader_lib->get_shared_expert_tail_pipeline(created);
    BICORE_CHECK(created && !unavailable.pipeline && inject == WGPUErrorType_NoError);
    BICORE_CHECK(ctx.shader_lib->scoped_resource_revision() != prior_resources);
    const auto reselection = run(fixture);
    BICORE_CHECK(ctx.qwen4_t1 && ctx.qwen4_t1->is_ready());
    BICORE_CHECK(ctx.bind_group_cache.cursor == Graph::widths.size());
    BICORE_CHECK(reselection.uploads == rebound.uploads && run(fixture) == reselection);
#endif

    fixture.graph->bicore_qwen4_t1_generation = 0;
    fixture.set_scale(2, 8.125f);
    const auto fallback = run(fixture);
    BICORE_CHECK(fallback.uploads != rebound.uploads);
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    BICORE_CHECK(!ctx.qwen4_t1 && ctx.bind_group_cache.cursor == Graph::widths.size());
#endif
}

} // namespace qwen4_t1_plan_cases
