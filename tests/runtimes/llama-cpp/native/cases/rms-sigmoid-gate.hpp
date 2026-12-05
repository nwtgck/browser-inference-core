#pragma once

namespace rms_sigmoid_gate_cases {

enum class Path {
    direct,
    with_views,
    exposed,
    outside_reader,
    gate_alias,
    shared_input,
    inactive,
    truncated,
    cold_reader,
    cold_rms_reader,
    rejected,
    terminal
};

static constexpr int64_t width = 128;
static constexpr int64_t heads = 32;
static constexpr size_t row_bytes = width * sizeof(float);
static constexpr size_t score_bytes = heads * row_bytes;
static constexpr float epsilon = 1e-6f;
static constexpr char label[] = "RMS_NORM_MUL_SIGMOID_GATE";

struct Graph {
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    transfer_cases::Memory persistent{ggml_init({65536, nullptr, true}), ggml_free};
    transfer_cases::Memory scratch{ggml_init({65536, nullptr, true}), ggml_free};
    transfer_cases::Buffer storage{nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{nullptr, ggml_gallocr_free};
    ggml_tensor *scores, *gamma, *gate, *weighted, *output;
    ggml_tensor * late_reader = nullptr;
    ggml_cgraph * graph;
    int first, stop;

    explicit Graph(Path path) {
        auto & limits = gpu.context->global_ctx->capabilities.limits;
        limits.maxComputeInvocationsPerWorkgroup = 1024;
        limits.maxComputeWorkgroupSizeX = 1024;
        gpu.context->param_arena.cleanup();
        gpu.context->param_arena.init(gpu.context->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74,
                                      limits.minStorageBufferOffsetAlignment);
        BICORE_CHECK(persistent && scratch);
        auto * scores_root = ggml_new_tensor_1d(persistent.get(), GGML_TYPE_F32, width * heads + 4);
        scores = view(persistent.get(), scores_root, 16);
        auto * gamma_root = ggml_new_tensor_1d(persistent.get(), GGML_TYPE_F32, width + 8);
        gamma = ggml_view_1d(persistent.get(), gamma_root, width, 32);
        auto * gate_root = ggml_new_tensor_1d(persistent.get(), GGML_TYPE_F32, width * heads + 12);
        auto * output_root = ggml_new_tensor_1d(persistent.get(), GGML_TYPE_F32, width * heads + 16);
        auto * output_storage = view(persistent.get(), output_root, 64);
        auto * rms_storage = path == Path::cold_rms_reader
                                 ? ggml_new_tensor_4d(persistent.get(), GGML_TYPE_F32, width, heads, 1, 1)
                                 : nullptr;
        const bool views = path == Path::with_views || path == Path::gate_alias;
        auto * gate_input = path == Path::shared_input ? scores : view(persistent.get(), gate_root, 48);
        storage.reset(ggml_backend_alloc_ctx_tensors_from_buft(persistent.get(), &gpu.type));
        BICORE_CHECK(storage);

        auto * ctx = scratch.get();
        auto * rms = ggml_rms_norm(ctx, scores, epsilon);
        weighted = ggml_mul(ctx, rms, gamma);
        // Leave two real VIEW nodes in the interval while pre-visiting their input.
        gate = views ? view(ctx, view(ctx, gate_input, 0), 0) : gate_input;
        auto * sigmoid = ggml_sigmoid(ctx, gate);
        output = ggml_mul(ctx, weighted, sigmoid);
        ggml_set_output(output);
        if (path == Path::exposed)
            ggml_set_output(weighted);

        graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, gamma);
        ggml_build_forward_expand(graph, gate_input);
        ggml_build_forward_expand(graph, output);
        stop = graph->n_nodes;
        if (path == Path::outside_reader) {
            auto * raw = ggml_view_tensor(ctx, weighted);
            BICORE_CHECK(!raw->src[0] && raw->view_src == weighted);
            auto * consumer = ggml_dup(ctx, raw);
            ggml_set_output(consumer);
            ggml_build_forward_expand(graph, consumer);
        } else if (path == Path::cold_reader || path == Path::cold_rms_reader) {
            late_reader = ggml_dup(ctx, gate_input);
            ggml_set_output(late_reader);
            ggml_build_forward_expand(graph, late_reader);
        }
        first = int(std::find(graph->nodes, graph->nodes + stop, rms) - graph->nodes);
        BICORE_CHECK(stop - first == (views ? 6 : 4) && graph->nodes[stop - 1] == output);
        allocator.reset(ggml_gallocr_new(&gpu.type));
        BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));

        // Exercise a nonzero prefix on the output and separately cover physical
        // storage reuse, independently of gallocr's choice in this small graph.
        output->buffer = output_storage->buffer;
        output->data = output_storage->data;
        if (rms_storage) {
            // Keep this late reader's allocation valid independently of the fixture's old use counts.
            rms->buffer = rms_storage->buffer;
            rms->data = rms_storage->data;
            BICORE_CHECK(!ggml_webgpu_tensor_equal(rms, weighted));
        }
        if (path == Path::with_views) {
            weighted->buffer = output->buffer;
            weighted->data = output->data;
            BICORE_CHECK(ggml_webgpu_tensor_equal(weighted, output));
        } else if (path == Path::gate_alias) {
            output->buffer = gate->buffer;
            output->data = gate->data;
            BICORE_CHECK(ggml_webgpu_tensor_equal(gate, output));
        }
        if (path == Path::inactive)
            output->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        if (path == Path::truncated)
            --stop;
    }

    static ggml_tensor * view(ggml_context * ctx, ggml_tensor * root, size_t offset) {
        return ggml_view_4d(ctx, root, width, heads, 1, 1, row_bytes, score_bytes, score_bytes, offset);
    }

    void compute() {
        auto slice = ggml_graph_view(graph, first, stop);
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
    }
};

static void fused(Path path, const std::filesystem::path & shader_directory = {}) {
    Graph fixture(path);
    commands = {};
    commands.validate_storage_usage = true;
    fixture.compute();
    BICORE_CHECK(commands.dispatches.size() == 1 && commands.executed == 1);
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.timestamp_pairs.size() == 1);
#endif
    const auto & dispatch = commands.dispatches.front();
    BICORE_CHECK(dispatch.x == heads && dispatch.y == 1 && dispatch.z == 1);
    const auto & slots = fixture.gpu.context->bind_group_cache.slots;
    const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
        return slot.group && slot.group.Get()->id == dispatch.group;
    });
    BICORE_CHECK(packet != slots.end() && packet->pipeline.Get()->name == label && packet->bindings.size() == 5);
    const ggml_tensor * tensors[] = {fixture.scores, fixture.gamma, fixture.gate, fixture.output};
    for (size_t index = 0; index < std::size(tensors); ++index) {
        const auto & binding = packet->bindings[index];
        const auto * tensor = tensors[index];
        BICORE_CHECK(binding.binding_index == index && binding.buffer.Get() == ggml_webgpu_tensor_buf(tensor).Get() &&
                     binding.offset == ggml_webgpu_tensor_align_offset(fixture.gpu.context, tensor) &&
                     binding.size == ggml_webgpu_tensor_binding_size(fixture.gpu.context, tensor));
    }
    const auto & uniform = packet->bindings.back();
    BICORE_CHECK(uniform.binding_index == 4 && uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
    std::array<uint32_t, 5> words{};
    std::memcpy(words.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(words));
    const std::array<uint32_t, 5> expected = {4, 8, 12, 16, std::bit_cast<uint32_t>(epsilon)};
    BICORE_CHECK(words == expected);
    if (!shader_directory.empty()) {
        std::ofstream file(shader_directory / (std::string(label) + ".wgsl"));
        file << packet->pipeline.Get()->code;
        file.close();
        BICORE_CHECK(file.good());
    }
}

static void fallback(Path path) {
    Graph fixture(path);
    const auto previous_pushes = pushes;
    const bool needs_rms = path == Path::cold_rms_reader;
    const bool gains_reader = path == Path::cold_reader || needs_rms;
    const int observed_index = fixture.first + (needs_rms ? 0 : 1);
    if (path == Path::rejected) {
        inject = WGPUErrorType_Validation;
    } else if (gains_reader) {
        BICORE_CHECK(ggml_node_get_use_count(fixture.graph, observed_index) == 1);
        on_wait_once = [&] { fixture.late_reader->src[0] = fixture.graph->nodes[observed_index]; };
    }
    commands = {};
    fixture.compute();
    const size_t count = needs_rms ? 4 : path == Path::inactive || path == Path::truncated ? 2 : 3;
    BICORE_CHECK(commands.dispatches.size() == count && commands.executed == count);
    const bool tried_pipeline = path == Path::rejected || gains_reader;
    BICORE_CHECK(pushes == previous_pushes + (tried_pipeline ? 3 : 0));
    if (gains_reader) {
        BICORE_CHECK(!on_wait_once && fixture.late_reader->src[0] == fixture.graph->nodes[observed_index]);
        BICORE_CHECK(ggml_node_get_use_count(fixture.graph, observed_index) == 1);
    }
    if (path == Path::rejected) {
        BICORE_CHECK(inject == WGPUErrorType_NoError);
        const auto previous_created = created;
        commands = {};
        fixture.compute();
        BICORE_CHECK(commands.dispatches.size() == count && commands.executed == count);
        BICORE_CHECK(created == previous_created && pushes == previous_pushes + 3);
    }
}

static void terminal() {
    Graph fixture(Path::terminal);
    commands = {};
    BICORE_CHECK(futures.empty());
    bool attempted = false;
    resources.before_compute_pipeline_create = [&](const std::string & name) {
        if (name == label) {
            attempted = true;
            wait_timeout = true;
        }
    };
    bool failed = false;
    try {
        fixture.compute();
    } catch (const std::runtime_error & error) {
        failed = std::string(error.what()).find("RMS sigmoid gate pipeline is terminal") != std::string::npos;
    }
    resources.before_compute_pipeline_create = {};
    BICORE_CHECK(attempted && failed && !wait_timeout && commands.dispatches.empty() && commands.submissions == 0);
    // Release the error-scope tickets through their callbacks after intercepting the abort.
    BICORE_CHECK(futures.size() == 3);
    for (const auto & entry : futures)
        entry.second.complete();
    futures.clear();
}

static void all(const std::filesystem::path & shader_directory) {
    fused(Path::direct, shader_directory);
    fused(Path::with_views);
    for (const auto path : {Path::exposed, Path::outside_reader, Path::gate_alias, Path::shared_input, Path::inactive,
                            Path::truncated, Path::cold_reader, Path::cold_rms_reader, Path::rejected}) {
        fallback(path);
    }
    terminal();
}

} // namespace rms_sigmoid_gate_cases
