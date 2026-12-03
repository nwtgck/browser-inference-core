#pragma once

namespace indexed_iq3s_hybrid_cases {

enum class Guard {
    none,
    mixed_quant,
    separate_input,
    separate_ids,
    per_expert_input,
    exposed,
    direct_reader,
    view_reader,
    split_graph,
    shared_limit,
    invocation_limit,
    size_x_limit,
    grid_limit,
    storage_limit,
    binding_limit,
};

struct Projections {
    ggml_tensor * gate;
    ggml_tensor * up;
    ggml_tensor * dst;
};

struct Fixture {
    static constexpr int64_t k = 2560, m = 640, experts = 512, used = 10;
    static constexpr uint64_t alignment = 256;
    static constexpr uint64_t weight_span = 360448000;

    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    transfer_cases::Memory memory{ggml_init({256 * 1024, nullptr, true}), ggml_free};
    ggml_cgraph * graph = ggml_new_graph_custom(memory.get(), 64, false);
    ggml_cgraph slice{};
    std::array<ggml_backend_buffer, 48> wrappers{};
    std::vector<ggml_backend_webgpu_buffer_context> storage;
    std::array<Projections, 2> projections{};
    const size_t triplet_count;
    const uint32_t stride_ids;
    int64_t tokens;
    ggml_tensor * gate_weight;
    ggml_tensor * up_weight;
    ggml_tensor * input;
    ggml_tensor * ids;

    explicit Fixture(Guard guard, uint32_t stride_ids = 512, size_t triplet_count = 1, int64_t tokens = 128,
                     ggml_type weight_type = GGML_TYPE_IQ3_S)
        : triplet_count(triplet_count), stride_ids(stride_ids), tokens(tokens) {
        BICORE_CHECK(memory && graph && triplet_count > 0 && triplet_count <= projections.size());
        auto & global = *gpu.context->global_ctx;
        global.vendor = "apple";
        // Isolate the hybrid bundle from the ordinary indexed path's 12-byte live-grid buffer.
        global.indexed_live_grid_state.store(webgpu_global_context_struct::indexed_live_grid_phase::rejected);
        auto & limits = global.capabilities.limits;
        limits.maxBufferSize = 512u * 1024 * 1024;
        const uint64_t bank_span = uint64_t(ggml_row_size(weight_type, k)) * m * experts;
        limits.maxStorageBufferBindingSize = guard == Guard::mixed_quant ? limits.maxBufferSize : bank_span;
        limits.maxComputeWorkgroupStorageSize = guard == Guard::shared_limit ? 18703 : 18704;
        limits.maxComputeInvocationsPerWorkgroup = guard == Guard::invocation_limit ? 255 : 256;
        limits.maxComputeWorkgroupSizeX = guard == Guard::size_x_limit ? 255 : 256;
        limits.maxComputeWorkgroupsPerDimension = guard == Guard::grid_limit ? 2679 : 2680;
        limits.maxStorageBuffersPerShaderStage = guard == Guard::storage_limit ? 5 : 6;
        limits.maxBindingsPerBindGroup = guard == Guard::binding_limit ? 6 : 7;
        gpu.context->param_arena.cleanup();
        gpu.context->param_arena.init(global.device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, alignment);

        storage.reserve(wrappers.size());
        auto * context = memory.get();
        gate_weight = place(ggml_new_tensor_3d(context, weight_type, k, m, experts));
        up_weight = place(
            ggml_new_tensor_3d(context, guard == Guard::mixed_quant ? GGML_TYPE_IQ4_XS : weight_type, k, m, experts));
        const int64_t input_rows = guard == Guard::per_expert_input ? used : 1;
        input = place(ggml_new_tensor_3d(context, GGML_TYPE_F32, k, input_rows, tokens));
        ids = make_ids();
        auto * up_input = guard == Guard::separate_input ? place(ggml_dup_tensor(context, input)) : input;
        auto * up_ids = guard == Guard::separate_ids ? make_ids() : ids;
        project(up_input, up_ids);

        auto * gate = projections[0].gate;
        if (guard == Guard::exposed) {
            ggml_set_output(gate);
        }
        if (guard == Guard::direct_reader || guard == Guard::view_reader) {
            auto * source = gate;
            if (guard == Guard::view_reader) {
                source = ggml_view_tensor(context, gate);
                BICORE_CHECK(source->view_src == gate && !source->src[0]);
                BICORE_CHECK(ggml_backend_view_init(source) == GGML_STATUS_SUCCESS);
            }
            auto * reader = place(ggml_dup(context, source));
            ggml_set_output(reader);
            ggml_build_forward_expand(graph, reader);
        }
        if (guard == Guard::split_graph) {
            BICORE_CHECK(graph->nodes[graph->n_nodes - 1] == projections[0].dst);
            slice = ggml_graph_view(graph, 0, graph->n_nodes - 1);
            graph = &slice;
        }
    }

    void project(ggml_tensor * up_input, ggml_tensor * up_ids) {
        for (size_t i = 0; i < triplet_count; ++i) {
            auto * gate = place(ggml_mul_mat_id(memory.get(), gate_weight, input, ids));
            auto * up = place(ggml_mul_mat_id(memory.get(), up_weight, up_input, up_ids));
            auto * dst = place(ggml_swiglu_split(memory.get(), gate, up));
            projections[i] = {gate, up, dst};
            ggml_build_forward_expand(graph, dst);
        }
    }

    void rebuild_for_tokens(int64_t count) {
        tokens = count;
        input = place(ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, k, 1, tokens));
        ids = make_ids();
        graph = ggml_new_graph_custom(memory.get(), 64, false);
        project(input, ids);
    }

    ggml_tensor * place(ggml_tensor * tensor) {
        auto & buffer = wrappers.at(storage.size());
        auto * handle = new WGPUBufferImpl;
        handle->logical_size = alignment + ggml_backend_buft_get_alloc_size(&gpu.type, tensor);
        handle->usage = WGPUBufferUsage_Storage;
        storage.emplace_back(wgpu::Buffer::Acquire(handle), "metadata-only IQ3_S hybrid operand",
                             gpu.context->global_ctx);
        buffer.buft = &gpu.type;
        buffer.iface.get_base = ggml_backend_webgpu_buffer_get_base;
        buffer.context = &storage.back();
        buffer.size = handle->logical_size;
        tensor->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + alignment);
        tensor->buffer = &buffer;
        return tensor;
    }

    ggml_tensor * make_ids() {
        auto * root = place(ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, stride_ids, tokens));
        if (stride_ids == used) {
            return root;
        }
        auto * view = ggml_view_2d(memory.get(), root, used, tokens, root->nb[1], 0);
        BICORE_CHECK(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
        return view;
    }

    void record(size_t expected) {
        const auto prior_waits = waits;
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
        BICORE_CHECK(commands.dispatches.size() == expected && commands.queue_waits == 0);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(waits == prior_waits + 1 && commands.timestamp_pairs.size() == expected);
        BICORE_CHECK(commands.resolved_queries == std::vector<uint32_t>{uint32_t(2 * expected)});
#else
        BICORE_CHECK(waits == prior_waits && commands.executed == 0);
#endif
        drain_queue(gpu.context->global_ctx->queue.Get());
        commands.on_direct_dispatch = {};
        BICORE_CHECK(commands.executed == expected && futures.empty());
    }

    void ordinary(size_t count) {
        commands = {};
        record(count);
        BICORE_CHECK(commands.indirect_grids.empty());
    }

    const webgpu_bind_group_cache::slot & at(size_t index) const {
        const auto & dispatch = commands.dispatches.at(index);
        const auto & slots = gpu.context->bind_group_cache.slots;
        const auto slot = std::find_if(slots.begin(), slots.end(), [&](const auto & entry) {
            return entry.group && entry.group.Get()->id == dispatch.group;
        });
        BICORE_CHECK(slot != slots.end() && slot->pipeline.Get()->id == dispatch.pipeline);
        return *slot;
    }

    template <size_t N>
    static void params(const webgpu_bind_group_cache::slot & slot, const std::array<uint32_t, N> & expected) {
        const auto & uniform = slot.bindings.back();
        const auto & bytes = uniform.buffer.Get()->bytes;
        BICORE_CHECK(uniform.binding_index == 6 && uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES &&
                     uniform.offset + sizeof(expected) <= bytes.size());
        BICORE_CHECK(std::memcmp(bytes.data() + uniform.offset, expected.data(), sizeof(expected)) == 0);
    }

    static void operand(const webgpu_bind_group_cache::slot & slot, uint32_t binding, const ggml_tensor * tensor,
                        uint64_t span) {
        const auto & entry = slot.bindings.at(binding);
        BICORE_CHECK(entry.binding_index == binding && entry.buffer.Get() == ggml_webgpu_tensor_buf(tensor).Get() &&
                     entry.offset == alignment && entry.size == span);
    }

    std::pair<WGPUBuffer, WGPUBuffer> hybrid() {
        commands = {};
        size_t gathers = 0;
        const std::array<std::array<uint32_t, 6>, 2> arguments{{{10, 1, 1, 15, 1, 1}, {0, 1, 1, 0, 1, 1}}};
        commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
            BICORE_CHECK(group.bindings.size() == 7 && gathers < triplet_count);
            const auto & indirect = group.bindings[4];
            BICORE_CHECK(indirect.binding == 4 && indirect.offset == 0 && indirect.size == 24 &&
                         indirect.buffer->bytes.size() >= 24);
            std::memcpy(indirect.buffer->bytes.data(), arguments[gathers++].data(), 24);
        };
        record(3 * triplet_count);
        BICORE_CHECK(gathers == triplet_count && commands.buffers_created == 0);
        WGPUBuffer scratch = nullptr;
        WGPUBuffer indirect = nullptr;
        std::vector<std::array<uint32_t, 3>> grids;
        for (size_t i = 0; i < triplet_count; ++i) {
            const size_t first = 3 * i;
            const auto & gather_dispatch = commands.dispatches[first];
            const auto & gather = at(first);
            const auto & short_main = at(first + 1);
            const auto & dense_main = at(first + 2);
            const auto & projected = projections[i];
            BICORE_CHECK(!gather_dispatch.arguments && gather_dispatch.x == 1 && gather_dispatch.y == 1 &&
                         gather_dispatch.z == 1 && gather.bindings.size() == 7);
            BICORE_CHECK(gather.pipeline.Get() != short_main.pipeline.Get() &&
                         gather.pipeline.Get() != dense_main.pipeline.Get() &&
                         short_main.pipeline.Get() != dense_main.pipeline.Get());
            const auto batch = uint32_t(tokens);
            const auto * prefix =
                gate_weight->type == GGML_TYPE_IQ3_XXS ? "mul_mat_id_iq3xxs_hybrid_" : "mul_mat_id_iq3s_hybrid_";
            BICORE_CHECK(gather.pipeline.Get()->name == std::string(prefix) + "gather" &&
                         short_main.pipeline.Get()->name == std::string(prefix) + "short" &&
                         dense_main.pipeline.Get()->name == std::string(prefix) + "dense");
            const uint64_t input_span = uint64_t(batch) * k * sizeof(float);
            const uint64_t output_span = uint64_t(batch) * m * used * sizeof(float);
            operand(gather, 0, ids, uint64_t((batch - 1) * stride_ids + used) * sizeof(int32_t));
            operand(gather, 3, projected.dst, output_span);
            params(gather, std::array<uint32_t, 8>{0, 0, 512, 10, batch, stride_ids, 640, 5});
            const auto & positions = gather.bindings[1];
            const auto & short_tiles = gather.bindings[2];
            const auto & args = gather.bindings[4];
            const auto & dense_tiles = gather.bindings[5];
            BICORE_CHECK(positions.binding_index == 1 && positions.offset == 0 && positions.size == 5120);
            BICORE_CHECK(short_tiles.binding_index == 2 && short_tiles.offset == 5120 && short_tiles.size == 6436);
            BICORE_CHECK(dense_tiles.binding_index == 5 && dense_tiles.offset == 11776 && dense_tiles.size == 6436);
            BICORE_CHECK(args.binding_index == 4 && args.offset == 0 && args.size == 24 &&
                         args.buffer.Get()->usage == (WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect));
            BICORE_CHECK(positions.buffer.Get() == short_tiles.buffer.Get() &&
                         positions.buffer.Get() == dense_tiles.buffer.Get() &&
                         positions.buffer.Get() != args.buffer.Get());
            BICORE_CHECK(!i || (scratch == positions.buffer.Get() && indirect == args.buffer.Get()));
            scratch = positions.buffer.Get();
            indirect = args.buffer.Get();
            for (size_t branch = 0; branch < 2; ++branch) {
                const auto & main = branch ? dense_main : short_main;
                const auto & tiles = branch ? dense_tiles : short_tiles;
                const auto & dispatch = commands.dispatches[first + 1 + branch];
                BICORE_CHECK(dispatch.arguments == indirect && dispatch.argument_offset == 12 * branch &&
                             main.bindings.size() == 7);
                operand(main, 0, gate_weight, ggml_nbytes(gate_weight));
                operand(main, 1, up_weight, ggml_nbytes(up_weight));
                operand(main, 2, input, input_span);
                operand(main, 3, projected.dst, output_span);
                BICORE_CHECK(main.bindings[4].binding_index == 4 && main.bindings[4].buffer.Get() == scratch &&
                             main.bindings[4].offset == positions.offset && main.bindings[4].size == positions.size);
                BICORE_CHECK(main.bindings[5].binding_index == 5 && main.bindings[5].buffer.Get() == scratch &&
                             main.bindings[5].offset == tiles.offset && main.bindings[5].size == tiles.size);
                BICORE_CHECK(std::none_of(main.bindings.begin(), main.bindings.end(),
                                          [&](const auto & binding) { return binding.buffer.Get() == indirect; }));
                params(main, std::array<uint32_t, 16>{0, 0, 0, 0, 2560, 640, 512, 10, batch, 1, 10, 10, 2560, 6400,
                                                      6400, 2560});
                grids.push_back({arguments[i][3 * branch], 1, 1});
            }
        }
        BICORE_CHECK(commands.indirect_grids == grids);
        return {scratch, indirect};
    }
};

static void complete_scope() {
    BICORE_CHECK(!spontaneous_scopes.empty());
    auto callback = spontaneous_scopes.extract(std::prev(spontaneous_scopes.end()));
    callback.mapped().complete();
}

static void lifecycle(uint32_t stride, bool reject, uint32_t cold_batch_size) {
    BICORE_CHECK(spontaneous_scopes.empty());
    Fixture fixture(Guard::none, stride, 2);
    fixture.gpu.context->global_ctx->command_submit_batch_size = cold_batch_size;
    const auto original_pushes = pushes;
    std::vector<unsigned> submissions_at_creation;
    resources.before_compute_pipeline_create = [&](const std::string & label) {
        if (label.starts_with("mul_mat_id_iq3s_hybrid_")) {
            submissions_at_creation.push_back(commands.submissions);
        }
    };
    if (reject) {
        resources.buffer_error = [](uint64_t bytes) {
            return bytes == 24 ? WGPUErrorType_OutOfMemory : WGPUErrorType_NoError;
        };
    }
    fixture.ordinary(10);
    resources.before_compute_pipeline_create = {};
    resources.buffer_error = {};
    const std::vector<unsigned> expected_submissions{1, 1, 1};
    BICORE_CHECK(submissions_at_creation == expected_submissions);
    BICORE_CHECK(pushes == original_pushes + 3 && spontaneous_scopes.size() == 3 && commands.buffers_created == 2);
    complete_scope();
    fixture.ordinary(10);
    BICORE_CHECK(pushes == original_pushes + 3 && spontaneous_scopes.size() == 2 && commands.buffers_created == 0);
    complete_scope();
    complete_scope();
    if (reject) {
        fixture.ordinary(10);
        fixture.ordinary(10);
    } else {
        const auto handles = fixture.hybrid();
        const auto pipelines = created;
        fixture.gpu.context->global_ctx->command_submit_batch_size = 3;
        BICORE_CHECK(fixture.hybrid() == handles && created == pipelines);
        for (const auto & projected : fixture.projections) {
            auto * reader = fixture.place(ggml_dup(fixture.memory.get(), projected.dst));
            ggml_build_forward_expand(fixture.graph, reader);
            reader->src[0] = projected.gate;
            auto * const * nodes = fixture.graph->nodes;
            const auto gate = std::find(nodes, nodes + fixture.graph->n_nodes, projected.gate);
            BICORE_CHECK(gate != nodes + fixture.graph->n_nodes &&
                         ggml_node_get_use_count(fixture.graph, int(gate - nodes)) == 1);
        }
        fixture.ordinary(12);
    }
    BICORE_CHECK(pushes == original_pushes + 3 && spontaneous_scopes.empty() && commands.buffers_created == 0);
}

static void warm_batch_sizes() {
    Fixture fixture(Guard::none);
    const auto before = pushes;
    fixture.ordinary(5);
    BICORE_CHECK(spontaneous_scopes.size() == 3 && pushes == before + 3);
    complete_scope();
    complete_scope();
    complete_scope();
    const auto handles = fixture.hybrid();
    const auto pipelines = created;
    for (const auto tokens : {39, 90, 109, 127}) {
        fixture.rebuild_for_tokens(tokens);
        BICORE_CHECK(fixture.hybrid() == handles && created == pipelines);
    }
    for (const auto tokens : {38, 129}) {
        fixture.rebuild_for_tokens(tokens);
        fixture.ordinary(5);
    }
    BICORE_CHECK(pushes == before + 3 && spontaneous_scopes.empty());
}

static void complete_pipeline(bool last, WGPUCreatePipelineAsyncStatus status = WGPUCreatePipelineAsyncStatus_Success) {
    BICORE_CHECK(!spontaneous_pipelines.empty());
    const auto index = last ? std::prev(spontaneous_pipelines.end()) : spontaneous_pipelines.begin();
    auto callback = spontaneous_pipelines.extract(index);
    callback.mapped()(status);
}

static void asynchronous_lifecycle(bool reject, ggml_type type = GGML_TYPE_IQ3_S) {
    BICORE_CHECK(spontaneous_pipelines.empty() && spontaneous_scopes.empty());
    Fixture fixture(Guard::none, 512, 1, 128, type);
    const auto before_pushes = pushes;
    defer_compute_pipeline = true;
    fixture.ordinary(5);
    defer_compute_pipeline = false;
    BICORE_CHECK(spontaneous_pipelines.size() == 3 && spontaneous_scopes.size() == 3);
    complete_pipeline(true,
                      reject ? WGPUCreatePipelineAsyncStatus_ValidationError : WGPUCreatePipelineAsyncStatus_Success);
    complete_scope();
    complete_pipeline(false);
    if (type == GGML_TYPE_IQ3_XXS) {
        fixture.rebuild_for_tokens(109);
    }
    fixture.ordinary(5);
    complete_scope();
    complete_scope();
    // Error scopes are done. The remaining pipeline can still be pending.
    fixture.ordinary(5);
    const auto released = resources.pipelines_released;
    complete_pipeline(false);
    if (reject) {
        fixture.ordinary(5);
        BICORE_CHECK(resources.pipelines_released == released + 2);
        fixture.ordinary(5);
    } else {
        fixture.hybrid();
    }
    BICORE_CHECK(pushes == before_pushes + 3 && spontaneous_pipelines.empty() && spontaneous_scopes.empty());
}

static void abandoned_asynchronous_lifecycle() {
    BICORE_CHECK(spontaneous_pipelines.empty() && spontaneous_scopes.empty());
    auto fixture = std::make_unique<Fixture>(Guard::none);
    defer_compute_pipeline = true;
    fixture->ordinary(5);
    defer_compute_pipeline = false;
    const std::weak_ptr first = fixture->gpu.context->iq3s_prefill->pipeline.pending[0];
    complete_pipeline(false);
    fixture.reset();
    BICORE_CHECK(first.expired());
    const auto released = resources.pipelines_released;
    complete_scope();
    complete_pipeline(true, WGPUCreatePipelineAsyncStatus_InternalError);
    complete_scope();
    complete_pipeline(false);
    complete_scope();
    BICORE_CHECK(resources.pipelines_released == released + 1);
    BICORE_CHECK(spontaneous_pipelines.empty() && spontaneous_scopes.empty());
}

static void terminal_asynchronous_lifecycle(bool lost) {
    Fixture fixture(Guard::none);
    defer_compute_pipeline = true;
    fixture.ordinary(5);
    defer_compute_pipeline = false;
    auto & ctx = fixture.gpu.context;
    auto & control = ctx->global_ctx->optional_device->control;
    control.lost.store(lost, std::memory_order_release);
    complete_pipeline(true, WGPUCreatePipelineAsyncStatus_CallbackCancelled);
    complete_pipeline(false);
    complete_pipeline(false);
    complete_scope();
    complete_scope();
    complete_scope();
    bool aborted = false;
    try {
        webgpu_iq3s_prefill::snapshot(ctx);
    } catch (const std::runtime_error & error) {
        aborted = std::string_view(error.what()).starts_with("ggml_webgpu: IQ3_S prefill bundle completion failed");
    }
    using ggml_webgpu_optional::Fatal;
    BICORE_CHECK(aborted && control.terminal && ctx->iq3s_prefill->outcome == ggml_webgpu_optional::Outcome::terminal);
    BICORE_CHECK(ctx->iq3s_prefill->fatal == (lost ? Fatal::device_lost : Fatal::callback_failed));
    BICORE_CHECK(spontaneous_pipelines.empty() && spontaneous_scopes.empty());
}

static void partial_registration_failure(PipelineRegistrationFailure failure) {
    auto fixture = std::make_unique<Fixture>(Guard::none);
    defer_compute_pipeline = true;
    fail_second_pipeline = failure;
    bool aborted = false;
    try {
        fixture->ordinary(5);
    } catch (const std::runtime_error & error) {
        aborted = std::string_view(error.what()).starts_with("ggml_webgpu: IQ3_S prefill bundle issue failed");
    }
    defer_compute_pipeline = false;
    fail_second_pipeline = PipelineRegistrationFailure::none;
    auto & ctx = fixture->gpu.context;
    BICORE_CHECK(aborted && !ctx->iq3s_prefill && ctx->global_ctx->optional_device->control.terminal);
    BICORE_CHECK(commands.submissions == 1 && commands.dispatches.size() == 5 && spontaneous_scopes.empty());
    const bool second_registered = failure == PipelineRegistrationFailure::throw_after_registration;
    BICORE_CHECK(spontaneous_pipelines.size() == (second_registered ? 2 : 1));
    drain_queue(ctx->global_ctx->queue.Get());
    // The terminal issue path stops making device calls. Discard the checked
    // scope stack to model device shutdown in the recorder.
    auto & scopes = ctx->global_ctx->device.Get()->scopes;
    BICORE_CHECK(scopes.size() == 3 && scopes[0].first == WGPUErrorFilter_OutOfMemory &&
                 scopes[1].first == WGPUErrorFilter_Internal && scopes[2].first == WGPUErrorFilter_Validation);
    scopes.clear();
    fixture.reset();
    const auto released = resources.pipelines_released;
    complete_pipeline(false);
    // A callback that may still arrive for pipeline 2 must not hold pipeline 1.
    BICORE_CHECK(resources.pipelines_released == released + 1);
    if (second_registered) {
        complete_pipeline(false);
        BICORE_CHECK(resources.pipelines_released == released + 2);
    }
    BICORE_CHECK(spontaneous_pipelines.empty());
}

static void iq3xxs_admission() {
    for (const int64_t tokens : {89, 90, 109, 127}) {
        Fixture cold(Guard::none, 512, 1, tokens, GGML_TYPE_IQ3_XXS);
        const auto before = pushes;
        cold.ordinary(5);
        BICORE_CHECK(pushes == before && spontaneous_scopes.empty() && spontaneous_pipelines.empty() &&
                     commands.buffers_created == 0 && !cold.gpu.context->iq3xxs_prefill);
    }

    Fixture fixture(Guard::none, 512, 1, 128, GGML_TYPE_IQ3_XXS);
    const auto supports_ordinary = [&] {
        const auto & projected = fixture.projections[0];
        return ggml_backend_dev_supports_op(&fixture.gpu.device, projected.gate) &&
               ggml_backend_dev_supports_op(&fixture.gpu.device, projected.up) &&
               ggml_backend_dev_supports_op(&fixture.gpu.device, projected.dst);
    };
    const auto select = [&] {
        webgpu_fusion_view_sources views(*fixture.graph);
        auto * const * begin = fixture.graph->nodes;
        auto * const * end = begin + fixture.graph->n_nodes;
        const auto * gate = std::find(begin, end, fixture.projections[0].gate);
        BICORE_CHECK(gate != end);
        return webgpu_iq3s_prefill::plan(fixture.gpu.context, *fixture.graph, int(gate - begin), views,
                                         GGML_TYPE_IQ3_XXS)
            .has_value();
    };
    BICORE_CHECK(select() && supports_ordinary());
    auto & gate = fixture.storage[0].buffer;
    auto & up = fixture.storage[1].buffer;
    const auto up_handle = up;
    up = gate;
    BICORE_CHECK(!select());
    up = up_handle;
    const auto physical = up.Get()->logical_size;
    BICORE_CHECK(physical == Fixture::alignment + 321126400);
    up.Get()->logical_size = physical - sizeof(uint32_t);
    BICORE_CHECK(!select());
    up.Get()->logical_size = physical;
    const auto before = pushes;
    fixture.ordinary(5);
    BICORE_CHECK(pushes == before + 3 && spontaneous_scopes.size() == 3);
    complete_scope();
    fixture.rebuild_for_tokens(90);
    BICORE_CHECK(select() && supports_ordinary());
    fixture.ordinary(5);
    BICORE_CHECK(pushes == before + 3 && spontaneous_scopes.size() == 2 && commands.buffers_created == 0);
    while (!spontaneous_scopes.empty()) {
        complete_scope();
    }
    const auto handles = fixture.hybrid();

    // The Flash Next bank shape needs a full binding in both the stock and fused paths.
    auto & limits = fixture.gpu.context->global_ctx->capabilities.limits;
    const auto binding_limit = limits.maxStorageBufferBindingSize;
    BICORE_CHECK(binding_limit == 321126400);
    limits.maxStorageBufferBindingSize = binding_limit - sizeof(uint32_t);
    const auto & projected = fixture.projections[0];
    BICORE_CHECK(!select() && !ggml_backend_dev_supports_op(&fixture.gpu.device, projected.gate) &&
                 !ggml_backend_dev_supports_op(&fixture.gpu.device, projected.up) &&
                 ggml_backend_dev_supports_op(&fixture.gpu.device, projected.dst));
    limits.maxStorageBufferBindingSize = binding_limit;
    BICORE_CHECK(fixture.hybrid() == handles);

    const auto pipelines = created;
    for (const int64_t tokens : {96, 97, 109, 127}) {
        fixture.rebuild_for_tokens(tokens);
        BICORE_CHECK(select() && supports_ordinary());
        BICORE_CHECK(fixture.hybrid() == handles && created == pipelines);
    }
    for (const int64_t tokens : {89, 129}) {
        fixture.rebuild_for_tokens(tokens);
        BICORE_CHECK(!select() && supports_ordinary());
        fixture.ordinary(5);
    }
    BICORE_CHECK(pushes == before + 3 && spontaneous_scopes.empty());
}

static void independent_iq3_formats(bool reject_xxs) {
    BICORE_CHECK(spontaneous_pipelines.empty() && spontaneous_scopes.empty());
    Fixture fixture(Guard::none);
    const auto before = pushes;
    fixture.ordinary(5);
    while (!spontaneous_scopes.empty()) {
        complete_scope();
    }
    const auto iq3s_handles = fixture.hybrid();
    auto * s_gate = fixture.gate_weight;
    auto * s_up = fixture.up_weight;
    auto * meta = fixture.memory.get();
    auto * xxs_gate =
        fixture.place(ggml_new_tensor_3d(meta, GGML_TYPE_IQ3_XXS, Fixture::k, Fixture::m, Fixture::experts));
    auto * xxs_up =
        fixture.place(ggml_new_tensor_3d(meta, GGML_TYPE_IQ3_XXS, Fixture::k, Fixture::m, Fixture::experts));
    const auto use_banks = [&](ggml_tensor * gate, ggml_tensor * up) {
        fixture.gate_weight = gate;
        fixture.up_weight = up;
        fixture.graph = ggml_new_graph_custom(meta, 64, false);
        fixture.project(fixture.input, fixture.ids);
    };

    // A mixed pair remains on the ordinary path even while one format is ready.
    use_banks(xxs_gate, s_up);
    fixture.ordinary(5);
    BICORE_CHECK(pushes == before + 3 && !fixture.gpu.context->iq3xxs_prefill);
    use_banks(xxs_gate, xxs_up);
    defer_compute_pipeline = true;
    fixture.ordinary(5);
    defer_compute_pipeline = false;
    BICORE_CHECK(spontaneous_pipelines.size() == 3 && spontaneous_scopes.size() == 3 && pushes == before + 6);

    use_banks(s_gate, s_up);
    BICORE_CHECK(fixture.hybrid() == iq3s_handles);
    BICORE_CHECK(spontaneous_pipelines.size() == 3 && spontaneous_scopes.size() == 3);
    complete_pipeline(true, reject_xxs ? WGPUCreatePipelineAsyncStatus_ValidationError
                                       : WGPUCreatePipelineAsyncStatus_Success);
    while (!spontaneous_pipelines.empty()) {
        complete_pipeline(false);
    }
    while (!spontaneous_scopes.empty()) {
        complete_scope();
    }

    use_banks(xxs_gate, xxs_up);
    if (reject_xxs) {
        fixture.ordinary(5);
        fixture.ordinary(5);
    } else {
        const auto xxs_handles = fixture.hybrid();
        BICORE_CHECK(xxs_handles.first != iq3s_handles.first && xxs_handles.second != iq3s_handles.second);
        BICORE_CHECK(fixture.hybrid() == xxs_handles);
    }
    use_banks(s_gate, s_up);
    BICORE_CHECK(fixture.hybrid() == iq3s_handles && pushes == before + 6);
    BICORE_CHECK(spontaneous_pipelines.empty() && spontaneous_scopes.empty());
}

static void all() {
    // Exercise both the tail submit and an early batch submit.
    lifecycle(512, false, 64);
    lifecycle(10, false, 3);
    lifecycle(512, true, 64);
    warm_batch_sizes();
    asynchronous_lifecycle(false);
    asynchronous_lifecycle(true);
    asynchronous_lifecycle(false, GGML_TYPE_IQ3_XXS);
    asynchronous_lifecycle(true, GGML_TYPE_IQ3_XXS);
    iq3xxs_admission();
    independent_iq3_formats(false);
    independent_iq3_formats(true);
    abandoned_asynchronous_lifecycle();
    terminal_asynchronous_lifecycle(false);
    terminal_asynchronous_lifecycle(true);
    partial_registration_failure(PipelineRegistrationFailure::return_zero);
    partial_registration_failure(PipelineRegistrationFailure::throw_after_registration);
    for (const auto tokens : {38, 39, 90, 109, 129}) {
        const auto original_pushes = pushes;
        Fixture fixture(Guard::none, 512, 1, tokens);
        fixture.ordinary(5);
        BICORE_CHECK(pushes == original_pushes && spontaneous_scopes.empty() && commands.buffers_created == 0);
    }
    for (const auto guard :
         {Guard::mixed_quant, Guard::separate_input, Guard::separate_ids, Guard::per_expert_input, Guard::exposed,
          Guard::direct_reader, Guard::view_reader, Guard::split_graph, Guard::shared_limit, Guard::invocation_limit,
          Guard::size_x_limit, Guard::grid_limit, Guard::storage_limit, Guard::binding_limit}) {
        const auto original_pushes = pushes;
        Fixture fixture(guard);
        const bool reader = guard == Guard::direct_reader || guard == Guard::view_reader;
        fixture.ordinary(guard == Guard::split_graph ? 4 : reader ? 6 : 5);
        BICORE_CHECK(pushes == original_pushes && spontaneous_scopes.empty() && commands.buffers_created == 0);
    }
}

} // namespace indexed_iq3s_hybrid_cases
