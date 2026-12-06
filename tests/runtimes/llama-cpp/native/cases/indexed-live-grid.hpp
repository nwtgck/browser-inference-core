#pragma once

namespace indexed_live_grid_cases {

enum class Grid { direct, capped, indirect, binned };
using MainPipelines = std::array<unsigned, 2>;

struct Matrix {
    ggml_type type;
    int64_t k, m, experts, used, input_rows;
    uint32_t row_tile, max_tiles;
    ggml_prec accumulator;
    int64_t tokens = 128;
    bool split_weights = false;
};

constexpr Matrix split_q2{GGML_TYPE_Q2_0, 640, 2560, 512, 10, 10, 32, 536, GGML_PREC_UNDEFINED, 128, true};
constexpr Matrix single_q2{GGML_TYPE_Q2_0, 1152, 2304, 128, 8, 8, 128, 156, GGML_PREC_UNDEFINED};
constexpr Matrix paired_q4{GGML_TYPE_Q4_0, 2816, 1408, 48, 8, 1, 64, 78, GGML_PREC_UNDEFINED};
constexpr Matrix iq4_broadcast{GGML_TYPE_IQ4_NL, 2304, 2304, 128, 8, 1, 64, 156, GGML_PREC_UNDEFINED};
constexpr Matrix iq4_per_slot{GGML_TYPE_IQ4_NL, 1152, 2304, 128, 8, 8, 64, 156, GGML_PREC_UNDEFINED};
constexpr Matrix nvfp4_broadcast{GGML_TYPE_NVFP4, 2304, 2304, 128, 8, 1, 64, 156, GGML_PREC_BF16};
constexpr Matrix nvfp4_per_slot{GGML_TYPE_NVFP4, 1152, 2304, 128, 8, 8, 64, 156, GGML_PREC_BF16};

struct Graph {
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    transfer_cases::Memory memory{ggml_init({128 * 1024, nullptr, true}), ggml_free};
    ggml_cgraph * graph = ggml_new_graph_custom(memory.get(), 16, false);
    std::array<ggml_backend_buffer, 7> allocations{};
    std::vector<ggml_backend_webgpu_buffer_context> storage;
    const bool split;
    const bool scaled;
    const uint32_t row_groups;
    const uint32_t full_grid;

    explicit Graph(const Matrix & matrix, std::string_view vendor = {})
        : split(matrix.split_weights), scaled(ggml_needs_scale(matrix.type)),
          row_groups(CEIL_DIV(matrix.m, matrix.row_tile)), full_grid(row_groups * matrix.max_tiles) {
        auto & global = *gpu.context->global_ctx;
        global.vendor = vendor;
        global.command_submit_batch_size = 32;
        auto & limits = global.capabilities.limits;
        limits.maxBufferSize = (split ? 256 : 512) * 1024 * 1024;
        uint32_t binding_limit_mib = split || matrix.type == GGML_TYPE_Q2_0 ? 128 : 512;
        if (split && matrix.type == GGML_TYPE_Q2_0 && matrix.experts == 128) {
            binding_limit_mib = 48;
        }
        limits.maxStorageBufferBindingSize = binding_limit_mib * 1024 * 1024;
        auto * weights = ggml_new_tensor_3d(memory.get(), matrix.type, matrix.k, matrix.m, matrix.experts);
        auto * inputs = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, matrix.k, matrix.input_rows, matrix.tokens);
        auto * ids_a = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, matrix.used, matrix.tokens);
        auto * ids_b = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, matrix.used, matrix.tokens);
        auto * scale = scaled ? ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, matrix.experts) : nullptr;
        auto * out_a = ggml_mul_mat_id_ext(memory.get(), weights, inputs, ids_a, scale, nullptr);
        auto * out_b = ggml_mul_mat_id_ext(memory.get(), weights, inputs, ids_b, scale, nullptr);
        if (matrix.accumulator != GGML_PREC_UNDEFINED) {
            BICORE_CHECK(ggml_prec_set_acc(out_a, matrix.accumulator) && ggml_prec_set_acc(out_b, matrix.accumulator));
        }
        ggml_build_forward_expand(graph, out_a);
        ggml_build_forward_expand(graph, out_b);
        BICORE_CHECK(ggml_graph_n_nodes(graph) == 2);

        // The recorder needs binding bounds for the resident operands. Actual
        // bytes are used only for parameters and the device-written argument.
        const std::array tensors{weights, inputs, ids_a, ids_b, out_a, out_b, scale};
        storage.reserve(tensors.size());
        for (size_t i = 0; i < tensors.size() && tensors[i]; ++i) {
            auto * tensor = tensors[i];
            const size_t size = ggml_backend_buft_get_alloc_size(&gpu.type, tensor);
            auto * handle = new WGPUBufferImpl;
            handle->logical_size = size;
            handle->usage = WGPUBufferUsage_Storage;
            storage.emplace_back(wgpu::Buffer::Acquire(handle), "indexed operand", gpu.context->global_ctx);
            auto & allocation = allocations[i];
            allocation.buft = &gpu.type;
            allocation.iface.get_base = ggml_backend_webgpu_buffer_get_base;
            allocation.context = &storage.back();
            allocation.size = size;
            tensor->data = webgpu_ptr_base;
            tensor->buffer = &allocation;
        }
        BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, out_a));
        BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, out_b));
    }

    MainPipelines run(Grid expected, unsigned pipeline_waits = 0) {
        commands = {};
        const bool binned = expected == Grid::binned;
        const bool indirect = expected == Grid::indirect || binned;
        if (indirect) {
            // Model only the two producer writes. The indirect API recorder
            // reads each buffer at execution time, so reordering or reusing a
            // stale grid breaks the nonzero-to-zero transition.
            commands.on_direct_dispatch = [rows = row_groups, binned,
                                           writes = 0](const WGPUBindGroupImpl & group) mutable {
                if (group.bindings.size() == 4) {
                    return; // scale epilogue
                }
                BICORE_CHECK(group.bindings.size() == 6 && writes < 2);
                const auto & args = group.bindings[4];
                const auto & params = group.bindings[5];
                BICORE_CHECK(args.binding == 4 && params.binding == 5 && args.offset == 0 &&
                             args.size == (binned ? 24 : 12));
                BICORE_CHECK(args.buffer->usage == (WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect));
                uint32_t recorded_rows = 0;
                std::memcpy(&recorded_rows, params.buffer->bytes.data() + params.offset + 7 * sizeof(uint32_t),
                            sizeof(recorded_rows));
                BICORE_CHECK(recorded_rows == rows);
                const bool first = writes++ == 0;
                const std::array<uint32_t, 6> grid{first ? 3 * rows : 0, 1, 1, first ? 2 * rows : 0, 1, 1};
                std::memcpy(args.buffer->bytes.data(), grid.data(), args.size);
            };
        }

        const auto prior_waits = waits;
        const uint32_t kernels_per_op = 2 + binned + scaled;
        const uint32_t kernels = 2 * kernels_per_op;
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
        BICORE_CHECK(commands.queue_waits == 0);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(waits == prior_waits + 1 + pipeline_waits && commands.passes == kernels);
        BICORE_CHECK(commands.timestamp_pairs.size() == kernels &&
                     commands.resolved_queries == std::vector<uint32_t>{2 * kernels});
#else
        BICORE_CHECK(waits == prior_waits + pipeline_waits && commands.passes == 1 && commands.executed == 0);
#endif
        drain_queue(gpu.context->global_ctx->queue.Get());
        commands.on_direct_dispatch = {};
        BICORE_CHECK(commands.executed == kernels && commands.dispatches.size() == kernels);

        MainPipelines main_pipelines{};
        WGPUBuffer arguments = nullptr;
        const auto & slots = gpu.context->bind_group_cache.slots;
        BICORE_CHECK(slots.size() == commands.dispatches.size());
        for (size_t op = 0; op < main_pipelines.size(); ++op) {
            const size_t first = kernels_per_op * op;
            const auto & gather = commands.dispatches[first];
            const auto & main = commands.dispatches[first + 1];
            BICORE_CHECK(!gather.arguments && gather.x == 1 && gather.y == 1 && gather.z == 1);
            BICORE_CHECK(bool(main.arguments) == indirect);
            if (indirect) {
                const auto & bindings = slots[first].bindings;
                BICORE_CHECK(main.argument_offset == 0 && bindings[4].buffer.Get() == main.arguments);
                BICORE_CHECK(op == 0 || arguments == main.arguments);
                arguments = main.arguments;
            } else if (expected == Grid::capped) {
                BICORE_CHECK(main.x < full_grid && main.y > 1 && uint64_t(main.x) * main.y >= full_grid);
            } else {
                BICORE_CHECK(main.x == full_grid && main.y == 1 && main.z == 1);
            }
            const auto & bindings = slots[first + 1].bindings;
            BICORE_CHECK(bindings.size() == (split ? 7 : 6));
            if (indirect) {
                BICORE_CHECK(std::none_of(bindings.begin(), bindings.end(),
                                          [&](const auto & binding) { return binding.buffer.Get() == arguments; }));
            }
            if (split) {
                const uint64_t window = allocations.front().size / 2;
                BICORE_CHECK(bindings[0].size == window && bindings[5].size == window &&
                             bindings[0].buffer.Get() == bindings[5].buffer.Get() &&
                             bindings[0].offset + window == bindings[5].offset);
            }
            main_pipelines[op] = main.pipeline;
            if (binned) {
                const auto & sparse = commands.dispatches[first + 2];
                const auto & sparse_slot = slots[first + 2];
                BICORE_CHECK(sparse.arguments == arguments && sparse.argument_offset == 12);
                const bool short_experts = ggml_graph_node(graph, op)->src[0]->ne[2] == 128;
                BICORE_CHECK(slots[first].pipeline.Get()->name ==
                             (short_experts ? "mul_mat_id_gather_iq4_binned_e128" : "mul_mat_id_gather_iq4_binned"));
                std::string sparse_name = short_experts ? "mul_mat_id_iq4_nl_sparse_k1152" : "mul_mat_id_iq4_nl_sparse";
                if (split) {
                    sparse_name += "_split_weights";
                }
                BICORE_CHECK(sparse_slot.pipeline.Get()->name == sparse_name);
                BICORE_CHECK(sparse_slot.bindings.size() == bindings.size());
                for (size_t binding = 0; binding < bindings.size() - 1; ++binding) {
                    const auto & a = bindings[binding];
                    const auto & b = sparse_slot.bindings[binding];
                    BICORE_CHECK(a.buffer.Get() == b.buffer.Get() && a.offset == b.offset && a.size == b.size);
                }
                const auto & a = bindings.back();
                const auto & b = sparse_slot.bindings.back();
                BICORE_CHECK(a.size == b.size && std::memcmp(a.buffer.Get()->bytes.data() + a.offset,
                                                             b.buffer.Get()->bytes.data() + b.offset, a.size) == 0);
                if (short_experts && split) {
                    const auto & shader = sparse_slot.pipeline.Get()->code;
                    BICORE_CHECK(shader.find("@binding(5) var<storage, read_write> src0_high: array<u32>") !=
                                 std::string::npos);
                    BICORE_CHECK(shader.find("@binding(6) var<uniform> params: MulMatIdParams") != std::string::npos);
                    BICORE_CHECK(shader.find("fn indexed_src0_word(index: u32) -> u32") != std::string::npos);
                    BICORE_CHECK(shader.find("indexed_src0_word(start + 4u)") != std::string::npos);
                    uint32_t split_word = 0;
                    BICORE_CHECK(b.size >= 14 * sizeof(uint32_t));
                    std::memcpy(&split_word, b.buffer.Get()->bytes.data() + b.offset + 13 * sizeof(uint32_t),
                                sizeof(split_word));
                    BICORE_CHECK(split_word == bindings.front().size / sizeof(uint32_t));
                }
            }
            if (scaled) {
                BICORE_CHECK(slots[first + 1].pipeline.Get()->name.find("_acc_f32") != std::string::npos);
                const auto & scale = slots[first + 2 + binned];
                BICORE_CHECK(scale.pipeline.Get()->name.starts_with("mul_mat_scale") && scale.bindings.size() == 4);
            }
        }
        const std::vector<std::array<uint32_t, 3>> grids =
            binned     ? std::vector<std::array<uint32_t, 3>>{{3 * row_groups, 1, 1},
                                                              {2 * row_groups, 1, 1},
                                                              {0, 1, 1},
                                                              {0, 1, 1}}
            : indirect ? std::vector<std::array<uint32_t, 3>>{{3 * row_groups, 1, 1}, {0, 1, 1}}
                       : std::vector<std::array<uint32_t, 3>>{};
        BICORE_CHECK(commands.indirect_grids == grids);
        return main_pipelines;
    }
};

static void deliver_scope() {
    BICORE_CHECK(!spontaneous_scopes.empty());
    auto callback = spontaneous_scopes.extract(std::prev(spontaneous_scopes.end()));
    callback.mapped().complete();
}

static std::string check_activation(const Matrix & matrix, std::string_view vendor = {}, uint32_t shared_bytes = 32768,
                                    bool k_vec4 = false, bool stream_columns = false, bool binned = false) {
    Graph fixture(matrix, vendor);
    auto & limits = fixture.gpu.context->global_ctx->capabilities.limits;
    limits.maxComputeWorkgroupStorageSize = shared_bytes;
    const unsigned prior_pushes = pushes;
    limits.maxComputeWorkgroupsPerDimension = fixture.full_grid - 1;
    const auto capped = fixture.run(Grid::capped);
    BICORE_CHECK(pushes == prior_pushes && spontaneous_scopes.empty());
    limits.maxComputeWorkgroupsPerDimension = fixture.full_grid;
    const auto direct = fixture.run(Grid::direct);
    const auto name = fixture.gpu.context->bind_group_cache.slots[1].pipeline.Get()->name;
    BICORE_CHECK((name.find("_k_vec4") != std::string::npos) == k_vec4);
    BICORE_CHECK((name.find("_stream_columns") != std::string::npos) == stream_columns);
    const bool iq2 =
        matrix.type == GGML_TYPE_IQ2_XXS || matrix.type == GGML_TYPE_IQ2_XS || matrix.type == GGML_TYPE_IQ2_S;
    const bool iq3 = matrix.type == GGML_TYPE_IQ3_XXS || matrix.type == GGML_TYPE_IQ3_S;
    const bool iq1 = matrix.type == GGML_TYPE_IQ1_S || matrix.type == GGML_TYPE_IQ1_M;
    const bool row_vectors = k_vec4 && (iq1 || iq2 || (iq3 && (matrix.tokens == 128 || matrix.experts == 512)));
    BICORE_CHECK((name.find("_row_vectors") != std::string::npos) == row_vectors);
    BICORE_CHECK(capped == direct && spontaneous_scopes.size() == 3 && pushes == prior_pushes + 3);
    deliver_scope();
    BICORE_CHECK(fixture.run(Grid::direct) == direct && spontaneous_scopes.size() == 2);
    deliver_scope();
    deliver_scope();
    if (binned) {
        bool created = false;
        const auto pipelines = fixture.gpu.context->shader_lib->get_iq4_binned_pipelines(
            limits.maxComputeWorkgroupSizeX, uint32_t(matrix.experts), uint32_t(matrix.k),
            matrix.split_weights ? 1u : 0u, created);
        BICORE_CHECK(created && pipelines.gather.pipeline && pipelines.sparse.pipeline);
    }
    BICORE_CHECK(fixture.run(binned ? Grid::binned : Grid::indirect) == direct);
    limits.maxComputeWorkgroupsPerDimension = fixture.full_grid - 1;
    BICORE_CHECK(fixture.run(Grid::capped) == direct && pushes == prior_pushes + (binned ? 9 : 3) &&
                 spontaneous_scopes.empty());
    return name;
}

static void check_partial_iq4() {
    Matrix tail = iq4_broadcast;
    tail.tokens = 19;
    tail.max_tiles = 128;
    tail.row_tile = 128;
    check_activation(tail, "apple", 16384, true);
    check_activation(tail, "intel", 20736, true);
    tail.row_tile = 80;
    check_activation(tail, "nvidia", 16384);
    tail.row_tile = 64;
    check_activation(tail, "nvidia", 8192);
    tail.row_tile = 32;
    check_activation(tail, "nvidia", 6144);

    Matrix short_down = iq4_per_slot;
    short_down.tokens = 2;
    short_down.max_tiles = 16;
    short_down.row_tile = 128;
    check_activation(short_down, "nvidia", 16384, true);

    Matrix larger = iq4_per_slot;
    larger.tokens = 129;
    larger.row_tile = 32;
    Graph direct_larger(larger);
    direct_larger.run(Grid::direct);
}

static void check_wider_quantized_prefill() {
    for (const auto type : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                            GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
        const Matrix full{type, 2304, 2304, 128, 8, 1, 128, 156, GGML_PREC_UNDEFINED};
        const bool iq1 = type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M;
        const bool iq3 = type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S;
        check_activation(full, "apple", 10496, true);
        auto tail = full;
        tail.tokens = 19;
        tail.max_tiles = 128;
        check_activation(tail, "nvidia", 16384, iq3 || type == GGML_TYPE_IQ2_S, iq3);
        auto smaller = full;
        smaller.row_tile = 64;
        check_activation(smaller, "apple", 10495);
        if (iq1 || iq3) {
            auto partial = full;
            partial.tokens = 127;
            partial.max_tiles = 155;
            check_activation(partial, "apple", 10496, iq3);
        }
    }
    Matrix short_nv = nvfp4_broadcast;
    short_nv.tokens = 58;
    short_nv.max_tiles = 138;
    short_nv.row_tile = 128;
    check_activation(short_nv, "apple", 16384);
    short_nv.row_tile = 80;
    check_activation(short_nv, "nvidia", 16384);
    short_nv.accumulator = GGML_PREC_F16;
    check_activation(short_nv, "nvidia", 16384);
}

static void check_iq2_row_vectors() {
    const Matrix short_iq2{GGML_TYPE_IQ2_S, 2304, 2304, 128, 8, 1, 128, 112, GGML_PREC_UNDEFINED, 14};
    auto boundary = short_iq2;
    boundary.tokens = 13;
    boundary.max_tiles = 104;
    check_activation(boundary, "apple", 10496);
    check_activation(short_iq2, "apple", 10496, true);
    boundary = short_iq2;
    boundary.tokens = 32;
    boundary.max_tiles = 132;
    check_activation(boundary, "apple", 10496, true);
    boundary.tokens = 33;
    check_activation(boundary, "apple", 10496);
    boundary = short_iq2;
    boundary.row_tile = 64;
    check_activation(boundary, "apple", 10495);
    boundary = short_iq2;
    boundary.type = GGML_TYPE_IQ2_XS;
    check_activation(boundary, "apple", 10496);

    const Matrix before_minimum{GGML_TYPE_IQ2_S, 2304, 2304, 128, 8, 1, 128, 139, GGML_PREC_UNDEFINED, 63};
    check_activation(before_minimum, "nvidia");
    auto at_minimum = before_minimum;
    at_minimum.tokens = 64;
    at_minimum.max_tiles = 140;
    check_activation(at_minimum, "nvidia", 10496, true);
}

static void check_iq3_stream_columns() {
    const Matrix short_xxs{GGML_TYPE_IQ3_XXS, 2304, 2304, 128, 8, 1, 128, 112, GGML_PREC_UNDEFINED, 14};
    check_activation(short_xxs, "apple", 10512, true, true);
    check_activation(short_xxs, "apple", 10511, true);
    auto longer = short_xxs;
    longer.tokens = 33;
    longer.max_tiles = 132;
    check_activation(longer, "apple", 32768, true);

    Graph fixture(short_xxs, "apple");
    auto & global = *fixture.gpu.context->global_ctx;
    global.indexed_live_grid_state.store(webgpu_global_context_struct::indexed_live_grid_phase::rejected);
    auto & shared_bytes = global.capabilities.limits.maxComputeWorkgroupStorageSize;
    shared_bytes = 10512;
    const auto sparse = fixture.run(Grid::direct);
    shared_bytes = 10511;
    const auto staged = fixture.run(Grid::direct);
    BICORE_CHECK(sparse != staged);
    shared_bytes = 10512;
    BICORE_CHECK(fixture.run(Grid::direct) == sparse);
}

static void check_rejection() {
    Graph fixture(paired_q4);
    resources.reject_indirect_buffer = true;
    const auto direct = fixture.run(Grid::direct);
    BICORE_CHECK(!resources.reject_indirect_buffer && commands.buffers_created == 1 && spontaneous_scopes.size() == 3);
    while (!spontaneous_scopes.empty()) {
        deliver_scope();
    }
    const unsigned prior_pushes = pushes;
    BICORE_CHECK(fixture.run(Grid::direct) == direct);
    BICORE_CHECK(pushes == prior_pushes && commands.buffers_created == 0 && spontaneous_scopes.empty());
}

static void check_teardown() {
    std::weak_ptr<webgpu_global_context_struct> device;
    std::array<std::weak_ptr<ggml_webgpu_optional::ScopeData>, 3> scopes;
    {
        Graph fixture(paired_q4);
        device = fixture.gpu.context->global_ctx;
        fixture.run(Grid::direct);
        BICORE_CHECK(spontaneous_scopes.size() == 3);
        const auto & pending = fixture.gpu.context->global_ctx->indexed_live_grid_pending;
        std::copy(pending.scopes.begin(), pending.scopes.end(), scopes.begin());
    }
    // Callback userdata must outlive both the backend and its device.
    BICORE_CHECK(device.expired());
    for (auto scope = scopes.rbegin(); scope != scopes.rend(); ++scope) {
        BICORE_CHECK(!scope->expired());
        deliver_scope();
        BICORE_CHECK(scope->expired());
    }
    BICORE_CHECK(spontaneous_scopes.empty());
}

static void check_wider_expert_gate_projection() {
    const auto run = [](const Matrix & matrix, uint32_t shared_bytes) {
        Graph fixture(matrix);
        fixture.gpu.context->global_ctx->capabilities.limits.maxComputeWorkgroupStorageSize = shared_bytes;
        fixture.run(Grid::direct);
        BICORE_CHECK(spontaneous_scopes.empty());
        return fixture.gpu.context->bind_group_cache.slots[1].pipeline.Get()->name;
    };
    for (const auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS}) {
        for (const auto [tokens, tiles] : {std::pair{5, 50}, std::pair{14, 140}, std::pair{38, 380}, std::pair{39, 390},
                                           std::pair{90, 524}, std::pair{128, 536}}) {
            const Matrix matrix{type, 2560, 640, 512, 10, 1, 128, uint32_t(tiles), GGML_PREC_UNDEFINED, tokens};
            const auto label = tokens >= 39 ? check_activation(matrix, {}, 10512, true, true) : run(matrix, 10512);
            BICORE_CHECK(label.ends_with("_k_vec4_row_vectors_stream_columns_tm16"));
        }
    }
    Matrix tail{GGML_TYPE_IQ3_S, 2560, 640, 512, 10, 1, 32, 50, GGML_PREC_UNDEFINED, 5};
    BICORE_CHECK(run(tail, 10511) == "mul_mat_id_iq3_s_f32");
    tail.tokens = 4;
    tail.max_tiles = 40;
    BICORE_CHECK(run(tail, 10512) == "mul_mat_id_iq3_s_f32");
    const Matrix full{GGML_TYPE_IQ3_XXS, 2560, 640, 512, 10, 1, 64, 536, GGML_PREC_UNDEFINED};
    BICORE_CHECK(run(full, 10511) == "mul_mat_id_iq3_xxs_f32_tm8");

    for (const auto [tokens, tiles] :
         {std::pair{39, 390}, std::pair{90, 524}, std::pair{109, 530}, std::pair{128, 536}}) {
        Matrix matrix{GGML_TYPE_IQ2_S, 2560, 640, 512, 10, 1, 128, uint32_t(tiles), GGML_PREC_UNDEFINED, tokens};
        BICORE_CHECK(check_activation(matrix, {}, 10496, true) == "mul_mat_id_iq2_s_f32_k_vec4_row_vectors_tm16");
        matrix.row_tile = tokens == 128 ? 64 : 32;
        const std::string_view stock = tokens == 128 ? "mul_mat_id_iq2_s_f32_tm8" : "mul_mat_id_iq2_s_f32";
        BICORE_CHECK(run(matrix, 10495) == stock);
    }
    const Matrix short_iq2{GGML_TYPE_IQ2_S, 2560, 640, 512, 10, 1, 32, 380, GGML_PREC_UNDEFINED, 38};
    BICORE_CHECK(run(short_iq2, 10496) == "mul_mat_id_iq2_s_f32");
}

static void check_wider_iq4_down_projection() {
    const auto run = [](const Matrix & matrix, uint32_t shared_bytes, bool unaligned_input = false) {
        Graph fixture(matrix);
        fixture.gpu.context->global_ctx->capabilities.limits.maxComputeWorkgroupStorageSize = shared_bytes;
        if (unaligned_input) {
            auto * input = ggml_graph_node(fixture.graph, 0)->src[1];
            input->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + sizeof(float));
            input->buffer->size += sizeof(float);
            ggml_webgpu_tensor_buf(input).Get()->logical_size = input->buffer->size;
        }
        const auto direct = fixture.run(Grid::direct);
        const auto label = fixture.gpu.context->bind_group_cache.slots[1].pipeline.Get()->name;
        fixture.gpu.context->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension = fixture.full_grid - 1;
        BICORE_CHECK(fixture.run(Grid::capped) == direct && spontaneous_scopes.empty());
        return label;
    };
    for (const auto [tokens, tiles] :
         {std::pair{39, 390}, std::pair{90, 524}, std::pair{91, 524}, std::pair{128, 536}}) {
        Matrix matrix{GGML_TYPE_IQ4_NL, 640, 2560, 512, 10, 10, 128, uint32_t(tiles), GGML_PREC_UNDEFINED, tokens};
        BICORE_CHECK(check_activation(matrix, {}, 10496, true, false, tokens <= 90)
                         .ends_with("_iq4_half_k_vec4_activation_vec4_tm16"));
        if (tokens == 91) {
            continue;
        }
        matrix.row_tile = tokens == 128 ? 64 : 32;
        const std::string stock = tokens == 128 ? "mul_mat_id_iq4_nl_f32_tm8" : "mul_mat_id_iq4_nl_f32";
        BICORE_CHECK(run(matrix, 10495) == stock && run(matrix, 10496, true) == stock);
    }
    const Matrix short_batch{GGML_TYPE_IQ4_NL, 640, 2560, 512, 10, 10, 32, 380, GGML_PREC_UNDEFINED, 38};
    BICORE_CHECK(run(short_batch, 10496) == "mul_mat_id_iq4_nl_f32");
}

static void check_binned_iq4_fallback() {
    constexpr Matrix matrix{GGML_TYPE_IQ4_NL, 640, 2560, 512, 10, 10, 128, 390, GGML_PREC_UNDEFINED, 39};
    for (const bool reject_pipeline : {false, true}) {
        Graph fixture(matrix);
        auto & global = *fixture.gpu.context->global_ctx;
        wgpu::BufferDescriptor desc{};
        desc.size = reject_pipeline ? 24 : 12;
        desc.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect;
        global.indexed_live_grid_args = global.device.CreateBuffer(&desc);
        global.indexed_live_grid_state.store(webgpu_global_context_struct::indexed_live_grid_phase::ready);
        const auto before = pushes;
        if (reject_pipeline) {
            inject = WGPUErrorType_Validation;
            bool created = false;
            const auto pipelines = fixture.gpu.context->shader_lib->get_iq4_binned_pipelines(
                global.capabilities.limits.maxComputeWorkgroupSizeX, uint32_t(matrix.experts), uint32_t(matrix.k), 0u,
                created);
            BICORE_CHECK(created && !pipelines.gather.pipeline && !pipelines.sparse.pipeline);
        }
        const auto fallback = fixture.run(Grid::indirect);
        BICORE_CHECK(inject == WGPUErrorType_NoError && pushes == before + (reject_pipeline ? 3 : 0));
        BICORE_CHECK(fixture.run(Grid::indirect) == fallback && pushes == before + (reject_pipeline ? 3 : 0));
    }
}

static void check_binned_iq4_replan() {
    constexpr Matrix matrix{GGML_TYPE_IQ4_NL, 640, 2560, 512, 10, 10, 128, 390, GGML_PREC_UNDEFINED, 39};
    Graph fixture(matrix);
    auto & global = *fixture.gpu.context->global_ctx;
    wgpu::BufferDescriptor desc{};
    desc.size = 24;
    desc.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect;
    global.indexed_live_grid_args = global.device.CreateBuffer(&desc);
    global.indexed_live_grid_state.store(webgpu_global_context_struct::indexed_live_grid_phase::ready);
    auto * node = ggml_graph_node(fixture.graph, 0);
    auto * prior = node->src[1];
    auto * replacement =
        ggml_new_tensor_3d(fixture.memory.get(), prior->type, prior->ne[0], prior->ne[1], prior->ne[2]);
    replacement->buffer = prior->buffer;
    replacement->data = reinterpret_cast<void *>(uintptr_t(prior->data) + 16);
    replacement->buffer->size += 16;
    ggml_webgpu_tensor_buf(replacement).Get()->logical_size = replacement->buffer->size;
    on_wait_once = [&] {
        node->src[1] = replacement;
        // The previous live-grid snapshot must not determine either binding.
        desc.size = 12;
        global.indexed_live_grid_args = global.device.CreateBuffer(&desc);
    };
    fixture.run(Grid::indirect, 6);
    const auto & uniform = fixture.gpu.context->bind_group_cache.slots[1].bindings.back();
    uint32_t input_offset = 0;
    std::memcpy(&input_offset, uniform.buffer.Get()->bytes.data() + uniform.offset + sizeof(uint32_t),
                sizeof(input_offset));
    BICORE_CHECK(node->src[1] == replacement && input_offset == 4);
}

static void check_short_binned_iq4() {
    for (const auto [tokens, max_tiles] : {std::pair{11, 88}, {12, 96}, {19, 128}, {32, 132}, {33, 132}}) {
        auto matrix = iq4_per_slot;
        matrix.tokens = tokens;
        matrix.max_tiles = max_tiles;
        matrix.row_tile = 128;
        const bool binned = tokens >= 12 && tokens <= 32;
        check_activation(matrix, "apple", 10512, true, false, binned);
        if (tokens == 19) {
            matrix.split_weights = true;
            check_activation(matrix, "apple", 10512, true, false, true);
            BICORE_CHECK(check_activation(matrix, "intel", 20736, true, false, true).find("_tk64") !=
                         std::string::npos);
            matrix.split_weights = false;
            matrix.accumulator = GGML_PREC_F32;
            check_activation(matrix, "apple", 10512, true, false, false);
        }
    }

    Graph fixture(iq4_per_slot, "apple");
    auto & library = *fixture.gpu.context->shader_lib;
    bool created = false;
    const auto first = library.get_iq4_binned_pipelines(256, 512, 640, 0, created);
    BICORE_CHECK(created && first.gather.pipeline && first.sparse.pipeline);
    const auto single = library.get_iq4_binned_pipelines(256, 128, 1152, 0, created);
    BICORE_CHECK(created && single.gather.pipeline && single.sparse.pipeline);
    const auto split = library.get_iq4_binned_pipelines(256, 128, 1152, 1, created);
    BICORE_CHECK(created && split.gather.pipeline && split.sparse.pipeline);
    BICORE_CHECK(single.gather.pipeline.Get() == split.gather.pipeline.Get());
    BICORE_CHECK(first.gather.pipeline.Get() != single.gather.pipeline.Get() &&
                 first.sparse.pipeline.Get() != single.sparse.pipeline.Get() &&
                 single.sparse.pipeline.Get() != split.sparse.pipeline.Get() &&
                 first.sparse.pipeline.Get() != split.sparse.pipeline.Get());
    const auto repeated = library.get_iq4_binned_pipelines(256, 128, 1152, 1, created);
    BICORE_CHECK(!created && repeated.gather.pipeline.Get() == split.gather.pipeline.Get() &&
                 repeated.sparse.pipeline.Get() == split.sparse.pipeline.Get());

    auto tail = iq4_per_slot;
    tail.tokens = 19;
    tail.max_tiles = 128;
    tail.row_tile = 128;
    tail.split_weights = true;
    Graph rejected(tail, "apple");
    auto & global = *rejected.gpu.context->global_ctx;
    wgpu::BufferDescriptor args{};
    args.size = WEBGPU_INDEXED_BINNED_GRID_ARGS_BYTES;
    args.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect;
    global.indexed_live_grid_args = global.device.CreateBuffer(&args);
    global.indexed_live_grid_state.store(webgpu_global_context_struct::indexed_live_grid_phase::ready);
    const auto before = pushes;
    auto prior_hook = std::exchange(resources.before_compute_pipeline_create, [](std::string_view label) {
        if (label == "mul_mat_id_iq4_nl_sparse_k1152_split_weights") {
            inject = WGPUErrorType_Validation;
        }
    });
    const auto ordinary = rejected.run(Grid::indirect, 3);
    resources.before_compute_pipeline_create = std::move(prior_hook);
    BICORE_CHECK(inject == WGPUErrorType_NoError && pushes == before + 3);
    BICORE_CHECK(rejected.run(Grid::indirect) == ordinary && pushes == before + 3);
}

static void check_nvfp4_stream_columns() {
    const auto run = [](const Matrix & matrix, std::string_view vendor, uint32_t memory, bool stream,
                        bool column_vectors = false) {
        Graph fixture(matrix, vendor);
        auto & global = *fixture.gpu.context->global_ctx;
        global.capabilities.limits.maxComputeWorkgroupStorageSize = memory;
        global.indexed_live_grid_state.store(webgpu_global_context_struct::indexed_live_grid_phase::rejected);
        fixture.run(Grid::direct);
        const auto & pipeline = fixture.gpu.context->bind_group_cache.slots[1].pipeline;
        BICORE_CHECK((pipeline.Get()->name.find("_nvfp4_stream4") != std::string::npos) == stream);
        BICORE_CHECK((pipeline.Get()->name.find("_nvfp4_columns4") != std::string::npos) == column_vectors);
        if (column_vectors) {
            BICORE_CHECK((pipeline.Get()->name.find("_tk64") != std::string::npos) == (vendor == "intel"));
        }
        const auto & shader = pipeline.Get()->code;
        BICORE_CHECK((shader.find("var acc: array<vec4<f32>, 16u>;") != std::string::npos) == column_vectors);
    };
    auto down = nvfp4_per_slot;
    down.row_tile = 128;
    for (const auto [vendor, memory] : {std::pair{"apple", 10512u}, std::pair{"nvidia", 20752u}}) {
        run(down, vendor, memory, true);
        run(down, vendor, memory - 1, false);
    }
    down.tokens = 5;
    down.max_tiles = 40;
    run(down, "apple", 10512, true);
    down.tokens = 4;
    down.max_tiles = 32;
    run(down, "apple", 10512, false);
    auto gate = nvfp4_broadcast;
    gate.row_tile = 128;
    run(gate, "apple", 10496, false, true);
    run(gate, "intel", 20736, false, true);
    gate.tokens = 127;
    gate.max_tiles = 155;
    run(gate, "apple", 10496, false);
}

static void check_iq4_stream_row_pairs() {
    for (auto matrix : {iq4_broadcast, iq4_per_slot}) {
        matrix.row_tile = 128;
        for (const auto [vendor, limit] : {std::pair{"apple", 10512u}, std::pair{"intel", 20752u}}) {
            const bool wide_k = limit == 20752;
            Graph fixture(matrix, vendor);
            auto & global = *fixture.gpu.context->global_ctx;
            global.indexed_live_grid_state.store(webgpu_global_context_struct::indexed_live_grid_phase::rejected);
            const auto check_pipeline = [](WGPUComputePipeline pipeline, bool k64, bool streams, bool column_pairs) {
                const auto & name = pipeline->name;
                BICORE_CHECK((name.find("_tk64") != std::string::npos) == k64);
                BICORE_CHECK(name.find("_k_vec4") != std::string::npos);
                BICORE_CHECK((name.find("_iq4_stream_row_pairs") != std::string::npos) == streams);
                BICORE_CHECK((name.find("_live_column_pairs") != std::string::npos) == column_pairs);
            };
            const auto run = [&](uint32_t bytes, bool streams) {
                global.capabilities.limits.maxComputeWorkgroupStorageSize = bytes;
                const auto selected = fixture.run(Grid::direct);
                check_pipeline(fixture.gpu.context->bind_group_cache.slots[1].pipeline.Get(), wide_k, streams,
                               streams && !wide_k);
                return selected;
            };
            const auto fast = run(limit, true);
            const auto base = run(limit - 1, false);
            BICORE_CHECK(fast != base && run(limit, true) == fast && run(limit - 1, false) == base);

            for (const auto [tokens, max_tiles] : {std::pair{11u, 88u}, {12u, 96u}, {48u, 136u},
                                                  {96u, 148u}, {127u, 155u}}) {
                auto partial = matrix;
                partial.tokens = tokens;
                partial.max_tiles = max_tiles;
                Graph tail(partial, vendor);
                auto & tail_global = *tail.gpu.context->global_ctx;
                tail_global.capabilities.limits.maxComputeWorkgroupStorageSize = limit;
                tail_global.indexed_live_grid_state.store(
                    webgpu_global_context_struct::indexed_live_grid_phase::rejected);
                tail.run(Grid::direct);
                check_pipeline(tail.gpu.context->bind_group_cache.slots[1].pipeline.Get(), wide_k && tokens >= 12,
                               !wide_k && tokens >= 12, false);
            }

            global.capabilities.limits.maxComputeWorkgroupStorageSize = limit;
            global.capabilities.limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
            commands = {};
            BICORE_CHECK(ggml_backend_graph_compute_async(&fixture.gpu.backend, fixture.graph) ==
                         GGML_STATUS_SUCCESS);
            drain_queue(global.queue.Get());
            const auto & main = fixture.gpu.context->bind_group_cache.slots[1];
            const bool three_windows = matrix.input_rows == 1;
            BICORE_CHECK(main.bindings.size() == (three_windows ? 8 : 7));
            BICORE_CHECK(main.pipeline.Get()->name.ends_with(three_windows ? "_split_weights3" : "_split_weights"));
            BICORE_CHECK(main.pipeline.Get()->name.find("_live_column_pairs") == std::string::npos);
            if (wide_k) {
                check_pipeline(main.pipeline.Get(), true, true, false);
            } else {
                auto smaller = matrix;
                smaller.experts = 64;
                smaller.max_tiles = 94;
                smaller.row_tile = 32;
                Graph smaller_fixture(smaller, vendor);
                auto & smaller_global = *smaller_fixture.gpu.context->global_ctx;
                smaller_global.capabilities.limits.maxComputeWorkgroupStorageSize = limit;
                smaller_global.indexed_live_grid_state.store(
                    webgpu_global_context_struct::indexed_live_grid_phase::rejected);
                smaller_fixture.run(Grid::direct);
                BICORE_CHECK(smaller_fixture.gpu.context->bind_group_cache.slots[1].pipeline.Get()->name.find(
                                 "_live_column_pairs") == std::string::npos);
            }
        }
    }
}

static void all() {
    check_activation(split_q2);
    check_activation(single_q2, "apple", 10496);
    auto limited_q2 = single_q2;
    limited_q2.row_tile = 64;
    check_activation(limited_q2, "nvidia", 10495);
    limited_q2.row_tile = 32;
    limited_q2.split_weights = true;
    Graph split_down(limited_q2);
    split_down.run(Grid::direct);
    BICORE_CHECK(spontaneous_scopes.empty());
    limited_q2.split_weights = false;
    limited_q2.tokens = 127;
    limited_q2.max_tiles = 155;
    Graph partial_q2(limited_q2);
    partial_q2.run(Grid::direct);
    BICORE_CHECK(spontaneous_scopes.empty());
    check_activation(paired_q4);
    for (const auto & matrix : {iq4_broadcast, iq4_per_slot, nvfp4_broadcast, nvfp4_per_slot}) {
        auto double_rows = matrix;
        double_rows.row_tile = 128;
        check_activation(double_rows, "apple", 32768, matrix.type == GGML_TYPE_IQ4_NL);
        check_activation(double_rows, "nvidia", 20736, matrix.type == GGML_TYPE_IQ4_NL);
        auto limited_rows = matrix;
        limited_rows.row_tile = 96;
        check_activation(limited_rows, "nvidia", 16640);
        limited_rows.row_tile = 80;
        check_activation(limited_rows, "nvidia", 16384);
        check_activation(matrix, "nvidia", 12544);
    }
    Matrix f32 = nvfp4_per_slot;
    f32.row_tile = 128;
    f32.accumulator = GGML_PREC_F32;
    check_activation(f32, "nvidia");
    f32.accumulator = GGML_PREC_UNDEFINED;
    check_activation(f32, "nvidia");
    check_partial_iq4();
    check_wider_quantized_prefill();
    check_iq2_row_vectors();
    check_iq3_stream_columns();
    check_wider_expert_gate_projection();
    check_wider_iq4_down_projection();
    check_binned_iq4_fallback();
    check_binned_iq4_replan();
    check_short_binned_iq4();
    check_nvfp4_stream_columns();
    check_iq4_stream_row_pairs();
    check_rejection();
    check_teardown();
}

} // namespace indexed_live_grid_cases
