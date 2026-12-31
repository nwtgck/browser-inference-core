#pragma once

namespace qsa_ranked_cases {

static void admission() {
    auto ctx = recording_context();
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 20 * 1024 * 1024;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 128;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxStorageBuffersPerShaderStage = 6;
    limits.maxUniformBuffersPerShaderStage = 1;
    limits.maxUniformBufferBindingSize = WEBGPU_PARAMS_BUF_SIZE_BYTES;
    limits.maxBindingsPerBindGroup = 7;
    limits.maxComputeWorkgroupStorageSize = 8192;

    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({16 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * graph = memory.get();
    ggml_backend_webgpu_device_context dev_ctx{ctx->global_ctx, "QSA", "ranked mask admission"};
    ggml_backend_device device{};
    device.context = &dev_ctx;
    const int64_t pools = 32768;
    const int64_t kv = 131072;
    for (int64_t tokens : {1, 128}) {
        auto * query = ggml_new_tensor_3d(graph, GGML_TYPE_F32, 128, 4, tokens);
        auto * keys = ggml_new_tensor_3d(graph, GGML_TYPE_F32, 128, 1, pools);
        auto * weights = ggml_new_tensor_2d(graph, GGML_TYPE_F32, 4, tokens);
        auto * visibility = ggml_new_tensor_2d(graph, GGML_TYPE_F16, pools, tokens);
        auto * score = ggml_lightning_indexer(graph, query, keys, weights, visibility);
        auto * top = ggml_top_k(graph, score, 512);
        auto * blocks = ggml_new_tensor_2d(graph, GGML_TYPE_I32, 4, pools);
        auto * tail = ggml_new_tensor_2d(graph, GGML_TYPE_I32, 3, tokens);
        auto * keep = ggml_new_tensor_1d(graph, GGML_TYPE_F16, kv);
        auto * mask = ggml_top_k_mask(graph, keep, top, score, blocks, tail);
        BICORE_CHECK(!webgpu_qsa_ranked::supports(ctx->global_ctx, score));
        BICORE_CHECK(!webgpu_qsa_ranked::supports(ctx->global_ctx, mask));
        BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, mask));
        score->op_params[0] = mask->op_params[0] = 1;
        BICORE_CHECK(webgpu_qsa_ranked::supports(ctx->global_ctx, score));
        BICORE_CHECK(webgpu_qsa_ranked::supports(ctx->global_ctx, mask) == (tokens == 1));
        BICORE_CHECK(ggml_backend_webgpu_device_supports_op(&device, mask) == (tokens == 1));

        const auto saved_stride = query->nb[2];
        query->nb[2] += sizeof(float);
        BICORE_CHECK(!webgpu_qsa_ranked::supports(ctx->global_ctx, score));
        query->nb[2] = saved_stride;

        const auto saved_limit = limits.maxComputeWorkgroupStorageSize;
        limits.maxComputeWorkgroupStorageSize = saved_limit - 1;
        BICORE_CHECK(webgpu_qsa_ranked::supports(ctx->global_ctx, score));
        BICORE_CHECK(webgpu_qsa_ranked::tokens_per_group(tokens, limits) == 1);
        limits.maxComputeWorkgroupStorageSize = saved_limit;
        BICORE_CHECK(webgpu_qsa_ranked::tokens_per_group(tokens, limits) == (tokens == 128 ? 4 : 1));
    }
}

static void ordinary_mask(const std::filesystem::path & output, ggml_type type) {
    auto ctx = recording_context();
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 1024 * 1024;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    ggml_backend_webgpu_device_context dev_ctx{ctx->global_ctx, "TOP_K_MASK", "two-input mask"};
    ggml_backend_device device{};
    device.context = &dev_ctx;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({16384, nullptr, true}), ggml_free);
    auto * keep = ggml_new_tensor_1d(memory.get(), type, 4098);
    auto * top = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, 32, 3);
    auto * mask = ggml_top_k_mask(memory.get(), keep, top, nullptr, nullptr, nullptr);
    BICORE_CHECK(ggml_backend_webgpu_device_supports_op(&device, mask));
    BICORE_CHECK(!webgpu_qsa_ranked::supports(ctx->global_ctx, mask));
    auto * extra = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, 1, 3);
    auto * unsupported = ggml_top_k_mask(memory.get(), keep, top, nullptr, nullptr, extra);
    BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, unsupported));

    ggml_backend_webgpu_buffer_context storage{wgpu::Buffer::Acquire(new WGPUBufferImpl), "mask", ctx->global_ctx};
    storage.buffer.Get()->logical_size = limits.maxBufferSize;
    storage.buffer.Get()->usage = WGPUBufferUsage_Storage;
    ggml_backend_buffer allocation{};
    allocation.context = &storage;
    allocation.size = limits.maxBufferSize;
    size_t offset = 0;
    for (auto * t : {keep, top, mask}) {
        t->buffer = &allocation;
        t->data = static_cast<uint8_t *>(webgpu_ptr_base) + offset;
        offset += GGML_PAD(ggml_nbytes(t), 256);
    }
    auto * graph = ggml_new_graph_custom(memory.get(), 8, false);
    ggml_build_forward_expand(graph, mask);
    webgpu_fusion_view_sources views(*graph);
    int used = 1;
    commands = {};
    ctx->batch_compute_passes = false;
    ctx->bind_group_cache.begin_graph(0);
    const auto encoded = ggml_webgpu_encode(ctx, graph, 0, views, used);
    ctx->bind_group_cache.end_graph();
    BICORE_CHECK(encoded && encoded->num_kernels == 1 && commands.dispatches.size() == 1);
    BICORE_CHECK(commands.dispatches[0].x == 6 && commands.dispatches[0].y == 1);
    const auto & slot = ctx->bind_group_cache.slots.front();
    BICORE_CHECK(slot.bindings.size() == 4);
    BICORE_CHECK(slot.pipeline.Get() == ctx->shader_lib->get_top_k_mask_pipeline(type).pipeline.Get());
    std::ofstream shader(output / (slot.pipeline.Get()->name + ".wgsl"));
    BICORE_CHECK(bool(shader << slot.pipeline.Get()->code));
}

static void export_shaders(const std::filesystem::path & output) {
    for (const auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        ordinary_mask(output, type);
    }
    auto ctx = recording_context();
    using Indexer = webgpu_qsa_subgroup_indexer;
    for (const auto variant : {Indexer::gathered, Indexer::direct, Indexer::direct_short_batch,
                               Indexer::direct_wide_batch, Indexer::direct_shared_queries}) {
        bool created = false;
        const auto pipeline = ctx->shader_lib->get_qsa_ranked_subgroup_indexer_pipeline(variant, created);
        BICORE_CHECK(created && pipeline.pipeline);
        std::ofstream shader(output / (pipeline.name + ".wgsl"));
        BICORE_CHECK(bool(shader << pipeline.pipeline.Get()->code));
    }
    using Kind = ggml_webgpu_qsa_radix_stage;
    for (const auto stage : {Kind::histogram, Kind::cutoff, Kind::scatter, Kind::scatter_stock_ties, Kind::classify}) {
        bool created = false;
        const auto pipeline = ctx->shader_lib->get_qsa_radix_topk_pipeline(stage, created);
        BICORE_CHECK(created && pipeline.pipeline);
        std::ofstream shader(output / (pipeline.name + ".wgsl"));
        BICORE_CHECK(bool(shader << pipeline.pipeline.Get()->code));
    }
}

enum class StockTies {
    eligible,
    special_scores,
    max_dispatches,
    max_dispatches_no_room,
    missing_mask,
    output,
    callback_slice,
    other_reader,
    raw_view,
    arena,
    profile_budget,
    reject_args,
    refresh,
    cold_reader,
    long_decode,
    below_short_context,
};

static void stock_ties(StockTies test, uint32_t short_context_width = 0) {
    const bool max_dispatches = test == StockTies::max_dispatches || test == StockTies::max_dispatches_no_room;
    const bool routed =
        test == StockTies::eligible || test == StockTies::special_scores || test == StockTies::max_dispatches;
    const bool legacy_radix = test == StockTies::long_decode;
    const bool short_context = short_context_width != 0;
    const bool below = test == StockTies::below_short_context;
    const uint32_t short_slots = short_context_width == 1024 ? 13 : 15;
    auto ctx = recording_context();
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 20 * 1024 * 1024;
    limits.minStorageBufferOffsetAlignment = limits.minUniformBufferOffsetAlignment = 256;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX =
        short_context ? short_context_width : (max_dispatches ? 128 : 256);
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxStorageBuffersPerShaderStage = 6;
    limits.maxUniformBuffersPerShaderStage = 1;
    limits.maxUniformBufferBindingSize = WEBGPU_PARAMS_BUF_SIZE_BYTES;
    limits.maxBindingsPerBindGroup = 7;
    limits.maxComputeWorkgroupStorageSize = 8192;
    const auto batch = WEBGPU_DEFAULT_COMMAND_SUBMIT_BATCH_SIZE;
    const auto reserved = batch + ggml_webgpu_param_slot_safety_margin(limits);
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, reserved, 256);
    if (test == StockTies::arena) {
        ctx->param_arena.next_slot = ctx->param_arena.slot_count - (short_context ? short_slots - 1 : 10);
    } else if (test == StockTies::max_dispatches) {
        ctx->param_arena.next_slot = batch - 1;
    } else if (test == StockTies::max_dispatches_no_room) {
        ctx->param_arena.next_slot = ctx->param_arena.slot_count - 16;
    } else if (short_context && routed) {
        ctx->param_arena.next_slot = ctx->param_arena.slot_count - short_slots;
    }
#ifdef GGML_WEBGPU_GPU_PROFILE
    if (test == StockTies::profile_budget) {
        ctx->profile_timestamp_query_count =
            WEBGPU_MAX_PROFILE_QUERY_COUNT - (short_context ? 2 * short_slots - 1 : 24);
    } else if (short_context && routed) {
        ctx->profile_timestamp_query_count = WEBGPU_MAX_PROFILE_QUERY_COUNT - 2 * short_slots;
    }
#endif

    ggml_backend_webgpu_device_context dev_ctx{ctx->global_ctx, "QSA", "ranked stock tie test"};
    ggml_backend_device device{};
    device.context = &dev_ctx;
    ggml_backend_buffer_type type{};
    type.device = &device;
    type.iface.get_alloc_size = ggml_backend_webgpu_buffer_type_get_alloc_size;
    ggml_backend_webgpu_buffer_context storage{wgpu::Buffer::Acquire(new WGPUBufferImpl), "QSA", ctx->global_ctx};
    ggml_backend_buffer allocation{};
    allocation.context = &storage;
    allocation.buft = &type;
    allocation.iface.get_base = ggml_backend_webgpu_buffer_get_base;

    uint32_t pools = legacy_radix ? 8256 : max_dispatches ? 8128 : 4160;
    if (short_context) {
        pools = below ? 2048 : 2112;
    }
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({32 * 1024, nullptr, true}), ggml_free);
    auto * scores = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, pools, 1);
    auto * rank = ggml_top_k(memory.get(), scores, 512);
    rank->flags |= GGML_TENSOR_FLAG_COMPUTE;
    rank->op_params[1] = webgpu_qsa_radix_topk::marker;
    rank->op_params[2] = test == StockTies::missing_mask ? 0 : 1;
    if (test == StockTies::output) {
        ggml_set_output(rank);
    }
    auto * keep = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F16, 4 * pools);
    auto * blocks = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, 4, pools);
    auto * tail = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, 3, 1);
    auto * mask = ggml_top_k_mask(memory.get(), keep, rank, scores, blocks, tail);
    mask->op_params[0] = 1;
    auto * full = ggml_new_graph_custom(memory.get(), 64, false);
    ggml_build_forward_expand(full, mask);
    BICORE_CHECK(full->n_nodes == 2 && full->nodes[0] == rank && full->nodes[1] == mask);
    if (test == StockTies::other_reader) {
        ggml_build_forward_expand(full, ggml_dup(memory.get(), rank));
    }
    if (test == StockTies::raw_view) {
        auto * view = ggml_view_tensor(memory.get(), rank);
        view->op = GGML_OP_NONE;
        view->src[0] = nullptr;
        ggml_build_forward_expand(full, ggml_dup(memory.get(), view));
    }
    ggml_tensor * late_reader = nullptr;
    if (test == StockTies::cold_reader) {
        late_reader = ggml_dup(memory.get(), ggml_new_tensor_1d(memory.get(), GGML_TYPE_I32, 512));
        ggml_build_forward_expand(full, late_reader);
    }
    const auto base = reinterpret_cast<uintptr_t>(webgpu_ptr_base);
    const uint64_t score_offset = 68;
    const auto rank_offset = GGML_PAD(score_offset + ggml_nbytes(scores), 256) + 52;
    allocation.size = rank_offset + ggml_backend_buffer_get_alloc_size(&allocation, rank);
    storage.buffer.Get()->logical_size = allocation.size;
    storage.buffer.Get()->usage = WGPUBufferUsage_Storage;
    scores->data = reinterpret_cast<void *>(base + score_offset);
    rank->data = reinterpret_cast<void *>(base + rank_offset);
    scores->buffer = rank->buffer = &allocation;
    auto graph = ggml_graph_view(full, 0, test == StockTies::callback_slice ? 1 : 2);
    webgpu_fusion_view_sources views(graph);

    if (test == StockTies::reject_args) {
        resources.buffer_error = [](uint64_t size) {
            return size == ggml_webgpu_qsa_ranked_args_bytes ? WGPUErrorType_Validation : WGPUErrorType_NoError;
        };
    }
    if (test == StockTies::refresh) {
        on_wait_once = [&] { rank->op_params[2] = 0; };
    } else if (late_reader) {
        on_wait_once = [&] { late_reader->src[0] = rank; };
    }
    commands = {};
    ctx->bind_group_cache.begin_graph(0);
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    const bool verify_replay = test == StockTies::eligible && !short_context;
    const auto & arena = ctx->param_arena;
    const webgpu_qwen4_t1::epoch replay_epoch{
        1, 1, 1, 1, arena.buffer.Get(), nullptr, arena.slot_stride, arena.slot_size, batch, 0, 0, false,
    };
    if (verify_replay) {
        select_t1_recording(*ctx, &ctx->qwen4_t1.emplace(replay_epoch));
    }
#endif
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
    int used = 1;
    auto result = ggml_webgpu_encode(ctx, &graph, 0, views, used);
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass.End();
    ctx->active_compute_pass = nullptr;
#endif
    resources.buffer_error = {};
    BICORE_CHECK(result && used == 1 && !on_wait_once);
    ctx->bind_group_cache.end_graph();
    const auto & slots = ctx->bind_group_cache.slots;
    const auto & first = slots.front();
    const auto label = first.pipeline.Get()->name;
    if (routed) {
        BICORE_CHECK(label == "qsa_radix_topk_classify");
        const uint32_t total = short_context ? short_slots - 1 : (max_dispatches ? 16 : 15);
        BICORE_CHECK(result->num_kernels == 1 + total && ctx->param_arena.next_slot <= ctx->param_arena.slot_count);
        BICORE_CHECK(slots[9].pipeline.Get()->name == "qsa_radix_topk_scatter_stock_ties");
        BICORE_CHECK(slots[10].pipeline.Get()->name == "argsort_order1");
        auto params = max_dispatches
                          ? std::array<uint32_t, 20>{8128, 17, 9, 16, 8, 1, 8, 1, 8, 1, 8, 1, 8, 64, 32, 16, 8, 4, 2, 1}
                          : std::array<uint32_t, 20>{4160, 17, 9, 15, 5, 1, 5, 1, 5, 1, 5, 1, 5, 17, 9, 5, 3, 2, 1, 0};
        if (short_context) {
            params = short_context_width == 1024
                         ? std::array<uint32_t, 20>{2112, 17, 9, 12, 3, 1, 3, 1, 3, 1, 3, 1, 3, 3, 2, 1, 0, 0, 0, 0}
                         : std::array<uint32_t, 20>{2112, 17, 9, 14, 3, 1, 3, 1, 3, 1, 3, 1, 3, 9, 5, 3, 2, 1, 0, 0};
        }
        const auto & args = first.bindings[1];
        BICORE_CHECK(args.size == ggml_webgpu_qsa_ranked_args_bytes);
        const auto args_buffer = args.buffer.Get();
        bool stock = test == StockTies::special_scores;
        const auto classify = [&, args_buffer](const WGPUBindGroupImpl & group) {
            BICORE_CHECK(group.bindings[1].buffer == args_buffer);
            const auto & uniform = group.bindings.back();
            BICORE_CHECK(std::memcmp(uniform.buffer->bytes.data() + uniform.offset, params.data(), sizeof(params)) ==
                         0);
            // Emulate the classifier in the recorder. Suppressing a dispatch keeps
            // the same argument offsets, including the inactive stock stages.
            std::array<uint32_t, 48> dispatched{};
            for (size_t i = 0; i < total; ++i) {
                dispatched[3 * i] = (i >= 9) == stock ? params[4 + i] : 0;
                dispatched[3 * i + 1] = dispatched[3 * i + 2] = 1;
            }
            std::memcpy(args_buffer->bytes.data(), dispatched.data(), sizeof(dispatched));
        };
        commands.on_direct_dispatch = classify;
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
        if (verify_replay) {
            ctx->qwen4_t1->close_batch(arena.upload_data.data(), arena.slot_stride * arena.next_slot, arena.next_slot);
            ctx->qwen4_t1->finish(replay_epoch, false);
            select_t1_recording(*ctx, nullptr);
            BICORE_CHECK(ctx->qwen4_t1->is_ready());
        }
#endif
        ctx->param_arena.flush(ctx->global_ctx->queue);
        const auto finished = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &finished);
        drain_queue(ctx->global_ctx->queue.Get());
        commands.on_direct_dispatch = {};
        BICORE_CHECK(commands.indirect_grids.size() == total);
        for (size_t i = 0; i < commands.indirect_grids.size(); ++i) {
            BICORE_CHECK(commands.indirect_grids[i][0] == ((i >= 9) == stock ? params[4 + i] : 0));
        }
#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
        if (verify_replay) {
            const auto recorded = commands.dispatches;
            commands = {};
            stock = !stock;
            commands.on_direct_dispatch = classify;
            const auto submit = [&](const wgpu::CommandBuffer & buffer) { ctx->global_ctx->queue.Submit(1, &buffer); };
            BICORE_CHECK(ctx->qwen4_t1->execute(
                ctx.get(), ctx->global_ctx->device, ctx->global_ctx->queue, arena.buffer, [] {}, submit));
            drain_queue(ctx->global_ctx->queue.Get());
            commands.on_direct_dispatch = {};
            BICORE_CHECK(commands.dispatches.size() == recorded.size() && commands.indirect_grids.size() == total);
            BICORE_CHECK(commands.dispatches.front().pipeline == recorded.front().pipeline &&
                         commands.dispatches.front().group == recorded.front().group);
            for (size_t i = 0; i < total; ++i) {
                const auto & replayed = commands.dispatches[i + 1];
                BICORE_CHECK(replayed.pipeline == recorded[i + 1].pipeline && replayed.group == recorded[i + 1].group);
                BICORE_CHECK(replayed.arguments == args_buffer && replayed.argument_offset == 12 * i);
                BICORE_CHECK(commands.indirect_grids[i][0] == ((i >= 9) == stock ? params[4 + i] : 0));
            }
        }
#endif
    } else {
        BICORE_CHECK(label == (legacy_radix ? "qsa_radix_topk_histogram" : "argsort_order1"));
        const auto kernels = short_context ? (short_context_width == 1024 ? 3u : 5u) - uint32_t(below)
                                           : (legacy_radix     ? 9u
                                              : max_dispatches ? 7u
                                                               : 6u);
        BICORE_CHECK(result->num_kernels == kernels);
        ctx->param_arena.flush(ctx->global_ctx->queue);
        const auto finished = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &finished);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(commands.indirect_grids.empty());
    }
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.timestamp_pairs.size() == result->num_kernels);
#endif
}

static void stock_ties_all() {
    for (const auto test :
         {StockTies::eligible, StockTies::special_scores, StockTies::max_dispatches, StockTies::max_dispatches_no_room,
          StockTies::missing_mask, StockTies::output, StockTies::callback_slice, StockTies::other_reader,
          StockTies::raw_view, StockTies::arena, StockTies::reject_args, StockTies::refresh, StockTies::cold_reader,
          StockTies::long_decode}) {
        stock_ties(test);
    }
    for (const uint32_t width : {256u, 1024u}) {
        for (const auto test :
             {StockTies::eligible, StockTies::special_scores, StockTies::arena, StockTies::below_short_context}) {
            stock_ties(test, width);
        }
    }
#ifdef GGML_WEBGPU_GPU_PROFILE
    stock_ties(StockTies::profile_budget);
    stock_ties(StockTies::profile_budget, 1024);
#endif
}

} // namespace qsa_ranked_cases
