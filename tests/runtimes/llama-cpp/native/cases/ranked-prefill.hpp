#pragma once

enum class ranked_prefill_setup { ready, device_oom, host_exception, invalid_future, device_lost };

struct ranked_prefill_graph {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory{ggml_init({32768, nullptr, true}), ggml_free};
    ggml_backend_webgpu_buffer_context backing;
    ggml_backend_buffer buffer{};
    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_tensor * mask;
    ggml_tensor * dst;
    ggml_cgraph * graph;

    ranked_prefill_graph(const webgpu_context & ctx, int64_t queries, int64_t keys)
        : backing(wgpu::Buffer::Acquire(new WGPUBufferImpl), "shared ranked prefill tensor", ctx->global_ctx),
          q(ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, 256, queries, 16)),
          k(ggml_new_tensor_3d(memory.get(), GGML_TYPE_F16, 256, keys, 2)),
          v(ggml_new_tensor_3d(memory.get(), GGML_TYPE_F16, 256, keys, 2)),
          mask(ggml_new_tensor_2d(memory.get(), GGML_TYPE_F16, keys, queries)),
          dst(ggml_flash_attn_ext(memory.get(), q, k, v, mask, 1.0f / 16.0f, 0.0f, 0.0f)),
          graph(ggml_new_graph_custom(memory.get(), 16, false)) {
        const auto physical = backing.buffer.Get();
        physical->logical_size = ctx->global_ctx->capabilities.limits.maxBufferSize;
        physical->usage = WGPUBufferUsage_Storage;
        buffer.context = &backing;
        buffer.size = physical->logical_size;
        buffer.iface.get_base = ggml_backend_webgpu_buffer_get_base;
        size_t offset = 0;
        for (auto * tensor : {q, k, v, mask, dst}) {
            tensor->buffer = &buffer;
            tensor->data = static_cast<uint8_t *>(webgpu_ptr_base) + offset + 16;
            offset = (offset + 16 + ggml_nbytes(tensor) + 255) & ~size_t(255);
        }
        BICORE_CHECK(offset <= buffer.size);
        ggml_build_forward_expand(graph, dst);
    }
};

struct ranked_prefill_recorder {
    webgpu_context ctx = recording_context();
    ggml_backend_webgpu_context bridge;
    ggml_backend backend{};
#ifdef GGML_WEBGPU_GPU_PROFILE
    wgpu::Buffer profile_device, profile_host;
#endif

    explicit ranked_prefill_recorder(uint32_t subgroup) {
        auto & global = *ctx->global_ctx;
        auto & caps = global.capabilities;
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.max_subgroup_size = subgroup;
        auto & limits = caps.limits;
        limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 128;
        limits.maxComputeWorkgroupStorageSize = 32768;
        limits.maxComputeWorkgroupsPerDimension = 65535;
        limits.minStorageBufferOffsetAlignment = 256;
        limits.maxBufferSize = limits.maxStorageBufferBindingSize = 64 * 1024 * 1024;
        limits.maxBindGroups = limits.maxUniformBuffersPerShaderStage = 1;
        limits.maxStorageBuffersPerShaderStage = 6;
        limits.maxBindingsPerBindGroup = 7;
        limits.maxUniformBufferBindingSize = 256;
        ctx->param_arena.cleanup();
        ctx->param_arena.init(global.device, 256, 16, 256);
        bridge.webgpu_ctx = ctx;
        backend.context = &bridge;
#ifdef GGML_WEBGPU_GPU_PROFILE
        ctx->batch_compute_passes = false;
        ggml_webgpu_create_buffer(global.device, profile_device, WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES,
                                  wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc,
                                  "profile timestamps fixture");
        ggml_webgpu_create_buffer(global.device, profile_host, webgpu_profile_distributions::host_bytes,
                                  wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "profile route fixture");
#endif
    }

    void warm_sparse(uint32_t subgroup) {
        // At this length the stock sparse pipeline has its own checked
        // creation. Warm it so the recorder can attribute waits to this route.
        bool created = false;
        BICORE_CHECK(ctx->shader_lib->get_flash_attn_sparse_pipeline(subgroup, created).pipeline);
    }

    void record(ggml_cgraph * graph, size_t count) {
        commands = {};
        commands.validate_storage_usage = true;
#ifdef GGML_WEBGPU_GPU_PROFILE
        ctx->profile_timestamp_dev_buf = profile_device;
        ctx->profile_timestamp_host_buf = profile_host;
#endif
        const auto previous_waits = waits;
        BICORE_CHECK(ggml_backend_webgpu_graph_compute(&backend, graph) == GGML_STATUS_SUCCESS);
        BICORE_CHECK(commands.dispatches.size() == count && commands.queue_waits == 0 &&
                     !ctx->ranked_prefill_requested && !ctx->ranked_prefill_wide_scratch_requested);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.maps == 1 && commands.submissions == 2);
#else
        BICORE_CHECK(commands.maps == 0 && commands.submissions == 1 && commands.executed == 0);
#endif
        BICORE_CHECK(waits - previous_waits == commands.maps);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(commands.executed == count);
#ifdef GGML_WEBGPU_GPU_PROFILE
        ctx->profile_timestamp_dev_buf = nullptr;
        ctx->profile_timestamp_host_buf = nullptr;
#endif
    }
};

static void ranked_prefill_scratch_growth(bool reject_growth) {
    using namespace webgpu_qsa_prefill;
    static_assert(plan(128, 32768)->bytes == 702464);
    static_assert(plan(256, 32768)->bytes == 1402112);
    static_assert(plan(255, 32768)->query_groups == 64);
    static_assert(!plan(257, 32768) && !plan(256, 32769));

    // WG128 with SG32 still exercises ranked attention without the independent pair compile.
    ranked_prefill_recorder recorder(32);
    auto & ctx = recorder.ctx;
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
    recorder.warm_sparse(32);
    ranked_prefill_graph baseline(ctx, 128, 32768);
    ranked_prefill_graph within_initial(ctx, 256, 8192);
    ranked_prefill_graph wide(ctx, 256, 32768);
    ranked_prefill_graph tail(ctx, 255, 32768);
    ranked_prefill_graph intermediate(ctx, 168, 32768);
    ranked_prefill_graph beyond(ctx, 256, 32832);

    auto record = [&](ranked_prefill_graph & input, size_t count) {
        ggml_flash_attn_ext_set_n_kv_max(input.dst, 2051);
        recorder.record(input.graph, count);
        if (count == 5) {
            const auto geometry = *plan(input.q->ne[1], input.k->ne[1]);
            const auto & scratch = ctx->bind_group_cache.slots[4].bindings[5];
            BICORE_CHECK(commands.dispatches.front().x == geometry.query_groups &&
                         commands.dispatches.back().argument_offset == 24);
            BICORE_CHECK(scratch.buffer.Get() == ctx->ranked_prefill->pipeline.scratch.Get() && scratch.offset == 0 &&
                         scratch.size == geometry.bytes);
        }
    };
    auto complete_scopes = [] {
        while (!spontaneous_scopes.empty()) {
            auto entry = spontaneous_scopes.extract(spontaneous_scopes.begin());
            entry.mapped().complete();
        }
    };

    record(baseline, 1);
    BICORE_CHECK(ctx->ranked_prefill && spontaneous_scopes.size() == 3);
    complete_scopes();
    record(baseline, 5);
    const auto original = ctx->ranked_prefill->pipeline.scratch;
    BICORE_CHECK(original.GetSize() == scratch_bytes && !ctx->ranked_prefill_wide_scratch);

    ctx->ranked_prefill_wide_scratch_requested = true; // An earlier encoder abandoned its batch.
    record(within_initial, 5);
    record(beyond, 1);
    BICORE_CHECK(!ctx->ranked_prefill_wide_scratch && spontaneous_scopes.empty());

    size_t attempts = 0;
    resources.buffer_error = [&](uint64_t bytes) {
        if (bytes != wide_scratch_bytes) {
            return WGPUErrorType_NoError;
        }
        ++attempts;
        BICORE_CHECK(commands.submissions == 1 && commands.maps == 0 && commands.executed == 0);
        return reject_growth ? WGPUErrorType_OutOfMemory : WGPUErrorType_NoError;
    };
    record(wide, 1);
    BICORE_CHECK(ctx->ranked_prefill_wide_scratch && spontaneous_scopes.size() == 3);
    record(intermediate, 1);
    record(baseline, 5);
    BICORE_CHECK(attempts == 1 && ctx->ranked_prefill->pipeline.scratch.Get() == original.Get());
    complete_scopes();

    const size_t expected = reject_growth ? 1 : 5;
    record(intermediate, expected);
    record(wide, expected);
    record(tail, expected);
    record(baseline, 5);
    BICORE_CHECK(attempts == 1 && !original.Get()->destroyed);
    BICORE_CHECK(ctx->ranked_prefill->pipeline.scratch.GetSize() ==
                 (reject_growth ? scratch_bytes : wide_scratch_bytes));
    if (reject_growth) {
        BICORE_CHECK(ctx->ranked_prefill_wide_scratch->outcome == ggml_webgpu_optional::Outcome::rejected);
        BICORE_CHECK(!ctx->ranked_prefill_wide_scratch->pipeline.scratch);
    } else {
        BICORE_CHECK(!ctx->ranked_prefill_wide_scratch);
    }
    resources.buffer_error = {};
}

static void ranked_prefill_midcontext(const std::filesystem::path & output, bool reject_pair) {
    using namespace webgpu_qsa_prefill;
    static_assert(plan(128, 4608)->bytes == 100096);
    static_assert(plan(128, 6144)->bytes == 132352);
    static_assert(plan(128, 7424)->bytes == 160256);
    static_assert(!plan(127, 6144) && !plan(129, 6144) && !plan(256, 6144));
    static_assert(!plan(128, 4352) && !plan(128, 4864) && !plan(128, 7680));

    ranked_prefill_recorder recorder(32);
    auto & ctx = recorder.ctx;
    auto & global = *ctx->global_ctx;
    auto & caps = global.capabilities;
    auto & limits = caps.limits;
    ranked_prefill_graph warm(ctx, 128, 6144);
    const auto record = [&](ranked_prefill_graph & input, int32_t hint, size_t dispatches) {
        ggml_flash_attn_ext_set_n_kv_max(input.dst, hint);
        recorder.record(input.graph, dispatches);
    };
    const auto complete_scopes = [] {
        while (!spontaneous_scopes.empty()) {
            auto entry = spontaneous_scopes.extract(spontaneous_scopes.begin());
            entry.mapped().complete();
        }
    };

    global.vendor = "apple";
    record(warm, 2051, 1); // A 128-invocation device cannot run the measured packed pair.
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    record(warm, 2050, 1);
    record(warm, 0, 1);
    global.vendor = "intel";
    record(warm, 2051, 1);
    global.vendor = "apple";
    caps.min_subgroup_size = caps.max_subgroup_size = 16;
    record(warm, 2051, 1);
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    ranked_prefill_graph other_width(ctx, 127, 6144);
    ranked_prefill_graph other_length(ctx, 128, 7680);
    record(other_width, 2051, 1);
    record(other_length, 2051, 1);
    BICORE_CHECK(!ctx->ranked_prefill && !ctx->ranked_prefill_pair && spontaneous_scopes.empty());

    record(warm, 2051, 1);
    BICORE_CHECK(ctx->ranked_prefill && !ctx->ranked_prefill_pair && spontaneous_scopes.size() == 3);
    complete_scopes();
    unsigned pair_allocations = 0;
    resources.buffer_error = [&](uint64_t bytes) {
        if (bytes != indirect_stride) {
            return WGPUErrorType_NoError;
        }
        ++pair_allocations;
        BICORE_CHECK(commands.submissions == 1 && commands.maps == 0 && commands.executed == 0);
        return reject_pair ? WGPUErrorType_OutOfMemory : WGPUErrorType_NoError;
    };
    record(warm, 2051, 1);
    record(warm, 2051, 1);
    BICORE_CHECK(ctx->ranked_prefill_pair && spontaneous_scopes.size() == 3 && pair_allocations == 1);
    complete_scopes();
    resources.buffer_error = {};
    if (reject_pair) {
        record(warm, 2051, 1);
        BICORE_CHECK(ctx->ranked_prefill_pair->outcome == ggml_webgpu_optional::Outcome::rejected);
        // The existing long route can still use the base indexed resource after a pair rejection.
        ranked_prefill_graph long_context(ctx, 128, 8192);
        record(long_context, 2051, 5);
        return;
    }

    for (const int64_t keys : {4608, 6144, 7424}) {
        ranked_prefill_graph input(ctx, 128, keys);
        record(input, 2051, paired_kernels);
        const auto geometry = *plan(128, keys);
        const auto & slots = ctx->bind_group_cache.slots;
        const auto & common = ctx->ranked_prefill->pipeline;
        const auto & pair = ctx->ranked_prefill_pair->pipeline;
        BICORE_CHECK(common.scratch.GetSize() == scratch_bytes && !ctx->ranked_prefill_wide_scratch);
        BICORE_CHECK(commands.dispatches[0].x == 32 && commands.dispatches[1].x == 1);
        BICORE_CHECK(slots[3].pipeline.Get()->name.ends_with("_maskskip_kv54"));
        BICORE_CHECK(slots[4].pipeline.Get() == pair.attention.pipeline.Get() &&
                     slots[5].pipeline.Get() == common.indexed.pipeline.Get());
        BICORE_CHECK(slots[4].bindings[4].buffer.Get() == common.scratch.Get() &&
                     slots[4].bindings[4].size == geometry.bytes && slots[4].bindings[4].offset == 0);
        const auto & uniform = slots[1].bindings.back();
        const std::array<uint32_t, 6> expected{geometry.list_offset,  geometry.list_stride,        geometry.key_tiles,
                                               geometry.query_groups, geometry.attention_groups(), 0};
        BICORE_CHECK(
            std::memcmp(uniform.buffer.Get()->bytes.data() + uniform.offset, expected.data(), sizeof(expected)) == 0);
        for (size_t i = 2; i < 5; ++i) {
            BICORE_CHECK(commands.dispatches[i].arguments == common.args.Get());
        }
        BICORE_CHECK(commands.dispatches[2].argument_offset == 12 && commands.dispatches[3].argument_offset == 0 &&
                     commands.dispatches[4].argument_offset == 24 && commands.dispatches[5].argument_offset == 0 &&
                     commands.dispatches[5].arguments == pair.replay_args.Get());
        if (keys == 6144) {
            const std::array names{"index", "select", "finite", "stock", "pair", "replay"};
            for (size_t i = 0; i < names.size(); ++i) {
                std::ofstream shader(output / (std::string("midcontext-") + names[i] + ".wgsl"));
                shader << slots[i].pipeline.Get()->code;
                BICORE_CHECK(bool(shader));
            }
        }
    }
}

static void ranked_prefill_octet_admission() {
    auto ctx = recording_context();
    auto & global = *ctx->global_ctx;
    global.vendor = "apple";
    global.capabilities.limits.maxComputeWorkgroupStorageSize = 23056;
    ggml_tensor q{}, k{};
    ggml_webgpu_shader_lib_context shader{};
    shader.src0 = &q;
    shader.src1 = &k;
    shader.min_subgroup_size = shader.max_subgroup_size = 32;
    struct admission_case {
        int64_t queries;
        int64_t keys;
        bool expected;
    };
    for (const auto & test : std::initializer_list<admission_case>{
             {32, 8192, false},   {32, 16127, false}, {32, 16128, true},  {32, 16384, true},   {32, 32768, true},
             {64, 8192, false},   {64, 17663, false}, {64, 17664, true},  {64, 32768, true},   {128, 8192, false},
             {128, 17663, false}, {128, 17664, true}, {128, 32768, true}, {16, 32768, false},  {31, 32768, false},
             {33, 32768, false},  {63, 32768, false}, {65, 32768, false}, {127, 32768, false}, {129, 32768, false},
             {256, 32768, false}}) {
        q.ne[1] = test.queries;
        k.ne[1] = test.keys;
        BICORE_CHECK(webgpu_qsa_prefill::can_dispatch_octet(ctx, shader) == test.expected);
    }
    q.ne[1] = 64;
    k.ne[1] = 17664;
    for (const auto * vendor : {"intel", "qualcomm", ""}) {
        global.vendor = vendor;
        BICORE_CHECK(!webgpu_qsa_prefill::can_dispatch_octet(ctx, shader));
    }
    global.vendor = "apple";
    for (const auto & subgroup : std::initializer_list<std::pair<uint32_t, uint32_t>>{{16, 16}, {16, 32}, {32, 64}}) {
        shader.min_subgroup_size = subgroup.first;
        shader.max_subgroup_size = subgroup.second;
        BICORE_CHECK(!webgpu_qsa_prefill::can_dispatch_octet(ctx, shader));
    }
    shader.min_subgroup_size = shader.max_subgroup_size = 32;
    global.capabilities.limits.maxComputeWorkgroupStorageSize = 23055;
    BICORE_CHECK(!webgpu_qsa_prefill::can_dispatch_octet(ctx, shader));
    global.capabilities.limits.maxComputeWorkgroupStorageSize = 23056;
    BICORE_CHECK(webgpu_qsa_prefill::can_dispatch_octet(ctx, shader));
    BICORE_CHECK(!webgpu_qsa_prefill::plan(128, 32769));
}

static void ranked_prefill_dispatch(const std::filesystem::path & output, const std::filesystem::path & variant_output,
                                    int64_t keys, uint32_t subgroup, ranked_prefill_setup setup_result,
                                    ranked_prefill_setup pair_result = ranked_prefill_setup::ready,
                                    int64_t queries = 32) {
    ranked_prefill_recorder recorder(subgroup);
    auto & ctx = recorder.ctx;
    auto & global = *ctx->global_ctx;
    auto & limits = global.capabilities.limits;
    // Exercise both the full batch in the loop and the final partial batch.
    if (keys >= 16384) {
        global.command_submit_batch_size = 1;
        recorder.warm_sparse(subgroup);
    }
    const auto geometry = *webgpu_qsa_prefill::plan(queries, keys);
    ranked_prefill_graph input(ctx, queries, keys);
    auto * q = input.q;
    auto * k = input.k;
    auto * v = input.v;
    auto * mask = input.mask;
    auto * dst = input.dst;
    const auto physical = input.backing.buffer.Get();
#ifdef GGML_WEBGPU_GPU_PROFILE
    auto & profile_host = recorder.profile_host;
#endif
    auto record_graph = [&](size_t count) { recorder.record(input.graph, count); };

    auto record = [&](size_t count, const char * scope, bool short_arena = false, bool short_query_set = false) {
        commands = {};
        commands.validate_storage_usage = true;
        ctx->bind_group_cache.begin_graph(global.buffer_generation.load(std::memory_order_relaxed));
        ctx->active_command_encoder = global.device.CreateCommandEncoder();
        ctx->param_arena.next_slot = short_arena ? ctx->param_arena.slot_count - 4 : 0;
#ifdef GGML_WEBGPU_GPU_PROFILE
        ctx->batch_compute_passes = false;
        ctx->profile_timestamp_query_count = short_query_set ? WEBGPU_MAX_PROFILE_QUERY_COUNT - 8 : 0;
#else
        GGML_UNUSED(short_query_set);
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        bool cold = false;
        const auto result = ggml_webgpu_flash_attn(ctx, q, k, v, mask, nullptr, dst, &cold);
        BICORE_CHECK(result.num_kernels == count && commands.dispatches.size() == count);
        if (ctx->active_compute_pass) {
            ctx->active_compute_pass.End();
            ctx->active_compute_pass = nullptr;
        }
        ctx->bind_group_cache.end_graph();
        BICORE_CHECK(commands.submissions == 0 && commands.maps == 0 && commands.copies == 0 &&
                     commands.queue_waits == 0);
        BICORE_CHECK(ctx->param_arena.next_slot == count + (short_arena ? ctx->param_arena.slot_count - 4 : 0));
        BICORE_CHECK(commands.dispatches[0].x == (count == 5 ? geometry.query_groups : geometry.attention_groups()));
        const auto & slots = ctx->bind_group_cache.slots;
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.passes == count && commands.ends == count && commands.timestamp_pairs.size() == count);
        BICORE_CHECK(result.pipeline_names.size() == count);
#else
        BICORE_CHECK(commands.passes == (count == 5 ? 4 : 1) && commands.passes == commands.ends);
#endif
        if (count == 5) {
            const auto & setup = ctx->ranked_prefill->pipeline;
            const auto args = setup.args.Get();
            const auto scratch = setup.scratch.Get();
            BICORE_CHECK(args != scratch && args != physical && scratch != physical &&
                         args->bytes.size() == webgpu_qsa_prefill::args_bytes);
            BICORE_CHECK(commands.dispatches[1].x == 1 && commands.dispatches[2].argument_offset == 12 &&
                         commands.dispatches[3].argument_offset == 0 && commands.dispatches[4].argument_offset == 24);
            BICORE_CHECK(slots[3].pipeline.Get()->name.ends_with(
                keys >= 16384 ? "_sparse_mask_sg" + std::to_string(subgroup) : "_maskskip_kv54"));
            BICORE_CHECK(slots[4].pipeline.Get()->name.ends_with("_ranked_tile_sg" + std::to_string(subgroup)));
            BICORE_CHECK(slots[4].bindings[5].buffer.Get() == scratch && slots[4].bindings[5].size == geometry.bytes);
            for (unsigned i = 2; i < 5; ++i) {
                BICORE_CHECK(commands.dispatches[i].arguments == args);
            }
            commands.on_direct_dispatch = [&, args](const WGPUBindGroupImpl & group) {
                if (group.bindings[1].buffer == args) {
                    const std::array<uint32_t, 9> selected{
                        0, 1, 1, geometry.key_tiles, 1, 1, geometry.attention_groups(), 1, 1};
                    std::memcpy(args->bytes.data(), selected.data(), sizeof(selected));
                }
            };
            std::ofstream shader(output / ("flash-attn-ranked-prefill-sg" + std::to_string(subgroup) + ".wgsl"));
            shader << slots[4].pipeline.Get()->code;
            BICORE_CHECK(bool(shader));
        } else {
            BICORE_CHECK(commands.dispatches.front().arguments == nullptr);
        }
        ctx->param_arena.flush(global.queue);
        const auto command = ctx->active_command_encoder.Finish();
        global.queue.Submit(1, &command);
        drain_queue(global.queue.Get());
        if (count == 5) {
            // The index and finite scans derive their dimensions and strides from the shared Flash uniforms.
            const auto check_words = [&](size_t slot, const auto & expected) {
                const auto & uniform = slots[slot].bindings.back();
                const auto & data = uniform.buffer.Get()->bytes;
                BICORE_CHECK(uniform.offset + sizeof(expected) <= data.size());
                BICORE_CHECK(std::memcmp(data.data() + uniform.offset, expected.data(), sizeof(expected)) == 0);
            };
            check_words(0, std::array<uint32_t, 7>{8, uint32_t(keys), uint32_t(queries), geometry.key_tiles, 0,
                                                   geometry.list_offset, geometry.list_stride});
            check_words(2, std::array<uint32_t, 8>{8, 8, uint32_t(keys), 256, 256 * uint32_t(keys), 256,
                                                   256 * uint32_t(keys), geometry.finite_offset});
            const std::vector<std::array<uint32_t, 3>> expected{
                {geometry.key_tiles, 1, 1}, {0, 1, 1}, {geometry.attention_groups(), 1, 1}};
            BICORE_CHECK(commands.indirect_grids == expected);
        }
        commands.on_direct_dispatch = {};
        ctx->param_arena.reset();
        std::cout << "ranked prefill " << scope << ": " << keys << " SG" << subgroup << " count=" << count << '\n';
    };

    ggml_flash_attn_ext_set_n_kv_max(dst, 0);
    const auto previous_pushes = pushes;
    ctx->ranked_prefill_requested = true; // An earlier encode may have abandoned its unsubmitted batch.
    record_graph(1);
    BICORE_CHECK(!ctx->ranked_prefill && pushes == previous_pushes && spontaneous_scopes.empty());
    ggml_flash_attn_ext_set_n_kv_max(dst, 2051);
    const auto allocation_pushes = pushes;
    size_t after_submit = 0;
    auto & device_state = global.optional_device->control;
    resources.before_compute_pipeline_create = [&](const std::string & label) {
        if (!label.starts_with("flash_attn_ranked_tile_") && label.find("_ranked_tile_sg") == std::string::npos) {
            return;
        }
        // At the recorder's equivalent of compile entry, the ordinary pass
        // has ended and the command is queued. Profiling has not mapped yet.
        BICORE_CHECK(commands.dispatches.size() == 1 && commands.ends == 1 && commands.submissions == 1 &&
                     commands.executed == 0 && commands.maps == 0 && pushes == allocation_pushes + 3);
        ++after_submit;
        if (setup_result == ranked_prefill_setup::host_exception) {
            throw std::bad_alloc();
        }
        if (setup_result == ranked_prefill_setup::device_lost && after_submit == 4) {
            device_state.lost.store(true, std::memory_order_release);
        }
    };
    if (setup_result == ranked_prefill_setup::device_oom) {
        resources.buffer_error = [](uint64_t bytes) {
            return bytes == webgpu_qsa_prefill::scratch_bytes ? WGPUErrorType_OutOfMemory : WGPUErrorType_NoError;
        };
    }
    const auto complete_scopes = [] {
        while (!spontaneous_scopes.empty()) {
            auto completion = spontaneous_scopes.extract(spontaneous_scopes.begin());
            completion.mapped().complete();
        }
    };
    if (setup_result == ranked_prefill_setup::invalid_future || setup_result == ranked_prefill_setup::device_lost) {
        const bool invalid = setup_result == ranked_prefill_setup::invalid_future;
        if (invalid) {
            resources.invalidate_spontaneous_scope_future_after = 3;
        }
        bool aborted = false;
        try {
            record_graph(1);
        } catch (const std::runtime_error & error) {
            aborted = std::string_view(error.what()).starts_with("ggml_webgpu: device generation");
        }
        resources.before_compute_pipeline_create = {};
        using ggml_webgpu_optional::Fatal;
        using ggml_webgpu_optional::Outcome;
        BICORE_CHECK(aborted && ctx->ranked_prefill && !device_state.healthy());
        const auto & attempt = *ctx->ranked_prefill;
        BICORE_CHECK(attempt.outcome == (invalid ? Outcome::terminal : Outcome::pending));
        BICORE_CHECK(attempt.fatal == (invalid ? Fatal::invalid_future : Fatal::none));
        BICORE_CHECK(device_state.terminal == invalid && device_state.lost != invalid);
        BICORE_CHECK(after_submit == 4 && commands.submissions == 1 && commands.maps == 0 && commands.executed == 0 &&
                     !ctx->ranked_prefill_requested && resources.invalidate_spontaneous_scope_future_after == 0);
        BICORE_CHECK(spontaneous_scopes.size() == 3);
        complete_scopes();
        drain_queue(global.queue.Get());
        BICORE_CHECK(commands.executed == 1);
        std::cout << "ranked prefill post-submit abort " << (invalid ? "invalid future" : "device lost") << '\n';
        return;
    }
    record_graph(1);
    BICORE_CHECK(after_submit == (setup_result == ranked_prefill_setup::host_exception ? 1 : 4));
    resources.buffer_error = {};
    resources.before_compute_pipeline_create = {};
    BICORE_CHECK(ctx->ranked_prefill->outcome == ggml_webgpu_optional::Outcome::pending);
    BICORE_CHECK(spontaneous_scopes.size() == 3);
    record_graph(1);
    BICORE_CHECK(pushes == allocation_pushes + 3 && spontaneous_scopes.size() == 3);
    const auto wait_count = waits;
    complete_scopes();

    const bool success = setup_result == ranked_prefill_setup::ready;
    record(success ? 5 : 1, success ? "selected" : "allocation rejected");
    BICORE_CHECK(ctx->ranked_prefill->outcome ==
                 (success ? ggml_webgpu_optional::Outcome::ready : ggml_webgpu_optional::Outcome::rejected));
    record(1, "short arena", true);
#ifdef GGML_WEBGPU_GPU_PROFILE
    record(1, "short queries", false, true);
#endif
    const auto previous = v->data;
    v->data = k->data;
    record(1, "aliased inputs");
    v->data = previous;
    record(success ? 5 : 1, "reuse or stable fallback");

    if (success) {
        // Ordinary -> selected -> selected -> ordinary in one encoder. The
        // first selected op uses indexed FA, the next publishes stock FA.
        commands = {};
        commands.validate_storage_usage = true;
        ctx->bind_group_cache.begin_graph(global.buffer_generation.load(std::memory_order_relaxed));
        ctx->active_command_encoder = global.device.CreateCommandEncoder();
#ifdef GGML_WEBGPU_GPU_PROFILE
        ctx->profile_timestamp_query_count = 0;
        ctx->profile_distributions = {};
        ggml_webgpu_create_buffer(global.device, ctx->profile_timestamp_host_buf,
                                  webgpu_profile_distributions::host_bytes,
                                  wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "profile route fixture");
#else
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        for (bool use_ranked : {false, true, true, false}) {
            ggml_flash_attn_ext_set_n_kv_max(dst, use_ranked ? 2051 : 0);
            BICORE_CHECK(ggml_webgpu_flash_attn(ctx, q, k, v, mask, nullptr, dst).num_kernels == (use_ranked ? 5 : 1));
        }
        if (ctx->active_compute_pass) {
            ctx->active_compute_pass.End();
            ctx->active_compute_pass = nullptr;
        }
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.passes == 12 && commands.timestamp_pairs.size() == 12);
#else
        std::string order;
        for (const char event : commands.order) {
            if (event != 'P' && event != 'B') {
                order.push_back(event);
            }
        }
        BICORE_CHECK(order == "CDE"
                              "CDDE"
                              "CIE"
                              "CIIE"
                              "CDDE"
                              "CIE"
                              "CIIDE");
#endif
        ctx->bind_group_cache.end_graph();
        size_t classifications = 0;
        const auto args = ctx->ranked_prefill->pipeline.args.Get();
        commands.on_direct_dispatch = [&, args](const WGPUBindGroupImpl & group) {
            if (group.bindings[1].buffer == args) {
                const bool choose_index = classifications++ == 0;
                const std::array<uint32_t, 9> dispatch{choose_index ? 0u : geometry.attention_groups(), 1, 1,
                                                       choose_index ? geometry.key_tiles : 0u,          1, 1,
                                                       choose_index ? geometry.attention_groups() : 0u, 1, 1};
                std::memcpy(args->bytes.data(), dispatch.data(), sizeof(dispatch));
#ifdef GGML_WEBGPU_GPU_PROFILE
                const std::array<uint32_t, 4> statistics{choose_index ? 701u : 900u, 1000, 0, uint32_t(choose_index)};
                std::memcpy(args->bytes.data() + sizeof(dispatch), statistics.data(), sizeof(statistics));
#endif
            }
        };
        ctx->param_arena.flush(global.queue);
        const auto command = ctx->active_command_encoder.Finish();
        global.queue.Submit(1, &command);
        drain_queue(global.queue.Get());
        commands.on_direct_dispatch = {};
        const std::vector<std::array<uint32_t, 3>> expected{{geometry.key_tiles, 1, 1},          {0, 1, 1},
                                                            {geometry.attention_groups(), 1, 1}, {0, 1, 1},
                                                            {geometry.attention_groups(), 1, 1}, {0, 1, 1}};
        BICORE_CHECK(commands.indirect_grids == expected && commands.submissions == 1 && classifications == 2);
#ifdef GGML_WEBGPU_GPU_PROFILE
        const std::array<uint32_t, 4> first_selection{701, 1000, 0, 1};
        const size_t used_timestamp_bytes = ctx->profile_timestamp_query_count * sizeof(uint64_t);
        const size_t mapped_bytes = ctx->profile_distributions.mapped_size(used_timestamp_bytes);
        BICORE_CHECK(commands.copies == 1 &&
                     mapped_bytes == WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES + sizeof(first_selection));
        const auto & host_bytes = ctx->profile_timestamp_host_buf.Get()->bytes;
        BICORE_CHECK(std::memcmp(host_bytes.data() + WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES, first_selection.data(),
                                 sizeof(first_selection)) == 0);
        ctx->profile_distributions.consume(host_bytes.data());
        ctx->profile_distributions.report_coverage();
        BICORE_CHECK(ctx->profile_distributions.mapped_size(used_timestamp_bytes) == used_timestamp_bytes);
#endif
        std::cout << "ranked prefill mixed command: " << keys << " SG" << subgroup << '\n';
    }
    BICORE_CHECK(spontaneous_scopes.empty() && waits == wait_count);
    ggml_flash_attn_ext_set_n_kv_max(dst, 2051);
    ctx->param_arena.reset();
    BICORE_CHECK(pushes == allocation_pushes + 3);
    if (!success) {
        record_graph(1);
        return;
    }
    if (subgroup == 32) {
        // A device that only permits WG128 still gets the original ranked path.
        record_graph(5);
        BICORE_CHECK(!ctx->ranked_prefill_pair && spontaneous_scopes.empty());
        limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    }
    size_t paired_compiles = 0;
    resources.before_compute_pipeline_create = [&](const std::string & label) {
        if (!label.starts_with("flash_attn_ranked_tile_pair_")) {
            return;
        }
        BICORE_CHECK(commands.dispatches.size() == 5 && commands.submissions == 1 && commands.maps == 0);
        ++paired_compiles;
        if (pair_result == ranked_prefill_setup::host_exception) {
            throw std::bad_alloc();
        }
    };
    if (pair_result == ranked_prefill_setup::device_oom) {
        resources.buffer_error = [](uint64_t bytes) {
            return bytes == webgpu_qsa_prefill::indirect_stride ? WGPUErrorType_OutOfMemory : WGPUErrorType_NoError;
        };
    }
    record_graph(5);
    resources.before_compute_pipeline_create = {};
    resources.buffer_error = {};
    BICORE_CHECK(ctx->ranked_prefill_pair && !ctx->ranked_prefill_pair_requested && spontaneous_scopes.size() == 3);
    BICORE_CHECK(paired_compiles == (pair_result == ranked_prefill_setup::host_exception ? 1 : 2));
    record_graph(5);
    complete_scopes();
    const bool pair_ready = pair_result == ranked_prefill_setup::ready;
    record_graph(pair_ready ? 6 : 5);
    BICORE_CHECK(ctx->ranked_prefill->outcome == ggml_webgpu_optional::Outcome::ready);
    BICORE_CHECK(ctx->ranked_prefill_pair->outcome ==
                 (pair_ready ? ggml_webgpu_optional::Outcome::ready : ggml_webgpu_optional::Outcome::rejected));
    if (pair_ready) {
        const auto & pair = ctx->ranked_prefill_pair->pipeline;
        const auto & ranked = ctx->ranked_prefill->pipeline;
        const auto fallback = pair.replay_args.Get();
        const auto args = ranked.args.Get();
        const auto scratch = ranked.scratch.Get();
        BICORE_CHECK(fallback && fallback != args && fallback != scratch && fallback != physical);
        BICORE_CHECK(fallback->bytes.size() == webgpu_qsa_prefill::indirect_stride);
        BICORE_CHECK(fallback->usage == (WGPUBufferUsage_Indirect | WGPUBufferUsage_Storage));
        BICORE_CHECK(commands.dispatches[2].arguments == args && commands.dispatches[2].argument_offset == 12);
        BICORE_CHECK(commands.dispatches[3].arguments == args && commands.dispatches[3].argument_offset == 0);
        BICORE_CHECK(commands.dispatches[4].arguments == args && commands.dispatches[4].argument_offset == 24);
        BICORE_CHECK(commands.dispatches[5].arguments == fallback && commands.dispatches[5].argument_offset == 0);
        const auto & slots = ctx->bind_group_cache.slots;
        BICORE_CHECK(slots[1].bindings[2].buffer.Get() == fallback);
        BICORE_CHECK(slots[1].bindings[3].buffer.Get() == ctx->param_arena.buffer.Get());
        BICORE_CHECK(slots[4].bindings[4].buffer.Get() == scratch && slots[4].bindings[5].buffer.Get() == fallback);
        BICORE_CHECK(slots[4].bindings[6].buffer.Get() == ctx->param_arena.buffer.Get());
        BICORE_CHECK(slots[5].bindings[5].buffer.Get() == scratch);
        std::ofstream shader(output / ("flash-attn-ranked-prefill-pair-sg" + std::to_string(subgroup) + ".wgsl"));
        shader << pair.attention.pipeline.Get()->code;
        BICORE_CHECK(bool(shader));
        // The profiling recipe overlays the selector to report route statistics.
        std::ofstream selector(variant_output / "flash-attn-ranked-prefill-pair-select.wgsl");
        selector << pair.select.pipeline.Get()->code;
        BICORE_CHECK(bool(selector));
        // Retain the working pair while this graph has room for only the old route.
        limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = subgroup * 8 - 1;
        if (subgroup == 32) {
            record_graph(5);
            BICORE_CHECK(ctx->ranked_prefill_pair->pipeline.replay_args.Get() == fallback);
        }
        limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = subgroup * 8;
        record_graph(6);

        if (subgroup == 32) {
            const auto shared = limits.maxComputeWorkgroupStorageSize;
            global.vendor = "apple";
            ggml_webgpu_shader_lib_context shader{};
            shader.src0 = q;
            shader.src1 = k;
            shader.min_subgroup_size = shader.max_subgroup_size = subgroup;
            if (!webgpu_qsa_prefill::can_dispatch_octet(ctx, shader)) {
                record_graph(6);
                BICORE_CHECK(!ctx->ranked_prefill_octet && !ctx->ranked_prefill_octet_requested);
                BICORE_CHECK(ctx->bind_group_cache.slots[4].pipeline.Get() == pair.attention.pipeline.Get());
            } else {
                // The full ranked route also requires enough shared storage for indexed replay.
                limits.maxComputeWorkgroupStorageSize = 23055;
                BICORE_CHECK(!webgpu_qsa_prefill::can_dispatch_octet(ctx, shader));
                limits.maxComputeWorkgroupStorageSize = 23056;
                BICORE_CHECK(webgpu_qsa_prefill::can_dispatch_octet(ctx, shader));
                limits.maxComputeWorkgroupStorageSize = shared;

                // Require a validated pipeline before it can replace the paired dispatch.
                size_t octet_compiles = 0;
                bool reject_octet = true;
                resources.before_compute_pipeline_create = [&](const std::string & label) {
                    if (label == "flash_attn_ranked_tile_octet_sg32") {
                        BICORE_CHECK(commands.dispatches.size() == 6 && commands.submissions == 1 &&
                                     commands.maps == 0);
                        ++octet_compiles;
                        if (reject_octet) {
                            throw std::bad_alloc();
                        }
                    }
                };
                record_graph(6);
                record_graph(6);
                complete_scopes();
                record_graph(6);
                BICORE_CHECK(octet_compiles == 1 &&
                             ctx->ranked_prefill_octet->outcome == ggml_webgpu_optional::Outcome::rejected);
                BICORE_CHECK(ctx->bind_group_cache.slots[4].pipeline.Get() == pair.attention.pipeline.Get());

                reject_octet = false;
                ctx->ranked_prefill_octet.reset();
                record_graph(6);
                BICORE_CHECK(octet_compiles == 2 &&
                             ctx->bind_group_cache.slots[4].pipeline.Get() == pair.attention.pipeline.Get());
                complete_scopes();
                record_graph(6);
                const auto & octet = ctx->ranked_prefill_octet->pipeline.attention;
                BICORE_CHECK(ctx->bind_group_cache.slots[4].pipeline.Get() == octet.pipeline.Get());
                BICORE_CHECK(octet.pipeline.Get()->code == wgsl_flash_attn_ranked_tile_octet);
                std::ofstream octet_shader(output / "flash-attn-ranked-prefill-octet-sg32.wgsl");
                octet_shader << octet.pipeline.Get()->code;
                BICORE_CHECK(bool(octet_shader));
                BICORE_CHECK(commands.dispatches[4].arguments == args && commands.dispatches[4].argument_offset == 24);
                BICORE_CHECK(commands.dispatches[5].arguments == fallback &&
                             commands.dispatches[5].argument_offset == 0);
                BICORE_CHECK(ctx->bind_group_cache.slots[4].bindings[4].buffer.Get() == scratch &&
                             ctx->bind_group_cache.slots[4].bindings[5].buffer.Get() == fallback);
                resources.before_compute_pipeline_create = {};
            }
        }

        const auto check_paired_density_limit = [&](uint32_t expected) {
            const auto & uniform = ctx->bind_group_cache.slots[1].bindings.back();
            uint32_t observed = 0;
            std::memcpy(&observed, uniform.buffer.Get()->bytes.data() + uniform.offset + 5 * sizeof(uint32_t),
                        sizeof(observed));
            BICORE_CHECK(observed == expected);
        };
        const auto apple_density_limit = keys == 8192 && queries == 32 && subgroup == 32 ? 40u : 0u;
        check_paired_density_limit(apple_density_limit);
        if (apple_density_limit != 0) {
            global.vendor = "intel";
            record_graph(6);
            check_paired_density_limit(0);
            global.vendor = "apple";
            record_graph(6);
            check_paired_density_limit(apple_density_limit);
        }

        // Record two paired or octet dispatches and retire the host's
        // optional handles before the submitted command is allowed to run.
        const auto & attention =
            ctx->ranked_prefill_octet ? ctx->ranked_prefill_octet->pipeline.attention : pair.attention;
        commands = {};
        commands.validate_storage_usage = true;
        ctx->param_arena.reset();
        ctx->bind_group_cache.begin_graph(global.buffer_generation.load(std::memory_order_relaxed));
        ctx->active_command_encoder = global.device.CreateCommandEncoder();
#ifdef GGML_WEBGPU_GPU_PROFILE
        ctx->profile_timestamp_query_count = 0;
        ctx->profile_timestamp_host_buf = profile_host;
        ctx->profile_distributions = {};
#else
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        for (int i = 0; i < 2; ++i) {
            BICORE_CHECK(ggml_webgpu_flash_attn(ctx, q, k, v, mask, nullptr, dst).num_kernels == 6);
        }
        if (ctx->active_compute_pass) {
            ctx->active_compute_pass.End();
            ctx->active_compute_pass = nullptr;
        }
        ctx->bind_group_cache.end_graph();
        BICORE_CHECK(ctx->param_arena.next_slot == 12 && commands.dispatches.size() == 12);
        BICORE_CHECK(commands.dispatches[4].pipeline == attention.pipeline.Get()->id &&
                     commands.dispatches[10].pipeline == attention.pipeline.Get()->id);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.passes == 12 && commands.timestamp_pairs.size() == 12);
#else
        BICORE_CHECK(commands.passes == 9 && commands.passes == commands.ends);
#endif
        size_t selections = 0;
        commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
            if (group.bindings[1].buffer != args) {
                return;
            }
            BICORE_CHECK(group.bindings[2].buffer == fallback);
            const bool sparse = selections++ == 0;
            const std::array<uint32_t, 9> dispatch{
                sparse ? 0u : geometry.attention_groups(),     1u, 1u, sparse ? geometry.key_tiles : 0u, 1u, 1u,
                sparse ? geometry.attention_groups() / 2 : 0u, 1u, 1u,
            };
            // Model the paired shader's first topology rejection and the next
            // selector's reset. The real shader is exercised by Dawn replay.
            const std::array<uint32_t, 3> replay{sparse ? geometry.attention_groups() : 0u, 1u, 1u};
            std::memcpy(args->bytes.data(), dispatch.data(), sizeof(dispatch));
            std::memcpy(fallback->bytes.data(), replay.data(), sizeof(replay));
#ifdef GGML_WEBGPU_GPU_PROFILE
            const std::array<uint32_t, 4> route{sparse ? 701u : 900u, 1000u, 0u, uint32_t(sparse)};
            std::memcpy(args->bytes.data() + sizeof(dispatch), route.data(), sizeof(route));
#endif
        };
        ctx->param_arena.flush(global.queue);
        const auto command = ctx->active_command_encoder.Finish();
        global.queue.Submit(1, &command);
        BICORE_CHECK(commands.executed == 0);
        ctx->ranked_prefill_octet.reset();
        ctx->ranked_prefill_pair.reset();
        ctx->bind_group_cache.slots.clear();
        drain_queue(global.queue.Get());
        commands.on_direct_dispatch = {};
        const std::vector<std::array<uint32_t, 3>> grids{
            {geometry.key_tiles, 1, 1},
            {0, 1, 1},
            {geometry.attention_groups() / 2, 1, 1},
            {geometry.attention_groups(), 1, 1},
            {0, 1, 1},
            {geometry.attention_groups(), 1, 1},
            {0, 1, 1},
            {0, 1, 1},
        };
        BICORE_CHECK(selections == 2 && commands.executed == 12 && commands.indirect_grids == grids);
#ifdef GGML_WEBGPU_GPU_PROFILE
        const std::array<uint32_t, 4> first_selection{701, 1000, 0, 1};
        BICORE_CHECK(commands.copies == 1);
        BICORE_CHECK(std::memcmp(profile_host.Get()->bytes.data() + WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES,
                                 first_selection.data(), sizeof(first_selection)) == 0);
#endif
    }
    BICORE_CHECK(spontaneous_scopes.empty());
}
