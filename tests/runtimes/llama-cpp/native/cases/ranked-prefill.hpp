#pragma once

enum class ranked_prefill_setup { ready, device_oom, host_exception };

static void ranked_prefill_dispatch(const std::filesystem::path & output, int64_t keys, uint32_t subgroup,
                                    ranked_prefill_setup setup_result) {
    auto ctx = recording_context();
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
    constexpr int64_t queries = 32;
    const auto geometry = *webgpu_qsa_prefill::plan(queries, keys);

    const std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({32768, nullptr, true}), ggml_free);
    auto * q = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, 256, queries, 16);
    auto * k = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F16, 256, keys, 2);
    auto * v = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F16, 256, keys, 2);
    auto * mask = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F16, keys, queries);
    auto * dst = ggml_flash_attn_ext(memory.get(), q, k, v, mask, 1.0f / 16.0f, 0.0f, 0.0f);
    auto * physical = new WGPUBufferImpl;
    physical->logical_size = limits.maxBufferSize;
    physical->usage = WGPUBufferUsage_Storage;
    ggml_backend_webgpu_buffer_context backing(wgpu::Buffer::Acquire(physical), "shared ranked prefill tensor",
                                               ctx->global_ctx);
    ggml_backend_buffer buffer{};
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
            const std::vector<std::array<uint32_t, 3>> expected{
                {geometry.key_tiles, 1, 1}, {0, 1, 1}, {geometry.attention_groups(), 1, 1}};
            BICORE_CHECK(commands.indirect_grids == expected);
        }
        commands.on_direct_dispatch = {};
        ctx->param_arena.reset();
        std::cout << "ranked prefill " << scope << ": " << keys << " SG" << subgroup << " count=" << count << '\n';
    };

    ggml_flash_attn_ext_set_n_kv_max(dst, 0);
    record(1, "no cost hint");
    BICORE_CHECK(!ctx->ranked_prefill);
    ggml_flash_attn_ext_set_n_kv_max(dst, 2051);
    if (setup_result == ranked_prefill_setup::device_oom) {
        resources.buffer_error = [](uint64_t bytes) {
            return bytes == webgpu_qsa_prefill::scratch_bytes ? WGPUErrorType_OutOfMemory : WGPUErrorType_NoError;
        };
    } else if (setup_result == ranked_prefill_setup::host_exception) {
        resources.before_compute_pipeline_create = [](const std::string & label) {
            if (label == "flash_attn_ranked_tile_index") {
                throw std::bad_alloc();
            }
        };
    }
    record(1, "pending setup");
    resources.buffer_error = {};
    resources.before_compute_pipeline_create = {};
    BICORE_CHECK(ctx->ranked_prefill->outcome == ggml_webgpu_optional::Outcome::pending);
    BICORE_CHECK(spontaneous_scopes.size() == 3);
    const auto wait_count = waits;
    while (!spontaneous_scopes.empty()) {
        auto completion = spontaneous_scopes.extract(spontaneous_scopes.begin());
        completion.mapped().complete();
    }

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
}
