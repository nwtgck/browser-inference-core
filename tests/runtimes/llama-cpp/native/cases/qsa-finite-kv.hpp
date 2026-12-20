#pragma once

namespace qsa_finite_kv_cases {

static void tracked_attention_and_raw_restore(const std::filesystem::path & output) {
    auto ctx = recording_context();
    auto & global = *ctx->global_ctx;
    auto & capabilities = global.capabilities;
    auto & limits = capabilities.limits;
    capabilities.supports_subgroups = true;
    capabilities.min_subgroup_size = capabilities.max_subgroup_size = 32;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxStorageBuffersPerShaderStage = 8;
    limits.maxBindingsPerBindGroup = 9;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = 96u * 1024 * 1024;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(global.device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 12, 256);
    ggml_webgpu_create_buffer(global.device, ctx->set_rows_dev_error_buf, 4, wgpu::BufferUsage::Storage, "row errors");

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({32768, nullptr, true}), ggml_free);
    constexpr uint32_t visible = 2051;
    constexpr uint32_t keys = 17664;
    constexpr uint32_t private_min_keys = 16384;
    constexpr uint32_t capacity = 32768;
    auto * key_cache = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F16, 512, capacity);
    auto * value_cache = ggml_dup_tensor(meta.get(), key_cache);
    auto * kv_input = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, 512, 1);
    auto * idx = ggml_new_tensor_1d(meta.get(), GGML_TYPE_I64, 1);
    auto * kv_write = ggml_set_rows(meta.get(), key_cache, kv_input, idx);
    auto * query = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, 256, 1, 16);
    auto * key_view = ggml_view_3d(meta.get(), key_cache, 256, 2, keys, 512, 1024, 0);
    auto * value_view = ggml_view_3d(meta.get(), value_cache, 256, 2, keys, 512, 1024, 0);
    auto * key = ggml_permute(meta.get(), key_view, 0, 2, 1, 3);
    auto * value = ggml_permute(meta.get(), value_view, 0, 2, 1, 3);
    auto * mask = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F16, keys, 1);
    auto * dst = ggml_flash_attn_ext(meta.get(), query, key, value, mask, 1.0f / 16.0f, 0.0f, 0.0f);
    ggml_set_op_params_i32(dst, 4, visible);

    constexpr size_t mib = 1024 * 1024;
    auto * raw = new WGPUBufferImpl;
    raw->logical_size = limits.maxBufferSize;
    raw->usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
    // The recorder materializes only the first bytes touched by the host restore.
    raw->bytes.resize(8);
    ggml_backend_webgpu_buffer_context backing(wgpu::Buffer::Acquire(raw), "KV allocation", ctx->global_ctx);
    ggml_backend_buffer arena{};
    arena.context = &backing;
    arena.iface.get_base = ggml_backend_webgpu_buffer_get_base;
    arena.size = raw->logical_size;
    const std::array roots{key_cache, value_cache, kv_input, idx, query, mask, dst};
    constexpr std::array offsets{size_t{0}, 34 * mib, 67 * mib, 68 * mib, 69 * mib, 70 * mib, 71 * mib};
    for (size_t i = 0; i < roots.size(); ++i) {
        roots[i]->buffer = &arena;
        roots[i]->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offsets[i]);
    }
    for (auto * view : {key_view, value_view, key, value, kv_write}) {
        BICORE_CHECK(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
    }
    const ggml_backend_finite_kv_pair_v1 pair{key_cache, value_cache};
    BICORE_CHECK(ggml_backend_webgpu_register_fresh_finite_kv(&pair, 1));
    BICORE_CHECK(!ggml_backend_webgpu_register_fresh_finite_kv(&pair, 1));
    const auto proof =
        global.finite_kv.find_pair(raw, {offsets[0], ggml_nbytes(key_cache)}, {offsets[1], ggml_nbytes(value_cache)},
                                   global.optional_device->generation);
    BICORE_CHECK(proof && proof->word == 0);

    {
        commands = {};
        const auto pipeline = wgpu::ComputePipeline::Acquire(new WGPUComputePipelineImpl{1, 1, "", "proof pass"});
        const auto other = wgpu::ComputePipeline::Acquire(new WGPUComputePipelineImpl{1, 2, "", "other pass"});
        const auto key_entry = ggml_webgpu_make_tensor_bind_group_entry(ctx, 0, key_cache);
        const auto scratch_entry = ggml_webgpu_make_tensor_bind_group_entry(ctx, 1, kv_input);
        const auto candidates = std::array{scratch_entry, key_entry};
        const std::span<const wgpu::BindGroupEntry> key_entries{&key_entry, 1};
        const auto writer_permission =
            global.finite_kv.find_writer(raw, {offsets[0], ggml_nbytes(key_cache)}, global.optional_device->generation);
        BICORE_CHECK(writer_permission);
        const webgpu_finite_kv::permission reader{pipeline.Get(), key_entries};
        const webgpu_finite_kv::permission writer{pipeline.Get(), {}, &*writer_permission, 0};
        BICORE_CHECK(!global.finite_kv.recordable(pipeline.Get(), candidates, nullptr));
        BICORE_CHECK(global.finite_kv.recordable(pipeline.Get(), candidates, &reader));
        BICORE_CHECK(global.finite_kv.recordable(pipeline.Get(), candidates, &writer));
        BICORE_CHECK(!global.finite_kv.recordable(other.Get(), candidates, &reader));
        BICORE_CHECK(!global.finite_kv.recordable(other.Get(), candidates, &writer));
        auto subrange = key_entry;
        subrange.size -= 4;
        BICORE_CHECK(!global.finite_kv.recordable(pipeline.Get(), {&subrange, 1}, &writer));
        auto outside = scratch_entry;
        outside.offset = UINT64_MAX;
        BICORE_CHECK(!global.finite_kv.recordable(pipeline.Get(), {&outside, 1}, nullptr));
        BICORE_CHECK(commands.writes.empty());
        BICORE_CHECK(global.finite_kv.find_pair(raw, {offsets[0], ggml_nbytes(key_cache)},
                                                {offsets[1], ggml_nbytes(value_cache)},
                                                global.optional_device->generation));
    }

    const auto begin = [&] {
        commands = {};
        commands.validate_storage_usage = true;
        ctx->param_arena.reset();
        ctx->bind_group_cache.begin_graph(global.buffer_generation.load());
        ctx->active_command_encoder = global.device.CreateCommandEncoder();
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->batch_compute_passes = true;
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
    };
    const auto end = [&] {
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
#endif
        ctx->bind_group_cache.end_graph();
        ctx->param_arena.flush(global.queue);
        const auto command = ctx->active_command_encoder.Finish();
        global.queue.Submit(1, &command);
        drain_queue(global.queue.Get());
    };

    begin();
    const uint32_t host_payload = 0x7c00u;
    // A disjoint host write and the tracked writer must preserve the proof.
    global.finite_kv.invalidate(global.queue, raw, {offsets[2], sizeof(host_payload)});
    BICORE_CHECK(commands.writes.empty());
    const auto writer = ggml_webgpu_set_rows(ctx, kv_input, idx, kv_write);
    BICORE_CHECK(writer && writer->num_kernels == 1);
    BICORE_CHECK(ctx->bind_group_cache.slots[0].bindings[4].buffer.Get() == proof->flags.Get());
    const auto finite = ggml_webgpu_flash_attn(ctx, query, key, value, mask, nullptr, dst);
    BICORE_CHECK(finite.num_kernels == 5 && commands.dispatches.size() == 6);
    const auto & ordinary_split = commands.dispatches[3];
    const auto & finite_split = commands.dispatches[4];
    BICORE_CHECK(ordinary_split.arguments && ordinary_split.arguments == finite_split.arguments);
    BICORE_CHECK(ordinary_split.argument_offset == 0 && finite_split.argument_offset == 12);
    BICORE_CHECK(ctx->bind_group_cache.slots[2].bindings[2].buffer.Get() == proof->flags.Get());
    const auto & read_bindings = ctx->bind_group_cache.slots[4].bindings;
    BICORE_CHECK(read_bindings[7].buffer.Get() == proof->flags.Get());
    BICORE_CHECK(std::none_of(read_bindings.begin(), read_bindings.end(),
                              [&](const auto & entry) { return entry.buffer.Get() == finite_split.arguments; }));
    end();

    const auto op = ggml_webgpu_flash_attn_prepare(ctx, query, key, value, mask, nullptr, dst);
    bool optional_created = false;
    const auto baseline = ctx->shader_lib->get_finite_kv_attention_pipeline(op.shader_lib_ctx, false, optional_created);
    BICORE_CHECK(!optional_created && baseline.pipeline);
    const auto finite_id = baseline.pipeline.Get()->id;
    // Keep the independent lane-local finite variant covered below its larger
    // private-output successor's shared-memory requirement.
    const auto full_shared = limits.maxComputeWorkgroupStorageSize;
    limits.maxComputeWorkgroupStorageSize = 25871;
    const auto encode_finite = [&](std::string_view vendor, float scale, uint32_t upper_bound) {
        global.vendor = vendor;
        ggml_set_op_params_f32(dst, 0, scale);
        ggml_set_op_params_i32(dst, 4, upper_bound);
        begin();
        const auto encoded = ggml_webgpu_flash_attn(ctx, query, key, value, mask, nullptr, dst);
        BICORE_CHECK(encoded.num_kernels == 5 && commands.dispatches.size() == 5);
        const auto & dispatch = commands.dispatches[3];
        BICORE_CHECK(dispatch.arguments && dispatch.argument_offset == 12);
        const auto & bindings = ctx->bind_group_cache.slots[3].bindings;
        BICORE_CHECK(bindings[7].buffer.Get() == proof->flags.Get());
        BICORE_CHECK(commands.maps == 0 && commands.queue_waits == 0);
        std::vector<std::tuple<WGPUBuffer, uint64_t, uint64_t>> storage;
        for (const auto & binding : bindings) {
            storage.emplace_back(binding.buffer.Get(), binding.offset, binding.size);
        }
        const auto result = std::make_pair(dispatch.pipeline, std::move(storage));
        end();
        return result;
    };
    const auto [old_id, old_bindings] = encode_finite("intel", 0.0625f, visible);
    BICORE_CHECK(old_id == finite_id);
    const auto [reuse_id, reuse_bindings] = encode_finite("apple", 0.0625f, visible);
    BICORE_CHECK(reuse_id != finite_id && reuse_bindings == old_bindings);
    const auto misses_before = std::tuple{created, pushes, waits};
    BICORE_CHECK(encode_finite("apple", 0.0625f, visible).first == reuse_id);
    BICORE_CHECK(encode_finite("apple", std::nextafter(0.0625f, 1.0f), visible).first == finite_id);
    BICORE_CHECK(encode_finite("apple", 0.0625f, visible + 1).first == finite_id);
    BICORE_CHECK(encode_finite("intel", 0.0625f, visible).first == finite_id);
    BICORE_CHECK((std::tuple{created, pushes, waits} == misses_before));

    auto rejected = recording_context();
    inject = WGPUErrorType_Validation;
    const auto rejected_first =
        rejected->shader_lib->get_finite_kv_attention_pipeline(op.shader_lib_ctx, true, optional_created);
    BICORE_CHECK(optional_created && !rejected_first.pipeline);
    const auto rejected_next =
        rejected->shader_lib->get_finite_kv_attention_pipeline(op.shader_lib_ctx, true, optional_created);
    BICORE_CHECK(optional_created && rejected_next.pipeline);
    const auto misses_after_rejection = std::tuple{created, pushes, waits};
    const auto rejected_regular =
        rejected->shader_lib->get_finite_kv_attention_pipeline(op.shader_lib_ctx, false, optional_created);
    BICORE_CHECK(!optional_created && rejected_next.pipeline.Get() == rejected_regular.pipeline.Get());
    const auto rejected_retry =
        rejected->shader_lib->get_finite_kv_attention_pipeline(op.shader_lib_ctx, true, optional_created);
    BICORE_CHECK(!optional_created && rejected_next.pipeline.Get() == rejected_retry.pipeline.Get());
    BICORE_CHECK((std::tuple{created, pushes, waits} == misses_after_rejection));

    const auto reused = ctx->shader_lib->get_finite_kv_attention_pipeline(op.shader_lib_ctx, true, optional_created);
    BICORE_CHECK(!optional_created && reused.pipeline.Get()->id == reuse_id);
    std::ofstream(output / "qsa-finite-mask-baseline.wgsl") << baseline.pipeline.Get()->code;
    std::ofstream(output / "qsa-finite-mask-reuse.wgsl") << reused.pipeline.Get()->code;
    limits.maxComputeWorkgroupStorageSize = full_shared;
    ggml_set_op_params_f32(dst, 0, 0.0625f);
    ggml_set_op_params_i32(dst, 4, visible);
    global.vendor = "apple";

    auto admission = op;
    BICORE_CHECK(ggml_webgpu_finite_kv_private_output_eligible(ctx, admission, visible));
    for (const auto [rows, expected] : std::array<std::pair<int64_t, bool>, 8>{{
             {16352, false},
             {16383, false},
             {16384, true},
             {16385, false},
             {16416, true},
             {17664, true},
             {32768, true},
             {32769, false},
         }}) {
        const auto saved = key->ne[1];
        key->ne[1] = rows;
        BICORE_CHECK(ggml_webgpu_finite_kv_private_output_eligible(ctx, admission, visible) == expected);
        key->ne[1] = saved;
    }
    for (const auto * vendor : {"intel", "qualcomm", ""}) {
        global.vendor = vendor;
        BICORE_CHECK(!ggml_webgpu_finite_kv_private_output_eligible(ctx, admission, visible));
    }
    global.vendor = "apple";
    admission.shader_lib_ctx.max_subgroup_size = 64;
    BICORE_CHECK(!ggml_webgpu_finite_kv_private_output_eligible(ctx, admission, visible));
    admission = op;
    admission.shader_lib_ctx.min_subgroup_size = 16;
    BICORE_CHECK(!ggml_webgpu_finite_kv_private_output_eligible(ctx, admission, visible));
    admission = op;
    admission.scale_word++;
    BICORE_CHECK(!ggml_webgpu_finite_kv_private_output_eligible(ctx, admission, visible));
    BICORE_CHECK(!ggml_webgpu_finite_kv_private_output_eligible(ctx, op, 0));
    BICORE_CHECK(!ggml_webgpu_finite_kv_private_output_eligible(ctx, op, visible + 1));
    for (auto * capability : {&limits.maxComputeInvocationsPerWorkgroup, &limits.maxComputeWorkgroupSizeX,
                              &limits.maxComputeWorkgroupStorageSize, &limits.maxStorageBuffersPerShaderStage,
                              &limits.maxBindingsPerBindGroup}) {
        const auto saved = *capability;
        *capability = capability == &limits.maxComputeWorkgroupStorageSize    ? 25871
                      : capability == &limits.maxStorageBuffersPerShaderStage ? 7
                      : capability == &limits.maxBindingsPerBindGroup         ? 8
                                                                              : 255;
        BICORE_CHECK(!ggml_webgpu_finite_kv_private_output_eligible(ctx, op, visible));
        *capability = saved;
    }

    // Exercise real views and a mask of the newly admitted size. The other
    // cases retain 17,664 rows so visible+1 still tests the finite split.
    auto * short_key_view = ggml_view_3d(meta.get(), key_cache, 256, 2, private_min_keys, 512, 1024, 0);
    auto * short_value_view = ggml_view_3d(meta.get(), value_cache, 256, 2, private_min_keys, 512, 1024, 0);
    auto * short_key = ggml_permute(meta.get(), short_key_view, 0, 2, 1, 3);
    auto * short_value = ggml_permute(meta.get(), short_value_view, 0, 2, 1, 3);
    auto * short_mask = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F16, private_min_keys, 1);
    auto * short_dst = ggml_flash_attn_ext(meta.get(), query, short_key, short_value, short_mask, 0.0625f, 0.0f, 0.0f);
    ggml_set_op_params_i32(short_dst, 4, visible);
    short_mask->buffer = mask->buffer;
    short_mask->data = mask->data;
    short_dst->buffer = dst->buffer;
    short_dst->data = dst->data;
    for (auto * view : {short_key_view, short_value_view, short_key, short_value}) {
        BICORE_CHECK(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
    }

    begin();
    bool private_cold = false;
    BICORE_CHECK(
        ggml_webgpu_flash_attn(ctx, query, short_key, short_value, short_mask, nullptr, short_dst, &private_cold)
            .num_kernels == 5);
    BICORE_CHECK(private_cold && commands.dispatches.size() == 5);
    const auto private_pipeline = ctx->bind_group_cache.slots[2].pipeline;
    const auto private_args = ctx->finite_kv_private_select->pipeline.args;
    const auto replay_args = ctx->finite_kv_private_select->pipeline.replay_args;
    BICORE_CHECK(private_pipeline.Get()->name == "flash_attn_vec_finite_kv_private_o_sg32");
    BICORE_CHECK(private_args.GetSize() == 24 && replay_args.GetSize() == 12 &&
                 private_args.Get() != replay_args.Get());
    BICORE_CHECK(commands.dispatches[2].arguments == private_args.Get() &&
                 commands.dispatches[2].argument_offset == 12);
    BICORE_CHECK(commands.dispatches[3].arguments == replay_args.Get() && commands.dispatches[3].argument_offset == 0);
    BICORE_CHECK(ctx->bind_group_cache.slots[1].bindings[3].buffer.Get() == replay_args.Get());
    BICORE_CHECK(ctx->bind_group_cache.slots[2].bindings[7].buffer.Get() == replay_args.Get());
    BICORE_CHECK(std::none_of(ctx->bind_group_cache.slots[2].bindings.begin(),
                              ctx->bind_group_cache.slots[2].bindings.end(),
                              [&](const auto & binding) { return binding.buffer.Get() == private_args.Get(); }));
    end();
    std::ofstream(output / "qsa-finite-private-output.wgsl") << private_pipeline.Get()->code;
    std::ofstream(output / "qsa-finite-private-stock.wgsl") << ctx->bind_group_cache.slots[3].pipeline.Get()->code;
    std::ofstream(output / "qsa-finite-private-reduce.wgsl") << ctx->bind_group_cache.slots[4].pipeline.Get()->code;
    std::ofstream(output / "qsa-finite-private-select.wgsl")
        << ctx->finite_kv_private_select->pipeline.choose.pipeline.Get()->code;

    const auto private_misses = std::tuple{created, pushes, waits};
    begin();
    for (int i = 0; i < 2; ++i) {
        bool cold = false;
        BICORE_CHECK(ggml_webgpu_flash_attn(ctx, query, key, value, mask, nullptr, dst, &cold).num_kernels == 5 &&
                     !cold);
    }
    BICORE_CHECK(commands.dispatches.size() == 10 && commands.maps == 0 && commands.queue_waits == 0);
    BICORE_CHECK((std::tuple{created, pushes, waits} == private_misses));
    unsigned choices = 0;
    const auto choose_private = [&](const WGPUBindGroupImpl & group) {
        if (group.bindings.size() != 5 || group.bindings[1].buffer != private_args.Get()) {
            return;
        }
        // Simulate first an admitted launch, then a GPU request for complete
        // stock replay; the real topology guard is exercised by Dawn.
        const std::array<uint32_t, 6> launch{0, 1, 1, 64, 1, 1};
        const std::array<uint32_t, 3> replay{choices++ == 0 ? 0u : 64u, 1, 1};
        std::memcpy(private_args.Get()->bytes.data(), launch.data(), sizeof(launch));
        std::memcpy(replay_args.Get()->bytes.data(), replay.data(), sizeof(replay));
    };
    commands.on_direct_dispatch = choose_private;
    end();
    commands.on_direct_dispatch = {};
    const std::vector<std::array<uint32_t, 3>> private_grids{{64, 1, 1}, {0, 1, 1}, {64, 1, 1}, {64, 1, 1}};
    BICORE_CHECK(choices == 2 && commands.indirect_grids == private_grids);

#ifdef GGML_WEBGPU_QWEN4_T1_PLAN
    const webgpu_qwen4_t1::epoch capture_epoch{};
    begin();
    select_t1_recording(*ctx, &ctx->qwen4_t1.emplace(capture_epoch));
    BICORE_CHECK(ggml_webgpu_flash_attn(ctx, query, key, value, mask, nullptr, dst).num_kernels == 5);
    BICORE_CHECK(ctx->qwen4_t1->is_recording());
    const auto & parameter_arena = ctx->param_arena;
    ctx->qwen4_t1->close_batch(parameter_arena.upload_data.data(),
                               parameter_arena.slot_stride * parameter_arena.next_slot, parameter_arena.next_slot);
    ctx->qwen4_t1->finish(capture_epoch, false);
    select_t1_recording(*ctx, nullptr);
    BICORE_CHECK(ctx->qwen4_t1->is_ready());
    // Record with stock suppressed, then let the GPU request stock on replay.
    choices = 0;
    commands.on_direct_dispatch = choose_private;
    end();
    BICORE_CHECK((choices == 1 && commands.indirect_grids == std::vector{private_grids[0], private_grids[1]}));
    const auto recorded = commands.dispatches;
    commands = {};
    commands.validate_storage_usage = true;
    commands.on_direct_dispatch = choose_private;
    BICORE_CHECK(ctx->qwen4_t1->execute(
        ctx.get(), global.device, global.queue, ctx->param_arena.buffer, [] {},
        [&](const auto & command) { global.queue.Submit(1, &command); }));
    drain_queue(global.queue.Get());
    commands.on_direct_dispatch = {};
    BICORE_CHECK((choices == 2 && commands.indirect_grids == std::vector{private_grids[2], private_grids[3]}));
    BICORE_CHECK(commands.dispatches.size() == 5 && commands.dispatches.size() == recorded.size());
    for (size_t i = 0; i < recorded.size(); ++i) {
        const auto & before = recorded[i];
        const auto & after = commands.dispatches[i];
        BICORE_CHECK(before.pipeline == after.pipeline && before.group == after.group);
        BICORE_CHECK(before.x == after.x && before.y == after.y && before.z == after.z);
        BICORE_CHECK(before.arguments == after.arguments && before.argument_offset == after.argument_offset);
    }
    BICORE_CHECK(commands.dispatches[2].arguments == private_args.Get() &&
                 commands.dispatches[2].argument_offset == 12);
    BICORE_CHECK(commands.dispatches[3].arguments == replay_args.Get() && commands.dispatches[3].argument_offset == 0);
    ctx->qwen4_t1.reset();
#endif

    // A rejected replay allocation must retain the already working finite
    // pipeline, and rejection stays memoized after the fault is removed.
    ctx->finite_kv_private_select.reset();
    resources.buffer_error = [](uint64_t bytes) {
        return bytes == 12 ? WGPUErrorType_OutOfMemory : WGPUErrorType_NoError;
    };
    BICORE_CHECK(encode_finite("apple", 0.0625f, visible).first == reuse_id);
    resources.buffer_error = {};
    const auto rejected_private_misses = std::tuple{created, pushes, waits};
    BICORE_CHECK(encode_finite("apple", 0.0625f, visible).first == reuse_id);
    BICORE_CHECK((std::tuple{created, pushes, waits} == rejected_private_misses));

    // Restore GPU bits from the prefix without reviving a host-poisoned proof.
    const auto epoch = global.optional_device->generation;
    webgpu_finite_kv::checkpoint_copy save, same_pair;
    BICORE_CHECK(global.finite_kv.checkpoint_for_row(raw, {offsets[0] + 1024, 1024}, epoch, save));
    BICORE_CHECK(global.finite_kv.checkpoint_for_row(raw, {offsets[1], 1024}, epoch, same_pair));
    BICORE_CHECK(save.backing == raw && save.state.flags.Get() == proof->flags.Get() &&
                 same_pair.state.flags.Get() == save.state.flags.Get() && same_pair.state.word == save.state.word);
    BICORE_CHECK(!global.finite_kv.checkpoint_for_row(raw, {ggml_nbytes(key_cache) - 4, 8}, epoch, same_pair));

    wgpu::Buffer backup;
    constexpr wgpu::BufferUsage copy_usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
    ggml_webgpu_create_buffer(global.device, backup, 8, copy_usage, "finite KV undo");
    BICORE_CHECK((proof->flags.GetUsage() & copy_usage) == copy_usage);
    save.undo_offset = 4;
    const uint32_t previous_bits = 2, trial_bits = 3;
    global.queue.WriteBuffer(proof->flags, 0, &previous_bits, sizeof(previous_bits));
    auto checkpoint = global.device.CreateCommandEncoder();
    checkpoint.CopyBufferToBuffer(proof->flags, 0, backup, save.undo_offset, sizeof(uint32_t));
    auto checkpoint_commands = checkpoint.Finish();
    global.queue.Submit(1, &checkpoint_commands);
    global.queue.WriteBuffer(proof->flags, 0, &trial_bits, sizeof(trial_bits));

    const auto restore_flag = [&](const auto & saved) {
        const auto encoder = global.device.CreateCommandEncoder();
        const bool restored = global.finite_kv.restore_checkpoint({&saved, 1}, backup, encoder, [&] {
            const auto buffer = encoder.Finish();
            global.queue.Submit(1, &buffer);
            return true;
        });
        drain_queue(global.queue.Get());
        return restored;
    };
    auto stale = save;
    ++stale.generation;
    BICORE_CHECK(!restore_flag(stale) && proof->flags.Get()->bytes[0] == trial_bits);
    BICORE_CHECK(restore_flag(save) && proof->flags.Get()->bytes[0] == previous_bits);

    begin();
    // A raw restoration writes the sticky poison ahead of the payload.
    ggml_backend_webgpu_buffer_set_tensor(&arena, key_cache, &host_payload, 4, sizeof(host_payload));
    BICORE_CHECK(commands.writes.size() == 2 && commands.writes[0].buffer == proof->flags.Get());
    BICORE_CHECK(commands.writes[0].bytes[0] == 3 && commands.writes[1].buffer == raw);
    const auto stock = ggml_webgpu_flash_attn(ctx, query, key, value, mask, nullptr, dst);
    BICORE_CHECK(stock.num_kernels == 3 && commands.dispatches.size() == 3);
    BICORE_CHECK(std::none_of(commands.dispatches.begin(), commands.dispatches.end(),
                              [](const auto & dispatch) { return dispatch.arguments; }));
    end();
    const auto before_restore = commands.copies;
    BICORE_CHECK(restore_flag(save) && proof->flags.Get()->bytes[0] == trial_bits && commands.copies == before_restore);
}

} // namespace qsa_finite_kv_cases
