#pragma once

namespace indexed_q8_occupancy_profile_cases {

enum class scenario {
    positive,
    variable_subgroups,
    short_arena,
    short_queries,
    storage_limit,
    rejected_factory,
    cold_shape,
    late_start,
    production,
    other_vendor,
    adjacent_ranges,
    overlapping_ranges,
};

static void run(scenario test) {
    auto ctx = recording_context();
    auto & caps = ctx->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = caps.supports_dot_product = true;
    caps.min_subgroup_size = test == scenario::variable_subgroups ? 8 : 32;
    caps.max_subgroup_size = caps.subgroup_size = 32;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 1024;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxStorageBufferBindingSize = limits.maxBufferSize = UINT32_MAX - 3u;
    limits.maxStorageBuffersPerShaderStage = test == scenario::storage_limit ? 4 : 10;
    limits.maxBindingsPerBindGroup = 1000;
    limits.maxUniformBuffersPerShaderStage = 12;
    limits.maxUniformBufferBindingSize = 65536;
    limits.minStorageBufferOffsetAlignment = limits.minUniformBufferOffsetAlignment = 256;
    ctx->global_ctx->vendor = test == scenario::other_vendor ? "other" : "apple";
    const bool shared_buffer = test == scenario::adjacent_ranges || test == scenario::overlapping_ranges;
    ctx->batch_compute_passes = shared_buffer || test == scenario::production || test == scenario::other_vendor;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, 256, 64 + ggml_webgpu_param_slot_safety_margin(limits), 256);
    ggml_webgpu_create_buffer(ctx->global_ctx->device, ctx->profile_timestamp_host_buf,
                              webgpu_profile_distributions::host_bytes,
                              wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, "profile_host");

    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ggml_init({65536, nullptr, true}), &ggml_free);
    auto * w = ggml_new_tensor_3d(tensors.get(), GGML_TYPE_Q8_0, 512, 2048, 256);
    auto * x = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, 512, 8);
    auto * ids = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_I32, 8);
    auto * dst = ggml_mul_mat_id(tensors.get(), w, x, ids);
    auto * graph = ggml_new_graph_custom(tensors.get(), 32, false);
    ggml_build_forward_expand(graph, dst);
    ggml_backend_webgpu_device_context dc{};
    dc.webgpu_global_ctx = ctx->global_ctx;
    ggml_backend_device device{};
    device.context = &dc;
    ggml_backend_buffer_type bt{};
    bt.device = &device;
    const std::array operands{w, x, ids, dst};
    std::array<ggml_backend_buffer, 4> wrappers{};
    std::vector<ggml_backend_webgpu_buffer_context> backing;
    backing.reserve(4);
    for (size_t i = 0; i < operands.size(); ++i) {
        wrappers[i].size = ggml_backend_webgpu_buffer_type_get_alloc_size(&bt, operands[i]);
        auto buffer = wgpu::Buffer::Acquire(new WGPUBufferImpl);
        buffer.Get()->logical_size = wrappers[i].size;
        backing.emplace_back(std::move(buffer), "metadata only", ctx->global_ctx);
        wrappers[i].context = &backing.back();
        operands[i]->buffer = &wrappers[i];
        operands[i]->data = webgpu_ptr_base;
    }
    if (shared_buffer) {
        // Different ggml wrappers may name the same hardware buffer. Check
        // exactly adjacent binding spans as well as a one-alignment overlap.
        const auto output_bytes = ggml_nbytes(dst);
        backing[3].buffer.Get()->logical_size = output_bytes + wrappers[2].size;
        backing[2].buffer = backing[3].buffer;
        const auto offset = output_bytes - (test == scenario::overlapping_ranges ? 256 : 0);
        ids->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offset);
    }
    commands = {};
    if (test == scenario::rejected_factory)
        inject = WGPUErrorType_Validation;
    if (test == scenario::cold_shape)
        on_wait_once = [&] { x->ne[1] = 1; };
    webgpu_indexed_q8_profile::prepare(ctx, *graph);
    BICORE_CHECK(!on_wait_once);
    if (test == scenario::short_arena)
        ctx->param_arena.next_slot = ctx->param_arena.slot_count - 17;
    if (test == scenario::late_start)
        ctx->param_arena.next_slot = 63;
    if (test == scenario::short_queries)
        ctx->profile_timestamp_query_count = WEBGPU_MAX_PROFILE_QUERY_COUNT - 25;
    std::vector<std::vector<WGPUBindGroupEntry>> dispatch_bindings;
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) { dispatch_bindings.push_back(group.bindings); };
    ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
    const auto encoded = ggml_webgpu_mul_mat_id(ctx, w, x, ids, dst);
    ctx->param_arena.flush(ctx->global_ctx->queue);
    const auto buffer = ctx->active_command_encoder.Finish();
    ctx->global_ctx->queue.Submit(1, &buffer);
    drain_queue(ctx->global_ctx->queue.Get());
    commands.on_direct_dispatch = {};
    const bool positive = test == scenario::positive || test == scenario::late_start;
    BICORE_CHECK(commands.maps == 0 && commands.queue_waits == 0 && commands.submissions == 1);
    if (positive) {
        BICORE_CHECK(ctx->profile_indexed_q8.ready && ctx->profile_indexed_q8.pending);
        BICORE_CHECK(commands.passes == 18 && encoded.num_kernels == 18);
        BICORE_CHECK(commands.dispatches.size() == 200 && commands.timestamp_pairs.size() == 13);
        BICORE_CHECK(ctx->profile_timestamp_query_count == 26 &&
                     ctx->param_arena.next_slot == (test == scenario::late_start ? 81 : 18));
        BICORE_CHECK(commands.copies == 1 && encoded.pipeline_names.size() == 13);
        BICORE_CHECK(dispatch_bindings.size() == commands.dispatches.size());
        ggml_webgpu_shader_lib_context shader{};
        shader.src0 = w;
        shader.src1 = x;
        shader.src2 = ids;
        shader.dst = dst;
        shader.supports_subgroups = shader.supports_dot_product = true;
        shader.min_subgroup_size = shader.max_subgroup_size = 32;
        shader.max_wg_size = 1024;
        const auto & a = ctx->shader_lib->get_mul_mat_id_vec_pipeline(shader, false);
        const auto & profile = ctx->profile_indexed_q8;
        const std::array matrix_pipelines{a.pipeline.Get()->id, profile.pipelines[0].pipeline.Get()->id};
        BICORE_CHECK(matrix_pipelines[0] != matrix_pipelines[1]);
        const std::array matrix_scratch{profile.buffers[0].Get(), profile.buffers[1].Get()};
        const auto topology_scratch = profile.buffers[2].Get();
        const auto receipt = profile.buffers[3].Get();
        const std::array live{ggml_webgpu_tensor_buf(w).Get(), ggml_webgpu_tensor_buf(x).Get(),
                              ggml_webgpu_tensor_buf(ids).Get(), ggml_webgpu_tensor_buf(dst).Get()};

        size_t dispatch_index = 0;
        const auto check_dispatch = [&](unsigned pipeline, uint32_t groups) -> const auto & {
            const auto & dispatch = commands.dispatches.at(dispatch_index);
            BICORE_CHECK(dispatch.pipeline == pipeline && dispatch.x == groups && dispatch.y == 1 && dispatch.z == 1);
            return dispatch_bindings.at(dispatch_index++);
        };
        const auto check_projection = [&](const auto & bindings, WGPUBuffer destination) {
            for (size_t i = 0; i < 3; ++i) {
                BICORE_CHECK(bindings.at(i).buffer == live[i]);
            }
            BICORE_CHECK(bindings.at(3).buffer == destination && bindings[3].offset == 0);
        };
        const auto check_variant = [&](bool b, unsigned repetitions) {
            for (unsigned i = 0; i < repetitions; ++i) {
                const auto & bindings = check_dispatch(matrix_pipelines[b], b ? 2048 : 4096);
                BICORE_CHECK(bindings.size() == 5);
                check_projection(bindings, matrix_scratch[b]);
            }
        };
        check_variant(false, 2);
        check_variant(true, 2);
        // Match the profiling labels to the pipelines and scratch outputs that actually ran.
        constexpr std::array orders{std::pair{"aa", "AAAA"}, std::pair{"abba", "ABBA"}, std::pair{"baab", "BAAB"}};
        uint32_t interval = 0;
        for (const auto & [name, variants] : orders) {
            for (unsigned slot = 0; slot < 4; ++slot, ++interval) {
                const bool b = variants[slot] == 'B';
                const auto label = std::string("profile_indexed_q8_v1_0_") + name + std::to_string(slot) +
                                   (b ? "_r8wg64_x16" : "_r4wg256_x16");
                BICORE_CHECK(commands.pass_labels.at(2 + interval) == label &&
                             encoded.pipeline_names.at(interval) == label);
                BICORE_CHECK(commands.timestamp_pairs.at(interval) == std::make_pair(2 * interval, 2 * interval + 1));
                check_variant(b, 16);
            }
        }
        for (size_t i = 1; i <= 2; ++i) {
            const auto & topology = check_dispatch(profile.pipelines[i].pipeline.Get()->id, 1);
            BICORE_CHECK(topology.size() == 6 && topology[4].buffer == receipt);
            check_projection(topology, topology_scratch);
        }
        const auto & compare = check_dispatch(profile.pipelines[3].pipeline.Get()->id, 1);
        BICORE_CHECK(compare.size() == 4 && compare[0].buffer == matrix_scratch[0] &&
                     compare[1].buffer == matrix_scratch[1] && compare[2].buffer == receipt);
        const auto & last = check_dispatch(matrix_pipelines[0], 4096);
        BICORE_CHECK(last.size() == 5 && dispatch_index == commands.dispatches.size());
        check_projection(last, live[3]);
        BICORE_CHECK(std::count_if(dispatch_bindings.begin(), dispatch_bindings.end(), [&](const auto & bindings) {
                         return bindings.size() >= 5 && bindings[3].buffer == live[3];
                     }) == 1);
        std::array<uint64_t, 26> times{};
        for (size_t i = 0; i < times.size(); i += 2) {
            times[i] = i * 3000000u;
            times[i + 1] = times[i] + 2100000;
        }
        webgpu_indexed_q8_profile::settle(ctx->profile_indexed_q8, times.data(), times.size());
        BICORE_CHECK(ctx->profile_indexed_q8.finished && !ctx->profile_indexed_q8.pending);
    } else {
        BICORE_CHECK(commands.passes == 1 && encoded.num_kernels == 1 && commands.dispatches.size() == 1);
        const uint32_t expected_groups =
            test == scenario::production || test == scenario::adjacent_ranges ? 2048 : 4096;
        BICORE_CHECK(commands.dispatches.front().x == expected_groups && commands.copies == 0);
        if (ctx->batch_compute_passes) {
            BICORE_CHECK(!ctx->profile_indexed_q8.ready && !ctx->profile_indexed_q8.pending);
        }
    }
}

static void all() {
    for (const auto test :
         {scenario::positive, scenario::variable_subgroups, scenario::short_arena, scenario::short_queries,
          scenario::storage_limit, scenario::rejected_factory, scenario::cold_shape, scenario::late_start,
          scenario::production, scenario::other_vendor, scenario::adjacent_ranges, scenario::overlapping_ranges}) {
        run(test);
    }
}

} // namespace indexed_q8_occupancy_profile_cases
