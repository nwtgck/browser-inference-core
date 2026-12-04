#pragma once

namespace profile_distribution_cases {

static void indexed_q4() {
    auto ctx = recording_context();
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 256 * 1024 * 1024;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupStorageSize = 16384;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({16 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(memory));
    auto * a = ggml_new_tensor_3d(memory.get(), GGML_TYPE_Q4_K, 2048, 512, 256);
    auto * x = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, 2048, 1, 128);
    auto * ids = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, 8, 128);
    auto * dst = ggml_mul_mat_id(memory.get(), a, x, ids);
    const std::array tensors{a, x, ids, dst};
    std::array<ggml_backend_buffer, tensors.size()> buffers{};
    std::vector<ggml_backend_webgpu_buffer_context> backing;
    backing.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * raw = new WGPUBufferImpl;
        raw->usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc;
        if (tensors[i] == dst) {
            raw->bytes.resize(ggml_nbytes(dst) + 16 * 1024);
        } else {
            raw->logical_size = ggml_nbytes(tensors[i]);
        }
        backing.emplace_back(wgpu::Buffer::Acquire(raw), "Distribution inputs", ctx->global_ctx);
        buffers[i].context = &backing.back();
        buffers[i].size = raw->logical_size ? raw->logical_size : raw->bytes.size();
        tensors[i]->buffer = &buffers[i];
        tensors[i]->data = reinterpret_cast<void *>(webgpu_ptr_base);
    }

#ifdef GGML_WEBGPU_GPU_PROFILE
    ggml_webgpu_create_buffer(ctx->global_ctx->device, ctx->profile_timestamp_dev_buf,
                              WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES,
                              wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc, "timestamp device");
    ggml_webgpu_create_buffer(ctx->global_ctx->device, ctx->profile_timestamp_host_buf,
                              webgpu_profile_distributions::host_bytes,
                              wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, "timestamp host");
#endif

    const size_t gather_offset = ggml_nbytes(dst) + ggml_nbytes(ids);
    const size_t gather_bytes = ggml_webgpu_mul_mat_id_tiles_nbytes(dst);
    BICORE_CHECK(gather_bytes == 3364);
    const std::array<uint32_t, 7> first{2, 127, 0, 2, 255, 2, 5};
    const std::array<uint32_t, 7> second{2, 10, 0, 1, 11, 1, 7};
    unsigned gathered = 0;
    commands = {};
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
        if (group.bindings[2].offset != gather_offset) {
            return;
        }
        BICORE_CHECK(group.bindings[2].size == gather_bytes);
        const auto & data = gathered++ ? second : first;
        std::memcpy(group.bindings[2].buffer->bytes.data() + gather_offset, data.data(), sizeof(data));
    };

    ctx->bind_group_cache.begin_graph(0);
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
    const auto gate = ggml_webgpu_mul_mat_id(ctx, a, x, ids, dst);
    const auto up = ggml_webgpu_mul_mat_id(ctx, a, x, ids, dst);
#ifdef GGML_WEBGPU_GPU_PROFILE
    constexpr uint32_t kv = 16384, mask_prefix = 8;
    wgpu::Buffer mask;
    ggml_webgpu_create_buffer(ctx->global_ctx->device, mask, mask_prefix + kv * sizeof(uint16_t),
                              wgpu::BufferUsage::CopySrc, "Ranked mask");
    std::vector<uint16_t> binary_mask(kv, 0xfc00u);
    std::fill_n(binary_mask.begin(), 32, 0x8000u);
    binary_mask[35] = 0;
    std::memcpy(mask.Get()->bytes.data() + mask_prefix, binary_mask.data(), kv * sizeof(uint16_t));
    ctx->profile_distributions.capture_qsa(ctx->active_command_encoder, ctx->profile_timestamp_host_buf, mask,
                                           mask_prefix, kv, 32);
    ctx->profile_distributions.capture_qsa(ctx->active_command_encoder, ctx->profile_timestamp_host_buf, mask,
                                           mask_prefix, kv, 32);
#endif
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass.End();
    ctx->active_compute_pass = nullptr;
#endif
    ctx->bind_group_cache.end_graph();
    ctx->param_arena.flush(ctx->global_ctx->queue);
    BICORE_CHECK(gate.num_kernels == 2 && up.num_kernels == 2 && commands.maps == 0);
    const auto work = ctx->active_command_encoder.Finish();
    ctx->global_ctx->queue.Submit(1, &work);
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.copies == 2);
    std::vector<std::string> names = gate.pipeline_names;
    names.insert(names.end(), up.pipeline_names.begin(), up.pipeline_names.end());
    uint32_t in_flight = 0;
    ggml_backend_webgpu_collect_profile_results(ctx, names, in_flight);
    BICORE_CHECK(commands.maps == 1 && commands.copies == 3 && commands.submissions == 2 && commands.unmaps == 1);
    const auto & captured = ctx->profile_timestamp_host_buf.Get()->bytes;
    const size_t mask_offset = WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES + gather_bytes;
    BICORE_CHECK(commands.last_map_size == mask_offset + kv * sizeof(uint16_t));
    BICORE_CHECK(std::memcmp(captured.data() + WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES, first.data(), sizeof(first)) ==
                 0);
    BICORE_CHECK(std::memcmp(captured.data() + mask_offset, binary_mask.data(), kv * sizeof(uint16_t)) == 0);
    BICORE_CHECK(gathered == 2 && commands.executed == 4 && commands.queue_waits == 0);

    // The query arena may collect again before the end of this graph. Keep
    // the same sample owner and deduplication, but reuse the consumed tail.
    auto next_ids = *ids;
    ctx->profile_timestamp_query_count = 0;
    ctx->param_arena.reset();
    ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
    ctx->bind_group_cache.begin_graph(0);
    const auto duplicate = ggml_webgpu_mul_mat_id(ctx, a, x, ids, dst);
    BICORE_CHECK(commands.copies == 3);
    dst->src[2] = &next_ids;
    const auto next = ggml_webgpu_mul_mat_id(ctx, a, x, &next_ids, dst);
    dst->src[2] = ids;
    ctx->bind_group_cache.end_graph();
    BICORE_CHECK(commands.copies == 4 && commands.maps == 1);
    ctx->param_arena.flush(ctx->global_ctx->queue);
    const auto more_work = ctx->active_command_encoder.Finish();
    ctx->global_ctx->queue.Submit(1, &more_work);
    names = duplicate.pipeline_names;
    names.insert(names.end(), next.pipeline_names.begin(), next.pipeline_names.end());
    ggml_backend_webgpu_collect_profile_results(ctx, names, in_flight);
    ctx->profile_distributions.report_coverage();
    BICORE_CHECK(commands.maps == 2 && commands.copies == 5 && commands.submissions == 4 && commands.unmaps == 2);
    BICORE_CHECK(commands.last_map_size == WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES + gather_bytes);
    BICORE_CHECK(std::memcmp(captured.data() + WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES, second.data(), sizeof(second)) ==
                 0);
    BICORE_CHECK(gathered == 4 && commands.executed == 8 && commands.queue_waits == 0);
#else
    drain_queue(ctx->global_ctx->queue.Get());
    BICORE_CHECK(commands.copies == 0 && commands.maps == 0 && commands.submissions == 1);
    BICORE_CHECK(gathered == 2 && commands.executed == 4 && commands.queue_waits == 0);
#endif
    commands.on_direct_dispatch = {};
}

} // namespace profile_distribution_cases
