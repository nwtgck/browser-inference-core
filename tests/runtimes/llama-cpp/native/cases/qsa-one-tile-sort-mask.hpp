#pragma once

namespace qsa_one_tile_sort_mask_cases {

enum class Test { admitted, other_vendor, lower_workgroup, low_shared, output, additional_reader,
                  callback_slice, unaligned, overlap, reject_pipeline, cold_reader, unmeasured };

static void verify(uint32_t cells, uint32_t pools, Test test, const std::filesystem::path & output) {
    const bool selected = test == Test::admitted;
    constexpr std::string_view label = "qsa_sort_mask_f16_one_tile";
    auto ctx = recording_context();
    ctx->global_ctx->vendor = test == Test::other_vendor ? "intel" : "apple";
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 2 * 1024 * 1024;
    limits.minStorageBufferOffsetAlignment = limits.minUniformBufferOffsetAlignment = 256;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX =
        test == Test::lower_workgroup ? 512 : 1024;
    limits.maxComputeWorkgroupStorageSize = test == Test::low_shared ? 8703 : 8704;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxStorageBuffersPerShaderStage = 6;
    limits.maxBindingsPerBindGroup = 7;
    limits.maxUniformBuffersPerShaderStage = 1;
    limits.maxUniformBufferBindingSize = WEBGPU_PARAMS_BUF_SIZE_BYTES;
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES,
                           WEBGPU_DEFAULT_COMMAND_SUBMIT_BATCH_SIZE, 256);

    const std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    auto * scores = ggml_new_tensor_2d(mem.get(), GGML_TYPE_F32, pools, 1);
    auto * order = ggml_top_k(mem.get(), scores, 512);
    auto * source = ggml_new_tensor_1d(mem.get(), GGML_TYPE_F16, cells);
    auto * blocks = ggml_new_tensor_2d(mem.get(), GGML_TYPE_I32, 4, pools);
    auto * tails = ggml_new_tensor_2d(mem.get(), GGML_TYPE_I32, 3, 1);
    auto * mask = ggml_top_k_mask(mem.get(), source, order, scores, blocks, tails);
    order->op_params[1] = webgpu_qsa_radix_topk::marker;
    order->op_params[2] = 1;
    mask->op_params[0] = 1;
    if (test == Test::output) {
        ggml_set_output(order);
    }
    auto * full = ggml_new_graph_custom(mem.get(), 32, false);
    ggml_build_forward_expand(full, mask);
    BICORE_CHECK(full->n_nodes == 2 && full->nodes[0] == order && full->nodes[1] == mask);
    if (test == Test::additional_reader) {
        ggml_build_forward_expand(full, ggml_dup(mem.get(), order));
    }
    ggml_tensor * late_reader = nullptr;
    if (test == Test::cold_reader) {
        late_reader = ggml_dup(mem.get(), ggml_new_tensor_1d(mem.get(), GGML_TYPE_I32, 512));
        ggml_build_forward_expand(full, late_reader);
        on_wait_once = [&] { late_reader->src[0] = order; };
    }

    ggml_backend_webgpu_device_context dev_ctx{ctx->global_ctx, "QSA", "one-tile sort-mask"};
    ggml_backend_device device{};
    device.context = &dev_ctx;
    ggml_backend_buffer_type type{};
    type.device = &device;
    type.iface.get_alloc_size = ggml_backend_webgpu_buffer_type_get_alloc_size;
    ggml_backend_webgpu_buffer_context storage{wgpu::Buffer::Acquire(new WGPUBufferImpl), "QSA", ctx->global_ctx};
    ggml_backend_buffer owner{};
    owner.context = &storage;
    owner.buft = &type;
    owner.iface.get_base = ggml_backend_webgpu_buffer_get_base;
    size_t offset = 256;
    const auto base = reinterpret_cast<uintptr_t>(webgpu_ptr_base);
    for (auto * tensor : {scores, order, source, blocks, tails, mask}) {
        tensor->data = reinterpret_cast<void *>(base + offset);
        tensor->buffer = &owner;
        offset += GGML_PAD(ggml_backend_buffer_get_alloc_size(&owner, tensor) + 16, 256);
    }
    owner.size = offset;
    storage.buffer.Get()->logical_size = owner.size;
    storage.buffer.Get()->usage = WGPUBufferUsage_Storage;
    if (test == Test::unaligned) {
        tails->data = static_cast<char *>(tails->data) + 4;
    }
    if (test == Test::overlap) {
        mask->data = source->data;
    }
    auto graph = ggml_graph_view(full, 0, test == Test::callback_slice ? 1 : 2);

    unsigned attempts = 0;
    resources.before_compute_pipeline_create = [&](const std::string & name) {
        if (name == label) {
            ++attempts;
            if (test == Test::reject_pipeline) {
                inject = WGPUErrorType_Validation;
            }
        }
    };
    const auto encode = [&]() {
        commands = {};
        ctx->bind_group_cache.begin_graph(0);
        ctx->param_arena.next_slot = 0;
        webgpu_fusion_view_sources views(graph);
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        int consumed = 1;
        const auto result = ggml_webgpu_encode(ctx, &graph, 0, views, consumed);
        if (test == Test::reject_pipeline) {
            int next = 1;
            const auto fallback = ggml_webgpu_encode(ctx, &graph, 1, views, next);
            BICORE_CHECK(fallback && next == 1 && fallback->num_kernels == 2);
        }
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
#endif
        ctx->bind_group_cache.end_graph();
        BICORE_CHECK(result && consumed == (selected ? 2 : 1));
        const auto & slots = ctx->bind_group_cache.slots;
        BICORE_CHECK(!slots.empty() && (slots.front().pipeline.Get()->name == label) == selected);
        ctx->param_arena.flush(ctx->global_ctx->queue);
        const auto command = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &command);
        drain_queue(ctx->global_ctx->queue.Get());
        if (selected) {
            const auto & slot = slots.front();
            BICORE_CHECK(result->num_kernels == 1 && slot.bindings.size() == 6 && commands.dispatches.size() == 1);
            BICORE_CHECK(commands.dispatches[0].x == 1 && commands.dispatches[0].y == 1 && !commands.dispatches[0].arguments);
            const std::array expected{scores, blocks, tails, source, mask};
            for (size_t i = 0; i < expected.size(); ++i) {
                const auto & entry = slot.bindings[i];
                BICORE_CHECK(entry.binding_index == i && entry.buffer.Get() == storage.buffer.Get() &&
                             entry.offset == ggml_webgpu_tensor_offset(expected[i]) &&
                             entry.size == ggml_nbytes(expected[i]));
            }
            const auto & uniform = slot.bindings.back();
            const std::array params{pools, cells};
            BICORE_CHECK(std::memcmp(uniform.buffer.Get()->bytes.data() + uniform.offset, params.data(), sizeof(params)) == 0);
            if (!output.empty()) {
                BICORE_CHECK(bool(std::ofstream(output / (std::string(label) + ".wgsl")) << slot.pipeline.Get()->code));
            }
        } else {
            BICORE_CHECK(slots.front().pipeline.Get()->name.starts_with("argsort_order1"));
        }
        if (test == Test::reject_pipeline) {
            BICORE_CHECK(commands.dispatches.size() == 3 && slots[1].pipeline.Get()->name == "qsa_ranked_fill_f16" &&
                         slots[2].pipeline.Get()->name == "qsa_ranked_scatter_f16");
        }
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.timestamp_pairs.size() == commands.dispatches.size());
#endif
    };
    encode();
    if (selected || test == Test::reject_pipeline) {
        encode(); // Successful and failed cold selection stay cached.
    }
    resources.before_compute_pipeline_create = {};
    BICORE_CHECK(!on_wait_once && attempts == unsigned(selected || test == Test::reject_pipeline || test == Test::cold_reader));
}

static void all(const std::filesystem::path & output) {
    for (const auto [cells, pools] : std::array{std::pair{2048u, 576u}, std::pair{3072u, 832u},
                                                std::pair{3840u, 960u}, std::pair{4096u, 1024u}}) {
        verify(cells, pools, Test::admitted, output);
    }
    for (const auto test : {Test::other_vendor, Test::lower_workgroup, Test::low_shared, Test::output,
                           Test::additional_reader, Test::callback_slice, Test::unaligned, Test::overlap,
                           Test::reject_pipeline, Test::cold_reader}) {
        verify(2048, 576, test, {});
    }
    verify(2304, 576, Test::unmeasured, {});
}

} // namespace qsa_one_tile_sort_mask_cases
