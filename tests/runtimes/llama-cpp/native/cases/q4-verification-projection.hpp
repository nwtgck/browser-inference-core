#pragma once

namespace q4_verification_projection_cases {

enum class mode { selected, rejected, moved_during_creation };

static void projection(mode test) {
    auto ctx = recording_context();
    auto & caps = ctx->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxStorageBufferBindingSize = 16 * 1024 * 1024;
    limits.maxStorageBuffersPerShaderStage = 3;
    limits.maxBindingsPerBindGroup = 4;
    limits.maxUniformBuffersPerShaderStage = 1;
    limits.maxUniformBufferBindingSize = WEBGPU_PARAMS_BUF_SIZE_BYTES;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 8,
                          limits.minStorageBufferOffsetAlignment);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({32768, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(meta));
    auto * weight = ggml_new_tensor_2d(meta.get(), GGML_TYPE_Q4_K, 4096, 2048);
    auto * input = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, 4096, 4);
    auto * dst = ggml_mul_mat(meta.get(), weight, input);
    auto * graph = ggml_new_graph_custom(meta.get(), 16, false);
    ggml_build_forward_expand(graph, dst);
    BICORE_CHECK(graph->n_nodes == 1 && graph->nodes[0] == dst);

    std::array<ggml_backend_buffer, 3> buffers{};
    std::vector<ggml_backend_webgpu_buffer_context> backing;
    backing.reserve(buffers.size());
    const std::array tensors{weight, input, dst};
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * raw = new WGPUBufferImpl;
        raw->logical_size = ggml_nbytes(tensors[i]) + 256;
        raw->usage = WGPUBufferUsage_Storage;
        backing.emplace_back(wgpu::Buffer::Acquire(raw), "Q4_K verification projection", ctx->global_ctx);
        buffers[i].size = raw->logical_size;
        buffers[i].iface.get_base = ggml_backend_webgpu_buffer_get_base;
        buffers[i].context = &backing.back();
        tensors[i]->buffer = &buffers[i];
        tensors[i]->data = webgpu_ptr_base;
    }
    const auto dispatch = [&](uint32_t groups) {
        ctx->param_arena.reset();
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
        commands = {};
        commands.validate_storage_usage = true;
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        webgpu_fusion_view_sources views(*graph);
        int consumed = 1;
        const auto encoded = ggml_webgpu_encode(ctx, graph, 0, views, consumed);
        BICORE_CHECK(encoded && encoded->num_kernels == 1 && consumed == 1);
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
#endif
        ctx->param_arena.flush(ctx->global_ctx->queue);
        const auto finished = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &finished);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(commands.dispatches.size() == 1 && commands.executed == 1);
        const auto & actual = commands.dispatches.front();
        BICORE_CHECK(actual.x == groups && actual.y == 1 && actual.z == 1);
        return actual.pipeline;
    };
    const auto stock = dispatch(512);
    webgpu_qwen4_verification::mark_projection(*dst);
    const auto offset_input = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(webgpu_ptr_base) + 4);
    unsigned attempts = 0;
    resources.before_compute_pipeline_create = [&](const std::string & label) {
        if (!label.ends_with("_packed_vec4_r8_independent_sg32_wg128_cols4")) {
            return;
        }
        ++attempts;
        if (test == mode::rejected) {
            inject = WGPUErrorType_Validation;
        }
        if (test == mode::moved_during_creation) {
            input->data = offset_input;
        }
    };
    caps.min_subgroup_size = 16;
    BICORE_CHECK(dispatch(512) == stock && attempts == 0);
    caps.min_subgroup_size = 32;
    input->data = offset_input;
    BICORE_CHECK(dispatch(512) == stock && attempts == 0);
    input->data = webgpu_ptr_base;
    const bool selected = test == mode::selected;
    const auto first = dispatch(selected ? 64 : 512);
    BICORE_CHECK((first != stock) == selected && attempts == 1);
    BICORE_CHECK(dispatch(selected ? 64 : 512) == first && attempts == 1);
    resources.before_compute_pipeline_create = {};
}

static void all() {
    projection(mode::selected);
    projection(mode::rejected);
    projection(mode::moved_during_creation);
}

} // namespace q4_verification_projection_cases
