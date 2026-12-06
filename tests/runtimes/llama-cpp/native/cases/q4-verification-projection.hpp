#pragma once

namespace q4_verification_projection_cases {

enum class mode { selected, rejected, moved_during_creation };

static void projection(mode test, uint32_t inner, uint32_t rows, uint32_t subgroup, uint32_t selected_groups,
                       ggml_type type = GGML_TYPE_Q4_K) {
    auto ctx = recording_context();
    auto & caps = ctx->global_ctx->capabilities;
    auto & limits = caps.limits;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = subgroup;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxStorageBufferBindingSize = 32 * 1024 * 1024;
    limits.maxStorageBuffersPerShaderStage = 3;
    limits.maxBindingsPerBindGroup = 4;
    limits.maxUniformBuffersPerShaderStage = 1;
    limits.maxUniformBufferBindingSize = WEBGPU_PARAMS_BUF_SIZE_BYTES;
    limits.maxComputeWorkgroupStorageSize = 16 * 1024;
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 8,
                          limits.minStorageBufferOffsetAlignment);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({32768, nullptr, true}), ggml_free);
    BICORE_CHECK(bool(meta));
    auto * weight = ggml_new_tensor_2d(meta.get(), type, inner, rows);
    auto * input = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, inner, 4);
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
        backing.emplace_back(wgpu::Buffer::Acquire(raw), "Qwen4 verification projection", ctx->global_ctx);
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
    const auto stock_groups = rows / 4;
    const auto stock = dispatch(stock_groups);
    webgpu_qwen4_verification::mark_projection(*dst);
    const auto offset_input = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(webgpu_ptr_base) + 4);
    unsigned attempts = 0;
    const bool shared_down = inner == 512;
    const bool attention_kv = inner == 2048 && rows == 512;
    const uint32_t reduction_storage = shared_down ? 2048 : attention_kv ? 8192 : 0;
    const std::string wide_accumulator = type == GGML_TYPE_Q6_K ? "_packed_vec4_independent_sg" : "_independent_sg";
    const auto candidate_label = shared_down ? "_sg_reduce_wg32_qwen4_shared_down_cols4" :
        attention_kv ? "_sg_reduce_wg128_qwen4_attn_kv_cols4" :
        wide_accumulator + std::to_string(subgroup) + "_wg128_cols4";
    resources.before_compute_pipeline_create = [&](const std::string & label) {
        if (!label.ends_with(candidate_label)) {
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
    caps.max_subgroup_size = 32;
    BICORE_CHECK(dispatch(stock_groups) == stock && attempts == 0);
    caps.min_subgroup_size = caps.max_subgroup_size = subgroup;
    if (reduction_storage) {
        limits.maxComputeWorkgroupStorageSize = reduction_storage - 1;
        BICORE_CHECK(dispatch(stock_groups) == stock && attempts == 0);
        limits.maxComputeWorkgroupStorageSize = reduction_storage;
    }
    input->data = offset_input;
    BICORE_CHECK(dispatch(stock_groups) == stock && attempts == 0);
    input->data = webgpu_ptr_base;
    const bool selected = test == mode::selected;
    const auto first = dispatch(selected ? selected_groups : stock_groups);
    BICORE_CHECK((first != stock) == selected && attempts == 1);
    BICORE_CHECK(dispatch(selected ? selected_groups : stock_groups) == first && attempts == 1);
    if (reduction_storage && selected) {
        bool created = false;
        const auto pipeline = ctx->shader_lib->get_qwen4_verification_projection_pipeline(
            ggml_webgpu_mat_context(ctx, weight, input, dst), created);
        BICORE_CHECK(!created && pipeline.pipeline);
        const auto & code = pipeline.pipeline.Get()->code;
        BICORE_CHECK(code.find("var<workgroup> column_partials:") != std::string::npos);
        BICORE_CHECK(code.find("partial_index") == std::string::npos);
    }
    if (type == GGML_TYPE_Q6_K && rows == 12288) {
        auto paired = ggml_webgpu_mat_context(ctx, weight, input, dst);
        paired.paired_q6_storage = true;
        bool created = false;
        const auto pipeline = ctx->shader_lib->get_qwen4_verification_projection_pipeline(paired, created);
        BICORE_CHECK(!pipeline.pipeline && !created);
    }
    resources.before_compute_pipeline_create = {};
}

static void all() {
    projection(mode::selected, 4096, 2048, 32, 64);
    projection(mode::selected, 2048, 2048, 32, 128);
    projection(mode::selected, 2048, 8192, 32, 256);
    projection(mode::selected, 2048, 12288, 32, 384);
    projection(mode::selected, 2048, 2048, 16, 64);
    projection(mode::selected, 2048, 8192, 16, 128);
    projection(mode::selected, 2048, 12288, 16, 192);
    projection(mode::rejected, 2048, 8192, 32, 256);
    projection(mode::moved_during_creation, 2048, 2048, 16, 64);
    projection(mode::selected, 512, 2048, 16, 512);
    projection(mode::selected, 512, 2048, 32, 512, GGML_TYPE_Q6_K);
    projection(mode::rejected, 512, 2048, 16, 512, GGML_TYPE_Q6_K);
    projection(mode::moved_during_creation, 512, 2048, 32, 512);
    projection(mode::selected, 2048, 512, 16, 128);
    projection(mode::selected, 2048, 512, 32, 128, GGML_TYPE_Q6_K);
    projection(mode::selected, 2048, 12288, 32, 768, GGML_TYPE_Q6_K);
    projection(mode::rejected, 2048, 12288, 16, 384, GGML_TYPE_Q6_K);
}

} // namespace q4_verification_projection_cases
