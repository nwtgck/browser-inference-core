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
        score->op_params[0] = mask->op_params[0] = 1;
        BICORE_CHECK(webgpu_qsa_ranked::supports(ctx->global_ctx, score));
        BICORE_CHECK(webgpu_qsa_ranked::supports(ctx->global_ctx, mask) == (tokens == 1));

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

static void export_subgroup_indexers(const std::filesystem::path & output) {
    auto ctx = recording_context();
    for (bool direct : {false, true}) {
        bool created = false;
        const auto pipeline = ctx->shader_lib->get_qsa_ranked_subgroup_indexer_pipeline(direct, created);
        BICORE_CHECK(created && pipeline.pipeline);
        std::ofstream shader(output / (pipeline.name + ".wgsl"));
        BICORE_CHECK(bool(shader << pipeline.pipeline.Get()->code));
    }
}

} // namespace qsa_ranked_cases
