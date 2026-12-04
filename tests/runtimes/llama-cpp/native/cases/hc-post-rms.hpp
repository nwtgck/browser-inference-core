#pragma once

namespace hc_post_rms_cases {

enum class Allocation { exact, partial };

struct Graph {
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    transfer_cases::Memory memory{ggml_init({65536, nullptr, true}), ggml_free};
    transfer_cases::Buffer arena{ggml_backend_buft_alloc_buffer(&gpu.type, 160 * 1024), ggml_backend_buffer_free};
    transfer_cases::Buffer weights{ggml_backend_buft_alloc_buffer(&gpu.type, 65536), ggml_backend_buffer_free};
    ggml_cgraph * graph = nullptr;
    ggml_tensor * sigmoid = nullptr;
    ggml_tensor * gamma = nullptr;
    ggml_tensor * raw = nullptr;
    ggml_tensor * normalized = nullptr;
    int start = 0;
    std::array<uint32_t, 9> expected{};
    uint32_t binding_offset = 0;
    uint64_t binding_bytes = 0;

    explicit Graph(Allocation allocation, bool separate_rms = false) {
        using webgpu_hc_post_rms::streams;
        using webgpu_hc_post_rms::width;
        const auto & ctx = gpu.context;
        auto & limits = ctx->global_ctx->capabilities.limits;
        limits.maxComputeInvocationsPerWorkgroup = 1024;
        limits.maxComputeWorkgroupSizeX = 1024;
        ctx->param_arena.cleanup();
        ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, 256);
        const bool exact = allocation == Allocation::exact;
        binding_offset = exact ? 0 : 256;
        const uint32_t block_offset = exact ? 65536 : 73984;
        const uint32_t residual_offset = exact ? 0 : 41216;
        const uint32_t inject_offset = exact ? 99328 : 33792;
        const uint32_t raw_offset = exact ? 73984 : 0;
        const uint32_t normalized_offset = exact ? 0 : 32768;
        const uint32_t scatter_offset = exact ? 73728 : 34048;
        auto alloc = [&](ggml_tensor * tensor, ggml_backend_buffer_t buffer, uint32_t offset) {
            const auto address = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buffer)) + offset;
            BICORE_CHECK(ggml_backend_tensor_alloc(buffer, tensor, reinterpret_cast<void *>(address)) ==
                         GGML_STATUS_SUCCESS);
        };
        auto * block = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, width, 1);
        auto * residual = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, width, streams, 1);
        auto * packed = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 260, 1);
        alloc(block, arena.get(), binding_offset + block_offset);
        alloc(residual, arena.get(), binding_offset + residual_offset);
        alloc(packed, arena.get(), binding_offset + inject_offset - 256 * sizeof(float));
        auto * injection = ggml_view_2d(memory.get(), packed, 4, 1, packed->nb[1], 256 * sizeof(float));
        BICORE_CHECK(ggml_backend_view_init(injection) == GGML_STATUS_SUCCESS);
        sigmoid = ggml_sigmoid(memory.get(), injection);
        auto * scatter = ggml_scale(memory.get(), sigmoid, 2.0f);
        raw = ggml_dsv4_hc_post(memory.get(), block, residual, scatter, nullptr);
        auto * rms = ggml_rms_norm(memory.get(), raw, 1e-6f);
        const uint32_t gamma_offset = exact ? 0 : 16;
        auto * gamma_root = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, width * streams + gamma_offset / 4);
        alloc(gamma_root, weights.get(), 0);
        gamma = ggml_view_2d(memory.get(), gamma_root, width, streams, width * sizeof(float), gamma_offset);
        BICORE_CHECK(ggml_backend_view_init(gamma) == GGML_STATUS_SUCCESS);
        normalized = ggml_mul(memory.get(), rms, gamma);
        alloc(sigmoid, arena.get(), binding_offset + scatter_offset);
        alloc(scatter, arena.get(), binding_offset + scatter_offset);
        alloc(raw, arena.get(), binding_offset + raw_offset);
        alloc(rms, arena.get(), separate_rms ? 112 * 1024 : binding_offset + normalized_offset);
        alloc(normalized, arena.get(), binding_offset + normalized_offset);
        ggml_set_output(raw);
        ggml_set_output(normalized);
        graph = ggml_new_graph_custom(memory.get(), 32, false);
        ggml_build_forward_expand(graph, injection);
        ggml_build_forward_expand(graph, gamma);
        start = graph->n_nodes;
        ggml_build_forward_expand(graph, normalized);
        BICORE_CHECK(graph->n_nodes - start == webgpu_hc_post_rms::operations);
        expected = {block_offset / 4,
                    residual_offset / 4,
                    inject_offset / 4,
                    gamma_offset / 4,
                    raw_offset / 4,
                    normalized_offset / 4,
                    std::bit_cast<uint32_t>(1e-6f),
                    std::bit_cast<uint32_t>(2.0f),
                    0};
        binding_bytes = exact ? raw_offset + width * streams * sizeof(float) : block_offset + width * sizeof(float);
    }

    ggml_cgraph slice() const {
        return ggml_graph_view(graph, start, graph->n_nodes);
    }

    void run(ggml_cgraph & active, unsigned dispatches) {
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &active) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == dispatches && commands.executed == dispatches);
    }
};

static void accepts(Allocation allocation) {
    Graph test(allocation);
    auto slice = test.slice();
    test.run(slice, 1);
    const auto & dispatch = commands.dispatches.front();
    BICORE_CHECK(dispatch.x == 1 && dispatch.y == 1 && dispatch.z == 1);
    const auto & slots = test.gpu.context->bind_group_cache.slots;
    const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
        return slot.group && slot.group.Get()->id == dispatch.group;
    });
    BICORE_CHECK(packet != slots.end() && packet->pipeline.Get()->name == "hc_post_rms_single_token");
    const auto & binds = packet->bindings;
    BICORE_CHECK(binds.size() == 3 && binds[0].offset == test.binding_offset && binds[0].size == test.binding_bytes &&
                 binds[0].buffer.Get() == ggml_webgpu_tensor_buf(test.raw).Get() &&
                 binds[0].buffer.Get() == ggml_webgpu_tensor_buf(test.normalized).Get());
    BICORE_CHECK(binds[1].offset == 0 && binds[1].size == ggml_nbytes(test.gamma) + test.expected[3] * sizeof(float) &&
                 binds[1].buffer.Get() == ggml_webgpu_tensor_buf(test.gamma).Get() &&
                 binds[0].buffer.Get() != binds[1].buffer.Get());
    BICORE_CHECK(binds[2].size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
    decltype(test.expected) actual;
    std::memcpy(actual.data(), binds[2].buffer.Get()->bytes.data() + binds[2].offset, sizeof(actual));
    BICORE_CHECK(actual == test.expected);
    const auto attempts = pushes;
    test.run(slice, 1);
    BICORE_CHECK(pushes == attempts);
}

static void fallbacks() {
    {
        Graph test(Allocation::exact);
        auto slice = test.slice();
        auto & limits = test.gpu.context->global_ctx->capabilities.limits;
        limits.maxComputeWorkgroupStorageSize = webgpu_hc_post_rms::workgroup_bytes - 1;
        const auto attempts = pushes;
        test.run(slice, 4);
        BICORE_CHECK(pushes == attempts);
        limits.maxComputeWorkgroupStorageSize = 32768;
        limits.maxStorageBufferBindingSize = 65536; // each stock binding fits, the combined arena does not
        test.run(slice, 4);
        BICORE_CHECK(pushes == attempts);
    }
    {
        Graph test(Allocation::partial);
        auto slice = test.slice();
        inject = WGPUErrorType_Validation;
        test.run(slice, 4);
        const auto attempts = pushes;
        test.run(slice, 4);
        BICORE_CHECK(pushes == attempts);
    }
    {
        Graph test(Allocation::exact);
        auto slice = test.slice();
        webgpu_fusion_view_sources views(slice);
        ggml_set_output(test.sigmoid);
        BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
        test.sigmoid->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
        auto truncated = ggml_graph_view(test.graph, test.start, test.graph->n_nodes - 1);
        webgpu_fusion_view_sources truncated_views(truncated);
        BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, truncated, 0, truncated_views));
        int consumed = 1;
        bool created = false;
        on_wait_once = [&] { test.normalized->data = test.raw->data; };
        commands = {};
        BICORE_CHECK(!webgpu_hc_post_rms::encode(test.gpu.context, slice, 0, views, consumed, created));
        BICORE_CHECK(!on_wait_once && consumed == 1 && commands.dispatches.empty() && created);
    }
}

static void direct_reader_changes_during_pipeline_wait(int producer) {
    const bool reads_rms = producer == 3;
    Graph test(Allocation::exact, reads_rms);
    auto slice = test.slice();
    auto * intermediate = slice.nodes[producer];
    if (reads_rms) {
        BICORE_CHECK(!ggml_webgpu_tensor_binding_overlap(test.gpu.context->global_ctx, intermediate, test.normalized));
    }
    auto * independent = ggml_new_tensor_2d(test.memory.get(), GGML_TYPE_F32, intermediate->ne[0], intermediate->ne[1]);
    auto * consumer = ggml_dup(test.memory.get(), independent);
    ggml_build_forward_expand(test.graph, consumer);
    BICORE_CHECK(ggml_node_get_use_count(&slice, producer) == 1);
    on_wait_once = [&] { consumer->src[0] = intermediate; };
    const unsigned dispatches = reads_rms ? 5 : 4;
    test.run(slice, dispatches);
    BICORE_CHECK(!on_wait_once && consumer->src[0] == intermediate && ggml_node_get_use_count(&slice, producer) == 1);
    const auto attempts = pushes;
    // The next graph compute creates a fresh view index. The stale GGML
    // use count must not make the already-cached shader eligible.
    test.run(slice, dispatches);
    BICORE_CHECK(pushes == attempts);
}

static void all() {
    accepts(Allocation::exact);
    accepts(Allocation::partial);
    fallbacks();
    for (const int producer : {0, 1, 3}) {
        direct_reader_changes_during_pipeline_wait(producer);
    }
    std::cout << "HC_POST_RMS two allocator aliases, warm reuse, fallback and revalidation passed\n";
}

} // namespace hc_post_rms_cases
