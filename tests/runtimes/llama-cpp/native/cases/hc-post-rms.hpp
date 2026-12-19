#pragma once

namespace hc_post_rms_cases {

enum class Allocation { exact, partial };

struct Graph {
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    transfer_cases::Memory memory{ggml_init({65536, nullptr, true}), ggml_free};
    transfer_cases::Buffer arena{nullptr, ggml_backend_buffer_free};
    transfer_cases::Buffer weights{ggml_backend_buft_alloc_buffer(&gpu.type, 65536), ggml_backend_buffer_free};
    ggml_cgraph * graph = nullptr;
    ggml_tensor * sigmoid = nullptr;
    ggml_tensor * packed = nullptr;
    ggml_tensor * injection = nullptr;
    ggml_tensor * gamma = nullptr;
    ggml_tensor * raw = nullptr;
    ggml_tensor * normalized = nullptr;
    int start = 0;
    std::array<uint32_t, 10> expected{};
    uint32_t binding_offset = 0;
    uint64_t binding_bytes = 0;

    explicit Graph(Allocation allocation, bool separate_rms = false, uint32_t tokens = 1, bool compact_inject = false) {
        using webgpu_hc_post_rms::streams;
        using webgpu_hc_post_rms::width;
        const auto & ctx = gpu.context;
        auto & limits = ctx->global_ctx->capabilities.limits;
        limits.maxComputeInvocationsPerWorkgroup = 1024;
        limits.maxComputeWorkgroupSizeX = 1024;
        ctx->param_arena.cleanup();
        ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, 256);
        const bool exact = allocation == Allocation::exact;
        const bool prefill = tokens != 1;
        if (prefill) {
            limits.maxStorageBufferBindingSize = limits.maxBufferSize = 32 * 1024 * 1024;
        }
        constexpr uint32_t block_row_bytes = width * sizeof(float);
        constexpr uint32_t residual_row_bytes = streams * block_row_bytes;
        const uint32_t residual_bytes = residual_row_bytes * tokens;
        const uint32_t block_bytes = block_row_bytes * tokens;
        const uint32_t packed_width = compact_inject ? streams : 260;
        const uint32_t inject_view_offset = (packed_width - streams) * sizeof(float);
        binding_offset = exact && !prefill ? 0 : 256;
        const uint32_t residual_offset = prefill || exact ? 0 : 41216;
        const uint32_t block_offset = prefill ? residual_bytes + 512 : exact ? 65536 : 73984;
        const uint32_t raw_offset = prefill ? block_offset + block_bytes : exact ? 73984 : 0;
        const uint32_t inject_root_offset =
            prefill ? raw_offset + residual_bytes : (exact ? 99328 : 33792) - inject_view_offset;
        const uint32_t inject_offset = inject_root_offset + inject_view_offset;
        const uint32_t normalized_offset = prefill || exact ? 0 : 32768;
        const uint32_t scatter_offset = prefill
                                            ? (inject_root_offset + packed_width * sizeof(float) * tokens + 255) & ~255u
                                        : exact ? 73728
                                                : 34048;
        const uint32_t rms_offset =
            separate_rms ? (prefill ? scatter_offset + 4096 : 112 * 1024) : binding_offset + normalized_offset;
        arena.reset(
            ggml_backend_buft_alloc_buffer(&gpu.type, prefill ? scatter_offset + 8192 + residual_bytes : 160 * 1024));
        auto alloc = [&](ggml_tensor * tensor, ggml_backend_buffer_t buffer, uint32_t offset) {
            const auto address = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buffer)) + offset;
            BICORE_CHECK(ggml_backend_tensor_alloc(buffer, tensor, reinterpret_cast<void *>(address)) ==
                         GGML_STATUS_SUCCESS);
        };
        auto * block = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, width, tokens);
        auto * residual = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, width, streams, tokens);
        packed = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, packed_width, tokens);
        alloc(block, arena.get(), binding_offset + block_offset);
        alloc(residual, arena.get(), binding_offset + residual_offset);
        alloc(packed, arena.get(), binding_offset + inject_root_offset);
        injection = ggml_view_2d(memory.get(), packed, streams, tokens, packed->nb[1], inject_view_offset);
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
        alloc(rms, arena.get(), rms_offset);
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
                    0,
                    prefill ? packed_width : 0};
        binding_bytes = prefill ? inject_root_offset + packed_width * sizeof(float) * tokens
                        : exact ? raw_offset + residual_bytes
                                : block_offset + block_bytes;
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

static void accepts(Allocation allocation, uint32_t tokens = 1, bool compact_inject = false,
                    const std::filesystem::path & shader_output = {}) {
    Graph test(allocation, false, tokens, compact_inject);
    auto slice = test.slice();
    test.run(slice, 1);
    const auto & dispatch = commands.dispatches.front();
    BICORE_CHECK(dispatch.x == tokens && dispatch.y == 1 && dispatch.z == 1);
    const auto & slots = test.gpu.context->bind_group_cache.slots;
    const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
        return slot.group && slot.group.Get()->id == dispatch.group;
    });
    BICORE_CHECK(packet != slots.end() &&
                 packet->pipeline.Get()->name ==
                     (tokens == 1 ? "hc_post_rms_single_token" : "hc_post_rms_batched_prefill"));
    const auto & binds = packet->bindings;
    BICORE_CHECK(binds.size() == 3 && binds[0].offset == test.binding_offset && binds[0].size == test.binding_bytes &&
                 binds[0].buffer.Get() == ggml_webgpu_tensor_buf(test.raw).Get() &&
                 binds[0].buffer.Get() == ggml_webgpu_tensor_buf(test.normalized).Get());
    BICORE_CHECK(binds[1].offset == 0 && binds[1].size == ggml_nbytes(test.gamma) + test.expected[3] * sizeof(float) &&
                 binds[1].buffer.Get() == ggml_webgpu_tensor_buf(test.gamma).Get() &&
                 binds[0].buffer.Get() != binds[1].buffer.Get());
    BICORE_CHECK(binds[2].size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
    decltype(test.expected) actual{};
    std::memcpy(actual.data(), binds[2].buffer.Get()->bytes.data() + binds[2].offset,
                sizeof(uint32_t) * (tokens == 1 ? 9 : 10));
    BICORE_CHECK(actual == test.expected);
    if (!shader_output.empty()) {
        std::filesystem::create_directories(shader_output);
        const auto * emitted = packet->pipeline.Get();
        std::ofstream output(shader_output / (emitted->name + ".wgsl"));
        output << emitted->code;
        BICORE_CHECK(output.good());
    }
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
        test.run(slice, 2);
        BICORE_CHECK(pushes == attempts + 3);
        limits.maxComputeWorkgroupStorageSize = 32768;
        limits.maxStorageBufferBindingSize = 65536; // each stock binding fits, the combined arena does not
        test.run(slice, 4);
        BICORE_CHECK(pushes == attempts + 3);
    }
    {
        Graph test(Allocation::partial);
        auto slice = test.slice();
        inject = WGPUErrorType_Validation;
        test.run(slice, 2);
        const auto attempts = pushes;
        test.run(slice, 2);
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

static void single_token_block_reuse() {
    Graph test(Allocation::exact);
    auto slice = test.slice();
    auto * block = test.raw->src[0];
    auto * rms = test.normalized->src[0];
    const auto destination = static_cast<char *>(block->data) - 3 * ggml_nbytes(block);
    test.normalized->data = rms->data = destination;

    test.run(slice, 2);
    slice.bicore_qwen4_t1_generation = 1;
    test.run(slice, 1);

    // The early raw store still cannot alias an input being read by other lanes.
    test.raw->data = block->data;
    webgpu_fusion_view_sources views(slice);
    BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
}

static void batched_block_overlap_is_unsupported() {
    Graph test(Allocation::exact, false, 16);
    auto slice = test.slice();
    slice.bicore_qwen4_t1_generation = 1;
    test.normalized->data = test.normalized->src[0]->data = static_cast<char *>(test.sigmoid->data) + 1024;
    webgpu_fusion_view_sources views(slice);
    BICORE_CHECK(webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
    test.raw->src[0]->data = test.normalized->data;
    BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
}

static void unsupported_single_token_keeps_views_lazy() {
    Graph test(Allocation::exact);
    auto slice = test.slice();
    auto * independent = ggml_dup_tensor(test.memory.get(), test.sigmoid);
    auto * consumer = ggml_dup(test.memory.get(), independent);
    ggml_build_forward_expand(test.graph, consumer);
    webgpu_fusion_view_sources initial(slice);
    BICORE_CHECK(webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, initial));
    auto & limits = test.gpu.context->global_ctx->capabilities.limits;
    const auto original = limits;
    using webgpu_hc_post_rms::workgroup;
    using webgpu_hc_post_rms::workgroup_bytes;
    const std::array members{&wgpu::Limits::maxComputeInvocationsPerWorkgroup, &wgpu::Limits::maxComputeWorkgroupSizeX,
                             &wgpu::Limits::maxComputeWorkgroupStorageSize};
    const std::array values{workgroup - 1, workgroup - 1, workgroup_bytes - 1};
    for (size_t i = 0; i < members.size(); ++i) {
        webgpu_fusion_view_sources views(slice);
        limits.*members[i] = values[i];
        BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
        limits = original;
        // A raw view added after the rejected fast path will only be found
        // here if the initial capability check left the index unbuilt.
        consumer->view_src = test.sigmoid;
        BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
        consumer->view_src = nullptr;
    }
}

static void direct_reader_changes_during_pipeline_wait(int producer, uint32_t tokens) {
    const bool reads_rms = producer == 3;
    Graph test(Allocation::exact, reads_rms, tokens);
    auto slice = test.slice();
    auto * intermediate = slice.nodes[producer];
    if (reads_rms) {
        BICORE_CHECK(!ggml_webgpu_tensor_binding_overlap(test.gpu.context->global_ctx, intermediate, test.normalized));
    }
    auto * independent = ggml_dup_tensor(test.memory.get(), intermediate);
    auto * consumer = ggml_dup(test.memory.get(), independent);
    ggml_build_forward_expand(test.graph, consumer);
    BICORE_CHECK(ggml_node_get_use_count(&slice, producer) == 1);
    on_wait_once = [&] { consumer->src[0] = intermediate; };
    const unsigned dispatches = reads_rms ? (tokens == 1 ? 3 : 5) : 4;
    test.run(slice, dispatches);
    BICORE_CHECK(!on_wait_once && consumer->src[0] == intermediate && ggml_node_get_use_count(&slice, producer) == 1);
    const auto attempts = pushes;
    // The next graph compute creates a fresh view index. The stale GGML
    // use count must not make the already-cached shader eligible.
    test.run(slice, dispatches);
    BICORE_CHECK(pushes == attempts);
}

static void batched_fallbacks() {
    {
        Graph test(Allocation::exact, false, 61);
        auto slice = test.slice();
        auto & limits = test.gpu.context->global_ctx->capabilities.limits;
        limits.maxComputeWorkgroupStorageSize = webgpu_hc_post_rms::prefill_workgroup_bytes - 1;
        const auto attempts = pushes;
        test.run(slice, 4);
        BICORE_CHECK(pushes == attempts);
        limits.maxComputeWorkgroupStorageSize = webgpu_hc_post_rms::prefill_workgroup_bytes;
        limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 128;
        test.run(slice, 1);
    }
    {
        // A shifted output can overwrite the next token's residual. The
        // stock dispatches still finish all residual reads before writing it.
        Graph test(Allocation::exact, true, 61);
        auto slice = test.slice();
        on_wait_once = [&] { test.normalized->data = static_cast<char *>(test.normalized->data) + 256; };
        test.run(slice, 4);
        BICORE_CHECK(!on_wait_once);
        const auto attempts = pushes;
        test.run(slice, 4);
        BICORE_CHECK(pushes == attempts);
    }
    {
        // The raw store may overwrite the old gathered projection only
        // after its token has read it. Shift into token 1 of raw.
        Graph test(Allocation::exact, false, 61);
        auto slice = test.slice();
        const auto packed_offset = static_cast<char *>(test.raw->data) +
                                   webgpu_hc_post_rms::streams * webgpu_hc_post_rms::width * sizeof(float);
        test.packed->data = packed_offset;
        test.injection->data = packed_offset + test.injection->view_offs;
        test.run(slice, 4);
    }
    {
        Graph test(Allocation::exact, false, 61);
        auto slice = test.slice();
        webgpu_fusion_view_sources views(slice);
        BICORE_CHECK(webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
        const auto stride = test.injection->nb[1];
        test.injection->nb[1] += 16;
        BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
        test.injection->nb[1] = stride;
        const auto old_size = test.arena->size;
        test.arena->size = test.binding_offset + test.binding_bytes - 4;
        BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, slice, 0, views));
        test.arena->size = old_size;
        auto truncated = ggml_graph_view(test.graph, test.start, test.graph->n_nodes - 1);
        webgpu_fusion_view_sources truncated_views(truncated);
        BICORE_CHECK(!webgpu_hc_post_rms::prepare(test.gpu.context, truncated, 0, truncated_views));
    }
    {
        Graph test(Allocation::exact, false, 61);
        auto slice = test.slice();
        inject = WGPUErrorType_Validation;
        test.run(slice, 4);
        const auto attempts = pushes;
        test.run(slice, 4);
        BICORE_CHECK(pushes == attempts);
        bool created = false;
        const auto single_token = test.gpu.context->shader_lib->get_hc_post_rms_pipeline(false, created);
        BICORE_CHECK(created && single_token.pipeline && single_token.name == "hc_post_rms_single_token");
    }
    for (const uint32_t tokens : {15u, 129u}) {
        Graph test(Allocation::exact, false, tokens);
        auto slice = test.slice();
        const auto attempts = pushes;
        test.run(slice, 4);
        BICORE_CHECK(pushes == attempts);
    }
}

static void injection_without_rms(const std::filesystem::path & shader_output) {
    for (const auto allocation : {Allocation::exact, Allocation::partial}) {
        Graph test(allocation);
        auto slice = ggml_graph_view(test.graph, test.start, test.start + 3);
        const bool staged = allocation == Allocation::exact;
        const auto attempts = pushes;
        test.run(slice, 1);
        auto & dispatch = commands.dispatches.front();
        BICORE_CHECK(dispatch.x == (staged ? 1 : 128) && dispatch.y == 1 && dispatch.z == 1);
        const auto & slots = test.gpu.context->bind_group_cache.slots;
        const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
            return slot.group && slot.group.Get()->id == dispatch.group;
        });
        BICORE_CHECK(packet != slots.end() && packet->bindings.size() == 2);
        const auto * emitted = packet->pipeline.Get();
        BICORE_CHECK(emitted->name == (staged ? "hc_post_injection_staged" : "hc_post_injection"));
        const auto & arena = packet->bindings[0];
        BICORE_CHECK(arena.buffer.Get() == ggml_webgpu_tensor_buf(test.raw).Get());
        const auto & uniform = packet->bindings[1];
        std::array<uint32_t, 4> params{};
        std::memcpy(params.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(params));
        const auto absolute = [&](int index) { return arena.offset + uint64_t(params[index]) * sizeof(float); };
        BICORE_CHECK(absolute(0) == ggml_webgpu_tensor_offset(test.raw->src[0]));
        BICORE_CHECK(absolute(1) == ggml_webgpu_tensor_offset(test.raw->src[1]));
        BICORE_CHECK(absolute(2) == ggml_webgpu_tensor_offset(test.injection));
        BICORE_CHECK(absolute(3) == ggml_webgpu_tensor_offset(test.raw));
        BICORE_CHECK(absolute(3) + ggml_nbytes(test.raw) <= arena.offset + arena.size);
        if (!shader_output.empty()) {
            std::filesystem::create_directories(shader_output);
            std::ofstream output(shader_output / (emitted->name + ".wgsl"));
            output << emitted->code;
            BICORE_CHECK(output.good());
        }
        test.run(slice, 1);
        BICORE_CHECK(pushes == attempts + 3);
    }
    {
        Graph test(Allocation::exact);
        auto slice = ggml_graph_view(test.graph, test.start, test.start + 3);
        test.raw->data = test.raw->src[1]->data;
        const auto attempts = pushes;
        test.run(slice, 3);
        BICORE_CHECK(pushes == attempts);
    }
    {
        Graph test(Allocation::exact);
        auto slice = ggml_graph_view(test.graph, test.start, test.start + 3);
        auto & limits = test.gpu.context->global_ctx->capabilities.limits;
        const auto attempts = pushes;
        limits.maxStorageBufferBindingSize = 65536;
        test.run(slice, 3);
        BICORE_CHECK(pushes == attempts);
    }
    {
        Graph test(Allocation::partial);
        auto slice = ggml_graph_view(test.graph, test.start, test.start + 3);
        inject = WGPUErrorType_Validation;
        const auto attempts = pushes;
        test.run(slice, 3);
        if (!shader_output.empty()) {
            const std::array<const char *, 3> names{"hc_post_stock_sigmoid.wgsl", "hc_post_stock_scale.wgsl",
                                                  "hc_post_stock_combine.wgsl"};
            const auto & slots = test.gpu.context->bind_group_cache.slots;
            for (size_t i = 0; i < names.size(); ++i) {
                const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
                    return slot.group && slot.group.Get()->id == commands.dispatches[i].group;
                });
                BICORE_CHECK(packet != slots.end());
                std::ofstream output(shader_output / names[i]);
                output << packet->pipeline.Get()->code;
                BICORE_CHECK(output.good());
            }
        }
        test.run(slice, 3);
        BICORE_CHECK(pushes == attempts + 3 && inject == WGPUErrorType_NoError);
    }
    {
        Graph test(Allocation::partial);
        auto slice = ggml_graph_view(test.graph, test.start, test.start + 3);
        auto * independent = ggml_dup_tensor(test.memory.get(), test.sigmoid);
        auto * reader = ggml_dup(test.memory.get(), independent);
        ggml_build_forward_expand(test.graph, reader);
        BICORE_CHECK(ggml_node_get_use_count(&slice, 0) == 1);
        on_wait_once = [&] { reader->src[0] = test.sigmoid; };
        const auto attempts = pushes;
        test.run(slice, 3);
        test.run(slice, 3);
        BICORE_CHECK(!on_wait_once && pushes == attempts + 3);
    }
}

static void all(const std::filesystem::path & shader_output) {
    accepts(Allocation::exact, 1, false, shader_output);
    accepts(Allocation::partial);
    accepts(Allocation::exact, 16);
    accepts(Allocation::exact, 61, false, shader_output);
    accepts(Allocation::exact, 128, true);
    injection_without_rms(shader_output);
    fallbacks();
    single_token_block_reuse();
    batched_block_overlap_is_unsupported();
    unsupported_single_token_keeps_views_lazy();
    batched_fallbacks();
    for (const int producer : {0, 1, 3}) {
        direct_reader_changes_during_pipeline_wait(producer, 1);
        direct_reader_changes_during_pipeline_wait(producer, 61);
    }
    std::cout << "HC POST RMS token ranges, warm reuse, fallback and revalidation passed\n";
}

} // namespace hc_post_rms_cases
