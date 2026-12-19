#pragma once

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

namespace qwen4_shared_expert_hc_cases {

enum class Test { baseline, fused, expert_alias, limited, observed, rejected, changed };

struct Graph {
    static constexpr uint32_t width = 2048;
    static constexpr uint32_t streams = 4;
    static constexpr uint32_t arena_size = 160 * 1024;
    static constexpr uint32_t weights_size = 64 * 1024;
    transfer_cases::Backend gpu{transfer_cases::BackendKind::webgpu};
    transfer_cases::Memory memory{ggml_init({128 * 1024, nullptr, true}), ggml_free};
    transfer_cases::Buffer arena{ggml_backend_buft_alloc_buffer(&gpu.type, arena_size), ggml_backend_buffer_free};
    transfer_cases::Buffer weights{ggml_backend_buft_alloc_buffer(&gpu.type, weights_size), ggml_backend_buffer_free};
    ggml_tensor * tail = nullptr;
    ggml_cgraph * graph = nullptr;
    int start = 0;
    std::array<uint32_t, 8> addresses{};

    Graph(Test which, bool alias_inputs) {
        BICORE_CHECK(memory && arena && weights);
        auto * ctx = memory.get();
        auto & native = *gpu.context;
        auto & limits = native.global_ctx->capabilities.limits;
        limits.maxComputeInvocationsPerWorkgroup = 1024;
        limits.maxComputeWorkgroupSizeX = 1024;
        constexpr auto bytes = webgpu_hc_post_rms::workgroup_bytes + 16;
        limits.maxComputeWorkgroupStorageSize = which == Test::limited ? bytes - 1 : bytes;
        native.param_arena.cleanup();
        native.param_arena.init(native.global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, 74, 256);
        ggml_backend_buffer_set_usage(arena.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        const auto alloc = [&](ggml_tensor * tensor, uint32_t offset, ggml_backend_buffer_t buffer = nullptr) {
            buffer = buffer ? buffer : arena.get();
            const auto address = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buffer)) + offset;
            BICORE_CHECK(ggml_backend_tensor_alloc(buffer, tensor, reinterpret_cast<void *>(address)) ==
                         GGML_STATUS_SUCCESS);
        };

        auto * activation = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        auto * gate_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
        auto * shared_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, width);
        auto * gate = ggml_mul_mat(ctx, gate_weights, activation);
        auto * shared = ggml_mul_mat(ctx, shared_weights, activation);
        auto * routed = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        auto * sigmoid = ggml_sigmoid(ctx, gate);
        auto * scaled = ggml_mul(ctx, shared, sigmoid);
        tail = ggml_add(ctx, routed, scaled);

        auto * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 260);
        auto * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, streams, 1);
        auto * gamma = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, streams);
        const uint32_t raw_offset = alias_inputs ? 4096 : 98304;
        constexpr uint32_t normalized_offset = 65536;
        const uint32_t tail_offset = alias_inputs ? 40960 : 12288;
        const uint32_t injection_root = alias_inputs ? 114688 : 45056;
        addresses = {256, 4096, 12288, 65536, injection_root + 1024, 256, raw_offset, normalized_offset};

        alloc(gate, addresses[0]);
        alloc(shared, addresses[1]);
        alloc(routed, addresses[2]);
        alloc(sigmoid, 47104);
        alloc(scaled, 49152);
        alloc(tail, tail_offset);
        alloc(base, addresses[4] - 1024);
        alloc(residual, addresses[3]);
        alloc(gamma, addresses[5], weights.get());

        auto * injection = ggml_view_2d(ctx, base, streams, 1, base->nb[1], 1024);
        BICORE_CHECK(ggml_backend_view_init(injection) == GGML_STATUS_SUCCESS);
        auto * scatter_sigmoid = ggml_sigmoid(ctx, injection);
        auto * scatter = ggml_scale(ctx, scatter_sigmoid, 2.0f);
        auto * raw = ggml_dsv4_hc_post(ctx, tail, residual, scatter, nullptr);
        auto * rms = ggml_rms_norm(ctx, raw, 1e-6f);
        auto * normalized = ggml_mul(ctx, rms, gamma);
        alloc(scatter_sigmoid, 57600);
        alloc(scatter, 57600);
        alloc(raw, raw_offset);
        alloc(rms, normalized_offset);
        alloc(normalized, normalized_offset);
        ggml_set_output(raw);
        ggml_set_output(normalized);
        if (which == Test::observed) {
            ggml_set_output(tail);
        }

        graph = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(graph, tail);
        start = graph->n_nodes - 3;
        ggml_build_forward_expand(graph, injection);
        ggml_build_forward_expand(graph, normalized);
        BICORE_CHECK(graph->n_nodes - start == webgpu_qwen4_shared_expert_hc::operations);
        BICORE_CHECK(graph->nodes[start] == sigmoid && graph->nodes[start + 2] == tail &&
                     graph->nodes[start + 3] == injection && graph->nodes[start + 4] == scatter_sigmoid);
    }

    void compute(bool qwen4_t1) {
        auto active = ggml_graph_view(graph, start, graph->n_nodes);
        active.bicore_qwen4_t1_generation = qwen4_t1 ? 1 : 0;
        commands = {};
        commands.validate_storage_usage = true;
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &active) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
    }

    void emit(const std::filesystem::path & path) const {
        std::filesystem::create_directories(path);
        std::ofstream descriptor(path / "dispatch.json");
        descriptor << "{\"arenaBytes\":" << arena_size << ",\"weightsBytes\":" << weights_size << ",\"addresses\":[";
        for (size_t i = 0; i < addresses.size(); ++i) {
            descriptor << (i ? "," : "") << addresses[i];
        }
        descriptor << "],\"dispatches\":[";
        const auto & slots = gpu.context->bind_group_cache.slots;
        for (const auto & dispatch : commands.dispatches) {
            if (&dispatch != commands.dispatches.data()) {
                descriptor << ',';
            }
            const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
                return slot.group && slot.group.Get()->id == dispatch.group;
            });
            BICORE_CHECK(packet != slots.end());
            const auto * pipeline = packet->pipeline.Get();
            std::ofstream shader(path / (pipeline->name + ".wgsl"));
            shader << pipeline->code;
            BICORE_CHECK(shader.good());
            descriptor << "{\"shader\":\"" << pipeline->name << ".wgsl\",\"grid\":[" << dispatch.x << ',' << dispatch.y
                       << ',' << dispatch.z << "],\"storage\":[";
            const auto & uniform = packet->bindings.back();
            for (const auto & entry : packet->bindings) {
                if (&entry == &uniform) {
                    break;
                }
                if (&entry != &packet->bindings.front()) {
                    descriptor << ',';
                }
                const bool is_weights =
                    entry.buffer.Get() ==
                    static_cast<ggml_backend_webgpu_buffer_context *>(weights->context)->buffer.Get();
                descriptor << "{\"target\":\"" << (is_weights ? "weights" : "arena") << "\",\"offset\":" << entry.offset
                           << ",\"size\":" << entry.size << '}';
            }
            BICORE_CHECK(uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES &&
                         uniform.offset + uniform.size <= uniform.buffer.Get()->bytes.size());
            std::array<uint32_t, WEBGPU_PARAMS_BUF_SIZE_BYTES / sizeof(uint32_t)> parameters;
            std::memcpy(parameters.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, uniform.size);
            descriptor << "],\"parameters\":[";
            for (size_t i = 0; i < parameters.size(); ++i) {
                descriptor << (i ? "," : "") << parameters[i];
            }
            descriptor << "]}";
        }
        descriptor << "]}\n";
        BICORE_CHECK(descriptor.good());
    }
};

static void test_case(Test mode, bool alias_inputs, const std::filesystem::path & path) {
    Graph fixture(mode, alias_inputs);
    if (mode == Test::rejected) {
        inject = WGPUErrorType_Validation;
    }
    if (mode == Test::changed) {
        on_wait_once = [&] { ggml_set_output(fixture.tail); };
    }
    fixture.compute(mode != Test::baseline);
    uint32_t expected = (mode == Test::fused || mode == Test::expert_alias) ? 1 : 2;
    if (commands.dispatches.size() != expected) {
        std::cerr << "Mode " << int(mode) << " expected " << expected << ", got " << commands.dispatches.size() << '\n';
    }
    BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
    const auto & slots = fixture.gpu.context->bind_group_cache.slots;
    std::vector<std::string_view> names;
    for (const auto & dispatch : commands.dispatches) {
        const auto packet = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
            return slot.group && slot.group.Get()->id == dispatch.group;
        });
        BICORE_CHECK(packet != slots.end());
        names.emplace_back(packet->pipeline.Get()->name);
    }
    const std::vector<std::string_view> expected_names =
        expected == 1 ? std::vector<std::string_view>{"qwen4_shared_expert_hc"}
                      : std::vector<std::string_view>{"shared_expert_tail", "hc_post_rms_single_token"};
    BICORE_CHECK(names == expected_names);

    BICORE_CHECK(!on_wait_once && inject == WGPUErrorType_NoError);
    if (!path.empty()) {
        fixture.emit(path);
    }
    if (mode == Test::changed || mode == Test::rejected) {
        const auto previous_pushes = pushes;
        fixture.compute(mode != Test::baseline);
        BICORE_CHECK(commands.dispatches.size() == expected && pushes == previous_pushes);
    }
}

static void all(const std::filesystem::path & path) {
    test_case(Test::baseline, false, path / "stock-inplace");
    test_case(Test::fused, false, path / "candidate-inplace");
    test_case(Test::baseline, true, path / "stock-expert-alias");
    test_case(Test::expert_alias, true, path / "candidate-expert-alias");
    for (const auto mode : {Test::limited, Test::observed, Test::rejected, Test::changed}) {
        test_case(mode, false, {});
    }
}

} // namespace qwen4_shared_expert_hc_cases
