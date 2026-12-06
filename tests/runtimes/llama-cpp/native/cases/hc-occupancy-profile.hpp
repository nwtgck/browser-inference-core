#pragma once

namespace hc_occupancy_profile_cases {

using namespace webgpu_hc_projection_epilogue;

struct Graph {
    transfer_cases::Memory memory{ggml_init({65536, nullptr, true}), ggml_free};
    transfer_cases::Buffer weights{nullptr, ggml_backend_buffer_free};
    transfer_cases::Buffer arena{nullptr, ggml_backend_buffer_free};
    ggml_tensor * weight;
    ggml_tensor * input;
    ggml_tensor * raw;
    ggml_tensor * scaled;
    ggml_tensor * silu;
    ggml_tensor * reader = nullptr;
    ggml_cgraph * graph;

    explicit Graph(transfer_cases::Backend & gpu, bool late_reader = false,
                   ggml_type type = GGML_TYPE_BF16, const char * name = "blk.0.hc_attn_down_inject.weight") {
        BICORE_CHECK(memory);
        auto * ctx = memory.get();
        weight = ggml_new_tensor_2d(ctx, type, input_width, rows);
        ggml_set_name(weight, name);
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_width, 1);
        raw = ggml_mul_mat(ctx, weight, input);
        scaled = ggml_scale(ctx, raw, 0.25f);
        auto * prefix = ggml_view_2d(ctx, scaled, gate_rows, 1, scaled->nb[1], 0);
        silu = ggml_silu(ctx, prefix);
        auto * injection = ggml_view_2d(ctx, scaled, rows - gate_rows, 1, scaled->nb[1], gate_rows * sizeof(float));
        ggml_set_output(silu);
        ggml_set_output(injection);
        graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, silu);
        ggml_build_forward_expand(graph, injection);
        BICORE_CHECK(graph->n_nodes == operations + 1 && graph->nodes[0] == raw);
        auto * spare = late_reader ? ggml_dup_tensor(ctx, raw) : nullptr;
        if (spare) {
            reader = ggml_dup(ctx, spare);
            ggml_set_output(reader);
            ggml_build_forward_expand(graph, reader);
        }

        const auto select = reinterpret_cast<ggml_webgpu_qwen4_hc_buft_v1_t>(
            ggml_backend_webgpu_reg_get_proc_address(&gpu.registry, GGML_WEBGPU_QWEN4_HC_BUFT_V1));
        BICORE_CHECK(select);
        auto * hc_buft = type == GGML_TYPE_BF16 ? select(&gpu.type, weight) : &gpu.type;
        BICORE_CHECK(hc_buft && (hc_buft != &gpu.type) == (type == GGML_TYPE_BF16));
        weights.reset(ggml_backend_buft_alloc_buffer(hc_buft, ggml_nbytes(weight) + 256));
        arena.reset(ggml_backend_buft_alloc_buffer(&gpu.type, 65536));
        BICORE_CHECK(weights && arena);
        const auto allocate = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, size_t offset) {
            auto * address = static_cast<char *>(ggml_backend_buffer_get_base(buffer)) + offset;
            BICORE_CHECK(ggml_backend_tensor_alloc(buffer, tensor, address) == GGML_STATUS_SUCCESS);
        };
        allocate(weights.get(), weight, 256);
        allocate(arena.get(), input, 4096 + 16);
        allocate(arena.get(), raw, 256 + 16);
        allocate(arena.get(), scaled, 256 + 16);
        allocate(arena.get(), silu, 2304 + 32);
        if (spare) {
            allocate(arena.get(), spare, 38000);
            allocate(arena.get(), reader, 40000);
        }
        BICORE_CHECK(ggml_backend_view_init(prefix) == GGML_STATUS_SUCCESS);
        BICORE_CHECK(ggml_backend_view_init(injection) == GGML_STATUS_SUCCESS);
    }
};

static void run(transfer_cases::Backend & gpu, Graph & fixture, unsigned expected_dispatches,
                unsigned expected_passes, unsigned expected_timestamps,
                std::function<void(const WGPUBindGroupImpl &)> observe = {}, uint64_t interval = 2000000) {
    commands = {};
    commands.timestamp_query_increment = interval;
    commands.on_direct_dispatch = std::move(observe);
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, fixture.graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    commands.on_direct_dispatch = {};
    if (commands.dispatches.size() != expected_dispatches || commands.executed != expected_dispatches) {
        throw std::runtime_error(std::string(ggml_get_name(fixture.weight)) + " of type " +
                                 ggml_type_name(fixture.weight->type) + " encoded " +
                                 std::to_string(commands.dispatches.size()) + " and executed " +
                                 std::to_string(commands.executed) + " dispatches, expected " +
                                 std::to_string(expected_dispatches));
    }
    BICORE_CHECK(commands.timestamp_pairs.size() == expected_timestamps && commands.pass_labels.size() == expected_passes);
}

static void require_unlabelled() {
    BICORE_CHECK(std::all_of(commands.pass_labels.begin(), commands.pass_labels.end(),
                             [](const std::string & label) { return label.empty(); }));
}

static void reset_params(webgpu_context & ctx, uint32_t slots) {
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, slots, 256);
}

static void check_comparison(transfer_cases::Backend & gpu, Graph & fixture,
                             const std::string & weight, const std::string & production, bool q8, uint32_t rounds = 16,
                             uint64_t interval = 2000000) {
    auto & ctx = gpu.context;
    webgpu_fusion_view_sources views(*fixture.graph);
    const auto planned = prepare(ctx, *fixture.graph, 0, views);
    BICORE_CHECK(planned && planned->bindings[1].buffer.Get() == planned->bindings[2].buffer.Get());
    const auto destination = planned->bindings[2].buffer.Get();
    unsigned production_writes = 0;
    unsigned scratch_writes = 0;
    const auto observe = [&](const WGPUBindGroupImpl & group) {
        BICORE_CHECK(group.bindings.size() == 4);
        const auto & out = group.bindings[2];
        const auto & uniform = group.bindings[3];
        std::array<uint32_t, 19> params{};
        std::memcpy(params.data(), uniform.buffer->bytes.data() + uniform.offset, sizeof(params));
        auto expected = planned->params;
        BICORE_CHECK(group.bindings[0].buffer == planned->bindings[0].buffer.Get());
        BICORE_CHECK(group.bindings[1].buffer == planned->bindings[1].buffer.Get());
        if (out.buffer == destination) {
            ++production_writes;
            BICORE_CHECK(out.offset == planned->bindings[2].offset);
        } else {
            ++scratch_writes;
            BICORE_CHECK(out.buffer == ctx->profile_hc_occupancy.scratch.Get());
            BICORE_CHECK(out.offset == 0 && out.size == 516 * sizeof(float));
            expected[2] = 0;
            expected[16] = 260;
        }
        BICORE_CHECK(params == expected);
    };
    const unsigned expected = 12 * rounds + 5;
    run(gpu, fixture, expected, 15, 13, observe, interval);
    BICORE_CHECK(production_writes == 1 && scratch_writes == expected - 1);
    BICORE_CHECK(ctx->profile_timestamp_query_count == 26);
    for (uint32_t i = 0; i < commands.timestamp_pairs.size(); ++i) {
        BICORE_CHECK(commands.timestamp_pairs[i] == std::make_pair(2 * i, 2 * i + 1));
    }
    BICORE_CHECK(commands.pass_labels[0] == "profile_hc_v2_warmup" &&
                commands.pass_labels[1] == "profile_hc_v2_warmup");
    constexpr std::array sequences{"aa", "abba", "baab"};
    constexpr std::array<std::string_view, 3> patterns{"8888", "8448", "4884"};
    size_t pass = 2;
    for (size_t sequence = 0; sequence < sequences.size(); ++sequence) {
        for (size_t index = 0; index < 4; ++index) {
            const std::string label = weight + sequences[sequence] + std::to_string(index) +
                "_r" + std::string(1, patterns[sequence][index]) + "_x" + std::to_string(rounds);
            BICORE_CHECK(commands.pass_labels[pass++] == label);
            BICORE_CHECK(ctx->shader_gpu_time_ms.contains(label));
        }
    }
    BICORE_CHECK(commands.pass_labels.back() == production);
    const auto r8 = commands.dispatches[0].pipeline;
    const auto r4 = commands.dispatches[2].pipeline;
    BICORE_CHECK(r8 != r4 && commands.dispatches.back().pipeline == (q8 ? r4 : r8));
    size_t dispatch = 0;
    size_t next_pass = 0;
    uint32_t invocations = 0;
    for (const auto command : commands.order) {
        if (command == 'D') {
            const auto & recorded = commands.dispatches[dispatch++];
            BICORE_CHECK(recorded.x == (recorded.pipeline == r4 ? 65u : 33u) && recorded.y == 1 && recorded.z == 1);
            ++invocations;
        } else if (command == 'E') {
            const auto & label = commands.pass_labels[next_pass++];
            const auto position = label.rfind("_x");
            const uint32_t expected = position != label.npos ? std::stoul(label.substr(position + 2)) :
                label == "profile_hc_v2_warmup" ? 2 : 1;
            BICORE_CHECK(invocations == expected);
            invocations = 0;
        }
    }
    BICORE_CHECK(dispatch == expected && next_pass == 15);
}

static void check_census(transfer_cases::Backend & gpu, Graph & fixture, const std::string & label, bool ba, bool q8) {
    auto & ctx = gpu.context;
    webgpu_fusion_view_sources views(*fixture.graph);
    const auto planned = prepare(ctx, *fixture.graph, 0, views);
    BICORE_CHECK(planned);
    unsigned scratch_writes = 0;
    unsigned production_writes = 0;
    run(gpu, fixture, 261, 5, 3, [&](const WGPUBindGroupImpl & group) {
        scratch_writes += group.bindings[2].buffer == ctx->profile_hc_occupancy.scratch.Get();
        production_writes += group.bindings[2].buffer == planned->bindings[2].buffer.Get();
    });
    BICORE_CHECK(scratch_writes == 260 && production_writes == 1);
    BICORE_CHECK((commands.pass_labels == std::vector<std::string>{
        "profile_hc_v2_warmup", "profile_hc_v2_warmup",
        label + (ba ? "ba0_r4_x128" : "ab0_r8_x128"),
        label + (ba ? "ba1_r8_x128" : "ab1_r4_x128"), "",
    }));
    const auto r8 = commands.dispatches[0].pipeline;
    const auto r4 = commands.dispatches[2].pipeline;
    BICORE_CHECK(commands.dispatches[4].pipeline == (ba ? r4 : r8) &&
                 commands.dispatches[132].pipeline == (ba ? r8 : r4) &&
                 commands.dispatches.back().pipeline == (q8 ? r4 : r8));
}

static void selected(transfer_cases::Backend & gpu, const std::filesystem::path & output) {
    Graph fixture(gpu);
    auto & ctx = gpu.context;
    auto & caps = ctx->global_ctx->capabilities;
    reset_params(ctx, 74);
    caps.min_subgroup_size = caps.max_subgroup_size = 16;
    run(gpu, fixture, 1, 1, 1);
    require_unlabelled();
    BICORE_CHECK(!ctx->profile_hc_occupancy.warm_ordinal);
    caps.max_subgroup_size = 32;
    run(gpu, fixture, 1, 1, 1);
    require_unlabelled();
    BICORE_CHECK(!ctx->profile_hc_occupancy.warm_ordinal);
    caps.min_subgroup_size = 32;
    reset_params(ctx, 14);
    run(gpu, fixture, 1, 1, 1);
    BICORE_CHECK(commands.pass_labels[0] == "profile_hc_v2_bf16_canonical_0_r8");
    BICORE_CHECK(!ctx->profile_hc_occupancy.warm_ordinal);
    reset_params(ctx, 74);

    check_comparison(gpu, fixture, "profile_hc_v2_bf16_warm_0_", "", false, 16, 65536u);
    BICORE_CHECK(ctx->profile_hc_occupancy.warm_level == 1 && ctx->profile_hc_occupancy.pending.empty());
    check_comparison(gpu, fixture, "profile_hc_v2_bf16_warm_0_", "", false, 32);
    BICORE_CHECK(ctx->profile_hc_occupancy.warm_level == 4 && ctx->profile_hc_occupancy.pending.empty());
    check_census(gpu, fixture, "profile_hc_v2_bf16_census_0_", false, false);
    BICORE_CHECK(ctx->profile_hc_occupancy.warm_ordinal);
    run(gpu, fixture, 1, 1, 1);
    require_unlabelled();

    Graph representative(gpu, false, GGML_TYPE_BF16, "blk.19.hc_ffn_down_inject.weight");
    for (const uint32_t rounds : {16u, 32u, 64u, 128u}) {
        check_comparison(gpu, representative, "profile_hc_v2_bf16_representative_39_",
                         rounds == 16 ? "profile_hc_v2_bf16_canonical_39_r8" : "", false, rounds, 65536u);
    }
    BICORE_CHECK(ctx->profile_hc_occupancy.representative_level[39] == 4 &&
                 ctx->profile_hc_occupancy.pending.empty());
    check_census(gpu, representative, "profile_hc_v2_bf16_census_39_", false, false);
    run(gpu, representative, 1, 1, 1);
    require_unlabelled();

    const auto context = ggml_webgpu_mat_context(ctx, fixture.weight, fixture.input, fixture.scaled);
    bool created = false;
    const auto canonical = ctx->shader_lib->get_hc_scale_silu_pipeline(context, created);
    BICORE_CHECK(canonical.pipeline && !created);
    const auto key = ctx->shader_lib->hc_occupancy_alternate_key(context);
    BICORE_CHECK(key);
    const auto candidate = ctx->shader_lib->get_hc_occupancy_alternate_pipeline(context, *key, created);
    BICORE_CHECK(candidate.pipeline && !created);
    std::ofstream reference(output / "hc-occupancy-profile-r8.wgsl");
    std::ofstream trial(output / "hc-occupancy-profile-r4.wgsl");
    BICORE_CHECK(bool(reference << canonical.pipeline.Get()->code) && bool(trial << candidate.pipeline.Get()->code));
}

static void q8_comparison(transfer_cases::Backend & gpu, const std::filesystem::path & output, uint32_t sg) {
    auto & ctx = gpu.context;
    ctx->profile_hc_occupancy = {};
    ctx->global_ctx->capabilities.min_subgroup_size = ctx->global_ctx->capabilities.max_subgroup_size = sg;
    reset_params(ctx, 74);
    Graph fixture(gpu, false, GGML_TYPE_Q8_0, "blk.0.hc_ffn_down_inject.weight");
    check_comparison(gpu, fixture, "profile_hc_v2_q8_0_warm_1_", "profile_hc_v2_q8_0_canonical_1_r4", true);
    check_census(gpu, fixture, "profile_hc_v2_q8_0_census_1_", true, true);
    const auto context = ggml_webgpu_mat_context(ctx, fixture.weight, fixture.input, fixture.scaled);
    const auto key = ctx->shader_lib->hc_occupancy_alternate_key(context);
    BICORE_CHECK(key);
    bool created = false;
    const auto r4 = ctx->shader_lib->get_hc_scale_silu_pipeline(context, created);
    const auto r8 = ctx->shader_lib->get_hc_occupancy_alternate_pipeline(context, *key, created);
    BICORE_CHECK(r4.pipeline && r8.pipeline && !created);
    const std::string name = "hc-occupancy-profile-q8-sg" + std::to_string(sg);
    std::ofstream canonical(output / (name + "-r4.wgsl"));
    std::ofstream comparison(output / (name + "-r8.wgsl"));
    BICORE_CHECK(bool(canonical << r4.pipeline.Get()->code) && bool(comparison << r8.pipeline.Get()->code));
}

enum class Mutation { rejected, overlap, reader, storage };

static void fallback(transfer_cases::Backend & gpu, Mutation mutation) {
    auto & ctx = gpu.context;
    // The HC buffer type belongs to this device. A fresh shader library
    // isolates pipeline attempts while keeping the device and buffer type live.
    ctx->profile_hc_occupancy = {};
    ctx->shader_lib = std::make_unique<ggml_webgpu_shader_lib>(ctx->global_ctx->device, ctx->global_ctx->instance,
                                                               ctx->global_ctx->optional_device);
    Graph fixture(gpu, mutation == Mutation::reader);
    reset_params(ctx, 74);
    const auto original_input = fixture.input->data;
    auto * hc_buft = fixture.weight->buffer->buft;
    unsigned attempts = 0;
    resources.before_compute_pipeline_create = [&](const std::string & name) {
        if (name.find("_profile_hc_k8192_u4_r4") == std::string::npos) {
            return;
        }
        ++attempts;
        switch (mutation) {
        case Mutation::rejected:
            inject = WGPUErrorType_Validation;
            break;
        case Mutation::overlap:
            fixture.input->data = fixture.raw->data;
            break;
        case Mutation::reader:
            fixture.reader->src[0] = fixture.raw;
            break;
        case Mutation::storage:
            fixture.weight->buffer->buft = &gpu.type;
            break;
        }
    };
    const unsigned expected = mutation == Mutation::overlap ? 3u : mutation == Mutation::reader ? 4u : 1u;
    run(gpu, fixture, expected, expected, expected);
    if (mutation == Mutation::rejected) {
        BICORE_CHECK(commands.pass_labels[0] == "profile_hc_v2_bf16_canonical_0_r8");
    } else {
        require_unlabelled();
    }
    resources.before_compute_pipeline_create = {};
    BICORE_CHECK(attempts == 1 && ctx->profile_hc_occupancy.warm_ordinal && inject == WGPUErrorType_NoError);
    const auto scopes = pushes;
    run(gpu, fixture, expected, expected, expected);
    require_unlabelled();
    BICORE_CHECK(pushes == scopes);
    fixture.input->data = original_input;
    fixture.weight->buffer->buft = hc_buft;
}

static void all(const std::filesystem::path & output) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & caps = gpu.context->global_ctx->capabilities;
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    caps.limits.maxComputeInvocationsPerWorkgroup = caps.limits.maxComputeWorkgroupSizeX = 256;
    caps.limits.minStorageBufferOffsetAlignment = 256;
    caps.limits.maxStorageBufferBindingSize = caps.limits.maxBufferSize = 8 * 1024 * 1024;
    gpu.context->global_ctx->vendor = "apple";
    gpu.type.iface.get_name = ggml_backend_webgpu_buffer_type_get_name;
    gpu.type.iface.alloc_buffer = ggml_backend_webgpu_buffer_type_alloc_buffer;
    gpu.type.iface.get_max_size = ggml_backend_webgpu_buffer_type_get_max_size;
    selected(gpu, output);
    for (const auto mutation : {Mutation::rejected, Mutation::overlap, Mutation::reader, Mutation::storage}) {
        fallback(gpu, mutation);
    }
    q8_comparison(gpu, output, 16);
    q8_comparison(gpu, output, 32);
}

} // namespace hc_occupancy_profile_cases
