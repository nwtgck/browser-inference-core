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
    ggml_tensor * reader = nullptr;
    ggml_cgraph * graph;

    explicit Graph(transfer_cases::Backend & gpu, bool late_reader = false) {
        BICORE_CHECK(memory);
        auto * ctx = memory.get();
        weight = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, input_width, rows);
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_width, 1);
        raw = ggml_mul_mat(ctx, weight, input);
        scaled = ggml_scale(ctx, raw, 0.25f);
        auto * prefix = ggml_view_2d(ctx, scaled, gate_rows, 1, scaled->nb[1], 0);
        auto * silu = ggml_silu(ctx, prefix);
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
        auto * hc_buft = select(&gpu.type, weight);
        BICORE_CHECK(hc_buft && hc_buft != &gpu.type);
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

static void run(transfer_cases::Backend & gpu, Graph & fixture, unsigned expected) {
    commands = {};
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, fixture.graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
    BICORE_CHECK(commands.timestamp_pairs.size() == expected && commands.pass_labels.size() == expected);
}

static void require_unlabelled() {
    BICORE_CHECK(std::all_of(commands.pass_labels.begin(), commands.pass_labels.end(),
                             [](const std::string & label) { return label.empty(); }));
}

static void reset_params(webgpu_context & ctx, uint32_t slots) {
    ctx->param_arena.cleanup();
    ctx->param_arena.init(ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES, slots, 256);
}

static void selected(transfer_cases::Backend & gpu, const std::filesystem::path & output) {
    Graph fixture(gpu);
    auto & ctx = gpu.context;
    auto & caps = ctx->global_ctx->capabilities;
    reset_params(ctx, 74);
    caps.min_subgroup_size = caps.max_subgroup_size = 16;
    run(gpu, fixture, 1);
    require_unlabelled();
    BICORE_CHECK(!ctx->profile_hc_occupancy_attempted);
    caps.max_subgroup_size = 32;
    run(gpu, fixture, 1);
    require_unlabelled();
    BICORE_CHECK(!ctx->profile_hc_occupancy_attempted);
    caps.min_subgroup_size = 32;
    reset_params(ctx, 14);
    run(gpu, fixture, 1);
    require_unlabelled();
    BICORE_CHECK(!ctx->profile_hc_occupancy_attempted);
    reset_params(ctx, 74);

    webgpu_fusion_view_sources views(*fixture.graph);
    const auto planned = prepare(ctx, *fixture.graph, 0, views);
    BICORE_CHECK(planned && planned->bindings[1].buffer.Get() == planned->bindings[2].buffer.Get());
    run(gpu, fixture, 15);
    BICORE_CHECK(ctx->profile_hc_occupancy_attempted && ctx->profile_timestamp_query_count == 30);
    constexpr std::array<const char *, 15> labels{
        "profile_hc_k8192_m260_warm_r8",  "profile_hc_k8192_m260_warm_r4",  "profile_hc_k8192_m260_aa0_r8",
        "profile_hc_k8192_m260_aa1_r8",   "profile_hc_k8192_m260_aa2_r8",   "profile_hc_k8192_m260_aa3_r8",
        "profile_hc_k8192_m260_abba0_r8", "profile_hc_k8192_m260_abba1_r4", "profile_hc_k8192_m260_abba2_r4",
        "profile_hc_k8192_m260_abba3_r8", "profile_hc_k8192_m260_baab0_r4", "profile_hc_k8192_m260_baab1_r8",
        "profile_hc_k8192_m260_baab2_r8", "profile_hc_k8192_m260_baab3_r4", "",
    };
    const auto upload = std::find_if(commands.writes.begin(), commands.writes.end(), [&](const auto & write) {
        return write.buffer == ctx->param_arena.buffer.Get() && write.offset == 0;
    });
    BICORE_CHECK(upload != commands.writes.end());
    const auto r8 = commands.dispatches.front().pipeline;
    const auto r4 = commands.dispatches[1].pipeline;
    BICORE_CHECK(r8 != r4);
    for (uint32_t i = 0; i < labels.size(); ++i) {
        const bool trial = std::string_view(labels[i]).ends_with("_r4");
        const auto & dispatch = commands.dispatches[i];
        BICORE_CHECK(dispatch.pipeline == (trial ? r4 : r8) && dispatch.x == (trial ? 65u : 33u));
        BICORE_CHECK(dispatch.y == 1 && dispatch.z == 1);
        BICORE_CHECK(commands.pass_labels[i] == labels[i] &&
                     commands.timestamp_pairs[i] == std::make_pair(2 * i, 2 * i + 1));
        if (i + 1 < labels.size()) {
            BICORE_CHECK(ctx->shader_gpu_time_ms.contains(labels[i]));
        }
        const auto offset = i * ctx->param_arena.slot_stride;
        BICORE_CHECK(upload->bytes.size() >= offset + sizeof(planned->params));
        BICORE_CHECK(std::memcmp(upload->bytes.data() + offset, planned->params.data(), sizeof(planned->params)) == 0);
    }
    run(gpu, fixture, 1);
    require_unlabelled();
    BICORE_CHECK(commands.dispatches.front().pipeline == r8);

    const auto context = ggml_webgpu_mat_context(ctx, fixture.weight, fixture.input, fixture.scaled);
    bool created = false;
    const auto canonical = ctx->shader_lib->get_hc_scale_silu_pipeline(context, created);
    BICORE_CHECK(canonical.pipeline && canonical.pipeline.Get()->id == r8 && !created);
    const auto candidate = ctx->shader_lib->get_hc_occupancy_r4_pipeline(context, created);
    BICORE_CHECK(candidate.pipeline && candidate.pipeline.Get()->id == r4 && !created);
    std::ofstream reference(output / "hc-occupancy-profile-r8.wgsl");
    std::ofstream trial(output / "hc-occupancy-profile-r4.wgsl");
    BICORE_CHECK(bool(reference << canonical.pipeline.Get()->code) && bool(trial << candidate.pipeline.Get()->code));
}

enum class Mutation { rejected, overlap, reader, storage };

static void fallback(transfer_cases::Backend & gpu, Mutation mutation) {
    auto & ctx = gpu.context;
    // The HC buffer type belongs to this device. A fresh shader library
    // isolates pipeline attempts while keeping the device and buffer type live.
    ctx->profile_hc_occupancy_attempted = false;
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
    run(gpu, fixture, expected);
    require_unlabelled();
    resources.before_compute_pipeline_create = {};
    BICORE_CHECK(attempts == 1 && ctx->profile_hc_occupancy_attempted && inject == WGPUErrorType_NoError);
    const auto scopes = pushes;
    run(gpu, fixture, expected);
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
}

} // namespace hc_occupancy_profile_cases
