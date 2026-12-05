#pragma once

namespace fwht_sign_cases {
enum class path {
    plain,
    reused,
    view,
    exposed,
    raw_product,
    raw_reshape,
    reader_product,
    reader_reshape,
    late_product,
    late_reshape,
    late_source,
    changed_source,
    changed_sign,
    rejected,
    output_alias,
    sign_alias,
    precision,
    no_hint,
    shared_limit,
    binding_limit,
    split,
};

static void exercise(path mode, const std::filesystem::path & capture, int64_t tokens = 90, int64_t width = 5120) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    auto & global = *gpu.context->global_ctx;
    auto & limits = global.capabilities.limits;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxStorageBuffersPerShaderStage = 8;
    limits.maxUniformBuffersPerShaderStage = 12;
    limits.maxBindingsPerBindGroup = 1000;
    limits.maxUniformBufferBindingSize = 65536;
    const transfer_cases::Memory weights(ggml_init({65536, nullptr, true}), ggml_free);
    const transfer_cases::Memory scratch(ggml_init({256 * 1024, nullptr, true}), ggml_free);
    auto * ctx = scratch.get();
    auto * rotation = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 1024, 1024);
    ggml_tensor * weight_input;
    if (mode == path::view) {
        auto * input_bank = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width * tokens + 4);
        weight_input =
            ggml_reshape_2d(weights.get(), ggml_view_1d(weights.get(), input_bank, width * tokens, 16), width, tokens);
    } else {
        weight_input = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, width, tokens);
    }
    auto * sign_bank = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width + 3);
    auto * signs = ggml_view_1d(weights.get(), sign_bank, width, 12);
    auto * replacement = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, width, tokens);
    auto * replacement_sign = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    ggml_backend_buffer_set_usage(storage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const bool reused = mode == path::reused || mode == path::late_source;
    auto * input = reused ? ggml_dup(ctx, weight_input) : weight_input;
    auto * product = ggml_mul(ctx, input, signs);
    auto * reshaped = ggml_reshape_2d(ctx, product, 1024, width / 1024 * tokens);
    auto * output = ggml_mul_mat(ctx, rotation, reshaped);
    ggml_set_output(output);
    if (mode != path::no_hint) {
        ggml_mul_mat_set_hint(output, GGML_HINT_SRC0_IS_HADAMARD);
    }
    if (mode == path::precision) {
        BICORE_CHECK(ggml_prec_set_acc(output, GGML_PREC_F32));
    }
    if (mode == path::exposed) {
        ggml_set_output(product);
    }
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    const int stop = graph->n_nodes;
    auto * observed =
        mode == path::raw_reshape || mode == path::reader_reshape || mode == path::late_reshape ? reshaped : product;
    ggml_tensor * late = nullptr;
    if (mode == path::raw_product || mode == path::raw_reshape) {
        auto * raw = ggml_view_tensor(ctx, observed);
        BICORE_CHECK(!raw->src[0]);
        ggml_build_forward_expand(graph, ggml_dup(ctx, raw));
    } else if (mode == path::reader_product || mode == path::reader_reshape) {
        ggml_build_forward_expand(graph, ggml_dup(ctx, observed));
    } else if (mode == path::late_product || mode == path::late_reshape || mode == path::late_source) {
        auto * compatible = mode == path::late_reshape
                                ? ggml_reshape_2d(weights.get(), replacement, 1024, width / 1024 * tokens)
                                : replacement;
        late = ggml_dup(ctx, compatible);
        ggml_build_forward_expand(graph, late);
    }
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(ggml_gallocr_new(&gpu.type),
                                                                          ggml_gallocr_free);
    BICORE_CHECK(allocator && ggml_gallocr_alloc_graph(allocator.get(), graph));
    if (reused) {
        BICORE_CHECK(ggml_webgpu_tensor_equal(input, product));
    }
    if (mode == path::output_alias) {
        output->buffer = input->buffer;
        output->data = input->data;
    } else if (mode == path::sign_alias) {
        signs->view_src = nullptr;
        signs->view_offs = 0;
        signs->buffer = product->buffer;
        signs->data = product->data;
    } else if (mode == path::shared_limit) {
        limits.maxComputeWorkgroupStorageSize = 4095;
    } else if (mode == path::binding_limit) {
        limits.maxStorageBuffersPerShaderStage = 2;
    }
    if (late) {
        on_wait_once = [&] { late->src[0] = mode == path::late_source ? input : observed; };
    } else if (mode == path::changed_source) {
        on_wait_once = [&] { product->src[0] = replacement; };
    } else if (mode == path::changed_sign || mode == path::rejected) {
        if (mode == path::rejected) {
            inject = WGPUErrorType_Validation;
        }
        on_wait_once = [&] { product->src[1] = replacement_sign; };
    }
    const int first = int(std::find(graph->nodes, graph->nodes + stop, product) - graph->nodes);
    BICORE_CHECK(stop - first == 3);
    auto slice = ggml_graph_view(graph, first, stop);
    commands = {};
    if (mode == path::split) {
        auto multiply = ggml_graph_view(graph, first, first + 2);
        auto transform = ggml_graph_view(graph, first + 2, stop);
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &multiply) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &transform) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
    } else {
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
    }
    BICORE_CHECK(!on_wait_once);
    const bool fused = (mode == path::plain || mode == path::reused || mode == path::view) && width == 5120 &&
                       (tokens == 90 || tokens == 128);
    BICORE_CHECK(commands.dispatches.size() == (fused ? 1 : 2));
    BICORE_CHECK(commands.executed == commands.dispatches.size());
    const auto & slot = gpu.context->bind_group_cache.slots.front();
    if (!fused && mode == path::plain && tokens == 1 && !capture.empty()) {
        const auto last =
            std::find_if(gpu.context->bind_group_cache.slots.begin(), gpu.context->bind_group_cache.slots.end(),
                         [&](const auto & value) {
                             return value.group && value.group.Get()->id == commands.dispatches.back().group;
                         });
        BICORE_CHECK(last != gpu.context->bind_group_cache.slots.end() &&
                     last->pipeline.Get()->name == "mul_mat_fwht_1024_f32_half_input_wg128");
        std::filesystem::create_directories(capture);
        std::ofstream(capture / "ordinary-fwht.wgsl") << last->pipeline.Get()->code;
    }
    if (fused) {
        BICORE_CHECK(slot.pipeline.Get()->name == "fwht_1024_mul_f32_half_input_wg128" && slot.bindings.size() == 4);
        BICORE_CHECK(commands.dispatches[0].x == uint32_t(width / 1024 * tokens) && commands.dispatches[0].y == 1 &&
                     commands.dispatches[0].z == 1);
        std::array<uint32_t, 4> params;
        const auto & uniform = slot.bindings.back();
        std::memcpy(params.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(params));
        BICORE_CHECK(params[0] == ggml_webgpu_tensor_misalignment(gpu.context, input) / sizeof(float));
        BICORE_CHECK(params[1] == ggml_webgpu_tensor_misalignment(gpu.context, output) / sizeof(float));
        BICORE_CHECK(params[2] == 3 && params[3] == 5);
        BICORE_CHECK(slot.bindings[0].buffer.Get() == ggml_webgpu_tensor_buf(input).Get() &&
                     slot.bindings[2].buffer.Get() == ggml_webgpu_tensor_buf(signs).Get());
        if (!capture.empty()) {
            std::filesystem::create_directories(capture);
            const auto tag = std::string(reused               ? "reused-"
                                         : mode == path::view ? "view-"
                                                              : "plain-") +
                             std::to_string(tokens);
            std::ofstream(capture / (tag + ".wgsl")) << slot.pipeline.Get()->code;
            std::ofstream file(capture / (tag + ".params"), std::ios::binary);
            file.write(reinterpret_cast<const char *>(params.data()), sizeof(params));
            BICORE_CHECK(bool(file));
        }
        const auto before = created;
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == 1 && created == before);
    } else if (mode == path::changed_source || mode == path::changed_sign || mode == path::rejected) {
        const auto * current = mode == path::changed_source ? replacement : replacement_sign;
        const size_t binding = mode == path::changed_source ? 0 : 1;
        BICORE_CHECK(slot.bindings[binding].buffer.Get() == ggml_webgpu_tensor_buf(current).Get() &&
                     slot.bindings[binding].offset == ggml_webgpu_tensor_align_offset(gpu.context, current));
    } else if (late) {
        const auto before = created;
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, &slice) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == 2 && created == before);
    }
}

static void all(const std::filesystem::path & capture) {
    exercise(path::plain, capture);
    exercise(path::reused, capture, 128);
    exercise(path::view, capture);
    exercise(path::plain, capture, 1);
    exercise(path::plain, {}, 89);
    exercise(path::plain, {}, 90, 6144);
    for (const auto mode :
         {path::exposed, path::raw_product, path::raw_reshape, path::reader_product, path::reader_reshape,
          path::late_product, path::late_reshape, path::late_source, path::changed_source, path::changed_sign,
          path::rejected, path::output_alias, path::sign_alias, path::precision, path::no_hint, path::shared_limit,
          path::binding_limit, path::split}) {
        exercise(mode, {});
    }
}
} // namespace fwht_sign_cases
