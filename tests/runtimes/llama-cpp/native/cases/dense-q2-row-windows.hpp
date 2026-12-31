#pragma once

namespace dense_q2_row_windows {
struct RecordBuffer {
    ggml_backend_buffer backend{};
    ggml_backend_webgpu_buffer_context inner;
    RecordBuffer(webgpu_context & context, ggml_tensor * tensor, size_t offset)
        : inner(wgpu::Buffer::Acquire(new WGPUBufferImpl), "window fixture", context->global_ctx) {
        inner.buffer.Get()->logical_size = offset + ggml_nbytes(tensor);
        backend.context = &inner;
        backend.size = size_t(inner.buffer.GetSize());
        backend.iface.get_base = ggml_backend_webgpu_buffer_get_base;
        tensor->buffer = &backend;
        tensor->data = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(webgpu_ptr_base) + offset);
    }
};

static void run(uint32_t columns, uint32_t sg) {
    constexpr uint32_t k = 5120, m = 248320;
    auto context = recording_context();
    auto & caps = context->global_ctx->capabilities;
    auto & limits = caps.limits;
    limits.maxBufferSize = uint64_t{1} << 29;
    limits.maxStorageBufferBindingSize = uint64_t{1} << 27;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    limits.maxComputeInvocationsPerWorkgroup = 256;
    limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupStorageSize = 16384;
    limits.maxStorageBuffersPerShaderStage = 8;
    limits.maxBindingsPerBindGroup = 16;
    limits.maxUniformBuffersPerShaderStage = 8;
    limits.maxUniformBufferBindingSize = 65536;
    caps.supports_subgroups = sg != 0;
    caps.min_subgroup_size = caps.max_subgroup_size = sg;
    context->param_arena.init(context->global_ctx->device, 128, 64 + ggml_webgpu_param_slot_safety_margin(limits), 256);
    auto memory = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ggml_init({65536, nullptr, true}), ggml_free);
    auto * weight = ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q2_0, k, m);
    auto * input = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, k, columns);
    auto * logits = ggml_mul_mat(memory.get(), weight, input);
    if (columns == 1) {
        // A one-column GGML view can have a larger inactive column stride.
        input->nb[1] += 16384;
        logits->nb[1] += 16384;
    }
    RecordBuffer shader_weights(context, weight, 256);
    RecordBuffer shader_input(context, input, 4);
    RecordBuffer shader_output(context, logits, 16);
    const auto plan = ggml_webgpu_dense_q2_row_plan(logits, limits);
    ggml_backend_device device{};
    ggml_backend_webgpu_device_context device_context{context->global_ctx, "recording device", ""};
    device.context = &device_context;
    BICORE_CHECK(plan);
    BICORE_CHECK(ggml_backend_webgpu_device_supports_op(&device, logits));
    BICORE_CHECK(ggml_webgpu_dense_q2_bindings_fit(logits, context->global_ctx, true));
    BICORE_CHECK(plan->weight_rows_per_binding == 93200);
    BICORE_CHECK(plan->columns_per_binding == (columns <= 4 ? 1u : std::min(135u, columns)));
    auto smaller = limits;
    smaller.maxBufferSize = ggml_nbytes(logits) - 1;
    BICORE_CHECK(!ggml_webgpu_dense_q2_row_plan(logits, smaller));
    auto single = limits;
    single.maxStorageBufferBindingSize = single.maxBufferSize;
    BICORE_CHECK(!ggml_webgpu_dense_q2_row_plan(logits, single));

    // Invalid resident ranges and unavailable large weights stay off the path.
    const auto base = shader_weights.backend.iface.get_base;
    shader_weights.backend.iface.get_base = nullptr;
    BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, logits));
    shader_weights.backend.iface.get_base = base;
    shader_weights.inner.buffer.Get()->logical_size -= 4;
    BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, logits));
    shader_weights.inner.buffer.Get()->logical_size += 4;
    const auto offset = weight->data;
    weight->data = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(offset) + 18);
    BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, logits));
    weight->data = offset;
    const auto src_buffer = input->buffer;
    const auto src_data = input->data;
    input->buffer = logits->buffer;
    input->data = logits->data;
    BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, logits));
    input->buffer = src_buffer;
    input->data = src_data;
    auto root = *input;
    input->view_src = &root;
    input->buffer = nullptr;
    input->data = nullptr;
    BICORE_CHECK(ggml_backend_webgpu_device_supports_op(&device, logits));
    BICORE_CHECK(!ggml_webgpu_dense_q2_bindings_fit(logits, context->global_ctx, true));
    *input = root;
    BICORE_CHECK(ggml_prec_set_src(logits, GGML_PREC_F32, 1));
    BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, logits));
    BICORE_CHECK(ggml_prec_set_src(logits, GGML_PREC_UNDEFINED, 1));
    BICORE_CHECK(ggml_backend_webgpu_device_supports_op(&device, logits));
    if (columns == 1) {
        // An F32 logits tensor still needs an F32 input to the bounded projection.
        auto * bf16_input = ggml_new_tensor_2d(memory.get(), GGML_TYPE_BF16, k, columns);
        auto * bf16_projection = ggml_mul_mat(memory.get(), weight, bf16_input);
        BICORE_CHECK(bf16_projection->type == GGML_TYPE_F32);
        BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, bf16_projection));

        // A prefill microbatch without requested logits still reaches the scheduler.
        auto * empty_input = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, k, 0);
        auto * empty_logits = ggml_mul_mat(memory.get(), weight, empty_input);
        BICORE_CHECK(ggml_backend_webgpu_device_supports_op(&device, empty_logits));
        weight->buffer = nullptr;
        BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, empty_logits));
        weight->buffer = &shader_weights.backend;
        auto * scale = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 1);
        auto * scaled_logits = ggml_mul_mat_ext(memory.get(), weight, input, nullptr, scale);
        BICORE_CHECK(!ggml_backend_webgpu_device_supports_op(&device, scaled_logits));

        commands = {};
        auto * empty_graph = ggml_new_graph_custom(memory.get(), 16, false);
        ggml_build_forward_expand(empty_graph, empty_logits);
        BICORE_CHECK(empty_graph->n_nodes == 1 && empty_graph->nodes[0] == empty_logits);
        webgpu_fusion_view_sources empty_views(*empty_graph);
        int empty_consumes = 1;
        BICORE_CHECK(!ggml_webgpu_encode(context, empty_graph, 0, empty_views, empty_consumes));
        BICORE_CHECK(commands.dispatches.empty());
    }
    commands = {};
    context->bind_group_cache.begin_graph(0);
    context->batch_compute_passes = false;
    // The largest configured case can follow a nearly full batch.
    if (columns == 512) {
        for (unsigned index = 0; index < 63; ++index) {
            context->param_arena.alloc_slot(16 * sizeof(uint32_t));
        }
    }
    auto * graph = ggml_new_graph_custom(memory.get(), 16, false);
    ggml_build_forward_expand(graph, logits);
    BICORE_CHECK(graph->n_nodes == 1 && graph->nodes[0] == logits);
    webgpu_fusion_view_sources views(*graph);
    int consumes = 1;
    const auto result = ggml_webgpu_encode(context, graph, 0, views, consumes);
    BICORE_CHECK(result && consumes == 1);
    BICORE_CHECK(result->num_kernels == plan->dispatches && commands.dispatches.size() == result->num_kernels);
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(commands.timestamp_pairs.size() == result->num_kernels);
#endif
    const auto & slots = context->bind_group_cache.slots;
    BICORE_CHECK(slots.size() == result->num_kernels);
    const auto & pipeline = slots.front().pipeline;
    const auto verify_buffer = [&](const auto & binding, const RecordBuffer & expected) {
        BICORE_CHECK(binding.buffer.Get() == expected.inner.buffer.Get());
        BICORE_CHECK(binding.offset % 256 == 0 && binding.size % 4 == 0);
        BICORE_CHECK(binding.offset + binding.size <= expected.backend.size);
        BICORE_CHECK(binding.size <= limits.maxStorageBufferBindingSize);
    };
    uint32_t next_row = 0;
    uint32_t next_column = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto & slot = slots[i];
        const auto & launch = commands.dispatches[i];
        BICORE_CHECK(slot.pipeline.Get() == pipeline.Get() && launch.pipeline == pipeline.Get()->id);
        BICORE_CHECK(slot.bindings.size() == 4);
        verify_buffer(slot.bindings[0], shader_weights);
        verify_buffer(slot.bindings[1], shader_input);
        verify_buffer(slot.bindings[2], shader_output);
        std::array<uint32_t, 17> words{};
        std::memcpy(words.data(), context->param_arena.upload_data.data() + slot.bindings[3].offset, sizeof(words));
        const auto row = (slot.bindings[0].offset - 256) / weight->nb[1];
        const auto col = slot.bindings[1].offset / (k * sizeof(float));
        BICORE_CHECK(words[0] == 0 && words[1] == 1 && words[2] == 4 + row && words[5] == k);
        BICORE_CHECK(words[3] <= plan->weight_rows_per_binding && words[4] <= plan->columns_per_binding);
        BICORE_CHECK(row == next_row && col == next_column && words[3] && words[4]);
        BICORE_CHECK(slot.bindings[0].size == words[3] * weight->nb[1]);
        BICORE_CHECK(slot.bindings[2].offset == col * m * sizeof(float));
        BICORE_CHECK(slot.bindings[1].size == 4 + words[4] * k * sizeof(float));
        BICORE_CHECK(slot.bindings[2].size == 16 + words[4] * m * sizeof(float));
        BICORE_CHECK(row + words[3] <= m && col + words[4] <= columns);
        BICORE_CHECK(words[16] == (plan->use_matvec ? 0u : m));
        next_row += words[3];
        if (next_row == m) {
            next_row = 0;
            next_column += words[4];
        }
    }
    BICORE_CHECK(next_row == 0 && next_column == columns);
    context->bind_group_cache.end_graph();
}

static void all() {
    for (const uint32_t columns : {1u, 4u, 5u, 135u, 136u, 512u}) {
        run(columns, 32);
    }
    run(1, 0);
}
} // namespace dense_q2_row_windows
