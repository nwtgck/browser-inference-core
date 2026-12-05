namespace indexed_decode_cases {

static void check_bounds(ggml_webgpu_shader_lib_context candidate, bool full_bank) {
    const auto accepted = [&](const auto & value) { return ggml_webgpu_id_subgroup_size(value) != 0; };
    BICORE_CHECK(accepted(candidate));
    auto invalid = candidate;
    invalid.indexed_prefix_bytes[0] = 1;
    BICORE_CHECK(!accepted(invalid));
    invalid = candidate;
    invalid.indexed_binding_bytes[0]--;
    BICORE_CHECK(!accepted(invalid));
    invalid = candidate;
    invalid.indexed_buffer_remaining[1]--;
    BICORE_CHECK(!accepted(invalid));
    invalid = candidate;
    invalid.max_workgroups_per_dim = 1;
    BICORE_CHECK(!accepted(invalid));
    invalid = candidate;
    invalid.max_wg_size = 127;
    BICORE_CHECK(!accepted(invalid));
    invalid = candidate;
    invalid.supports_subgroups = false;
    BICORE_CHECK(!accepted(invalid));
    invalid = candidate;
    auto copied = *candidate.src0;
    copied.nb[2] -= copied.nb[0];
    invalid.src0 = &copied;
    BICORE_CHECK(!accepted(invalid));
    copied = *candidate.src0;
    copied.ne[0] -= ggml_blck_size(copied.type);
    auto activations = *candidate.src1;
    activations.ne[0] = copied.ne[0];
    invalid.src1 = &activations;
    BICORE_CHECK(!accepted(invalid));
    if (candidate.src0->type == GGML_TYPE_IQ3_S)
        return;
    invalid = candidate;
    copied = *candidate.src0;
    if (full_bank) {
        invalid.src0 = &copied;
        --copied.ne[2];
        BICORE_CHECK(!accepted(invalid));
        ++copied.ne[2];
    } else if (copied.type == GGML_TYPE_MXFP4) {
        copied.ne[2] = 32;
    } else {
        copied.ne[2] = copied.ne[0] == 2560 ? 512 : 128;
    }
    const uint64_t full_weights = candidate.indexed_prefix_bytes[0] + ggml_nbytes(&copied);
    invalid.src0 = &copied;
    invalid.indexed_binding_bytes[0] = full_weights;
    invalid.indexed_buffer_remaining[0] = full_weights;
    invalid.max_storage_binding_bytes = full_weights;
    BICORE_CHECK(accepted(invalid));
    invalid.max_storage_binding_bytes--;
    BICORE_CHECK(!accepted(invalid));
    if (copied.type == GGML_TYPE_IQ1_S || copied.type == GGML_TYPE_IQ1_M) {
        invalid.max_storage_binding_bytes = 128u * 1024 * 1024;
        BICORE_CHECK(accepted(invalid) == (copied.type == GGML_TYPE_IQ1_S));
    }
}

static void check_provider(ggml_type quant, int64_t k, int64_t input_rows, uint32_t sg_min, uint32_t sg_max,
                           bool independent, int64_t rows = 2304, int64_t selected = 8, int64_t experts = 16,
                           uint32_t rows_per_subgroup = 4, uint32_t activation_prefix = 0, uint32_t tokens = 1,
                           bool split = false) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const bool full_bank = experts >= 256;
    const auto max_buffer = (full_bank ? 1024u : 128u) * 1024 * 1024;
    const auto prefixes = quant == GGML_TYPE_Q4_K ? std::array<uint32_t, 4>{144, 16, 12, 20}
                                                  : std::array<uint32_t, 4>{0, activation_prefix, 0, 0};
    auto & caps = gpu.context->global_ctx->capabilities;
    caps.supports_subgroups = sg_min != 0;
    caps.min_subgroup_size = sg_min;
    caps.max_subgroup_size = sg_max;
    caps.limits.maxStorageBufferBindingSize = split ? 128u * 1024 * 1024 : max_buffer;
    caps.limits.maxBufferSize = max_buffer;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t type) -> size_t {
        const auto & state = *static_cast<const transfer_cases::Backend *>(type->context);
        return state.context->global_ctx->capabilities.limits.maxBufferSize;
    };
    transfer_cases::Memory memory(ggml_init({256 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * weights = ggml_new_tensor_3d(memory.get(), quant, k, rows, experts);
    auto * input = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, k, input_rows, tokens);
    auto * ids = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, selected, tokens);
    if (tokens > 1) {
        // Preserve the padded physical layout of an argsort top-k ID view.
        ids->nb[1] = experts * sizeof(int32_t);
        ids->nb[2] = ids->nb[3] = ids->nb[1] * tokens;
    }
    auto * scale = ggml_needs_scale(quant) ? ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, experts) : nullptr;
    auto * result = ggml_mul_mat_id_ext(memory.get(), weights, input, ids, scale, nullptr);
    const std::array<ggml_tensor *, 4> tensors{weights, input, ids, result};
    std::vector<transfer_cases::Buffer> storage;
    std::array<ggml_backend_buffer, 4> logical_buffers{};
    std::vector<ggml_backend_webgpu_buffer_context> logical_contexts;
    if (full_bank)
        logical_contexts.reserve(tensors.size());
    ggml_webgpu_shader_lib_context decision{};
    decision.src0 = weights;
    decision.src1 = input;
    decision.src2 = ids;
    decision.dst = result;
    decision.supports_subgroups = caps.supports_subgroups;
    decision.max_wg_size = caps.limits.maxComputeInvocationsPerWorkgroup;
    decision.max_workgroups_per_dim = caps.limits.maxComputeWorkgroupsPerDimension;
    decision.max_storage_binding_bytes = caps.limits.maxStorageBufferBindingSize;
    decision.indexed_extra_weight_bindings = split ? 1 : 0;
    decision.min_subgroup_size = sg_min;
    decision.max_subgroup_size = sg_max;
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        const size_t bytes = ggml_nbytes(tensor) + prefixes[i];
        if (full_bank) {
            // The recorder checks bound ranges without allocating model weights.
            auto * raw = new WGPUBufferImpl;
            raw->logical_size = bytes;
            raw->usage = WGPUBufferUsage_Storage;
            logical_contexts.emplace_back(wgpu::Buffer::Acquire(raw), "full expert bank", gpu.context->global_ctx);
            auto & logical = logical_buffers[i];
            logical.buft = &gpu.type;
            logical.iface.get_base = ggml_backend_webgpu_buffer_get_base;
            logical.context = &logical_contexts.back();
            logical.size = bytes;
            tensor->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + prefixes[i]);
            tensor->buffer = &logical;
        } else {
            const size_t allocation_bytes = ggml_backend_buft_get_alloc_size(&gpu.type, tensor);
            storage.emplace_back(ggml_backend_buft_alloc_buffer(&gpu.type, allocation_bytes), ggml_backend_buffer_free);
            BICORE_CHECK(storage.back());
            BICORE_CHECK(ggml_backend_tensor_alloc(storage.back().get(), tensor,
                                                   ggml_backend_buffer_get_base(storage.back().get())) ==
                         GGML_STATUS_SUCCESS);
        }
        decision.indexed_prefix_bytes[i] = prefixes[i];
        decision.indexed_binding_bytes[i] = bytes;
        decision.indexed_buffer_remaining[i] = bytes;
    }
    if (scale) {
        storage.emplace_back(
            ggml_backend_buft_alloc_buffer(&gpu.type, ggml_backend_buft_get_alloc_size(&gpu.type, scale)),
            ggml_backend_buffer_free);
        BICORE_CHECK(storage.back());
        BICORE_CHECK(ggml_backend_tensor_alloc(storage.back().get(), scale,
                                               ggml_backend_buffer_get_base(storage.back().get())) ==
                     GGML_STATUS_SUCCESS);
    }
    if (independent) {
        if (split) {
            BICORE_CHECK(ggml_webgpu_id_subgroup_size(decision) == sg_max);
        } else {
            check_bounds(decision, full_bank);
        }
        if (tokens > 1) {
            auto invalid = decision;
            auto view = *ids;
            invalid.src2 = &view;
            view.nb[1]++;
            BICORE_CHECK(ggml_webgpu_id_subgroup_size(invalid) == 0);
            view.nb[1] = sizeof(int32_t);
            BICORE_CHECK(ggml_webgpu_id_subgroup_size(invalid) == 0);
            invalid = decision;
            invalid.indexed_binding_bytes[2] -= sizeof(int32_t);
            BICORE_CHECK(ggml_webgpu_id_subgroup_size(invalid) == 0);
            invalid = decision;
            auto output = *result;
            invalid.dst = &output;
            output.nb[2] += sizeof(float);
            BICORE_CHECK(ggml_webgpu_id_subgroup_size(invalid) == 0);
        }
    } else {
        BICORE_CHECK(ggml_webgpu_id_subgroup_size(decision) == 0);
    }
    auto * graph = ggml_new_graph_custom(memory.get(), 16, false);
    ggml_build_forward_expand(graph, result);
    if (full_bank && independent && tokens == 1) {
        auto & limit = caps.limits.maxStorageBufferBindingSize;
        limit = ggml_nbytes(weights);
        BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, result));
        --limit;
        BICORE_CHECK(!ggml_backend_dev_supports_op(&gpu.device, result));
        limit = decision.indexed_binding_bytes[0];
    }
    commands = {};
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    if (tokens > 1 && !independent) {
        BICORE_CHECK(commands.dispatches.size() == 2);
        BICORE_CHECK(gpu.context->bind_group_cache.slots.front().pipeline.Get()->name.starts_with("mul_mat_id_gather"));
        return;
    }
    BICORE_CHECK(commands.dispatches.size() == (scale ? 2 : 1));
    const auto & dispatch = commands.dispatches.front();
    const uint32_t rows_per_group = independent ? rows_per_subgroup * (128 / sg_max) : 4;
    BICORE_CHECK(dispatch.x == CEIL_DIV(rows, rows_per_group) * selected * tokens && dispatch.y == 1 && dispatch.z == 1);
    const auto & cached = gpu.context->bind_group_cache.slots.front();
    const auto & pipeline = *cached.pipeline.Get();
    BICORE_CHECK((pipeline.name.find("_independent_sg" + std::to_string(sg_max)) != std::string::npos) == independent);
    BICORE_CHECK((pipeline.name.find("_r8") != std::string::npos) == (rows_per_subgroup == 8));
    BICORE_CHECK((pipeline.name.find("_short_batch") != std::string::npos) == (tokens > 1));
    BICORE_CHECK(cached.bindings.size() == (split ? 6 : 5));
    const bool exact_iq2 = quant == GGML_TYPE_IQ2_S && independent;
    BICORE_CHECK((pipeline.code.find("let qs_pair = load_u16_at_src0(block_byte_base + 2u + half_offset);") !=
                  std::string::npos) == exact_iq2);
    if (quant == GGML_TYPE_IQ2_S) {
        const auto & shader = pipeline.code;
        BICORE_CHECK((shader.find("let qs_w = load_u32_at_src0(block_byte_base + 2u + sub_blk * 4u);") !=
                      std::string::npos) == !independent);
        if (independent) {
            BICORE_CHECK(shader.find("let sign_pair = load_u16_at_src0(block_byte_base + 34u + half_offset);") !=
                         std::string::npos);
            BICORE_CHECK(shader.find("let qh_byte = get_byte(load_u32_at_src0_aligned(qh_at), qh_at & 3u);") !=
                         std::string::npos);
            BICORE_CHECK(
                shader.find("let scales_byte = get_byte(load_u32_at_src0_aligned(scale_at), scale_at & 3u);") !=
                std::string::npos);
            BICORE_CHECK(shader.find("let sub_scale = (scales_byte >> (4u * half)) & 0xFu;") != std::string::npos);
        }
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & view = cached.bindings[i];
        const auto bytes = ggml_nbytes(tensors[i]) + prefixes[i];
        BICORE_CHECK(view.offset == 0 && view.size == (split && i == 0 ? bytes / 2 : bytes));
    }
    if (quant == GGML_TYPE_Q4_K) {
        const auto & uniform = cached.bindings.back();
        const std::array<uint32_t, 4> expected_offsets{1, 4, 3, 5};
        std::array<uint32_t, 4> offsets{};
        const auto & bytes = uniform.buffer.Get()->bytes;
        BICORE_CHECK(uniform.size >= sizeof(offsets) && uniform.offset + sizeof(offsets) <= bytes.size());
        std::memcpy(offsets.data(), bytes.data() + uniform.offset, sizeof(offsets));
        BICORE_CHECK(offsets == expected_offsets);
    }
    if (tokens > 1) {
        const auto & uniform = cached.bindings.back();
        std::array<uint32_t, 2> batch{};
        const auto * params = uniform.buffer.Get()->bytes.data() + uniform.offset;
        if (split) {
            const auto & low = cached.bindings[0];
            const auto & high = cached.bindings[4];
            BICORE_CHECK(high.buffer.Get() == low.buffer.Get() && high.offset == low.size && high.size == low.size);
            uint32_t split_word;
            std::memcpy(&split_word, params + 13 * sizeof(uint32_t), sizeof(split_word));
            BICORE_CHECK(split_word == low.size / sizeof(uint32_t));
        }
        std::memcpy(batch.data(), params + (split ? 14 : 13) * sizeof(uint32_t), sizeof(batch));
        BICORE_CHECK(batch[0] == tokens && batch[1] == uint32_t(experts));
    }
    if (full_bank && independent) {
        const auto pipeline_id = dispatch.pipeline;
        const auto groups = dispatch.x;
        if (quant == GGML_TYPE_Q5_1 && rows_per_subgroup == 8) {
            auto strided_input = *input;
            strided_input.nb[1] += sizeof(float);
            auto strided = decision;
            strided.src1 = &strided_input;
            strided.indexed_binding_bytes[1] = ggml_nbytes(&strided_input) + prefixes[1];
            strided.indexed_buffer_remaining[1] = strided.indexed_binding_bytes[1];
            BICORE_CHECK(ggml_webgpu_id_subgroup_size(strided) == sg_max);
            auto & shader_lib = *gpu.context->shader_lib;
            const auto & scalar = shader_lib.get_mul_mat_id_vec_pipeline(strided, false);
            BICORE_CHECK(scalar.pipeline.Get()->id != pipeline_id && !scalar.name.ends_with("_r8"));
            BICORE_CHECK(shader_lib.get_mul_mat_id_vec_pipeline(decision, false).pipeline.Get()->id == pipeline_id);
        }
        const uint32_t grid_limit = tokens > 1 ? 95 : rows_per_subgroup == 8 ? 71 : 97;
        caps.limits.maxComputeWorkgroupsPerDimension = grid_limit;
        commands = {};
        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(&gpu.backend);
        BICORE_CHECK(commands.dispatches.size() == 1);
        const auto & tiled = commands.dispatches.front();
        BICORE_CHECK(tiled.pipeline == pipeline_id && tiled.x <= grid_limit && tiled.y > 1 && tiled.y <= grid_limit &&
                     tiled.z == 1 && tiled.x * tiled.y > groups);
    }
}

static void all() {
    for (const auto quant : {GGML_TYPE_IQ4_NL, GGML_TYPE_NVFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q5_K}) {
        for (const int64_t k : {1152, 2304}) {
            if (quant == GGML_TYPE_Q5_K && k == 1152) {
                continue;
            }
            const int64_t input_rows = k == 1152 ? 8 : 1;
            check_provider(quant, k, input_rows, 16, 16, true);
            check_provider(quant, k, input_rows, 32, 32, true);
            check_provider(quant, k, input_rows, 8, 32, true);
            check_provider(quant, k, input_rows, 4, 32, false);
            check_provider(quant, k, input_rows, 64, 64, false);
        }
    }
    for (uint32_t sg : {16, 32, 64})
        check_provider(GGML_TYPE_IQ3_S, 2048, 1, sg, sg, true);
    check_provider(GGML_TYPE_IQ3_S, 2048, 1, 8, 32, true);
    check_provider(GGML_TYPE_IQ3_S, 2048, 1, 8, 64, false);
    for (const auto quant : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}) {
        check_provider(quant, 2304, 1, 16, 16, true);
        check_provider(quant, 2304, 1, 32, 32, true);
        check_provider(quant, 2304, 1, 8, 16, true);
        check_provider(quant, 2304, 1, 8, 32, true);
        check_provider(quant, 2304, 1, 4, 32, false);
        check_provider(quant, 2304, 1, 64, 64, false);
        check_provider(quant, 2560, 1, 16, 16, true, 640, 10);
        check_provider(quant, 2560, 1, 32, 32, true, 640, 10);
        check_provider(quant, 2560, 1, 16, 32, true, 640, 10);
    }
    for (const auto quant : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M}) {
        check_provider(quant, 2304, 1, 16, 16, true);
        check_provider(quant, 2304, 1, 32, 32, true);
        check_provider(quant, 2304, 1, 8, 32, false);
        check_provider(quant, 2304, 8, 32, 32, false);
    }
    check_provider(GGML_TYPE_MXFP4, 2880, 1, 8, 16, true, 2880, 4);
    check_provider(GGML_TYPE_MXFP4, 2880, 4, 32, 32, true, 2880, 4);
    check_provider(GGML_TYPE_MXFP4, 2880, 4, 8, 32, true, 2880, 4);
    check_provider(GGML_TYPE_MXFP4, 2880, 4, 4, 32, false, 2880, 4);
    check_provider(GGML_TYPE_Q4_0, 2816, 1, 8, 32, true, 1408, 8);
    check_provider(GGML_TYPE_Q4_0, 704, 8, 16, 16, true, 2816, 8);
    check_provider(GGML_TYPE_Q4_0, 704, 8, 8, 32, true, 2816, 8);
    check_provider(GGML_TYPE_Q4_0, 704, 1, 8, 32, false, 2816, 8);
    for (const auto quant : {GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1}) {
        check_provider(quant, 640, 10, 16, 16, true, 2560, 10, 512, 8);
        check_provider(quant, 640, 10, 32, 32, true, 2560, 10, 512, 8, 16);
        check_provider(quant, 640, 10, 8, 32, true, 2560, 10, 512, 8);
        check_provider(quant, 640, 10, 4, 32, false, 2560, 10, 512);
        check_provider(quant, 640, 10, 64, 64, false, 2560, 10, 512);
        check_provider(quant, 640, 1, 32, 32, false, 2560, 10, 512);
        check_provider(quant, 640, 10, 32, 32, false, 2560, 10);
    }
    check_provider(GGML_TYPE_Q5_1, 640, 10, 32, 32, true, 2560, 10, 512, 4, 4);
    check_provider(GGML_TYPE_IQ4_NL, 640, 10, 32, 32, true, 2560, 10, 512, 8, 4);
    for (const auto [k, rows, input_rows] :
         {std::array<int64_t, 3>{2048, 512, 1}, std::array<int64_t, 3>{512, 2048, 8}}) {
        check_provider(GGML_TYPE_Q4_K, k, input_rows, 32, 32, true, rows, 8, 256);
        check_provider(GGML_TYPE_Q4_K, k, input_rows, 8, 32, true, rows, 8, 256);
        check_provider(GGML_TYPE_Q4_K, k, input_rows, 0, 0, false, rows, 8, 256);
        check_provider(GGML_TYPE_Q4_K, k, input_rows, 4, 32, false, rows, 8, 256);
        check_provider(GGML_TYPE_Q4_K, k, input_rows, 16, 32, false, rows, 8, 256);
        check_provider(GGML_TYPE_Q4_K, k, input_rows, 8, 64, false, rows, 8, 256);
    }
    check_provider(GGML_TYPE_Q4_K, 512, 1, 32, 32, false, 2048, 8, 256);
    for (const auto [quant, tokens] : {std::pair{GGML_TYPE_Q4_K, 2u},
                                       {GGML_TYPE_Q5_K, 3u},
                                       {GGML_TYPE_Q6_K, 4u},
                                       {GGML_TYPE_Q5_K, 5u},
                                       {GGML_TYPE_Q6_K, 6u},
                                       {GGML_TYPE_Q4_K, 7u},
                                       {GGML_TYPE_Q4_K, 8u}}) {
        check_provider(quant, 512, 8, 32, 32, true, 2048, 8, 256, 4, 0, tokens);
    }
    check_provider(GGML_TYPE_Q4_K, 512, 8, 32, 32, false, 2048, 8, 256, 4, 0, 9);
    check_provider(GGML_TYPE_Q4_K, 512, 8, 16, 32, false, 2048, 8, 256, 4, 0, 4);
    check_provider(GGML_TYPE_Q6_K, 512, 8, 32, 32, true, 2048, 8, 256, 8, 16, 4, true);
    check_provider(GGML_TYPE_Q6_K, 512, 8, 32, 32, true, 2048, 8, 256, 8, 16, 8, true);
}
} // namespace indexed_decode_cases
