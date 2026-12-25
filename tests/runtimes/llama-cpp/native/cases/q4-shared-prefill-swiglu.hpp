#pragma once

namespace q4_shared_prefill_swiglu_cases {

using q4_prefill_geglu_cases::configure;
using q4_prefill_geglu_cases::PrefillGraph;
using q4_prefill_geglu_cases::run_prefill;
using split_glu_cases::Preserve;

constexpr uint32_t k = 2048, m = 512;
constexpr auto m32_name = "q4_k_shared_prefill_swiglu_m32_n32_k32";
constexpr auto m64_name = "q4_k_shared_prefill_swiglu_m64_n32_k32";
constexpr auto full_name = "q4_k_shared_prefill_swiglu_m32_n64_k32";

static void selected(const std::filesystem::path & output) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    auto & limits = gpu.context->global_ctx->capabilities.limits;
    for (const uint32_t n : {17, 35, 128}) {
        // The shared expert's scalar gate reads the activation after the SwiGLU.
        PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, n, k, m, true);
        const auto expected_pipeline = n == 17 ? m32_name : n == 35 ? m64_name : full_name;
        const uint32_t shared = n == 17 ? 6144 : n == 35 ? 10240 : 8192;
        limits.maxComputeWorkgroupStorageSize = shared - 1;
        webgpu_fusion_view_sources views(fixture.slice);
        BICORE_CHECK(!webgpu_q4_prefill_glu::plan(gpu.context, fixture.slice, 0, views));
        limits.maxComputeWorkgroupStorageSize = shared;
        BICORE_CHECK(webgpu_q4_prefill_glu::plan(gpu.context, fixture.slice, 0, views));

        const auto before = pushes;
        const auto & slot = run_prefill(gpu, fixture.slice, 2);
        BICORE_CHECK(pushes == before + 3);
        BICORE_CHECK(slot.pipeline.Get()->name == expected_pipeline);
        const auto & dispatch = commands.dispatches.front();
        BICORE_CHECK(dispatch.x == (n == 128 ? 32 : 16) && dispatch.y == 1 && dispatch.z == 1);
        BICORE_CHECK(slot.bindings.size() == 5);
        std::array<uint32_t, 4> offsets{};
        for (size_t i = 0; i < fixture.operands.size(); ++i) {
            const auto * tensor = fixture.operands[i];
            const auto & binding = slot.bindings[i];
            BICORE_CHECK(binding.binding_index == i && binding.buffer.Get() == ggml_webgpu_tensor_buf(tensor).Get() &&
                         binding.offset == ggml_webgpu_tensor_align_offset(gpu.context, tensor) &&
                         binding.size == ggml_webgpu_tensor_binding_size(gpu.context, tensor));
            offsets[i] = ggml_webgpu_tensor_misalignment(gpu.context, tensor) / ggml_type_size(tensor->type);
        }
        BICORE_CHECK(offsets[0] == 1 && offsets[3] == 3);
        constexpr uint32_t blocks = k / 256;
        const std::array<uint32_t, 20> expected = {
            1, offsets[1], offsets[2], m, n, k, blocks, k, m * blocks, n * k, m * blocks, n * k, 1, 1, 1, 1, 3, 0, 0, 0,
        };
        const auto & uniform = slot.bindings.back();
        std::array<uint32_t, 20> params{};
        BICORE_CHECK(uniform.binding_index == 4 && uniform.size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
        std::memcpy(params.data(), uniform.buffer.Get()->bytes.data() + uniform.offset, sizeof(params));
        BICORE_CHECK(params == expected);
        if (!output.empty()) {
            std::ofstream shader(output / ("q4-shared-prefill-" + std::to_string(n) + ".wgsl"));
            BICORE_CHECK(bool(shader << slot.pipeline.Get()->code));
        }
        const auto warm = pushes;
        BICORE_CHECK(run_prefill(gpu, fixture.slice, 2).pipeline.Get()->name == expected_pipeline);
        BICORE_CHECK(pushes == warm);
    }
}

static void fallback() {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    for (const uint32_t n : {16, 18, 34, 36, 127, 129}) {
        PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, n, k, m);
        const auto & slot = run_prefill(gpu, fixture.slice, 4);
        BICORE_CHECK(slot.pipeline.Get()->name != m32_name && slot.pipeline.Get()->name != m64_name &&
                     slot.pipeline.Get()->name != full_name);
    }

    PrefillGraph aliased(gpu, GGML_TYPE_Q4_K, 17, k, m, false, Preserve::both);
    BICORE_CHECK(ggml_webgpu_tensor_binding_overlap(gpu.context->global_ctx, aliased.operands[1], aliased.operands[2]));
    BICORE_CHECK(run_prefill(gpu, aliased.slice, 4).pipeline.Get()->name != m32_name);

    PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, 35, k, m, true, Preserve::gate);
    auto * gate = fixture.slice.nodes[0];
    BICORE_CHECK(ggml_prec_set_acc(gate, GGML_PREC_F32));
    BICORE_CHECK(run_prefill(gpu, fixture.slice, 4).pipeline.Get()->name != m64_name);
    BICORE_CHECK(ggml_prec_set_acc(gate, GGML_PREC_UNDEFINED));
    ggml_set_output(gate);
    BICORE_CHECK(run_prefill(gpu, fixture.slice, 4).pipeline.Get()->name != m64_name);
}

static void cold_fallback() {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    PrefillGraph short_graph(gpu, GGML_TYPE_Q4_K, 17, k, m, true);
    PrefillGraph middle_graph(gpu, GGML_TYPE_Q4_K, 35, k, m, true);
    inject = WGPUErrorType_Validation;
    BICORE_CHECK(run_prefill(gpu, short_graph.slice, 4).pipeline.Get()->name != m32_name);
    auto live = middle_graph.slice;
    on_wait_once = [&] { live = short_graph.slice; };
    BICORE_CHECK(run_prefill(gpu, live, 4).pipeline.Get()->name != m64_name);
    BICORE_CHECK(!on_wait_once && live.nodes == short_graph.slice.nodes);
    BICORE_CHECK(run_prefill(gpu, live, 4).pipeline.Get()->name != m32_name);
    BICORE_CHECK(run_prefill(gpu, middle_graph.slice, 2).pipeline.Get()->name == m64_name);
}

static void rejected_full() {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, 128, k, m, true);
    inject = WGPUErrorType_Validation;
    BICORE_CHECK(run_prefill(gpu, fixture.slice, 4).pipeline.Get()->name != full_name);
    const auto rejected = pushes;
    BICORE_CHECK(run_prefill(gpu, fixture.slice, 4).pipeline.Get()->name != full_name);
    BICORE_CHECK(pushes == rejected);
}

static void cold_reader() {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, 128, k, m, true, Preserve::gate);
    auto * reader = fixture.slice.nodes[3];
    auto * output = fixture.slice.nodes[2];
    auto * gate = fixture.slice.nodes[0];
    on_wait_once = [&] { reader->src[0] = gate; };
    BICORE_CHECK(run_prefill(gpu, fixture.slice, 4).pipeline.Get()->name != full_name);
    BICORE_CHECK(!on_wait_once && reader->src[0] == gate);
    reader->src[0] = output;
    BICORE_CHECK(run_prefill(gpu, fixture.slice, 2).pipeline.Get()->name == full_name);
}

static void ordered(const std::filesystem::path & output, bool reject) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    configure(gpu);
    auto & global = *gpu.context->global_ctx;
    auto & caps = global.capabilities;
    global.vendor = "apple";
    caps.supports_subgroups = true;
    caps.min_subgroup_size = caps.max_subgroup_size = 32;
    caps.limits.maxComputeInvocationsPerWorkgroup = caps.limits.maxComputeWorkgroupSizeX = 1024;
    if (!reject) {
        // The default allocator reuses the gate for the result. The ordered
        // path requires two disjoint intermediates, so keep the fused shader.
        PrefillGraph inplace(gpu, GGML_TYPE_Q4_K, 128, k, m, true);
        BICORE_CHECK(inplace.slice.nodes[2]->data == inplace.slice.nodes[0]->data);
        BICORE_CHECK(run_prefill(gpu, inplace.slice, 2).pipeline.Get()->name == full_name);
    }
    PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, 128, k, m, true, Preserve::both);
    auto & slice = fixture.slice;
    auto * gate = slice.nodes[0];
    auto * up = slice.nodes[1];
    auto * result = slice.nodes[2];
    auto * reader = slice.nodes[3];
    if (reject) {
        inject = WGPUErrorType_Validation;
        BICORE_CHECK(run_prefill(gpu, slice, 2).pipeline.Get()->name == full_name);
        const auto warm = pushes;
        BICORE_CHECK(run_prefill(gpu, slice, 2).pipeline.Get()->name == full_name && pushes == warm);
        return;
    }
    // A reader appearing while the optional pipeline is built needs the
    // original standalone operation, even on the same matrix geometry.
    on_wait_once = [&] { reader->src[0] = gate; };
    const auto & standalone = run_prefill(gpu, slice, 4);
    BICORE_CHECK(!on_wait_once && standalone.pipeline.Get()->name == "mul_mat_reg_tile_q4_K_f32_half_pairs_m8");
    reader->src[0] = result;
    constexpr auto ordered_name = "q4_k_shared_prefill_ordered_m64_n32_k32";
    BICORE_CHECK(run_prefill(gpu, slice, 4).pipeline.Get()->name == ordered_name);
    const auto warm = pushes;
    BICORE_CHECK(run_prefill(gpu, slice, 4).pipeline.Get()->name == ordered_name && pushes == warm);
    const auto & slots = gpu.context->bind_group_cache.slots;
    for (int i = 0; i < 3; ++i) {
        const auto & call = commands.dispatches[i];
        const auto entry = std::find_if(slots.begin(), slots.end(), [&](const auto & slot) {
            return slot.group && slot.group.Get()->id == call.group;
        });
        BICORE_CHECK(entry != slots.end() && entry->bindings.size() == 4);
        const auto * pipeline = entry->pipeline.Get();
        const bool last = i == 2;
        BICORE_CHECK(pipeline->name == (last ? "q4_k_shared_prefill_glu_split" : ordered_name));
        BICORE_CHECK(call.x == (last ? 64 : 32) && call.y == 1 && call.z == 1);
        const auto * node = slice.nodes[i];
        const ggml_tensor * operands[] = {node->src[0], node->src[1], node};
        std::array<uint32_t, 3> offsets{};
        for (int j = 0; j < 3; ++j) {
            const auto & binding = entry->bindings[j];
            const auto * t = operands[j];
            BICORE_CHECK(binding.binding_index == uint32_t(j) &&
                         binding.buffer.Get() == ggml_webgpu_tensor_buf(t).Get() &&
                         binding.offset == ggml_webgpu_tensor_align_offset(gpu.context, t) &&
                         binding.size == ggml_webgpu_tensor_binding_size(gpu.context, t));
            offsets[j] = ggml_webgpu_tensor_misalignment(gpu.context, t) / ggml_type_size(t->type);
        }
        const auto & u = entry->bindings.back();
        std::array<uint32_t, 19> words{};
        BICORE_CHECK(u.binding_index == 3 && u.size == WEBGPU_PARAMS_BUF_SIZE_BYTES);
        std::memcpy(words.data(), u.buffer.Get()->bytes.data() + u.offset, (last ? 19 : 16) * sizeof(uint32_t));
        constexpr uint32_t n = 128, mn = m * n, stride = k / 256;
        const auto expected =
            last ? std::array<uint32_t, 19>{offsets[0], offsets[1], offsets[2], m, mn, mn, m, mn, mn, m,
                                            mn,         mn,         mn,         m, n,  1,  0, 0,  0}
                 : std::array<uint32_t, 19>{offsets[0], offsets[1], offsets[2], m,     n, k, stride, k,
                                            stride * m, k * n,      stride * m, k * n, 1, 1, 1,      1};
        BICORE_CHECK(words == expected);
        if (!output.empty() && i != 1) {
            std::ofstream shader(output / (pipeline->name + ".wgsl"));
            BICORE_CHECK(bool(shader << pipeline->code));
        }
    }
    // Neither aliasing intermediates nor ordinary non-matching layouts can
    // opt into the extra dispatches.
    auto * data = gate->data;
    auto * buffer = gate->buffer;
    gate->data = up->data;
    gate->buffer = up->buffer;
    BICORE_CHECK(run_prefill(gpu, slice, 2).pipeline.Get()->name == full_name);
    gate->data = data;
    gate->buffer = buffer;
    caps.min_subgroup_size = 16;
    BICORE_CHECK(run_prefill(gpu, slice, 2).pipeline.Get()->name == full_name);
    caps.min_subgroup_size = 32;
    caps.limits.maxComputeWorkgroupSizeX = 256;
    BICORE_CHECK(run_prefill(gpu, slice, 2).pipeline.Get()->name == full_name);
    caps.limits.maxComputeWorkgroupSizeX = 1024;
    global.vendor = "other";
    BICORE_CHECK(run_prefill(gpu, slice, 2).pipeline.Get()->name == full_name);
    global.vendor = "apple";
    BICORE_CHECK(run_prefill(gpu, slice, 4).pipeline.Get()->name == ordered_name);

    // The scheduler budgets two timestamps per arena slot. Exercise the
    // tightest such budget, including the one-pass fallback just below it.
    auto & ctx = gpu.context;
    ctx->batch_compute_passes = false;
    auto & arena = ctx->param_arena;
    for (uint32_t available : {3u, 2u}) {
        commands = {};
        arena.next_slot = arena.slot_count - available;
        const uint32_t expected = available == 3 ? 3 : 1;
#ifdef GGML_WEBGPU_GPU_PROFILE
        const uint32_t start = WEBGPU_MAX_PROFILE_QUERY_COUNT - 2 * available;
        ctx->profile_timestamp_query_count = start;
#endif
        ctx->active_command_encoder = global.device.CreateCommandEncoder();
        ctx->bind_group_cache.begin_graph(global.buffer_generation.load());
        webgpu_fusion_view_sources views(slice);
        int consumed = 1;
        const auto encoded = ggml_webgpu_encode(ctx, &slice, 0, views, consumed);
        BICORE_CHECK(encoded && consumed == 3 && encoded->num_kernels == expected);
        BICORE_CHECK(arena.next_slot == arena.slot_count - available + expected);
        ctx->bind_group_cache.end_graph();
        const auto buffer = ctx->active_command_encoder.Finish();
        arena.flush(global.queue);
        global.queue.Submit(1, &buffer);
        drain_queue(global.queue.Get());
        BICORE_CHECK(commands.dispatches.size() == expected && commands.executed == expected);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(ctx->profile_timestamp_query_count == start + 2 * expected);
        BICORE_CHECK(commands.timestamp_pairs.size() == expected);
        for (uint32_t i = 0; i < expected; ++i) {
            BICORE_CHECK(commands.timestamp_pairs[i] == std::make_pair(start + 2 * i, start + 2 * i + 1));
        }
#endif
        arena.reset();
    }
}

static void all(const std::filesystem::path & output) {
    selected(output);
    ordered(output, false);
    ordered(output, true);
    fallback();
    cold_fallback();
    cold_reader();
    rejected_full();
}

} // namespace q4_shared_prefill_swiglu_cases
