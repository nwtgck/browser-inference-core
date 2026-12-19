#pragma once

namespace q4_shared_prefill_swiglu_cases {

using q4_prefill_geglu_cases::configure;
using q4_prefill_geglu_cases::PrefillGraph;
using q4_prefill_geglu_cases::run_prefill;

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

    PrefillGraph aliased(gpu, GGML_TYPE_Q4_K, 17, k, m);
    BICORE_CHECK(ggml_webgpu_tensor_binding_overlap(gpu.context->global_ctx, aliased.operands[1], aliased.operands[2]));
    BICORE_CHECK(run_prefill(gpu, aliased.slice, 4).pipeline.Get()->name != m32_name);

    PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, 35, k, m, true);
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
    PrefillGraph fixture(gpu, GGML_TYPE_Q4_K, 128, k, m, true);
    auto * reader = fixture.slice.nodes[3];
    auto * output = fixture.slice.nodes[2];
    auto * gate = fixture.slice.nodes[0];
    on_wait_once = [&] { reader->src[0] = gate; };
    BICORE_CHECK(run_prefill(gpu, fixture.slice, 4).pipeline.Get()->name != full_name);
    BICORE_CHECK(!on_wait_once && reader->src[0] == gate);
    reader->src[0] = output;
    BICORE_CHECK(run_prefill(gpu, fixture.slice, 2).pipeline.Get()->name == full_name);
}

static void all(const std::filesystem::path & output) {
    selected(output);
    fallback();
    cold_fallback();
    cold_reader();
    rejected_full();
}

} // namespace q4_shared_prefill_swiglu_cases
