#include "support/webgpu-recorder.hpp"
#include "ggml-webgpu.cpp"
#include "support/provider-context.hpp"
#include "cases/ranked-prefill.hpp"

static std::array<uint32_t, 2> production_dispatch(const ggml_webgpu_shader_lib_context & input, uint32_t dimension,
                                                   bool overlap, std::optional<bool> expected_matvec = std::nullopt,
                                                   uint32_t source_byte_offset = 0, uint32_t activation_byte_offset = 0,
                                                   uint32_t max_workgroup_x = 0, uint32_t activation_row_padding = 0,
                                                   bool output_overlap = false) {
    auto ctx = recording_context();
    auto & capabilities = ctx->global_ctx->capabilities;
    capabilities.limits.maxComputeInvocationsPerWorkgroup = input.max_wg_size;
    if (max_workgroup_x) {
        capabilities.limits.maxComputeWorkgroupSizeX = max_workgroup_x;
    }
    capabilities.limits.maxComputeWorkgroupStorageSize = uint32_t(input.wg_mem_limit_bytes);
    capabilities.limits.maxComputeWorkgroupsPerDimension = dimension;
    capabilities.limits.minStorageBufferOffsetAlignment = 256;
    capabilities.supports_subgroups = input.supports_subgroups;
    capabilities.subgroup_size_control_enabled = input.subgroup_size_control_enabled;
    capabilities.supports_subgroup_matrix = input.supports_subgroup_matrix;
    capabilities.sg_mat_m = input.sg_mat_m;
    capabilities.sg_mat_n = input.sg_mat_n;
    capabilities.sg_mat_k = input.sg_mat_k;
    capabilities.supports_dot_product = input.supports_dot_product;
    capabilities.min_subgroup_size = input.min_subgroup_size;
    capabilities.max_subgroup_size = input.max_subgroup_size;
    ctx->global_ctx->vendor = input.vendor;
    ggml_tensor tensors[]{*input.src0, *input.src1, *input.dst};
    ggml_backend_buffer buffers[3]{};
    ggml_backend_buffer_type paired_q6{};
    paired_q6.iface.get_name = ggml_backend_webgpu_paired_q6_name;
    if (input.paired_q6_storage) {
        buffers[0].buft = &paired_q6;
    }
    std::vector<ggml_backend_webgpu_buffer_context> backing;
    backing.reserve(3);
    for (size_t i = 0; i < 3; ++i) {
        auto & tensor = tensors[i];
        tensor.nb[0] = ggml_type_size(tensor.type);
        tensor.nb[1] = ggml_row_size(tensor.type, tensor.ne[0]) + (i == 1 ? activation_row_padding : 0);
        tensor.nb[2] = tensor.nb[1] * tensor.ne[1];
        tensor.nb[3] = tensor.nb[2] * tensor.ne[2];
        const uint32_t offset = i == 0 ? source_byte_offset : i == 1 ? activation_byte_offset : 0;
        tensor.data = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(webgpu_ptr_base) + offset);
        tensor.view_src = nullptr;
        tensor.view_offs = 0;
        backing.emplace_back(wgpu::Buffer::Acquire(new WGPUBufferImpl), "metadata-only binding", ctx->global_ctx);
        buffers[i].context = &backing.back();
        buffers[i].size = offset + ggml_nbytes(&tensor);
        tensor.buffer = &buffers[i];
    }
    if (overlap)
        tensors[1].buffer = tensors[0].buffer;
    if (output_overlap)
        tensors[2].buffer = tensors[0].buffer;
    commands = {};
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
    const auto encoded = ggml_webgpu_mul_mat(ctx, &tensors[0], &tensors[1], &tensors[2]);
    BICORE_CHECK(encoded.num_kernels == commands.dispatches.size() && !commands.dispatches.empty());
    const auto dispatch = commands.dispatches.back();
    if (expected_matvec) {
        const bool aligned = source_byte_offset == 0 && activation_byte_offset % 16 == 0;
        const auto expected = *expected_matvec ? ctx->shader_lib->get_mul_mat_vec_pipeline(input, overlap, aligned)
                                               : ctx->shader_lib->get_mul_mat_fast_pipeline(input, overlap, aligned);
        BICORE_CHECK(dispatch.pipeline == expected.pipeline.Get()->id);
    }
    ctx->param_arena.flush(ctx->global_ctx->queue);
    drain_queue(ctx->global_ctx->queue.Get());
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass.End();
#endif
    return {dispatch.x, dispatch.y};
}

#include "cases/q8-short.hpp"
#include "cases/quant-matvec.hpp"
#include "cases/bf16-few-columns.hpp"
#include "cases/hc-projection-epilogue.hpp"
#include "cases/hc-pre-mix.hpp"
#include "cases/q6-few-columns.hpp"
#include "cases/q4-verification-projection.hpp"

static void fixed_f32_projection() {
    auto backend = recording_context();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({32 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    ggml_webgpu_shader_lib_context input{};
    input.src0 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 2304, 128);
    input.src1 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 2304, 1);
    input.dst = ggml_mul_mat(memory.get(), input.src0, input.src1);
    input.max_wg_size = 256;
    input.supports_subgroups = true;
    input.min_subgroup_size = 16;
    input.max_subgroup_size = 32;

    const auto candidate = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true);
    BICORE_CHECK(candidate.name.ends_with("_k2304"));
    const auto & decisions = *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(candidate.context.get());
    BICORE_CHECK(decisions.wg_size == 256 && decisions.outputs_per_wg == 4);
    BICORE_CHECK((production_dispatch(input, 7, false, true) == std::array<uint32_t, 2>{7, 5}));

    const auto unaligned = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, false);
    const auto overlap = backend->shader_lib->get_mul_mat_vec_pipeline(input, true, true);
    BICORE_CHECK(!unaligned.name.ends_with("_k2304") && !overlap.name.ends_with("_k2304"));
    auto other = input;
    other.src0 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 4608, 64);
    other.src1 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 4608, 1);
    other.dst = ggml_mul_mat(memory.get(), other.src0, other.src1);
    const auto general = backend->shader_lib->get_mul_mat_vec_pipeline(other, false, true);
    BICORE_CHECK(!general.name.ends_with("_k2304") && candidate.pipeline.Get() != general.pipeline.Get());
    BICORE_CHECK(backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true).pipeline.Get() ==
                 candidate.pipeline.Get());
}

static void shared_f32_weight_row(const std::filesystem::path & output) {
    const auto backend = recording_context();
    const auto memory =
        std::unique_ptr<ggml_context, decltype(&ggml_free)>(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    enum class Precision { automatic, accumulator, activation };
    struct Case {
        int64_t k;
        int64_t tokens = 128;
        uint32_t shared = 5120;
        uint32_t input_offset = 16;
        uint32_t input_row_padding = 0;
        uint32_t invocations = 32;
        uint32_t x_limit = 32;
        bool source_overlap = false;
        bool output_overlap = false;
        Precision precision = Precision::automatic;
        bool selected = false;
    };
    const auto run = [&](const Case & test) {
        ggml_webgpu_shader_lib_context input{};
        input.src0 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, test.k, 1);
        input.src1 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, test.k, test.tokens);
        input.dst = ggml_mul_mat(memory.get(), input.src0, input.src1);
        input.max_wg_size = test.invocations;
        input.wg_mem_limit_bytes = test.shared;
        input.f32_shared_weight_k = test.selected ? static_cast<uint32_t>(test.k) : 0;
        if (test.precision == Precision::accumulator) {
            BICORE_CHECK(ggml_prec_set_acc(input.dst, GGML_PREC_F32));
        } else if (test.precision == Precision::activation) {
            BICORE_CHECK(ggml_prec_set_src(input.dst, GGML_PREC_F32, 1));
        }
        const auto grid = production_dispatch(input, 65535, test.source_overlap, false, 0, test.input_offset,
                                              test.x_limit, test.input_row_padding, test.output_overlap);
        BICORE_CHECK((grid == std::array<uint32_t, 2>{uint32_t(CEIL_DIV(test.tokens, 32)), 1}));
        const auto found =
            backend->shader_lib->get_mul_mat_fast_pipeline(input, test.source_overlap, test.input_offset % 16 == 0);
        if (test.selected) {
            const auto & geometry = *static_cast<const ggml_webgpu_mul_mat_shader_decisions *>(found.context.get());
            BICORE_CHECK(geometry.tile_k == test.k && geometry.wg_size == 32);
            BICORE_CHECK(geometry.tile_m * geometry.wg_size_m == 1 && geometry.tile_n * geometry.wg_size_n == 32);
        }
        return found;
    };
    const auto legacy = run({.k = 2048, .shared = 4096, .selected = true});
    const auto extended = run({.k = 2560, .selected = true});
    BICORE_CHECK(legacy.name == "mul_mat_reg_tile_f32_f32_small_m1_shared_weight");
    BICORE_CHECK(extended.name == "mul_mat_reg_tile_f32_f32_small_m1_shared_weight_k2560");
    BICORE_CHECK(legacy.pipeline.Get() != extended.pipeline.Get());
    BICORE_CHECK(run({.k = 2048, .tokens = 32, .shared = 4096, .selected = true}).pipeline.Get() ==
                 legacy.pipeline.Get());
    BICORE_CHECK(run({.k = 2048, .tokens = 61, .shared = 4096, .selected = true}).pipeline.Get() ==
                 legacy.pipeline.Get());
    BICORE_CHECK(run({.k = 2560, .tokens = 39, .selected = true}).pipeline.Get() == extended.pipeline.Get());
    for (const int64_t k : {2048, 2560}) {
        const auto shared_bytes = static_cast<uint32_t>(k * sizeof(ggml_fp16_t));
        const auto baseline = run({.k = k, .shared = shared_bytes - 1});
        const auto selected = k == 2048 ? legacy : extended;
        BICORE_CHECK(baseline.pipeline.Get() != selected.pipeline.Get());
        run({.k = k, .tokens = 31});
        run({.k = k, .tokens = 129});
        run({.k = k - 4});
        run({.k = k, .input_offset = 4});
        run({.k = k, .input_row_padding = 16});
        run({.k = k, .invocations = 31});
        run({.k = k, .x_limit = 31});
        run({.k = k, .source_overlap = true});
        run({.k = k, .output_overlap = true});
        run({.k = k, .precision = Precision::accumulator});
        run({.k = k, .precision = Precision::activation});
    }
    for (const auto & pipeline : {run({.k = 2560, .shared = 5119}), legacy, extended}) {
        std::ofstream shader(output / (pipeline.name + ".wgsl"));
        shader << pipeline.pipeline.Get()->code;
        BICORE_CHECK(bool(shader));
    }
}

static void geometry_and_offsets() {
    for (uint32_t limit : {1u, 2u, 7u, 32u, 65535u}) {
        for (uint32_t count = 0; count < std::min(uint64_t(limit) * limit, UINT64_C(5000)); ++count) {
            uint32_t x = 0, y = 0;
            compute_2d_workgroups(count, limit, x, y);
            BICORE_CHECK(y >= 1 && y <= limit && x <= limit);
            BICORE_CHECK(uint64_t(x) * y >= count);
            BICORE_CHECK(x == (count + y - 1) / y);
        }
    }
    ggml_tensor base{}, view{};
    base.data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + 96);
    BICORE_CHECK(ggml_webgpu_tensor_offset(&base) == 96);
    view.view_src = &base;
    view.view_offs = 20;
    BICORE_CHECK(ggml_webgpu_tensor_offset(&view) == 116);
}

static void cache_identity_and_lifetime() {
    resources = {};
    auto device = wgpu::Device::Acquire(new WGPUDeviceImpl);
    auto pipeline = wgpu::ComputePipeline::Acquire(new WGPUComputePipelineImpl{1, 1, "", "controlled"});
    auto other_pipeline = wgpu::ComputePipeline::Acquire(new WGPUComputePipelineImpl{1, 2, "", "other"});
    auto buffer = wgpu::Buffer::Acquire(new WGPUBufferImpl);
    std::vector<wgpu::BindGroupEntry> bindings(1);
    bindings[0].buffer = buffer;
    bindings[0].binding = 0;
    bindings[0].offset = 8;
    bindings[0].size = 4;
    {
        webgpu_bind_group_cache actual;
        auto get = [&](uint64_t generation, uint32_t group_index = 0) {
            actual.begin_graph(generation);
            auto result = actual.get(device, pipeline, group_index, bindings, "case", generation);
            actual.end_graph();
            return result;
        };
        auto first = get(0);
        BICORE_CHECK(resources.groups_created == 1 && resources.groups_alive == 1);
        auto warm = get(0);
        BICORE_CHECK(warm.Get() == first.Get() && resources.groups_created == 1);
        auto fresh = get(1);
        BICORE_CHECK(fresh.Get() != first.Get() && resources.groups_created == 2);
        first = nullptr;
        warm = nullptr;
        BICORE_CHECK(resources.groups_alive == 1);
        // Every field of the cache key must invalidate the dispatch-position slot.
        for (int field = 0; field < 7; ++field) {
            auto before = get(1);
            const auto count = resources.groups_created;
            auto changed = bindings;
            switch (field) {
            case 0:
                changed[0].binding++;
                break;
            case 1:
                changed[0].offset++;
                break;
            case 2:
                changed[0].size++;
                break;
            case 3:
                changed[0].buffer = wgpu::Buffer::Acquire(new WGPUBufferImpl);
                break;
            case 4:
                changed.push_back(changed[0]);
                break;
            default:
                break;
            }
            actual.begin_graph(1);
            auto after =
                actual.get(device, field == 5 ? other_pipeline : pipeline, field == 6 ? 1 : 0, changed, "case", 1);
            actual.end_graph();
            BICORE_CHECK(after.Get() != before.Get() && resources.groups_created == count + 1);
        }
        // Uncacheable descriptors keep the actual API path, rather than a stale slot.
        for (int condition = 0; condition < 5; ++condition) {
            auto changed = bindings;
            WGPUChainedStruct chain{};
            switch (condition) {
            case 0:
                changed[0].nextInChain = reinterpret_cast<const wgpu::ChainedStruct *>(&chain);
                break;
            case 1:
                changed[0].sampler = wgpu::Sampler::Acquire(new WGPUSamplerImpl);
                break;
            case 2:
                changed[0].textureView = wgpu::TextureView::Acquire(new WGPUTextureViewImpl);
                break;
            case 3:
                changed[0].buffer = nullptr;
                break;
            case 4:
                while (changed.size() <= actual.max_buffer_entries)
                    changed.push_back(changed[0]);
                break;
            }
            const auto count = resources.groups_created;
            for (int repeat = 0; repeat < 2; ++repeat) {
                actual.begin_graph(1);
                actual.get(device, pipeline, 0, changed, "uncacheable", 1);
                actual.end_graph();
            }
            BICORE_CHECK(resources.groups_created == count + 2);
        }
        // A null or throwing driver allocation may not publish a cache hit.
        uint64_t generation = 2;
        for (auto failure : {GroupFailure::null_result, GroupFailure::exception}) {
            resources.group_failure = failure;
            actual.begin_graph(generation);
            const auto attempts = resources.groups_created;
            bool threw = false;
            try {
                BICORE_CHECK(!actual.get(device, pipeline, 0, bindings, "failure", generation));
            } catch (const std::runtime_error & error) {
                BICORE_CHECK(std::string(error.what()) == "Recorded bind-group allocation failure");
                threw = true;
            }
            BICORE_CHECK(threw == (failure == GroupFailure::exception));
            BICORE_CHECK(resources.groups_created == attempts + 1);
            resources.group_failure = GroupFailure::none;
            const auto count = resources.groups_created;
            auto restored = get(generation);
            BICORE_CHECK(restored && resources.groups_created == count + 1);
            ++generation;
        }
        actual.begin_graph(generation);
        actual.end_graph();
        BICORE_CHECK(actual.slots.empty());
    }
    BICORE_CHECK(resources.groups_alive == 0 && buffer.Get()->refs == 2);
}

static void encoding_and_upload() {
    auto ctx = recording_context();
    webgpu_pipeline pipeline{wgpu::ComputePipeline::Acquire(new WGPUComputePipelineImpl{1, 41, "", "encoded"}),
                             "encoded", nullptr};
    const std::vector<webgpu_dispatch_desc> input{{pipeline, {3, 5, 7}, {}, {11, 2}}, {pipeline, {13}, {}, {17, 3}}};
    for (const bool batched : {false, true}) {
        commands = {};
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
        ctx->batch_compute_passes = batched;
        ctx->param_arena.reset();
        ctx->bind_group_cache.begin_graph(0);
        if (batched)
            ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
        const auto result = ggml_backend_webgpu_build_multi(ctx, input);
        ctx->bind_group_cache.end_graph();
        BICORE_CHECK(result.num_kernels == 2 && commands.dispatches.size() == 2);
        BICORE_CHECK(commands.dispatches[0].x == 11 && commands.dispatches[0].y == 2);
        BICORE_CHECK(commands.dispatches[1].x == 17 && commands.dispatches[1].y == 3);
        for (const auto & dispatch : commands.dispatches) {
            BICORE_CHECK(dispatch.pipeline == 41 && dispatch.z == 1);
        }
        BICORE_CHECK(commands.writes.empty());
        ctx->param_arena.flush(ctx->global_ctx->queue);
        BICORE_CHECK(commands.writes.size() == 1);
        const auto & upload = commands.writes[0];
        BICORE_CHECK(upload.offset == 0 && upload.bytes.size() == 512);
        BICORE_CHECK(std::memcmp(upload.bytes.data(), input[0].params.data(), 12) == 0);
        BICORE_CHECK(std::memcmp(upload.bytes.data() + 256, input[1].params.data(), 4) == 0);
        for (size_t i = 12; i < 256; ++i)
            BICORE_CHECK(upload.bytes[i] == 0);
        for (size_t i = 260; i < 512; ++i)
            BICORE_CHECK(upload.bytes[i] == 0);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(commands.timestamp_pairs.size() == 2);
        BICORE_CHECK(commands.ends == 2);
        BICORE_CHECK(result.pipeline_names == std::vector<std::string>({"encoded", "encoded"}));
        for (size_t i = 0; i < commands.timestamp_pairs.size(); ++i) {
            const uint32_t offset = batched ? 4 : 0;
            BICORE_CHECK(commands.timestamp_pairs[i].first == offset + 2 * i);
            BICORE_CHECK(commands.timestamp_pairs[i].second == offset + 2 * i + 1);
        }
#else
        BICORE_CHECK(commands.timestamp_pairs.empty());
        BICORE_CHECK(commands.passes == (batched ? 1 : 2));
        BICORE_CHECK(commands.ends == (batched ? 0 : 2));
#endif
        if (batched)
            ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
        const auto recorded = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &recorded);
        BICORE_CHECK(commands.executed == 0);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(commands.executed == 2);
    }
    commands = {};
    ctx->param_arena.reset();
    const auto empty = ggml_backend_webgpu_build_multi(ctx, {});
    ctx->param_arena.flush(ctx->global_ctx->queue);
    BICORE_CHECK(empty.num_kernels == 0 && commands.writes.empty() && commands.dispatches.empty());
}

#include "cases/host-encode.hpp"
#include "cases/host-op-params.hpp"
#include "cases/gdn-cache.hpp"
#include "cases/decay-gate.hpp"
#include "cases/rms-sigmoid-gate.hpp"
#include "cases/shared-expert-tail.hpp"
#include "cases/qwen4-shared-expert-hc.hpp"
#include "cases/qwen4-attention-gate.hpp"
#include "cases/readback.hpp"
#include "cases/copy.hpp"
#include "cases/profile-query.hpp"
#ifdef GGML_WEBGPU_GPU_PROFILE
#include "cases/hc-occupancy-profile.hpp"
#include "cases/indexed-q8-occupancy-profile.hpp"
#endif
#include "cases/subgroup.hpp"
#include "cases/q4-narrow-encode.hpp"
#include "cases/matrix.hpp"
#include "cases/dense-q2-row-windows.hpp"
#include "cases/argsort.hpp"
#include "cases/argsort-buffer-size.hpp"
#include "cases/cache.hpp"
#include "cases/qwen4-t1-plan.hpp"
#include "cases/expert.hpp"
#include "cases/attention.hpp"
#include "cases/vector-verification-attention.hpp"
#include "cases/profile-distributions.hpp"
#include "cases/qsa-finite-kv.hpp"
#include "cases/qsa-ranked.hpp"
#include "cases/qsa-one-tile-sort-mask.hpp"

static void export_q4_geglu_shaders(const std::filesystem::path & output) {
    const auto backend = recording_context();
    for (const uint32_t width : {16, 32}) {
        bool created = false;
        const auto pipeline = backend->shader_lib->get_q4_geglu_pipeline({width, false}, created);
        BICORE_CHECK(created && pipeline.pipeline);
        std::ofstream shader(output / ("q4-geglu-sg" + std::to_string(width) + ".wgsl"));
        shader << pipeline.pipeline.Get()->code;
        shader.close();
        BICORE_CHECK(shader.good());
        created = false;
        const auto swiglu = backend->shader_lib->get_q4_geglu_pipeline({width, false, true}, created);
        BICORE_CHECK(created && swiglu.pipeline && swiglu.pipeline.Get() != pipeline.pipeline.Get());
        std::ofstream swiglu_shader(output / ("q4-swiglu-sg" + std::to_string(width) + ".wgsl"));
        swiglu_shader << swiglu.pipeline.Get()->code;
        swiglu_shader.close();
        BICORE_CHECK(swiglu_shader.good());
    }
}

int main(int argc, char ** argv) {
    BICORE_CHECK(argc == 2);
    const std::filesystem::path output(argv[1]);
    auto variant_output = output;
    variant_output += "-variants";
    std::filesystem::create_directories(variant_output);
    BICORE_CHECK(run_q8_short_cases(argc, argv) == 0);
    ranked_prefill_octet_admission();
    ranked_prefill_dispatch(output, variant_output, 8192, 16, ranked_prefill_setup::ready);
    ranked_prefill_dispatch(output, variant_output, 8192, 32, ranked_prefill_setup::ready);
    ranked_prefill_dispatch(output, variant_output, 16128, 32, ranked_prefill_setup::ready);
    ranked_prefill_dispatch(output, variant_output, 16384, 32, ranked_prefill_setup::ready);
    ranked_prefill_dispatch(output, variant_output, 17664, 32, ranked_prefill_setup::ready, ranked_prefill_setup::ready,
                            64);
    ranked_prefill_dispatch(output, variant_output, 17664, 32, ranked_prefill_setup::ready, ranked_prefill_setup::ready,
                            128);
    ranked_prefill_dispatch(output, variant_output, 8192, 16, ranked_prefill_setup::device_oom);
    ranked_prefill_dispatch(output, variant_output, 8192, 16, ranked_prefill_setup::host_exception);
    ranked_prefill_dispatch(output, variant_output, 8192, 16, ranked_prefill_setup::invalid_future);
    ranked_prefill_dispatch(output, variant_output, 8192, 16, ranked_prefill_setup::device_lost);
    ranked_prefill_dispatch(output, variant_output, 8192, 16, ranked_prefill_setup::ready,
                            ranked_prefill_setup::device_oom);
    ranked_prefill_dispatch(output, variant_output, 8192, 16, ranked_prefill_setup::ready,
                            ranked_prefill_setup::host_exception);
    ranked_prefill_scratch_growth(false);
    ranked_prefill_scratch_growth(true);
    ranked_prefill_midcontext(variant_output, false);
    ranked_prefill_midcontext(variant_output, true);
    BICORE_CHECK(run_quant_matvec_cases(argc, argv) == 0);
    bf16_four_row_matvec(argv[1]);
    bf16_few_column_matvec(argv[1]);
    hc_projection_epilogue(argv[1]);
#ifdef GGML_WEBGPU_GPU_PROFILE
    hc_occupancy_profile_cases::all(variant_output);
    indexed_q8_occupancy_profile_cases::all();
#endif
    hc_pre_mix(argv[1]);
    q6_few_columns(argv[1]);
    export_q4_geglu_shaders(argv[1]);
    fixed_f32_projection();
    shared_f32_weight_row(argv[1]);
    geometry_and_offsets();
    cache_identity_and_lifetime();
    encoding_and_upload();
    host_encoding_contracts();
    host_op_params::all();
    gdn_cache_cases::all(argv[1]);
    decay_gate_cases::all();
    rms_sigmoid_gate_cases::all(argv[1]);
    shared_expert_tail_cases::all(argv[1]);
    qwen4_shared_expert_hc_cases::all(std::filesystem::path(argv[1]) / "qwen4-shared-expert-hc");
    qwen4_attention_gate_cases::encoded(false, argv[1]);
    qwen4_attention_gate_cases::encoded(true, argv[1]);
    qwen4_attention_gate_cases::fusion(argv[1]);
    readback_cases::scalar();
    copy_cases::all();
    subgroup_cases::all(argv[1]);
    q4_narrow_encoder_cases::all();
    matrix_cases::all(argv[1]);
    dense_q2_row_windows::all();
    argsort_cases::all(argv[1]);
    argsort_buffer_size_cases::all(argv[1]);
    cache_cases::all();
    qwen4_t1_plan_cases::all();
    expert_cases::all(argv[1]);
    attention_cases::all(argv[1]);
    vector_verification_attention_cases::all(argv[1]);
    q4_verification_projection_cases::all();
    profile_distribution_cases::indexed_q4();
    qsa_finite_kv_cases::tracked_attention_and_raw_restore(argv[1]);
    qsa_ranked_cases::admission();
    qsa_ranked_cases::stock_ties_all();
    qsa_one_tile_sort_mask_cases::all(argv[1]);
    qsa_ranked_cases::export_shaders(argv[1]);
#ifdef GGML_WEBGPU_GPU_PROFILE
    profile_query_cases::all();
#endif
    std::cout << "complete-provider geometry/cache/lifetime contracts passed\n";
}
