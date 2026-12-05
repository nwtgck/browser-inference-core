#pragma once
#include <bit>
#include "support/transfer-backend.hpp"

namespace host_op_params {
struct Binding {
    WGPUBuffer buffer;
    uint64_t offset, size;
};

struct ExpectedDispatch {
    std::vector<Binding> bindings;
    size_t active_words;
    std::vector<std::pair<size_t, uint32_t>> known;
    std::array<uint32_t, 3> grid;
};

static uint64_t offset(const ggml_tensor * tensor) {
    return uintptr_t(tensor->data) - uintptr_t(webgpu_ptr_base);
}
static Binding binding(const ggml_tensor * tensor) {
    auto * backing = static_cast<ggml_backend_webgpu_buffer_context *>(tensor->buffer->context);
    return {backing->buffer.Get(), offset(tensor) / 256 * 256, offset(tensor) % 256 + ggml_nbytes(tensor)};
}
static uint32_t relative(const ggml_tensor * tensor) {
    return uint32_t(offset(tensor) % 256 / ggml_type_size(tensor->type));
}
static uint32_t bits(float value) {
    return std::bit_cast<uint32_t>(value);
}

// The API boundary is recorded; tensor construction, allocation, pipeline
// selection, host assembly and deferred queue consumption are the real code.
template <typename Invoke>
static void run(const std::string & label, webgpu_context & ctx, Invoke invoke,
                std::span<const ExpectedDispatch> expected) {
    const size_t count = expected.size();
    std::string expected_order;
    for (size_t index = 0; index < count; ++index) {
#ifdef GGML_WEBGPU_GPU_PROFILE
        expected_order += "CPBDE";
#else
        expected_order += "PBD";
#endif
    }
    for (unsigned repetition = 0; repetition < 3; ++repetition) {
        commands = {};
        commands.order.reserve(expected_order.size() + 1);
        commands.dispatches.reserve(count);
        commands.timestamp_pairs.reserve(count);
        ctx->param_arena.reset();
        ctx->bind_group_cache.begin_graph(0);
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
#ifdef GGML_WEBGPU_GPU_PROFILE
        ctx->profile_timestamp_query_count = 0;
#else
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
        commands.order.clear();
        const auto groups = resources.groups_created, compiled = created;
        allocation_fault::state = {repetition != 0, -1, 0};
        const auto encoded = invoke();
        allocation_fault::state.observing = false;
        const auto calls = allocation_fault::state.allocations, bytes = allocation_fault::state.bytes;
        BICORE_CHECK(encoded.num_kernels == count && commands.dispatches.size() == count &&
                     ctx->bind_group_cache.cursor == count && ctx->bind_group_cache.slots.size() == count);
        BICORE_CHECK(std::string(commands.order.begin(), commands.order.end()) == expected_order);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(encoded.pipeline_names.size() == count && commands.timestamp_pairs.size() == count);
        size_t profile_name_bytes = 0;
        std::vector<std::string> pipeline_names;
        pipeline_names.reserve(count);
#else
        BICORE_CHECK(commands.timestamp_pairs.empty());
#endif
        std::vector<std::array<uint32_t, 32>> dispatch_words(count);
        for (size_t index = 0; index < count; ++index) {
            const auto & [bindings, active_words, known, grid] = expected[index];
            const auto & slot = ctx->bind_group_cache.slots[index];
            const auto & dispatch = commands.dispatches[index];
            BICORE_CHECK(dispatch.pipeline == slot.pipeline.Get()->id && dispatch.group == slot.group.Get()->id);
            BICORE_CHECK(slot.bindings.size() == bindings.size() + 1);
            BICORE_CHECK(dispatch.x == grid[0] && dispatch.y == grid[1] && dispatch.z == grid[2]);
            for (size_t entry = 0; entry < bindings.size(); ++entry) {
                const auto & actual = slot.bindings[entry];
                BICORE_CHECK(actual.binding_index == entry && actual.buffer.Get() == bindings[entry].buffer &&
                             actual.offset == bindings[entry].offset && actual.size == bindings[entry].size);
            }
            const auto & uniform = slot.bindings.back();
            BICORE_CHECK(uniform.binding_index == bindings.size() && uniform.offset == index * 256 &&
                         uniform.size == 128 && uniform.buffer.Get() == ctx->param_arena.buffer.Get());
            auto & words = dispatch_words[index];
            std::memcpy(words.data(), ctx->param_arena.upload_data.data() + uniform.offset, sizeof(words));
            for (const auto & [word, value] : known) {
                BICORE_CHECK(word < active_words);
                if (words[word] != value)
                    throw std::runtime_error(label + ": dispatch " + std::to_string(index) + ", uniform word " +
                                             std::to_string(word) + " expected " + std::to_string(value) +
                                             ", observed " + std::to_string(words[word]));
            }
            for (size_t word = active_words; word < words.size(); ++word)
                BICORE_CHECK(words[word] == 0);
#ifdef GGML_WEBGPU_GPU_PROFILE
            const auto & name = slot.pipeline.Get()->name;
            BICORE_CHECK(encoded.pipeline_names[index] == name);
            profile_name_bytes += name.size() + 1;
            pipeline_names.push_back(name);
#endif
        }
        if (repetition) {
            BICORE_CHECK(created == compiled && resources.groups_created == groups);
            // Warm dispatches borrow their pipeline and stage descriptors on the stack.
#ifdef GGML_WEBGPU_GPU_PROFILE
            // The result owns the profile labels. These fixtures use one or two dispatches.
            BICORE_CHECK(calls <= 2 * count && bytes <= (2 * count - 1) * sizeof(std::string) + profile_name_bytes);
#else
            BICORE_CHECK(calls == 0 && bytes == 0);
#endif
        }
        BICORE_CHECK(commands.writes.empty() && ctx->global_ctx->queue.Get()->pending.empty());
        ctx->bind_group_cache.end_graph();
        ctx->param_arena.flush(ctx->global_ctx->queue);
        BICORE_CHECK(commands.writes.size() == 1 && commands.executed == 0);
#ifndef GGML_WEBGPU_GPU_PROFILE
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
#endif
        const auto command = ctx->active_command_encoder.Finish();
        // Local descriptors have returned. The queued upload must own its bytes,
        // and the command/cache must retain handles after shader-library release.
        std::fill(ctx->param_arena.upload_data.begin(), ctx->param_arena.upload_data.end(), uint8_t(0xee));
        if (repetition == 2) {
            ctx->shader_lib.reset();
            ctx->bind_group_cache.slots.clear();
        }
        size_t consumed = 0;
        commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
            BICORE_CHECK(consumed < count && group.id == commands.dispatches[consumed].group);
            const auto & bindings = expected[consumed].bindings;
            const auto & words = dispatch_words[consumed];
            const auto & stored = group.bindings.back();
            BICORE_CHECK(group.bindings.size() == bindings.size() + 1);
            BICORE_CHECK(std::memcmp(stored.buffer->bytes.data() + stored.offset, words.data(), sizeof(words)) == 0);
            for (size_t index = 0; index < bindings.size(); ++index) {
                const auto & actual = group.bindings[index];
                BICORE_CHECK(actual.binding == index && actual.buffer == bindings[index].buffer &&
                             actual.offset == bindings[index].offset && actual.size == bindings[index].size);
            }
            ++consumed;
        };
        ctx->global_ctx->queue.Submit(1, &command);
        BICORE_CHECK(commands.executed == 0 && commands.submissions == 1);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(consumed == count && commands.executed == count && commands.observed_params.size() == count);
        for (size_t index = 0; index < count; ++index)
            BICORE_CHECK(commands.observed_params[index] == dispatch_words[index][0]);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(encoded.pipeline_names == pipeline_names);
#endif
        commands.on_direct_dispatch = {};
    }
}

template <typename Invoke>
static void run(const std::string & label, webgpu_context & ctx, Invoke invoke, std::vector<Binding> bindings,
                size_t active_words, std::vector<std::pair<size_t, uint32_t>> known, std::array<uint32_t, 3> grid) {
    const ExpectedDispatch expected{std::move(bindings), active_words, std::move(known), grid};
    run(label, ctx, invoke, std::span(&expected, 1));
}

static void ssm(bool post, bool prefill) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
    const uint32_t tokens = prefill ? 17 : 1, sequences = prefill ? 2 : 1;
    auto * history = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, tokens + 3, 129, sequences);
    auto * weights = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 4, 129);
    auto * output = ggml_ssm_conv(memory.get(), history, weights);
    if (post)
        output = ggml_silu(memory.get(), output);
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(memory.get(), &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    const uint32_t tiles = prefill ? 3 : 1;
    run(std::string("ssm_") + (post ? "silu_" : "plain_") + (prefill ? "prefill" : "decode"), gpu.context,
        [&] { return ggml_webgpu_ssm_conv(gpu.context, history, weights, output, post); },
        {binding(history), binding(weights), binding(output)}, 14,
        {{0, 0},
         {1, 0},
         {2, 0},
         {3, tokens + 3},
         {5, 4},
         {6, 1},
         {7, 129},
         {8, 129 * tokens},
         {9, 4},
         {10, 129},
         {11, tokens},
         {12, sequences},
         {13, tiles}},
        {5, tiles * sequences, 1});
}

static void gdn(bool fused, bool pending, bool kda, bool low_storage_limit) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 16 * 1024 * 1024; };
    gpu.context->global_ctx->capabilities.limits.maxBufferSize = 16 * 1024 * 1024;
    gpu.context->global_ctx->capabilities.limits.maxStorageBufferBindingSize = 16 * 1024 * 1024;
    const uint32_t replay_in_main_limit = fused ? 12 : 11;
    gpu.context->global_ctx->capabilities.limits.maxStorageBuffersPerShaderStage =
        low_storage_limit ? 8 : replay_in_main_limit;
    const transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
    const uint32_t tokens = kda ? 3 : 1, sequences = kda ? 2 : 1, gate_width = kda ? 128 : 1;
    auto tensor = [&](int64_t x, int64_t y, int64_t z, int64_t w) {
        return ggml_new_tensor_4d(memory.get(), GGML_TYPE_F32, x, y, z, w);
    };
    auto * q = tensor(128, 2, tokens, sequences);
    auto * k = tensor(128, 2, tokens, sequences);
    auto * v = tensor(128, 4, tokens, sequences);
    auto * g = tensor(gate_width, 4, tokens, sequences);
    auto * beta = tensor(1, 4, tokens, sequences);
    auto * state = tensor(128, 128, 4, sequences);
    auto * pk = pending ? tensor(128, 2, 5, sequences) : nullptr;
    auto * pv = pending ? tensor(128, 4, 5, sequences) : nullptr;
    auto * pgb = pending ? tensor(gate_width, 4, 10, sequences) : nullptr;
    auto * nr = pending ? ggml_new_tensor_1d(memory.get(), GGML_TYPE_I32, sequences) : nullptr;
    auto * output = ggml_gated_delta_net_ext(memory.get(), q, k, v, g, beta, state, pk, pv, pgb, nr, pending);
    auto * cache_parent = fused ? tensor(128, 128, 4, sequences + 1) : nullptr;
    auto * cache = fused ? ggml_view_4d(memory.get(), cache_parent, 128, 128, 4, sequences, cache_parent->nb[1],
                                        cache_parent->nb[2], cache_parent->nb[3], 28)
                         : nullptr;
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(memory.get(), &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, output));
    const bool split = low_storage_limit && pending;
    const std::array<uint32_t, 3> grid{4, sequences, 1};
    std::vector<Binding> bindings{binding(q), binding(k), binding(v), binding(g), binding(beta), binding(output)};
    if (cache)
        bindings.push_back(binding(cache));
    if (!split) {
        bindings.push_back(binding(state));
        if (pending)
            for (auto * value : {pk, pv, pgb, nr})
                bindings.push_back(binding(value));
    }
    const std::string label = std::string("gdn_") + (fused ? "cache_" : "plain_") + (pending ? "pending_" : "direct_") +
                              (kda ? "kda" : "scalar") + (low_storage_limit ? "_low_limit" : "_high_limit");
    auto invoke = [&] { return ggml_webgpu_gated_delta_net(gpu.context, q, k, v, g, beta, state, output, cache); };
    const uint32_t state_tail = 128 * 4 * tokens * sequences;
    ExpectedDispatch main{std::move(bindings),
                          30,
                          {{0, 4},
                           {1, tokens},
                           {2, sequences},
                           {3, state_tail},
                           {4, 128},
                           {5, 256},
                           {6, 256 * tokens},
                           {7, 128},
                           {8, 512},
                           {9, 512 * tokens},
                           {13, 2},
                           {14, 1},
                           {15, 1},
                           {16, bits(1.0f / std::sqrt(128.0f))},
                           {17, fused ? 128u * 128 : 0},
                           {18, fused ? 7u : 0},
                           {19, pending ? 5u : 0},
                           {20, pending ? 1u : 0},
                           {21, pending ? 128u : 0},
                           {22, pending ? 256u : 0},
                           {23, pending ? 1280u : 0},
                           {24, pending ? 128u : 0},
                           {25, pending ? 512u : 0},
                           {26, pending ? 2560u : 0},
                           {27, pending ? gate_width : 0},
                           {28, pending ? 4 * gate_width : 0},
                           {29, pending ? 40 * gate_width : 0}},
                          grid};
    if (split) {
        const auto * state_dst = cache ? cache : output;
        const std::array expected{
            ExpectedDispatch{{binding(state), binding(pk), binding(pv), binding(pgb), binding(nr), binding(state_dst)},
                             13,
                             {{0, 4},
                              {1, 2},
                              {2, cache ? 7u : state_tail},
                              {3, 5},
                              {4, 128},
                              {5, 256},
                              {6, 1280},
                              {7, 128},
                              {8, 512},
                              {9, 2560},
                              {10, gate_width},
                              {11, 4 * gate_width},
                              {12, 40 * gate_width}},
                             grid},
            std::move(main)};
        run(label, gpu.context, invoke, expected);
    } else {
        run(label, gpu.context, invoke, std::span(&main, 1));
    }
}

enum class Unary { silu, clamp, fill, xielu };
static void unary(Unary op, bool inplace) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
    auto * parent = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 256, 4);
    const size_t row_stride = (op == Unary::fill ? 129 : 256) * sizeof(float);
    auto * input = ggml_view_2d(memory.get(), parent, 129, 3, row_stride, 28);
    ggml_tensor * output = nullptr;
    const char * name = nullptr;
    size_t words = 0;
    switch (op) {
    case Unary::silu:
        name = "silu";
        words = 10;
        output = inplace ? ggml_silu_inplace(memory.get(), input) : ggml_silu(memory.get(), input);
        break;
    case Unary::clamp:
        name = "clamp";
        words = 12;
        output = inplace ? ggml_clamp_inplace(memory.get(), input, -2.5f, 3.25f)
                         : ggml_clamp(memory.get(), input, -2.5f, 3.25f);
        break;
    case Unary::fill:
        name = "fill";
        words = 11;
        output = inplace ? ggml_fill_inplace(memory.get(), input, 1.75f) : ggml_fill(memory.get(), input, 1.75f);
        break;
    case Unary::xielu:
        name = "xielu";
        words = 14;
        output = ggml_xielu(memory.get(), input, 0.5f, 0.75f, -1.25f, 0.125f);
        break;
    }
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(memory.get(), &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    std::vector<Binding> bindings{binding(op == Unary::fill ? output : input)};
    if (!inplace && op != Unary::fill)
        bindings.push_back(binding(output));
    std::vector<std::pair<size_t, uint32_t>> known{
        {0, 387}, {1, 7}, {2, relative(output)}, {3, 1}, {4, uint32_t(row_stride / sizeof(float))}, {7, 129},
        {8, 3},   {9, 1}};
    if (op == Unary::clamp) {
        known.emplace_back(10, bits(-2.5f));
        known.emplace_back(11, bits(3.25f));
    } else if (op == Unary::fill) {
        known.emplace_back(10, bits(1.75f));
    } else if (op == Unary::xielu) {
        // The public constructor applies softplus to alpha_n/alpha_p before
        // storing them. Verify those stored coefficients reach their wire slots.
        const float parameters[] = {ggml_get_op_params_f32(output, 1), ggml_get_op_params_f32(output, 2), -1.25f,
                                    0.125f};
        for (size_t index = 0; index < 4; ++index)
            known.emplace_back(10 + index, bits(parameters[index]));
    }
    run(std::string("unary_") + name + (inplace ? "_inplace" : "_out"), gpu.context,
        [&] { return ggml_webgpu_unary_op(gpu.context, input, output); }, bindings, words, known, {2, 1, 1});
}

static void binary(unsigned mode) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
    auto * parent = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 512);
    auto * a =
        mode >= 3 ? ggml_view_1d(memory.get(), parent, 129, 28) : ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 129);
    auto * b = mode == 3   ? a
               : mode == 4 ? ggml_view_1d(memory.get(), parent, 129, 284)
                           : ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 129);
    auto * output = mode == 1   ? ggml_add_inplace(memory.get(), a, b)
                    : mode == 2 ? ggml_add_inplace(memory.get(), b, a)
                                : ggml_add(memory.get(), a, b);
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(memory.get(), &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    std::vector<Binding> bindings;
    if (mode >= 3) {
        auto merged = binding(a);
        merged.size = std::max(offset(a) + ggml_nbytes(a), offset(b) + ggml_nbytes(b)) - merged.offset;
        bindings = {merged, binding(output)};
    } else {
        bindings = {binding(a), binding(b)};
        if (mode == 0)
            bindings.push_back(binding(output));
    }
    static const char * names[] = {"out", "inplace", "dst_src1", "same_source", "parent_views"};
    run(std::string("binary_") + names[mode], gpu.context,
        [&] { return ggml_webgpu_binary_op(gpu.context, a, b, output); }, bindings, 19,
        {{0, 129},
         {1, mode >= 3 ? 7u : 0},
         {2, mode == 4   ? 71u
             : mode == 3 ? 7u
                         : 0},
         {3, relative(output)},
         {4, 1},
         {5, 129},
         {8, 1},
         {9, 129},
         {12, 129},
         {13, 1},
         {14, 1},
         {15, 129},
         {16, 1},
         {17, 1},
         {18, 1}},
        {1, 1, 1});
}

static void copy() {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
    auto * ctx = memory.get();
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 17, 3);
    auto * target = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 17, 3);
    auto * result = ggml_cpy(ctx, input, target);
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    auto output_binding = binding(result);
    output_binding.size = (output_binding.size + 3) / 4 * 4;
    run("copy", gpu.context, [&] { return ggml_webgpu_cpy(gpu.context, input, result); },
        {binding(input), output_binding}, 17,
        {{0, 51}, {1, 0}, {2, 0}, {3, 1}, {4, 17}, {7, 1}, {8, 17}, {11, 17}, {12, 3}, {14, 17}}, {1, 1, 1});
}

static void scale(bool inplace) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
    auto * ctx = memory.get();
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 17, 3);
    auto * result =
        inplace ? ggml_scale_bias_inplace(ctx, input, 0.5f, -0.125f) : ggml_scale_bias(ctx, input, 0.5f, -0.125f);
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    std::vector<Binding> bindings{binding(input)};
    if (!inplace) {
        bindings.push_back(binding(result));
    }
    run(inplace ? "scale_inplace" : "scale", gpu.context, [&] { return ggml_webgpu_scale(gpu.context, input, result); },
        std::move(bindings), 14,
        {{0, 0}, {1, 0}, {2, 17}, {5, 17}, {8, 51}, {9, 17}, {10, 3}, {12, bits(0.5f)}, {13, bits(-0.125f)}},
        {1, 1, 1});
}

static void softmax(bool inplace, bool masked, bool has_sinks) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
    auto * ctx = memory.get();
    auto * logits = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 3, 2);
    auto * mask = masked ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, 3) : nullptr;
    auto * sinks = has_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2) : nullptr;
    auto * result = inplace ? ggml_soft_max_ext_inplace(ctx, logits, mask, 0.5f, 0.0f)
                            : ggml_soft_max_ext(ctx, logits, mask, 0.5f, 0.0f);
    if (has_sinks) {
        ggml_soft_max_add_sinks(result, sinks);
    }
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    std::vector<Binding> bindings{binding(logits)};
    if (masked) {
        bindings.push_back(binding(mask));
    }
    if (has_sinks) {
        bindings.push_back(binding(sinks));
    }
    if (!inplace) {
        bindings.push_back(binding(result));
    }
    const auto label = "softmax_" + std::to_string(bindings.size()) + "_" + std::to_string(inplace);
    run(label, gpu.context, [&] { return ggml_webgpu_soft_max(gpu.context, logits, mask, sinks, result); },
        std::move(bindings), 24,
        {{0, 0},
         {1, 0},
         {2, 0},
         {3, 0},
         {4, 16},
         {7, masked ? 16u : 0u},
         {10, 16},
         {13, 16},
         {14, 3},
         {15, 2},
         {16, masked ? 1u : 0u},
         {17, masked ? 1u : 0u},
         {18, bits(0.5f)},
         {19, bits(0.0f)},
         {20, bits(2.0f)},
         {21, bits(1.0f)},
         {22, bits(1.0f)},
         {23, 6}},
        {6, 1, 1});
}

static void rms_with_multiply(bool overwrite_weight, bool merged_input) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    const transfer_cases::Memory memory(ggml_init({65536, nullptr, true}), ggml_free);
    auto * ctx = memory.get();
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 17, 3);
    auto * weights = merged_input ? ggml_view_1d(ctx, input, 17, 17 * sizeof(float))
                                  : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 17, overwrite_weight ? 3 : 1);
    auto * normalized = ggml_rms_norm(ctx, input, 1e-5f);
    auto * result = overwrite_weight ? ggml_mul_inplace(ctx, weights, normalized) : ggml_mul(ctx, normalized, weights);
    const transfer_cases::Buffer storage(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type),
                                         ggml_backend_buffer_free);
    BICORE_CHECK(storage);
    std::vector<Binding> bindings{binding(input)};
    if (!merged_input) {
        bindings.push_back(binding(weights));
    }
    if (!overwrite_weight) {
        bindings.push_back(binding(result));
    }
    run(overwrite_weight ? "rms_overwrite"
        : merged_input   ? "rms_merged"
                         : "rms",
        gpu.context,
        [&] {
            return *ggml_webgpu_rms_norm_mul(gpu.context, input, normalized, result->src[0], result->src[1], result);
        },
        std::move(bindings), 21,
        {{0, 0},
         {1, merged_input ? 17u : 0u},
         {2, 0},
         {3, 17},
         {6, 17},
         {9, 17},
         {12, 17},
         {13, overwrite_weight ? 3u : 1u},
         {16, 17},
         {17, 3},
         {20, bits(1e-5f)}},
        {3, 1, 1});
}

static void all() {
    for (bool post : {false, true})
        for (bool prefill : {false, true})
            ssm(post, prefill);
    for (bool fused : {false, true})
        for (bool pending : {false, true})
            for (bool kda : {false, true})
                for (bool low_storage_limit : {false, true})
                    gdn(fused, pending, kda, low_storage_limit);
    for (auto op : {Unary::silu, Unary::clamp, Unary::fill})
        for (bool inplace : {false, true})
            unary(op, inplace);
    unary(Unary::xielu, false);
    for (unsigned mode = 0; mode < 5; ++mode)
        binary(mode);
    copy();
    for (bool inplace : {false, true}) {
        scale(inplace);
        for (bool masked : {false, true})
            for (bool has_sinks : {false, true})
                softmax(inplace, masked, has_sinks);
    }
    rms_with_multiply(false, false);
    rms_with_multiply(false, true);
    rms_with_multiply(true, false);
}
} // namespace host_op_params
