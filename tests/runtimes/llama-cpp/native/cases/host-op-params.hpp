#pragma once
#include <bit>
#include "support/transfer-backend.hpp"

namespace host_op_params {
struct Binding {
    WGPUBuffer buffer;
    uint64_t offset, size;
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
static void run(const std::string & label, webgpu_context & ctx, Invoke invoke, const std::vector<Binding> & expected,
                size_t active_words, const std::vector<std::pair<size_t, uint32_t>> & known,
                std::array<uint32_t, 3> grid) {
    for (unsigned repetition = 0; repetition < 3; ++repetition) {
        commands = {};
        commands.order.reserve(6);
        commands.dispatches.reserve(1);
        commands.timestamp_pairs.reserve(1);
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
        BICORE_CHECK(encoded.num_kernels == 1 && commands.dispatches.size() == 1 && ctx->bind_group_cache.cursor == 1 &&
                     ctx->bind_group_cache.slots.size() == 1);
        const auto & slot = ctx->bind_group_cache.slots.front();
        const auto & dispatch = commands.dispatches.front();
        BICORE_CHECK(slot.bindings.size() == expected.size() + 1);
        BICORE_CHECK(dispatch.x == grid[0] && dispatch.y == grid[1] && dispatch.z == grid[2]);
        for (size_t index = 0; index < expected.size(); ++index) {
            const auto & actual = slot.bindings[index];
            BICORE_CHECK(actual.binding_index == index && actual.buffer.Get() == expected[index].buffer &&
                         actual.offset == expected[index].offset && actual.size == expected[index].size);
        }
        const auto & uniform = slot.bindings.back();
        BICORE_CHECK(uniform.binding_index == expected.size() && uniform.offset == 0 && uniform.size == 128 &&
                     uniform.buffer.Get() == ctx->param_arena.buffer.Get());
        std::array<uint32_t, 32> words{};
        const auto pipeline = slot.pipeline.Get()->name;
        const std::string order(commands.order.begin(), commands.order.end());
        std::memcpy(words.data(), ctx->param_arena.upload_data.data(), sizeof(words));
        for (const auto & [word, value] : known) {
            BICORE_CHECK(word < active_words);
            if (words[word] != value)
                throw std::runtime_error(label + ": uniform word " + std::to_string(word) + " expected " +
                                         std::to_string(value) + ", observed " + std::to_string(words[word]));
        }
        for (size_t word = active_words; word < words.size(); ++word)
            BICORE_CHECK(words[word] == 0);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(order == "CPBDE" && encoded.pipeline_names.size() == 1 && encoded.pipeline_names[0] == pipeline &&
                     commands.timestamp_pairs.size() == 1);
#else
        BICORE_CHECK(order == "PBD" && commands.timestamp_pairs.empty());
#endif
        if (repetition) {
            BICORE_CHECK(created == compiled && resources.groups_created == groups);
            // A cached pipeline may still own a long name. Descriptors must
            // fit local storage; profiling additionally owns its result name.
            size_t call_budget = 1, byte_budget = pipeline.size() + 1;
#ifdef GGML_WEBGPU_GPU_PROFILE
            call_budget += 2;
            byte_budget += sizeof(std::string) + pipeline.size() + 1;
#endif
            BICORE_CHECK(calls <= call_budget && bytes <= byte_budget);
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
        unsigned consumed = 0;
        commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
            const auto & stored = group.bindings.back();
            BICORE_CHECK(group.bindings.size() == expected.size() + 1);
            BICORE_CHECK(std::memcmp(stored.buffer->bytes.data() + stored.offset, words.data(), sizeof(words)) == 0);
            for (size_t index = 0; index < expected.size(); ++index) {
                const auto & actual = group.bindings[index];
                BICORE_CHECK(actual.binding == index && actual.buffer == expected[index].buffer &&
                             actual.offset == expected[index].offset && actual.size == expected[index].size);
            }
            ++consumed;
        };
        ctx->global_ctx->queue.Submit(1, &command);
        BICORE_CHECK(commands.executed == 0 && commands.submissions == 1);
        drain_queue(ctx->global_ctx->queue.Get());
        BICORE_CHECK(consumed == 1 && commands.executed == 1 &&
                     commands.observed_params == std::vector<uint32_t>{words[0]});
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK(encoded.pipeline_names[0] == pipeline);
#endif
        commands.on_direct_dispatch = {};
    }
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

static void gdn(bool fused, bool pending, bool kda) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 16 * 1024 * 1024; };
    gpu.context->global_ctx->capabilities.limits.maxBufferSize = 16 * 1024 * 1024;
    gpu.context->global_ctx->capabilities.limits.maxStorageBufferBindingSize = 16 * 1024 * 1024;
    gpu.context->global_ctx->capabilities.limits.maxStorageBuffersPerShaderStage = 12;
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
    std::vector<Binding> bindings{binding(q),    binding(k),     binding(v),     binding(g),
                                  binding(beta), binding(state), binding(output)};
    if (cache)
        bindings.push_back(binding(cache));
    if (pending)
        for (auto * value : {pk, pv, pgb, nr})
            bindings.push_back(binding(value));
    run(std::string("gdn_") + (fused ? "cache_" : "plain_") + (pending ? "pending_" : "direct_") +
            (kda ? "kda" : "scalar"),
        gpu.context, [&] { return ggml_webgpu_gated_delta_net(gpu.context, q, k, v, g, beta, state, output, cache); },
        bindings, 30,
        {{0, 4},
         {1, tokens},
         {2, sequences},
         {3, 128 * 4 * tokens * sequences},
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
        {4, sequences, 1});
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

static void all() {
    for (bool post : {false, true})
        for (bool prefill : {false, true})
            ssm(post, prefill);
    for (bool fused : {false, true})
        for (bool pending : {false, true})
            for (bool kda : {false, true})
                gdn(fused, pending, kda);
    for (auto op : {Unary::silu, Unary::clamp, Unary::fill})
        for (bool inplace : {false, true})
            unary(op, inplace);
    unary(Unary::xielu, false);
    for (unsigned mode = 0; mode < 5; ++mode)
        binary(mode);
}
} // namespace host_op_params
