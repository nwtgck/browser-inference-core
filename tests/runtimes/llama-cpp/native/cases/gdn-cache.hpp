#pragma once

#include "support/transfer-backend.hpp"

namespace gdn_cache_cases {

enum class Consumer { none, snapshot, whole_output, cpu_snapshot, cpu_whole_output, inactive_copy };

struct CacheLayout {
    size_t prefix = 28;
    uint32_t alignment = 256;
    bool vec4 = false;
};

static void verify(bool alias, Consumer consumer, int64_t width = 16, int64_t heads = 2, CacheLayout layout = {},
                   const std::filesystem::path & shader_output = {}) {
    using namespace transfer_cases;
    const int64_t state_elements = width * width * heads;
    const size_t cell_bytes = state_elements * sizeof(float);
    const size_t scores_bytes = width * heads * sizeof(float);
    const bool fuse = consumer == Consumer::none;
    const bool inactive = consumer == Consumer::inactive_copy;
    const bool cpu_reader = consumer == Consumer::cpu_snapshot || consumer == Consumer::cpu_whole_output;
    const bool read_whole = consumer == Consumer::whole_output || consumer == Consumer::cpu_whole_output;
    const size_t source_offset = cell_bytes + (alias && fuse ? layout.prefix : 0);
    const size_t target_offset = alias ? source_offset : 2 * cell_bytes;

    Backend gpu(BackendKind::webgpu);
    Backend cpu(BackendKind::host);
    auto & limits = gpu.context->global_ctx->capabilities.limits;
    limits.minStorageBufferOffsetAlignment = layout.alignment;
    limits.maxStorageBufferBindingSize =
        std::max<uint64_t>(limits.maxStorageBufferBindingSize, scores_bytes + cell_bytes + 256);
    limits.maxBufferSize = std::max<uint64_t>(limits.maxBufferSize, 3 * cell_bytes + 256);
    const Memory persistent(ggml_init({32768, nullptr, true}), ggml_free);
    const Memory graph_memory(ggml_init({65536, nullptr, true}), ggml_free);
    auto * ctx = graph_memory.get();
    auto * cache = ggml_new_tensor_2d(persistent.get(), GGML_TYPE_F32, state_elements, 3);
    const Buffer cache_storage(ggml_backend_alloc_ctx_tensors_from_buft(persistent.get(), &gpu.type),
                               ggml_backend_buffer_free);
    BICORE_CHECK(cache_storage);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, 1, 1, 1);
    auto * k = ggml_dup_tensor(ctx, q);
    auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, heads, 1, 1);
    auto * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, heads, 1, 1);
    auto * beta = ggml_dup_tensor(ctx, g);
    auto * cell = ggml_view_2d(ctx, cache, state_elements, 1, cell_bytes, source_offset);
    auto * state = ggml_reshape_4d(ctx, cell, width, width, heads, 1);
    auto * gdn = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    auto * snapshot = ggml_view_1d(ctx, gdn, state_elements, scores_bytes);
    auto * target = ggml_view_2d(ctx, cache, state_elements, 1, cell_bytes, target_offset);
    auto * copy = ggml_cpy(ctx, snapshot, target);
    auto * scores = ggml_view_1d(ctx, gdn, width * heads, 0);
    auto * output = ggml_dup(ctx, scores);
    auto * graph = ggml_new_graph_custom(ctx, 128, false);
    if (inactive) {
        ggml_tensor * choices[] = {copy, output};
        BICORE_CHECK(ggml_build_forward_select(graph, choices, 2, 1) == output);
        BICORE_CHECK((gdn->flags & GGML_TENSOR_FLAG_COMPUTE) && !(copy->flags & GGML_TENSOR_FLAG_COMPUTE));
    } else {
        ggml_build_forward_expand(graph, copy);
        ggml_build_forward_expand(graph, output);
    }

    ggml_tensor * reader = nullptr;
    if (!fuse && !inactive) {
        reader = ggml_dup(ctx, read_whole ? gdn : snapshot);
        ggml_build_forward_expand(graph, reader);
    }
    Scheduler scheduler(nullptr, ggml_backend_sched_free);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(nullptr, ggml_gallocr_free);
    if (cpu_reader) {
        ggml_backend_t backends[] = {&gpu.backend, &cpu.backend};
        scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, 128, false, true));
        BICORE_CHECK(scheduler);
        for (auto * value : {cache, q, k, v, g, beta, cell, state, gdn, snapshot, target, copy, scores, output}) {
            ggml_backend_sched_set_tensor_backend(scheduler.get(), value, &gpu.backend);
        }
        ggml_backend_sched_set_tensor_backend(scheduler.get(), reader, &cpu.backend);
        const auto * original = reader->src[0];
        const size_t slot = ggml_hash_find(&graph->visited_hash_set, original);
        BICORE_CHECK(ggml_backend_sched_alloc_graph(scheduler.get(), graph));
        BICORE_CHECK(ggml_backend_sched_get_n_splits(scheduler.get()) >= 2);
        BICORE_CHECK(reader->src[0] != original && !reader->src[0]->view_src);
        BICORE_CHECK(graph->use_counts[slot] == (read_whole ? 3 : 2));
    } else {
        allocator.reset(ggml_gallocr_new(&gpu.type));
        BICORE_CHECK(ggml_gallocr_alloc_graph(allocator.get(), graph));
    }

    const auto node_index = [&](const ggml_tensor * tensor) {
        return int(std::find(graph->nodes, graph->nodes + graph->n_nodes, tensor) - graph->nodes);
    };
    const int first = node_index(gdn);
    const int last = node_index(copy);
    BICORE_CHECK(first < last && last < graph->n_nodes);
    auto slice = ggml_graph_view(graph, first, last + 1);
    webgpu_fusion_view_sources views(slice);
    auto & webgpu = gpu.context;
    commands = {};
    webgpu->param_arena.reset();
    webgpu->bind_group_cache.begin_graph(0);
    webgpu->active_command_encoder = webgpu->global_ctx->device.CreateCommandEncoder();
#ifdef GGML_WEBGPU_GPU_PROFILE
    webgpu->profile_timestamp_query_count = 0;
#else
    webgpu->active_compute_pass = webgpu->active_command_encoder.BeginComputePass();
#endif
    int consumed = 1;
    const auto encoded = ggml_webgpu_encode(webgpu, &slice, 0, views, consumed);
    BICORE_CHECK(encoded && encoded->num_kernels == 1 && commands.dispatches.size() == 1);
    BICORE_CHECK(consumed == (fuse ? slice.n_nodes : 1));
    const auto & slot = webgpu->bind_group_cache.slots.front();
    const auto & pipeline = *slot.pipeline.Get();
    const bool reload = fuse && alias && width == 128 && heads == 32;
    const auto * expected = !fuse         ? "gated_delta_net_f32"
                            : layout.vec4 ? "gated_delta_net_f32_fused_cache_inplace_t1_reload_vec4"
                            : reload      ? "gated_delta_net_f32_fused_cache_inplace_t1_reload"
                            : alias       ? "gated_delta_net_f32_fused_cache_inplace"
                                          : "gated_delta_net_f32_fused_cache";
    BICORE_CHECK(pipeline.name == expected);
    BICORE_CHECK(commands.dispatches[0].x == uint32_t(heads) && commands.dispatches[0].y == 1);
    if (fuse && alias) {
        BICORE_CHECK(slot.bindings.size() == 8 && slot.bindings[6].binding_index == 6 &&
                     slot.bindings[7].binding_index == 7);
        const size_t binding_offset = source_offset & ~size_t(layout.alignment - 1);
        const size_t prefix = source_offset - binding_offset;
        BICORE_CHECK(slot.bindings[6].offset == binding_offset && slot.bindings[6].size == cell_bytes + prefix);
        uint32_t state_offset;
        std::memcpy(&state_offset,
                    webgpu->param_arena.upload_data.data() + slot.bindings[7].offset + 18 * sizeof(uint32_t),
                    sizeof(state_offset));
        BICORE_CHECK(state_offset == prefix / sizeof(float));
        if (!reload) {
            BICORE_CHECK(pipeline.code.find("state[i] = dst_fuse[snap_off") != std::string::npos);
        }
    }
    if (reload && !shader_output.empty()) {
        std::filesystem::create_directories(shader_output);
        std::ofstream shader(shader_output / (std::string(expected) + ".wgsl"));
        shader << pipeline.code;
        BICORE_CHECK(shader.good());
    }
    if (layout.vec4) {
        // Check that an unaligned caller can still select the scalar pipeline on the same device.
        ggml_webgpu_shader_lib_context scalar = {};
        scalar.src2 = v;
        scalar.src3 = g;
        scalar.dst = gdn;
        scalar.dst_fuse = target;
        scalar.gdn_inplace_cache = true;
        scalar.max_storage_buffers = limits.maxStorageBuffersPerShaderStage;
        const auto & fallback = webgpu->shader_lib->get_gated_delta_net_pipeline(scalar);
        BICORE_CHECK(fallback.pipeline.Get() != &pipeline &&
                     fallback.name == "gated_delta_net_f32_fused_cache_inplace_t1_reload");
    }
#ifdef GGML_WEBGPU_GPU_PROFILE
    BICORE_CHECK(encoded->pipeline_names.size() == 1 && encoded->pipeline_names[0] == expected);
    BICORE_CHECK(commands.timestamp_pairs.size() == 1);
#endif
    if (!fuse) {
        consumed = 1;
        const auto copied = ggml_webgpu_encode(webgpu, &slice, last - first, views, consumed);
        if (inactive) {
            BICORE_CHECK(!copied && commands.dispatches.size() == 1);
        } else {
            BICORE_CHECK(copied && copied->num_kernels == 1 && commands.dispatches.size() == 2);
            BICORE_CHECK(webgpu->bind_group_cache.slots[1].pipeline.Get()->name == "cpy_f32_f32");
        }
    }
#ifndef GGML_WEBGPU_GPU_PROFILE
    webgpu->active_compute_pass.End();
    webgpu->active_compute_pass = nullptr;
#endif
}

static void capture_four_token_replay(const std::filesystem::path & output, uint32_t storage_bindings) {
    using namespace transfer_cases;
    constexpr int64_t width = 128, query_heads = 16, value_heads = 32, tokens = 4;
    Backend gpu(BackendKind::webgpu);
    auto & webgpu = gpu.context;
    auto & limits = webgpu->global_ctx->capabilities.limits;
    limits.maxStorageBuffersPerShaderStage = storage_bindings;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 16 * 1024 * 1024;
    gpu.type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 16 * 1024 * 1024; };
    const Memory memory(ggml_init({32768, nullptr, true}), ggml_free);
    auto * ctx = memory.get();
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, query_heads, tokens, 1);
    auto * k = ggml_dup_tensor(ctx, q);
    auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, value_heads, tokens, 1);
    auto * gate = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, value_heads, tokens, 1);
    auto * beta = ggml_dup_tensor(ctx, gate);
    auto * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, width, value_heads, 1);
    auto * pending_k = ggml_dup_tensor(ctx, k);
    auto * pending_v = ggml_dup_tensor(ctx, v);
    auto * pending_gates = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, value_heads, 2 * tokens, 1);
    auto * pending_count = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto * gdn = ggml_gated_delta_net_ext(ctx, q, k, v, gate, beta, state, pending_k, pending_v, pending_gates,
                                          pending_count, true);
    const Buffer allocation(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &gpu.type), ggml_backend_buffer_free);
    BICORE_CHECK(allocation);

    commands = {};
    webgpu->bind_group_cache.begin_graph(0);
    webgpu->active_command_encoder = webgpu->global_ctx->device.CreateCommandEncoder();
#ifndef GGML_WEBGPU_GPU_PROFILE
    webgpu->active_compute_pass = webgpu->active_command_encoder.BeginComputePass();
#endif
    const auto encoded = ggml_webgpu_gated_delta_net(webgpu, q, k, v, gate, beta, state, gdn, nullptr);
    const bool split = storage_bindings == 8;
    BICORE_CHECK(commands.dispatches.size() == (split ? 2 : 1) && encoded.num_kernels == commands.dispatches.size());
    const auto & slots = webgpu->bind_group_cache.slots;
    for (size_t i = 0; i < commands.dispatches.size(); ++i) {
        BICORE_CHECK(commands.dispatches[i].x == value_heads && commands.dispatches[i].y == 1);
        const auto & slot = slots[i];
        const auto & pipeline = *slot.pipeline.Get();
        const bool state_replay = split && i == 0;
        const auto * expected = state_replay ? "gated_delta_net_replay_f32"
                                : split      ? "gated_delta_net_f32_replay_split"
                                             : "gated_delta_net_f32_replay";
        BICORE_CHECK(pipeline.name == expected);
        BICORE_CHECK(slot.bindings.size() == (state_replay ? 7 : split ? 7 : 12));
        std::ofstream shader(output / (pipeline.name + ".wgsl"));
        shader << pipeline.code;
        BICORE_CHECK(shader.good());
        const auto offset = slot.bindings.back().offset;
        const size_t bytes = (state_replay ? 13 : 30) * sizeof(uint32_t);
        BICORE_CHECK(offset + bytes <= webgpu->param_arena.upload_data.size());
        std::ofstream params(output / (pipeline.name + ".params"), std::ios::binary);
        params.write(reinterpret_cast<const char *>(webgpu->param_arena.upload_data.data() + offset), bytes);
        BICORE_CHECK(params.good());
    }
#ifndef GGML_WEBGPU_GPU_PROFILE
    webgpu->active_compute_pass.End();
    webgpu->active_compute_pass = nullptr;
#endif
}

static void all(const std::filesystem::path & shader_output) {
    for (const bool alias : {false, true}) {
        for (const auto consumer : {Consumer::none, Consumer::snapshot, Consumer::whole_output, Consumer::cpu_snapshot,
                                    Consumer::cpu_whole_output, Consumer::inactive_copy}) {
            verify(alias, consumer);
        }
    }
    verify(true, Consumer::none, 128, 32, {}, shader_output);
    verify(true, Consumer::none, 128, 32, {.prefix = 0, .vec4 = true}, shader_output);
    verify(true, Consumer::none, 128, 32, {.prefix = 16, .vec4 = true});
    verify(true, Consumer::none, 128, 32, {.prefix = 4, .alignment = 4});
    verify(false, Consumer::none, 128, 32);
    verify(true, Consumer::snapshot, 128, 32);
    capture_four_token_replay(shader_output, 8);
    capture_four_token_replay(shader_output, 11);
}

} // namespace gdn_cache_cases
