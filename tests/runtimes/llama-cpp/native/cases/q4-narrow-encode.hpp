#pragma once

namespace q4_narrow_encoder_cases {
static void all() {
    for (const uint32_t subgroup : {16u, 32u}) {
        for (const auto [type, k, m] :
             {std::tuple{GGML_TYPE_Q4_0, 7680, 2048}, std::tuple{GGML_TYPE_Q4_0, 2048, 2048},
              std::tuple{GGML_TYPE_Q4_K, 2048, 2048}, std::tuple{GGML_TYPE_Q4_0, 2048, 1536},
              std::tuple{GGML_TYPE_Q4_0, 4096, 1536}, std::tuple{GGML_TYPE_Q4_0, 2048, 512}}) {
            for (const bool requested : {false, true}) {
                if (requested && (subgroup != 16 || type != GGML_TYPE_Q4_0 || k != 2048 || m != 512)) {
                    continue;
                }
                auto context = recording_context();
                context->batch_compute_passes = false;
                auto & caps = context->global_ctx->capabilities;
                caps.supports_subgroups = true;
                caps.min_subgroup_size = requested ? 8 : subgroup;
                caps.max_subgroup_size = requested ? 32 : subgroup;
                caps.subgroup_size_control_enabled = requested;
                caps.limits.maxComputeInvocationsPerWorkgroup = 256;
                caps.limits.maxComputeWorkgroupSizeX = 256;
                caps.limits.maxComputeWorkgroupsPerDimension = 65535;
                caps.limits.minStorageBufferOffsetAlignment = 256;
                const auto arena = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
                    ggml_init({128 * 1024, nullptr, true}), ggml_free);
                BICORE_CHECK(arena);
                auto * w = ggml_new_tensor_2d(arena.get(), type, k, m);
                auto * x = ggml_new_tensor_2d(arena.get(), GGML_TYPE_F32, k, 1);
                auto * d = ggml_mul_mat(arena.get(), w, x);
                const std::array tensors{w, x, d};
                const std::array prefixes{type == GGML_TYPE_Q4_K ? 144u : 36u, 12u, 12u};
                BICORE_CHECK(prefixes[0] % ggml_type_size(type) == 0);
                std::array<ggml_backend_buffer, 3> allocations{};
                std::vector<ggml_backend_webgpu_buffer_context> backing;
                backing.reserve(tensors.size());
                for (size_t i = 0; i < tensors.size(); ++i) {
                    auto * buffer = new WGPUBufferImpl;
                    buffer->logical_size = ROUNDUP_POW2(prefixes[i] + ggml_nbytes(tensors[i]), 4);
                    buffer->usage = WGPUBufferUsage_Storage;
                    backing.emplace_back(wgpu::Buffer::Acquire(buffer), "Q4 independent matvec", context->global_ctx);
                    allocations[i].size = buffer->logical_size;
                    allocations[i].context = &backing.back();
                    tensors[i]->buffer = &allocations[i];
                    tensors[i]->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + prefixes[i]);
                }
                const auto info = ggml_webgpu_mat_context(context, w, x, d);
                const auto pipeline = context->shader_lib->get_mul_mat_vec_pipeline(info, false, false);
                const auto & decisions =
                    *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(pipeline.context.get());
                BICORE_CHECK(decisions.wg_size == 128 && decisions.outputs_per_wg == 4 * (128 / subgroup));
                BICORE_CHECK(decisions.requested_subgroup_size == (requested ? 16u : 0u));
                commands = {};
                context->param_arena.reset();
                context->active_command_encoder = context->global_ctx->device.CreateCommandEncoder();
                context->bind_group_cache.begin_graph(0);
                BICORE_CHECK(ggml_webgpu_mul_mat(context, w, x, d).num_kernels == 1);
                BICORE_CHECK(commands.dispatches.size() == 1 &&
                             commands.dispatches[0].pipeline == pipeline.pipeline.Get()->id);
                BICORE_CHECK(commands.dispatches[0].x == uint32_t(m) / decisions.outputs_per_wg &&
                             commands.dispatches[0].y == 1 && commands.dispatches[0].z == 1);
                const auto & slots = context->bind_group_cache.slots;
                BICORE_CHECK(slots.size() == 1 && slots[0].bindings.size() == 4);
                for (size_t i = 0; i < tensors.size(); ++i) {
                    const auto & binding = slots[0].bindings[i];
                    BICORE_CHECK(binding.buffer.Get() == backing[i].buffer.Get());
                    BICORE_CHECK(binding.offset == 0 && binding.size == allocations[i].size);
                    BICORE_CHECK(binding.size % 4 == 0 && binding.offset % 256 == 0);
                }
                std::array<uint32_t, 16> params{};
                std::memcpy(params.data(), context->param_arena.upload_data.data() + slots[0].bindings[3].offset,
                            sizeof(params));
                BICORE_CHECK(params[0] == prefixes[0] / ggml_type_size(type) && params[1] == 3 && params[2] == 3);
                BICORE_CHECK(params[3] == uint32_t(m) && params[4] == 1 && params[5] == uint32_t(k) &&
                             params[6] == k / ggml_blck_size(type));
                if (requested) {
                    const std::array<uint32_t, 16> expected = {2,     3,    3,     512,  1, 2048, 64, 2048,
                                                               32768, 2048, 32768, 2048, 1, 1,    1,  1};
                    BICORE_CHECK(params == expected);
                }
#ifdef GGML_WEBGPU_GPU_PROFILE
                BICORE_CHECK(commands.timestamp_pairs.size() == 1);
#endif
                context->bind_group_cache.end_graph();
                const auto encoded = context->active_command_encoder.Finish();
                context->global_ctx->queue.Submit(1, &encoded);
                drain_queue(context->global_ctx->queue.Get());
            }
        }
    }
}
} // namespace q4_narrow_encoder_cases
