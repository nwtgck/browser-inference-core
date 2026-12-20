#pragma once

namespace indexed_weight_window_cases {

struct Shape {
    ggml_type type;
    int64_t k, m, experts, selected, input_rows;
    uint64_t first_experts;
    uint32_t extra_bindings;
    ggml_prec accumulator = GGML_PREC_UNDEFINED;
};

constexpr Shape q4_gate{GGML_TYPE_Q4_0, 2816, 1408, 128, 8, 1, 43, 2};
constexpr Shape q4_down{GGML_TYPE_Q4_0, 704, 2816, 128, 8, 8, 64, 1};
constexpr Shape iq4_xs_gate{GGML_TYPE_IQ4_XS, 2048, 512, 256, 8, 1, 128, 1};
constexpr Shape q4_k_gate{GGML_TYPE_Q4_K, 2048, 512, 256, 8, 1, 128, 1};
constexpr Shape q5_k_gate{GGML_TYPE_Q5_K, 2048, 512, 256, 8, 1, 128, 1};
constexpr Shape q4_k_down{GGML_TYPE_Q4_K, 512, 2048, 256, 8, 8, 128, 1};
constexpr Shape q5_k_down{GGML_TYPE_Q5_K, 512, 2048, 256, 8, 8, 128, 1};
constexpr Shape q6_k_down{GGML_TYPE_Q6_K, 512, 2048, 256, 8, 8, 128, 1};
constexpr Shape mxfp4{GGML_TYPE_MXFP4, 2880, 2880, 32, 4, 4, 16, 1};
constexpr Shape iq4_gate{GGML_TYPE_IQ4_NL, 2304, 2304, 128, 8, 1, 43, 2};
constexpr Shape iq4_down{GGML_TYPE_IQ4_NL, 1152, 2304, 128, 8, 8, 64, 1};
constexpr Shape nvfp4_gate{GGML_TYPE_NVFP4, 2304, 2304, 128, 8, 1, 43, 2, GGML_PREC_BF16};
constexpr Shape nvfp4_down{GGML_TYPE_NVFP4, 1152, 2304, 128, 8, 8, 64, 1, GGML_PREC_F32};
constexpr uint64_t alignment = 256;
constexpr uint64_t storage_cap = 128 * 1024 * 1024;

static void check_encoded(const Shape & shape, int64_t tokens, bool subgroups = true, bool indirect = false,
                          uint32_t workgroup_storage = 32768, uint64_t binding_cap = storage_cap,
                          uint32_t fixed_subgroup_width = 0) {
    transfer_cases::Backend gpu(transfer_cases::BackendKind::webgpu);
    gpu.type.iface.get_name = ggml_backend_webgpu_buffer_type_get_name;
    transfer_cases::Memory memory(ggml_init({128 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto & global = *gpu.context->global_ctx;
    auto & caps = global.capabilities;
    auto & limits = caps.limits;
    limits.maxBufferSize = 512 * 1024 * 1024;
    limits.maxStorageBufferBindingSize = binding_cap;
    limits.maxComputeWorkgroupStorageSize = workgroup_storage;
    caps.supports_subgroups = subgroups;
    caps.supports_dot_product = true;
    caps.min_subgroup_size = fixed_subgroup_width ? fixed_subgroup_width : 8;
    caps.max_subgroup_size = fixed_subgroup_width ? fixed_subgroup_width : 32;
    using phase = webgpu_global_context_struct::indexed_live_grid_phase;
    if (indirect) {
        wgpu::BufferDescriptor descriptor{};
        descriptor.size = 3 * sizeof(uint32_t);
        descriptor.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect;
        global.indexed_live_grid_args = global.device.CreateBuffer(&descriptor);
    }
    global.indexed_live_grid_state.store(indirect ? phase::ready : phase::rejected);

    auto * weights = ggml_new_tensor_3d(memory.get(), shape.type, shape.k, shape.m, shape.experts);
    auto * input = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, shape.k, shape.input_rows, tokens);
    auto * ids = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, shape.selected, tokens);
    auto * scale = ggml_needs_scale(shape.type) ? ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 1) : nullptr;
    auto * output = ggml_mul_mat_id_ext(memory.get(), weights, input, ids, scale, nullptr);
    if (shape.accumulator != GGML_PREC_UNDEFINED) {
        BICORE_CHECK(ggml_prec_set_acc(output, shape.accumulator));
    }
    const std::array operands{weights, input, ids, output, scale};
    const auto plan = ggml_webgpu_indexed_weight_windows(weights, limits);
    BICORE_CHECK(plan && plan->extra_bindings() == shape.extra_bindings);
    BICORE_CHECK(plan->first == shape.first_experts * weights->nb[2]);
    BICORE_CHECK(!plan->third || plan->first == plan->second);
    BICORE_CHECK(plan->total() == ggml_nbytes(weights));

    auto * load_input = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, shape.k, shape.selected, 512);
    auto * load_ids = ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, shape.selected, 512);
    auto * load_op = ggml_mul_mat_id_ext(memory.get(), weights, load_input, load_ids, scale, nullptr);
    if (shape.accumulator != GGML_PREC_UNDEFINED) {
        BICORE_CHECK(ggml_prec_set_acc(load_op, shape.accumulator));
    }
    transfer_cases::Buffer dummy(ggml_backend_buft_alloc_buffer(&gpu.type, 0), ggml_backend_buffer_free);
    for (auto * operand : {weights, load_input, load_ids})
        operand->buffer = dummy.get();
    const auto get_storage = reinterpret_cast<ggml_webgpu_get_expert_storage_v1_t>(
        ggml_backend_reg_get_proc_address(&gpu.registry, GGML_WEBGPU_EXPERT_STORAGE_V1));
    BICORE_CHECK(get_storage);
    const auto & storage_policy = *get_storage();
    BICORE_CHECK(!weights->data && !ggml_backend_dev_supports_op(&gpu.device, load_op));
    BICORE_CHECK(storage_policy.supports(&gpu.device, load_op));
    {
        transfer_cases::Backend foreign(transfer_cases::BackendKind::webgpu);
        foreign.type.iface.get_name = ggml_backend_webgpu_buffer_type_get_name;
        transfer_cases::Buffer foreign_dummy(ggml_backend_buft_alloc_buffer(&foreign.type, 0),
                                             ggml_backend_buffer_free);
        weights->buffer = foreign_dummy.get();
        BICORE_CHECK(!ggml_backend_dev_supports_op(&gpu.device, load_op));
        BICORE_CHECK(!storage_policy.supports(&gpu.device, load_op));
    }
    weights->buffer = nullptr;
    weights->data = webgpu_ptr_base;
    BICORE_CHECK(!ggml_backend_dev_supports_op(&gpu.device, load_op));
    BICORE_CHECK(!storage_policy.supports(&gpu.device, load_op));
    weights->data = nullptr;
    weights->buffer = dummy.get();
    const uint32_t old_storage_count = limits.maxStorageBuffersPerShaderStage;
    limits.maxStorageBuffersPerShaderStage = 4 + shape.extra_bindings;
    BICORE_CHECK(!storage_policy.supports(&gpu.device, load_op));
    limits.maxStorageBuffersPerShaderStage = old_storage_count;
    const uint64_t old_max = limits.maxBufferSize;
    limits.maxBufferSize = plan->total() - 1;
    BICORE_CHECK(!storage_policy.supports(&gpu.device, load_op));
    limits.maxBufferSize = old_max;
    if (plan->third) {
        limits.maxStorageBufferBindingSize = (plan->total() - 1) / 3;
        BICORE_CHECK(!storage_policy.supports(&gpu.device, load_op));
    }
    if (shape.experts == 256) {
        limits.maxStorageBufferBindingSize = plan->total() / 2 - 4;
        BICORE_CHECK(!storage_policy.supports(&gpu.device, load_op));
    }
    limits.maxStorageBufferBindingSize = plan->total();
    BICORE_CHECK(!storage_policy.supports(&gpu.device, load_op));
    limits.maxStorageBufferBindingSize = binding_cap;
    weights->buffer = nullptr;

    std::vector<transfer_cases::Buffer> storage;
    for (auto * tensor : operands) {
        if (!tensor) {
            continue;
        }
        // Leave room for a binding-relative activation offset in the packed down cases.
        const bool packed_down = shape.type == GGML_TYPE_Q6_K || (shape.type == GGML_TYPE_Q4_K && shape.k == 512);
        const size_t size = ggml_backend_buft_get_alloc_size(&gpu.type, tensor) +
                            alignment * (tensor == input && packed_down && tokens == 1 ? 2 : 1);
        auto * handle = new WGPUBufferImpl;
        handle->logical_size = size;
        handle->usage = WGPUBufferUsage_Storage;
        auto * context = new ggml_backend_webgpu_buffer_context(wgpu::Buffer::Acquire(handle), "expert storage",
                                                                gpu.context->global_ctx);
        storage.emplace_back(ggml_backend_buffer_init(&gpu.type, ggml_backend_webgpu_buffer_interface, context, size),
                             ggml_backend_buffer_free);
        auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(storage.back().get()));
        BICORE_CHECK(ggml_backend_tensor_alloc(storage.back().get(), tensor, base + alignment) == GGML_STATUS_SUCCESS);
    }
    BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, output));
    if (shape.type == GGML_TYPE_IQ1_M || shape.experts == 256) {
        BICORE_CHECK(!storage_policy.supports(&gpu.device, output));
        auto * weight_handle = ggml_webgpu_tensor_buf(weights).Get();
        const uint64_t physical_size = weight_handle->logical_size;
        weight_handle->logical_size = alignment + plan->total() - 1;
        BICORE_CHECK(!ggml_backend_dev_supports_op(&gpu.device, output));
        weight_handle->logical_size = physical_size;
        auto * const aligned_data = weights->data;
        weights->data = static_cast<uint8_t *>(aligned_data) - sizeof(uint32_t);
        BICORE_CHECK(!ggml_backend_dev_supports_op(&gpu.device, output));
        weights->data = aligned_data;
    }
    auto * graph = ggml_new_graph_custom(memory.get(), 16, false);
    ggml_build_forward_expand(graph, output);
    commands = {};
    // The recorder substitutes for the device writes to the grid argument.
    const uint32_t row_tile = workgroup_storage == 16384 ? 80 : 128;
    const std::array<uint32_t, 3> expected_grid{uint32_t(CEIL_DIV(shape.m, row_tile)), 1, 1};
    if (indirect) {
        commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
            if (group.bindings.size() == 4) {
                return; // scale epilogue
            }
            BICORE_CHECK(group.bindings.size() == 6);
            const auto & args = group.bindings[4];
            const auto & uniform = group.bindings[5];
            uint32_t rows = 0;
            std::memcpy(&rows, uniform.buffer->bytes.data() + uniform.offset + 7 * sizeof(uint32_t), sizeof(rows));
            BICORE_CHECK(rows == expected_grid[0] && args.buffer == global.indexed_live_grid_args.Get());
            std::memcpy(args.buffer->bytes.data(), expected_grid.data(), sizeof(expected_grid));
        };
    }
    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(&gpu.backend);
    commands.on_direct_dispatch = {};
    const std::size_t count = tokens == 1 ? 1 : 2;
    BICORE_CHECK(commands.dispatches.size() == count + (scale ? 1 : 0));
    const auto & main_dispatch = commands.dispatches[count - 1];
    BICORE_CHECK((main_dispatch.arguments != nullptr) == indirect);
    if (indirect) {
        BICORE_CHECK(commands.indirect_grids.size() == 1 && commands.indirect_grids.front() == expected_grid);
    }
    const auto & main = gpu.context->bind_group_cache.slots[count - 1];
    if (scale) {
        const auto & epilogue = gpu.context->bind_group_cache.slots[count];
        BICORE_CHECK(epilogue.pipeline.Get()->name.starts_with("mul_mat_scale") && epilogue.bindings.size() == 4);
        BICORE_CHECK(epilogue.bindings[1].buffer.Get() == ggml_webgpu_tensor_buf(ids).Get());
    }
    const unsigned original_storage = tokens == 1 ? 4 : 5;
    BICORE_CHECK(main.bindings.size() == original_storage + shape.extra_bindings + 1);
    const auto & first = main.bindings[0];
    BICORE_CHECK(first.offset == alignment && first.size == plan->first);
    const auto & second = main.bindings[original_storage];
    BICORE_CHECK(second.buffer.Get() == first.buffer.Get() && second.offset == alignment + plan->first &&
                 second.size == plan->second);
    if (plan->third) {
        const auto & third = main.bindings[original_storage + 1];
        BICORE_CHECK(third.buffer.Get() == first.buffer.Get() &&
                     third.offset == alignment + plan->first + plan->second && third.size == plan->third);
    }
    const auto & params = main.bindings.back();
    const auto * bytes = params.buffer.Get()->bytes.data() + params.offset;
    std::array<uint32_t, 2> boundaries{};
    std::memcpy(boundaries.data(), bytes + 13 * sizeof(uint32_t), shape.extra_bindings * sizeof(uint32_t));
    BICORE_CHECK(boundaries[0] == plan->first / 4);
    if (plan->third) {
        BICORE_CHECK(boundaries[1] == (plan->first + plan->second) / 4);
    }
    const auto & shader = *main.pipeline.Get();
    BICORE_CHECK(shader.name.find("_split_weights") != std::string::npos);
    const bool exact_iq2 = shape.type == GGML_TYPE_IQ2_S && tokens == 1 && subgroups;
    BICORE_CHECK((shader.code.find("let qs_pair = load_u16_at_src0(block_byte_base + 2u + half_offset);") !=
                  std::string::npos) == exact_iq2);
    BICORE_CHECK((shader.name.find("_split_weights3") != std::string::npos) == (shape.extra_bindings == 2));
    const bool iq2 = shape.type == GGML_TYPE_IQ2_XXS || shape.type == GGML_TYPE_IQ2_XS || shape.type == GGML_TYPE_IQ2_S;
    const bool iq3 = shape.type == GGML_TYPE_IQ3_XXS || shape.type == GGML_TYPE_IQ3_S;
    const bool stream_columns = iq3 && tokens > 1 && tokens <= 32 && workgroup_storage >= 10512;
    BICORE_CHECK((shader.name.find("_stream_columns") != std::string::npos) == stream_columns);
    const bool short_iq2_rows = shape.type == GGML_TYPE_IQ2_S && tokens == 14;
    BICORE_CHECK((shader.name.find("_row_vectors") != std::string::npos) ==
                 (((iq2 || iq3) && tokens == 128) || short_iq2_rows));
    if (tokens == 1) {
        const bool independent = subgroups && (shape.type != GGML_TYPE_IQ1_M || fixed_subgroup_width != 0) &&
                                 (shape.experts != 256 || caps.max_subgroup_size == 32);
        const uint32_t independent_width = independent ? caps.max_subgroup_size : 0;
        if (independent_width) {
            BICORE_CHECK(shader.name.find("_independent_sg" + std::to_string(independent_width) + "_wg128") !=
                         std::string::npos);
        } else {
            BICORE_CHECK(shader.name.find(subgroups ? "_sg_reduce" : "_wg_reduce") != std::string::npos);
        }
        const bool q6_down_r8 = shape.type == GGML_TYPE_Q6_K && independent_width == 32 && caps.min_subgroup_size == 32;
        if (shape.type == GGML_TYPE_Q6_K) {
            BICORE_CHECK((shader.name.find("_r8") != std::string::npos) == q6_down_r8);
        }
        const uint32_t rows_per_subgroup = q6_down_r8 ? 8 : 4;
        const uint32_t rows_per_group = independent_width ? rows_per_subgroup * (128 / independent_width) : 4;
        BICORE_CHECK(main_dispatch.x == CEIL_DIV(shape.m, rows_per_group) * shape.selected);
        if (shape.experts == 256) {
            const auto split_pipeline = main_dispatch.pipeline;
            limits.maxStorageBufferBindingSize = plan->total();
            BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, output));
            commands = {};
            BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(&gpu.backend);
            BICORE_CHECK(commands.dispatches.size() == 1 && commands.dispatches.front().pipeline != split_pipeline);
            const bool q4_down_r8 = shape.type == GGML_TYPE_Q4_K && shape.k == 512 && independent_width == 32 &&
                                    caps.min_subgroup_size == 32;
            const bool packed_down = q6_down_r8 || q4_down_r8;
            const uint32_t unsplit_rows = packed_down ? 8 : 4;
            const uint32_t unsplit_rows_per_group = independent_width ? unsplit_rows * (128 / independent_width) : 4;
            BICORE_CHECK(commands.dispatches.front().x == CEIL_DIV(shape.m, unsplit_rows_per_group) * shape.selected);
            const auto & unsplit = gpu.context->bind_group_cache.slots.front();
            BICORE_CHECK(unsplit.bindings.size() == 5 && unsplit.bindings.front().size == plan->total());
            BICORE_CHECK((unsplit.pipeline.Get()->name.find("_independent_sg32") != std::string::npos) == independent);
            if (shape.type == GGML_TYPE_Q4_K || shape.type == GGML_TYPE_Q6_K) {
                BICORE_CHECK((unsplit.pipeline.Get()->name.ends_with("_r8_packed")) == packed_down);
                if (packed_down) {
                    const auto packed_pipeline = commands.dispatches.front().pipeline;
                    auto * const input_start = static_cast<uint8_t *>(input->data);
                    const auto rows_stride = input->nb[1];
                    const auto token_stride = input->nb[2];
                    const auto sequence_stride = input->nb[3];
                    for (const bool pad_rows : {false, true}) {
                        const size_t prefix = pad_rows ? 0 : sizeof(float);
                        input->data = input_start + prefix;
                        input->nb[1] = rows_stride + (pad_rows ? sizeof(float) : 0);
                        input->nb[2] = input->nb[1] * input->ne[1];
                        input->nb[3] = input->nb[2];
                        BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, output));
                        commands = {};
                        BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
                        ggml_backend_synchronize(&gpu.backend);
                        BICORE_CHECK(commands.dispatches.size() == 1);
                        const auto & scalar = commands.dispatches.front();
                        const auto & scalar_slot = gpu.context->bind_group_cache.slots.front();
                        BICORE_CHECK(scalar.x == CEIL_DIV(shape.m, 16) * shape.selected &&
                                     scalar.pipeline != packed_pipeline);
                        BICORE_CHECK(scalar_slot.pipeline.Get()->name.ends_with("_independent_sg32_wg128") &&
                                     scalar_slot.bindings[1].offset == alignment &&
                                     scalar_slot.bindings[1].size == ggml_nbytes(input) + prefix);
                    }
                    input->data = input_start;
                    input->nb[1] = rows_stride;
                    input->nb[2] = token_stride;
                    input->nb[3] = sequence_stride;

                    caps.supports_dot_product = false;
                    commands = {};
                    BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
                    ggml_backend_synchronize(&gpu.backend);
                    BICORE_CHECK(commands.dispatches.size() == 1);
                    const auto & limited = commands.dispatches.front();
                    const auto limited_rows = q6_down_r8 ? 32 : 16;
                    BICORE_CHECK(limited.x == CEIL_DIV(shape.m, limited_rows) * shape.selected);
                    BICORE_CHECK((limited.pipeline == packed_pipeline) == q6_down_r8);
                }
            }
        }
    } else if (shape.type == GGML_TYPE_Q4_0 && shape.k == 2816 && tokens == 128) {
        BICORE_CHECK(shader.name.find("_tk64_tm8") != std::string::npos);
        BICORE_CHECK(main_dispatch.x == 3432);
    } else if (shape.type == GGML_TYPE_Q4_K && tokens == 128) {
        const bool transposed = workgroup_storage >= 12560 && shape.accumulator == GGML_PREC_UNDEFINED;
        BICORE_CHECK(
            shader.name.ends_with(transposed ? "_tk64_m64_transposed_split_weights" : "_tk64_paired_split_weights"));
        const uint32_t tiles = ggml_webgpu_mul_mat_id_max_tiles(output);
        BICORE_CHECK(main_dispatch.x == tiles * shape.m / (transposed ? 64 : 32));
    } else if (shape.type == GGML_TYPE_Q5_K || shape.type == GGML_TYPE_Q6_K) {
        const bool transposed =
            shape.k == 512 && tokens == 128 && workgroup_storage >= 12560 && shape.accumulator == GGML_PREC_UNDEFINED;
        BICORE_CHECK((shader.name.find("_m64_transposed") != std::string::npos) == transposed);
        const uint32_t tiles = ggml_webgpu_mul_mat_id_max_tiles(output);
        const uint32_t groups = tiles * shape.m / (transposed ? 64 : 32);
        BICORE_CHECK(main_dispatch.x == groups && main_dispatch.y == 1 && main_dispatch.z == 1);
        if (shape.k == 512) {
            const auto split_pipeline = main_dispatch.pipeline;
            limits.maxStorageBufferBindingSize = plan->total();
            BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, output));
            commands = {};
            BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(&gpu.backend);
            BICORE_CHECK(commands.dispatches.size() == 2);
            const auto & unsplit_dispatch = commands.dispatches.back();
            BICORE_CHECK(unsplit_dispatch.pipeline != split_pipeline && !unsplit_dispatch.arguments);
            BICORE_CHECK(unsplit_dispatch.x == groups && unsplit_dispatch.y == 1 && unsplit_dispatch.z == 1);
            const auto & unsplit = gpu.context->bind_group_cache.slots[1];
            BICORE_CHECK(unsplit.bindings.size() == 6 && unsplit.bindings.front().offset == alignment &&
                         unsplit.bindings.front().size == plan->total());
            const auto & name = unsplit.pipeline.Get()->name;
            BICORE_CHECK(name.find("_split_weights") == std::string::npos);
            BICORE_CHECK((name.find("_m64_transposed") != std::string::npos) == transposed);
            if (transposed) {
                // The rounded M64 grid for 8,960 workgroups would address tile 280.
                const auto previous_limit = limits.maxComputeWorkgroupsPerDimension;
                limits.maxComputeWorkgroupsPerDimension = 191;
                commands = {};
                BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(&gpu.backend);
                BICORE_CHECK(commands.dispatches.size() == 2);
                const auto & narrow = commands.dispatches.back();
                BICORE_CHECK(narrow.y > 1 && narrow.x * narrow.y >= tiles * shape.m / 32);
                BICORE_CHECK(gpu.context->bind_group_cache.slots[1].pipeline.Get()->name.find("_m64_transposed") ==
                             std::string::npos);
                limits.maxComputeWorkgroupsPerDimension = previous_limit;
                BICORE_CHECK(ggml_prec_set_acc(output, GGML_PREC_F32));
                limits.maxStorageBufferBindingSize = binding_cap;
                BICORE_CHECK(!ggml_backend_dev_supports_op(&gpu.device, output));
                limits.maxStorageBufferBindingSize = plan->total();
                BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, output));
                commands = {};
                BICORE_CHECK(ggml_backend_graph_compute_async(&gpu.backend, graph) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(&gpu.backend);
                BICORE_CHECK(commands.dispatches.size() == 2 && commands.dispatches.back().x == tiles * shape.m / 32);
                BICORE_CHECK(gpu.context->bind_group_cache.slots[1].pipeline.Get()->name.find("_m64_transposed") ==
                             std::string::npos);
            }
        }
    } else if (shape.type == GGML_TYPE_IQ4_NL || shape.type == GGML_TYPE_NVFP4 || shape.type == GGML_TYPE_IQ1_M) {
        BICORE_CHECK(shader.name.find(workgroup_storage == 16384 ? "_tm10" : "_tm16") != std::string::npos);
        if (shape.type == GGML_TYPE_NVFP4) {
            BICORE_CHECK(shader.name.find("_acc_f32") != std::string::npos);
        }
    }
}

static void all() {
    for (const auto & shape : {q4_gate, q4_down, mxfp4, iq4_gate, iq4_down, nvfp4_gate, nvfp4_down}) {
        check_encoded(shape, 1);
        check_encoded(shape, 128);
    }
    for (const auto & shape : {iq4_xs_gate, q4_k_gate, q5_k_gate, q4_k_down, q5_k_down, q6_k_down}) {
        check_encoded(shape, 1);
        check_encoded(shape, 1, true, false, 32768, storage_cap, 32);
        check_encoded(shape, 1, true, false, 32768, storage_cap, 16);
        check_encoded(shape, 1, false);
        check_encoded(shape, 128);
    }
    for (const auto & shape : {q5_k_down, q6_k_down}) {
        check_encoded(shape, 127);
        check_encoded(shape, 128, true, false, 12559, storage_cap, 32);
        check_encoded(shape, 128, true, false, 12560, storage_cap, 32);
    }
    check_encoded(q4_gate, 1, false);
    check_encoded(mxfp4, 1, false);
    check_encoded(iq4_down, 1, false);
    check_encoded(nvfp4_down, 1, false);
    check_encoded(iq4_gate, 19, true, true);
    check_encoded(nvfp4_gate, 19, true, true);
    check_encoded(nvfp4_gate, 128, true, true);
    check_encoded(iq4_gate, 19, true, true, 16384);
    check_encoded(nvfp4_gate, 128, true, true, 16384);
    for (const auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S}) {
        const Shape two_windows{type, 2304, 2304, 128, 8, 1, 64, 1};
        check_encoded(two_windows, 1);
        check_encoded(two_windows, 14);
        check_encoded(two_windows, 128);
        const Shape three_windows{type, 2304, 2304, 128, 8, 1, 43, 2};
        check_encoded(three_windows, 1, true, false, 32768, 80 * 1024 * 1024);
        check_encoded(three_windows, 14, true, true, 32768, 80 * 1024 * 1024);
        check_encoded(three_windows, 128, true, true, 32768, 80 * 1024 * 1024);
    }
    constexpr Shape iq3_xxs_two{GGML_TYPE_IQ3_XXS, 2304, 2304, 128, 8, 1, 64, 1};
    constexpr Shape iq3_xxs_three{GGML_TYPE_IQ3_XXS, 2304, 2304, 128, 8, 1, 43, 2};
    constexpr Shape iq3_s_three{GGML_TYPE_IQ3_S, 2304, 2304, 128, 8, 1, 43, 2};
    check_encoded(iq3_xxs_two, 1);
    check_encoded(iq3_xxs_two, 14, true, true);
    check_encoded(iq3_xxs_two, 14, true, true, 10496);
    check_encoded(iq3_xxs_three, 1, true, false, 32768, 96 * 1024 * 1024);
    check_encoded(iq3_xxs_three, 128, true, true, 32768, 96 * 1024 * 1024);
    check_encoded(iq3_s_three, 1);
    check_encoded(iq3_s_three, 1, false);
    check_encoded(iq3_s_three, 14);
    check_encoded(iq3_s_three, 14, true, true, 10496);
    check_encoded(iq3_s_three, 128, true, true);

    constexpr Shape iq1_m_two{GGML_TYPE_IQ1_M, 2304, 2304, 128, 8, 1, 64, 1};
    constexpr Shape iq1_m_three{GGML_TYPE_IQ1_M, 2304, 2304, 128, 8, 1, 43, 2};
    for (const auto & [shape, cap] :
         {std::pair{iq1_m_two, storage_cap}, std::pair{iq1_m_three, uint64_t{48} * 1024 * 1024}}) {
        check_encoded(shape, 1, true, false, 32768, cap, 16);
        check_encoded(shape, 1, true, false, 32768, cap, 32);
        check_encoded(shape, 1, true, false, 32768,
                      cap); // A device advertising 8–32 falls back to cooperative reduction.
        check_encoded(shape, 14, true, true, 32768, cap);
        check_encoded(shape, 128, true, true, 32768, cap);
    }
    check_encoded(iq1_m_two, 1, false);
}

} // namespace indexed_weight_window_cases
