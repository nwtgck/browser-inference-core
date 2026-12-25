#pragma once

namespace matrix_cases {
struct Case {
    ggml_type left;
    ggml_type right = GGML_TYPE_F32, output = GGML_TYPE_F32;
    int64_t k = 256, m = 64, n = 32, batch2 = 1, batch3 = 1;
    bool overlap = false, subgroup = false;
    std::optional<unsigned> expected_mode = std::nullopt;
    uint32_t expected_grid_x = 0;
    std::optional<unsigned> expected_small_m = std::nullopt;
    uint32_t shared_bytes = 0;
    bool packed_half = false;
    bool packed_guarded_edges = false;
    uint32_t packed_short_columns_per_lane = 0;
    uint32_t source_byte_offset = 0;
    uint32_t max_wg_size = 256;
    bool explicit_acc = false;
    bool packed_direct = false;
    bool q4_shared_k4 = false;
    bool packed_wide_columns = false;
    uint32_t max_workgroup_x = 256;
};
static unsigned mode(const Case & c) {
    if (c.expected_mode)
        return *c.expected_mode;
    if (c.right != GGML_TYPE_F32 || c.output != GGML_TYPE_F32 || c.k <= 0 || c.n < 5 || c.overlap || c.subgroup)
        return 0;
    const bool q4 = (c.left == GGML_TYPE_Q4_0 && c.k % 32 == 0) || (c.left == GGML_TYPE_Q4_K && c.k % 256 == 0);
    if (c.left == GGML_TYPE_Q6_K && c.k % 256 == 0 && c.m >= 64 && c.m % 64 == 0 && c.n >= 32 && c.batch2 > 0 &&
        c.batch3 > 0) {
        // Independent division-based parallelism oracle: avoid reproducing
        // the production saturated-product implementation for large extents.
        uint64_t remaining = 8;
        for (const int64_t factor : {c.m / 64, c.n / 32 + (c.n % 32 != 0), c.batch2, c.batch3})
            remaining = remaining / uint64_t(factor) + (remaining % uint64_t(factor) != 0);
        return remaining == 1 ? 2 : 0;
    }
    return !q4 ? 0 : c.m >= 64 && c.m % 64 == 0 && c.n >= 32 ? 2 : 1;
}

static void exercise(const std::vector<Case> & inputs, const std::filesystem::path & output) {
    auto ctx = recording_context();
    std::map<std::tuple<ggml_type, ggml_type, bool, bool, bool, bool, unsigned, uint32_t, uint32_t, uint32_t, uint32_t,
                        bool, bool, bool, bool>,
             unsigned>
        cache;
    for (const auto & input : inputs) {
        ggml_tensor a{}, b{}, dst{};
        a.type = input.left;
        b.type = input.right;
        dst.type = input.output;
        a.ne[0] = b.ne[0] = input.k;
        a.ne[1] = dst.ne[0] = input.m;
        b.ne[1] = dst.ne[1] = input.n;
        a.ne[2] = a.ne[3] = 1;
        b.ne[2] = dst.ne[2] = input.batch2;
        b.ne[3] = dst.ne[3] = input.batch3;
        if (input.explicit_acc) {
            dst.op = GGML_OP_MUL_MAT;
            BICORE_CHECK(ggml_prec_set_acc(&dst, GGML_PREC_F32));
        }
        ggml_webgpu_shader_lib_context c{};
        c.src0 = &a;
        c.src1 = &b;
        c.dst = &dst;
        c.max_wg_size = input.max_wg_size;
        c.mat_max_workgroup_x = input.max_workgroup_x;
        c.wg_mem_limit_bytes = input.shared_bytes;
        c.supports_subgroup_matrix = input.subgroup;
        c.min_subgroup_size = c.max_subgroup_size = 16;
        c.sg_mat_m = c.sg_mat_n = c.sg_mat_k = 8;
        const bool aligned = input.source_byte_offset == 0;
        const auto pipeline = ctx->shader_lib->get_mul_mat_fast_pipeline(c, input.overlap, aligned);
        BICORE_CHECK(ctx->shader_lib->get_mul_mat_fast_pipeline(c, input.overlap, aligned).pipeline.Get() ==
                     pipeline.pipeline.Get());
        const auto & d = *static_cast<const ggml_webgpu_mul_mat_shader_decisions *>(pipeline.context.get());
        const auto selected = mode(input);
        BICORE_CHECK((pipeline.name.find("_half_pairs") != std::string::npos) == (selected != 0));
        BICORE_CHECK((pipeline.name.find("_half_pairs_m8") != std::string::npos) == (selected >= 2));
        const bool partial_columns = selected && !input.q4_shared_k4 && input.n % 32 != 0;
        BICORE_CHECK(pipeline.name.ends_with("_partial_n") == partial_columns);
        // Check the single-tile F32 variant's dispatch and cache identity.
        // The recording device does not execute shader arithmetic.
        const bool shmem_f32 = input.left == GGML_TYPE_F32 && input.right == GGML_TYPE_F32 && input.k <= 8;
        const bool subgroup = input.subgroup && !shmem_f32;
        BICORE_CHECK(d.use_subgroup_matrix == subgroup);
        BICORE_CHECK((pipeline.name.find("_shmem_f32") != std::string::npos) == shmem_f32);
        if (shmem_f32) {
            BICORE_CHECK(d.tile_k == 8 && d.tile_m == 4 && d.tile_n == 4);
            BICORE_CHECK(d.wg_size_m == 8 && d.wg_size_n == 8 && d.wg_size == 64);
        }
        BICORE_CHECK(pipeline.name.ends_with("_packed_k64") ==
                     (input.packed_half && !input.packed_direct && !input.packed_wide_columns));
        BICORE_CHECK((pipeline.name.find("_guarded_edges_") != std::string::npos) == input.packed_guarded_edges);
        BICORE_CHECK((pipeline.name.find("_guarded_rows_") != std::string::npos) ==
                     (input.packed_wide_columns && !input.packed_guarded_edges));
        BICORE_CHECK(pipeline.name.ends_with("_packed_direct") == input.packed_direct);
        BICORE_CHECK(pipeline.name.ends_with("_n8_packed_k64") == (input.packed_short_columns_per_lane == 1));
        BICORE_CHECK(pipeline.name.ends_with("_n16_packed_k64") == (input.packed_short_columns_per_lane == 2));
        BICORE_CHECK(pipeline.name.ends_with("_half_pairs_m8_k4") == input.q4_shared_k4);
        if (input.packed_half) {
            const bool one_column = input.expected_small_m == 4;
            const uint32_t regular_columns =
                input.packed_short_columns_per_lane ? input.packed_short_columns_per_lane : 4u;
            const uint32_t columns = one_column ? 1u : regular_columns;
            const uint32_t wg_size = input.packed_wide_columns ? 128u : one_column ? 32u : 64u;
            BICORE_CHECK(pipeline.name.ends_with("_packed_n64_k128") == input.packed_wide_columns);
            BICORE_CHECK(d.tile_m == 4 && d.tile_n == columns && d.tile_k == (input.packed_wide_columns ? 128u : 64u) &&
                         d.wg_size == wg_size);
            if (input.packed_wide_columns || input.packed_guarded_edges) {
                const auto & wgsl = pipeline.pipeline.Get()->code;
                const auto row_guard = wgsl.find("if (global_m >= params.m)");
                const auto weight_load = wgsl.find("let packed = src0[");
                BICORE_CHECK(weight_load != std::string::npos && row_guard < weight_load);
                BICORE_CHECK((wgsl.find("if (global_n >= params.n)") != std::string::npos) ==
                             input.packed_guarded_edges);
                BICORE_CHECK(wgsl.find("if (output_row_base < params.m)") != std::string::npos);
            }
            if (input.packed_short_columns_per_lane) {
                const bool has_second_column =
                    pipeline.pipeline.Get()->code.find("var acc1: vec4<f32>") != std::string::npos;
                BICORE_CHECK(has_second_column == (input.packed_short_columns_per_lane == 2));
                BICORE_CHECK(pipeline.pipeline.Get()->code.find("var acc2: vec4<f32>") == std::string::npos);
            }
        }
        if (selected) {
            BICORE_CHECK(d.tile_m == (selected >= 2 ? 8u : 4u) && d.tile_n == 4 && d.tile_k == 32 && d.wg_size == 64);
            if (input.q4_shared_k4) {
                BICORE_CHECK(pipeline.pipeline.Get()->code.find(
                                 "array<vec4<f16>, (TILE_SRC0_SHMEM + TILE_SRC1_SHMEM) / 4u>") != std::string::npos);
                if (input.left == GGML_TYPE_Q4_0) {
                    BICORE_CHECK(pipeline.pipeline.Get()->code.find("shmem[dst_idx / 4u] = lo;") != std::string::npos);
                    BICORE_CHECK(pipeline.pipeline.Get()->code.find("shmem[(dst_idx + 16u) / 4u] = hi;") !=
                                 std::string::npos);
                }
            }
            if (!input.q4_shared_k4) {
                BICORE_CHECK(pipeline.pipeline.Get()->code.find(
                                 "array<vec2<f16>, (TILE_SRC0_SHMEM + TILE_SRC1_SHMEM) / 2u>") != std::string::npos);
            }
        }
        if (input.expected_small_m) {
            const auto expected = *input.expected_small_m;
            BICORE_CHECK((pipeline.name.find("_small_m") != std::string::npos) == (expected != 0));
            if (expected) {
                const char * suffix = input.packed_direct ? "_packed_direct" : input.packed_half ? "_packed_k64" : "";
                BICORE_CHECK(pipeline.name.ends_with("_small_m" + std::to_string(expected) + suffix));
                BICORE_CHECK(d.tile_m == expected && d.tile_n == 1 && d.tile_k == (input.packed_half ? 64u : 8u));
                BICORE_CHECK(d.wg_size_m == 1 && d.wg_size_n == 32 && d.wg_size == 32);
            } else if (input.n == 4) {
                BICORE_CHECK((production_dispatch(c, 65535, input.overlap, true) == std::array<uint32_t, 2>{1, 1}));
            }
        }
        const bool vectorized = input.packed_half || (aligned && input.k % 4 == 0 && input.m % 4 == 0 &&
                                                      (input.left == GGML_TYPE_F32 || input.left == GGML_TYPE_F16));
        const auto key = std::tuple{input.left,         input.right,     vectorized,
                                    subgroup,           shmem_f32,       input.overlap,
                                    selected,           d.tile_m,        d.tile_n,
                                    d.tile_k,           d.wg_size,       input.packed_direct,
                                    input.q4_shared_k4, partial_columns, input.packed_guarded_edges};
        const auto [position, inserted] = cache.emplace(key, pipeline.pipeline.Get()->id);
        BICORE_CHECK(inserted || position->second == pipeline.pipeline.Get()->id);
        for (const auto & item : cache)
            BICORE_CHECK(item.first == key || item.second != pipeline.pipeline.Get()->id);
        const bool valid_layout = input.k > 0 && input.k % ggml_blck_size(input.left) == 0 && input.m > 0 &&
                                  input.n > 0 && input.batch2 > 0 && input.batch3 > 0;
        if (input.expected_grid_x) {
            BICORE_CHECK(valid_layout && !input.subgroup);
            const bool verify_pipeline =
                input.expected_small_m.has_value() || input.expected_mode.has_value() || input.shared_bytes != 0;
            const auto expected_matvec = verify_pipeline ? std::optional{input.n < 5} : std::nullopt;
            BICORE_CHECK(
                (production_dispatch(c, 65535, input.overlap, expected_matvec, input.source_byte_offset, 0,
                                     input.max_workgroup_x) == std::array<uint32_t, 2>{input.expected_grid_x, 1}));
            if (input.packed_direct) {
                BICORE_CHECK((production_dispatch(c, 2, input.overlap, expected_matvec, input.source_byte_offset) ==
                              std::array<uint32_t, 2>{2, 2}));
            }
        } else if (valid_layout && input.n >= 5 && !input.subgroup && input.m < 1000 && input.n < 1000 &&
                   input.batch2 < 100 && input.batch3 < 100) {
            const uint64_t groups = ((input.m + d.tile_m * d.wg_size_m - 1) / (d.tile_m * d.wg_size_m)) *
                                    ((input.n + d.tile_n * d.wg_size_n - 1) / (d.tile_n * d.wg_size_n)) * input.batch2 *
                                    input.batch3;
            BICORE_CHECK(groups <= 65535);
            BICORE_CHECK(
                (production_dispatch(c, 65535, input.overlap) == std::array<uint32_t, 2>{uint32_t(groups), 1}));
        }
        if (!output.empty() && inserted) {
            std::ofstream shader(output / (pipeline.name + ".wgsl"));
            shader << pipeline.pipeline.Get()->code;
            BICORE_CHECK(bool(shader));
        }
    }
}

static void supported_type_controls(std::vector<Case> & cases) {
    auto ctx = recording_context();
    ctx->global_ctx->capabilities.limits.maxStorageBufferBindingSize = UINT64_MAX;
    ggml_backend_webgpu_device_context bridge;
    bridge.webgpu_global_ctx = ctx->global_ctx;
    ggml_backend_device device{};
    device.context = &bridge;
    // Query the real provider instead of parsing its source's switch labels.
    for (int index = 0; index < GGML_TYPE_COUNT; ++index) {
        const auto type = static_cast<ggml_type>(index);
        const auto * traits = ggml_get_type_traits(type);
        if (!traits->type_size || !traits->blck_size)
            continue;
        q4_current::Fixture f(type, traits->blck_size * 8, 64);
        f.x.ne[1] = f.dst.ne[1] = 32;
        f.dst.op = GGML_OP_MUL_MAT;
        f.dst.src[0] = &f.a;
        f.dst.src[1] = &f.x;
        for (auto * tensor : {&f.a, &f.x, &f.dst}) {
            tensor->nb[0] = ggml_type_size(tensor->type);
            tensor->nb[1] = ggml_row_size(tensor->type, tensor->ne[0]);
            tensor->nb[2] = tensor->nb[1] * tensor->ne[1];
            tensor->nb[3] = tensor->nb[2];
        }
        if (ggml_backend_webgpu_device_supports_op(&device, &f.dst))
            cases.push_back({type, GGML_TYPE_F32, GGML_TYPE_F32, f.a.ne[0]});
    }
}

static void quant_paired_prefill(const std::filesystem::path & output) {
    auto ctx = recording_context();
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxBufferSize = limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 64;
    limits.maxComputeWorkgroupStorageSize = 6144;
    limits.maxComputeWorkgroupsPerDimension = 65535;
    ctx->batch_compute_passes = false;

    struct Shape {
        int64_t k, m;
        ggml_type type = GGML_TYPE_Q2_0;
        uint32_t paired_rows = 64;
    };
    constexpr Shape gate{5120, 17408};
    constexpr Shape down{17408, 5120};
    enum class Precision { automatic, accumulator, input };
    const auto run = [&](const Shape & shape, int64_t n, size_t prefix, bool overlap, bool paired, const char * capture,
                         Precision precision = Precision::automatic, uint32_t columns_per_group = 32,
                         bool shared_k4 = false, size_t activation_prefix = 0, size_t output_prefix = 0,
                         bool overlap_output = false, size_t activation_row_padding = 0,
                         const char * k4_suffix = "_k4") {
        std::array<ggml_tensor, 3> tensors{};
        const std::array columns{shape.k, shape.k, shape.m};
        const std::array rows{shape.m, n, n};
        std::array<ggml_backend_buffer, 3> allocations{};
        std::vector<ggml_backend_webgpu_buffer_context> backing;
        backing.reserve(tensors.size());
        for (size_t i = 0; i < tensors.size(); ++i) {
            auto & tensor = tensors[i];
            tensor.type = i == 0 ? shape.type : GGML_TYPE_F32;
            tensor.ne[0] = columns[i];
            tensor.ne[1] = rows[i];
            tensor.ne[2] = tensor.ne[3] = 1;
            tensor.nb[0] = ggml_type_size(tensor.type);
            tensor.nb[1] = ggml_row_size(tensor.type, tensor.ne[0]) + (i == 1 ? activation_row_padding : 0);
            tensor.nb[2] = tensor.nb[3] = tensor.nb[1] * tensor.ne[1];
            const size_t offset = std::array{prefix, activation_prefix, output_prefix}[i];
            auto * buffer = new WGPUBufferImpl;
            buffer->logical_size = ROUNDUP_POW2(offset + ggml_nbytes(&tensor), 4);
            buffer->usage = WGPUBufferUsage_Storage;
            backing.emplace_back(wgpu::Buffer::Acquire(buffer), "Q2 prefill operand", ctx->global_ctx);
            allocations[i].context = &backing.back();
            allocations[i].size = buffer->logical_size;
            tensor.data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offset);
            tensor.buffer = &allocations[i];
        }
        if (overlap) {
            tensors[1].buffer = tensors[0].buffer;
        }
        if (overlap_output) {
            tensors[2].buffer = tensors[0].buffer;
        }
        tensors[2].op = GGML_OP_MUL_MAT;
        if (precision == Precision::accumulator) {
            BICORE_CHECK(ggml_prec_set_acc(&tensors[2], GGML_PREC_F32));
        } else if (precision == Precision::input) {
            BICORE_CHECK(ggml_prec_set_src(&tensors[2], GGML_PREC_F32, 1));
        }
        ctx->param_arena.reset();
        ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
        ctx->bind_group_cache.begin_graph(0);
        commands = {};
        BICORE_CHECK(ggml_webgpu_mul_mat(ctx, &tensors[0], &tensors[1], &tensors[2]).num_kernels == 1);
        ctx->bind_group_cache.end_graph();
        BICORE_CHECK(commands.dispatches.size() == 1 && ctx->bind_group_cache.slots.size() == 1);
        const auto & dispatch = commands.dispatches.front();
        const auto & slot = ctx->bind_group_cache.slots.front();
        const auto & pipeline = *slot.pipeline.Get();
        const char * suffix = overlap ? "_src_overlap" : "";
        if (paired) {
            switch (columns_per_group) {
            case 8:
                suffix = shape.paired_rows == 64 ? "_half_pairs_m8_n8" : "_half_pairs_n8";
                break;
            case 16:
                suffix = "_half_pairs_m8_n16";
                break;
            case 24:
                suffix = "_half_pairs_n24";
                break;
            case 64:
                suffix = "_half_pairs_m8_n64";
                break;
            case 128:
                suffix = "_half_pairs_m8_n128";
                break;
            case 32:
                if (shape.paired_rows == 128) {
                    suffix = shape.type == GGML_TYPE_Q2_0 ? "_half_pairs_m8_wg128" : "_half_pairs_m16";
                } else if (shape.paired_rows == 32) {
                    suffix = n % 32 ? "_half_pairs_partial_n" : "_half_pairs";
                } else {
                    const bool partial_n = n % 32 && (!shared_k4 || shape.type == GGML_TYPE_Q2_0);
                    suffix = partial_n ? "_half_pairs_m8_partial_n" : "_half_pairs_m8";
                }
                break;
            default:
                BICORE_CHECK(false);
            }
        }
        BICORE_CHECK(pipeline.id == dispatch.pipeline && pipeline.name == std::string("mul_mat_reg_tile_") +
                                                                              ggml_type_name(shape.type) + "_f32" +
                                                                              suffix + (shared_k4 ? k4_suffix : ""));
        const bool four_shared = pipeline.code.find("var<workgroup> shmem: array<vec4<f16>,") != std::string::npos;
        BICORE_CHECK(four_shared == shared_k4);
        if (paired && n % columns_per_group) {
            // The recorder binds only the logical columns. A mask applied
            // after evaluating a load cannot protect the last workgroup.
            const auto guard = pipeline.code.find("if (global_n < params.n)");
            const auto read = pipeline.code.find("src1[src1_idx]");
            BICORE_CHECK(read != std::string::npos && guard < read);
            BICORE_CHECK(pipeline.code.find("select(f32(0.0), src1[") == std::string::npos);
            BICORE_CHECK(pipeline.code.find("if (global_col < params.n)") != std::string::npos);
        }
        const uint32_t groups = CEIL_DIV(shape.m, paired ? shape.paired_rows : 32) * CEIL_DIV(n, columns_per_group);
        BICORE_CHECK(dispatch.x <= limits.maxComputeWorkgroupsPerDimension && dispatch.z == 1);
        BICORE_CHECK(limits.maxComputeWorkgroupsPerDimension < groups ? dispatch.y > 1
                                                                      : dispatch.x == groups && dispatch.y == 1);
        ctx->param_arena.flush(ctx->global_ctx->queue);
        BICORE_CHECK(commands.writes.size() == 1 && commands.writes.front().bytes.size() >= 64);
        std::array<uint32_t, 16> params{};
        std::memcpy(params.data(), commands.writes.front().bytes.data(), sizeof(params));
        if (!overlap) {
            const size_t blocks_per_row = shape.k / ggml_blck_size(shape.type);
            const size_t block_bytes = ggml_type_size(shape.type);
            const size_t weight_bytes = prefix + shape.m * blocks_per_row * block_bytes;
            BICORE_CHECK(slot.bindings.size() == 4 && slot.bindings[0].offset == 0 &&
                         slot.bindings[0].size == ROUNDUP_POW2(weight_bytes, 4));
            const size_t activation_bytes = sizeof(float) * shape.k * n + activation_row_padding * (n - 1);
            BICORE_CHECK(slot.bindings[1].offset == 0 && slot.bindings[1].size == activation_prefix + activation_bytes);
            BICORE_CHECK(slot.bindings[2].offset == 0 &&
                         slot.bindings[2].size == output_prefix + sizeof(float) * shape.m * n);
            const uint32_t k = static_cast<uint32_t>(shape.k);
            const uint32_t m = static_cast<uint32_t>(shape.m);
            const uint32_t cols = static_cast<uint32_t>(n);
            const uint32_t stride = static_cast<uint32_t>(blocks_per_row);
            const uint32_t activation_stride = k + static_cast<uint32_t>(activation_row_padding / sizeof(float));
            const std::array<uint32_t, 16> expected{
                static_cast<uint32_t>(prefix / block_bytes),
                static_cast<uint32_t>(activation_prefix / sizeof(float)),
                static_cast<uint32_t>(output_prefix / sizeof(float)),
                m,
                cols,
                k,
                stride,
                activation_stride,
                stride * m,
                activation_stride * cols,
                stride * m,
                activation_stride * cols,
                1,
                1,
                1,
                1,
            };
            BICORE_CHECK(params == expected);
        }
        const auto command = ctx->active_command_encoder.Finish();
        ctx->global_ctx->queue.Submit(1, &command);
        drain_queue(ctx->global_ctx->queue.Get());
        if (capture && !output.empty()) {
            std::ofstream(output / (std::string(capture) + ".wgsl")) << pipeline.code;
            std::ofstream bytecode(output / (std::string(capture) + ".params"), std::ios::binary);
            bytecode.write(reinterpret_cast<const char *>(params.data()), sizeof(params));
            BICORE_CHECK(bool(bytecode));
        }
        return pipeline.id;
    };

    // Exercise the encoded bindings and uniform with binding-relative offsets.
    constexpr Shape e2b_down{6144, 1536, GGML_TYPE_Q4_0};
    const auto e2b_k4 =
        run(e2b_down, 128, 36, false, true, "q4-zero-e2b-down-k4", Precision::automatic, 32, true, 12, 32);
    BICORE_CHECK(run(e2b_down, 128, 0, false, true, nullptr, Precision::automatic, 32, true) == e2b_k4);
    BICORE_CHECK(run({2560, 10240, GGML_TYPE_Q4_0}, 128, 0, false, true, nullptr, Precision::automatic, 32, true) ==
                 e2b_k4);
    BICORE_CHECK(run({10240, 2560, GGML_TYPE_Q4_0}, 128, 0, false, true, nullptr, Precision::automatic, 32, true) ==
                 e2b_k4);

    // The two 1536-wide projections reuse the four-value down projection
    // shader. Keep ordinary pairs in the same cache for every other shape.
    {
        auto & global = *ctx->global_ctx;
        auto & caps = global.capabilities;
        const auto saved = caps;
        const auto vendor = global.vendor;
        constexpr Shape front{1536, 6144, GGML_TYPE_Q4_0};
        const auto pairs = run(front, 128, 0, false, true, nullptr);
        BICORE_CHECK(pairs != e2b_k4);
        global.vendor = "apple";
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.max_subgroup_size = 32;
        limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 1024;
        for (const Shape shape : {front, Shape{1536, 12288, GGML_TYPE_Q4_0}}) {
            BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::automatic, 32, true) == e2b_k4);
            const auto partial = run(shape, 127, 0, false, true, nullptr);
            BICORE_CHECK(partial != pairs && partial != e2b_k4);
            BICORE_CHECK(run(shape, 129, 0, false, true, nullptr) == partial);
            BICORE_CHECK(run(shape, 96, 0, false, true, nullptr) == pairs);
        }
        BICORE_CHECK(run({1536, 6208, GGML_TYPE_Q4_0}, 128, 0, false, true, nullptr) == pairs);
        BICORE_CHECK(run({1568, 6144, GGML_TYPE_Q4_0}, 128, 0, false, true, nullptr) == pairs);
        BICORE_CHECK(run(front, 128, 0, false, true, nullptr, Precision::accumulator) == pairs);
        BICORE_CHECK(run(front, 128, 0, false, true, nullptr, Precision::input) == pairs);
        BICORE_CHECK(run(front, 128, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, false, 16) ==
                     pairs);
        limits.maxComputeWorkgroupSizeX = 256;
        BICORE_CHECK(run(front, 128, 0, false, true, nullptr) == pairs);
        limits.maxComputeWorkgroupSizeX = 1024;
        caps.min_subgroup_size = 16;
        BICORE_CHECK(run(front, 128, 0, false, true, nullptr) == pairs);
        caps.min_subgroup_size = 32;
        global.vendor = "other";
        BICORE_CHECK(run(front, 128, 0, false, true, nullptr) == pairs);
        caps = saved;
        global.vendor = vendor;
    }

    constexpr Shape lfm3_down{7680, 2048, GGML_TYPE_Q4_0};
    BICORE_CHECK(run(lfm3_down, 128, 36, false, true, "q4-zero-lfm3-down-n128-k4", Precision::automatic, 32, true, 12,
                     32) == e2b_k4);
    const auto lfm3_pairs = run(lfm3_down, 127, 36, false, true, nullptr, Precision::automatic, 32, false, 12, 32);
    BICORE_CHECK(lfm3_pairs != e2b_k4);
    BICORE_CHECK(run(lfm3_down, 129, 36, false, true, nullptr, Precision::automatic, 32, false, 12, 32) == lfm3_pairs);

    constexpr Shape qwen27_projection{5120, 17408, GGML_TYPE_Q4_K};
    const auto qwen27_k4 =
        run(qwen27_projection, 128, 288, false, true, "qwen27-q4-k4-n128", Precision::automatic, 32, true, 12, 32);
    const auto qwen27_pairs =
        run(qwen27_projection, 127, 288, false, true, nullptr, Precision::automatic, 32, false, 12, 32);
    BICORE_CHECK(qwen27_k4 != qwen27_pairs);
    BICORE_CHECK(run(qwen27_projection, 129, 288, false, true, nullptr, Precision::automatic, 32, false, 12, 32) ==
                 qwen27_pairs);

    // Alternate exact and partial grids in the same cache. No final
    // activation or output guard is present, even for a single valid column.
    constexpr Shape q4_down{19968, 6656, GGML_TYPE_Q4_K};
    constexpr Shape q4_short{19968, 6656, GGML_TYPE_Q4_K, 32};
    const auto q4_full = run(q4_down, 96, 144, false, true, "q4-down-n96");
    const auto q4_tail = run(q4_down, 98, 144, false, true, "q4-down-n98");
    BICORE_CHECK(q4_tail != q4_full && q4_tail == qwen27_pairs);
    for (int64_t n : {32, 33, 37, 64, 95, 96, 97, 102, 127, 128, 129}) {
        BICORE_CHECK(run(q4_down, n, 144, false, true, nullptr) == (n % 32 ? q4_tail : q4_full));
    }
    const auto q4_narrow = run(q4_short, 31, 144, false, true, "q4-down-n31");
    BICORE_CHECK(q4_narrow != q4_tail && q4_narrow != q4_full);
    BICORE_CHECK(run(q4_short, 5, 0, false, true, nullptr) == q4_narrow);
    BICORE_CHECK(run(q4_down, 98, 0, false, true, nullptr, Precision::automatic, 32, false, 12, 32, false, 16) ==
                 q4_tail);

    // The wide down projection shares the K4 pipeline with gate and up,
    // including its own guarded load on the two incomplete tiles.
    {
        auto & global = *ctx->global_ctx;
        auto & caps = global.capabilities;
        const auto saved = caps;
        const auto vendor = global.vendor;
        global.vendor = "apple";
        caps.supports_subgroups = true;
        caps.min_subgroup_size = caps.max_subgroup_size = 32;
        limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 1024;
        for (const auto n : {128, 98, 127}) {
            BICORE_CHECK(run(q4_down, n, 0, false, true, nullptr, Precision::automatic, 32, true) == qwen27_k4);
        }
        BICORE_CHECK(run(q4_down, 98, 144, false, true, nullptr, Precision::automatic, 32, true, 12, 32) == qwen27_k4);
        BICORE_CHECK(run(q4_down, 98, 0, false, true, nullptr, Precision::automatic, 32, false, 12, 32, false, 16) ==
                     q4_tail);
        BICORE_CHECK(run(q4_down, 97, 0, false, true, nullptr) == q4_tail);
        BICORE_CHECK(run(q4_down, 129, 0, false, true, nullptr) == q4_tail);
        BICORE_CHECK(run(q4_down, 96, 0, false, true, nullptr) == q4_full);
        BICORE_CHECK(run(q4_down, 128, 0, false, true, nullptr, Precision::accumulator) == q4_full);
        BICORE_CHECK(run(q4_down, 98, 0, false, true, nullptr, Precision::input) == q4_tail);
        limits.maxComputeWorkgroupSizeX = 256;
        BICORE_CHECK(run(q4_down, 128, 0, false, true, nullptr) == q4_full);
        limits.maxComputeWorkgroupSizeX = 1024;
        caps.min_subgroup_size = 16;
        BICORE_CHECK(run(q4_down, 128, 0, false, true, nullptr) == q4_full);
        caps.min_subgroup_size = 32;
        global.vendor = "other";
        BICORE_CHECK(run(q4_down, 98, 0, false, true, nullptr) == q4_tail);
        caps = saved;
        global.vendor = vendor;
    }

    // The K/V projection reuses the K4 cache entry, including its N112 tail.
    constexpr Shape kv{2048, 512, GGML_TYPE_Q4_0};
    BICORE_CHECK(run(kv, 112, 36, false, true, "q4-zero-kv-n112-k4", Precision::automatic, 32, true, 12, 32) == e2b_k4);
    BICORE_CHECK(run(kv, 128, 36, false, true, "q4-zero-kv-n128-k4", Precision::automatic, 32, true, 12, 32) == e2b_k4);

    const auto wide = run(gate, 128, 0, false, true, "q2-dense-wide");
    // The extra block puts the final four packed bytes across the last two
    // aligned words. The binding includes exactly two bytes of terminal pad.
    BICORE_CHECK(run(gate, 128, 18, false, true, nullptr) == wide);
    --limits.maxComputeWorkgroupSizeX;
    const auto scalar = run(gate, 128, 0, false, false, "q2-dense-stock");
    ++limits.maxComputeWorkgroupSizeX;
    --limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(run(gate, 128, 0, false, false, nullptr) == scalar);
    ++limits.maxComputeInvocationsPerWorkgroup;
    --limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run(gate, 128, 0, false, false, nullptr) == scalar);
    ++limits.maxComputeWorkgroupStorageSize;
    limits.maxComputeWorkgroupsPerDimension = 1087;
    BICORE_CHECK(run(gate, 128, 0, false, false, nullptr) == scalar);
    limits.maxComputeWorkgroupsPerDimension = 65535;
    BICORE_CHECK(run(gate, 32, 0, false, false, nullptr) == scalar);
    const auto partial = run(gate, 95, 0, false, true, "q2-dense-gate95");
    BICORE_CHECK(partial != wide && run(gate, 33, 18, false, true, nullptr) == partial);
    BICORE_CHECK(run(gate, 64, 0, false, true, nullptr) == wide);
    BICORE_CHECK(run(gate, 129, 0, false, false, nullptr) == scalar);
    BICORE_CHECK(run(gate, 128, 0, true, false, nullptr) != wide);
    BICORE_CHECK(run(gate, 128, 0, false, false, nullptr, Precision::accumulator) == scalar);
    BICORE_CHECK(run(gate, 128, 0, false, false, nullptr, Precision::input) == scalar);
    BICORE_CHECK(scalar != wide && run(gate, 128, 0, false, true, nullptr) == wide);

    // Keep the N90 partial tile distinct from neighboring K2 and full-column K4 entries.
    const auto partial_k4 =
        run(gate, 90, 18, false, true, "q2-prefill-k4-gate90", Precision::automatic, 32, true, 16, 16);
    BICORE_CHECK(partial_k4 != partial && partial_k4 != wide);
    BICORE_CHECK(run(gate, 90, 0, false, true, nullptr, Precision::automatic, 32, true, 16, 16) == partial_k4);
    BICORE_CHECK(run(gate, 90, 36, false, true, nullptr, Precision::automatic, 32, true, 16, 16) == partial_k4);
    BICORE_CHECK(run(gate, 89, 18, false, true, "q2-prefill-k2-gate89") == partial);
    BICORE_CHECK(run(gate, 91, 18, false, true, "q2-prefill-k2-gate91") == partial);
    BICORE_CHECK(run(down, 90, 18, false, true, nullptr) == partial);
    BICORE_CHECK(run(gate, 90, 18, false, false, nullptr, Precision::accumulator) == scalar);
    BICORE_CHECK(run(gate, 90, 18, false, false, nullptr, Precision::input) == scalar);
    BICORE_CHECK(run(gate, 90, 0, true, false, nullptr) != partial_k4);
    BICORE_CHECK(run(gate, 90, 18, false, false, nullptr, Precision::automatic, 32, false, 16, 16, false, 16) ==
                 scalar);
    BICORE_CHECK(run({5056, 17408}, 90, 0, false, false, nullptr) == scalar);
    BICORE_CHECK(run({5184, 17408}, 90, 0, false, false, nullptr) == scalar);
    BICORE_CHECK(run({5120, 17344}, 90, 0, false, false, nullptr) == scalar);
    BICORE_CHECK(run({5120, 17472}, 90, 0, false, false, nullptr) == scalar);
    --limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run(gate, 90, 18, false, false, nullptr) == scalar);
    ++limits.maxComputeWorkgroupStorageSize;
    --limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run(gate, 90, 18, false, false, nullptr) == scalar);
    ++limits.maxComputeWorkgroupSizeX;
    --limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(run(gate, 90, 18, false, false, nullptr) == scalar);
    ++limits.maxComputeInvocationsPerWorkgroup;
    limits.maxComputeWorkgroupsPerDimension = 1087;
    BICORE_CHECK(run(gate, 90, 18, false, false, nullptr) == scalar);
    limits.maxComputeWorkgroupsPerDimension = 65535;
    BICORE_CHECK(run(gate, 90, 18, false, true, nullptr, Precision::automatic, 32, true, 16, 16) == partial_k4);

    const auto check_shape = [&](const Shape & shape, const char * wide_capture, const char * scalar_capture) {
        BICORE_CHECK(run(shape, 128, 0, false, true, wide_capture) == wide);
        --limits.maxComputeWorkgroupStorageSize;
        BICORE_CHECK(run(shape, 128, 0, false, false, scalar_capture) == scalar);
        ++limits.maxComputeWorkgroupStorageSize;
    };
    check_shape(down, "q2-dense-down-wide", "q2-dense-down-stock");
    check_shape({6144, 5120}, "q2-dense-out-wide", "q2-dense-out-stock");
    constexpr Shape qkv{5120, 10240};
    const auto run_k4 = [&](size_t weight_prefix, size_t activation_prefix, size_t output_prefix,
                            const char * capture) {
        return run(qkv, 128, weight_prefix, false, true, capture, Precision::automatic, 32, true, activation_prefix,
                   output_prefix);
    };
    const auto qkv_k4 = run_k4(18, 16, 16, "q2-prefill-k4-qkv");
    BICORE_CHECK(qkv_k4 != wide && run_k4(0, 4, 4, nullptr) == qkv_k4);
    BICORE_CHECK(run(qkv, 96, 0, false, true, "q2-prefill-k2-qkv-n96") == wide);
    BICORE_CHECK(run(qkv, 95, 18, false, true, nullptr) == partial);
    BICORE_CHECK(run(qkv, 128, 0, true, false, nullptr) != qkv_k4);
    BICORE_CHECK(run(qkv, 128, 0, false, false, nullptr, Precision::input) == scalar);
    --limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run(qkv, 128, 0, false, false, "q2-dense-qkv-stock") == scalar);
    ++limits.maxComputeWorkgroupStorageSize;
    --limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run(qkv, 128, 0, false, false, nullptr) == scalar);
    ++limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run_k4(18, 4, 4, nullptr) == qkv_k4);
    constexpr Shape ssm_gate{5120, 6144};
    BICORE_CHECK(run(ssm_gate, 128, 0, false, true, "q2-prefill-k4-ssm-gate", Precision::automatic, 32, true) ==
                 qkv_k4);
    BICORE_CHECK(run(ssm_gate, 128, 18, false, true, nullptr, Precision::automatic, 32, true, 4, 4) == qkv_k4);
    BICORE_CHECK(run(ssm_gate, 96, 0, false, true, "q2-prefill-k2-ssm-n96") == wide);
    BICORE_CHECK(run(ssm_gate, 127, 18, false, true, nullptr) == partial);
    BICORE_CHECK(run(ssm_gate, 129, 0, false, false, nullptr) == scalar);
    BICORE_CHECK(run({5120, 12288}, 128, 0, false, true, nullptr) == wide);
    BICORE_CHECK(run(ssm_gate, 128, 0, true, false, nullptr) != qkv_k4);
    BICORE_CHECK(run(ssm_gate, 128, 0, false, false, nullptr, Precision::input) == scalar);
    --limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run(ssm_gate, 128, 0, false, false, nullptr) == scalar);
    ++limits.maxComputeWorkgroupStorageSize;
    --limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run(ssm_gate, 128, 0, false, false, nullptr) == scalar);
    ++limits.maxComputeWorkgroupSizeX;
    --limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(run(ssm_gate, 128, 0, false, false, nullptr) == scalar);
    ++limits.maxComputeInvocationsPerWorkgroup;
    limits.maxComputeWorkgroupsPerDimension = 1087;
    BICORE_CHECK(run(ssm_gate, 128, 0, false, false, nullptr) == scalar);
    limits.maxComputeWorkgroupsPerDimension = 65535;
    BICORE_CHECK(run_k4(18, 16, 16, nullptr) == qkv_k4);
    BICORE_CHECK(run(ssm_gate, 128, 0, false, true, nullptr, Precision::automatic, 32, true) == qkv_k4);
    BICORE_CHECK(run({5120, 12288}, 39, 0, false, true, "q2-dense-attn-q39") == partial);
    BICORE_CHECK(run(down, 114, 0, false, true, "q2-dense-down114") == partial);
    BICORE_CHECK(run({6144, 10240}, 128, 0, false, false, nullptr) == scalar);

    const auto run_short = [&](const Shape & shape, int64_t n, uint32_t columns, const char * capture = nullptr,
                               size_t prefix = 0) {
        return run(shape, n, prefix, false, true, capture, Precision::automatic, columns);
    };
    const auto q2_n8 = run_short(gate, 5, 8, "q2-dense-short-n8", 18);
    BICORE_CHECK(q2_n8 != wide && q2_n8 != partial && q2_n8 != scalar);
    for (const Shape shape :
         {gate, Shape{17408, 5120}, Shape{6144, 5120}, Shape{5120, 10240}, Shape{5120, 6144}, Shape{5120, 12288}}) {
        BICORE_CHECK(run_short(shape, 5, 8) == q2_n8 && run_short(shape, 8, 8) == q2_n8);
        BICORE_CHECK(run(shape, 9, 0, false, false, nullptr) == scalar);
    }
    BICORE_CHECK(run(gate, 5, 0, false, false, nullptr, Precision::accumulator) == scalar);
    BICORE_CHECK(run({6144, 10240}, 5, 0, false, false, nullptr) == scalar);

    constexpr Shape projection{2304, 3072, GGML_TYPE_Q8_0};
    constexpr Shape q8_short{2560, 6144, GGML_TYPE_Q8_0};
    const auto q8_n8 = run_short(q8_short, 5, 8, "q8-dense-short-n8");
    BICORE_CHECK(run_short(q8_short, 8, 8) == q8_n8);
    BICORE_CHECK(run(q8_short, 9, 0, false, false, nullptr) != q8_n8);
    const auto q8_n16 = run_short(projection, 14, 16, "q8-dense-short-n16");
    const auto q8_tail = run_short(projection, 57, 32, "q8-dense-partial-prefill");
    BICORE_CHECK(q8_n16 != q8_tail && q8_n16 != q8_n8 && q8_tail != q8_n8);
    for (const Shape shape : {projection, Shape{2304, 1024, GGML_TYPE_Q8_0}, Shape{3072, 2304, GGML_TYPE_Q8_0}}) {
        BICORE_CHECK(run_short(shape, 9, 16) == q8_n16 && run_short(shape, 16, 16) == q8_n16);
        BICORE_CHECK(run_short(shape, 17, 32) == q8_tail && run_short(shape, 29, 32) == q8_tail);
        BICORE_CHECK(run_short(shape, 57, 32, nullptr, 34) == q8_tail && run_short(shape, 127, 32) == q8_tail);
        BICORE_CHECK(run_short(shape, 64, 32) == run_short(shape, 128, 32));
    }
    limits.maxComputeWorkgroupStorageSize = 5119;
    BICORE_CHECK(run(projection, 14, 0, false, false, nullptr) != q8_n16);
    limits.maxComputeWorkgroupStorageSize = 5120;
    BICORE_CHECK(run_short(projection, 14, 16) == q8_n16);
    BICORE_CHECK(run(projection, 57, 0, false, false, nullptr) != q8_tail);
    limits.maxComputeWorkgroupStorageSize = 6144;
    BICORE_CHECK(run(projection, 57, 0, true, false, nullptr) != q8_tail);
    BICORE_CHECK(run({2304, 384, GGML_TYPE_Q8_0}, 57, 0, false, false, nullptr) != q8_tail);

    constexpr Shape narrow_q8{10240, 320, GGML_TYPE_Q8_0, 32};
    limits.maxComputeWorkgroupStorageSize = 2560;
    const auto narrow_n8 = run_short(narrow_q8, 5, 8, "q8-dense-narrow-n8");
    BICORE_CHECK(narrow_n8 != q8_n8 && narrow_n8 != q8_n16 && narrow_n8 != q8_tail);
    BICORE_CHECK(run_short(narrow_q8, 8, 8, nullptr, 34) == narrow_n8);
    BICORE_CHECK(run(narrow_q8, 9, 0, false, false, nullptr) != narrow_n8);
    limits.maxComputeWorkgroupStorageSize = 2559;
    BICORE_CHECK(run(narrow_q8, 5, 0, false, false, nullptr) != narrow_n8);
    limits.maxComputeWorkgroupStorageSize = 6144;
    BICORE_CHECK(run_short(narrow_q8, 5, 8) == narrow_n8);

    limits.maxComputeWorkgroupStorageSize = 3584;
    const auto narrow_n24 = run_short(narrow_q8, 39, 24, "q8-dense-narrow-n24");
    BICORE_CHECK(narrow_n24 != narrow_n8);
    BICORE_CHECK(run_short(narrow_q8, 33, 24) == narrow_n24);
    BICORE_CHECK(run_short(narrow_q8, 47, 24, "q8-dense-narrow-n24-offset", 34) == narrow_n24);
    BICORE_CHECK(run_short(narrow_q8, 48, 24) == narrow_n24);
    BICORE_CHECK(run(narrow_q8, 32, 0, false, false, nullptr) != narrow_n24);
    BICORE_CHECK(run(narrow_q8, 49, 0, false, false, nullptr) != narrow_n24);
    limits.maxComputeWorkgroupStorageSize = 3583;
    BICORE_CHECK(run(narrow_q8, 39, 0, false, false, nullptr) != narrow_n24);
    limits.maxComputeWorkgroupStorageSize = 6144;
    BICORE_CHECK(run(narrow_q8, 39, 0, true, false, nullptr) != narrow_n24);

    constexpr Shape long_k_q8{8192, 260, GGML_TYPE_Q8_0, 32};
    limits.maxComputeWorkgroupStorageSize = 4096;
    const auto long_k_paired = run_short(long_k_q8, 128, 32, "q8-dense-k8192-m260-n128");
    BICORE_CHECK(run_short(long_k_q8, 128, 32, "q8-dense-k8192-m260-n128-offset", 34) == long_k_paired);
    BICORE_CHECK(run_short({8192, 256, GGML_TYPE_Q8_0, 32}, 128, 32) == long_k_paired);
    limits.maxComputeWorkgroupStorageSize = 8192;
    BICORE_CHECK(run_short({8192, 256, GGML_TYPE_Q8_0, 32}, 128, 32) == long_k_paired);
    limits.maxComputeWorkgroupStorageSize = 4096;
    const auto long_k_partial = run_short(long_k_q8, 33, 32);
    BICORE_CHECK(long_k_partial != long_k_paired);
    for (const int64_t n : {61, 65, 84, 95}) {
        BICORE_CHECK(run_short(long_k_q8, n, 32) == long_k_partial);
    }
    BICORE_CHECK(run_short(long_k_q8, 64, 32, "q8-hc-full-n64") == long_k_paired);
    BICORE_CHECK(run_short(long_k_q8, 96, 32, "q8-hc-full-n96") == long_k_paired);
    BICORE_CHECK(run(long_k_q8, 61, 34, false, true, "q8-hc-partial-n61-offset", Precision::automatic, 32, false, 16,
                     20) == long_k_partial);
    BICORE_CHECK(run(long_k_q8, 95, 34, false, true, "q8-hc-partial-n95-offset", Precision::automatic, 32, false, 16,
                     20) == long_k_partial);
    BICORE_CHECK(run(long_k_q8, 32, 0, false, false, "q8-hc-stock-n32") != long_k_partial);
    BICORE_CHECK(run(long_k_q8, 97, 0, false, false, "q8-hc-stock-n97") != long_k_partial);
    BICORE_CHECK(run({8192, 256, GGML_TYPE_Q8_0, 32}, 61, 0, false, false, nullptr) != long_k_partial);
    BICORE_CHECK(run(long_k_q8, 61, 0, true, false, nullptr) != long_k_partial);
    BICORE_CHECK(run(long_k_q8, 61, 0, false, false, nullptr, Precision::accumulator) != long_k_partial);
    BICORE_CHECK(run(long_k_q8, 61, 0, false, false, nullptr, Precision::input) != long_k_partial);
    BICORE_CHECK(run(long_k_q8, 61, 0, false, false, nullptr, Precision::automatic, 32, false, 0, 0, false, 16) !=
                 long_k_partial);
    --limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run(long_k_q8, 61, 0, false, false, nullptr) != long_k_partial);
    ++limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run(long_k_q8, 127, 0, false, false, nullptr) != long_k_paired);
    BICORE_CHECK(run(long_k_q8, 129, 0, false, false, nullptr) != long_k_paired);
    BICORE_CHECK(run({8160, 260, GGML_TYPE_Q8_0}, 128, 0, false, false, nullptr) != long_k_paired);
    BICORE_CHECK(run({8192, 257, GGML_TYPE_Q8_0}, 128, 0, false, false, nullptr) != long_k_paired);
    BICORE_CHECK(run(long_k_q8, 128, 0, true, false, nullptr) != long_k_paired);
    --limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run(long_k_q8, 128, 0, false, false, "q8-dense-k8192-m260-n128-stock") != long_k_paired);
    BICORE_CHECK(run(long_k_q8, 61, 0, false, false, nullptr) != long_k_partial);

    constexpr Shape wide_short_k_q8{2048, 12288, GGML_TYPE_Q8_0};
    limits.maxComputeWorkgroupStorageSize = 6144;
    const auto wide_short_k_paired = run_short(wide_short_k_q8, 128, 32, "q8-dense-k2048-m12288-n128-m64");
    BICORE_CHECK(run(wide_short_k_q8, 128, 34, false, true, "q8-dense-k2048-m12288-n128-m64-offset",
                     Precision::automatic, 32, false, 12, 32) == wide_short_k_paired);
    --limits.maxComputeWorkgroupStorageSize;
    const auto wide_short_k_stock = run(wide_short_k_q8, 128, 0, false, false, "q8-dense-k2048-m12288-n128-stock");
    BICORE_CHECK(wide_short_k_stock != wide_short_k_paired);
    ++limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run(wide_short_k_q8, 84, 0, false, false, nullptr) == wide_short_k_stock);
    BICORE_CHECK(run(wide_short_k_q8, 127, 0, false, false, nullptr) == wide_short_k_stock);
    BICORE_CHECK(run(wide_short_k_q8, 129, 0, false, false, nullptr) == wide_short_k_stock);
    BICORE_CHECK(run({2016, 12288, GGML_TYPE_Q8_0}, 128, 0, false, false, nullptr) == wide_short_k_stock);
    BICORE_CHECK(run({2048, 12224, GGML_TYPE_Q8_0}, 128, 0, false, false, nullptr) == wide_short_k_stock);
    BICORE_CHECK(run({2048, 12288, GGML_TYPE_BF16}, 128, 0, false, false, nullptr) != wide_short_k_paired);
    BICORE_CHECK(run(wide_short_k_q8, 128, 0, true, false, nullptr) != wide_short_k_paired);
    BICORE_CHECK(run(wide_short_k_q8, 128, 0, false, false, "q8-dense-k2048-m12288-n128-strided", Precision::automatic,
                     32, false, 0, 0, false, 16) == wide_short_k_stock);
    BICORE_CHECK(run_short(wide_short_k_q8, 128, 32) == wide_short_k_paired);

    constexpr Shape wide_q8{320, 10240, GGML_TYPE_Q8_0};
    constexpr Shape extra_rows_q8{320, 10240, GGML_TYPE_Q8_0, 128};
    limits.maxComputeWorkgroupStorageSize = 10239;
    const auto wide_q8_stock = run_short(wide_q8, 128, 32, "q8-dense-wide-output-stock");
    limits.maxComputeWorkgroupStorageSize = 10240;
    const auto wide_q8_extra = run_short(extra_rows_q8, 128, 32, "q8-dense-wide-output-m128");
    BICORE_CHECK(wide_q8_extra != wide_q8_stock);
    BICORE_CHECK(run_short(extra_rows_q8, 128, 32, "q8-dense-wide-output-m128-offset", 34) == wide_q8_extra);
    BICORE_CHECK(run_short(wide_q8, 96, 32) == wide_q8_stock);
    BICORE_CHECK(run_short(wide_q8, 95, 32) == q8_tail);
    BICORE_CHECK(run_short({10240, 320, GGML_TYPE_Q8_0, 32}, 95, 32) == long_k_partial);
    BICORE_CHECK(run_short({2560, 10240, GGML_TYPE_Q8_0}, 128, 32) == wide_q8_stock);

    constexpr Shape gate_m128{5120, 17408, GGML_TYPE_Q2_0, 128};
    constexpr Shape down_m128{17408, 5120, GGML_TYPE_Q2_0, 128};
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 128;
    limits.maxComputeWorkgroupStorageSize = 10240;
    const auto run_m128_k4 = [&](const Shape & shape, size_t prefix, const char * capture) {
        return run(shape, 128, prefix, false, true, capture, Precision::automatic, 32, true);
    };
    const auto gate_wide = run_m128_k4(gate_m128, 0, "q2-prefill-k4-gate-m128");
    BICORE_CHECK(gate_wide != wide && gate_wide != qkv_k4 && run_m128_k4(gate_m128, 18, nullptr) == gate_wide);
    BICORE_CHECK(run_m128_k4(down_m128, 18, "q2-prefill-k4-down-m128") == gate_wide);
    --limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run(gate, 128, 0, false, true, nullptr) == wide);
    BICORE_CHECK(run(down, 128, 0, false, true, nullptr) == wide);
    ++limits.maxComputeWorkgroupStorageSize;
    --limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run(gate, 128, 0, false, true, nullptr) == wide);
    ++limits.maxComputeWorkgroupSizeX;
    --limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(run(gate, 128, 0, false, true, nullptr) == wide);
    ++limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(run(gate, 95, 0, false, true, nullptr) == partial);
    BICORE_CHECK(run(gate, 96, 18, false, true, nullptr) == wide);
    BICORE_CHECK(run(down, 127, 18, false, true, nullptr) == partial);
    BICORE_CHECK(run(down, 129, 0, false, false, nullptr) == scalar);
    BICORE_CHECK(run_k4(18, 4, 4, nullptr) == qkv_k4);
    BICORE_CHECK(run(ssm_gate, 128, 0, false, true, nullptr, Precision::automatic, 32, true) == qkv_k4);
    BICORE_CHECK(run({6144, 5120}, 128, 0, false, true, nullptr) == wide);
    BICORE_CHECK(run(gate, 128, 0, false, false, nullptr, Precision::accumulator) == scalar);
    BICORE_CHECK(run_m128_k4(gate_m128, 0, nullptr) == gate_wide);

    constexpr Shape iq4_xs{2304, 3072, GGML_TYPE_IQ4_XS};
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 64;
    limits.maxComputeWorkgroupStorageSize = 6143;
    const auto iq4_scalar = run(iq4_xs, 128, 0, false, false, "iq4-xs-prefill-stock");
    limits.maxComputeWorkgroupStorageSize = 6144;
    const auto iq4_k4 = run(iq4_xs, 128, 0, false, true, "iq4-xs-prefill-k4", Precision::automatic, 32, true);
    BICORE_CHECK(iq4_k4 != iq4_scalar && iq4_k4 != qkv_k4);
    BICORE_CHECK(run(iq4_xs, 128, 136, false, true, "iq4-xs-prefill-k4-offset", Precision::automatic, 32, true, 4, 4) ==
                 iq4_k4);
    --limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run(iq4_xs, 128, 0, false, false, nullptr) == iq4_scalar);
    ++limits.maxComputeWorkgroupSizeX;
    --limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(run(iq4_xs, 128, 0, false, false, nullptr) == iq4_scalar);
    ++limits.maxComputeInvocationsPerWorkgroup;
    for (int64_t cols : {127, 129}) {
        BICORE_CHECK(run(iq4_xs, cols, 0, false, false, nullptr) == iq4_scalar);
    }
    for (const Shape shape : {Shape{2304, 1024, GGML_TYPE_IQ4_XS}, Shape{3072, 2304, GGML_TYPE_IQ4_XS}}) {
        BICORE_CHECK(run(shape, 128, 0, false, false, nullptr) == iq4_scalar);
    }
    BICORE_CHECK(run(iq4_xs, 128, 0, false, false, nullptr, Precision::accumulator) == iq4_scalar);
    BICORE_CHECK(run(iq4_xs, 128, 0, false, false, nullptr, Precision::input) == iq4_scalar);
    BICORE_CHECK(run(iq4_xs, 128, 0, true, false, nullptr) != iq4_k4);
    BICORE_CHECK(run(iq4_xs, 128, 0, false, false, nullptr, Precision::automatic, 32, false, 0, 0, true) == iq4_scalar);
    BICORE_CHECK(run(iq4_xs, 128, 0, false, true, nullptr, Precision::automatic, 32, true) == iq4_k4);
    --limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run(iq4_xs, 128, 0, false, false, nullptr) == iq4_scalar);

    constexpr Shape wide_q6{2048, 12288, GGML_TYPE_Q6_K};
    constexpr Shape long_k_q6{6144, 2560, GGML_TYPE_Q6_K};
    constexpr Shape wide_q4{2048, 12288, GGML_TYPE_Q4_K};
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 128;
    limits.maxComputeWorkgroupStorageSize = 8191;
    const auto q6_stock = run_short(wide_q6, 128, 32, "q6-dense-k2048-m12288-n128-stock");
    BICORE_CHECK(run(long_k_q6, 128, 210, false, true, "q6-dense-k6144-m2560-n128-stock", Precision::automatic, 32,
                     false, 32, 32) == q6_stock);
    const auto q4_stock = run_short(wide_q4, 128, 32);
    const auto q6_tail = run_short(wide_q6, 127, 32);
    BICORE_CHECK(q4_tail != q4_stock && q6_tail != q6_stock);
    ++limits.maxComputeWorkgroupStorageSize;
    const auto q6_n64 =
        run(wide_q6, 128, 210, false, true, "q6-dense-k2048-m12288-n128-n64", Precision::automatic, 64, false, 12, 32);
    BICORE_CHECK(run(long_k_q6, 128, 210, false, true, "q6-dense-k6144-m2560-n128-n64", Precision::automatic, 64, false,
                     32, 32) == q6_n64);
    BICORE_CHECK(q6_n64 != q6_stock);
    BICORE_CHECK(run_short(wide_q4, 128, 32) == q4_stock);
    for (const Shape shape : {wide_q6, long_k_q6}) {
        --limits.maxComputeWorkgroupSizeX;
        BICORE_CHECK(run_short(shape, 128, 32) == q6_stock);
        ++limits.maxComputeWorkgroupSizeX;
        --limits.maxComputeInvocationsPerWorkgroup;
        BICORE_CHECK(run_short(shape, 128, 32) == q6_stock);
        ++limits.maxComputeInvocationsPerWorkgroup;
        for (int64_t cols : {61, 84, 127, 129}) {
            BICORE_CHECK(run_short(shape, cols, 32) == q6_tail);
        }
        BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::input) == q6_stock);
        BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::accumulator) == q6_stock);
        BICORE_CHECK(run(shape, 128, 0, true, false, nullptr) != q6_n64);
        BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, true) == q6_stock);
        BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, false, 16) ==
                     q6_stock);
        BICORE_CHECK(run_short(shape, 128, 64) == q6_n64);
    }
    BICORE_CHECK(run_short({1792, 12288, GGML_TYPE_Q6_K}, 128, 32) == q6_stock);
    BICORE_CHECK(run_short({2048, 12224, GGML_TYPE_Q6_K}, 128, 32) == q6_stock);
    BICORE_CHECK(run_short({5888, 2560, GGML_TYPE_Q6_K}, 128, 32) == q6_stock);
    BICORE_CHECK(run_short({6144, 2496, GGML_TYPE_Q6_K}, 128, 32) == q6_stock);

    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 256;
    limits.maxComputeWorkgroupStorageSize = 12288;
    for (const Shape shape : {wide_q4, wide_q6}) {
        const bool q4 = shape.type == GGML_TYPE_Q4_K;
        const uint32_t fallback_columns = q4 ? 32 : 64;
        const auto fallback = q4 ? q4_stock : q6_n64;
        const auto stock = q4 ? q4_stock : q6_stock;
        const auto n128 = run(shape, 128, ggml_type_size(shape.type), false, true,
                              q4 ? "q4-dense-k2048-m12288-n128-n128" : "q6-dense-k2048-m12288-n128-n128",
                              Precision::automatic, 128, false, 12, 32);
        BICORE_CHECK(n128 != fallback && run_short(shape, 128, 128) == n128);
        --limits.maxComputeWorkgroupStorageSize;
        BICORE_CHECK(run_short(shape, 128, fallback_columns) == fallback);
        ++limits.maxComputeWorkgroupStorageSize;
        --limits.maxComputeWorkgroupSizeX;
        BICORE_CHECK(run_short(shape, 128, fallback_columns) == fallback);
        ++limits.maxComputeWorkgroupSizeX;
        --limits.maxComputeInvocationsPerWorkgroup;
        BICORE_CHECK(run_short(shape, 128, fallback_columns) == fallback);
        ++limits.maxComputeInvocationsPerWorkgroup;
        for (int64_t n : {61, 84, 127, 129}) {
            BICORE_CHECK(run_short(shape, n, 32) == (q4 ? q4_tail : q6_tail));
        }
        BICORE_CHECK(run_short({1792, 12288, shape.type}, 128, 32) == stock);
        BICORE_CHECK(run_short({2048, 12224, shape.type}, 128, 32) == stock);
        BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::input) == stock);
        BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::accumulator) == stock);
        BICORE_CHECK(run(shape, 128, 0, true, false, nullptr) != n128);
        BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, true) == stock);
        BICORE_CHECK(run(shape, 128, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, false, 16) ==
                     stock);
    }
    BICORE_CHECK(run_short(long_k_q6, 128, 64) == q6_n64);

    constexpr Shape q6_long_down{19968, 6656, GGML_TYPE_Q6_K};
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 64;
    limits.maxComputeWorkgroupStorageSize = 6143;
    const auto two_value_staging = run_short(q6_long_down, 37, 32, "q6-long-down-n37-stock");
    BICORE_CHECK(run_short(q6_long_down, 98, 32, "q6-long-down-n98-stock") == two_value_staging);
    ++limits.maxComputeWorkgroupStorageSize;
    const auto four_value_staging = run(q6_long_down, 128, 0, false, true, nullptr, Precision::automatic, 32, true);
    const auto guarded = [&](const Shape & shape, int64_t n, const char * capture, size_t prefix = 210,
                             size_t activation_prefix = 12, size_t output_prefix = 32) {
        return run(shape, n, prefix, false, true, capture, Precision::automatic, 32, true, activation_prefix,
                   output_prefix, false, 0, "_guarded_columns_k4");
    };
    const auto guarded_k4 = guarded(q6_long_down, 37, "q6-long-down-n37-k4", 0, 0, 0);
    BICORE_CHECK(guarded_k4 != four_value_staging && guarded_k4 != two_value_staging && q6_tail == two_value_staging);
    BICORE_CHECK(guarded(q6_long_down, 98, "q6-long-down-n98-k4", 0, 0, 0) == guarded_k4);
    for (const auto n : {32, 96, 128}) {
        BICORE_CHECK(run(q6_long_down, n, 210, false, true, nullptr, Precision::automatic, 32, true, 12, 32) ==
                     four_value_staging);
    }
    for (const auto n : {33, 97, 127}) {
        BICORE_CHECK(guarded(q6_long_down, n, nullptr) == guarded_k4);
    }
    BICORE_CHECK(run_short(q6_long_down, 129, 32) == two_value_staging);
    BICORE_CHECK(run_short({19712, 6656, GGML_TYPE_Q6_K}, 37, 32) == two_value_staging);
    BICORE_CHECK(run_short({19968, 6592, GGML_TYPE_Q6_K}, 37, 32) == two_value_staging);
    BICORE_CHECK(run(q6_long_down, 37, 0, false, true, nullptr, Precision::input) == two_value_staging);
    BICORE_CHECK(run(q6_long_down, 37, 0, false, true, nullptr, Precision::accumulator) == two_value_staging);
    BICORE_CHECK(run(q6_long_down, 37, 0, true, false, nullptr) != guarded_k4);
    BICORE_CHECK(run(q6_long_down, 37, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, true) ==
                 two_value_staging);
    BICORE_CHECK(run(q6_long_down, 37, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, false, 16) ==
                 two_value_staging);
    --limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run_short(q6_long_down, 37, 32) == two_value_staging);
    ++limits.maxComputeWorkgroupSizeX;
    --limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(run_short(q6_long_down, 37, 32) == two_value_staging);
    ++limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(guarded(q6_long_down, 37, nullptr) == guarded_k4);

    // The Apple projections share the guarded variant with incomplete
    // long-down groups. Complete long-down tiles retain the original K4.
    constexpr Shape flash_qkv{2560, 10240, GGML_TYPE_Q6_K};
    ctx->global_ctx->vendor = "apple";
    BICORE_CHECK(guarded(long_k_q6, 39, "q6-guarded-k4-ssm-out-n39") == guarded_k4);
    BICORE_CHECK(guarded(long_k_q6, 90, "q6-guarded-k4-ssm-out-n90") == guarded_k4);
    BICORE_CHECK(guarded(flash_qkv, 128, "q6-guarded-k4-qkv-n128") == guarded_k4);
    for (int64_t n : {38, 40, 64, 89, 91, 128}) {
        BICORE_CHECK(run_short(long_k_q6, n, 32) == (n % 32 ? q6_tail : q6_stock));
    }
    BICORE_CHECK(run_short(flash_qkv, 127, 32) == q6_tail);
    BICORE_CHECK(run_short({2560, 10176, GGML_TYPE_Q6_K}, 128, 32) == q6_stock);
    BICORE_CHECK(run(long_k_q6, 39, 0, false, true, nullptr, Precision::input) == q6_tail);
    BICORE_CHECK(run(flash_qkv, 128, 0, false, true, nullptr, Precision::accumulator) == q6_stock);
    BICORE_CHECK(run(long_k_q6, 39, 0, true, false, nullptr) != guarded_k4);
    BICORE_CHECK(run(long_k_q6, 39, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, true) == q6_tail);
    BICORE_CHECK(run(long_k_q6, 39, 0, false, true, nullptr, Precision::automatic, 32, false, 0, 0, false, 16) ==
                 q6_tail);
    --limits.maxComputeWorkgroupStorageSize;
    BICORE_CHECK(run_short(long_k_q6, 39, 32) == q6_tail);
    ++limits.maxComputeWorkgroupStorageSize;
    --limits.maxComputeWorkgroupSizeX;
    BICORE_CHECK(run_short(flash_qkv, 128, 32) == q6_stock);
    ++limits.maxComputeWorkgroupSizeX;
    --limits.maxComputeInvocationsPerWorkgroup;
    BICORE_CHECK(run_short(long_k_q6, 90, 32) == q6_tail);
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 128;
    limits.maxComputeWorkgroupStorageSize = 8192;
    BICORE_CHECK(run_short(long_k_q6, 128, 64) == q6_n64);
    BICORE_CHECK(guarded(long_k_q6, 39, nullptr) == guarded_k4);
    ctx->global_ctx->vendor = "intel";
    BICORE_CHECK(run_short(long_k_q6, 39, 32) == q6_tail);
    BICORE_CHECK(run_short(flash_qkv, 128, 32) == q6_stock);
}

static void compact_bf16_matvec(const std::filesystem::path & output) {
    const auto make_fixture = [](int64_t k, int64_t m, uint32_t subgroup) {
        q4_current::Fixture fixture(GGML_TYPE_BF16, k, m);
        fixture.subgroups = subgroup != 0;
        fixture.min_sg = fixture.max_sg = subgroup;
        fixture.a.nb[0] = ggml_type_size(fixture.a.type);
        fixture.a.nb[1] = ggml_row_size(fixture.a.type, k);
        fixture.a.nb[2] = fixture.a.nb[3] = fixture.a.nb[1] * m;
        return fixture;
    };
    for (uint32_t subgroup : {16u, 32u, 0u}) {
        auto ctx = recording_context();
        const auto check = [&](q4_current::Fixture & fixture, bool overlap, bool compact, bool dispatch,
                               uint32_t projection_wg = 0, uint32_t independent_wg = 0) {
            auto input = fixture.context<ggml_webgpu_shader_lib_context>();
            const auto pipeline = ctx->shader_lib->get_mul_mat_vec_pipeline(input, overlap, false);
            BICORE_CHECK(pipeline.name.ends_with("_compact") == compact);
            const auto & decisions =
                *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(pipeline.context.get());
            BICORE_CHECK(decisions.wg_size == 256 && decisions.outputs_per_wg == 4 && decisions.vec_size == 1);
            BICORE_CHECK(ctx->shader_lib->get_mul_mat_vec_pipeline(input, overlap, false).pipeline.Get() ==
                         pipeline.pipeline.Get());
            const auto aligned = ctx->shader_lib->get_mul_mat_vec_pipeline(input, overlap, true);
            const bool paired = compact || projection_wg != 0 || independent_wg != 0;
            const bool unrolled =
                independent_wg == 32 && subgroup == 32 && fixture.a.ne[0] == 8192 && fixture.dst.ne[0] == 260;
            BICORE_CHECK(aligned.name.ends_with(unrolled ? "_compact_paired_k8192_u4_r8" : "_compact_paired") ==
                         paired);
            BICORE_CHECK((pipeline.pipeline.Get() != aligned.pipeline.Get()) == paired);
            const auto & aligned_decisions =
                *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(aligned.context.get());
            const uint32_t expected_wg = independent_wg                      ? independent_wg
                                         : projection_wg                     ? projection_wg
                                         : compact && fixture.a.ne[0] == 320 ? 128u
                                                                             : 256u;
            BICORE_CHECK(aligned_decisions.wg_size == expected_wg);
            const uint32_t logical_width = independent_wg ? fixture.max_sg : 0;
            const uint32_t output_rows = logical_width ? (unrolled ? 8u : 4u) * independent_wg / logical_width : 4u;
            BICORE_CHECK(aligned_decisions.logical_subgroup_size == logical_width &&
                         aligned_decisions.outputs_per_wg == output_rows && aligned_decisions.vec_size == 1);
            if (dispatch) {
                const std::array<uint32_t, 2> groups{uint32_t(CEIL_DIV(fixture.dst.ne[0], output_rows)), 1};
                BICORE_CHECK(production_dispatch(input, 65535, overlap, true) == groups);
                if (paired) {
                    const std::array<uint32_t, 2> unaligned_groups{uint32_t(CEIL_DIV(fixture.dst.ne[0], 4)), 1};
                    BICORE_CHECK(production_dispatch(input, 65535, false, true, 2) == unaligned_groups);
                }
            }
            if (!output.empty() && !overlap && fixture.dst.ne[1] == 1) {
                std::ofstream shader(output / (pipeline.name + ".wgsl"));
                shader << pipeline.pipeline.Get()->code;
                BICORE_CHECK(bool(shader));
                if (paired) {
                    std::ofstream paired_shader(output / (aligned.name + ".wgsl"));
                    paired_shader << aligned.pipeline.Get()->code;
                    BICORE_CHECK(bool(paired_shader));
                }
            }
        };
        for (auto [k, m] : {std::pair{320, 10240}, {10240, 4}, {10240, 320}, {2560, 48}, {2560, 128}, {2560, 512}}) {
            auto fixture = make_fixture(k, m, subgroup);
            const auto workgroup = k == 320 && subgroup ? 64u : m == 320 || m == 512 ? subgroup : 0;
            check(fixture, false, subgroup != 0, true, 0, workgroup);
        }
        for (auto [m, aligned_wg] : {std::pair{24, 128u}, {32, 128u}, {384, 64u}, {23, 0u}, {388, 0u}}) {
            auto projection = make_fixture(2304, m, subgroup);
            check(projection, false, false, true, subgroup ? aligned_wg : 0);
        }
        for (const auto [k, m] : {std::pair{256, 8192}, {8192, 260}}) {
            auto projection = make_fixture(k, m, subgroup);
            const uint32_t workgroup = subgroup == 0 ? 0 : k == 256 ? 64 : subgroup;
            check(projection, false, false, true, 0, workgroup);
            check(projection, true, false, true);
        }
        if (subgroup) {
            auto projection = make_fixture(2304, 384, subgroup);
            check(projection, true, false, true);
            projection.min_sg = 8;
            check(projection, false, false, true);
        }
        auto regular = make_fixture(324, 10240, subgroup);
        check(regular, false, false, true);
        auto padded = make_fixture(320, 10240, subgroup);
        padded.a.nb[1] += 2;
        padded.a.nb[2] = padded.a.nb[3] = padded.a.nb[1] * padded.a.ne[1];
        check(padded, false, false, false);
        auto shared = make_fixture(320, 10240, subgroup);
        check(shared, true, false, true);
        auto two = make_fixture(320, 10240, subgroup);
        two.x.ne[1] = two.dst.ne[1] = 2;
        check(two, false, false, true);
        if (subgroup) {
            auto variable = make_fixture(320, 10240, subgroup);
            variable.min_sg = 8;
            check(variable, false, false, true, 0, 64);
            variable.min_sg = 4;
            check(variable, false, false, true);
        }
    }
}

static void q4_zero_single_batch_axes() {
    auto backend = recording_context();
    q4_current::Fixture fixture(GGML_TYPE_Q4_0, 2560, 10240);
    fixture.x.ne[1] = fixture.dst.ne[1] = 128;
    auto context = fixture.context<ggml_webgpu_shader_lib_context>();
    context.max_wg_size = 64;
    context.wg_mem_limit_bytes = 6144;
    const auto select = [&] { return backend->shader_lib->get_mul_mat_fast_pipeline(context, false, false); };
    BICORE_CHECK(select().name.ends_with("_half_pairs_m8_k4"));
    for (auto * tensor : {&fixture.a, &fixture.x, &fixture.dst}) {
        for (int axis : {2, 3}) {
            tensor->ne[axis] = 2;
            BICORE_CHECK(!select().name.ends_with("_k4"));
            tensor->ne[axis] = 1;
        }
    }
    BICORE_CHECK(select().name.ends_with("_half_pairs_m8_k4"));
}

// Exercise real template expansion, including the expert loader derived before
// dense-only overlays. A value select alone would still evaluate an invalid load.
static void unpaired_tile_bounds(const std::filesystem::path & output) {
    auto ctx = recording_context();
    enum class Path { regular, shared, subgroup, indexed, interleaved };
    const auto select = [&](ggml_type type, int64_t k, int64_t m, int64_t n, Path path = Path::regular) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> graph(
            ggml_init({ggml_tensor_overhead() * 5, nullptr, true}), &ggml_free);
        auto * a = ggml_new_tensor_3d(graph.get(), type, k, m, path == Path::indexed ? 4 : 1);
        auto * b = ggml_new_tensor_3d(graph.get(), GGML_TYPE_F32, k, path == Path::indexed ? 1 : n,
                                      path == Path::indexed ? n : 1);
        auto * ids = path == Path::indexed ? ggml_new_tensor_2d(graph.get(), GGML_TYPE_I32, 2, n) : nullptr;
        ggml_webgpu_shader_lib_context c{};
        c.src0 = a;
        c.src1 = b;
        c.src2 = ids;
        c.dst = ids ? ggml_mul_mat_id(graph.get(), a, b, ids) : ggml_mul_mat(graph.get(), a, b);
        c.max_wg_size = c.mat_max_workgroup_x = 256;
        c.wg_mem_limit_bytes = 16384;
        c.supports_subgroup_matrix = path == Path::subgroup;
        c.min_subgroup_size = c.max_subgroup_size = 16;
        c.sg_mat_m = c.sg_mat_n = c.sg_mat_k = 8;
        c.qwen4_hc_interleaved = path == Path::interleaved;
        const auto pipeline = ids ? ctx->shader_lib->get_mul_mat_id_pipeline(c, true)
                                  : ctx->shader_lib->get_mul_mat_fast_pipeline(c, path == Path::shared, true);
        const auto & code = pipeline.pipeline.Get()->code;
        if (ids) {
            BICORE_CHECK(
                code.find("gathered_src1_offset[tile_n] + select(0u, global_src10, global_src10 < params.k)") !=
                std::string::npos);
        } else {
            BICORE_CHECK(code.find("let src1_idx = select(batch_offset, batch_offset + global_n * params.stride_11") !=
                         std::string::npos);
            BICORE_CHECK(code.find("(global_n < params.n) & (global_k < params.k)") != std::string::npos);
        }
        BICORE_CHECK(code.find("let src1_val = select(") < code.find("[src1_idx/"));
        BICORE_CHECK(code.find("[src1_idx/") != std::string::npos);
        if (path == Path::interleaved) {
            BICORE_CHECK(code.find("let hc_row = select(0u, global_m, global_m < params.m)") != std::string::npos);
            BICORE_CHECK(code.find("(hc_row / 4u) * 4096u") != std::string::npos);
        } else if (!ggml_is_quantized(type)) {
            BICORE_CHECK(code.find("let src0_idx = select(batch_offset, batch_offset + global_m * params.stride_01") !=
                         std::string::npos);
            BICORE_CHECK(code.find("(global_m < params.m) & (global_k < params.k)") != std::string::npos);
            BICORE_CHECK(code.find("let src0_val = select(") != std::string::npos);
        }
        if (path != Path::subgroup) {
            std::ofstream(output / ("bounds-" + pipeline.name + ".wgsl")) << code;
        }
        return pipeline.pipeline.Get();
    };
    // Complete and partial columns share a single pipeline in either order.
    for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_0}) {
        const auto full = select(type, 256, 64, 32);
        BICORE_CHECK(select(type, 256, 64, 33) == full);
        BICORE_CHECK(select(type, 256, 64, 31) == full);
        BICORE_CHECK(select(type, 256, 64, 32) == full);
    }
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16}) {
        select(type, 13, 35, 33);
        select(type, 13, 35, 33, Path::indexed);
        select(type, 12, 36, 31);
        select(type, 12, 36, 31, Path::indexed);
        if (type != GGML_TYPE_F16) {
            select(type, 2560, 48, 17);
        }
    }
    select(GGML_TYPE_F32, 13, 35, 33, Path::shared);
    select(GGML_TYPE_F32, 36, 36, 33, Path::subgroup);
    select(GGML_TYPE_BF16, 8192, 260, 7, Path::interleaved);
    select(GGML_TYPE_BF16, 8192, 260, 64, Path::interleaved);
}

static void all(const std::filesystem::path & output) {
    unpaired_tile_bounds(output);
    q4_zero_single_batch_axes();
    compact_bf16_matvec(output);
    quant_paired_prefill(output);
    std::vector<Case> cases;
    for (const auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        // Keep independent admission boundaries, then exercise interactions at
        // the cache/mode transitions below rather than a full Cartesian grid.
        for (int64_t k : {0, 31, 32, 33, 96, 255, 256, 257, 512, 2048})
            cases.push_back({type, GGML_TYPE_F32, GGML_TYPE_F32, k, 64, 32});
        for (int64_t m : {0, 1, 31, 32, 33, 63, 64, 65, 128})
            cases.push_back({type, GGML_TYPE_F32, GGML_TYPE_F32, 256, m, 32});
        for (int64_t n : {1, 4, 5, 31, 32, 33, 128})
            cases.push_back({type, GGML_TYPE_F32, GGML_TYPE_F32, 256, 64, n});
        cases.push_back({type, GGML_TYPE_F16});
        cases.push_back({type, GGML_TYPE_F32, GGML_TYPE_F16});
        cases.push_back({type, GGML_TYPE_F32, GGML_TYPE_F32, 256, 128, 33, 1, 1, true});
        cases.push_back({type, GGML_TYPE_F32, GGML_TYPE_F32, 256, 128, 33, 1, 1, false, true});
        for (int64_t batches : {1, 4})
            cases.push_back({type, GGML_TYPE_F32, GGML_TYPE_F32, 256, 33, 5, batches});
    }
    for (const auto [n, grid] : {std::pair{32, 312}, {37, 624}, {98, 1248}, {102, 1248}, {128, 1248}}) {
        Case q4_wide{GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F32, 6656, 19968, n, 1, 1, false, false, 2,
                     uint32_t(grid)};
        q4_wide.shared_bytes = 6144;
        q4_wide.max_wg_size = 64;
        q4_wide.q4_shared_k4 = true;
        cases.push_back(q4_wide);
    }
    // Cover both Q4_0 projection directions and their nearby fallbacks.
    Case q4_zero{GGML_TYPE_Q4_0, GGML_TYPE_F32, GGML_TYPE_F32, 2560, 10240, 128, 1, 1, false, false, 2, 640};
    q4_zero.shared_bytes = 6144;
    q4_zero.max_wg_size = 64;
    q4_zero.q4_shared_k4 = true;
    cases.push_back(q4_zero);
    auto q4_zero_down = q4_zero;
    q4_zero_down.k = 10240;
    q4_zero_down.m = 2560;
    q4_zero_down.expected_grid_x = 160;
    cases.push_back(q4_zero_down);
    auto q4_zero_e2b = q4_zero;
    q4_zero_e2b.k = 6144;
    q4_zero_e2b.m = 1536;
    q4_zero_e2b.expected_grid_x = 96;
    cases.push_back(q4_zero_e2b);
    auto e2b_other_m = q4_zero_e2b;
    e2b_other_m.m = 1472;
    e2b_other_m.expected_grid_x = 92;
    e2b_other_m.q4_shared_k4 = false;
    cases.push_back(e2b_other_m);
    auto down_other_m = q4_zero_down;
    down_other_m.m = 2496;
    down_other_m.expected_grid_x = 156;
    down_other_m.q4_shared_k4 = false;
    cases.push_back(down_other_m);
    auto offset_q4_zero = q4_zero;
    offset_q4_zero.source_byte_offset = 36; // Two complete Q4_0 blocks inside the binding.
    cases.push_back(offset_q4_zero);
    for (int64_t columns : {127, 129}) {
        auto other_n = q4_zero;
        other_n.n = columns;
        other_n.expected_grid_x = columns == 127 ? 640 : 800;
        other_n.q4_shared_k4 = false;
        cases.push_back(other_n);
        auto e2b_other_n = q4_zero_e2b;
        e2b_other_n.n = columns;
        e2b_other_n.expected_grid_x = columns == 127 ? 96 : 120;
        e2b_other_n.q4_shared_k4 = false;
        cases.push_back(e2b_other_n);
        auto down_other_n = q4_zero_down;
        down_other_n.n = columns;
        down_other_n.expected_grid_x = columns == 127 ? 160 : 200;
        down_other_n.q4_shared_k4 = false;
        cases.push_back(down_other_n);
    }
    for (int64_t offset : {-32, 32}) {
        auto other_k = q4_zero;
        other_k.k += offset;
        other_k.q4_shared_k4 = false;
        cases.push_back(other_k);
        auto e2b_other_k = q4_zero_e2b;
        e2b_other_k.k += offset;
        e2b_other_k.q4_shared_k4 = false;
        cases.push_back(e2b_other_k);
        auto down_other_k = q4_zero_down;
        down_other_k.k += offset;
        down_other_k.q4_shared_k4 = false;
        cases.push_back(down_other_k);
    }
    for (int64_t rows : {10239, 10241}) {
        auto other_m = q4_zero;
        other_m.m = rows;
        other_m.expected_mode = std::nullopt;
        other_m.expected_grid_x = 0;
        other_m.q4_shared_k4 = false;
        cases.push_back(other_m);
    }
    // Admit only the two observed K/V column counts and keep nearby fallbacks.
    Case q4_zero_kv{GGML_TYPE_Q4_0, GGML_TYPE_F32, GGML_TYPE_F32, 2048, 512, 112, 1, 1, false, false, 2, 32};
    q4_zero_kv.shared_bytes = 6144;
    q4_zero_kv.max_wg_size = 64;
    q4_zero_kv.q4_shared_k4 = true;
    cases.push_back(q4_zero_kv);
    auto kv_full = q4_zero_kv;
    kv_full.n = 128;
    cases.push_back(kv_full);
    for (int64_t columns : {111, 113, 127, 129}) {
        auto other = q4_zero_kv;
        other.n = columns;
        other.expected_grid_x = columns == 129 ? 40 : 32;
        other.q4_shared_k4 = false;
        cases.push_back(other);
    }
    auto kv_other_k = q4_zero_kv;
    kv_other_k.k = 2080;
    kv_other_k.q4_shared_k4 = false;
    cases.push_back(kv_other_k);
    auto kv_other_m = q4_zero_kv;
    kv_other_m.m = 576;
    kv_other_m.expected_grid_x = 36;
    kv_other_m.q4_shared_k4 = false;
    cases.push_back(kv_other_m);
    auto kv_batch = q4_zero_kv;
    kv_batch.batch2 = 2;
    kv_batch.expected_grid_x = 64;
    kv_batch.q4_shared_k4 = false;
    cases.push_back(kv_batch);
    auto kv_low_memory = q4_zero_kv;
    kv_low_memory.shared_bytes = 6143;
    kv_low_memory.expected_grid_x = 0;
    kv_low_memory.q4_shared_k4 = false;
    cases.push_back(kv_low_memory);
    auto kv_low_lanes = q4_zero_kv;
    kv_low_lanes.max_wg_size = 63;
    kv_low_lanes.expected_grid_x = 0;
    kv_low_lanes.q4_shared_k4 = false;
    cases.push_back(kv_low_lanes);
    auto q4_zero_batched = q4_zero;
    q4_zero_batched.batch2 = 2;
    q4_zero_batched.expected_grid_x = 1280;
    q4_zero_batched.q4_shared_k4 = false;
    cases.push_back(q4_zero_batched);
    auto q4_zero_low_memory = q4_zero;
    q4_zero_low_memory.shared_bytes = 6143;
    q4_zero_low_memory.expected_grid_x = 0;
    q4_zero_low_memory.q4_shared_k4 = false;
    cases.push_back(q4_zero_low_memory);
    auto q4_zero_low_lanes = q4_zero;
    q4_zero_low_lanes.max_wg_size = 63;
    q4_zero_low_lanes.expected_grid_x = 0;
    q4_zero_low_lanes.q4_shared_k4 = false;
    cases.push_back(q4_zero_low_lanes);
    auto q4_zero_overlap = q4_zero;
    q4_zero_overlap.overlap = true;
    q4_zero_overlap.expected_mode = std::nullopt;
    q4_zero_overlap.expected_grid_x = 0;
    q4_zero_overlap.q4_shared_k4 = false;
    cases.push_back(q4_zero_overlap);
    auto q4_zero_subgroup = q4_zero;
    q4_zero_subgroup.subgroup = true;
    q4_zero_subgroup.expected_mode = std::nullopt;
    q4_zero_subgroup.expected_grid_x = 0;
    q4_zero_subgroup.q4_shared_k4 = false;
    cases.push_back(q4_zero_subgroup);
    auto q4_zero_other_type = q4_zero;
    q4_zero_other_type.left = GGML_TYPE_Q4_K;
    q4_zero_other_type.q4_shared_k4 = false;
    cases.push_back(q4_zero_other_type);
    auto q4_zero_other_input = q4_zero;
    q4_zero_other_input.right = GGML_TYPE_F16;
    q4_zero_other_input.expected_mode = std::nullopt;
    q4_zero_other_input.expected_grid_x = 0;
    q4_zero_other_input.q4_shared_k4 = false;
    cases.push_back(q4_zero_other_input);
    auto q4_zero_other_output = q4_zero;
    q4_zero_other_output.output = GGML_TYPE_F16;
    q4_zero_other_output.expected_mode = std::nullopt;
    q4_zero_other_output.expected_grid_x = 0;
    q4_zero_other_output.q4_shared_k4 = false;
    cases.push_back(q4_zero_other_output);
    auto q4_zero_partial_block = q4_zero;
    q4_zero_partial_block.k = 2559;
    q4_zero_partial_block.expected_mode = std::nullopt;
    q4_zero_partial_block.expected_grid_x = 0;
    q4_zero_partial_block.q4_shared_k4 = false;
    cases.push_back(q4_zero_partial_block);
    auto e2b_batch = q4_zero_e2b;
    e2b_batch.batch2 = 2;
    e2b_batch.expected_grid_x = 192;
    e2b_batch.q4_shared_k4 = false;
    cases.push_back(e2b_batch);
    auto e2b_low_memory = q4_zero_e2b;
    e2b_low_memory.shared_bytes = 6143;
    e2b_low_memory.expected_grid_x = 0;
    e2b_low_memory.q4_shared_k4 = false;
    cases.push_back(e2b_low_memory);
    auto e2b_low_lanes = q4_zero_e2b;
    e2b_low_lanes.max_wg_size = 63;
    e2b_low_lanes.expected_grid_x = 0;
    e2b_low_lanes.q4_shared_k4 = false;
    cases.push_back(e2b_low_lanes);
    auto e2b_overlap = q4_zero_e2b;
    e2b_overlap.overlap = true;
    e2b_overlap.expected_mode = std::nullopt;
    e2b_overlap.expected_grid_x = 0;
    e2b_overlap.q4_shared_k4 = false;
    cases.push_back(e2b_overlap);
    auto e2b_subgroup = q4_zero_e2b;
    e2b_subgroup.subgroup = true;
    e2b_subgroup.expected_mode = std::nullopt;
    e2b_subgroup.expected_grid_x = 0;
    e2b_subgroup.q4_shared_k4 = false;
    cases.push_back(e2b_subgroup);
    auto e2b_partial = q4_zero_e2b;
    e2b_partial.k = 6143;
    e2b_partial.expected_mode = std::nullopt;
    e2b_partial.expected_grid_x = 0;
    e2b_partial.q4_shared_k4 = false;
    cases.push_back(e2b_partial);
    auto e2b_other_type = q4_zero_e2b;
    e2b_other_type.left = GGML_TYPE_Q4_K;
    e2b_other_type.q4_shared_k4 = false;
    cases.push_back(e2b_other_type);
    auto e2b_other_input = q4_zero_e2b;
    e2b_other_input.right = GGML_TYPE_F16;
    e2b_other_input.expected_mode = std::nullopt;
    e2b_other_input.expected_grid_x = 0;
    e2b_other_input.q4_shared_k4 = false;
    cases.push_back(e2b_other_input);
    auto e2b_other_output = q4_zero_e2b;
    e2b_other_output.output = GGML_TYPE_F16;
    e2b_other_output.expected_mode = std::nullopt;
    e2b_other_output.expected_grid_x = 0;
    e2b_other_output.q4_shared_k4 = false;
    cases.push_back(e2b_other_output);
    Case q4_control{GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F32, 6656, 19968, 128};
    q4_control.shared_bytes = 6144;
    auto shorter = q4_control;
    shorter.n = 31;
    cases.push_back(shorter);
    auto different_weights = q4_control;
    different_weights.k = 6400;
    cases.push_back(different_weights);
    auto batched_q4 = q4_control;
    batched_q4.batch2 = 2;
    cases.push_back(batched_q4);
    auto insufficient_storage = q4_control;
    insufficient_storage.shared_bytes = 6143;
    cases.push_back(insufficient_storage);
    auto insufficient_lanes = q4_control;
    insufficient_lanes.max_wg_size = 63;
    cases.push_back(insufficient_lanes);
    auto overlapping_q4 = q4_control;
    overlapping_q4.overlap = true;
    cases.push_back(overlapping_q4);
    auto subgroup_q4 = q4_control;
    subgroup_q4.subgroup = true;
    cases.push_back(subgroup_q4);
    for (int64_t k : {0, 255, 256, 257, 512, 10752})
        cases.push_back({GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F32, k, 512, 32});
    for (int64_t m : {0, 63, 64, 65, 448, 512, 576})
        cases.push_back({GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, m, 32});
    for (int64_t n : {4, 31, 32, 224, 225, 256, 257})
        cases.push_back({GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, 64, n});
    const auto q6_short = [](int64_t k, int64_t m, int64_t n, unsigned mode, uint32_t grid, uint32_t shared = 6144) {
        Case test{GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F32, k, m, n, 1, 1, false, false, mode, grid};
        test.shared_bytes = shared;
        return test;
    };
    cases.push_back(q6_short(1024, 512, 4, 0, 128));
    auto minimum_tile = q6_short(1024, 512, 5, 2, 8);
    minimum_tile.max_wg_size = 64;
    cases.push_back(minimum_tile);
    cases.push_back(q6_short(1024, 512, 31, 2, 8));
    cases.push_back(q6_short(1024, 512, 32, 2, 8));
    cases.push_back(q6_short(1024, 512, 33, 2, 16));
    cases.push_back(q6_short(2304, 3072, 14, 2, 48));
    cases.push_back(q6_short(3072, 2304, 14, 2, 36));
    cases.push_back(q6_short(768, 512, 14, 0, 16));
    cases.push_back(q6_short(1024, 448, 14, 0, 14));
    cases.push_back(q6_short(1024, 511, 14, 0, 16));
    cases.push_back(q6_short(1024, 512, 14, 0, 16, 6143));
    auto too_few_invocations = q6_short(1024, 512, 14, 0, 16);
    too_few_invocations.max_wg_size = 63;
    cases.push_back(too_few_invocations);
    auto explicit_precision = q6_short(1024, 512, 14, 0, 16);
    explicit_precision.explicit_acc = true;
    cases.push_back(explicit_precision);
    auto batched_short = q6_short(1024, 512, 14, 0, 32);
    batched_short.batch2 = 2;
    cases.push_back(batched_short);
    auto overlapping_short = q6_short(1024, 512, 14, 0, 16);
    overlapping_short.overlap = true;
    cases.push_back(overlapping_short);
    auto subgroup_short = q6_short(1024, 512, 14, 0, 0);
    subgroup_short.subgroup = true;
    cases.push_back(subgroup_short);
    for (const auto [batch2, batch3] : {std::pair{1, 1},
                                        {1, 7},
                                        {1, 8},
                                        {1, 9},
                                        {2, 3},
                                        {2, 4},
                                        {4, 2},
                                        {7, 1},
                                        {8, 1},
                                        {9, 1},
                                        {0, 8},
                                        {8, 0},
                                        {-1, 8},
                                        {8, -1}})
        cases.push_back({GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, 64, 32, batch2, batch3});
    // The expected mode/grid are explicit boundaries, independent of the production predicate.
    const auto q8 = [](int64_t k, int64_t m, int64_t n, unsigned mode, uint32_t grid = 0) {
        return Case{GGML_TYPE_Q8_0, GGML_TYPE_F32, GGML_TYPE_F32, k, m, n, 1, 1, false, false, mode, grid};
    };
    cases.push_back(q8(5120, 10240, 128, 2, 640));
    cases.push_back(q8(5120, 10176, 128, 0, 1272));
    cases.push_back(q8(5120, 8192, 160, 2, 640));
    cases.push_back(q8(5120, 8192, 159, 0, 1280));
    cases.push_back(q8(5120, 10241, 128, 0, 1284));
    cases.push_back(q8(5088, 10240, 128, 0, 1280));
    cases.push_back(q8(5121, 10240, 128, 0));
    cases.push_back(q8(5120, 16384, 96, 0, 1536));
    cases.push_back(q8(5120, 10240, 4, 0));
    cases.push_back(q8(5120, 48, 128, 0, 8));
    cases.push_back(q8(2304, 1024, 128, 2, 64));
    cases.push_back(q8(2304, 3072, 128, 2, 192));
    cases.push_back(q8(3072, 2304, 128, 2, 144));
    cases.push_back(q8(3104, 2304, 128, 0, 288));
    cases.push_back(q8(3072, 2240, 128, 0, 280));
    cases.push_back(q8(3072, 2304, 160, 0, 360));
    cases.push_back(q8(2304, 384, 128, 1, 48));
    cases.push_back(q8(2304, 384, 127, 0, 48));
    cases.push_back(q8(2272, 384, 128, 0, 48));
    cases.push_back(q8(2304, 416, 128, 0, 52));
    cases.push_back(q8(2304, 1088, 128, 0, 136));
    cases.push_back(q8(2336, 3072, 128, 0, 384));
    cases.push_back(q8(2304, 3072, 129, 0, 480));
    cases.push_back(q8(2304, 3072, 64, 0, 192));
    cases.push_back(q8(10240, 320, 128, 1, 40));
    cases.push_back(q8(10208, 320, 128, 0, 40));
    cases.push_back(q8(10240, 384, 128, 0, 48));
    cases.push_back(q8(10240, 320, 127, 0, 40));
    const auto q8_pairs = [&](int64_t k, int64_t m, int64_t n, unsigned mode, uint32_t grid, uint32_t shared_bytes) {
        auto input = q8(k, m, n, mode, grid);
        input.shared_bytes = shared_bytes;
        cases.push_back(input);
    };
    for (const int64_t n : {64, 95, 128}) {
        const uint32_t columns = (n + 31) / 32;
        q8_pairs(320, 10240, n, 2, 160 * columns, 6144);
        q8_pairs(640, 2560, n, 2, 40 * columns, 6144);
        q8_pairs(10240, 320, n, 1, 10 * columns, 4096);
        q8_pairs(2560, 640, n, 1, 20 * columns, 4096);
    }
    for (const auto [k, m, groups] : {std::tuple{2560, 6144, 384},
                                      {2560, 10240, 640},
                                      {2560, 12288, 768},
                                      {6144, 2560, 160},
                                      {6144, 5120, 320},
                                      {5120, 6144, 384}}) {
        q8_pairs(k, m, 128, 2, groups, 6144);
    }
    q8_pairs(6144, 5120, 128, 1, 640, 6143);
    q8_pairs(6144, 5120, 128, 0, 640, 4095);
    q8_pairs(6144, 5120, 127, 0, 640, 6144);
    q8_pairs(6112, 5120, 128, 0, 640, 6144);
    q8_pairs(6144, 5184, 128, 0, 648, 6144);
    q8_pairs(320, 10240, 95, 1, 960, 6143);
    q8_pairs(320, 10240, 95, 0, 960, 4095);
    q8_pairs(320, 10240, 63, 0, 640, 6144);
    q8_pairs(320, 10240, 129, 0, 1600, 6144);
    q8_pairs(320, 10241, 95, 0, 963, 6144);
    auto long_k_batched = q8(10240, 320, 128, 0, 80);
    long_k_batched.batch2 = 2;
    cases.push_back(long_k_batched);
    auto long_k_excluded = q8(10240, 320, 128, 0);
    long_k_excluded.overlap = true;
    cases.push_back(long_k_excluded);
    long_k_excluded.overlap = false;
    long_k_excluded.subgroup = true;
    cases.push_back(long_k_excluded);
    auto short_batched = q8(2304, 3072, 128, 0, 768);
    short_batched.batch2 = 2;
    cases.push_back(short_batched);
    auto excluded = q8(5120, 10240, 128, 0);
    excluded.batch2 = 2;
    cases.push_back(excluded);
    excluded.batch2 = 1;
    excluded.batch3 = 2;
    cases.push_back(excluded);
    excluded.batch3 = 1;
    excluded.overlap = true;
    cases.push_back(excluded);
    excluded.overlap = false;
    excluded.subgroup = true;
    cases.push_back(excluded);
    excluded.subgroup = false;
    excluded.right = GGML_TYPE_F16;
    cases.push_back(excluded);
    excluded.right = GGML_TYPE_F32;
    excluded.output = GGML_TYPE_F16;
    cases.push_back(excluded);
    cases.push_back(q8(5120, 10240, 128, 2));
    supported_type_controls(cases);
    // Both scalar and vectorized inputs straddle the K=8 threshold.
    // Equivalent vectorized shapes must share their pipeline on each side.
    for (const int64_t k : {4, 7, 8, 9, 12, 16}) {
        for (const bool subgroup : {false, true}) {
            cases.push_back({GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, k, 64, 32, 1, 1, false, subgroup});
        }
    }
    for (const auto right : {GGML_TYPE_F32, GGML_TYPE_F16})
        for (const auto result : {GGML_TYPE_F32, GGML_TYPE_F16})
            cases.push_back({GGML_TYPE_Q6_K, right, result, 256, 512, 32});
    cases.push_back({GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, 512, 32, 1, 1, true});
    cases.push_back({GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, 512, 32, 1, 1, false, true});
    for (int64_t batches : {INT64_MAX, int64_t(0), int64_t(-1)})
        cases.push_back(
            {GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, INT64_MAX - 63, INT64_MAX, INT64_MAX, batches});
    for (int64_t m : {1, 4, 64, 65})
        cases.push_back({GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, 256, m, 32});
    const auto bf16 = [](int64_t k, int64_t m, int64_t n, unsigned tile, uint32_t grid = 0) {
        return Case{GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_F32, k, m, n, 1, 1, false, false, 0, grid, tile};
    };
    cases.push_back(bf16(10240, 4, 4, 0));
    cases.push_back(bf16(10240, 4, 5, 4, 1));
    cases.push_back(bf16(10240, 4, 32, 4, 1));
    cases.push_back(bf16(10240, 4, 96, 4, 3));
    cases.push_back(bf16(10240, 4, 109, 4, 4));
    cases.push_back(bf16(10240, 4, 128, 4, 4));
    cases.push_back(bf16(10240, 4, 129, 0, 5));
    cases.push_back(bf16(10240, 3, 128, 0, 4));
    cases.push_back(bf16(10240, 5, 128, 0, 4));
    cases.push_back(bf16(10239, 4, 128, 0, 4));
    cases.push_back(bf16(10241, 4, 128, 0, 4));
    cases.push_back(bf16(2560, 1, 128, 0, 4));
    auto bf16_fallback = bf16(10240, 4, 128, 0);
    bf16_fallback.batch2 = 2;
    cases.push_back(bf16_fallback);
    bf16_fallback.batch2 = 1;
    bf16_fallback.batch3 = 2;
    cases.push_back(bf16_fallback);
    bf16_fallback.batch3 = 1;
    bf16_fallback.overlap = true;
    cases.push_back(bf16_fallback);
    bf16_fallback.overlap = false;
    bf16_fallback.subgroup = true;
    cases.push_back(bf16_fallback);
    bf16_fallback.subgroup = false;
    bf16_fallback.right = GGML_TYPE_F16;
    cases.push_back(bf16_fallback);
    bf16_fallback.right = GGML_TYPE_F32;
    bf16_fallback.output = GGML_TYPE_F16;
    cases.push_back(bf16_fallback);
    const auto f32 = [](int64_t k, int64_t m, int64_t n, uint32_t shared, bool packed) {
        Case test{GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, k, m, n};
        test.shared_bytes = shared;
        test.packed_half = packed;
        test.expected_grid_x = uint32_t((m + 31) / 32 * ((n + 31) / 32));
        return test;
    };
    cases.push_back(f32(4608, 64, 19, 8191, false));
    cases.push_back(f32(4608, 64, 19, 8192, true));
    cases.push_back(f32(4608, 64, 33, 8192, true));
    cases.push_back(f32(4608, 64, 128, 8192, true));
    cases.push_back(f32(4608, 64, 129, 8192, false));
    cases.push_back(f32(4604, 64, 64, 8192, false));
    cases.push_back(f32(4608, 68, 64, 8192, false));
    cases.push_back(f32(2304, 128, 128, 8192, true));
    cases.push_back(f32(2048, 256, 128, 8192, true));
    cases.push_back(f32(2560, 512, 128, 8192, true));
    cases.push_back(f32(2560, 48, 64, 8192, true));
    cases.push_back(f32(5120, 48, 128, 8192, true));
    cases.push_back(f32(2560, 52, 64, 8192, false));
    const auto four_rows = [&](int64_t k, int64_t n, uint32_t shared, bool packed) {
        auto test = f32(k, 4, n, shared, packed);
        test.expected_small_m = 4;
        test.packed_direct = packed && n >= 97;
        return test;
    };
    cases.push_back(four_rows(10240, 19, 4607, false));
    cases.push_back(four_rows(10240, 19, 4608, true));
    cases.push_back(four_rows(10240, 96, 4608, true));
    cases.push_back(four_rows(10240, 97, 4608, true));
    cases.push_back(four_rows(10240, 128, 4608, true));
    auto unaligned = four_rows(10240, 128, 4608, false);
    unaligned.source_byte_offset = 4;
    cases.push_back(unaligned);
    cases.push_back(four_rows(10240, 129, 4608, false));
    cases.push_back(four_rows(10236, 128, 4608, false));
    for (const auto rows : {2, 3}) {
        for (const auto columns : {19, 128}) {
            auto partial_rows = f32(10240, rows, columns, 4608, false);
            partial_rows.expected_small_m = 4;
            partial_rows.expected_grid_x = CEIL_DIV(columns, 32);
            cases.push_back(partial_rows);
        }
    }
    const auto bf16_half = [&](int64_t k, int64_t m, int64_t n, uint32_t shared, bool packed) {
        auto test = m == 4 ? four_rows(k, n, shared, packed) : f32(k, m, n, shared, packed);
        test.left = GGML_TYPE_BF16;
        return test;
    };
    cases.push_back(bf16_half(10240, 4, 19, 4607, false));
    cases.push_back(bf16_half(10240, 4, 19, 4608, true));
    cases.push_back(bf16_half(10240, 4, 96, 4608, true));
    cases.push_back(bf16_half(10240, 4, 97, 4608, true));
    cases.push_back(bf16_half(10240, 4, 128, 4608, true));
    cases.push_back(bf16_half(10240, 4, 15, 4608, false));
    cases.push_back(bf16_half(10240, 320, 128, 8191, false));
    cases.push_back(bf16_half(10240, 320, 128, 8192, true));
    cases.push_back(bf16_half(10240, 316, 128, 8192, false));
    const auto bf16_guarded_edges = [&](int64_t columns) {
        auto test = bf16_half(8192, 260, columns, 8192, true);
        test.packed_guarded_edges = true;
        return test;
    };
    cases.push_back(bf16_half(8192, 260, 15, 8192, false));
    for (const auto columns : {16, 17, 32, 33}) {
        cases.push_back(bf16_guarded_edges(columns));
    }
    cases.push_back(bf16_half(8192, 260, 64, 8192, true));
    for (const auto columns : {84, 96, 97, 112, 127}) {
        cases.push_back(bf16_guarded_edges(columns));
    }
    cases.push_back(bf16_half(8192, 260, 97, 8191, false));
    cases.push_back(bf16_half(8192, 260, 128, 8191, false));
    cases.push_back(bf16_half(8192, 260, 128, 8192, true));
    cases.push_back(bf16_half(8192, 260, 129, 8192, false));
    for (const auto columns : {61, 128}) {
        auto wide = bf16_half(8192, 260, columns, 24576, true);
        wide.packed_guarded_edges = columns == 61;
        wide.packed_wide_columns = true;
        wide.expected_grid_x = 9 * CEIL_DIV(columns, 64);
        wide.max_wg_size = wide.max_workgroup_x = 128;
        cases.push_back(wide);

        auto fallback = wide;
        fallback.packed_wide_columns = false;
        fallback.expected_grid_x = 9 * CEIL_DIV(columns, 32);
        fallback.shared_bytes = 24575;
        cases.push_back(fallback);
        fallback.shared_bytes = 24576;
        fallback.max_wg_size = 127;
        cases.push_back(fallback);
        fallback.max_wg_size = 128;
        fallback.max_workgroup_x = 127;
        cases.push_back(fallback);
    }
    auto nearby_columns = bf16_guarded_edges(62);
    nearby_columns.shared_bytes = 24576;
    cases.push_back(nearby_columns);
    for (const auto [k, m] : {std::pair{2048, 64}, {2048, 128}, {256, 8192}}) {
        cases.push_back(bf16_half(k, m, 32, 8192, false));
        auto partial = bf16_half(k, m, 61, 8192, true);
        partial.packed_guarded_edges = true;
        cases.push_back(partial);
        cases.push_back(bf16_half(k, m, 96, 8192, true));
        cases.push_back(bf16_half(k, m, 128, 8192, true));
        cases.push_back(bf16_half(k, m, 129, 8192, false));
    }
    cases.push_back(bf16_half(2048, 64, 61, 8191, false));
    cases.push_back(bf16_half(2560, 128, 64, 8192, true));
    cases.push_back(bf16_half(2560, 48, 64, 8192, true));
    cases.push_back(bf16_half(2560, 512, 128, 8192, true));
    cases.push_back(bf16_half(2304, 384, 64, 8192, true));
    cases.push_back(bf16_half(2304, 384, 128, 8191, false));
    cases.push_back(bf16_half(2304, 384, 128, 8192, true));
    cases.push_back(bf16_half(2304, 384, 127, 8192, false));
    for (const auto rows : {24, 32}) {
        auto narrow = bf16_half(2304, rows, 128, 8192, true);
        narrow.packed_guarded_edges = rows == 24;
        narrow.expected_grid_x = 4;
        narrow.max_wg_size = narrow.max_workgroup_x = 64;
        cases.push_back(narrow);
        auto fallback = narrow;
        fallback.packed_half = fallback.packed_guarded_edges = false;
        fallback.shared_bytes = 8191;
        cases.push_back(fallback);
        fallback.shared_bytes = 8192;
        for (const auto columns : {64, 127, 129}) {
            fallback.n = columns;
            fallback.expected_grid_x = CEIL_DIV(columns, 32);
            cases.push_back(fallback);
        }
        fallback.n = 128;
        fallback.expected_grid_x = 4;
        for (const auto k : {2240, 2368}) {
            fallback.k = k;
            cases.push_back(fallback);
        }
        fallback.k = 2304;
        fallback.source_byte_offset = 4;
        cases.push_back(fallback);
        fallback.source_byte_offset = 0;
        fallback.overlap = true;
        cases.push_back(fallback);
        fallback.overlap = false;
        fallback.batch2 = 2;
        fallback.expected_grid_x = 8;
        cases.push_back(fallback);
        fallback.batch2 = 1;
        fallback.expected_grid_x = 0;
        fallback.subgroup = true;
        cases.push_back(fallback);
    }
    for (const auto rows : {23, 28, 33})
        cases.push_back(bf16_half(2304, rows, 128, 8192, false));
    const auto bf16_tail = [&](int64_t n, uint32_t shared, uint32_t columns_per_lane) {
        auto test = bf16_half(10240, 320, n, shared, columns_per_lane != 0);
        test.packed_short_columns_per_lane = columns_per_lane;
        return test;
    };
    cases.push_back(bf16_tail(5, 5119, 0));
    cases.push_back(bf16_tail(5, 5120, 1));
    cases.push_back(bf16_tail(8, 5120, 1));
    cases.push_back(bf16_tail(9, 6143, 0));
    cases.push_back(bf16_tail(9, 6144, 2));
    cases.push_back(bf16_tail(15, 6144, 2));
    cases.push_back(bf16_tail(16, 6144, 2));
    cases.push_back(bf16_half(10240, 320, 17, 8192, true));
    auto unaligned_tail = bf16_tail(5, 5120, 0);
    unaligned_tail.source_byte_offset = 4;
    cases.push_back(unaligned_tail);
    auto overlapping_tail = bf16_tail(5, 5120, 0);
    overlapping_tail.overlap = true;
    cases.push_back(overlapping_tail);
    auto batched_tail = bf16_tail(5, 5120, 0);
    batched_tail.batch2 = 2;
    batched_tail.expected_grid_x = 20;
    cases.push_back(batched_tail);
    cases.push_back(bf16_half(10240, 316, 5, 6144, false));
    const auto short_dense = [&](ggml_type type, int64_t k, int64_t m, int64_t n, uint32_t shared, bool packed) {
        auto test = f32(k, m, n, shared, packed);
        test.left = type;
        test.packed_short_columns_per_lane = packed ? 2 : 0;
        return test;
    };
    cases.push_back(short_dense(GGML_TYPE_F32, 4608, 64, 5, 6144, true));
    auto decode_dense = short_dense(GGML_TYPE_F32, 4608, 64, 4, 6144, false);
    decode_dense.expected_grid_x = 0;
    cases.push_back(decode_dense);
    cases.push_back(short_dense(GGML_TYPE_F32, 4608, 64, 15, 6144, true));
    cases.push_back(short_dense(GGML_TYPE_F32, 4608, 64, 16, 8192, true));
    cases.push_back(short_dense(GGML_TYPE_F32, 4608, 64, 14, 6143, false));
    cases.push_back(short_dense(GGML_TYPE_F32, 2304, 128, 14, 6144, true));
    cases.push_back(short_dense(GGML_TYPE_BF16, 2304, 24, 14, 6144, true));
    cases.push_back(short_dense(GGML_TYPE_BF16, 2304, 32, 9, 6144, true));
    cases.push_back(short_dense(GGML_TYPE_BF16, 2304, 384, 16, 6144, true));
    cases.push_back(short_dense(GGML_TYPE_BF16, 2304, 384, 17, 8192, false));
    cases.push_back(short_dense(GGML_TYPE_BF16, 2304, 384, 14, 6143, false));
    cases.push_back(short_dense(GGML_TYPE_BF16, 2304, 28, 14, 6144, false));
    cases.push_back(short_dense(GGML_TYPE_BF16, 2368, 24, 14, 6144, false));
    auto unaligned_dense = short_dense(GGML_TYPE_BF16, 2304, 24, 14, 8192, false);
    unaligned_dense.source_byte_offset = 4;
    cases.push_back(unaligned_dense);
    auto overlapping_dense = short_dense(GGML_TYPE_F32, 4608, 64, 14, 8192, false);
    overlapping_dense.overlap = true;
    cases.push_back(overlapping_dense);
    auto packed_fallback = f32(4608, 64, 64, 8192, false);
    packed_fallback.overlap = true;
    cases.push_back(packed_fallback);
    packed_fallback.overlap = false;
    packed_fallback.batch2 = 2;
    packed_fallback.expected_grid_x = 8;
    cases.push_back(packed_fallback);
    packed_fallback.batch2 = 1;
    packed_fallback.expected_grid_x = 0;
    packed_fallback.subgroup = true;
    cases.push_back(packed_fallback);
    for (const auto & transition : std::vector<Case>{{GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, 64, 31},
                                                     {GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, 64, 32},
                                                     {GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, 65, 32},
                                                     {GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F32, 255, 64, 32},
                                                     {GGML_TYPE_Q4_K, GGML_TYPE_F32, GGML_TYPE_F32, 256, 64, 32}})
        cases.push_back(transition);
    exercise(cases, output);
    std::reverse(cases.begin(), cases.end());
    exercise(cases, {});
    using Key = ggml_webgpu_mul_mat_pipeline_key;
    Key scalar{}, paired{}, wide{};
    paired.shared_mode = Key::quant_shared_mode::half_pairs;
    wide.shared_mode = Key::quant_shared_mode::half_pairs_m8;
    BICORE_CHECK(!(scalar == paired) && !(scalar == wide) && !(paired == wide));
    Key q4_zero_key{}, q4_k_key{};
    q4_zero_key.src0_type = GGML_TYPE_Q4_0;
    q4_k_key.src0_type = GGML_TYPE_Q4_K;
    q4_zero_key.shared_mode = q4_k_key.shared_mode = Key::quant_shared_mode::half_pairs_m8;
    q4_zero_key.dense_q4_shared_k4 = q4_k_key.dense_q4_shared_k4 = true;
    BICORE_CHECK(!(q4_zero_key == q4_k_key));
    auto q4_zero_pairs = q4_zero_key;
    q4_zero_pairs.dense_q4_shared_k4 = false;
    BICORE_CHECK(!(q4_zero_key == q4_zero_pairs));
    Key q2_pairs{}, q2_k4{}, q2_m128{};
    q2_pairs.src0_type = q2_k4.src0_type = q2_m128.src0_type = GGML_TYPE_Q2_0;
    q2_pairs.shared_mode = q2_k4.shared_mode = Key::quant_shared_mode::half_pairs_m8;
    q2_m128.shared_mode = Key::quant_shared_mode::half_pairs_q2_m128;
    q2_k4.dense_q2_shared_k4 = true;
    BICORE_CHECK(!(q2_pairs == q2_k4) && !(q2_k4 == q2_m128) && !(q2_k4 == q4_zero_key));
    auto q2_m128_k4 = q2_m128;
    q2_m128_k4.dense_q2_shared_k4 = true;
    BICORE_CHECK(!(q2_m128 == q2_m128_k4) && !(q2_k4 == q2_m128_k4));
    std::cout << "matrix factory/dispatch cases passed: " << cases.size() << " in each order\n";
}
} // namespace matrix_cases
