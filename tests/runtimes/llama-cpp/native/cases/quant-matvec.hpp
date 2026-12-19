// Current complete-header Q4/Q6 recording. Historical before/after byte oracles
// remain in the separate frozen tests; no factory or selector is reconstructed.
#include <source_location>

namespace q4_current {

static size_t checks = 0;
static void require(bool condition, const char * message) {
    ++checks;
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Fixture {
    ggml_tensor a{}, x{}, dst{}, ids{};
    uint32_t min_sg = 16, max_sg = 16, max_wg = 256;
    bool subgroups = true, dot = false, indexed = false;
    unsigned post = 0;
    std::string vendor = "mesa";

    Fixture(ggml_type type = GGML_TYPE_Q4_0, int64_t k = 1536, int64_t m = 4096) {
        a.type = type;
        x.type = dst.type = GGML_TYPE_F32;
        a.ne[0] = x.ne[0] = k;
        a.ne[1] = dst.ne[0] = m;
        x.ne[1] = dst.ne[1] = 1;
        for (int axis = 2; axis < 4; ++axis) {
            a.ne[axis] = x.ne[axis] = dst.ne[axis] = 1;
        }
    }

    template <class Context> Context context() {
        Context result{};
        result.src0 = &a;
        result.src1 = &x;
        result.src2 = indexed ? &ids : nullptr;
        result.dst = &dst;
        result.max_wg_size = max_wg;
        result.supports_subgroups = subgroups;
        result.min_subgroup_size = min_sg;
        result.max_subgroup_size = max_sg;
        result.supports_dot_product = dot;
        result.vendor = vendor;
        result.matvec_epilogue = static_cast<typename Context::matvec_post_op>(post);
        return result;
    }

    bool eligible(bool mmvq = false, bool overlap = false) {
        return ggml_webgpu_q4_matvec_subgroup_eligible(context<ggml_webgpu_shader_lib_context>(), mmvq, overlap);
    }
    uint32_t select(bool mmvq = false, bool overlap = false) {
        return ggml_webgpu_q4_matvec_subgroup_size(context<ggml_webgpu_shader_lib_context>(), mmvq, overlap);
    }
};

static ggml_webgpu_shader_lib * new_library;
static ggml_webgpu_shader_lib * scalar_library;

static void factory(Fixture & f, bool selected, bool overlap, const std::filesystem::path & output) {
    // Subgroup capability is immutable for a device/cache. Do not reuse a
    // subgroup device cache to simulate a different, scalar-only device.
    auto & selected_library = f.subgroups ? *new_library : *scalar_library;
    const auto current =
        selected_library.get_mul_mat_vec_pipeline(f.context<ggml_webgpu_shader_lib_context>(), overlap, false);
    const auto repeated =
        selected_library.get_mul_mat_vec_pipeline(f.context<ggml_webgpu_shader_lib_context>(), overlap, false);
    require(current.pipeline.Get()->id == repeated.pipeline.Get()->id,
            "Repeated effective key uses the same pipeline object");
    const auto after = std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(current.context);
    require(bool(after), "Actual current factory decisions");
    const auto key =
        ggml_webgpu_shader_lib::make_mul_mat_vec_key(f.context<ggml_webgpu_shader_lib_context>(), overlap, false);
    require(after->wg_size == key.workgroup_size && after->vec_size == 1 && key.src_overlap == overlap,
            "Current factory follows its effective key and scalar layout");
    require((current.name.find("_src_overlap") != std::string::npos) == overlap,
            "Current shader variant preserves the requested binding layout");
    if (selected) {
        require(after->wg_size == 128 && after->outputs_per_wg == 4 * (128 / f.min_sg),
                "Four rows per independent subgroup in WG128");
        require(current.name.find("_independent_sg" + std::to_string(f.min_sg) + "_wg128") != std::string::npos,
                "Distinct actual profile label");
        require(current.pipeline.Get()->code.find("workgroupBarrier(") == std::string::npos,
                "Independent main does not use workgroup barriers");
        const auto dtype = f.a.type == GGML_TYPE_Q4_0 ? "q4_0" : "q4_k";
        if (!output.empty()) {
            std::ofstream(output / (std::string(dtype) + "-sg" + std::to_string(f.min_sg) + ".wgsl"))
                << current.pipeline.Get()->code;
        }
    } else {
        if (f.a.type == GGML_TYPE_Q4_0 || f.a.type == GGML_TYPE_Q4_K) {
            require(after->logical_subgroup_size == 0 && after->requested_subgroup_size == 0,
                    "Unsupported Q4 admission must not select a subgroup pipeline");
        }
    }
    for (const uint32_t dimension : {65535u, 64u}) {
        const auto grid =
            production_dispatch(f.context<ggml_webgpu_shader_lib_context>(), dimension, overlap, std::nullopt, 0, 4);
        const uint64_t groups =
            (f.dst.ne[0] + after->outputs_per_wg - 1) / after->outputs_per_wg * f.dst.ne[2] * f.dst.ne[3];
        if (!(grid[0] <= dimension && grid[1] <= dimension && uint64_t(grid[0]) * grid[1] >= groups)) {
            std::cerr << "dispatch type=" << ggml_type_name(f.a.type) << " k=" << f.a.ne[0] << " m=" << f.a.ne[1]
                      << " subgroup=" << f.min_sg << " dot=" << f.dot << " expected groups=" << groups
                      << " actual=" << grid[0] << 'x' << grid[1] << '\n';
        }
        require(grid[0] <= dimension && grid[1] <= dimension && uint64_t(grid[0]) * grid[1] >= groups,
                "Actual host helper covers every output group with bounded rectangle");
    }
}

static void short_workgroups(const std::filesystem::path & output) {
    using mode = ggml_webgpu_mul_mat_vec_pipeline_key::subgroup_mode_kind;
    for (const auto [k, m, width] :
         {std::tuple{256, 1536, 32u}, {256, 1537, 32u}, {256, 2560, 32u}, {512, 1536, 64u}, {1024, 1536, 128u}}) {
        Fixture f(GGML_TYPE_Q4_0, k, m);
        const auto context = f.context<ggml_webgpu_shader_lib_context>();
        const auto pipeline = new_library->get_mul_mat_vec_pipeline(context, false, false);
        const auto decisions = std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(pipeline.context);
        require(decisions->wg_size == width && decisions->outputs_per_wg == 4, "Short Q4_0 uses fewer lanes");
        auto key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(context, false, false);
        require(key.subgroup_mode == mode::single_block_q4_0, "Short cooperative Q4_0 skips the block loop");
        require(pipeline.name.ends_with("_single_block"), "Short Q4_0 profile label identifies the specialization");
        key.subgroup_mode = mode::legacy;
        const auto legacy = new_library->prepare_mul_mat_vec_pipeline(context, key);
        require(legacy.pipeline.Get()->id != pipeline.pipeline.Get()->id,
                "Single-block Q4_0 and the generic loop have distinct keys at the same width");
        factory(f, false, false, {});
        if (!output.empty()) {
            std::ofstream(output / ("q4_0-short-wg" + std::to_string(width) + ".wgsl"))
                << pipeline.pipeline.Get()->code;
        }
    }
    Fixture f(GGML_TYPE_Q4_0, 256, 1536);
    const auto eligible = f.context<ggml_webgpu_shader_lib_context>();
    if (!output.empty()) {
        // Compile the previous workgroup geometry from the same source and bindings.
        auto baseline = ggml_webgpu_shader_lib::make_mul_mat_vec_key(eligible, false, false);
        baseline.subgroup_mode = mode::legacy;
        baseline.workgroup_size = WEBGPU_MUL_MAT_VEC_WG_SIZE;
        std::ofstream(output / "q4_0-short-wg256.wgsl")
            << new_library->prepare_mul_mat_vec_pipeline(eligible, baseline).pipeline.Get()->code;
    }
    require(ggml_webgpu_q4_0_short_workgroup(eligible, true, false) == 256, "Short Q4_0 excludes MMVQ");
    for (const auto [type, k, width] : {std::tuple{GGML_TYPE_Q4_0, 256, 64u},
                                        {GGML_TYPE_Q4_K, 512, 64u},
                                        {GGML_TYPE_Q4_K, 2048, 128u},
                                        {GGML_TYPE_Q4_K, 4096, 256u}}) {
        Fixture mmvq(type, k, 1536);
        mmvq.vendor = "intel";
        mmvq.dot = true;
        const auto context = mmvq.context<ggml_webgpu_shader_lib_context>();
        const auto key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(context, false, false);
        const auto pipeline = new_library->get_mul_mat_vec_pipeline(context, false, false);
        const auto decisions = std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(pipeline.context);
        require(key.use_mmvq && key.subgroup_mode == mode::legacy && decisions->logical_subgroup_size == 0 &&
                    decisions->wg_size == width,
                "MMVQ uses upstream row sizing without the single-block or independent Q4 paths");
    }
    require(ggml_webgpu_q4_0_short_workgroup(eligible, false, true) == 256, "Short Q4_0 excludes overlap");
    const auto overlap = ggml_webgpu_shader_lib::make_mul_mat_vec_key(eligible, true, false);
    require(overlap.subgroup_mode == mode::legacy, "Overlapping Q4_0 uses the generic block loop");
    f.max_sg = 64;
    f.x.ne[2] = f.dst.ne[2] = 2;
    require(ggml_webgpu_q4_0_short_workgroup(f.context<ggml_webgpu_shader_lib_context>(), false, false) == 64,
            "Short Q4_0 keeps full subgroups and supports valid broadcast");
    f.dst.ne[2] = 3;
    require(ggml_webgpu_q4_0_short_workgroup(f.context<ggml_webgpu_shader_lib_context>(), false, false) == 256,
            "Short Q4_0 excludes incompatible broadcast");
}

size_t run(ggml_webgpu_shader_lib & library, ggml_webgpu_shader_lib & scalar, const std::filesystem::path & output) {
    new_library = &library;
    scalar_library = &scalar;
    if (!output.empty()) {
        std::filesystem::create_directories(output);
    }
    short_workgroups(output);
    for (const auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        for (const uint32_t sg : {16u, 32u}) {
            for (const int64_t k : {1024, 1536, 2048, 2560, 4096}) {
                for (const int64_t m : {4096, 4097, 12288}) {
                    Fixture f(type, k, m);
                    f.min_sg = f.max_sg = sg;
                    require(f.eligible() && f.select() == sg, "Guarded shape selects its advertised fixed width");
                    factory(f, true, false, output);
                }
            }
            for (const int64_t k : {-1, 0, 992, 1025, 4097, 17664}) {
                Fixture f(type, k);
                f.min_sg = f.max_sg = sg;
                require(!f.eligible() && f.select() == 0, "K boundary and partial-block rejection");
            }
            for (const int64_t k : {4352, 5120, 10240, 17408}) {
                for (const int64_t m : {2560, 2561, 5120, 17408}) {
                    Fixture f(type, k, m);
                    f.min_sg = f.max_sg = sg;
                    require(f.eligible() && f.select() == sg, "Long K complete blocks admitted");
                    factory(f, true, false, output);
                }
                Fixture below(type, k, 2559);
                require(!below.eligible(), "Long K row boundary");
                for (int tensor = 0; tensor < 3; ++tensor)
                    for (int axis = 2; axis < 4; ++axis) {
                        Fixture b(type, k, 2560);
                        (tensor == 0 ? b.a : tensor == 1 ? b.x : b.dst).ne[axis] = 2;
                        require(!b.eligible(), "Long K requires all six batch axes one");
                    }
                Fixture b(type, k, 2560);
                b.a.ne[2] = 2;
                b.x.ne[2] = b.dst.ne[2] = 4;
                require(!b.eligible(), "Long K broadcast remains canonical");
            }
            {
                Fixture edge(type, type == GGML_TYPE_Q4_0 ? 4128 : 4352, 2560);
                require(edge.eligible(), "First long complete block");
            }
            {
                Fixture edge(type, type == GGML_TYPE_Q4_0 ? 17440 : 17664, 2560);
                require(!edge.eligible(), "First complete block after maximum");
            }
            for (const int64_t m :
                 std::array<int64_t, 5>{-1, 0, 4095, int64_t(UINT32_MAX) - 126, int64_t(UINT32_MAX) + 1}) {
                Fixture f(type, 2048, m);
                require(!f.eligible() && f.select() == 0, "M boundary and padded u32 rejection");
            }
            Fixture largest(type, 2048, int64_t(UINT32_MAX) - 127);
            require(largest.eligible(), "Same maximum row bound as the existing Q8 path");
            for (int which = 0; which < 16; ++which) {
                Fixture f(type, 2048);
                f.min_sg = f.max_sg = sg;
                switch (which) {
                case 0:
                    f.x.type = GGML_TYPE_F16;
                    break;
                case 1:
                    f.dst.type = GGML_TYPE_F16;
                    break;
                case 2:
                    f.indexed = true;
                    break;
                case 3:
                    f.post = 1;
                    break;
                case 4:
                    f.x.ne[0]--;
                    break;
                case 5:
                    f.dst.ne[0]--;
                    break;
                case 6:
                    f.x.ne[1] = 2;
                    break;
                case 7:
                    f.dst.ne[1] = 2;
                    break;
                case 8:
                    f.a.ne[2] = 0;
                    break;
                case 9:
                    f.a.ne[3] = -1;
                    break;
                case 10:
                    f.x.ne[2] = f.dst.ne[2] = 0;
                    break;
                case 11:
                    f.x.ne[3] = f.dst.ne[3] = int64_t(UINT32_MAX) + 1;
                    break;
                case 12:
                    f.a.ne[2] = 3;
                    f.x.ne[2] = f.dst.ne[2] = 4;
                    break;
                case 13:
                    f.x.ne[3] = 2;
                    break;
                case 14:
                    f.x.ne[2] = f.dst.ne[2] = UINT32_MAX;
                    break;
                case 15:
                    f.max_wg = 127;
                    break;
                }
                require(!f.eligible() && f.select() == 0, "Dtype, shape, batch, device and graph exclusions");
            }
            Fixture f(type, 2048);
            require(!f.eligible(true) && !f.eligible(false, true), "MMVQ and overlap rejection");
            for (int axis = 2; axis < 4; ++axis) {
                Fixture b(type, 2048);
                b.min_sg = b.max_sg = sg;
                b.a.ne[axis] = 2;
                b.x.ne[axis] = b.dst.ne[axis] = 4;
                require(b.eligible(), "Broadcast batch accepted within u32 bound");
                factory(b, true, false, output);
            }
        }
        for (const auto & widths : {std::pair{4u, 4u}, std::pair{8u, 8u}, std::pair{64u, 64u}, std::pair{8u, 32u}}) {
            Fixture f(type, 2048);
            f.min_sg = widths.first;
            f.max_sg = widths.second;
            require(f.eligible() && f.select() == 0, "Shape eligibility does not fabricate a fixed subgroup width");
            factory(f, false, false, output);
        }
        for (const int64_t k : {768, 17664}) {
            Fixture f(type, k);
            require(f.select() == 0, "Out-of-range complete blocks keep old selection");
            factory(f, false, false, output);
        }
        Fixture small(type, 2048, 4095);
        factory(small, false, false, output);
        Fixture mmvq(type, 2048);
        mmvq.vendor = "intel";
        mmvq.dot = true;
        factory(mmvq, false, false, output);
        Fixture overlap(type, 2048);
        factory(overlap, false, true, output);
        Fixture scalar(type, 2048);
        scalar.subgroups = false;
        require(scalar.select() == 0, "Subgroup capability required by width policy");
        factory(scalar, false, false, output);
    }
    for (const int64_t k : {7680, 8192, 10752}) {
        Fixture f(GGML_TYPE_Q4_K, k, 2048);
        for (const uint32_t sg : {16u, 32u}) {
            f.min_sg = f.max_sg = sg;
            require(f.eligible() && f.select() == sg, "Q4_K at M=2048 admits complete blocks within the new K bounds");
            factory(f, true, false, {});
        }

        auto variable = f.context<ggml_webgpu_shader_lib_context>();
        variable.min_subgroup_size = 8;
        require(ggml_webgpu_q4_requested_subgroup_size(variable, false, false) == 0,
                "Q4_K at M=2048 requires explicit control for a variable width");
        variable.subgroup_size_control_enabled = true;
        require(ggml_webgpu_q4_requested_subgroup_size(variable, false, false) == 16,
                "Q4_K at M=2048 uses the existing requested S16 policy");
    }
    for (const int64_t k : {7424, 7681, 10751, 11008}) {
        Fixture f(GGML_TYPE_Q4_K, k, 2048);
        require(!f.eligible() && f.select() == 0, "Q4_K at M=2048 rejects K outside the bounds or with partial blocks");
    }
    for (const int64_t m : {2047, 2049, 2080, 2559}) {
        Fixture f(GGML_TYPE_Q4_K, 7680, m);
        require(!f.eligible() && f.select() == 0, "Q4_K below the old long-K M floor only admits M=2048");
    }
    {
        Fixture f(GGML_TYPE_Q4_K, 7680, 2048);
        require(!f.eligible(true) && !f.eligible(false, true), "Q4_K at M=2048 rejects MMVQ and overlap");
        f.x.ne[1] = f.dst.ne[1] = 2;
        require(!f.eligible(), "Q4_K at M=2048 requires a single input column");
        f.x.ne[1] = f.dst.ne[1] = 1;
        f.a.ne[2] = f.x.ne[2] = f.dst.ne[2] = 2;
        require(!f.eligible(), "Q4_K at M=2048 requires singleton batches");
        f.a.ne[2] = f.x.ne[2] = f.dst.ne[2] = 1;
        f.post = 1;
        require(!f.eligible(), "Q4_K at M=2048 rejects epilogues");
    }
    // The newly admitted ordinary singleton-batch shapes use the existing
    // independent shader and keep all unrelated guard and device policies.
    for (const auto [type, k, m] : {std::tuple{GGML_TYPE_Q4_0, 7680, 2048}, std::tuple{GGML_TYPE_Q4_0, 2048, 2048},
                                    std::tuple{GGML_TYPE_Q4_K, 2048, 2048}, std::tuple{GGML_TYPE_Q4_0, 2048, 1536},
                                    std::tuple{GGML_TYPE_Q4_0, 4096, 1536}}) {
        for (const uint32_t sg : {16u, 32u}) {
            Fixture f(type, k, m);
            f.min_sg = f.max_sg = sg;
            require(f.eligible() && f.select() == sg, "Measured Q4 shape uses its fixed width");
            factory(f, true, false, {});
            require(!f.eligible(true) && !f.eligible(false, true), "Q4 shape rejects MMVQ and overlap");
            for (int which = 0; which < 8; ++which) {
                Fixture rejected(type, k, m);
                switch (which) {
                case 0:
                    rejected.x.type = GGML_TYPE_F16;
                    break;
                case 1:
                    rejected.dst.type = GGML_TYPE_F16;
                    break;
                case 2:
                    rejected.indexed = true;
                    break;
                case 3:
                    rejected.post = 1;
                    break;
                case 4:
                    rejected.x.ne[1] = rejected.dst.ne[1] = 2;
                    break;
                case 5:
                    rejected.max_wg = 127;
                    break;
                case 6:
                    rejected.dst.ne[0] = m - 1;
                    break;
                case 7:
                    rejected.x.ne[0]--;
                    break;
                }
                require(!rejected.eligible(), "Measured Q4 shape preserves ordinary admission exclusions");
            }
            for (int axis = 2; axis < 4; ++axis) {
                Fixture batched(type, k, m);
                batched.a.ne[axis] = batched.x.ne[axis] = batched.dst.ne[axis] = 2;
                require(!batched.eligible(), "New admission excludes otherwise valid broadcast/batches");
            }
        }
        Fixture unsupported(type, k, m);
        unsupported.subgroups = false;
        require(unsupported.select() == 0, "New shape requires subgroup support");
        for (const auto [min_sg, max_sg] : {std::pair{8u, 8u}, std::pair{64u, 64u}, std::pair{8u, 32u}}) {
            Fixture variable(type, k, m);
            variable.min_sg = min_sg;
            variable.max_sg = max_sg;
            require(variable.eligible() && variable.select() == 0, "Fixed selection never fabricates a width");
        }
        for (const int64_t adjacent_m : {m - 1, m + 1}) {
            Fixture adjacent(type, k, adjacent_m);
            require(!adjacent.eligible(), "New shape does not admit neighboring row counts");
        }
    }
    // Fixed-width 512-row admission is intentionally unavailable to requested16.
    for (const uint32_t sg : {16u, 32u}) {
        Fixture f(GGML_TYPE_Q4_0, 2048, 512);
        f.min_sg = f.max_sg = sg;
        require(!f.eligible() && f.select() == sg, "Q4_0 512 rows is fixed-width only");
        factory(f, true, false, {});
        require(!f.select(true, false) && !f.select(false, true), "MMVQ and source overlap fall back");
        for (const int axis : {2, 3}) {
            Fixture batched(GGML_TYPE_Q4_0, 2048, 512);
            batched.min_sg = batched.max_sg = sg;
            batched.a.ne[axis] = batched.x.ne[axis] = batched.dst.ne[axis] = 2;
            require(!batched.select(), "Both batch axes remain excluded");
        }
        for (const int64_t rows : {511, 513}) {
            Fixture other(GGML_TYPE_Q4_0, 2048, rows);
            other.min_sg = other.max_sg = sg;
            require(!other.select(), "Adjacent M stays on canonical path");
        }
        for (const int64_t k : {2016, 2080}) {
            Fixture other(GGML_TYPE_Q4_0, k, 512);
            other.min_sg = other.max_sg = sg;
            require(!other.select(), "Adjacent complete-block K stays canonical");
        }
        Fixture other_type(GGML_TYPE_Q4_K, 2048, 512);
        other_type.min_sg = other_type.max_sg = sg;
        require(!other_type.select(), "Q4_K 512 rows stays canonical");
        Fixture other_column(GGML_TYPE_Q4_0, 2048, 512);
        other_column.min_sg = other_column.max_sg = sg;
        other_column.x.ne[1] = other_column.dst.ne[1] = 2;
        require(!other_column.select(), "Multiple columns stay canonical");
        Fixture unsupported(GGML_TYPE_Q4_0, 2048, 512);
        unsupported.subgroups = false;
        require(!unsupported.select(), "Subgroup capability remains required");
    }
    for (const auto [type, k] :
         {std::pair{GGML_TYPE_Q4_0, 2016}, std::pair{GGML_TYPE_Q4_0, 2080}, std::pair{GGML_TYPE_Q4_0, 7648},
          std::pair{GGML_TYPE_Q4_0, 7712}, std::pair{GGML_TYPE_Q4_K, 1792}, std::pair{GGML_TYPE_Q4_K, 2304}}) {
        Fixture adjacent(type, k, 2048);
        require(!adjacent.eligible(), "New admission does not cover other complete K blocks");
    }
    for (const int64_t k : {2016, 2080, 4064, 4128}) {
        Fixture adjacent(GGML_TYPE_Q4_0, k, 1536);
        require(!adjacent.eligible(), "Narrow Q4_0 admission does not cover adjacent K blocks");
    }
    for (const int64_t k : {2048, 4096}) {
        Fixture other_type(GGML_TYPE_Q4_K, k, 1536);
        require(!other_type.eligible(), "Narrow M=1536 admission is specific to Q4_0");
    }
    for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (const auto sg : {8u, 16u, 32u, 64u}) {
            Fixture f(type, 2048);
            f.min_sg = f.max_sg = sg;
            require(!f.eligible() && f.select() == 0, "Other dtypes remain outside Q4 admission");
            factory(f, false, false, output);
        }
    }
    {
        Fixture f;
        auto c = f.context<ggml_webgpu_shader_lib_context>();
        c.src0 = nullptr;
        require(!ggml_webgpu_q4_matvec_subgroup_eligible(c, false, false), "Null weights rejected");
        c = f.context<ggml_webgpu_shader_lib_context>();
        c.src1 = nullptr;
        require(!ggml_webgpu_q4_matvec_subgroup_eligible(c, false, false), "Null input rejected");
        c = f.context<ggml_webgpu_shader_lib_context>();
        c.dst = nullptr;
        require(!ggml_webgpu_q4_matvec_subgroup_eligible(c, false, false), "Null output rejected");
    }
    return checks;
}

} // namespace q4_current
namespace q6_current {
static uint32_t select(const ggml_webgpu_shader_lib_context & context, bool indexed = false, bool mmvq = false,
                       bool overlap = false) {
    return ggml_webgpu_q4_short_workgroup(context, indexed, mmvq, overlap);
}
static size_t checks = 0;
static void require(bool value, std::source_location where = std::source_location::current()) {
    ++checks;
    if (!value) {
        throw std::runtime_error("Q6 short-workgroup contract failed at line " + std::to_string(where.line()));
    }
}

static ggml_tensor tensor(ggml_type type, int64_t k, int64_t m) {
    ggml_tensor t{};
    t.type = type;
    t.ne[0] = k;
    t.ne[1] = m;
    t.ne[2] = t.ne[3] = 1;
    return t;
}

size_t run(wgpu::Device device, wgpu::Instance instance, const std::filesystem::path & output) {
    std::filesystem::create_directories(output);
    ggml_tensor a = tensor(GGML_TYPE_Q6_K, 1024, 5), x = tensor(GGML_TYPE_F32, 1024, 1),
                dst = tensor(GGML_TYPE_F32, 5, 1), ids = tensor(GGML_TYPE_I32, 1, 1);
    for (uint32_t minimum : {4u, 8u, 16u, 32u, 64u, 128u}) {
        for (uint32_t maximum : {4u, 8u, 16u, 32u, 64u, 128u}) {
            if (minimum > maximum) {
                continue;
            }
            auto state = std::make_shared<ggml_webgpu_optional::DeviceGeneration>();
            ggml_webgpu_shader_lib current(device, instance, state);
            ggml_webgpu_shader_lib_context after{};
            after.src0 = &a;
            after.src1 = &x;
            after.dst = &dst;
            after.supports_subgroups = true;
            after.max_wg_size = 256;
            after.min_subgroup_size = minimum;
            after.max_subgroup_size = maximum;
            // Return to both short widths after long fallback and reverse order.
            for (int64_t k : {256, 512, 768, 1024, 1280, 2048, 2304, 4096, 4352, 7680, 10752, 2048, 1024, 2048}) {
                a.ne[0] = x.ne[0] = k;
                for (int64_t m : {1, 3, 4, 5, 257}) {
                    a.ne[1] = dst.ne[0] = m;
                    uint32_t expected = std::max(32u, maximum);
                    while (expected < uint32_t(k / 16)) {
                        expected *= 2;
                    }
                    if (k > 4096) {
                        expected = 256;
                    }
                    require(select(after) == expected);
                    require(select(after, true) == 256);
                    auto selected = current.get_mul_mat_vec_pipeline(after, false, false);
                    auto decisions =
                        std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(selected.context);
                    require(decisions->wg_size == expected && decisions->outputs_per_wg == 4);
                    require(current.get_mul_mat_vec_pipeline(after, false, false).pipeline.Get()->id ==
                            selected.pipeline.Get()->id);
                    require(selected.pipeline.Get()->code.find("@workgroup_size(" + std::to_string(expected)) !=
                            std::string::npos);
                    if (minimum == 16 && maximum == 16) {
                        std::ofstream(output / ("q6-wg" + std::to_string(expected) + ".wgsl"))
                            << selected.pipeline.Get()->code;
                    }
                }
            }
            a.ne[0] = x.ne[0] = 1024;
            require(select(after, false, true) == 256);
            require(select(after, false, false, true) == 256);
            for (int64_t k : {0, 255, 257, 1023, 1025, 2047, 2049, 4097}) {
                a.ne[0] = x.ne[0] = k;
                require(select(after) == 256);
            }
            a.ne[0] = x.ne[0] = 1024;
            for (int n : {2, 4}) {
                x.ne[1] = dst.ne[1] = n;
                require(select(after) == 256);
                require(std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(
                            current.get_mul_mat_vec_pipeline(after, false, false).context)
                            ->wg_size == 256);
            }
            x.ne[1] = dst.ne[1] = 1;
            require(std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(
                        current.get_mul_mat_vec_pipeline(after, true, false).context)
                        ->wg_size == 256);
            after.supports_dot_product = true;
            after.vendor = "intel";
            auto mmvq = current.get_mul_mat_vec_pipeline(after, false, false);
            require(ggml_webgpu_shader_lib::make_mul_mat_vec_key(after, false, false).use_mmvq);
            require(std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(mmvq.context)->wg_size == 64);
            require(mmvq.pipeline.Get()->code.find("#include") == std::string::npos);
            after.supports_dot_product = false;
            after.vendor = "";
            a.type = GGML_TYPE_Q4_K;
            require(ggml_webgpu_q4_short_workgroup(after, false, false, false) == std::max(64u, maximum));
            require(std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(
                        current.get_mul_mat_vec_pipeline(after, false, false).context)
                        ->wg_size == std::max(64u, maximum));
            a.type = GGML_TYPE_Q6_K;
            after.src2 = &ids;
            // Indexed admission is explicitly excluded even if the shared helper is called.
            require(select(after, true) == 256);
            after.src2 = nullptr;
        }
    }
    ggml_webgpu_shader_lib_context c{};
    c.src0 = &a;
    c.src1 = &x;
    c.dst = &dst;
    c.supports_subgroups = true;
    c.max_wg_size = 256;
    c.min_subgroup_size = 16;
    c.max_subgroup_size = 32;
    for (uint32_t bad : {0u, 3u, 129u}) {
        c.max_subgroup_size = bad;
        require(select(c) == 256);
    }
    c.max_subgroup_size = 32;
    c.max_wg_size = 32;
    require(select(c) == 256);
    c.max_wg_size = 256;
    c.supports_subgroups = false;
    require(select(c) == 256);
    c.supports_subgroups = true;
    x.ne[0] = 512;
    require(select(c) == 256);
    x.ne[0] = 1024;
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
        x.type = type;
        require(select(c) == 256);
    }
    x.type = GGML_TYPE_F32;
    dst.type = GGML_TYPE_F16;
    require(select(c) == 256);
    dst.type = GGML_TYPE_F32;
    a.ne[2] = 2;
    x.ne[2] = dst.ne[2] = 3;
    require(select(c) == 256);
    x.ne[2] = dst.ne[2] = 4;
    require(select(c) == 64);
    return checks;
}

static void packed_vec4(const std::filesystem::path & output) {
    enum class packet { scalar, packed4, packed8, vector8 };
    using mode = ggml_webgpu_mul_mat_vec_pipeline_key::subgroup_mode_kind;
    for (const uint32_t subgroup : {16u, 32u}) {
        auto ctx = recording_context();
        const auto check = [&](int64_t k, int64_t m, bool aligned, packet expected) {
            q4_current::Fixture fixture(GGML_TYPE_Q6_K, k, m);
            fixture.min_sg = fixture.max_sg = subgroup;
            auto input = fixture.context<ggml_webgpu_shader_lib_context>();
            const auto key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(input, false, aligned);
            const bool packed = expected != packet::scalar;
            const bool wide = expected == packet::packed8 || expected == packet::vector8;
            require(key.q6_packed_vec4 == packed);
            require((key.subgroup_mode == mode::packed_q6_k_r8) == (expected == packet::packed8));
            require((key.subgroup_mode == mode::vector_q6_k_r8) == (expected == packet::vector8));
            const uint32_t rows = (128u / subgroup) * (wide ? 8u : 4u);
            const auto pipeline = ctx->shader_lib->get_mul_mat_vec_pipeline(input, false, aligned);
            require((pipeline.name.find("_packed_vec4_") != std::string::npos) == packed);
            require((pipeline.name.find("_packed_vec4_r8_") != std::string::npos) == wide);
            require((pipeline.name.find("_vector_dot_") != std::string::npos) == (expected == packet::vector8));
            const auto & shape = *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(pipeline.context.get());
            require(shape.vec_size == 1 && shape.wg_size == 128 && shape.logical_subgroup_size == subgroup &&
                    shape.outputs_per_wg == rows);
            require(ctx->shader_lib->get_mul_mat_vec_pipeline(input, false, aligned).pipeline.Get() ==
                    pipeline.pipeline.Get());
            if (aligned) {
                for (const uint32_t offset : {0u, 16u}) {
                    require(production_dispatch(input, 65535, false, true, 0, offset) ==
                            std::array<uint32_t, 2>{uint32_t(CEIL_DIV(m, rows)), 1});
                }
                require(production_dispatch(input, 65535, false, true, 0, 4) ==
                        std::array<uint32_t, 2>{uint32_t(CEIL_DIV(m, 4u * (128u / subgroup))), 1});
            }
            if (wide) {
                require(!ggml_webgpu_shader_lib::make_mul_mat_vec_key(input, true, true).q6_packed_vec4);
                input.supports_dot_product = true;
                input.vendor = "intel";
                require(!ggml_webgpu_shader_lib::make_mul_mat_vec_key(input, false, true).q6_packed_vec4);
                input.supports_dot_product = false;
                input.min_subgroup_size = 16;
                input.max_subgroup_size = 32;
                input.subgroup_size_control_enabled = true;
                require(!ggml_webgpu_shader_lib::make_mul_mat_vec_key(input, false, true).q6_packed_vec4);
            }
            if (!output.empty() && k == 2560 && m == 8193) {
                std::ofstream shader(output / (pipeline.name + ".wgsl"));
                shader << pipeline.pipeline.Get()->code;
                require(bool(shader));
            }
            return pipeline.pipeline.Get();
        };
        require(check(2560, 8193, true, packet::packed4) != check(2560, 8193, false, packet::scalar));
        check(1536, 8192, true, packet::packed4);
        check(5120, 8192, true, packet::packed4);
        check(5376, 8192, true, packet::scalar);
        check(2560, 8191, true, packet::scalar);
        check(6144, 5119, true, packet::scalar);
        check(6144, 5120, true, packet::vector8);
        check(6144, 2560, true, subgroup == 32 ? packet::packed4 : packet::scalar);
        check(2560, 6144, true, subgroup == 32 ? packet::vector8 : packet::packed4);
        if (subgroup == 32) {
            check(19968, 6656, true, packet::packed8);
        }
    }
}

} // namespace q6_current

static void check_long_k_matvecs(ggml_webgpu_shader_lib & library, const std::filesystem::path & output) {
    for (const auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        q4_current::Fixture f(type, 19968, 6656);
        f.min_sg = f.max_sg = 32;
        auto c = f.context<ggml_webgpu_shader_lib_context>();
        const auto fixed = [type](const ggml_webgpu_shader_lib_context & context, bool overlap = false) {
            return type == GGML_TYPE_Q4_K ? ggml_webgpu_q4_matvec_subgroup_size(context, false, overlap)
                                          : ggml_webgpu_q6_matvec_subgroup_size(context, false, overlap);
        };
        BICORE_CHECK(fixed(c) == 32 && fixed(c, true) == 0);
        const auto pipeline = library.get_mul_mat_vec_pipeline(c, false, false);
        const auto & decisions = *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(pipeline.context.get());
        BICORE_CHECK(decisions.wg_size == 128 && decisions.outputs_per_wg == 16);
        BICORE_CHECK((production_dispatch(c, 65535, false, true, 0, 4) == std::array<uint32_t, 2>{416, 1}));
        BICORE_CHECK(pipeline.name.find("_independent_sg32_wg128") != std::string::npos);
        std::ofstream shader(output / (std::string(ggml_type_name(type)) + "-long-k-sg32.wgsl"));
        shader << pipeline.pipeline.Get()->code;
        BICORE_CHECK(bool(shader));

        c.min_subgroup_size = c.max_subgroup_size = 16;
        BICORE_CHECK(fixed(c) == 0);
        c.max_subgroup_size = 32;
        c.subgroup_size_control_enabled = true;
        BICORE_CHECK(fixed(c) == 0);
        BICORE_CHECK(ggml_webgpu_q4_requested_subgroup_size(c, false, false) == 0);
        BICORE_CHECK(ggml_webgpu_q6_requested_subgroup_size(c, false, false) == 0);
        c.min_subgroup_size = 32;
        f.a.ne[1] = f.dst.ne[0] = 6655;
        BICORE_CHECK(fixed(c) == 0);
        f.a.ne[1] = f.dst.ne[0] = 6656;
        f.a.ne[0] = f.x.ne[0] = 19712;
        BICORE_CHECK(fixed(c) == 0);
        f.a.ne[0] = f.x.ne[0] = 19968;
        f.x.ne[2] = f.dst.ne[2] = 2;
        BICORE_CHECK(fixed(c) == 0);
        f.x.ne[2] = f.dst.ne[2] = 1;
        f.a.ne[0] = f.x.ne[0] = 2048;
        f.a.ne[1] = f.dst.ne[0] = 4096;
        BICORE_CHECK(library.get_mul_mat_vec_pipeline(c, false, false).pipeline.Get() == pipeline.pipeline.Get());
    }
}

static void check_q4_packed_vec4(ggml_webgpu_shader_lib & library, const std::filesystem::path & output) {
    constexpr auto packed_mode = ggml_webgpu_mul_mat_vec_pipeline_key::subgroup_mode_kind::packed_q4_k;
    for (const auto [k, m, sg] : {std::tuple{4096, 6656, 16u},
                                  {19968, 6656, 32u},
                                  {5120, 17408, 16u},
                                  {5120, 17408, 32u},
                                  {17408, 5120, 16u},
                                  {17408, 5120, 32u},
                                  {4096, 2048, 16u},
                                  {4096, 2048, 32u},
                                  {2048, 8192, 16u},
                                  {2048, 8192, 32u},
                                  {2048, 12288, 16u},
                                  {2048, 12288, 32u}}) {
        q4_current::Fixture f(GGML_TYPE_Q4_K, k, m);
        f.min_sg = f.max_sg = sg;
        auto context = f.context<ggml_webgpu_shader_lib_context>();
        const auto & packed = library.get_mul_mat_vec_pipeline(context, false, true);
        const auto & scalar = library.get_mul_mat_vec_pipeline(context, false, false);
        BICORE_CHECK(packed.pipeline.Get() != scalar.pipeline.Get());
        BICORE_CHECK(library.get_mul_mat_vec_pipeline(context, false, true).pipeline.Get() == packed.pipeline.Get());
        BICORE_CHECK(packed.name.find("_packed_vec4_r8") != std::string::npos);
        const auto & shape = *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(packed.context.get());
        const uint32_t rows = 8 * (128 / sg);
        BICORE_CHECK(shape.logical_subgroup_size == sg && shape.outputs_per_wg == rows);
        const uint32_t groups = uint32_t(m) / rows;
        for (const uint32_t offset : {0u, 16u}) {
            BICORE_CHECK(
                (production_dispatch(context, 65535, false, true, 0, offset) == std::array<uint32_t, 2>{groups, 1}));
        }
        BICORE_CHECK(
            (production_dispatch(context, 65535, false, true, 0, 4) == std::array<uint32_t, 2>{2 * groups, 1}));
        const auto tiled = production_dispatch(context, 31, false, true);
        BICORE_CHECK(tiled[0] <= 31 && tiled[1] <= 31 && tiled[0] * tiled[1] >= groups);
        BICORE_CHECK(library.make_mul_mat_vec_key(context, true, true).subgroup_mode != packed_mode);
        if (k == 4096 && m == 2048) {
            if (!output.empty()) {
                std::ofstream shader(output / ("q4k-output-" + std::to_string(sg) + ".wgsl"));
                BICORE_CHECK(bool(shader << packed.pipeline.Get()->code));
            }
            auto varying = context;
            varying.min_subgroup_size = sg / 2;
            varying.subgroup_size_control_enabled = true;
            BICORE_CHECK(library.make_mul_mat_vec_key(varying, false, true).requested_subgroup_size == 0);
            const auto fallback = library.get_mul_mat_vec_pipeline(varying, false, true);
            BICORE_CHECK(fallback.name == "mul_mat_vec_q4_K_f32_sg_reduce");
            if (!output.empty()) {
                std::ofstream shader(output / ("q4k-output-stock-" + std::to_string(sg) + ".wgsl"));
                BICORE_CHECK(bool(shader << fallback.pipeline.Get()->code));
            }
        } else if (k == 2048) {
            auto varying = context;
            varying.min_subgroup_size = 8;
            varying.subgroup_size_control_enabled = true;
            const auto requested = library.make_mul_mat_vec_key(varying, false, true);
            BICORE_CHECK(requested.requested_subgroup_size == 16 && requested.subgroup_mode != packed_mode);
            if (!output.empty() && m == 8192) {
                const auto prefix = "Q4_K-sg" + std::to_string(sg);
                std::ofstream stock_shader(output / (prefix + "-stock.wgsl"));
                std::ofstream packed_shader(output / (prefix + "-packed8.wgsl"));
                BICORE_CHECK(bool(stock_shader << scalar.pipeline.Get()->code));
                BICORE_CHECK(bool(packed_shader << packed.pipeline.Get()->code));
            }
        }
        context.supports_dot_product = true;
        context.vendor = "intel";
        BICORE_CHECK(library.make_mul_mat_vec_key(context, false, true).subgroup_mode != packed_mode);
    }
    q4_current::Fixture f(GGML_TYPE_Q4_K, 4096, 6656);
    f.min_sg = f.max_sg = 32;
    BICORE_CHECK(library.make_mul_mat_vec_key(f.context<ggml_webgpu_shader_lib_context>(), false, true).subgroup_mode !=
                 packed_mode);
    for (const int64_t m : {8191, 12289}) {
        q4_current::Fixture adjacent(GGML_TYPE_Q4_K, 2048, m);
        adjacent.min_sg = adjacent.max_sg = 32;
        const auto context = adjacent.context<ggml_webgpu_shader_lib_context>();
        BICORE_CHECK(library.make_mul_mat_vec_key(context, false, true).subgroup_mode != packed_mode);
    }
}

static void check_dense_q2_matvecs(ggml_webgpu_shader_lib & library, const std::filesystem::path & output) {
    constexpr std::pair<int64_t, int64_t> shapes[] = {{5120, 6144},   {5120, 10240}, {5120, 12288}, {5120, 17408},
                                                      {5120, 248320}, {6144, 5120},  {17408, 5120}};
    for (const uint32_t sg : {16u, 32u}) {
        wgpu::ComputePipeline shared;
        for (const auto [k, m] : shapes) {
            q4_current::Fixture f(GGML_TYPE_Q2_0, k, m);
            for (auto * tensor : {&f.a, &f.x, &f.dst}) {
                tensor->nb[0] = ggml_type_size(tensor->type);
                tensor->nb[1] = ggml_row_size(tensor->type, tensor->ne[0]);
                tensor->nb[2] = tensor->nb[1] * tensor->ne[1];
                tensor->nb[3] = tensor->nb[2];
            }
            f.min_sg = f.max_sg = sg;
            const auto c = f.context<ggml_webgpu_shader_lib_context>();
            const auto key = [&](bool overlap = false) {
                return library.make_mul_mat_vec_key(f.context<ggml_webgpu_shader_lib_context>(), overlap, false);
            };
            const uint32_t rows = 4 * (128 / sg);
            const auto candidate = library.get_mul_mat_vec_pipeline(c, false, false);
            const auto & decisions =
                *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(candidate.context.get());
            BICORE_CHECK(decisions.logical_subgroup_size == sg && decisions.wg_size == 128 &&
                         decisions.outputs_per_wg == rows);
            BICORE_CHECK((production_dispatch(c, 65535, false) == std::array<uint32_t, 2>{uint32_t(m) / rows, 1}));
            if (shared) {
                BICORE_CHECK(shared.Get() == candidate.pipeline.Get());
            } else {
                shared = candidate.pipeline;
                std::ofstream shader(output / ("q2_0-dense-sg" + std::to_string(sg) + ".wgsl"));
                shader << shared.Get()->code;
                BICORE_CHECK(bool(shader));
            }

            BICORE_CHECK(key(true).subgroup_size == 0);
            f.max_wg = 127;
            BICORE_CHECK(key().subgroup_size == 0);
            f.max_wg = 256;
            f.indexed = true;
            BICORE_CHECK(key().subgroup_size == 0);
            f.indexed = false;
            f.subgroups = false;
            BICORE_CHECK(key().subgroup_size == 0);
            f.subgroups = true;
            f.x.ne[1] = f.dst.ne[1] = 2;
            BICORE_CHECK(key().subgroup_size == 0);
            f.x.ne[1] = f.dst.ne[1] = 1;
            f.x.ne[2] = f.dst.ne[2] = 2;
            BICORE_CHECK(key().subgroup_size == 0);
            f.x.ne[2] = f.dst.ne[2] = 1;
            ++f.a.nb[1];
            BICORE_CHECK(key().subgroup_size == 0);
            --f.a.nb[1];
            f.a.ne[1] = f.dst.ne[0] = m - 1;
            BICORE_CHECK(key().subgroup_size == 0);
            f.a.ne[1] = f.dst.ne[0] = m;
            f.min_sg = 16;
            f.max_sg = 32;
            auto variable = f.context<ggml_webgpu_shader_lib_context>();
            variable.subgroup_size_control_enabled = true;
            const auto fallback = library.get_mul_mat_vec_pipeline(variable, false, false);
            BICORE_CHECK(fallback.pipeline.Get() != candidate.pipeline.Get());
            const auto fallback_key = library.make_mul_mat_vec_key(variable, false, false);
            BICORE_CHECK(!fallback_key.subgroup_size && !fallback_key.requested_subgroup_size &&
                         fallback_key.workgroup_size == 256);
        }
    }
}

static void check_quantized_projection(ggml_webgpu_shader_lib & library, ggml_type type, int64_t k, int64_t m,
                                       bool independent = true) {
    for (const uint32_t sg : {16u, 32u}) {
        q4_current::Fixture f(type, k, m);
        for (auto * tensor : {&f.a, &f.x, &f.dst}) {
            tensor->nb[0] = ggml_type_size(tensor->type);
            tensor->nb[1] = ggml_row_size(tensor->type, tensor->ne[0]);
            tensor->nb[2] = tensor->nb[1] * tensor->ne[1];
            tensor->nb[3] = tensor->nb[2];
        }
        f.min_sg = f.max_sg = sg;
        const auto key = [&](bool overlap = false) {
            auto c = f.context<ggml_webgpu_shader_lib_context>();
            c.subgroup_size_control_enabled = true;
            return library.make_mul_mat_vec_key(c, overlap, false);
        };
        const auto c = f.context<ggml_webgpu_shader_lib_context>();
        const auto candidate = library.get_mul_mat_vec_pipeline(c, false, false);
        const auto & shape = *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(candidate.context.get());
        if (!independent) {
            const auto fallback = key();
            BICORE_CHECK(!fallback.subgroup_size && !fallback.requested_subgroup_size &&
                         fallback.workgroup_size == 256 && !shape.logical_subgroup_size);
            continue;
        }
        const uint32_t rows = (128 / sg) * 4;
        BICORE_CHECK(shape.logical_subgroup_size == sg && shape.wg_size == 128 && shape.outputs_per_wg == rows);
        BICORE_CHECK((production_dispatch(c, 65535, false) == std::array<uint32_t, 2>{uint32_t(m) / rows, 1}));
        BICORE_CHECK(library.get_mul_mat_vec_pipeline(c, false, false).pipeline.Get() == candidate.pipeline.Get());

        BICORE_CHECK(key(true).subgroup_size == 0);
        BICORE_CHECK(ggml_webgpu_quantized_projection_subgroup_size(c, true, false) == 0);
        f.max_wg = 127;
        BICORE_CHECK(key().subgroup_size == 0);
        f.max_wg = 256;
        f.indexed = true;
        BICORE_CHECK(key().subgroup_size == 0);
        f.indexed = false;
        f.subgroups = false;
        BICORE_CHECK(key().subgroup_size == 0);
        f.subgroups = true;
        ++f.a.nb[1];
        BICORE_CHECK(key().subgroup_size == 0);
        --f.a.nb[1];
        f.x.ne[2] = f.dst.ne[2] = 2;
        BICORE_CHECK(key().subgroup_size == 0);
        f.x.ne[2] = f.dst.ne[2] = 1;
        f.x.ne[1] = f.dst.ne[1] = 2;
        BICORE_CHECK(key().subgroup_size == 0);
        f.x.ne[1] = f.dst.ne[1] = 1;
        f.a.ne[1] = f.dst.ne[0] = m - 1;
        BICORE_CHECK(key().subgroup_size == 0);
        f.a.ne[1] = f.dst.ne[0] = m;
        f.min_sg = 16;
        f.max_sg = 32;
        const auto fallback = key();
        BICORE_CHECK(!fallback.subgroup_size && !fallback.requested_subgroup_size && fallback.workgroup_size == 256);
        BICORE_CHECK(library.get_mul_mat_vec_pipeline(f.context<ggml_webgpu_shader_lib_context>(), false, false)
                         .pipeline.Get() != candidate.pipeline.Get());
    }
}

static int run_quant_matvec_cases(int argc, char ** argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Expected shader directory");
        auto instance = wgpu::Instance::Acquire(new WGPUInstanceImpl);
        auto device = wgpu::Device::Acquire(new WGPUDeviceImpl);
        auto state = std::make_shared<ggml_webgpu_optional::DeviceGeneration>();
        ggml_webgpu_shader_lib library(device, instance, state);
        auto scalar_device = wgpu::Device::Acquire(new WGPUDeviceImpl);
        ggml_webgpu_shader_lib scalar(scalar_device, instance,
                                      std::make_shared<ggml_webgpu_optional::DeviceGeneration>());
        const size_t q4_checks = q4_current::run(library, scalar, argv[1]);
        const size_t q6_checks = q6_current::run(device, instance, argv[1]);
        q6_current::packed_vec4(argv[1]);
        check_long_k_matvecs(library, argv[1]);
        check_q4_packed_vec4(library, argv[1]);
        check_dense_q2_matvecs(library, argv[1]);
        check_quantized_projection(library, GGML_TYPE_Q5_K, 6656, 202048);
        check_quantized_projection(library, GGML_TYPE_Q5_K, 2304, 201024);
        for (const auto type : {GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS}) {
            check_quantized_projection(library, type, 2304, 1024);
            check_quantized_projection(library, type, 2304, 3072);
            check_quantized_projection(library, type, 3072, 2304);
        }
        check_quantized_projection(library, GGML_TYPE_IQ4_XS, 6656, 202048, false);
        check_quantized_projection(library, GGML_TYPE_IQ4_XS, 2304, 201024, false);
        BICORE_CHECK(q4_checks + q6_checks > 9000 && created > 100);
        std::cout << "{\"status\":\"passed\",\"checks\":" << q4_checks + q6_checks << ",\"pipelines\":" << created
                  << "}\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
