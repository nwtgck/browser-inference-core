#pragma once

namespace subgroup_cases {
struct Fixture : q4_current::Fixture {
    explicit Fixture(ggml_type type) : q4_current::Fixture(type, 2048, type == GGML_TYPE_Q8_0 ? 5120 : 4097) {}
    ggml_webgpu_shader_lib_context context(unsigned minimum, unsigned maximum, bool feature) {
        min_sg = minimum;
        max_sg = maximum;
        auto result = q4_current::Fixture::context<ggml_webgpu_shader_lib_context>();
        result.subgroup_size_control_enabled = feature;
        return result;
    }
};
static const ggml_webgpu_mul_mat_vec_shader_decisions & decisions(const webgpu_pipeline & pipeline) {
    BICORE_CHECK(pipeline.context != nullptr);
    return *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(pipeline.context.get());
}
static std::string without_size_control(std::string output) {
    // Compare emitted shader arithmetic across two current supported modes;
    // this never changes compiler inputs or reconstructs an upstream body.
    for (const std::string declaration : {"enable subgroup_size_control;\n", "@subgroup_size(16)\n"}) {
        const auto at = output.find(declaration);
        BICORE_CHECK(at != std::string::npos && output.find(declaration, at + declaration.size()) == std::string::npos);
        output.erase(at, declaration.size());
    }
    return output;
}
static void emit(const std::filesystem::path & output, const std::string & name, const webgpu_pipeline & pipeline) {
    std::ofstream file(output / name);
    file << pipeline.pipeline.Get()->code;
    BICORE_CHECK(bool(file));
}
static void requests(const std::filesystem::path & output) {
    for (const auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        Fixture f(type);
        if (type == GGML_TYPE_Q8_0)
            f.a.ne[0] = f.x.ne[0] = 6144;
        if (type == GGML_TYPE_Q6_K)
            f.a.ne[1] = f.dst.ne[0] = 2048;
        auto ctx = recording_context();
        auto & library = *ctx->shader_lib;
        for (unsigned width : {16u, 32u}) {
            const auto fixed = library.get_mul_mat_vec_pipeline(f.context(width, width, false), false, false);
            const auto before = std::tuple{created, pushes, waits};
            const auto enabled = library.get_mul_mat_vec_pipeline(f.context(width, width, true), false, false);
            BICORE_CHECK(enabled.pipeline.Get()->code == fixed.pipeline.Get()->code && enabled.name == fixed.name);
            BICORE_CHECK((std::tuple{created, pushes, waits} == before));
            emit(output, std::string(ggml_type_name(type)) + "-fixed-sg" + std::to_string(width) + ".wgsl", enabled);
        }
        auto requested_context = f.context(8, 32, true);
        const auto requested = library.get_mul_mat_vec_pipeline(requested_context, false, false);
        emit(output, std::string(ggml_type_name(type)) + "-requested.wgsl", requested);
        const auto fixed = library.get_mul_mat_vec_pipeline(f.context(16, 16, true), false, false);
        BICORE_CHECK(without_size_control(requested.pipeline.Get()->code) == fixed.pipeline.Get()->code);
        BICORE_CHECK(decisions(requested).logical_subgroup_size == 16 &&
                     decisions(requested).requested_subgroup_size == 16 && decisions(requested).outputs_per_wg == 32);
        const auto key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(requested_context, false, false);
        const auto before = std::tuple{created, pushes, waits};
        BICORE_CHECK(library.get_mul_mat_vec_pipeline(requested_context, false, false).pipeline.Get() ==
                     requested.pipeline.Get());
        BICORE_CHECK((std::tuple{created, pushes, waits} == before));
        auto canonical_context = requested_context;
        canonical_context.subgroup_size_control_enabled = false;
        const auto canonical = library.get_mul_mat_vec_pipeline(canonical_context, false, false);
        BICORE_CHECK((production_dispatch(requested_context, 65535, false) ==
                      std::array<uint32_t, 2>{uint32_t((f.dst.ne[0] + 31) / 32), 1}));
        inject = WGPUErrorType_Validation;
        BICORE_CHECK((production_dispatch(requested_context, 65535, false) ==
                      std::array<uint32_t, 2>{uint32_t((f.dst.ne[0] + 3) / 4), 1}));
        auto rejected_ctx = recording_context();
        auto & rejected = *rejected_ctx->shader_lib;
        inject = WGPUErrorType_Validation;
        const auto fallback = rejected.get_mul_mat_vec_pipeline(requested_context, false, false);
        BICORE_CHECK(fallback.pipeline.Get()->code == canonical.pipeline.Get()->code &&
                     fallback.name == canonical.name);
        BICORE_CHECK(decisions(fallback).logical_subgroup_size == 0 &&
                     decisions(fallback).requested_subgroup_size == 0 && decisions(fallback).outputs_per_wg == 4);
        const auto saved = std::tuple{created, pushes, waits};
        BICORE_CHECK(rejected.get_mul_mat_vec_pipeline(requested_context, false, false).pipeline.Get() ==
                     fallback.pipeline.Get());
        BICORE_CHECK((std::tuple{created, pushes, waits} == saved));
        if (type == GGML_TYPE_Q4_K) {
            f.a.ne[0] = f.x.ne[0] = 1024;
            BICORE_CHECK(ggml_webgpu_shader_lib::make_mul_mat_vec_key(requested_context, false, false) == key);
            const auto smaller = rejected.get_mul_mat_vec_pipeline(requested_context, false, false);
            const auto expected = library.get_mul_mat_vec_pipeline(canonical_context, false, false);
            BICORE_CHECK(decisions(smaller).wg_size == 64 &&
                         smaller.pipeline.Get()->code == expected.pipeline.Get()->code);
            BICORE_CHECK(pushes == std::get<1>(saved) && waits == std::get<2>(saved));
            f.a.ne[0] = f.x.ne[0] = 2048;
            BICORE_CHECK(rejected.get_mul_mat_vec_pipeline(requested_context, false, false).pipeline.Get() ==
                         fallback.pipeline.Get());
            BICORE_CHECK(pushes == std::get<1>(saved) && waits == std::get<2>(saved));
        }
        // Rejection is memoized by the optional request, while canonical
        // geometry must still be rebuilt from the new shape's own key.
        f.a.ne[0] = f.x.ne[0] = type == GGML_TYPE_Q4_0 ? 10240 : type == GGML_TYPE_Q4_K ? 17408 : 2560;
        BICORE_CHECK(ggml_webgpu_shader_lib::make_mul_mat_vec_key(requested_context, false, false) == key);
        const auto longer = rejected.get_mul_mat_vec_pipeline(requested_context, false, false);
        const auto expected = library.get_mul_mat_vec_pipeline(canonical_context, false, false);
        BICORE_CHECK(longer.pipeline.Get()->code == expected.pipeline.Get()->code && longer.name == expected.name);
        BICORE_CHECK(pushes == std::get<1>(saved) && waits == std::get<2>(saved));
        if (type == GGML_TYPE_Q6_K) {
            BICORE_CHECK(decisions(longer).wg_size == 256);
            f.a.ne[0] = f.x.ne[0] = 1536;
            BICORE_CHECK(rejected.get_mul_mat_vec_pipeline(requested_context, false, false).pipeline.Get() ==
                         fallback.pipeline.Get());
            BICORE_CHECK(pushes == std::get<1>(saved) && waits == std::get<2>(saved));
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_K) {
            for (int tensor = 0; tensor < 3; ++tensor) {
                for (int axis = 2; axis < 4; ++axis) {
                    auto & value = (tensor == 0 ? f.a : tensor == 1 ? f.x : f.dst).ne[axis];
                    value = 2;
                    BICORE_CHECK(ggml_webgpu_q4_requested_subgroup_size(requested_context, false, false) == 0);
                    value = 1;
                }
            }
            for (const auto range :
                 {std::pair{0u, 32u}, std::pair{16u, 16u}, std::pair{32u, 64u}, std::pair{4u, 8u}, std::pair{32u, 8u}})
                BICORE_CHECK(ggml_webgpu_q4_requested_subgroup_size(f.context(range.first, range.second, true), false,
                                                                    false) == 0);
            for (unsigned mutation = 0; mutation < 10; ++mutation) {
                Fixture bad(type);
                auto c = bad.context(8, 32, true);
                bool overlap = false, mmvq = false;
                switch (mutation) {
                case 0:
                    bad.a.ne[0] = bad.x.ne[0] = 1023;
                    break;
                case 1:
                    bad.a.ne[0] = bad.x.ne[0] = 4097;
                    break;
                case 2:
                    bad.a.ne[1] = bad.dst.ne[0] = 4095;
                    break;
                case 3:
                    bad.x.ne[1] = bad.dst.ne[1] = 2;
                    break;
                case 4:
                    bad.x.type = GGML_TYPE_F16;
                    break;
                case 5:
                    bad.dst.type = GGML_TYPE_F16;
                    break;
                case 6:
                    c.src2 = &bad.ids;
                    break;
                case 7:
                    c.max_wg_size = 64;
                    break;
                case 8:
                    overlap = true;
                    break;
                case 9:
                    mmvq = true;
                    break;
                }
                BICORE_CHECK(ggml_webgpu_q4_requested_subgroup_size(c, mmvq, overlap) == 0);
            }
        }
        BICORE_CHECK(futures.empty());
    }
}

// Keep both packet shapes in one cache. Long Q4_K rows use the same
// subgroup reduction but cover four rows per workgroup on Apple SG32.
static void q4_long_down(const std::filesystem::path & output) {
    auto ctx = recording_context();
    auto & library = *ctx->shader_lib;
    Fixture f(GGML_TYPE_Q4_K);
    f.a.ne[0] = f.x.ne[0] = 19968;
    f.a.ne[1] = f.dst.ne[0] = 6656;
    auto c = f.context(32, 32, false);
    c.vendor = "apple";
    c.max_workgroups_per_dim = 1664;
    c.mat_max_workgroup_x = 1024;
    const auto select = [&](const auto & input, bool aligned = true, bool overlap = false) {
        return library.get_mul_mat_vec_pipeline(input, overlap, aligned);
    };
    const auto chosen = select(c);
    const auto & plan = decisions(chosen);
    BICORE_CHECK(plan.logical_subgroup_size == 32 && plan.requested_subgroup_size == 0);
    BICORE_CHECK(plan.wg_size == 64 && plan.outputs_per_wg == 4);
    for (uint32_t offset : {0u, 16u}) {
        BICORE_CHECK((production_dispatch(c, 1664, false, true, 0, offset, 1024) == std::array<uint32_t, 2>{1664, 1}));
    }
    BICORE_CHECK((production_dispatch(c, 1664, false, true, 0, 4, 1024) == std::array<uint32_t, 2>{416, 1}));
    auto other = c;
    other.vendor.clear();
    const auto original = select(other);
    BICORE_CHECK(decisions(original).wg_size == 128 && decisions(original).outputs_per_wg == 32);
    const auto same = [&](const auto & pipe) { return pipe.pipeline.Get() == chosen.pipeline.Get(); };
    BICORE_CHECK(!same(original) && !same(select(c, false)) && !same(select(c, true, true)));
    other = c;
    other.max_workgroups_per_dim = 1663;
    BICORE_CHECK(select(other).pipeline.Get() == original.pipeline.Get());
    BICORE_CHECK((production_dispatch(other, 1663, false, true, 0, 0, 1024) == std::array<uint32_t, 2>{208, 1}));
    other = c;
    other.min_subgroup_size = 16;
    BICORE_CHECK(!same(select(other)));
    f.x.ne[2] = f.dst.ne[2] = 2;
    BICORE_CHECK(!same(select(c)));
    f.x.ne[2] = f.dst.ne[2] = 1;
    f.a.ne[0] = f.x.ne[0] = 19712;
    BICORE_CHECK(!same(select(c)));
    f.a.ne[0] = f.x.ne[0] = 19968;
    BICORE_CHECK(same(select(c)));
    emit(output, "q4_K-down-19968-6656.wgsl", chosen);
}

// Each specialization must have a distinct pipeline key. Exercise the
// ordinary encoder too, including a wrapped grid with a partial last row.
static void q4_complete_rows(const std::filesystem::path & output) {
    auto ctx = recording_context();
    auto & library = *ctx->shader_lib;
    std::vector<webgpu_pipeline> variants;
    for (const auto [k, m] : {std::pair{4096, 2048}, std::pair{2048, 8192}, std::pair{2048, 12288}}) {
        Fixture f(GGML_TYPE_Q4_K);
        f.a.ne[0] = f.x.ne[0] = k;
        f.a.ne[1] = f.dst.ne[0] = m;
        auto c = f.context(32, 32, false);
        c.vendor = "apple";
        c.mat_max_workgroup_x = 1024;
        c.max_workgroups_per_dim = 65535;
        const auto select = [&](const auto & input, bool aligned = true, bool overlap = false) {
            return library.get_mul_mat_vec_pipeline(input, overlap, aligned);
        };
        const auto chosen = select(c);
        const auto & plan = decisions(chosen);
        BICORE_CHECK(plan.logical_subgroup_size == 32 && plan.wg_size == 64 && plan.outputs_per_wg == 4);
        BICORE_CHECK(plan.requested_subgroup_size == 0);
        const auto same = [&](const auto & pipe) { return pipe.pipeline.Get() == chosen.pipeline.Get(); };
        for (const auto & other : variants) {
            BICORE_CHECK(!same(other));
        }
        variants.push_back(chosen);
        const auto groups = uint32_t(m) / plan.outputs_per_wg;
        BICORE_CHECK((production_dispatch(c, 65535, false, true, 0, 16, 1024) == std::array<uint32_t, 2>{groups, 1}));
        emit(output, "q4_K-full-" + std::to_string(k) + "-" + std::to_string(m) + ".wgsl", chosen);

        // Verification uses a temporary single-column key. It must retain
        // four subgroups and a 32-row grid after widening the inputs.
        f.x.ne[1] = f.dst.ne[1] = 4;
        bool created = false;
        const auto verification = library.get_qwen4_verification_projection_pipeline(c, created);
        BICORE_CHECK(created && !same(verification) && decisions(verification).wg_size == 128 &&
                     decisions(verification).outputs_per_wg == 32);
        f.x.ne[1] = f.dst.ne[1] = 1;

        auto standard = c;
        standard.vendor.clear();
        const auto packet = select(standard);
        BICORE_CHECK(!same(packet) && decisions(packet).outputs_per_wg == 32);
        auto small = c;
        small.max_workgroups_per_dim = groups - 1;
        const auto wider = select(small);
        BICORE_CHECK(!same(wider) && decisions(wider).wg_size == 128 && decisions(wider).outputs_per_wg == 32);
        BICORE_CHECK((production_dispatch(small, groups - 1, false, true, 0, 16, 1024) ==
                      std::array<uint32_t, 2>{uint32_t(m) / 32, 1}));
        // Force a partial final row while fitting both axes, even at M=12288.
        constexpr uint32_t limit = 23;
        small.max_workgroups_per_dim = limit;
        BICORE_CHECK(select(small).pipeline.Get() == packet.pipeline.Get());
        const uint32_t packet_groups = uint32_t(m) / 32;
        const auto tiled = production_dispatch(small, limit, false, true, 0, 16, 1024);
        const uint32_t height = (packet_groups + limit - 1) / limit;
        BICORE_CHECK(tiled[0] <= limit && tiled[1] <= limit && tiled[0] * tiled[1] > packet_groups);
        BICORE_CHECK(tiled[1] == height && tiled[0] == (packet_groups + height - 1) / height);
        small = c;
        small.mat_max_workgroup_x = 64;
        BICORE_CHECK(select(small).pipeline.Get() == packet.pipeline.Get());
        auto narrow = c;
        narrow.min_subgroup_size = narrow.max_subgroup_size = 16;
        BICORE_CHECK(decisions(select(narrow)).outputs_per_wg == 64);
        narrow.max_subgroup_size = 32;
        BICORE_CHECK(!same(select(narrow)) && !same(select(c, false)) && !same(select(c, true, true)));
        f.x.ne[2] = f.dst.ne[2] = 2;
        BICORE_CHECK(!same(select(c)));
        f.x.ne[2] = f.dst.ne[2] = 1;
        f.a.ne[1] = f.dst.ne[0] = m + 1;
        BICORE_CHECK(!same(select(c)));
        f.a.ne[1] = f.dst.ne[0] = m;
        BICORE_CHECK(same(select(c)));
    }
}

// Check that ordinary paired Q6_K gets the same four-row grid on cold
// dispatch and lookup. Raw storage and smaller device limits keep their tiles.
static void q6_two_rows(const std::filesystem::path & output) {
    auto ctx = recording_context();
    for (const int64_t m : {12288, 248320}) {
        Fixture f(GGML_TYPE_Q6_K);
        f.a.ne[0] = f.x.ne[0] = 2048;
        f.a.ne[1] = f.dst.ne[0] = m;
        auto c = f.context(32, 32, false);
        c.vendor = "apple";
        c.mat_max_workgroup_x = 1024;
        c.paired_q6_storage = true;
        const uint32_t groups = uint32_t(m) / 4;
        c.max_workgroups_per_dim = groups;
        const auto select = [&](const auto & input) {
            return ctx->shader_lib->get_mul_mat_vec_pipeline(input, false, true);
        };
        const auto chosen = select(c);
        const auto & plan = decisions(chosen);
        BICORE_CHECK(plan.logical_subgroup_size == 32 && plan.wg_size == 64 && plan.outputs_per_wg == 4);
        BICORE_CHECK((production_dispatch(c, groups, false, true, 0, 16, 1024) == std::array<uint32_t, 2>{groups, 1}));
        emit(output, "q6_K-two-" + std::to_string(m) + ".wgsl", chosen);
        auto other = c;
        other.max_workgroups_per_dim = groups - 1;
        const auto fallback = select(other);
        const uint32_t old_rows = m == 12288 ? 16 : 32;
        BICORE_CHECK(decisions(fallback).wg_size == 128 && decisions(fallback).outputs_per_wg == old_rows);
        BICORE_CHECK((production_dispatch(other, groups - 1, false, true, 0, 16, 1024) ==
                      std::array<uint32_t, 2>{uint32_t(m) / old_rows, 1}));
        other = c;
        other.mat_max_workgroup_x = 64;
        BICORE_CHECK(select(other).pipeline.Get() == chosen.pipeline.Get());
        other.mat_max_workgroup_x = 63;
        BICORE_CHECK(decisions(select(other)).wg_size == 128);
        other = c;
        other.paired_q6_storage = false;
        BICORE_CHECK(decisions(select(other)).wg_size == 128);
        other = c;
        other.vendor.clear();
        BICORE_CHECK(decisions(select(other)).wg_size == 128);
        f.a.ne[1] = f.dst.ne[0] = m - 4;
        BICORE_CHECK(decisions(select(c)).wg_size == 128);
        f.a.ne[1] = f.dst.ne[0] = m;
        f.x.ne[2] = f.dst.ne[2] = 2;
        BICORE_CHECK(select(c).pipeline.Get() != chosen.pipeline.Get());
        f.x.ne[2] = f.dst.ne[2] = 1;
        BICORE_CHECK(select(c).pipeline.Get() == chosen.pipeline.Get());
    }
}

static void q4_narrow_requests() {
    for (const auto [type, k, m] : {std::tuple{GGML_TYPE_Q4_0, 7680, 2048}, std::tuple{GGML_TYPE_Q4_0, 2048, 2048},
                                    std::tuple{GGML_TYPE_Q4_K, 2048, 2048}, std::tuple{GGML_TYPE_Q4_0, 2048, 1536},
                                    std::tuple{GGML_TYPE_Q4_0, 4096, 1536}}) {
        Fixture f(type);
        f.a.ne[0] = f.x.ne[0] = k;
        f.a.ne[1] = f.dst.ne[0] = m;
        auto ctx = recording_context();
        auto & library = *ctx->shader_lib;
        auto requested_context = f.context(8, 32, true);
        BICORE_CHECK(ggml_webgpu_q4_requested_subgroup_size(requested_context, false, false) == 16);
        const auto requested = library.get_mul_mat_vec_pipeline(requested_context, false, false);
        BICORE_CHECK(decisions(requested).requested_subgroup_size == 16 &&
                     decisions(requested).logical_subgroup_size == 16 && decisions(requested).outputs_per_wg == 32);
        const auto saved = std::tuple{created, pushes, waits};
        BICORE_CHECK(library.get_mul_mat_vec_pipeline(requested_context, false, false).pipeline.Get() ==
                     requested.pipeline.Get());
        BICORE_CHECK((std::tuple{created, pushes, waits} == saved));
        const auto fixed = library.get_mul_mat_vec_pipeline(f.context(16, 16, false), false, false);
        BICORE_CHECK(without_size_control(requested.pipeline.Get()->code) == fixed.pipeline.Get()->code);
        BICORE_CHECK(requested.pipeline.Get() != fixed.pipeline.Get());
        auto canonical_context = requested_context;
        canonical_context.subgroup_size_control_enabled = false;
        BICORE_CHECK(ggml_webgpu_q4_requested_subgroup_size(canonical_context, false, false) == 0);
        const auto canonical = library.get_mul_mat_vec_pipeline(canonical_context, false, false);
        BICORE_CHECK(decisions(canonical).logical_subgroup_size == 0 && decisions(canonical).outputs_per_wg == 4);
        auto rejected_ctx = recording_context();
        auto & rejected = *rejected_ctx->shader_lib;
        inject = WGPUErrorType_Validation;
        const auto fallback = rejected.get_mul_mat_vec_pipeline(requested_context, false, false);
        BICORE_CHECK(fallback.pipeline.Get()->code == canonical.pipeline.Get()->code &&
                     fallback.name == canonical.name);
        BICORE_CHECK(decisions(fallback).logical_subgroup_size == 0 &&
                     decisions(fallback).requested_subgroup_size == 0 && decisions(fallback).outputs_per_wg == 4);
        const auto rejected_saved = std::tuple{created, pushes, waits};
        BICORE_CHECK(rejected.get_mul_mat_vec_pipeline(requested_context, false, false).pipeline.Get() ==
                     fallback.pipeline.Get());
        BICORE_CHECK((std::tuple{created, pushes, waits} == rejected_saved));
        if (type == GGML_TYPE_Q4_K) {
            // A rejected optional key can recur with different canonical geometry.
            const auto key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(requested_context, false, false);
            f.a.ne[0] = f.x.ne[0] = 1024;
            f.a.ne[1] = f.dst.ne[0] = 4097;
            BICORE_CHECK(ggml_webgpu_shader_lib::make_mul_mat_vec_key(requested_context, false, false) == key);
            const auto expected = library.get_mul_mat_vec_pipeline(canonical_context, false, false);
            const auto shorter = rejected.get_mul_mat_vec_pipeline(requested_context, false, false);
            BICORE_CHECK(decisions(shorter).wg_size == 64 &&
                         shorter.pipeline.Get()->code == expected.pipeline.Get()->code);
            BICORE_CHECK(pushes == std::get<1>(rejected_saved) && waits == std::get<2>(rejected_saved));
            f.a.ne[0] = f.x.ne[0] = k;
            f.a.ne[1] = f.dst.ne[0] = m;
            BICORE_CHECK(rejected.get_mul_mat_vec_pipeline(requested_context, false, false).pipeline.Get() ==
                         fallback.pipeline.Get());
        }
        if (type == GGML_TYPE_Q4_0 && m == 1536) {
            // These two shapes share both the optional key and the canonical
            // shader. A cached rejection must not start another validation.
            const auto key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(requested_context, false, false);
            f.a.ne[0] = f.x.ne[0] = k == 2048 ? 4096 : 2048;
            BICORE_CHECK(ggml_webgpu_shader_lib::make_mul_mat_vec_key(requested_context, false, false) == key);
            const auto expected = library.get_mul_mat_vec_pipeline(canonical_context, false, false);
            const auto other = rejected.get_mul_mat_vec_pipeline(requested_context, false, false);
            BICORE_CHECK(other.pipeline.Get()->code == expected.pipeline.Get()->code && other.name == expected.name);
            BICORE_CHECK(pushes == std::get<1>(rejected_saved) && waits == std::get<2>(rejected_saved));
            f.a.ne[0] = f.x.ne[0] = k;
        }
        BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(requested_context, true, false));
        BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(requested_context, false, true));
        for (int axis = 2; axis < 4; ++axis) {
            f.a.ne[axis] = f.x.ne[axis] = f.dst.ne[axis] = 2;
            BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(requested_context, false, false));
            f.a.ne[axis] = f.x.ne[axis] = f.dst.ne[axis] = 1;
        }
        BICORE_CHECK(futures.empty());
    }
}

static void q4_512_requested(const std::filesystem::path & output) {
    Fixture f(GGML_TYPE_Q4_0);
    f.a.ne[0] = f.x.ne[0] = 2048;
    f.a.ne[1] = f.dst.ne[0] = 512;
    auto variable = f.context(8, 32, true);
    BICORE_CHECK(ggml_webgpu_q4_requested_subgroup_size(variable, false, false) == 16);
    const auto key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(variable, false, false);
    BICORE_CHECK(!key.subgroup_size && key.requested_subgroup_size == 16 && key.workgroup_size == 128);
    auto ctx = recording_context();
    auto & library = *ctx->shader_lib;
    const auto requested = library.get_mul_mat_vec_pipeline(variable, false, false);
    BICORE_CHECK(decisions(requested).logical_subgroup_size == 16 &&
                 decisions(requested).requested_subgroup_size == 16 && decisions(requested).outputs_per_wg == 32);
    BICORE_CHECK(requested.name.find("_requested16_independent_sg16_wg128") != std::string::npos);
    emit(output, "q4_0-512-requested.wgsl", requested);
    const auto saved = std::tuple{created, pushes, waits};
    BICORE_CHECK(library.get_mul_mat_vec_pipeline(variable, false, false).pipeline.Get() == requested.pipeline.Get());
    BICORE_CHECK((std::tuple{created, pushes, waits} == saved));
    const auto fixed16 = library.get_mul_mat_vec_pipeline(f.context(16, 16, true), false, false);
    const auto fixed32 = library.get_mul_mat_vec_pipeline(f.context(32, 32, true), false, false);
    BICORE_CHECK(fixed16.pipeline.Get() != requested.pipeline.Get() &&
                 fixed32.pipeline.Get() != requested.pipeline.Get());
    BICORE_CHECK(!decisions(fixed16).requested_subgroup_size && !decisions(fixed32).requested_subgroup_size);
    BICORE_CHECK(without_size_control(requested.pipeline.Get()->code) == fixed16.pipeline.Get()->code);
    BICORE_CHECK((production_dispatch(variable, 65535, false) == std::array<uint32_t, 2>{16, 1}));
    auto canonical_context = variable;
    canonical_context.subgroup_size_control_enabled = false;
    const auto canonical = library.get_mul_mat_vec_pipeline(canonical_context, false, false);
    BICORE_CHECK(decisions(canonical).requested_subgroup_size == 0 && decisions(canonical).outputs_per_wg == 4);
    auto rejected_ctx = recording_context();
    auto & rejected = *rejected_ctx->shader_lib;
    inject = WGPUErrorType_Validation;
    const auto fallback = rejected.get_mul_mat_vec_pipeline(variable, false, false);
    BICORE_CHECK(inject == WGPUErrorType_NoError && fallback.name == canonical.name &&
                 fallback.pipeline.Get()->code == canonical.pipeline.Get()->code);
    BICORE_CHECK(!decisions(fallback).requested_subgroup_size && decisions(fallback).outputs_per_wg == 4);
    const auto after_rejection = std::tuple{created, pushes, waits};
    BICORE_CHECK(rejected.get_mul_mat_vec_pipeline(variable, false, false).pipeline.Get() == fallback.pipeline.Get());
    BICORE_CHECK((std::tuple{created, pushes, waits} == after_rejection));
    inject = WGPUErrorType_Validation;
    BICORE_CHECK((production_dispatch(variable, 65535, false) == std::array<uint32_t, 2>{128, 1}));
    BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(variable, true, false));
    BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(variable, false, true));
    BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(canonical_context, false, false));
    for (const auto [min, max] :
         {std::pair{0u, 32u}, std::pair{16u, 16u}, std::pair{32u, 64u}, std::pair{4u, 8u}, std::pair{32u, 8u}}) {
        auto invalid = f.context(min, max, true);
        BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(invalid, false, false));
    }
    for (const int64_t rows : {511, 513}) {
        f.a.ne[1] = f.dst.ne[0] = rows;
        BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(variable, false, false));
    }
    f.a.ne[1] = f.dst.ne[0] = 512;
    for (const int64_t k : {2016, 2080}) {
        f.a.ne[0] = f.x.ne[0] = k;
        BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(variable, false, false));
    }
    f.a.ne[0] = f.x.ne[0] = 2048;
    for (int tensor = 0; tensor < 3; ++tensor)
        for (int axis = 2; axis < 4; ++axis) {
            auto & dimension = (tensor == 0 ? f.a : tensor == 1 ? f.x : f.dst).ne[axis];
            dimension = 2;
            BICORE_CHECK(!ggml_webgpu_q4_requested_subgroup_size(variable, false, false));
            dimension = 1;
        }
    BICORE_CHECK(futures.empty());
}

static void q6(const std::filesystem::path & output) {
    Fixture f(GGML_TYPE_Q6_K);
    f.a.ne[1] = f.dst.ne[0] = 2048;
    auto ctx = recording_context();
    auto & library = *ctx->shader_lib;
    for (const auto width : {16u, 32u}) {
        auto c = f.context(width, width, true);
        const auto first = library.get_mul_mat_vec_pipeline(c, false, false);
        for (int64_t k : {1536, 1792, 2048}) {
            f.a.ne[0] = f.x.ne[0] = k;
            const auto current = library.get_mul_mat_vec_pipeline(c, false, false);
            BICORE_CHECK(current.pipeline.Get() == first.pipeline.Get());
            BICORE_CHECK(decisions(current).logical_subgroup_size == width && decisions(current).wg_size == 128);
            BICORE_CHECK(
                (production_dispatch(c, 65535, false) == std::array<uint32_t, 2>{2048u / (4u * (128u / width)), 1}));
        }
    }
    auto c = f.context(8, 32, true);
    for (int64_t k : {1280, 1535, 1536, 1537, 1792, 2047, 2048, 2049, 2560, 10751, 10752, 11008}) {
        for (int64_t m : {2047, 2048, 2049, 65536}) {
            f.a.ne[0] = f.x.ne[0] = k;
            f.a.ne[1] = f.dst.ne[0] = m;
            const bool eligible = k >= 1536 && k <= 10752 && k % 256 == 0 && m >= 2048;
            BICORE_CHECK(ggml_webgpu_q6_matvec_subgroup_eligible(c, false, false) == eligible);
            BICORE_CHECK(ggml_webgpu_q6_requested_subgroup_size(c, false, false) == (eligible ? 16u : 0u));
        }
    }
    f = Fixture(GGML_TYPE_Q6_K);
    c = f.context(8, 32, true);
    for (unsigned which = 0; which < 20; ++which) {
        Fixture bad(GGML_TYPE_Q6_K);
        auto b = bad.context(16, 16, true);
        bool mmvq = false, overlap = false;
        switch (which) {
        case 0:
            bad.a.type = GGML_TYPE_Q4_K;
            break;
        case 1:
            bad.x.type = GGML_TYPE_F16;
            break;
        case 2:
            bad.dst.type = GGML_TYPE_F16;
            break;
        case 3:
            b.src2 = &bad.ids;
            break;
        case 4:
            bad.x.ne[1] = bad.dst.ne[1] = 2;
            break;
        case 5:
            b.max_wg_size = 127;
            break;
        case 6:
            mmvq = true;
            break;
        case 7:
            overlap = true;
            break;
        case 8:
            bad.a.ne[2] = 0;
            break;
        case 9:
            bad.a.ne[3] = -1;
            break;
        case 10:
            bad.x.ne[2] = bad.dst.ne[2] = 0;
            break;
        case 11:
            bad.x.ne[3] = bad.dst.ne[3] = int64_t(UINT32_MAX) + 1;
            break;
        case 12:
            bad.a.ne[2] = 3;
            bad.x.ne[2] = bad.dst.ne[2] = 4;
            break;
        case 13:
            bad.x.ne[3] = 2;
            break;
        case 14:
            bad.x.ne[2] = bad.dst.ne[2] = UINT32_MAX;
            break;
        case 15:
            bad.a.ne[1] = bad.dst.ne[0] = int64_t(UINT32_MAX) - 126;
            break;
        case 16:
            b.src0 = nullptr;
            break;
        case 17:
            b.src1 = nullptr;
            break;
        case 18:
            b.dst = nullptr;
            break;
        case 19:
            b.matvec_epilogue = decltype(b.matvec_epilogue)(1);
            break;
        }
        BICORE_CHECK(!ggml_webgpu_q6_matvec_subgroup_eligible(b, mmvq, overlap));
    }
    const auto requested_key = ggml_webgpu_shader_lib::make_mul_mat_vec_key(c, false, false);
    for (const auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        Fixture other(type);
        BICORE_CHECK(
            !(ggml_webgpu_shader_lib::make_mul_mat_vec_key(other.context(8, 32, true), false, false) == requested_key));
    }
    for (int axis = 2; axis < 4; ++axis) {
        f.a.ne[axis] = 2;
        f.x.ne[axis] = f.dst.ne[axis] = 4;
        BICORE_CHECK(ggml_webgpu_q6_matvec_subgroup_eligible(c, false, false));
        f.a.ne[axis] = f.x.ne[axis] = f.dst.ne[axis] = 1;
    }
    for (const auto range :
         {std::pair{0u, 32u}, std::pair{16u, 16u}, std::pair{32u, 64u}, std::pair{4u, 8u}, std::pair{32u, 8u}}) {
        BICORE_CHECK(ggml_webgpu_q6_requested_subgroup_size(f.context(range.first, range.second, true), false, false) ==
                     0);
    }
    for (unsigned width : {8u, 64u})
        BICORE_CHECK(ggml_webgpu_q6_matvec_subgroup_size(f.context(width, width, true), false, false) == 0);
    c = f.context(8, 32, false);
    BICORE_CHECK(ggml_webgpu_q6_requested_subgroup_size(c, false, false) == 0);
    c.supports_subgroups = false;
    BICORE_CHECK(ggml_webgpu_q6_matvec_subgroup_size(c, false, false) == 0);
    f.a.ne[0] = f.x.ne[0] = 256;
    f.a.ne[1] = f.dst.ne[0] = 512;
    f.x.ne[1] = f.dst.ne[1] = 32;
    c = f.context(16, 16, true);
    const auto tiled = library.get_mul_mat_fast_pipeline(c, false, true);
    emit(output, "q6_K-c8.wgsl", tiled);
    using D = ggml_webgpu_mul_mat_shader_decisions;
    BICORE_CHECK(static_cast<const D *>(tiled.context.get())->tile_m == 8 &&
                 tiled.name.find("_half_pairs_m8") != std::string::npos);
    f.a.ne[1] = f.dst.ne[0] = 448;
    const auto scalar = library.get_mul_mat_fast_pipeline(c, false, true);
    BICORE_CHECK(static_cast<const D *>(scalar.context.get())->tile_m == 4 &&
                 scalar.name.find("_half_pairs") == std::string::npos);
    f.a.ne[1] = f.dst.ne[0] = 512;
    BICORE_CHECK(library.get_mul_mat_fast_pipeline(c, false, true).pipeline.Get() == tiled.pipeline.Get());
}
static void all(const std::filesystem::path & output) {
    requests(output);
    q4_complete_rows(output);
    q6_two_rows(output);
    q4_long_down(output);
    q4_narrow_requests();
    q4_512_requested(output);
    q6(output);
}
} // namespace subgroup_cases
