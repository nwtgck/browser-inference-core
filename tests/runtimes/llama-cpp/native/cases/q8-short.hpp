static size_t checks = 0;
static void require(bool condition, const char * message) {
    ++checks;
    if (!condition)
        throw std::runtime_error(message);
}

static int run_q8_short_cases(int argc, char ** argv) {
    try {
        ggml_tensor a{}, b{}, dst{};
        a.type = GGML_TYPE_Q8_0;
        b.type = GGML_TYPE_F32;
        dst.type = GGML_TYPE_F32;
        for (int i = 0; i < 4; ++i)
            a.ne[i] = b.ne[i] = dst.ne[i] = 1;
        ggml_webgpu_shader_lib_context c{};
        c.src0 = &a;
        c.src1 = &b;
        c.dst = &dst;
        c.max_wg_size = 256;
        c.supports_subgroups = true;
        c.min_subgroup_size = 8;
        c.max_subgroup_size = 8;
        a.ne[0] = b.ne[0] = 320;
        a.ne[1] = dst.ne[0] = 10240;
        for (const uint32_t sg : {4u, 8u, 16u, 32u, 64u, 128u}) {
            c.min_subgroup_size = c.max_subgroup_size = sg;
            for (int64_t k = 32; k <= 1024; k += 32) {
                a.ne[0] = b.ne[0] = k;
                const uint32_t bucket = k <= 256 ? 32 : k <= 512 ? 64 : 128;
                const uint32_t expected = std::max(bucket, sg);
                require(ggml_webgpu_q8_short_workgroup(c, false, false) == expected, "workgroup bucket");
                // Every useful lane owns exactly its original block and eight elements.
                for (uint32_t lane = 0; lane < expected; ++lane) {
                    for (uint32_t block = lane / 4; block < static_cast<uint32_t>(k / 32); block += expected / 4) {
                        require(block == lane / 4, "lane visited a different block");
                        for (uint32_t j = 0; j < 8; ++j) {
                            const uint32_t element = block * 32 + (lane % 4) * 8 + j;
                            require(element == lane * 8 + j && element < static_cast<uint32_t>(k), "element mapping");
                        }
                    }
                }
            }
        }
        c.min_subgroup_size = c.max_subgroup_size = 32;
        a.ne[0] = b.ne[0] = 320;
        for (const int64_t m : {1, 1023, 1024, 1025, 10240}) {
            dst.ne[0] = a.ne[1] = m;
            require(ggml_webgpu_q8_short_workgroup(c, false, false) == (m < 1024 ? 256 : 64), "output rows admission");
        }
        dst.ne[0] = a.ne[1] = 10240;
        for (const int64_t k :
             {int64_t(-32), int64_t(0), int64_t(1), int64_t(31), int64_t(33), int64_t(1025), INT64_MAX}) {
            a.ne[0] = k;
            require(ggml_webgpu_q8_short_workgroup(c, false, false) == 256, "invalid/long K fallback");
        }
        a.ne[0] = 320;
        for (const auto t : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_XS}) {
            a.type = t;
            require(ggml_webgpu_q8_short_workgroup(c, false, false) == 256, "other weights fallback");
        }
        a.type = GGML_TYPE_Q8_0;
        b.type = GGML_TYPE_F16;
        require(ggml_webgpu_q8_short_workgroup(c, false, false) == 256, "F16 input fallback");
        b.type = GGML_TYPE_F32;
        for (int n = 2; n <= 5; ++n) {
            dst.ne[1] = n;
            require(ggml_webgpu_q8_short_workgroup(c, false, false) == 256, "multiple columns fallback");
        }
        dst.ne[1] = 1;
        require(ggml_webgpu_q8_short_workgroup(c, true, false) == 256, "integer-dot fallback");
        require(ggml_webgpu_q8_short_workgroup(c, false, true) == 256, "overlap fallback");
        c.supports_subgroups = false;
        require(ggml_webgpu_q8_short_workgroup(c, false, false) == 256, "workgroup reduction fallback");
        c.supports_subgroups = true;
        for (auto limits : std::vector<std::pair<uint32_t, uint32_t>>{
                 {0, 0}, {0, 32}, {2, 32}, {32, 0}, {32, 16}, {8, 24}, {24, 32}, {32, 256}}) {
            c.min_subgroup_size = limits.first;
            c.max_subgroup_size = limits.second;
            require(ggml_webgpu_q8_short_workgroup(c, false, false) == 256, "invalid subgroup range");
        }
        c.min_subgroup_size = 4;
        c.max_subgroup_size = 128;
        require(ggml_webgpu_q8_short_workgroup(c, false, false) == 128, "full-subgroup floor");
        c.max_wg_size = 64;
        require(ggml_webgpu_q8_short_workgroup(c, false, false) == 256, "unsupported workgroup fallback");
        c.max_wg_size = 256;
        c.min_subgroup_size = c.max_subgroup_size = 8;
        auto instance = wgpu::Instance::Acquire(new WGPUInstanceImpl);
        auto device = wgpu::Device::Acquire(new WGPUDeviceImpl);
        auto state = std::make_shared<ggml_webgpu_optional::DeviceGeneration>();
        ggml_webgpu_shader_lib lib(device, instance, state);
        auto get = [&](int64_t k, int64_t m = 10240, int64_t n = 1, bool overlap = false) {
            a.ne[0] = b.ne[0] = k;
            a.ne[1] = dst.ne[0] = m;
            b.ne[1] = dst.ne[1] = n;
            return lib.get_mul_mat_vec_pipeline(c, overlap, true);
        };
        // K=1056 stays on the generic WG256 path after the separate long-K
        // fixed-subgroup specialization is enabled.
        const auto p64 = get(320), p128 = get(640), p256 = get(1056), p32 = get(256);
        for (const auto & p : {p32, p64, p128, p256}) {
            const auto decision = static_cast<ggml_webgpu_mul_mat_vec_shader_decisions *>(p.context.get());
            require(p.pipeline.Get()->code.find("@workgroup_size(" + std::to_string(decision->wg_size) + ")") !=
                        std::string::npos,
                    "compiled size differs from decision");
            require(decision->outputs_per_wg == 4, "output tiling changed");
        }
        require(p64.pipeline.Get()->id != p128.pipeline.Get()->id &&
                    p128.pipeline.Get()->id != p256.pipeline.Get()->id &&
                    p32.pipeline.Get()->id != p64.pipeline.Get()->id,
                "distinct shape pipeline identity");
        require(get(320).pipeline.Get()->id == p64.pipeline.Get()->id &&
                    get(384).pipeline.Get()->id == p64.pipeline.Get()->id &&
                    get(640).pipeline.Get()->id == p128.pipeline.Get()->id,
                "repeat/bucket cache hit");
        require(get(320, 1023).pipeline.Get()->id == p256.pipeline.Get()->id, "fallback must not reuse short pipeline");
        require(get(320, 10240, 2).pipeline.Get()->id != p64.pipeline.Get()->id, "column cache distinction");
        require(get(320, 10240, 1, true).pipeline.Get()->id != p64.pipeline.Get()->id, "overlap cache distinction");
        require(p64.name == "mul_mat_vec_q8_0_f32_sg_reduce_wg64_single_block", "short profile label");
        require(p256.name == "mul_mat_vec_q8_0_f32_sg_reduce", "default profile label preserved");
        using mode = ggml_webgpu_mul_mat_vec_pipeline_key::subgroup_mode_kind;
        a.ne[0] = b.ne[0] = 640;
        auto key = lib.make_mul_mat_vec_key(c, false, false);
        require(key.subgroup_mode == mode::single_block_q8, "single-block mode selected for short K");
        key.subgroup_mode = mode::legacy;
        const auto forced = lib.prepare_mul_mat_vec_pipeline(c, key);
        require(forced.pipeline.Get()->id != p128.pipeline.Get()->id, "same workgroup can cache both loop modes");
        a.ne[0] = b.ne[0] = 2560;
        require(lib.prepare_mul_mat_vec_pipeline(c, key).pipeline.Get()->id == forced.pipeline.Get()->id,
                "forced WG128 can reuse its full block loop for longer K");
        require(get(640).pipeline.Get()->id == p128.pipeline.Get()->id, "forced shader does not replace AUTO");
        b.type = GGML_TYPE_F16;
        require(static_cast<ggml_webgpu_mul_mat_vec_shader_decisions *>(get(320).context.get())->wg_size == 256,
                "factory F16 exclusion");
        b.type = GGML_TYPE_F32;
        a.type = GGML_TYPE_Q5_1;
        const auto q5 = get(320);
        require(static_cast<ggml_webgpu_mul_mat_vec_shader_decisions *>(q5.context.get())->wg_size == 64 &&
                    q5.pipeline.Get() != p64.pipeline.Get(),
                "upstream Q5 row sizing is independent of Q8");
        a.type = GGML_TYPE_Q8_0;
        require(get(320).pipeline.Get()->id == p64.pipeline.Get()->id, "type fallback must not pollute Q8 cache");
        for (const uint32_t sg : {16u, 32u}) {
            c.min_subgroup_size = c.max_subgroup_size = sg;
            const auto independent = get(640, 2560);
            const auto & decision =
                *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(independent.context.get());
            const uint32_t rows = 4 * 128 / sg;
            require(decision.wg_size == 128 && decision.logical_subgroup_size == sg && decision.outputs_per_wg == rows,
                    "short independent workgroup and output tiling");
            const std::array<uint32_t, 2> grid{2560 / rows, 1};
            require(production_dispatch(c, 65535, false, true, 34) == grid, "short independent production grid");
            require(get(2560, 2560).pipeline.Get() == independent.pipeline.Get(), "reuse the existing long-K shader");
            require(get(640, 2561).pipeline.Get() == p128.pipeline.Get(), "other row counts keep the cooperative path");
            for (const auto [k, m] : {std::pair{256, 8192}, {512, 2048}}) {
                const auto short_projection = get(k, m);
                require(short_projection.pipeline.Get() == independent.pipeline.Get(),
                        "short projection reuses the independent Q8 pipeline");
                const std::array<uint32_t, 2> short_grid{static_cast<uint32_t>(m / rows), 1};
                require(production_dispatch(c, 65535, false, true, 34) == short_grid,
                        "short projection production grid");
                require(get(k, m + 1).pipeline.Get() == (k == 256 ? p32 : p64).pipeline.Get(),
                        "other row counts keep their cooperative short pipeline");
                require(get(k, m, 1, true).pipeline.Get() != independent.pipeline.Get(),
                        "overlap excludes the independent short pipeline");
                c.min_subgroup_size = 8;
                require(get(k, m).pipeline.Get() == (k == 256 ? p32 : p64).pipeline.Get(),
                        "varying widths retain their cooperative short pipeline");
                c.min_subgroup_size = sg;
            }
            const auto short_wide = get(320);
            const auto & wide_decision =
                *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(short_wide.context.get());
            const uint32_t wide_rows = 8 * 128 / sg;
            require(wide_decision.wg_size == 128 && wide_decision.logical_subgroup_size == sg &&
                        wide_decision.outputs_per_wg == wide_rows && wide_decision.q8_rows_per_tile == 8 &&
                        short_wide.pipeline.Get() != independent.pipeline.Get(),
                    "short wide projection has its own eight-row subgroup pipeline");
            const std::array<uint32_t, 2> wide_grid{10240 / wide_rows, 1};
            require(production_dispatch(c, 65535, false, true, 34) == wide_grid, "short wide production grid");
            c.min_subgroup_size = 8;
            require(get(320).pipeline.Get() == short_wide.pipeline.Get() &&
                        production_dispatch(c, 65535, false, true, 34) == wide_grid,
                    "short wide projection accepts portable subgroup width");
            c.min_subgroup_size = 4;
            require(get(320).pipeline.Get() == p64.pipeline.Get(), "short wide subgroup lower bound");
            c.min_subgroup_size = sg;
            require(get(320, 10241).pipeline.Get() == p64.pipeline.Get(), "short wide output shape guard");
            c.max_subgroup_size = sg * 2;
            require(get(640, 2560).pipeline.Get() == p128.pipeline.Get(), "variable width keeps the cooperative path");
            c.max_subgroup_size = sg;
            a.ne[2] = b.ne[2] = dst.ne[2] = 2;
            require(get(640, 2560).pipeline.Get() == p128.pipeline.Get(), "batched inputs keep the cooperative path");
            a.ne[2] = b.ne[2] = dst.ne[2] = 1;
            require(get(640, 2560, 1, true).pipeline.Get() != independent.pipeline.Get(), "source overlap excluded");
            using post_op = ggml_webgpu_shader_lib_context::matvec_post_op;
            c.matvec_epilogue = post_op::q8_sigmoid_mul;
            require(ggml_webgpu_q8_matvec_subgroup_size(c, false, false) == 0, "fused epilogues excluded");
            c.matvec_epilogue = post_op::none;
            if (argc == 2) {
                std::filesystem::create_directories(argv[1]);
                std::ofstream(std::filesystem::path(argv[1]) / ("q8-independent-sg" + std::to_string(sg) + ".wgsl"))
                    << independent.pipeline.Get()->code;
            }
        }
        for (const uint32_t sg : {16u, 32u}) {
            c.min_subgroup_size = c.max_subgroup_size = sg;
            const auto narrow = get(10240, 320);
            const auto & decision =
                *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(narrow.context.get());
            require(decision.wg_size == sg && decision.logical_subgroup_size == sg && decision.outputs_per_wg == 4,
                    "narrow projection uses one subgroup for four rows");
            require(narrow.pipeline.Get()->code.find("@workgroup_size(" + std::to_string(sg) + ")") !=
                        std::string::npos,
                    "compiled narrow workgroup size differs from decision");
            require(narrow.name ==
                        "mul_mat_vec_q8_0_f32_independent_sg" + std::to_string(sg) + "_wg" + std::to_string(sg),
                    "narrow projection profile label");
            require(get(2560, 2560).pipeline.Get() != narrow.pipeline.Get(),
                    "distinct narrow and wide subgroup pipelines");
            for (const auto [k, m] : {std::pair{10240, 320}, {8192, 256}, {8192, 260}, {2560, 640}, {2560, 512}}) {
                require(get(k, m).pipeline.Get() == narrow.pipeline.Get(), "reuse narrow projection pipeline");
                const std::array<uint32_t, 2> grid{static_cast<uint32_t>(m / 4), 1};
                require(production_dispatch(c, 65535, false, true, 34) == grid, "narrow projection production grid");
                require(get(k, m + 1).pipeline.Get() == p256.pipeline.Get(),
                        "adjacent rows retain the cooperative path");
                require(get(k - 32, m).pipeline.Get() == p256.pipeline.Get(),
                        "adjacent K retains the cooperative path");
                require(get(k, m, 1, true).pipeline.Get() != narrow.pipeline.Get(), "shared binding retains fallback");
                require(get(k, m, 2).pipeline.Get() != narrow.pipeline.Get(), "extra input column retains fallback");
                c.max_subgroup_size = sg * 2;
                c.subgroup_size_control_enabled = true;
                require(get(k, m).pipeline.Get() == p256.pipeline.Get(),
                        "variable subgroup retains the cooperative path");
                c.subgroup_size_control_enabled = false;
                c.max_subgroup_size = sg;
                a.ne[2] = b.ne[2] = dst.ne[2] = 2;
                require(get(k, m).pipeline.Get() == p256.pipeline.Get(), "extra batch retains the cooperative path");
                a.ne[2] = b.ne[2] = dst.ne[2] = 1;
                require(ggml_webgpu_q8_matvec_subgroup_size(c, true, false) == 0, "integer dot retains fallback");
                c.matvec_epilogue = ggml_webgpu_shader_lib_context::matvec_post_op::q8_sigmoid_mul;
                require(ggml_webgpu_q8_matvec_subgroup_size(c, false, false) == 0, "fused epilogue retains fallback");
                c.matvec_epilogue = ggml_webgpu_shader_lib_context::matvec_post_op::none;
            }
            if (argc == 2) {
                std::ofstream(std::filesystem::path(argv[1]) / ("q8-narrow-sg" + std::to_string(sg) + ".wgsl"))
                    << narrow.pipeline.Get()->code;
            }
        }
        c.vendor = "nvidia";
        c.supports_dot_product = true;
        const auto integer_dot = get(640, 2560);
        const auto & integer_decision =
            *static_cast<const ggml_webgpu_mul_mat_vec_shader_decisions *>(integer_dot.context.get());
        const auto integer_key = lib.make_mul_mat_vec_key(c, false, true);
        require(integer_key.use_mmvq && integer_key.subgroup_mode == mode::legacy && integer_decision.wg_size == 128 &&
                    integer_decision.logical_subgroup_size == 0 && integer_dot.pipeline.Get() != p128.pipeline.Get(),
                "MMVQ uses upstream row sizing and a separate pipeline from the short Q8 kernels");
        if (argc == 2) {
            std::filesystem::create_directories(argv[1]);
            for (const auto & p : {p32, p64, p128, p256}) {
                const auto decision = static_cast<ggml_webgpu_mul_mat_vec_shader_decisions *>(p.context.get());
                std::ofstream(std::filesystem::path(argv[1]) / ("q8-" + std::to_string(decision->wg_size) + ".wgsl"))
                    << p.pipeline.Get()->code;
            }
        }
        std::cout << checks << " actual selector/cache/factory checks passed; " << created << " recorded pipelines\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
