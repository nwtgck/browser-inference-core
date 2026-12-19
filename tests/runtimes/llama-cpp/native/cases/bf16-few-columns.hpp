#pragma once

#include <set>

static void bf16_four_row_matvec(const std::filesystem::path & output) {
    auto backend = recording_context();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({32 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    ggml_webgpu_shader_lib_context input{};
    input.src0 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_BF16, 2048, 12288);
    input.src1 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 2048, 1);
    input.dst = ggml_mul_mat(memory.get(), input.src0, input.src1);
    input.supports_subgroups = true;
    input.min_subgroup_size = input.max_subgroup_size = 32;
    input.max_wg_size = input.mat_max_workgroup_x = 256;
    input.wg_mem_limit_bytes = 32 * 1024;

    const auto encode = [&](bool overlaps, uint32_t activation_offset, uint32_t activation_padding,
                            uint32_t weight_offset = 16) {
        std::string name;
        resources.before_compute_pipeline_create = [&](const std::string & pipeline) { name = pipeline; };
        const auto grid = production_dispatch(input, 65535, overlaps, std::nullopt, weight_offset, activation_offset,
                                              256, activation_padding);
        resources.before_compute_pipeline_create = {};
        BICORE_CHECK(commands.dispatches.size() == 1);
        BICORE_CHECK((grid == std::array<uint32_t, 2>{3072, 1}));
        return name;
    };
    const std::string stock_name = "mul_mat_vec_bf16_f32_sg_reduce";
    BICORE_CHECK(encode(false, 16, 0) == stock_name + "_k2048_row4");
    constexpr std::array<uint32_t, 16> params{
        8, 4, 0, 12288, 1, 2048, 2048, 2048, 25165824, 2048, 25165824, 2048, 1, 1, 1, 1,
    };
    BICORE_CHECK(commands.writes.size() == 1 && commands.writes[0].bytes.size() >= sizeof(params));
    BICORE_CHECK(std::memcmp(commands.writes[0].bytes.data(), params.data(), sizeof(params)) == 0);

    const auto selected = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true);
    const auto ordinary = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, false);
    BICORE_CHECK(selected.name == stock_name + "_k2048_row4" && ordinary.name == stock_name);
    BICORE_CHECK(selected.pipeline.Get() != ordinary.pipeline.Get());
    BICORE_CHECK(backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true).pipeline.Get() ==
                 selected.pipeline.Get());
    if (!output.empty()) {
        std::ofstream file(output / "bf16-k2048-row4.wgsl");
        file << selected.pipeline.Get()->code;
        BICORE_CHECK(bool(file));
    }

    BICORE_CHECK(encode(false, 4, 0) == stock_name);
    BICORE_CHECK(encode(false, 16, 0, 18) == stock_name);
    // The stride of a singleton activation column is unused.
    BICORE_CHECK(encode(false, 16, 16) == stock_name + "_k2048_row4");
    BICORE_CHECK(encode(true, 16, 0) == "mul_mat_vec_bf16_f32_src_overlap_sg_reduce");
    input.min_subgroup_size = 16;
    BICORE_CHECK(encode(false, 16, 0) == stock_name);
    input.max_subgroup_size = 16;
    BICORE_CHECK(encode(false, 16, 0) == stock_name);
    input.min_subgroup_size = input.max_subgroup_size = 32;
    BICORE_CHECK(ggml_prec_set_acc(input.dst, GGML_PREC_F32));
    BICORE_CHECK(encode(false, 16, 0) == stock_name);
}

static void bf16_few_column_matvec(const std::filesystem::path & output) {
    auto backend = recording_context();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);

    struct Case {
        int64_t n = 2;
        int64_t m = 260;
        uint32_t subgroup = 32;
        uint32_t workgroup_x = 256;
        uint32_t weight_offset = 16;
        uint32_t activation_offset = 16;
        uint32_t activation_padding = 16;
        bool source_overlap = false;
        bool output_overlap = false;
        bool explicit_accumulator = false;
        bool variable_subgroup = false;
    };
    const auto run = [&](Case test) {
        ggml_webgpu_shader_lib_context input{};
        input.src0 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_BF16, 8192, test.m);
        input.src1 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 8192, test.n);
        input.dst = ggml_mul_mat(memory.get(), input.src0, input.src1);
        input.supports_subgroups = test.subgroup != 0;
        input.min_subgroup_size = test.variable_subgroup ? 16 : test.subgroup;
        input.max_subgroup_size = test.subgroup;
        input.max_wg_size = 256;
        input.mat_max_workgroup_x = test.workgroup_x;
        input.wg_mem_limit_bytes = 32 * 1024;
        if (test.explicit_accumulator) {
            BICORE_CHECK(ggml_prec_set_acc(input.dst, GGML_PREC_F32));
        }

        std::string encoded_name;
        resources.before_compute_pipeline_create = [&](const std::string & name) { encoded_name = name; };
        const auto grid =
            production_dispatch(input, 16, test.source_overlap, std::nullopt, test.weight_offset,
                                test.activation_offset, test.workgroup_x, test.activation_padding, test.output_overlap);
        resources.before_compute_pipeline_create = {};
        BICORE_CHECK(!encoded_name.empty() && commands.dispatches.size() == 1);
        const bool eight_rows = encoded_name.ends_with("_k8192_u4_r8");
        if (encoded_name.ends_with("_cols" + std::to_string(test.n)) || eight_rows) {
            const std::array<uint32_t, 2> expected = eight_rows ? std::array<uint32_t, 2>{11, 3}
                                                               : std::array<uint32_t, 2>{13, 5};
            BICORE_CHECK(grid == expected);
            uint32_t words[16];
            BICORE_CHECK(commands.writes.size() == 1 && commands.writes.front().bytes.size() >= sizeof(words));
            std::memcpy(words, commands.writes.front().bytes.data(), sizeof(words));
            BICORE_CHECK(words[0] == test.weight_offset / 2 && words[1] == test.activation_offset / sizeof(float));
            BICORE_CHECK(words[3] == test.m && words[4] == test.n && words[5] == 8192);
            BICORE_CHECK(words[6] == 8192 && words[7] == 8192 + test.activation_padding / sizeof(float));
        }
        return std::make_pair(input, encoded_name);
    };
    const auto store_shader = [&](const webgpu_pipeline & pipeline, const std::string & name) {
        std::ofstream shader(output / (name + ".wgsl"));
        shader << pipeline.pipeline.Get()->code;
        BICORE_CHECK(bool(shader));
    };

    auto [single, single_name] = run({.n = 1});
    const std::string paired = "mul_mat_vec_bf16_f32_independent_sg32_wg32_compact_paired";
    BICORE_CHECK(single_name == paired + "_k8192_u4_r8");
    store_shader(backend->shader_lib->get_mul_mat_vec_pipeline(single, false, true), "bf16-few-columns-single");
    for (const auto & test :
         {Case{.n = 1, .m = 256}, Case{.n = 1, .subgroup = 16}, Case{.n = 1, .variable_subgroup = true},
          Case{.n = 1, .weight_offset = 4}, Case{.n = 1, .activation_offset = 4}}) {
        BICORE_CHECK(!run(test).second.ends_with("_k8192_u4_r8"));
    }
    std::set<unsigned> pipeline_ids;
    for (int64_t n = 2; n <= 8; ++n) {
        auto [input, name] = run({.n = n});
        BICORE_CHECK(name == paired + "_cols" + std::to_string(n));
        if (n <= 4) {
            const auto fallback = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true);
            BICORE_CHECK(fallback.name == "mul_mat_vec_bf16_f32_sg_reduce");
            store_shader(fallback, "bf16-few-columns-stock-" + std::to_string(n));
        } else {
            const auto fallback = backend->shader_lib->get_mul_mat_fast_pipeline(input, false, true);
            BICORE_CHECK(fallback.name == "mul_mat_reg_tile_bf16_f32");
            if (n == 8) {
                store_shader(fallback, "bf16-wide-columns-stock");
            }
        }
        input.bf16_few_column_matvec = true;
        const auto selected = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true);
        const auto config = std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(selected.context);
        BICORE_CHECK(selected.name == name && config->wg_size == 32 && config->outputs_per_wg == 4);
        BICORE_CHECK(backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true).pipeline.Get() ==
                     selected.pipeline.Get());
        BICORE_CHECK(pipeline_ids.insert(selected.pipeline.Get()->id).second);
        store_shader(selected, "bf16-few-columns-shared-" + std::to_string(n));
    }
    for (const auto & test : {
             Case{.n = 9},
             Case{.m = 256},
             Case{.subgroup = 0},
             Case{.subgroup = 16},
             Case{.workgroup_x = 31},
             Case{.weight_offset = 4},
             Case{.activation_offset = 4},
             Case{.activation_padding = 4},
             Case{.source_overlap = true},
             Case{.output_overlap = true},
             Case{.explicit_accumulator = true},
         }) {
        const auto name = run(test).second;
        BICORE_CHECK(name.find("_compact_paired_cols") == std::string::npos);
    }
    for (const auto & test :
         {Case{.n = 8, .m = 256}, Case{.n = 8, .subgroup = 16}, Case{.n = 8, .workgroup_x = 31},
          Case{.n = 8, .weight_offset = 4}, Case{.n = 8, .activation_offset = 4}, Case{.n = 8, .activation_padding = 4},
          Case{.n = 8, .source_overlap = true}, Case{.n = 8, .output_overlap = true},
          Case{.n = 8, .explicit_accumulator = true}, Case{.n = 9}}) {
        BICORE_CHECK(run(test).second.starts_with("mul_mat_reg_tile_bf16_f32"));
    }
}
