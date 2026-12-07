#pragma once

#include <set>

static void q6_few_columns(const std::filesystem::path & output) {
    auto backend = recording_context();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    struct Case {
        int64_t columns = 2;
        int64_t rows = 248320;
        uint32_t subgroup = 32;
        uint32_t minimum_subgroup = 0;
        uint32_t workgroup_x = 256;
        uint32_t activation_offset = 16;
        uint32_t activation_padding = 16;
        bool source_overlap = false;
        bool output_overlap = false;
        bool explicit_accumulator = false;
        bool subgroup_matrix = false;
        bool dot_product = false;
        bool paired_storage = false;
        std::string_view vendor;
        size_t dispatches = 1;
    };
    const auto run = [&](const Case & test) {
        ggml_webgpu_shader_lib_context input{};
        input.src0 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q6_K, 2048, test.rows);
        input.src1 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 2048, test.columns);
        input.dst = ggml_mul_mat(memory.get(), input.src0, input.src1);
        input.supports_subgroups = test.subgroup != 0;
        input.min_subgroup_size = test.minimum_subgroup ? test.minimum_subgroup : test.subgroup;
        input.max_subgroup_size = test.subgroup;
        input.max_wg_size = 256;
        input.mat_max_workgroup_x = test.workgroup_x;
        input.wg_mem_limit_bytes = 32 * 1024;
        input.supports_dot_product = test.dot_product;
        input.paired_q6_storage = test.paired_storage;
        input.vendor = test.dot_product ? "intel" : test.vendor;
        if (test.subgroup_matrix) {
            input.supports_subgroup_matrix = true;
            input.sg_mat_m = input.sg_mat_n = input.sg_mat_k = 8;
        }
        if (test.explicit_accumulator) {
            BICORE_CHECK(ggml_prec_set_acc(input.dst, GGML_PREC_F32));
        }

        std::string encoded_name;
        resources.before_compute_pipeline_create = [&](const std::string & name) { encoded_name = name; };
        const auto weight_blocks = test.paired_storage ? 2u : 1u;
        const auto weight_offset = uint32_t(ggml_type_size(input.src0->type)) * weight_blocks;
        const auto grid =
            production_dispatch(input, 1024, test.source_overlap, std::nullopt, weight_offset, test.activation_offset,
                                test.workgroup_x, test.activation_padding, test.output_overlap);
        resources.before_compute_pipeline_create = {};
        BICORE_CHECK(!encoded_name.empty() && commands.dispatches.size() == test.dispatches);
        if (encoded_name.ends_with("_cols" + std::to_string(test.columns))) {
            const auto expected_grid =
                test.paired_storage && test.rows == 12288
                    ? std::array<uint32_t, 2>{(uint32_t(test.rows) / 4) / (128 / test.subgroup), 1}
                    : std::array<uint32_t, 2>{970, 16};
            BICORE_CHECK(grid == expected_grid);
            uint32_t words[16];
            BICORE_CHECK(commands.writes.size() == 1 && commands.writes.front().bytes.size() >= sizeof(words));
            std::memcpy(words, commands.writes.front().bytes.data(), sizeof(words));
            BICORE_CHECK(words[0] == weight_blocks && words[1] == 4 && words[2] == 0);
            BICORE_CHECK(words[3] == test.rows && words[4] == test.columns && words[5] == 2048);
            BICORE_CHECK(words[6] == 8 && words[7] == 2052);
        }
        return std::make_pair(input, encoded_name);
    };
    const auto store_shader = [&](const webgpu_pipeline & pipeline, const std::string & name) {
        std::ofstream shader(output / ("q6-few-columns-" + name + ".wgsl"));
        shader << pipeline.pipeline.Get()->code;
        BICORE_CHECK(bool(shader));
    };

    auto [single, single_name] = run({.columns = 1});
    BICORE_CHECK(single_name == "mul_mat_vec_q6_K_f32_packed_vec4_independent_sg32_wg128");
    store_shader(backend->shader_lib->get_mul_mat_vec_pipeline(single, false, true), "independent-1");
    const auto [vocabulary, vocabulary_name] = run({.columns = 1, .paired_storage = true, .vendor = "apple"});
    BICORE_CHECK(vocabulary_name == "mul_mat_vec_q6_paired_storage_q6_K_f32_packed_vec4_r8_independent_sg32_wg128");
    BICORE_CHECK(commands.dispatches.front().x == 970 && commands.dispatches.front().y == 8);
    store_shader(backend->shader_lib->get_mul_mat_vec_pipeline(vocabulary, false, true), "vocabulary-sg32-paired-1");
    auto [vocabulary_four, vocabulary_four_name] = run({.columns = 4, .paired_storage = true});
    BICORE_CHECK(vocabulary_four_name ==
                 "mul_mat_vec_q6_paired_storage_q6_K_f32_packed_vec4_independent_sg32_wg128_cols4");
    BICORE_CHECK(ggml_webgpu_q6_few_column_shape(vocabulary_four));
    vocabulary_four.q6_few_column_matvec = true;
    const auto vocabulary_four_pipeline = backend->shader_lib->get_mul_mat_vec_pipeline(vocabulary_four, false, true);
    BICORE_CHECK(vocabulary_four_pipeline.name == vocabulary_four_name);
    store_shader(vocabulary_four_pipeline, "vocabulary-sg32-paired-4");
    std::set<unsigned> independent_ids;
    constexpr auto wide_fallback = "mul_mat_reg_tile_q6_K_f32_half_pairs_m8_partial_n";
    for (int64_t n = 2; n <= 8; ++n) {
        auto [input, name] = run({.columns = n});
        BICORE_CHECK(name == single_name + "_cols" + std::to_string(n));
        const auto fallback = n <= 4 ? backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true)
                                     : backend->shader_lib->get_mul_mat_fast_pipeline(input, false, false);
        BICORE_CHECK(fallback.name == (n <= 4 ? "mul_mat_vec_q6_K_f32_sg_reduce" : wide_fallback));
        input.q6_few_column_matvec = true;
        const auto selected = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true);
        const auto config = std::static_pointer_cast<ggml_webgpu_mul_mat_vec_shader_decisions>(selected.context);
        BICORE_CHECK(selected.name == name && config->wg_size == 128 && config->outputs_per_wg == 16);
        BICORE_CHECK(backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true).pipeline.Get() ==
                     selected.pipeline.Get());
        BICORE_CHECK(independent_ids.insert(selected.pipeline.Get()->id).second);
        store_shader(fallback, "ordinary-" + std::to_string(n));
        store_shader(selected, "candidate-" + std::to_string(n));
    }
    for (const auto & test : {
             Case{.rows = 248304},
             Case{.subgroup = 16},
             Case{.workgroup_x = 127},
             Case{.activation_offset = 4},
             Case{.activation_padding = 4},
             Case{.source_overlap = true},
             Case{.output_overlap = true},
             Case{.explicit_accumulator = true},
         }) {
        BICORE_CHECK(run(test).second.find("_wg128_cols") == std::string::npos);
    }
    for (const auto & test : {
             Case{.columns = 9},
             Case{.columns = 8, .subgroup = 16},
             Case{.columns = 8, .minimum_subgroup = 16},
             Case{.columns = 8, .workgroup_x = 127},
             Case{.columns = 8, .activation_offset = 4},
             Case{.columns = 8, .activation_padding = 4},
             Case{.columns = 8, .output_overlap = true},
             Case{.columns = 8, .dot_product = true},
         }) {
        BICORE_CHECK(run(test).second == wide_fallback);
    }
    BICORE_CHECK(run({.columns = 8, .explicit_accumulator = true}).second == "mul_mat_reg_tile_q6_K_f32");
    BICORE_CHECK(run({.columns = 8, .source_overlap = true}).second == "mul_mat_reg_tile_q6_K_f32_src_overlap");
    BICORE_CHECK(run({.columns = 8, .subgroup_matrix = true}).second == "mul_mat_subgroup_matrix_q6_K_f32");

    for (uint32_t subgroup : {16u, 32u}) {
        const auto [recurrent, recurrent_name] =
            run({.columns = 1, .rows = 12288, .subgroup = subgroup, .paired_storage = true});
        const std::string packed_recurrent = "mul_mat_vec_q6_paired_storage_q6_K_f32_packed_vec4";
        const auto width = "_independent_sg" + std::to_string(subgroup) + "_wg128";
        BICORE_CHECK(recurrent_name == packed_recurrent + (subgroup == 32 ? "_r8" : "") + width);
        BICORE_CHECK(commands.dispatches.front().x == 384 && commands.dispatches.front().y == 1);
        const auto prefix = "recurrent-sg" + std::to_string(subgroup) + '-';
        store_shader(backend->shader_lib->get_mul_mat_vec_pipeline(recurrent, false, true), prefix + "single-1");
        for (int64_t columns : {2, 3, 4}) {
            auto [input, name] = run({.columns = columns, .rows = 12288, .subgroup = subgroup, .paired_storage = true});
            BICORE_CHECK(name == packed_recurrent + width + "_cols" + std::to_string(columns));
            BICORE_CHECK(ggml_webgpu_q6_few_column_shape(input));
            store_shader(backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true),
                         prefix + "stock-" + std::to_string(columns));
            input.q6_few_column_matvec = true;
            const auto pipeline = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true);
            BICORE_CHECK(pipeline.name == name);
            store_shader(pipeline, prefix + "candidate-" + std::to_string(columns));
        }
    }
    const auto [apple_recurrent, apple_recurrent_name] =
        run({.columns = 1, .rows = 12288, .paired_storage = true, .vendor = "apple"});
    BICORE_CHECK(apple_recurrent_name == "mul_mat_vec_q6_paired_storage_q6_K_f32_packed_vec4_independent_sg32_wg128");
    BICORE_CHECK(commands.dispatches.front().x == 768 && commands.dispatches.front().y == 1);
    store_shader(backend->shader_lib->get_mul_mat_vec_pipeline(apple_recurrent, false, true), "recurrent-apple-sg32-1");
    BICORE_CHECK(run({.columns = 1, .rows = 12288}).second.find("_r8") == std::string::npos);
    BICORE_CHECK(
        run({.columns = 1, .rows = 12288, .activation_offset = 4, .paired_storage = true}).second.find("_r8") ==
        std::string::npos);
    const auto [control, control_name] = run({.columns = 1, .rows = 12256, .paired_storage = true});
    BICORE_CHECK(control_name == "mul_mat_vec_q6_paired_storage_q6_K_f32_packed_vec4_independent_sg32_wg128");
    store_shader(backend->shader_lib->get_mul_mat_vec_pipeline(control, false, true), "recurrent-sg32-control-1");
    BICORE_CHECK(run({.columns = 4, .rows = 12288, .subgroup_matrix = true, .paired_storage = true})
                     .second.ends_with("_wg128_cols4"));
    for (const auto & test : {
             Case{.rows = 12288},
             Case{.rows = 12287, .paired_storage = true},
             Case{.rows = 12288, .minimum_subgroup = 16, .paired_storage = true},
             Case{.rows = 12288, .activation_offset = 4, .paired_storage = true},
             Case{.rows = 12288, .output_overlap = true, .paired_storage = true},
             Case{.rows = 12288, .explicit_accumulator = true, .paired_storage = true},
             Case{.rows = 12288, .dot_product = true, .paired_storage = true, .dispatches = 2},
             Case{.columns = 5, .rows = 12288, .paired_storage = true},
             Case{.columns = 5, .rows = 12288, .subgroup_matrix = true, .paired_storage = true},
         }) {
        BICORE_CHECK(run(test).second.find("_wg128_cols") == std::string::npos);
    }
}
