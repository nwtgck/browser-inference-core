#pragma once

#include <set>

static void q6_vocabulary_few_columns(const std::filesystem::path & output) {
    auto backend = recording_context();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    struct Case {
        int64_t columns = 2;
        int64_t rows = 248320;
        uint32_t subgroup = 32;
        uint32_t workgroup_x = 256;
        uint32_t activation_offset = 16;
        uint32_t activation_padding = 16;
        bool source_overlap = false;
        bool output_overlap = false;
        bool explicit_accumulator = false;
    };
    const auto run = [&](const Case & test) {
        ggml_webgpu_shader_lib_context input{};
        input.src0 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q6_K, 2048, test.rows);
        input.src1 = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 2048, test.columns);
        input.dst = ggml_mul_mat(memory.get(), input.src0, input.src1);
        input.supports_subgroups = test.subgroup != 0;
        input.min_subgroup_size = input.max_subgroup_size = test.subgroup;
        input.max_wg_size = 256;
        input.mat_max_workgroup_x = test.workgroup_x;
        if (test.explicit_accumulator) {
            BICORE_CHECK(ggml_prec_set_acc(input.dst, GGML_PREC_F32));
        }

        std::string encoded_name;
        resources.before_compute_pipeline_create = [&](const std::string & name) { encoded_name = name; };
        const auto weight_offset = uint32_t(ggml_type_size(input.src0->type));
        const auto grid =
            production_dispatch(input, 1024, test.source_overlap, std::nullopt, weight_offset, test.activation_offset,
                                test.workgroup_x, test.activation_padding, test.output_overlap);
        resources.before_compute_pipeline_create = {};
        BICORE_CHECK(!encoded_name.empty() && commands.dispatches.size() == 1);
        if (encoded_name.ends_with("_cols" + std::to_string(test.columns))) {
            BICORE_CHECK((grid == std::array<uint32_t, 2>{970, 16}));
            uint32_t words[16];
            BICORE_CHECK(commands.writes.size() == 1 && commands.writes.front().bytes.size() >= sizeof(words));
            std::memcpy(words, commands.writes.front().bytes.data(), sizeof(words));
            BICORE_CHECK(words[0] == 1 && words[1] == 4 && words[2] == 0);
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
    std::set<unsigned> independent_ids;
    for (int64_t n = 2; n <= 4; ++n) {
        auto [input, name] = run({.columns = n});
        BICORE_CHECK(name == single_name + "_cols" + std::to_string(n));
        const auto fallback = backend->shader_lib->get_mul_mat_vec_pipeline(input, false, true);
        BICORE_CHECK(fallback.name == "mul_mat_vec_q6_K_f32_sg_reduce");
        input.q6_vocabulary_few_column_matvec = true;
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
             Case{.columns = 5},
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
}
