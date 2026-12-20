// Use upstream's full fixture producer, including the architecture-specific
// tensor shapes and metadata, with the real CPU model loader and decoder.
#define main removal_unused_architecture_test_main
#include "test-llama-archs.cpp"
#undef main

#include "metadata.h"
#include <cstring>
#include <iostream>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

llama_context_ptr make_context(llama_model * model, llama_context_params params) {
    llama_context_ptr context(llama_init_from_model(model, params));
    require(bool(context), "initialize synthetic model");
    return context;
}

void evaluate(llama_context * context, std::vector<llama_token> tokens) {
    auto batch = llama_batch_get_one(tokens.data(), int32_t(tokens.size()));
    require(llama_decode(context, batch) == 0, "decode model tokens");
}

std::vector<uint8_t> state(llama_context * context) {
    std::vector<uint8_t> bytes(llama_state_seq_get_size(context, 0));
    require(!bytes.empty() && llama_state_seq_get_data(context, bytes.data(), bytes.size(), 0) == bytes.size(),
            "serialize sequence");
    return bytes;
}

void compare(llama_model * model, llama_context_params params, int32_t expected) {
    auto reference = make_context(model, params);
    auto candidate = make_context(model, params);
    auto * baseline = llama_get_memory(reference.get());
    auto * memory = llama_get_memory(candidate.get());
    require(baseline && memory, "memory-backed contexts");
    llama_memory_clear(baseline, true);
    evaluate(reference.get(), {0, 0});
    require(llama_n_rs_seq(reference.get()) == 0, "no rollback");
    const int32_t probe =
        llama_memory_seq_rm(baseline, 0, 1, -1) ? LLAMA_BICORE_REMOVAL_PARTIAL_V1 : LLAMA_BICORE_REMOVAL_FULL_ONLY_V1;
    require(probe == expected, "reference suffix behavior");
    llama_memory_clear(baseline, true);
    llama_synchronize(reference.get());

    require(bicore_llama_sequence_removal_v1(candidate.get()) == probe, "native query agrees with removal");
    llama_memory_clear(memory, false);
    llama_synchronize(candidate.get());
    require(llama_memory_seq_pos_min(memory, 0) == -1 && llama_memory_seq_pos_max(memory, 0) == -1, "empty sequence");

    const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto check = [&](const std::vector<llama_token> & tokens) {
        evaluate(reference.get(), tokens);
        evaluate(candidate.get(), tokens);
        const float * a = llama_get_logits_ith(reference.get(), -1);
        const float * b = llama_get_logits_ith(candidate.get(), -1);
        require(a && b && std::memcmp(a, b, vocabulary * sizeof(float)) == 0, "identical logits");
        require(std::all_of(b, b + vocabulary, [](float x) { return std::isfinite(x); }), "finite logits");
        require(state(reference.get()) == state(candidate.get()), "identical sequence data");
        require(bicore_llama_sequence_removal_v1(candidate.get()) == LLAMA_BICORE_REMOVAL_UNKNOWN_V1,
                "a populated context does not qualify");
    };
    if (params.n_outputs_max == 1) {
        check({1});
        check({2, 3, 4, 5, 6, 7, 8, 9});
    } else {
        check({1, 2, 3, 4, 5, 6, 7, 8, 9});
    }
    check({10});
    const auto saved = state(candidate.get());
    check({11});
    for (auto * context : {reference.get(), candidate.get()}) {
        auto * mem = llama_get_memory(context);
        require(llama_memory_seq_rm(mem, 0, 10, -1) == (expected == LLAMA_BICORE_REMOVAL_PARTIAL_V1),
                "suffix behavior after real input");
        require(llama_memory_seq_rm(mem, 0, 0, -1), "remove whole sequence");
        require(llama_state_seq_set_data(context, saved.data(), saved.size(), 0) == saved.size(), "restore prefix");
    }
    check({12, 13});
}

} // namespace

int main() {
    try {
        require(bicore_llama_sequence_removal_v1(nullptr) == LLAMA_BICORE_REMOVAL_UNKNOWN_V1, "null context");
        llama_backend_init();
        init_normal_pool(1234, 0.02f);
        auto * device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        require(device != nullptr, "CPU backend");
        struct Fixture {
            llm_arch arch;
            bool moe = false;
        };
        constexpr Fixture fixtures[] = {
            {LLM_ARCH_LLAMA},  {LLM_ARCH_MUSE_GLIMMER}, {LLM_ARCH_QWEN35}, {LLM_ARCH_QWEN4EXP, true},
            {LLM_ARCH_GEMMA4}, {LLM_ARCH_GEMMA4, true}, {LLM_ARCH_MAMBA},
        };
        for (const auto [arch, moe] : fixtures) {
            std::cerr << "sequence removal for " << llama_arch_name(arch) << (moe ? " MoE" : "") << '\n';
            auto metadata = get_gguf_ctx(arch, moe, 8);
            auto model = get_model(metadata.get(), nullptr, 1234, 0.02f, {device});
            require(bool(model), "load synthetic model");
            if (arch == LLM_ARCH_GEMMA4) {
                require((llama_model_n_expert(model.get()) > 0) == moe, "Gemma 4 fixture routing");
            }
            auto params = llama_context_default_params();
            params.n_ctx = 256;
            params.n_batch = 64;
            params.n_ubatch = 32;
            params.n_seq_max = 1;
            params.n_threads = params.n_threads_batch = 1;
            if (arch == LLM_ARCH_MAMBA) {
                auto recurrent = make_context(model.get(), params);
                require(bicore_llama_sequence_removal_v1(recurrent.get()) == LLAMA_BICORE_REMOVAL_UNKNOWN_V1,
                        "an unrecognized memory class still requires a probe");
                continue;
            }
            const bool hybrid = arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN4EXP;
            const int32_t expected = hybrid ? LLAMA_BICORE_REMOVAL_FULL_ONLY_V1 : LLAMA_BICORE_REMOVAL_PARTIAL_V1;
            compare(model.get(), params, expected);
            if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GEMMA4) {
                auto single_output = params;
                single_output.swa_full = true;
                single_output.qsa_compact_pool = true;
                single_output.n_outputs_max = 1;
                compare(model.get(), single_output, expected);
            }
            if (arch == LLM_ARCH_LLAMA) {
                auto small = params;
                small.n_ubatch = 1;
                auto single = make_context(model.get(), small);
                require(bicore_llama_sequence_removal_v1(single.get()) == LLAMA_BICORE_REMOVAL_UNKNOWN_V1,
                        "the two-token probe must fit in one microbatch");
            }
            if (hybrid) {
                params.n_rs_seq = 2;
            } else {
                params.n_seq_max = 2;
            }
            auto unsupported = make_context(model.get(), params);
            require(bicore_llama_sequence_removal_v1(unsupported.get()) == LLAMA_BICORE_REMOVAL_UNKNOWN_V1,
                    "rollback and multi-sequence contexts still require a probe");
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
