#include "llama-batch.h"
#include "llama-model-loader.h"
#include "llama-model.h"
#include "llama-sampler.cpp"
#include "support/check.hpp"

#include <limits>
#include <memory>
#include <stdexcept>

namespace {

struct sample_outputs {
    float * logits = nullptr;
    llama_token sampled = LLAMA_TOKEN_NULL;
    size_t synchronizations = 0;
} outputs;

// Use the pinned vocabulary fixture with the production vocabulary loader.
// Sampling has no dependency on the model's layers or weights.
struct vocabulary_only_model : llama_model {
    vocabulary_only_model() : llama_model(llama_model_params{}) {}
    void load_stats(llama_model_loader &) override {}
    void load_hparams(llama_model_loader &) override {}
    void load_vocab(llama_model_loader &) override {}
    bool load_tensors(llama_model_loader &) override {
        return true;
    }
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override {
        return nullptr;
    }
};

using sampler_owner = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

struct sampling_pair {
    sampler_owner candidate;
    sampler_owner control;
    std::vector<llama_token_data> full;

    sampling_pair(const llama_vocab & vocab, const char * rule, bool nested, llama_token trigger = LLAMA_TOKEN_NULL)
        : candidate(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free),
          control(nullptr, llama_sampler_free), full(vocab.n_tokens()) {
        llama_sampler * grammar =
            trigger == LLAMA_TOKEN_NULL
                ? llama_sampler_init_grammar(&vocab, rule, "root")
                : llama_sampler_init_grammar_lazy_patterns(&vocab, rule, "root", nullptr, 0, &trigger, 1);
        llama_sampler_chain_add(candidate.get(), grammar);
        llama_sampler * greedy = llama_sampler_init_greedy();
        if (nested) {
            llama_sampler * inner = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(inner, greedy);
            greedy = inner;
        }
        llama_sampler_chain_add(candidate.get(), greedy);
        control.reset(llama_sampler_clone(candidate.get()));
    }

    void compare(llama_context & context, std::vector<float> & logits, bool fast, bool accept = true) {
        for (size_t i = 0; i < full.size(); ++i) {
            full[i] = {static_cast<llama_token>(i), logits[i], 0.f};
        }
        llama_token_data_array all = {full.data(), full.size(), -1, false};
        llama_sampler_apply(control.get(), &all);
        BICORE_CHECK(all.selected >= 0);
        const llama_token expected = all.data[all.selected].id;
        if (!accept) {
            // The ordinary path can itself select a rejected token from a
            // malformed row. Exercise admission without accepting that token.
            BICORE_CHECK(llama_sampler_try_grammar_greedy(candidate.get(), logits.data(), logits.size()) ==
                         LLAMA_TOKEN_NULL);
            return;
        }
        const auto & scratch = static_cast<llama_sampler_chain *>(candidate->ctx)->cur;
        const size_t initial_size = scratch.size();
        const size_t before = outputs.synchronizations;
        const auto sample_count = llama_perf_sampler(candidate.get()).n_sample;
        outputs.logits = logits.data();
        const auto token = llama_sampler_sample(candidate.get(), &context, -1);
        BICORE_CHECK(token == expected);
        BICORE_CHECK(outputs.synchronizations == before + 1);
        BICORE_CHECK(scratch.size() == (fast ? initial_size : logits.size()));
        BICORE_CHECK(llama_perf_sampler(candidate.get()).n_sample == sample_count + 1);
        llama_sampler_accept(control.get(), token);
    }
};

llama_token token_for(const llama_vocab & vocab, std::string_view piece) {
    for (uint32_t i = 0; i < vocab.n_tokens(); ++i) {
        if (!vocab.is_eog(i) && vocab.token_to_piece(i) == piece) {
            return static_cast<llama_token>(i);
        }
    }
    BICORE_CHECK(false);
    return LLAMA_TOKEN_NULL;
}

static void ranked_grammar(const llama_vocab & vocab, llama_context & context) {
    const auto make_sampler = [&](const char * rule, float top_p) {
        const auto params = llama_sampler_chain_default_params();
        sampler_owner result(llama_sampler_chain_init(params), llama_sampler_free);
        auto * selection = llama_sampler_chain_init(params);
        llama_sampler_chain_add(selection, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(selection, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(selection, llama_sampler_init_temp(0.7f));
        llama_sampler_chain_add(selection, llama_sampler_init_dist(8));
        llama_sampler_chain_add(result.get(), llama_sampler_init_grammar(&vocab, rule, "root"));
        llama_sampler_chain_add(result.get(), selection);
        return result;
    };
    const auto rng = [](llama_sampler * sampler) -> const std::mt19937 & {
        auto * selection = llama_sampler_chain_get(sampler, 1);
        const auto * dist = llama_sampler_chain_get(selection, 3);
        return static_cast<const llama_sampler_dist *>(dist->ctx)->rng;
    };

    constexpr const char * active = "root ::= [a-zA-Z0-9_]+";
    auto initial = make_sampler(active, 0.95f);
    std::vector<llama_token_data> full(vocab.n_tokens());
    for (size_t i = 0; i < full.size(); ++i) {
        full[i] = {static_cast<llama_token>(i), 0.0f, 0.0f};
    }
    llama_token_data_array masked{full.data(), full.size(), -1, false};
    llama_sampler_apply(llama_sampler_chain_get(initial.get(), 0), &masked);
    std::vector<llama_token> allowed, rejected;
    for (const auto & item : full) {
        (std::isfinite(item.logit) ? allowed : rejected).push_back(item.id);
    }
    BICORE_CHECK(allowed.size() >= 60 && rejected.size() >= 220);

    std::vector<float> scores(full.size());
    const auto set_scores = [&](size_t rejects) {
        std::fill(scores.begin(), scores.end(), -100.0f);
        for (size_t i = 0; i < rejects; ++i) {
            scores[rejected[i]] = 20.0f - float(i) / 64;
        }
        for (size_t i = 0; i < 60; ++i) {
            scores[allowed[i]] = 5.0f - float(i) / 64;
        }
    };
    const auto compare = [&](llama_sampler * candidate, llama_sampler * reference, bool compact) {
        for (size_t i = 0; i < full.size(); ++i) {
            full[i] = {static_cast<llama_token>(i), scores[i], 0.0f};
        }
        llama_token_data_array row{full.data(), full.size(), -1, false};
        llama_sampler_apply(reference, &row);
        BICORE_CHECK(row.selected >= 0 && size_t(row.selected) < row.size);
        const auto expected = row.data[row.selected].id;
        llama_sampler_accept(reference, expected);
        outputs.logits = scores.data();
        const auto before = outputs.synchronizations;
        const auto count = llama_perf_sampler(candidate).n_sample;
        const auto actual = llama_sampler_sample(candidate, &context, -1);
        const auto * root = static_cast<const llama_sampler_chain *>(candidate->ctx);
        BICORE_CHECK(actual == expected && rng(candidate) == rng(reference));
        BICORE_CHECK(outputs.synchronizations == before + 1 && llama_perf_sampler(candidate).n_sample == count + 1);
        BICORE_CHECK(root->cur.size() == (compact ? 0 : scores.size()));
    };
    for (const auto rejects : {size_t(0), size_t(25), size_t(89), size_t(217)}) {
        auto candidate = make_sampler(active, 0.95f);
        sampler_owner reference(llama_sampler_clone(candidate.get()), llama_sampler_free);
        set_scores(rejects);
        for (unsigned step = 0; step < 4; ++step) {
            compare(candidate.get(), reference.get(), rejects != 217);
        }
    }
    for (const auto tie : {size_t(1), size_t(40)}) {
        auto candidate = make_sampler(active, 0.95f);
        sampler_owner reference(llama_sampler_clone(candidate.get()), llama_sampler_free);
        set_scores(25);
        scores[allowed[tie]] = scores[allowed[tie - 1]];
        compare(candidate.get(), reference.get(), false);
    }
    auto eog = make_sampler("root ::= [a-zA-Z0-9_]*", 0.0f);
    sampler_owner reference(llama_sampler_clone(eog.get()), llama_sampler_free);
    set_scores(25);
    scores[vocab.token_eos()] = 30.0f;
    compare(eog.get(), reference.get(), true);
}

} // namespace

// Keep the real model layout and vocabulary while leaving the inference
// implementation out of this fixture. Sampling must never request layer state.
struct llama_model::impl {};
llama_model::llama_model(const llama_model_params & params) : params(params) {}
llama_model::~llama_model() = default;
const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}
llama_rope_params llama_model::get_rope_params(const llama_cparams &, int) const {
    throw std::logic_error("unexpected RoPE request");
}
llama_rope_params llama_model::get_rope_params_indexer(const llama_cparams &, int) const {
    throw std::logic_error("unexpected indexer RoPE request");
}
float llama_model::get_yarn_attn_factor(const llama_cparams &) const {
    throw std::logic_error("unexpected YaRN request");
}
llama_memory_i * llama_model::create_memory(const llama_memory_params &, const llama_cparams &) const {
    throw std::logic_error("unexpected memory allocation");
}
llama_model::memory_layers llama_model::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    throw std::logic_error("unexpected memory layer request");
}

// Supply context outputs and synchronization for the real sampler.
llama_context::llama_context(const llama_model & model, llama_context_params, ggml_webgpu_context_storage_status *)
    : model(model), qwen4_t1_model_admitted(false) {}
llama_context::~llama_context() = default;
void llama_context::synchronize() {
    ++outputs.synchronizations;
}
const llama_model & llama_context::get_model() const {
    return model;
}
float * llama_context::get_logits_ith(int32_t) {
    return outputs.logits;
}
llama_token llama_context::get_sampled_token_ith(int32_t) {
    return outputs.sampled;
}
float * llama_context::get_sampled_logits_ith(int32_t) {
    return nullptr;
}
float * llama_context::get_sampled_probs_ith(int32_t) {
    return nullptr;
}
const llama_token * llama_context::get_sampled_candidates_ith(int32_t) {
    return nullptr;
}
size_t llama_context::get_sampled_logits_count(int32_t) {
    return 0;
}
size_t llama_context::get_sampled_probs_count(int32_t) {
    return 0;
}
const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

int main(int argc, char ** argv) {
    BICORE_CHECK(argc == 2);
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, argv[1], splits, nullptr, LLAMA_LOAD_MODE_NONE, false, true,
                              false, nullptr, nullptr);
    vocabulary_only_model model;
    model.vocab.load(loader, loader.llm_kv);
    const auto & vocab = model.vocab;
    llama_context context(model, {});
    const auto a = token_for(vocab, "a");
    const auto b = token_for(vocab, "b");
    const auto bang = token_for(vocab, "!");
    const auto eog = vocab.token_eos();
    BICORE_CHECK(vocab.is_eog(eog));
    constexpr float inf = std::numeric_limits<float>::infinity();
    const auto row = [&](llama_token first, llama_token second, float top = 10.f) {
        std::vector<float> values(vocab.n_tokens(), -100.f);
        values[first] = top;
        values[second] = 9.f;
        return values;
    };

    for (bool nested : {false, true}) {
        sampling_pair sequence(vocab, "root ::= \"ab\"", nested);
        auto scores = row(a, b, inf);
        sequence.compare(context, scores, true);
        // The previous acceptance must have advanced the grammar from a to b.
        sequence.compare(context, scores, false);
        scores = row(eog, b);
        sequence.compare(context, scores, true);

        sampling_pair tied(vocab, "root ::= [ab]", nested);
        scores = row(a, b, 9.f);
        tied.compare(context, scores, true);

        sampling_pair lazy(vocab, "root ::= \"!b\"", nested, bang);
        scores = row(bang, a);
        lazy.compare(context, scores, true);
        scores = row(a, b);
        lazy.compare(context, scores, false);

        sampling_pair invalid(vocab, "root ::= \"a\"", nested);
        scores[0] = std::numeric_limits<float>::quiet_NaN();
        invalid.compare(context, scores, false, false);
        scores.assign(scores.size(), -inf);
        invalid.compare(context, scores, false, false);
    }

    ranked_grammar(vocab, context);

    sampling_pair backend(vocab, "root ::= \"b\"", true);
    auto scores = row(a, b);
    outputs.logits = scores.data();
    sampler_owner raw(llama_sampler_init_greedy(), llama_sampler_free);
    BICORE_CHECK(llama_sampler_sample(raw.get(), &context, -1) == a);
    outputs.sampled = b;
    BICORE_CHECK(llama_sampler_sample(backend.candidate.get(), &context, -1) == b);
    BICORE_CHECK(static_cast<llama_sampler_chain *>(backend.candidate->ctx)->cur.empty());
}
