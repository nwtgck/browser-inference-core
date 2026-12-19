#include "grammar-rank-observation.hpp"
#include "support/check.hpp"

#include <array>
#include <limits>

int main() {
    using llama_grammar_rank_profile::outcome;

    constexpr auto masked_logit = -std::numeric_limits<float>::infinity();
    std::array<float, 128> logits;
    std::array<llama_token_data, logits.size()> masked;
    for (size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>(logits.size() - i);
        masked[i] = {static_cast<llama_token>(i), i % 2 ? logits[i] : masked_logit, 0.0f};
    }
    const auto observe = [&](size_t count) {
        return llama_grammar_rank_profile::observe(logits.data(), masked.data(), count);
    };
    const auto rank = observe(logits.size());
    BICORE_CHECK(rank.result == outcome::rank);
    BICORE_CHECK(rank.eligible == 64);
    BICORE_CHECK(rank.required == 80);
    const auto too_few = observe(78);
    BICORE_CHECK(too_few.result == outcome::too_few);
    BICORE_CHECK(too_few.eligible == 39);
    BICORE_CHECK(too_few.required == 0);

    logits[81] = masked[81].logit = logits[79];
    BICORE_CHECK(observe(logits.size()).result == outcome::tied);
    masked[1].id = 2;
    BICORE_CHECK(observe(logits.size()).result == outcome::reordered);
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    BICORE_CHECK(observe(logits.size()).result == outcome::nonfinite);
}
