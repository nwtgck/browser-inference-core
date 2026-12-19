#pragma once

#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>

namespace llama_grammar_rank_profile {

enum class outcome { rank, too_few, tied, nonfinite, reordered, waiting, unavailable };

inline const char * name(outcome value) {
    switch (value) {
    case outcome::rank:
        return "rank";
    case outcome::too_few:
        return "too-few";
    case outcome::tied:
        return "tied";
    case outcome::nonfinite:
        return "nonfinite";
    case outcome::reordered:
        return "reordered";
    case outcome::waiting:
        return "waiting";
    case outcome::unavailable:
        return "unavailable";
    }
    return "unavailable";
}

struct observation {
    outcome result = outcome::reordered;
    size_t eligible = 0;
    size_t required = 0;
};

// The caller supplies the immutable logits and the same ID-ordered row after
// built-in grammar applied its masks. Only counts leave the profile runtime.
inline observation observe(const float * logits, const llama_token_data * masked, size_t count) {
    constexpr size_t top_k = 40;
    constexpr auto lower = std::greater<float>{};
    std::array<float, top_k> scores;
    size_t eligible = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto raw = logits[i];
        const auto score = masked[i].logit;
        if ((!std::isfinite(raw) && raw != -INFINITY) || (!std::isfinite(score) && score != -INFINITY)) {
            return {outcome::nonfinite};
        }
        if (masked[i].id != llama_token(i) || (score != -INFINITY && score != raw)) {
            return {outcome::reordered};
        }
        if (score == -INFINITY) {
            continue;
        }
        if (eligible < top_k) {
            scores[eligible] = score;
            if (eligible + 1 == top_k) {
                std::make_heap(scores.begin(), scores.end(), lower);
            }
        } else if (score > scores.front()) {
            std::pop_heap(scores.begin(), scores.end(), lower);
            scores.back() = score;
            std::push_heap(scores.begin(), scores.end(), lower);
        }
        ++eligible;
    }
    if (eligible < top_k) {
        return {outcome::too_few, eligible};
    }
    const auto threshold = scores.front();
    size_t required = 0, eligible_cutoff = 0;
    for (size_t i = 0; i < count; ++i) {
        required += logits[i] >= threshold;
        eligible_cutoff += masked[i].logit == threshold;
    }
    // Ties in the selected scores or at the selection boundary can change
    // the ID order seen by the ordinary RNG. Keep them in a separate bucket.
    std::sort_heap(scores.begin(), scores.end(), lower);
    if (eligible_cutoff != 1 || std::adjacent_find(scores.begin(), scores.end()) != scores.end()) {
        return {outcome::tied, eligible};
    }
    return {outcome::rank, eligible, required};
}

} // namespace llama_grammar_rank_profile
