#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace qwen4_provider_window {

inline constexpr unsigned max_steps = 3;
inline constexpr unsigned max_eog = 16;
inline constexpr unsigned progress_words = 67;
inline constexpr unsigned header_words = 16;
inline constexpr unsigned slot_words = header_words + progress_words;
inline constexpr uint32_t token_mask = (1u << 18) - 1;
inline constexpr uint32_t no_token = UINT32_MAX;

enum class stop : uint32_t { complete = 1, missing_row = 2, eog = 3 };

struct identity {
    uint64_t transaction, device_epoch, prefix_revision;
    const void * owner;
    const void * queue;
    uint32_t model_generation, cache_generation;
    bool operator==(const identity &) const = default;
};

struct phase {
    uint64_t graph_generation;
    uint32_t position, tag, batches;
};

struct ranked_plan {
    uint64_t seed_generation;
    float top_p, temperature;
    std::array<float, max_steps> draws;
};

struct plan {
    identity key;
    std::array<phase, max_steps> phases;
    uint32_t count, vocabulary, seed_tag;
    int32_t older, previous;
    uint32_t n_eog;
    std::array<uint32_t, max_eog> eog_tokens;
    std::optional<ranked_plan> ranking = std::nullopt;
};

inline constexpr uint32_t retained_row_protocol = 0x514c4301u;
using retained_row_wire = std::array<uint32_t, 16>;

struct wire {
    std::array<uint32_t, 2> seed;
    std::array<std::array<uint32_t, slot_words>, max_steps> steps;
    std::array<uint32_t, 2> terminal_transaction;
    std::array<uint32_t, 2> checkpoint_transaction;
    retained_row_wire captured;
};
static_assert(sizeof(wire) == sizeof(uint32_t) * (22 + max_steps * slot_words));

inline constexpr size_t ranks_per_row = 40;
using compact_rank_wire = std::array<uint32_t, 4 + 2 * ranks_per_row>;
using ranked_rows = std::array<compact_rank_wire, max_steps + 1>;

struct ranked_wire {
    wire train;
    std::array<uint32_t, 2> original_seed;
    ranked_rows rows;
};
static_assert(sizeof(ranked_wire) == sizeof(wire) + 8 + sizeof(ranked_rows));

struct offered {
    std::array<uint32_t, max_steps> inputs{};
    unsigned completed = 0;
    uint32_t next = no_token;
    stop terminal = stop::complete;
};

struct result {
    std::optional<uint32_t> base;
    std::optional<offered> prefix;
    bool checkpoint = false;
    unsigned captured = 0;
    const ranked_rows * ranks = nullptr;
};

inline bool valid_tag(uint32_t tag) {
    return tag && tag < (1u << 14);
}
inline uint32_t stamp(uint32_t tag, uint32_t token) {
    return tag << 18 | token;
}
inline uint64_t join(uint32_t low, uint32_t high) {
    return low | uint64_t(high) << 32;
}

inline bool admissible(const plan & p) {
    const auto & id = p.key;
    if (!id.transaction || !id.device_epoch || !id.owner || !id.queue || !id.model_generation || !id.cache_generation ||
        p.count > max_steps || !p.vocabulary || p.vocabulary > token_mask + 1 || !valid_tag(p.seed_tag) ||
        p.n_eog > max_eog || p.older >= int64_t(p.vocabulary) || p.previous >= int64_t(p.vocabulary))
        return false;
    if (p.ranking && (!p.ranking->seed_generation || !std::isfinite(p.ranking->top_p) || p.ranking->top_p < 0 ||
                      p.ranking->top_p > 1 || !(p.ranking->temperature > 0) || !std::isfinite(p.ranking->temperature) ||
                      std::any_of(p.ranking->draws.begin(), p.ranking->draws.end(),
                                  [](float draw) { return !std::isfinite(draw) || draw < 0 || draw > 1; })))
        return false;
    for (unsigned i = 0; i < p.n_eog; ++i) {
        const auto end = p.eog_tokens.begin() + i;
        if (p.eog_tokens[i] >= p.vocabulary || std::find(p.eog_tokens.begin(), end, p.eog_tokens[i]) != end)
            return false;
    }
    for (unsigned i = 0; i < p.count; ++i) {
        const auto & item = p.phases[i];
        if (!item.graph_generation || item.position > uint32_t(std::numeric_limits<int32_t>::max()) ||
            !valid_tag(item.tag) || item.tag == p.seed_tag || !item.batches || item.batches > progress_words ||
            (i && item.position != p.phases[i - 1].position + 1))
            return false;
        for (unsigned prior = 0; prior < i; ++prior)
            if (p.phases[prior].tag == item.tag)
                return false;
    }
    return true;
}

inline bool is_eog(const plan & p, uint32_t token) {
    const auto end = p.eog_tokens.begin() + p.n_eog;
    return std::find(p.eog_tokens.begin(), end, token) != end;
}

// A malformed speculative receipt cannot authorize any prefix. A separately
// authenticated base selector remains available for the caller's ordinary retry.
inline result verify(const plan & p, const identity & live, const wire & observed) {
    if (p.key != live || !admissible(p) ||
        join(observed.terminal_transaction[0], observed.terminal_transaction[1]) != live.transaction)
        return {};

    result result{};
    result.checkpoint =
        p.count && join(observed.checkpoint_transaction[0], observed.checkpoint_transaction[1]) == live.transaction;
    if (observed.seed[0] >= p.vocabulary || observed.seed[1] != stamp(p.seed_tag, observed.seed[0]))
        return result;
    result.base = observed.seed[0];
    if (p.count && !result.checkpoint)
        return result;

    offered accepted{};
    auto token = observed.seed[0];
    bool stopped = is_eog(p, token);
    if (stopped)
        accepted.terminal = stop::eog;
    for (unsigned i = 0; i < max_steps; ++i) {
        const auto & row = observed.steps[i];
        if (stopped || i >= p.count) {
            if (std::any_of(row.begin(), row.end(), [](uint32_t word) { return word != 0; }))
                return result;
            continue;
        }
        const auto & phase = p.phases[i];
        const auto expected = stamp(phase.tag, token);
        if (join(row[0], row[1]) != live.transaction || join(row[2], row[3]) != live.device_epoch ||
            join(row[4], row[5]) != phase.graph_generation || row[6] != live.model_generation ||
            row[7] != live.cache_generation || row[8] != i || row[9] != phase.position || row[10] != expected ||
            row[14] || row[15])
            return result;
        const auto state = static_cast<stop>(row[12]);
        if (state == stop::missing_row) {
            if (row[13] || row[11] != no_token)
                return result;
            stopped = true;
        } else {
            if ((state != stop::complete && state != stop::eog) || row[13] != phase.batches ||
                row[11] >> 18 != phase.tag)
                return result;
            accepted.inputs[accepted.completed++] = token;
            token = row[11] & token_mask;
            if (token >= p.vocabulary || ((state == stop::eog) != is_eog(p, token)))
                return result;
            stopped = state == stop::eog;
        }
        for (unsigned j = 0; j < progress_words; ++j)
            if (row[header_words + j] != (j < row[13] ? expected : 0))
                return result;
        accepted.terminal = state;
    }
    accepted.next = token;
    result.prefix = accepted;
    return result;
}

// Structural proof comes from the same one-map record as greedy windows.
// Bind the compact packets to the issued graph generations before exposing
// them to the CPU sampler. The independent original seed remains usable even
// if a ranking command was skipped or the proposed input train was invalid.
inline result verify_ranked(const plan & p, const identity & live, const ranked_wire & observed) {
    auto checked = verify(p, live, observed.train);
    checked.base.reset();
    if (!p.ranking || p.key != live || !admissible(p) ||
        join(observed.train.terminal_transaction[0], observed.train.terminal_transaction[1]) != live.transaction ||
        observed.original_seed[0] >= p.vocabulary ||
        observed.original_seed[1] != stamp(p.seed_tag, observed.original_seed[0])) {
        checked.prefix.reset();
        return checked;
    }
    checked.base = observed.original_seed[0];
    if (!checked.prefix)
        return checked;
    for (unsigned i = 0; i <= checked.prefix->completed; ++i) {
        const auto generation = i == 0 ? p.ranking->seed_generation : p.phases[i - 1].graph_generation;
        const auto & row = observed.rows[i];
        if (join(row[0], row[1]) != generation || row[2] != std::min<uint32_t>(p.vocabulary, ranks_per_row) ||
            row[3] != 1 || (i == 0 && row[4] != *checked.base)) {
            checked.prefix.reset();
            return checked;
        }
    }
    checked.ranks = &observed.rows;
    return checked;
}

// Call only with the terminal wire read from the still-owned pending window.
// A wrong or absent retention stamp disables the copy optimization; verify()
// remains authoritative for the validity of the offered token prefix.
inline bool retains_offered_row(const plan & request, const identity & live, const result & verified,
                                const retained_row_wire & captured, unsigned accepted) {
    if (!verified.checkpoint || !verified.prefix || accepted == 0 || accepted > request.count ||
        accepted != verified.prefix->completed || request.key != live) {
        return false;
    }
    const auto & prefix = *verified.prefix;
    const auto & phase = request.phases[accepted - 1];
    return captured[0] == retained_row_protocol && captured[1] == accepted &&
           join(captured[2], captured[3]) == live.transaction && join(captured[4], captured[5]) == live.device_epoch &&
           join(captured[6], captured[7]) == live.prefix_revision &&
           join(captured[8], captured[9]) == phase.graph_generation &&
           captured[10] == stamp(phase.tag, prefix.inputs[accepted - 1]) &&
           captured[11] == stamp(phase.tag, prefix.next) &&
           captured[12] == uint32_t(is_eog(request, prefix.next) ? stop::eog : stop::complete) &&
           captured[13] == request.vocabulary;
}

inline std::array<uint32_t, 36> parameters(const plan & p, unsigned i) {
    const auto & key = p.key;
    const auto & phase = p.phases[i];
    std::array<uint32_t, 36> words{
        uint32_t(key.transaction),
        uint32_t(key.transaction >> 32),
        uint32_t(key.device_epoch),
        uint32_t(key.device_epoch >> 32),
        uint32_t(phase.graph_generation),
        uint32_t(phase.graph_generation >> 32),
        key.model_generation,
        key.cache_generation,
        i,
        phase.position,
        phase.tag,
        i ? p.phases[i - 1].tag : p.seed_tag,
        phase.batches,
        p.vocabulary,
        uint32_t(p.older),
        uint32_t(p.previous),
        p.n_eog,
    };
    std::copy_n(p.eog_tokens.begin(), p.n_eog, words.begin() + 17);
    return words;
}

} // namespace qwen4_provider_window
