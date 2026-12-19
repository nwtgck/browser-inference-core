#pragma once

#include "llama-qwen4-device-t1.h"
#include "ggml-backend.h"
#include "ggml-webgpu-qwen4-exact.h"
#include "llama-sampler.h"

#include <algorithm>
#include <cstring>
#include <optional>

#include <array>
#include <memory>

struct llama_context;
class llama_memory_hybrid_idx_context;
struct ggml_webgpu_qwen4_exact_result;
struct llama_qwen4_window_plan;

inline constexpr uint32_t llama_qwen4_window_depth = 3;

struct llama_qwen4_window_stamp {
    uint64_t ticket = 0;
    uint64_t generation = 0;
    uint64_t epoch = 0;
    llama_pos position = -1;

    bool operator==(const llama_qwen4_window_stamp & other) const noexcept {
        return ticket == other.ticket && generation == other.generation && epoch == other.epoch &&
               position == other.position;
    }
};

inline constexpr size_t llama_qwen4_window_rank_width = GGML_WEBGPU_QWEN4_COMPACT_COUNT;

struct llama_qwen4_window_rank_row {
    llama_qwen4_window_stamp stamp;
    uint32_t ordinal = UINT32_MAX;
    uint32_t count = 0;
    std::array<ggml_webgpu_qwen4_compact_entry, llama_qwen4_window_rank_width> entries{};

    bool valid(const llama_qwen4_window_stamp & expected, uint32_t index, uint32_t vocabulary) const noexcept {
        if (!(stamp == expected) || ordinal != index || !vocabulary ||
            count != std::min<size_t>(vocabulary, entries.size()))
            return false;

        uint32_t previous = UINT32_MAX;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t bits = entries[i].logit_bits;
            const uint32_t magnitude = bits & 0x7fffffffu;
            const uint32_t ordered =
                magnitude == 0 ? 0x80000000u : bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
            if (entries[i].token >= vocabulary || magnitude >= 0x7f800000u || ordered >= previous)
                return false;
            for (uint32_t prior = 0; prior < i; ++prior) {
                if (entries[prior].token == entries[i].token)
                    return false;
            }
            previous = ordered;
        }
        return true;
    }

    bool contains(llama_token token) const noexcept {
        for (uint32_t i = 0; i < count; ++i) {
            if (entries[i].token == uint32_t(token))
                return true;
        }
        return false;
    }

    bool same_candidates(const ggml_webgpu_qwen4_compact_entry * other, size_t other_count) const noexcept {
        if (count != other_count)
            return false;
        for (uint32_t i = 0; i < count; ++i) {
            if (entries[i].token != other[i].token || entries[i].logit_bits != other[i].logit_bits)
                return false;
        }
        return true;
    }
};

struct llama_qwen4_window_draws {
    uint32_t drawn = 0;
    uint32_t matching = 0;

    bool can_finish(uint32_t sampled, uint32_t accepted) const noexcept {
        return sampled == drawn && accepted <= matching;
    }

    // Caller first authenticates the complete offer and leases its sampler.
    // A mismatch leaves the actual sampled ID with the caller and blocks the
    // next ordinal. The terminal row can be sampled but never evaluated here.
    llama_token sample(llama_sampler * sampler, const llama_qwen4_window_rank_row & row, uint32_t ordinal,
                       uint32_t evaluated, llama_token proposed) {
        if (ordinal != drawn || ordinal != row.ordinal || drawn != matching || ordinal > evaluated || !row.count ||
            row.count > row.entries.size())
            return LLAMA_TOKEN_NULL;

        std::array<llama_token_data, llama_qwen4_window_rank_width> values;
        for (uint32_t i = 0; i < row.count; ++i) {
            const auto & entry = row.entries[i];
            float logit;
            static_assert(sizeof(logit) == sizeof(entry.logit_bits));
            std::memcpy(&logit, &entry.logit_bits, sizeof(logit));
            values[i] = {llama_token(entry.token), logit, 0.0f};
        }
        llama_token_data_array candidates{values.data(), row.count, -1, true};
        const auto actual = llama_sampler_qwen4_commit(sampler, candidates);
        if (actual == LLAMA_TOKEN_NULL)
            return actual;
        ++drawn;
        if (ordinal < evaluated && actual == proposed)
            ++matching;
        return actual;
    }
};

struct llama_qwen4_window_request {
    llama_qwen4_window_stamp stamp;
    uint32_t count = 0;
    std::array<llama_memory_hybrid_idx_context *, llama_qwen4_window_depth> views{};
    llama_token previous = LLAMA_TOKEN_NULL;
    llama_token older = LLAMA_TOKEN_NULL;
    std::optional<llama_qwen4_sampler_preview> preview;
};

struct llama_qwen4_window_receipt {
    llama_qwen4_window_stamp stamp;
    llama_token seed = LLAMA_TOKEN_NULL;
    bool offered = false;
    uint32_t evaluated = 0;
    std::array<llama_token, llama_qwen4_window_depth + 1> ids{};
    std::array<llama_qwen4_window_rank_row, llama_qwen4_window_depth + 1> ranks;
};

struct llama_qwen4_window_retained {
    llama_qwen4_window_stamp stamp;
    bool ready = false;
    uint32_t count = 0;
    llama_token next = LLAMA_TOKEN_NULL;
    bool replay_required = false;
};

// One context exclusively owns one adapter, including the backing storage for
// sealed graphs, per-stage inputs, protected bytes and retained logits. All
// methods refer to the same producer queue. The construction step may create
// pipeline/storage objects, but must issue no evaluation or state writes.
class llama_qwen4_window_device {
  public:
    virtual ~llama_qwen4_window_device() = default;
    virtual ggml_backend_t producer() const noexcept = 0;
    virtual uint64_t device_epoch() const noexcept = 0;
    virtual bool supports_ranked() const noexcept {
        return false;
    }

    // Seal views before submission. Return the separately authenticated base
    // seed even if the appended packet failed. If seed is present, the
    // producer's exact selector has finished the base generation in-place;
    // the original F32 base snapshot must remain readable via exact_v1.
    virtual llama_qwen4_window_receipt run(const llama_qwen4_window_request & request) noexcept = 0;

    // A short positive prefix may report an ordered full restore together
    // with replay_required. Llama then evaluates that prefix through its
    // normal T1 graph. For zero, restore even when the offer was invalid;
    // the result then does not need a next token. This may run after admission
    // or submission failure and must prove retirement before releasing views.
    virtual llama_qwen4_window_retained settle(uint32_t accepted, const llama_token * expected) noexcept = 0;

    // Only after positive settlement. Return a readable isolated F32 row of
    // the retained prefix's next logits and release any replay resources.
    virtual std::unique_ptr<llama_qwen4_device_t1> take_output() noexcept = 0;
};

using llama_qwen4_window_factory = std::unique_ptr<llama_qwen4_window_device> (*)(
    llama_context & context, ggml_backend_t producer, ggml_webgpu_qwen4_exact_result * selector);
using llama_qwen4_window_sealer = std::unique_ptr<llama_qwen4_window_plan> (*)(
    llama_context & context, ggml_backend_t producer, const llama_qwen4_window_request & request);

// Provider integration owns this factory. The base bridge installs a factory
// that declines admission until the provider supports sealed multi-step views.
std::unique_ptr<llama_qwen4_window_device> llama_make_qwen4_window_device(llama_context & context,
                                                                          ggml_backend_t producer,
                                                                          ggml_webgpu_qwen4_exact_result * selector);

struct llama_qwen4_window_pending {
    llama_qwen4_window_request request;
    std::array<std::unique_ptr<llama_memory_hybrid_idx_context>, llama_qwen4_window_depth - 1> suffix;
    std::unique_ptr<llama_qwen4_window_device> device;
    llama_qwen4_window_receipt receipt;
    llama_sampler * sampler = nullptr;
    llama_qwen4_window_draws draws;
};

inline bool llama_qwen4_window_counts(uint32_t evaluated, uint32_t sampled, uint32_t accepted) noexcept {
    return evaluated <= llama_qwen4_window_depth && accepted <= evaluated && sampled >= accepted &&
           sampled - accepted <= 1;
}

template <typename IsEog>
bool llama_qwen4_window_offer(const llama_qwen4_window_request & request, const llama_qwen4_window_receipt & receipt,
                              uint32_t vocabulary, IsEog is_eog) {
    const auto valid_id = [vocabulary](llama_token token) { return token >= 0 && uint32_t(token) < vocabulary; };
    if (!receipt.offered || !(receipt.stamp == request.stamp) || receipt.evaluated > request.count ||
        receipt.evaluated > llama_qwen4_window_depth || !valid_id(receipt.seed) ||
        (!request.preview && receipt.ids[0] != receipt.seed)) {
        return false;
    }
    for (uint32_t i = 0; i <= receipt.evaluated; ++i) {
        const auto proposed = receipt.ids[i];
        const bool executed = i < receipt.evaluated;
        if (request.preview) {
            const auto & row = receipt.ranks[i];
            if (!row.valid(request.stamp, i, vocabulary) || (executed && (!valid_id(proposed) || is_eog(proposed))) ||
                (proposed != LLAMA_TOKEN_NULL && (!valid_id(proposed) || !row.contains(proposed))))
                return false;
            continue;
        }
        if (receipt.ranks[i].count || !valid_id(proposed) || (executed && is_eog(proposed))) {
            return false;
        }
    }
    return true;
}
