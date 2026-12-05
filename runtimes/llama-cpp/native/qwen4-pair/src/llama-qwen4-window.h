#pragma once

#include "llama-qwen4-device-t1.h"
#include "ggml-backend.h"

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

struct llama_qwen4_window_request {
    llama_qwen4_window_stamp stamp;
    uint32_t count = 0;
    std::array<llama_memory_hybrid_idx_context *, llama_qwen4_window_depth> views{};
    llama_token previous = LLAMA_TOKEN_NULL;
    llama_token older = LLAMA_TOKEN_NULL;
};

struct llama_qwen4_window_receipt {
    llama_qwen4_window_stamp stamp;
    llama_token seed = LLAMA_TOKEN_NULL;
    bool offered = false;
    uint32_t evaluated = 0;
    std::array<llama_token, llama_qwen4_window_depth + 1> ids{};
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
        receipt.evaluated > llama_qwen4_window_depth || !valid_id(receipt.seed) || receipt.ids[0] != receipt.seed) {
        return false;
    }
    for (uint32_t i = 0; i <= receipt.evaluated; ++i) {
        if (!valid_id(receipt.ids[i]) || (i < receipt.evaluated && is_eog(receipt.ids[i]))) {
            return false;
        }
    }
    return true;
}
