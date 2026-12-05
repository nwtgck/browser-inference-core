#pragma once

#include "llama.h"

struct ggml_webgpu_qwen4_compact_entry;

// Keep learning rows with single-token decodes between unsuccessful proposals.
// A committed follow-on is evidence that the short retry interval works again.
class llama_qwen4_pair_backoff {
  public:
    constexpr bool take_single_decode() noexcept {
        if (!remaining) {
            return false;
        }
        --remaining;
        return true;
    }

    constexpr void reject() noexcept {
        if (++rejections == 2) {
            rejections = 0;
            remaining = next_delay;
            if (next_delay < 16) {
                next_delay *= 2;
            }
        }
    }

    constexpr void reset() noexcept {
        *this = {};
    }

  private:
    uint8_t remaining = 0;
    uint8_t next_delay = 4;
    uint8_t rejections = 0;
};

enum class llama_qwen4_device_t1_status {
    pending,
    complete,
    miss,
    eog,
    failed,
    aborted,
};

struct llama_qwen4_device_t1_receipt {
    uint64_t ticket = 0;
    uint64_t selector_generation = 0;
    uint64_t device_epoch = 0;
    llama_pos position = -1;
    llama_token token = LLAMA_TOKEN_NULL;
    llama_qwen4_device_t1_status status = llama_qwen4_device_t1_status::pending;
    llama_token next_token = LLAMA_TOKEN_NULL; // Selected from the retained second logits.
};

struct llama_qwen4_device_logits_span {
    const void * buffer = nullptr;
    size_t offset = 0;
    size_t size = 0;
};

// Owned by one llama context. The adapter must be attached before it can
// execute any operation that writes a reserved destination. It holds the
// queue, row backups and isolated logits strongly through use and release. Its
// nonzero epoch identifies that queue for the lifetime of the llama context.
// Adapter calls must not reenter the owning context.
class llama_qwen4_device_t1 {
  public:
    virtual ~llama_qwen4_device_t1() = default;

    virtual uint64_t device_epoch() const noexcept = 0;
    virtual llama_qwen4_device_logits_span logits_span() const noexcept = 0;

    // Report complete only when all cache rows hit and all guarded writes and
    // the isolated output retired successfully on the producer's queue.
    virtual llama_qwen4_device_t1_receipt completion() noexcept = 0;

    // Restore any touched base attention K/V bytes (or prove none were
    // written) before further use on the same queue. False means the context
    // cannot continue. No future graph may overwrite or reuse these bindings
    // before the ordered rollback. The adapter owns in-flight references.
    virtual bool rollback() noexcept = 0;

    // Release undo ownership after llama has atomically published the state.
    // This cannot enqueue work, modify the isolated row or fail.
    virtual void accept() noexcept = 0;

    // Optional lazy read of the exact committed row for legacy raw getters.
    virtual bool read_logits(float * dst, size_t count) noexcept = 0;
    virtual size_t read_compact(ggml_webgpu_qwen4_compact_entry *, size_t) const noexcept {
        return 0;
    }
};
