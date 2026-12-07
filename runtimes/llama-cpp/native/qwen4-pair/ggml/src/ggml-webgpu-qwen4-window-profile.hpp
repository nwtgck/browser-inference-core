#pragma once

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)

#include <chrono>
#include <cinttypes>
#include <cstdio>

extern "C" int lcb_webgpu_profile_production_mode();

namespace qwen4_window_profile {

using clock = std::chrono::steady_clock;
using micros = std::chrono::microseconds;

inline int64_t elapsed(clock::time_point start) {
    return std::chrono::duration_cast<micros>(clock::now() - start).count();
}

struct record {
    const bool enabled = lcb_webgpu_profile_production_mode() != 0;
    const clock::time_point start = enabled ? clock::now() : clock::time_point{};
};

// Keep phases on the operation's stack while JSPI is suspended.
class phase {
  public:
    phase(const record & parent, int64_t & duration)
        : duration(parent.enabled ? &duration : nullptr), start(parent.enabled ? clock::now() : clock::time_point{}) {}
    ~phase() {
        finish();
    }
    phase(const phase &) = delete;
    phase & operator=(const phase &) = delete;

    void finish() {
        if (duration) {
            *duration = elapsed(start);
            duration = nullptr;
        }
    }

  private:
    int64_t * duration;
    clock::time_point start;
};

struct context : record {
    context(uint32_t requested, bool ranked) : requested(requested), ranked(ranked) {}
    ~context() {
        if (!enabled)
            return;
        std::fprintf(stderr,
                     "\nwebgpu_window_phase_v1 context ticket=%" PRIu64 " ranked=%u requested=%" PRIu32
                     " evaluated=%" PRIu32 " published=%u total_us=%" PRId64 " factory_us=%" PRId64 " base_us=%" PRId64
                     " reserve_us=%" PRId64 " device_us=%" PRId64 " finalize_us=%" PRId64 "\n",
                     ticket, unsigned(ranked), requested, evaluated, unsigned(published), elapsed(start), factory_us,
                     base_us, reserve_us, device_us, finalize_us);
    }

    const uint32_t requested;
    const bool ranked;
    uint64_t ticket = 0;
    uint32_t evaluated = 0;
    bool published = false;
    int64_t factory_us = -1, base_us = -1, reserve_us = -1, device_us = -1, finalize_us = -1;
};

struct registry : record {
    registry(uint64_t ticket, uint32_t requested) : ticket(ticket), requested(requested) {}
    ~registry() {
        if (!enabled)
            return;
        std::fprintf(stderr,
                     "\nwebgpu_window_phase_v1 registry ticket=%" PRIu64 " requested=%" PRIu32 " total_us=%" PRId64
                     " seal_us=%" PRId64 " create_us=%" PRId64 " submit_wait_us=%" PRId64 "\n",
                     ticket, requested, elapsed(start), seal_us, create_us, submit_wait_us);
    }

    const uint64_t ticket;
    const uint32_t requested;
    int64_t seal_us = -1, create_us = -1, submit_wait_us = -1;
};

struct provider : record {
    provider(uint64_t ticket, uint32_t requested) : ticket(ticket), requested(requested) {}
    ~provider() {
        if (!enabled)
            return;
        std::fprintf(stderr,
                     "\nwebgpu_window_phase_v1 provider ticket=%" PRIu64 " requested=%" PRIu32
                     " reused=%u total_us=%" PRId64 " undo_us=%" PRId64 " ranked_setup_us=%" PRId64
                     " retention_setup_us=%" PRId64 " bind_us=%" PRId64 " encode_submit_us=%" PRId64
                     " collect_us=%" PRId64 " map_wait_us=%" PRId64 "\n",
                     ticket, requested, unsigned(reused), elapsed(start), undo_us, ranked_setup_us, retention_setup_us,
                     bind_us, encode_submit_us, collect_us, map_wait_us);
    }

    const uint64_t ticket;
    const uint32_t requested;
    bool reused = false;
    int64_t undo_us = -1, ranked_setup_us = -1, retention_setup_us = -1, bind_us = -1, encode_submit_us = -1,
            collect_us = -1, map_wait_us = -1;
};

} // namespace qwen4_window_profile

#endif
