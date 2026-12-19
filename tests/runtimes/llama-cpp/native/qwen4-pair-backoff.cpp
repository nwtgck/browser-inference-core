#include "llama-qwen4-device-t1.h"
#include "support/check.hpp"

static void expect_delay(llama_qwen4_pair_backoff & backoff, int expected) {
    BICORE_CHECK(!backoff.take_single_decode());
    backoff.reject();
    BICORE_CHECK(!backoff.take_single_decode());
    backoff.reject();
    for (int i = 0; i < expected; ++i) {
        BICORE_CHECK(backoff.take_single_decode());
    }
    BICORE_CHECK(!backoff.take_single_decode());
}

int main() {
    llama_qwen4_pair_backoff backoff;
    expect_delay(backoff, 4);
    expect_delay(backoff, 8);
    expect_delay(backoff, 16);
    expect_delay(backoff, 16);

    // Either successful publication or output retirement restores fresh state.
    backoff.reject();
    backoff.reset();
    expect_delay(backoff, 4);
    backoff.reject();
    backoff.reject();
    BICORE_CHECK(backoff.take_single_decode());
    backoff.reset();
    expect_delay(backoff, 4);
}
