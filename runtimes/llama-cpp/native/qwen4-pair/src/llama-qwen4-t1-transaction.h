#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

enum lcb_qwen4_t1_status {
    LCB_QWEN4_T1_READY,
    LCB_QWEN4_T1_MISS,
    LCB_QWEN4_T1_UNSUPPORTED,
    LCB_QWEN4_T1_ABORTED,
    LCB_QWEN4_T1_FAILED,
};

// Private native adapter. One producer must own the context and memory until
// finish. Read-only output and state access see the last committed step.
struct llama_context * lcb_llama_init_qwen4_pending_t1(struct llama_model * model,
                                                       const struct llama_context_params * params);

// Prepare fixes memory owners and position without reading a token or running a graph.
int lcb_llama_qwen4_prepare_t1(struct llama_context * ctx, llama_pos pos, uint64_t * ticket);

// Supply drives the native CPU graph using the given token and cache decision.
// A same-queue device implementation supplies its own guarded completion receipt.
int lcb_llama_qwen4_supply_t1(struct llama_context * ctx, uint64_t ticket, llama_token token,
                              bool all_cache_rows_ready);
int lcb_llama_qwen4_begin_t1(struct llama_context * ctx, llama_pos pos, llama_token token, bool all_cache_rows_ready,
                             uint64_t * ticket);
bool lcb_llama_qwen4_finish_t1(struct llama_context * ctx, uint64_t ticket, llama_token token, bool accept);

#ifdef __cplusplus
}
#endif
