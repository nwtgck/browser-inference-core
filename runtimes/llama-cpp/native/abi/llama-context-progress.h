#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum bicore_llama_context_stage_v1 {
    BICORE_LLAMA_CONTEXT_OUTPUT_V1 = 1,
    BICORE_LLAMA_CONTEXT_CACHE_V1 = 2,
    BICORE_LLAMA_CONTEXT_GRAPH_V1 = 3,
    BICORE_LLAMA_CONTEXT_QWEN4_UPLOAD_V1 = 4,
};

// Synchronous observer for one serialized context creation on the calling
// thread. Do not reenter the runtime. Clear with NULL before releasing the
// callback. A zero total marks entry into a stage of unknown duration.
// Uploads count bytes per attempt and may restart with a smaller placement.
typedef void (*llama_bicore_context_progress_callback_v1)(uint32_t stage, uint64_t completed, uint64_t total);
void bicore_llama_set_context_progress_v1(llama_bicore_context_progress_callback_v1 callback);

#ifdef __cplusplus
}

namespace bicore_context_progress {
inline thread_local llama_bicore_context_progress_callback_v1 observer = nullptr;

inline void report(uint32_t stage, uint64_t completed = 0, uint64_t total = 0) {
    if (observer)
        observer(stage, completed, total);
}
} // namespace bicore_context_progress
#endif
