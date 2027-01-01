#pragma once

#include "speech.h"

#ifdef __cplusplus
extern "C" {
#endif

// Present only in test variants; routes a real upstream log through its C API.
void spc_test_emit_log(void);

// Exercise the real callback type and compiler layout without a model or GPU.
int spc_test_emit_turn_frame(speech_turn_callback callback, void * user_data);

// Real GGUF parser with bounded header reads and virtual payload above 4 GiB.
int spc_test_gguf_large_file(void);

#ifdef __cplusplus
}
#endif
