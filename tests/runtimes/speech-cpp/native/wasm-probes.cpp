#include "wasm-probes.h"
#include "log.h"

extern "C" void spc_test_emit_log(void) {
    log_message(LogLevel::Info, "speech callback probe");
}

extern "C" int spc_test_emit_turn_frame(speech_turn_callback callback, void * user_data) {
    speech_turn_frame frame{};
    frame.time_sec = 0.08;
    frame.p_bins[0][3] = 0.125f;
    frame.p_bins[1][0] = 0.875f;
    frame.p_bins_future[1] = 0.75f;
    return callback(&frame, user_data);
}
