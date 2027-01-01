// Exercise the DGL pixel converter and the C API's production publication
// boundary using synthetic decoded H3 clips. No model inference is involved.
#include "api/generation.h"
#include "api/result.h"
#include "dgl/ops/image.h"
#include "model/vae/geometry.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

// Only this test executable replaces new. Observe one synchronous call,
// including destruction of the returned handle or unwinding on failure.
struct AllocationProbe {
    int trigger;
    sd_ctx_t * cancel_context;
    int attempts = 0;
    int live = 0;
};
static thread_local AllocationProbe * active = nullptr;

void * operator new(size_t bytes) {
    if (active && active->attempts++ == active->trigger) {
        if (!active->cancel_context)
            throw std::bad_alloc();
        sd_cancel_generation(active->cancel_context, SD_CANCEL_ALL);
    }
    if (void * pointer = std::malloc(bytes ? bytes : 1)) {
        if (active)
            ++active->live;
        return pointer;
    }
    throw std::bad_alloc();
}
void operator delete(void * pointer) noexcept {
    if (active && pointer)
        --active->live;
    std::free(pointer);
}
void operator delete(void * pointer, size_t) noexcept {
    ::operator delete(pointer);
}

static void check(bool condition, const char * message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <typename Operation>
static int observe(Operation operation, int trigger, sd_ctx_t * cancel_context, sd_status_t expected) {
    AllocationProbe probe{trigger, cancel_context};
    active = &probe;
    const auto status = sd::api::call([&] {
        auto output = operation();
        return output ? SD_STATUS_OK : SD_STATUS_GENERATION_FAILED;
    });
    active = nullptr;
    if (status != expected) {
        std::fprintf(stderr, "trigger %d, tried %d allocations, expected %d, received %d (%s)\n", trigger,
                     probe.attempts, expected, status, sd_get_last_error());
        throw std::runtime_error("unexpected status during allocation or cancellation probe");
    }
    check(probe.live == 0, "partial or completed output leaked storage");
    return probe.attempts;
}

template <typename Operation> static int check_allocations(Operation operation) {
    const int attempts = observe(operation, -1, nullptr, SD_STATUS_OK);
    check(attempts > 0, "allocation interposition inactive");
    for (int fail = 0; fail < attempts; ++fail)
        observe(operation, fail, nullptr, SD_STATUS_OUT_OF_MEMORY);
    return attempts;
}

static void check_frame(const sd_tensor_t * frame, const sd::Tensor<float> & tensor, int index, int channels,
                        int count) {
    check(sd_tensor_type(frame) == SD_TENSOR_U8 && sd_tensor_rank(frame) == 3 && sd_tensor_dim(frame, 0) == channels &&
              sd_tensor_dim(frame, 1) == 3 && sd_tensor_dim(frame, 2) == 2 &&
              sd_tensor_byte_size(frame) == size_t(6 * channels),
          "frame layout");
    const auto * bytes = static_cast<const uint8_t *>(sd_tensor_data(frame));
    // Independent reference for planar [W,H,T,C,1] to packed [C,W,H] bytes.
    for (int pixel = 0; pixel < 6; ++pixel)
        for (int c = 0; c < channels; ++c) {
            const float value = tensor[pixel + 6 * (index + count * c)];
            const uint8_t expected = value <= 0 ? 0 : value >= 1 ? 255 : static_cast<uint8_t>(value * 255.f + 0.5f);
            check(bytes[pixel * channels + c] == expected, "pixel conversion or frame order changed");
        }
}

static void check_clip(sd_ctx_t * context, int channels, int count) {
    // The decoder now emits the aligned frame count, without a float prefix crop.
    sd::Tensor<float> tensor({3, 2, count, channels, 1});
    for (int64_t i = 0; i < tensor.numel(); ++i)
        tensor[i] = float(int(i % 23) - 3) / 15.f;
    const auto convert = [&] { return sd::dgl::ops::image_to_u8(tensor); };
    check_allocations(convert);
    {
        sd::dgl::RunEvents events(sd::dgl::RunCallbacks{});
        sd::dgl::RunEventsScope scope(events);
        events.cancel();
        observe(convert, -1, nullptr, SD_STATUS_CANCELLED);
    }

    using sd::dgl::Value;
    auto pixels = convert();
    auto samples = sd::dgl::make_tensor(SD_TENSOR_F32, std::vector<int64_t>{2, 8});
    auto value = Value::dict({
        {"video",
         Value::dict(
             {{"frames", Value::object(pixels)}, {"fps_num", Value::literal(48)}, {"fps_den", Value::literal(2)}})},
        {"audio", Value::dict({{"sample_rate", Value::literal(24000)}, {"samples", Value::object(samples)}})},
    });
    const std::string source = "synthetic video program";
    const auto publish = [&] {
        sd_result_t * output = nullptr;
        sd::api::publish_program_video(*context->engine, value, source, &output);
        return std::unique_ptr<sd_result_t, decltype(&sd_result_free)>(output, sd_result_free);
    };
    const int attempts = check_allocations(publish);
    // Cancel while the result is being assembled, including its final allocation.
    for (int stop : {0, attempts / 2, attempts - 1}) {
        sd::api::GenerationRun request(*context->engine);
        const int used = observe(publish, stop, context, SD_STATUS_CANCELLED);
        if (stop == attempts / 2)
            check(used < attempts, "remaining frames were copied after cancellation");
    }
    auto result = publish();
    check(sd_result_get_kind(result.get()) == SD_RESULT_VIDEO &&
              sd_result_get_image_count(result.get()) == size_t(count) && sd_result_get_fps(result.get()) == 24,
          "video result metadata");
    for (int i = 0; i < count; ++i) {
        check_frame(sd_result_get_image(result.get(), i), tensor, i, channels, count);
        check(source == sd_result_get_generation_info(result.get(), i), "video program metadata");
    }
    const auto * audio = sd_result_get_audio(result.get());
    check(audio && audio->sample_rate == 24000 && audio->data == samples.get(), "audio tensor ownership");
    // Lazy packing must be retryable, even after a failed payload allocation.
    const sd_video_t * video = nullptr;
    for (int fault = 0; !video; ++fault) {
        AllocationProbe probe{fault, nullptr};
        active = &probe;
        video = sd_result_get_video(result.get());
        active = nullptr;
        if (!video)
            check(probe.attempts > fault && probe.live == 0, "failed video packing leaked or became non-retryable");
    }
    check(video && video->data && video->fps == 24 && video->audio.data == audio->data &&
              sd_tensor_rank(video->data) == 4 && sd_tensor_dim(video->data, 3) == count &&
              sd_tensor_byte_size(video->data) == pixels->bytes &&
              std::memcmp(sd_tensor_data(video->data), pixels->data(), pixels->bytes) == 0,
          "contiguous video contents");
    // Invalid metadata is detected after copying frames. Nothing can escape
    // that transaction, and the previous successful result stays independent.
    value.fields.at("video").fields.at("fps_den") = Value::literal(0);
    observe(publish, -1, nullptr, SD_STATUS_OUT_OF_RANGE);
    value = Value::void_value();
    samples.reset();
    pixels.reset();
    check(sd_tensor_byte_size(audio->data) == 16 * sizeof(float), "result lost the audio samples");
    auto * retained = sd_tensor_retain(sd_result_get_image(result.get(), count - 1));
    result.reset();
    check_frame(retained, tensor, count - 1, channels, count);
    sd_tensor_free(retained);
}

int main() {
    try {
        auto options = std::unique_ptr<sd_ctx_opt_t, decltype(&sd_opt_free)>(sd_ctx_opt_create(), sd_opt_free);
        check(options && sd_opt_set_int(options.get(), "n_threads", 1) == SD_STATUS_OK, "context options");
        sd_ctx_t * ctx = nullptr;
        check(sd_ctx_create(options.get(), &ctx) == SD_STATUS_OK, "empty context creation");
        const auto context = std::unique_ptr<sd_ctx_t, decltype(&sd_ctx_free)>(ctx, sd_ctx_free);
        for (int channels : {3, 4})
            for (int count : {5, 22, 73})
                check_clip(ctx, channels, count);

        check(sd::vae::aligned_frames(VERSION_MINIMAX_H3, 6) == 22, "H3 frame alignment");
        for (int channels : {1, 2, 3, 4}) {
            sd::Tensor<float> image({3, 2, channels, 1});
            image.fill_(0.5f);
            check_frame(sd::dgl::ops::image_to_u8(image).get(), image, 0, channels, 1);
        }
        const sd::Tensor<float> invalid_batch({2, 2, 5, 3, 2});
        observe([&] { return sd::dgl::ops::image_to_u8(invalid_batch); }, -1, nullptr, SD_STATUS_INVALID_ARGUMENT);
        sd::Tensor<float> truncated({2, 2, 5, 3, 1});
        truncated.values().pop_back();
        observe([&] { return sd::dgl::ops::image_to_u8(truncated); }, -1, nullptr, SD_STATUS_INVALID_ARGUMENT);
        auto video_opts =
            std::unique_ptr<sd_vid_gen_opt_t, decltype(&sd_opt_free)>(sd_vid_gen_opt_create(), sd_opt_free);
        check(video_opts && sd_opt_set_int(video_opts.get(), "video_frames", 0) == SD_STATUS_OUT_OF_RANGE,
              "invalid frame count");
        check(sd_generate_video(ctx, video_opts.get(), nullptr) == SD_STATUS_INVALID_ARGUMENT,
              "missing output accepted");
        sd_result_t sentinel;
        auto * output = &sentinel;
        check(sd_generate_video(ctx, nullptr, &output) == SD_STATUS_INVALID_ARGUMENT && !output,
              "failed generation exposed a result");
        check(sd_dgl_ctx_set(sd_ctx_get_dgl_ctx(ctx), "dry_run", "true"), "enable dry run");
        sd::api::publish_program_video(*ctx->engine, sd::dgl::Value::void_value(), "", &output);
        check(sd_result_get_kind(output) == SD_RESULT_VIDEO && sd_result_get_image_count(output) == 0,
              "dry run must produce an empty video result");
        sd_result_free(output);
        std::puts("H3 video publication passed: pixels, allocation faults, cancellation and retained ownership");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
