#include "browser-probes.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "stable-diffusion.h"
#include "api/options.h"
#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" uint32_t bicore_abi_version();
extern "C" uint32_t bicore_model_io_capabilities();
static int logs_seen = 0, progress_seen = 0;
static std::string placement_message;
static std::vector<std::string> placement_ops_messages;
static void log_callback(sd_log_level_t, const char * message, void * data) {
    if (std::string(message).find("native callback probe") != std::string::npos && uintptr_t(data) == 17)
        ++logs_seen;
    if (std::string(message).find("browser-placement-ops-v1 ") != std::string::npos)
        placement_ops_messages.push_back(message);
    if (std::string(message).find("browser-placement-v1 ") != std::string::npos)
        placement_message = message;
}
static void progress_callback(const sd_generation_progress_t * progress, void * data) {
    if (progress && progress->stage && std::strcmp(progress->stage, "executing") == 0 && progress->completed == 0 &&
        progress->total == 0 && !progress->stage_data && uintptr_t(data) == 19)
        ++progress_seen;
}
static void check(bool value, const char * message) {
    if (!value)
        throw std::runtime_error(message);
}
static void u32(std::ofstream & out, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        out.put(char(v >> (8 * i)));
}
static void u64(std::ofstream & out, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.put(char(v >> (8 * i)));
}
static void str(std::ofstream & out, const std::string & s) {
    u64(out, s.size());
    out.write(s.data(), s.size());
}
// Every filler is 1 GiB, so the GGUF can be indexed on Wasm32 without any
// individual tensor exceeding its address width. Only the final 4 bytes are read.
static uint64_t sparse_gguf(const char * path, uint32_t gib, uint32_t version) {
    std::ofstream out(path, std::ios::binary);
    u32(out, 0x46554747);
    u32(out, version);
    u64(out, gib + 1);
    u64(out, 2);
    str(out, "tokenizer.ggml.tokens");
    u32(out, 9);
    u32(out, 8);
    u64(out, 2);
    str(out, "alpha");
    str(out, "beta");
    str(out, "test.array");
    u32(out, 9);
    u32(out, 4);
    u64(out, 2);
    u32(out, 7);
    u32(out, 9);
    for (uint32_t i = 0; i <= gib; ++i) {
        str(out, i == gib ? "weight" : "padding" + std::to_string(i));
        u32(out, 1);
        u64(out, i == gib ? 1 : 268435456);
        u32(out, 0);
        u64(out, uint64_t(i) * (1ULL << 30));
    }
    const uint64_t data = (uint64_t(out.tellp()) + 31) / 32 * 32;
    const uint64_t offset = data + uint64_t(gib) * (1ULL << 30);
    out.seekp(static_cast<std::streamoff>(offset));
    u32(out, 0x3f800000); // float32 1.0
    out.close();
    return offset;
}

static uint64_t sparse_safetensors(const char * path, uint64_t gap) {
    const std::string header = "{\"padding\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(gap) +
                               "],\"data_offsets\":[0," + std::to_string(gap) +
                               "]},\"weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" +
                               std::to_string(gap) + "," + std::to_string(gap + 4) + "]}}";
    std::ofstream out(path, std::ios::binary);
    u64(out, header.size());
    out.write(header.data(), header.size());
    const uint64_t offset = 8 + header.size() + gap;
    out.seekp(static_cast<std::streamoff>(offset));
    u32(out, 0x3f800000);
    out.close();
    return offset;
}
static void gguf_shard(const char * path, int index, const std::string & name, int total = 2) {
    std::ofstream out(path, std::ios::binary);
    u32(out, 0x46554747);
    u32(out, 3);
    u64(out, 1);
    u64(out, 3);
    str(out, "split.no");
    u32(out, 2);
    out.put(char(index));
    out.put(0);
    str(out, "split.count");
    u32(out, 2);
    out.put(2);
    out.put(0);
    str(out, "split.tensors.count");
    u32(out, 5);
    u32(out, total);
    str(out, name);
    u32(out, 1);
    u64(out, 1);
    u32(out, 0);
    u64(out, 0);
    out.seekp((static_cast<std::streamoff>(out.tellp()) + 31) / 32 * 32);
    u32(out, 0x3f800000);
}
static void model_io_checks() {
    check(bicore_model_io_capabilities() == 7, "file capability bits include GGUF original shapes");
    for (uint64_t gib : {0ULL, 2ULL, 4ULL, 8ULL, 20ULL}) {
        const char * file = "sparse.safetensors";
        const uint64_t offset = sparse_safetensors(file, gib << 30);
        check(sdc_test_safetensors_offset(file) == offset, "safetensors 64-bit offsets");
        check(sdc_test_safetensors_value(file) == 0x3f800000, "safetensors sparse payload");
        std::remove(file);
        std::printf("safetensors offset=%llu: passed\n", (unsigned long long)offset);
    }
    const char * first = "parts-00001-of-00002.gguf";
    const char * second = "parts-00002-of-00002.gguf";
    gguf_shard(first, 0, "weight1");
    gguf_shard(second, 1, "weight2");
    check(sdc_test_model_tensor_count(first) == 2, "complete GGUF group");
    check(sdc_test_model_tensor_count(second) == 2, "GGUF group from second shard");
    gguf_shard(second, 1, "weight1");
    check(sdc_test_model_tensor_count(first) == 0, "duplicate GGUF tensors");
    gguf_shard(second, 0, "weight2");
    check(sdc_test_model_tensor_count(first) == 0, "wrong GGUF shard number");
    gguf_shard(second, 1, "weight2", 3);
    check(sdc_test_model_tensor_count(first) == 0, "inconsistent GGUF tensor total");
    std::remove(second);
    check(sdc_test_model_tensor_count(first) == 0, "missing GGUF shard");
    std::remove(first);
    for (
        const std::string & header :
        {"{\"weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
         "{\"weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,8]}}",
         "{\"weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[1,4]}}",
         "{\"weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-1,4]}}"}) {
        const char * file = "bad.safetensors";
        std::ofstream out(file, std::ios::binary);
        u64(out, header.size());
        out.write(header.data(), header.size());
        u32(out, 0);
        out.close();
        check(sdc_test_safetensors_offset(file) == UINT64_MAX, "invalid safetensors header");
        std::remove(file);
    }
    for (const std::string & reference :
         {"../escape.safetensors", "/escape.safetensors", "sub/../escape.safetensors", "C:/escape.safetensors"}) {
        std::ofstream out("model.safetensors.index.json");
        out << "{\"weight_map\":{\"weight\":\"" << reference << "\"}}";
        out.close();
        check(sdc_test_model_tensor_count("model.safetensors.index.json") == 0, "unsafe index path");
        std::remove("model.safetensors.index.json");
    }
    sparse_safetensors("tensor.safetensors", 0);
    {
        std::ofstream out("model.safetensors.index.json");
        out << "{\"weight_map\":{\"weight\":\"tensor.safetensors\"}}";
    }
    check(sdc_test_model_tensor_count("model.safetensors.index.json") == 1, "safetensors index reads local shard");
    {
        std::ofstream out("loop.index.json");
        out << "{\"weight_map\":{\"weight\":\"model.safetensors.index.json\"}}";
    }
    check(sdc_test_model_tensor_count("loop.index.json") == 0, "index recursion must be rejected");
    std::remove("loop.index.json");
    sparse_safetensors("duplicate.safetensors", 0);
    {
        std::ofstream out("model.safetensors.index.json");
        out << "{\"weight_map\":{\"weight\":\"tensor.safetensors\",\"other\":\"duplicate.safetensors\"}}";
    }
    check(sdc_test_model_tensor_count("model.safetensors.index.json") == 0, "duplicate shard tensors must be rejected");
    std::remove("duplicate.safetensors");
    std::remove("tensor.safetensors");
    std::remove("model.safetensors.index.json");
}

using Options = std::unique_ptr<sd_opt_t, decltype(&sd_opt_free)>;

static void option_checks() {
    Options context(sd_ctx_opt_create(), sd_opt_free);
    Options image(sd_img_gen_opt_create(), sd_opt_free);
    Options video(sd_vid_gen_opt_create(), sd_opt_free);
    check(context && image && video, "create purpose-specific options");

    // Public options are opaque. Resolve them using the same entry point as generation,
    // without loading a model, to compare against the native configuration defaults.
    const sd::OptConfig defaults{};
    sd::OptConfig resolved{};
    check(sd::api::resolve(context.get(), sd::api::Context, resolved) == SD_STATUS_OK, "resolve context defaults");
    check(resolved.context.n_threads == defaults.context.n_threads &&
              resolved.context.enable_mmap == defaults.context.enable_mmap &&
              resolved.context.auto_fit == defaults.context.auto_fit &&
              resolved.context.conditioning_cache_size == defaults.context.conditioning_cache_size,
          "binding must retain upstream defaults");
    check(resolved.context.webgpu_bf16_type == SD_TYPE_F32, "BF16 WebGPU policy defaults to exact F32 widening");
    check(sd_opt_set_string(context.get(), "webgpu_bf16_type", "bf16") == SD_STATUS_OK &&
              sd_opt_unset(context.get(), "webgpu_bf16_type") == SD_STATUS_OK &&
              sd::api::resolve(context.get(), sd::api::Context, resolved) == SD_STATUS_OK &&
              resolved.context.webgpu_bf16_type == SD_TYPE_F32,
          "unsetting explicit BF16 retention restores the F32 default");
    check(sd::api::resolve(image.get(), sd::api::Image, resolved) == SD_STATUS_OK &&
              resolved.image.width == defaults.image.width && resolved.image.height == defaults.image.height &&
              resolved.image.batch_count == defaults.image.batch_count &&
              resolved.image.vae_tiling_params.tile_size_w == 0 && resolved.image.vae_tiling_params.tile_size_h == 0 &&
              resolved.image.sample_params.sample_method == defaults.image.sample_params.sample_method,
          "no generation policy in core");
    check(sd::api::resolve(video.get(), sd::api::Video, resolved) == SD_STATUS_OK &&
              resolved.video.video_frames == defaults.video.video_frames && resolved.video.fps == defaults.video.fps &&
              resolved.video.seed == defaults.video.seed && resolved.video.vae_tiling_params.tile_size_w == 0 &&
              resolved.video.vae_tiling_params.tile_size_h == 0 &&
              resolved.video.vae_tiling_params.rel_size_w == defaults.video.vae_tiling_params.rel_size_w &&
              resolved.video.sample_params.sample_method == defaults.video.sample_params.sample_method,
          "video bindings preserve native defaults");

    constexpr int64_t seed = 9007199254741009LL;
    for (auto operation : {sd::api::Image, sd::api::Video}) {
        const bool is_image = operation == sd::api::Image;
        auto * params = is_image ? image.get() : video.get();
        check(sd_opt_set_int(params, "seed", seed) == SD_STATUS_OK &&
                  sd_opt_set_int(params, "vae_tiling.tile_size_w", 320) == SD_STATUS_OK &&
                  sd_opt_set_int(params, "vae_tiling.tile_size_h", 192) == SD_STATUS_OK,
              "set signed 64-bit seed and pixel tiling");
        check(sd_opt_set_string(params, "seed", "42") == SD_STATUS_TYPE_MISMATCH &&
                  sd_opt_set_int(params, "vae_tiling.tile_size_h", -1) == SD_STATUS_OUT_OF_RANGE,
              "reject wrong option types and ranges");
        check(sd::api::resolve(params, operation, resolved) == SD_STATUS_OK, "resolve generation options");
        const auto & tiling = is_image ? resolved.image.vae_tiling_params : resolved.video.vae_tiling_params;
        check((is_image ? resolved.image.seed : resolved.video.seed) == seed && tiling.tile_size_w == 320 &&
                  tiling.tile_size_h == 192,
              "failed setters preserve the previous seed and pixel tiling");
        auto * result = reinterpret_cast<sd_result_t *>(params);
        auto generate = is_image ? sd_generate_image : sd_generate_video;
        check(generate(nullptr, params, &result) == SD_STATUS_INVALID_ARGUMENT && !result,
              "null-context generation clears the owned result slot");
        sd_result_free(result);
    }
}

static void progress_checks() {
    Options options(sd_ctx_opt_create(), sd_opt_free);
    check(sd_opt_set_int(options.get(), "n_threads", 1) == SD_STATUS_OK, "set single-thread execution");
    sd_ctx_t * raw = nullptr;
    check(sd_ctx_create(options.get(), &raw) == SD_STATUS_OK && raw, "create model-free context");
    std::unique_ptr<sd_ctx_t, decltype(&sd_ctx_free)> context(raw, sd_ctx_free);
    options.reset();
    auto * dgl = sd_ctx_get_dgl_ctx(context.get());
    check(dgl, "borrow DGL context");
    sd_progress_options_t progress{false, {"proj", 2, true, false}};
    check(sd_ctx_set_progress_callback(context.get(), progress_callback, reinterpret_cast<void *>(19), &progress) ==
              SD_STATUS_OK,
          "register context progress");
    progress.preview.mode = "invalid";
    check(sd_ctx_set_progress_callback(context.get(), progress_callback, nullptr, &progress) ==
              SD_STATUS_INVALID_ARGUMENT,
          "invalid preview settings must preserve the previous registration");

    auto run = [dgl] {
        sd_dgl_result_t * result = nullptr;
        check(sd_dgl_run(dgl, "fn main() { return 42 }", nullptr, 0, &result) == SD_STATUS_OK && result,
              "model-free DGL execution");
        sd_dgl_result_free(result);
    };
    run();
    check(progress_seen == 1, "context progress registration and data");
    check(sd_ctx_set_progress_callback(context.get(), nullptr, nullptr, nullptr) == SD_STATUS_OK,
          "clear context progress");
    run();
    check(progress_seen == 1, "context progress removal");
}

int main() {
    try {
        check(bicore_abi_version() == 3, "ABI version");
        check(sd_browser_bf16_retention_version() == 1, "BF16 retention public version contract");
        check(sdc_test_graph_walk() == 1, "deep graph traversal, selection, ordering and shared operand counts");
        sd_set_log_callback(log_callback, reinterpret_cast<void *>(17), false);
        check(sdc_test_qwen_timestep("CPU") == 1, "Qwen BF16 timestep activation placement and numerical parity");
        sd_set_log_callback(nullptr, nullptr, false);
        check(placement_message.find("bf16=1 inspected=1 cpu_bf16=1 webgpu_bf16=0 other_bf16=0") != std::string::npos,
              "CPU workspace reports the original BF16 weight matmul");
        check(placement_message.find(
                  "webgpu_weights=0 host_weights=1 other_weights=0 webgpu_cpu_bf16=0 webgpu_cpu_bf16_use_bytes=0") !=
                  std::string::npos,
              "CPU placement is not reported as GPU weight transfer");
        check(placement_message.find("probe") == std::string::npos, "Placement diagnostics omit tensor names");
        check(sdc_test_bf16_weights("CPU") == 1, "CPU loading retains BF16, F16 and quantized parameter types");
        check(sdc_test_conv3d_bias("CPU") == 1, "3D convolution bias placement and numerical parity");
        check(sdc_test_webgpu_performance("CPU") == 1, "Bounded graph arithmetic and cache ownership");
        check(placement_ops_messages.empty(), "Per-operation diagnostics default off");
        sd_set_log_callback(log_callback, reinterpret_cast<void *>(17), false);
        sd_set_graph_diagnostics(true);
        check(sdc_test_qwen_timestep("CPU") == 1, "Opt-in operation placement graph");
        check(placement_ops_messages.size() == 1 && placement_ops_messages[0].find("MUL_MAT:2") != std::string::npos &&
                  placement_ops_messages[0].find("probe") == std::string::npos,
              "Bounded, name-free compute placement histogram");
        check(placement_ops_messages[0].find("webgpu_ops=-") != std::string::npos &&
                  placement_ops_messages[0].find("largest_webgpu_output_bytes=0") != std::string::npos &&
                  placement_ops_messages[0].find("webgpu_silu=0 webgpu_tanh=0 webgpu_swiglu=0") != std::string::npos,
              "Empty WebGPU work census is explicit on CPU");
        sd_set_graph_diagnostics(false);
        check(sdc_test_qwen_timestep("CPU") == 1 && placement_ops_messages.size() == 1,
              "Disabled operation diagnostics emit nothing");
        sd_set_log_callback(nullptr, nullptr, false);
        model_io_checks();
        option_checks();
        for (uint32_t gib : {0, 2, 4, 8}) {
            const char * path = "large-offset-test.gguf";
            const uint64_t offset = sparse_gguf(path, gib, gib == 2 ? 2 : 3);
            check(sdc_test_gguf_offset(path) == offset, "64-bit GGUF metadata offset");
            check(sdc_test_gguf_value(path) == 0x3f800000, "C++ random-access tensor read");
            std::remove(path);
            std::printf("unsplit GGUF sparse fixture: offset=%llu, tensor bytes read=4\n", (unsigned long long)offset);
        }
        { // Wrong version / truncated metadata must not fall through to another parser.
            const char * path = "invalid-test.gguf";
            std::ofstream out(path, std::ios::binary);
            u32(out, 0x46554747);
            u32(out, 99);
            u64(out, 1);
            u64(out, 0);
            out.close();
            check(sdc_test_gguf_offset(path) == UINT64_MAX, "invalid GGUF rejection");
            std::remove(path);
        }
        for (int kind = 0; kind < 7; ++kind) {
            // 0: higher-rank extension; others: malformed metadata or tensor table.
            const char * path = "metadata-test.gguf";
            std::ofstream out(path, std::ios::binary);
            u32(out, 0x46554747);
            u32(out, 3);
            u64(out, kind == 6 ? 2 : 1);
            u64(out, kind == 2 || kind == 3 ? 1 : 0);
            if (kind == 2) {
                str(out, "general.alignment");
                u32(out, 4);
                u32(out, 3);
            }
            if (kind == 3) {
                str(out, "bad.array");
                u32(out, 9);
                u32(out, 4);
                u64(out, UINT64_MAX);
            }
            for (int tensor = 0; tensor < (kind == 6 ? 2 : 1); ++tensor) {
                str(out, "weight");
                const int rank = kind == 0 ? 5 : 1;
                u32(out, rank);
                for (int dim = 0; dim < rank; ++dim)
                    u64(out, kind == 4 ? UINT64_MAX : 1);
                u32(out, kind == 5 ? UINT32_MAX : 0);
                u64(out, kind == 1 ? 1024 : 0);
            }
            const uint64_t data = (uint64_t(out.tellp()) + 31) / 32 * 32;
            out.seekp(static_cast<std::streamoff>(data));
            u32(out, 0x3f800000);
            out.close();
            if (kind == 0)
                check(sdc_test_gguf_value(path) == 0x3f800000, "extended GGUF rank flattening");
            else
                check(sdc_test_gguf_offset(path) == UINT64_MAX, "malformed GGUF must be rejected");
            std::remove(path);
        }
        // Exercise both small buffered skips and large 64-bit metadata seeks.
        // The metadata array is sparse; no multi-GiB allocation/read is needed.
        for (uint64_t gap : {0ULL, 1ULL, 4096ULL, 4097ULL, 8192ULL, (1ULL << 32) + 16}) {
            const char * path = "cursor-metadata-test.gguf";
            std::ofstream out(path, std::ios::binary);
            u32(out, 0x46554747);
            u32(out, 3);
            u64(out, 1);
            u64(out, 1);
            str(out, "test.skipped.bytes");
            u32(out, 9);
            u32(out, 0);
            u64(out, gap);
            out.seekp(static_cast<std::streamoff>(uint64_t(out.tellp()) + gap));
            str(out, "weight");
            u32(out, 1);
            u64(out, 1);
            u32(out, 0);
            u64(out, 0);
            const uint64_t offset = (uint64_t(out.tellp()) + 31) / 32 * 32;
            out.seekp(static_cast<std::streamoff>(offset));
            u32(out, 0x3f800000);
            out.close();
            check(sdc_test_gguf_offset(path) == offset, "logical cursor after skipped metadata");
            check(sdc_test_gguf_value(path) == 0x3f800000, "payload after skipped metadata");
            std::printf("metadata-gap=%llu offset=%llu: passed\n", (unsigned long long)gap, (unsigned long long)offset);
            std::remove(path);
        }
        sd_set_log_callback(log_callback, reinterpret_cast<void *>(17), false);
        sdc_test_callbacks();
        check(logs_seen == 1, "native log registration/data");
        sd_set_log_callback(nullptr, nullptr, false);
        sdc_test_callbacks();
        check(logs_seen == 1, "native log removal");
        progress_checks();
        for (int batch : {1, 2}) {
            ggml_init_params params{64 * 1024 * 1024, nullptr, false};
            auto ctx = ggml_init(params);
            auto input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 17, 11, 64, batch);
            auto values = static_cast<float *>(input->data);
            for (int64_t i = 0; i < ggml_nelements(input); ++i)
                values[i] = std::sin(float(i) * 0.17f);
            auto reference = ggml_group_norm(ctx, input, 32, 1e-6f);
            GGMLRunnerContext runner;
            runner.ggml_ctx = ctx;
            auto actual = ggml_ext_group_norm(&runner, input, nullptr, nullptr, 32, 1e-6f);
            check(actual->op == GGML_OP_RESHAPE && actual->src[0]->op == GGML_OP_NORM,
                  "eligible normalization uses the browser lowering");
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, reference);
            ggml_build_forward_expand(graph, actual);
            check(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS, "graph compute");
            float maximum = 0;
            for (int64_t i = 0; i < ggml_nelements(input); ++i)
                maximum = std::max(maximum, std::abs(static_cast<float *>(reference->data)[i] -
                                                     static_cast<float *>(actual->data)[i]));
            std::printf("group-norm batch=%d max-absolute-error=%.9g\n", batch, maximum);
            check(std::isfinite(maximum) && maximum <= 1e-4f, "normalization parity");
            ggml_free(ctx);
        }
        std::puts(
            "Native public binding, large-file metadata/read and normalization tests passed; no model inference.");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
