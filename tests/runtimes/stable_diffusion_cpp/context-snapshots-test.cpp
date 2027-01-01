#include "check.hpp"
#include "stable-diffusion.h"
#include "dgl/context.h"
#include "dgl/models/vae.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <utility>
#include <vector>

namespace {
using Options = std::unique_ptr<sd_ctx_opt_t, decltype(&sd_opt_free)>;

bool matches(const char * text, const char * expected) {
    return text && std::strcmp(text, expected) == 0;
}

template <class Record> using Getter = bool (*)(sd_ctx_t *, Record *, size_t);

template <class Record> bool rejects(sd_ctx_t * context, Getter<Record> get, size_t capacity) {
    Record record{};
    unsigned char initial[sizeof(record)];
    std::memset(initial, 0x5a, sizeof(initial));
    std::memcpy(&record, initial, sizeof(record));
    return !get(context, &record, capacity) && std::memcmp(initial, &record, sizeof(record)) == 0;
}

template <class Record> Record read_snapshot(sd_ctx_t * context, Getter<Record> get, uint32_t version) {
    struct {
        Record record;
        uint8_t tail;
    } output{{}, 0x5a};
    SDC_CHECK(!get(context, nullptr, sizeof(Record)));
    SDC_CHECK(rejects(context, get, sizeof(Record) - 1));
    SDC_CHECK(get(context, &output.record, sizeof(output)));
    SDC_CHECK(output.tail == 0x5a);
    SDC_CHECK(output.record.version == version && output.record.struct_size == sizeof(Record));
    return output.record;
}

bool rejects_all(sd_ctx_t * context) {
    return rejects(context, sd_ctx_get_runtime_info, sizeof(sd_runtime_info_t)) &&
           rejects(context, sd_ctx_get_memory_info, sizeof(sd_memory_info_t)) &&
           rejects(context, sd_ctx_get_model_info, sizeof(sd_model_info_t));
}

struct Probe {
    sd_ctx_t * context;
    size_t calls = 0;
    bool rejected = true;
};

// A model metadata probe holds the recursive engine mutex. The active DGL
// probe marker must prevent a nested snapshot even on its owning thread.
bool deny_access(const char *, sd_dgl_file_access_t, void * data) {
    auto & probe = *static_cast<Probe *>(data);
    ++probe.calls;
    probe.rejected &= rejects_all(probe.context);
    return false;
}

// A script on the borrowed DGL context has no enclosing generation request.
void observe_script(const sd_generation_progress_t *, void * data) {
    auto & probe = *static_cast<Probe *>(data);
    ++probe.calls;
    probe.rejected &= rejects_all(probe.context);
}

void concurrent_probe(sd_ctx_t * context) {
    std::promise<void> start;
    auto reader = std::async(std::launch::async, [context, ready = start.get_future()] {
        return ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready && rejects_all(context);
    });
    struct Gate {
        std::promise<void> & start;
        std::future<bool> & reader;
        bool responded = false;
    } gate{start, reader};
    auto deny = [](const char *, sd_dgl_file_access_t, void * data) {
        auto & gate = *static_cast<Gate *>(data);
        gate.start.set_value();
        // A blocking getter must fail the test without deadlocking teardown.
        gate.responded = gate.reader.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        return false;
    };
    SDC_CHECK(sd_ctx_set_file_access_callback(context, deny, &gate) == SD_STATUS_OK);
    SDC_CHECK(matches(sd_get_model_version_name(context), "Unknown"));
    SDC_CHECK(sd_ctx_set_file_access_callback(context, nullptr, nullptr) == SD_STATUS_OK);
    SDC_CHECK(gate.responded && reader.get());
}

void cached_components() {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> descriptors(
        ggml_init({3 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    SDC_CHECK(cpu && descriptors);
    Options options(sd_ctx_opt_create(), sd_opt_free);
    SDC_CHECK(sd_opt_set_int(options.get(), "n_threads", 1) == SD_STATUS_OK);
    sd_ctx_t * raw = nullptr;
    SDC_CHECK(sd_ctx_create(options.get(), &raw) == SD_STATUS_OK);
    std::unique_ptr<sd_ctx_t, decltype(&sd_ctx_free)> owner(raw, sd_ctx_free);
    auto * dgl = sd_ctx_get_dgl_ctx(raw);
    auto cache = [&](const char * key, sd::dgl::Value value, bool retain) {
        sd::dgl::Context::Resource entry{{}, {}, sd::dgl::Value::Cached(std::move(value), retain), {}};
        dgl->resources.emplace(sd::dgl::Context::ResourceKey{key, ""}, std::move(entry));
    };
    // Register logical descriptors on actual model resources without opening
    // files or allocating weight storage. Only retained model entries count.
    auto add_vae = [&](const char * key, int width, bool retain) {
        auto component = dgl->make_model<sd::dgl::models::VAE>(key);
        auto * tensor = ggml_new_tensor_1d(descriptors.get(), GGML_TYPE_F32, width);
        SDC_CHECK(component->model_weights->register_param_tensors(ModelComponent::VAE, {{"weight", tensor}},
                                                                   ModelManager::ResidencyMode::ParamBackend, cpu.get(),
                                                                   cpu.get()));
        cache(key, sd::dgl::Value::object(component), retain);
    };
    add_vae("primary", 2, true);
    add_vae("preview", 3, true);
    add_vae("expired", 7, false);
    cache("bytes", sd::dgl::Value::object(std::make_shared<sd::dgl::Bytes>(std::vector<uint8_t>{42})), true);
    SDC_CHECK(read_snapshot(raw, sd_ctx_get_runtime_info, SD_RUNTIME_INFO_VERSION).cached_model_count == 2);
    const auto memory = read_snapshot(raw, sd_ctx_get_memory_info, SD_MEMORY_INFO_VERSION);
    SDC_CHECK(memory.registered_tensor_count == 2 && memory.registered_tensor_bytes == 5 * sizeof(float));
    SDC_CHECK(memory.manager_host_buffer_count == 0 && memory.manager_device_buffer_count == 0);
    SDC_CHECK(sd_dgl_ctx_unload_models(dgl) == SD_STATUS_OK);
    SDC_CHECK(read_snapshot(raw, sd_ctx_get_runtime_info, SD_RUNTIME_INFO_VERSION).cached_model_count == 0);
    SDC_CHECK(read_snapshot(raw, sd_ctx_get_memory_info, SD_MEMORY_INFO_VERSION).registered_tensor_count == 0);
}
} // namespace

int main() {
    cached_components();
    Options options(sd_ctx_opt_create(), sd_opt_free);
    SDC_CHECK(options);
    SDC_CHECK(sd_opt_set_string(options.get(), "model_path", "first.gguf") == SD_STATUS_OK);
    SDC_CHECK(sd_opt_set_string(options.get(), "vae_format", "flux2") == SD_STATUS_OK);
    SDC_CHECK(sd_opt_set_string(options.get(), "webgpu_bf16_type", "f16") == SD_STATUS_OK);
    SDC_CHECK(sd_opt_set_int(options.get(), "n_threads", 1) == SD_STATUS_OK);
    SDC_CHECK(sd_opt_set_bool(options.get(), "disable_prefetch", true) == SD_STATUS_OK);
    sd_embedding_t embedding{"style", "style.safetensors"};
    SDC_CHECK(sd_opt_set_embeddings(options.get(), "embeddings", &embedding, 1) == SD_STATUS_OK);
    sd_ctx_t * raw = nullptr;
    SDC_CHECK(sd_ctx_create(options.get(), &raw) == SD_STATUS_OK);
    std::unique_ptr<sd_ctx_t, decltype(&sd_ctx_free)> owner(raw, sd_ctx_free);
    options.reset();

    Probe probe{raw};
    SDC_CHECK(sd_ctx_set_file_access_callback(raw, deny_access, &probe) == SD_STATUS_OK);
    const auto initial = read_snapshot(raw, sd_ctx_get_model_info, SD_MODEL_INFO_VERSION);
    SDC_CHECK(matches(initial.model_path, "first.gguf") && matches(initial.vae_format, "flux2"));
    SDC_CHECK(initial.embeddings && initial.embeddings != &embedding && initial.embedding_count == 1);
    SDC_CHECK(matches(initial.embeddings[0].name, "style") && initial.embeddings[0].name != embedding.name);
    SDC_CHECK(matches(initial.embeddings[0].path, "style.safetensors") && initial.embeddings[0].path != embedding.path);
    const auto memory = read_snapshot(raw, sd_ctx_get_memory_info, SD_MEMORY_INFO_VERSION);
    SDC_CHECK(memory.registered_tensor_count == 0 && memory.manager_host_buffer_count == 0 &&
              memory.manager_device_buffer_count == 0 && !memory.saturated);
    auto runtime = read_snapshot(raw, sd_ctx_get_runtime_info, SD_RUNTIME_INFO_VERSION);
    SDC_CHECK(runtime.cached_model_count == 0 && runtime.n_threads == 1 && runtime.disable_prefetch);
    SDC_CHECK(runtime.webgpu_bf16_type == SD_TYPE_F16 && probe.calls == 0);
    SDC_CHECK(matches(sd_get_model_version_name(raw), "Unknown"));
    SDC_CHECK(probe.calls > 0 && probe.rejected);

    auto * dgl = sd_ctx_get_dgl_ctx(raw);
    SDC_CHECK(sd_dgl_ctx_set(dgl, "segmented_compute", "on"));
    SDC_CHECK(sd_dgl_ctx_set(dgl, "conditioning_cache_size", "9"));
    SDC_CHECK(sd_dgl_ctx_set(dgl, "n_threads", "2"));
    Options replacement(sd_ctx_opt_create(), sd_opt_free);
    SDC_CHECK(sd_opt_set_string(replacement.get(), "model_path", "next.gguf") == SD_STATUS_OK);
    SDC_CHECK(sd_opt_set_int(replacement.get(), "n_threads", 3) == SD_STATUS_OK);
    probe.calls = 0;
    SDC_CHECK(sd_ctx_set_model_options_for_generation(raw, replacement.get(), SD_RESULT_IMAGE) != SD_STATUS_OK);
    SDC_CHECK(probe.calls > 0 && probe.rejected);
    SDC_CHECK(matches(read_snapshot(raw, sd_ctx_get_model_info, SD_MODEL_INFO_VERSION).model_path, "first.gguf"));
    SDC_CHECK(sd_ctx_set_model_options(raw, replacement.get()) == SD_STATUS_OK);
    replacement.reset();
    const auto model = read_snapshot(raw, sd_ctx_get_model_info, SD_MODEL_INFO_VERSION);
    SDC_CHECK(matches(model.model_path, "next.gguf") && matches(model.vae_format, "auto"));
    SDC_CHECK(!model.embedding_count && model.n_threads == 3);
    SDC_CHECK(model.webgpu_bf16_type == SD_TYPE_F32 && !model.disable_prefetch);
    runtime = read_snapshot(raw, sd_ctx_get_runtime_info, SD_RUNTIME_INFO_VERSION);
    SDC_CHECK(runtime.n_threads == 2 && runtime.conditioning_cache_size == 9);
    SDC_CHECK(matches(runtime.segmented_compute, "on") && runtime.disable_prefetch);
    SDC_CHECK(runtime.webgpu_bf16_type == SD_TYPE_F16);
    concurrent_probe(raw);

    probe.calls = 0;
    SDC_CHECK(sd_ctx_set_progress_callback(raw, observe_script, &probe, nullptr) == SD_STATUS_OK);
    sd_dgl_result_t * result = nullptr;
    SDC_CHECK(sd_dgl_run(dgl, "fn main() { return 7 }", nullptr, 0, &result) == SD_STATUS_OK);
    sd_dgl_result_free(result);
    SDC_CHECK(probe.calls > 0 && probe.rejected);
    SDC_CHECK(sd_ctx_set_progress_callback(raw, nullptr, nullptr, nullptr) == SD_STATUS_OK);
    SDC_CHECK(read_snapshot(raw, sd_ctx_get_runtime_info, SD_RUNTIME_INFO_VERSION).cached_model_count == 0);
}
