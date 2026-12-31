// Exercise the real loader with a small synthetic GGUF from upstream's fixtures.
#define main weight_plan_unused_architecture_test_main
#include "test-llama-archs.cpp"
#undef main

#include "llama-context.h"
#include "llama-model.h"
#include "metadata.h"
#include <cstring>
#include <iostream>
#include <vector>

namespace {
void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

int plans = 0;
int uploads = 0;
uint64_t host_bytes = 0;
uint64_t gpu_bytes = 0;
bool accept = false;
std::vector<uint32_t> stages;
bool unknown_duration = true;

void observe(uint32_t stage, uint64_t completed, uint64_t total) {
    stages.push_back(stage);
    unknown_duration = unknown_duration && completed == 0 && total == 0;
}

bool plan(uint64_t gpu, uint64_t host) {
    ++plans;
    gpu_bytes = gpu;
    host_bytes = host;
    return accept;
}

void check_bounded_activations() {
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false);
    auto model = get_model(metadata.get(), nullptr, 1234, 0.02f, {});
    auto params = llama_context_default_params();
    require(params.type_act == GGML_TYPE_F32, "use F32 activations by default");
    params.n_ctx = 64;
    params.n_batch = params.n_ubatch = 8;
    params.n_threads = params.n_threads_batch = 1;
    params.type_act = GGML_TYPE_BF16;

    // Simulate the loader's placement decision on a small model. The device fixture covers the full Q2_0 shape.
    for (uint32_t limit : {8u, 0u}) {
        model->maximum_output_columns = limit;
        model->optional_storage_device = limit ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : nullptr;
        bool bounded_warning = false;
        ggml_log_callback previous;
        void * previous_data;
        llama_log_get(&previous, &previous_data);
        llama_log_set(
            [](ggml_log_level level, const char * message, void * data) {
                // CPU placement also falls back to F32. Distinguish which constraint selected it.
                if (level == GGML_LOG_LEVEL_WARN && std::strstr(message, "bounded output"))
                    *static_cast<bool *>(data) = true;
            },
            &bounded_warning);
        llama_context_ptr context(llama_init_from_model(model.get(), params));
        llama_log_set(previous, previous_data);
        require(context && context->get_cparams().act_type_req == GGML_TYPE_BF16 &&
                    context->get_cparams().act_type == GGML_TYPE_F32,
                "reserve F32 graphs for a BF16 request");
        require(bounded_warning == (limit != 0), "only effective bounded placement overrides activation selection");
    }
}

void check(const char * path) {
    init_normal_pool(1234, 0.02f);
    auto metadata = get_gguf_ctx(LLM_ARCH_LLAMA, false, 8);
    {
        auto model = get_model(metadata.get(), nullptr, 1234, 0.02f, {});
        require(bool(model), "make fixture");
        llama_model_save_to_file(model.get(), path);
    }
    auto params = llama_model_default_params();
    require(!params.bicore_weight_plan_callback, "plans are opt-in");
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.n_gpu_layers = 0;
    params.bicore_weight_plan_callback = plan;
    params.progress_callback = [](float, void *) {
        ++uploads;
        return true;
    };
    llama_model_ptr declined(llama_model_load_from_file(path, params));
    require(!declined && plans == 1 && uploads == 0, "decline before reading any weights");
    require(host_bytes > 0 && gpu_bytes == 0, "CPU placement");
    const auto expected = host_bytes;
    accept = true;
    llama_model_ptr loaded(llama_model_load_from_file(path, params));
    require(loaded && plans == 2 && uploads > 0 && expected == host_bytes, "retry the same placement");
    uint64_t bytes = 123;
    require(!bicore_llama_get_host_memory_v1(nullptr, nullptr, &bytes) && bytes == 123, "failure leaves output intact");
    require(bicore_llama_get_host_memory_v1(loaded.get(), nullptr, &bytes) && bytes == expected, "packed host bytes");
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 32;
    cp.n_ubatch = 8;
    cp.n_threads = cp.n_threads_batch = 1;
    bicore_llama_set_context_progress_v1(observe);
    llama_context_ptr context(llama_init_from_model(loaded.get(), cp));
    bicore_llama_set_context_progress_v1(nullptr);
    require(bool(context), "load context");
    require(unknown_duration && stages == std::vector<uint32_t>{1, 2, 3}, "output, cache, graph stage entries");
    stages.clear();
    llama_context_ptr unobserved(llama_init_from_model(loaded.get(), cp));
    require(unobserved && stages.empty(), "observer is detached after unregistering");
    require(bicore_llama_get_host_memory_v1(loaded.get(), context.get(), &bytes) && bytes > expected,
            "include state and compute");
    std::cout << "planned and loaded weights=" << expected << ", with context=" << bytes << '\n';
    params.no_alloc = true;
    llama_model_ptr dry(llama_model_load_from_file(path, params));
    require(dry && plans == 2 && !bicore_llama_get_host_memory_v1(dry.get(), nullptr, &bytes), "exclude dry runs");
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2)
        return 2;
    try {
        llama_backend_init();
        check(argv[1]);
        check_bounded_activations();
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
