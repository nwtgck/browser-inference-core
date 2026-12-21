// Exercise the real loader with a small synthetic GGUF from upstream's fixtures.
#define main weight_plan_unused_architecture_test_main
#include "test-llama-archs.cpp"
#undef main

#include "metadata.h"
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
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
