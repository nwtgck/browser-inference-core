// Tiny synthetic files exercise the production loader and parameter allocation.
// This is not trained-model image inference and is linked into test variants only.
#include "browser-probes.h"
#include "core/compute_workspace.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "model_manager.h"
#include "stable-diffusion.h"
#include "bf16-kernel-contract.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

using ProbeContext = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

static std::string file_bytes(const char * path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
}

static bool write_fixture(const char * path, bool safetensors, bool multipart, ggml_context * ctx) {
    auto weight = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 32, multipart ? 16 : 32);
    auto second = multipart ? ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 32, 16) : nullptr;
    auto range = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, 8);
    auto control = ggml_new_tensor_1d(ctx, safetensors ? GGML_TYPE_F16 : GGML_TYPE_Q4_K, 256);
    ggml_set_name(weight, "weight");
    if (second)
        ggml_set_name(second, "weight.1");
    ggml_set_name(range, "range");
    ggml_set_name(control, "control");
    std::memset(weight->data, 0, ggml_nbytes(weight));
    if (second)
        std::memset(second->data, 0, ggml_nbytes(second));
    std::memset(control->data, 0, ggml_nbytes(control));
    for (int i = 0; i < weight->ne[1]; ++i)
        static_cast<ggml_bf16_t *>(weight->data)[i * 32 + i] = ggml_fp32_to_bf16(0.75f);
    if (second)
        for (int i = 0; i < 16; ++i)
            static_cast<ggml_bf16_t *>(second->data)[i * 32 + i + 16] = ggml_fp32_to_bf16(0.75f);
    // F32 must preserve the BF16 exponent range; opt-in F16 may overflow/underflow.
    const float values[] = {0.f, -0.f, 1.f, -2.f, 65536.f, -65536.f, 0x1p-30f, -0x1p-30f};
    ggml_fp32_to_bf16_row(values, static_cast<ggml_bf16_t *>(range->data), 8);
    if (!safetensors) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
        for (auto tensor : {weight, range, control})
            gguf_add_tensor(file.get(), tensor);
        if (second)
            gguf_add_tensor(file.get(), second);
        return gguf_write_to_file(file.get(), path, false);
    }
    const std::string header = "{\"weight\":{\"dtype\":\"BF16\",\"shape\":[32,32],\"data_offsets\":[0,2048]},"
                               "\"range\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[2048,2064]},"
                               "\"control\":{\"dtype\":\"F16\",\"shape\":[256],\"data_offsets\":[2064,2576]}}";
    std::ofstream file(path, std::ios::binary);
    for (int i = 0; i < 8; ++i)
        file.put(char(uint64_t(header.size()) >> (i * 8)));
    file << header;
    for (auto tensor : {weight, range, control})
        file.write(static_cast<const char *>(tensor->data), ggml_nbytes(tensor));
    return bool(file);
}

static int check_file(ggml_backend_t backend, bool safetensors, ggml_type target_type, bool multipart = false) {
    const char * path = safetensors ? "bf16-weights.safetensors" : "bf16-weights.gguf";
    struct RemoveFile {
        const char * path;
        ~RemoveFile() {
            std::remove(path);
        }
    } cleanup{path};
    ProbeContext source(ggml_init({1024 * 1024, nullptr, false}), ggml_free);
    ProbeContext params(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    ProbeContext graph_ctx(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    if (!source || !params || !graph_ctx || !write_fixture(path, safetensors, multipart, source.get()))
        return -20;
    const auto original = file_bytes(path);
    ModelManager manager;
    manager.set_n_threads(1);
    manager.set_enable_mmap(false);
    manager.set_prefetch_disabled(true);
    manager.set_webgpu_bf16_type(target_type);
    if (!manager.add_file(path))
        return -21;
    std::map<std::string, ggml_tensor *> weights;
    for (const auto & entry : manager.loader().get_tensor_storage_map()) {
        if (multipart && entry.first == "weight.1")
            continue;
        weights[entry.first] =
            multipart && entry.first == "weight"
                ? ggml_new_tensor_2d(params.get(), entry.second.type, 32, 32)
                : ggml_new_tensor(params.get(), entry.second.type, entry.second.n_dims, entry.second.ne);
    }
    size_t registered_bytes = 0;
    if (!ggml_backend_is_cpu(backend)) {
        const auto stride = weights.at("weight")->nb[1];
        weights.at("weight")->nb[1] += 4;
        if (manager.register_param_tensors(ModelComponent::Diffusion, weights,
                                           ModelManager::ResidencyMode::ParamBackend, backend, backend,
                                           &registered_bytes) ||
            registered_bytes != 0 || weights.at("range")->type != GGML_TYPE_BF16 ||
            weights.at("weight")->type != GGML_TYPE_BF16)
            return -34;
        weights.at("weight")->nb[1] = stride;
    }
    if (!manager.register_param_tensors(ModelComponent::Diffusion, weights, ModelManager::ResidencyMode::ParamBackend,
                                        backend, backend, &registered_bytes))
        return -22;
    const auto expected_type = ggml_backend_is_cpu(backend) ? GGML_TYPE_BF16 : target_type;
    const auto control_type = safetensors ? GGML_TYPE_F16 : GGML_TYPE_Q4_K;
    const size_t expected_bytes = 1032 * ggml_type_size(expected_type) + ggml_row_size(control_type, 256);
    if (registered_bytes != expected_bytes ||
        manager.registered_params_size({ModelComponent::Diffusion}) != expected_bytes ||
        weights.at("weight")->type != expected_type || weights.at("range")->type != expected_type ||
        weights.at("control")->type != control_type || !ggml_is_contiguous(weights.at("weight")))
        return -23;
    auto & residency = manager.residency();
    const auto before_load = residency.memory_info().value();
    if (before_load.registered_tensor_count != 3 || before_load.registered_tensor_bytes != expected_bytes ||
        before_load.manager_host_buffer_bytes != 0 || before_load.manager_device_buffer_bytes != 0 ||
        before_load.saturated)
        return -35;
    if (manager.loader().get_tensor_storage_map().at("weight").type != GGML_TYPE_BF16 ||
        !manager.load_all_params_eagerly())
        return -24;
    const auto after_load = residency.memory_info().value();
    std::set<ggml_backend_buffer_t> buffers;
    uint64_t host_bytes = 0, device_bytes = 0, host_count = 0, device_count = 0;
    for (const auto & weight : weights) {
        const auto buffer = weight.second->buffer;
        if (!buffer || !buffers.insert(buffer).second)
            continue;
        const bool host = ggml_backend_buffer_is_host(buffer);
        (host ? host_bytes : device_bytes) += ggml_backend_buffer_get_size(buffer);
        ++(host ? host_count : device_count);
    }
    if (buffers.empty() || after_load.manager_host_buffer_bytes != host_bytes ||
        after_load.manager_device_buffer_bytes != device_bytes || after_load.manager_host_buffer_count != host_count ||
        after_load.manager_device_buffer_count != device_count ||
        after_load.registered_tensor_bytes != expected_bytes || after_load.saturated)
        return -36;
    // Synthetic last-published reports, not allocations: sum beyond 4 GiB on wasm32 too.
    residency.update_runtime_residency(1, backend, size_t(3) << 30);
    residency.update_runtime_residency(2, backend, size_t(2) << 30);
    const auto runtime = residency.memory_info().value();
    const bool cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    if ((cpu ? runtime.tracked_runtime_cpu_bytes : runtime.tracked_runtime_non_cpu_bytes) != (uint64_t(5) << 30) ||
        runtime.tracked_runtime_unknown_bytes != 0 || runtime.manager_host_buffer_bytes != host_bytes ||
        runtime.manager_device_buffer_bytes != device_bytes)
        return -37;
    residency.update_runtime_residency(1, backend, 1024);
    residency.update_runtime_residency(2, backend, 0);
    const auto replaced = residency.memory_info().value();
    if ((cpu ? replaced.tracked_runtime_cpu_bytes : replaced.tracked_runtime_non_cpu_bytes) != 1024)
        return -38;
    residency.update_runtime_residency(1, backend, 0);
    if (SIZE_MAX == UINT64_MAX) {
        residency.update_runtime_residency(1, backend, SIZE_MAX);
        residency.update_runtime_residency(2, backend, SIZE_MAX);
        const auto overflow = residency.memory_info().value();
        if (!overflow.saturated ||
            (cpu ? overflow.tracked_runtime_cpu_bytes : overflow.tracked_runtime_non_cpu_bytes) != UINT64_MAX)
            return -42;
        residency.update_runtime_residency(1, backend, 0);
        residency.update_runtime_residency(2, backend, 0);
    }

    std::vector<uint8_t> loaded(ggml_nbytes(weights.at("range")));
    ggml_backend_tensor_get(weights.at("range"), loaded.data(), 0, loaded.size());
    const auto original_range = static_cast<const ggml_bf16_t *>(ggml_get_tensor(source.get(), "range")->data);
    for (int i = 0; i < 8; ++i) {
        float value = ggml_bf16_to_fp32(original_range[i]);
        if (expected_type == GGML_TYPE_F32) {
            if (std::memcmp(loaded.data() + i * sizeof(float), &value, sizeof(float)) != 0)
                return -25;
        } else if (expected_type == GGML_TYPE_F16) {
            auto narrowed = ggml_fp32_to_fp16(value);
            if (std::memcmp(loaded.data() + i * sizeof(narrowed), &narrowed, sizeof(narrowed)) != 0)
                return -26;
        } else if (std::memcmp(loaded.data() + i * sizeof(ggml_bf16_t), &original_range[i], sizeof(ggml_bf16_t)) != 0)
            return -27;
    }
    auto input = ggml_new_tensor_2d(graph_ctx.get(), GGML_TYPE_F32, 32, 2);
    ggml_set_input(input);
    auto output = ggml_mul_mat(graph_ctx.get(), weights.at("weight"), input);
    ggml_set_output(output);
    auto graph = ggml_new_graph_custom(graph_ctx.get(), 32, false);
    ggml_build_forward_expand(graph, output);
    sd::ComputeWorkspace workspace(backend);
    const auto assign = [](ggml_backend_sched_t, ggml_cgraph *) {};
    const auto measurement = workspace.measure(
        graph, [&](const ggml_tensor * tensor) { return tensor == weights.at("weight") ? backend : nullptr; }, assign,
        false, false, {});
    if (!workspace.prepare(measurement) || workspace.allocate(graph, measurement, assign) != sd::AllocStatus::Success)
        return -28;
    auto scheduler = workspace.scheduler();
    if (workspace.cpu_backend() != nullptr)
        ggml_backend_cpu_set_n_threads(workspace.cpu_backend(), 1);
    auto assigned = scheduler != nullptr ? ggml_backend_sched_get_tensor_backend(scheduler, output) : backend;
    if (assigned != backend || !ggml_backend_supports_op(backend, output))
        return -29;
    std::vector<float> input_values(64), actual(64);
    for (size_t i = 0; i < input_values.size(); ++i)
        input_values[i] = (int(i) - 32) / 16.f;
    ggml_backend_tensor_set(input, input_values.data(), 0, input_values.size() * sizeof(float));
    auto status = scheduler != nullptr ? ggml_backend_sched_graph_compute(scheduler, graph)
                                       : ggml_backend_graph_compute(backend, graph);
    workspace.synchronize();
    if (status != GGML_STATUS_SUCCESS)
        return -30;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - input_values[i] * 0.75f) > 0.002f)
            return -31;
    }
    if (file_bytes(path) != original)
        return -32;
    if (!manager.unregister_param_tensors(ModelComponent::Diffusion, &registered_bytes) || registered_bytes != 0)
        return -33;
    const auto released = residency.memory_info().value();
    if (released.registered_tensor_count != 0 || released.registered_tensor_bytes != 0 ||
        released.manager_host_buffer_bytes != 0 || released.manager_device_buffer_bytes != 0 ||
        released.tracked_runtime_cpu_bytes != 0 || released.tracked_runtime_non_cpu_bytes != 0)
        return -39;

    return 1;
}

// DGL auto-fit must see a full component, even if its aggregate size does not
// fit in size_t on Wasm32. Only the tensor descriptors are allocated here.
static bool check_registration_budget(ggml_backend_t backend) {
    // Eager placement reserves another 2 GiB. A 1.75 GiB pending upload
    // followed by 512 MiB must not appear to fit in 256 MiB on Wasm32.
    using sd::weights::weight_bytes_fit;
    constexpr size_t mib = size_t(1) << 20;
    constexpr size_t limit = SIZE_MAX - 2048 * mib;
    static_assert(weight_bytes_fit(1792 * mib, 512 * mib, limit) == (SIZE_MAX > UINT32_MAX));
    static_assert(weight_bytes_fit(limit - 64, 64, limit) && !weight_bytes_fit(limit - 64, 65, limit));
    static_assert(!weight_bytes_fit(SIZE_MAX - 63, 64) && !weight_bytes_fit(65, 1, 64));
    ProbeContext params(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    if (!params)
        return false;
    auto manager = std::make_shared<ModelManager>();
    ModelManager::ResourceHandle resource(manager, 0);
    std::map<std::string, ggml_tensor *> tensors;
    for (const char * name : {"a", "b"})
        tensors[name] = ggml_new_tensor_2d(params.get(), GGML_TYPE_F32, 32768, 16384);
    size_t registered = 0;
    constexpr uint64_t payload = uint64_t(4) << 30;
    constexpr size_t expected = payload > SIZE_MAX ? SIZE_MAX : size_t(payload);
    return resource.register_param_tensors(ModelComponent::Diffusion, tensors,
                                           ModelManager::ResidencyMode::ParamBackend, backend, backend, &registered) &&
           registered == expected && resource.memory().params_bytes == expected &&
           resource.registered_params_size({ModelComponent::Diffusion}) == expected &&
           resource.residency().memory_info().value().registered_tensor_bytes == payload &&
           manager->unregister_param_tensors(ModelComponent::Diffusion, &registered) && registered == 0;
}

extern "C" int sdc_test_bf16_weights(const char * backend_name) {
    // Configuration snapshot pointers must belong to the context, not its caller.
    std::unique_ptr<sd_ctx_opt_t, decltype(&sd_opt_free)> params(sd_ctx_opt_create(), sd_opt_free);
    char audio_path[] = "/models/audio.safetensors";
    sd_ctx_t * created = nullptr;
    if (!params || sd_opt_set_int(params.get(), "n_threads", 1) != SD_STATUS_OK ||
        sd_opt_set_string(params.get(), "audio_encoder_path", audio_path) != SD_STATUS_OK ||
        sd_ctx_create(params.get(), &created) != SD_STATUS_OK)
        return -40;
    std::unique_ptr<sd_ctx_t, decltype(&sd_ctx_free)> context(created, sd_ctx_free);
    params.reset();
    audio_path[0] = 'X';
    sd_model_info_t config{};
    if (!sd_ctx_get_model_info(context.get(), &config, sizeof(config)) || !config.audio_encoder_path ||
        config.audio_encoder_path == audio_path || std::strcmp(config.audio_encoder_path, "/models/audio.safetensors"))
        return -41;
    context.reset();

    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        std::strcmp(backend_name, "CPU") == 0 ? ggml_backend_cpu_init()
                                              : ggml_backend_init_by_name(backend_name, nullptr),
        ggml_backend_free);
    if (!backend)
        return -1;
    if (ggml_backend_is_cpu(backend.get()))
        ggml_backend_cpu_set_n_threads(backend.get(), 1);
    if (!check_registration_budget(backend.get()))
        return -43;
    bf16_kernel_contract::run(backend.get());
    for (bool safetensors : {false, true}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            const int result = check_file(backend.get(), safetensors, type);
            if (result != 1)
                return result;
            if (!safetensors) {
                // The manager assembles weight and weight.1 into one destination.
                // Identity arithmetic checks both halves after BF16 policy conversion.
                const int merged = check_file(backend.get(), false, type, true);
                if (merged != 1)
                    return merged;
            }
        }
    }
    return 1;
}
