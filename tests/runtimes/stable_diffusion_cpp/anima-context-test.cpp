// The real AnimaRunner and RunnerCache with a small, deterministically initialized
// Anima network. No copied caching algorithm or trained checkpoint is used.
#include "image-performance-test-utils.h"
#include "dgl/context.h"
#include "dgl/models/dit.h"
#include "dgl/ops/predictor.h"
#include "dgl/ops/preview.h"
#include "model/diffusion/anima.hpp"
#include <cstdio>
#include <map>
#include <filesystem>
#include <random>
#include "gguf.h"

namespace {
int cache_allocations = 0;
int fail_cache_allocations = 0;
int failed_cache_allocations = 0;
} // namespace

#ifdef SDCB_TEST_WRAP_CACHE_ALLOC
extern "C" ggml_backend_buffer_t __real_ggml_backend_alloc_ctx_tensors_from_buft(ggml_context *,
                                                                                 ggml_backend_buffer_type_t);
extern "C" ggml_backend_buffer_t __wrap_ggml_backend_alloc_ctx_tensors_from_buft(ggml_context * ctx,
                                                                                 ggml_backend_buffer_type_t type) {
    auto tensor = ggml_get_first_tensor(ctx);
    if (tensor != nullptr && std::string(ggml_get_name(tensor)).rfind("anima.context.", 0) == 0) {
        ++cache_allocations;
        if (fail_cache_allocations > 0) {
            --fail_cache_allocations;
            ++failed_cache_allocations;
            return nullptr;
        }
    }
    return __real_ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
}
#endif

namespace {
using namespace image_test;
struct FixtureDirectory {
    std::filesystem::path path;
    FixtureDirectory() {
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt) {
            auto candidate = std::filesystem::temp_directory_path() / ("bicore-anima-test-" + std::to_string(random()));
            if (std::filesystem::create_directory(candidate)) {
                path = std::move(candidate);
                return;
            }
        }
        throw std::runtime_error("temporary directory creation failed");
    }
    ~FixtureDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};
struct TinyNet : Anima::AnimaNet {
    explicit TinyNet(const Anima::AnimaConfig & config) : AnimaNet(config) {
        // Keep 64-dimensional rotary heads, matching the actual AnimaRunner.
        blocks["llm_adapter"] = std::make_shared<Anima::LLMAdapter>(64, 64, 64, 2, 1);
    }
};
struct TinyRunner : Anima::AnimaRunner {
    FixtureDirectory fixture;
    std::shared_ptr<ModelManager> manager;
    std::map<std::string, ggml_tensor *> tensors;

    static void fill(const std::map<std::string, ggml_tensor *> & tensors, unsigned seed) {
        for (const auto & [name, tensor] : tensors) {
            auto v = values(ggml_nelements(tensor), seed++, 1024.f);
            if (name.find("norm") != std::string::npos && name.find("weight") != std::string::npos) {
                for (auto & item : v)
                    item += 1.f;
            }
            write(tensor, v);
        }
    }
    void load_fixture(ggml_backend_t backend) {
        auto path = (fixture.path / "weights.gguf").string();
        auto source = context();
        std::map<std::string, ggml_tensor *> copies;
        for (const auto & [name, tensor] : tensors) {
            auto copy = ggml_dup_tensor(source.get(), tensor);
            ggml_set_name(copy, name.c_str());
            copies[name] = copy;
        }
        Buffer storage(ggml_backend_alloc_ctx_tensors(source.get(), backend), ggml_backend_buffer_free);
        require(storage != nullptr, "fixture allocation failed");
        fill(copies, 4);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
        for (const auto & [name, tensor] : copies)
            gguf_add_tensor(file.get(), tensor);
        require(gguf_write_to_file(file.get(), path.c_str(), false), "fixture write failed");
        manager->set_n_threads(1);
        manager->set_enable_mmap(false);
        manager->set_prefetch_disabled(true);
        require(manager->add_file(path), "fixture registration failed");
        require(manager->register_param_tensors(ModelComponent::Diffusion, tensors,
                                                ModelManager::ResidencyMode::ParamBackend, backend, backend),
                "parameter registration failed");
        require(manager->load_all_params_eagerly(), "fixture loading failed");
    }
    explicit TinyRunner(ggml_backend_t backend) : TinyRunner(backend, std::make_shared<ModelManager>()) {}
    TinyRunner(ggml_backend_t backend, std::shared_ptr<ModelManager> owner)
        : AnimaRunner(backend, {}, "model.diffusion_model", owner), manager(std::move(owner)) {
        net = Anima::AnimaNet{};
        free_params_ctx();
        alloc_params_ctx();
        config.hidden_size = 64;
        config.text_embed_dim = 64;
        config.num_heads = 1;
        config.head_dim = 64;
        config.num_layers = 1;
        config.axes_dim = {20, 22, 22};
        net = TinyNet(config);
        net.init(params_ctx);
        net.get_param_tensors(tensors);
        load_fixture(backend);
    }
    ~TinyRunner() override {
        runner_end();
    }
    void initialize(unsigned seed) {
        fill(tensors, seed);
    }
    ggml_tensor * cached(uint64_t id) {
        auto ctx = get_context();
        return get_cache_tensor_by_name(Anima::context_cache_name(ctx, id));
    }
    bool empty_cache() const {
        return !has_cache_tensors();
    }
};

struct Inputs {
    sd::Tensor<float> image{{4, 4, 16, 1}, values(256, 3, 64.f)};
    sd::Tensor<float> time{{1}, {400.f}};
    sd::Tensor<float> text{{64, 5, 1}, values(320, 9, 128.f)};
    sd::Tensor<int32_t> ids{{3}, {1, 8, 16}};
    sd::Tensor<float> weights{{3}, {1.f, 0.75f, -0.5f}};
    sd::Tensor<float> run(TinyRunner & runner, uint64_t id) {
        DiffusionParams params;
        params.x = &image;
        params.timesteps = &time;
        params.context = &text;
        params.extra = AnimaDiffusionExtra{&ids, &weights, id};
        return runner.compute(1, params);
    }
};

// Write only the production layer descriptors. The DGL dry run measures the graphs
// and caches shapes without reading weights or allocating their payloads.
void write_anima_metadata(const std::string & path) {
    auto source = context();
    Anima::AnimaConfig config;
    config.num_layers = 1;
    Anima::AnimaNet net(config);
    net.init(source.get(), {}, "model.diffusion_model.net");
    std::map<std::string, ggml_tensor *> tensors;
    net.get_param_tensors(tensors, "model.diffusion_model.net");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    size_t bytes = 0;
    for (const auto & [name, tensor] : tensors) {
        gguf_add_tensor(file.get(), tensor);
        bytes += GGML_PAD(ggml_nbytes(tensor), gguf_get_alignment(file.get()));
    }
    require(gguf_write_to_file(file.get(), path.c_str(), true), "Anima metadata write failed");
    std::filesystem::resize_file(path, gguf_get_meta_size(file.get()) + bytes);
}

// Exercise registration, sampling and the actual projection with the same
// metadata-only DiT. A live decision affects frames but never step reporting.
void preview_filter(sd::dgl::models::DiT & dit) {
    namespace ops = sd::dgl::ops;
    struct Probe {
        bool enabled = false;
        int calls = 0, last_step = 0, reports = 0;
        int noisy = 0, denoised = 0;
    } probe;
    auto filter = [](int step, void * data) {
        auto & p = *static_cast<Probe *>(data);
        ++p.calls;
        p.last_step = step;
        return p.enabled;
    };
    auto progress = [](const sd_generation_progress_t * event, void * data) {
        if (!event->completed)
            return;
        auto & p = *static_cast<Probe *>(data);
        const auto & sampling = *static_cast<const sd_sampling_progress_t *>(event->stage_data);
        ++p.reports;
        p.noisy = sampling.noisy.frame_count;
        p.denoised = sampling.denoised.frame_count;
    };
    sd_dgl_ctx_t ctx;
    const auto parameterization = dit.make_parameterization();
    const auto observer = std::make_shared<ops::PreviewObserver>();
    const sd::Tensor<float> x({4, 4, 16, 1}), empty;
    auto sample = [&](sd_preview_options_t preview, auto check) {
        probe = {};
        sd_progress_options_t options{};
        options.preview = preview;
        require(sd_dgl_ctx_set_progress_callback(&ctx, progress, &probe, &options) == SD_STATUS_OK,
                "preview registration failed");
        sd::dgl::RunEvents events(ctx.callbacks);
        ops::SamplingObservation observation({dit, events, 2, true, *parameterization}, observer);
        auto evaluate = [&](int index, bool completes = true) {
            sd::dgl::models::DiffusionPredictionStep prediction{x, empty};
            prediction.index = index;
            prediction.completes_step = completes;
            const auto step = observation.step(0.5f, prediction);
            observation.before_prediction(step, x);
            const int calls_before_prediction = probe.calls;
            observation.after_prediction(step, x, sd::guidance::GuiderOutput{x});
            return calls_before_prediction;
        };
        check(evaluate);
        observation.end(x);
        require(probe.reports == 2, "preview selection changed sampling progress");
    };
    sample({"proj", 1, true, true, filter}, [&](auto evaluate) {
        evaluate(1, false);
        require(!probe.calls && !probe.reports, "intermediate prediction triggered preview work");
        require(evaluate(1) == 1 && probe.calls == 1 && probe.last_step == 1 && !probe.noisy && !probe.denoised,
                "rejected preview was repeated or delivered");
        probe.enabled = true;
        require(evaluate(2) == 2 && probe.calls == 2 && probe.last_step == 2 && probe.noisy == 1 && probe.denoised == 1,
                "live preview did not share one decision for both frames");
    });
    sample({"proj", 2, true, false, filter}, [&](auto evaluate) {
        probe.enabled = true;
        evaluate(1);
        require(!probe.calls && !probe.denoised, "filter ran outside the interval");
        require(evaluate(2) == 0 && probe.calls == 1 && probe.last_step == 2 && !probe.noisy && probe.denoised == 1,
                "denoised-only preview must decide after prediction");
    });
    sample({"proj", -1, false, true, filter}, [&](auto evaluate) {
        probe.enabled = true;
        require(evaluate(1) == 1 && probe.calls == 1 && probe.noisy == 1 && !probe.denoised,
                "noisy-only preview must decide before prediction");
        evaluate(2);
        require(probe.calls == 1 && !probe.noisy, "single-step preview continued after its selected step");
    });
    sample({"proj", 0, true, false, nullptr}, [&](auto evaluate) {
        evaluate(1);
        require(!probe.denoised, "default interval delivered an early preview");
        evaluate(2);
        require(!probe.calls && probe.denoised == 1, "clearing the filter did not restore default previews");
    });
    for (sd_preview_options_t disabled :
         {sd_preview_options_t{"none", 1, true, true, filter}, sd_preview_options_t{"proj", 1, false, false, filter}}) {
        sample(disabled, [&](auto evaluate) {
            probe.enabled = true;
            evaluate(1);
            evaluate(2);
            require(!probe.calls && !probe.noisy && !probe.denoised, "disabled preview performed work");
        });
    }
    require(sd_dgl_ctx_set_progress_callback(&ctx, nullptr, nullptr, nullptr) == SD_STATUS_OK &&
                !ctx.callbacks.preview_filter && !ctx.callbacks.progress_data,
            "unregistering progress retained the preview filter or userdata");
}

void identifiers() {
    namespace models = sd::dgl::models;
    namespace ops = sd::dgl::ops;
    FixtureDirectory fixture;
    sd::DryRun dry_run;
    auto model = std::make_shared<models::DiffusionModel>();
    model->dit = std::make_shared<models::DiT>(std::make_shared<ModelManager>(), std::make_shared<SDBackendPool>());
    models::ModelExecutionOptions options;
    options.tensor_executor = std::make_shared<sd::ParallelExecutor>(1);
    options.disable_prefetch = true;
    model->dit->configure_execution(options);
    models::DiTLoadParams params;
    params.model.path = (fixture.path / "anima.gguf").string();
    params.model.backend = "cpu";
    params.model.attn_type = models::AttnType::Off;
    params.model.conv_direct_mode = models::OperatorMode::Off;
    write_anima_metadata(params.model.path);
    require(model->dit->init(params) && model->dit->version() == VERSION_ANIMA, "DGL Anima registration failed");
    preview_filter(*model->dit);

    auto cached = [&](uint64_t id) {
        auto & runner = *model->dit->diffusion_model;
        return runner.get_cache_tensor_by_name(Anima::context_cache_name(runner.get_context(), id));
    };
    auto leaf = [&](int length) {
        ops::ModelPredictor branch;
        branch.model = model;
        branch.condition.c_crossattn = sd::Tensor<float>({1024, 5, 1});
        if (length > 0) {
            branch.condition.c_t5_ids = sd::Tensor<int32_t>({length});
            branch.condition.c_t5_weights = sd::full<float>({length}, 1.f);
        }
        return std::make_shared<ops::Predictor>(ops::Predictor{std::move(branch)});
    };
    const sd::Tensor<float> x({4, 4, 16, 1}), empty;
    const std::vector<float> sigmas{1.f, 0.5f, 0.f};
    models::DiffusionPredictionStep step{x, empty};
    step.schedule_size = sigmas.size();
    {
        ops::CfgPredictor cfg;
        cfg.branches.positive = leaf(2);
        cfg.branches.negative = leaf(3);
        cfg.branches.image_only = leaf(4);
        ops::Predictor root{cfg};
        ops::PredictionExecution sample(root, sigmas, {});
        sample.evaluate(x, sigmas[0], step);
        std::vector<ggml_tensor *> saved{cached(1), cached(2), cached(3)};
        for (size_t i = 0; i < saved.size(); ++i) {
            require(saved[i] && saved[i]->ne[1] == static_cast<int64_t>(i + 2), "DGL mixed up Anima conditions");
        }
        step.index = step.solver_index = 2;
        sample.evaluate(x, sigmas[1], step);
        for (size_t i = 0; i < saved.size(); ++i)
            require(cached(i + 1) == saved[i], "DGL did not reuse the same condition");
    }
    require(!cached(1) && !cached(2) && !cached(3), "DGL retained condition IDs past the sample");
    step.index = step.solver_index = 1;
    {
        auto root = leaf(0);
        ops::PredictionExecution sample(*root, sigmas, {});
        sample.evaluate(x, sigmas[0], step);
        require(!cached(1), "DGL cached external context without an adapter");
    }
    for (bool with_bindings : {true, false}) {
        auto root = leaf(6);
        if (with_bindings)
            std::get<ops::ModelPredictor>(root->node).ip_adapters = std::make_shared<ops::IPAdapterBindings>();
        ops::PredictionExecution sample(*root, sigmas, {});
        sample.evaluate(x, sigmas[0], step);
        require(with_bindings ? !cached(1) : cached(1) && cached(1)->ne[1] == 6, "incorrect DGL condition eligibility");
    }
}

void reuse_and_lifetime(ggml_backend_t backend, bool flash) {
    TinyRunner cached(backend), reference(backend);
    const auto attention = flash ? SDAttentionType::FLASH : SDAttentionType::DEFAULT;
    cached.set_attention_type(attention);
    reference.set_attention_type(attention);
    reference.context_cache_enabled = false;
    Inputs input;
    for (int iteration = 0; iteration < 3; ++iteration) {
        input.image = sd::Tensor<float>({4, 4, 16, 1}, values(256, iteration + 3, 64.f));
        input.time[0] = 400.f - 50.f * iteration;
        auto expected = input.run(reference, 0);
        auto actual = input.run(cached, 1);
        require(!expected.empty() && !actual.empty(), "Anima compute failed");
        close(expected.values(), actual.values());
        auto text = cached.cached(1);
        require(text != nullptr && text->buffer != nullptr && text->view_src == nullptr,
                "cached tensor lacks independent ownership");
        require(text->ne[0] == 64 && text->ne[1] == 3 && ggml_is_contiguous(text), "wrong compact cached shape");
        require(std::string(text->name).find("anima.context.") == 0,
                "graph construction renamed a persistent cached tensor");
    }
    auto saved = read(cached.cached(1));
    // A second immutable condition does not overwrite the first one.
    input.text[0] += 0.125f;
    input.ids[0] = 7;
    input.weights[1] = 0.5f;
    auto expected = input.run(reference, 0);
    auto actual = input.run(cached, 2);
    close(expected.values(), actual.values());
    require(cached.cached(2) != nullptr && cached.cached(2) != cached.cached(1), "conditions share a saved tensor");
    close(saved, read(cached.cached(1)));
    cached.runner_end();
    reference.runner_end();
    require(cached.empty_cache(), "sampling end retained condition cache");
    // Same input objects and same ID are safe after a new sampling scope, even
    // when their data and the model weights have changed in place.
    cached.initialize(29);
    reference.initialize(29);
    input.ids[1] = 3;
    input.text[2] -= 0.5f;
    expected = input.run(reference, 0);
    actual = input.run(cached, 1);
    close(expected.values(), actual.values());
    require(cached.cached(1) != nullptr, "new sampling scope did not rebuild cache");
    cached.set_attention_type(flash ? SDAttentionType::DEFAULT : SDAttentionType::FLASH);
    require(cached.empty_cache(), "attention change retained incompatible cache");
    cached.set_attention_type(attention);
    cached.runner_end();
    actual = input.run(cached, 0);
    close(expected.values(), actual.values());
    require(cached.empty_cache(), "unidentified direct invocation cached condition");
    actual = input.run(cached, 4);
    require(!actual.empty() && cached.empty_cache(), "out-of-range ID was cached");
}

void padding_composition(ggml_backend_t backend) {
    TinyRunner compact(backend), physical(backend);
    physical.net.compact_context_enabled = false;
    Inputs input;
    // AnimaNet forwards the sink only to cross-attention, not the adapter or
    // image self-attention. Compare the complete small model, not just its helper.
    auto expected = input.run(physical, 1);
    auto actual = input.run(compact, 1);
    require(!actual.empty() && !expected.empty(), "small model padding comparison failed");
    close(expected.values(), actual.values(), 2e-5f, 2e-4f);
    actual = input.run(compact, 1);
    close(expected.values(), actual.values(), 2e-5f, 2e-4f);
    // The adapter still evaluates all target tokens before trimming the output.
    compact.runner_end();
    physical.runner_end();
    std::vector<int32_t> ids(513);
    for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = 1 + i % 37;
    input.ids = sd::Tensor<int32_t>({513}, ids);
    input.weights = sd::Tensor<float>({513}, std::vector<float>(513, 1.f));
    expected = input.run(physical, 1);
    actual = input.run(compact, 1);
    close(expected.values(), actual.values());
    require(compact.cached(1)->ne[1] == 512, "long adapter output not trimmed after computation");
}

void allocation_failure(ggml_backend_t backend) {
#ifdef SDCB_TEST_WRAP_CACHE_ALLOC
    TinyRunner runner(backend), reference(backend);
    reference.context_cache_enabled = false;
    Inputs input;
    auto expected = input.run(reference, 0);
    int before = cache_allocations;
    fail_cache_allocations = 1;
    auto actual = input.run(runner, 1);
    require(!actual.empty(), "allocation fallback did not produce output");
    close(expected.values(), actual.values());
    require(cache_allocations == before + 1 && failed_cache_allocations == 1, "expected one failing cache allocation");
    require(runner.context_cache_disabled && runner.empty_cache(),
            "failed cache was retained or immediately re-enabled");
    actual = input.run(runner, 1);
    close(expected.values(), actual.values());
    require(cache_allocations == before + 1, "disabled sampling cache was retried again");
    runner.runner_end();
    actual = input.run(runner, 1);
    close(expected.values(), actual.values());
    require(!runner.context_cache_disabled && runner.cached(1) != nullptr, "new sampling scope did not recover cache");
#else
    (void)backend;
    std::puts("cache allocation failure injection unavailable on this platform");
#endif
}

void options(ggml_backend_t backend) {
    // Constructor parsing only: no large parameter buffer is allocated.
    Anima::AnimaRunner disabled(backend, {}, "model.diffusion_model", nullptr,
                                "anima_context_cache=false,anima_compact_context=false");
    require(!disabled.context_cache_enabled && !disabled.net.compact_context_enabled, "Anima option parsing failed");
    GGMLRunnerContext ctx;
    ctx.get_cache_tensor = [](const std::string &) -> ggml_tensor * { return nullptr; };
    ctx.cache_tensor = [](const std::string &, ggml_tensor *) {};
    require(!Anima::context_cache_name(ctx, 1).empty(), "valid cache key rejected");
    require(Anima::context_cache_name(ctx, 0).empty() && Anima::context_cache_name(ctx, 4).empty(),
            "invalid cache ID accepted");
    auto original = Anima::context_cache_name(ctx, 1);
    ctx.attn_type = SDAttentionType::FLASH;
    require(Anima::context_cache_name(ctx, 1) != original, "flash setting reuses incompatible cache");
    ctx.linear_scale = 1.f;
    require(Anima::context_cache_name(ctx, 1).empty(), "non-default scale unexpectedly cached");
    ctx.linear_scale = 0.f;
    ctx.attn_scale = 1.f;
    require(Anima::context_cache_name(ctx, 1).empty(), "non-default attention scale unexpectedly cached");
}
} // namespace

int main() {
    try {
        sd_set_log_callback(
            [](sd_log_level_t level, const char * text, void *) {
                if (level >= SD_LOG_WARN)
                    std::fputs(text, stderr);
            },
            nullptr, false);
        auto backend = image_test::cpu();
        identifiers();
        options(backend.get());
        reuse_and_lifetime(backend.get(), false);
        reuse_and_lifetime(backend.get(), true);
        padding_composition(backend.get());
        allocation_failure(backend.get());
        std::puts(
            "Anima context ID, whole-runner parity, cache ownership/lifetime, padding and allocation fallback passed (synthetic CPU)");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Anima context regression failed: %s\n", error.what());
        return 1;
    }
    return 0;
}
