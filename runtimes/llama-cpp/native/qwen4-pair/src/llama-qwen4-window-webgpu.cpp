#if defined(LCB_QWEN4_WINDOW_REGISTRY)

#include "llama-qwen4-window-webgpu.h"

#include "llama-context.h"
#include "llama-memory-hybrid-idx.h"

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
#include "ggml-webgpu-qwen4-window-profile.hpp"
#endif

#include <algorithm>
#include <memory>
#include <utility>

namespace {

struct qwen4_registry_lease {
    const ggml_webgpu_qwen4_window_v4 & api;
    std::shared_ptr<ggml_webgpu_qwen4_device_storage> storage;
    ggml_webgpu_qwen4_window * handle = nullptr;

    void destroy() noexcept {
        try {
            if (auto * owned = std::exchange(handle, nullptr)) api.destroy(owned);
        } catch (...) {
            // Ordered recovery was checked by llama before release.
        }
    }

    ~qwen4_registry_lease() { destroy(); }
};

class qwen4_registry_output final : public llama_qwen4_device_t1 {
  public:
    qwen4_registry_output(std::shared_ptr<qwen4_registry_lease> owner, uint64_t ticket)
        : lease(std::move(owner)), ticket(ticket) {}

    void set_span(ggml_webgpu_qwen4_device_logits_span span) noexcept { retained = span; }

    uint64_t device_epoch() const noexcept override { return lease->api.device_epoch(lease->handle); }
    llama_qwen4_device_logits_span logits_span() const noexcept override {
        return {retained.buffer, retained.offset, retained.bytes};
    }
    llama_qwen4_device_t1_receipt completion() noexcept override { return {}; }
    bool rollback() noexcept override { return false; }
    void accept() noexcept override { lease->api.publish_retained(lease->handle, ticket); }
    bool read_logits(float * dst, size_t count) noexcept override {
        try {
            return lease->api.read_retained(lease->handle, ticket, dst, count);
        } catch (...) {
            return false;
        }
    }

  private:
    std::shared_ptr<qwen4_registry_lease> lease;
    uint64_t ticket;
    ggml_webgpu_qwen4_device_logits_span retained{};
};

class qwen4_registry_device final : public llama_qwen4_window_device {
  public:
    qwen4_registry_device(llama_context & ctx, ggml_backend_t backend, ggml_webgpu_qwen4_exact_result * exact,
                         const ggml_webgpu_qwen4_window_v4 & api,
                         const ggml_webgpu_qwen4_device_storage_v1 & storage_api,
                         const std::shared_ptr<ggml_webgpu_qwen4_device_storage> & storage,
                         llama_qwen4_window_sealer seal)
        : ctx(ctx), backend(backend), exact(exact), storage_api(storage_api), seal(seal),
          lease(new qwen4_registry_lease{api, storage}) {}

    ~qwen4_registry_device() override {
        // A failed retirement can still invoke the provider's live callback
        // while destroying this handle. Keep this object and its plan valid.
        if (attempted && !has_output) lease->destroy();
    }

    ggml_backend_t producer() const noexcept override { return backend; }
    bool supports_ranked() const noexcept override { return lease->api.supports_ranked(exact); }
    uint64_t device_epoch() const noexcept override {
        return lease->handle ? lease->api.device_epoch(lease->handle) : storage_api.device_epoch(lease->storage.get());
    }

    llama_qwen4_window_receipt run(const llama_qwen4_window_request & request) noexcept override {
        llama_qwen4_window_receipt result{};
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        qwen4_window_profile::registry profile(request.stamp.ticket, request.count);
#endif
        issued = request;
        memory = ctx.get_memory();
        try {
            if (!seal || device_epoch() != issued.stamp.epoch) return result;
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            qwen4_window_profile::phase seal_phase(profile, profile.seal_us);
#endif
            plan = seal(ctx, backend, issued);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            seal_phase.finish();
#endif
            if (!plan || !live(issued.stamp.ticket)) return result;
            if (plan->eog.size() > 16) return result;
            for (uint32_t i = 0; i < issued.count; ++i) {
                const auto & stage = plan->stages[i];
                if (!stage.graph || !stage.graph_generation || !stage.expected_batches ||
                    stage.position != issued.stamp.position + static_cast<llama_pos>(i)) return result;
            }
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            qwen4_window_profile::phase create(profile, profile.create_us);
#endif
            lease->handle = lease->api.create(backend, exact, lease->storage.get(), &ctx);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            create.finish();
#endif
            if (!lease->handle || device_epoch() != issued.stamp.epoch) return result;
            pending_output = std::make_unique<qwen4_registry_output>(lease, issued.stamp.ticket);

            ggml_webgpu_qwen4_window_sampling sampling{};
            if (issued.preview) {
                sampling.top_p = issued.preview->top_p;
                sampling.temperature = issued.preview->temperature;
                for (size_t i = 0; i < sampling.draws.size(); ++i)
                    sampling.draws[i] = static_cast<float>(issued.preview->draws[i]);
            }

            const ggml_webgpu_qwen4_window_request queued{
                issued.stamp.ticket, issued.stamp.generation, issued.stamp.ticket, issued.older, issued.previous,
                issued.count, plan->eog.data(), static_cast<uint32_t>(plan->eog.size()),
                plan->attention_undo.data(), plan->attention_undo.size(),
                +[](void * user, uint64_t revision) { return static_cast<qwen4_registry_device *>(user)->live(revision); }, this,
                issued.preview ? &sampling : nullptr,
            };
            ggml_webgpu_qwen4_window_receipt observed{};
            attempted = true;
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            qwen4_window_profile::phase submit_wait(profile, profile.submit_wait_us);
#endif
            const auto status = lease->api.submit_and_wait(lease->handle, &queued, plan->stages.data(), &observed);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
            submit_wait.finish();
#endif
            if (status == ggml_webgpu_qwen4_window_status::declined) {
                attempted = false;
                return result;
            }
            if (status == ggml_webgpu_qwen4_window_status::device_lost) return result;
            if (observed.transaction != issued.stamp.ticket || observed.seed_generation != issued.stamp.generation ||
                observed.device_epoch != issued.stamp.epoch || !live(issued.stamp.ticket)) return result;
            result.stamp = issued.stamp;
            result.seed = observed.base_token;
            if (status == ggml_webgpu_qwen4_window_status::ready) {
                if (observed.evaluated > issued.count) return result;
                result.offered = true;
                result.evaluated = observed.evaluated;
                std::copy_n(observed.ids, result.ids.size(), result.ids.begin());
                if (issued.preview) {
                    for (uint32_t i = 0; i <= observed.evaluated; ++i) {
                        const auto & rank = observed.ranks[i];
                        result.ranks[i] = {issued.stamp, i, rank.count, rank.entries};
                    }
                }
                certified = result;
            }
        } catch (...) {
            // The context will request an ordered restore before fallback.
        }
        return result;
    }

    llama_qwen4_window_retained settle(uint32_t count, const llama_token *) noexcept override {
        using status = ggml_webgpu_qwen4_window_settled;
        if (!count) has_output = false;
        if (device_epoch() != issued.stamp.epoch) return {};
        if (!attempted) return {issued.stamp, count == 0, 0};
        try {
            const auto settled = lease->api.settle(lease->handle, issued.stamp.ticket, count);
            switch (settled) {
                case status::restored:
                    attempted = false;
                    return {issued.stamp, count == 0, 0};
                case status::retained:
                    if (!certified.offered || !count || count != certified.evaluated || count > llama_qwen4_window_depth) return {};
                    has_output = true;
                    return {issued.stamp, true, count, certified.ids[count]};
                case status::replay_required:
                    attempted = false;
                    return {issued.stamp, true, 0, LLAMA_TOKEN_NULL, true};
                case status::failed:
                    return {};
            }
        } catch (...) {
            return {};
        }
        return {};
    }

    std::unique_ptr<llama_qwen4_device_t1> take_output() noexcept override {
        if (!has_output || !pending_output || device_epoch() != issued.stamp.epoch) return {};
        try {
            ggml_webgpu_qwen4_device_logits_span span{};
            if (!lease->api.retained_span(lease->handle, issued.stamp.ticket, &span)) return {};
            pending_output->set_span(span);
            return std::move(pending_output);
        } catch (...) {
            return {};
        }
    }

  private:
    bool live(uint64_t revision) const noexcept {
        const auto * owner = issued.views[0];
        return revision && revision == issued.stamp.ticket && ctx.get_memory() == memory &&
               llama_memory_seq_pos_max(memory, 0) == issued.stamp.position - 1 && owner &&
               owner->can_commit_qwen4_kv_append() && owner->get_recr()->can_commit_t1(issued.count) &&
               plan && plan->bindings_current();
    }

    llama_context & ctx;
    ggml_backend_t backend;
    ggml_webgpu_qwen4_exact_result * exact;
    const ggml_webgpu_qwen4_device_storage_v1 & storage_api;
    llama_qwen4_window_sealer seal;
    std::shared_ptr<qwen4_registry_lease> lease;
    llama_memory_t memory = nullptr;
    llama_qwen4_window_request issued{};
    std::unique_ptr<llama_qwen4_window_plan> plan;
    std::unique_ptr<qwen4_registry_output> pending_output;
    llama_qwen4_window_receipt certified{};
    bool attempted = false;
    bool has_output = false;
};

} // namespace

std::unique_ptr<llama_qwen4_window_device> llama_context::make_qwen4_registry_window(llama_qwen4_window_sealer seal) {
    if (!seal || !exact_output.state || !exact_output.backend || !exact_output.append_storage || !exact_output.append_api) return {};
    auto * device = ggml_backend_get_device(exact_output.backend);
    auto * registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    const auto get = registry ? reinterpret_cast<ggml_webgpu_get_qwen4_window_v4_t>(
        ggml_backend_reg_get_proc_address(registry, GGML_WEBGPU_QWEN4_WINDOW_V4)) : nullptr;
    const auto * api = get ? get() : nullptr;
    if (!api || !api->create || !api->destroy || !api->device_epoch || !api->submit_and_wait || !api->settle ||
        !api->retained_span || !api->read_retained || !api->publish_retained) return {};
    return std::make_unique<qwen4_registry_device>(*this, exact_output.backend, exact_output.state, *api,
                                                   *exact_output.append_api, exact_output.append_storage, seal);
}

#endif
