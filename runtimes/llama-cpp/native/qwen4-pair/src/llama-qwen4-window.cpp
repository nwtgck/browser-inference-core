#include "llama-qwen4-context-internal.hpp"

#include "llama-batch.h"
#include "llama-model.h"
#include "llama-qwen4-t1-transaction.h"
#include "llama-sampler.h"

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
#include "ggml-webgpu-qwen4-window-profile.hpp"
#endif

#if defined(LCB_QWEN4_WINDOW_REGISTRY)
#include "llama-qwen4-window-webgpu.h"
#endif

#include <algorithm>
#include <exception>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#if !defined(LCB_QWEN4_WINDOW_PROVIDER)
std::unique_ptr<llama_qwen4_window_device> llama_make_qwen4_window_device(
        llama_context &, ggml_backend_t, ggml_webgpu_qwen4_exact_result *) {
    return {};
}
#endif

bool llama_context::has_qwen4_window() const noexcept {
    return qwen4_pending && qwen4_pending->window;
}

bool llama_context::qwen4_window_context_admitted() const {
    return !qwen4_device_blocked && !qwen4_pending &&
           qwen4_t1_model_admitted && qwen4_t1_reserved && compact_qsa_memory && exact_output.gpu_rows &&
           exact_output.append_storage && exact_output.state && exact_output.backend && !exact_output.queued &&
           exact_output.generation != UINT64_MAX && cparams.flash_attn && cparams.causal_attn && cparams.offload_kqv &&
           !cparams.cb_eval && !cparams.training && !cparams.embeddings && !cparams.embeddings_nextn &&
           !cparams.embeddings_nextn_dev && !cparams.moe_random_routing && !cparams.embeddings_layer_inp_dev &&
           sampling.samplers.empty() && loras->empty() &&
           std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(),
                        [](bool enabled) { return enabled; });
}

uint32_t llama_context::qwen4_window_capacity(const llama_sampler * sampler) const {
#if defined(LCB_QWEN4_WINDOW_PROVIDER) && defined(LCB_QWEN4_WINDOW_REGISTRY)
    if (!qwen4_window_context_admitted() || !llama_sampler_is_qwen4_window_greedy(sampler)) return 0;
    auto * device = ggml_backend_get_device(exact_output.backend);
    auto * registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    return registry && ggml_backend_reg_get_proc_address(registry, GGML_WEBGPU_QWEN4_WINDOW_V4) ? llama_qwen4_window_depth : 0;
#else
    GGML_UNUSED(sampler);
    return 0;
#endif
}

uint32_t llama_context::qwen4_ranked_window_capacity(const llama_sampler * sampler) const {
#if defined(LCB_QWEN4_WINDOW_PROVIDER) && defined(LCB_QWEN4_WINDOW_REGISTRY) && defined(GGML_WEBGPU_QWEN4_WINDOW_V4)
    if (!qwen4_window_context_admitted() || !exact_output.staged_compact ||
        !llama_sampler_qwen4_ranked_window_admitted(sampler)) return 0;
    auto * device = ggml_backend_get_device(exact_output.backend);
    auto * registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    const auto get = registry ? reinterpret_cast<ggml_webgpu_get_qwen4_window_v4_t>(
        ggml_backend_reg_get_proc_address(registry, GGML_WEBGPU_QWEN4_WINDOW_V4)) : nullptr;
    const auto * api = get ? get() : nullptr;
    return api && api->supports_ranked(exact_output.state) ? llama_qwen4_window_depth : 0;
#else
    GGML_UNUSED(sampler);
    return 0;
#endif
}

bool llama_context::restore_qwen4_window() noexcept {
    auto & pending = *qwen4_pending;
    const auto & window = *pending.window;
    pending.executing = true;
    const bool allowed = pending.owner->can_commit_qwen4_kv_append() &&
                         pending.owner->get_recr()->can_commit_t1() &&
                         window.device->device_epoch() == window.request.stamp.epoch;
    const auto restored = allowed ? window.device->settle(0, nullptr) : llama_qwen4_window_retained{};
    pending.executing = false;
    gf_res_prev_active = nullptr;
    return restored.ready && !restored.replay_required && restored.stamp == window.request.stamp && restored.count == 0 &&
           window.device->device_epoch() == window.request.stamp.epoch;
}

int llama_context::settle_qwen4_window_base(llama_token proven, bool ranked) {
    const auto vocab = model.vocab.n_tokens();
    if (proven >= 0 && uint32_t(proven) < vocab) {
        exact_output.queued = false;
        exact_output.lazy = true;
        exact_output.token = ranked ? LLAMA_TOKEN_NULL : proven;
        exact_output.terminal_generation = qwen4_window_generation = exact_output.generation;
        account_evaluation();
        return 0;
    }

    // The selector owns the base snapshot across all reserved stages. An
    // incomplete window receipt says nothing about those original logits.
    try {
        const auto seed = qwen4_collect_queued_selection();
        if (seed >= 0 && uint32_t(seed) < vocab) {
            exact_output.lazy = true;
            exact_output.token = ranked ? LLAMA_TOKEN_NULL : seed;
            exact_output.terminal_generation = qwen4_window_generation = exact_output.generation;
            account_evaluation();
            return 0;
        }
        if (logits.data && logits.size >= vocab && exact_output.api->read(
                exact_output.state, this, exact_output.generation, logits.data, size_t(vocab) * sizeof(float))) {
            exact_output.lazy = false;
            exact_output.token = LLAMA_TOKEN_NULL;
            account_evaluation();
            return 0;
        }
    } catch (const std::exception &) {
        // An ambiguous producer failure cannot be retried on this context.
    }
    qwen4_device_blocked = true;
    return -3;
}

int llama_context::decode_qwen4_window(const llama_batch & batch, llama_sampler * sampler, uint32_t max_evaluated,
                                      llama_qwen4_window_result & result, llama_qwen4_window_factory create, bool ranked) {
    result = {};
    if (has_qwen4_window() || qwen4_device_blocked) return -3;
    if (!max_evaluated || max_evaluated > llama_qwen4_window_depth) return -1;

    const auto ordinary = [&] { return llama_decode_bicore_with_sampler(this, &batch, sampler); };
    llama_qwen4_sampler_preview preview;
    if (ranked ? !llama_sampler_qwen4_preview(sampler, preview) : !llama_sampler_is_qwen4_window_greedy(sampler)) {
        return ordinary();
    }
    if (!create || !qwen4_window_context_admitted() || (ranked && !exact_output.staged_compact) ||
        batch.n_tokens != 1 || !batch.token || batch.embd || (batch.logits && !batch.logits[0]) ||
        (batch.seq_id && (!batch.n_seq_id || batch.n_seq_id[0] != 1 || !batch.seq_id[0] || batch.seq_id[0][0] != 0)) ||
        exact_output.pair_backoff.take_single_decode()) {
        return ordinary();
    }

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    qwen4_window_profile::context profile(max_evaluated, ranked);
#endif
    std::unique_ptr<llama_qwen4_window_pending> window;
    try {
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        qwen4_window_profile::phase factory(profile, profile.factory_us);
#endif
        auto device = create(*this, exact_output.backend, exact_output.state);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        factory.finish();
#endif
        if (!device || (ranked && !device->supports_ranked()) ||
            !device->device_epoch() || device->producer() != exact_output.backend ||
            (qwen4_device_epoch && device->device_epoch() != qwen4_device_epoch)) return ordinary();
        window = std::make_unique<llama_qwen4_window_pending>();
        window->device = std::move(device);
        if (ranked) window->request.preview = preview;
    } catch (const std::exception &) {
        return ordinary();
    }

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    qwen4_window_profile::phase base_phase(profile, profile.base_us);
#endif
    const auto code = decode(batch, ranked ? llama_qwen4_pick::queued_compact : llama_qwen4_pick::queued);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    base_phase.finish();
#endif
    if (code) {
        if (exact_output.queued) {
            exact_output.queued = false;
            qwen4_device_blocked = true;
        }
        return code;
    }
    if (!exact_output.queued) return 0;
    const auto epoch = window->device->device_epoch();
    if (!epoch || window->device->producer() != exact_output.backend ||
        (qwen4_device_epoch && qwen4_device_epoch != epoch)) return settle_qwen4_window_base(LLAMA_TOKEN_NULL, ranked);

    const auto last = llama_memory_seq_pos_max(memory.get(), 0);
    if (last < 0 || last >= std::numeric_limits<llama_pos>::max() - static_cast<llama_pos>(max_evaluated)) {
        return settle_qwen4_window_base(LLAMA_TOKEN_NULL, ranked);
    }
    const auto position = last + 1;
    uint64_t ticket = 0;
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    qwen4_window_profile::phase reserve(profile, profile.reserve_us);
#endif
    const auto admission = prepare_qwen4_t1(position, ticket);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    profile.ticket = ticket;
#endif
    if (admission != LCB_QWEN4_T1_READY) {
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        reserve.finish();
#endif
        const auto settled = settle_qwen4_window_base(LLAMA_TOKEN_NULL, ranked);
        if (!settled && admission == LCB_QWEN4_T1_ABORTED) {
            qwen4_device_blocked = true;
            return 2;
        }
        return settled;
    }
    auto & pending = *qwen4_pending;
    auto & owner = *pending.owner;
    auto & request = window->request;
    request.stamp = {ticket, exact_output.generation, epoch, position};
    request.count = max_evaluated;
    request.views[0] = &owner;

    const auto abandon_plan = [&] {
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        reserve.finish();
#endif
        discard_qwen4_t1();
        qwen4_pair_rejected();
        return settle_qwen4_window_base(LLAMA_TOKEN_NULL, ranked);
    };
    try {
        if (!owner.arm_qwen4_device_append()) return abandon_plan();
        while (request.count > 1 && !owner.reserve_qwen4_device_window(request.count)) {
            --request.count;
        }
        auto & hybrid = static_cast<llama_memory_hybrid_idx &>(*memory);
        std::vector<llama_token> history;
        owner.get_attn()->get_prev_tokens(owner.get_ubatch(), 2, history);
        if (history.size() != 2) return abandon_plan();
        request.older = history[0];
        request.previous = history[1];
        for (uint32_t i = 1; i < request.count; ++i) {
            auto ubatch = llama_batch_allocr::make_token_ubatch(model.hparams.n_pos_per_embd(), 1, 1);
            ubatch.token[0] = owner.get_ubatch().token[0];
            ubatch.seq_id[0] = ubatch.seq_id_unq;
            ubatch.n_seq_id[0] = 1;
            ubatch.output[0] = 1;
            for (uint32_t d = 0; d < ubatch.n_pos; ++d) {
                ubatch.pos[d] = d == 3 ? 0 : position + static_cast<llama_pos>(i);
            }
            auto & view = window->suffix[i - 1];
            view = hybrid.init_qwen4_kv_suffix(owner, ubatch);
            if (!view) return abandon_plan();
            request.views[i] = view.get();
        }
    } catch (const std::exception &) {
        return abandon_plan();
    }

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    reserve.finish();
#endif
    window->sampler = sampler;
    pending.window = std::move(window);
    qwen4_device_epoch = epoch;
    pending.executing = true;
    auto & attached = *pending.window;
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    qwen4_window_profile::phase device_phase(profile, profile.device_us);
#endif
    attached.receipt = attached.device->run(request);
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    device_phase.finish();
    qwen4_window_profile::phase finalize(profile, profile.finalize_us);
#endif
    pending.executing = false;
    gf_res_prev_active = nullptr;
    const auto & receipt = attached.receipt;
    const auto vocab = model.vocab.n_tokens();
    const auto is_eog = [&](llama_token token) { return llama_vocab_is_eog(&model.vocab, token); };
    const auto proven = receipt.stamp == request.stamp ? receipt.seed : LLAMA_TOKEN_NULL;
    if (abort_callback && abort_callback(abort_callback_data)) {
        const auto restored = discard_qwen4_t1();
        exact_output.queued = false;
        qwen4_device_blocked = true;
        return restored ? 2 : -3;
    }
    if (attached.device->device_epoch() != epoch || !owner.can_commit_qwen4_kv_append() ||
        !llama_qwen4_window_offer(request, receipt, vocab, is_eog)) {
        if (!discard_qwen4_t1()) return -3;
        qwen4_pair_rejected();
        return settle_qwen4_window_base(proven, ranked);
    }
    const auto settled = settle_qwen4_window_base(proven, ranked);
    if (settled) {
        discard_qwen4_t1();
        return settled;
    }
    if (ranked) {
        const auto & base = receipt.ranks[0];
        std::copy_n(base.entries.data(), base.count, exact_output.compact.data());
        exact_output.compact_count = base.count;
    }
    result.ticket = ticket;
    result.evaluated = receipt.evaluated;
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
    profile.evaluated = receipt.evaluated;
    profile.published = true;
#endif
    std::copy_n(receipt.ids.data(), receipt.evaluated + 1, result.ids);
    if (ranked) result.ids[receipt.evaluated] = LLAMA_TOKEN_NULL;
    return 0;
}

bool llama_context::qwen4_window_current(const llama_qwen4_window_pending & window) const {
    const auto & stamp = window.request.stamp;
    return !qwen4_device_blocked && qwen4_pending && qwen4_pending->ticket == stamp.ticket &&
           exact_output.generation == stamp.generation && qwen4_device_epoch == stamp.epoch &&
           qwen4_window_generation == stamp.generation && window.device->producer() == exact_output.backend &&
           window.device->device_epoch() == stamp.epoch;
}

llama_token llama_context::sample_qwen4_window_candidate(uint64_t ticket, llama_sampler * sampler, uint32_t ordinal) {
    if (!has_qwen4_window() || !ticket || qwen4_pending->ticket != ticket || qwen4_pending->executing) {
        return LLAMA_TOKEN_NULL;
    }
    auto & window = *qwen4_pending->window;
    const auto & owner = *qwen4_pending->owner;
    if (!window.request.preview || window.sampler != sampler || !qwen4_window_current(window) ||
        ordinal > window.receipt.evaluated || !owner.can_commit_qwen4_kv_append() ||
        (abort_callback && abort_callback(abort_callback_data))) {
        return LLAMA_TOKEN_NULL;
    }
    return window.draws.sample(sampler, window.receipt.ranks[ordinal], ordinal,
                               window.receipt.evaluated, window.receipt.ids[ordinal]);
}

int llama_context::finish_qwen4_window(uint64_t ticket, uint32_t sampled, uint32_t accepted, bool commit) {
    if (!has_qwen4_window() || !ticket || qwen4_pending->ticket != ticket || qwen4_pending->executing) return -3;
    auto & pending = *qwen4_pending;
    auto & window = *pending.window;

    const auto fail = [&](bool cancelled = false) {
        const auto restored = discard_qwen4_t1();
        exact_output.queued = false;
        qwen4_device_blocked = true;
        return cancelled && restored ? -2 : -3;
    };
    if (!commit) {
        if (sampled || accepted) return fail();
        const auto restored = discard_qwen4_t1();
        qwen4_device_blocked = true;
        return restored ? 0 : -3;
    }

    const auto interrupted = [&] { return abort_callback && abort_callback(abort_callback_data); };
    const auto & stamp = window.request.stamp;
    auto & owner = *pending.owner;
    const bool ranked = window.request.preview.has_value();
    const bool samples_match = ranked ? window.draws.can_finish(sampled, accepted) :
        llama_sampler_is_qwen4_window_greedy(window.sampler);
    if (!llama_qwen4_window_counts(window.receipt.evaluated, sampled, accepted) || !samples_match ||
        !qwen4_window_current(window) || !owner.can_commit_qwen4_kv_append() ||
        !owner.get_recr()->can_commit_t1(std::max(accepted, 1u))) return fail();
    if (interrupted()) return fail(true);

    const auto * tokens = window.receipt.ids.data();
    pending.executing = true;
    const auto retained = window.device->settle(accepted, tokens);
    pending.executing = false;
    if (!retained.ready || !(retained.stamp == stamp) || window.device->device_epoch() != stamp.epoch) return fail();

    if (retained.replay_required) {
        if (!accepted || accepted >= window.request.count || retained.count != 0) return fail();
        const auto ids = window.receipt.ids;
        const auto ranks = window.receipt.ranks;
        auto * sampler = window.sampler;
        const auto first = stamp.position;
        // The provider has already restored every guarded write. The normal
        // decoder may now publish each exact T1 while this JSPI call still
        // owns the context. If any replay fails, its prefix is not reusable.
        gf_res_prev_active = nullptr;
        qwen4_pending.reset();
        for (uint32_t i = 0; i < accepted; ++i) {
            auto token = ids[i];
            auto position = first + static_cast<llama_pos>(i);
            llama_batch batch{};
            batch.n_tokens = 1;
            batch.token = &token;
            batch.pos = &position;
            if (interrupted()) {
                qwen4_device_blocked = true;
                return -2;
            }
            const auto code = decode(batch, ranked ? llama_qwen4_pick::compact : llama_qwen4_pick::immediate);
            if (code == 2) {
                qwen4_device_blocked = true;
                return -2;
            }
            if (code || llama_memory_seq_pos_max(memory.get(), 0) != position) {
                qwen4_device_blocked = true;
                return -3;
            }
            if (ranked) {
                if (!ranks[i + 1].same_candidates(exact_output.compact.data(), exact_output.compact_count)) {
                    qwen4_device_blocked = true;
                    return -3;
                }
                continue;
            }
            auto next = qwen4_exact_token_ith(-1);
            if (next == LLAMA_TOKEN_NULL) {
                synchronize();
                next = llama_sampler_qwen4_window_raw_greedy(get_logits_ith(-1), model.vocab.n_tokens());
            }
            if (next != ids[i + 1]) {
                qwen4_device_blocked = true;
                return -3;
            }
        }
        if (interrupted()) {
            qwen4_device_blocked = true;
            return -2;
        }
        exact_output.pair_backoff.reset();
        if (!ranked) {
            for (uint32_t i = 0; i < sampled; ++i) llama_sampler_accept(sampler, ids[i]);
        }
        return static_cast<int>(accepted);
    }
    if (retained.count != accepted || (!ranked && accepted && retained.next != tokens[accepted])) return fail();
    if (interrupted()) return fail(true);

    if (accepted) {
        auto output = window.device->take_output();
        const size_t bytes = size_t(model.vocab.n_tokens()) * sizeof(float);
        if (!output || output->device_epoch() != stamp.epoch) return fail();
        const auto span = output->logits_span();
        if (!span.buffer || span.size != bytes || span.offset % sizeof(float) ||
            span.offset > std::numeric_limits<size_t>::max() - span.size) return fail();
        const auto published = window.request.count > 1 ?
            owner.commit_qwen4_device_window(tokens, accepted, retained.count) : owner.commit_qwen4_device_append(tokens[0]);
        if (!published) return fail();
        output->accept();
        qwen4_published_device_logits = std::move(output);
        qwen4_published_device_token = ranked ? LLAMA_TOKEN_NULL : retained.next;
        qwen4_published_graph = nullptr;
        qwen4_published_generation = 0;
        exact_output.lazy = false;
        exact_output.token = LLAMA_TOKEN_NULL;
        if (ranked) {
            const auto & next = window.receipt.ranks[accepted];
            std::copy_n(next.entries.data(), next.count, exact_output.compact.data());
            exact_output.compact_count = next.count;
        }
        exact_output.pair_backoff.reset();
        n_eval += accepted;
    } else if (!window.receipt.evaluated) {
        qwen4_pair_rejected();
    }
    if (!ranked) {
        for (uint32_t i = 0; i < sampled; ++i) llama_sampler_accept(window.sampler, tokens[i]);
    }
    gf_res_prev_active = nullptr;
    qwen4_pending.reset();
    return static_cast<int>(accepted);
}
