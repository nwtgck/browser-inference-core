#include "llama-context.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"
#include "llama-qwen4-device-t1.h"
#include "llama-qwen4-t1-transaction.h"
#include "models/file-backed-rows.h"
#include "models/models.h"
#include "../ggml/src/ggml-webgpu-qwen4-device-storage.h"

#include <algorithm>
#include <memory>
#include <vector>

namespace {

class webgpu_append final : public llama_qwen4_device_t1 {
  public:
    webgpu_append(ggml_backend_t backend, const ggml_webgpu_qwen4_device_storage_v1 & api,
                  const std::shared_ptr<ggml_webgpu_qwen4_device_storage> & storage,
                  const ggml_webgpu_qwen4_exact_v1 & selector_api, ggml_webgpu_qwen4_exact_result * selector,
                  const llama_context * context, uint64_t generation, uint64_t ticket, llama_pos position)
        : backend(backend), api(api), storage(storage), selector_api(selector_api), selector(selector),
          context(context), generation(generation), ticket(ticket), position(position) {}

    uint64_t device_epoch() const noexcept override {
        return api.device_epoch(storage.get());
    }

    llama_qwen4_device_logits_span logits_span() const noexcept override {
        ggml_webgpu_qwen4_device_logits_span span{};
        return api.logits_span(storage.get(), &span)
                   ? llama_qwen4_device_logits_span{span.buffer, span.offset, span.bytes}
                   : llama_qwen4_device_logits_span{};
    }

    bool backup(const llama_memory_hybrid_idx & memory, const llama_memory_hybrid_idx_context & owner) {
        const auto * cache = memory.get_mem_attn();
        const auto & layers = cache->get_layer_ids();
        const size_t slot = cache->get_cells(0).used_max_p1();
        ggml_context_ptr views(ggml_init({ggml_tensor_overhead() * (2 * layers.size() + 1), nullptr, true}));
        if (!views)
            return false;
        std::vector<ggml_webgpu_qwen4_kv_row> rows;
        rows.reserve(2 * layers.size());
        for (const auto layer : layers) {
            auto * v = owner.get_attn()->get_v(views.get(), layer);
            while (v && v->view_src)
                v = v->view_src;
            for (auto * tensor : {cache->get_k_storage(layer), v}) {
                if (!tensor || tensor->type != GGML_TYPE_F16 || !ggml_is_contiguous(tensor) || tensor->ne[2] != 1 ||
                    tensor->ne[3] != 1 || slot >= uint64_t(tensor->ne[1])) {
                    return false;
                }
                rows.push_back({tensor, slot * tensor->nb[1], tensor->nb[1]});
            }
        }
        backed_up =
            api.snapshot_guarded(storage.get(), backend, rows.data(), rows.size(), selector, context, generation);
        return backed_up;
    }

    bool capture(const ggml_tensor * logits) {
        captured = api.capture_guarded_logits(storage.get(), backend, logits, selector, context, generation);
        return captured;
    }

    llama_qwen4_device_t1_receipt completion() noexcept override {
        using status = llama_qwen4_device_t1_status;
        const auto epoch = device_epoch();
        if (!captured || !epoch)
            return {};
        if (!selector_api.collect_staged(selector, context, generation, &selection)) {
            return {ticket, generation, epoch, position, LLAMA_TOKEN_NULL, status::failed};
        }
        observed_token = llama_token(selection.token);
        suppressed = !selection.ready;
        const llama_token next =
            selection.next_token == UINT32_MAX ? LLAMA_TOKEN_NULL : llama_token(selection.next_token);
        return {ticket,
                generation,
                epoch,
                position,
                observed_token,
                suppressed ? status::miss : selection.completed ? status::complete : status::failed,
                next};
    }

    llama_token first_token() const noexcept {
        return observed_token;
    }

    bool rollback() noexcept override {
        if (!device_epoch())
            return false;
        if (!backed_up)
            return true;
        return suppressed ? api.retire_suppressed(storage.get(), backend) : api.restore(storage.get(), backend);
    }
    void accept() noexcept override {
        api.release_undo(storage.get());
    }
    bool read_logits(float * dst, size_t count) noexcept override {
        return api.read_logits(storage.get(), dst, count);
    }
    size_t read_compact(ggml_webgpu_qwen4_compact_entry * dst, size_t capacity) const noexcept override {
        return copy_compact(selection.next_compact, selection.next_compact_count, dst, capacity);
    }
    size_t read_first_compact(ggml_webgpu_qwen4_compact_entry * dst, size_t capacity) const noexcept {
        return copy_compact(selection.first_compact, selection.first_compact_count, dst, capacity);
    }

  private:
    static size_t copy_compact(const ggml_webgpu_qwen4_compact_entry * source, size_t count,
                               ggml_webgpu_qwen4_compact_entry * dst, size_t capacity) noexcept {
        if (count > capacity || count > GGML_WEBGPU_QWEN4_COMPACT_COUNT)
            return 0;
        std::copy_n(source, count, dst);
        return count;
    }

    ggml_backend_t backend;
    const ggml_webgpu_qwen4_device_storage_v1 & api;
    std::shared_ptr<ggml_webgpu_qwen4_device_storage> storage;
    const ggml_webgpu_qwen4_exact_v1 & selector_api;
    ggml_webgpu_qwen4_exact_result * selector;
    const llama_context * context;
    uint64_t generation;
    uint64_t ticket;
    llama_pos position;
    bool backed_up = false;
    bool captured = false;
    bool suppressed = false;
    llama_token observed_token = LLAMA_TOKEN_NULL;
    ggml_webgpu_qwen4_staged_selection selection{};
};

} // namespace

bool llama_context::prepare_qwen4_gpu_append_storage() {
    if (!qwen4_t1_reserved || !qwen4_t1_model_admitted)
        return false;
    if (exact_output.append_storage)
        return true;
    try {
        for (const auto & backend : backends) {
            auto * device = ggml_backend_get_device(backend.get());
            auto * registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
            if (!registry)
                continue;
            const auto get = reinterpret_cast<ggml_webgpu_get_qwen4_device_storage_v1_t>(
                ggml_backend_reg_get_proc_address(registry, GGML_WEBGPU_QWEN4_DEVICE_STORAGE_V1));
            const auto * api = get ? get() : nullptr;
            if (!api || !prepare_qwen4_exact_output(backend.get(), model.vocab.n_tokens()))
                continue;
            auto * storage = api->create(backend.get(), model.vocab.n_tokens());
            if (!storage)
                continue;
            exact_output.append_storage = std::shared_ptr<ggml_webgpu_qwen4_device_storage>(storage, api->destroy);
            exact_output.append_api = api;
            return true;
        }
    } catch (const std::exception &) {
        return false;
    }
    return false;
}

bool llama_context::prepare_qwen4_gpu_rows() {
    if (exact_output.gpu_rows)
        return true;
    if (!exact_output.append_storage || exact_output.queued || qwen4_pending)
        return false;
    const auto & hp = model.hparams;
    const auto & reader = static_cast<const llama_model_qwen4exp &>(model).file_backed_ple;
    if (!reader || !reader->source_valid() || reader->rows() > UINT32_MAX || hp.ple_ngram_size != 3 ||
        hp.ple_heads_per_ngram > 8 || hp.ple_n_heads != 2 * hp.ple_heads_per_ngram || hp.n_embd_inp() != hp.n_embd ||
        hp.f_embedding_scale || !model.hdmd.inv.empty() || !model.hdmd.rot.empty())
        return false;
    ggml_webgpu_qwen4_row_config config{
        hp.n_embd, hp.ple_head_dim, hp.ple_heads_per_ngram, hp.ple_eos_token_id, uint32_t(reader->rows()), {}, {}, {}};
    std::copy_n(hp.ple_layer_multipliers.begin(), 3, config.multiplier);
    for (uint32_t i = 0; i < hp.ple_n_heads; ++i) {
        if (hp.ple_head_offsets[i] > UINT32_MAX || hp.ple_head_vocab_sizes[i] > UINT32_MAX)
            return false;
        config.offset[i] = uint32_t(hp.ple_head_offsets[i]);
        config.modulus[i] = uint32_t(hp.ple_head_vocab_sizes[i]);
    }
    exact_output.gpu_rows = exact_output.api->configure_rows(exact_output.state, this, config);
    return exact_output.gpu_rows;
}

bool llama_context::prepare_qwen4_guarded_sampling() {
    if (exact_output.staged_compact)
        return true;
    if (!prepare_qwen4_gpu_rows())
        return false;
    exact_output.staged_compact = exact_output.api->prepare_staged_compact(exact_output.state, this);
    return exact_output.staged_compact;
}

bool llama_context::refill_qwen4_gpu_rows(const ggml_webgpu_qwen4_row_refill * rows, size_t count) {
    return exact_output.gpu_rows && !qwen4_pending &&
           exact_output.api->refill_rows(exact_output.state, this, rows, count);
}

void llama_context::learn_qwen4_gpu_rows(llama_token token, const llm_graph_result & result) {
    const auto & keys = result.qwen4_ple_keys;
    const auto * values = result.qwen4_ple_values;
    const size_t width = model.hparams.ple_head_dim;
    auto * embedding = result.t_inp_embd;
    if (token < 0 || !embedding || !values || keys.empty() || keys.size() > 16 || values->size() != keys.size() * width)
        return;
    std::array<ggml_webgpu_qwen4_row_refill, 16> rows;
    for (size_t i = 0; i < keys.size(); ++i) {
        rows[i] = {true, uint32_t(keys[i]), values->data() + i * width, width};
    }
    auto producer = ggml_backend_sched_get_tensor_backend(sched.get(), embedding);
    const bool refresh = exact_output.refresh_embedding == token;
    if (refresh)
        exact_output.refresh_embedding = LLAMA_TOKEN_NULL;
    if (!exact_output.api->refill_embedding(exact_output.state, this, producer, uint32_t(token), embedding, refresh) ||
        !refill_qwen4_gpu_rows(rows.data(), keys.size())) {
        exact_output.gpu_rows = false;
    }
}

llama_qwen4_device_t1_status llama_context::begin_qwen4_gpu_append(llama_pos position,
                                                                   const llama_qwen4_cached_input * cached,
                                                                   uint64_t & ticket,
                                                                   llama_qwen4_device_t1_receipt & receipt) {
    using status = llama_qwen4_device_t1_status;
    receipt = {};
    ticket = 0;
    if (!exact_output.queued || qwen4_pending || qwen4_device_blocked)
        return receipt.status = status::failed;

    const auto fallback = [&](status reason = status::miss, llama_token observed = LLAMA_TOKEN_NULL) {
        const bool retired = !ticket || finish_qwen4_t1(ticket, LLAMA_TOKEN_NULL, false);
        ticket = 0;
        const auto token = observed == LLAMA_TOKEN_NULL ? qwen4_collect_queued_selection() : observed;
        exact_output.queued = false;
        if (!retired || token == LLAMA_TOKEN_NULL) {
            qwen4_device_blocked = true;
            return receipt.status = status::failed;
        }
        exact_output.lazy = true;
        exact_output.token = token;
        receipt.token = reason == status::aborted ? LLAMA_TOKEN_NULL : token;
        return receipt.status = reason;
    };
    const auto & hp = model.hparams;
    if (!exact_output.append_storage || exact_output.append_storage.use_count() != 1 || !qwen4_t1_model_admitted ||
        hp.ple_ngram_size != 3 || !hp.ple_n_heads || model.per_layer_tok_embd || hp.n_embd_inp() != hp.n_embd ||
        hp.f_embedding_scale || !model.hdmd.inv.empty() || !model.hdmd.rot.empty() || !cparams.causal_attn ||
        !cparams.offload_kqv || cparams.cb_eval || cparams.embeddings_layer_inp_dev) {
        return fallback();
    }
    if (cached) {
        if (cached->token < 0 || uint32_t(cached->token) >= model.vocab.n_tokens() ||
            llama_vocab_is_eog(&model.vocab, cached->token) || !cached->embedding || !cached->ple)
            return fallback();
    } else {
        const auto & reader = static_cast<const llama_model_qwen4exp &>(model).file_backed_ple;
        if (!exact_output.gpu_rows || !reader || !reader->source_valid())
            return fallback();
    }
    const auto prepared = prepare_qwen4_t1(position, ticket);
    if (prepared != LCB_QWEN4_T1_READY) {
        return fallback(prepared == LCB_QWEN4_T1_ABORTED ? status::aborted : status::miss);
    }

    try {
        auto * owner = get_qwen4_t1_device_plan(ticket);
        if (!owner)
            return fallback();
        std::vector<llama_token> previous;
        owner->get_attn()->get_prev_tokens(owner->get_ubatch(), 2, previous);
        if (previous.size() != 2 || (cached && (previous[0] != cached->older || previous[1] != cached->previous))) {
            return fallback();
        }

        const auto consumer = exact_output.backend;
        const auto device = ggml_backend_get_device(consumer);
        const auto & storage = exact_output.append_storage;
        const auto & api = *exact_output.append_api;
        if (!device || !api.begin_use(storage.get(), consumer))
            return fallback();
        auto adapter = std::make_unique<webgpu_append>(consumer, api, storage, *exact_output.api, exact_output.state,
                                                       this, exact_output.generation, ticket, position);
        auto * append = adapter.get();
        if (!attach_qwen4_t1_device(ticket, exact_output.generation, std::move(adapter)))
            return fallback();
        if (!append->backup(*static_cast<const llama_memory_hybrid_idx *>(memory.get()), *owner))
            return fallback();

        struct stage_args {
            llama_context * context;
            const llama_qwen4_cached_input * cached;
            llama_token previous, older;
        } args{this, cached, previous[1], previous[0]};
        const llama_qwen4_input_plan input{
            device,
            +[](void * user, ggml_backend_t backend, ggml_tensor * embedding, ggml_tensor * ple) {
                const auto & arg = *static_cast<const stage_args *>(user);
                if (arg.cached) {
                    return arg.context->qwen4_stage_queued_inputs(backend, arg.cached->token, arg.cached->embedding,
                                                                  arg.cached->ple, embedding, ple);
                }
                auto & output = arg.context->exact_output;
                return output.api->stage_rows(output.state, backend, arg.context, output.generation,
                                              uint32_t(arg.previous), uint32_t(arg.older), embedding, ple);
            },
            &args,
            +[](void * user, ggml_backend_t backend, ggml_cgraph * graph) {
                const auto & context = *static_cast<const stage_args *>(user)->context;
                const auto & output = context.exact_output;
                return output.api->dispatch_staged(output.state, backend, &context, output.generation, graph);
            },
        };
        ggml_status graph_status;
        auto * result =
            process_ubatch(owner->get_ubatch(), LLM_GRAPH_TYPE_DEFAULT, owner, graph_status, true, nullptr, &input);
        if (!result || !result->get_logits() || !append->capture(result->get_logits()))
            return fallback();

        const auto outcome = observe_qwen4_t1_device(ticket, receipt);
        if (outcome != status::complete && outcome != status::miss)
            return fallback(status::miss, append->first_token());
        if (outcome == status::miss && !cached && receipt.token != LLAMA_TOKEN_NULL) {
            exact_output.refresh_embedding = receipt.token;
        }
        exact_output.queued = false;
        exact_output.lazy = true;
        exact_output.token = receipt.token;
        exact_output.compact_count =
            append->read_first_compact(exact_output.compact.data(), exact_output.compact.size());
        if (outcome == status::complete)
            exact_output.terminal_generation = exact_output.generation;
        return receipt.status;
    } catch (...) {
        return fallback();
    }
}
