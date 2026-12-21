#include "ggml-backend.h"
#include "llama-context.h"
#include "llama-context-progress.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"
#include "llama-qwen4-device-t1.h"
#include "llama-qwen4-t1-transaction.h"
#include "llama-sampler.h"
#include "models/file-backed-rows.h"
#include "models/models.h"
#include "../ggml/src/ggml-webgpu-qwen4-device-storage.h"

#include <algorithm>
#include <memory>
#include <vector>

namespace {

ggml_webgpu_qwen4_embedding_source model_embedding_source(const llama_model & model) {
    using format = ggml_webgpu_qwen4_embedding_format;
    const auto * tensor = model.tok_embd;
    if (!tensor || !tensor->data || !tensor->buffer || tensor->view_src || tensor->view_offs ||
        tensor->ne[0] != model.hparams.n_embd || tensor->ne[1] != model.vocab.n_tokens() || tensor->ne[0] <= 0 ||
        tensor->ne[1] <= 0 || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
        !ggml_backend_buffer_is_host(tensor->buffer) ||
        ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return {};
    }
    const auto encoding = tensor->type == GGML_TYPE_Q4_K   ? format::q4_k
                          : tensor->type == GGML_TYPE_Q8_0 ? format::q8_0
                          : tensor->type == GGML_TYPE_BF16 ? format::bf16
                                                           : format::none;
    if (encoding == format::none || tensor->ne[0] % ggml_blck_size(tensor->type) != 0) {
        return {};
    }
    const size_t row_bytes = ggml_row_size(tensor->type, tensor->ne[0]);
    const uint64_t bytes = uint64_t(row_bytes) * uint64_t(tensor->ne[1]);
    if (!bytes || row_bytes % 4 || tensor->nb[0] != ggml_type_size(tensor->type) || tensor->nb[1] != row_bytes ||
        tensor->nb[2] != bytes || tensor->nb[3] != bytes || ggml_nbytes(tensor) != bytes) {
        return {};
    }
    // The source must be a direct immutable span of a model weights buffer.
    // It is only borrowed for the checked upload and never kept by the provider.
    const auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer));
    const auto data = reinterpret_cast<uintptr_t>(tensor->data);
    const auto extent = ggml_backend_buffer_get_size(tensor->buffer);
    if (!base || data < base || data - base > extent || bytes > extent - (data - base)) {
        return {};
    }
    return {encoding, static_cast<const uint8_t *>(tensor->data), bytes};
}

class webgpu_append final : public llama_qwen4_device_t1 {
  public:
    webgpu_append(ggml_backend_t backend, const ggml_webgpu_qwen4_device_storage_v1 & api,
                  const std::shared_ptr<ggml_webgpu_qwen4_device_storage> & storage,
                  const ggml_webgpu_qwen4_exact_v1 & selector_api, ggml_webgpu_qwen4_exact_result * selector,
                  const llama_context * context, const llama_memory_recurrent * recurrent, uint64_t generation,
                  uint64_t ticket, llama_pos position)
        : backend(backend), api(api), storage(storage), selector_api(selector_api), selector(selector),
          context(context), recurrent(recurrent), generation(generation), ticket(ticket), position(position) {
        api.logits_span(storage.get(), &output_span);
    }

    uint64_t device_epoch() const noexcept override {
        return api.device_epoch(storage.get());
    }

    llama_qwen4_device_logits_span logits_span() const noexcept override {
        return device_epoch()
                   ? llama_qwen4_device_logits_span{output_span.buffer, output_span.offset, output_span.bytes}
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
            completion_read_failed = true;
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

    bool failed_completion_read() const noexcept {
        return completion_read_failed;
    }

    bool rollback() noexcept override {
        if (!device_epoch())
            return false;
        if (!backed_up)
            return true;
        return suppressed ? api.retire_suppressed(storage.get(), backend) : api.restore(storage.get(), backend);
    }
    void accept() noexcept override {
        api.publish_logits(storage.get(), selector, generation);
        accepted_state_generation = recurrent->get_state_generation();
    }
    bool read_logits(float * dst, size_t count) noexcept override {
        return api.read_published(storage.get(), generation, dst, count);
    }
    bool matches_committed_state(const llama_memory_recurrent * current) const noexcept {
        return current && current == recurrent && accepted_state_generation == current->get_state_generation();
    }

    bool resume(const llama_memory_recurrent * current, uint64_t next_generation) {
        if (!matches_committed_state(current))
            return false;
        try {
            return api.resume_published(storage.get(), selector, context, generation, next_generation);
        } catch (const std::exception &) {
            return false;
        }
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
    const llama_memory_recurrent * recurrent;
    uint64_t generation;
    uint64_t ticket;
    llama_pos position;
    ggml_webgpu_qwen4_device_logits_span output_span{};
    uint64_t accepted_state_generation = 0;
    bool backed_up = false;
    bool captured = false;
    bool completion_read_failed = false;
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

void llama_context::initialize_qwen4_rows(bool defer) {
    if (!prepare_qwen4_gpu_append_storage()) {
        return;
    }
    if (defer && model.bicore_memory_policy() == LLAMA_BICORE_MEMORY_POLICY_PREFER_SPEED) {
        qwen4_rows_deferred = true;
        return;
    }
    prepare_qwen4_guarded_sampling();
}

int32_t llama_context::qwen4_prepare_rows_v1(const llama_sampler * sampler) {
    if (!qwen4_t1_reserved || !qwen4_t1_model_admitted || !compact_qsa_memory || !exact_output.append_storage ||
        !exact_output.api || !exact_output.state) {
        return LLAMA_BICORE_QWEN4_ROWS_UNAVAILABLE_V1;
    }
    if (qwen4_device_blocked) {
        return LLAMA_BICORE_QWEN4_ROWS_FAILED_V1;
    }
    if (exact_output.gpu_rows) {
        return LLAMA_BICORE_QWEN4_ROWS_READY_V1;
    }
    if (!qwen4_rows_deferred) {
        return LLAMA_BICORE_QWEN4_ROWS_UNAVAILABLE_V1;
    }
    if (!sampler) {
        return LLAMA_BICORE_QWEN4_ROWS_DEFERRED_V1;
    }
    if (!llama_sampler_is_plain_host_greedy(sampler) && !llama_sampler_can_use_qwen4_compact(sampler)) {
        return LLAMA_BICORE_QWEN4_ROWS_UNSUPPORTED_SAMPLER_V1;
    }
    // The new directory must not change an unconsumed or pending selection.
    if (qwen4_pending || exact_output.queued || exact_output.lazy || qwen4_published_device_logits ||
        qwen4_window_generation) {
        return LLAMA_BICORE_QWEN4_ROWS_BUSY_V1;
    }
    const auto aborted = [&] { return abort_callback && abort_callback(abort_callback_data); };
    if (aborted()) {
        return LLAMA_BICORE_QWEN4_ROWS_CANCELLED_V1;
    }
    try {
        synchronize();
        if (aborted()) {
            return LLAMA_BICORE_QWEN4_ROWS_CANCELLED_V1;
        }
        prepare_qwen4_guarded_sampling();
        if (aborted()) {
            qwen4_rows_deferred = !exact_output.gpu_rows;
            return LLAMA_BICORE_QWEN4_ROWS_CANCELLED_V1;
        }
        qwen4_rows_deferred = false;
        return exact_output.gpu_rows ? LLAMA_BICORE_QWEN4_ROWS_READY_V1 : LLAMA_BICORE_QWEN4_ROWS_UNAVAILABLE_V1;
    } catch (const std::exception &) {
        qwen4_rows_deferred = false;
        return LLAMA_BICORE_QWEN4_ROWS_FAILED_V1;
    }
}

bool llama_context::prepare_qwen4_gpu_rows() {
    if (exact_output.gpu_rows)
        return true;
    if (!exact_output.append_storage || exact_output.queued || qwen4_pending)
        return false;
    const auto & hp = model.hparams;
    const auto & qwen4 = static_cast<const llama_model_qwen4exp &>(model);
    const auto & reader = qwen4.file_backed_ple;
    if (!reader || !reader->source_valid() || reader->rows() > UINT32_MAX || hp.ple_ngram_size != 3 ||
        hp.ple_heads_per_ngram > 8 || hp.ple_n_heads != 2 * hp.ple_heads_per_ngram || hp.n_embd_inp() != hp.n_embd ||
        hp.f_embedding_scale || !model.hdmd.inv.empty() || !model.hdmd.rot.empty())
        return false;
    ggml_webgpu_qwen4_row_config config{
        hp.n_embd, hp.ple_head_dim, hp.ple_heads_per_ngram, hp.ple_eos_token_id, uint32_t(reader->rows()), {}, {}, {}};
    if (reader->can_capture_q5_0()) {
        config.ple_storage = ggml_webgpu_qwen4_ple_storage::q5_0_128;
    }
    std::copy_n(hp.ple_layer_multipliers.begin(), 3, config.multiplier);
    for (uint32_t i = 0; i < hp.ple_n_heads; ++i) {
        if (hp.ple_head_offsets[i] > UINT32_MAX || hp.ple_head_vocab_sizes[i] > UINT32_MAX)
            return false;
        config.offset[i] = uint32_t(hp.ple_head_offsets[i]);
        config.modulus[i] = uint32_t(hp.ple_head_vocab_sizes[i]);
    }
    const auto configure = [&](const std::shared_ptr<const ggml_webgpu_qwen4_resident_ple> & resident) {
        uint64_t embedding_bytes = 0;
        const bool configured = exact_output.api->configure_rows(exact_output.state, this, config, resident,
                                                                 abort_callback, abort_callback_data, embedding_bytes);
        if (configured)
            exact_output.resident_embedding = embedding_bytes != 0;
        return configured;
    };
    if (model.bicore_memory_policy() == LLAMA_BICORE_MEMORY_POLICY_PREFER_SPEED) {
        using storage = ggml_webgpu_qwen4_ple_storage;
        using setup = ggml_webgpu_qwen4_ple_setup;
        const auto resident = std::atomic_load(&qwen4.bicore_resident_ple);
        if (resident) {
            exact_output.gpu_rows = configure(resident);
            if (exact_output.gpu_rows)
                return true;
            // Rebinding shared weights can suspend. Publishing a file-backed
            // directory on cancellation would prevent a retry on this context.
            if (abort_callback && abort_callback(abort_callback_data))
                return false;
        } else if (!qwen4.bicore_resident_ple_attempted.exchange(true)) {
            static_assert(GGML_WEBGPU_QWEN4_PLE_IQ4_NL_ROW_BYTES == lcb_file_backed_rows::iq4_nl_row_bytes);
            const auto packed = reader->can_capture_q5_0()    ? storage::q5_0_128
                                : reader->can_upload_q8_0()   ? storage::q8_0_128
                                : reader->can_upload_iq4_nl() ? storage::iq4_nl_128
                                                              : storage::f32;
            ggml_webgpu_qwen4_ple_source source{
                reader.get(),
                +[](void * user, uint32_t first, void * destination, size_t bytes) {
                    const auto & rows = *static_cast<const lcb_file_backed_rows *>(user);
                    return rows.read_packed_rows(first, destination, bytes);
                },
                abort_callback,
                abort_callback_data,
                packed == storage::f32 ? ggml_webgpu_qwen4_embedding_source{} : model_embedding_source(model),
            };
            if (bicore_context_progress::observer) {
                source.progress = [](uint64_t completed, uint64_t total) {
                    bicore_context_progress::report(BICORE_LLAMA_CONTEXT_QWEN4_UPLOAD_V1, completed, total);
                };
            }
            setup status;
            for (;;) {
                auto upload = exact_output.api->upload_ple(exact_output.state, this, config, packed, source);
                if (upload.status != setup::cancelled && upload.resource && reader->source_valid() &&
                    configure(upload.resource)) {
                    std::atomic_store(&qwen4.bicore_resident_ple, std::move(upload.resource));
                    model.record_bicore_ple_placement(LLAMA_BICORE_PLE_PLACEMENT_GPU_RESIDENT,
                                                      LLAMA_BICORE_MEMORY_PLACEMENT_REASON_NONE, upload.bytes,
                                                      upload.embedding_bytes);
                    exact_output.gpu_rows = true;
                    return true;
                }
                if (upload.status == setup::cancelled || (abort_callback && abort_callback(abort_callback_data))) {
                    // Checked pipeline creation can suspend after upload completes.
                    qwen4.bicore_resident_ple_attempted.store(false);
                    return false;
                }
                status = upload.status;
                if (!source.embedding.bytes || !reader->source_valid())
                    break;
                // The larger upload failed or could not be configured; drop
                // it before trying the original placement without embeddings.
                source.embedding = {};
            }
            uint32_t reason = LLAMA_BICORE_MEMORY_PLACEMENT_REASON_ALLOCATION_FAILURE;
            if (status == setup::unsupported)
                reason = LLAMA_BICORE_MEMORY_PLACEMENT_REASON_UNSUPPORTED;
            if (status == setup::device_limits)
                reason = LLAMA_BICORE_MEMORY_PLACEMENT_REASON_DEVICE_LIMITS;
            model.record_bicore_ple_placement(LLAMA_BICORE_PLE_PLACEMENT_FILE_BACKED, reason, 0);
        }
    }
    exact_output.gpu_rows = configure({});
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
    if (exact_output.resident_embedding)
        return;
    const auto & keys = result.qwen4_ple_keys;
    const size_t width = model.hparams.ple_head_dim;
    auto * embedding = result.t_inp_embd;
    if (token < 0 || !embedding || !result.qwen4_ple_refill || keys.empty() || keys.size() > 16)
        return;
    const auto * values = result.qwen4_ple_refill->f32;
    const auto * packed = result.qwen4_ple_refill->packed;
    constexpr auto packed_bytes = GGML_WEBGPU_QWEN4_PLE_Q5_0_ROW_BYTES;
    static_assert(packed_bytes == lcb_file_backed_rows::q5_0_row_bytes);
    if (packed ? (values || packed->size() != keys.size() * packed_bytes)
               : (!values || values->size() != keys.size() * width))
        return;
    std::array<ggml_webgpu_qwen4_row_refill, 16> rows;
    for (size_t i = 0; i < keys.size(); ++i) {
        rows[i] = packed ? ggml_webgpu_qwen4_row_refill{true,
                                                        uint32_t(keys[i]),
                                                        nullptr,
                                                        0,
                                                        packed->data() + i * packed_bytes,
                                                        packed_bytes}
                         : ggml_webgpu_qwen4_row_refill{true, uint32_t(keys[i]), values->data() + i * width, width};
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
    if (qwen4_pending || qwen4_device_blocked)
        return receipt.status = status::failed;
    if (!exact_output.queued && !qwen4_published_device_logits)
        return receipt.status = status::failed;

    const webgpu_append * rearmed_output = nullptr;
    llama_qwen4_device_logits_span rearmed_span{};
    uint64_t rearmed_epoch = 0;
    const auto fallback = [&](status reason = status::miss, llama_token observed = LLAMA_TOKEN_NULL,
                              bool failed_completion_read = false) {
        if (!ticket && !exact_output.queued && qwen4_published_device_logits) {
            receipt.token = reason == status::aborted ? LLAMA_TOKEN_NULL : qwen4_published_device_token;
            return receipt.status = reason;
        }
        const bool retired = !ticket || finish_qwen4_t1(ticket, LLAMA_TOKEN_NULL, false);
        ticket = 0;
        auto token = observed;
        if (retired && token == LLAMA_TOKEN_NULL) {
            try {
                token = qwen4_collect_queued_selection();
            } catch (const std::exception &) {
                token = LLAMA_TOKEN_NULL;
            }
        }
        exact_output.queued = false;
        if (!retired || (rearmed_output && (qwen4_published_device_logits.get() != rearmed_output || !rearmed_epoch ||
                                            rearmed_output->device_epoch() != rearmed_epoch))) {
            qwen4_device_blocked = true;
            return receipt.status = status::failed;
        }
        if (token == LLAMA_TOKEN_NULL) {
            // When continuing from a committed row, its logits and sampler
            // result predate this selector. A failed read cannot revoke that
            // publication once every speculative write has been restored.
            const auto * hybrid = dynamic_cast<const llama_memory_hybrid_idx *>(memory.get());
            if (!failed_completion_read || !rearmed_output || !hybrid || rearmed_epoch != qwen4_device_epoch ||
                memory->seq_pos_max(0) != position - 1 ||
                !rearmed_output->matches_committed_state(hybrid->get_mem_recr())) {
                qwen4_device_blocked = true;
                return receipt.status = status::failed;
            }
            const auto current = rearmed_output->logits_span();
            if (!current.buffer || current.buffer != rearmed_span.buffer || current.offset != rearmed_span.offset ||
                current.size != rearmed_span.size) {
                qwen4_device_blocked = true;
                return receipt.status = status::failed;
            }
            token = qwen4_published_device_token;
        }
        exact_output.lazy = !qwen4_published_device_logits;
        exact_output.token = token;
        receipt.token = reason == status::aborted ? LLAMA_TOKEN_NULL : token;
        return receipt.status = reason;
    };
    const auto & hp = model.hparams;
    if (!exact_output.append_storage || !qwen4_t1_model_admitted || hp.ple_ngram_size != 3 || !hp.ple_n_heads ||
        model.per_layer_tok_embd || hp.n_embd_inp() != hp.n_embd || hp.f_embedding_scale || !model.hdmd.inv.empty() ||
        !model.hdmd.rot.empty() || !cparams.causal_attn || !cparams.offload_kqv || cparams.cb_eval ||
        cparams.embeddings_layer_inp_dev) {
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
    const auto * owner_memory = dynamic_cast<const llama_memory_hybrid_idx *>(memory.get());
    if (!owner_memory)
        return fallback();
    const auto * recurrent = owner_memory->get_mem_recr();
    // Rearm only after admission checks. The published adapter retains its
    // immutable row while the selector consumes it and the next row is written.
    if (!exact_output.queued) {
        auto * published = dynamic_cast<webgpu_append *>(qwen4_published_device_logits.get());
        if (!published || sched_need_reserve || !loras->empty() || !sampling.samplers.empty() || cparams.training ||
            position <= 0 || memory->seq_pos_max(0) != position - 1 || exact_output.generation == UINT64_MAX ||
            !published->resume(recurrent, exact_output.generation + 1)) {
            return receipt.status = status::miss;
        }
        rearmed_output = published;
        rearmed_span = published->logits_span();
        rearmed_epoch = published->device_epoch();
        ++exact_output.generation;
        exact_output.queued = true;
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
                                                       this, recurrent, exact_output.generation, ticket, position);
        auto * append = adapter.get();
        if (!attach_qwen4_t1_device(ticket, exact_output.generation, std::move(adapter)))
            return fallback();
        if (!append->backup(*owner_memory, *owner))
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
            return fallback(status::miss, append->first_token(), append->failed_completion_read());
        if (outcome == status::miss && !cached && !exact_output.resident_embedding &&
            receipt.token != LLAMA_TOKEN_NULL) {
            exact_output.refresh_embedding = receipt.token;
        }
        exact_output.queued = false;
        exact_output.lazy = !qwen4_published_device_logits;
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
