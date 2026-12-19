#include "metadata.h"

#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache-iswa.h"
#include "src/llama-memory-hybrid-idx.h"
#include "src/llama-model.h"
#include <algorithm>
#include <typeinfo>

int32_t bicore_llama_sequence_removal_v1(const llama_context * context) {
    if (!context) {
        return LLAMA_BICORE_REMOVAL_UNKNOWN_V1;
    }
    const auto & params = context->get_cparams();
    const auto & model = context->get_model();
    const auto * memory = context->get_memory();
    if (!memory || params.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || params.ctx_other || params.ctx_state_src ||
        params.n_seq_max != 1 || params.n_ctx_seq < 2 || params.n_batch < 2 || params.n_ubatch < 2 ||
        params.n_rs_seq != 0 || params.training || params.embeddings || !params.causal_attn || model.no_alloc() ||
        llama_model_has_encoder(&model) || !llama_model_has_decoder(&model) || llama_model_is_diffusion(&model)) {
        return LLAMA_BICORE_REMOVAL_UNKNOWN_V1;
    }

    // The pinned KV implementation always accepts suffix removal. ISWA delegates
    // to two such caches. Derived caches can impose their own restrictions.
    const auto & type = typeid(*memory);
    if (type == typeid(llama_kv_cache) || type == typeid(llama_kv_cache_iswa)) {
        if (memory->seq_pos_min(0) == -1 && memory->seq_pos_max(0) == -1) {
            return LLAMA_BICORE_REMOVAL_PARTIAL_V1;
        }
    } else if (type == typeid(llama_memory_hybrid) || type == typeid(llama_memory_hybrid_idx)) {
        // Both attempt recurrent removal first. With no rollback snapshots, a
        // non-empty recurrent module rejects truncating a populated tail. An
        // all-filtered module instead allows a position-only edit.
        const auto * hybrid = static_cast<const llama_memory_hybrid *>(memory);
        const auto * recurrent = hybrid->get_mem_recr();
        if (recurrent && typeid(*recurrent) == typeid(llama_memory_recurrent) && recurrent->n_rs_seq == 0 &&
            recurrent->used == 0 && memory->seq_pos_min(0) == -1 && memory->seq_pos_max(0) == -1 &&
            std::any_of(recurrent->s_l.begin(), recurrent->s_l.end(),
                        [](const ggml_tensor * state) { return state && state->buffer; })) {
            return LLAMA_BICORE_REMOVAL_FULL_ONLY_V1;
        }
    }
    return LLAMA_BICORE_REMOVAL_UNKNOWN_V1;
}
