#include "llama-graph.h"
#include "support/check.hpp"

#include <array>

int main() {
    std::array<llama_token, 4> tokens{1, 2, 3, 4};
    std::array<int32_t, 4> scope{1, 1, 1, 1};
    llm_graph_params verifier{};
    verifier.cparams.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    verifier.cparams.causal_attn = verifier.cparams.offload_kqv = true;
    verifier.cparams.n_outputs_max = 4;
    verifier.cparams.n_rs_seq = 3;
    verifier.ubatch.token = tokens.data();
    verifier.ubatch.n_tokens = verifier.ubatch.n_seq_tokens = 4;
    verifier.ubatch.n_seqs = verifier.ubatch.n_seqs_unq = 1;
    verifier.n_outputs = 4;

    BICORE_CHECK(llm_is_qwen4_short_projection_batch(verifier.cparams, verifier.ubatch, verifier.n_outputs));
    BICORE_CHECK(verifier.allow_reuse(verifier));
    for (const auto field : {&llama_ubatch::span, &llama_ubatch::attn_scope}) {
        auto scoped = verifier;
        scoped.ubatch.*field = scope.data();
        BICORE_CHECK(!llm_is_qwen4_short_projection_batch(scoped.cparams, scoped.ubatch, scoped.n_outputs));
        BICORE_CHECK(!verifier.allow_reuse(scoped) && !scoped.allow_reuse(verifier));
        BICORE_CHECK(scoped.allow_reuse(scoped));
    }

    auto ordinary = verifier;
    ordinary.cparams.n_rs_seq = 0;
    auto scoped = ordinary;
    scoped.ubatch.attn_scope = scope.data();
    BICORE_CHECK(ordinary.allow_reuse(scoped) && scoped.allow_reuse(ordinary));
}
