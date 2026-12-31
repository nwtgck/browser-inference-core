// Reuse the complete upstream fixture producer and model loader.
#define main inkling_unused_architecture_test_main
#include "test-llama-archs.cpp"
#undef main

#include "models/models.h"

#include <iostream>
#include <sstream>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Exercise the model's graph construction without allocating its weights or forcing a CPU backend to reject OUT_PROD.
struct MixGraph : llama_model_inkling2::graph {
    explicit MixGraph(const llm_graph_params & params) : graph(params, no_build{}) {}
    using graph::build_mix_state;
    using graph::build_output;
    using graph::mix;
};

enum class MixRoute { outer_product, upstream, scores_first };

void check_mix(MixRoute route, int width, int depth, int queries, int tokens, int batch = 0,
               ggml_type type = GGML_TYPE_F32) {
    llama_model_inkling2 model(llama_model_default_params());
    model.hparams.n_layer_all = 1;
    model.hparams.n_embd = width;
    llm_graph_result result(64);
    llm_graph_params params{};
    params.model = &model;
    params.res = &result;
    params.cparams.act_type = type;
    // A successful F32 placement probe must not admit BF16 states to OUT_PROD.
    params.cparams.fused_out_prod = route == MixRoute::outer_product || type == GGML_TYPE_BF16;
    params.ubatch.n_tokens = batch ? batch : tokens;
    MixGraph graph(params);
    auto * ctx = result.get_ctx();
    const auto bank = graph.build_mix_state(ggml_new_tensor_3d(ctx, type, width, depth, tokens));
    auto * query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, queries);
    const int layer = batch ? -1 : 0;
    auto * output = graph.mix(bank, query, layer);
    require(output->type == type, "mix restores the activation type after scoring");
    require(ggml_is_contiguous(output) && output->ne[0] == width && output->ne[1] == queries && output->ne[2] == tokens,
            "mix returns packed query rows");
    auto * row = graph.mix_query(output, queries - 1);
    const size_t row_bytes = ggml_row_size(type, width);
    require(row->ne[0] == width && row->ne[1] == tokens && row->view_offs == (queries - 1) * row_bytes &&
                (tokens == 1 || row->nb[1] == queries * row_bytes),
            "mix query uses the selected row and token stride");

    const auto & probes = result.get_fused_nodes();
    if (route == MixRoute::outer_product) {
        require(!bank.transposed && output->op == GGML_OP_OUT_PROD, "supported outer product avoids the transpose");
        require(probes.size() == 1 && probes[0].tensor == output && probes[0].il == layer &&
                    probes[0].op == LLM_FUSED_OP_OUT_PROD,
                "outer product remains visible to the placement probe");
        return;
    }
    require(probes.empty(), "fallback does not probe an outer product");
    if (route == MixRoute::upstream) {
        require(output->op == GGML_OP_MUL_MAT && output->src[0] == bank.transposed &&
                    output->src[1]->op == GGML_OP_SOFT_MAX,
                "ordinary mix keeps the upstream operands");
        require(output->src[1]->src[0]->type == GGML_TYPE_F32, "softmax reads F32 scores");
        return;
    }
    if (queries == 1) {
        require(output->op == GGML_OP_RESHAPE, "single query uses a view");
    } else {
        require(output->op == GGML_OP_CONT && output->src[0]->op == GGML_OP_TRANSPOSE, "pack multiple query rows");
        output = output->src[0];
    }
    auto * blend = output->src[0];
    require(blend->op == GGML_OP_MUL_MAT && blend->src[0]->op == GGML_OP_SOFT_MAX && blend->src[1] == bank.transposed,
            "selected mix exposes the transposed states as the second blend operand");
}

void check_mix_routes() {
    check_mix(MixRoute::outer_product, 2304, 3, 1, 1);
    check_mix(MixRoute::outer_product, 2304, 5, 4, 128);
    check_mix(MixRoute::upstream, 2304, 5, 4, 128, 0, GGML_TYPE_BF16);
    for (int queries : {1, 3, 4}) {
        check_mix(MixRoute::scores_first, 2304, 2, queries, 1);
        check_mix(MixRoute::scores_first, 2304, 3, queries, 19);
        check_mix(MixRoute::scores_first, 2304, 5, queries, 128);
        check_mix(MixRoute::upstream, 2304, 3, queries, 129);
    }
    check_mix(MixRoute::scores_first, 2304, 4, 1, 1, 129); // one selected output from a longer batch
    check_mix(MixRoute::upstream, 2304, 3, 2, 1);
    check_mix(MixRoute::upstream, 2304, 3, 5, 1);
    check_mix(MixRoute::upstream, 2048, 3, 1, 1);
    check_mix(MixRoute::upstream, 2304, 1, 1, 1);
    check_mix(MixRoute::upstream, 2304, 6, 1, 1);
}

void check_output_rows(const llama_model * model, ggml_type type, uint32_t outputs) {
    const llama_adapter_loras loras;
    llm_graph_result result(64);
    llm_graph_params params{};
    params.model = model;
    params.res = &result;
    params.loras = &loras;
    params.cparams.act_type = type;
    params.ubatch.n_tokens = 16;
    params.n_outputs = outputs;
    MixGraph graph(params);
    auto state = [&] {
        return ggml_new_tensor_2d(result.get_ctx(), type, model->hparams.n_embd, params.ubatch.n_tokens);
    };
    graph.build_output(state(), {state()});
    auto * features = result.get_layer_inp(model->hparams.n_layer());
    if (type == GGML_TYPE_BF16) {
        require(features && features->type == GGML_TYPE_F32 && features->ne[1] == params.ubatch.n_tokens,
                "BF16 states retain the full final F32 mix");
        require(result.get_embd() && result.get_embd()->op == GGML_OP_GET_ROWS && result.get_embd()->src[0] == features,
                "select BF16 output rows after normalization");
    } else {
        require(!features, "sparse F32 outputs avoid the full final mix");
        if (!outputs) {
            require(!result.get_logits(), "empty F32 outputs skip the head");
            return;
        }
    }
    require(result.get_logits() && result.get_logits()->ne[1] == outputs, "head projects the requested rows");
}

template <typename T> void record(std::ostream & output, const T * data, size_t count) {
    const uint64_t bytes = count * sizeof(T);
    output.write(reinterpret_cast<const char *>(&bytes), sizeof(bytes));
    if (bytes) {
        output.write(reinterpret_cast<const char *>(data), bytes);
    }
    require(bool(output), "write model output record");
}

std::vector<uint8_t> sequence_state(llama_context * context, llama_seq_id sequence) {
    std::vector<uint8_t> state(llama_state_seq_get_size(context, sequence));
    require(llama_state_seq_get_data(context, state.data(), state.size(), sequence) == state.size(),
            "save sequence state");
    return state;
}

void restore(llama_context * context, llama_seq_id sequence, const std::vector<uint8_t> & state) {
    require(llama_state_seq_set_data(context, state.data(), state.size(), sequence) == state.size(),
            "restore sequence state");
}

void evaluate(llama_model * model, llama_context * context, std::ostream & output, int tokens, int start,
              const std::vector<int> & selected, int sequences, bool layer_features) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(context));
    require(bool(batch), "create model batch");
    const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int i = 0; i < tokens; ++i) {
        const llama_seq_id sequence = i % sequences;
        const int row = llama_batch_ext_add_token(batch.get(), sequence, (start + i * 17 + 3) % vocabulary);
        require(row >= 0, "add input token");
        const llama_pos position = start + i / sequences;
        require(llama_batch_ext_set_pos(batch.get(), row, &position), "set input position");
        const bool emit = std::find(selected.begin(), selected.end(), i) != selected.end();
        require(llama_batch_ext_set_output_logits(batch.get(), row, emit), "select model output");
    }
    require(llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "evaluate authored model");
    for (int row : selected) {
        const float * logits = llama_get_logits_ith(context, row);
        require(logits != nullptr, "retrieve selected logits");
        for (int i = 0; i < vocabulary; ++i) {
            require(std::isfinite(logits[i]), "finite model logits");
        }
        record(output, logits, vocabulary);
    }
    if (layer_features) {
        const float * features = llama_get_embeddings_layer_inp(context, model->hparams.n_layer());
        require(features != nullptr, "retrieve final-layer features");
        record(output, features, size_t(llama_model_n_embd(model)) * tokens);
    }
}

bool observe(ggml_tensor *, bool, void *) {
    return true;
}

std::string run(llama_model * model, bool observer) {
    auto parameters = llama_context_default_params();
    parameters.n_ctx = 256;
    parameters.n_batch = 128;
    parameters.n_ubatch = 64;
    parameters.n_seq_max = 2;
    parameters.n_threads = parameters.n_threads_batch = 1;
    parameters.no_perf = true;
    parameters.cb_eval = observer ? observe : nullptr;
    llama_context_ptr context(llama_init_from_model(model, parameters));
    require(bool(context), "create authored model context");
    std::ostringstream output(std::ios::binary);

    evaluate(model, context.get(), output, 17, 0, {16}, 1, false);
    evaluate(model, context.get(), output, 1, 17, {0}, 1, false);
    evaluate(model, context.get(), output, 7, 18, {1, 6}, 1, false);
    const auto saved = sequence_state(context.get(), 0);
    record(output, saved.data(), saved.size());
    evaluate(model, context.get(), output, 9, 25, {0, 1, 2, 3, 4, 5, 6, 7, 8}, 1, false);
    restore(context.get(), 0, saved);
    evaluate(model, context.get(), output, 9, 25, {0, 3, 8}, 1, false);
    evaluate(model, context.get(), output, 3, 34, {}, 1, false);
    llama_set_embeddings_layer_inp(context.get(), model->hparams.n_layer(), true);
    evaluate(model, context.get(), output, 5, 37, {4}, 1, true);
    llama_set_embeddings_layer_inp(context.get(), model->hparams.n_layer(), false);
    evaluate(model, context.get(), output, 2, 42, {0, 1}, 1, false);
    const auto final_single = sequence_state(context.get(), 0);
    record(output, final_single.data(), final_single.size());

    llama_memory_clear(llama_get_memory(context.get()), true);
    evaluate(model, context.get(), output, 10, 0, {7, 9}, 2, false);
    const auto first = sequence_state(context.get(), 0);
    const auto second = sequence_state(context.get(), 1);
    record(output, first.data(), first.size());
    record(output, second.data(), second.size());
    evaluate(model, context.get(), output, 4, 5, {1, 3}, 2, false);
    restore(context.get(), 0, first);
    restore(context.get(), 1, second);
    evaluate(model, context.get(), output, 4, 5, {1, 3}, 2, false);

    llama_memory_clear(llama_get_memory(context.get()), true);
    evaluate(model, context.get(), output, 97, 0, {0, 63, 64, 96}, 1, false);
    const auto split = sequence_state(context.get(), 0);
    record(output, split.data(), split.size());

    // With a microbatch of 64, these output masks exercise both orders of an
    // output-free microbatch and a microbatch with a single requested logit.
    for (const int selected : {96, 0}) {
        llama_memory_clear(llama_get_memory(context.get()), true);
        evaluate(model, context.get(), output, 97, 0, {selected}, 1, false);
        require(sequence_state(context.get(), 0) == split,
                "mixed empty and nonempty microbatches preserve sequence state");
    }

    evaluate(model, context.get(), output, 7, 97, {0, 3, 6}, 1, false);
    const auto appended = sequence_state(context.get(), 0);
    restore(context.get(), 0, split);
    evaluate(model, context.get(), output, 7, 97, {1, 2, 5}, 1, false);
    require(sequence_state(context.get(), 0) == appended, "output selection preserves appended sequence state");
    record(output, appended.data(), appended.size());
    return output.str();
}

} // namespace

int main() {
    try {
        llama_backend_init();
        check_mix_routes();
        init_normal_pool(1234, 0.02f);
        auto * device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        require(device != nullptr, "CPU backend is registered");
        for (auto arch : {LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP}) {
            auto metadata = get_gguf_ctx(arch, true, 8);
            kv_writer writer(arch, metadata.get());
            writer.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE, uint32_t(2));
            if (arch == LLM_ARCH_INKLING2_LOOP) {
                writer.add_kv(LLM_KV_LOOP_START, uint32_t(2));
                writer.add_kv(LLM_KV_LOOP_END, uint32_t(6));
                writer.add_kv(LLM_KV_LOOP_COUNT, uint32_t(3));
            }
            auto model = get_model(metadata.get(), nullptr, 1234, 0.02f, {device});
            for (auto outputs : {0u, 1u}) {
                check_output_rows(model.get(), GGML_TYPE_F32, outputs);
                check_output_rows(model.get(), GGML_TYPE_BF16, outputs);
            }
            const auto ordinary = run(model.get(), false);
            const auto observed = run(model.get(), true);
            require(ordinary == observed, "model outputs, final features and sequence state match observer fallback");
            std::cout
                << llama_arch_name(arch)
                << ": prefill, decode, append, sparse/all/zero outputs, final features, two sequences and state restore match\n";
        }
        std::cout.flush();
        require(bool(std::cout), "flush model report");
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
