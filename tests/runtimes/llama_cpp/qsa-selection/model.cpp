// Two separately built executables run the same saved fixture. Do not compare
// two modes that accidentally share the same compiled optimization.
#define main lcb_unused_architecture_test_main
#include "test-llama-archs.cpp"
#undef main
#include "llama-context.h"
#include "llama-ext.h"
#include "llama-memory-hybrid-idx.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <chrono>

static void require(bool ok, const char * message) {
    if (!ok)
        throw std::runtime_error(message);
}

static void generate(const std::string & path, ggml_type quant) {
    init_normal_pool(913, 0.02f);
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    kv_writer ms(LLM_ARCH_QWEN4EXP, metadata.get());
    ms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(1024));
    ms.add_kv(LLM_KV_BLOCK_COUNT, uint32_t(4)); // two attention layers, not just one
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(4, 4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(4));
    // 64 selected pools. Upstream pads to 64 then 128 as the real count grows,
    // so a small fixture exercises both branches and a live threshold crossing.
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, uint32_t(256));
    {
        auto fixture = get_model_and_ctx(metadata.get(), nullptr, 913, 0.02f, {});
        llama_model_save_to_file(fixture.first.get(), path.c_str());
    }
    ggml_context * raw = nullptr;
    gguf_context_ptr input(gguf_init_from_file(path.c_str(), {false, &raw}));
    ggml_context_ptr data(raw);
    require(bool(input) && bool(data), "read synthetic model");
    gguf_context_ptr output(gguf_init_empty());
    gguf_set_kv(output.get(), input.get());
    std::vector<std::vector<uint64_t>> storage;
    size_t quantized_count = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(input.get()); ++i) {
        const char * name = gguf_get_tensor_name(input.get(), i);
        const auto * tensor = ggml_get_tensor(data.get(), name);
        require(tensor && tensor->data, "tensor data");
        gguf_add_tensor(output.get(), tensor);
        const bool ple = std::strcmp(name, "per_layer_token_embd.weight") == 0;
        const bool matrix = tensor->ne[1] > 1 && tensor->ne[0] % 256 == 0 && std::strstr(name, "norm") == nullptr;
        // The upstream synthetic generator writes F32 matrices. F16 must be
        // converted too; otherwise that fixture only has a misleading label.
        if (!ple && !matrix)
            continue;
        const auto type = ple ? GGML_TYPE_IQ4_NL : quant;
        std::vector<float> floats(ggml_nelements(tensor));
        if (tensor->type == GGML_TYPE_F32)
            std::memcpy(floats.data(), tensor->data, floats.size() * sizeof(float));
        else
            ggml_get_type_traits(tensor->type)->to_float(tensor->data, floats.data(), floats.size());
        const auto bytes = ggml_row_size(type, tensor->ne[0]) * (floats.size() / tensor->ne[0]);
        storage.emplace_back((bytes + 7) / 8);
        ggml_get_type_traits(type)->from_float_ref(floats.data(), storage.back().data(), floats.size());
        gguf_set_tensor_type(output.get(), name, type);
        gguf_set_tensor_data(output.get(), name, storage.back().data());
        if (!ple)
            ++quantized_count;
    }
    require(quantized_count > 10, "requested matrix type coverage, including F16");
    require(gguf_write_to_file(output.get(), path.c_str(), false), "save quantized fixture");
    // Verify the persisted metadata, not just which conversion branch ran.
    gguf_context_ptr saved(gguf_init_from_file(path.c_str(), {true, nullptr}));
    require(bool(saved), "reopen saved fixture metadata");
    size_t saved_count = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(saved.get()); ++i) {
        if (gguf_get_tensor_type(saved.get(), i) == quant)
            ++saved_count;
    }
    require(saved_count == quantized_count, "saved fixture matrix type coverage");
    std::cout << "fixture=" << ggml_type_name(quant) << " quantized_matrices=" << quantized_count
              << " verified_saved_type_count=" << saved_count << '\n';
}

struct capture {
    std::map<std::string, size_t> ops;
    std::map<int64_t, size_t> pools;
    size_t top_k_selections = 0;
    size_t query_projections = 0;
    size_t raw_key_projections = 0;
    size_t selection_masks = 0;
    size_t fused_masks = 0;
    size_t host_masks = 0;
    size_t row_lists = 0;
    size_t grouped_lists = 0;
    ggml_type mask_type = GGML_TYPE_F32;
    bool invalid_mask_type = false;
    static bool callback(ggml_tensor * t, bool ask, void * opaque) {
        if (!ask)
            return true;
        auto & self = *static_cast<capture *>(opaque);
        self.ops[ggml_op_name(t->op)]++;
        if (t->op == GGML_OP_TOP_K && std::strncmp(t->name, "indexer_top_k-", 14) == 0)
            ++self.top_k_selections;
        if (t->op == GGML_OP_LIGHTNING_INDEXER)
            self.pools[t->ne[0]]++;
        if (std::strncmp(t->name, "indexer_q-", 10) == 0)
            ++self.query_projections;
        // The compact cache's reshape and view inherit the projection name.
        if (t->op == GGML_OP_MUL_MAT && std::strncmp(t->name, "indexer_k_raw-", 14) == 0)
            ++self.raw_key_projections;
        // The final selection is CONT or TOP_K_MASK. build_attn_qsa now
        // reshapes it into per-stream views, so observe the computed selection
        // rather than counting those aliases as separate mask executions.
        if (std::strncmp(t->name, "indexer_sel-", 12) == 0 && (t->op == GGML_OP_CONT || t->op == GGML_OP_TOP_K_MASK)) {
            ++self.selection_masks;
            if (t->op == GGML_OP_TOP_K_MASK)
                ++self.fused_masks;
            if (t->type != self.mask_type)
                self.invalid_mask_type = true;
        }
        const auto * mask = t->op == GGML_OP_FLASH_ATTN_EXT ? t->src[3]
                            : t->op == GGML_OP_SOFT_MAX     ? t->src[1]
                                                            : nullptr;
        if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[5]) {
            const auto * rows = t->src[5];
            require(mask && mask->type == GGML_TYPE_F16 && rows->type == GGML_TYPE_I32 && mask->ne[0] == rows->ne[0] &&
                        mask->ne[3] == rows->ne[1],
                    "invalid QSA row-list mask");
            ++self.row_lists;
            if (mask->ne[1] > 1)
                ++self.grouped_lists;
        }
        if (mask && std::strcmp(mask->name, "qsa_host_selection") == 0) {
            require(mask->op == GGML_OP_NONE && (mask->flags & GGML_TENSOR_FLAG_INPUT),
                    "selection is not a host input");
            require(mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == 1, "host selection is not single-token");
            ++self.host_masks;
            if (mask->type != self.mask_type)
                self.invalid_mask_type = true;
        }
        return false; // metadata only; never request a node's completion
    }
    void record(std::ostream & out, const std::string & phase) {
        require(!invalid_mask_type, "trace used an unexpected selection mask type");
        require(row_lists == 0, "dense mask trace used row-list attention");
        out << phase << ',' << ops["LIGHTNING_INDEXER"] << ',' << top_k_selections << ',' << query_projections << ','
            << raw_key_projections << ',' << selection_masks << ',' << fused_masks << ',' << pools[64] << ','
            << pools[128] << ',' << host_masks << '\n';
        ops.clear();
        pools.clear();
        top_k_selections = query_projections = raw_key_projections = selection_masks = fused_masks = host_masks = 0;
    }
};

static void select_dense_mask_for_test(llama_context * context, bool unfused_mask) {
    // Test-only access to the pinned native context, before its first decode.
    // The object is non-const; no public/runtime switch or vendor edit is added.
    // Initial reserve graphs are not inference graphs, and alloc_graph resizes
    // the scheduler when the first unfused graph is built. Keep graph reuse on.
    auto & params = const_cast<llama_cparams &>(context->get_cparams());
    // Row lists take precedence over both dense mask paths on a unified cache.
    params.fused_kv_rows = false;
    params.auto_fkvr = false;
    if (unfused_mask) {
        params.fused_top_k_mask = false;
        params.auto_ftkm = false;
    }
}

// Use the same tensor transfer as mtmd. The positions and sequence alone
// qualify for a compact append, but the second entry is an embedding.
static int32_t decode_mixed_tensor(llama_context * ctx, llama_pos pos) {
    const int32_t width = llama_model_n_embd_inp(llama_get_model(ctx));
    ggml_context_ptr data(ggml_init({ggml_tensor_overhead() + ggml_row_size(GGML_TYPE_F32, width), nullptr, false}));
    require(bool(data), "allocate QSA embedding");
    auto * row = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, width, 1);
    ggml_set_zero(row);
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    const llama_pos next[] = {pos + 1, pos + 1, pos + 1, 0};
    require(llama_batch_ext_add_token(batch.get(), 0, 7) == 0 && llama_batch_ext_set_pos(batch.get(), 0, &pos),
            "append QSA text token");
    require(llama_batch_ext_add_embd_tensor(batch.get(), 0, row, 0, 1) == 1 &&
                llama_batch_ext_set_pos(batch.get(), 1, next) &&
                llama_batch_ext_set_output_logits(batch.get(), 1, true),
            "append QSA tensor embedding");
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
}

static void check_compact_state(llama_model * model, llama_context * regular, llama_context_params params,
                                bool expect_host_mask) {
    // Observe only the compact context here. Keep these checks out of the dense trace's node census.
    capture seen;
    params.cb_eval_user_data = &seen;
    params.qsa_compact_pool = true;
    llama_context_ptr compact(llama_init_from_model(model, params));
    require(bool(compact), "create compact QSA context");
    const bool dense = !regular->get_cparams().fused_kv_rows;
    if (dense)
        select_dense_mask_for_test(compact.get(), !regular->get_cparams().fused_top_k_mask);
    const auto * regular_mem = dynamic_cast<const llama_memory_hybrid_idx *>(llama_get_memory(regular));
    const auto * compact_mem = dynamic_cast<const llama_memory_hybrid_idx *>(llama_get_memory(compact.get()));
    require(regular_mem && !regular_mem->has_compact_pool(), "regular QSA cache");
    require(compact_mem && compact_mem->has_compact_pool(), "compact QSA cache");
    require(llama_state_seq_compat_id(regular) == llama_state_seq_compat_id(compact.get()), "QSA state compatibility");

    auto append = [](llama_context * ctx, int from, int to) {
        common_batch batch(ctx);
        for (int pos = from; pos < to; ++pos)
            batch.add(1 + (pos * 37 + 13) % 127, pos, 0, pos == to - 1);
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode QSA state fixture");
    };
    // Dense masks cross from 64 padded candidates to 128 when pool 64 completes (one slot is reserved).
    // Start one pool earlier to update compact keys during the bypass. Row lists retain the pool 65 restore.
    constexpr int end = 65 * 4;
    const int prefix = dense ? 63 * 4 - 1 : end - 1;
    const int batch_size = llama_n_batch(regular);
    llama_memory_clear(llama_get_memory(regular), true);
    for (int start = 0; start < prefix; start += batch_size)
        append(regular, start, std::min(start + batch_size, prefix));

    auto restore = [](llama_context * source, llama_context * target) {
        std::vector<uint8_t> state(llama_state_seq_get_size(source, 0));
        require(!state.empty() && llama_state_seq_get_data(source, state.data(), state.size(), 0) == state.size(),
                "save QSA sequence");
        llama_memory_clear(llama_get_memory(target), true);
        require(llama_state_seq_set_data(target, state.data(), state.size(), 0) == state.size(),
                "restore QSA sequence");
        require(llama_state_seq_get_size(target, 0) == state.size(), "QSA state size after restore");
    };
    auto compare = [&](llama_context * source, llama_context * target, int pos) {
        seen = {};
        seen.mask_type = GGML_TYPE_F16;
        append(source, pos, pos + 1);
        append(target, pos, pos + 1);
        const auto * expected = llama_get_logits_ith(source, 0);
        const auto * actual = llama_get_logits_ith(target, 0);
        const auto n = llama_vocab_n_tokens(llama_model_get_vocab(model));
        require(expected && actual && std::memcmp(expected, actual, n * sizeof(float)) == 0, "restored QSA logits");
        for (int i = 0; i < n; ++i)
            require(std::isfinite(actual[i]), "nonfinite restored QSA logits");
        if (dense) {
            require(!seen.invalid_mask_type && seen.row_lists == 0 && seen.raw_key_projections > 0,
                    "compact QSA dense mask coverage");
            if (expect_host_mask && pos + 1 < 64 * 4) {
                require(seen.host_masks == seen.raw_key_projections && seen.top_k_selections == 0 &&
                            seen.ops["LIGHTNING_INDEXER"] == 0,
                        "compact QSA did not bypass ranking");
            } else {
                const auto padded = pos + 1 < 64 * 4 ? 64 : 128;
                if (seen.host_masks != 0 || seen.top_k_selections != seen.raw_key_projections ||
                    seen.pools[padded] != seen.top_k_selections || seen.selection_masks != seen.top_k_selections) {
                    std::cerr << "compact QSA at token " << pos + 1 << ": expected width " << padded
                              << ", host=" << seen.host_masks << ", raw=" << seen.raw_key_projections
                              << ", top_k=" << seen.top_k_selections << ", matching width=" << seen.pools[padded]
                              << ", masks=" << seen.selection_masks << '\n';
                    throw std::runtime_error("compact QSA did not rank the expected pools");
                }
            }
        }
    };
    restore(regular, compact.get());
    for (int pos = prefix; pos < end; ++pos)
        compare(regular, compact.get(), pos);
    restore(compact.get(), regular);
    require(decode_mixed_tensor(compact.get(), end) == -1, "compact QSA accepted mixed tensor input");
    // The rejected append must leave the next token and its logits unchanged.
    compare(compact.get(), regular, end);
    require(decode_mixed_tensor(regular, end + 1) == 0, "regular QSA rejected mixed tensor input");
}

static void trace(const std::string & path, const std::filesystem::path & directory, bool observe,
                  bool unfused_mask = false, bool flash_attention = false) {
    std::filesystem::create_directories(directory);
    std::ofstream values(directory / "logits.f32", std::ios::binary);
    std::ofstream counts(directory / "nodes.csv");
    counts << "phase,indexer,top_k,query,raw_key,selection_mask,fused_mask,pools64,pools128,host_mask\n";
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    require(bool(model), "load fixture");
    capture seen;
    seen.mask_type = flash_attention ? GGML_TYPE_F16 : GGML_TYPE_F32;
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_seq_max = 2;
    cp.n_batch = 128;
    cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = flash_attention ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (observe) {
        cp.cb_eval = capture::callback;
        cp.cb_eval_user_data = &seen;
    }
    llama_context_ptr context(llama_init_from_model(model.get(), cp));
    require(bool(context), "create context");
    select_dense_mask_for_test(context.get(), unfused_mask);
    seen.record(counts, "reserve");
    const size_t vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    auto write = [&](const float * data, size_t size) {
        require(data != nullptr, "missing logits");
        for (size_t i = 0; i < size; ++i)
            require(std::isfinite(data[i]), "nonfinite logits");
        values.write(reinterpret_cast<const char *>(data), size * sizeof(float));
        require(bool(values), "trace write");
    };
    bool expect_host_mask = false;
    auto decode = [&](int from, int to, int sequence, const std::string & phase, bool output = true) {
        common_batch batch(context.get());
        for (int pos = from; pos < to; ++pos) {
            // Include EOS and repeated n-grams without using model-generated
            // tokens: later inputs must be identical in the two implementations.
            const llama_token token = pos % 127 == 0 ? 0 : 1 + (pos * 37 + 13 + sequence * 11) % 127;
            batch.add(token, pos, sequence, output);
        }
        require(llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode fixture");
        if (output) {
            for (int i = 0; i < to - from; ++i)
                write(llama_get_logits_ith(context.get(), i), vocabulary);
        }
        // The trace comparator independently checks that only the optimized binary takes this path.
        expect_host_mask |= seen.host_masks > 0;
        seen.record(counts, phase);
    };
    const auto started = std::chrono::steady_clock::now();
    decode(0, 8, 0, "short-prefill");
    for (int pos = 8; pos < 32; ++pos) {
        // An output-free decode must still update the caches for the next token.
        decode(pos, pos + 1, 0, "short-reused", pos != 20);
    }
    for (int pos = 32; pos < 224; pos += 32)
        decode(pos, pos + 32, 0, "prefill");
    decode(224, 248, 0, "before-threshold");
    std::vector<uint8_t> state(llama_state_get_size(context.get()));
    const auto used = llama_state_get_data(context.get(), state.data(), state.size());
    require(used > 0 && used <= state.size(), "state capture");
    for (int pos = 248; pos < 272; ++pos)
        decode(pos, pos + 1, 0, "cross-threshold");
    require(llama_state_set_data(context.get(), state.data(), used) == used, "state restore");
    for (int pos = 248; pos < 272; ++pos)
        decode(pos, pos + 1, 0, "restore-cross-threshold");
    decode(272, 304, 0, "ranked-prefill");
    auto * memory = llama_get_memory(context.get());
    llama_memory_clear(memory, true);
    decode(0, 32, 0, "shared-prefix");
    llama_memory_seq_cp(memory, 0, 1, -1, -1);
    decode(32, 36, 0, "sequence-zero-divergence");
    decode(32, 36, 1, "sequence-one-divergence");
    require(llama_memory_seq_rm(memory, 1, -1, -1), "remove secondary sequence");
    decode(36, 40, 0, "after-sequence-removal");
    const std::vector<llama_token> tokens{1, 2, 2, 0, 3, 4, 4, 5, 0, 6, 7, 1, 2, 0, 5, 7};
    std::vector<float> embeddings(size_t(llama_model_n_embd_inp(model.get())) * (tokens.size() / 4), 0.1f);
    for (bool mixed : {false, true}) {
        std::vector<float> result;
        require(get_logits_mixed(model.get(), context.get(), tokens, embeddings, mixed, result) == 0, "mixed input");
        write(result.data(), result.size());
        seen.record(counts, mixed ? "mixed" : "embedding-chunks");
    }
    // Simultaneous sequences exercise the batched visibility/layout contract,
    // not only two sequence IDs decoded in separate calls.
    // Keep earlier cases on the default cache layout; exercise unified-cache
    // batched sequences separately. PLE forbids multiple IDs on one input token,
    // so share the prefix via the supported state-copy API instead.
    context.reset();
    cp.kv_unified = true;
    context.reset(llama_init_from_model(model.get(), cp));
    require(bool(context), "create unified context");
    select_dense_mask_for_test(context.get(), unfused_mask);
    seen.record(counts, "parallel-reserve");
    {
        common_batch batch(context.get());
        for (int pos = 0; pos < 32; ++pos)
            batch.add(1 + pos % 127, pos, 0, true);
        require(llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "unified prefix");
        for (int i = 0; i < 32; ++i)
            write(llama_get_logits_ith(context.get(), i), vocabulary);
        llama_memory_seq_cp(llama_get_memory(context.get()), 0, 1, -1, -1);
        seen.record(counts, "unified-prefix");
    }
    {
        common_batch batch(context.get());
        for (int sequence = 0; sequence < 2; ++sequence) {
            for (int pos = 32; pos < 36; ++pos)
                batch.add(1 + (pos * 3 + sequence * 7) % 127, pos, sequence, true);
        }
        require(llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "parallel sequences");
        for (int i = 0; i < 8; ++i)
            write(llama_get_logits_ith(context.get(), i), vocabulary);
        seen.record(counts, "parallel-sequences");
    }
    if (flash_attention) {
        // Use upstream selection on a fresh single-stream cache. The short prompt fits every pool, but the
        // order of the picks matters for row-list attention. Include both outputs in the exact logits comparison.
        context.reset();
        cp.kv_unified = false;
        cp.n_seq_max = 1;
        context.reset(llama_init_from_model(model.get(), cp));
        require(bool(context), "create row-list context");
        for (int count : {17, 1}) {
            llama_memory_clear(llama_get_memory(context.get()), true);
            seen = {};
            seen.mask_type = GGML_TYPE_F16;
            const auto result = get_logits(model.get(), context.get(), std::vector<llama_token>(count, 7));
            write(result.data(), result.size());
            require(seen.row_lists > 0 && seen.row_lists == seen.raw_key_projections &&
                        seen.row_lists == seen.top_k_selections && seen.host_masks == 0,
                    "QSA row-list attention did not preserve ranking");
            require(seen.grouped_lists == (count == 1 ? 0 : seen.row_lists), "unexpected row-list grouping");
        }
        if (!unfused_mask)
            check_compact_state(model.get(), context.get(), cp, false);
        context.reset(llama_init_from_model(model.get(), cp));
        require(bool(context), "create single-stream dense QSA context");
        select_dense_mask_for_test(context.get(), unfused_mask);
        check_compact_state(model.get(), context.get(), cp, expect_host_mask);
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::cout << "PASS trace seconds=" << elapsed << " observation=" << observe << '\n';
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr
            << "usage: model generate|trace|trace-unfused|trace-flash|trace-flash-unfused|benchmark MODEL PATH_OR_Q3_K_OR_Q4_K_OR_F16\n";
        return 2;
    }
    try {
        llama_backend_init();
        const std::string command(argv[1]);
        if (command == "generate") {
            const std::string quant(argv[3]);
            require(quant == "Q3_K" || quant == "Q4_K" || quant == "F16", "quantization argument");
            generate(argv[2], quant == "Q3_K" ? GGML_TYPE_Q3_K : quant == "Q4_K" ? GGML_TYPE_Q4_K : GGML_TYPE_F16);
        } else {
            require(command == "trace" || command == "trace-unfused" || command == "trace-flash" ||
                        command == "trace-flash-unfused" || command == "benchmark",
                    "command argument");
            trace(argv[2], argv[3], command != "benchmark",
                  command == "trace-unfused" || command == "trace-flash-unfused",
                  command == "trace-flash" || command == "trace-flash-unfused");
        }
        llama_backend_free();
    } catch (const std::exception & e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
