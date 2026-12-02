// Compile the complete prepared translation unit and call its mask dispatch.
#include "llama-kv-cache.cpp"

#include "support/allocation-fault.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr size_t n_kv = 10;

struct Cell {
    llama_pos pos;
    llama_pos x;
    llama_pos y;
    llama_seq_id sequence;
};

constexpr std::array<std::array<Cell, n_kv>, 2> cell_specs{{
    {{{0, 0, 0, 1},
      {8, 0, 0, 1},
      {10, 1, 1, 1},
      {10, 3, 2, 1},
      {12, 0, 0, 1},
      {17, 0, 0, 1},
      {9, 0, 0, 2},
      {-1, 0, 0, 1},
      {15, 0, 0, 2},
      {11, 0, 0, 1}}},
    {{{1, 0, 0, 2},
      {9, 0, 0, 2},
      {10, 0, 0, 2},
      {14, 3, 1, 2},
      {14, 1, 3, 2},
      {16, 0, 0, 2},
      {12, 0, 0, 1},
      {19, 0, 0, 2},
      {-1, 0, 0, 2},
      {13, 0, 0, 2}}},
}};

constexpr std::array<int32_t, 2 * n_kv> row_indices{
    3, 1, -1, 7, 0, 5, 8, 4, 2, 9, 1, 3, 5, -1, 8, 7, 9, 0, 4, 6,
};

struct Case {
    const char * name;
    uint32_t streams = 1;
    uint32_t queries_per_stream = 1;
    bool indexed = false;
    bool alibi = false;
    bool block_uniform = false;
    bool repeat_sequence_in_next_stream = false;
    bool interleave_sequences = false;
    bool has_spatial_positions = false;
    bool causal = true;
    llama_swa_type swa = LLAMA_SWA_TYPE_NONE;
    bool full_span = false;
};

constexpr Case cases[] = {
    {"one-query"},
    {"one-query-swa-and-spatial", 1, 1, true, false, false, false, false, true, true, LLAMA_SWA_TYPE_STANDARD},
    {"one-query-per-stream-indexed", 2, 1, true},
    {"one-query-per-stream-uniform", 2, 1, true, false, true, true},
    {"alibi-one-query", 1, 1, false, true},
    {"alibi-multiple-queries", 2, 4, true, true},
    {"alibi-multiple-uniform-queries", 2, 4, true, true, true, false, false, true},
    {"multiple-interleaved-queries", 1, 4, false, false, false, false, true},
    {"multiple-streams-indexed-swa", 2, 4, true, false, false, false, false, true, true, LLAMA_SWA_TYPE_STANDARD},
    {"multiple-streams-indexed-uniform", 2, 4, true, false, true, false, false, true},
    {"noncausal-full-span", 1, 4, true, false, false, false, true, true, false, LLAMA_SWA_TYPE_SYMMETRIC, true},
};

[[noreturn]] void fail(const char * name, const char * reason, size_t token = 0, size_t column = 0) {
    std::fprintf(stderr, "%s: %s (token %zu, column %zu)\n", name, reason, token, column);
    std::exit(1);
}

template <typename T> void run(const Case & config) {
    const uint32_t n_tokens = config.streams * config.queries_per_stream;
    std::vector<llama_seq_id> token_sequences(n_tokens);
    std::vector<llama_seq_id *> token_sequences_ptr(n_tokens);
    std::vector<llama_pos> positions(3 * n_tokens);
    std::vector<uint32_t> seq_to_stream{0, 0, 1};
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const auto s = i / config.queries_per_stream;
        token_sequences[i] = config.repeat_sequence_in_next_stream ? 1 : 1 + (config.interleave_sequences ? i % 2 : s);
        token_sequences_ptr[i] = &token_sequences[i];
        positions[i] = 10 + 4 * s + i % config.queries_per_stream;
        positions[n_tokens + i] = 2;
        positions[2 * n_tokens + i] = 2;
    }

    std::vector<llama_kv_cells> cells(cell_specs.size());
    for (size_t s = 0; s < cells.size(); ++s) {
        cells[s].resize(n_kv);
        for (size_t i = 0; i < n_kv; ++i) {
            const auto & cell = cell_specs[s][i];
            if (cell.pos >= 0) {
                cells[s].pos_set(i, cell.pos);
                cells[s].ext_set(i, {cell.x, cell.y});
                cells[s].seq_add(i, cell.sequence);
            }
        }
    }

    llama_ubatch ubatch{};
    ubatch.n_tokens = n_tokens;
    ubatch.n_pos = config.has_spatial_positions ? 3 : 1;
    ubatch.pos = positions.data();
    ubatch.seq_id = token_sequences_ptr.data();

    llama_hparams hparams{};
    hparams.use_alibi = config.alibi;
    if (config.full_span) {
        hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_SWA_FULL;
    }
    constexpr uint32_t window = 4;
    const args_set_input_attn_mask args{hparams,
                                        &ubatch,
                                        cells,
                                        seq_to_stream,
                                        config.swa == LLAMA_SWA_TYPE_NONE ? 0u : window,
                                        config.swa,
                                        n_kv,
                                        config.streams,
                                        config.queries_per_stream,
                                        config.indexed ? row_indices.data() : nullptr,
                                        config.block_uniform};

    const T sentinel = llama_cast<T>(73.0f);
    std::vector<T> output(n_tokens * n_kv + 2, sentinel);
    allocation_fault::state = {};
    allocation_fault::state.observing = true;
    set_input_attn_mask_impl<T>(args, output.data() + 1, config.causal);
    allocation_fault::state.observing = false;
    if (output.front() != sentinel || output.back() != sentinel) {
        fail(config.name, "output bounds guard changed");
    }

    // Full scalar oracle derived from the immutable fixture cells and positions.
    // It performs no row reuse and handles the practiced SWA modes explicitly.
    for (uint32_t token = 0; token < n_tokens; ++token) {
        const uint32_t stream = token / config.queries_per_stream;
        const auto sequence = token_sequences[token];
        size_t first = token;
        llama_pos minimum = positions[token];
        for (size_t i = 0; i < token_sequences.size(); ++i) {
            if (token_sequences[i] == sequence) {
                first = std::min(first, i);
                minimum = std::min(minimum, positions[i]);
            }
        }
        const size_t query = config.block_uniform ? first : token;
        const llama_pos query_pos = positions[query];
        const auto query_x = positions[2 * n_tokens + query];
        const auto query_y = positions[n_tokens + query];
        for (size_t column = 0; column < n_kv; ++column) {
            const auto index = config.indexed ? row_indices[stream * n_kv + column] : int32_t(column);
            float expected = -INFINITY;
            if (index >= 0) {
                const auto & cell = cell_specs[seq_to_stream[sequence]][index];
                const auto distance = query_pos - cell.pos;
                const bool spatial_future = config.has_spatial_positions && distance == 0 &&
                                            (cell.y > query_y || (cell.y == query_y && cell.x > query_x));
                const bool future = config.causal && (distance < 0 || spatial_future);
                const bool outside =
                    (config.swa == LLAMA_SWA_TYPE_STANDARD && distance >= int32_t(window)) ||
                    (config.swa == LLAMA_SWA_TYPE_SYMMETRIC && std::abs(distance) > int32_t(window / 2));
                const bool preserve_future = !config.causal && config.full_span && cell.pos >= minimum;
                if (cell.pos >= 0 && cell.sequence == sequence && !future && (!outside || preserve_future)) {
                    expected = config.alibi ? float(-std::abs(distance)) : 0.0f;
                }
            }
            const T bits = llama_cast<T>(expected);
            if (std::memcmp(&output[1 + token * n_kv + column], &bits, sizeof(T)) != 0) {
                fail(config.name, "wrong output bits", token, column);
            }
        }
    }

    const bool reuse = !config.alibi && config.queries_per_stream > 1;
    if (!reuse && allocation_fault::state.allocations != 0) {
        fail(config.name, "a mask without reusable rows allocated heap storage");
    }
}

template <typename T> void run_dense_decode() {
    constexpr llama_seq_id sequence = 1;
    constexpr uint32_t capacity = 256, window = 31;
    std::vector<llama_kv_cells> cells(1);
    std::vector<uint32_t> seq_to_stream{0, 0, 0};
    auto token_sequence = sequence;
    auto * sequence_ptr = &token_sequence;
    llama_pos query = 0;
    llama_ubatch ubatch{};
    ubatch.n_tokens = 1;
    ubatch.n_pos = 1;
    ubatch.pos = &query;
    ubatch.seq_id = &sequence_ptr;
    llama_hparams hparams{};
    const T sentinel = llama_cast<T>(73.0f);
    const auto check = [&](const char * name) {
        for (const uint32_t columns : {63, 64, 65, 129, 191, 256}) {
            for (const llama_pos position : {0, 63, 127, 150, 255}) {
                query = position;
                for (const auto type : {LLAMA_SWA_TYPE_NONE, LLAMA_SWA_TYPE_STANDARD}) {
                    const args_set_input_attn_mask args = {
                        hparams, &ubatch, cells, seq_to_stream, window, type, columns, 1, 1, nullptr, false,
                    };
                    std::vector<T> output(columns + 2, sentinel);
                    allocation_fault::state = {};
                    allocation_fault::state.observing = true;
                    set_input_attn_mask_impl<T>(args, output.data() + 1, true);
                    allocation_fault::state.observing = false;
                    if (output.front() != sentinel || output.back() != sentinel || allocation_fault::state.allocations) {
                        fail(name, "mask bounds or allocation changed");
                    }
                    for (uint32_t column = 0; column < columns; ++column) {
                        const auto & store = cells[0];
                        bool visible = false;
                        if (!store.is_empty(column) && store.seq_has(column, sequence)) {
                            const auto distance = query - store.pos_get(column);
                            visible = distance >= 0 && (type == LLAMA_SWA_TYPE_NONE || distance < int32_t(window));
                        }
                        const T expected = llama_cast<T>(visible ? 0.0f : -INFINITY);
                        if (std::memcmp(&output[column + 1], &expected, sizeof(T)) != 0) {
                            fail(name, "wrong output bits", query, column);
                        }
                    }
                }
            }
        }
    };

    auto & store = cells[0];
    store.resize(capacity);
    for (uint32_t cell = 0; cell < 190; ++cell) {
        store.pos_set(cell, cell);
        store.seq_add(cell, sequence);
    }
    check("dense-decode-filled-span");
    const auto original = store.cp(0, capacity);
    store.seq_add(64, 2);
    store.seq_rm(64, sequence);
    store.rm(127);
    store.pos_add(128, 50);
    store.pos_set(216, 90);
    store.seq_add(216, sequence);
    check("dense-decode-altered-membership-and-positions");
    store.reset_shift();
    store.set(0, original);
    check("dense-decode-restored-membership");
    store.reset();
    check("dense-decode-cleared-index");
    store = original;
    check("dense-decode-snapshot-without-live-index");
}

} // namespace

int main() {
    for (const auto & config : cases) {
        run<ggml_fp16_t>(config);
        run<float>(config);
    }
    run_dense_decode<ggml_fp16_t>();
    run_dense_decode<float>();
}
