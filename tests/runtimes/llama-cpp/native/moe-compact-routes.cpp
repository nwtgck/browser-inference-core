#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

static bool check_routes(int experts, int slots, int tokens, int threads) {
    constexpr int k = 32;
    constexpr int rows = 65;
    constexpr int activation_slots = 2;
    constexpr int padding = 3;
    constexpr size_t guard = 64;
    constexpr uint8_t canary = 0xa5;
    const size_t weight_bytes = size_t(k) * rows * experts * sizeof(float);
    const auto ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
        ggml_init({.mem_size = weight_bytes + 1024 * 1024, .mem_buffer = nullptr, .no_alloc = false}), ggml_free);
    if (!ctx) {
        return false;
    }
    auto * weights = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, rows, experts);
    auto * activations = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, activation_slots, tokens);
    auto * id_storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, slots + padding, tokens);
    auto * ids = ggml_view_2d(ctx.get(), id_storage, slots, tokens, id_storage->nb[1], sizeof(int32_t));
    auto * output = ggml_mul_mat_id(ctx.get(), weights, activations, ids);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);

    for (int expert = 0; expert < experts; ++expert) {
        for (int row = 0; row < rows; ++row) {
            for (int i = 0; i < k; ++i) {
                ggml_set_f32_nd(weights, i, row, expert, 0, float((expert * 13 + row * 7 + i * 3) % 29 - 14));
            }
        }
    }
    for (int token = 0; token < tokens; ++token) {
        for (int slot = 0; slot < activation_slots; ++slot) {
            for (int i = 0; i < k; ++i) {
                ggml_set_f32_nd(activations, i, slot, token, 0, float((token * 5 + slot * 11 + i * 7) % 19 - 9));
            }
        }
    }

    auto plan = ggml_graph_plan(graph, threads, nullptr);
    const size_t rectangular_bytes = size_t(experts) * slots * tokens * 2 * sizeof(int32_t);
    const bool compact_case = experts > 2 && tokens > 1;
    if ((plan.work_size < rectangular_bytes) != compact_case) {
        std::fprintf(stderr, "Unexpected MoE scratch %zu bytes (rectangular %zu, experts %d, tokens %d)\n",
                     plan.work_size, rectangular_bytes, experts, tokens);
        return false;
    }
    std::vector<uint8_t> workspace(guard + plan.work_size + guard, canary);
    plan.work_data = workspace.data() + guard;

    for (const bool all_masked : {false, true}) {
        // Interleave repeated expert assignments, skipped slots and invalid padding.
        ggml_set_i32(id_storage, experts);
        for (int token = 0; token < tokens; ++token) {
            for (int slot = 0; slot < slots; ++slot) {
                const int id = all_masked || (token + slot) % 7 == 0 ? -1 : (token * 29 + slot / 2 * 11) % experts;
                ggml_set_i32_nd(ids, slot, token, 0, 0, id);
            }
        }
        ggml_set_f32(output, -123456.0f);
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS ||
            !std::all_of(workspace.begin(), workspace.begin() + guard, [](uint8_t byte) { return byte == canary; }) ||
            !std::all_of(workspace.end() - guard, workspace.end(), [](uint8_t byte) { return byte == canary; })) {
            std::fprintf(stderr, "MoE graph failed or wrote outside the planned scratch buffer\n");
            return false;
        }
        for (int token = 0; token < tokens; ++token) {
            for (int slot = 0; slot < slots; ++slot) {
                const int expert = ggml_get_i32_nd(ids, slot, token, 0, 0);
                for (int row = 0; row < rows; ++row) {
                    float expected = 0;
                    if (expert >= 0) {
                        for (int i = 0; i < k; ++i) {
                            expected += ggml_get_f32_nd(weights, i, row, expert, 0) *
                                        ggml_get_f32_nd(activations, i, slot % activation_slots, token, 0);
                        }
                    }
                    const float actual = ggml_get_f32_nd(output, row, slot, token, 0);
                    if (actual != expected || (expert < 0 && std::signbit(actual))) {
                        std::fprintf(stderr, "MoE mismatch at token %d, slot %d, row %d: %g vs %g\n", token, slot, row,
                                     actual, expected);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

int main() {
    return check_routes(128, 8, 14, 1) && check_routes(512, 10, 128, 3) && check_routes(128, 8, 1, 3) &&
                   check_routes(2, 4, 14, 3)
               ? 0
               : 1;
}
