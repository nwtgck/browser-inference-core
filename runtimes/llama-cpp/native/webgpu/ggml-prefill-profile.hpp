#pragma once

#include "ggml.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cinttypes>
#include <cstdio>
#include <iterator>
#include <string_view>

#ifdef LCB_WEBGPU_PRODUCTION_PROFILE
extern "C" int lcb_webgpu_profile_production_mode();
#endif

namespace ggml_prefill_profile {

// These values are the versioned native/Naidan wire, independent of pipeline IDs.
enum class stage : uint32_t {
    qsa_index, qsa_select, qsa_finite, qsa_attention, qsa_reduce,
    expert_route, expert_gate_up, expert_down, expert_shared, hc_down, hc_up, hc_mix,
};
enum class route : uint32_t {
    backend, dense_geometry, dense_resource, gpu_selector, conditional_dense, conditional_indexed,
    conditional_finite_replay, indexed, dense_admission, dense_binding,
};

struct call;
struct ubatch;
struct node;
inline thread_local call * active_call = nullptr;
inline thread_local ubatch * active_ubatch = nullptr;
inline thread_local node * active_node = nullptr;
inline thread_local uint32_t last_call_serial = 0;

template<class Clock = uint64_t>
inline Clock elapsed(int64_t start) {
    return start > 0 ? static_cast<Clock>(std::max<int64_t>(0, ggml_time_us() - start)) : 0;
}

struct call {
    call * previous = active_call;
    uint32_t serial = 0, ubatches = 0;
    explicit call(bool enabled) {
#ifdef LCB_WEBGPU_PRODUCTION_PROFILE
        enabled = enabled && lcb_webgpu_profile_production_mode() == 0;
#endif
        active_call = enabled ? this : nullptr;
        if (enabled) {
            if (++last_call_serial == 0) {
                ++last_call_serial;
            }
            serial = last_call_serial;
            std::fprintf(stderr, "webgpu_prefill_v1 call serial=%" PRIu32 "\n", serial);
        }
    }
    ~call() { active_call = previous; }
    call(const call &) = delete;
    call & operator=(const call &) = delete;
};

struct ubatch {
    ubatch * previous = active_ubatch;
    uint32_t serial = 0, ordinal = 0, position = 0, tokens = 0;
    uint64_t build_us = 0, alloc_us = 0, graph_wall_us = 0, encode_us = 0, pipeline_us = 0;
    uint32_t pipelines = 0, operations = 0;
    bool reused = false, succeeded = false;
    explicit ubatch(const int32_t * positions, uint32_t count) {
        active_ubatch = nullptr;
        if (active_call && positions && count) {
            const auto first = *std::min_element(positions, positions + count);
            if (first >= 0) {
                serial = active_call->serial;
                ordinal = ++active_call->ubatches;
                position = first;
                tokens = count;
                active_ubatch = this;
            }
        }
    }
    ~ubatch() {
        if (serial) {
            std::fprintf(stderr, "webgpu_prefill_v1 ubatch serial=%" PRIu32 " ubatch=%" PRIu32 " pos=%" PRIu32
                                 " tokens=%" PRIu32 " reuse=%u build_us=%" PRIu64 " alloc_us=%" PRIu64
                                 " graph_wall_us=%" PRIu64 " encode_us=%" PRIu64 " pipelines=%" PRIu32
                                 " pipeline_us=%" PRIu64 " success=%u\n",
                         serial, ordinal, position, tokens, unsigned(reused), build_us, alloc_us, graph_wall_us,
                         encode_us, pipelines, pipeline_us, unsigned(succeeded));
        }
        active_ubatch = previous;
    }
    int64_t start() const { return serial ? ggml_time_us() : 0; }
    ubatch(const ubatch &) = delete;
    ubatch & operator=(const ubatch &) = delete;
};

struct named_stage {
    std::string_view name;
    stage value;
};

inline constexpr named_stage stages[] = {
    {"profile_qsa_attention", stage::qsa_attention},
    {"indexer_score", stage::qsa_index}, {"indexer_top_k", stage::qsa_index},
    {"indexer_sel", stage::qsa_index}, {"kq_mask_qsa", stage::qsa_index},
    {"ffn_moe_logits", stage::expert_route}, {"ffn_moe_probs", stage::expert_route},
    {"ffn_moe_argsort", stage::expert_route}, {"ffn_moe_topk", stage::expert_route},
    {"ffn_moe_gate_up", stage::expert_gate_up}, {"ffn_moe_gate", stage::expert_gate_up},
    {"ffn_moe_up", stage::expert_gate_up}, {"ffn_moe_swiglu", stage::expert_gate_up},
    {"ffn_moe_down", stage::expert_down}, {"ffn_moe_out", stage::expert_down},
    {"ffn_gate", stage::expert_shared}, {"ffn_up", stage::expert_shared}, {"ffn_down", stage::expert_shared},
    {"ffn_swiglu", stage::expert_shared}, {"ffn_shexp", stage::expert_shared},
    {"shared_expert_gate", stage::expert_shared}, {"ffn_shexp_gated", stage::expert_shared},
    {"profile_hc_down", stage::hc_down}, {"hc_inject", stage::hc_down},
    {"hc_gate", stage::hc_up},
    {"hc_mixed", stage::hc_mix}, {"hc_combine", stage::hc_mix},
};

inline bool dimensions(const ggml_tensor & tensor, std::array<uint32_t, 4> & out) {
    for (size_t i = 0; i < out.size(); ++i) {
        if (tensor.ne[i] <= 0 || tensor.ne[i] > UINT32_MAX) {
            return false;
        }
        out[i] = static_cast<uint32_t>(tensor.ne[i]);
    }
    return true;
}

struct node {
    node * previous = active_node;
    stage family_stage = stage::qsa_attention;
    route mode = route::backend;
    uint32_t layer = 0, kv = 0, input_type = 0, output_type = 0, operation = 0;
    std::array<uint32_t, 4> input{}, output{};
    bool ranked_train = false;

    explicit node(const ggml_tensor & tensor) {
        active_node = nullptr;
        if (!active_ubatch || !tensor.src[0]) {
            return;
        }
        const auto end = std::find(tensor.name, tensor.name + sizeof(tensor.name), '\0');
        const std::string_view name(tensor.name, end - tensor.name);
        const auto dash = name.rfind('-');
        if (dash == std::string_view::npos) {
            return;
        }
        const std::string_view prefix = name.substr(0, dash);
        const auto kind = std::find_if(std::begin(stages), std::end(stages),
                                      [&](const auto & entry) { return entry.name == prefix; });
        if (kind == std::end(stages)) {
            return;
        }
        const auto parsed = std::from_chars(name.data() + dash + 1, name.data() + name.size(), layer);
        if (parsed.ec != std::errc() || parsed.ptr != name.data() + name.size() || layer > 65535 ||
            !dimensions(*tensor.src[0], input) || !dimensions(tensor, output)) {
            return;
        }
        family_stage = kind->value;
        if (family_stage == stage::qsa_attention && tensor.src[1] &&
            tensor.src[1]->ne[1] > 0 && tensor.src[1]->ne[1] <= UINT32_MAX) {
            kv = static_cast<uint32_t>(tensor.src[1]->ne[1]);
        }
        input_type = static_cast<uint32_t>(tensor.src[0]->type);
        output_type = static_cast<uint32_t>(tensor.type);
        active_node = this;
    }

    ~node() { active_node = previous; }
    node(const node &) = delete;
    node & operator=(const node &) = delete;
};

inline void format(char (& label)[256], size_t dispatch_index, std::string_view pipeline) {
    const auto * node = active_node;
    const auto * batch = active_ubatch;
    if (!node || !batch) {
        return;
    }
    auto kind = node->family_stage;
    auto mode = node->mode;
    if (node->ranked_train && dispatch_index < 6) {
        constexpr stage dispatch_stages[] = {stage::qsa_index, stage::qsa_select, stage::qsa_finite,
                                             stage::qsa_attention, stage::qsa_attention, stage::qsa_attention};
        constexpr route dispatch_routes[] = {route::gpu_selector, route::gpu_selector, route::gpu_selector,
                                             route::conditional_dense, route::conditional_indexed, route::conditional_finite_replay};
        kind = dispatch_stages[dispatch_index];
        mode = dispatch_routes[dispatch_index];
    } else if (kind == stage::qsa_attention && pipeline.find("reduce") != std::string_view::npos) {
        kind = stage::qsa_reduce;
    }
    std::snprintf(label, sizeof(label),
        "bicore-prefill-v1 %" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32
        "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32
        "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32,
        batch->serial, batch->ordinal, batch->position, batch->tokens, node->layer, node->kv,
        uint32_t(kind), uint32_t(mode), node->input_type, node->input[0], node->input[1], node->input[2], node->input[3],
        node->output_type, node->output[0], node->output[1], node->output[2], node->output[3], node->operation);
}

struct pipeline_timer {
    ubatch * owner = active_ubatch;
    int64_t start = owner ? owner->start() : 0;
    ~pipeline_timer() {
        if (owner) {
            owner->pipelines++;
            owner->pipeline_us += elapsed(start);
        }
    }
};

} // namespace ggml_prefill_profile
