// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// The MLP of a Qwen4 layer: routed experts plus a gated shared expert (MoE), or one SwiGLU (num_experts == 0). The
// dense MLP occupies the shared-expert slot of the engine: the same two projections, no router and no gate.
// No GPU needed; tested by tests/test_qwen4_dense_mlp_cpu.cpp.
#include "json_mini.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Q4MlpSlice { int begin, width; };

inline Q4MlpSlice q4_mlp_slice(int full, int rank, int tp, int layer) {
    if (tp < 1 || rank < 0 || rank >= tp || full <= 0 || full % 128 || (full / 128 % tp && !(tp == 2 && full == 640)))
        throw std::runtime_error("Fail-closed: invalid 128-aligned MLP shard");
    int first = (tp == 2 && full == 640) ? ((layer & 1) ? 256 : 384) : full / tp;
    return {rank * first, rank == 1 && tp == 2 ? full - first : first};
}

struct Q4MlpGeometry {
    int num_experts = 0;          // 0 => dense
    int top_k = 0;                // routed experts per token
    int expert_intermediate = 0;  // per routed expert; 0 when dense
    int shared_intermediate = 0;  // the shared expert, or the whole dense MLP
    bool dense() const { return num_experts == 0; }
};

// Reads the MLP fields of a Qwen4 text_config. A config without experts must give intermediate_size.
inline Q4MlpGeometry q4_parse_mlp_geometry(const JsonVal& tc) {
    Q4MlpGeometry g;
    if (!tc.has("num_experts") || tc.at("num_experts").as_int() == 0) {
        if (!tc.has("intermediate_size")) {
            throw std::runtime_error("Fail-closed: Qwen4 config has no experts and no intermediate_size");
        }
        g.shared_intermediate = (int)tc.at("intermediate_size").as_int();
        return g;
    }
    g.num_experts = (int)tc.at("num_experts").as_int();
    g.top_k = (int)tc.at("num_experts_per_tok").as_int();
    g.expert_intermediate = (int)tc.at("moe_intermediate_size").as_int();
    g.shared_intermediate = (int)tc.at("shared_expert_intermediate_size").as_int();
    return g;
}

// Tensor-name prefix of the layer's always-on [gate_proj | up_proj] and down_proj.
inline std::string q4_mlp_proj_prefix(const Q4MlpGeometry& g, const std::string& layer_prefix) {
    return layer_prefix + (g.dense() ? ".mlp" : ".mlp.shared_expert");
}

// Compiled-kernel and --tp contracts, one line per violation.
inline std::vector<std::string> q4_mlp_geometry_errors(const Q4MlpGeometry& g, int tp) {
    std::vector<std::string> bad;
    if (g.dense()) {
        // The block Hadamard rotation of down_proj and each TP rank's slice are 128 wide.
        if (g.shared_intermediate < 128 || g.shared_intermediate % (128 * std::max(1, tp)) != 0) {
            bad.push_back("intermediate_size " + std::to_string(g.shared_intermediate) + " is not a positive multiple of 128 * --tp (" +
                          std::to_string(std::max(1, tp)) + ")");
        }
        return bad;
    }
    if (g.num_experts < 1 || g.num_experts > 512) bad.push_back("num_experts > 512: router/bucket kernels are specialized for E <= 512");
    if (g.top_k < 1 || g.top_k > 16 || g.top_k > g.num_experts) bad.push_back("num_experts_per_tok outside 1..16: decode reducers launch one subgroup per routed expert");
    if (g.expert_intermediate <= 0 || g.expert_intermediate % 128 != 0) bad.push_back("moe_intermediate_size % 128 != 0: needs a non-128-row MoE activation kernel");
    if (tp > 1 && g.expert_intermediate % (128 * tp) != 0 && !(tp == 2 && g.expert_intermediate == 640))
        bad.push_back("moe_intermediate_size is not a multiple of 128 * --tp or the supported 640-wide TP2 MLP");
    if (g.shared_intermediate <= 0 || g.shared_intermediate % 128 != 0 ||
        (tp > 1 && g.shared_intermediate % (128 * tp) != 0 && !(tp == 2 && g.shared_intermediate == 640)))
        bad.push_back("shared_expert_intermediate_size cannot be split into 128-aligned shards");
    return bad;
}

// Widest input of any quantized linear that stages its input (activation INT8, rotation targets). An MoE's MLP inputs
// are narrower than these; a dense down_proj is usually the widest of all.
inline int q4_max_linear_k(const Q4MlpGeometry& g, int hidden, int hc_dim, int gdn_v_dim, int qsa_q_dim) {
    const int k = std::max({hidden, hc_dim, gdn_v_dim, qsa_q_dim});
    return g.dense() ? std::max(k, g.shared_intermediate) : k;
}

} // namespace xe2
