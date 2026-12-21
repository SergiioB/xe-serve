// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Qwen4 pure Expert Parallelism (--ep 2) and PP final-stage MTP contracts.
// Device-free header so ownership, routing, geometry, and eligibility invariants run in CPU suites.

#include "dsv41_ep.hpp"
#include "qwen4_mlp_geometry.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Decode/verify (M <= 16) exchanges owned BF16 routed rows directly so both ranks run the
// exact same ordered qwen4_moe_reduce_add_shared_bf16 kernel as 1-GPU (0-ULP ndiff=0).
// Larger prefill steps (M > 16) reduce FP32 [M, H] routed partials across ranks first.
inline constexpr int kQ4EpRowExchMaxM = 16;

// True when global expert_id belongs to rank of a size-way interleaved EP shard.
inline bool q4_ep_owns(int expert_id, int rank, int size) {
    return dsv41_ep_owns(expert_id, rank, size);
}

// Number of owned routed experts in [0, E) for rank.
inline int q4_ep_local_count(int E, int rank, int size) {
    return dsv41_ep_local_count(E, rank, size);
}

// Maps global expert_id to dense local expert index [0, local_count), or -1 if unowned/invalid.
inline int q4_ep_map_expert_id(int global_e, int rank, int size) {
    if (!q4_ep_owns(global_e, rank, size)) return -1;
    return global_e / size;
}

// True when exact BF16 row-exchange path applies (decode / verify M <= 16).
inline bool q4_ep_use_row_exch(int M, int top_k) {
    return M >= 1 && M <= kQ4EpRowExchMaxM && top_k >= 1 && top_k <= 16;
}

// Fail-closed parser for XE_EP_NO_P2P / XE_PP_NO_P2P: unset/""/"0" => false, "1" => true.
inline bool q4_ep_no_p2p(const char* ep_no_p2p, const char* pp_no_p2p) {
    auto parse_one = [](const char* val, const char* name) -> bool {
        if (!val || !*val) return false;
        const std::string s(val);
        if (s == "0") return false;
        if (s == "1") return true;
        throw std::runtime_error(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + s + "')");
    };
    return parse_one(ep_no_p2p, "XE_EP_NO_P2P") || parse_one(pp_no_p2p, "XE_PP_NO_P2P");
}

// Validates Qwen4 pure EP geometry. Returns one line per violation; empty means valid.
inline std::vector<std::string> q4_ep_geometry_errors(const Q4MlpGeometry& g, int ep_size,
                                                      int hidden_size, int hc_lowrank) {
    std::vector<std::string> bad;
    if (ep_size == 1) return bad;
    if (ep_size != 2) {
        bad.push_back("--ep must be 1 or 2 for Qwen4 (got " + std::to_string(ep_size) + ")");
        return bad;
    }
    if (g.dense() || g.num_experts < ep_size) {
        bad.push_back("--ep 2 requires routed experts (num_experts >= 2, got " + std::to_string(g.num_experts) + ")");
    }
    if (g.num_experts % ep_size != 0) {
        bad.push_back("--ep 2 requires num_experts divisible by 2 for exact 50/50 split (got " +
                      std::to_string(g.num_experts) + ")");
    }
    if ((hidden_size & 127) != 0 || hidden_size <= 0 || hidden_size > 4096) {
        bad.push_back("--ep 2 requires hidden_size % 128 == 0 and <= 4096 (got " + std::to_string(hidden_size) + ")");
    }
    if (hc_lowrank != 256 && hc_lowrank != 320) {
        bad.push_back("--ep 2 requires hc_lowrank in {256, 320} (got " + std::to_string(hc_lowrank) + ")");
    }
    return bad;
}

// Returns true if this engine stage should load the shadow draft head / MTP module / override.
// Under pipeline parallelism (--pp), only the final stage (pp_back == true) hosts MTP.
// Under pure EP (--ep 2), both ranks replicate dense MTP weights and shard routed MTP experts 50/50.
inline bool q4_pp_mtp_stage_ok(bool pp_back, bool /*ep_active*/, bool no_mtp) {
    return !no_mtp && pp_back;
}

// Returns true if this engine stage needs host embed_tokens loaded in RAM.
// Stage 0 always needs it for token embeddings; the final PP stage also needs it when MTP is active.
inline bool q4_pp_embed_load_needed(bool pp_front, bool pp_back, bool ep_active, bool no_mtp,
                                    bool has_mtp, int tp_rank) {
    if (tp_rank != 0) return false;
    if (pp_front) return true;
    return q4_pp_mtp_stage_ok(pp_back, ep_active, no_mtp) && has_mtp;
}

// Returns true if the two EP peer buffers match the required per-slot capacity.
inline size_t q4_ep_slot_bytes(int slot_rows, int hidden_size, int top_k) {
    const size_t f32_bytes = (size_t)slot_rows * (size_t)hidden_size * sizeof(float);
    const size_t row_bytes = (size_t)kQ4EpRowExchMaxM * (size_t)top_k * (size_t)hidden_size * sizeof(uint16_t);
    return f32_bytes >= row_bytes ? f32_bytes : row_bytes;
}

} // namespace xe2
