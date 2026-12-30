// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-RAM Tier-2 lineage snapshot layout for Qwen3.5/3.8 hybrid GDN state (pure host, CPU-testable).
//
// Full-attention KV rows stay in VRAM indexed by absolute position 0..max_seq-1. The lineage invariant of
// LineagePrefixCache guarantees that a stored checkpoint at position c is only reused while live tokens extend it,
// so KV rows [0, c) are already the exact prefix rows; suffix prefill overwrites rows >= c. Only the recurrent GDN state
// (S_state + conv ring of every linear_attention layer) must be copied to host RAM and restored.
//
// Per rank the bytes are stored in layer order, and per linear layer as:
//   S_state  [Hv, 128, 128] in GdnStateDtype  (FP32 or BF16)
//   conv_ring [16, C_qkv] BF16
// No pointers or host structs are serialized, so the snapshot is trivially copyable/movable and size-validated.
#include "qwen4_gdn_state.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace xe2 {

struct Qwen3GdnSnapshot {
    // One contiguous blob per TP rank (rank 0 first); length must equal q3_gdn_snapshot_rank_bytes().
    std::vector<std::vector<uint8_t>> rank_state;
    int state_dtype = 0; // 0 = FP32, 1 = BF16
    int linear_layers = 0;
    int c_qkv = 0;
    int n_v_heads = 0;

    uint64_t bytes() const noexcept {
        uint64_t total = 0;
        for (const auto& rank : rank_state) total += rank.size();
        return total;
    }
};

// Multi-slot server: complete state of one slot after n_tokens. Per layer: GDN state and conv ring, or the first
// n_tokens rows of K and V and, with INT8 KV, of their scales.
struct Qwen3SlotPrefix {
    int n_tokens = 0;
    std::vector<uint8_t> state;
};

inline size_t q3_gdn_snapshot_conv_bytes(int c_qkv) {
    return 16ULL * (size_t)c_qkv * sizeof(uint16_t);
}

inline size_t q3_gdn_snapshot_sstate_bytes(GdnStateDtype dtype, int n_v_heads) {
    return (size_t)gdn_sstate_layer_bytes(dtype, n_v_heads, 128, 128);
}

inline size_t q3_gdn_snapshot_rank_bytes(int linear_layers, int c_qkv, int n_v_heads, GdnStateDtype dtype) {
    return (size_t)linear_layers *
           (q3_gdn_snapshot_sstate_bytes(dtype, n_v_heads) + q3_gdn_snapshot_conv_bytes(c_qkv));
}

inline bool q3_gdn_snapshot_valid(const Qwen3GdnSnapshot& snap, int rank_count, int linear_layers, int c_qkv,
                                  int n_v_heads, GdnStateDtype dtype) {
    if (rank_count <= 0 || linear_layers <= 0 || c_qkv <= 0 || n_v_heads <= 0) return false;
    if ((int)snap.rank_state.size() != rank_count) return false;
    if (snap.state_dtype != (int)dtype || snap.linear_layers != linear_layers || snap.c_qkv != c_qkv ||
        snap.n_v_heads != n_v_heads) {
        return false;
    }
    const size_t expected = q3_gdn_snapshot_rank_bytes(linear_layers, c_qkv, n_v_heads, dtype);
    for (const auto& rank : snap.rank_state) {
        if (rank.size() != expected) return false;
    }
    return true;
}

} // namespace xe2
