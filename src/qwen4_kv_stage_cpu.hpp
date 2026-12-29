// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Host-side layout for resident-expert --kv-resident staging.
// GPU-free: pack/scatter of 4-token slices and CLOCK victim selection.
#pragma once

#include <cstdint>
#include <cstring>

namespace xe2 {

inline constexpr int kQ4KvStageBlockTokens = 1024;
inline constexpr int kQ4KvStageRatio = 4;
inline constexpr int kQ4KvStageGroups = kQ4KvStageBlockTokens / kQ4KvStageRatio;

inline size_t q4_kv_stage_k_tok(int hkv) { return (size_t)hkv * 256u; }
inline size_t q4_kv_stage_s_tok(int hkv) { return (size_t)hkv * 4u; }

inline size_t q4_kv_stage_slice_bytes(int hkv, int ntok) {
    return (size_t)ntok * (2u * q4_kv_stage_k_tok(hkv) + 2u * q4_kv_stage_s_tok(hkv));
}

// Block layout matches qwen4_pg_kv_scatter_slices / qwen4_pg_kv_gather_slices:
// K plane, V plane, K-scale plane, V-scale plane. tok0 is local to the 1024-token block.
inline void q4_kv_stage_pack_slice(const uint8_t* block, uint8_t* stage, int hkv, int tok0, int ntok) {
    const size_t k_tok = q4_kv_stage_k_tok(hkv);
    const size_t s_tok = q4_kv_stage_s_tok(hkv);
    const size_t k_plane = (size_t)kQ4KvStageBlockTokens * k_tok;
    const size_t s_plane = (size_t)kQ4KvStageBlockTokens * s_tok;
    const size_t local = (size_t)(tok0 & (kQ4KvStageBlockTokens - 1));
    const size_t kb = (size_t)ntok * k_tok;
    const size_t sb = (size_t)ntok * s_tok;
    std::memcpy(stage, block + local * k_tok, kb);
    std::memcpy(stage + kb, block + k_plane + local * k_tok, kb);
    std::memcpy(stage + 2 * kb, block + 2 * k_plane + local * s_tok, sb);
    std::memcpy(stage + 2 * kb + sb, block + 2 * k_plane + s_plane + local * s_tok, sb);
}

inline void q4_kv_stage_scatter_slice(const uint8_t* stage, uint8_t* slot, int hkv, int tok0, int ntok) {
    const size_t k_tok = q4_kv_stage_k_tok(hkv);
    const size_t s_tok = q4_kv_stage_s_tok(hkv);
    const size_t k_plane = (size_t)kQ4KvStageBlockTokens * k_tok;
    const size_t s_plane = (size_t)kQ4KvStageBlockTokens * s_tok;
    const size_t local = (size_t)(tok0 & (kQ4KvStageBlockTokens - 1));
    const size_t kb = (size_t)ntok * k_tok;
    const size_t sb = (size_t)ntok * s_tok;
    std::memcpy(slot + local * k_tok, stage, kb);
    std::memcpy(slot + k_plane + local * k_tok, stage + kb, kb);
    std::memcpy(slot + 2 * k_plane + local * s_tok, stage + 2 * kb, sb);
    std::memcpy(slot + 2 * k_plane + s_plane + local * s_tok, stage + 2 * kb + sb, sb);
}

inline void q4_kv_stage_group_set(uint64_t* mask, int group) {
    mask[group >> 6] |= (1ull << (group & 63));
}

inline bool q4_kv_stage_group_on(const uint64_t* mask, int group) {
    return ((mask[group >> 6] >> (group & 63)) & 1ull) != 0;
}

struct Q4KvClockSlot {
    uint8_t ref = 0;
    uint8_t used = 0;
};

// Same CLOCK walk as the host decode cache: unused slot first, then clear ref bits.
// Slot needs .ref and .used so the engine cache record can use this walk directly.
template <typename Slot>
inline int q4_kv_clock_pick(Slot* slots, int n, int& hand) {
    if (n <= 0) return 0;
    for (int s = 0; s < n; ++s) {
        if (!slots[s].used) return s;
    }
    for (int step = 0; step < n * 2; ++step) {
        const int s = hand;
        hand = (hand + 1) % n;
        if (slots[s].ref) {
            slots[s].ref = 0;
            continue;
        }
        return s;
    }
    return hand;
}

}  // namespace xe2
