// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-built EXL3 MoE slab grouping / un-permutation planner and native EXL3 lm_head
// dispatch-mode helper for Mistral 5 / NemoChonk.
//
// Pure host C++20, free of Level-Zero dependencies.

#include "qwen4_exl3.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace xe2 {

// =========================================================================
// Host-Built Slab Grouping & Un-Permutation Planner (sorted -> mk order)
// =========================================================================

struct Exl3NcMoeWaveGroupPlan {
    int n_pairs = 0;

    // Split into Dec (<= 16 rows/group), I8 (1..128 rows/tile), and optional Strip (>= min_strip_rows/expert).
    std::vector<int32_t> dec_tok;
    std::vector<int32_t> dec_slot;
    std::vector<int32_t> dec_grp;     // [3 * n_dec_grp]: (slot, row0, rows in 1..16)
    int n_dec_pairs = 0;
    int n_dec_grp = 0;

    std::vector<int32_t> q_tok;       // INT8 (I8 + Strip) pair token indices [0..n_q_pairs)
    std::vector<int32_t> q_slot;      // INT8 pair slab slots [0..n_q_pairs)
    std::vector<int32_t> i8_tiles;    // [3 * n_i8_tiles]: (slot, row0, rows in 1..128)
    int n_q_pairs = 0;
    int n_i8_tiles = 0;

    std::vector<int32_t> strip_items; // [n_strip_items]: slab slot per distinct Strip expert
    std::vector<int32_t> strip_rt;    // [4 * n_strip_rt]: (item, slot, row0, rows in 1..strip_wg_tile_m)
    int n_strip_items = 0;
    int n_strip_rt = 0;

    // Row positions of dec/q pairs inside wave output [0..n_pairs) (in sorted order):
    //   dec outputs occupy [0, n_dec_pairs), q outputs occupy [n_dec_pairs, n_pairs).
    std::vector<int32_t> sorted_mk;   // [n_pairs] original mk for each row of wave output

    // Reusable planner scratch (zero per-wave heap allocations on decode/prefill hot path).
    struct SliceItem { int sl; int base; int count; };
    std::vector<SliceItem> scratch_slices;
    std::vector<size_t> scratch_dec_idx;
    std::vector<size_t> scratch_i8_idx;
    std::vector<size_t> scratch_strip_idx;

    void clear() noexcept {
        n_pairs = n_dec_pairs = n_dec_grp = n_q_pairs = n_i8_tiles = n_strip_items = n_strip_rt = 0;
        dec_tok.clear();
        dec_slot.clear();
        dec_grp.clear();
        q_tok.clear();
        q_slot.clear();
        i8_tiles.clear();
        strip_items.clear();
        strip_rt.clear();
        sorted_mk.clear();
    }
};

// Splits one wave of active (expert_id, vram_slot) pairs into chunks holding at most `max_pairs` pairs
// (and at most `max_strip_items` Strip experts per chunk), fills `inv_pmk[mk] = sorted_base + row` across
// all chunks so a single nc_moe_gather_bf16 restores mk order, and invokes `on_chunk(plan, chunk_sorted_base, is_last)`.
// Returns total pairs produced across all chunks.
template <typename ChunkFn>
inline int exl3_nc_plan_moe_wave_chunks(const std::vector<std::pair<int, int>>& exp_slots,
                                        const std::vector<int32_t>& exp_counts,
                                        const std::vector<int32_t>& exp_offs,
                                        const std::vector<int32_t>& exp_mk,
                                        const std::vector<int32_t>& exp_tok,
                                        int sorted_base, int32_t* inv_pmk,
                                        int max_pairs,
                                        bool allow_i8, bool allow_strip,
                                        int min_strip_rows, int max_strip_items,
                                        int strip_wg_tile_m,
                                        Exl3NcMoeWaveGroupPlan& plan,
                                        ChunkFn&& on_chunk) {
    if (exp_slots.empty() || max_pairs <= 0) return 0;
    auto& slices = plan.scratch_slices;
    slices.clear();
    for (const auto& es : exp_slots) {
        const int c = exp_counts[static_cast<size_t>(es.first)];
        const int base = exp_offs[static_cast<size_t>(es.first)];
        for (int off = 0; off < c; off += max_pairs) {
            slices.push_back({es.second, base + off, std::min(max_pairs, c - off)});
        }
    }
    int produced = 0;
    size_t s0 = 0;
    auto& dec_idx = plan.scratch_dec_idx;
    auto& i8_idx = plan.scratch_i8_idx;
    auto& strip_idx = plan.scratch_strip_idx;
    while (s0 < slices.size()) {
        size_t s1 = s0;
        int acc = 0;
        while (s1 < slices.size()) {
            if (s1 > s0 && acc + slices[s1].count > max_pairs) break;
            acc += slices[s1].count;
            ++s1;
        }
        plan.clear();
        plan.n_pairs = acc;
        plan.sorted_mk.reserve(static_cast<size_t>(acc));
        dec_idx.clear();
        i8_idx.clear();
        strip_idx.clear();
        for (size_t si = s0; si < s1; ++si) {
            const int c = slices[si].count;
            if (allow_i8 && c > 16) {
                if (allow_strip && c >= min_strip_rows && static_cast<int>(strip_idx.size()) < max_strip_items) {
                    strip_idx.push_back(si);
                } else {
                    i8_idx.push_back(si);
                }
            } else {
                dec_idx.push_back(si);
            }
        }
        for (size_t si : dec_idx) {
            const auto& sc = slices[si];
            const int row0 = plan.n_dec_pairs;
            for (int i = 0; i < sc.count; ++i) {
                const int mk = exp_mk[static_cast<size_t>(sc.base + i)];
                const int tok = exp_tok[static_cast<size_t>(sc.base + i)];
                if (inv_pmk) inv_pmk[mk] = sorted_base + produced + static_cast<int>(plan.sorted_mk.size());
                plan.dec_tok.push_back(tok);
                plan.dec_slot.push_back(sc.sl);
                plan.sorted_mk.push_back(mk);
            }
            plan.n_dec_pairs += sc.count;
            for (int off = 0; off < sc.count; off += 16) {
                plan.dec_grp.push_back(sc.sl);
                plan.dec_grp.push_back(row0 + off);
                plan.dec_grp.push_back(std::min(16, sc.count - off));
                ++plan.n_dec_grp;
            }
        }
        for (size_t si : i8_idx) {
            const auto& sc = slices[si];
            const int qrow0 = plan.n_q_pairs;
            for (int i = 0; i < sc.count; ++i) {
                const int mk = exp_mk[static_cast<size_t>(sc.base + i)];
                const int tok = exp_tok[static_cast<size_t>(sc.base + i)];
                if (inv_pmk) inv_pmk[mk] = sorted_base + produced + static_cast<int>(plan.sorted_mk.size());
                plan.q_tok.push_back(tok);
                plan.q_slot.push_back(sc.sl);
                plan.sorted_mk.push_back(mk);
            }
            plan.n_q_pairs += sc.count;
            for (int off = 0; off < sc.count; off += 128) {
                plan.i8_tiles.push_back(sc.sl);
                plan.i8_tiles.push_back(qrow0 + off);
                plan.i8_tiles.push_back(std::min(128, sc.count - off));
                ++plan.n_i8_tiles;
            }
        }
        for (size_t si : strip_idx) {
            const auto& sc = slices[si];
            const int qrow0 = plan.n_q_pairs;
            const int item = plan.n_strip_items++;
            plan.strip_items.push_back(sc.sl);
            for (int i = 0; i < sc.count; ++i) {
                const int mk = exp_mk[static_cast<size_t>(sc.base + i)];
                const int tok = exp_tok[static_cast<size_t>(sc.base + i)];
                if (inv_pmk) inv_pmk[mk] = sorted_base + produced + static_cast<int>(plan.sorted_mk.size());
                plan.q_tok.push_back(tok);
                plan.q_slot.push_back(sc.sl);
                plan.sorted_mk.push_back(mk);
            }
            plan.n_q_pairs += sc.count;
            for (int off = 0; off < sc.count; off += strip_wg_tile_m) {
                plan.strip_rt.push_back(item);
                plan.strip_rt.push_back(sc.sl);
                plan.strip_rt.push_back(qrow0 + off);
                plan.strip_rt.push_back(std::min(strip_wg_tile_m, sc.count - off));
                ++plan.n_strip_rt;
            }
        }
        on_chunk(plan, sorted_base + produced, s1 >= slices.size());
        produced += acc;
        s0 = s1;
    }
    return produced;
}

// Convenience single-wave planner for small batches / unit tests (wraps exl3_nc_plan_moe_wave_chunks).
inline Exl3NcMoeWaveGroupPlan exl3_nc_plan_moe_wave(const int32_t* host_ids, int M, int TK, int E,
                                                    const int32_t* smap, int sorted_base,
                                                    int32_t* inv_pmk,
                                                    bool allow_i8,
                                                    bool allow_strip,
                                                    int min_strip_rows = 256,
                                                    int max_strip_items = 4,
                                                    int strip_wg_tile_m = 256) {
    Exl3NcMoeWaveGroupPlan p;
    const int total_mk = M * TK;
    if (total_mk <= 0 || E <= 0 || !host_ids || !smap) return p;

    std::vector<int32_t> counts(static_cast<size_t>(E), 0);
    std::vector<int> touched;
    touched.reserve(static_cast<size_t>(std::min(E, total_mk)));
    for (int mk = 0; mk < total_mk; ++mk) {
        const int32_t e = host_ids[mk];
        if (e >= 0 && e < E && smap[e] >= 0) {
            if (counts[static_cast<size_t>(e)] == 0) touched.push_back(e);
            ++counts[static_cast<size_t>(e)];
        }
    }
    if (touched.empty()) return p;

    std::vector<int32_t> offs(static_cast<size_t>(E), 0);
    std::vector<std::pair<int, int>> exp_slots;
    exp_slots.reserve(touched.size());
    int run = 0;
    for (int e : touched) {
        offs[static_cast<size_t>(e)] = run;
        run += counts[static_cast<size_t>(e)];
        exp_slots.push_back({e, smap[e]});
    }
    std::vector<int32_t> cur = offs;
    std::vector<int32_t> exp_mk(static_cast<size_t>(run));
    std::vector<int32_t> exp_tok(static_cast<size_t>(run));
    for (int mk = 0; mk < total_mk; ++mk) {
        const int32_t e = host_ids[mk];
        if (e >= 0 && e < E && smap[e] >= 0) {
            const int pos = cur[static_cast<size_t>(e)]++;
            exp_mk[static_cast<size_t>(pos)] = mk;
            exp_tok[static_cast<size_t>(pos)] = mk / TK;
        }
    }
    (void)exl3_nc_plan_moe_wave_chunks(exp_slots, counts, offs, exp_mk, exp_tok,
                                       sorted_base, inv_pmk, run, allow_i8, allow_strip,
                                       min_strip_rows, max_strip_items, strip_wg_tile_m,
                                       p, [](const Exl3NcMoeWaveGroupPlan&, int, bool) {});
    return p;
}

// Returns true when inv_pmk[mk] == mk for every mk in [0, total_mk), allowing nc_moe_gather_bf16 to be skipped.
inline bool exl3_nc_inv_pmk_is_identity(const int32_t* inv_pmk, int total_mk) noexcept {
    if (!inv_pmk || total_mk <= 0) return true;
    for (int mk = 0; mk < total_mk; ++mk) {
        if (inv_pmk[mk] != mk) return false;
    }
    return true;
}

// =========================================================================
// Native EXL3 lm_head Helpers (Direct FP32 b8/b10/b12/b16 & 2-pass SK=1 FP32)
// =========================================================================

enum class Exl3NcLmHeadMode {
    Unsupported = 0,
    Direct = 1,       // exl3_mul1_lmhead_dec_b{8,10,12,16} -> direct FP32 output (0 partial scratch)
    SplitK1Pass = 2,  // exl3_mul1_dense_dec_sk_b{4..7,14} (SK=1) + reduce_f32 -> exact FP32 output
};

inline constexpr Exl3NcLmHeadMode nemochonk_exl3_lm_head_mode(int bits2, int full_K, int full_N,
                                                              int col_start, int col_cnt) noexcept {
    if (full_K <= 0 || (full_K & 127) != 0 || full_N <= 0 || (full_N & 127) != 0) {
        return Exl3NcLmHeadMode::Unsupported;
    }
    if (col_start < 0 || col_cnt <= 0 || (col_start & 127) != 0 || (col_cnt & 127) != 0 ||
        col_start > full_N - col_cnt) {
        return Exl3NcLmHeadMode::Unsupported;
    }
    if (exl3_lmhead_bits2_index(bits2) >= 0) {
        return Exl3NcLmHeadMode::Direct;
    }
    if (exl3_valid_bits2(bits2)) {
        return Exl3NcLmHeadMode::SplitK1Pass;
    }
    return Exl3NcLmHeadMode::Unsupported;
}

} // namespace xe2
