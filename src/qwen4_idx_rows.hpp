// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Query rows per prefill QSA indexer launch (qwen4_qsa_indexer_score_xmx_bf16 + qwen4_qsa_topk512_select) and the size
// of the FP32 score buffer they share. Pure host logic, so a CPU test covers it (tests/test_qwen4_idx_rows_cpu.cpp).
#include <algorithm>
#include <cstddef>

namespace xe2 {

// [rows, score_stride] FP32 scores stay within this many bytes, so topk512 reads them from B70's 24 MiB L2.
inline constexpr size_t kIdxScoreL2Bytes = 12u << 20;

// Floats in d_idx_scores_ for max_batch rows of max_groups compressed groups: min(max_batch, 128) rows as before, and
// for max_batch > 128 at least kIdxScoreL2Bytes, never more than max_batch rows.
inline size_t qwen4_idx_scores_floats(int max_batch, size_t max_groups) {
    return std::min((size_t)max_batch * max_groups, std::max((size_t)128 * max_groups, kIdxScoreL2Bytes / sizeof(float)));
}

// Rows per launch. Decode keeps 128. Prefill keeps the old fixed tile (128, 64 above stride 24576, 32 above 49152) as a
// floor and takes up to M rows that fit kIdxScoreL2Bytes: 1536 at score_stride 2048 (an 8K context). With M <= max_batch
// and score_stride <= max_groups, min(q_tile, M) rows always fit qwen4_idx_scores_floats(max_batch, max_groups).
inline int qwen4_idx_q_tile(int M, bool prefill, int score_stride) {
    int q_tile = 128;
    if (prefill) {
        if (score_stride > 49152) q_tile = 32;
        else if (score_stride > 24576) q_tile = 64;
        q_tile = std::max(q_tile, (int)std::min(kIdxScoreL2Bytes / sizeof(float) / (size_t)score_stride, (size_t)M));
    }
    return q_tile;
}

enum class Q4IdxScorePath {
    F32,   // short-context f32 kernel
    Xmx,   // xmx bf16 kernel (M=1 order on non-DG2; DG2 FMA shim)
    Exact, // DG2 SIMT kernel reproducing the FMA-shim order
    Nb4,   // prefill 4-block grouping (DG2 builds use native SG8 DPAS; not strict M=1 order)
};

// Kernel used for one QSA indexer score tile. Strict exact-row steps (batch suffix EXACT/FAST_EXACT
// and verify rows) keep the serial M=1 score arithmetic: when a fast-exact chunk exceeds the decode
// row budget it must not take the nb4 prefill shortcut, whose native SG8 DPAS accumulation can differ
// from the M=1 FMA order by 1 ULP and flip rare top-512 selections.
inline Q4IdxScorePath qwen4_idx_score_path(int M, int step_decode_rows, bool exact_m1,
                                           bool has_exact, bool has_nb4, int score_stride) {
    if (exact_m1 && M > step_decode_rows) {
        return has_exact ? Q4IdxScorePath::Exact : Q4IdxScorePath::Xmx;
    }
    if (M > step_decode_rows && has_nb4) return Q4IdxScorePath::Nb4;
    if (has_exact && M <= step_decode_rows && score_stride >= 1024) return Q4IdxScorePath::Exact;
    if (M > step_decode_rows || score_stride >= 1024) return Q4IdxScorePath::Xmx;
    return Q4IdxScorePath::F32;
}

// Fused QSA indexer pool+Q/K kernel is limited to 60 rows so the raw-K ring read for a
// straddling group stays disjoint from the slice's writes mod 64. Strict exact rows use it
// in <=60-row slices even above 60 rows so their Q norm keeps the same two-level reduction
// as serial M=1 instead of qk_prep's explicit four-term sum.
inline constexpr int kQ4IdxFusedPoolMaxRows = 60;
inline bool qwen4_idx_pool_use_fused_rows(int m_idx, bool exact_m1, bool tree_idx_split, bool has_fused) {
    return has_fused && (m_idx <= kQ4IdxFusedPoolMaxRows || (exact_m1 && !tree_idx_split));
}

} // namespace xe2
