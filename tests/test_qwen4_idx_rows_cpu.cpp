// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU test for src/qwen4_idx_rows.hpp: rows per prefill QSA indexer launch and the score buffer they share.
//
// For every max_batch, max_seq and prefill shape the engine can produce:
//   - the buffer is the old size for max_batch <= 128 and never smaller;
//   - a launch never writes past the buffer (q_tile * score_stride <= floats);
//   - prefill never takes fewer rows than the old fixed tile, and takes more only within kIdxScoreL2Bytes;
//   - decode keeps 128 rows; the 8K-context prefill shape gets 1536 rows.
//
// Build from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_qwen4_idx_rows_cpu.cpp -o /tmp/test_qwen4_idx_rows_cpu
// Run:
//   /tmp/test_qwen4_idx_rows_cpu
#include "qwen4_idx_rows.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

using namespace xe2;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

int old_q_tile(bool prefill, int score_stride) {
    if (!prefill) return 128;
    return score_stride > 49152 ? 32 : score_stride > 24576 ? 64 : 128;
}

}  // namespace

int main() {
    int n = 0;
    for (int max_batch : {8, 64, 128, 129, 512, 1024, 2048, 4096, 8192, 16384}) {
        for (int max_seq : {4096, 8192, 32768, 131072, 262144, 1048576}) {
            const size_t max_g = (size_t)(max_seq + 3) / 4;
            const size_t floats = qwen4_idx_scores_floats(max_batch, max_g);
            const size_t old_floats = (size_t)std::min(max_batch, 128) * max_g;
            check(floats >= old_floats && (max_batch > 128 || floats == old_floats),
                  "buffer size max_batch=" + std::to_string(max_batch) + " max_seq=" + std::to_string(max_seq));
            ++n;
            for (int M = 1; M <= max_batch; M = M < 16 ? M + 1 : M * 2 + 1) {
                const bool prefill = M > 8;  // max_decode_batch_ = 8
                // Strides launch_qsa uses: bucket caps (512 .. 262144, clamped to max_g) and the prefill exact stride
                // min(max_g, max(64, round_up_64((pos + 1) / 4))).
                for (int stride0 : {1, 64, 512, 2048, 8192, 16384, 24576, 24640, 49152, 49216, 65536, 262144}) {
                    const int stride = (int)std::min<size_t>(max_g, (size_t)stride0);
                    const int q = qwen4_idx_q_tile(M, prefill, stride);
                    const int q_old = old_q_tile(prefill, stride);
                    const int rows = std::min(q, M);  // the launch loop never exceeds M rows
                    const std::string where = "max_batch=" + std::to_string(max_batch) + " max_seq=" + std::to_string(max_seq) +
                                              " M=" + std::to_string(M) + " stride=" + std::to_string(stride);
                    check((size_t)rows * stride <= floats, where + ": no overrun");
                    check(q >= q_old, where + ": never fewer rows than before");
                    check(q == q_old || (size_t)q * stride * sizeof(float) <= kIdxScoreL2Bytes, where + ": extra rows within L2 budget");
                    check(prefill || q == 128, where + ": decode keeps 128");
                    ++n;
                }
            }
        }
    }
    // The 8K-context prefill shape: M = 8192, max_seq 262144, exact stride 2048.
    check(qwen4_idx_q_tile(8192, true, 2048) == 1536, "8K context: 1536 rows per launch");

    // Strict exact-row indexer score dispatch: M above the decode budget with exact_m1 must never take
    // the nb4 prefill shortcut (SG8 DPAS vs M=1 FMA order), and falls back to Xmx when the exact kernel
    // is unavailable (non-DG2), matching serial M=1. Non-exact prefill keeps nb4 for speed.
    const auto path = [](int M, int decode, bool exact_m1, bool has_exact, bool has_nb4, int stride) {
        return qwen4_idx_score_path(M, decode, exact_m1, has_exact, has_nb4, stride);
    };
    check(path(1030, 8, true, true, true, 33024) == Q4IdxScorePath::Exact,
          "fast-exact M>decode stride>=1024 uses exact kernel");
    check(path(1030, 8, true, true, true, 512) == Q4IdxScorePath::Exact,
          "fast-exact M>decode stride<1024 still uses exact kernel (serial M=1 order)");
    check(path(1030, 8, true, false, true, 33024) == Q4IdxScorePath::Xmx,
          "fast-exact/KV-ZC M>decode without exact kernel uses Xmx, not nb4");
    check(path(1030, 8, false, true, true, 33024) == Q4IdxScorePath::Nb4,
          "fast prefill M>decode keeps nb4");
    check(path(1030, 8, false, false, true, 512) == Q4IdxScorePath::Nb4,
          "fast prefill M>decode keeps nb4 regardless of stride");
    check(path(8, 8, true, true, true, 2048) == Q4IdxScorePath::Exact,
          "exact_m1 decode rows use exact kernel at stride>=1024");
    check(path(8, 8, false, true, true, 2048) == Q4IdxScorePath::Exact,
          "decode rows use exact kernel at stride>=1024");
    check(path(8, 8, true, false, true, 2048) == Q4IdxScorePath::Xmx,
          "decode rows without exact kernel use Xmx");
    check(path(8, 8, false, true, true, 512) == Q4IdxScorePath::F32,
          "decode rows at stride<1024 use F32");
    check(path(8, 8, true, false, true, 512) == Q4IdxScorePath::F32,
          "decode rows without exact kernel at stride<1024 use F32");
    // KV-ZC host stream passes has_exact=false (covered above for strict rows); fast prefill keeps nb4.
    check(path(1030, 8, false, false, true, 33024) == Q4IdxScorePath::Nb4,
          "KV-ZC fast prefill keeps nb4");
    check(path(8, 8, false, false, true, 2048) == Q4IdxScorePath::Xmx,
          "KV-ZC decode stride>=1024 uses Xmx");
    check(path(8, 8, false, false, true, 512) == Q4IdxScorePath::F32,
          "KV-ZC decode stride<1024 uses F32");

    // Fused pool+Q/K dispatch: M<=60 always, and strict exact rows above 60 run in <=60-row slices
    // (tree split and non-exact prefill stay on the split qk_prep path).
    check(qwen4_idx_pool_use_fused_rows(1, false, false, true), "m_idx=1 uses fused pool");
    check(qwen4_idx_pool_use_fused_rows(60, false, false, true), "m_idx=60 uses fused pool");
    check(!qwen4_idx_pool_use_fused_rows(61, false, false, true), "non-exact m_idx=61 keeps split pool");
    check(qwen4_idx_pool_use_fused_rows(1030, true, false, true), "strict exact m_idx=1030 uses fused slices");
    check(!qwen4_idx_pool_use_fused_rows(1030, false, false, true), "fast prefill m_idx=1030 keeps split pool");
    check(!qwen4_idx_pool_use_fused_rows(1030, true, true, true), "tree verify keeps split pool");
    check(!qwen4_idx_pool_use_fused_rows(8, false, false, false), "missing fused kernel falls back to split");
    check(kQ4IdxFusedPoolMaxRows == 60, "fused pool slice cap is 60 rows");
    std::printf("%d shapes, %d checks passed, %d failed\n", n, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
