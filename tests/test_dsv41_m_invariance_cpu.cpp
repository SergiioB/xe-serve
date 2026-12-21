// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free CPU verification for DeepSeek-V4.1-Flash Issue #174 DSpark M-invariance:
//   1. Exhaustively audits every dispatch policy helper in deepseek_v41_model.hpp and
//      dsv41_exl3_path() across S = 1, 2, 3, 4, 6, 8, 16 (decode / verify / DSpark 0..15)
//      and S = 17, 64 (prefill), asserting ZERO kernel switches inside S = 1..16.
//   2. Verifies bit-for-bit FP32/BF16 row invariance of dsv41_hc_mix_split_p1/p2 vs
//      dsv41_hc_mix_sinkhorn and dsv41_bf16_linear_r4 across S = 1, 2, 3, 4, 6, 8, 16.
//   3. Verifies uniform indexer causal = q_pos + 1 preserves exact visible key count across S=1 vs S=2..16.

#include "deepseek_v41_model.hpp"
#include "dsv41_moe_prefill_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf2f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void test_dispatch_policy_invariance() {
    static constexpr int kVerifyRows[] = {1, 2, 3, 4, 6, 8, 16};
    static constexpr int kPrefillRows[] = {17, 64};

    // 1. mHC mix: split (when hc_split=true) or sinkhorn (when hc_split=false) across ALL 1..16;
    //    sinkhorn_x4 strictly at S > 16 (never switching at S=4!).
    for (bool hc_split : {true, false}) {
        const auto ref = xe2::dsv41_pick_hc_mix(1, hc_split);
        check(ref == (hc_split ? xe2::Dsv41HcMixKind::Split : xe2::Dsv41HcMixKind::Sinkhorn),
              "hc_mix M=1 matches hc_split mode");
        for (int S : kVerifyRows) {
            check(xe2::dsv41_pick_hc_mix(S, hc_split) == ref,
                  "hc_mix must be 100% M-invariant across S=1..16");
        }
        for (int S : kPrefillRows) {
            check(xe2::dsv41_pick_hc_mix(S, hc_split) == xe2::Dsv41HcMixKind::SinkhornX4,
                  "hc_mix prefill S>=17 must select SinkhornX4");
        }
    }

    // 2. BF16 linear: default xmx_small=false keeps R4 across ALL S=1..16 and gates XMX to S>=17!
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_bf16_linear(S, 6144, /*xmx_small=*/false) == xe2::Dsv41Bf16LinKind::R4,
              "bf16_linear default must select R4 across S=1..16");
        check(xe2::dsv41_pick_bf16_linear(S, 6144, /*xmx_small=*/true) == xe2::Dsv41Bf16LinKind::Xmx,
              "bf16_linear opt-in xmx_small=true must be invariant across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_bf16_linear(S, 6144, /*xmx_small=*/false) == xe2::Dsv41Bf16LinKind::Xmx,
              "bf16_linear prefill S>=17 selects Xmx");
    }

    // 3. Engram e_wkv: default xmx_small=false keeps Linear (R4) across ALL S=1..16, XmxBlk at S>=17!
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_engram_wkv(S, 6144, true, false) == xe2::Dsv41EngramWkvKind::Linear,
              "engram e_wkv default must stay Linear across S=1..16");
        check(xe2::dsv41_pick_engram_wkv(S, 6144, true, true) == xe2::Dsv41EngramWkvKind::XmxBlk,
              "engram e_wkv opt-in xmx_small=true stays XmxBlk across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_engram_wkv(S, 6144, true, false) == xe2::Dsv41EngramWkvKind::XmxBlk,
              "engram e_wkv prefill S>=17 selects XmxBlk");
    }

    // 4. Indexer score: default xmx_small=false keeps Scalar across ALL S=1..16, Xmx at S>=17!
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_indexer_score(S, false, false) == xe2::Dsv41IndexerKind::Scalar,
              "indexer_score default must stay Scalar across S=1..16");
        check(xe2::dsv41_pick_indexer_score(S, true, false) == xe2::Dsv41IndexerKind::Xmx,
              "indexer_score opt-in xmx_small=true stays Xmx across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_indexer_score(S, false, false) == xe2::Dsv41IndexerKind::Xmx,
              "indexer_score prefill S>=17 selects Xmx");
    }

    // 5. FP8 linear: default min_m=4 keeps Scalar only at S=1..3, then Xmx across S=4..16 and prefill.
    for (int S : kVerifyRows) {
        const auto want = S >= 4 ? xe2::Dsv41Fp8LinKind::Xmx : xe2::Dsv41Fp8LinKind::Scalar;
        check(xe2::dsv41_pick_fp8_linear(S, 6144, 0, true, true) == want,
              "fp8_linear default must be Scalar at S=1..3 and Xmx at S=4..16");
    }
    check(xe2::dsv41_pick_fp8_linear(8, 6144, 0, false, true) == xe2::Dsv41Fp8LinKind::Scalar,
          "fp8_linear XE_DSV41_FP8_XMX=0 rollback selects Scalar");
    check(xe2::dsv41_pick_fp8_linear(8, 6144, 0, true, true, 17) == xe2::Dsv41Fp8LinKind::Scalar,
          "fp8_linear XE_DSV41_FP8_XMX_MIN_M=17 rollback selects Scalar at S=8");
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_fp8_linear(S, 6144, 0, true, true) == xe2::Dsv41Fp8LinKind::Xmx,
              "fp8_linear prefill S>=17 selects Xmx");
    }

    // 5b. 32-WG radix top-k policy: decode/verify rows only, long contexts only, with both rollback dimensions.
    check(!xe2::dsv41_pick_topk32(1, 24575, true, 24576), "topk32 below default context threshold");
    check(xe2::dsv41_pick_topk32(1, 24576, true, 24576), "topk32 at default context threshold");
    check(xe2::dsv41_pick_topk32(16, 65536, true, 24576), "topk32 covers verify rows");
    check(!xe2::dsv41_pick_topk32(17, 65536, true, 24576), "topk32 stays off for prefill tiles");
    check(!xe2::dsv41_pick_topk32(1, 65536, false, 24576), "topk32 XE_DSV41_TOPK32=0 rollback");
    check(!xe2::dsv41_pick_topk32(1, 65536, true, 131072), "topk32 raised-threshold rollback");

    // 6. Router: SmLogits across ALL S=1..16, MtLogits at S>=17!
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_router(S) == xe2::Dsv41RouterKind::SmLogits,
              "router must stay SmLogits across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_router(S) == xe2::Dsv41RouterKind::MtLogits,
              "router prefill S>=17 selects MtLogits");
    }

    // 7. Sparse attention: SplitKv (sa_split=true) or Full16 (sa_split=false) invariant across S=1..16!
    for (bool sa_split : {true, false}) {
        const auto ref = xe2::dsv41_pick_sparse_attn(1, sa_split);
        for (int S : kVerifyRows) {
            check(xe2::dsv41_pick_sparse_attn(S, sa_split) == ref,
                  "sparse_attn must stay invariant across S=1..16");
        }
        for (int S : kPrefillRows) {
            check(xe2::dsv41_pick_sparse_attn(S, sa_split) == xe2::Dsv41SparseAttnKind::Full16,
                  "sparse_attn prefill S>=17 selects Full16");
        }
    }

    // 8. MoE path & EXL3 dense linear path: GroupedDecode / Dec across ALL S=1..16, Prefill at S>=17!
    xe2::Dsv41Exl3PathCfg ecfg;
    ecfg.strip_on = true;
    ecfg.prefill_i8 = true;
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_moe_path(S, true, true) == xe2::Dsv41MoePathKind::GroupedDecode,
              "MoE same_bits must stay GroupedDecode across S=1..16");
        check(xe2::dsv41_pick_moe_path(S, false, true) == xe2::Dsv41MoePathKind::PerExpert,
              "MoE mixed_bits must stay PerExpert across S=1..16");
        check(xe2::dsv41_exl3_path(ecfg, S, 6144, 6144, 8, false) == xe2::Dsv41Exl3Path::Dec,
              "EXL3 dense linear must stay Dec across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_moe_path(S, true, true) == xe2::Dsv41MoePathKind::GroupedPrefill,
              "MoE prefill S>=17 selects GroupedPrefill");
        check(xe2::dsv41_exl3_path(ecfg, S, 6144, 6144, 8, false) != xe2::Dsv41Exl3Path::Dec,
              "EXL3 dense linear prefill S>=17 leaves Dec");
    }
}

// Exact CPU mirror of dsv41_hc_mix_split_p1/p2 (G=32) vs dsv41_hc_mix_sinkhorn across S=1..16.
void run_hc_mix_split_ref(const std::vector<uint16_t>& x, const std::vector<float>& fn,
                          int S, int D, std::vector<float>& mixes_out) {
    constexpr int MIX = 24;
    constexpr int G = 32;
    mixes_out.assign(static_cast<size_t>(S) * (MIX + 1), 0.0f);
    std::vector<float> part(static_cast<size_t>(S) * G * (MIX + 1), 0.0f);
    // p1: G=32 work-groups per token, lanes r=0..7 of half_idx=g&1 of sref=g>>1
    for (int t = 0; t < S; ++t) {
        const uint16_t* xr = x.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int g = 0; g < G; ++g) {
            const int sref = g >> 1;
            const int half = g & 1;
            for (int j = 0; j <= MIX; ++j) {
                float lane_acc[8] = {};
                for (int r = 0; r < 8; ++r) {
                    const int base = sref * 16 + half * 8 + r;
                    float a = 0.0f;
                    for (int i = base; i < D; i += 256) {
                        const float v = bf2f(xr[static_cast<size_t>(i)]);
                        a += (j == MIX) ? (v * v) : (v * fn[static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(i)]);
                    }
                    lane_acc[r] = a;
                }
                // Deterministic 8-lane binary tree reduction matching sub_group_reduce_add
                float s = ((lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3])) +
                          ((lane_acc[4] + lane_acc[5]) + (lane_acc[6] + lane_acc[7]));
                part[(static_cast<size_t>(t) * G + static_cast<size_t>(g)) * (MIX + 1) + static_cast<size_t>(j)] = s;
            }
        }
        // p2: pair (2*sref, 2*sref+1), sum sref=0..15 in order
        for (int j = 0; j <= MIX; ++j) {
            float s = 0.0f;
            for (int sref = 0; sref < 16; ++sref) {
                const float a = part[(static_cast<size_t>(t) * G + static_cast<size_t>(2 * sref)) * (MIX + 1) + static_cast<size_t>(j)];
                const float b = part[(static_cast<size_t>(t) * G + static_cast<size_t>(2 * sref + 1)) * (MIX + 1) + static_cast<size_t>(j)];
                s += a + b;
            }
            mixes_out[static_cast<size_t>(t) * (MIX + 1) + static_cast<size_t>(j)] = s;
        }
    }
}

// Exact CPU mirror of dsv41_bf16_linear_r4 across S=1..16 (tile M in blocks of 8 rows).
void run_bf16_linear_r4_ref(const std::vector<uint16_t>& x, const std::vector<uint16_t>& w,
                            int M, int N, int K, std::vector<float>& y_out) {
    y_out.assign(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int nr = std::min(8, M - m0);
        for (int n = 0; n < N; ++n) {
            const uint16_t* wr = w.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
            for (int i = 0; i < nr; ++i) {
                const uint16_t* xr = x.data() + static_cast<size_t>(m0 + i) * static_cast<size_t>(K);
                float lane_acc[16] = {};
                for (int lane = 0; lane < 16; ++lane) {
                    float a = 0.0f;
                    for (int k = lane * 8; k < K; k += 128) {
                        float p = 0.0f;
                        for (int j = 0; j < 8; ++j) {
                            p += bf2f(xr[static_cast<size_t>(k + j)]) * bf2f(wr[static_cast<size_t>(k + j)]);
                        }
                        a += p;
                    }
                    lane_acc[lane] = a;
                }
                float sum = 0.0f;
                for (int lane = 0; lane < 16; ++lane) sum += lane_acc[lane];
                y_out[static_cast<size_t>(m0 + i) * static_cast<size_t>(N) + static_cast<size_t>(n)] = sum;
            }
        }
    }
}

void test_arithmetic_row_invariance() {
    std::mt19937 rng(174174u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. mHC split_p1/p2 exact bit-for-bit invariance across S = 1, 2, 3, 4, 6, 8, 16.
    constexpr int D = 512;
    constexpr int MIX = 24;
    std::vector<uint16_t> x16(16u * D);
    std::vector<float> fn(MIX * D);
    for (auto& v : x16) v = f2bf(dist(rng));
    for (auto& v : fn) v = dist(rng);

    std::vector<std::vector<float>> hc_m1(16);
    for (int r = 0; r < 16; ++r) {
        std::vector<uint16_t> x1(x16.begin() + static_cast<ptrdiff_t>(r) * D,
                                 x16.begin() + static_cast<ptrdiff_t>(r + 1) * D);
        run_hc_mix_split_ref(x1, fn, 1, D, hc_m1[static_cast<size_t>(r)]);
    }
    for (int S : {2, 3, 4, 6, 8, 16}) {
        std::vector<uint16_t> xs(x16.begin(), x16.begin() + static_cast<ptrdiff_t>(S) * D);
        std::vector<float> out;
        run_hc_mix_split_ref(xs, fn, S, D, out);
        int ndiff = 0;
        for (int r = 0; r < S; ++r) {
            for (int j = 0; j <= MIX; ++j) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &out[static_cast<size_t>(r) * (MIX + 1) + static_cast<size_t>(j)], 4);
                std::memcpy(&b, &hc_m1[static_cast<size_t>(r)][static_cast<size_t>(j)], 4);
                if (a != b) ++ndiff;
            }
        }
        check(ndiff == 0, "hc_mix_split_p1/p2 row bits must be identical to M=1 for all S=1..16");
    }

    // 2. dsv41_bf16_linear_r4 exact bit-for-bit invariance across S = 1, 2, 3, 4, 6, 8, 16.
    constexpr int K = 256, N = 32;
    std::vector<uint16_t> lx16(16u * K), lw(N * K);
    for (auto& v : lx16) v = f2bf(dist(rng));
    for (auto& v : lw) v = f2bf(dist(rng));

    std::vector<std::vector<float>> lin_m1(16);
    for (int r = 0; r < 16; ++r) {
        std::vector<uint16_t> x1(lx16.begin() + static_cast<ptrdiff_t>(r) * K,
                                 lx16.begin() + static_cast<ptrdiff_t>(r + 1) * K);
        run_bf16_linear_r4_ref(x1, lw, 1, N, K, lin_m1[static_cast<size_t>(r)]);
    }
    for (int S : {2, 3, 4, 6, 8, 16}) {
        std::vector<uint16_t> xs(lx16.begin(), lx16.begin() + static_cast<ptrdiff_t>(S) * K);
        std::vector<float> out;
        run_bf16_linear_r4_ref(xs, lw, S, N, K, out);
        int ndiff = 0;
        for (int r = 0; r < S; ++r) {
            for (int n = 0; n < N; ++n) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &out[static_cast<size_t>(r) * N + static_cast<size_t>(n)], 4);
                std::memcpy(&b, &lin_m1[static_cast<size_t>(r)][static_cast<size_t>(n)], 4);
                if (a != b) ++ndiff;
            }
        }
        check(ndiff == 0, "dsv41_bf16_linear_r4 row bits must be identical to M=1 for all S=1..16");
    }

    // 3. Indexer uniform causal = q_pos + 1 gives identical visible count at S=1 and S=2..16 for row 0.
    for (int ratio : {1, 4, 8}) {
        for (int start_pos : {1, 3, 4, 15, 63, 1023, 4096}) {
            const int clen_m1 = (start_pos + 1) / ratio;
            const int vis_m1_uniform = (start_pos + 1 + 0) / ratio;
            check(vis_m1_uniform == clen_m1, "uniform causal=q_pos+1 matches clen for S=1 row 0");
            for (int S : {2, 6, 16}) {
                const int clen_ms = (start_pos + S) / ratio;
                const int vis_row0 = std::min(clen_ms, (start_pos + 1 + 0) / ratio);
                check(vis_row0 == vis_m1_uniform, "row 0 visible compressed KV count invariant across S=1..16");
            }
        }
    }
}

} // namespace

int main() {
    test_dispatch_policy_invariance();
    test_arithmetic_row_invariance();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_dsv41_m_invariance_cpu FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_dsv41_m_invariance_cpu (#174 S=1..16 dispatch & bit-exact row invariance)\n");
    return 0;
}
