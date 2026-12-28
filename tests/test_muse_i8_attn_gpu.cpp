// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Muse Glimmer attention over the INT8 global KV: mg_gqa_prefill_i8_xmx_* / mg_gqa_splitkv_i8_xmx_*
// (INT8 DPAS for QK, FP16 DPAS for PV with per-(position, head) V scales folded into P), the
// mg_qk_norm_kv_i8_global{,_qkvg} K stores (whole-head amax/127 FP32 scale, rint codes), the
// mg_v_i8_store_range / _batch V stores (per-(position, head) FP32 scale), and the
// mg_gqa_splitkv_i8_xmx_batch_* multi-slot kernels.
//   1. Every output row is compared with a double-precision CPU reference over the dequantized INT8 values.
//   2. A verify row must have the same bytes for any M, any row offset and both work-group shapes (serial = verify).
//   3. Rows past the last position hold NaN scales and must not show up.
//   4. Tiny softmax weights must contribute even at 32K context.
//   5. Stores reproduce the FP64 amax/scale and codes (within 1) for K (RMSNormed) and V (raw).
//   6. Batch (two slots, distinct positions) matches the CPU reference per row.
//   7. With --time, wall time per attention call, averaged over four calls per sync.
// Attention tolerance is 1e-2 (FP16 PV, V dequantized unscaled with the per-token scale folded into P).
//
// g++ -std=c++20 -O2 -Isrc tests/test_muse_i8_attn_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_muse_i8_attn
// ./check_muse_i8_attn <kernel_directory> [device_index] [--time]

#include "l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

namespace {
constexpr int kHq = 32, kHkv = 2, kHd = 128, kGqa = kHq / kHkv;
constexpr int kLongContext = 32768;
constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)

uint16_t bf16(float f) { // round to nearest even
    uint32_t b;
    std::memcpy(&b, &f, 4);
    b += 0x7fffu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}
float from_bf16(uint16_t v) { const uint32_t b = uint32_t(v) << 16; float f; std::memcpy(&f, &b, 4); return f; }
struct SideK { // K: int8 codes [t][hkv][128], FP32 scale [t][hkv]
    std::vector<int8_t> q;
    std::vector<float> sc;
    uint8_t* dq = nullptr;
    float* dsc = nullptr;
    float at(int t, int hk, int d) const {
        return float(q[(size_t(t) * kHkv + hk) * kHd + d]) * sc[size_t(t) * kHkv + hk];
    }
};
struct SideV { // V: int8 codes [t][hkv][128], FP32 scale [t][hkv] per (position, head)
    std::vector<int8_t> q;
    std::vector<float> sc; // [rows]
    uint8_t* dq = nullptr;
    float* dsc = nullptr;
    float at(int t, int hk, int d) const {
        return float(q[(size_t(t) * kHkv + hk) * kHd + d]) * sc[size_t(t) * kHkv + hk];
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_directory> [device_index] [--time]\n", argv[0]);
        return 2;
    }
    const bool timing = std::string(argv[argc - 1]) == "--time";
    const int max_pos = timing ? 262144 : 6000, max_m = timing ? 1024 : 300;
    L0Runtime rt(argc > 2 && argv[2][0] != '-' ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "muse_glimmer_ops",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    auto mod128 = rt.load_module(argv[1], "muse_glimmer_ops_decode128",
                                 "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");
    auto pre8 = rt.get_kernel(mod, "mg_gqa_prefill_i8_xmx_d128");
    auto pre16 = rt.try_get_kernel(mod, "mg_gqa_prefill_i8_xmx_r16_d128");
    auto pre_bc32 = rt.try_get_kernel(mod, "mg_gqa_prefill_i8_xmx_r16_bc32_d128");
    auto ver8 = rt.try_get_kernel(mod, "mg_gqa_splitkv_i8_xmx_d128");
    auto ver16 = rt.try_get_kernel(mod, "mg_gqa_splitkv_i8_xmx_r16_d128");
    auto s2 = rt.get_kernel(mod128, "mg_gqa_splitkv_s2_bf16");
    auto qquant = rt.get_kernel(mod, "mg_q_quant_i8");
    auto bf_pre = rt.try_get_kernel(mod, "mg_gqa_prefill_xmx_d128");
    auto bf_ver = rt.try_get_kernel(mod, "mg_gqa_splitkv_xmx_d128");
    auto store = rt.get_kernel(mod128, "mg_qk_norm_kv_i8_global");
    auto store_qkvg = rt.get_kernel(mod128, "mg_qk_norm_kv_i8_global_qkvg");
    auto vstore = rt.get_kernel(mod128, "mg_v_i8_store_range");
    auto vstore_batch = rt.try_get_kernel(mod128, "mg_v_i8_store_batch");
    auto batch8 = rt.try_get_kernel(mod, "mg_gqa_splitkv_i8_xmx_batch_d128");
    auto batch16 = rt.try_get_kernel(mod, "mg_gqa_splitkv_i8_xmx_batch_r16_d128");
    if (!vstore_batch || !batch8 || !batch16) {
        std::fprintf(stderr, "[FAIL] batch INT8 kernels missing\n");
        return 1;
    }

    std::mt19937_64 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    const size_t rows = size_t(max_pos + max_m) * kHkv;
    SideK K;
    SideV V;
    std::uniform_int_distribution<int> code_dist(-127, 127);
    {
        K.q.resize(rows * kHd);
        for (auto& x : K.q) x = (int8_t)code_dist(rng);
        K.sc.resize(rows);
        // Realistic INT8 scales (amax/127 of bounded BF16 KV): |dequant| <= ~6.4, like Q4's range.
        for (auto& x : K.sc) x = 0.01f + 0.04f * uni(rng);
        const size_t capacity = std::max(rows, size_t(kLongContext) * kHkv);
        K.q.resize(capacity * kHd);
        K.sc.resize(capacity);
        K.dq = static_cast<uint8_t*>(rt.alloc_device(K.q.size(), 64));
        K.dsc = static_cast<float*>(rt.alloc_device(K.sc.size() * 4, 64));
        rt.h2d(K.dq, K.q.data(), K.q.size());
        rt.h2d(K.dsc, K.sc.data(), K.sc.size() * 4);
        rt.sync();
    }
    {
        V.q.resize(rows * kHd);
        for (auto& x : V.q) x = (int8_t)code_dist(rng);
        const size_t cap_rows = std::max(rows, size_t(kLongContext) * kHkv);
        V.q.resize(cap_rows * kHd);
        V.sc.resize(cap_rows); // one FP32 scale per (position, head)
        for (auto& x : V.sc) x = 0.01f + 0.04f * uni(rng);
        V.dq = static_cast<uint8_t*>(rt.alloc_device(V.q.size(), 64));
        V.dsc = static_cast<float*>(rt.alloc_device(V.sc.size() * 4, 64));
        rt.h2d(V.dq, V.q.data(), V.q.size());
        rt.h2d(V.dsc, V.sc.data(), V.sc.size() * 4);
        rt.sync();
    }
    std::vector<uint16_t> qh(size_t(max_m) * kHq * kHd);
    for (auto& x : qh) x = bf16(normal(rng) * 0.6f);
    auto* q = static_cast<uint16_t*>(rt.alloc_device(qh.size() * 2, 64));
    auto* o = static_cast<uint16_t*>(rt.alloc_device(qh.size() * 2, 64));
    const size_t parts = size_t(32) * kHq * 32; // batch test uses 18 rows
    auto* pm = static_cast<float*>(rt.alloc_device(parts * 4, 64));
    auto* pl = static_cast<float*>(rt.alloc_device(parts * 4, 64));
    auto* po = static_cast<float*>(rt.alloc_device(parts * kHd * 4, 64));
    rt.h2d(q, qh.data(), qh.size() * 2);
    auto* q_i8 = static_cast<uint8_t*>(rt.alloc_device(size_t(max_m) * kHq * kHd, 64));
    auto* q_sc = static_cast<float*>(rt.alloc_device(size_t(max_m) * kHq * 4, 64));
    rt.sync();

    // Uploads scales with NaN past row `end` (K and V, both per position).
    auto limit = [&](int end) {
        {
            std::vector<float> img = K.sc;
            std::fill(img.begin() + (long)std::min(img.size(), size_t(end) * kHkv), img.end(), std::nan(""));
            rt.h2d(K.dsc, img.data(), img.size() * 4);
            rt.sync();
        }
        {
            std::vector<float> img = V.sc;
            const size_t first_bad = size_t(end) * kHkv;
            std::fill(img.begin() + (long)std::min(img.size(), first_bad), img.end(), std::nan(""));
            rt.h2d(V.dsc, img.data(), img.size() * 4);
            rt.sync();
        }
    };
    enum Kind { Pre8, Pre16, PreBc32, Ver8, Ver16 };
    // q rows [m0, m0 + M) at positions pos .. pos + M - 1
    auto launch = [&](Kind k, int m0, int M, int pos) {
        // Q pre-quant for INT8-DPAS QK (head-major); M rows starting at m0.
        rt.launch(qquant, kHq, (uint32_t)M, 1, 64, 1, 1, q + size_t(m0) * kHq * kHd, q_i8, q_sc, M, kHq);
        const uint16_t* qp = q + size_t(m0) * kHq * kHd;
        if (k == Pre8 || k == Pre16 || k == PreBc32) {
            const int r = k == Pre8 ? 8 : 16;
            auto kern = k == Pre8 ? pre8 : (k == PreBc32 ? pre_bc32 : pre16);
            rt.launch(kern, (uint32_t)((M + r - 1) / r), kHkv, 1, (uint32_t)(32 * r), 1, 1,
                      q_i8, q_sc, K.dq, K.dsc, V.dq, V.dsc, o, M, kHq, kHkv, pos, kScale);
            return;
        }
        {
            const int r = k == Ver8 ? 8 : 16;
            rt.launch(k == Ver8 ? ver8 : ver16, (uint32_t)((M + r - 1) / r), kHkv, 32, (uint32_t)(32 * r), 1, 1,
                      q_i8, q_sc, K.dq, K.dsc, V.dq, V.dsc, pm, pl, po, M, kHq, kHkv, pos, kScale, 32);
        }
        rt.launch(s2, kHq, (uint32_t)M, 1, 16, 1, 1, pm, pl, po, o, M, kHq, 32);
    };
    std::vector<float> last_qd; // dequantized Q of the last run, [M, Hq, Hd]
    auto run = [&](Kind k, int m0, int M, int pos) {
        std::vector<uint16_t> out(size_t(M) * kHq * kHd, 0x7fc0);
        rt.h2d(o, out.data(), out.size() * 2);
        launch(k, m0, M, pos);
        rt.d2h(out.data(), o, out.size() * 2);
        std::vector<int8_t> qi(size_t(M) * kHq * kHd);
        std::vector<float> qs(size_t(M) * kHq);
        rt.d2h(qi.data(), q_i8, qi.size());
        rt.d2h(qs.data(), q_sc, qs.size() * 4);
        rt.sync();
        last_qd.assign(size_t(M) * kHq * kHd, 0.0f);
        for (int m = 0; m < M; ++m) for (int h = 0; h < kHq; ++h) {
            const float sc = qs[size_t(h) * M + m];
            // QK dequantizes Q to BF16 in-kernel (like mgx_q4_attn); model the rounding here.
            for (int d = 0; d < kHd; ++d) last_qd[(size_t(m) * kHq + h) * kHd + d] = from_bf16(bf16(float(qi[(size_t(h) * M + m) * kHd + d]) * sc));
        }
        return out;
    };

    if (timing) {
        // BF16 reference KV: dequantized INT8 codes (BF16-rounded), same Q/M/positions.
        std::vector<uint16_t> kb(rows * kHd), vb(rows * kHd);
        for (size_t r = 0; r < rows; ++r) {
            const int t = int(r / kHkv), hk = int(r % kHkv);
            for (int d = 0; d < kHd; ++d) {
                kb[r * kHd + d] = bf16(K.at(t, hk, d));
                vb[r * kHd + d] = bf16(V.at(t, hk, d));
            }
        }
        auto* dk_bf = static_cast<uint16_t*>(rt.alloc_device(kb.size() * 2, 64));
        auto* dv_bf = static_cast<uint16_t*>(rt.alloc_device(vb.size() * 2, 64));
        rt.h2d(dk_bf, kb.data(), kb.size() * 2);
        rt.h2d(dv_bf, vb.data(), vb.size() * 2);
        rt.sync();
        auto launch_bf = [&](bool pre, int m0, int M, int pos) {
            const uint16_t* qp = q + size_t(m0) * kHq * kHd;
            if (pre) {
                rt.launch(bf_pre, (uint32_t)((M + 7) / 8), kHkv, 1, 256, 1, 1,
                          qp, dk_bf, dv_bf, o, M, kHq, kHkv, pos, 0, 0, kScale);
            } else {
                rt.launch(bf_ver, (uint32_t)((M + 7) / 8), kHkv, 32, 256, 1, 1,
                          qp, dk_bf, dv_bf, pm, pl, po, M, kHq, kHkv, pos, 0, 0, kScale, 32);
                rt.launch(s2, kHq, (uint32_t)M, 1, 16, 1, 1, pm, pl, po, o, M, kHq, 32);
            }
        };
        limit(max_pos + max_m);
        const char* names[] = {"prefill r8", "prefill r16", "prefill bc32", "verify r8", "verify r16"};
        for (int pos : {2000, 27000, 60000, 120000}) {
            for (auto [k, M] : {std::pair{Pre8, 1024}, {Pre16, 1024}, {PreBc32, 1024}, {Ver8, 1}, {Ver8, 8}, {Ver16, 8}, {Ver8, 16}, {Ver16, 16}}) {
                if ((k == Pre16 && !pre16) || (k == PreBc32 && !pre_bc32) || (k == Ver8 && !ver8) || (k == Ver16 && !ver16)) continue;
                std::vector<double> t;
                for (int i = 0; i < 7; ++i) {
                    rt.sync();
                    const auto a = std::chrono::steady_clock::now();
                    for (int j = 0; j < 4; ++j) launch(k, 0, M, pos);
                    rt.sync();
                    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 4);
                }
                std::sort(t.begin(), t.end());
                std::printf("pos %6d  M %4d  %-12s %9.1f us  (min %.1f)\n", pos, M, names[k], t[3], t[0]);
            }
            if (bf_pre && bf_ver) {
                for (auto [pre, M] : {std::pair{true, 1024}, {false, 1}, {false, 8}, {false, 16}}) {
                    std::vector<double> t;
                    for (int i = 0; i < 7; ++i) {
                        rt.sync();
                        const auto a = std::chrono::steady_clock::now();
                        for (int j = 0; j < 4; ++j) launch_bf(pre, 0, M, pos);
                        rt.sync();
                        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 4);
                    }
                    std::sort(t.begin(), t.end());
                    std::printf("pos %6d  M %4d  %-12s %9.1f us  (min %.1f)\n", pos, M, pre ? "bf16 prefill" : "bf16 verify", t[3], t[0]);
                }
            }
        }
        // Depth-bucketed split-count sweep: verify (M=1, M=16) and split-KV-for-prefill
        // (M=1024) vs the dedicated prefill kernel, at deep positions.
        auto time_ns = [&](auto fn, const char* what, int pos, int M, int ns) {
            std::vector<double> t;
            for (int i = 0; i < 7; ++i) {
                rt.sync();
                const auto a = std::chrono::steady_clock::now();
                for (int j = 0; j < 4; ++j) fn();
                rt.sync();
                t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 4);
            }
            std::sort(t.begin(), t.end());
            std::printf("pos %6d  M %4d  %-28s %9.1f us  (min %.1f)\n", pos, M, what, t[3], t[0]);
        };
        auto* pm_s = static_cast<float*>(rt.alloc_device(size_t(24) * kHq * 128 * 4, 64));
        auto* pl_s = static_cast<float*>(rt.alloc_device(size_t(24) * kHq * 128 * 4, 64));
        auto* po_s = static_cast<float*>(rt.alloc_device(size_t(24) * kHq * 128 * kHd * 4, 64));
        for (int pos : {27000, 60000, 120000, 262144}) {
            limit(pos + 1024);
            for (int ns : {4, 8, 16, 32, 64, 128}) {
                time_ns([&] {
                    rt.launch(qquant, kHq, 1u, 1, 64, 1, 1, q, q_i8, q_sc, 1, kHq);
                    rt.launch(ver8, 1, kHkv, (uint32_t)ns, 256, 1, 1,
                              q_i8, q_sc, K.dq, K.dsc, V.dq, V.dsc, pm_s, pl_s, po_s, 1, kHq, kHkv, pos, kScale, ns);
                    rt.launch(s2, kHq, 1u, 1, 16, 1, 1, pm_s, pl_s, po_s, o, 1, kHq, ns);
                }, "verify M=1 r8", pos, 1, ns);
                time_ns([&] {
                    rt.launch(qquant, kHq, 16u, 1, 64, 1, 1, q, q_i8, q_sc, 16, kHq);
                    rt.launch(ver16, 1, kHkv, (uint32_t)ns, 512, 1, 1,
                              q_i8, q_sc, K.dq, K.dsc, V.dq, V.dsc, pm_s, pl_s, po_s, 16, kHq, kHkv, pos, kScale, ns);
                    rt.launch(s2, kHq, 16u, 1, 16, 1, 1, pm_s, pl_s, po_s, o, 16, kHq, ns);
                }, "verify M=16 r16", pos, 16, ns);
                time_ns([&] {
                    rt.launch(qquant, kHq, 8u, 1, 64, 1, 1, q, q_i8, q_sc, 8, kHq);
                    rt.launch(ver8, 1, kHkv, (uint32_t)ns, 256, 1, 1,
                              q_i8, q_sc, K.dq, K.dsc, V.dq, V.dsc, pm_s, pl_s, po_s, 8, kHq, kHkv, pos, kScale, ns);
                    rt.launch(s2, kHq, 8u, 1, 16, 1, 1, pm_s, pl_s, po_s, o, 8, kHq, ns);
                }, "verify M=8 r8", pos, 8, ns);
                time_ns([&] {
                    rt.launch(qquant, kHq, 24u, 1, 64, 1, 1, q, q_i8, q_sc, 24, kHq);
                    rt.launch(ver16, 2, kHkv, (uint32_t)ns, 512, 1, 1,
                              q_i8, q_sc, K.dq, K.dsc, V.dq, V.dsc, pm_s, pl_s, po_s, 24, kHq, kHkv, pos, kScale, ns);
                    rt.launch(s2, kHq, 24u, 1, 16, 1, 1, pm_s, pl_s, po_s, o, 24, kHq, ns);
                }, "verify M=24 r16", pos, 24, ns);
            }
            // Partials for split-KV prefill timing: M=1024, ns up to 32 (po = 537 MB).
            auto* pm_big = static_cast<float*>(rt.alloc_device(size_t(1024) * kHq * 32 * 4, 64));
            auto* pl_big = static_cast<float*>(rt.alloc_device(size_t(1024) * kHq * 32 * 4, 64));
            auto* po_big = static_cast<float*>(rt.alloc_device(size_t(1024) * kHq * 32 * kHd * 4, 64));
            for (int ns : {8, 16, 32, 64}) {
                if (ns > 32) break; // po_big sized for ns=32
                time_ns([&] {
                    rt.launch(qquant, kHq, 1024u, 1, 64, 1, 1, q, q_i8, q_sc, 1024, kHq);
                    rt.launch(ver16, 64, kHkv, (uint32_t)ns, 512, 1, 1,
                              q_i8, q_sc, K.dq, K.dsc, V.dq, V.dsc, pm_big, pl_big, po_big, 1024, kHq, kHkv, pos, kScale, ns);
                    rt.launch(s2, kHq, 1024u, 1, 16, 1, 1, pm_big, pl_big, po_big, o, 1024, kHq, ns);
                }, "splitkv M=1024 r16", pos, 1024, ns);
            }
            time_ns([&] {
                rt.launch(qquant, kHq, 1024u, 1, 64, 1, 1, q, q_i8, q_sc, 1024, kHq);
                rt.launch(pre16, 64, kHkv, 1, 512, 1, 1,
                          q_i8, q_sc, K.dq, K.dsc, V.dq, V.dsc, o, 1024, kHq, kHkv, pos, kScale);
            }, "dedicated prefill r16", pos, 1024, 0);
            rt.free_device(pm_big); rt.free_device(pl_big); rt.free_device(po_big);
        }
        rt.free_device(pm_s); rt.free_device(pl_s); rt.free_device(po_s);
        return 0;
    }

    int cases = 0, failed = 0;
    auto expect = [&](bool ok, const char* what, int M, int pos, double val) {
        ++cases;
        if (ok) return;
        if (++failed <= 12) std::printf("[FAIL] %s: M=%d pos=%d (%g)\n", what, M, pos, val);
    };
    // Largest row error relative to the row's norm.
    std::vector<float> kf, vf;
    auto error = [&](const std::vector<uint16_t>& out, int m0, int M, int pos) {
        double worst = 0;
        for (int m = 0; m < M; m += std::max(1, M / 5)) {
            const int n = pos + m + 1;
            for (int hq : {0, 7, 15, 16, 31}) {
                const int hk = hq / kGqa;
                std::vector<double> s(n);
                double mx = -1e300, l = 0;
                for (int t = 0; t < n; ++t) {
                    double a = 0;
                    for (int d = 0; d < kHd; ++d)
                        a += double(last_qd[(size_t(m) * kHq + hq) * kHd + d]) * kf[(size_t(t) * kHkv + hk) * kHd + d];
                    s[t] = a * kScale;
                    mx = std::max(mx, s[t]);
                }
                std::vector<double> r(kHd, 0.0);
                for (int t = 0; t < n; ++t) {
                    const double p = std::exp(s[t] - mx);
                    l += p;
                    for (int d = 0; d < kHd; ++d) r[d] += p * vf[(size_t(t) * kHkv + hk) * kHd + d];
                }
                double e = 0, nn = 0;
                for (int d = 0; d < kHd; ++d) {
                    const double g = from_bf16(out[(size_t(m) * kHq + hq) * kHd + d]), w = r[d] / l;
                    e += (g - w) * (g - w);
                    nn += w * w;
                }
                const double rel = std::sqrt(e / nn);
                worst = std::max(worst, std::isfinite(rel) ? rel : 1e9);
            }
        }
        return worst;
    };
    kf.resize(rows * kHd);
    vf.resize(rows * kHd);
    for (size_t r = 0; r < rows; ++r)
        for (int d = 0; d < kHd; ++d) {
            kf[r * kHd + d] = K.at(int(r / kHkv), int(r % kHkv), d);
            vf[r * kHd + d] = V.at(int(r / kHkv), int(r % kHkv), d);
        }
    double worst_new = 0;
    for (int pos : {0, 3, 15, 16, 500, 511, 513, 5111}) {
        for (int M : {1, 2, 7, 8, 9, 15, 16}) {
            limit(pos + M);
            const auto a = run(Ver8, 0, M, pos), b = run(Ver16, 0, M, pos);
            const double e = error(a, 0, M, pos);
            worst_new = std::max(worst_new, e);
            expect(e < 1.1e-2, "verify error", M, pos, e);
            expect(a == b, "work-group shapes differ", M, pos, 0);
            const size_t row = size_t(kHq) * kHd;
            for (int m : {0, M / 2, M - 1}) {
                const auto one = run(Ver8, m, 1, pos + m);
                expect(std::equal(one.begin(), one.end(), a.begin() + long(m * row)), "M=1 row differs from verify row", M, pos + m, 0);
            }
        }
        for (int M : {17, 40, 129, 300}) {
            limit(pos + M);
            const auto a = run(Pre8, 0, M, pos), b = run(Pre16, 0, M, pos);
            const double e = error(a, 0, M, pos);
            worst_new = std::max(worst_new, e);
            expect(e < 1.1e-2, "prefill error", M, pos, e);
            expect(a == b, "prefill work-group shapes differ", M, pos, 0);
            if (pre_bc32) {
                const auto c = run(PreBc32, 0, M, pos);
                const double ec = error(c, 0, M, pos);
                worst_new = std::max(worst_new, ec);
                expect(ec < 1.1e-2, "prefill bc32 error", M, pos, ec);
            }
        }
    }
    // Large-magnitude V stress: vs = amax/127 for amax 1024 / 4096 (|v| up to 4096).
    // With the old 2^14 FP16 PV pre-scale, p * (vs * 2^14) overflows FP16 (> 65504)
    // for vs > 4.0 at p ~= 1 -> Inf -> NaN. The 2^8 pre-scale + min() guard must hold.
    for (float amax : {1024.0f, 4096.0f}) {
        const float vs_big = amax / 127.0f;
        const int pos = 500, M = 40;
        limit(pos + M);
        {
            std::vector<float> img = V.sc;
            for (size_t i = 0; i < size_t(pos + M) * kHkv; ++i) img[i] = vs_big;
            std::fill(img.begin() + (long)std::min(img.size(), size_t(pos + M) * kHkv), img.end(), std::nan(""));
            rt.h2d(V.dsc, img.data(), img.size() * 4);
            rt.sync();
        }
        for (size_t r = 0; r < rows; ++r)
            for (int d = 0; d < kHd; ++d)
                vf[r * kHd + d] = float(V.q[r * kHd + d]) * (r / kHkv < size_t(pos + M) ? vs_big : V.sc[r]);
        const auto a = run(Pre8, 0, M, pos);
        const double e = error(a, 0, M, pos);
        worst_new = std::max(worst_new, e);
        expect(e < 1.1e-2, "large-V stress prefill r8", M, pos, e);
        if (pre_bc32) {
            const auto c = run(PreBc32, 0, M, pos);
            const double ec = error(c, 0, M, pos);
            worst_new = std::max(worst_new, ec);
            expect(ec < 1.1e-2, "large-V stress prefill bc32", M, pos, ec);
        }
        const auto v = run(Ver8, 0, 8, pos);
        const double ev = error(v, 0, 8, pos);
        worst_new = std::max(worst_new, ev);
        expect(ev < 1.1e-2, "large-V stress verify", 8, pos, ev);
    }
    limit(max_pos + max_m); // restore normal V scales for the batch section below
    // Batch INT8 attention: two slots with distinct KV and positions, one launch per span.
    if (batch8 && batch16) {
        constexpr int kBatchCap = 6000;
        const size_t slot_kv = size_t(kBatchCap) * kHkv * kHd;
        const size_t slot_ksc = size_t(kBatchCap) * kHkv;
        const size_t slot_vsc = size_t(kBatchCap) * kHkv; // one FP32 scale per (position, head)
        std::vector<int8_t> bk(2 * slot_kv), bv(2 * slot_kv);
        std::vector<float> bks(2 * slot_ksc), bvs(2 * slot_vsc);
        for (int sl = 0; sl < 2; ++sl) {
            for (size_t i = 0; i < slot_kv; ++i) { bk[size_t(sl) * slot_kv + i] = (int8_t)code_dist(rng); bv[size_t(sl) * slot_kv + i] = (int8_t)code_dist(rng); }
            for (size_t i = 0; i < slot_ksc; ++i) bks[size_t(sl) * slot_ksc + i] = 0.01f + 0.04f * uni(rng);
            for (size_t i = 0; i < slot_vsc; ++i) bvs[size_t(sl) * slot_vsc + i] = 0.01f + 0.04f * uni(rng);
        }
        auto* dbk = static_cast<uint8_t*>(rt.alloc_device(bk.size(), 64));
        auto* dbv = static_cast<uint8_t*>(rt.alloc_device(bv.size(), 64));
        auto* dbks = static_cast<float*>(rt.alloc_device(bks.size() * 4, 64));
        auto* dbvs = static_cast<float*>(rt.alloc_device(bvs.size() * 4, 64));
        rt.h2d(dbk, bk.data(), bk.size());
        rt.h2d(dbv, bv.data(), bv.size());
        rt.h2d(dbks, bks.data(), bks.size() * 4);
        rt.h2d(dbvs, bvs.data(), bvs.size() * 4);
        rt.sync();
        auto kat = [&](int sl, int t, int hk, int d) {
            return float(bk[(size_t(sl) * kBatchCap + t) * kHkv * kHd + (size_t(hk) * kHd + d)]) * bks[size_t(sl) * slot_ksc + size_t(t) * kHkv + hk];
        };
        auto vat = [&](int sl, int t, int hk, int d) {
            return float(bv[(size_t(sl) * kBatchCap + t) * kHkv * kHd + (size_t(hk) * kHd + d)]) *
                   bvs[size_t(sl) * slot_vsc + size_t(t) * kHkv + hk];
        };
        struct BSpan { int slot, rows, pos, row0; };
        for (auto spans : {std::vector<BSpan>{{0, 1, 100, 0}, {1, 1, 500, 1}},
                           std::vector<BSpan>{{0, 9, 200, 0}, {1, 9, 300, 9}}}) {
            const int M = spans[0].rows + spans[1].rows;
            std::vector<uint16_t> out(size_t(M) * kHq * kHd, 0x7fc0);
            rt.h2d(o, out.data(), out.size() * 2);
            struct SpanQ { std::vector<int8_t> qi; std::vector<float> qs; };
            std::vector<SpanQ> span_qs(spans.size());
            for (size_t si = 0; si < spans.size(); ++si) {
                const auto& sp = spans[si];
                rt.launch(qquant, kHq, (uint32_t)sp.rows, 1, 64, 1, 1,
                          q + size_t(sp.row0) * kHq * kHd, q_i8, q_sc, sp.rows, kHq);
                const bool r16 = sp.rows > 8;
                rt.launch(r16 ? batch16 : batch8, (uint32_t)((sp.rows + (r16 ? 15 : 7)) / (r16 ? 16 : 8)),
                          kHkv, 32, (uint32_t)(32 * (r16 ? 16 : 8)), 1, 1,
                          q_i8, q_sc, dbk + size_t(sp.slot) * slot_kv, dbks + size_t(sp.slot) * slot_ksc,
                          dbv + size_t(sp.slot) * slot_kv, dbvs + size_t(sp.slot) * slot_vsc,
                          pm, pl, po, sp.rows, kHq, kHkv, sp.pos, kScale, 32, sp.row0);
                span_qs[si].qi.resize(size_t(sp.rows) * kHq * kHd);
                span_qs[si].qs.resize(size_t(sp.rows) * kHq);
                rt.d2h(span_qs[si].qi.data(), q_i8, span_qs[si].qi.size());
                rt.d2h(span_qs[si].qs.data(), q_sc, span_qs[si].qs.size() * 4);
                rt.sync();
            }
            rt.launch(s2, kHq, (uint32_t)M, 1, 16, 1, 1, pm, pl, po, o, M, kHq, 32);
            rt.d2h(out.data(), o, out.size() * 2);
            // CPU reference per row from the slot's own KV.
            for (size_t si = 0; si < spans.size(); ++si) {
                const auto& sp = spans[si];
                std::vector<float> qd(size_t(sp.rows) * kHq * kHd);
                for (int m = 0; m < sp.rows; ++m) for (int h = 0; h < kHq; ++h)
                    for (int d = 0; d < kHd; ++d)
                        qd[(size_t(m) * kHq + h) * kHd + d] = float(span_qs[si].qi[(size_t(h) * sp.rows + m) * kHd + d]) * span_qs[si].qs[size_t(h) * sp.rows + m];
                for (int m = 0; m < sp.rows; ++m) {
                    const int pos = sp.pos + m;
                    for (int hq = 0; hq < kHq; ++hq) {
                        const int hk = hq / kGqa;
                        std::vector<double> sc(pos + 1);
                        for (int t = 0; t <= pos; ++t) {
                            double a = 0;
                            for (int d = 0; d < kHd; ++d) a += double(qd[(size_t(m) * kHq + hq) * kHd + d]) * kat(sp.slot, t, hk, d);
                            sc[t] = a * kScale;
                        }
                        double mx = *std::max_element(sc.begin(), sc.end());
                        double sum = 0;
                        for (auto& x : sc) sum += std::exp(x - mx);
                        double e = 0, nn = 0;
                        for (int d = 0; d < kHd; ++d) {
                            double r = 0;
                            for (int t = 0; t <= pos; ++t) r += std::exp(sc[t] - mx) / sum * vat(sp.slot, t, hk, d);
                            const double got = from_bf16(out[(size_t(sp.row0 + m) * kHq + hq) * kHd + d]);
                            e += (got - r) * (got - r);
                            nn += r * r;
                        }
                        expect(std::sqrt(e / (nn + 1e-12)) < 1.1e-2, "batch i8 attention", M, sp.pos + m, std::sqrt(e / (nn + 1e-12)));
                    }
                }
            }
        }
    }
    // Batch composition: batch K/V stores by slot_ids/pos_ids (8 rows per
    // slot, the DFlash verify shape), then per-span q_quant + batch
    // attention, checked against the stored codes/scales per row.
    {
        auto kstore_batch = rt.try_get_kernel(mod128, "mg_qk_norm_kv_i8_global_batch");
        if (!kstore_batch) {
            std::fprintf(stderr, "[FAIL] mg_qk_norm_kv_i8_global_batch missing\n");
            return 1;
        }
        constexpr int kCap = 6000;
        constexpr int kRows = 8;
        const size_t slot_kv = size_t(kCap) * kHkv * kHd;
        const size_t slot_sc = size_t(kCap) * kHkv;
        std::vector<uint16_t> qb(size_t(2 * kRows) * kHq * kHd), kb(size_t(2 * kRows) * kHkv * kHd), vb(size_t(2 * kRows) * kHkv * kHd);
        for (auto& x : qb) x = bf16(normal(rng) * 0.6f);
        for (auto& x : kb) x = bf16(normal(rng) * 0.6f);
        for (auto& x : vb) x = bf16(normal(rng) * 0.6f);
        auto* dq_b = static_cast<uint16_t*>(rt.alloc_device(qb.size() * 2, 64));
        auto* dk_b = static_cast<uint16_t*>(rt.alloc_device(kb.size() * 2, 64));
        auto* dv_b = static_cast<uint16_t*>(rt.alloc_device(vb.size() * 2, 64));
        auto* dbk2 = static_cast<uint8_t*>(rt.alloc_device(2 * slot_kv, 64));
        auto* dbv2 = static_cast<uint8_t*>(rt.alloc_device(2 * slot_kv, 64));
        auto* dbks2 = static_cast<float*>(rt.alloc_device(2 * slot_sc * 4, 64));
        auto* dbvs2 = static_cast<float*>(rt.alloc_device(2 * slot_sc * 4, 64));
        auto* dslot = static_cast<int*>(rt.alloc_device(2 * kRows * sizeof(int), 64));
        auto* dpos = static_cast<int*>(rt.alloc_device(2 * kRows * sizeof(int), 64));
        std::vector<int> hslot(2 * kRows), hpos(2 * kRows);
        for (int m = 0; m < kRows; ++m) { hslot[m] = 0; hpos[m] = 100 + m; hslot[kRows + m] = 1; hpos[kRows + m] = 500 + m; }
        rt.h2d(dq_b, qb.data(), qb.size() * 2);
        rt.h2d(dk_b, kb.data(), kb.size() * 2);
        rt.h2d(dv_b, vb.data(), vb.size() * 2);
        rt.h2d(dslot, hslot.data(), hslot.size() * sizeof(int));
        rt.h2d(dpos, hpos.data(), hpos.size() * sizeof(int));
        rt.launch(kstore_batch, (uint32_t)(kHq + kHkv), (uint32_t)(2 * kRows), 1, 64, 1, 1,
                  dq_b, dk_b, dbk2, dbks2, dslot, dpos, 2 * kRows, kHq, kHkv, kHd,
                  (uint64_t)slot_kv, (uint64_t)slot_sc, kScale, 1e-6f);
        rt.launch(vstore_batch, (uint32_t)kHkv, (uint32_t)(2 * kRows), 1, 64, 1, 1,
                  dv_b, dbv2, dbvs2, dslot, dpos, 2 * kRows, kHq, kHkv, kHd,
                  (uint64_t)kHkv * kHd, 0, (uint64_t)slot_kv, (uint64_t)slot_sc);
        rt.sync();
        std::vector<int8_t> bk2(2 * slot_kv), bv2(2 * slot_kv);
        std::vector<float> bks2(2 * slot_sc), bvs2(2 * slot_sc);
        rt.d2h(bk2.data(), dbk2, bk2.size());
        rt.d2h(bv2.data(), dbv2, bv2.size());
        rt.d2h(bks2.data(), dbks2, bks2.size() * 4);
        rt.d2h(bvs2.data(), dbvs2, bvs2.size() * 4);
        std::vector<uint16_t> out2(size_t(2 * kRows) * kHq * kHd, 0x7fc0);
        rt.h2d(o, out2.data(), out2.size() * 2);
        struct CSpan { int slot, pos, row0; };
        std::vector<std::pair<std::vector<int8_t>, std::vector<float>>> span_qs;
        for (auto sp : {CSpan{0, 100, 0}, CSpan{1, 500, kRows}}) {
            rt.launch(qquant, kHq, (uint32_t)kRows, 1, 64, 1, 1,
                      dq_b + size_t(sp.row0) * kHq * kHd, q_i8, q_sc, kRows, kHq);
            rt.launch(batch8, 1, (uint32_t)kHkv, 32, 256, 1, 1,
                      q_i8, q_sc, dbk2 + size_t(sp.slot) * slot_kv, dbks2 + size_t(sp.slot) * slot_sc,
                      dbv2 + size_t(sp.slot) * slot_kv, dbvs2 + size_t(sp.slot) * slot_sc,
                      pm, pl, po, kRows, kHq, kHkv, sp.pos, kScale, 32, sp.row0);
            std::vector<int8_t> qi(size_t(kRows) * kHq * kHd);
            std::vector<float> qs(size_t(kRows) * kHq);
            rt.d2h(qi.data(), q_i8, qi.size());
            rt.d2h(qs.data(), q_sc, qs.size() * 4);
            rt.sync();
            span_qs.emplace_back(std::move(qi), std::move(qs));
        }
        rt.launch(s2, kHq, (uint32_t)(2 * kRows), 1, 16, 1, 1, pm, pl, po, o, 2 * kRows, kHq, 32);
        rt.d2h(out2.data(), o, out2.size() * 2);
        // Unequal rows: span 1 with a single row at row0 = 8 (different draft depth).
        {
            rt.h2d(o, out2.data(), out2.size() * 2);
            rt.launch(qquant, kHq, 1, 1, 64, 1, 1,
                      dq_b + size_t(kRows) * kHq * kHd, q_i8, q_sc, 1, kHq);
            rt.launch(batch8, 1, (uint32_t)kHkv, 32, 256, 1, 1,
                      q_i8, q_sc, dbk2 + size_t(1) * slot_kv, dbks2 + size_t(1) * slot_sc,
                      dbv2 + size_t(1) * slot_kv, dbvs2 + size_t(1) * slot_sc,
                      pm, pl, po, 1, kHq, kHkv, 500, kScale, 32, kRows);
            std::vector<int8_t> qi(size_t(kHq) * kHd);
            std::vector<float> qs((size_t)kHq);
            rt.d2h(qi.data(), q_i8, qi.size());
            rt.d2h(qs.data(), q_sc, qs.size() * 4);
            rt.sync();
            rt.launch(s2, kHq, (uint32_t)(kRows + 1), 1, 16, 1, 1, pm, pl, po, o, kRows + 1, kHq, 32);
            rt.d2h(out2.data(), o, out2.size() * 2);
            for (int hq = 0; hq < kHq; ++hq) {
                const int hk = hq / kGqa;
                std::vector<double> sc(501);
                for (int t = 0; t <= 500; ++t) {
                    double a = 0;
                    for (int d = 0; d < kHd; ++d)
                        a += double(qi[size_t(hq) * kHd + d]) * qs[hq] *
                             float(bk2[(size_t(1) * kCap + t) * kHkv * kHd + size_t(hk) * kHd + d]) *
                             bks2[size_t(1) * slot_sc + size_t(t) * kHkv + hk];
                    sc[t] = a * kScale;
                }
                double mx = *std::max_element(sc.begin(), sc.end());
                double sum = 0;
                for (auto& x : sc) sum += std::exp(x - mx);
                double e = 0, nn = 0;
                for (int d = 0; d < kHd; ++d) {
                    double r = 0;
                    for (int t = 0; t <= 500; ++t)
                        r += std::exp(sc[t] - mx) / sum *
                             float(bv2[(size_t(1) * kCap + t) * kHkv * kHd + size_t(hk) * kHd + d]) *
                             bvs2[size_t(1) * slot_sc + size_t(t) * kHkv + hk];
                    const double got = from_bf16(out2[(size_t(kRows) * kHq + hq) * kHd + d]);
                    e += (got - r) * (got - r);
                    nn += r * r;
                }
                expect(std::sqrt(e / (nn + 1e-12)) < 1.1e-2, "batch unequal-rows composition", 1, 500, std::sqrt(e / (nn + 1e-12)));
            }
        }
        size_t ci = 0;
        for (auto sp : {CSpan{0, 100, 0}, CSpan{1, 500, kRows}}) {
            const auto& qi = span_qs[ci].first;
            const auto& qs = span_qs[ci].second;
            ++ci;
            for (int m = 0; m < kRows; ++m) {
                const int pos = sp.pos + m;
                for (int hq = 0; hq < kHq; ++hq) {
                    const int hk = hq / kGqa;
                    std::vector<double> sc(pos + 1);
                    for (int t = 0; t <= pos; ++t) {
                        double a = 0;
                        for (int d = 0; d < kHd; ++d)
                            a += double(qi[(size_t(hq) * kRows + m) * kHd + d]) * qs[size_t(hq) * kRows + m] *
                                 float(bk2[(size_t(sp.slot) * kCap + t) * kHkv * kHd + size_t(hk) * kHd + d]) *
                                 bks2[size_t(sp.slot) * slot_sc + size_t(t) * kHkv + hk];
                        sc[t] = a * kScale;
                    }
                    double mx = *std::max_element(sc.begin(), sc.end());
                    double sum = 0;
                    for (auto& x : sc) sum += std::exp(x - mx);
                    double e = 0, nn = 0;
                    for (int d = 0; d < kHd; ++d) {
                        double r = 0;
                        for (int t = 0; t <= pos; ++t)
                            r += std::exp(sc[t] - mx) / sum *
                                 float(bv2[(size_t(sp.slot) * kCap + t) * kHkv * kHd + size_t(hk) * kHd + d]) *
                                 bvs2[size_t(sp.slot) * slot_sc + size_t(t) * kHkv + hk];
                        const double got = from_bf16(out2[(size_t(sp.row0 + m) * kHq + hq) * kHd + d]);
                        e += (got - r) * (got - r);
                        nn += r * r;
                    }
                    expect(std::sqrt(e / (nn + 1e-12)) < 1.1e-2, "batch store+attention composition", sp.slot, pos, std::sqrt(e / (nn + 1e-12)));
                }
            }
        }
    }
    // One K=1 in the first tile of each round-robin split, K=0 elsewhere.
    // The resulting score gap (~17.85) makes each nonpeak weight round to
    // zero in unscaled FP16. Even V dimensions isolate their combined mass,
    // odd ones isolate the peaks. All inputs are exactly representable.
    constexpr int peaks = 32;
    std::fill(qh.begin(), qh.end(), bf16(1.578125f));
    std::fill(K.sc.begin(), K.sc.end(), 1.0f);
    std::fill(V.sc.begin(), V.sc.end(), 1.0f);
    for (int t = 0; t < kLongContext; ++t) {
        const bool peak = t % 16 == 0 && t / 16 < peaks;
        const size_t off = size_t(t) * kHkv * kHd;
        for (int i = 0; i < kHkv * kHd; ++i) {
            const int d = i % kHd;
            K.q[off + i] = (int8_t)(peak ? 1 : 0);
            V.q[off + i] = (int8_t)((d % 2) ? (peak ? 1 : 0) : (peak ? 0 : 1));
        }
    }
    rt.h2d(q, qh.data(), qh.size() * 2);
    rt.h2d(K.dq, K.q.data(), K.q.size());
    rt.h2d(V.dq, V.q.data(), V.q.size());
    rt.sync();
    limit(kLongContext);
    const double gap = double(from_bf16(qh[0])) * kHd * kScale;
    for (int M : {1, 16}) {
        const int pos = kLongContext - M;
        for (auto [kind, name] : {std::pair{Pre8, "tail prefill r8"}, {Pre16, "tail prefill r16"},
                                 {Ver8, "tail verify r8"}, {Ver16, "tail verify r16"}}) {
            const auto out = run(kind, 0, M, pos);
            double worst = 0;
            for (int m = 0; m < M; ++m) {
                const double tail = (pos + m + 1 - peaks) * std::exp(-gap);
                for (int i = 0; i < kHq * kHd; ++i) {
                    const double ref = (i % 2 ? peaks : tail) / (peaks + tail);
                    const double got = from_bf16(out[size_t(m) * kHq * kHd + i]);
                    worst = std::max(worst, std::isfinite(got) ? std::abs(got / ref - 1) : 1e9);
                }
            }
            expect(worst < 1.1e-2, name, M, pos, worst);
        }
    }
    // Store kernels: whole-head amax/127 FP32 scale, rint codes; K RMSNormed, V raw.
    {
        const int sm = 3, spos = 5;
        const float eps = 1e-6f;
        std::vector<uint16_t> sqh(size_t(sm) * kHq * kHd), skh(size_t(sm) * kHkv * kHd), svh(size_t(sm) * kHkv * kHd);
        for (auto& x : sqh) x = bf16(normal(rng) * 0.6f);
        for (auto& x : skh) x = bf16(normal(rng) * 0.6f);
        for (auto& x : svh) x = bf16(normal(rng) * 0.6f);
        const size_t npos = size_t(spos + sm + 16);
        auto* dq_in = static_cast<uint16_t*>(rt.alloc_device(sqh.size() * 2, 64));
        auto* dk_in = static_cast<uint16_t*>(rt.alloc_device(skh.size() * 2, 64));
        auto* dv_in = static_cast<uint16_t*>(rt.alloc_device(svh.size() * 2, 64));
        auto* dk8 = static_cast<uint8_t*>(rt.alloc_device(npos * kHkv * kHd, 64));
        auto* dv8 = static_cast<uint8_t*>(rt.alloc_device(npos * kHkv * kHd, 64));
        auto* dks = static_cast<float*>(rt.alloc_device(npos * kHkv * 4, 64));
        auto* dvs = static_cast<float*>(rt.alloc_device(npos * kHkv * 4, 64));
        rt.h2d(dq_in, sqh.data(), sqh.size() * 2);
        rt.h2d(dk_in, skh.data(), skh.size() * 2);
        rt.h2d(dv_in, svh.data(), svh.size() * 2);
        rt.sync();
        rt.launch(store, (uint32_t)(kHq + kHkv), (uint32_t)sm, 1, 64, 1, 1,
                  dq_in, dk_in, dk8, dks, sm, kHq, kHkv, kHd, spos, kScale, eps);
        rt.sync();
        std::vector<uint16_t> qout = sqh;
        std::vector<int8_t> gk(npos * kHkv * kHd);
        std::vector<float> gks(npos * kHkv);
        rt.d2h(qout.data(), dq_in, qout.size() * 2);
        rt.d2h(gk.data(), dk8, gk.size());
        rt.d2h(gks.data(), dks, gks.size() * 4);
        rt.sync();
        auto check_vec = [&](const std::vector<uint16_t>& src, const std::vector<int8_t>& codes,
                             const std::vector<float>& scales, bool normed) {
            for (int m = 0; m < sm; ++m) for (int hk = 0; hk < kHkv; ++hk) {
                std::vector<double> x(kHd);
                double ss = 0;
                for (int d = 0; d < kHd; ++d) { x[d] = from_bf16(src[(size_t(m) * kHkv + hk) * kHd + d]); ss += x[d] * x[d]; }
                const double inv = normed ? 1.0 / std::sqrt(ss / kHd + eps) : 1.0;
                double amax = 0;
                for (auto& v : x) amax = std::max(amax, std::abs(v * inv));
                const double ref_scale = amax > 0 ? amax / 127.0 : 1.0;
                const float got_scale = scales[size_t(spos + m) * kHkv + hk];
                expect(std::abs(got_scale / ref_scale - 1.0) < 1e-4, normed ? "store K scale" : "store V scale", m, hk, got_scale);
                for (int d = 0; d < kHd; ++d) {
                    const long want = std::lrint(std::clamp(x[d] * inv / ref_scale, -127.0, 127.0));
                    const long got = codes[(size_t(spos + m) * kHkv + hk) * kHd + d];
                    expect(std::abs(got - want) <= 1, normed ? "store K code" : "store V code", m, hk, double(got - want));
                }
            }
        };
        check_vec(skh, gk, gks, true);
        // Q rows: RMSNorm * qk_scale, BF16-rounded.
        for (int m = 0; m < sm; ++m) for (int h = 0; h < kHq; ++h) {
            double ss = 0;
            for (int d = 0; d < kHd; ++d) { const double v = from_bf16(sqh[(size_t(m) * kHq + h) * kHd + d]); ss += v * v; }
            const double inv = kScale / std::sqrt(ss / kHd + eps);
            for (int d = 0; d < kHd; ++d) {
                const double want = from_bf16(sqh[(size_t(m) * kHq + h) * kHd + d]) * inv;
                const double got = from_bf16(qout[(size_t(m) * kHq + h) * kHd + d]);
                expect(std::abs(got / want - 1.0) < 5e-3, "store Q norm", m, h, got);
            }
        }
        // QKVG variant: same K/V codes from the strided input.
        const int stride = 2 * kHq * kHd + 2 * kHkv * kHd;
        std::vector<uint16_t> qkvg(size_t(sm) * stride);
        for (auto& x : qkvg) x = bf16(normal(rng) * 0.6f);
        for (int m = 0; m < sm; ++m) for (int hk = 0; hk < kHkv; ++hk)
            for (int d = 0; d < kHd; ++d) {
                qkvg[size_t(m) * stride + (kHq + hk) * kHd + d] = skh[(size_t(m) * kHkv + hk) * kHd + d];
                qkvg[size_t(m) * stride + (kHq + kHkv + hk) * kHd + d] = svh[(size_t(m) * kHkv + hk) * kHd + d];
            }
        auto* dqkvg = static_cast<uint16_t*>(rt.alloc_device(qkvg.size() * 2, 64));
        auto* dqout = static_cast<uint16_t*>(rt.alloc_device(sqh.size() * 2, 64));
        rt.h2d(dqkvg, qkvg.data(), qkvg.size() * 2);
        rt.sync();
        rt.launch(store_qkvg, (uint32_t)(kHq + kHkv), (uint32_t)sm, 1, 64, 1, 1,
                  dqkvg, dqout, dk8, dks, sm, kHq, kHkv, kHd, stride, spos, kScale, eps);
        rt.sync();
        rt.d2h(gk.data(), dk8, gk.size());
        rt.d2h(gks.data(), dks, gks.size() * 4);
        rt.sync();
        check_vec(skh, gk, gks, true);
    }
    // V stores: per-(position, head) FP32 amax/127 scale, rint codes (range, then batch).
    {
        const int nrows = 16;
        std::vector<uint16_t> vb(size_t(nrows) * kHkv * kHd);
        for (auto& x : vb) x = bf16(normal(rng) * 0.6f);
        const int spos = 0, first = 3;
        auto* dvin = static_cast<uint16_t*>(rt.alloc_device(vb.size() * 2, 64));
        auto* dv8 = static_cast<uint8_t*>(rt.alloc_device(size_t(nrows) * kHkv * kHd, 64));
        auto* dvs = static_cast<float*>(rt.alloc_device(size_t(nrows) * kHkv * 4, 64));
        rt.h2d(dvin, vb.data(), vb.size() * 2);
        rt.sync();
        rt.launch(vstore, (uint32_t)kHkv, (uint32_t)first, 1, 64, 1, 1, dvin, dv8, dvs,
                  first, kHq, kHkv, kHd, (int)kHkv * kHd, 0, spos);
        rt.launch(vstore, (uint32_t)kHkv, (uint32_t)(nrows - first), 1, 64, 1, 1,
                  dvin + (size_t)first * kHkv * kHd, dv8, dvs,
                  nrows - first, kHq, kHkv, kHd, (int)kHkv * kHd, 0, spos + first);
        rt.sync();
        std::vector<int8_t> got_v(size_t(nrows) * kHkv * kHd);
        std::vector<float> got_vs(size_t(nrows) * kHkv);
        rt.d2h(got_v.data(), dv8, got_v.size());
        rt.d2h(got_vs.data(), dvs, got_vs.size() * 4);
        rt.sync();
        for (int r = 0; r < nrows; ++r) for (int hk = 0; hk < kHkv; ++hk) {
            double amax = 0;
            for (int d = 0; d < kHd; ++d)
                amax = std::max(amax, std::abs((double)from_bf16(vb[(size_t(r) * kHkv + hk) * kHd + d])));
            const double ref_scale = amax > 0 ? amax / 127.0 : 1.0;
            const float got_scale = got_vs[size_t(r) * kHkv + hk];
            expect(std::abs(got_scale / ref_scale - 1.0) < 1e-4, "V store scale", r, hk, got_scale);
            for (int d = 0; d < kHd; ++d) {
                const long want = std::lrint(std::clamp((double)from_bf16(vb[(size_t(r) * kHkv + hk) * kHd + d]) / ref_scale, -127.0, 127.0));
                const long got = got_v[(size_t(r) * kHkv + hk) * kHd + d];
                expect(std::abs(got - want) <= 1, "V store code", r, d, double(got - want));
            }
        }
        // Batch V store: rows alternate slots 0/1 at distinct positions.
        constexpr int kVBatchCap = 64;
        const int bm = 4;
        const int bslots[4] = {0, 1, 0, 1};
        const int bpos[4] = {10, 20, 11, 21};
        auto* dslot = static_cast<int*>(rt.alloc_device(bm * sizeof(int), 64));
        auto* dpos = static_cast<int*>(rt.alloc_device(bm * sizeof(int), 64));
        auto* bv8 = static_cast<uint8_t*>(rt.alloc_device(2 * size_t(kVBatchCap) * kHkv * kHd, 64));
        auto* bvs = static_cast<float*>(rt.alloc_device(2 * size_t(kVBatchCap) * kHkv * 4, 64));
        rt.h2d(dslot, bslots, bm * sizeof(int));
        rt.h2d(dpos, bpos, bm * sizeof(int));
        rt.launch(vstore_batch, (uint32_t)kHkv, (uint32_t)bm, 1, 64, 1, 1, dvin, bv8, bvs,
                  dslot, dpos, bm, kHq, kHkv, kHd, (int)kHkv * kHd, 0,
                  (uint64_t)kVBatchCap * kHkv * kHd, (uint64_t)kVBatchCap * kHkv);
        rt.sync();
        std::vector<int8_t> bgot(2 * size_t(kVBatchCap) * kHkv * kHd);
        std::vector<float> bgots(2 * size_t(kVBatchCap) * kHkv);
        rt.d2h(bgot.data(), bv8, bgot.size());
        rt.d2h(bgots.data(), bvs, bgots.size() * 4);
        rt.sync();
        for (int m = 0; m < bm; ++m) for (int hk = 0; hk < kHkv; ++hk) {
            double amax = 0;
            for (int d = 0; d < kHd; ++d)
                amax = std::max(amax, std::abs((double)from_bf16(vb[(size_t(m) * kHkv + hk) * kHd + d])));
            const double ref_scale = amax > 0 ? amax / 127.0 : 1.0;
            const float got_scale = bgots[(size_t(bslots[m]) * kVBatchCap + bpos[m]) * kHkv + hk];
            expect(std::abs(got_scale / ref_scale - 1.0) < 1e-4, "V batch store scale", m, hk, got_scale);
            for (int d = 0; d < kHd; ++d) {
                const long want = std::lrint(std::clamp((double)from_bf16(vb[(size_t(m) * kHkv + hk) * kHd + d]) / ref_scale, -127.0, 127.0));
                const long got = bgot[((size_t(bslots[m]) * kVBatchCap + bpos[m]) * kHkv + hk) * kHd + d];
                expect(std::abs(got - want) <= 1, "V batch store code", m, d, double(got - want));
            }
        }
    }
    // Q-quant: head-major codes/scales reproduce the FP64 amax/127 scale and rint codes.
    {
        const int qm = 5;
        std::vector<uint16_t> sq(size_t(qm) * kHq * kHd);
        for (auto& x : sq) x = bf16(normal(rng) * 0.6f);
        auto* dq = static_cast<uint16_t*>(rt.alloc_device(sq.size() * 2, 64));
        auto* dqi = static_cast<uint8_t*>(rt.alloc_device(sq.size(), 64));
        auto* dqs = static_cast<float*>(rt.alloc_device(size_t(qm) * kHq * 4, 64));
        rt.h2d(dq, sq.data(), sq.size() * 2);
        rt.launch(qquant, kHq, (uint32_t)qm, 1, 64, 1, 1, dq, dqi, dqs, qm, kHq);
        rt.sync();
        std::vector<int8_t> got_i(sq.size());
        std::vector<float> got_s(size_t(qm) * kHq);
        rt.d2h(got_i.data(), dqi, got_i.size());
        rt.d2h(got_s.data(), dqs, got_s.size() * 4);
        rt.sync();
        for (int m = 0; m < qm; ++m) for (int h = 0; h < kHq; ++h) {
            double amax = 0;
            for (int d = 0; d < kHd; ++d) amax = std::max(amax, std::abs(double(from_bf16(sq[(size_t(m) * kHq + h) * kHd + d]))));
            const double ref = amax > 0 ? amax / 127.0 : 1.0;
            expect(std::abs(got_s[size_t(h) * qm + m] / ref - 1.0) < 1e-6, "q-quant scale", m, h, got_s[size_t(h) * qm + m]);
            for (int d = 0; d < kHd; ++d) {
                const long want = std::lrint(std::clamp(double(from_bf16(sq[(size_t(m) * kHq + h) * kHd + d])) / ref, -127.0, 127.0));
                expect(std::abs(got_i[(size_t(h) * qm + m) * kHd + d] - want) <= 1, "q-quant code", m, h, double(got_i[(size_t(h) * qm + m) * kHd + d] - want));
            }
        }
    }
    std::printf("worst relative row error: %.2e\n", worst_new);
    if (failed) {
        std::printf("[FAIL] %d of %d checks\n", failed, cases);
        return 1;
    }
    std::printf("[PASS] Muse INT8 KV attention + stores: %d checks\n", cases);
    return 0;
}
