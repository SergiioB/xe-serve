// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU parity & cold-L2 microbenchmark for universal EXL3 mul1 paired verify (b4..b12, M=1..16),
// single-pass 128-GRF M=17..32 dense decode (b3..b16), and hoisted-Asum FP32 lm_head (b8, b10, b12, b16, M=1..32).
//
// usage: test_exl3_m32_pair_gpu <kernel_dir> [device_idx=0] [iters=30]
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o test_exl3_m32_pair_gpu tests/test_exl3_m32_pair_gpu.cpp src/l0_runtime.cpp -lze_loader -lpthread

#include "../src/exl3_dense_dec_sk.hpp"
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = (uint32_t)(e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t)(sign | r);
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static double cosine_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& r, double* max_rel = nullptr) {
    double dot = 0, na = 0, nr = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = bf16_to_f32(a[i]), y = bf16_to_f32(r[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) return -1.0;
        dot += x * y; na += x * x; nr += y * y;
        mx = std::max(mx, std::fabs(x - y));
    }
    if (max_rel) *max_rel = mx / std::sqrt(nr / (double)a.size() + 1e-30);
    return dot / std::sqrt(na * nr + 1e-300);
}

static double cosine_f32(const std::vector<float>& a, const std::vector<float>& r, double* max_rel = nullptr) {
    double dot = 0, na = 0, nr = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = r[i];
        if (!std::isfinite(x) || !std::isfinite(y)) return -1.0;
        dot += x * y; na += x * x; nr += y * y;
        mx = std::max(mx, std::fabs(x - y));
    }
    if (max_rel) *max_rel = mx / std::sqrt(nr / (double)a.size() + 1e-30);
    return dot / std::sqrt(na * nr + 1e-300);
}

static double run_timed(L0Runtime& rt, int iters, int launches_per_it, auto&& fn) {
    rt.sync();
    rt.ts_begin();
    for (int it = 0; it < iters; ++it) fn(it);
    rt.sync();
    std::vector<double> per_it((size_t)iters, 0.0);
    for (size_t i = 0; i < rt.ts_cursor_; ++i) {
        ze_kernel_timestamp_result_t tr{};
        if (zeEventQueryKernelTimestamp(rt.ts_events_[i], &tr) != ZE_RESULT_SUCCESS) continue;
        const uint64_t dt = (tr.global.kernelEnd - tr.global.kernelStart) & rt.ts_mask_;
        per_it[i / (size_t)launches_per_it] += (double)dt * rt.ts_ns_per_tick_ * 1e-3;
    }
    rt.ts_recording_ = false;
    const size_t drop = (iters > 4) ? 2 : 0;
    std::sort(per_it.begin() + (ptrdiff_t)drop, per_it.end());
    return per_it[drop + (per_it.size() - drop) / 2];
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <kernel_dir> [device_idx=0] [iters=30]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const int iters = argc > 3 ? std::max(6, std::atoi(argv[3])) : 30;
    try {
        L0Runtime rt(dev);
        rt.ts_init(8192);
        ze_module_handle_t m128 = rt.load_module(kdir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
        ze_module_handle_t m256 = rt.load_module(kdir, "qwen4_exl3", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
        Exl3DecSk sk = exl3_dec_sk_load(rt, m128);
        CHECK(sk.enabled && sk.pair_all_enabled && sk.dec32_enabled, "expected new pair_all & dec32 kernels loaded");
        ze_kernel_handle_t k_in_f16 = rt.get_kernel(m128, "exl3_input_had128_bf16");

        std::mt19937 rng(2026);
        std::uniform_int_distribution<uint32_t> ub;
        std::normal_distribution<float> nd(0.0f, 1.0f);

        auto down16 = [&](void* p, size_t n) {
            std::vector<uint16_t> v(n);
            rt.sync();
            rt.d2h(v.data(), p, n * 2);
            rt.sync();
            return v;
        };
        auto downf = [&](void* p, size_t n) {
            std::vector<float> v(n);
            rt.sync();
            rt.d2h(v.data(), p, n * 4);
            rt.sync();
            return v;
        };

        // ---- 1. Bit-exact parity across ALL bitrates (b3..b16) ----
        const int K = 512, N0 = 256, N1 = 128, N2 = 256, maxM = 32;
        const int Ntot = N0 + N1 + N2;
        std::vector<uint16_t> hx((size_t)maxM * K), hsuh0(K), hsuh1(K), hsuh2(K), hsvh0(N0), hsvh1(N1), hsvh2(N2);
        for (auto& v : hx) v = f32_to_bf16(0.2f * nd(rng));
        for (auto& v : hsuh0) v = f32_to_f16(nd(rng) >= 0 ? 1.0f : -1.0f);
        for (auto& v : hsuh1) v = f32_to_f16(nd(rng) >= 0 ? 1.0f : -1.0f);
        for (auto& v : hsuh2) v = f32_to_f16(nd(rng) >= 0 ? 1.0f : -1.0f);
        for (auto& v : hsvh0) v = f32_to_f16(0.5f + 0.25f * std::fabs(nd(rng)));
        for (auto& v : hsvh1) v = f32_to_f16(0.5f + 0.25f * std::fabs(nd(rng)));
        for (auto& v : hsvh2) v = f32_to_f16(0.5f + 0.25f * std::fabs(nd(rng)));

        void* dx = rt.alloc_device(hx.size() * 2, 64);
        void* dsuh0 = rt.alloc_device(K * 2, 64);
        void* dsuh1 = rt.alloc_device(K * 2, 64);
        void* dsuh2 = rt.alloc_device(K * 2, 64);
        void* dsvh0 = rt.alloc_device(N0 * 2, 64);
        void* dsvh1 = rt.alloc_device(N1 * 2, 64);
        void* dsvh2 = rt.alloc_device(N2 * 2, 64);
        void* da = rt.alloc_device((size_t)3 * maxM * K * 2, 64);
        void* dout = rt.alloc_device((size_t)maxM * Ntot * 2, 64);
        void* dout0 = rt.alloc_device((size_t)maxM * N0 * 2, 64);
        void* dout1 = rt.alloc_device((size_t)maxM * N1 * 2, 64);
        void* dout2 = rt.alloc_device((size_t)maxM * N2 * 2, 64);
        void* dref = rt.alloc_device((size_t)maxM * Ntot * 2, 64);
        void* df32 = rt.alloc_device((size_t)maxM * N0 * 4, 64);
        void* df32_ref = rt.alloc_device((size_t)maxM * N0 * 4, 64);
        rt.h2d(dx, hx.data(), hx.size() * 2);
        rt.h2d(dsuh0, hsuh0.data(), K * 2); rt.h2d(dsuh1, hsuh1.data(), K * 2); rt.h2d(dsuh2, hsuh2.data(), K * 2);
        rt.h2d(dsvh0, hsvh0.data(), N0 * 2); rt.h2d(dsvh1, hsvh1.data(), N1 * 2); rt.h2d(dsvh2, hsvh2.data(), N2 * 2);
        rt.sync();

        const int all_bits2[] = {3, 4, 5, 6, 7, 8, 10, 12, 14, 16};
        for (const int b2 : all_bits2) {
            const int rpb = 2 * b2;
            const size_t w0_n = (size_t)(K / 128) * rpb * N0;
            const size_t w1_n = (size_t)(K / 128) * rpb * N1;
            const size_t w2_n = (size_t)(K / 128) * rpb * N2;
            std::vector<uint32_t> hw0(w0_n), hw1(w1_n), hw2(w2_n);
            for (auto& v : hw0) v = ub(rng);
            for (auto& v : hw1) v = ub(rng);
            for (auto& v : hw2) v = ub(rng);
            void* dw0 = rt.alloc_device(w0_n * 4, 64);
            void* dw1 = rt.alloc_device(w1_n * 4, 64);
            void* dw2 = rt.alloc_device(w2_n * 4, 64);
            rt.h2d(dw0, hw0.data(), w0_n * 4); rt.h2d(dw1, hw1.data(), w1_n * 4); rt.h2d(dw2, hw2.data(), w2_n * 4);
            rt.sync();

            Q4Exl3Part p0{b2, K, N0, 0, dw0, dsuh0, dsvh0};
            Q4Exl3Part p1{b2, K, N1, N0, dw1, dsuh1, dsvh1};
            Q4Exl3Part p2{b2, K, N2, N0 + N1, dw2, dsuh2, dsvh2};
            ze_kernel_handle_t k_dec = rt.get_kernel(m128, "exl3_mul1_dense_dec_b" + std::to_string(b2));
            const size_t a_bytes = (size_t)3 * maxM * K * 2;

            // Reference M=1 single-pass outputs per projection (computed with exl3_mul1_dense_dec_b*).
            std::vector<uint16_t> ref0((size_t)maxM * N0), ref1((size_t)maxM * N1), ref2((size_t)maxM * N2);
            for (int r = 0; r < maxM; ++r) {
                void* xr = (uint16_t*)dx + (size_t)r * K;
                rt.launch(k_in_f16, K / 128, 1, 1, 16, 1, 1, xr, dsuh0, da, 1, K);
                rt.launch(k_dec, N0 / 128, 1, 1, 512, 1, 1, da, dw0, dsvh0, dref, 1, N0, K, 1);
                auto v0 = down16(dref, N0);
                std::memcpy(ref0.data() + (size_t)r * N0, v0.data(), N0 * 2);
                rt.launch(k_in_f16, K / 128, 1, 1, 16, 1, 1, xr, dsuh1, da, 1, K);
                rt.launch(k_dec, N1 / 128, 1, 1, 512, 1, 1, da, dw1, dsvh1, dref, 1, N1, K, 1);
                auto v1 = down16(dref, N1);
                std::memcpy(ref1.data() + (size_t)r * N1, v1.data(), N1 * 2);
                rt.launch(k_in_f16, K / 128, 1, 1, 16, 1, 1, xr, dsuh2, da, 1, K);
                rt.launch(k_dec, N2 / 128, 1, 1, 512, 1, 1, da, dw2, dsvh2, dref, 1, N2, K, 1);
                auto v2 = down16(dref, N2);
                std::memcpy(ref2.data() + (size_t)r * N2, v2.data(), N2 * 2);
            }

            // Paired M=1..16 (b4..b12) and dec_m32 M=17..32 (b3..b16): strict M=1 bit-exactness!
            const bool has_pair = (b2 >= 4 && b2 <= 12);
            std::vector<uint16_t> m1_cat0, m1_cat1, m1_cat2;
            const int n_part = exl3_rot_asum_n_part(K);
            if (has_pair) {
                CHECK(exl3_pair_dec_launch(rt, sk, p0, &p1, dx, da, a_bytes, dout0, dout1, 1, 1, false, &p2, dout2),
                      "b%d M=1 3-part pair dispatch failed", b2);
                m1_cat0 = down16(dout0, N0);
                m1_cat1 = down16(dout1, N1);
                m1_cat2 = down16(dout2, N2);
                double mr0 = 0, mr1 = 0, mr2 = 0;
                double c0 = cosine_bf16(m1_cat0, std::vector<uint16_t>(ref0.begin(), ref0.begin() + N0), &mr0);
                double c1 = cosine_bf16(m1_cat1, std::vector<uint16_t>(ref1.begin(), ref1.begin() + N1), &mr1);
                double c2 = cosine_bf16(m1_cat2, std::vector<uint16_t>(ref2.begin(), ref2.begin() + N2), &mr2);
                CHECK(c0 >= 0.99999 && c1 >= 0.99999 && c2 >= 0.99999,
                      "b%d M=1 3-part pair vs dense_dec: cos=(%.7f,%.7f,%.7f) rel=(%.4f,%.4f,%.4f)", b2, c0, c1, c2, mr0, mr1, mr2);
            } else {
                // Reference M=1 for b3/b14/b16 uses dec_m32 kernel with M=1.
                rt.launch(sk.pair_rot_asum_mwg, (uint32_t)n_part, 1u, 3u, 16u, 1u, 1u,
                          dx, dsuh0, dsuh1, dsuh2, da, sk.pair_asum, 1, K);
                ze_kernel_handle_t km = (b2 == 3) ? sk.dec_m32_b3 : sk.dec_m32[(size_t)exl3_bits2_index(b2)];
                rt.launch(km, (uint32_t)(Ntot / 128), 1u, 1u, 512u, 1u, 1u,
                          da, sk.pair_asum, dw0, dw1, dw2, dsvh0, dsvh1, dsvh2, dout0, dout1, dout2,
                          1, N0, N1, N2, K, 1, 0, n_part);
                m1_cat0 = down16(dout0, N0);
                m1_cat1 = down16(dout1, N1);
                m1_cat2 = down16(dout2, N2);
                double c0 = cosine_bf16(m1_cat0, std::vector<uint16_t>(ref0.begin(), ref0.begin() + N0));
                CHECK(c0 >= 0.99999, "b%d M=1 dec_m32 vs dense_dec: cos=%.7f", b2, c0);
            }

            // Build exact per-row M=1 baselines for rows 0..31 using the same kernel family.
            std::vector<uint16_t> e0((size_t)maxM * N0), e1((size_t)maxM * N1), e2((size_t)maxM * N2);
            for (int r = 0; r < maxM; ++r) {
                void* xr = (uint16_t*)dx + (size_t)r * K;
                if (has_pair) {
                    exl3_pair_dec_launch(rt, sk, p0, &p1, xr, da, a_bytes, dout0, dout1, 1, 1, false, &p2, dout2);
                } else {
                    rt.launch(sk.pair_rot_asum_mwg, (uint32_t)n_part, 1u, 3u, 16u, 1u, 1u,
                              xr, dsuh0, dsuh1, dsuh2, da, sk.pair_asum, 1, K);
                    ze_kernel_handle_t km = (b2 == 3) ? sk.dec_m32_b3 : sk.dec_m32[(size_t)exl3_bits2_index(b2)];
                    rt.launch(km, (uint32_t)(Ntot / 128), 1u, 1u, 512u, 1u, 1u,
                              da, sk.pair_asum, dw0, dw1, dw2, dsvh0, dsvh1, dsvh2, dout0, dout1, dout2,
                              1, N0, N1, N2, K, 1, 0, n_part);
                }
                auto v0 = down16(dout0, N0); auto v1 = down16(dout1, N1); auto v2 = down16(dout2, N2);
                std::memcpy(e0.data() + (size_t)r * N0, v0.data(), N0 * 2);
                std::memcpy(e1.data() + (size_t)r * N1, v1.data(), N1 * 2);
                std::memcpy(e2.data() + (size_t)r * N2, v2.data(), N2 * 2);
            }

            const std::vector<int> ms = has_pair ? std::vector<int>{8, 16, 17, 24, 32} : std::vector<int>{17, 24, 32};
            for (const int M : ms) {
                // Separate outputs (cat_out=0)
                CHECK(exl3_pair_dec_launch(rt, sk, p0, &p1, dx, da, a_bytes, dout0, dout1, M, 1, false, &p2, dout2),
                      "b%d M=%d cat=0 launch failed", b2, M);
                auto a0 = down16(dout0, (size_t)M * N0);
                auto a1 = down16(dout1, (size_t)M * N1);
                auto a2 = down16(dout2, (size_t)M * N2);
                CHECK(std::memcmp(a0.data(), e0.data(), (size_t)M * N0 * 2) == 0 &&
                      std::memcmp(a1.data(), e1.data(), (size_t)M * N1 * 2) == 0 &&
                      std::memcmp(a2.data(), e2.data(), (size_t)M * N2 * 2) == 0,
                      "b%d M=%d cat=0 NOT bit-exact vs M=1 (ndiff > 0)!", b2, M);
                // Concatenated outputs (cat_out=1)
                CHECK(exl3_pair_dec_launch(rt, sk, p0, &p1, dx, da, a_bytes, dout,
                                           (uint16_t*)dout + N0, M, 1, true, &p2, (uint16_t*)dout + N0 + N1),
                      "b%d M=%d cat=1 launch failed", b2, M);
                auto ac = down16(dout, (size_t)M * Ntot);
                int bad = 0;
                for (int r = 0; r < M; ++r) {
                    bad += std::memcmp(ac.data() + (size_t)r * Ntot, e0.data() + (size_t)r * N0, N0 * 2) != 0;
                    bad += std::memcmp(ac.data() + (size_t)r * Ntot + N0, e1.data() + (size_t)r * N1, N1 * 2) != 0;
                    bad += std::memcmp(ac.data() + (size_t)r * Ntot + N0 + N1, e2.data() + (size_t)r * N2, N2 * 2) != 0;
                }
                CHECK(bad == 0, "b%d M=%d cat=1: %d row-slice mismatches vs M=1", b2, M, bad);
            }

            // FP32 lm_head hoisted-Asum parity (b8, b10, b12, b16) across M = 1, 8, 16, 17, 24, 32
            if (b2 == 8 || b2 == 10 || b2 == 12 || b2 == 16) {
                ze_kernel_handle_t k_lmh = rt.get_kernel(m128, "exl3_mul1_lmhead_dec_b" + std::to_string(b2));
                std::vector<float> lm_e((size_t)maxM * N0);
                for (int r = 0; r < maxM; ++r) {
                    void* xr = (uint16_t*)dx + (size_t)r * K;
                    CHECK(exl3_lmhead_dec_ha_launch(rt, sk, b2, xr, dsuh0, dw0, dsvh0, da, a_bytes, df32, 1, N0, K, 1),
                          "lmhead_ha b%d M=1 failed", b2);
                    auto v = downf(df32, N0);
                    std::memcpy(lm_e.data() + (size_t)r * N0, v.data(), N0 * 4);
                }
                // Check against legacy exl3_mul1_lmhead_dec_b*
                rt.launch(k_in_f16, K / 128, 1, 1, 16, 1, 1, dx, dsuh0, da, 1, K);
                rt.launch(k_lmh, N0 / 128, 1, 1, 512, 1, 1, da, dw0, dsvh0, df32_ref, 1, N0, K, 1);
                double lrel = 0;
                double lcos = cosine_f32(std::vector<float>(lm_e.begin(), lm_e.begin() + N0), downf(df32_ref, N0), &lrel);
                CHECK(lcos >= 0.999999 && lrel <= 1e-4, "lmhead_ha b%d vs legacy: cos=%.9f rel=%.2e", b2, lcos, lrel);
                for (const int M : {8, 16, 17, 24, 32}) {
                    CHECK(exl3_lmhead_dec_ha_launch(rt, sk, b2, dx, dsuh0, dw0, dsvh0, da, a_bytes, df32, M, N0, K, 1),
                          "lmhead_ha b%d M=%d failed", b2, M);
                    auto v = downf(df32, (size_t)M * N0);
                    CHECK(std::memcmp(v.data(), lm_e.data(), (size_t)M * N0 * 4) == 0,
                          "lmhead_ha b%d M=%d NOT bit-exact vs M=1!", b2, M);
                }
            }

            rt.free_device(dw0, w0_n * 4); rt.free_device(dw1, w1_n * 4); rt.free_device(dw2, w2_n * 4);
        }
        std::printf("Parity suite complete: %d passed, %d failed\n\n", g_pass, g_fail);

        // ---- 2. Cold-L2 B70 Microbenchmark on real Qwen4-4.17bpw & Muse-4.0bpw shapes ----
        struct BenchShape { const char* tag; int N0, N1, K, b2; };
        const BenchShape bshapes[] = {
            {"qwen4 in_proj_qkv b10", 8192, 0,    2048, 10},
            {"qwen4 in_proj_z   b10", 4096, 0,    2048, 10},
            {"qwen4 out_proj    b10", 2048, 0,    4096, 10},
            {"qwen4 sh gate+up  b10", 512,  512,  2048, 10},
            {"qwen4 qkv(q)      b12", 4096, 0,    2048, 12},
            {"qwen4 k+v         b12", 512,  512,  2048, 12},
            {"qwen4 o_proj      b12", 2048, 0,    4096, 12},
            {"muse  q+gate      b8 ", 4096, 4096, 4096, 8},
            {"muse  k+v         b8 ", 1024, 1024, 4096, 8},
            {"muse  mlp g+u     b8 ", 14336,14336,4096, 8},
            {"muse  mlp_down    b8 ", 4096, 0,   14336, 8},
        };
        std::printf("=== Cold-L2 Microbenchmark (B70 608 GB/s floor) ===\n");
        std::printf("%-22s %3s | %10s %10s %8s | %10s %10s %10s %8s %6s\n",
                    "shape", "M", "old_sk/2x", "new_pair", "speedup", "2x_dec16", "pre_f16", "dec_m32", "vs_2x16", "%peak");
        for (const auto& bs : bshapes) {
            const int N = bs.N0, Nb = bs.N1, Kc = bs.K, b2 = bs.b2, rpb = 2 * b2;
            const int slot = exl3_bits2_index(b2);
            const size_t w0_b = (size_t)(Kc / 128) * rpb * N * 4;
            const size_t w1_b = Nb ? ((size_t)(Kc / 128) * rpb * Nb * 4) : 0;
            const size_t tot_w_b = w0_b + w1_b;
            const int ncopy = (int)std::max<size_t>(2, std::min<size_t>(8, ((size_t)96 << 20) / tot_w_b + 1));
            std::vector<void*> dw0s(ncopy), dw1s(ncopy, nullptr);
            std::vector<uint32_t> tmp(w0_b / 4);
            for (auto& v : tmp) v = ub(rng);
            for (int c = 0; c < ncopy; ++c) {
                dw0s[c] = rt.alloc_device(w0_b, 64); rt.h2d(dw0s[c], tmp.data(), w0_b);
                if (w1_b) { dw1s[c] = rt.alloc_device(w1_b, 64); rt.h2d(dw1s[c], tmp.data(), w1_b); }
                rt.sync();
            }
            const int Mmax = 32;
            void* bx = rt.alloc_device((size_t)Mmax * Kc * 2, 64);
            void* bsu = rt.alloc_device((size_t)Kc * 2, 64);
            void* bsv0 = rt.alloc_device((size_t)N * 2, 64);
            void* bsv1 = Nb ? rt.alloc_device((size_t)Nb * 2, 64) : nullptr;
            void* ba = rt.alloc_device((size_t)2 * Mmax * Kc * 2, 64);
            void* bo0 = rt.alloc_device((size_t)Mmax * (N + Nb) * 2, 64);
            void* bo1 = (uint16_t*)bo0 + N;
            ze_kernel_handle_t k_dec = rt.get_kernel(m128, "exl3_mul1_dense_dec_b" + std::to_string(b2));
            ze_kernel_handle_t k_pre = rt.get_kernel(m256, "exl3_mul1_dense_pre_f16_b" + std::to_string(b2));
            const size_t ba_bytes = (size_t)2 * Mmax * Kc * 2;
            const double floor_us = (double)tot_w_b / 608e3;

            // M=16: old Split-K / single-pass vs new pair_dec
            {
                const int M = 16;
                const int sk0 = exl3_dec_sk_split(N, Kc, sk.target_wgs);
                const int l_old = (Nb ? 2 : 1) * (1 + (sk0 > 1 ? 2 : 1));
                const double t_old = run_timed(rt, iters, l_old, [&](int it) {
                    rt.launch(k_in_f16, Kc / 128, M, 1, 16, 1, 1, bx, bsu, ba, M, Kc);
                    exl3_dense_dec_launch(rt, sk, k_dec, b2, ba, dw0s[it % ncopy], bsv0, bo0, M, N, Kc, 1);
                    if (Nb) {
                        rt.launch(k_in_f16, Kc / 128, M, 1, 16, 1, 1, bx, bsu, ba, M, Kc);
                        exl3_dense_dec_launch(rt, sk, k_dec, b2, ba, dw1s[it % ncopy], bsv1, bo0, M, Nb, Kc, 1);
                    }
                });
                const bool ok_new = (Nb || (N / 128) * 4 >= sk.target_wgs * 3);
                double t_new = 0;
                if (ok_new) {
                    t_new = run_timed(rt, iters, 2, [&](int it) {
                        Q4Exl3Part pa{b2, Kc, N, 0, dw0s[it % ncopy], bsu, bsv0};
                        Q4Exl3Part pb{b2, Kc, Nb, N, dw1s[it % ncopy], bsu, bsv1};
                        exl3_pair_dec_launch(rt, sk, pa, Nb ? &pb : nullptr, bx, ba, ba_bytes, bo0, Nb ? bo1 : nullptr, M, 1, Nb > 0);
                    });
                }
                if (ok_new) {
                    std::printf("%-22s %3d | %9.1fu %9.1fu %7.2fx | %10s %10s %10s %8s %5.1f%%\n",
                                bs.tag, M, t_old, t_new, t_old / t_new, "-", "-", "-", "-", 100.0 * floor_us / t_new);
                } else {
                    std::printf("%-22s %3d | %9.1fu %10s %8s | %10s %10s %10s %8s %5.1f%%\n",
                                bs.tag, M, t_old, "(sk)", "-", "-", "-", "-", "-", 100.0 * floor_us / t_old);
                }
            }
            // M=32: 2x dec16 vs pre_f16 vs dec_m32
            {
                const int M = 32;
                const int sk0 = exl3_dec_sk_split(N, Kc, sk.target_wgs);
                const int l_2x = 2 * (Nb ? 2 : 1) * (1 + (sk0 > 1 ? 2 : 1));
                const double t_2x = run_timed(rt, iters, l_2x, [&](int it) {
                    for (int s = 0; s < 2; ++s) {
                        rt.launch(k_in_f16, Kc / 128, 16, 1, 16, 1, 1, bx, bsu, ba, 16, Kc);
                        exl3_dense_dec_launch(rt, sk, k_dec, b2, ba, dw0s[it % ncopy], bsv0, bo0, 16, N, Kc, 1);
                        if (Nb) {
                            rt.launch(k_in_f16, Kc / 128, 16, 1, 16, 1, 1, bx, bsu, ba, 16, Kc);
                            exl3_dense_dec_launch(rt, sk, k_dec, b2, ba, dw1s[it % ncopy], bsv1, bo0, 16, Nb, Kc, 1);
                        }
                    }
                });
                const int l_pre = Nb ? 4 : 2;
                const double t_pre = run_timed(rt, iters, l_pre, [&](int it) {
                    rt.launch(k_in_f16, Kc / 128, M, 1, 16, 1, 1, bx, bsu, ba, M, Kc);
                    rt.launch(k_pre, (uint32_t)((N + 127) / 128), 1u, 1u, 128u, 1u, 1u, ba, dw0s[it % ncopy], bsv0, bo0, M, N, Kc, 1);
                    if (Nb) {
                        rt.launch(k_in_f16, Kc / 128, M, 1, 16, 1, 1, bx, bsu, ba, M, Kc);
                        rt.launch(k_pre, (uint32_t)((Nb + 127) / 128), 1u, 1u, 128u, 1u, 1u, ba, dw1s[it % ncopy], bsv1, bo0, M, Nb, Kc, 1);
                    }
                });
                const double t_m32 = run_timed(rt, iters, 2, [&](int it) {
                    Q4Exl3Part pa{b2, Kc, N, 0, dw0s[it % ncopy], bsu, bsv0};
                    Q4Exl3Part pb{b2, Kc, Nb, N, dw1s[it % ncopy], bsu, bsv1};
                    exl3_pair_dec_launch(rt, sk, pa, Nb ? &pb : nullptr, bx, ba, ba_bytes, bo0, Nb ? bo1 : nullptr, M, 1, Nb > 0);
                });
                std::printf("%-22s %3d | %10s %10s %8s | %9.1fu %9.1fu %9.1fu %7.2fx %5.1f%%\n",
                            bs.tag, M, "-", "-", "-", t_2x, t_pre, t_m32, t_2x / t_m32, 100.0 * floor_us / t_m32);
            }
            for (int c = 0; c < ncopy; ++c) { rt.free_device(dw0s[c], w0_b); if (dw1s[c]) rt.free_device(dw1s[c], w1_b); }
            rt.free_device(bx, (size_t)Mmax * Kc * 2); rt.free_device(bsu, (size_t)Kc * 2);
            rt.free_device(bsv0, (size_t)N * 2); if (bsv1) rt.free_device(bsv1, (size_t)Nb * 2);
            rt.free_device(ba, ba_bytes); rt.free_device(bo0, (size_t)Mmax * (N + Nb) * 2);
            (void)slot;
        }
        // Check lm_head 248320 x 2048 b10 (Qwen4-4.17bpw) M=16 & M=32
        {
            const int N = 248320, Kc = 2048, b2 = 10;
            const size_t wb = (size_t)(Kc / 128) * 20 * N * 4;
            void* dw = rt.alloc_device(wb, 64);
            void* bx = rt.alloc_device((size_t)32 * Kc * 2, 64);
            void* bsu = rt.alloc_device((size_t)Kc * 2, 64);
            void* bsv = rt.alloc_device((size_t)N * 2, 64);
            void* ba = rt.alloc_device((size_t)32 * Kc * 2, 64);
            void* by = rt.alloc_device((size_t)32 * N * 4, 64);
            ze_kernel_handle_t k_lmh = rt.get_kernel(m128, "exl3_mul1_lmhead_dec_b10");
            const double floor_us = (double)wb / 608e3;
            const double t16_old = run_timed(rt, 12, 2, [&](int) {
                rt.launch(k_in_f16, Kc / 128, 16, 1, 16, 1, 1, bx, bsu, ba, 16, Kc);
                rt.launch(k_lmh, (N + 127) / 128, 1, 1, 512, 1, 1, ba, dw, bsv, by, 16, N, Kc, 1);
            });
            const double t16_new = run_timed(rt, 12, 2, [&](int) {
                exl3_lmhead_dec_ha_launch(rt, sk, b2, bx, bsu, dw, bsv, ba, (size_t)32 * Kc * 2, by, 16, N, Kc, 1);
            });
            const double t32_old = run_timed(rt, 12, 4, [&](int) {
                for (int s = 0; s < 2; ++s) {
                    rt.launch(k_in_f16, Kc / 128, 16, 1, 16, 1, 1, bx, bsu, ba, 16, Kc);
                    rt.launch(k_lmh, (N + 127) / 128, 1, 1, 512, 1, 1, ba, dw, bsv, by, 16, N, Kc, 1);
                }
            });
            const double t32_new = run_timed(rt, 12, 2, [&](int) {
                exl3_lmhead_dec_ha_launch(rt, sk, b2, bx, bsu, dw, bsv, ba, (size_t)32 * Kc * 2, by, 32, N, Kc, 1);
            });
            std::printf("\n%-22s %3d | %9.1fu %9.1fu %7.2fx | %5.1f%% peak\n",
                        "qwen4 lm_head b10", 16, t16_old, t16_new, t16_old / t16_new, 100.0 * floor_us / t16_new);
            std::printf("%-22s %3d | %9.1fu %9.1fu %7.2fx | %5.1f%% peak\n",
                        "qwen4 lm_head b10", 32, t32_old, t32_new, t32_old / t32_new, 100.0 * floor_us / t32_new);
            rt.free_device(dw, wb); rt.free_device(bx, (size_t)32 * Kc * 2); rt.free_device(bsu, (size_t)Kc * 2);
            rt.free_device(bsv, (size_t)N * 2); rt.free_device(ba, (size_t)32 * Kc * 2); rt.free_device(by, (size_t)32 * N * 4);
        }
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
    std::printf("test_exl3_m32_pair_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
