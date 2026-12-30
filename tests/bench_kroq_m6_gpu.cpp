// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Standalone GPU Parity + Interleaved AB/BA Microbench for Wave 2 Lane B (Moonshot M6):
//   1. Quad-matrix M=1 decode (xefitq_v4_quad_dec_m1_{k4,k3} + xefitq_v4_quad_splitk_h128_epilogue)
//      vs 4 separate single-matrix decodes + epilogues (Qwen3.5 GDN qkvz_ba shape).
//   2. M=1 MoE single pre-rotation + folded shared expert (moe_prerot_m1 + gateup_silu_sh + down_sh)
//      vs baseline grouped_m1 + separate shared expert (Qwen3.5-35B shape).
//   3. VerifyXmxM2_16 for H_128 + k4/k3 (xefitq_v4_xmx_m16_i8_verify_h128_{k4,k3})
//      vs DirectRegBatchXmx across M={2,4,8,16}.
//   4. Pillar 3B Fused Verify M<=16 MoE (xefitq_v4_moe_verify_m16_gusu_t512_{k4,k3})
//      vs 2-step grp_xmx_m32 gate+up + bucket_silu_actq_s8 across M={2,4,8,16}.
//
// Build (out-of-tree):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/bench_kroq_m6_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o bench_kroq_m6_gpu
// Run (when a GPU is free):
//   ZE_AFFINITY_MASK=0 ./bench_kroq_m6_gpu kernels

#include "l0_runtime.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_moe_dispatch.hpp"
#include "xefitq_v4_prefill_dispatch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace xe2;

namespace {

uint64_t rng_next(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

int bf16_ulp_diff(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    auto ord = [](uint16_t h) -> int32_t {
        return (h & 0x8000u) ? (0x8000 - static_cast<int32_t>(h & 0x7FFFu))
                             : (0x8000 + static_cast<int32_t>(h & 0x7FFFu));
    };
    return std::abs(ord(a) - ord(b));
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2u;
    return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1u] + v[m]);
}

template <typename FnA, typename FnB>
void bench_abba(L0Runtime& l0, const char* label, int warmup, int rounds, int inner,
                FnA&& fn_a, FnB&& fn_b) {
    for (int i = 0; i < warmup; ++i) { fn_a(); fn_b(); }
    l0.sync();
    std::vector<double> ta, tb;
    ta.reserve(static_cast<size_t>(rounds) * 2u);
    tb.reserve(static_cast<size_t>(rounds) * 2u);
    auto measure = [&](auto&& fn) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < inner; ++i) fn();
        l0.sync();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(inner);
    };
    for (int r = 0; r < rounds; ++r) {
        ta.push_back(measure(fn_a));
        tb.push_back(measure(fn_b));
        tb.push_back(measure(fn_b));
        ta.push_back(measure(fn_a));
    }
    const double ma = median(ta), mb = median(tb);
    std::printf("[ABBA] %-42s | base=%8.2f us | cand=%8.2f us | speedup=%5.2fx\n",
                label, ma, mb, (mb > 0.0) ? (ma / mb) : 0.0);
}

XeFitqV4Linear make_synth_linear(L0Runtime& l0, int K, int N, int k_bits, bool h128_out, uint64_t& rng) {
    XeFitqV4Linear w;
    w.l0 = &l0;
    w.hdr.magic = kKroqMagicKrq1;
    w.hdr.wire_ver_raw = 1u;
    w.hdr.state_bits = 16u;
    w.hdr.n16 = static_cast<uint32_t>(k_bits * 16);
    w.hdr.ka = static_cast<uint32_t>(k_bits);
    w.hdr.p_extra = 0u;
    w.hdr.mask16 = 0u;
    w.hdr.words_per_tile = w.hdr.n16;
    w.hdr.k_in = static_cast<uint32_t>(K);
    w.hdr.k_pad = static_cast<uint32_t>(K);
    w.hdr.n_out = static_cast<uint32_t>(N);
    w.hdr.n_pad = static_cast<uint32_t>(N);
    w.hdr.n_tiles = static_cast<uint32_t>((K >> 4) * (N >> 4));
    w.hdr.flags = h128_out ? kXeFitqV4FlagUseH128Out : 0u;
    w.h_in = XeFitqV4HMode::H128;
    w.h_out = h128_out ? XeFitqV4HMode::H128 : XeFitqV4HMode::Identity;
    w.scales_folded_into_svh = true;
    w.g_scale = 1.0f;

    w.payload_bytes = static_cast<size_t>(w.hdr.n_tiles) * w.hdr.n16 * 2u;
    std::vector<uint16_t> h_pay(w.payload_bytes / 2u);
    for (auto& v : h_pay) v = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
    w.d_payload = l0.alloc_device(w.payload_bytes);
    l0.h2d(w.d_payload, h_pay.data(), w.payload_bytes);

    w.suh_f16_bytes = static_cast<size_t>(K) * 2u;
    std::vector<uint16_t> h_suh(static_cast<size_t>(K));
    for (auto& s : h_suh) s = xefitq_v4_f32_to_fp16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
    w.d_suh_f16 = l0.alloc_device(w.suh_f16_bytes);
    l0.h2d(w.d_suh_f16, h_suh.data(), w.suh_f16_bytes);

    w.svh_f16_bytes = static_cast<size_t>(N) * 2u;
    std::vector<uint16_t> h_svh(static_cast<size_t>(N));
    for (auto& s : h_svh) {
        const float v = 0.2f + 0.0005f * static_cast<float>(rng_next(rng) % 1000u);
        s = xefitq_v4_f32_to_fp16_rne(v);
    }
    w.d_svh_f16 = l0.alloc_device(w.svh_f16_bytes);
    l0.h2d(w.d_svh_f16, h_svh.data(), w.svh_f16_bytes);
    return w;
}

bool bench_quad_m1(L0Runtime& l0, const XeFitqV4Kernels& k, int k_bits) {
    uint64_t rng = 0x1111222233334444ULL + static_cast<uint64_t>(k_bits);
    const int K = 2048;
    const std::array<int, 4> ns = {4096, 2048, 256, 256};
    std::array<XeFitqV4Linear, 4> ws = {
        make_synth_linear(l0, K, ns[0], k_bits, true, rng),
        make_synth_linear(l0, K, ns[1], k_bits, true, rng),
        make_synth_linear(l0, K, ns[2], k_bits, true, rng),
        make_synth_linear(l0, K, ns[3], k_bits, true, rng),
    };
    const int n_tot = ns[0] + ns[1] + ns[2] + ns[3];
    std::vector<uint16_t> h_x(static_cast<size_t>(K));
    for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 2001u) - 1000) * 0.001f);
    void* d_x = l0.alloc_device(static_cast<size_t>(K) * 2u);
    l0.h2d(d_x, h_x.data(), static_cast<size_t>(K) * 2u);

    const size_t out_bytes = static_cast<size_t>(n_tot) * 2u;
    void* d_ref = l0.alloc_device(out_bytes);
    void* d_got = l0.alloc_device(out_bytes);
    const size_t part_bytes = static_cast<size_t>(n_tot) * 8u * sizeof(float);
    void* d_part = l0.alloc_device(part_bytes);

    ze_kernel_handle_t sk = (k_bits == 4) ? k.k_dec_m1_k4 : k.k_dec_m1_k3;
    ze_kernel_handle_t qk = (k_bits == 4) ? k.k_quad_m1_k4 : k.k_quad_m1_k3;
    if (!sk || !qk || !k.k_splitk_epilogue || !k.k_quad_splitk_epi) {
        std::fprintf(stderr, "[SKIP] quad M1 k%d missing kernels\n", k_bits);
        l0.free_device(d_x, static_cast<size_t>(K) * 2u);
        l0.free_device(d_ref, out_bytes);
        l0.free_device(d_got, out_bytes);
        l0.free_device(d_part, part_bytes);
        return false;
    }

    std::array<int, 4> ks{};
    std::array<float*, 4> p_ptr{};
    size_t poff = 0;
    for (int i = 0; i < 4; ++i) {
        ks[i] = xefitq_v4_choose_m1_ksplits(k, ws[i], ns[i], K, d_part, part_bytes);
        p_ptr[i] = reinterpret_cast<float*>(static_cast<uint8_t*>(d_part) + poff);
        poff += static_cast<size_t>(ks[i]) * static_cast<size_t>(ns[i]) * sizeof(float);
    }

    auto run_base = [&](void* dst) {
        int off = 0;
        for (int i = 0; i < 4; ++i) {
            auto* out_i = static_cast<uint16_t*>(dst) + off;
            const uint32_t gx = static_cast<uint32_t>((ns[i] >> 7) * ks[i]);
            l0.launch(sk, gx, 1u, 1u, 512u, 1u, 1u,
                      ws[i].d_payload, d_x, ws[i].d_suh_f16, ws[i].d_svh_f16,
                      out_i, p_ptr[i], ns[i], ns[i], K, 2, 2, 2, ks[i]);
            if (ks[i] > 1) {
                l0.launch(k.k_splitk_epilogue, static_cast<uint32_t>(ns[i] >> 7), 1u, 1u, 128u, 1u, 1u,
                          p_ptr[i], ws[i].d_svh_f16, out_i, ns[i], ns[i], ks[i], 2);
            }
            off += ns[i];
        }
    };
    auto run_quad = [&](void* dst) {
        auto* o0 = static_cast<uint16_t*>(dst);
        auto* o1 = o0 + ns[0];
        auto* o2 = o1 + ns[1];
        auto* o3 = o2 + ns[2];
        const uint32_t gx = static_cast<uint32_t>((ns[0] >> 7) * ks[0] + (ns[1] >> 7) * ks[1] +
                                                  (ns[2] >> 7) * ks[2] + (ns[3] >> 7) * ks[3]);
        l0.launch(qk, gx, 1u, 1u, 512u, 1u, 1u,
                  ws[0].d_payload, ws[1].d_payload, ws[2].d_payload, ws[3].d_payload, d_x,
                  ws[0].d_suh_f16, ws[1].d_suh_f16, ws[2].d_suh_f16, ws[3].d_suh_f16,
                  ws[0].d_svh_f16, ws[1].d_svh_f16, ws[2].d_svh_f16, ws[3].d_svh_f16,
                  o0, o1, o2, o3, p_ptr[0], p_ptr[1], p_ptr[2], p_ptr[3],
                  ns[0], ns[0], ns[1], ns[1], ns[2], ns[2], ns[3], ns[3], K,
                  2, 2, 2, 2, 2, 2, ks[0], ks[1], ks[2], ks[3]);
        const uint32_t egx = static_cast<uint32_t>(((ks[0] > 1) ? (ns[0] >> 7) : 0) +
                                                   ((ks[1] > 1) ? (ns[1] >> 7) : 0) +
                                                   ((ks[2] > 1) ? (ns[2] >> 7) : 0) +
                                                   ((ks[3] > 1) ? (ns[3] >> 7) : 0));
        if (egx > 0u) {
            l0.launch(k.k_quad_splitk_epi, egx, 1u, 1u, 128u, 1u, 1u,
                      p_ptr[0], p_ptr[1], p_ptr[2], p_ptr[3],
                      ws[0].d_svh_f16, ws[1].d_svh_f16, ws[2].d_svh_f16, ws[3].d_svh_f16,
                      o0, o1, o2, o3,
                      ns[0], ns[0], ks[0], ns[1], ns[1], ks[1],
                      ns[2], ns[2], ks[2], ns[3], ns[3], ks[3], 2);
        }
    };

    run_base(d_ref);
    run_quad(d_got);
    l0.sync();
    std::vector<uint16_t> h_ref(static_cast<size_t>(n_tot)), h_got(static_cast<size_t>(n_tot));
    l0.d2h(h_ref.data(), d_ref, out_bytes);
    l0.d2h(h_got.data(), d_got, out_bytes);
    int max_ulp = 0;
    for (int i = 0; i < n_tot; ++i) max_ulp = std::max(max_ulp, bf16_ulp_diff(h_ref[i], h_got[i]));
    std::printf("[PARITY] quad_m1_k%d max_ulp=%d (expect 0)\n", k_bits, max_ulp);

    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "quad_m1_k%d (qkvz_ba 2048->6656)", k_bits);
    bench_abba(l0, lbl, 10, 11, 20, [&]() { run_base(d_ref); }, [&]() { run_quad(d_got); });

    l0.free_device(d_x, static_cast<size_t>(K) * 2u);
    l0.free_device(d_ref, out_bytes);
    l0.free_device(d_got, out_bytes);
    l0.free_device(d_part, part_bytes);
    return max_ulp == 0;
}

bool bench_verify_h128(L0Runtime& l0, const XeFitqV4Kernels& k, int k_bits) {
    uint64_t rng = 0x5555666677778888ULL + static_cast<uint64_t>(k_bits);
    const int K = 2048, N = 2048;
    XeFitqV4Linear w = make_synth_linear(l0, K, N, k_bits, true, rng);
    const int max_m = 16;
    std::vector<int8_t> h_a8(static_cast<size_t>(max_m) * K);
    std::vector<float> h_sx(static_cast<size_t>(max_m));
    for (auto& v : h_a8) v = static_cast<int8_t>(static_cast<int>(rng_next(rng) % 255u) - 127);
    for (auto& s : h_sx) s = 0.01f + 0.00005f * static_cast<float>(rng_next(rng) % 1000u);

    void* d_a8 = l0.alloc_device(h_a8.size());
    void* d_sx = l0.alloc_device(h_sx.size() * sizeof(float));
    void* d_ref = l0.alloc_device(static_cast<size_t>(max_m) * N * 2u);
    void* d_got = l0.alloc_device(static_cast<size_t>(max_m) * N * 2u);
    l0.h2d(d_a8, h_a8.data(), h_a8.size());
    l0.h2d(d_sx, h_sx.data(), h_sx.size() * sizeof(float));

    bool all_ok = true;
    for (int M : {2, 4, 8, 16}) {
        XeFitqV4EnvFlags env_base{}; env_base.no_verify_xmx = true;
        auto run_base = [&]() {
            xefitq_v4_launch_prefill_linear(
                l0, k, w, d_a8, d_sx, nullptr, 0, nullptr, d_ref, M, N, 0,
                Exl3PrefillDtype::Auto, false, env_base, []() {});
        };
        auto run_cand = [&]() {
            xefitq_v4_launch_verify_m2_16(l0, k, w, d_a8, d_sx, d_got, M, N, 0);
        };
        run_base();
        run_cand();
        l0.sync();
        std::vector<uint16_t> h_ref(static_cast<size_t>(M) * N), h_got(static_cast<size_t>(M) * N);
        l0.d2h(h_ref.data(), d_ref, h_ref.size() * 2u);
        l0.d2h(h_got.data(), d_got, h_got.size() * 2u);
        int max_ulp = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) max_ulp = std::max(max_ulp, bf16_ulp_diff(h_ref[i], h_got[i]));
        std::printf("[PARITY] verify_h128_k%d M=%2d max_ulp=%d\n", k_bits, M, max_ulp);
        if (max_ulp > 1) all_ok = false;

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "verify_h128_k%d M=%2d (2048x2048)", k_bits, M);
        bench_abba(l0, lbl, 10, 11, 20, run_base, run_cand);
    }

    l0.free_device(d_a8, h_a8.size());
    l0.free_device(d_sx, h_sx.size() * sizeof(float));
    l0.free_device(d_ref, static_cast<size_t>(max_m) * N * 2u);
    l0.free_device(d_got, static_cast<size_t>(max_m) * N * 2u);
    return all_ok;
}

bool bench_moe_m6(L0Runtime& l0, const XeFitqV4Kernels& k, int k_bits) {
    uint64_t rng = 0xCAFEBABE00001234ULL + static_cast<uint64_t>(k_bits);
    const int H = 2048, I = 512, E = 32, top_k = 8;
    const uint32_t n16 = static_cast<uint32_t>(k_bits * 16);
    const uint64_t gu_bytes = static_cast<uint64_t>(H >> 4) * (I >> 4) * n16 * 2ULL;
    const uint64_t dn_bytes = static_cast<uint64_t>(I >> 4) * (H >> 4) * n16 * 2ULL;
    const auto align4k = [](uint64_t v) { return (v + 4095ULL) & ~4095ULL; };
    const uint32_t gate_off = 0u;
    const uint32_t up_off = static_cast<uint32_t>(align4k(gu_bytes));
    const uint32_t down_off = static_cast<uint32_t>(align4k(up_off + gu_bytes));
    const uint64_t stride = align4k(down_off + dn_bytes);
    const uint32_t suh_stride = static_cast<uint32_t>(2 * H + I);
    const uint32_t svh_stride = static_cast<uint32_t>(2 * I + H);

    std::vector<uint8_t> h_slab(static_cast<size_t>(E) * stride, 0u);
    std::vector<XeFitqV4MoeExpertDevMeta> h_meta(static_cast<size_t>(E));
    std::vector<uint16_t> h_suh(static_cast<size_t>(E) * suh_stride);
    std::vector<uint16_t> h_svh(static_cast<size_t>(E) * svh_stride);

    XeFitqV4Header hdr{};
    hdr.state_bits = 16u; hdr.n16 = n16; hdr.ka = static_cast<uint32_t>(k_bits); hdr.mask16 = 0u;
    for (int e = 0; e < E; ++e) {
        uint8_t* ep = h_slab.data() + static_cast<size_t>(e) * stride;
        for (uint64_t i = 0; i < gu_bytes; ++i) {
            ep[gate_off + i] = static_cast<uint8_t>(rng_next(rng) & 0xFFu);
            ep[up_off + i] = static_cast<uint8_t>(rng_next(rng) & 0xFFu);
        }
        for (uint64_t i = 0; i < dn_bytes; ++i) ep[down_off + i] = static_cast<uint8_t>(rng_next(rng) & 0xFFu);
        xefitq_v4_moe_repack_w2d_inplace(ep + gate_off, H, I, k_bits);
        xefitq_v4_moe_repack_w2d_inplace(ep + up_off, H, I, k_bits);
        xefitq_v4_moe_repack_w2d_inplace(ep + down_off, I, H, k_bits);

        auto m = make_xefitq_v4_moe_dev_meta(
            gate_off, up_off, down_off, hdr, hdr, hdr,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f, false);
        m.gate_flags |= kXeFitqMoeFlagW2dLayout;
        m.up_flags |= kXeFitqMoeFlagW2dLayout;
        m.down_flags |= kXeFitqMoeFlagW2dLayout;
        h_meta[static_cast<size_t>(e)] = m;
    }
    for (auto& s : h_suh) s = f32_to_bf16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
    for (auto& s : h_svh) s = xefitq_v4_f32_to_fp16_rne(0.2f + 0.0003f * static_cast<float>(rng_next(rng) % 1000u));

    void* d_slab = l0.alloc_device(h_slab.size());
    void* d_meta = l0.alloc_device(h_meta.size() * sizeof(XeFitqV4MoeExpertDevMeta));
    void* d_suh = l0.alloc_device(h_suh.size() * 2u);
    void* d_svh = l0.alloc_device(h_svh.size() * 2u);
    l0.h2d(d_slab, h_slab.data(), h_slab.size());
    l0.h2d(d_meta, h_meta.data(), h_meta.size() * sizeof(XeFitqV4MoeExpertDevMeta));
    l0.h2d(d_suh, h_suh.data(), h_suh.size() * 2u);
    l0.h2d(d_svh, h_svh.data(), h_svh.size() * 2u);

    // Dense shared expert weights (raw canonical layout).
    XeFitqV4Linear sh_g = make_synth_linear(l0, H, I, k_bits, true, rng);
    XeFitqV4Linear sh_u = make_synth_linear(l0, H, I, k_bits, true, rng);
    XeFitqV4Linear sh_d = make_synth_linear(l0, I, H, k_bits, true, rng);

    std::vector<uint16_t> h_x(static_cast<size_t>(H));
    for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 2001u) - 1000) * 0.001f);
    std::vector<int> h_ids = {0, 3, 7, 11, 14, 19, 25, 30};
    void* d_x = l0.alloc_device(static_cast<size_t>(H) * 2u);
    void* d_ids = l0.alloc_device(static_cast<size_t>(top_k) * sizeof(int));
    void* d_x_rot = l0.alloc_device(static_cast<size_t>(top_k + 1) * 2u * H * 2u);
    void* d_exp_act = l0.alloc_device(static_cast<size_t>(top_k) * I * 2u);
    void* d_exp_out_base = l0.alloc_device(static_cast<size_t>(top_k) * H * 2u);
    void* d_exp_out_cand = l0.alloc_device(static_cast<size_t>(top_k) * H * 2u);
    void* d_sh_act = l0.alloc_device(static_cast<size_t>(I) * 2u);
    void* d_sh_out = l0.alloc_device(static_cast<size_t>(H) * 2u);
    l0.h2d(d_x, h_x.data(), static_cast<size_t>(H) * 2u);
    l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(top_k) * sizeof(int));

    const uint32_t sh_g_fl = pack_xefitq_v4_moe_proj_flags(sh_g.hdr, sh_g.h_in, sh_g.h_out, 2u, false);
    const uint32_t sh_u_fl = pack_xefitq_v4_moe_proj_flags(sh_u.hdr, sh_u.h_in, sh_u.h_out, 2u, false);
    const uint32_t sh_d_fl = pack_xefitq_v4_moe_proj_flags(sh_d.hdr, sh_d.h_in, sh_d.h_out, 2u, false);

    auto run_base_m1 = [&]() {
        xefitq_v4_launch_moe_grouped_m1_gateup_silu(
            l0, k, d_slab, d_meta, d_suh, d_svh, d_ids, d_x, d_exp_act,
            stride, suh_stride, svh_stride, H, I, top_k, E, E, 0, 1, top_k);
        xefitq_v4_launch_moe_grouped_m1_down(
            l0, k, d_slab, d_meta, d_suh, d_svh, d_ids, d_exp_act, d_exp_out_base,
            stride, suh_stride, svh_stride, H, I, top_k, E, E, 0, 1);
    };
    auto run_cand_m1 = [&]() {
        xefitq_v4_launch_moe_prerot_m1(
            l0, k, d_meta, d_suh, d_ids, d_x, d_x_rot, sh_g.d_suh_f16, sh_u.d_suh_f16,
            suh_stride, H, top_k, E, E, 0, 1, top_k, 1, sh_g_fl, sh_u_fl);
        xefitq_v4_launch_moe_grouped_m1_gateup_silu_sh(
            l0, k, d_slab, d_meta, d_svh, d_ids, d_x_rot, d_exp_act,
            sh_g.d_payload, sh_u.d_payload, sh_g.d_svh_f16, sh_u.d_svh_f16, d_sh_act,
            stride, svh_stride, H, I, top_k, E, E, 0, 1, 1, n16, n16, sh_g_fl, sh_u_fl, 1.0f, 1.0f);
        xefitq_v4_launch_moe_grouped_m1_down_sh(
            l0, k, d_slab, d_meta, d_suh, d_svh, d_ids, d_exp_act, d_exp_out_cand,
            sh_d.d_payload, sh_d.d_suh_f16, sh_d.d_svh_f16, d_sh_act, d_sh_out,
            stride, suh_stride, svh_stride, H, I, top_k, E, E, 0, 1, 1, n16, sh_d_fl, 1.0f);
    };

    run_base_m1();
    run_cand_m1();
    l0.sync();
    std::vector<uint16_t> h_eb(static_cast<size_t>(top_k) * H), h_ec(static_cast<size_t>(top_k) * H);
    l0.d2h(h_eb.data(), d_exp_out_base, h_eb.size() * 2u);
    l0.d2h(h_ec.data(), d_exp_out_cand, h_ec.size() * 2u);
    int max_ulp = 0;
    for (size_t i = 0; i < h_eb.size(); ++i) max_ulp = std::max(max_ulp, bf16_ulp_diff(h_eb[i], h_ec[i]));
    std::printf("[PARITY] moe_m1_prerot_sh_k%d routed max_ulp=%d (expect 0)\n", k_bits, max_ulp);

    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "moe_m1_prerot_sh_k%d (routed+sh vs routed)", k_bits);
    bench_abba(l0, lbl, 10, 11, 20, run_base_m1, run_cand_m1);

    // Pillar 3B verify_m16_gusu_t512 parity + AB/BA (M=8 -> P=64 across 8 experts = 8 rows/expert).
    const int Mv = 8, Pv = Mv * top_k;
    std::vector<int> h_tiles(static_cast<size_t>(top_k) * 3u);
    for (int t = 0; t < top_k; ++t) {
        h_tiles[3 * t + 0] = h_ids[static_cast<size_t>(t)];
        h_tiles[3 * t + 1] = t * Mv;
        h_tiles[3 * t + 2] = Mv;
    }
    int h_ntiles = top_k;
    std::vector<int> h_perm(static_cast<size_t>(Pv));
    std::vector<int> h_topk_v(static_cast<size_t>(Pv));
    for (int t = 0; t < top_k; ++t) {
        for (int r = 0; r < Mv; ++r) {
            const int idx = t * Mv + r;
            h_perm[static_cast<size_t>(idx)] = idx;
            h_topk_v[static_cast<size_t>(idx)] = h_ids[static_cast<size_t>(t)];
        }
    }
    std::vector<int8_t> h_a8g(static_cast<size_t>(Pv) * H), h_a8u(static_cast<size_t>(Pv) * H);
    std::vector<float> h_sxg(static_cast<size_t>(Pv)), h_sxu(static_cast<size_t>(Pv));
    for (auto& v : h_a8g) v = static_cast<int8_t>(static_cast<int>(rng_next(rng) % 255u) - 127);
    for (auto& v : h_a8u) v = static_cast<int8_t>(static_cast<int>(rng_next(rng) % 255u) - 127);
    for (int i = 0; i < Pv; ++i) { h_sxg[i] = 0.02f; h_sxu[i] = 0.02f; }

    void* d_tiles = l0.alloc_device(h_tiles.size() * sizeof(int));
    void* d_ntiles = l0.alloc_device(sizeof(int));
    void* d_perm = l0.alloc_device(h_perm.size() * sizeof(int));
    void* d_topk_v = l0.alloc_device(h_topk_v.size() * sizeof(int));
    void* d_a8g = l0.alloc_device(h_a8g.size());
    void* d_a8u = l0.alloc_device(h_a8u.size());
    void* d_sxg = l0.alloc_device(h_sxg.size() * sizeof(float));
    void* d_sxu = l0.alloc_device(h_sxu.size() * sizeof(float));
    void* d_gu_tmp = l0.alloc_device(static_cast<size_t>(Pv) * 2u * I * 2u);
    void* d_out_a8_base = l0.alloc_device(static_cast<size_t>(Pv) * I);
    void* d_out_sx_base = l0.alloc_device(static_cast<size_t>(Pv) * sizeof(float));
    void* d_out_a8_cand = l0.alloc_device(static_cast<size_t>(Pv) * I);
    void* d_out_sx_cand = l0.alloc_device(static_cast<size_t>(Pv) * sizeof(float));
    l0.h2d(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(int));
    l0.h2d(d_ntiles, &h_ntiles, sizeof(int));
    l0.h2d(d_perm, h_perm.data(), h_perm.size() * sizeof(int));
    l0.h2d(d_topk_v, h_topk_v.data(), h_topk_v.size() * sizeof(int));
    l0.h2d(d_a8g, h_a8g.data(), h_a8g.size());
    l0.h2d(d_a8u, h_a8u.data(), h_a8u.size());
    l0.h2d(d_sxg, h_sxg.data(), h_sxg.size() * sizeof(float));
    l0.h2d(d_sxu, h_sxu.data(), h_sxu.size() * sizeof(float));

    auto run_base_v = [&]() {
        uint16_t* d_up = static_cast<uint16_t*>(d_gu_tmp) + static_cast<size_t>(Pv) * I;
        xefitq_v4_launch_moe_grp_xmx_m32(
            l0, k, k_bits, d_slab, d_meta, d_svh, d_tiles, d_ntiles, nullptr,
            d_a8g, d_sxg, d_a8u, d_sxu, d_gu_tmp, stride, svh_stride,
            Pv, top_k, H, I, I, 0, 2, E, E, 0, 1);
        xefitq_v4_launch_moe_bucket_silu_actq_s8(
            l0, k, d_gu_tmp, d_up, d_perm, d_topk_v, d_meta, d_suh,
            d_out_a8_base, d_out_sx_base, suh_stride, H, I, Pv, E, E, 0, 1);
    };
    auto run_cand_v = [&]() {
        xefitq_v4_launch_moe_verify_m16_gusu(
            l0, k, k_bits, d_slab, d_meta, d_svh, d_suh, d_tiles, d_ntiles,
            d_a8g, d_sxg, d_a8u, d_sxu, d_out_a8_cand, d_out_sx_cand,
            stride, svh_stride, suh_stride, Pv, top_k, H, I, E, E, 0, 1);
    };

    run_base_v();
    run_cand_v();
    l0.sync();
    std::vector<int8_t> h_ab(static_cast<size_t>(Pv) * I), h_ac(static_cast<size_t>(Pv) * I);
    l0.d2h(h_ab.data(), d_out_a8_base, h_ab.size());
    l0.d2h(h_ac.data(), d_out_a8_cand, h_ac.size());
    int max_i8_diff = 0;
    for (size_t i = 0; i < h_ab.size(); ++i) max_i8_diff = std::max(max_i8_diff, std::abs(int(h_ab[i]) - int(h_ac[i])));
    std::printf("[PARITY] verify_m16_gusu_t512_k%d M=8 max_i8_diff=%d\n", k_bits, max_i8_diff);

    std::snprintf(lbl, sizeof(lbl), "verify_m16_gusu_t512_k%d M=8 (2048->512)", k_bits);
    bench_abba(l0, lbl, 10, 11, 20, run_base_v, run_cand_v);

    l0.free_device(d_tiles, h_tiles.size() * sizeof(int));
    l0.free_device(d_ntiles, sizeof(int));
    l0.free_device(d_perm, h_perm.size() * sizeof(int));
    l0.free_device(d_topk_v, h_topk_v.size() * sizeof(int));
    l0.free_device(d_a8g, h_a8g.size());
    l0.free_device(d_a8u, h_a8u.size());
    l0.free_device(d_sxg, h_sxg.size() * sizeof(float));
    l0.free_device(d_sxu, h_sxu.size() * sizeof(float));
    l0.free_device(d_gu_tmp, static_cast<size_t>(Pv) * 2u * I * 2u);
    l0.free_device(d_out_a8_base, static_cast<size_t>(Pv) * I);
    l0.free_device(d_out_sx_base, static_cast<size_t>(Pv) * sizeof(float));
    l0.free_device(d_out_a8_cand, static_cast<size_t>(Pv) * I);
    l0.free_device(d_out_sx_cand, static_cast<size_t>(Pv) * sizeof(float));

    l0.free_device(d_x, static_cast<size_t>(H) * 2u);
    l0.free_device(d_ids, static_cast<size_t>(top_k) * sizeof(int));
    l0.free_device(d_x_rot, static_cast<size_t>(top_k + 1) * 2u * H * 2u);
    l0.free_device(d_exp_act, static_cast<size_t>(top_k) * I * 2u);
    l0.free_device(d_exp_out_base, static_cast<size_t>(top_k) * H * 2u);
    l0.free_device(d_exp_out_cand, static_cast<size_t>(top_k) * H * 2u);
    l0.free_device(d_sh_act, static_cast<size_t>(I) * 2u);
    l0.free_device(d_sh_out, static_cast<size_t>(H) * 2u);
    l0.free_device(d_slab, h_slab.size());
    l0.free_device(d_meta, h_meta.size() * sizeof(XeFitqV4MoeExpertDevMeta));
    l0.free_device(d_suh, h_suh.size() * 2u);
    l0.free_device(d_svh, h_svh.size() * 2u);
    return max_ulp == 0 && max_i8_diff <= 1;
}

} // namespace

int main(int argc, char** argv) {
    const std::string kdir = (argc > 1) ? argv[1] : "kernels";
    L0Runtime l0(0);
    XeFitqV4Kernels k;
    if (!k.try_load(l0, kdir)) {
        std::fprintf(stderr, "[ERROR] Failed to load KroQ kernels from %s\n", kdir.c_str());
        return 1;
    }
    std::printf("bench_kroq_m6_gpu: arch=%s loaded verify_h128=%d moe_sh=%d verify_m16_gusu_t512_k4=%d\n",
                l0.arch_tag_.c_str(),
                static_cast<int>(k.k_verify_m16_h128_k4 != nullptr && k.k_verify_m16_h128_k3 != nullptr),
                static_cast<int>(k.has_moe_grouped_sh()),
                static_cast<int>(k.has_moe_verify_m16_gusu(4, 512)));

    bool ok = true;
    ok &= bench_quad_m1(l0, k, 4);
    ok &= bench_quad_m1(l0, k, 3);
    ok &= bench_verify_h128(l0, k, 4);
    ok &= bench_verify_h128(l0, k, 3);
    ok &= bench_moe_m6(l0, k, 4);
    ok &= bench_moe_m6(l0, k, 3);
    return ok ? 0 : 1;
}
