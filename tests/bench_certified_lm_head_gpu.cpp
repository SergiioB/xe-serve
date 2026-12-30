// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Standalone GPU microbenchmark for the provably lossless two-stage certified lm_head.
// Compares the full BF16 lm_head pipeline (lm_head_bf16_gemv_softcap + argmax + top-64)
// against the certified INT6-g128 bounds + compaction + sparse BF16 rescore pipeline on the
// real Qwen4 head geometry (default 248320 x 2048), and asserts exact top-1/top-64 parity
// and bit-identical rescored logits for every top-64 candidate.
//
// Build (CMake, out-of-tree):
//   cmake --build <build-dir> --target bench_certified_lm_head_gpu -j4
// Run (only from Wave 4 with the GPU lock):
//   flock /tmp/xe-gpu1.lock <build-dir>/bench_certified_lm_head_gpu <kernel_dir> [device=1]
//       [V=248320] [H=2048] [iters=20]
#include "l0_runtime.hpp"
#include "xe_core/certified_lm_head.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;
using namespace xe2::core;

static int g_fail = 0;
#define CHECK(cond, ...)                                                                                \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            ++g_fail;                                                                                   \
            std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond);                             \
            std::printf(__VA_ARGS__);                                                                   \
            std::printf("\n");                                                                          \
        }                                                                                               \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=1] [V=248320] [H=2048] [iters=20]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 1;
    const int V = argc > 3 ? std::atoi(argv[3]) : 248320;
    const int H = argc > 4 ? std::atoi(argv[4]) : 2048;
    const int iters = argc > 5 ? std::atoi(argv[5]) : 20;
    if (V < 64 || V > 262144 || (H % 128) != 0 || H < 128 || iters <= 0) {
        std::fprintf(stderr, "invalid geometry V=%d H=%d iters=%d\n", V, H, iters);
        return 2;
    }

    L0Runtime rt(dev);
    const std::string opts256 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const std::string opts128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
    auto mod_cert = rt.load_module(kdir, "xe_certified_lm_head", opts256);
    auto mod_xe2 = rt.load_module(kdir, "xe2_ops", opts256);
    auto mod_q4 = rt.load_module(kdir, "qwen4_ops_decode128", opts128);
    auto k_bounds = rt.get_kernel(mod_cert, "xe_lmhead_int6_bounds_bf16");
    auto k_compact = rt.get_kernel(mod_cert, "xe_lmhead_compact_survivors_bf16");
    auto k_rescore = rt.get_kernel(mod_cert, "xe_lmhead_rescore_bf16_sparse");
    auto k_full = rt.get_kernel(mod_xe2, "lm_head_bf16_gemv_softcap");
    auto k_argmax2 = rt.get_kernel(mod_xe2, "argmax_reduce_stage2");
    auto k_topk_s1 = rt.get_kernel(mod_q4, "qwen4_topk64_s1");
    auto k_topk_s2 = rt.get_kernel(mod_q4, "qwen4_topk64_s2");

    // Deterministic synthetic BF16 head: triangular-ish bounded weights, std ~0.045.
    std::printf("[init] V=%d H=%d bf16=%.3f GiB iters=%d\n", V, H,
                (double)V * (double)H * 2.0 / (1024.0 * 1024.0 * 1024.0), iters);
    std::vector<uint16_t> W((size_t)V * (size_t)H);
    uint64_t st = 0x9e3779b97f4a7c15ULL;
    auto next_u32 = [&]() -> uint32_t {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return static_cast<uint32_t>(st >> 16);
    };
    for (size_t i = 0; i < W.size(); ++i) {
        const float u1 = (static_cast<float>(next_u32() & 0xFFFFFFFFu) / 4294967296.0f) * 2.0f - 1.0f;
        const float u2 = (static_cast<float>(next_u32() & 0xFFFFFFFFu) / 4294967296.0f) * 2.0f - 1.0f;
        W[i] = cert_f32_to_bf16_rn(0.05f * (u1 + u2));
    }
    const CertifiedLmHeadPack pack = pack_certified_lm_head(W.data(), V, H);
    if (pack.packed_w.empty()) {
        std::fprintf(stderr, "pack failed\n");
        return 1;
    }

    // Hidden state after final RMSNorm: ||x||_2 = sqrt(H).
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<uint16_t> x((size_t)H);
    {
        std::vector<float> xf((size_t)H);
        double n2 = 0.0;
        for (int i = 0; i < H; ++i) { xf[(size_t)i] = g(rng); n2 += (double)xf[(size_t)i] * xf[(size_t)i]; }
        const float sc = (n2 > 0.0) ? (float)std::sqrt((double)H / n2) : 1.0f;
        for (int i = 0; i < H; ++i) x[(size_t)i] = cert_f32_to_bf16_rn(xf[(size_t)i] * sc);
    }

    const int max_surv = std::max(64, (int)((float)V * kCertLmHeadMaxSurvivorFraction));
    const int n_chunks = (V + 2047) / 2048;
    if (n_chunks > 128) {
        std::fprintf(stderr, "V=%d needs %d chunks > 128\n", V, n_chunks);
        return 1;
    }

    void* dW = rt.alloc_device(W.size() * sizeof(uint16_t), 64);
    void* dx = rt.alloc_device(x.size() * sizeof(uint16_t), 64);
    void* d_packed = rt.alloc_device(pack.packed_w.size() * sizeof(uint16_t), 64);
    void* d_scales = rt.alloc_device(pack.scales.size() * sizeof(uint16_t), 64);
    void* d_eps = rt.alloc_device(pack.eps_row.size() * sizeof(float), 64);
    void* d_lb = rt.alloc_device((size_t)V * sizeof(float), 64);
    void* d_ub = rt.alloc_device((size_t)V * sizeof(float), 64);
    void* d_ids = rt.alloc_device((size_t)max_surv * sizeof(int), 64);
    void* d_count = rt.alloc_device(sizeof(int), 64);
    void* d_logits_full = rt.alloc_device((size_t)V * sizeof(float), 64);
    void* d_logits_cert = rt.alloc_device((size_t)V * sizeof(float), 64);
    void* d_part_val = rt.alloc_device((size_t)n_chunks * 64 * sizeof(float), 64);
    void* d_part_idx = rt.alloc_device((size_t)n_chunks * 64 * sizeof(int), 64);
    void* d_topk_val = rt.alloc_device(64 * sizeof(float), 64);
    void* d_topk_idx = rt.alloc_device(64 * sizeof(int), 64);
    void* d_wg_val = rt.alloc_device(256 * sizeof(float), 64);
    void* d_wg_idx = rt.alloc_device(256 * sizeof(int), 64);
    void* d_tok = rt.alloc_device(sizeof(int), 64);

    rt.h2d(dW, W.data(), W.size() * sizeof(uint16_t));
    rt.h2d(dx, x.data(), x.size() * sizeof(uint16_t));
    rt.h2d(d_packed, pack.packed_w.data(), pack.packed_w.size() * sizeof(uint16_t));
    rt.h2d(d_scales, pack.scales.data(), pack.scales.size() * sizeof(uint16_t));
    rt.h2d(d_eps, pack.eps_row.data(), pack.eps_row.size() * sizeof(float));
    rt.sync();

    const uint32_t nwg_full = (uint32_t)((V + 7) / 8);
    const uint32_t nwg_bounds = (uint32_t)((V + 7) / 8);
    const uint32_t nwg_rescore = 256u;
    const uint32_t n_chunk_groups = (uint32_t)((n_chunks + 3) / 4);

    auto launch_topk = [&](void* d_logits) {
        rt.launch(k_topk_s1, n_chunk_groups, 1, 1, 64, 1, 1, d_logits, d_part_val, d_part_idx, V, n_chunks);
        rt.launch(k_topk_s2, 1, 1, 1, 256, 1, 1, d_part_val, d_part_idx, d_topk_val, d_topk_idx, n_chunks, 64);
    };
    auto launch_full = [&]() {
        rt.launch(k_full, nwg_full, 1, 1, 128, 1, 1, dx, dW, d_logits_full, d_wg_val, d_wg_idx,
                  1, V, H, 0.0f);
        rt.launch(k_argmax2, 1, 1, 1, 256, 1, 1, d_wg_val, d_wg_idx, d_tok, (int)nwg_full);
        launch_topk(d_logits_full);
    };
    auto launch_cert = [&](int tau_k) {
        rt.launch(k_bounds, nwg_bounds, 1, 1, 128, 1, 1, dx, d_packed, d_scales, d_eps,
                  d_lb, d_ub, d_logits_cert, V, H);
        launch_topk(d_lb); // writes d_topk_val[0..63] = sorted top-64 lower bounds
        rt.memset_zero(d_count, sizeof(int));
        rt.launch(k_compact, 128, 1, 1, 256, 1, 1, d_ub,
                  static_cast<float*>(d_topk_val) + (tau_k - 1), d_ids, d_count, V, max_surv);
        rt.launch(k_rescore, nwg_rescore, 1, 1, 128, 1, 1, dx, dW, d_ids, d_count,
                  d_logits_cert, d_wg_val, d_wg_idx, V, H, max_surv, 0.0f, 1);
        rt.launch(k_argmax2, 1, 1, 1, 256, 1, 1, d_wg_val, d_wg_idx, d_tok, (int)nwg_rescore);
        launch_topk(d_logits_cert);
    };

    // Warmup and exactness check (K=64 threshold). Read full before cert overwrites shared top-64 scratch.
    std::vector<float> full_top_v(64), cert_top_v(64);
    std::vector<int> full_top_i(64), cert_top_i(64), cert_ids((size_t)max_surv);
    std::vector<float> full_logits((size_t)V), cert_logits((size_t)V);
    int full_tok = -1, cert_tok = -1, n_surv = 0;
    launch_full();
    rt.sync();
    rt.d2h(full_top_v.data(), d_topk_val, 64 * sizeof(float));
    rt.d2h(full_top_i.data(), d_topk_idx, 64 * sizeof(int));
    rt.d2h(full_logits.data(), d_logits_full, (size_t)V * sizeof(float));
    rt.d2h(&full_tok, d_tok, sizeof(int));
    rt.sync();
    launch_cert(64);
    rt.sync();
    rt.d2h(cert_top_v.data(), d_topk_val, 64 * sizeof(float));
    rt.d2h(cert_top_i.data(), d_topk_idx, 64 * sizeof(int));
    rt.d2h(cert_logits.data(), d_logits_cert, (size_t)V * sizeof(float));
    rt.d2h(cert_ids.data(), d_ids, (size_t)max_surv * sizeof(int));
    rt.d2h(&cert_tok, d_tok, sizeof(int));
    rt.d2h(&n_surv, d_count, sizeof(int));
    rt.sync();
    (void)cert_ids;

    std::printf("[verify] survivor_count=%d (%.3f%% of V), argmax full=%d cert=%d\n",
                n_surv, 100.0 * (double)n_surv / (double)V, full_tok, cert_tok);
    CHECK(full_tok == cert_tok, "top-1 greedy argmax mismatch: full=%d cert=%d", full_tok, cert_tok);
    for (int i = 0; i < 64; ++i) {
        CHECK(full_top_i[(size_t)i] == cert_top_i[(size_t)i], "top-64 idx mismatch at %d: full=%d cert=%d",
              i, full_top_i[(size_t)i], cert_top_i[(size_t)i]);
        CHECK(std::memcmp(&full_top_v[(size_t)i], &cert_top_v[(size_t)i], sizeof(float)) == 0,
              "top-64 value mismatch at %d", i);
        const int id = full_top_i[(size_t)i];
        if (id >= 0 && id < V) {
            CHECK(std::memcmp(&full_logits[(size_t)id], &cert_logits[(size_t)id], sizeof(float)) == 0,
                  "top-64 logit bit mismatch at id=%d", id);
        }
    }

    auto timed_ms = [&](const auto& fn) {
        for (int i = 0; i < 2; ++i) fn();
        rt.sync();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        rt.sync();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)iters;
    };
    const double full_ms = timed_ms(launch_full);
    const double cert_k64_ms = timed_ms([&]() { launch_cert(64); });
    const double cert_k1_ms = timed_ms([&]() { launch_cert(1); });
    const double coarse_bytes = (double)cert_packed_bytes(pack);
    const double full_bytes = (double)V * (double)H * 2.0;
    std::printf("[bench] full BF16 pipeline: %.3f ms (head %.3f GB at 593 GB/s ideal %.3f ms)\n",
                full_ms, full_bytes / 1e9, full_bytes / 593e9 * 1e3);
    std::printf("[bench] certified K=64 threshold: %.3f ms (%.2fx vs full), coarse bundle %.3f GB\n",
                cert_k64_ms, full_ms / std::max(1e-9, cert_k64_ms), coarse_bytes / 1e9);
    std::printf("[bench] certified K=1 threshold: %.3f ms (%.2fx vs full)\n",
                cert_k1_ms, full_ms / std::max(1e-9, cert_k1_ms));

    rt.free_device(dW, W.size() * sizeof(uint16_t));
    rt.free_device(dx, x.size() * sizeof(uint16_t));
    rt.free_device(d_packed, pack.packed_w.size() * sizeof(uint16_t));
    rt.free_device(d_scales, pack.scales.size() * sizeof(uint16_t));
    rt.free_device(d_eps, pack.eps_row.size() * sizeof(float));
    rt.free_device(d_lb, (size_t)V * sizeof(float));
    rt.free_device(d_ub, (size_t)V * sizeof(float));
    rt.free_device(d_ids, (size_t)max_surv * sizeof(int));
    rt.free_device(d_count, sizeof(int));
    rt.free_device(d_logits_full, (size_t)V * sizeof(float));
    rt.free_device(d_logits_cert, (size_t)V * sizeof(float));
    rt.free_device(d_part_val, (size_t)n_chunks * 64 * sizeof(float));
    rt.free_device(d_part_idx, (size_t)n_chunks * 64 * sizeof(int));
    rt.free_device(d_topk_val, 64 * sizeof(float));
    rt.free_device(d_topk_idx, 64 * sizeof(int));
    rt.free_device(d_wg_val, 256 * sizeof(float));
    rt.free_device(d_wg_idx, 256 * sizeof(int));
    rt.free_device(d_tok, sizeof(int));

    std::printf("bench_certified_lm_head_gpu: %s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
