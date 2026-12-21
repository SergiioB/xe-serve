// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Split-K EXL3 mul1 dense decode (M = 1..16), shared by every engine with EXL3 dense projections.
//
// exl3_mul1_dense_dec_b* runs one 512-lane work-group per 128 output columns. A narrow projection (k_proj / v_proj,
// shared-expert gate / up, DeepSeek-V4.1 wkv / wq_a / wo_a) then fills only 4..15 work-groups and leaves most Xe cores
// idle. exl3_mul1_dense_dec_sk_b* splits the 128-row K blocks of each column tile over `sk` work-groups and writes FP32
// partials [sk, M, N]; exl3_mul1_dense_dec_sk_reduce_bf16 adds them in the fixed order 0..sk-1, then applies H8 + svh.
//
// sk depends only on (N, K), never on M: a row is computed by the same operations at M = 1 and inside any verify batch
// of up to 16 rows, so speculative decoding keeps ndiff = 0. Against the single-pass kernel only the FP32 summation
// order of the K blocks differs. XE_EXL3_NO_SK=1 (exact string) restores the single-pass kernel everywhere.

#include "exl3_dense_prefill.hpp"
#include "l0_runtime.hpp"
#include "qwen4_exl3.hpp"

#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace xe2 {

// Work-groups per column tile (1 = single-pass kernel). `target_wgs` is 2 per Xe core (a 512-lane 128-GRF work-group
// fills half an Xe core). A grid below one work-group per Xe core takes the widest split, 8; so does a grid below two
// per Xe core with at least 32 K blocks to split; anything else stays single-pass. Measured on B70 over 21 projection
// shapes (tests/test_exl3_dec_sk_gpu.cpp): the widest split is within 11% of the best split everywhere, and the
// half-full grids with short K (N = 4096 at K = 1280 / 2048, N = 5120 at K = 2304) gain under 7%, not worth the
// reduce launch. A K-split slice needs at least 4 blocks of 128 (one per in-work-group K lane), so sk is halved until
// 4 * sk <= K / 128.
constexpr int exl3_dec_sk_split(int N, int K, int target_wgs) noexcept {
    const int n_wg = (N + 127) / 128;
    const int n_blk = K / 128;
    const bool split = 2 * n_wg < target_wgs || (n_wg < target_wgs && n_blk >= 32);
    int sk = split ? 8 : 1;
    while (sk > 1 && 4 * sk > n_blk) sk >>= 1;
    return sk;
}

constexpr size_t exl3_dec_sk_part_bytes(int sk, int M, int N) noexcept {
    return static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
}

// Largest partial buffer at M <= 16: sk > 1 only while n_wg < target_wgs, so N < target_wgs * 128 and sk <= 8.
constexpr size_t exl3_dec_sk_max_part_bytes(int target_wgs) noexcept {
    return exl3_dec_sk_part_bytes(8, 16, target_wgs * 128);
}

struct Exl3DecSk {
    Exl3DpKernels prefill{};
    void* strip = nullptr;
    ze_kernel_handle_t pair_dec = nullptr;
    ze_kernel_handle_t pair_rot = nullptr, pair_sk = nullptr, pair_reduce = nullptr;
    ze_kernel_handle_t pair_rot_asum = nullptr, pair_dec_b8 = nullptr;
    ze_kernel_handle_t lmhead_b12_ha = nullptr, sk_b8_ha = nullptr;
    void* pair_asum = nullptr;                                     // [2, 16] FP32 row sums for hoisted-Asum kernels
    bool pair_b8_enabled = false;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> pass1{};  // exl3_mul1_dense_dec_sk_b4 .. b16
    ze_kernel_handle_t pass1_b3 = nullptr;                         // exl3_mul1_dense_dec_sk_b3 (DeepSeek-V4.1 1.5 bpw)
    ze_kernel_handle_t reduce = nullptr;                           // exl3_mul1_dense_dec_sk_reduce_bf16
    ze_kernel_handle_t reduce_f32 = nullptr;                       // exl3_mul1_dense_dec_sk_reduce_f32
    void* part = nullptr;                                          // exl3_dec_sk_max_part_bytes(target_wgs) device scratch
    int target_wgs = 64;                                           // 2 x Xe cores of the device
    bool enabled = false;
};

inline bool exl3_dec_sk_env_disabled() {
    const char* e = std::getenv("XE_EXL3_NO_SK");
    return e != nullptr && std::string(e) == "1";
}

// Loads the Split-K kernels from the 128-GRF module qwen4_exl3_decode128 and allocates the partial scratch. With
// XE_EXL3_NO_SK=1 nothing is loaded or allocated and every launch takes the single-pass kernel.
inline Exl3DecSk exl3_dec_sk_load(L0Runtime& l0, ze_module_handle_t mod_decode128) {
    Exl3DecSk s;
    if (exl3_dec_sk_env_disabled()) return s;
    // Older packs still support the original per-part path.
    s.pair_dec = l0.try_get_kernel(mod_decode128, "exl3_pair_dec_b10");
    s.pair_rot = l0.try_get_kernel(mod_decode128, "exl3_pair_rot");
    // Only pre-flattening packs export this six-argument ABI.
    constexpr const char* legacy_pair_sk = "exl3_pair_sk_b10";
    s.pair_sk = l0.try_get_kernel(mod_decode128, legacy_pair_sk);
    s.pair_reduce = l0.try_get_kernel(mod_decode128, "exl3_pair_reduce");
    s.pair_rot_asum = l0.try_get_kernel(mod_decode128, "exl3_pair_rot_asum");
    s.pair_dec_b8 = l0.try_get_kernel(mod_decode128, "exl3_pair_dec_b8");
    s.lmhead_b12_ha = l0.try_get_kernel(mod_decode128, "exl3_mul1_lmhead_dec_b12_ha");
    s.sk_b8_ha = l0.try_get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_b8_ha");
    const char* no_pair_b8 = std::getenv("XE_EXL3_NO_PAIR_B8");
    const bool disable_pair_b8 = (no_pair_b8 != nullptr && std::string(no_pair_b8) == "1");
    if (!disable_pair_b8 && s.pair_rot_asum != nullptr && s.pair_dec_b8 != nullptr) {
        s.pair_asum = l0.alloc_device(32 * sizeof(float), 64);
        s.pair_b8_enabled = true;
    }
    for (size_t i = 0; i < s.pass1.size(); ++i) {
        const std::string nm = "exl3_mul1_dense_dec_sk_b" + std::to_string(kExl3AllBits2[i]);
        s.pass1[i] = l0.get_kernel(mod_decode128, nm);
    }
    s.pass1_b3 = l0.get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_b3");
    s.reduce = l0.get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_reduce_bf16");
    s.reduce_f32 = l0.get_kernel(mod_decode128, "exl3_mul1_dense_dec_sk_reduce_f32");
    ze_device_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    if (zeDeviceGetProperties(l0.device_, &props) != ZE_RESULT_SUCCESS || props.numSlices == 0 ||
        props.numSubslicesPerSlice == 0) {
        throw std::runtime_error("Fail-closed: exl3_dec_sk_load cannot read the Xe core count");
    }
    s.target_wgs = 2 * static_cast<int>(props.numSlices * props.numSubslicesPerSlice);
    s.part = l0.alloc_device(exl3_dec_sk_max_part_bytes(s.target_wgs), 64);
    s.enabled = true;
    return s;
}

// Two adjacent 5-bit projections, each with its own rotation and unchanged Split-K order.
// M=1 has contiguous output halves. Keep verify batches on the original strided path.
inline bool exl3_dec_pair_m1(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& a, const Q4Exl3Part& b,
                            const void* x, void* out, int width) {
    if (!s.enabled || !s.pair_rot) return false;
    const int N = a.N, K = a.K;
    if (a.bits2 != 10 || b.bits2 != 10 || b.N <= 0 || b.N % 128 || b.K != K || N <= 0 || K <= 0 ||
        N % 128 || K % 128 || a.col_offset != 0 || b.col_offset != N || width != N + b.N) return false;
    const int sk = exl3_dec_sk_split(N, K, s.target_wgs);
    if (sk == 1) {
        if (!s.pair_dec || exl3_dec_sk_split(b.N, K, s.target_wgs) != 1) return false;
    } else if (b.N != N || (!s.pair_dec && !s.pair_sk) || !s.pair_reduce) return false;
    // M=1 leaves room for both rotated inputs after the two FP32 partial planes.
    const size_t bytes = sk == 1 ? 0 : exl3_dec_sk_part_bytes(sk, 2, N);
    if (bytes + 2 * size_t(K) * sizeof(uint16_t) > exl3_dec_sk_max_part_bytes(s.target_wgs)) return false;
    void* rotated = static_cast<char*>(s.part) + bytes;
    l0.launch(s.pair_rot, K / 128, 1, 2, 16, 1, 1, x, a.suh, b.suh, rotated, K);
    if (s.pair_dec) {
        l0.launch(s.pair_dec, width / 128, sk, 1, 512, 1, 1, rotated, a.w_pack, b.w_pack, s.part,
                  a.svh, b.svh, out, N, b.N, K);
        if (sk == 1) return true;
    } else {
        l0.launch(s.pair_sk, N / 128, sk, 2, 512, 1, 1, rotated, a.w_pack, b.w_pack, s.part, N, K);
    }
    l0.launch(s.pair_reduce, N / 128, 1, 2, 128, 1, 1, s.part, a.svh, b.svh, out, N, sk);
    return true;
}

// Single-pass wave-filling EXL3 b8 (4.0 bpw) launcher for 1 projection (b == nullptr) or 2 paired projections
// (b != nullptr) sharing input X[M, K], M = 1..16. Uses hoisted Asum[2, M] + sequentialized B0/B1 DPAS tiles
// with zero Split-K partial traffic and strict M-invariance (ndiff = 0). When cat_out is true, out_a and out_b
// share row pitch a.N + b->N (concatenated output, zero d2d_2d copies). XE_EXL3_NO_PAIR_B8=1 disables cleanly.
inline bool exl3_pair_b8_launch(L0Runtime& l0, const Exl3DecSk& s, const Q4Exl3Part& a, const Q4Exl3Part* b,
                                const void* x, void* a_f16, size_t a_f16_bytes, void* out_a, void* out_b,
                                int M, int apply_h128 = 1, bool cat_out = false) {
    if (!s.pair_b8_enabled || M < 1 || M > 16 || a_f16 == nullptr) return false;
    if (a.bits2 != 8 || a.K <= 0 || (a.K % 128) != 0 || a.N <= 0 || (a.N % 128) != 0) return false;
    const bool paired = (b != nullptr);
    if (paired) {
        if (b->bits2 != 8 || b->K != a.K || b->N <= 0 || (b->N % 128) != 0 || out_b == nullptr) return false;
    } else {
        // Only bypass Split-K for single projections that already fill >= 75% of the GPU wave budget.
        if ((a.N / 128) * 4 < s.target_wgs * 3) return false;
    }
    const size_t n_proj = paired ? 2u : 1u;
    if (n_proj * (size_t)M * (size_t)a.K * sizeof(uint16_t) > a_f16_bytes) return false;
    const void* suh1 = paired ? b->suh : a.suh;
    const void* w1   = paired ? b->w_pack : a.w_pack;
    const void* svh1 = paired ? b->svh : a.svh;
    void*       o1   = paired ? out_b : out_a;
    const int   n1   = paired ? b->N : 0;
    l0.launch(s.pair_rot_asum, (uint32_t)M, (uint32_t)n_proj, 1u, 512u, 1u, 1u,
              x, a.suh, suh1, a_f16, s.pair_asum, M, a.K);
    l0.launch(s.pair_dec_b8, (uint32_t)((a.N + n1) / 128), 1u, 1u, 512u, 1u, 1u,
              a_f16, s.pair_asum, a.w_pack, w1, a.svh, svh1, out_a, o1, M, a.N, n1, a.K, apply_h128,
              (paired && cat_out) ? 1 : 0);
    return true;
}

// One dense part, M = 1..16, out [M, N] (row pitch N) in BF16, or FP32 with out_f32. k_dec is the engine's
// single-pass kernel for bits2 with the same output type (exl3_mul1_dense_dec_b* / exl3_mul1_lmhead_dec_b*).
inline void exl3_dense_dec_launch(L0Runtime& l0, const Exl3DecSk& s, ze_kernel_handle_t k_dec, int bits2,
                                  const void* a_f16, const void* w_pack, const void* svh, void* out,
                                  int M, int N, int K, int apply_h128, bool out_f32 = false) {
    if (M < 1 || M > 16) throw std::runtime_error("Fail-closed: exl3_dense_dec_launch M=" + std::to_string(M) + " outside 1..16");
    const uint32_t n_wg = (uint32_t)((N + 127) / 128);
    const int sk = s.enabled ? exl3_dec_sk_split(N, K, s.target_wgs) : 1;
    if (sk > 1) {
        const int slot = exl3_bits2_index(bits2);
        ze_kernel_handle_t k1 = bits2 == 3 ? s.pass1_b3 : (slot >= 0 ? s.pass1[(size_t)slot] : nullptr);
        ze_kernel_handle_t k2 = out_f32 ? s.reduce_f32 : s.reduce;
        if (k1 == nullptr || k2 == nullptr || s.part == nullptr ||
            exl3_dec_sk_part_bytes(sk, M, N) > exl3_dec_sk_max_part_bytes(s.target_wgs)) {
            throw std::runtime_error("Fail-closed: exl3_dense_dec_launch Split-K kernels or scratch missing for bits2=" +
                                     std::to_string(bits2) + " N=" + std::to_string(N));
        }
        l0.launch(k1, n_wg, (uint32_t)sk, 1u, 512u, 1u, 1u, a_f16, w_pack, s.part, M, N, K, apply_h128);
        l0.launch(k2, n_wg, (uint32_t)M, 1u, 128u, 1u, 1u, s.part, svh, out, M, N, sk, apply_h128);
        return;
    }
    if (k_dec == nullptr) throw std::runtime_error("Fail-closed: exl3_dense_dec_launch without a decode kernel");
    l0.launch(k_dec, n_wg, 1u, 1u, 512u, 1u, 1u, a_f16, w_pack, svh, out, M, N, K, apply_h128);
}

}  // namespace xe2
