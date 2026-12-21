// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "exl3_cpu_cold_avx2_fast.hpp"

template <int Kbits>
__attribute__((target("avx2,fma")))
inline void exl3_vec_avx2_alu(const float* __restrict__ xp_all,
                              const uint32_t* __restrict__ tiles_nk,
                              float* __restrict__ y_rot,
                              int tn_begin, int tn_end, int nt_k) noexcept {
    static_assert(Kbits == 2 || Kbits == 3 || Kbits == 4, "exl3_vec_avx2_alu supports Kbits in {2, 3, 4}");
    const __m256i vmul    = _mm256_set1_epi32(static_cast<int>(kExl3Mul1Const));
    const __m256i vffff   = _mm256_set1_epi32(0xFFFF);
    const __m256i vones8  = _mm256_set1_epi8(1);
    const __m256i vones16 = _mm256_set1_epi16(1);
    const __m256i v510    = _mm256_set1_epi32(510);
    const __m256  vkinv   = _mm256_set1_ps(kExl3CMul1F32);
    constexpr int wpt = 8 * Kbits;

    const __m256i k4_shl  = _mm256_setr_epi32(4, 8, 12, 16, 32, 32, 32, 32);
    const __m256i k4_shr  = _mm256_setr_epi32(28, 24, 20, 16, 12, 8, 4, 0);
    const __m256i k2_shl0 = _mm256_setr_epi32(2, 4, 6, 8, 10, 12, 14, 16);
    const __m256i k2_shr0 = _mm256_setr_epi32(30, 28, 26, 24, 22, 20, 18, 16);
    const __m256i k2_shr1 = _mm256_setr_epi32(14, 12, 10, 8, 6, 4, 2, 0);
    const __m256i k3_c0_l = _mm256_setr_epi32(3, 6, 9, 12, 15, 32, 32, 32);
    const __m256i k3_c0_r = _mm256_setr_epi32(29, 26, 23, 20, 17, 14, 11, 8);
    const __m256i k3_c1_a = _mm256_setr_epi32(5, 2, 32, 32, 32, 32, 32, 32);
    const __m256i k3_c1_l = _mm256_setr_epi32(32, 32, 1, 4, 7, 10, 13, 16);
    const __m256i k3_c1_r = _mm256_setr_epi32(32, 32, 31, 28, 25, 22, 19, 16);
    const __m256i k3_c2_a = _mm256_setr_epi32(13, 10, 7, 4, 1, 32, 32, 32);
    const __m256i k3_c2_l = _mm256_setr_epi32(32, 32, 32, 32, 32, 2, 5, 8);
    const __m256i k3_c2_r = _mm256_setr_epi32(32, 32, 32, 32, 32, 30, 27, 24);
    const __m256i k3_c3_l = _mm256_setr_epi32(11, 14, 32, 32, 32, 32, 32, 32);
    const __m256i k3_c3_r = _mm256_setr_epi32(21, 18, 15, 12, 9, 6, 3, 0);
    (void)k4_shl; (void)k4_shr; (void)k2_shl0; (void)k2_shr0; (void)k2_shr1;
    (void)k3_c0_l; (void)k3_c0_r; (void)k3_c1_a; (void)k3_c1_l; (void)k3_c1_r;
    (void)k3_c2_a; (void)k3_c2_l; (void)k3_c2_r; (void)k3_c3_l; (void)k3_c3_r;

#define XE2_EXL3_AVX2_MUL1_8(ST8) \
    _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_mullo_epi32((ST8), vmul), vones8), vones16), v510))

    for (int tn = tn_begin; tn < tn_end; ++tn) {
        __m256 acc[8];
        for (int g = 0; g < 8; ++g) acc[g] = _mm256_setzero_ps();
        const uint32_t* row_tiles = tiles_nk + static_cast<size_t>(tn) * static_cast<size_t>(nt_k) * static_cast<size_t>(wpt);

        for (int tk = 0; tk < nt_k; ++tk) {
            const uint32_t* tile = row_tiles + static_cast<size_t>(tk) * static_cast<size_t>(wpt);
            const __m256 x0 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp_all + tk * 16 + 0));
            const __m256 x1 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp_all + tk * 16 + 4));
            const __m256 x2 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp_all + tk * 16 + 8));
            const __m256 x3 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp_all + tk * 16 + 12));

            if constexpr (Kbits == 4) {
                __m256i vprev = _mm256_set1_epi32(static_cast<int>(tile[31]));
                for (int g = 0; g < 8; ++g) {
                    const uint32_t* tp = tile + g * 4;
                    const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(tp[0]));
                    const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(tp[1]));
                    const __m256i vw2 = _mm256_set1_epi32(static_cast<int>(tp[2]));
                    const __m256i vw3 = _mm256_set1_epi32(static_cast<int>(tp[3]));

                    const __m256i s0 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vprev, k4_shl), _mm256_srlv_epi32(vw0, k4_shr)), vffff);
                    const __m256i s1 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw0,   k4_shl), _mm256_srlv_epi32(vw1, k4_shr)), vffff);
                    const __m256i s2 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw1,   k4_shl), _mm256_srlv_epi32(vw2, k4_shr)), vffff);
                    const __m256i s3 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw2,   k4_shl), _mm256_srlv_epi32(vw3, k4_shr)), vffff);
                    vprev = vw3;

                    __m256 a = acc[g];
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s0), x0, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s1), x1, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s2), x2, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s3), x3, a);
                    acc[g] = a;
                }
            } else if constexpr (Kbits == 2) {
                __m256i vprev = _mm256_set1_epi32(static_cast<int>(tile[15]));
                for (int g = 0; g < 8; ++g) {
                    const uint32_t* tp = tile + g * 2;
                    const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(tp[0]));
                    const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(tp[1]));

                    const __m256i s0 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vprev, k2_shl0), _mm256_srlv_epi32(vw0, k2_shr0)), vffff);
                    const __m256i s1 = _mm256_and_si256(_mm256_srlv_epi32(vw0, k2_shr1), vffff);
                    const __m256i s2 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw0,   k2_shl0), _mm256_srlv_epi32(vw1, k2_shr0)), vffff);
                    const __m256i s3 = _mm256_and_si256(_mm256_srlv_epi32(vw1, k2_shr1), vffff);
                    vprev = vw1;

                    __m256 a = acc[g];
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s0), x0, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s1), x1, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s2), x2, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s3), x3, a);
                    acc[g] = a;
                }
            } else if constexpr (Kbits == 3) {
                __m256i vprev = _mm256_set1_epi32(static_cast<int>(tile[23]));
                for (int g = 0; g < 8; ++g) {
                    const uint32_t* tp = tile + g * 3;
                    const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(tp[0]));
                    const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(tp[1]));
                    const __m256i vw2 = _mm256_set1_epi32(static_cast<int>(tp[2]));

                    const __m256i s0 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vprev, k3_c0_l), _mm256_srlv_epi32(vw0, k3_c0_r)), vffff);
                    const __m256i s1 = _mm256_and_si256(_mm256_or_si256(
                        _mm256_or_si256(_mm256_srlv_epi32(vw0, k3_c1_a), _mm256_sllv_epi32(vw0, k3_c1_l)),
                        _mm256_srlv_epi32(vw1, k3_c1_r)), vffff);
                    const __m256i s2 = _mm256_and_si256(_mm256_or_si256(
                        _mm256_or_si256(_mm256_srlv_epi32(vw1, k3_c2_a), _mm256_sllv_epi32(vw1, k3_c2_l)),
                        _mm256_srlv_epi32(vw2, k3_c2_r)), vffff);
                    const __m256i s3 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw1, k3_c3_l), _mm256_srlv_epi32(vw2, k3_c3_r)), vffff);
                    vprev = vw2;

                    __m256 a = acc[g];
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s0), x0, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s1), x1, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s2), x2, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s3), x3, a);
                    acc[g] = a;
                }
            }
        }
#undef XE2_EXL3_AVX2_MUL1_8
        const __m256 h01 = _mm256_hadd_ps(acc[0], acc[1]);
        const __m256 h23 = _mm256_hadd_ps(acc[2], acc[3]);
        const __m256 s03 = _mm256_mul_ps(_mm256_hadd_ps(h01, h23), vkinv);
        const __m256 h45 = _mm256_hadd_ps(acc[4], acc[5]);
        const __m256 h67 = _mm256_hadd_ps(acc[6], acc[7]);
        const __m256 s47 = _mm256_mul_ps(_mm256_hadd_ps(h45, h67), vkinv);
        _mm256_storeu_ps(y_rot + tn * 16,     _mm256_permute2f128_ps(s03, s47, 0x20));
        _mm256_storeu_ps(y_rot + tn * 16 + 8, _mm256_permute2f128_ps(s03, s47, 0x31));
    }
}

inline void cpu_cold_exl3_prefetch_supertile_block(const uint32_t* __restrict__ w_pack,
                                                   int N, int rpb, int blk, int tn) noexcept {
    const uint32_t* base = w_pack + static_cast<size_t>(blk * rpb) * static_cast<size_t>(N) +
                           static_cast<size_t>(tn) * 16u;
    for (int r = 0; r < rpb; ++r) {
        _mm_prefetch(reinterpret_cast<const char*>(base + static_cast<size_t>(r) * static_cast<size_t>(N)),
                     _MM_HINT_T0);
    }
}

template <int Kbits>
__attribute__((target("avx2,fma")))
inline void exl3_vec_avx2_direct(const float* __restrict__ xp_all,
                                 const uint32_t* __restrict__ w_pack,
                                 float* __restrict__ y_rot,
                                 int tn_begin, int tn_end, int nt_k, int N) noexcept {
    static_assert(Kbits == 2 || Kbits == 3 || Kbits == 4, "exl3_vec_avx2_direct supports Kbits in {2, 3, 4}");
    const __m256i vmul    = _mm256_set1_epi32(static_cast<int>(kExl3Mul1Const));
    const __m256i vffff   = _mm256_set1_epi32(0xFFFF);
    const __m256i vones8  = _mm256_set1_epi8(1);
    const __m256i vones16 = _mm256_set1_epi16(1);
    const __m256i v510    = _mm256_set1_epi32(510);
    const __m256  vkinv   = _mm256_set1_ps(kExl3CMul1F32);

    const __m256i k4_shl  = _mm256_setr_epi32(4, 8, 12, 16, 32, 32, 32, 32);
    const __m256i k4_shr  = _mm256_setr_epi32(28, 24, 20, 16, 12, 8, 4, 0);
    const __m256i k2_shl0 = _mm256_setr_epi32(2, 4, 6, 8, 10, 12, 14, 16);
    const __m256i k2_shr0 = _mm256_setr_epi32(30, 28, 26, 24, 22, 20, 18, 16);
    const __m256i k2_shr1 = _mm256_setr_epi32(14, 12, 10, 8, 6, 4, 2, 0);
    const __m256i k3_c0_l = _mm256_setr_epi32(3, 6, 9, 12, 15, 32, 32, 32);
    const __m256i k3_c0_r = _mm256_setr_epi32(29, 26, 23, 20, 17, 14, 11, 8);
    const __m256i k3_c1_a = _mm256_setr_epi32(5, 2, 32, 32, 32, 32, 32, 32);
    const __m256i k3_c1_l = _mm256_setr_epi32(32, 32, 1, 4, 7, 10, 13, 16);
    const __m256i k3_c1_r = _mm256_setr_epi32(32, 32, 31, 28, 25, 22, 19, 16);
    const __m256i k3_c2_a = _mm256_setr_epi32(13, 10, 7, 4, 1, 32, 32, 32);
    const __m256i k3_c2_l = _mm256_setr_epi32(32, 32, 32, 32, 32, 2, 5, 8);
    const __m256i k3_c2_r = _mm256_setr_epi32(32, 32, 32, 32, 32, 30, 27, 24);
    const __m256i k3_c3_l = _mm256_setr_epi32(11, 14, 32, 32, 32, 32, 32, 32);
    const __m256i k3_c3_r = _mm256_setr_epi32(21, 18, 15, 12, 9, 6, 3, 0);
    (void)k4_shl; (void)k4_shr; (void)k2_shl0; (void)k2_shr0; (void)k2_shr1;
    (void)k3_c0_l; (void)k3_c0_r; (void)k3_c1_a; (void)k3_c1_l; (void)k3_c1_r;
    (void)k3_c2_a; (void)k3_c2_l; (void)k3_c2_r; (void)k3_c3_l; (void)k3_c3_r;

#define XE2_EXL3_AVX2_MUL1_8(ST8) \
    _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_mullo_epi32((ST8), vmul), vones8), vones16), v510))

    for (int tn = tn_begin; tn < tn_end; ++tn) {
        __m256 acc[8];
        for (int g = 0; g < 8; ++g) acc[g] = _mm256_setzero_ps();
        for (int tk = 0; tk < nt_k; ++tk) {
            const float* xr = xp_all + static_cast<size_t>(tk) * 16u;
            const int blk = tk >> 3;
            const int kt = tk & 7;
            const size_t col_base = static_cast<size_t>(tn) * 16u;
            constexpr int rpb = 4 * Kbits;
            if (kt == 0 && tk + 8 < nt_k) {
                cpu_cold_exl3_prefetch_supertile_block(w_pack, N, rpb, blk + 1, tn);
            }
            auto ld = [&](int j) -> uint32_t {
                const int c0 = j / Kbits;
                const int m = j - c0 * Kbits;
                const int xw = kt * Kbits + m;
                const int r = xw >> 1;
                const int half = xw & 1;
                return w_pack[(static_cast<size_t>(blk * rpb + r) * static_cast<size_t>(N)) +
                              col_base + static_cast<size_t>(c0 + half * 8)];
            };
            const __m256 x0 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xr + 0));
            const __m256 x1 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xr + 4));
            const __m256 x2 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xr + 8));
            const __m256 x3 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xr + 12));

            if constexpr (Kbits == 4) {
                __m256i vprev = _mm256_set1_epi32(static_cast<int>(ld(31)));
                for (int g = 0; g < 8; ++g) {
                    const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 0)));
                    const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 1)));
                    const __m256i vw2 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 2)));
                    const __m256i vw3 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 3)));

                    const __m256i s0 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vprev, k4_shl), _mm256_srlv_epi32(vw0, k4_shr)), vffff);
                    const __m256i s1 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw0,   k4_shl), _mm256_srlv_epi32(vw1, k4_shr)), vffff);
                    const __m256i s2 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw1,   k4_shl), _mm256_srlv_epi32(vw2, k4_shr)), vffff);
                    const __m256i s3 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw2,   k4_shl), _mm256_srlv_epi32(vw3, k4_shr)), vffff);
                    vprev = vw3;

                    __m256 a = acc[g];
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s0), x0, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s1), x1, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s2), x2, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s3), x3, a);
                    acc[g] = a;
                }
            } else if constexpr (Kbits == 2) {
                __m256i vprev = _mm256_set1_epi32(static_cast<int>(ld(15)));
                for (int g = 0; g < 8; ++g) {
                    const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 0)));
                    const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 1)));

                    const __m256i s0 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vprev, k2_shl0), _mm256_srlv_epi32(vw0, k2_shr0)), vffff);
                    const __m256i s1 = _mm256_and_si256(_mm256_srlv_epi32(vw0, k2_shr1), vffff);
                    const __m256i s2 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw0,   k2_shl0), _mm256_srlv_epi32(vw1, k2_shr0)), vffff);
                    const __m256i s3 = _mm256_and_si256(_mm256_srlv_epi32(vw1, k2_shr1), vffff);
                    vprev = vw1;

                    __m256 a = acc[g];
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s0), x0, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s1), x1, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s2), x2, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s3), x3, a);
                    acc[g] = a;
                }
            } else if constexpr (Kbits == 3) {
                __m256i vprev = _mm256_set1_epi32(static_cast<int>(ld(23)));
                for (int g = 0; g < 8; ++g) {
                    const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 0)));
                    const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 1)));
                    const __m256i vw2 = _mm256_set1_epi32(static_cast<int>(ld(g * Kbits + 2)));

                    const __m256i s0 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vprev, k3_c0_l), _mm256_srlv_epi32(vw0, k3_c0_r)), vffff);
                    const __m256i s1 = _mm256_and_si256(_mm256_or_si256(
                        _mm256_or_si256(_mm256_srlv_epi32(vw0, k3_c1_a), _mm256_sllv_epi32(vw0, k3_c1_l)),
                        _mm256_srlv_epi32(vw1, k3_c1_r)), vffff);
                    const __m256i s2 = _mm256_and_si256(_mm256_or_si256(
                        _mm256_or_si256(_mm256_srlv_epi32(vw1, k3_c2_a), _mm256_sllv_epi32(vw1, k3_c2_l)),
                        _mm256_srlv_epi32(vw2, k3_c2_r)), vffff);
                    const __m256i s3 = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(vw1, k3_c3_l), _mm256_srlv_epi32(vw2, k3_c3_r)), vffff);
                    vprev = vw2;

                    __m256 a = acc[g];
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s0), x0, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s1), x1, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s2), x2, a);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_8(s3), x3, a);
                    acc[g] = a;
                }
            }
        }
#undef XE2_EXL3_AVX2_MUL1_8
        const __m256 h01 = _mm256_hadd_ps(acc[0], acc[1]);
        const __m256 h23 = _mm256_hadd_ps(acc[2], acc[3]);
        const __m256 s03 = _mm256_mul_ps(_mm256_hadd_ps(h01, h23), vkinv);
        const __m256 h45 = _mm256_hadd_ps(acc[4], acc[5]);
        const __m256 h67 = _mm256_hadd_ps(acc[6], acc[7]);
        const __m256 s47 = _mm256_mul_ps(_mm256_hadd_ps(h45, h67), vkinv);
        _mm256_storeu_ps(y_rot + tn * 16,     _mm256_permute2f128_ps(s03, s47, 0x20));
        _mm256_storeu_ps(y_rot + tn * 16 + 8, _mm256_permute2f128_ps(s03, s47, 0x31));
    }
}

template <int Bits2>
inline void cpu_cold_exl3_load_tile_stream_frac_bytes(const uint32_t* __restrict__ w_pack,
                                                      int N, int blk, int kt, int tn,
                                                      uint8_t* __restrict__ tb) noexcept {
    static_assert(Bits2 == 5 || Bits2 == 7, "fractional tile stream loader supports bits2 5/7");
    constexpr int nwords = 4 * Bits2;
    constexpr int rpb = 2 * Bits2;
    struct FracTileMapEntry {
        uint8_t row;
        uint8_t col;
        uint8_t shift;
        uint8_t pad;
    };
    static const auto map = [] {
        std::array<FracTileMapEntry, 8 * nwords * 2> a{};
        for (int kt2 = 0; kt2 < 8; ++kt2) {
            for (int w = 0; w < nwords; ++w) {
                for (int half = 0; half < 2; ++half) {
                    const int p = 2 * w + half;
                    const int ps = p ^ 1;
                    const int c0 = ps / Bits2;
                    const int j = ps - c0 * Bits2;
                    const int hc = kt2 * Bits2 + j;
                    const int q = hc >> 1;
                    a[static_cast<size_t>((kt2 * nwords + w) * 2 + half)] = FracTileMapEntry{
                        static_cast<uint8_t>(q >> 1),
                        static_cast<uint8_t>(c0 + (q & 1) * 8),
                        static_cast<uint8_t>((hc & 1) == 0 ? 16 : 0),
                        0};
                }
            }
        }
        return a;
    }();
    const uint32_t* base = w_pack + static_cast<size_t>(blk * rpb) * static_cast<size_t>(N) +
                           static_cast<size_t>(tn) * 16u;
    const FracTileMapEntry* mp = map.data() + static_cast<size_t>(kt * nwords) * 2u;
    for (int w = 0; w < nwords; ++w) {
        for (int half = 0; half < 2; ++half) {
            const FracTileMapEntry& e = mp[2 * w + half];
            const uint32_t v = base[static_cast<size_t>(e.row) * static_cast<size_t>(N) + e.col];
            const uint32_t hv = (v >> e.shift) & 0xFFFFu;
            // The logical u32 stream stores the odd halfword before the even halfword
            // (EXL3's little-endian u16 trellis order).  In MSB-first byte form this
            // places half=1 at bytes [4w,4w+1] and half=0 at [4w+2,4w+3].
            const int bo = 4 * w + (half == 0 ? 2 : 0);
            tb[bo]     = static_cast<uint8_t>(hv >> 8);
            tb[bo + 1] = static_cast<uint8_t>(hv);
        }
    }
    std::memcpy(tb + nwords * 4, tb, 16);
}

template <int Bits2>
__attribute__((target("avx2,fma")))
inline void exl3_vec_avx2_direct_frac(const float* __restrict__ xp_all,
                                      const uint32_t* __restrict__ w_pack,
                                      float* __restrict__ y_rot,
                                      int tn_begin, int tn_end, int nt_k, int N) noexcept {
    static_assert(Bits2 == 5 || Bits2 == 7, "exl3_vec_avx2_direct_frac supports bits2 5/7");
    constexpr int frac_stride = 4 * Bits2;
    constexpr int frac_total_bits = 128 * Bits2;
    constexpr int frac_end0 = Bits2 / 2;
    constexpr int frac_off4 = 2 * Bits2;
    const __m256i vmul    = _mm256_set1_epi32(static_cast<int>(kExl3Mul1Const));
    const __m256i vones8  = _mm256_set1_epi8(1);
    const __m256i vones16 = _mm256_set1_epi16(1);
    const __m256i v510    = _mm256_set1_epi32(510);
    const __m256i vffff   = _mm256_set1_epi32(0xFFFF);
#define XE2_EXL3_AVX2_MUL1_FRAC8(ST8) \
    _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_mullo_epi32((ST8), vmul), vones8), vones16), v510))

    const __m256i frac_shift = Bits2 == 5
        ? _mm256_setr_epi32(16, 16, 13, 13, 11, 11, 8, 8)
        : _mm256_setr_epi32(16, 16, 12, 12, 9, 9, 5, 5);

    for (int tn = tn_begin; tn < tn_end; ++tn) {
        __m256 acc[8];
        for (int g = 0; g < 8; ++g) acc[g] = _mm256_setzero_ps();
        for (int tk = 0; tk < nt_k; ++tk) {
            if ((tk & 7) == 0 && tk + 8 < nt_k) {
                cpu_cold_exl3_prefetch_supertile_block(w_pack, N, 2 * Bits2, (tk >> 3) + 1, tn);
            }
            alignas(64) uint8_t gb[4 * Bits2 * 4 + 16];
            cpu_cold_exl3_load_tile_stream_frac_bytes<Bits2>(w_pack, N, tk >> 3, tk & 7, tn, gb);
            const float* xp = xp_all + static_cast<size_t>(tk) * 16u;
            for (int gout = 0; gout < 8; ++gout) {
                __m256 a = acc[gout];
                for (int xsub = 0; xsub < 4; ++xsub) {
                    const int t = gout * 4 + xsub;
                    int start_bit = t * frac_stride + frac_end0 - 16;
                    if (start_bit < 0) start_bit += frac_total_bits;
                    uint64_t raw = 0;
                    std::memcpy(&raw, gb + (start_bit >> 3), sizeof(raw));
                    uint64_t win = __builtin_bswap64(raw) << (start_bit & 7);
                    const uint32_t wlo = static_cast<uint32_t>(win >> 32);
                    const uint32_t whi = static_cast<uint32_t>((win << frac_off4) >> 32);
                    const uint64_t wp = static_cast<uint64_t>(wlo) | (static_cast<uint64_t>(whi) << 32);
                    const __m256i w32 = _mm256_set1_epi64x(static_cast<long long>(wp));
                    const __m256i st = _mm256_and_si256(_mm256_srlv_epi32(w32, frac_shift), vffff);
                    const float* xq = xp + xsub * 4;
                    const __m256 x = _mm256_setr_ps(xq[0], xq[0], xq[1], xq[1], xq[2], xq[2], xq[3], xq[3]);
                    a = _mm256_fmadd_ps(XE2_EXL3_AVX2_MUL1_FRAC8(st), x, a);
                }
                acc[gout] = a;
            }
        }
        for (int gout = 0; gout < 8; ++gout) {
            alignas(32) float lanes[8];
            _mm256_store_ps(lanes, acc[gout]);
            const float lo = (lanes[0] + lanes[2]) + (lanes[4] + lanes[6]);
            const float hi = (lanes[1] + lanes[3]) + (lanes[5] + lanes[7]);
            y_rot[tn * 16 + gout] = lo * kExl3CMul1F32;
            y_rot[tn * 16 + gout + 8] = hi * kExl3CMul1F32;
        }
    }
#undef XE2_EXL3_AVX2_MUL1_FRAC8
}
