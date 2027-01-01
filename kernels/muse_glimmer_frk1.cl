// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Native Intel Xe2 (bmg_g21 / bmg_g31) OpenCL kernels for Frank (FRK1) Muse Glimmer 1.5 (30B).
// Branchless high-MBU Xe2 vector unpack (verified bit-exact on Battlemage bmg_g21 / bmg_g31):
//   - 128-GRF decode & strip (muse_glimmer_frk1_decode128, -DMG_FRK1_DECODE128_ONLY, 13 kernels, 0-spill gated):
//       1. mg_frk1_nvfp4_gemv_2r_bf16       (2-row/SG 2-stage pipelined NVFP4 GEMV -> BF16)
//       2. mg_frk1_fp8_gemv_2r_bf16         (2-row/SG 2-stage pipelined FP8-row GEMV -> BF16)
//       3. mg_frk1_fp8_qkv_gemv_bf16        (1-launch fused FP8-row Q+K+V GEMV -> d_q, d_k, d_v at M=1)
//       4. mg_frk1_fp8_strip_dequant_bf16   (L2-strip dequant-once FP8-row -> VNNI BF16 for dp_gemm_bf16)
//       5. mg_frk1_nvfp4_strip_dequant_bf16 (L2-strip dequant-once NVFP4 -> VNNI BF16 for dp_gemm_bf16)
//       6. mg_frk1_comp_a_splitk_bf16       (Split-K BF16 SVD compensator A-proj -> H_part FP32)
//       7. mg_frk1_comp_b_add_bf16          (Vectorized 4-col/thread unroll-4 SLM-reduced SVD B^T-add)
//       8. mg_frk1_fp8_lmhead_perm_f32      (Native Zipf Tier-0 FP8-row LM head -> perm-scattered FP32 + softcap)
//       9. mg_frk1_nvfp4_lmhead_perm_f32    (Native Zipf Tier-1 NVFP4 LM head -> perm-scattered FP32 + softcap)
//      10. mg_frk1_mc_gemv_2r_bf16          (2-row/SG Mode-C 0x3600 dense 2D GEMV -> BF16 for compact/)
//      11. mg_frk1_mc_strip_dequant_bf16    (L2-strip dequant-once Mode-C 0x3600 -> VNNI BF16 for dp_gemm_bf16)
//      12. mg_frk1_nvfp4_embed_bf16         (Native FRK1 NVFP4 embed_tokens gather + optional RMSNorm -> BF16)
//      13. mg_frk1_mode_c_embed_bf16        (Native FRK1 Mode-C 0x3600 embed_tokens gather + optional RMSNorm -> BF16)
//   - 256-GRF XMX DPAS (muse_glimmer_frk1, all 15 kernels, 0-spill gated):
//      14. mg_frk1_fp8_xmx_m16_bf16         (Direct register-unpack M<=64 FP8-row BF16 XMX GEMM)
//      15. mg_frk1_nvfp4_xmx_m16_bf16       (Direct register-unpack M<=64 NVFP4 BF16 XMX GEMM)

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "xe2_common.h"
#include "dg2_block_io.h"
#include "dg2_dpas.h"

inline ushort mgf_f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}

inline float mgf_bf16_to_f32(ushort b) {
    return intel_convert_as_bfloat16_float(b);
}

inline float mgf_softcap(float v, float out_mult, float softcap) {
    float x = v * out_mult;
    if (softcap > 0.0f) {
        x = softcap * tanh(x / softcap);
    }
    return x;
}

inline float8 mgf_unpack_bf16_8(uint4 v) {
    const ushort8 u = as_ushort8(v);
    return (float8)(
        mgf_bf16_to_f32(u.s0), mgf_bf16_to_f32(u.s1),
        mgf_bf16_to_f32(u.s2), mgf_bf16_to_f32(u.s3),
        mgf_bf16_to_f32(u.s4), mgf_bf16_to_f32(u.s5),
        mgf_bf16_to_f32(u.s6), mgf_bf16_to_f32(u.s7)
    );
}

inline float4 mgf_unpack_bf16_4(uint2 v) {
    const ushort4 u = as_ushort4(v);
    return (float4)(
        mgf_bf16_to_f32(u.s0), mgf_bf16_to_f32(u.s1),
        mgf_bf16_to_f32(u.s2), mgf_bf16_to_f32(u.s3)
    );
}

inline uint2 mgf_pack_bf16_4(float4 v) {
    return as_uint2((ushort4)(
        mgf_f32_to_bf16(v.s0), mgf_f32_to_bf16(v.s1),
        mgf_f32_to_bf16(v.s2), mgf_f32_to_bf16(v.s3)
    ));
}

inline float mgf_dot8(float8 a, float8 b) {
    float d0 = a.s0 * b.s0, d1 = a.s1 * b.s1;
    d0 = fma(a.s2, b.s2, d0); d1 = fma(a.s3, b.s3, d1);
    d0 = fma(a.s4, b.s4, d0); d1 = fma(a.s5, b.s5, d1);
    d0 = fma(a.s6, b.s6, d0); d1 = fma(a.s7, b.s7, d1);
    return d0 + d1;
}

// Branchless FP8 E4M3FN -> float (value * 2^-8; exact on Xe2, 0 branches).
inline float mgf_e4m3_scale(uint code) {
    const ushort bits = (ushort)(((code & 0x7Fu) << 7) | ((code & 0x80u) << 8));
    return convert_float(as_half(bits));
}

// Branchless E2M1 packed pair unpack (value * 2^-14; exact on Xe2, 0 branches).
inline uint4 mgf_e2m1_pairs(uint x) {
    return (uint4)(((x << 9) & 0x0E000E00u) | ((x << 12) & 0x80008000u),
                   ((x << 5) & 0x0E000E00u) | ((x << 8)  & 0x80008000u),
                   ((x << 1) & 0x0E000E00u) | ((x << 4)  & 0x80008000u),
                   ((x >> 3) & 0x0E000E00u) | ( x        & 0x80008000u));
}

// Low-register branchless 8-weight NVFP4 dot product (scaled by 2^-14).
inline float mgf_e2m1_dot8(uint pk, float8 x) {
    const uint4 p = mgf_e2m1_pairs(pk);
    const float2 w0 = convert_float2(as_half2(p.x));
    const float2 w1 = convert_float2(as_half2(p.y));
    const float2 w2 = convert_float2(as_half2(p.z));
    const float2 w3 = convert_float2(as_half2(p.w));
    float d0 = w0.x * x.s0, d1 = w0.y * x.s4;
    d0 = fma(w1.x, x.s1, d0); d1 = fma(w1.y, x.s5, d1);
    d0 = fma(w2.x, x.s2, d0); d1 = fma(w2.y, x.s6, d1);
    d0 = fma(w3.x, x.s3, d0); d1 = fma(w3.y, x.s7, d1);
    return d0 + d1;
}

// Branchless 8-weight FP8 E4M3FN dot product (scaled by 2^-8).
inline float mgf_e4m3_dot8(uint w0, uint w1, float8 x) {
    return mgf_dot8(convert_float8(xe2_e4m3_u32x2_to_h8(w0, w1)), x);
}

// Mode-C 0x3600 (n16 in {40..56} step 2, n8 = n16/2 in [20..28]) zero-SLM helpers.
inline float mgf_mc_horner(uint code, float inv_rm1) {
    const float u = fma((float)code, 2.0f * inv_rm1, -1.0f);
    return rint(u * fma(73.0f, u * u, 54.0f));
}

inline uint mgf_mc_read_word(__global const uchar* slab, long bit_pos, int n8, int slab_stride) {
    const long bo = bit_pos >> 3;
    const uint sh = (uint)(bit_pos & 7L);
    const uint b0 = (uint)slab[bo];
    const uint b1 = (bo + 1 < slab_stride) ? (uint)slab[bo + 1] : 0u;
    const uint b2 = (bo + 2 < slab_stride) ? (uint)slab[bo + 2] : 0u;
    const uint b3 = (bo + 3 < slab_stride) ? (uint)slab[bo + 3] : 0u;
    const uint lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint mask = (1u << (uint)n8) - 1u;
    if (n8 <= 24 || sh == 0u) return (lo >> sh) & mask;
    const uint b4 = (bo + 4 < slab_stride) ? (uint)slab[bo + 4] : 0u;
    return ((lo >> sh) | (b4 << (32u - sh))) & mask;
}

inline void mgf_mc_params(int n8, uint* r_hi, uint* r_lo, int* k_hi) {
    if      (n8 == 12) { *r_hi = 3u;  *r_lo = 2u;  *k_hi = 6; }
    else if (n8 == 14) { *r_hi = 4u;  *r_lo = 3u;  *k_hi = 3; }
    else if (n8 == 15) { *r_hi = 4u;  *r_lo = 3u;  *k_hi = 5; }
    else if (n8 == 16) { *r_hi = 4u;  *r_lo = 4u;  *k_hi = 8; }
    else if (n8 == 17) { *r_hi = 5u;  *r_lo = 4u;  *k_hi = 3; }
    else if (n8 == 18) { *r_hi = 5u;  *r_lo = 4u;  *k_hi = 5; }
    else if (n8 == 19) { *r_hi = 5u;  *r_lo = 5u;  *k_hi = 8; }
    else if (n8 == 20) { *r_hi = 6u;  *r_lo = 5u;  *k_hi = 5; }
    else if (n8 == 21) { *r_hi = 6u;  *r_lo = 6u;  *k_hi = 8; }
    else if (n8 == 22) { *r_hi = 7u;  *r_lo = 6u;  *k_hi = 5; }
    else if (n8 == 23) { *r_hi = 7u;  *r_lo = 7u;  *k_hi = 8; }
    else if (n8 == 24) { *r_hi = 8u;  *r_lo = 8u;  *k_hi = 8; }
    else if (n8 == 25) { *r_hi = 9u;  *r_lo = 8u;  *k_hi = 5; }
    else if (n8 == 26) { *r_hi = 10u; *r_lo = 9u;  *k_hi = 3; }
    else if (n8 == 27) { *r_hi = 11u; *r_lo = 10u; *k_hi = 2; }
    else               { *r_hi = 12u; *r_lo = 11u; *k_hi = 2; }
}

inline float mgf_mc_dot8(uint w, int n8, float8 x) {
    if (n8 == 24) {
        const float inv = 1.0f / 7.0f;
        float d0 = mgf_mc_horner((w      ) & 7u, inv) * x.s0;
        float d1 = mgf_mc_horner((w >>  3) & 7u, inv) * x.s1;
        d0 = fma(mgf_mc_horner((w >>  6) & 7u, inv), x.s2, d0);
        d1 = fma(mgf_mc_horner((w >>  9) & 7u, inv), x.s3, d1);
        d0 = fma(mgf_mc_horner((w >> 12) & 7u, inv), x.s4, d0);
        d1 = fma(mgf_mc_horner((w >> 15) & 7u, inv), x.s5, d1);
        d0 = fma(mgf_mc_horner((w >> 18) & 7u, inv), x.s6, d0);
        d1 = fma(mgf_mc_horner((w >> 21) & 7u, inv), x.s7, d1);
        return d0 + d1;
    }
    if (n8 == 22) {
        const float inv7 = 1.0f / 6.0f, inv6 = 1.0f / 5.0f;
        uint q;
        q = w / 7u; float d0 = mgf_mc_horner(w - q * 7u, inv7) * x.s0; w = q;
        q = w / 7u; float d1 = mgf_mc_horner(w - q * 7u, inv7) * x.s1; w = q;
        q = w / 7u; d0 = fma(mgf_mc_horner(w - q * 7u, inv7), x.s2, d0); w = q;
        q = w / 7u; d1 = fma(mgf_mc_horner(w - q * 7u, inv7), x.s3, d1); w = q;
        q = w / 7u; d0 = fma(mgf_mc_horner(w - q * 7u, inv7), x.s4, d0); w = q;
        q = w / 6u; d1 = fma(mgf_mc_horner(w - q * 6u, inv6), x.s5, d1); w = q;
        q = w / 6u; d0 = fma(mgf_mc_horner(w - q * 6u, inv6), x.s6, d0); w = q;
        d1 = fma(mgf_mc_horner(w % 6u, inv6), x.s7, d1);
        return d0 + d1;
    }
    uint r_hi, r_lo; int k_hi;
    mgf_mc_params(n8, &r_hi, &r_lo, &k_hi);
    const float inv_hi = 1.0f / (float)(r_hi - 1u);
    const float inv_lo = 1.0f / (float)(r_lo - 1u);
    const float xv[8] = {x.s0, x.s1, x.s2, x.s3, x.s4, x.s5, x.s6, x.s7};
    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint rad = (i < k_hi) ? r_hi : r_lo;
        const float inv = (i < k_hi) ? inv_hi : inv_lo;
        const uint q = w / rad;
        const uint c = w - q * rad;
        w = q;
        if ((i & 1) == 0) d0 = fma(mgf_mc_horner(c, inv), xv[i], d0);
        else              d1 = fma(mgf_mc_horner(c, inv), xv[i], d1);
    }
    return d0 + d1;
}

inline float8 mgf_mc_unpack8_f32(uint w, int n8) {
    if (n8 == 24) {
        const float inv = 1.0f / 7.0f;
        return (float8)(
            mgf_mc_horner((w      ) & 7u, inv), mgf_mc_horner((w >>  3) & 7u, inv),
            mgf_mc_horner((w >>  6) & 7u, inv), mgf_mc_horner((w >>  9) & 7u, inv),
            mgf_mc_horner((w >> 12) & 7u, inv), mgf_mc_horner((w >> 15) & 7u, inv),
            mgf_mc_horner((w >> 18) & 7u, inv), mgf_mc_horner((w >> 21) & 7u, inv));
    }
    if (n8 == 22) {
        const float inv7 = 1.0f / 6.0f, inv6 = 1.0f / 5.0f;
        uint q;
        q = w / 7u; const float v0 = mgf_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 7u; const float v1 = mgf_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 7u; const float v2 = mgf_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 7u; const float v3 = mgf_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 7u; const float v4 = mgf_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 6u; const float v5 = mgf_mc_horner(w - q * 6u, inv6); w = q;
        q = w / 6u; const float v6 = mgf_mc_horner(w - q * 6u, inv6); w = q;
        return (float8)(v0, v1, v2, v3, v4, v5, v6, mgf_mc_horner(w % 6u, inv6));
    }
    uint r_hi, r_lo; int k_hi;
    mgf_mc_params(n8, &r_hi, &r_lo, &k_hi);
    const float inv_hi = 1.0f / (float)(r_hi - 1u);
    const float inv_lo = 1.0f / (float)(r_lo - 1u);
    float fv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint rad = (i < k_hi) ? r_hi : r_lo;
        const float inv = (i < k_hi) ? inv_hi : inv_lo;
        const uint q = w / rad;
        fv[i] = mgf_mc_horner(w - q * rad, inv);
        w = q;
    }
    return (float8)(fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], fv[7]);
}

// ============================================================================
// 1. 2-Row/SG Software-Pipelined NVFP4 GEMV -> BF16 (128-GRF, 0-spill)
// s_global = true FRK1 s_global; multiplied by 4194304.0f (2^22) ONCE at epilogue!
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1) (8 SGs x 2 rows = 16 rows/WG)
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_nvfp4_gemv_2r_bf16(
    __global const ushort* restrict X,
    __global const uchar*  restrict Wp,
    __global const uchar*  restrict Wsc,
    const float                     s_global,
    __global ushort*       restrict Y,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = ((int)get_group_id(0) * 8 + sg) * 2;
    if (n0 >= N) return;
    const int n1      = n0 + 1;
    const bool has_n1 = (n1 < N);
    const int n1_s    = has_n1 ? n1 : n0;

    const long K2  = (long)(K >> 1);
    const int  K16 = K >> 4;
    const float s_global_scaled = s_global * 4194304.0f;
    __global const uint2* w0_ptr = (__global const uint2*)(Wp + (long)n0   * K2);
    __global const uint2* w1_ptr = (__global const uint2*)(Wp + (long)n1_s * K2);
    __global const uchar* s0_ptr = Wsc + (long)n0   * (long)K16;
    __global const uchar* s1_ptr = Wsc + (long)n1_s * (long)K16;

    if (M == 1) {
        __global const uint4* x_ptr = (__global const uint4*)X;
        float acc0 = 0.0f, acc1 = 0.0f;
        if ((K16 & 15) == 0 && K16 >= 16) {
            uint2 pw0 = w0_ptr[lane];
            uint2 pw1 = w1_ptr[lane];
            uint  sc0 = (uint)s0_ptr[lane];
            uint  sc1 = (uint)s1_ptr[lane];
            for (int g0 = 0; g0 < K16; g0 += 16) {
                const int g  = g0 + lane;
                const int gn = g + 16;
                const bool hn = (g0 + 16 < K16);
                const uint2 pw0_n = hn ? w0_ptr[gn] : pw0;
                const uint2 pw1_n = hn ? w1_ptr[gn] : pw1;
                const uint  sc0_n = hn ? (uint)s0_ptr[gn] : sc0;
                const uint  sc1_n = hn ? (uint)s1_ptr[gn] : sc1;

                const float8 xa = mgf_unpack_bf16_8(x_ptr[g * 2]);
                float d0 = mgf_e2m1_dot8(pw0.x, xa);
                float d1 = mgf_e2m1_dot8(pw1.x, xa);
                const float8 xb = mgf_unpack_bf16_8(x_ptr[g * 2 + 1]);
                d0 += mgf_e2m1_dot8(pw0.y, xb);
                d1 += mgf_e2m1_dot8(pw1.y, xb);

                acc0 = fma(d0, mgf_e4m3_scale(sc0), acc0);
                acc1 = fma(d1, mgf_e4m3_scale(sc1), acc1);

                pw0 = pw0_n; pw1 = pw1_n; sc0 = sc0_n; sc1 = sc1_n;
            }
        } else {
            for (int g = lane; g < K16; g += 16) {
                const uint2 pw0 = w0_ptr[g];
                const uint2 pw1 = w1_ptr[g];
                const uint  sc0 = (uint)s0_ptr[g];
                const uint  sc1 = (uint)s1_ptr[g];
                const float8 xa = mgf_unpack_bf16_8(x_ptr[g * 2]);
                float d0 = mgf_e2m1_dot8(pw0.x, xa);
                float d1 = mgf_e2m1_dot8(pw1.x, xa);
                const float8 xb = mgf_unpack_bf16_8(x_ptr[g * 2 + 1]);
                d0 += mgf_e2m1_dot8(pw0.y, xb);
                d1 += mgf_e2m1_dot8(pw1.y, xb);
                acc0 = fma(d0, mgf_e4m3_scale(sc0), acc0);
                acc1 = fma(d1, mgf_e4m3_scale(sc1), acc1);
            }
        }
        const float v0 = sub_group_reduce_add(acc0) * s_global_scaled;
        const float v1 = sub_group_reduce_add(acc1) * s_global_scaled;
        if (lane == 0) {
            Y[n0] = mgf_f32_to_bf16(v0);
            if (has_n1) Y[n1] = mgf_f32_to_bf16(v1);
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        __global const uint4* x_ptr = (__global const uint4*)(X + (long)m * (long)K);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int g = lane; g < K16; g += 16) {
            const uint2 pw0 = w0_ptr[g];
            const uint2 pw1 = w1_ptr[g];
            const uint  sc0 = (uint)s0_ptr[g];
            const uint  sc1 = (uint)s1_ptr[g];
            const float8 xa = mgf_unpack_bf16_8(x_ptr[g * 2]);
            float d0 = mgf_e2m1_dot8(pw0.x, xa);
            float d1 = mgf_e2m1_dot8(pw1.x, xa);
            const float8 xb = mgf_unpack_bf16_8(x_ptr[g * 2 + 1]);
            d0 += mgf_e2m1_dot8(pw0.y, xb);
            d1 += mgf_e2m1_dot8(pw1.y, xb);
            acc0 = fma(d0, mgf_e4m3_scale(sc0), acc0);
            acc1 = fma(d1, mgf_e4m3_scale(sc1), acc1);
        }
        const float v0 = sub_group_reduce_add(acc0) * s_global_scaled;
        const float v1 = sub_group_reduce_add(acc1) * s_global_scaled;
        if (lane == 0) {
            const long row_o = (long)m * (long)N;
            Y[row_o + n0] = mgf_f32_to_bf16(v0);
            if (has_n1) Y[row_o + n1] = mgf_f32_to_bf16(v1);
        }
    }
}

// ============================================================================
// 2. 2-Row/SG Software-Pipelined FP8-Row GEMV -> BF16 (128-GRF, 0-spill)
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1) (8 SGs x 2 rows = 16 rows/WG)
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_fp8_gemv_2r_bf16(
    __global const ushort* restrict X,
    __global const uchar*  restrict W,
    __global const float*  restrict S,
    __global ushort*       restrict Y,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = ((int)get_group_id(0) * 8 + sg) * 2;
    if (n0 >= N) return;
    const int n1      = n0 + 1;
    const bool has_n1 = (n1 < N);
    const int n1_s    = has_n1 ? n1 : n0;

    const int n_blk8 = K >> 3;
    __global const uint2* w0_ptr = (__global const uint2*)(W + (long)n0   * (long)K);
    __global const uint2* w1_ptr = (__global const uint2*)(W + (long)n1_s * (long)K);
    const float sc0 = S[n0]   * 256.0f;
    const float sc1 = S[n1_s] * 256.0f;

    if (M == 1) {
        __global const uint4* x_ptr = (__global const uint4*)X;
        float acc0 = 0.0f, acc1 = 0.0f;
        if ((n_blk8 & 15) == 0 && n_blk8 >= 16) {
            uint2 pw0 = w0_ptr[lane];
            uint2 pw1 = w1_ptr[lane];
            for (int b0 = 0; b0 < n_blk8; b0 += 16) {
                const int b  = b0 + lane;
                const int bn = b + 16;
                const bool hn = (b0 + 16 < n_blk8);
                const uint2 pw0_n = hn ? w0_ptr[bn] : pw0;
                const uint2 pw1_n = hn ? w1_ptr[bn] : pw1;

                const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
                acc0 += mgf_e4m3_dot8(pw0.x, pw0.y, xv);
                acc1 += mgf_e4m3_dot8(pw1.x, pw1.y, xv);

                pw0 = pw0_n; pw1 = pw1_n;
            }
        } else {
            for (int b = lane; b < n_blk8; b += 16) {
                const uint2 pw0 = w0_ptr[b];
                const uint2 pw1 = w1_ptr[b];
                const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
                acc0 += mgf_e4m3_dot8(pw0.x, pw0.y, xv);
                acc1 += mgf_e4m3_dot8(pw1.x, pw1.y, xv);
            }
        }
        const float v0 = sub_group_reduce_add(acc0) * sc0;
        const float v1 = sub_group_reduce_add(acc1) * sc1;
        if (lane == 0) {
            Y[n0] = mgf_f32_to_bf16(v0);
            if (has_n1) Y[n1] = mgf_f32_to_bf16(v1);
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        __global const uint4* x_ptr = (__global const uint4*)(X + (long)m * (long)K);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = lane; b < n_blk8; b += 16) {
            const uint2 pw0 = w0_ptr[b];
            const uint2 pw1 = w1_ptr[b];
            const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
            acc0 += mgf_e4m3_dot8(pw0.x, pw0.y, xv);
            acc1 += mgf_e4m3_dot8(pw1.x, pw1.y, xv);
        }
        const float v0 = sub_group_reduce_add(acc0) * sc0;
        const float v1 = sub_group_reduce_add(acc1) * sc1;
        if (lane == 0) {
            const long row_o = (long)m * (long)N;
            Y[row_o + n0] = mgf_f32_to_bf16(v0);
            if (has_n1) Y[row_o + n1] = mgf_f32_to_bf16(v1);
        }
    }
}

// ============================================================================
// 3. Fused 1-Launch FP8-Row Q+K+V GEMV at M=1 (128-GRF, 0-spill, 0 extra VRAM)
// Requires Nq, Nk, Nv all even.
// Grid: (ceil((Nq + Nk + Nv) / 16), 1, 1), Local: (128, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_fp8_qkv_gemv_bf16(
    __global const ushort* restrict X,
    __global const uchar*  restrict Wq, __global const float* restrict Sq, __global ushort* restrict Yq,
    __global const uchar*  restrict Wk, __global const float* restrict Sk, __global ushort* restrict Yk,
    __global const uchar*  restrict Wv, __global const float* restrict Sv, __global ushort* restrict Yv,
    const int K, const int Nq, const int Nk, const int Nv
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int g_n0 = ((int)get_group_id(0) * 8 + sg) * 2;
    const int n_tot = Nq + Nk + Nv;
    if (g_n0 >= n_tot) return;

    __global const uchar* W;
    __global const float* S;
    __global ushort*      Y;
    int n0;
    if (g_n0 < Nq) {
        W = Wq; S = Sq; Y = Yq; n0 = g_n0;
    } else if (g_n0 < Nq + Nk) {
        W = Wk; S = Sk; Y = Yk; n0 = g_n0 - Nq;
    } else {
        W = Wv; S = Sv; Y = Yv; n0 = g_n0 - (Nq + Nk);
    }
    const int n1 = n0 + 1;
    const int n_blk8 = K >> 3;
    __global const uint2* w0_ptr = (__global const uint2*)(W + (long)n0 * (long)K);
    __global const uint2* w1_ptr = (__global const uint2*)(W + (long)n1 * (long)K);
    __global const uint4* x_ptr  = (__global const uint4*)X;
    const float sc0 = S[n0] * 256.0f;
    const float sc1 = S[n1] * 256.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    if ((n_blk8 & 15) == 0 && n_blk8 >= 16) {
        uint2 pw0 = w0_ptr[lane];
        uint2 pw1 = w1_ptr[lane];
        for (int b0 = 0; b0 < n_blk8; b0 += 16) {
            const int b  = b0 + lane;
            const int bn = b + 16;
            const bool hn = (b0 + 16 < n_blk8);
            const uint2 pw0_n = hn ? w0_ptr[bn] : pw0;
            const uint2 pw1_n = hn ? w1_ptr[bn] : pw1;

            const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
            acc0 += mgf_e4m3_dot8(pw0.x, pw0.y, xv);
            acc1 += mgf_e4m3_dot8(pw1.x, pw1.y, xv);

            pw0 = pw0_n; pw1 = pw1_n;
        }
    } else {
        for (int b = lane; b < n_blk8; b += 16) {
            const uint2 pw0 = w0_ptr[b];
            const uint2 pw1 = w1_ptr[b];
            const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
            acc0 += mgf_e4m3_dot8(pw0.x, pw0.y, xv);
            acc1 += mgf_e4m3_dot8(pw1.x, pw1.y, xv);
        }
    }
    const float v0 = sub_group_reduce_add(acc0) * sc0;
    const float v1 = sub_group_reduce_add(acc1) * sc1;
    if (lane == 0) {
        Y[n0] = mgf_f32_to_bf16(v0);
        Y[n1] = mgf_f32_to_bf16(v1);
    }
}

// ============================================================================
// 4. L2-Strip Dequant-Once FP8-Row -> VNNI BF16 (128-GRF, 0-spill)
// Matches exact W_strip[n_cnt/16][K/16][8][16] layout of mg_nvfp4_strip_dequant_bf16!
// Grid: (ceil(n_cnt / 64), K / 128, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_fp8_strip_dequant_bf16(
    __global const uchar* restrict W,
    __global const float* restrict S,
    __global uint*        restrict W_strip,
    const int n_begin, const int n_cnt, const int K
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt     = (int)get_group_id(0) * 4 + sg;
    const int nt_tot = n_cnt >> 4;
    if (nt >= nt_tot) return;

    const int G      = K >> 7;
    const int kb_tot = K >> 4;
    const int n0     = n_begin + nt * 16;
    const int blk_l  = lane >> 1;
    const int p0     = (lane & 1) << 2;
    const int g_step = (int)get_num_groups(1);
    const float sc_lane = S[n0 + lane] * 256.0f;

    __global uint* wt = W_strip + (long)nt * (long)kb_tot * 128L;
    __local uint s_T[4][8][8][17];

    for (int g = (int)get_group_id(1); g < G; g += g_step) {
        const long ku = ((long)g << 4) + (long)lane;
        #pragma unroll 1
        for (int r = 0; r < 16; ++r) {
            const uint2 w = ((__global const uint2*)(W + (long)(n0 + r) * (long)K))[ku];
            const float sc = sub_group_broadcast(sc_lane, (uint)r);
            const float8 wf = convert_float8(xe2_e4m3_u32x2_to_h8(w.x, w.y)) * sc;
            const uint4 q = as_uint4(intel_convert_bfloat168_as_ushort8(wf));
            s_T[sg][blk_l][p0 + 0][r] = q.x;
            s_T[sg][blk_l][p0 + 1][r] = q.y;
            s_T[sg][blk_l][p0 + 2][r] = q.z;
            s_T[sg][blk_l][p0 + 3][r] = q.w;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        const int kb_base = g << 3;
        #pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            __global uint* dst = wt + (long)(kb_base + b) * 128L;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                dst[p * 16 + lane] = s_T[sg][b][p][lane];
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ============================================================================
// 5. L2-Strip Dequant-Once NVFP4 -> VNNI BF16 (128-GRF, 0-spill)
// Grid: (ceil(n_cnt / 64), K / 128, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_nvfp4_strip_dequant_bf16(
    __global const uchar* restrict Wp,
    __global const uchar* restrict Wsc,
    const float                    s_global,
    __global uint*        restrict W_strip,
    const int n_begin, const int n_cnt, const int K
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt     = (int)get_group_id(0) * 4 + sg;
    const int nt_tot = n_cnt >> 4;
    if (nt >= nt_tot) return;

    const int G      = K >> 7;
    const int K2     = K >> 1;
    const int K16    = K >> 4;
    const int n0     = n_begin + nt * 16;
    const int blk_l  = lane >> 1;
    const int p0     = (lane & 1) << 2;
    const int g_step = (int)get_num_groups(1);
    const float sg22 = s_global * 4194304.0f;

    __global uint* wt = W_strip + (long)nt * (long)K16 * 128L;
    __local uint s_T[4][8][8][17];

    for (int g = (int)get_group_id(1); g < G; g += g_step) {
        const long ku = ((long)g << 4) + (long)lane;
        const long su = ((long)g << 3) + (long)blk_l;
        #pragma unroll 1
        for (int r = 0; r < 16; ++r) {
            const uint w = ((__global const uint*)(Wp + (long)(n0 + r) * (long)K2))[ku];
            const float sc = mgf_e4m3_scale((uint)Wsc[(long)(n0 + r) * (long)K16 + su]) * sg22;
            const uint4 q = as_uint4(intel_convert_bfloat168_as_ushort8(convert_float8(xe2_e2m1_u32_to_h8(w)) * sc));
            s_T[sg][blk_l][p0 + 0][r] = q.x;
            s_T[sg][blk_l][p0 + 1][r] = q.y;
            s_T[sg][blk_l][p0 + 2][r] = q.z;
            s_T[sg][blk_l][p0 + 3][r] = q.w;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        const int kb_base = g << 3;
        #pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            __global uint* dst = wt + (long)(kb_base + b) * 128L;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                dst[p * 16 + lane] = s_T[sg][b][p][lane];
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ============================================================================
// 6. BF16 SVD Linear Compensator Stage A (Split-K, 128-GRF, 0-spill)
// Grid: (ceil(R / 8), S_k, ceil(M / 4)), Local: (128, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_comp_a_splitk_bf16(
    __global const ushort* restrict X,
    __global const ushort* restrict A,
    __global float*        restrict H_part,
    const int M, const int K, const int R, const int S_k
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int r    = (int)get_group_id(0) * 8 + sg;
    const int sk   = (int)get_group_id(1);
    const int m0   = (int)get_group_id(2) * 4;
    if (r >= R || sk >= S_k || m0 >= M) return;

    const int n_blk8 = K >> 3;
    const int b_beg  = (n_blk8 * sk) / S_k;
    const int b_end  = (n_blk8 * (sk + 1)) / S_k;
    __global const uint4* a_ptr = (__global const uint4*)(A + (long)r * (long)K);

    const int rem = min(4, M - m0);
    if (rem == 1) {
        __global const uint4* x0 = (__global const uint4*)(X + (long)m0 * (long)K);
        float acc = 0.0f;
        for (int b = b_beg + lane; b < b_end; b += 16) {
            acc += mgf_dot8(mgf_unpack_bf16_8(a_ptr[b]), mgf_unpack_bf16_8(x0[b]));
        }
        const float tot = sub_group_reduce_add(acc);
        if (lane == 0) H_part[((long)m0 * (long)S_k + (long)sk) * (long)R + (long)r] = tot;
        return;
    }

    __global const uint4* x0 = (__global const uint4*)(X + (long)(m0 + 0) * (long)K);
    __global const uint4* x1 = (rem > 1) ? (__global const uint4*)(X + (long)(m0 + 1) * (long)K) : x0;
    __global const uint4* x2 = (rem > 2) ? (__global const uint4*)(X + (long)(m0 + 2) * (long)K) : x0;
    __global const uint4* x3 = (rem > 3) ? (__global const uint4*)(X + (long)(m0 + 3) * (long)K) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = b_beg + lane; b < b_end; b += 16) {
        const float8 av = mgf_unpack_bf16_8(a_ptr[b]);
        acc0 += mgf_dot8(av, mgf_unpack_bf16_8(x0[b]));
        if (rem > 1) acc1 += mgf_dot8(av, mgf_unpack_bf16_8(x1[b]));
        if (rem > 2) acc2 += mgf_dot8(av, mgf_unpack_bf16_8(x2[b]));
        if (rem > 3) acc3 += mgf_dot8(av, mgf_unpack_bf16_8(x3[b]));
    }
    const float t0 = sub_group_reduce_add(acc0);
    const float t1 = (rem > 1) ? sub_group_reduce_add(acc1) : 0.0f;
    const float t2 = (rem > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    const float t3 = (rem > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        H_part[((long)(m0 + 0) * (long)S_k + (long)sk) * (long)R + (long)r] = t0;
        if (rem > 1) H_part[((long)(m0 + 1) * (long)S_k + (long)sk) * (long)R + (long)r] = t1;
        if (rem > 2) H_part[((long)(m0 + 2) * (long)S_k + (long)sk) * (long)R + (long)r] = t2;
        if (rem > 3) H_part[((long)(m0 + 3) * (long)S_k + (long)sk) * (long)R + (long)r] = t3;
    }
}

// ============================================================================
// 7. Vectorized BF16 SVD Linear Compensator Stage B (4 cols/thread, 128B/SG coalesced!)
// Each WG has 32 threads (2 SGs) x 4 cols = 128 cols/WG -> 32/52/156 WGs saturating all 32 Xe-cores!
// Grid: (ceil(N / 128), ceil(M / 4), 1), Local: (32, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_comp_b_add_bf16(
    __global ushort*       restrict Y,
    __global const ushort* restrict B_T,
    __global const float*  restrict H_part,
    const int M, const int dst_stride, const int col_off,
    const int N, const int R, const int S_k, const float scale
) {
    const int tid = (int)get_local_id(0); // 0..31
    const int n4  = ((int)get_group_id(0) * 32 + tid) * 4;
    const int m0  = (int)get_group_id(1) * 4;
    if (m0 >= M) return;
    const int rem = min(4, M - m0);
    const bool vec_ok = (n4 + 4 <= N) && ((N & 3) == 0) && ((dst_stride & 3) == 0) && ((col_off & 3) == 0);

    __local float s_h[4][64];

    float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f), acc2 = (float4)(0.0f), acc3 = (float4)(0.0f);
    for (int r0 = 0; r0 < R; r0 += 64) {
        const int r_cnt = min(64, R - r0);
        for (int idx = tid; idx < rem * r_cnt; idx += 32) {
            const int dm = idx / r_cnt;
            const int dr = idx - dm * r_cnt;
            const int r  = r0 + dr;
            float sum = 0.0f;
            const long base = (long)(m0 + dm) * (long)S_k * (long)R + (long)r;
            for (int sk = 0; sk < S_k; ++sk) {
                sum += H_part[base + (long)sk * (long)R];
            }
            s_h[dm][dr] = sum * scale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (vec_ok) {
            const long n4_u = (long)(n4 >> 2);
            const long N_u  = (long)(N >> 2);
            __global const uint2* bt_u = (__global const uint2*)B_T;
            if (rem == 1) {
                int dr = 0;
                for (; dr + 3 < r_cnt; dr += 4) {
                    const uint2 p0 = bt_u[(long)(r0 + dr + 0) * N_u + n4_u];
                    const uint2 p1 = bt_u[(long)(r0 + dr + 1) * N_u + n4_u];
                    const uint2 p2 = bt_u[(long)(r0 + dr + 2) * N_u + n4_u];
                    const uint2 p3 = bt_u[(long)(r0 + dr + 3) * N_u + n4_u];
                    acc0 = fma(mgf_unpack_bf16_4(p0), (float4)(s_h[0][dr + 0]), acc0);
                    acc0 = fma(mgf_unpack_bf16_4(p1), (float4)(s_h[0][dr + 1]), acc0);
                    acc0 = fma(mgf_unpack_bf16_4(p2), (float4)(s_h[0][dr + 2]), acc0);
                    acc0 = fma(mgf_unpack_bf16_4(p3), (float4)(s_h[0][dr + 3]), acc0);
                }
                for (; dr < r_cnt; ++dr) {
                    const uint2 p0 = bt_u[(long)(r0 + dr) * N_u + n4_u];
                    acc0 = fma(mgf_unpack_bf16_4(p0), (float4)(s_h[0][dr]), acc0);
                }
            } else {
                for (int dr = 0; dr < r_cnt; ++dr) {
                    const float4 bv = mgf_unpack_bf16_4(bt_u[(long)(r0 + dr) * N_u + n4_u]);
                    acc0 = fma(bv, (float4)(s_h[0][dr]), acc0);
                    if (rem > 1) acc1 = fma(bv, (float4)(s_h[1][dr]), acc1);
                    if (rem > 2) acc2 = fma(bv, (float4)(s_h[2][dr]), acc2);
                    if (rem > 3) acc3 = fma(bv, (float4)(s_h[3][dr]), acc3);
                }
            }
        } else if (n4 < N) {
            for (int dr = 0; dr < r_cnt; ++dr) {
                const long row_b = (long)(r0 + dr) * (long)N;
                const float4 bv = (float4)(
                    mgf_bf16_to_f32(B_T[row_b + n4]),
                    (n4 + 1 < N) ? mgf_bf16_to_f32(B_T[row_b + n4 + 1]) : 0.0f,
                    (n4 + 2 < N) ? mgf_bf16_to_f32(B_T[row_b + n4 + 2]) : 0.0f,
                    (n4 + 3 < N) ? mgf_bf16_to_f32(B_T[row_b + n4 + 3]) : 0.0f
                );
                acc0 = fma(bv, (float4)(s_h[0][dr]), acc0);
                if (rem > 1) acc1 = fma(bv, (float4)(s_h[1][dr]), acc1);
                if (rem > 2) acc2 = fma(bv, (float4)(s_h[2][dr]), acc2);
                if (rem > 3) acc3 = fma(bv, (float4)(s_h[3][dr]), acc3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (vec_ok) {
        __global uint2* y_u = (__global uint2*)Y;
        const long ds_u = (long)(dst_stride >> 2);
        const long c_u  = (long)((col_off + n4) >> 2);
        const long i0 = (long)(m0 + 0) * ds_u + c_u;
        y_u[i0] = mgf_pack_bf16_4(mgf_unpack_bf16_4(y_u[i0]) + acc0);
        if (rem > 1) {
            const long i1 = (long)(m0 + 1) * ds_u + c_u;
            y_u[i1] = mgf_pack_bf16_4(mgf_unpack_bf16_4(y_u[i1]) + acc1);
        }
        if (rem > 2) {
            const long i2 = (long)(m0 + 2) * ds_u + c_u;
            y_u[i2] = mgf_pack_bf16_4(mgf_unpack_bf16_4(y_u[i2]) + acc2);
        }
        if (rem > 3) {
            const long i3 = (long)(m0 + 3) * ds_u + c_u;
            y_u[i3] = mgf_pack_bf16_4(mgf_unpack_bf16_4(y_u[i3]) + acc3);
        }
    } else if (n4 < N) {
        for (int k = 0; k < 4 && (n4 + k) < N; ++k) {
            const long c = (long)(col_off + n4 + k);
            const long i0 = (long)(m0 + 0) * (long)dst_stride + c;
            Y[i0] = mgf_f32_to_bf16(mgf_bf16_to_f32(Y[i0]) + acc0[k]);
            if (rem > 1) {
                const long i1 = (long)(m0 + 1) * (long)dst_stride + c;
                Y[i1] = mgf_f32_to_bf16(mgf_bf16_to_f32(Y[i1]) + acc1[k]);
            }
            if (rem > 2) {
                const long i2 = (long)(m0 + 2) * (long)dst_stride + c;
                Y[i2] = mgf_f32_to_bf16(mgf_bf16_to_f32(Y[i2]) + acc2[k]);
            }
            if (rem > 3) {
                const long i3 = (long)(m0 + 3) * (long)dst_stride + c;
                Y[i3] = mgf_f32_to_bf16(mgf_bf16_to_f32(Y[i3]) + acc3[k]);
            }
        }
    }
}

// ============================================================================
// 8. Native Zipf Tier-0 FP8-Row LM Head (perm-scattered FP32 + softcap, 128-GRF)
// Grid: (ceil(N_tier / 16), 1, 1), Local: (128, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_fp8_lmhead_perm_f32(
    __global const ushort* restrict X,
    __global const uchar*  restrict W,
    __global const float*  restrict S,
    __global const int*    restrict Perm,
    __global float*        restrict Logits,
    const int M, const int K, const int N_tier, const int V_local, const int v_off,
    const float out_mult, const float softcap
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int i0   = ((int)get_group_id(0) * 8 + sg) * 2;
    if (i0 >= N_tier) return;
    const int i1      = i0 + 1;
    const bool has_i1 = (i1 < N_tier);
    const int i1_s    = has_i1 ? i1 : i0;

    const int v0 = Perm[i0] - v_off;
    const int v1 = has_i1 ? (Perm[i1] - v_off) : -1;
    const bool w0_ok = (v0 >= 0 && v0 < V_local);
    const bool w1_ok = (has_i1 && v1 >= 0 && v1 < V_local);
    if (!w0_ok && !w1_ok) return;

    const int n_blk8 = K >> 3;
    __global const uint2* w0_ptr = (__global const uint2*)(W + (long)i0   * (long)K);
    __global const uint2* w1_ptr = (__global const uint2*)(W + (long)i1_s * (long)K);
    const float sc0 = S[i0]   * 256.0f;
    const float sc1 = S[i1_s] * 256.0f;

    if (M == 1) {
        __global const uint4* x_ptr = (__global const uint4*)X;
        float acc0 = 0.0f, acc1 = 0.0f;
        if ((n_blk8 & 15) == 0 && n_blk8 >= 16) {
            uint2 pw0 = w0_ptr[lane];
            uint2 pw1 = w1_ptr[lane];
            for (int b0 = 0; b0 < n_blk8; b0 += 16) {
                const int b  = b0 + lane;
                const int bn = b + 16;
                const bool hn = (b0 + 16 < n_blk8);
                const uint2 pw0_n = hn ? w0_ptr[bn] : pw0;
                const uint2 pw1_n = hn ? w1_ptr[bn] : pw1;

                const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
                acc0 += mgf_e4m3_dot8(pw0.x, pw0.y, xv);
                acc1 += mgf_e4m3_dot8(pw1.x, pw1.y, xv);
                pw0 = pw0_n; pw1 = pw1_n;
            }
        } else {
            for (int b = lane; b < n_blk8; b += 16) {
                const uint2 pw0 = w0_ptr[b];
                const uint2 pw1 = w1_ptr[b];
                const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
                acc0 += mgf_e4m3_dot8(pw0.x, pw0.y, xv);
                acc1 += mgf_e4m3_dot8(pw1.x, pw1.y, xv);
            }
        }
        const float r0 = sub_group_reduce_add(acc0) * sc0;
        const float r1 = sub_group_reduce_add(acc1) * sc1;
        if (lane == 0) {
            if (w0_ok) Logits[v0] = mgf_softcap(r0, out_mult, softcap);
            if (w1_ok) Logits[v1] = mgf_softcap(r1, out_mult, softcap);
        }
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int rem = min(4, M - m0);
        __global const uint4* x0 = (__global const uint4*)(X + (long)(m0 + 0) * (long)K);
        __global const uint4* x1 = (rem > 1) ? (__global const uint4*)(X + (long)(m0 + 1) * (long)K) : x0;
        __global const uint4* x2 = (rem > 2) ? (__global const uint4*)(X + (long)(m0 + 2) * (long)K) : x0;
        __global const uint4* x3 = (rem > 3) ? (__global const uint4*)(X + (long)(m0 + 3) * (long)K) : x0;

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        for (int b = lane; b < n_blk8; b += 16) {
            const uint2 pw0 = w0_ptr[b];
            const uint2 pw1 = w1_ptr[b];
            const float8 f0 = convert_float8(xe2_e4m3_u32x2_to_h8(pw0.x, pw0.y));
            const float8 f1 = convert_float8(xe2_e4m3_u32x2_to_h8(pw1.x, pw1.y));
            {
                const float8 xv = mgf_unpack_bf16_8(x0[b]);
                a00 += mgf_dot8(f0, xv); a10 += mgf_dot8(f1, xv);
            }
            if (rem > 1) {
                const float8 xv = mgf_unpack_bf16_8(x1[b]);
                a01 += mgf_dot8(f0, xv); a11 += mgf_dot8(f1, xv);
            }
            if (rem > 2) {
                const float8 xv = mgf_unpack_bf16_8(x2[b]);
                a02 += mgf_dot8(f0, xv); a12 += mgf_dot8(f1, xv);
            }
            if (rem > 3) {
                const float8 xv = mgf_unpack_bf16_8(x3[b]);
                a03 += mgf_dot8(f0, xv); a13 += mgf_dot8(f1, xv);
            }
        }
        const float r00 = sub_group_reduce_add(a00) * sc0;
        const float r10 = sub_group_reduce_add(a10) * sc1;
        const float r01 = (rem > 1) ? sub_group_reduce_add(a01) * sc0 : 0.0f;
        const float r11 = (rem > 1) ? sub_group_reduce_add(a11) * sc1 : 0.0f;
        const float r02 = (rem > 2) ? sub_group_reduce_add(a02) * sc0 : 0.0f;
        const float r12 = (rem > 2) ? sub_group_reduce_add(a12) * sc1 : 0.0f;
        const float r03 = (rem > 3) ? sub_group_reduce_add(a03) * sc0 : 0.0f;
        const float r13 = (rem > 3) ? sub_group_reduce_add(a13) * sc1 : 0.0f;
        if (lane == 0) {
            if (w0_ok) {
                Logits[(long)(m0 + 0) * (long)V_local + (long)v0] = mgf_softcap(r00, out_mult, softcap);
                if (rem > 1) Logits[(long)(m0 + 1) * (long)V_local + (long)v0] = mgf_softcap(r01, out_mult, softcap);
                if (rem > 2) Logits[(long)(m0 + 2) * (long)V_local + (long)v0] = mgf_softcap(r02, out_mult, softcap);
                if (rem > 3) Logits[(long)(m0 + 3) * (long)V_local + (long)v0] = mgf_softcap(r03, out_mult, softcap);
            }
            if (w1_ok) {
                Logits[(long)(m0 + 0) * (long)V_local + (long)v1] = mgf_softcap(r10, out_mult, softcap);
                if (rem > 1) Logits[(long)(m0 + 1) * (long)V_local + (long)v1] = mgf_softcap(r11, out_mult, softcap);
                if (rem > 2) Logits[(long)(m0 + 2) * (long)V_local + (long)v1] = mgf_softcap(r12, out_mult, softcap);
                if (rem > 3) Logits[(long)(m0 + 3) * (long)V_local + (long)v1] = mgf_softcap(r13, out_mult, softcap);
            }
        }
    }
}

// ============================================================================
// 9. Native Zipf Tier-1 NVFP4 LM Head (perm-scattered FP32 + softcap, 128-GRF)
// Grid: (ceil(N_tier / 16), 1, 1), Local: (128, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_nvfp4_lmhead_perm_f32(
    __global const ushort* restrict X,
    __global const uchar*  restrict Wp,
    __global const uchar*  restrict Wsc,
    const float                     s_global,
    __global const int*    restrict Perm,
    __global float*        restrict Logits,
    const int M, const int K, const int N_tier, const int perm_off,
    const int V_local, const int v_off,
    const float out_mult, const float softcap
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int i0   = ((int)get_group_id(0) * 8 + sg) * 2;
    if (i0 >= N_tier) return;
    const int i1      = i0 + 1;
    const bool has_i1 = (i1 < N_tier);
    const int i1_s    = has_i1 ? i1 : i0;

    const int v0 = Perm[perm_off + i0] - v_off;
    const int v1 = has_i1 ? (Perm[perm_off + i1] - v_off) : -1;
    const bool w0_ok = (v0 >= 0 && v0 < V_local);
    const bool w1_ok = (has_i1 && v1 >= 0 && v1 < V_local);
    if (!w0_ok && !w1_ok) return;

    const long K2  = (long)(K >> 1);
    const int  K16 = K >> 4;
    const float s_global_scaled = s_global * 4194304.0f;
    __global const uint2* w0_ptr = (__global const uint2*)(Wp + (long)i0   * K2);
    __global const uint2* w1_ptr = (__global const uint2*)(Wp + (long)i1_s * K2);
    __global const uchar* s0_ptr = Wsc + (long)i0   * (long)K16;
    __global const uchar* s1_ptr = Wsc + (long)i1_s * (long)K16;

    if (M == 1) {
        __global const uint4* x_ptr = (__global const uint4*)X;
        float acc0 = 0.0f, acc1 = 0.0f;
        if ((K16 & 15) == 0 && K16 >= 16) {
            uint2 pw0 = w0_ptr[lane];
            uint2 pw1 = w1_ptr[lane];
            uint  sc0 = (uint)s0_ptr[lane];
            uint  sc1 = (uint)s1_ptr[lane];
            for (int g0 = 0; g0 < K16; g0 += 16) {
                const int g  = g0 + lane;
                const int gn = g + 16;
                const bool hn = (g0 + 16 < K16);
                const uint2 pw0_n = hn ? w0_ptr[gn] : pw0;
                const uint2 pw1_n = hn ? w1_ptr[gn] : pw1;
                const uint  sc0_n = hn ? (uint)s0_ptr[gn] : sc0;
                const uint  sc1_n = hn ? (uint)s1_ptr[gn] : sc1;

                const float8 xa = mgf_unpack_bf16_8(x_ptr[g * 2]);
                float d0 = mgf_e2m1_dot8(pw0.x, xa);
                float d1 = mgf_e2m1_dot8(pw1.x, xa);
                const float8 xb = mgf_unpack_bf16_8(x_ptr[g * 2 + 1]);
                d0 += mgf_e2m1_dot8(pw0.y, xb);
                d1 += mgf_e2m1_dot8(pw1.y, xb);

                acc0 = fma(d0, mgf_e4m3_scale(sc0), acc0);
                acc1 = fma(d1, mgf_e4m3_scale(sc1), acc1);
                pw0 = pw0_n; pw1 = pw1_n; sc0 = sc0_n; sc1 = sc1_n;
            }
        } else {
            for (int g = lane; g < K16; g += 16) {
                const uint2 pw0 = w0_ptr[g];
                const uint2 pw1 = w1_ptr[g];
                const uint  sc0 = (uint)s0_ptr[g];
                const uint  sc1 = (uint)s1_ptr[g];
                const float8 xa = mgf_unpack_bf16_8(x_ptr[g * 2]);
                float d0 = mgf_e2m1_dot8(pw0.x, xa);
                float d1 = mgf_e2m1_dot8(pw1.x, xa);
                const float8 xb = mgf_unpack_bf16_8(x_ptr[g * 2 + 1]);
                d0 += mgf_e2m1_dot8(pw0.y, xb);
                d1 += mgf_e2m1_dot8(pw1.y, xb);
                acc0 = fma(d0, mgf_e4m3_scale(sc0), acc0);
                acc1 = fma(d1, mgf_e4m3_scale(sc1), acc1);
            }
        }
        const float r0 = sub_group_reduce_add(acc0) * s_global_scaled;
        const float r1 = sub_group_reduce_add(acc1) * s_global_scaled;
        if (lane == 0) {
            if (w0_ok) Logits[v0] = mgf_softcap(r0, out_mult, softcap);
            if (w1_ok) Logits[v1] = mgf_softcap(r1, out_mult, softcap);
        }
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int rem = min(4, M - m0);
        __global const uint4* x0 = (__global const uint4*)(X + (long)(m0 + 0) * (long)K);
        __global const uint4* x1 = (rem > 1) ? (__global const uint4*)(X + (long)(m0 + 1) * (long)K) : x0;
        __global const uint4* x2 = (rem > 2) ? (__global const uint4*)(X + (long)(m0 + 2) * (long)K) : x0;
        __global const uint4* x3 = (rem > 3) ? (__global const uint4*)(X + (long)(m0 + 3) * (long)K) : x0;

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        for (int g = lane; g < K16; g += 16) {
            const uint2 pw0 = w0_ptr[g];
            const uint2 pw1 = w1_ptr[g];
            const float sc0 = mgf_e4m3_scale((uint)s0_ptr[g]);
            const float sc1 = mgf_e4m3_scale((uint)s1_ptr[g]);
            {
                const float8 xa = mgf_unpack_bf16_8(x0[g * 2]);
                const float8 xb = mgf_unpack_bf16_8(x0[g * 2 + 1]);
                a00 = fma(mgf_e2m1_dot8(pw0.x, xa) + mgf_e2m1_dot8(pw0.y, xb), sc0, a00);
                a10 = fma(mgf_e2m1_dot8(pw1.x, xa) + mgf_e2m1_dot8(pw1.y, xb), sc1, a10);
            }
            if (rem > 1) {
                const float8 xa = mgf_unpack_bf16_8(x1[g * 2]);
                const float8 xb = mgf_unpack_bf16_8(x1[g * 2 + 1]);
                a01 = fma(mgf_e2m1_dot8(pw0.x, xa) + mgf_e2m1_dot8(pw0.y, xb), sc0, a01);
                a11 = fma(mgf_e2m1_dot8(pw1.x, xa) + mgf_e2m1_dot8(pw1.y, xb), sc1, a11);
            }
            if (rem > 2) {
                const float8 xa = mgf_unpack_bf16_8(x2[g * 2]);
                const float8 xb = mgf_unpack_bf16_8(x2[g * 2 + 1]);
                a02 = fma(mgf_e2m1_dot8(pw0.x, xa) + mgf_e2m1_dot8(pw0.y, xb), sc0, a02);
                a12 = fma(mgf_e2m1_dot8(pw1.x, xa) + mgf_e2m1_dot8(pw1.y, xb), sc1, a12);
            }
            if (rem > 3) {
                const float8 xa = mgf_unpack_bf16_8(x3[g * 2]);
                const float8 xb = mgf_unpack_bf16_8(x3[g * 2 + 1]);
                a03 = fma(mgf_e2m1_dot8(pw0.x, xa) + mgf_e2m1_dot8(pw0.y, xb), sc0, a03);
                a13 = fma(mgf_e2m1_dot8(pw1.x, xa) + mgf_e2m1_dot8(pw1.y, xb), sc1, a13);
            }
        }
        const float r00 = sub_group_reduce_add(a00) * s_global_scaled;
        const float r10 = sub_group_reduce_add(a10) * s_global_scaled;
        const float r01 = (rem > 1) ? sub_group_reduce_add(a01) * s_global_scaled : 0.0f;
        const float r11 = (rem > 1) ? sub_group_reduce_add(a11) * s_global_scaled : 0.0f;
        const float r02 = (rem > 2) ? sub_group_reduce_add(a02) * s_global_scaled : 0.0f;
        const float r12 = (rem > 2) ? sub_group_reduce_add(a12) * s_global_scaled : 0.0f;
        const float r03 = (rem > 3) ? sub_group_reduce_add(a03) * s_global_scaled : 0.0f;
        const float r13 = (rem > 3) ? sub_group_reduce_add(a13) * s_global_scaled : 0.0f;
        if (lane == 0) {
            if (w0_ok) {
                Logits[(long)(m0 + 0) * (long)V_local + (long)v0] = mgf_softcap(r00, out_mult, softcap);
                if (rem > 1) Logits[(long)(m0 + 1) * (long)V_local + (long)v0] = mgf_softcap(r01, out_mult, softcap);
                if (rem > 2) Logits[(long)(m0 + 2) * (long)V_local + (long)v0] = mgf_softcap(r02, out_mult, softcap);
                if (rem > 3) Logits[(long)(m0 + 3) * (long)V_local + (long)v0] = mgf_softcap(r03, out_mult, softcap);
            }
            if (w1_ok) {
                Logits[(long)(m0 + 0) * (long)V_local + (long)v1] = mgf_softcap(r10, out_mult, softcap);
                if (rem > 1) Logits[(long)(m0 + 1) * (long)V_local + (long)v1] = mgf_softcap(r11, out_mult, softcap);
                if (rem > 2) Logits[(long)(m0 + 2) * (long)V_local + (long)v1] = mgf_softcap(r12, out_mult, softcap);
                if (rem > 3) Logits[(long)(m0 + 3) * (long)V_local + (long)v1] = mgf_softcap(r13, out_mult, softcap);
            }
        }
    }
}

// ============================================================================
// 10. 2-Row/SG Mode-C 0x3600 Dense 2D GEMV -> BF16 (128-GRF, 0-spill)
// Matches frank/mode_c.py bit-for-bit (n16 in {40..56} step 2, 0 SLM LUTs).
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1) (8 SGs x 2 rows = 16 rows/WG)
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_mc_gemv_2r_bf16(
    __global const ushort* restrict X,
    __global const uchar*  restrict W,
    __global const half*   restrict S,
    __global ushort*       restrict Y,
    const int M, const int K, const int N,
    const int n16, const int slab_stride
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = ((int)get_group_id(0) * 8 + sg) * 2;
    if (n0 >= N) return;
    const int n1      = n0 + 1;
    const bool has_n1 = (n1 < N);
    const int n1_s    = has_n1 ? n1 : n0;

    const int n_blk8 = K >> 3;
    const int n8     = n16 >> 1;
    const long r0_w0 = (long)n0   * (long)n_blk8;
    const long r1_w0 = (long)n1_s * (long)n_blk8;
    const float sc0  = convert_float(S[n0])   * (1.0f / 127.0f);
    const float sc1  = convert_float(S[n1_s]) * (1.0f / 127.0f);

    if (M == 1) {
        __global const uint4* x_ptr = (__global const uint4*)X;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = lane; b < n_blk8; b += 16) {
            const uint w0 = mgf_mc_read_word(W, (r0_w0 + (long)b) * (long)n8, n8, slab_stride);
            const uint w1 = mgf_mc_read_word(W, (r1_w0 + (long)b) * (long)n8, n8, slab_stride);
            const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
            acc0 += mgf_mc_dot8(w0, n8, xv);
            acc1 += mgf_mc_dot8(w1, n8, xv);
        }
        const float v0 = sub_group_reduce_add(acc0) * sc0;
        const float v1 = sub_group_reduce_add(acc1) * sc1;
        if (lane == 0) {
            Y[n0] = mgf_f32_to_bf16(v0);
            if (has_n1) Y[n1] = mgf_f32_to_bf16(v1);
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        __global const uint4* x_ptr = (__global const uint4*)(X + (long)m * (long)K);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = lane; b < n_blk8; b += 16) {
            const uint w0 = mgf_mc_read_word(W, (r0_w0 + (long)b) * (long)n8, n8, slab_stride);
            const uint w1 = mgf_mc_read_word(W, (r1_w0 + (long)b) * (long)n8, n8, slab_stride);
            const float8 xv = mgf_unpack_bf16_8(x_ptr[b]);
            acc0 += mgf_mc_dot8(w0, n8, xv);
            acc1 += mgf_mc_dot8(w1, n8, xv);
        }
        const float v0 = sub_group_reduce_add(acc0) * sc0;
        const float v1 = sub_group_reduce_add(acc1) * sc1;
        if (lane == 0) {
            const long row_o = (long)m * (long)N;
            Y[row_o + n0] = mgf_f32_to_bf16(v0);
            if (has_n1) Y[row_o + n1] = mgf_f32_to_bf16(v1);
        }
    }
}

// ============================================================================
// 11. L2-Strip Dequant-Once Mode-C 0x3600 -> VNNI BF16 (128-GRF, 0-spill)
// Matches exact W_strip[n_cnt/16][K/16][8][16] layout of mg_nvfp4_strip_dequant_bf16!
// Grid: (ceil(n_cnt / 64), K / 128, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_mc_strip_dequant_bf16(
    __global const uchar* restrict W,
    __global const half*  restrict S,
    __global uint*        restrict W_strip,
    const int n_begin, const int n_cnt, const int K,
    const int n16, const int slab_stride
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt     = (int)get_group_id(0) * 4 + sg;
    const int nt_tot = n_cnt >> 4;
    if (nt >= nt_tot) return;

    const int G      = K >> 7;
    const int kb_tot = K >> 4;
    const int n_blk8 = K >> 3;
    const int n8     = n16 >> 1;
    const int n0     = n_begin + nt * 16;
    const int blk_l  = lane >> 1;
    const int p0     = (lane & 1) << 2;
    const int g_step = (int)get_num_groups(1);
    const float sc_lane = convert_float(S[n0 + lane]) * (1.0f / 127.0f);

    __global uint* wt = W_strip + (long)nt * (long)kb_tot * 128L;
    __local uint s_T[4][8][8][17];

    for (int g = (int)get_group_id(1); g < G; g += g_step) {
        const long ku = ((long)g << 4) + (long)lane;
        #pragma unroll 1
        for (int r = 0; r < 16; ++r) {
            const long w_idx = (long)(n0 + r) * (long)n_blk8 + ku;
            const uint word  = mgf_mc_read_word(W, w_idx * (long)n8, n8, slab_stride);
            const float sc   = sub_group_broadcast(sc_lane, (uint)r);
            const float8 wf  = mgf_mc_unpack8_f32(word, n8) * sc;
            const uint4 q    = as_uint4(intel_convert_bfloat168_as_ushort8(wf));
            s_T[sg][blk_l][p0 + 0][r] = q.x;
            s_T[sg][blk_l][p0 + 1][r] = q.y;
            s_T[sg][blk_l][p0 + 2][r] = q.z;
            s_T[sg][blk_l][p0 + 3][r] = q.w;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        const int kb_base = g << 3;
        #pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            __global uint* dst = wt + (long)(kb_base + b) * 128L;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                dst[p * 16 + lane] = s_T[sg][b][p][lane];
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ============================================================================
// 12. Native FRK1 NVFP4 Embed Gather (+ Optional Weightless RMSNorm) -> BF16 (128-GRF, 0-spill)
// Reads [V, D/2] U8 packed E2M1 + [V, D/16] E4M3 microscales * s_global * 2^22 -> BF16 [M, D].
// Grid: (M, 1, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_nvfp4_embed_bf16(
    __global const uint2*  restrict W,
    __global const uchar*  restrict S,
    const float                     s_global,
    __global const int*    restrict ids,
    __global ushort*       restrict out,
    const int M, const int D, const int apply_norm, const float eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid = (int)get_local_id(0);
    const int id  = ids[m];
    __global ushort* dst = out + (long)m * (long)D;

    if (id < 0) {
        for (int d = tid; d < D; d += 256) dst[d] = (ushort)0;
        return;
    }

    const int n_grp = D >> 4;
    __global const uint2* wrow = W + (long)id * (long)n_grp;
    __global const uchar* srow = S + (long)id * (long)n_grp;
    __global uint4* dv         = (__global uint4*)dst;
    const float s_scaled       = s_global * 4194304.0f;

    if (!apply_norm) {
        for (int g = tid; g < n_grp; g += 256) {
            const uint2 pw    = wrow[g];
            const float eff_s = mgf_e4m3_scale((uint)srow[g]) * s_scaled;
            const float8 lo   = convert_float8(xe2_e2m1_u32_to_h8(pw.x)) * eff_s;
            const float8 hi   = convert_float8(xe2_e2m1_u32_to_h8(pw.y)) * eff_s;
            dv[2 * g]     = as_uint4(intel_convert_bfloat168_as_ushort8(lo));
            dv[2 * g + 1] = as_uint4(intel_convert_bfloat168_as_ushort8(hi));
        }
        return;
    }

    float sum2 = 0.0f;
    for (int g = tid; g < n_grp; g += 256) {
        const uint2 pw    = wrow[g];
        const float eff_s = mgf_e4m3_scale((uint)srow[g]) * s_scaled;
        const float8 lo   = convert_float8(xe2_e2m1_u32_to_h8(pw.x)) * eff_s;
        const float8 hi   = convert_float8(xe2_e2m1_u32_to_h8(pw.y)) * eff_s;
        sum2 = fma(lo.s0, lo.s0, fma(lo.s1, lo.s1, fma(lo.s2, lo.s2, fma(lo.s3, lo.s3,
               fma(lo.s4, lo.s4, fma(lo.s5, lo.s5, fma(lo.s6, lo.s6, fma(lo.s7, lo.s7, sum2))))))));
        sum2 = fma(hi.s0, hi.s0, fma(hi.s1, hi.s1, fma(hi.s2, hi.s2, fma(hi.s3, hi.s3,
               fma(hi.s4, hi.s4, fma(hi.s5, hi.s5, fma(hi.s6, hi.s6, fma(hi.s7, hi.s7, sum2))))))));
    }

    __local float sg_red[16];
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_scaled = sg_red[0] * s_scaled;

    for (int g = tid; g < n_grp; g += 256) {
        const uint2 pw    = wrow[g];
        const float eff_s = mgf_e4m3_scale((uint)srow[g]) * inv_scaled;
        const float8 lo   = convert_float8(xe2_e2m1_u32_to_h8(pw.x)) * eff_s;
        const float8 hi   = convert_float8(xe2_e2m1_u32_to_h8(pw.y)) * eff_s;
        dv[2 * g]     = as_uint4(intel_convert_bfloat168_as_ushort8(lo));
        dv[2 * g + 1] = as_uint4(intel_convert_bfloat168_as_ushort8(hi));
    }
}

// ============================================================================
// 13. Native FRK1 Mode-C 0x3600 Embed Gather (+ Optional Weightless RMSNorm) -> BF16 (128-GRF, 0-spill)
// Reads Mode-C packed slab [V, D/8 * n8 bits] + FP16 row_scales [V] -> BF16 [M, D].
// Grid: (M, 1, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_mode_c_embed_bf16(
    __global const uchar* restrict W,
    __global const half*  restrict S,
    __global const int*   restrict ids,
    __global ushort*      restrict out,
    const int M, const int D, const int n16, const int slab_stride,
    const int apply_norm, const float eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid = (int)get_local_id(0);
    const int id  = ids[m];
    __global ushort* dst = out + (long)m * (long)D;

    if (id < 0) {
        for (int d = tid; d < D; d += 256) dst[d] = (ushort)0;
        return;
    }

    const int n_blk8 = D >> 3;
    const int n8     = n16 >> 1;
    const long r_w0  = (long)id * (long)n_blk8;
    const float sc   = convert_float(S[id]) * (1.0f / 127.0f);
    __global uint4* dv = (__global uint4*)dst;

    if (!apply_norm) {
        for (int b = tid; b < n_blk8; b += 256) {
            const uint w   = mgf_mc_read_word(W, (r_w0 + (long)b) * (long)n8, n8, slab_stride);
            const float8 f = mgf_mc_unpack8_f32(w, n8) * sc;
            dv[b] = as_uint4(intel_convert_bfloat168_as_ushort8(f));
        }
        return;
    }

    float sum2 = 0.0f;
    for (int b = tid; b < n_blk8; b += 256) {
        const uint w   = mgf_mc_read_word(W, (r_w0 + (long)b) * (long)n8, n8, slab_stride);
        const float8 f = mgf_mc_unpack8_f32(w, n8) * sc;
        sum2 += dot(f.lo, f.lo) + dot(f.hi, f.hi);
    }

    __local float sg_red[16];
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc_norm = sc * sg_red[0];

    for (int b = tid; b < n_blk8; b += 256) {
        const uint w   = mgf_mc_read_word(W, (r_w0 + (long)b) * (long)n8, n8, slab_stride);
        const float8 f = mgf_mc_unpack8_f32(w, n8) * sc_norm;
        dv[b] = as_uint4(intel_convert_bfloat168_as_ushort8(f));
    }
}

#ifndef MG_FRK1_DECODE128_ONLY

inline int8 mgf_fp8_b16_bf16(uint4 w) {
    const ushort8 lo = intel_convert_bfloat168_as_ushort8(convert_float8(xe2_e4m3_u32x2_to_h8(w.s0, w.s1)));
    const ushort8 hi = intel_convert_bfloat168_as_ushort8(convert_float8(xe2_e4m3_u32x2_to_h8(w.s2, w.s3)));
    return as_int8((ushort16)(lo, hi));
}

inline int8 mgf_nvfp4_b16_bf16(uint2 w, float blk_sc) {
    const ushort8 lo = intel_convert_bfloat168_as_ushort8(convert_float8(xe2_e2m1_u32_to_h8(w.x)) * blk_sc);
    const ushort8 hi = intel_convert_bfloat168_as_ushort8(convert_float8(xe2_e2m1_u32_to_h8(w.y)) * blk_sc);
    return as_int8((ushort16)(lo, hi));
}

// ============================================================================
// 10. Direct Register-Unpack M<=64 FP8-Row BF16 XMX GEMM (256-GRF, 0-spill)
// K % 32 == 0, N % 16 == 0. Multiplies per-row scale * 256 ONCE at epilogue!
// Grid: (ceil(N / 64), ceil(M / 16), 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_fp8_xmx_m16_bf16(
    __global const ushort* restrict A,
    __global const uchar*  restrict W,
    __global const float*  restrict S,
    __global ushort*       restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col     = n0 + lane;
    const int wcol    = min(col, N - 1);
    const int a_pitch = K * 2;
    __global const uchar* wrow = W + (long)wcol * (long)K;

    const bool has_m1 = (rm0 + 8 < M);
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
        const uint8 wq = vload8(0, (__global const uint*)(wrow + (long)k0));
        short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A, a_pitch, M, a_pitch, (int2)(k0, rm0), ab);
            a00 = as_short8(vload8(0, &ab[0]));
            a01 = as_short8(vload8(0, &ab[8]));
        }
        if (has_m1) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A, a_pitch, M, a_pitch, (int2)(k0, rm0 + 8), ab);
            a10 = as_short8(vload8(0, &ab[0]));
            a11 = as_short8(vload8(0, &ab[8]));
        }
        const int8 b0 = mgf_fp8_b16_bf16(wq.lo);
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, f0);
        if (has_m1) f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, f1);
        const int8 b1 = mgf_fp8_b16_bf16(wq.hi);
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, f0);
        if (has_m1) f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, f1);
    }

    if (col < N) {
        const float sc = S[col] * 256.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(long)(rm0 + r)     * (long)N + (long)col] = mgf_f32_to_bf16(f0[r] * sc);
            if (rm0 + 8 + r < M) C[(long)(rm0 + 8 + r) * (long)N + (long)col] = mgf_f32_to_bf16(f1[r] * sc);
        }
    }
}

// ============================================================================
// 11. Direct Register-Unpack M<=64 NVFP4 BF16 XMX GEMM (256-GRF, 0-spill)
// K % 32 == 0, N % 16 == 0. Keeps B in safe BF16 range (|B| <= 10.5), scales by s_global*256 at epilogue!
// Grid: (ceil(N / 64), ceil(M / 16), 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mg_frk1_nvfp4_xmx_m16_bf16(
    __global const ushort* restrict A,
    __global const uchar*  restrict Wp,
    __global const uchar*  restrict Wsc,
    const float                     s_global,
    __global ushort*       restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col     = n0 + lane;
    const int wcol    = min(col, N - 1);
    const int K2      = K >> 1;
    const int K16     = K >> 4;
    const int a_pitch = K * 2;
    const float sg256 = s_global * 256.0f;
    __global const uchar* wrow = Wp  + (long)wcol * (long)K2;
    __global const uchar* srow = Wsc + (long)wcol * (long)K16;

    const bool has_m1 = (rm0 + 8 < M);
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
        const uint4 wq = *(const __global uint4*)(wrow + ((long)k0 >> 1));
        const uint  sp = (uint)(*(const __global ushort*)(srow + (k0 >> 4)));
        short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A, a_pitch, M, a_pitch, (int2)(k0, rm0), ab);
            a00 = as_short8(vload8(0, &ab[0]));
            a01 = as_short8(vload8(0, &ab[8]));
        }
        if (has_m1) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A, a_pitch, M, a_pitch, (int2)(k0, rm0 + 8), ab);
            a10 = as_short8(vload8(0, &ab[0]));
            a11 = as_short8(vload8(0, &ab[8]));
        }
        const int8 b0 = mgf_nvfp4_b16_bf16(wq.lo, mgf_e4m3_scale(sp & 0xFFu) * 16384.0f);
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, f0);
        if (has_m1) f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, f1);
        const int8 b1 = mgf_nvfp4_b16_bf16(wq.hi, mgf_e4m3_scale(sp >> 8) * 16384.0f);
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, f0);
        if (has_m1) f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, f1);
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(long)(rm0 + r)     * (long)N + (long)col] = mgf_f32_to_bf16(f0[r] * sg256);
            if (rm0 + 8 + r < M) C[(long)(rm0 + 8 + r) * (long)N + (long)col] = mgf_f32_to_bf16(f1[r] * sg256);
        }
    }
}

#endif
