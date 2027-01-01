// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Native Intel Xe2 (bmg_g21 / bmg_g31) OpenCL kernels for Frank (FRK1) Qwen4 MoE:
//   - 128-GRF decode (qwen4_frk1_nvfp4_decode128, -DQWEN4_FRK1_DECODE128_ONLY, 11 kernels):
//       * q4_frk1_nvfp4_w13_swiglu       (NVFP4 gate+up + SiLU*up)
//       * q4_frk1_nvfp4_w2_reduce_sh     (fused NVFP4 W2 + top-k weighted sum + shared residual)
//       * q4_frk1_nvfp4_w2               (standalone NVFP4 W2 fallback)
//       * q4_frk1_fp8_w13_swiglu         (FP8-row gate+up + SiLU*up, Layer 0 protected experts)
//       * q4_frk1_fp8_w2_reduce_sh       (fused FP8-row W2 + top-k weighted sum + shared residual)
//       * q4_frk1_fp8_w2                 (standalone FP8-row W2 fallback)
//       * q4_frk1_mc_w13_swiglu          (Mode-C 0x3600 gate+up + SiLU*up, compact/ cold MoE)
//       * q4_frk1_mc_w2_reduce_sh        (fused Mode-C 0x3600 W2 + top-k weighted sum + shared residual)
//       * q4_frk1_mc_w2                  (standalone Mode-C 0x3600 W2 fallback)
//       * ink2_frk1_mc_w13_swiglu        (Inkling-2-Mini Mode-C 0x3600 W13 + swiglu_softcap)
//       * q4_frk1_gather_x               (sorted-bucket gather: BF16 K-perm for NVFP4 or natural BF16 for FP8/Mode-C)
//   - 256-GRF XMX DPAS prefill (qwen4_frk1_nvfp4, 19 kernels total, 0-spill gated):
//       * q4_frk1_nvfp4_w13_xmx          (32x32 BF16 DPAS bucketed NVFP4 W13 + SiLU*up)
//       * q4_frk1_nvfp4_w2_xmx           (32x32 BF16 DPAS bucketed NVFP4 W2 -> sorted BF16)
//       * q4_frk1_fp8_w13_xmx            (32x32 BF16 DPAS bucketed FP8-row W13 + SiLU*up)
//       * q4_frk1_fp8_w2_xmx             (32x32 BF16 DPAS bucketed FP8-row W2 -> sorted BF16)
//       * q4_frk1_mc_w13_xmx             (32x32 BF16 DPAS bucketed Mode-C 0x3600 W13 + SiLU*up)
//       * q4_frk1_mc_w2_xmx              (32x32 BF16 DPAS bucketed Mode-C 0x3600 W2 -> sorted BF16)
//       * ink2_frk1_mc_w13_xmx           (32x32 BF16 DPAS bucketed Inkling-2-Mini Mode-C W13 + swiglu_softcap)
//       * ink2_frk1_mc_w2_xmx            (32x32 BF16 DPAS bucketed Inkling-2-Mini Mode-C W2 -> route scatter)

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "xe2_common.h"
#include "dg2_block_io.h"
#include "dg2_dpas.h"

inline ushort frk_f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}

inline float frk_bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}

inline float frk_e4m3_scale(uint code) {
    // Returns scale * 2^-8 (exact bit-rebias to fp16 -> float, matches inkling2_ops.cl)
    ushort bits = (ushort)(((code & 0x7Fu) << 7) | ((code & 0x80u) << 8));
    return convert_float(as_half(bits));
}

inline uint4 frk_e2m1_pairs(uint x) {
    return (uint4)(((x << 9) & 0x0E000E00u) | ((x << 12) & 0x80008000u),
                   ((x << 5) & 0x0E000E00u) | ((x << 8) & 0x80008000u),
                   ((x << 1) & 0x0E000E00u) | ((x << 4) & 0x80008000u),
                   ((x >> 3) & 0x0E000E00u) | ( x       & 0x80008000u));
}

// Low-register 8-weight NVFP4 dot product (keeps 128-GRF decode strictly 0-spill).
inline float frk_e2m1_dot8(uint pk, float8 x) {
    uint4 p = frk_e2m1_pairs(pk);
    float2 w0 = convert_float2(as_half2(p.x));
    float2 w1 = convert_float2(as_half2(p.y));
    float2 w2 = convert_float2(as_half2(p.z));
    float2 w3 = convert_float2(as_half2(p.w));
    float d0 = w0.x * x.s0, d1 = w0.y * x.s4;
    d0 = fma(w1.x, x.s1, d0); d1 = fma(w1.y, x.s5, d1);
    d0 = fma(w2.x, x.s2, d0); d1 = fma(w2.y, x.s6, d1);
    d0 = fma(w3.x, x.s3, d0); d1 = fma(w3.y, x.s7, d1);
    return d0 + d1;
}

inline float8 frk_unpack_bf16_8(uint4 v) {
    uint8 u = (uint8)(
        (v.x & 0xFFFFu) << 16, v.x & 0xFFFF0000u,
        (v.y & 0xFFFFu) << 16, v.y & 0xFFFF0000u,
        (v.z & 0xFFFFu) << 16, v.z & 0xFFFF0000u,
        (v.w & 0xFFFFu) << 16, v.w & 0xFFFF0000u);
    return as_float8(u);
}

inline float frk_dot8(float8 a, float8 b) {
    float d0 = a.s0 * b.s0, d1 = a.s1 * b.s1;
    d0 = fma(a.s2, b.s2, d0); d1 = fma(a.s3, b.s3, d1);
    d0 = fma(a.s4, b.s4, d0); d1 = fma(a.s5, b.s5, d1);
    d0 = fma(a.s6, b.s6, d0); d1 = fma(a.s7, b.s7, d1);
    return d0 + d1;
}

inline float frk_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline int frk_nv_kperm(int j) {
    return (j & ~7) | ((j & 3) << 1) | ((j >> 2) & 1);
}

// ============================================================================
// Mode-C 0x3600 (n16 in {40..56} step 2, n8 = n16/2 in [20..28]) zero-SLM helpers
// Matches frank/mode_c.py bit-for-bit: f(u) = rint(u * (54 + 73 * u^2)) in [-127, 127].
// ============================================================================
inline float frk_mc_horner(uint code, float inv_rm1) {
    const float u = fma((float)code, 2.0f * inv_rm1, -1.0f);
    return rint(u * fma(73.0f, u * u, 54.0f));
}

inline uint frk_mc_read_word(__global const uchar* slab, long bit_pos, int n8, int slab_stride) {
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

inline float frk_mc_dot8_n24(uint w, float8 x) {
    const float inv = 1.0f / 7.0f;
    float d0 = frk_mc_horner((w      ) & 7u, inv) * x.s0;
    float d1 = frk_mc_horner((w >>  3) & 7u, inv) * x.s1;
    d0 = fma(frk_mc_horner((w >>  6) & 7u, inv), x.s2, d0);
    d1 = fma(frk_mc_horner((w >>  9) & 7u, inv), x.s3, d1);
    d0 = fma(frk_mc_horner((w >> 12) & 7u, inv), x.s4, d0);
    d1 = fma(frk_mc_horner((w >> 15) & 7u, inv), x.s5, d1);
    d0 = fma(frk_mc_horner((w >> 18) & 7u, inv), x.s6, d0);
    d1 = fma(frk_mc_horner((w >> 21) & 7u, inv), x.s7, d1);
    return d0 + d1;
}

inline float frk_mc_dot8_n22(uint w, float8 x) {
    const float inv7 = 1.0f / 6.0f;
    const float inv6 = 1.0f / 5.0f;
    uint q;
    q = w / 7u; float d0 = frk_mc_horner(w - q * 7u, inv7) * x.s0; w = q;
    q = w / 7u; float d1 = frk_mc_horner(w - q * 7u, inv7) * x.s1; w = q;
    q = w / 7u; d0 = fma(frk_mc_horner(w - q * 7u, inv7), x.s2, d0); w = q;
    q = w / 7u; d1 = fma(frk_mc_horner(w - q * 7u, inv7), x.s3, d1); w = q;
    q = w / 7u; d0 = fma(frk_mc_horner(w - q * 7u, inv7), x.s4, d0); w = q;
    q = w / 6u; d1 = fma(frk_mc_horner(w - q * 6u, inv6), x.s5, d1); w = q;
    q = w / 6u; d0 = fma(frk_mc_horner(w - q * 6u, inv6), x.s6, d0); w = q;
    d1 = fma(frk_mc_horner(w % 6u, inv6), x.s7, d1);
    return d0 + d1;
}

inline void frk_mc_params(int n8, uint* r_hi, uint* r_lo, int* k_hi) {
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

inline float frk_mc_dot8_gen(uint w, int n8, float8 x) {
    if (n8 == 24) return frk_mc_dot8_n24(w, x);
    if (n8 == 22) return frk_mc_dot8_n22(w, x);
    uint r_hi, r_lo; int k_hi;
    frk_mc_params(n8, &r_hi, &r_lo, &k_hi);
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
        if ((i & 1) == 0) d0 = fma(frk_mc_horner(c, inv), xv[i], d0);
        else              d1 = fma(frk_mc_horner(c, inv), xv[i], d1);
    }
    return d0 + d1;
}

// ============================================================================
// 1. NVFP4 MoE W13 (stacked [gate (0..I-1); up (I..2I-1)]) + SiLU*up (128-GRF)
// Grid: (ceil(I / rows_per_wg), M * top_k, 1), local = (rows_per_wg * 16, 1, 1)
// s_global_scaled = s_global * 4194304.0f (2^22)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_nvfp4_w13_swiglu(
    __global const ushort* restrict X,
    __global const int*    restrict ids,
    __global const uchar*  restrict W13,
    __global const uchar*  restrict S13,
    const float                     s_global_scaled,
    __global ushort*       restrict Act,
    const int                       inter_size,
    const int                       K,
    const int                       top_k
) {
    const int wg_j  = (int)get_group_id(0);
    const int route = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int j     = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= inter_size) return;

    const int expert = ids[route];
    const int tok    = (top_k == 8) ? (route >> 3) : (route / top_k);
    const long n_rows = (long)inter_size * 2L;
    const long g_row  = (long)expert * n_rows + (long)j;
    const long u_row  = g_row + (long)inter_size;
    const long half_k = (long)(K >> 1);
    const int  n_grp  = K >> 4;

    __global const uint2* wg_ptr = (__global const uint2*)(W13 + g_row * half_k);
    __global const uint2* wu_ptr = (__global const uint2*)(W13 + u_row * half_k);
    __global const uchar* sg_ptr = S13 + g_row * (long)n_grp;
    __global const uchar* su_ptr = S13 + u_row * (long)n_grp;
    __global const uint4* x_ptr  = (__global const uint4*)(X + (long)tok * (long)K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((n_grp & 15) == 0) {
        #pragma unroll 2
        for (int g0 = 0; g0 < n_grp; g0 += 16) {
            const int g = g0 + lane;
            const uint2 pg = wg_ptr[g];
            const uint2 pu = wu_ptr[g];
            const uint scg = (uint)sg_ptr[g];
            const uint scu = (uint)su_ptr[g];
            const float8 xa = frk_unpack_bf16_8(x_ptr[g * 2]);
            float dg = frk_e2m1_dot8(pg.x, xa);
            float du = frk_e2m1_dot8(pu.x, xa);
            const float8 xb = frk_unpack_bf16_8(x_ptr[g * 2 + 1]);
            dg += frk_e2m1_dot8(pg.y, xb);
            du += frk_e2m1_dot8(pu.y, xb);
            acc_g = fma(dg, frk_e4m3_scale(scg), acc_g);
            acc_u = fma(du, frk_e4m3_scale(scu), acc_u);
        }
    } else {
        for (int g0 = 0; g0 < n_grp; g0 += 16) {
            const int g = g0 + lane;
            if (g < n_grp) {
                const uint2 pg = wg_ptr[g];
                const uint2 pu = wu_ptr[g];
                const uint scg = (uint)sg_ptr[g];
                const uint scu = (uint)su_ptr[g];
                const float8 xa = frk_unpack_bf16_8(x_ptr[g * 2]);
                float dg = frk_e2m1_dot8(pg.x, xa);
                float du = frk_e2m1_dot8(pu.x, xa);
                const float8 xb = frk_unpack_bf16_8(x_ptr[g * 2 + 1]);
                dg += frk_e2m1_dot8(pg.y, xb);
                du += frk_e2m1_dot8(pu.y, xb);
                acc_g = fma(dg, frk_e4m3_scale(scg), acc_g);
                acc_u = fma(du, frk_e4m3_scale(scu), acc_u);
            }
        }
    }

    const float gv = sub_group_reduce_add(acc_g) * s_global_scaled;
    const float uv = sub_group_reduce_add(acc_u) * s_global_scaled;
    if (lane == 0) {
        Act[(long)route * (long)inter_size + (long)j] = frk_f32_to_bf16(frk_silu(gv) * uv);
    }
}

// ============================================================================
// 2. Fused NVFP4 MoE W2 + Top-K Weighted Sum + Shared Expert Residual (128-GRF)
// Eliminates d_exp_out_ HBM write+read and the separate k_moe_red_sh_ launch!
// ShGate[m] already has sigmoid applied (matches qwen4_moe_reduce_add_shared_bf16).
// Grid: (ceil(H / rows_per_wg), M, 1), local = (rows_per_wg * 16, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_nvfp4_w2_reduce_sh(
    __global const ushort* restrict Act,        // [M * top_k, inter_size] BF16
    __global const int*    restrict ids,        // [M * top_k]
    __global const float*  restrict topk_w,     // [M * top_k]
    __global const uchar*  restrict W2,         // [E, H, inter_size / 2]
    __global const uchar*  restrict S2,         // [E, H, inter_size / 16]
    const float                     s_global_scaled,
    __global const ushort* restrict ShOut,      // [M, H] BF16
    __global const float*  restrict ShGate,     // [M] FP32 (post-sigmoid)
    __global ushort*       restrict Out,        // [M, H] BF16
    const int                       H,
    const int                       inter_size,
    const int                       top_k
) {
    const int wg_j = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int j    = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= H) return;

    const long half_k   = (long)(inter_size >> 1);
    const int  n_grp    = inter_size >> 4;
    const long r_base   = (long)m * (long)top_k;
    float total = 0.0f;

    if (n_grp == 32) {
        // Fast unrolled path for Qwen4 I_moe=512 (32 groups = 2 exact 16-lane steps per expert)
        for (int k = 0; k < top_k; ++k) {
            const long route  = r_base + (long)k;
            const int  expert = ids[route];
            const float wk    = topk_w[route];
            const long row    = (long)expert * (long)H + (long)j;
            __global const uint2* w_ptr = (__global const uint2*)(W2 + row * half_k);
            __global const uchar* s_ptr = S2 + row * 32L;
            __global const uint4* a_ptr = (__global const uint4*)(Act + route * (long)inter_size);

            // Issue both weight + scale bursts before dot products to hide HBM latency
            const uint2 pw0 = w_ptr[lane];
            const uint  sc0 = (uint)s_ptr[lane];
            const uint2 pw1 = w_ptr[16 + lane];
            const uint  sc1 = (uint)s_ptr[16 + lane];

            float d0 = frk_e2m1_dot8(pw0.x, frk_unpack_bf16_8(a_ptr[lane * 2]));
            d0 += frk_e2m1_dot8(pw0.y, frk_unpack_bf16_8(a_ptr[lane * 2 + 1]));
            float acc_e = d0 * frk_e4m3_scale(sc0);

            float d1 = frk_e2m1_dot8(pw1.x, frk_unpack_bf16_8(a_ptr[(16 + lane) * 2]));
            d1 += frk_e2m1_dot8(pw1.y, frk_unpack_bf16_8(a_ptr[(16 + lane) * 2 + 1]));
            acc_e = fma(d1, frk_e4m3_scale(sc1), acc_e);

            // Bit-exact match with standalone q4_frk1_nvfp4_w2 -> BF16 -> qwen4_moe_reduce_add_shared_bf16
            const float ek = frk_bf16_to_f32(frk_f32_to_bf16(sub_group_reduce_add(acc_e) * s_global_scaled));
            if (lane == 0) total = fma(wk, ek, total);
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            const long route  = r_base + (long)k;
            const int  expert = ids[route];
            const float wk    = topk_w[route];
            const long row    = (long)expert * (long)H + (long)j;
            __global const uint2* w_ptr = (__global const uint2*)(W2 + row * half_k);
            __global const uchar* s_ptr = S2 + row * (long)n_grp;
            __global const uint4* a_ptr = (__global const uint4*)(Act + route * (long)inter_size);

            float acc_e = 0.0f;
            for (int g0 = 0; g0 < n_grp; g0 += 16) {
                const int g = g0 + lane;
                if (g < n_grp) {
                    const uint2 pw = w_ptr[g];
                    const uint  sc = (uint)s_ptr[g];
                    float d = frk_e2m1_dot8(pw.x, frk_unpack_bf16_8(a_ptr[g * 2]));
                    d += frk_e2m1_dot8(pw.y, frk_unpack_bf16_8(a_ptr[g * 2 + 1]));
                    acc_e = fma(d, frk_e4m3_scale(sc), acc_e);
                }
            }
            const float ek = frk_bf16_to_f32(frk_f32_to_bf16(sub_group_reduce_add(acc_e) * s_global_scaled));
            if (lane == 0) total = fma(wk, ek, total);
        }
    }

    if (lane == 0) {
        const long out_idx = (long)m * (long)H + (long)j;
        const float sh = frk_bf16_to_f32(ShOut[out_idx]);
        const float sg_w = ShGate[m];
        Out[out_idx] = frk_f32_to_bf16(fma(sg_w, sh, total));
    }
}

// ============================================================================
// 3. Standalone NVFP4 MoE W2 -> [M * top_k, H] BF16 (128-GRF fallback)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_nvfp4_w2(
    __global const ushort* restrict Act,
    __global const int*    restrict ids,
    __global const uchar*  restrict W2,
    __global const uchar*  restrict S2,
    const float                     s_global_scaled,
    __global ushort*       restrict Out,
    const int                       H,
    const int                       inter_size
) {
    const int wg_j  = (int)get_group_id(0);
    const int route = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int j     = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= H) return;

    const int  expert = ids[route];
    const long row    = (long)expert * (long)H + (long)j;
    const long half_k = (long)(inter_size >> 1);
    const int  n_grp  = inter_size >> 4;

    __global const uint2* w_ptr = (__global const uint2*)(W2 + row * half_k);
    __global const uchar* s_ptr = S2 + row * (long)n_grp;
    __global const uint4* a_ptr = (__global const uint4*)(Act + (long)route * (long)inter_size);

    float acc = 0.0f;
    for (int g0 = 0; g0 < n_grp; g0 += 16) {
        const int g = g0 + lane;
        if (g < n_grp) {
            const uint2 pw = w_ptr[g];
            const uint  sc = (uint)s_ptr[g];
            float d = frk_e2m1_dot8(pw.x, frk_unpack_bf16_8(a_ptr[g * 2]));
            d += frk_e2m1_dot8(pw.y, frk_unpack_bf16_8(a_ptr[g * 2 + 1]));
            acc = fma(d, frk_e4m3_scale(sc), acc);
        }
    }

    const float val = sub_group_reduce_add(acc) * s_global_scaled;
    if (lane == 0) {
        Out[(long)route * (long)H + (long)j] = frk_f32_to_bf16(val);
    }
}

// ============================================================================
// 4. FP8-Row MoE W13 (Layer 0 protected experts) + SiLU*up (128-GRF)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_fp8_w13_swiglu(
    __global const ushort* restrict X,
    __global const int*    restrict ids,
    __global const uchar*  restrict W13,
    __global const float*  restrict S13,
    __global ushort*       restrict Act,
    const int                       inter_size,
    const int                       K,
    const int                       top_k
) {
    const int wg_j  = (int)get_group_id(0);
    const int route = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int j     = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= inter_size) return;

    const int expert  = ids[route];
    const int tok     = (top_k == 8) ? (route >> 3) : (route / top_k);
    const long n_rows = (long)inter_size * 2L;
    const long g_row  = (long)expert * n_rows + (long)j;
    const long u_row  = g_row + (long)inter_size;
    const int n_blk8  = K >> 3;

    __global const uint2* wg_ptr = (__global const uint2*)(W13 + g_row * (long)K);
    __global const uint2* wu_ptr = (__global const uint2*)(W13 + u_row * (long)K);
    __global const uint4* x_ptr  = (__global const uint4*)(X + (long)tok * (long)K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if ((n_blk8 & 15) == 0) {
        #pragma unroll 2
        for (int b0 = 0; b0 < n_blk8; b0 += 16) {
            const int b = b0 + lane;
            const uint2 pg = wg_ptr[b];
            const uint2 pu = wu_ptr[b];
            const float8 xv = frk_unpack_bf16_8(x_ptr[b]);
            const float8 wg = convert_float8(xe2_e4m3_u32x2_to_h8(pg.x, pg.y));
            acc_g += frk_dot8(wg, xv);
            const float8 wu = convert_float8(xe2_e4m3_u32x2_to_h8(pu.x, pu.y));
            acc_u += frk_dot8(wu, xv);
        }
    } else {
        for (int b0 = 0; b0 < n_blk8; b0 += 16) {
            const int b = b0 + lane;
            if (b < n_blk8) {
                const uint2 pg = wg_ptr[b];
                const uint2 pu = wu_ptr[b];
                const float8 xv = frk_unpack_bf16_8(x_ptr[b]);
                const float8 wg = convert_float8(xe2_e4m3_u32x2_to_h8(pg.x, pg.y));
                acc_g += frk_dot8(wg, xv);
                const float8 wu = convert_float8(xe2_e4m3_u32x2_to_h8(pu.x, pu.y));
                acc_u += frk_dot8(wu, xv);
            }
        }
    }

    const float gv = sub_group_reduce_add(acc_g) * (S13[g_row] * 256.0f);
    const float uv = sub_group_reduce_add(acc_u) * (S13[u_row] * 256.0f);
    if (lane == 0) {
        Act[(long)route * (long)inter_size + (long)j] = frk_f32_to_bf16(frk_silu(gv) * uv);
    }
}

// ============================================================================
// 5. Fused FP8-Row MoE W2 + Top-K Weighted Sum + Shared Expert Residual (128-GRF)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_fp8_w2_reduce_sh(
    __global const ushort* restrict Act,
    __global const int*    restrict ids,
    __global const float*  restrict topk_w,
    __global const uchar*  restrict W2,
    __global const float*  restrict S2,
    __global const ushort* restrict ShOut,
    __global const float*  restrict ShGate,
    __global ushort*       restrict Out,
    const int                       H,
    const int                       inter_size,
    const int                       top_k
) {
    const int wg_j = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int j    = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= H) return;

    const int n_blk8  = inter_size >> 3;
    const long r_base = (long)m * (long)top_k;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        const long route  = r_base + (long)k;
        const int  expert = ids[route];
        const float wk    = topk_w[route];
        const long row    = (long)expert * (long)H + (long)j;
        __global const uint2* w_ptr = (__global const uint2*)(W2 + row * (long)inter_size);
        __global const uint4* a_ptr = (__global const uint4*)(Act + route * (long)inter_size);
        float acc_e = 0.0f;
        for (int b0 = 0; b0 < n_blk8; b0 += 16) {
            const int b = b0 + lane;
            if (b < n_blk8) {
                const uint2 pw = w_ptr[b];
                const float8 av = frk_unpack_bf16_8(a_ptr[b]);
                const float8 wv = convert_float8(xe2_e4m3_u32x2_to_h8(pw.x, pw.y));
                acc_e += frk_dot8(wv, av);
            }
        }
        const float ek = frk_bf16_to_f32(frk_f32_to_bf16(sub_group_reduce_add(acc_e) * (S2[row] * 256.0f)));
        if (lane == 0) total = fma(wk, ek, total);
    }

    if (lane == 0) {
        const long out_idx = (long)m * (long)H + (long)j;
        const float sh = frk_bf16_to_f32(ShOut[out_idx]);
        const float sg_w = ShGate[m];
        Out[out_idx] = frk_f32_to_bf16(fma(sg_w, sh, total));
    }
}

// ============================================================================
// 6. Standalone FP8-Row MoE W2 fallback (128-GRF)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_fp8_w2(
    __global const ushort* restrict Act,
    __global const int*    restrict ids,
    __global const uchar*  restrict W2,
    __global const float*  restrict S2,
    __global ushort*       restrict Out,
    const int                       H,
    const int                       inter_size
) {
    const int wg_j  = (int)get_group_id(0);
    const int route = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int j     = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= H) return;

    const int expert = ids[route];
    const long row   = (long)expert * (long)H + (long)j;
    const int n_blk8 = inter_size >> 3;

    __global const uint2* w_ptr = (__global const uint2*)(W2 + row * (long)inter_size);
    __global const uint4* a_ptr = (__global const uint4*)(Act + (long)route * (long)inter_size);

    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blk8; b0 += 16) {
        const int b = b0 + lane;
        if (b < n_blk8) {
            const uint2 pw = w_ptr[b];
            const float8 av = frk_unpack_bf16_8(a_ptr[b]);
            const float8 wv = convert_float8(xe2_e4m3_u32x2_to_h8(pw.x, pw.y));
            acc += frk_dot8(wv, av);
        }
    }

    const float val = sub_group_reduce_add(acc) * (S2[row] * 256.0f);
    if (lane == 0) {
        Out[(long)route * (long)H + (long)j] = frk_f32_to_bf16(val);
    }
}

// ============================================================================
// 6b. Mode-C 0x3600 MoE W13 (stacked gate; up) + SiLU*up (128-GRF, 0-spill)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_mc_w13_swiglu(
    __global const ushort* restrict X,
    __global const int*    restrict ids,
    __global const uchar*  restrict W13,
    __global const half*   restrict S13,
    __global ushort*       restrict Act,
    const int                       inter_size,
    const int                       K,
    const int                       top_k,
    const int                       n16,
    const int                       slab_stride
) {
    const int wg_j  = (int)get_group_id(0);
    const int route = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int j     = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= inter_size) return;

    const int expert  = ids[route];
    const int tok     = (top_k == 8) ? (route >> 3) : (route / top_k);
    const int n_blk8  = K >> 3;
    const int n8      = n16 >> 1;
    __global const uchar* slab  = W13 + (long)expert * (long)slab_stride;
    __global const uint4* x_ptr = (__global const uint4*)(X + (long)tok * (long)K);
    const long g_w0 = (long)j * (long)n_blk8;
    const long u_w0 = (long)(j + inter_size) * (long)n_blk8;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b0 = 0; b0 < n_blk8; b0 += 16) {
        const int b = b0 + lane;
        if (b < n_blk8) {
            const uint wg = frk_mc_read_word(slab, (g_w0 + (long)b) * (long)n8, n8, slab_stride);
            const uint wu = frk_mc_read_word(slab, (u_w0 + (long)b) * (long)n8, n8, slab_stride);
            const float8 xv = frk_unpack_bf16_8(x_ptr[b]);
            acc_g += frk_mc_dot8_gen(wg, n8, xv);
            acc_u += frk_mc_dot8_gen(wu, n8, xv);
        }
    }

    const long s_base = (long)expert * (long)(2 * inter_size) + (long)j;
    const float gv = sub_group_reduce_add(acc_g) * (convert_float(S13[s_base]) * (1.0f / 127.0f));
    const float uv = sub_group_reduce_add(acc_u) * (convert_float(S13[s_base + (long)inter_size]) * (1.0f / 127.0f));
    if (lane == 0) {
        Act[(long)route * (long)inter_size + (long)j] = frk_f32_to_bf16(frk_silu(gv) * uv);
    }
}

// ============================================================================
// 6c. Fused Mode-C 0x3600 MoE W2 + Top-K Weighted Sum + Shared Residual (128-GRF)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_mc_w2_reduce_sh(
    __global const ushort* restrict Act,
    __global const int*    restrict ids,
    __global const float*  restrict topk_w,
    __global const uchar*  restrict W2,
    __global const half*   restrict S2,
    __global const ushort* restrict ShOut,
    __global const float*  restrict ShGate,
    __global ushort*       restrict Out,
    const int                       H,
    const int                       inter_size,
    const int                       top_k,
    const int                       n16,
    const int                       slab_stride
) {
    const int wg_j = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int j    = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= H) return;

    const int n_blk8  = inter_size >> 3;
    const int n8      = n16 >> 1;
    const long r_base = (long)m * (long)top_k;
    const long w_row0 = (long)j * (long)n_blk8;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        const long route  = r_base + (long)k;
        const int  expert = ids[route];
        const float wk    = topk_w[route];
        __global const uchar* slab  = W2 + (long)expert * (long)slab_stride;
        __global const uint4* a_ptr = (__global const uint4*)(Act + route * (long)inter_size);
        float acc_e = 0.0f;
        for (int b0 = 0; b0 < n_blk8; b0 += 16) {
            const int b = b0 + lane;
            if (b < n_blk8) {
                const uint ww = frk_mc_read_word(slab, (w_row0 + (long)b) * (long)n8, n8, slab_stride);
                acc_e += frk_mc_dot8_gen(ww, n8, frk_unpack_bf16_8(a_ptr[b]));
            }
        }
        const float sc = convert_float(S2[(long)expert * (long)H + (long)j]) * (1.0f / 127.0f);
        const float ek = frk_bf16_to_f32(frk_f32_to_bf16(sub_group_reduce_add(acc_e) * sc));
        if (lane == 0) total = fma(wk, ek, total);
    }

    if (lane == 0) {
        const long out_idx = (long)m * (long)H + (long)j;
        const float sh = frk_bf16_to_f32(ShOut[out_idx]);
        const float sg_w = ShGate[m];
        Out[out_idx] = frk_f32_to_bf16(fma(sg_w, sh, total));
    }
}

// ============================================================================
// 6d. Standalone Mode-C 0x3600 MoE W2 fallback (128-GRF)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_mc_w2(
    __global const ushort* restrict Act,
    __global const int*    restrict ids,
    __global const uchar*  restrict W2,
    __global const half*   restrict S2,
    __global ushort*       restrict Out,
    const int                       H,
    const int                       inter_size,
    const int                       n16,
    const int                       slab_stride
) {
    const int wg_j  = (int)get_group_id(0);
    const int route = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int j     = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= H) return;

    const int expert = ids[route];
    const int n_blk8 = inter_size >> 3;
    const int n8     = n16 >> 1;
    __global const uchar* slab  = W2 + (long)expert * (long)slab_stride;
    __global const uint4* a_ptr = (__global const uint4*)(Act + (long)route * (long)inter_size);
    const long w_row0 = (long)j * (long)n_blk8;

    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blk8; b0 += 16) {
        const int b = b0 + lane;
        if (b < n_blk8) {
            const uint ww = frk_mc_read_word(slab, (w_row0 + (long)b) * (long)n8, n8, slab_stride);
            acc += frk_mc_dot8_gen(ww, n8, frk_unpack_bf16_8(a_ptr[b]));
        }
    }

    const float sc = convert_float(S2[(long)expert * (long)H + (long)j]) * (1.0f / 127.0f);
    const float val = sub_group_reduce_add(acc) * sc;
    if (lane == 0) {
        Out[(long)route * (long)H + (long)j] = frk_f32_to_bf16(val);
    }
}

inline float ink2_softcap_f32(float x, float cap) {
    return cap * tanh(x / cap);
}

inline float ink2_swiglu_softcap(float gate, float up, float gate_cap, float up_cap) {
    return (ink2_softcap_f32(gate, gate_cap) * (1.0f / (1.0f + exp(-gate)))) * ink2_softcap_f32(up, up_cap);
}

// ============================================================================
// 6e. Inkling-2-Mini Mode-C 0x3600 MoE W13 (interleaved or stacked) + swiglu_softcap (128-GRF)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_frk1_mc_w13_swiglu(
    __global const ushort* restrict X,
    __global const int*    restrict ids,
    __global const uchar*  restrict W13,
    __global const half*   restrict S13,
    __global ushort*       restrict Act,
    const int                       inter_size,
    const int                       K,
    const int                       top_k,
    const int                       interleave_gu,
    const int                       n16,
    const int                       slab_stride,
    const float                     gate_cap,
    const float                     up_cap
) {
    const int wg_j  = (int)get_group_id(0);
    const int route = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int j     = wg_j * (int)get_num_sub_groups() + sg;
    if (j >= inter_size) return;

    const int expert  = ids[route];
    const int tok     = (top_k == 8) ? (route >> 3) : (route / top_k);
    const int n_blk8  = K >> 3;
    const int n8      = n16 >> 1;
    __global const uchar* slab  = W13 + (long)expert * (long)slab_stride;
    __global const uint4* x_ptr = (__global const uint4*)(X + (long)tok * (long)K);
    const long row_g = interleave_gu ? (long)(2 * j)     : (long)j;
    const long row_u = interleave_gu ? (long)(2 * j + 1) : (long)(j + inter_size);
    const long g_w0  = row_g * (long)n_blk8;
    const long u_w0  = row_u * (long)n_blk8;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b0 = 0; b0 < n_blk8; b0 += 16) {
        const int b = b0 + lane;
        if (b < n_blk8) {
            const uint wg = frk_mc_read_word(slab, (g_w0 + (long)b) * (long)n8, n8, slab_stride);
            const uint wu = frk_mc_read_word(slab, (u_w0 + (long)b) * (long)n8, n8, slab_stride);
            const float8 xv = frk_unpack_bf16_8(x_ptr[b]);
            acc_g += frk_mc_dot8_gen(wg, n8, xv);
            acc_u += frk_mc_dot8_gen(wu, n8, xv);
        }
    }

    const long s_base = (long)expert * (long)(2 * inter_size);
    const float gv = frk_bf16_to_f32(frk_f32_to_bf16(
        sub_group_reduce_add(acc_g) * (convert_float(S13[s_base + row_g]) * (1.0f / 127.0f))));
    const float uv = frk_bf16_to_f32(frk_f32_to_bf16(
        sub_group_reduce_add(acc_u) * (convert_float(S13[s_base + row_u]) * (1.0f / 127.0f))));
    if (lane == 0) {
        Act[(long)route * (long)inter_size + (long)j] =
            frk_f32_to_bf16(ink2_swiglu_softcap(gv, uv, gate_cap, up_cap));
    }
}

// ============================================================================
// 7. Sorted-Bucket Gather for XMX Prefill (128-GRF)
// Perm[i] = original route index; tok = route / top_k.
// k_perm == 1: BF16 K-permuted order (k0,k4,k1,k5,k2,k6,k3,k7) for NVFP4 BF16 DPAS.
// k_perm == 0: BF16 natural order for FP8-row BF16 DPAS.
// Grid: (P, 1, 1), local = (128, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_gather_x(
    __global const uint4* restrict X,
    __global const int*   restrict Perm,
    __global uint4*       restrict Xg,
    const int                      K,
    const int                      top_k,
    const int                      k_perm
) {
    const int i     = (int)get_group_id(0);
    const int route = Perm[i];
    const int tok   = (top_k == 8) ? (route >> 3) : (route / top_k);
    const int nu    = K >> 3;
    for (int u = (int)get_local_id(0); u < nu; u += (int)get_local_size(0)) {
        uint4 v = X[(long)tok * (long)nu + (long)u];
        if (k_perm) {
            const ushort8 h = as_ushort8(v);
            v = as_uint4((ushort8)(h.s0, h.s4, h.s1, h.s5, h.s2, h.s6, h.s3, h.s7));
        }
        Xg[(long)i * (long)nu + (long)u] = v;
    }
}

#ifndef QWEN4_FRK1_DECODE128_ONLY

// ============================================================================
// 256-GRF XMX BF16 DPAS Prefill Kernels (M > 8, 32-route expert-bucketed tiles)
// ============================================================================

// Exact BF16 DPAS B operand for 16 NVFP4 weights (zero FP16 overflow, zero subnormal FTZ!).
// Value = e2m1 * e4m3 * 2^-22 in K-perm order (k0,k4,k1,k5,k2,k6,k3,k7); e2m1 * e4m3 has <= 6
// significant bits so BF16 (7 mantissa bits, full FP32 exponent range) is bit-exact!
inline int8 frk_nvfp4_b16_bf16(uint2 w, uint s_code) {
    const float  s  = frk_e4m3_scale(s_code);
    const float2 s2 = (float2)(s, s);
    const uint4  p0 = frk_e2m1_pairs(w.x);
    const uint4  p1 = frk_e2m1_pairs(w.y);
    return (int8)(
        as_int(intel_convert_bfloat162_as_ushort2(convert_float2(as_half2(p0.x)) * s2)),
        as_int(intel_convert_bfloat162_as_ushort2(convert_float2(as_half2(p0.y)) * s2)),
        as_int(intel_convert_bfloat162_as_ushort2(convert_float2(as_half2(p0.z)) * s2)),
        as_int(intel_convert_bfloat162_as_ushort2(convert_float2(as_half2(p0.w)) * s2)),
        as_int(intel_convert_bfloat162_as_ushort2(convert_float2(as_half2(p1.x)) * s2)),
        as_int(intel_convert_bfloat162_as_ushort2(convert_float2(as_half2(p1.y)) * s2)),
        as_int(intel_convert_bfloat162_as_ushort2(convert_float2(as_half2(p1.z)) * s2)),
        as_int(intel_convert_bfloat162_as_ushort2(convert_float2(as_half2(p1.w)) * s2)));
}

// Exact BF16 DPAS B operand for 16 FP8 E4M3 weights (value = e4m3 * 2^-8).
inline int8 frk_fp8_b16_bf16(uint4 w) {
    const ushort8 lo = intel_convert_bfloat168_as_ushort8(convert_float8(xe2_e4m3_u32x2_to_h8(w.s0, w.s1)));
    const ushort8 hi = intel_convert_bfloat168_as_ushort8(convert_float8(xe2_e4m3_u32x2_to_h8(w.s2, w.s3)));
    return as_int8((ushort16)(lo, hi));
}

#define FRK_XMX_TILE_LOOP(FMT_B, DPAS_FN)                                                                       \
    for (int k0 = 0; k0 < K; k0 += 32) {                                                                        \
        int8 b[2][2];                                                                                           \
        _Pragma("unroll") for (int nb = 0; nb < 2; ++nb) {                                                      \
            const long row = wrow0 + (long)nb * wrow_nb + (long)lane;                                           \
            FMT_B                                                                                               \
        }                                                                                                       \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                         \
            ushort a[16];                                                                                       \
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A_g, K * 2, n_routes, K * 2,              \
                                                      (int2)(k0, row0 + 8 * i), a);                             \
            const short8 a0 = as_short8(vload8(0, a));                                                          \
            const short8 a1 = as_short8(vload8(1, a));                                                          \
            _Pragma("unroll") for (int nb = 0; nb < 2; ++nb) {                                                  \
                acc[nb][i] = DPAS_FN(a0, b[nb][0], acc[nb][i]);                                                 \
                acc[nb][i] = DPAS_FN(a1, b[nb][1], acc[nb][i]);                                                 \
            }                                                                                                   \
        }                                                                                                       \
    }

#define FRK_NVFP4_B_LOAD                                                                                        \
    { const uint4  w  = vload4(0, (__global const uint*)(W + row * (long)(K >> 1) + (long)(k0 >> 1)));          \
      const uchar2 s2 = vload2(0, S + row * (long)(K >> 4) + (long)(k0 >> 4));                                  \
      b[nb][0] = frk_nvfp4_b16_bf16(w.lo, (uint)s2.s0);                                                         \
      b[nb][1] = frk_nvfp4_b16_bf16(w.hi, (uint)s2.s1); }

#define FRK_FP8_B_LOAD                                                                                          \
    { const uint8 w = vload8(0, (__global const uint*)(W + row * (long)K + (long)k0));                          \
      b[nb][0] = frk_fp8_b16_bf16(w.lo);                                                                        \
      b[nb][1] = frk_fp8_b16_bf16(w.hi); }

// 8. Bucketed NVFP4 W13 (stacked gate; up) + SiLU*up via BF16 XMX DPAS
// Grid: (ceil(inter_size / 64), max_tiles, 1), local = (64, 1, 1) (4 SGs = 64 cols)
// s_global_scaled = s_global * 4194304.0f (2^22, undoes 2^-22 from frk_nvfp4_b16_bf16).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_nvfp4_w13_xmx(
    __global const ushort* restrict A_g,
    __global const int*    restrict Tiles,
    __global const int*    restrict NTiles,
    __global const uchar*  restrict W,
    __global const uchar*  restrict S,
    const float                     s_global_scaled,
    __global ushort*       restrict Act_g,
    const int                       n_routes,
    const int                       E,
    const int                       inter_size,
    const int                       K,
    const int                       out_k_perm
) {
    const int t = (int)get_group_id(1);
    if (t >= NTiles[0]) return;
    const int expert = Tiles[3 * t + 0];
    const int row0   = Tiles[3 * t + 1];
    const int cnt    = Tiles[3 * t + 2];
    if (expert < 0 || expert >= E || cnt <= 0) return;

    const int lane = (int)get_sub_group_local_id();
    const int jt   = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int j    = jt * 16 + lane;
    if (j >= inter_size) return;

    const long wrow0   = (long)expert * (long)(2 * inter_size) + (long)(jt * 16);
    const long wrow_nb = (long)inter_size;
    float8 acc[2][4];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);

    FRK_XMX_TILE_LOOP(FRK_NVFP4_B_LOAD, intel_sub_group_bf16_bf16_matrix_mad_k16)

    const int dst_col = out_k_perm ? frk_nv_kperm(j) : j;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * i + r;
            if (rr < cnt) {
                const float gv  = acc[0][i][r] * s_global_scaled;
                const float uv  = acc[1][i][r] * s_global_scaled;
                const float act = frk_silu(gv) * uv;
                const long idx  = (long)(row0 + rr) * (long)inter_size + (long)dst_col;
                Act_g[idx] = frk_f32_to_bf16(act);
            }
        }
    }
}

// 9. Bucketed NVFP4 W2 via BF16 XMX DPAS -> Out_g [n_routes, H] BF16 in sorted order
// Grid: (ceil(H / 128), max_tiles, 1), local = (64, 1, 1) (4 SGs x 32 cols = 128 cols)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_nvfp4_w2_xmx(
    __global const ushort* restrict A_g,
    __global const int*    restrict Tiles,
    __global const int*    restrict NTiles,
    __global const uchar*  restrict W,
    __global const uchar*  restrict S,
    const float                     s_global_scaled,
    __global ushort*       restrict Out_g,
    const int                       n_routes,
    const int                       E,
    const int                       H,
    const int                       K
) {
    const int t = (int)get_group_id(1);
    if (t >= NTiles[0]) return;
    const int expert = Tiles[3 * t + 0];
    const int row0   = Tiles[3 * t + 1];
    const int cnt    = Tiles[3 * t + 2];
    if (expert < 0 || expert >= E || cnt <= 0) return;

    const int lane = (int)get_sub_group_local_id();
    const int n0   = ((int)get_group_id(0) * 4 + (int)get_sub_group_id()) * 32;
    if (n0 >= H) return;

    const long wrow0   = (long)expert * (long)H + (long)n0;
    const long wrow_nb = 16L;
    float8 acc[2][4];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);

    FRK_XMX_TILE_LOOP(FRK_NVFP4_B_LOAD, intel_sub_group_bf16_bf16_matrix_mad_k16)

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * i + r;
            if (rr < cnt) {
                const long base = (long)(row0 + rr) * (long)H + (long)n0 + (long)lane;
                Out_g[base]      = frk_f32_to_bf16(acc[0][i][r] * s_global_scaled);
                Out_g[base + 16] = frk_f32_to_bf16(acc[1][i][r] * s_global_scaled);
            }
        }
    }
}

// 10. Bucketed FP8-Row W13 (Layer 0 protected) + SiLU*up via BF16 XMX DPAS
// Grid: (ceil(inter_size / 64), max_tiles, 1), local = (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_fp8_w13_xmx(
    __global const ushort* restrict A_g,
    __global const int*    restrict Tiles,
    __global const int*    restrict NTiles,
    __global const uchar*  restrict W,
    __global const float*  restrict S,
    __global ushort*       restrict Act_g,
    const int                       n_routes,
    const int                       E,
    const int                       inter_size,
    const int                       K,
    const int                       out_k_perm
) {
    const int t = (int)get_group_id(1);
    if (t >= NTiles[0]) return;
    const int expert = Tiles[3 * t + 0];
    const int row0   = Tiles[3 * t + 1];
    const int cnt    = Tiles[3 * t + 2];
    if (expert < 0 || expert >= E || cnt <= 0) return;

    const int lane = (int)get_sub_group_local_id();
    const int jt   = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int j    = jt * 16 + lane;
    if (j >= inter_size) return;

    const long wrow0   = (long)expert * (long)(2 * inter_size) + (long)(jt * 16);
    const long wrow_nb = (long)inter_size;
    float8 acc[2][4];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);

    FRK_XMX_TILE_LOOP(FRK_FP8_B_LOAD, intel_sub_group_bf16_bf16_matrix_mad_k16)

    const float sc_g = S[wrow0 + (long)lane] * 256.0f;
    const float sc_u = S[wrow0 + wrow_nb + (long)lane] * 256.0f;
    const int dst_col = out_k_perm ? frk_nv_kperm(j) : j;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * i + r;
            if (rr < cnt) {
                const float gv  = acc[0][i][r] * sc_g;
                const float uv  = acc[1][i][r] * sc_u;
                const float act = frk_silu(gv) * uv;
                const long idx  = (long)(row0 + rr) * (long)inter_size + (long)dst_col;
                Act_g[idx] = frk_f32_to_bf16(act);
            }
        }
    }
}

// 11. Bucketed FP8-Row W2 via BF16 XMX DPAS -> Out_g [n_routes, H] BF16 in sorted order
// Grid: (ceil(H / 128), max_tiles, 1), local = (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_fp8_w2_xmx(
    __global const ushort* restrict A_g,
    __global const int*    restrict Tiles,
    __global const int*    restrict NTiles,
    __global const uchar*  restrict W,
    __global const float*  restrict S,
    __global ushort*       restrict Out_g,
    const int                       n_routes,
    const int                       E,
    const int                       H,
    const int                       K
) {
    const int t = (int)get_group_id(1);
    if (t >= NTiles[0]) return;
    const int expert = Tiles[3 * t + 0];
    const int row0   = Tiles[3 * t + 1];
    const int cnt    = Tiles[3 * t + 2];
    if (expert < 0 || expert >= E || cnt <= 0) return;

    const int lane = (int)get_sub_group_local_id();
    const int n0   = ((int)get_group_id(0) * 4 + (int)get_sub_group_id()) * 32;
    if (n0 >= H) return;

    const long wrow0   = (long)expert * (long)H + (long)n0;
    const long wrow_nb = 16L;
    float8 acc[2][4];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);

    FRK_XMX_TILE_LOOP(FRK_FP8_B_LOAD, intel_sub_group_bf16_bf16_matrix_mad_k16)

    const float sc0 = S[wrow0 + (long)lane] * 256.0f;
    const float sc1 = S[wrow0 + 16L + (long)lane] * 256.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * i + r;
            if (rr < cnt) {
                const long base = (long)(row0 + rr) * (long)H + (long)n0 + (long)lane;
                Out_g[base]      = frk_f32_to_bf16(acc[0][i][r] * sc0);
                Out_g[base + 16] = frk_f32_to_bf16(acc[1][i][r] * sc1);
            }
        }
    }
}

// Exact BF16 unpack for 8 Mode-C 0x3600 weights (int8 in [-127, 127] is bit-exact in BF16!).
inline ushort8 frk_mc_unpack8_bf16(uint w, int n8) {
    if (n8 == 24) {
        const float inv = 1.0f / 7.0f;
        const float8 v = (float8)(
            frk_mc_horner((w      ) & 7u, inv), frk_mc_horner((w >>  3) & 7u, inv),
            frk_mc_horner((w >>  6) & 7u, inv), frk_mc_horner((w >>  9) & 7u, inv),
            frk_mc_horner((w >> 12) & 7u, inv), frk_mc_horner((w >> 15) & 7u, inv),
            frk_mc_horner((w >> 18) & 7u, inv), frk_mc_horner((w >> 21) & 7u, inv));
        return intel_convert_bfloat168_as_ushort8(v);
    }
    if (n8 == 22) {
        const float inv7 = 1.0f / 6.0f, inv6 = 1.0f / 5.0f;
        uint q;
        q = w / 7u; const float v0 = frk_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 7u; const float v1 = frk_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 7u; const float v2 = frk_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 7u; const float v3 = frk_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 7u; const float v4 = frk_mc_horner(w - q * 7u, inv7); w = q;
        q = w / 6u; const float v5 = frk_mc_horner(w - q * 6u, inv6); w = q;
        q = w / 6u; const float v6 = frk_mc_horner(w - q * 6u, inv6); w = q;
        const float v7 = frk_mc_horner(w % 6u, inv6);
        return intel_convert_bfloat168_as_ushort8((float8)(v0, v1, v2, v3, v4, v5, v6, v7));
    }
    uint r_hi, r_lo; int k_hi;
    frk_mc_params(n8, &r_hi, &r_lo, &k_hi);
    const float inv_hi = 1.0f / (float)(r_hi - 1u);
    const float inv_lo = 1.0f / (float)(r_lo - 1u);
    float fv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint rad = (i < k_hi) ? r_hi : r_lo;
        const float inv = (i < k_hi) ? inv_hi : inv_lo;
        const uint q = w / rad;
        fv[i] = frk_mc_horner(w - q * rad, inv);
        w = q;
    }
    return intel_convert_bfloat168_as_ushort8((float8)(fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], fv[7]));
}

inline int8 frk_mc_b16_bf16(__global const uchar* slab, long w_idx0, int n8, int slab_stride) {
    const uint w0 = frk_mc_read_word(slab, w_idx0 * (long)n8, n8, slab_stride);
    const uint w1 = frk_mc_read_word(slab, (w_idx0 + 1L) * (long)n8, n8, slab_stride);
    return as_int8((ushort16)(frk_mc_unpack8_bf16(w0, n8), frk_mc_unpack8_bf16(w1, n8)));
}

// 12. Bucketed Mode-C 0x3600 W13 (stacked gate; up) + SiLU*up via BF16 XMX DPAS (256-GRF, 0-spill)
// Grid: (ceil(inter_size / 64), max_tiles, 1), local = (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_mc_w13_xmx(
    __global const ushort* restrict A_g,
    __global const int*    restrict Tiles,
    __global const int*    restrict NTiles,
    __global const uchar*  restrict W,
    __global const half*   restrict S,
    __global ushort*       restrict Act_g,
    const int                       n_routes,
    const int                       E,
    const int                       inter_size,
    const int                       K,
    const int                       out_k_perm,
    const int                       n16,
    const int                       slab_stride
) {
    const int t = (int)get_group_id(1);
    if (t >= NTiles[0]) return;
    const int expert = Tiles[3 * t + 0];
    const int row0   = Tiles[3 * t + 1];
    const int cnt    = Tiles[3 * t + 2];
    if (expert < 0 || expert >= E || cnt <= 0) return;

    const int lane = (int)get_sub_group_local_id();
    const int jt   = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int j    = jt * 16 + lane;
    if (j >= inter_size) return;

    const int n8     = n16 >> 1;
    const long n_blk8 = (long)(K >> 3);
    __global const uchar* slab = W + (long)expert * (long)slab_stride;
    const long row_g = (long)j;
    const long row_u = (long)(j + inter_size);

    float8 acc[2][4];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        const long b0 = (long)(k0 >> 3);
        int8 b[2][2];
        b[0][0] = frk_mc_b16_bf16(slab, row_g * n_blk8 + b0,      n8, slab_stride);
        b[0][1] = frk_mc_b16_bf16(slab, row_g * n_blk8 + b0 + 2L, n8, slab_stride);
        b[1][0] = frk_mc_b16_bf16(slab, row_u * n_blk8 + b0,      n8, slab_stride);
        b[1][1] = frk_mc_b16_bf16(slab, row_u * n_blk8 + b0 + 2L, n8, slab_stride);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A_g, K * 2, n_routes, K * 2,
                                                      (int2)(k0, row0 + 8 * i), a);
            const short8 a0 = as_short8(vload8(0, a));
            const short8 a1 = as_short8(vload8(1, a));
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b[nb][0], acc[nb][i]);
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b[nb][1], acc[nb][i]);
            }
        }
    }

    const long s_base = (long)expert * (long)(2 * inter_size) + (long)j;
    const float sc_g = convert_float(S[s_base]) * (1.0f / 127.0f);
    const float sc_u = convert_float(S[s_base + (long)inter_size]) * (1.0f / 127.0f);
    const int dst_col = out_k_perm ? frk_nv_kperm(j) : j;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * i + r;
            if (rr < cnt) {
                const float gv  = acc[0][i][r] * sc_g;
                const float uv  = acc[1][i][r] * sc_u;
                const float act = frk_silu(gv) * uv;
                const long idx  = (long)(row0 + rr) * (long)inter_size + (long)dst_col;
                Act_g[idx] = frk_f32_to_bf16(act);
            }
        }
    }
}

// 13. Bucketed Mode-C 0x3600 W2 via BF16 XMX DPAS -> Out_g [n_routes, H] BF16 (256-GRF, 0-spill)
// Grid: (ceil(H / 128), max_tiles, 1), local = (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_frk1_mc_w2_xmx(
    __global const ushort* restrict A_g,
    __global const int*    restrict Tiles,
    __global const int*    restrict NTiles,
    __global const uchar*  restrict W,
    __global const half*   restrict S,
    __global ushort*       restrict Out_g,
    const int                       n_routes,
    const int                       E,
    const int                       H,
    const int                       K,
    const int                       n16,
    const int                       slab_stride
) {
    const int t = (int)get_group_id(1);
    if (t >= NTiles[0]) return;
    const int expert = Tiles[3 * t + 0];
    const int row0   = Tiles[3 * t + 1];
    const int cnt    = Tiles[3 * t + 2];
    if (expert < 0 || expert >= E || cnt <= 0) return;

    const int lane = (int)get_sub_group_local_id();
    const int n0   = ((int)get_group_id(0) * 4 + (int)get_sub_group_id()) * 32;
    if (n0 >= H) return;

    const int n8      = n16 >> 1;
    const long n_blk8 = (long)(K >> 3);
    __global const uchar* slab = W + (long)expert * (long)slab_stride;
    const long row_a = (long)(n0 + lane);
    const long row_b = (long)(n0 + 16 + lane);

    float8 acc[2][4];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        const long b0 = (long)(k0 >> 3);
        int8 b[2][2];
        b[0][0] = frk_mc_b16_bf16(slab, row_a * n_blk8 + b0,      n8, slab_stride);
        b[0][1] = frk_mc_b16_bf16(slab, row_a * n_blk8 + b0 + 2L, n8, slab_stride);
        b[1][0] = frk_mc_b16_bf16(slab, row_b * n_blk8 + b0,      n8, slab_stride);
        b[1][1] = frk_mc_b16_bf16(slab, row_b * n_blk8 + b0 + 2L, n8, slab_stride);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A_g, K * 2, n_routes, K * 2,
                                                      (int2)(k0, row0 + 8 * i), a);
            const short8 a0 = as_short8(vload8(0, a));
            const short8 a1 = as_short8(vload8(1, a));
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b[nb][0], acc[nb][i]);
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b[nb][1], acc[nb][i]);
            }
        }
    }

    const long s_base = (long)expert * (long)H + (long)(n0 + lane);
    const float sc0 = convert_float(S[s_base]) * (1.0f / 127.0f);
    const float sc1 = convert_float(S[s_base + 16L]) * (1.0f / 127.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * i + r;
            if (rr < cnt) {
                const long base = (long)(row0 + rr) * (long)H + (long)n0 + (long)lane;
                Out_g[base]      = frk_f32_to_bf16(acc[0][i][r] * sc0);
                Out_g[base + 16] = frk_f32_to_bf16(acc[1][i][r] * sc1);
            }
        }
    }
}

// 14. Inkling-2-Mini Bucketed Mode-C 0x3600 W13 + swiglu_softcap via BF16 XMX DPAS (256-GRF, 0-spill)
// Grid: (ceil(inter_size / 64), max_tiles, 1), local = (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_frk1_mc_w13_xmx(
    __global const ushort* restrict A_g,
    __global const int4*   restrict Tiles,
    __global const int*    restrict NTiles,
    __global const uchar*  restrict W,
    __global const half*   restrict S,
    __global ushort*       restrict Act_g,
    const int                       n_routes,
    const int                       E,
    const int                       inter_size,
    const int                       K,
    const int                       interleave_gu,
    const int                       n16,
    const int                       slab_stride,
    const float                     gate_cap,
    const float                     up_cap
) {
    const int t = (int)get_group_id(1);
    if (t >= NTiles[0]) return;
    const int4 tl    = Tiles[t];
    const int expert = tl.x;
    const int row0   = tl.y;
    const int cnt    = tl.z;
    if (expert < 0 || expert >= E || cnt <= 0) return;

    const int lane = (int)get_sub_group_local_id();
    const int jt   = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int j    = jt * 16 + lane;
    if (j >= inter_size) return;

    const int n8      = n16 >> 1;
    const long n_blk8 = (long)(K >> 3);
    __global const uchar* slab = W + (long)expert * (long)slab_stride;
    const long row_g = interleave_gu ? (long)(2 * j)     : (long)j;
    const long row_u = interleave_gu ? (long)(2 * j + 1) : (long)(j + inter_size);

    float8 acc[2][4];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        const long b0 = (long)(k0 >> 3);
        int8 b[2][2];
        b[0][0] = frk_mc_b16_bf16(slab, row_g * n_blk8 + b0,      n8, slab_stride);
        b[0][1] = frk_mc_b16_bf16(slab, row_g * n_blk8 + b0 + 2L, n8, slab_stride);
        b[1][0] = frk_mc_b16_bf16(slab, row_u * n_blk8 + b0,      n8, slab_stride);
        b[1][1] = frk_mc_b16_bf16(slab, row_u * n_blk8 + b0 + 2L, n8, slab_stride);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A_g, K * 2, n_routes, K * 2,
                                                      (int2)(k0, row0 + 8 * i), a);
            const short8 a0 = as_short8(vload8(0, a));
            const short8 a1 = as_short8(vload8(1, a));
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b[nb][0], acc[nb][i]);
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b[nb][1], acc[nb][i]);
            }
        }
    }

    const long s_base = (long)expert * (long)(2 * inter_size);
    const float sc_g  = convert_float(S[s_base + row_g]) * (1.0f / 127.0f);
    const float sc_u  = convert_float(S[s_base + row_u]) * (1.0f / 127.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * i + r;
            if (rr < cnt) {
                const float gv  = frk_bf16_to_f32(frk_f32_to_bf16(acc[0][i][r] * sc_g));
                const float uv  = frk_bf16_to_f32(frk_f32_to_bf16(acc[1][i][r] * sc_u));
                const float act = frk_bf16_to_f32(frk_f32_to_bf16(ink2_swiglu_softcap(gv, uv, gate_cap, up_cap)));
                const long idx  = (long)(row0 + rr) * (long)inter_size + (long)j;
                Act_g[idx] = frk_f32_to_bf16(act);
            }
        }
    }
}

// 15. Inkling-2-Mini Bucketed Mode-C 0x3600 W2 via BF16 XMX DPAS -> route-scattered Part (256-GRF, 0-spill)
// Grid: (ceil(H / 128), max_tiles, 1), local = (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_frk1_mc_w2_xmx(
    __global const ushort* restrict A_g,
    __global const int4*   restrict Tiles,
    __global const int*    restrict NTiles,
    __global const int*    restrict Sorted,
    __global const uchar*  restrict W,
    __global const half*   restrict S,
    __global ushort*       restrict Part,
    const int                       n_routes,
    const int                       E,
    const int                       H,
    const int                       K,
    const int                       n16,
    const int                       slab_stride
) {
    const int t = (int)get_group_id(1);
    if (t >= NTiles[0]) return;
    const int4 tl    = Tiles[t];
    const int expert = tl.x;
    const int row0   = tl.y;
    const int cnt    = tl.z;
    if (expert < 0 || expert >= E || cnt <= 0) return;

    const int lane = (int)get_sub_group_local_id();
    const int n0   = ((int)get_group_id(0) * 4 + (int)get_sub_group_id()) * 32;
    if (n0 >= H) return;

    const int n8      = n16 >> 1;
    const long n_blk8 = (long)(K >> 3);
    __global const uchar* slab = W + (long)expert * (long)slab_stride;
    const long row_a = (long)(n0 + lane);
    const long row_b = (long)(n0 + 16 + lane);

    float8 acc[2][4];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        const long b0 = (long)(k0 >> 3);
        int8 b[2][2];
        b[0][0] = frk_mc_b16_bf16(slab, row_a * n_blk8 + b0,      n8, slab_stride);
        b[0][1] = frk_mc_b16_bf16(slab, row_a * n_blk8 + b0 + 2L, n8, slab_stride);
        b[1][0] = frk_mc_b16_bf16(slab, row_b * n_blk8 + b0,      n8, slab_stride);
        b[1][1] = frk_mc_b16_bf16(slab, row_b * n_blk8 + b0 + 2L, n8, slab_stride);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A_g, K * 2, n_routes, K * 2,
                                                      (int2)(k0, row0 + 8 * i), a);
            const short8 a0 = as_short8(vload8(0, a));
            const short8 a1 = as_short8(vload8(1, a));
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b[nb][0], acc[nb][i]);
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b[nb][1], acc[nb][i]);
            }
        }
    }

    const long s_base = (long)expert * (long)H + (long)(n0 + lane);
    const float sc0 = convert_float(S[s_base]) * (1.0f / 127.0f);
    const float sc1 = convert_float(S[s_base + 16L]) * (1.0f / 127.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * i + r;
            if (rr < cnt) {
                const long route = (long)Sorted[row0 + rr];
                const long base  = route * (long)H + (long)n0 + (long)lane;
                Part[base]      = frk_f32_to_bf16(acc[0][i][r] * sc0);
                Part[base + 16] = frk_f32_to_bf16(acc[1][i][r] * sc1);
            }
        }
    }
}

#endif // !QWEN4_FRK1_DECODE128_ONLY
