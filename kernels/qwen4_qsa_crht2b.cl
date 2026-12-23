// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// C-RHT-2b (34 B/group, 7.53x vs BF16 256 B/group) QSA indexer kernels for 4M-10M context.
//
// Design (Wave 12 H18):
//   - Reuses the in-register orthonormal FWHT butterfly and exact N(0, 1) 2-bit Lloyd-Max
//     codebook/thresholds from kernels/qwen4_kv_manifold.cl (0 SLM, 0 barriers).
//   - Exact per-head mean-centering bias inside ReLU:
//       S(Q, K_g) = (1/sqrt(128)) * sum_{h=0..3} max(0, (Q_h . mu) + (R Q_h) . (R(K_g - mu)))
//   - Asymmetric Q_i8 x K_2b scoring (never binarize Q!):
//       32 B packed 2-bit Lloyd-Max codes + 2 B IEEE FP16 RMS per 128-dim pooled group.
//   - Strict 128-GRF target with 0 B register spill on both bmg_g21 and bmg_g31.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define CRHT_D            128
#define CRHT_H            4
#define CRHT_INV_SQRT_D   0.08838834764831845f  // 1 / sqrt(128)
#define CRHT_INV_D        0.0078125f            // 1 / 128
#define CRHT_LLOYD2_TH    0.9815988f            // Exact N(0,1) 2-bit Lloyd-Max boundary
// Optimal least-squares scale relating exact kMfCb2 to int8 levels {-50, -15, +15, +50}:
//   sum(cb * i8) / sum(i8^2) = (2*(1.5104176*50 + 0.4527800*15)) / (2*(2500 + 225))
#define CRHT_CB2_I8_SCALE 0.030206451f

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}

inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}

// Reused from kernels/qwen4_kv_manifold.cl:27-29 & 75-79.
constant float kMfCb2[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

// Signed-int8 representation of kMfCb2 (relative error < 0.08% across all 4 levels).
constant uchar kCrhtCb2S8Bits[4] = {
    (uchar)(-50), (uchar)(-15), (uchar)(15), (uchar)(50)
};

inline uint q4mf_quant_2b(float z) {
    float a = fabs(z);
    uint hi = (a > CRHT_LLOYD2_TH) ? 1u : 0u;
    return (z < 0.0f) ? (1u - hi) : (2u + hi);
}

inline float8 q4mf_load_bf16_8(global const ushort* p) {
    uint4 pk = *((global const uint4*)p);
    return (float8)(
        as_float(pk.x << 16), as_float(pk.x & 0xFFFF0000u),
        as_float(pk.y << 16), as_float(pk.y & 0xFFFF0000u),
        as_float(pk.z << 16), as_float(pk.z & 0xFFFF0000u),
        as_float(pk.w << 16), as_float(pk.w & 0xFFFF0000u)
    );
}

inline float q4mf_dot8(float8 a, float8 b) {
    float s = a.s0 * b.s0;
    s = fma(a.s1, b.s1, s);
    s = fma(a.s2, b.s2, s);
    s = fma(a.s3, b.s3, s);
    s = fma(a.s4, b.s4, s);
    s = fma(a.s5, b.s5, s);
    s = fma(a.s6, b.s6, s);
    s = fma(a.s7, b.s7, s);
    return s;
}

// Butterfly macros matching kernels/qwen4_kv_manifold.cl:127-142.
#define MF_BFLY(A, B) { float _x = (A); float _y = (B); (A) = _x + _y; (B) = _x - _y; }
#define MF_BFLY8(V) { \
    MF_BFLY((V).s0, (V).s1); MF_BFLY((V).s2, (V).s3); MF_BFLY((V).s4, (V).s5); MF_BFLY((V).s6, (V).s7); \
    MF_BFLY((V).s0, (V).s2); MF_BFLY((V).s1, (V).s3); MF_BFLY((V).s4, (V).s6); MF_BFLY((V).s5, (V).s7); \
    MF_BFLY((V).s0, (V).s4); MF_BFLY((V).s1, (V).s5); MF_BFLY((V).s2, (V).s6); MF_BFLY((V).s3, (V).s7); \
}
#define MF_SHUF_STAGE(V, MASK, HI) { \
    float _p0 = intel_sub_group_shuffle_xor((V).s0, (MASK)); (V).s0 = (HI) ? (_p0 - (V).s0) : ((V).s0 + _p0); \
    float _p1 = intel_sub_group_shuffle_xor((V).s1, (MASK)); (V).s1 = (HI) ? (_p1 - (V).s1) : ((V).s1 + _p1); \
    float _p2 = intel_sub_group_shuffle_xor((V).s2, (MASK)); (V).s2 = (HI) ? (_p2 - (V).s2) : ((V).s2 + _p2); \
    float _p3 = intel_sub_group_shuffle_xor((V).s3, (MASK)); (V).s3 = (HI) ? (_p3 - (V).s3) : ((V).s3 + _p3); \
    float _p4 = intel_sub_group_shuffle_xor((V).s4, (MASK)); (V).s4 = (HI) ? (_p4 - (V).s4) : ((V).s4 + _p4); \
    float _p5 = intel_sub_group_shuffle_xor((V).s5, (MASK)); (V).s5 = (HI) ? (_p5 - (V).s5) : ((V).s5 + _p5); \
    float _p6 = intel_sub_group_shuffle_xor((V).s6, (MASK)); (V).s6 = (HI) ? (_p6 - (V).s6) : ((V).s6 + _p6); \
    float _p7 = intel_sub_group_shuffle_xor((V).s7, (MASK)); (V).s7 = (HI) ? (_p7 - (V).s7) : ((V).s7 + _p7); \
}

// Orthonormal FWHT-128 across 16 sub-group lanes: v = [8*lane .. 8*lane+7].
// Zero SLM, zero barriers, self-inverse.
__attribute__((always_inline))
inline void q4crht_fwht128_sg16(float8* v, int lane) {
    float8 a = *v;
    MF_BFLY8(a);
    const int h1 = (lane & 1) != 0;
    const int h2 = (lane & 2) != 0;
    const int h4 = (lane & 4) != 0;
    const int h8 = (lane & 8) != 0;
    MF_SHUF_STAGE(a, 1u, h1);
    MF_SHUF_STAGE(a, 2u, h2);
    MF_SHUF_STAGE(a, 4u, h4);
    MF_SHUF_STAGE(a, 8u, h8);
    *v = a * CRHT_INV_SQRT_D;
}

// Partial RoPE on dims 0..63 (pairs (d, d+32) across lane 0..3 <-> lane 4..7);
// dims 64..127 (lanes 8..15) stay untouched (NoPE). Matches qwen4_qsa_indexer_pool_groups_bf16.
__attribute__((always_inline))
inline void q4crht_partial_rope128(
    float8* v,
    int lane,
    int base_pos,
    global const float* restrict inv_freq
) {
    float8 x = *v;
    float8 p;
    p.s0 = intel_sub_group_shuffle_xor(x.s0, 4u);
    p.s1 = intel_sub_group_shuffle_xor(x.s1, 4u);
    p.s2 = intel_sub_group_shuffle_xor(x.s2, 4u);
    p.s3 = intel_sub_group_shuffle_xor(x.s3, 4u);
    p.s4 = intel_sub_group_shuffle_xor(x.s4, 4u);
    p.s5 = intel_sub_group_shuffle_xor(x.s5, 4u);
    p.s6 = intel_sub_group_shuffle_xor(x.s6, 4u);
    p.s7 = intel_sub_group_shuffle_xor(x.s7, 4u);

    if (lane < 8) {
        const int pair_base = (lane & 3) * 8;
        const int is_hi = (lane >= 4);
        #define CRHT_ROPE_J(J) { \
            const float _ang = (float)base_pos * inv_freq[pair_base + (J)]; \
            const float _cs = cos(_ang); \
            const float _sn = sin(_ang); \
            const float _lo = is_hi ? p.s##J : x.s##J; \
            const float _hi = is_hi ? x.s##J : p.s##J; \
            x.s##J = is_hi ? fma(_hi, _cs, _lo * _sn) : fma(_lo, _cs, -_hi * _sn); \
        }
        CRHT_ROPE_J(0) CRHT_ROPE_J(1) CRHT_ROPE_J(2) CRHT_ROPE_J(3)
        CRHT_ROPE_J(4) CRHT_ROPE_J(5) CRHT_ROPE_J(6) CRHT_ROPE_J(7)
        #undef CRHT_ROPE_J
    }
    *v = x;
}

inline float q4crht_max_abs8(float8 v) {
    float m = fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3)));
    float n = fmax(fmax(fabs(v.s4), fabs(v.s5)), fmax(fabs(v.s6), fabs(v.s7)));
    return fmax(m, n);
}

inline char q4crht_clamp_i8(float x) {
    float r = rint(x);
    r = clamp(r, -127.0f, 127.0f);
    return (char)((int)r);
}

// Signed 4x8-bit dot product packed in uint32 (portable CL3.0; IGC lowers cleanly on Xe2).
inline int q4crht_dot4_ss(uint a, uint b) {
    const int a0 = (int)(char)(a & 0xFFu);
    const int a1 = (int)(char)((a >> 8) & 0xFFu);
    const int a2 = (int)(char)((a >> 16) & 0xFFu);
    const int a3 = (int)(char)((a >> 24) & 0xFFu);
    const int b0 = (int)(char)(b & 0xFFu);
    const int b1 = (int)(char)((b >> 8) & 0xFFu);
    const int b2 = (int)(char)((b >> 16) & 0xFFu);
    const int b3 = (int)(char)((b >> 24) & 0xFFu);
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

inline float8 q4crht_round_bf16_8(float8 v) {
    return (float8)(
        bf16_to_f32(f32_to_bf16(v.s0)), bf16_to_f32(f32_to_bf16(v.s1)),
        bf16_to_f32(f32_to_bf16(v.s2)), bf16_to_f32(f32_to_bf16(v.s3)),
        bf16_to_f32(f32_to_bf16(v.s4)), bf16_to_f32(f32_to_bf16(v.s5)),
        bf16_to_f32(f32_to_bf16(v.s6)), bf16_to_f32(f32_to_bf16(v.s7))
    );
}

// =========================================================================
// 1. Prepare Q: exact per-head b_h = (Q_h . mu) / sqrt(128), RHT(Q_h), and INT8 quant.
//    Grid: (M, 1, 1), Local: (64, 1, 1) [4 subgroups = heads 0..3].
//    0 SLM, 0 barriers, strict 128 GRF.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void qwen4_qsa_crht2b_prepare_q(
    global const ushort* restrict iq_in,      // [M, 4, 128] BF16
    global const float*  restrict mu_f32,     // [128] FP32 running mean
    global const float*  restrict rht_signs,  // [128] FP32 {-1.0f, +1.0f}
    global uchar*        restrict q_i8_out,   // [M, 4, 128] int8 (stored as uchar bytes)
    global float*        restrict q_scale_out,// [M, 4] FP32: (q_max/127) * CB2_I8_SCALE / sqrt(128)
    global float*        restrict q_bias_out  // [M, 4] FP32: (Q_h . mu) / sqrt(128)
) {
    const int m    = (int)get_group_id(0);
    const int h    = (int)get_sub_group_id();        // 0..3
    const int lane = (int)get_sub_group_local_id();  // 0..15

    const int d0 = lane * 8;
    const float8 q  = q4mf_load_bf16_8(iq_in + ((long)m * CRHT_H + h) * CRHT_D + d0);
    const float8 mu = vload8(0, mu_f32 + d0);
    const float8 sg = vload8(0, rht_signs + d0);

    // Exact unrotated per-head mean offset inside ReLU, pre-scaled by 1/sqrt(128).
    const float qmu = sub_group_reduce_add(q4mf_dot8(q, mu)) * CRHT_INV_SQRT_D;

    // Orthonormal RHT: FWHT_128(signs * Q_h).
    float8 qr = q * sg;
    q4crht_fwht128_sg16(&qr, lane);

    const float q_max = fmax(sub_group_reduce_max(q4crht_max_abs8(qr)), 1e-20f);
    const float q_sc  = q_max * (1.0f / 127.0f);
    const float q_inv = 127.0f / q_max;

    const uchar b0 = (uchar)q4crht_clamp_i8(qr.s0 * q_inv);
    const uchar b1 = (uchar)q4crht_clamp_i8(qr.s1 * q_inv);
    const uchar b2 = (uchar)q4crht_clamp_i8(qr.s2 * q_inv);
    const uchar b3 = (uchar)q4crht_clamp_i8(qr.s3 * q_inv);
    const uchar b4 = (uchar)q4crht_clamp_i8(qr.s4 * q_inv);
    const uchar b5 = (uchar)q4crht_clamp_i8(qr.s5 * q_inv);
    const uchar b6 = (uchar)q4crht_clamp_i8(qr.s6 * q_inv);
    const uchar b7 = (uchar)q4crht_clamp_i8(qr.s7 * q_inv);

    const uint w0 = (uint)b0 | ((uint)b1 << 8) | ((uint)b2 << 16) | ((uint)b3 << 24);
    const uint w1 = (uint)b4 | ((uint)b5 << 8) | ((uint)b6 << 16) | ((uint)b7 << 24);

    global uint2* qdst = (global uint2*)(q_i8_out + ((long)m * CRHT_H + h) * CRHT_D);
    qdst[lane] = (uint2)(w0, w1);

    if (lane == 0) {
        const long oh = (long)m * CRHT_H + h;
        q_scale_out[oh] = q_sc * CRHT_CB2_I8_SCALE * CRHT_INV_SQRT_D;
        q_bias_out[oh]  = qmu;
    }
}

// =========================================================================
// 2. Pool + RMSNorm + Partial RoPE + Center + RHT + 2-bit Lloyd-Max Encode.
//    Output: exact 34 B/group = 32 B packed 2-bit codes + 2 B IEEE FP16 RMS.
//    Grid: (num_groups, 1, 1), Local: (16, 1, 1) [1 subgroup per pooled group].
//    0 SLM, 0 barriers, strict 128 GRF.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void qwen4_qsa_crht2b_pool_encode(
    global const ushort* restrict iqk_in,      // [M, 640] BF16 (indexer K at +512)
    global const ushort* restrict raw_k_ring,  // [64, 128] BF16
    global const float*  restrict inv_freq,    // [32] FP32
    global const ushort* restrict k_ln_w,      // [128] BF16 (1+w)
    global const float*  restrict mu_f32,      // [128] FP32 running mean
    global const float*  restrict rht_signs,   // [128] FP32 {-1.0f, +1.0f}
    global uchar*        restrict k_codes_out, // [max_groups, 32] uint8 (4x 2b/byte)
    global half*         restrict k_rms_out,   // [max_groups] IEEE FP16 RMS
    global const int*    restrict positions,   // [M]
    const int M,
    const float eps
) {
    const int pos0    = positions[0];
    const int g_start = pos0 >> 2;
    const int g_end   = (pos0 + M) >> 2;
    const int g       = g_start + (int)get_group_id(0);
    if (g >= g_end) return;

    const int lane   = (int)get_sub_group_local_id();
    const int d0     = lane * 8;
    const int base_p = g * 4;

    float8 acc = (float8)(0.0f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = base_p + k;
        global const ushort* src = (p >= pos0)
            ? (iqk_in + (long)(p - pos0) * 640 + 512)
            : (raw_k_ring + (long)(p & 63) * CRHT_D);
        acc += q4mf_load_bf16_8(src + d0);
    }
    float8 x = q4crht_round_bf16_8(acc * 0.25f);

    const float sq = sub_group_reduce_add(q4mf_dot8(x, x));
    const float inv_r = rsqrt(sq * CRHT_INV_D + eps);
    const float8 w = (float8)(1.0f) + q4mf_load_bf16_8(k_ln_w + d0);
    x = q4crht_round_bf16_8(x * (inv_r * w));

    q4crht_partial_rope128(&x, lane, base_p, inv_freq);

    // Center against running mean mu, apply RHT (FWHT_128(signs * Kc)).
    const float8 mu = vload8(0, mu_f32 + d0);
    const float8 sg = vload8(0, rht_signs + d0);
    float8 kr = (x - mu) * sg;
    q4crht_fwht128_sg16(&kr, lane);

    const float ksq = sub_group_reduce_add(q4mf_dot8(kr, kr));
    const float rms = sqrt(ksq * CRHT_INV_D + 1e-20f);
    const float inv_rms = native_recip(rms);
    const float8 z = kr * inv_rms;

    // Exact N(0,1) 2-bit Lloyd-Max quantizer (reused from qwen4_kv_manifold.cl).
    const uint q0 = q4mf_quant_2b(z.s0);
    const uint q1 = q4mf_quant_2b(z.s1);
    const uint q2 = q4mf_quant_2b(z.s2);
    const uint q3 = q4mf_quant_2b(z.s3);
    const uint q4 = q4mf_quant_2b(z.s4);
    const uint q5 = q4mf_quant_2b(z.s5);
    const uint q6 = q4mf_quant_2b(z.s6);
    const uint q7 = q4mf_quant_2b(z.s7);

    // Pack 8 x 2-bit codes into 1 ushort per lane -> 32 B/group contiguous write.
    const ushort pk = (ushort)(
        q0 | (q1 << 2) | (q2 << 4) | (q3 << 6) |
        (q4 << 8) | (q5 << 10) | (q6 << 12) | (q7 << 14)
    );
    intel_sub_group_block_write_us((global ushort*)(k_codes_out + (long)g * 32), pk);

    if (lane == 0) {
        k_rms_out[g] = (half)rms;
    }
}

// =========================================================================
// 3. Asymmetric Q_i8 x K_2b C-RHT-2b QSA Indexer Scorer (128-GRF, 0 SLM, 0 barriers).
//    Grid: (ceil(score_stride / 128), M, 1), Local: (128, 1, 1) [8 subgroups x 16 groups].
//    Zero-SLM 16-lane subgroup-shuffle LUT decodes 2-bit Lloyd-Max codes -> {-50,-15,15,50} s8.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void qwen4_qsa_indexer_score_crht2_decode128(
    global const uchar*  restrict q_i8,       // [M, 4, 128] int8
    global const float*  restrict q_scale,    // [M, 4] FP32: (q_max/127) * CB2_I8_SCALE / sqrt(128)
    global const float*  restrict q_bias,     // [M, 4] FP32: (Q_h . mu) / sqrt(128)
    global const uchar*  restrict k_codes,    // [max_groups, 32] uint8 packed 2-bit codes
    global const half*   restrict k_rms,      // [max_groups] IEEE FP16 RMS
    global const int*    restrict positions,  // [M]
    global float*        restrict scores_out, // [M, score_stride] FP32
    const int score_stride
) {
    const int g_wg = (int)get_group_id(0) * 128;
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();        // 0..7
    const int lane = (int)get_sub_group_local_id();  // 0..15
    const int g0   = g_wg + sg * 16;

    const int comp_g = (positions[m] + 1) >> 2;
    if (g0 >= comp_g || g0 >= score_stride) return;

    // 1-GRF zero-SLM 2-bit-pair -> signed-int8-pair LUT (mirror of Q4MF_DEC_LUT_DECL_2).
    const uint dlut_s8 = (uint)kCrhtCb2S8Bits[lane & 3] | ((uint)kCrhtCb2S8Bits[lane >> 2] << 8);

    // Keep all 4 Q heads resident in registers: 4 x 2 uint32 = 8 GRFs total.
    const long qbase = (long)m * CRHT_H;
    global const uint2* qv = (global const uint2*)(q_i8 + qbase * CRHT_D);
    const uint2 qh0 = qv[0 * 16 + lane];
    const uint2 qh1 = qv[1 * 16 + lane];
    const uint2 qh2 = qv[2 * 16 + lane];
    const uint2 qh3 = qv[3 * 16 + lane];

    const float qsc0 = q_scale[qbase + 0], qsc1 = q_scale[qbase + 1];
    const float qsc2 = q_scale[qbase + 2], qsc3 = q_scale[qbase + 3];
    const float qb0  = q_bias[qbase + 0],  qb1  = q_bias[qbase + 1];
    const float qb2  = q_bias[qbase + 2],  qb3  = q_bias[qbase + 3];

    const int limit = min(comp_g, score_stride);
    const int count = min(16, limit - g0);

    // Coalesced 16-lane prefetch of up to 16 FP16 RMS scalars in one 32 B load.
    float rms_lane = 0.0f;
    if (lane < count) {
        rms_lane = (float)k_rms[g0 + lane];
    }

    global float* dst = scores_out + (long)m * score_stride + g0;
    for (int i = 0; i < count; ++i) {
        const ushort pk = intel_sub_group_block_read_us(
            (global const ushort*)(k_codes + (long)(g0 + i) * 32)
        );
        const uint p0 = intel_sub_group_shuffle(dlut_s8, ((uint)pk >>  0) & 15u);
        const uint p1 = intel_sub_group_shuffle(dlut_s8, ((uint)pk >>  4) & 15u);
        const uint p2 = intel_sub_group_shuffle(dlut_s8, ((uint)pk >>  8) & 15u);
        const uint p3 = intel_sub_group_shuffle(dlut_s8, ((uint)pk >> 12) & 15u);
        const uint kw0 = p0 | (p1 << 16);
        const uint kw1 = p2 | (p3 << 16);

        int d0 = q4crht_dot4_ss(qh0.s0, kw0) + q4crht_dot4_ss(qh0.s1, kw1);
        int d1 = q4crht_dot4_ss(qh1.s0, kw0) + q4crht_dot4_ss(qh1.s1, kw1);
        int d2 = q4crht_dot4_ss(qh2.s0, kw0) + q4crht_dot4_ss(qh2.s1, kw1);
        int d3 = q4crht_dot4_ss(qh3.s0, kw0) + q4crht_dot4_ss(qh3.s1, kw1);

        d0 = sub_group_reduce_add(d0);
        d1 = sub_group_reduce_add(d1);
        d2 = sub_group_reduce_add(d2);
        d3 = sub_group_reduce_add(d3);

        const float rms = intel_sub_group_shuffle(rms_lane, (uint)i);
        if (lane == 0) {
            const float s0 = fmax(0.0f, fma((float)d0 * qsc0, rms, qb0));
            const float s1 = fmax(0.0f, fma((float)d1 * qsc1, rms, qb1));
            const float s2 = fmax(0.0f, fma((float)d2 * qsc2, rms, qb2));
            const float s3 = fmax(0.0f, fma((float)d3 * qsc3, rms, qb3));
            dst[i] = (s0 + s1) + (s2 + s3);
        }
    }
}
