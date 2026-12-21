// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// ============================================================================================================
// NemoChonk / Mistral 5 Pixtral vision tower helpers (128-GRF, 0 B spill on bmg_g21 / bmg_g31).
// The BF16 GEMMs run on nemochonk_ops' nc_bf16_transpose_t + nc_bf16_xmx_gemm_nt; this module holds the
// element-wise and attention kernels of the 30-layer ViT (D=2048, 16 heads x 128), the 2x2 patch merger and
// the GELU-tanh vision-language adapter. Rounding points follow vLLM's BF16 Pixtral forward:
//   RMSNorm: bf16(x * rsqrt(mean(x^2) + eps)) * w     SwiGLU: bf16(silu(a)) * b     RoPE: complex (2i, 2i+1) pairs
// ============================================================================================================

#define NCV_SG 16

inline float ncv_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort ncv_f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float ncv_bfr(float f) { return ncv_bf2f(ncv_f2bf(f)); }

// 1. Weighted RMSNorm over rows: out[n, :] = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w). In-place safe.
// Grid: (N, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_rmsnorm_bf16(
    const global ushort* x,
    const global ushort* restrict w,
    global ushort*       out,
    const int N, const int D, const float eps
) {
    const int row = (int)get_group_id(0);
    if (row >= N) return;
    const int tid = (int)get_local_id(0);
    const global ushort* xr = x + (size_t)row * (size_t)D;
    global ushort* yr = out + (size_t)row * (size_t)D;
    local float sg_red[16];

    float sum2 = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = ncv_bf2f(xr[i]);
        sum2 = fma(v, v, sum2);
    }
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    for (int i = tid; i < D; i += 256) {
        const float nrm = ncv_bfr(ncv_bf2f(xr[i]) * inv);
        yr[i] = ncv_f2bf(nrm * ncv_bf2f(w[i]));
    }
}

// 2. In-place 2D RoPE on interleaved (2i, 2i+1) pairs of Q and K inside a fused QKV row buffer.
//    q(n, h) at qkv[n * stride + h * HD], k(n, h) at qkv[n * stride + k_off + h * HD].
//    cos/sin tables: [N, HD/2] FP32 (Pixtral: first HD/4 angles row * f[0::2], last HD/4 col * f[1::2]).
// Grid: (ceil(H * HD/2 / 128), N, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_rope2d_bf16(
    global ushort*      restrict qkv,
    const global float* restrict cos_tbl,
    const global float* restrict sin_tbl,
    const int N, const int H, const int HD, const int stride, const int k_off
) {
    const int idx = (int)get_global_id(0);
    const int n = (int)get_group_id(1);
    const int hd2 = HD >> 1;
    if (n >= N || idx >= H * hd2) return;
    const int h = idx / hd2;
    const int i = idx - h * hd2;
    const float c = cos_tbl[(size_t)n * (size_t)hd2 + (size_t)i];
    const float s = sin_tbl[(size_t)n * (size_t)hd2 + (size_t)i];
    global ushort* q = qkv + (size_t)n * (size_t)stride + (size_t)h * (size_t)HD + (size_t)(2 * i);
    global ushort* k = q + k_off;
    const float q0 = ncv_bf2f(q[0]), q1 = ncv_bf2f(q[1]);
    const float k0 = ncv_bf2f(k[0]), k1 = ncv_bf2f(k[1]);
    q[0] = ncv_f2bf(q0 * c - q1 * s);
    q[1] = ncv_f2bf(q0 * s + q1 * c);
    k[0] = ncv_f2bf(k0 * c - k1 * s);
    k[1] = ncv_f2bf(k0 * s + k1 * c);
}

// 3. Bidirectional (full, single image) attention, head_dim 128, online FP32 softmax.
//    One sub-group serves 4 query rows of one head (K/V rows loaded once per 4 queries); lane l owns dims
//    l + 16 * j (j = 0..7). Q/K/V live in the fused QKV buffer (row stride `stride`, K at +k_off, V at +v_off).
//    O: [N, H * 128] BF16.
// Grid: (ceil(N / 32), H, 1), Local: (128, 1, 1)
#define NCV_QR 4
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_attn_d128_bf16(
    const global ushort* restrict qkv,
    global ushort*       restrict O,
    const int N, const int H, const int stride, const int k_off, const int v_off, const float scale
) {
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int q0r  = ((int)get_group_id(0) * 8 + sg) * NCV_QR;
    const int h    = (int)get_group_id(1);
    if (q0r >= N || h >= H) return;

    const float qk_scale = scale * 1.4426950408889634f; // log2(e): softmax via exp2
    float q[NCV_QR][8];
    float o[NCV_QR][8];
    float m[NCV_QR], l[NCV_QR];
    for (int r = 0; r < NCV_QR; ++r) {
        const int qr = min(q0r + r, N - 1);
        const global ushort* qp = qkv + (size_t)qr * (size_t)stride + (size_t)h * 128u + (size_t)lane;
        for (int j = 0; j < 8; ++j) {
            q[r][j] = ncv_bf2f(qp[16 * j]) * qk_scale;
            o[r][j] = 0.0f;
        }
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }

    const global ushort* kb = qkv + (size_t)k_off + (size_t)h * 128u + (size_t)lane;
    const global ushort* vb = qkv + (size_t)v_off + (size_t)h * 128u + (size_t)lane;
    for (int kv = 0; kv < N; ++kv) {
        const global ushort* kp = kb + (size_t)kv * (size_t)stride;
        const global ushort* vp = vb + (size_t)kv * (size_t)stride;
        float kk[8], vv[8];
        for (int j = 0; j < 8; ++j) {
            kk[j] = ncv_bf2f(kp[16 * j]);
            vv[j] = ncv_bf2f(vp[16 * j]);
        }
        for (int r = 0; r < NCV_QR; ++r) {
            float d = 0.0f;
            for (int j = 0; j < 8; ++j) d = fma(q[r][j], kk[j], d);
            const float score = sub_group_reduce_add(d);
            const float new_m = fmax(m[r], score);
            const float alpha = native_exp2(m[r] - new_m);
            const float p = native_exp2(score - new_m);
            m[r] = new_m;
            l[r] = fma(l[r], alpha, p);
            for (int j = 0; j < 8; ++j) o[r][j] = fma(o[r][j], alpha, p * vv[j]);
        }
    }

    for (int r = 0; r < NCV_QR; ++r) {
        const int qr = q0r + r;
        if (qr >= N) break;
        const float inv_l = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
        global ushort* op = O + (size_t)qr * (size_t)(H * 128) + (size_t)h * 128u + (size_t)lane;
        for (int j = 0; j < 8; ++j) op[16 * j] = ncv_f2bf(o[r][j] * inv_l);
    }
}

// 4. SwiGLU: in [N, 2I] = [w1(x) | w3(x)] -> out[n, i] = bf16(bf16(silu(a)) * b).
// Grid: (ceil(I / 128), N, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_swiglu_bf16(
    const global ushort* restrict in,
    global ushort*       restrict out,
    const int N, const int I
) {
    const int i = (int)get_global_id(0);
    const int n = (int)get_group_id(1);
    if (i >= I || n >= N) return;
    const size_t base = (size_t)n * (size_t)(2 * I);
    const float a = ncv_bf2f(in[base + (size_t)i]);
    const float b = ncv_bf2f(in[base + (size_t)I + (size_t)i]);
    const float sa = ncv_bfr(a / (1.0f + exp(-a)));
    out[(size_t)n * (size_t)I + (size_t)i] = ncv_f2bf(sa * b);
}

// 5. Residual add: x[i] = bf16(x[i] + y[i]) over `count` elements.
// Grid: (ceil(count / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_add_bf16(
    global ushort*       restrict x,
    const global ushort* restrict y,
    const int count
) {
    const int i = (int)get_global_id(0);
    if (i >= count) return;
    x[i] = ncv_f2bf(ncv_bf2f(x[i]) + ncv_bf2f(y[i]));
}

// 6. 2x2 patch merge (torch F.unfold order): src [gh * gw, D] -> dst [(gh/2) * (gw/2), 4D],
//    dst[t, c * 4 + dy * 2 + dx] = src[(2 by + dy) * gw + (2 bx + dx), c].
// Grid: (ceil(D / 128), (gh/2) * (gw/2), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_patch_merge_bf16(
    const global ushort* restrict src,
    global ushort*       restrict dst,
    const int gh, const int gw, const int D
) {
    const int c = (int)get_global_id(0);
    const int t = (int)get_group_id(1);
    const int bw = gw >> 1;
    if (c >= D || t >= (gh >> 1) * bw) return;
    const int by = t / bw;
    const int bx = t - by * bw;
    const size_t r00 = (size_t)(2 * by) * (size_t)gw + (size_t)(2 * bx);
    const size_t r10 = r00 + (size_t)gw;
    const ushort4 v = (ushort4)(src[r00 * (size_t)D + (size_t)c], src[(r00 + 1) * (size_t)D + (size_t)c],
                                src[r10 * (size_t)D + (size_t)c], src[(r10 + 1) * (size_t)D + (size_t)c]);
    ((global uint2*)(dst + (size_t)t * (size_t)(4 * D)))[c] = as_uint2(v);
}

// 7. In-place GELU (tanh approximation) on `count` BF16 elements.
// Grid: (ceil(count / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_gelu_tanh_bf16(
    global ushort* restrict x,
    const int count
) {
    const int i = (int)get_global_id(0);
    if (i >= count) return;
    const float v = ncv_bf2f(x[i]);
    const float t = tanh(0.7978845608028654f * (v + 0.044715f * v * v * v));
    x[i] = ncv_f2bf(0.5f * v * (1.0f + t));
}
