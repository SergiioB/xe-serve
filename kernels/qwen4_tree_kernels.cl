// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Self-contained BMG-G31 (Xe2) OpenCL kernels for 1-fork speculative verification trees:
// Topology for any M in [4..8] with fork_idx = M - 2:
//   Spine: 0 -> 1 -> ... -> fork_idx - 1      (positions: pos0, pos0+1, ..., pos0+fork_idx-1)
//   Fork:  0 -> fork_idx -> fork_idx + 1      (positions: pos0+1, pos0+2)
// Identical argument ABIs to stock xe-serve kernels so existing launch sites drop in cleanly!

inline float bf16_to_f32(ushort b) {
    return as_float((uint)b << 16);
}
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
inline float q4_dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}

// 1. PLE Dilated Conv (k=4, d=3): uses positions[m] directly; for m >= fork_idx (pos=pos0+1..2),
//    pos - 3, pos - 6, pos - 9 are ALL < pos0 so they read strictly from conv_ring!
kernel void qwen4_ple_dilated_conv_add_tree_bf16(
    global const ushort* restrict gv_in,
    global const ushort* restrict gvn_in,
    global const ushort* restrict conv_w,
    global ushort*       restrict conv_ring,
    global ushort*       restrict hc_state,
    global const int*    restrict positions,
    const int M,
    const int C,
    const int commit_ring,
    const int commit_only
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    const int pos0 = positions[0];
    if (commit_only) {
        for (int m = 0; m < M; ++m) {
            conv_ring[(long)((positions[m]) & 31) * C + c] = gvn_in[(long)m * C + c];
        }
        return;
    }
    const ushort4 w4 = ((global const ushort4*)conv_w)[c];
    const float w0 = bf16_to_f32(w4.x), w1 = bf16_to_f32(w4.y), w2 = bf16_to_f32(w4.z), w3 = bf16_to_f32(w4.w);
    for (int m = 0; m < M; ++m) {
        const int pos = positions[m];
        const int t0 = pos - 9, t1 = pos - 6, t2 = pos - 3;
        const float x0 = (t0 < 0) ? 0.0f : ((t0 >= pos0) ? bf16_to_f32(gvn_in[(long)(t0 - pos0) * C + c])
                                                         : bf16_to_f32(conv_ring[(long)(t0 & 31) * C + c]));
        const float x1 = (t1 < 0) ? 0.0f : ((t1 >= pos0) ? bf16_to_f32(gvn_in[(long)(t1 - pos0) * C + c])
                                                         : bf16_to_f32(conv_ring[(long)(t1 & 31) * C + c]));
        const float x2 = (t2 < 0) ? 0.0f : ((t2 >= pos0) ? bf16_to_f32(gvn_in[(long)(t2 - pos0) * C + c])
                                                         : bf16_to_f32(conv_ring[(long)(t2 & 31) * C + c]));
        const float x3 = bf16_to_f32(gvn_in[(long)m * C + c]);
        const float acc = fma(w3, x3, fma(w2, x2, fma(w1, x1, w0 * x0)));
        const float cv  = acc / (1.0f + exp(-acc));
        const float ple = bf16_to_f32(gv_in[(long)m * C + c]) + cv;
        const long idx = (long)m * C + c;
        hc_state[idx] = f32_to_bf16(bf16_to_f32(hc_state[idx]) + ple);
    }
    if (commit_ring) {
        for (int m = 0; m < M; ++m) {
            conv_ring[(long)((positions[m]) & 31) * C + c] = gvn_in[(long)m * C + c];
        }
    }
}

// 2. GDN Causal Depthwise Conv1d (k=4) + SiLU for 1-fork tree (fork_idx = M - 2)
kernel void qwen4_gdn_conv_silu_tree_m8_bf16(
    global const ushort* restrict raw_in,
    global const ushort* restrict conv_w,
    global ushort*       restrict conv_ring,
    global ushort*       restrict qkv_conv,
    global ushort*       restrict raw_save,
    global const ushort* restrict ab_in,
    global ushort*       restrict ab_save,
    global const int*    restrict positions,
    const int M,
    const int C,
    const int in_stride,
    const int ab_dim,
    const int commit_ring,
    const int save_raw
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    const int m = (int)get_group_id(1);
    const int pos0 = positions[0];
    const int fork_idx = M - 2;

    const ushort4 w4 = ((global const ushort4*)conv_w)[c];
    const float w0 = bf16_to_f32(w4.x), w1 = bf16_to_f32(w4.y), w2 = bf16_to_f32(w4.z), w3 = bf16_to_f32(w4.w);

    const ushort cur_b = raw_in[(long)m * in_stride + c];
    if (save_raw) {
        raw_save[(long)m * C + c] = cur_b;
        if (c < ab_dim) {
            ab_save[(long)m * ab_dim + c] = ab_in[(long)m * ab_dim + c];
        }
    }

    float p3, p2, p1;
    if (m < fork_idx) {
        p3 = (m >= 3) ? bf16_to_f32(raw_in[(long)(m - 3) * in_stride + c])
                      : ((pos0 + m >= 3) ? bf16_to_f32(conv_ring[(long)((pos0 + m - 3) & 15) * C + c]) : 0.0f);
        p2 = (m >= 2) ? bf16_to_f32(raw_in[(long)(m - 2) * in_stride + c])
                      : ((pos0 + m >= 2) ? bf16_to_f32(conv_ring[(long)((pos0 + m - 2) & 15) * C + c]) : 0.0f);
        p1 = (m >= 1) ? bf16_to_f32(raw_in[(long)(m - 1) * in_stride + c])
                      : ((pos0 + m >= 1) ? bf16_to_f32(conv_ring[(long)((pos0 + m - 1) & 15) * C + c]) : 0.0f);
    } else if (m == fork_idx) {
        // Parent is node 0 (pos0), grandparents are ring[pos0-1], ring[pos0-2]
        p1 = bf16_to_f32(raw_in[c]);
        p2 = (pos0 >= 1) ? bf16_to_f32(conv_ring[(long)((pos0 - 1) & 15) * C + c]) : 0.0f;
        p3 = (pos0 >= 2) ? bf16_to_f32(conv_ring[(long)((pos0 - 2) & 15) * C + c]) : 0.0f;
    } else {
        // m == fork_idx + 1: parent is node fork_idx, grandparent is node 0, great-grandparent is ring[pos0-1]
        p1 = bf16_to_f32(raw_in[(long)fork_idx * in_stride + c]);
        p2 = bf16_to_f32(raw_in[c]);
        p3 = (pos0 >= 1) ? bf16_to_f32(conv_ring[(long)((pos0 - 1) & 15) * C + c]) : 0.0f;
    }

    const float cur = bf16_to_f32(cur_b);
    float acc = w0 * p3;
    acc = fma(w1, p2, acc);
    acc = fma(w2, p1, acc);
    acc = fma(w3, cur, acc);
    qkv_conv[(long)m * C + c] = f32_to_bf16(acc / (1.0f + exp(-acc)));
}

// 3. GDN Recurrent Step (M <= 8) for 1-fork tree: saves S after j==0, restores S before j==M-2!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_step_tree_m8_f32(
    global const ushort* restrict qkv_conv,
    global const ushort* restrict ab_in,
    global const float*  restrict A_log,
    global const float*  restrict dt_bias,
    global float*        restrict S_state,
    global ushort*       restrict o_out,
    const int M,
    const int Hk,
    const int Hv,
    const int ab_stride,
    const int commit_state,
    const int write_out
) {
    const int hv   = (int)get_group_id(0);
    const int vblk = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int v0   = vblk * 32 + sg * 4;
    const int hk   = hv / (Hv / Hk);

    const int q_dim = Hk * 128;
    const int k_dim = Hk * 128;
    const int c_qkv = q_dim + k_dim + Hv * 128;
    const int fork_idx = M - 2;

    local float8 q_slm[8][16];
    local float8 k_slm[8][16];
    local float  d_slm[8];
    local float  b_slm[8];
    local ushort v_slm[8][32];
    local float8 s_fork[8][4][16]; // 16 KiB SLM checkpoint of S after node 0

    global uint* sp0 = (global uint*)(S_state + ((long)hv * 128 + v0 + 0) * 128);
    global uint* sp1 = (global uint*)(S_state + ((long)hv * 128 + v0 + 1) * 128);
    global uint* sp2 = (global uint*)(S_state + ((long)hv * 128 + v0 + 2) * 128);
    global uint* sp3 = (global uint*)(S_state + ((long)hv * 128 + v0 + 3) * 128);
    float8 s0 = as_float8(intel_sub_group_block_read8(sp0));
    float8 s1 = as_float8(intel_sub_group_block_read8(sp1));
    float8 s2 = as_float8(intel_sub_group_block_read8(sp2));
    float8 s3 = as_float8(intel_sub_group_block_read8(sp3));
    const float a_exp   = exp(A_log[hv]);
    const float dt_b    = dt_bias[hv];
    const float q_scale = 0.08838834764831845f;

    if (sg < M) {
        global const ushort* row_qkv = qkv_conv + (long)sg * c_qkv;
        ushort8 kp = intel_sub_group_block_read_us8(row_qkv + (long)(q_dim + hk * 128));
        ushort8 qp = write_out ? intel_sub_group_block_read_us8(row_qkv + (long)hk * 128) : (ushort8)(0);
        const int vbase = q_dim + k_dim + hv * 128 + vblk * 32;
        ushort v_lo = row_qkv[vbase + lane];
        ushort v_hi = row_qkv[vbase + lane + 16];
        ushort ab_a = (lane == 0) ? ab_in[(long)sg * ab_stride + hv] : 0;
        ushort ab_b = (lane == 0) ? ab_in[(long)sg * ab_stride + Hv + hv] : 0;

        float8 kv = (float8)(
            bf16_to_f32(kp.s0), bf16_to_f32(kp.s1), bf16_to_f32(kp.s2), bf16_to_f32(kp.s3),
            bf16_to_f32(kp.s4), bf16_to_f32(kp.s5), bf16_to_f32(kp.s6), bf16_to_f32(kp.s7));
        float k_sq = sub_group_reduce_add(q4_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);
        k_slm[sg][lane] = kv;

        if (write_out) {
            float8 qv = (float8)(
                bf16_to_f32(qp.s0), bf16_to_f32(qp.s1), bf16_to_f32(qp.s2), bf16_to_f32(qp.s3),
                bf16_to_f32(qp.s4), bf16_to_f32(qp.s5), bf16_to_f32(qp.s6), bf16_to_f32(qp.s7));
            float q_sq = sub_group_reduce_add(q4_dot8(qv, qv));
            qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
            q_slm[sg][lane] = qv;
        }
        v_slm[sg][lane]      = v_lo;
        v_slm[sg][lane + 16] = v_hi;
        if (lane == 0) {
            float x_a = bf16_to_f32(ab_a) + dt_b;
            float sp  = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
            d_slm[sg] = exp(-a_exp * sp);
            b_slm[sg] = 1.0f / (1.0f + exp(-bf16_to_f32(ab_b)));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int rbase = sg * 4;
    __attribute__((opencl_unroll_hint(1)))
    for (int j = 0; j < M; ++j) {
        if (j == fork_idx) {
            s0 = s_fork[sg][0][lane];
            s1 = s_fork[sg][1][lane];
            s2 = s_fork[sg][2][lane];
            s3 = s_fork[sg][3][lane];
        }
        float8 kv = k_slm[j][lane];
        float dec = d_slm[j];
        float bet = b_slm[j];
        float vv0 = bf16_to_f32(v_slm[j][rbase + 0]);
        float vv1 = bf16_to_f32(v_slm[j][rbase + 1]);
        float vv2 = bf16_to_f32(v_slm[j][rbase + 2]);
        float vv3 = bf16_to_f32(v_slm[j][rbase + 3]);

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float m0 = sub_group_reduce_add(q4_dot8(s0, kv));
        float m1 = sub_group_reduce_add(q4_dot8(s1, kv));
        float m2 = sub_group_reduce_add(q4_dot8(s2, kv));
        float m3 = sub_group_reduce_add(q4_dot8(s3, kv));
        s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
        s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
        s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
        s3 = fma((float8)((vv3 - m3) * bet), kv, s3);

        if (j == 0) {
            s_fork[sg][0][lane] = s0;
            s_fork[sg][1][lane] = s1;
            s_fork[sg][2][lane] = s2;
            s_fork[sg][3][lane] = s3;
        }
        if (write_out) {
            float8 qv = q_slm[j][lane];
            float o0 = sub_group_reduce_add(q4_dot8(s0, qv));
            float o1 = sub_group_reduce_add(q4_dot8(s1, qv));
            float o2 = sub_group_reduce_add(q4_dot8(s2, qv));
            float o3 = sub_group_reduce_add(q4_dot8(s3, qv));
            if (lane == 0) {
                long oo = (long)j * (Hv * 128) + hv * 128 + v0;
                o_out[oo + 0] = f32_to_bf16(o0);
                o_out[oo + 1] = f32_to_bf16(o1);
                o_out[oo + 2] = f32_to_bf16(o2);
                o_out[oo + 3] = f32_to_bf16(o3);
            }
        }
    }
}

// 4. QKV+Gate Norm + RoPE (at positions[m]) + KV Store (at positions[0] + m, no overwrite!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_qkv_gate_norm_rope_store_tree_bf16(
    global const ushort* restrict qkv_gate_in,
    global const int*    restrict positions,
    global const float*  restrict inv_freq,
    global const ushort* restrict q_norm_w,
    global const ushort* restrict k_norm_w,
    global ushort*       restrict q_out,
    global ushort*       restrict gate_out,
    global ushort*       restrict k_cache,
    global ushort*       restrict v_cache,
    const int Hq,
    const int Hkv,
    const float eps
) {
    const int lane = (int)get_sub_group_local_id();
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    if (h >= Hq + Hkv) return;

    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row  = qkv_gate_in + (long)m * row_stride;
    global const ushort* src  = is_q ? (row + (long)h * 512) : (row + (long)Hq * 512 + (long)hk * 256);
    global const ushort* copy = is_q ? (src + 256) : (row + (long)Hq * 512 + (long)(Hkv + hk) * 256);
    global const ushort* nw   = is_q ? q_norm_w : k_norm_w;

    const ushort8 s0 = intel_sub_group_block_read_us8(src);
    const ushort8 s1 = intel_sub_group_block_read_us8(src + 128);
    const ushort8 c0 = intel_sub_group_block_read_us8(copy);
    const ushort8 c1 = intel_sub_group_block_read_us8(copy + 128);
    const ushort8 w0 = intel_sub_group_block_read_us8(nw);
    const ushort8 w1 = intel_sub_group_block_read_us8(nw + 128);
    const uint2 ifq  = intel_sub_group_block_read2((global const uint*)inv_freq);

    const int pos_rope = positions[m];
    const int pos_kv   = positions[0] + m;

    float x[16], w[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = bf16_to_f32(s0[j]); x[8 + j] = bf16_to_f32(s1[j]);
        w[j] = bf16_to_f32(w0[j]); w[8 + j] = bf16_to_f32(w1[j]);
    }
    float sq[8];
    sq[0] = sub_group_reduce_add(fma(x[0], x[0], x[2] * x[2]));
    sq[1] = sub_group_reduce_add(fma(x[1], x[1], x[3] * x[3]));
    #pragma unroll
    for (int g = 2; g < 8; ++g) {
        const uint ie = (uint)((2 * lane) & 15), io = ie + 1u;
        const float e_lo = intel_sub_group_shuffle(x[2 * g], ie), e_hi = intel_sub_group_shuffle(x[2 * g + 1], ie);
        const float o_lo = intel_sub_group_shuffle(x[2 * g], io), o_hi = intel_sub_group_shuffle(x[2 * g + 1], io);
        const float e = (lane < 8) ? e_lo : e_hi;
        const float o = (lane < 8) ? o_lo : o_hi;
        sq[g] = sub_group_reduce_add(fma(e, e, o * o));
    }
    float part = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) part = (lane == g) ? sq[g] : part;
    const float inv_r = rsqrt(sub_group_reduce_add(part) / 256.0f + eps);
    #pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = bf16_to_f32(f32_to_bf16(x[j] * inv_r * (1.0f + w[j])));
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float angle = (float)pos_rope * as_float(ifq[j]);
        const float cs = cos(angle), sn = sin(angle);
        const float a0 = x[j], a1 = x[j + 2];
        x[j]     = fma(a0, cs, -a1 * sn);
        x[j + 2] = fma(a1, cs,  a0 * sn);
    }
    ushort y[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) y[j] = f32_to_bf16(x[j]);

    global ushort* dst;
    global ushort* copy_dst;
    if (is_q) {
        const long off = ((long)m * Hq + h) * 256;
        dst = q_out + off; copy_dst = gate_out + off;
    } else {
        const long off = ((long)pos_kv * Hkv + hk) * 256;
        dst = k_cache + off; copy_dst = v_cache + off;
    }
    intel_sub_group_block_write_us8(dst,       vload8(0, y));
    intel_sub_group_block_write_us8(dst + 128, vload8(1, y));
    intel_sub_group_block_write_us8(copy_dst,       c0);
    intel_sub_group_block_write_us8(copy_dst + 128, c1);
}

// 5. GQA Stage-1 Attention (D=256) for 1-fork tree using exact kv_shift = (pos0 + m) - pos!
#define TREE_PF_DEPTH 2
#define TREE_PF_NVEC  2
#define TREE_PF_LOAD(KB, VB, T_) {                                                                  \
    int kv_t_ = ((T_) <= pos0) ? (T_) : ((T_) + kv_shift);                                          \
    int slot_ = (ring_cap > 0) ? (kv_t_ % ring_cap) : kv_t_;                                        \
    long off_ = ((long)slot_ * Hkv + hkv) * D;                                                      \
    global const uint4* kp_ = (global const uint4*)(k_cache + off_);                                \
    global const uint4* vp_ = (global const uint4*)(v_cache + off_);                                \
    _Pragma("unroll") for (int v = 0; v < TREE_PF_NVEC; ++v) {                                      \
        KB[v] = kp_[v * 16 + lane];                                                                 \
        VB[v] = vp_[v * 16 + lane];                                                                 \
    }                                                                                               \
}
#define TREE_PF_STEP(KB, VB) {                                                                      \
    float dot = 0.0f;                                                                               \
    _Pragma("unroll") for (int v = 0; v < TREE_PF_NVEC; ++v) {                                      \
        uint4 kp = KB[v];                                                                           \
        dot = fma(qv[v].s0, as_float((kp.x & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s1, as_float(kp.x & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s2, as_float((kp.y & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s3, as_float(kp.y & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s4, as_float((kp.z & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s5, as_float(kp.z & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s6, as_float((kp.w & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s7, as_float(kp.w & 0xFFFF0000u),      dot);                                \
    }                                                                                               \
    float sc = sub_group_reduce_add(dot);                                                           \
    float new_m = fmax(m_max, sc);                                                                  \
    float alpha = native_exp2((m_max - new_m) * LOG2E);                                             \
    float beta  = native_exp2((sc - new_m) * LOG2E);                                                \
    _Pragma("unroll") for (int v = 0; v < TREE_PF_NVEC; ++v) {                                      \
        uint4 vp = VB[v];                                                                           \
        float8 vf = (float8)(                                                                       \
            as_float((vp.x & 0xFFFFu) << 16), as_float(vp.x & 0xFFFF0000u),                         \
            as_float((vp.y & 0xFFFFu) << 16), as_float(vp.y & 0xFFFF0000u),                         \
            as_float((vp.z & 0xFFFFu) << 16), as_float(vp.z & 0xFFFF0000u),                         \
            as_float((vp.w & 0xFFFFu) << 16), as_float(vp.w & 0xFFFF0000u));                        \
        ov[v] = fma(ov[v], (float8)(alpha), vf * beta);                                             \
    }                                                                                               \
    l_sum = fma(l_sum, alpha, beta);                                                                \
    m_max = new_m;                                                                                  \
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_bf16_d256_tree_pf(
    global const ushort* restrict q_in,
    global const ushort* restrict k_cache,
    global const ushort* restrict v_cache,
    global const int*    restrict positions,
    global float*        restrict mid_o,
    global float*        restrict mid_ml,
    global ushort*       restrict out_direct,
    const int Hq,
    const int Hkv,
    const int D,
    const int num_splits,
    const int sliding_window,
    const int ring_cap,
    const float scale
) {
    const int sp   = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;

    const int pos0     = positions[0];
    const int pos      = positions[m];
    const int kv_shift = (pos0 + m) - pos; // 0 for spine; fork_idx - 1 for fork nodes!

    int row_splits;
    if (sliding_window > 0) {
        row_splits = (pos < 128) ? 1 : 16;
    } else {
        row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    }
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    const int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    const int t_end   = pos + 1;
    const int total_len = t_end - t_start;
    const int chunk   = (total_len + row_splits - 1) / row_splits;
    const int s0      = t_start + sp * chunk;
    int s1            = s0 + chunk;
    if (s1 > t_end) s1 = t_end;

    float8 qv[TREE_PF_NVEC], ov[TREE_PF_NVEC];
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);
    #pragma unroll
    for (int v = 0; v < TREE_PF_NVEC; ++v) {
        uint4 pk = qptr[v * 16 + lane];
        qv[v] = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)) * scale;
        ov[v] = (float8)(0.0f);
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f, l_sum = 0.0f;
    uint4 kb[TREE_PF_DEPTH][TREE_PF_NVEC], vb[TREE_PF_DEPTH][TREE_PF_NVEC];
    #pragma unroll
    for (int r = 0; r < TREE_PF_DEPTH; ++r) {
        if (s0 + r < s1) TREE_PF_LOAD(kb[r], vb[r], s0 + r);
    }
    for (int t = s0; t < s1; t += TREE_PF_DEPTH) {
        #pragma unroll
        for (int r = 0; r < TREE_PF_DEPTH; ++r) {
            if (t + r < s1) TREE_PF_STEP(kb[r], vb[r]);
            if (t + r + TREE_PF_DEPTH < s1) TREE_PF_LOAD(kb[r], vb[r], t + r + TREE_PF_DEPTH);
        }
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        #pragma unroll
        for (int v = 0; v < TREE_PF_NVEC; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 pk;
            pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            dst[v * 16 + lane] = pk;
        }
    } else {
        long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        #pragma unroll
        for (int v = 0; v < TREE_PF_NVEC; ++v) {
            long vo = base_o + (v * 16 + lane) * 8;
            vstore8(ov[v], 0, mid_o + vo);
        }
        if (lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}
