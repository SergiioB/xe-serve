
// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
// Native Qwen4 Vision (27L ViT + 2x2 Merger) & Interleaved 3D M-RoPE OpenCL Kernels
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
inline float vis_gelu_tanh(float x) {
    float inner = 0.7978845608028654f * x * fma(0.044715f * x, x, 1.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}
inline float vis_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erf(x * 0.7071067811865475f));
}

// 1. Bilinear 48x48 learned pos_embed interpolation + in-place add into hidden [N, D]
//    Patches are in 2x2 spatial-merge block-major order: (bh, bw, mh, mw).
//    Matches Qwen3_5VisionModel (mode="bilinear", align_corners=True, padding="border").
//    Grid: (ceil(D / 128), N, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_pos_embed_add_bf16(
    global ushort*       restrict hidden,    // [N, D] BF16 (in-place += pos_embed)
    global const ushort* restrict pos_table, // [side*side, D] BF16
    const int N,
    const int D,
    const int grid_h,
    const int grid_w,
    const int side
) {
    int d = (int)get_global_id(0);
    int p = (int)get_group_id(1);
    if (d >= D || p >= N) return;

    int blocks_w = grid_w >> 1;
    int mw = p & 1;
    int mh = (p >> 1) & 1;
    int blk = p >> 2;
    int bw = blk % blocks_w;
    int bh = blk / blocks_w;
    int row = (bh << 1) + mh;
    int col = (bw << 1) + mw;

    float src_h = (grid_h > 1) ? ((float)row * (float)(side - 1) / (float)(grid_h - 1)) : 0.0f;
    float src_w = (grid_w > 1) ? ((float)col * (float)(side - 1) / (float)(grid_w - 1)) : 0.0f;
    float fh = floor(src_h);
    float fw = floor(src_w);
    float dh = src_h - fh;
    float dw = src_w - fw;

    int h0 = clamp((int)fh, 0, side - 1);
    int h1 = clamp(h0 + 1,  0, side - 1);
    int w0 = clamp((int)fw, 0, side - 1);
    int w1 = clamp(w0 + 1,  0, side - 1);

    float wh0 = 1.0f - dh, wh1 = dh;
    float ww0 = 1.0f - dw, ww1 = dw;

    float v00 = bf16_to_f32(pos_table[(long)(h0 * side + w0) * D + d]);
    float v01 = bf16_to_f32(pos_table[(long)(h0 * side + w1) * D + d]);
    float v10 = bf16_to_f32(pos_table[(long)(h1 * side + w0) * D + d]);
    float v11 = bf16_to_f32(pos_table[(long)(h1 * side + w1) * D + d]);

    float pe = fma(wh0 * ww0, v00, fma(wh0 * ww1, v01, fma(wh1 * ww0, v10, (wh1 * ww1) * v11)));
    // Match PyTorch: pos_embeds.to(hidden_states.dtype) before adding
    float pe_bf = bf16_to_f32(f32_to_bf16(pe));
    long off = (long)p * D + d;
    hidden[off] = f32_to_bf16(bf16_to_f32(hidden[off]) + pe_bf);
}

// 2. Standard LayerNorm with weight + bias (eps=1e-6), FP32 two-pass mean & variance
//    Grid: (N, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_layernorm_bf16(
    global const ushort* restrict x,    // [N, D] BF16
    global const ushort* restrict w,    // [D] BF16
    global const ushort* restrict b,    // [D] BF16
    global ushort*       restrict out,  // [N, D] BF16
    const int D,
    const float eps
) {
    int row  = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_buf[16];
    // One slot per reduction result: the next pass writes its partial sums to sg_buf[] while slower
    // sub-groups may still be reading the previous result, so a result must not live in sg_buf[0].
    local float sg_res[2];

    global const ushort* xr = x + (long)row * D;
    global ushort*       yr = out + (long)row * D;

    float sum = 0.0f;
    for (int i = lid; i < D; i += 256) {
        sum += bf16_to_f32(xr[i]);
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) sg_buf[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_buf[lane]);
        if (lane == 0) sg_res[0] = t / (float)D;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = sg_res[0];

    float var_sum = 0.0f;
    for (int i = lid; i < D; i += 256) {
        float d = bf16_to_f32(xr[i]) - mean;
        var_sum = fma(d, d, var_sum);
    }
    var_sum = sub_group_reduce_add(var_sum);
    if (lane == 0) sg_buf[sg] = var_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_buf[lane]);
        if (lane == 0) sg_res[1] = rsqrt(t / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_std = sg_res[1];

    for (int i = lid; i < D; i += 256) {
        float norm = (bf16_to_f32(xr[i]) - mean) * inv_std;
        float val  = fma(norm, bf16_to_f32(w[i]), bf16_to_f32(b[i]));
        yr[i] = f32_to_bf16(val);
    }
}

// Preserve the BF16 projection boundary before applying the fused activation or residual.
inline void vis_gemm_store(global ushort* dst, float projected, int epilogue) {
    const ushort rounded = f32_to_bf16(projected);
    const float x = bf16_to_f32(rounded);
    switch (epilogue) {
        case 1: *dst = f32_to_bf16(vis_gelu_tanh(x)); break;
        case 2: *dst = f32_to_bf16(vis_gelu_exact(x)); break;
        case 3: *dst = f32_to_bf16(bf16_to_f32(*dst) + x); break;
        default: *dst = rounded; break;
    }
}

// 3. Bank-Conflict-Free 64x64 XMX BF16 DPAS GEMM + Bias (supports ANY K % 8 == 0, incl. K=4304!)
//    Y[M, N] = A[M, K] @ W[N, K]^T + bias[N]
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_gemm_bf16_bias(
    global const ushort* restrict A,    // [M, K] BF16
    global const ushort* restrict W,    // [N, K] BF16
    global const ushort* restrict bias, // [N] BF16
    global ushort*       restrict Y,    // [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int epilogue
) {
    int n_wg = (int)get_group_id(0) * 64;
    int m_wg = (int)get_group_id(1) * 64;
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int sg_m = sg >> 2;              // 0..1 (32 rows each)
    int sg_n = sg & 3;               // 0..3 (16 cols each)

    local ushort A_slm[64][32];
    local uint   W_slm_t[16][65];

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);

    int l_row0 = lid >> 2; // 0..31
    int l_vec  = lid & 3;  // 0..3 (each uint4 = 8 BF16)
    int rm0 = sg_m * 32;
    int rn  = sg_n * 16 + lane;

    for (int k0 = 0; k0 < K; k0 += 32) {
        int in_k = (k0 + l_vec * 8) < K;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r = l_row0 + p * 32;
            int gm = m_wg + r;
            uint4 av = (gm < M && in_k) ? ((global const uint4*)(A + (long)gm * K + k0))[l_vec] : (uint4)(0u);
            ((local uint4*)&A_slm[r][0])[l_vec] = av;

            int gn = n_wg + r;
            uint4 wv = (gn < N && in_k) ? ((global const uint4*)(W + (long)gn * K + k0))[l_vec] : (uint4)(0u);
            int kp0 = l_vec * 4;
            W_slm_t[kp0 + 0][r] = wv.x;
            W_slm_t[kp0 + 1][r] = wv.y;
            W_slm_t[kp0 + 2][r] = wv.z;
            W_slm_t[kp0 + 3][r] = wv.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int kk = kh * 16;
            int kp = kh * 8;
            int8 b_w = (int8)(
                as_int(W_slm_t[kp + 0][rn]), as_int(W_slm_t[kp + 1][rn]),
                as_int(W_slm_t[kp + 2][rn]), as_int(W_slm_t[kp + 3][rn]),
                as_int(W_slm_t[kp + 4][rn]), as_int(W_slm_t[kp + 5][rn]),
                as_int(W_slm_t[kp + 6][rn]), as_int(W_slm_t[kp + 7][rn])
            );
            short8 a0 = (short8)(
                (short)A_slm[rm0 +  0][kk + lane], (short)A_slm[rm0 +  1][kk + lane],
                (short)A_slm[rm0 +  2][kk + lane], (short)A_slm[rm0 +  3][kk + lane],
                (short)A_slm[rm0 +  4][kk + lane], (short)A_slm[rm0 +  5][kk + lane],
                (short)A_slm[rm0 +  6][kk + lane], (short)A_slm[rm0 +  7][kk + lane]
            );
            short8 a1 = (short8)(
                (short)A_slm[rm0 +  8][kk + lane], (short)A_slm[rm0 +  9][kk + lane],
                (short)A_slm[rm0 + 10][kk + lane], (short)A_slm[rm0 + 11][kk + lane],
                (short)A_slm[rm0 + 12][kk + lane], (short)A_slm[rm0 + 13][kk + lane],
                (short)A_slm[rm0 + 14][kk + lane], (short)A_slm[rm0 + 15][kk + lane]
            );
            short8 a2 = (short8)(
                (short)A_slm[rm0 + 16][kk + lane], (short)A_slm[rm0 + 17][kk + lane],
                (short)A_slm[rm0 + 18][kk + lane], (short)A_slm[rm0 + 19][kk + lane],
                (short)A_slm[rm0 + 20][kk + lane], (short)A_slm[rm0 + 21][kk + lane],
                (short)A_slm[rm0 + 22][kk + lane], (short)A_slm[rm0 + 23][kk + lane]
            );
            short8 a3 = (short8)(
                (short)A_slm[rm0 + 24][kk + lane], (short)A_slm[rm0 + 25][kk + lane],
                (short)A_slm[rm0 + 26][kk + lane], (short)A_slm[rm0 + 27][kk + lane],
                (short)A_slm[rm0 + 28][kk + lane], (short)A_slm[rm0 + 29][kk + lane],
                (short)A_slm[rm0 + 30][kk + lane], (short)A_slm[rm0 + 31][kk + lane]
            );
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_w, c0);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_w, c1);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, b_w, c2);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, b_w, c3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int col = n_wg + rn;
    if (col < N) {
        float bv = bf16_to_f32(bias[col]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_wg + rm0 +      r < M) vis_gemm_store(Y + (long)(m_wg + rm0 +      r) * N + col, c0[r] + bv, epilogue);
            if (m_wg + rm0 +  8 + r < M) vis_gemm_store(Y + (long)(m_wg + rm0 +  8 + r) * N + col, c1[r] + bv, epilogue);
            if (m_wg + rm0 + 16 + r < M) vis_gemm_store(Y + (long)(m_wg + rm0 + 16 + r) * N + col, c2[r] + bv, epilogue);
            if (m_wg + rm0 + 24 + r < M) vis_gemm_store(Y + (long)(m_wg + rm0 + 24 + r) * N + col, c3[r] + bv, epilogue);
        }
    }
}

// 5. Axial 2D RoPE on Q and K + split QKV [N, 3, 16, 72] -> head-major Q, K, V [16, N, 72]
//    Grid: (16, N, 1), Local: (64, 1, 1) (lanes 0..35 active: pair (lid, lid+36))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_rope_2d_bf16(
    global const ushort* restrict qkv,      // [N, 3, 16, 72] BF16
    global const float*  restrict inv_freq, // [18] FP32 (1 / 10000^(2j/36))
    global ushort*       restrict q_out,    // [16, N, 96] BF16
    global ushort*       restrict k_out,    // [16, N, 96] BF16
    global ushort*       restrict v_out,    // [16, 96, padded_n] BF16
    const int N,
    const int grid_h,
    const int grid_w,
    const int padded_n
) {
    int h   = (int)get_group_id(0); // 0..15
    int p   = (int)get_group_id(1); // 0..N-1
    int lid = (int)get_local_id(0); // 0..63
    if (p >= N) return;
    const long dst_off = ((long)h * N + p) * 96;
    if (lid >= 36) {
        if (lid < 60) {
            q_out[dst_off + 72 + lid - 36] = 0;
            k_out[dst_off + 72 + lid - 36] = 0;
        }
        return;
    }

    int blocks_w = grid_w >> 1;
    int mw  = p & 1;
    int mh  = (p >> 1) & 1;
    int blk = p >> 2;
    int bw  = blk % blocks_w;
    int bh  = blk / blocks_w;
    int row = (bh << 1) + mh;
    int col = (bw << 1) + mw;

    int pos = (lid < 18) ? row : col;
    int fi  = (lid < 18) ? lid : (lid - 18);
    float angle = (float)pos * inv_freq[fi];
    float cs = cos(angle);
    float sn = sin(angle);

    long qkv_base = (long)p * 3456;
    global const ushort* qs = qkv + qkv_base + (long)(0 * 16 + h) * 72;
    global const ushort* ks = qkv + qkv_base + (long)(1 * 16 + h) * 72;
    global const ushort* vs = qkv + qkv_base + (long)(2 * 16 + h) * 72;

    float q0 = bf16_to_f32(qs[lid]);
    float q1 = bf16_to_f32(qs[lid + 36]);
    float k0 = bf16_to_f32(ks[lid]);
    float k1 = bf16_to_f32(ks[lid + 36]);

    q_out[dst_off + lid]      = f32_to_bf16(fma(q0, cs, -q1 * sn));
    q_out[dst_off + lid + 36] = f32_to_bf16(fma(q1, cs,  q0 * sn));
    k_out[dst_off + lid]      = f32_to_bf16(fma(k0, cs, -k1 * sn));
    k_out[dst_off + lid + 36] = f32_to_bf16(fma(k1, cs,  k0 * sn));
    const long v_head = (long)h * 96 * padded_n;
    v_out[v_head + (long)lid * padded_n + p] = vs[lid];
    v_out[v_head + (long)(lid + 36) * padded_n + p] = vs[lid + 36];
}

// BF16 XMX tile from xe2_ops.cl's lm_head_bf16_xmx_f32. Each subgroup
// computes 16 rows and 32 columns of A @ W^T with FP32 accumulators.
inline void matmul_tile(global const ushort* A,
                        global const ushort* W,
                        int m, int rows, int col, int cols, int width,
                        private float8 acc[4]) {
    for (int k = 0; k < width; k += 32) {
        ushort block[64];
        intel_sub_group_2d_block_read_16b_32r16x2c(
            (global void*)W, width * 2, cols, width * 2, (int2)(k, col), block);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m < rows) {
            global const uint4* row = (global const uint4*)(A + m * width + k);
            a0 = as_int8((uint8)(row[0], row[1]));
            a1 = as_int8((uint8)(row[2], row[3]));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                as_short8(vload8(i, block)), a0, acc[i]);
            acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                as_short8(vload8(i + 4, block)), a1, acc[i]);
        }
    }
}

inline int tile_column() { return ((int)get_group_id(0) * 4 + get_sub_group_id()) * 32; }
inline int tile_row() { return (int)get_group_id(1) * 16 + get_sub_group_local_id(); }

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_qk_xmx(global const ushort* q, global const ushort* k, global float* scores,
                      int rows, int padded_rows, int start, int batch) {
    const int col = tile_column(), m = tile_row(), head = get_group_id(2);
    if (col >= rows) return;
    float8 acc[4] = {0, 0, 0, 0};
    matmul_tile(q + (head * rows + start) * 96, k + head * rows * 96,
                m, batch, col, rows, 96, acc);
    if (m >= batch) return;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        vstore8(acc[i] * 0.1178511301977579f, i, scores + (head * batch + m) * padded_rows + col);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_softmax_bf16_single(global const float* scores, global ushort* probabilities, global float* reciprocals,
                           int rows, int padded_rows) {
    const int base = (get_group_id(1) * get_num_groups(0) + get_group_id(0)) * padded_rows;
    const int tid = get_local_id(0), lane = get_sub_group_local_id(), subgroup = get_sub_group_id();
    local float reductions[8], max_score;
    float max_local = -INFINITY;
    for (int i = tid; i < rows; i += 128) max_local = fmax(max_local, scores[base + i]);
    max_local = sub_group_reduce_max(max_local);
    if (lane == 0) reductions[subgroup] = max_local;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        max_local = sub_group_reduce_max(lane < 8 ? reductions[lane] : -INFINITY);
        if (lane == 0) max_score = max_local;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (int i = tid; i < padded_rows; i += 128) {
        if (i < rows) {
            const float p = exp(scores[base + i] - max_score);
            sum += p;
            probabilities[base + i] = f32_to_bf16(p);
        } else {
            probabilities[base + i] = 0;
        }
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) reductions[subgroup] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        sum = sub_group_reduce_add(lane < 8 ? reductions[lane] : 0.0f);
        if (lane == 0) reciprocals[base / padded_rows] = 1.0f / sum;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_pv_xmx_bf16_single(global const ushort* probabilities, global const ushort* v,
                      global ushort* out, global const float* reciprocals, int padded_rows, int start, int batch, int heads) {
    const int col = tile_column(), m = tile_row(), head = get_group_id(2);
    if (col >= 72) return;
    float8 acc[4] = {0, 0, 0, 0};
    const int stride = batch * padded_rows;
    matmul_tile(probabilities + head * stride,
                v + head * 96 * padded_rows,
                m, batch, col, 96, padded_rows, acc);
    if (m >= batch) return;
    global ushort* dst = out + ((start + m) * heads + head) * 72 + col;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (col + 8 * i >= 72) break;
        ushort8 val;
        #pragma unroll
        for (int j = 0; j < 8; ++j) val[j] = f32_to_bf16(acc[i][j] * reciprocals[head * batch + m]);
        vstore8(val, i, dst);
    }
}

// 6b. Fused Single-Launch XMX Online-Softmax Bidirectional FlashAttention (D = 72, padded stride 96)
//     Replaces 3 * ceil(N/64) host-looped launches per ViT block (5,184-20,736 launches/image) with
//     1 single launch per block (27 launches/image), zero N x N DRAM score/prob traffic, ~10.2 KiB SLM,
//     and <= 130 GRFs (0 B spill at 256-GRF on bmg_g21 & bmg_g31).
//     Grid: (ceil(N / 64), heads, 1), Local: (128, 1, 1) [8 SGs x 8 query rows/SG = 64 queries/WG]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_sdpa_xmx_bf16(
    global const ushort* restrict Q,        // [heads, N, 96] BF16 (cols 72..95 zeroed)
    global const ushort* restrict K,        // [heads, N, 96] BF16 (cols 72..95 zeroed)
    global const ushort* restrict V,        // [heads, 96, padded_n] BF16 (k >= N zeroed)
    global ushort*       restrict out,      // [N, heads, 72] BF16
    const int N,
    const int padded_n,
    const int heads
) {
    const int q_wg  = (int)get_group_id(0) * 64;
    const int head  = (int)get_group_id(1);
    const int lid   = (int)get_local_id(0);  // 0..127
    const int sg    = lid >> 4;              // 0..7
    const int lane  = lid & 15;              // 0..15
    const int q_sg  = q_wg + sg * 8;

    global const ushort* q_head = Q + (long)head * N * 96;
    global const ushort* k_head = K + (long)head * N * 96;
    global const ushort* v_head = V + (long)head * 96 * padded_n;

    // Preload this SG's 8 query rows across D = 72 (5 x 16 = 80 cols; cols 72..79 are zero in Q)
    #define VIS_LOAD_Q8(DST, KOFF) do {                                                          \
        const int _c = (KOFF) + lane;                                                            \
        (DST) = (short8)(                                                                        \
            (q_sg + 0 < N) ? (short)q_head[(long)(q_sg + 0) * 96 + _c] : (short)0,               \
            (q_sg + 1 < N) ? (short)q_head[(long)(q_sg + 1) * 96 + _c] : (short)0,               \
            (q_sg + 2 < N) ? (short)q_head[(long)(q_sg + 2) * 96 + _c] : (short)0,               \
            (q_sg + 3 < N) ? (short)q_head[(long)(q_sg + 3) * 96 + _c] : (short)0,               \
            (q_sg + 4 < N) ? (short)q_head[(long)(q_sg + 4) * 96 + _c] : (short)0,               \
            (q_sg + 5 < N) ? (short)q_head[(long)(q_sg + 5) * 96 + _c] : (short)0,               \
            (q_sg + 6 < N) ? (short)q_head[(long)(q_sg + 6) * 96 + _c] : (short)0,               \
            (q_sg + 7 < N) ? (short)q_head[(long)(q_sg + 7) * 96 + _c] : (short)0);              \
    } while (0)
    short8 qa0, qa1, qa2, qa3, qa4;
    VIS_LOAD_Q8(qa0, 0);
    VIS_LOAD_Q8(qa1, 16);
    VIS_LOAD_Q8(qa2, 32);
    VIS_LOAD_Q8(qa3, 48);
    VIS_LOAD_Q8(qa4, 64);
    #undef VIS_LOAD_Q8

    // Bank-conflict-free SLM tiles for BK = 32 keys (~10.2 KiB total)
    local uint K_slm[40][33]; // [40 BF16-pairs (80 dims)][32 keys + 1 pad]
    local uint V_slm[16][81]; // [16 key-pairs (32 keys)][80 dims + 1 pad]

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f), o4 = (float8)(0.0f);
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float m4 = -INFINITY, m5 = -INFINITY, m6 = -INFINITY, m7 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;

    const int k_loc  = lid >> 2; // 0..31
    const int v_base = lid & 3;  // 0..3
    const float inv_sqrt_d = 0.1178511301977579f;

    for (int k_base = 0; k_base < N; k_base += 32) {
        // Cooperative coalesced uint4 load of K[k_base..k_base+31, 0..79]
        const int gk = k_base + k_loc;
        global const uint4* krow = (global const uint4*)(k_head + (long)gk * 96);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int v4 = v_base + c * 4;
            if (v4 < 10) {
                const uint4 kv = (gk < N) ? krow[v4] : (uint4)(0u);
                const int p = v4 * 4;
                K_slm[p + 0][k_loc] = kv.x;
                K_slm[p + 1][k_loc] = kv.y;
                K_slm[p + 2][k_loc] = kv.z;
                K_slm[p + 3][k_loc] = kv.w;
            }
        }
        // Cooperative coalesced uint4 load of V[0..79, k_base..k_base+31] (already VNNI-paired along K!)
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int dd = k_loc + c * 32;
            if (dd < 80) {
                const uint4 vv = (dd < 72)
                    ? ((global const uint4*)(v_head + (long)dd * padded_n + k_base))[v_base]
                    : (uint4)(0u);
                const int kp = v_base * 4;
                V_slm[kp + 0][dd] = vv.x;
                V_slm[kp + 1][dd] = vv.y;
                V_slm[kp + 2][dd] = vv.z;
                V_slm[kp + 3][dd] = vv.w;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Q @ K^T via BF16 XMX DPAS -> s_lo (keys k_base+0..15), s_hi (keys k_base+16..31)
        float8 s_lo = (float8)(0.0f);
        float8 s_hi = (float8)(0.0f);
        #define VIS_QK_STEP(QA, KB) do {                                                         \
            const int _p = (KB) * 8;                                                             \
            const int8 _bl = (int8)(                                                             \
                as_int(K_slm[_p + 0][lane]),      as_int(K_slm[_p + 1][lane]),                   \
                as_int(K_slm[_p + 2][lane]),      as_int(K_slm[_p + 3][lane]),                   \
                as_int(K_slm[_p + 4][lane]),      as_int(K_slm[_p + 5][lane]),                   \
                as_int(K_slm[_p + 6][lane]),      as_int(K_slm[_p + 7][lane]));                  \
            s_lo = intel_sub_group_bf16_bf16_matrix_mad_k16((QA), _bl, s_lo);                    \
            const int8 _bh = (int8)(                                                             \
                as_int(K_slm[_p + 0][16 + lane]), as_int(K_slm[_p + 1][16 + lane]),              \
                as_int(K_slm[_p + 2][16 + lane]), as_int(K_slm[_p + 3][16 + lane]),              \
                as_int(K_slm[_p + 4][16 + lane]), as_int(K_slm[_p + 5][16 + lane]),              \
                as_int(K_slm[_p + 6][16 + lane]), as_int(K_slm[_p + 7][16 + lane]));             \
            s_hi = intel_sub_group_bf16_bf16_matrix_mad_k16((QA), _bh, s_hi);                    \
        } while (0)
        VIS_QK_STEP(qa0, 0);
        VIS_QK_STEP(qa1, 1);
        VIS_QK_STEP(qa2, 2);
        VIS_QK_STEP(qa3, 3);
        VIS_QK_STEP(qa4, 4);
        #undef VIS_QK_STEP

        // Online softmax update + rescale O + pack BF16 P tiles for P @ V DPAS
        const int valid_lo = (k_base + lane) < N;
        const int valid_hi = (k_base + 16 + lane) < N;
        short8 pa_lo, pa_hi;
        #define VIS_SOFTMAX_ROW(COMP, MVAR, LVAR) do {                                           \
            const float _sl = valid_lo ? (s_lo.COMP * inv_sqrt_d) : -INFINITY;                   \
            const float _sh = valid_hi ? (s_hi.COMP * inv_sqrt_d) : -INFINITY;                   \
            const float _rm = fmax(sub_group_reduce_max(_sl), sub_group_reduce_max(_sh));        \
            const float _mn = fmax((MVAR), _rm);                                                 \
            const float _al = ((MVAR) > -1e30f) ? exp((MVAR) - _mn) : 0.0f;                      \
            const float _pl = valid_lo ? exp(_sl - _mn) : 0.0f;                                  \
            const float _ph = valid_hi ? exp(_sh - _mn) : 0.0f;                                  \
            const float _tl = sub_group_reduce_add(_pl) + sub_group_reduce_add(_ph);             \
            (LVAR) = fma((LVAR), _al, _tl);                                                      \
            (MVAR) = _mn;                                                                        \
            o0.COMP *= _al; o1.COMP *= _al; o2.COMP *= _al; o3.COMP *= _al; o4.COMP *= _al;      \
            pa_lo.COMP = (short)f32_to_bf16(_pl);                                                \
            pa_hi.COMP = (short)f32_to_bf16(_ph);                                                \
        } while (0)
        VIS_SOFTMAX_ROW(s0, m0, l0);
        VIS_SOFTMAX_ROW(s1, m1, l1);
        VIS_SOFTMAX_ROW(s2, m2, l2);
        VIS_SOFTMAX_ROW(s3, m3, l3);
        VIS_SOFTMAX_ROW(s4, m4, l4);
        VIS_SOFTMAX_ROW(s5, m5, l5);
        VIS_SOFTMAX_ROW(s6, m6, l6);
        VIS_SOFTMAX_ROW(s7, m7, l7);
        #undef VIS_SOFTMAX_ROW

        // P @ V via BF16 XMX DPAS across 5 x 16 = 80 output columns
        #define VIS_PV_STEP(OACC, DOFF) do {                                                     \
            const int _d = (DOFF) + lane;                                                        \
            const int8 _vl = (int8)(                                                             \
                as_int(V_slm[0][_d]), as_int(V_slm[1][_d]),                                      \
                as_int(V_slm[2][_d]), as_int(V_slm[3][_d]),                                      \
                as_int(V_slm[4][_d]), as_int(V_slm[5][_d]),                                      \
                as_int(V_slm[6][_d]), as_int(V_slm[7][_d]));                                     \
            (OACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa_lo, _vl, (OACC));               \
            const int8 _vh = (int8)(                                                             \
                as_int(V_slm[8][_d]),  as_int(V_slm[9][_d]),                                     \
                as_int(V_slm[10][_d]), as_int(V_slm[11][_d]),                                    \
                as_int(V_slm[12][_d]), as_int(V_slm[13][_d]),                                    \
                as_int(V_slm[14][_d]), as_int(V_slm[15][_d]));                                   \
            (OACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa_hi, _vh, (OACC));               \
        } while (0)
        VIS_PV_STEP(o0, 0);
        VIS_PV_STEP(o1, 16);
        VIS_PV_STEP(o2, 32);
        VIS_PV_STEP(o3, 48);
        VIS_PV_STEP(o4, 64);
        #undef VIS_PV_STEP

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Final normalization and BF16 output store to out[q, head, 0..71]
    #define VIS_STORE_ROW(R_OFF, COMP, LVAR) do {                                                \
        const int _qr = q_sg + (R_OFF);                                                          \
        if (_qr < N) {                                                                           \
            const float _inv_l = 1.0f / (LVAR);                                                  \
            global ushort* _dst = out + ((long)_qr * heads + head) * 72;                         \
            _dst[0  + lane] = f32_to_bf16(o0.COMP * _inv_l);                                     \
            _dst[16 + lane] = f32_to_bf16(o1.COMP * _inv_l);                                     \
            _dst[32 + lane] = f32_to_bf16(o2.COMP * _inv_l);                                     \
            _dst[48 + lane] = f32_to_bf16(o3.COMP * _inv_l);                                     \
            if (lane < 8) _dst[64 + lane] = f32_to_bf16(o4.COMP * _inv_l);                       \
        }                                                                                        \
    } while (0)
    VIS_STORE_ROW(0, s0, l0);
    VIS_STORE_ROW(1, s1, l1);
    VIS_STORE_ROW(2, s2, l2);
    VIS_STORE_ROW(3, s3, l3);
    VIS_STORE_ROW(4, s4, l4);
    VIS_STORE_ROW(5, s5, l5);
    VIS_STORE_ROW(6, s6, l6);
    VIS_STORE_ROW(7, s7, l7);
    #undef VIS_STORE_ROW
}

// 7. Qwen4 QSA FullAttn QKV+Gate split + (1+w) QK-RMSNorm + Interleaved 3D M-RoPE [11, 11, 10] + KV Store
//    kv_positions[m]: sequence slot index (0..max_seq-1) for k_cache / v_cache
//    mrope_pos[m*3 + {0,1,2}]: (pos_t, pos_h, pos_w) for interleaved M-RoPE on rotary pairs 0..31!
//    Grid: (Hq + Hkv, M, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_norm_mrope_store_bf16(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict kv_positions,// [M] KV cache slot index
    global const int*    restrict mrope_pos,   // [M * 3] (T, H, W) positions
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global ushort*       restrict k_cache,     // [max_seq, Hkv, 256]
    global ushort*       restrict v_cache,     // [max_seq, Hkv, 256]
    const int Hq,
    const int Hkv,
    const float eps
) {
    int h    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[8];

    int kv_pos = kv_positions[m];
    long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512)
                                    : (row + (long)Hq * 512 + (long)hk * 256);

    int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float x0 = bf16_to_f32(src[idx0]);
    float x1 = bf16_to_f32(src[idx1]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(nw[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(nw[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        // Interleaved M-RoPE [11, 11, 10] across 32 pairs:
        // lid % 3 == 0 -> T (11 pairs: 0,3,...,30)
        // lid % 3 == 1 -> H (11 pairs: 1,4,...,31)
        // lid % 3 == 2 -> W (10 pairs: 2,5,...,29)
        int dim_idx  = lid % 3;
        int rope_pos = mrope_pos[m * 3 + dim_idx];
        float angle  = (float)rope_pos * inv_freq[lid];
        float cs     = cos(angle);
        float sn     = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }

    if (is_q) {
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        qd[idx0] = f32_to_bf16(y0);
        qd[idx1] = f32_to_bf16(y1);
        global const ushort* gs = row + (long)h * 512 + 256;
        global ushort* gd = gate_out + ((long)m * Hq + h) * 256;
        gd[idx0] = gs[idx0];
        gd[idx1] = gs[idx1];
    } else {
        long kv_off = ((long)kv_pos * Hkv + hk) * 256;
        k_cache[kv_off + idx0] = f32_to_bf16(y0);
        k_cache[kv_off + idx1] = f32_to_bf16(y1);
        global const ushort* vs = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        v_cache[kv_off + idx0] = vs[idx0];
        v_cache[kv_off + idx1] = vs[idx1];
    }
}

// QSA indexer: logical KV slots stay separate from the rotary coordinates.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_qk_mrope_bf16(
    global const ushort* restrict iqk_in,    // [M, 640] (4*128 Q + 128 K)
    global const int*    restrict positions, // [M]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict q_ln_w,    // [128] (1+w)
    global ushort*       restrict iq_out,    // [M, 4, 128]
    global ushort*       restrict raw_k_ring,// [64, 128]
    const int M,
    const float eps,
    global const int* restrict mrope // [M, 3]
) {
    int h    = (int)get_group_id(0); // 0..3 = iq, 4 = raw ik ring store
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..63
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int pos = positions[m];
    global const ushort* src = iqk_in + (long)m * 640 + (long)h * 128;

    if (h == 4) {
        if (m < M - 64) return;
        global ushort* dst = raw_k_ring + (long)(pos & 63) * 128;
        dst[2 * lid + 0] = src[2 * lid + 0];
        dst[2 * lid + 1] = src[2 * lid + 1];
        return;
    }

    int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
    float x0 = bf16_to_f32(src[idx0]);
    float x1 = bf16_to_f32(src[idx1]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        int rope_pos = mrope[(long)m * 3 + lid % 3];
        float angle = (float)rope_pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = iq_out + ((long)m * 4 + h) * 128;
    dst[idx0] = f32_to_bf16(y0);
    dst[idx1] = f32_to_bf16(y1);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_pool_mrope_bf16(
    global const ushort* restrict iqk_in,    // [M, 640]
    global const ushort* restrict raw_k_ring,// [64, 128]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict k_ln_w,    // [128] (1+w)
    global ushort*       restrict k_pool,    // [max_groups, 128]
    global const int*    restrict positions, // [M]
    const int M,
    const float eps,
    global const int* restrict mrope, // [M, 3]
    const int prev_t,
    const int prev_h,
    const int prev_w
) {
    int pos0    = positions[0];
    int g_start = pos0 >> 2;
    int g_end   = (pos0 + M) >> 2;
    int g       = g_start + (int)get_group_id(0);
    if (g >= g_end) return;
    int lid  = (int)get_local_id(0); // 0..63
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float m0 = 0.0f, m1 = 0.0f;
    int base_p = g * 4;
    for (int k = 0; k < 4; ++k) {
        int p = base_p + k;
        global const ushort* src = (p >= pos0)
            ? (iqk_in + (long)(p - pos0) * 640 + 512)
            : (raw_k_ring + (long)(p & 63) * 128);
        m0 += bf16_to_f32(src[idx0]);
        m1 += bf16_to_f32(src[idx1]);
    }
    float x0 = bf16_to_f32(f32_to_bf16(m0 * 0.25f));
    float x1 = bf16_to_f32(f32_to_bf16(m1 * 0.25f));

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        // The first group can start before this batch. Its coordinates arrive as scalars.
        int axis = lid % 3;
        int rope_pos = (base_p >= pos0) ? mrope[(long)(base_p - pos0) * 3 + axis]
                                      : (axis == 0 ? prev_t : (axis == 1 ? prev_h : prev_w));
        float angle = (float)rope_pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = k_pool + (long)g * 128;
    dst[idx0] = f32_to_bf16(y0);
    dst[idx1] = f32_to_bf16(y1);
}

// Pointer variant of qwen4_qsa_indexer_pool_mrope_bf16: the previous-token (t,h,w) coordinates
// arrive through a device pointer so event-gated recorded graphs can update them with an H2D
// copy without re-recording. Bit-exact with the scalar variant when prev_mrope holds the same
// values. Launch contract: local=64, grid.x = number of 4-token groups covered by the batch
// (same as the scalar kernel).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_pool_mrope_ptr_bf16(
    global const ushort* restrict iqk_in,    // [M, 640]
    global const ushort* restrict raw_k_ring,// [64, 128]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict k_ln_w,    // [128] (1+w)
    global ushort*       restrict k_pool,    // [max_groups, 128]
    global const int*    restrict positions, // [M]
    const int M,
    const float eps,
    global const int* restrict mrope,        // [M, 3]
    global const int* restrict prev_mrope    // [3] (prev_t, prev_h, prev_w)
) {
    int pos0    = positions[0];
    int g_start = pos0 >> 2;
    int g_end   = (pos0 + M) >> 2;
    int g       = g_start + (int)get_group_id(0);
    if (g >= g_end) return;
    int lid  = (int)get_local_id(0); // 0..63
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float m0 = 0.0f, m1 = 0.0f;
    int base_p = g * 4;
    for (int k = 0; k < 4; ++k) {
        int p = base_p + k;
        global const ushort* src = (p >= pos0)
            ? (iqk_in + (long)(p - pos0) * 640 + 512)
            : (raw_k_ring + (long)(p & 63) * 128);
        m0 += bf16_to_f32(src[idx0]);
        m1 += bf16_to_f32(src[idx1]);
    }
    float x0 = bf16_to_f32(f32_to_bf16(m0 * 0.25f));
    float x1 = bf16_to_f32(f32_to_bf16(m1 * 0.25f));

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        // The first group can start before this batch. Its coordinates arrive via prev_mrope.
        int axis = lid % 3;
        int rope_pos = (base_p >= pos0) ? mrope[(long)(base_p - pos0) * 3 + axis]
                                      : prev_mrope[axis];
        float angle = (float)rope_pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = k_pool + (long)g * 128;
    dst[idx0] = f32_to_bf16(y0);
    dst[idx1] = f32_to_bf16(y1);
}
