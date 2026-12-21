// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Fused M = 1 Qwen3.5 / Qwen3.8 Gated DeltaNet decode core (128-GRF, 0-spill). The recurrence exists once, here, and
// xe2_ops.cl compiles it twice:
//   qwen3_gdn_decode_core_m1         FP32 S_state rows (default).
//   qwen3_gdn_decode_core_m1_bf16s   BF16-stored rows (XE_GDN_SSTATE=bf16): half the state bytes and traffic, every
//                                    recurrence operation still FP32, the state rounded to BF16 only where it is
//                                    stored, exactly like qwen3_gdn_step_bf16s / qwen4_gdn_step_m8_bf16s /
//                                    qwen4_gdn_wy_recur_c64_bf16s. The output of the step is taken from the FP32 rows
//                                    before that rounding, so M = 1 agrees bit for bit with a verify batch, its commit
//                                    and the chunked prefill.
// There is no include guard on purpose: the including file defines Q3_GDN_CORE_BF16S (or not) around each #include.
#ifdef Q3_GDN_CORE_BF16S
#define Q3_SSTATE_T ushort
#define Q3_GDN_CORE_NAME qwen3_gdn_decode_core_m1_bf16s
#define Q3_SSTATE_LOAD q3_sstate_load_bf16s
#define Q3_SSTATE_STORE q3_sstate_store_bf16s
// State row access of the bf16s build: one 256 B BF16 block per sub-group row, widened to FP32.
inline float8 q3_sstate_load_bf16s(global const ushort* p) {
    return unpack_bf16_8(as_uint4(intel_sub_group_block_read_us8(p)));
}
inline void q3_sstate_store_bf16s(global ushort* p, float8 s) {
    intel_sub_group_block_write_us8(p, intel_convert_bfloat168_as_ushort8(s));
}
#else
#define Q3_SSTATE_T float
#define Q3_GDN_CORE_NAME qwen3_gdn_decode_core_m1
#define Q3_SSTATE_LOAD q3_sstate_load_f32
#define Q3_SSTATE_STORE q3_sstate_store_f32
// State row access of the FP32 build: one 512 B block per sub-group row.
inline float8 q3_sstate_load_f32(global const float* p) {
    return as_float8(intel_sub_group_block_read8((global const uint*)p));
}
inline void q3_sstate_store_f32(global float* p, float8 s) {
    intel_sub_group_block_write8((global uint*)p, as_uint8(s));
}
#endif

__attribute__((intel_reqd_sub_group_size(16)))
kernel void Q3_GDN_CORE_NAME(
    global const ushort* restrict x_in,       // [1, H] BF16 (d_norm_, read when use_vnni_ab != 0)
    global const uint*   restrict w_ab_vnni,  // [2*Hv/16, H/32, 8, 16] uint32 (or dummy)
    global const float*  restrict w_ab_sc,    // [2*Hv] FP32 (or dummy)
    global const ushort* restrict ab_in,      // [1, >=2*Hv] BF16 (read when use_vnni_ab == 0)
    global const ushort* restrict raw_qkvz,   // [1, qkvz_stride] BF16 (d_qkvz_)
    global const ushort* restrict conv_w,     // [C_qkv, 4] BF16 (lw.conv1d_w)
    global ushort*       restrict conv_ring,  // [16, C_qkv] BF16 (lw.conv_ring)
    global const float*  restrict A_log,      // [Hv] FP32
    global const float*  restrict dt_bias,    // [Hv] FP32
    global Q3_SSTATE_T*  restrict S_state,    // [Hv, 128, 128] FP32, or BF16 in the bf16s build
    global const ushort* restrict norm_w,     // [128] BF16 (lw.gdn_norm_w, plain w)
    global ushort*       restrict y_out,      // [1, Hv*128] BF16 (d_gdn_y_)
    global const int*    restrict positions,  // [1] (d_positions_)
    const int H,
    const int Hk,
    const int Hv,
    const int use_vnni_ab,
    const int commit_state,
    const float eps
) {
    const int hv   = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;   // 0..15

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local uint  x_i8_u32[2048] __attribute__((aligned(64))); // up to H = 8192
    local float s_max32[32];
    local float sx_slm;
    local int   slm_ai[16];
    local int   slm_bi[16];
    local float q_slm[128];
    local float k_slm[128];
    local float v_slm[128];
    local float z_slm[128];
    local float o_slm[128];

    // Phase 0 + 1a: optional fused actq8 + INT8 VNNI in_proj_ab (EXL3 checkpoints, H <= 8192, H % 128 == 0)
    if (use_vnni_ab != 0) {
        float lmax = 0.0f;
        for (int i = lid; i < H; i += 512) {
            lmax = fmax(lmax, fabs(bf16_to_f32(x_in[i])));
        }
        lmax = sub_group_reduce_max(lmax);
        if (lane == 0) s_max32[sg] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);

        float amax = s_max32[0];
        #pragma unroll
        for (int i = 1; i < 32; ++i) amax = fmax(amax, s_max32[i]);
        amax = fmax(amax, 1e-12f);
        if (lid == 0) sx_slm = amax / 127.0f;
        const float inv_s = 127.0f / amax;

        const int h_u32 = H >> 2;
        for (int i4 = lid; i4 < h_u32; i4 += 512) {
            const ushort4 xv = vload4((size_t)i4, x_in);
            char4 q4;
            q4.x = (char)(int)rint(clamp(bf16_to_f32(xv.x) * inv_s, -127.0f, 127.0f));
            q4.y = (char)(int)rint(clamp(bf16_to_f32(xv.y) * inv_s, -127.0f, 127.0f));
            q4.z = (char)(int)rint(clamp(bf16_to_f32(xv.z) * inv_s, -127.0f, 127.0f));
            q4.w = (char)(int)rint(clamp(bf16_to_f32(xv.w) * inv_s, -127.0f, 127.0f));
            x_i8_u32[i4] = as_uint(q4);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int is_b   = sg >> 4;
        const int ab_sg  = sg & 15;
        const int col    = is_b * Hv + hv;
        const int nb     = col >> 4;
        const int c_col  = col & 15;
        const int kb_tot = H >> 5;
        const int n_pair = kb_tot >> 1;
        global const uint* w_col = w_ab_vnni + ((long)nb * kb_tot) * 128 + c_col;

        int acc_i = 0;
        for (int kbp = ab_sg; kbp < n_pair; kbp += 16) {
            const int kb = kbp * 2 + (lane >> 3);
            const int r  = lane & 7;
            const uint wu = w_col[(long)kb * 128 + r * 16];
            const uint xu = x_i8_u32[kbp * 16 + lane];
            const char4 x4 = as_char4(xu);
            const char4 w4 = as_char4(wu);
            acc_i += (int)x4.x * (int)w4.x + (int)x4.y * (int)w4.y +
                     (int)x4.z * (int)w4.z + (int)x4.w * (int)w4.w;
        }
        const int sg_sum = sub_group_reduce_add(acc_i);
        if (lane == 0) {
            if (is_b == 0) slm_ai[ab_sg] = sg_sum;
            else           slm_bi[ab_sg] = sg_sum;
        }
    }

    // Phase 1b: causal depthwise conv1d (K = 4) + SiLU + z slice staging
    if (lid < 384) {
        const int pos0  = positions[0];
        const int grp   = lid >> 7;   // 0 = q, 1 = k, 2 = v
        const int d     = lid & 127;
        const int c     = (grp == 0) ? (hk * 128 + d)
                        : (grp == 1) ? (q_dim + hk * 128 + d)
                                     : (2 * q_dim + hv * 128 + d);
        const int cbase = c - lane;
        const ushort4 w4 = ((global const ushort4*)conv_w)[c];
        const ushort r3    = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        const ushort r2    = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        const ushort r1    = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
        const ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + cbase);

        const float p3  = (pos0 >= 3) ? bf16_to_f32(r3) : 0.0f;
        const float p2  = (pos0 >= 2) ? bf16_to_f32(r2) : 0.0f;
        const float p1  = (pos0 >= 1) ? bf16_to_f32(r1) : 0.0f;
        const float cur = bf16_to_f32(cur_b);

        float acc = bf16_to_f32(w4.x) * p3;
        acc = fma(bf16_to_f32(w4.y), p2, acc);
        acc = fma(bf16_to_f32(w4.z), p1, acc);
        acc = fma(bf16_to_f32(w4.w), cur, acc);
        const float y    = acc / (1.0f + exp(-acc));
        const float yb_f = bf16_to_f32(f32_to_bf16(y));
        if (grp == 0)      q_slm[d] = yb_f;
        else if (grp == 1) k_slm[d] = yb_f;
        else               v_slm[d] = yb_f;

        if (commit_state && (grp == 2 || (hv % gqa) == 0)) {
            intel_sub_group_block_write_us(conv_ring + (long)(pos0 & 15) * c_qkv + cbase, cur_b);
        }
    } else {
        const int d     = lid - 384;
        const int zbase = c_qkv + hv * 128 + (d - lane);
        z_slm[d] = bf16_to_f32(intel_sub_group_block_read_us(raw_qkvz + zbase));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2 + 3: 4 FP32 state rows per SG (32 SGs x 4 = 128 rows of S[hv, 128, 128])
    {
        global Q3_SSTATE_T* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
        global Q3_SSTATE_T* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
        global Q3_SSTATE_T* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
        global Q3_SSTATE_T* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
        float8 s0 = Q3_SSTATE_LOAD(sp0);
        float8 s1 = Q3_SSTATE_LOAD(sp1);
        float8 s2 = Q3_SSTATE_LOAD(sp2);
        float8 s3 = Q3_SSTATE_LOAD(sp3);
        const float a_log_v = A_log[hv];
        const float dt_b    = dt_bias[hv];

        const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
        float8 qv = (float8)(
            q_slm[0 * 16 + lane], q_slm[1 * 16 + lane], q_slm[2 * 16 + lane], q_slm[3 * 16 + lane],
            q_slm[4 * 16 + lane], q_slm[5 * 16 + lane], q_slm[6 * 16 + lane], q_slm[7 * 16 + lane]
        );
        const float q_sq = sub_group_reduce_add(q3_gdn_dot8(qv, qv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);

        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        const float k_sq = sub_group_reduce_add(q3_gdn_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float a_val, b_val;
        if (use_vnni_ab != 0) {
            int tot_a = 0, tot_b = 0;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                tot_a += slm_ai[s];
                tot_b += slm_bi[s];
            }
            const float sx = sx_slm;
            a_val = bf16_to_f32(f32_to_bf16((float)tot_a * sx * w_ab_sc[hv]));
            b_val = bf16_to_f32(f32_to_bf16((float)tot_b * sx * w_ab_sc[Hv + hv]));
        } else {
            a_val = bf16_to_f32(ab_in[hv]);
            b_val = bf16_to_f32(ab_in[Hv + hv]);
        }

        const float a_exp = exp(a_log_v);
        const float x_a   = a_val + dt_b;
        const float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        const float dec   = exp(-a_exp * sp);
        const float bet   = 1.0f / (1.0f + exp(-b_val));

        const float vv0 = v_slm[v0 + 0];
        const float vv1 = v_slm[v0 + 1];
        const float vv2 = v_slm[v0 + 2];
        const float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        const float m0 = sub_group_reduce_add(q3_gdn_dot8(s0, kv));
        const float m1 = sub_group_reduce_add(q3_gdn_dot8(s1, kv));
        const float m2 = sub_group_reduce_add(q3_gdn_dot8(s2, kv));
        const float m3 = sub_group_reduce_add(q3_gdn_dot8(s3, kv));
        s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
        s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
        s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
        s3 = fma((float8)((vv3 - m3) * bet), kv, s3);

        const float o0 = sub_group_reduce_add(q3_gdn_dot8(s0, qv));
        const float o1 = sub_group_reduce_add(q3_gdn_dot8(s1, qv));
        const float o2 = sub_group_reduce_add(q3_gdn_dot8(s2, qv));
        const float o3 = sub_group_reduce_add(q3_gdn_dot8(s3, qv));
        if (lane == 0) {
            o_slm[v0 + 0] = bf16_to_f32(f32_to_bf16(o0));
            o_slm[v0 + 1] = bf16_to_f32(f32_to_bf16(o1));
            o_slm[v0 + 2] = bf16_to_f32(f32_to_bf16(o2));
            o_slm[v0 + 3] = bf16_to_f32(f32_to_bf16(o3));
        }
        if (commit_state) {
            Q3_SSTATE_STORE(sp0, s0);
            Q3_SSTATE_STORE(sp1, s1);
            Q3_SSTATE_STORE(sp2, s2);
            Q3_SSTATE_STORE(sp3, s3);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 4: SG 0 executes exact Qwen3.5/3.8 Per-Head Gated RMSNorm (plain norm_w + SiLU gate)
    if (sg != 0) return;
    float ov[8];
    float part = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ov[j] = o_slm[j * 16 + lane];
        const float tj = sub_group_reduce_add(ov[j] * ov[j]);
        if (lane == j) part = tj;
    }
    const float inv_rms = rsqrt(sub_group_reduce_add(part) / 128.0f + eps);
    const ushort8 wb = intel_sub_group_block_read_us8(norm_w);
    ushort yv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float zv     = z_slm[j * 16 + lane];
        const float normed = ov[j] * inv_rms * bf16_to_f32(wb[j]);
        const float gate   = zv / (1.0f + exp(-zv));
        yv[j] = f32_to_bf16(normed * gate);
    }
    intel_sub_group_block_write_us8(y_out + (long)hv * 128, vload8(0, yv));
}

#undef Q3_SSTATE_T
#undef Q3_GDN_CORE_NAME
#undef Q3_SSTATE_LOAD
#undef Q3_SSTATE_STORE
