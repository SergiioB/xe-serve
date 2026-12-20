// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Glue kernels of the NemoChonk EXL3 expert path. The projections themselves run in qwen4_exl3.cl.

#ifdef cl_ext_float_atomics
#pragma OPENCL EXTENSION cl_ext_float_atomics : enable
#endif
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable

inline void ncx3_atomic_add_f32(global float* addr, float val) {
#if defined(__opencl_c_ext_fp32_global_atomic_add)
    atomic_fetch_add_explicit((volatile global atomic_float*)addr, val, memory_order_relaxed, memory_scope_device);
#else
    volatile global atomic_uint* u = (volatile global atomic_uint*)addr;
    uint expected = atomic_load_explicit(u, memory_order_relaxed, memory_scope_device);
    while (!atomic_compare_exchange_weak_explicit(u, &expected, as_uint(as_float(expected) + val), memory_order_relaxed,
                                                  memory_order_relaxed, memory_scope_device)) {}
#endif
}

// Lat[PairTok[p]] += W[PairMk[p]] * Y[p] for the sorted pairs of one wide-prefill batch.
// Grid: (ceil(L / 16), P, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_accum_lat_f32(
    global const ushort* restrict Y,        // [P, L] BF16
    global const int*    restrict PairTok,  // [P]
    global const int*    restrict PairMk,   // [P]
    global const float*  restrict W,        // [M * top_k]
    global float*        restrict Lat,      // [M, L]
    const int P, const int L
) {
    const int p = (int)get_group_id(1);
    const int col = (int)get_group_id(0) * 16 + (int)get_sub_group_local_id();
    if (p >= P || col >= L) return;
    const float v = W[PairMk[p]] * intel_convert_as_bfloat16_float(Y[(long)p * L + col]);
    ncx3_atomic_add_f32(Lat + (long)PairTok[p] * L + col, v);
}
