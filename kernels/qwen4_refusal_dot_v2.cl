// Two-kernel approach without atomics
// Kernel 1: Compute partial products and write to temp buffer
kernel void qwen4_compute_partials(
    global const ushort* restrict mixed,
    global const ushort* restrict cvec,
    global float* restrict partials,  // [M, H] temp buffer
    const int H
) {
    int m = get_global_id(0);
    int d = get_global_id(0);
    
    if (d >= H) return;
    
    float act = bf16_to_f32(mixed[(long)m * H + d]);
    float vec = bf16_to_f32(cvec[d]);
    
    partials[(long)m * H + d] = act * vec;
}

// Kernel 2: Reduce partials to dot products using sub_group_reduce_add
kernel void qwen4_reduce_partials(
    global const float* restrict partials,  // [M, H]
    global float* restrict dot_products,    // [M] output
    const int H
) {
    int m = get_global_id(0);
    int d = get_global_id(0);
    
    if (d >= H) return;
    
    float partial = partials[(long)m * H + d];
    
    // Intra-warp reduction
    float warp_sum = sub_group_reduce_add(partial);
    
    // Inter-warp reduction via local memory
    int local_id = get_local_id(0);
    int sub_group_id = local_id / get_sub_group_size();
    int lane_id = local_id % get_sub_group_size();
    
    local float sg_sums[256];
    
    if (lane_id == 0) {
        sg_sums[sub_group_id] = warp_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    
    // Thread 0 reduces across sub-groups
    if (local_id == 0) {
        float dot = 0.0f;
        int num_sg = get_num_sub_groups();
        for (int i = 0; i < num_sg; i++) {
            dot += sg_sums[i];
        }
        dot_products[m] = dot;
    }
}

// Kernel 3: Apply subtraction
kernel void qwen4_apply_with_dot(
    global ushort* restrict mixed,
    global const ushort* restrict cvec,
    global const float* restrict dot_products,
    const float scale,
    const int H
) {
    int m = get_global_id(0);
    int d = get_global_id(0);
    
    if (d >= H) return;
    
    float act = bf16_to_f32(mixed[(long)m * H + d]);
    float vec = bf16_to_f32(cvec[d]);
    float dot = dot_products[m];
    
    float result = act - scale * dot * vec;
    mixed[(long)m * H + d] = f32_to_bf16(result);
}
