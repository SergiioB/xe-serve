// Redesigned proper dot product reduction for H=2048
// Uses two-kernel approach: compute dot products, then apply subtraction

// Kernel 1: Compute dot products using atomic operations
kernel void qwen4_compute_dot_products_atomic(
    global const ushort* restrict mixed,    // [M, H] BF16
    global const ushort* restrict cvec,     // [H] BF16 control vector
    global float* restrict dot_products,    // [M] output
    const int H
) {
    int m = get_global_id(0);
    int d = get_global_id(0);
    
    if (d >= H) return;
    
    float act = bf16_to_f32(mixed[(long)m * H + d]);
    float vec = bf16_to_f32(cvec[d]);
    
    float partial = act * vec;
    
    // Use atomic add to accumulate across all threads
    atomic_add(&dot_products[m], partial);
}

// Kernel 2: Apply subtraction using precomputed dot products
kernel void qwen4_apply_subtraction_with_dot(
    global ushort* restrict mixed,          // [M, H] in-place
    global const ushort* restrict cvec,     // [H] BF16 control vector
    global const float* restrict dot_products, // [M] precomputed
    const float scale,
    const int H
) {
    int m = get_global_id(0);
    int d = get_global_id(0);
    
    if (d >= H) return;
    
    float act = bf16_to_f32(mixed[(long)m * H + d]);
    float vec = bf16_to_f32(cvec[d]);
    float dot = dot_products[m];
    
    // Subtract scaled projection: h - s * (h·v) * v
    float result = act - scale * dot * vec;
    
    mixed[(long)m * H + d] = f32_to_bf16(result);
}
