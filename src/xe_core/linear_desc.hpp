// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: shared linear weight descriptor and EXL3 super-tile part descriptor.
//
// Extracted so engines and block drafters can carry INT8/XeBit/EXL3 linear metadata
// without pulling in engine-specific model headers. Pure value types: zero vtables,
// zero Level-Zero dependency, zero model-specific identifiers.

#include <cstdint>
#include <type_traits>
#include <vector>

namespace xe2::core {

// Device descriptor for one EXL3 (mul1) projection part (1..3 parts per XeLinear).
struct XeExl3Part {
    int   bits2 = 0;          // 4, 5, 6, 7, 8, 10, 12, 14, 16
    int   K = 0;
    int   N = 0;
    int   col_offset = 0;     // column offset inside parent fused output [0..parent_N)
    void* w_pack = nullptr;   // [(K/128) * (2*bits2), N] uint32 (device)
    void* suh = nullptr;      // [K] fp16 (device)
    void* svh = nullptr;      // [N] fp16 (device)
};
static_assert(std::is_trivially_copyable_v<XeExl3Part>);

// Engine-neutral descriptor for a BF16, XeBit3/4, INT8 (VNNI/g128/had128), or EXL3 linear weight.
struct XeLinear {
    int bits = 16;            // 16 = BF16 [N, K], 4 = XeBit4, 3 = XeBit3, 8 = INT8 (see the two tags below)
    // bits == 8 storage tags, set by the loader and never inferred at launch:
    //   (0, 0)   runtime row-INT8 VNNI: q_pack = VNNI [N/16, K/32, 8, 16], d_row = [N].
    //            Read by the fused VNNI HC kernels and i8 DPAS kernels (xe_linear_is_vnni_row_i8).
    //   (128, 0) int8_g128 checkpoint tensor: q_pack = I8 [N, K] row-major, d_row = F32 [N, K/128].
    //   (0, 128) int8_had128 checkpoint tensor: q_pack = I8 [N, K] row-major (FWHT-128 folded), d_row = F32 [N].
    //   Both checkpoint tiers satisfy xe_linear_is_i8_tier.
    int group_size = 0;
    int had_block = 0;
    void* bf16_w = nullptr;   // [N, K] BF16 (when bits==16)
    void* q_pack = nullptr;   // [K/8, N] or [3*(K/32), N] int32
    void* u_pack = nullptr;   // [K/64, N] uint16
    void* d_row  = nullptr;   // [N] fp32
    void* s_g32  = nullptr;   // [N/16, K/32, 16] BF16 group-32 scales for runtime int8_g32 VNNI HC weights
    void* bias_corr = nullptr;// [N] fp32 or nullptr
    void* signs = nullptr;    // optional Hadamard signs offset (for TP row-slices)
    int K = 0;
    int N = 0;
    bool is_exl3 = false;     // Native EXL3 (mul1) super-tiled weights (bits == 0)
    std::vector<XeExl3Part> exl3_parts;
};

// Checkpoint W8A16 INT8 tensor (int8_g128 or int8_had128).
constexpr bool xe_linear_is_i8_tier(const XeLinear& l) noexcept {
    return l.bits == 8 && l.s_g32 == nullptr && (l.group_size != 0 || l.had_block != 0);
}
// Runtime row-INT8 VNNI weights (must never alias a checkpoint INT8 tier).
constexpr bool xe_linear_is_vnni_row_i8(const XeLinear& l) noexcept {
    return l.bits == 8 && l.group_size == 0 && l.had_block == 0;
}
// Runtime group-32 INT8 VNNI HC weights.
constexpr bool xe_linear_is_vnni_g32_i8(const XeLinear& l) noexcept {
    return l.bits == 8 && l.group_size == 32 && l.had_block == 0 && l.s_g32 != nullptr;
}
constexpr bool xe_linear_is_vnni_hc_i8(const XeLinear& l) noexcept {
    return xe_linear_is_vnni_row_i8(l) || xe_linear_is_vnni_g32_i8(l);
}

}  // namespace xe2::core
