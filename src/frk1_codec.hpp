// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Frank (FRK1) container codecs & zero-copy host-mmap GateRQ 4-bit PLE table for xe-serve.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace xe2 {
namespace frk1 {

static inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); // preserve NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float fp16_to_f32(uint16_t h) noexcept {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static inline const std::array<float, 256>& fp8_e4m3fn_lut() noexcept {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            int sign = (i >> 7) & 1;
            int exp  = (i >> 3) & 0xF;
            int mant = i & 0x7;
            float v = 0.0f;
            if (exp == 15 && mant == 7) {
                v = 0.0f; // NaN -> 0 for safe scale/weight decode
            } else if (exp == 0) {
                v = std::ldexp((float)mant, -9); // subnormal: mant/8 * 2^-6
            } else {
                v = std::ldexp(1.0f + (float)mant * 0.125f, exp - 7);
            }
            t[(size_t)i] = sign ? -v : v;
        }
        return t;
    }();
    return lut;
}

static constexpr float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

inline void decode_fp8_row_to_bf16(const uint8_t* w_fp8, const float* w_scales,
                                   size_t rows, size_t cols, uint16_t* dst) {
    const auto& lut = fp8_e4m3fn_lut();
    for (size_t r = 0; r < rows; ++r) {
        const float sc = w_scales[r];
        const uint8_t* src_r = w_fp8 + r * cols;
        uint16_t* dst_r = dst + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            dst_r[c] = f32_to_bf16_rn(lut[src_r[c]] * sc);
        }
    }
}

inline void decode_nvfp4_to_bf16(const uint8_t* w_packed, const uint8_t* w_scales,
                                 float s_global, size_t rows, size_t cols, uint16_t* dst) {
    const auto& fl = fp8_e4m3fn_lut();
    const size_t half_c = cols >> 1;
    const size_t n_grp  = cols >> 4;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* pr = w_packed + r * half_c;
        const uint8_t* sr = w_scales + r * n_grp;
        uint16_t* dr = dst + r * cols;
        for (size_t g = 0; g < n_grp; ++g) {
            const float sc = fl[sr[g]] * s_global;
            const uint8_t* pg = pr + g * 8;
            uint16_t* dg = dr + g * 16;
            for (size_t b = 0; b < 8; ++b) {
                uint8_t byte = pg[b];
                dg[b * 2]     = f32_to_bf16_rn(kE2M1Lut[byte & 0xFu] * sc);
                dg[b * 2 + 1] = f32_to_bf16_rn(kE2M1Lut[byte >> 4]   * sc);
            }
        }
    }
}

inline void decode_int4_uint4b8_row_to_bf16(const uint8_t* w_packed_row, const uint16_t* w_scales_fp16_row,
                                            size_t cols, size_t group_size, uint16_t* dst) {
    const size_t n_grp = cols / group_size;
    const size_t bytes_per_grp = group_size >> 1;
    for (size_t g = 0; g < n_grp; ++g) {
        const float sc = fp16_to_f32(w_scales_fp16_row[g]);
        uint16_t lut16[16];
        for (int q = 0; q < 16; ++q) lut16[q] = f32_to_bf16_rn((float)(q - 8) * sc);
        const uint8_t* pg = w_packed_row + g * bytes_per_grp;
        uint16_t* dg = dst + g * group_size;
        for (size_t b = 0; b < bytes_per_grp; ++b) {
            const uint8_t byte = pg[b];
            dg[b * 2]     = lut16[byte & 0xFu];
            dg[b * 2 + 1] = lut16[byte >> 4];
        }
    }
}

inline void decode_zipf_mckp_vocab_to_bf16(
    size_t /*vocab*/, size_t hidden,
    const int32_t* perm,
    size_t o0, size_t o1, size_t o2,
    const uint8_t* tier0_w, const float* tier0_sc, bool tier0_is_fp8,
    const uint8_t* tier1_packed, const uint8_t* tier1_scales, float s_global, bool tier1_is_nvfp4, size_t tier1_gs,
    uint16_t* dst_bf16
) {
    const auto& fl = fp8_e4m3fn_lut();
    const size_t nthr = std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()));
    auto run_range = [&](size_t begin, size_t end, auto&& fn) {
        const size_t total = (end > begin) ? (end - begin) : 0;
        if (total == 0) return;
        if (nthr <= 1 || total < 4096) {
            fn(begin, end);
            return;
        }
        const size_t nw = std::min(nthr, (total + 1023) / 1024);
        std::vector<std::thread> ts;
        ts.reserve(nw);
        for (size_t t = 0; t < nw; ++t) {
            const size_t a = begin + (total * t) / nw;
            const size_t b = begin + (total * (t + 1)) / nw;
            ts.emplace_back([a, b, &fn]() { fn(a, b); });
        }
        for (auto& th : ts) th.join();
    };
    // Tier 0: rows [o0..o1) in permuted order -> scatter to perm[idx]
    run_range(o0, o1, [&](size_t a, size_t b) {
        for (size_t i = a; i < b; ++i) {
            const size_t local = i - o0;
            const size_t vrow = (size_t)perm[i];
            uint16_t* dr = dst_bf16 + vrow * hidden;
            if (tier0_is_fp8) {
                const float sc = tier0_sc ? tier0_sc[local] : 1.0f;
                const uint8_t* sr = tier0_w + local * hidden;
                for (size_t c = 0; c < hidden; ++c) dr[c] = f32_to_bf16_rn(fl[sr[c]] * sc);
            } else {
                std::memcpy(dr, tier0_w + local * hidden * 2, hidden * 2);
            }
        }
    });
    // Tier 1: rows [o1..o2)
    const size_t half_h = hidden >> 1;
    const size_t n_grp = hidden / (tier1_is_nvfp4 ? 16 : tier1_gs);
    run_range(o1, o2, [&](size_t a, size_t b) {
        for (size_t i = a; i < b; ++i) {
            const size_t local = i - o1;
            const size_t vrow = (size_t)perm[i];
            uint16_t* dr = dst_bf16 + vrow * hidden;
            if (tier1_is_nvfp4) {
                decode_nvfp4_to_bf16(tier1_packed + local * half_h, tier1_scales + local * n_grp,
                                     s_global, 1, hidden, dr);
            } else {
                const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(tier1_scales) + local * n_grp;
                decode_int4_uint4b8_row_to_bf16(tier1_packed + local * half_h, sc16, hidden, tier1_gs, dr);
            }
        }
    });
}

} // namespace frk1
} // namespace xe2
