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

// Mode-C 0x3600 (2.50..3.50 bpw, n16 in {40..56} step 2) zero-SLM Horner cubic decoder.
static inline std::array<uint32_t, 8> mode_c_radices(int n8) {
    switch (n8) {
        case 20: return {6, 6, 6, 6, 6, 5, 5, 5};
        case 21: return {6, 6, 6, 6, 6, 6, 6, 6};
        case 22: return {7, 7, 7, 7, 7, 6, 6, 6};
        case 23: return {7, 7, 7, 7, 7, 7, 7, 7};
        case 24: return {8, 8, 8, 8, 8, 8, 8, 8};
        case 25: return {9, 9, 9, 9, 9, 8, 8, 8};
        case 26: return {10, 10, 10, 9, 9, 9, 9, 9};
        case 27: return {11, 11, 10, 10, 10, 10, 10, 10};
        case 28: return {12, 12, 11, 11, 11, 11, 11, 11};
        default: throw std::runtime_error("Unsupported Mode-C n8=" + std::to_string(n8));
    }
}

static inline int8_t horner_0x3600_decode_int8(uint32_t code, uint32_t radix) noexcept {
    const float u = (2.0f * (float)code / (float)(radix - 1u)) - 1.0f;
    const float v = u * (54.0f + 73.0f * (u * u));
    int q = (int)std::nearbyint(v);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return (int8_t)q;
}

static inline uint32_t mode_c_read_word(const uint8_t* slab, size_t bit_pos, int n8, size_t slab_bytes) noexcept {
    const size_t bo = bit_pos >> 3;
    const uint32_t sh = (uint32_t)(bit_pos & 7u);
    const uint32_t b0 = (bo < slab_bytes) ? (uint32_t)slab[bo] : 0u;
    const uint32_t b1 = (bo + 1 < slab_bytes) ? (uint32_t)slab[bo + 1] : 0u;
    const uint32_t b2 = (bo + 2 < slab_bytes) ? (uint32_t)slab[bo + 2] : 0u;
    const uint32_t b3 = (bo + 3 < slab_bytes) ? (uint32_t)slab[bo + 3] : 0u;
    const uint32_t lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t mask = (1u << (uint32_t)n8) - 1u;
    if (n8 <= 24 || sh == 0u) return (lo >> sh) & mask;
    const uint32_t b4 = (bo + 4 < slab_bytes) ? (uint32_t)slab[bo + 4] : 0u;
    return ((lo >> sh) | (b4 << (32u - sh))) & mask;
}

inline void decode_mode_c_to_bf16(const uint8_t* slab, const uint16_t* row_scales_fp16,
                                  size_t rows, size_t cols, int n16, size_t slab_stride,
                                  uint16_t* dst) {
    const int n8 = n16 >> 1;
    const auto radices = mode_c_radices(n8);
    const size_t n_blk8 = cols >> 3;
    float lut[8][12]{};
    for (int i = 0; i < 8; ++i) {
        for (uint32_t c = 0; c < radices[(size_t)i]; ++c) {
            lut[i][c] = (float)horner_0x3600_decode_int8(c, radices[(size_t)i]) * (1.0f / 127.0f);
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        const float sc = fp16_to_f32(row_scales_fp16[r]);
        uint16_t* dr = dst + r * cols;
        for (size_t b = 0; b < n_blk8; ++b) {
            const size_t bit_pos = (r * n_blk8 + b) * (size_t)n8;
            uint32_t rem = mode_c_read_word(slab, bit_pos, n8, slab_stride);
            uint16_t* db = dr + b * 8;
            for (int i = 0; i < 8; ++i) {
                const uint32_t rad = radices[(size_t)i];
                const uint32_t code = rem % rad;
                rem /= rad;
                db[i] = f32_to_bf16_rn(lut[i][code] * sc);
            }
        }
    }
}

} // namespace frk1

enum class Q4Frk1MoeFmt : uint8_t { Nvfp4 = 0, Fp8Row = 1, ModeC = 2 };

struct Q4Frk1MoeLayer {
    bool active = false;
    Q4Frk1MoeFmt gu_fmt = Q4Frk1MoeFmt::Nvfp4, dn_fmt = Q4Frk1MoeFmt::Nvfp4;
    void* gu_w = nullptr; void* gu_s = nullptr;
    size_t gu_w_bytes = 0, gu_s_bytes = 0;
    float gu_sg = 1.0f;
    int gu_n16 = 0, gu_slab_stride = 0;
    void* dn_w = nullptr; void* dn_s = nullptr;
    size_t dn_w_bytes = 0, dn_s_bytes = 0;
    float dn_sg = 1.0f;
    int dn_n16 = 0, dn_slab_stride = 0;
    int E = 0, I = 0, H = 0;
};

} // namespace xe2
