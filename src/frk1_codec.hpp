// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Frank (FRK1) container codecs & zero-copy host-mmap GateRQ 4-bit PLE table for xe-serve.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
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
        case 12: return {3, 3, 3, 3, 3, 3, 2, 2};
        case 14: return {4, 4, 4, 3, 3, 3, 3, 3};
        case 15: return {4, 4, 4, 4, 4, 3, 3, 3};
        case 16: return {4, 4, 4, 4, 4, 4, 4, 4};
        case 17: return {5, 5, 5, 4, 4, 4, 4, 4};
        case 18: return {5, 5, 5, 5, 5, 4, 4, 4};
        case 19: return {5, 5, 5, 5, 5, 5, 5, 5};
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

inline void decode_mode_c_slice_to_f32(const uint8_t* slab_base, size_t total_slab_bytes,
                                       const uint16_t* row_scales_fp16, size_t total_rows,
                                       size_t row0, size_t n_rows, size_t rows_per_slab,
                                       size_t cols, int n16, size_t slab_stride, float* dst) {
    if (n_rows == 0) return;
    if (row0 + n_rows > total_rows || rows_per_slab == 0 || slab_stride == 0) {
        throw std::runtime_error("decode_mode_c_slice_to_f32: row range or slab geometry out of bounds");
    }
    const size_t max_expert = (row0 + n_rows - 1u) / rows_per_slab;
    if ((max_expert + 1u) * slab_stride > total_slab_bytes) {
        throw std::runtime_error("decode_mode_c_slice_to_f32: slab payload buffer smaller than expert stride");
    }
    const int n8 = n16 >> 1;
    const auto radices = mode_c_radices(n8);
    const size_t n_blk8 = cols >> 3;
    float lut[8][12]{};
    for (int i = 0; i < 8; ++i) {
        for (uint32_t c = 0; c < radices[(size_t)i]; ++c) {
            lut[i][c] = (float)horner_0x3600_decode_int8(c, radices[(size_t)i]) * (1.0f / 127.0f);
        }
    }
    for (size_t i = 0; i < n_rows; ++i) {
        const size_t flat_r = row0 + i;
        const size_t exp_idx = flat_r / rows_per_slab;
        const size_t local_r = flat_r % rows_per_slab;
        const uint8_t* slab = slab_base + exp_idx * slab_stride;
        const float sc = fp16_to_f32(row_scales_fp16[flat_r]);
        float* dr = dst + i * cols;
        for (size_t b = 0; b < n_blk8; ++b) {
            const size_t bit_pos = (local_r * n_blk8 + b) * (size_t)n8;
            uint32_t rem = mode_c_read_word(slab, bit_pos, n8, slab_stride);
            float* db = dr + b * 8;
            for (int k = 0; k < 8; ++k) {
                const uint32_t rad = radices[(size_t)k];
                const uint32_t code = rem % rad;
                rem /= rad;
                db[k] = lut[k][code] * sc;
            }
        }
    }
}

inline void decode_mode_c_to_f32(const uint8_t* slab, const uint16_t* row_scales_fp16,
                                 size_t rows, size_t cols, int n16, size_t slab_stride,
                                 float* dst) {
    decode_mode_c_slice_to_f32(slab, slab_stride, row_scales_fp16, rows, 0, rows, rows, cols, n16, slab_stride, dst);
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

// Mode-M MXFP4 (4.25 bpw) & MXFP6-E3M2 (6.25 bpw) with block-local H_32 + UE8M0 scales.
static inline float ue8m0_to_f32(uint8_t code) noexcept {
    if (code == 255u) return 0.0f;
    return std::ldexp(1.0f, (int)code - 127);
}

static inline const std::array<float, 64>& e3m2_lut() noexcept {
    static const std::array<float, 64> lut = []() {
        std::array<float, 64> t{};
        for (int c = 0; c < 32; ++c) {
            const int exp = (c >> 2) & 0x7;
            const int mant = c & 0x3;
            const float v = (exp == 0)
                ? ((float)mant * 0.25f) * 0.25f
                : (1.0f + (float)mant * 0.25f) * std::ldexp(1.0f, exp - 3);
            t[(size_t)c] = v;
            t[(size_t)(c + 32)] = -v;
        }
        return t;
    }();
    return lut;
}

static inline float mxfp_block_sign(size_t elem_idx, int64_t rot_seed) noexcept {
    if (rot_seed == 0) return 1.0f;
    uint64_t z = (uint64_t)((int64_t)elem_idx + rot_seed * 0x9E3779B9LL) & 0x7FFFFFFFFFFFFFFFULL;
    z = ((z ^ (z >> 16)) * 0x45D9F3BULL) & 0x7FFFFFFFFFFFFFFFULL;
    z = ((z ^ (z >> 16)) * 0x45D9F3BULL) & 0x7FFFFFFFFFFFFFFFULL;
    z = z ^ (z >> 16);
    return (z & 1ULL) ? 1.0f : -1.0f;
}

static inline void hadamard32_inplace(float* v) noexcept {
    for (int stage = 0; stage < 5; ++stage) {
        const int stride = 1 << stage;
        for (int base = 0; base < 32; base += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const float a = v[base + j];
                const float b = v[base + stride + j];
                v[base + j] = a + b;
                v[base + stride + j] = a - b;
            }
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663689f;
    for (int i = 0; i < 32; ++i) v[i] *= kInvSqrt32;
}

inline void decode_mxfp4_h32_to_f32(const uint8_t* w_packed, const uint8_t* w_scales,
                                    int64_t rot_seed, size_t rows, size_t cols, float* dst) {
    if ((cols & 31u) != 0) throw std::runtime_error("MODE_M_MXFP4_H32 requires cols % 32 == 0");
    const size_t half_c = cols >> 1;
    const size_t n_blk = cols >> 5;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* pr = w_packed + r * half_c;
        const uint8_t* sr = w_scales + r * n_blk;
        float* dr = dst + r * cols;
        for (size_t g = 0; g < n_blk; ++g) {
            const float sc = ue8m0_to_f32(sr[g]);
            const uint8_t* pg = pr + g * 16;
            float blk[32];
            for (size_t b = 0; b < 16; ++b) {
                const uint8_t byte = pg[b];
                blk[b * 2]     = kE2M1Lut[byte & 0xFu] * sc;
                blk[b * 2 + 1] = kE2M1Lut[byte >> 4]   * sc;
            }
            if (rot_seed != 0) {
                hadamard32_inplace(blk);
                const size_t base_idx = g * 32;
                for (size_t i = 0; i < 32; ++i) blk[i] *= mxfp_block_sign(base_idx + i, rot_seed);
            }
            std::memcpy(dr + g * 32, blk, sizeof(blk));
        }
    }
}

inline void decode_mxfp4_h32_to_bf16(const uint8_t* w_packed, const uint8_t* w_scales,
                                     int64_t rot_seed, size_t rows, size_t cols, uint16_t* dst) {
    if ((cols & 31u) != 0) throw std::runtime_error("MODE_M_MXFP4_H32 requires cols % 32 == 0");
    const size_t half_c = cols >> 1;
    const size_t n_blk = cols >> 5;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* pr = w_packed + r * half_c;
        const uint8_t* sr = w_scales + r * n_blk;
        uint16_t* dr = dst + r * cols;
        for (size_t g = 0; g < n_blk; ++g) {
            const float sc = ue8m0_to_f32(sr[g]);
            const uint8_t* pg = pr + g * 16;
            float blk[32];
            for (size_t b = 0; b < 16; ++b) {
                const uint8_t byte = pg[b];
                blk[b * 2]     = kE2M1Lut[byte & 0xFu] * sc;
                blk[b * 2 + 1] = kE2M1Lut[byte >> 4]   * sc;
            }
            if (rot_seed != 0) {
                hadamard32_inplace(blk);
                const size_t base_idx = g * 32;
                for (size_t i = 0; i < 32; ++i) blk[i] *= mxfp_block_sign(base_idx + i, rot_seed);
            }
            uint16_t* dg = dr + g * 32;
            for (size_t i = 0; i < 32; ++i) dg[i] = f32_to_bf16_rn(blk[i]);
        }
    }
}

inline void decode_mxfp6_h32_to_f32(const uint8_t* w_packed, const uint8_t* w_scales,
                                    int64_t rot_seed, size_t rows, size_t cols, float* dst) {
    if ((cols & 31u) != 0) throw std::runtime_error("MODE_M_MXFP6_H32 requires cols % 32 == 0");
    const auto& lut = e3m2_lut();
    const size_t packed_c = (cols * 3u) >> 2;
    const size_t n_blk = cols >> 5;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* pr = w_packed + r * packed_c;
        const uint8_t* sr = w_scales + r * n_blk;
        float* dr = dst + r * cols;
        for (size_t g = 0; g < n_blk; ++g) {
            const float sc = ue8m0_to_f32(sr[g]);
            const uint8_t* pg = pr + g * 24;
            float blk[32];
            for (size_t q = 0; q < 8; ++q) {
                const uint8_t b0 = pg[q * 3 + 0];
                const uint8_t b1 = pg[q * 3 + 1];
                const uint8_t b2 = pg[q * 3 + 2];
                const uint8_t c0 = b0 & 0x3Fu;
                const uint8_t c1 = (uint8_t)(((b0 >> 6) & 0x03u) | ((b1 & 0x0Fu) << 2));
                const uint8_t c2 = (uint8_t)(((b1 >> 4) & 0x0Fu) | ((b2 & 0x03u) << 4));
                const uint8_t c3 = (b2 >> 2) & 0x3Fu;
                blk[q * 4 + 0] = lut[c0] * sc;
                blk[q * 4 + 1] = lut[c1] * sc;
                blk[q * 4 + 2] = lut[c2] * sc;
                blk[q * 4 + 3] = lut[c3] * sc;
            }
            if (rot_seed != 0) {
                hadamard32_inplace(blk);
                const size_t base_idx = g * 32;
                for (size_t i = 0; i < 32; ++i) blk[i] *= mxfp_block_sign(base_idx + i, rot_seed);
            }
            std::memcpy(dr + g * 32, blk, sizeof(blk));
        }
    }
}

inline void decode_mxfp6_h32_to_bf16(const uint8_t* w_packed, const uint8_t* w_scales,
                                     int64_t rot_seed, size_t rows, size_t cols, uint16_t* dst) {
    if ((cols & 31u) != 0) throw std::runtime_error("MODE_M_MXFP6_H32 requires cols % 32 == 0");
    const auto& lut = e3m2_lut();
    const size_t packed_c = (cols * 3u) >> 2;
    const size_t n_blk = cols >> 5;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* pr = w_packed + r * packed_c;
        const uint8_t* sr = w_scales + r * n_blk;
        uint16_t* dr = dst + r * cols;
        for (size_t g = 0; g < n_blk; ++g) {
            const float sc = ue8m0_to_f32(sr[g]);
            const uint8_t* pg = pr + g * 24;
            float blk[32];
            for (size_t q = 0; q < 8; ++q) {
                const uint8_t b0 = pg[q * 3 + 0];
                const uint8_t b1 = pg[q * 3 + 1];
                const uint8_t b2 = pg[q * 3 + 2];
                const uint8_t c0 = b0 & 0x3Fu;
                const uint8_t c1 = (uint8_t)(((b0 >> 6) & 0x03u) | ((b1 & 0x0Fu) << 2));
                const uint8_t c2 = (uint8_t)(((b1 >> 4) & 0x0Fu) | ((b2 & 0x03u) << 4));
                const uint8_t c3 = (b2 >> 2) & 0x3Fu;
                blk[q * 4 + 0] = lut[c0] * sc;
                blk[q * 4 + 1] = lut[c1] * sc;
                blk[q * 4 + 2] = lut[c2] * sc;
                blk[q * 4 + 3] = lut[c3] * sc;
            }
            if (rot_seed != 0) {
                hadamard32_inplace(blk);
                const size_t base_idx = g * 32;
                for (size_t i = 0; i < 32; ++i) blk[i] *= mxfp_block_sign(base_idx + i, rot_seed);
            }
            uint16_t* dg = dr + g * 32;
            for (size_t i = 0; i < 32; ++i) dg[i] = f32_to_bf16_rn(blk[i]);
        }
    }
}

inline void decode_fp8_row_to_f32(const uint8_t* w_fp8, const float* w_scales,
                                  size_t rows, size_t cols, float* dst) {
    const auto& lut = fp8_e4m3fn_lut();
    for (size_t r = 0; r < rows; ++r) {
        const float sc = w_scales[r];
        const uint8_t* src_r = w_fp8 + r * cols;
        float* dst_r = dst + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            dst_r[c] = lut[src_r[c]] * sc;
        }
    }
}

inline void decode_nvfp4_to_f32(const uint8_t* w_packed, const uint8_t* w_scales,
                                float s_global, size_t rows, size_t cols, float* dst) {
    const auto& fl = fp8_e4m3fn_lut();
    const size_t half_c = cols >> 1;
    const size_t n_grp = cols >> 4;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* pr = w_packed + r * half_c;
        const uint8_t* sr = w_scales + r * n_grp;
        float* dr = dst + r * cols;
        for (size_t g = 0; g < n_grp; ++g) {
            const float sc = fl[sr[g]] * s_global;
            const uint8_t* pg = pr + g * 8;
            float* dg = dr + g * 16;
            for (size_t b = 0; b < 8; ++b) {
                const uint8_t byte = pg[b];
                dg[b * 2]     = kE2M1Lut[byte & 0xFu] * sc;
                dg[b * 2 + 1] = kE2M1Lut[byte >> 4]   * sc;
            }
        }
    }
}

static inline uint8_t quantize_f32_to_e2m1(float x) noexcept {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = std::fabs(x);
    uint8_t mag = 0;
    if (ax >= 5.0f) mag = 7;
    else if (ax >= 3.5f) mag = 6;
    else if (ax > 2.5f) mag = 5;
    else if (ax >= 1.75f) mag = 4;
    else if (ax > 1.25f) mag = 3;
    else if (ax >= 0.75f) mag = 2;
    else if (ax > 0.25f) mag = 1;
    else mag = 0;
    return (mag == 0u) ? 0u : (uint8_t)(sign | mag);
}

static inline uint8_t f32_to_e4m3fn_non_nan(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 24) & 0x80u;
    float a = std::fabs(x);
    if (!(a > 0.0f)) return (uint8_t)sign;
    if (a > 448.0f) a = 448.0f;
    if (a < 0.015625f) {
        const uint32_t m = std::min<uint32_t>(7u, (uint32_t)std::nearbyint(a * 512.0f));
        return (uint8_t)(sign | m);
    }
    uint32_t b = 0;
    std::memcpy(&b, &a, 4);
    const uint32_t r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint32_t e = (r >> 23) - 120u;
    uint32_t m = (r >> 20) & 7u;
    if (e >= 15u && m >= 7u) { e = 15u; m = 6u; } // never emit E4M3 NaN (0x7F/0xFF)
    return (uint8_t)(sign | (e << 3) | m);
}

static inline uint8_t pow2_ceil_ue8m0(float v) noexcept {
    if (!(v > 0.0f)) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t bits = (u + 0x007FFFFFu) & 0x7F800000u;
    const uint32_t exp = bits >> 23;
    return (uint8_t)(exp > 254u ? 254u : exp);
}

inline void encode_f32_to_mxfp4(const float* src, size_t rows, size_t cols,
                                uint8_t* dst_packed, uint8_t* dst_scales) {
    if ((cols & 31u) != 0) throw std::runtime_error("encode_f32_to_mxfp4 requires cols % 32 == 0");
    const size_t half_c = cols >> 1;
    const size_t n_blk = cols >> 5;
    for (size_t r = 0; r < rows; ++r) {
        const float* sr = src + r * cols;
        uint8_t* dp = dst_packed + r * half_c;
        uint8_t* ds = dst_scales + r * n_blk;
        for (size_t g = 0; g < n_blk; ++g) {
            const float* sg = sr + g * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float av = std::fabs(sg[i]);
                if (av > amax) amax = av;
            }
            const uint8_t sc_code = (amax > 0.0f) ? pow2_ceil_ue8m0(amax / 6.0f) : 0u;
            ds[g] = sc_code;
            const float sc = (amax > 0.0f) ? ue8m0_to_f32(sc_code) : 1.0f;
            const float inv = (amax > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint8_t* dg = dp + g * 16;
            for (int b = 0; b < 16; ++b) {
                const uint8_t q0 = quantize_f32_to_e2m1(sg[b * 2] * inv);
                const uint8_t q1 = quantize_f32_to_e2m1(sg[b * 2 + 1] * inv);
                dg[b] = (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
            }
        }
    }
}

inline void encode_f32_to_nvfp4(const float* src, size_t rows, size_t cols,
                                uint8_t* dst_packed, uint8_t* dst_scales, float& out_s_global) {
    if ((cols & 15u) != 0) throw std::runtime_error("encode_f32_to_nvfp4 requires cols % 16 == 0");
    float w_amax = 0.0f;
    const size_t total = rows * cols;
    for (size_t i = 0; i < total; ++i) {
        const float av = std::fabs(src[i]);
        if (av > w_amax) w_amax = av;
    }
    const float sg = (w_amax > 0.0f) ? (w_amax / (6.0f * 448.0f)) : 1.0f;
    out_s_global = sg;
    const auto& fl = fp8_e4m3fn_lut();
    const size_t half_c = cols >> 1;
    const size_t n_grp = cols >> 4;
    for (size_t r = 0; r < rows; ++r) {
        const float* sr = src + r * cols;
        uint8_t* dp = dst_packed + r * half_c;
        uint8_t* ds = dst_scales + r * n_grp;
        for (size_t g = 0; g < n_grp; ++g) {
            const float* gr = sr + g * 16;
            float g_amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float av = std::fabs(gr[i]);
                if (av > g_amax) g_amax = av;
            }
            const float ideal_sc = (g_amax > 0.0f) ? ((g_amax / 6.0f) / sg) : 0.0f;
            const uint8_t sc_code = f32_to_e4m3fn_non_nan(ideal_sc);
            ds[g] = sc_code;
            const float sc = fl[sc_code] * sg;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint8_t* dg = dp + g * 8;
            for (int b = 0; b < 8; ++b) {
                const uint8_t q0 = quantize_f32_to_e2m1(gr[b * 2] * inv);
                const uint8_t q1 = quantize_f32_to_e2m1(gr[b * 2 + 1] * inv);
                dg[b] = (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
            }
        }
    }
}

inline void encode_f32_to_mxfp8(const float* src, size_t rows, size_t cols,
                                uint8_t* dst_fp8, uint8_t* dst_scales) {
    if ((cols & 31u) != 0) throw std::runtime_error("encode_f32_to_mxfp8 requires cols % 32 == 0");
    const size_t n_blk = cols >> 5;
    for (size_t r = 0; r < rows; ++r) {
        const float* sr = src + r * cols;
        uint8_t* df = dst_fp8 + r * cols;
        uint8_t* ds = dst_scales + r * n_blk;
        for (size_t g = 0; g < n_blk; ++g) {
            const float* sg = sr + g * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float av = std::fabs(sg[i]);
                if (av > amax) amax = av;
            }
            uint8_t e8 = (amax > 0.0f) ? pow2_ceil_ue8m0(amax / 448.0f) : 0u;
            if (e8 >= 0xF7u) e8 = 0xF6u; // keep mxfp8_scale (e8 + 8) < 0xFF
            ds[g] = e8;
            const float sc = ue8m0_to_f32(e8);
            const float inv = (amax > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint8_t* dg = df + g * 32;
            for (int i = 0; i < 32; ++i) {
                dg[i] = f32_to_e4m3fn_non_nan(sg[i] * inv);
            }
        }
    }
}

template <typename DecodeExpertFn>
inline void repack_experts_to_mxfp4_parallel(int E, size_t rows_per_exp, size_t cols, int num_threads,
                                             DecodeExpertFn&& decode_expert_f32,
                                             uint8_t* dst_packed, uint8_t* dst_scales) {
    if (E <= 0 || rows_per_exp == 0 || cols == 0) return;
    (void)fp8_e4m3fn_lut();
    (void)e3m2_lut();
    const size_t w_b = rows_per_exp * (cols >> 1);
    const size_t s_b = rows_per_exp * (cols >> 5);
    const int n_thr = std::max(1, std::min(num_threads, E));
    if (n_thr == 1) {
        std::vector<float> ftmp(rows_per_exp * cols);
        for (int e = 0; e < E; ++e) {
            decode_expert_f32(e, ftmp.data());
            encode_f32_to_mxfp4(ftmp.data(), rows_per_exp, cols,
                                dst_packed + (size_t)e * w_b, dst_scales + (size_t)e * s_b);
        }
        return;
    }
    std::atomic<int> next_e{0};
    std::mutex err_mu;
    std::exception_ptr first_err;
    auto worker = [&]() {
        try {
            std::vector<float> ftmp(rows_per_exp * cols);
            while (true) {
                const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                if (e >= E) break;
                decode_expert_f32(e, ftmp.data());
                encode_f32_to_mxfp4(ftmp.data(), rows_per_exp, cols,
                                    dst_packed + (size_t)e * w_b, dst_scales + (size_t)e * s_b);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
        }
    };
    std::vector<std::thread> workers;
    workers.reserve((size_t)(n_thr - 1));
    for (int t = 1; t < n_thr; ++t) workers.emplace_back(worker);
    worker();
    for (auto& w : workers) w.join();
    if (first_err) std::rethrow_exception(first_err);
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
