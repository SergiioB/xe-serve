// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Gemma-4 per-layer-embedding (PLE) table residency: how `embed_tokens_per_layer` ([vocab, layers * P] BF16, the
// tensor that dominates E2B/E4B VRAM) lives on the device. Header-only and CPU-testable:
// tests/test_gemma4_ple_residency_cpu.cpp.
//
//   Bf16  the checkpoint tensor as is: 2 bytes per element (default).
//   Int8  opt-in (XE_G4_PLE_DTYPE=int8): symmetric INT8 per 128-element group with one FP32 scale (amax / 127) per
//         group, dequantized where the table is gathered by gemma4_ple_inputs_int8: 1.03125 bytes per element.
//
// gemma4_ple_lm4_bytes prices the 4-bit Lloyd-Max "LM4" layout (one nibble and one FP32 RMS scale per 128) for
// planning only. It is not a runtime option: that layout's error has only ever been measured on synthetic Gaussian
// rows, never on E2B/E4B weights, and this table feeds every layer of the model.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xe2 {

enum class Gemma4PleDtype : uint8_t { Bf16, Int8 };

// Strict parse: unset or "bf16" -> Bf16, "int8" -> Int8, anything else throws.
inline Gemma4PleDtype parse_gemma4_ple_dtype(const char* v) {
    if (!v) return Gemma4PleDtype::Bf16;
    const std::string s(v);
    if (s == "bf16") return Gemma4PleDtype::Bf16;
    if (s == "int8") return Gemma4PleDtype::Int8;
    throw std::runtime_error("Fail-closed: XE_G4_PLE_DTYPE='" + s + "' (expected bf16 or int8)");
}

inline const char* gemma4_ple_dtype_name(Gemma4PleDtype d) { return d == Gemma4PleDtype::Int8 ? "int8" : "bf16"; }

constexpr int kGemma4PleGroup = 128; // elements per INT8 (and LM4) scale group; P = 256 is two groups

inline uint64_t gemma4_ple_elements(int64_t vocab, int layers, int per_layer) {
    if (vocab < 0 || layers <= 0 || per_layer <= 0 || per_layer % kGemma4PleGroup != 0) {
        throw std::runtime_error("Gemma-4 PLE table geometry needs layers > 0 and per_layer % 128 == 0");
    }
    return (uint64_t)vocab * (uint64_t)layers * (uint64_t)per_layer;
}

// Device bytes of the whole table in the given residency.
inline uint64_t gemma4_ple_table_bytes(Gemma4PleDtype d, int64_t vocab, int layers, int per_layer) {
    const uint64_t elems = gemma4_ple_elements(vocab, layers, per_layer);
    return d == Gemma4PleDtype::Int8 ? elems + (elems / kGemma4PleGroup) * sizeof(float) : elems * 2;
}

// Bytes of the 4-bit Lloyd-Max layout (planner only, see above).
inline uint64_t gemma4_ple_lm4_bytes(int64_t vocab, int layers, int per_layer) {
    const uint64_t elems = gemma4_ple_elements(vocab, layers, per_layer);
    return elems / 2 + (elems / kGemma4PleGroup) * sizeof(float);
}

inline float gemma4_ple_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Symmetric INT8 quantization of one group: scale = max(amax, 1e-12) / 127 and q = clamp(rint(x / scale), -127, 127).
// This is the exact contract of the loader; gemma4_ple_inputs_int8 dequantizes with (float)q * scale.
inline float gemma4_ple_quantize_group_i8(const uint16_t* src, int8_t* dst) {
    float amax = 0.0f;
    for (int i = 0; i < kGemma4PleGroup; ++i) amax = std::max(amax, std::fabs(gemma4_ple_bf16_to_f32(src[i])));
    const float scale = std::max(amax, 1e-12f) / 127.0f;
    for (int i = 0; i < kGemma4PleGroup; ++i) {
        const float q = std::rint(gemma4_ple_bf16_to_f32(src[i]) / scale);
        dst[i] = static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
    }
    return scale;
}

// Quantizes `elems` elements (a whole number of groups) with up to `max_workers` threads.
inline void gemma4_ple_quantize_i8(const uint16_t* src, size_t elems, int8_t* q, float* scales, int max_workers) {
    if (elems % kGemma4PleGroup != 0) throw std::runtime_error("Gemma-4 PLE INT8 quantization needs elems % 128 == 0");
    const size_t groups = elems / kGemma4PleGroup;
    const size_t block_groups = 4096; // 524,288 elements per task
    const int workers = std::max(1, std::min<int>(max_workers, (int)((groups + block_groups - 1) / block_groups)));
    auto run = [&](size_t g0, size_t g1) {
        for (size_t g = g0; g < g1; ++g) {
            scales[g] = gemma4_ple_quantize_group_i8(src + g * kGemma4PleGroup, q + g * kGemma4PleGroup);
        }
    };
    if (workers <= 1) {
        run(0, groups);
        return;
    }
    std::atomic<size_t> next{0};
    std::mutex err_mu;
    std::exception_ptr first_err;
    std::vector<std::thread> threads;
    threads.reserve((size_t)workers);
    for (int t = 0; t < workers; ++t) {
        threads.emplace_back([&] {
            try {
                for (;;) {
                    const size_t b = next.fetch_add(1);
                    const size_t g0 = b * block_groups;
                    if (g0 >= groups) return;
                    run(g0, std::min(groups, g0 + block_groups));
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    if (first_err) std::rethrow_exception(first_err);
}

} // namespace xe2
