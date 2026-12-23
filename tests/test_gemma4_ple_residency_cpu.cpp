// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the Gemma-4 per-layer token table residency (src/gemma4_ple_residency.hpp): strict env
// parse, byte accounting of the BF16 / INT8 layouts (and the planner-only LM4 price), and the group-128 INT8
// quantizer the loader and gemma4_ple_inputs_int8 agree on.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread tests/test_gemma4_ple_residency_cpu.cpp -o /tmp/t && /tmp/t
#include "gemma4_ple_residency.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_failed = 0, g_passed = 0;

static void check(const std::string& name, bool ok) {
    if (!ok) {
        std::printf("[FAIL] %s\n", name.c_str());
        ++g_failed;
    } else {
        ++g_passed;
    }
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void test_parse() {
    check("XE_G4_PLE_DTYPE unset -> bf16", parse_gemma4_ple_dtype(nullptr) == Gemma4PleDtype::Bf16);
    check("XE_G4_PLE_DTYPE=bf16", parse_gemma4_ple_dtype("bf16") == Gemma4PleDtype::Bf16);
    check("XE_G4_PLE_DTYPE=int8", parse_gemma4_ple_dtype("int8") == Gemma4PleDtype::Int8);
    for (const char* bad : {"", "INT8", "fp8", "int8 ", "lm4", "bf16s", "1"}) {
        bool threw = false;
        try {
            (void)parse_gemma4_ple_dtype(bad);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(std::string("XE_G4_PLE_DTYPE='") + bad + "' throws", threw);
    }
    check("dtype names", std::string(gemma4_ple_dtype_name(Gemma4PleDtype::Int8)) == "int8" &&
                             std::string(gemma4_ple_dtype_name(Gemma4PleDtype::Bf16)) == "bf16");
}

static void test_bytes() {
    // Gemma-4 E4B: 262,144 tokens x 42 layers x 256. The table is 5.25 GiB in BF16.
    constexpr int64_t V = 262144, L = 42, P = 256;
    const uint64_t elems = (uint64_t)V * L * P;
    const uint64_t bf16 = gemma4_ple_table_bytes(Gemma4PleDtype::Bf16, V, L, P);
    const uint64_t i8 = gemma4_ple_table_bytes(Gemma4PleDtype::Int8, V, L, P);
    const uint64_t lm4 = gemma4_ple_lm4_bytes(V, L, P);
    check("E4B PLE table = 5.25 GiB in BF16", elems == 2818572288ull && bf16 == 5637144576ull && bf16 == 21ull << 28);
    check("E4B PLE table = 2.71 GiB in INT8 (1.03125 B/elem, -2.54 GiB)",
          i8 == 2906652672ull && i8 == elems + (elems / 128) * 4 && bf16 - i8 == 2730491904ull);
    check("E4B INT8 residency = 48.4% smaller", (bf16 - i8) * 1000 / bf16 == 484);
    check("E4B LM4 planner price = 1.39 GiB (0.53125 B/elem, planner only)",
          lm4 == 1497366528ull && lm4 == elems / 2 + (elems / 128) * 4 && lm4 < i8);
    check("each token half of the E4B table is a whole number of INT8 groups",
          ((uint64_t)(V / 2) * L * P) % kGemma4PleGroup == 0);
    check("zero vocab is an empty table", gemma4_ple_table_bytes(Gemma4PleDtype::Int8, 0, L, P) == 0);
    bool threw = false;
    try {
        (void)gemma4_ple_table_bytes(Gemma4PleDtype::Int8, V, L, 100);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check("per_layer % 128 != 0 fails closed", threw);
    threw = false;
    try {
        (void)gemma4_ple_table_bytes(Gemma4PleDtype::Int8, V, 0, P);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check("zero layers fails closed", threw);
}

static void test_group_contract() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool exact_scale = true, in_range = true, bound = true, max_exact = true, rel_bound = true;
    int groups_checked = 0;
    for (int trial = 0; trial < 512; ++trial) {
        uint16_t src[kGemma4PleGroup];
        int8_t q[kGemma4PleGroup];
        // Mixed magnitudes, occasional outliers, and every now and then a fully zero group.
        const float outlier = (trial % 3 == 0) ? 64.0f : 1.0f;
        for (int i = 0; i < kGemma4PleGroup; ++i) {
            const float x = (trial % 17 == 0) ? 0.0f : dist(rng) * ((i == 5 * trial % 128) ? outlier : 1.0f);
            src[i] = f32_to_bf16(x);
        }
        const float scale = gemma4_ple_quantize_group_i8(src, q);
        float amax = 0.0f;
        for (int i = 0; i < kGemma4PleGroup; ++i) amax = std::max(amax, std::fabs(gemma4_ple_bf16_to_f32(src[i])));
        exact_scale &= scale == std::max(amax, 1e-12f) / 127.0f;
        for (int i = 0; i < kGemma4PleGroup; ++i) {
            const float x = gemma4_ple_bf16_to_f32(src[i]);
            const float back = (float)q[i] * scale;
            const int qi = q[i];
            in_range &= qi >= -127 && qi <= 127;
            // Round-to-nearest, plus the FP32 rounding of x / scale (at most 127 levels wide) and of q * scale.
            const float slack = amax * 1e-5f;
            bound &= std::fabs(back - x) <= scale * 0.5f + slack;
            rel_bound &= std::fabs(back - x) <= amax / 254.0f + slack;
            if (amax > 0.0f && (x == amax || -x == amax)) max_exact &= q[i] == (x < 0 ? -127 : 127);
        }
        if (amax == 0.0f) max_exact &= scale > 0.0f && q[0] == 0;
        ++groups_checked;
    }
    check("scale == max(amax, 1e-12) / 127 exactly (" + std::to_string(groups_checked) + " groups)", exact_scale);
    check("q in [-127, 127]", in_range);
    check("|q * scale - x| <= scale / 2", bound);
    check("|q * scale - x| <= amax / 254", rel_bound);
    check("the group maximum maps to +-127", max_exact);

    // Ties round to even, like rint: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, 3.5 -> 4. Scale 1 makes every ratio exact.
    uint16_t src[kGemma4PleGroup];
    int8_t q[kGemma4PleGroup];
    for (int i = 0; i < kGemma4PleGroup - 1; ++i) src[i] = f32_to_bf16(0.5f + (float)i);
    src[kGemma4PleGroup - 1] = f32_to_bf16(127.0f);
    const float s = gemma4_ple_quantize_group_i8(src, q);
    check("ties round to even and the maximum maps to 127",
          s == 1.0f && q[0] == 0 && q[1] == 2 && q[2] == 2 && q[3] == 4 && q[4] == 4 && q[126] == 126 &&
              q[kGemma4PleGroup - 1] == 127);
}

static void test_parallel_matches_serial() {
    // 3 full task blocks plus a partial one, so the last block boundary is exercised.
    const size_t elems = 3 * 4096 * 128 + 1000 * 128;
    std::vector<uint16_t> src(elems);
    std::mt19937 rng(42);
    std::normal_distribution<float> nrm(0.0f, 0.02f);
    for (size_t i = 0; i < elems; ++i) src[i] = f32_to_bf16(nrm(rng));
    std::vector<int8_t> q1(elems), q8(elems);
    std::vector<float> s1(elems / 128), s8(elems / 128);
    gemma4_ple_quantize_i8(src.data(), elems, q1.data(), s1.data(), 1);
    gemma4_ple_quantize_i8(src.data(), elems, q8.data(), s8.data(), 8);
    check("8-thread quantization is byte-identical to single-threaded",
          std::memcmp(q1.data(), q8.data(), elems) == 0 &&
              std::memcmp(s1.data(), s8.data(), s1.size() * sizeof(float)) == 0);
    // A tiny table uses one worker whatever the cap asks for.
    gemma4_ple_quantize_i8(src.data(), 256, q8.data(), s8.data(), 8);
    check("a two-group table quantizes", q8[0] == q1[0] && s8[1] == s1[1]);
    bool threw = false;
    try {
        gemma4_ple_quantize_i8(src.data(), elems + 1, q8.data(), s8.data(), 2);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check("elems % 128 != 0 fails closed", threw);
}

static void test_error_budget() {
    // What the INT8 table costs before the kernel's BF16 rounding, on synthetic PLE-like magnitudes: 128-wide
    // groups of unit-scale values, alternating with groups holding one 32x outlier. A real E2B/E4B table has never
    // been measured through this path, which is why int8 stays opt-in.
    std::mt19937 rng(11);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    double worst_rel = 0.0, sum_sq[2] = {0.0, 0.0}, sum_x2[2] = {0.0, 0.0};
    for (int g = 0; g < 2048; ++g) {
        uint16_t src[kGemma4PleGroup];
        int8_t q[kGemma4PleGroup];
        for (int i = 0; i < kGemma4PleGroup; ++i) {
            float x = nrm(rng) * 0.01f;
            if (g % 2 == 1 && i == 9) x = 0.32f;   // outlier
            src[i] = f32_to_bf16(x);
        }
        const float scale = gemma4_ple_quantize_group_i8(src, q);
        const int cls = g % 2;
        for (int i = 0; i < kGemma4PleGroup; ++i) {
            const float x = gemma4_ple_bf16_to_f32(src[i]);
            const float back = (float)q[i] * scale;
            worst_rel = std::max(worst_rel, (double)std::fabs(back - x) / (127.0 * (double)scale));
            sum_sq[cls] += (double)(back - x) * (back - x);
            sum_x2[cls] += (double)x * x;
        }
    }
    const double snr_db = 10.0 * std::log10((sum_x2[0] + sum_x2[1]) / (sum_sq[0] + sum_sq[1]));
    const double snr_plain = 10.0 * std::log10(sum_x2[0] / sum_sq[0]);
    const double snr_outlier = 10.0 * std::log10(sum_x2[1] / sum_sq[1]);
    std::printf("INT8 PLE table vs BF16 source (synthetic, 1024 groups per class): max |err| = %.3f of one level, "
                "SQNR %.1f dB | no outlier %.1f dB | one 32x outlier per group %.1f dB\n",
                worst_rel, snr_db, snr_plain, snr_outlier);
    check("no element is off by more than half an INT8 level", worst_rel <= 0.5 + 1e-6);
    check("SQNR of the dequantized table >= 38 dB without outliers", snr_plain >= 38.0);
    check("an outlier group keeps every other element within 1% of the outlier", snr_outlier >= 20.0);
}

int main() {
    test_parse();
    test_bytes();
    test_group_contract();
    test_parallel_matches_serial();
    test_error_budget();
    std::printf("test_gemma4_ple_residency_cpu: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed ? 1 : 0;
}
