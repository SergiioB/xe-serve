// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free census/planner contract for native EXL3 pipeline parallelism.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -o test_qwen4_exl3_pp_census_cpu tests/test_qwen4_exl3_pp_census_cpu.cpp && ./test_qwen4_exl3_pp_census_cpu
//
// What a failure means: `--pp auto` is either double-counting compressed EXL3 weights (and needlessly
// falls back to expert streaming) or under-counting them (and a pipeline stage can OOM while loading).
#include "../src/qwen4_pp_split.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

using xe2::PPCensusTensor;

static void add_tensor(std::vector<PPCensusTensor>& v, std::string name, uint64_t nbytes, std::vector<uint64_t> shape = {}) {
    v.push_back({std::move(name), nbytes, std::move(shape)});
}

static void add_exl3(std::vector<PPCensusTensor>& v, const std::string& prefix,
                     uint64_t k_tiles, uint64_t n_tiles, uint64_t words_per_tile) {
    const uint64_t trellis_bytes = k_tiles * n_tiles * words_per_tile * 2;
    add_tensor(v, prefix + ".trellis", trellis_bytes, {k_tiles, n_tiles, words_per_tile});
    add_tensor(v, prefix + ".suh", k_tiles * 16 * 2, {k_tiles * 16});
    add_tensor(v, prefix + ".svh", n_tiles * 16 * 2, {n_tiles * 16});
    add_tensor(v, prefix + ".mul1", 4, {});
}

int main() {
    constexpr uint64_t GiB = 1ULL << 30;
    auto gib = [](double g) { return (uint64_t)(g * 1073741824.0); };

    // Qwen3.8-Flash-Next 180B EXL3 geometry: 48 layers x 512 routed experts, H = 2560,
    // MoE I = 640. The r0b0tlab 2.50bpw checkpoint mixes 2-bit (wpt 32) and 3-bit
    // (wpt 48) expert tiles. Over each projection there are exactly 12,800 low tiles and
    // 11,776 medium tiles across the model; distributed over 48 layers that is 267 low
    // experts on 32 layers and 266 on the remaining 16.
    std::vector<PPCensusTensor> t;
    t.reserve(48 * 512 * 3 * 4);
    uint64_t expert_expect_total = 0;
    for (int l = 0; l < 48; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l);
        const int low = (l < 32) ? 267 : 266;
        uint64_t layer_expert_expect = 0;
        for (int e = 0; e < 512; ++e) {
            const uint64_t wpt = e < low ? 32 : 48;
            for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
                const bool down = std::string(proj) == "down_proj";
                const std::string p = lp + ".mlp.experts." + std::to_string(e) + "." + proj;
                add_exl3(t, p, down ? 40 : 160, down ? 160 : 40, wpt);
                const uint64_t qbytes = 40 * 160 * wpt * 2;
                const uint64_t subytes = ((down ? 640 : 2560) * 2 + 63) / 64 * 64;
                const uint64_t svbytes = ((down ? 2560 : 640) * 2 + 63) / 64 * 64;
                layer_expert_expect += qbytes + subytes + svbytes;
            }
        }
        expert_expect_total += layer_expert_expect;
        // Representative dense-spine EXL3 tensors at bits2 = 8 (not int8-eligible), plus the small
        // unquantized routing/HC tensors. The exact values matter less than proving they are charged
        // once, at their resident compressed byte size rather than a generic dtype width.
        add_exl3(t, lp + ".linear_attn.in_proj_qkv", 160, 640, 64);
        add_exl3(t, lp + ".linear_attn.in_proj_z",   160, 384, 64);
        add_exl3(t, lp + ".linear_attn.out_proj",    384, 160, 64);
        add_exl3(t, lp + ".mlp.shared_expert.gate_proj", 160, 40, 64);
        add_exl3(t, lp + ".mlp.shared_expert.up_proj",   160, 40, 64);
        add_exl3(t, lp + ".mlp.shared_expert.down_proj",  40, 160, 64);
        add_tensor(t, lp + ".mlp.gate.weight", 2621440, {512, 2560});
        add_tensor(t, lp + ".mlp.shared_expert_gate.weight", 5120, {1, 2560});
    }
    add_exl3(t, "lm_head", 160, 15520, 96);

    const auto c = xe2::pp_census_from_tensor_infos(t, true, true, false);
    CHECK(c.layer_bytes.size() == 48, "180B census sees 48 decoder layers (got %zu)", c.layer_bytes.size());
    uint64_t expert_sum = 0;
    for (uint64_t x : c.expert_bytes) expert_sum += x;
    CHECK(expert_sum == expert_expect_total,
          "EXL3 expert census exact bytes: got %.6f GiB, expected %.6f GiB",
          (double)expert_sum / GiB, (double)expert_expect_total / GiB);
    uint64_t layer_sum = 0;
    for (uint64_t x : c.layer_bytes) layer_sum += x;
    CHECK(layer_sum > expert_sum, "dense spine is included in layer bytes");
    CHECK(layer_sum / GiB >= 35 && layer_sum / GiB <= 40,
          "180B synthetic layer census is in the expected 35..40 GiB range (got %.3f GiB)", (double)layer_sum / GiB);
    const uint64_t lm_expect = 160ULL * 15520 * 96 * 2 + ((2560 * 2 + 63) / 64 * 64) + ((248320 * 2 + 63) / 64 * 64);
    CHECK(c.back_extra == lm_expect, "EXL3 lm_head exact bytes: got %llu expected %llu",
          (unsigned long long)c.back_extra, (unsigned long long)lm_expect);

    // Two B70-class cards: the planner input is total VRAM; it subtracts the fixed 3 GiB stage reserve.
    // This must now choose resident pp=2 rather than spurious expert streaming.
    const xe2::PPDevice b70_0{0, gib(32.0), 608}, b70_1{1, gib(32.0), 608};
    const auto p2 = xe2::pp_auto_plan(c, {b70_0, b70_1}, xe2::PPCacheMode::Auto);
    CHECK(p2.pp() == 2 && p2.resident && !p2.moe_cache, "180B EXL3 on 2x B70 chooses resident --pp 2");
    CHECK(p2.bounds.size() == 3 && p2.bounds[0] == 0 && p2.bounds[2] == 48 && p2.bounds[1] > 20 && p2.bounds[1] < 28,
          "2x B70 bounds are balanced: [%d,%d,%d]", p2.bounds[0], p2.bounds[1], p2.bounds[2]);
    for (int s = 0; s < 2; ++s) {
        CHECK(p2.stage_bytes[(size_t)s] <= p2.stage_usable[(size_t)s],
              "2x B70 stage %d fits: %.2f <= %.2f GiB", s,
              (double)p2.stage_bytes[(size_t)s] / GiB, (double)p2.stage_usable[(size_t)s] / GiB);
    }

    // Heterogeneous B70 + B60: capacity-weighted split, still resident because 38-ish GiB fits below
    // the combined post-reserve budget.
    const xe2::PPDevice b60{1, gib(24.0), 456};
    const auto ph = xe2::pp_auto_plan(c, {b70_0, b60}, xe2::PPCacheMode::Auto);
    CHECK(ph.pp() == 2 && ph.resident && !ph.moe_cache, "180B EXL3 on B70+B60 chooses resident --pp 2");
    CHECK(ph.stage_bytes[1] > ph.stage_bytes[0], "B70 stage receives more bytes than B60 in heterogeneous split");
    for (int s = 0; s < 2; ++s) {
        CHECK(ph.stage_bytes[(size_t)s] <= ph.stage_usable[(size_t)s],
              "B70+B60 stage %d fits: %.2f <= %.2f GiB", s,
              (double)ph.stage_bytes[(size_t)s] / GiB, (double)ph.stage_usable[(size_t)s] / GiB);
    }

    // Focused transformation contracts: .mul1 is free, a bits2=12 dense spine projection uses the
    // int8_had128 resident size, and direct PLE/indexer projections unpack to BF16.
    {
        std::vector<PPCensusTensor> x;
        const std::string lp = "model.language_model.layers.0";
        add_exl3(x, lp + ".self_attn.q_proj", 160, 160, 96);   // K=N=2560, bits2=12
        const auto cx = xe2::pp_census_from_tensor_infos(x, true, true, false);
        CHECK(cx.layer_bytes[0] == xe2::pp_census_align64(2560ULL * 2560 + 2560ULL * 4),
              "eligible dense EXL3 spine uses int8_had128 census bytes");
        const auto cx_raw = xe2::pp_census_from_tensor_infos(x, true, false, false);
        CHECK(cx_raw.layer_bytes[0] < cx.layer_bytes[0], "XE_EXL3_DENSE_I8=0 keeps smaller compressed dense census bytes");
    }
    {
        std::vector<PPCensusTensor> x;
        const std::string lp = "model.language_model.layers.0";
        add_exl3(x, lp + ".ple.key_proj", 10, 160, 64);        // K=160,N=2560 direct BF16
        const auto cx = xe2::pp_census_from_tensor_infos(x, true, true, false);
        CHECK(cx.layer_bytes[0] == xe2::pp_census_align64(160ULL * 2560 * 2),
              "PLE side projection uses unpacked BF16 census bytes");
    }

    std::printf("[exl3-pp-census] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
