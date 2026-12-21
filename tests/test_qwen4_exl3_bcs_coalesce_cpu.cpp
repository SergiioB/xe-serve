// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/qwen4_exl3_bcs_coalesce.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace xe2;

static void test_env_toggle() {
    assert(q4_exl3_coalesce_bcs_enabled(nullptr));
    assert(q4_exl3_coalesce_bcs_enabled(""));
    assert(q4_exl3_coalesce_bcs_enabled("0"));
    assert(q4_exl3_coalesce_bcs_enabled("false"));
    assert(q4_exl3_coalesce_bcs_enabled("NO"));
    assert(!q4_exl3_coalesce_bcs_enabled("1"));
    assert(!q4_exl3_coalesce_bcs_enabled("true"));
    assert(!q4_exl3_coalesce_bcs_enabled("yes"));
}

static void test_packed_span_and_1_vs_9() {
    // Test both 180B geometry (H=2560, I=640, mixed b5/b5/b5) and 35B geometry (H=2048, I=512, b8/b8/b8).
    const Exl3MoeExpertLayout layouts[] = {
        exl3_moe_expert_layout(2560, 640, 5, 5, 5),
        exl3_moe_expert_layout(2560, 640, 4, 5, 6),
        exl3_moe_expert_layout(2048, 512, 8, 8, 8),
    };
    for (const auto& lay : layouts) {
        const size_t span = q4_exl3_packed_span_bytes(lay);
        assert(span >= lay.vram_bytes);
        assert(span <= lay.rec_bytes);
        assert(span == lay.sub_off[kExl3MoeTensorsPerLayer - 1] + lay.tensor_bytes[kExl3MoeTensorsPerLayer - 1]);
        // Confirm every tensor stays 64B-aligned and strictly inside [0, span].
        for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
            assert((lay.sub_off[(size_t)t] & (kExl3SubAlign - 1u)) == 0);
            assert(lay.sub_off[(size_t)t] + lay.tensor_bytes[(size_t)t] <= span);
        }

        std::vector<uint8_t> rec(lay.rec_bytes, 0xA5);
        std::array<const uint8_t*, kExl3MoeTensorsPerLayer> ptrs{};
        for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
            ptrs[(size_t)t] = rec.data() + lay.sub_off[(size_t)t];
        }
        assert(q4_exl3_packed_ptrs_contiguous(ptrs.data(), ptrs.size(), lay));

        // Coalesced ON -> 1 single contiguous BCS copy command covering all 9 tensors.
        const auto c1 = q4_exl3_plan_packed_bcs_copies(lay, ptrs.data(), ptrs.size(), true);
        assert(c1.size() == 1);
        assert(c1[0].to_stage);
        assert(c1[0].tensor_idx == -1);
        assert(c1[0].dst_off == 0 && c1[0].src_off == 0 && c1[0].bytes == span);

        // Coalesced ON with null src_ptrs (full-mirror AoS) -> 1 single copy command.
        const auto cm = q4_exl3_plan_packed_bcs_copies(lay, nullptr, kExl3MoeTensorsPerLayer, true);
        assert(cm.size() == 1);
        assert(cm[0].to_stage && cm[0].bytes == span);

        // Rollback flag XE_NO_COALESCE_BCS_H2D=1 -> 9 separate per-tensor copy commands.
        const auto c9 = q4_exl3_plan_packed_bcs_copies(lay, ptrs.data(), ptrs.size(), false);
        assert(c9.size() == (size_t)kExl3MoeTensorsPerLayer);
        size_t total = 0;
        for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
            assert(!c9[(size_t)t].to_stage);
            assert(c9[(size_t)t].tensor_idx == t);
            assert(c9[(size_t)t].bytes == lay.tensor_bytes[(size_t)t]);
            total += c9[(size_t)t].bytes;
        }
        assert(total == lay.vram_bytes);

        // Non-contiguous pointers (SoA fallback) -> never coalesce; always emit 9 safe copies.
        std::vector<uint8_t> detached(lay.tensor_bytes[8], 0x5A);
        ptrs[8] = detached.data();
        assert(!q4_exl3_packed_ptrs_contiguous(ptrs.data(), ptrs.size(), lay));
        const auto cf = q4_exl3_plan_packed_bcs_copies(lay, ptrs.data(), ptrs.size(), true);
        assert(cf.size() == (size_t)kExl3MoeTensorsPerLayer);
        for (const auto& cmd : cf) assert(!cmd.to_stage);
    }
}

static void test_byte_exact_stage_roundtrip() {
    const auto lay = exl3_moe_expert_layout(2560, 640, 5, 5, 5);
    const size_t span = q4_exl3_packed_span_bytes(lay);
    std::vector<uint8_t> host_rec(lay.rec_bytes, 0);
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        const size_t off = lay.sub_off[(size_t)t];
        const size_t nb = lay.tensor_bytes[(size_t)t];
        for (size_t i = 0; i < nb; ++i) {
            host_rec[off + i] = static_cast<uint8_t>((t * 37u + i * 13u + (i >> 8)) & 0xFFu);
        }
    }
    // Simulate 1 coalesced BCS H2D into stage + 9 D2D scatters into per-tensor slabs.
    std::vector<uint8_t> gpu_stage(span, 0);
    std::memcpy(gpu_stage.data(), host_rec.data(), span);
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        std::vector<uint8_t> slab(lay.tensor_bytes[(size_t)t], 0);
        std::memcpy(slab.data(), gpu_stage.data() + lay.sub_off[(size_t)t], lay.tensor_bytes[(size_t)t]);
        assert(std::memcmp(slab.data(), host_rec.data() + lay.sub_off[(size_t)t], lay.tensor_bytes[(size_t)t]) == 0);
    }
}

static void test_raw_plan_1_vs_9() {
    const auto lay = exl3_moe_expert_layout(2560, 640, 5, 5, 5);
    std::array<uint32_t, kExl3MoeTensorsPerLayer> pf{};
    std::array<uint64_t, kExl3MoeTensorsPerLayer> po{};
    uint64_t cur = 4096 + 13; // odd safetensors header skew
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        pf[(size_t)t] = 0;
        po[(size_t)t] = cur;
        cur += lay.tensor_bytes[(size_t)t] + (t % 3 == 0 ? 4 : 0);
    }
    const auto dc = q4_exl3_build_raw_expert_desc(lay, pf, po);
    assert(dc.contiguous);
    const auto r1 = q4_exl3_plan_raw_bcs_copies(lay, dc);
    assert(r1.size() == 1);
    assert(r1[0].to_stage && r1[0].src_off == 13 && r1[0].bytes == (size_t)dc.span_bytes + kQ4Exl3RawTailPad);

    // Cross-shard -> non-contiguous 9 copies with exact skew & 4 KiB region offsets.
    pf[8] = 1;
    const auto dn = q4_exl3_build_raw_expert_desc(lay, pf, po);
    assert(!dn.contiguous);
    const auto r9 = q4_exl3_plan_raw_bcs_copies(lay, dn);
    assert(r9.size() == (size_t)kExl3MoeTensorsPerLayer);
    size_t expected_roff = 0;
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        const size_t skew = static_cast<size_t>(dn.part_off[(size_t)t] % kQ4Exl3RawAlign);
        assert(r9[(size_t)t].dst_off == lay.sub_off[(size_t)t]);
        assert(r9[(size_t)t].src_off == expected_roff + skew);
        assert(r9[(size_t)t].bytes == lay.tensor_bytes[(size_t)t]);
        expected_roff += q4_align_up_sz(skew + lay.tensor_bytes[(size_t)t] + kQ4Exl3RawTailPad, kQ4Exl3RawAlign);
    }
}

static void test_fail_closed_invalid_layout() {
    auto bad = exl3_moe_expert_layout(2048, 512, 8, 8, 8);
    bad.sub_off[1] += 8; // break 64B alignment
    bool threw = false;
    try { (void)q4_exl3_packed_span_bytes(bad); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    bad = exl3_moe_expert_layout(2048, 512, 8, 8, 8);
    bad.sub_off[2] = bad.sub_off[1]; // overlap
    threw = false;
    try { (void)q4_exl3_packed_span_bytes(bad); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
}

int main() {
    test_env_toggle();
    test_packed_span_and_1_vs_9();
    test_byte_exact_stage_roundtrip();
    test_raw_plan_1_vs_9();
    test_fail_closed_invalid_layout();
    std::printf("[PASS] test_qwen4_exl3_bcs_coalesce_cpu\n");
    return 0;
}
