// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/qwen4_exl3_lm_plan.hpp"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace xe2;

static void test_can_layer_major_gate() {
    Q4LmPrefillGate g;
    g.is_exl3 = true;
    g.moe_slots = 1024;
    assert(q4_can_layer_major_prefill(g));

    // Rollback env vars must disable cleanly.
    g.no_exl3_layer_major_env = true;
    assert(!q4_can_layer_major_prefill(g));
    g.no_exl3_layer_major_env = false;
    g.is_exl3 = false;
    assert(q4_can_layer_major_prefill(g));

    g.no_layer_major_env = true;
    assert(!q4_can_layer_major_prefill(g));
    g.no_layer_major_env = false;

    // Non-EXL3 and EXL3 share the remaining safety guards.
    g.is_exl3 = true;
    g.tp_size = 2;
    assert(!q4_can_layer_major_prefill(g));
    g.tp_size = 1;
    g.pp_stage = true;
    assert(!q4_can_layer_major_prefill(g));
    g.pp_stage = false;
    g.loop_enabled = true;
    assert(!q4_can_layer_major_prefill(g));
    g.loop_enabled = false;
    g.vision_active = true;
    assert(!q4_can_layer_major_prefill(g));
    g.vision_active = false;
    g.has_dflash_tap = true;
    assert(!q4_can_layer_major_prefill(g));
    g.has_dflash_tap = false;
    g.ts_enabled = true;
    assert(!q4_can_layer_major_prefill(g));
    g.ts_enabled = false;
    g.moe_slots = 0;
    assert(!q4_can_layer_major_prefill(g));
}

static void test_layer_major_bytes_and_tiles() {
    // 35B EXL3 geometry: H=2048, hc_dim=8192, hc_count=4, top_k=8, E=256
    const uint64_t b_exl3 = q4_lm_group_vram_bytes({true, false, 8, 1024, 2048, 8192, 4, 8, 256, 128});
    const uint64_t b_xebit = q4_lm_group_vram_bytes({false, false, 8, 1024, 2048, 8192, 4, 8, 256, 64});
    const uint64_t b_exl3_ps = q4_lm_group_vram_bytes({true, true, 8, 1024, 2048, 8192, 4, 8, 256, 128});
    assert(b_exl3 > b_xebit);     // BF16 x + slot_ids > INT8 xi8 + sx
    assert(b_exl3_ps < b_exl3);   // page_state shrinks device footprint
    assert(q4_exl3_lm_tile_size(true, 0, 1024, 256) == 32);
    assert(q4_exl3_lm_tile_size(true, 0, 8192, 256) == 128);
    assert(q4_exl3_lm_tile_size(false, 32, 128, 256) == 128); // INT8 always uses 128-row tiles
    assert(q4_lm_tiles_cap_bytes(8, 1024, 8, 256, 32) > q4_lm_tiles_cap_bytes(8, 1024, 8, 256, 128));
}

static void test_prefill_slab_loans() {
    // Probation slots forbid slab loaning.
    assert(q4_lm_max_loan_slots(4000, 64, 40, 256, false, 32) == 0);
    // Per-layer (L=40, F=64, kMaxDecodePairs=64 -> min_active=2624).
    assert(q4_lm_max_loan_slots(4000, 64, 40, 256, false, 0) == 4000 - 2624);
    // Global (E=256, F=64 -> min_active=320).
    assert(q4_lm_max_loan_slots(4000, 64, 40, 256, true, 0) == 4000 - 320);

    // 35B EXL3 4.17bpw slabs: 3 large q_pack slabs (640 KiB each) + 6 small scale slabs.
    const auto lay35 = exl3_moe_expert_layout(2048, 512, 10, 10, 10);
    std::vector<size_t> pe(lay35.tensor_bytes.begin(), lay35.tensor_bytes.end());
    std::vector<size_t> reqs = {
        512ULL << 20, // d_lm_exp_out (16K, 35B)
        32ULL << 20,  // d_lm_x
        16ULL << 20,  // hc
        16ULL << 20,  // hc
        4ULL << 20,   // blk
    };
    const int max_loan = q4_lm_max_loan_slots(4000, 64, 40, 256, false, 0);
    const auto plan = q4_lm_plan_slab_loan(pe, max_loan, reqs);
    assert(plan.ok);
    assert(plan.loan_slots > 0 && plan.loan_slots <= max_loan);
    assert(plan.placements.size() == reqs.size());

    // Every placement must be 256B-aligned, non-overlapping, and fit inside loan_slots * per_expert.
    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto& pl = plan.placements[i];
        assert(pl.slab_idx >= 0 && (size_t)pl.slab_idx < pe.size());
        assert((pl.offset & (kQ4LmLoanAlign - 1u)) == 0);
        assert(pl.offset + pl.bytes <= (size_t)plan.loan_slots * pe[(size_t)pl.slab_idx]);
        for (size_t j = i + 1; j < reqs.size(); ++j) {
            const auto& pl2 = plan.placements[j];
            if (pl.slab_idx != pl2.slab_idx) continue;
            assert(pl.offset + pl.bytes <= pl2.offset || pl2.offset + pl2.bytes <= pl.offset);
        }
    }

    // Request larger than slab capacity fails cleanly.
    const auto fail_plan = q4_lm_plan_slab_loan(pe, 10, {100ULL << 20});
    assert(!fail_plan.ok);
}

static void test_gpu_repack_contracts(int H, int I, int E, int bits2) {
    (void)E;
    const auto lay = exl3_moe_expert_layout(H, I, bits2, bits2, bits2);
    // Simulate contiguous safetensors ordering matching real checkpoints (including an ODD header length
    // 8 + header_len = 6604625 so every absolute file_off is odd while relative offsets stay 4B-aligned).
    uint64_t off = 6604625ULL + 1522388980ULL;
    std::array<uint32_t, kExl3MoeTensorsPerLayer> pf{};
    std::array<uint64_t, kExl3MoeTensorsPerLayer> po{};
    const int order[9] = {7, 8, 6, 1, 2, 0, 4, 5, 3};
    for (int t : order) {
        pf[(size_t)t] = 0;
        po[(size_t)t] = off;
        off += lay.tensor_bytes[(size_t)t];
        if (t % 3 == 2) off += 4; // simulate 4-byte safetensors header/data padding
    }
    const auto desc = q4_exl3_build_raw_expert_desc(lay, pf, po);
    assert(desc.contiguous);
    assert((desc.span_off & 1u) == 1u); // odd absolute file offset handled cleanly!
    const size_t raw_sz = q4_exl3_raw_slot_bytes(lay, desc);
    assert((raw_sz % kQ4Exl3RawAlign) == 0);
    const Dsv41Repack3 rp = q4_exl3_build_repack_args(lay, desc, raw_sz);
    assert(rp.k[0] == H && rp.n[0] == I && rp.bits2[0] == bits2);
    assert(rp.k[1] == H && rp.n[1] == I && rp.bits2[1] == bits2);
    assert(rp.k[2] == I && rp.n[2] == H && rp.bits2[2] == bits2);
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        assert((rp.raw_off[t] & 1u) == 0);
        assert((rp.dst_off[t] & (kExl3SubAlign - 1u)) == 0);
        assert(rp.dst_off[t] == lay.sub_off[(size_t)t]);
        assert(rp.raw_off[t] + lay.tensor_bytes[(size_t)t] <= raw_sz);
    }
    const uint32_t expected_wg =
        (uint32_t)(2 * (H / 128) * (((I / 16) + kDsv41RepackTiles - 1) / kDsv41RepackTiles) +
                   (I / 128) * (((H / 16) + kDsv41RepackTiles - 1) / kDsv41RepackTiles));
    assert(dsv41_repack_groups(rp) == expected_wg);
    assert(expected_wg > 0);

    // Non-contiguous multi-shard layout (even with odd absolute offsets) must fall back cleanly to 64B-aligned sub_off.
    std::array<uint32_t, kExl3MoeTensorsPerLayer> pf_split{};
    std::array<uint64_t, kExl3MoeTensorsPerLayer> po_split{};
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        pf_split[(size_t)t] = (uint32_t)(t % 2);
        po_split[(size_t)t] = 4096ULL * (uint64_t)(t + 1) + 5ULL; // odd absolute offset
    }
    const auto desc_split = q4_exl3_build_raw_expert_desc(lay, pf_split, po_split);
    assert(!desc_split.contiguous);
    const size_t raw_split_sz = q4_exl3_raw_slot_bytes(lay, desc_split);
    const Dsv41Repack3 rp_split = q4_exl3_build_repack_args(lay, desc_split, raw_split_sz);
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        assert(rp_split.raw_off[t] == lay.sub_off[(size_t)t]);
    }
    assert(dsv41_repack_groups(rp_split) == expected_wg);

    // Odd relative offset inside a single shard must fall back cleanly to non-contiguous copy to sub_off.
    std::array<uint64_t, kExl3MoeTensorsPerLayer> po_odd_rel = po;
    po_odd_rel[0] += 1;
    const auto desc_odd_rel = q4_exl3_build_raw_expert_desc(lay, pf, po_odd_rel);
    assert(!desc_odd_rel.contiguous);
    const Dsv41Repack3 rp_odd_rel = q4_exl3_build_repack_args(lay, desc_odd_rel, q4_exl3_raw_slot_bytes(lay, desc_odd_rel));
    assert((rp_odd_rel.raw_off[0] & (kExl3SubAlign - 1u)) == 0);

    // Undersized raw buffer (1 byte short of span_bytes + tail margin) must fail closed.
    bool threw = false;
    try {
        (void)q4_exl3_build_repack_args(lay, desc, (size_t)desc.span_bytes + kQ4Exl3RawTailPad - 1u);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

int main() {
    test_can_layer_major_gate();
    test_layer_major_bytes_and_tiles();
    test_prefill_slab_loans();

    // Cover both Qwen4-35B (H=2048, I=512, E=256) and Qwen3.8-180B (H=2560, I=640, E=512)
    // across all supported MoE bitrates b4..b12 (2.0..6.0 bpw).
    const int bitrates[] = {4, 5, 6, 7, 8, 10, 12};
    for (int b : bitrates) {
        test_gpu_repack_contracts(2048, 512, 256, b);
        test_gpu_repack_contracts(2560, 640, 512, b);
    }

    std::printf("test_qwen4_exl3_layer_major_cpu: PASS (14 geometry/bitrate configs)\n");
    return 0;
}
