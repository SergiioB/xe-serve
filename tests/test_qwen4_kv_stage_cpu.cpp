// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for resident-expert kv-resident staging:
// slice pack/scatter layout, group masks, and CLOCK victim selection.

#include "../src/qwen4_kv_stage_cpu.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* label) {
    if (ok) {
        std::printf("[PASS] %s\n", label);
    } else {
        std::fprintf(stderr, "[FAIL] %s\n", label);
        ++g_fail;
    }
}

size_t block_bytes(int hkv) {
    const size_t k_plane = (size_t)xe2::kQ4KvStageBlockTokens * xe2::q4_kv_stage_k_tok(hkv);
    const size_t s_plane = (size_t)xe2::kQ4KvStageBlockTokens * xe2::q4_kv_stage_s_tok(hkv);
    return 2 * k_plane + 2 * s_plane;
}

void fill_block(std::vector<uint8_t>& block) {
    for (size_t i = 0; i < block.size(); ++i) block[i] = (uint8_t)(i * 131u + 17u);
}

}  // namespace

int main() {
    const int hkv = 2;
    const int tok0 = 8;
    const int ntok = 4;
    std::vector<uint8_t> src(block_bytes(hkv));
    std::vector<uint8_t> slot(block_bytes(hkv), 0);
    std::vector<uint8_t> stage(xe2::q4_kv_stage_slice_bytes(hkv, ntok));
    fill_block(src);

    xe2::q4_kv_stage_pack_slice(src.data(), stage.data(), hkv, tok0, ntok);
    xe2::q4_kv_stage_scatter_slice(stage.data(), slot.data(), hkv, tok0, ntok);

    std::vector<uint8_t> roundtrip(stage.size());
    xe2::q4_kv_stage_pack_slice(slot.data(), roundtrip.data(), hkv, tok0, ntok);
    check(roundtrip == stage, "pack then scatter round-trips the selected slice");

    const size_t k_tok = xe2::q4_kv_stage_k_tok(hkv);
    bool untouched = true;
    for (int tok = 0; tok < xe2::kQ4KvStageBlockTokens && untouched; ++tok) {
        if (tok >= tok0 && tok < tok0 + ntok) continue;
        const uint8_t* row = slot.data() + (size_t)tok * k_tok;
        for (size_t b = 0; b < k_tok; ++b) {
            if (row[b] != 0) {
                untouched = false;
                break;
            }
        }
    }
    check(untouched, "scatter leaves tokens outside the slice unchanged");

    std::ifstream kernel("kernels/qwen4_paged_kv.cl");
    std::stringstream kernel_text;
    kernel_text << kernel.rdbuf();
    const std::string cl = kernel_text.str();
    check(kernel.good() || !cl.empty(), "paged KV kernel source is readable");
    check(cl.find("const long k_tok = (long)Hkv * 256L;") != std::string::npos &&
              cl.find("const long s_tok = (long)Hkv * 4L;") != std::string::npos &&
              cl.find("const long k_plane = 1024L * k_tok;") != std::string::npos &&
              cl.find("const long s_plane = 1024L * s_tok;") != std::string::npos,
          "scatter and gather kernels use the same 1024-token plane layout");

    uint64_t mask[4] = {};
    xe2::q4_kv_stage_group_set(mask, 0);
    xe2::q4_kv_stage_group_set(mask, 31);
    xe2::q4_kv_stage_group_set(mask, 32);
    xe2::q4_kv_stage_group_set(mask, 255);
    check(xe2::q4_kv_stage_group_on(mask, 0) && xe2::q4_kv_stage_group_on(mask, 31) &&
              xe2::q4_kv_stage_group_on(mask, 32) && xe2::q4_kv_stage_group_on(mask, 255) &&
              !xe2::q4_kv_stage_group_on(mask, 1) && !xe2::q4_kv_stage_group_on(mask, 254),
          "group mask bits cover the 256 four-token groups");

    xe2::Q4KvClockSlot slots[3] = {};
    int hand = 0;
    check(xe2::q4_kv_clock_pick(slots, 3, hand) == 0, "CLOCK returns the first unused slot");
    slots[0] = {1, 1};
    slots[1] = {1, 1};
    slots[2] = {0, 1};
    hand = 0;
    check(xe2::q4_kv_clock_pick(slots, 3, hand) == 2, "CLOCK skips referenced slots and clears their ref bit");
    check(slots[0].ref == 0 && slots[1].ref == 0, "CLOCK clears ref bits while walking");

    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("all kv-resident staging CPU checks passed\n");
    return 0;
}
