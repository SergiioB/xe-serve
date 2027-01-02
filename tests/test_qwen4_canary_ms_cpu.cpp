// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the Qwen4 >4 GiB canary decode-M filter (qwen4_moe_residency_policy.hpp):
//   - The canary must only test M values whose routed-pair count M*top_k fits MoeDecodePlan's
//     fixed slot_ids array (kMaxPairs). Production decode batches are capped to kMaxPairs/top_k
//     rows (Qwen4Engine init), so larger M are unreachable in production -- and plan_decode's
//     canary branch writes slot_ids[p] for p < P with no bound of its own, so an unreachable M
//     overflows into the plan's loads vector and segfaults the canary itself.
//     Real case: Qwen3.8-Flash-Next (top_k=10) at M=16 plans P=160 > kMaxPairs=128;
//     slot_ids[130..131] land on loads._M_start -> SIGSEGV in moe_cache_issue_decode_loads
//     (core dump 2027-01-02, fault addr 0x2500000086 = the two packed slot-ids).
//   - The max_batch_ gating of M=16/256 is preserved for reachable M.
//   - top_k so large that even M=1 does not fit yields an empty list: the canary must then
//     fail closed instead of testing nothing.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_canary_ms_cpu.cpp -o t_q4_canary_ms && ./t_q4_canary_ms
#include "qwen4_moe_residency_policy.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

static std::string ms_str(const std::vector<int>& ms) {
    std::string s = "{";
    for (size_t i = 0; i < ms.size(); ++i) s += (i ? "," : "") + std::to_string(ms[i]);
    return s + "}";
}

static void check_eq(const std::vector<int>& got, std::vector<int> want, const std::string& what) {
    check(got == want, what + ": got " + ms_str(got) + " want " + ms_str(want));
}

int main() {
    // The q38 crash case: top_k=10, M=16 would plan P=160 > 128 -> must be excluded even
    // though max_batch_ >= 16 unlocks it. M=8 (P=80) fits and stays.
    check_eq(q4_canary_decode_ms(16, 10, MoeDecodePlan::kMaxPairs), {1, 8},
             "q38 crash case: top_k=10 max_batch=16");
    check_eq(q4_canary_decode_ms(8, 10, MoeDecodePlan::kMaxPairs), {1, 8},
             "top_k=10 max_batch=8 (M=16 not unlocked)");
    check_eq(q4_canary_decode_ms(300, 10, MoeDecodePlan::kMaxPairs), {1, 8},
             "top_k=10 max_batch=300 (M=16 and M=256 both unreachable)");

    // Boundary: 16*8 == kMaxPairs fits exactly and stays; 256*8 = 2048 does not.
    check_eq(q4_canary_decode_ms(16, 8, MoeDecodePlan::kMaxPairs), {1, 8, 16},
             "boundary top_k=8: M=16 plans exactly kMaxPairs");
    check_eq(q4_canary_decode_ms(300, 8, MoeDecodePlan::kMaxPairs), {1, 8, 16},
             "top_k=8 max_batch=300: M=256 unreachable");

    // Small top_k: M=256 never fits (256*1 = 256 > 128), M=16 fits for top_k <= 8.
    check_eq(q4_canary_decode_ms(300, 4, MoeDecodePlan::kMaxPairs), {1, 8, 16},
             "top_k=4 max_batch=300");
    check_eq(q4_canary_decode_ms(300, 1, MoeDecodePlan::kMaxPairs), {1, 8, 16},
             "top_k=1 max_batch=300: even M=256 is unreachable");

    // Degenerate top_k: only M=1 fits at top_k=128; nothing fits above it -> fail closed.
    check_eq(q4_canary_decode_ms(8, 128, MoeDecodePlan::kMaxPairs), {1},
             "top_k=128: only M=1 fits");
    check_eq(q4_canary_decode_ms(8, 200, MoeDecodePlan::kMaxPairs), {},
             "top_k=200 > kMaxPairs: empty list (canary fails closed)");

    // Property sweep: every returned M must fit, and the result must stay a subsequence of
    // the unfiltered {1, 8, (16), (256)} gating -- the filter only removes, never reorders.
    for (int top_k = 1; top_k <= 16; ++top_k) {
        for (int max_batch : {8, 16, 300}) {
            const std::vector<int> ms = q4_canary_decode_ms(max_batch, top_k, MoeDecodePlan::kMaxPairs);
            std::vector<int> unfiltered = {1, 8};
            if (max_batch >= 16) unfiltered.push_back(16);
            if (max_batch >= 256) unfiltered.push_back(256);
            size_t next = 0;
            bool subsequence = true;
            bool all_fit = true;
            for (int m : ms) {
                if ((int64_t)m * top_k > MoeDecodePlan::kMaxPairs) all_fit = false;
                while (next < unfiltered.size() && unfiltered[next] < m) ++next;
                if (next >= unfiltered.size() || unfiltered[next] != m) subsequence = false;
                else ++next;
            }
            check(all_fit, "sweep: all returned M fit kMaxPairs (top_k=" + std::to_string(top_k) +
                           ", max_batch=" + std::to_string(max_batch) + ")");
            check(subsequence, "sweep: result is a subsequence of the gated Ms (top_k=" +
                           std::to_string(top_k) + ", max_batch=" + std::to_string(max_batch) + ")");
        }
    }

    std::printf("qwen4 canary-M filter: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
