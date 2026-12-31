// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only policy checks for the Level-Zero zero-spill load/dispatch gate.
// Build from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_kernel_spill_gate_cpu.cpp -o /tmp/test_kernel_spill_gate_cpu
#include "kernel_spill_gate.hpp"
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace {
int g_pass = 0;
int g_fail = 0;
void check(bool ok, const char* what) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what);
    }
}
}  // namespace

int main() {
    using xe2::KernelSpillCreateAction;
    check(!xe2::kernel_spill_override_enabled(nullptr), "unset override must not allow spills");
    check(!xe2::kernel_spill_override_enabled(""), "empty override must not allow spills");
    check(!xe2::kernel_spill_override_enabled("0"), "override 0 must not allow spills");
    check(!xe2::kernel_spill_override_enabled("true"), "non-exact override must not allow spills");
    check(!xe2::kernel_spill_override_enabled("10"), "prefix override must not allow spills");
    check(xe2::kernel_spill_override_enabled("1"), "override 1 must allow spills");

    check(xe2::kernel_spill_create_action(0, false, false) == KernelSpillCreateAction::None,
          "zero-spill required kernel must load");
    check(xe2::kernel_spill_create_action(0, true, false) == KernelSpillCreateAction::None,
          "zero-spill optional kernel must load");
    check(xe2::kernel_spill_create_action(32, false, false) == KernelSpillCreateAction::FailAtCreate,
          "spilling required kernel must fail at creation");
    check(xe2::kernel_spill_create_action(32, true, false) == KernelSpillCreateAction::FailAtFirstDispatch,
          "spilling optional probe must fail only when dispatched");
    check(xe2::kernel_spill_create_action(32, false, true) == KernelSpillCreateAction::None,
          "override must allow required kernel creation");
    check(xe2::kernel_spill_create_action(32, true, true) == KernelSpillCreateAction::None,
          "override must allow optional kernel creation");

    check(!xe2::kernel_spill_blocks_dispatch(0, false), "zero-spill kernel must dispatch");
    check(xe2::kernel_spill_blocks_dispatch(1, false), "spilling kernel must not dispatch without override");
    check(!xe2::kernel_spill_blocks_dispatch(1, true), "override must permit dispatch");

    // Tier-2 acm_g10 Qwen4 known-spill baseline: exact per-module/kernel max, arch-gated.
    check(xe2::kernel_spill_known_baseline_limit("acm_g10", "qwen4_ops", "qwen4_i8_gemm_xmx_fast") == 3296,
          "acm_g10 qwen4_ops qwen4_i8_gemm_xmx_fast baseline is 3296 B");
    check(xe2::kernel_spill_known_baseline_limit("acm_g10", "qwen4_ops_decode128",
                                                 "qwen4_gdn_conv_silu_prefill_bf16") == 1824,
          "acm_g10 qwen4_ops_decode128 gdn_conv_silu_prefill_bf16 baseline is 1824 B");
    check(xe2::kernel_spill_known_baseline_limit("acm_g10", "qwen4_vision", "vis_gemm_bf16_bias") == 3648,
          "acm_g10 qwen4_vision vis_gemm_bf16_bias baseline is 3648 B");
    check(xe2::kernel_spill_matches_known_baseline("acm_g10", "qwen4_ops", "qwen4_i8_gemm_xmx_fast", 3296),
          "known baseline allows spill at the exact recorded max");
    check(xe2::kernel_spill_matches_known_baseline("acm_g10", "qwen4_ops", "qwen4_i8_gemm_xmx_fast", 1024),
          "known baseline allows spill below the recorded max");
    check(!xe2::kernel_spill_matches_known_baseline("acm_g10", "qwen4_ops", "qwen4_i8_gemm_xmx_fast", 3297),
          "known baseline rejects spill above the recorded max");
    check(!xe2::kernel_spill_matches_known_baseline("acm_g10", "qwen4_ops", "qwen4_i8_gemm_xmx_fast", 0),
          "zero spill is not a known-baseline match");
    check(xe2::kernel_spill_known_baseline_limit("acm_g10", "qwen4_ops", "qwen4_no_such_kernel") == 0,
          "unknown kernel is rejected");
    check(!xe2::kernel_spill_matches_known_baseline("acm_g10", "qwen4_ops", "qwen4_no_such_kernel", 16),
          "unknown kernel spill is rejected");
    check(xe2::kernel_spill_known_baseline_limit("acm_g10", "qwen4_ops", "qwen4_gdn_conv_silu_prefill_bf16") == 0,
          "known kernel in the wrong module stem is rejected");
    check(xe2::kernel_spill_known_baseline_limit("acm_g10", "qwen4_ops", "qwen4_gdn_wy_prep_c64") == 0,
          "unloaded module copy of a shared kernel is rejected");
    check(xe2::kernel_spill_known_baseline_limit("acm_g10", "qwen4_ops_decode128", "qwen4_gdn_wy_recur_c64") == 0,
          "DG2-overridden GDN WY kernel is not allowed from qwen4_ops_decode128");
    check(xe2::kernel_spill_known_baseline_limit("acm_g10", "qwen4_dg2_sg8", "qwen4_qsa_indexer_score_exact_bf16") == 0 &&
              !xe2::kernel_spill_matches_known_baseline("acm_g10", "qwen4_dg2_sg8",
                                                        "qwen4_qsa_indexer_score_exact_bf16", 1),
          "qwen4_dg2_sg8 stays strict 0-spill even on acm_g10");
    for (const char* arch : {"bmg_g21", "bmg_g31", "lnl_m", "ptl", "", "spirv-jit"}) {
        check(xe2::kernel_spill_known_baseline_limit(arch, "qwen4_ops", "qwen4_i8_gemm_xmx_fast") == 0 &&
                  !xe2::kernel_spill_matches_known_baseline(arch, "qwen4_ops", "qwen4_i8_gemm_xmx_fast", 3296),
              "known baseline is gated to acm_g10 only (not Battlemage/other arch)");
    }

    // Baseline changes the required/optional create/dispatch decision only for allowed known spills.
    check(xe2::kernel_spill_create_action(448, false, false, true) == KernelSpillCreateAction::None,
          "known baseline required kernel is created");
    check(xe2::kernel_spill_create_action(448, true, false, true) == KernelSpillCreateAction::None,
          "known baseline optional kernel is created and dispatchable");
    check(xe2::kernel_spill_create_action(448, false, false, false) == KernelSpillCreateAction::FailAtCreate,
          "unknown required spill still fails at creation");
    check(xe2::kernel_spill_create_action(448, true, false, false) == KernelSpillCreateAction::FailAtFirstDispatch,
          "unknown optional spill still fails before dispatch");
    check(xe2::kernel_spill_create_action(448, false, true, false) == KernelSpillCreateAction::None,
          "diagnostic override still allows unexpected required spill creation");
    check(!xe2::kernel_spill_blocks_dispatch(448, false, true),
          "known baseline optional kernel dispatch is allowed");
    check(xe2::kernel_spill_blocks_dispatch(448, false, false),
          "unknown optional kernel dispatch is blocked");
    check(!xe2::kernel_spill_blocks_dispatch(448, true, false),
          "override dispatch still permits unexpected spill");

    // Table sanity: positive unique module/kernel keys, no qwen4_dg2_sg8 entry.
    bool keys_valid = true;
    std::vector<std::string> seen;
    for (const auto& e : xe2::kAcmG10Qwen4SpillBaseline) {
        if (e.module_stem.empty() || e.kernel_name.empty() || e.max_spill_bytes == 0 ||
            e.module_stem == "qwen4_dg2_sg8") {
            keys_valid = false;
            break;
        }
        const std::string key = std::string(e.module_stem) + "/" + std::string(e.kernel_name);
        for (const auto& s : seen) {
            if (s == key) {
                keys_valid = false;
                break;
            }
        }
        if (!keys_valid) break;
        seen.push_back(key);
    }
    check(keys_valid, "acm_g10 known-spill baseline has unique positive module/kernel entries and excludes qwen4_dg2_sg8");

    std::printf("%s (%d checks)\n", g_fail ? "FAILED" : "ALL PASS", g_pass + g_fail);
    return g_fail ? 1 : 0;
}
