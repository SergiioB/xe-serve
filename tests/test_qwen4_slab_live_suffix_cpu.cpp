// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the host-only slab live/suffix continuation planner
// (src/qwen4_slab_live_suffix.hpp):
//   1. strict Live prefix planning (non-empty suffix, empty suffix rejected).
//   2. RestoreSnapshot fallback when live state is inactive/poisoned/stale or
//      diverges in the generated part.
//   3. None on empty suffix, no prefix, or mismatch.
//   4. Strict XE_KV_SLAB_LIVE_SUFFIX env parsing.

#include "qwen4_slab_live_suffix.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace xe2;

namespace {
int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

template <class F>
bool throws_containing(F&& f, const std::string& needle) {
    try { f(); } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

bool same(const Q4SlabSuffixPlan& a, Q4SlabSuffixKind kind, int prefix, int suffix) {
    return a.kind == kind && a.prefix_tokens == prefix && a.suffix_tokens == suffix;
}

void test_env_parse() {
    CHECK(!q4_slab_parse_live_suffix_env(nullptr));
    CHECK(!q4_slab_parse_live_suffix_env(""));
    CHECK(!q4_slab_parse_live_suffix_env("0"));
    CHECK(q4_slab_parse_live_suffix_env("1"));
    CHECK(throws_containing([] { q4_slab_parse_live_suffix_env("true"); }, "must be 0 or 1"));
    CHECK(throws_containing([] { q4_slab_parse_live_suffix_env("2"); }, "must be 0 or 1"));
    CHECK(throws_containing([] { q4_slab_parse_live_suffix_env(" 1"); }, "must be 0 or 1"));
}

void test_live_and_snapshot_plan() {
    const std::vector<int32_t> live = {10, 11, 12, 13, 14};
    const std::vector<int32_t> snap = {10, 11, 12};
    const std::vector<int32_t> prompt_live = {10, 11, 12, 13, 14, 20, 21};
    const std::vector<int32_t> prompt_both = {10, 11, 12, 13, 14};
    const std::vector<int32_t> prompt_snap = {10, 11, 12, 30};
    const std::vector<int32_t> prompt_empty_live = {10, 11, 12, 13, 14};
    const std::vector<int32_t> prompt_empty_snap = {10, 11, 12};
    const std::vector<int32_t> prompt_mismatch_gen = {10, 11, 12, 13, 99, 20};
    const std::vector<int32_t> prompt_mismatch_prefix = {9, 11, 12, 13, 14, 20};

    // Strict live prefix beats the shorter snapshot prefix.
    CHECK(same(q4_slab_plan_live_suffix(prompt_live.data(), (int)prompt_live.size(), true, false,
                                        (int)live.size(), live.data(), (int)live.size(),
                                        snap.data(), (int)snap.size()),
               Q4SlabSuffixKind::Live, 5, 2));
    // Empty suffix is not Live (manager handles exact snapshot separately, otherwise fallback).
    CHECK(same(q4_slab_plan_live_suffix(prompt_empty_live.data(), (int)prompt_empty_live.size(), true, false,
                                        (int)live.size(), live.data(), (int)live.size(),
                                        nullptr, 0),
               Q4SlabSuffixKind::None, 0, 0));
    CHECK(same(q4_slab_plan_live_suffix(prompt_empty_snap.data(), (int)prompt_empty_snap.size(), false, false,
                                        0, nullptr, 0, snap.data(), (int)snap.size()),
               Q4SlabSuffixKind::None, 0, 0));

    // Snapshot fallback when live is inactive/poisoned/not matching.
    CHECK(same(q4_slab_plan_live_suffix(prompt_snap.data(), (int)prompt_snap.size(), false, false,
                                        0, nullptr, 0, snap.data(), (int)snap.size()),
               Q4SlabSuffixKind::RestoreSnapshot, 3, 1));
    CHECK(same(q4_slab_plan_live_suffix(prompt_snap.data(), (int)prompt_snap.size(), true, true,
                                        (int)live.size(), live.data(), (int)live.size(),
                                        snap.data(), (int)snap.size()),
               Q4SlabSuffixKind::RestoreSnapshot, 3, 1));
    // Mismatch in the generated part: Live rejects, snapshot fallback restores the original prefix.
    CHECK(same(q4_slab_plan_live_suffix(prompt_mismatch_gen.data(), (int)prompt_mismatch_gen.size(), true, false,
                                        (int)live.size(), live.data(), (int)live.size(),
                                        snap.data(), (int)snap.size()),
               Q4SlabSuffixKind::RestoreSnapshot, 3, 3));
    // Mismatch in the generated part with no snapshot: None.
    CHECK(same(q4_slab_plan_live_suffix(prompt_mismatch_gen.data(), (int)prompt_mismatch_gen.size(), true, false,
                                        (int)live.size(), live.data(), (int)live.size(),
                                        nullptr, 0),
               Q4SlabSuffixKind::None, 0, 0));
    // Prefix mismatch with both: None.
    CHECK(same(q4_slab_plan_live_suffix(prompt_mismatch_prefix.data(), (int)prompt_mismatch_prefix.size(), true, false,
                                        (int)live.size(), live.data(), (int)live.size(),
                                        snap.data(), (int)snap.size()),
               Q4SlabSuffixKind::None, 0, 0));
    // Token-history length must equal slab_valid_tokens; a stale longer/shorter history is not Live.
    CHECK(same(q4_slab_plan_live_suffix(prompt_live.data(), (int)prompt_live.size(), true, false,
                                        (int)live.size(), live.data(), (int)live.size() - 1,
                                        snap.data(), (int)snap.size()),
               Q4SlabSuffixKind::RestoreSnapshot, 3, 4));
    CHECK(same(q4_slab_plan_live_suffix(prompt_live.data(), (int)prompt_live.size(), true, false,
                                        (int)live.size(), live.data(), (int)live.size() + 1,
                                        snap.data(), (int)snap.size()),
               Q4SlabSuffixKind::RestoreSnapshot, 3, 4));
    // Null/empty prompt inputs fail closed to None.
    CHECK(same(q4_slab_plan_live_suffix(nullptr, 0, true, false, 5, live.data(), 5, snap.data(), 3),
               Q4SlabSuffixKind::None, 0, 0));
    CHECK(same(q4_slab_plan_live_suffix(prompt_live.data(), 0, true, false, 5, live.data(), 5, snap.data(), 3),
               Q4SlabSuffixKind::None, 0, 0));
}
} // namespace

int main() {
    test_env_parse();
    test_live_and_snapshot_plan();
    std::printf("test_qwen4_slab_live_suffix_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
