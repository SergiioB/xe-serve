// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the host-only slab live/suffix continuation planner
// (src/qwen4_slab_live_suffix.hpp):
//   1. strict Live prefix planning (non-empty suffix, empty suffix rejected).
//   2. RestoreSnapshot fallback when live state is inactive/poisoned/stale or
//      diverges in the generated part.
//   3. None on empty suffix, no prefix, or mismatch.
//   4. Strict XE_KV_SLAB_LIVE_SUFFIX env parsing.
//   5. Opt-in batch-suffix env/planner, chunking, fallback guards and fail-closed
//      selection-tile planning.

#include "qwen4_slab_engine.hpp"
#include "qwen4_slab_live_suffix.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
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

void test_batch_suffix_env_and_plan() {
    CHECK(!q4_slab_parse_batch_suffix_env(nullptr));
    CHECK(!q4_slab_parse_batch_suffix_env(""));
    CHECK(!q4_slab_parse_batch_suffix_env("0"));
    CHECK(q4_slab_parse_batch_suffix_env("1"));
    CHECK(throws_containing([] { q4_slab_parse_batch_suffix_env("true"); }, "must be 0 or 1"));

    CHECK(q4_slab_parse_batch_suffix_chunk_env(nullptr) == 0);
    CHECK(q4_slab_parse_batch_suffix_chunk_env("") == 0);
    CHECK(q4_slab_parse_batch_suffix_chunk_env("0") == 0);
    CHECK(q4_slab_parse_batch_suffix_chunk_env("2") == 2);
    CHECK(q4_slab_parse_batch_suffix_chunk_env("2048") == 2048);
    CHECK(throws_containing([] { q4_slab_parse_batch_suffix_chunk_env("1"); }, "out of range"));
    CHECK(throws_containing([] { q4_slab_parse_batch_suffix_chunk_env("2049"); }, "out of range"));
    CHECK(throws_containing([] { q4_slab_parse_batch_suffix_chunk_env("12x"); }, "non-negative"));

    CHECK(q4_slab_resolve_batch_suffix_env(nullptr, nullptr) == (Q4SlabBatchSuffixEnv{}));
    CHECK(q4_slab_resolve_batch_suffix_env("0", "") == (Q4SlabBatchSuffixEnv{}));
    CHECK(throws_containing([] { (void)q4_slab_resolve_batch_suffix_env("0", "64"); },
                            "requires XE_KV_SLAB_BATCH_SUFFIX=1"));
    CHECK(throws_containing([] { (void)q4_slab_resolve_batch_suffix_env(nullptr, "0"); },
                            "requires XE_KV_SLAB_BATCH_SUFFIX=1"));
    const auto on_default = q4_slab_resolve_batch_suffix_env("1", nullptr);
    CHECK(on_default.enabled && on_default.chunk_tokens == kQ4SlabBatchSuffixChunkDefault);
    CHECK(!on_default.exact_rows);
    const auto on_auto = q4_slab_resolve_batch_suffix_env("1", "0");
    CHECK(on_auto.enabled && on_auto.chunk_tokens == kQ4SlabBatchSuffixChunkDefault);
    const auto on_256 = q4_slab_resolve_batch_suffix_env("1", "256");
    CHECK(on_256.enabled && on_256.chunk_tokens == 256 && !on_256.exact_rows);

    // Exact-row mode: strict 0/1 env, cross-env guard, M<=8 chunk cap and default 8.
    CHECK(!q4_slab_parse_batch_suffix_exact_env(nullptr));
    CHECK(!q4_slab_parse_batch_suffix_exact_env(""));
    CHECK(!q4_slab_parse_batch_suffix_exact_env("0"));
    CHECK(q4_slab_parse_batch_suffix_exact_env("1"));
    CHECK(throws_containing([] { q4_slab_parse_batch_suffix_exact_env("true"); }, "must be 0 or 1"));
    CHECK(throws_containing([] { (void)q4_slab_resolve_batch_suffix_env("0", nullptr, "1"); },
                            "requires XE_KV_SLAB_BATCH_SUFFIX=1"));
    CHECK(throws_containing([] { (void)q4_slab_resolve_batch_suffix_env("0", nullptr, "0"); },
                            "requires XE_KV_SLAB_BATCH_SUFFIX=1"));
    const auto ex_auto = q4_slab_resolve_batch_suffix_env("1", nullptr, "1");
    CHECK(ex_auto.enabled && ex_auto.exact_rows &&
          ex_auto.chunk_tokens == kQ4SlabBatchSuffixExactRows);
    const auto ex_zero_chunk = q4_slab_resolve_batch_suffix_env("1", "0", "1");
    CHECK(ex_zero_chunk.enabled && ex_zero_chunk.exact_rows &&
          ex_zero_chunk.chunk_tokens == kQ4SlabBatchSuffixExactRows);
    for (int c = 2; c <= kQ4SlabBatchSuffixExactRows; ++c) {
        const auto ex_c = q4_slab_resolve_batch_suffix_env("1", std::to_string(c).c_str(), "1");
        CHECK(ex_c.enabled && ex_c.exact_rows && ex_c.chunk_tokens == c);
    }
    CHECK(throws_containing([] { (void)q4_slab_resolve_batch_suffix_env("1", "16", "1"); },
                            "requires XE_KV_SLAB_BATCH_SUFFIX_CHUNK <= 8"));
    CHECK(throws_containing([] { (void)q4_slab_resolve_batch_suffix_env("1", "32", "1"); },
                            "requires XE_KV_SLAB_BATCH_SUFFIX_CHUNK <= 8"));
    const auto fast_explicit_off = q4_slab_resolve_batch_suffix_env("1", nullptr, "0");
    CHECK(fast_explicit_off.enabled && !fast_explicit_off.exact_rows &&
          !fast_explicit_off.fast_exact_rows &&
          fast_explicit_off.chunk_tokens == kQ4SlabBatchSuffixChunkDefault);

    // Fast exact-row mode: strict 0/1 env, requires BATCH_SUFFIX=1, incompatible with EXACT=1,
    // allows any chunk (2..2048) with the normal default chunk.
    CHECK(!q4_slab_parse_batch_suffix_fast_exact_env(nullptr));
    CHECK(!q4_slab_parse_batch_suffix_fast_exact_env(""));
    CHECK(!q4_slab_parse_batch_suffix_fast_exact_env("0"));
    CHECK(q4_slab_parse_batch_suffix_fast_exact_env("1"));
    CHECK(throws_containing([] { q4_slab_parse_batch_suffix_fast_exact_env("true"); }, "must be 0 or 1"));
    CHECK(throws_containing([] { (void)q4_slab_resolve_batch_suffix_env("0", nullptr, nullptr, "1"); },
                            "requires XE_KV_SLAB_BATCH_SUFFIX=1"));
    CHECK(throws_containing([] { (void)q4_slab_resolve_batch_suffix_env("1", nullptr, "1", "1"); },
                            "incompatible with XE_KV_SLAB_BATCH_SUFFIX_EXACT=1"));
    const auto fx_default = q4_slab_resolve_batch_suffix_env("1", nullptr, nullptr, "1");
    CHECK(fx_default.enabled && fx_default.fast_exact_rows && !fx_default.exact_rows &&
          fx_default.chunk_tokens == kQ4SlabBatchSuffixChunkDefault);
    const auto fx_1024 = q4_slab_resolve_batch_suffix_env("1", "1024", nullptr, "1");
    CHECK(fx_1024.enabled && fx_1024.fast_exact_rows && fx_1024.chunk_tokens == 1024);

    // M-invariant row budget classification: 1..8 exact decode/verify family, >8 prefill families.
    for (int rows = 1; rows <= 8; ++rows) CHECK(q4_slab_batch_rows_are_m_invariant(rows));
    for (int rows : {0, 9, 16, 32, 64, 1024}) CHECK(!q4_slab_batch_rows_are_m_invariant(rows));

    // Disabled => explicit rollback to M=1 fallback.
    CHECK(q4_slab_plan_batch_suffix(false, 1030, 128, 2048, true, true, false, false,
                                    false, false, false) == (Q4SlabBatchSuffixPlan{}));
    // Enabled with all guards satisfied => chunked plan.
    const auto p1030 = q4_slab_plan_batch_suffix(true, 1030, 128, 2048, true, true, false,
                                                 false, false, false, false);
    CHECK(p1030.use_batch && p1030.chunk_tokens == 128 && p1030.chunks == 9);
    const auto p256 = q4_slab_plan_batch_suffix(true, 256, 128, 2048, true, true, false,
                                                false, false, false, false);
    CHECK(p256.use_batch && p256.chunk_tokens == 128 && p256.chunks == 2);
    const auto p127 = q4_slab_plan_batch_suffix(true, 127, 128, 2048, true, true, false,
                                                false, false, false, false);
    CHECK(p127.use_batch && p127.chunks == 1);
    // Any unsupported feature or degenerate suffix falls back to M=1.
    CHECK(!q4_slab_plan_batch_suffix(true, 1, 128, 2048, true, true, false, false, false,
                                     false, false).use_batch);
    CHECK(!q4_slab_plan_batch_suffix(true, 1030, 128, 2048, false, true, false, false, false,
                                     false, false).use_batch);
    CHECK(!q4_slab_plan_batch_suffix(true, 1030, 128, 2048, true, false, false, false, false,
                                     false, false).use_batch);
    CHECK(!q4_slab_plan_batch_suffix(true, 1030, 128, 2048, true, true, true, false, false,
                                     false, false).use_batch); // vision/mRoPE
    CHECK(!q4_slab_plan_batch_suffix(true, 1030, 128, 2048, true, true, false, true, false,
                                     false, false).use_batch); // MTP
    CHECK(!q4_slab_plan_batch_suffix(true, 1030, 128, 2048, true, true, false, false, true,
                                     false, false).use_batch); // structured
    CHECK(!q4_slab_plan_batch_suffix(true, 1030, 128, 2048, true, true, false, false, false,
                                     true, false).use_batch); // thinking budget
    CHECK(!q4_slab_plan_batch_suffix(true, 1030, 128, 2048, true, true, false, false, false,
                                     false, true).use_batch); // poisoned graph
    // Exact-row planner plans chunks 2/4/8 and fails closed for 16/32 (non-M=1 prefill families).
    for (int c : {2, 4, 8}) {
        const auto pe = q4_slab_plan_batch_suffix(true, 1030, c, 2048, true, true, false, false,
                                                  false, false, false, /*exact_rows=*/true);
        CHECK(pe.use_batch && pe.exact_rows && pe.chunk_tokens == c &&
              pe.chunks == (1030 + c - 1) / c);
    }
    for (int c : {16, 32}) {
        CHECK(throws_containing([&] {
            (void)q4_slab_plan_batch_suffix(true, 1030, c, 2048, true, true, false, false, false,
                                            false, false, /*exact_rows=*/true);
        }, "exceeds M-invariant row budget"));
        // Tiny-chunk fast mode still plans explicitly (diagnostic / token-only path).
        const auto pf = q4_slab_plan_batch_suffix(true, 1030, c, 2048, true, true, false, false,
                                                  false, false, false, /*exact_rows=*/false);
        CHECK(pf.use_batch && !pf.exact_rows && pf.chunk_tokens == c);
    }
    // Exact-row guard still falls back to M=1 for unsupported features.
    CHECK(!q4_slab_plan_batch_suffix(true, 1030, 8, 2048, true, true, true, false, false, false,
                                     false, /*exact_rows=*/true).use_batch);
    // Malformed explicit chunk config fails closed, never silently clamps.
    CHECK(throws_containing([] {
        (void)q4_slab_plan_batch_suffix(true, 1030, 1, 2048, true, true, false, false, false,
                                        false, false);
    }, "Fail-closed"));
    CHECK(throws_containing([] {
        (void)q4_slab_plan_batch_suffix(true, 1030, 2048, 1024, true, true, false, false, false,
                                        false, false);
    }, "Fail-closed"));
}

void test_strict_prefill_exact_policy() {
    const Q4SlabBatchSuffixEnv off{};
    const Q4SlabBatchSuffixEnv fast{true, 128, false, false};
    const Q4SlabBatchSuffixEnv exact{true, 8, true, false};
    const Q4SlabBatchSuffixEnv fast_exact{true, 2048, false, true};

    // Default serving (all opt-in stack flags off) keeps the default fused prefill kernels.
    CHECK(!q4_slab_prefix_suffix_exact_required(false, off, 0));
    // Non-exact batch suffix mode alone makes no strict prefix+suffix promise.
    CHECK(!q4_slab_prefix_suffix_exact_required(false, fast, 0));
    // Live suffix, strict batch suffix rows, and system-map prefix restore all route to legacy
    // prefill kernels so cached-prefix state stays consistent with cold full-prompt prefill.
    CHECK(q4_slab_prefix_suffix_exact_required(true, off, 0));
    CHECK(q4_slab_prefix_suffix_exact_required(false, off, 1));
    CHECK(q4_slab_prefix_suffix_exact_required(false, exact, 0));
    CHECK(q4_slab_prefix_suffix_exact_required(false, fast_exact, 0));

    auto clear = [] {
        ::unsetenv("XE_KV_SLAB_LIVE_SUFFIX");
        ::unsetenv("XE_KV_SLAB_BATCH_SUFFIX");
        ::unsetenv("XE_KV_SLAB_BATCH_SUFFIX_CHUNK");
        ::unsetenv("XE_KV_SLAB_BATCH_SUFFIX_EXACT");
        ::unsetenv("XE_KV_SLAB_BATCH_SUFFIX_FAST_EXACT");
        ::unsetenv("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP");
    };
    clear();
    CHECK(!q4_slab_prefix_suffix_exact_required_from_env());
    ::setenv("XE_KV_SLAB_LIVE_SUFFIX", "1", 1);
    CHECK(q4_slab_prefix_suffix_exact_required_from_env());
    clear();
    ::setenv("XE_KV_SLAB_BATCH_SUFFIX", "1", 1);
    CHECK(!q4_slab_prefix_suffix_exact_required_from_env());
    ::setenv("XE_KV_SLAB_BATCH_SUFFIX_FAST_EXACT", "1", 1);
    CHECK(q4_slab_prefix_suffix_exact_required_from_env());
    ::setenv("XE_KV_SLAB_BATCH_SUFFIX_FAST_EXACT", "0", 1);
    ::setenv("XE_KV_SLAB_BATCH_SUFFIX_EXACT", "1", 1);
    CHECK(q4_slab_prefix_suffix_exact_required_from_env());
    clear();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "1", 1);
    CHECK(q4_slab_prefix_suffix_exact_required_from_env());
    clear();
    ::setenv("XE_KV_SLAB_LIVE_SUFFIX", "true", 1);
    CHECK(throws_containing([] { (void)q4_slab_prefix_suffix_exact_required_from_env(); },
                            "must be 0 or 1"));
    clear();

    // Wiring contract: Qwen4Engine must consume the policy and gate only the newer upstream
    // Wave 10B/EXL3 prefill fusions that are not row-invariant across the <64 vs >=64 tail-chunk
    // threshold; recovered 53df bit-exact opt-ins stay enabled in strict mode.
    std::ifstream in("src/qwen4_model.cpp");
    CHECK(in.good());
    const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(src.find("q4_slab_prefix_suffix_exact_required(") != std::string::npos);
    CHECK(src.find("!slab_strict_prefill_exact_ && !use_conv_wy_fuse") != std::string::npos);
    CHECK(src.find("!slab_strict_prefill_exact_ && !no_gdn_norm_pipe") != std::string::npos);
    CHECK(src.find("!slab_strict_prefill_exact_ && !no_wy_recur_v2") != std::string::npos);
    CHECK(src.find("!slab_strict_prefill_exact_ && g32_hc") != std::string::npos);
    CHECK(src.find("!slab_strict_prefill_exact_ && !no_qsa_2d") != std::string::npos);
    CHECK(src.find("!slab_strict_prefill_exact_ && !no_qsa_sparse_2d") != std::string::npos);
    CHECK(src.find("const bool fuse_out_exl3_actq = (!slab_strict_prefill_exact_") != std::string::npos);
    CHECK(src.find("if (!exact_m1 && !slab_strict_prefill_exact_ && M > kMaxSingleVerifyM && !has_sh_down_lora") != std::string::npos);
    CHECK(src.find("} else if (!exact_m1 && !slab_strict_prefill_exact_ && M > kMaxSingleVerifyM && !has_sh_down_lora") != std::string::npos);
    // Recovered 53df opt-ins are NOT disabled by slab_strict_prefill_exact_.
    CHECK(src.find("if (dense_m64_v2 && !exact_m1 && mr >= 64 &&") != std::string::npos);
    CHECK(src.find("const bool recur_fix_geom = (k_gdn_wy_recur_fix_ != nullptr &&") != std::string::npos);
    CHECK(src.find("ze_kernel_handle_t k_wy_prep = (k_gdn_wy_prep_slim_ != nullptr)") != std::string::npos);
    CHECK(src.find("const bool wy_prep_fix_geom = (fresh_prefill &&") != std::string::npos);
    CHECK(src.find("if (!hist_done && fresh_prefill_active_ && k_idx_topk512_fused_ != nullptr &&") != std::string::npos);
    CHECK(src.find("const bool qsa_prefill_ctx = qsa_qhoist &&") != std::string::npos);
    CHECK(src.find("const bool qsa_prefill_bal = qsa_qhoist &&") != std::string::npos);
    CHECK(src.find("const bool idx_full = !idx_kpack && idx_dg2 &&") != std::string::npos);
    CHECK(src.find("explicit FreshPrefillScope(bool& f)") != std::string::npos);
    CHECK(src.find("const bool apack_partial_ok = !resident_moe &&") != std::string::npos);
    CHECK(src.find("if (!moe_apack_fused_ ||") != std::string::npos);
    CHECK(src.find("const ze_kernel_handle_t gu_pk_k =") != std::string::npos);
    CHECK(src.find("!slab_strict_prefill_exact_ && mr >= 64") == std::string::npos);
    CHECK(src.find("fresh_prefill_active_, !slab_strict_prefill_exact_") == std::string::npos);
    CHECK(src.find("fresh_prefill_active_ && !slab_strict_prefill_exact_") == std::string::npos);
    CHECK(src.find("qsa_qhoist && !slab_strict_prefill_exact_") == std::string::npos);
    CHECK(src.find("if (slab_strict_prefill_exact_ || !moe_apack_fused_") == std::string::npos);
    CHECK(src.find("apack_opt_ok") == std::string::npos);
}

void test_slab_only_opt_env_handoff_policy() {
    const char* flags[] = {
        "XE_QSA_SLAB_ATTN_FAST", "XE_QSA_SLAB_ATTN_GEOM", "XE_QSA_SLAB_ATTN_GEOM2",
        "XE_QKV_SLAB_PACKED", "XE_QKV_SLAB_TRIG", "XE_QKV_SLAB_TRIG4",
        "XE_QKV_SLAB_FIX", "XE_QKV_SLAB_TRIGTAB", "XE_QSA_QK_POOL_TRIGTAB",
    };
    auto clear = [] {
        ::unsetenv("XE_KV_SLAB_TOKENS");
        ::unsetenv("XE_KV_SLAB_INPROCESS");
        ::unsetenv("XE_QSA_SLAB_ATTN_FAST");
        ::unsetenv("XE_QSA_SLAB_ATTN_GEOM");
        ::unsetenv("XE_QSA_SLAB_ATTN_GEOM2");
        ::unsetenv("XE_QKV_SLAB_PACKED");
        ::unsetenv("XE_QKV_SLAB_TRIG");
        ::unsetenv("XE_QKV_SLAB_TRIG4");
        ::unsetenv("XE_QKV_SLAB_FIX");
        ::unsetenv("XE_QKV_SLAB_TRIGTAB");
        ::unsetenv("XE_QSA_QK_POOL_TRIGTAB");
    };
    clear();
    // Prod in-process long-context slab env: all recovered slab-only flags enabled with
    // XE_KV_SLAB_TOKENS=32768. Slab mode accepts the valid combination.
    ::setenv("XE_KV_SLAB_INPROCESS", "1", 1);
    ::setenv("XE_KV_SLAB_TOKENS", "32768", 1);
    for (const char* f : flags) ::setenv(f, "1", 1);
    const Q4SlabRecoveredOptEnv prod = q4_slab_recovered_opt_env_from_env();
    CHECK(prod.qsa_slab_attn_fast && prod.qsa_slab_attn_geom && prod.qsa_slab_attn_geom2);
    CHECK(prod.qkv_slab_packed && prod.qkv_slab_trig && prod.qkv_slab_trig4);
    CHECK(prod.qkv_slab_fix && prod.qkv_slab_trigtab && prod.qk_pool_trigtab);
    q4_slab_validate_recovered_opt_env(true, prod);
    CHECK(q4_slab_effective_recovered_opt_env(true, prod) == prod);
    // In-process handoff constructs its internal baseline engine with XE_KV_SLAB_TOKENS
    // forced to 0 while outer prod env still has these flags: it must ignore them and
    // skip slab-only kernel load/dispatch instead of failing closed on the dependency.
    const Q4SlabRecoveredOptEnv baseline = q4_slab_effective_recovered_opt_env(false, prod);
    CHECK(baseline == Q4SlabRecoveredOptEnv{});
    // The slab engine still requires valid slab tokens/geometry.
    CHECK(q4_slab_validate_config(32768, 131072).empty());
    CHECK(q4_slab_validate_config(32768, 262144).empty());
    CHECK(!q4_slab_validate_config(16384, 131072).empty());
    CHECK(!q4_slab_validate_config(32768, 8192).empty());
    CHECK(throws_containing([] { (void)q4_slab_parse_tokens_env("abc"); },
                            "must be a non-negative integer"));
    // Missing XE_KV_SLAB_TOKENS fails closed for every one of the nine flags.
    for (const char* f : flags) {
        clear();
        ::setenv(f, "1", 1);
        const Q4SlabRecoveredOptEnv one = q4_slab_recovered_opt_env_from_env();
        CHECK(throws_containing([&] { q4_slab_validate_recovered_opt_env(false, one); },
                                "requires XE_KV_SLAB_TOKENS"));
    }
    // Invalid 0|1 values fail closed during env parsing.
    clear();
    ::setenv("XE_QKV_SLAB_PACKED", "true", 1);
    CHECK(throws_containing([] { (void)q4_slab_recovered_opt_env_from_env(); },
                            "must be 0 or 1"));
    clear();
    ::setenv("XE_QSA_SLAB_ATTN_GEOM", "2", 1);
    CHECK(throws_containing([] { (void)q4_slab_recovered_opt_env_from_env(); },
                            "must be 0 or 1"));
    clear();
    // Slab-mode cross-flag prerequisites remain fail-closed.
    Q4SlabRecoveredOptEnv f;
    f.qkv_slab_trig = true;
    CHECK(throws_containing([&] { q4_slab_validate_recovered_opt_env(true, f); },
                            "XE_QKV_SLAB_TRIG=1 requires XE_QKV_SLAB_PACKED=1"));
    f = {};
    f.qkv_slab_trig4 = true;
    CHECK(throws_containing([&] { q4_slab_validate_recovered_opt_env(true, f); },
                            "XE_QKV_SLAB_TRIG4=1 requires XE_QKV_SLAB_PACKED=1"));
    f = {};
    f.qkv_slab_fix = true;
    CHECK(throws_containing([&] { q4_slab_validate_recovered_opt_env(true, f); },
                            "XE_QKV_SLAB_FIX=1 requires XE_QKV_SLAB_PACKED=1"));
    f = {};
    f.qkv_slab_packed = true;
    f.qkv_slab_trig = f.qkv_slab_trig4 = f.qkv_slab_fix = true;
    q4_slab_validate_recovered_opt_env(true, f);

    // Source wiring contract: engine masks slab-only flags off when slab tokens <= 0,
    // slab_validate_config returns early for the baseline engine, and main startup
    // validates the flags for both slab-enabled and slab-disabled requests.
    std::ifstream model_in("src/qwen4_model.cpp");
    CHECK(model_in.good());
    const std::string model_src((std::istreambuf_iterator<char>(model_in)), std::istreambuf_iterator<char>());
    CHECK(model_src.find("q4_slab_effective_recovered_opt_env(slab_tokens_ > 0, slab_opt)") != std::string::npos);
    CHECK(model_src.find("env_switch(\"XE_QKV_SLAB_PACKED\", false)") != std::string::npos);
    CHECK(model_src.find("env_switch(\"XE_QKV_SLAB_TRIG\", false)") != std::string::npos);
    CHECK(model_src.find("if (qkv_slab_trig_)") != std::string::npos);
    CHECK(model_src.find("if (slab_tokens_ <= 0) return;") != std::string::npos);
    CHECK(model_src.find("XE_QSA_SLAB_ATTN_GEOM requires XE_KV_SLAB_TOKENS") == std::string::npos);
    std::ifstream main_in("src/main.cpp");
    CHECK(main_in.good());
    const std::string main_src((std::istreambuf_iterator<char>(main_in)), std::istreambuf_iterator<char>());
    CHECK(main_src.find("q4_slab_recovered_opt_env_from_env()") != std::string::npos);
    CHECK(main_src.find("q4_slab_validate_recovered_opt_env(false, slab_recovered_opt_env)") != std::string::npos);
    CHECK(main_src.find("q4_slab_validate_recovered_opt_env(true, slab_recovered_opt_env)") != std::string::npos);
    CHECK(main_src.find("if (slab_tok != 32768) inproc_fail(") != std::string::npos);
    clear();
}

void test_selection_tile_plan() {
    auto make_sel = [](int rows, std::vector<int32_t> base) {
        std::vector<int32_t> out((size_t)rows * kQ4SlabSelGroups, -1);
        for (int r = 0; r < rows; ++r) {
            for (size_t i = 0; i < base.size(); ++i) {
                const int g = base[i] + r;
                out[(size_t)r * kQ4SlabSelGroups + i] = (g >= 0) ? g : -1;
            }
        }
        return out;
    };
    // pos0 must give complete_groups >= 513 for 512 selected groups.
    const int pos0 = 2051;
    auto sel = make_sel(1, {0, 1, 2});
    auto tiles = q4_slab_plan_selection_tiles(sel.data(), 1, pos0, 4096, 8192, 8);
    CHECK(tiles.size() == 1 && tiles[0].row0 == 0 && tiles[0].rows == 1 && tiles[0].distinct_groups == 3);

    // Heavy overlap packs many rows into one tile.
    auto same = std::vector<int32_t>((size_t)4 * kQ4SlabSelGroups, -1);
    for (int r = 0; r < 4; ++r) {
        same[(size_t)r * kQ4SlabSelGroups + 0] = 0;
        same[(size_t)r * kQ4SlabSelGroups + 1] = 1;
    }
    tiles = q4_slab_plan_selection_tiles(same.data(), 4, pos0, 4096, 8192, 2);
    CHECK(tiles.size() == 1 && tiles[0].rows == 4 && tiles[0].distinct_groups == 2);

    // Distinct rows are split so each tile's union fits the free slot budget.
    auto distinct = make_sel(3, {0, 1});
    // row0 selects {0,1}, row1 {1,2}, row2 {2,3}; budget=3 => tile1 {0,1,2} fits two rows,
    // tile2 {2,3} fits one row.
    tiles = q4_slab_plan_selection_tiles(distinct.data(), 3, pos0, 4096, 3, 0);
    CHECK(tiles.size() == 2);
    CHECK(tiles[0].row0 == 0 && tiles[0].rows == 2 && tiles[0].distinct_groups == 3);
    CHECK(tiles[1].row0 == 2 && tiles[1].rows == 1 && tiles[1].distinct_groups == 2);

    // max_tile_rows caps the attention row tile independently of the union budget.
    tiles = q4_slab_plan_selection_tiles(same.data(), 4, pos0, 4096, 8192, 0, /*max_tile_rows=*/2);
    CHECK(tiles.size() == 2);
    CHECK(tiles[0].row0 == 0 && tiles[0].rows == 2 && tiles[0].distinct_groups == 2);
    CHECK(tiles[1].row0 == 2 && tiles[1].rows == 2 && tiles[1].distinct_groups == 2);

    // Fused planner returns each tile's unique selected groups (no duplicates, in row order).
    {
        std::vector<std::vector<int>> tg;
        auto t = q4_slab_plan_selection_tiles(distinct.data(), 3, pos0, 4096, 3, 0, 0, &tg);
        CHECK(t.size() == 2 && tg.size() == 2);
        CHECK((tg[0] == std::vector<int>{0, 1, 2}));
        CHECK((tg[1] == std::vector<int>{2, 3}));
        std::vector<std::vector<int>> tg2;
        auto t2 = q4_slab_plan_selection_tiles(same.data(), 4, pos0, 4096, 8192, 0, /*max_tile_rows=*/2, &tg2);
        CHECK(t2.size() == 2 && tg2.size() == 2);
        CHECK((tg2[0] == std::vector<int>{0, 1}) && (tg2[1] == std::vector<int>{0, 1}));
        // rows == 0 clears any previous output.
        std::vector<std::vector<int>> stale = {{7}};
        CHECK(q4_slab_plan_selection_tiles(sel.data(), 0, pos0, 4096, 8192, 0, 0, &stale).empty());
        CHECK(stale.empty());
    }

    // A single row exceeding the slot budget fails closed (even if a malformed group follows the overflow).
    {
        std::vector<int32_t> over((size_t)kQ4SlabSelGroups, -1);
        over[0] = 0; over[1] = 1; over[2] = 2; over[3] = 9999;
        CHECK(throws_containing([&] {
            (void)q4_slab_plan_selection_tiles(over.data(), 1, pos0, 4096, /*num_slots=*/2, 0);
        }, "budget"));
    }
    std::vector<int32_t> wide((size_t)kQ4SlabSelGroups, -1);
    for (int i = 0; i < 4; ++i) wide[(size_t)i] = i;
    CHECK(throws_containing([&] {
        (void)q4_slab_plan_selection_tiles(wide.data(), 1, pos0, 4096, 3, 0);
    }, "Fail-closed"));

    // Group selection beyond a row's complete groups fails closed.
    std::vector<int32_t> bad((size_t)kQ4SlabSelGroups, -1);
    bad[0] = 512; // pos 2051 => complete_groups 513; ok
    CHECK(!q4_slab_plan_selection_tiles(bad.data(), 1, pos0, 4096, 8192, 0).empty());
    bad[0] = 513; // beyond complete groups for pos 2051
    CHECK(throws_containing([&] {
        (void)q4_slab_plan_selection_tiles(bad.data(), 1, pos0, 4096, 8192, 0);
    }, "out of range"));
    // Row m=1 has pos 2052 => complete_groups 513 still; group 513 invalid there too.
    bad[0] = 513;
    CHECK(throws_containing([&] {
        (void)q4_slab_plan_selection_tiles(bad.data(), 2, pos0, 4096, 8192, 0);
    }, "out of range"));
    // Null/invalid arguments fail closed.
    CHECK(throws_containing([&] {
        (void)q4_slab_plan_selection_tiles(nullptr, 1, pos0, 4096, 8192, 0);
    }, "Fail-closed"));
    CHECK(throws_containing([&] {
        (void)q4_slab_plan_selection_tiles(sel.data(), 1, pos0, 4096, 0, 0);
    }, "Fail-closed"));
    CHECK(throws_containing([&] {
        (void)q4_slab_plan_selection_tiles(sel.data(), 1, pos0, 4096, 8192, 8192);
    }, "Fail-closed"));
}
} // namespace

int main() {
    test_env_parse();
    test_live_and_snapshot_plan();
    test_batch_suffix_env_and_plan();
    test_strict_prefill_exact_policy();
    test_slab_only_opt_env_handoff_policy();
    test_selection_tile_plan();
    std::printf("test_qwen4_slab_live_suffix_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
