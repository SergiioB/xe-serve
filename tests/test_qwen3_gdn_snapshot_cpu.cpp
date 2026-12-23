// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks of the Qwen3 hybrid Tier-2 GDN snapshot layout and the generic LineagePrefixCache contract used
// by the Qwen3 session path: breakpoint planning, live extension, snapshot restore, mode mismatch and fail-closed reset.

#include "../src/lineage_prefix_cache.hpp"
#include "../src/qwen3_gdn_snapshot.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_checks = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_checks;
}

Qwen3GdnSnapshot fake_snapshot(size_t rank_bytes, int ranks, uint8_t seed) {
    Qwen3GdnSnapshot s;
    s.rank_state.resize((size_t)ranks);
    for (int r = 0; r < ranks; ++r) {
        s.rank_state[(size_t)r].resize(rank_bytes);
        for (size_t i = 0; i < rank_bytes; ++i)
            s.rank_state[(size_t)r][i] = (uint8_t)(seed + r * 7 + i * 3);
    }
    return s;
}

std::vector<int> seq(int n, int base = 1, int step = 3) {
    std::vector<int> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = base + step * i;
    return v;
}

void test_snapshot_layout_and_validation() {
    const int hv = 48, c_qkv = 10240, layers = 48;
    const size_t s_f32 = q3_gdn_snapshot_sstate_bytes(GdnStateDtype::F32, hv);
    const size_t s_bf16 = q3_gdn_snapshot_sstate_bytes(GdnStateDtype::BF16, hv);
    check(s_f32 == (size_t)hv * 128ULL * 128ULL * 4ULL, "FP32 S_state bytes");
    check(s_bf16 * 2 == s_f32, "BF16 S_state is half of FP32");
    const size_t conv = q3_gdn_snapshot_conv_bytes(c_qkv);
    check(conv == 16ULL * (size_t)c_qkv * 2ULL, "conv ring bytes");
    const size_t rank_f32 = q3_gdn_snapshot_rank_bytes(layers, c_qkv, hv, GdnStateDtype::F32);
    check(rank_f32 == (size_t)layers * (s_f32 + conv), "rank bytes are layers * (S_state + conv)");

    Qwen3GdnSnapshot s;
    s.state_dtype = (int)GdnStateDtype::F32;
    s.linear_layers = layers;
    s.c_qkv = c_qkv;
    s.n_v_heads = hv;
    s.rank_state.push_back(std::vector<uint8_t>(rank_f32, 0x5A));
    s.rank_state.push_back(std::vector<uint8_t>(rank_f32, 0xA5));
    check(s.bytes() == 2ULL * rank_f32, "snapshot bytes sum ranks");
    check(q3_gdn_snapshot_valid(s, 2, layers, c_qkv, hv, GdnStateDtype::F32), "valid TP=2 snapshot");
    check(!q3_gdn_snapshot_valid(s, 1, layers, c_qkv, hv, GdnStateDtype::F32), "reject wrong rank count");
    check(!q3_gdn_snapshot_valid(s, 2, layers, c_qkv, hv, GdnStateDtype::BF16), "reject wrong dtype");
    check(!q3_gdn_snapshot_valid(s, 2, layers - 1, c_qkv, hv, GdnStateDtype::F32), "reject wrong layer count");
    check(!q3_gdn_snapshot_valid(s, 2, layers, c_qkv + 1, hv, GdnStateDtype::F32), "reject wrong c_qkv");
    check(!q3_gdn_snapshot_valid(s, 2, layers, c_qkv, hv + 1, GdnStateDtype::F32), "reject wrong Hv");
    s.rank_state[1].pop_back();
    check(!q3_gdn_snapshot_valid(s, 2, layers, c_qkv, hv, GdnStateDtype::F32), "reject short rank blob");
    check(!q3_gdn_snapshot_valid(Qwen3GdnSnapshot{}, 1, layers, c_qkv, hv, GdnStateDtype::F32), "reject empty snapshot");
}

void test_breakpoint_planner() {
    const int think_open = 9001;
    // System+tools boundary requires >= 1024 system tokens and >= 256 remaining tokens.
    std::vector<int> p = seq(1600);
    auto bp = plan_lineage_breakpoints(p, 0, 1200, -1, true);
    check(bp.system_pos == 1200, "system boundary at system_prefix_tokens");
    check(bp.history_think_pos == 0 && bp.pre_think_pos == 0, "no think boundaries without think id");
    check(bp.capture_prompt_end, "prompt-end fallback when no trailing think");
    bp = plan_lineage_breakpoints(p, 0, 500, -1, true);
    check(bp.system_pos == 0, "small system prefix is not a boundary");
    bp = plan_lineage_breakpoints(p, 0, 1200, -1, false);
    check(bp.system_pos == 0 && !bp.capture_prompt_end, "checkpoints disabled");

    // Trailing <think> open: snapshot right before it, not at prompt end.
    std::vector<int> t = seq(100);
    t.back() = think_open;
    bp = plan_lineage_breakpoints(t, 0, 0, think_open, true);
    check(bp.pre_think_pos == 99, "pre-think boundary = n - 1");
    check(!bp.capture_prompt_end, "pre-think takes precedence over prompt-end");

    // Earlier reasoning block in history (client dropped trailing think on this turn).
    std::vector<int> h = seq(120);
    h[70] = think_open;
    bp = plan_lineage_breakpoints(h, 10, 0, think_open, true);
    check(bp.history_think_pos == 70, "history think boundary");
    check(bp.capture_prompt_end, "history think still captures prompt end");

    // Already matched prefix is respected.
    bp = plan_lineage_breakpoints(h, 80, 40, think_open, true);
    check(bp.history_think_pos == 0 && bp.system_pos == 0, "breakpoints before matched prefix are ignored");
}

using Cache = LineagePrefixCache<Qwen3GdnSnapshot>;

void test_lineage_cache_live_and_snapshot() {
    Cache cache(true, /*max_bytes=*/1ULL << 20, /*max_checkpoints=*/3);
    const auto p1 = seq(40);

    // Empty miss.
    Qwen3GdnSnapshot snap;
    auto m = cache.match_and_prepare(p1, false, &snap);
    check(m.kind == Cache::MatchKind::Miss && m.matched_len == 0 && m.miss_pos == 0 && m.miss_reason == "empty",
          "empty cache misses at 0");

    // Live extension: prompt extends the committed live token history strictly.
    cache.set_live(p1, false);
    check(cache.live_valid() && cache.live_len() == 40 && cache.reusable_len(seq(60)) == 40, "live reusable length");
    std::vector<int> p2 = p1;
    p2.push_back(777);
    p2.push_back(778);
    m = cache.match_and_prepare(p2, false, &snap);
    check(m.kind == Cache::MatchKind::Live && m.matched_len == 40 && m.miss_pos == -1, "live extension without restore");
    check(cache.hits_live == 1 && cache.saved_tokens == 40, "live hit counters");

    // Spec mode mismatch does not reuse a non-spec live state.
    auto m_spec = cache.match_and_prepare(p2, true, &snap);
    check(m_spec.kind == Cache::MatchKind::Miss && m_spec.miss_reason == "mode_mismatch_spec",
          "mode mismatch is explicit miss");
    check(!cache.live_valid(), "miss clears live state fail-closed");

    // Snapshot capture + strict-prefix reuse.
    const auto p3 = seq(64);
    Qwen3GdnSnapshot orig = fake_snapshot(4096, 2, 11);
    const uint64_t snap_bytes = orig.bytes();
    check(cache.record_checkpoint(std::vector<int>(p3.begin(), p3.begin() + 48), false, snap_bytes, orig),
          "record checkpoint");
    check(cache.num_checkpoints() == 1 && cache.cur_bytes() == snap_bytes, "checkpoint accounting");
    std::vector<int> p4(p3.begin(), p3.begin() + 56);
    p4.push_back(4242); // extends the 48-token checkpoint
    Qwen3GdnSnapshot got;
    m = cache.match_and_prepare(p4, false, &got);
    check(m.kind == Cache::MatchKind::Snapshot && m.matched_len == 48, "snapshot hit at checkpoint length");
    check(got.bytes() == snap_bytes && got.rank_state == orig.rank_state, "snapshot payload restored verbatim");
    check(cache.hits_snap == 1 && cache.saved_tokens == 40 + 48, "snapshot hit counters");
    check(cache.num_checkpoints() == 1, "snapshot restore keeps the matched checkpoint and drops deeper ones");

    // Snapshot mode mismatch is skipped with an explicit reason.
    check(cache.record_checkpoint(std::vector<int>(p3.begin(), p3.begin() + 48), false, snap_bytes,
                                  fake_snapshot(4096, 2, 12)), "record second checkpoint");
    m = cache.match_and_prepare(p4, true, &got);
    check(m.kind == Cache::MatchKind::Miss && m.miss_reason == "mode_mismatch_spec", "snapshot mode mismatch reason");

    // Divergent prompt misses and invalidates.
    check(cache.record_checkpoint(std::vector<int>(p3.begin(), p3.begin() + 50), false, snap_bytes,
                                  fake_snapshot(4096, 2, 13)), "record third checkpoint");
    std::vector<int> diverged = p3;
    diverged[10] += 1;
    m = cache.match_and_prepare(diverged, false, &got);
    check(m.kind == Cache::MatchKind::Miss && m.miss_pos == 10 && m.miss_reason == "token_mismatch",
          "divergent prompt misses at LCP position");
    check(cache.num_checkpoints() == 0 && !cache.live_valid(), "divergent miss clears cache");

    // checkpoint count eviction keeps earliest system checkpoint + newest, drops middle.
    Cache c2(true, 1ULL << 20, 2);
    check(c2.record_checkpoint(seq(10), false, 100, fake_snapshot(16, 1, 1)), "record cp10");
    check(c2.record_checkpoint(seq(20), false, 100, fake_snapshot(16, 1, 2)), "record cp20");
    check(c2.record_checkpoint(seq(30), false, 100, fake_snapshot(16, 1, 3)), "record cp30");
    check(c2.num_checkpoints() == 2 && c2.cur_bytes() == 200, "count cap enforced");
    std::vector<int> ext30 = seq(40);
    m = c2.match_and_prepare(ext30, false, &got);
    check(m.kind == Cache::MatchKind::Snapshot && m.matched_len == 30, "newest checkpoint kept after count cap");

    // Byte budget rejects oversized checkpoint without corrupting existing state.
    Cache c3(true, 250, 4);
    check(c3.record_checkpoint(seq(10), false, 200, fake_snapshot(16, 1, 1)), "record within budget");
    check(!c3.record_checkpoint(seq(20), false, 300, fake_snapshot(16, 1, 2)), "reject over-budget checkpoint");
    check(c3.num_checkpoints() == 1 && c3.cur_bytes() == 200, "over-budget checkpoint rejected without evicting existing");

    // Fail-closed invalidation mirrors an aborted prefill.
    Cache c4(true, 1ULL << 20, 4);
    c4.set_live(seq(12), false);
    c4.invalidate_all();
    check(!c4.live_valid() && c4.num_checkpoints() == 0 && c4.cur_bytes() == 0, "invalidate_all clears state");
}

} // namespace

int main() {
    test_snapshot_layout_and_validation();
    test_breakpoint_planner();
    test_lineage_cache_live_and_snapshot();
    std::printf("test_qwen3_gdn_snapshot_cpu: %d checks passed\n", g_checks);
    return 0;
}
