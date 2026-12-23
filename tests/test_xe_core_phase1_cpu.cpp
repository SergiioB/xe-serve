// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for xe-core Phase 1 headers (session_guards, session_telemetry, spec_verify, live_prefix_state).
// Build from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_xe_core_phase1_cpu.cpp -o /tmp/test_xe_core_phase1_cpu

#include "repetition_guard.hpp"
#include "sampler.hpp"
#include "xe_core/live_prefix_state.hpp"
#include "xe_core/session_guards.hpp"
#include "xe_core/session_telemetry.hpp"
#include "xe_core/spec_verify.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace xe2::core;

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

// Compile-time zero-vtable & layout invariants.
static_assert(!std::is_polymorphic_v<XeRepetitionRing>);
static_assert(!std::is_polymorphic_v<XeSessionGuard>);
static_assert(!std::is_polymorphic_v<XeSessionGuardConfig>);
static_assert(!std::is_polymorphic_v<XeSamplingBanner>);
static_assert(!std::is_polymorphic_v<XeSessionTiming>);
static_assert(!std::is_polymorphic_v<XeSpecCounters>);
static_assert(!std::is_polymorphic_v<XeSpecVerifyResult>);
static_assert(!std::is_polymorphic_v<LivePrefixState>);
static_assert(std::is_trivially_copyable_v<XeRepetitionRing>);
static_assert(std::is_trivially_copyable_v<XeSessionGuardConfig>);
static_assert(std::is_trivially_copyable_v<XeSpecVerifyResult>);

std::string capture_file(auto&& fn) {
    FILE* f = std::tmpfile();
    if (!f) return {};
    fn(f);
    std::fflush(f);
    const long sz = std::ftell(f);
    std::string out;
    if (sz > 0) {
        out.resize(static_cast<size_t>(sz));
        std::rewind(f);
        const size_t got = std::fread(out.data(), 1, static_cast<size_t>(sz), f);
        out.resize(got);
    }
    std::fclose(f);
    return out;
}

void test_repetition_ring_parity() {
    for (int win : {16, 24, 32, 48, 64, 96, 128, 256}) {
        // Period 1 must never trip.
        {
            XeRepetitionRing ring(win);
            bool tripped = false;
            for (int i = 0; i < 100; ++i) tripped |= ring.observe(7);
            check(!tripped, "ring: period-1 run never trips");
        }
        // Periods 2..8 trip on exact 8th repeat when win >= 8*p.
        for (int p = 2; p <= 8; ++p) {
            XeRepetitionRing ring(win);
            xe2::RepetitionGuard ref(win);
            bool match = true;
            bool ring_tripped = false;
            int trip_at = -1;
            for (int step = 0; step < p * 9; ++step) {
                const int tok = 100 + (step % p);
                const bool a = ring.observe(tok);
                const bool b = ref.observe(tok);
                if (a != b) match = false;
                if (a && !ring_tripped) {
                    ring_tripped = true;
                    trip_at = step + 1;
                }
            }
            check(match, "ring: exact parity with RepetitionGuard on periodic cycle");
            if (win >= p * 8) {
                check(ring_tripped && trip_at == p * 8, "ring: trips on exact 8th repeat");
            } else {
                check(!ring_tripped, "ring: short window does not trip longer period");
            }
        }
        // Period 9 must never trip.
        {
            XeRepetitionRing ring(win);
            bool tripped = false;
            for (int step = 0; step < 9 * 16; ++step) tripped |= ring.observe(200 + (step % 9));
            check(!tripped, "ring: period-9 cycle never trips");
        }
    }

    // Differential fuzz against xe2::RepetitionGuard across multiple seeds and alphabet sizes.
    std::mt19937 rng(12345);
    int mismatches = 0;
    int trips_seen = 0;
    for (int win : {16, 32, 64, 128}) {
        XeRepetitionRing ring(win);
        xe2::RepetitionGuard ref(win);
        for (int i = 0; i < 4000; ) {
            if (rng() % 20 == 0) {
                // Inject random primitive/non-primitive candidate cycles (period 1..9, repeats 4..10).
                const int p = 1 + static_cast<int>(rng() % 9);
                const int reps = 4 + static_cast<int>(rng() % 7);
                int block[9];
                for (int j = 0; j < p; ++j) block[j] = static_cast<int>(rng() % 4);
                for (int r = 0; r < reps && i < 4000; ++r) {
                    for (int j = 0; j < p && i < 4000; ++j, ++i) {
                        const bool a = ring.observe(block[j]);
                        const bool b = ref.observe(block[j]) &&
                                       ref.last_match().reason == xe2::RepetitionGuard::Reason::ShortPeriod;
                        if (a != b) ++mismatches;
                        if (a) ++trips_seen;
                    }
                }
            } else {
                const int tok = static_cast<int>(rng() % 4);
                const bool a = ring.observe(tok);
                const bool b = ref.observe(tok) &&
                               ref.last_match().reason == xe2::RepetitionGuard::Reason::ShortPeriod;
                if (a != b) ++mismatches;
                if (a) ++trips_seen;
                ++i;
            }
        }
        ring.reset();
        check(ring.size() == 0, "ring: reset clears size");
        check(!ring.observe(42), "ring: clean after reset");
    }
    check(mismatches == 0 && trips_seen > 0, "ring: differential fuzz parity with RepetitionGuard");
}

void test_session_guard() {
    using Clock = XeSessionGuard::Clock;
    const auto t0 = Clock::now();

    // Default disabled.
    {
        XeSessionGuard g;
        check(!g.enabled(), "guard: default disabled");
        check(g.observe_token(1, t0 + std::chrono::hours(1)) == XeGuardStop::None, "guard: disabled never trips");
        check(std::strcmp(xe_finish_reason(true, g.stop()), "stop") == 0, "guard: finish reason stop");
        check(std::strcmp(xe_finish_reason(false, g.stop()), "length") == 0, "guard: finish reason length");
    }

    // Repetition stop + stickiness.
    {
        XeSessionGuardConfig cfg{true, 64, 0.0f};
        XeSessionGuard g(cfg, t0);
        XeGuardStop st = XeGuardStop::None;
        for (int i = 0; i < 16; ++i) st = g.observe_token(i % 2, t0);
        check(st == XeGuardStop::Repetition && g.tripped(), "guard: repetition trips at 8x period-2");
        check(std::strcmp(g.stop_reason(), "repetition") == 0, "guard: repetition reason string");
        check(std::strcmp(xe_finish_reason(true, g.stop()), "repetition") == 0, "guard: finish_reason overrides eos");
        check(g.observe_token(999, t0 + std::chrono::seconds(10)) == XeGuardStop::Repetition, "guard: sticky stop");
        g.reset();
        check(!g.tripped() && g.stop() == XeGuardStop::None, "guard: reset clears stop");
    }

    // Timeout stop + exact boundary.
    {
        XeSessionGuardConfig cfg{false, 64, 1.5f};
        XeSessionGuard g(cfg, t0);
        check(g.observe_token(1, t0 + std::chrono::milliseconds(1500)) == XeGuardStop::None, "guard: exact limit allowed");
        check(g.observe_token(2, t0 + std::chrono::milliseconds(1501)) == XeGuardStop::Timeout, "guard: past limit trips timeout");
        check(std::strcmp(g.stop_reason(), "timeout") == 0, "guard: timeout reason string");
        check(std::strcmp(xe_finish_reason(false, g.stop()), "timeout") == 0, "guard: finish_reason timeout");
    }

    // Precedence: repetition checked before timeout on the same token (matches scheduler enqueue_token).
    {
        XeSessionGuardConfig cfg{true, 64, 1.0f};
        XeSessionGuard g(cfg, t0);
        for (int i = 0; i < 15; ++i) (void)g.observe_token(i % 2, t0);
        const auto st = g.observe_token(1, t0 + std::chrono::seconds(5));
        check(st == XeGuardStop::Repetition, "guard: repetition takes precedence over timeout on tripping token");
    }
}

void test_session_telemetry() {
    XeSessionTiming t;
    t.prompt_tokens = 100;
    t.cached_tokens = 40;
    t.completion_tokens = 21;
    t.prefill_ms = 50.0;
    t.decode_ms = 100.0;
    t.show_cached = false;
    check(t.gen_after_first() == 20, "telemetry: gen_after_first");
    check(std::fabs(t.prefill_tok_s() - 2000.0) < 1e-6, "telemetry: prefill_tok_s uncached");
    check(std::fabs(t.decode_tok_s() - 200.0) < 1e-6, "telemetry: decode_tok_s");
    t.show_cached = true;
    check(std::fabs(t.prefill_tok_s() - 1200.0) < 1e-6, "telemetry: prefill_tok_s cached");

    XeSessionTiming zero{};
    check(zero.gen_after_first() == 0 && zero.prefill_tok_s() == 0.0 && zero.decode_tok_s() == 0.0,
          "telemetry: zero timing safe");

    XeSpecCounters sc;
    sc.steps = 5;
    sc.record_round(4, 3);
    sc.record_round(4, 1);
    sc.record_round(0, 0);
    check(sc.drafted == 8 && sc.accepted == 4 && sc.rounds == 2, "telemetry: spec counters");
    check(std::fabs(sc.accept_rate_pct() - 50.0) < 1e-6, "telemetry: accept_rate_pct");
    check(std::fabs(sc.avg_tokens_per_step(20) - 4.0) < 1e-6, "telemetry: avg_tokens_per_step");
    check(std::fabs(sc.avg_round_tokens() - 3.0) < 1e-6, "telemetry: avg_round_tokens");

    const std::string banner = capture_file([&](FILE* f) {
        xe_print_sampling_banner({1.0f, 0.95f, 0.005f, true, 20, 42, "sampled", ", dspark"}, f);
    });
    check(banner.find("[sampling] temp=1.00 top_p=0.95 min_p=0.0050 top_k=20 seed=42 (sampled, dspark)\n") == 0,
          "telemetry: sampling banner formatting");

    const std::string pre = capture_file([&](FILE* f) { xe_print_prefill_summary(t, 123, f); });
    check(pre.find("[prefill] 100 tokens (40 cached)") == 0 && pre.find("first_tok=123\n") != std::string::npos,
          "telemetry: prefill summary formatting");

    const std::string dec = capture_file([&](FILE* f) {
        xe_print_decode_header(t, 5, true, f);
        xe_print_nucleus_fallbacks(2, "steps", f);
        xe_print_spec_suffix(sc, t.gen_after_first(), 5, f);
        xe_print_guard_note(XeGuardStop::Repetition, f);
        std::fprintf(f, "\n");
        const int ids[3] = {10, 20, 30};
        xe_print_token_ids(ids, 3, f);
    });
    check(dec.find("[decode] 20 tokens (5 steps) in 100.00 ms -> 200.00 tok/s") != std::string::npos,
          "telemetry: decode header formatting");
    check(dec.find("[top-p beyond the GPU top-64: 2 steps]") != std::string::npos, "telemetry: nucleus fallback");
    check(dec.find("[suffix-draft: drafted=8 accepted=4 accept_rate=50.0% avg_tok_per_step=4.00]") != std::string::npos,
          "telemetry: suffix summary formatting");
    check(dec.find("[stopped=repetition]") != std::string::npos, "telemetry: guard note");
    check(dec.find("[tokens] 10 20 30\n") != std::string::npos, "telemetry: token ids formatting");

    const std::string aborted = capture_file([&](FILE* f) { xe_print_prefill_aborted(128, 512, f); });
    check(aborted == "[prefill] aborted after 128/512 tokens (client gone)\n", "telemetry: abort formatting");
}

void test_spec_verify() {
    // Clamp property test.
    for (int max_d = 0; max_d <= 16; ++max_d) {
        for (int rem = 0; rem <= 12; ++rem) {
            for (int max_seq = 0; max_seq <= 20; ++max_seq) {
                for (int pos = 0; pos <= 20; ++pos) {
                    const int k = xe_clamp_draft_window(max_d, rem, max_seq, pos, 8);
                    check(k >= 0 && k <= max_d && k <= 7, "spec: clamp upper/lower bounds");
                    if (k > 0) {
                        check(k <= rem - 1 && pos + 1 + k < max_seq, "spec: clamp fits remaining & max_seq");
                    }
                }
            }
        }
    }

    // Greedy verify.
    {
        const int nexts[5] = {10, 20, 30, 99, 50};
        const int drafts[4] = {10, 20, 30, 40};
        auto r = xe_verify_greedy_rows(nexts, drafts, 4);
        check(r.accepted == 3 && r.bonus == 99 && r.rejected, "spec: greedy partial reject");

        const int drafts_ok[4] = {10, 20, 30, 99};
        r = xe_verify_greedy_rows(nexts, drafts_ok, 4);
        check(r.accepted == 4 && r.bonus == 50 && !r.rejected, "spec: greedy full accept");

        r = xe_verify_greedy_rows(nexts, drafts, 0);
        check(r.accepted == 0 && r.bonus == 10 && !r.rejected, "spec: greedy k=0");
    }

    // Bit-exact RNG parity vs inline reference loops for top-k, full-logits, strided dist, ragged dist/point.
    constexpr int V = 32;
    constexpr int K = 4;
    constexpr int TK = 8;
    xe2::SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = TK;
    sp.seed = 20261220ULL;

    std::vector<float> logits(static_cast<size_t>(K + 1) * V, 0.0f);
    std::vector<float> tk_v(static_cast<size_t>(K + 1) * TK, 0.0f);
    std::vector<int> tk_i(static_cast<size_t>(K + 1) * TK, 0);
    std::vector<int> drafts(K, 0);
    std::vector<int> q_ids_s(static_cast<size_t>(K) * TK, 0);
    std::vector<float> q_probs_s(static_cast<size_t>(K) * TK, 0.0f);
    std::vector<std::vector<int>> q_ids_r(K);
    std::vector<std::vector<float>> q_probs_r(K);

    std::mt19937 gen(99);
    for (int r = 0; r <= K; ++r) {
        for (int v = 0; v < V; ++v) logits[static_cast<size_t>(r) * V + v] = -2.0f + 0.25f * static_cast<float>(gen() % 16);
        for (int j = 0; j < TK; ++j) {
            tk_v[static_cast<size_t>(r) * TK + j] = 2.0f - 0.15f * static_cast<float>(j);
            tk_i[static_cast<size_t>(r) * TK + j] = (r * 3 + j) % V;
        }
        if (r < K) {
            drafts[r] = tk_i[static_cast<size_t>(r) * TK + (r % 2)];
            float sum = 0.0f;
            for (int j = 0; j < TK; ++j) {
                const float w = 1.0f / static_cast<float>(j + 1);
                q_ids_s[static_cast<size_t>(r) * TK + j] = tk_i[static_cast<size_t>(r) * TK + j];
                q_probs_s[static_cast<size_t>(r) * TK + j] = w;
                sum += w;
            }
            for (int j = 0; j < TK; ++j) q_probs_s[static_cast<size_t>(r) * TK + j] /= sum;
            q_ids_r[r].assign(q_ids_s.begin() + r * TK, q_ids_s.begin() + (r + 1) * TK);
            q_probs_r[r].assign(q_probs_s.begin() + r * TK, q_probs_s.begin() + (r + 1) * TK);
        }
    }

    // 1. top-k point verify parity
    {
        xe2::Sampler s1(sp, {}), s2(sp, {});
        auto got = xe_verify_topk_rows(s1, tk_v.data(), tk_i.data(), TK, drafts.data(), K, sp);
        int acc = 0, bonus = 0;
        bool rej = false;
        for (int i = 0; i < K; ++i) {
            int repl = 0;
            if (s2.verify_draft_token_topk(tk_v.data() + i * TK, tk_i.data() + i * TK, TK, drafts[i], sp, repl)) ++acc;
            else { bonus = repl; rej = true; break; }
        }
        if (!rej) bonus = s2.sample_from_topk(tk_v.data() + K * TK, tk_i.data() + K * TK, TK, sp);
        check(got.accepted == acc && got.bonus == bonus && got.rejected == rej, "spec: top-k point verify exact parity");
        check(s1.sample_from_topk(tk_v.data(), tk_i.data(), TK, sp) == s2.sample_from_topk(tk_v.data(), tk_i.data(), TK, sp),
              "spec: top-k point verify RNG state exact parity");
    }

    // 2. full-logits point verify parity
    {
        xe2::Sampler s1(sp, {}), s2(sp, {});
        auto got = xe_verify_full_logits_rows(s1, logits.data(), V, drafts.data(), K, sp);
        int acc = 0, bonus = 0;
        bool rej = false;
        for (int i = 0; i < K; ++i) {
            int repl = 0;
            if (s2.verify_draft_token(logits.data() + i * V, V, drafts[i], sp, repl)) ++acc;
            else { bonus = repl; rej = true; break; }
        }
        if (!rej) bonus = s2.sample_one(logits.data() + K * V, V, sp);
        check(got.accepted == acc && got.bonus == bonus && got.rejected == rej, "spec: full-logits point verify exact parity");
    }

    // 3. strided dist top-k verify parity
    {
        xe2::Sampler s1(sp, {}), s2(sp, {});
        auto got = xe_verify_dist_topk_strided(s1, tk_v.data(), tk_i.data(), TK, drafts.data(),
                                               q_ids_s.data(), q_probs_s.data(), TK, K, sp);
        int acc = 0, bonus = 0;
        bool rej = false;
        for (int i = 0; i < K; ++i) {
            int repl = 0;
            if (s2.verify_draft_token_dist_topk(tk_v.data() + i * TK, tk_i.data() + i * TK, TK, drafts[i],
                                                q_ids_s.data() + i * TK, q_probs_s.data() + i * TK, TK, sp, repl)) ++acc;
            else { bonus = repl; rej = true; break; }
        }
        if (!rej) bonus = s2.sample_from_topk(tk_v.data() + K * TK, tk_i.data() + K * TK, TK, sp);
        check(got.accepted == acc && got.bonus == bonus && got.rejected == rej, "spec: strided dist top-k exact parity");
    }

    // 4. ragged dist-or-point top-k & full verify parity (including empty proposal row fallback).
    {
        auto q_ids_mixed = q_ids_r;
        auto q_probs_mixed = q_probs_r;
        q_ids_mixed[1].clear();
        q_probs_mixed[1].clear();

        xe2::Sampler s1(sp, {}), s2(sp, {});
        auto got = xe_verify_dist_or_point_topk(s1, tk_v.data(), tk_i.data(), TK, drafts.data(),
                                                q_ids_mixed, q_probs_mixed, K, sp, true);
        int acc = 0, bonus = 0;
        bool rej = false;
        for (int i = 0; i < K; ++i) {
            int repl = 0;
            const bool ok = !q_ids_mixed[i].empty()
                ? s2.verify_draft_token_dist_topk(tk_v.data() + i * TK, tk_i.data() + i * TK, TK, drafts[i],
                                                  q_ids_mixed[i].data(), q_probs_mixed[i].data(), (int)q_ids_mixed[i].size(), sp, repl)
                : s2.verify_draft_token_topk(tk_v.data() + i * TK, tk_i.data() + i * TK, TK, drafts[i], sp, repl);
            if (ok) ++acc;
            else { bonus = repl; rej = true; break; }
        }
        if (!rej) bonus = s2.sample_from_topk(tk_v.data() + K * TK, tk_i.data() + K * TK, TK, sp);
        check(got.accepted == acc && got.bonus == bonus && got.rejected == rej, "spec: ragged dist/point top-k parity");

        xe2::Sampler s3(sp, {}), s4(sp, {});
        auto got_full = xe_verify_dist_or_point_full(s3, logits.data(), V, drafts.data(),
                                                     q_ids_mixed, q_probs_mixed, K, sp, true);
        acc = 0; bonus = 0; rej = false;
        for (int i = 0; i < K; ++i) {
            int repl = 0;
            const bool ok = !q_ids_mixed[i].empty()
                ? s4.verify_draft_token_dist(logits.data() + i * V, V, drafts[i],
                                             q_ids_mixed[i].data(), q_probs_mixed[i].data(), (int)q_ids_mixed[i].size(), sp, repl)
                : s4.verify_draft_token(logits.data() + i * V, V, drafts[i], sp, repl);
            if (ok) ++acc;
            else { bonus = repl; rej = true; break; }
        }
        if (!rej) bonus = s4.sample_one(logits.data() + K * V, V, sp);
        check(got_full.accepted == acc && got_full.bonus == bonus && got_full.rejected == rej,
              "spec: ragged dist/point full parity");
    }

    // 5. Choice-match (NemotronH semantics: stop on matched EOS without incrementing accepted).
    {
        const int d[4] = {11, 2, 33, 44};
        const int choices[5] = {11, 2, 33, 44, 55};
        auto r = xe_verify_choice_match(d, 4, 1, 20, [&](int idx) { return choices[idx]; },
                                        [](int tok) { return tok == 2; });
        check(r.accepted == 1 && r.bonus == 2 && !r.rejected, "spec: choice_match stops before matched EOS");
        auto r2 = xe_verify_choice_match(d, 4, 17, 20, [&](int idx) { return choices[idx]; },
                                         [](int) { return false; });
        check(r2.accepted == 2 && r2.bonus == 33 && !r2.rejected, "spec: choice_match respects max_tokens");
    }
}

void test_live_prefix_state() {
    LivePrefixState st;
    int miss_pos = -99;
    const char* reason = nullptr;

    check(st.match_strict({1, 2, 3}, false, miss_pos, reason) == 0 && miss_pos == 0 &&
              std::strcmp(reason, "empty") == 0,
          "live_prefix: empty strict miss");

    st.tokens = {1, 2, 3, 4};
    st.has_dflash = false;
    st.has_mtp = true;
    check(st.match_strict({1, 2, 3, 4, 5}, true, miss_pos, reason, true) == 0 &&
              std::strcmp(reason, "mode_mismatch_dflash") == 0,
          "live_prefix: dflash mismatch");
    check(st.match_strict({1, 2, 3, 4, 5}, false, miss_pos, reason, false) == 0 &&
              std::strcmp(reason, "mode_mismatch_mtp") == 0,
          "live_prefix: mtp mismatch");
    check(st.match_strict({1, 2, 3, 4}, false, miss_pos, reason, true) == 0 &&
              miss_pos == 4 && std::strcmp(reason, "token_mismatch") == 0,
          "live_prefix: equal-length not strict prefix");
    check(st.match_strict({1, 2, 9, 4, 5}, false, miss_pos, reason, true) == 0 &&
              miss_pos == 2 && std::strcmp(reason, "token_mismatch") == 0,
          "live_prefix: token divergence reports index");
    check(st.match_strict({1, 2, 3, 4, 5}, false, miss_pos, reason, true) == 4 &&
              miss_pos == -1 && std::strcmp(reason, "") == 0,
          "live_prefix: strict prefix hit");

    // Rewind match.
    st.note_kv_write(10);
    st.note_kv_write(6);
    check(st.kv_written == 10, "live_prefix: kv_written monotonic");
    check(st.match_rewind({1, 2, 3, 99}, false, 2, 8, miss_pos, reason) == 0 &&
              miss_pos == 3 && std::strcmp(reason, "token_mismatch") == 0,
          "live_prefix: rewind refuses beyond max_rewind");
    check(st.match_rewind({1, 2, 3, 99}, false, 7, 8, miss_pos, reason) == 3 &&
              miss_pos == -1 && std::strcmp(reason, "") == 0,
          "live_prefix: rewind accepts within max_rewind");
    check(st.match_rewind({1, 2, 3, 99}, false, 0, 10, miss_pos, reason) == 3 &&
              miss_pos == -1,
          "live_prefix: rewind accepts when written <= ring_cap_min");

    st.clear();
    check(st.tokens.empty() && !st.has_dflash && !st.has_mtp && st.kv_written == 0,
          "live_prefix: clear resets all fields");
}

} // namespace

int main() {
    test_repetition_ring_parity();
    test_session_guard();
    test_session_telemetry();
    test_spec_verify();
    test_live_prefix_state();
    std::printf("test_xe_core_phase1_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
