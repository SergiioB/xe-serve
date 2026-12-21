// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/lineage_prefix_cache.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

struct FakeSnap {
    int id = 0;
    int pos = 0;
};

static std::vector<int> seq(int n, int offset = 100) {
    std::vector<int> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = offset + i;
    return v;
}

int main() {
    using Cache = xe2::LineagePrefixCache<FakeSnap>;

    // 1. Pre-think breakpoint planning (coding agent strips <think> on Turn 2).
    {
        const int kThink = 99999;
        auto p1 = seq(2048);
        p1.back() = kThink;
        const auto bp = xe2::plan_lineage_breakpoints(p1, /*matched_len=*/0, /*system_prefix_tokens=*/1536, kThink, true);
        assert(bp.system_pos == 1536);
        assert(bp.pre_think_pos == 2047);
        assert(!bp.capture_prompt_end);

        // Without <think>: capture prompt end instead.
        auto p2 = seq(2048);
        const auto bp2 = xe2::plan_lineage_breakpoints(p2, 0, 1536, kThink, true);
        assert(bp2.system_pos == 1536);
        assert(bp2.pre_think_pos == 0);
        assert(bp2.capture_prompt_end);

        // Disabled checkpoints produce all-zero plan.
        const auto bp_off = xe2::plan_lineage_breakpoints(p1, 0, 1536, kThink, false);
        assert(bp_off.system_pos == 0 && bp_off.pre_think_pos == 0 && !bp_off.capture_prompt_end);
    }

    // 1b. Client that sends the latest reasoning once and drops it on the next call (tool loop without a trailing <think>).
    {
        const int kThink = 99999;
        Cache c(/*enabled=*/true, /*max_bytes=*/1024, /*max_checkpoints=*/4);
        auto cat = [](std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        const std::vector<int> base = seq(3000), answer(40, 7), tool(500, 8), answer2(30, 9), tool2(400, 10);
        std::vector<int> think(60, 5);
        think.front() = kThink;
        const auto turn2 = cat(cat(cat(base, think), answer), tool);
        const auto bp = xe2::plan_lineage_breakpoints(turn2, /*matched_len=*/1200, /*system_prefix_tokens=*/0, kThink, true);
        assert(bp.history_think_pos == 3000 && bp.pre_think_pos == 0 && bp.capture_prompt_end);
        assert(xe2::plan_lineage_breakpoints(turn2, 3000, 0, kThink, true).history_think_pos == 0); // already covered
        assert(xe2::plan_lineage_breakpoints(base, 0, 0, kThink, true).history_think_pos == 0);
        assert(c.record_checkpoint(base, false, 10, FakeSnap{1}));
        assert(c.record_checkpoint(turn2, false, 10, FakeSnap{2}));
        c.set_live(cat(turn2, answer2), false);
        const auto turn3 = cat(cat(cat(cat(base, answer), tool), answer2), tool2);
        assert(c.reusable_len(turn3) == 3000 && c.num_checkpoints() == 2); // asking changes nothing
        assert(c.held_tokens() == (int)(turn2.size() + answer2.size()));
        FakeSnap snap{};
        const auto m = c.match_and_prepare(turn3, false, &snap);
        assert(m.kind == Cache::MatchKind::Snapshot && m.matched_len == 3000 && snap.id == 1);
    }

    // 2. Full multi-turn thinking-agent lifecycle:
    //    Turn 1: 1536 sys + 511 user + <think> -> generates 200 tokens.
    //    Turn 2: 1536 sys + 511 user + answer (strips <think>) -> hits pre_think snapshot at 2047!
    //    Turn 3: 1536 sys + new user -> hits system snapshot at 1536 and truncates deeper checkpoints!
    {
        Cache c(/*enabled=*/true, /*max_bytes=*/1024, /*max_checkpoints=*/4);
        const int kThink = 99999;
        auto p1 = seq(2048);
        p1.back() = kThink;

        FakeSnap out{};
        auto m1 = c.match_and_prepare(p1, /*need_spec=*/true, &out);
        assert(m1.kind == Cache::MatchKind::Miss);
        assert(m1.matched_len == 0);
        assert(m1.miss_reason == "empty");

        // Record system (1536) and pre-think (2047) checkpoints + live turn_end (2248).
        assert(c.record_checkpoint(std::vector<int>(p1.begin(), p1.begin() + 1536), true, 100, FakeSnap{1, 1536}));
        assert(c.record_checkpoint(std::vector<int>(p1.begin(), p1.begin() + 2047), true, 100, FakeSnap{2, 2047}));
        auto live1 = p1;
        for (int i = 0; i < 200; ++i) live1.push_back(5000 + i);
        c.set_live(live1, true);
        assert(c.cur_bytes() == 200);
        assert(c.num_checkpoints() == 2);

        // Turn 2a: exact continuation of live1 (e.g. non-stripped history) -> Live hit!
        auto p2_live = live1;
        p2_live.push_back(7777);
        auto m2a = c.match_and_prepare(p2_live, true, &out);
        assert(m2a.kind == Cache::MatchKind::Live);
        assert(m2a.matched_len == (int)live1.size());

        // Turn 2b: agent strips <think> and appends assistant answer + next user message -> Snapshot hit at 2047!
        auto p2 = std::vector<int>(p1.begin(), p1.begin() + 2047);
        p2.push_back(8888);
        p2.push_back(8889);
        auto m2b = c.match_and_prepare(p2, true, &out);
        assert(m2b.kind == Cache::MatchKind::Snapshot);
        assert(m2b.matched_len == 2047);
        assert(out.id == 2 && out.pos == 2047);
        assert(c.num_checkpoints() == 2); // 1536 and 2047 both <= 2047 remain valid

        // Record Turn 2's own pre-think checkpoint at 2049 and live at 2060.
        assert(c.record_checkpoint(p2, true, 100, FakeSnap{3, 2049}));
        auto live2 = p2;
        live2.push_back(8890);
        c.set_live(live2, true);
        assert(c.num_checkpoints() == 3);

        // Turn 3: brand-new conversation sharing the 1536-token system+tools block!
        auto p3 = std::vector<int>(p1.begin(), p1.begin() + 1536);
        p3.push_back(424242);
        auto m3 = c.match_and_prepare(p3, true, &out);
        assert(m3.kind == Cache::MatchKind::Snapshot);
        assert(m3.matched_len == 1536);
        assert(out.id == 1 && out.pos == 1536);
        // Deeper checkpoints (2047, 2049) must have been truncated because VRAM >= 1536 is about to be overwritten!
        assert(c.num_checkpoints() == 1);
        assert(c.cur_bytes() == 100);
    }

    // 3. Fail-closed mode mismatch (non-spec checkpoint must not satisfy need_spec=true) & abort invalidation.
    {
        Cache c(true, 1024, 4);
        auto p = seq(64);
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 32), /*has_spec=*/false, 100, FakeSnap{9, 32}));
        c.set_live(std::vector<int>(p.begin(), p.begin() + 48), /*has_spec=*/false);

        FakeSnap out{};
        auto m_spec = c.match_and_prepare(p, /*need_spec=*/true, &out);
        assert(m_spec.kind == Cache::MatchKind::Miss);
        assert(m_spec.miss_reason == "mode_mismatch_spec");
        assert(c.num_checkpoints() == 0);

        // Abort clears everything fail-closed.
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 32), true, 100, FakeSnap{10, 32}));
        c.set_live(std::vector<int>(p.begin(), p.begin() + 48), true);
        c.invalidate_all();
        assert(!c.live_valid() && c.num_checkpoints() == 0 && c.cur_bytes() == 0);
    }

    // 4. Budget eviction keeps the earliest (system) checkpoint when evicting middle checkpoints.
    {
        Cache c(true, /*max_bytes=*/250, /*max_checkpoints=*/4);
        auto p = seq(500);
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 100), true, 100, FakeSnap{1, 100}));
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 200), true, 100, FakeSnap{2, 200}));
        // Adding a third 100B checkpoint exceeds 250B -> evicts middle (200), keeps system (100) + newest (300).
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 300), true, 100, FakeSnap{3, 300}));
        assert(c.num_checkpoints() == 2);
        assert(c.cur_bytes() == 200);
        c.set_live(std::vector<int>(p.begin(), p.begin() + 350), true);

        // Prompt diverging at 150 still hits the preserved system checkpoint at 100!
        auto q = std::vector<int>(p.begin(), p.begin() + 100);
        q.push_back(777777);
        FakeSnap out{};
        auto m = c.match_and_prepare(q, true, &out);
        assert(m.kind == Cache::MatchKind::Snapshot && m.matched_len == 100 && out.id == 1);
    }

    // 5. Disabled cache always misses and stores nothing.
    {
        Cache c(/*enabled=*/false, 1024, 4);
        auto p = seq(64);
        assert(!c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 32), true, 100, FakeSnap{1, 32}));
        c.set_live(p, true);
        FakeSnap out{};
        auto m = c.match_and_prepare(seq(80), true, &out);
        assert(m.kind == Cache::MatchKind::Miss && m.matched_len == 0 && c.cur_bytes() == 0);
    }

    std::printf("test_lineage_prefix_cache_cpu: ALL PASSED\n");
    return 0;
}
