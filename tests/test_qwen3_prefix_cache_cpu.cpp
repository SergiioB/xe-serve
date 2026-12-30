// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests of the Qwen3.5 multi-slot prefix cache behind the dense scheduler. The fake engine folds every token
// into a per-slot state that cannot be cut back, like GDN state, and refuses a token that does not follow it.
#include "../src/dense_batch_scheduler.hpp"
#include "../src/qwen3_prefix_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "[FAIL] %s\n", what); std::exit(1); }
}

struct FakeHybrid {
    struct Cfg { int vocab_size = 97; } cfg_;
    struct State { uint64_t hash = 0; int n = 0; };
    int max_seq_ = 4096;
    int num_slots_;
    bool use_graph_replay_ = false;
    std::vector<State> slots;
    std::vector<int> prefill_ends;
    int restores = 0, captures = 0;
    bool fail_restore = false, fail_capture = false;

    explicit FakeHybrid(int n) : num_slots_(n), slots((size_t)n) {}

    void feed(int slot, int token, int pos) {
        State& s = slots[(size_t)slot];
        if (s.n != pos) throw std::runtime_error("token does not follow the slot state");
        s.hash = (s.hash ^ (uint64_t)(token + 1)) * 1099511628211ull;
        ++s.n;
    }
    int next(int slot) const { return (int)(slots[(size_t)slot].hash % 90u); }

    void reset_slot(int slot) { slots[(size_t)slot] = {}; }
    void prefill_slot(int slot, const int* ids, const int* pos, int m, int* out, bool, float*) {
        for (int i = 0; i < m; ++i) feed(slot, ids[i], pos[i]);
        prefill_ends.push_back(pos[m - 1] + 1);
        if (out) out[0] = next(slot);
    }
    void decode_slots(int n, const int* slot_ids, const int* toks, const int* pos, int* out, float*) {
        for (int i = 0; i < n; ++i) { feed(slot_ids[i], toks[i], pos[i]); out[i] = next(slot_ids[i]); }
    }

    size_t slot_prefix_bytes(int n_tokens) const { return 1000u + 10u * (size_t)n_tokens; }
    void capture_slot_prefix(int slot, int n_tokens, xe2::Qwen3SlotPrefix& out) {
        if (fail_capture) throw std::runtime_error("injected capture failure");
        require(slots[(size_t)slot].n == n_tokens, "capture sees exactly the system text");
        ++captures;
        out.n_tokens = n_tokens;
        out.state.resize(slot_prefix_bytes(n_tokens));
        std::memcpy(out.state.data(), &slots[(size_t)slot], sizeof(State));
    }
    void restore_slot_prefix(int slot, const xe2::Qwen3SlotPrefix& snap) {
        std::memcpy(&slots[(size_t)slot], snap.state.data(), sizeof(State));
        if (fail_restore) throw std::runtime_error("injected restore failure");   // the slot is already half written
        ++restores;
    }
};

using Cache = xe2::Qwen3SlotPrefixCache<FakeHybrid>;

std::vector<int32_t> text(int first, int n) {
    std::vector<int32_t> t((size_t)n);
    for (int i = 0; i < n; ++i) t[(size_t)i] = (first + i * 7) % 90;
    return t;
}
std::vector<int32_t> join(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct Run { std::vector<int> tokens; GenerateStats stats; };
Run run(xe2::DenseBatchScheduler<FakeHybrid>& sched, const std::vector<int32_t>& prompt, int system, int max_tokens = 6) {
    GenerateRequest r;
    r.prompt_ids = prompt;
    r.system_prefix_tokens = system;
    r.max_tokens = max_tokens;
    Run out;
    out.stats = sched.submit(r, [&](int32_t t, const xe2::TokenLogprobInfo*) { out.tokens.push_back(t); return true; });
    return out;
}
std::vector<int> uncached(const std::vector<int32_t>& prompt) {
    FakeHybrid eng(1);
    xe2::DenseBatchScheduler<FakeHybrid> sched(eng, 32, {96});
    return run(sched, prompt, 0).tokens;
}

void test_shared_system_text() {
    FakeHybrid eng(2);
    Cache cache(eng, 1u << 20);
    xe2::DenseBatchScheduler<FakeHybrid> sched(eng, 32, {96}, 1, true, false, {}, &cache);
    const auto sys = text(3, 100);
    const auto a = join(sys, text(11, 40)), b = join(sys, text(50, 9));

    const Run ra = run(sched, a, 100);
    require(ra.stats.cached_tokens == 0 && ra.tokens == uncached(a), "first request computes everything");
    require(eng.prefill_ends == std::vector<int>({32, 64, 96, 100, 132, 140}), "one chunk ends at the system text");
    require(eng.captures == 1 && cache.entries() == 1 && cache.bytes() == eng.slot_prefix_bytes(100) + 400, "one copy, counted");

    eng.prefill_ends.clear();
    const Run rb = run(sched, b, 100);
    require(rb.stats.cached_tokens == 100 && rb.stats.prefix_result == PrefixCacheResult::Snapshot, "system text restored");
    require(eng.prefill_ends == std::vector<int>({109}) && rb.tokens == uncached(b), "only the rest is computed, same answer");
    require(eng.captures == 1, "a known system text is not copied again");

    // A prompt that leaves the system text early, and one that is only the system text, must not use the copy.
    auto c = b;
    c[60] = (c[60] + 1) % 90;
    require(run(sched, c, 0).stats.cached_tokens == 0, "different token inside the system text");
    const Run rs = run(sched, sys, 0);
    require(rs.stats.cached_tokens == 0 && rs.tokens == uncached(sys), "the last prompt token is always computed");
}

void test_conversation_continues_in_its_slot() {
    FakeHybrid eng(2);
    Cache cache(eng, 1u << 20);
    xe2::DenseBatchScheduler<FakeHybrid> sched(eng, 32, {96}, 1, true, false, {}, &cache);
    const auto a = join(text(3, 100), text(11, 40));
    const Run first = run(sched, a, 100, 5);
    // The slot has been fed every answer token but the last.
    auto turn = a;
    turn.insert(turn.end(), first.tokens.begin(), first.tokens.end());
    turn = join(turn, text(20, 12));
    const Run second = run(sched, turn, 100, 5);
    require(second.stats.prefix_result == PrefixCacheResult::Live && second.stats.cached_tokens == 144, "next turn stays live");
    FakeHybrid plain(1);
    xe2::DenseBatchScheduler<FakeHybrid> ref(plain, 32, {96});
    require(second.tokens == run(ref, turn, 0, 5).tokens, "live turn gives the uncached answer");
}

// Two conversations with the same system text take turns. The second must take the empty slot, although the slot of the
// first shares more tokens with it: that slot's state cannot be cut back, so sharing part of it is worth nothing.
void test_conversations_keep_their_slots() {
    FakeHybrid eng(2);
    Cache cache(eng, 1u << 20);
    xe2::DenseBatchScheduler<FakeHybrid> sched(eng, 32, {96}, 1, true, false, {}, &cache);
    std::vector<std::vector<int32_t>> talk = {join(text(3, 100), text(11, 40)), join(text(3, 100), text(50, 30))};
    for (int turn = 0; turn < 3; ++turn) {
        for (auto& t : talk) {
            const Run r = run(sched, t, 100);
            require(r.tokens == uncached(t), "interleaved conversation answer");
            if (turn > 0) require(r.stats.prefix_result == PrefixCacheResult::Live && r.stats.cached_tokens > 100,
                                  "interleaved conversations stay live");
            t.insert(t.end(), r.tokens.begin(), r.tokens.end());
            t = join(t, text(turn, 12));
        }
    }
}

void test_budget_and_limits() {
    FakeHybrid eng(1);
    const size_t one = eng.slot_prefix_bytes(100) + 400;
    Cache cache(eng, 2 * one);
    xe2::DenseBatchScheduler<FakeHybrid> sched(eng, 32, {96}, 1, true, false, {}, &cache);
    const auto tail = text(40, 8);
    for (int s : {1, 2, 1, 3}) run(sched, join(text(s, 100), tail), 100);
    require(cache.entries() == 2 && cache.bytes() == 2 * one, "the budget holds two copies");
    require(run(sched, join(text(1, 100), text(60, 8)), 100).stats.cached_tokens == 100, "the recently used copy stayed");
    require(run(sched, join(text(2, 100), text(60, 8)), 100).stats.cached_tokens == 0, "the oldest copy left");

    const int before = eng.captures;
    eng.prefill_ends.clear();
    run(sched, join(text(5, 63), tail), 63);
    require(eng.captures == before && eng.prefill_ends == std::vector<int>({32, 64, 71}), "short system texts are not split");
    require(!cache.wants_system_prefix(1000), "a copy larger than the budget is not wanted");
}

void test_failures_fall_back() {
    FakeHybrid eng(1);
    Cache cache(eng, 1u << 20);
    xe2::DenseBatchScheduler<FakeHybrid> sched(eng, 32, {96}, 1, true, false, {}, &cache);
    const auto a = join(text(3, 100), text(11, 40)), b = join(text(3, 100), text(50, 9));
    eng.fail_capture = true;
    require(run(sched, a, 100).tokens == uncached(a) && cache.entries() == 0 && cache.bytes() == 0, "failed copy");
    eng.fail_capture = false;
    run(sched, a, 100);
    eng.fail_restore = true;
    const Run rb = run(sched, b, 100);
    require(rb.stats.cached_tokens == 0 && rb.tokens == uncached(b), "failed restore starts from a clean slot");
}

void test_parallel_requests() {
    FakeHybrid eng(4);
    Cache cache(eng, 1u << 20);
    xe2::DenseBatchScheduler<FakeHybrid> sched(eng, 32, {96}, 1, true, false, {}, &cache);
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < 24; ++i) prompts.push_back(join(text(i % 2, 100), text(i, 5 + i)));
    std::vector<std::future<Run>> jobs;
    for (const auto& p : prompts) jobs.push_back(std::async(std::launch::async, [&] { return run(sched, p, 100); }));
    for (size_t i = 0; i < jobs.size(); ++i) require(jobs[i].get().tokens == uncached(prompts[i]), "parallel answer");
    require(cache.entries() == 2 && eng.captures == 2, "each system text is copied once");
}

} // namespace

int main() {
    test_shared_system_text();
    test_conversation_continues_in_its_slot();
    test_conversations_keep_their_slots();
    test_budget_and_limits();
    test_failures_fall_back();
    test_parallel_requests();
    std::puts("test_qwen3_prefix_cache_cpu: PASS");
    return 0;
}
