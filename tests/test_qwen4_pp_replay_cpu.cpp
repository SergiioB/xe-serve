// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free contract for resident pipeline-parallel M=1 graph replay (src/qwen4_pp_replay.hpp):
// rollback/eligibility gates, exact cache-key separation, LRU retirement order, and the boundary-event shape.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -o test_qwen4_pp_replay_cpu tests/test_qwen4_pp_replay_cpu.cpp && ./test_qwen4_pp_replay_cpu
//
// What a failure means: a resident --pp decode step can replay a command list recorded for another slot/depth/stage
// role, replay can stay enabled on a host-dependent or expert-streaming path, or teardown can retire a list whose
// last submission is still in flight.
#include "../src/env_flag.hpp"
#include "../src/qwen4_pp_replay.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>

using namespace xe2;

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

template <class Fn>
static bool throws(Fn&& fn) {
    try { fn(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    // Rollback spelling is the same strict XE_* boolean contract used at startup. The group predicate receives
    // group_enabled = !XE_NO_PP_REPLAY; check both the parse and the resulting eligibility gate.
    unsetenv("XE_NO_PP_REPLAY");
    CHECK(!env_flag_on("XE_NO_PP_REPLAY"), "unset rollback is off");
    setenv("XE_NO_PP_REPLAY", "1", 1);
    CHECK(env_flag_on("XE_NO_PP_REPLAY"), "XE_NO_PP_REPLAY=1 parses on");
    setenv("XE_NO_PP_REPLAY", "off", 1);
    CHECK(!env_flag_on("XE_NO_PP_REPLAY"), "XE_NO_PP_REPLAY=off parses off");
    setenv("XE_NO_PP_REPLAY", "2", 1);
    CHECK(throws([] { (void)env_flag_on("XE_NO_PP_REPLAY"); }), "XE_NO_PP_REPLAY=2 fails closed");
    unsetenv("XE_NO_PP_REPLAY");

    Q4PPReplayEligibilityInput ok{};
    CHECK(q4_pp_replay_eligible(ok), "resident M=1 baseline is eligible");
    { auto x = ok; x.group_enabled = false; CHECK(!q4_pp_replay_eligible(x), "rollback/--no-graph disables"); }
    { auto x = ok; x.events_ready = false; CHECK(!q4_pp_replay_eligible(x), "missing boundary events disables"); }
    { auto x = ok; x.engine_graph_enabled = false; CHECK(!q4_pp_replay_eligible(x), "engine graph disable is honored"); }
    { auto x = ok; x.moe_slots = 1; CHECK(!q4_pp_replay_eligible(x), "MoE offload/cache is never replayed"); }
    { auto x = ok; x.mrope_step_active = true; CHECK(!q4_pp_replay_eligible(x), "MRoPE step disables"); }
    { auto x = ok; x.ts_enabled = true; CHECK(!q4_pp_replay_eligible(x), "timestamp profiling disables"); }
    { auto x = ok; x.profile_enabled = true; CHECK(!q4_pp_replay_eligible(x), "host profiling disables"); }
    { auto x = ok; x.ue_print = true; CHECK(!q4_pp_replay_eligible(x), "unique-expert host dump disables"); }
    { auto x = ok; x.ue_host_collect = true; CHECK(!q4_pp_replay_eligible(x), "unique-expert host collect disables"); }
    { auto x = ok; x.loop_enabled = true; CHECK(!q4_pp_replay_eligible(x), "loop adapter disables"); }
    { auto x = ok; x.cpu_cold_on = true; CHECK(!q4_pp_replay_eligible(x), "CPU-cold MoE disables"); }
    { auto x = ok; x.has_dump_logits = true; CHECK(!q4_pp_replay_eligible(x), "logit dump stays eager"); }
    { auto x = ok; x.is_verify = true; CHECK(!q4_pp_replay_eligible(x), "PP verify rows stay eager/rejected"); }
    { auto x = ok; x.M = 2; CHECK(!q4_pp_replay_eligible(x), "M=2 stays eager"); }
    { auto x = ok; x.slot = -1; CHECK(!q4_pp_replay_eligible(x), "negative slot rejected"); }
    { auto x = ok; x.slot = x.slot_capacity; CHECK(!q4_pp_replay_eligible(x), "slot capacity rejected"); }

    // Stage role and lm_head are distinct launch shapes: front/mid stages omit final norm + lm_head, back includes it.
    const auto front = q4_pp_replay_key(0, 2, 0, 0, false, false, 0, true);
    const auto back_greedy = q4_pp_replay_key(1, 2, 0, 0, true, false, 0, true);
    const auto back_topk = q4_pp_replay_key(1, 2, 0, 0, true, true, 0, true);
    CHECK(!(front == back_greedy), "front no-lm_head and back lm_head keys differ");
    CHECK(!(back_greedy == back_topk), "greedy and top-k lm_head keys differ");
    const auto front_t0 = q4_pp_replay_key(0, 2, 0, 0, false, false, 0, true);
    const auto front_t1 = q4_pp_replay_key(0, 2, 0, 0, false, true, 0, true);
    CHECK(front_t0 == front_t1, "topk spelling is normalized away when lm_head is false");
    CHECK(!(front == q4_pp_replay_key(0, 2, 1, 0, false, false, 0, true)), "slot changes the key");
    CHECK(!(front == q4_pp_replay_key(0, 2, 0, 3, false, false, 0, true)), "depth bucket changes the key");
    CHECK(!(front == q4_pp_replay_key(0, 2, 0, 0, false, false, 1, true)), "GDN state dtype changes the key");
    CHECK(!(front == q4_pp_replay_key(0, 2, 0, 0, false, false, 0, false)), "P2P/host-relay path changes the key");
    CHECK(!(front == q4_pp_replay_key(1, 3, 0, 0, false, false, 0, true)), "stage changes the key");
    CHECK(throws([] { (void)q4_pp_replay_key(-1, 2, 0, 0, false, false, 0, true); }), "negative stage rejected");
    CHECK(throws([] { (void)q4_pp_replay_key(2, 2, 0, 0, false, false, 0, true); }), "stage past pp_size rejected");
    CHECK(throws([] { (void)q4_pp_replay_key(0, 2, -1, 0, false, false, 0, true); }), "negative slot rejected in key");
    CHECK(throws([] { (void)q4_pp_replay_key(0, 2, 0, 6, false, false, 0, true); }), "unknown bucket rejected in key");
    CHECK(throws([] { (void)q4_pp_replay_key(0, 2, 0, 0, false, false, 2, true); }), "unknown GDN dtype rejected in key");

    struct Entry { uint64_t last_submission = 0; int id = 0; };
    std::unordered_map<Q4PPReplayKey, Entry, Q4PPReplayKeyHash> cache;
    cache[q4_pp_replay_key(0, 2, 0, 0, false, false, 0, true)] = {20, 1};
    cache[q4_pp_replay_key(1, 2, 0, 0, true, false, 0, true)] = {5, 2};
    cache[q4_pp_replay_key(0, 2, 0, 1, false, false, 0, true)] = {15, 3};
    int retired = -1;
    uint64_t retired_seq = 0;
    CHECK(q4_pp_replay_make_room(cache, 3, [&](const Entry& e) { retired = e.id; retired_seq = e.last_submission; }),
          "full cache evicts");
    CHECK(retired == 2 && retired_seq == 5 && cache.size() == 2, "oldest submission retired first");
    CHECK(!q4_pp_replay_make_room(cache, 3, [](const Entry&) {}), "below-cap cache does not evict");

    CHECK(!q4_pp_replay_event_schedule_valid(1), "pp=1 has no cross-stage replay schedule");
    for (int pp : {2, 3, 4, 8}) CHECK(q4_pp_replay_event_schedule_valid(pp), "boundary schedule valid for pp=%d", pp);

    std::printf("[qwen4-pp-replay] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
