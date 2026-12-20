// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for xe2::RepetitionGuard (RFC #167: degenerate loop detection).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_repetition_guard_cpu.cpp -o /tmp/test_repetition_guard_cpu && /tmp/test_repetition_guard_cpu

#include "repetition_guard.hpp"
#include "sampling_filter_json.hpp"

#include <cstdio>
#include <vector>

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "[FAIL] %s\n", msg); }
}

int main() {
    using xe2::RepetitionGuard;

    xe2::SamplingParams params;
    check(!params.repetition_guard && params.max_generation_seconds == 0, "both limits default to off");
    JsonVal body;
    std::string error;
    check(JsonParser::try_parse_strict(R"({"penalty_last_n":null,"repetition_guard":true})", body) &&
          xe2::parse_sampling_filters(body, params, error) && params.repetition_guard,
          "a null penalty window does not mask per-request opt-in");
    check(JsonParser::try_parse_strict(R"({"repetition_guard":false})", body) &&
          xe2::parse_sampling_filters(body, params, error) && !params.repetition_guard,
          "a request can opt out of a server default");
    check(JsonParser::try_parse_strict(R"({"max_generation_seconds":1e100})", body) &&
          !xe2::parse_sampling_filters(body, params, error), "reject budgets outside the finite float range");

    // 1. A 2-token block repeated 8 times trips; anything shorter does not.
    {
        RepetitionGuard g;
        for (int r = 0; r < 7; ++r) {
            check(!g.observe(10), "7 repeats of a 2-token block do not trip");
            check(!g.observe(20), "7 repeats of a 2-token block do not trip");
        }
        check(!g.observe(10), "the 8th block has not completed yet");
        check(g.observe(20), "8th repeat of a 2-token block trips");
    }

    // 2. A longer block (period 4) repeated 8 times trips.
    {
        RepetitionGuard g;
        const std::vector<int> block{1, 2, 3, 4};
        for (int r = 0; r < 7; ++r)
            for (int t : block) check(!g.observe(t), "7 repeats of a 4-token block do not trip");
        check(!g.observe(block[0]), "the 8th block has not completed yet");
        check(!g.observe(block[1]), "the 8th block has not completed yet");
        check(!g.observe(block[2]), "the 8th block has not completed yet");
        check(g.observe(block[3]), "8th repeat of a 4-token block trips");
    }

    // 3. One deviating token resets the cycle: no trip.
    {
        RepetitionGuard g;
        for (int r = 0; r < 7; ++r) { g.observe(10); g.observe(20); }
        g.observe(10);
        check(!g.observe(99), "a deviating token breaks the cycle");
        for (int i = 0; i < 20; ++i) check(!g.observe(30 + i % 3), "mixed tokens do not trip");
    }

    // 4. Normal text-like token streams never trip.
    {
        RepetitionGuard g;
        const std::vector<int> stream{7, 1, 9, 2, 8, 3, 7, 4, 6, 5, 0, 9, 8, 1, 2, 3,
                                      4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        for (int t : stream) check(!g.observe(t), "an irregular stream never trips");
    }

    // 5. Period 1 (a single token repeated) is deliberately ignored: separator runs are legitimate.
    {
        RepetitionGuard g;
        for (int i = 0; i < 200; ++i) check(!g.observe(42), "a single-token run never trips (p=1 excluded)");
    }

    // 6. A window of exactly p * kRepeats still trips the cycle.
    {
        RepetitionGuard g(16);
        for (int r = 0; r < 7; ++r) { check(!g.observe(5), "w=16 pair 1"); check(!g.observe(6), "w=16 pair 2"); }
        check(!g.observe(5), "w=16 8th block first token");
        check(g.observe(6), "w=16 8th block trips");
    }

    // 7. A window smaller than p * kRepeats clamps up, so the same cycle still trips.
    {
        RepetitionGuard g(4);
        for (int r = 0; r < 7; ++r) { g.observe(5); g.observe(6); }
        g.observe(5);
        check(g.observe(6), "clamped window still trips the 2-token cycle");
    }

    std::printf("repetition_guard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
