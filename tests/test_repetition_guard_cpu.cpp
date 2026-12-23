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

    // 8. Long-period rolling n-gram loops across p = 9..256 (exact repeat count, minimal period).
    for (int p : {9, 12, 16, 32, 33, 64, 128, 256}) {
        RepetitionGuard g;
        const int reps = RepetitionGuard::required_repeats(p);
        std::vector<int> block(static_cast<size_t>(p));
        for (int j = 0; j < p; ++j) block[static_cast<size_t>(j)] = 1000 + j * 13 + (p * 3);

        for (int r = 0; r < reps - 1; ++r) {
            for (int j = 0; j < p; ++j) {
                check(!g.observe(block[static_cast<size_t>(j)]), "long period does not trip before required repeats");
            }
        }
        for (int j = 0; j < p - 1; ++j) {
            check(!g.observe(block[static_cast<size_t>(j)]), "long period does not trip mid final block");
        }
        const bool tripped = g.observe(block[static_cast<size_t>(p - 1)]);
        const auto m = g.last_match();
        check(tripped && m.reason == RepetitionGuard::Reason::LongPeriod && m.period == p && m.repeats == reps,
              "long period trips exactly at required repeats with exact period metadata");
    }

    // 9. Alternating multi-token blocks A->B->A->B... (oscillation as period |A|+|B|).
    {
        RepetitionGuard g;
        const std::vector<int> a{501, 502, 503, 504, 505, 506};
        const std::vector<int> b{601, 602, 603, 604, 605, 606};
        const int p = static_cast<int>(a.size() + b.size()); // 12 -> 4 repeats
        for (int r = 0; r < 3; ++r) {
            for (int t : a) check(!g.observe(t), "A->B oscillation A before 4th cycle");
            for (int t : b) check(!g.observe(t), "A->B oscillation B before 4th cycle");
        }
        for (int t : a) check(!g.observe(t), "A->B oscillation 4th A does not trip yet");
        for (size_t j = 0; j + 1 < b.size(); ++j) check(!g.observe(b[j]), "A->B oscillation 4th B incomplete");
        check(g.observe(b.back()) && g.last_match().period == p && g.last_match().repeats == 4,
              "A->B multi-token oscillation trips on 4th cycle");
    }

    // 10. Ring wraparound beyond kMaxRing (1024) still detects p = 256 and p = 9 cleanly.
    {
        RepetitionGuard g;
        for (int i = 0; i < 2000; ++i) {
            // Quasi-random non-repeating prefix spanning almost 2 full ring wraps.
            const int tok = 10000 + ((i * 2654435761u) % 9973u);
            check(!g.observe(tok), "non-repeating prefix across ring wrap never trips");
        }
        std::vector<int> block(256);
        for (int j = 0; j < 256; ++j) block[static_cast<size_t>(j)] = 50000 + j * 17;
        for (int r = 0; r < 2; ++r) {
            for (int t : block) check(!g.observe(t), "post-wrap p=256 does not trip before 3rd repeat");
        }
        for (int j = 0; j < 255; ++j) check(!g.observe(block[static_cast<size_t>(j)]), "post-wrap p=256 mid 3rd");
        check(g.observe(block[255]) && g.last_match().period == 256, "post-wrap p=256 trips cleanly");
    }

    // 11. Long single-token separator runs (p=1) never trip long-period detection either.
    {
        RepetitionGuard g;
        for (int i = 0; i < 2000; ++i) check(!g.observe(42), "2000-token single-token run never trips");
        check(g.history_size() == static_cast<size_t>(RepetitionGuard::kMaxRing), "history_size capped at kMaxRing");
        check(g.size() == static_cast<size_t>(g.window()), "size() stays bounded by logical window_");
    }

    // 12. Reset clears state cleanly without losing configuration.
    {
        RepetitionGuard g(32);
        for (int r = 0; r < 7; ++r) { g.observe(11); g.observe(22); }
        g.reset();
        check(g.size() == 0 && g.history_size() == 0 && g.window() == 32 &&
              g.last_match().reason == RepetitionGuard::Reason::None, "reset clears state and keeps window");
        check(!g.observe(11) && !g.observe(22), "post-reset pair does not inherit old streak");
    }

    // 13. Repeating a period-16 block built from an 8-token primitive unit trips at short period 8, not 16.
    {
        RepetitionGuard g;
        const std::vector<int> unit{1, 2, 3, 4, 5, 6, 7, 8};
        bool tripped = false;
        for (int i = 0; i < 64 && !tripped; ++i) tripped = g.observe(unit[static_cast<size_t>(i % 8)]);
        check(tripped && g.last_match().reason == RepetitionGuard::Reason::ShortPeriod &&
              g.last_match().period == 8, "minimal short period 8 wins over composite period 16");
    }

    // 14. One deviating token inside a long-period loop breaks detection.
    {
        RepetitionGuard g;
        const int p = 32;
        for (int r = 0; r < 3; ++r) {
            for (int j = 0; j < p; ++j) check(!g.observe(700 + j), "long loop setup");
        }
        for (int j = 0; j < p - 1; ++j) check(!g.observe(700 + j), "long loop 4th prefix");
        check(!g.observe(999999), "single deviating token breaks long-period loop");
    }

    // 15. Negative and INT_MIN/INT_MAX-adjacent token values hash cleanly without UB.
    {
        RepetitionGuard g;
        for (int r = 0; r < 4; ++r) {
            for (int j = 0; j < 10; ++j) {
                const int tok = (j & 1) ? (-100000 - j) : (2000000000 - j);
                const bool hit = g.observe(tok);
                if (r == 3 && j == 9) check(hit && g.last_match().period == 10, "negative/large tokens trip cleanly");
                else check(!hit, "negative/large tokens do not trip early");
            }
        }
    }

    std::printf("repetition_guard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
