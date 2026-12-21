// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit test for 2+-stage pipeline-parallel chunk prefill scheduling (src/qwen4_pp_pipe.hpp):
// rollback env parsing, eligibility gates, chunking invariants, double-buffer non-collision across waves,
// causal stage/chunk ordering, abort handling, and exception-safe worker thread join.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Isrc -o test_qwen4_pp_pipe_cpu tests/test_qwen4_pp_pipe_cpu.cpp && ./test_qwen4_pp_pipe_cpu

#include "../src/env_flag.hpp"
#include "../src/qwen4_pp_pipe.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...)                                                                         \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            ++g_failed;                                                                          \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                     \
            std::printf(__VA_ARGS__);                                                            \
            std::printf("\n");                                                                   \
        }                                                                                        \
    } while (0)

template <class Fn>
static bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

int main() {
    // 1. Strict rollback env parsing (XE_NO_PP_PREFILL_PIPE)
    unsetenv("XE_NO_PP_PREFILL_PIPE");
    CHECK(!env_flag_on("XE_NO_PP_PREFILL_PIPE"), "unset XE_NO_PP_PREFILL_PIPE defaults to pipeline ON");
    setenv("XE_NO_PP_PREFILL_PIPE", "1", 1);
    CHECK(env_flag_on("XE_NO_PP_PREFILL_PIPE"), "XE_NO_PP_PREFILL_PIPE=1 disables pipeline");
    setenv("XE_NO_PP_PREFILL_PIPE", "0", 1);
    CHECK(!env_flag_on("XE_NO_PP_PREFILL_PIPE"), "XE_NO_PP_PREFILL_PIPE=0 keeps pipeline ON");
    setenv("XE_NO_PP_PREFILL_PIPE", "invalid", 1);
    CHECK(throws([] { (void)env_flag_on("XE_NO_PP_PREFILL_PIPE"); }), "invalid XE_NO_PP_PREFILL_PIPE fails closed");
    unsetenv("XE_NO_PP_PREFILL_PIPE");

    // 2. Eligibility gates
    Q4PPPipeEligibilityInput ok{};
    ok.pp_size = 2;
    ok.n_chunks = 8;
    CHECK(q4_pp_prefill_pipe_eligible(ok), "baseline 2-stage 8-chunk prefill is eligible");
    { auto x = ok; x.rollback_env = true; CHECK(!q4_pp_prefill_pipe_eligible(x), "rollback disables"); }
    { auto x = ok; x.pp_size = 1; CHECK(!q4_pp_prefill_pipe_eligible(x), "pp_size < 2 disables"); }
    { auto x = ok; x.n_chunks = 1; CHECK(!q4_pp_prefill_pipe_eligible(x), "single chunk disables"); }
    { auto x = ok; x.vision_active = true; CHECK(!q4_pp_prefill_pipe_eligible(x), "vision disables"); }
    { auto x = ok; x.profile_enabled = true; CHECK(!q4_pp_prefill_pipe_eligible(x), "profile disables"); }
    { auto x = ok; x.ts_enabled = true; CHECK(!q4_pp_prefill_pipe_eligible(x), "ts disables"); }

    // 3. Chunk builder invariants
    CHECK(throws([] { (void)q4_pp_build_prefill_chunks(-1, 2048); }), "negative n_tokens throws");
    CHECK(throws([] { (void)q4_pp_build_prefill_chunks(100, 0); }), "zero chunk_size throws");
    {
        const auto ch = q4_pp_build_prefill_chunks(16384, 2048);
        CHECK(ch.size() == 8, "16K / 2048 gives 8 chunks");
        CHECK(ch.front().offset == 0 && ch.front().len == 2048, "first chunk ok");
        CHECK(ch.back().offset == 14336 && ch.back().len == 2048, "last chunk ok");
    }
    {
        const auto ch = q4_pp_build_prefill_chunks(5000, 2048);
        CHECK(ch.size() == 3, "5000 / 2048 gives 3 chunks");
        CHECK(ch[2].offset == 4096 && ch[2].len == 904, "tail chunk exact");
    }

    // 4. Double-buffer non-collision & causal order across pp_size in {2, 3, 4} and n_chunks in {2, 3, 8, 16}
    for (int pp : {2, 3, 4}) {
        for (int nc : {2, 3, 8, 16}) {
            const int tw = q4_pp_total_waves(pp, nc);
            CHECK(tw == nc + pp - 1, "total waves matches nc + pp - 1");
            std::vector<int> done_wave((size_t)pp * (size_t)nc, -1);
            for (int w = 0; w < tw; ++w) {
                const auto tasks = q4_pp_wave_tasks(pp, nc, w);
                std::vector<int> write_slot((size_t)(pp - 1), -1);
                std::vector<int> read_slot((size_t)(pp - 1), -1);
                for (const auto& t : tasks) {
                    // Every causal predecessor must already have completed in an earlier wave.
                    if (t.chunk > 0) {
                        const int prev_c_w = done_wave[(size_t)t.stage * (size_t)nc + (size_t)(t.chunk - 1)];
                        CHECK(prev_c_w >= 0 && prev_c_w < w, "pp=%d nc=%d w=%d s=%d c=%d missing prev chunk", pp, nc, w, t.stage, t.chunk);
                    }
                    if (t.stage > 0) {
                        const int prev_s_w = done_wave[(size_t)(t.stage - 1) * (size_t)nc + (size_t)t.chunk];
                        CHECK(prev_s_w >= 0 && prev_s_w < w, "pp=%d nc=%d w=%d s=%d c=%d missing prev stage", pp, nc, w, t.stage, t.chunk);
                        CHECK(t.hop_read_slot == (t.chunk & 1), "read slot matches chunk parity");
                        read_slot[(size_t)(t.stage - 1)] = t.hop_read_slot;
                    } else {
                        CHECK(t.hop_read_slot == -1, "stage 0 has no read hop");
                    }
                    if (t.stage + 1 < pp) {
                        CHECK(t.hop_write_slot == (t.chunk & 1), "write slot matches chunk parity");
                        write_slot[(size_t)t.stage] = t.hop_write_slot;
                    } else {
                        CHECK(t.hop_write_slot == -1, "last stage has no write hop");
                    }
                    done_wave[(size_t)t.stage * (size_t)nc + (size_t)t.chunk] = w;
                }
                // Within every wave, no boundary can simultaneously read and write the same hop slot.
                for (int b = 0; b + 1 < pp; ++b) {
                    if (read_slot[(size_t)b] >= 0 && write_slot[(size_t)b] >= 0) {
                        CHECK(read_slot[(size_t)b] != write_slot[(size_t)b],
                              "double-buffer collision pp=%d nc=%d w=%d boundary=%d slot=%d",
                              pp, nc, w, b, read_slot[(size_t)b]);
                    }
                }
            }
            for (int s = 0; s < pp; ++s) {
                for (int c = 0; c < nc; ++c) {
                    CHECK(done_wave[(size_t)s * (size_t)nc + (size_t)c] >= 0, "every (stage, chunk) ran");
                }
            }
        }
    }

    // 5. End-to-end numerical simulation of 2-stage chunk pipeline vs serial chunk-by-chunk (exact bit equality)
    {
        constexpr int kChunks = 8;
        auto run_serial = [&]() {
            int64_t s0 = 17, s1 = 31;
            int64_t last_out = 0;
            for (int c = 0; c < kChunks; ++c) {
                int64_t x = (int64_t)(c + 1) * 13 + s0 * 3;
                s0 = (s0 * 7 + c + 5) & 0x7FFFFF;
                int64_t y = x * 5 + s1 * 11;
                s1 = (s1 * 13 + x + 3) & 0x7FFFFF;
                last_out = y;
            }
            return std::pair<int64_t, int64_t>{last_out, s0 ^ (s1 << 1)};
        };

        int64_t s0 = 17, s1 = 31;
        int64_t hop[2] = {0, 0};
        int64_t last_out = 0;
        std::atomic<int> peak_in_flight{0};
        std::atomic<int> cur_in_flight{0};
        const bool ok_run = q4_pp_run_wave_schedule(
            2, kChunks,
            [](int) { return true; },
            [&](const Q4PPPipeTask& t) {
                const int now = ++cur_in_flight;
                int prev = peak_in_flight.load();
                while (now > prev && !peak_in_flight.compare_exchange_weak(prev, now)) {}
                if (t.stage == 0) {
                    hop[t.hop_write_slot] = (int64_t)(t.chunk + 1) * 13 + s0 * 3;
                    s0 = (s0 * 7 + t.chunk + 5) & 0x7FFFFF;
                } else {
                    const int64_t x = hop[t.hop_read_slot];
                    const int64_t y = x * 5 + s1 * 11;
                    s1 = (s1 * 13 + x + 3) & 0x7FFFFF;
                    if (t.is_last_chunk) last_out = y;
                }
                --cur_in_flight;
            });
        const auto ref = run_serial();
        CHECK(ok_run, "2-stage simulation completed");
        CHECK(last_out == ref.first && (s0 ^ (s1 << 1)) == ref.second,
              "pipelined simulation matches serial bit-for-bit");
        CHECK(peak_in_flight.load() >= 1, "executor dispatched tasks");
    }

    // 6. Abort before wave returns false cleanly without running subsequent waves
    {
        int max_wave_seen = -1;
        int tasks_run = 0;
        const bool done = q4_pp_run_wave_schedule(
            2, 6,
            [&](int w) {
                max_wave_seen = w;
                return w < 3;
            },
            [&](const Q4PPPipeTask&) { ++tasks_run; });
        CHECK(!done, "aborted schedule returns false");
        CHECK(max_wave_seen == 3, "aborted cleanly at wave 3");
        CHECK(tasks_run == 5, "waves 0,1,2 ran 1+2+2=5 tasks");
    }

    // 7. Exception safety: worker throw and stage-0 throw ALWAYS join workers and rethrow cleanly
    {
        bool caught_worker = false;
        try {
            (void)q4_pp_run_wave_schedule(
                3, 5,
                [](int) { return true; },
                [](const Q4PPPipeTask& t) {
                    if (t.stage == 2 && t.chunk == 1) throw std::runtime_error("worker boom");
                });
        } catch (const std::runtime_error& e) {
            caught_worker = (std::string(e.what()) == "worker boom");
        }
        CHECK(caught_worker, "worker exception propagated and threads joined");

        bool caught_stage0 = false;
        try {
            (void)q4_pp_run_wave_schedule(
                2, 5,
                [](int) { return true; },
                [](const Q4PPPipeTask& t) {
                    if (t.stage == 0 && t.chunk == 2) throw std::runtime_error("stage0 boom");
                });
        } catch (const std::runtime_error& e) {
            caught_stage0 = (std::string(e.what()) == "stage0 boom");
        }
        CHECK(caught_stage0, "stage-0 exception propagated and threads joined");
    }

    std::printf("[qwen4-pp-pipe] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
