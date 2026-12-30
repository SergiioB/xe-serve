// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit & simulation tests for Wave 2.5 Lane H:
//  1) EXL3 M<=32 verify budget + confidence-weighted unequal-row allocation (conf_rows) across
//     C = 1, 4, 8, 12, 16, 24, 32 + arena fail-closed + XE_DISABLE_ADAPTIVE_SWARM_M32 rollback.
//  2) DenseBatchScheduler: active decode slots never dropped on probe_due or transient multi-slot
//     HTTP consumer jitter (in_flight >= 2), while C=1 & XE_DISABLE_DENSE_BATCH_INFLIGHT=1 preserve
//     legacy backpressure behavior.
//  3) Qwen4InterleavePolicy: adaptive step-time budget caps 100K-context prefill stalls without
//     starving prefill, keeps fast prefills at 512 tokens, and respects adaptive_budget_enabled=false.
//  4) HTTP/SSE hot path: HttpSsePrefix byte-for-byte parity + zero-reallocation buffer reuse,
//     HttpSseHeartbeat non-blocking active writes & prompt stop(), and O(1) ReasoningSplitter
//     reasoning_tokens() accuracy across Qwen / Gemma-4 / Muse Glimmer / multi-token UTF-8 / tool calls.
#include "dense_batch_scheduler.hpp"
#include "http_sse.hpp"
#include "qwen4_interleave_policy.hpp"
#include "qwen4_swarm_scheduler.hpp"
#include "tokenizer.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool ok, const std::string& name) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", name.c_str());
        ++g_failed;
    } else {
        ++g_passed;
    }
}

uint16_t mask_n(int n) {
    return n >= 16 ? 0xFFFFu : static_cast<uint16_t>((1u << n) - 1u);
}

std::string json_escape_ref(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    out.push_back('"');
    return out;
}

// ============================================================================
// 1. EXL3 M<=32 Swarm Verify Budget + Confidence-Weighted Unequal-Row Allocator
// ============================================================================

void test_swarm_c1_to_c32_no_cliff() {
    const int conc_list[] = {1, 4, 8, 12, 16, 24, 32};
    for (int C : conc_list) {
        xe2::SwarmVerifyBudgetPolicy pol{};
        pol.is_exl3 = true;
        pol.engine_max_decode_batch = 32;
        pol.input_slots = C;
        pol.swarm_row_alloc_dp = false;
        pol.disable_adaptive_m32 = false;

        const auto dec = xe2::resolve_swarm_verify_budget(pol);
        check(dec.allow_round, "EXL3 C=" + std::to_string(C) + " never drops to plain decode");
        check(dec.max_verify_rows == 32, "EXL3 C=" + std::to_string(C) + " lifts verify rows to 32");

        const int expected_part = std::min(C, xe2::kSwarmMaxSlots);
        check(dec.participant_capacity == expected_part,
              "EXL3 C=" + std::to_string(C) + " participant capacity == min(C, 16)");
        check(dec.need_participant_selection == (C > 16),
              "EXL3 C=" + std::to_string(C) + " participant selection only when C > 16");
        check(dec.use_conf_rows == (expected_part >= 2),
              "EXL3 C=" + std::to_string(C) + " enables conf_rows for multi-slot");

        // Run multi-round simulation through participant selection + plan_swarm_round.
        std::array<uint8_t, 32> lag{};
        xe2::SwarmRoundState st{};
        std::vector<int> selected_counts((size_t)C, 0);

        for (int round = 0; round < 8; ++round) {
            std::array<size_t, xe2::kSwarmMaxSlots> active_lanes{};
            size_t active_n = (size_t)C;
            if (dec.need_participant_selection) {
                std::vector<xe2::SwarmParticipantCandidate> cands((size_t)C);
                for (int i = 0; i < C; ++i) {
                    cands[(size_t)i] = xe2::SwarmParticipantCandidate{(size_t)i, i, 1.0};
                }
                active_n = xe2::select_swarm_participants(
                    cands, lag, (size_t)dec.participant_capacity,
                    std::span<size_t>(active_lanes.data(), (size_t)dec.participant_capacity));
                check(active_n == (size_t)dec.participant_capacity,
                      "C=" + std::to_string(C) + " participant selection fills capacity");
            } else {
                for (int i = 0; i < C; ++i) active_lanes[(size_t)i] = (size_t)i;
            }
            for (size_t i = 0; i < active_n; ++i) ++selected_counts[active_lanes[i]];

            std::array<int8_t, xe2::kSwarmMaxSlots> k_want{};
            k_want.fill(-1);
            xe2::SwarmRoundTuning tuning{};
            tuning.use_conf_rows = dec.use_conf_rows;
            for (size_t i = 0; i < active_n; ++i) {
                k_want[i] = 7;
                tuning.acceptance[i] = 0.25 + 0.65 * (double)i / std::max<size_t>(1, active_n - 1);
            }
            const auto plan = xe2::plan_swarm_round(
                xe2::SwarmCaps{}, dec.max_verify_rows, mask_n((int)active_n), k_want, st, &tuning);
            check(plan.rows > 0 && plan.rows <= dec.max_verify_rows && plan.rows <= 32,
                  "C=" + std::to_string(C) + " round " + std::to_string(round) + " rows within [1, 32]");
            if (C == 16) {
                check(plan.rows == 32 && plan.drafting_slots == 16,
                      "C=16 uses full 32 verify rows across all 16 active lanes");
            }
        }
        // Fairness: every slot in C=24, 32 must be scheduled within 8 rounds (no starvation).
        if (C > 16) {
            const int min_sel = *std::min_element(selected_counts.begin(), selected_counts.end());
            check(min_sel >= 3, "C=" + std::to_string(C) + " fair rotation schedules every slot");
        }
    }
}

void test_swarm_conf_rows_monotonicity_and_fail_closed() {
    // 1) Monotonicity across C=12 with strictly increasing acceptance probabilities.
    {
        xe2::SwarmRoundState st{};
        std::array<int8_t, xe2::kSwarmMaxSlots> k_want{};
        k_want.fill(-1);
        xe2::SwarmRoundTuning tuning{};
        tuning.use_conf_rows = true;
        const int C = 12;
        for (int i = 0; i < C; ++i) {
            k_want[(size_t)i] = 7;
            // Distinct strictly increasing acceptances in [0.10, 0.925].
            tuning.acceptance[(size_t)i] = 0.10 + 0.075 * (double)i;
        }
        const auto plan = xe2::plan_swarm_round(
            xe2::SwarmCaps{}, 32, mask_n(C), k_want, st, &tuning);
        check(plan.rows == 32, "conf_rows C=12 fills full 32-row budget");
        bool monotonic = true;
        for (int i = 1; i < C; ++i) {
            if (plan.k_plan[(size_t)i] < plan.k_plan[(size_t)(i - 1)]) monotonic = false;
        }
        check(monotonic, "conf_rows C=12 allocates monotonically non-decreasing k_i with acceptance");
        check(plan.k_plan[11] > plan.k_plan[0],
              "conf_rows C=12 gives high-acceptance lane strictly more draft rows than low-acceptance lane");
    }

    // 2) C=16 with mixed high/low confidence: high-confidence lanes get k > 1 while low-confidence
    // lanes drop to k = 0, still packing 16 anchors + 16 drafts = 32 rows.
    {
        xe2::SwarmRoundState st{};
        std::array<int8_t, xe2::kSwarmMaxSlots> k_want{};
        k_want.fill(7);
        xe2::SwarmRoundTuning tuning{};
        tuning.use_conf_rows = true;
        for (int i = 0; i < 8; ++i) tuning.acceptance[(size_t)i] = 0.10;
        for (int i = 8; i < 16; ++i) tuning.acceptance[(size_t)i] = 0.90;

        const auto plan = xe2::plan_swarm_round(
            xe2::SwarmCaps{}, 32, mask_n(16), k_want, st, &tuning);
        check(plan.rows == 32, "conf_rows C=16 heterogeneous fills 32 rows");
        int low_sum = 0, high_sum = 0;
        for (int i = 0; i < 8; ++i) low_sum += plan.k_plan[(size_t)i];
        for (int i = 8; i < 16; ++i) high_sum += plan.k_plan[(size_t)i];
        check(high_sum > low_sum && high_sum >= 14 && low_sum <= 2,
              "conf_rows C=16 shifts draft rows from low-alpha (0.10) to high-alpha (0.90) lanes");
    }

    // 3) Fail-closed on invalid telemetry (NaN / Inf / negative / > 1.0).
    {
        const double bad_vals[] = {
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -0.1,
            1.2,
        };
        for (double bad : bad_vals) {
            xe2::SwarmRoundState st{};
            std::array<int8_t, xe2::kSwarmMaxSlots> k_want{};
            k_want.fill(7);
            xe2::SwarmRoundTuning tuning{};
            tuning.use_conf_rows = true;
            tuning.acceptance[3] = bad;
            const auto plan = xe2::plan_swarm_round(
                xe2::SwarmCaps{}, 32, mask_n(12), k_want, st, &tuning);
            check(plan.rows == 0 && plan.status == xe2::PlanStatus::InvalidTelemetry,
                  "conf_rows fails closed on invalid acceptance telemetry");
        }
    }

    // 4) Arena fail-closed: smaller engine arena (< 32) never over-commits verify rows.
    {
        xe2::SwarmVerifyBudgetPolicy pol{};
        pol.is_exl3 = true;
        pol.engine_max_decode_batch = 16;
        pol.input_slots = 16;
        const auto dec = xe2::resolve_swarm_verify_budget(pol);
        check(dec.allow_round && dec.max_verify_rows == 16 && dec.participant_capacity == 8 &&
                  dec.need_participant_selection,
              "arena_cap=16 fails closed to max_verify_rows=16 with 8-lane participant selection");
    }
    {
        xe2::SwarmVerifyBudgetPolicy pol{};
        pol.is_exl3 = true;
        pol.engine_max_decode_batch = 1;
        pol.input_slots = 4;
        const auto dec = xe2::resolve_swarm_verify_budget(pol);
        check(!dec.allow_round, "arena_cap<2 fails closed (allow_round=false)");
    }

    // 5) Rollback flag XE_DISABLE_ADAPTIVE_SWARM_M32 restores legacy EXL3 exact16 & C>8 fallback.
    {
        xe2::SwarmVerifyBudgetPolicy pol{};
        pol.is_exl3 = true;
        pol.engine_max_decode_batch = 32;
        pol.input_slots = 16;
        pol.disable_adaptive_m32 = true;
        const auto dec16 = xe2::resolve_swarm_verify_budget(pol);
        check(!dec16.allow_round, "rollback disable_adaptive_m32=true restores legacy EXL3 C=16 fallback");

        pol.input_slots = 8;
        const auto dec8 = xe2::resolve_swarm_verify_budget(pol);
        check(dec8.allow_round && dec8.max_verify_rows == 16 && !dec8.use_conf_rows,
              "rollback disable_adaptive_m32=true restores legacy EXL3 C=8 exact16 cap and uniform planner");
    }
}

// ============================================================================
// 2. DenseBatchScheduler: No Slot Drops on probe_due / Multi-Slot Jitter
// ============================================================================

struct FakeDenseEngine {
    struct Cfg { int unpadded_vocab_size = 64; } cfg_;
    struct FakeL0 {
        void sync() {}
        void execute_recorded(ze_command_list_handle_t) {}
    } l0_;
    int max_seq_ = 256;
    int num_slots_ = 6;
    bool use_graph_replay_ = false;
    std::unordered_map<int, ze_command_list_handle_t> slot_graphs_;
    int h_slot_toks_[16] = {};
    int h_slot_pos_[16] = {};
    int h_slot_out_[16] = {};

    std::mutex mu;
    std::condition_variable cv;
    bool hold_first_prefill = false;
    bool release_first_prefill = false;
    int prefill_entered = 0;
    int decode_calls = 0;
    int max_decode_batch = 0;
    int decode4_calls = 0;
    std::vector<int> decode_batch_sizes;
    std::vector<int> prefill_chunks;

    explicit FakeDenseEngine(int slots = 6) : num_slots_(slots) {}

    int emit(int tok) const { return (tok + 1) % cfg_.unpadded_vocab_size; }
    void reset_slot(int) {}

    void prefill_slot(int, const int* ids, const int*, int m, int* out, bool, float*) {
        {
            std::unique_lock<std::mutex> lk(mu);
            ++prefill_entered;
            prefill_chunks.push_back(m);
            cv.notify_all();
            if (hold_first_prefill && prefill_entered == 1) {
                cv.wait(lk, [&] { return release_first_prefill; });
            }
        }
        if (out) out[0] = emit(ids[m - 1]);
    }

    void decode_slots(int n, const int*, const int* toks, const int*, int* out, float*) {
        {
            std::lock_guard<std::mutex> lk(mu);
            ++decode_calls;
            max_decode_batch = std::max(max_decode_batch, n);
            if (n >= 4) ++decode4_calls;
            decode_batch_sizes.push_back(n);
            cv.notify_all();
        }
        if (out) {
            for (int i = 0; i < n; ++i) out[i] = emit(toks[i]);
        }
    }
};

void test_dense_batch_no_drop_on_probe_due_and_jitter() {
    // A) 4 active decode slots + 1 multi-chunk prefill slot whose abort_probe runs every chunk:
    //    hold slot 0's first prefill until all 5 requests are queued so admission is 100% deterministic,
    //    then pause slot 0's callback on token 1 while the other 3 decoders + chunked prefill run.
    //    With multi-slot cap=64 and decode never gated by probe_due, decode_slots must keep n>=4
    //    for >= 6 consecutive steps while slot 0's callback is paused (proving in_flight > 2!).
    {
        ::unsetenv("XE_DISABLE_DENSE_BATCH_INFLIGHT");
        FakeDenseEngine eng(6);
        eng.hold_first_prefill = true;
        xe2::DenseBatchScheduler<FakeDenseEngine> sched(eng, /*chunk=*/4, /*eos=*/{}, /*interval=*/1);

        std::atomic<int> probes_seen{0};
        std::vector<std::future<GenerateStats>> futs;
        for (int i = 0; i < 4; ++i) {
            futs.push_back(std::async(std::launch::async, [&, i] {
                GenerateRequest req;
                req.prompt_ids = {1 + i, 2 + i};
                req.max_tokens = 16;
                req.sampling.temperature = 0.0f;
                req.abort_probe = [&] {
                    probes_seen.fetch_add(1, std::memory_order_relaxed);
                    return false;
                };
                int seen = 0;
                return sched.submit(req, [&](int32_t, const xe2::TokenLogprobInfo*) {
                    ++seen;
                    if (i == 0 && seen == 1) {
                        // Hold slot 0's callback until the scheduler has executed >= 6 decode steps
                        // with n >= 4 (so slot 0's in_flight climbs well past the old < 2 cliff!).
                        std::unique_lock<std::mutex> lk(eng.mu);
                        eng.cv.wait_for(lk, std::chrono::seconds(2), [&] { return eng.decode4_calls >= 6; });
                    }
                    return true;
                });
            }));
        }

        // Wait until slot 0 enters prefill_slot and the other 3 decoders are queued, then also enqueue
        // the 32-token (8-chunk) interleaved prefill request before releasing hold_first_prefill.
        {
            std::unique_lock<std::mutex> lk(eng.mu);
            eng.cv.wait_for(lk, std::chrono::seconds(2), [&] { return eng.prefill_entered >= 1; });
        }
        auto pf_fut = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt_ids.resize(32, 7);
            req.max_tokens = 4;
            req.sampling.temperature = 0.0f;
            req.abort_probe = [&] {
                probes_seen.fetch_add(1, std::memory_order_relaxed);
                return false;
            };
            return sched.submit(req, [&](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });

        for (int wait = 0; wait < 200 && sched.pending_count() < 4; ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            std::lock_guard<std::mutex> lk(eng.mu);
            eng.release_first_prefill = true;
        }
        eng.cv.notify_all();

        for (auto& f : futs) {
            const auto st = f.get();
            check(st.completion_tokens == 16, "DenseBatch decoder completed all 16 tokens");
        }
        const auto pf_st = pf_fut.get();
        check(pf_st.completion_tokens == 4, "DenseBatch interleaved prefill request completed");
        check(eng.max_decode_batch >= 4 && eng.decode4_calls >= 6,
              "DenseBatch kept all 4 active decoders batched during interleaved prefill & jitter");
        check(probes_seen.load() > 0, "DenseBatch still invoked abort_probe during multi-chunk prefill");
    }

    // B) Verify rollback env var XE_DISABLE_DENSE_BATCH_INFLIGHT=1 restores legacy in_flight < 2 cap.
    {
        ::setenv("XE_DISABLE_DENSE_BATCH_INFLIGHT", "1", 1);
        FakeDenseEngine eng(4);
        xe2::DenseBatchScheduler<FakeDenseEngine> sched(eng, /*chunk=*/4, /*eos=*/{}, /*interval=*/1);

        std::mutex slow_mu;
        std::condition_variable slow_cv;
        bool unblock_slow = false;

        auto slow_fut = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt_ids = {1, 2};
            req.max_tokens = 6;
            req.sampling.temperature = 0.0f;
            int seen = 0;
            return sched.submit(req, [&](int32_t, const xe2::TokenLogprobInfo*) {
                if (++seen == 1) {
                    std::unique_lock<std::mutex> lk(slow_mu);
                    slow_cv.wait_for(lk, std::chrono::milliseconds(40), [&] { return unblock_slow; });
                }
                return true;
            });
        });
        auto fast_fut = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt_ids = {3, 4};
            req.max_tokens = 10;
            req.sampling.temperature = 0.0f;
            return sched.submit(req, [&](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });

        const auto fast_st = fast_fut.get();
        {
            std::lock_guard<std::mutex> lk(slow_mu);
            unblock_slow = true;
            slow_cv.notify_all();
        }
        const auto slow_st = slow_fut.get();
        ::unsetenv("XE_DISABLE_DENSE_BATCH_INFLIGHT");
        check(fast_st.completion_tokens == 10 && slow_st.completion_tokens == 6,
              "XE_DISABLE_DENSE_BATCH_INFLIGHT=1 rollback completes both slots cleanly");
    }
}

// ============================================================================
// 3. Adaptive Prefill/Decode Interleave (100K-Context Stall Cap + Rollback)
// ============================================================================

void test_adaptive_interleave_100k_stall_cap() {
    // 100K-context prefill: 512 tokens costs 140 ms (0.2734 ms/tok), active decoders cost 12 ms/step.
    // T* = 4.0 + max(8.0, 12.0) = 16.0 ms -> effective chunk shrinks from 512 -> 64 tokens (~17.5 ms).
    {
        xe2::Qwen4InterleavePolicy pol{};
        pol.decode_steps_per_prefill = 1;
        pol.adaptive_budget_enabled = true;

        for (int i = 0; i < 6; ++i) pol.observe_decode_ms(12.0);
        check(std::abs(pol.prefill_budget_ms() - 16.0) < 0.01,
              "adaptive interleave T* = 4 + max(8, 12) = 16 ms");

        // Observe one 140 ms / 512-token long-context prefill chunk while decoding is active.
        pol.observe_prefill_ms(512, 140.0, /*had_decoding=*/true);
        pol.on_prefill(/*had_decoding=*/true);

        const int shrunk = pol.effective_prefill_chunk(512, /*has_decoding=*/true, /*preserve_fixed=*/false);
        check(shrunk == 64, "100K-context 140ms/512tok chunk shrinks to 64-token tile (~17.5ms stall)");
        check(shrunk % 64 == 0, "shrunk prefill chunk stays 64-token tile aligned");

        // Fixed-chunk prefill (e.g. vision) and decode-idle prefill must NOT shrink.
        check(pol.effective_prefill_chunk(512, /*has_decoding=*/true, /*preserve_fixed=*/true) == 512,
              "preserve_fixed_chunk keeps full 512 chunk");
        check(pol.effective_prefill_chunk(2048, /*has_decoding=*/false, /*preserve_fixed=*/false) == 2048,
              "no active decoders keeps full base_chunk");

        // Over-budget debt defers next prefill while giving decoders progress, yet NEVER starves prefill.
        check(!pol.prefill_now(true, true), "immediately after 140ms overshoot, prefill yields to decoders");
        int decode_steps_until_resume = 0;
        while (!pol.prefill_now(true, true) && decode_steps_until_resume < 32) {
            pol.on_decode();
            ++decode_steps_until_resume;
        }
        check(decode_steps_until_resume >= 2 && decode_steps_until_resume <= pol.max_adaptive_defer_steps,
              "adaptive debt pacing yields 2..8 decode steps and never starves prefill");
    }

    // Fast short-context prefill (6 ms / 512 tokens) stays at full 512-token chunk and 1:1 cadence.
    {
        xe2::Qwen4InterleavePolicy pol{};
        pol.observe_decode_ms(10.0);
        pol.observe_prefill_ms(512, 6.0, /*had_decoding=*/true);
        pol.on_prefill(/*had_decoding=*/true);
        check(pol.effective_prefill_chunk(512, /*has_decoding=*/true, /*preserve_fixed=*/false) == 512,
              "fast short-context prefill stays at 512 tokens");
        pol.on_decode();
        check(pol.prefill_now(true, true), "fast prefill resumes immediately after 1 decode step");
    }

    // Rollback (XE_DISABLE_ADAPTIVE_INTERLEAVE=1 -> adaptive_budget_enabled=false): legacy behavior.
    {
        xe2::Qwen4InterleavePolicy pol{};
        pol.adaptive_budget_enabled = false;
        pol.observe_decode_ms(12.0);
        pol.observe_prefill_ms(512, 140.0, /*had_decoding=*/true);
        pol.on_prefill(/*had_decoding=*/true);
        check(pol.effective_prefill_chunk(512, /*has_decoding=*/true, /*preserve_fixed=*/false) == 512,
              "adaptive_budget_enabled=false rollback keeps 512-token chunk");
        pol.on_decode();
        check(pol.prefill_now(true, true),
              "adaptive_budget_enabled=false rollback restores static 1-step cadence");
    }
}

// ============================================================================
// 4. Zero-Allocation SSE Prefix + Heartbeat + O(1) Reasoning Tokens
// ============================================================================

void test_http_sse_prefix_byte_parity_and_reuse() {
    const std::string req_id = "chatcmpl-\"req\\1\n";
    const std::string model_id = "qwen/4-35b-\"exl3\"";
    const int64_t created = 1765432100;
    const std::string delta_text = "Hello \"world\"\nline2\\end";
    const std::string logprobs = ",\"logprobs\":{\"content\":[]}";

    const auto prefix = xe2::HttpSsePrefix::make(json_escape_ref(req_id), created, json_escape_ref(model_id));
    std::string buf;
    buf.reserve(512);
    const char* initial_ptr = buf.data();
    const size_t initial_cap = buf.capacity();

    // 1) Chat init chunk
    {
        prefix.format_chat_init(buf);
        const std::string legacy =
            "data: {\"id\":" + json_escape_ref(req_id) +
            ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_escape_ref(model_id) +
            ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
        check(buf == legacy, "HttpSsePrefix::format_chat_init matches legacy byte-for-byte");
    }

    // 2) Chat content delta
    {
        prefix.format_chat_field_delta(buf, "\"content\":", json_escape_ref(delta_text), logprobs);
        const std::string legacy =
            "data: {\"id\":" + json_escape_ref(req_id) +
            ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_escape_ref(model_id) +
            ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_escape_ref(delta_text) +
            "},\"finish_reason\":null" + logprobs + "}]}\n\n";
        check(buf == legacy, "HttpSsePrefix::format_chat_field_delta(content) matches legacy byte-for-byte");
    }

    // 3) Chat reasoning_content delta
    {
        prefix.format_chat_field_delta(buf, "\"reasoning_content\":", json_escape_ref(delta_text), "");
        const std::string legacy =
            "data: {\"id\":" + json_escape_ref(req_id) +
            ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_escape_ref(model_id) +
            ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":" + json_escape_ref(delta_text) +
            "},\"finish_reason\":null}]}\n\n";
        check(buf == legacy, "HttpSsePrefix::format_chat_field_delta(reasoning_content) matches legacy byte-for-byte");
    }

    // 4) Chat tool_calls delta
    {
        const std::string tc_obj = "{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\"}]}";
        prefix.format_chat_delta(buf, tc_obj, "");
        const std::string legacy =
            "data: {\"id\":" + json_escape_ref(req_id) +
            ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_escape_ref(model_id) +
            ",\"choices\":[{\"index\":0,\"delta\":" + tc_obj + ",\"finish_reason\":null}]}\n\n";
        check(buf == legacy, "HttpSsePrefix::format_chat_delta(tool_calls) matches legacy byte-for-byte");
    }

    // 5) Text completion delta
    {
        prefix.format_text_delta(buf, json_escape_ref(delta_text), logprobs);
        const std::string legacy =
            "data: {\"id\":" + json_escape_ref(req_id) +
            ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_escape_ref(model_id) +
            ",\"choices\":[{\"index\":0,\"text\":" + json_escape_ref(delta_text) +
            ",\"finish_reason\":null" + logprobs + "}]}\n\n";
        check(buf == legacy, "HttpSsePrefix::format_text_delta matches legacy byte-for-byte");
    }

    // 6) Finish chunks (chat & text) + usage prefixes (chat & text)
    for (bool is_chat : {true, false}) {
        prefix.format_finish(buf, is_chat, json_escape_ref("stop"));
        const std::string legacy_fin =
            is_chat
                ? ("data: {\"id\":" + json_escape_ref(req_id) +
                   ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                   ",\"model\":" + json_escape_ref(model_id) +
                   ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
                : ("data: {\"id\":" + json_escape_ref(req_id) +
                   ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                   ",\"model\":" + json_escape_ref(model_id) +
                   ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n");
        check(buf == legacy_fin,
              std::string("HttpSsePrefix::format_finish(") + (is_chat ? "chat" : "text") + ") byte-for-byte");

        prefix.format_usage_prefix(buf, is_chat);
        const std::string legacy_u =
            "data: {\"id\":" + json_escape_ref(req_id) +
            ",\"object\":" + json_escape_ref(is_chat ? "chat.completion.chunk" : "text_completion") +
            ",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_escape_ref(model_id) +
            ",\"choices\":[]";
        check(buf == legacy_u,
              std::string("HttpSsePrefix::format_usage_prefix(") + (is_chat ? "chat" : "text") + ") byte-for-byte");
    }

    // 7) Zero-reallocation reuse across 1,000 normal token emissions.
    for (int i = 0; i < 1000; ++i) {
        prefix.format_chat_field_delta(buf, "\"content\":", "\"tok\"", "");
    }
    check(buf.data() == initial_ptr && buf.capacity() == initial_cap,
          "reusable SSE frame buffer performs zero reallocations across 1,000 token frames");
}

void test_http_sse_heartbeat_low_contention() {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        check(false, "socketpair for heartbeat test");
        return;
    }

    {
        xe2::HttpSseHeartbeat hb(sv[0], std::chrono::milliseconds(30), ": ping\n\n");
        // Rapid token writes every 5 ms for 90 ms push deadline atomically: zero pings should fire.
        for (int i = 0; i < 18; ++i) {
            const std::string frame = "data: " + std::to_string(i) + "\n\n";
            const bool ok = hb.write([&] {
                return ::send(sv[0], frame.data(), frame.size(), MSG_NOSIGNAL) == (ssize_t)frame.size();
            });
            check(ok, "heartbeat write succeeds");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        // Now go idle for 80 ms: at least one keep-alive ping must fire.
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        const auto t0 = std::chrono::steady_clock::now();
        hb.stop();
        const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t0).count();
        check(stop_ms < 50, "HttpSseHeartbeat::stop() returns promptly (< 50 ms)");
    }

    ::shutdown(sv[0], SHUT_WR);
    std::string received;
    char tmp[1024];
    for (;;) {
        const ssize_t n = ::recv(sv[1], tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        received.append(tmp, (size_t)n);
    }
    ::close(sv[0]);
    ::close(sv[1]);

    check(received.find("data: 17\n\n") != std::string::npos, "all active token frames delivered intact");
    check(received.find(": ping\n\n") != std::string::npos, "idle keep-alive ping delivered after quiet window");
    // Ensure pings did NOT split or precede the active token stream.
    const size_t last_data = received.rfind("data: 17\n\n");
    const size_t first_ping = received.find(": ping\n\n");
    check(first_ping != std::string::npos && first_ping > last_data,
          "atomic deadline prevented keep-alive frames during active token writes");
}

void test_reasoning_tokens_o1_incremental() {
    // 1) Qwen4 explicit <think>...</think> with control tags (token_units=0) and multi-token UTF-8 (token_units=3).
    {
        Tokenizer::ReasoningSplitter rsplit("qwen4", PromptReasoning::None);
        std::string full_r, full_c;
        auto feed = [&](int32_t tid, const std::string& s, int units) {
            auto d = rsplit.push(tid, s, units);
            full_r += d.reasoning;
            full_c += d.content;
        };
        feed(151667, "<think>", 0);
        feed(10, "step", 1);
        feed(11, " one", 1);
        feed(-1, "\xF0\x9F\x9A\x80", 3); // 3-token UTF-8 emoji flush
        feed(151668, "</think>", 0);
        feed(20, "answer", 1);
        auto tail = rsplit.finish();
        full_r += tail.reasoning;
        full_c += tail.content;

        check(full_r == "step one\xF0\x9F\x9A\x80" && full_c == "answer",
              "Qwen4 ReasoningSplitter splits reasoning/content cleanly");
        check(rsplit.reasoning_tokens() == 5,
              "Qwen4 O(1) reasoning_tokens == 5 (1+1+3, control tags excluded)");
    }

    // 2) Qwen4 prompt_reasoning=Open + empty think block -> 0.
    {
        Tokenizer::ReasoningSplitter rsplit("qwen4", PromptReasoning::Open);
        rsplit.push(151668, "</think>", 0);
        rsplit.push(20, "direct", 1);
        rsplit.finish();
        check(rsplit.reasoning_tokens() == 0, "empty implicit reasoning block yields 0 reasoning_tokens");
    }

    // 3) Gemma-4 thought block (<|channel>thought\n ... <channel|>): tokens counted accurately.
    {
        Tokenizer::ReasoningSplitter rsplit("gemma4", PromptReasoning::None);
        std::string full_r, full_c;
        auto feed = [&](const std::string& s, int units) {
            auto d = rsplit.push(-1, s, units);
            full_r += d.reasoning;
            full_c += d.content;
        };
        feed("<|channel>thought\n", 0);
        feed("a", 1);
        feed(" b", 1);
        feed(" c", 1);
        feed("<channel|>", 0);
        feed("final", 1);
        auto tail = rsplit.finish();
        full_r += tail.reasoning;
        full_c += tail.content;

        check(full_r == "a b c" && full_c == "final", "Gemma-4 thought block split cleanly");
        check(rsplit.reasoning_tokens() == 3, "Gemma-4 O(1) reasoning_tokens == 3");
    }

    // 4) Unclosed Gemma-4 thought block flushed on finish().
    {
        Tokenizer::ReasoningSplitter rsplit("gemma4", PromptReasoning::Open);
        std::string full_r;
        full_r += rsplit.push(-1, "p1", 1).reasoning;
        full_r += rsplit.push(-1, " p2", 1).reasoning;
        full_r += rsplit.finish().reasoning;
        check(full_r == "p1 p2" && rsplit.reasoning_tokens() == 2,
              "Gemma-4 unclosed thought block flushes held_reasoning_tokens on finish()");
    }

    // 5) Tool-call interrupt mid-reasoning stops reasoning token counting cleanly.
    {
        Tokenizer::ReasoningSplitter rsplit("qwen4", PromptReasoning::Open);
        rsplit.set_tool_call_token(999);
        rsplit.push(1, "plan", 1);
        rsplit.push(2, " call", 1);
        rsplit.push(999, "<tool_call>", 0);
        rsplit.push(3, "{\"name\":\"foo\"}", 1);
        rsplit.finish();
        check(rsplit.reasoning_tokens() == 2,
              "tool-call interrupt closes reasoning without counting tool payload tokens");
    }
}

} // namespace

int main() {
    test_swarm_c1_to_c32_no_cliff();
    test_swarm_conf_rows_monotonicity_and_fail_closed();
    test_dense_batch_no_drop_on_probe_due_and_jitter();
    test_adaptive_interleave_100k_stall_cap();
    test_http_sse_prefix_byte_parity_and_reuse();
    test_http_sse_heartbeat_low_contention();
    test_reasoning_tokens_o1_incremental();

    std::printf("test_c16_swarm_batching_cpu: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
