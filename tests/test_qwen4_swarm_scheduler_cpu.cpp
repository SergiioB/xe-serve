// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the batched DFlash row-budget planner (src/qwen4_swarm_scheduler.hpp) and the
// XE_GDN_SSTATE dtype parser / byte accounting (src/qwen4_gdn_state.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_swarm_scheduler_cpu.cpp -o /tmp/t && /tmp/t
#include "qwen4_gdn_state.hpp"
#include "qwen4_swarm_scheduler.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>

using namespace xe2;

static int g_failed = 0, g_passed = 0;

static void check(const std::string& name, bool ok) {
    if (!ok) {
        std::printf("[FAIL] %s\n", name.c_str());
        ++g_failed;
    } else {
        ++g_passed;
    }
}

static std::array<int8_t, kSwarmMaxSlots> want_all(int k) {
    std::array<int8_t, kSwarmMaxSlots> w;
    w.fill((int8_t)k);
    return w;
}

static uint16_t lanes(int c) { return (uint16_t)((1u << c) - 1u); }

// Every structural invariant a plan must hold: rows <= budget <= 32, contiguous per-lane blocks in lane
// order, an anchor for every active lane, k within [0, min(k_want, 7)], nothing for inactive lanes.
static bool plan_ok(const RoundPlan& p, int budget, uint16_t mask, const std::array<int8_t, kSwarmMaxSlots>& w) {
    if (p.rows == 0 || p.rows > kMaxMultiSlotVerifyM || p.rows > budget || p.active_mask != mask) return false;
    int row = 0;
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        const bool on = mask >> i & 1u;
        if (!on) {
            if (p.row_count[i] != 0 || p.k_plan[i] != -1) return false;
            continue;
        }
        if (w[i] < 0 ? p.k_plan[i] != -1 : (p.k_plan[i] < 0 || p.k_plan[i] > std::min<int>(w[i], kSwarmMaxDraftK)))
            return false;
        if (p.row_base[i] != row || p.row_count[i] != 1 + std::max<int>(0, p.k_plan[i])) return false;
        row += p.row_count[i];
    }
    return row == p.rows;
}

static void test_exhaustive_invariants() {
    // C = 1..16, K = 0..7, every budget 8..32, every contiguous and several sparse masks.
    bool ok = true;
    int plans = 0;
    const uint16_t sparse[] = {0x8001, 0x5555, 0xAAAA, 0x0F0F, 0xF0F0, 0x1248, 0x7FFE, 0xFFFF};
    for (int budget = 8; budget <= 32; ++budget)
        for (int k = 0; k <= 7; ++k) {
            const auto w = want_all(k);
            for (int c = 1; c <= kSwarmMaxSlots; ++c) {
                SwarmRoundState st;
                const auto p = plan_swarm_round(SwarmCaps{}, budget, lanes(c), w, st);
                if (c > budget) { ok &= p.rows == 0; continue; }
                ok &= plan_ok(p, budget, lanes(c), w);
                ++plans;
            }
            for (uint16_t m : sparse) {
                SwarmRoundState st;
                const int c = __builtin_popcount(m);
                const auto p = plan_swarm_round(SwarmCaps{}, budget, m, w, st);
                if (c > budget) { ok &= p.rows == 0; continue; }
                ok &= plan_ok(p, budget, m, w);
                ++plans;
            }
        }
    check("exhaustive C=1..16 x K=0..7 x budget 8..32 x masks: rows <= 32, contiguous lane blocks (" +
              std::to_string(plans) + " plans)", ok);
}

static void test_full_budget_shapes() {
    SwarmRoundState st;
    auto p = plan_swarm_round(SwarmCaps{}, 32, lanes(16), want_all(1), st);
    check("C=16 K=1 -> rows = 32", p.rows == 32 && plan_ok(p, 32, lanes(16), want_all(1)));
    p = plan_swarm_round(SwarmCaps{}, 32, lanes(16), want_all(7), st);
    check("C=16 K=7 -> rows = 32, k = 1 each", p.rows == 32 &&
          std::all_of(p.k_plan.begin(), p.k_plan.end(), [](int8_t k) { return k == 1; }));
    p = plan_swarm_round(SwarmCaps{}, 32, lanes(8), want_all(3), st);
    check("C=8 K=3 -> rows = 32", p.rows == 32 && plan_ok(p, 32, lanes(8), want_all(3)));
    p = plan_swarm_round(SwarmCaps{}, 32, lanes(4), want_all(7), st);
    check("C=4 K=7 -> rows = 32", p.rows == 32);
    p = plan_swarm_round(SwarmCaps{}, 32, lanes(1), want_all(7), st);
    check("C=1 K=7 -> rows = 8", p.rows == 8 && p.k_plan[0] == 7);
    p = plan_swarm_round(SwarmCaps{}, 15, lanes(16), want_all(7), st);
    check("C=16 over a 15-row budget fails closed (rows = 0)", p.rows == 0);
    p = plan_swarm_round(SwarmCaps{}, 64, lanes(16), want_all(7), st);
    check("budget above 32 is clamped to 32 verify rows", p.rows == 32);
}

static void test_legacy_c_le_4() {
    // C <= 4 must reproduce the pre-swarm arithmetic: k_i = min(k_want_i, (B - C) / drafting), no redistribution.
    bool ok = true;
    for (int budget = 8; budget <= 32; ++budget)
        for (int c = 1; c <= 4; ++c)
            for (int mix = 0; mix < 256; ++mix) {
                std::array<int8_t, kSwarmMaxSlots> w;
                w.fill(-1);
                int drafting = 0;
                for (int i = 0; i < c; ++i) {
                    const int v = (mix >> (2 * i)) & 3;  // -1, 0, 3, 7
                    w[i] = (int8_t)(v == 0 ? -1 : v == 1 ? 0 : v == 2 ? 3 : 7);
                    drafting += w[i] >= 0;
                }
                if (!drafting) continue;
                const int cap = (budget - c) / drafting;
                SwarmRoundState st;
                const auto p = plan_swarm_round(SwarmCaps{}, budget, lanes(c), w, st);
                for (int i = 0; i < c; ++i) {
                    const int legacy = w[i] < 0 ? -1 : std::min<int>(w[i], cap);
                    ok &= p.k_plan[i] == legacy;
                }
                ok &= st.rr_cursor == 0;
            }
    check("C <= 4 plans equal the legacy uniform cap (no spare-row redistribution)", ok);
}

static void test_fairness() {
    // Spare rows rotate: after every round, total draft rows per lane differ by at most 1.
    struct Shape { int c, k, budget; };
    const Shape shapes[] = {{5, 7, 32}, {6, 7, 32}, {7, 7, 32}, {9, 7, 32}, {10, 3, 32},
                            {12, 7, 32}, {13, 2, 32}, {15, 7, 32}, {16, 7, 31}, {11, 7, 24}};
    for (const auto& s : shapes) {
        SwarmRoundState st;
        std::array<long, kSwarmMaxSlots> total{};
        bool spread_ok = true, anchors_ok = true, full = true;
        for (int r = 0; r < 200; ++r) {
            const auto p = plan_swarm_round(SwarmCaps{}, s.budget, lanes(s.c), want_all(s.k), st);
            full &= p.rows == std::min(s.budget, s.c * (1 + s.k));
            for (int i = 0; i < s.c; ++i) {
                anchors_ok &= p.row_count[i] >= 1;
                total[i] += p.k_plan[i];
            }
            const auto [lo, hi] = std::minmax_element(total.begin(), total.begin() + s.c);
            spread_ok &= *hi - *lo <= 1;
        }
        check("fairness C=" + std::to_string(s.c) + " K=" + std::to_string(s.k) + " B=" + std::to_string(s.budget) +
                  ": 200 rounds, every lane anchored, draft-row spread <= 1, budget filled",
              spread_ok && anchors_ok && full);
    }
    // A lane that wants fewer rows never blocks the others from the spare budget.
    SwarmRoundState st;
    auto w = want_all(7);
    w[2] = 0;
    w[5] = 1;
    const auto p = plan_swarm_round(SwarmCaps{}, 32, lanes(8), w, st);
    check("C=8 mixed wants: capped lanes keep their ceiling, spare rows go to the rest",
          p.rows == 32 && p.k_plan[2] == 0 && p.k_plan[5] == 1 && plan_ok(p, 32, lanes(8), w));
    // Determinism: identical state and inputs give identical plans.
    SwarmRoundState a, b;
    bool same = true;
    for (int r = 0; r < 50; ++r) {
        const auto pa = plan_swarm_round(SwarmCaps{}, 32, lanes(12), want_all(7), a);
        const auto pb = plan_swarm_round(SwarmCaps{}, 32, lanes(12), want_all(7), b);
        same &= pa.k_plan == pb.k_plan && pa.round_id == pb.round_id && pa.round_id == (uint64_t)r;
    }
    check("planner is deterministic and numbers rounds", same);
}

static void test_mixed_states_c16() {
    // 16 slots: lanes 0..3 prefilling (inactive), 4..7 decoding without a drafter, 8..15 drafting.
    const uint16_t mask = 0xFFF0;
    auto w = want_all(7);
    for (int i = 4; i < 8; ++i) w[i] = -1;
    SwarmRoundState st;
    const auto p = plan_swarm_round(SwarmCaps{}, 32, mask, w, st);
    bool ok = plan_ok(p, 32, mask, w) && p.rows == 32 && p.drafting_slots == 8;
    for (int i = 0; i < 4; ++i) ok &= p.row_count[i] == 0 && p.k_plan[i] == -1;
    for (int i = 4; i < 8; ++i) ok &= p.row_count[i] == 1 && p.k_plan[i] == -1;
    int drafts = 0;
    for (int i = 8; i < 16; ++i) {
        ok &= p.k_plan[i] == 2 || p.k_plan[i] == 3;  // uniform cap (32 - 12) / 8 = 2, 4 spare rows rotate
        drafts += p.k_plan[i];
    }
    check("C=16 mixed prefill/decode/drafting: prefill lanes idle, decode lanes anchor-only, drafters share 20 rows",
          ok && drafts == 20);
    std::array<long, kSwarmMaxSlots> total{};
    bool spread = true;
    for (int r = 0; r < 200; ++r) {
        const auto q = plan_swarm_round(SwarmCaps{}, 32, mask, w, st);
        for (int i = 8; i < 16; ++i) total[i] += q.k_plan[i];
        const auto [lo, hi] = std::minmax_element(total.begin() + 8, total.end());
        spread &= *hi - *lo <= 1 && q.rows == 32;
    }
    check("C=16 mixed states: 200 rounds without starving a drafting lane", spread);
}


static void test_finite_dp_wiring() {
    std::array<int8_t, kSwarmMaxSlots> w;
    w.fill(-1);
    w[0] = 7;
    w[1] = 7;

    SwarmRoundState legacy_state, explicit_legacy_state;
    const auto legacy = plan_swarm_round(SwarmCaps{}, 8, lanes(2), w, legacy_state);
    SwarmRoundTuning off;
    const auto explicit_legacy = plan_swarm_round(SwarmCaps{}, 8, lanes(2), w, explicit_legacy_state, &off);
    check("finite-DP tuning defaults off and preserves legacy rows exactly",
          legacy.rows == explicit_legacy.rows && legacy.k_plan == explicit_legacy.k_plan &&
          legacy.row_base == explicit_legacy.row_base && legacy.row_count == explicit_legacy.row_count);

    SwarmRoundTuning dp;
    dp.use_finite_dp = true;
    dp.acceptance[0] = 0.99;
    dp.priority_weight[0] = 10.0;
    dp.acceptance[1] = 0.05;
    dp.priority_weight[1] = 1.0;
    SwarmRoundState dp_state;
    const auto adaptive = plan_swarm_round(SwarmCaps{}, 8, lanes(2), w, dp_state, &dp);
    check("finite-DP opt-in is live and prioritizes the high-value/high-acceptance lane",
          adaptive.rows == 6 && adaptive.k_plan[0] == 4 && adaptive.k_plan[1] == 0 &&
          plan_ok(adaptive, 8, lanes(2), w));

    SwarmRoundTuning corrupt = dp;
    corrupt.acceptance[0] = -0.5;
    SwarmRoundState corrupt_state;
    const auto rejected = plan_swarm_round(SwarmCaps{}, 8, lanes(2), w, corrupt_state, &corrupt);
    check("finite-DP corrupt acceptance telemetry fails closed (rows = 0), no silent fallback", rejected.rows == 0);
}

static void test_plan_status_contract() {
    SwarmRoundState zero_state;
    auto zero = plan_swarm_round(SwarmCaps{}, 4, lanes(8), want_all(7), zero_state);
    check("capacity exhaustion is PlanStatus::ZeroCapacity, not corrupt telemetry",
          zero.rows == 0 && zero.status == PlanStatus::ZeroCapacity);

    SwarmRoundTuning corrupt;
    corrupt.use_finite_dp = true;
    corrupt.acceptance[0] = std::numeric_limits<double>::quiet_NaN();
    SwarmRoundState corrupt_state;
    auto bad = plan_swarm_round(SwarmCaps{}, 8, lanes(2), want_all(7), corrupt_state, &corrupt);
    check("corrupt DP telemetry is PlanStatus::InvalidTelemetry",
          bad.rows == 0 && bad.status == PlanStatus::InvalidTelemetry);

    SwarmRoundState ok_state;
    auto ok = plan_swarm_round(SwarmCaps{}, 8, lanes(2), want_all(2), ok_state);
    check("successful uniform plan is PlanStatus::Ok", ok.rows > 0 && ok.status == PlanStatus::Ok);
}

static void test_exl3_dp_participant_selection_c16() {
    std::array<SwarmParticipantCandidate, 16> candidates{};
    std::array<uint8_t, 32> lag{};
    std::array<size_t, 16> selected{};
    for (int i = 0; i < 16; ++i) {
        candidates[(size_t)i] = SwarmParticipantCandidate{(size_t)i, i, i < 2 ? 4.0 : 0.25};
    }

    std::array<int, 16> participation{};
    bool fg_always = true;
    bool fg_strictly_more_drafts = true;
    bool rows_ok = true;
    for (int round = 0; round < 24; ++round) {
        const size_t n = select_swarm_participants(
            std::span<const SwarmParticipantCandidate>(candidates.data(), candidates.size()),
            lag, 8, std::span<size_t>(selected.data(), selected.size()));
        if (n != 8) rows_ok = false;
        std::array<int8_t, kSwarmMaxSlots> want;
        want.fill(7);
        SwarmRoundTuning tuning;
        tuning.use_finite_dp = true;
        for (size_t i = 0; i < n; ++i) {
            ++participation[selected[i]];
            tuning.priority_weight[i] = selected[i] < 2 ? 4.0 : 0.25;
            tuning.acceptance[i] = 0.8;
        }
        SwarmCaps caps;
        caps.max_verify_rows = 16;
        SwarmRoundState state;
        const auto plan = plan_swarm_round(caps, 16, (uint16_t)((1u << n) - 1u), want, state, &tuning);
        rows_ok &= plan.status == PlanStatus::Ok && plan.rows == 16;
        int min_fg = 99;
        int max_bg = -1;
        bool has_fg0 = false, has_fg1 = false;
        for (size_t i = 0; i < n; ++i) {
            if (selected[i] == 0) has_fg0 = true;
            if (selected[i] == 1) has_fg1 = true;
            if (selected[i] < 2) min_fg = std::min(min_fg, (int)plan.k_plan[i]);
            else max_bg = std::max(max_bg, (int)plan.k_plan[i]);
        }
        fg_always &= has_fg0 && has_fg1;
        fg_strictly_more_drafts &= min_fg > max_bg;
    }
    int min_bg_participation = 24;
    for (int i = 2; i < 16; ++i) min_bg_participation = std::min(min_bg_participation, participation[(size_t)i]);
    check("2 FG + 14 BG EXL3 DP: FG always selected and receives strictly more draft rows",
          fg_always && fg_strictly_more_drafts && rows_ok);
    check("2 FG + 14 BG EXL3 DP: every background lane participates (no starvation)",
          min_bg_participation >= 6 && participation[0] == 24 && participation[1] == 24);
    check("EXL3 16-row DP participant capacity is 8", swarm_dp_participant_capacity(16, 16) == 8);
}

static void test_slot_lease_epochs() {
    SlotLease l;
    check("fresh lease accepts nothing", !l.accepts(0));
    l.acquire(3, 100);
    const uint32_t e1 = l.epoch;
    check("acquired lease accepts its epoch", l.accepts(e1) && l.slot_id == 3 && l.req_id == 100 && l.prefilling);
    l.release();
    check("released lease rejects the old epoch", !l.accepts(e1));
    l.acquire(3, 101);
    check("recycled slot rejects a stale event from the previous request", !l.accepts(e1) && l.accepts(l.epoch));
    check("epoch strictly increases across recycle", l.epoch > e1 + 1);
}

static void test_gdn_sstate() {
    check("XE_GDN_SSTATE unset -> fp32", parse_gdn_sstate_dtype(nullptr) == GdnStateDtype::F32);
    check("XE_GDN_SSTATE=fp32", parse_gdn_sstate_dtype("fp32") == GdnStateDtype::F32);
    check("XE_GDN_SSTATE=bf16", parse_gdn_sstate_dtype("bf16") == GdnStateDtype::BF16);
    for (const char* bad : {"", "BF16", "fp16", "bf16 ", "f32", "1"}) {
        bool threw = false;
        try { (void)parse_gdn_sstate_dtype(bad); } catch (const std::runtime_error&) { threw = true; }
        check(std::string("XE_GDN_SSTATE='") + bad + "' throws", threw);
    }
    // Qwen4-35B-A3B: 30 GDN layers x 32 v-heads x 128 x 128 per slot.
    const uint64_t f32_slot = gdn_sstate_bytes(GdnStateDtype::F32, 30, 32, 128, 128, 1);
    const uint64_t bf_slot = gdn_sstate_bytes(GdnStateDtype::BF16, 30, 32, 128, 128, 1);
    check("FP32 S_state = 60 MiB per slot", f32_slot == 60ull << 20);
    check("BF16 S_state = 30 MiB per slot (2.0x)", bf_slot == 30ull << 20 && f32_slot == 2 * bf_slot);
    const uint64_t f32_step = gdn_sstate_step_traffic_bytes(GdnStateDtype::F32, 30, 32, 128, 128, 32);
    const uint64_t bf_step = gdn_sstate_step_traffic_bytes(GdnStateDtype::BF16, 30, 32, 128, 128, 32);
    check("C=32 step traffic: FP32 4.03 GB -> BF16 2.01 GB",
          f32_step == 4026531840ull && bf_step == 2013265920ull && f32_step == 2 * bf_step);
    // Qwen3.8-27B hybrid (Qwen3HybridEngine): 48 GDN layers x 48 v-heads x 128 x 128. One serial decode step reads
    // and writes every state once: 144 MiB resident, 288 MiB of traffic at FP32, half of both at BF16.
    const uint64_t q3_f32 = gdn_sstate_step_traffic_bytes(GdnStateDtype::F32, 48, 48, 128, 128, 1);
    const uint64_t q3_bf16 = gdn_sstate_step_traffic_bytes(GdnStateDtype::BF16, 48, 48, 128, 128, 1);
    check("Qwen3.8-27B S_state layer bytes: FP32 3 MiB -> BF16 1.5 MiB",
          gdn_sstate_layer_bytes(GdnStateDtype::F32, 48, 128, 128) == 3ull << 20 &&
          gdn_sstate_layer_bytes(GdnStateDtype::BF16, 48, 128, 128) == 3ull << 19);
    check("Qwen3.8-27B per-token S_state traffic: FP32 288 MiB -> BF16 144 MiB (-151 MB/tok)",
          q3_f32 == 301989888ull && q3_bf16 == 150994944ull && q3_f32 - q3_bf16 == 150994944ull);
}

int main() {
    test_exhaustive_invariants();
    test_full_budget_shapes();
    test_legacy_c_le_4();
    test_fairness();
    test_mixed_states_c16();
    test_finite_dp_wiring();
    test_plan_status_contract();
    test_exl3_dp_participant_selection_c16();
    test_slot_lease_epochs();
    test_gdn_sstate();
    std::printf("test_qwen4_swarm_scheduler_cpu: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed ? 1 : 0;
}
