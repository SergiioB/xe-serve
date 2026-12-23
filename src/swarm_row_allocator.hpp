// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Production-shaped, zero-allocation finite-DP speculative row allocator.
//
// This header is deliberately standalone (standard library only) so it can be
// audited and benchmarked outside xe-serve.  Its output mirrors the production
// RoundPlan contract in src/qwen4_swarm_scheduler.hpp: every active lane owns a
// contiguous block consisting of one anchor row plus K speculative rows, lanes
// are packed in ascending slot order, inactive/non-drafting lanes have
// k_plan=-1, and rows==0 denotes fail-closed input.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace xe2 {

inline constexpr int kAllocatorMaxSlots = 32;
inline constexpr int kAllocatorMaxRows = 32;
inline constexpr int kQwen4MaxDraftK = 7;
inline constexpr int kDenseFlatMaxDraftK = 15;

inline constexpr std::array<int, 5> kQwen4SpecDepths{0, 1, 2, 4, 7};
inline constexpr std::array<int, 7> kDenseFlatVerifyDepths{0, 1, 2, 4, 7, 11, 15};

enum class SpecDepthProfile : uint8_t {
    Qwen4Block = 0,       // {0,1,2,4,7}, exact-row Qwen4/DFlash/Glimpse profile
    DenseFlatVerify = 1,  // {0,1,2,4,7,11,15}, flat-verify dense-engine profile
};

enum class AllocatorObjective : uint8_t {
    WeightedThroughput = 0,  // maximize sum_i w_i E_acc(K_i,alpha_i) / V(M)
    LagrangianPenalty = 1,   // Wave-4 comparison form: benefit - lambda M^2/(2C)
};

enum class PriorityClass : uint8_t {
    Interactive = 0,
    Streaming = 1,
    Normal = 2,
    Background = 3,
};

inline constexpr double priority_weight(PriorityClass p) noexcept {
    switch (p) {
        case PriorityClass::Interactive: return 4.0;
        case PriorityClass::Streaming: return 2.0;
        case PriorityClass::Normal: return 1.0;
        case PriorityClass::Background: return 0.25;
    }
    return 1.0;
}

// Planner outcome.  rows==0 is not a sufficient error contract: legitimate
// capacity exhaustion (more active anchors than verify rows) must stay
// distinguishable from corrupt telemetry or impossible control-plane inputs.
enum class PlanStatus : uint8_t {
    Ok = 0,
    ZeroCapacity = 1,
    InvalidTelemetry = 2,
};

inline const char* plan_status_name(PlanStatus status) noexcept {
    switch (status) {
        case PlanStatus::Ok: return "ok";
        case PlanStatus::ZeroCapacity: return "zero-capacity";
        case PlanStatus::InvalidTelemetry: return "invalid-telemetry";
    }
    return "invalid-telemetry";
}

inline std::span<const int> allowed_depths(SpecDepthProfile profile) noexcept {
    if (profile == SpecDepthProfile::DenseFlatVerify) return kDenseFlatVerifyDepths;
    return kQwen4SpecDepths;
}

// Public-receipt-calibrated 1x B70 full speculative step-time approximation.
// The first row anchor is anchored at public V(1)=7.81 ms.  Every additional
// packed row carries the fitted Wave-4 target row overhead plus the fitted
// drafter row cost.  This intentionally is a scheduler control-plane cost, not
// a claim that every production row has identical expert-union cost.
inline constexpr double kB70PublicVerifyV1Ms = 7.81;
inline constexpr double kB70Wave4TargetRowMs = 0.5940299700023556;
inline constexpr double kB70Wave4DraftRowMs = 1.0147941092583073;
inline constexpr double kB70SpeculativeMarginalRowMs = kB70Wave4TargetRowMs + kB70Wave4DraftRowMs;

using StepCostTable = std::array<double, kAllocatorMaxRows + 1>;

inline constexpr StepCostTable make_b70_speculative_step_cost_table() noexcept {
    StepCostTable v{};
    v[0] = kB70PublicVerifyV1Ms;
    for (int m = 1; m <= kAllocatorMaxRows; ++m) {
        v[(size_t)m] = kB70PublicVerifyV1Ms + kB70SpeculativeMarginalRowMs * (double)(m - 1);
    }
    return v;
}

struct AllocatorConfig {
    int max_verify_rows = kAllocatorMaxRows;
    SpecDepthProfile depth_profile = SpecDepthProfile::Qwen4Block;
    AllocatorObjective objective = AllocatorObjective::WeightedThroughput;
    double lagrangian_lambda = 1.0;
    StepCostTable step_cost_ms = make_b70_speculative_step_cost_table();
    double ema_beta = 0.7;
    double tie_tolerance = 1e-12;
};

// Per-physical-slot planner input.  acceptance is the fast EMA acceptance
// estimate hat_alpha in [0,1].  max_k is the lane-local engine/sequence ceiling;
// finite allowed depths above it are simply unreachable.  drafting=false means
// anchor-only and produces k_plan=-1 exactly like the production planner.
struct SlotOffer {
    bool drafting = true;
    double priority_weight = 1.0;
    double acceptance = 0.5;
    int max_k = kQwen4MaxDraftK;
};

struct AllocationPlan {
    bool valid = false;
    PlanStatus status = PlanStatus::InvalidTelemetry;
    uint32_t active_mask = 0;
    uint8_t active_slots = 0;
    uint8_t drafting_slots = 0;
    uint8_t rows = 0;  // sum(row_count), zero means fail-closed/no valid plan
    std::array<int8_t, kAllocatorMaxSlots> k_plan{};
    std::array<uint8_t, kAllocatorMaxSlots> row_base{};
    std::array<uint8_t, kAllocatorMaxSlots> row_count{};
    double weighted_expected_tokens = 0.0;
    double objective_value = 0.0;
    double step_cost_ms = 0.0;
    uint32_t dp_relaxations = 0;
    uint64_t round_id = 0;
};

inline AllocationPlan invalid_allocation_plan(uint32_t active_mask = 0,
                                               PlanStatus status = PlanStatus::InvalidTelemetry) noexcept {
    AllocationPlan out;
    out.status = status;
    out.active_mask = active_mask;
    out.k_plan.fill(-1);
    return out;
}

inline double expected_accepted_tokens(double alpha, int k) noexcept {
    if (k <= 0) return 1.0;  // the always-committed anchor/bonus token
    if (alpha >= 0.999999999) return (double)(k + 1);
    if (alpha <= 0.0) return 1.0;
    // Exact geometric chain sum_{j=0}^k alpha^j.  The iterative form avoids a
    // general pow() call in every scheduler round and is numerically stable
    // even when alpha approaches one.
    double power = 1.0;
    double sum = 1.0;
    for (int j = 1; j <= k; ++j) {
        power *= alpha;
        sum += power;
    }
    return sum;
}

namespace detail {

struct CompactLane {
    int slot = -1;
    bool drafting = false;
    double weight = 0.0;
    double acceptance = 0.0;
    int ceiling = 0;
};

inline bool finite_nonnegative(double x) noexcept {
    return std::isfinite(x) && x >= 0.0;
}

}  // namespace detail

// Exact finite dynamic program.  For each exact spare-row count s it computes
// the maximum weighted expected committed-token benefit, then evaluates the
// row-count-dependent objective once per reachable s.  This avoids the false
// additivity assumption of a per-slot greedy/marginal allocator while staying
// at O(C * B * |depths|) <= O(C * B^2), far below 32,768 relaxations here.
inline AllocationPlan allocate_swarm_rows(const AllocatorConfig& cfg, uint32_t active_mask,
                                          const std::array<SlotOffer, kAllocatorMaxSlots>& offers,
                                          int row_budget = kAllocatorMaxRows) noexcept {
    AllocationPlan out = invalid_allocation_plan(active_mask);
    int budget = row_budget;
    if (budget > cfg.max_verify_rows) budget = cfg.max_verify_rows;
    if (budget > kAllocatorMaxRows) budget = kAllocatorMaxRows;
    const int active = (int)std::popcount(active_mask);
    if (active == 0 || active > kAllocatorMaxSlots || active > budget || budget <= 0) {
        out.status = PlanStatus::ZeroCapacity;
        return out;
    }
    // B1: the Lagrangian coefficient is part of the objective.  Negative, NaN,
    // or infinite values must never be clamped into a plausible-looking plan.
    // EMA/tie controls are validated here too because this pure oracle is the
    // fail-closed boundary used by both tests and production.
    if (!std::isfinite(cfg.lagrangian_lambda) || cfg.lagrangian_lambda < 0.0 ||
        !std::isfinite(cfg.ema_beta) || cfg.ema_beta < 0.0 || cfg.ema_beta > 1.0 ||
        !std::isfinite(cfg.tie_tolerance) || cfg.tie_tolerance < 0.0) return out;

    // B4: validate the verify-cost table for every objective, not only the
    // throughput objective.  V(M) is exported in the plan and a decreasing or
    // non-positive table makes row-count comparisons meaningless.  Equality is
    // valid (a flat marginal-cost plateau); only a strict decrease is hostile.
    for (int m = 1; m <= budget; ++m) {
        if (!std::isfinite(cfg.step_cost_ms[(size_t)m]) || cfg.step_cost_ms[(size_t)m] <= 0.0) {
            return invalid_allocation_plan(active_mask);
        }
        if (m > 1 && cfg.step_cost_ms[(size_t)m] < cfg.step_cost_ms[(size_t)m - 1]) {
            return invalid_allocation_plan(active_mask);
        }
    }

    const std::span<const int> depths = allowed_depths(cfg.depth_profile);
    const int profile_max_k = depths.back();

    std::array<detail::CompactLane, kAllocatorMaxSlots> lanes{};
    int c = 0;
    int drafting_count = 0;
    for (int slot = 0; slot < kAllocatorMaxSlots; ++slot) {
        if ((active_mask & (1u << slot)) == 0) continue;
        const SlotOffer& offer = offers[(size_t)slot];
        // B5: acceptance telemetry is a probability.  A negative, >1, NaN, or
        // infinite hat_alpha is corrupt input; failing closed is required rather
        // than silently clamping it into a high-confidence allocation.
        if (!detail::finite_nonnegative(offer.priority_weight) ||
            !std::isfinite(offer.acceptance) || offer.acceptance < 0.0 || offer.acceptance > 1.0) {
            return invalid_allocation_plan(active_mask);
        }
        detail::CompactLane lane;
        lane.slot = slot;
        lane.drafting = offer.drafting && offer.max_k >= 0;
        lane.weight = offer.priority_weight;
        lane.acceptance = offer.acceptance;
        lane.ceiling = lane.drafting ? (offer.max_k < profile_max_k ? offer.max_k : profile_max_k) : 0;
        lanes[(size_t)c++] = lane;
        if (lane.drafting) ++drafting_count;
    }

    // B2: normalize finite weights before the exact DP.  Raw weights are
    // multiplied by as many as (K+1) expected tokens and summed across 32 lanes;
    // large finite inputs could overflow double and make every objective tie at
    // infinity.  Dividing by the maximum weight preserves ordering.  Lambda and
    // the tie tolerance are scaled into the same normalized units, and exported
    // scalar values are scaled back after the argmax.
    long double weight_unit = 0.0L;
    for (int i = 0; i < c; ++i) {
        weight_unit = std::max(weight_unit, (long double)lanes[(size_t)i].weight);
    }
    if (!(weight_unit > 0.0L)) {
        weight_unit = 1.0L;
    } else {
        for (int i = 0; i < c; ++i) {
            lanes[(size_t)i].weight = (double)((long double)lanes[(size_t)i].weight / weight_unit);
        }
    }
    const long double lambda_scaled_ld = (long double)cfg.lagrangian_lambda / weight_unit;
    const long double tie_scaled_ld = (long double)cfg.tie_tolerance / weight_unit;
    const long double double_max_ld = (long double)std::numeric_limits<double>::max();
    if (!std::isfinite(lambda_scaled_ld) || !std::isfinite(tie_scaled_ld) ||
        lambda_scaled_ld > double_max_ld || tie_scaled_ld > double_max_ld) {
        return invalid_allocation_plan(active_mask);
    }
    const double lambda_scaled = (double)lambda_scaled_ld;
    const double tie_scaled = (double)tie_scaled_ld;

    constexpr double kNegInf = -std::numeric_limits<double>::infinity();
    std::array<std::array<double, kAllocatorMaxRows + 1>, kAllocatorMaxSlots + 1> dp{};
    std::array<std::array<uint8_t, kAllocatorMaxRows + 1>, kAllocatorMaxSlots + 1> choice{};
    const int spare_cap = budget - c;
    // Initialize exactly the reachable table window rather than the full
    // static backing store; parent choices are write-once per reachable state.
    for (int i = 0; i <= c; ++i) {
        std::fill_n(dp[(size_t)i].begin(), spare_cap + 1, kNegInf);
    }
    dp[0][0] = 0.0;

    // Hoist lane/depth gains out of the DP and evaluate only depths that can
    // ever fit this lane and the current spare-row budget.
    std::array<std::array<double, 7>, kAllocatorMaxSlots> lane_gain{};
    std::array<uint8_t, kAllocatorMaxSlots> lane_depth_count{};
    for (int i = 0; i < c; ++i) {
        const detail::CompactLane& lane = lanes[(size_t)i];
        size_t count = 0;
        double power = 1.0;
        double geometric_sum = 1.0;
        int expanded_depth = 0;
        for (size_t di = 0; di < depths.size(); ++di) {
            const int depth = depths[di];
            if ((!lane.drafting && depth != 0) || depth > lane.ceiling || depth > spare_cap) break;
            while (expanded_depth < depth) {
                power *= lane.acceptance;
                geometric_sum += power;
                ++expanded_depth;
            }
            lane_gain[(size_t)i][di] = lane.weight * geometric_sum;
            count = di + 1;
        }
        lane_depth_count[(size_t)i] = (uint8_t)count;
    }

    uint32_t relaxations = 0;
    for (int i = 0; i < c; ++i) {
        const double* cur_row = dp[(size_t)i].data();
        double* next_row = dp[(size_t)i + 1].data();
        const double* gains = lane_gain[(size_t)i].data();
        const size_t depth_count = lane_depth_count[(size_t)i];
        for (int used = 0; used <= spare_cap; ++used) {
            const double cur = cur_row[(size_t)used];
            if (cur == kNegInf) continue;
            for (size_t di = 0; di < depth_count; ++di) {
                const int depth = depths[di];
                ++relaxations;
                if (used + depth > spare_cap) break;  // depths are sorted ascending
                const int nused = used + depth;
                const double cand = cur + gains[di];
                double& old = next_row[(size_t)nused];
                if (cand > old + tie_scaled) {
                    old = cand;
                    choice[(size_t)i + 1][(size_t)nused] = (uint8_t)depth;
                }
            }
        }
    }

    int best_spare = -1;
    int best_rows = 0;
    double best_benefit = 0.0;
    double best_objective = kNegInf;
    for (int spare = 0; spare <= spare_cap; ++spare) {
        const double benefit = dp[(size_t)c][(size_t)spare];
        if (benefit == kNegInf) continue;
        const int rows = c + spare;
        double objective = 0.0;
        if (cfg.objective == AllocatorObjective::WeightedThroughput) {
            objective = benefit / cfg.step_cost_ms[(size_t)rows];
        } else {
            objective = benefit - lambda_scaled * ((double)rows * (double)rows / (2.0 * (double)c));
        }
        const bool better = objective > best_objective + tie_scaled ||
            (std::abs(objective - best_objective) <= tie_scaled &&
             (best_spare < 0 || rows < best_rows));
        if (better) {
            best_objective = objective;
            best_spare = spare;
            best_rows = rows;
            best_benefit = benefit;
        }
    }
    if (best_spare < 0) return invalid_allocation_plan(active_mask);

    std::array<uint8_t, kAllocatorMaxSlots> compact_k{};
    int spare = best_spare;
    for (int i = c; i >= 1; --i) {
        const uint8_t k = choice[(size_t)i][(size_t)spare];
        compact_k[(size_t)i - 1] = k;
        spare -= (int)k;
    }
    if (spare != 0) return invalid_allocation_plan(active_mask);

    const long double exported_benefit = best_benefit * weight_unit;
    const long double exported_objective = best_objective * weight_unit;
    const long double double_max = (long double)std::numeric_limits<double>::max();
    if (!std::isfinite(exported_benefit) || !std::isfinite(exported_objective) ||
        std::abs(exported_benefit) > double_max || std::abs(exported_objective) > double_max) {
        return invalid_allocation_plan(active_mask);
    }

    out.valid = true;
    out.active_slots = (uint8_t)c;
    out.drafting_slots = (uint8_t)drafting_count;
    out.weighted_expected_tokens = (double)exported_benefit;
    out.objective_value = (double)exported_objective;
    out.step_cost_ms = cfg.step_cost_ms[(size_t)best_rows];
    out.dp_relaxations = relaxations;

    int row = 0;
    for (int i = 0; i < c; ++i) {
        const detail::CompactLane& lane = lanes[(size_t)i];
        const int k = lane.drafting ? (int)compact_k[(size_t)i] : 0;
        const int slot = lane.slot;
        out.k_plan[(size_t)slot] = lane.drafting ? (int8_t)k : (int8_t)-1;
        out.row_base[(size_t)slot] = (uint8_t)row;
        out.row_count[(size_t)slot] = (uint8_t)(1 + k);
        row += 1 + k;
    }
    if (row != best_rows || row > budget || row > kAllocatorMaxRows) return invalid_allocation_plan(active_mask);
    out.rows = (uint8_t)row;
    out.status = PlanStatus::Ok;
    return out;
}

// Stateful production control-plane wrapper.  The pure DP above remains a
// referentially transparent oracle; this class only owns EMA acceptance,
// one-round zero-acceptance backoff, slot activation, and round numbering.
class SwarmRowAllocator {
public:
    struct SlotState {
        bool active = false;
        bool drafting = false;
        double priority_weight = 1.0;
        double acceptance_ema = 0.5;
        int max_k = kQwen4MaxDraftK;
        int backoff_rounds = 0;
    };

    explicit SwarmRowAllocator(AllocatorConfig cfg = {}) : cfg_(cfg) {}

    void configure_slot(int slot, bool drafting, double weight, int max_k, double initial_acceptance) noexcept {
        if (slot < 0 || slot >= kAllocatorMaxSlots) return;
        SlotState& s = slots_[(size_t)slot];
        if (!detail::finite_nonnegative(weight) || !std::isfinite(initial_acceptance) ||
            initial_acceptance < 0.0 || initial_acceptance > 1.0) return;
        s.drafting = drafting;
        s.priority_weight = weight;
        s.max_k = max_k;
        s.acceptance_ema = initial_acceptance;
        s.backoff_rounds = 0;
    }

    void set_active(int slot, bool active) noexcept {
        if (slot < 0 || slot >= kAllocatorMaxSlots) return;
        slots_[(size_t)slot].active = active;
    }

    void release_slot(int slot) noexcept {
        if (slot < 0 || slot >= kAllocatorMaxSlots) return;
        slots_[(size_t)slot].active = false;
    }

    const SlotState& slot_state(int slot) const noexcept { return slots_[(size_t)slot]; }

    void set_acceptance_ema(int slot, double alpha) noexcept {
        if (slot < 0 || slot >= kAllocatorMaxSlots || !std::isfinite(alpha) || alpha < 0.0 || alpha > 1.0) return;
        slots_[(size_t)slot].acceptance_ema = alpha;
    }

    // accepted_drafts is the number of accepted speculative rows, not the total
    // committed tokens (the bonus/anchor token is excluded).  A zero-acceptance
    // speculative round caps this slot at K<=2 for exactly its next active round.
    void record_acceptance(int slot, int proposed_drafts, int accepted_drafts) noexcept {
        if (slot < 0 || slot >= kAllocatorMaxSlots || proposed_drafts <= 0) return;
        if (accepted_drafts < 0) accepted_drafts = 0;
        if (accepted_drafts > proposed_drafts) accepted_drafts = proposed_drafts;
        SlotState& s = slots_[(size_t)slot];
        if (!std::isfinite(cfg_.ema_beta) || cfg_.ema_beta < 0.0 || cfg_.ema_beta > 1.0) return;
        const double sample = (double)accepted_drafts / (double)proposed_drafts;
        s.acceptance_ema = cfg_.ema_beta * s.acceptance_ema + (1.0 - cfg_.ema_beta) * sample;
        if (accepted_drafts == 0) s.backoff_rounds = 1;
    }

    AllocationPlan plan(int row_budget = kAllocatorMaxRows) noexcept {
        uint32_t mask = 0;
        std::array<SlotOffer, kAllocatorMaxSlots> offers{};
        for (int slot = 0; slot < kAllocatorMaxSlots; ++slot) {
            SlotState& s = slots_[(size_t)slot];
            if (!s.active) continue;
            mask |= 1u << slot;
            SlotOffer offer;
            offer.drafting = s.drafting;
            offer.priority_weight = s.priority_weight;
            offer.acceptance = s.acceptance_ema;
            offer.max_k = s.max_k;
            if (s.backoff_rounds > 0) {
                offer.max_k = offer.max_k < 2 ? offer.max_k : 2;
                --s.backoff_rounds;  // consumed only by an actually planned active round
            }
            offers[(size_t)slot] = offer;
        }
        AllocationPlan out = allocate_swarm_rows(cfg_, mask, offers, row_budget);
        out.round_id = round_id_++;
        return out;
    }

private:
    AllocatorConfig cfg_;
    std::array<SlotState, kAllocatorMaxSlots> slots_{};
    uint64_t round_id_ = 0;
};

}  // namespace xe2
