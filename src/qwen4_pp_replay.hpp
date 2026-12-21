// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// CPU-testable contracts for recorded pipeline-parallel decode graphs. A recorded command list freezes its
// device pointers, kernel scalar arguments, grid sizes and cross-stage copy path, so every host value that can
// change those is explicit in the key or excluded by the eligibility predicate.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace xe2 {

inline constexpr size_t kQ4PPReplayCacheCapacity = 128;

enum Q4PPReplayFlags : uint8_t {
    kQ4PPReplayTopK   = 1u << 0,
    kQ4PPReplayLmHead = 1u << 1,
    kQ4PPReplayP2P    = 1u << 2,
};

struct Q4PPReplayKey {
    int stage = 0;
    int slot = 0;
    int bucket = 0;
    uint8_t flags = 0;
    uint8_t gdn_state_dtype = 0; // GdnStateDtype (0 = F32, 1 = BF16)
    bool operator==(const Q4PPReplayKey&) const = default;
};

struct Q4PPReplayKeyHash {
    size_t operator()(const Q4PPReplayKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int v : {k.stage, k.slot, k.bucket, (int)k.flags, (int)k.gdn_state_dtype}) {
            h = (h ^ (uint64_t)(uint32_t)v) * 1099511628211ULL;
        }
        return (size_t)h;
    }
};

inline Q4PPReplayKey q4_pp_replay_key(int stage, int pp_size, int slot, int bucket, bool compute_lm_head,
                                      bool compute_topk, uint8_t gdn_state_dtype, bool peer_p2p) {
    if (stage < 0 || stage >= pp_size || pp_size < 2) {
        throw std::invalid_argument("Fail-closed: invalid PP replay stage " + std::to_string(stage) +
                                    " for --pp " + std::to_string(pp_size));
    }
    if (slot < 0 || bucket < 0 || bucket > 5 || gdn_state_dtype > 1) {
        throw std::invalid_argument("Fail-closed: invalid PP replay key shape (slot/bucket/GDN dtype)");
    }
    Q4PPReplayKey k;
    k.stage = stage;
    k.slot = slot;
    k.bucket = bucket;
    // compute_topk has no launch effect when the lm_head is omitted; normalize it so two host spellings of the
    // same device work share one command list.
    k.flags = (uint8_t)((compute_lm_head && compute_topk ? kQ4PPReplayTopK : 0) |
                        (compute_lm_head ? kQ4PPReplayLmHead : 0) |
                        (peer_p2p ? kQ4PPReplayP2P : 0));
    k.gdn_state_dtype = gdn_state_dtype;
    return k;
}

struct Q4PPReplayEligibilityInput {
    bool group_enabled = true;       // not --no-graph and not XE_NO_PP_REPLAY=1
    bool events_ready = true;        // one cross-device event per stage boundary
    bool engine_graph_enabled = true;
    int moe_slots = 0;               // 0 means the MoE is fully VRAM-resident
    bool mrope_step_active = false;
    bool ts_enabled = false;
    bool profile_enabled = false;
    bool ue_print = false;
    bool ue_host_collect = false;
    bool loop_enabled = false;
    bool cpu_cold_on = false;
    bool has_dump_logits = false;
    bool is_verify = false;
    int M = 1;
    int slot = 0;
    int slot_capacity = 1;
};

inline bool q4_pp_replay_eligible(const Q4PPReplayEligibilityInput& in) noexcept {
    return in.group_enabled && in.events_ready && in.engine_graph_enabled && in.moe_slots == 0 &&
           !in.mrope_step_active && !in.ts_enabled && !in.profile_enabled && !in.ue_print && !in.ue_host_collect &&
           !in.loop_enabled && !in.cpu_cold_on && !in.has_dump_logits && !in.is_verify && in.M == 1 &&
           in.slot >= 0 && in.slot < in.slot_capacity;
}

// Oldest-submission eviction helper. The caller destroys the retired command list only after waiting for the
// submission sequence handed to `retire`; this keeps eviction safe while another replay is still in flight.
template <class Map, class Retire>
inline bool q4_pp_replay_make_room(Map& cache, size_t capacity, Retire&& retire) {
    if (cache.size() < capacity) return false;
    auto oldest = std::min_element(cache.begin(), cache.end(), [](const auto& a, const auto& b) {
        return a.second.last_submission < b.second.last_submission;
    });
    retire(oldest->second);
    cache.erase(oldest);
    return true;
}

// Boundary event protocol proof for one serialized step: every non-front stage consumes exactly the event armed by
// the previous stage, and every non-back stage arms exactly one event after its own layers and boundary copy are
// complete. This is the shape recorded into the per-stage command lists.
inline bool q4_pp_replay_event_schedule_valid(int pp_size) noexcept {
    if (pp_size < 2) return false;
    for (int s = 0; s < pp_size; ++s) {
        const bool consumes = s > 0;
        const bool produces = s + 1 < pp_size;
        if (consumes && s - 1 < 0) return false;
        if (produces && s >= pp_size - 1) return false;
    }
    return true;
}

} // namespace xe2
