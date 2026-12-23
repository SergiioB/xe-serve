// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace xe2 {

// The caller holds the slot-pool mutex. Only inspect idle or not-yet-admitted slots here:
// workers update their active lineage while running outside the mutex.
template<class Cache>
struct NemoChonkSlot {
    using List = std::vector<std::unique_ptr<NemoChonkSlot>>;
    NemoChonkSlot(bool on, uint64_t bytes) : cache(on, bytes) {}
    Cache cache;
    bool busy = false;
    bool awaiting_admission = false; // reserved, no KV or live prefix in use
    bool may_hold_pages = false; // failed prefill and cache-off requests still map KV pages
    uint64_t last_used = 0;

    // Reserve the slot before waiting for the engine. A writer may need the
    // old KV before this slot gets even its first admission attempt.
    void reserve() { busy = awaiting_admission = true; }

    template<class Pipeline>
    bool try_map(Pipeline& pipe, int slot, int tokens) {
        // TP can grow one rank before the other refuses or throws. Even a
        // cancelled waiter must leave those pages eligible for reclamation.
        if (pipe.tp2()) may_hold_pages = true;
        return pipe.slot_memory_fits(slot, tokens);
    }

    void finish(uint64_t& clock, bool admitted) {
        busy = awaiting_admission = false;
        // Admission can end before any pages are mapped. Preserve the previous
        // occupant's recency and page ownership when the waiter leaves early.
        if (!admitted) return;
        may_hold_pages = true;
        last_used = ++clock;
    }

    // Prefer a continuation; a short shared beginning does not justify losing a
    // longer conversation. Otherwise take the slot unused for longest.
    static int pick(const List& slots, const std::vector<int>& key) {
        int best = -1, oldest = -1;
        long long best_gain = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& s = *slots[i];
            if (s.busy) continue;
            const long long gain = 2LL * s.cache.reusable_len(key) - s.cache.held_tokens();
            if (gain > best_gain) {
                best = (int)i;
                best_gain = gain;
            }
            if (oldest < 0 || s.last_used < slots[(std::size_t)oldest]->last_used) oldest = (int)i;
        }
        return best >= 0 ? best : oldest;
    }

    // Caller also holds the engine. Reclaim cancelled and cache-off requests first,
    // then evict the oldest unused conversation. A blocked admission can still hold old pages.
    template<class Pipeline>
    static bool reclaim(const List& slots, Pipeline& pipe) {
        int oldest = -1;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& s = *slots[i];
            if ((s.busy && !s.awaiting_admission) || !s.may_hold_pages) continue;
            if (s.cache.held_tokens() == 0) {
                oldest = (int)i;
                break;
            }
            if (oldest < 0 || s.last_used < slots[(std::size_t)oldest]->last_used) oldest = (int)i;
        }
        if (oldest < 0) return false;
        auto& victim = *slots[(std::size_t)oldest];
        victim.cache.invalidate_all();
        pipe.release_slot_memory(oldest);
        victim.may_hold_pages = false;
        return true;
    }
};

} // namespace xe2
