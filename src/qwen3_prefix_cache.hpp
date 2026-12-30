// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Tier-2 prefix cache of the Qwen3.5/3.8 dense multi-slot server: host-RAM copies of a slot's state right after a
// system text, so requests that share it prefill it once for all slots.
//
// The recurrent GDN state cannot be cut back to an earlier token. A copy therefore belongs to exactly its token
// sequence and serves only prompts that extend all of it. The state is taken where the system text ends, because the
// text behind it differs between requests. Conversations continue through the scheduler's live slots instead.
#include "dense_scheduler_prefix_glue.hpp"
#include "qwen3_gdn_snapshot.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <list>
#include <mutex>
#include <vector>

namespace xe2 {

template <class Engine>
class Qwen3SlotPrefixCache final : public DensePrefixTier2 {
public:
    static constexpr int kMinTokens = 64;   // shorter texts prefill faster than they copy

    Qwen3SlotPrefixCache(Engine& engine, size_t budget_bytes) : engine_(engine), budget_(budget_bytes) {}

    bool wants_system_prefix(int n_tokens) const override {
        return n_tokens >= kMinTokens && entry_bytes(n_tokens) <= budget_;
    }

    int restore(int slot, const std::vector<int32_t>& prompt, double* restore_ms = nullptr) override {
        const auto t0 = Clock::now();
        std::lock_guard<std::mutex> lk(mu_);
        auto best = lru_.end();
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            const auto& t = it->tokens;
            if (t.size() >= prompt.size() || (best != lru_.end() && t.size() <= best->tokens.size())) continue;
            if (std::equal(t.begin(), t.end(), prompt.begin())) best = it;
        }
        if (best == lru_.end()) return 0;
        try {
            engine_.restore_slot_prefix(slot, best->snap);
        } catch (...) {
            // Drop the copy and prefill the whole prompt from a clean slot.
            bytes_ -= entry_bytes((int)best->tokens.size());
            lru_.erase(best);
            engine_.reset_slot(slot);
            return 0;
        }
        lru_.splice(lru_.begin(), lru_, best);
        if (restore_ms) *restore_ms = ms_since(t0);
        return (int)best->tokens.size();
    }

    // Finished conversations are not stored, see above.
    int64_t capture(int, int, const std::vector<int32_t>&, double* = nullptr) override { return -1; }

    int64_t capture_system_prefix(int slot, const std::vector<int32_t>& tokens) override {
        if (!wants_system_prefix((int)tokens.size())) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : lru_) if (e.tokens == tokens) return -1;   // another slot was faster
        const size_t need = entry_bytes((int)tokens.size());
        while (bytes_ + need > budget_) {
            bytes_ -= entry_bytes((int)lru_.back().tokens.size());
            lru_.pop_back();
        }
        Entry e;
        e.tokens = tokens;
        engine_.capture_slot_prefix(slot, (int)tokens.size(), e.snap);
        lru_.push_front(std::move(e));
        bytes_ += need;
        return (int64_t)need;
    }

    size_t entries() const override { std::lock_guard<std::mutex> lk(mu_); return lru_.size(); }
    size_t bytes() const override { std::lock_guard<std::mutex> lk(mu_); return bytes_; }
    size_t budget_bytes() const { return budget_; }

private:
    using Clock = std::chrono::steady_clock;
    static double ms_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    size_t entry_bytes(int n_tokens) const {
        return engine_.slot_prefix_bytes(n_tokens) + (size_t)n_tokens * sizeof(int32_t);
    }

    struct Entry {
        std::vector<int32_t> tokens;
        Qwen3SlotPrefix snap;
    };

    Engine& engine_;
    const size_t budget_;
    size_t bytes_ = 0;
    std::list<Entry> lru_;      // front = most recent
    mutable std::mutex mu_;     // the worker owns the engine; metrics read bytes() from other threads
};

} // namespace xe2
