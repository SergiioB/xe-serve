// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace xe2 {

// Detects degenerate repetition loops in a generated token stream with zero heap
// allocations on the hot path (fixed inline ring buffer and hash table).
//
// Two complementary detectors run in O(1) amortized time per token:
//   1. Short-period exact detector: p in [kMinPeriod, kMaxPeriod] (2..8) repeated
//      kRepeats (8) consecutive times within the logical short window (`window_`).
//   2. Long-period rolling n-gram detector: p in [kLongMinPeriod, kLongMaxPeriod]
//      (9..256) anchored by an 8-gram hash chain and verified token-for-token
//      (zero hash-collision false positives, zero false negatives within p <= 256).
//      Uses kMidRepeats (4) for p in [9, 32] and kLongRepeats (3) for p in [33, 256].
//      Alternating multi-token blocks A->B->A->B... are caught at period p = |A|+|B|.
//
// Only primitive blocks are counted (see block_primitive): single-token runs
// (separator lines, padding) never trip at any period, and each cycle is reported
// at its minimal period.
class RepetitionGuard {
public:
    static constexpr int kMinPeriod = 2;
    static constexpr int kMaxPeriod = 8;
    static constexpr int kRepeats = 8;

    static constexpr int kLongMinPeriod = 9;
    static constexpr int kLongMaxPeriod = 256;
    static constexpr int kMidPeriodCap = 32;
    static constexpr int kMidRepeats = 4;
    static constexpr int kLongRepeats = 3;

    static constexpr int kAnchorGram = 8;
    static constexpr int kMaxRing = 1024;
    static constexpr int kHashBuckets = 512;

    static_assert((kMaxRing & (kMaxRing - 1)) == 0, "kMaxRing must be a power of 2");
    static_assert((kHashBuckets & (kHashBuckets - 1)) == 0, "kHashBuckets must be a power of 2");
    static_assert(kLongMaxPeriod * kLongRepeats <= kMaxRing, "long period repeats must fit ring");
    static_assert(kMidPeriodCap * kMidRepeats <= kMaxRing, "mid period repeats must fit ring");
    static_assert(kMaxPeriod * kRepeats <= kMaxRing, "short period repeats must fit ring");
    static_assert(kAnchorGram < kLongMinPeriod, "anchor n-gram must be shorter than long periods");

    enum class Reason : uint8_t { None, ShortPeriod, LongPeriod };

    struct Match {
        Reason reason = Reason::None;
        int period = 0;
        int repeats = 0;
    };

    static constexpr int required_repeats(int p) noexcept {
        if (p <= kMaxPeriod) return kRepeats;
        if (p <= kMidPeriodCap) return kMidRepeats;
        return kLongRepeats;
    }

    explicit RepetitionGuard(int window = 64) noexcept {
        const int min_w = kMinPeriod * kRepeats;
        window_ = std::clamp(window, min_w, kMaxRing);
    }

    // Clears all state without allocating.
    void reset() noexcept {
        bucket_head_.fill(0);
        seq_ = 0;
        count_ = 0;
        run_len_ = 0;
        last_token_ = 0;
        last_match_ = {};
    }

    // Feed the next generated token. Returns true when the stream just completed
    // a degenerate periodic cycle (short exact or long rolling n-gram).
    bool observe(int token) noexcept {
        if (count_ == 0 || token != last_token_) {
            last_token_ = token;
            run_len_ = 1;
        } else if (run_len_ < kMaxRing) {
            ++run_len_;
        }

        const uint64_t seq = ++seq_;
        const size_t slot = static_cast<size_t>(seq & kRingMask);
        ring_[slot] = token;
        if (count_ < kMaxRing) ++count_;

        // Always update the anchor hash ring once kAnchorGram tokens are buffered,
        // even when skipping the chain walk during a single-token separator run.
        uint32_t gram_hash = 0;
        uint64_t prev_cand = 0;
        const bool have_gram = count_ >= static_cast<size_t>(kAnchorGram);
        if (have_gram) {
            gram_hash = compute_gram8_hash();
            hash_ring_[slot] = gram_hash;
            const size_t bucket = static_cast<size_t>(gram_hash & kBucketMask);
            prev_cand = bucket_head_[bucket];
            prev_step_[slot] = prev_cand;
            bucket_head_[bucket] = seq;
        } else {
            prev_step_[slot] = 0;
        }

        // 1. Short-period exact detector: p in [2, 8], kRepeats = 8, bounded by window_.
        const size_t short_n = std::min(count_, static_cast<size_t>(window_));
        for (int p = kMinPeriod; p <= kMaxPeriod; ++p) {
            if (p <= run_len_) continue;
            const size_t need = static_cast<size_t>(p) * static_cast<size_t>(kRepeats);
            if (short_n < need) continue;
            if (!repeats_exact(p, kRepeats)) continue;
            if (!block_primitive(p)) continue;
            last_match_ = {Reason::ShortPeriod, p, kRepeats};
            return true;
        }

        // 2. Long-period rolling 8-gram detector: p in [9, 256].
        // Skip the walk while inside a single-token run longer than kLongMaxPeriod.
        if (!have_gram || run_len_ >= kLongMaxPeriod) return false;

        uint64_t cand = prev_cand;
        while (cand != 0 && cand < seq && (seq - cand) <= static_cast<uint64_t>(kLongMaxPeriod)) {
            const int p = static_cast<int>(seq - cand);
            const uint64_t next = prev_step_[static_cast<size_t>(cand & kRingMask)];
            if (p >= kLongMinPeriod && p > run_len_) {
                const int reps = required_repeats(p);
                const size_t need = static_cast<size_t>(p) * static_cast<size_t>(reps);
                if (count_ >= need) {
                    bool hash_ok = true;
                    for (int b = 1; b < reps; ++b) {
                        if (hash_at_ago(b * p) != gram_hash) {
                            hash_ok = false;
                            break;
                        }
                    }
                    if (hash_ok && repeats_exact(p, reps) && block_primitive(p)) {
                        last_match_ = {Reason::LongPeriod, p, reps};
                        return true;
                    }
                }
            }
            if (next >= cand) break;
            cand = next;
        }
        return false;
    }

    // Logical short-window fill (bounded by the configured window_).
    size_t size() const noexcept { return std::min(count_, static_cast<size_t>(window_)); }
    // Total buffered history available to the long-period detector (<= kMaxRing).
    size_t history_size() const noexcept { return count_; }
    int window() const noexcept { return window_; }
    Match last_match() const noexcept { return last_match_; }

private:
    static constexpr uint64_t kRingMask = static_cast<uint64_t>(kMaxRing - 1);
    static constexpr uint32_t kBucketMask = static_cast<uint32_t>(kHashBuckets - 1);

    int token_at_ago(int ago) const noexcept {
        return ring_[static_cast<size_t>((seq_ - static_cast<uint64_t>(ago)) & kRingMask)];
    }

    uint32_t hash_at_ago(int ago) const noexcept {
        return hash_ring_[static_cast<size_t>((seq_ - static_cast<uint64_t>(ago)) & kRingMask)];
    }

    static uint64_t mix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    uint32_t compute_gram8_hash() const noexcept {
        uint64_t h = 0x243f6a8885a308d3ULL;
        for (int i = kAnchorGram - 1; i >= 0; --i) {
            const uint64_t t = static_cast<uint32_t>(token_at_ago(i));
            h = mix64(h ^ t);
        }
        return static_cast<uint32_t>(h ^ (h >> 32));
    }

    // True when the last `reps` blocks of length `p` are token-for-token identical.
    bool repeats_exact(int p, int reps) const noexcept {
        for (int b = 1; b < reps; ++b) {
            const int offset = b * p;
            for (int ago = 0; ago < p; ++ago) {
                if (token_at_ago(ago) != token_at_ago(offset + ago)) return false;
            }
        }
        return true;
    }

    // True when the most recent `p` tokens are not a repetition of a proper divisor
    // period (block period 1 included), i.e. the block is primitive.
    bool block_primitive(int p) const noexcept {
        if (run_len_ >= p) return false;
        const int base_ago = p - 1;
        for (int d = 2; d * 2 <= p; ++d) {
            if (p % d != 0) continue;
            bool rep = true;
            for (int j = 0; j < p && rep; ++j) {
                if (token_at_ago(base_ago - j) != token_at_ago(base_ago - (j % d))) rep = false;
            }
            if (rep) return false;
        }
        return true;
    }

    int window_ = 64;
    uint64_t seq_ = 0;
    size_t count_ = 0;
    int run_len_ = 0;
    int last_token_ = 0;
    Match last_match_{};
    std::array<int, kMaxRing> ring_{};
    std::array<uint32_t, kMaxRing> hash_ring_{};
    std::array<uint64_t, kMaxRing> prev_step_{};
    std::array<uint64_t, kHashBuckets> bucket_head_{};
};

} // namespace xe2
