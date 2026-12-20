// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>

namespace xe2 {

// Detects degenerate repetition loops in a generated token stream: when the last
// kRepeats blocks of the same length p (kMinPeriod..kMaxPeriod tokens) are identical,
// the stream is looping. A job that trips the guard ends early with
// finish_reason "repetition" instead of emitting a minutes-long cycle.
//
// Only primitive blocks are counted (see block_primitive): single-token runs
// (separator lines, padding) never trip, and each cycle is reported at its minimal
// period. The window bounds the memory: p * kRepeats <= window_ tokens are kept.
class RepetitionGuard {
public:
    static constexpr int kMinPeriod = 2;
    static constexpr int kMaxPeriod = 8;
    static constexpr int kRepeats = 8;

    explicit RepetitionGuard(int window = 64) : window_(window >= kMinPeriod * kRepeats ? window : kMinPeriod * kRepeats) {}

    // Feed the next generated token. Returns true when the stream just completed
    // kRepeats identical blocks of some period p in [kMinPeriod, kMaxPeriod].
    // Only primitive blocks count: a block that is itself a repetition of a shorter
    // period is already covered by that smaller period, and period-1 runs (separator
    // lines, padding) never trip at all.
    bool observe(int token) {
        ring_.push_back(token);
        if (static_cast<int>(ring_.size()) > window_) ring_.pop_front();
        const int n = static_cast<int>(ring_.size());
        for (int p = kMinPeriod; p <= kMaxPeriod; ++p) {
            const int need = p * kRepeats;
            if (n < need) continue;
            const int base = n - need;
            if (!block_primitive(p)) continue;
            bool same = true;
            for (int b = 1; b < kRepeats && same; ++b) {
                for (int j = 0; j < p; ++j) {
                    if (ring_[static_cast<size_t>(base + j)] != ring_[static_cast<size_t>(base + b * p + j)]) {
                        same = false;
                        break;
                    }
                }
            }
            if (same) return true;
        }
        return false;
    }

    size_t size() const { return ring_.size(); }

private:
    // True when the most recent p tokens are not a repetition of a proper divisor
    // period (block period 1 included), i.e. the block is primitive.
    bool block_primitive(int p) const {
        const int base = static_cast<int>(ring_.size()) - p;
        for (int d = 1; d < p; ++d) {
            if (p % d != 0) continue;
            bool rep = true;
            for (int j = 0; j < p && rep; ++j) {
                if (ring_[static_cast<size_t>(base + j)] != ring_[static_cast<size_t>(base + j % d)]) rep = false;
            }
            if (rep) return false;
        }
        return true;
    }

    int window_;
    std::deque<int> ring_;
};

} // namespace xe2
