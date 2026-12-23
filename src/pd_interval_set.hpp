// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Compact half-open byte interval set used by the P4DX receiver to prove exact
// chunk coverage without allocating one bitmap byte per transferred byte.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace xe2 {

class PdByteIntervalSet {
public:
    explicit PdByteIntervalSet(uint32_t total_bytes = 0) noexcept : total_bytes_(total_bytes) {}

    void reset(uint32_t total_bytes) {
        total_bytes_ = total_bytes;
        covered_bytes_ = 0;
        intervals_.clear();
    }

    bool insert(uint32_t begin, uint32_t end) {
        if (end <= begin || end > total_bytes_) return false;
        const auto first = std::lower_bound(intervals_.begin(), intervals_.end(), begin,
                                            [](const std::pair<uint32_t, uint32_t>& iv, uint32_t v) {
                                                return iv.first < v;
                                            });
        size_t idx = static_cast<size_t>(first - intervals_.begin());
        if (idx < intervals_.size() && intervals_[idx].first < end) return false;
        if (idx > 0 && intervals_[idx - 1].second > begin) return false;

        uint32_t merged_begin = begin;
        uint32_t merged_end = end;
        if (idx > 0 && intervals_[idx - 1].second == begin) {
            --idx;
            merged_begin = intervals_[idx].first;
        } else {
            intervals_.insert(intervals_.begin() + static_cast<ptrdiff_t>(idx), {begin, end});
        }
        const size_t next = idx + 1;
        while (next < intervals_.size() && intervals_[next].first <= merged_end) {
            merged_end = std::max(merged_end, intervals_[next].second);
            intervals_.erase(intervals_.begin() + static_cast<ptrdiff_t>(next));
        }
        intervals_[idx].first = merged_begin;
        intervals_[idx].second = merged_end;
        covered_bytes_ += (uint64_t)end - begin;
        return true;
    }

    bool complete() const noexcept {
        return total_bytes_ > 0 && covered_bytes_ == total_bytes_ && intervals_.size() == 1 &&
               intervals_.front().first == 0 && intervals_.front().second == total_bytes_;
    }

    uint64_t covered_bytes() const noexcept { return covered_bytes_; }
    size_t interval_count() const noexcept { return intervals_.size(); }
    uint32_t total_bytes() const noexcept { return total_bytes_; }

private:
    uint32_t total_bytes_ = 0;
    uint64_t covered_bytes_ = 0;
    std::vector<std::pair<uint32_t, uint32_t>> intervals_; // begin -> end, sorted, non-overlapping, non-adjacent
};

} // namespace xe2
