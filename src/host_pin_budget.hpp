// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstdlib>
#include "host_util.hpp"
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace xe2 {

// Process-wide budget for page-locked host memory. The initial MemAvailable reading caps lifetime pinned
// bytes, and large allocations also check the current reading.
class HostPinBudget {
public:
    static constexpr uint64_t headroom = 4ULL << 30;

    explicit HostPinBudget(uint64_t available) : initial_available_(available) {}

    static HostPinBudget& process() {
        static HostPinBudget budget(mem_available_bytes());
        return budget;
    }

    bool try_acquire(uint64_t bytes, uint64_t available = 0) {
        if (bytes == 0) return true;
        std::lock_guard<std::mutex> lk(mu_);
        bool allowed = true;
        if (initial_available_ != 0) {
            const uint64_t total_limit = initial_available_ > headroom ? initial_available_ - headroom : 0;
            allowed = used_ <= total_limit && bytes <= total_limit - used_;
        }
        if (allowed && available != 0) {
            const uint64_t current_limit = available > headroom ? available - headroom : 0;
            allowed = bytes <= current_limit;
        }
        if (!allowed) {
            std::fprintf(stderr,
                         "[L0] warning: pinned host allocation of %.2f MiB refused by the 4 GiB-headroom budget "
                         "(used=%.2f MiB, initial-available=%.2f MiB, current-available=%.2f MiB)\n",
                         bytes / 1048576.0, used_ / 1048576.0, initial_available_ / 1048576.0,
                         available / 1048576.0);
            return false;
        }
        used_ += bytes;
        return true;
    }

    void release(uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        used_ = bytes <= used_ ? used_ - bytes : 0;
    }

    uint64_t used() const {
        std::lock_guard<std::mutex> lk(mu_);
        return used_;
    }

    uint64_t remaining() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (initial_available_ == 0 || initial_available_ <= headroom) return 0;
        const uint64_t total_limit = initial_available_ - headroom;
        return used_ < total_limit ? total_limit - used_ : 0;
    }

private:
    const uint64_t initial_available_;
    uint64_t used_ = 0;
    mutable std::mutex mu_;
};

} // namespace xe2
