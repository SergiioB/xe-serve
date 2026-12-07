// CPU-only regression for the budget selector used by Q4PrefixCache's constructor.
// Compile from outside the source tree with an absolute path to this file:
//   g++ -std=c++20 -O2 -Wall -Wextra -pthread /path/to/tests/test_prefix_cache_budget_cpu.cpp -o /tmp/test_prefix_cache_budget_cpu
//   /tmp/test_prefix_cache_budget_cpu
#include "../src/qwen4_prefix_cache.hpp"

#include <cassert>

int main() {
    using xe2::Q4PrefixCache;
    constexpr size_t MiB = 1ULL << 20;
    constexpr size_t GiB = 1ULL << 30;

    // Auto remains capped at 4096 MiB; explicit requests can exceed that cap.
    assert(Q4PrefixCache::select_budget_bytes(128 * GiB) == 4096 * MiB);
    assert(Q4PrefixCache::select_budget_bytes(128 * GiB, 8192) == 8192 * MiB);
    assert(Q4PrefixCache::select_budget_bytes(128 * GiB, 1024) == 1024 * MiB);
    assert(Q4PrefixCache::select_budget_bytes(128 * GiB, 32768) == 32 * GiB);
    assert(Q4PrefixCache::select_budget_bytes(128 * GiB, 65536) == 32 * GiB);
    assert(Q4PrefixCache::select_budget_bytes(128 * GiB, INT64_MAX) == 32 * GiB);

    // Preserve the low-RAM gate and the exact 25% ceiling, including fractional MiB.
    assert(Q4PrefixCache::select_budget_bytes(8 * GiB) == 2 * GiB);
    assert(Q4PrefixCache::select_budget_bytes(8 * GiB, 8192) == 2 * GiB);
    assert(Q4PrefixCache::select_budget_bytes(8 * GiB + 1024, 8192) == 2 * GiB + 256);
    assert(Q4PrefixCache::select_budget_bytes(8 * GiB - 1) == 0);
    assert(Q4PrefixCache::select_budget_bytes(8 * GiB - 1, 8192) == 0);
    assert(Q4PrefixCache::select_budget_bytes(0, 8192) == 0);
    assert(Q4PrefixCache::select_budget_bytes(128 * GiB, 0) == 0);

    // These constructor paths must remain independent of the machine's available RAM.
    Q4PrefixCache disabled_auto(false), disabled_explicit(false, 8192), zero(true, 0);
    assert(!disabled_auto.enabled() && disabled_auto.max_bytes() == 0);
    assert(!disabled_explicit.enabled() && disabled_explicit.max_bytes() == 0);
    assert(zero.enabled() && zero.max_bytes() == 0); // Tier-1 stays enabled with zero Tier-2 budget.
    return 0;
}
