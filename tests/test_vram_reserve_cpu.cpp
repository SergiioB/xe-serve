// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only validation for the configurable VRAM reserve parser.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_vram_reserve_cpu.cpp -o /tmp/test_vram_reserve_cpu
//   /tmp/test_vram_reserve_cpu
#include "vram_reserve.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const std::string& name) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else {
        std::printf("[FAIL] %s\n", name.c_str());
        ++failures;
    }
}

bool throws_invalid(const std::string& text) {
    try {
        (void)xe2::parse_vram_reserve_mb(text, "--vram-reserve-mb");
        return false;
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find("128..16384") != std::string::npos;
    }
}

} // namespace

int main() {
    check(xe2::parse_vram_reserve_mb("128", "--vram-reserve-mb") == 128, "minimum reserve 128 MiB is accepted");
    check(xe2::parse_vram_reserve_mb("1024", "--vram-reserve-mb") == 1024, "default reserve 1024 MiB is accepted");
    check(xe2::parse_vram_reserve_mb("16384", "XE_VRAM_RESERVE_MB") == 16384, "maximum reserve 16384 MiB is accepted");
    check(throws_invalid("127"), "reserve below 128 MiB is rejected");
    check(throws_invalid("16385"), "reserve above 16384 MiB is rejected");
    check(throws_invalid(""), "empty reserve is rejected");
    check(throws_invalid("abc"), "non-numeric reserve is rejected");
    check(throws_invalid("12x"), "trailing junk is rejected");
    check(throws_invalid("-1"), "negative reserve is rejected");
    check(throws_invalid("9999999999999999999999999999991024"), "huge reserve cannot overflow into a valid value");
    xe2::set_vram_reserve_bytes(256ULL << 20);
    check(xe2::vram_reserve_bytes() == (256ULL << 20), "runtime reserve setter is observed by consumers");
    check(xe2::vram_reserve_kv_pool_bytes(12ULL << 30) == (256ULL << 20), "explicit reserve is exact on a small card");
    xe2::set_vram_reserve_bytes(1024ULL << 20, false);
    check(xe2::vram_reserve_kv_pool_bytes(12ULL << 30) == (512ULL << 20), "default small-card KV pool keeps the legacy 512 MiB allowance");
    check(xe2::vram_reserve_kv_pool_bytes(24ULL << 30) == (1024ULL << 20), "default large-card KV pool keeps 1024 MiB");

    // Allocatable budget helper
    check(xe2::vram_allocatable_bytes(32ULL << 30, 1ULL << 30) == (31ULL << 30), "allocatable subtracts reserve from total");
    check(xe2::vram_allocatable_bytes(512ULL << 20, 1ULL << 30) == 0ULL, "allocatable clamps to zero when reserve exceeds total");

    // Intel compute-runtime 95% vs 98% detection (exact KMD usable bytes + fallback on old NEO where physicalSize==0)
    constexpr uint64_t kB70KmdUsable = 34242297856ULL; // 31.890625 GiB (32 GiB - 112 MiB KMD)
    constexpr uint64_t kB70Neo2605   = 32530182144ULL; // 30.296093 GiB (95%)
    constexpr uint64_t kB70Neo2644   = 33557450752ULL; // 31.252811 GiB (98%)
    check(xe2::is_legacy_95pct_neo_runtime(kB70Neo2605, kB70KmdUsable, 0xE223u), "exact ratio flags NEO 26.05 (95%) on B70");
    check(!xe2::is_legacy_95pct_neo_runtime(kB70Neo2644, kB70KmdUsable, 0xE223u), "exact ratio accepts NEO 26.44 (98%) on B70");
    check(xe2::is_legacy_95pct_neo_runtime(kB70Neo2605, 0ULL, 0xE223u), "fallback flags NEO 26.05 (physicalSize=0) on B70");
    check(!xe2::is_legacy_95pct_neo_runtime(kB70Neo2644, 0ULL, 0xE223u), "fallback accepts NEO 26.44 on B70");
    check(!xe2::is_legacy_95pct_neo_runtime(28ULL << 30, 0ULL, 0xE223u), "fallback does not misclassify ECC-enabled B70 (~28 GiB)");
    check(xe2::is_legacy_95pct_neo_runtime(12160965017ULL, 0ULL, 0xE20Bu), "fallback flags NEO 26.05 (11.33 GiB) on B580");
    check(!xe2::is_legacy_95pct_neo_runtime(12544995491ULL, 0ULL, 0xE20Bu), "fallback accepts NEO 26.44 (11.68 GiB) on B580");
    const uint64_t rec_exact = xe2::estimated_98pct_recovery_bytes(kB70Neo2605, kB70KmdUsable);
    check(rec_exact > (970ULL << 20) && rec_exact < (990ULL << 20), "B70 95%->98% recovery estimate is ~980 MiB");

    // NemoChonk non-doubling reserve helper
    constexpr uint64_t kNcScratch = 1344ULL << 20;
    check(xe2::nemochonk_effective_reserve_bytes(kNcScratch, 1024ULL << 20, 0ULL) == (2368ULL << 20),
          "NemoChonk default reserve matches legacy 2368 MiB");
    check(xe2::nemochonk_effective_reserve_bytes(kNcScratch, 512ULL << 20, 0ULL) == (1856ULL << 20),
          "NemoChonk explicit 512 MiB reserve reduces headroom instead of adding on top of 1024 MiB");
    check(xe2::nemochonk_effective_reserve_bytes(kNcScratch, 512ULL << 20, 1000ULL << 20) == (2856ULL << 20),
          "NemoChonk combines runtime reserve + extra vision reserve cleanly");

    if (failures == 0) std::printf("27 passed, 0 failed\n");
    return failures == 0 ? 0 : 1;
}
