// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Strict env parsing and configuration for the host-only multi-entry slab snapshot cache
// (Q4SlabSnapshotCache). Split out of qwen4_slab_snapshot_cache.hpp to stay inside the header
// modularity budget.

#include "env_num.hpp"
#include "qwen4_slab_snapshot.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>

namespace xe2 {

// ---------------------------------------------------------------------------
// Strict env parsing (opt-in, default off)
// ---------------------------------------------------------------------------
// XE_KV_SLAB_SNAPSHOT_CACHE=0/1 (default 0 off).
// When off, any other XE_KV_SLAB_SNAPSHOT_CACHE_* variable set non-empty fails closed.
// When on:
//   XE_KV_SLAB_SNAPSHOT_CACHE_DIR=<absolute dir>   optional disk (NVMe) cache tier
//   XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES=<1..64>  default 4 (memory entries)
//   XE_KV_SLAB_SNAPSHOT_CACHE_MAX_MB=<1..65536>    default 6144 (memory budget, MiB)
//   XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES=<1..256> default 8 (requires DIR)
//   XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB=<1..1048576>  default 16384 (requires DIR)
//   XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST=0/1     default 0 (capture post-decode snapshot in RAM)
//   XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC=0/1        default 0 (disk writes async in background)
//   XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP=<0..256>  default 0 (pinned system-base checkpoints)
//   XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX=<0..65536>  default 1536 when SYSTEM_MAP>0 (0=unlimited);
//       set non-empty only with SYSTEM_MAP>0 (and cache=1). Controls the longest suffix served by
//       the existing restored-snapshot M=1 suffix path; longer suffixes use baseline batched prefill
//       from the pinned base checkpoint.
//   XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP=0/1          default 1 (overlap disk snapshot load with engine build)
//   XE_KV_SLAB_SNAPSHOT_CACHE_DELTA=0/1            default 0 (opt-in base+delta .q4sld disk chain)
//   XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH=1..16 default 4 (requires DELTA=1)
//   XE_KV_SLAB_SNAPSHOT_CACHE_VISION=0/1            default 0 (opt-in image-keyed .q4sv vision snapshots)
//   XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS=0/1    default 0 (opt-in prompt-boundary/system-base anchors)
//   XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS=1..256 default 4 (requires PROMPT_ANCHORS=1)
//   XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_NEIGHBOR=0/1   default 0 (neighbor-closeness victim; requires PROMPT_ANCHORS=1)
//   XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS=0/1   default 0 (opt-in bounded multi-root pinning)
//   XE_KV_SLAB_SNAPSHOT_CACHE_MAX_PINNED_ROOTS=1..256 default 4 (requires MULTI_ROOT_PINS=1)
//   XE_KV_SLAB_SNAPSHOT_CACHE_SECOND_CHANCE=0/1     default 0 (one-bit second chance for restored entries)
//   XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD=0/1           default 0 (background startup disk payload preload; requires DIR)
//   XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_THREADS=1..4  default 2 (requires PRELOAD=1)
//   XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_ENTRIES=1..256 default 8 (requires PRELOAD=1)
//   XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_MB=1..1048576 default 4096 (requires PRELOAD=1)

inline constexpr int kQ4SlabCacheSystemMapMax = 256;
inline constexpr int kQ4SlabCacheMaxM1SuffixDefault = 1536;
inline constexpr int kQ4SlabCacheMaxM1SuffixLimit = 65536;
inline constexpr int kQ4SlabCacheDeltaMaxDepthDefault = 4;
inline constexpr int kQ4SlabCacheDeltaMaxDepthLimit = kQ4SlabDeltaMaxDepthLimit;
inline constexpr int kQ4SlabCachePromptAnchorsDefault = 4;
inline constexpr int kQ4SlabCachePromptAnchorsLimit = 256;
inline constexpr int kQ4SlabCacheMultiRootPinsDefault = 4;
inline constexpr int kQ4SlabCacheMultiRootPinsLimit = 256;
inline constexpr int kQ4SlabCachePreloadThreadsDefault = 2;
inline constexpr int kQ4SlabCachePreloadThreadsLimit = 4;
inline constexpr int kQ4SlabCachePreloadMaxEntriesDefault = 8;
inline constexpr int kQ4SlabCachePreloadMaxEntriesLimit = 256;
inline constexpr int kQ4SlabCachePreloadMaxMbDefault = 4096;
inline constexpr int kQ4SlabCachePreloadMaxMbLimit = 1048576;
inline constexpr size_t kQ4SlabCachePreloadMaxBytesDefault =
    static_cast<size_t>(kQ4SlabCachePreloadMaxMbDefault) << 20;

inline bool q4_slab_parse_cache_bool_env(const char* name, const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    throw std::runtime_error(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + raw + "')");
}

struct Q4SlabSnapshotCacheConfig {
    bool enabled = false;
    int max_entries = 4;
    size_t max_bytes = 6144ULL << 20;
    std::string dir; // empty => memory-only
    int disk_max_entries = 8;
    size_t disk_max_bytes = 16384ULL << 20;
    bool async_disk_write = true;
    int system_map = 0;       // 0..256 pinned system-base entries
    int max_m1_suffix = 0;    // 0 = unlimited (only meaningful with system_map > 0)
    bool overlap_load = true; // preview/start_load disk loads before engine construction
    bool delta_enabled = false; // opt-in base+delta .q4sld disk layout (default off)
    int delta_max_depth = kQ4SlabCacheDeltaMaxDepthDefault; // 1..16
    bool vision_cache = false; // opt-in image-keyed .q4sv vision snapshots (default off)
    // Opt-in retention policies (default off preserves pinned system-map/LRU semantics).
    bool prompt_anchors = false; // prompt-boundary and system-base anchors
    int prompt_max_anchors = kQ4SlabCachePromptAnchorsDefault; // 1..256 when enabled
    bool prompt_neighbor_eviction = false; // deterministic neighbor-closeness victim (needs prompt_anchors)
    bool multi_root_pins = false; // bounded explicit shared-prefix root pins
    int multi_root_max_pins = kQ4SlabCacheMultiRootPinsDefault; // 1..256 when enabled
    bool second_chance = false; // one-bit second chance for restored entries
    // Opt-in startup disk payload preload (default off; requires dir).
    bool preload_enabled = false;
    int preload_threads = kQ4SlabCachePreloadThreadsDefault; // 1..4
    int preload_max_entries = kQ4SlabCachePreloadMaxEntriesDefault; // 1..256
    size_t preload_max_bytes = kQ4SlabCachePreloadMaxBytesDefault; // 1..1048576 MiB
    // Test-only deterministic hooks invoked by background disk load / async disk write / preload
    // (never set by env).
    std::function<void()> disk_load_test_hook;
    std::function<void()> disk_write_test_hook;
    std::function<void()> preload_test_hook;
};

struct Q4SlabSnapshotCacheEnv {
    Q4SlabSnapshotCacheConfig cache;
    bool capture_post = false;
};

inline Q4SlabSnapshotCacheEnv q4_slab_snapshot_cache_env_from_env() {
    Q4SlabSnapshotCacheEnv out;
    const char* raw_flag = env_str("XE_KV_SLAB_SNAPSHOT_CACHE");
    const bool enabled = q4_slab_parse_cache_bool_env("XE_KV_SLAB_SNAPSHOT_CACHE", raw_flag);
    const auto raw_nonempty = [](const char* name) {
        return env_str(name) != nullptr;
    };
    const char* raw_dir = env_str("XE_KV_SLAB_SNAPSHOT_CACHE_DIR");
    const std::string dir = raw_dir ? raw_dir : "";
    const bool capture_post = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST", env_str("XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST"));
    const bool disk_sync = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC", env_str("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC"));
    const char* raw_overlap = env_str("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP");
    const bool overlap_load = (raw_overlap == nullptr || raw_overlap[0] == '\0')
                                  ? true
                                  : q4_slab_parse_cache_bool_env("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP", raw_overlap);
    const char* raw_delta = env_str("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA");
    const bool delta_enabled =
        q4_slab_parse_cache_bool_env("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", raw_delta);
    const bool vision_cache = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_VISION", env_str("XE_KV_SLAB_SNAPSHOT_CACHE_VISION"));
    const bool prompt_anchors = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS",
        env_str("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS"));
    const bool prompt_neighbor = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_NEIGHBOR",
        env_str("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_NEIGHBOR"));
    const bool multi_root_pins = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS",
        env_str("XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS"));
    const bool second_chance = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_SECOND_CHANCE",
        env_str("XE_KV_SLAB_SNAPSHOT_CACHE_SECOND_CHANCE"));
    const bool preload_enabled = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD",
        env_str("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD"));
    const bool delta_depth_env_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH");
    const bool delta_any_env_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA") ||
                                   delta_depth_env_set;
    const bool prompt_max_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS");
    const bool prompt_neighbor_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_NEIGHBOR");
    const bool multi_root_max_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_PINNED_ROOTS");
    const bool preload_threads_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_THREADS");
    const bool preload_entries_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_ENTRIES");
    const bool preload_mb_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_MB");
    const bool preload_any_set = preload_threads_set || preload_entries_set || preload_mb_set;

    if (!enabled) {
        if (raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DIR") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_MB") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_VISION") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS") || prompt_max_set ||
            prompt_neighbor_set ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS") || multi_root_max_set ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_SECOND_CHANCE") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD") || preload_any_set ||
            delta_any_env_set) {
            throw std::runtime_error("Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_* requires XE_KV_SLAB_SNAPSHOT_CACHE=1");
        }
        return out;
    }

    const long long max_entries = env_int("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES", 4, 1, 64);
    const long long max_mb = env_int("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_MB", 6144, 1, 65536);
    const bool disk_env_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES") ||
                              raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB") ||
                              raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC");
    if (dir.empty() && disk_env_set) {
        throw std::runtime_error("Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_DISK_* requires XE_KV_SLAB_SNAPSHOT_CACHE_DIR");
    }
    long long disk_max_entries = 8;
    long long disk_max_mb = 16384;
    if (!dir.empty()) {
        if (!std::filesystem::path(dir).is_absolute()) {
            throw std::runtime_error("Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_DIR must be an absolute path (got '" + dir + "')");
        }
        disk_max_entries = env_int("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES", 8, 1, 256);
        disk_max_mb = env_int("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB", 16384, 1, 1048576);
    }

    out.cache.enabled = true;
    out.cache.max_entries = (int)max_entries;
    out.cache.max_bytes = (size_t)max_mb << 20;
    out.cache.dir = dir;
    out.cache.disk_max_entries = (int)disk_max_entries;
    out.cache.disk_max_bytes = (size_t)disk_max_mb << 20;
    out.cache.async_disk_write = !disk_sync;
    out.cache.overlap_load = overlap_load;
    out.capture_post = capture_post;
    const long long system_map = env_int("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", 0, 0,
                                         kQ4SlabCacheSystemMapMax);
    const bool max_m1_env_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX");
    long long max_m1_suffix = 0;
    if (system_map > 0) {
        max_m1_suffix = env_int("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX",
                                kQ4SlabCacheMaxM1SuffixDefault, 0, kQ4SlabCacheMaxM1SuffixLimit);
    } else if (max_m1_env_set) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX requires "
            "XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP>0");
    }
    out.cache.system_map = (int)system_map;
    out.cache.max_m1_suffix = (int)max_m1_suffix;
    out.cache.delta_enabled = delta_enabled;
    long long delta_max_depth = kQ4SlabCacheDeltaMaxDepthDefault;
    if (delta_enabled) {
        delta_max_depth = env_int("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH",
                                  kQ4SlabCacheDeltaMaxDepthDefault, 1, kQ4SlabCacheDeltaMaxDepthLimit);
    } else if (delta_depth_env_set) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH requires "
            "XE_KV_SLAB_SNAPSHOT_CACHE_DELTA=1");
    }
    out.cache.delta_max_depth = (int)delta_max_depth;
    out.cache.vision_cache = vision_cache;

    // Retention policies: each is independent and default off; dependent knobs fail closed.
    if (!prompt_anchors && (prompt_neighbor || prompt_neighbor_set)) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_NEIGHBOR requires "
            "XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS=1");
    }
    if (!prompt_anchors && prompt_max_set) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS requires "
            "XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS=1");
    }
    out.cache.prompt_anchors = prompt_anchors;
    out.cache.prompt_neighbor_eviction = prompt_neighbor;
    if (prompt_anchors) {
        out.cache.prompt_max_anchors = static_cast<int>(env_int(
            "XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS", kQ4SlabCachePromptAnchorsDefault, 1,
            kQ4SlabCachePromptAnchorsLimit));
    }
    if (!multi_root_pins && multi_root_max_set) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_MAX_PINNED_ROOTS requires "
            "XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS=1");
    }
    out.cache.multi_root_pins = multi_root_pins;
    if (multi_root_pins) {
        out.cache.multi_root_max_pins = static_cast<int>(env_int(
            "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_PINNED_ROOTS", kQ4SlabCacheMultiRootPinsDefault, 1,
            kQ4SlabCacheMultiRootPinsLimit));
    }
    out.cache.second_chance = second_chance;

    // Startup preload requires a disk directory; sub-knobs require PRELOAD=1.
    if (preload_enabled && dir.empty()) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD=1 requires "
            "XE_KV_SLAB_SNAPSHOT_CACHE_DIR");
    }
    if (!preload_enabled && preload_any_set) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_* requires "
            "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD=1");
    }
    if (preload_enabled) {
        out.cache.preload_enabled = true;
        out.cache.preload_threads = static_cast<int>(env_int(
            "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_THREADS", kQ4SlabCachePreloadThreadsDefault, 1,
            kQ4SlabCachePreloadThreadsLimit));
        out.cache.preload_max_entries = static_cast<int>(env_int(
            "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_ENTRIES", kQ4SlabCachePreloadMaxEntriesDefault, 1,
            kQ4SlabCachePreloadMaxEntriesLimit));
        const long long preload_mb = env_int(
            "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_MB", kQ4SlabCachePreloadMaxMbDefault, 1,
            kQ4SlabCachePreloadMaxMbLimit);
        out.cache.preload_max_bytes = static_cast<size_t>(preload_mb) << 20;
    }
    return out;
}

} // namespace xe2
