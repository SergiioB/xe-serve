// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only multi-entry slab snapshot cache for the in-process Qwen4 slab handoff
// (XE_KV_SLAB_SNAPSHOT_CACHE). No Level-Zero dependency: shared by the manager and CPU tests.
//
// Prototype scope:
//   - Bounded in-memory LRU keyed by SHA-256 of the exact token history/prompt prefix.
//   - Optional disk tier reusing the Q4SL131K v1 file format (header + payload CRC32C, atomic
//     tmp+fsync+rename write); cache files are named <sha256(tokens)>.q4sl.
//   - Optional text base+delta .q4sld chain (opt-in) and image-keyed vision .q4sv snapshots
//     (opt-in XE_KV_SLAB_SNAPSHOT_CACHE_VISION=1; Q4SV1 header+payload CRC32C + image keys),
//     plus an opt-in vision base+delta .q4svd chain (Q4SVD1; requires VISION=1 and DELTA=1).
//   - Strict fail-closed parsing: invalid env, corrupt/mismatched files, bad geometry or
//     inconsistent snapshots throw instead of being used.
//   - Safe multi-session matching: exact match (find_exact) and longest strict cached prefix
//     (find_longest_prefix). The manager restores the snapshot and pastes the suffix through the
//     existing M=1 live/suffix path.

#include "env_num.hpp"
#include "platform_compat.hpp"
#include "qwen4_slab_live_suffix.hpp"
#include "qwen4_slab_snapshot.hpp"
#include "qwen4_slab_snapshot_identity.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

inline constexpr int kQ4SlabCacheSystemMapMax = 256;
inline constexpr int kQ4SlabCacheMaxM1SuffixDefault = 1536;
inline constexpr int kQ4SlabCacheMaxM1SuffixLimit = 65536;
inline constexpr int kQ4SlabCacheDeltaMaxDepthDefault = 4;
inline constexpr int kQ4SlabCacheDeltaMaxDepthLimit = kQ4SlabDeltaMaxDepthLimit;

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
    // Test-only deterministic hooks invoked by background disk load / async disk write (never set by env).
    std::function<void()> disk_load_test_hook;
    std::function<void()> disk_write_test_hook;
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
    const bool delta_depth_env_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH");
    const bool delta_any_env_set = raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA") ||
                                   delta_depth_env_set;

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
    return out;
}

// ---------------------------------------------------------------------------
// Key, validation and budget accounting
// ---------------------------------------------------------------------------
inline constexpr const char kQ4SlabSnapshotOriginSlabSerialDomain[] =
    "xe-serve.qwen4.q4sl.cache.origin=SlabSerial.v1";

// Origin 0 (cold baseline prefill) keeps the legacy SHA-256(le64(len)||tokens) key and filename,
// so existing disk snapshots remain valid. Origin 1 (slab serial path) uses a domain-separated key.
inline Sha256Digest q4_slab_snapshot_cache_key_for_origin(const int32_t* tokens, int n,
                                                          Q4SlabSnapshotOrigin origin) {
    if (tokens == nullptr || n <= 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache key requires non-empty token history");
    }
    if (static_cast<uint8_t>(origin) > 1u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache key invalid snapshot origin");
    }
    Sha256 h;
    if (origin == Q4SlabSnapshotOrigin::SlabSerial) {
        static constexpr size_t kDomainLen = sizeof(kQ4SlabSnapshotOriginSlabSerialDomain) - 1;
        h.update(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(kQ4SlabSnapshotOriginSlabSerialDomain), kDomainLen));
        static constexpr uint8_t kDomainSep = 0;
        h.update(std::span<const uint8_t>(&kDomainSep, 1));
    }
    uint8_t lenb[8];
    const uint64_t n64 = (uint64_t)n;
    for (int i = 0; i < 8; ++i) lenb[i] = static_cast<uint8_t>(n64 >> (8 * i));
    h.update(std::span<const uint8_t>(lenb, 8));
    h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tokens),
                                      (size_t)n * sizeof(int32_t)));
    return h.finish();
}

inline Sha256Digest q4_slab_snapshot_cache_key(const int32_t* tokens, int n) {
    return q4_slab_snapshot_cache_key_for_origin(tokens, n, Q4SlabSnapshotOrigin::PrefillBatched);
}

inline Sha256Digest q4_slab_snapshot_cache_key(const std::vector<int32_t>& tokens) {
    return q4_slab_snapshot_cache_key(tokens.data(), (int)tokens.size());
}

inline Sha256Digest q4_slab_snapshot_cache_key_for_origin(const std::vector<int32_t>& tokens,
                                                          Q4SlabSnapshotOrigin origin) {
    return q4_slab_snapshot_cache_key_for_origin(tokens.data(), (int)tokens.size(), origin);
}

inline std::string q4_slab_snapshot_cache_key_hex_for_origin(const int32_t* tokens, int n,
                                                             Q4SlabSnapshotOrigin origin) {
    return sha256_hex(q4_slab_snapshot_cache_key_for_origin(tokens, n, origin));
}

inline std::string q4_slab_snapshot_cache_key_hex_for_origin(const std::vector<int32_t>& tokens,
                                                             Q4SlabSnapshotOrigin origin) {
    return q4_slab_snapshot_cache_key_hex_for_origin(tokens.data(), (int)tokens.size(), origin);
}

inline std::string q4_slab_snapshot_cache_key_hex(const int32_t* tokens, int n) {
    return q4_slab_snapshot_cache_key_hex_for_origin(tokens, n, Q4SlabSnapshotOrigin::PrefillBatched);
}

inline std::string q4_slab_snapshot_cache_key_hex(const std::vector<int32_t>& tokens) {
    return q4_slab_snapshot_cache_key_hex_for_origin(tokens, Q4SlabSnapshotOrigin::PrefillBatched);
}

// Image-keyed vision snapshot key domain (.q4sv). Both origins are domain-separated from each
// other and from the legacy text key domains so an identical token history with different images
// (or without images) can never collide. Hash input:
//   domain || 0x00 || le64(n) || tokens || le32(image_count) || serialized(image keys)
// where each serialized image key is digest[32] || le32(prompt_pos) || le32(num_tokens) ||
// le32(grid_h) || le32(grid_w).
inline constexpr const char kQ4SlabSnapshotVisionOriginPrefillDomain[] =
    "xe-serve.qwen4.q4sv.cache.origin=PrefillBatched.v1";
inline constexpr const char kQ4SlabSnapshotVisionOriginSerialDomain[] =
    "xe-serve.qwen4.q4sv.cache.origin=SlabSerial.v1";

inline Sha256Digest q4_slab_snapshot_cache_key_for_origin_vision(
        const int32_t* tokens, int n, std::span<const Qwen4ImageKey> images,
        Q4SlabSnapshotOrigin origin) {
    if (tokens == nullptr || n <= 0) {
        throw std::runtime_error("Fail-closed: slab vision snapshot cache key requires non-empty token history");
    }
    if (static_cast<uint8_t>(origin) > 1u) {
        throw std::runtime_error("Fail-closed: slab vision snapshot cache key invalid snapshot origin");
    }
    slab_snapshot_detail::validate_snapshot_images(images, static_cast<uint32_t>(n),
                                                   "slab vision snapshot cache key");
    const char* domain = origin == Q4SlabSnapshotOrigin::SlabSerial
                             ? kQ4SlabSnapshotVisionOriginSerialDomain
                             : kQ4SlabSnapshotVisionOriginPrefillDomain;
    Sha256 h;
    h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(domain), std::strlen(domain)));
    static constexpr uint8_t kDomainSep = 0;
    h.update(std::span<const uint8_t>(&kDomainSep, 1));
    uint8_t lenb[8];
    const uint64_t n64 = static_cast<uint64_t>(n);
    for (int i = 0; i < 8; ++i) lenb[i] = static_cast<uint8_t>(n64 >> (8 * i));
    h.update(std::span<const uint8_t>(lenb, 8));
    h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tokens),
                                      static_cast<size_t>(n) * sizeof(int32_t)));
    uint8_t cnt[4];
    const uint32_t ic = static_cast<uint32_t>(images.size());
    for (int i = 0; i < 4; ++i) cnt[i] = static_cast<uint8_t>(ic >> (8 * i));
    h.update(std::span<const uint8_t>(cnt, 4));
    for (const auto& img : images) {
        uint8_t rec[slab_snapshot_detail::kQ4SlabVisionImageKeyWireBytes];
        slab_snapshot_detail::serialize_vision_image_key(img, rec);
        h.update(std::span<const uint8_t>(rec, sizeof(rec)));
    }
    return h.finish();
}

inline Sha256Digest q4_slab_snapshot_cache_key_for_origin_vision(
        const std::vector<int32_t>& tokens, const std::vector<Qwen4ImageKey>& images,
        Q4SlabSnapshotOrigin origin) {
    return q4_slab_snapshot_cache_key_for_origin_vision(tokens.data(), static_cast<int>(tokens.size()),
                                                        images, origin);
}

inline Sha256Digest q4_slab_snapshot_cache_key_vision(
        const int32_t* tokens, int n, std::span<const Qwen4ImageKey> images) {
    return q4_slab_snapshot_cache_key_for_origin_vision(tokens, n, images,
                                                        Q4SlabSnapshotOrigin::PrefillBatched);
}

inline Sha256Digest q4_slab_snapshot_cache_key_vision(
        const std::vector<int32_t>& tokens, const std::vector<Qwen4ImageKey>& images) {
    return q4_slab_snapshot_cache_key_for_origin_vision(tokens, images,
                                                        Q4SlabSnapshotOrigin::PrefillBatched);
}

inline std::string q4_slab_snapshot_cache_key_hex_for_origin_vision(
        const int32_t* tokens, int n, std::span<const Qwen4ImageKey> images,
        Q4SlabSnapshotOrigin origin) {
    return sha256_hex(q4_slab_snapshot_cache_key_for_origin_vision(tokens, n, images, origin));
}

inline std::string q4_slab_snapshot_cache_key_hex_for_origin_vision(
        const std::vector<int32_t>& tokens, const std::vector<Qwen4ImageKey>& images,
        Q4SlabSnapshotOrigin origin) {
    return q4_slab_snapshot_cache_key_hex_for_origin_vision(tokens.data(), static_cast<int>(tokens.size()),
                                                             images, origin);
}

inline std::string q4_slab_snapshot_cache_key_hex_vision(
        const std::vector<int32_t>& tokens, const std::vector<Qwen4ImageKey>& images) {
    return q4_slab_snapshot_cache_key_hex_for_origin_vision(tokens, images,
                                                             Q4SlabSnapshotOrigin::PrefillBatched);
}

inline void q4_slab_snapshot_cache_validate(const Q4SlabSnapshot& s) {
    if (s.tokens.empty() || s.token_count != (int)s.tokens.size() || s.tokens.size() > 10000000u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache token count mismatch");
    }
    if (static_cast<uint8_t>(s.origin) > 1u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid snapshot origin");
    }
    if (s.prefill_split < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid snapshot metadata (negative prefill_split)");
    }
    slab_snapshot_detail::validate_snapshot_metadata(static_cast<uint8_t>(s.origin),
                                                     static_cast<uint32_t>(s.prefill_split),
                                                     s.pinned_base, static_cast<uint32_t>(s.tokens.size()),
                                                     "slab snapshot cache");
    if (s.snap.len != (int)s.tokens.size()) {
        throw std::runtime_error("Fail-closed: slab snapshot cache snapshot len/token count mismatch");
    }
    if (s.snap.has_mtp || s.has_mtp) {
        throw std::runtime_error("Fail-closed: slab snapshot cache does not support MTP state");
    }
    if (s.vocab_size <= 0 || (int)s.prefill_logits.size() != s.vocab_size) {
        throw std::runtime_error("Fail-closed: slab snapshot cache prefill logits count must equal vocab_size");
    }
    if (s.max_seq <= 0 || s.num_layers <= 0 || s.state_layers <= 0 || s.hidden_size <= 0 ||
        s.head_dim <= 0 || s.num_kv_heads <= 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache snapshot geometry is invalid");
    }
    if (!s.images.empty()) {
        if (s.pinned_base) {
            throw std::runtime_error("Fail-closed: slab snapshot cache vision snapshot cannot be pinned");
        }
        if (s.prefill_split != 0) {
            throw std::runtime_error("Fail-closed: slab snapshot cache vision snapshot prefill_split must be 0");
        }
        slab_snapshot_detail::validate_snapshot_images(
            s.images, static_cast<uint32_t>(s.tokens.size()), "slab snapshot cache");
    }
    if ((int)s.snap.S_state.size() != s.state_layers) {
        throw std::runtime_error("Fail-closed: slab snapshot cache rank state layer count mismatch");
    }
    const auto check_cow = [](const Q4CowBuf& cb, const char* what) {
        size_t sum = 0;
        for (const auto& blk : cb.blocks) {
            if (!blk) throw std::runtime_error(std::string("Fail-closed: slab snapshot cache null COW block in ") + what);
            sum = (sum > SIZE_MAX - blk->size()) ? SIZE_MAX : sum + blk->size();
        }
        if (sum != cb.total_bytes) {
            throw std::runtime_error(std::string("Fail-closed: slab snapshot cache COW total mismatch in ") + what);
        }
        if (cb.total_bytes != 0 && cb.block_bytes != 0 && cb.block_bytes > cb.total_bytes) {
            throw std::runtime_error(std::string("Fail-closed: slab snapshot cache COW block_bytes invalid in ") + what);
        }
    };
    for (const auto& cb : s.snap.k_cache) check_cow(cb, "k_cache");
    for (const auto& cb : s.snap.v_cache) check_cow(cb, "v_cache");
    for (const auto& cb : s.snap.k_scale) check_cow(cb, "k_scale");
    for (const auto& cb : s.snap.v_scale) check_cow(cb, "v_scale");
    for (const auto& cb : s.snap.idx_k_pool) check_cow(cb, "idx_k_pool");
    check_cow(s.snap.mtp_k_cache, "mtp_k_cache");
    check_cow(s.snap.mtp_v_cache, "mtp_v_cache");
    check_cow(s.snap.mtp_k_scale, "mtp_k_scale");
    check_cow(s.snap.mtp_v_scale, "mtp_v_scale");
    check_cow(s.snap.mtp_idx_k_pool, "mtp_idx_k_pool");
}

inline constexpr size_t kQ4SlabSnapshotCacheEntryOverheadBytes = 4096;

// Non-COW bytes charged to one cache entry: tokens, logits, recurrent/indexer state vectors and the
// fixed entry overhead. COW 1024-token blocks are accounted separately and once per unique block.
inline size_t q4_slab_snapshot_cache_non_cow_bytes(const Q4SlabSnapshot& s) {
    const size_t tokens_b = s.tokens.size() * sizeof(int32_t);
    const size_t logits_b = s.prefill_logits.size() * sizeof(float);
    const size_t images_b = s.images.size() * sizeof(Qwen4ImageKey);
    return s.snap.non_cow_bytes() + tokens_b + logits_b + images_b + kQ4SlabSnapshotCacheEntryOverheadBytes;
}

inline size_t q4_slab_snapshot_cache_entry_bytes(const Q4SlabSnapshot& s) {
    const size_t tokens_b = s.tokens.size() * sizeof(int32_t);
    const size_t logits_b = s.prefill_logits.size() * sizeof(float);
    const size_t images_b = s.images.size() * sizeof(Qwen4ImageKey);
    return s.snap.bytes() + tokens_b + logits_b + images_b + kQ4SlabSnapshotCacheEntryOverheadBytes;
}

class Q4SlabSnapshotCache;

namespace slab_snapshot_cache_detail {

enum class DiskLayout : uint8_t { Full = 0, Delta = 1, Vision = 2, VisionDelta = 3 };

inline bool disk_layout_is_vision(DiskLayout l) {
    return l == DiskLayout::Vision || l == DiskLayout::VisionDelta;
}

inline bool disk_layout_is_delta(DiskLayout l) {
    return l == DiskLayout::Delta || l == DiskLayout::VisionDelta;
}

inline const char* disk_layout_name(DiskLayout l) {
    switch (l) {
        case DiskLayout::Full: return "full";
        case DiskLayout::Delta: return "delta";
        case DiskLayout::Vision: return "vision";
        case DiskLayout::VisionDelta: return "vision_delta";
    }
    return "unknown";
}

struct Q4SlabDiskGeometry {
    int max_seq = 0;
    int num_layers = 0;
    int state_layers = 0;
    int hidden_size = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int vocab_size = 0;
    int gdn_dtype = 0; // 0 = F32, 1 = BF16
    int kv_k_quant_wire = 0;
    int kv_v_quant_wire = 0;
    bool has_mtp = false;
    bool operator==(const Q4SlabDiskGeometry&) const = default;
};

struct CacheAliveToken {
    std::atomic<bool> alive{true};
};

struct DiskLoadInfo {
    std::string key_hex;
    std::string filename;
    std::vector<int32_t> tokens;
    std::vector<Qwen4ImageKey> images;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    uint64_t file_bytes = 0;
    DiskLayout layout = DiskLayout::Full;
    std::string parent_key;
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
    Q4SlabDiskGeometry geom;
};

// One node in an already-opened delta parent chain. Fds are opened under the cache mutex (so
// unlink/atomic rename of any ancestor cannot swap its inode) and are owned/closed by the loader.
struct DeltaChainNode {
    std::string key_hex;
    std::string filename;
    std::string path;
    int fd = -1;
    uint32_t token_count = 0;
    std::vector<Qwen4ImageKey> images;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    uint64_t file_bytes = 0;
    DiskLayout layout = DiskLayout::Full;
    std::string parent_key;
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
    Q4SlabDiskGeometry geom;
};

// Shared state between a DiskLoadTicket and its detached background loader thread. The loader only
// touches this state and its own already-open fds (never the cache mutex or cache members), so the
// ticket can be destroyed without waiting while the thread still finishes and frees its resources.
struct DiskLoadTicketState {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool promoted = false;
    std::exception_ptr error;
    std::shared_ptr<Q4SlabSnapshot> snap;
    DiskLoadInfo info;
    std::string path;
    Q4SlabSnapshotCache* cache = nullptr;
    std::shared_ptr<CacheAliveToken> alive;
    double load_ms = 0.0;
    std::function<void()> test_hook;
    // Delta load plan (empty for legacy full .q4sl entries). Order: chain[0] is the target entry,
    // chain.back() is the lowest ancestor opened/loaded (or the full root). If resident_base is set,
    // it is the in-RAM parent captured under the cache mutex and no parent disk bytes are read.
    std::vector<DeltaChainNode> chain;
    std::shared_ptr<Q4SlabSnapshot> resident_base;
    std::string resident_base_key;
};

inline size_t checked_add(size_t a, size_t b, const char* what) {
    if (a > SIZE_MAX - b) throw std::runtime_error(std::string("Fail-closed: slab snapshot cache size overflow ") + what);
    return a + b;
}

inline size_t rank_payload_bytes(const Q4RankSnapshot& rk) {
    size_t n = 0;
    slab_snapshot_detail::visit_rank_snapshot_payload(
        rk, [&](const void*, size_t len) { n = checked_add(n, len, "rank payload"); });
    return n;
}

inline size_t snapshot_file_bytes(const Q4SlabSnapshot& s) {
    // Matches save_q4_slab_snapshot: 256 B header, u64 tok_n + tokens, u64 logits_n + logits,
    // then the rank snapshot payload.
    size_t payload = 8;
    payload = checked_add(payload, s.tokens.size() * sizeof(int32_t), "tokens");
    payload = checked_add(payload, 8, "logits count");
    payload = checked_add(payload, s.prefill_logits.size() * sizeof(float), "logits");
    payload = checked_add(payload, rank_payload_bytes(s.snap), "rank payload");
    return checked_add(kQ4SlabSnapshotHeaderBytes, payload, "file");
}

inline size_t vision_snapshot_file_bytes(const Q4SlabSnapshot& s) {
    return q4_slab_snapshot_vision_file_bytes(s);
}

inline std::string disk_path(const std::string& dir, const std::string& filename) {
    return (std::filesystem::path(dir) / filename).string();
}

inline bool parse_cache_filename(const std::string& name, std::string* key_out) {
    static constexpr const char* kExt = ".q4sl";
    if (name.size() != 64 + 5 || name.compare(64, 5, kExt) != 0) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (key_out) *key_out = name.substr(0, 64);
    return true;
}

inline bool parse_delta_cache_filename(const std::string& name, std::string* key_out) {
    static constexpr const char* kExt = ".q4sld";
    if (name.size() != 64 + 6 || name.compare(64, 6, kExt) != 0) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (key_out) *key_out = name.substr(0, 64);
    return true;
}

inline bool parse_vision_cache_filename(const std::string& name, std::string* key_out) {
    static constexpr const char* kExt = ".q4sv";
    if (name.size() != 64 + 5 || name.compare(64, 5, kExt) != 0) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (key_out) *key_out = name.substr(0, 64);
    return true;
}

inline bool parse_vision_delta_cache_filename(const std::string& name, std::string* key_out) {
    static constexpr const char* kExt = ".q4svd";
    if (name.size() != 64 + 6 || name.compare(64, 6, kExt) != 0) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (key_out) *key_out = name.substr(0, 64);
    return true;
}

struct DiskMeta {
    std::vector<int32_t> tokens;
    std::vector<Qwen4ImageKey> images;
    uint64_t file_bytes = 0; uint64_t payload_bytes = 0; uint32_t payload_crc = 0;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    DiskLayout layout = DiskLayout::Full;
    std::string parent_key;
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
    Q4SlabDiskGeometry geom;
};

inline uint32_t get_u32_local(const uint8_t* b, size_t off) { return slab_snapshot_detail::get_u32(b, off); }
inline uint64_t get_u64_local(const uint8_t* b, size_t off) { return slab_snapshot_detail::get_u64(b, off); }

// Lightweight strict metadata parse: validates the Q4SL131K v1 header (including header CRC), file
// size and payload token block, and checks the filename key equals SHA-256(tokens). Full payload
// CRC verification happens in load_q4_slab_snapshot() when the entry is actually restored.
inline DiskMeta read_disk_meta(const std::string& path, const std::string& expected_key_hex) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path.c_str(), O_RDONLY);
    if (g.fd < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache cannot open '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(g.fd, &st) != 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache fstat failed: " + std::string(std::strerror(errno)));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < (off_t)kQ4SlabSnapshotHeaderBytes) {
        throw std::runtime_error("Fail-closed: slab snapshot cache entry is not a regular complete file: '" + path + "'");
    }
    std::array<uint8_t, kQ4SlabSnapshotHeaderBytes> hdr{};
    slab_snapshot_detail::read_all_fd(g.fd, hdr.data(), hdr.size(), path.c_str());
    if (std::memcmp(hdr.data(), "Q4SL131K", 8) != 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache bad magic in '" + path + "'");
    }
    if (get_u32_local(hdr.data(), 8) != kQ4SlabSnapshotVersion) {
        throw std::runtime_error("Fail-closed: slab snapshot cache unsupported snapshot version in '" + path + "'");
    }
    if (get_u32_local(hdr.data(), 12) != kQ4SlabSnapshotHeaderBytes) {
        throw std::runtime_error("Fail-closed: slab snapshot cache bad header size in '" + path + "'");
    }
    const uint32_t stored_hcrc = get_u32_local(hdr.data(), 76);
    slab_snapshot_detail::put_u32(hdr, 76, 0u);
    const uint32_t calc_hcrc = xe_crc32c(hdr.data(), hdr.size(), 0);
    if (stored_hcrc != calc_hcrc) {
        throw std::runtime_error("Fail-closed: slab snapshot cache header CRC mismatch in '" + path + "'");
    }
    const uint64_t payload_bytes = get_u64_local(hdr.data(), 64);
    if (payload_bytes > (1ULL << 40) ||
        (uint64_t)st.st_size != (uint64_t)kQ4SlabSnapshotHeaderBytes + payload_bytes) {
        throw std::runtime_error("Fail-closed: slab snapshot cache file size mismatch in '" + path + "'");
    }
    const uint32_t flags = get_u32_local(hdr.data(), 60);
    if (flags != 1u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid header flags in '" + path + "'");
    }
    if (hdr[55] != 0u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache MTP snapshot is not supported");
    }
    if (hdr[52] > 1u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid GDN dtype in '" + path + "'");
    }
    if ((hdr[81] & ~1u) != 0u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache unknown header metadata flags in '" + path + "'");
    }
    const uint8_t origin_u8 = hdr[80];
    const uint32_t split_u32 = get_u32_local(hdr.data(), 84);
    const bool pinned_base = (hdr[81] & 1u) != 0u;
    const uint32_t max_seq = get_u32_local(hdr.data(), 16);
    const uint32_t num_layers = get_u32_local(hdr.data(), 20);
    const uint32_t state_layers = get_u32_local(hdr.data(), 24);
    const uint32_t hidden_size = get_u32_local(hdr.data(), 28);
    const uint32_t head_dim = get_u32_local(hdr.data(), 32);
    const uint32_t num_kv_heads = get_u32_local(hdr.data(), 36);
    const uint32_t vocab_size = get_u32_local(hdr.data(), 40);
    const uint32_t token_count = get_u32_local(hdr.data(), 44);
    const uint32_t snap_len = get_u32_local(hdr.data(), 48);
    const uint32_t logits_count = get_u32_local(hdr.data(), 56);
    if (max_seq == 0 || num_layers == 0 || state_layers == 0 || hidden_size == 0 ||
        head_dim == 0 || num_kv_heads == 0 || vocab_size == 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid geometry in '" + path + "'");
    }
    if (token_count == 0 || token_count > 10000000u || snap_len != token_count || logits_count != vocab_size) {
        throw std::runtime_error("Fail-closed: slab snapshot cache token/logits header mismatch in '" + path + "'");
    }
    try {
        slab_snapshot_detail::validate_snapshot_metadata(origin_u8, split_u32, pinned_base, token_count,
                                                         "slab snapshot cache disk header");
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(e.what()) + " in '" + path + "'");
    }
    const uint64_t min_payload = 8ULL + (uint64_t)token_count * sizeof(int32_t) + 8ULL +
                                 (uint64_t)logits_count * sizeof(float);
    if (payload_bytes < min_payload) {
        throw std::runtime_error("Fail-closed: slab snapshot cache payload too short in '" + path + "'");
    }
    uint64_t tok_n = 0;
    slab_snapshot_detail::read_all_fd(g.fd, &tok_n, sizeof(tok_n), path.c_str());
    if (tok_n != (uint64_t)token_count) {
        throw std::runtime_error("Fail-closed: slab snapshot cache payload token count mismatch in '" + path + "'");
    }
    DiskMeta out;
    out.tokens.resize((size_t)token_count);
    slab_snapshot_detail::read_all_fd(g.fd, out.tokens.data(), (size_t)token_count * sizeof(int32_t), path.c_str());
    out.file_bytes = (uint64_t)st.st_size;
    out.payload_bytes = payload_bytes; out.payload_crc = get_u32_local(hdr.data(), 72);
    out.origin = origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial : Q4SlabSnapshotOrigin::PrefillBatched;
    out.prefill_split = static_cast<int>(split_u32);
    out.pinned_base = pinned_base;
    out.layout = DiskLayout::Full;
    out.geom.max_seq = (int)max_seq;
    out.geom.num_layers = (int)num_layers;
    out.geom.state_layers = (int)state_layers;
    out.geom.hidden_size = (int)hidden_size;
    out.geom.head_dim = (int)head_dim;
    out.geom.num_kv_heads = (int)num_kv_heads;
    out.geom.vocab_size = (int)vocab_size;
    out.geom.gdn_dtype = hdr[52] == 1u ? 1 : 0;
    out.geom.kv_k_quant_wire = hdr[53];
    out.geom.kv_v_quant_wire = hdr[54];
    out.geom.has_mtp = false;
    const std::string calc_key = q4_slab_snapshot_cache_key_hex_for_origin(out.tokens, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache filename/token key mismatch in '" + path + "'");
    }
    return out;
}

// Lightweight strict metadata parse for Q4SLD1 delta entries: validates the delta header (including
// header CRC), exact file size, payload token block, filename key = SHA-256(origin,tokens) and
// parent-key metadata. Full payload CRC is verified when the entry is loaded.
inline DiskMeta read_disk_delta_meta(const std::string& path, const std::string& expected_key_hex) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path.c_str(), O_RDONLY);
    if (g.fd < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache cannot open '" + path + "': " + std::strerror(errno));
    }
    const Q4SlabDeltaHeader hdr = read_q4_slab_delta_header_from_fd(g.fd, path);
    const uint64_t min_payload = 8ULL + (uint64_t)hdr.token_count * sizeof(int32_t) + 8ULL +
                                 (uint64_t)hdr.logits_count * sizeof(float) + 8ULL;
    if (hdr.payload_bytes < min_payload) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta payload too short in '" + path + "'");
    }
    uint64_t tok_n = 0;
    slab_snapshot_detail::read_all_fd(g.fd, &tok_n, sizeof(tok_n), path.c_str());
    if (tok_n != (uint64_t)hdr.token_count) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta payload token count mismatch in '" + path + "'");
    }
    DiskMeta out;
    out.tokens.resize((size_t)hdr.token_count);
    slab_snapshot_detail::read_all_fd(g.fd, out.tokens.data(), (size_t)hdr.token_count * sizeof(int32_t), path.c_str());
    out.file_bytes = hdr.file_bytes;
    out.payload_bytes = hdr.payload_bytes; out.payload_crc = hdr.payload_crc;
    out.origin = hdr.origin;
    out.prefill_split = hdr.prefill_split;
    out.pinned_base = false;
    out.layout = DiskLayout::Delta;
    out.parent_key = sha256_hex(hdr.parent_key);
    out.parent_token_count = hdr.parent_token_count;
    out.parent_origin = hdr.parent_origin;
    out.parent_prefill_split = hdr.parent_prefill_split;
    out.parent_pinned_base = hdr.parent_pinned_base;
    out.shared_full_blocks = hdr.shared_full_blocks;
    out.chain_depth = hdr.chain_depth;
    out.geom.max_seq = hdr.max_seq;
    out.geom.num_layers = hdr.num_layers;
    out.geom.state_layers = hdr.state_layers;
    out.geom.hidden_size = hdr.hidden_size;
    out.geom.head_dim = hdr.head_dim;
    out.geom.num_kv_heads = hdr.num_kv_heads;
    out.geom.vocab_size = hdr.vocab_size;
    out.geom.gdn_dtype = hdr.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    out.geom.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.geom.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.geom.has_mtp = false;
    const std::string calc_key = q4_slab_snapshot_cache_key_hex_for_origin(out.tokens, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta filename/token key mismatch in '" + path + "'");
    }
    if (out.parent_key == expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta parent key equals own key in '" + path + "'");
    }
    return out;
}

// Lightweight strict metadata parse for Q4SV1 vision entries: validates the vision header (including
// header CRC), exact file size, image metadata block, tokens and filename key =
// SHA-256(vision domain, tokens, image keys). Full payload CRC is verified when the entry is loaded.
inline DiskMeta read_disk_vision_meta(const std::string& path, const std::string& expected_key_hex) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path.c_str(), O_RDONLY);
    if (g.fd < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache cannot open '" + path + "': " + std::strerror(errno));
    }
    const Q4SlabVisionMeta meta = read_q4_slab_vision_meta_from_fd(g.fd, path);
    const Q4SlabVisionHeader& hdr = meta.header;
    DiskMeta out;
    out.tokens = meta.tokens;
    out.images = meta.images;
    out.file_bytes = hdr.file_bytes;
    out.payload_bytes = hdr.payload_bytes; out.payload_crc = hdr.payload_crc;
    out.origin = hdr.origin;
    out.prefill_split = hdr.prefill_split;
    out.pinned_base = false;
    out.layout = DiskLayout::Vision;
    out.geom.max_seq = hdr.max_seq;
    out.geom.num_layers = hdr.num_layers;
    out.geom.state_layers = hdr.state_layers;
    out.geom.hidden_size = hdr.hidden_size;
    out.geom.head_dim = hdr.head_dim;
    out.geom.num_kv_heads = hdr.num_kv_heads;
    out.geom.vocab_size = hdr.vocab_size;
    out.geom.gdn_dtype = hdr.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    out.geom.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.geom.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.geom.has_mtp = false;
    const std::string calc_key =
        q4_slab_snapshot_cache_key_hex_for_origin_vision(out.tokens, out.images, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision filename/token/image key mismatch in '" +
                                 path + "'");
    }
    return out;
}

// Lightweight strict metadata parse for Q4SVD1 vision delta entries: validates the vision delta
// header (including header CRC), exact file size, image metadata block + image CRC, tokens and
// filename key = SHA-256(vision domain, tokens, image keys). Full payload CRC is verified when the
// entry is loaded.
inline DiskMeta read_disk_vision_delta_meta(const std::string& path, const std::string& expected_key_hex) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path.c_str(), O_RDONLY);
    if (g.fd < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache cannot open '" + path + "': " + std::strerror(errno));
    }
    const Q4SlabVisionDeltaMeta meta = read_q4_slab_vision_delta_meta_from_fd(g.fd, path);
    const Q4SlabVisionDeltaHeader& hdr = meta.header;
    DiskMeta out;
    out.tokens = meta.tokens;
    out.images = meta.images;
    out.file_bytes = hdr.file_bytes;
    out.payload_bytes = hdr.payload_bytes; out.payload_crc = hdr.payload_crc;
    out.origin = hdr.origin;
    out.prefill_split = hdr.prefill_split;
    out.pinned_base = false;
    out.layout = DiskLayout::VisionDelta;
    out.parent_key = sha256_hex(hdr.parent_key);
    out.parent_token_count = hdr.parent_token_count;
    out.parent_origin = hdr.parent_origin;
    out.parent_prefill_split = hdr.parent_prefill_split;
    out.parent_pinned_base = hdr.parent_pinned_base;
    out.shared_full_blocks = hdr.shared_full_blocks;
    out.chain_depth = hdr.chain_depth;
    out.geom.max_seq = hdr.max_seq;
    out.geom.num_layers = hdr.num_layers;
    out.geom.state_layers = hdr.state_layers;
    out.geom.hidden_size = hdr.hidden_size;
    out.geom.head_dim = hdr.head_dim;
    out.geom.num_kv_heads = hdr.num_kv_heads;
    out.geom.vocab_size = hdr.vocab_size;
    out.geom.gdn_dtype = hdr.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    out.geom.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.geom.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.geom.has_mtp = false;
    const std::string calc_key =
        q4_slab_snapshot_cache_key_hex_for_origin_vision(out.tokens, out.images, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error(
            "Fail-closed: slab snapshot cache vision delta filename/token/image key mismatch in '" + path + "'");
    }
    if (out.parent_key == expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent key equals own key in '" +
                                 path + "'");
    }
    return out;
}

inline Q4SlabDiskGeometry geom_from_snapshot(const Q4SlabSnapshot& s) {
    Q4SlabDiskGeometry g;
    g.max_seq = s.max_seq;
    g.num_layers = s.num_layers;
    g.state_layers = s.state_layers;
    g.hidden_size = s.hidden_size;
    g.head_dim = s.head_dim;
    g.num_kv_heads = s.num_kv_heads;
    g.vocab_size = s.vocab_size;
    g.gdn_dtype = s.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    g.kv_k_quant_wire = s.kv_k_quant_wire;
    g.kv_v_quant_wire = s.kv_v_quant_wire;
    g.has_mtp = s.has_mtp;
    return g;
}

inline Q4SlabDiskGeometry geom_from_delta_header(const Q4SlabDeltaHeader& h) {
    Q4SlabDiskGeometry g;
    g.max_seq = h.max_seq;
    g.num_layers = h.num_layers;
    g.state_layers = h.state_layers;
    g.hidden_size = h.hidden_size;
    g.head_dim = h.head_dim;
    g.num_kv_heads = h.num_kv_heads;
    g.vocab_size = h.vocab_size;
    g.gdn_dtype = h.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    g.kv_k_quant_wire = h.kv_k_quant_wire;
    g.kv_v_quant_wire = h.kv_v_quant_wire;
    g.has_mtp = false;
    return g;
}

inline Q4SlabDiskGeometry geom_from_vision_delta_header(const Q4SlabVisionDeltaHeader& h) {
    Q4SlabDiskGeometry g;
    g.max_seq = h.max_seq;
    g.num_layers = h.num_layers;
    g.state_layers = h.state_layers;
    g.hidden_size = h.hidden_size;
    g.head_dim = h.head_dim;
    g.num_kv_heads = h.num_kv_heads;
    g.vocab_size = h.vocab_size;
    g.gdn_dtype = h.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    g.kv_k_quant_wire = h.kv_k_quant_wire;
    g.kv_v_quant_wire = h.kv_v_quant_wire;
    g.has_mtp = false;
    return g;
}

inline std::string snapshot_cache_key_hex_for_snapshot(const Q4SlabSnapshot& s) {
    if (!s.images.empty()) {
        return q4_slab_snapshot_cache_key_hex_for_origin_vision(s.tokens, s.images, s.origin);
    }
    return q4_slab_snapshot_cache_key_hex_for_origin(s.tokens, s.origin);
}

inline bool snapshot_images_equal(const std::vector<Qwen4ImageKey>& a,
                                  const std::vector<Qwen4ImageKey>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

inline bool snapshot_images_fit_prefix(const std::vector<Qwen4ImageKey>& images, int prefix_len) {
    if (prefix_len < 0) return false;
    for (const auto& k : images) {
        if (k.prompt_pos < 0 || k.num_tokens <= 0) return false;
        if (static_cast<long long>(k.prompt_pos) + static_cast<long long>(k.num_tokens) >
            static_cast<long long>(prefix_len)) {
            return false;
        }
    }
    return true;
}

inline void validate_layout_and_images(DiskLayout layout, bool pinned_base,
                                       const std::vector<Qwen4ImageKey>& images,
                                       const std::string& path) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache layout/image metadata mismatch (" + why +
                                 ") in '" + path + "'");
    };
    if (disk_layout_is_vision(layout)) {
        if (images.empty()) fail("vision entry has no images");
        if (pinned_base) fail("vision entry marked pinned");
    } else {
        if (!images.empty()) fail("non-vision entry carries images");
    }
    if (disk_layout_is_delta(layout) && pinned_base) fail("delta entry marked pinned");
}

inline void validate_delta_header_against_node(const Q4SlabDeltaHeader& h, const DeltaChainNode& n,
                                               const std::string& path) {
    const std::string pkey = sha256_hex(h.parent_key);
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta header mismatch (" + why + ") in '" +
                                 path + "'");
    };
    if (n.layout != DiskLayout::Delta) fail("entry layout");
    if (!n.images.empty()) fail("delta entry carries images");
    if (n.pinned_base) fail("delta entry pinned");
    if (h.token_count != static_cast<int>(n.token_count)) fail("token count");
    if (h.origin != n.origin || h.prefill_split != n.prefill_split) fail("origin/split");
    if (h.file_bytes != n.file_bytes) fail("file bytes");
    if (!(geom_from_delta_header(h) == n.geom)) fail("geometry");
    if (pkey != n.parent_key) fail("parent key");
    if (pkey == n.key_hex) fail("self-parent");
    if (h.parent_token_count != n.parent_token_count || h.parent_origin != n.parent_origin ||
        h.parent_prefill_split != n.parent_prefill_split ||
        h.parent_pinned_base != n.parent_pinned_base) {
        fail("parent metadata");
    }
    if (h.shared_full_blocks != n.shared_full_blocks || h.chain_depth != n.chain_depth) {
        fail("shared blocks/depth");
    }
}

inline void validate_vision_delta_header_against_node(const Q4SlabVisionDeltaHeader& h,
                                                      const DeltaChainNode& n,
                                                      const std::string& path) {
    const std::string pkey = sha256_hex(h.parent_key);
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta header mismatch (" + why +
                                 ") in '" + path + "'");
    };
    if (n.layout != DiskLayout::VisionDelta) fail("entry layout");
    if (n.images.empty()) fail("vision delta entry has no images");
    if (n.pinned_base) fail("vision delta entry pinned");
    if (h.token_count != static_cast<int>(n.token_count)) fail("token count");
    if (h.origin != n.origin || h.prefill_split != n.prefill_split) fail("origin/split");
    if (h.prefill_split != 0) fail("prefill_split");
    if (h.file_bytes != n.file_bytes) fail("file bytes");
    if (!(geom_from_vision_delta_header(h) == n.geom)) fail("geometry");
    if (h.image_count != n.images.size() ||
        h.images_bytes != n.images.size() * slab_snapshot_detail::kQ4SlabVisionImageKeyWireBytes) {
        fail("image metadata count/bytes");
    }
    if (h.parent_image_count != h.image_count || h.parent_images_bytes != h.images_bytes) {
        fail("parent image metadata");
    }
    if (!h.parent_images_equal) fail("parent images equality flag");
    if (h.parent_images_crc != slab_snapshot_detail::vision_snapshot_images_crc(n.images)) {
        fail("parent image metadata CRC");
    }
    if (pkey != n.parent_key) fail("parent key");
    if (pkey == n.key_hex) fail("self-parent");
    if (h.parent_token_count != n.parent_token_count || h.parent_origin != n.parent_origin ||
        h.parent_prefill_split != n.parent_prefill_split ||
        h.parent_pinned_base != n.parent_pinned_base) {
        fail("parent metadata");
    }
    if (h.shared_full_blocks != n.shared_full_blocks || h.chain_depth != n.chain_depth) {
        fail("shared blocks/depth");
    }
}

inline bool tokens_strict_prefix(const std::vector<int32_t>& parent,
                                  const std::vector<int32_t>& child) {
    return !parent.empty() && parent.size() < child.size() &&
           std::memcmp(parent.data(), child.data(), parent.size() * sizeof(int32_t)) == 0;
}

inline void validate_delta_parent_link_fields(const DeltaChainNode& child, const DeltaChainNode& parent,
                                              const std::string& path) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid delta parent link (" + why +
                                 ") in '" + path + "'");
    };
    if (child.layout != DiskLayout::Delta) fail("child not delta");
    if (!child.images.empty()) fail("child delta carries images");
    if (disk_layout_is_vision(parent.layout) || !parent.images.empty()) fail("vision parent in delta chain");
    if (child.key_hex == parent.key_hex) fail("self parent");
    if (child.parent_key != parent.key_hex) fail("parent key");
    if (!(child.geom == parent.geom)) fail("geometry mismatch");
    if (child.origin != parent.origin || child.prefill_split != parent.prefill_split) {
        fail("origin/split mismatch");
    }
    if (child.parent_origin != parent.origin ||
        child.parent_prefill_split != parent.prefill_split ||
        child.parent_pinned_base != parent.pinned_base) {
        fail("parent metadata mismatch");
    }
    if (child.parent_token_count != parent.token_count || parent.token_count == 0 ||
        parent.token_count >= child.token_count) {
        fail("parent token count");
    }
    const uint32_t shared = parent.token_count / Q4CowBuf::kBlockTokens;
    if (shared == 0 || child.shared_full_blocks != shared) fail("shared_full_blocks");
    if (parent.layout == DiskLayout::Full) {
        if (parent.chain_depth != 0) fail("full parent depth");
    } else if (parent.layout == DiskLayout::Delta) {
        if (parent.chain_depth == 0) fail("delta parent depth");
    } else {
        fail("parent layout in delta chain");
    }
    if (child.chain_depth != parent.chain_depth + 1) fail("chain depth");
}

inline void validate_vision_delta_parent_link_fields(const DeltaChainNode& child,
                                                      const DeltaChainNode& parent,
                                                      const std::string& path) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid vision delta parent link (" + why +
                                 ") in '" + path + "'");
    };
    if (child.layout != DiskLayout::VisionDelta) fail("child not vision delta");
    if (child.images.empty()) fail("child vision delta has no images");
    if (!disk_layout_is_vision(parent.layout)) fail("non-vision parent in vision delta chain");
    if (parent.images.empty()) fail("vision parent has no images");
    if (!snapshot_images_equal(child.images, parent.images)) fail("image metadata mismatch");
    if (child.pinned_base || parent.pinned_base) fail("pinned vision entry");
    if (child.key_hex == parent.key_hex) fail("self parent");
    if (child.parent_key != parent.key_hex) fail("parent key");
    if (!(child.geom == parent.geom)) fail("geometry mismatch");
    if (child.origin != parent.origin || child.prefill_split != parent.prefill_split ||
        child.prefill_split != 0 || parent.prefill_split != 0) {
        fail("origin/split mismatch");
    }
    if (child.parent_origin != parent.origin ||
        child.parent_prefill_split != parent.prefill_split ||
        child.parent_pinned_base != parent.pinned_base) {
        fail("parent metadata mismatch");
    }
    if (child.parent_token_count != parent.token_count || parent.token_count == 0 ||
        parent.token_count >= child.token_count) {
        fail("parent token count");
    }
    const uint32_t shared = std::min(parent.token_count / Q4CowBuf::kBlockTokens,
                                     child.token_count / Q4CowBuf::kBlockTokens);
    if (shared == 0 || child.shared_full_blocks != shared) fail("shared_full_blocks");
    if (parent.layout == DiskLayout::Vision) {
        if (parent.chain_depth != 0) fail("full vision parent depth");
    } else if (parent.layout == DiskLayout::VisionDelta) {
        if (parent.chain_depth == 0) fail("vision delta parent depth");
    } else {
        fail("parent layout in vision delta chain");
    }
    if (child.chain_depth != parent.chain_depth + 1) fail("chain depth");
}

inline void validate_snapshot_against_node(const Q4SlabSnapshot& s, const DeltaChainNode& n,
                                           const std::vector<int32_t>* expected_tokens,
                                           const std::string& path) {
    q4_slab_snapshot_cache_validate(s);
    validate_layout_and_images(n.layout, n.pinned_base, n.images, path);
    if (s.tokens.size() != n.token_count) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + path + "'");
    }
    if (expected_tokens != nullptr && s.tokens != *expected_tokens) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + path + "'");
    }
    if (!snapshot_images_equal(s.images, n.images)) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk image metadata mismatch in '" + path + "'");
    }
    if (disk_layout_is_vision(n.layout) != !s.images.empty()) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk layout/image mismatch in '" + path + "'");
    }
    if (s.origin != n.origin || s.prefill_split != n.prefill_split || s.pinned_base != n.pinned_base) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata mismatch in '" + path + "'");
    }
    if (disk_layout_is_delta(n.layout) && (s.pinned_base || n.pinned_base)) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta entry pinned metadata mismatch in '" + path + "'");
    }
    if (!(geom_from_snapshot(s) == n.geom)) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk geometry mismatch in '" + path + "'");
    }
    if (snapshot_cache_key_hex_for_snapshot(s) != n.key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + path + "'");
    }
}

inline std::shared_ptr<Q4SlabSnapshot> load_full_node(const DeltaChainNode& n,
                                                      const std::vector<int32_t>* expected_tokens) {
    if (n.layout == DiskLayout::Vision) {
        auto snap = std::make_shared<Q4SlabSnapshot>(load_q4_slab_snapshot_vision_from_fd(n.fd, n.path));
        validate_snapshot_against_node(*snap, n, expected_tokens, n.path);
        return snap;
    }
    if (n.layout != DiskLayout::Full) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta chain missing full root for key " +
                                 n.key_hex);
    }
    auto snap = std::make_shared<Q4SlabSnapshot>(load_q4_slab_snapshot_from_fd(n.fd, n.path));
    validate_snapshot_against_node(*snap, n, expected_tokens, n.path);
    return snap;
}

inline std::shared_ptr<Q4SlabSnapshot> load_delta_node(const DeltaChainNode& n,
                                                       const std::shared_ptr<Q4SlabSnapshot>& parent,
                                                       const std::vector<int32_t>* expected_tokens) {
    if (n.layout != DiskLayout::Delta) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta chain expected delta node " +
                                 n.key_hex);
    }
    const Q4SlabDeltaHeader hdr = read_q4_slab_delta_header_from_fd(n.fd, n.path);
    validate_delta_header_against_node(hdr, n, n.path);
    if (!parent->images.empty()) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta parent carries vision images in '" +
                                 n.path + "'");
    }
    const Sha256Digest pdigest =
        q4_slab_snapshot_cache_key_for_origin(parent->tokens.data(), (int)parent->tokens.size(),
                                              parent->origin);
    if (pdigest != hdr.parent_key) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta parent key mismatch in '" + n.path + "'");
    }
    if (sha256_hex(pdigest) != n.parent_key) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta parent catalog key mismatch in '" +
                                 n.path + "'");
    }
    auto child = std::make_shared<Q4SlabSnapshot>(
        load_q4_slab_snapshot_delta_from_fd(n.fd, n.path, *parent));
    validate_snapshot_against_node(*child, n, expected_tokens, n.path);
    return child;
}

inline std::shared_ptr<Q4SlabSnapshot> load_vision_delta_node(
        const DeltaChainNode& n, const std::shared_ptr<Q4SlabSnapshot>& parent,
        const std::vector<int32_t>* expected_tokens) {
    if (n.layout != DiskLayout::VisionDelta) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta chain expected delta node " +
                                 n.key_hex);
    }
    const Q4SlabVisionDeltaHeader hdr = read_q4_slab_vision_delta_header_from_fd(n.fd, n.path);
    validate_vision_delta_header_against_node(hdr, n, n.path);
    if (!parent || parent->images.empty()) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent has no image metadata in '" +
                                 n.path + "'");
    }
    if (!snapshot_images_equal(parent->images, n.images)) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent image metadata mismatch in '" +
                                 n.path + "'");
    }
    const Sha256Digest pdigest =
        q4_slab_snapshot_cache_key_for_origin_vision(parent->tokens.data(),
                                                     static_cast<int>(parent->tokens.size()),
                                                     parent->images, parent->origin);
    if (pdigest != hdr.parent_key) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent key mismatch in '" +
                                 n.path + "'");
    }
    if (sha256_hex(pdigest) != n.parent_key) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent catalog key mismatch in '" +
                                 n.path + "'");
    }
    auto child = std::make_shared<Q4SlabSnapshot>(
        load_q4_slab_snapshot_vision_delta_from_fd(n.fd, n.path, *parent));
    validate_snapshot_against_node(*child, n, expected_tokens, n.path);
    return child;
}

inline void close_chain_fds(std::vector<DeltaChainNode>& chain) {
    for (auto& n : chain) {
        if (n.fd >= 0) {
            ::close(n.fd);
            n.fd = -1;
        }
    }
}

inline void load_disk_snapshot_for_ticket(DiskLoadTicketState& st) {
    const auto t0 = std::chrono::steady_clock::now();
    std::shared_ptr<Q4SlabSnapshot> snap;
    std::exception_ptr err;
    try {
        if (st.test_hook) st.test_hook();
        if (st.chain.empty()) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk load has empty chain");
        }
        const bool vision_target = st.chain[0].layout == DiskLayout::VisionDelta;
        const bool vision_root_target = disk_layout_is_vision(st.chain[0].layout);
        std::shared_ptr<Q4SlabSnapshot> base;
        int delta_end = (int)st.chain.size() - 1;
        if (st.resident_base) {
            if (st.chain.empty() || !slab_snapshot_cache_detail::disk_layout_is_delta(st.chain[0].layout)) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache resident delta parent without delta child");
            }
            q4_slab_snapshot_cache_validate(*st.resident_base);
            if (st.resident_base_key.empty() ||
                snapshot_cache_key_hex_for_snapshot(*st.resident_base) != st.resident_base_key) {
                throw std::runtime_error("Fail-closed: slab snapshot cache resident delta parent key mismatch");
            }
            if (vision_target) {
                if (st.resident_base->images.empty() ||
                    !snapshot_images_equal(st.resident_base->images, st.info.images)) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache resident vision delta parent metadata mismatch");
                }
            } else if (!st.resident_base->images.empty()) {
                throw std::runtime_error("Fail-closed: slab snapshot cache resident delta parent carries vision images");
            }
            base = st.resident_base;
        } else {
            const DeltaChainNode& root = st.chain.back();
            if (st.chain.size() == 1) {
                if (root.layout != DiskLayout::Full && root.layout != DiskLayout::Vision) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache delta chain has no full root (cycle/orphan)");
                }
                if (disk_layout_is_vision(root.layout) != vision_root_target) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache mixed vision delta chain");
                }
                base = load_full_node(root, &st.info.tokens);
                delta_end = -1;
            } else {
                if (vision_target) {
                    if (root.layout != DiskLayout::Vision) {
                        throw std::runtime_error(
                            "Fail-closed: slab snapshot cache vision delta chain has no full vision root");
                    }
                } else if (root.layout != DiskLayout::Full) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache delta chain has no full root (cycle/orphan)");
                }
                base = load_full_node(root, nullptr);
                delta_end = (int)st.chain.size() - 2;
            }
        }
        for (int i = delta_end; i >= 0; --i) {
            const DeltaChainNode& node = st.chain[(size_t)i];
            const std::vector<int32_t>* expected_tokens = (i == 0) ? &st.info.tokens : nullptr;
            if (vision_target) {
                if (node.layout != DiskLayout::VisionDelta) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache mixed vision delta chain node");
                }
                base = load_vision_delta_node(node, base, expected_tokens);
            } else {
                if (node.layout != DiskLayout::Delta) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache mixed delta chain node");
                }
                base = load_delta_node(node, base, expected_tokens);
            }
        }
        q4_slab_snapshot_cache_validate(*base);
        if (base->tokens != st.info.tokens) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + st.path + "'");
        }
        if (base->origin != st.info.origin || base->prefill_split != st.info.prefill_split ||
            base->pinned_base != st.info.pinned_base) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata mismatch in '" + st.path + "'");
        }
        if (!snapshot_images_equal(base->images, st.info.images)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk image metadata mismatch in '" + st.path + "'");
        }
        if (snapshot_cache_key_hex_for_snapshot(*base) != st.info.key_hex) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + st.path + "'");
        }
        snap = std::move(base);
    } catch (...) {
        err = std::current_exception();
    }
    const auto t1 = std::chrono::steady_clock::now();
    close_chain_fds(st.chain);
    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        st.snap = std::move(snap);
        st.error = std::move(err);
        st.done = true;
    }
    st.cv.notify_all();
}

} // namespace slab_snapshot_cache_detail
} // namespace xe2
#include "qwen4_slab_snapshot_cache_identity.hpp"
namespace xe2 {
// ---------------------------------------------------------------------------
// Manager branch planner (host-only, CPU-testable)
// ---------------------------------------------------------------------------
// Priority (keeps the current live-suffix fastest path first):
//   1. ExactSnapshot: an exact cached snapshot for this prompt exists (restore, no suffix).
//   2. LiveSuffix: active healthy slab state whose token_history is a strict prefix of the prompt.
//   3. RestoreSnapshot: longest cached strict prefix (>= min_prefix_tokens) restored, suffix via M=1.
//      For a pinned system-base match with a suffix longer than max_m1_suffix (>0), branch 4 is
//      chosen instead so the suffix is prefilled batched with cold-system-split chunking parity.
//   4. BaselinePrefillFromSnapshot: restore the cached system base into the baseline engine and
//      prefill only the suffix batched, capture the final snapshot, then decode via slab.
//   5. BaselinePrefill: full baseline prefill/capture/swap.
// `cached_prefix_len` is the already-matched longest cached strict prefix length from the cache; when
// `cached_prefix_tokens` is non-null it is re-checked strictly here (fail closed to no prefix).
// System-base policy is consulted only when `system_map_enabled`, the matched prefix is a system base
// captured at `system_split` (`cached_prefix_is_system_base`, split matches), and max_m1_suffix > 0.
enum class Q4SlabCacheBranch : uint8_t {
    ExactSnapshot = 0,
    LiveSuffix = 1,
    RestoreSnapshot = 2,
    BaselinePrefill = 3,
    BaselinePrefillFromSnapshot = 4,
};

struct Q4SlabCacheBranchPlan {
    Q4SlabCacheBranch branch = Q4SlabCacheBranch::BaselinePrefill;
    int prefix_tokens = 0;
    int suffix_tokens = 0;
    bool operator==(const Q4SlabCacheBranchPlan&) const = default;
};

struct Q4SlabCacheBranchInput {
    const int32_t* prompt = nullptr;
    int n_prompt = 0;
    bool exact_snapshot = false;
    bool slab_active = false;
    bool graph_poisoned = false;
    int valid_tokens = 0;
    const int32_t* token_history = nullptr;
    int token_history_len = 0;
    int cached_prefix_len = 0;
    const int32_t* cached_prefix_tokens = nullptr;
    int min_prefix_tokens = 1;
    // System-base policy (opt-in; all false/0 preserves the legacy planner behavior).
    bool system_map_enabled = false;
    bool cached_prefix_is_system_base = false;
    int cached_prefix_split = 0;
    int system_split = 0;
    int max_m1_suffix = 0; // 0 = unlimited
};

// A request is eligible for pinned system-base capture/branching only when the 64-aligned system
// split is a usable sparse-slab position (>= first_sparse_pos) and a strict prefix of the prompt.
inline bool q4_slab_system_base_request_eligible(bool system_map_enabled, int req_split, int n_prompt,
                                                 int first_sparse_pos) {
    return system_map_enabled && req_split > 0 && (req_split & 63) == 0 &&
           req_split >= first_sparse_pos && req_split < n_prompt;
}

// Cold system-split prefill chunk length for a chunk starting at `pos` with max length `limit`.
// Matches Tier2CheckpointPlan::clamp_chunk_end: the chunk ends exactly at split_at when split_at
// falls inside (pos, pos + limit].
inline int q4_slab_system_split_chunk_len(int pos, int limit, int split_at) {
    if (limit <= 0) return 0;
    return (split_at > pos && pos + limit > split_at) ? (split_at - pos) : limit;
}

inline Q4SlabCacheBranchPlan q4_slab_select_cache_branch(const Q4SlabCacheBranchInput& in) {
    if (in.prompt == nullptr || in.n_prompt <= 0) {
        return {Q4SlabCacheBranch::BaselinePrefill, 0, std::max(0, in.n_prompt)};
    }
    const int min_prefix = std::max(1, in.min_prefix_tokens);
    if (in.exact_snapshot) {
        return {Q4SlabCacheBranch::ExactSnapshot, in.n_prompt, 0};
    }
    if (in.slab_active && !in.graph_poisoned && in.valid_tokens >= min_prefix &&
        in.token_history != nullptr && in.token_history_len == in.valid_tokens &&
        in.valid_tokens < in.n_prompt &&
        q4_slab_strict_prefix_match(in.prompt, in.n_prompt, in.token_history, in.valid_tokens)) {
        return {Q4SlabCacheBranch::LiveSuffix, in.valid_tokens, in.n_prompt - in.valid_tokens};
    }
    if (in.cached_prefix_len >= min_prefix && in.cached_prefix_len < in.n_prompt) {
        bool ok = true;
        if (in.cached_prefix_tokens != nullptr) {
            ok = q4_slab_strict_prefix_match(in.prompt, in.n_prompt, in.cached_prefix_tokens, in.cached_prefix_len);
        }
        if (ok) {
            const int suffix = in.n_prompt - in.cached_prefix_len;
            const bool system_base_long_suffix =
                in.system_map_enabled && in.cached_prefix_is_system_base &&
                in.system_split > 0 && in.cached_prefix_split == in.system_split &&
                in.max_m1_suffix > 0 && suffix > in.max_m1_suffix;
            if (system_base_long_suffix) {
                return {Q4SlabCacheBranch::BaselinePrefillFromSnapshot, in.cached_prefix_len, suffix};
            }
            return {Q4SlabCacheBranch::RestoreSnapshot, in.cached_prefix_len, suffix};
        }
    }
    return {Q4SlabCacheBranch::BaselinePrefill, 0, in.n_prompt};
}

// ---------------------------------------------------------------------------
// Bounded in-memory LRU + optional Q4SL131K v1 disk tier
// ---------------------------------------------------------------------------
class Q4SlabSnapshotCache {
public:
    using DiskLoadInfo = slab_snapshot_cache_detail::DiskLoadInfo;

    struct PrefixMatch {
        std::shared_ptr<Q4SlabSnapshot> snapshot;
        int prefix_len = 0;
        Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
        int prefill_split = 0;
        bool pinned_base = false;
        std::vector<Qwen4ImageKey> images;
        bool memory = false; // hit came from RAM (not loaded from the disk catalog)
    };

    // Catalog-only lookup result: a memory hit is returned immediately via `snapshot`; a disk hit
    // returns its descriptor metadata plus an already-open fd (opened under the cache mutex so the
    // inode stays pinned against unlink/rename eviction races). No payload bytes are read here.
    // Move-only: the destructor closes the owned fd if start_load() is not called.
    struct Preview {
        std::shared_ptr<Q4SlabSnapshot> snapshot; // memory hit (null for a disk match)
        int prefix_len = 0;
        Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
        bool disk_match = false;
        std::string key_hex;
        std::string filename;
        std::vector<int32_t> tokens;
        std::vector<Qwen4ImageKey> images;
        int prefill_split = 0;
        bool pinned_base = false;
        uint64_t file_bytes = 0;
        slab_snapshot_cache_detail::DiskLayout layout = slab_snapshot_cache_detail::DiskLayout::Full;
        std::string parent_key;
        uint32_t parent_token_count = 0;
        Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
        int parent_prefill_split = 0;
        bool parent_pinned_base = false;
        uint32_t shared_full_blocks = 0;
        uint32_t chain_depth = 0;
        slab_snapshot_cache_detail::Q4SlabDiskGeometry geom;

        Preview() = default;
        Preview(Preview&& o) noexcept { *this = std::move(o); }
        Preview& operator=(Preview&& o) noexcept {
            if (this != &o) {
                if (fd_ >= 0) ::close(fd_);
                snapshot = std::move(o.snapshot);
                prefix_len = o.prefix_len;
                origin = o.origin;
                disk_match = o.disk_match;
                key_hex = std::move(o.key_hex);
                filename = std::move(o.filename);
                tokens = std::move(o.tokens);
                images = std::move(o.images);
                prefill_split = o.prefill_split;
                pinned_base = o.pinned_base;
                file_bytes = o.file_bytes;
                layout = o.layout;
                parent_key = std::move(o.parent_key);
                parent_token_count = o.parent_token_count;
                parent_origin = o.parent_origin;
                parent_prefill_split = o.parent_prefill_split;
                parent_pinned_base = o.parent_pinned_base;
                shared_full_blocks = o.shared_full_blocks;
                chain_depth = o.chain_depth;
                geom = o.geom;
                fd_ = o.fd_;
                o.fd_ = -1;
            }
            return *this;
        }
        Preview(const Preview&) = delete;
        Preview& operator=(const Preview&) = delete;
        ~Preview() { if (fd_ >= 0) ::close(fd_); }

        bool memory_hit() const { return snapshot != nullptr; }
        bool has_disk_match() const { return disk_match; }
        bool matched() const { return snapshot != nullptr || disk_match; }
        bool has_open_fd() const { return fd_ >= 0; }
        bool delta_layout() const {
            return slab_snapshot_cache_detail::disk_layout_is_delta(layout);
        }
        bool vision_layout() const {
            return slab_snapshot_cache_detail::disk_layout_is_vision(layout);
        }
        bool vision_delta_layout() const {
            return layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta;
        }

    private:
        friend class Q4SlabSnapshotCache;
        int fd_ = -1;
    };

    class DiskLoadTicket {
    public:
        DiskLoadTicket() = default;
        DiskLoadTicket(DiskLoadTicket&&) noexcept = default;
        DiskLoadTicket& operator=(DiskLoadTicket&&) noexcept = default;
        DiskLoadTicket(const DiskLoadTicket&) = delete;
        DiskLoadTicket& operator=(const DiskLoadTicket&) = delete;
        ~DiskLoadTicket() = default;

        bool valid() const { return state_ != nullptr; }
        const DiskLoadInfo& info() const;
        double disk_load_ms() const;
        // Blocks until the background load/validation finishes, then promotes the validated snapshot
        // into the memory cache once (existing P1 dedup/accounting/LRU/pinned semantics) and returns
        // it. Failures (corrupt/truncated/CRC/metadata mismatches) rethrow fail-closed. Idempotent:
        // repeated/concurrent wait() calls return the same promoted snapshot.
        std::shared_ptr<Q4SlabSnapshot> wait();

    private:
        friend class Q4SlabSnapshotCache;
        explicit DiskLoadTicket(std::shared_ptr<slab_snapshot_cache_detail::DiskLoadTicketState> state)
            : state_(std::move(state)) {}
        std::shared_ptr<slab_snapshot_cache_detail::DiskLoadTicketState> state_;
    };

    explicit Q4SlabSnapshotCache(Q4SlabSnapshotCacheConfig cfg) : cfg_(std::move(cfg)) {
        if (!cfg_.enabled) {
            throw std::runtime_error("Fail-closed: slab snapshot cache constructed disabled");
        }
        if (cfg_.max_entries <= 0 || cfg_.max_bytes == 0) {
            throw std::runtime_error("Fail-closed: slab snapshot cache memory budget must be positive");
        }
        if (cfg_.system_map < 0 || cfg_.system_map > kQ4SlabCacheSystemMapMax) {
            throw std::runtime_error("Fail-closed: slab snapshot cache system_map must be in [0, 256]");
        }
        if (cfg_.max_m1_suffix < 0 || cfg_.max_m1_suffix > kQ4SlabCacheMaxM1SuffixLimit) {
            throw std::runtime_error("Fail-closed: slab snapshot cache max_m1_suffix must be in [0, 65536]");
        }
        if (cfg_.system_map == 0 && cfg_.max_m1_suffix != 0) {
            throw std::runtime_error("Fail-closed: slab snapshot cache max_m1_suffix requires system_map > 0");
        }
        if (cfg_.delta_max_depth < 1 || cfg_.delta_max_depth > kQ4SlabCacheDeltaMaxDepthLimit) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta_max_depth must be in [1, 16]");
        }
        if (!cfg_.delta_enabled && cfg_.delta_max_depth != kQ4SlabCacheDeltaMaxDepthDefault) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta_max_depth requires delta_enabled");
        }
        if (!cfg_.dir.empty()) {
            if (!std::filesystem::path(cfg_.dir).is_absolute()) {
                throw std::runtime_error("Fail-closed: slab snapshot cache dir must be absolute");
            }
            if (cfg_.disk_max_entries <= 0 || cfg_.disk_max_bytes == 0) {
                throw std::runtime_error("Fail-closed: slab snapshot cache disk budget must be positive");
            }
            cfg_.dir = std::filesystem::path(cfg_.dir).lexically_normal().string();
            open_disk();
            if (cfg_.async_disk_write) start_worker();
        }
    }

    ~Q4SlabSnapshotCache() {
        if (alive_) alive_->alive.store(false, std::memory_order_release);
        stop_worker();
    }

    Q4SlabSnapshotCache(const Q4SlabSnapshotCache&) = delete;
    Q4SlabSnapshotCache& operator=(const Q4SlabSnapshotCache&) = delete;

    const Q4SlabSnapshotCacheConfig& config() const { return cfg_; }

    size_t memory_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return mem_lru_.size();
    }
    size_t memory_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return mem_bytes_;
    }
    size_t disk_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return disk_.size();
    }
    size_t disk_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return disk_bytes_;
    }
    size_t pinned_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pinned_count_;
    }
    size_t disk_pinned_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return disk_pinned_count_;
    }
    uint64_t system_map_hits() const {
        std::lock_guard<std::mutex> lk(mu_);
        return system_map_hits_;
    }
    uint64_t system_map_stores() const {
        std::lock_guard<std::mutex> lk(mu_);
        return system_map_stores_;
    }
    bool delta_enabled() const { return cfg_.delta_enabled; }
    int delta_max_depth() const { return cfg_.delta_max_depth; }
    bool vision_cache_enabled() const { return cfg_.vision_cache; }
    size_t disk_full_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Full) ++n;
        }
        return n;
    }
    size_t disk_delta_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Delta) ++n;
        }
        return n;
    }
    size_t disk_full_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Full) n += (size_t)kv.second.file_bytes;
        }
        return n;
    }
    size_t disk_delta_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Delta) n += (size_t)kv.second.file_bytes;
        }
        return n;
    }
    uint64_t full_disk_writes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return full_disk_writes_;
    }
    uint64_t delta_disk_writes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return delta_disk_writes_;
    }
    uint64_t delta_fallbacks() const {
        std::lock_guard<std::mutex> lk(mu_);
        return delta_fallbacks_;
    }
    uint64_t unchanged_disk_skips() const { std::lock_guard<std::mutex> lk(mu_); return unchanged_disk_skips_; }
    // Total vision entries/bytes include both full .q4sv and delta .q4svd entries; the full/delta
    // breakdown getters isolate the two layouts.
    size_t disk_vision_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (slab_snapshot_cache_detail::disk_layout_is_vision(kv.second.layout)) ++n;
        }
        return n;
    }
    size_t disk_vision_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (slab_snapshot_cache_detail::disk_layout_is_vision(kv.second.layout)) {
                n += (size_t)kv.second.file_bytes;
            }
        }
        return n;
    }
    size_t disk_vision_full_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Vision) ++n;
        }
        return n;
    }
    size_t disk_vision_delta_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) ++n;
        }
        return n;
    }
    size_t disk_vision_full_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
                n += (size_t)kv.second.file_bytes;
            }
        }
        return n;
    }
    size_t disk_vision_delta_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) {
            if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
                n += (size_t)kv.second.file_bytes;
            }
        }
        return n;
    }
    uint64_t vision_disk_writes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return vision_disk_writes_;
    }
    uint64_t vision_full_disk_writes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return vision_full_disk_writes_;
    }
    uint64_t vision_delta_disk_writes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return vision_delta_disk_writes_;
    }
    uint64_t vision_delta_fallbacks() const {
        std::lock_guard<std::mutex> lk(mu_);
        return vision_delta_fallbacks_;
    }

    // Exact token-history match. Origin 0 (cold prefill) is preferred deterministically when both
    // origins hold the same token history; memory is checked before disk within each origin.
    std::shared_ptr<Q4SlabSnapshot> find_exact(const int32_t* tokens, int n) {
        if (tokens == nullptr || n <= 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        for (const Q4SlabSnapshotOrigin origin :
             {Q4SlabSnapshotOrigin::PrefillBatched, Q4SlabSnapshotOrigin::SlabSerial}) {
            const std::string key = q4_slab_snapshot_cache_key_hex_for_origin(tokens, n, origin);
            auto mit = mem_map_.find(key);
            if (mit != mem_map_.end()) {
                auto& snap = mit->second->snap;
                if (!snap->images.empty() ||
                    (int)snap->tokens.size() != n ||
                    std::memcmp(snap->tokens.data(), tokens, (size_t)n * sizeof(int32_t)) != 0) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache key collision/token mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(key);
                note_system_map_hit_locked(*snap);
                return snap;
            }
            if (!cfg_.dir.empty()) {
                auto dit = disk_.find(key);
                if (dit != disk_.end()) {
                    if (slab_snapshot_cache_detail::disk_layout_is_vision(dit->second.layout) ||
                        !dit->second.images.empty()) {
                        throw std::runtime_error("Fail-closed: slab snapshot cache key collision/vision entry");
                    }
                    auto snap = load_disk_entry_locked(key);
                    insert_memory_locked(key, snap);
                    touch_disk_locked(key);
                    note_system_map_hit_locked(*snap);
                    return snap;
                }
            }
        }
        return nullptr;
    }

    std::shared_ptr<Q4SlabSnapshot> find_exact(const std::vector<int32_t>& tokens) {
        return find_exact(tokens.data(), (int)tokens.size());
    }

    // Exact content-key lookup (used by the explicit session/branch layer): returns the immutable RAM
    // snapshot or loads the committed disk entry by key, sharing the existing LRU/dedup/budget rules.
    std::shared_ptr<Q4SlabSnapshot> find_by_key(const std::string& key_hex) {
        if (key_hex.size() != 64) {
            throw std::runtime_error("Fail-closed: slab snapshot cache invalid content key");
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto mit = mem_map_.find(key_hex);
        if (mit != mem_map_.end()) {
            auto& snap = mit->second->snap;
            if (!snap || slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(*snap) != key_hex) {
                throw std::runtime_error("Fail-closed: slab snapshot cache key/content mismatch");
            }
            touch_memory_locked(mit->second);
            touch_disk_locked(key_hex);
            note_system_map_hit_locked(*snap);
            return snap;
        }
        if (!cfg_.dir.empty()) {
            auto dit = disk_.find(key_hex);
            if (dit != disk_.end()) {
                auto snap = load_disk_entry_locked(key_hex);
                if (!snap || slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(*snap) != key_hex) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache disk key/content mismatch");
                }
                insert_memory_locked(key_hex, snap);
                touch_disk_locked(key_hex);
                note_system_map_hit_locked(*snap);
                return snap;
            }
        }
        return nullptr;
    }

    // Longest strict cached prefix (prefix_len < n_prompt, prefix_len >= min_prefix_tokens).
    // Both origins are scanned; at equal length origin 0 (cold prefill) wins deterministically.
    PrefixMatch find_longest_prefix(const int32_t* prompt, int n_prompt, int min_prefix_tokens = 1) {
        if (prompt == nullptr || n_prompt <= 0) return {};
        const int min_prefix = std::max(1, min_prefix_tokens);
        std::lock_guard<std::mutex> lk(mu_);
        struct Best {
            bool has = false;
            int len = 0;
            Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
            std::string key;
            bool in_mem = false;
        } best;
        const auto consider = [&](int len, Q4SlabSnapshotOrigin origin, const std::string& key, bool in_mem) {
            if (len < min_prefix || len >= n_prompt) return;
            bool take = false;
            if (!best.has) {
                take = true;
            } else if (len > best.len) {
                take = true;
            } else if (len == best.len) {
                if (static_cast<uint8_t>(origin) < static_cast<uint8_t>(best.origin)) {
                    take = true;
                } else if (origin == best.origin && in_mem && !best.in_mem) {
                    take = true;
                }
            }
            if (take) best = Best{true, len, origin, key, in_mem};
        };
        for (const auto& e : mem_lru_) {
            if (!e.snap->images.empty()) continue;
            const int len = (int)e.snap->tokens.size();
            if (len < min_prefix || len >= n_prompt) continue;
            if (!q4_slab_strict_prefix_match(prompt, n_prompt, e.snap->tokens.data(), len)) continue;
            consider(len, e.snap->origin, e.key_hex, true);
        }
        if (!cfg_.dir.empty()) {
            for (const auto& kv : disk_) {
                if (slab_snapshot_cache_detail::disk_layout_is_vision(kv.second.layout) ||
                    !kv.second.images.empty()) continue;
                const int len = (int)kv.second.tokens.size();
                if (len < min_prefix || len >= n_prompt) continue;
                if (!q4_slab_strict_prefix_match(prompt, n_prompt, kv.second.tokens.data(), len)) continue;
                const bool in_mem = mem_map_.find(kv.first) != mem_map_.end();
                consider(len, kv.second.origin, kv.first, in_mem);
            }
        }
        if (!best.has) return {};
        if (best.in_mem) {
            auto mit = mem_map_.find(best.key);
            if (mit != mem_map_.end()) {
                touch_memory_locked(mit->second);
                touch_disk_locked(best.key);
                auto& snap = mit->second->snap;
                note_system_map_hit_locked(*snap);
                PrefixMatch m;
                m.snapshot = snap;
                m.prefix_len = best.len;
                m.origin = snap->origin;
                m.prefill_split = snap->prefill_split;
                m.pinned_base = snap->pinned_base;
                m.images = snap->images;
                m.memory = true;
                return m;
            }
        }
        auto snap = load_disk_entry_locked(best.key);
        if ((int)snap->tokens.size() != best.len ||
            !q4_slab_strict_prefix_match(prompt, n_prompt, snap->tokens.data(), best.len)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk prefix token mismatch");
        }
        insert_memory_locked(best.key, snap);
        touch_disk_locked(best.key);
        note_system_map_hit_locked(*snap);
        PrefixMatch m;
        m.snapshot = snap;
        m.prefix_len = best.len;
        m.origin = snap->origin;
        m.prefill_split = snap->prefill_split;
        m.pinned_base = snap->pinned_base;
        m.images = snap->images;
        m.memory = false;
        return m;
    }

    // Catalog previews: identical match/tie-break rules to find_exact/find_longest_prefix, but a disk
    // hit does not read payload bytes or mutate disk/LRU/system-map hit counters yet. It opens the
    // file under the mutex and returns a descriptor + owned fd; start_load() performs the background
    // read/parse/CRC/validate and wait() promotes into memory with P1 dedup/accounting semantics.
    Preview preview_exact(const int32_t* tokens, int n) {
        if (tokens == nullptr || n <= 0) return {};
        std::lock_guard<std::mutex> lk(mu_);
        for (const Q4SlabSnapshotOrigin origin :
             {Q4SlabSnapshotOrigin::PrefillBatched, Q4SlabSnapshotOrigin::SlabSerial}) {
            const std::string key = q4_slab_snapshot_cache_key_hex_for_origin(tokens, n, origin);
            auto mit = mem_map_.find(key);
            if (mit != mem_map_.end()) {
                auto& snap = mit->second->snap;
                if (!snap->images.empty() ||
                    (int)snap->tokens.size() != n ||
                    std::memcmp(snap->tokens.data(), tokens, (size_t)n * sizeof(int32_t)) != 0) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache key collision/token mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(key);
                note_system_map_hit_locked(*snap);
                Preview p;
                p.snapshot = snap;
                p.prefix_len = n;
                p.origin = snap->origin;
                p.prefill_split = snap->prefill_split;
                p.pinned_base = snap->pinned_base;
                p.images = snap->images;
                return p;
            }
            if (!cfg_.dir.empty()) {
                auto dit = disk_.find(key);
                if (dit != disk_.end()) {
                    const DiskEntry& de = dit->second;
                    if (slab_snapshot_cache_detail::disk_layout_is_vision(de.layout) ||
                        !de.images.empty()) {
                        throw std::runtime_error("Fail-closed: slab snapshot cache disk catalog vision key collision");
                    }
                    if (de.origin != origin) {
                        throw std::runtime_error("Fail-closed: slab snapshot cache disk catalog origin mismatch");
                    }
                    if ((int)de.tokens.size() != n ||
                        std::memcmp(de.tokens.data(), tokens, (size_t)n * sizeof(int32_t)) != 0) {
                        throw std::runtime_error("Fail-closed: slab snapshot cache disk catalog key collision/token mismatch");
                    }
                    return open_disk_preview_locked(key, de, n);
                }
            }
        }
        return {};
    }

    Preview preview_exact(const std::vector<int32_t>& tokens) {
        return preview_exact(tokens.data(), (int)tokens.size());
    }

    Preview preview_longest_prefix(const int32_t* prompt, int n_prompt, int min_prefix_tokens = 1) {
        if (prompt == nullptr || n_prompt <= 0) return {};
        const int min_prefix = std::max(1, min_prefix_tokens);
        std::lock_guard<std::mutex> lk(mu_);
        struct Best {
            bool has = false;
            int len = 0;
            Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
            std::string key;
            bool in_mem = false;
        } best;
        const auto consider = [&](int len, Q4SlabSnapshotOrigin origin, const std::string& key, bool in_mem) {
            if (len < min_prefix || len >= n_prompt) return;
            bool take = false;
            if (!best.has) {
                take = true;
            } else if (len > best.len) {
                take = true;
            } else if (len == best.len) {
                if (static_cast<uint8_t>(origin) < static_cast<uint8_t>(best.origin)) {
                    take = true;
                } else if (origin == best.origin && in_mem && !best.in_mem) {
                    take = true;
                }
            }
            if (take) best = Best{true, len, origin, key, in_mem};
        };
        for (const auto& e : mem_lru_) {
            if (!e.snap->images.empty()) continue;
            const int len = (int)e.snap->tokens.size();
            if (len < min_prefix || len >= n_prompt) continue;
            if (!q4_slab_strict_prefix_match(prompt, n_prompt, e.snap->tokens.data(), len)) continue;
            consider(len, e.snap->origin, e.key_hex, true);
        }
        if (!cfg_.dir.empty()) {
            for (const auto& kv : disk_) {
                if (slab_snapshot_cache_detail::disk_layout_is_vision(kv.second.layout) ||
                    !kv.second.images.empty()) continue;
                const int len = (int)kv.second.tokens.size();
                if (len < min_prefix || len >= n_prompt) continue;
                if (!q4_slab_strict_prefix_match(prompt, n_prompt, kv.second.tokens.data(), len)) continue;
                const bool in_mem = mem_map_.find(kv.first) != mem_map_.end();
                consider(len, kv.second.origin, kv.first, in_mem);
            }
        }
        if (!best.has) return {};
        if (best.in_mem) {
            auto mit = mem_map_.find(best.key);
            if (mit != mem_map_.end()) {
                touch_memory_locked(mit->second);
                touch_disk_locked(best.key);
                auto& snap = mit->second->snap;
                note_system_map_hit_locked(*snap);
                Preview p;
                p.snapshot = snap;
                p.prefix_len = best.len;
                p.origin = snap->origin;
                p.prefill_split = snap->prefill_split;
                p.pinned_base = snap->pinned_base;
                p.images = snap->images;
                return p;
            }
        }
        auto dit = disk_.find(best.key);
        if (dit == disk_.end()) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk entry missing for key " + best.key);
        }
        if (dit->second.origin != best.origin) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk catalog origin mismatch");
        }
        return open_disk_preview_locked(best.key, dit->second, best.len);
    }

    // Image-keyed vision snapshot lookup (.q4sv). Both origins are checked with origin 0 (cold
    // baseline prefill) preferred deterministically; memory is checked before disk within each
    // origin. The caller's image keys must match the cached keys exactly.
    std::shared_ptr<Q4SlabSnapshot> find_exact_vision(const int32_t* tokens, int n,
                                                      std::span<const Qwen4ImageKey> images,
                                                      bool* from_memory = nullptr) {
        if (!cfg_.vision_cache) {
            throw std::runtime_error(
                "Fail-closed: slab vision snapshot cache is disabled (enable XE_KV_SLAB_SNAPSHOT_CACHE_VISION=1)");
        }
        if (from_memory) *from_memory = false;
        if (tokens == nullptr || n <= 0) return nullptr;
        const std::vector<Qwen4ImageKey> req_images(images.begin(), images.end());
        std::lock_guard<std::mutex> lk(mu_);
        for (const Q4SlabSnapshotOrigin origin :
             {Q4SlabSnapshotOrigin::PrefillBatched, Q4SlabSnapshotOrigin::SlabSerial}) {
            const std::string key =
                q4_slab_snapshot_cache_key_hex_for_origin_vision(tokens, n, req_images, origin);
            auto mit = mem_map_.find(key);
            if (mit != mem_map_.end()) {
                auto& snap = mit->second->snap;
                if (snap->tokens.size() != static_cast<size_t>(n) ||
                    std::memcmp(snap->tokens.data(), tokens, static_cast<size_t>(n) * sizeof(int32_t)) != 0 ||
                    !slab_snapshot_cache_detail::snapshot_images_equal(snap->images, req_images)) {
                    throw std::runtime_error(
                        "Fail-closed: slab vision snapshot cache key collision/token/image mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(key);
                note_system_map_hit_locked(*snap);
                if (from_memory) *from_memory = true;
                return snap;
            }
            if (!cfg_.dir.empty()) {
                auto dit = disk_.find(key);
                if (dit != disk_.end()) {
                    const DiskEntry& de = dit->second;
                    if (!slab_snapshot_cache_detail::disk_layout_is_vision(de.layout) ||
                        de.origin != origin ||
                        (int)de.tokens.size() != n ||
                        std::memcmp(de.tokens.data(), tokens, static_cast<size_t>(n) * sizeof(int32_t)) != 0 ||
                        !slab_snapshot_cache_detail::snapshot_images_equal(de.images, req_images)) {
                        throw std::runtime_error(
                            "Fail-closed: slab vision snapshot cache disk catalog metadata/key mismatch");
                    }
                    auto snap = load_disk_entry_locked(key);
                    if (snap->tokens != std::vector<int32_t>(tokens, tokens + n) ||
                        !slab_snapshot_cache_detail::snapshot_images_equal(snap->images, req_images) ||
                        snap->origin != origin) {
                        throw std::runtime_error(
                            "Fail-closed: slab vision snapshot cache disk loaded metadata mismatch");
                    }
                    insert_memory_locked(key, snap);
                    touch_disk_locked(key);
                    note_system_map_hit_locked(*snap);
                    if (from_memory) *from_memory = false;
                    return snap;
                }
            }
        }
        return nullptr;
    }

    std::shared_ptr<Q4SlabSnapshot> find_exact_vision(const std::vector<int32_t>& tokens,
                                                      const std::vector<Qwen4ImageKey>& images,
                                                      bool* from_memory = nullptr) {
        return find_exact_vision(tokens.data(), static_cast<int>(tokens.size()), images, from_memory);
    }

    // Longest strict cached vision prefix. A candidate matches only when its image keys equal ALL
    // request image keys and every image span is fully contained in the cached prefix; an image
    // crossing the boundary or a new/changed/after-prefix image rejects the hit so the manager
    // runs baseline prefill instead of M=1 image ingestion.
    PrefixMatch find_longest_prefix_vision(const int32_t* prompt, int n_prompt,
                                           std::span<const Qwen4ImageKey> images,
                                           int min_prefix_tokens = 1,
                                           bool* from_memory = nullptr) {
        if (!cfg_.vision_cache) {
            throw std::runtime_error(
                "Fail-closed: slab vision snapshot cache is disabled (enable XE_KV_SLAB_SNAPSHOT_CACHE_VISION=1)");
        }
        if (from_memory) *from_memory = false;
        if (prompt == nullptr || n_prompt <= 0) return {};
        const std::vector<Qwen4ImageKey> req_images(images.begin(), images.end());
        slab_snapshot_detail::validate_snapshot_images(
            req_images, static_cast<uint32_t>(n_prompt), "slab vision snapshot cache prefix lookup");
        const int min_prefix = std::max(1, min_prefix_tokens);
        std::lock_guard<std::mutex> lk(mu_);
        struct Best {
            bool has = false;
            int len = 0;
            Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
            std::string key;
            bool in_mem = false;
        } best;
        const auto consider = [&](int len, Q4SlabSnapshotOrigin origin, const std::string& key, bool in_mem) {
            if (len < min_prefix || len >= n_prompt) return;
            bool take = false;
            if (!best.has) take = true;
            else if (len > best.len) take = true;
            else if (len == best.len) {
                if (static_cast<uint8_t>(origin) < static_cast<uint8_t>(best.origin)) take = true;
                else if (origin == best.origin && in_mem && !best.in_mem) take = true;
            }
            if (take) best = Best{true, len, origin, key, in_mem};
        };
        const auto candidate_ok = [&](const std::vector<int32_t>& cand_tokens,
                                      const std::vector<Qwen4ImageKey>& cand_images, int len) {
            if (len < min_prefix || len >= n_prompt) return false;
            if (cand_images.empty() || !slab_snapshot_cache_detail::snapshot_images_equal(cand_images, req_images)) {
                return false;
            }
            if (!slab_snapshot_cache_detail::snapshot_images_fit_prefix(req_images, len)) return false;
            return q4_slab_strict_prefix_match(prompt, n_prompt, cand_tokens.data(), len);
        };
        for (const auto& e : mem_lru_) {
            if (e.snap->images.empty()) continue;
            const int len = static_cast<int>(e.snap->tokens.size());
            if (!candidate_ok(e.snap->tokens, e.snap->images, len)) continue;
            consider(len, e.snap->origin, e.key_hex, true);
        }
        if (!cfg_.dir.empty()) {
            for (const auto& kv : disk_) {
                if (!slab_snapshot_cache_detail::disk_layout_is_vision(kv.second.layout) ||
                    kv.second.images.empty()) continue;
                const int len = static_cast<int>(kv.second.tokens.size());
                if (!candidate_ok(kv.second.tokens, kv.second.images, len)) continue;
                const bool in_mem = mem_map_.find(kv.first) != mem_map_.end();
                consider(len, kv.second.origin, kv.first, in_mem);
            }
        }
        if (!best.has) return {};
        if (best.in_mem) {
            auto mit = mem_map_.find(best.key);
            if (mit != mem_map_.end()) {
                auto& snap = mit->second->snap;
                if (!candidate_ok(snap->tokens, snap->images, best.len)) {
                    throw std::runtime_error("Fail-closed: slab vision snapshot cache memory prefix mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(best.key);
                note_system_map_hit_locked(*snap);
                PrefixMatch m;
                m.snapshot = snap;
                m.prefix_len = best.len;
                m.origin = snap->origin;
                m.prefill_split = snap->prefill_split;
                m.pinned_base = snap->pinned_base;
                m.images = snap->images;
                m.memory = true;
                if (from_memory) *from_memory = true;
                return m;
            }
        }
        auto dit = disk_.find(best.key);
        if (dit == disk_.end() ||
            !slab_snapshot_cache_detail::disk_layout_is_vision(dit->second.layout)) {
            throw std::runtime_error("Fail-closed: slab vision snapshot cache disk entry missing for key " + best.key);
        }
        if (dit->second.origin != best.origin || dit->second.pinned_base) {
            throw std::runtime_error("Fail-closed: slab vision snapshot cache disk catalog origin mismatch");
        }
        auto snap = load_disk_entry_locked(best.key);
        if ((int)snap->tokens.size() != best.len ||
            !candidate_ok(snap->tokens, snap->images, best.len)) {
            throw std::runtime_error("Fail-closed: slab vision snapshot cache disk prefix metadata mismatch");
        }
        insert_memory_locked(best.key, snap);
        touch_disk_locked(best.key);
        note_system_map_hit_locked(*snap);
        PrefixMatch m;
        m.snapshot = snap;
        m.prefix_len = best.len;
        m.origin = snap->origin;
        m.prefill_split = snap->prefill_split;
        m.pinned_base = snap->pinned_base;
        m.images = snap->images;
        m.memory = false;
        if (from_memory) *from_memory = false;
        return m;
    }

    PrefixMatch find_longest_prefix_vision(const std::vector<int32_t>& prompt,
                                           const std::vector<Qwen4ImageKey>& images,
                                           int min_prefix_tokens = 1,
                                           bool* from_memory = nullptr) {
        return find_longest_prefix_vision(prompt.data(), static_cast<int>(prompt.size()), images,
                                          min_prefix_tokens, from_memory);
    }

    Preview preview_exact_vision(const int32_t* tokens, int n, std::span<const Qwen4ImageKey> images) {
        if (!cfg_.vision_cache) {
            throw std::runtime_error(
                "Fail-closed: slab vision snapshot cache is disabled (enable XE_KV_SLAB_SNAPSHOT_CACHE_VISION=1)");
        }
        if (tokens == nullptr || n <= 0) return {};
        const std::vector<Qwen4ImageKey> req_images(images.begin(), images.end());
        std::lock_guard<std::mutex> lk(mu_);
        for (const Q4SlabSnapshotOrigin origin :
             {Q4SlabSnapshotOrigin::PrefillBatched, Q4SlabSnapshotOrigin::SlabSerial}) {
            const std::string key =
                q4_slab_snapshot_cache_key_hex_for_origin_vision(tokens, n, req_images, origin);
            auto mit = mem_map_.find(key);
            if (mit != mem_map_.end()) {
                auto& snap = mit->second->snap;
                if (snap->tokens.size() != static_cast<size_t>(n) ||
                    std::memcmp(snap->tokens.data(), tokens, static_cast<size_t>(n) * sizeof(int32_t)) != 0 ||
                    !slab_snapshot_cache_detail::snapshot_images_equal(snap->images, req_images)) {
                    throw std::runtime_error(
                        "Fail-closed: slab vision snapshot cache key collision/token/image mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(key);
                note_system_map_hit_locked(*snap);
                Preview p;
                p.snapshot = snap;
                p.prefix_len = n;
                p.origin = snap->origin;
                p.prefill_split = snap->prefill_split;
                p.pinned_base = snap->pinned_base;
                p.images = snap->images;
                auto dit = disk_.find(key);
                p.layout = (dit != disk_.end() &&
                            slab_snapshot_cache_detail::disk_layout_is_vision(dit->second.layout))
                               ? dit->second.layout
                               : slab_snapshot_cache_detail::DiskLayout::Vision;
                return p;
            }
            if (!cfg_.dir.empty()) {
                auto dit = disk_.find(key);
                if (dit != disk_.end()) {
                    const DiskEntry& de = dit->second;
                    if (!slab_snapshot_cache_detail::disk_layout_is_vision(de.layout) ||
                        de.origin != origin) {
                        throw std::runtime_error(
                            "Fail-closed: slab vision snapshot cache disk catalog origin/layout mismatch");
                    }
                    if ((int)de.tokens.size() != n ||
                        std::memcmp(de.tokens.data(), tokens, static_cast<size_t>(n) * sizeof(int32_t)) != 0 ||
                        !slab_snapshot_cache_detail::snapshot_images_equal(de.images, req_images)) {
                        throw std::runtime_error(
                            "Fail-closed: slab vision snapshot cache disk catalog key collision/token/image mismatch");
                    }
                    return open_disk_preview_locked(key, de, n);
                }
            }
        }
        return {};
    }

    Preview preview_exact_vision(const std::vector<int32_t>& tokens,
                                 const std::vector<Qwen4ImageKey>& images) {
        return preview_exact_vision(tokens.data(), static_cast<int>(tokens.size()), images);
    }

    Preview preview_longest_prefix_vision(const int32_t* prompt, int n_prompt,
                                          std::span<const Qwen4ImageKey> images,
                                          int min_prefix_tokens = 1) {
        if (!cfg_.vision_cache) {
            throw std::runtime_error(
                "Fail-closed: slab vision snapshot cache is disabled (enable XE_KV_SLAB_SNAPSHOT_CACHE_VISION=1)");
        }
        if (prompt == nullptr || n_prompt <= 0) return {};
        const std::vector<Qwen4ImageKey> req_images(images.begin(), images.end());
        slab_snapshot_detail::validate_snapshot_images(
            req_images, static_cast<uint32_t>(n_prompt), "slab vision snapshot cache prefix preview");
        const int min_prefix = std::max(1, min_prefix_tokens);
        std::lock_guard<std::mutex> lk(mu_);
        struct Best {
            bool has = false;
            int len = 0;
            Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
            std::string key;
            bool in_mem = false;
        } best;
        const auto consider = [&](int len, Q4SlabSnapshotOrigin origin, const std::string& key, bool in_mem) {
            if (len < min_prefix || len >= n_prompt) return;
            bool take = false;
            if (!best.has) take = true;
            else if (len > best.len) take = true;
            else if (len == best.len) {
                if (static_cast<uint8_t>(origin) < static_cast<uint8_t>(best.origin)) take = true;
                else if (origin == best.origin && in_mem && !best.in_mem) take = true;
            }
            if (take) best = Best{true, len, origin, key, in_mem};
        };
        const auto candidate_ok = [&](const std::vector<int32_t>& cand_tokens,
                                      const std::vector<Qwen4ImageKey>& cand_images, int len) {
            if (len < min_prefix || len >= n_prompt) return false;
            if (cand_images.empty() || !slab_snapshot_cache_detail::snapshot_images_equal(cand_images, req_images)) {
                return false;
            }
            if (!slab_snapshot_cache_detail::snapshot_images_fit_prefix(req_images, len)) return false;
            return q4_slab_strict_prefix_match(prompt, n_prompt, cand_tokens.data(), len);
        };
        for (const auto& e : mem_lru_) {
            if (e.snap->images.empty()) continue;
            const int len = static_cast<int>(e.snap->tokens.size());
            if (!candidate_ok(e.snap->tokens, e.snap->images, len)) continue;
            consider(len, e.snap->origin, e.key_hex, true);
        }
        if (!cfg_.dir.empty()) {
            for (const auto& kv : disk_) {
                if (!slab_snapshot_cache_detail::disk_layout_is_vision(kv.second.layout) ||
                    kv.second.images.empty()) continue;
                const int len = static_cast<int>(kv.second.tokens.size());
                if (!candidate_ok(kv.second.tokens, kv.second.images, len)) continue;
                const bool in_mem = mem_map_.find(kv.first) != mem_map_.end();
                consider(len, kv.second.origin, kv.first, in_mem);
            }
        }
        if (!best.has) return {};
        if (best.in_mem) {
            auto mit = mem_map_.find(best.key);
            if (mit != mem_map_.end()) {
                auto& snap = mit->second->snap;
                if (!candidate_ok(snap->tokens, snap->images, best.len)) {
                    throw std::runtime_error("Fail-closed: slab vision snapshot cache memory prefix mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(best.key);
                note_system_map_hit_locked(*snap);
                Preview p;
                p.snapshot = snap;
                p.prefix_len = best.len;
                p.origin = snap->origin;
                p.prefill_split = snap->prefill_split;
                p.pinned_base = snap->pinned_base;
                p.images = snap->images;
                auto dit = disk_.find(best.key);
                p.layout = (dit != disk_.end() &&
                            slab_snapshot_cache_detail::disk_layout_is_vision(dit->second.layout))
                               ? dit->second.layout
                               : slab_snapshot_cache_detail::DiskLayout::Vision;
                return p;
            }
        }
        auto dit = disk_.find(best.key);
        if (dit == disk_.end() ||
            !slab_snapshot_cache_detail::disk_layout_is_vision(dit->second.layout)) {
            throw std::runtime_error("Fail-closed: slab vision snapshot cache disk entry missing for key " + best.key);
        }
        const DiskEntry& de = dit->second;
        if (de.origin != best.origin || de.pinned_base ||
            !slab_snapshot_cache_detail::snapshot_images_equal(de.images, req_images) ||
            !slab_snapshot_cache_detail::snapshot_images_fit_prefix(req_images, best.len) ||
            !q4_slab_strict_prefix_match(prompt, n_prompt, de.tokens.data(), best.len)) {
            throw std::runtime_error("Fail-closed: slab vision snapshot cache disk catalog prefix metadata mismatch");
        }
        return open_disk_preview_locked(best.key, de, best.len);
    }

    Preview preview_longest_prefix_vision(const std::vector<int32_t>& prompt,
                                          const std::vector<Qwen4ImageKey>& images,
                                          int min_prefix_tokens = 1) {
        return preview_longest_prefix_vision(prompt.data(), static_cast<int>(prompt.size()), images,
                                             min_prefix_tokens);
    }

    // Convenience overloads preserving the familiar text API names for image-keyed lookups.
    std::shared_ptr<Q4SlabSnapshot> find_exact(const int32_t* tokens, int n,
                                               std::span<const Qwen4ImageKey> images,
                                               bool* from_memory = nullptr) {
        return find_exact_vision(tokens, n, images, from_memory);
    }
    std::shared_ptr<Q4SlabSnapshot> find_exact(const std::vector<int32_t>& tokens,
                                               const std::vector<Qwen4ImageKey>& images,
                                               bool* from_memory = nullptr) {
        return find_exact_vision(tokens, images, from_memory);
    }
    PrefixMatch find_longest_prefix(const int32_t* prompt, int n_prompt,
                                    std::span<const Qwen4ImageKey> images,
                                    int min_prefix_tokens = 1, bool* from_memory = nullptr) {
        return find_longest_prefix_vision(prompt, n_prompt, images, min_prefix_tokens, from_memory);
    }
    PrefixMatch find_longest_prefix(const std::vector<int32_t>& prompt,
                                    const std::vector<Qwen4ImageKey>& images,
                                    int min_prefix_tokens = 1, bool* from_memory = nullptr) {
        return find_longest_prefix_vision(prompt, images, min_prefix_tokens, from_memory);
    }
    Preview preview_exact(const std::vector<int32_t>& tokens,
                          const std::vector<Qwen4ImageKey>& images) {
        return preview_exact_vision(tokens, images);
    }
    Preview preview_longest_prefix(const std::vector<int32_t>& prompt,
                                   const std::vector<Qwen4ImageKey>& images,
                                   int min_prefix_tokens = 1) {
        return preview_longest_prefix_vision(prompt, images, min_prefix_tokens);
    }

    // Starts asynchronous read/parse/CRC/validation on the preview's already-open fd. The cache mutex
    // is not held during I/O; the preview's descriptor fields stay readable after ownership of the fd
    // is transferred (a second call on the same preview fails closed). For delta entries, ancestor
    // descriptors/fds (or a resident in-RAM parent snapshot) are captured under the mutex now.
    DiskLoadTicket start_load(Preview& preview) {
        if (!preview.disk_match || preview.fd_ < 0) {
            throw std::runtime_error("Fail-closed: slab snapshot cache start_load requires an open disk preview");
        }
        auto st = std::make_shared<slab_snapshot_cache_detail::DiskLoadTicketState>();
        st->info.key_hex = preview.key_hex;
        st->info.filename = preview.filename;
        st->info.tokens = preview.tokens;
        st->info.images = preview.images;
        st->info.origin = preview.origin;
        st->info.prefill_split = preview.prefill_split;
        st->info.pinned_base = preview.pinned_base;
        st->info.file_bytes = preview.file_bytes;
        st->info.layout = preview.layout;
        st->info.parent_key = preview.parent_key;
        st->info.parent_token_count = preview.parent_token_count;
        st->info.parent_origin = preview.parent_origin;
        st->info.parent_prefill_split = preview.parent_prefill_split;
        st->info.parent_pinned_base = preview.parent_pinned_base;
        st->info.shared_full_blocks = preview.shared_full_blocks;
        st->info.chain_depth = preview.chain_depth;
        st->info.geom = preview.geom;
        st->path = slab_snapshot_cache_detail::disk_path(cfg_.dir, preview.filename);
        st->cache = this;
        st->alive = alive_;
        st->test_hook = cfg_.disk_load_test_hook;

        std::vector<slab_snapshot_cache_detail::DeltaChainNode> chain;
        auto close_extra = [&]() {
            for (size_t i = 1; i < chain.size(); ++i) {
                if (chain[i].fd >= 0) {
                    ::close(chain[i].fd);
                    chain[i].fd = -1;
                }
            }
        };
        {
            slab_snapshot_cache_detail::DeltaChainNode first;
            first.key_hex = preview.key_hex;
            first.filename = preview.filename;
            first.path = st->path;
            first.fd = -1;
            first.token_count = static_cast<uint32_t>(preview.tokens.size());
            first.images = preview.images;
            first.origin = preview.origin;
            first.prefill_split = preview.prefill_split;
            first.pinned_base = preview.pinned_base;
            first.file_bytes = preview.file_bytes;
            first.layout = preview.layout;
            first.parent_key = preview.parent_key;
            first.parent_token_count = preview.parent_token_count;
            first.parent_origin = preview.parent_origin;
            first.parent_prefill_split = preview.parent_prefill_split;
            first.parent_pinned_base = preview.parent_pinned_base;
            first.shared_full_blocks = preview.shared_full_blocks;
            first.chain_depth = preview.chain_depth;
            first.geom = preview.geom;
            chain.push_back(std::move(first));
            if (slab_snapshot_cache_detail::disk_layout_is_vision(preview.layout) &&
                preview.images.empty()) {
                close_extra();
                throw std::runtime_error("Fail-closed: slab vision snapshot cache preview missing images");
            }
            const bool vision_delta_chain =
                preview.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta;
            if (slab_snapshot_cache_detail::disk_layout_is_delta(preview.layout)) {
                try {
                    std::lock_guard<std::mutex> lk(mu_);
                    std::unordered_set<std::string> seen;
                    seen.insert(chain[0].key_hex);
                    const std::vector<int32_t>* child_tokens = &preview.tokens;
                    while (slab_snapshot_cache_detail::disk_layout_is_delta(chain.back().layout)) {
                        if (vision_delta_chain) {
                            if (chain.back().layout != slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
                                throw std::runtime_error(
                                    "Fail-closed: slab snapshot cache mixed vision delta chain in preview " +
                                    preview.key_hex);
                            }
                        } else if (chain.back().layout != slab_snapshot_cache_detail::DiskLayout::Delta) {
                            throw std::runtime_error("Fail-closed: slab snapshot cache mixed delta chain in preview " +
                                                     preview.key_hex);
                        }
                        if (chain.size() > static_cast<size_t>(kQ4SlabCacheDeltaMaxDepthLimit) + 1) {
                            throw std::runtime_error("Fail-closed: slab snapshot cache delta chain cycle/depth in preview " +
                                                     preview.key_hex);
                        }
                        if (chain.back().chain_depth == 0 ||
                            chain.back().chain_depth > static_cast<uint32_t>(cfg_.delta_max_depth)) {
                            throw std::runtime_error("Fail-closed: slab snapshot cache delta preview chain depth invalid");
                        }
                        const std::string pkey = chain.back().parent_key;
                        if (pkey.empty() || !seen.insert(pkey).second) {
                            throw std::runtime_error("Fail-closed: slab snapshot cache delta parent cycle/missing key");
                        }
                        auto pit = disk_.find(pkey);
                        if (pit == disk_.end()) {
                            throw std::runtime_error("Fail-closed: slab snapshot cache orphan delta entry (missing parent " +
                                                     pkey + ")");
                        }
                        const DiskEntry& pe = pit->second;
                        if (pe.chain_depth > static_cast<uint32_t>(cfg_.delta_max_depth)) {
                            throw std::runtime_error(
                                "Fail-closed: slab snapshot cache delta preview parent depth invalid");
                        }
                        auto pnode = node_desc_locked(pkey, pe);
                        if (vision_delta_chain) {
                            slab_snapshot_cache_detail::validate_vision_delta_parent_link_fields(
                                chain.back(), pnode, st->path);
                        } else {
                            slab_snapshot_cache_detail::validate_delta_parent_link_fields(
                                chain.back(), pnode, st->path);
                        }
                        if (!slab_snapshot_cache_detail::tokens_strict_prefix(pe.tokens, *child_tokens)) {
                            throw std::runtime_error("Fail-closed: slab snapshot cache delta parent tokens are not a strict prefix");
                        }
                        auto mit = mem_map_.find(pkey);
                        if (mit != mem_map_.end()) {
                            if (!mit->second->snap) {
                                throw std::runtime_error("Fail-closed: slab snapshot cache null resident delta parent");
                            }
                            st->resident_base = mit->second->snap;
                            st->resident_base_key = pkey;
                            break;
                        }
                        const std::string ppath =
                            slab_snapshot_cache_detail::disk_path(cfg_.dir, pe.filename);
                        const int pfd = ::open(ppath.c_str(), O_RDONLY);
                        if (pfd < 0) {
                            throw std::runtime_error("Fail-closed: cannot open delta parent snapshot file '" +
                                                     ppath + "': " + std::strerror(errno));
                        }
                        pnode.fd = pfd;
                        chain.push_back(std::move(pnode));
                        child_tokens = &pit->second.tokens;
                    }
                    if (!st->resident_base) {
                        const auto expected_root = vision_delta_chain
                                                       ? slab_snapshot_cache_detail::DiskLayout::Vision
                                                       : slab_snapshot_cache_detail::DiskLayout::Full;
                        if (chain.back().layout != expected_root) {
                            throw std::runtime_error(
                                vision_delta_chain
                                    ? "Fail-closed: slab snapshot cache vision delta chain has no full vision root"
                                    : "Fail-closed: slab snapshot cache delta chain has no full root");
                        }
                    }
                } catch (...) {
                    close_extra();
                    throw;
                }
            }
        }
        st->chain = std::move(chain);
        st->chain[0].fd = preview.fd_;
        preview.fd_ = -1;
        try {
            std::thread([st]() {
                slab_snapshot_cache_detail::load_disk_snapshot_for_ticket(*st);
            }).detach();
        } catch (...) {
            slab_snapshot_cache_detail::close_chain_fds(st->chain);
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot start disk load thread");
        }
        return DiskLoadTicket(std::move(st));
    }

    // Insert/replace an entry in memory (COW dedup + LRU/accounted-byte eviction) and optionally
    // schedule/perform disk persistence. Returns true if kept in memory or scheduled/saved on disk.
    // Vision snapshots (images non-empty) are accepted only when vision_cache is enabled and are
    // persisted as full .q4sv files; legacy text snapshots keep their .q4sl/.q4sld behavior.
    bool store(std::shared_ptr<Q4SlabSnapshot> snap, bool persist_disk = true) {
        if (!snap) throw std::runtime_error("Fail-closed: slab snapshot cache store null snapshot");
        if (!snap->images.empty()) {
            if (!cfg_.vision_cache) {
                throw std::runtime_error(
                    "Fail-closed: slab vision snapshot cache is disabled (enable XE_KV_SLAB_SNAPSHOT_CACHE_VISION=1)");
            }
            return store_impl(std::move(snap), persist_disk, /*vision=*/true);
        }
        return store_impl(std::move(snap), persist_disk, /*vision=*/false);
    }

    bool store_vision(std::shared_ptr<Q4SlabSnapshot> snap, bool persist_disk = true) {
        if (!snap) throw std::runtime_error("Fail-closed: slab vision snapshot cache store null snapshot");
        if (snap->images.empty()) {
            throw std::runtime_error("Fail-closed: slab vision snapshot cache store requires image metadata");
        }
        if (!cfg_.vision_cache) {
            throw std::runtime_error(
                "Fail-closed: slab vision snapshot cache is disabled (enable XE_KV_SLAB_SNAPSHOT_CACHE_VISION=1)");
        }
        return store_impl(std::move(snap), persist_disk, /*vision=*/true);
    }

    // Evict memory LRU entries ahead of a known incoming snapshot (e.g. baseline prefill capture)
    // so cached RAM + the transient capture stay within the memory budget. The incoming snapshot is
    // invisible here, so its estimate is the un-deduplicated full size (conservative); store() dedups
    // against still-resident entries and may fit in less. Returns false when the incoming snapshot
    // cannot fit at all (cache left untouched).
    bool make_room_for(size_t incoming_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg_.max_entries <= 0 || incoming_bytes > cfg_.max_bytes) return false;
        while (!mem_lru_.empty() &&
               ((int)mem_lru_.size() >= cfg_.max_entries || mem_bytes_ + incoming_bytes > cfg_.max_bytes)) {
            evict_memory_locked();
        }
        return true;
    }

    void flush_disk() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!worker_.joinable()) return;
        cv_.wait(lk, [&] { return !has_pending_ && !worker_busy_; });
    }

    void clear_memory() {
        std::lock_guard<std::mutex> lk(mu_);
        mem_map_.clear();
        mem_lru_.clear();
        block_refs_.clear();
        mem_bytes_ = 0;
        pinned_count_ = 0;
    }

private:
    struct MemEntry {
        std::string key_hex;
        std::shared_ptr<Q4SlabSnapshot> snap;
        bool pinned = false;
        uint64_t pinned_tick = 0;
    };
    struct DiskEntry {
        std::string filename;
        std::vector<int32_t> tokens;
        std::vector<Qwen4ImageKey> images;
        uint64_t file_bytes = 0; uint64_t payload_bytes = 0; uint32_t payload_crc = 0;
        uint64_t last_used = 0;
        Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
        int prefill_split = 0;
        bool pinned_base = false;
        bool pinned = false;
        uint64_t pinned_tick = 0;
        slab_snapshot_cache_detail::DiskLayout layout = slab_snapshot_cache_detail::DiskLayout::Full;
        std::string parent_key;
        uint32_t parent_token_count = 0;
        Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
        int parent_prefill_split = 0;
        bool parent_pinned_base = false;
        uint32_t shared_full_blocks = 0;
        uint32_t chain_depth = 0;
        int children = 0;
        uint64_t id = 0;
        slab_snapshot_cache_detail::Q4SlabDiskGeometry geom;
    };
    struct DiskJob {
        std::shared_ptr<Q4SlabSnapshot> snap;
        std::string key_hex;
        // Planned layout (may fall back to full under the cache mutex before writing).
        slab_snapshot_cache_detail::DiskLayout layout = slab_snapshot_cache_detail::DiskLayout::Full;
        std::string filename;
        size_t file_bytes = 0;
        std::string parent_key;
        uint64_t parent_id = 0;
        Q4SlabDeltaParentInfo parent_info;
        std::vector<int32_t> parent_tokens;
        std::vector<Qwen4ImageKey> parent_images;
        bool protects_parent = false;
        std::string fallback_reason; Q4SlabPayloadIdentity payload_identity;
    };

    Q4SlabSnapshotCacheConfig cfg_;
    std::shared_ptr<slab_snapshot_cache_detail::CacheAliveToken> alive_ =
        std::make_shared<slab_snapshot_cache_detail::CacheAliveToken>();
    mutable std::mutex mu_;
    std::list<MemEntry> mem_lru_; // front = MRU
    std::unordered_map<std::string, std::list<MemEntry>::iterator> mem_map_;
    std::unordered_map<const void*, size_t> block_refs_; // shared COW block identity -> owner refs
    size_t mem_bytes_ = 0;

    std::unordered_map<std::string, DiskEntry> disk_;
    size_t disk_bytes_ = 0;
    uint64_t tick_ = 0;
    size_t pinned_count_ = 0;
    size_t disk_pinned_count_ = 0;
    uint64_t pin_tick_counter_ = 0;
    uint64_t system_map_hits_ = 0;
    uint64_t system_map_stores_ = 0;
    uint64_t next_disk_id_ = 0;
    std::unordered_map<std::string, int> protect_counts_; // pending/in-flight delta parent protection
    std::string inflight_key_; // async worker's target key while writing outside the mutex
    uint64_t full_disk_writes_ = 0;
    uint64_t delta_disk_writes_ = 0;
    uint64_t delta_fallbacks_ = 0;
    uint64_t vision_disk_writes_ = 0;
    uint64_t vision_full_disk_writes_ = 0;
    uint64_t vision_delta_disk_writes_ = 0;
    uint64_t vision_delta_fallbacks_ = 0; uint64_t unchanged_disk_skips_ = 0;

    std::thread worker_;
    bool stop_ = false;
    bool worker_busy_ = false;
    bool has_pending_ = false;
    DiskJob pending_;
    std::condition_variable cv_;

    bool store_impl(std::shared_ptr<Q4SlabSnapshot> snap, bool persist_disk, bool vision) {
        q4_slab_snapshot_cache_validate(*snap);
        if (vision != !snap->images.empty()) {
            throw std::runtime_error("Fail-closed: slab snapshot cache store vision/layout mismatch");
        }
        if (vision && !cfg_.vision_cache) {
            throw std::runtime_error("Fail-closed: slab vision snapshot cache is disabled");
        }
        const std::string key =
            vision ? q4_slab_snapshot_cache_key_hex_for_origin_vision(snap->tokens, snap->images, snap->origin)
                   : q4_slab_snapshot_cache_key_hex_for_origin(snap->tokens, snap->origin);
        std::lock_guard<std::mutex> lk(mu_);
        const bool pinned_store = want_pin_snapshot_locked(*snap);
        const bool mem_ok = insert_memory_locked(key, snap);
        bool disk_ok = false;
        if (persist_disk && !cfg_.dir.empty()) {
            if (worker_.joinable()) {
                DiskJob job = choose_disk_plan_locked(snap, key);
                if (cfg_.disk_max_entries > 0 && job.file_bytes <= cfg_.disk_max_bytes) {
                    if (has_pending_) {
                        release_job_protection_locked(pending_);
                        pending_ = DiskJob{};
                    }
                    if (slab_snapshot_cache_detail::disk_layout_is_delta(job.layout)) {
                        protect_parent_locked(job.parent_key);
                        job.protects_parent = true;
                    }
                    pending_ = std::move(job);
                    has_pending_ = true;
                    cv_.notify_one();
                    disk_ok = true;
                } else if (cfg_.delta_enabled && !vision) {
                    std::fprintf(stderr,
                                 "[kv-slab] snapshot cache disk write skipped key=%s reason=disk_budget "
                                 "layout=%s file_bytes=%zu\n",
                                 key.c_str(), slab_snapshot_cache_detail::disk_layout_name(job.layout),
                                 job.file_bytes);
                } else if (vision) {
                    std::fprintf(stderr,
                                 "[kv-slab] snapshot cache disk write skipped key=%s reason=disk_budget "
                                 "layout=%s file_bytes=%zu\n",
                                 key.c_str(), slab_snapshot_cache_detail::disk_layout_name(job.layout),
                                 job.file_bytes);
                }
            } else {
                disk_ok = persist_disk_sync_locked(snap, key);
            }
        }
        if (pinned_store && (mem_ok || disk_ok)) ++system_map_stores_;
        return mem_ok || disk_ok;
    }

    void touch_memory_locked(std::list<MemEntry>::iterator it) {
        mem_lru_.splice(mem_lru_.begin(), mem_lru_, it);
    }

    void touch_disk_locked(const std::string& key) {
        if (cfg_.dir.empty()) return;
        auto it = disk_.find(key);
        if (it != disk_.end()) it->second.last_used = ++tick_;
    }

    static bool is_system_base_snapshot(const Q4SlabSnapshot& s) {
        return s.pinned_base && s.origin == Q4SlabSnapshotOrigin::PrefillBatched &&
               s.prefill_split > 0 && s.token_count == s.prefill_split &&
               (int)s.tokens.size() == s.prefill_split;
    }

    bool want_pin_snapshot_locked(const Q4SlabSnapshot& s) const {
        return cfg_.system_map > 0 && is_system_base_snapshot(s);
    }

    void note_system_map_hit_locked(const Q4SlabSnapshot& s) {
        if (want_pin_snapshot_locked(s)) ++system_map_hits_;
    }

    template <typename Fn>
    static void for_each_cow_block(const Q4SlabSnapshot& s, Fn&& fn) {
        auto visit_buf = [&](const Q4CowBuf& cb) {
            for (const auto& b : cb.blocks) {
                if (b && !b->empty()) fn(static_cast<const void*>(b.get()), b->size());
            }
        };
        for (const auto& cb : s.snap.k_cache) visit_buf(cb);
        for (const auto& cb : s.snap.v_cache) visit_buf(cb);
        for (const auto& cb : s.snap.k_scale) visit_buf(cb);
        for (const auto& cb : s.snap.v_scale) visit_buf(cb);
        for (const auto& cb : s.snap.idx_k_pool) visit_buf(cb);
        visit_buf(s.snap.mtp_k_cache);
        visit_buf(s.snap.mtp_v_cache);
        visit_buf(s.snap.mtp_k_scale);
        visit_buf(s.snap.mtp_v_scale);
        visit_buf(s.snap.mtp_idx_k_pool);
    }

    size_t entry_new_bytes_locked(const Q4SlabSnapshot& s) const {
        size_t tot = q4_slab_snapshot_cache_non_cow_bytes(s);
        std::unordered_set<const void*> seen;
        for_each_cow_block(s, [&](const void* ptr, size_t sz) {
            if (block_refs_.find(ptr) == block_refs_.end() && seen.insert(ptr).second) {
                tot = slab_snapshot_cache_detail::checked_add(tot, sz, "entry block");
            }
        });
        return tot;
    }

    void account_add_locked(const Q4SlabSnapshot& s) {
        mem_bytes_ = slab_snapshot_cache_detail::checked_add(
            mem_bytes_, q4_slab_snapshot_cache_non_cow_bytes(s), "mem non-cow");
        for_each_cow_block(s, [&](const void* ptr, size_t sz) {
            size_t& rc = block_refs_[ptr];
            if (rc == 0) {
                mem_bytes_ = slab_snapshot_cache_detail::checked_add(mem_bytes_, sz, "mem block");
            }
            ++rc;
        });
    }

    void account_remove_locked(const Q4SlabSnapshot& s) {
        const size_t nc = q4_slab_snapshot_cache_non_cow_bytes(s);
        mem_bytes_ = (mem_bytes_ >= nc) ? (mem_bytes_ - nc) : 0;
        for_each_cow_block(s, [&](const void* ptr, size_t sz) {
            auto it = block_refs_.find(ptr);
            if (it == block_refs_.end()) return;
            if (it->second <= 1) {
                mem_bytes_ = (mem_bytes_ >= sz) ? (mem_bytes_ - sz) : 0;
                block_refs_.erase(it);
            } else {
                --it->second;
            }
        });
    }

    static bool dedup_compatible(const Q4SlabSnapshot& a, const Q4SlabSnapshot& b) {
        return a.images == b.images && a.origin == b.origin && a.prefill_split == b.prefill_split &&
               a.max_seq == b.max_seq && a.num_layers == b.num_layers &&
               a.state_layers == b.state_layers && a.hidden_size == b.hidden_size &&
               a.head_dim == b.head_dim && a.num_kv_heads == b.num_kv_heads &&
               a.vocab_size == b.vocab_size && a.gdn_state_dtype == b.gdn_state_dtype &&
               a.kv_k_quant_wire == b.kv_k_quant_wire && a.kv_v_quant_wire == b.kv_v_quant_wire &&
               a.has_mtp == b.has_mtp && a.snap.gdn_state_dtype == b.snap.gdn_state_dtype;
    }

    void deduplicate_cow_locked(Q4SlabSnapshot& snap, const std::string& skip_key) {
        const int n_tok = (int)snap.tokens.size();
        const int max_full_blks = n_tok / Q4CowBuf::kBlockTokens;
        if (max_full_blks <= 0) return;
        auto share_buf = [](Q4CowBuf& dst, const Q4CowBuf& src, int n_blks) {
            if (dst.block_bytes == 0 || dst.block_bytes != src.block_bytes) return;
            const int lim = std::min({n_blks, (int)dst.blocks.size(), (int)src.blocks.size()});
            for (int b = 0; b < lim; ++b) {
                if (src.blocks[b] && dst.blocks[b] &&
                    src.blocks[b]->size() == dst.blocks[b]->size()) {
                    dst.blocks[b] = src.blocks[b];
                }
            }
        };
        auto share_vec = [&](std::vector<Q4CowBuf>& dst, const std::vector<Q4CowBuf>& src, int n_blks) {
            if (dst.size() != src.size()) return;
            for (size_t l = 0; l < dst.size(); ++l) share_buf(dst[l], src[l], n_blks);
        };
        for (const auto& ex : mem_lru_) {
            if (ex.key_hex == skip_key) continue;
            const Q4SlabSnapshot& es = *ex.snap;
            if (!dedup_compatible(es, snap)) continue;
            const int lim_tok = std::min(n_tok, (int)es.tokens.size());
            int common = 0;
            while (common < lim_tok && es.tokens[(size_t)common] == snap.tokens[(size_t)common]) ++common;
            const int shared_blks = common / Q4CowBuf::kBlockTokens;
            if (shared_blks <= 0) continue;
            share_vec(snap.snap.k_cache, es.snap.k_cache, shared_blks);
            share_vec(snap.snap.v_cache, es.snap.v_cache, shared_blks);
            share_vec(snap.snap.k_scale, es.snap.k_scale, shared_blks);
            share_vec(snap.snap.v_scale, es.snap.v_scale, shared_blks);
            share_vec(snap.snap.idx_k_pool, es.snap.idx_k_pool, shared_blks);
        }
    }

    void unpin_memory_entry_locked(std::list<MemEntry>::iterator it) {
        if (!it->pinned) return;
        it->pinned = false;
        it->pinned_tick = 0;
        if (pinned_count_ > 0) --pinned_count_;
    }

    std::list<MemEntry>::iterator oldest_pinned_memory_locked() {
        auto oldest = mem_lru_.end();
        for (auto it = mem_lru_.begin(); it != mem_lru_.end(); ++it) {
            if (!it->pinned) continue;
            if (oldest == mem_lru_.end() || it->pinned_tick < oldest->pinned_tick) oldest = it;
        }
        return oldest;
    }

    void remove_memory_entry_locked(std::list<MemEntry>::iterator it) {
        unpin_memory_entry_locked(it);
        account_remove_locked(*it->snap);
        mem_map_.erase(it->key_hex);
        mem_lru_.erase(it);
    }

    void evict_memory_locked() {
        if (mem_lru_.empty()) return;
        // Prefer the oldest unpinned entry; only evict the oldest pinned entry when all are pinned.
        auto victim = mem_lru_.end();
        for (auto it = mem_lru_.begin(); it != mem_lru_.end(); ++it) {
            if (!it->pinned) victim = it; // list is MRU..LRU: last unpinned match is oldest
        }
        if (victim == mem_lru_.end()) victim = oldest_pinned_memory_locked();
        if (victim == mem_lru_.end()) victim = std::prev(mem_lru_.end());
        remove_memory_entry_locked(victim);
    }

    bool insert_memory_locked(const std::string& key, const std::shared_ptr<Q4SlabSnapshot>& snap) {
        if (cfg_.max_entries <= 0) return false;
        const size_t non_cow = q4_slab_snapshot_cache_non_cow_bytes(*snap);
        if (non_cow > cfg_.max_bytes) return false;
        auto existing = mem_map_.find(key);
        if (existing != mem_map_.end()) {
            remove_memory_entry_locked(existing->second);
        }
        deduplicate_cow_locked(*snap, key);
        if (entry_new_bytes_locked(*snap) > cfg_.max_bytes) return false;
        while (!mem_lru_.empty() &&
               ((int)mem_lru_.size() >= cfg_.max_entries ||
                mem_bytes_ + entry_new_bytes_locked(*snap) > cfg_.max_bytes)) {
            evict_memory_locked();
        }
        if ((int)mem_lru_.size() >= cfg_.max_entries ||
            mem_bytes_ + entry_new_bytes_locked(*snap) > cfg_.max_bytes) {
            return false;
        }
        const bool want_pin = want_pin_snapshot_locked(*snap);
        if (want_pin) {
            // A new pinned system base replaces the oldest pinned entry when the pin cap is full.
            while (pinned_count_ >= (size_t)cfg_.system_map) {
                auto oldest = oldest_pinned_memory_locked();
                if (oldest == mem_lru_.end()) {
                    pinned_count_ = 0;
                    break;
                }
                unpin_memory_entry_locked(oldest);
            }
        }
        account_add_locked(*snap);
        MemEntry entry{key, snap, false, 0};
        if (want_pin) {
            entry.pinned = true;
            entry.pinned_tick = ++pin_tick_counter_;
            ++pinned_count_;
        }
        mem_lru_.push_front(std::move(entry));
        mem_map_[key] = mem_lru_.begin();
        return true;
    }

    slab_snapshot_cache_detail::DeltaChainNode node_desc_locked(const std::string& key,
                                                                const DiskEntry& e) const {
        slab_snapshot_cache_detail::DeltaChainNode n;
        n.key_hex = key;
        n.filename = e.filename;
        n.path = slab_snapshot_cache_detail::disk_path(cfg_.dir, e.filename);
        n.token_count = static_cast<uint32_t>(e.tokens.size());
        n.images = e.images;
        n.origin = e.origin;
        n.prefill_split = e.prefill_split;
        n.pinned_base = e.pinned_base;
        n.file_bytes = e.file_bytes;
        n.layout = e.layout;
        n.parent_key = e.parent_key;
        n.parent_token_count = e.parent_token_count;
        n.parent_origin = e.parent_origin;
        n.parent_prefill_split = e.parent_prefill_split;
        n.parent_pinned_base = e.parent_pinned_base;
        n.shared_full_blocks = e.shared_full_blocks;
        n.chain_depth = e.chain_depth;
        n.geom = e.geom;
        return n;
    }

    void validate_delta_header_against_entry(const Q4SlabDeltaHeader& h, const DiskEntry& e,
                                             const std::string& path) const {
        const std::string pkey = sha256_hex(h.parent_key);
        const auto fail = [&](const std::string& why) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta header mismatch (" + why +
                                     ") in '" + path + "'");
        };
        if (e.layout != slab_snapshot_cache_detail::DiskLayout::Delta) fail("entry layout");
        if (!e.images.empty()) fail("delta entry carries images");
        if (e.pinned_base) fail("delta entry pinned");
        if (h.token_count != static_cast<int>(e.tokens.size())) fail("token count");
        if (h.origin != e.origin || h.prefill_split != e.prefill_split) fail("origin/split");
        if (h.file_bytes != e.file_bytes) fail("file bytes");
        if (!(slab_snapshot_cache_detail::geom_from_delta_header(h) == e.geom)) fail("geometry");
        if (pkey != e.parent_key) fail("parent key");
        if (h.parent_token_count != e.parent_token_count || h.parent_origin != e.parent_origin ||
            h.parent_prefill_split != e.parent_prefill_split ||
            h.parent_pinned_base != e.parent_pinned_base) {
            fail("parent metadata");
        }
        if (h.shared_full_blocks != e.shared_full_blocks || h.chain_depth != e.chain_depth) {
            fail("shared blocks/depth");
        }
    }

    void validate_delta_graph_locked() {
        for (auto& kv : disk_) kv.second.children = 0;
        for (auto& kv : disk_) {
            DiskEntry& e = kv.second;
            const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, e.filename);
            if (e.layout == slab_snapshot_cache_detail::DiskLayout::Full ||
                e.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
                if (e.chain_depth != 0 || e.shared_full_blocks != 0 || !e.parent_key.empty()) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache full disk entry has delta metadata in '" +
                                             path + "'");
                }
                if (e.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
                    if (e.images.empty() || e.pinned_base || e.pinned) {
                        throw std::runtime_error("Fail-closed: slab snapshot cache vision disk entry metadata invalid in '" +
                                                 path + "'");
                    }
                } else if (!e.images.empty()) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache full disk entry carries images in '" +
                                             path + "'");
                }
                continue;
            }
            const bool vision_delta = e.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta;
            if (e.layout != slab_snapshot_cache_detail::DiskLayout::Delta && !vision_delta) {
                throw std::runtime_error("Fail-closed: slab snapshot cache unknown disk layout in '" + path + "'");
            }
            if (vision_delta) {
                if (e.images.empty() || e.pinned_base || e.pinned) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache vision delta entry metadata invalid in '" + path + "'");
                }
            } else {
                if (!e.images.empty()) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache delta entry carries images in '" + path + "'");
                }
                if (e.pinned_base) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache delta entry marked pinned in '" + path + "'");
                }
            }
            if (e.chain_depth == 0 || e.chain_depth > static_cast<uint32_t>(cfg_.delta_max_depth)) {
                throw std::runtime_error("Fail-closed: slab snapshot cache delta chain depth " +
                                         std::to_string(e.chain_depth) + " exceeds delta_max_depth " +
                                         std::to_string(cfg_.delta_max_depth) + " in '" + path + "'");
            }
            auto pit = disk_.find(e.parent_key);
            if (pit == disk_.end()) {
                throw std::runtime_error("Fail-closed: slab snapshot cache orphan delta entry (missing parent " +
                                         e.parent_key + ") in '" + path + "'");
            }
            const auto child = node_desc_locked(kv.first, e);
            const auto parent = node_desc_locked(pit->first, pit->second);
            if (vision_delta) {
                slab_snapshot_cache_detail::validate_vision_delta_parent_link_fields(child, parent, path);
            } else {
                slab_snapshot_cache_detail::validate_delta_parent_link_fields(child, parent, path);
            }
            if (!slab_snapshot_cache_detail::tokens_strict_prefix(pit->second.tokens, e.tokens)) {
                throw std::runtime_error("Fail-closed: slab snapshot cache delta parent tokens are not a strict prefix in '" +
                                         path + "'");
            }
            ++pit->second.children;
        }
        // Explicit cycle/full-root walk (depth relation already prevents cycles, kept fail-closed).
        for (const auto& kv : disk_) {
            if (!slab_snapshot_cache_detail::disk_layout_is_delta(kv.second.layout)) continue;
            const bool vision_delta =
                kv.second.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta;
            std::unordered_set<std::string> seen;
            seen.insert(kv.first);
            const DiskEntry* cur = &kv.second;
            int steps = 0;
            while (slab_snapshot_cache_detail::disk_layout_is_delta(cur->layout)) {
                if (++steps > kQ4SlabCacheDeltaMaxDepthLimit + 1) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache delta parent cycle for key " + kv.first);
                }
                auto pit = disk_.find(cur->parent_key);
                if (pit == disk_.end()) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache orphan delta entry for key " + kv.first);
                }
                if (!seen.insert(pit->first).second) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache delta parent cycle for key " + kv.first);
                }
                cur = &pit->second;
            }
            const auto expected_root = vision_delta
                                           ? slab_snapshot_cache_detail::DiskLayout::Vision
                                           : slab_snapshot_cache_detail::DiskLayout::Full;
            if (cur->layout != expected_root || cur->chain_depth != 0) {
                throw std::runtime_error("Fail-closed: slab snapshot cache delta chain root depth invalid for key " + kv.first);
            }
        }
    }

    void open_disk() {
        std::error_code ec;
        std::filesystem::create_directories(cfg_.dir, ec);
        if (ec) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot create dir '" + cfg_.dir +
                                     "': " + ec.message());
        }
        if (!std::filesystem::is_directory(cfg_.dir, ec) || ec) {
            throw std::runtime_error("Fail-closed: slab snapshot cache dir is not a directory: '" + cfg_.dir + "'");
        }
        std::error_code scan_ec;
        std::filesystem::directory_iterator it(cfg_.dir, scan_ec);
        if (scan_ec) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot scan dir '" + cfg_.dir +
                                     "': " + scan_ec.message());
        }
        struct Scanned {
            std::string key;
            std::string filename;
            slab_snapshot_cache_detail::DiskMeta meta;
            std::filesystem::file_time_type mtime{};
        };
        std::vector<Scanned> scanned;
        const std::filesystem::directory_iterator end;
        for (; !scan_ec && it != end; it.increment(scan_ec)) {
            const std::string name = it->path().filename().string();
            const bool q4sl_tmp = name.find(".q4sl.tmp.") != std::string::npos;
            const bool q4sld_tmp = cfg_.delta_enabled &&
                                   name.find(".q4sld.tmp.") != std::string::npos;
            const bool q4sv_tmp = cfg_.vision_cache &&
                                  name.find(".q4sv.tmp.") != std::string::npos;
            const bool q4svd_tmp = cfg_.vision_cache && cfg_.delta_enabled &&
                                   name.find(".q4svd.tmp.") != std::string::npos;
            if (q4sl_tmp || q4sld_tmp || q4sv_tmp || q4svd_tmp) {
                const std::string tmp_path = slab_snapshot_cache_detail::disk_path(cfg_.dir, name);
                if (::unlink(tmp_path.c_str()) != 0 && errno != ENOENT) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache cannot remove temp file '" +
                                             tmp_path + "': " + std::strerror(errno));
                }
                continue;
            }
            const bool ends_q4sl = name.size() >= 5 && name.compare(name.size() - 5, 5, ".q4sl") == 0;
            const bool ends_q4sld = cfg_.delta_enabled && name.size() >= 6 &&
                                    name.compare(name.size() - 6, 6, ".q4sld") == 0;
            const bool ends_q4sv = cfg_.vision_cache && name.size() >= 5 &&
                                   name.compare(name.size() - 5, 5, ".q4sv") == 0;
            const bool ends_q4svd = cfg_.vision_cache && cfg_.delta_enabled && name.size() >= 6 &&
                                    name.compare(name.size() - 6, 6, ".q4svd") == 0;
            if (!ends_q4sl && !ends_q4sld && !ends_q4sv && !ends_q4svd) continue;
            std::string key;
            if (ends_q4sl) {
                if (!slab_snapshot_cache_detail::parse_cache_filename(name, &key)) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache invalid cache filename '" + name + "'");
                }
            } else if (ends_q4sv) {
                if (!slab_snapshot_cache_detail::parse_vision_cache_filename(name, &key)) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache invalid vision cache filename '" + name + "'");
                }
            } else if (ends_q4svd) {
                if (!slab_snapshot_cache_detail::parse_vision_delta_cache_filename(name, &key)) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache invalid vision delta cache filename '" + name + "'");
                }
            } else {
                if (!slab_snapshot_cache_detail::parse_delta_cache_filename(name, &key)) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache invalid delta cache filename '" + name + "'");
                }
            }
            const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, name);
            std::error_code stat_ec;
            const std::filesystem::file_status st = it->status(stat_ec);
            if (stat_ec) {
                throw std::runtime_error("Fail-closed: slab snapshot cache cannot stat '" + path +
                                         "': " + stat_ec.message());
            }
            if (!std::filesystem::is_regular_file(st)) {
                throw std::runtime_error("Fail-closed: slab snapshot cache entry is not a regular file: '" + path + "'");
            }
            std::error_code mtime_ec;
            const std::filesystem::file_time_type mtime = it->last_write_time(mtime_ec);
            if (mtime_ec) {
                throw std::runtime_error("Fail-closed: slab snapshot cache cannot stat '" + path +
                                         "': " + mtime_ec.message());
            }
            Scanned sc;
            sc.key = key;
            sc.filename = name;
            sc.meta = ends_q4sl
                          ? slab_snapshot_cache_detail::read_disk_meta(path, key)
                          : (ends_q4sv
                                 ? slab_snapshot_cache_detail::read_disk_vision_meta(path, key)
                                 : (ends_q4svd
                                        ? slab_snapshot_cache_detail::read_disk_vision_delta_meta(path, key)
                                        : slab_snapshot_cache_detail::read_disk_delta_meta(path, key)));
            sc.mtime = mtime;
            scanned.push_back(std::move(sc));
        }
        if (scan_ec) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot scan dir '" + cfg_.dir +
                                     "': " + scan_ec.message());
        }
        std::sort(scanned.begin(), scanned.end(), [](const Scanned& a, const Scanned& b) {
            if (a.mtime != b.mtime) return a.mtime < b.mtime;
            return a.key < b.key;
        });
        for (auto& sc : scanned) {
            if (disk_.find(sc.key) != disk_.end()) {
                throw std::runtime_error("Fail-closed: slab snapshot cache duplicate disk entries for key " +
                                         sc.key + " ('" + sc.filename + "')");
            }
            DiskEntry de;
            de.filename = sc.filename;
            de.tokens = std::move(sc.meta.tokens);
            de.images = std::move(sc.meta.images);
            slab_snapshot_cache_detail::validate_layout_and_images(
                sc.meta.layout, sc.meta.pinned_base, de.images, sc.key);
            de.file_bytes = sc.meta.file_bytes; de.payload_bytes = sc.meta.payload_bytes;
            de.payload_crc = sc.meta.payload_crc;
            de.last_used = ++tick_;
            de.origin = sc.meta.origin;
            de.prefill_split = sc.meta.prefill_split;
            de.pinned_base = sc.meta.pinned_base;
            de.pinned = cfg_.system_map > 0 && sc.meta.pinned_base;
            if (de.pinned) {
                de.pinned_tick = ++pin_tick_counter_;
                ++disk_pinned_count_;
            }
            de.layout = sc.meta.layout;
            de.parent_key = sc.meta.parent_key;
            de.parent_token_count = sc.meta.parent_token_count;
            de.parent_origin = sc.meta.parent_origin;
            de.parent_prefill_split = sc.meta.parent_prefill_split;
            de.parent_pinned_base = sc.meta.parent_pinned_base;
            de.shared_full_blocks = sc.meta.shared_full_blocks;
            de.chain_depth = sc.meta.chain_depth;
            de.children = 0;
            de.id = ++next_disk_id_;
            de.geom = sc.meta.geom;
            disk_[sc.key] = std::move(de);
            disk_bytes_ += sc.meta.file_bytes;
        }
        if (cfg_.delta_enabled) {
            validate_delta_graph_locked();
            size_t full_n = 0, delta_n = 0;
            uint64_t full_b = 0, delta_b = 0;
            for (const auto& kv : disk_) {
                if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Delta) {
                    ++delta_n;
                    delta_b += kv.second.file_bytes;
                } else if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Full) {
                    ++full_n;
                    full_b += kv.second.file_bytes;
                }
            }
            std::fprintf(stderr,
                         "[kv-slab] snapshot cache disk scan: full_entries=%zu delta_entries=%zu "
                         "full_bytes=%llu delta_bytes=%llu delta_max_depth=%d\n",
                         full_n, delta_n, (unsigned long long)full_b, (unsigned long long)delta_b,
                         cfg_.delta_max_depth);
        }
        if (cfg_.vision_cache) {
            size_t vision_n = 0, vision_full_n = 0, vision_delta_n = 0;
            uint64_t vision_b = 0, vision_full_b = 0, vision_delta_b = 0;
            for (const auto& kv : disk_) {
                if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
                    ++vision_n;
                    ++vision_full_n;
                    vision_b += kv.second.file_bytes;
                    vision_full_b += kv.second.file_bytes;
                } else if (kv.second.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
                    ++vision_n;
                    ++vision_delta_n;
                    vision_b += kv.second.file_bytes;
                    vision_delta_b += kv.second.file_bytes;
                }
            }
            if (cfg_.delta_enabled) {
                std::fprintf(stderr,
                             "[kv-slab] snapshot cache disk scan: vision_entries=%zu vision_bytes=%llu "
                             "vision_full_entries=%zu vision_delta_entries=%zu vision_full_bytes=%llu "
                             "vision_delta_bytes=%llu\n",
                             vision_n, (unsigned long long)vision_b, vision_full_n, vision_delta_n,
                             (unsigned long long)vision_full_b, (unsigned long long)vision_delta_b);
            } else {
                std::fprintf(stderr,
                             "[kv-slab] snapshot cache disk scan: vision_entries=%zu vision_bytes=%llu\n",
                             vision_n, (unsigned long long)vision_b);
            }
        }
        // Startup respects loaded pin markers but applies the configured pin limit: oldest pinned
        // entries beyond the cap are unpinned (they remain normal disk LRU entries).
        while (disk_pinned_count_ > (size_t)cfg_.system_map) {
            auto oldest = disk_.end();
            for (auto it = disk_.begin(); it != disk_.end(); ++it) {
                if (!it->second.pinned) continue;
                if (oldest == disk_.end() || it->second.pinned_tick < oldest->second.pinned_tick) oldest = it;
            }
            if (oldest == disk_.end()) {
                disk_pinned_count_ = 0;
                break;
            }
            oldest->second.pinned = false;
            oldest->second.pinned_tick = 0;
            --disk_pinned_count_;
        }
        enforce_disk_budget_locked();
    }

    void protect_parent_locked(const std::string& key) {
        if (key.empty()) throw std::runtime_error("Fail-closed: slab snapshot cache empty delta parent key");
        ++protect_counts_[key];
    }

    void unprotect_parent_locked(const std::string& key) {
        auto it = protect_counts_.find(key);
        if (it == protect_counts_.end()) return;
        if (--it->second <= 0) protect_counts_.erase(it);
    }

    bool is_protected_locked(const std::string& key) const {
        auto it = protect_counts_.find(key);
        return it != protect_counts_.end() && it->second > 0;
    }

    void release_job_protection_locked(DiskJob& job) {
        if (!job.protects_parent) return;
        unprotect_parent_locked(job.parent_key);
        job.protects_parent = false;
    }

    void acquire_job_protection_locked(DiskJob& job) {
        if (!slab_snapshot_cache_detail::disk_layout_is_delta(job.layout) || job.protects_parent) return;
        protect_parent_locked(job.parent_key);
        job.protects_parent = true;
    }

    std::unordered_map<std::string, DiskEntry>::iterator
    disk_evict_victim_locked(const std::string* exclude_key) {
        auto skipped = [&](const std::string& key, const DiskEntry& e) {
            if (exclude_key && key == *exclude_key) return true;
            if (is_protected_locked(key)) return true;
            if (!inflight_key_.empty() && key == inflight_key_) return true;
            if (e.children != 0) return true; // protect non-leaf parents from direct eviction
            return false;
        };
        auto victim = disk_.end();
        // Leaf-first: unpinned leaves, oldest LRU first.
        for (auto it = disk_.begin(); it != disk_.end(); ++it) {
            if (skipped(it->first, it->second)) continue;
            if (it->second.pinned) continue;
            if (victim == disk_.end() || it->second.last_used < victim->second.last_used) victim = it;
        }
        if (victim != disk_.end()) return victim;
        // All-pinned fallback (P1 semantics): oldest pinned leaf.
        for (auto it = disk_.begin(); it != disk_.end(); ++it) {
            if (skipped(it->first, it->second)) continue;
            if (!it->second.pinned) continue;
            if (victim == disk_.end() || it->second.pinned_tick < victim->second.pinned_tick) victim = it;
        }
        return victim;
    }

    void enforce_disk_budget_locked() {
        while (!disk_.empty() &&
               ((int)disk_.size() > cfg_.disk_max_entries || disk_bytes_ > cfg_.disk_max_bytes)) {
            auto victim = disk_evict_victim_locked(nullptr);
            if (victim == disk_.end()) break;
            remove_disk_entry_locked(victim);
        }
    }

    void remove_disk_entry_locked(std::unordered_map<std::string, DiskEntry>::iterator it) {
        if (slab_snapshot_cache_detail::disk_layout_is_delta(it->second.layout)) {
            auto pit = disk_.find(it->second.parent_key);
            if (pit == disk_.end() || pit->first == it->first) {
                throw std::runtime_error("Fail-closed: slab snapshot cache delta entry missing parent while removing " +
                                         it->first);
            }
        }
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, it->second.filename);
        if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot remove disk entry '" + path +
                                     "': " + std::strerror(errno));
        }
        if (slab_snapshot_cache_detail::disk_layout_is_delta(it->second.layout)) {
            auto pit = disk_.find(it->second.parent_key);
            if (pit != disk_.end() && pit->second.children > 0) --pit->second.children;
        }
        if (it->second.pinned && disk_pinned_count_ > 0) --disk_pinned_count_;
        disk_bytes_ -= it->second.file_bytes;
        disk_.erase(it);
    }

    void remove_disk_descendants_locked(const std::string& parent_key) {
        for (;;) {
            std::string child_key;
            for (const auto& kv : disk_) {
                if (slab_snapshot_cache_detail::disk_layout_is_delta(kv.second.layout) &&
                    kv.second.parent_key == parent_key) {
                    child_key = kv.first;
                    break;
                }
            }
            if (child_key.empty()) break;
            remove_disk_descendants_locked(child_key);
            auto it = disk_.find(child_key);
            if (it == disk_.end()) continue;
            remove_disk_entry_locked(it);
        }
    }

    // Prepare disk budget/evictions for writing `new_bytes` under `key`. Keeps an existing same-key
    // catalog entry intact until the new atomic write succeeds (its old bytes are subtracted from
    // the projected budget). Returns false when the new file cannot fit the disk budget.
    bool prepare_disk_write_locked(const std::string& key, size_t new_bytes) {
        if (cfg_.disk_max_entries <= 0 || new_bytes > cfg_.disk_max_bytes) return false;
        bool has_old = disk_.find(key) != disk_.end();
        uint64_t old_bytes = has_old ? disk_.find(key)->second.file_bytes : 0;
        while (!disk_.empty()) {
            const size_t old_count = disk_.count(key) ? 1u : 0u;
            const size_t proj_count = disk_.size() - old_count + 1u;
            const size_t proj_bytes = disk_bytes_ - (size_t)old_bytes + new_bytes;
            if (proj_count <= (size_t)cfg_.disk_max_entries && proj_bytes <= cfg_.disk_max_bytes) break;
            auto victim = disk_evict_victim_locked(&key);
            if (victim == disk_.end()) return false;
            remove_disk_entry_locked(victim);
        }
        const size_t old_count = disk_.count(key) ? 1u : 0u;
        return (disk_.size() - old_count + 1u) <= (size_t)cfg_.disk_max_entries &&
               (disk_bytes_ - (size_t)old_bytes + new_bytes) <= cfg_.disk_max_bytes;
    }

    bool finish_disk_write_locked(const DiskJob& job, const Q4SlabSnapshot& snap) {
        if (job.layout == slab_snapshot_cache_detail::DiskLayout::Delta) {
            auto pit = disk_.find(job.parent_key);
            if (pit == disk_.end() || pit->second.id != job.parent_id) return false;
            const DiskEntry& p = pit->second;
            const Q4SlabDeltaParentInfo& pi = job.parent_info;
            if (slab_snapshot_cache_detail::disk_layout_is_vision(p.layout) || !p.images.empty() ||
                p.tokens.size() != pi.parent_token_count || p.origin != pi.parent_origin ||
                p.prefill_split != pi.parent_prefill_split ||
                p.pinned_base != pi.parent_pinned_base ||
                p.chain_depth + 1 != pi.chain_depth || pi.shared_full_blocks == 0 ||
                pi.shared_full_blocks != p.tokens.size() / Q4CowBuf::kBlockTokens ||
                !(p.geom == slab_snapshot_cache_detail::geom_from_snapshot(snap))) {
                return false;
            }
            const Sha256Digest d = q4_slab_snapshot_cache_key_for_origin(
                p.tokens.data(), (int)p.tokens.size(), p.origin);
            if (!(d == pi.parent_key) || sha256_hex(d) != job.parent_key) return false;
        } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
            auto pit = disk_.find(job.parent_key);
            if (pit == disk_.end() || pit->second.id != job.parent_id) return false;
            const DiskEntry& p = pit->second;
            const Q4SlabDeltaParentInfo& pi = job.parent_info;
            if (!slab_snapshot_cache_detail::disk_layout_is_vision(p.layout) || p.images.empty() ||
                !slab_snapshot_cache_detail::snapshot_images_equal(p.images, snap.images) ||
                p.tokens.size() != pi.parent_token_count || p.origin != pi.parent_origin ||
                p.origin != snap.origin || p.prefill_split != pi.parent_prefill_split ||
                p.prefill_split != snap.prefill_split || p.pinned_base ||
                pi.parent_pinned_base || p.chain_depth + 1 != pi.chain_depth ||
                pi.shared_full_blocks == 0 ||
                pi.shared_full_blocks !=
                    std::min(static_cast<uint32_t>(p.tokens.size() / Q4CowBuf::kBlockTokens),
                             static_cast<uint32_t>(snap.tokens.size() / Q4CowBuf::kBlockTokens)) ||
                !(p.geom == slab_snapshot_cache_detail::geom_from_snapshot(snap))) {
                return false;
            }
            const Sha256Digest d = q4_slab_snapshot_cache_key_for_origin_vision(
                p.tokens, p.images, p.origin);
            if (!(d == pi.parent_key) || sha256_hex(d) != job.parent_key) return false;
        }
        auto old = disk_.find(job.key_hex);
        std::string old_filename;
        if (old != disk_.end()) {
            if (old->second.children != 0) return false; // should have been cascaded in prepare
            old_filename = old->second.filename;
            if (old_filename != job.filename) {
                const std::string old_path =
                    slab_snapshot_cache_detail::disk_path(cfg_.dir, old_filename);
                if (::unlink(old_path.c_str()) != 0 && errno != ENOENT) {
                    return false;
                }
            }
            if (slab_snapshot_cache_detail::disk_layout_is_delta(old->second.layout)) {
                auto opit = disk_.find(old->second.parent_key);
                if (opit != disk_.end() && opit->second.children > 0) --opit->second.children;
            }
            if (old->second.pinned && disk_pinned_count_ > 0) --disk_pinned_count_;
            disk_bytes_ -= old->second.file_bytes;
            disk_.erase(old);
        }
        slab_snapshot_cache_detail::validate_layout_and_images(job.layout, snap.pinned_base, snap.images,
                                                                job.key_hex);
        DiskEntry de;
        de.filename = job.filename;
        de.tokens = snap.tokens;
        de.images = snap.images;
        de.file_bytes = (uint64_t)job.file_bytes;
        de.payload_bytes = job.payload_identity.bytes; de.payload_crc = job.payload_identity.crc; de.last_used = ++tick_;
        de.origin = snap.origin;
        de.prefill_split = snap.prefill_split;
        de.pinned_base = snap.pinned_base;
        de.pinned = cfg_.system_map > 0 && snap.pinned_base;
        de.layout = job.layout;
        if (slab_snapshot_cache_detail::disk_layout_is_delta(job.layout)) {
            de.parent_key = job.parent_key;
            de.parent_token_count = job.parent_info.parent_token_count;
            de.parent_origin = job.parent_info.parent_origin;
            de.parent_prefill_split = job.parent_info.parent_prefill_split;
            de.parent_pinned_base = job.parent_info.parent_pinned_base;
            de.shared_full_blocks = job.parent_info.shared_full_blocks;
            de.chain_depth = job.parent_info.chain_depth;
            auto pit = disk_.find(job.parent_key);
            if (pit == disk_.end()) return false;
            ++pit->second.children;
        } else {
            de.chain_depth = 0;
        }
        de.geom = slab_snapshot_cache_detail::geom_from_snapshot(snap);
        de.children = 0;
        de.id = ++next_disk_id_;
        if (de.pinned) {
            while (disk_pinned_count_ >= (size_t)cfg_.system_map) {
                auto oldest = disk_.end();
                for (auto it = disk_.begin(); it != disk_.end(); ++it) {
                    if (!it->second.pinned) continue;
                    if (oldest == disk_.end() || it->second.pinned_tick < oldest->second.pinned_tick) oldest = it;
                }
                if (oldest == disk_.end()) {
                    disk_pinned_count_ = 0;
                    break;
                }
                oldest->second.pinned = false;
                oldest->second.pinned_tick = 0;
                --disk_pinned_count_;
            }
            de.pinned_tick = ++pin_tick_counter_;
            ++disk_pinned_count_;
        }
        disk_bytes_ += job.file_bytes;
        disk_[job.key_hex] = std::move(de);
        if (job.layout == slab_snapshot_cache_detail::DiskLayout::Delta) {
            ++delta_disk_writes_;
        } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
            ++vision_disk_writes_;
            ++vision_delta_disk_writes_;
        } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
            ++vision_disk_writes_;
            ++vision_full_disk_writes_;
            if (cfg_.delta_enabled) ++vision_delta_fallbacks_;
        } else {
            ++full_disk_writes_;
            if (cfg_.delta_enabled) ++delta_fallbacks_;
        }
        if (cfg_.delta_enabled &&
            (job.layout == slab_snapshot_cache_detail::DiskLayout::Full ||
             job.layout == slab_snapshot_cache_detail::DiskLayout::Delta)) {
            const size_t full_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(snap);
            if (job.layout == slab_snapshot_cache_detail::DiskLayout::Delta) {
                std::fprintf(stderr,
                             "[kv-slab] snapshot cache disk write: key=%s layout=delta parent=%s depth=%u "
                             "shared_blocks=%u file_bytes=%llu full_bytes=%zu\n",
                             job.key_hex.c_str(), job.parent_key.c_str(),
                             (unsigned)job.parent_info.chain_depth,
                             (unsigned)job.parent_info.shared_full_blocks,
                             (unsigned long long)job.file_bytes, full_bytes);
            } else {
                std::fprintf(stderr,
                             "[kv-slab] snapshot cache disk write: key=%s layout=full parent=- depth=0 "
                             "shared_blocks=0 file_bytes=%llu full_bytes=%zu reason=%s\n",
                             job.key_hex.c_str(), (unsigned long long)job.file_bytes, full_bytes,
                             job.fallback_reason.empty() ? "none" : job.fallback_reason.c_str());
            }
        }
        if (cfg_.vision_cache && job.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
            const size_t full_bytes = slab_snapshot_cache_detail::vision_snapshot_file_bytes(snap);
            if (cfg_.delta_enabled) {
                std::fprintf(stderr,
                             "[kv-slab] snapshot cache disk write: key=%s layout=vision parent=- depth=0 "
                             "shared_blocks=0 file_bytes=%llu full_bytes=%zu images=%zu reason=%s\n",
                             job.key_hex.c_str(), (unsigned long long)job.file_bytes, full_bytes,
                             snap.images.size(),
                             job.fallback_reason.empty() ? "none" : job.fallback_reason.c_str());
            } else {
                std::fprintf(stderr,
                             "[kv-slab] snapshot cache disk write: key=%s layout=vision parent=- depth=0 "
                             "shared_blocks=0 file_bytes=%llu full_bytes=%zu images=%zu\n",
                             job.key_hex.c_str(), (unsigned long long)job.file_bytes, full_bytes,
                             snap.images.size());
            }
        }
        if (cfg_.vision_cache && cfg_.delta_enabled &&
            job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
            const size_t full_bytes = slab_snapshot_cache_detail::vision_snapshot_file_bytes(snap);
            std::fprintf(stderr,
                         "[kv-slab] snapshot cache disk write: key=%s layout=vision_delta parent=%s depth=%u "
                         "shared_blocks=%u file_bytes=%llu full_bytes=%zu images=%zu\n",
                         job.key_hex.c_str(), job.parent_key.c_str(),
                         (unsigned)job.parent_info.chain_depth,
                         (unsigned)job.parent_info.shared_full_blocks,
                         (unsigned long long)job.file_bytes, full_bytes, snap.images.size());
        }
        return true;
    }

    DiskJob make_full_job_locked(const std::shared_ptr<Q4SlabSnapshot>& snap, const std::string& key,
                                 const std::string& reason) const {
        DiskJob job;
        job.snap = snap;
        job.key_hex = key;
        job.layout = slab_snapshot_cache_detail::DiskLayout::Full;
        job.filename = key + ".q4sl";
        job.file_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(*snap);
        job.fallback_reason = reason;
        return job;
    }

    DiskJob make_vision_job_locked(const std::shared_ptr<Q4SlabSnapshot>& snap, const std::string& key,
                                   const std::string& reason) const {
        DiskJob job;
        job.snap = snap;
        job.key_hex = key;
        job.layout = slab_snapshot_cache_detail::DiskLayout::Vision;
        job.filename = key + ".q4sv";
        job.file_bytes = slab_snapshot_cache_detail::vision_snapshot_file_bytes(*snap);
        job.fallback_reason = reason;
        return job;
    }

    DiskJob choose_disk_plan_locked(const std::shared_ptr<Q4SlabSnapshot>& snap,
                                    const std::string& key) const {
        struct Best {
            bool has = false;
            int shared = 0;
            uint32_t depth = 0;
            uint64_t last_used = 0;
            std::string key;
        };
        if (!snap->images.empty()) {
            if (!cfg_.delta_enabled) return make_vision_job_locked(snap, key, "");
            if (snap->pinned_base) return make_vision_job_locked(snap, key, "pinned_base");
            if (snap->tokens.size() <= static_cast<size_t>(Q4CowBuf::kBlockTokens)) {
                return make_vision_job_locked(snap, key, "no_parent");
            }
            try {
                slab_snapshot_detail::validate_vision_delta_snapshot_layout(*snap, 1, "vision delta selection");
                if (snap->snap.gdn_state_dtype != snap->gdn_state_dtype) {
                    throw std::runtime_error("GDN dtype mismatch");
                }
            } catch (const std::exception&) {
                return make_vision_job_locked(snap, key, "noncanonical");
            }
            const auto snap_geom = slab_snapshot_cache_detail::geom_from_snapshot(*snap);
            Best best;
            bool saw_prefix_candidate = false;
            bool saw_depth_reject = false;
            for (const auto& kv : disk_) {
                const DiskEntry& p = kv.second;
                if (kv.first == key) continue;
                if (!inflight_key_.empty() && kv.first == inflight_key_) continue;
                if (!slab_snapshot_cache_detail::disk_layout_is_vision(p.layout) || p.images.empty()) continue;
                if (!slab_snapshot_cache_detail::snapshot_images_equal(p.images, snap->images)) continue;
                if (p.origin != snap->origin || p.prefill_split != snap->prefill_split) continue;
                if (p.pinned_base || p.pinned) continue;
                if (!(p.geom == snap_geom)) continue;
                if (!slab_snapshot_cache_detail::tokens_strict_prefix(p.tokens, snap->tokens)) continue;
                const int shared = static_cast<int>(std::min(
                    static_cast<uint32_t>(p.tokens.size() / Q4CowBuf::kBlockTokens),
                    static_cast<uint32_t>(snap->tokens.size() / Q4CowBuf::kBlockTokens)));
                if (shared <= 0) continue;
                saw_prefix_candidate = true;
                if (static_cast<int>(p.chain_depth) + 1 > cfg_.delta_max_depth) {
                    saw_depth_reject = true;
                    continue;
                }
                bool take = !best.has;
                if (best.has) {
                    if (shared > best.shared) take = true;
                    else if (shared == best.shared) {
                        if (p.chain_depth < best.depth) take = true;
                        else if (p.chain_depth == best.depth) {
                            if (p.last_used > best.last_used) take = true;
                            else if (p.last_used == best.last_used && kv.first < best.key) take = true;
                        }
                    }
                }
                if (take) best = Best{true, shared, p.chain_depth, p.last_used, kv.first};
            }
            if (!best.has) {
                return make_vision_job_locked(snap, key,
                                              saw_prefix_candidate && saw_depth_reject ? "depth_limit"
                                                                                       : "no_parent");
            }
            const auto& parent = disk_.at(best.key);
            const size_t full_bytes = slab_snapshot_cache_detail::vision_snapshot_file_bytes(*snap);
            const size_t delta_bytes =
                q4_slab_snapshot_vision_delta_file_bytes(*snap, static_cast<uint32_t>(best.shared));
            if (delta_bytes >= full_bytes ||
                full_bytes - delta_bytes < std::max<size_t>(1, full_bytes / 8)) {
                return make_vision_job_locked(snap, key, "threshold");
            }
            DiskJob job;
            job.snap = snap;
            job.key_hex = key;
            job.layout = slab_snapshot_cache_detail::DiskLayout::VisionDelta;
            job.filename = key + ".q4svd";
            job.file_bytes = delta_bytes;
            job.parent_key = best.key;
            job.parent_id = parent.id;
            const Sha256Digest pdigest = q4_slab_snapshot_cache_key_for_origin_vision(
                parent.tokens, parent.images, parent.origin);
            if (sha256_hex(pdigest) != best.key) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache vision delta parent catalog key mismatch");
            }
            job.parent_info.parent_key = pdigest;
            job.parent_info.parent_token_count = static_cast<uint32_t>(parent.tokens.size());
            job.parent_info.parent_origin = parent.origin;
            job.parent_info.parent_prefill_split = parent.prefill_split;
            job.parent_info.parent_pinned_base = parent.pinned_base;
            job.parent_info.shared_full_blocks = static_cast<uint32_t>(best.shared);
            job.parent_info.chain_depth = parent.chain_depth + 1;
            job.parent_tokens = parent.tokens;
            job.parent_images = parent.images;
            return job;
        }
        if (!cfg_.delta_enabled) return make_full_job_locked(snap, key, "");
        if (snap->pinned_base) return make_full_job_locked(snap, key, "pinned_base");
        if (snap->tokens.size() <= static_cast<size_t>(Q4CowBuf::kBlockTokens)) {
            return make_full_job_locked(snap, key, "no_parent");
        }
        try {
            slab_snapshot_detail::validate_delta_snapshot_layout(*snap, 1, "delta selection");
            if (snap->snap.gdn_state_dtype != snap->gdn_state_dtype) {
                throw std::runtime_error("GDN dtype mismatch");
            }
        } catch (const std::exception&) {
            return make_full_job_locked(snap, key, "noncanonical");
        }
        const auto snap_geom = slab_snapshot_cache_detail::geom_from_snapshot(*snap);
        Best best;
        bool saw_prefix_candidate = false;
        bool saw_depth_reject = false;
        for (const auto& kv : disk_) {
            const DiskEntry& p = kv.second;
            if (kv.first == key) continue;
            if (!inflight_key_.empty() && kv.first == inflight_key_) continue;
            if (slab_snapshot_cache_detail::disk_layout_is_vision(p.layout) || !p.images.empty()) continue;
            if (p.origin != snap->origin || p.prefill_split != snap->prefill_split) continue;
            if (!(p.geom == snap_geom)) continue;
            if (!slab_snapshot_cache_detail::tokens_strict_prefix(p.tokens, snap->tokens)) continue;
            const int shared = static_cast<int>(p.tokens.size() / Q4CowBuf::kBlockTokens);
            if (shared <= 0) continue;
            saw_prefix_candidate = true;
            if (static_cast<int>(p.chain_depth) + 1 > cfg_.delta_max_depth) {
                saw_depth_reject = true;
                continue;
            }
            bool take = !best.has;
            if (best.has) {
                if (shared > best.shared) take = true;
                else if (shared == best.shared) {
                    if (p.chain_depth < best.depth) take = true;
                    else if (p.chain_depth == best.depth) {
                        if (p.last_used > best.last_used) take = true;
                        else if (p.last_used == best.last_used && kv.first < best.key) take = true;
                    }
                }
            }
            if (take) best = Best{true, shared, p.chain_depth, p.last_used, kv.first};
        }
        if (!best.has) {
            return make_full_job_locked(snap, key,
                                        saw_prefix_candidate && saw_depth_reject ? "depth_limit" : "no_parent");
        }
        const auto& parent = disk_.at(best.key);
        const size_t full_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(*snap);
        const size_t delta_bytes =
            q4_slab_snapshot_delta_file_bytes(*snap, static_cast<uint32_t>(best.shared));
        if (delta_bytes >= full_bytes ||
            full_bytes - delta_bytes < std::max<size_t>(1, full_bytes / 8)) {
            return make_full_job_locked(snap, key, "threshold");
        }
        DiskJob job;
        job.snap = snap;
        job.key_hex = key;
        job.layout = slab_snapshot_cache_detail::DiskLayout::Delta;
        job.filename = key + ".q4sld";
        job.file_bytes = delta_bytes;
        job.parent_key = best.key;
        job.parent_id = parent.id;
        const Sha256Digest pdigest = q4_slab_snapshot_cache_key_for_origin(
            parent.tokens.data(), (int)parent.tokens.size(), parent.origin);
        if (sha256_hex(pdigest) != best.key) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta parent catalog key mismatch");
        }
        job.parent_info.parent_key = pdigest;
        job.parent_info.parent_token_count = static_cast<uint32_t>(parent.tokens.size());
        job.parent_info.parent_origin = parent.origin;
        job.parent_info.parent_prefill_split = parent.prefill_split;
        job.parent_info.parent_pinned_base = parent.pinned_base;
        job.parent_info.shared_full_blocks = static_cast<uint32_t>(best.shared);
        job.parent_info.chain_depth = parent.chain_depth + 1;
        job.parent_tokens = parent.tokens;
        return job;
    }

    bool prepare_job_locked(DiskJob& job) {
        if (!job.snap) return false;
        const std::string key = job.key_hex;
        if (!inflight_key_.empty() && inflight_key_ == key) return false;
        if (is_protected_locked(key)) return false;
        auto old = disk_.find(key);
        if (old != disk_.end() && old->second.children > 0) {
            remove_disk_descendants_locked(key);
        }
        if (job.layout == slab_snapshot_cache_detail::DiskLayout::Delta ||
            job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
            const bool vision_job =
                job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta;
            acquire_job_protection_locked(job);
            bool parent_ok = false;
            auto pit = disk_.find(job.parent_key);
            if (pit != disk_.end() && pit->second.id == job.parent_id) {
                const DiskEntry& p = pit->second;
                const Q4SlabDeltaParentInfo& pi = job.parent_info;
                if (vision_job) {
                    if (slab_snapshot_cache_detail::disk_layout_is_vision(p.layout) &&
                        !p.images.empty() &&
                        slab_snapshot_cache_detail::snapshot_images_equal(p.images, job.snap->images) &&
                        !p.pinned_base && !p.pinned && !pi.parent_pinned_base &&
                        p.tokens.size() == pi.parent_token_count && p.origin == pi.parent_origin &&
                        p.prefill_split == pi.parent_prefill_split &&
                        p.origin == job.snap->origin &&
                        p.prefill_split == job.snap->prefill_split &&
                        pi.chain_depth == p.chain_depth + 1 && pi.shared_full_blocks > 0 &&
                        pi.shared_full_blocks ==
                            std::min(static_cast<uint32_t>(p.tokens.size() / Q4CowBuf::kBlockTokens),
                                     static_cast<uint32_t>(job.snap->tokens.size() /
                                                           Q4CowBuf::kBlockTokens)) &&
                        p.geom == slab_snapshot_cache_detail::geom_from_snapshot(*job.snap)) {
                        const Sha256Digest d = q4_slab_snapshot_cache_key_for_origin_vision(
                            p.tokens, p.images, p.origin);
                        if (d == pi.parent_key && sha256_hex(d) == job.parent_key) parent_ok = true;
                    }
                } else if (!slab_snapshot_cache_detail::disk_layout_is_vision(p.layout) &&
                           p.images.empty() &&
                           p.tokens.size() == pi.parent_token_count &&
                           p.origin == pi.parent_origin &&
                           p.prefill_split == pi.parent_prefill_split &&
                           p.pinned_base == pi.parent_pinned_base &&
                           pi.chain_depth == p.chain_depth + 1 && pi.shared_full_blocks > 0 &&
                           pi.shared_full_blocks == p.tokens.size() / Q4CowBuf::kBlockTokens &&
                           p.geom == slab_snapshot_cache_detail::geom_from_snapshot(*job.snap)) {
                    const Sha256Digest d = q4_slab_snapshot_cache_key_for_origin(
                        p.tokens.data(), (int)p.tokens.size(), p.origin);
                    if (d == pi.parent_key && sha256_hex(d) == job.parent_key) parent_ok = true;
                }
            }
            if (parent_ok && prepare_disk_write_locked(key, job.file_bytes)) return true;
            job.fallback_reason = parent_ok ? "budget" : "parent_changed";
            release_job_protection_locked(job);
            if (vision_job) {
                job.layout = slab_snapshot_cache_detail::DiskLayout::Vision;
                job.filename = key + ".q4sv";
                job.file_bytes = slab_snapshot_cache_detail::vision_snapshot_file_bytes(*job.snap);
            } else {
                job.layout = slab_snapshot_cache_detail::DiskLayout::Full;
                job.filename = key + ".q4sl";
                job.file_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(*job.snap);
            }
            job.parent_key.clear();
            job.parent_id = 0;
            job.parent_info = Q4SlabDeltaParentInfo{};
            job.parent_tokens.clear();
            job.parent_images.clear();
        }
        if (job.filename.empty()) {
            if (job.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
                job.filename = key + ".q4sv";
            } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
                job.filename = key + ".q4svd";
            } else {
                job.filename = key + ".q4sl";
            }
        }
        if (job.file_bytes == 0) {
            if (job.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
                job.file_bytes = slab_snapshot_cache_detail::vision_snapshot_file_bytes(*job.snap);
            } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
                job.file_bytes = q4_slab_snapshot_vision_delta_file_bytes(
                    *job.snap, job.parent_info.shared_full_blocks);
            } else {
                job.file_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(*job.snap);
            }
        }
        return prepare_disk_write_locked(key, job.file_bytes);
    }

    bool persist_disk_sync_locked(const std::shared_ptr<Q4SlabSnapshot>& snap,
                                  const std::string& key) {
        if (!snap) return false;
        DiskJob job = choose_disk_plan_locked(snap, key);
        if (slab_snapshot_cache_detail::try_skip_unchanged(
                disk_, job, tick_, unchanged_disk_skips_)) {
            return true;
        }
        if (!prepare_job_locked(job)) return false;
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, job.filename);
        try {
            Q4SlabPayloadIdentity identity;
            if (job.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
                save_q4_slab_snapshot_vision(path, *snap, &identity);
            } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
                save_q4_slab_snapshot_vision_delta(path, *snap, job.parent_info, job.parent_tokens,
                                                   job.parent_images, &identity);
            } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::Delta) {
                save_q4_slab_snapshot_delta(path, *snap, job.parent_info, job.parent_tokens,
                                            &identity);
            } else {
                save_q4_slab_snapshot(path, *snap, &identity);
            }
            job.payload_identity = identity;
            if (!finish_disk_write_locked(job, *snap)) {
                ::unlink(path.c_str());
                release_job_protection_locked(job);
                return false;
            }
            release_job_protection_locked(job);
            return true;
        } catch (...) {
            release_job_protection_locked(job);
            throw;
        }
    }

    std::shared_ptr<Q4SlabSnapshot> load_disk_snapshot_by_key_locked(
        const std::string& key, int depth, std::unordered_set<std::string>& visited) {
        if (depth > kQ4SlabCacheDeltaMaxDepthLimit + 1) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta load depth exceeded for key " + key);
        }
        auto it = disk_.find(key);
        if (it == disk_.end()) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk entry missing for key " + key);
        }
        const DiskEntry& e = it->second;
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, e.filename);
        struct FdGuard {
            int fd = -1;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        } g;
        g.fd = ::open(path.c_str(), O_RDONLY);
        if (g.fd < 0) {
            throw std::runtime_error("Fail-closed: cannot open snapshot file '" + path + "': " +
                                     std::strerror(errno));
        }
        const auto node = node_desc_locked(key, e);
        if (e.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
            auto snap = std::make_shared<Q4SlabSnapshot>(load_q4_slab_snapshot_vision_from_fd(g.fd, path));
            slab_snapshot_cache_detail::validate_snapshot_against_node(*snap, node, &e.tokens, path);
            return snap;
        }
        if (e.layout == slab_snapshot_cache_detail::DiskLayout::Full) {
            auto snap = std::make_shared<Q4SlabSnapshot>(load_q4_slab_snapshot_from_fd(g.fd, path));
            slab_snapshot_cache_detail::validate_snapshot_against_node(*snap, node, &e.tokens, path);
            return snap;
        }
        if (!visited.insert(key).second) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta parent cycle at key " + key);
        }
        if (e.chain_depth == 0 || e.chain_depth > static_cast<uint32_t>(cfg_.delta_max_depth)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta chain depth invalid for key " + key);
        }
        if (e.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
            const Q4SlabVisionDeltaHeader hdr =
                read_q4_slab_vision_delta_header_from_fd(g.fd, path);
            slab_snapshot_cache_detail::validate_vision_delta_header_against_node(hdr, node, path);
            const std::string pkey = sha256_hex(hdr.parent_key);
            if (pkey != e.parent_key) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache vision delta parent key mismatch in '" + path + "'");
            }
            auto pit = disk_.find(pkey);
            if (pit == disk_.end()) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache orphan vision delta entry (missing parent " +
                    pkey + ") in '" + path + "'");
            }
            const DiskEntry& pe = pit->second;
            const auto pnode = node_desc_locked(pkey, pe);
            slab_snapshot_cache_detail::validate_vision_delta_parent_link_fields(node, pnode, path);
            if (!slab_snapshot_cache_detail::tokens_strict_prefix(pe.tokens, e.tokens)) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache vision delta parent tokens are not a strict prefix in '" +
                    path + "'");
            }
            std::shared_ptr<Q4SlabSnapshot> parent_snap;
            auto mit = mem_map_.find(pkey);
            if (mit != mem_map_.end()) {
                parent_snap = mit->second->snap;
                if (!parent_snap || parent_snap->images.empty() ||
                    !slab_snapshot_cache_detail::snapshot_images_equal(parent_snap->images, pe.images) ||
                    parent_snap->tokens != pe.tokens || parent_snap->origin != pe.origin ||
                    parent_snap->prefill_split != pe.prefill_split ||
                    parent_snap->pinned_base != pe.pinned_base ||
                    !(slab_snapshot_cache_detail::geom_from_snapshot(*parent_snap) == pe.geom)) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache resident vision delta parent metadata mismatch for key " +
                        pkey);
                }
            } else {
                parent_snap = load_disk_snapshot_by_key_locked(pkey, depth + 1, visited);
            }
            if (!parent_snap ||
                !slab_snapshot_cache_detail::snapshot_images_equal(parent_snap->images, e.images)) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache vision delta parent image metadata mismatch for key " +
                    pkey);
            }
            const Sha256Digest pdigest = q4_slab_snapshot_cache_key_for_origin_vision(
                parent_snap->tokens, parent_snap->images, parent_snap->origin);
            if (pdigest != hdr.parent_key) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache vision delta parent key mismatch in '" + path + "'");
            }
            auto snap = std::make_shared<Q4SlabSnapshot>(
                load_q4_slab_snapshot_vision_delta_from_fd(g.fd, path, *parent_snap));
            slab_snapshot_cache_detail::validate_snapshot_against_node(*snap, node, &e.tokens, path);
            return snap;
        }
        const Q4SlabDeltaHeader hdr = read_q4_slab_delta_header_from_fd(g.fd, path);
        validate_delta_header_against_entry(hdr, e, path);
        const std::string pkey = sha256_hex(hdr.parent_key);
        if (pkey != e.parent_key) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta parent key mismatch in '" + path + "'");
        }
        auto pit = disk_.find(pkey);
        if (pit == disk_.end()) {
            throw std::runtime_error("Fail-closed: slab snapshot cache orphan delta entry (missing parent " +
                                     pkey + ") in '" + path + "'");
        }
        const DiskEntry& pe = pit->second;
        const auto pnode = node_desc_locked(pkey, pe);
        slab_snapshot_cache_detail::validate_delta_parent_link_fields(node, pnode, path);
        if (!slab_snapshot_cache_detail::tokens_strict_prefix(pe.tokens, e.tokens)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta parent tokens are not a strict prefix in '" +
                                     path + "'");
        }
        std::shared_ptr<Q4SlabSnapshot> parent_snap;
        auto mit = mem_map_.find(pkey);
        if (mit != mem_map_.end()) {
            parent_snap = mit->second->snap;
            if (!parent_snap || !parent_snap->images.empty() || parent_snap->tokens != pe.tokens ||
                parent_snap->origin != pe.origin || parent_snap->prefill_split != pe.prefill_split ||
                parent_snap->pinned_base != pe.pinned_base) {
                throw std::runtime_error("Fail-closed: slab snapshot cache resident delta parent metadata mismatch for key " +
                                         pkey);
            }
        } else {
            parent_snap = load_disk_snapshot_by_key_locked(pkey, depth + 1, visited);
        }
        const Sha256Digest pdigest = q4_slab_snapshot_cache_key_for_origin(
            parent_snap->tokens.data(), (int)parent_snap->tokens.size(), parent_snap->origin);
        if (pdigest != hdr.parent_key) {
            throw std::runtime_error("Fail-closed: slab snapshot cache delta parent key mismatch in '" + path + "'");
        }
        auto snap = std::make_shared<Q4SlabSnapshot>(
            load_q4_slab_snapshot_delta_from_fd(g.fd, path, *parent_snap));
        slab_snapshot_cache_detail::validate_snapshot_against_node(*snap, node, &e.tokens, path);
        return snap;
    }

    std::shared_ptr<Q4SlabSnapshot> load_disk_entry_locked(const std::string& key) {
        std::unordered_set<std::string> visited;
        auto snap = load_disk_snapshot_by_key_locked(key, 0, visited);
        auto it = disk_.find(key);
        if (it != disk_.end()) it->second.last_used = ++tick_;
        return snap;
    }

    Preview open_disk_preview_locked(const std::string& key, const DiskEntry& de, int prefix_len) {
        if ((int)de.tokens.size() != prefix_len) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata length mismatch for key " + key);
        }
        Preview p;
        p.disk_match = true;
        p.prefix_len = prefix_len;
        p.origin = de.origin;
        p.prefill_split = de.prefill_split;
        p.pinned_base = de.pinned_base;
        p.file_bytes = de.file_bytes;
        p.key_hex = key;
        p.filename = de.filename;
        p.tokens = de.tokens;
        p.images = de.images;
        p.layout = de.layout;
        p.parent_key = de.parent_key;
        p.parent_token_count = de.parent_token_count;
        p.parent_origin = de.parent_origin;
        p.parent_prefill_split = de.parent_prefill_split;
        p.parent_pinned_base = de.parent_pinned_base;
        p.shared_full_blocks = de.shared_full_blocks;
        p.chain_depth = de.chain_depth;
        p.geom = de.geom;
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, de.filename);
        p.fd_ = ::open(path.c_str(), O_RDONLY);
        if (p.fd_ < 0) {
            throw std::runtime_error("Fail-closed: cannot open snapshot file '" + path + "': " + std::strerror(errno));
        }
        return p;
    }

    // Promotes a background-loaded snapshot into the memory tier once, preserving the synchronous
    // find_* semantics (P1 dedup/accounting/LRU/pinned; the snapshot is returned even when it does
    // not fit the memory budget or the disk catalog entry was evicted/replaced while loading). The
    // already-open fd pinned the exact previewed inode, so a concurrent unlink/rename by the disk
    // writer or eviction cannot swap the bytes; metadata is still validated against the preview.
    std::shared_ptr<Q4SlabSnapshot> promote_disk_loaded(
        const slab_snapshot_cache_detail::DiskLoadTicketState& st,
        const std::shared_ptr<Q4SlabSnapshot>& snap) {
        if (!snap) throw std::runtime_error("Fail-closed: slab snapshot cache null loaded snapshot");
        q4_slab_snapshot_cache_validate(*snap);
        if (snap->tokens != st.info.tokens) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + st.path + "'");
        }
        if (slab_snapshot_cache_detail::snapshot_images_equal(snap->images, st.info.images) == false) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk image metadata mismatch in '" + st.path + "'");
        }
        if (snap->origin != st.info.origin || snap->prefill_split != st.info.prefill_split ||
            snap->pinned_base != st.info.pinned_base) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata mismatch in '" + st.path + "'");
        }
        if (slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(*snap) != st.info.key_hex) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + st.path + "'");
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto dit = disk_.find(st.info.key_hex);
        if (dit != disk_.end()) {
            const DiskEntry& de = dit->second;
            if (de.filename == st.info.filename && de.file_bytes == st.info.file_bytes &&
                de.tokens == st.info.tokens &&
                slab_snapshot_cache_detail::snapshot_images_equal(de.images, st.info.images) &&
                de.origin == st.info.origin &&
                de.prefill_split == st.info.prefill_split && de.pinned_base == st.info.pinned_base &&
                de.layout == st.info.layout && de.parent_key == st.info.parent_key &&
                de.chain_depth == st.info.chain_depth &&
                de.shared_full_blocks == st.info.shared_full_blocks) {
                dit->second.last_used = ++tick_;
            }
        }
        insert_memory_locked(st.info.key_hex, snap);
        note_system_map_hit_locked(*snap);
        return snap;
    }

    void start_worker() {
        worker_ = std::thread([this] { worker_loop(); });
    }

    void stop_worker() {
        if (!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }

    void worker_loop() {
        for (;;) {
            DiskJob job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || has_pending_; });
                if (stop_ && !has_pending_) break;
                job = std::move(pending_);
                pending_ = DiskJob{};
                has_pending_ = false;
                worker_busy_ = true;
            }
            try {
                persist_disk_async(std::move(job));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[kv-slab] snapshot cache async disk write failed: %s\n", e.what());
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                worker_busy_ = false;
                cv_.notify_all();
            }
        }
    }

    void persist_disk_async(DiskJob job) {
        if (!job.snap) {
            std::lock_guard<std::mutex> lk(mu_);
            release_job_protection_locked(job);
            return;
        }
        const bool identity_candidate = [&] {
            std::lock_guard<std::mutex> lk(mu_);
            return slab_snapshot_cache_detail::disk_entry_matches_job(disk_, job);
        }();
        if (identity_candidate) {
            // Compute the payload CRC outside the cache mutex; it scans the full snapshot payload.
            try {
                job.payload_identity = slab_snapshot_cache_detail::job_payload_identity(job);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                release_job_protection_locked(job);
                throw;
            }
        }
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (identity_candidate &&
                slab_snapshot_cache_detail::unchanged_disk_entry_matches(disk_, job)) {
                slab_snapshot_cache_detail::record_unchanged_skip(
                    disk_, job, tick_, unchanged_disk_skips_);
                release_job_protection_locked(job);
                return;
            }
            if (!prepare_job_locked(job)) {
                release_job_protection_locked(job);
                return;
            }
            inflight_key_ = job.key_hex;
            hook = cfg_.disk_write_test_hook;
        }
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, job.filename);
        std::exception_ptr err;
        try {
            if (hook) hook();
            Q4SlabPayloadIdentity identity;
            if (job.layout == slab_snapshot_cache_detail::DiskLayout::Vision) {
                save_q4_slab_snapshot_vision(path, *job.snap, &identity);
            } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
                save_q4_slab_snapshot_vision_delta(path, *job.snap, job.parent_info, job.parent_tokens,
                                                   job.parent_images, &identity);
            } else if (job.layout == slab_snapshot_cache_detail::DiskLayout::Delta) {
                save_q4_slab_snapshot_delta(path, *job.snap, job.parent_info, job.parent_tokens,
                                            &identity);
            } else {
                save_q4_slab_snapshot(path, *job.snap, &identity);
            }
            job.payload_identity = identity;
        } catch (...) {
            err = std::current_exception();
        }
        std::exception_ptr finish_err;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!err) {
                try {
                    if (!finish_disk_write_locked(job, *job.snap)) {
                        ::unlink(path.c_str());
                        std::fprintf(stderr,
                                     "[kv-slab] snapshot cache disk write skipped (parent changed): key=%s\n",
                                     job.key_hex.c_str());
                    }
                } catch (...) {
                    finish_err = std::current_exception();
                }
            }
            if (inflight_key_ == job.key_hex) inflight_key_.clear();
            release_job_protection_locked(job);
        }
        if (err) std::rethrow_exception(err);
        if (finish_err) std::rethrow_exception(finish_err);
    }
};

inline const Q4SlabSnapshotCache::DiskLoadInfo& Q4SlabSnapshotCache::DiskLoadTicket::info() const {
    if (!state_) throw std::runtime_error("Fail-closed: slab snapshot cache invalid disk load ticket");
    return state_->info;
}

inline double Q4SlabSnapshotCache::DiskLoadTicket::disk_load_ms() const {
    if (!state_) return 0.0;
    std::lock_guard<std::mutex> lk(state_->mu);
    return state_->done ? state_->load_ms : 0.0;
}

inline std::shared_ptr<Q4SlabSnapshot> Q4SlabSnapshotCache::DiskLoadTicket::wait() {
    if (!state_) throw std::runtime_error("Fail-closed: slab snapshot cache invalid disk load ticket");
    auto st = state_;
    std::unique_lock<std::mutex> lk(st->mu);
    st->cv.wait(lk, [&] { return st->done; });
    if (st->error) std::rethrow_exception(st->error);
    if (!st->promoted) {
        if (!st->cache || !st->alive || !st->alive->alive.load(std::memory_order_acquire)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache destroyed before disk load wait");
        }
        auto promoted = st->cache->promote_disk_loaded(*st, st->snap);
        st->snap = std::move(promoted);
        st->promoted = true;
    }
    return st->snap;
}

} // namespace xe2
