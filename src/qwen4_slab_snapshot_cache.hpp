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
//   - Strict fail-closed parsing: invalid env, corrupt/mismatched files, bad geometry or
//     inconsistent snapshots throw instead of being used.
//   - Safe multi-session matching: exact match (find_exact) and longest strict cached prefix
//     (find_longest_prefix). The manager restores the snapshot and pastes the suffix through the
//     existing M=1 live/suffix path.

#include "env_num.hpp"
#include "qwen4_slab_live_suffix.hpp"
#include "qwen4_slab_snapshot.hpp"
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
#include <dirent.h>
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

inline constexpr int kQ4SlabCacheSystemMapMax = 256;
inline constexpr int kQ4SlabCacheMaxM1SuffixDefault = 1536;
inline constexpr int kQ4SlabCacheMaxM1SuffixLimit = 65536;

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
    // Test-only deterministic hook invoked at the start of a background disk load (never set by env).
    std::function<void()> disk_load_test_hook;
};

struct Q4SlabSnapshotCacheEnv {
    Q4SlabSnapshotCacheConfig cache;
    bool capture_post = false;
};

inline Q4SlabSnapshotCacheEnv q4_slab_snapshot_cache_env_from_env() {
    Q4SlabSnapshotCacheEnv out;
    const char* raw_flag = std::getenv("XE_KV_SLAB_SNAPSHOT_CACHE");
    const bool enabled = q4_slab_parse_cache_bool_env("XE_KV_SLAB_SNAPSHOT_CACHE", raw_flag);
    const auto raw_nonempty = [](const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] != '\0';
    };
    const char* raw_dir = std::getenv("XE_KV_SLAB_SNAPSHOT_CACHE_DIR");
    const std::string dir = raw_dir ? raw_dir : "";
    const bool capture_post = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST", std::getenv("XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST"));
    const bool disk_sync = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC", std::getenv("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC"));
    const char* raw_overlap = std::getenv("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP");
    const bool overlap_load = (raw_overlap == nullptr || raw_overlap[0] == '\0')
                                  ? true
                                  : q4_slab_parse_cache_bool_env("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP", raw_overlap);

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
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX")) {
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
    return s.snap.non_cow_bytes() + tokens_b + logits_b + kQ4SlabSnapshotCacheEntryOverheadBytes;
}

inline size_t q4_slab_snapshot_cache_entry_bytes(const Q4SlabSnapshot& s) {
    const size_t tokens_b = s.tokens.size() * sizeof(int32_t);
    const size_t logits_b = s.prefill_logits.size() * sizeof(float);
    return s.snap.bytes() + tokens_b + logits_b + kQ4SlabSnapshotCacheEntryOverheadBytes;
}

class Q4SlabSnapshotCache;

namespace slab_snapshot_cache_detail {

struct CacheAliveToken {
    std::atomic<bool> alive{true};
};

struct DiskLoadInfo {
    std::string key_hex;
    std::string filename;
    std::vector<int32_t> tokens;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    uint64_t file_bytes = 0;
};

// Shared state between a DiskLoadTicket and its detached background loader thread. The loader only
// touches this state and its own already-open fd (never the cache mutex or cache members), so the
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

struct DiskMeta {
    std::vector<int32_t> tokens;
    uint64_t file_bytes = 0;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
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
    out.origin = origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial : Q4SlabSnapshotOrigin::PrefillBatched;
    out.prefill_split = static_cast<int>(split_u32);
    out.pinned_base = pinned_base;
    const std::string calc_key = q4_slab_snapshot_cache_key_hex_for_origin(out.tokens, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache filename/token key mismatch in '" + path + "'");
    }
    return out;
}

inline void load_disk_snapshot_for_ticket(DiskLoadTicketState& st, int fd) {
    struct FdCloser {
        int fd = -1;
        ~FdCloser() { if (fd >= 0) ::close(fd); }
    } closer{fd};
    const auto t0 = std::chrono::steady_clock::now();
    std::shared_ptr<Q4SlabSnapshot> snap;
    std::exception_ptr err;
    try {
        if (st.test_hook) st.test_hook();
        auto loaded = load_q4_slab_snapshot_from_fd(closer.fd, st.path);
        snap = std::make_shared<Q4SlabSnapshot>(std::move(loaded));
        q4_slab_snapshot_cache_validate(*snap);
        if (snap->tokens != st.info.tokens) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + st.path + "'");
        }
        if (snap->origin != st.info.origin || snap->prefill_split != st.info.prefill_split ||
            snap->pinned_base != st.info.pinned_base) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata mismatch in '" + st.path + "'");
        }
        if (q4_slab_snapshot_cache_key_hex_for_origin(snap->tokens, snap->origin) != st.info.key_hex) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + st.path + "'");
        }
    } catch (...) {
        err = std::current_exception();
    }
    const auto t1 = std::chrono::steady_clock::now();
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
        int prefill_split = 0;
        bool pinned_base = false;
        uint64_t file_bytes = 0;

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
                prefill_split = o.prefill_split;
                pinned_base = o.pinned_base;
                file_bytes = o.file_bytes;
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
                if ((int)snap->tokens.size() != n ||
                    std::memcmp(snap->tokens.data(), tokens, (size_t)n * sizeof(int32_t)) != 0) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache key collision/token mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(key);
                note_system_map_hit_locked(*snap);
                return snap;
            }
            if (!cfg_.dir.empty() && disk_.find(key) != disk_.end()) {
                auto snap = load_disk_entry_locked(key);
                insert_memory_locked(key, snap);
                touch_disk_locked(key);
                note_system_map_hit_locked(*snap);
                return snap;
            }
        }
        return nullptr;
    }

    std::shared_ptr<Q4SlabSnapshot> find_exact(const std::vector<int32_t>& tokens) {
        return find_exact(tokens.data(), (int)tokens.size());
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
            const int len = (int)e.snap->tokens.size();
            if (len < min_prefix || len >= n_prompt) continue;
            if (!q4_slab_strict_prefix_match(prompt, n_prompt, e.snap->tokens.data(), len)) continue;
            consider(len, e.snap->origin, e.key_hex, true);
        }
        if (!cfg_.dir.empty()) {
            for (const auto& kv : disk_) {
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
                return {snap, best.len, snap->origin};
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
        return {snap, best.len, snap->origin};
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
                if ((int)snap->tokens.size() != n ||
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
                return p;
            }
            if (!cfg_.dir.empty()) {
                auto dit = disk_.find(key);
                if (dit != disk_.end()) {
                    const DiskEntry& de = dit->second;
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
            const int len = (int)e.snap->tokens.size();
            if (len < min_prefix || len >= n_prompt) continue;
            if (!q4_slab_strict_prefix_match(prompt, n_prompt, e.snap->tokens.data(), len)) continue;
            consider(len, e.snap->origin, e.key_hex, true);
        }
        if (!cfg_.dir.empty()) {
            for (const auto& kv : disk_) {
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

    // Starts asynchronous read/parse/CRC/validation on the preview's already-open fd. The cache mutex
    // is not held during I/O; the preview's descriptor fields stay readable after ownership of the fd
    // is transferred (a second call on the same preview fails closed).
    DiskLoadTicket start_load(Preview& preview) {
        if (!preview.disk_match || preview.fd_ < 0) {
            throw std::runtime_error("Fail-closed: slab snapshot cache start_load requires an open disk preview");
        }
        auto st = std::make_shared<slab_snapshot_cache_detail::DiskLoadTicketState>();
        st->info.key_hex = preview.key_hex;
        st->info.filename = preview.filename;
        st->info.tokens = preview.tokens;
        st->info.origin = preview.origin;
        st->info.prefill_split = preview.prefill_split;
        st->info.pinned_base = preview.pinned_base;
        st->info.file_bytes = preview.file_bytes;
        st->path = slab_snapshot_cache_detail::disk_path(cfg_.dir, preview.filename);
        st->cache = this;
        st->alive = alive_;
        st->test_hook = cfg_.disk_load_test_hook;
        const int fd = preview.fd_;
        preview.fd_ = -1;
        try {
            std::thread([st, fd]() {
                slab_snapshot_cache_detail::load_disk_snapshot_for_ticket(*st, fd);
            }).detach();
        } catch (...) {
            ::close(fd);
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot start disk load thread");
        }
        return DiskLoadTicket(std::move(st));
    }

    // Insert/replace an entry in memory (COW dedup + LRU/accounted-byte eviction) and optionally
    // schedule/perform disk persistence. Returns true if kept in memory or scheduled/saved on disk.
    bool store(std::shared_ptr<Q4SlabSnapshot> snap, bool persist_disk = true) {
        if (!snap) throw std::runtime_error("Fail-closed: slab snapshot cache store null snapshot");
        q4_slab_snapshot_cache_validate(*snap);
        const std::string key = q4_slab_snapshot_cache_key_hex_for_origin(snap->tokens, snap->origin);
        std::lock_guard<std::mutex> lk(mu_);
        const bool pinned_store = want_pin_snapshot_locked(*snap);
        const bool mem_ok = insert_memory_locked(key, snap);
        bool disk_ok = false;
        if (persist_disk && !cfg_.dir.empty()) {
            if (worker_.joinable()) {
                const size_t file_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(*snap);
                if (cfg_.disk_max_entries > 0 && file_bytes <= cfg_.disk_max_bytes) {
                    pending_ = DiskJob{std::move(snap), key};
                    has_pending_ = true;
                    cv_.notify_one();
                    disk_ok = true;
                }
            } else {
                disk_ok = persist_disk_sync_locked(*snap, key);
            }
        }
        if (pinned_store && (mem_ok || disk_ok)) ++system_map_stores_;
        return mem_ok || disk_ok;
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
        uint64_t file_bytes = 0;
        uint64_t last_used = 0;
        Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
        int prefill_split = 0;
        bool pinned_base = false;
        bool pinned = false;
        uint64_t pinned_tick = 0;
    };
    struct DiskJob {
        std::shared_ptr<Q4SlabSnapshot> snap;
        std::string key_hex;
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

    std::thread worker_;
    bool stop_ = false;
    bool worker_busy_ = false;
    bool has_pending_ = false;
    DiskJob pending_;
    std::condition_variable cv_;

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
        return a.origin == b.origin && a.prefill_split == b.prefill_split &&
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
        DIR* dirp = ::opendir(cfg_.dir.c_str());
        if (dirp == nullptr) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot scan dir '" + cfg_.dir +
                                     "': " + std::strerror(errno));
        }
        struct Scanned {
            std::string key;
            std::string filename;
            slab_snapshot_cache_detail::DiskMeta meta;
            int64_t mtime_sec = 0;
            int64_t mtime_nsec = 0;
        };
        std::vector<Scanned> scanned;
        try {
            while (struct dirent* ent = ::readdir(dirp)) {
                const std::string name = ent->d_name;
                if (name == "." || name == "..") continue;
                if (name.find(".q4sl.tmp.") != std::string::npos) {
                    const std::string tmp_path = slab_snapshot_cache_detail::disk_path(cfg_.dir, name);
                    if (::unlink(tmp_path.c_str()) != 0 && errno != ENOENT) {
                        throw std::runtime_error("Fail-closed: slab snapshot cache cannot remove temp file '" +
                                                 tmp_path + "': " + std::strerror(errno));
                    }
                    continue;
                }
                const bool ends_q4sl = name.size() >= 5 && name.compare(name.size() - 5, 5, ".q4sl") == 0;
                if (!ends_q4sl) continue;
                std::string key;
                if (!slab_snapshot_cache_detail::parse_cache_filename(name, &key)) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache invalid cache filename '" + name + "'");
                }
                const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, name);
                struct stat st{};
                if (::stat(path.c_str(), &st) != 0) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache cannot stat '" + path +
                                             "': " + std::strerror(errno));
                }
                if (!S_ISREG(st.st_mode)) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache entry is not a regular file: '" + path + "'");
                }
                Scanned sc;
                sc.key = key;
                sc.filename = name;
                sc.meta = slab_snapshot_cache_detail::read_disk_meta(path, key);
                sc.mtime_sec = (int64_t)st.st_mtim.tv_sec;
                sc.mtime_nsec = (int64_t)st.st_mtim.tv_nsec;
                scanned.push_back(std::move(sc));
            }
        } catch (...) {
            ::closedir(dirp);
            throw;
        }
        ::closedir(dirp);
        std::sort(scanned.begin(), scanned.end(), [](const Scanned& a, const Scanned& b) {
            if (a.mtime_sec != b.mtime_sec) return a.mtime_sec < b.mtime_sec;
            if (a.mtime_nsec != b.mtime_nsec) return a.mtime_nsec < b.mtime_nsec;
            return a.key < b.key;
        });
        for (auto& sc : scanned) {
            DiskEntry de;
            de.filename = sc.filename;
            de.tokens = std::move(sc.meta.tokens);
            de.file_bytes = sc.meta.file_bytes;
            de.last_used = ++tick_;
            de.origin = sc.meta.origin;
            de.prefill_split = sc.meta.prefill_split;
            de.pinned_base = sc.meta.pinned_base;
            de.pinned = cfg_.system_map > 0 && sc.meta.pinned_base;
            if (de.pinned) {
                de.pinned_tick = ++pin_tick_counter_;
                ++disk_pinned_count_;
            }
            disk_[sc.key] = std::move(de);
            disk_bytes_ += sc.meta.file_bytes;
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

    std::unordered_map<std::string, DiskEntry>::iterator
    disk_evict_victim_locked(const std::string* exclude_key) {
        auto victim = disk_.end();
        for (auto it = disk_.begin(); it != disk_.end(); ++it) {
            if (exclude_key && it->first == *exclude_key) continue;
            if (it->second.pinned) continue;
            if (victim == disk_.end() || it->second.last_used < victim->second.last_used) victim = it;
        }
        if (victim != disk_.end()) return victim;
        for (auto it = disk_.begin(); it != disk_.end(); ++it) {
            if (exclude_key && it->first == *exclude_key) continue;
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
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, it->second.filename);
        if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot remove disk entry '" + path +
                                     "': " + std::strerror(errno));
        }
        if (it->second.pinned && disk_pinned_count_ > 0) --disk_pinned_count_;
        disk_bytes_ -= it->second.file_bytes;
        disk_.erase(it);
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

    void finish_disk_write_locked(const std::string& key, const std::string& filename,
                                  uint64_t file_bytes, const Q4SlabSnapshot& snap) {
        auto old = disk_.find(key);
        if (old != disk_.end()) {
            if (old->second.pinned && disk_pinned_count_ > 0) --disk_pinned_count_;
            disk_bytes_ -= old->second.file_bytes;
            disk_.erase(old);
        }
        DiskEntry de;
        de.filename = filename;
        de.tokens = snap.tokens;
        de.file_bytes = file_bytes;
        de.last_used = ++tick_;
        de.origin = snap.origin;
        de.prefill_split = snap.prefill_split;
        de.pinned_base = snap.pinned_base;
        de.pinned = cfg_.system_map > 0 && snap.pinned_base;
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
        disk_bytes_ += file_bytes;
        disk_[key] = std::move(de);
    }

    bool persist_disk_sync_locked(const Q4SlabSnapshot& snap, const std::string& key) {
        try {
            const size_t file_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(snap);
            if (!prepare_disk_write_locked(key, file_bytes)) return false;
            const std::string filename = key + ".q4sl";
            const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, filename);
            save_q4_slab_snapshot(path, snap);
            finish_disk_write_locked(key, filename, (uint64_t)file_bytes, snap);
            return true;
        } catch (const std::exception&) {
            throw;
        }
    }

    std::shared_ptr<Q4SlabSnapshot> load_disk_entry_locked(const std::string& key) {
        auto it = disk_.find(key);
        if (it == disk_.end()) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk entry missing for key " + key);
        }
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, it->second.filename);
        auto snap = std::make_shared<Q4SlabSnapshot>(load_q4_slab_snapshot(path));
        q4_slab_snapshot_cache_validate(*snap);
        if (snap->tokens != it->second.tokens) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + path + "'");
        }
        if (snap->origin != it->second.origin || snap->prefill_split != it->second.prefill_split ||
            snap->pinned_base != it->second.pinned_base) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata mismatch in '" + path + "'");
        }
        if (q4_slab_snapshot_cache_key_hex_for_origin(snap->tokens, snap->origin) != key) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + path + "'");
        }
        it->second.last_used = ++tick_;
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
        if (snap->origin != st.info.origin || snap->prefill_split != st.info.prefill_split ||
            snap->pinned_base != st.info.pinned_base) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata mismatch in '" + st.path + "'");
        }
        if (q4_slab_snapshot_cache_key_hex_for_origin(snap->tokens, snap->origin) != st.info.key_hex) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + st.path + "'");
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto dit = disk_.find(st.info.key_hex);
        if (dit != disk_.end()) {
            const DiskEntry& de = dit->second;
            if (de.filename == st.info.filename && de.file_bytes == st.info.file_bytes &&
                de.tokens == st.info.tokens && de.origin == st.info.origin &&
                de.prefill_split == st.info.prefill_split && de.pinned_base == st.info.pinned_base) {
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
                persist_disk_async(job.snap, job.key_hex);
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

    void persist_disk_async(const std::shared_ptr<Q4SlabSnapshot>& snap, const std::string& key) {
        if (!snap) return;
        size_t file_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            file_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(*snap);
            if (!prepare_disk_write_locked(key, file_bytes)) return;
        }
        const std::string filename = key + ".q4sl";
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, filename);
        save_q4_slab_snapshot(path, *snap);
        std::lock_guard<std::mutex> lk(mu_);
        finish_disk_write_locked(key, filename, (uint64_t)file_bytes, *snap);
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
