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
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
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

    if (!enabled) {
        if (raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DIR") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_MB") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST") ||
            raw_nonempty("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC")) {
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
    out.capture_post = capture_post;
    return out;
}

// ---------------------------------------------------------------------------
// Key, validation and budget accounting
// ---------------------------------------------------------------------------
inline Sha256Digest q4_slab_snapshot_cache_key(const int32_t* tokens, int n) {
    if (tokens == nullptr || n <= 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache key requires non-empty token history");
    }
    Sha256 h;
    uint8_t lenb[8];
    const uint64_t n64 = (uint64_t)n;
    for (int i = 0; i < 8; ++i) lenb[i] = static_cast<uint8_t>(n64 >> (8 * i));
    h.update(std::span<const uint8_t>(lenb, 8));
    h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tokens),
                                      (size_t)n * sizeof(int32_t)));
    return h.finish();
}

inline Sha256Digest q4_slab_snapshot_cache_key(const std::vector<int32_t>& tokens) {
    return q4_slab_snapshot_cache_key(tokens.data(), (int)tokens.size());
}

inline std::string q4_slab_snapshot_cache_key_hex(const int32_t* tokens, int n) {
    return sha256_hex(q4_slab_snapshot_cache_key(tokens, n));
}

inline std::string q4_slab_snapshot_cache_key_hex(const std::vector<int32_t>& tokens) {
    return q4_slab_snapshot_cache_key_hex(tokens.data(), (int)tokens.size());
}

inline void q4_slab_snapshot_cache_validate(const Q4SlabSnapshot& s) {
    if (s.tokens.empty() || s.token_count != (int)s.tokens.size() || s.tokens.size() > 10000000u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache token count mismatch");
    }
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

inline size_t q4_slab_snapshot_cache_entry_bytes(const Q4SlabSnapshot& s) {
    const size_t tokens_b = s.tokens.size() * sizeof(int32_t);
    const size_t logits_b = s.prefill_logits.size() * sizeof(float);
    return s.snap.bytes() + tokens_b + logits_b + kQ4SlabSnapshotCacheEntryOverheadBytes;
}

namespace slab_snapshot_cache_detail {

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
    const std::string calc_key = q4_slab_snapshot_cache_key_hex(out.tokens);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache filename/token key mismatch in '" + path + "'");
    }
    return out;
}

} // namespace slab_snapshot_cache_detail

// ---------------------------------------------------------------------------
// Manager branch planner (host-only, CPU-testable)
// ---------------------------------------------------------------------------
// Priority (keeps the current live-suffix fastest path first):
//   1. ExactSnapshot: an exact cached snapshot for this prompt exists (restore, no suffix).
//   2. LiveSuffix: active healthy slab state whose token_history is a strict prefix of the prompt.
//   3. RestoreSnapshot: longest cached strict prefix (>= min_prefix_tokens) restored, suffix via M=1.
//   4. BaselinePrefill: full baseline prefill/capture/swap.
// `cached_prefix_len` is the already-matched longest cached strict prefix length from the cache; when
// `cached_prefix_tokens` is non-null it is re-checked strictly here (fail closed to no prefix).
enum class Q4SlabCacheBranch : uint8_t {
    ExactSnapshot = 0,
    LiveSuffix = 1,
    RestoreSnapshot = 2,
    BaselinePrefill = 3,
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
};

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
            return {Q4SlabCacheBranch::RestoreSnapshot, in.cached_prefix_len,
                    in.n_prompt - in.cached_prefix_len};
        }
    }
    return {Q4SlabCacheBranch::BaselinePrefill, 0, in.n_prompt};
}

// ---------------------------------------------------------------------------
// Bounded in-memory LRU + optional Q4SL131K v1 disk tier
// ---------------------------------------------------------------------------
class Q4SlabSnapshotCache {
public:
    struct PrefixMatch {
        std::shared_ptr<Q4SlabSnapshot> snapshot;
        int prefix_len = 0;
    };

    explicit Q4SlabSnapshotCache(Q4SlabSnapshotCacheConfig cfg) : cfg_(std::move(cfg)) {
        if (!cfg_.enabled) {
            throw std::runtime_error("Fail-closed: slab snapshot cache constructed disabled");
        }
        if (cfg_.max_entries <= 0 || cfg_.max_bytes == 0) {
            throw std::runtime_error("Fail-closed: slab snapshot cache memory budget must be positive");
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

    ~Q4SlabSnapshotCache() { stop_worker(); }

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

    // Exact token-history match. Memory first, then disk (strict load/promotion).
    std::shared_ptr<Q4SlabSnapshot> find_exact(const int32_t* tokens, int n) {
        if (tokens == nullptr || n <= 0) return nullptr;
        const std::string key = q4_slab_snapshot_cache_key_hex(tokens, n);
        std::lock_guard<std::mutex> lk(mu_);
        auto mit = mem_map_.find(key);
        if (mit != mem_map_.end()) {
            auto& snap = mit->second->snap;
            if ((int)snap->tokens.size() != n ||
                std::memcmp(snap->tokens.data(), tokens, (size_t)n * sizeof(int32_t)) != 0) {
                throw std::runtime_error("Fail-closed: slab snapshot cache key collision/token mismatch");
            }
            touch_memory_locked(mit->second);
            touch_disk_locked(key);
            return snap;
        }
        if (!cfg_.dir.empty() && disk_.find(key) != disk_.end()) {
            auto snap = load_disk_entry_locked(key);
            const size_t bytes = q4_slab_snapshot_cache_entry_bytes(*snap);
            insert_memory_locked(key, snap, bytes);
            return snap;
        }
        return nullptr;
    }

    std::shared_ptr<Q4SlabSnapshot> find_exact(const std::vector<int32_t>& tokens) {
        return find_exact(tokens.data(), (int)tokens.size());
    }

    // Longest strict cached prefix (prefix_len < n_prompt, prefix_len >= min_prefix_tokens).
    PrefixMatch find_longest_prefix(const int32_t* prompt, int n_prompt, int min_prefix_tokens = 1) {
        if (prompt == nullptr || n_prompt <= 0) return {};
        const int min_prefix = std::max(1, min_prefix_tokens);
        std::lock_guard<std::mutex> lk(mu_);
        int best_len = 0;
        std::string best_key;
        bool best_in_mem = false;
        for (const auto& e : mem_lru_) {
            const int len = (int)e.snap->tokens.size();
            if (len <= best_len || len < min_prefix || len >= n_prompt) continue;
            if (q4_slab_strict_prefix_match(prompt, n_prompt, e.snap->tokens.data(), len)) {
                best_len = len;
                best_key = e.key_hex;
                best_in_mem = true;
            }
        }
        if (!cfg_.dir.empty()) {
            for (const auto& kv : disk_) {
                const int len = (int)kv.second.tokens.size();
                if (len <= best_len || len < min_prefix || len >= n_prompt) continue;
                if (q4_slab_strict_prefix_match(prompt, n_prompt, kv.second.tokens.data(), len)) {
                    best_len = len;
                    best_key = kv.first;
                    best_in_mem = mem_map_.find(kv.first) != mem_map_.end();
                }
            }
        }
        if (best_len == 0) return {};
        if (best_in_mem) {
            auto mit = mem_map_.find(best_key);
            if (mit != mem_map_.end()) {
                touch_memory_locked(mit->second);
                touch_disk_locked(best_key);
                return {mit->second->snap, best_len};
            }
        }
        auto snap = load_disk_entry_locked(best_key);
        if ((int)snap->tokens.size() != best_len ||
            !q4_slab_strict_prefix_match(prompt, n_prompt, snap->tokens.data(), best_len)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk prefix token mismatch");
        }
        insert_memory_locked(best_key, snap, q4_slab_snapshot_cache_entry_bytes(*snap));
        return {snap, best_len};
    }

    // Insert/replace an entry in memory (LRU eviction to budget) and optionally schedule/perform
    // disk persistence. Returns true if kept in memory or scheduled/saved on disk.
    bool store(std::shared_ptr<Q4SlabSnapshot> snap, bool persist_disk = true) {
        if (!snap) throw std::runtime_error("Fail-closed: slab snapshot cache store null snapshot");
        q4_slab_snapshot_cache_validate(*snap);
        const std::string key = q4_slab_snapshot_cache_key_hex(snap->tokens);
        const size_t bytes = q4_slab_snapshot_cache_entry_bytes(*snap);
        std::lock_guard<std::mutex> lk(mu_);
        const bool mem_ok = insert_memory_locked(key, snap, bytes);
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
        return mem_ok || disk_ok;
    }

    // Evict memory LRU entries ahead of a known incoming snapshot (e.g. baseline prefill capture)
    // so cached RAM + the transient capture stay within the memory budget. Returns false when the
    // incoming snapshot cannot fit at all (cache left untouched).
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
        mem_bytes_ = 0;
    }

private:
    struct MemEntry {
        std::string key_hex;
        std::shared_ptr<Q4SlabSnapshot> snap;
        size_t bytes = 0;
    };
    struct DiskEntry {
        std::string filename;
        std::vector<int32_t> tokens;
        uint64_t file_bytes = 0;
        uint64_t last_used = 0;
    };
    struct DiskJob {
        std::shared_ptr<Q4SlabSnapshot> snap;
        std::string key_hex;
    };

    Q4SlabSnapshotCacheConfig cfg_;
    mutable std::mutex mu_;
    std::list<MemEntry> mem_lru_; // front = MRU
    std::unordered_map<std::string, std::list<MemEntry>::iterator> mem_map_;
    size_t mem_bytes_ = 0;

    std::unordered_map<std::string, DiskEntry> disk_;
    size_t disk_bytes_ = 0;
    uint64_t tick_ = 0;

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

    void evict_memory_locked() {
        if (mem_lru_.empty()) return;
        auto& back = mem_lru_.back();
        mem_bytes_ -= back.bytes;
        mem_map_.erase(back.key_hex);
        mem_lru_.pop_back();
    }

    bool insert_memory_locked(const std::string& key, const std::shared_ptr<Q4SlabSnapshot>& snap, size_t bytes) {
        if (cfg_.max_entries <= 0 || bytes > cfg_.max_bytes) return false;
        auto existing = mem_map_.find(key);
        if (existing != mem_map_.end()) {
            mem_bytes_ -= existing->second->bytes;
            mem_lru_.erase(existing->second);
            mem_map_.erase(existing);
        }
        while (!mem_lru_.empty() &&
               ((int)mem_lru_.size() >= cfg_.max_entries || mem_bytes_ + bytes > cfg_.max_bytes)) {
            evict_memory_locked();
        }
        mem_lru_.push_front(MemEntry{key, snap, bytes});
        mem_map_[key] = mem_lru_.begin();
        mem_bytes_ += bytes;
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
            disk_[sc.key] = std::move(de);
            disk_bytes_ += sc.meta.file_bytes;
        }
        enforce_disk_budget_locked();
    }

    void enforce_disk_budget_locked() {
        while (!disk_.empty() &&
               ((int)disk_.size() > cfg_.disk_max_entries || disk_bytes_ > cfg_.disk_max_bytes)) {
            auto victim = disk_.end();
            for (auto it = disk_.begin(); it != disk_.end(); ++it) {
                if (victim == disk_.end() || it->second.last_used < victim->second.last_used) victim = it;
            }
            remove_disk_entry_locked(victim);
        }
    }

    void remove_disk_entry_locked(std::unordered_map<std::string, DiskEntry>::iterator it) {
        const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, it->second.filename);
        if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot remove disk entry '" + path +
                                     "': " + std::strerror(errno));
        }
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
            auto victim = disk_.end();
            for (auto it = disk_.begin(); it != disk_.end(); ++it) {
                if (it->first == key) continue;
                if (victim == disk_.end() || it->second.last_used < victim->second.last_used) victim = it;
            }
            if (victim == disk_.end()) return false;
            remove_disk_entry_locked(victim);
        }
        const size_t old_count = disk_.count(key) ? 1u : 0u;
        return (disk_.size() - old_count + 1u) <= (size_t)cfg_.disk_max_entries &&
               (disk_bytes_ - (size_t)old_bytes + new_bytes) <= cfg_.disk_max_bytes;
    }

    void finish_disk_write_locked(const std::string& key, const std::string& filename,
                                  uint64_t file_bytes, const std::vector<int32_t>& tokens) {
        auto old = disk_.find(key);
        if (old != disk_.end()) {
            disk_bytes_ -= old->second.file_bytes;
            disk_.erase(old);
        }
        DiskEntry de;
        de.filename = filename;
        de.tokens = tokens;
        de.file_bytes = file_bytes;
        de.last_used = ++tick_;
        disk_bytes_ += file_bytes;
        disk_[key] = std::move(de);
    }

    bool persist_disk_sync_locked(const Q4SlabSnapshot& snap, const std::string& key) {
        size_t file_bytes = 0;
        try {
            file_bytes = slab_snapshot_cache_detail::snapshot_file_bytes(snap);
            if (!prepare_disk_write_locked(key, file_bytes)) return false;
            const std::string filename = key + ".q4sl";
            const std::string path = slab_snapshot_cache_detail::disk_path(cfg_.dir, filename);
            save_q4_slab_snapshot(path, snap);
            finish_disk_write_locked(key, filename, (uint64_t)file_bytes, snap.tokens);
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
        if (q4_slab_snapshot_cache_key_hex(snap->tokens) != key) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + path + "'");
        }
        it->second.last_used = ++tick_;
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
        finish_disk_write_locked(key, filename, (uint64_t)file_bytes, snap->tokens);
    }
};

} // namespace xe2
