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
#include "qwen4_slab_cache_config.hpp"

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
#include <limits>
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

} // namespace xe2
#include "qwen4_slab_cache_disk.hpp"
#include "qwen4_slab_cache_preload.hpp"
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
        if (cfg_.prompt_anchors) {
            if (cfg_.prompt_max_anchors < 1 || cfg_.prompt_max_anchors > kQ4SlabCachePromptAnchorsLimit) {
                throw std::runtime_error("Fail-closed: slab snapshot cache prompt_max_anchors must be in [1, 256]");
            }
        } else {
            if (cfg_.prompt_neighbor_eviction) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache prompt_neighbor_eviction requires prompt_anchors");
            }
            if (cfg_.prompt_max_anchors != kQ4SlabCachePromptAnchorsDefault) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache prompt_max_anchors requires prompt_anchors");
            }
        }
        if (cfg_.multi_root_pins) {
            if (cfg_.multi_root_max_pins < 1 || cfg_.multi_root_max_pins > kQ4SlabCacheMultiRootPinsLimit) {
                throw std::runtime_error("Fail-closed: slab snapshot cache multi_root_max_pins must be in [1, 256]");
            }
        } else if (cfg_.multi_root_max_pins != kQ4SlabCacheMultiRootPinsDefault) {
            throw std::runtime_error(
                "Fail-closed: slab snapshot cache multi_root_max_pins requires multi_root_pins");
        }
        if (cfg_.preload_enabled) {
            if (cfg_.dir.empty()) {
                throw std::runtime_error("Fail-closed: slab snapshot cache preload_enabled requires dir");
            }
            if (cfg_.preload_threads < 1 || cfg_.preload_threads > kQ4SlabCachePreloadThreadsLimit) {
                throw std::runtime_error("Fail-closed: slab snapshot cache preload_threads must be in [1, 4]");
            }
            if (cfg_.preload_max_entries < 1 ||
                cfg_.preload_max_entries > kQ4SlabCachePreloadMaxEntriesLimit) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache preload_max_entries must be in [1, 256]");
            }
            if (cfg_.preload_max_bytes == 0 ||
                cfg_.preload_max_bytes > (static_cast<size_t>(kQ4SlabCachePreloadMaxMbLimit) << 20)) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache preload_max_bytes out of range");
            }
        } else if (cfg_.preload_threads != kQ4SlabCachePreloadThreadsDefault ||
                   cfg_.preload_max_entries != kQ4SlabCachePreloadMaxEntriesDefault ||
                   cfg_.preload_max_bytes != kQ4SlabCachePreloadMaxBytesDefault) {
            throw std::runtime_error("Fail-closed: slab snapshot cache preload_* requires preload_enabled");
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
            if (cfg_.preload_enabled) start_preload();
            if (cfg_.async_disk_write) start_worker();
        }
    }

    ~Q4SlabSnapshotCache() {
        if (alive_) alive_->alive.store(false, std::memory_order_release);
        wait_preload();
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
    bool prompt_anchors_enabled() const { return cfg_.prompt_anchors; }
    bool multi_root_pins_enabled() const { return cfg_.multi_root_pins; }
    bool second_chance_enabled() const { return cfg_.second_chance; }
    bool preload_enabled() const { return cfg_.preload_enabled; }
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
    // Opt-in retention counters (0 when the corresponding policy is disabled).
    size_t anchored_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : mem_lru_) if (e.anchor) ++n;
        return n;
    }
    size_t disk_anchored_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) if (kv.second.anchor) ++n;
        return n;
    }
    size_t root_pinned_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : mem_lru_) if (e.root_pinned) ++n;
        return n;
    }
    size_t disk_root_pinned_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) if (kv.second.root_pinned) ++n;
        return n;
    }
    size_t second_chance_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : mem_lru_) if (e.second_chance) ++n;
        return n;
    }
    size_t disk_second_chance_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : disk_) if (kv.second.second_chance) ++n;
        return n;
    }
    // Startup preload diagnostics. `preload_complete()` is true once every planned job finished.
    size_t preloaded_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : mem_lru_) if (e.preload_meta) ++n;
        return n;
    }
    uint64_t preload_planned() const { return preload_planned_.load(); }
    uint64_t preload_done() const { return preload_done_.load(); }
    bool preload_complete() const {
        return !cfg_.preload_enabled || preload_planned_.load() == 0 ||
               preload_done_.load() >= preload_planned_.load();
    }
    uint64_t preload_scanned() const { std::lock_guard<std::mutex> lk(mu_); return preload_scanned_; }
    uint64_t preload_loaded() const { std::lock_guard<std::mutex> lk(mu_); return preload_loaded_; }
    uint64_t preload_rejected() const { std::lock_guard<std::mutex> lk(mu_); return preload_rejected_; }
    uint64_t preload_adopted() const { std::lock_guard<std::mutex> lk(mu_); return preload_adopted_; }
    uint64_t preload_promoted() const { std::lock_guard<std::mutex> lk(mu_); return preload_promoted_; }
    uint64_t preload_stale() const { std::lock_guard<std::mutex> lk(mu_); return preload_stale_; }
    uint64_t preload_skipped() const { std::lock_guard<std::mutex> lk(mu_); return preload_skipped_; }
    // Joins background preload workers (idempotent). Lookups never wait on preload; they use a
    // validated preloaded payload only when ready and otherwise fall back to the strict disk path.
    void wait_preload() {
        std::lock_guard<std::mutex> jlk(preload_join_mu_);
        for (auto& t : preload_workers_) {
            if (t.joinable()) t.join();
        }
        preload_workers_.clear();
    }

    // Opt-in retention control APIs. All are inert (return false, no state change) when their
    // policy flag is off, and fail closed on a malformed content key. Marking an unknown key
    // returns false. Anchors/root pins/bits apply to whichever tiers currently hold the key.
    bool mark_prompt_boundary(const std::string& key_hex) {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.prompt_anchors) return false;
        return mark_anchor_locked(key_hex, false);
    }
    bool mark_prompt_boundary(const std::vector<int32_t>& tokens,
                              Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched) {
        return mark_prompt_boundary(
            q4_slab_snapshot_cache_key_hex_for_origin(tokens, origin));
    }
    bool mark_prompt_boundary(const Q4SlabSnapshot& snap) {
        return mark_prompt_boundary(
            slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(snap));
    }
    bool mark_prompt_boundary(const std::shared_ptr<Q4SlabSnapshot>& snap) {
        return snap && mark_prompt_boundary(*snap);
    }
    bool mark_system_base_anchor(const std::string& key_hex) {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.prompt_anchors) return false;
        return mark_anchor_locked(key_hex, true);
    }
    bool mark_system_base_anchor(const std::shared_ptr<Q4SlabSnapshot>& snap) {
        return snap && mark_system_base_anchor(
                            slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(*snap));
    }
    bool unmark_anchor(const std::string& key_hex) {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.prompt_anchors) return false;
        bool changed = false;
        auto mit = mem_map_.find(key_hex);
        if (mit != mem_map_.end() && mit->second->anchor) {
            mit->second->anchor = false;
            mit->second->anchor_tick = 0;
            changed = true;
        }
        auto dit = disk_.find(key_hex);
        if (dit != disk_.end() && dit->second.anchor) {
            dit->second.anchor = false;
            dit->second.anchor_tick = 0;
            changed = true;
        }
        return changed;
    }
    bool is_anchor(const std::string& key_hex) const {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        auto mit = mem_map_.find(key_hex);
        if (mit != mem_map_.end() && mit->second->anchor) return true;
        auto dit = disk_.find(key_hex);
        return dit != disk_.end() && dit->second.anchor;
    }
    bool pin_root(const std::string& key_hex) {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.multi_root_pins) return false;
        return pin_root_locked(key_hex);
    }
    bool pin_root(const std::vector<int32_t>& tokens,
                  Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched) {
        return pin_root(q4_slab_snapshot_cache_key_hex_for_origin(tokens, origin));
    }
    bool pin_root(const Q4SlabSnapshot& snap) {
        return pin_root(slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(snap));
    }
    bool pin_root(const std::shared_ptr<Q4SlabSnapshot>& snap) {
        return snap && pin_root(*snap);
    }
    bool unpin_root(const std::string& key_hex) {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.multi_root_pins) return false;
        bool changed = false;
        auto mit = mem_map_.find(key_hex);
        if (mit != mem_map_.end() && mit->second->root_pinned) {
            mit->second->root_pinned = false;
            mit->second->root_pin_tick = 0;
            changed = true;
        }
        auto dit = disk_.find(key_hex);
        if (dit != disk_.end() && dit->second.root_pinned) {
            dit->second.root_pinned = false;
            dit->second.root_pin_tick = 0;
            changed = true;
        }
        return changed;
    }
    bool is_root_pinned(const std::string& key_hex) const {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        auto mit = mem_map_.find(key_hex);
        if (mit != mem_map_.end() && mit->second->root_pinned) return true;
        auto dit = disk_.find(key_hex);
        return dit != disk_.end() && dit->second.root_pinned;
    }
    bool mark_restored(const std::string& key_hex) {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.second_chance) return false;
        return note_restored_locked(key_hex);
    }
    bool mark_restored(const std::shared_ptr<Q4SlabSnapshot>& snap) {
        return snap && mark_restored(
                            slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(*snap));
    }
    bool is_restored(const std::string& key_hex) const {
        validate_cache_key_hex(key_hex);
        std::lock_guard<std::mutex> lk(mu_);
        auto mit = mem_map_.find(key_hex);
        if (mit != mem_map_.end() && mit->second->second_chance) return true;
        auto dit = disk_.find(key_hex);
        return dit != disk_.end() && dit->second.second_chance;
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
            if (mit != mem_map_.end() && resolve_preloaded_memory_locked(mit->second)) {
                auto& snap = mit->second->snap;
                if (!snap->images.empty() ||
                    (int)snap->tokens.size() != n ||
                    std::memcmp(snap->tokens.data(), tokens, (size_t)n * sizeof(int32_t)) != 0) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache key collision/token mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(key);
                note_system_map_hit_locked(*snap);
                note_restored_locked(key);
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
                    note_restored_locked(key);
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
        if (mit != mem_map_.end() && resolve_preloaded_memory_locked(mit->second)) {
            auto& snap = mit->second->snap;
            if (!snap || slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(*snap) != key_hex) {
                throw std::runtime_error("Fail-closed: slab snapshot cache key/content mismatch");
            }
            touch_memory_locked(mit->second);
            touch_disk_locked(key_hex);
            note_system_map_hit_locked(*snap);
            note_restored_locked(key_hex);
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
                note_restored_locked(key_hex);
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
        };
        for (;;) {
            Best best;
            const auto consider = [&](int len, Q4SlabSnapshotOrigin origin, const std::string& key,
                                      bool in_mem) {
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
                if (mit == mem_map_.end()) continue;
                if (!resolve_preloaded_memory_locked(mit->second)) continue;
                touch_memory_locked(mit->second);
                touch_disk_locked(best.key);
                auto& snap = mit->second->snap;
                note_system_map_hit_locked(*snap);
                note_restored_locked(best.key);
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
            auto snap = load_disk_entry_locked(best.key);
            if ((int)snap->tokens.size() != best.len ||
                !q4_slab_strict_prefix_match(prompt, n_prompt, snap->tokens.data(), best.len)) {
                throw std::runtime_error("Fail-closed: slab snapshot cache disk prefix token mismatch");
            }
            insert_memory_locked(best.key, snap);
            touch_disk_locked(best.key);
            note_system_map_hit_locked(*snap);
            note_restored_locked(best.key);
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
            if (mit != mem_map_.end() && resolve_preloaded_memory_locked(mit->second)) {
                auto& snap = mit->second->snap;
                if (!snap->images.empty() ||
                    (int)snap->tokens.size() != n ||
                    std::memcmp(snap->tokens.data(), tokens, (size_t)n * sizeof(int32_t)) != 0) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache key collision/token mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(key);
                note_system_map_hit_locked(*snap);
                note_restored_locked(key);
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
        };
        for (;;) {
            Best best;
            const auto consider = [&](int len, Q4SlabSnapshotOrigin origin, const std::string& key,
                                      bool in_mem) {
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
                if (mit == mem_map_.end()) continue;
                if (!resolve_preloaded_memory_locked(mit->second)) continue;
                touch_memory_locked(mit->second);
                touch_disk_locked(best.key);
                auto& snap = mit->second->snap;
                note_system_map_hit_locked(*snap);
                note_restored_locked(best.key);
                Preview p;
                p.snapshot = snap;
                p.prefix_len = best.len;
                p.origin = snap->origin;
                p.prefill_split = snap->prefill_split;
                p.pinned_base = snap->pinned_base;
                p.images = snap->images;
                return p;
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
            if (mit != mem_map_.end() && resolve_preloaded_memory_locked(mit->second)) {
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
                note_restored_locked(key);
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
                    note_restored_locked(key);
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
        };
        const auto candidate_ok = [&](const std::vector<int32_t>& cand_tokens,
                                      const std::vector<Qwen4ImageKey>& cand_images, int len) {
            if (len < min_prefix || len >= n_prompt) return false;
            if (cand_images.empty() ||
                !slab_snapshot_cache_detail::snapshot_images_equal(cand_images, req_images)) {
                return false;
            }
            if (!slab_snapshot_cache_detail::snapshot_images_fit_prefix(req_images, len)) return false;
            return q4_slab_strict_prefix_match(prompt, n_prompt, cand_tokens.data(), len);
        };
        for (;;) {
            Best best;
            const auto consider = [&](int len, Q4SlabSnapshotOrigin origin, const std::string& key,
                                      bool in_mem) {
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
                if (mit == mem_map_.end()) continue;
                if (!resolve_preloaded_memory_locked(mit->second)) continue;
                auto& snap = mit->second->snap;
                if (!candidate_ok(snap->tokens, snap->images, best.len)) {
                    throw std::runtime_error("Fail-closed: slab vision snapshot cache memory prefix mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(best.key);
                note_system_map_hit_locked(*snap);
                note_restored_locked(best.key);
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
            auto dit = disk_.find(best.key);
            if (dit == disk_.end() ||
                !slab_snapshot_cache_detail::disk_layout_is_vision(dit->second.layout)) {
                throw std::runtime_error("Fail-closed: slab vision snapshot cache disk entry missing for key " +
                                         best.key);
            }
            if (dit->second.origin != best.origin || dit->second.pinned_base) {
                throw std::runtime_error(
                    "Fail-closed: slab vision snapshot cache disk catalog origin mismatch");
            }
            auto snap = load_disk_entry_locked(best.key);
            if ((int)snap->tokens.size() != best.len ||
                !candidate_ok(snap->tokens, snap->images, best.len)) {
                throw std::runtime_error(
                    "Fail-closed: slab vision snapshot cache disk prefix metadata mismatch");
            }
            insert_memory_locked(best.key, snap);
            touch_disk_locked(best.key);
            note_system_map_hit_locked(*snap);
            note_restored_locked(best.key);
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
            if (mit != mem_map_.end() && resolve_preloaded_memory_locked(mit->second)) {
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
                note_restored_locked(key);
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
        };
        const auto candidate_ok = [&](const std::vector<int32_t>& cand_tokens,
                                      const std::vector<Qwen4ImageKey>& cand_images, int len) {
            if (len < min_prefix || len >= n_prompt) return false;
            if (cand_images.empty() ||
                !slab_snapshot_cache_detail::snapshot_images_equal(cand_images, req_images)) {
                return false;
            }
            if (!slab_snapshot_cache_detail::snapshot_images_fit_prefix(req_images, len)) return false;
            return q4_slab_strict_prefix_match(prompt, n_prompt, cand_tokens.data(), len);
        };
        for (;;) {
            Best best;
            const auto consider = [&](int len, Q4SlabSnapshotOrigin origin, const std::string& key,
                                      bool in_mem) {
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
                if (mit == mem_map_.end()) continue;
                if (!resolve_preloaded_memory_locked(mit->second)) continue;
                auto& snap = mit->second->snap;
                if (!candidate_ok(snap->tokens, snap->images, best.len)) {
                    throw std::runtime_error("Fail-closed: slab vision snapshot cache memory prefix mismatch");
                }
                touch_memory_locked(mit->second);
                touch_disk_locked(best.key);
                note_system_map_hit_locked(*snap);
                note_restored_locked(best.key);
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
            auto dit = disk_.find(best.key);
            if (dit == disk_.end() ||
                !slab_snapshot_cache_detail::disk_layout_is_vision(dit->second.layout)) {
                throw std::runtime_error("Fail-closed: slab vision snapshot cache disk entry missing for key " +
                                         best.key);
            }
            const DiskEntry& de = dit->second;
            if (de.origin != best.origin || de.pinned_base ||
                !slab_snapshot_cache_detail::snapshot_images_equal(de.images, req_images) ||
                !slab_snapshot_cache_detail::snapshot_images_fit_prefix(req_images, best.len) ||
                !q4_slab_strict_prefix_match(prompt, n_prompt, de.tokens.data(), best.len)) {
                throw std::runtime_error(
                    "Fail-closed: slab vision snapshot cache disk catalog prefix metadata mismatch");
            }
            return open_disk_preview_locked(best.key, de, best.len);
        }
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
                        if (mit != mem_map_.end() && resolve_preloaded_memory_locked(mit->second)) {
                            if (!mit->second->snap) {
                                throw std::runtime_error("Fail-closed: slab snapshot cache null resident delta parent");
                            }
                            st->resident_base = mit->second->snap;
                            st->resident_base_key = pkey;
                            break;
                        }
                        const std::string ppath =
                            slab_snapshot_cache_detail::disk_path(cfg_.dir, pe.filename);
                        const int pfd = ::open(ppath.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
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
        bool root_pinned = false;
        uint64_t root_pin_tick = 0;
        bool anchor = false;
        uint64_t anchor_tick = 0;
        bool second_chance = false;
        std::shared_ptr<slab_snapshot_cache_detail::PreloadedPayloadMeta> preload_meta;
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
        bool root_pinned = false;
        uint64_t root_pin_tick = 0;
        bool anchor = false;
        uint64_t anchor_tick = 0;
        bool second_chance = false;
        slab_snapshot_cache_detail::Q4SlabFileIdentity ident;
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
    uint64_t anchor_clock_ = 0;
    uint64_t root_pin_clock_ = 0;
    // Startup preload state (workers hold a shared state + alive token; joined in wait_preload/dtor).
    struct PreloadQueue {
        std::mutex mu;
        std::vector<slab_snapshot_cache_detail::PreloadJob> jobs;
        size_t next = 0;
    };
    std::shared_ptr<PreloadQueue> preload_queue_;
    std::mutex preload_join_mu_;
    std::vector<std::thread> preload_workers_;
    std::atomic<uint64_t> preload_planned_{0};
    std::atomic<uint64_t> preload_done_{0};
    uint64_t preload_scanned_ = 0;
    uint64_t preload_loaded_ = 0;
    uint64_t preload_rejected_ = 0;
    uint64_t preload_adopted_ = 0;
    uint64_t preload_promoted_ = 0;
    uint64_t preload_stale_ = 0;
    uint64_t preload_skipped_ = 0;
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

    static void validate_cache_key_hex(const std::string& key_hex) {
        if (key_hex.size() != 64) {
            throw std::runtime_error("Fail-closed: slab snapshot cache invalid content key");
        }
        for (char c : key_hex) {
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
                throw std::runtime_error("Fail-closed: slab snapshot cache invalid content key");
            }
        }
    }

    static bool is_system_base_meta(bool pinned_base, Q4SlabSnapshotOrigin origin, int split,
                                    size_t token_count) {
        return pinned_base && origin == Q4SlabSnapshotOrigin::PrefillBatched && split > 0 &&
               token_count == static_cast<size_t>(split);
    }

    static bool is_system_base_disk(const DiskEntry& e) {
        return is_system_base_meta(e.pinned_base, e.origin, e.prefill_split, e.tokens.size());
    }

    bool note_restored_locked(const std::string& key) {
        if (!cfg_.second_chance) return false;
        bool any = false;
        auto mit = mem_map_.find(key);
        if (mit != mem_map_.end()) {
            mit->second->second_chance = true;
            any = true;
        }
        auto dit = disk_.find(key);
        if (dit != disk_.end()) {
            dit->second.second_chance = true;
            any = true;
        }
        return any;
    }

    void release_oldest_memory_anchor_locked(const std::string* exclude) {
        auto victim = mem_lru_.end();
        for (auto it = mem_lru_.begin(); it != mem_lru_.end(); ++it) {
            if (!it->anchor) continue;
            if (exclude && it->key_hex == *exclude) continue;
            if (victim == mem_lru_.end() || it->anchor_tick < victim->anchor_tick ||
                (it->anchor_tick == victim->anchor_tick && it->key_hex < victim->key_hex)) {
                victim = it;
            }
        }
        if (victim != mem_lru_.end()) {
            victim->anchor = false;
            victim->anchor_tick = 0;
        }
    }

    void release_oldest_disk_anchor_locked(const std::string* exclude) {
        auto victim = disk_.end();
        for (auto it = disk_.begin(); it != disk_.end(); ++it) {
            if (!it->second.anchor) continue;
            if (exclude && it->first == *exclude) continue;
            if (victim == disk_.end() || it->second.anchor_tick < victim->second.anchor_tick ||
                (it->second.anchor_tick == victim->second.anchor_tick &&
                 it->first < victim->first)) {
                victim = it;
            }
        }
        if (victim != disk_.end()) {
            victim->second.anchor = false;
            victim->second.anchor_tick = 0;
        }
    }

    void set_memory_anchor_locked(MemEntry& e) {
        if (e.anchor) {
            e.anchor_tick = ++anchor_clock_;
            return;
        }
        size_t anchored = 0;
        for (const auto& other : mem_lru_) {
            if (&other != &e && other.anchor) ++anchored;
        }
        while (anchored >= static_cast<size_t>(cfg_.prompt_max_anchors)) {
            size_t before = anchored;
            release_oldest_memory_anchor_locked(&e.key_hex);
            anchored = 0;
            for (const auto& other : mem_lru_) {
                if (&other != &e && other.anchor) ++anchored;
            }
            if (anchored >= before) break;
        }
        e.anchor = true;
        e.anchor_tick = ++anchor_clock_;
    }

    void set_disk_anchor_locked(DiskEntry& e, const std::string& key) {
        if (e.anchor) {
            e.anchor_tick = ++anchor_clock_;
            return;
        }
        size_t anchored = 0;
        for (const auto& kv : disk_) {
            if (kv.first != key && kv.second.anchor) ++anchored;
        }
        while (anchored >= static_cast<size_t>(cfg_.prompt_max_anchors)) {
            size_t before = anchored;
            release_oldest_disk_anchor_locked(&key);
            anchored = 0;
            for (const auto& kv : disk_) {
                if (kv.first != key && kv.second.anchor) ++anchored;
            }
            if (anchored >= before) break;
        }
        e.anchor = true;
        e.anchor_tick = ++anchor_clock_;
    }

    bool mark_anchor_locked(const std::string& key, bool require_system_base) {
        auto mit = mem_map_.find(key);
        auto dit = disk_.find(key);
        if (mit == mem_map_.end() && dit == disk_.end()) return false;
        if (require_system_base) {
            bool ok = false;
            if (mit != mem_map_.end()) ok = is_system_base_snapshot(*mit->second->snap);
            if (dit != disk_.end()) ok = ok || is_system_base_disk(dit->second);
            if (!ok) return false;
        }
        if ((mit != mem_map_.end() && (mit->second->pinned || mit->second->root_pinned)) ||
            (dit != disk_.end() && (dit->second.pinned || dit->second.root_pinned))) {
            return false;
        }
        bool changed = false;
        if (mit != mem_map_.end()) {
            set_memory_anchor_locked(*mit->second);
            changed = true;
        }
        if (dit != disk_.end()) {
            set_disk_anchor_locked(dit->second, key);
            changed = true;
        }
        return changed;
    }

    void release_oldest_memory_root_pin_locked(const std::string* exclude) {
        auto victim = mem_lru_.end();
        for (auto it = mem_lru_.begin(); it != mem_lru_.end(); ++it) {
            if (!it->root_pinned) continue;
            if (exclude && it->key_hex == *exclude) continue;
            if (victim == mem_lru_.end() || it->root_pin_tick < victim->root_pin_tick ||
                (it->root_pin_tick == victim->root_pin_tick && it->key_hex < victim->key_hex)) {
                victim = it;
            }
        }
        if (victim != mem_lru_.end()) {
            victim->root_pinned = false;
            victim->root_pin_tick = 0;
        }
    }

    void release_oldest_disk_root_pin_locked(const std::string* exclude) {
        auto victim = disk_.end();
        for (auto it = disk_.begin(); it != disk_.end(); ++it) {
            if (!it->second.root_pinned) continue;
            if (exclude && it->first == *exclude) continue;
            if (victim == disk_.end() ||
                it->second.root_pin_tick < victim->second.root_pin_tick ||
                (it->second.root_pin_tick == victim->second.root_pin_tick &&
                 it->first < victim->first)) {
                victim = it;
            }
        }
        if (victim != disk_.end()) {
            victim->second.root_pinned = false;
            victim->second.root_pin_tick = 0;
        }
    }

    void set_memory_root_pin_locked(MemEntry& e) {
        e.anchor = false;
        e.anchor_tick = 0;
        if (e.root_pinned) {
            e.root_pin_tick = ++root_pin_clock_;
            return;
        }
        size_t pinned = 0;
        for (const auto& other : mem_lru_) {
            if (&other != &e && other.root_pinned) ++pinned;
        }
        while (pinned >= static_cast<size_t>(cfg_.multi_root_max_pins)) {
            size_t before = pinned;
            release_oldest_memory_root_pin_locked(&e.key_hex);
            pinned = 0;
            for (const auto& other : mem_lru_) {
                if (&other != &e && other.root_pinned) ++pinned;
            }
            if (pinned >= before) break;
        }
        e.root_pinned = true;
        e.root_pin_tick = ++root_pin_clock_;
    }

    void set_disk_root_pin_locked(DiskEntry& e, const std::string& key) {
        e.anchor = false;
        e.anchor_tick = 0;
        if (e.root_pinned) {
            e.root_pin_tick = ++root_pin_clock_;
            return;
        }
        size_t pinned = 0;
        for (const auto& kv : disk_) {
            if (kv.first != key && kv.second.root_pinned) ++pinned;
        }
        while (pinned >= static_cast<size_t>(cfg_.multi_root_max_pins)) {
            size_t before = pinned;
            release_oldest_disk_root_pin_locked(&key);
            pinned = 0;
            for (const auto& kv : disk_) {
                if (kv.first != key && kv.second.root_pinned) ++pinned;
            }
            if (pinned >= before) break;
        }
        e.root_pinned = true;
        e.root_pin_tick = ++root_pin_clock_;
    }

    bool pin_root_locked(const std::string& key) {
        auto mit = mem_map_.find(key);
        auto dit = disk_.find(key);
        if (mit == mem_map_.end() && dit == disk_.end()) return false;
        if (mit != mem_map_.end()) set_memory_root_pin_locked(*mit->second);
        if (dit != disk_.end()) set_disk_root_pin_locked(dit->second, key);
        return true;
    }

    void maybe_auto_anchor_system_base_locked(const std::string& key, MemEntry& e) {
        if (!cfg_.prompt_anchors || e.pinned || e.root_pinned || e.anchor) return;
        if (is_system_base_snapshot(*e.snap)) set_memory_anchor_locked(e);
        (void)key;
    }

    void maybe_auto_anchor_system_base_disk_locked(const std::string& key, DiskEntry& e) {
        if (!cfg_.prompt_anchors || e.pinned || e.root_pinned || e.anchor) return;
        if (is_system_base_disk(e)) set_disk_anchor_locked(e, key);
    }

    bool verify_preloaded_meta_locked(const slab_snapshot_cache_detail::PreloadedPayloadMeta& meta) const {
        if (meta.checks.empty() || meta.info.key_hex.size() != 64) return false;
        if (meta.checks[0].node.key_hex != meta.info.key_hex) return false;
        for (const auto& chk : meta.checks) {
            auto dit = disk_.find(chk.node.key_hex);
            if (dit == disk_.end()) return false;
            const auto cur = node_desc_locked(dit->first, dit->second);
            if (!slab_snapshot_cache_detail::delta_node_metadata_equal(cur, chk.node)) return false;
            std::string why;
            if (!slab_snapshot_cache_detail::verify_file_identity_and_header(
                    chk.node.path, chk.ident, chk.header, &why)) {
                return false;
            }
        }
        const DiskEntry& de = disk_.at(meta.info.key_hex);
        if (de.filename != meta.info.filename || de.file_bytes != meta.info.file_bytes ||
            de.layout != meta.info.layout || de.origin != meta.info.origin ||
            de.prefill_split != meta.info.prefill_split || de.pinned_base != meta.info.pinned_base ||
            de.parent_key != meta.info.parent_key || de.chain_depth != meta.info.chain_depth ||
            de.shared_full_blocks != meta.info.shared_full_blocks ||
            de.tokens != meta.info.tokens ||
            !slab_snapshot_cache_detail::snapshot_images_equal(de.images, meta.info.images) ||
            !(de.geom == meta.info.geom)) {
            return false;
        }
        return true;
    }

    // Verifies a preloaded RAM entry against the current disk file identity + header and catalog
    // metadata. On success the immutable payload becomes a regular RAM entry; on mismatch the
    // stale entry is dropped so the caller falls back to the strict disk loader (fail closed).
    bool resolve_preloaded_memory_locked(std::list<MemEntry>::iterator it) {
        if (!it->preload_meta) return true;
        const auto meta = it->preload_meta;
        if (!meta || !verify_preloaded_meta_locked(*meta)) {
            remove_memory_entry_locked(it);
            ++preload_stale_;
            return false;
        }
        it->preload_meta.reset();
        ++preload_promoted_;
        return true;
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

    static int memory_entry_tier(const MemEntry& e) {
        if (e.pinned) return 3;
        if (e.root_pinned) return 2;
        if (e.anchor) return 1;
        return 0;
    }

    void evict_memory_locked() {
        if (mem_lru_.empty()) return;
        // Protection tiers (lowest first): ordinary -> prompt/system anchor -> root pin ->
        // system-map pin. With all retention policies disabled only tiers 0 and 3 exist, which is
        // exactly the original unpinned-LRU / oldest-pin fallback.
        for (int want_tier = 0; want_tier <= 3; ++want_tier) {
            std::vector<std::list<MemEntry>::iterator> cand;
            if (want_tier == 0) {
                for (auto it = mem_lru_.end(); it != mem_lru_.begin();) {
                    --it;
                    if (memory_entry_tier(*it) == 0) cand.push_back(it);
                }
            } else {
                for (auto it = mem_lru_.begin(); it != mem_lru_.end(); ++it) {
                    if (memory_entry_tier(*it) == want_tier) cand.push_back(it);
                }
            }
            if (cand.empty()) continue;
            if (want_tier == 0 && cfg_.prompt_anchors && cfg_.prompt_neighbor_eviction) {
                const auto nearest_distance = [&](std::list<MemEntry>::iterator it) {
                    long long best = std::numeric_limits<long long>::max();
                    const long long pos = static_cast<long long>(it->snap->tokens.size());
                    for (const auto& other : mem_lru_) {
                        if (&other == &*it) continue;
                        long long d = pos - static_cast<long long>(other.snap->tokens.size());
                        if (d < 0) d = -d;
                        if (d < best) best = d;
                    }
                    return best;
                };
                std::sort(cand.begin(), cand.end(),
                          [&](std::list<MemEntry>::iterator a, std::list<MemEntry>::iterator b) {
                              const long long da = nearest_distance(a);
                              const long long db = nearest_distance(b);
                              if (da != db) return da < db;
                              if (a->snap->tokens.size() != b->snap->tokens.size()) {
                                  return a->snap->tokens.size() > b->snap->tokens.size();
                              }
                              return a->key_hex < b->key_hex;
                          });
            } else if (want_tier == 1) {
                std::sort(cand.begin(), cand.end(),
                          [](std::list<MemEntry>::iterator a, std::list<MemEntry>::iterator b) {
                              if (a->anchor_tick != b->anchor_tick) return a->anchor_tick < b->anchor_tick;
                              return a->key_hex < b->key_hex;
                          });
            } else if (want_tier == 2) {
                std::sort(cand.begin(), cand.end(),
                          [](std::list<MemEntry>::iterator a, std::list<MemEntry>::iterator b) {
                              if (a->root_pin_tick != b->root_pin_tick) return a->root_pin_tick < b->root_pin_tick;
                              return a->key_hex < b->key_hex;
                          });
            } else if (want_tier == 3) {
                std::sort(cand.begin(), cand.end(),
                          [](std::list<MemEntry>::iterator a, std::list<MemEntry>::iterator b) {
                              if (a->pinned_tick != b->pinned_tick) return a->pinned_tick < b->pinned_tick;
                              return a->key_hex < b->key_hex;
                          });
            }
            if (want_tier == 0 && cfg_.second_chance) {
                size_t unprotected = 0;
                for (auto it : cand) if (!it->second_chance) ++unprotected;
                if (unprotected > 0) {
                    auto victim = mem_lru_.end();
                    for (auto it : cand) {
                        if (it->second_chance) {
                            it->second_chance = false;
                            touch_memory_locked(it); // spend the one bit, move to newest
                            continue;
                        }
                        victim = it;
                        break;
                    }
                    if (victim != mem_lru_.end()) {
                        remove_memory_entry_locked(victim);
                        return;
                    }
                }
            }
            remove_memory_entry_locked(cand.front());
            return;
        }
        remove_memory_entry_locked(std::prev(mem_lru_.end()));
    }

    bool insert_memory_locked(
            const std::string& key, const std::shared_ptr<Q4SlabSnapshot>& snap,
            std::shared_ptr<slab_snapshot_cache_detail::PreloadedPayloadMeta> preload_meta = nullptr) {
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
        MemEntry entry;
        entry.key_hex = key;
        entry.snap = snap;
        if (want_pin) {
            entry.pinned = true;
            entry.pinned_tick = ++pin_tick_counter_;
            ++pinned_count_;
        }
        mem_lru_.push_front(std::move(entry));
        auto inserted = mem_lru_.begin();
        mem_map_[key] = inserted;
        auto dit = cfg_.dir.empty() ? disk_.end() : disk_.find(key);
        if (dit != disk_.end()) {
            if (cfg_.second_chance && dit->second.second_chance) inserted->second_chance = true;
            if (cfg_.multi_root_pins && dit->second.root_pinned) {
                set_memory_root_pin_locked(*inserted);
            } else if (cfg_.prompt_anchors && dit->second.anchor) {
                set_memory_anchor_locked(*inserted);
            }
        }
        if (preload_meta) inserted->preload_meta = std::move(preload_meta);
        maybe_auto_anchor_system_base_locked(key, *inserted);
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
            slab_snapshot_cache_detail::Q4SlabFileIdentity ident;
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
            std::string ident_why;
            slab_snapshot_cache_detail::Q4SlabFileIdentity ident;
            if (!slab_snapshot_cache_detail::stat_regular_file_identity(path, &ident, &ident_why)) {
                throw std::runtime_error("Fail-closed: slab snapshot cache entry is not a regular file: '" +
                                         path + "' (" + ident_why + ")");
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
            if (ident.size != sc.meta.file_bytes) {
                throw std::runtime_error("Fail-closed: slab snapshot cache file identity/header size mismatch in '" +
                                         path + "'");
            }
            sc.ident = ident;
            scanned.push_back(std::move(sc));
        }
        if (scan_ec) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot scan dir '" + cfg_.dir +
                                     "': " + scan_ec.message());
        }
        std::sort(scanned.begin(), scanned.end(), [](const Scanned& a, const Scanned& b) {
            if (a.ident.mtime_ns != b.ident.mtime_ns) return a.ident.mtime_ns < b.ident.mtime_ns;
            return a.key < b.key;
        });
        for (auto& sc : scanned) {
            if (disk_.find(sc.key) != disk_.end()) {
                throw std::runtime_error("Fail-closed: slab snapshot cache duplicate disk entries for key " +
                                         sc.key + " ('" + sc.filename + "')");
            }
            DiskEntry de;
            de.ident = sc.ident;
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
        if (cfg_.prompt_anchors) {
            for (const auto& sc : scanned) {
                auto it = disk_.find(sc.key);
                if (it != disk_.end()) {
                    maybe_auto_anchor_system_base_disk_locked(it->first, it->second);
                }
            }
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

    static int disk_entry_tier(const DiskEntry& e) {
        if (e.pinned) return 3;
        if (e.root_pinned) return 2;
        if (e.anchor) return 1;
        return 0;
    }

    std::unordered_map<std::string, DiskEntry>::iterator
    disk_evict_victim_locked(const std::string* exclude_key) {
        using It = std::unordered_map<std::string, DiskEntry>::iterator;
        auto skipped = [&](const std::string& key, const DiskEntry& e) {
            if (exclude_key && key == *exclude_key) return true;
            if (is_protected_locked(key)) return true;
            if (!inflight_key_.empty() && key == inflight_key_) return true;
            if (e.children != 0) return true; // protect non-leaf parents from direct eviction
            return false;
        };
        // Leaf-first with the same deterministic protection tiers as RAM: ordinary -> anchor ->
        // root pin -> system-map pin. Disabled policies leave only tiers 0 and 3, preserving the
        // legacy unpinned-LRU then oldest-pinned fallback.
        for (int want_tier = 0; want_tier <= 3; ++want_tier) {
            std::vector<It> cand;
            for (auto it = disk_.begin(); it != disk_.end(); ++it) {
                if (skipped(it->first, it->second)) continue;
                if (disk_entry_tier(it->second) != want_tier) continue;
                cand.push_back(it);
            }
            if (cand.empty()) continue;
            if (want_tier == 0 && cfg_.prompt_anchors && cfg_.prompt_neighbor_eviction) {
                const auto nearest_distance = [&](It it) {
                    long long best = std::numeric_limits<long long>::max();
                    const long long pos = static_cast<long long>(it->second.tokens.size());
                    for (const auto& kv : disk_) {
                        if (kv.first == it->first) continue;
                        long long d = pos - static_cast<long long>(kv.second.tokens.size());
                        if (d < 0) d = -d;
                        if (d < best) best = d;
                    }
                    return best;
                };
                std::sort(cand.begin(), cand.end(), [&](It a, It b) {
                    const long long da = nearest_distance(a);
                    const long long db = nearest_distance(b);
                    if (da != db) return da < db;
                    if (a->second.tokens.size() != b->second.tokens.size()) {
                        return a->second.tokens.size() > b->second.tokens.size();
                    }
                    return a->first < b->first;
                });
            } else if (want_tier == 0) {
                std::sort(cand.begin(), cand.end(), [](It a, It b) {
                    if (a->second.last_used != b->second.last_used) {
                        return a->second.last_used < b->second.last_used;
                    }
                    return a->first < b->first;
                });
            } else if (want_tier == 1) {
                std::sort(cand.begin(), cand.end(), [](It a, It b) {
                    if (a->second.anchor_tick != b->second.anchor_tick) {
                        return a->second.anchor_tick < b->second.anchor_tick;
                    }
                    return a->first < b->first;
                });
            } else if (want_tier == 2) {
                std::sort(cand.begin(), cand.end(), [](It a, It b) {
                    if (a->second.root_pin_tick != b->second.root_pin_tick) {
                        return a->second.root_pin_tick < b->second.root_pin_tick;
                    }
                    return a->first < b->first;
                });
            } else {
                std::sort(cand.begin(), cand.end(), [](It a, It b) {
                    if (a->second.pinned_tick != b->second.pinned_tick) {
                        return a->second.pinned_tick < b->second.pinned_tick;
                    }
                    return a->first < b->first;
                });
            }
            if (want_tier == 0 && cfg_.second_chance) {
                size_t unprotected = 0;
                for (auto it : cand) if (!it->second.second_chance) ++unprotected;
                if (unprotected > 0) {
                    auto victim = disk_.end();
                    for (auto it : cand) {
                        if (it->second.second_chance) {
                            it->second.second_chance = false;
                            it->second.last_used = ++tick_;
                            continue;
                        }
                        victim = it;
                        break;
                    }
                    if (victim != disk_.end()) return victim;
                }
            }
            return cand.front();
        }
        return disk_.end();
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
        const std::string written_path = slab_snapshot_cache_detail::disk_path(cfg_.dir, job.filename);
        std::string ident_why;
        slab_snapshot_cache_detail::Q4SlabFileIdentity written_ident;
        if (!slab_snapshot_cache_detail::stat_regular_file_identity(
                written_path, &written_ident, &ident_why)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache cannot stat written entry '" +
                                     written_path + "': " + ident_why);
        }
        if (written_ident.size != static_cast<uint64_t>(job.file_bytes)) {
            throw std::runtime_error(
                "Fail-closed: slab snapshot cache written entry size mismatch for '" + written_path + "'");
        }
        DiskEntry de;
        de.ident = written_ident;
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
        {
            auto inserted = disk_.find(job.key_hex);
            if (inserted != disk_.end()) {
                maybe_auto_anchor_system_base_disk_locked(inserted->first, inserted->second);
            }
        }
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
        g.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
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
            if (mit != mem_map_.end() && resolve_preloaded_memory_locked(mit->second)) {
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
        if (mit != mem_map_.end() && resolve_preloaded_memory_locked(mit->second)) {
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
        p.fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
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
        note_restored_locked(st.info.key_hex);
        return snap;
    }

    slab_snapshot_cache_detail::DiskLoadInfo disk_info_from_entry_locked(
            const std::string& key, const DiskEntry& e) const {
        slab_snapshot_cache_detail::DiskLoadInfo info;
        info.key_hex = key;
        info.filename = e.filename;
        info.tokens = e.tokens;
        info.images = e.images;
        info.origin = e.origin;
        info.prefill_split = e.prefill_split;
        info.pinned_base = e.pinned_base;
        info.file_bytes = e.file_bytes;
        info.layout = e.layout;
        info.parent_key = e.parent_key;
        info.parent_token_count = e.parent_token_count;
        info.parent_origin = e.parent_origin;
        info.parent_prefill_split = e.parent_prefill_split;
        info.parent_pinned_base = e.parent_pinned_base;
        info.shared_full_blocks = e.shared_full_blocks;
        info.chain_depth = e.chain_depth;
        info.geom = e.geom;
        return info;
    }

    bool make_preload_job_locked(const std::string& key, const DiskEntry& e,
                                 slab_snapshot_cache_detail::PreloadJob* job, size_t* cost) const {
        if (job == nullptr || cost == nullptr) return false;
        *job = slab_snapshot_cache_detail::PreloadJob{};
        job->info = disk_info_from_entry_locked(key, e);
        job->path = slab_snapshot_cache_detail::disk_path(cfg_.dir, e.filename);
        size_t total = static_cast<size_t>(e.file_bytes);
        auto push_node = [&](const std::string& node_key, const DiskEntry& de) {
            auto node = node_desc_locked(node_key, de);
            if (node.path.empty() || de.ident.size == 0) return false;
            slab_snapshot_cache_detail::PreloadChainNode c;
            c.node = std::move(node);
            c.node.fd = -1;
            c.ident = de.ident;
            job->chain.push_back(std::move(c));
            return true;
        };
        if (!push_node(key, e)) return false;
        if (slab_snapshot_cache_detail::disk_layout_is_delta(e.layout)) {
            const bool vision_delta =
                e.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta;
            std::unordered_set<std::string> seen;
            seen.insert(key);
            const std::vector<int32_t>* child_tokens = &e.tokens;
            while (slab_snapshot_cache_detail::disk_layout_is_delta(job->chain.back().node.layout)) {
                if (job->chain.size() > static_cast<size_t>(kQ4SlabCacheDeltaMaxDepthLimit) + 1) {
                    return false;
                }
                const auto& child_node = job->chain.back().node;
                if (vision_delta) {
                    if (child_node.layout != slab_snapshot_cache_detail::DiskLayout::VisionDelta) {
                        return false;
                    }
                } else if (child_node.layout != slab_snapshot_cache_detail::DiskLayout::Delta) {
                    return false;
                }
                if (child_node.chain_depth == 0 ||
                    child_node.chain_depth > static_cast<uint32_t>(cfg_.delta_max_depth)) {
                    return false;
                }
                const std::string pkey = child_node.parent_key;
                if (pkey.empty() || !seen.insert(pkey).second) return false;
                auto pit = disk_.find(pkey);
                if (pit == disk_.end()) return false;
                const DiskEntry& pe = pit->second;
                if (pe.chain_depth > static_cast<uint32_t>(cfg_.delta_max_depth)) return false;
                const auto pnode = node_desc_locked(pkey, pe);
                try {
                    if (vision_delta) {
                        slab_snapshot_cache_detail::validate_vision_delta_parent_link_fields(
                            child_node, pnode, job->path);
                    } else {
                        slab_snapshot_cache_detail::validate_delta_parent_link_fields(
                            child_node, pnode, job->path);
                    }
                } catch (const std::exception&) {
                    return false;
                }
                if (!slab_snapshot_cache_detail::tokens_strict_prefix(pe.tokens, *child_tokens)) {
                    return false;
                }
                total = slab_snapshot_cache_detail::checked_add(total,
                                                                 static_cast<size_t>(pe.file_bytes),
                                                                 "preload chain");
                if (!push_node(pkey, pe)) return false;
                child_tokens = &pe.tokens;
            }
            const auto expected_root = vision_delta
                                           ? slab_snapshot_cache_detail::DiskLayout::Vision
                                           : slab_snapshot_cache_detail::DiskLayout::Full;
            if (job->chain.back().node.layout != expected_root) return false;
        } else if (e.layout != slab_snapshot_cache_detail::DiskLayout::Full &&
                   e.layout != slab_snapshot_cache_detail::DiskLayout::Vision) {
            return false;
        }
        *cost = total;
        return true;
    }

    void preload_worker_loop(std::shared_ptr<PreloadQueue> q,
                             std::function<void()> hook,
                             std::shared_ptr<slab_snapshot_cache_detail::CacheAliveToken> alive) {
        for (;;) {
            if (!alive || !alive->alive.load(std::memory_order_acquire)) break;
            size_t idx = 0;
            {
                std::lock_guard<std::mutex> lk(q->mu);
                if (q->next >= q->jobs.size()) break;
                idx = q->next++;
            }
            const auto& job = q->jobs[idx];
            try {
                if (hook) hook();
                if (!alive || !alive->alive.load(std::memory_order_acquire)) {
                    preload_done_.fetch_add(1);
                    continue;
                }
                auto res = slab_snapshot_cache_detail::load_preloaded_from_disk(job);
                if (!alive || !alive->alive.load(std::memory_order_acquire)) {
                    preload_done_.fetch_add(1);
                    continue;
                }
                auto meta = std::make_shared<slab_snapshot_cache_detail::PreloadedPayloadMeta>();
                meta->info = job.info;
                meta->checks = std::move(res.checks);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ++preload_loaded_;
                    if (alive && alive->alive.load(std::memory_order_acquire) &&
                        mem_map_.find(job.info.key_hex) == mem_map_.end() &&
                        verify_preloaded_meta_locked(*meta)) {
                        if (insert_memory_locked(job.info.key_hex, res.snap, meta)) {
                            ++preload_adopted_;
                        } else {
                            ++preload_skipped_;
                        }
                    } else {
                        ++preload_skipped_;
                    }
                }
            } catch (const std::exception&) {
                if (alive && alive->alive.load(std::memory_order_acquire)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    ++preload_rejected_;
                }
            }
            preload_done_.fetch_add(1);
        }
    }

    void start_preload() {
        struct Cand {
            std::string key;
            int64_t mtime_ns = 0;
            size_t cost = 0;
            slab_snapshot_cache_detail::PreloadJob job;
        };
        std::vector<Cand> cands;
        auto q = std::make_shared<PreloadQueue>();
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& kv : disk_) {
                ++preload_scanned_;
                Cand c;
                c.key = kv.first;
                c.mtime_ns = kv.second.ident.mtime_ns;
                if (!make_preload_job_locked(kv.first, kv.second, &c.job, &c.cost)) {
                    ++preload_skipped_;
                    continue;
                }
                cands.push_back(std::move(c));
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                if (a.mtime_ns != b.mtime_ns) return a.mtime_ns > b.mtime_ns;
                return a.key < b.key;
            });
            const size_t preload_work_budget =
                std::min(cfg_.preload_max_bytes, cfg_.max_bytes);
            const int preload_work_entries =
                std::min(cfg_.preload_max_entries, cfg_.max_entries);
            size_t used = 0;
            for (auto& c : cands) {
                const size_t remaining =
                    preload_work_budget > used ? preload_work_budget - used : 0;
                if (static_cast<int>(q->jobs.size()) >= preload_work_entries ||
                    c.cost > remaining) {
                    ++preload_skipped_;
                    continue;
                }
                used += c.cost;
                q->jobs.push_back(std::move(c.job));
            }
            preload_planned_.store(q->jobs.size());
            preload_done_.store(0);
            preload_queue_ = q;
        }
        if (q->jobs.empty()) return;
        const int threads =
            std::max(1, std::min(cfg_.preload_threads, static_cast<int>(q->jobs.size())));
        auto hook = cfg_.preload_test_hook;
        auto alive = alive_;
        for (int i = 0; i < threads; ++i) {
            preload_workers_.emplace_back(
                [this, q, hook, alive]() { preload_worker_loop(q, hook, alive); });
        }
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
