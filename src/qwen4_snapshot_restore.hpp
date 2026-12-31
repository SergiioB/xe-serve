// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// CPU-only planning and storage helpers for Qwen4 prefix-snapshot restore.
//
// A Q4RankSnapshot is restored into scattered device buffers in one canonical order (PLE ring,
// per-layer recurrent states and QSA KV/indexer state, then the MTP layer). Restore has two byte-
// exact paths built from the same segment plan:
//   - legacy: pack segment bytes into the engine's pinned staging buffer and issue h2d() copies
//     (with sync between full staging chunks);
//   - pinned restore mirror: keep the packed restore-order bytes in a bounded chain of pinned
//     chunks, one mirror per cached Q4PrefixEntry, so later restores issue h2d() directly from
//     pinned memory without the intermediate host memcpy.
// Both paths upload the exact same bytes to the exact same device offsets. The mirror is keyed by
// the cached entry's weak self-reference and the rank-snapshot address; it never extends an entry's
// lifetime and falls back to the staged path when disabled, full, oversized, or its allocation
// failed.

#include "qwen4_prefix_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

inline constexpr size_t kQ4PinnedRestoreChunkMaxBytes = 64ULL << 20; // 64 MiB per pinned chunk
inline constexpr size_t kQ4PinnedRestoreMaxMb = 65536;               // 64 GiB opt-in cap

// Strict CLI/env parsing for XE_PREFIX_PINNED_RESTORE_MB. Unset/non-digits/range errors throw so
// a typo cannot silently pin the wrong amount of host RAM. 0 disables the mirror (default).
inline size_t parse_prefix_pinned_restore_mb(const char* raw,
                                             const char* source_name = "XE_PREFIX_PINNED_RESTORE_MB") {
    if (raw == nullptr) return 0;
    const std::string s(raw);
    if (s.empty()) {
        throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                 " must be an integer in [0, 65536] (got '')");
    }
    for (char ch : s) {
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                     " must be an integer in [0, 65536] (got '" + s + "')");
        }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(s.c_str(), &end, 10);
    if (end != s.c_str() + s.size() || errno == ERANGE || val > kQ4PinnedRestoreMaxMb) {
        throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                 " must be an integer in [0, 65536] (got '" + s + "')");
    }
    return static_cast<size_t>(val);
}

// One destination upload in restore order: either a std::vector<uint8_t> state buffer or a
// Q4CowBuf whose blocks are uploaded concatenated to one contiguous device destination.
struct Q4RestoreSegment {
    enum class Kind : uint8_t { Vec, Cow };
    Kind kind = Kind::Vec;
    void* dst = nullptr;
    const std::vector<uint8_t>* vec = nullptr;
    const Q4CowBuf* cow = nullptr;
    size_t bytes = 0;

    static Q4RestoreSegment vec_seg(void* dst, const std::vector<uint8_t>& src) {
        Q4RestoreSegment s;
        s.kind = Kind::Vec;
        s.dst = dst;
        s.vec = &src;
        s.bytes = src.size();
        return s;
    }
    static Q4RestoreSegment cow_seg(void* dst, const Q4CowBuf& src) {
        Q4RestoreSegment s;
        s.kind = Kind::Cow;
        s.dst = dst;
        s.cow = &src;
        s.bytes = src.total_bytes;
        return s;
    }
};

// Validate that every segment's declared byte count matches its source blocks/vector exactly.
// The mirror path is fail-closed on a mismatch; valid captures/XEP3 archives always sum exactly.
inline bool q4_validate_restore_segments(const std::vector<Q4RestoreSegment>& segs,
                                         std::string* err_out = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (err_out) *err_out = msg;
        return false;
    };
    for (size_t i = 0; i < segs.size(); ++i) {
        const auto& s = segs[i];
        if (s.kind == Q4RestoreSegment::Kind::Vec) {
            if (s.vec == nullptr) return fail("restore segment " + std::to_string(i) + " has no vector");
            if (s.vec->size() != s.bytes) {
                return fail("restore segment " + std::to_string(i) + " vector byte count mismatch");
            }
        } else {
            if (s.cow == nullptr) return fail("restore segment " + std::to_string(i) + " has no COW buffer");
            if (s.cow->total_bytes != s.bytes) {
                return fail("restore segment " + std::to_string(i) + " COW total_bytes mismatch");
            }
            size_t sum = 0;
            for (const auto& blk : s.cow->blocks) {
                if (blk && !blk->empty()) sum += blk->size();
            }
            if (sum != s.bytes) {
                return fail("restore segment " + std::to_string(i) + " COW block byte sum mismatch");
            }
        }
    }
    return true;
}

inline size_t q4_restore_segments_bytes(const std::vector<Q4RestoreSegment>& segs) {
    size_t total = 0;
    for (const auto& s : segs) {
        if (s.bytes > std::numeric_limits<size_t>::max() - total) {
            throw std::runtime_error("restore segment byte sum overflow");
        }
        total += s.bytes;
    }
    return total;
}

// Pack every segment's source bytes (vectors and concatenated COW blocks) into a chain of
// writable chunk spans in restore order. Throws if the segment plan is invalid/truncated or the
// chunk chain is too small.
template <typename ChunkSpan>
inline void q4_pack_restore_segments(const std::vector<Q4RestoreSegment>& segs,
                                     const std::vector<ChunkSpan>& chunks) {
    std::string err;
    if (!q4_validate_restore_segments(segs, &err)) throw std::runtime_error("restore pack: " + err);
    size_t capacity = 0;
    for (const auto& ch : chunks) {
        if (ch.size() > std::numeric_limits<size_t>::max() - capacity) {
            throw std::runtime_error("restore pack: chunk capacity overflow");
        }
        capacity += ch.size();
    }
    if (q4_restore_segments_bytes(segs) > capacity) {
        throw std::runtime_error("restore pack: mirror chunks too small for snapshot");
    }
    size_t ci = 0;
    size_t co = 0;
    auto emit = [&](const uint8_t* src, size_t n) {
        while (n > 0) {
            while (ci < chunks.size() && co == chunks[ci].size()) {
                ++ci;
                co = 0;
            }
            if (ci >= chunks.size()) throw std::runtime_error("restore pack: mirror chunk chain exhausted");
            auto& ch = chunks[ci];
            const size_t take = std::min(n, ch.size() - co);
            std::memcpy(ch.data() + co, src, take);
            co += take;
            src += take;
            n -= take;
        }
    };
    for (const auto& s : segs) {
        if (s.kind == Q4RestoreSegment::Kind::Vec) {
            if (!s.vec->empty()) emit(s.vec->data(), s.vec->size());
        } else {
            for (const auto& blk : s.cow->blocks) {
                if (blk && !blk->empty()) emit(blk->data(), blk->size());
            }
        }
    }
}

// Replay the packed restore-order mirror bytes directly to each segment destination. `upload` is
// called with (dst, src, bytes) and may split a segment at mirror chunk boundaries.
template <typename UploadFn>
inline void q4_replay_restore_segments_from_mirror(const std::vector<Q4RestoreSegment>& segs,
                                                   const std::vector<std::span<const uint8_t>>& chunks,
                                                   UploadFn&& upload) {
    size_t ci = 0;
    size_t co = 0;
    for (const auto& s : segs) {
        size_t off = 0;
        while (off < s.bytes) {
            while (ci < chunks.size() && co == chunks[ci].size()) {
                ++ci;
                co = 0;
            }
            if (ci >= chunks.size()) throw std::runtime_error("restore replay: mirror truncated");
            const auto& ch = chunks[ci];
            const size_t take = std::min(s.bytes - off, ch.size() - co);
            upload(static_cast<uint8_t*>(s.dst) + off, ch.data() + co, take);
            co += take;
            off += take;
        }
    }
}

// Legacy staged restore path, factored so host tests can compare its byte output with the pinned
// mirror byte-for-byte. It keeps the exact staging rules: pack into `stage` up to `stage_cap`,
// sync before reusing the buffer, emit one h2d per contiguous packed run, and upload oversized
// blocks/vectors directly from their source pointer. Source vectors belong to the caller snapshot
// (or to the contiguous COW blocks) and must stay alive until the caller completes l0_.sync().
template <typename H2dFn, typename SyncFn>
inline void q4_restore_segments_staged(const std::vector<Q4RestoreSegment>& segs,
                                       uint8_t* stage, size_t stage_cap,
                                       H2dFn&& h2d, SyncFn&& sync) {
    size_t stage_used = 0;
    auto flush_stage = [&]() {
        if (stage_used > 0) {
            sync();
            stage_used = 0;
        }
    };
    // Every buffer starts on its own 64-byte line of the stage. On Panther Lake (Arc B390), a copy whose source began
    // inside a line shared with the previous buffer delivered wrong bytes up to the next 64-byte boundary.
    auto align_stage = [&]() { stage_used = (stage_used + 63) & ~(size_t)63; };
    auto upload_vec = [&](void* dst, const std::vector<uint8_t>& src) {
        if (src.empty()) return;
        align_stage();
        if (stage && stage_cap > 0 && src.size() <= stage_cap) {
            if (stage_used + src.size() > stage_cap) flush_stage();
            std::memcpy(stage + stage_used, src.data(), src.size());
            h2d(dst, stage + stage_used, src.size());
            stage_used += src.size();
            return;
        }
        h2d(dst, src.data(), src.size()); // h2d-batch-synced
        // Caller completes l0_.sync() after this batch before releasing snapshot sources.
    };
    auto upload_cow = [&](void* dst, const Q4CowBuf& src) {
        if (src.empty()) return;
        align_stage();
        uint8_t* dst_u8 = static_cast<uint8_t*>(dst);
        size_t dst_off = 0;
        if (stage && stage_cap > 0) {
            size_t run_dst_off = 0;
            size_t run_stage_off = stage_used;
            size_t run_bytes = 0;
            auto emit_run = [&]() {
                if (run_bytes > 0) {
                    h2d(dst_u8 + run_dst_off, stage + run_stage_off, run_bytes);
                    run_bytes = 0;
                }
            };
            for (const auto& blk : src.blocks) {
                if (!blk || blk->empty()) continue;
                const size_t bl = blk->size();
                if (bl > stage_cap) {
                    emit_run();
                    h2d(dst_u8 + dst_off, blk->data(), bl);
                    dst_off += bl;
                    run_dst_off = dst_off;
                    run_stage_off = stage_used;
                    continue;
                }
                if (stage_used + bl > stage_cap) {
                    emit_run();
                    flush_stage();
                    run_dst_off = dst_off;
                    run_stage_off = 0;
                }
                if (run_bytes == 0) {
                    run_dst_off = dst_off;
                    run_stage_off = stage_used;
                }
                std::memcpy(stage + stage_used, blk->data(), bl);
                stage_used += bl;
                run_bytes += bl;
                dst_off += bl;
            }
            emit_run();
            return;
        }
        for (const auto& blk : src.blocks) {
            if (blk && !blk->empty()) {
                h2d(dst_u8 + dst_off, blk->data(), blk->size());
                dst_off += blk->size();
            }
        }
    };
    for (const auto& s : segs) {
        if (s.kind == Q4RestoreSegment::Kind::Vec) upload_vec(s.dst, *s.vec);
        else upload_cow(s.dst, *s.cow);
    }
}

// Bookkeeping for a bounded chain of pinned restore-mirror chunks. The caller owns the actual
// pinned allocations; this class assigns/frees chunk indices, caches mirrors against a weak entry
// identity and evicts the least-recently-used mirror when the budget is full. It is header-only
// and CPU-testable without Level Zero.
class Q4RestoreMirrorCache {
public:
    struct Entry {
        const void* owner_ptr = nullptr;
        std::weak_ptr<const void> owner;
        const void* snap_key = nullptr;
        std::vector<uint32_t> chunks;
        size_t bytes = 0;
        uint64_t last_use = 0;
    };

    void configure(size_t n_chunks, size_t chunk_bytes) {
        clear();
        n_chunks_ = n_chunks;
        chunk_bytes_ = chunk_bytes;
        used_.assign(n_chunks_, 0);
    }

    void clear() {
        entries_.clear();
        used_.clear();
        n_chunks_ = 0;
        chunk_bytes_ = 0;
        tick_ = 0;
    }

    bool enabled() const { return n_chunks_ > 0 && chunk_bytes_ > 0; }
    size_t n_chunks() const { return n_chunks_; }
    size_t chunk_bytes() const { return chunk_bytes_; }
    size_t max_bytes() const { return n_chunks_ * chunk_bytes_; }
    size_t entry_count() const { return entries_.size(); }

    size_t used_chunks() const {
        size_t n = 0;
        for (uint8_t u : used_) n += u ? 1 : 0;
        return n;
    }
    size_t used_bytes() const { return used_chunks() * chunk_bytes_; }

    void prune_expired() {
        for (size_t i = 0; i < entries_.size();) {
            if (entries_[i].owner.expired() || entries_[i].owner.lock().get() != entries_[i].owner_ptr) {
                release_entry_locked(entries_[i]);
                entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    void clear_and_release() { clear(); }

    bool remove(const void* owner_ptr, const void* snap_key) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].owner_ptr == owner_ptr && entries_[i].snap_key == snap_key) {
                release_entry_locked(entries_[i]);
                entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
                return true;
            }
        }
        return false;
    }

    bool lookup(const void* owner_ptr, const std::weak_ptr<const void>& owner, const void* snap_key,
                std::vector<uint32_t>& chunks_out, size_t& bytes_out) {
        prune_expired();
        if (!enabled() || owner_ptr == nullptr || owner.expired() || owner.lock().get() != owner_ptr) {
            return false;
        }
        for (auto& e : entries_) {
            if (e.owner_ptr == owner_ptr && e.snap_key == snap_key) {
                if (e.owner.lock().get() != owner_ptr) return false;
                chunks_out = e.chunks;
                bytes_out = e.bytes;
                e.last_use = ++tick_;
                return true;
            }
        }
        return false;
    }

    // Reserve enough free chunks for `bytes` and insert a mirror entry for (owner_ptr, snap_key).
    // Evicts the least-recently-used mirrors first (including any stale entry for the same key).
    // Returns false without changing state when disabled/oversized or the budget cannot fit.
    bool acquire(size_t bytes, const void* owner_ptr, const std::weak_ptr<const void>& owner,
                 const void* snap_key, std::vector<uint32_t>& chunks_out) {
        prune_expired();
        if (!enabled() || bytes == 0 || owner_ptr == nullptr || owner.expired() ||
            owner.lock().get() != owner_ptr) {
            return false;
        }
        if (bytes > max_bytes()) return false;
        const size_t need = (bytes + chunk_bytes_ - 1) / chunk_bytes_;
        if (need == 0 || need > n_chunks_) return false;
        remove(owner_ptr, snap_key);
        while (free_chunks_locked() < need) {
            size_t victim = entries_.size();
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (victim == entries_.size() || entries_[i].last_use < entries_[victim].last_use) victim = i;
            }
            if (victim == entries_.size()) break;
            release_entry_locked(entries_[victim]);
            entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
        }
        if (free_chunks_locked() < need) return false;
        Entry e;
        e.owner_ptr = owner_ptr;
        e.owner = owner;
        e.snap_key = snap_key;
        e.bytes = bytes;
        e.last_use = ++tick_;
        e.chunks.reserve(need);
        for (size_t i = 0; i < n_chunks_ && e.chunks.size() < need; ++i) {
            if (!used_[i]) {
                used_[i] = 1;
                e.chunks.push_back(static_cast<uint32_t>(i));
            }
        }
        chunks_out = e.chunks;
        entries_.push_back(std::move(e));
        return true;
    }

private:
    size_t free_chunks_locked() const {
        size_t free_n = 0;
        for (uint8_t u : used_) free_n += u ? 0 : 1;
        return free_n;
    }
    void release_entry_locked(const Entry& e) {
        for (uint32_t id : e.chunks) {
            if (id < used_.size()) used_[id] = 0;
        }
    }

    size_t n_chunks_ = 0;
    size_t chunk_bytes_ = 0;
    uint64_t tick_ = 0;
    std::vector<uint8_t> used_;
    std::vector<Entry> entries_;
};

} // namespace xe2
