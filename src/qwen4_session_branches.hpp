// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only explicit session/branch layer over the chunked slab snapshot cache.
//
// Stable positive uint64 ids name a session tree: the root branch id is the session id and
// child branch ids share the same global namespace and bounded LRU. Branch entries store only
// lineage metadata (parent id/key, token history, origin, prefill_split, vision image keys,
// geometry/KV tags); snapshot payloads live in Q4SlabSnapshotCache and keep its RAM/disk budget,
// COW dedup, pinned system map and async disk writer lifecycle. No new on-disk format is written:
// Q4SL131K/Q4SLD1/Q4SV1/Q4SVD1 bytes stay unchanged and remain readable by existing loaders.
//
// Opt-in env flags (strict, default off; both require XE_KV_SLAB_SNAPSHOT_CACHE=1):
//   XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES=0/1       default 0
//   XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_MAX_BRANCHES=1..256 default 64 (requires BRANCHES=1)
//
// Semantics:
//   - save_root(snap) creates a session root at pos 0. save_branch(parent, snap) / fork(...)
//     require an exact parent lineage match (tokens strict prefix, origin, prefill_split, vision
//     image keys, geometry/KV tags); save_branch additionally requires parent to be the active
//     branch (restored or just saved), while fork accepts any stored parent id.
//   - restore(id) validates the exact restored parent lineage before returning the snapshot to
//     the caller/device-restore path; mismatch fails closed with no state change. Restoring the
//     branch id itself requires the active branch to be its parent. restore_apply() also clears
//     active lineage if the caller's device/DMA apply callback throws.
//   - drop(id) removes the id binding (idempotent) and clears active lineage when it drops the
//     active node. The content-addressed snapshot stays in Q4SlabSnapshotCache under its LRU.
//   - Persistence is delegated to Q4SlabSnapshotCache::store(..., persist_disk): async writes,
//     delta parent protection and immutable shared_ptr payload lifetime are the existing cache's.
//     drain() waits for the cache writer; destruction drains before the cache is destroyed.

#include "env_num.hpp"
#include "qwen4_slab_snapshot_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

using Q4SessionBranchId = uint64_t;
inline constexpr Q4SessionBranchId kQ4SessionBranchNone = 0;
inline constexpr int kQ4SessionBranchMaxBranchesDefault = 64;
inline constexpr int kQ4SessionBranchMaxBranchesLimit = 256;

struct Q4SessionBranchConfig {
    bool enabled = false;
    int max_branches = kQ4SessionBranchMaxBranchesDefault;
};

struct Q4SessionBranchEnv {
    Q4SessionBranchConfig branches;
};

inline Q4SessionBranchEnv q4_session_branch_env_from_env() {
    Q4SessionBranchEnv out;
    const bool enabled = q4_slab_parse_cache_bool_env(
        "XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES",
        env_str("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES"));
    const bool max_set = env_str("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_MAX_BRANCHES") != nullptr;
    if (!enabled) {
        if (max_set) {
            throw std::runtime_error(
                "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_MAX_BRANCHES requires "
                "XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES=1");
        }
        return out;
    }
    if (!q4_slab_parse_cache_bool_env("XE_KV_SLAB_SNAPSHOT_CACHE",
                                      env_str("XE_KV_SLAB_SNAPSHOT_CACHE"))) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES=1 requires "
            "XE_KV_SLAB_SNAPSHOT_CACHE=1");
    }
    out.branches.enabled = true;
    out.branches.max_branches = static_cast<int>(env_int(
        "XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_MAX_BRANCHES", kQ4SessionBranchMaxBranchesDefault,
        1, kQ4SessionBranchMaxBranchesLimit));
    return out;
}

struct Q4SessionBranchInfo {
    Q4SessionBranchId branch_id = 0;
    Q4SessionBranchId parent_id = 0;
    Q4SessionBranchId session_id = 0;
    int from_pos = 0;
    int to_pos = 0;
    std::string key_hex;
    std::string parent_key_hex;
    std::vector<int32_t> tokens;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    std::vector<Qwen4ImageKey> images;
    slab_snapshot_cache_detail::Q4SlabDiskGeometry geom;
};

struct Q4SessionBranchSaveResult {
    Q4SessionBranchId branch_id = 0;
    Q4SessionBranchId parent_id = 0;
    Q4SessionBranchId session_id = 0;
    int from_pos = 0;
    int to_pos = 0;
    size_t snapshot_bytes = 0;
    std::vector<Q4SessionBranchId> evicted;
};

class Q4SlabSessionBranches {
public:
    explicit Q4SlabSessionBranches(Q4SlabSnapshotCache& cache, Q4SessionBranchConfig cfg = {})
        : cfg_(cfg), cache_(cache) {
        if (!cfg_.enabled) {
            throw std::runtime_error("Fail-closed: session branches constructed disabled");
        }
        if (cfg_.max_branches < 1 || cfg_.max_branches > kQ4SessionBranchMaxBranchesLimit) {
            throw std::runtime_error("Fail-closed: session branches max_branches must be in [1, 256]");
        }
    }

    Q4SlabSessionBranches(const Q4SlabSessionBranches&) = delete;
    Q4SlabSessionBranches& operator=(const Q4SlabSessionBranches&) = delete;

    ~Q4SlabSessionBranches() {
        try {
            cache_.flush_disk();
        } catch (...) {
        }
    }

    const Q4SessionBranchConfig& config() const { return cfg_; }
    Q4SlabSnapshotCache& cache() { return cache_; }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    size_t metadata_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t total = 0;
        for (const auto& kv : entries_) {
            const Entry& e = kv.second;
            total += sizeof(Entry) + e.tokens.size() * sizeof(int32_t) +
                     e.images.size() * sizeof(Qwen4ImageKey) + e.key_hex.size() +
                     e.parent_key_hex.size();
        }
        return total;
    }

    Q4SessionBranchId active_branch_id() const {
        std::lock_guard<std::mutex> lk(mu_);
        return active_id_;
    }

    bool active() const {
        std::lock_guard<std::mutex> lk(mu_);
        return active_id_ != kQ4SessionBranchNone && entries_.find(active_id_) != entries_.end();
    }

    bool contains(Q4SessionBranchId id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return id != kQ4SessionBranchNone && entries_.find(id) != entries_.end();
    }

    bool info(Q4SessionBranchId id, Q4SessionBranchInfo* out) const {
        if (out == nullptr) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        *out = make_info(it->second);
        return true;
    }

    Q4SessionBranchId session_id_of(Q4SessionBranchId id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(id);
        if (it == entries_.end()) {
            throw std::runtime_error("Fail-closed: session branches unknown branch id " +
                                     std::to_string(id));
        }
        return it->second.session_id;
    }

    // Save a new session root snapshot (id 0 = allocate a fresh stable id).
    Q4SessionBranchId save_root(const std::shared_ptr<Q4SlabSnapshot>& snap,
                                Q4SessionBranchId requested_id = kQ4SessionBranchNone,
                                bool persist_disk = true,
                                std::vector<Q4SessionBranchId>* evicted = nullptr) {
        const SnapMeta meta = snapshot_meta(snap);
        std::lock_guard<std::mutex> lk(mu_);
        return save_locked(std::nullopt, snap, meta, requested_id, persist_disk, true, false,
                           evicted).branch_id;
    }

    // Save an edge from the exact active parent branch (arc DS semantics).
    Q4SessionBranchId save_branch(Q4SessionBranchId parent_id,
                                  const std::shared_ptr<Q4SlabSnapshot>& snap,
                                  Q4SessionBranchId requested_id = kQ4SessionBranchNone,
                                  bool persist_disk = true,
                                  std::vector<Q4SessionBranchId>* evicted = nullptr) {
        if (parent_id == kQ4SessionBranchNone) {
            throw std::runtime_error("Fail-closed: session branches save_branch requires a parent id");
        }
        const SnapMeta meta = snapshot_meta(snap);
        std::lock_guard<std::mutex> lk(mu_);
        return save_locked(parent_id, snap, meta, requested_id, persist_disk, true, true,
                           evicted).branch_id;
    }

    // Fork from any stored parent branch (lineage metadata still must match exactly).
    Q4SessionBranchId fork(Q4SessionBranchId parent_id,
                           const std::shared_ptr<Q4SlabSnapshot>& snap,
                           Q4SessionBranchId requested_id = kQ4SessionBranchNone,
                           bool persist_disk = true,
                           std::vector<Q4SessionBranchId>* evicted = nullptr) {
        if (parent_id == kQ4SessionBranchNone) {
            throw std::runtime_error("Fail-closed: session branches fork requires a parent id");
        }
        const SnapMeta meta = snapshot_meta(snap);
        std::lock_guard<std::mutex> lk(mu_);
        return save_locked(parent_id, snap, meta, requested_id, persist_disk, true, false,
                           evicted).branch_id;
    }

    // Manager hook: the snapshot was already stored in the cache. Extend the active branch when
    // its lineage matches exactly, otherwise start a new session root.
    Q4SessionBranchSaveResult record_captured_snapshot(const std::shared_ptr<Q4SlabSnapshot>& snap,
                                                       bool persist_disk = false) {
        const SnapMeta meta = snapshot_meta(snap);
        std::lock_guard<std::mutex> lk(mu_);
        if (active_id_ != kQ4SessionBranchNone) {
            auto it = entries_.find(active_id_);
            if (it != entries_.end()) {
                std::string why;
                if (parent_lineage_ok(it->second, *snap, meta, &why)) {
                    return save_locked(active_id_, snap, meta, kQ4SessionBranchNone, persist_disk,
                                       false, true, nullptr);
                }
            }
        }
        return save_locked(std::nullopt, snap, meta, kQ4SessionBranchNone, persist_disk, false,
                           false, nullptr);
    }

    // Validate exact lineage and return the cached snapshot ready for device restore.
    std::shared_ptr<Q4SlabSnapshot> restore(Q4SessionBranchId id) {
        if (id == kQ4SessionBranchNone) {
            throw std::runtime_error("Fail-closed: session branches unknown branch id 0");
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(id);
        if (it == entries_.end()) {
            throw std::runtime_error("Fail-closed: session branches unknown branch id " +
                                     std::to_string(id));
        }
        Entry& node = it->second;
        validate_entry_internal(node);
        if (node.parent_id != kQ4SessionBranchNone) {
            auto pit = entries_.find(node.parent_id);
            if (pit == entries_.end()) {
                throw std::runtime_error(
                    "Fail-closed: session branches restore lineage mismatch (parent unknown id " +
                    std::to_string(node.parent_id) + ")");
            }
            if (active_id_ == kQ4SessionBranchNone || active_id_ != node.parent_id) {
                throw std::runtime_error(
                    "Fail-closed: session branches restore lineage mismatch (active parent id " +
                    std::to_string(active_id_) + " != expected parent id " +
                    std::to_string(node.parent_id) + ")");
            }
            std::string why;
            if (!parent_lineage_ok(pit->second, node, &why)) {
                throw std::runtime_error(
                    "Fail-closed: session branches restore lineage mismatch (" + why + ")");
            }
        }
        auto snap = cache_.find_by_key(node.key_hex);
        if (!snap) {
            throw std::runtime_error(
                "Fail-closed: session branches restore snapshot missing from cache (evicted) key=" +
                node.key_hex);
        }
        const SnapMeta meta = snapshot_meta(snap);
        validate_entry_snapshot(node, *snap, meta);
        node.last_used = ++tick_;
        active_id_ = node.id;
        return snap;
    }

    template <typename Fn>
    auto restore_apply(Q4SessionBranchId id, Fn&& apply) {
        auto snap = restore(id);
        try {
            return apply(snap);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            if (active_id_ == id) active_id_ = kQ4SessionBranchNone;
            throw;
        }
    }

    // Manager restore hook: validate/update lineage for a snapshot coming from the cache. If the
    // key is not in the branch table (for example after restart from disk), adopt it as a root.
    Q4SessionBranchId observe_restore(const std::shared_ptr<Q4SlabSnapshot>& snap) {
        const SnapMeta meta = snapshot_meta(snap);
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Q4SessionBranchId> candidates;
        for (const auto& kv : entries_) {
            if (kv.second.key_hex == meta.key_hex) candidates.push_back(kv.first);
        }
        if (candidates.empty()) {
            return save_locked(std::nullopt, snap, meta, kQ4SessionBranchNone, false, false,
                               false, nullptr).branch_id;
        }
        std::sort(candidates.begin(), candidates.end(), std::greater<Q4SessionBranchId>());
        for (Q4SessionBranchId cid : candidates) {
            validate_entry_snapshot(entries_.at(cid), *snap, meta);
        }
        Q4SessionBranchId chosen = kQ4SessionBranchNone;
        for (Q4SessionBranchId cid : candidates) {
            const Entry& n = entries_.at(cid);
            if (n.id == active_id_) {
                chosen = cid;
                break;
            }
            if (n.parent_id != kQ4SessionBranchNone && active_id_ != kQ4SessionBranchNone &&
                n.parent_id == active_id_) {
                auto pit = entries_.find(active_id_);
                std::string why;
                if (pit != entries_.end() && parent_lineage_ok(pit->second, n, &why)) {
                    chosen = cid;
                    break;
                }
            }
        }
        if (chosen == kQ4SessionBranchNone) {
            for (Q4SessionBranchId cid : candidates) {
                if (entries_.at(cid).parent_id == kQ4SessionBranchNone) {
                    chosen = cid;
                    break;
                }
            }
        }
        if (chosen == kQ4SessionBranchNone) {
            throw std::runtime_error(
                "Fail-closed: session branches restore lineage mismatch (no active parent chain "
                "for cached snapshot " + meta.key_hex + ")");
        }
        Entry& node = entries_.at(chosen);
        node.last_used = ++tick_;
        active_id_ = chosen;
        return chosen;
    }

    bool drop(Q4SessionBranchId id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        entries_.erase(it);
        if (active_id_ == id) active_id_ = kQ4SessionBranchNone;
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        active_id_ = kQ4SessionBranchNone;
    }

    // Wait for the existing snapshot-cache async disk writer to drain pending/active writes.
    void drain() { cache_.flush_disk(); }

private:
    struct SnapMeta {
        std::string key_hex;
        slab_snapshot_cache_detail::Q4SlabDiskGeometry geom;
    };

    struct Entry {
        Q4SessionBranchId id = 0;
        Q4SessionBranchId parent_id = kQ4SessionBranchNone;
        Q4SessionBranchId session_id = 0;
        int from_pos = 0;
        int to_pos = 0;
        std::string key_hex;
        std::string parent_key_hex;
        std::vector<int32_t> tokens;
        std::vector<Qwen4ImageKey> images;
        Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
        int prefill_split = 0;
        bool pinned_base = false;
        slab_snapshot_cache_detail::Q4SlabDiskGeometry geom;
        uint64_t last_used = 0;
    };

    static SnapMeta snapshot_meta(const std::shared_ptr<Q4SlabSnapshot>& snap) {
        if (!snap) throw std::runtime_error("Fail-closed: session branches null snapshot");
        q4_slab_snapshot_cache_validate(*snap);
        SnapMeta meta;
        meta.key_hex = slab_snapshot_cache_detail::snapshot_cache_key_hex_for_snapshot(*snap);
        meta.geom = slab_snapshot_cache_detail::geom_from_snapshot(*snap);
        return meta;
    }

    static std::string key_for_entry(const Entry& e) {
        if (!e.images.empty()) {
            return q4_slab_snapshot_cache_key_hex_for_origin_vision(e.tokens, e.images, e.origin);
        }
        return q4_slab_snapshot_cache_key_hex_for_origin(e.tokens, e.origin);
    }

    static void validate_entry_internal(const Entry& e) {
        if (e.id == kQ4SessionBranchNone || e.tokens.empty() ||
            e.to_pos != static_cast<int>(e.tokens.size()) || e.from_pos < 0 ||
            e.from_pos > e.to_pos) {
            throw std::runtime_error("Fail-closed: session branches corrupt entry metadata");
        }
        if (key_for_entry(e) != e.key_hex) {
            throw std::runtime_error(
                "Fail-closed: session branches snapshot metadata mismatch (stored key)");
        }
    }

    static void validate_entry_snapshot(const Entry& e, const Q4SlabSnapshot& snap,
                                        const SnapMeta& meta) {
        const auto fail = [](const char* why) {
            throw std::runtime_error(
                std::string("Fail-closed: session branches snapshot metadata mismatch (") + why + ")");
        };
        if (meta.key_hex != e.key_hex) fail("key");
        if (snap.tokens != e.tokens) fail("token history");
        if (snap.origin != e.origin) fail("origin");
        if (snap.prefill_split != e.prefill_split) fail("prefill_split");
        if (snap.pinned_base != e.pinned_base) fail("pinned_base");
        if (!slab_snapshot_cache_detail::snapshot_images_equal(snap.images, e.images)) {
            fail("vision image keys");
        }
        if (!(meta.geom == e.geom)) fail("geometry/KV tags");
    }

    static bool parent_lineage_ok(const Entry& parent, const Q4SlabSnapshot& child,
                                  const SnapMeta& child_meta, std::string* why) {
        const auto fail = [&](const char* what) {
            if (why != nullptr) *why = what;
            return false;
        };
        if (!(parent.geom == child_meta.geom)) return fail("geometry/KV tags");
        if (parent.origin != child.origin) return fail("origin");
        if (parent.prefill_split != child.prefill_split) return fail("prefill_split");
        if (!slab_snapshot_cache_detail::snapshot_images_equal(parent.images, child.images)) {
            return fail("vision image keys");
        }
        if (parent.to_pos <= 0 || static_cast<int>(child.tokens.size()) <= parent.to_pos) {
            return fail("position");
        }
        if (!slab_snapshot_cache_detail::tokens_strict_prefix(parent.tokens, child.tokens)) {
            return fail("token history prefix");
        }
        if (key_for_entry(parent) != parent.key_hex) return fail("parent key");
        return true;
    }

    static bool parent_lineage_ok(const Entry& parent, const Entry& child, std::string* why) {
        const auto fail = [&](const char* what) {
            if (why != nullptr) *why = what;
            return false;
        };
        if (!(parent.geom == child.geom)) return fail("geometry/KV tags");
        if (parent.origin != child.origin) return fail("origin");
        if (parent.prefill_split != child.prefill_split) return fail("prefill_split");
        if (!slab_snapshot_cache_detail::snapshot_images_equal(parent.images, child.images)) {
            return fail("vision image keys");
        }
        if (parent.to_pos != child.from_pos || parent.to_pos <= 0 ||
            child.to_pos <= parent.to_pos) {
            return fail("position");
        }
        if (child.parent_key_hex != parent.key_hex) return fail("parent key");
        if (!slab_snapshot_cache_detail::tokens_strict_prefix(parent.tokens, child.tokens)) {
            return fail("token history prefix");
        }
        if (key_for_entry(parent) != parent.key_hex) return fail("parent key");
        return true;
    }

    static Q4SessionBranchInfo make_info(const Entry& e) {
        Q4SessionBranchInfo out;
        out.branch_id = e.id;
        out.parent_id = e.parent_id;
        out.session_id = e.session_id;
        out.from_pos = e.from_pos;
        out.to_pos = e.to_pos;
        out.key_hex = e.key_hex;
        out.parent_key_hex = e.parent_key_hex;
        out.tokens = e.tokens;
        out.origin = e.origin;
        out.prefill_split = e.prefill_split;
        out.pinned_base = e.pinned_base;
        out.images = e.images;
        out.geom = e.geom;
        return out;
    }

    Q4SessionBranchSaveResult save_locked(
            std::optional<Q4SessionBranchId> parent_id, const std::shared_ptr<Q4SlabSnapshot>& snap,
            const SnapMeta& meta, Q4SessionBranchId requested_id, bool persist_disk,
            bool store_cache, bool require_active,
            std::vector<Q4SessionBranchId>* evicted) {
        Entry parent_entry;
        bool has_parent = false;
        if (parent_id.has_value()) {
            if (*parent_id == kQ4SessionBranchNone) {
                throw std::runtime_error("Fail-closed: session branches invalid parent id 0");
            }
            auto pit = entries_.find(*parent_id);
            if (pit == entries_.end()) {
                throw std::runtime_error("Fail-closed: session branches unknown parent id " +
                                         std::to_string(*parent_id));
            }
            parent_entry = pit->second;
            has_parent = true;
            if (require_active && (active_id_ == kQ4SessionBranchNone || active_id_ != *parent_id)) {
                throw std::runtime_error(
                    "Fail-closed: session branches save parent lineage mismatch (active id " +
                    std::to_string(active_id_) + " != parent id " + std::to_string(*parent_id) + ")");
            }
            std::string why;
            if (!parent_lineage_ok(parent_entry, *snap, meta, &why)) {
                throw std::runtime_error(
                    "Fail-closed: session branches save parent lineage mismatch (" + why + ")");
            }
        }

        Q4SessionBranchId id = requested_id;
        if (id == kQ4SessionBranchNone) {
            id = next_id_;
            if (id == kQ4SessionBranchNone) id = 1;
            while (entries_.find(id) != entries_.end()) {
                if (id == std::numeric_limits<Q4SessionBranchId>::max()) {
                    throw std::runtime_error("Fail-closed: session branches id space exhausted");
                }
                ++id;
            }
            if (id == std::numeric_limits<Q4SessionBranchId>::max()) {
                next_id_ = id;
            } else {
                next_id_ = id + 1;
            }
        } else if (id >= next_id_) {
            next_id_ = (id == std::numeric_limits<Q4SessionBranchId>::max()) ? id : id + 1;
        }
        if (has_parent && id == *parent_id) {
            throw std::runtime_error(
                "Fail-closed: session branches id conflict (child id equals parent id)");
        }
        if (!snap->images.empty() && !cache_.config().vision_cache) {
            throw std::runtime_error(
                "Fail-closed: session branches vision snapshot requires the slab vision snapshot cache");
        }
        if (store_cache) {
            const bool ok = snap->images.empty() ? cache_.store(snap, persist_disk)
                                                 : cache_.store_vision(snap, persist_disk);
            if (!ok) {
                throw std::runtime_error(
                    "Fail-closed: session branches cache store rejected snapshot (budget)");
            }
        }

        Entry e;
        e.id = id;
        e.parent_id = has_parent ? *parent_id : kQ4SessionBranchNone;
        e.session_id = has_parent ? parent_entry.session_id : id;
        e.from_pos = has_parent ? parent_entry.to_pos : 0;
        e.to_pos = static_cast<int>(snap->tokens.size());
        e.key_hex = meta.key_hex;
        e.parent_key_hex = has_parent ? parent_entry.key_hex : std::string();
        e.tokens = snap->tokens;
        e.images = snap->images;
        e.origin = snap->origin;
        e.prefill_split = snap->prefill_split;
        e.pinned_base = snap->pinned_base;
        e.geom = meta.geom;
        e.last_used = ++tick_;
        entries_[id] = std::move(e);
        while (static_cast<int>(entries_.size()) > cfg_.max_branches) {
            auto victim = entries_.end();
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it->first == id) continue;
                if (victim == entries_.end() ||
                    it->second.last_used < victim->second.last_used ||
                    (it->second.last_used == victim->second.last_used &&
                     it->first < victim->first)) {
                    victim = it;
                }
            }
            if (victim == entries_.end()) break;
            const Q4SessionBranchId vid = victim->first;
            entries_.erase(victim);
            if (active_id_ == vid) active_id_ = kQ4SessionBranchNone;
            if (evicted != nullptr) evicted->push_back(vid);
        }
        active_id_ = id;

        Q4SessionBranchSaveResult res;
        const Entry& stored = entries_.at(id);
        res.branch_id = stored.id;
        res.parent_id = stored.parent_id;
        res.session_id = stored.session_id;
        res.from_pos = stored.from_pos;
        res.to_pos = stored.to_pos;
        res.snapshot_bytes = q4_slab_snapshot_cache_entry_bytes(*snap);
        if (evicted != nullptr) res.evicted = *evicted;
        return res;
    }

    Q4SessionBranchConfig cfg_;
    Q4SlabSnapshotCache& cache_;
    mutable std::mutex mu_;
    std::unordered_map<Q4SessionBranchId, Entry> entries_;
    Q4SessionBranchId active_id_ = kQ4SessionBranchNone;
    Q4SessionBranchId next_id_ = 1;
    uint64_t tick_ = 0;
};

} // namespace xe2
