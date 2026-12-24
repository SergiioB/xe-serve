// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only cache helpers recognizing an unchanged same-key disk entry before replacing it.
// Included by qwen4_slab_snapshot_cache.hpp after its geometry/key helpers; templated on the
// cache's private job/entry structs so the cache header stays within its modularity budget.

#include "qwen4_slab_snapshot_identity.hpp"

namespace xe2 {
namespace slab_snapshot_cache_detail {

template <typename Job>
inline Q4SlabPayloadIdentity job_payload_identity(const Job& job) {
    if (!job.snap) throw std::runtime_error("Fail-closed: slab snapshot cache identity null snapshot");
    if (job.layout == DiskLayout::Full) {
        return q4_slab_snapshot_payload_identity(*job.snap);
    }
    if (job.layout == DiskLayout::Vision) {
        return q4_slab_snapshot_vision_payload_identity(*job.snap);
    }
    if (job.parent_info.shared_full_blocks == 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta identity missing shared blocks");
    }
    if (job.layout == DiskLayout::Delta) {
        return q4_slab_snapshot_delta_payload_identity(*job.snap,
                                                       job.parent_info.shared_full_blocks);
    }
    if (job.layout == DiskLayout::VisionDelta) {
        return q4_slab_snapshot_vision_delta_payload_identity(
            *job.snap, job.parent_info.shared_full_blocks);
    }
    throw std::runtime_error("Fail-closed: slab snapshot cache identity unknown layout");
}

// True when the committed catalog entry for job.key_hex has the same layout, metadata and delta
// parent link as the planned write, so only the serialized payload identity remains to compare.
template <typename DiskMap, typename Job>
inline bool disk_entry_matches_job(const DiskMap& disk, const Job& job) {
    if (!job.snap || job.key_hex.empty()) return false;
    auto it = disk.find(job.key_hex);
    if (it == disk.end()) return false;
    const auto& e = it->second;
    if (e.layout != job.layout || e.filename != job.filename || e.payload_bytes == 0) return false;
    const Q4SlabSnapshot& s = *job.snap;
    if (e.origin != s.origin || e.prefill_split != s.prefill_split ||
        e.pinned_base != s.pinned_base || e.tokens != s.tokens ||
        !snapshot_images_equal(e.images, s.images) ||
        !(e.geom == geom_from_snapshot(s)) ||
        e.file_bytes != static_cast<uint64_t>(job.file_bytes)) {
        return false;
    }
    if (job.layout == DiskLayout::Delta || job.layout == DiskLayout::VisionDelta) {
        const Q4SlabDeltaParentInfo& pi = job.parent_info;
        if (job.parent_key.empty() || e.parent_key != job.parent_key ||
            e.parent_token_count != pi.parent_token_count ||
            e.parent_origin != pi.parent_origin ||
            e.parent_prefill_split != pi.parent_prefill_split ||
            e.parent_pinned_base != pi.parent_pinned_base ||
            e.shared_full_blocks != pi.shared_full_blocks ||
            e.chain_depth != pi.chain_depth || e.chain_depth == 0) {
            return false;
        }
        auto pit = disk.find(job.parent_key);
        if (pit == disk.end() || pit->second.id != job.parent_id) return false;
        const auto& p = pit->second;
        const uint32_t parent_blocks =
            static_cast<uint32_t>(p.tokens.size() / Q4CowBuf::kBlockTokens);
        if (job.layout == DiskLayout::VisionDelta) {
            if (!disk_layout_is_vision(p.layout) || p.images.empty() ||
                !snapshot_images_equal(p.images, s.images) ||
                p.pinned_base || pi.parent_pinned_base ||
                p.tokens.size() != pi.parent_token_count ||
                p.origin != pi.parent_origin ||
                p.prefill_split != pi.parent_prefill_split ||
                p.origin != s.origin || p.prefill_split != s.prefill_split ||
                p.chain_depth + 1 != pi.chain_depth || pi.shared_full_blocks == 0 ||
                pi.shared_full_blocks !=
                    std::min(parent_blocks,
                             static_cast<uint32_t>(s.tokens.size() / Q4CowBuf::kBlockTokens)) ||
                !(p.geom == geom_from_snapshot(s))) {
                return false;
            }
            const Sha256Digest d = q4_slab_snapshot_cache_key_for_origin_vision(
                p.tokens, p.images, p.origin);
            if (!(d == pi.parent_key) || sha256_hex(d) != job.parent_key) return false;
        } else {
            if (disk_layout_is_vision(p.layout) || !p.images.empty() ||
                p.tokens.size() != pi.parent_token_count ||
                p.origin != pi.parent_origin ||
                p.prefill_split != pi.parent_prefill_split ||
                p.pinned_base != pi.parent_pinned_base ||
                p.chain_depth + 1 != pi.chain_depth || pi.shared_full_blocks == 0 ||
                pi.shared_full_blocks != parent_blocks ||
                !(p.geom == geom_from_snapshot(s))) {
                return false;
            }
            const Sha256Digest d = q4_slab_snapshot_cache_key_for_origin(
                p.tokens.data(), static_cast<int>(p.tokens.size()), p.origin);
            if (!(d == pi.parent_key) || sha256_hex(d) != job.parent_key) return false;
        }
    }
    return true;
}

template <typename DiskMap, typename Job>
inline bool unchanged_disk_entry_matches(const DiskMap& disk, const Job& job) {
    if (!disk_entry_matches_job(disk, job)) return false;
    auto it = disk.find(job.key_hex);
    if (it == disk.end()) return false;
    const auto& e = it->second;
    return job.payload_identity.bytes != 0 &&
           e.payload_bytes == job.payload_identity.bytes &&
           e.payload_crc == job.payload_identity.crc;
}

template <typename DiskMap, typename Job>
inline void record_unchanged_skip(DiskMap& disk, Job& job, uint64_t& tick, uint64_t& skips) {
    auto it = disk.find(job.key_hex);
    if (it != disk.end()) it->second.last_used = ++tick;
    ++skips;
    std::fprintf(stderr,
                 "[kv-slab] snapshot cache disk write skipped key=%s layout=%s reason=unchanged "
                 "payload_bytes=%llu\n",
                 job.key_hex.c_str(), disk_layout_name(job.layout),
                 (unsigned long long)job.payload_identity.bytes);
}

template <typename DiskMap, typename Job>
inline bool try_skip_unchanged(DiskMap& disk, Job& job, uint64_t& tick, uint64_t& skips) {
    if (!disk_entry_matches_job(disk, job)) return false;
    job.payload_identity = job_payload_identity(job);
    if (!unchanged_disk_entry_matches(disk, job)) return false;
    record_unchanged_skip(disk, job, tick, skips);
    return true;
}

} // namespace slab_snapshot_cache_detail
} // namespace xe2
