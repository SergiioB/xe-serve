// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-side bookkeeping for the decode-only cold-KV slab prototype
// (XE_KV_SLAB_TOKENS). No Level-Zero dependency: shared by the engine and the
// CPU cache/LRU test.
//
// Each QSA layer owns a slab of `slots` packed blocks ([slot][2080*Hkv B]) and
// a pinned cold store of `num_groups` packed blocks indexed by compression
// group id. `Q4SlabBlockCache` tracks group -> slot mapping, a per-layer LRU,
// free slots, dirty slots and tail-slot bookkeeping, and emits the ordered list
// of block copy operations the engine executes on the copy engine (BCS).

#include "qwen4_slab_layout.hpp"

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// XE_KV_SLAB_TOKENS: unset / "" / "0" / "off" => 0 (flag disabled). Otherwise a
// strict decimal token count. Validation against the model/context is done by
// q4_slab_validate_config() below.
inline int q4_slab_parse_tokens_env(const char* raw) {
    if (raw == nullptr) return 0;
    if (raw[0] == '\0' || std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0) return 0;
    for (const char* p = raw; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::runtime_error("Fail-closed: XE_KV_SLAB_TOKENS must be a non-negative integer token count (got '" +
                                     std::string(raw) + "')");
        }
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' || v <= 0 || v > INT_MAX) {
        throw std::runtime_error("Fail-closed: XE_KV_SLAB_TOKENS out of range (got '" + std::string(raw) + "')");
    }
    return static_cast<int>(v);
}

// Prototype guards. The sparse stage1 slab kernel receives 512 selected full
// groups plus a tail block slot in one launch; all of them must be resident
// simultaneously, so the slab needs at least 513 blocks (2052 tokens) even
// though the block layout is valid from 4 tokens. Two modes are supported:
//   - short context: max_seq <= 8192, full linear KV + slab coexist in VRAM;
//   - controlled long-context snapshot handoff: max_seq in {131072, 262144}
//     (131K/200K prototypes) and slab tokens=32768 exactly (no linear device
//     KV; prefill in baseline engine, capture/load snapshot and decode).
// Every other pair fails closed. Returns an empty string when acceptable.
inline std::string q4_slab_validate_config(int tokens, int max_seq) {
    if (tokens <= 0) return {};
    if (tokens % kQ4SlabBlockTokens != 0) {
        return "slab tokens must be a multiple of " + std::to_string(kQ4SlabBlockTokens) +
               " (got " + std::to_string(tokens) + ")";
    }
    const int min_blocks = kQ4SlabSelGroups + 1;
    if (tokens / kQ4SlabBlockTokens < min_blocks) {
        return "slab tokens must be >= " + std::to_string(min_blocks * kQ4SlabBlockTokens) +
               " (513 blocks: 512 selected groups + tail slot) so one sparse decode step fits; got " +
               std::to_string(tokens) + " tokens (" + std::to_string(tokens / kQ4SlabBlockTokens) + " blocks)";
    }
    if (max_seq > 8192) {
        if ((max_seq != 131072 && max_seq != 262144) || tokens != 32768) {
            return "long-context snapshot-handoff prototype guard requires max_seq=131072 or 262144 and "
                   "XE_KV_SLAB_TOKENS=32768 (got max_seq=" + std::to_string(max_seq) + ", tokens=" +
                   std::to_string(tokens) + "); short-context mode is max_seq <= 8192";
        }
        return {};
    }
    if (tokens > max_seq) {
        return "slab tokens (" + std::to_string(tokens) + ") must be <= max_seq (" + std::to_string(max_seq) + ")";
    }
    return {};
}

struct Q4SlabStats {
    uint64_t activations = 0;
    uint64_t decode_tokens = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t tail_hits = 0;
    uint64_t tail_misses = 0;
    uint64_t evictions = 0;
    uint64_t flushes = 0;
    uint64_t fetches = 0;
    uint64_t hot_loaded = 0;
    uint64_t tail_writes = 0;
    uint64_t pack_blocks = 0;
    uint64_t export_blocks = 0;
    uint64_t fetch_exact_checks = 0;
    uint64_t fetch_exact_failures = 0;

    std::string summary() const {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "tokens=%llu hits=%llu misses=%llu tail_hits=%llu tail_misses=%llu "
                      "evictions=%llu flushes=%llu fetches=%llu tail_writes=%llu "
                      "pack_blocks=%llu export_blocks=%llu exact=%llu/%llu",
                      (unsigned long long)decode_tokens, (unsigned long long)hits, (unsigned long long)misses,
                      (unsigned long long)tail_hits, (unsigned long long)tail_misses,
                      (unsigned long long)evictions, (unsigned long long)flushes, (unsigned long long)fetches,
                      (unsigned long long)tail_writes, (unsigned long long)pack_blocks,
                      (unsigned long long)export_blocks, (unsigned long long)fetch_exact_checks,
                      (unsigned long long)fetch_exact_failures);
        return std::string(buf);
    }
};

// One copy-engine operation: when flush is true copy the device block at
// (layer, slot) to cold host block `group`; otherwise copy cold block `group`
// into device slot `slot`. Ops are emitted in execution order (a dirty-victim
// flush always precedes the fetch that overwrites the same slot).
struct Q4SlabCopyOp {
    int slot = -1;
    int group = -1;
    bool flush = false;
};

struct Q4SlabLayerState {
    std::vector<int32_t> group_slot;  // [num_groups] -> slot, -1 = not resident
    std::vector<int32_t> slot_group;  // [num_slots] -> group, -1 = free
    std::vector<uint8_t> dirty;       // [num_slots] 1 = device slot is newer than cold store
    // Intrusive doubly-linked LRU over slot indices (head = MRU, tail = LRU); no node allocations in the hot path.
    std::vector<int32_t> lru_prev;    // [num_slots] toward MRU (more recent), -1 = head
    std::vector<int32_t> lru_next;    // [num_slots] toward LRU (older), -1 = tail
    std::vector<uint8_t> in_lru;
    std::vector<uint8_t> pinned;      // 1 = batch tail slot protected from eviction until layer end
    std::vector<uint8_t> temp_pinned; // opt-in batch prefetch: slots read by the in-flight attention tile
    int lru_head = -1;
    int lru_tail = -1;
    std::vector<int32_t> free_slots;
    int tail_slot = -1;
    int tail_group = -1;
    // Optional batch-suffix future-aware (Belady) eviction buckets: higher bucket = farther
    // next tile use; the last bucket is "never used again". Only resident, unprotected slots
    // are linked; unlinked slots fall back to LRU.
    bool priority_mode = false;
    int priority_buckets = 0;
    std::vector<int32_t> bucket_prev;
    std::vector<int32_t> bucket_next;
    std::vector<int32_t> slot_bucket;
    std::vector<int32_t> bucket_head;
    std::vector<int32_t> bucket_tail;
    std::vector<int32_t> group_bucket;
};

class Q4SlabBlockCache {
public:
    void init(int num_layers, int num_slots, int num_groups) {
        if (num_layers <= 0 || num_slots <= 0 || num_groups <= 0)
            throw std::invalid_argument("Q4SlabBlockCache::init: dimensions must be positive");
        num_layers_ = num_layers;
        num_slots_ = num_slots;
        num_groups_ = num_groups;
        layers_.resize((size_t)num_layers);
        for (int l = 0; l < num_layers; ++l) {
            auto& st = layers_[(size_t)l];
            st.group_slot.assign((size_t)num_groups, -1);
            st.slot_group.assign((size_t)num_slots, -1);
            st.dirty.assign((size_t)num_slots, 0);
            st.lru_prev.assign((size_t)num_slots, -1);
            st.lru_next.assign((size_t)num_slots, -1);
            st.in_lru.assign((size_t)num_slots, 0);
            st.pinned.assign((size_t)num_slots, 0);
            st.temp_pinned.assign((size_t)num_slots, 0);
            st.lru_head = -1;
            st.lru_tail = -1;
            st.free_slots.clear();
            st.free_slots.reserve((size_t)num_slots);
            for (int s = num_slots - 1; s >= 0; --s) st.free_slots.push_back(s);
            st.tail_slot = -1;
            st.tail_group = -1;
            st.priority_mode = false;
            st.priority_buckets = 0;
        }
    }

    void reset_layer(int layer) {
        check_layer(layer);
        auto& st = layers_[(size_t)layer];
        std::fill(st.group_slot.begin(), st.group_slot.end(), -1);
        std::fill(st.slot_group.begin(), st.slot_group.end(), -1);
        std::fill(st.dirty.begin(), st.dirty.end(), 0);
        std::fill(st.lru_prev.begin(), st.lru_prev.end(), -1);
        std::fill(st.lru_next.begin(), st.lru_next.end(), -1);
        std::fill(st.in_lru.begin(), st.in_lru.end(), 0);
        std::fill(st.pinned.begin(), st.pinned.end(), 0);
        if (st.temp_pinned.size() != (size_t)num_slots_) st.temp_pinned.assign((size_t)num_slots_, 0);
        else std::fill(st.temp_pinned.begin(), st.temp_pinned.end(), 0);
        st.lru_head = -1;
        st.lru_tail = -1;
        st.free_slots.clear();
        st.free_slots.reserve((size_t)num_slots_);
        for (int s = num_slots_ - 1; s >= 0; --s) st.free_slots.push_back(s);
        st.tail_slot = -1;
        st.tail_group = -1;
        st.priority_mode = false;
        st.priority_buckets = 0;
        st.bucket_prev.clear();
        st.bucket_next.clear();
        st.slot_bucket.clear();
        st.bucket_head.clear();
        st.bucket_tail.clear();
        st.group_bucket.clear();
    }

    void reset_all() {
        for (int l = 0; l < num_layers_; ++l) reset_layer(l);
    }

    int num_slots() const { return num_slots_; }
    int num_groups() const { return num_groups_; }
    int num_layers() const { return num_layers_; }

    int slot_for_group(int layer, int group) const {
        check_layer(layer);
        check_group(group);
        return layers_[(size_t)layer].group_slot[(size_t)group];
    }

    int group_for_slot(int layer, int slot) const {
        check_layer(layer);
        check_slot(slot);
        return layers_[(size_t)layer].slot_group[(size_t)slot];
    }

    bool is_dirty(int layer, int slot) const {
        check_layer(layer);
        check_slot(slot);
        return layers_[(size_t)layer].dirty[(size_t)slot] != 0;
    }

    int tail_slot(int layer) const {
        check_layer(layer);
        return layers_[(size_t)layer].tail_slot;
    }

    int tail_group(int layer) const {
        check_layer(layer);
        return layers_[(size_t)layer].tail_group;
    }

    int pinned_count(int layer) const {
        check_layer(layer);
        int n = 0;
        for (uint8_t p : layers_[(size_t)layer].pinned) n += (p != 0);
        return n;
    }

    // Prepare every slab block touched by a contiguous batch [pos0, pos0+n_tokens) for one layer.
    // The first block may contain already-written tokens before pos0: reuse it if resident,
    // otherwise fetch it from the cold store. Every subsequent group starts at a 4-token boundary
    // inside the batch and must be fresh (fail closed if already mapped). All touched slots are
    // pinned until release_batch_pins() so per-row selected-group fetches cannot evict them.
    void prepare_batch_tail(int layer, int pos0, int n_tokens, std::vector<int>& row_slots,
                            std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        check_layer(layer);
        if (pos0 < 0 || n_tokens <= 0) {
            throw std::invalid_argument("Q4SlabBlockCache::prepare_batch_tail: invalid token range");
        }
        const int g0 = pos0 / kQ4SlabBlockTokens;
        const int g1 = (pos0 + n_tokens - 1) / kQ4SlabBlockTokens;
        if (g0 < 0 || g1 >= num_groups_) {
            throw std::out_of_range("Q4SlabBlockCache::prepare_batch_tail: group out of bounds");
        }
        auto& st = layers_[(size_t)layer];
        if (pinned_count(layer) != 0) {
            throw std::logic_error("Q4SlabBlockCache::prepare_batch_tail: batch tail already pinned");
        }
        std::fill(st.temp_pinned.begin(), st.temp_pinned.end(), 0);
        const int ng = g1 - g0 + 1;
        std::vector<int> group_slot_range((size_t)ng, -1);
        for (int g = g0; g <= g1; ++g) {
            const bool partial_existing = (g == g0) && ((pos0 & (kQ4SlabBlockTokens - 1)) != 0);
            int slot = st.group_slot[(size_t)g];
            if (partial_existing) {
                if (slot >= 0) {
                    ++stats.tail_hits;
                } else {
                    ++stats.tail_misses;
                    slot = alloc_slot(layer, -1, ops, stats);
                    st.group_slot[(size_t)g] = slot;
                    st.slot_group[(size_t)slot] = g;
                    st.dirty[(size_t)slot] = 0;
                    ops.push_back({slot, g, false});
                    ++stats.fetches;
                }
            } else {
                if (slot >= 0) {
                    throw std::runtime_error("Fail-closed: KV slab batch fresh group " + std::to_string(g) +
                                             " is already mapped at slot " + std::to_string(slot));
                }
                slot = alloc_slot(layer, -1, ops, stats);
                st.group_slot[(size_t)g] = slot;
                st.slot_group[(size_t)slot] = g;
                st.dirty[(size_t)slot] = 0;
            }
            if (slot < 0 || st.pinned[(size_t)slot]) {
                throw std::logic_error("Q4SlabBlockCache::prepare_batch_tail: pin state mismatch");
            }
            st.pinned[(size_t)slot] = 1;
            group_slot_range[(size_t)(g - g0)] = slot;
            touch(layer, slot);
        }
        st.tail_slot = group_slot_range.back();
        st.tail_group = g1;
        row_slots.resize((size_t)n_tokens);
        for (int m = 0; m < n_tokens; ++m) {
            const int g = (pos0 + m) / kQ4SlabBlockTokens;
            row_slots[(size_t)m] = group_slot_range[(size_t)(g - g0)];
        }
    }

    // Mark every token row written by the batch store kernel dirty on its group slot.
    void mark_batch_written(int layer, const std::vector<int>& row_slots, Q4SlabStats& stats) {
        check_layer(layer);
        if (row_slots.empty()) {
            throw std::invalid_argument("Q4SlabBlockCache::mark_batch_written: empty row slots");
        }
        auto& st = layers_[(size_t)layer];
        for (int slot : row_slots) {
            check_slot(slot);
            if (st.slot_group[(size_t)slot] < 0) {
                throw std::logic_error("Q4SlabBlockCache::mark_batch_written: slot is free");
            }
            st.dirty[(size_t)slot] = 1;
            ++stats.tail_writes;
        }
        const int last = row_slots.back();
        st.tail_slot = last;
        st.tail_group = st.slot_group[(size_t)last];
    }

    // Release the batch tail pins after the layer's slab attention has read them.
    void release_batch_pins(int layer, const std::vector<int>& row_slots) {
        check_layer(layer);
        auto& st = layers_[(size_t)layer];
        for (int slot : row_slots) {
            check_slot(slot);
            st.pinned[(size_t)slot] = 0;
            if (st.priority_mode) bucket_link_if_evictable(st, slot);
        }
    }

    // Future-aware batch-suffix eviction: bucket b holds resident evictable slots whose group
    // next appears in tile b (bucket_count-1 = never again). alloc_slot evicts from the highest
    // non-empty bucket. Slots stay on the regular LRU lists as well for fallback + hit tracking.
    void begin_priority_eviction(int layer, int bucket_count, const std::vector<int32_t>& group_buckets) {
        check_layer(layer);
        if (bucket_count < 1 || (int)group_buckets.size() != num_groups_)
            throw std::invalid_argument("Q4SlabBlockCache::begin_priority_eviction: bad arguments");
        auto& st = layers_[(size_t)layer];
        if (st.priority_mode) end_priority_eviction(layer);
        st.priority_buckets = bucket_count;
        st.bucket_prev.assign((size_t)num_slots_, -1);
        st.bucket_next.assign((size_t)num_slots_, -1);
        st.slot_bucket.assign((size_t)num_slots_, -1);
        st.bucket_head.assign((size_t)bucket_count, -1);
        st.bucket_tail.assign((size_t)bucket_count, -1);
        st.group_bucket = group_buckets;
        st.priority_mode = true;
        for (int slot = 0; slot < num_slots_; ++slot) bucket_link_if_evictable(st, slot);
    }

    void end_priority_eviction(int layer) {
        check_layer(layer);
        auto& st = layers_[(size_t)layer];
        st.priority_mode = false;
        st.priority_buckets = 0;
        st.bucket_prev.clear();
        st.bucket_next.clear();
        st.slot_bucket.clear();
        st.bucket_head.clear();
        st.bucket_tail.clear();
        st.group_bucket.clear();
    }

    void update_group_bucket(int layer, int group, int bucket) {
        check_layer(layer);
        check_group(group);
        auto& st = layers_[(size_t)layer];
        if (!st.priority_mode) return;
        if (bucket < 0 || bucket >= st.priority_buckets)
            throw std::out_of_range("Q4SlabBlockCache::update_group_bucket: bucket out of range");
        if (st.group_bucket[(size_t)group] == bucket) return;
        st.group_bucket[(size_t)group] = bucket;
        const int slot = st.group_slot[(size_t)group];
        if (slot >= 0 && st.slot_bucket[(size_t)slot] >= 0) {
            bucket_unlink(st, slot);
            bucket_link_if_evictable(st, slot);
        }
    }

    // Opt-in batch suffix prefetch: temporarily mark the slots referenced by the in-flight attention
    // tile so the host can map/BCS-prefetch the next tile into other slots while that tile runs.
    // Returns the number of newly protected slots (slots already tail-pinned are not counted).
    int pin_temp_slots(int layer, const int* slots, int count) {
        check_layer(layer);
        if (!slots || count < 0) throw std::invalid_argument("Q4SlabBlockCache::pin_temp_slots: bad arguments");
        auto& st = layers_[(size_t)layer];
        int extra = 0;
        for (int i = 0; i < count; ++i) {
            const int s = slots[i];
            if (s < 0) continue;
            check_slot(s);
            if (st.slot_group[(size_t)s] < 0 || st.pinned[(size_t)s]) continue;
            if (!st.temp_pinned[(size_t)s]) {
                st.temp_pinned[(size_t)s] = 1;
                if (st.priority_mode && st.slot_bucket[(size_t)s] >= 0) bucket_unlink(st, s);
                ++extra;
            }
        }
        return extra;
    }

    void unpin_temp_slots(int layer, const int* slots, int count) {
        check_layer(layer);
        if (!slots || count < 0) throw std::invalid_argument("Q4SlabBlockCache::unpin_temp_slots: bad arguments");
        auto& st = layers_[(size_t)layer];
        for (int i = 0; i < count; ++i) {
            const int s = slots[i];
            if (s < 0) continue;
            check_slot(s);
            st.temp_pinned[(size_t)s] = 0;
            if (st.priority_mode) bucket_link_if_evictable(st, s);
        }
    }

    // Prepare the slab slot that will receive the current decode position.
    // fresh_group = (pos % 4 == 0): the new block has no cold-store contents yet,
    // so no fetch is emitted. Otherwise the group is fetched from the cold store
    // if it is not resident (e.g. first decode token starting mid-block).
    int prepare_tail(int layer, int group, bool fresh_group, std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        check_layer(layer);
        check_group(group);
        auto& st = layers_[(size_t)layer];
        int slot = st.group_slot[(size_t)group];
        if (fresh_group) {
            if (slot >= 0) {
                throw std::runtime_error("Fail-closed: KV slab fresh tail group " + std::to_string(group) +
                                         " is already mapped at slot " + std::to_string(slot));
            }
            slot = alloc_slot(layer, -1, ops, stats);
            st.group_slot[(size_t)group] = slot;
            st.slot_group[(size_t)slot] = group;
            st.dirty[(size_t)slot] = 0;
        } else if (slot >= 0) {
            ++stats.tail_hits;
        } else {
            ++stats.tail_misses;
            slot = alloc_slot(layer, -1, ops, stats);
            st.group_slot[(size_t)group] = slot;
            st.slot_group[(size_t)slot] = group;
            st.dirty[(size_t)slot] = 0;
            ops.push_back({slot, group, false});
            ++stats.fetches;
        }
        st.tail_slot = slot;
        st.tail_group = group;
        touch(layer, slot);
        return slot;
    }

    void mark_tail_written(int layer, int slot, Q4SlabStats& stats) {
        check_layer(layer);
        check_slot(slot);
        auto& st = layers_[(size_t)layer];
        if (st.slot_group[(size_t)slot] < 0)
            throw std::logic_error("Q4SlabBlockCache::mark_tail_written: slot is free");
        st.dirty[(size_t)slot] = 1;
        ++stats.tail_writes;
    }

    // Move every resident slot selected by a tile to MRU once before mapping that tile's rows.
    void touch_groups(int layer, const int* groups, int count) {
        check_layer(layer);
        if (!groups || count < 0) throw std::invalid_argument("Q4SlabBlockCache::touch_groups: bad arguments");
        auto& st = layers_[(size_t)layer];
        for (int i = 0; i < count; ++i) {
            const int g = groups[i];
            if (g < 0 || g >= num_groups_) continue;
            const int slot = st.group_slot[(size_t)g];
            if (slot >= 0) touch(layer, slot);
        }
    }

    // Map baseline sel_groups[512] (-1 padding) to slab slots in sel_slots[513];
    // sel_slots[512] = tail_slot. The tail slot is pinned (never evicted during
    // this selection) and touched MRU at the end.
    void map_selected(int layer, const int* sel_groups, int n_groups, int tail_slot,
                      std::vector<Q4SlabCopyOp>& ops, int* sel_slots, Q4SlabStats& stats,
                      bool touch_hits = true) {
        if (n_groups != kQ4SlabSelGroups)
            throw std::invalid_argument("Q4SlabBlockCache::map_selected: expected 512 groups");
        if (!sel_groups || !sel_slots) throw std::invalid_argument("Q4SlabBlockCache::map_selected: null pointer");
        check_layer(layer);
        check_slot(tail_slot);
        if (layers_[(size_t)layer].slot_group[(size_t)tail_slot] < 0)
            throw std::logic_error("Q4SlabBlockCache::map_selected: tail slot is free");
        auto& st = layers_[(size_t)layer];
        touch(layer, tail_slot);
        for (int i = 0; i < kQ4SlabSelGroups; ++i) {
            const int g = sel_groups[i];
            if (g == -1) {
                sel_slots[i] = -1;
                continue;
            }
            check_group(g);
            int slot = st.group_slot[(size_t)g];
            if (slot >= 0) {
                ++stats.hits;
                if (touch_hits) touch(layer, slot);
                sel_slots[i] = slot;
            } else {
                ++stats.misses;
                slot = alloc_slot(layer, tail_slot, ops, stats);
                st.group_slot[(size_t)g] = slot;
                st.slot_group[(size_t)slot] = g;
                st.dirty[(size_t)slot] = 0;
                ops.push_back({slot, g, false});
                ++stats.fetches;
                touch(layer, slot);
                sel_slots[i] = slot;
            }
        }
        sel_slots[kQ4SlabSelGroups] = tail_slot;
        touch(layer, tail_slot);
    }

    // Validated fast mapping for the batched suffix tile path (planner already checked every row's
    // complete-group bounds): same per-row/group iteration order, tail touches, stats updates and
    // slot allocation/store side effects as map_selected, but bounds-check branch is unsigned and
    // all per-row hit counters are accumulated once per row instead of per selected entry.
    void map_selected_validated(int layer, const int* sel_groups, int tail_slot,
                                std::vector<Q4SlabCopyOp>& ops, int* sel_slots, Q4SlabStats& stats,
                                bool touch_hits = true) {
        if (!sel_groups || !sel_slots) throw std::invalid_argument("Q4SlabBlockCache::map_selected_validated: null pointer");
        check_layer(layer);
        check_slot(tail_slot);
        auto& st = layers_[(size_t)layer];
        if (st.slot_group[(size_t)tail_slot] < 0)
            throw std::logic_error("Q4SlabBlockCache::map_selected_validated: tail slot is free");
        touch(layer, tail_slot);
        uint64_t row_hits = 0;
        for (int i = 0; i < kQ4SlabSelGroups; ++i) {
            const int g = sel_groups[i];
            if (g == -1) {
                sel_slots[i] = -1;
                continue;
            }
            if ((unsigned)g >= (unsigned)num_groups_)
                throw std::out_of_range("Q4SlabBlockCache::map_selected_validated: group out of range");
            int slot = st.group_slot[(size_t)g];
            if (slot >= 0) {
                ++row_hits;
                if (touch_hits) touch(layer, slot);
                sel_slots[i] = slot;
            } else {
                ++stats.misses;
                slot = alloc_slot(layer, tail_slot, ops, stats);
                st.group_slot[(size_t)g] = slot;
                st.slot_group[(size_t)slot] = g;
                st.dirty[(size_t)slot] = 0;
                ops.push_back({slot, g, false});
                ++stats.fetches;
                touch(layer, slot);
                sel_slots[i] = slot;
            }
        }
        stats.hits += row_hits;
        sel_slots[kQ4SlabSelGroups] = tail_slot;
        touch(layer, tail_slot);
    }

    // Populate the slab with the most recent [first_group, last_group) blocks in
    // cold store (used at activation: "load the hottest tail blocks"). The last
    // group ends up most recently used. Caller must have reset the layer (or
    // otherwise guarantee enough free slots); no evictions are emitted here.
    void load_hot(int layer, int first_group, int last_group,
                  std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        check_layer(layer);
        if (first_group < 0 || last_group <= first_group || last_group > num_groups_)
            throw std::out_of_range("Q4SlabBlockCache::load_hot: group range out of bounds");
        auto& st = layers_[(size_t)layer];
        if ((int)st.free_slots.size() < last_group - first_group)
            throw std::logic_error("Q4SlabBlockCache::load_hot: not enough free slots");
        for (int g = first_group; g < last_group; ++g) {
            if (st.group_slot[(size_t)g] >= 0)
                throw std::logic_error("Q4SlabBlockCache::load_hot: group already mapped");
            const int slot = st.free_slots.back();
            st.free_slots.pop_back();
            st.group_slot[(size_t)g] = slot;
            st.slot_group[(size_t)slot] = g;
            st.dirty[(size_t)slot] = 0;
            ops.push_back({slot, g, false});
            ++stats.fetches;
            ++stats.hot_loaded;
            touch(layer, slot);
        }
    }

    // Emit flush copies for every dirty occupied slot of a layer and clear the
    // dirty flags (the engine must wait for the copy list before reset/discard).
    void flush_all_dirty(int layer, std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        check_layer(layer);
        auto& st = layers_[(size_t)layer];
        for (int slot = 0; slot < num_slots_; ++slot) {
            if (st.slot_group[(size_t)slot] < 0 || !st.dirty[(size_t)slot]) continue;
            ops.push_back({slot, st.slot_group[(size_t)slot], true});
            ++stats.flushes;
            st.dirty[(size_t)slot] = 0;
        }
    }

private:
    void check_layer(int layer) const {
        if (layer < 0 || layer >= num_layers_)
            throw std::out_of_range("Q4SlabBlockCache: layer out of range");
    }
    void check_group(int group) const {
        if (group < 0 || group >= num_groups_)
            throw std::out_of_range("Q4SlabBlockCache: group out of range");
    }
    void check_slot(int slot) const {
        if (slot < 0 || slot >= num_slots_)
            throw std::out_of_range("Q4SlabBlockCache: slot out of range");
    }

    void bucket_unlink(Q4SlabLayerState& st, int slot) {
        const int b = st.slot_bucket[(size_t)slot];
        if (b < 0) return;
        const int prev = st.bucket_prev[(size_t)slot];
        const int next = st.bucket_next[(size_t)slot];
        if (prev >= 0) st.bucket_next[(size_t)prev] = next;
        else st.bucket_head[(size_t)b] = next;
        if (next >= 0) st.bucket_prev[(size_t)next] = prev;
        else st.bucket_tail[(size_t)b] = prev;
        st.bucket_prev[(size_t)slot] = -1;
        st.bucket_next[(size_t)slot] = -1;
        st.slot_bucket[(size_t)slot] = -1;
    }

    void bucket_link(Q4SlabLayerState& st, int slot, int bucket) {
        st.slot_bucket[(size_t)slot] = bucket;
        st.bucket_prev[(size_t)slot] = -1;
        st.bucket_next[(size_t)slot] = st.bucket_head[(size_t)bucket];
        if (st.bucket_head[(size_t)bucket] >= 0)
            st.bucket_prev[(size_t)st.bucket_head[(size_t)bucket]] = slot;
        else
            st.bucket_tail[(size_t)bucket] = slot;
        st.bucket_head[(size_t)bucket] = slot;
    }

    void bucket_link_if_evictable(Q4SlabLayerState& st, int slot) {
        if (!st.priority_mode || slot < 0 || slot >= num_slots_) return;
        if (st.slot_bucket[(size_t)slot] >= 0) return;
        const int g = st.slot_group[(size_t)slot];
        if (g < 0 || st.pinned[(size_t)slot] || st.temp_pinned[(size_t)slot]) return;
        if (g >= (int)st.group_bucket.size()) return;
        int b = st.group_bucket[(size_t)g];
        if (b < 0) b = 0;
        if (b >= st.priority_buckets) b = st.priority_buckets - 1;
        bucket_link(st, slot, b);
    }

    void touch(int layer, int slot) {
        auto& st = layers_[(size_t)layer];
        check_slot(slot);
        if (st.slot_group[(size_t)slot] < 0) return;
        if (st.in_lru[(size_t)slot]) {
            const int prev = st.lru_prev[(size_t)slot];
            const int next = st.lru_next[(size_t)slot];
            if (prev >= 0) st.lru_next[(size_t)prev] = next;
            else st.lru_head = next;
            if (next >= 0) st.lru_prev[(size_t)next] = prev;
            else st.lru_tail = prev;
        }
        st.lru_prev[(size_t)slot] = -1;
        st.lru_next[(size_t)slot] = st.lru_head;
        if (st.lru_head >= 0) st.lru_prev[(size_t)st.lru_head] = slot;
        else st.lru_tail = slot;
        st.lru_head = slot;
        st.in_lru[(size_t)slot] = 1;
        if (st.priority_mode) bucket_link_if_evictable(st, slot);
    }

    int alloc_slot(int layer, int pinned_slot, std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        auto& st = layers_[(size_t)layer];
        if (!st.free_slots.empty()) {
            const int slot = st.free_slots.back();
            st.free_slots.pop_back();
            return slot;
        }
        int victim = -1;
        if (st.priority_mode) {
            for (int b = st.priority_buckets - 1; b >= 0 && victim < 0; --b) {
                int s = st.bucket_tail[(size_t)b];
                while (s >= 0) {
                    const int prev = st.bucket_prev[(size_t)s];
                    if (!(s == pinned_slot || st.pinned[(size_t)s] || st.temp_pinned[(size_t)s])) {
                        victim = s;
                        break;
                    }
                    bucket_unlink(st, s);
                    s = prev;
                }
                if (victim >= 0) bucket_unlink(st, victim);
            }
        }
        if (victim < 0) {
            // Evict the least recently used slot that is not pinned.
            victim = st.lru_tail;
            while (victim >= 0 && (victim == pinned_slot || st.pinned[(size_t)victim] ||
                                   st.temp_pinned[(size_t)victim]))
                victim = st.lru_prev[(size_t)victim];
            if (victim >= 0 && st.priority_mode) bucket_unlink(st, victim);
        }
        if (victim < 0) {
            throw std::runtime_error("Fail-closed: KV slab cache has no evictable slot (capacity " +
                                     std::to_string(num_slots_) + " blocks); sparse decode needs >= 513 slots");
        }
        {
            const int prev = st.lru_prev[(size_t)victim];
            const int next = st.lru_next[(size_t)victim];
            if (prev >= 0) st.lru_next[(size_t)prev] = next;
            else st.lru_head = next;
            if (next >= 0) st.lru_prev[(size_t)next] = prev;
            else st.lru_tail = prev;
            st.lru_prev[(size_t)victim] = -1;
            st.lru_next[(size_t)victim] = -1;
            st.in_lru[(size_t)victim] = 0;
        }
        const int old_group = st.slot_group[(size_t)victim];
        if (old_group < 0) throw std::logic_error("Q4SlabBlockCache: LRU contains a free slot");
        if (st.group_slot[(size_t)old_group] != victim)
            throw std::logic_error("Q4SlabBlockCache: group/slot map mismatch");
        if (st.dirty[(size_t)victim]) {
            ops.push_back({victim, old_group, true});
            ++stats.flushes;
            st.dirty[(size_t)victim] = 0;
        }
        ++stats.evictions;
        st.group_slot[(size_t)old_group] = -1;
        st.slot_group[(size_t)victim] = -1;
        return victim;
    }

    int num_layers_ = 0;
    int num_slots_ = 0;
    int num_groups_ = 0;
    std::vector<Q4SlabLayerState> layers_;
};

}  // namespace xe2
