// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// Zero-copy shared-prefix paged KV block table for Qwen4 (opt-in XE_KV_ZEROCOPY_PREFIX=1).
//
// Each physical block covers kBlockTokens (1024) token positions across all local QSA layers.
// Within one layer's device allocation, planes are packed contiguously at 64B-aligned offsets:
//   [ K_cache (1024 * Hkv * 256 B)
//   | V_cache (1024 * Hkv * 256 B)
//   | K_scale (1024 * Hkv * 4 B)
//   | V_scale (1024 * Hkv * 4 B)
//   | idx_k_pool (256 * 128 * 2 B) ]
// Total per QSA layer (Hkv=2, D=256, INT8): 1,104 KiB (~1.078 MiB).
// Total across 10 QSA layers: 11,040 KiB (~10.781 MiB) per 1024-token block.
//
// Multiple concurrent slots sharing a cached prefix map their logical block indices [0..F-1]
// to the EXACT SAME physical block IDs (refcount > 1, 0 bytes allocated, 0 bytes D2D copied).
// Writes to any block with refcount > 1 first COW-detach it into a private child block so
// shared prefix blocks are strictly immutable. The radix prefix index holds a refcount of its
// own and LRU eviction only frees blocks with refcount == 1 (never read by any active slot).
//
// Header-only and Level-Zero-free so CPU tests can verify every invariant under ASan/UBSan.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

inline uint64_t q4_blk_extend_hash(uint64_t chain, const int32_t* tokens, size_t n) noexcept {
    constexpr uint64_t kPrime = 1099511628211ULL;
    uint64_t h = chain;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h *= kPrime;
    }
    return h;
}

struct Q4KvBlockGeom {
    static constexpr size_t kBlockTokens = 1024;
    static constexpr size_t kBlockShift = 10;
    static constexpr size_t kBlockMask = kBlockTokens - 1;
    static constexpr size_t kIdxCompressRatio = 4;
    static constexpr size_t kIdxGroupsPerBlock = kBlockTokens / kIdxCompressRatio; // 256
    static constexpr size_t kIdxHeadDim = 128;

    int num_qsa_layers = 0;
    int hkv = 0;
    int head_dim = 256;
    size_t k_elem_bytes = 1; // INT8 = 1
    size_t scale_bytes = 4;  // FP32 = 4

    size_t k_bytes() const noexcept { return kBlockTokens * static_cast<size_t>(hkv) * static_cast<size_t>(head_dim) * k_elem_bytes; }
    size_t v_bytes() const noexcept { return k_bytes(); }
    size_t ks_bytes() const noexcept { return kBlockTokens * static_cast<size_t>(hkv) * scale_bytes; }
    size_t vs_bytes() const noexcept { return ks_bytes(); }
    size_t pool_bytes() const noexcept { return kIdxGroupsPerBlock * kIdxHeadDim * sizeof(uint16_t); }

    size_t k_off() const noexcept { return 0; }
    size_t v_off() const noexcept { return k_bytes(); }
    size_t ks_off() const noexcept { return v_off() + v_bytes(); }
    size_t vs_off() const noexcept { return ks_off() + ks_bytes(); }
    size_t pool_off() const noexcept { return vs_off() + vs_bytes(); }
    size_t layer_block_bytes() const noexcept { return pool_off() + pool_bytes(); }
    uint64_t bundle_bytes() const noexcept {
        return static_cast<uint64_t>(num_qsa_layers) * static_cast<uint64_t>(layer_block_bytes());
    }

    bool valid() const noexcept {
        return num_qsa_layers > 0 && hkv > 0 && head_dim == 256 && k_elem_bytes == 1 && scale_bytes == 4;
    }
};

class Q4KvBlockPool {
public:
    static constexpr size_t kBlockTokens = Q4KvBlockGeom::kBlockTokens;

    // Injectable allocator backend so CPU unit tests run the exact production pool logic.
    struct Backend {
        virtual ~Backend() = default;
        virtual void* alloc_block(size_t bytes) = 0;
        virtual void free_block(void* ptr, size_t bytes) noexcept = 0;
        virtual void d2d(void* dst, const void* src, size_t bytes) = 0;
        virtual void h2d(void* dst, const void* src, size_t bytes) = 0;
        virtual void d2h(void* dst, const void* src, size_t bytes) = 0;
        virtual void sync() = 0;
    };

    struct Key {
        uint64_t prefix_chain_hash = 0;
        uint32_t block_idx = 0;
        uint32_t kv_layout_wire = 0;
        uint8_t gdn_dtype = 0;
        uint64_t model_identity_hash = 0;
        bool operator==(const Key&) const = default;
    };

    struct KeyContext {
        int32_t split_len = 0;
        uint32_t kv_layout_wire = 0;
        uint8_t gdn_dtype = 0;
        uint64_t model_identity_hash = 0;
    };

    struct Stats {
        size_t unique_phys_blocks = 0;     // allocated blocks currently referenced (refcount > 0)
        size_t free_list_blocks = 0;       // pooled blocks ready for instant reuse (refcount == 0)
        size_t total_allocated_blocks = 0; // unique_phys_blocks + free_list_blocks
        size_t cached_entries = 0;         // entries registered in radix prefix index
        size_t total_slot_refs = 0;        // sum of logical block counts across all active slots
        size_t unique_slot_blocks = 0;     // unique physical blocks referenced by >= 1 slot
        size_t shared_slot_refs_saved = 0; // total_slot_refs - unique_slot_blocks
        uint64_t live_vram_bytes = 0;      // unique_phys_blocks * bundle_bytes
        uint64_t pool_vram_bytes = 0;      // total_allocated_blocks * bundle_bytes
        uint64_t private_equiv_bytes = 0;  // total_slot_refs * bundle_bytes
        uint64_t bytes_saved = 0;          // shared_slot_refs_saved * bundle_bytes
        uint64_t cow_detaches = 0;
        uint64_t cow_bytes_copied = 0;
        uint64_t zc_attach_blocks = 0;     // total blocks attached zero-copy across forks
        uint64_t zc_attach_calls = 0;
        uint64_t evictions = 0;
    };

    Q4KvBlockPool(Backend& backend, Q4KvBlockGeom geom, int max_slots, int max_blocks,
                  size_t max_cached_blocks = 512)
        : backend_(backend), geom_(geom), max_slots_(max_slots), max_blocks_(max_blocks),
          max_cached_blocks_(max_cached_blocks) {
        if (!geom_.valid()) throw std::invalid_argument("Q4KvBlockPool: invalid block geometry");
        if (max_slots_ <= 0 || max_blocks_ <= 0) {
            throw std::invalid_argument("Q4KvBlockPool: max_slots and max_blocks must be positive");
        }
        slots_.resize(static_cast<size_t>(max_slots_));
        slot_dirty_.assign(static_cast<size_t>(max_slots_), 1u);
    }

    ~Q4KvBlockPool() {
        std::lock_guard<std::mutex> lk(mu_);
        // Drop all cached and slot references first, then free every backing allocation once.
        prefix_index_.clear();
        lru_.clear();
        slots_.clear();
        free_ids_.clear();
        const size_t lb = geom_.layer_block_bytes();
        for (auto& pb : phys_) {
            for (void* p : pb.layer_ptrs) {
                if (p) backend_.free_block(p, lb);
            }
            pb.layer_ptrs.clear();
            pb.refcount = 0;
        }
        phys_.clear();
    }

    Q4KvBlockPool(const Q4KvBlockPool&) = delete;
    Q4KvBlockPool& operator=(const Q4KvBlockPool&) = delete;

    const Q4KvBlockGeom& geom() const noexcept { return geom_; }
    int max_slots() const noexcept { return max_slots_; }
    int max_blocks() const noexcept { return max_blocks_; }

    // Ensure slot has backing physical blocks covering [0, needed_tokens).
    // Returns true if the slot's block table changed (caller should sync its device table row).
    bool ensure_slot_blocks(int slot_id, int needed_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        if (needed_tokens <= 0) return false;
        const size_t need = (static_cast<size_t>(needed_tokens) + kBlockTokens - 1) >> Q4KvBlockGeom::kBlockShift;
        if (need > static_cast<size_t>(max_blocks_)) {
            throw std::runtime_error("Q4KvBlockPool: requested blocks exceed max_blocks");
        }
        auto& tbl = slots_[static_cast<size_t>(slot_id)];
        if (tbl.size() >= need) return false;
        tbl.reserve(need);
        while (tbl.size() < need) {
            const int32_t pid = alloc_phys_unlocked();
            phys_[static_cast<size_t>(pid)].refcount = 1;
            tbl.push_back(pid);
        }
        slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        return true;
    }

    // Before writing token positions in [start_pos, end_pos), ensure blocks exist and detach
    // any block shared with another slot or pinned in the radix prefix cache (refcount > 1).
    // Returns true if the slot's block table changed (new allocation or COW detach).
    bool prepare_slot_write(int slot_id, int start_pos, int end_pos) {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        if (end_pos <= 0 || start_pos >= end_pos) return false;
        if (start_pos < 0) start_pos = 0;
        const size_t need = (static_cast<size_t>(end_pos) + kBlockTokens - 1) >> Q4KvBlockGeom::kBlockShift;
        if (need > static_cast<size_t>(max_blocks_)) {
            throw std::runtime_error("Q4KvBlockPool: write range exceeds max_blocks");
        }
        bool changed = false;
        auto& tbl = slots_[static_cast<size_t>(slot_id)];
        if (tbl.size() < need) {
            tbl.reserve(need);
            while (tbl.size() < need) {
                const int32_t pid = alloc_phys_unlocked();
                phys_[static_cast<size_t>(pid)].refcount = 1;
                tbl.push_back(pid);
            }
            changed = true;
        }
        const size_t b0 = static_cast<size_t>(start_pos) >> Q4KvBlockGeom::kBlockShift;
        const size_t b1 = (static_cast<size_t>(end_pos - 1)) >> Q4KvBlockGeom::kBlockShift;
        bool did_copy = false;
        for (size_t b = b0; b <= b1; ++b) {
            const int32_t old_pid = tbl[b];
            if (phys_[static_cast<size_t>(old_pid)].refcount <= 1) continue;
            // COW detach: allocate private child block, copy 1 block per QSA layer, swap table entry.
            const int32_t new_pid = alloc_phys_unlocked();
            const auto& src = phys_[static_cast<size_t>(old_pid)];
            auto& dst = phys_[static_cast<size_t>(new_pid)];
            const size_t lb = geom_.layer_block_bytes();
            for (int l = 0; l < geom_.num_qsa_layers; ++l) {
                backend_.d2d(dst.layer_ptrs[static_cast<size_t>(l)],
                             src.layer_ptrs[static_cast<size_t>(l)], lb);
            }
            dst.refcount = 1;
            dst.sealed = false;
            tbl[b] = new_pid;
            dec_ref_unlocked(old_pid);
            ++cow_detaches_;
            cow_bytes_copied_ += geom_.bundle_bytes();
            did_copy = true;
            changed = true;
        }
        if (did_copy) backend_.sync();
        if (changed) slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        return changed;
    }

    // Seal and publish complete 1024-token prefix blocks [0, full_blocks) of slot_id into the
    // radix prefix index. Each newly indexed block increments its physical refcount by 1.
    size_t publish_prefix_blocks(int slot_id, const KeyContext& ctx,
                                 const int32_t* tokens, size_t token_count) {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        const size_t full_blocks = token_count >> Q4KvBlockGeom::kBlockShift;
        if (full_blocks == 0 || tokens == nullptr) return 0;
        auto& tbl = slots_[static_cast<size_t>(slot_id)];
        if (tbl.size() < full_blocks) return 0;

        uint64_t chain = seed_hash(ctx.split_len);
        size_t published = 0;
        for (size_t b = 0; b < full_blocks; ++b) {
            const int32_t* btok = tokens + b * kBlockTokens;
            chain = q4_blk_extend_hash(chain, btok, kBlockTokens);
            const Key key{chain, static_cast<uint32_t>(b), ctx.kv_layout_wire,
                          ctx.gdn_dtype, ctx.model_identity_hash};
            auto it = prefix_index_.find(key);
            if (it != prefix_index_.end()) {
                if (std::memcmp(it->second.tokens.data(), btok, kBlockTokens * sizeof(int32_t)) != 0) {
                    // Hash collision: fail closed by stopping prefix publication here.
                    break;
                }
                touch_lru_unlocked(it->second);
                continue;
            }
            const int32_t pid = tbl[b];
            auto& pb = phys_[static_cast<size_t>(pid)];
            pb.sealed = true;
            pb.refcount += 1;
            // Evict unused cached entries if over budget before inserting new one.
            if (max_cached_blocks_ > 0 && prefix_index_.size() >= max_cached_blocks_) {
                (void)evict_unused_unlocked(1);
            }
            auto [ins, ok] = prefix_index_.try_emplace(key);
            if (!ok) {
                dec_ref_unlocked(pid);
                break;
            }
            ins->second.phys_id = pid;
            std::memcpy(ins->second.tokens.data(), btok, kBlockTokens * sizeof(int32_t));
            lru_.push_back(key);
            ins->second.lru_it = std::prev(lru_.end());
            ++published;
        }
        return published;
    }

    // Zero-copy fork: release slot_id's previous blocks and attach matching sealed physical
    // prefix blocks [0, full_blocks) directly into slot_id's block table (0 B alloc, 0 B copy).
    // Stops at the first missing block or collision-witness mismatch.
    // Returns number of complete 1024-token blocks attached zero-copy.
    size_t try_attach_shared_prefix(int slot_id, const KeyContext& ctx,
                                    const int32_t* tokens, size_t token_count) {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        const size_t full_blocks = token_count >> Q4KvBlockGeom::kBlockShift;
        if (full_blocks == 0 || tokens == nullptr) return 0;

        // First probe and collect matching physical IDs WITHOUT releasing slot_id's old state
        // until we confirm at least block 0 hits.
        std::vector<int32_t> hits;
        hits.reserve(full_blocks);
        uint64_t chain = seed_hash(ctx.split_len);
        for (size_t b = 0; b < full_blocks; ++b) {
            const int32_t* btok = tokens + b * kBlockTokens;
            chain = q4_blk_extend_hash(chain, btok, kBlockTokens);
            const Key key{chain, static_cast<uint32_t>(b), ctx.kv_layout_wire,
                          ctx.gdn_dtype, ctx.model_identity_hash};
            auto it = prefix_index_.find(key);
            if (it == prefix_index_.end()) break;
            if (std::memcmp(it->second.tokens.data(), btok, kBlockTokens * sizeof(int32_t)) != 0) break;
            hits.push_back(it->second.phys_id);
            touch_lru_unlocked(it->second);
        }
        if (hits.empty()) return 0;

        // Safe swap: increment refs on attached blocks FIRST (in case slot_id already owns some
        // of the same physical IDs), then release slot_id's old table.
        for (int32_t pid : hits) phys_[static_cast<size_t>(pid)].refcount += 1;
        auto& tbl = slots_[static_cast<size_t>(slot_id)];
        for (int32_t old_pid : tbl) dec_ref_unlocked(old_pid);
        tbl = std::move(hits);
        slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        ++zc_attach_calls_;
        zc_attach_blocks_ += tbl.size();
        return tbl.size();
    }

    // Release all logical blocks held by slot_id (decrements refcounts; shared blocks stay alive).
    void release_slot(int slot_id) {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        auto& tbl = slots_[static_cast<size_t>(slot_id)];
        if (tbl.empty()) return;
        for (int32_t pid : tbl) dec_ref_unlocked(pid);
        tbl.clear();
        slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
    }

    // Evict up to `max_blocks` unused cached entries (refcount == 1: held ONLY by prefix index).
    // Active slots' blocks (refcount >= 2) are strictly immune to eviction.
    size_t evict_unused_cached(size_t max_blocks) {
        std::lock_guard<std::mutex> lk(mu_);
        return evict_unused_unlocked(max_blocks);
    }

    // Release physical allocations sitting idle on free_ids_ back to the backend.
    size_t trim_free_blocks() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = free_ids_.size();
        const size_t lb = geom_.layer_block_bytes();
        for (int32_t pid : free_ids_) {
            auto& pb = phys_[static_cast<size_t>(pid)];
            for (void* p : pb.layer_ptrs) {
                if (p) backend_.free_block(p, lb);
            }
            pb.layer_ptrs.clear();
            pb.freed = true;
        }
        free_ids_.clear();
        return n;
    }

    // Return flat [max_blocks] device pointers for one (qsa_layer_idx, slot_id).
    // Unmapped tail entries are zeroed.
    void fill_slot_layer_ptrs(int qsa_layer_idx, int slot_id, uint64_t* out_ptrs, int stride) const {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        if (qsa_layer_idx < 0 || qsa_layer_idx >= geom_.num_qsa_layers) {
            throw std::out_of_range("Q4KvBlockPool: qsa_layer_idx out of range");
        }
        const auto& tbl = slots_[static_cast<size_t>(slot_id)];
        const int n = std::min<int>(static_cast<int>(tbl.size()), stride);
        for (int b = 0; b < n; ++b) {
            const int32_t pid = tbl[static_cast<size_t>(b)];
            out_ptrs[b] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
                phys_[static_cast<size_t>(pid)].layer_ptrs[static_cast<size_t>(qsa_layer_idx)]));
        }
        if (n < stride) std::memset(out_ptrs + n, 0, static_cast<size_t>(stride - n) * sizeof(uint64_t));
    }

    // Build [num_slots, max_blocks] pointer table for a single QSA layer.
    void fill_layer_ptr_table(int qsa_layer_idx, const int* slot_ids, int num_slots,
                              uint64_t* out_tbl) const {
        for (int r = 0; r < num_slots; ++r) {
            fill_slot_layer_ptrs(qsa_layer_idx, slot_ids[r],
                                 out_tbl + static_cast<size_t>(r) * static_cast<size_t>(max_blocks_),
                                 max_blocks_);
        }
    }

    bool take_slot_dirty(int slot_id) {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        const bool d = slot_dirty_[static_cast<size_t>(slot_id)] != 0u;
        slot_dirty_[static_cast<size_t>(slot_id)] = 0u;
        return d;
    }

    int32_t slot_phys_id(int slot_id, size_t logical_blk) const {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        const auto& tbl = slots_[static_cast<size_t>(slot_id)];
        if (logical_blk >= tbl.size()) return -1;
        return tbl[logical_blk];
    }

    uint32_t phys_refcount(int32_t pid) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (pid < 0 || static_cast<size_t>(pid) >= phys_.size()) return 0;
        return phys_[static_cast<size_t>(pid)].refcount;
    }

    void* block_layer_ptr(int32_t pid, int qsa_layer_idx) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (pid < 0 || static_cast<size_t>(pid) >= phys_.size() ||
            qsa_layer_idx < 0 || qsa_layer_idx >= geom_.num_qsa_layers) return nullptr;
        const auto& lp = phys_[static_cast<size_t>(pid)].layer_ptrs;
        return lp.empty() ? nullptr : lp[static_cast<size_t>(qsa_layer_idx)];
    }

    size_t slot_num_blocks(int slot_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        check_slot_unlocked(slot_id);
        return slots_[static_cast<size_t>(slot_id)].size();
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        Stats s;
        s.cached_entries = prefix_index_.size();
        s.cow_detaches = cow_detaches_;
        s.cow_bytes_copied = cow_bytes_copied_;
        s.zc_attach_blocks = zc_attach_blocks_;
        s.zc_attach_calls = zc_attach_calls_;
        s.evictions = evictions_;

        std::vector<uint8_t> seen(phys_.size(), 0u);
        for (const auto& pb : phys_) {
            if (!pb.freed) {
                ++s.total_allocated_blocks;
                if (pb.refcount > 0) ++s.unique_phys_blocks;
            }
        }
        s.free_list_blocks = free_ids_.size();
        for (const auto& tbl : slots_) {
            s.total_slot_refs += tbl.size();
            for (int32_t pid : tbl) {
                if (pid >= 0 && static_cast<size_t>(pid) < seen.size() && !seen[static_cast<size_t>(pid)]) {
                    seen[static_cast<size_t>(pid)] = 1u;
                    ++s.unique_slot_blocks;
                }
            }
        }
        s.shared_slot_refs_saved = (s.total_slot_refs >= s.unique_slot_blocks)
                                       ? (s.total_slot_refs - s.unique_slot_blocks)
                                       : 0;
        const uint64_t bb = geom_.bundle_bytes();
        s.live_vram_bytes = static_cast<uint64_t>(s.unique_phys_blocks) * bb;
        s.pool_vram_bytes = static_cast<uint64_t>(s.total_allocated_blocks) * bb;
        s.private_equiv_bytes = static_cast<uint64_t>(s.total_slot_refs) * bb;
        s.bytes_saved = static_cast<uint64_t>(s.shared_slot_refs_saved) * bb;
        return s;
    }

private:
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = k.prefix_chain_hash;
            auto mix = [&](uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); };
            mix(k.block_idx);
            mix(k.kv_layout_wire);
            mix(k.gdn_dtype);
            mix(k.model_identity_hash);
            return static_cast<size_t>(h);
        }
    };

    struct PhysBlock {
        std::vector<void*> layer_ptrs;
        uint32_t refcount = 0;
        bool sealed = false;
        bool freed = false;
    };

    struct PrefixEntry {
        int32_t phys_id = -1;
        std::array<int32_t, kBlockTokens> tokens{};
        std::list<Key>::iterator lru_it;
    };

    static uint64_t seed_hash(int32_t split_len) noexcept {
        return (1469598103934665603ULL ^ static_cast<uint32_t>(split_len)) * 1099511628211ULL;
    }

    void check_slot_unlocked(int slot_id) const {
        if (slot_id < 0 || slot_id >= max_slots_) {
            throw std::out_of_range("Q4KvBlockPool: slot_id out of range");
        }
    }

    int32_t alloc_phys_unlocked() {
        if (!free_ids_.empty()) {
            const int32_t pid = free_ids_.back();
            free_ids_.pop_back();
            auto& pb = phys_[static_cast<size_t>(pid)];
            pb.sealed = false;
            pb.refcount = 0;
            return pid;
        }
        // Evict one unused cached block before growing physical VRAM when over cache budget.
        if (max_cached_blocks_ > 0 && prefix_index_.size() >= max_cached_blocks_) {
            if (evict_unused_unlocked(1) > 0 && !free_ids_.empty()) {
                const int32_t pid = free_ids_.back();
                free_ids_.pop_back();
                auto& pb = phys_[static_cast<size_t>(pid)];
                pb.sealed = false;
                pb.refcount = 0;
                return pid;
            }
        }
        PhysBlock pb;
        pb.layer_ptrs.reserve(static_cast<size_t>(geom_.num_qsa_layers));
        const size_t lb = geom_.layer_block_bytes();
        try {
            for (int l = 0; l < geom_.num_qsa_layers; ++l) {
                void* p = backend_.alloc_block(lb);
                if (!p) throw std::runtime_error("Q4KvBlockPool: alloc_block returned null");
                pb.layer_ptrs.push_back(p);
            }
        } catch (...) {
            for (void* p : pb.layer_ptrs) backend_.free_block(p, lb);
            throw;
        }
        const int32_t pid = static_cast<int32_t>(phys_.size());
        phys_.push_back(std::move(pb));
        return pid;
    }

    void dec_ref_unlocked(int32_t pid) noexcept {
        if (pid < 0 || static_cast<size_t>(pid) >= phys_.size()) return;
        auto& pb = phys_[static_cast<size_t>(pid)];
        if (pb.refcount == 0) return;
        --pb.refcount;
        if (pb.refcount == 0) {
            pb.sealed = false;
            free_ids_.push_back(pid);
        }
    }

    void touch_lru_unlocked(PrefixEntry& e) noexcept {
        lru_.splice(lru_.end(), lru_, e.lru_it);
    }

    size_t evict_unused_unlocked(size_t max_blocks) {
        size_t evicted = 0;
        for (auto it = lru_.begin(); it != lru_.end() && evicted < max_blocks;) {
            auto cur = it++;
            auto entry = prefix_index_.find(*cur);
            if (entry == prefix_index_.end()) {
                lru_.erase(cur);
                continue;
            }
            const int32_t pid = entry->second.phys_id;
            // Safety invariant: NEVER evict a block currently referenced by any active slot!
            if (phys_[static_cast<size_t>(pid)].refcount > 1) continue;
            prefix_index_.erase(entry);
            lru_.erase(cur);
            dec_ref_unlocked(pid); // refcount 1 -> 0 -> free_ids_
            ++evicted;
            ++evictions_;
        }
        return evicted;
    }

    Backend& backend_;
    Q4KvBlockGeom geom_;
    int max_slots_ = 0;
    int max_blocks_ = 0;
    size_t max_cached_blocks_ = 512;
    mutable std::mutex mu_;
    std::vector<PhysBlock> phys_;
    std::vector<int32_t> free_ids_;
    std::vector<std::vector<int32_t>> slots_;
    std::vector<uint8_t> slot_dirty_;
    std::list<Key> lru_;
    std::unordered_map<Key, PrefixEntry, KeyHash> prefix_index_;
    uint64_t cow_detaches_ = 0;
    uint64_t cow_bytes_copied_ = 0;
    uint64_t zc_attach_blocks_ = 0;
    uint64_t zc_attach_calls_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace xe2
