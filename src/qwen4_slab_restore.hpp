// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only fast restore packing for Qwen4 slab snapshots (opt-in, CPU-testable).
//
// A Q4RankSnapshot stores per-layer K/V/scales as token-major 1024-token Q4CowBuf blocks.
// The legacy slab activation path flattens each layer into fresh contiguous vectors and then
// packs 4-token groups with q4_slab_pack_block() (many small row/head copies). This helper packs
// the same bytes directly from the canonical COW blocks into the packed cold store with four
// contiguous memcpys per 4-token block, and can pack independent QSA layers in parallel.
//
// Byte layout is identical to q4_slab_pack_block(); partial tail blocks leave the unused rows
// untouched exactly like the reference path. Non-canonical COW layouts (block count/sizes not
// matching the 1024-token canonical split, or geometry mismatches) make the helper return false
// so the caller falls back to the legacy flatten path without modifying the cold store.
//
// Env flags (strict, default off; fail closed on malformed values):
//   XE_KV_SLAB_RESTORE_FAST_PACK=0/1          default 0
//   XE_KV_SLAB_RESTORE_PACK_THREADS=1..16     default 4 (requires FAST_PACK=1)

#include "env_num.hpp"
#include "qwen4_prefix_types.hpp"
#include "qwen4_slab_layout.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace xe2 {

inline constexpr int kQ4SlabRestorePackThreadsDefault = 4;
inline constexpr int kQ4SlabRestorePackThreadsLimit = 16;

struct Q4SlabRestorePackConfig {
    bool fast_pack = false;
    int threads = kQ4SlabRestorePackThreadsDefault;
};

inline int q4_slab_parse_restore_pack_threads(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return kQ4SlabRestorePackThreadsDefault;
    long long v = 0;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::runtime_error(
                "Fail-closed: XE_KV_SLAB_RESTORE_PACK_THREADS must be an integer in [1, " +
                std::to_string(kQ4SlabRestorePackThreadsLimit) + "] (got '" + std::string(raw) + "')");
        }
        v = v * 10 + (*p - '0');
        if (v > kQ4SlabRestorePackThreadsLimit) {
            throw std::runtime_error(
                "Fail-closed: XE_KV_SLAB_RESTORE_PACK_THREADS must be an integer in [1, " +
                std::to_string(kQ4SlabRestorePackThreadsLimit) + "] (got '" + std::string(raw) + "')");
        }
    }
    if (v < 1) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_RESTORE_PACK_THREADS must be an integer in [1, " +
            std::to_string(kQ4SlabRestorePackThreadsLimit) + "] (got '" + std::string(raw) + "')");
    }
    return static_cast<int>(v);
}

inline Q4SlabRestorePackConfig q4_slab_resolve_restore_pack_env(const char* fast_raw,
                                                               const char* threads_raw) {
    const bool fast = env_01_value("XE_KV_SLAB_RESTORE_FAST_PACK", fast_raw, false);
    const bool threads_set = threads_raw != nullptr && threads_raw[0] != '\0';
    if (!fast) {
        if (threads_set) {
            throw std::runtime_error(
                "Fail-closed: XE_KV_SLAB_RESTORE_PACK_THREADS requires XE_KV_SLAB_RESTORE_FAST_PACK=1");
        }
        return {};
    }
    Q4SlabRestorePackConfig cfg;
    cfg.fast_pack = true;
    cfg.threads = q4_slab_parse_restore_pack_threads(threads_raw);
    return cfg;
}

inline Q4SlabRestorePackConfig q4_slab_restore_pack_env_from_env() {
    return q4_slab_resolve_restore_pack_env(env_str("XE_KV_SLAB_RESTORE_FAST_PACK"),
                                            env_str("XE_KV_SLAB_RESTORE_PACK_THREADS"));
}

// True when cb holds exactly ceil(valid_tokens/1024) blocks whose sizes are the canonical
// token-major [min(1024, remaining) * row_bytes] split used by capture/load.
inline bool q4_slab_restore_cow_canonical(const Q4CowBuf& cb, int valid_tokens, size_t row_bytes) {
    if (valid_tokens <= 0 || row_bytes == 0) return false;
    if (cb.total_bytes != static_cast<size_t>(valid_tokens) * row_bytes) return false;
    const size_t nblocks =
        (static_cast<size_t>(valid_tokens) + static_cast<size_t>(Q4CowBuf::kBlockTokens) - 1) /
        static_cast<size_t>(Q4CowBuf::kBlockTokens);
    if (cb.blocks.size() != nblocks) return false;
    for (size_t b = 0; b < nblocks; ++b) {
        const auto& blk = cb.blocks[b];
        if (!blk) return false;
        const size_t tok0 = b * static_cast<size_t>(Q4CowBuf::kBlockTokens);
        const size_t ntok = std::min(static_cast<size_t>(Q4CowBuf::kBlockTokens),
                                     static_cast<size_t>(valid_tokens) - tok0);
        if (blk->size() != ntok * row_bytes) return false;
    }
    return true;
}

// Pack one QSA layer's canonical COW K/V/scale buffers directly into `cold` ([ng][block_bytes]).
// Preconditions (canonical block layout and non-null cold) must be checked by the caller.
inline void q4_slab_restore_pack_layer_from_cow(uint8_t* cold, int hkv, int valid_tokens,
                                                const Q4CowBuf& k, const Q4CowBuf& v,
                                                const Q4CowBuf& ks, const Q4CowBuf& vs) {
    const size_t k_row_bytes = static_cast<size_t>(hkv) * static_cast<size_t>(kQ4SlabHeadDim);
    const size_t s_row_bytes = static_cast<size_t>(hkv) * sizeof(float);
    const size_t block_bytes = q4_slab_block_bytes(hkv);
    const size_t k_region = q4_slab_k_bytes(hkv);
    const size_t k_scale_off = q4_slab_k_scale_offset(hkv, 0, 0);
    const size_t v_scale_off = q4_slab_v_scale_offset(hkv, 0, 0);
    const int ng = (valid_tokens + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    for (int g = 0; g < ng; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, valid_tokens - tok0);
        const size_t b = static_cast<size_t>(tok0) / static_cast<size_t>(Q4CowBuf::kBlockTokens);
        const size_t in_blk = static_cast<size_t>(tok0) % static_cast<size_t>(Q4CowBuf::kBlockTokens);
        uint8_t* dst = cold + static_cast<size_t>(g) * block_bytes;
        const uint8_t* kb = k.blocks[b]->data() + in_blk * k_row_bytes;
        const uint8_t* vb = v.blocks[b]->data() + in_blk * k_row_bytes;
        const uint8_t* ksb = ks.blocks[b]->data() + in_blk * s_row_bytes;
        const uint8_t* vsb = vs.blocks[b]->data() + in_blk * s_row_bytes;
        const size_t ntok = static_cast<size_t>(n);
        std::memcpy(dst, kb, ntok * k_row_bytes);
        std::memcpy(dst + k_region, vb, ntok * k_row_bytes);
        std::memcpy(dst + k_scale_off, ksb, ntok * s_row_bytes);
        std::memcpy(dst + v_scale_off, vsb, ntok * s_row_bytes);
    }
}

// Pack every QSA layer listed in qsa_layers from the snapshot into cold[layer] in parallel.
// Validates all layers before writing any byte. Returns false (no writes) when a layer is missing
// or its COW layout is non-canonical, so the caller can use the legacy flatten path.
inline bool q4_slab_fast_pack_snapshot_layers(const Q4RankSnapshot& snap,
                                              const std::vector<int>& qsa_layers,
                                              const std::vector<uint8_t*>& cold, int hkv,
                                              int valid_tokens, int max_seq, int threads,
                                              uint64_t* pack_blocks_out = nullptr,
                                              double* pack_ms_out = nullptr) {
    if (hkv <= 0 || valid_tokens <= 0 || valid_tokens > max_seq) return false;
    if (qsa_layers.empty()) return false;
    const size_t k_row_bytes = static_cast<size_t>(hkv) * static_cast<size_t>(kQ4SlabHeadDim);
    const size_t s_row_bytes = static_cast<size_t>(hkv) * sizeof(float);
    const int ng = (valid_tokens + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    for (int l : qsa_layers) {
        if (l < 0) return false;
        const size_t li = static_cast<size_t>(l);
        if (li >= snap.k_cache.size() || li >= snap.v_cache.size() ||
            li >= snap.k_scale.size() || li >= snap.v_scale.size()) {
            return false;
        }
        if (li >= cold.size() || cold[li] == nullptr) return false;
        if (!q4_slab_restore_cow_canonical(snap.k_cache[li], valid_tokens, k_row_bytes) ||
            !q4_slab_restore_cow_canonical(snap.v_cache[li], valid_tokens, k_row_bytes) ||
            !q4_slab_restore_cow_canonical(snap.k_scale[li], valid_tokens, s_row_bytes) ||
            !q4_slab_restore_cow_canonical(snap.v_scale[li], valid_tokens, s_row_bytes)) {
            return false;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int workers = std::max(
        1, std::min(std::max(1, threads), static_cast<int>(qsa_layers.size())));
    std::atomic<int> next{0};
    std::vector<std::exception_ptr> errors(qsa_layers.size());
    auto work = [&]() {
        for (;;) {
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= static_cast<int>(qsa_layers.size())) break;
            try {
                const int l = qsa_layers[static_cast<size_t>(i)];
                const size_t li = static_cast<size_t>(l);
                q4_slab_restore_pack_layer_from_cow(
                    cold[li], hkv, valid_tokens, snap.k_cache[li], snap.v_cache[li],
                    snap.k_scale[li], snap.v_scale[li]);
            } catch (...) {
                errors[static_cast<size_t>(i)] = std::current_exception();
            }
        }
    };
    if (workers <= 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(workers - 1));
        for (int t = 1; t < workers; ++t) {
            try {
                pool.emplace_back(work);
            } catch (...) {
                // Run with the workers that did start (caller thread still participates below).
                break;
            }
        }
        work();
        for (auto& th : pool) th.join();
    }
    for (const auto& e : errors) {
        if (e) std::rethrow_exception(e);
    }
    if (pack_blocks_out != nullptr) {
        *pack_blocks_out = static_cast<uint64_t>(ng) * static_cast<uint64_t>(qsa_layers.size());
    }
    if (pack_ms_out != nullptr) {
        *pack_ms_out = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    }
    return true;
}

}  // namespace xe2
