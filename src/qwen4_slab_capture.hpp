// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only inverse mapping for post-decode slab snapshot capture:
// unpack the packed cold-store blocks ([group][q4_slab_block_bytes]) for tokens
// [0..len) into the baseline token-major Q4CowBuf layout (1024-token blocks).
// No Level-Zero dependency: shared by the engine and the CPU capture test.

#include "qwen4_prefix_cache.hpp"
#include "qwen4_slab_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace xe2 {

// Build token-major COW buffers k/v/k_scale/v_scale for one QSA layer from
// its packed pinned cold-store layer base. Only tokens [0..len) are read, so
// rows of a partial tail block beyond `len` are ignored. The COW block shape
// (block_bytes = 1024 tokens, last block partial) matches capture_rank_snapshot.
inline void q4_slab_unpack_layer_to_cow(
        const uint8_t* cold_layer, int len, int max_seq, int hkv,
        size_t k_row_bytes, size_t v_row_bytes, size_t scale_row_bytes,
        Q4CowBuf& k_out, Q4CowBuf& v_out, Q4CowBuf& k_scale_out, Q4CowBuf& v_scale_out) {
    if (cold_layer == nullptr)
        throw std::runtime_error("Fail-closed: slab capture cold layer pointer is null");
    if (len <= 0 || max_seq <= 0 || len > max_seq)
        throw std::runtime_error("Fail-closed: slab capture len out of range (len=" + std::to_string(len) +
                                 ", max_seq=" + std::to_string(max_seq) + ")");
    if (hkv <= 0)
        throw std::runtime_error("Fail-closed: slab capture invalid Hkv");
    // k_row_bytes/v_row_bytes/scale_row_bytes are per-head row sizes, matching k_row().data etc.
    if (k_row_bytes != (size_t)kQ4SlabHeadDim || v_row_bytes != (size_t)kQ4SlabHeadDim ||
        scale_row_bytes != sizeof(float)) {
        throw std::runtime_error("Fail-closed: slab capture layout is not plain INT8 Hkv/head_dim layout");
    }
    const int ng = (len + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    const int max_groups = (max_seq + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    if (ng > max_groups)
        throw std::runtime_error("Fail-closed: slab capture group count exceeds max_seq");
    const size_t block_bytes = q4_slab_block_bytes(hkv);
    const size_t k_token_row = (size_t)hkv * k_row_bytes;
    const size_t v_token_row = (size_t)hkv * v_row_bytes;
    const size_t s_token_row = (size_t)hkv * scale_row_bytes;

    const size_t k_total = (size_t)len * k_token_row;
    const size_t v_total = (size_t)len * v_token_row;
    const size_t s_total = (size_t)len * s_token_row;
    const size_t k_block_bytes = (size_t)Q4CowBuf::kBlockTokens * k_token_row;
    const size_t v_block_bytes = (size_t)Q4CowBuf::kBlockTokens * v_token_row;
    const size_t s_block_bytes = (size_t)Q4CowBuf::kBlockTokens * s_token_row;

    auto init_cow = [](Q4CowBuf& dst, size_t total, size_t blk) {
        dst.clear();
        dst.total_bytes = total;
        dst.block_bytes = blk;
        dst.blocks.reserve((total + blk - 1) / blk);
    };
    init_cow(k_out, k_total, k_block_bytes);
    init_cow(v_out, v_total, v_block_bytes);
    init_cow(k_scale_out, s_total, s_block_bytes);
    init_cow(v_scale_out, s_total, s_block_bytes);

    for (int tok0 = 0; tok0 < len; tok0 += Q4CowBuf::kBlockTokens) {
        const int ntok = std::min(Q4CowBuf::kBlockTokens, len - tok0);
        auto kb = std::make_shared<Q4PageBytes>((size_t)ntok * k_token_row);
        auto vb = std::make_shared<Q4PageBytes>((size_t)ntok * v_token_row);
        auto ksb = std::make_shared<Q4PageBytes>((size_t)ntok * s_token_row);
        auto vsb = std::make_shared<Q4PageBytes>((size_t)ntok * s_token_row);
        uint8_t* kp = kb->data();
        uint8_t* vp = vb->data();
        uint8_t* ksp = ksb->data();
        uint8_t* vsp = vsb->data();
        for (int r = 0; r < ntok; ++r) {
            const int tok = tok0 + r;
            const int group = tok / kQ4SlabBlockTokens;
            const int local = tok % kQ4SlabBlockTokens;
            if (group < 0 || group >= ng)
                throw std::runtime_error("Fail-closed: slab capture token group out of range");
            const uint8_t* blk = cold_layer + (size_t)group * block_bytes;
            q4_slab_read_token(blk, hkv, 0, local,
                               reinterpret_cast<int8_t*>(kp + (size_t)r * k_token_row),
                               reinterpret_cast<int8_t*>(vp + (size_t)r * v_token_row),
                               reinterpret_cast<float*>(ksp + (size_t)r * s_token_row),
                               reinterpret_cast<float*>(vsp + (size_t)r * s_token_row));
        }
        k_out.blocks.emplace_back(std::move(kb));
        v_out.blocks.emplace_back(std::move(vb));
        k_scale_out.blocks.emplace_back(std::move(ksb));
        v_scale_out.blocks.emplace_back(std::move(vsb));
    }
}

} // namespace xe2
