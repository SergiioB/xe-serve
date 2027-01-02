// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for post-decode slab snapshot unpacking (src/qwen4_slab_capture.hpp):
//   1. Packed cold blocks -> token-major Q4CowBuf layout matches baseline COW shape
//      (1024-token blocks, partial tail, block_bytes/total_bytes).
//   2. Byte-exact round-trip of linear K/V/scale rows through q4_slab_pack_block
//      and q4_slab_unpack_layer_to_cow, including partial 4-token groups and
//      rows beyond the valid tail (must be ignored).

#include "qwen4_slab_capture.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {
int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

std::vector<uint8_t> flatten_cow(const Q4CowBuf& cb) {
    std::vector<uint8_t> out;
    out.reserve(cb.total_bytes);
    for (const auto& blk : cb.blocks) {
        if (blk && !blk->empty()) out.insert(out.end(), blk->begin(), blk->end());
    }
    return out;
}

void test_roundtrip(int len, int max_seq, int hkv, uint32_t seed) {
    const int ng = (len + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    const size_t block_bytes = q4_slab_block_bytes(hkv);
    std::vector<uint8_t> cold((size_t)ng * block_bytes, 0xA5);

    // Synthetic token-major linear arrays (plain INT8 Hkv=2, head_dim=256, FP32 scales).
    const size_t k_row = (size_t)hkv * kQ4SlabHeadDim;
    const size_t s_row = (size_t)hkv * sizeof(float);
    std::vector<int8_t> k_lin((size_t)len * k_row);
    std::vector<int8_t> v_lin((size_t)len * k_row);
    std::vector<float> ks_lin((size_t)len * hkv);
    std::vector<float> vs_lin((size_t)len * hkv);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> fdist(0.001f, 0.2f);
    for (auto& x : k_lin) x = (int8_t)idist(rng);
    for (auto& x : v_lin) x = (int8_t)idist(rng);
    for (auto& x : ks_lin) x = fdist(rng);
    for (auto& x : vs_lin) x = fdist(rng);

    for (int g = 0; g < ng; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, len - tok0);
        q4_slab_pack_block(cold.data(), hkv, g, tok0, n,
                           k_lin.data(), v_lin.data(), ks_lin.data(), vs_lin.data(), (size_t)max_seq);
        // Rows beyond len in the partial tail block must not leak into the captured snapshot.
        for (int r = n; r < kQ4SlabBlockTokens; ++r) {
            uint8_t* blk = cold.data() + (size_t)g * block_bytes;
            for (int h = 0; h < hkv; ++h) {
                std::memset(blk + q4_slab_k_offset(hkv, r, h), 0x7F, kQ4SlabHeadDim);
                std::memset(blk + q4_slab_v_offset(hkv, r, h), 0x7F, kQ4SlabHeadDim);
                float poison = -999.0f;
                std::memcpy(blk + q4_slab_k_scale_offset(hkv, r, h), &poison, sizeof(float));
                std::memcpy(blk + q4_slab_v_scale_offset(hkv, r, h), &poison, sizeof(float));
            }
        }
    }

    Q4CowBuf kc, vc, ksc, vsc;
    q4_slab_unpack_layer_to_cow(cold.data(), len, max_seq, hkv, kQ4SlabHeadDim, kQ4SlabHeadDim,
                                sizeof(float), kc, vc, ksc, vsc);

    const size_t expect_blocks = (size_t)((len + Q4CowBuf::kBlockTokens - 1) / Q4CowBuf::kBlockTokens);
    CHECK(kc.blocks.size() == expect_blocks);
    CHECK(vc.blocks.size() == expect_blocks);
    CHECK(ksc.blocks.size() == expect_blocks);
    CHECK(vsc.blocks.size() == expect_blocks);
    CHECK(kc.block_bytes == (size_t)Q4CowBuf::kBlockTokens * k_row);
    CHECK(vc.block_bytes == (size_t)Q4CowBuf::kBlockTokens * k_row);
    CHECK(ksc.block_bytes == (size_t)Q4CowBuf::kBlockTokens * s_row);
    CHECK(vsc.block_bytes == (size_t)Q4CowBuf::kBlockTokens * s_row);
    CHECK(kc.total_bytes == (size_t)len * k_row);
    CHECK(vc.total_bytes == (size_t)len * k_row);
    CHECK(ksc.total_bytes == (size_t)len * s_row);
    CHECK(vsc.total_bytes == (size_t)len * s_row);

    for (size_t b = 0; b < expect_blocks; ++b) {
        const int tok0 = (int)b * Q4CowBuf::kBlockTokens;
        const int n = std::min(Q4CowBuf::kBlockTokens, len - tok0);
        CHECK(kc.blocks[b]->size() == (size_t)n * k_row);
        CHECK(vc.blocks[b]->size() == (size_t)n * k_row);
        CHECK(ksc.blocks[b]->size() == (size_t)n * s_row);
        CHECK(vsc.blocks[b]->size() == (size_t)n * s_row);
    }

    const auto k_flat = flatten_cow(kc);
    const auto v_flat = flatten_cow(vc);
    const auto ks_flat = flatten_cow(ksc);
    const auto vs_flat = flatten_cow(vsc);
    CHECK(k_flat.size() == k_lin.size() && std::memcmp(k_flat.data(), k_lin.data(), k_lin.size()) == 0);
    CHECK(v_flat.size() == v_lin.size() && std::memcmp(v_flat.data(), v_lin.data(), v_lin.size()) == 0);
    CHECK(ks_flat.size() == ks_lin.size() * sizeof(float) &&
          std::memcmp(ks_flat.data(), ks_lin.data(), ks_lin.size() * sizeof(float)) == 0);
    CHECK(vs_flat.size() == vs_lin.size() * sizeof(float) &&
          std::memcmp(vs_flat.data(), vs_lin.data(), vs_lin.size() * sizeof(float)) == 0);
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void test_guards() {
    std::vector<uint8_t> cold(q4_slab_block_bytes(2) * 2, 0);
    Q4CowBuf k, v, ks, vs;
    CHECK(throws([&] {
        q4_slab_unpack_layer_to_cow(nullptr, 4, 131072, 2, 256, 256, 4, k, v, ks, vs);
    }));
    CHECK(throws([&] {
        q4_slab_unpack_layer_to_cow(cold.data(), 0, 131072, 2, 256, 256, 4, k, v, ks, vs);
    }));
    CHECK(throws([&] {
        q4_slab_unpack_layer_to_cow(cold.data(), 9, 8, 2, 256, 256, 4, k, v, ks, vs);
    }));
    CHECK(throws([&] {
        q4_slab_unpack_layer_to_cow(cold.data(), 5, 4, 2, 256, 256, 4, k, v, ks, vs);
    }));
    CHECK(throws([&] {
        q4_slab_unpack_layer_to_cow(cold.data(), 4, 131072, 2, 512, 512, 4, k, v, ks, vs);
    }));
    CHECK(throws([&] {
        q4_slab_unpack_layer_to_cow(cold.data(), 4, 131072, 2, 256, 256, 2, k, v, ks, vs);
    }));
}
} // namespace

int main() {
    const int lens[] = {1, 2, 3, 4, 5, 6, 7, 8, 1023, 1024, 1025, 2051, 4097};
    uint32_t seed = 1234;
    for (int len : lens) test_roundtrip(len, 131072, 2, seed++);
    // Larger boundary case: 130048 + partial tail crosses 127 full 1024-token COW blocks.
    test_roundtrip(130347, 131072, 2, seed++);
    test_guards();
    std::printf("test_qwen4_slab_capture_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
