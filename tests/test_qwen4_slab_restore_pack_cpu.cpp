// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for opt-in fast slab snapshot restore packing (src/qwen4_slab_restore.hpp):
//   1. Strict env parsing / fail-closed combinations.
//   2. Byte-exact parity against the legacy flatten + q4_slab_pack_block path across lengths,
//      partial 4-token tails, multiple QSA layers and thread counts (tail poison preserved).
//   3. Non-canonical COW layouts reject with no cold-store writes (caller falls back safely).

#include "qwen4_slab_restore.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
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

template <class F>
bool throws_containing(F&& f, const std::string& needle) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

Q4CowBuf make_canonical_cow(const std::vector<uint8_t>& flat, int valid_tokens, size_t row_bytes) {
    Q4CowBuf cb;
    cb.total_bytes = flat.size();
    cb.block_bytes = static_cast<size_t>(Q4CowBuf::kBlockTokens) * row_bytes;
    const size_t nblocks =
        (static_cast<size_t>(valid_tokens) + static_cast<size_t>(Q4CowBuf::kBlockTokens) - 1) /
        static_cast<size_t>(Q4CowBuf::kBlockTokens);
    size_t off = 0;
    for (size_t b = 0; b < nblocks; ++b) {
        const size_t tok0 = b * static_cast<size_t>(Q4CowBuf::kBlockTokens);
        const size_t ntok = std::min(static_cast<size_t>(Q4CowBuf::kBlockTokens),
                                     static_cast<size_t>(valid_tokens) - tok0);
        const size_t len = ntok * row_bytes;
        auto blk = std::make_shared<Q4PageBytes>(len);
        if (len != 0) std::memcpy(blk->data(), flat.data() + off, len);
        cb.blocks.push_back(std::move(blk));
        off += len;
    }
    return cb;
}

void test_env_parser() {
    auto def = q4_slab_resolve_restore_pack_env(nullptr, nullptr);
    CHECK(!def.fast_pack);
    CHECK(def.threads == kQ4SlabRestorePackThreadsDefault);
    CHECK(!q4_slab_resolve_restore_pack_env("0", nullptr).fast_pack);
    CHECK(!q4_slab_resolve_restore_pack_env("0", "").fast_pack);
    auto on = q4_slab_resolve_restore_pack_env("1", nullptr);
    CHECK(on.fast_pack && on.threads == kQ4SlabRestorePackThreadsDefault);
    auto on8 = q4_slab_resolve_restore_pack_env("1", "8");
    CHECK(on8.fast_pack && on8.threads == 8);
    CHECK(q4_slab_resolve_restore_pack_env("1", "1").threads == 1);
    CHECK(q4_slab_resolve_restore_pack_env("1", "16").threads == 16);
    CHECK(throws_containing([] { q4_slab_resolve_restore_pack_env("true", nullptr); }, "must be 0 or 1"));
    CHECK(throws_containing([] { q4_slab_resolve_restore_pack_env("2", nullptr); }, "must be 0 or 1"));
    CHECK(throws_containing([] { q4_slab_resolve_restore_pack_env("1", "0"); }, "integer in [1, 16]"));
    CHECK(throws_containing([] { q4_slab_resolve_restore_pack_env("1", "17"); }, "integer in [1, 16]"));
    CHECK(throws_containing([] { q4_slab_resolve_restore_pack_env("1", "abc"); }, "integer in [1, 16]"));
    CHECK(throws_containing([] { q4_slab_resolve_restore_pack_env("1", " 4"); }, "integer in [1, 16]"));
    CHECK(throws_containing([] { q4_slab_resolve_restore_pack_env("0", "4"); }, "requires XE_KV_SLAB_RESTORE_FAST_PACK=1"));
    CHECK(throws_containing([] { q4_slab_resolve_restore_pack_env(nullptr, "4"); }, "requires XE_KV_SLAB_RESTORE_FAST_PACK=1"));
}

void fill_layer_linear(int valid, int hkv, uint32_t seed, std::vector<int8_t>& k,
                       std::vector<int8_t>& v, std::vector<float>& ks, std::vector<float>& vs) {
    const size_t row = static_cast<size_t>(hkv) * kQ4SlabHeadDim;
    const size_t srow = static_cast<size_t>(hkv);
    k.resize(static_cast<size_t>(valid) * row);
    v.resize(static_cast<size_t>(valid) * row);
    ks.resize(static_cast<size_t>(valid) * srow);
    vs.resize(static_cast<size_t>(valid) * srow);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> fdist(0.001f, 0.25f);
    for (auto& x : k) x = static_cast<int8_t>(idist(rng));
    for (auto& x : v) x = static_cast<int8_t>(idist(rng));
    for (auto& x : ks) x = fdist(rng);
    for (auto& x : vs) x = fdist(rng);
}

void test_fast_pack_matches_reference(int valid, int hkv, int threads) {
    const int num_layers = 5;
    const std::vector<int> qsa_layers = {1, 3, 4};
    const int ng = (valid + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    const size_t block = q4_slab_block_bytes(hkv);
    const size_t k_row = static_cast<size_t>(hkv) * kQ4SlabHeadDim;
    const size_t s_row = static_cast<size_t>(hkv) * sizeof(float);

    Q4RankSnapshot snap;
    snap.len = valid;
    snap.k_cache.resize(num_layers);
    snap.v_cache.resize(num_layers);
    snap.k_scale.resize(num_layers);
    snap.v_scale.resize(num_layers);
    std::vector<std::vector<int8_t>> k_lin(num_layers), v_lin(num_layers);
    std::vector<std::vector<float>> ks_lin(num_layers), vs_lin(num_layers);
    for (int l : qsa_layers) {
        fill_layer_linear(valid, hkv, 1234u + static_cast<uint32_t>(l * 97 + valid), k_lin[l],
                          v_lin[l], ks_lin[l], vs_lin[l]);
        const std::vector<uint8_t> kb(k_lin[l].begin(), k_lin[l].end());
        const std::vector<uint8_t> vb(v_lin[l].begin(), v_lin[l].end());
        const std::vector<uint8_t> ksb(reinterpret_cast<const uint8_t*>(ks_lin[l].data()),
                                       reinterpret_cast<const uint8_t*>(ks_lin[l].data()) +
                                           ks_lin[l].size() * sizeof(float));
        const std::vector<uint8_t> vsb(reinterpret_cast<const uint8_t*>(vs_lin[l].data()),
                                       reinterpret_cast<const uint8_t*>(vs_lin[l].data()) +
                                           vs_lin[l].size() * sizeof(float));
        snap.k_cache[l] = make_canonical_cow(kb, valid, k_row);
        snap.v_cache[l] = make_canonical_cow(vb, valid, k_row);
        snap.k_scale[l] = make_canonical_cow(ksb, valid, s_row);
        snap.v_scale[l] = make_canonical_cow(vsb, valid, s_row);
    }

    std::vector<std::vector<uint8_t>> ref(num_layers), fast(num_layers);
    std::vector<uint8_t*> ref_ptrs(num_layers, nullptr), fast_ptrs(num_layers, nullptr);
    for (int l : qsa_layers) {
        ref[l].assign(static_cast<size_t>(ng) * block, 0xA5);
        fast[l].assign(static_cast<size_t>(ng) * block, 0xA5);
        ref_ptrs[l] = ref[l].data();
        fast_ptrs[l] = fast[l].data();
        // Legacy reference: flatten canonical COW blocks, then pack with q4_slab_pack_block.
        std::vector<uint8_t> kflat(static_cast<size_t>(valid) * k_row);
        std::vector<uint8_t> vflat(static_cast<size_t>(valid) * k_row);
        std::vector<uint8_t> ksflat(static_cast<size_t>(valid) * s_row);
        std::vector<uint8_t> vsflat(static_cast<size_t>(valid) * s_row);
        auto flatten = [](const Q4CowBuf& cb, std::vector<uint8_t>& dst) {
            size_t off = 0;
            for (const auto& blk : cb.blocks) {
                if (!blk || blk->empty()) continue;
                std::memcpy(dst.data() + off, blk->data(), blk->size());
                off += blk->size();
            }
        };
        flatten(snap.k_cache[l], kflat);
        flatten(snap.v_cache[l], vflat);
        flatten(snap.k_scale[l], ksflat);
        flatten(snap.v_scale[l], vsflat);
        for (int g = 0; g < ng; ++g) {
            const int tok0 = g * kQ4SlabBlockTokens;
            const int n = std::min(kQ4SlabBlockTokens, valid - tok0);
            q4_slab_pack_block(ref[l].data(), hkv, g, tok0, n,
                               reinterpret_cast<const int8_t*>(kflat.data()),
                               reinterpret_cast<const int8_t*>(vflat.data()),
                               reinterpret_cast<const float*>(ksflat.data()),
                               reinterpret_cast<const float*>(vsflat.data()),
                               static_cast<size_t>(valid));
        }
    }

    uint64_t blocks = 0;
    double ms = -1.0;
    CHECK(q4_slab_fast_pack_snapshot_layers(snap, qsa_layers, fast_ptrs, hkv, valid, valid, threads,
                                            &blocks, &ms));
    CHECK(blocks == static_cast<uint64_t>(ng) * qsa_layers.size());
    CHECK(ms >= 0.0);
    for (int l : qsa_layers) {
        CHECK(ref[l].size() == fast[l].size());
        CHECK(std::memcmp(ref[l].data(), fast[l].data(), ref[l].size()) == 0);
    }
    // Untouched non-QSA layer pointers must remain unread/unwritten.
    CHECK(fast_ptrs[0] == nullptr && fast_ptrs[2] == nullptr);
}

void test_fast_pack_rejects_noncanonical() {
    const int valid = 1025;
    const int hkv = 2;
    const int ng = (valid + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    const size_t block = q4_slab_block_bytes(hkv);
    const size_t k_row = static_cast<size_t>(hkv) * kQ4SlabHeadDim;
    const size_t s_row = static_cast<size_t>(hkv) * sizeof(float);

    Q4RankSnapshot snap;
    snap.len = valid;
    snap.k_cache.resize(3);
    snap.v_cache.resize(3);
    snap.k_scale.resize(3);
    snap.v_scale.resize(3);
    std::vector<int8_t> k, v;
    std::vector<float> ks, vs;
    fill_layer_linear(valid, hkv, 7u, k, v, ks, vs);
    const std::vector<uint8_t> kb(k.begin(), k.end());
    const std::vector<uint8_t> vb(v.begin(), v.end());
    const std::vector<uint8_t> ksb(reinterpret_cast<const uint8_t*>(ks.data()),
                                   reinterpret_cast<const uint8_t*>(ks.data()) + ks.size() * sizeof(float));
    const std::vector<uint8_t> vsb(reinterpret_cast<const uint8_t*>(vs.data()),
                                   reinterpret_cast<const uint8_t*>(vs.data()) + vs.size() * sizeof(float));
    for (int l = 0; l < 3; ++l) {
        snap.k_cache[l] = make_canonical_cow(kb, valid, k_row);
        snap.v_cache[l] = make_canonical_cow(vb, valid, k_row);
        snap.k_scale[l] = make_canonical_cow(ksb, valid, s_row);
        snap.v_scale[l] = make_canonical_cow(vsb, valid, s_row);
    }
    // Layer 0 is canonical; layer 2 has a wrong block split. No byte may be written to either.
    snap.k_cache[2] = make_canonical_cow(kb, 1024, k_row);
    snap.k_cache[2].total_bytes = snap.k_cache[0].total_bytes;
    const std::vector<int> qsa_layers = {0, 2};
    std::vector<std::vector<uint8_t>> cold(3);
    std::vector<uint8_t*> ptrs(3, nullptr);
    for (int l : qsa_layers) {
        cold[l].assign(static_cast<size_t>(ng) * block, 0x5A);
        ptrs[l] = cold[l].data();
    }
    uint64_t blocks = 123;
    double ms = -1.0;
    CHECK(!q4_slab_fast_pack_snapshot_layers(snap, qsa_layers, ptrs, hkv, valid, valid, 4, &blocks, &ms));
    CHECK(blocks == 123 && ms < 0.0);
    for (int l : qsa_layers) {
        bool untouched = true;
        for (uint8_t b : cold[l]) untouched = untouched && (b == 0x5A);
        CHECK(untouched);
    }
    // Missing cold pointer / geometry bounds also reject before writes.
    ptrs[2] = nullptr;
    CHECK(!q4_slab_fast_pack_snapshot_layers(snap, {0, 2}, ptrs, hkv, valid, valid, 4));
    ptrs[2] = cold[2].data();
    CHECK(!q4_slab_fast_pack_snapshot_layers(snap, {0, 2}, ptrs, hkv, valid, valid - 1, 4));
    CHECK(!q4_slab_fast_pack_snapshot_layers(snap, {0, 2}, ptrs, 0, valid, valid, 4));
}

}  // namespace

int main() {
    test_env_parser();
    for (int len : {1, 3, 4, 5, 1023, 1024, 1025, 2051}) {
        test_fast_pack_matches_reference(len, 2, 1);
        test_fast_pack_matches_reference(len, 2, 4);
        test_fast_pack_matches_reference(len, 1, 3);
    }
    test_fast_pack_rejects_noncanonical();
    std::printf("test_qwen4_slab_restore_pack_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
