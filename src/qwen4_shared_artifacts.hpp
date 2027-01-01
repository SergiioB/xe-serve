// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Handoff-owned host artifacts shared across baseline/slab engine swaps:
//   - pinned routed-expert MoE mirror pointers,
//   - packed INT8 weight artifacts (runtime row-INT8 VNNI lm_head, DG2 SG8 group-32 INT8 VNNI HC),
//   - host PLE n-gram table + BF16 embed_tokens,
//   - streamed dense weight raw cache.
#include "qwen4_ple_table.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

// Handoff-owned pinned host mirror of routed experts (one entry per model layer/tensor, expert-major).
// Shared across baseline/slab engine swaps so neither engine rebuilds the 12.3 GiB mirror or re-reads it from disk.
struct Q4MoeSharedMirrorTensor {
    std::string name;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
};
struct Q4MoeSharedMirror {
    std::vector<std::vector<Q4MoeSharedMirrorTensor>> layers; // indexed by absolute model layer
    bool empty() const noexcept { return layers.empty(); }
    const Q4MoeSharedMirrorTensor* find(int layer, const std::string& name) const {
        if (layer < 0 || (size_t)layer >= layers.size()) return nullptr;
        for (const auto& t : layers[(size_t)layer]) if (t.name == name) return &t;
        return nullptr;
    }
    void set(int layer, const std::string& name, uint8_t* ptr, size_t bytes) {
        if (layer < 0) return;
        if ((size_t)layer >= layers.size()) layers.resize((size_t)layer + 1);
        for (auto& t : layers[(size_t)layer]) {
            if (t.name == name) { t.ptr = ptr; t.bytes = bytes; return; }
        }
        layers[(size_t)layer].push_back({name, ptr, bytes});
    }
    uint64_t total_bytes() const {
        uint64_t n = 0;
        for (const auto& l : layers) for (const auto& t : l) n += t.bytes;
        return n;
    }
};

// Packed INT8 weight artifacts: kind 1 = runtime row-INT8 VNNI (lm_head), kind 2 = DG2 SG8 group-32 INT8 VNNI (HC).
struct Q4SharedPackedI8 {
    int kind = 0;
    int K = 0, N = 0;
    std::vector<uint32_t> q_words;
    std::vector<uint16_t> s_u16;
    std::vector<float> s_f32;
    uint64_t bytes() const {
        return (uint64_t)q_words.size() * 4 + (uint64_t)s_u16.size() * 2 + (uint64_t)s_f32.size() * 4;
    }
};
struct Q4SharedHostArtifacts {
    std::unordered_map<std::string, Q4SharedPackedI8> packed_i8;
    std::shared_ptr<Qwen4PleTable> ngram;
    bool ngram_loaded = false;
    std::shared_ptr<std::vector<uint16_t>> embed_tokens;
    std::unordered_map<uint64_t, std::vector<uint8_t>> dense_raw;
    const Q4SharedPackedI8* find(const std::string& key, int kind, int K, int N) const {
        auto it = packed_i8.find(key);
        if (it == packed_i8.end()) return nullptr;
        const auto& e = it->second;
        if (e.kind != kind || e.K != K || e.N != N) return nullptr;
        return &e;
    }
    uint64_t total_bytes() const {
        uint64_t n = 0;
        for (const auto& kv : packed_i8) n += kv.second.bytes();
        return n;
    }
};

}  // namespace xe2
