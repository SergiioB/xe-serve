// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Raw per-expert EXL3 safetensors metadata and helpers (bypass .xepk files when XE_EXL3_USE_XEPK != 1).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace xe2 {

struct MoeRawPart {
    uint32_t file = 0;
    uint64_t off = 0;
    size_t bytes = 0;
    size_t region_off = 0;
};

struct MoeRawExpert {
    uint32_t file_idx = 0;
    uint64_t span_off = 0;
    uint32_t span_bytes = 0;
    bool contiguous = false;
    std::vector<MoeRawPart> parts;
};

inline size_t moe_raw_validate_and_max_slot(const std::vector<std::vector<MoeRawExpert>>& raw,
                                            size_t num_layers, int E, bool has_packed, size_t io_align) {
    if (has_packed || raw.size() != num_layers) {
        throw std::invalid_argument("MoeTierStore: invalid raw_experts config");
    }
    auto align_up = [io_align](size_t n) { return (n + io_align - 1) & ~(io_align - 1); };
    size_t max_slot = 0;
    for (size_t l = 0; l < num_layers; ++l) {
        if ((int)raw[l].size() != E) {
            throw std::invalid_argument("MoeTierStore: raw_experts expert count mismatch");
        }
        for (const auto& rx : raw[l]) {
            if (rx.parts.empty()) {
                throw std::invalid_argument("MoeTierStore: empty raw expert parts");
            }
            if (rx.contiguous) {
                max_slot = std::max(max_slot, align_up((size_t)(rx.span_off % io_align) + rx.span_bytes + 16u));
            } else {
                for (const auto& p : rx.parts) {
                    max_slot = std::max(max_slot, p.region_off + align_up((size_t)(p.off % io_align) + p.bytes + 16u));
                }
            }
        }
    }
    return max_slot;
}

inline void moe_raw_check_shards(const std::vector<std::vector<MoeRawExpert>>& raw, size_t num_shards) {
    for (const auto& rl : raw) {
        for (const auto& rx : rl) {
            if (rx.file_idx >= num_shards) {
                throw std::invalid_argument("MoeTierStore: raw expert names an unknown shard");
            }
            for (const auto& p : rx.parts) {
                if (p.file >= num_shards) {
                    throw std::invalid_argument("MoeTierStore: raw part names an unknown shard");
                }
            }
        }
    }
}

} // namespace xe2
