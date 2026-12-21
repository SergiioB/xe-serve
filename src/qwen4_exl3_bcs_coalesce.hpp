// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure host helpers for coalescing per-expert EXL3 BCS H2D copies (9 -> 1 copy command per missed expert).
// Zero Level-Zero or OpenCL dependencies so CPU unit tests verify exact offsets, alignment, and command counts.

#include "qwen4_exl3.hpp"
#include "qwen4_exl3_lm_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace xe2 {

struct Q4BcsExpertCopy {
    size_t dst_off = 0;      // offset in stage buffer (to_stage == true) or 0 in per-tensor slab (to_stage == false)
    size_t src_off = 0;      // byte offset relative to source base pointer
    size_t bytes = 0;        // transfer length in bytes
    int tensor_idx = -1;     // [0..8] for per-tensor copies, -1 for a coalesced whole-expert copy
    bool to_stage = false;   // true = copy into GPU staging slot; false = direct into per-tensor VRAM slab
};

// Matches env_flag_on() semantics: enabled unless XE_NO_COALESCE_BCS_H2D is set to a truthy value ("1", "true", etc.).
inline bool q4_exl3_coalesce_bcs_enabled(const char* no_coalesce_env) noexcept {
    if (!no_coalesce_env || !*no_coalesce_env) return true;
    return std::strcmp(no_coalesce_env, "0") == 0 ||
           std::strcmp(no_coalesce_env, "false") == 0 ||
           std::strcmp(no_coalesce_env, "FALSE") == 0 ||
           std::strcmp(no_coalesce_env, "no") == 0 ||
           std::strcmp(no_coalesce_env, "NO") == 0;
}

// Exact byte span covering tensors [0..8] inside a packed EXL3 expert record (excludes trailing 4 KiB padding).
inline size_t q4_exl3_packed_span_bytes(const Exl3MoeExpertLayout& lay) {
    size_t prev_end = 0;
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        const size_t off = lay.sub_off[(size_t)t];
        const size_t nb = lay.tensor_bytes[(size_t)t];
        if (nb == 0 || (off & (kExl3SubAlign - 1u)) != 0) {
            throw std::runtime_error("Fail-closed: invalid EXL3 packed tensor offset/size alignment");
        }
        if (off < prev_end) {
            throw std::runtime_error("Fail-closed: EXL3 packed tensor offsets must be non-overlapping and sorted");
        }
        prev_end = off + nb;
    }
    if (prev_end == 0 || prev_end > lay.rec_bytes) {
        throw std::runtime_error("Fail-closed: EXL3 packed span exceeds record size");
    }
    return prev_end;
}

// Returns true iff all 9 tensor pointers reside contiguously inside one packed expert record at lay.sub_off[0..8].
inline bool q4_exl3_packed_ptrs_contiguous(const uint8_t* const* ptrs, size_t n_tensors,
                                           const Exl3MoeExpertLayout& lay) noexcept {
    if (!ptrs || n_tensors != (size_t)kExl3MoeTensorsPerLayer || !ptrs[0]) return false;
    const uint8_t* base = ptrs[0];
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        if (ptrs[(size_t)t] != base + lay.sub_off[(size_t)t]) return false;
    }
    return true;
}

// Plans BCS H2D copy command(s) for one packed EXL3 expert (XEPK Tier-2 or AoS full-mirror).
// Emits 1 coalesced copy when coalesce_enabled && ptrs are contiguous at lay.sub_off[t]; else 9 per-tensor copies.
inline std::vector<Q4BcsExpertCopy> q4_exl3_plan_packed_bcs_copies(const Exl3MoeExpertLayout& lay,
                                                                   const uint8_t* const* src_ptrs,
                                                                   size_t n_tensors,
                                                                   bool coalesce_enabled) {
    if (n_tensors != (size_t)kExl3MoeTensorsPerLayer) {
        throw std::runtime_error("Fail-closed: EXL3 MoE expert expects 9 tensors");
    }
    std::vector<Q4BcsExpertCopy> cmds;
    const bool can_coalesce = coalesce_enabled &&
                              (src_ptrs == nullptr || q4_exl3_packed_ptrs_contiguous(src_ptrs, n_tensors, lay));
    if (can_coalesce) {
        cmds.push_back({0u, 0u, q4_exl3_packed_span_bytes(lay), -1, true});
        return cmds;
    }
    cmds.reserve(kExl3MoeTensorsPerLayer);
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        cmds.push_back({0u, 0u, lay.tensor_bytes[(size_t)t], t, false});
    }
    return cmds;
}

// Plans BCS H2D copy command(s) for one raw-safetensors EXL3 expert.
// Contiguous raw spans emit 1 copy command (stripping O_DIRECT skew); non-contiguous falls back to 9 part copies.
inline std::vector<Q4BcsExpertCopy> q4_exl3_plan_raw_bcs_copies(const Exl3MoeExpertLayout& lay,
                                                                const Q4Exl3RawExpertDesc& desc) {
    std::vector<Q4BcsExpertCopy> cmds;
    if (desc.contiguous) {
        const size_t skew = static_cast<size_t>(desc.span_off % kQ4Exl3RawAlign);
        cmds.push_back({0u, skew, static_cast<size_t>(desc.span_bytes) + kQ4Exl3RawTailPad, -1, true});
        return cmds;
    }
    cmds.reserve(kExl3MoeTensorsPerLayer);
    size_t roff = 0;
    for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
        const size_t skew = static_cast<size_t>(desc.part_off[(size_t)t] % kQ4Exl3RawAlign);
        const size_t nb = lay.tensor_bytes[(size_t)t];
        cmds.push_back({lay.sub_off[(size_t)t], roff + skew, nb, t, true});
        roff += q4_align_up_sz(skew + nb + kQ4Exl3RawTailPad, kQ4Exl3RawAlign);
    }
    return cmds;
}

} // namespace xe2
