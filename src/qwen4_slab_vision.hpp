// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only planning helpers for Qwen4 native vision (images/documents, mRoPE)
// on the in-process long-context slab stack. No Level-Zero dependency: shared
// with the CPU tests.

#include "qwen4_prefix_cache.hpp"
#include "qwen4_vision_residency.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace xe2 {

// Slab all256 residency leaves ~0.46 GiB VRAM headroom. Vision weights kept in
// VRAM (--vision-residency vram) need ~1 GiB; host-RAM residency keeps the
// weights in pinned host RAM and only reserves the transient of one encode.
// Returns an empty string when the configuration is acceptable.
inline std::string q4_slab_vision_residency_error(bool vision_enabled, VisionWeightResidency residency) {
    if (!vision_enabled) return {};
    if (residency != VisionWeightResidency::HostRam) {
        return "vision on the slab stack requires --vision-residency ram "
               "(vram residency keeps ~1 GiB of vision weights in VRAM, which does not fit the "
               "all256 slab headroom). Pass --vision-residency ram or --no-vision";
    }
    return {};
}

// The main startup path already added vision_reserve_bytes to moe_cache.reserve_bytes.
// The in-process handoff splits it back out so only the baseline prefill engine
// reserves the vision transient; the slab decode engine keeps its all256 graph
// replay headroom unchanged.
inline uint64_t q4_slab_vision_strip_main_moe_reserve(uint64_t reserve_with_vision, uint64_t vision_reserve,
                                                      bool vision_reserve_was_added) {
    if (!vision_reserve_was_added || vision_reserve == 0) return reserve_with_vision;
    if (reserve_with_vision < vision_reserve) {
        throw std::runtime_error("Fail-closed: slab vision MOE reserve underflow (reserve=" +
                                 std::to_string(reserve_with_vision) + " < vision_reserve=" +
                                 std::to_string(vision_reserve) + ")");
    }
    return reserve_with_vision - vision_reserve;
}

inline uint64_t q4_slab_vision_engine_moe_reserve(uint64_t base_without_vision, uint64_t vision_reserve,
                                                  bool slab_engine) {
    if (slab_engine || vision_reserve == 0) return base_without_vision;
    if (base_without_vision > std::numeric_limits<uint64_t>::max() - vision_reserve) {
        throw std::runtime_error("Fail-closed: slab vision MOE reserve overflow");
    }
    return base_without_vision + vision_reserve;
}

inline bool q4_slab_vision_keys_equal(std::span<const Qwen4ImageKey> a,
                                      std::span<const Qwen4ImageKey> b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] == b[i])) return false;
    }
    return true;
}

// True when every image token span ends at or before `prefix_tokens`, i.e. the
// live slab KV already contains all image-pad positions and a text-only suffix
// can be ingested without re-encoding any image.
inline bool q4_slab_vision_images_covered(std::span<const Qwen4ImageKey> keys, int prefix_tokens) {
    if (prefix_tokens < 0) return false;
    for (const auto& key : keys) {
        if (key.prompt_pos < 0 || key.num_tokens <= 0) return false;
        if (static_cast<long long>(key.prompt_pos) + static_cast<long long>(key.num_tokens) >
            static_cast<long long>(prefix_tokens)) {
            return false;
        }
    }
    return true;
}

// Whether a strict live prefix extension may use the slab M=1 suffix path with
// the request's vision metadata. A vision state may only be extended by a
// request whose image keys match exactly and whose images already lie inside
// the live prefix. A text-only state accepts only a text-only request; a
// request adding/changing an image must go through baseline prefill with a new
// vision context.
inline bool q4_slab_vision_live_suffix_eligible(
        bool tokens_strict_prefix,
        bool active_vision_valid,
        std::span<const Qwen4ImageKey> active_keys,
        bool request_has_vision,
        std::span<const Qwen4ImageKey> request_keys,
        int live_prefix) {
    if (!tokens_strict_prefix || live_prefix <= 0) return false;
    if (active_vision_valid) {
        if (active_keys.empty()) return false;
        if (request_has_vision) {
            if (request_keys.empty()) return false;
            if (!q4_slab_vision_keys_equal(active_keys, request_keys)) return false;
            return q4_slab_vision_images_covered(request_keys, live_prefix);
        }
        // Text-only continuation of an active vision state (no new images): the already
        // encoded images must lie inside the live prefix, and the suffix is text-only.
        if (!request_keys.empty()) return false;
        return q4_slab_vision_images_covered(active_keys, live_prefix);
    }
    if (request_has_vision) return false;
    if (!active_keys.empty() || !request_keys.empty()) return false;
    return true;
}

// Vision snapshot cache eligibility (host-only, shared with CPU tests):
//   - exact: cached and request image keys are identical and every image span lies
//     within the prompt (so no new/changed image can be restored under a stale key).
//   - prefix: candidate tokens are a strict prefix of the request (prefix < n_prompt),
//     cached image keys equal all request image keys, and every image is fully
//     contained in the cached prefix (no image span crosses/after the boundary).
inline bool q4_slab_vision_cache_exact_eligible(std::span<const Qwen4ImageKey> cached_images,
                                                std::span<const Qwen4ImageKey> request_images,
                                                int n_prompt) {
    if (n_prompt <= 0 || request_images.empty()) return false;
    if (!q4_slab_vision_keys_equal(cached_images, request_images)) return false;
    return q4_slab_vision_images_covered(request_images, n_prompt);
}

inline bool q4_slab_vision_cache_prefix_eligible(std::span<const Qwen4ImageKey> cached_images,
                                                 std::span<const Qwen4ImageKey> request_images,
                                                 int prefix_len, int n_prompt) {
    if (prefix_len <= 0 || prefix_len >= n_prompt) return false;
    if (request_images.empty()) return false;
    if (!q4_slab_vision_keys_equal(cached_images, request_images)) return false;
    return q4_slab_vision_images_covered(request_images, prefix_len);
}

inline int q4_slab_mrope_pool_prev_pos(int pos0) {
    if (pos0 < 0) {
        throw std::runtime_error("Fail-closed: mRoPE previous position must be non-negative");
    }
    return pos0 & ~3;
}

// The indexer's compressed-key pool kernel needs the (T,H,W) coordinates of the
// 4-token group preceding/containing pos0. The recorded slab graph reads these
// coordinates from a device pointer updated by H2D each step.
template <class VisionCtx>
inline std::array<int, 3> q4_slab_mrope_pool_prev_coords(const VisionCtx& ctx, int pos0) {
    return ctx.rotary_position(q4_slab_mrope_pool_prev_pos(pos0));
}

// Extends a stored active-vision context to a longer prompt for a text-only suffix
// continuation. Positions already covered keep their coordinates; appended text
// positions are derived from the stored decode tail / mrope_delta. The returned
// context has no embedding pointers and a fresh decode tail (the engine recomputes
// it from the new pos_t length in set_vision_context()).
template <class VisionCtx>
inline VisionCtx q4_slab_vision_extend_context(const VisionCtx& old_ctx, int n_prompt) {
    if (n_prompt < 0) {
        throw std::runtime_error("Fail-closed: vision context extension target length is negative");
    }
    if (old_ctx.pos_h.size() != old_ctx.pos_t.size() || old_ctx.pos_w.size() != old_ctx.pos_t.size()) {
        throw std::runtime_error("Fail-closed: active vision context coordinate vectors disagree");
    }
    if ((int)old_ctx.pos_t.size() > n_prompt) {
        throw std::runtime_error("Fail-closed: vision context extension target is shorter than stored prompt");
    }
    VisionCtx out;
    out.spans = old_ctx.spans;
    for (auto& span : out.spans) span.embeds_bf16 = nullptr;
    out.pos_t.reserve((size_t)n_prompt);
    out.pos_h.reserve((size_t)n_prompt);
    out.pos_w.reserve((size_t)n_prompt);
    out.pos_t.assign(old_ctx.pos_t.begin(), old_ctx.pos_t.end());
    out.pos_h.assign(old_ctx.pos_h.begin(), old_ctx.pos_h.end());
    out.pos_w.assign(old_ctx.pos_w.begin(), old_ctx.pos_w.end());
    for (int p = (int)old_ctx.pos_t.size(); p < n_prompt; ++p) {
        const auto rp = old_ctx.rotary_position(p);
        out.pos_t.push_back(rp[0]);
        out.pos_h.push_back(rp[1]);
        out.pos_w.push_back(rp[2]);
    }
    out.mrope_delta = old_ctx.mrope_delta;
    return out;
}

} // namespace xe2
