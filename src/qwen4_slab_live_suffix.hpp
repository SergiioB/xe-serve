// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only live/suffix continuation planning for the 131K/200K in-process slab
// prototype (XE_KV_SLAB_LIVE_SUFFIX). No Level-Zero dependency: shared with the
// CPU test.
//
// The slab engine records committed tokens in engine.token_history_; after a
// request the last generated token is the next input position and is generally
// NOT yet ingested (token_history length == slab_valid_tokens). A strictly
// longer prompt extending that exact live state can ingest only the suffix via
// recorded M=1 steps. If live state is missing/stale or the prompt diverges in
// the generated part, a cached full-prompt snapshot can restore the original
// prompt prefix and then ingest the suffix; otherwise the manager falls back to
// baseline prefill/capture/swap.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace xe2 {

// Strict opt-in env: unset/empty/0 => false, 1 => true, anything else fails closed.
inline bool q4_slab_parse_live_suffix_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    throw std::runtime_error(std::string("Fail-closed: XE_KV_SLAB_LIVE_SUFFIX must be 0 or 1 (got '") +
                             raw + "')");
}

enum class Q4SlabSuffixKind : uint8_t {
    None = 0,
    Live = 1,
    RestoreSnapshot = 2,
};

struct Q4SlabSuffixPlan {
    Q4SlabSuffixKind kind = Q4SlabSuffixKind::None;
    int prefix_tokens = 0;
    int suffix_tokens = 0;

    bool operator==(const Q4SlabSuffixPlan&) const = default;
};

inline bool q4_slab_strict_prefix_match(const int32_t* prompt, int n_prompt,
                                        const int32_t* prefix, int n_prefix) {
    if (prompt == nullptr || prefix == nullptr) return false;
    if (n_prompt <= 0 || n_prefix <= 0 || n_prefix >= n_prompt) return false;
    return std::memcmp(prompt, prefix, (size_t)n_prefix * sizeof(int32_t)) == 0;
}

// Branch decision for an in-process request when live suffix mode is enabled:
//   1. Live: current slab state is active, not poisoned, token_history length
//      equals slab_valid_tokens, and that exact token history is a strict
//      prefix of the new prompt (non-empty suffix).
//   2. RestoreSnapshot: a cached full-prompt snapshot is a strict prefix of the
//      new prompt (non-empty suffix), used after live state is unavailable or
//      diverges in its generated part.
//   3. None: empty suffix (prompt length <= prefix), no usable prefix, or a
//      mismatch in the prefix/generated part.
inline Q4SlabSuffixPlan q4_slab_plan_live_suffix(
        const int32_t* prompt, int n_prompt,
        bool slab_active, bool graph_poisoned, int valid_tokens,
        const int32_t* token_history, int token_history_len,
        const int32_t* cached_snapshot_tokens, int cached_snapshot_len) {
    if (prompt == nullptr || n_prompt <= 0) return {};
    if (slab_active && !graph_poisoned && valid_tokens > 0 && token_history != nullptr &&
        token_history_len == valid_tokens &&
        q4_slab_strict_prefix_match(prompt, n_prompt, token_history, valid_tokens)) {
        return {Q4SlabSuffixKind::Live, valid_tokens, n_prompt - valid_tokens};
    }
    if (cached_snapshot_tokens != nullptr && cached_snapshot_len > 0 &&
        q4_slab_strict_prefix_match(prompt, n_prompt, cached_snapshot_tokens, cached_snapshot_len)) {
        return {Q4SlabSuffixKind::RestoreSnapshot, cached_snapshot_len,
                n_prompt - cached_snapshot_len};
    }
    return {};
}

} // namespace xe2
