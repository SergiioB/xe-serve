// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: zero-copy Tier-1 live-slot prefix match state for single-slot engines.
//
// Zero virtual dispatch, zero <string>/<iostream>/<mutex>/<unordered_map>/<functional>.
// miss_reason is returned as a static string literal (const char*) with zero heap allocation.

#include <algorithm>
#include <cstddef>
#include <vector>

namespace xe2::core {

// Strict extension invariant: match_strict() reuses `tokens` only when it is a strict prefix of
// the incoming prompt (tokens.size() < prompt.size() and equal on [0..tokens.size())), so both
// full-attention KV and sliding-window / recurrent state remain bit-exact at tokens.size().
struct LivePrefixState {
    std::vector<int> tokens;
    bool has_dflash = false;
    bool has_mtp = false;
    // Exclusive end of the furthest KV write, including rejected proposals and pre-rewind writes.
    int kv_written = 0;

    void note_kv_write(int end) noexcept { kv_written = std::max(kv_written, end); }

    int match_strict(const std::vector<int>& prompt, bool need_dflash, int& miss_pos,
                     const char*& miss_reason, bool need_mtp = false) const noexcept {
        if (tokens.empty()) {
            miss_pos = 0;
            miss_reason = "empty";
            return 0;
        }
        if (has_dflash != need_dflash) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_dflash";
            return 0;
        }
        if (has_mtp != need_mtp) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_mtp";
            return 0;
        }
        const size_t n_live = tokens.size();
        const size_t lim = std::min(n_live, prompt.size());
        size_t common = 0;
        while (common < lim && tokens[common] == prompt[common]) ++common;
        if (common == n_live && n_live < prompt.size()) {
            miss_pos = -1;
            miss_reason = "";
            return static_cast<int>(n_live);
        }
        miss_pos = static_cast<int>(common);
        miss_reason = "token_mismatch";
        return 0;
    }

    // Rewind-capable match for pure-KV engines: safe whenever every sliding-window ring slot
    // in [common - window .. common - 1] is still intact (either written <= ring_cap_min or
    // written - common <= max_rewind).
    int match_rewind(const std::vector<int>& prompt, bool need_dflash, int max_rewind,
                     int ring_cap_min, int& miss_pos, const char*& miss_reason) const noexcept {
        if (tokens.empty()) {
            miss_pos = 0;
            miss_reason = "empty";
            return 0;
        }
        if (has_dflash != need_dflash) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_dflash";
            return 0;
        }
        const int n_live = static_cast<int>(tokens.size());
        const int lim = std::min(n_live, std::max(0, static_cast<int>(prompt.size()) - 1));
        int common = 0;
        while (common < lim && tokens[static_cast<size_t>(common)] == prompt[static_cast<size_t>(common)]) {
            ++common;
        }
        const int written = std::max(n_live, kv_written);
        if (common > 0 && (written <= ring_cap_min || (written - common) <= max_rewind)) {
            miss_pos = -1;
            miss_reason = "";
            return common;
        }
        miss_pos = common;
        miss_reason = "token_mismatch";
        return 0;
    }

    void clear() noexcept {
        tokens.clear();
        has_dflash = false;
        has_mtp = false;
        kv_written = 0;
    }
};

} // namespace xe2::core
