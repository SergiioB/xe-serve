#pragma once

#include "qwen4_prefix_cache.hpp"

namespace xe2 {

// At least one token must be forwarded after restoring a strict prefix to produce fresh
// logits. Save before that token while the target and the optional drafter agree on a position.
class Q4PrefillCheckpoint {
    Q4PrefixCache* cache_;
    const std::vector<int>& prompt_;
    int position_ = 0;
    bool clamp_for_save_ = false;

    template <class Capture>
    void maybe_save(int pos, Capture capture) const {
        if (position_ == 0 || pos != position_) return;
        try {
            const std::vector<int> prefix(prompt_.begin(), prompt_.begin() + position_);
            cache_->put(capture(prefix));
        } catch (...) {
            // Snapshotting is opportunistic; the live request can still finish.
        }
    }

public:
    // `position_` is the snapshot length: the prompt minus its final token, because a restore needs
    // at least one token forwarded to produce fresh logits.
    //
    // It used to also clamp the chunk size so that `pos` would land exactly on it and `save()` would
    // fire. That forced the last chunk to end at n_prompt - 1 on every request with a cache budget,
    // regrouping the GDN recurrence and changing cold-run outputs that restore nothing. The Tier-2
    // tail checkpoint now provides the same reuse at a natural 64-row boundary, so the clamp is only
    // kept for prompts too short to reach one, where no other boundary exists.
    Q4PrefillCheckpoint(Q4PrefixCache* cache, const std::vector<int>& prompt, int cached_tokens)
        : cache_(cache), prompt_(prompt) {
        const int length = static_cast<int>(prompt.size());
        if (cache_ && cache_->should_save(length, cached_tokens)) {
            position_ = length >= 33 ? length - 1 : length;
            // Below the tail checkpoint's margin there is no natural boundary to use instead, so the
            // forced boundary stays. Such a prompt fits in one chunk anyway, so the regrouping is
            // invisible to the recurrence.
            clamp_for_save_ = length <= Tier2CheckpointPlan::kTailMargin;
        }
    }

    // Chunk size for the chunk starting at `pos`. Natural (the caller's cap, bounded by the prompt
    // end) except for a short prompt that still needs its forced save boundary.
    int chunk_size(int pos, int limit) const {
        const int natural = std::min(limit, static_cast<int>(prompt_.size()) - pos);
        if (!clamp_for_save_ || position_ <= pos) return natural;
        return std::min(natural, position_ - pos);
    }

    template <class Engine>
    void save(int pos, Engine& engine, bool use_mtp) const {
        if (position_ == 0 || pos != position_) return;
        if constexpr (requires { engine.prefix_snapshot_bytes(position_, use_mtp); }) {
            if (engine.prefix_snapshot_bytes(position_, use_mtp) > cache_->max_bytes()) return;
        }
        maybe_save(pos, [&](const auto& prefix) { return engine.capture_prefix_entry(prefix, use_mtp); });
    }

    template <class Engine, class Drafter>
    void save_dflash(int pos, Engine& engine, Drafter& drafter) const {
        if (position_ == 0 || pos != position_) return;
        if constexpr (requires { engine.prefix_snapshot_bytes(position_, false); drafter.kv_snapshot_bytes(position_); }) {
            if (engine.prefix_snapshot_bytes(position_, false) + drafter.kv_snapshot_bytes(position_) > cache_->max_bytes()) return;
        }
        maybe_save(pos, [&](const auto& prefix) {
            auto entry = engine.capture_prefix_entry(prefix, false);
            entry->has_dflash = true;
            if constexpr (requires { drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size()); }) {
                drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
            } else {
                drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache);
            }
            return entry;
        });
    }
};

} // namespace xe2
