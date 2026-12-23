// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host snapshots of NemotronH's compact Mamba recurrent state for the single-slot lineage prefix cache.
// Attention KV is positional and remains resident in VRAM; these snapshots cover only conv/SSM state.
//
// DFlash serve keeps the drafter on the same lineage: a DFlash request records its checkpoints and its live history
// with has_spec = true, and the drafter's context ends exactly there. restore_for_dflash() brings the target and the
// drafter back to the matched position together. The drafter's K/V rows below a checkpoint are a function of the
// tokens below it, and on a lineage every later write stays at or above it, so rewinding keeps a valid context. A
// serial request (logprobs, structured output, a thinking budget) leaves the drafter behind and marks its lineage
// has_spec = false: DFlash requests then continue only a has_spec checkpoint (tests/test_nemotron_h_prefix_cache_cpu.cpp).
#include "lineage_prefix_cache.hpp"
#include "nemotron_h_model.hpp"

#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace xe2 {

using NemotronHSnapshot = std::shared_ptr<const std::vector<uint8_t>>;
using NemotronHCache = LineagePrefixCache<NemotronHSnapshot>;

struct NemotronHPrefixAccess {
private:
    // Single wire layout shared by capture and restore: all conv states in layer order, then all SSM states.
    template <class Engine, class Fn>
    static void for_each_state(const Engine& e, Fn&& fn) {
        size_t off = 0;
        for (const bool conv : {true, false}) {
            const size_t n = conv ? conv_bytes(e) : ssm_bytes(e);
            for (const auto& l : e.layers_) {
                if (l.type != NemotronHLayer::Mamba) continue;
                fn(conv ? l.conv_state : l.ssm_state, off, n);
                off += n;
            }
        }
    }

public:
    template <class Engine>
    static size_t conv_bytes(const Engine& e) {
        return (size_t)(e.cfg_.conv_kernel - 1) * e.cfg_.mamba_conv_dim() * 2;
    }

    template <class Engine>
    static size_t ssm_bytes(const Engine& e) {
        return (size_t)e.cfg_.mamba_inner() * e.cfg_.ssm_state_size * 4;
    }

    template <class Engine>
    static size_t bytes(const Engine& e) {
        return (size_t)e.cfg_.count(NemotronHLayer::Mamba) * (conv_bytes(e) + ssm_bytes(e));
    }

    template <class Engine>
    static void validate_recurrent_shape(const Engine& e) {
        size_t count = 0;
        for (const auto& l : e.layers_) {
            if (l.type != NemotronHLayer::Mamba) continue;
            if (!l.conv_state || !l.ssm_state) throw std::logic_error("missing recurrent state");
            ++count;
        }
        if (count != (size_t)e.cfg_.count(NemotronHLayer::Mamba)) throw std::logic_error("recurrent layer count mismatch");
    }

    template <class Engine>
    static NemotronHSnapshot capture_prefix_snapshot(Engine& e, int pos) {
        if (e.verify_m_ || pos <= 0 || pos > e.max_seq_ || e.next_pos() != pos) {
            throw std::invalid_argument("invalid recurrent snapshot position");
        }
        validate_recurrent_shape(e);
        auto out = std::make_shared<std::vector<uint8_t>>(bytes(e));
        const typename std::remove_reference_t<decltype(e.l0_)>::DmaUnwindGuard guard(e.l0_);
        for_each_state(e, [&](void* state, size_t off, size_t n) {
            e.l0_.d2h(out->data() + off, state, n); // d2h-batch-synced
        });
        e.l0_.sync();
        if (out->size() != bytes(e)) throw std::logic_error("recurrent snapshot size mismatch");
        return out;
    }

    template <class Engine>
    static void restore_prefix_snapshot(Engine& e, int pos, const NemotronHSnapshot& snap) {
        if (!snap || e.verify_m_ || pos <= 0 || pos > e.max_seq_ || pos > e.next_pos() || snap->size() != bytes(e))
            throw std::invalid_argument("invalid recurrent snapshot");
        validate_recurrent_shape(e);
        const typename std::remove_reference_t<decltype(e.l0_)>::DmaUnwindGuard guard(e.l0_);
        for_each_state(e, [&](void* state, size_t off, size_t n) {
            e.l0_.h2d(state, snap->data() + off, n); // h2d-batch-synced
        });
        e.l0_.sync();
        e.set_next_pos(pos);
    }

    // Result of matching a prompt for a DFlash request.
    struct SpecMatch {
        typename NemotronHCache::MatchKind kind = NemotronHCache::MatchKind::Miss;
        int cached_tokens = 0;  // position engine and drafter continue at (0 on a miss)
        int miss_pos = -1;
        std::string miss_reason;
    };

    // A DFlash request on `prompt`: the longest has_spec prefix of the lineage, the target restored to it (live, or
    // its Mamba state from the host snapshot; a miss clears the lineage) and the drafter rewound to the same position.
    // Throws (logic_error) when the engine is not at the position the cache promised, or before anything moves when
    // the match lies beyond the drafter's context.
    template <class Engine, class Drafter>
    static SpecMatch restore_for_dflash(Engine& e, Drafter& drafter, NemotronHCache& cache, const std::vector<int>& prompt) {
        NemotronHSnapshot snap;
        const auto m = cache.match_and_prepare(prompt, /*need_dflash=*/true, &snap);
        SpecMatch r;
        r.kind = m.kind;
        r.cached_tokens = m.matched_len;
        r.miss_pos = m.miss_pos;
        r.miss_reason = m.miss_reason;
        drafter.rewind_to(r.cached_tokens);  // throws first when the drafter's context is shorter than the match
        if (m.kind == NemotronHCache::MatchKind::Live) {
            if (e.next_pos() != r.cached_tokens) throw std::logic_error("NemotronH prefix cache: live recurrent position mismatch");
        } else if (m.kind == NemotronHCache::MatchKind::Snapshot) {
            if (!snap) throw std::logic_error("NemotronH prefix cache: missing snapshot");
            restore_prefix_snapshot(e, r.cached_tokens, snap);
            if (e.next_pos() != r.cached_tokens) throw std::logic_error("NemotronH prefix cache: restore position mismatch");
        }
        return r;
    }
};

} // namespace xe2
