// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host snapshots of NemotronH's compact Mamba recurrent state for the single-slot lineage prefix cache.
// Attention KV is positional and remains resident in VRAM; these snapshots cover only conv/SSM state.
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
        if (!snap || e.verify_m_ || pos <= 0 || pos > e.max_seq_ || pos > e.next_pos_ || snap->size() != bytes(e))
            throw std::invalid_argument("invalid recurrent snapshot");
        validate_recurrent_shape(e);
        const typename std::remove_reference_t<decltype(e.l0_)>::DmaUnwindGuard guard(e.l0_);
        for_each_state(e, [&](void* state, size_t off, size_t n) {
            e.l0_.h2d(state, snap->data() + off, n); // h2d-batch-synced
        });
        e.l0_.sync();
        e.next_pos_ = pos;
    }
};

} // namespace xe2
