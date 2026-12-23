// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: zero-vtable C++20 engine capability concepts.
//
// Compile-time structural contracts shared across inference engines and serving/speculation
// harnesses. Zero virtual dispatch, zero Level-Zero dependency, zero model-specific identifiers.

#include <concepts>
#include <cstdint>
#include <vector>

namespace xe2::core {

// Minimum single-sequence forward and logit-readback contract.
template <class E>
concept SerialEngineLike = requires(E& e, const int* tok_ids, const int* positions, int M,
                                    int* out_next_tokens, int rows, int K,
                                    float* out_val, int* out_idx, float* dst_logits) {
    { e.forward_batch(tok_ids, positions, M, out_next_tokens) };
    { e.read_topk_logits(rows, K, out_val, out_idx) };
    { e.read_all_logits(dst_logits, rows) };
};

// Multi-slot concurrent prefill/decode engine.
template <class E>
concept BatchEngineLike = SerialEngineLike<E> &&
    requires(E& e, int slot, int num_active, const int* slot_ids,
             const int* tok_ids, const int* positions, int M, int* out_next_tokens) {
        { e.prefill_slot(slot, tok_ids, positions, M, out_next_tokens) };
        { e.decode_slots(num_active, slot_ids, tok_ids, positions, out_next_tokens) };
    };

// Target engine capable of exposing hidden-state taps to an attached block drafter.
template <class E>
concept SpecTargetLike = SerialEngineLike<E> && (
    requires(E& e, const std::vector<int>& layer_ids) { { e.enable_dflash_taps(layer_ids) }; } ||
    requires(E& e, const std::vector<int>& layer_ids) { { e.enable_aux_taps(layer_ids) }; } ||
    requires(E& e, const std::vector<int>& layer_ids) { { e.enable_taps(layer_ids) }; });

// Snapshot-pair prefix cache (capture_prefix_snapshot / restore_prefix_snapshot).
template <class E>
concept PrefixSnapshotLike = requires(E& e) {
    { e.capture_prefix_snapshot() };
    { e.restore_prefix_snapshot(e.capture_prefix_snapshot()) };
};

// Entry-handle prefix cache (capture_prefix_entry / restore_prefix_entry).
template <class E>
concept PrefixEntryLike = requires(E& e, const std::vector<int32_t>& tokens, bool include_mtp) {
    { e.capture_prefix_entry(tokens, include_mtp) };
    { e.restore_prefix_entry(*e.capture_prefix_entry(tokens, include_mtp)) };
};

// Engine exposing host-resident prefix capture and restore.
template <class E>
concept PrefixCacheableLike = PrefixSnapshotLike<E> || PrefixEntryLike<E> ||
    requires(E& e, const std::vector<int>& tokens, int min_len) {
        { e.t2_capture(tokens) };
        { e.t2_restore(tokens, min_len) };
    };

}  // namespace xe2::core
