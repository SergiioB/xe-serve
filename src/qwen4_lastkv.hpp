// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// LastKV cross-depth KV sharing for Qwen4 (`model_type: qwen4_exp` with `text_config.lastkv_*`).
//
// Past chunks keep only the DONOR layer's KV (L27 for the Preview checkpoint) and every global
// consumer layer routes its historical global attention to that donor; the sink and the local
// window are still read from the consumer's own KV. Pure, header-only, no Level-Zero dependency,
// so the routing rule is CPU-testable (tests/test_qwen4_lastkv_cpu.cpp) before any kernel or
// buffer is touched.
//
// Routing (`sliding_1c`, strictly shift-invariant - NO chunk-boundary reset), for a causal key t <= q:
//     own consumer KV   if t <  sink_tokens  or  t >= q - chunk_size + 1
//     shared donor  KV  if sink_tokens <= t <= q - chunk_size
// The learned cross-head adapter (a sidecar) is required; the previous-chunk alpha blend is NOT
// used in this mode. Reference: Zefan-Cai/LastKV @8888e41,
// tests/golden_parity/qwen4_preview_vllm_boundary_traces.json.
//
// This header only validates + routes. Loading the sidecar, the QSA kernel changes and the KV-pool
// rework are separate stages.

#include <cstddef>
#include <string>
#include <vector>

namespace xe2 {

// Preview adheres to one layout: donor L27, and adapter rows are indexed by the NUMERICALLY
// SORTED consumer layer ids.
inline const std::vector<int>& q4_lastkv_preview_consumers() {
    static const std::vector<int> c = {3, 7, 11, 15, 19, 23, 31, 35, 39};
    return c;
}
inline constexpr int kQ4LastKVPreviewDonor   = 27;
inline constexpr int kQ4LastKVPreviewChunk   = 2048;
inline constexpr int kQ4LastKVPreviewSink    = 1024;
inline constexpr int kQ4LastKVPreviewDynRank = 128;

enum class Q4LastKVPrevChunkMode { None, Sliding1C, Blend };

// Parsed `text_config.lastkv_*`. `enabled` is false for an ordinary Qwen4 checkpoint.
struct Q4LastKVConfig {
    bool enabled = false;
    int chunk_size = 0;
    int sink_tokens = 0;
    int donor_layer = -1;
    // Consumer layer ids, NUMERICALLY SORTED (adapter row order).
    std::vector<int> consumers;
    int dyn_rank = 0;
    bool keep_own_indexer = false;
    bool use_cross_head_dual_donor = false;
    bool use_kv_adapter = false;
    bool use_dyn_adapter = false;
    bool use_prev_chunk_blend = false;
    Q4LastKVPrevChunkMode prev_chunk_mode = Q4LastKVPrevChunkMode::None;
};

// True when causal key `t` must be read from the shared donor layer rather than the consumer's
// own KV. `t < 0` or `t > q` is masked (neither). Shift-invariant: nothing depends on a chunk
// index, only on the distance q - t.
inline bool q4_lastkv_is_donor(int chunk_size, int sink_tokens, long long q, long long t) {
    if (t < 0 || t > q) return false;                        // masked by causality
    if (t < static_cast<long long>(sink_tokens)) return false;   // sink -> own
    if (t >= q - static_cast<long long>(chunk_size) + 1) return false;  // local window -> own
    return true;                                             // shared donor
}

// Source layer for one causal key position, or -1 when masked. This is the reference rule
// (shift-invariant); it is what the golden boundary tables assert.
inline int q4_lastkv_source_layer(int consumer_layer, int donor_layer, int chunk_size, int sink_tokens,
                                  long long q, long long t) {
    if (t < 0 || t > q) return -1;
    return q4_lastkv_is_donor(chunk_size, sink_tokens, q, t) ? donor_layer : consumer_layer;
}

// Prefill variant. In a CHUNKED prefill the donor L27 writes its KV for the current chunk in the
// same pass, so a consumer that runs before the donor cannot read positions t >= chunk_start yet -
// it reads its own KV there instead. Prior chunks (t < chunk_start) and the donor's own layer use
// the shared history as usual. Pass chunk_start = q (a single decode step) to disable the fallback.
inline int q4_lastkv_source_layer_prefill(int consumer_layer, int donor_layer, int chunk_size, int sink_tokens,
                                          long long q, long long t, long long chunk_start) {
    const int s = q4_lastkv_source_layer(consumer_layer, donor_layer, chunk_size, sink_tokens, q, t);
    if (s == donor_layer && consumer_layer < donor_layer && t >= chunk_start) return consumer_layer;
    return s;
}

// Inclusive [t0, t1] row of source layers (tests / debug dumps).
inline std::vector<int> q4_lastkv_source_layers(int consumer_layer, int donor_layer, int chunk_size,
                                                int sink_tokens, long long q, long long t0, long long t1) {
    std::vector<int> out;
    if (t1 < t0) return out;
    out.reserve(static_cast<std::size_t>(t1 - t0 + 1));
    for (long long t = t0; t <= t1; ++t)
        out.push_back(q4_lastkv_source_layer(consumer_layer, donor_layer, chunk_size, sink_tokens, q, t));
    return out;
}

// First query position that can read the donor: sink_tokens + chunk_size (3072 at C=2048).
inline long long q4_lastkv_first_donor_query(int chunk_size, int sink_tokens) {
    return static_cast<long long>(chunk_size) + static_cast<long long>(sink_tokens);
}

// Adapter row for `layer` (index into the sorted consumer list), or -1 when it is not a consumer.
inline int q4_lastkv_consumer_row(const std::vector<int>& consumers, int layer) {
    for (std::size_t i = 0; i < consumers.size(); ++i)
        if (consumers[i] == layer) return static_cast<int>(i);
    return -1;
}

// Stage 1 accepts ONLY the Preview layout (xhdual 1-KV, donor L27, sliding_1c). Anything else must
// fail closed before any KV is allocated. Returns an empty string when supported.
inline std::string q4_lastkv_unsupported_reason(const Q4LastKVConfig& c) {
    if (!c.enabled) return "";
    if (c.consumers != q4_lastkv_preview_consumers())
        return "lastkv: unsupported consumer set (only the Preview {3,7,11,15,19,23,31,35,39} ->> 27 map is supported)";
    if (c.donor_layer != kQ4LastKVPreviewDonor)
        return "lastkv: unsupported donor layer (only L27 is supported)";
    if (c.chunk_size != kQ4LastKVPreviewChunk)
        return "lastkv: unsupported chunk size (Preview weights are trained with lastkv_chunk_size=2048)";
    if (c.sink_tokens != kQ4LastKVPreviewSink)
        return "lastkv: unsupported sink length (only lastkv_sink_tokens=1024 is supported)";
    if (c.prev_chunk_mode != Q4LastKVPrevChunkMode::Sliding1C || c.use_prev_chunk_blend)
        return "lastkv: unsupported prev-chunk mode (only sliding_1c without the alpha blend is supported)";
    if (!c.keep_own_indexer)
        return "lastkv: unsupported indexer policy (lastkv_keep_own_indexer must be true)";
    if (!c.use_cross_head_dual_donor)
        return "lastkv: unsupported donor wiring (lastkv_use_cross_head_dual_donor must be true)";
    if (!c.use_kv_adapter || !c.use_dyn_adapter)
        return "lastkv: unsupported adapter policy (lastkv_use_kv_adapter and lastkv_use_dyn_adapter must be true)";
    if (c.dyn_rank != kQ4LastKVPreviewDynRank)
        return "lastkv: unsupported adapter rank (only lastkv_dyn_rank=128 is supported)";
    return "";
}

inline bool q4_lastkv_is_supported(const Q4LastKVConfig& c) {
    return q4_lastkv_unsupported_reason(c).empty();
}

}  // namespace xe2
