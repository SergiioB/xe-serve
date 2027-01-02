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

#include "qwen4_slab_layout.hpp"
#include "env_num.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Strict opt-in env: unset/empty/0 => false, 1 => true, anything else fails closed.
inline bool q4_slab_parse_live_suffix_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    throw std::runtime_error(std::string("Fail-closed: XE_KV_SLAB_LIVE_SUFFIX must be 0 or 1 (got '") +
                             raw + "')");
}

// ---------------------------------------------------------------------------
// Opt-in chunked/batched live-suffix ingestion (XE_KV_SLAB_BATCH_SUFFIX).
// Default off keeps the validated per-token M=1 slab replay path as rollback.
// ---------------------------------------------------------------------------
inline constexpr int kQ4SlabBatchSuffixChunkDefault = 128;
inline constexpr int kQ4SlabBatchSuffixChunkMin = 2;
inline constexpr int kQ4SlabBatchSuffixChunkMax = 2048;
// Rows 1..8 are the engine's M-invariant decode/verify kernel family (ndiff=0 with
// serial M=1 for every layer family); rows > 8 switch to prefill kernel families
// whose FP accumulation order differs from M=1 (strict logprob parity is not kept).
inline constexpr int kQ4SlabBatchSuffixExactRows = 8;
inline constexpr int kQ4SlabBatchSuffixExactChunkDefault = kQ4SlabBatchSuffixExactRows;

inline bool q4_slab_batch_rows_are_m_invariant(int rows) {
    return rows >= 1 && rows <= kQ4SlabBatchSuffixExactRows;
}

// Strict opt-in env: unset/empty/0 => false, 1 => true, anything else fails closed.
inline bool q4_slab_parse_batch_suffix_exact_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    throw std::runtime_error(std::string("Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_EXACT must be 0 or 1 (got '") +
                             raw + "')");
}

// Strict opt-in env: unset/empty/0 => false, 1 => true, anything else fails closed.
// FAST_EXACT enables the M=1-order exact-row path for fast-mode chunks of any
// size (2..2048): dense/bf16/HC/MoE/PLE calls run existing <=16-row M-invariant
// slices, the batched exact-row router/GDN kernels (when the pack provides them;
// serial per-row fallback otherwise), and QSA indexer scoring uses the same
// exact FMA-order kernel plus fused pool/Q-norm slices as serial M=1 (never the
// nb4 prefill shortcut or qk_prep's different Q-norm sum, which can flip rare
// top-512 selections). Strict logprob parity, opt-in only.
inline bool q4_slab_parse_batch_suffix_fast_exact_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    throw std::runtime_error(std::string("Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_FAST_EXACT must be 0 or 1 (got '") +
                             raw + "')");
}

// Strict opt-in env: unset/empty/0 => false, 1 => true, anything else fails closed.
inline bool q4_slab_parse_batch_suffix_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    throw std::runtime_error(std::string("Fail-closed: XE_KV_SLAB_BATCH_SUFFIX must be 0 or 1 (got '") +
                             raw + "')");
}

// 0 (or unset/empty) selects the default chunk; otherwise a strict decimal in
// [kQ4SlabBatchSuffixChunkMin, kQ4SlabBatchSuffixChunkMax].
inline int q4_slab_parse_batch_suffix_chunk_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return 0;
    for (const char* p = raw; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::runtime_error(
                "Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_CHUNK must be a non-negative integer token count (got '" +
                std::string(raw) + "')");
        }
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' ||
        v < kQ4SlabBatchSuffixChunkMin || v > kQ4SlabBatchSuffixChunkMax) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_CHUNK out of range " +
            std::to_string(kQ4SlabBatchSuffixChunkMin) + ".." + std::to_string(kQ4SlabBatchSuffixChunkMax) +
            " (got '" + std::string(raw) + "')");
    }
    return static_cast<int>(v);
}

struct Q4SlabBatchSuffixEnv {
    bool enabled = false;
    int chunk_tokens = 0;
    bool exact_rows = false;
    bool fast_exact_rows = false;
    bool operator==(const Q4SlabBatchSuffixEnv&) const = default;
};

// Fail-closed cross-env resolution: non-empty CHUNK/EXACT/FAST_EXACT values require the flag on.
// EXACT=1 selects the strict M<=8 M-invariant row budget (default chunk 8, CHUNK>8
// fails closed); FAST_EXACT=1 enables the M=1-order exact-row path for any chunk size;
// both off keeps the fast token-exact / not-logprob-exact path.
inline Q4SlabBatchSuffixEnv q4_slab_resolve_batch_suffix_env(const char* flag_raw, const char* chunk_raw,
                                                             const char* exact_raw = nullptr,
                                                             const char* fast_exact_raw = nullptr) {
    const bool enabled = q4_slab_parse_batch_suffix_env(flag_raw);
    const bool chunk_set = chunk_raw != nullptr && chunk_raw[0] != '\0';
    const bool exact_set = exact_raw != nullptr && exact_raw[0] != '\0';
    const bool fast_exact_set = fast_exact_raw != nullptr && fast_exact_raw[0] != '\0';
    if (!enabled) {
        if (chunk_set) {
            throw std::runtime_error(
                "Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_CHUNK requires XE_KV_SLAB_BATCH_SUFFIX=1");
        }
        if (exact_set) {
            throw std::runtime_error(
                "Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_EXACT requires XE_KV_SLAB_BATCH_SUFFIX=1");
        }
        if (fast_exact_set) {
            throw std::runtime_error(
                "Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_FAST_EXACT requires XE_KV_SLAB_BATCH_SUFFIX=1");
        }
        return {};
    }
    const bool exact = q4_slab_parse_batch_suffix_exact_env(exact_raw);
    const bool fast_exact = q4_slab_parse_batch_suffix_fast_exact_env(fast_exact_raw);
    if (exact && fast_exact) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_FAST_EXACT=1 is incompatible with XE_KV_SLAB_BATCH_SUFFIX_EXACT=1");
    }
    int chunk = q4_slab_parse_batch_suffix_chunk_env(chunk_raw);
    if (chunk == 0) chunk = exact ? kQ4SlabBatchSuffixExactChunkDefault : kQ4SlabBatchSuffixChunkDefault;
    if (exact && chunk > kQ4SlabBatchSuffixExactRows) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_SLAB_BATCH_SUFFIX_EXACT=1 requires XE_KV_SLAB_BATCH_SUFFIX_CHUNK <= " +
            std::to_string(kQ4SlabBatchSuffixExactRows) + " (got " + std::to_string(chunk) +
            "); M>8 uses non-M=1 prefill kernel families");
    }
    return {true, chunk, exact, fast_exact};
}

inline Q4SlabBatchSuffixEnv q4_slab_batch_suffix_env_from_env() {
    return q4_slab_resolve_batch_suffix_env(env_str("XE_KV_SLAB_BATCH_SUFFIX"),
                                            env_str("XE_KV_SLAB_BATCH_SUFFIX_CHUNK"),
                                            env_str("XE_KV_SLAB_BATCH_SUFFIX_EXACT"),
                                            env_str("XE_KV_SLAB_BATCH_SUFFIX_FAST_EXACT"));
}

// Prefix+suffix continuation (live suffix, strict batched suffix rows, or a restored system-map
// prefix) restores a cached prefix and computes only the suffix on the slab engine. Newer
// default-ON prefill-only fused kernels (Wave 10B GDN conv+qkab/kbf16/4v at M>=64, QSA 2D, HC
// i8hn, EXL3 shared-MLP row ActQ) switch arithmetic at row-count thresholds; when a cached
// prefix tail chunk is shorter than 64 rows and the cold prompt tail crosses that threshold,
// cached prefix+suffix diverges far beyond the legacy prefill-vs-slab rounding. Route these
// opt-in stacks through the legacy prefill kernels the deployed stack used; default serving
// leaves the fused prefill kernels enabled.
inline bool q4_slab_prefix_suffix_exact_required(bool live_suffix_enabled,
                                                 const Q4SlabBatchSuffixEnv& batch_env,
                                                 int snapshot_system_map) {
    return live_suffix_enabled || snapshot_system_map > 0 ||
           (batch_env.enabled && (batch_env.exact_rows || batch_env.fast_exact_rows));
}

inline bool q4_slab_prefix_suffix_exact_required_from_env() {
    const bool live = q4_slab_parse_live_suffix_env(env_str("XE_KV_SLAB_LIVE_SUFFIX"));
    const Q4SlabBatchSuffixEnv batch = q4_slab_batch_suffix_env_from_env();
    const long long system_map = env_int("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", 0, 0, 256);
    return q4_slab_prefix_suffix_exact_required(live, batch, (int)system_map);
}

// Recovered slab-decode-only opt-ins (strict 0|1, default off): QKV slab store
// variants and QSA slab attention variants. Serving startup requires
// XE_KV_SLAB_TOKENS and validates their cross-flag prerequisites. The in-process
// handoff constructs an internal baseline prefill engine with XE_KV_SLAB_TOKENS
// temporarily forced to 0 while the outer process env still has prod slab flags;
// that slab-disabled engine must ignore these flags and skip loading/dispatching
// slab-only kernels, while the slab engine (XE_KV_SLAB_TOKENS > 0) honors and
// validates them normally.
struct Q4SlabRecoveredOptEnv {
    bool qsa_slab_attn_fast = false;
    bool qsa_slab_attn_geom = false;
    bool qsa_slab_attn_geom2 = false;
    bool qkv_slab_packed = false;
    bool qkv_slab_trig = false;
    bool qkv_slab_trig4 = false;
    bool qkv_slab_fix = false;
    bool qkv_slab_trigtab = false;
    bool qk_pool_trigtab = false;
    bool operator==(const Q4SlabRecoveredOptEnv&) const = default;
};

inline bool q4_slab_parse_recovered_opt_bool(const char* name, const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    throw std::runtime_error(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + raw + "')");
}

inline Q4SlabRecoveredOptEnv q4_slab_recovered_opt_env_from_env() {
    Q4SlabRecoveredOptEnv f;
    f.qsa_slab_attn_fast = q4_slab_parse_recovered_opt_bool(
        "XE_QSA_SLAB_ATTN_FAST", env_str("XE_QSA_SLAB_ATTN_FAST"));
    f.qsa_slab_attn_geom = q4_slab_parse_recovered_opt_bool(
        "XE_QSA_SLAB_ATTN_GEOM", env_str("XE_QSA_SLAB_ATTN_GEOM"));
    f.qsa_slab_attn_geom2 = q4_slab_parse_recovered_opt_bool(
        "XE_QSA_SLAB_ATTN_GEOM2", env_str("XE_QSA_SLAB_ATTN_GEOM2"));
    f.qkv_slab_packed = q4_slab_parse_recovered_opt_bool(
        "XE_QKV_SLAB_PACKED", env_str("XE_QKV_SLAB_PACKED"));
    f.qkv_slab_trig = q4_slab_parse_recovered_opt_bool(
        "XE_QKV_SLAB_TRIG", env_str("XE_QKV_SLAB_TRIG"));
    f.qkv_slab_trig4 = q4_slab_parse_recovered_opt_bool(
        "XE_QKV_SLAB_TRIG4", env_str("XE_QKV_SLAB_TRIG4"));
    f.qkv_slab_fix = q4_slab_parse_recovered_opt_bool(
        "XE_QKV_SLAB_FIX", env_str("XE_QKV_SLAB_FIX"));
    f.qkv_slab_trigtab = q4_slab_parse_recovered_opt_bool(
        "XE_QKV_SLAB_TRIGTAB", env_str("XE_QKV_SLAB_TRIGTAB"));
    f.qk_pool_trigtab = q4_slab_parse_recovered_opt_bool(
        "XE_QSA_QK_POOL_TRIGTAB", env_str("XE_QSA_QK_POOL_TRIGTAB"));
    return f;
}

// Main startup validation: invalid values fail closed during parsing; flags
// require XE_KV_SLAB_TOKENS, and slab-mode requests validate their cross-flag
// prerequisites before the server listens.
inline void q4_slab_validate_recovered_opt_env(bool slab_tokens_requested, const Q4SlabRecoveredOptEnv& f) {
    if (!slab_tokens_requested) {
        if (f.qsa_slab_attn_fast) throw std::runtime_error("Fail-closed: XE_QSA_SLAB_ATTN_FAST requires XE_KV_SLAB_TOKENS");
        if (f.qsa_slab_attn_geom) throw std::runtime_error("Fail-closed: XE_QSA_SLAB_ATTN_GEOM requires XE_KV_SLAB_TOKENS");
        if (f.qsa_slab_attn_geom2) throw std::runtime_error("Fail-closed: XE_QSA_SLAB_ATTN_GEOM2 requires XE_KV_SLAB_TOKENS");
        if (f.qkv_slab_packed) throw std::runtime_error("Fail-closed: XE_QKV_SLAB_PACKED requires XE_KV_SLAB_TOKENS");
        if (f.qkv_slab_trig) throw std::runtime_error("Fail-closed: XE_QKV_SLAB_TRIG requires XE_KV_SLAB_TOKENS");
        if (f.qkv_slab_trig4) throw std::runtime_error("Fail-closed: XE_QKV_SLAB_TRIG4 requires XE_KV_SLAB_TOKENS");
        if (f.qkv_slab_fix) throw std::runtime_error("Fail-closed: XE_QKV_SLAB_FIX requires XE_KV_SLAB_TOKENS");
        if (f.qkv_slab_trigtab) throw std::runtime_error("Fail-closed: XE_QKV_SLAB_TRIGTAB requires XE_KV_SLAB_TOKENS");
        if (f.qk_pool_trigtab) throw std::runtime_error("Fail-closed: XE_QSA_QK_POOL_TRIGTAB requires XE_KV_SLAB_TOKENS");
        return;
    }
    if (f.qkv_slab_trig && !f.qkv_slab_packed)
        throw std::runtime_error("Fail-closed: XE_QKV_SLAB_TRIG=1 requires XE_QKV_SLAB_PACKED=1");
    if (f.qkv_slab_trig4 && !f.qkv_slab_packed)
        throw std::runtime_error("Fail-closed: XE_QKV_SLAB_TRIG4=1 requires XE_QKV_SLAB_PACKED=1");
    if (f.qkv_slab_fix && !f.qkv_slab_packed)
        throw std::runtime_error("Fail-closed: XE_QKV_SLAB_FIX=1 requires XE_QKV_SLAB_PACKED=1");
}

// Engine effective flags: a slab-disabled baseline engine ignores outer slab-only
// env flags (in-process handoff baseline construction), while the slab engine
// honors them. Strict parsing still runs before this mask so invalid 0|1 values
// fail closed in both cases.
inline Q4SlabRecoveredOptEnv q4_slab_effective_recovered_opt_env(bool slab_enabled,
                                                                 const Q4SlabRecoveredOptEnv& parsed) {
    return slab_enabled ? parsed : Q4SlabRecoveredOptEnv{};
}

struct Q4SlabBatchSuffixPlan {
    bool use_batch = false;
    int chunk_tokens = 0; // 0 when falling back to the M=1 replay path
    int chunks = 0;       // ceil(suffix_tokens / chunk_tokens) when use_batch
    bool exact_rows = false; // strict M<=8 M-invariant row budget requested
    bool operator==(const Q4SlabBatchSuffixPlan&) const = default;
};

// Decide between the M=1 replay fallback and chunked/batched suffix ingestion. Any
// unsupported feature (vision/mRoPE, MTP, structured output, thinking budget, poisoned
// slab graph, short-context slab) or a degenerate suffix (<2 tokens) falls back to M=1.
// exact_rows caps the chunk at the M-invariant decode/verify row budget (8); malformed
// explicit configuration fails closed.
inline Q4SlabBatchSuffixPlan q4_slab_plan_batch_suffix(
        bool enabled, int suffix_tokens, int chunk_limit, int max_batch,
        bool engine_batch_ready, bool long_context, bool vision_active, bool has_mtp,
        bool structured, bool thinking_budget, bool graph_poisoned, bool exact_rows = false) {
    if (!enabled) return {};
    if (chunk_limit < kQ4SlabBatchSuffixChunkMin || chunk_limit > kQ4SlabBatchSuffixChunkMax ||
        max_batch < kQ4SlabBatchSuffixChunkMin || chunk_limit > max_batch) {
        throw std::runtime_error(
            "Fail-closed: slab batch suffix chunk " + std::to_string(chunk_limit) +
            " must be in [" + std::to_string(kQ4SlabBatchSuffixChunkMin) + ", " +
            std::to_string(std::min(kQ4SlabBatchSuffixChunkMax, max_batch)) + "]");
    }
    if (exact_rows && chunk_limit > kQ4SlabBatchSuffixExactRows) {
        throw std::runtime_error(
            "Fail-closed: slab batch exact-row chunk " + std::to_string(chunk_limit) +
            " exceeds M-invariant row budget " + std::to_string(kQ4SlabBatchSuffixExactRows));
    }
    if (suffix_tokens < 2 || !engine_batch_ready || !long_context || vision_active ||
        has_mtp || structured || thinking_budget || graph_poisoned) {
        return {};
    }
    const int chunks = (suffix_tokens + chunk_limit - 1) / chunk_limit;
    return {true, chunk_limit, chunks, exact_rows};
}

// Tile rows of one layer's QSA top-512 selections so the union of selected groups a tile maps
// into the slab cache fits alongside the pinned batch tail groups. Validates every row's
// selected groups against that row's complete-group count (fail closed).
struct Q4SlabSelTile {
    int row0 = 0;
    int rows = 0;
    int distinct_groups = 0;
    bool operator==(const Q4SlabSelTile&) const = default;
};

inline std::vector<Q4SlabSelTile> q4_slab_plan_selection_tiles(
        const int32_t* sel_groups, int rows, int pos0, int num_groups,
        int num_slots, int pinned_slots, int max_tile_rows = 0,
        std::vector<std::vector<int>>* tile_groups_out = nullptr) {
    if (rows < 0 || pos0 < 0 || num_groups <= 0 || num_slots <= 0 || pinned_slots < 0 ||
        pinned_slots >= num_slots) {
        throw std::runtime_error("Fail-closed: slab selection tile invalid geometry");
    }
    if (tile_groups_out) tile_groups_out->clear();
    if (rows == 0) return {};
    if (sel_groups == nullptr) {
        throw std::runtime_error("Fail-closed: slab selection tile null sel_groups");
    }
    const int budget = num_slots - pinned_slots;
    if (budget <= 0) {
        throw std::runtime_error("Fail-closed: slab selection tile has no free slot budget after " +
                                 std::to_string(pinned_slots) + " pinned slots");
    }
    std::vector<Q4SlabSelTile> tiles;
    std::vector<int> stamp((size_t)num_groups, -1);
    int tile_stamp = 0;
    int row = 0;
    while (row < rows) {
        ++tile_stamp;
        int distinct = 0;
        int end = row;
        std::vector<int> added;
        added.reserve(kQ4SlabSelGroups);
        std::vector<int> tile_unique;
        if (tile_groups_out) tile_unique.reserve(kQ4SlabSelGroups * 2);
        while (end < rows && (max_tile_rows <= 0 || end - row < max_tile_rows)) {
            const int pos = pos0 + end;
            if (pos < 0 || pos / 4 >= num_groups) {
                throw std::runtime_error("Fail-closed: slab batch row position out of range");
            }
            const int complete_groups = (pos + 1) >> 2;
            added.clear();
            const int32_t* sel = sel_groups + (size_t)end * kQ4SlabSelGroups;
            bool overflow = false;
            for (int i = 0; i < kQ4SlabSelGroups; ++i) {
                const int g = sel[i];
                if (g == -1) continue;
                if (g < 0 || g >= complete_groups || g >= num_groups) {
                    throw std::runtime_error("Fail-closed: slab batch sel_groups out of range at row " +
                                             std::to_string(end) + " index " + std::to_string(i) +
                                             " (group " + std::to_string(g) + ", complete " +
                                             std::to_string(complete_groups) + ")");
                }
                if (stamp[(size_t)g] == tile_stamp) continue;
                if (distinct + (int)added.size() >= budget) {
                    overflow = true;
                    break;
                }
                stamp[(size_t)g] = tile_stamp;
                added.push_back(g);
            }
            if (overflow) {
                for (int g : added) stamp[(size_t)g] = -1;
                break;
            }
            distinct += (int)added.size();
            if (tile_groups_out) tile_unique.insert(tile_unique.end(), added.begin(), added.end());
            ++end;
        }
        if (end == row) {
            throw std::runtime_error(
                "Fail-closed: slab batch row selects more groups than the tile slot budget");
        }
        tiles.push_back({row, end - row, distinct});
        if (tile_groups_out) tile_groups_out->push_back(std::move(tile_unique));
        row = end;
    }
    return tiles;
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
