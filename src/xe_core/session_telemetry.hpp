// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: shared session timing, speculative counters, and console telemetry formatting.
//
// Pure header-only value types and printf helpers shared across all 10 model engines.
// Zero virtual dispatch, zero heap allocation, zero <string>/<iostream>/<mutex>/<functional>.

#include "xe_core/session_guards.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace xe2::core {

inline double xe_ms_between(std::chrono::steady_clock::time_point t0,
                            std::chrono::steady_clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline double xe_ms_since(std::chrono::steady_clock::time_point t0) noexcept {
    return xe_ms_between(t0, std::chrono::steady_clock::now());
}

struct XeSamplingBanner {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    bool has_min_p = false;
    int top_k = 0;
    uint64_t seed = 0;
    const char* mode = nullptr;
    const char* extra = nullptr;
};

struct XeSessionTiming {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    bool show_cached = false;

    constexpr int gen_after_first() const noexcept {
        return completion_tokens > 0 ? (completion_tokens - 1) : 0;
    }

    constexpr double prefill_tok_s() const noexcept {
        if (show_cached) {
            const int eff = prompt_tokens > cached_tokens ? (prompt_tokens - cached_tokens) : 1;
            const double ms = prefill_ms > 0.001 ? prefill_ms : 0.001;
            return static_cast<double>(eff) * 1000.0 / ms;
        }
        return prefill_ms > 0.0 ? (static_cast<double>(prompt_tokens) * 1000.0 / prefill_ms) : 0.0;
    }

    constexpr double decode_tok_s() const noexcept {
        const int n = gen_after_first();
        return (n > 0 && decode_ms > 0.0) ? (static_cast<double>(n) * 1000.0 / decode_ms) : 0.0;
    }
};

struct XeSpecCounters {
    int drafted = 0;
    int accepted = 0;
    int rounds = 0;
    int steps = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
    double sample_ms = 0.0;

    constexpr void record_round(int k, int acc) noexcept {
        drafted += k;
        if (k > 0) ++rounds;
        accepted += acc;
    }

    constexpr double accept_rate_pct() const noexcept {
        return drafted > 0 ? (100.0 * static_cast<double>(accepted) / static_cast<double>(drafted)) : 0.0;
    }

    constexpr double avg_tokens_per_step(int gen_after_first) const noexcept {
        const int denom = steps > 0 ? steps : 1;
        return static_cast<double>(gen_after_first) / static_cast<double>(denom);
    }

    constexpr double avg_round_tokens() const noexcept {
        return rounds > 0 ? (static_cast<double>(accepted + rounds) / static_cast<double>(rounds)) : 0.0;
    }
};

inline void xe_print_sampling_banner(const XeSamplingBanner& b, FILE* out = stdout) {
    const char* mode = b.mode ? b.mode : (b.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
    const char* extra = b.extra ? b.extra : "";
    if (b.has_min_p) {
        std::fprintf(out, "[sampling] temp=%.2f top_p=%.2f min_p=%.4f top_k=%d seed=%llu (%s%s)\n",
                     b.temperature, b.top_p, b.min_p, b.top_k,
                     static_cast<unsigned long long>(b.seed), mode, extra);
    } else {
        std::fprintf(out, "[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s%s)\n",
                     b.temperature, b.top_p, b.top_k,
                     static_cast<unsigned long long>(b.seed), mode, extra);
    }
}

inline void xe_print_prefill_summary(const XeSessionTiming& t, int first_tok, FILE* out = stdout) {
    if (t.show_cached) {
        std::fprintf(out, "[prefill] %d tokens (%d cached) in %.2f ms (%.1f tok/s), first_tok=%d\n",
                     t.prompt_tokens, t.cached_tokens, t.prefill_ms, t.prefill_tok_s(), first_tok);
    } else {
        std::fprintf(out, "[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                     t.prompt_tokens, t.prefill_ms, t.prefill_tok_s(), first_tok);
    }
}

inline void xe_print_prefill_aborted(int pos, int n_prompt, FILE* out = stdout) {
    std::fprintf(out, "[prefill] aborted after %d/%d tokens (client gone)\n", pos, n_prompt);
}

inline void xe_print_decode_header(const XeSessionTiming& t, int steps, bool show_steps = true,
                                   FILE* out = stdout) {
    if (show_steps) {
        std::fprintf(out, "\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                     t.gen_after_first(), steps, t.decode_ms, t.decode_tok_s());
    } else {
        std::fprintf(out, "\n[decode] %d tokens in %.2f ms -> %.2f tok/s",
                     t.gen_after_first(), t.decode_ms, t.decode_tok_s());
    }
}

inline void xe_print_spec_suffix(const XeSpecCounters& sc, int gen_after_first, int steps,
                                 FILE* out = stdout) {
    if (sc.drafted <= 0) return;
    XeSpecCounters tmp = sc;
    tmp.steps = steps;
    std::fprintf(out, " [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                 tmp.drafted, tmp.accepted, tmp.accept_rate_pct(), tmp.avg_tokens_per_step(gen_after_first));
}

inline void xe_print_guard_note(XeGuardStop stop, FILE* out = stdout) {
    if (stop != XeGuardStop::None) {
        std::fprintf(out, " [stopped=%s]", xe_guard_stop_reason(stop));
    }
}

inline void xe_print_nucleus_fallbacks(int fallbacks, const char* unit = "steps", FILE* out = stdout) {
    if (fallbacks > 0) {
        std::fprintf(out, " [top-p beyond the GPU top-64: %d %s]", fallbacks, unit);
    }
}

inline void xe_print_token_ids(const int* tokens, size_t n, FILE* out = stdout) {
    std::fprintf(out, "[tokens]");
    for (size_t i = 0; i < n; ++i) std::fprintf(out, " %d", tokens[i]);
    std::fprintf(out, "\n");
}

} // namespace xe2::core
