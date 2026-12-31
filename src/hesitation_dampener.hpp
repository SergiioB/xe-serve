// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in hesitation-spiral dampener & early-close trigger for <think> reasoning blocks.
//
// Zero overhead and bit-exact ndiff == 0 when disabled (all thresholds == 0 and spiral_monitor == false).
// Design:
//   - Causal, streaming, zero-allocation word-boundary matcher over decoded token text inside <think>,
//     so detection works identically whether a word is 1 token (Qwen4 "Hmm") or 2 tokens (Muse "H"+"mm").
//     Word matching is case-sensitive against the configured list (default: {"Hmm", "hmm", "Actually"}).
//   - Dynamic single-token ID resolution for soft logit bias: only single-token encodings of the
//     configured hesitation words are biased (never a subword prefix like "H").
//   - Strictly scoped to ThinkingBudget::Phase::InThink: never counts or biases tokens outside <think>.
//   - Integrates with ThinkingBudget::trigger_spiral() on Qwen4 batched/MTP paths (DFlash fails closed).

#include "json_mini.hpp"
#include "thinking_budget.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xe2 {

// Sentinel thinking budget used when only hesitation early-close or SpiralMonitor is active
// (so ThinkingBudget tracks BeforeThink -> InThink -> Closed and trigger_spiral() fires).
inline constexpr int kHesitationSentinelBudget = 1 << 20;

// Maximum single-token hesitation IDs stored inline for zero-alloc hot-path bias application.
inline constexpr size_t kMaxHesitationBiasIds = 16;
inline constexpr size_t kMaxHesitationWords = 8;
inline constexpr size_t kMaxHesitationWordLen = 24;

inline std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline std::string lower_trimmed(std::string_view raw) {
    raw = trim_ascii(raw);
    std::string low;
    low.reserve(raw.size());
    for (unsigned char c : raw) low.push_back(static_cast<char>(std::tolower(c)));
    return low;
}

// Default word preset validated on 19 Qwen4 runs (same 364 prompts; 100% recall at >=8, 98.4% at >=10, 0.70% FPR).
inline std::vector<std::string> hesitation_preset_words(std::string_view preset) {
    const std::string low = lower_trimmed(preset);
    if (low.empty() || low == "default" || low == "qwen4" || low == "hmm_act") {
        return {"Hmm", "hmm", "Actually"};
    }
    if (low == "extended" || low == "wait" || low == "hmm_act_wait") {
        return {"Hmm", "hmm", "Actually", "Wait"};
    }
    if (low == "all" || low == "cross_family") {
        return {"Hmm", "hmm", "Actually", "Wait", "Alternatively"};
    }
    if (low == "none" || low == "off") {
        return {};
    }
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= preset.size()) {
        const size_t comma = preset.find(',', start);
        const std::string_view part = trim_ascii(
            preset.substr(start, comma == std::string_view::npos ? preset.size() - start : comma - start));
        if (!part.empty() && part.size() <= kMaxHesitationWordLen && out.size() < kMaxHesitationWords) {
            out.emplace_back(part);
        }
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return out;
}

inline bool valid_hesitation_preset_or_csv(std::string_view raw, std::string& err) {
    const std::string low = lower_trimmed(raw);
    if (low.empty() || low == "default" || low == "qwen4" || low == "hmm_act" ||
        low == "extended" || low == "wait" || low == "hmm_act_wait" ||
        low == "all" || low == "cross_family" || low == "none" || low == "off") {
        return true;
    }
    size_t count = 0;
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string_view part = trim_ascii(
            raw.substr(start, comma == std::string_view::npos ? raw.size() - start : comma - start));
        if (part.empty() || part.size() > kMaxHesitationWordLen) {
            err = "hesitation_phrases entries must be 1.." + std::to_string(kMaxHesitationWordLen) + " ASCII letters";
            return false;
        }
        for (unsigned char c : part) {
            if (!std::isalpha(c)) {
                err = "hesitation_phrases entries must contain only ASCII letters";
                return false;
            }
        }
        if (++count > kMaxHesitationWords) {
            err = "hesitation_phrases supports at most " + std::to_string(kMaxHesitationWords) + " entries";
            return false;
        }
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return count > 0;
}

// Resolves single-token IDs for each configured word (bare and leading-space forms) via any Tokenizer
// exposing `std::vector<int32_t> encode(const std::string&, bool) const`.
template <class TokenizerT>
inline std::vector<int32_t> resolve_hesitation_bias_ids(const TokenizerT& tok,
                                                        const std::vector<std::string>& words) {
    std::vector<int32_t> ids;
    const auto try_add = [&](const std::string& form) {
        const auto enc = tok.encode(form, false);
        if (enc.size() == 1 && enc[0] >= 0) {
            if (std::find(ids.begin(), ids.end(), enc[0]) == ids.end() && ids.size() < kMaxHesitationBiasIds) {
                ids.push_back(enc[0]);
            }
        }
    };
    for (const auto& w : words) {
        if (w.empty()) continue;
        try_add(w);
        try_add(" " + w);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

struct HesitationConfig {
    int dampen_at = 0;            // 0 = disabled; >= 1 enables soft negative logit bias once count >= dampen_at
    float dampen_bias = -4.0f;    // additive logit bias applied to resolved single-token IDs (<= 0, >= -50)
    int close_at = 0;             // 0 = disabled; >= 1 calls ThinkingBudget::trigger_spiral() once count >= close_at
    bool spiral_monitor = false;  // opt-in generic SpiralMonitor (entity-repeat detector) wired to trigger_spiral()
    bool word_match = true;       // true = causal word-boundary text match (cross-family); false = token-ID count only
    std::string phrases = "default";
    std::vector<int32_t> bias_ids;
    std::vector<std::string> words;

    bool enabled() const noexcept {
        return dampen_at > 0 || close_at > 0 || spiral_monitor;
    }
    bool needs_think_tracking() const noexcept {
        return enabled();
    }
    bool needs_close_trigger() const noexcept {
        return close_at > 0 || spiral_monitor;
    }
    bool has_soft_bias() const noexcept {
        return dampen_at > 0 && dampen_bias < 0.0f && !bias_ids.empty();
    }

    bool validate(std::string& err) const {
        if (dampen_at < 0 || dampen_at > 10000) {
            err = "hesitation_dampen_at must be an integer in [0, 10000]";
            return false;
        }
        if (close_at < 0 || close_at > 10000) {
            err = "hesitation_close_at must be an integer in [0, 10000]";
            return false;
        }
        if (dampen_at > 0 && close_at > 0 && close_at < dampen_at) {
            err = "hesitation_close_at must be >= hesitation_dampen_at when both are enabled";
            return false;
        }
        if (!std::isfinite(dampen_bias) || dampen_bias > 0.0f || dampen_bias < -50.0f) {
            err = "hesitation_dampen_bias must be a finite number in [-50, 0]";
            return false;
        }
        if (dampen_at > 0 && !(dampen_bias < 0.0f)) {
            err = "hesitation_dampen_bias must be strictly negative when hesitation_dampen_at > 0";
            return false;
        }
        if (!valid_hesitation_preset_or_csv(phrases, err)) return false;
        const std::string low = lower_trimmed(phrases);
        if ((dampen_at > 0 || close_at > 0) && (low == "none" || low == "off")) {
            err = "hesitation_phrases cannot be 'none' or 'off' when hesitation_dampen_at or hesitation_close_at > 0";
            return false;
        }
        return true;
    }
};

// Parses optional hesitation dampener / spiral monitor overrides from an OpenAI-shaped request body.
// Fail-closed: rejects invalid types, negative/out-of-range thresholds, positive or non-finite biases.
inline bool parse_hesitation_config(const JsonVal& body, const HesitationConfig& defaults,
                                    HesitationConfig& out, std::string& err) {
    out = defaults;
    const auto read_opt_int = [&](const char* key, int& dst) -> bool {
        if (!body.has(key) || body.at(key).type == JsonVal::Null) return true;
        const auto& v = body.at(key);
        if (v.type != JsonVal::Number || !std::isfinite(v.num) || std::floor(v.num) != v.num ||
            v.num < 0.0 || v.num > 10000.0) {
            err = std::string(key) + " must be an integer in [0, 10000]";
            return false;
        }
        dst = static_cast<int>(v.num);
        return true;
    };
    const auto read_opt_bool = [&](const char* key, bool& dst) -> bool {
        if (!body.has(key) || body.at(key).type == JsonVal::Null) return true;
        const auto& v = body.at(key);
        if (v.type != JsonVal::Bool) {
            err = std::string(key) + " must be a boolean";
            return false;
        }
        dst = v.b;
        return true;
    };
    if (!read_opt_int("hesitation_dampen_at", out.dampen_at)) return false;
    if (!read_opt_int("hesitation_close_at", out.close_at)) return false;
    if (!read_opt_bool("spiral_monitor", out.spiral_monitor)) return false;
    if (!read_opt_bool("hesitation_word_match", out.word_match)) return false;
    if (body.has("hesitation_dampen_bias") && body.at("hesitation_dampen_bias").type != JsonVal::Null) {
        const auto& v = body.at("hesitation_dampen_bias");
        if (v.type != JsonVal::Number || !std::isfinite(v.num) || v.num > 0.0 || v.num < -50.0) {
            err = "hesitation_dampen_bias must be a finite number in [-50, 0]";
            return false;
        }
        out.dampen_bias = static_cast<float>(v.num);
    }
    if (body.has("hesitation_phrases") && body.at("hesitation_phrases").type != JsonVal::Null) {
        const auto& v = body.at("hesitation_phrases");
        if (v.type != JsonVal::String) {
            err = "hesitation_phrases must be a string";
            return false;
        }
        out.phrases = v.str;
        // Force re-resolution by the caller using the server's tokenizer.
        out.bias_ids.clear();
        out.words.clear();
    }
    if (out.enabled() && out.words.empty()) {
        out.words = hesitation_preset_words(out.phrases);
    }
    return out.validate(err);
}

// Per-request zero-allocation runtime state for hesitation counting, soft logit bias,
// and optional SpiralMonitor integration.
class HesitationDampener {
public:
    HesitationDampener() noexcept = default;

    explicit HesitationDampener(const HesitationConfig& cfg) noexcept {
        configure(cfg);
    }

    void configure(const HesitationConfig& cfg) noexcept {
        dampen_at_ = cfg.dampen_at;
        dampen_bias_ = std::isfinite(cfg.dampen_bias) ? std::clamp(cfg.dampen_bias, -50.0f, 0.0f) : 0.0f;
        close_at_ = cfg.close_at;
        spiral_enabled_ = cfg.spiral_monitor;
        word_match_ = cfg.word_match;
        n_bias_ids_ = 0;
        for (int32_t id : cfg.bias_ids) {
            if (id >= 0 && n_bias_ids_ < kMaxHesitationBiasIds) bias_ids_[n_bias_ids_++] = id;
        }
        n_words_ = 0;
        for (const auto& w : cfg.words) {
            if (w.empty() || w.size() > kMaxHesitationWordLen || n_words_ >= kMaxHesitationWords) continue;
            word_lens_[n_words_] = static_cast<uint8_t>(w.size());
            for (size_t i = 0; i < w.size(); ++i) word_buf_[n_words_][i] = w[i];
            ++n_words_;
        }
        reset();
    }

    void reset() noexcept {
        count_ = 0;
        cur_len_ = 0;
        cur_overflow_ = false;
        prev_was_word_ = false;
        close_tripped_ = false;
        spiral_tripped_ = false;
        bias_steps_ = 0;
        if (spiral_enabled_) spiral_.reset();
    }

    bool enabled() const noexcept {
        return dampen_at_ > 0 || close_at_ > 0 || spiral_enabled_;
    }
    bool spiral_enabled() const noexcept { return spiral_enabled_; }
    bool word_match() const noexcept { return word_match_; }
    bool needs_token_text() const noexcept {
        return (word_match_ && (dampen_at_ > 0 || close_at_ > 0)) || spiral_enabled_;
    }
    int count() const noexcept { return count_; }
    bool close_tripped() const noexcept { return close_tripped_; }
    bool spiral_tripped() const noexcept { return spiral_tripped_; }
    uint64_t bias_steps() const noexcept { return bias_steps_; }
    float dampen_bias() const noexcept { return dampen_bias_; }
    size_t num_bias_ids() const noexcept { return n_bias_ids_; }

    // True when soft logit bias must be applied on the next decode step (strictly while in <think>).
    bool dampening_active(bool in_think) const noexcept {
        return in_think && dampen_at_ > 0 && dampen_bias_ < 0.0f && n_bias_ids_ > 0 && count_ >= dampen_at_;
    }

    // Apply negative additive logit bias in place to resolved single-token hesitation IDs.
    // Preserves -inf/+inf/NaN semantics without touching any other vocabulary entry.
    void apply_bias_to_logits(float* logits, int vocab) noexcept {
        if (!logits || vocab <= 0 || n_bias_ids_ == 0 || dampen_bias_ >= 0.0f) return;
        ++bias_steps_;
        for (size_t i = 0; i < n_bias_ids_; ++i) {
            const int32_t id = bias_ids_[i];
            if (id >= 0 && id < vocab && std::isfinite(logits[id])) {
                logits[id] += dampen_bias_;
            }
        }
    }

    // Observe one committed generated token and its raw decoded text piece.
    // Returns true if this token tripped an early-close rule (caller should invoke tb.trigger_spiral()).
    // Zero-overhead immediate return when disabled or outside <think>.
    bool observe_token(int32_t tok, std::string_view piece, bool in_think) noexcept {
        if (!enabled() || !in_think) return false;
        bool trip = false;

        if (!word_match_) {
            // Fast exact token-ID counting path.
            for (size_t i = 0; i < n_bias_ids_; ++i) {
                if (bias_ids_[i] == tok) {
                    ++count_;
                    break;
                }
            }
        } else if (dampen_at_ > 0 || close_at_ > 0) {
            // Causal streaming word-boundary matcher (chunk-boundary invariant).
            for (char raw : piece) {
                const unsigned char c = static_cast<unsigned char>(raw);
                const bool is_word_char = std::isalnum(c) || c == '_';
                if (is_word_char) {
                    if (!cur_overflow_) {
                        if (cur_len_ < kMaxHesitationWordLen) {
                            cur_buf_[cur_len_++] = raw;
                        } else {
                            cur_overflow_ = true;
                            cur_len_ = 0;
                        }
                    }
                    prev_was_word_ = true;
                } else {
                    if (prev_was_word_) {
                        flush_word();
                        prev_was_word_ = false;
                    }
                }
            }
        }

        if (close_at_ > 0 && !close_tripped_ && count_ >= close_at_) {
            close_tripped_ = true;
            trip = true;
        }
        if (spiral_enabled_ && !spiral_tripped_) {
            if (spiral_.observe_text(piece)) {
                spiral_tripped_ = true;
                trip = true;
            }
        }
        return trip;
    }

    // Convenience helper that integrates directly with ThinkingBudget.
    void observe_and_apply(int32_t tok, std::string_view piece, ThinkingBudget& tb) noexcept {
        if (!enabled()) return;
        const bool in_think = (tb.phase() == ThinkingBudget::Phase::InThink);
        if (observe_token(tok, piece, in_think)) {
            tb.trigger_spiral();
        }
    }

    struct SpecStepOutcome {
        bool stop_here = false;   // true: caller must stop verify BEFORE advancing to d+1
        bool trip_spiral = false; // true: caller must invoke tb.trigger_spiral() after apply_verify
    };

    // Per-token inline speculative verify step (exact serial parity).
    // Checks close_id/tool_id BEFORE calling observe_token() so behavior matches serial
    // observe_job_hesitation() identically, and updates `phase` in place.
    SpecStepOutcome observe_spec_token(int32_t tok, std::string_view piece,
                                       ThinkingBudget::Phase& phase,
                                       int open_id, int close_id, int tool_id,
                                       bool reopens, bool dampen_was_active) noexcept {
        if (!enabled()) return {};
        if (phase == ThinkingBudget::Phase::InThink) {
            if ((close_id >= 0 && tok == close_id) || (tool_id >= 0 && tok == tool_id)) {
                phase = ThinkingBudget::Phase::Closed;
                return {};
            }
            const bool tripped = observe_token(tok, piece, true);
            if (tripped) return {true, true};
            if (!dampen_was_active && dampening_active(true)) return {true, false};
            return {};
        }
        if (open_id >= 0 && tok == open_id &&
            (phase == ThinkingBudget::Phase::BeforeThink ||
             (phase == ThinkingBudget::Phase::Closed && reopens))) {
            phase = ThinkingBudget::Phase::InThink;
        }
        return {};
    }

private:
    void flush_word() noexcept {
        if (cur_overflow_) {
            cur_overflow_ = false;
            cur_len_ = 0;
            return;
        }
        if (cur_len_ == 0) return;
        const std::string_view w(cur_buf_.data(), cur_len_);
        cur_len_ = 0;
        for (size_t i = 0; i < n_words_; ++i) {
            if (w.size() == word_lens_[i]) {
                bool eq = true;
                for (size_t j = 0; j < w.size(); ++j) {
                    if (w[j] != word_buf_[i][j]) { eq = false; break; }
                }
                if (eq) {
                    ++count_;
                    return;
                }
            }
        }
    }

    int dampen_at_ = 0;
    float dampen_bias_ = -4.0f;
    int close_at_ = 0;
    bool spiral_enabled_ = false;
    bool word_match_ = true;
    int count_ = 0;
    bool close_tripped_ = false;
    bool spiral_tripped_ = false;
    uint64_t bias_steps_ = 0;

    std::array<int32_t, kMaxHesitationBiasIds> bias_ids_{};
    size_t n_bias_ids_ = 0;

    std::array<std::array<char, kMaxHesitationWordLen>, kMaxHesitationWords> word_buf_{};
    std::array<uint8_t, kMaxHesitationWords> word_lens_{};
    size_t n_words_ = 0;

    std::array<char, kMaxHesitationWordLen> cur_buf_{};
    size_t cur_len_ = 0;
    bool cur_overflow_ = false;
    bool prev_was_word_ = false;

    SpiralMonitor spiral_;
};

} // namespace xe2
