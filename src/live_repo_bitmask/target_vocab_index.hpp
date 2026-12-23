// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "compact_byte_trie.hpp"
#include "json_token.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <tokenizer.hpp>

namespace xe2::m5 {

// ============================================================================
// Model-Wide Shared TargetVocabIndex (Built Once per Model Load)
// ============================================================================

struct ClosingTokenEntry {
    int32_t token_id = -1;
    uint8_t lead_cont_bytes = 0;
    std::string raw_prefix;
    std::string outer_suffix;
};

struct DanglingTokenEntry {
    int32_t token_id = -1;
    ParsedJsonToken::Kind kind = ParsedJsonToken::Kind::DanglingBs;
    uint8_t lead_cont_bytes = 0;
    uint8_t u_hex_count = 0;
    uint16_t u_accum = 0;
    uint16_t high_surr = 0;
    EscapePhase end_phase = EscapePhase::AfterBackslash;
    std::string raw_prefix;
};

struct TokenMeta {
    uint8_t lead_cont_bytes = 0;
    bool all_cont_bytes = false;
    bool ends_mid_utf8 = false;
};

// Outer JSON follow-set after the closing '"' of `"Target": "..."`.
// Precomputed once per schema state (e.g., `,` / `}` / whitespace after Target).
struct OuterFollowMask {
    std::vector<int32_t> valid_q0_tokens;            // Closing tokens starting with '"' allowed by outer JSON
    std::vector<uint64_t> valid_qgt0_bits;           // Bit i == 1 iff closing_qgt0[i].outer_suffix is allowed
    std::vector<uint64_t> valid_after_bs_close_bits; // Same for after_bs closing tokens (per-escape)
    std::function<bool(std::string_view)> allow_suffix; // Exact fallback predicate for rare escape-closing tokens
};

class TargetVocabIndex {
public:
    int32_t vocab_size = 0;           // Logical model vocab size (e.g., 248,320)
    int32_t num_words = 0;            // 1 + (vocab_size - 1) / 32 (7,760 for 248,320 -> 31,040 B)
    double build_ms = 0.0;

    std::vector<std::string> raw_tok_bytes; // Exact decoded token bytes for id in [0, vocab_size)
    std::vector<uint8_t> is_special;        // 1 if special or empty
    std::vector<TokenMeta> body_meta;       // Metadata for PureBody tokens (indexed by token_id)

    CompactByteTrie normal_trie;

    // Closing tokens (contain unescaped '"')
    std::vector<ClosingTokenEntry> closing_q0;   // q == 0 (starts with '"')
    std::vector<ClosingTokenEntry> closing_qgt0; // q > 0 (raw_prefix + '"' + outer_suffix)

    // Dangling escape tokens (end in '\', "\u...", or surrogate tail)
    std::vector<DanglingTokenEntry> dangling_tokens;

    // Bitmask with 0 for any token that starts with UTF-8 continuation byte (0x80..0xBF)
    std::vector<uint32_t> not_utf8_cont_start_mask;

    // After-backslash sub-tries for each of the 8 single-char escapes: " \ / b f n r t
    // Each entry in after_bs_trie[k] is indexed by raw_unescaped(tok[1..]).
    std::array<CompactByteTrie, 8> after_bs_trie;
    std::array<std::vector<int32_t>, 8> after_bs_exact_toks; // single-char token equal to kSingleEscapeChar[k]
    std::vector<ClosingTokenEntry> after_bs_closing;         // tokens starting with esc + prefix + '"' + suffix
    std::vector<DanglingTokenEntry> after_bs_dangling;       // tokens starting with esc + prefix + dangling

    // Tiny pre-filtered lists for \uXXXX and surrogate-pair states
    std::vector<int32_t> u_after_bs_tokens;   // Tokens starting with 'u' followed by valid hex/JSON
    std::vector<int32_t> hex_start_tokens;    // Tokens starting with [0-9a-fA-F]
    std::vector<int32_t> bs_start_tokens;     // Tokens starting with '\' (for SurrNeedBs)

    // Statistics
    size_t count_pure_body = 0;
    size_t count_illegal = 0;

    static std::shared_ptr<TargetVocabIndex> build(const Tokenizer& tok, int32_t padded_vocab_size = 0) {
        const int32_t tv = static_cast<int32_t>(tok.vocab_size());
        const int32_t V = std::max(tv, padded_vocab_size);
        std::vector<std::string> pieces(V);
        std::vector<uint8_t> spec(V, 1);
        for (int32_t i = 0; i < tv; ++i) {
            if (tok.is_special_token(i)) continue;
            auto b = tok.decode_token_raw(i, true);
            if (b.empty()) continue;
            pieces[i] = std::move(b);
            spec[i] = 0;
        }
        return build_from_pieces(std::move(pieces), std::move(spec));
    }

    static std::shared_ptr<TargetVocabIndex> build_from_pieces(std::vector<std::string> pieces,
                                                               std::vector<uint8_t> spec) {
        const auto t0 = std::chrono::steady_clock::now();
        auto idx = std::make_shared<TargetVocabIndex>();
        idx->vocab_size = static_cast<int32_t>(pieces.size());
        idx->num_words = 1 + (idx->vocab_size - 1) / 32;
        idx->raw_tok_bytes = std::move(pieces);
        idx->is_special = std::move(spec);
        idx->body_meta.resize(idx->vocab_size);
        idx->not_utf8_cont_start_mask.assign(idx->num_words, ~0u);
        if (idx->vocab_size & 31) {
            idx->not_utf8_cont_start_mask.back() &= (1u << (idx->vocab_size & 31)) - 1u;
        }

        CompactByteTrie::Builder norm_b;
        std::array<CompactByteTrie::Builder, 8> bs_b;

        for (int32_t id = 0; id < idx->vocab_size; ++id) {
            if (idx->is_special[id] || idx->raw_tok_bytes[id].empty()) {
                ++idx->count_illegal;
                continue;
            }
            const std::string_view bytes = idx->raw_tok_bytes[id];

            // 1. Classify as Normal-state JSON fragment
            auto p = classify_json_fragment(bytes);
            if (p.kind == ParsedJsonToken::Kind::PureBody) {
                ++idx->count_pure_body;
                idx->body_meta[id] = {p.lead_cont_bytes, p.all_cont_bytes, p.ends_mid_utf8};
                if (p.lead_cont_bytes > 0) {
                    idx->not_utf8_cont_start_mask[id >> 5] &= ~(1u << (id & 31));
                }
                norm_b.add_body(p.raw_bytes, id, p.lead_cont_bytes > 0);
            } else if (p.kind == ParsedJsonToken::Kind::Closing) {
                ClosingTokenEntry ce{id, p.lead_cont_bytes, std::move(p.raw_bytes), std::move(p.outer_suffix)};
                if (ce.raw_prefix.empty()) {
                    idx->closing_q0.push_back(std::move(ce));
                } else {
                    const uint32_t cidx = static_cast<uint32_t>(idx->closing_qgt0.size());
                    norm_b.add_closing(ce.raw_prefix, cidx);
                    idx->closing_qgt0.push_back(std::move(ce));
                }
            } else if (p.kind == ParsedJsonToken::Kind::DanglingBs ||
                       p.kind == ParsedJsonToken::Kind::DanglingU ||
                       p.kind == ParsedJsonToken::Kind::DanglingSurr) {
                DanglingTokenEntry de;
                de.token_id = id;
                de.kind = p.kind;
                de.lead_cont_bytes = p.lead_cont_bytes;
                de.u_hex_count = p.u_hex_count;
                de.u_accum = p.u_accum;
                de.high_surr = p.high_surr;
                de.end_phase = p.end_phase;
                de.raw_prefix = std::move(p.raw_bytes);
                const uint32_t didx = static_cast<uint32_t>(idx->dangling_tokens.size());
                norm_b.add_dangling(de.raw_prefix, didx);
                idx->dangling_tokens.push_back(std::move(de));
            } else {
                ++idx->count_illegal;
            }

            // 2. Classify as AfterBackslash continuation
            const uint8_t b0 = static_cast<uint8_t>(bytes[0]);
            const int esc_k = single_escape_index(b0);
            if (esc_k >= 0) {
                const std::string_view rest = bytes.substr(1);
                if (rest.empty()) {
                    idx->after_bs_exact_toks[esc_k].push_back(id);
                } else {
                    auto pr = classify_json_fragment(rest);
                    if (pr.kind == ParsedJsonToken::Kind::PureBody && pr.lead_cont_bytes == 0) {
                        bs_b[esc_k].add_body(pr.raw_bytes, id, false);
                    } else if (pr.kind == ParsedJsonToken::Kind::Closing && pr.lead_cont_bytes == 0) {
                        const uint32_t cidx = static_cast<uint32_t>(idx->after_bs_closing.size());
                        ClosingTokenEntry ce{id, 0, std::move(pr.raw_bytes), std::move(pr.outer_suffix)};
                        bs_b[esc_k].add_closing(ce.raw_prefix, cidx);
                        idx->after_bs_closing.push_back(std::move(ce));
                    } else if ((pr.kind == ParsedJsonToken::Kind::DanglingBs ||
                                pr.kind == ParsedJsonToken::Kind::DanglingU ||
                                pr.kind == ParsedJsonToken::Kind::DanglingSurr) &&
                               pr.lead_cont_bytes == 0) {
                        const uint32_t didx = static_cast<uint32_t>(idx->after_bs_dangling.size());
                        DanglingTokenEntry de;
                        de.token_id = id;
                        de.kind = pr.kind;
                        de.u_hex_count = pr.u_hex_count;
                        de.u_accum = pr.u_accum;
                        de.high_surr = pr.high_surr;
                        de.end_phase = pr.end_phase;
                        de.raw_prefix = std::move(pr.raw_bytes);
                        bs_b[esc_k].add_dangling(de.raw_prefix, didx);
                        idx->after_bs_dangling.push_back(std::move(de));
                    }
                }
            } else if (b0 == 'u') {
                // Only tokens where bytes[1..min(len,5)) are hex digits can validly follow "\u"
                bool ok = true;
                const size_t check_n = std::min<size_t>(bytes.size(), 5);
                for (size_t j = 1; j < check_n; ++j) {
                    if (hex_digit_val(static_cast<uint8_t>(bytes[j])) < 0) { ok = false; break; }
                }
                if (ok) idx->u_after_bs_tokens.push_back(id);
            }

            if (hex_digit_val(b0) >= 0) {
                idx->hex_start_tokens.push_back(id);
            }
            if (b0 == '\\') {
                idx->bs_start_tokens.push_back(id);
            }
        }

        idx->normal_trie = norm_b.finish();
        for (int k = 0; k < 8; ++k) idx->after_bs_trie[k] = bs_b[k].finish();

        const auto t1 = std::chrono::steady_clock::now();
        idx->build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return idx;
    }

    // Builds an OuterFollowMask given any predicate `allow_suffix(std::string_view suffix_after_quote)`.
    // For xe-serve StructuredOutput integration, pass `[&](sv s){ return so.prefix_is_valid("\"" + s); }`.
    template <class SuffixPred>
    OuterFollowMask build_outer_follow_mask(SuffixPred&& allow_suffix) const {
        OuterFollowMask m;
        m.allow_suffix = allow_suffix;
        for (const auto& ce : closing_q0) {
            if (allow_suffix(ce.outer_suffix)) m.valid_q0_tokens.push_back(ce.token_id);
        }
        m.valid_qgt0_bits.assign((closing_qgt0.size() + 63) / 64, 0ull);
        for (size_t i = 0; i < closing_qgt0.size(); ++i) {
            if (allow_suffix(closing_qgt0[i].outer_suffix)) {
                m.valid_qgt0_bits[i >> 6] |= 1ull << (i & 63);
            }
        }
        m.valid_after_bs_close_bits.assign((after_bs_closing.size() + 63) / 64, 0ull);
        for (size_t i = 0; i < after_bs_closing.size(); ++i) {
            if (allow_suffix(after_bs_closing[i].outer_suffix)) {
                m.valid_after_bs_close_bits[i >> 6] |= 1ull << (i & 63);
            }
        }
        return m;
    }

    size_t memory_bytes() const noexcept {
        size_t b = normal_trie.memory_bytes()
                 + is_special.capacity()
                 + body_meta.capacity() * sizeof(TokenMeta)
                 + not_utf8_cont_start_mask.capacity() * sizeof(uint32_t)
                 + u_after_bs_tokens.capacity() * sizeof(int32_t)
                 + hex_start_tokens.capacity() * sizeof(int32_t)
                 + bs_start_tokens.capacity() * sizeof(int32_t);
        for (const auto& s : raw_tok_bytes) b += sizeof(std::string) + s.capacity();
        for (int k = 0; k < 8; ++k) b += after_bs_trie[k].memory_bytes();
        return b;
    }
};



} // namespace xe2::m5
