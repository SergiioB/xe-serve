// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "target_substring_core.hpp"
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace xe2::m5 {


class TargetSubstringMasker : public TargetSubstringCore {
public:
    using TargetSubstringCore::TargetSubstringCore;

    bool accept(int32_t token_id) {
        if (token_id < 0 || token_id >= vocab_->vocab_size || vocab_->is_special[token_id]) return false;
        TargetCursor next = cursor_;
        std::string_view suffix;
        if (!simulate_json_bytes(next, vocab_->raw_tok_bytes[token_id], &suffix)) return false;
        cursor_ = next;
        if (cursor_.closed()) outer_suffix_emitted_.assign(suffix);
        return true;
    }


    // Byte-exact variant used when the first constrained bytes are a suffix of a
    // tokenizer fragment that also carried the opening quote. State transitions are
    // identical to accept(token_id); this entry point exists only for schema-driven
    // string-boundary wiring and never bypasses the JSON escape transducer.
    bool accept_bytes(std::string_view bytes) {
        TargetCursor next = cursor_;
        std::string_view suffix;
        if (!simulate_json_bytes(next, bytes, &suffix)) return false;
        cursor_ = next;
        if (cursor_.closed()) outer_suffix_emitted_.assign(suffix);
        return true;
    }

    // Generates the EXACT 248K-vocab uint32_t bitmask (<= 32 KiB) matching xe2_logit_bitmask_f32.
    GrammarGpuMaskView prepare_gpu_bitmask(const std::set<int>& eos = {},
                                           int suppressed_token_id = -1,
                                           int vocab_size_override = 0) {
        using Kind = GrammarGpuMaskView::Kind;
        const int32_t V = vocab_size_override > 0 ? vocab_size_override : vocab_->vocab_size;
        const int32_t W = 1 + (V - 1) / 32;
        if (static_cast<int32_t>(mask_words_.size()) < W) mask_words_.resize(static_cast<size_t>(W), 0u);
        uint32_t* out = mask_words_.data();

        if (cursor_.closed()) {
            return {Kind::Passthrough, -1, suppressed_token_id, nullptr, 0, V};
        }

        const bool allow_u = index_->config.allow_unicode_escapes;
        const int32_t active_W = std::min(W, vocab_->num_words);

        if (cursor_.esc == EscapePhase::Normal) {
            if (!cursor_.linear_mode() && cursor_.utf8_rem == 0 &&
                index_->nodes[cursor_.sam_state].heavy_id >= 0) {
                // ---- Regime 1: Heavy Precomputed Bitmask (~0.8 us memcpy) ----
                last_regime_ = MaskRegime::HeavyPrecomputed;
                const int32_t h = index_->nodes[cursor_.sam_state].heavy_id;
                const uint32_t* src = index_->heavy_body_masks.data() + static_cast<size_t>(h) * vocab_->num_words;
                std::memcpy(out, src, static_cast<size_t>(active_W) * sizeof(uint32_t));
                if (W > active_W) std::memset(out + active_W, 0, static_cast<size_t>(W - active_W) * sizeof(uint32_t));

                // Closing tokens with q > 0 (matched raw_prefix >= 1, so matched_bytes + len >= 1)
                const uint64_t* hclose = index_->heavy_closing_bits.data() +
                                         static_cast<size_t>(h) * index_->closing_qgt0_words;
                for (int32_t w = 0; w < index_->closing_qgt0_words; ++w) {
                    uint64_t bits = hclose[w] & outer_.valid_qgt0_bits[w];
                    while (bits) {
                        const uint32_t b = static_cast<uint32_t>(std::countr_zero(bits));
                        const uint32_t cidx = static_cast<uint32_t>(w) * 64u + b;
                        const auto& ce = vocab_->closing_qgt0[cidx];
                        if (cursor_.matched_bytes + ce.raw_prefix.size() >= min_target_bytes_ &&
                            closing_candidate_permitted(ce)) {
                            set_bit(out, V, ce.token_id);
                        }
                        bits &= bits - 1ull;
                    }
                }
                // Dangling escape tokens (only ~75 bits = 2 uint64 words!)
                const uint64_t* hdang = index_->heavy_dangling_bits.data() +
                                        static_cast<size_t>(h) * index_->dangling_words;
                for (int32_t w = 0; w < index_->dangling_words; ++w) {
                    uint64_t bits = hdang[w];
                    while (bits) {
                        const uint32_t b = static_cast<uint32_t>(std::countr_zero(bits));
                        const uint32_t didx = static_cast<uint32_t>(w) * 64u + b;
                        set_bit(out, V, vocab_->dangling_tokens[didx].token_id);
                        bits &= bits - 1ull;
                    }
                }
            } else if (cursor_.linear_mode()) {
                // ---- Regime 2: Unique Occurrence Direct Linear Walk (~0.8 us) ----
                last_regime_ = MaskRegime::LinearUnique;
                std::memset(out, 0, static_cast<size_t>(W) * sizeof(uint32_t));
                walk_linear_into(out, V, vocab_->normal_trie, outer_.valid_qgt0_bits,
                                 vocab_->closing_qgt0, vocab_->dangling_tokens,
                                 cursor_.file_pos, cursor_.matched_bytes,
                                 cursor_.utf8_rem, cursor_.utf8_lead_hi, allow_u, /*at_root_trie=*/true);
            } else {
                // ---- Regime 3: Medium State Double-Sided Pruned (Trie x SAM) DFS ----
                last_regime_ = MaskRegime::MediumDfs;
                std::memset(out, 0, static_cast<size_t>(W) * sizeof(uint32_t));
                walk_sam_trie_into(out, V, vocab_->normal_trie, outer_.valid_qgt0_bits,
                                   vocab_->closing_qgt0, vocab_->dangling_tokens,
                                   cursor_.sam_state, cursor_.matched_bytes,
                                   cursor_.utf8_rem, cursor_.utf8_lead_hi, allow_u);
            }

            // Closing tokens starting immediately with '"' (q == 0)
            if (cursor_.utf8_rem == 0 && cursor_.matched_bytes >= min_target_bytes_ &&
                close_permitted_in_state(cursor_)) {
                for (int32_t tid : outer_.valid_q0_tokens) set_bit(out, V, tid);
            }
        } else if (cursor_.esc == EscapePhase::AfterBackslash) {
            // ---- Regime 4: Split Escape Right After '\' ----
            last_regime_ = MaskRegime::AfterBackslash;
            std::memset(out, 0, static_cast<size_t>(W) * sizeof(uint32_t));

            for (int k = 0; k < 8; ++k) {
                TargetCursor c2 = cursor_;
                c2.esc = EscapePhase::Normal;
                if (!advance_raw_byte(c2, kSingleEscapeByte[k])) continue;
                // Single-char escape token itself (e.g. "n", "t", "\"")
                for (int32_t tid : vocab_->after_bs_exact_toks[k]) set_bit(out, V, tid);

                // Multi-byte tokens starting with escape letter k (e.g. "n    ", "n\",")
                const auto& sub_trie = vocab_->after_bs_trie[k];
                // Also handle tokens like "\"\"" where raw_prefix after esc is empty and closes immediately
                if (sub_trie.nodes[0].extra_idx >= 0) {
                    const auto& ex0 = sub_trie.extras_vec[sub_trie.nodes[0].extra_idx];
                    for (uint32_t ci = ex0.close_begin; ci < ex0.close_end; ++ci) {
                        const uint32_t cidx = sub_trie.close_indices[ci];
                        if ((outer_.valid_after_bs_close_bits[cidx >> 6] & (1ull << (cidx & 63))) &&
                            c2.matched_bytes >= min_target_bytes_ &&
                            close_permitted_in_state(c2)) {
                            set_bit(out, V, vocab_->after_bs_closing[cidx].token_id);
                        }
                    }
                    for (uint32_t di = ex0.dang_begin; di < ex0.dang_end; ++di) {
                        const uint32_t didx = sub_trie.dang_indices[di];
                        if (dangling_valid_from_cursor(c2, vocab_->after_bs_dangling[didx], allow_u)) {
                            set_bit(out, V, vocab_->after_bs_dangling[didx].token_id);
                        }
                    }
                }
                if (c2.linear_mode()) {
                    walk_linear_into(out, V, sub_trie, outer_.valid_after_bs_close_bits,
                                     vocab_->after_bs_closing, vocab_->after_bs_dangling,
                                     c2.file_pos, c2.matched_bytes, 0, 0, allow_u, /*at_root_trie=*/false);
                } else {
                    walk_sam_trie_into(out, V, sub_trie, outer_.valid_after_bs_close_bits,
                                       vocab_->after_bs_closing, vocab_->after_bs_dangling,
                                       c2.sam_state, c2.matched_bytes, 0, 0, allow_u);
                }
            }

            // Tokens starting with 'u' (for \uXXXX escapes; tiny pre-filtered list)
            for (int32_t tid : vocab_->u_after_bs_tokens) {
                if (validate_token_exact(tid, allow_u)) set_bit(out, V, tid);
            }
        } else {
            // ---- Regime 5: Split \uXXXX or UTF-16 Surrogate Pair ----
            last_regime_ = MaskRegime::UnicodeEscape;
            std::memset(out, 0, static_cast<size_t>(W) * sizeof(uint32_t));
            emit_unicode_escape_tokens(out, V, allow_u);
        }

        // Apply EOS veto (cannot end generation inside an unclosed Target string!),
        // suppressed_token_id veto, and tail-word bit mask.
        for (int id : eos) clear_bit(out, V, id);
        if (suppressed_token_id >= 0) clear_bit(out, V, suppressed_token_id);
        if (V & 31) out[W - 1] &= (1u << (V & 31)) - 1u;

        // Detect ForcedSingle (|A| == 1) vs Bitmask (|A| > 1) vs empty (fail-closed)
        int32_t count = 0, last_tok = -1;
        for (int32_t w = 0; w < W; ++w) {
            const uint32_t word = out[w];
            if (!word) continue;
            last_tok = w * 32 + std::countr_zero(word);
            count += std::popcount(word);
            if (count > 1) break;
        }
        if (count == 0) {
            throw std::runtime_error("TargetSubstringMasker: no valid token can continue edit_file.Target");
        }
        return {count == 1 ? Kind::ForcedSingle : Kind::Bitmask,
                count == 1 ? last_tok : -1,
                suppressed_token_id,
                out,
                W,
                V};
    }

private:
    // Double-sided pruned DFS over (CompactByteTrie x LiveFileSamIndex)
    // Automatically drops into zero-overhead linear file walk whenever occ(sn) == 1!
    void walk_sam_trie_into(uint32_t* out, int32_t V,
                            const CompactByteTrie& trie,
                            const std::vector<uint64_t>& outer_close_bits,
                            const std::vector<ClosingTokenEntry>& close_tbl,
                            const std::vector<DanglingTokenEntry>& dang_tbl,
                            int32_t start_sn, uint32_t base_matched,
                            uint8_t start_rem, uint8_t start_lead,
                            bool allow_u) const noexcept {
        const bool is_normal_trie = (&trie == &vocab_->normal_trie);
        // Empty-prefix dangling tokens at root node 0
        if (start_rem == 0 && trie.nodes[0].extra_idx >= 0) {
            const auto& ex0 = trie.extras_vec[trie.nodes[0].extra_idx];
            for (uint32_t di = ex0.dang_begin; di < ex0.dang_end; ++di) {
                const uint32_t didx = trie.dang_indices[di];
                if (sam_has_valid_escape(start_sn, dang_tbl[didx], allow_u)) {
                    set_bit(out, V, dang_tbl[didx].token_id);
                }
            }
        }

        dfs_stack_.clear();
        dfs_stack_.push_back({0, start_sn, 0, start_rem, start_lead});
        while (!dfs_stack_.empty()) {
            const auto f = dfs_stack_.back();
            dfs_stack_.pop_back();

            const uint32_t s_beg = index_->nodes[f.sn].edge_begin;
            const uint32_t s_end = index_->nodes[f.sn + 1].edge_begin;
            const uint32_t s_deg = s_end - s_beg;
            const auto& tnode = trie.nodes[f.tn];
            const uint32_t t_deg = tnode.edge_count;
            if (s_deg == 0 || t_deg == 0) continue;

            auto visit_pair = [&](uint8_t ch, int32_t next_tn, int32_t next_sn) {
                uint8_t r2 = f.rem, l2 = f.lead;
                if (!utf8_step(ch, r2, l2)) return;
                const uint32_t d2 = f.depth + 1u;

                emit_body_node(out, V, trie, next_tn, start_rem,
                               is_normal_trie && (start_rem > 0 || (trie.nodes[next_tn].extra_flags & 4u)));

                const auto& child_tn = trie.nodes[next_tn];
                if (r2 == 0 && child_tn.extra_idx >= 0) {
                    const auto& ex = trie.extras_vec[child_tn.extra_idx];
                    const uint32_t total_m = base_matched + d2;
                    for (uint32_t ci = ex.close_begin; ci < ex.close_end; ++ci) {
                        const uint32_t cidx = trie.close_indices[ci];
                        const auto& ce = close_tbl[cidx];
                        if ((outer_close_bits[cidx >> 6] & (1ull << (cidx & 63))) &&
                            total_m >= min_target_bytes_ &&
                            ce.lead_cont_bytes == start_rem &&
                            close_permitted_at_sam(next_sn, total_m)) {
                            set_bit(out, V, ce.token_id);
                        }
                    }
                    for (uint32_t di = ex.dang_begin; di < ex.dang_end; ++di) {
                        const uint32_t didx = trie.dang_indices[di];
                        const auto& de = dang_tbl[didx];
                        if (de.lead_cont_bytes == start_rem && sam_has_valid_escape(next_sn, de, allow_u)) {
                            set_bit(out, V, de.token_id);
                        }
                    }
                }

                if (child_tn.edge_count == 0) return;
                if (index_->nodes[next_sn].occ == 1) {
                    walk_linear_into(out, V, trie, outer_close_bits, close_tbl, dang_tbl,
                                     static_cast<uint32_t>(index_->nodes[next_sn].first_pos + 1),
                                     base_matched, r2, l2, allow_u, is_normal_trie, next_tn, d2);
                } else {
                    dfs_stack_.push_back({next_tn, next_sn, d2, r2, l2});
                }
            };

            if (f.tn == 0) {
                // O(1) root_child lookup on Trie
                for (uint32_t e = s_beg; e < s_end; ++e) {
                    const uint8_t ch = index_->edge_ch[e];
                    const int32_t next_tn = trie.root_child[ch];
                    if (next_tn >= 0) visit_pair(ch, next_tn, index_->edge_to[e]);
                }
            } else if (s_deg <= t_deg) {
                for (uint32_t e = s_beg; e < s_end; ++e) {
                    const uint8_t ch = index_->edge_ch[e];
                    const int32_t next_tn = trie.child(f.tn, ch);
                    if (next_tn >= 0) visit_pair(ch, next_tn, index_->edge_to[e]);
                }
            } else {
                const uint32_t t_beg = tnode.edge_begin;
                for (uint32_t i = 0; i < t_deg; ++i) {
                    const uint8_t ch = trie.edge_ch[t_beg + i];
                    const int32_t next_sn = index_->next_state(f.sn, ch);
                    if (next_sn >= 0) visit_pair(ch, trie.edge_to[t_beg + i], next_sn);
                }
            }
        }
    }

    // Exact validation for a single token from `cursor_` (used only for tiny escape lists!)
    bool validate_token_exact(int32_t tid, bool allow_u) const noexcept {
        TargetCursor c = cursor_;
        std::string_view suffix;
        if (!simulate_json_bytes(c, vocab_->raw_tok_bytes[tid], &suffix)) return false;
        if (c.closed()) {
            return outer_.allow_suffix ? outer_.allow_suffix(suffix) : suffix.empty();
        }
        if (c.esc == EscapePhase::Normal) return true;
        // Token ended in a dangling escape state: verify at least one valid escape continuation exists!
        DanglingTokenEntry de;
        de.end_phase = c.esc;
        de.u_accum = c.u_accum;
        de.high_surr = c.high_surr;
        if (c.esc == EscapePhase::AfterBackslash) {
            de.kind = ParsedJsonToken::Kind::DanglingBs;
        } else if (c.esc >= EscapePhase::UHex0 && c.esc <= EscapePhase::UHex3) {
            de.kind = ParsedJsonToken::Kind::DanglingU;
            de.u_hex_count = static_cast<uint8_t>(c.esc) - static_cast<uint8_t>(EscapePhase::UHex0);
        } else {
            de.kind = ParsedJsonToken::Kind::DanglingSurr;
            de.u_hex_count = (c.esc >= EscapePhase::SurrU0)
                                 ? static_cast<uint8_t>(c.esc) - static_cast<uint8_t>(EscapePhase::SurrU0)
                                 : 0;
        }
        return dangling_valid_from_cursor(c, de, allow_u);
    }

    // Fast exact bitmask generation when mid-\uXXXX or mid-surrogate pair.
    // Enumerates reachable codepoints from current SAM state and intersects with normal_trie along
    // the exact required 1..4 hex bytes (case-insensitive) — O(reachable_cps), < 15 us!
    void emit_unicode_escape_tokens(uint32_t* out, int32_t V, bool allow_u) const {
        if (cursor_.esc == EscapePhase::SurrNeedBs) {
            for (int32_t tid : vocab_->bs_start_tokens) {
                if (validate_token_exact(tid, allow_u)) set_bit(out, V, tid);
            }
            return;
        }
        if (cursor_.esc == EscapePhase::SurrNeedU) {
            for (int32_t tid : vocab_->u_after_bs_tokens) {
                if (validate_token_exact(tid, allow_u)) set_bit(out, V, tid);
            }
            return;
        }

        // UHex0..UHex3 or SurrU0..SurrU3: collect valid next 16-bit code units and post-cp cursors
        const bool is_surr = (cursor_.esc >= EscapePhase::SurrU0);
        const int done = is_surr ? (static_cast<int>(cursor_.esc) - static_cast<int>(EscapePhase::SurrU0))
                                 : (static_cast<int>(cursor_.esc) - static_cast<int>(EscapePhase::UHex0));
        const int need = 4 - done; // 1..4 hex digits remaining

        struct ValidUnit {
            uint16_t unit;
            bool needs_low_surr;
            TargetCursor after_cp;
        };
        std::vector<ValidUnit> units;
        units.reserve(128);

        for_each_next_codepoint(cursor_, [&](uint32_t cp, const TargetCursor& nxt) {
            if (!is_surr) {
                if (!allow_u && (cp >= 0x20u || is_single_escapable_raw(static_cast<uint8_t>(cp)))) return;
                if (cp < 0x10000u) {
                    const uint16_t u = static_cast<uint16_t>(cp);
                    if ((u >> (4 * need)) == cursor_.u_accum) units.push_back({u, false, nxt});
                } else if (allow_u) {
                    const uint16_t hi = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
                    if ((hi >> (4 * need)) == cursor_.u_accum) units.push_back({hi, true, cursor_});
                }
            } else {
                if (!allow_u || cp < 0x10000u) return;
                const uint16_t hi = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
                if (hi != cursor_.high_surr) return;
                const uint16_t lo = static_cast<uint16_t>(0xDC00u + ((cp - 0x10000u) & 0x3FFu));
                if ((lo >> (4 * need)) == cursor_.u_accum) units.push_back({lo, false, nxt});
            }
        });

        // Walk normal_trie along the exact `need` remaining hex chars (both lower & upper hex)
        const auto& trie = vocab_->normal_trie;
        auto walk_hex = [&](auto&& self, int32_t tn, int step, const ValidUnit& vu) -> void {
            if (step == need) {
                // Token ended right after completing the 4 hex digits
                emit_body_node(out, V, trie, tn, 0, false);
                // Tokens continuing past the 4 hex digits (e.g., "3c;" or "0a\",")
                if (!vu.needs_low_surr) {
                    TargetCursor after = vu.after_cp;
                    after.esc = EscapePhase::Normal;
                    // Check closing/dangling directly at this completed hex node (e.g. "3c\"")
                    const auto& node = trie.nodes[tn];
                    if (node.extra_idx >= 0) {
                        const auto& ex = trie.extras_vec[node.extra_idx];
                        for (uint32_t ci = ex.close_begin; ci < ex.close_end; ++ci) {
                            const uint32_t cidx = trie.close_indices[ci];
                            if ((outer_.valid_qgt0_bits[cidx >> 6] & (1ull << (cidx & 63))) &&
                                after.matched_bytes >= min_target_bytes_ &&
                                close_permitted_in_state(after)) {
                                set_bit(out, V, vocab_->closing_qgt0[cidx].token_id);
                            }
                        }
                        for (uint32_t di = ex.dang_begin; di < ex.dang_end; ++di) {
                            const uint32_t didx = trie.dang_indices[di];
                            if (dangling_valid_from_cursor(after, vocab_->dangling_tokens[didx], allow_u)) {
                                set_bit(out, V, vocab_->dangling_tokens[didx].token_id);
                            }
                        }
                    }
                    // Continue walking remaining bytes after the hex digits against `after`
                    if (after.linear_mode()) {
                        walk_linear_into(out, V, trie, outer_.valid_qgt0_bits,
                                         vocab_->closing_qgt0, vocab_->dangling_tokens,
                                         after.file_pos, after.matched_bytes, 0, 0, allow_u, false, tn, 0);
                    } else {
                        // Small DFS from (tn, after.sam_state)
                        dfs_stack_.clear();
                        dfs_stack_.push_back({tn, after.sam_state, 0, 0, 0});
                        while (!dfs_stack_.empty()) {
                            const auto f = dfs_stack_.back();
                            dfs_stack_.pop_back();
                            const uint32_t sb = index_->nodes[f.sn].edge_begin;
                            const uint32_t se = index_->nodes[f.sn + 1].edge_begin;
                            for (uint32_t e = sb; e < se; ++e) {
                                const uint8_t ch = index_->edge_ch[e];
                                const int32_t ntn = trie.child(f.tn, ch);
                                if (ntn < 0) continue;
                                uint8_t r2 = f.rem, l2 = f.lead;
                                if (!utf8_step(ch, r2, l2)) continue;
                                const int32_t nsn = index_->edge_to[e];
                                emit_body_node(out, V, trie, ntn, 0, false);
                                if (r2 == 0 && trie.nodes[ntn].extra_idx >= 0) {
                                    const auto& ex = trie.extras_vec[trie.nodes[ntn].extra_idx];
                                    for (uint32_t ci = ex.close_begin; ci < ex.close_end; ++ci) {
                                        const uint32_t cidx = trie.close_indices[ci];
                                        if ((outer_.valid_qgt0_bits[cidx >> 6] & (1ull << (cidx & 63))) &&
                                            after.matched_bytes + f.depth + 1 >= min_target_bytes_ &&
                                            close_permitted_at_sam(nsn, after.matched_bytes + f.depth + 1)) {
                                            set_bit(out, V, vocab_->closing_qgt0[cidx].token_id);
                                        }
                                    }
                                    for (uint32_t di = ex.dang_begin; di < ex.dang_end; ++di) {
                                        const uint32_t didx = trie.dang_indices[di];
                                        if (sam_has_valid_escape(nsn, vocab_->dangling_tokens[didx], allow_u)) {
                                            set_bit(out, V, vocab_->dangling_tokens[didx].token_id);
                                        }
                                    }
                                }
                                if (trie.nodes[ntn].edge_count > 0) {
                                    if (index_->nodes[nsn].occ == 1) {
                                        walk_linear_into(out, V, trie, outer_.valid_qgt0_bits,
                                                         vocab_->closing_qgt0, vocab_->dangling_tokens,
                                                         static_cast<uint32_t>(index_->nodes[nsn].first_pos + 1),
                                                         after.matched_bytes, r2, l2, allow_u, false, ntn, f.depth + 1);
                                    } else {
                                        dfs_stack_.push_back({ntn, nsn, f.depth + 1, r2, l2});
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // High surrogate completed: a token like "83d\\" could continue into \uDC..
                    if (trie.nodes[tn].extra_idx >= 0) {
                        const auto& ex = trie.extras_vec[trie.nodes[tn].extra_idx];
                        for (uint32_t di = ex.dang_begin; di < ex.dang_end; ++di) {
                            const int32_t tid = vocab_->dangling_tokens[trie.dang_indices[di]].token_id;
                            if (validate_token_exact(tid, allow_u)) set_bit(out, V, tid);
                        }
                    }
                }
                return;
            }
            const int nib = (vu.unit >> (4 * (need - 1 - step))) & 0xFu;
            const uint8_t c_lo = static_cast<uint8_t>(nib < 10 ? ('0' + nib) : ('a' + nib - 10));
            const uint8_t c_hi = static_cast<uint8_t>(nib < 10 ? ('0' + nib) : ('A' + nib - 10));
            const int32_t ch1 = trie.child(tn, c_lo);
            if (ch1 >= 0) {
                if (step + 1 < need) emit_body_node(out, V, trie, ch1, 0, false);
                self(self, ch1, step + 1, vu);
            }
            if (c_hi != c_lo) {
                const int32_t ch2 = trie.child(tn, c_hi);
                if (ch2 >= 0) {
                    if (step + 1 < need) emit_body_node(out, V, trie, ch2, 0, false);
                    self(self, ch2, step + 1, vu);
                }
            }
        };

        for (const auto& vu : units) {
            walk_hex(walk_hex, 0, 0, vu);
        }
    }
};

} // namespace xe2::m5
