// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "line_window.hpp"
#include "target_vocab_index.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <fstream>
#include <thread>
#include <string>
#include <string_view>
#include <vector>

namespace xe2::m5 {

// ============================================================================
// Per-File Live Suffix Automaton + Bottom-Up Heavy-State Bitmasks
// ============================================================================

struct LiveFileSamConfig {
    int32_t heavy_occ_threshold = 512; // States with occ > threshold get precomputed bitmasks
    int32_t max_heavy_states = 512;    // Hard cap on heavy bitmask table (~15.5 MiB at V=248,320)
    bool allow_unicode_escapes = true; // Allow \uXXXX for any valid UTF-8 codepoint in file
};

struct LiveFileBuildStats {
    size_t file_bytes = 0;
    size_t sam_states = 0;
    size_t sam_edges_total = 0;
    size_t sam_edges_stored = 0; // Excludes occ==1 states (which use direct file_bytes walk)
    size_t heavy_states = 0;
    int32_t effective_heavy_threshold = 0;
    double sam_build_ms = 0.0;
    double heavy_mask_build_ms = 0.0;
    double total_build_ms = 0.0;
    size_t sam_memory_bytes = 0;
    size_t heavy_memory_bytes = 0;
    size_t total_memory_bytes = 0;
};

class LiveFileSamIndex {
public:
    struct SamNode {
        uint32_t edge_begin = 0; // CSR range in edge_ch/edge_to (empty when occ == 1)
        int32_t occ = 0;         // |endpos(u)|
        int32_t first_pos = -1;  // One exact ending offset in file_bytes (0-based; -1 for root)
        int32_t heavy_id = -1;   // >= 0: index into heavy_* tables
    };

    std::string file_path;
    std::string file_bytes;
    std::shared_ptr<const TargetVocabIndex> vocab;
    LiveFileSamConfig config;
    LiveFileBuildStats stats;

    std::vector<SamNode> nodes;
    std::vector<uint8_t> edge_ch;
    std::vector<int32_t> edge_to;
    std::array<int32_t, 256> root_child{};

    // Precomputed bitmasks for heavy states (occ > effective_heavy_threshold)
    // heavy_body_masks[h * num_words + w] holds all PureBody tokens valid from heavy state h
    std::vector<uint32_t> heavy_body_masks;
    int32_t closing_qgt0_words = 0;
    int32_t dangling_words = 0;
    std::vector<uint64_t> heavy_closing_bits;  // [h * closing_qgt0_words + w]
    std::vector<uint64_t> heavy_dangling_bits; // [h * dangling_words + w]

    inline uint32_t edge_end(int32_t u) const noexcept {
        return nodes[u + 1].edge_begin;
    }

    // Exact suffix-automaton occurrence count: the cardinality of the state's
    // endpos set, propagated in O(|SAM|) topological order during index build.
    inline int32_t occurrence_count(int32_t u) const noexcept {
        return (u >= 0 && static_cast<size_t>(u) + 1 < nodes.size()) ? nodes[u].occ : 0;
    }

    inline int32_t next_state(int32_t u, uint8_t ch) const noexcept {
        if (u == 0) return root_child[ch];
        const uint32_t beg = nodes[u].edge_begin;
        const uint32_t end = nodes[u + 1].edge_begin;
        const uint32_t cnt = end - beg;
        if (cnt == 0) return -1;
        const uint8_t* p = edge_ch.data() + beg;
        if (cnt <= 12) {
            for (uint32_t i = 0; i < cnt; ++i) {
                if (p[i] == ch) return edge_to[beg + i];
                if (p[i] > ch) return -1;
            }
            return -1;
        }
        uint32_t lo = 0, hi = cnt;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (p[mid] < ch) lo = mid + 1;
            else hi = mid;
        }
        if (lo < cnt && p[lo] == ch) return edge_to[beg + lo];
        return -1;
    }

    // Checks whether `u` (or linear `pos`) has at least one valid UTF-8 codepoint continuation
    // matching a given dangling escape criterion.
    inline bool has_valid_escape_after_pos(size_t pos, const DanglingTokenEntry& de,
                                           bool allow_u_esc) const noexcept {
        if (pos >= file_bytes.size()) return false;
        const uint8_t b = static_cast<uint8_t>(file_bytes[pos]);
        if (de.kind == ParsedJsonToken::Kind::DanglingBs) {
            if (is_single_escapable_raw(b)) return true;
            if (!allow_u_esc) {
                // RFC 8259 requires \u00XX for control chars without single-char shorthand
                return b < 0x20u;
            }
            uint32_t cp = 0;
            return decode_utf8_cp_at(file_bytes, pos, cp) > 0;
        }
        if (de.kind == ParsedJsonToken::Kind::DanglingU) {
            if (!allow_u_esc && b >= 0x20u) return false;
            uint32_t cp = 0;
            if (decode_utf8_cp_at(file_bytes, pos, cp) <= 0) return false;
            if (!allow_u_esc && (cp >= 0x20u || is_single_escapable_raw(static_cast<uint8_t>(cp)))) return false;
            const uint16_t unit = (cp < 0x10000u)
                                      ? static_cast<uint16_t>(cp)
                                      : static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
            const int shift = 4 * (4 - de.u_hex_count);
            return (unit >> shift) == de.u_accum;
        }
        if (de.kind == ParsedJsonToken::Kind::DanglingSurr) {
            if (!allow_u_esc) return false;
            uint32_t cp = 0;
            if (decode_utf8_cp_at(file_bytes, pos, cp) <= 0 || cp < 0x10000u) return false;
            const uint16_t hi = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
            if (hi != de.high_surr) return false;
            if (de.end_phase == EscapePhase::SurrNeedBs || de.end_phase == EscapePhase::SurrNeedU) return true;
            const uint16_t lo = static_cast<uint16_t>(0xDC00u + ((cp - 0x10000u) & 0x3FFu));
            const int shift = 4 * (4 - de.u_hex_count);
            return (lo >> shift) == de.u_accum;
        }
        return false;
    }

    static std::shared_ptr<LiveFileSamIndex> build(std::string path, std::string raw_bytes,
                                                   std::shared_ptr<const TargetVocabIndex> vocab_idx,
                                                   LiveFileSamConfig cfg = {}) {
        const auto t_start = std::chrono::steady_clock::now();
        auto idx = std::make_shared<LiveFileSamIndex>();
        idx->file_path = std::move(path);
        idx->file_bytes = std::move(raw_bytes);
        idx->vocab = std::move(vocab_idx);
        idx->config = cfg;
        idx->root_child.fill(-1);

        const size_t N = idx->file_bytes.size();
        idx->stats.file_bytes = N;

        // ---- Phase 1: Fast O(N) Flat-Pool SAM with O(1) High-Degree Slab ----
        struct BuildState {
            int32_t len = 0;
            int32_t link = -1;
            int32_t edge_head = -1;
            int32_t first_pos = -1;
            int32_t occ = 0;
            int32_t dense_id = -1; // >= 0: index into dense_tables (256-entry O(1) array for deg >= 8)
            uint16_t deg = 0;
        };
        struct BuildEdge {
            int32_t next;
            int32_t sibling;
            uint8_t ch;
        };

        std::vector<BuildState> bst;
        bst.reserve(2 * N + 2);
        bst.push_back({0, -1, -1, -1, 0, 0, 0}); // root starts with dense_id = 0

        std::vector<BuildEdge> bedges;
        bedges.reserve(3 * N + 4);

        // Dense 256-entry transition tables for high-degree states (deg >= 8), freed at end of build!
        std::vector<std::array<int32_t, 256>> dense_tables(1);
        dense_tables[0].fill(-1);

        auto promote_dense = [&](int32_t u) {
            const int32_t did = static_cast<int32_t>(dense_tables.size());
            dense_tables.emplace_back();
            dense_tables[did].fill(-1);
            for (int32_t e = bst[u].edge_head; e >= 0; e = bedges[e].sibling) {
                dense_tables[did][bedges[e].ch] = bedges[e].next;
            }
            bst[u].dense_id = did;
        };

        auto get_edge = [&](int32_t u, uint8_t c) -> int32_t {
            const int32_t did = bst[u].dense_id;
            if (did >= 0) return dense_tables[did][c];
            for (int32_t e = bst[u].edge_head; e >= 0; e = bedges[e].sibling) {
                if (bedges[e].ch == c) return bedges[e].next;
            }
            return -1;
        };

        auto add_new_edge = [&](int32_t u, uint8_t c, int32_t v) {
            const int32_t eid = static_cast<int32_t>(bedges.size());
            bedges.push_back({v, bst[u].edge_head, c});
            bst[u].edge_head = eid;
            ++bst[u].deg;
            const int32_t did = bst[u].dense_id;
            if (did >= 0) {
                dense_tables[did][c] = v;
            } else if (bst[u].deg == 32) {
                promote_dense(u);
            }
        };

        auto replace_edge = [&](int32_t u, uint8_t c, int32_t old_v, int32_t new_v) -> bool {
            const int32_t did = bst[u].dense_id;
            if (did >= 0) {
                if (dense_tables[did][c] != old_v) return false;
                dense_tables[did][c] = new_v;
                for (int32_t e = bst[u].edge_head; e >= 0; e = bedges[e].sibling) {
                    if (bedges[e].ch == c) { bedges[e].next = new_v; break; }
                }
                return true;
            }
            for (int32_t e = bst[u].edge_head; e >= 0; e = bedges[e].sibling) {
                if (bedges[e].ch == c) {
                    if (bedges[e].next != old_v) return false;
                    bedges[e].next = new_v;
                    return true;
                }
            }
            return false;
        };

        // end_state[p] = non-clone SAM state created after appending file_bytes[p]
        // (for continuation starting at p+1). For p = 0 continuation, state is 0 (root).
        std::vector<int32_t> end_state(N, 0);
        int32_t last = 0;
        for (size_t i = 0; i < N; ++i) {
            const uint8_t c = static_cast<uint8_t>(idx->file_bytes[i]);
            const int32_t cur = static_cast<int32_t>(bst.size());
            bst.push_back({bst[last].len + 1, -1, -1, static_cast<int32_t>(i), 1, -1, 0});
            end_state[i] = cur;

            int32_t p = last;
            int32_t q = -1;
            while (p != -1) {
                q = get_edge(p, c);
                if (q != -1) break;
                add_new_edge(p, c, cur);
                p = bst[p].link;
            }
            if (p == -1) {
                bst[cur].link = 0;
            } else if (bst[p].len + 1 == bst[q].len) {
                bst[cur].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(bst.size());
                int32_t clone_did = -1;
                if (bst[q].dense_id >= 0) {
                    clone_did = static_cast<int32_t>(dense_tables.size());
                    dense_tables.push_back(dense_tables[bst[q].dense_id]);
                }
                bst.push_back({bst[p].len + 1, bst[q].link, -1, bst[q].first_pos, 0, clone_did, 0});
                // Clone q's outgoing edge list
                for (int32_t e = bst[q].edge_head; e >= 0; e = bedges[e].sibling) {
                    const int32_t eid = static_cast<int32_t>(bedges.size());
                    bedges.push_back({bedges[e].next, bst[clone].edge_head, bedges[e].ch});
                    bst[clone].edge_head = eid;
                    ++bst[clone].deg;
                }
                while (p != -1 && replace_edge(p, c, q, clone)) {
                    p = bst[p].link;
                }
                bst[q].link = bst[cur].link = clone;
            }
            last = cur;
        }
        dense_tables.clear();
        dense_tables.shrink_to_fit();

        const size_t S = bst.size();
        // Counting-sort states by len for topological suffix-link propagation
        std::vector<int32_t> cnt(N + 1, 0), order(S);
        for (size_t i = 0; i < S; ++i) ++cnt[bst[i].len];
        for (size_t i = 1; i <= N; ++i) cnt[i] += cnt[i - 1];
        for (int32_t i = static_cast<int32_t>(S) - 1; i >= 0; --i) order[--cnt[bst[i].len]] = i;
        for (size_t i = S - 1; i > 0; --i) {
            const int32_t v = order[i];
            if (bst[v].link >= 0) bst[bst[v].link].occ += bst[v].occ;
        }
        bst[0].occ = static_cast<int32_t>(N + 1); // root matches all start positions [0..N]

        // Compact into final CSR arrays, OMITTING outgoing edges of occ==1 states
        idx->nodes.resize(S + 1); // +1 sentinel for edge_end(S-1)
        size_t stored_edges = 0, total_edges = 0;
        for (size_t u = 0; u < S; ++u) {
            total_edges += bst[u].deg;
            if (bst[u].occ > 1) stored_edges += bst[u].deg;
        }
        idx->edge_ch.resize(stored_edges);
        idx->edge_to.resize(stored_edges);

        std::vector<std::pair<uint8_t, int32_t>> tmp;
        tmp.reserve(256);
        uint32_t off = 0;
        for (size_t u = 0; u < S; ++u) {
            idx->nodes[u].edge_begin = off;
            idx->nodes[u].occ = bst[u].occ;
            idx->nodes[u].first_pos = bst[u].first_pos;
            idx->nodes[u].heavy_id = -1;
            if (bst[u].occ > 1) {
                tmp.clear();
                for (int32_t e = bst[u].edge_head; e >= 0; e = bedges[e].sibling) {
                    tmp.emplace_back(bedges[e].ch, bedges[e].next);
                }
                std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [ch, nxt] : tmp) {
                    idx->edge_ch[off] = ch;
                    idx->edge_to[off] = nxt;
                    if (u == 0) idx->root_child[ch] = nxt;
                    ++off;
                }
            }
        }
        idx->nodes[S].edge_begin = off;

        const auto t_sam = std::chrono::steady_clock::now();
        idx->stats.sam_states = S;
        idx->stats.sam_edges_total = total_edges;
        idx->stats.sam_edges_stored = stored_edges;
        idx->stats.sam_build_ms = std::chrono::duration<double, std::milli>(t_sam - t_start).count();

        // ---- Phase 2: Select Heavy States & Parallel L1-Bucketed Bottom-Up O(N) Precomputation ----
        // Always include root (state 0) as heavy_id = 0 if max_heavy_states > 0!
        // Rank by `occ` (including high-occ deg==1 states like "const" whose single ' ' edge fans into ~90K BPE tokens!).
        std::vector<int32_t> heavy_states;
        int32_t eff_thresh = cfg.heavy_occ_threshold;
        if (cfg.max_heavy_states > 0 && eff_thresh < std::numeric_limits<int32_t>::max()) {
            std::vector<int32_t> cands;
            for (size_t u = 1; u < S; ++u) {
                if (bst[u].occ > eff_thresh) cands.push_back(static_cast<int32_t>(u));
            }
            if (static_cast<int32_t>(cands.size()) + 1 > cfg.max_heavy_states) {
                const size_t keep = static_cast<size_t>(cfg.max_heavy_states - 1);
                std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                                 [&](int32_t a, int32_t b) { return bst[a].occ > bst[b].occ; });
                cands.resize(keep);
                int32_t min_occ = std::numeric_limits<int32_t>::max();
                for (int32_t u : cands) min_occ = std::min(min_occ, bst[u].occ);
                eff_thresh = std::max(eff_thresh, min_occ - 1);
            }
            heavy_states.reserve(cands.size() + 1);
            heavy_states.push_back(0);
            for (int32_t u : cands) heavy_states.push_back(u);
            std::sort(heavy_states.begin() + 1, heavy_states.end(),
                      [&](int32_t a, int32_t b) { return bst[a].len < bst[b].len; });
            for (size_t h = 0; h < heavy_states.size(); ++h) {
                idx->nodes[heavy_states[h]].heavy_id = static_cast<int32_t>(h);
            }
        }

        const size_t H = heavy_states.size();
        idx->stats.heavy_states = H;
        idx->stats.effective_heavy_threshold = eff_thresh;

        if (H > 0) {
            const int32_t W = idx->vocab->num_words;
            idx->closing_qgt0_words = static_cast<int32_t>((idx->vocab->closing_qgt0.size() + 63) / 64);
            idx->dangling_words = static_cast<int32_t>((idx->vocab->dangling_tokens.size() + 63) / 64);
            idx->heavy_body_masks.assign(H * static_cast<size_t>(W), 0u);
            idx->heavy_closing_bits.assign(H * static_cast<size_t>(idx->closing_qgt0_words), 0ull);
            idx->heavy_dangling_bits.assign(H * static_cast<size_t>(idx->dangling_words), 0ull);

            // Compute nearest heavy ancestor for every SAM state in O(S) topological order
            std::vector<int32_t> nearest_heavy(S, 0);
            std::vector<int32_t> parent_heavy(H, -1);
            nearest_heavy[0] = 0;
            for (size_t i = 1; i < S; ++i) {
                const int32_t u = order[i];
                const int32_t anc_h = nearest_heavy[bst[u].link];
                const int32_t hid = idx->nodes[u].heavy_id;
                if (hid >= 0) {
                    nearest_heavy[u] = hid;
                    parent_heavy[hid] = anc_h;
                } else {
                    nearest_heavy[u] = anc_h;
                }
            }

            // Counting-sort positions p into L1-cache-resident buckets by h = nearest_heavy[prev_state]
            std::vector<uint32_t> b_off(H + 1, 0);
            for (size_t p = 0; p < N; ++p) {
                if (is_utf8_cont(static_cast<uint8_t>(idx->file_bytes[p]))) continue;
                const int32_t prev_state = (p == 0) ? 0 : end_state[p - 1];
                ++b_off[nearest_heavy[prev_state] + 1];
            }
            for (size_t h = 0; h < H; ++h) b_off[h + 1] += b_off[h];
            std::vector<uint32_t> b_pos(b_off[H]);
            std::vector<uint32_t> b_cur = b_off;
            for (size_t p = 0; p < N; ++p) {
                if (is_utf8_cont(static_cast<uint8_t>(idx->file_bytes[p]))) continue;
                const int32_t prev_state = (p == 0) ? 0 : end_state[p - 1];
                const int32_t h = nearest_heavy[prev_state];
                b_pos[b_cur[h]++] = static_cast<uint32_t>(p);
            }

            const auto& trie = idx->vocab->normal_trie;
            const auto& v = *idx->vocab;
            const bool allow_u = cfg.allow_unicode_escapes;
            const int32_t root_ex = trie.nodes[0].extra_idx;

            auto process_bucket = [&](size_t h) {
                uint32_t* bmask = idx->heavy_body_masks.data() + h * static_cast<size_t>(W);
                uint64_t* cmask = idx->heavy_closing_bits.data() + h * static_cast<size_t>(idx->closing_qgt0_words);
                uint64_t* dmask = idx->heavy_dangling_bits.data() + h * static_cast<size_t>(idx->dangling_words);

                const uint32_t pbeg = b_off[h], pend = b_off[h + 1];
                for (uint32_t bi = pbeg; bi < pend; ++bi) {
                    const size_t p = b_pos[bi];

                    if (root_ex >= 0) {
                        const auto& rex = trie.extras_vec[root_ex];
                        for (uint32_t di = rex.dang_begin; di < rex.dang_end; ++di) {
                            const uint32_t didx = trie.dang_indices[di];
                            if (idx->has_valid_escape_after_pos(p, v.dangling_tokens[didx], allow_u)) {
                                dmask[didx >> 6] |= 1ull << (didx & 63);
                            }
                        }
                    }

                    int32_t tn = 0;
                    uint8_t rem = 0, lead = 0;
                    for (size_t d = 0; p + d < N; ++d) {
                        const uint8_t c = static_cast<uint8_t>(idx->file_bytes[p + d]);
                        if (!utf8_step(c, rem, lead)) break;
                        tn = trie.child(tn, c);
                        if (tn < 0) break;

                        const auto& node = trie.nodes[tn];
                        if (node.body_tok >= 0) {
                            const int32_t tid = node.body_tok;
                            bmask[tid >> 5] |= 1u << (tid & 31);
                        } else if (node.body_tok <= -2) {
                            const auto& ov = trie.body_overflow[-(node.body_tok + 2)].toks;
                            for (int32_t tid : ov) bmask[tid >> 5] |= 1u << (tid & 31);
                        }

                        if (rem == 0 && node.extra_idx >= 0) {
                            const auto& ex = trie.extras_vec[node.extra_idx];
                            for (uint32_t ci = ex.close_begin; ci < ex.close_end; ++ci) {
                                const uint32_t cidx = trie.close_indices[ci];
                                cmask[cidx >> 6] |= 1ull << (cidx & 63);
                            }
                            for (uint32_t di = ex.dang_begin; di < ex.dang_end; ++di) {
                                const uint32_t didx = trie.dang_indices[di];
                                if (idx->has_valid_escape_after_pos(p + d + 1, v.dangling_tokens[didx], allow_u)) {
                                    dmask[didx >> 6] |= 1ull << (didx & 63);
                                }
                            }
                        }
                    }
                }
            };

            // Each heavy bucket `h` owns disjoint output slices -> lock-free parallel build!
            const unsigned n_threads = (N >= 65536 && H >= 8)
                                           ? std::min<unsigned>(4u, std::max<unsigned>(1u, std::thread::hardware_concurrency()))
                                           : 1u;
            if (n_threads <= 1u) {
                for (size_t h = 0; h < H; ++h) process_bucket(h);
            } else {
                // Static strided assignment balances bucket sizes across threads with zero atomics
                std::vector<std::thread> workers;
                workers.reserve(n_threads - 1);
                for (unsigned t = 1; t < n_threads; ++t) {
                    workers.emplace_back([&, t]() {
                        for (size_t h = t; h < H; h += n_threads) process_bucket(h);
                    });
                }
                for (size_t h = 0; h < H; h += n_threads) process_bucket(h);
                for (auto& w : workers) w.join();
            }

            // Bottom-up bitwise OR across the heavy-node tree (O(H * W))
            for (int32_t h = static_cast<int32_t>(H) - 1; h > 0; --h) {
                const int32_t ph = parent_heavy[h];
                if (ph < 0) continue;
                uint32_t* dst = idx->heavy_body_masks.data() + static_cast<size_t>(ph) * W;
                const uint32_t* src = idx->heavy_body_masks.data() + static_cast<size_t>(h) * W;
                for (int32_t w = 0; w < W; ++w) dst[w] |= src[w];

                uint64_t* cdst = idx->heavy_closing_bits.data() + static_cast<size_t>(ph) * idx->closing_qgt0_words;
                const uint64_t* csrc = idx->heavy_closing_bits.data() + static_cast<size_t>(h) * idx->closing_qgt0_words;
                for (int32_t w = 0; w < idx->closing_qgt0_words; ++w) cdst[w] |= csrc[w];

                uint64_t* ddst = idx->heavy_dangling_bits.data() + static_cast<size_t>(ph) * idx->dangling_words;
                const uint64_t* dsrc = idx->heavy_dangling_bits.data() + static_cast<size_t>(h) * idx->dangling_words;
                for (int32_t w = 0; w < idx->dangling_words; ++w) ddst[w] |= dsrc[w];
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        idx->stats.heavy_mask_build_ms = std::chrono::duration<double, std::milli>(t_end - t_sam).count();
        idx->stats.total_build_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        // Exact memory accounting (final resident footprint; build temporaries already freed on return)
        idx->stats.sam_memory_bytes = idx->file_bytes.capacity()
                                    + idx->nodes.capacity() * sizeof(SamNode)
                                    + idx->edge_ch.capacity() * sizeof(uint8_t)
                                    + idx->edge_to.capacity() * sizeof(int32_t);
        idx->stats.heavy_memory_bytes = idx->heavy_body_masks.capacity() * sizeof(uint32_t)
                                      + idx->heavy_closing_bits.capacity() * sizeof(uint64_t)
                                      + idx->heavy_dangling_bits.capacity() * sizeof(uint64_t);
        idx->stats.total_memory_bytes = idx->stats.sam_memory_bytes + idx->stats.heavy_memory_bytes;
        return idx;
    }

    static std::shared_ptr<LiveFileSamIndex> build_from_file(const std::string& path,
                                                             std::shared_ptr<const TargetVocabIndex> vocab_idx,
                                                             LiveFileSamConfig cfg = {}) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open file for SAM index: " + path);
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return build(path, std::move(content), std::move(vocab_idx), cfg);
    }
};

inline std::shared_ptr<LiveFileSamIndex> build_scoped_live_file_sam(
    std::string path, std::string raw_bytes, XeLineWindow window,
    std::shared_ptr<const TargetVocabIndex> vocab_idx,
    LiveFileSamConfig cfg) {
    if (window.active()) {
        auto sliced = slice_line_window(raw_bytes, window);
        return LiveFileSamIndex::build(std::move(path), std::move(sliced.bytes), std::move(vocab_idx), cfg);
    }
    return LiveFileSamIndex::build(std::move(path), std::move(raw_bytes), std::move(vocab_idx), cfg);
}



} // namespace xe2::m5
