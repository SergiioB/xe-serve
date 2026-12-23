// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "target_vocab_index.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <gpu_sampler_filter.hpp>

namespace xe2::m5 {

// ============================================================================
// Bonus Component: Live-Repo File-Path Trie Automaton (`edit_file.Path`)
// ============================================================================
// Indexes all repository relative paths into a compact byte Trie and produces
// the exact same `GrammarGpuMaskView` (<= 32 KiB) for `edit_file.Path` / `read_file.Path`.

class LiveRepoPathIndex {
public:
    struct PNode {
        uint32_t edge_begin = 0;
        uint16_t edge_count = 0;
        bool is_terminal = false; // Exact file path ends here
    };

    std::vector<PNode> nodes;
    std::vector<uint8_t> edge_ch;
    std::vector<int32_t> edge_to;
    std::vector<std::string> paths;
    double build_ms = 0.0;

    int32_t next(int32_t u, uint8_t ch) const noexcept {
        const uint32_t beg = nodes[u].edge_begin;
        const uint32_t cnt = nodes[u].edge_count;
        const uint8_t* p = edge_ch.data() + beg;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (p[i] == ch) return edge_to[beg + i];
            if (p[i] > ch) return -1;
        }
        return -1;
    }

    static std::shared_ptr<LiveRepoPathIndex> build(std::vector<std::string> rel_paths) {
        const auto t0 = std::chrono::steady_clock::now();
        auto idx = std::make_shared<LiveRepoPathIndex>();
        std::sort(rel_paths.begin(), rel_paths.end());
        rel_paths.erase(std::unique(rel_paths.begin(), rel_paths.end()), rel_paths.end());
        idx->paths = std::move(rel_paths);

        struct BNode { int32_t head = -1; uint16_t deg = 0; bool term = false; };
        struct BEdge { uint8_t ch; int32_t next; int32_t sib; };
        std::vector<BNode> bn{1};
        std::vector<BEdge> be;
        for (const auto& p : idx->paths) {
            int32_t cur = 0;
            for (unsigned char c : p) {
                int32_t e = bn[cur].head;
                while (e >= 0 && be[e].ch != c) e = be[e].sib;
                if (e < 0) {
                    int32_t nxt = static_cast<int32_t>(bn.size());
                    be.push_back({c, nxt, bn[cur].head});
                    bn[cur].head = static_cast<int32_t>(be.size()) - 1;
                    ++bn[cur].deg;
                    bn.emplace_back();
                    cur = nxt;
                } else cur = be[e].next;
            }
            bn[cur].term = true;
        }
        idx->nodes.resize(bn.size());
        idx->edge_ch.resize(be.size());
        idx->edge_to.resize(be.size());
        std::vector<std::pair<uint8_t, int32_t>> tmp;
        uint32_t off = 0;
        for (size_t u = 0; u < bn.size(); ++u) {
            idx->nodes[u] = {off, bn[u].deg, bn[u].term};
            tmp.clear();
            for (int32_t e = bn[u].head; e >= 0; e = be[e].sib) tmp.emplace_back(be[e].ch, be[e].next);
            std::sort(tmp.begin(), tmp.end());
            for (auto [c, nxt] : tmp) {
                idx->edge_ch[off] = c;
                idx->edge_to[off] = nxt;
                ++off;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        idx->build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return idx;
    }

    size_t memory_bytes() const noexcept {
        size_t b = nodes.capacity() * sizeof(PNode) + edge_ch.capacity() + edge_to.capacity() * sizeof(int32_t);
        for (const auto& p : paths) b += sizeof(std::string) + p.capacity();
        return b;
    }
};

class RepoPathMasker {
public:
    RepoPathMasker(std::shared_ptr<const LiveRepoPathIndex> path_idx,
                   std::shared_ptr<const TargetVocabIndex> vocab,
                   OuterFollowMask outer_follow)
        : path_idx_(std::move(path_idx)),
          vocab_(std::move(vocab)),
          outer_(std::move(outer_follow)),
          mask_words_(static_cast<size_t>(vocab_->num_words), 0u) {}

    void reset() noexcept { state_ = 0; closed_ = false; outer_suffix_emitted_.clear(); raw_path_emitted_.clear(); }
    bool closed() const noexcept { return closed_; }

    int32_t save_state() const noexcept { return state_; }
    void restore_state(int32_t state, bool closed = false) noexcept { state_ = state; closed_ = closed; }
    const std::string& outer_suffix_emitted() const noexcept { return outer_suffix_emitted_; }
    const std::string& raw_path_emitted() const noexcept { return raw_path_emitted_; }

    bool accept_bytes(std::string_view bytes) {
        if (closed_) return false;
        auto p = classify_json_fragment(bytes);
        if (p.kind != ParsedJsonToken::Kind::PureBody && p.kind != ParsedJsonToken::Kind::Closing) return false;
        int32_t s = state_;
        for (unsigned char c : p.raw_bytes) {
            s = path_idx_->next(s, c);
            if (s < 0) return false;
        }
        if (p.kind == ParsedJsonToken::Kind::Closing) {
            if (!path_idx_->nodes[s].is_terminal) return false;
            closed_ = true;
            outer_suffix_emitted_.assign(p.outer_suffix);
        }
        state_ = s;
        raw_path_emitted_.append(p.raw_bytes);
        return true;
    }

    bool accept(int32_t tok_id) {
        if (tok_id < 0 || tok_id >= vocab_->vocab_size || vocab_->is_special[tok_id]) return false;
        return accept_bytes(vocab_->raw_tok_bytes[tok_id]);
    }

    GrammarGpuMaskView prepare_gpu_bitmask(const std::set<int>& eos = {}, int suppressed = -1,
                                           int vocab_size_override = 0) {
        using Kind = GrammarGpuMaskView::Kind;
        const int32_t V = vocab_size_override > 0 ? vocab_size_override : vocab_->vocab_size;
        const int32_t W = 1 + (V - 1) / 32;
        if (static_cast<int32_t>(mask_words_.size()) < W) mask_words_.resize(static_cast<size_t>(W), 0u);
        uint32_t* out = mask_words_.data();
        std::memset(out, 0, static_cast<size_t>(W) * sizeof(uint32_t));
        const auto set_bounded = [out, V](int32_t tid) {
            if (tid >= 0 && tid < V) out[tid >> 5] |= 1u << (tid & 31);
        };
        const auto& vt = vocab_->normal_trie;

        if (path_idx_->nodes[state_].is_terminal) {
            for (int32_t tid : outer_.valid_q0_tokens) set_bounded(tid);
        }

        // Pruned (RepoPathTrie x VocabTrie) DFS
        std::vector<std::pair<int32_t, int32_t>> stk{{0, state_}};
        while (!stk.empty()) {
            const auto [tn, pn] = stk.back();
            stk.pop_back();
            const uint32_t pb = path_idx_->nodes[pn].edge_begin;
            const uint32_t pc = path_idx_->nodes[pn].edge_count;
            for (uint32_t i = 0; i < pc; ++i) {
                const uint8_t ch = path_idx_->edge_ch[pb + i];
                const int32_t ntn = vt.child(tn, ch);
                if (ntn < 0) continue;
                const int32_t npn = path_idx_->edge_to[pb + i];
                const auto& vnode = vt.nodes[ntn];
                if (vnode.body_tok >= 0) {
                    const int32_t tid = vnode.body_tok;
                    set_bounded(tid);
                } else if (vnode.body_tok <= -2) {
                    for (int32_t tid : vt.body_overflow[-(vnode.body_tok + 2)].toks)
                        set_bounded(tid);
                }
                if (path_idx_->nodes[npn].is_terminal && vnode.extra_idx >= 0) {
                    const auto& ex = vt.extras_vec[vnode.extra_idx];
                    for (uint32_t ci = ex.close_begin; ci < ex.close_end; ++ci) {
                        const uint32_t cidx = vt.close_indices[ci];
                        if (outer_.valid_qgt0_bits[cidx >> 6] & (1ull << (cidx & 63))) {
                            const int32_t tid = vocab_->closing_qgt0[cidx].token_id;
                            set_bounded(tid);
                        }
                    }
                }
                if (vnode.edge_count > 0 && path_idx_->nodes[npn].edge_count > 0) {
                    stk.emplace_back(ntn, npn);
                }
            }
        }

        for (int id : eos) if (id >= 0 && id < V) out[id >> 5] &= ~(1u << (id & 31));
        if (suppressed >= 0 && suppressed < V) out[suppressed >> 5] &= ~(1u << (suppressed & 31));
        if (V & 31) out[W - 1] &= (1u << (V & 31)) - 1u;

        int32_t cnt = 0, last = -1;
        for (int32_t w = 0; w < W; ++w) {
            if (!out[w]) continue;
            last = w * 32 + std::countr_zero(out[w]);
            cnt += std::popcount(out[w]);
            if (cnt > 1) break;
        }
        if (cnt == 0) throw std::runtime_error("RepoPathMasker: no valid token continues path");
        return {cnt == 1 ? Kind::ForcedSingle : Kind::Bitmask,
                cnt == 1 ? last : -1, suppressed, out, W, V};
    }

private:
    std::shared_ptr<const LiveRepoPathIndex> path_idx_;
    std::shared_ptr<const TargetVocabIndex> vocab_;
    OuterFollowMask outer_;
    std::vector<uint32_t> mask_words_;
    int32_t state_ = 0;
    bool closed_ = false;
    std::string outer_suffix_emitted_;
    std::string raw_path_emitted_;
};



} // namespace xe2::m5
