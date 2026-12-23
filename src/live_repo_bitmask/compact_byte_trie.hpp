// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>
#include <unordered_map>

namespace xe2::m5 {

// ============================================================================
// Compact Raw-Byte Vocabulary Trie (12 B/node + 5 B/edge, CSR sorted)
// ============================================================================

class CompactByteTrie {
public:
    struct Node {
        int32_t body_tok = -1;       // >= 0: single PureBody token; -1: none; <= -2: overflow idx -(body_tok+2)
        uint32_t edge_begin = 0;     // slice in edge_ch / edge_to
        int32_t extra_idx = -1;      // >= 0: index into extras_vec (ZERO hash lookups!)
        uint16_t edge_count = 0;
        uint16_t extra_flags = 0;    // bit 0: has closing_qgt0; bit 1: has dangling; bit 2: has lead_cont body tok
    };

    struct OverflowList {
        std::vector<int32_t> toks;
    };

    struct ExtraEntries {
        uint32_t close_begin = 0, close_end = 0;
        uint32_t dang_begin = 0, dang_end = 0;
    };

    std::vector<Node> nodes;
    std::vector<uint8_t> edge_ch;
    std::vector<int32_t> edge_to;
    std::array<int32_t, 256> root_child{};
    std::vector<OverflowList> body_overflow;

    // Flat O(1) indexed extras vector (only ~680 entries for 248K vocab!)
    std::vector<ExtraEntries> extras_vec;
    std::vector<uint32_t> close_indices; // indices into TargetVocabIndex::closing_qgt0
    std::vector<uint32_t> dang_indices;  // indices into TargetVocabIndex::dangling_tokens

    struct Builder {
        struct BNode {
            int32_t body_tok = -1;
            int32_t edge_head = -1;
            uint16_t edge_count = 0;
            uint16_t extra_flags = 0;
        };
        struct BEdge {
            uint8_t ch;
            int32_t next;
            int32_t sibling;
        };
        std::vector<BNode> nodes{1};
        std::vector<BEdge> edges;
        std::vector<OverflowList> overflow;
        std::unordered_map<int32_t, std::vector<uint32_t>> close_map;
        std::unordered_map<int32_t, std::vector<uint32_t>> dang_map;

        int32_t ensure_path(std::string_view raw) {
            int32_t cur = 0;
            for (unsigned char c : raw) {
                int32_t e = nodes[cur].edge_head;
                while (e >= 0 && edges[e].ch != c) e = edges[e].sibling;
                if (e < 0) {
                    const int32_t nxt = static_cast<int32_t>(nodes.size());
                    edges.push_back({c, nxt, nodes[cur].edge_head});
                    nodes[cur].edge_head = static_cast<int32_t>(edges.size()) - 1;
                    ++nodes[cur].edge_count;
                    nodes.emplace_back();
                    cur = nxt;
                } else {
                    cur = edges[e].next;
                }
            }
            return cur;
        }

        void add_body(std::string_view raw, int32_t tok_id, bool has_lead_cont) {
            const int32_t n = ensure_path(raw);
            if (has_lead_cont) nodes[n].extra_flags |= 4u;
            if (nodes[n].body_tok == -1) {
                nodes[n].body_tok = tok_id;
            } else if (nodes[n].body_tok >= 0) {
                const int32_t prev = nodes[n].body_tok;
                const int32_t ov = static_cast<int32_t>(overflow.size());
                overflow.push_back({{prev, tok_id}});
                nodes[n].body_tok = -(ov + 2);
            } else {
                const int32_t ov = -(nodes[n].body_tok + 2);
                overflow[ov].toks.push_back(tok_id);
            }
        }

        void add_closing(std::string_view raw, uint32_t close_idx) {
            const int32_t n = ensure_path(raw);
            nodes[n].extra_flags |= 1u;
            close_map[n].push_back(close_idx);
        }

        void add_dangling(std::string_view raw, uint32_t dang_idx) {
            const int32_t n = ensure_path(raw);
            nodes[n].extra_flags |= 2u;
            dang_map[n].push_back(dang_idx);
        }

        CompactByteTrie finish() {
            CompactByteTrie t;
            t.root_child.fill(-1);
            const size_t N = nodes.size();
            t.nodes.resize(N);
            t.edge_ch.resize(edges.size());
            t.edge_to.resize(edges.size());
            t.body_overflow = std::move(overflow);

            std::vector<std::pair<uint8_t, int32_t>> tmp;
            tmp.reserve(256);
            uint32_t off = 0;
            for (size_t u = 0; u < N; ++u) {
                const auto& bn = nodes[u];
                t.nodes[u].body_tok = bn.body_tok;
                t.nodes[u].edge_begin = off;
                t.nodes[u].extra_idx = -1;
                t.nodes[u].edge_count = bn.edge_count;
                t.nodes[u].extra_flags = bn.extra_flags;
                tmp.clear();
                for (int32_t e = bn.edge_head; e >= 0; e = edges[e].sibling) {
                    tmp.emplace_back(edges[e].ch, edges[e].next);
                }
                std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [ch, nxt] : tmp) {
                    t.edge_ch[off] = ch;
                    t.edge_to[off] = nxt;
                    if (u == 0) t.root_child[ch] = nxt;
                    ++off;
                }
            }

            t.extras_vec.reserve(close_map.size() + dang_map.size());
            auto get_or_create_extra = [&](int32_t nid) -> ExtraEntries& {
                if (t.nodes[nid].extra_idx < 0) {
                    t.nodes[nid].extra_idx = static_cast<int32_t>(t.extras_vec.size());
                    t.extras_vec.push_back({});
                }
                return t.extras_vec[t.nodes[nid].extra_idx];
            };
            for (auto& [nid, vec] : close_map) {
                auto& ex = get_or_create_extra(nid);
                ex.close_begin = static_cast<uint32_t>(t.close_indices.size());
                t.close_indices.insert(t.close_indices.end(), vec.begin(), vec.end());
                ex.close_end = static_cast<uint32_t>(t.close_indices.size());
            }
            for (auto& [nid, vec] : dang_map) {
                auto& ex = get_or_create_extra(nid);
                ex.dang_begin = static_cast<uint32_t>(t.dang_indices.size());
                t.dang_indices.insert(t.dang_indices.end(), vec.begin(), vec.end());
                ex.dang_end = static_cast<uint32_t>(t.dang_indices.size());
            }
            return t;
        }
    };

    inline int32_t child(int32_t node, uint8_t ch) const noexcept {
        if (node == 0) return root_child[ch];
        const auto& n = nodes[node];
        const uint32_t beg = n.edge_begin;
        const uint32_t cnt = n.edge_count;
        if (cnt == 0) return -1;
        if (cnt <= 12) {
            const uint8_t* p = edge_ch.data() + beg;
            for (uint32_t i = 0; i < cnt; ++i) {
                if (p[i] == ch) return edge_to[beg + i];
                if (p[i] > ch) return -1;
            }
            return -1;
        }
        uint32_t lo = 0, hi = cnt;
        const uint8_t* p = edge_ch.data() + beg;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (p[mid] < ch) lo = mid + 1;
            else hi = mid;
        }
        if (lo < cnt && p[lo] == ch) return edge_to[beg + lo];
        return -1;
    }

    size_t memory_bytes() const noexcept {
        size_t b = nodes.capacity() * sizeof(Node)
                 + edge_ch.capacity() * sizeof(uint8_t)
                 + edge_to.capacity() * sizeof(int32_t)
                 + close_indices.capacity() * sizeof(uint32_t)
                 + dang_indices.capacity() * sizeof(uint32_t)
                 + extras_vec.capacity() * sizeof(ExtraEntries);
        for (const auto& ov : body_overflow) b += ov.toks.capacity() * sizeof(int32_t) + sizeof(OverflowList);
        return b;
    }
};



} // namespace xe2::m5
