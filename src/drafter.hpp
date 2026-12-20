// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace xe2 {

constexpr int kMaxDraftNodes = 16;

// Structured draft tree (covers linear chains as parent[i] = i - 1 and arbitrary trees up to 15 draft nodes).
// Node 0 is always the committed root token; draft proposals occupy indices [1..num_draft].
struct DraftTree {
    int num_draft = 0;
    int tier_id = 0; // 0 = SuffixDrafter, 1 = DFlash/DFlash2, 2 = EAGLE-3/MTP
    std::array<int, kMaxDraftNodes> tokens{};     // draft token IDs at [1..num_draft]
    std::array<int, kMaxDraftNodes> parent{};     // parent node index in [0..i-1]
    std::array<int, kMaxDraftNodes> depth{};      // depth from root (root=0, direct child=1, ...)
    std::array<float, kMaxDraftNodes> score{};    // cumulative log-prob / acceptance estimate
    std::array<uint16_t, kMaxDraftNodes> mask{};  // bit j set iff node j is an ancestor of node i (incl. i)
};

// Post-verification feedback passed back to drafters (supports online EWMA & future DFlow rejected-state reuse).
struct VerifyFeedback {
    int num_draft = 0;
    int num_accepted = 0;
    std::array<int, kMaxDraftNodes> accepted_nodes{}; // node indices along accepted path (root=0 first)
    const void* target_hidden_taps = nullptr;         // optional GPU ptr for neural drafters
    double verify_ms = 0.0;
    int unique_experts = 0;
};

// Unified Draft-Verify interface baked into xe2-serve (ADR-001).
// Owns single-source-of-truth committed token history via ingest().
class IDrafter {
public:
    virtual ~IDrafter() = default;
    virtual void reset() = 0;
    virtual void ingest(const int* tokens, size_t n) = 0;
    virtual DraftTree propose(int max_nodes) = 0;
    virtual void on_verify_result(const VerifyFeedback& /*fb*/) {}
};

// Result of an n-gram suffix lookup against the committed history (optionally extended by a
// speculative draft prefix). match_len records the longest exact n-gram matched in [min_n..max_n].
struct SuffixMatch {
    int num_draft = 0;
    int match_len = 0;
    std::array<int, kMaxDraftNodes> tokens{}; // continuation tokens at [0..num_draft-1]
};

// Tier 0: Zero-VRAM Universal Suffix / N-gram Prompt Lookup Drafter (PLD).
// Bounded-ring committed history plus one fixed open-addressed continuation table. Storage is
// allocated only at construction; ingest/reset/propose never allocate.
class SuffixDrafter final : public IDrafter {
    static constexpr size_t history_size = 1u << 18;
    static constexpr size_t table_size = 1u << 18;
    static constexpr size_t probes = 8;
    static constexpr size_t mask = table_size - 1;

    int min_n_;
    int max_n_;
    std::vector<int> history_;       // 1 MiB ring
    std::vector<uint64_t> entries_;  // 2 MiB table; 0 empty, (continuation_src << 6) | n
    size_t size_ = 0;                // absolute committed-token count

    int at(size_t i) const { return history_[i & (history_size - 1)]; }

    static uint64_t hash_ngram(const int* ptr, int n) {
        uint64_t h = 14695981039346656037ULL ^ (uint64_t)(uint32_t)n;
        for (int i = 0; i < n; ++i) {
            h ^= (uint64_t)(uint32_t)ptr[i];
            h *= 1099511628211ULL;
        }
        h ^= h >> 32;
        return h;
    }
    static uint64_t pack(size_t src, int n) { return ((uint64_t)src << 6) | (uint64_t)n; }
    static size_t entry_src(uint64_t e) { return (size_t)(e >> 6); }
    static int entry_n(uint64_t e) { return (int)(e & 63u); }

    bool stale(uint64_t e) const {
        const size_t src = entry_src(e);
        const int n = entry_n(e);
        const size_t oldest = size_ - std::min(size_, history_size);
        return src < (size_t)n || src - (size_t)n < oldest;
    }

    bool exact_at(size_t src, const int* query, int n) const {
        if (src < (size_t)n) return false;
        const size_t begin = src - (size_t)n;
        for (int j = 0; j < n; ++j)
            if (at(begin + (size_t)j) != query[j]) return false;
        return true;
    }

    void insert_entry(const int* query, size_t src, int n) {
        if (src > (UINT64_MAX >> 6)) return; // fail closed before the packed key can truncate
        const uint64_t h = hash_ngram(query, n);
        size_t oldest_slot = 0;
        uint64_t oldest_src = UINT64_MAX;
        for (size_t i = 0; i < probes; ++i) {
            const size_t slot = (size_t)((h + i) & mask);
            const uint64_t e = entries_[slot];
            if (!e || stale(e)) {
                entries_[slot] = pack(src, n);
                return;
            }
            if (entry_n(e) == n && exact_at(entry_src(e), query, n)) {
                entries_[slot] = pack(src, n);
                return;
            }
            if (entry_src(e) < oldest_src) {
                oldest_src = entry_src(e);
                oldest_slot = slot;
            }
        }
        entries_[oldest_slot] = pack(src, n);
    }

    bool find_entry(const int* query, int n, size_t& src_out) const {
        const uint64_t h = hash_ngram(query, n);
        for (size_t i = 0; i < probes; ++i) {
            const size_t slot = (size_t)((h + i) & mask);
            const uint64_t e = entries_[slot];
            if (!e) return false;
            if (entry_n(e) != n || stale(e)) continue;
            const size_t src = entry_src(e);
            if (exact_at(src, query, n)) {
                src_out = src;
                return true;
            }
        }
        return false;
    }

public:
    explicit SuffixDrafter(int min_n = 2, int max_n = 5)
        : min_n_(min_n), max_n_(max_n), history_(history_size), entries_(table_size, 0) {
        if (min_n_ < 1 || min_n_ > max_n_ || max_n_ > 32) {
            throw std::invalid_argument("SuffixDrafter requires 1 <= min_n <= max_n <= 32");
        }
    }

    size_t size() const { return size_; }
    size_t storage_bytes() const {
        return history_.size() * sizeof(int) + entries_.size() * sizeof(uint64_t);
    }

    void reset() override {
        std::fill(entries_.begin(), entries_.end(), 0);
        size_ = 0;
    }

    void ingest(const int* tokens, size_t n) override {
        if (!tokens && n) return;
        for (size_t i = 0; i < n; ++i) {
            const size_t dst = size_;
            history_[dst & (history_size - 1)] = tokens[i];
            ++size_;
            std::array<int, 32> qbuf{};
            for (int k = min_n_; k <= max_n_; ++k) {
                if (dst >= (size_t)k) {
                    const size_t begin = dst - (size_t)k;
                    for (int j = 0; j < k; ++j) qbuf[(size_t)j] = at(begin + (size_t)j);
                    insert_entry(qbuf.data(), dst, k);
                }
            }
        }
    }

    // Match the tail of (committed ring || ext[0..ext_len-1]) against the indexed committed stream.
    // The continuation may extend through ext/emitted tokens for genuine periodic matches.
    SuffixMatch match_tail(const int* ext, int ext_len, int max_draft, int min_match_n = 0) const {
        SuffixMatch res;
        const int cap = std::min(max_draft, kMaxDraftNodes - 1);
        const int lo_n = std::max(min_n_, min_match_n);
        if (cap <= 0 || ext_len < 0 || lo_n > max_n_) return res;
        const size_t s_len = size_;
        const size_t tot_len = s_len + (size_t)ext_len;
        if (s_len < (size_t)lo_n + 1 || tot_len < (size_t)lo_n) return res;

        auto tok_at = [&](size_t idx) -> int {
            return (idx < s_len) ? at(idx) : (ext ? ext[idx - s_len] : 0);
        };

        std::array<int, 32> qbuf{};
        const int hi_n = (int)std::min<size_t>((size_t)max_n_, std::min<size_t>(tot_len, qbuf.size()));
        for (int n = hi_n; n >= lo_n; --n) {
            const size_t q0 = tot_len - (size_t)n;
            for (int j = 0; j < n; ++j) qbuf[(size_t)j] = tok_at(q0 + (size_t)j);
            size_t src0 = 0;
            if (!find_entry(qbuf.data(), n, src0)) continue;
            if (src0 >= s_len) continue; // a continuation inside committed history is required
            const size_t period = tot_len - src0;
            if (period == 0) continue;
            const int take = (n >= 4) ? cap : std::min<int>(cap, (int)std::min<size_t>((size_t)cap, period));
            if (take <= 0) continue;

            res.num_draft = take;
            res.match_len = n;
            for (int j = 0; j < take; ++j) {
                const size_t p = src0 + (size_t)j;
                res.tokens[(size_t)j] = (p < tot_len) ? tok_at(p) : res.tokens[p - tot_len];
            }
            return res;
        }
        return res;
    }

    SuffixMatch mtp_tail(int first, int depth, int limit) const {
        return match_tail(&first, 1, std::min(limit, depth - 1));
    }

    DraftTree propose(int max_nodes) override {
        DraftTree tree;
        tree.tier_id = 0;
        tree.parent[0] = -1;
        tree.depth[0] = 0;
        tree.mask[0] = 1u;

        const int cap = std::min(max_nodes, kMaxDraftNodes - 1);
        if (cap <= 0 || size_ < (size_t)min_n_) return tree;
        std::array<int, 32> qbuf{};
        const int hi_n = (int)std::min<size_t>((size_t)max_n_, std::min<size_t>(size_, qbuf.size()));
        for (int n = hi_n; n >= min_n_; --n) {
            const size_t q0 = size_ - (size_t)n;
            for (int j = 0; j < n; ++j) qbuf[(size_t)j] = at(q0 + (size_t)j);
            size_t src0 = 0;
            if (!find_entry(qbuf.data(), n, src0)) continue;
            if (src0 >= size_) continue;
            const size_t avail = size_ - src0;
            const int take = std::min<int>(cap, avail > (size_t)INT_MAX ? INT_MAX : (int)avail);
            if (take <= 0) continue;

            tree.num_draft = take;
            uint16_t m = 1u;
            for (int j = 1; j <= take; ++j) {
                m |= (uint16_t)(1u << j);
                tree.tokens[j] = at(src0 + (size_t)j - 1);
                tree.parent[j] = j - 1;
                tree.depth[j] = j;
                tree.score[j] = 1.0f;
                tree.mask[j] = m;
            }
            return tree;
        }
        return tree;
    }
};

} // namespace xe2
