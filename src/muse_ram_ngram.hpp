// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Shared host-RAM cross-request n-gram / suffix drafter pool for Muse Glimmer.
//
// Combines Strata's 4-way MRU open-addressed Slot table (32 B/slot, SplitMix64)
// with Snowflake SuffixDecoding's global corpus ring and adaptive length cap:
//   - Fixed pre-allocated power-of-2 token ring (int32_t, sentinel -1 between segments).
//   - 4-way MRU 4-gram and 3-gram hash tables (zero hot-path allocations, zero VRAM, zero P2P).
//   - Adaptive speculation cap: k_eff = min(max_k, max(min_match, match_len * 2)).
//   - Single-threaded access on the serve / gpu worker thread (no mutex needed).
//   - Optional snapshot persist/restore via XE_MUSE_NGRAM_PERSIST=<path>.
//
// Env:
//   XE_MUSE_RAM_NGRAM_MB=<N>   host RAM budget in MiB (default 256, 0 = off)
//   XE_MUSE_NGRAM_PERSIST=<p>  optional snapshot path loaded on start, saved on shutdown

#include "host_util.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace xe2 {

class MuseRamNgramPool {
public:
    static constexpr int kWays = 4;
    static constexpr int kMaxMatch = 64;
    static constexpr int kMaxProbe = 8;
    static constexpr int32_t kSentinel = -1;
    static constexpr uint32_t kPersistMagic = 0x4D4E4731u; // "MNG1"
    static constexpr size_t kMinRingCap = 1024;
    static constexpr size_t kSafetyMargin = 80;

    struct Slot {
        uint64_t key = 0;        // hash | 1 (0 = empty)
        uint32_t pos[kWays] = {}; // MRU-first end positions (ring index + 1)
        uint8_t n = 0;           // valid entries in pos[0..n-1]
        uint8_t pad[7] = {};
    };
    static_assert(sizeof(Slot) == 32, "MuseRamNgramPool::Slot must be 32 bytes");

    static uint64_t resolve_budget_mb(int64_t cli_mb = -1) {
        int64_t want = cli_mb;
        if (want < 0) {
            const char* env = std::getenv("XE_MUSE_RAM_NGRAM_MB");
            if (env && env[0] != '\0') {
                want = std::strtoll(env, nullptr, 10);
            } else {
                want = 256;
            }
        }
        if (want <= 0) return 0;
        const uint64_t avail = mem_available_bytes();
        if (avail > 0) {
            const uint64_t cap_mb = std::max<uint64_t>(0, (avail / 32ULL) >> 20);
            if (cap_mb == 0) return 0;
            return std::min<uint64_t>((uint64_t)want, cap_mb);
        }
        return (uint64_t)std::min<int64_t>(want, 256);
    }

    explicit MuseRamNgramPool(size_t budget_bytes = 0) {
        if (budget_bytes < (1ULL << 20)) return;
        // Split budget: 25% token ring (int32), 50% 4-gram table, 25% 3-gram table (all pow2).
        const size_t ring_bytes = prev_pow2(budget_bytes / 4);
        const size_t t4_bytes = prev_pow2(budget_bytes / 2);
        const size_t t3_bytes = prev_pow2(budget_bytes / 4);
        const size_t ring_cap = ring_bytes / sizeof(int32_t);
        const size_t t4_cap = t4_bytes / sizeof(Slot);
        const size_t t3_cap = t3_bytes / sizeof(Slot);
        if (ring_cap < kMinRingCap || t4_cap < 256 || t3_cap < 256) return;
        init_storage(ring_cap, t4_cap, t3_cap);
    }

    // Explicit sizing constructor for deterministic CPU tests.
    MuseRamNgramPool(size_t ring_cap_pow2, size_t t4_cap_pow2, size_t t3_cap_pow2) {
        if (ring_cap_pow2 < kMinRingCap || t4_cap_pow2 < 64 || t3_cap_pow2 < 64) return;
        init_storage(prev_pow2(ring_cap_pow2), prev_pow2(t4_cap_pow2), prev_pow2(t3_cap_pow2));
    }

    bool enabled() const { return !ring_.empty(); }
    size_t budget_bytes() const {
        return ring_.size() * sizeof(int32_t) + t4_.size() * sizeof(Slot) + t3_.size() * sizeof(Slot);
    }
    uint64_t write_pos() const { return write_pos_; }
    size_t ring_cap() const { return ring_.size(); }

    void end_segment() {
        if (!enabled()) return;
        if (write_pos_ == 0 || ring_[mask_ring(write_pos_ - 1)] != kSentinel) {
            ring_[mask_ring(write_pos_)] = kSentinel;
            ++write_pos_;
            consec_ = 0;
        }
    }

    void observe_tokens(const int32_t* toks, size_t n) {
        if (!enabled() || !toks || n == 0) return;
        for (size_t i = 0; i < n; ++i) {
            const int32_t t = toks[i];
            if (t < 0) {
                end_segment();
                continue;
            }
            const uint64_t wp = write_pos_;
            ring_[mask_ring(wp)] = t;
            ++write_pos_;
            ++consec_;
            if (consec_ >= 3) {
                const int32_t b = ring_[mask_ring(wp - 1)];
                const int32_t a = ring_[mask_ring(wp - 2)];
                insert_slot(t3_, t3_mask_, hash3(a, b, t), (uint32_t)(wp & 0xFFFFFFFFULL));
            }
            if (consec_ >= 4) {
                const int32_t c = ring_[mask_ring(wp - 1)];
                const int32_t b = ring_[mask_ring(wp - 2)];
                const int32_t a = ring_[mask_ring(wp - 3)];
                insert_slot(t4_, t4_mask_, hash4(a, b, c, t), (uint32_t)(wp & 0xFFFFFFFFULL));
            }
        }
    }

    // Queries the pool for the longest exact suffix match ending at tail[tail_len - 1].
    // Returns number of drafted tokens copied to `out` (0 when no match >= min_match).
    int propose(const int32_t* tail, size_t tail_len, int max_k, int min_match,
                int32_t* out, int* out_match_len = nullptr) const {
        if (out_match_len) *out_match_len = 0;
        if (!enabled() || !tail || !out || max_k <= 0 || tail_len < 3) return 0;
        min_match = std::max(3, min_match);

        int best_len = 0;
        uint64_t best_end = 0; // ring index of matched last token

        // Reject sentinel inside minimum prefix.
        for (int i = 0; i < min_match && i < (int)tail_len; ++i) {
            if (tail[tail_len - 1 - (size_t)i] < 0) return 0;
        }

        if (tail_len >= 4) {
            const uint64_t k4 = hash4(tail[tail_len - 4], tail[tail_len - 3],
                                      tail[tail_len - 2], tail[tail_len - 1]);
            scan_table(t4_, t4_mask_, k4, tail, tail_len, min_match, best_len, best_end);
        }
        if (best_len < kMaxMatch) {
            const uint64_t k3 = hash3(tail[tail_len - 3], tail[tail_len - 2], tail[tail_len - 1]);
            scan_table(t3_, t3_mask_, k3, tail, tail_len, min_match, best_len, best_end);
        }

        if (best_len < min_match) return 0;
        // Adaptive length cap (SuffixDecoding style): longer matches earn deeper speculation.
        const int k_eff = std::min(max_k, std::max(min_match, best_len * 2));
        int produced = 0;
        for (int j = 0; j < k_eff; ++j) {
            const uint64_t src_pos = best_end + 1ULL + (uint64_t)j;
            if (src_pos >= write_pos_) break;
            if (write_pos_ - src_pos >= ring_.size() - kSafetyMargin) break;
            const int32_t tok = ring_[mask_ring(src_pos)];
            if (tok < 0) break; // stop at segment sentinel
            out[produced++] = tok;
        }
        if (produced > 0 && out_match_len) *out_match_len = best_len;
        return produced;
    }

    bool save_snapshot(const std::string& path) const {
        if (!enabled() || path.empty()) return false;
        const size_t valid_len = (size_t)std::min<uint64_t>(write_pos_, ring_.size());
        if (valid_len == 0) return false;
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        const uint32_t magic = kPersistMagic;
        const uint64_t wpos = (uint64_t)valid_len;
        os.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        os.write(reinterpret_cast<const char*>(&wpos), sizeof(wpos));
        if (write_pos_ <= ring_.size()) {
            os.write(reinterpret_cast<const char*>(ring_.data()), (std::streamsize)(valid_len * sizeof(int32_t)));
        } else {
            const size_t start = mask_ring(write_pos_);
            const size_t first = ring_.size() - start;
            os.write(reinterpret_cast<const char*>(ring_.data() + start), (std::streamsize)(first * sizeof(int32_t)));
            if (start > 0) {
                os.write(reinterpret_cast<const char*>(ring_.data()), (std::streamsize)(start * sizeof(int32_t)));
            }
        }
        return (bool)os;
    }

    bool load_snapshot(const std::string& path) {
        if (!enabled() || path.empty()) return false;
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        uint32_t magic = 0;
        uint64_t count = 0;
        is.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        is.read(reinterpret_cast<char*>(&count), sizeof(count));
        if (!is || magic != kPersistMagic || count == 0) return false;
        const size_t max_load = std::min<size_t>((size_t)count, ring_.size());
        if ((size_t)count > max_load) {
            is.seekg((std::streamoff)(((size_t)count - max_load) * sizeof(int32_t)), std::ios::cur);
        }
        std::vector<int32_t> buf(max_load);
        is.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)(max_load * sizeof(int32_t)));
        if (!is) return false;
        std::fill(ring_.begin(), ring_.end(), kSentinel);
        std::fill(t4_.begin(), t4_.end(), Slot{});
        std::fill(t3_.begin(), t3_.end(), Slot{});
        write_pos_ = 0;
        consec_ = 0;
        observe_tokens(buf.data(), buf.size());
        end_segment();
        return true;
    }

private:
    static size_t prev_pow2(size_t v) {
        size_t p = 1;
        while ((p << 1) > p && (p << 1) <= v) p <<= 1;
        return p;
    }

    static uint64_t mix(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    static uint64_t hash3(int32_t a, int32_t b, int32_t c) {
        return mix((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL ^
                   mix((uint64_t)(uint32_t)b + 0x632BE59BD9B4E019ULL) ^
                   ((uint64_t)(uint32_t)c << 1)) | 1ULL;
    }

    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        return mix((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL ^
                   mix((uint64_t)(uint32_t)b + 0x632BE59BD9B4E019ULL) ^
                   mix((uint64_t)(uint32_t)c * 0xBF58476D1CE4E5B9ULL) ^
                   ((uint64_t)(uint32_t)d << 1)) | 1ULL;
    }

    void init_storage(size_t ring_cap, size_t t4_cap, size_t t3_cap) {
        ring_.assign(ring_cap, kSentinel);
        ring_mask_ = ring_cap - 1;
        t4_.assign(t4_cap, Slot{});
        t4_mask_ = t4_cap - 1;
        t3_.assign(t3_cap, Slot{});
        t3_mask_ = t3_cap - 1;
        write_pos_ = 0;
        consec_ = 0;
    }

    size_t mask_ring(uint64_t p) const { return (size_t)(p & ring_mask_); }

    static void insert_slot(std::vector<Slot>& table, size_t mask, uint64_t key, uint32_t end_pos_lo) {
        size_t idx = (size_t)key & mask;
        Slot* dst = nullptr;
        for (int p = 0; p < kMaxProbe; ++p) {
            Slot& s = table[(idx + (size_t)p) & mask];
            if (s.key == key || s.key == 0) {
                dst = &s;
                break;
            }
        }
        if (!dst) {
            // Bounded overwrite of home slot keeps hot working set fresh under heavy churn.
            dst = &table[idx];
            dst->key = key;
            dst->n = 0;
        } else if (dst->key == 0) {
            dst->key = key;
            dst->n = 0;
        }
        const int keep = std::min<int>(dst->n, kWays - 1);
        for (int i = keep; i > 0; --i) dst->pos[i] = dst->pos[i - 1];
        dst->pos[0] = end_pos_lo;
        dst->n = (uint8_t)std::min<int>(dst->n + 1, kWays);
    }

    uint64_t reconstruct_abs_pos(uint32_t end_lo) const {
        const uint64_t wp_hi = write_pos_ & ~0xFFFFFFFFULL;
        uint64_t p = wp_hi | (uint64_t)end_lo;
        if (p >= write_pos_) {
            if (p < (1ULL << 32)) return UINT64_MAX;
            p -= (1ULL << 32);
        }
        return p;
    }

    void scan_table(const std::vector<Slot>& table, size_t mask, uint64_t key,
                    const int32_t* tail, size_t tail_len, int min_match,
                    int& best_len, uint64_t& best_end) const {
        const size_t idx = (size_t)key & mask;
        const size_t max_live = ring_.size() > kSafetyMargin ? (ring_.size() - kSafetyMargin) : 0;
        for (int pr = 0; pr < kMaxProbe; ++pr) {
            const Slot& s = table[(idx + (size_t)pr) & mask];
            if (s.key == 0) break;
            if (s.key != key) continue;
            for (int w = 0; w < s.n; ++w) {
                const uint64_t end_pos = reconstruct_abs_pos(s.pos[w]);
                if (end_pos == UINT64_MAX || end_pos >= write_pos_) continue;
                if (write_pos_ - end_pos >= max_live) continue;
                // Require at least one continuation token before a sentinel.
                const uint64_t nxt = end_pos + 1ULL;
                if (nxt >= write_pos_ || ring_[mask_ring(nxt)] < 0) continue;
                int len = 0;
                const int lim = std::min({kMaxMatch, (int)tail_len});
                while (len < lim) {
                    if (end_pos < (uint64_t)len) break;
                    const uint64_t rp = end_pos - (uint64_t)len;
                    if (write_pos_ - rp >= max_live) break;
                    const int32_t rv = ring_[mask_ring(rp)];
                    if (rv < 0 || rv != tail[tail_len - 1 - (size_t)len]) break;
                    ++len;
                }
                if (len >= min_match && len > best_len) {
                    best_len = len;
                    best_end = end_pos;
                }
            }
            break;
        }
    }

    std::vector<int32_t> ring_;
    size_t ring_mask_ = 0;
    std::vector<Slot> t4_;
    size_t t4_mask_ = 0;
    std::vector<Slot> t3_;
    size_t t3_mask_ = 0;
    uint64_t write_pos_ = 0;
    uint32_t consec_ = 0;
};

} // namespace xe2
