// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU host test for Qwen4 prefix-snapshot restore planning and the opt-in pinned restore mirror
// (src/qwen4_snapshot_restore.hpp, src/qwen4_prefix_cache.hpp). No GPU, no Level Zero.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_snapshot_restore_mirror_cpu.cpp -o /tmp/test_snapshot_restore_mirror_cpu
//   /tmp/test_snapshot_restore_mirror_cpu
#include "../src/qwen4_snapshot_restore.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0, g_section = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) {                                                       \
            ++g_pass;                                                     \
        } else {                                                          \
            ++g_fail;                                                     \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

#define SECTION(name, fn)                                                       \
    do {                                                                        \
        const int p0 = g_pass, f0 = g_fail;                                     \
        ++g_section;                                                            \
        fn();                                                                   \
        std::printf("PASS %d: %s (%d checks%s)\n", g_section, name, g_pass - p0, \
                    g_fail == f0 ? "" : ", WITH FAILURES");                     \
    } while (0)

static bool throws_with(const std::function<void()>& f, const char* needle) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

static std::vector<uint8_t> pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(seed + i * 7u + (i >> 3));
    return out;
}

static void test_env_parse() {
    CHECK(parse_prefix_pinned_restore_mb(nullptr) == 0);
    CHECK(parse_prefix_pinned_restore_mb("0") == 0);
    CHECK(parse_prefix_pinned_restore_mb("1") == 1);
    CHECK(parse_prefix_pinned_restore_mb("1024") == 1024);
    CHECK(parse_prefix_pinned_restore_mb("65536") == 65536);
    CHECK(throws_with([] { (void)parse_prefix_pinned_restore_mb(""); }, "Fail-closed"));
    CHECK(throws_with([] { (void)parse_prefix_pinned_restore_mb("-1"); }, "Fail-closed"));
    CHECK(throws_with([] { (void)parse_prefix_pinned_restore_mb("1MiB"); }, "Fail-closed"));
    CHECK(throws_with([] { (void)parse_prefix_pinned_restore_mb(" 1"); }, "Fail-closed"));
    CHECK(throws_with([] { (void)parse_prefix_pinned_restore_mb("65537"); }, "Fail-closed"));
    CHECK(throws_with([] { (void)parse_prefix_pinned_restore_mb("999999999999999999999999"); }, "Fail-closed"));
}

// Build a synthetic restore plan spanning both source kinds and multiple segment sizes.
struct FakePlan {
    std::vector<std::vector<uint8_t>> vecs;
    std::vector<Q4CowBuf> cows;
    std::vector<Q4RestoreSegment> segs;
    std::vector<size_t> dst_offsets;
    size_t total_dst = 0;
};

static FakePlan make_fake_plan() {
    FakePlan p;
    p.vecs.push_back(pattern(128, 0x11));                 // PLE ring style
    p.vecs.push_back(pattern(4096, 0x22));                // recurrent state style
    p.vecs.push_back(pattern(77, 0x33));                  // conv ring style
    p.vecs.push_back(pattern(0, 0x00));                   // empty: must not create a segment
    // COW buffers with blocks of mixed sizes, including blocks larger than the small test stage.
    auto make_cow = [](size_t total, size_t block, uint8_t seed) {
        auto raw = pattern(total, seed);
        Q4CowBuf c;
        c.assign_flat(raw.data(), raw.size(), block);
        return c;
    };
    p.cows.push_back(make_cow(1024, 256, 0x44));
    p.cows.push_back(make_cow(333, 100, 0x55));           // partial tail block
    p.cows.push_back(make_cow(0, 0, 0));                  // empty: must not create a segment
    p.cows.push_back(make_cow(65, 64, 0x66));             // last block smaller than block_bytes

    // Interleave Vec and Cow segments, as the engine's layer order does.
    auto add_vec = [&](size_t vi) {
        if (p.vecs[vi].empty()) return;
        p.dst_offsets.push_back(p.total_dst);
        p.total_dst += p.vecs[vi].size();
        p.segs.push_back(Q4RestoreSegment::vec_seg(nullptr, p.vecs[vi]));
    };
    auto add_cow = [&](size_t ci) {
        if (p.cows[ci].empty()) return;
        p.dst_offsets.push_back(p.total_dst);
        p.total_dst += p.cows[ci].total_bytes;
        p.segs.push_back(Q4RestoreSegment::cow_seg(nullptr, p.cows[ci]));
    };
    add_vec(0);
    add_vec(1);
    add_vec(3);
    add_cow(0);
    add_vec(2);
    add_cow(2);
    add_cow(1);
    add_cow(3);
    // Assign each segment a distinct offset inside one flat destination arena.
    for (size_t i = 0; i < p.segs.size(); ++i) {
        p.segs[i].dst = reinterpret_cast<void*>(static_cast<uintptr_t>(p.dst_offsets[i] + 1)); // nonzero
    }
    return p;
}

static void test_segment_validation_and_staging_vs_mirror() {
    auto p = make_fake_plan();
    CHECK(q4_validate_restore_segments(p.segs));
    CHECK(q4_restore_segments_bytes(p.segs) == p.total_dst);
    CHECK(p.segs.size() == 6); // two empty sources skipped

    // Reference bytes per destination from the segment sources in order.
    std::vector<uint8_t> expected(p.total_dst);
    {
        size_t off = 0;
        for (const auto& s : p.segs) {
            if (s.kind == Q4RestoreSegment::Kind::Vec) {
                std::memcpy(expected.data() + off, s.vec->data(), s.bytes);
            } else {
                size_t co = 0;
                for (const auto& b : s.cow->blocks) {
                    if (b && !b->empty()) {
                        std::memcpy(expected.data() + off + co, b->data(), b->size());
                        co += b->size();
                    }
                }
            }
            off += s.bytes;
        }
    }

    // Use a small staging buffer so every chunking/flush/oversized-block path is exercised.
    for (size_t stage_cap : {size_t{0}, size_t{7}, size_t{64}, size_t{300}, size_t{8192}}) {
        std::vector<uint8_t> stage(stage_cap);
        std::vector<uint8_t> dst(p.total_dst, 0xEE);
        size_t syncs = 0, h2d_bytes = 0, h2d_calls = 0;
        q4_restore_segments_staged(
            p.segs, stage_cap ? stage.data() : nullptr, stage_cap,
            [&](void* d, const void* src, size_t n) {
                const auto off = static_cast<size_t>(reinterpret_cast<uintptr_t>(d) - 1);
                CHECK(off + n <= dst.size());
                std::memcpy(dst.data() + off, src, n);
                h2d_bytes += n;
                ++h2d_calls;
            },
            [&]() { ++syncs; });
        CHECK(dst == expected);
        CHECK(h2d_bytes == p.total_dst);
        if (stage_cap == 64 || stage_cap == 300) CHECK(syncs > 0);
        if (stage_cap == 0 || stage_cap == 8192) CHECK(syncs == 0);
    }

    // Mirror packing with an uneven chunk chain (crosses boundaries inside vectors and COW blocks).
    std::vector<std::vector<uint8_t>> chunks;
    const size_t caps[] = {5, 17, 256, 1, 63, 4096, 2048};
    for (size_t c : caps) chunks.emplace_back(c, 0xA5);
    {
        std::vector<std::span<uint8_t>> w;
        for (auto& c : chunks) w.emplace_back(c.data(), c.size());
        q4_pack_restore_segments(p.segs, w);
        std::vector<std::span<const uint8_t>> r;
        for (const auto& c : chunks) r.emplace_back(c.data(), c.size());
        std::vector<uint8_t> dst(p.total_dst, 0xEE);
        size_t upload_bytes = 0, upload_calls = 0;
        q4_replay_restore_segments_from_mirror(p.segs, r, [&](void* d, const void* src, size_t n) {
            const auto off = static_cast<size_t>(reinterpret_cast<uintptr_t>(d) - 1);
            CHECK(off + n <= dst.size());
            std::memcpy(dst.data() + off, src, n);
            upload_bytes += n;
            ++upload_calls;
        });
        CHECK(dst == expected);
        CHECK(upload_bytes == p.total_dst);
        CHECK(upload_calls >= p.segs.size());
        // Replay splits at chunk boundaries even for a single segment.
        bool split_seen = upload_calls > p.segs.size();
        CHECK(split_seen);
    }

    // FAIL-CLOSED: too-small chunk chain and truncated replay throw cleanly.
    {
        std::vector<uint8_t> small(64, 0);
        std::vector<std::span<uint8_t>> w{std::span<uint8_t>(small.data(), small.size())};
        CHECK(throws_with([&] { q4_pack_restore_segments(p.segs, w); }, "too small"));
        std::vector<std::span<const uint8_t>> r{std::span<const uint8_t>(small.data(), small.size())};
        CHECK(throws_with([&] {
            q4_replay_restore_segments_from_mirror(p.segs, r, [](void*, const void*, size_t) {});
        }, "truncated"));
    }

    // A COW block-sum mismatch is rejected before any pack/replay.
    {
        Q4CowBuf bad;
        bad.total_bytes = 10;
        bad.block_bytes = 0;
        bad.blocks.push_back(std::make_shared<Q4PageBytes>(4));
        std::vector<Q4RestoreSegment> bad_segs{Q4RestoreSegment::cow_seg(nullptr, bad)};
        std::string err;
        CHECK(!q4_validate_restore_segments(bad_segs, &err));
        CHECK(err.find("sum mismatch") != std::string::npos);
        CHECK(throws_with([&] {
            std::vector<uint8_t> buf(16, 0);
            std::vector<std::span<uint8_t>> w{std::span<uint8_t>(buf.data(), buf.size())};
            q4_pack_restore_segments(bad_segs, w);
        }, "COW block byte sum mismatch"));
    }
}

static void test_mirror_cache_lru_and_lifecycle() {
    Q4RestoreMirrorCache cache;
    CHECK(!cache.enabled());
    cache.configure(4, 16); // 64 bytes total
    CHECK(cache.enabled());
    CHECK(cache.max_bytes() == 64);
    CHECK(cache.used_bytes() == 0 && cache.entry_count() == 0);

    auto a = std::make_shared<Q4PrefixEntry>();
    auto b = std::make_shared<Q4PrefixEntry>();
    auto c = std::make_shared<Q4PrefixEntry>();
    a->ranks.resize(1);
    b->ranks.resize(1);
    c->ranks.resize(1);
    a->self_ref = a;
    b->self_ref = b;
    c->self_ref = c;
    std::weak_ptr<const void> wa(a), wb(b), wc(c);
    std::vector<uint32_t> ids;

    CHECK(cache.acquire(17, a.get(), wa, &a->ranks[0], ids));
    CHECK(ids.size() == 2 && cache.used_chunks() == 2 && cache.entry_count() == 1);
    CHECK(cache.acquire(17, b.get(), wb, &b->ranks[0], ids));
    CHECK(cache.used_chunks() == 4 && cache.entry_count() == 2);

    // Touch A so B is the LRU victim; C needs two chunks and must evict only B.
    std::vector<uint32_t> got;
    size_t got_bytes = 0;
    CHECK(cache.lookup(a.get(), wa, &a->ranks[0], got, got_bytes));
    CHECK(got.size() == 2 && got_bytes == 17);
    CHECK(cache.lookup(a.get(), wa, &a->ranks[0], got, got_bytes));
    CHECK(cache.acquire(17, c.get(), wc, &c->ranks[0], ids));
    CHECK(cache.entry_count() == 2);
    CHECK(cache.used_chunks() == 4);
    CHECK(cache.lookup(a.get(), wa, &a->ranks[0], got, got_bytes)); // A survived
    CHECK(!cache.lookup(b.get(), wb, &b->ranks[0], got, got_bytes)); // B evicted
    CHECK(cache.lookup(c.get(), wc, &c->ranks[0], got, got_bytes));

    // Lookup is keyed by snapshot address and weak owner, not just owner.
    const void* other_key = reinterpret_cast<const void*>(0x1234);
    // Use a second rank address in the same entry as the key.
    CHECK(!cache.lookup(c.get(), wc, other_key, got, got_bytes));
    CHECK(cache.lookup(c.get(), wc, &c->ranks[0], got, got_bytes));

    // Wrong owner pointer for a live weak identity must not hit.
    CHECK(!cache.lookup(reinterpret_cast<const void*>(0x1), wc, &c->ranks[0], got, got_bytes));
    CHECK(!cache.lookup(c.get(), std::weak_ptr<const void>(), &c->ranks[0], got, got_bytes));

    // Oversized/zero/disabled acquisitions fail without evicting live entries.
    CHECK(!cache.acquire(0, a.get(), wa, &a->ranks[0], ids));
    CHECK(!cache.acquire(65, a.get(), wa, &a->ranks[0], ids));
    CHECK(cache.lookup(c.get(), wc, &c->ranks[0], got, got_bytes));
    Q4RestoreMirrorCache off;
    CHECK(!off.acquire(16, a.get(), wa, &a->ranks[0], ids));

    // Dropping the owner expires the weak identity; pruning returns its chunks to the budget.
    const size_t used_before = cache.used_chunks();
    CHECK(used_before > 0);
    c.reset(); // B already expired/evicted, A still alive
    cache.prune_expired();
    const size_t used_after_c = cache.used_chunks();
    CHECK(used_after_c <= used_before);
    a.reset();
    cache.prune_expired();
    CHECK(cache.entry_count() == 0 && cache.used_chunks() == 0);

    // Re-acquire with a fresh owner after expiry uses the freed chunks.
    auto d = std::make_shared<Q4PrefixEntry>();
    d->ranks.resize(1);
    d->self_ref = d;
    std::weak_ptr<const void> wd(d);
    CHECK(cache.acquire(64, d.get(), wd, &d->ranks[0], ids));
    CHECK(ids.size() == 4 && cache.used_chunks() == 4 && cache.used_bytes() == 64);
    // Re-acquiring the same key replaces its old mirror cleanly.
    CHECK(cache.acquire(16, d.get(), wd, &d->ranks[0], ids));
    CHECK(ids.size() == 1 && cache.used_chunks() == 1 && cache.entry_count() == 1);
    CHECK(cache.remove(d.get(), &d->ranks[0]));
    CHECK(cache.used_chunks() == 0 && cache.entry_count() == 0);
    CHECK(!cache.remove(d.get(), &d->ranks[0]));
    cache.clear();
    CHECK(!cache.enabled() && cache.used_chunks() == 0);
}

static void test_prefix_cache_identity_cow_system_map() {
    // Prefix cache identity is set only for stored entries, COW/system-map behavior is unchanged.
    Q4PrefixCache cache2(true, 64, 64ULL << 30);
    cache2.set_system_map_limit(2);
    constexpr int S = 1024;
    std::vector<int32_t> sys(S);
    for (int i = 0; i < S; ++i) sys[i] = 1000 + i;
    auto make_entry = [&](const std::vector<int32_t>& toks, int split_len) {
        auto e = std::make_shared<Q4PrefixEntry>();
        e->tokens = toks;
        e->split_len = split_len;
        e->ranks.resize(1);
        e->ranks[0].len = (int)toks.size();
        e->ranks[0].k_cache.resize(1);
        e->ranks[0].v_cache.resize(1);
        e->ranks[0].k_scale.resize(1);
        e->ranks[0].v_scale.resize(1);
        e->ranks[0].idx_k_pool.resize(1);
        auto raw = pattern((size_t)(toks.size() / 1024) * 1024, 0x7A);
        e->ranks[0].k_cache[0].assign_flat(raw.data(), raw.size(), 1024);
        return e;
    };
    auto sys_entry = make_entry(sys, S);
    CHECK(cache2.put(sys_entry));
    CHECK(sys_entry->self_ref.lock() == sys_entry);
    CHECK(cache2.pinned_count() == 1 && cache2.system_map_size() == 1);
    std::vector<int> follow = sys;
    follow.push_back(77);
    auto hit = cache2.find_best(follow, false, false, S);
    CHECK(hit == sys_entry);
    CHECK(hit && hit->self_ref.lock() == hit);
    CHECK(cache2.system_map_hits() == 1);

    // COW prefix sharing still points at the same block objects.
    std::vector<int32_t> longer = sys;
    for (int i = 0; i < 1024; ++i) longer.push_back(5000 + i);
    auto longer_entry = make_entry(longer, S);
    CHECK(cache2.put(longer_entry));
    CHECK(longer_entry->ranks[0].k_cache[0].blocks[0] == sys_entry->ranks[0].k_cache[0].blocks[0]);
    CHECK(longer_entry->self_ref.lock() == longer_entry);

    // An entry refused for budget never enters the cache and cannot key a mirror.
    Q4PrefixCache tiny(true, 1, 64ULL << 30); // 1 MiB
    auto huge = make_entry(sys, S);
    huge->ranks[0].k_cache[0].assign_flat(nullptr, 8ULL << 20, 1024);
    CHECK(!tiny.put(huge));
    CHECK(huge->self_ref.expired());

    // Clearing the cache drops the stored identity once callers release their shared_ptr.
    cache2.clear();
    CHECK(sys_entry->self_ref.lock() == sys_entry); // our local ptr still alive
    sys_entry.reset();
    longer_entry.reset();
    hit.reset();
    CHECK(cache2.size() == 0 && cache2.cur_bytes() == 0);
}

int main() {
    SECTION("XE_PREFIX_PINNED_RESTORE_MB strict env parsing", test_env_parse);
    SECTION("restore segment validation and staged-vs-mirror exact byte parity", test_segment_validation_and_staging_vs_mirror);
    SECTION("pinned restore mirror cache: chunk budget, LRU eviction, weak identity, fallback", test_mirror_cache_lru_and_lifecycle);
    SECTION("prefix cache identity for mirrors with COW dedup and system-map pinning", test_prefix_cache_identity_cow_system_map);

    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
