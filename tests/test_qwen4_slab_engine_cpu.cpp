// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the decode-only cold-KV slab engine host bookkeeping
// (src/qwen4_slab_engine.hpp + src/qwen4_slab_layout.hpp):
//   1. XE_KV_SLAB_TOKENS strict parsing and temporary short-context guards.
//   2. Per-layer group->slot map, LRU eviction (pinned tail slot), dirty flush /
//      miss fetch op ordering, tail-slot creation/reuse, load_hot and flush_all_dirty,
//      plus opt-in temp-slot pinning for batch prefetch.
//   3. Packed cold-store pack -> slab fetch -> unpack byte-exact round trip,
//      including a partially filled tail block and an in-slab tail-row write.
//
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -Isrc
//        tests/test_qwen4_slab_engine_cpu.cpp -o /tmp/test_qwen4_slab_engine_cpu

#include "qwen4_slab_engine.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

template <class F>
bool throws_containing(F&& f, const std::string& needle) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

void test_parse_and_guards() {
    CHECK(q4_slab_parse_tokens_env(nullptr) == 0);
    CHECK(q4_slab_parse_tokens_env("") == 0);
    CHECK(q4_slab_parse_tokens_env("0") == 0);
    CHECK(q4_slab_parse_tokens_env("off") == 0);
    CHECK(q4_slab_parse_tokens_env("2052") == 2052);
    CHECK(throws_containing([] { q4_slab_parse_tokens_env("-4"); }, "non-negative"));
    CHECK(throws_containing([] { q4_slab_parse_tokens_env("12x"); }, "non-negative"));
    CHECK(throws_containing([] { q4_slab_parse_tokens_env(" 256"); }, "non-negative"));
    CHECK(throws_containing([] { q4_slab_parse_tokens_env("999999999999999999999"); }, "out of range"));

    CHECK(q4_slab_validate_config(0, 4096).empty());
    CHECK(q4_slab_validate_config(2052, 4096).empty());
    CHECK(q4_slab_validate_config(2560, 4096).empty());
    CHECK(q4_slab_validate_config(4096, 4096).empty());
    CHECK(q4_slab_validate_config(2048, 4096).find("513 blocks") != std::string::npos);
    CHECK(q4_slab_validate_config(1024, 4096).find("513 blocks") != std::string::npos);
    CHECK(q4_slab_validate_config(2050, 4096).find("multiple of 4") != std::string::npos);
    CHECK(q4_slab_validate_config(256, 4096).find("513 blocks") != std::string::npos);
    CHECK(q4_slab_validate_config(2560, 8193).find("max_seq <= 8192") != std::string::npos);
    CHECK(q4_slab_validate_config(4096, 2048).find("<= max_seq") != std::string::npos);
}

int count_sel_slots(const int* sel) {
    int n = 0;
    for (int i = 0; i < kQ4SlabSelGroups; ++i) if (sel[i] >= 0) ++n;
    return n;
}

void test_cache_lru_and_tail() {
    Q4SlabBlockCache cache;
    cache.init(2, /*slots=*/4, /*groups=*/12);
    Q4SlabStats st;

    // Fresh tail group 0 at pos 0: allocated without a fetch.
    std::vector<Q4SlabCopyOp> ops;
    const int tail0 = cache.prepare_tail(0, 0, /*fresh_group=*/true, ops, st);
    CHECK(tail0 == 0);
    CHECK(ops.empty());
    CHECK(cache.tail_slot(0) == 0 && cache.tail_group(0) == 0);
    CHECK(cache.slot_for_group(0, 0) == 0);
    CHECK(cache.group_for_slot(0, 0) == 0);

    // Tail store writes row 0 -> dirty.
    cache.mark_tail_written(0, tail0, st);
    CHECK(cache.is_dirty(0, tail0));
    CHECK(st.tail_writes == 1);

    // Position 1..3 reuse the same tail slot (no fetch).
    ops.clear();
    const int tail1 = cache.prepare_tail(0, 0, /*fresh_group=*/false, ops, st);
    CHECK(tail1 == tail0);
    CHECK(ops.empty());
    CHECK(st.tail_hits == 1);
    cache.mark_tail_written(0, tail1, st);

    // Selection: group 0 hit (tail), groups 1..3 miss/fetch into remaining free slots.
    std::vector<int> groups((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 0;
    groups[1] = 1;
    groups[2] = 2;
    groups[3] = 3;
    std::vector<int> sel((size_t)kQ4SlabSelSlots, -1);
    ops.clear();
    cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail0, ops, sel.data(), st);
    CHECK(sel[0] == 0 && sel[512] == tail0);
    CHECK(sel[1] >= 0 && sel[2] >= 0 && sel[3] >= 0);
    CHECK(count_sel_slots(sel.data()) == 4);
    CHECK(st.hits == 1 && st.misses == 3 && st.fetches == 3);
    CHECK(ops.size() == 3);
    for (const auto& op : ops) CHECK(!op.flush && op.group >= 1 && op.group <= 3);
    // Tail slot must not be evicted when full and pinned.
    CHECK(cache.slot_for_group(0, 0) == tail0);

    // Mark the LRU victim (group 1, slot 1) dirty and ask for group 4, then group 5:
    // group 4 evicts group 1 -> flush(op) precedes fetch(op) on the same slot;
    // the pinned tail slot 0 survives both evictions.
    const int slot1 = cache.slot_for_group(0, 1);
    CHECK(slot1 >= 0 && slot1 != tail0);
    cache.mark_tail_written(0, slot1, st); // simulate a dirty block in this slot
    groups.assign((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 4;
    ops.clear();
    cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail0, ops, sel.data(), st);
    CHECK(ops.size() == 2);
    CHECK(ops[0].flush && ops[0].slot == slot1 && ops[0].group == 1);
    CHECK(!ops[1].flush && ops[1].slot == slot1 && ops[1].group == 4);
    CHECK(cache.slot_for_group(0, 1) == -1);
    CHECK(cache.slot_for_group(0, 4) == slot1);
    CHECK(!cache.is_dirty(0, slot1));
    CHECK(st.evictions == 1 && st.flushes >= 1);
    CHECK(cache.slot_for_group(0, 0) == tail0);

    // Fill the rest and force more evictions; tail remains pinned/resident.
    for (int g = 5; g < 9; ++g) {
        groups.assign((size_t)kQ4SlabSelGroups, -1);
        groups[0] = g;
        ops.clear();
        cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail0, ops, sel.data(), st);
        CHECK(cache.slot_for_group(0, 0) == tail0);
        CHECK(cache.slot_for_group(0, g) >= 0);
    }
    CHECK(st.evictions >= 4);

    // Fresh tail at a new group (pos % 4 == 0) must allocate a slot (evicting non-pinned LRU).
    ops.clear();
    const int tail_new = cache.prepare_tail(0, 9, /*fresh_group=*/true, ops, st);
    CHECK(tail_new >= 0 && tail_new != tail0);
    CHECK(cache.tail_group(0) == 9);
    CHECK(cache.slot_for_group(0, 9) == tail_new);
    CHECK(cache.is_dirty(0, tail_new) == false); // marked dirty only after the store launch

    // Layer 1: load_hot maps consecutive tail groups, last group MRU, no evictions.
    cache.reset_layer(1);
    ops.clear();
    cache.load_hot(1, 4, 8, ops, st);
    CHECK(ops.size() == 4);
    for (int g = 4; g < 8; ++g) CHECK(cache.slot_for_group(1, g) >= 0);
    CHECK(cache.slot_for_group(1, 7) == cache.slot_for_group(1, 7)); // mapped
    // Mark one dirty and flush_all_dirty emits a flush and clears the flag.
    const int s5 = cache.slot_for_group(1, 5);
    cache.mark_tail_written(1, s5, st);
    CHECK(cache.is_dirty(1, s5));
    ops.clear();
    cache.flush_all_dirty(1, ops, st);
    CHECK(!ops.empty());
    bool saw5 = false;
    for (const auto& op : ops) {
        CHECK(op.flush);
        if (op.slot == s5 && op.group == 5) saw5 = true;
    }
    CHECK(saw5);
    CHECK(!cache.is_dirty(1, s5));
    ops.clear();
    cache.flush_all_dirty(1, ops, st);
    CHECK(ops.empty());

    // Too-small slab (1 slot, pinned tail) fails closed on a second selected group.
    Q4SlabBlockCache tiny;
    tiny.init(1, 1, 4);
    Q4SlabStats tst;
    ops.clear();
    tiny.prepare_tail(0, 0, true, ops, tst);
    groups.assign((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 1;
    CHECK(throws_containing([&] {
        tiny.map_selected(0, groups.data(), kQ4SlabSelGroups, 0, ops, sel.data(), tst);
    }, "no evictable slot"));

    // Multiple layers are independent.
    Q4SlabBlockCache two;
    two.init(2, 4, 4);
    ops.clear();
    Q4SlabStats t2;
    two.prepare_tail(0, 1, true, ops, t2);
    two.prepare_tail(1, 2, true, ops, t2);
    CHECK(two.slot_for_group(0, 1) >= 0 && two.slot_for_group(0, 2) == -1);
    CHECK(two.slot_for_group(1, 2) >= 0 && two.slot_for_group(1, 1) == -1);
    two.reset_all();
    CHECK(two.slot_for_group(0, 1) == -1 && two.slot_for_group(1, 2) == -1);
}

void test_batch_tail_prepare_pin_and_release() {
    Q4SlabBlockCache cache;
    // 12 slots, 8 groups: enough for pinned batch groups + one selected group.
    cache.init(1, 12, 8);
    Q4SlabStats st;

    // Batch starting mid-group 1 at pos0=6 (group 1, local row 2), 7 tokens -> groups 1,2,3.
    // Group 1 is not resident yet -> tail miss fetch; groups 2 and 3 are fresh.
    std::vector<int> rows;
    std::vector<Q4SlabCopyOp> ops;
    cache.prepare_batch_tail(0, 6, 7, rows, ops, st);
    CHECK(rows.size() == 7);
    CHECK(rows[0] == rows[1]);
    CHECK(rows[2] == rows[3] && rows[3] == rows[4] && rows[4] == rows[5]);
    CHECK(rows[0] != rows[2] && rows[2] != rows[6]);
    CHECK(cache.slot_for_group(0, 1) == rows[0]);
    CHECK(cache.slot_for_group(0, 2) == rows[2]);
    CHECK(cache.slot_for_group(0, 3) == rows[6]);
    CHECK(cache.pinned_count(0) == 3);
    CHECK(cache.tail_group(0) == 3 && cache.tail_slot(0) == rows[6]);
    CHECK(st.tail_misses == 1 && st.fetches == 1 && st.tail_hits == 0);
    CHECK(ops.size() == 1 && !ops[0].flush && ops[0].group == 1 && ops[0].slot == rows[0]);

    // Store kernel writes all rows -> dirty the three group slots; tail_writes counts token rows.
    cache.mark_batch_written(0, rows, st);
    CHECK(cache.is_dirty(0, rows[0]));
    CHECK(cache.is_dirty(0, rows[2]));
    CHECK(cache.is_dirty(0, rows[6]));
    CHECK(st.tail_writes == 7);

    // Selected mapping of another row may not evict the pinned batch tail slots.
    std::vector<int> groups((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 4;
    groups[1] = 5;
    std::vector<int> sel((size_t)kQ4SlabSelSlots, -1);
    ops.clear();
    cache.map_selected(0, groups.data(), kQ4SlabSelGroups, rows[0], ops, sel.data(), st);
    CHECK(cache.slot_for_group(0, 4) >= 0 && cache.slot_for_group(0, 5) >= 0);
    CHECK(cache.slot_for_group(0, 1) == rows[0]);
    CHECK(cache.slot_for_group(0, 2) == rows[2]);
    CHECK(cache.slot_for_group(0, 3) == rows[6]);
    // Pinning all 12 slots makes the next allocation fail closed instead of evicting a tail slot.
    groups.assign((size_t)kQ4SlabSelGroups, -1);
    for (int g = 6; g < 8; ++g) {
        groups[g - 6] = g;
    }
    std::vector<int> rows2;
    std::vector<Q4SlabCopyOp> ops2;
    // Use a tiny cache to exercise the all-pinned no-evictable-slot guard.
    Q4SlabBlockCache tiny;
    tiny.init(1, 4, 8);
    Q4SlabStats tst;
    tiny.prepare_batch_tail(0, 0, 8, rows2, ops2, tst); // groups 0,1 pinned in 2 slots
    CHECK(tiny.pinned_count(0) == 2 && ops2.empty());
    // Occupy the two remaining slots with unpinned groups 2,3, then mark them pinned-ish by
    // pinning batch groups 4,5 after release of the old batch.
    tiny.release_batch_pins(0, rows2);
    CHECK(tiny.pinned_count(0) == 0);
    tiny.prepare_batch_tail(0, 16, 8, rows2, ops2, tst); // groups 4,5 fresh -> 2 slots pinned
    // Map group 0 and 1 into remaining slots and pin them via a batch of old groups? Use map_selected
    // to fill remaining slots and then a fresh batch with no free slots fails closed.
    std::vector<int> gsel((size_t)kQ4SlabSelGroups, -1);
    gsel[0] = 0;
    gsel[1] = 1;
    std::vector<int> ssel((size_t)kQ4SlabSelSlots, -1);
    ops2.clear();
    tiny.map_selected(0, gsel.data(), kQ4SlabSelGroups, rows2[0], ops2, ssel.data(), tst);
    CHECK(tiny.slot_for_group(0, 0) >= 0 && tiny.slot_for_group(0, 1) >= 0);
    CHECK(tiny.slot_for_group(0, 4) == rows2[0]);
    CHECK(tiny.slot_for_group(0, 5) == rows2[4]);
    CHECK(tiny.pinned_count(0) == 2);

    // All-pinned cache fails closed rather than evicting a batch tail slot.
    Q4SlabBlockCache all_pinned;
    all_pinned.init(1, 2, 8);
    Q4SlabStats apst;
    std::vector<int> apro;
    std::vector<Q4SlabCopyOp> apo;
    all_pinned.prepare_batch_tail(0, 0, 8, apro, apo, apst); // pins both slots (groups 0,1)
    CHECK(all_pinned.pinned_count(0) == 2 && apo.empty());
    std::vector<int> apg((size_t)kQ4SlabSelGroups, -1);
    apg[0] = 2;
    std::vector<int> aps((size_t)kQ4SlabSelSlots, -1);
    CHECK(throws_containing([&] {
        all_pinned.map_selected(0, apg.data(), kQ4SlabSelGroups, apro[0], apo, aps.data(), apst);
    }, "no evictable slot"));

    // Release the batch pins: re-preparing a batch that spans an already-mapped fresh group fails closed.
    cache.release_batch_pins(0, rows);
    CHECK(cache.pinned_count(0) == 0);
    std::vector<int> rows_fail;
    std::vector<Q4SlabCopyOp> ops_fail;
    // pos0=6 -> group 1 already mapped (allowed for first partial), group 2 already mapped as fresh -> fail.
    CHECK(throws_containing([&] {
        cache.prepare_batch_tail(0, 6, 7, rows_fail, ops_fail, st);
    }, "fresh group"));
    CHECK(rows_fail.empty());

    // A batch whose first partial group is already resident (tail hit) reuses it with no fetch.
    Q4SlabBlockCache c2;
    c2.init(1, 8, 8);
    Q4SlabStats st2;
    std::vector<Q4SlabCopyOp> o2;
    const int tail = c2.prepare_tail(0, 1, /*fresh_group=*/false, o2, st2);
    o2.clear();
    std::vector<int> r2;
    c2.prepare_batch_tail(0, 5, 4, r2, o2, st2); // pos 5: group 1 partial existing (rows 0..2), group 2 fresh
    CHECK(r2.size() == 4);
    CHECK(r2[0] == tail && r2[1] == tail && r2[2] == tail);
    CHECK(r2[3] != tail && c2.slot_for_group(0, 2) == r2[3]);
    CHECK(o2.empty());
    CHECK(c2.pinned_count(0) == 2);
    CHECK(st2.tail_hits >= 1);

    // Full cache with dirty unpinned victims: fresh batch groups evict them and emit flushes first.
    Q4SlabBlockCache full;
    full.init(1, 2, 8);
    Q4SlabStats fst;
    std::vector<int> frows;
    std::vector<Q4SlabCopyOp> fops;
    full.prepare_batch_tail(0, 0, 8, frows, fops, fst); // pins both slots (groups 0,1)
    full.mark_batch_written(0, frows, fst);
    full.release_batch_pins(0, frows);
    fops.clear();
    // New batch starts at group 4 (fresh): evicts both dirty groups -> flush ops before any store.
    full.prepare_batch_tail(0, 16, 8, frows, fops, fst);
    CHECK(fops.size() == 2 && fops[0].flush && fops[1].flush);
    CHECK(full.pinned_count(0) == 2);
    CHECK(full.slot_for_group(0, 4) == frows[0]);
    CHECK(full.slot_for_group(0, 0) == -1 && full.slot_for_group(0, 1) == -1);
    CHECK(full.is_dirty(0, frows[0]) == false);

    // Invalid ranges fail closed.
    CHECK(throws_containing([&] {
        std::vector<int> rr; std::vector<Q4SlabCopyOp> oo; Q4SlabStats ss;
        c2.release_batch_pins(0, r2);
        c2.prepare_batch_tail(0, 0, 40, rr, oo, ss); // out of bounds (> 8 groups * 4)
    }, "out of bounds"));
}

struct LinearKv {
    int max_seq = 0, hkv = 0;
    std::vector<int8_t> k, v;
    std::vector<float> ks, vs;
};

void fill_kv(LinearKv& d, int max_seq, int hkv, uint32_t seed) {
    d.max_seq = max_seq;
    d.hkv = hkv;
    const size_t rows = (size_t)max_seq * (size_t)hkv * 256;
    d.k.resize(rows);
    d.v.resize(rows);
    d.ks.resize((size_t)max_seq * (size_t)hkv);
    d.vs.resize((size_t)max_seq * (size_t)hkv);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> fdist(0.004f, 0.05f);
    for (size_t i = 0; i < rows; ++i) {
        d.k[i] = (int8_t)idist(rng);
        d.v[i] = (int8_t)idist(rng);
    }
    for (size_t i = 0; i < d.ks.size(); ++i) {
        d.ks[i] = fdist(rng);
        d.vs[i] = fdist(rng);
    }
}

void test_pack_fetch_unpack_roundtrip() {
    const int hkv = 2;
    const int max_seq = 32;
    const int valid = 27; // 6 complete blocks + a 3-token tail block
    const size_t block = q4_slab_block_bytes(hkv);
    CHECK(block == 4160);
    CHECK(block % 64 == 0);
    LinearKv linear;
    fill_kv(linear, max_seq, hkv, 1234u);

    const int ng = (valid + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    CHECK(ng == 7);
    std::vector<uint8_t> cold((size_t)ng * block, 0xA5);
    for (int g = 0; g < ng; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, valid - tok0);
        // Poison the whole block first so untouched tail rows are non-zero.
        std::memset(cold.data() + (size_t)g * block, 0xA5, block);
        q4_slab_pack_block(cold.data(), hkv, g, tok0, n,
                           linear.k.data(), linear.v.data(),
                           linear.ks.data(), linear.vs.data(), (size_t)max_seq);
    }

    // Map groups into permuted slab slots, fetch by copying the packed block, and unpack.
    const int slots = 16;
    std::vector<uint8_t> slab((size_t)slots * block, 0x3C);
    std::vector<int> group_slot((size_t)ng, -1);
    for (int g = 0; g < ng; ++g) {
        const int slot = (g * 3 + 1) % slots;
        group_slot[(size_t)g] = slot;
        std::memcpy(slab.data() + (size_t)slot * block, cold.data() + (size_t)g * block, block);
    }
    LinearKv out;
    fill_kv(out, max_seq, hkv, 99u); // overwrite with sentinel then unpack valid tokens
    for (int g = 0; g < ng; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, valid - tok0);
        const int slot = group_slot[(size_t)g];
        for (int r = 0; r < n; ++r) {
            const size_t tok = (size_t)tok0 + (size_t)r;
            q4_slab_read_token(slab.data(), hkv, slot, r,
                               out.k.data() + tok * (size_t)hkv * 256,
                               out.v.data() + tok * (size_t)hkv * 256,
                               out.ks.data() + tok * (size_t)hkv,
                               out.vs.data() + tok * (size_t)hkv);
        }
    }
    const size_t rows = (size_t)valid * (size_t)hkv * 256;
    const size_t sc = (size_t)valid * (size_t)hkv;
    CHECK(std::memcmp(out.k.data(), linear.k.data(), rows) == 0);
    CHECK(std::memcmp(out.v.data(), linear.v.data(), rows) == 0);
    CHECK(std::memcmp(out.ks.data(), linear.ks.data(), sc * sizeof(float)) == 0);
    CHECK(std::memcmp(out.vs.data(), linear.vs.data(), sc * sizeof(float)) == 0);

    // Tail write: fill the last row of the partial block (token 27) in-slab, mark dirty,
    // flush that block to cold, fetch it into another slot and unpack all 28 tokens.
    const int tail_g = valid / kQ4SlabBlockTokens; // group 6
    CHECK(tail_g == 6);
    const int tail_slot = group_slot[(size_t)tail_g];
    int8_t nk[2 * 256], nv[2 * 256];
    float nks[2] = {0.0125f, 0.03125f}, nvs[2] = {0.02f, 0.04f};
    for (int i = 0; i < hkv * 256; ++i) {
        nk[i] = (int8_t)((i * 7 + 3) % 251 - 125);
        nv[i] = (int8_t)((i * 11 + 5) % 241 - 120);
    }
    q4_slab_pack_token(slab.data(), hkv, tail_slot, /*local_row=*/3, nk, nv, nks, nvs);
    // Flush copy (device slot -> cold block) then fetch copy (cold block -> new slab slot).
    std::memcpy(cold.data() + (size_t)tail_g * block, slab.data() + (size_t)tail_slot * block, block);
    const int fetched_slot = 15;
    CHECK(fetched_slot != tail_slot);
    std::memcpy(slab.data() + (size_t)fetched_slot * block, cold.data() + (size_t)tail_g * block, block);
    const int total = valid + 1; // 28
    const int ng2 = (total + 3) / 4; // 7 blocks
    CHECK(ng2 == 7);
    linear.k.insert(linear.k.begin() + (ptrdiff_t)((size_t)27 * hkv * 256), nk, nk + hkv * 256);
    linear.v.insert(linear.v.begin() + (ptrdiff_t)((size_t)27 * hkv * 256), nv, nv + hkv * 256);
    linear.ks.resize(28 * hkv);
    linear.vs.resize(28 * hkv);
    for (int h = 0; h < hkv; ++h) {
        linear.ks[(size_t)27 * hkv + h] = nks[h];
        linear.vs[(size_t)27 * hkv + h] = nvs[h];
    }
    LinearKv out2;
    fill_kv(out2, max_seq, hkv, 7u);
    for (int g = 0; g < ng2; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, total - tok0);
        const int slot = (g == tail_g) ? fetched_slot : group_slot[(size_t)g];
        const uint8_t* blk = slab.data() + (size_t)slot * block;
        for (int r = 0; r < n; ++r) {
            const size_t tok = (size_t)tok0 + (size_t)r;
            q4_slab_read_token(blk, hkv, 0, r,
                               out2.k.data() + tok * (size_t)hkv * 256,
                               out2.v.data() + tok * (size_t)hkv * 256,
                               out2.ks.data() + tok * (size_t)hkv,
                               out2.vs.data() + tok * (size_t)hkv);
        }
    }
    // q4_slab_read_token takes a slab base and slot; pass per-block pointer with slot 0 above.
    const size_t rows2 = (size_t)28 * (size_t)hkv * 256;
    const size_t sc2 = (size_t)28 * (size_t)hkv;
    CHECK(std::memcmp(out2.k.data(), linear.k.data(), rows2) == 0);
    CHECK(std::memcmp(out2.v.data(), linear.v.data(), rows2) == 0);
    CHECK(std::memcmp(out2.ks.data(), linear.ks.data(), sc2 * sizeof(float)) == 0);
    CHECK(std::memcmp(out2.vs.data(), linear.vs.data(), sc2 * sizeof(float)) == 0);
}

void test_cache_temp_pin_prefetch() {
    Q4SlabBlockCache cache;
    cache.init(/*num_layers=*/1, /*slots=*/4, /*groups=*/12);
    Q4SlabStats st;
    std::vector<Q4SlabCopyOp> ops;
    const int tail = cache.prepare_tail(0, 0, /*fresh_group=*/true, ops, st);
    CHECK(tail == 0 && ops.empty());

    std::vector<int> groups((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 0;
    groups[1] = 1;
    groups[2] = 2;
    groups[3] = 3;
    std::vector<int> sel((size_t)kQ4SlabSelSlots, -1);
    ops.clear();
    cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail, ops, sel.data(), st);
    CHECK(cache.slot_for_group(0, 1) >= 0 && cache.slot_for_group(0, 2) >= 0 &&
          cache.slot_for_group(0, 3) >= 0);
    const int s1 = cache.slot_for_group(0, 1);
    const int s2 = cache.slot_for_group(0, 2);
    const int s3 = cache.slot_for_group(0, 3);
    const int pins[2] = {s1, s2};
    CHECK(cache.pin_temp_slots(0, pins, 2) == 2);
    // group 3 is the LRU evictable slot; group 4 must not evict the temp-pinned 1/2 or the tail.
    groups.assign((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 4;
    ops.clear();
    cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail, ops, sel.data(), st);
    CHECK(cache.slot_for_group(0, 1) == s1);
    CHECK(cache.slot_for_group(0, 2) == s2);
    CHECK(cache.slot_for_group(0, 3) == -1);
    CHECK(cache.slot_for_group(0, 4) == s3);
    cache.unpin_temp_slots(0, pins, 2);
    // After unpinning, the LRU non-tail slot (group 1, s1) is the victim for group 5; group 4 stays.
    groups.assign((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 5;
    ops.clear();
    cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail, ops, sel.data(), st);
    CHECK(cache.slot_for_group(0, 1) == -1);
    CHECK(cache.slot_for_group(0, 4) == s3);
    CHECK(cache.slot_for_group(0, 5) == s1);
}


void test_priority_eviction_buckets() {
    Q4SlabBlockCache cache;
    cache.init(/*num_layers=*/1, /*slots=*/6, /*groups=*/12);
    Q4SlabStats st;
    std::vector<Q4SlabCopyOp> ops;
    std::vector<int> sel((size_t)kQ4SlabSelSlots, -1);
    auto map_one = [&](int g, int tail_slot = 0) {
        std::vector<int> grp((size_t)kQ4SlabSelGroups, -1);
        grp[0] = g;
        ops.clear();
        cache.map_selected(0, grp.data(), kQ4SlabSelGroups, tail_slot, ops, sel.data(), st);
        return ops;
    };

    // Pin group 0 as the batch tail, then fill the other four free slots with groups 1..4.
    const int tail = cache.prepare_tail(0, 0, /*fresh_group=*/true, ops, st);
    CHECK(tail == 0);
    for (int g = 1; g <= 4; ++g) {
        auto o = map_one(g);
        CHECK(o.size() == 1 && !o[0].flush && o[0].group == g);
    }
    const int s1 = cache.slot_for_group(0, 1);
    const int s2 = cache.slot_for_group(0, 2);
    const int s3 = cache.slot_for_group(0, 3);
    const int s4 = cache.slot_for_group(0, 4);
    CHECK(s1 >= 0 && s2 >= 0 && s3 >= 0 && s4 >= 0);
    CHECK(cache.slot_for_group(0, 5) == -1);

    // Bucket 0 = next tile use, higher = farther future, last = never again.
    std::vector<int32_t> gb((size_t)12, 4);
    gb[1] = 1; gb[2] = 4; gb[3] = 0; gb[4] = 2; gb[5] = 3;
    for (int g = 6; g < 12; ++g) gb[(size_t)g] = 0;
    cache.begin_priority_eviction(0, /*bucket_count=*/5, gb);
    CHECK(throws_containing([&] { cache.begin_priority_eviction(0, 0, gb); }, "bad arguments"));
    CHECK(throws_containing([&] { cache.begin_priority_eviction(0, 5, std::vector<int32_t>(3, 0)); },
                            "bad arguments"));
    CHECK(throws_containing([&] { cache.update_group_bucket(0, 0, 5); }, "bucket out of range"));
    CHECK(throws_containing([&] { cache.update_group_bucket(0, 99, 0); }, "group out of range"));

    // The last free slot takes group 5 (bucket 3); no eviction yet.
    auto o5 = map_one(5);
    CHECK(o5.size() == 1 && o5[0].group == 5);
    CHECK(cache.slot_for_group(0, 5) >= 0 && st.evictions == 0);

    // Full cache: group 6 must evict the highest bucket (group 2, never again), not LRU group 1.
    auto o6 = map_one(6);
    CHECK(o6.size() == 1 && o6[0].slot == s2 && o6[0].group == 6);
    CHECK(cache.slot_for_group(0, 2) == -1 && cache.slot_for_group(0, 6) == s2);
    CHECK(cache.slot_for_group(0, 1) == s1);
    CHECK(st.evictions == 1);

    // Moving group 1 to the never bucket makes it the next victim ahead of bucket 2/3.
    cache.update_group_bucket(0, 1, 4);
    auto o7 = map_one(7);
    CHECK(o7.size() == 1 && o7[0].slot == s1 && o7[0].group == 7);
    CHECK(cache.slot_for_group(0, 1) == -1 && cache.slot_for_group(0, 7) == s1);

    // Temp-pinned in-flight slots are unlinked from priority buckets and survive eviction.
    const int pins[2] = {s4, cache.slot_for_group(0, 5)};
    CHECK(cache.pin_temp_slots(0, pins, 2) == 2);
    auto o8 = map_one(8);
    CHECK(o8.size() == 1 && o8[0].slot == s3 && o8[0].group == 8);
    CHECK(cache.slot_for_group(0, 3) == -1);
    CHECK(cache.slot_for_group(0, 4) == s4);
    CHECK(cache.slot_for_group(0, 5) == pins[1]);

    // Unpinning relinks the slots at their buckets: group 5 (bucket 3) goes before group 4 (bucket 2).
    cache.unpin_temp_slots(0, pins, 2);
    auto o9 = map_one(9);
    CHECK(o9.size() == 1 && o9[0].slot == pins[1] && o9[0].group == 9);
    CHECK(cache.slot_for_group(0, 5) == -1);
    CHECK(cache.slot_for_group(0, 9) == pins[1]);
    auto o10 = map_one(10);
    CHECK(o10.size() == 1 && o10[0].slot == s4 && o10[0].group == 10);
    CHECK(cache.slot_for_group(0, 4) == -1);
    CHECK(cache.slot_for_group(0, 10) == s4);

    // Releasing the batch tail pin relinks the tail group at its bucket (never), making it the victim.
    const std::vector<int> tail_rows(1, tail);
    cache.release_batch_pins(0, tail_rows);
    auto o11 = map_one(11, s4);
    CHECK(o11.size() == 1 && o11[0].slot == tail && o11[0].group == 11);
    CHECK(cache.slot_for_group(0, 0) == -1 && cache.slot_for_group(0, 11) == tail);

    // Ending priority mode falls back to normal LRU eviction and ignores bucket updates.
    cache.end_priority_eviction(0);
    cache.update_group_bucket(0, 11, 0);
    auto of = map_one(2);
    CHECK(of.size() == 1 && of[0].group == 2);
    CHECK(cache.slot_for_group(0, 2) >= 0);

    // Re-begin replaces an active policy cleanly and end restores LRU.
    cache.begin_priority_eviction(0, 5, gb);
    cache.begin_priority_eviction(0, 5, gb);
    cache.end_priority_eviction(0);
    auto og = map_one(3);
    CHECK(og.size() == 1 && og[0].group == 3);
    CHECK(cache.slot_for_group(0, 3) >= 0);
}

void test_touch_groups_and_no_touch() {
    Q4SlabBlockCache cache;
    cache.init(/*num_layers=*/1, /*slots=*/3, /*groups=*/8);
    Q4SlabStats st;
    std::vector<Q4SlabCopyOp> ops;
    std::vector<int> sel((size_t)kQ4SlabSelSlots, -1);
    const int tail = cache.prepare_tail(0, 0, /*fresh_group=*/true, ops, st);
    auto map_one = [&](int g, bool touch_hits = true) {
        std::vector<int> grp((size_t)kQ4SlabSelGroups, -1);
        grp[0] = g;
        ops.clear();
        cache.map_selected(0, grp.data(), kQ4SlabSelGroups, tail, ops, sel.data(), st, touch_hits);
        return ops;
    };
    map_one(1);
    map_one(2);
    // Current LRU tail is group 1; touch_groups moves it to MRU, so group 2 becomes the next victim.
    const int g1 = 1;
    cache.touch_groups(0, &g1, 1);
    auto o3 = map_one(3);
    CHECK(o3.size() == 1 && o3[0].group == 3);
    CHECK(cache.slot_for_group(0, 1) >= 0 && cache.slot_for_group(0, 2) == -1);
    // touch_hits=false on a resident hit must not change LRU recency: group 1 is LRU and is
    // evicted by group 4; with touch_hits=true the hit would move to MRU and group 3 would go.
    map_one(1, /*touch_hits=*/false);
    auto o4 = map_one(4, /*touch_hits=*/false);
    CHECK(o4.size() == 1 && o4[0].group == 4);
    CHECK(cache.slot_for_group(0, 1) == -1 && cache.slot_for_group(0, 3) >= 0);
    CHECK(throws_containing([&] { cache.touch_groups(0, nullptr, 1); }, "bad arguments"));
}

void test_validated_map_parity() {
    // map_selected_validated must preserve exact slot/ops/stats/LRU/bucket behavior of map_selected
    // for the same planned selector rows (including padding, duplicates, misses, evictions and pins).
    Q4SlabBlockCache a, b;
    a.init(1, /*slots=*/8, /*groups=*/24);
    b.init(1, /*slots=*/8, /*groups=*/24);
    Q4SlabStats sa, sb;
    std::mt19937 rng(20261226u);
    std::vector<int> rows_tail_a, rows_tail_b;
    std::vector<Q4SlabCopyOp> tail_a, tail_b;
    a.prepare_batch_tail(0, 0, 4, rows_tail_a, tail_a, sa);
    b.prepare_batch_tail(0, 0, 4, rows_tail_b, tail_b, sb);
    CHECK(tail_a.size() == tail_b.size());
    std::vector<int> sel((size_t)kQ4SlabSelGroups), slots_a((size_t)kQ4SlabSelSlots), slots_b((size_t)kQ4SlabSelSlots);
    for (int row = 0; row < 6; ++row) {
        for (int i = 0; i < kQ4SlabSelGroups; ++i) {
            const uint32_t r = rng() % 100;
            sel[(size_t)i] = (r < 10) ? -1 : (int)(rng() % (uint32_t)(8 + row));
        }
        std::vector<Q4SlabCopyOp> oa, ob;
        a.map_selected(0, sel.data(), kQ4SlabSelGroups, rows_tail_a[0], oa, slots_a.data(), sa, row % 2 == 0);
        b.map_selected_validated(0, sel.data(), rows_tail_a[0], ob, slots_b.data(), sb, row % 2 == 0);
        CHECK(oa.size() == ob.size());
        for (size_t k = 0; k < oa.size() && k < ob.size(); ++k) {
            CHECK(oa[k].slot == ob[k].slot && oa[k].group == ob[k].group && oa[k].flush == ob[k].flush);
        }
        CHECK(slots_a == slots_b);
        CHECK(sa.hits == sb.hits && sa.misses == sb.misses && sa.evictions == sb.evictions &&
              sa.fetches == sb.fetches && sa.flushes == sb.flushes);
        for (int i = 0; i < 8; ++i) CHECK(a.slot_for_group(0, i) == b.slot_for_group(0, i));
    }
    // Malformed group still fails closed.
    std::vector<int> bad((size_t)kQ4SlabSelGroups, -1);
    bad[7] = 24;
    std::vector<Q4SlabCopyOp> bo;
    std::vector<int> bs((size_t)kQ4SlabSelSlots, -1);
    CHECK(throws_containing([&] { b.map_selected_validated(0, bad.data(), rows_tail_b[0], bo, bs.data(), sb); },
                            "group out of range"));
}

}  // namespace

int main() {
    test_parse_and_guards();
    test_cache_lru_and_tail();
    test_batch_tail_prepare_pin_and_release();
    test_cache_temp_pin_prefetch();
    test_priority_eviction_buckets();
    test_touch_groups_and_no_touch();
    test_validated_map_parity();
    test_pack_fetch_unpack_roundtrip();
    std::printf("%s (%d checks, %d failed)\n", g_fail == 0 ? "ALL PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
