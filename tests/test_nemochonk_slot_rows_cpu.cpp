// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Host rules of the NemoChonk shared decode step (src/nemochonk_slot_rows.hpp): exact 4-row chunking, draft policy,
// slot configuration gate and the --tp 2 KV reservation on both ranks.

#include "../src/nemochonk_slot_rows.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace xe2;

static int g_fail = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

static_assert(kNemoChonkRowChunk == 4, "row-invariant GEMV / MoE decode kernels cover M <= 4");
static_assert(kNemoChonkSlotRowsMax == 16, "forward scratch and pinned top-K readback hold kMaxVerify = 16 rows");

static void test_chunks() {
    CHECK(nc_row_chunks(0).empty());
    for (int M = 1; M <= kNemoChonkSlotRowsMax; ++M) {
        const auto ch = nc_row_chunks(M);
        int next = 0;
        for (size_t i = 0; i < ch.size(); ++i) {
            CHECK(ch[i].r0 == next);                    // in order, no gap, no overlap
            CHECK(ch[i].n >= 1 && ch[i].n <= kNemoChonkRowChunk);
            if (i + 1 < ch.size()) CHECK(ch[i].n == kNemoChonkRowChunk);  // only the last chunk is short
            next += ch[i].n;
        }
        CHECK(next == M);
        CHECK((int)ch.size() == (M + kNemoChonkRowChunk - 1) / kNemoChonkRowChunk);
        // M <= 4 is one chunk: the #225 path dispatches exactly as before.
        if (M <= kNemoChonkRowChunk) CHECK(ch.size() == 1 && ch[0].n == M);
    }
    const auto c13 = nc_row_chunks(13);
    CHECK(c13.size() == 4 && c13[3].r0 == 12 && c13[3].n == 1);
}

static void test_draft_policy() {
    CHECK(!nc_slot_step_drafts(0));
    CHECK(nc_slot_step_drafts(1));
    CHECK(nc_slot_step_drafts(2));     // 2 writers x (token + draft) = 4 rows, one chunk (as in #225)
    for (size_t w = 3; w <= 16; ++w) CHECK(!nc_slot_step_drafts(w));
}

static NcSlotsConfig cfg(int slots, int tp, int ep, bool exl3) {
    NcSlotsConfig c;
    c.slots = slots;
    c.tp_size = tp;
    c.ep_size = ep;
    c.block_begin = 0;
    c.block_end = 40;
    c.num_blocks = 40;
    c.exl3 = exl3;
    return c;
}

static void test_config_gate() {
    CHECK(nc_slots_config_error(cfg(1, 2, 1, true)).empty());     // one slot: never gated here
    CHECK(nc_slots_config_error(cfg(4, 1, 1, true)).empty());     // #225: EXL3 on one GPU
    CHECK(nc_slots_config_error(cfg(16, 1, 1, true)).empty());
    CHECK(nc_slots_config_error(cfg(16, 1, 1, false)).empty());   // non-EXL3 on one GPU (residency checked later)
    CHECK(nc_slots_config_error(cfg(16, 2, 1, false)).empty());   // --tp 2, official checkpoint
    CHECK(!nc_slots_config_error(cfg(17, 1, 1, false)).empty());
    CHECK(!nc_slots_config_error(cfg(4, 2, 1, true)).empty());    // EXL3 stays single-GPU
    CHECK(!nc_slots_config_error(cfg(4, 1, 2, false)).empty());   // --ep
    CHECK(!nc_slots_config_error(cfg(4, 4, 1, false)).empty());
    NcSlotsConfig pp = cfg(4, 1, 1, false);
    pp.block_end = 20;                                            // first stage of a --pp split
    CHECK(!nc_slots_config_error(pp).empty());
    pp.block_begin = 20;
    pp.block_end = 40;
    CHECK(!nc_slots_config_error(pp).empty());

    CHECK(nc_slots_residency_error(1, false, true).empty());
    CHECK(nc_slots_residency_error(4, true, true).empty());       // EXL3 streams experts by design (#225)
    CHECK(nc_slots_residency_error(4, false, false).empty());
    CHECK(!nc_slots_residency_error(4, false, true).empty());
}

// Two ranks with the same slot layout; each maps tokens from its own pool. A slot that is not the requester can be
// freed (make_room) on both ranks at once, as the pipeline's callback does.
struct FakeRank {
    int capacity = 0;
    std::vector<int> mapped;
    int calls = 0;
    int used() const {
        int u = 0;
        for (int m : mapped) u += m;
        return u;
    }
    bool fits(int slot, int tokens) {
        ++calls;
        if (tokens <= mapped[(size_t)slot]) return true;
        if (used() - mapped[(size_t)slot] + tokens > capacity) return false;
        mapped[(size_t)slot] = tokens;
        return true;
    }
};

static void test_reserve() {
    // Room on both ranks: no make_room.
    {
        FakeRank a{1000, {0, 0, 0}}, b{1000, {0, 0, 0}};
        int rooms = 0;
        const bool ok = nc_reserve_all_ranks(2, [&](int r) { return (r ? b : a).fits(0, 500); }, [&] { ++rooms; return false; });
        CHECK(ok && rooms == 0 && a.mapped[0] == 500 && b.mapped[0] == 500);
    }
    // Rank 1 is short (the ranks can drift by rounding); every iteration asks both ranks.
    {
        FakeRank a{1000, {0, 300, 0}}, b{1000, {0, 600, 0}};
        int rooms = 0;
        const bool ok = nc_reserve_all_ranks(
            2, [&](int r) { return (r ? b : a).fits(0, 500); },
            [&] {
                ++rooms;
                if (a.mapped[1] == 0 && b.mapped[1] == 0) return false;
                a.mapped[1] = b.mapped[1] = 0;                    // idle slot 1 released on both ranks
                return true;
            });
        CHECK(ok && rooms == 1);
        CHECK(a.calls == 2 && b.calls == 2);                      // no short-circuit past a failing rank
        CHECK(a.mapped[0] == 500 && b.mapped[0] == 500);
    }
    // Nothing to free: fail-closed, and rank 1 was still asked after rank 0 failed.
    {
        FakeRank a{1000, {0, 900, 0}}, b{1000, {0, 900, 0}};
        int order = 0, rank0_seen = -1, rank1_seen = -1;
        const bool ok = nc_reserve_all_ranks(
            2,
            [&](int r) {
                (r ? rank1_seen : rank0_seen) = order++;
                return (r ? b : a).fits(2, 200);
            },
            [] { return false; });
        CHECK(!ok && rank0_seen == 0 && rank1_seen == 1);
    }
    // A make_room that claims progress but frees nothing cannot loop forever.
    {
        FakeRank a{10, {0}}, b{10, {0}};
        long rooms = 0;
        const bool ok = nc_reserve_all_ranks(2, [&](int r) { return (r ? b : a).fits(0, 50); }, [&] { ++rooms; return true; });
        CHECK(!ok && rooms == (1 << 16));
    }
    // One rank only (single GPU) behaves like the plain check.
    {
        FakeRank a{100, {0}};
        CHECK(nc_reserve_all_ranks(1, [&](int) { return a.fits(0, 100); }, [] { return false; }));
        CHECK(!nc_reserve_all_ranks(1, [&](int) { return a.fits(0, 101); }, [] { return false; }));
    }
}

// Slot-mode scratch: sized at load for the largest forward a request can run, never grown later.
static void test_scratch_sizing() {
    // Same rule as the pipeline's prefill step.
    CHECK(nc_prefill_step(0, 0, false, false) == 1024);
    CHECK(nc_prefill_step(0, 0, false, true) == 4096);
    CHECK(nc_prefill_step(0, 0, true, true) == 2048);
    CHECK(nc_prefill_step(0, 512, false, true) == 512);
    CHECK(nc_prefill_step(0, 8192, false, true) == 4096);
    CHECK(nc_prefill_step(0, 8192, true, false) == 2048);
    CHECK(nc_prefill_step(16384, 512, false, true) == 16384);   // XE_NC_PREFILL_CHUNK wins
    // Worst case over prefill chunk, MTP catch-up (64 hidden states) and a shared / verify step (16 rows).
    CHECK(nc_slot_scratch_rows(4096, 64, 16) == 4096);
    CHECK(nc_slot_scratch_rows(32, 64, 16) == 64);
    CHECK(nc_slot_scratch_rows(8, 0, 16) == 16);
    const uint64_t GiB = 1ULL << 30, MiB = 1ULL << 20;
    // Reserve after the experts: the driver margin once, plus the buffers the load allocates after the experts.
    CHECK(nc_slot_vram_reserve(GiB, 0) == GiB);
    CHECK(nc_slot_vram_reserve(2 * GiB, 61 * MiB) == 2 * GiB + 61 * MiB);
    // One GPU: one 512-entry int32 slot map per MoE layer and the 64-byte position buffer.
    CHECK(nc_slot_after_experts_bytes(0, 512, false, 3072, 768, 4096) == 64);
    CHECK(nc_slot_after_experts_bytes(33, 512, false, 3072, 768, 4096) == 33ULL * 2048 + 64);
    // Nano on --tp 2: two 4096-row all-reduce slots of max(3072 BF16, 768 F32) = 6144 B, the INT8 pack of
    // 4096 x 3072 B plus 4096 F32 scales, 64 B flags, 256 B sync word, two 16 B peer tables: ~60 MiB.
    const uint64_t peer = 2ULL * 4096 * 6144 + (4096ULL * 3072 + 4096 * 4) + 64 + 256 + 16 + 16;
    CHECK(nc_slot_after_experts_bytes(33, 512, true, 3072, 768, 4096) == 33ULL * 2048 + 64 + peer);
    CHECK(peer < 61 * MiB);
    // The load error names what to lower.
    const std::string e = nc_slots_residency_error(16, false, true, 20.5, 19.75);
    CHECK(e.find("20.50 GiB") != std::string::npos && e.find("19.75 GiB") != std::string::npos);
    for (const char* knob : {"--max-seq", "XE_NC_KV_POOL_TOKENS", "--max-concurrent", "--mtp-k 0"}) {
        CHECK(e.find(knob) != std::string::npos);
    }
}

// The slots' KV layout: every array of a slot in one range, in 128-token blocks.
static void test_kv_layout() {
    const uint64_t MiB = 1ULL << 20, page = 2 * MiB;
    // Nano: 8 DSA layers (FP8 KV 528 B, indexer keys 128 B, key scales 4 B), MTP (BF16 KV 1024 B, 128, 4).
    std::vector<uint64_t> rows;
    for (int l = 0; l < 8; ++l) rows.insert(rows.end(), {528, 128, 4});
    const NcKvLayout no_mtp = nc_kv_layout(rows);
    rows.insert(rows.end(), {1024, 128, 4});
    const NcKvLayout lay = nc_kv_layout(rows);
    CHECK(no_mtp.row_sum() == 8 * 660);
    CHECK(lay.row_sum() == 8 * 660 + 1156);
    CHECK(lay.block == 128ULL * (8 * 660 + 1156));
    // Every array of every block starts 512-byte aligned.
    for (size_t a = 0; a < rows.size(); ++a) CHECK(lay.off[a] % 512 == 0);
    CHECK(lay.bytes_for(0) == 0 && lay.bytes_for(1) == lay.block && lay.bytes_for(128) == lay.block &&
          lay.bytes_for(129) == 2 * lay.block);
    // An array of its own (block = 128 * row) is addressed exactly as [max_seq, row].
    for (uint64_t row : {4ULL, 128ULL, 528ULL, 1024ULL}) {
        for (int pos : {0, 1, 127, 128, 129, 4095, 32767, 1048575}) CHECK(nc_kv_off(pos, 128 * row, row) == (uint64_t)pos * row);
    }
    // In the grouped range the arrays never overlap and every row stays inside bytes_for(pos + 1).
    {
        const int T = 1000;
        std::vector<uint8_t> owner(lay.bytes_for(T), 0xFF);
        bool overlap = false, outside = false;
        for (int pos = 0; pos < T; ++pos) {
            for (size_t a = 0; a < rows.size(); ++a) {
                const uint64_t at = lay.off[a] + nc_kv_off(pos, lay.block, rows[a]);
                if (at + rows[a] > lay.bytes_for(pos + 1)) outside = true;
                for (uint64_t b = 0; b < rows[a]; ++b) {
                    overlap = overlap || owner[at + b] != 0xFF;
                    owner[at + b] = (uint8_t)a;
                }
            }
        }
        CHECK(!overlap && !outside);
    }
    // Fail-closed rows.
    bool threw = false;
    try { (void)nc_kv_layout({528, 6}); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // The pool guarantee: pool_tokens tokens fit in the pool's pages however the slots split them.
    {
        const int slots = 16, T = 32768;
        const uint64_t pool_tokens = (uint64_t)T * slots;
        const uint64_t chunks = nc_kv_pool_bytes(pool_tokens, lay, slots, page) / page;
        uint32_t x = 12345;
        for (int trial = 0; trial < 2000; ++trial) {
            uint64_t left = pool_tokens, used = 0;
            for (int s = 0; s < slots; ++s) {
                x = x * 1664525u + 1013904223u;
                const uint64_t t = (s == slots - 1) ? std::min<uint64_t>(left, T) : std::min<uint64_t>({left, (uint64_t)T, x % (T + 1)});
                left -= t;
                used += nc_kv_slot_pages(lay, (int)t, page);
            }
            CHECK(used <= chunks);
        }
        // Every slot full at once (the default pool of a 32K context).
        CHECK((uint64_t)slots * nc_kv_slot_pages(lay, T, page) <= chunks);
    }
    // Pages of 16 full 32K slots, separate arrays (each rounded to 2 MiB) vs one range per slot.
    auto separate = [&](const std::vector<uint64_t>& r, int T) {
        uint64_t p = 0;
        for (uint64_t row : r) p += ((uint64_t)T * row + page - 1) / page;
        return p;
    };
    std::vector<uint64_t> rows_no_mtp(rows.begin(), rows.begin() + 24);
    CHECK(16 * separate(rows_no_mtp, 32768) == 1536);              // 3.00 GiB (--mtp-k 0)
    CHECK(16 * nc_kv_slot_pages(no_mtp, 32768, page) == 1328);       // 2.59 GiB: 416 MiB less
    CHECK(16 * separate(rows, 32768) == 1840);                       // 3.59 GiB (MTP on)
    CHECK(16 * nc_kv_slot_pages(lay, 32768, page) == 1616);          // 3.16 GiB: 448 MiB less
}

int main() {
    test_scratch_sizing();
    test_chunks();
    test_draft_policy();
    test_config_gate();
    test_reserve();
    test_kv_layout();
    if (g_fail) {
        std::fprintf(stderr, "test_nemochonk_slot_rows_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_slot_rows_cpu: PASS\n");
    return 0;
}
