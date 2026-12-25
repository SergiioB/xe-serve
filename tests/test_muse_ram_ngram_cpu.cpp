// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "muse_ram_ngram.hpp"
#include "muse_spec_policy.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <vector>

using namespace xe2;

int main() {
    // 1. Basic 4-way MRU + longest match + adaptive length cap.
    {
        MuseRamNgramPool pool(4096, 1024, 512);
        assert(pool.enabled());
        std::vector<int32_t> seg1 = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
        pool.observe_tokens(seg1.data(), seg1.size());
        pool.end_segment();

        std::vector<int32_t> tail = {10, 11, 12, 13};
        int32_t out[16] = {};
        int mlen = 0;
        int got = pool.propose(tail.data(), tail.size(), 15, 4, out, &mlen);
        assert(mlen == 4);
        assert(got == 8); // adaptive cap: min(15, 4*2) = 8
        for (int i = 0; i < got; ++i) assert(out[i] == 14 + i);
    }

    // 2. Sentinel isolation: matches must never cross end_segment().
    {
        MuseRamNgramPool pool(4096, 1024, 512);
        std::vector<int32_t> a = {1, 2, 3, 4};
        std::vector<int32_t> b = {5, 6, 7, 8};
        pool.observe_tokens(a.data(), a.size());
        pool.end_segment();
        pool.observe_tokens(b.data(), b.size());
        pool.end_segment();

        std::vector<int32_t> tail_cross = {2, 3, 4, 5};
        int32_t out[16] = {};
        int got = pool.propose(tail_cross.data(), tail_cross.size(), 8, 3, out, nullptr);
        assert(got == 0);
        // Trailing end of segment a has sentinel right after 4 -> 0 continuation.
        got = pool.propose(a.data(), a.size(), 8, 3, out, nullptr);
        assert(got == 0);
    }

    // 3. Ring wrap-around safety (stale positions rejected cleanly).
    {
        MuseRamNgramPool pool(1024, 2048, 1024);
        std::vector<int32_t> early = {100, 101, 102, 103, 104, 105, 106, 107};
        pool.observe_tokens(early.data(), early.size());
        pool.end_segment();
        std::vector<int32_t> filler;
        filler.reserve(1500);
        for (int i = 0; i < 1500; ++i) filler.push_back(1000 + i);
        pool.observe_tokens(filler.data(), filler.size());
        pool.end_segment();
        std::vector<int32_t> q = {100, 101, 102, 103};
        int32_t out[16] = {};
        assert(pool.propose(q.data(), q.size(), 8, 4, out, nullptr) == 0);
        std::vector<int32_t> q2 = {2200, 2201, 2202, 2203};
        int got = pool.propose(q2.data(), q2.size(), 8, 4, out, nullptr);
        assert(got == 8 && out[0] == 2204 && out[7] == 2211);
    }

    // 4. Disk snapshot round-trip.
    {
        const std::string path = "/tmp/test_muse_ram_ngram_snap.bin";
        std::filesystem::remove(path);
        MuseRamNgramPool p1(4096, 1024, 512);
        std::vector<int32_t> s = {50, 51, 52, 53, 54, 55, 56, 57, 58};
        p1.observe_tokens(s.data(), s.size());
        p1.end_segment();
        assert(p1.save_snapshot(path));

        MuseRamNgramPool p2(4096, 1024, 512);
        assert(p2.load_snapshot(path));
        std::filesystem::remove(path);
        std::vector<int32_t> q = {50, 51, 52, 53};
        int32_t out[16] = {};
        int got = p2.propose(q.data(), q.size(), 8, 4, out, nullptr);
        assert(got == 5 && out[0] == 54 && out[4] == 58);
    }

    // 5. Hybrid override, post-DFlash chain extension (no index mutation), and EMA cooldown.
    {
        MuseRamNgramPool pool(4096, 1024, 512);
        std::vector<int32_t> shared = {200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211};
        pool.observe_tokens(shared.data(), shared.size());
        pool.end_segment();

        MuseSpecPolicy pol(4);
        pol.set_ram_pool(&pool);
        std::vector<int32_t> req = {200, 201, 202, 203};
        pol.observe(req.data(), req.size());
        std::vector<int32_t> drafts;
        int src = 0;
        pol.propose_hybrid_override(12, drafts, &src);
        assert(src == 2); // Tier-2 RAM pool hit
        assert(drafts.size() >= 4 && drafts[0] == 204 && drafts[1] == 205);

        // Chaining after DFlash-2 drafts without mutating permanent context.
        MuseSpecPolicy pol2(4);
        pol2.set_ram_pool(&pool);
        std::vector<int32_t> base = {300, 301, 200, 201};
        pol2.observe(base.data(), base.size());
        int32_t df[3] = {202, 203, 204};
        std::vector<int32_t> ext;
        int csrc = 0;
        pol2.propose_hybrid_chain(df, 3, 10, ext, &csrc);
        assert(csrc == 2);
        assert(!ext.empty() && ext[0] == 205 && ext[1] == 206);
        assert(pol2.ctx_size() == (int)base.size()); // index was NOT mutated

        // EMA cooldown triggers after repeated 0-accept pool rounds.
        for (int i = 0; i < 6; ++i) pol.on_pool_round(4, 0);
        pol.propose_hybrid_override(12, drafts, &src);
        assert(src == 0 && drafts.empty());
    }

    // 6. Tier-1 local context chain (--lookup-chain) without index mutation.
    {
        MuseContextCopy ctx;
        std::vector<int32_t> h = {40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 99, 40, 41};
        ctx.append(h.data(), h.size());
        int32_t extra[2] = {42, 43};
        std::vector<int32_t> out;
        int mlen = 0;
        int got = ctx.propose_after(extra, 2, 6, 4, out, &mlen);
        assert(mlen == 4 && got == 6);
        assert(out[0] == 44 && out[5] == 49);
        assert(ctx.size() == (int)h.size());
    }

    std::printf("PASS test_muse_ram_ngram_cpu\n");
    return 0;
}
