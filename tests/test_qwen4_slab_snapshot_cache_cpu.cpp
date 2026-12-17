// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the host-only multi-entry slab snapshot cache
// (src/qwen4_slab_snapshot_cache.hpp):
//   1. token-history keys, exact and longest-strict-prefix matching.
//   2. bounded in-memory LRU eviction (entries, bytes, oversize, make_room).
//   3. Q4SL131K v1 disk persistence: atomic files, strict header/payload CRC,
//      corrupt/mismatch fail-closed, async flush, disk budget/LRU eviction.
//   4. manager branch planner selection: exact / live / prefix-restore / baseline.
//   5. strict opt-in env parsing (default off; bad values fail closed).

#include "qwen4_slab_snapshot_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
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

struct TempDir {
    std::string path;
    TempDir() {
        const std::string tmpl =
            (std::filesystem::temp_directory_path() / "slabcacheXXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* p = ::mkdtemp(buf.data());
        if (!p) throw std::runtime_error("mkdtemp failed");
        path = p;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

std::shared_ptr<Q4SlabSnapshot> make_snap(const std::vector<int32_t>& tokens, uint8_t seed) {
    auto s = std::make_shared<Q4SlabSnapshot>();
    s->max_seq = 1024;
    s->num_layers = 1;
    s->state_layers = 1;
    s->hidden_size = 8;
    s->head_dim = 4;
    s->num_kv_heads = 1;
    s->vocab_size = 4;
    s->gdn_state_dtype = GdnStateDtype::F32;
    s->kv_k_quant_wire = 1;
    s->kv_v_quant_wire = 1;
    s->has_mtp = false;
    s->token_count = (int)tokens.size();
    s->tokens = tokens;
    s->prefill_logits = {0.125f, -0.25f, 0.5f, seed == 0 ? 0.0f : 0.75f};
    auto& rk = s->snap;
    rk.len = (int)tokens.size();
    rk.has_mtp = false;
    rk.gdn_state_dtype = GdnStateDtype::F32;
    rk.ple_conv_ring.assign(8, seed);
    rk.S_state.assign(1, std::vector<uint8_t>(16, seed));
    rk.conv_ring.assign(1, std::vector<uint8_t>(8, seed));
    const std::vector<uint8_t> flat(32, seed);
    for (auto* vec : {&rk.k_cache, &rk.v_cache, &rk.k_scale, &rk.v_scale}) {
        vec->resize(1);
        (*vec)[0].assign_flat(flat.data(), flat.size(), 16);
    }
    rk.k_sink.assign(1, std::vector<uint8_t>(4, seed));
    rk.v_sink.assign(1, std::vector<uint8_t>(4, seed));
    rk.idx_raw_k_ring.assign(1, std::vector<uint8_t>(8, seed));
    rk.idx_k_pool.resize(1);
    rk.idx_k_pool[0].assign_flat(flat.data(), 8, 8);
    return s;
}

Q4SlabSnapshotCacheConfig mem_cfg(int max_entries, size_t max_bytes) {
    Q4SlabSnapshotCacheConfig cfg;
    cfg.enabled = true;
    cfg.max_entries = max_entries;
    cfg.max_bytes = max_bytes;
    return cfg;
}

Q4SlabSnapshotCacheConfig disk_cfg(const std::string& dir, int mem_entries, size_t mem_bytes,
                                   int disk_entries, size_t disk_bytes, bool sync = true) {
    auto cfg = mem_cfg(mem_entries, mem_bytes);
    cfg.dir = dir;
    cfg.disk_max_entries = disk_entries;
    cfg.disk_max_bytes = disk_bytes;
    cfg.async_disk_write = !sync;
    return cfg;
}

void test_keys_and_matching() {
    const std::vector<int32_t> a = {10, 11, 12, 13, 14};
    const std::vector<int32_t> b = {10, 11, 12, 13, 14, 15, 16};
    const std::vector<int32_t> c = {9, 11, 12, 13, 14};
    CHECK(sha256_hex(q4_slab_snapshot_cache_key(a)) == sha256_hex(q4_slab_snapshot_cache_key(a)));
    CHECK(sha256_hex(q4_slab_snapshot_cache_key(a)) != sha256_hex(q4_slab_snapshot_cache_key(b)));
    CHECK(sha256_hex(q4_slab_snapshot_cache_key(a)) != sha256_hex(q4_slab_snapshot_cache_key(c)));
    CHECK(throws_containing([] { q4_slab_snapshot_cache_key(nullptr, 0); }, "Fail-closed"));

    auto sa = make_snap(a, 1);
    auto sb = make_snap(b, 2);
    auto sc = make_snap(c, 3);
    const size_t bmax = std::max({q4_slab_snapshot_cache_entry_bytes(*sa),
                                  q4_slab_snapshot_cache_entry_bytes(*sb),
                                  q4_slab_snapshot_cache_entry_bytes(*sc)}) * 4;
    Q4SlabSnapshotCache cache(mem_cfg(4, bmax));
    CHECK(cache.store(sa, false));
    CHECK(cache.store(sb, false));
    CHECK(cache.store(sc, false));
    CHECK(cache.memory_entries() == 3);

    auto hit = cache.find_exact(a);
    CHECK(hit && hit->tokens == a);
    CHECK(cache.find_exact(std::vector<int32_t>{1, 2, 3}) == nullptr);

    // Longest strict prefix.
    const std::vector<int32_t> ext_b = {10, 11, 12, 13, 14, 15, 16, 99};
    auto m = cache.find_longest_prefix(ext_b.data(), (int)ext_b.size(), 1);
    CHECK(m.snapshot && m.prefix_len == (int)b.size() && m.snapshot->tokens == b);

    const std::vector<int32_t> ext_a = {10, 11, 12, 13, 14, 77};
    m = cache.find_longest_prefix(ext_a.data(), (int)ext_a.size(), 1);
    CHECK(m.snapshot && m.prefix_len == (int)a.size() && m.snapshot->tokens == a);

    // Strict prefix: exact-length sequence is not a prefix match.
    m = cache.find_longest_prefix(a.data(), (int)a.size(), 1);
    CHECK(m.snapshot == nullptr && m.prefix_len == 0);

    // Min-prefix filter: A is 5 tokens, require >= 6 => reject A, find B only for ext_b? B is 7 < ext_b 8.
    m = cache.find_longest_prefix(ext_a.data(), (int)ext_a.size(), 6);
    CHECK(m.snapshot == nullptr && m.prefix_len == 0);
    m = cache.find_longest_prefix(ext_b.data(), (int)ext_b.size(), 6);
    CHECK(m.snapshot && m.prefix_len == (int)b.size());

    // Diverging prompt has no stored 3-token prefix entry (A differs at token 3).
    const std::vector<int32_t> diverge = {10, 11, 12, 99};
    m = cache.find_longest_prefix(diverge.data(), (int)diverge.size(), 1);
    CHECK(m.snapshot == nullptr && m.prefix_len == 0);

    // Invalid snapshot validation fails closed.
    auto bad = make_snap(a, 9);
    bad->token_count = 4;
    CHECK(throws_containing([&] { cache.store(bad, false); }, "token count"));
    bad = make_snap(a, 9);
    bad->has_mtp = true;
    CHECK(throws_containing([&] { cache.store(bad, false); }, "MTP"));
    bad = make_snap(a, 9);
    bad->prefill_logits.pop_back();
    CHECK(throws_containing([&] { cache.store(bad, false); }, "logits"));
    bad = make_snap(a, 9);
    bad->snap.S_state.clear();
    CHECK(throws_containing([&] { cache.store(bad, false); }, "layer count"));
}

void test_lru_and_budget() {
    const std::vector<int32_t> ta = {1, 1, 1, 1, 1};
    const std::vector<int32_t> tb = {2, 2, 2, 2, 2};
    const std::vector<int32_t> tc = {3, 3, 3, 3, 3};
    const std::vector<int32_t> td = {4, 4, 4, 4, 4};
    auto sa = make_snap(ta, 1);
    auto sb = make_snap(tb, 2);
    auto sc = make_snap(tc, 3);
    auto sd = make_snap(td, 4);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*sa);
    CHECK(q4_slab_snapshot_cache_entry_bytes(*sb) == ent);

    {
        Q4SlabSnapshotCache cache(mem_cfg(2, ent * 8));
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.find_exact(ta) != nullptr); // touch A -> B is LRU
        CHECK(cache.store(sc, false));
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.find_exact(tb) == nullptr);
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.find_exact(tc) != nullptr);
        CHECK(cache.memory_bytes() == ent * 2);
        // Prefix lookup touches the matched entry too.
        const std::vector<int32_t> ext = {1, 1, 1, 1, 1, 9};
        CHECK(cache.find_longest_prefix(ext.data(), (int)ext.size(), 1).snapshot != nullptr); // A MRU, C LRU
        CHECK(cache.store(sd, false));
        CHECK(cache.find_exact(tc) == nullptr);
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.find_exact(td) != nullptr);
    }
    {
        Q4SlabSnapshotCache cache(mem_cfg(8, ent * 2));
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        CHECK(cache.memory_bytes() == ent * 2);
        CHECK(cache.store(sc, false));
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.memory_bytes() == ent * 2);
        CHECK(cache.find_exact(ta) == nullptr); // byte budget evicted LRU A
        CHECK(cache.find_exact(tb) != nullptr);
        CHECK(cache.find_exact(tc) != nullptr);
    }
    {
        Q4SlabSnapshotCache cache(mem_cfg(4, ent - 1));
        CHECK(!cache.store(sa, false));
        CHECK(cache.memory_entries() == 0);
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(!cache.make_room_for(ent));
    }
    {
        Q4SlabSnapshotCache cache(mem_cfg(2, ent * 4));
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        CHECK(cache.make_room_for(ent));
        CHECK(cache.memory_entries() == 1); // A was LRU, evicted for incoming
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tb) != nullptr);
        CHECK(!cache.make_room_for(ent * 10));
        CHECK(cache.memory_entries() == 1); // unchanged when incoming cannot fit
    }
    {
        Q4SlabSnapshotCache cache(mem_cfg(2, ent * 8));
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        // Replacing same key does not duplicate bytes or entries.
        CHECK(cache.store(make_snap(ta, 7), false));
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.memory_bytes() == ent * 2);
    }
}

void test_disk_persistence_and_corruption() {
    TempDir td;
    const std::vector<int32_t> ta = {20, 21, 22, 23, 24};
    const std::vector<int32_t> tb = {20, 21, 22, 23, 24, 25, 26};
    const std::vector<int32_t> tc = {30, 31, 32};
    auto sa = make_snap(ta, 1);
    auto sb = make_snap(tb, 2);
    auto sc = make_snap(tc, 3);
    const std::string ka = q4_slab_snapshot_cache_key_hex(ta);
    const std::string kb = q4_slab_snapshot_cache_key_hex(tb);
    const size_t ent = std::max({q4_slab_snapshot_cache_entry_bytes(*sa),
                                 q4_slab_snapshot_cache_entry_bytes(*sb),
                                 q4_slab_snapshot_cache_entry_bytes(*sc)});

    // A leftover temp file is cleaned at open; real cache files are persisted atomically.
    {
        std::ofstream(td.path + "/leftover.q4sl.tmp.123") << "partial";
    }
    size_t file_a = 0, file_b = 0;
    {
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, ent * 4, 4, 1ULL << 20, /*sync=*/true));
        CHECK(!std::filesystem::exists(td.path + "/leftover.q4sl.tmp.123"));
        CHECK(cache.store(sa, true));
        CHECK(cache.store(sb, true));
        CHECK(cache.disk_entries() == 2);
        CHECK(cache.disk_bytes() > 0);
        CHECK(std::filesystem::exists(td.path + "/" + ka + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
        file_a = std::filesystem::file_size(td.path + "/" + ka + ".q4sl");
        file_b = std::filesystem::file_size(td.path + "/" + kb + ".q4sl");
        CHECK(file_a == slab_snapshot_cache_detail::snapshot_file_bytes(*sa));
        CHECK(file_b == slab_snapshot_cache_detail::snapshot_file_bytes(*sb));
        int q4sl_count = 0, tmp_count = 0;
        for (const auto& e : std::filesystem::directory_iterator(td.path)) {
            const std::string name = e.path().filename().string();
            if (name.size() >= 5 && name.compare(name.size() - 5, 5, ".q4sl") == 0) ++q4sl_count;
            if (name.find(".tmp.") != std::string::npos) ++tmp_count;
        }
        CHECK(q4sl_count == 2);
        CHECK(tmp_count == 0);
    }
    // Restart: catalog scans metadata; exact and longest-prefix restore from disk.
    {
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 2, ent * 4, 4, 1ULL << 20, /*sync=*/true));
        CHECK(cache.disk_entries() == 2);
        CHECK(cache.memory_entries() == 0);
        auto hit = cache.find_exact(ta);
        CHECK(hit && hit->tokens == ta && hit->prefill_logits == sa->prefill_logits);
        auto hit_b = cache.find_exact(tb);
        CHECK(hit_b && hit_b->tokens == tb);
        // Prefix lookup promotes the longest cached strict prefix from disk.
        cache.clear_memory();
        const std::vector<int32_t> prompt = {20, 21, 22, 23, 24, 25, 26, 27, 28};
        auto m = cache.find_longest_prefix(prompt.data(), (int)prompt.size(), 1);
        CHECK(m.snapshot && m.prefix_len == (int)tb.size() && m.snapshot->tokens == tb);
    }
    // Async write path: store returns before write; flush_disk makes it visible and durable.
    {
        TempDir ad;
        Q4SlabSnapshotCache cache(disk_cfg(ad.path, 4, ent * 4, 4, 1ULL << 20, /*sync=*/false));
        CHECK(cache.store(sa, true));
        cache.flush_disk();
        CHECK(cache.disk_entries() == 1);
        CHECK(std::filesystem::exists(ad.path + "/" + ka + ".q4sl"));
        Q4SlabSnapshotCache reopen(disk_cfg(ad.path, 4, ent * 4, 4, 1ULL << 20, /*sync=*/true));
        CHECK(reopen.find_exact(ta) != nullptr);
    }
    // Corrupt rank payload byte (tokens still parse, payload CRC catches it): metadata scan succeeds,
    // strict load fails closed on CRC.
    {
        TempDir cd;
        std::string path;
        {
            Q4SlabSnapshotCache cache(disk_cfg(cd.path, 4, ent * 4, 4, 1ULL << 20, true));
            CHECK(cache.store(sa, true));
            path = cd.path + "/" + ka + ".q4sl";
        }
        // Flip a prefill-logits byte: metadata scan does not read it, full load CRC rejects it.
        const std::streamoff last_off =
            (std::streamoff)(kQ4SlabSnapshotHeaderBytes + 8 + ta.size() * sizeof(int32_t) + 8 + 1);
        {
            std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(last_off);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x5A;
            fs.seekp(last_off);
            fs.write(&c, 1);
            fs.flush();
        }
        Q4SlabSnapshotCache cache(disk_cfg(cd.path, 4, ent * 4, 4, 1ULL << 20, true));
        CHECK(cache.disk_entries() == 1);
        CHECK(throws_containing([&] { cache.find_exact(ta); }, "CRC"));
    }
    // Corrupt header CRC -> startup scan fails closed.
    {
        TempDir hd;
        std::string path;
        {
            Q4SlabSnapshotCache cache(disk_cfg(hd.path, 4, ent * 4, 4, 1ULL << 20, true));
            CHECK(cache.store(sa, true));
            path = hd.path + "/" + ka + ".q4sl";
        }
        {
            std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(20);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x01;
            fs.seekp(20);
            fs.write(&c, 1);
        }
        CHECK(throws_containing([&] {
            Q4SlabSnapshotCache cache(disk_cfg(hd.path, 4, ent * 4, 4, 1ULL << 20, true));
        }, "Fail-closed"));
    }
    // Truncated file -> startup scan fails closed.
    {
        TempDir trd;
        {
            Q4SlabSnapshotCache cache(disk_cfg(trd.path, 4, ent * 4, 4, 1ULL << 20, true));
            CHECK(cache.store(sa, true));
        }
        const std::string path = trd.path + "/" + ka + ".q4sl";
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
        CHECK(throws_containing([&] {
            Q4SlabSnapshotCache cache(disk_cfg(trd.path, 4, ent * 4, 4, 1ULL << 20, true));
        }, "Fail-closed"));
    }
    // Filename key mismatch (valid file copied under another key name) -> fail closed.
    {
        TempDir md;
        {
            Q4SlabSnapshotCache cache(disk_cfg(md.path, 4, ent * 4, 4, 1ULL << 20, true));
            CHECK(cache.store(sa, true));
        }
        std::filesystem::copy_file(md.path + "/" + ka + ".q4sl", md.path + "/" + kb + ".q4sl");
        CHECK(throws_containing([&] {
            Q4SlabSnapshotCache cache(disk_cfg(md.path, 4, ent * 4, 4, 1ULL << 20, true));
        }, "mismatch"));
    }
    // Invalid .q4sl filename -> fail closed.
    {
        TempDir nd;
        std::ofstream(nd.path + "/not-a-key.q4sl") << "x";
        CHECK(throws_containing([&] {
            Q4SlabSnapshotCache cache(disk_cfg(nd.path, 4, ent * 4, 4, 1ULL << 20, true));
        }, "filename"));
    }
}

void test_disk_budget_lru() {
    TempDir td;
    const std::vector<int32_t> ta = {101, 102, 103, 104, 105};
    const std::vector<int32_t> tb = {201, 202, 203, 204, 205};
    const std::vector<int32_t> tc = {301, 302, 303, 304, 305};
    const std::vector<int32_t> td2 = {401, 402, 403, 404, 405};
    auto sa = make_snap(ta, 1);
    auto sb = make_snap(tb, 2);
    auto sc = make_snap(tc, 3);
    auto sd = make_snap(td2, 4);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*sa);
    const size_t one_file = slab_snapshot_cache_detail::snapshot_file_bytes(*sa);
    const std::string ka = q4_slab_snapshot_cache_key_hex(ta);
    const std::string kb = q4_slab_snapshot_cache_key_hex(tb);
    const std::string kc = q4_slab_snapshot_cache_key_hex(tc);
    const std::string kd = q4_slab_snapshot_cache_key_hex(td2);

    // Disk entry limit evicts the least-recently-used disk file.
    {
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 8, ent * 8, 2, 1ULL << 20, true));
        CHECK(cache.store(sa, true));
        CHECK(cache.store(sb, true));
        CHECK(cache.disk_entries() == 2);
        // Touch A via exact lookup so B becomes the LRU disk entry.
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.store(sc, true));
        CHECK(cache.disk_entries() == 2);
        CHECK(!std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + ka + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4sl"));
        // Memory hold A; evicting B from disk must not hide it in memory; clear then exact misses.
        cache.clear_memory();
        CHECK(cache.find_exact(tb) == nullptr);
    }
    // Disk byte budget: one file only fits, second store evicts first.
    {
        TempDir bd;
        Q4SlabSnapshotCache cache(disk_cfg(bd.path, 8, ent * 8, 8, one_file, true));
        CHECK(cache.store(sa, true));
        CHECK(cache.disk_entries() == 1);
        CHECK(cache.disk_bytes() == one_file);
        CHECK(cache.store(sd, true));
        CHECK(cache.disk_entries() == 1);
        CHECK(cache.disk_bytes() == one_file);
        CHECK(!std::filesystem::exists(bd.path + "/" + ka + ".q4sl"));
        CHECK(std::filesystem::exists(bd.path + "/" + kd + ".q4sl"));
    }
    // Oversize file vs disk budget is skipped without writing a partial file.
    {
        TempDir od;
        Q4SlabSnapshotCache cache(disk_cfg(od.path, 8, ent * 8, 8, one_file - 1, true));
        CHECK(cache.store(sa, true)); // memory tier still accepts it
        CHECK(cache.disk_entries() == 0);
        CHECK(cache.memory_entries() == 1);
        int files = 0;
        for (const auto& e : std::filesystem::directory_iterator(od.path)) {
            (void)e;
            ++files;
        }
        CHECK(files == 0);
    }
}

bool same_plan(const Q4SlabCacheBranchPlan& p, Q4SlabCacheBranch b, int prefix, int suffix) {
    return p.branch == b && p.prefix_tokens == prefix && p.suffix_tokens == suffix;
}

void test_planner() {
    const std::vector<int32_t> live = {10, 11, 12, 13, 14};
    const std::vector<int32_t> prompt_live = {10, 11, 12, 13, 14, 20, 21};
    const std::vector<int32_t> prompt_both = {10, 11, 12, 13, 14};
    const std::vector<int32_t> prompt_prefix = {10, 11, 12, 30, 31};
    const std::vector<int32_t> prompt_mismatch = {10, 11, 12, 13, 99, 20};
    const std::vector<int32_t> shorter = {10, 11};
    const std::vector<int32_t> cached4 = {10, 11, 12, 13};

    Q4SlabCacheBranchInput in;
    in.prompt = prompt_live.data();
    in.n_prompt = (int)prompt_live.size();
    in.min_prefix_tokens = 2;

    // Exact snapshot wins over live/prefix.
    in.exact_snapshot = true;
    in.slab_active = true;
    in.valid_tokens = (int)live.size();
    in.token_history = live.data();
    in.token_history_len = (int)live.size();
    in.cached_prefix_len = (int)shorter.size();
    in.cached_prefix_tokens = shorter.data();
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::ExactSnapshot,
                    (int)prompt_live.size(), 0));

    // Live suffix is the fastest path and wins over a cached prefix.
    in.exact_snapshot = false;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::LiveSuffix,
                    (int)live.size(), (int)prompt_live.size() - (int)live.size()));

    // Live invalid -> cached strict prefix restore.
    in.slab_active = false;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot,
                    (int)shorter.size(), (int)prompt_live.size() - (int)shorter.size()));
    in.slab_active = true;
    in.graph_poisoned = true;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot,
                    (int)shorter.size(), (int)prompt_live.size() - (int)shorter.size()));
    in.graph_poisoned = false;
    in.token_history_len = (int)live.size() - 1;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot,
                    (int)shorter.size(), (int)prompt_live.size() - (int)shorter.size()));
    in.token_history_len = (int)live.size();

    // History mismatch in generated token: live rejects, cached prefix still restores.
    in.prompt = prompt_mismatch.data();
    in.n_prompt = (int)prompt_mismatch.size();
    in.cached_prefix_len = (int)cached4.size();
    in.cached_prefix_tokens = cached4.data();
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot,
                    (int)cached4.size(), (int)prompt_mismatch.size() - (int)cached4.size()));

    // Live rejects an empty suffix; exact snapshot handles equality, otherwise baseline.
    in.prompt = prompt_both.data();
    in.n_prompt = (int)prompt_both.size();
    in.cached_prefix_len = 0;
    in.cached_prefix_tokens = nullptr;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::BaselinePrefill, 0,
                    (int)prompt_both.size()));

    // Prefix below min_prefix is ignored.
    in.prompt = prompt_prefix.data();
    in.n_prompt = (int)prompt_prefix.size();
    in.slab_active = false;
    in.cached_prefix_len = 2;
    in.cached_prefix_tokens = prompt_prefix.data();
    in.min_prefix_tokens = 3;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::BaselinePrefill, 0,
                    (int)prompt_prefix.size()));
    // Prefix token mismatch is rejected even when len is supplied.
    const std::vector<int32_t> wrong_prefix = {10, 11, 99};
    in.cached_prefix_len = 3;
    in.cached_prefix_tokens = wrong_prefix.data();
    in.min_prefix_tokens = 1;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::BaselinePrefill, 0,
                    (int)prompt_prefix.size()));
    // Matching cached prefix restores.
    in.cached_prefix_tokens = prompt_prefix.data();
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot, 3, 2));

    // Null/empty prompt fails closed to baseline.
    in.prompt = nullptr;
    in.n_prompt = 0;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::BaselinePrefill, 0, 0));
}

void test_cache_planner_integration() {
    const std::vector<int32_t> a = {40, 41, 42, 43, 44};
    const std::vector<int32_t> b = {40, 41, 42, 43, 44, 45, 46};
    const std::vector<int32_t> c = {50, 51, 52, 53, 54, 55};
    auto sa = make_snap(a, 1);
    auto sb = make_snap(b, 2);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*sb);
    Q4SlabSnapshotCache cache(mem_cfg(4, ent * 8));
    CHECK(cache.store(sa, false));
    CHECK(cache.store(sb, false));

    const std::vector<int32_t> prompt_b_ext = {40, 41, 42, 43, 44, 45, 46, 47};
    // Request B+47: exact miss, longest prefix B -> restore B + ingest suffix 1.
    auto exact = cache.find_exact(prompt_b_ext);
    CHECK(exact == nullptr);
    auto match = cache.find_longest_prefix(prompt_b_ext.data(), (int)prompt_b_ext.size(), 2);
    CHECK(match.snapshot && match.prefix_len == (int)b.size());
    Q4SlabCacheBranchInput in;
    in.prompt = prompt_b_ext.data();
    in.n_prompt = (int)prompt_b_ext.size();
    in.exact_snapshot = exact != nullptr;
    in.slab_active = false;
    in.cached_prefix_len = match.prefix_len;
    in.cached_prefix_tokens = match.snapshot->tokens.data();
    in.min_prefix_tokens = 2;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot,
                    (int)b.size(), 1));

    // Same prompt with live A history is a strict prefix: live path stays fastest even though B is cached.
    auto exact2 = cache.find_exact(prompt_b_ext);
    CHECK(exact2 == nullptr);
    in.cached_prefix_len = 2;
    in.cached_prefix_tokens = a.data();
    in.slab_active = true;
    in.graph_poisoned = false;
    in.valid_tokens = (int)a.size();
    in.token_history = a.data();
    in.token_history_len = (int)a.size();
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::LiveSuffix,
                    (int)a.size(), (int)prompt_b_ext.size() - (int)a.size()));

    // Exact prompt B: exact lookup hit -> exact restore branch.
    auto exact_b = cache.find_exact(b);
    CHECK(exact_b && exact_b->tokens == b);
    in.prompt = b.data();
    in.n_prompt = (int)b.size();
    in.slab_active = false;
    in.exact_snapshot = exact_b != nullptr;
    in.cached_prefix_len = 0;
    in.cached_prefix_tokens = nullptr;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::ExactSnapshot, (int)b.size(), 0));

    // Unrelated prompt with no cached prefix/live state falls back to full baseline prefill.
    auto exact_c = cache.find_exact(c);
    auto match_c = cache.find_longest_prefix(c.data(), (int)c.size(), 2);
    CHECK(exact_c == nullptr && match_c.snapshot == nullptr);
    in.prompt = c.data();
    in.n_prompt = (int)c.size();
    in.exact_snapshot = false;
    in.cached_prefix_len = match_c.prefix_len;
    in.cached_prefix_tokens = nullptr;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::BaselinePrefill, 0, (int)c.size()));
}

void clear_cache_env() {
    const char* names[] = {
        "XE_KV_SLAB_SNAPSHOT_CACHE", "XE_KV_SLAB_SNAPSHOT_CACHE_DIR",
        "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES", "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_MB",
        "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES", "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB",
        "XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST", "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC",
    };
    for (const char* n : names) ::unsetenv(n);
}

void test_env_parse() {
    clear_cache_env();
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(!e.cache.enabled);
        CHECK(!e.capture_post);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "0", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(!e.cache.enabled);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DIR", "/tmp/opencode/cache-test", 1);
    CHECK(throws_containing([] { q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE=1"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.enabled);
        CHECK(e.cache.max_entries == 4);
        CHECK(e.cache.max_bytes == (6144ULL << 20));
        CHECK(e.cache.dir.empty());
        CHECK(e.cache.disk_max_entries == 8);
        CHECK(e.cache.disk_max_bytes == (16384ULL << 20));
        CHECK(e.cache.async_disk_write);
        CHECK(!e.capture_post);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.capture_post);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC", "1", 1);
    // Disk-sync knob without a cache dir fails closed.
    CHECK(throws_containing([] { q4_slab_snapshot_cache_env_from_env(); }, "requires XE_KV_SLAB_SNAPSHOT_CACHE_DIR"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DIR", "/tmp/opencode/cache-test", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES", "3", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_MB", "512", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES", "6", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB", "2048", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.enabled);
        CHECK(e.cache.max_entries == 3);
        CHECK(e.cache.max_bytes == (512ULL << 20));
        CHECK(e.cache.dir == "/tmp/opencode/cache-test");
        CHECK(e.cache.disk_max_entries == 6);
        CHECK(e.cache.disk_max_bytes == (2048ULL << 20));
        CHECK(!e.cache.async_disk_write);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DIR", "relative/path", 1);
    CHECK(throws_containing([] { q4_slab_snapshot_cache_env_from_env(); }, "absolute path"));
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DIR", "/tmp/opencode/cache-test", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES", "0", 1);
    CHECK(throws_containing([] { q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES", "abc", 1);
    CHECK(throws_containing([] { q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    clear_cache_env();
    CHECK(throws_containing([] {
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "true", 1);
        (void)q4_slab_snapshot_cache_env_from_env();
    }, "must be 0 or 1"));
    clear_cache_env();
    // Disk knobs require a cache dir when the cache is on.
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES", "2", 1);
    CHECK(throws_containing([] { q4_slab_snapshot_cache_env_from_env(); }, "requires XE_KV_SLAB_SNAPSHOT_CACHE_DIR"));
    clear_cache_env();
}
} // namespace

int main() {
    test_keys_and_matching();
    test_lru_and_budget();
    test_disk_persistence_and_corruption();
    test_disk_budget_lru();
    test_planner();
    test_cache_planner_integration();
    test_env_parse();
    std::printf("test_qwen4_slab_snapshot_cache_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
