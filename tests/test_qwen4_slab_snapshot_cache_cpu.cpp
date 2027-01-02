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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

// Snapshot with multi-block Q4CowBuf buffers sized so tokens/1024 full blocks exist for COW dedup tests.
std::shared_ptr<Q4SlabSnapshot> make_cow_snap(const std::vector<int32_t>& tokens, uint8_t seed,
                                              Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched,
                                              int prefill_split = 0) {
    auto s = make_snap(tokens, seed);
    s->origin = origin;
    s->prefill_split = prefill_split;
    s->pinned_base = false;
    auto make_buf = [&](size_t row_bytes) {
        std::vector<uint8_t> data(tokens.size() * row_bytes);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<uint8_t>(seed + (i * 7u) + (i >> 5));
        }
        Q4CowBuf cb;
        cb.assign_flat(data.data(), data.size(), row_bytes * Q4CowBuf::kBlockTokens);
        return cb;
    };
    s->snap.k_cache.assign(1, make_buf(4));
    s->snap.v_cache.assign(1, make_buf(8));
    s->snap.k_scale.assign(1, make_buf(2));
    s->snap.v_scale.assign(1, make_buf(2));
    s->snap.idx_k_pool.assign(1, make_buf(1));
    return s;
}

size_t cow_bytes(const Q4SlabSnapshot& s) {
    return s.snap.bytes() - s.snap.non_cow_bytes();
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

std::vector<uint8_t> read_header(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> hdr(kQ4SlabSnapshotHeaderBytes);
    in.read(reinterpret_cast<char*>(hdr.data()), (std::streamsize)hdr.size());
    if (!in) throw std::runtime_error("read_header failed");
    return hdr;
}

void rewrite_header_crc(const std::string& path, std::vector<uint8_t>& hdr) {
    hdr[76] = hdr[77] = hdr[78] = hdr[79] = 0;
    uint32_t crc = xe_crc32c(hdr.data(), hdr.size(), 0);
    hdr[76] = (uint8_t)crc;
    hdr[77] = (uint8_t)(crc >> 8);
    hdr[78] = (uint8_t)(crc >> 16);
    hdr[79] = (uint8_t)(crc >> 24);
    std::fstream out(path, std::ios::in | std::ios::out | std::ios::binary);
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize)hdr.size());
    out.flush();
    if (!out) throw std::runtime_error("rewrite_header_crc failed");
}

void test_metadata_and_origin_keys() {
    TempDir td;
    // Origin-aware key: origin 0 remains the legacy SHA-256(le64(len)||tokens), origin 1 is domain-separated.
    const std::vector<int32_t> tok = {1, 2, 3, 4, 5, 6, 7};
    const std::string legacy_key = q4_slab_snapshot_cache_key_hex(tok);
    CHECK(q4_slab_snapshot_cache_key_hex_for_origin(tok, Q4SlabSnapshotOrigin::PrefillBatched) == legacy_key);
    const std::string serial_key = q4_slab_snapshot_cache_key_hex_for_origin(tok, Q4SlabSnapshotOrigin::SlabSerial);
    CHECK(serial_key.size() == 64);
    CHECK(serial_key != legacy_key);
    CHECK(throws_containing([&] {
        (void)q4_slab_snapshot_cache_key_for_origin(tok.data(), (int)tok.size(),
                                                   static_cast<Q4SlabSnapshotOrigin>(2));
    }, "origin"));

    // Legacy header bytes are zero: save origin 0 / split 0 and inspect bytes 80,81,84..87.
    const std::string legacy_path = td.path + "/legacy.q4sl";
    auto base = make_snap(tok, 1);
    save_q4_slab_snapshot(legacy_path, *base);
    auto hdr = read_header(legacy_path);
    CHECK(hdr[80] == 0 && hdr[81] == 0 && hdr[84] == 0 && hdr[85] == 0 && hdr[86] == 0 && hdr[87] == 0);
    auto loaded = load_q4_slab_snapshot(legacy_path);
    CHECK(loaded.origin == Q4SlabSnapshotOrigin::PrefillBatched);
    CHECK(loaded.prefill_split == 0 && !loaded.pinned_base);

    // Roundtrip origin 1 + origin 0 split metadata.
    const std::vector<int32_t> tok128(128, 9);
    auto split_snap = make_snap(tok128, 2);
    split_snap->origin = Q4SlabSnapshotOrigin::PrefillBatched;
    split_snap->prefill_split = 64;
    const std::string split_path = td.path + "/split.q4sl";
    save_q4_slab_snapshot(split_path, *split_snap);
    auto split_loaded = load_q4_slab_snapshot(split_path);
    CHECK(split_loaded.origin == Q4SlabSnapshotOrigin::PrefillBatched && split_loaded.prefill_split == 64);
    CHECK(!split_loaded.pinned_base);
    auto serial_snap = make_snap(tok, 3);
    serial_snap->origin = Q4SlabSnapshotOrigin::SlabSerial;
    const std::string serial_path = td.path + "/serial.q4sl";
    save_q4_slab_snapshot(serial_path, *serial_snap);
    auto serial_loaded = load_q4_slab_snapshot(serial_path);
    CHECK(serial_loaded.origin == Q4SlabSnapshotOrigin::SlabSerial && serial_loaded.prefill_split == 0);
    // Pinned system-base metadata roundtrip (base snapshot has tokens.size() == prefill_split).
    const std::vector<int32_t> tok64(64, 11);
    auto pinned_snap = make_snap(tok64, 4);
    pinned_snap->origin = Q4SlabSnapshotOrigin::PrefillBatched;
    pinned_snap->prefill_split = 64;
    pinned_snap->pinned_base = true;
    const std::string pinned_path = td.path + "/pinned.q4sl";
    save_q4_slab_snapshot(pinned_path, *pinned_snap);
    auto pinned_loaded = load_q4_slab_snapshot(pinned_path);
    CHECK(pinned_loaded.pinned_base && pinned_loaded.prefill_split == 64 &&
          pinned_loaded.origin == Q4SlabSnapshotOrigin::PrefillBatched);

    // Strict metadata validation on save / cache validate / load.
    auto bad = make_snap(tok, 5);
    bad->origin = static_cast<Q4SlabSnapshotOrigin>(2);
    CHECK(throws_containing([&] { save_q4_slab_snapshot(td.path + "/bad1.q4sl", *bad); }, "origin"));
    auto bad2 = make_snap(tok128, 5);
    bad2->prefill_split = 63;
    CHECK(throws_containing([&] { save_q4_slab_snapshot(td.path + "/bad2.q4sl", *bad2); }, "metadata"));
    auto bad3 = make_snap(tok64, 5);
    bad3->prefill_split = 64; // unpinned split must be < token_count
    CHECK(throws_containing([&] { save_q4_slab_snapshot(td.path + "/bad3.q4sl", *bad3); }, "metadata"));
    auto bad4 = make_snap(tok64, 5);
    bad4->prefill_split = 64;
    bad4->pinned_base = true;
    bad4->origin = Q4SlabSnapshotOrigin::SlabSerial;
    CHECK(throws_containing([&] { save_q4_slab_snapshot(td.path + "/bad4.q4sl", *bad4); }, "metadata"));
    auto bad5 = make_snap(tok, 5);
    bad5->prefill_split = 64; // > token_count
    CHECK(throws_containing([&] { save_q4_slab_snapshot(td.path + "/bad5.q4sl", *bad5); }, "metadata"));
    auto bad6 = make_snap(tok128, 5);
    bad6->prefill_split = 128; // unpinned split == token_count
    CHECK(throws_containing([&] { save_q4_slab_snapshot(td.path + "/bad6.q4sl", *bad6); }, "metadata"));
    auto bad8 = make_snap(tok128, 5);
    bad8->prefill_split = 64;
    bad8->pinned_base = true; // pinned requires split == token_count
    CHECK(throws_containing([&] { save_q4_slab_snapshot(td.path + "/bad8.q4sl", *bad8); }, "metadata"));
    CHECK(throws_containing([&] {
        Q4SlabSnapshotCache cache(mem_cfg(2, 1ULL << 20));
        cache.store(bad2, false);
    }, "metadata"));
    // Malformed header metadata with recomputed header CRC is rejected on load.
    const std::string malformed = td.path + "/malformed.q4sl";
    save_q4_slab_snapshot(malformed, *base);
    hdr = read_header(malformed);
    hdr[80] = 2;
    rewrite_header_crc(malformed, hdr);
    CHECK(throws_containing([&] { (void)load_q4_slab_snapshot(malformed); }, "metadata"));
    save_q4_slab_snapshot(malformed, *base);
    hdr = read_header(malformed);
    hdr[84] = 63; // unaligned split
    rewrite_header_crc(malformed, hdr);
    CHECK(throws_containing([&] { (void)load_q4_slab_snapshot(malformed); }, "metadata"));
    save_q4_slab_snapshot(malformed, *base);
    hdr = read_header(malformed);
    hdr[81] = 2; // unknown metadata flags
    rewrite_header_crc(malformed, hdr);
    CHECK(throws_containing([&] { (void)load_q4_slab_snapshot(malformed); }, "metadata flags"));
}

void test_origin_entries_ram_and_disk() {
    TempDir td;
    const std::vector<int32_t> a = {50, 51, 52, 53, 54, 55};
    auto s0 = make_snap(a, 0); // seed 0 has distinct logits
    auto s1 = make_snap(a, 1);
    s1->origin = Q4SlabSnapshotOrigin::SlabSerial;
    const std::string k0 = q4_slab_snapshot_cache_key_hex_for_origin(a, Q4SlabSnapshotOrigin::PrefillBatched);
    const std::string k1 = q4_slab_snapshot_cache_key_hex_for_origin(a, Q4SlabSnapshotOrigin::SlabSerial);
    CHECK(k0 != k1);

    // RAM: same tokens in both origins coexist; exact and prefix lookups prefer origin 0.
    {
        const size_t bmax = q4_slab_snapshot_cache_entry_bytes(*s0) * 4;
        Q4SlabSnapshotCache cache(mem_cfg(4, bmax));
        CHECK(cache.store(s0, false));
        CHECK(cache.store(s1, false));
        CHECK(cache.memory_entries() == 2);
        auto hit = cache.find_exact(a);
        CHECK(hit && hit->origin == Q4SlabSnapshotOrigin::PrefillBatched &&
              hit->prefill_logits == s0->prefill_logits);
        const std::vector<int32_t> ext = {50, 51, 52, 53, 54, 55, 99};
        auto m = cache.find_longest_prefix(ext.data(), (int)ext.size(), 2);
        CHECK(m.snapshot && m.origin == Q4SlabSnapshotOrigin::PrefillBatched &&
              m.snapshot->origin == Q4SlabSnapshotOrigin::PrefillBatched && m.prefix_len == (int)a.size());
        // Remove origin 0 from RAM; origin 1 remains reachable and is now the preferred hit.
        Q4SlabSnapshotCache cache2(mem_cfg(4, bmax));
        CHECK(cache2.store(std::make_shared<Q4SlabSnapshot>(*s1), false));
        auto hit1 = cache2.find_exact(a);
        CHECK(hit1 && hit1->origin == Q4SlabSnapshotOrigin::SlabSerial);
        auto m1 = cache2.find_longest_prefix(ext.data(), (int)ext.size(), 2);
        CHECK(m1.snapshot && m1.origin == Q4SlabSnapshotOrigin::SlabSerial);
    }
    // Disk: both origin files coexist with distinct legacy / domain-separated filenames.
    {
        const size_t ent = q4_slab_snapshot_cache_entry_bytes(*s0);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, ent * 4, 4, 1ULL << 20, true));
        CHECK(cache.store(s0, true));
        CHECK(cache.store(s1, true));
        CHECK(cache.disk_entries() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + k0 + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sl"));
    }
    {
        const size_t ent = q4_slab_snapshot_cache_entry_bytes(*s0);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, ent * 4, 4, 1ULL << 20, true));
        CHECK(cache.disk_entries() == 2);
        auto hit = cache.find_exact(a);
        CHECK(hit && hit->origin == Q4SlabSnapshotOrigin::PrefillBatched &&
              hit->prefill_logits == s0->prefill_logits);
        cache.clear_memory();
        const std::vector<int32_t> ext = {50, 51, 52, 53, 54, 55, 77};
        auto m = cache.find_longest_prefix(ext.data(), (int)ext.size(), 2);
        CHECK(m.snapshot && m.origin == Q4SlabSnapshotOrigin::PrefillBatched);
        cache.clear_memory();
        // Exact lookup still prefers origin 0 from disk over a resident origin-1 entry.
        auto hit1 = cache.find_exact(a); // disk load promotion (origin 0 preferred)
        CHECK(hit1 && hit1->origin == Q4SlabSnapshotOrigin::PrefillBatched);
    }
    // Disk scan rejects a header origin whose key domain does not match the filename.
    {
        TempDir bad;
        auto sb = make_snap(a, 1);
        sb->origin = Q4SlabSnapshotOrigin::SlabSerial;
        const std::string bk = q4_slab_snapshot_cache_key_hex_for_origin(a, Q4SlabSnapshotOrigin::SlabSerial);
        save_q4_slab_snapshot(bad.path + "/" + k0 + ".q4sl", *sb); // origin 1 under legacy filename
        CHECK(throws_containing([&] {
            Q4SlabSnapshotCache cache(disk_cfg(bad.path, 4, 1ULL << 20, 4, 1ULL << 20, true));
        }, "key mismatch"));
        TempDir bad2;
        auto s0b = make_snap(a, 0);
        save_q4_slab_snapshot(bad2.path + "/" + bk + ".q4sl", *s0b); // origin 0 under origin-1 filename
        CHECK(throws_containing([&] {
            Q4SlabSnapshotCache cache(disk_cfg(bad2.path, 4, 1ULL << 20, 4, 1ULL << 20, true));
        }, "key mismatch"));
    }
    // A valid leftover file saved without cache catalog is picked up by startup scan.
    {
        TempDir leftover;
        auto sl = make_snap(a, 0);
        save_q4_slab_snapshot(leftover.path + "/" + k0 + ".q4sl", *sl);
        Q4SlabSnapshotCache cache(disk_cfg(leftover.path, 4, 1ULL << 20, 4, 1ULL << 20, true));
        CHECK(cache.disk_entries() == 1);
        auto hit = cache.find_exact(a);
        CHECK(hit && hit->origin == Q4SlabSnapshotOrigin::PrefillBatched);
    }
}

void test_cow_dedup_and_accounting() {
    std::vector<int32_t> ta(2050);
    for (int i = 0; i < (int)ta.size(); ++i) ta[(size_t)i] = 1000 + i;
    std::vector<int32_t> tb = ta;
    tb.insert(tb.end(), 150, 7); // 2200 tokens; shares the first 2050 tokens (2 full blocks)
    auto sa = make_cow_snap(ta, 11);
    auto sb = make_cow_snap(tb, 11);
    CHECK(cow_bytes(*sa) > 0 && cow_bytes(*sb) > sa->snap.bytes());
    const int shared_blks = (int)ta.size() / Q4CowBuf::kBlockTokens;
    CHECK(shared_blks == 2);
    const size_t shared_bytes_per_layer =
        (size_t)shared_blks * (sa->snap.k_cache[0].block_bytes + sa->snap.v_cache[0].block_bytes +
                               sa->snap.k_scale[0].block_bytes + sa->snap.v_scale[0].block_bytes +
                               sa->snap.idx_k_pool[0].block_bytes);

    // Budget fits A plus B only when shared blocks are counted once.
    const size_t non_cow_a = q4_slab_snapshot_cache_non_cow_bytes(*sa);
    const size_t non_cow_b = q4_slab_snapshot_cache_non_cow_bytes(*sb);
    const size_t expected_ab = non_cow_a + non_cow_b + cow_bytes(*sa) + cow_bytes(*sb) - shared_bytes_per_layer;
    const size_t ent_a = q4_slab_snapshot_cache_entry_bytes(*sa);
    const size_t ent_b = q4_slab_snapshot_cache_entry_bytes(*sb);
    CHECK(expected_ab < ent_a + ent_b);
    {
        Q4SlabSnapshotCache cache(mem_cfg(4, expected_ab));
        CHECK(cache.store(sa, false));
        CHECK(cache.memory_bytes() == ent_a);
        CHECK(cache.store(sb, false));
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.memory_bytes() == expected_ab);
        // Pointers: common full blocks are identical; partial tail blocks stay independent.
        const auto cmp_vec = [&](const std::vector<Q4CowBuf>& va, const std::vector<Q4CowBuf>& vb) {
            CHECK(va.size() == 1 && vb.size() == 1);
            for (int b = 0; b < shared_blks; ++b) {
                CHECK(va[0].blocks[(size_t)b].get() == vb[0].blocks[(size_t)b].get());
            }
            CHECK(va[0].blocks.back().get() != vb[0].blocks.back().get());
        };
        cmp_vec(sa->snap.k_cache, sb->snap.k_cache);
        cmp_vec(sa->snap.v_cache, sb->snap.v_cache);
        cmp_vec(sa->snap.k_scale, sb->snap.k_scale);
        cmp_vec(sa->snap.v_scale, sb->snap.v_scale);
        cmp_vec(sa->snap.idx_k_pool, sb->snap.idx_k_pool);
        // Partial tail sizes were not rewritten.
        CHECK(sb->snap.k_cache[0].blocks.back()->size() == (size_t)(tb.size() - 2048) * 4);
        // Clear memory releases all accounted bytes and block references.
        cache.clear_memory();
        CHECK(cache.memory_entries() == 0 && cache.memory_bytes() == 0);
        // Can store again after clear.
        CHECK(cache.store(sa, false));
        CHECK(cache.memory_bytes() == ent_a);
    }
    // Incompatible origin / prefill_split must not share COW blocks.
    {
        std::vector<int32_t> long_tokens(2200);
        for (int i = 0; i < (int)long_tokens.size(); ++i) long_tokens[(size_t)i] = 3000 + i;
        auto s0 = make_cow_snap(long_tokens, 21, Q4SlabSnapshotOrigin::PrefillBatched, 0);
        auto s1 = make_cow_snap(long_tokens, 21, Q4SlabSnapshotOrigin::SlabSerial, 0);
        Q4SlabSnapshotCache cache(mem_cfg(4, expected_ab * 4));
        CHECK(cache.store(s0, false));
        CHECK(cache.store(s1, false));
        CHECK(s0->snap.k_cache[0].blocks[0].get() != s1->snap.k_cache[0].blocks[0].get());
        CHECK(cache.memory_bytes() ==
              q4_slab_snapshot_cache_entry_bytes(*s0) + q4_slab_snapshot_cache_entry_bytes(*s1));

        std::vector<int32_t> p2200(2200);
        for (int i = 0; i < (int)p2200.size(); ++i) p2200[(size_t)i] = 4000 + i;
        std::vector<int32_t> p2400 = p2200;
        p2400.insert(p2400.end(), 200, 5);
        auto split_a = make_cow_snap(p2200, 22, Q4SlabSnapshotOrigin::PrefillBatched, 64);
        auto split_b = make_cow_snap(p2400, 22, Q4SlabSnapshotOrigin::PrefillBatched, 128);
        Q4SlabSnapshotCache cache_split(mem_cfg(4, expected_ab * 4));
        CHECK(cache_split.store(split_a, false));
        CHECK(cache_split.store(split_b, false));
        CHECK(split_a->snap.k_cache[0].blocks[0].get() != split_b->snap.k_cache[0].blocks[0].get());
        CHECK(cache_split.memory_bytes() ==
              q4_slab_snapshot_cache_entry_bytes(*split_a) + q4_slab_snapshot_cache_entry_bytes(*split_b));
    }
    // Eviction frees only blocks whose last owner is gone; remaining entry stays valid and accounted.
    {
        std::vector<int32_t> tc = {8, 8, 8, 8, 8};
        auto sc = make_snap(tc, 33);
        Q4SlabSnapshotCache cache(mem_cfg(2, 1ULL << 24));
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        const Q4PageBytes* shared_addr = sb->snap.k_cache[0].blocks[0].get();
        std::weak_ptr<const Q4PageBytes> weak_shared = sb->snap.k_cache[0].blocks[0];
        std::weak_ptr<const Q4PageBytes> weak_a_tail = sa->snap.k_cache[0].blocks.back();
        CHECK(shared_addr == sa->snap.k_cache[0].blocks[0].get());
        const size_t expected_ab_here = cache.memory_bytes();
        CHECK(expected_ab_here == expected_ab);
        // Drop local owners so only the cache holds the snapshots' blocks.
        const int sa_tokens = (int)sa->tokens.size();
        const int sb_tokens = (int)sb->tokens.size();
        const int sc_tokens = (int)sc->tokens.size();
        sa.reset();
        sb.reset();
        // Touch B so A is LRU, then store C (entry limit 2 -> evicts A).
        CHECK(cache.find_exact(tb) != nullptr);
        CHECK(cache.store(sc, false));
        CHECK(cache.memory_entries() == 2);
        CHECK(weak_a_tail.expired());     // A-only partial tail block freed
        CHECK(!weak_shared.expired());    // shared full block still owned by B
        auto hit_b = cache.find_exact(tb);
        CHECK(hit_b && (int)hit_b->tokens.size() == sb_tokens);
        CHECK(hit_b && hit_b->snap.k_cache[0].blocks[0]->size() ==
              (size_t)Q4CowBuf::kBlockTokens * 4);
        CHECK(hit_b && hit_b->snap.k_cache[0].blocks[0].get() == shared_addr);
        // B remaining accounted at its full entry size (all its blocks still unique globally), plus C.
        auto expected_b = q4_slab_snapshot_cache_non_cow_bytes(*hit_b) + cow_bytes(*hit_b);
        auto hit_c = cache.find_exact(tc);
        CHECK(hit_c && (int)hit_c->tokens.size() == sc_tokens);
        auto expected_c = q4_slab_snapshot_cache_non_cow_bytes(*hit_c) + cow_bytes(*hit_c);
        CHECK(cache.memory_bytes() == expected_b + expected_c);
        CHECK(sa_tokens == 2050);
        hit_b.reset();
        hit_c.reset();
        cache.clear_memory();
        CHECK(cache.memory_bytes() == 0);
        CHECK(weak_shared.expired());
    }
    // Disk roundtrip of shared-origin entries; disk reload dedups against the resident entry.
    {
        TempDir td;
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, expected_ab * 2, 4, 1ULL << 20, true));
        CHECK(cache.store(make_cow_snap(ta, 41), true));
        CHECK(cache.store(make_cow_snap(tb, 41), true));
        CHECK(cache.disk_entries() == 2);
        cache.clear_memory();
        Q4SlabSnapshotCache reopen(disk_cfg(td.path, 4, expected_ab * 2, 4, 1ULL << 20, true));
        auto ha = reopen.find_exact(ta);
        CHECK(ha && ha->tokens == ta);
        auto hb = reopen.find_exact(tb);
        CHECK(hb && hb->tokens == tb);
        // Loading B promoted and deduped it against resident A.
        CHECK(ha->snap.k_cache[0].blocks[0].get() == hb->snap.k_cache[0].blocks[0].get());
        CHECK(ha->snap.idx_k_pool[0].blocks[0].get() == hb->snap.idx_k_pool[0].blocks[0].get());
        CHECK(reopen.memory_bytes() == expected_ab);
    }
}

void test_durability_fail_closed() {
    const std::vector<int32_t> t = {70, 71, 72};
    auto s = make_snap(t, 1);
    const std::string key = q4_slab_snapshot_cache_key_hex(t);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*s);

    // Async worker failure: save fails (target path is a directory), catalog stays empty, no tmp files.
    {
        TempDir td;
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, ent * 4, 4, 1ULL << 20, /*sync=*/false));
        const std::string target_dir = td.path + "/" + key + ".q4sl";
        CHECK(::mkdir(target_dir.c_str(), 0755) == 0);
        CHECK(cache.store(s, true)); // scheduled in background
        cache.flush_disk();
        CHECK(cache.disk_entries() == 0);
        CHECK(cache.disk_bytes() == 0);
        int tmp_count = 0;
        for (const auto& e : std::filesystem::directory_iterator(td.path)) {
            const std::string name = e.path().filename().string();
            if (name.find(".tmp.") != std::string::npos) ++tmp_count;
        }
        CHECK(tmp_count == 0);
        CHECK(std::filesystem::is_directory(target_dir));
    }
    // Sync write failure throws fail-closed and does not register catalog state.
    {
        TempDir td;
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, ent * 4, 4, 1ULL << 20, /*sync=*/true));
        const std::string target_dir = td.path + "/" + key + ".q4sl";
        CHECK(::mkdir(target_dir.c_str(), 0755) == 0);
        CHECK(throws_containing([&] { cache.store(s, true); }, "Fail-closed"));
        CHECK(cache.disk_entries() == 0);
        CHECK(cache.disk_bytes() == 0);
        int files = 0;
        for (const auto& e : std::filesystem::directory_iterator(td.path)) {
            if (e.is_regular_file()) ++files;
        }
        CHECK(files == 0);
    }
    // Invalid snapshot metadata fails before any temp file is created.
    {
        TempDir td;
        auto bad = make_snap(t, 2);
        bad->prefill_split = 64;
        const std::string path = td.path + "/bad.q4sl";
        CHECK(throws_containing([&] { save_q4_slab_snapshot(path, *bad); }, "metadata"));
        CHECK(!std::filesystem::exists(path));
        int files = 0;
        for (const auto& e : std::filesystem::directory_iterator(td.path)) {
            (void)e;
            ++files;
        }
        CHECK(files == 0);
    }
    // Saving to a path whose parent is not a directory fails without leaving temp files in the other dir.
    {
        TempDir td;
        const std::string not_dir = td.path + "/file";
        std::ofstream(not_dir) << "x";
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot(not_dir + "/snap.q4sl", *s);
        }, "Fail-closed"));
    }
}

void test_pinned_cache_ram_disk() {
    const std::vector<int32_t> ta(64, 1);
    const std::vector<int32_t> tb(128, 2);
    const std::vector<int32_t> tc(192, 3);
    const std::vector<int32_t> tn = {4, 5, 6};
    const std::vector<int32_t> tm = {7, 8, 9};
    auto pinned = [](const std::vector<int32_t>& toks, uint8_t seed) {
        auto s = make_snap(toks, seed);
        s->origin = Q4SlabSnapshotOrigin::PrefillBatched;
        s->prefill_split = (int)toks.size();
        s->pinned_base = true;
        return s;
    };
    // Pin cap replacement: a new pinned base unpins the oldest pinned entry (kept resident).
    {
        auto cfg = mem_cfg(2, 1ULL << 24);
        cfg.system_map = 1;
        cfg.max_m1_suffix = 1536;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(pinned(ta, 1), false));
        CHECK(cache.pinned_entries() == 1);
        CHECK(cache.system_map_stores() == 1);
        CHECK(cache.store(pinned(tb, 2), false));
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.pinned_entries() == 1); // A unpinned, B pinned
        CHECK(cache.system_map_stores() == 2);
        auto sn = make_snap(tn, 3);
        CHECK(cache.store(sn, false)); // evicts unpinned A, keeps pinned B
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tb) != nullptr);
        CHECK(cache.find_exact(tn) != nullptr);
        CHECK(cache.pinned_entries() == 1);
        // System-map hit counter increments when a pinned base lookup matches.
        const uint64_t hits_before = cache.system_map_hits();
        CHECK(cache.find_exact(tb) != nullptr);
        CHECK(cache.system_map_hits() == hits_before + 1);
        // clear_memory resets pinned/accounting state.
        cache.clear_memory();
        CHECK(cache.memory_entries() == 0 && cache.memory_bytes() == 0 && cache.pinned_entries() == 0);
        CHECK(cache.store(pinned(ta, 1), false));
        CHECK(cache.pinned_entries() == 1);
    }
    // Eviction prefers unpinned victims even if pinned entries are older; all-pinned evicts oldest pinned.
    {
        auto cfg = mem_cfg(3, 1ULL << 24);
        cfg.system_map = 1;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(pinned(ta, 1), false)); // pinned
        CHECK(cache.store(pinned(tb, 2), false)); // unpins A, pins B
        CHECK(cache.store(make_snap(tn, 3), false)); // unpinned N
        CHECK(cache.store(make_snap(tm, 4), false)); // evicts unpinned A (oldest unpinned)
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tb) != nullptr); // pinned retained
        CHECK(cache.find_exact(tn) != nullptr);
        CHECK(cache.find_exact(tm) != nullptr);
        CHECK(cache.pinned_entries() == 1);
    }
    {
        auto cfg = mem_cfg(2, 1ULL << 24);
        cfg.system_map = 2;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(pinned(ta, 1), false)); // pinned oldest
        CHECK(cache.store(pinned(tb, 2), false)); // pinned newer
        CHECK(cache.pinned_entries() == 2);
        CHECK(cache.store(pinned(tc, 3), false)); // all pinned: evicts oldest pinned A, pins C
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.pinned_entries() == 2);
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tb) != nullptr);
        CHECK(cache.find_exact(tc) != nullptr);
    }
    // make_room_for protects pinned entries until only pinned entries remain.
    {
        auto sp = pinned(ta, 1);
        auto sn = make_snap(tn, 2);
        const size_t ent_p = q4_slab_snapshot_cache_entry_bytes(*sp);
        const size_t ent_n = q4_slab_snapshot_cache_entry_bytes(*sn);
        const size_t max_bytes = ent_p + ent_n + std::max(ent_p, ent_n);
        const size_t incoming = max_bytes - ent_p;
        auto cfg = mem_cfg(4, max_bytes);
        cfg.system_map = 1;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sp, false));
        CHECK(cache.store(sn, false));
        CHECK(cache.memory_bytes() == ent_p + ent_n);
        CHECK(cache.make_room_for(incoming)); // evicts unpinned N only; pinned A stays
        CHECK(cache.memory_bytes() == ent_p);
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.find_exact(tn) == nullptr);
        CHECK(cache.pinned_entries() == 1);
    }
    // system_map=0 accepts valid pinned metadata but does not pin or count hits/stores.
    {
        auto cfg = mem_cfg(2, 1ULL << 24);
        cfg.system_map = 0;
        cfg.max_m1_suffix = 0;
        Q4SlabSnapshotCache cache(cfg);
        auto sp = pinned(ta, 1);
        CHECK(cache.store(sp, false));
        CHECK(cache.pinned_entries() == 0);
        CHECK(cache.system_map_stores() == 0);
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.system_map_hits() == 0);
    }
    // Disk pinned protection: unpinned victims preferred; pin cap enforced; startup applies limit.
    {
        TempDir td;
        const std::string ka = q4_slab_snapshot_cache_key_hex_for_origin(
            ta, Q4SlabSnapshotOrigin::PrefillBatched);
        const std::string kb = q4_slab_snapshot_cache_key_hex_for_origin(
            tb, Q4SlabSnapshotOrigin::PrefillBatched);
        const std::string kc = q4_slab_snapshot_cache_key_hex_for_origin(
            tc, Q4SlabSnapshotOrigin::PrefillBatched);
        const std::string kn = q4_slab_snapshot_cache_key_hex_for_origin(
            tn, Q4SlabSnapshotOrigin::PrefillBatched);
        const std::string km = q4_slab_snapshot_cache_key_hex_for_origin(
            tm, Q4SlabSnapshotOrigin::PrefillBatched);
        auto cfg = disk_cfg(td.path, 8, 1ULL << 24, 3, 1ULL << 24, true);
        cfg.system_map = 2;
        cfg.max_m1_suffix = 1536;
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(pinned(ta, 1), true));
            CHECK(cache.store(pinned(tb, 2), true));
            CHECK(cache.disk_pinned_entries() == 2);
            CHECK(cache.store(make_snap(tn, 3), true)); // 3 entries: A/B pinned, N unpinned
            CHECK(cache.disk_entries() == 3);
            CHECK(cache.store(make_snap(tm, 4), true)); // evicts unpinned N, keeps pinned A/B
            CHECK(cache.disk_entries() == 3);
            CHECK(std::filesystem::exists(td.path + "/" + ka + ".q4sl"));
            CHECK(std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
            CHECK(!std::filesystem::exists(td.path + "/" + kn + ".q4sl"));
            CHECK(std::filesystem::exists(td.path + "/" + km + ".q4sl"));
            CHECK(cache.disk_pinned_entries() == 2);
            // Pinned marker is serialized in header byte 81 bit0.
            auto hdr_p = read_header(td.path + "/" + ka + ".q4sl");
            auto hdr_u = read_header(td.path + "/" + km + ".q4sl");
            CHECK((hdr_p[81] & 1u) != 0u);
            CHECK((hdr_u[81] & 1u) == 0u);
            // Add a third pinned base C: oldest pinned A is unpinned in the disk catalog.
            CHECK(cache.store(pinned(tc, 5), true));
            CHECK(cache.disk_pinned_entries() == 2);
            CHECK(cache.disk_entries() == 3);
        }
        {
            // Reopen with pin limit 1: only the newest pinned survives as pinned.
            auto cfg2 = cfg;
            cfg2.system_map = 1;
            Q4SlabSnapshotCache cache(cfg2);
            CHECK(cache.disk_entries() == 3);
            CHECK(cache.disk_pinned_entries() == 1);
            // Reopen with map disabled: all loaded entries are unpinned.
            auto cfg0 = cfg;
            cfg0.system_map = 0;
            cfg0.max_m1_suffix = 0;
            Q4SlabSnapshotCache cache0(cfg0);
            CHECK(cache0.disk_entries() == 3);
            CHECK(cache0.disk_pinned_entries() == 0);
            // Memory promotion of a pinned disk entry re-pins it in RAM.
            CHECK(cache0.find_exact(tc) != nullptr);
            CHECK(cache0.pinned_entries() == 0);
        }
        {
            // Reopen with map enabled: loading a pinned system base into RAM pins it.
            auto cfg1 = cfg;
            cfg1.system_map = 2;
            Q4SlabSnapshotCache cache(cfg1);
            CHECK(cache.disk_pinned_entries() == 2);
            CHECK(cache.find_exact(tc) != nullptr);
            CHECK(cache.pinned_entries() == 1);
            cache.clear_memory();
            CHECK(cache.pinned_entries() == 0);
            CHECK(cache.disk_pinned_entries() == 2); // memory clear does not drop disk pins
        }
    }
    // Disk eviction with all entries pinned removes the oldest pinned entry as a last resort.
    {
        TempDir td;
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 2, 1ULL << 24, true);
        cfg.system_map = 2;
        cfg.max_m1_suffix = 1536;
        const std::string ka = q4_slab_snapshot_cache_key_hex_for_origin(
            ta, Q4SlabSnapshotOrigin::PrefillBatched);
        const std::string kb = q4_slab_snapshot_cache_key_hex_for_origin(
            tb, Q4SlabSnapshotOrigin::PrefillBatched);
        const std::string kc = q4_slab_snapshot_cache_key_hex_for_origin(
            tc, Q4SlabSnapshotOrigin::PrefillBatched);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(pinned(ta, 1), true));
        CHECK(cache.store(pinned(tb, 2), true));
        CHECK(cache.disk_entries() == 2 && cache.disk_pinned_entries() == 2);
        CHECK(cache.store(pinned(tc, 3), true));
        CHECK(cache.disk_entries() == 2 && cache.disk_pinned_entries() == 2);
        CHECK(!std::filesystem::exists(td.path + "/" + ka + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4sl"));
    }
    // Disk header pinned marker with invalid metadata (unpinned split != token_count) is rejected.
    {
        TempDir td;
        auto s = make_snap(tb, 1); // 128 tokens, split 64 unpinned
        s->prefill_split = 64;
        const std::string key = q4_slab_snapshot_cache_key_hex_for_origin(
            tb, Q4SlabSnapshotOrigin::PrefillBatched);
        const std::string path = td.path + "/" + key + ".q4sl";
        save_q4_slab_snapshot(path, *s);
        auto hdr = read_header(path);
        hdr[81] = 1; // mark pinned without tokens.size()==prefill_split
        rewrite_header_crc(path, hdr);
        CHECK(throws_containing([&] {
            Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        }, "Fail-closed"));
    }
    // Error/cleanup: invalid/oversize pinned stores leave existing pins intact; failed async disk write
    // never registers pinned catalog state.
    {
        auto cfg = mem_cfg(2, 1ULL << 24);
        cfg.system_map = 2;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(pinned(ta, 1), false));
        const size_t bytes_before = cache.memory_bytes();
        auto bad = pinned(tb, 2);
        bad->prefill_split = 65; // unaligned
        CHECK(throws_containing([&] { cache.store(bad, false); }, "Fail-closed"));
        CHECK(cache.pinned_entries() == 1 && cache.memory_bytes() == bytes_before);
        auto tiny_cfg = mem_cfg(2, q4_slab_snapshot_cache_non_cow_bytes(*pinned(tb, 2)) - 1);
        tiny_cfg.system_map = 2;
        Q4SlabSnapshotCache tiny(tiny_cfg);
        auto pb = pinned(tb, 2);
        CHECK(!tiny.store(pb, false));
        CHECK(tiny.memory_entries() == 0 && tiny.pinned_entries() == 0);
    }
    {
        TempDir td;
        const std::vector<int32_t> tp(64, 9);
        auto sp = pinned(tp, 6);
        const std::string key = q4_slab_snapshot_cache_key_hex_for_origin(
            tp, Q4SlabSnapshotOrigin::PrefillBatched);
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, false);
        cfg.system_map = 1;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(::mkdir((td.path + "/" + key + ".q4sl").c_str(), 0755) == 0);
        CHECK(cache.store(sp, true));
        cache.flush_disk();
        CHECK(cache.disk_entries() == 0);
        CHECK(cache.disk_pinned_entries() == 0);
        CHECK(cache.memory_entries() == 1);
        CHECK(cache.pinned_entries() == 1);
    }
    // Pinned base + final full snapshot dedup interact: compatible split shares full blocks but not tail.
    {
        std::vector<int32_t> base_tokens(2112);
        for (int i = 0; i < (int)base_tokens.size(); ++i) base_tokens[(size_t)i] = 5000 + i;
        std::vector<int32_t> final_tokens = base_tokens;
        final_tokens.insert(final_tokens.end(), 188, 6); // 2300 tokens, split 2112
        auto base = make_cow_snap(base_tokens, 55, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        base->pinned_base = true;
        auto final_snap = make_cow_snap(final_tokens, 55, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        auto cfg = mem_cfg(4, 1ULL << 24);
        cfg.system_map = 1;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(base, false));
        CHECK(cache.store(final_snap, false));
        CHECK(cache.memory_entries() == 2 && cache.pinned_entries() == 1);
        const int shared_blks = (int)base_tokens.size() / Q4CowBuf::kBlockTokens; // 2 full blocks
        CHECK(shared_blks == 2);
        CHECK(base->snap.k_cache[0].blocks[0].get() == final_snap->snap.k_cache[0].blocks[0].get());
        CHECK(base->snap.k_cache[0].blocks[1].get() == final_snap->snap.k_cache[0].blocks[1].get());
        CHECK(base->snap.k_cache[0].blocks[2].get() != final_snap->snap.k_cache[0].blocks[2].get());
        CHECK(base->snap.k_cache[0].blocks[2]->size() == (size_t)(2112 - 2048) * 4);
        // Accounted bytes count shared blocks once.
        const size_t shared_bytes = (size_t)shared_blks *
            (base->snap.k_cache[0].block_bytes + base->snap.v_cache[0].block_bytes +
             base->snap.k_scale[0].block_bytes + base->snap.v_scale[0].block_bytes +
             base->snap.idx_k_pool[0].block_bytes);
        const size_t expected = q4_slab_snapshot_cache_entry_bytes(*base) +
                                q4_slab_snapshot_cache_entry_bytes(*final_snap) - shared_bytes;
        CHECK(cache.memory_bytes() == expected);
    }
}

void test_planner_system_base() {
    const int split = 256;
    std::vector<int32_t> sys(split);
    for (int i = 0; i < split; ++i) sys[(size_t)i] = 700 + i;
    auto make_prompt = [&](int suffix) {
        std::vector<int32_t> p = sys;
        for (int i = 0; i < suffix; ++i) p.push_back(9000 + i);
        return p;
    };
    const std::vector<int32_t> base = sys; // strict prefix
    Q4SlabCacheBranchInput in;
    in.cached_prefix_len = split;
    in.cached_prefix_tokens = base.data();
    in.min_prefix_tokens = 100;
    in.system_map_enabled = true;
    in.cached_prefix_is_system_base = true;
    in.cached_prefix_split = split;
    in.system_split = split;
    in.max_m1_suffix = 1500;
    const auto short_prompt = make_prompt(1500);
    const auto long_prompt = make_prompt(1501);
    in.prompt = short_prompt.data();
    in.n_prompt = (int)short_prompt.size();
    // Short suffix (<= max_m1_suffix) keeps the existing restored-snapshot M=1 suffix branch.
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot,
                    split, 1500));
    in.prompt = long_prompt.data();
    in.n_prompt = (int)long_prompt.size();
    // Long suffix (> max_m1_suffix) uses baseline batched prefill from the pinned base.
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::BaselinePrefillFromSnapshot,
                    split, 1501));
    // 0 means unlimited: always M=1 suffix.
    in.max_m1_suffix = 0;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot,
                    split, 1501));
    // System map disabled / non-base / split mismatch / system_split 0 preserve legacy behavior.
    in.max_m1_suffix = 1500;
    in.system_map_enabled = false;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot, split, 1501));
    in.system_map_enabled = true;
    in.cached_prefix_is_system_base = false;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot, split, 1501));
    in.cached_prefix_is_system_base = true;
    in.cached_prefix_split = split + 64;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot, split, 1501));
    in.cached_prefix_split = split;
    in.system_split = 0;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot, split, 1501));
    in.system_split = split;
    // Exclusive boundary: suffix == max_m1_suffix stays on M=1; one more goes batched.
    in.max_m1_suffix = 1501;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::RestoreSnapshot, split, 1501));
    // Exact snapshot and live suffix keep higher priority over system-base branching.
    in.exact_snapshot = true;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::ExactSnapshot,
                    (int)long_prompt.size(), 0));
    in.exact_snapshot = false;
    in.slab_active = true;
    in.valid_tokens = split;
    in.token_history = base.data();
    in.token_history_len = split;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::LiveSuffix, split, 1501));
    in.slab_active = false;
    // Prefix mismatch / suffix 0 fail closed to baseline.
    const std::vector<int32_t> wrong_prompt = make_prompt(1501);
    std::vector<int32_t> bad_prefix = sys;
    bad_prefix[0] = -1;
    in.cached_prefix_tokens = bad_prefix.data();
    in.prompt = wrong_prompt.data();
    in.n_prompt = (int)wrong_prompt.size();
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::BaselinePrefill, 0, 1757));
    // suffix 0: cached prefix length == prompt length is not a strict-prefix restore or batched branch.
    in.cached_prefix_tokens = sys.data();
    in.prompt = sys.data();
    in.n_prompt = split;
    CHECK(same_plan(q4_slab_select_cache_branch(in), Q4SlabCacheBranch::BaselinePrefill, 0, split));

    // Eligibility + chunk helper unit tests.
    CHECK(!q4_slab_system_base_request_eligible(false, 2112, 5000, 2051));
    CHECK(!q4_slab_system_base_request_eligible(true, 0, 5000, 2051));
    CHECK(!q4_slab_system_base_request_eligible(true, 2048, 5000, 2051));
    CHECK(!q4_slab_system_base_request_eligible(true, 5000, 5000, 2051));
    CHECK(q4_slab_system_base_request_eligible(true, 2051, 5000, 2051) == false); // unaligned rejected upstream
    CHECK(q4_slab_system_base_request_eligible(true, 2112, 5000, 2051));
    CHECK(q4_slab_system_split_chunk_len(0, 1024, 2112) == 1024);
    CHECK(q4_slab_system_split_chunk_len(1024, 1024, 2112) == 1024);
    CHECK(q4_slab_system_split_chunk_len(2048, 1024, 2112) == 64);
    CHECK(q4_slab_system_split_chunk_len(2112, 1024, 2112) == 1024);
    CHECK(q4_slab_system_split_chunk_len(2112, 0, 2112) == 0);
    // Chunk sequence before split never crosses 2112 and lands exactly there.
    int pos = 0;
    std::vector<int> boundaries;
    while (pos < 2112) {
        const int chunk = q4_slab_system_split_chunk_len(pos, std::min(1024, 5000 - pos), 2112);
        CHECK(chunk > 0 && chunk <= 1024);
        CHECK(pos + chunk <= 2112);
        pos += chunk;
        boundaries.push_back(pos);
    }
    CHECK(pos == 2112);
    CHECK((boundaries == std::vector<int>{1024, 2048, 2112}));
}

void clear_cache_env() {
    const char* names[] = {
        "XE_KV_SLAB_SNAPSHOT_CACHE", "XE_KV_SLAB_SNAPSHOT_CACHE_DIR",
        "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES", "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_MB",
        "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES", "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB",
        "XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST", "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC",
        "XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP",
        "XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX",
        "XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH",
        "XE_KV_SLAB_SNAPSHOT_CACHE_VISION",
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

    // New system-map / M=1 suffix env knobs: strict opt-in, fail closed.
    auto env_with = [](const std::vector<std::pair<const char*, const char*>>& kv) {
        clear_cache_env();
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
        for (const auto& p : kv) ::setenv(p.first, p.second, 1);
        return q4_slab_snapshot_cache_env_from_env();
    };
    {
        auto e = env_with({});
        CHECK(e.cache.system_map == 0);
        CHECK(e.cache.max_m1_suffix == 0);
    }
    {
        auto e = env_with({{"XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "1"}});
        CHECK(e.cache.system_map == 1);
        CHECK(e.cache.max_m1_suffix == 1536);
    }
    {
        auto e = env_with({{"XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "256"},
                           {"XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX", "0"}});
        CHECK(e.cache.system_map == 256 && e.cache.max_m1_suffix == 0);
    }
    {
        auto e = env_with({{"XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "3"},
                           {"XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX", "65536"}});
        CHECK(e.cache.system_map == 3 && e.cache.max_m1_suffix == 65536);
    }
    {
        auto e = env_with({{"XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "3"},
                           {"XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX", "200"}});
        CHECK(e.cache.max_m1_suffix == 200);
    }
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "1", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE=1"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX", "100", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE=1"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX", "100", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP>0"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX", "65537", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX", "-1", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX", "1x", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "257", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "abc", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    clear_cache_env();
    // Programmatic config validation fails closed too.
    {
        auto cfg = mem_cfg(2, 1ULL << 20);
        cfg.system_map = 257;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "system_map"));
        cfg.system_map = 0;
        cfg.max_m1_suffix = 10;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "max_m1_suffix"));
        cfg.system_map = 1;
        cfg.max_m1_suffix = 65537;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "max_m1_suffix"));
    }
    // P2-0 overlap knob: default on when cache is enabled, strict 0/1 opt-out.
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.enabled && e.cache.overlap_load);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP", "0", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.enabled && !e.cache.overlap_load);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.overlap_load);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP", "true", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be 0 or 1"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP", "0", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE=1"));
    clear_cache_env();
}

struct LoadGate {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false;
    bool released = false;
    void operator()() {
        std::unique_lock<std::mutex> lk(mu);
        entered = true;
        cv.notify_all();
        cv.wait(lk, [&] { return released; });
    }
    void wait_entered() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return entered; });
    }
    void release() {
        std::lock_guard<std::mutex> lk(mu);
        released = true;
        cv.notify_all();
    }
};

std::vector<int32_t> delta_tokens(int n, int base = 100) {
    std::vector<int32_t> t((size_t)n);
    for (int i = 0; i < n; ++i) t[(size_t)i] = base + i;
    return t;
}

Q4SlabSnapshotCacheConfig delta_disk_cfg(const std::string& dir, int mem_entries, size_t mem_bytes,
                                         int disk_entries, size_t disk_bytes, bool sync = true,
                                         int max_depth = 4) {
    auto cfg = disk_cfg(dir, mem_entries, mem_bytes, disk_entries, disk_bytes, sync);
    cfg.delta_enabled = true;
    cfg.delta_max_depth = max_depth;
    return cfg;
}

std::vector<uint8_t> read_delta_header(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> hdr(kQ4SlabDeltaHeaderBytes);
    in.read(reinterpret_cast<char*>(hdr.data()), (std::streamsize)hdr.size());
    if (!in) throw std::runtime_error("read_delta_header failed");
    return hdr;
}

void put_u32_le(std::vector<uint8_t>& b, size_t off, uint32_t v) {
    b[off + 0] = (uint8_t)v;
    b[off + 1] = (uint8_t)(v >> 8);
    b[off + 2] = (uint8_t)(v >> 16);
    b[off + 3] = (uint8_t)(v >> 24);
}

void rewrite_delta_header_crc(const std::string& path, std::vector<uint8_t>& hdr) {
    put_u32_le(hdr, 76, 0u);
    const uint32_t crc = xe_crc32c(hdr.data(), hdr.size(), 0);
    put_u32_le(hdr, 76, crc);
    std::fstream out(path, std::ios::in | std::ios::out | std::ios::binary);
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize)hdr.size());
    out.flush();
    if (!out) throw std::runtime_error("rewrite_delta_header_crc failed");
}

size_t count_open_fds() {
    std::error_code ec;
    size_t n = 0;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/fd", ec)) {
        if (ec) break;
        (void)e;
        ++n;
    }
    return n;
}

bool wait_fds_at_most(size_t baseline) {
    for (int i = 0; i < 300; ++i) {
        if (count_open_fds() <= baseline) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return count_open_fds() <= baseline;
}

void test_preview_exact_and_prefix_disk() {
    TempDir td;
    const std::vector<int32_t> ta = {301, 302, 303, 304, 305};
    const std::vector<int32_t> tb = {301, 302, 303, 304, 305, 306, 307};
    auto sa = make_snap(ta, 0);
    auto sb = make_snap(tb, 1);
    const std::string ka = q4_slab_snapshot_cache_key_hex_for_origin(ta, Q4SlabSnapshotOrigin::PrefillBatched);
    const std::string kb = q4_slab_snapshot_cache_key_hex_for_origin(tb, Q4SlabSnapshotOrigin::PrefillBatched);
    save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
    save_q4_slab_snapshot(td.path + "/" + kb + ".q4sl", *sb);

    // Memory preview: immediate snapshot, no fd, no disk match.
    {
        Q4SlabSnapshotCache cache(mem_cfg(4, 1ULL << 24));
        CHECK(cache.store(sa, false));
        auto p = cache.preview_exact(ta);
        CHECK(p.memory_hit() && p.matched() && !p.has_disk_match() && !p.has_open_fd());
        CHECK(p.snapshot.get() == sa.get());
        CHECK(p.prefix_len == (int)ta.size() && p.origin == Q4SlabSnapshotOrigin::PrefillBatched);
        const std::vector<int32_t> ext = {301, 302, 303, 304, 305, 99};
        auto pp = cache.preview_longest_prefix(ext.data(), (int)ext.size(), 1);
        CHECK(pp.memory_hit() && pp.prefix_len == (int)ta.size() && pp.snapshot.get() == sa.get());
        // Sync APIs still work unchanged.
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.find_longest_prefix(ext.data(), (int)ext.size(), 1).prefix_len == (int)ta.size());
    }
    // Disk preview: descriptor + open fd, payload is loaded asynchronously and then promoted.
    {
        Q4SlabSnapshotCacheConfig cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 2 && cache.memory_entries() == 0);
        auto p = cache.preview_exact(ta);
        CHECK(p.matched() && p.has_disk_match() && !p.memory_hit() && p.snapshot == nullptr);
        CHECK(p.has_open_fd());
        CHECK(p.key_hex == ka && p.filename == ka + ".q4sl" && p.tokens == ta);
        CHECK(p.origin == Q4SlabSnapshotOrigin::PrefillBatched && p.prefill_split == 0 && !p.pinned_base);
        CHECK(p.file_bytes == (uint64_t)std::filesystem::file_size(td.path + "/" + ka + ".q4sl"));
        CHECK(cache.memory_entries() == 0 && cache.memory_bytes() == 0);
        auto ticket = cache.start_load(p);
        CHECK(ticket.valid());
        CHECK(!p.has_open_fd()); // fd ownership moved into the ticket
        CHECK(ticket.info().key_hex == ka && ticket.info().tokens == ta);
        CHECK(throws_containing([&] { cache.start_load(p); }, "Fail-closed"));
        auto snap = ticket.wait();
        CHECK(snap && snap->tokens == ta && snap->prefill_logits == sa->prefill_logits);
        CHECK(cache.memory_entries() == 1);
        CHECK(cache.memory_bytes() == q4_slab_snapshot_cache_entry_bytes(*snap));
        CHECK(cache.disk_entries() == 2);
        // Idempotent wait does not double-account.
        auto snap2 = ticket.wait();
        CHECK(snap2.get() == snap.get());
        CHECK(cache.memory_entries() == 1 && cache.memory_bytes() == q4_slab_snapshot_cache_entry_bytes(*snap));

        // Prefix disk preview + start/wait returns the matching strict prefix.
        cache.clear_memory();
        const std::vector<int32_t> prompt = {301, 302, 303, 304, 305, 306, 307, 308};
        auto pp = cache.preview_longest_prefix(prompt.data(), (int)prompt.size(), 2);
        CHECK(pp.matched() && pp.has_disk_match() && pp.has_open_fd());
        CHECK(pp.prefix_len == (int)tb.size() && pp.tokens == tb && pp.key_hex == kb);
        CHECK(pp.origin == Q4SlabSnapshotOrigin::PrefillBatched && pp.prefill_split == 0 && !pp.pinned_base);
        auto pt = cache.start_load(pp);
        auto ps = pt.wait();
        CHECK(ps && ps->tokens == tb && ps->prefill_logits == sb->prefill_logits);
        CHECK(cache.memory_entries() == 1);
        // Strict-prefix and min-prefix rules are identical to the sync API.
        CHECK(cache.preview_longest_prefix(prompt.data(), (int)prompt.size(), (int)prompt.size()).matched() == false);
        CHECK(cache.preview_longest_prefix(prompt.data(), (int)prompt.size(), (int)tb.size() + 1).matched() == false);
        auto miss = cache.preview_exact(std::vector<int32_t>{9, 9, 9});
        CHECK(!miss.matched() && !miss.has_open_fd());
    }
    // Origin-0 preference and pinned system-base metadata through the preview/ticket path.
    {
        TempDir od;
        const std::vector<int32_t> tok(64, 77);
        auto s0 = make_snap(tok, 0);
        s0->origin = Q4SlabSnapshotOrigin::PrefillBatched;
        s0->prefill_split = 64;
        s0->pinned_base = true;
        auto s1 = make_snap(tok, 1);
        s1->origin = Q4SlabSnapshotOrigin::SlabSerial;
        const std::string k0 = q4_slab_snapshot_cache_key_hex_for_origin(tok, Q4SlabSnapshotOrigin::PrefillBatched);
        const std::string k1 = q4_slab_snapshot_cache_key_hex_for_origin(tok, Q4SlabSnapshotOrigin::SlabSerial);
        save_q4_slab_snapshot(od.path + "/" + k0 + ".q4sl", *s0);
        save_q4_slab_snapshot(od.path + "/" + k1 + ".q4sl", *s1);
        auto cfg = disk_cfg(od.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
        cfg.system_map = 1;
        cfg.max_m1_suffix = 1536;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 2 && cache.disk_pinned_entries() == 1);
        auto p = cache.preview_exact(tok);
        CHECK(p.has_disk_match() && p.origin == Q4SlabSnapshotOrigin::PrefillBatched &&
              p.prefill_split == 64 && p.pinned_base);
        CHECK(cache.system_map_hits() == 0);
        auto t = cache.start_load(p);
        auto snap = t.wait();
        CHECK(snap && snap->origin == Q4SlabSnapshotOrigin::PrefillBatched && snap->pinned_base &&
              snap->prefill_split == 64 && snap->prefill_logits == s0->prefill_logits);
        CHECK(cache.system_map_hits() == 1 && cache.pinned_entries() == 1);
        cache.clear_memory();
        const std::vector<int32_t> ext = tok;
        auto prompt = ext;
        prompt.push_back(88);
        auto pp = cache.preview_longest_prefix(prompt.data(), (int)prompt.size(), 1);
        CHECK(pp.has_disk_match() && pp.origin == Q4SlabSnapshotOrigin::PrefillBatched &&
              pp.prefill_split == 64 && pp.pinned_base && pp.prefix_len == (int)tok.size());
        auto pt = cache.start_load(pp);
        auto pss = pt.wait();
        CHECK(pss && pss->origin == Q4SlabSnapshotOrigin::PrefillBatched && pss->pinned_base);
        CHECK(cache.system_map_hits() == 2 && cache.pinned_entries() == 1);
    }
}

void test_preview_fail_closed() {
    const std::vector<int32_t> ta = {411, 412, 413, 414};
    auto sa = make_snap(ta, 1);
    const std::string ka = q4_slab_snapshot_cache_key_hex_for_origin(ta, Q4SlabSnapshotOrigin::PrefillBatched);

    // Payload CRC corruption after startup metadata scan: preview still returns the catalog match
    // (no payload read), wait() fails closed and leaves the memory cache untouched.
    {
        TempDir td;
        const std::string path = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path, *sa);
        const std::streamoff payload_off =
            (std::streamoff)(kQ4SlabSnapshotHeaderBytes + 8 + ta.size() * sizeof(int32_t) + 8 + 1);
        {
            std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(payload_off);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x5A;
            fs.seekp(payload_off);
            fs.write(&c, 1);
            fs.flush();
        }
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        CHECK(cache.disk_entries() == 1);
        auto p = cache.preview_exact(ta);
        CHECK(p.has_disk_match() && p.has_open_fd());
        auto t = cache.start_load(p);
        CHECK(throws_containing([&] { (void)t.wait(); }, "CRC"));
        CHECK(throws_containing([&] { (void)t.wait(); }, "CRC")); // idempotent error
        CHECK(cache.memory_entries() == 0 && cache.memory_bytes() == 0);
    }
    // Header CRC corruption after preview (fd opened on old metadata): wait() fails closed.
    {
        TempDir td;
        const std::string path = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path, *sa);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        auto p = cache.preview_exact(ta);
        CHECK(p.has_disk_match() && p.has_open_fd());
        {
            std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(20);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x01;
            fs.seekp(20);
            fs.write(&c, 1);
            fs.flush();
        }
        auto t = cache.start_load(p);
        CHECK(throws_containing([&] { (void)t.wait(); }, "header CRC"));
        CHECK(cache.memory_entries() == 0);
    }
    // Truncation after preview: fstat/header size validation fails closed.
    {
        TempDir td;
        const std::string path = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path, *sa);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        auto p = cache.preview_exact(ta);
        CHECK(p.has_disk_match());
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
        auto t = cache.start_load(p);
        CHECK(throws_containing([&] { (void)t.wait(); }, "size"));
        CHECK(cache.memory_entries() == 0);
    }
    // Header metadata origin mismatch vs preview descriptor / filename key: fail closed on wait().
    {
        TempDir td;
        const std::string path = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path, *sa);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        auto p = cache.preview_exact(ta);
        CHECK(p.has_disk_match());
        auto hdr = read_header(path);
        hdr[80] = 1; // origin SlabSerial under the legacy origin-0 filename key
        rewrite_header_crc(path, hdr);
        auto t = cache.start_load(p);
        CHECK(throws_containing([&] { (void)t.wait(); }, "Fail-closed"));
        CHECK(cache.memory_entries() == 0);
    }
    // Direct fd loader matches path loader and fails closed on a bad fd.
    {
        TempDir td;
        const std::string path = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path, *sa);
        const int fd = ::open(path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        auto loaded = load_q4_slab_snapshot_from_fd(fd, path);
        CHECK(loaded.tokens == ta && loaded.prefill_logits == sa->prefill_logits);
        CHECK(::close(fd) == 0);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_from_fd(-1, path); }, "Fail-closed"));
    }
}

void test_preview_races_and_eviction() {
    const std::vector<int32_t> ta = {501, 502, 503, 504, 505};
    const std::vector<int32_t> tb = {601, 602, 603, 604, 605};
    auto sa_old = make_snap(ta, 0); // logits last = 0.0
    auto sa_new = make_snap(ta, 1); // logits last = 0.75
    auto sb = make_snap(tb, 2);
    const std::string ka = q4_slab_snapshot_cache_key_hex_for_origin(ta, Q4SlabSnapshotOrigin::PrefillBatched);

    // Preview opens the fd before unlink/atomic replace: the ticket still loads the opened inode.
    {
        TempDir td;
        const std::string path = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path, *sa_old);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        auto p = cache.preview_exact(ta);
        CHECK(p.has_disk_match() && p.has_open_fd());
        // Atomic replace of the catalog file with different logits under the same key.
        save_q4_slab_snapshot(path, *sa_new);
        auto t = cache.start_load(p);
        auto snap = t.wait();
        CHECK(snap && snap->tokens == ta && snap->prefill_logits == sa_old->prefill_logits);
        CHECK(cache.memory_entries() == 1);
    }
    // Unlink after preview (eviction/writer): open fd remains valid and wait still returns validated bytes.
    {
        TempDir td;
        const std::string path = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path, *sa_old);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        auto p = cache.preview_exact(ta);
        CHECK(p.has_disk_match());
        std::filesystem::remove(path);
        auto t = cache.start_load(p);
        auto snap = t.wait();
        CHECK(snap && snap->tokens == ta && snap->prefill_logits == sa_old->prefill_logits);
        CHECK(cache.memory_entries() == 1);
    }
    // While a load is blocked in the background hook, the cache mutex is free: another store can
    // evict the disk catalog entry/file; wait() promotes the validated opened-fd snapshot and the
    // disk catalog settles on the new entry.
    {
        TempDir td;
        const std::string path_a = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path_a, *sa_old);
        LoadGate gate;
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 1, 1ULL << 24, true);
        cfg.disk_load_test_hook = [&gate] { gate(); };
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 1);
        auto p = cache.preview_exact(ta);
        CHECK(p.has_disk_match());
        auto t = cache.start_load(p);
        gate.wait_entered();
        // Loader is blocked before payload read; cache lock must not be held.
        CHECK(cache.memory_entries() == 0);
        CHECK(cache.store(sb, true));
        CHECK(cache.disk_entries() == 1);
        CHECK(cache.memory_entries() == 1); // sb promoted in memory
        CHECK(std::filesystem::exists(path_a) == false); // evicted/unlinked while loader blocked
        const std::string kb = q4_slab_snapshot_cache_key_hex_for_origin(tb, Q4SlabSnapshotOrigin::PrefillBatched);
        CHECK(std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
        gate.release();
        auto snap = t.wait();
        CHECK(snap && snap->tokens == ta && snap->prefill_logits == sa_old->prefill_logits);
        CHECK(cache.memory_entries() == 2);
        CHECK(t.info().key_hex == ka && t.info().tokens == ta);
    }
    // Concurrent wait() callers on the same ticket share one promotion (no double accounting).
    {
        TempDir td;
        const std::string path = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(path, *sa_old);
        LoadGate gate;
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
        cfg.disk_load_test_hook = [&gate] { gate(); };
        Q4SlabSnapshotCache cache(cfg);
        auto p = cache.preview_exact(ta);
        auto t = cache.start_load(p);
        gate.wait_entered();
        std::shared_ptr<Q4SlabSnapshot> s1, s2;
        std::atomic<bool> failed{false};
        std::atomic<int> done{0};
        std::thread w1([&] {
            try { s1 = t.wait(); } catch (...) { failed = true; }
            ++done;
        });
        std::thread w2([&] {
            try { s2 = t.wait(); } catch (...) { failed = true; }
            ++done;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(done.load() == 0);
        gate.release();
        w1.join();
        w2.join();
        CHECK(done.load() == 2);
        CHECK(!failed && s1 && s2 && s1.get() == s2.get());
        CHECK(cache.memory_entries() == 1);
        CHECK(cache.memory_bytes() == q4_slab_snapshot_cache_entry_bytes(*s1));
    }
}

void test_preview_accounting_cow_and_budget() {
    std::vector<int32_t> ta(2050);
    for (int i = 0; i < (int)ta.size(); ++i) ta[(size_t)i] = 1000 + i;
    std::vector<int32_t> tb = ta;
    tb.insert(tb.end(), 150, 7);
    auto sa = make_cow_snap(ta, 11);
    auto sb = make_cow_snap(tb, 11);
    const int shared_blks = (int)ta.size() / Q4CowBuf::kBlockTokens;
    const size_t shared_bytes_per_layer =
        (size_t)shared_blks * (sa->snap.k_cache[0].block_bytes + sa->snap.v_cache[0].block_bytes +
                               sa->snap.k_scale[0].block_bytes + sa->snap.v_scale[0].block_bytes +
                               sa->snap.idx_k_pool[0].block_bytes);
    const size_t expected_ab = q4_slab_snapshot_cache_non_cow_bytes(*sa) +
                               q4_slab_snapshot_cache_non_cow_bytes(*sb) +
                               cow_bytes(*sa) + cow_bytes(*sb) - shared_bytes_per_layer;
    TempDir td;
    const std::string ka = q4_slab_snapshot_cache_key_hex_for_origin(ta, Q4SlabSnapshotOrigin::PrefillBatched);
    const std::string kb = q4_slab_snapshot_cache_key_hex_for_origin(tb, Q4SlabSnapshotOrigin::PrefillBatched);
    save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
    save_q4_slab_snapshot(td.path + "/" + kb + ".q4sl", *sb);
    // Disk-load promotion through tickets deduplicates COW full blocks against resident entries.
    {
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, expected_ab * 4, 4, 1ULL << 24, true));
        auto pa = cache.preview_exact(ta);
        auto ta_ticket = cache.start_load(pa);
        auto ha = ta_ticket.wait();
        CHECK(ha && cache.memory_bytes() == q4_slab_snapshot_cache_entry_bytes(*ha));
        auto pb = cache.preview_exact(tb);
        auto tb_ticket = cache.start_load(pb);
        auto hb = tb_ticket.wait();
        CHECK(ha && hb);
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.memory_bytes() == expected_ab);
        CHECK(ha->snap.k_cache[0].blocks[0].get() == hb->snap.k_cache[0].blocks[0].get());
        CHECK(ha->snap.idx_k_pool[0].blocks[0].get() == hb->snap.idx_k_pool[0].blocks[0].get());
        CHECK(ha->snap.k_cache[0].blocks.back().get() != hb->snap.k_cache[0].blocks.back().get());
    }
    // Snapshot larger than the memory budget still loads/returns (matches sync find_exact semantics),
    // but is not accounted/promoted into memory.
    {
        const size_t budget = std::max<size_t>(1, q4_slab_snapshot_cache_non_cow_bytes(*sa) - 1);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, budget, 4, 1ULL << 24, true));
        auto p = cache.preview_exact(ta);
        CHECK(p.has_disk_match());
        auto t = cache.start_load(p);
        auto snap = t.wait();
        CHECK(snap && snap->tokens == ta);
        CHECK(cache.memory_entries() == 0 && cache.memory_bytes() == 0);
        CHECK(cache.disk_entries() == 2);
        CHECK(t.wait().get() == snap.get());
    }
}

void test_ticket_lifecycle_and_overlap() {
    const std::vector<int32_t> ta = {701, 702, 703, 704, 705};
    auto sa = make_snap(ta, 1);
    const std::string ka = q4_slab_snapshot_cache_key_hex_for_origin(ta, Q4SlabSnapshotOrigin::PrefillBatched);

    // Invalid ticket/preview misuse fails closed.
    {
        Q4SlabSnapshotCache::DiskLoadTicket invalid;
        CHECK(!invalid.valid());
        CHECK(throws_containing([&] { (void)invalid.wait(); }, "Fail-closed"));
        CHECK(invalid.disk_load_ms() == 0.0);
        CHECK(throws_containing([&] { (void)invalid.info(); }, "Fail-closed"));
        Q4SlabSnapshotCache cache(mem_cfg(2, 1ULL << 24));
        CHECK(cache.store(sa, false));
        auto p = cache.preview_exact(ta);
        CHECK(p.memory_hit());
        CHECK(throws_containing([&] { (void)cache.start_load(p); }, "Fail-closed"));
    }
    // Preview without start closes its fd on destruction.
    {
        TempDir td;
        save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        const size_t before = count_open_fds();
        {
            auto p = cache.preview_exact(ta);
            CHECK(p.has_disk_match() && p.has_open_fd());
            CHECK(count_open_fds() >= before);
        }
        CHECK(wait_fds_at_most(before));
    }
    // Async behavior: start_load returns while the loader is gated, wait() blocks until release,
    // and discarding a ticket without wait() still closes the fd and frees resources.
    {
        TempDir td;
        save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
        LoadGate gate;
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
        cfg.disk_load_test_hook = [&gate] { gate(); };
        Q4SlabSnapshotCache cache(cfg);
        const size_t before = count_open_fds();
        {
            auto p = cache.preview_exact(ta);
            auto t = cache.start_load(p);
            gate.wait_entered();
            // Cache mutex is free while the loader is blocked.
            CHECK(cache.memory_entries() == 0);
            CHECK(cache.memory_bytes() == 0);
            gate.release();
            auto snap = t.wait();
            CHECK(snap && snap->tokens == ta);
            CHECK(t.disk_load_ms() > 0.0);
            CHECK(cache.memory_entries() == 1);
        }
        CHECK(wait_fds_at_most(before));
    }
    // A ticket destroyed without wait(): loader finishes, closes fd, frees its snapshot; no crash/leak.
    {
        TempDir td;
        save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
        LoadGate gate;
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
        cfg.disk_load_test_hook = [&gate] { gate(); };
        Q4SlabSnapshotCache cache(cfg);
        const size_t before = count_open_fds();
        {
            auto p = cache.preview_exact(ta);
            auto t = cache.start_load(p);
            gate.wait_entered();
            // t leaves scope without wait() while the loader is still gated.
        }
        gate.release();
        CHECK(wait_fds_at_most(before));
        CHECK(cache.memory_entries() == 0 && cache.memory_bytes() == 0);
        // Cache remains usable after the dropped ticket.
        auto p2 = cache.preview_exact(ta);
        CHECK(p2.has_disk_match());
        auto t2 = cache.start_load(p2);
        auto snap = t2.wait();
        CHECK(snap && snap->tokens == ta);
        CHECK(cache.memory_entries() == 1);
    }
    // A ticket that outlives its cache fails closed on wait() instead of touching a destroyed cache.
    {
        TempDir td;
        save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
        LoadGate gate;
        const size_t before = count_open_fds();
        Q4SlabSnapshotCache::DiskLoadTicket ticket;
        {
            auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
            cfg.disk_load_test_hook = [&gate] { gate(); };
            auto cache = std::make_unique<Q4SlabSnapshotCache>(cfg);
            auto p = cache->preview_exact(ta);
            ticket = cache->start_load(p);
            gate.wait_entered();
        } // cache destroyed while the background loader is gated
        gate.release();
        CHECK(throws_containing([&] { (void)ticket.wait(); }, "destroyed"));
        CHECK(wait_fds_at_most(before));
    }
    // A second overlapping load of the same disk key while the first is blocked works (fd per ticket).
    {
        TempDir td;
        save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
        Q4SlabSnapshotCache cache(disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true));
        auto p1 = cache.preview_exact(ta);
        auto p2 = cache.preview_exact(ta);
        CHECK(p1.has_disk_match() && p2.has_disk_match() && p1.has_open_fd() && p2.has_open_fd());
        auto t1 = cache.start_load(p1);
        auto t2 = cache.start_load(p2);
        auto s1 = t1.wait();
        auto s2 = t2.wait();
        CHECK(s1 && s2 && s1->tokens == ta && s2->tokens == ta);
        CHECK(cache.memory_entries() == 1);
        CHECK(cache.memory_bytes() == q4_slab_snapshot_cache_entry_bytes(*s1));
    }
}
void test_env_delta_parse() {
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(!e.cache.delta_enabled);
        CHECK(e.cache.delta_max_depth == 4);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.delta_enabled);
        CHECK(e.cache.delta_max_depth == 4);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH", "16", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.delta_enabled && e.cache.delta_max_depth == 16);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.delta_max_depth == 1);
    }
    for (const char* bad : {"0", "17", "abc", "-1", "2x"}) {
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH", bad, 1);
        CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH", "4", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "0", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE_DELTA=1"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "true", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be 0 or 1"));
    clear_cache_env();
    for (const auto& kv : std::vector<std::pair<const char*, const char*>>{
             {"XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "1"},
             {"XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "0"},
             {"XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH", "2"}}) {
        clear_cache_env();
        ::setenv(kv.first, kv.second, 1);
        CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                                "requires XE_KV_SLAB_SNAPSHOT_CACHE=1"));
    }
    clear_cache_env();
    // Programmatic config validation.
    {
        auto cfg = mem_cfg(2, 1ULL << 20);
        CHECK(!cfg.delta_enabled && cfg.delta_max_depth == 4);
        cfg.delta_max_depth = 5;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "delta_max_depth"));
        cfg.delta_max_depth = 0;
        cfg.delta_enabled = true;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "delta_max_depth"));
        cfg.delta_max_depth = 17;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "delta_max_depth"));
        cfg.delta_max_depth = 1;
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.delta_enabled() && c.delta_max_depth() == 1);
    }
}

void test_delta_format_roundtrip_and_validation() {
    TempDir td;
    const std::vector<int32_t> pt = delta_tokens(2050, 100);
    const std::vector<int32_t> ct = delta_tokens(2200, 100);
    auto parent = make_cow_snap(pt, 11);
    auto child = make_cow_snap(ct, 11);
    const std::string pkey = q4_slab_snapshot_cache_key_hex(pt);
    const Sha256Digest pdigest = q4_slab_snapshot_cache_key(pt);

    Q4SlabDeltaParentInfo pi;
    pi.parent_key = pdigest;
    pi.parent_token_count = (uint32_t)pt.size();
    pi.parent_origin = parent->origin;
    pi.parent_prefill_split = parent->prefill_split;
    pi.parent_pinned_base = parent->pinned_base;
    pi.shared_full_blocks = (uint32_t)(pt.size() / Q4CowBuf::kBlockTokens);
    pi.chain_depth = 1;
    CHECK(pi.shared_full_blocks == 2);

    const std::string full_path = td.path + "/child_full.q4sl";
    const std::string delta_path = td.path + "/child_delta.q4sld";
    save_q4_slab_snapshot(full_path, *child);
    save_q4_slab_snapshot_delta(delta_path, *child, pi, pt);
    const size_t full_size = std::filesystem::file_size(full_path);
    const size_t delta_size = std::filesystem::file_size(delta_path);
    CHECK(delta_size == q4_slab_snapshot_delta_file_bytes(*child, pi.shared_full_blocks));
    CHECK(delta_size + 4096 < full_size);
    CHECK(full_size == slab_snapshot_cache_detail::snapshot_file_bytes(*child));
    {
        auto hdr = read_delta_header(delta_path);
        CHECK(hdr[0] == 'Q' && hdr[1] == '4' && hdr[2] == 'S' && hdr[3] == 'L' &&
              hdr[4] == 'D' && hdr[5] == '1' && hdr[6] == 0 && hdr[7] == 0);
        const int fd = ::open(delta_path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        if (fd >= 0) {
            const auto h = read_q4_slab_delta_header_from_fd(fd, delta_path);
            ::close(fd);
            CHECK(h.token_count == (int)ct.size());
            CHECK(h.parent_token_count == (uint32_t)pt.size());
            CHECK(h.parent_key == pdigest);
            CHECK(h.shared_full_blocks == 2);
            CHECK(h.chain_depth == 1);
            CHECK(h.file_bytes == delta_size);
            CHECK(h.payload_bytes == delta_size - kQ4SlabDeltaHeaderBytes);
            CHECK(h.payload_crc != 0 || delta_size > kQ4SlabDeltaHeaderBytes);
        }
    }
    auto loaded_delta = load_q4_slab_snapshot_delta(delta_path, *parent);
    auto loaded_full = load_q4_slab_snapshot(full_path);
    CHECK(loaded_delta.tokens == ct && loaded_full.tokens == ct);
    CHECK(loaded_delta.prefill_logits == child->prefill_logits &&
          loaded_full.prefill_logits == child->prefill_logits);
    CHECK(loaded_delta.origin == child->origin && loaded_delta.prefill_split == child->prefill_split &&
          loaded_delta.pinned_base == child->pinned_base && !loaded_delta.pinned_base);
    CHECK(loaded_delta.max_seq == child->max_seq && loaded_delta.num_layers == child->num_layers &&
          loaded_delta.state_layers == child->state_layers && loaded_delta.hidden_size == child->hidden_size &&
          loaded_delta.head_dim == child->head_dim && loaded_delta.num_kv_heads == child->num_kv_heads &&
          loaded_delta.vocab_size == child->vocab_size &&
          loaded_delta.gdn_state_dtype == child->gdn_state_dtype &&
          loaded_delta.kv_k_quant_wire == child->kv_k_quant_wire &&
          loaded_delta.kv_v_quant_wire == child->kv_v_quant_wire && !loaded_delta.has_mtp);
    CHECK(loaded_delta.snap.ple_conv_ring == child->snap.ple_conv_ring);
    CHECK(loaded_delta.snap.S_state == child->snap.S_state);
    CHECK(loaded_delta.snap.conv_ring == child->snap.conv_ring);
    CHECK(loaded_delta.snap.k_sink == child->snap.k_sink);
    CHECK(loaded_delta.snap.v_sink == child->snap.v_sink);
    CHECK(loaded_delta.snap.idx_raw_k_ring == child->snap.idx_raw_k_ring);
    const auto cmp_cow = [&](const std::vector<Q4CowBuf>& a, const std::vector<Q4CowBuf>& b) {
        if (a.size() != b.size()) return false;
        for (size_t l = 0; l < a.size(); ++l) {
            if (a[l].block_bytes != b[l].block_bytes || a[l].total_bytes != b[l].total_bytes ||
                a[l].blocks.size() != b[l].blocks.size()) {
                return false;
            }
            for (size_t i = 0; i < a[l].blocks.size(); ++i) {
                if (!a[l].blocks[i] || !b[l].blocks[i] ||
                    a[l].blocks[i]->size() != b[l].blocks[i]->size() ||
                    std::memcmp(a[l].blocks[i]->data(), b[l].blocks[i]->data(),
                                a[l].blocks[i]->size()) != 0) {
                    return false;
                }
            }
        }
        return true;
    };
    CHECK(cmp_cow(loaded_delta.snap.k_cache, child->snap.k_cache));
    CHECK(cmp_cow(loaded_delta.snap.v_cache, child->snap.v_cache));
    CHECK(cmp_cow(loaded_delta.snap.k_scale, child->snap.k_scale));
    CHECK(cmp_cow(loaded_delta.snap.v_scale, child->snap.v_scale));
    CHECK(cmp_cow(loaded_delta.snap.idx_k_pool, child->snap.idx_k_pool));
    CHECK(cmp_cow(loaded_full.snap.k_cache, child->snap.k_cache));
    // Prefix blocks are shared by pointer identity from the parent; new tail blocks are independent.
    CHECK(loaded_delta.snap.k_cache[0].blocks[0].get() == parent->snap.k_cache[0].blocks[0].get());
    CHECK(loaded_delta.snap.k_cache[0].blocks[1].get() == parent->snap.k_cache[0].blocks[1].get());
    CHECK(loaded_delta.snap.k_cache[0].blocks[2].get() != child->snap.k_cache[0].blocks[2].get());
    CHECK(loaded_delta.snap.idx_k_pool[0].blocks[1].get() == parent->snap.idx_k_pool[0].blocks[1].get());

    // Save-side fail-closed validation.
    {
        auto pinned = std::make_shared<Q4SlabSnapshot>(*child);
        pinned->pinned_base = true;
        pinned->origin = Q4SlabSnapshotOrigin::PrefillBatched;
        pinned->prefill_split = (int)ct.size(); // not aligned, but pinned check comes first
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/bad_pin.q4sld", *pinned, pi, pt);
        }, "Fail-closed"));
        auto badnorm = make_snap(delta_tokens(20, 1), 1);
        auto badpi = pi;
        badpi.parent_token_count = 16;
        badpi.shared_full_blocks = 0;
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/bad_small.q4sld", *badnorm, badpi,
                                        delta_tokens(16, 1));
        }, "Fail-closed"));
        auto badpi2 = pi;
        badpi2.shared_full_blocks = 1;
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/bad_shared.q4sld", *child, badpi2, pt);
        }, "Fail-closed"));
        auto badpi3 = pi;
        badpi3.chain_depth = 0;
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/bad_depth0.q4sld", *child, badpi3, pt);
        }, "Fail-closed"));
        badpi3.chain_depth = 17;
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/bad_depth17.q4sld", *child, badpi3, pt);
        }, "Fail-closed"));
        auto badpi4 = pi;
        badpi4.parent_key = {};
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/bad_key.q4sld", *child, badpi4, pt);
        }, "Fail-closed"));
        auto wrong_parent = pt;
        wrong_parent[0] = -999;
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/bad_prefix.q4sld", *child, pi, wrong_parent);
        }, "Fail-closed"));
        auto badcow = std::make_shared<Q4SlabSnapshot>(*child);
        badcow->snap.k_cache[0].blocks.pop_back();
        badcow->snap.k_cache[0].total_bytes -= 0; // keep total mismatch to be caught
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/bad_cow.q4sld", *badcow, pi, pt);
        }, "Fail-closed"));
    }

    // Payload CRC, truncation, header CRC, metadata and parent mismatches fail closed on load.
    auto copy_delta = [&](const std::string& name) {
        const std::string p = td.path + "/" + name;
        std::filesystem::copy_file(delta_path, p, std::filesystem::copy_options::overwrite_existing);
        return p;
    };
    {
        auto p = copy_delta("corrupt_payload.q4sld");
        {
            std::fstream fs(p, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg((std::streamoff)(kQ4SlabDeltaHeaderBytes + 8 + ct.size() * 4 + 12));
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x5A;
            fs.seekp((std::streamoff)(kQ4SlabDeltaHeaderBytes + 8 + ct.size() * 4 + 12));
            fs.write(&c, 1);
            fs.flush();
        }
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "CRC"));
    }
    {
        auto p = copy_delta("truncated.q4sld");
        std::filesystem::resize_file(p, std::filesystem::file_size(p) - 1);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "size"));
    }
    {
        auto p = copy_delta("bad_hcrc.q4sld");
        auto hdr = read_delta_header(p);
        hdr[20] ^= 0x01;
        std::fstream out(p, std::ios::in | std::ios::out | std::ios::binary);
        out.seekp(0);
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize)hdr.size());
        out.flush();
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "header CRC"));
    }
    auto tamper_header = [&](const std::string& name, auto fn) {
        auto p = copy_delta(name);
        auto hdr = read_delta_header(p);
        fn(hdr);
        rewrite_delta_header_crc(p, hdr);
        return p;
    };
    {
        auto p = tamper_header("pinned_flag.q4sld", [](std::vector<uint8_t>& h) { h[81] = 1; });
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "Fail-closed"));
    }
    {
        auto p = tamper_header("reserved.q4sld", [](std::vector<uint8_t>& h) { h[200] = 7; });
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "reserved"));
    }
    {
        auto p = tamper_header("bad_origin.q4sld", [](std::vector<uint8_t>& h) { h[80] = 2; });
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "Fail-closed"));
    }
    {
        auto p = tamper_header("bad_shared.q4sld", [](std::vector<uint8_t>& h) { put_u32_le(h, 132, 1); });
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "shared_full_blocks"));
    }
    {
        auto p = tamper_header("bad_depth.q4sld", [](std::vector<uint8_t>& h) { put_u32_le(h, 136, 0); });
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "chain_depth"));
    }
    {
        auto p = tamper_header("bad_parent_count.q4sld", [](std::vector<uint8_t>& h) {
            put_u32_le(h, 120, 2048);
            put_u32_le(h, 132, 2);
        });
        const std::vector<int32_t> wrong_pt = delta_tokens(2049, 100);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *parent); }, "parent incompatible"));
    }
    {
        auto p = copy_delta("wrong_parent_tokens.q4sld");
        std::vector<int32_t> wrong = pt;
        wrong[0] = -42;
        auto wrong_snap = make_cow_snap(wrong, 11);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *wrong_snap); },
                                "strict prefix"));
    }
    {
        auto p = copy_delta("wrong_parent_geom.q4sld");
        auto g = make_cow_snap(pt, 11);
        g->hidden_size = 16;
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *g); }, "parent incompatible"));
    }
    {
        auto p = copy_delta("wrong_parent_blocks.q4sld");
        auto b = make_cow_snap(pt, 11);
        b->snap.k_cache[0].blocks.pop_back();
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_delta(p, *b); }, "Fail-closed"));
    }
    (void)pkey;
}

void test_delta_cache_chain_resident_and_disk() {
    TempDir td;
    auto parent = make_cow_snap(delta_tokens(2050, 100), 11);
    auto c1 = make_cow_snap(delta_tokens(3100, 100), 11);
    auto c2 = make_cow_snap(delta_tokens(4150, 100), 11);
    auto c3 = make_cow_snap(delta_tokens(5200, 100), 11);
    auto c4 = make_cow_snap(delta_tokens(6250, 100), 11);
    const std::vector<int32_t> t1 = c1->tokens;
    const std::vector<int32_t> t2 = c2->tokens;
    const std::vector<int32_t> t3 = c3->tokens;
    const std::vector<int32_t> t4 = c4->tokens;
    const std::vector<int32_t> tp = parent->tokens;
    const std::string kp = q4_slab_snapshot_cache_key_hex(tp);
    const std::string k1 = q4_slab_snapshot_cache_key_hex(t1);
    const std::string k2 = q4_slab_snapshot_cache_key_hex(t2);
    const std::string k3 = q4_slab_snapshot_cache_key_hex(t3);
    const std::string k4 = q4_slab_snapshot_cache_key_hex(t4);
    const size_t ent = std::max(q4_slab_snapshot_cache_entry_bytes(*parent),
                                q4_slab_snapshot_cache_entry_bytes(*c1)) * 16;
    auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
    {
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        CHECK(cache.disk_full_entries() == 1 && cache.disk_delta_entries() == 0);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + kp + ".q4sld"));
        const size_t parent_file = (size_t)std::filesystem::file_size(td.path + "/" + kp + ".q4sl");
        CHECK(cache.disk_bytes() == parent_file);
        CHECK(cache.store(c1, true));
        CHECK(cache.disk_full_entries() == 1 && cache.disk_delta_entries() == 1);
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sl"));
        const size_t c1_file = (size_t)std::filesystem::file_size(td.path + "/" + k1 + ".q4sld");
        CHECK(c1_file < slab_snapshot_cache_detail::snapshot_file_bytes(*c1));
        CHECK(cache.disk_delta_bytes() == c1_file);
        CHECK(cache.disk_bytes() == parent_file + c1_file);
        CHECK(cache.delta_disk_writes() == 1 && cache.full_disk_writes() == 1);
        const int fd = ::open((td.path + "/" + k1 + ".q4sld").c_str(), O_RDONLY);
        CHECK(fd >= 0);
        if (fd >= 0) {
            const auto h = read_q4_slab_delta_header_from_fd(fd, td.path + "/" + k1 + ".q4sld");
            ::close(fd);
            CHECK(h.parent_token_count == (uint32_t)tp.size());
            CHECK(h.shared_full_blocks == (uint32_t)(tp.size() / 1024));
            CHECK(h.chain_depth == 1);
            CHECK(sha256_hex(h.parent_key) == kp);
        }
        // Depth 2..4 chain (each step crosses a 1024-token boundary so the best parent is deeper).
        CHECK(cache.store(c2, true));
        CHECK(cache.store(c3, true));
        CHECK(cache.store(c4, true));
        CHECK(cache.disk_full_entries() == 1 && cache.disk_delta_entries() == 4);
        auto check_depth = [&](const std::string& k, uint32_t depth, const std::string& parent_k) {
            const std::string p = td.path + "/" + k + ".q4sld";
            if (!std::filesystem::exists(p)) return false;
            const int f = ::open(p.c_str(), O_RDONLY);
            if (f < 0) return false;
            const auto h = read_q4_slab_delta_header_from_fd(f, p);
            ::close(f);
            return h.chain_depth == depth && sha256_hex(h.parent_key) == parent_k;
        };
        CHECK(check_depth(k2, 2, k1));
        CHECK(check_depth(k3, 3, k2));
        CHECK(check_depth(k4, 4, k3));
    }
    // Restart: both layouts scanned; recursive parent disk load returns exact bytes.
    {
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 5);
        CHECK(cache.disk_full_entries() == 1 && cache.disk_delta_entries() == 4);
        cache.clear_memory();
        auto hit = cache.find_exact(t1);
        CHECK(hit && hit->tokens == t1 && hit->prefill_logits == c1->prefill_logits);
        CHECK(hit && hit->snap.ple_conv_ring == c1->snap.ple_conv_ring);
        CHECK(hit && hit->snap.S_state == c1->snap.S_state);
        CHECK(cache.memory_entries() == 1); // transient parent not inserted into RAM
        const auto same_cow = [&](const std::vector<Q4CowBuf>& a, const std::vector<Q4CowBuf>& b) {
            if (a.size() != b.size()) return false;
            for (size_t l = 0; l < a.size(); ++l) {
                if (a[l].block_bytes != b[l].block_bytes || a[l].total_bytes != b[l].total_bytes ||
                    a[l].blocks.size() != b[l].blocks.size()) return false;
                for (size_t i = 0; i < a[l].blocks.size(); ++i) {
                    if (a[l].blocks[i]->size() != b[l].blocks[i]->size() ||
                        std::memcmp(a[l].blocks[i]->data(), b[l].blocks[i]->data(),
                                    a[l].blocks[i]->size()) != 0) return false;
                }
            }
            return true;
        };
        CHECK(hit && same_cow(hit->snap.k_cache, c1->snap.k_cache));
        CHECK(hit && same_cow(hit->snap.v_cache, c1->snap.v_cache));
        CHECK(hit && same_cow(hit->snap.k_scale, c1->snap.k_scale));
        CHECK(hit && same_cow(hit->snap.v_scale, c1->snap.v_scale));
        CHECK(hit && same_cow(hit->snap.idx_k_pool, c1->snap.idx_k_pool));
        // Loading parent afterwards dedups blocks against resident child.
        auto ph = cache.find_exact(tp);
        CHECK(ph && ph->tokens == tp);
        CHECK(ph && hit && ph->snap.k_cache[0].blocks[0].get() ==
                  hit->snap.k_cache[0].blocks[0].get());
        // Depth-4 recursive load works and chains through all four delta files.
        cache.clear_memory();
        auto hit4 = cache.find_exact(t4);
        CHECK(hit4 && hit4->tokens == t4 && hit4->prefill_logits == c4->prefill_logits);
        CHECK(hit4 && same_cow(hit4->snap.idx_k_pool, c4->snap.idx_k_pool));
        CHECK(cache.memory_entries() == 1);
        // Resident grandparent fast path: load c1, then load c4 with c1 in RAM (depth 2/3 fds pinned).
        cache.clear_memory();
        auto hc1 = cache.find_exact(t1);
        CHECK(hc1 != nullptr);
        auto p4 = cache.preview_exact(t4);
        CHECK(p4.delta_layout() && p4.chain_depth == 4);
        auto ticket4 = cache.start_load(p4);
        auto loaded4 = ticket4.wait();
        CHECK(loaded4 && loaded4->tokens == t4);
        CHECK(hc1 && loaded4 && hc1->snap.k_cache[0].blocks[0].get() ==
                                  loaded4->snap.k_cache[0].blocks[0].get());
        CHECK(hc1 && loaded4 && hc1->snap.k_cache[0].blocks[2].get() ==
                                  loaded4->snap.k_cache[0].blocks[2].get());
    }
    // Resident parent fast path: corrupt parent on disk after it is resident in RAM; child delta load
    // must use the resident shared_ptr blocks without reading parent disk bytes.
    {
        TempDir rd;
        auto rcfg = delta_disk_cfg(rd.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(rcfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(c1, true));
        }
        const std::string parent_path = rd.path + "/" + kp + ".q4sl";
        Q4SlabSnapshotCache cache(rcfg);
        auto ph = cache.find_exact(tp);
        CHECK(ph && ph->tokens == tp);
        // Corrupt parent on disk after it is resident; child delta load must not read parent file.
        {
            std::ofstream bad(parent_path, std::ios::binary | std::ios::trunc);
            bad << "corrupt-parent-file";
        }
        auto ch = cache.find_exact(t1);
        CHECK(ch && ch->tokens == t1 && ch->prefill_logits == c1->prefill_logits);
        CHECK(ch && ph->snap.k_cache[0].blocks[0].get() == ch->snap.k_cache[0].blocks[0].get());
        CHECK(ch && ph->snap.k_cache[0].blocks[1].get() == ch->snap.k_cache[0].blocks[1].get());
        CHECK(ch && ph->snap.idx_k_pool[0].blocks[0].get() == ch->snap.idx_k_pool[0].blocks[0].get());
        CHECK(ch && ph->snap.k_cache[0].blocks.back().get() != ch->snap.k_cache[0].blocks.back().get());
        const size_t shared_bytes = (size_t)(tp.size() / 1024) *
            (parent->snap.k_cache[0].block_bytes + parent->snap.v_cache[0].block_bytes +
             parent->snap.k_scale[0].block_bytes + parent->snap.v_scale[0].block_bytes +
             parent->snap.idx_k_pool[0].block_bytes);
        const size_t expected = q4_slab_snapshot_cache_entry_bytes(*ph) +
                                q4_slab_snapshot_cache_entry_bytes(*ch) - shared_bytes;
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.memory_bytes() == expected);
        // With parent evicted from RAM the missing/corrupt disk parent fails closed.
        cache.clear_memory();
        CHECK(throws_containing([&] { (void)cache.find_exact(t1); }, "Fail-closed"));
    }
    // Chain depths 1..2 under max_depth=2 and fallback full when depth cap makes no deeper parent eligible.
    {
        TempDir cd;
        auto ccfg = delta_disk_cfg(cd.path, 4, ent * 2, 8, 64ULL << 20, true, 2);
        auto c3 = make_cow_snap(delta_tokens(5200, 100), 11);
        auto huge = make_cow_snap(delta_tokens(21000, 100), 11);
        const std::string kh = q4_slab_snapshot_cache_key_hex(huge->tokens);
        Q4SlabSnapshotCache cache(ccfg);
        CHECK(cache.store(parent, true)); // full root
        CHECK(cache.store(c1, true));     // delta depth 1
        CHECK(cache.store(c2, true));     // delta depth 2
        CHECK(cache.disk_delta_entries() == 2);
        CHECK(cache.store(c3, true));     // best parent c2 depth2 would exceed cap; c1 depth1 eligible (depth2)
        CHECK(cache.disk_delta_entries() == 3);
        const std::string k3 = q4_slab_snapshot_cache_key_hex(c3->tokens);
        CHECK(std::filesystem::exists(cd.path + "/" + k3 + ".q4sld"));
        const int fd = ::open((cd.path + "/" + k3 + ".q4sld").c_str(), O_RDONLY);
        CHECK(fd >= 0);
        if (fd >= 0) {
            const auto h = read_q4_slab_delta_header_from_fd(fd, cd.path + "/" + k3 + ".q4sld");
            ::close(fd);
            CHECK(h.chain_depth == 2);
            CHECK(sha256_hex(h.parent_key) == k1); // c1 as parent (c2 depth 2 rejected)
        }
        const uint64_t fb_before = cache.delta_fallbacks();
        CHECK(cache.store(huge, true)); // eligible ancestors fail savings threshold / depth cap -> full
        CHECK(std::filesystem::exists(cd.path + "/" + kh + ".q4sl"));
        CHECK(!std::filesystem::exists(cd.path + "/" + kh + ".q4sld"));
        CHECK(cache.delta_fallbacks() == fb_before + 1);
        // Restart verifies max_depth=2 chain validation and exact restore of depth-2 delta.
        Q4SlabSnapshotCache reopen(ccfg);
        CHECK(reopen.disk_delta_entries() == 3);
        auto hit3 = reopen.find_exact(c3->tokens);
        CHECK(hit3 && hit3->tokens == c3->tokens && hit3->prefill_logits == c3->prefill_logits);
        auto hit2 = reopen.find_exact(t2);
        CHECK(hit2 && hit2->tokens == t2);
    }
    (void)k2;
}

struct CondGate {
    std::mutex mu;
    std::condition_variable cv;
    bool armed = false;
    bool entered = false;
    bool released = true;
    void arm() {
        std::lock_guard<std::mutex> lk(mu);
        armed = true;
        entered = false;
        released = false;
    }
    void operator()() {
        std::unique_lock<std::mutex> lk(mu);
        if (!armed) return;
        armed = false;
        entered = true;
        cv.notify_all();
        cv.wait(lk, [&] { return released; });
    }
    void wait_entered() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return entered; });
    }
    void release() {
        std::lock_guard<std::mutex> lk(mu);
        released = true;
        cv.notify_all();
    }
};

void test_delta_disabled_and_startup_fail_closed() {
    const std::vector<int32_t> tp = delta_tokens(2050, 100);
    const std::vector<int32_t> t1 = delta_tokens(3100, 100);
    const std::vector<int32_t> t2 = delta_tokens(4150, 100);
    auto parent = make_cow_snap(tp, 11);
    auto c1 = make_cow_snap(t1, 11);
    auto c2 = make_cow_snap(t2, 11);
    const std::string kp = q4_slab_snapshot_cache_key_hex(tp);
    const std::string k1 = q4_slab_snapshot_cache_key_hex(t1);
    const std::string k2 = q4_slab_snapshot_cache_key_hex(t2);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*c1) * 4;

    // Delta off: legacy .q4sl only, .q4sld files ignored, legacy temp cleanup unchanged.
    {
        TempDir td;
        auto cfg = disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
            CHECK(cache.disk_entries() == 2);
            CHECK(cache.disk_full_entries() == 2 && cache.disk_delta_entries() == 0);
            CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
            CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sl"));
            CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
            CHECK(std::filesystem::file_size(td.path + "/" + k1 + ".q4sl") ==
                  slab_snapshot_cache_detail::snapshot_file_bytes(*c1));
            CHECK(cache.full_disk_writes() == 2 && cache.delta_disk_writes() == 0);
            CHECK(cache.disk_bytes() ==
                  std::filesystem::file_size(td.path + "/" + kp + ".q4sl") +
                  std::filesystem::file_size(td.path + "/" + k1 + ".q4sl"));
        }
        {
            std::ofstream(td.path + "/unknown.q4sld") << "opaque delta ignored";
            std::ofstream(td.path + "/" + k1 + ".q4sld.tmp.77") << "tmp ignored";
            std::ofstream(td.path + "/" + k1 + ".q4sl.tmp.77") << "tmp cleaned";
        }
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 2 && cache.disk_delta_entries() == 0);
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sl.tmp.77"));
        CHECK(std::filesystem::exists(td.path + "/unknown.q4sld"));
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sld.tmp.77"));
    }
    // A delta-enabled directory remains rollback-safe: delta-off scan sees only .q4sl parents,
    // ignores .q4sld children and does not delete them.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
            CHECK(cache.disk_delta_entries() == 1);
            CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        }
        auto off = disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true);
        Q4SlabSnapshotCache legacy(off);
        CHECK(legacy.disk_entries() == 1 && legacy.disk_delta_entries() == 0);
        CHECK(legacy.find_exact(tp) != nullptr);
        CHECK(legacy.find_exact(t1) == nullptr);
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
    }
    // Delta scan temp cleanup removes both .q4sl.tmp.* and .q4sld.tmp.*.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        save_q4_slab_snapshot(td.path + "/" + kp + ".q4sl", *parent);
        std::ofstream(td.path + "/" + k1 + ".q4sl.tmp.123") << "tmp";
        std::ofstream(td.path + "/" + k1 + ".q4sld.tmp.456") << "tmp";
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 1);
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sl.tmp.123"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld.tmp.456"));
    }
    // Missing parent (orphan delta) fails closed when delta is enabled.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
            CHECK(cache.disk_delta_entries() == 1);
        }
        std::filesystem::remove(td.path + "/" + kp + ".q4sl");
        CHECK(throws_containing([&] { Q4SlabSnapshotCache cache(cfg); }, "Fail-closed"));
    }
    // Startup max-depth limit is enforced fail-closed on existing chains.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
            CHECK(cache.store(c2, true));
            CHECK(cache.disk_delta_entries() == 2);
        }
        auto cfg1 = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 1);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache cache(cfg1); }, "depth"));
    }
    // Corrupt parent payload: metadata scan succeeds, recursive delta load fails closed on CRC.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
        }
        const std::string ppath = td.path + "/" + kp + ".q4sl";
        const std::streamoff off =
            (std::streamoff)(kQ4SlabSnapshotHeaderBytes + 8 + tp.size() * 4 + 8 + 1);
        {
            std::fstream fs(ppath, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(off);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x5A;
            fs.seekp(off);
            fs.write(&c, 1);
            fs.flush();
        }
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 2);
        CHECK(throws_containing([&] { (void)cache.find_exact(t1); }, "CRC"));
        CHECK(cache.memory_entries() == 0);
    }
    // Corrupt/tampered delta header with recomputed CRC fails closed at startup.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
        }
        const std::string cpath = td.path + "/" + k1 + ".q4sld";
        auto hdr = read_delta_header(cpath);
        for (size_t i = 0; i < 32; ++i) hdr[88 + i] = 0xAB;
        rewrite_delta_header_crc(cpath, hdr);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache cache(cfg); }, "Fail-closed"));
        // Restore valid header by re-saving child delta via a temporary valid directory seed.
        {
            TempDir seed;
            auto scfg = delta_disk_cfg(seed.path, 4, ent, 8, 64ULL << 20, true, 4);
            Q4SlabSnapshotCache sc(scfg);
            CHECK(sc.store(parent, true));
            CHECK(sc.store(c1, true));
            std::filesystem::copy_file(seed.path + "/" + k1 + ".q4sld", cpath,
                                       std::filesystem::copy_options::overwrite_existing);
        }
        auto hdr2 = read_delta_header(cpath);
        put_u32_le(hdr2, 136, 3); // depth 3 but parent is a full depth-0 entry
        rewrite_delta_header_crc(cpath, hdr2);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache cache(cfg); }, "Fail-closed"));
        // Self-parent key is rejected outright by the metadata scan.
        {
            TempDir seed;
            auto scfg = delta_disk_cfg(seed.path, 4, ent, 8, 64ULL << 20, true, 4);
            Q4SlabSnapshotCache sc(scfg);
            CHECK(sc.store(parent, true));
            CHECK(sc.store(c1, true));
            std::filesystem::copy_file(seed.path + "/" + k1 + ".q4sld", cpath,
                                       std::filesystem::copy_options::overwrite_existing);
        }
        auto hdr3 = read_delta_header(cpath);
        const Sha256Digest self_key = q4_slab_snapshot_cache_key(t1);
        std::memcpy(hdr3.data() + 88, self_key.data(), self_key.size());
        rewrite_delta_header_crc(cpath, hdr3);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache cache(cfg); }, "parent key equals own key"));
    }
    // Header CRC corruption of a delta file fails closed at startup scan.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
        }
        const std::string cpath = td.path + "/" + k1 + ".q4sld";
        auto hdr = read_delta_header(cpath);
        hdr[20] ^= 0x01;
        std::fstream out(cpath, std::ios::in | std::ios::out | std::ios::binary);
        out.seekp(0);
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize)hdr.size());
        out.flush();
        CHECK(throws_containing([&] { Q4SlabSnapshotCache cache(cfg); }, "header CRC"));
    }
    // Duplicate key across layouts fails closed at startup.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
        }
        save_q4_slab_snapshot(td.path + "/" + k1 + ".q4sl", *c1);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache cache(cfg); }, "duplicate"));
    }
    // Pinned base is always full; unpinned final snapshot can be a delta child of it.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        cfg.system_map = 1;
        cfg.max_m1_suffix = 1536;
        const std::vector<int32_t> bt = delta_tokens(2112, 500);
        const std::vector<int32_t> ft = delta_tokens(2400, 500);
        auto base = make_cow_snap(bt, 7, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        base->pinned_base = true;
        auto final_snap = make_cow_snap(ft, 7, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        const std::string kb = q4_slab_snapshot_cache_key_hex(bt);
        const std::string kf = q4_slab_snapshot_cache_key_hex(ft);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(base, true));
            CHECK(cache.disk_full_entries() == 1 && cache.disk_delta_entries() == 0);
            CHECK(std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
            CHECK(cache.disk_pinned_entries() == 1);
            CHECK(cache.store(final_snap, true));
            CHECK(cache.disk_full_entries() == 1 && cache.disk_delta_entries() == 1);
            CHECK(std::filesystem::exists(td.path + "/" + kf + ".q4sld"));
            const int fd = ::open((td.path + "/" + kf + ".q4sld").c_str(), O_RDONLY);
            CHECK(fd >= 0);
            if (fd >= 0) {
                const auto h = read_q4_slab_delta_header_from_fd(fd, td.path + "/" + kf + ".q4sld");
                ::close(fd);
                CHECK(h.parent_pinned_base && h.parent_origin == Q4SlabSnapshotOrigin::PrefillBatched);
                CHECK(h.parent_prefill_split == 2112 && h.parent_token_count == 2112);
                CHECK(h.shared_full_blocks == 2 && h.chain_depth == 1);
                CHECK(sha256_hex(h.parent_key) == kb);
            }
        }
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.disk_entries() == 2 && cache.disk_delta_entries() == 1);
            CHECK(cache.disk_pinned_entries() == 1);
            auto hit = cache.find_exact(ft);
            CHECK(hit && hit->tokens == ft && hit->origin == Q4SlabSnapshotOrigin::PrefillBatched &&
                  hit->prefill_split == 2112 && !hit->pinned_base);
            CHECK(hit && hit->prefill_logits == final_snap->prefill_logits);
            auto bh = cache.find_exact(bt);
            CHECK(bh && bh->pinned_base && bh->prefill_split == 2112 && cache.pinned_entries() == 1);
        }
    }
    // Origin/prefill_split/geometry incompatibility falls back to full; origin1 chains work.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent * 2, 16, 128ULL << 20, true, 4);
        auto parent0 = make_cow_snap(tp, 11, Q4SlabSnapshotOrigin::PrefillBatched, 0);
        auto child1 = make_cow_snap(t1, 11, Q4SlabSnapshotOrigin::SlabSerial, 0);
        auto p1 = make_cow_snap(tp, 11, Q4SlabSnapshotOrigin::SlabSerial, 0);
        auto c1o1 = make_cow_snap(t1, 11, Q4SlabSnapshotOrigin::SlabSerial, 0);
        auto split_child = make_cow_snap(t1, 11, Q4SlabSnapshotOrigin::PrefillBatched, 64);
        auto geom_child = make_cow_snap(t1, 11, Q4SlabSnapshotOrigin::PrefillBatched, 0);
        geom_child->hidden_size = 16;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent0, true));
        CHECK(cache.store(child1, true)); // origin mismatch -> full
        const std::string kco = q4_slab_snapshot_cache_key_hex_for_origin(
            t1, Q4SlabSnapshotOrigin::SlabSerial);
        CHECK(std::filesystem::exists(td.path + "/" + kco + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + kco + ".q4sld"));
        CHECK(cache.store(p1, true)); // origin1 base full
        const std::string kp1 = q4_slab_snapshot_cache_key_hex_for_origin(
            tp, Q4SlabSnapshotOrigin::SlabSerial);
        CHECK(std::filesystem::exists(td.path + "/" + kp1 + ".q4sl"));
        // storing origin1 c1 again replaces same key: now delta from p1
        CHECK(cache.store(c1o1, true));
        CHECK(std::filesystem::exists(td.path + "/" + kco + ".q4sld"));
        CHECK(!std::filesystem::exists(td.path + "/" + kco + ".q4sl"));
        const std::string ks = q4_slab_snapshot_cache_key_hex_for_origin(
            split_child->tokens, Q4SlabSnapshotOrigin::PrefillBatched);
        CHECK(cache.store(split_child, true)); // split mismatch vs parent0 (split0) -> full
        CHECK(std::filesystem::exists(td.path + "/" + ks + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + ks + ".q4sld"));
        auto kg_snap = std::make_shared<Q4SlabSnapshot>(*geom_child);
        const std::string kg = q4_slab_snapshot_cache_key_hex_for_origin(
            geom_child->tokens, geom_child->origin);
        CHECK(cache.store(kg_snap, true)); // geometry mismatch -> full
        CHECK(std::filesystem::exists(td.path + "/" + kg + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + kg + ".q4sld"));
        // Exact delta load of origin1 child works across restart.
        Q4SlabSnapshotCache reopen(cfg);
        auto hit = reopen.find_exact(t1);
        CHECK(hit != nullptr);
        Q4SlabSnapshotCache::PrefixMatch m;
        const auto probe = delta_tokens(3200, 100);
        reopen.clear_memory();
        m = reopen.find_longest_prefix(probe.data(), (int)probe.size(), 1);
        CHECK(m.snapshot != nullptr && m.prefix_len == (int)t1.size());
    }
}

void test_delta_eviction_replacement_and_budget() {
    const std::vector<int32_t> tp = delta_tokens(2050, 100);
    const std::vector<int32_t> t1 = delta_tokens(3100, 100);
    const std::vector<int32_t> t2 = delta_tokens(4150, 100);
    auto parent = make_cow_snap(tp, 11);
    auto c1 = make_cow_snap(t1, 11);
    auto c2 = make_cow_snap(t2, 11);
    const std::string kp = q4_slab_snapshot_cache_key_hex(tp);
    const std::string k1 = q4_slab_snapshot_cache_key_hex(t1);
    const std::string k2 = q4_slab_snapshot_cache_key_hex(t2);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*parent) * 4;
    const std::vector<int32_t> tu = {901, 902, 903, 904, 905};
    auto unrelated = make_snap(tu, 33);

    // Leaf-first eviction: a non-leaf parent (even older LRU) is never directly evicted.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 2, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        CHECK(cache.store(c1, true));
        CHECK(cache.disk_entries() == 2 && cache.disk_delta_entries() == 1);
        // Touch parent so child is LRU, then also check parent-newer untouched.
        CHECK(cache.find_exact(tp) != nullptr);
        CHECK(cache.store(unrelated, true));
        CHECK(cache.disk_entries() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(cache.disk_delta_entries() == 0 && cache.disk_full_entries() == 2);
        CHECK(cache.disk_bytes() == std::filesystem::file_size(td.path + "/" + kp + ".q4sl") +
                                    std::filesystem::file_size(td.path + "/" +
                                                               q4_slab_snapshot_cache_key_hex(tu) +
                                                               ".q4sl"));
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2);
        CHECK(reopen.find_exact(tp) != nullptr);
        CHECK(reopen.find_exact(t1) == nullptr);
    }
    // Budget counts physical delta bytes (not full logical size); a delta fits a tight byte budget.
    {
        TempDir td;
        auto tmpcfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache probe(tmpcfg);
            CHECK(probe.store(parent, true));
            CHECK(probe.store(c1, true));
        }
        const size_t pfile = std::filesystem::file_size(td.path + "/" + kp + ".q4sl");
        const size_t cfile = std::filesystem::file_size(td.path + "/" + k1 + ".q4sld");
        const size_t full_child = slab_snapshot_cache_detail::snapshot_file_bytes(*c1);
        CHECK(cfile < full_child);
        TempDir bd;
        auto cfg = delta_disk_cfg(bd.path, 4, ent, 8, pfile + cfile, true, 4);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        CHECK(cache.store(c1, true));
        CHECK(cache.disk_entries() == 2);
        CHECK(cache.disk_bytes() == pfile + cfile);
        CHECK(cache.disk_bytes() < pfile + full_child);
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2 && reopen.disk_delta_entries() == 1);
        CHECK(reopen.find_exact(t1) != nullptr);
    }
    // Pinned base protection: unpinned delta leaf is evicted first; pinned non-leaf base retained.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 2, 64ULL << 20, true, 4);
        cfg.system_map = 1;
        cfg.max_m1_suffix = 1536;
        const std::vector<int32_t> bt = delta_tokens(2112, 500);
        const std::vector<int32_t> ft = delta_tokens(2400, 500);
        auto base = make_cow_snap(bt, 7, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        base->pinned_base = true;
        auto final_snap = make_cow_snap(ft, 7, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        const std::string kb = q4_slab_snapshot_cache_key_hex(bt);
        const std::string kf = q4_slab_snapshot_cache_key_hex(ft);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(base, true));
        CHECK(cache.store(final_snap, true));
        CHECK(cache.disk_entries() == 2 && cache.disk_pinned_entries() == 1);
        CHECK(cache.store(unrelated, true));
        CHECK(cache.disk_entries() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + kf + ".q4sld"));
        CHECK(cache.disk_pinned_entries() == 1);
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2 && reopen.disk_pinned_entries() == 1);
        CHECK(reopen.find_exact(bt) != nullptr);
    }
    // Replacement of a key with children cascades descendants first; no orphan/dangling parent.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        auto parent_new = make_cow_snap(tp, 22);
        {
            Q4SlabSnapshotCache cache(cfg);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
            CHECK(cache.disk_entries() == 2 && cache.disk_delta_entries() == 1);
            CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
            CHECK(cache.store(parent_new, true)); // same key, different state/logits
            CHECK(cache.disk_entries() == 1 && cache.disk_delta_entries() == 0);
            CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
            CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
            CHECK(cache.disk_bytes() ==
                  slab_snapshot_cache_detail::snapshot_file_bytes(*parent_new));
        }
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 1);
        reopen.clear_memory();
        auto hit = reopen.find_exact(tp);
        CHECK(hit && hit->prefill_logits == parent_new->prefill_logits);
        CHECK(reopen.find_exact(t1) == nullptr);
    }
    // Replacement can swap layouts: child written full first, then delta once a parent is committed;
    // the old .q4sl file is unlinked and the catalog contains exactly one layout file per key.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(c1, true)); // no parent yet -> full
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sl"));
        CHECK(cache.disk_full_entries() == 1 && cache.disk_delta_entries() == 0);
        CHECK(cache.store(parent, true));
        CHECK(cache.disk_full_entries() == 2 && cache.disk_delta_entries() == 0);
        CHECK(cache.store(c1, true)); // now delta from parent replaces full
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sl"));
        CHECK(cache.disk_entries() == 2 && cache.disk_full_entries() == 1 &&
              cache.disk_delta_entries() == 1);
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2 && reopen.disk_delta_entries() == 1);
        auto hit = reopen.find_exact(t1);
        CHECK(hit && hit->tokens == t1 && hit->prefill_logits == c1->prefill_logits);
    }
    // Tight entry budget at startup cascades leaf evictions safely without leaving orphans.
    {
        TempDir td;
        auto big = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache cache(big);
            CHECK(cache.store(parent, true));
            CHECK(cache.store(c1, true));
            CHECK(cache.store(c2, true));
            CHECK(cache.disk_entries() == 3 && cache.disk_delta_entries() == 2);
        }
        auto tight = delta_disk_cfg(td.path, 4, ent, 1, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache cache(tight);
        CHECK(cache.disk_entries() == 1 && cache.disk_delta_entries() == 0);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(!std::filesystem::exists(td.path + "/" + k2 + ".q4sld"));
        Q4SlabSnapshotCache reopen(tight);
        CHECK(reopen.disk_entries() == 1);
        auto hit = reopen.find_exact(tp);
        CHECK(hit && hit->tokens == tp && hit->prefill_logits == parent->prefill_logits);
    }
}

void test_delta_async_parent_protection_and_failures() {
    const std::vector<int32_t> tp = delta_tokens(2050, 100);
    const std::vector<int32_t> t1 = delta_tokens(3100, 100);
    const std::vector<int32_t> t2 = delta_tokens(4150, 100);
    auto parent = make_cow_snap(tp, 11);
    auto c1 = make_cow_snap(t1, 11);
    auto c2 = make_cow_snap(t2, 11);
    const std::string kp = q4_slab_snapshot_cache_key_hex(tp);
    const std::string k1 = q4_slab_snapshot_cache_key_hex(t1);
    const std::string k2 = q4_slab_snapshot_cache_key_hex(t2);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*c1) * 4;
    const std::vector<int32_t> tu = {911, 912, 913, 914};
    auto unrelated = make_snap(tu, 44);
    const std::string ku = q4_slab_snapshot_cache_key_hex(tu);

    // Parent protection while child async write is in flight; pending job overwrite/cascade safe.
    {
        TempDir td;
        auto gate = std::make_shared<CondGate>();
        auto cfg = delta_disk_cfg(td.path, 4, ent, 2, 64ULL << 20, false, 4);
        cfg.disk_write_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        cache.flush_disk();
        CHECK(cache.disk_entries() == 1 && cache.disk_delta_entries() == 0);
        gate->arm();
        CHECK(cache.store(c1, true));
        gate->wait_entered();
        // While child delta is writing (parent protected), queue unrelated pending write.
        CHECK(cache.store(unrelated, true));
        gate->release();
        cache.flush_disk();
        // After both writes: parent non-leaf was protected, leaf child evicted for unrelated.
        CHECK(cache.disk_entries() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + ku + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(cache.disk_delta_entries() == 0 && cache.disk_full_entries() == 2);
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2);
        CHECK(reopen.find_exact(tp) != nullptr);
        CHECK(reopen.find_exact(tu) != nullptr);
    }
    // Two sibling deltas queued while worker gated keep parent protected; both commit.
    {
        TempDir td;
        auto gate = std::make_shared<CondGate>();
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, false, 4);
        cfg.disk_write_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        cache.flush_disk();
        auto c1b = make_cow_snap(delta_tokens(3200, 100), 11);
        const std::string k1b = q4_slab_snapshot_cache_key_hex(c1b->tokens);
        gate->arm();
        CHECK(cache.store(c1, true));
        gate->wait_entered();
        CHECK(cache.store(c1b, true)); // pending while worker writing c1; parent protection count 2
        gate->release();
        cache.flush_disk();
        CHECK(cache.disk_entries() == 3 && cache.disk_delta_entries() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(std::filesystem::exists(td.path + "/" + k1b + ".q4sld"));
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 3 && reopen.disk_delta_entries() == 2);
        auto h1 = reopen.find_exact(t1);
        CHECK(h1 && h1->tokens == t1);
        reopen.clear_memory();
        auto h2 = reopen.find_exact(c1b->tokens);
        CHECK(h2 && h2->tokens == c1b->tokens);
    }
    // Pending delta job protection is released when the pending slot is overwritten by a
    // replacement of the parent; the discarded child is never written, replacement commits.
    {
        TempDir td;
        auto gate = std::make_shared<CondGate>();
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, false, 4);
        cfg.disk_write_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        cache.flush_disk();
        auto parent_new = make_cow_snap(tp, 22);
        gate->arm();
        CHECK(cache.store(unrelated, true)); // worker busy with unrelated, gated in hook
        gate->wait_entered();
        CHECK(cache.store(c1, true)); // pending delta protects parent
        CHECK(cache.store(parent_new, true)); // pending overwrite releases child's parent protection
        gate->release();
        cache.flush_disk();
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(cache.disk_delta_entries() == 0);
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2);
        reopen.clear_memory();
        auto hit = reopen.find_exact(tp);
        CHECK(hit && hit->prefill_logits == parent_new->prefill_logits);
        CHECK(reopen.find_exact(t1) == nullptr);
    }
    // Parent must be committed in disk catalog, not merely pending: a child stored while the parent
    // async write is blocked in flight falls back to a full .q4sl.
    {
        TempDir td;
        auto gate = std::make_shared<CondGate>();
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, false, 4);
        cfg.disk_write_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache cache(cfg);
        gate->arm();
        CHECK(cache.store(parent, true));
        gate->wait_entered();
        CHECK(cache.disk_entries() == 0); // parent not committed yet
        CHECK(cache.store(c1, true));
        gate->release();
        cache.flush_disk();
        CHECK(cache.disk_entries() == 2);
        CHECK(cache.disk_delta_entries() == 0 && cache.disk_full_entries() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2 && reopen.disk_delta_entries() == 0);
    }
    // Async delta write failure registers no catalog state and leaves no temp/orphan.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, false, 4);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        cache.flush_disk();
        CHECK(::mkdir((td.path + "/" + k1 + ".q4sld").c_str(), 0755) == 0);
        CHECK(cache.store(c1, true));
        cache.flush_disk();
        CHECK(cache.disk_entries() == 1 && cache.disk_delta_entries() == 0);
        CHECK(cache.disk_bytes() ==
              std::filesystem::file_size(td.path + "/" + kp + ".q4sl"));
        int tmp_count = 0;
        for (const auto& e : std::filesystem::directory_iterator(td.path)) {
            if (e.path().filename().string().find(".tmp.") != std::string::npos) ++tmp_count;
        }
        CHECK(tmp_count == 0);
        std::filesystem::remove(td.path + "/" + k1 + ".q4sld"); // remove the blocking directory
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 1);
    }
    // Sync delta write failure throws fail-closed, leaves no catalog/temp state.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        CHECK(::mkdir((td.path + "/" + k1 + ".q4sld").c_str(), 0755) == 0);
        CHECK(throws_containing([&] { cache.store(c1, true); }, "Fail-closed"));
        CHECK(cache.disk_entries() == 1 && cache.disk_delta_entries() == 0);
        CHECK(cache.disk_bytes() == std::filesystem::file_size(td.path + "/" + kp + ".q4sl"));
    }
    (void)k2;
}

void test_delta_unchanged_rewrite_preserves_descendants() {
    const std::vector<int32_t> tp = delta_tokens(2050, 100);
    const std::vector<int32_t> t1 = delta_tokens(3100, 100);
    const std::vector<int32_t> t2 = delta_tokens(4150, 100);
    const auto origin = Q4SlabSnapshotOrigin::SlabSerial;
    auto parent = make_cow_snap(tp, 11, origin);
    auto child = make_cow_snap(t1, 11, origin);
    auto grand = make_cow_snap(t2, 11, origin);
    const std::string kp = q4_slab_snapshot_cache_key_hex_for_origin(tp, origin);
    const std::string k1 = q4_slab_snapshot_cache_key_hex_for_origin(t1, origin);
    const std::string k2 = q4_slab_snapshot_cache_key_hex_for_origin(t2, origin);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*grand) * 8;

    const auto inode_of = [](const std::string& path) {
        struct stat st {};
        if (::stat(path.c_str(), &st) != 0) return static_cast<uint64_t>(0);
        return static_cast<uint64_t>(st.st_ino);
    };
    const auto flip_last_byte = [](const std::string& path) {
        std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekg(-1, std::ios::end);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x5A;
        fs.seekp(-1, std::ios::end);
        fs.write(&c, 1);
        fs.flush();
    };

    // Exact-hit post-decode identity: storing a fresh copy of an unchanged full parent or delta
    // child must skip the disk rewrite and keep all descendants (including under tight byte budget).
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        CHECK(cache.store(child, true));
        CHECK(cache.store(grand, true));
        CHECK(cache.disk_entries() == 3 && cache.disk_full_entries() == 1 &&
              cache.disk_delta_entries() == 2);
        CHECK(cache.full_disk_writes() == 1 && cache.delta_disk_writes() == 2);
        const uint64_t fallbacks_before = cache.delta_fallbacks();
        const std::string ppath = td.path + "/" + kp + ".q4sl";
        const std::string cpath = td.path + "/" + k1 + ".q4sld";
        const std::string gpath = td.path + "/" + k2 + ".q4sld";
        const uint64_t pino = inode_of(ppath);
        const uint64_t cino = inode_of(cpath);
        const uint64_t gino = inode_of(gpath);
        CHECK(pino != 0 && cino != 0 && gino != 0);
        const uint64_t bytes_before = cache.disk_bytes();

        auto parent_same = make_cow_snap(tp, 11, origin);
        CHECK(cache.store(parent_same, true));
        CHECK(cache.unchanged_disk_skips() == 1);
        CHECK(cache.disk_entries() == 3 && cache.disk_full_entries() == 1 &&
              cache.disk_delta_entries() == 2);
        CHECK(cache.full_disk_writes() == 1 && cache.delta_disk_writes() == 2);
        CHECK(cache.delta_fallbacks() == fallbacks_before);
        CHECK(cache.disk_bytes() == bytes_before);
        CHECK(std::filesystem::exists(ppath) && std::filesystem::exists(cpath) &&
              std::filesystem::exists(gpath));
        CHECK(inode_of(ppath) == pino);
        CHECK(inode_of(cpath) == cino);
        CHECK(inode_of(gpath) == gino);

        auto child_same = make_cow_snap(t1, 11, origin);
        CHECK(cache.store(child_same, true));
        CHECK(cache.unchanged_disk_skips() == 2);
        CHECK(cache.disk_entries() == 3 && cache.disk_delta_entries() == 2);
        CHECK(cache.delta_disk_writes() == 2);
        CHECK(inode_of(cpath) == cino);
        CHECK(std::filesystem::exists(gpath));

        // RAM mirror parity: re-storing the parent into RAM must keep child/grandchild disk loads
        // valid via the resident-parent fast path and COW-shared (no stale blocks or lost entries).
        cache.clear_memory();
        auto parent_re = make_cow_snap(tp, 11, origin);
        CHECK(cache.store(parent_re, true));
        CHECK(cache.unchanged_disk_skips() == 3);
        CHECK(cache.memory_entries() == 1);
        auto h2 = cache.find_exact(t2);
        CHECK(h2 && h2->tokens == t2 && h2->prefill_logits == grand->prefill_logits);
        auto h1 = cache.find_exact(t1);
        CHECK(h1 && h1->tokens == t1 && h1->prefill_logits == child->prefill_logits);
        CHECK(h2 && h2->snap.k_cache[0].blocks[0].get() ==
                        parent_re->snap.k_cache[0].blocks[0].get());
        CHECK(h1 && h1->snap.k_cache[0].blocks[0].get() ==
                        parent_re->snap.k_cache[0].blocks[0].get());
        CHECK(cache.find_exact(tp) != nullptr);
    }
    // Restart after unchanged rewrite: both delta descendants remain loadable byte-exact.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(child, true));
            CHECK(seed.store(grand, true));
            CHECK(seed.store(make_cow_snap(tp, 11, origin), true));
            CHECK(seed.store(make_cow_snap(t1, 11, origin), true));
            CHECK(seed.unchanged_disk_skips() == 2);
        }
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 3 && cache.disk_full_entries() == 1 &&
              cache.disk_delta_entries() == 2);
        auto hg = cache.find_exact(t2);
        CHECK(hg && hg->tokens == t2 && hg->prefill_logits == grand->prefill_logits);
        CHECK(hg && hg->snap.k_cache[0].total_bytes == grand->snap.k_cache[0].total_bytes &&
              hg->snap.idx_k_pool[0].total_bytes == grand->snap.idx_k_pool[0].total_bytes);
        cache.clear_memory();
        auto hc = cache.find_exact(t1);
        CHECK(hc && hc->tokens == t1 && hc->prefill_logits == child->prefill_logits);
        cache.clear_memory();
        auto hp = cache.find_exact(tp);
        CHECK(hp && hp->tokens == tp && hp->prefill_logits == parent->prefill_logits);
    }
    // Different content under the same key must still replace and cascade (no stale child).
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        CHECK(cache.store(child, true));
        CHECK(cache.store(grand, true));
        auto parent_diff = make_cow_snap(tp, 12, origin);
        CHECK(cache.store(parent_diff, true));
        CHECK(cache.unchanged_disk_skips() == 0);
        CHECK(cache.disk_entries() == 1 && cache.disk_full_entries() == 1 &&
              cache.disk_delta_entries() == 0);
        CHECK(cache.full_disk_writes() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(!std::filesystem::exists(td.path + "/" + k2 + ".q4sld"));
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 1 && reopen.disk_delta_entries() == 0);
        auto hit = reopen.find_exact(tp);
        CHECK(hit && hit->prefill_logits == parent_diff->prefill_logits);
        CHECK(reopen.find_exact(t1) == nullptr);
    }
    // Corrupt child delta payload after a skip: fail closed on load, parent remains usable.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(child, true));
            CHECK(seed.store(grand, true));
            CHECK(seed.store(make_cow_snap(tp, 11, origin), true));
            CHECK(seed.store(make_cow_snap(t1, 11, origin), true));
            CHECK(seed.unchanged_disk_skips() == 2);
        }
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 3 && cache.disk_delta_entries() == 2);
        flip_last_byte(td.path + "/" + k1 + ".q4sld");
        CHECK(throws_containing([&] { (void)cache.find_exact(t1); }, "CRC"));
        CHECK(throws_containing([&] { (void)cache.find_exact(t2); }, "CRC"));
        auto hp = cache.find_exact(tp);
        CHECK(hp && hp->tokens == tp && hp->prefill_logits == parent->prefill_logits);
    }
    // Async path: identity scan runs outside the mutex, skip releases parent protection, and a
    // later changed parent still commits (cascade works, no stuck protect_counts_).
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, false, 4);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(parent, true));
        cache.flush_disk();
        CHECK(cache.store(child, true));
        cache.flush_disk();
        CHECK(cache.store(grand, true));
        cache.flush_disk();
        CHECK(cache.disk_entries() == 3 && cache.disk_delta_entries() == 2);
        CHECK(cache.store(make_cow_snap(tp, 11, origin), true));
        cache.flush_disk();
        CHECK(cache.unchanged_disk_skips() == 1);
        CHECK(cache.disk_entries() == 3 && cache.disk_delta_entries() == 2);
        CHECK(cache.store(make_cow_snap(t1, 11, origin), true));
        cache.flush_disk();
        CHECK(cache.unchanged_disk_skips() == 2);
        CHECK(cache.disk_entries() == 3 && cache.disk_delta_entries() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(std::filesystem::exists(td.path + "/" + k2 + ".q4sld"));
        auto parent_diff = make_cow_snap(tp, 12, origin);
        CHECK(cache.store(parent_diff, true));
        cache.flush_disk();
        CHECK(cache.disk_entries() == 1 && cache.disk_delta_entries() == 0);
        CHECK(cache.full_disk_writes() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(!std::filesystem::exists(td.path + "/" + k2 + ".q4sld"));
    }
}

void test_delta_unchanged_rewrite_system_base_and_eviction() {
    const std::vector<int32_t> bt = delta_tokens(2112, 500);
    const std::vector<int32_t> ft = delta_tokens(2400, 500);
    auto base = make_cow_snap(bt, 7, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
    base->pinned_base = true;
    auto final_snap = make_cow_snap(ft, 7, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
    const std::string kb = q4_slab_snapshot_cache_key_hex(bt);
    const std::string kf = q4_slab_snapshot_cache_key_hex(ft);
    const size_t ent = std::max(q4_slab_snapshot_cache_entry_bytes(*base),
                                q4_slab_snapshot_cache_entry_bytes(*final_snap)) * 4;

    // Pinned system base + delta child: unchanged base rewrite keeps pin, child and delta writes.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        cfg.system_map = 1;
        cfg.max_m1_suffix = 1536;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(base, true));
        CHECK(cache.store(final_snap, true));
        CHECK(cache.disk_entries() == 2 && cache.disk_full_entries() == 1 &&
              cache.disk_delta_entries() == 1 && cache.disk_pinned_entries() == 1);
        CHECK(cache.full_disk_writes() == 1 && cache.delta_disk_writes() == 1);
        auto base_same = make_cow_snap(bt, 7, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        base_same->pinned_base = true;
        CHECK(cache.store(base_same, true));
        CHECK(cache.unchanged_disk_skips() == 1);
        CHECK(cache.disk_entries() == 2 && cache.disk_delta_entries() == 1 &&
              cache.disk_pinned_entries() == 1);
        CHECK(cache.full_disk_writes() == 1 && cache.delta_disk_writes() == 1);
        CHECK(cache.pinned_entries() == 1);
        CHECK(std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kf + ".q4sld"));
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2 && reopen.disk_delta_entries() == 1 &&
              reopen.disk_pinned_entries() == 1);
        auto hf = reopen.find_exact(ft);
        CHECK(hf && hf->tokens == ft && hf->prefill_logits == final_snap->prefill_logits);
    }
    // Tight physical byte budget equal to parent+child: unchanged skip must not evict the leaf.
    {
        TempDir td;
        auto probe_cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        probe_cfg.system_map = 1;
        probe_cfg.max_m1_suffix = 1536;
        {
            Q4SlabSnapshotCache probe(probe_cfg);
            CHECK(probe.store(base, true));
            CHECK(probe.store(final_snap, true));
        }
        const std::string bpath = td.path + "/" + kb + ".q4sl";
        const std::string fpath = td.path + "/" + kf + ".q4sld";
        const size_t pfile = std::filesystem::file_size(bpath);
        const size_t cfile = std::filesystem::file_size(fpath);
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, pfile + cfile, true, 4);
        cfg.system_map = 1;
        cfg.max_m1_suffix = 1536;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 2 && cache.disk_delta_entries() == 1);
        CHECK(cache.disk_bytes() == pfile + cfile);
        auto base_same = make_cow_snap(bt, 7, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        base_same->pinned_base = true;
        CHECK(cache.store(base_same, true));
        CHECK(cache.unchanged_disk_skips() == 1);
        CHECK(cache.disk_entries() == 2 && cache.disk_delta_entries() == 1);
        CHECK(cache.disk_pinned_entries() == 1);
        CHECK(cache.disk_bytes() == pfile + cfile);
        CHECK(std::filesystem::exists(bpath) && std::filesystem::exists(fpath));
        // A later unrelated store still evicts the unpinned leaf first; pinned base survives.
        const std::vector<int32_t> ut = {901, 902, 903, 904, 905};
        auto unrelated = make_snap(ut, 33);
        CHECK(cache.store(unrelated, true));
        CHECK(cache.disk_entries() == 2 && cache.disk_delta_entries() == 0);
        CHECK(cache.disk_pinned_entries() == 1);
        CHECK(std::filesystem::exists(bpath));
        CHECK(!std::filesystem::exists(fpath));
        CHECK(std::filesystem::exists(td.path + "/" +
                                      q4_slab_snapshot_cache_key_hex(ut) + ".q4sl"));
    }
}

void test_delta_preview_ticket_overlap() {
    const std::vector<int32_t> tp = delta_tokens(2050, 100);
    const std::vector<int32_t> t1 = delta_tokens(3100, 100);
    auto parent = make_cow_snap(tp, 11);
    auto c1 = make_cow_snap(t1, 11);
    const std::string kp = q4_slab_snapshot_cache_key_hex(tp);
    const std::string k1 = q4_slab_snapshot_cache_key_hex(t1);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*c1) * 4;

    // Preview/ticket for a delta: recursive parent load when parent is not resident; idempotent wait.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(c1, true));
        }
        Q4SlabSnapshotCache cache(cfg);
        auto p = cache.preview_exact(t1);
        CHECK(p.matched() && p.has_disk_match() && p.has_open_fd() && p.delta_layout());
        CHECK(p.tokens == t1 && p.key_hex == k1 && p.filename == k1 + ".q4sld");
        CHECK(p.parent_key == kp && p.chain_depth == 1 && p.shared_full_blocks == 2);
        CHECK(p.origin == Q4SlabSnapshotOrigin::PrefillBatched && p.prefill_split == 0 &&
              !p.pinned_base);
        CHECK(cache.memory_entries() == 0);
        auto ticket = cache.start_load(p);
        CHECK(ticket.valid() && ticket.info().layout == slab_snapshot_cache_detail::DiskLayout::Delta);
        CHECK(ticket.info().parent_key == kp && ticket.info().chain_depth == 1);
        auto snap = ticket.wait();
        CHECK(snap && snap->tokens == t1 && snap->prefill_logits == c1->prefill_logits);
        CHECK(cache.memory_entries() == 1);
        CHECK(cache.memory_bytes() == q4_slab_snapshot_cache_entry_bytes(*snap));
        auto snap2 = ticket.wait();
        CHECK(snap2.get() == snap.get());
        CHECK(cache.memory_entries() == 1);
    }
    // Parent resident fast path through preview/ticket shares prefix block pointers.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(c1, true));
        }
        Q4SlabSnapshotCache cache(cfg);
        auto ph = cache.find_exact(tp);
        CHECK(ph != nullptr);
        auto p = cache.preview_exact(t1);
        CHECK(p.delta_layout() && p.parent_key == kp);
        auto t = cache.start_load(p);
        auto ch = t.wait();
        CHECK(ch && ch->tokens == t1 && ph->snap.k_cache[0].blocks[0].get() ==
                                            ch->snap.k_cache[0].blocks[0].get());
        CHECK(ph->snap.v_cache[0].blocks[1].get() == ch->snap.v_cache[0].blocks[1].get());
        CHECK(ph->snap.k_cache[0].blocks.back().get() != ch->snap.k_cache[0].blocks.back().get());
        CHECK(cache.memory_entries() == 2);
    }
    // Corrupt delta payload CRC fails closed on wait() and leaves memory untouched.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(c1, true));
        }
        const std::string cpath = td.path + "/" + k1 + ".q4sld";
        {
            std::fstream fs(cpath, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg((std::streamoff)(kQ4SlabDeltaHeaderBytes + 8 + t1.size() * 4 + 12));
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x33;
            fs.seekp((std::streamoff)(kQ4SlabDeltaHeaderBytes + 8 + t1.size() * 4 + 12));
            fs.write(&c, 1);
            fs.flush();
        }
        Q4SlabSnapshotCache cache(cfg);
        auto p = cache.preview_exact(t1);
        CHECK(p.has_disk_match() && p.has_open_fd());
        auto t = cache.start_load(p);
        CHECK(throws_containing([&] { (void)t.wait(); }, "CRC"));
        CHECK(cache.memory_entries() == 0 && cache.memory_bytes() == 0);
    }
    // Previewed inode fd race safety: unlink/replace child after preview still loads pinned bytes;
    // recursive parent fd opened in start_load remains valid even if parent is unlinked while gated.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(c1, true));
        }
        auto gate = std::make_shared<CondGate>();
        cfg.disk_load_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache cache(cfg);
        auto p = cache.preview_exact(t1);
        CHECK(p.has_disk_match() && p.has_open_fd());
        auto c1_new = make_cow_snap(t1, 22);
        Q4SlabDeltaParentInfo pi;
        pi.parent_key = q4_slab_snapshot_cache_key(tp);
        pi.parent_token_count = (uint32_t)tp.size();
        pi.parent_origin = parent->origin;
        pi.parent_prefill_split = parent->prefill_split;
        pi.parent_pinned_base = parent->pinned_base;
        pi.shared_full_blocks = (uint32_t)(tp.size() / 1024);
        pi.chain_depth = 1;
        save_q4_slab_snapshot_delta(td.path + "/" + k1 + ".q4sld", *c1_new, pi, tp);
        gate->arm();
        auto t = cache.start_load(p);
        gate->wait_entered();
        std::filesystem::remove(td.path + "/" + kp + ".q4sl");
        std::filesystem::remove(td.path + "/" + k1 + ".q4sld");
        gate->release();
        auto snap = t.wait();
        CHECK(snap && snap->tokens == t1 && snap->prefill_logits == c1->prefill_logits);
        CHECK(cache.memory_entries() == 1);
    }
    // Eviction of the delta child while its load is gated: opened fds keep bytes valid; catalog settles.
    {
        TempDir td;
        auto cfg = delta_disk_cfg(td.path, 4, ent, 2, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(c1, true));
        }
        auto gate = std::make_shared<CondGate>();
        cfg.disk_load_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache cache(cfg);
        const std::vector<int32_t> tu = {921, 922, 923};
        auto unrelated = make_snap(tu, 55);
        const std::string ku = q4_slab_snapshot_cache_key_hex(tu);
        auto p = cache.preview_exact(t1);
        CHECK(p.has_disk_match() && p.delta_layout());
        gate->arm();
        auto t = cache.start_load(p);
        gate->wait_entered();
        CHECK(cache.memory_entries() == 0);
        CHECK(cache.store(unrelated, true)); // evicts leaf child delta, parent protected
        CHECK(cache.disk_entries() == 2);
        CHECK(!std::filesystem::exists(td.path + "/" + k1 + ".q4sld"));
        CHECK(std::filesystem::exists(td.path + "/" + ku + ".q4sl"));
        gate->release();
        auto snap = t.wait();
        CHECK(snap && snap->tokens == t1 && snap->prefill_logits == c1->prefill_logits);
        CHECK(cache.memory_entries() == 2);
    }
    // Slot/descriptor validation mismatches fail closed.
    {
        Q4SlabSnapshotCache::DiskLoadTicket invalid;
        CHECK(!invalid.valid());
        CHECK(throws_containing([&] { (void)invalid.wait(); }, "Fail-closed"));
        Q4SlabSnapshotCache cache(mem_cfg(2, 1ULL << 24));
        auto c = make_cow_snap(t1, 11);
        CHECK(cache.store(c, false));
        auto p = cache.preview_exact(t1);
        CHECK(p.memory_hit() && !p.delta_layout());
        CHECK(throws_containing([&] { (void)cache.start_load(p); }, "Fail-closed"));
    }
}


Qwen4ImageKey make_vision_image(uint8_t digest_tag, int pos, int num_tokens, int gh = 4, int gw = 4) {
    Qwen4ImageKey k;
    k.digest.fill(0);
    k.digest[0] = digest_tag;
    k.digest[31] = static_cast<uint8_t>(digest_tag ^ 0x5au);
    k.prompt_pos = pos;
    k.num_tokens = num_tokens;
    k.grid_h = gh;
    k.grid_w = gw;
    return k;
}

std::shared_ptr<Q4SlabSnapshot> make_vision_snap(const std::vector<int32_t>& tokens,
                                                 const std::vector<Qwen4ImageKey>& images,
                                                 uint8_t seed,
                                                 Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched) {
    std::shared_ptr<Q4SlabSnapshot> s;
    if (tokens.size() >= (size_t)Q4CowBuf::kBlockTokens) {
        s = make_cow_snap(tokens, seed, origin, 0);
    } else {
        s = make_snap(tokens, seed);
        s->origin = origin;
        s->prefill_split = 0;
        s->pinned_base = false;
    }
    s->images = images;
    return s;
}

Q4SlabSnapshotCacheConfig vision_disk_cfg(const std::string& dir, int mem_entries, size_t mem_bytes,
                                          int disk_entries, size_t disk_bytes, bool sync = true) {
    auto cfg = disk_cfg(dir, mem_entries, mem_bytes, disk_entries, disk_bytes, sync);
    cfg.vision_cache = true;
    return cfg;
}

std::vector<uint8_t> read_whole_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("read_whole_file failed: " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_whole_file(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("write_whole_file failed: " + path);
    out.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
    if (!out) throw std::runtime_error("write_whole_file write failed: " + path);
}

void rewrite_vision_crcs(const std::string& path) {
    auto data = read_whole_file(path);
    if (data.size() < kQ4SlabVisionHeaderBytes) throw std::runtime_error("short vision file");
    const uint64_t payload_bytes = (uint64_t)data.size() - kQ4SlabVisionHeaderBytes;
    if (payload_bytes > (1ULL << 40)) throw std::runtime_error("huge vision file");
    for (int i = 0; i < 8; ++i) data[64 + i] = (uint8_t)(payload_bytes >> (8 * i));
    const uint32_t pcrc = xe_crc32c(data.data() + kQ4SlabVisionHeaderBytes, (size_t)payload_bytes, 0);
    put_u32_le(data, 72, pcrc);
    put_u32_le(data, 76, 0u);
    const uint32_t hcrc = xe_crc32c(data.data(), kQ4SlabVisionHeaderBytes, 0);
    put_u32_le(data, 76, hcrc);
    write_whole_file(path, data);
}

void test_env_vision_parse() {
    clear_cache_env();
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(!e.cache.vision_cache);
    }
    for (const char* val : {"0", "1"}) {
        clear_cache_env();
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_VISION", val, 1);
        CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                                "requires XE_KV_SLAB_SNAPSHOT_CACHE=1"));
    }
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_VISION", "2", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be 0 or 1"));
    clear_cache_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(!e.cache.vision_cache);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_VISION", "0", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(!e.cache.vision_cache);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_VISION", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.vision_cache);
    }
    for (const char* bad : {"true", "false", "2", "-1", " 1"}) {
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_VISION", bad, 1);
        CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be 0 or 1"));
    }
    clear_cache_env();
    {
        const std::vector<int32_t> tok = delta_tokens(300, 600);
        const std::vector<Qwen4ImageKey> imgs = {make_vision_image(1, 10, 20)};
        auto snap = make_vision_snap(tok, imgs, 1);
        auto cfg = mem_cfg(2, q4_slab_snapshot_cache_entry_bytes(*snap) * 4);
        CHECK(!cfg.vision_cache);
        Q4SlabSnapshotCache c(cfg);
        CHECK(!c.vision_cache_enabled());
        CHECK(throws_containing([&] { (void)c.store(snap, false); }, "disabled"));
        CHECK(throws_containing([&] { (void)c.store_vision(snap, false); }, "disabled"));
        CHECK(throws_containing([&] { (void)c.find_exact_vision(tok, imgs); }, "disabled"));
        CHECK(throws_containing([&] { (void)c.find_longest_prefix_vision(tok, imgs); }, "disabled"));
        CHECK(throws_containing([&] { (void)c.preview_exact_vision(tok, imgs); }, "disabled"));
        CHECK(throws_containing([&] { (void)c.preview_longest_prefix_vision(tok, imgs); }, "disabled"));
        cfg.vision_cache = true;
        Q4SlabSnapshotCache vc(cfg);
        CHECK(vc.vision_cache_enabled());
        CHECK(vc.store(snap, false)); // generic store dispatches vision snapshots
        CHECK(vc.find_exact_vision(tok, imgs) == snap);
        CHECK(throws_containing([&] { (void)vc.store_vision(make_cow_snap(tok, 2), false); }, "image metadata"));
    }
}

void test_vision_key_domains_and_format() {
    const std::vector<int32_t> tok = delta_tokens(300, 700);
    const Qwen4ImageKey ia = make_vision_image(1, 10, 20, 4, 4);
    const Qwen4ImageKey ib = make_vision_image(2, 10, 20, 4, 6);
    const std::vector<Qwen4ImageKey> imgs_a = {ia};
    const std::vector<Qwen4ImageKey> imgs_b = {ib};
    const std::vector<Qwen4ImageKey> two_ab = {ia, make_vision_image(3, 100, 12, 4, 4)};
    const std::vector<Qwen4ImageKey> two_ba = {make_vision_image(3, 10, 20, 4, 4), make_vision_image(1, 100, 12, 4, 4)};

    const Sha256Digest ka = q4_slab_snapshot_cache_key_vision(tok, imgs_a);
    CHECK(sha256_hex(ka) == sha256_hex(q4_slab_snapshot_cache_key_vision(tok, imgs_a)));
    CHECK(sha256_hex(ka) != sha256_hex(q4_slab_snapshot_cache_key_vision(tok, imgs_b)));
    CHECK(sha256_hex(ka) != sha256_hex(q4_slab_snapshot_cache_key(tok)));
    CHECK(sha256_hex(q4_slab_snapshot_cache_key_for_origin_vision(tok, imgs_a,
                                                                  Q4SlabSnapshotOrigin::PrefillBatched)) !=
          sha256_hex(q4_slab_snapshot_cache_key_for_origin_vision(tok, imgs_a,
                                                                  Q4SlabSnapshotOrigin::SlabSerial)));
    CHECK(sha256_hex(q4_slab_snapshot_cache_key_vision(tok, two_ab)) !=
          sha256_hex(q4_slab_snapshot_cache_key_vision(tok, two_ba)));
    CHECK(q4_slab_snapshot_cache_key_hex_vision(tok, imgs_a) == sha256_hex(ka));
    CHECK(q4_slab_snapshot_cache_key_hex_for_origin_vision(tok, imgs_a,
                                                           Q4SlabSnapshotOrigin::SlabSerial) != sha256_hex(ka));

    const std::vector<Qwen4ImageKey> no_digest = {[&] {
        Qwen4ImageKey k = ia;
        k.digest.fill(0);
        return k;
    }()};
    const std::vector<Qwen4ImageKey> overlap = {make_vision_image(1, 10, 20),
                                                make_vision_image(2, 20, 20)};
    const std::vector<Qwen4ImageKey> unordered = {make_vision_image(1, 100, 20),
                                                  make_vision_image(2, 10, 20)};
    const std::vector<Qwen4ImageKey> beyond = {make_vision_image(1, 290, 20)};
    const std::vector<Qwen4ImageKey> bad_pos = {make_vision_image(1, -1, 20)};
    const std::vector<Qwen4ImageKey> bad_num = {make_vision_image(1, 10, 0)};
    const std::vector<Qwen4ImageKey> bad_grid = {make_vision_image(1, 10, 20, 0, 4)};
    const std::vector<std::vector<Qwen4ImageKey>> bad_sets = {
        {}, no_digest, overlap, unordered, beyond, bad_pos, bad_num, bad_grid};
    for (const auto& set : bad_sets) {
        CHECK(throws_containing([&] { (void)q4_slab_snapshot_cache_key_vision(tok, set); }, "Fail-closed"));
        auto bad = make_vision_snap(tok, set, 1);
        if (!set.empty()) {
            CHECK(throws_containing([&] { q4_slab_snapshot_cache_validate(*bad); }, "Fail-closed"));
        } else {
            q4_slab_snapshot_cache_validate(*bad); // images empty is a valid text snapshot
        }
    }

    TempDir td;
    const std::string path = td.path + "/snap.q4sv";
    auto snap = make_vision_snap(tok, imgs_a, 7);
    save_q4_slab_snapshot_vision(path, *snap);
    CHECK((int)std::filesystem::file_size(path) == (int)q4_slab_snapshot_vision_file_bytes(*snap));
    {
        auto raw = read_whole_file(path);
        CHECK(raw.size() >= kQ4SlabVisionHeaderBytes);
        CHECK(std::memcmp(raw.data(), "Q4SV1", 5) == 0);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 8) == 1u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 12) == 512u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 88) == 1u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 92) == 48u);
        bool reserved_zero = true;
        for (size_t i = 96; i < kQ4SlabVisionHeaderBytes; ++i) reserved_zero &= (raw[i] == 0u);
        CHECK(reserved_zero);
    }
    auto loaded = load_q4_slab_snapshot_vision(path);
    CHECK(loaded.tokens == snap->tokens);
    CHECK(loaded.prefill_logits == snap->prefill_logits);
    CHECK(loaded.images == snap->images);
    CHECK(loaded.origin == Q4SlabSnapshotOrigin::PrefillBatched);
    CHECK(loaded.prefill_split == 0 && !loaded.pinned_base && !loaded.has_mtp);
    CHECK(loaded.snap.len == snap->snap.len && loaded.snap.bytes() == snap->snap.bytes());
    {
        const int fd = ::open(path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        auto meta = read_q4_slab_vision_meta_from_fd(fd, path);
        ::close(fd);
        CHECK(meta.header.image_count == 1 && meta.header.images_bytes == 48);
        CHECK(meta.images == snap->images);
        CHECK(meta.tokens == snap->tokens);
    }
    const std::string path1 = td.path + "/snap1.q4sv";
    auto snap1 = make_vision_snap(tok, imgs_a, 7, Q4SlabSnapshotOrigin::SlabSerial);
    save_q4_slab_snapshot_vision(path1, *snap1);
    auto loaded1 = load_q4_slab_snapshot_vision(path1);
    CHECK(loaded1.origin == Q4SlabSnapshotOrigin::SlabSerial);
    CHECK(loaded1.tokens == tok && loaded1.images == imgs_a);

    {
        auto s = make_vision_snap(tok, no_digest, 1);
        CHECK(throws_containing([&] { save_q4_slab_snapshot_vision(td.path + "/bad.q4sv", *s); }, "image metadata"));
        auto s2 = make_vision_snap(tok, imgs_a, 1);
        s2->pinned_base = true;
        CHECK(throws_containing([&] { save_q4_slab_snapshot_vision(td.path + "/bad.q4sv", *s2); }, "pinned"));
        s2->pinned_base = false;
        s2->prefill_split = 64;
        CHECK(throws_containing([&] { save_q4_slab_snapshot_vision(td.path + "/bad.q4sv", *s2); }, "prefill_split"));
        s2->prefill_split = 0;
        s2->origin = static_cast<Q4SlabSnapshotOrigin>(2);
        CHECK(throws_containing([&] { save_q4_slab_snapshot_vision(td.path + "/bad.q4sv", *s2); }, "origin"));
        s2->origin = Q4SlabSnapshotOrigin::PrefillBatched;
        s2->prefill_logits.pop_back();
        CHECK(throws_containing([&] { save_q4_slab_snapshot_vision(td.path + "/bad.q4sv", *s2); }, "logits"));
        auto s3 = make_vision_snap(tok, imgs_a, 1);
        s3->has_mtp = true;
        CHECK(throws_containing([&] { save_q4_slab_snapshot_vision(td.path + "/bad.q4sv", *s3); }, "MTP"));
    }
    {
        auto s = make_vision_snap(tok, imgs_a, 3);
        CHECK(throws_containing([&] { save_q4_slab_snapshot(td.path + "/legacy.q4sl", *s); }, "image metadata"));
        Q4SlabDeltaParentInfo pi;
        pi.parent_key = q4_slab_snapshot_cache_key(delta_tokens(10, 1));
        pi.parent_token_count = 10;
        pi.shared_full_blocks = 0;
        pi.chain_depth = 1;
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_delta(td.path + "/legacy.q4sld", *s, pi, delta_tokens(10, 1));
        }, "image metadata"));
        auto text = make_snap(tok, 4);
        save_q4_slab_snapshot(td.path + "/text.q4sl", *text);
        auto lt = load_q4_slab_snapshot(td.path + "/text.q4sl");
        CHECK(lt.images.empty() && lt.tokens == tok);
    }

    auto corrupted = [&](const std::string& what, auto mutator, bool recalc, const std::string& needle) {
        const std::string cp = td.path + "/corrupt_" + what + ".q4sv";
        save_q4_slab_snapshot_vision(cp, *snap);
        auto raw = read_whole_file(cp);
        mutator(raw);
        write_whole_file(cp, raw);
        if (recalc) rewrite_vision_crcs(cp);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_vision(cp); }, needle));
    };
    corrupted("magic", [](auto& r) { r[0] = 'X'; }, false, "bad magic");
    corrupted("version", [](auto& r) { put_u32_le(r, 8, 2); }, false, "unsupported version");
    corrupted("hcrc", [](auto& r) { r[16] ^= 1; }, false, "header CRC");
    corrupted("flags", [](auto& r) { put_u32_le(r, 60, 0); }, true, "flags");
    corrupted("pinned", [](auto& r) { r[81] = 1; }, true, "metadata flags");
    corrupted("split", [](auto& r) { put_u32_le(r, 84, 64); }, true, "prefill_split");
    corrupted("reserved", [](auto& r) { r[100] = 1; }, true, "reserved");
    corrupted("imgcount", [](auto& r) { put_u32_le(r, 88, 0); }, true, "image_count");
    corrupted("imgbytes", [](auto& r) { put_u32_le(r, 92, 64); }, true, "image metadata bytes");
    corrupted("truncated", [](auto& r) { r.resize(r.size() / 2); }, false, "Fail-closed");
    corrupted("appended", [](auto& r) { r.push_back(0); }, false, "file size");
    {
        const std::string cp = td.path + "/corrupt_meta_digest.q4sv";
        save_q4_slab_snapshot_vision(cp, *snap);
        auto raw = read_whole_file(cp);
        for (size_t i = 0; i < 32; ++i) raw[kQ4SlabVisionHeaderBytes + 8 + i] = 0;
        write_whole_file(cp, raw);
        rewrite_vision_crcs(cp);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_vision(cp); }, "invalid image metadata"));
        const int fd = ::open(cp.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        CHECK(throws_containing([&] { (void)read_q4_slab_vision_meta_from_fd(fd, cp); }, "invalid image metadata"));
        ::close(fd);
    }
    {
        const std::string cp = td.path + "/corrupt_meta_overlap.q4sv";
        auto s2 = make_vision_snap(tok, two_ab, 5);
        save_q4_slab_snapshot_vision(cp, *s2);
        auto raw = read_whole_file(cp);
        const size_t rec1 = kQ4SlabVisionHeaderBytes + 8 + 48;
        put_u32_le(raw, rec1 + 32, 10);
        write_whole_file(cp, raw);
        rewrite_vision_crcs(cp);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_vision(cp); }, "invalid image metadata"));
    }
    {
        const std::string cp = td.path + "/corrupt_payload.q4sv";
        save_q4_slab_snapshot_vision(cp, *snap);
        auto raw = read_whole_file(cp);
        raw[kQ4SlabVisionHeaderBytes + 8 + 48 + 8 + 20] ^= 0x40;
        write_whole_file(cp, raw);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_vision(cp); }, "CRC"));
    }
}

void test_vision_cache_memory_exact_prefix_and_budget() {
    const std::vector<int32_t> base = delta_tokens(2050, 1000);
    const Qwen4ImageKey ia = make_vision_image(1, 100, 256);
    const Qwen4ImageKey ib = make_vision_image(2, 100, 256);
    const std::vector<Qwen4ImageKey> imgs_a = {ia};
    const std::vector<Qwen4ImageKey> imgs_b = {ib};
    auto snap_a = make_vision_snap(base, imgs_a, 11);
    auto snap_b = make_vision_snap(base, imgs_b, 12);
    auto snap_a1 = make_vision_snap(base, imgs_a, 11, Q4SlabSnapshotOrigin::SlabSerial);
    const size_t ent = std::max(q4_slab_snapshot_cache_entry_bytes(*snap_a),
                                q4_slab_snapshot_cache_entry_bytes(*snap_b));
    auto cfg = mem_cfg(4, ent * 8);
    cfg.vision_cache = true;
    Q4SlabSnapshotCache cache(cfg);
    CHECK(cache.store_vision(snap_a, false));
    CHECK(cache.find_exact_vision(base, imgs_a) == snap_a);
    CHECK(cache.find_exact_vision(base, imgs_b) == nullptr);
    CHECK(cache.find_exact(base) == nullptr);
    CHECK(cache.find_longest_prefix(base.data(), (int)base.size(), 1).snapshot == nullptr);
    std::vector<int32_t> ext = base;
    ext.push_back(99);
    ext.push_back(100);
    auto pm = cache.find_longest_prefix_vision(ext, imgs_a, 1);
    CHECK(pm.snapshot == snap_a && pm.prefix_len == (int)base.size());
    CHECK(pm.images == imgs_a && pm.memory && pm.origin == Q4SlabSnapshotOrigin::PrefillBatched);
    CHECK(pm.prefill_split == 0 && !pm.pinned_base);
    CHECK(cache.find_longest_prefix_vision(ext, imgs_b, 1).snapshot == nullptr);
    const std::vector<Qwen4ImageKey> imgs_a_plus = {ia, make_vision_image(5, 2050, 2)};
    std::vector<int32_t> ext_img = ext;
    ext_img.push_back(7);
    CHECK(cache.find_longest_prefix_vision(ext_img, imgs_a_plus, 1).snapshot == nullptr);
    CHECK(cache.find_longest_prefix_vision(ext, imgs_a, (int)base.size() + 1).snapshot == nullptr);
    CHECK(cache.store_vision(snap_a1, false));
    auto hit = cache.find_exact_vision(base, imgs_a);
    CHECK(hit == snap_a && hit->origin == Q4SlabSnapshotOrigin::PrefillBatched);
    cache.clear_memory();
    CHECK(cache.store_vision(snap_a1, false));
    auto hit1 = cache.find_exact_vision(base, imgs_a);
    CHECK(hit1 == snap_a1 && hit1->origin == Q4SlabSnapshotOrigin::SlabSerial);
    cache.clear_memory();
    {
        cfg.max_entries = 2;
        cfg.max_bytes = ent * 8;
        Q4SlabSnapshotCache ec(cfg);
        CHECK(ec.store_vision(snap_a, false));
        CHECK(ec.store_vision(snap_b, false));
        CHECK(ec.memory_entries() == 2);
        CHECK(ec.find_exact_vision(base, imgs_a) == snap_a); // touch A; B becomes LRU
        CHECK(ec.store_vision(snap_a1, false));
        CHECK(ec.memory_entries() == 2);
        CHECK(ec.find_exact_vision(base, imgs_b) == nullptr);
        auto h = ec.find_exact_vision(base, imgs_a);
        CHECK(h == snap_a && h->origin == Q4SlabSnapshotOrigin::PrefillBatched);
    }
    cache.clear_memory();
    {
        cfg.max_entries = 4;
        cfg.max_bytes = ent * 2 + ent / 2;
        Q4SlabSnapshotCache bc(cfg);
        CHECK(bc.store_vision(snap_a, false));
        CHECK(bc.store_vision(snap_b, false));
        CHECK(bc.memory_entries() == 2);
        CHECK(bc.find_exact_vision(base, imgs_b) == snap_b); // touch B; A becomes LRU
        CHECK(bc.store_vision(snap_a1, false));
        CHECK(bc.memory_entries() == 2);
        CHECK(bc.memory_bytes() <= cfg.max_bytes);
        CHECK(bc.find_exact_vision(base, imgs_b) == snap_b);
        auto h = bc.find_exact_vision(base, imgs_a);
        CHECK(h == snap_a1 && h->origin == Q4SlabSnapshotOrigin::SlabSerial);
        cfg.max_bytes = ent - 1;
        Q4SlabSnapshotCache tiny(cfg);
        CHECK(!tiny.store_vision(snap_a, false));
        CHECK(tiny.memory_entries() == 0);
        CHECK(!tiny.make_room_for(ent));
    }
}

void test_vision_cache_disk_restart_delta_and_rollback() {
    const std::vector<int32_t> vtok = delta_tokens(3100, 200);
    const std::vector<Qwen4ImageKey> imgs = {make_vision_image(1, 100, 256)};
    auto vsnap = make_vision_snap(vtok, imgs, 21);
    const std::string vkey = q4_slab_snapshot_cache_key_hex_vision(vtok, imgs);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*vsnap);
    TempDir td;
    auto cfg = vision_disk_cfg(td.path, 4, ent * 32, 8, 64ULL << 20, true);
    cfg.delta_enabled = true;
    const std::vector<int32_t> pt = delta_tokens(2050, 100);
    const std::vector<int32_t> ct = delta_tokens(3100, 100);
    const std::string pk = q4_slab_snapshot_cache_key_hex(pt);
    const std::string ck = q4_slab_snapshot_cache_key_hex_for_origin(ct, Q4SlabSnapshotOrigin::PrefillBatched);
    {
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store_vision(vsnap, true));
        CHECK(std::filesystem::exists(td.path + "/" + vkey + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + vkey + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + vkey + ".q4sld"));
        CHECK(cache.disk_entries() == 1 && cache.disk_vision_entries() == 1);
        CHECK(cache.disk_full_entries() == 0 && cache.disk_delta_entries() == 0);
        CHECK(cache.vision_disk_writes() == 1 && cache.full_disk_writes() == 0);
        CHECK(cache.delta_disk_writes() == 0);
        CHECK(cache.disk_vision_bytes() == q4_slab_snapshot_vision_file_bytes(*vsnap));
        auto parent = make_cow_snap(pt, 11);
        auto child = make_cow_snap(ct, 11);
        CHECK(cache.store(parent, true));
        CHECK(cache.store(child, true));
        CHECK(std::filesystem::exists(td.path + "/" + pk + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + ck + ".q4sld"));
        CHECK(cache.disk_entries() == 3);
        CHECK(cache.disk_vision_entries() == 1 && cache.disk_full_entries() == 1 &&
              cache.disk_delta_entries() == 1);
        CHECK(cache.delta_disk_writes() == 1 && cache.full_disk_writes() == 1);
        CHECK(cache.vision_disk_writes() == 1);
    }
    {
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.disk_entries() == 3);
        CHECK(cache.disk_vision_entries() == 1 && cache.disk_vision_bytes() ==
              q4_slab_snapshot_vision_file_bytes(*vsnap));
        CHECK(cache.disk_full_entries() == 1 && cache.disk_delta_entries() == 1);
        auto hit = cache.find_exact_vision(vtok, imgs);
        CHECK(hit && hit->tokens == vtok && hit->images == imgs &&
              hit->origin == Q4SlabSnapshotOrigin::PrefillBatched);
        CHECK(cache.find_exact_vision(vtok, {make_vision_image(7, 100, 256)}) == nullptr);
        CHECK(cache.find_exact(pt) != nullptr);
        CHECK(cache.find_exact(ct) != nullptr);
        CHECK(cache.find_longest_prefix(vtok.data(), (int)vtok.size(), 1).snapshot == nullptr);
    }
    // Default-off scan ignores .q4sv and .q4sv.tmp.*; vision-on cleans tmp and loads entries.
    {
        TempDir td2;
        save_q4_slab_snapshot_vision(td2.path + "/" + vkey + ".q4sv", *vsnap);
        write_whole_file(td2.path + "/" + vkey + ".q4sv.tmp.123", {1, 2, 3});
        {
            auto cfg0 = disk_cfg(td2.path, 4, ent * 8, 8, 64ULL << 20, true);
            Q4SlabSnapshotCache c(cfg0);
            CHECK(c.disk_entries() == 0);
            CHECK(std::filesystem::exists(td2.path + "/" + vkey + ".q4sv"));
            CHECK(std::filesystem::exists(td2.path + "/" + vkey + ".q4sv.tmp.123"));
            CHECK(throws_containing([&] { (void)c.find_exact_vision(vtok, imgs); }, "disabled"));
        }
        {
            auto cfg1 = vision_disk_cfg(td2.path, 4, ent * 8, 8, 64ULL << 20, true);
            Q4SlabSnapshotCache c(cfg1);
            CHECK(c.disk_vision_entries() == 1);
            CHECK(!std::filesystem::exists(td2.path + "/" + vkey + ".q4sv.tmp.123"));
            auto hit = c.find_exact_vision(vtok, imgs);
            CHECK(hit && hit->tokens == vtok && hit->images == imgs);
        }
    }
    // Disk budget eviction includes vision entries (LRU leaf).
    {
        TempDir td3;
        auto vstamp = make_vision_snap(delta_tokens(2050, 500), {make_vision_image(4, 50, 64)}, 31);
        auto vlast = make_vision_snap(delta_tokens(2050, 600), {make_vision_image(4, 50, 64)}, 32);
        auto text = make_snap(delta_tokens(300, 900), 33);
        const std::string kv1 = q4_slab_snapshot_cache_key_hex_vision(
            delta_tokens(2050, 500), {make_vision_image(4, 50, 64)});
        const std::string kv2 = q4_slab_snapshot_cache_key_hex_vision(
            delta_tokens(2050, 600), {make_vision_image(4, 50, 64)});
        const std::string kt = q4_slab_snapshot_cache_key_hex(delta_tokens(300, 900));
        auto cfg3 = vision_disk_cfg(td3.path, 4, ent * 16, 2, 64ULL << 20, true);
        Q4SlabSnapshotCache c(cfg3);
        CHECK(c.store_vision(vstamp, true));
        CHECK(c.store_vision(vlast, true));
        CHECK(c.store(text, true));
        CHECK(c.disk_entries() == 2);
        CHECK(c.disk_vision_entries() == 1 && c.disk_full_entries() == 1);
        CHECK(!std::filesystem::exists(td3.path + "/" + kv1 + ".q4sv"));
        CHECK(std::filesystem::exists(td3.path + "/" + kv2 + ".q4sv"));
        CHECK(std::filesystem::exists(td3.path + "/" + kt + ".q4sl"));
    }
    // Disk origin preference: origin 0 wins over origin 1 for identical tokens+images.
    {
        TempDir td4;
        const std::vector<int32_t> st = delta_tokens(300, 950);
        const std::vector<Qwen4ImageKey> simgs = {make_vision_image(6, 10, 20)};
        auto v1 = make_vision_snap(st, simgs, 34, Q4SlabSnapshotOrigin::SlabSerial);
        auto v0 = make_vision_snap(st, simgs, 35, Q4SlabSnapshotOrigin::PrefillBatched);
        const size_t sent = q4_slab_snapshot_cache_entry_bytes(*v0);
        auto cfg4 = vision_disk_cfg(td4.path, 4, sent * 8, 8, 64ULL << 20, true);
        {
            Q4SlabSnapshotCache c(cfg4);
            CHECK(c.store_vision(v1, true));
            CHECK(c.store_vision(v0, true));
            CHECK(c.disk_vision_entries() == 2);
        }
        Q4SlabSnapshotCache c(cfg4);
        CHECK(c.disk_vision_entries() == 2);
        auto hit = c.find_exact_vision(st, simgs);
        CHECK(hit && hit->origin == Q4SlabSnapshotOrigin::PrefillBatched);
    }
    // Vision snapshots never use the base+delta writer even when a text parent exists.
    {
        TempDir td5;
        auto pt = delta_tokens(2050, 100);
        auto ct = delta_tokens(3100, 100);
        auto cfg5 = vision_disk_cfg(td5.path, 4, ent * 32, 8, 64ULL << 20, true);
        cfg5.delta_enabled = true;
        Q4SlabSnapshotCache c(cfg5);
        CHECK(c.store(make_cow_snap(pt, 11), true));
        CHECK(c.store(make_cow_snap(ct, 11), true));
        CHECK(c.delta_disk_writes() == 1);
        const std::vector<int32_t> vt2 = delta_tokens(4150, 100);
        const std::vector<Qwen4ImageKey> vi2 = {make_vision_image(4, 100, 256)};
        auto v2 = make_vision_snap(vt2, vi2, 36);
        const std::string vk2 = q4_slab_snapshot_cache_key_hex_vision(vt2, vi2);
        CHECK(c.store_vision(v2, true));
        CHECK(std::filesystem::exists(td5.path + "/" + vk2 + ".q4sv"));
        CHECK(!std::filesystem::exists(td5.path + "/" + vk2 + ".q4sld"));
        CHECK(!std::filesystem::exists(td5.path + "/" + vk2 + ".q4sl"));
        CHECK(c.delta_disk_writes() == 1 && c.vision_disk_writes() == 1);
    }
}

void test_vision_cache_cow_dedup_and_pinned_text() {
    const std::vector<int32_t> ta = delta_tokens(2200, 300);
    const std::vector<int32_t> tb = delta_tokens(2300, 300);
    const std::vector<Qwen4ImageKey> imgs = {make_vision_image(1, 100, 256)};
    auto a = make_vision_snap(ta, imgs, 31);
    auto b = make_vision_snap(tb, imgs, 41);
    auto ent = q4_slab_snapshot_cache_entry_bytes(*a);
    auto cfg = mem_cfg(4, ent * 10);
    cfg.vision_cache = true;
    Q4SlabSnapshotCache cache(cfg);
    CHECK(cache.store_vision(a, false));
    CHECK(cache.store_vision(b, false));
    CHECK(a->snap.k_cache[0].blocks.size() >= 2 && b->snap.k_cache[0].blocks.size() >= 2);
    CHECK(a->snap.k_cache[0].blocks[0].get() == b->snap.k_cache[0].blocks[0].get());
    CHECK(a->snap.k_cache[0].blocks[1].get() == b->snap.k_cache[0].blocks[1].get());
    CHECK(a->snap.v_cache[0].blocks[0].get() == b->snap.v_cache[0].blocks[0].get());
    CHECK(cache.memory_bytes() <
          q4_slab_snapshot_cache_entry_bytes(*a) + q4_slab_snapshot_cache_entry_bytes(*b));
    auto c = make_vision_snap(ta, {make_vision_image(9, 100, 256)}, 51);
    CHECK(cache.store_vision(c, false));
    CHECK(c->snap.k_cache[0].blocks[0].get() != a->snap.k_cache[0].blocks[0].get());
    auto d = make_cow_snap(ta, 61);
    CHECK(cache.store(d, false));
    CHECK(d->snap.k_cache[0].blocks[0].get() != a->snap.k_cache[0].blocks[0].get());

    // Pinned text system base + vision cache coexist; vision snapshots are never pinned.
    TempDir td;
    const std::vector<int32_t> pinned_tokens = delta_tokens(2112, 700);
    auto pinned = make_cow_snap(pinned_tokens, 71, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
    pinned->pinned_base = true;
    const std::vector<int32_t> vtok = delta_tokens(300, 800);
    const std::vector<Qwen4ImageKey> vimgs = {make_vision_image(2, 10, 20)};
    auto vsnap = make_vision_snap(vtok, vimgs, 72);
    const size_t vent = q4_slab_snapshot_cache_entry_bytes(*vsnap);
    auto cfg2 = vision_disk_cfg(td.path, 4, vent * 16, 8, 64ULL << 20, true);
    cfg2.system_map = 1;
    {
        Q4SlabSnapshotCache c(cfg2);
        CHECK(c.store(pinned, true));
        CHECK(c.pinned_entries() == 1 && c.disk_pinned_entries() == 1);
        CHECK(c.store_vision(vsnap, true));
        CHECK(c.pinned_entries() == 1 && c.disk_pinned_entries() == 1);
        CHECK(c.disk_vision_entries() == 1);
        CHECK(std::filesystem::exists(td.path + "/" + q4_slab_snapshot_cache_key_hex(pinned_tokens) + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" +
                                      q4_slab_snapshot_cache_key_hex_vision(vtok, vimgs) + ".q4sv"));
        auto ph = c.find_exact(pinned_tokens);
        CHECK(ph && ph->pinned_base && ph->images.empty());
        CHECK(c.find_exact_vision(vtok, vimgs) == vsnap);
        auto bad = make_vision_snap(vtok, vimgs, 73);
        bad->pinned_base = true;
        CHECK(throws_containing([&] { (void)c.store_vision(bad, false); }, "pinned"));
    }
    {
        Q4SlabSnapshotCache c(cfg2);
        CHECK(c.disk_pinned_entries() == 1);
        CHECK(c.disk_vision_entries() == 1);
        CHECK(c.find_exact_vision(vtok, vimgs) != nullptr);
        CHECK(c.find_exact(pinned_tokens) != nullptr);
    }
}

void test_vision_cache_preview_ticket_and_corrupt_scan() {
    const std::vector<int32_t> vtok = delta_tokens(2050, 400);
    const std::vector<Qwen4ImageKey> imgs = {make_vision_image(1, 100, 256)};
    auto vsnap = make_vision_snap(vtok, imgs, 81);
    const std::string vkey = q4_slab_snapshot_cache_key_hex_vision(vtok, imgs);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*vsnap);
    TempDir td;
    auto cfg = vision_disk_cfg(td.path, 4, ent * 16, 8, 64ULL << 20, true);
    {
        Q4SlabSnapshotCache seed(cfg);
        CHECK(seed.store_vision(vsnap, true));
    }
    // Preview -> gate -> unlink -> ticket wait still loads pinned fd bytes.
    {
        auto gate = std::make_shared<CondGate>();
        cfg.disk_load_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache cache(cfg);
        auto p = cache.preview_exact_vision(vtok, imgs);
        CHECK(p.disk_match && p.has_open_fd() && p.vision_layout());
        CHECK(p.images == imgs && p.prefix_len == (int)vtok.size());
        gate->arm();
        auto t = cache.start_load(p);
        gate->wait_entered();
        std::filesystem::remove(td.path + "/" + vkey + ".q4sv");
        gate->release();
        auto snap = t.wait();
        CHECK(snap && snap->tokens == vtok && snap->images == imgs &&
              snap->prefill_logits == vsnap->prefill_logits);
        CHECK(cache.memory_entries() == 1);
        auto hit = cache.find_exact_vision(vtok, imgs);
        CHECK(hit != nullptr);
    }
    // Disk prefix preview/load.
    {
        TempDir td2;
        auto cfg2 = vision_disk_cfg(td2.path, 4, ent * 16, 8, 64ULL << 20, true);
        {
            Q4SlabSnapshotCache seed(cfg2);
            CHECK(seed.store_vision(vsnap, true));
        }
        Q4SlabSnapshotCache cache(cfg2);
        std::vector<int32_t> ext = vtok;
        ext.push_back(12345);
        auto p = cache.preview_longest_prefix_vision(ext, imgs, 1);
        CHECK(p.disk_match && p.has_open_fd() && p.vision_layout());
        CHECK(p.prefix_len == (int)vtok.size() && p.images == imgs);
        auto t = cache.start_load(p);
        auto snap = t.wait();
        CHECK(snap && snap->tokens == vtok && snap->images == imgs);
        CHECK(cache.memory_entries() == 1);
        auto m = cache.find_longest_prefix_vision(ext, imgs, 1);
        CHECK(m.snapshot == snap && m.prefix_len == (int)vtok.size() && m.memory);
    }
    // Corrupt rank payload byte: metadata scan succeeds, full load fails CRC closed.
    {
        TempDir td3;
        const std::string path = td3.path + "/" + vkey + ".q4sv";
        save_q4_slab_snapshot_vision(path, *vsnap);
        auto raw = read_whole_file(path);
        const size_t rank_start = kQ4SlabVisionHeaderBytes + 8 + 48 + 8 +
                                  vtok.size() * sizeof(int32_t) + 8 +
                                  (size_t)vsnap->vocab_size * sizeof(float);
        CHECK(rank_start + 20 < raw.size());
        raw[rank_start + 20] ^= 0x55;
        write_whole_file(path, raw);
        auto cfg3 = vision_disk_cfg(td3.path, 4, ent * 16, 8, 64ULL << 20, true);
        Q4SlabSnapshotCache cache(cfg3);
        CHECK(cache.disk_vision_entries() == 1);
        auto p = cache.preview_exact_vision(vtok, imgs);
        CHECK(p.disk_match && p.has_open_fd());
        auto t = cache.start_load(p);
        CHECK(throws_containing([&] { (void)t.wait(); }, "CRC"));
        CHECK(cache.memory_entries() == 0);
    }
    // Startup fail-closed: wrong filename key, invalid image metadata, corrupt header CRC.
    {
        TempDir td4;
        const std::string wrong = std::string(64, '0');
        save_q4_slab_snapshot_vision(td4.path + "/" + wrong + ".q4sv", *vsnap);
        auto cfg4 = vision_disk_cfg(td4.path, 4, ent * 16, 8, 64ULL << 20, true);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg4); }, "key mismatch"));
    }
    {
        TempDir td5;
        const std::string path = td5.path + "/" + vkey + ".q4sv";
        save_q4_slab_snapshot_vision(path, *vsnap);
        auto raw = read_whole_file(path);
        for (size_t i = 0; i < 32; ++i) raw[kQ4SlabVisionHeaderBytes + 8 + i] = 0;
        write_whole_file(path, raw);
        rewrite_vision_crcs(path);
        auto cfg5 = vision_disk_cfg(td5.path, 4, ent * 16, 8, 64ULL << 20, true);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg5); }, "invalid image metadata"));
    }
    {
        TempDir td6;
        const std::string path = td6.path + "/" + vkey + ".q4sv";
        save_q4_slab_snapshot_vision(path, *vsnap);
        auto raw = read_whole_file(path);
        raw[76] ^= 1;
        write_whole_file(path, raw);
        auto cfg6 = vision_disk_cfg(td6.path, 4, ent * 16, 8, 64ULL << 20, true);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg6); }, "header CRC"));
    }
}

// ---------------------------------------------------------------------------
// Vision base+delta (.q4svd, Q4SVD1) tests
// ---------------------------------------------------------------------------
Q4SlabSnapshotCacheConfig vision_delta_disk_cfg(const std::string& dir, int mem_entries,
                                                size_t mem_bytes, int disk_entries,
                                                size_t disk_bytes, bool sync = true,
                                                int max_depth = 4) {
    auto cfg = vision_disk_cfg(dir, mem_entries, mem_bytes, disk_entries, disk_bytes, sync);
    cfg.delta_enabled = true;
    cfg.delta_max_depth = max_depth;
    return cfg;
}

Q4SlabDeltaParentInfo vision_parent_info(const Q4SlabSnapshot& parent,
                                         const std::vector<int32_t>& child_tokens,
                                         uint32_t depth = 1) {
    Q4SlabDeltaParentInfo pi;
    pi.parent_key = q4_slab_snapshot_cache_key_for_origin_vision(parent.tokens, parent.images,
                                                                  parent.origin);
    pi.parent_token_count = static_cast<uint32_t>(parent.tokens.size());
    pi.parent_origin = parent.origin;
    pi.parent_prefill_split = parent.prefill_split;
    pi.parent_pinned_base = parent.pinned_base;
    pi.shared_full_blocks = static_cast<uint32_t>(std::min(
        parent.tokens.size() / Q4CowBuf::kBlockTokens,
        child_tokens.size() / Q4CowBuf::kBlockTokens));
    pi.chain_depth = depth;
    return pi;
}

std::shared_ptr<Q4SlabSnapshot> make_minimal_cow_vision_snap(
        const std::vector<int32_t>& tokens, const std::vector<Qwen4ImageKey>& images, uint8_t seed,
        Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched) {
    auto s = make_snap(tokens, seed);
    s->origin = origin;
    s->prefill_split = 0;
    s->pinned_base = false;
    s->images = images;
    auto make_buf = [&](uint8_t tag) {
        std::vector<uint8_t> data(tokens.size());
        for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(seed + tag + i);
        Q4CowBuf cb;
        cb.assign_flat(data.data(), data.size(), Q4CowBuf::kBlockTokens);
        return cb;
    };
    s->snap.k_cache.assign(1, make_buf(1));
    s->snap.v_cache.assign(1, make_buf(2));
    s->snap.k_scale.assign(1, make_buf(3));
    s->snap.v_scale.assign(1, make_buf(4));
    s->snap.idx_k_pool.assign(1, make_buf(5));
    return s;
}

void rewrite_vision_delta_crcs(const std::string& path) {
    auto data = read_whole_file(path);
    if (data.size() < kQ4SlabVisionDeltaHeaderBytes) throw std::runtime_error("short vision delta file");
    const uint64_t payload_bytes = (uint64_t)data.size() - kQ4SlabVisionDeltaHeaderBytes;
    for (int i = 0; i < 8; ++i) data[64 + i] = (uint8_t)(payload_bytes >> (8 * i));
    const uint32_t pcrc =
        xe_crc32c(data.data() + kQ4SlabVisionDeltaHeaderBytes, (size_t)payload_bytes, 0);
    put_u32_le(data, 72, pcrc);
    put_u32_le(data, 76, 0u);
    const uint32_t hcrc = xe_crc32c(data.data(), kQ4SlabVisionDeltaHeaderBytes, 0);
    put_u32_le(data, 76, hcrc);
    write_whole_file(path, data);
}

bool cmp_cow_vecs(const std::vector<Q4CowBuf>& a, const std::vector<Q4CowBuf>& b) {
    if (a.size() != b.size()) return false;
    for (size_t l = 0; l < a.size(); ++l) {
        if (a[l].block_bytes != b[l].block_bytes || a[l].total_bytes != b[l].total_bytes ||
            a[l].blocks.size() != b[l].blocks.size()) {
            return false;
        }
        for (size_t i = 0; i < a[l].blocks.size(); ++i) {
            if (!a[l].blocks[i] || !b[l].blocks[i] ||
                a[l].blocks[i]->size() != b[l].blocks[i]->size() ||
                std::memcmp(a[l].blocks[i]->data(), b[l].blocks[i]->data(),
                            a[l].blocks[i]->size()) != 0) {
                return false;
            }
        }
    }
    return true;
}

bool snapshot_payload_equal(const Q4SlabSnapshot& a, const Q4SlabSnapshot& b) {
    return a.tokens == b.tokens && a.prefill_logits == b.prefill_logits &&
           a.images == b.images && a.origin == b.origin &&
           a.prefill_split == b.prefill_split && a.pinned_base == b.pinned_base &&
           a.max_seq == b.max_seq && a.num_layers == b.num_layers &&
           a.state_layers == b.state_layers && a.hidden_size == b.hidden_size &&
           a.head_dim == b.head_dim && a.num_kv_heads == b.num_kv_heads &&
           a.vocab_size == b.vocab_size && a.gdn_state_dtype == b.gdn_state_dtype &&
           a.kv_k_quant_wire == b.kv_k_quant_wire && a.kv_v_quant_wire == b.kv_v_quant_wire &&
           a.snap.ple_conv_ring == b.snap.ple_conv_ring && a.snap.S_state == b.snap.S_state &&
           a.snap.conv_ring == b.snap.conv_ring && a.snap.k_sink == b.snap.k_sink &&
           a.snap.v_sink == b.snap.v_sink && a.snap.idx_raw_k_ring == b.snap.idx_raw_k_ring &&
           cmp_cow_vecs(a.snap.k_cache, b.snap.k_cache) &&
           cmp_cow_vecs(a.snap.v_cache, b.snap.v_cache) &&
           cmp_cow_vecs(a.snap.k_scale, b.snap.k_scale) &&
           cmp_cow_vecs(a.snap.v_scale, b.snap.v_scale) &&
           cmp_cow_vecs(a.snap.idx_k_pool, b.snap.idx_k_pool);
}

void test_vision_delta_format_roundtrip_and_validation() {
    TempDir td;
    const std::vector<int32_t> pt = delta_tokens(2050, 100);
    const std::vector<int32_t> ct = delta_tokens(2200, 100);
    const std::vector<Qwen4ImageKey> imgs = {make_vision_image(1, 100, 256)};
    auto parent = make_vision_snap(pt, imgs, 11);
    auto child = make_vision_snap(ct, imgs, 11);
    const std::string pkey =
        q4_slab_snapshot_cache_key_hex_for_origin_vision(pt, imgs, parent->origin);
    const std::string ckey =
        q4_slab_snapshot_cache_key_hex_for_origin_vision(ct, imgs, child->origin);
    const Q4SlabDeltaParentInfo pi = vision_parent_info(*parent, ct, 1);
    CHECK(pi.shared_full_blocks == 2);
    CHECK(sha256_hex(pi.parent_key) == pkey);

    const std::string full_path = td.path + "/child_full.q4sv";
    const std::string delta_path = td.path + "/child_delta.q4svd";
    save_q4_slab_snapshot_vision(full_path, *child);
    save_q4_slab_snapshot_vision_delta(delta_path, *child, pi, pt, imgs);
    const size_t full_size = std::filesystem::file_size(full_path);
    const size_t delta_size = std::filesystem::file_size(delta_path);
    CHECK(delta_size == q4_slab_snapshot_vision_delta_file_bytes(*child, pi.shared_full_blocks));
    CHECK(full_size == q4_slab_snapshot_vision_file_bytes(*child));
    CHECK(delta_size + 4096 < full_size);
    {
        auto raw = read_whole_file(delta_path);
        CHECK(raw.size() >= kQ4SlabVisionDeltaHeaderBytes);
        CHECK(std::memcmp(raw.data(), "Q4SVD1", 6) == 0);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 8) == 1u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 12) == 512u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 44) == (uint32_t)ct.size());
        CHECK(raw[80] == 0u && raw[81] == 0u && raw[82] == 0u && raw[83] == 0u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 84) == 0u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 88) == 1u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 92) == 48u);
        CHECK(std::memcmp(raw.data() + 96, pi.parent_key.data(), 32) == 0);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 128) == (uint32_t)pt.size());
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 132) == 0u);
        CHECK(raw[136] == 0u && raw[137] == 0u && raw[138] == 1u && raw[139] == 0u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 140) == 2u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 144) == 1u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 148) == 1u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 152) == 48u);
        CHECK(slab_snapshot_cache_detail::get_u32_local(raw.data(), 156) ==
              slab_snapshot_detail::vision_snapshot_images_crc(imgs));
        bool reserved_zero = true;
        for (size_t i = 160; i < kQ4SlabVisionDeltaHeaderBytes; ++i) reserved_zero &= (raw[i] == 0u);
        CHECK(reserved_zero);
        CHECK(slab_snapshot_cache_detail::get_u64_local(raw.data(), 64) ==
              raw.size() - kQ4SlabVisionDeltaHeaderBytes);
    }
    {
        const int fd = ::open(delta_path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        const auto h = read_q4_slab_vision_delta_header_from_fd(fd, delta_path);
        ::close(fd);
        CHECK(h.token_count == (int)ct.size() && h.snap_len == (int)ct.size());
        CHECK(h.origin == parent->origin && h.prefill_split == 0 && !h.pinned_base);
        CHECK(h.parent_key == pi.parent_key && h.parent_token_count == (uint32_t)pt.size());
        CHECK(h.parent_origin == parent->origin && h.parent_prefill_split == 0);
        CHECK(!h.parent_pinned_base && h.parent_images_equal);
        CHECK(h.shared_full_blocks == 2 && h.chain_depth == 1);
        CHECK(h.image_count == 1 && h.images_bytes == 48 && h.parent_image_count == 1 &&
              h.parent_images_bytes == 48);
        CHECK(h.file_bytes == delta_size && h.payload_bytes == delta_size - kQ4SlabVisionDeltaHeaderBytes);
    }
    {
        const int fd = ::open(delta_path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        const auto meta = read_q4_slab_vision_delta_meta_from_fd(fd, delta_path);
        ::close(fd);
        CHECK(meta.header.token_count == (int)ct.size());
        CHECK(meta.images == imgs);
        CHECK(meta.tokens == ct);
        auto dm = slab_snapshot_cache_detail::read_disk_vision_delta_meta(delta_path, ckey);
        CHECK(dm.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta);
        CHECK(dm.tokens == ct && dm.images == imgs);
        CHECK(dm.parent_key == pkey && dm.parent_token_count == (uint32_t)pt.size());
        CHECK(dm.shared_full_blocks == 2 && dm.chain_depth == 1);
        CHECK(dm.geom == slab_snapshot_cache_detail::geom_from_snapshot(*child));
    }
    const auto loaded = load_q4_slab_snapshot_vision_delta(delta_path, *parent);
    CHECK(snapshot_payload_equal(loaded, *child));
    CHECK(loaded.origin == parent->origin && loaded.prefill_split == 0 && !loaded.pinned_base);
    CHECK(loaded.images == imgs);
    CHECK(loaded.snap.k_cache[0].blocks[0].get() == parent->snap.k_cache[0].blocks[0].get());
    CHECK(loaded.snap.k_cache[0].blocks[1].get() == parent->snap.k_cache[0].blocks[1].get());
    CHECK(loaded.snap.k_cache[0].blocks[2].get() != child->snap.k_cache[0].blocks[2].get());
    CHECK(loaded.snap.idx_k_pool[0].blocks[1].get() == parent->snap.idx_k_pool[0].blocks[1].get());

    // SlabSerial origin1 roundtrip keeps origin and parent origin 1.
    {
        auto parent1 = make_vision_snap(pt, imgs, 12, Q4SlabSnapshotOrigin::SlabSerial);
        auto child1 = make_vision_snap(ct, imgs, 12, Q4SlabSnapshotOrigin::SlabSerial);
        const Q4SlabDeltaParentInfo pi1 = vision_parent_info(*parent1, ct, 1);
        const std::string p1 = td.path + "/origin1.q4svd";
        save_q4_slab_snapshot_vision_delta(p1, *child1, pi1, pt, imgs);
        const auto l1 = load_q4_slab_snapshot_vision_delta(p1, *parent1);
        CHECK(snapshot_payload_equal(l1, *child1));
        CHECK(l1.origin == Q4SlabSnapshotOrigin::SlabSerial);
        const int fd = ::open(p1.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        const auto h1 = read_q4_slab_vision_delta_header_from_fd(fd, p1);
        ::close(fd);
        CHECK(h1.origin == Q4SlabSnapshotOrigin::SlabSerial &&
              h1.parent_origin == Q4SlabSnapshotOrigin::SlabSerial);
    }

    // Save-side fail-closed validation.
    auto expect_save_fail = [&](const std::string& name, const Q4SlabSnapshot& s,
                                const Q4SlabDeltaParentInfo& info,
                                const std::vector<int32_t>& parent_tokens,
                                const std::vector<Qwen4ImageKey>& parent_images,
                                const std::string& needle = "Fail-closed") {
        CHECK(throws_containing([&] {
            save_q4_slab_snapshot_vision_delta(td.path + "/" + name, s, info, parent_tokens,
                                               parent_images);
        }, needle));
    };
    {
        auto bad = std::make_shared<Q4SlabSnapshot>(*child);
        bad->snap.k_cache[0].block_bytes = 4095;
        expect_save_fail("bad_canonical.q4svd", *bad, pi, pt, imgs);
    }
    {
        auto bad = std::make_shared<Q4SlabSnapshot>(*child);
        bad->pinned_base = true;
        expect_save_fail("bad_pinned.q4svd", *bad, pi, pt, imgs, "pinned");
        bad = std::make_shared<Q4SlabSnapshot>(*child);
        bad->prefill_split = 64;
        expect_save_fail("bad_split.q4svd", *bad, pi, pt, imgs);
        bad = std::make_shared<Q4SlabSnapshot>(*child);
        bad->has_mtp = true;
        expect_save_fail("bad_mtp.q4svd", *bad, pi, pt, imgs, "MTP");
        bad = std::make_shared<Q4SlabSnapshot>(*child);
        bad->images.clear();
        expect_save_fail("bad_noimg.q4svd", *bad, pi, pt, {}, "image metadata");
        bad = std::make_shared<Q4SlabSnapshot>(*child);
        bad->images = {make_vision_image(2, 100, 256)};
        expect_save_fail("bad_childimg.q4svd", *bad, pi, pt, imgs, "image metadata");
        bad = std::make_shared<Q4SlabSnapshot>(*child);
        bad->snap.gdn_state_dtype = GdnStateDtype::BF16;
        expect_save_fail("bad_dtype.q4svd", *bad, pi, pt, imgs, "dtype");
    }
    {
        auto badpi = pi;
        badpi.parent_key = {};
        expect_save_fail("bad_pkey.q4svd", *child, badpi, pt, imgs, "parent key");
        badpi = pi;
        badpi.parent_token_count = (uint32_t)pt.size() - 1;
        expect_save_fail("bad_pcount.q4svd", *child, badpi, pt, imgs, "parent token count");
        badpi = pi;
        badpi.parent_origin = Q4SlabSnapshotOrigin::SlabSerial;
        expect_save_fail("bad_porigin.q4svd", *child, badpi, pt, imgs, "metadata incompatible");
        badpi = pi;
        badpi.parent_prefill_split = 64;
        expect_save_fail("bad_psplit.q4svd", *child, badpi, pt, imgs, "metadata incompatible");
        badpi = pi;
        badpi.parent_pinned_base = true;
        expect_save_fail("bad_ppinned.q4svd", *child, badpi, pt, imgs, "pinned");
        badpi = pi;
        badpi.shared_full_blocks = 1;
        expect_save_fail("bad_shared.q4svd", *child, badpi, pt, imgs, "shared_full_blocks");
        badpi = pi;
        badpi.chain_depth = 0;
        expect_save_fail("bad_depth0.q4svd", *child, badpi, pt, imgs, "chain_depth");
        badpi.chain_depth = 17;
        expect_save_fail("bad_depth17.q4svd", *child, badpi, pt, imgs, "chain_depth");
        auto wrong_pt = pt;
        wrong_pt[0] = -999;
        expect_save_fail("bad_prefix.q4svd", *child, pi, wrong_pt, imgs, "strict prefix");
        expect_save_fail("bad_pimg.q4svd", *child, pi, pt,
                         {make_vision_image(2, 100, 256)}, "image metadata mismatch");
        expect_save_fail("bad_pimg_order.q4svd", *child, pi, pt,
                         {make_vision_image(1, 100, 256), make_vision_image(2, 200, 16)},
                         "image metadata mismatch");
    }

    // Header/payload tamper, truncation, meta errors and parent mismatches fail closed.
    auto copy_delta = [&](const std::string& name) {
        const std::string p = td.path + "/" + name;
        std::filesystem::copy_file(delta_path, p, std::filesystem::copy_options::overwrite_existing);
        return p;
    };
    auto corrupted = [&](const std::string& what, auto mutator, bool recalc,
                         const std::string& needle) {
        const std::string cp = td.path + "/corrupt_" + what + ".q4svd";
        save_q4_slab_snapshot_vision_delta(cp, *child, pi, pt, imgs);
        auto raw = read_whole_file(cp);
        mutator(raw);
        write_whole_file(cp, raw);
        if (recalc) rewrite_vision_delta_crcs(cp);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_vision_delta(cp, *parent); },
                                needle));
    };
    corrupted("magic", [](auto& r) { r[0] = 'X'; }, false, "bad magic");
    corrupted("version", [](auto& r) { put_u32_le(r, 8, 2); }, false, "unsupported version");
    corrupted("hcrc", [](auto& r) { r[16] ^= 1; }, false, "header CRC");
    corrupted("flags", [](auto& r) { put_u32_le(r, 60, 0); }, true, "flags");
    corrupted("pinned", [](auto& r) { r[81] = 1; }, true, "metadata flags");
    corrupted("split", [](auto& r) { put_u32_le(r, 84, 64); }, true, "prefill_split");
    corrupted("reserved", [](auto& r) { r[200] = 1; }, true, "reserved");
    corrupted("reserved2", [](auto& r) { r[139] = 1; }, true, "reserved");
    corrupted("imgcount", [](auto& r) { put_u32_le(r, 88, 0); }, true, "image_count");
    corrupted("imgbytes", [](auto& r) { put_u32_le(r, 92, 64); }, true, "image metadata bytes");
    corrupted("parent_key_zero", [](auto& r) {
        for (size_t i = 96; i < 128; ++i) r[i] = 0;
    }, true, "parent key");
    corrupted("parent_count", [](auto& r) { put_u32_le(r, 128, 0); }, true, "parent token count");
    corrupted("parent_split", [](auto& r) { put_u32_le(r, 132, 64); }, true, "parent prefill_split");
    corrupted("parent_origin", [](auto& r) { r[136] = 1; }, true, "origin mismatch");
    corrupted("parent_pinned", [](auto& r) { r[137] = 1; }, true, "pinned");
    corrupted("parent_img_equal", [](auto& r) { r[138] = 0; }, true, "images equality");
    corrupted("shared", [](auto& r) { put_u32_le(r, 140, 1); }, true, "shared_full_blocks");
    corrupted("depth", [](auto& r) { put_u32_le(r, 144, 0); }, true, "chain_depth");
    corrupted("parent_img_count", [](auto& r) { put_u32_le(r, 148, 2); }, true, "parent image metadata");
    corrupted("parent_img_bytes", [](auto& r) { put_u32_le(r, 152, 96); }, true, "parent image metadata");
    corrupted("parent_img_crc", [](auto& r) { put_u32_le(r, 156, 0); }, true, "parent image metadata CRC");
    corrupted("truncated", [](auto& r) { r.resize(r.size() / 2); }, false, "Fail-closed");
    corrupted("appended", [](auto& r) { r.push_back(0); }, false, "file size");
    {
        const std::string cp = copy_delta("corrupt_payload.q4svd");
        auto raw = read_whole_file(cp);
        const size_t rank_start = kQ4SlabVisionDeltaHeaderBytes + 8 + 48 + 8 +
                                  ct.size() * sizeof(int32_t) + 8 +
                                  (size_t)child->vocab_size * sizeof(float);
        CHECK(rank_start + 20 < raw.size());
        raw[rank_start + 20] ^= 0x55;
        write_whole_file(cp, raw);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_vision_delta(cp, *parent); },
                                "CRC"));
        const int fd = ::open(cp.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        auto meta = read_q4_slab_vision_delta_meta_from_fd(fd, cp);
        ::close(fd);
        CHECK(meta.tokens == ct && meta.images == imgs);
    }
    {
        const std::string cp = copy_delta("corrupt_meta_digest.q4svd");
        auto raw = read_whole_file(cp);
        for (size_t i = 0; i < 32; ++i) raw[kQ4SlabVisionDeltaHeaderBytes + 8 + i] = 0;
        write_whole_file(cp, raw);
        rewrite_vision_delta_crcs(cp);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_vision_delta(cp, *parent); },
                                "invalid image metadata"));
        const int fd = ::open(cp.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        CHECK(throws_containing([&] { (void)read_q4_slab_vision_delta_meta_from_fd(fd, cp); },
                                "invalid image metadata"));
        ::close(fd);
    }
    {
        const std::string cp = copy_delta("corrupt_meta_crc.q4svd");
        auto raw = read_whole_file(cp);
        put_u32_le(raw, 156, 0);
        write_whole_file(cp, raw);
        rewrite_vision_delta_crcs(cp);
        const int fd = ::open(cp.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        CHECK(throws_containing([&] { (void)read_q4_slab_vision_delta_meta_from_fd(fd, cp); },
                                "image metadata CRC"));
        ::close(fd);
    }
    {
        const std::string cp = copy_delta("parent_child_image_mismatch.q4svd");
        auto raw = read_whole_file(cp);
        const size_t rec = kQ4SlabVisionDeltaHeaderBytes + 8;
        put_u32_le(raw, rec + 32, 101); // prompt_pos changed: valid span, but != parent image
        write_whole_file(cp, raw);
        rewrite_vision_delta_crcs(cp);
        CHECK(throws_containing([&] { (void)load_q4_slab_snapshot_vision_delta(cp, *parent); },
                                "parent/child image metadata"));
    }
    {
        auto bad_parent = std::make_shared<Q4SlabSnapshot>(*parent);
        bad_parent->tokens[0] = -777;
        CHECK(throws_containing([&] {
            (void)load_q4_slab_snapshot_vision_delta(delta_path, *bad_parent);
        }, "strict prefix"));
        bad_parent = std::make_shared<Q4SlabSnapshot>(*parent);
        bad_parent->max_seq += 1;
        CHECK(throws_containing([&] {
            (void)load_q4_slab_snapshot_vision_delta(delta_path, *bad_parent);
        }, "geometry"));
        bad_parent = std::make_shared<Q4SlabSnapshot>(*parent);
        bad_parent->origin = Q4SlabSnapshotOrigin::SlabSerial;
        CHECK(throws_containing([&] {
            (void)load_q4_slab_snapshot_vision_delta(delta_path, *bad_parent);
        }, "origin/split"));
        bad_parent = std::make_shared<Q4SlabSnapshot>(*parent);
        bad_parent->pinned_base = true;
        CHECK(throws_containing([&] {
            (void)load_q4_slab_snapshot_vision_delta(delta_path, *bad_parent);
        }, "origin/split/pinned"));
        bad_parent = std::make_shared<Q4SlabSnapshot>(*parent);
        bad_parent->images = {make_vision_image(2, 100, 256)};
        CHECK(throws_containing([&] {
            (void)load_q4_slab_snapshot_vision_delta(delta_path, *bad_parent);
        }, "parent image"));
        bad_parent = std::make_shared<Q4SlabSnapshot>(*parent);
        bad_parent->snap.k_cache[0].block_bytes = 1;
        CHECK(throws_containing([&] {
            (void)load_q4_slab_snapshot_vision_delta(delta_path, *bad_parent);
        }, "Fail-closed"));
    }
}

void test_vision_delta_disabled_chain_and_fallbacks() {
    const std::vector<int32_t> t1024 = delta_tokens(1024, 100);
    const std::vector<int32_t> t2050 = delta_tokens(2050, 100);
    const std::vector<int32_t> t3100 = delta_tokens(3100, 100);
    const std::vector<int32_t> t4150 = delta_tokens(4150, 100);
    const std::vector<int32_t> t5200 = delta_tokens(5200, 100);
    const std::vector<int32_t> t6250 = delta_tokens(6250, 100);
    const std::vector<int32_t> t7300 = delta_tokens(7300, 100);
    const std::vector<Qwen4ImageKey> imgs = {make_vision_image(1, 100, 256)};
    auto s2050 = make_vision_snap(t2050, imgs, 11);
    auto s3100 = make_vision_snap(t3100, imgs, 11);
    auto s4150 = make_vision_snap(t4150, imgs, 11);
    auto s5200 = make_vision_snap(t5200, imgs, 11);
    auto s6250 = make_vision_snap(t6250, imgs, 11);
    auto s7300 = make_vision_snap(t7300, imgs, 11);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*s7300) * 2;
    const auto key_for = [&](const std::vector<int32_t>& t,
                             Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched) {
        return q4_slab_snapshot_cache_key_hex_for_origin_vision(t, imgs, origin);
    };

    // DELTA=0: vision stays full .q4sv exactly as T40 even with an eligible prefix parent.
    {
        TempDir td;
        auto cfg = vision_disk_cfg(td.path, 4, ent * 16, 16, 64ULL << 20, true);
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.store_vision(s2050, true));
        CHECK(c.store_vision(s3100, true));
        const std::string k1 = key_for(t2050), k2 = key_for(t3100);
        CHECK(std::filesystem::exists(td.path + "/" + k1 + ".q4sv"));
        CHECK(std::filesystem::exists(td.path + "/" + k2 + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + k2 + ".q4svd"));
        CHECK(c.disk_vision_entries() == 2 && c.disk_vision_full_entries() == 2 &&
              c.disk_vision_delta_entries() == 0);
        CHECK(c.disk_vision_bytes() ==
              q4_slab_snapshot_vision_file_bytes(*s2050) +
                  q4_slab_snapshot_vision_file_bytes(*s3100));
        CHECK(c.vision_disk_writes() == 2 && c.vision_full_disk_writes() == 2 &&
              c.vision_delta_disk_writes() == 0 && c.vision_delta_fallbacks() == 0);
        // Leftover .q4svd and .q4svd.tmp are ignored and untouched while DELTA=0.
        save_q4_slab_snapshot_vision_delta(td.path + "/" + key_for(t4150) + ".q4svd", *s4150,
                                           vision_parent_info(*s3100, t4150, 1), t3100, imgs);
        write_whole_file(td.path + "/" + k2 + ".q4svd.tmp.55", {1, 2, 3});
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_entries() == 2 && reopen.disk_vision_delta_entries() == 0);
        CHECK(std::filesystem::exists(td.path + "/" + key_for(t4150) + ".q4svd"));
        CHECK(std::filesystem::exists(td.path + "/" + k2 + ".q4svd.tmp.55"));
        CHECK(reopen.find_exact_vision(t4150, imgs) == nullptr);
    }
    // DELTA=1: full root + delta children, depth cap fallback to full .q4sv with logged reason.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent * 32, 16, 256ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache c(cfg);
            CHECK(c.store_vision(s2050, true));
            CHECK(std::filesystem::exists(td.path + "/" + key_for(t2050) + ".q4sv"));
            CHECK(!std::filesystem::exists(td.path + "/" + key_for(t2050) + ".q4svd"));
            CHECK(c.vision_delta_fallbacks() == 1);
            CHECK(c.store_vision(s3100, true));
            CHECK(c.store_vision(s4150, true));
            CHECK(c.store_vision(s5200, true));
            CHECK(c.store_vision(s6250, true));
            const std::string k3100 = key_for(t3100);
            const std::string k4150 = key_for(t4150);
            const std::string k5200 = key_for(t5200);
            const std::string k6250 = key_for(t6250);
            CHECK(std::filesystem::exists(td.path + "/" + k3100 + ".q4svd"));
            CHECK(std::filesystem::exists(td.path + "/" + k4150 + ".q4svd"));
            CHECK(std::filesystem::exists(td.path + "/" + k5200 + ".q4svd"));
            CHECK(std::filesystem::exists(td.path + "/" + k6250 + ".q4svd"));
            CHECK(!std::filesystem::exists(td.path + "/" + k3100 + ".q4sv"));
            CHECK(c.disk_vision_entries() == 5 && c.disk_vision_full_entries() == 1 &&
                  c.disk_vision_delta_entries() == 4);
            CHECK(c.vision_disk_writes() == 5 && c.vision_full_disk_writes() == 1 &&
                  c.vision_delta_disk_writes() == 4 && c.vision_delta_fallbacks() == 1);
            CHECK(c.disk_vision_bytes() == c.disk_vision_full_bytes() + c.disk_vision_delta_bytes());
            CHECK(c.disk_vision_full_bytes() == q4_slab_snapshot_vision_file_bytes(*s2050));
            CHECK(c.disk_vision_delta_bytes() ==
                  q4_slab_snapshot_vision_delta_file_bytes(*s3100, 2) +
                      q4_slab_snapshot_vision_delta_file_bytes(*s4150, 3) +
                      q4_slab_snapshot_vision_delta_file_bytes(*s5200, 4) +
                      q4_slab_snapshot_vision_delta_file_bytes(*s6250, 5));
            CHECK(c.disk_entries() == 5 && c.disk_bytes() == c.disk_vision_bytes());
            CHECK(c.disk_delta_entries() == 0 && c.delta_disk_writes() == 0);
            {
                const int fd = ::open((td.path + "/" + k6250 + ".q4svd").c_str(), O_RDONLY);
                CHECK(fd >= 0);
                const auto h = read_q4_slab_vision_delta_header_from_fd(fd, k6250 + ".q4svd");
                ::close(fd);
                CHECK(h.chain_depth == 4 && h.parent_token_count == (uint32_t)t5200.size());
                CHECK(h.shared_full_blocks == 5);
                CHECK(sha256_hex(h.parent_key) == k5200);
            }
            // Depth cap 4: the depth-4 ancestor (s6250) is rejected; the best eligible ancestor
            // (s5200 depth 3) is selected so the chain still ends at depth <= max_depth.
            CHECK(c.store_vision(s7300, true));
            CHECK(std::filesystem::exists(td.path + "/" + key_for(t7300) + ".q4svd"));
            {
                const int fd = ::open((td.path + "/" + key_for(t7300) + ".q4svd").c_str(), O_RDONLY);
                CHECK(fd >= 0);
                const auto h = read_q4_slab_vision_delta_header_from_fd(fd, key_for(t7300));
                ::close(fd);
                CHECK(h.chain_depth == 4 && sha256_hex(h.parent_key) == key_for(t5200));
                CHECK(h.shared_full_blocks == 5);
            }
            CHECK(c.disk_vision_entries() == 6 && c.disk_vision_full_entries() == 1 &&
                  c.disk_vision_delta_entries() == 5);
            CHECK(c.vision_delta_fallbacks() == 1);
        }
        // Restart scan validates the graph; recursive disk exact load depth 1..4 during one cache lifetime.
        {
            Q4SlabSnapshotCache c(cfg);
            CHECK(c.disk_vision_entries() == 6 && c.disk_vision_entries() ==
                  c.disk_vision_full_entries() + c.disk_vision_delta_entries());
            bool from_mem = true;
            auto h = c.find_exact_vision(t6250, imgs, &from_mem);
            CHECK(h && !from_mem);
            CHECK(snapshot_payload_equal(*h, *s6250));
            c.clear_memory();
            from_mem = true;
            h = c.find_exact_vision(t4150, imgs, &from_mem);
            CHECK(h && !from_mem && snapshot_payload_equal(*h, *s4150));
            c.clear_memory();
            h = c.find_exact_vision(t7300, imgs, &from_mem);
            CHECK(h && !from_mem && snapshot_payload_equal(*h, *s7300));
            c.clear_memory();
            // Exact/prefix lookup accept both .q4sv and .q4svd entries identically.
            std::vector<int32_t> ext = t4150;
            ext.push_back(123456);
            auto pm = c.find_longest_prefix_vision(ext, imgs, 1, &from_mem);
            CHECK(pm.snapshot && !from_mem && pm.prefix_len == (int)t4150.size());
            CHECK(pm.images == imgs && pm.prefill_split == 0 && !pm.pinned_base);
            CHECK(snapshot_payload_equal(*pm.snapshot, *s4150));
            CHECK(c.find_longest_prefix_vision(ext, {make_vision_image(2, 100, 256)}, 1).snapshot ==
                  nullptr);
            CHECK(c.find_exact_vision(t4150, {make_vision_image(2, 100, 256)}) == nullptr);
            CHECK(c.find_exact(t4150) == nullptr);
            CHECK(c.find_longest_prefix(ext.data(), (int)ext.size(), 1).snapshot == nullptr);
            // Image added beyond the prefix or crossing the boundary never matches.
            const std::vector<Qwen4ImageKey> imgs_two = {
                make_vision_image(1, 100, 256), make_vision_image(2, 4150, 2)};
            std::vector<int32_t> ext_img = ext;
            ext_img.push_back(7);
            CHECK(c.find_longest_prefix_vision(ext_img, imgs_two, 1).snapshot == nullptr);
        }
        // Lowered DELTA_MAX_DEPTH fails closed at startup for an existing depth-4 chain.
        {
            auto tight = vision_delta_disk_cfg(td.path, 4, ent * 32, 16, 256ULL << 20, true, 3);
            CHECK(throws_containing([&] { Q4SlabSnapshotCache c(tight); }, "depth"));
        }
    }
    // Parent must be same origin: origin0 parent never feeds an origin1 delta; origin1 chain works.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent * 32, 16, 256ULL << 20, true, 4);
        Q4SlabSnapshotCache c(cfg);
        auto parent0 = make_vision_snap(t2050, imgs, 21, Q4SlabSnapshotOrigin::PrefillBatched);
        auto child0 = make_vision_snap(t3100, imgs, 21, Q4SlabSnapshotOrigin::PrefillBatched);
        auto parent1 = make_vision_snap(t2050, imgs, 22, Q4SlabSnapshotOrigin::SlabSerial);
        auto child1 = make_vision_snap(t3100, imgs, 22, Q4SlabSnapshotOrigin::SlabSerial);
        CHECK(c.store_vision(parent0, true));
        CHECK(c.store_vision(child0, true));
        CHECK(std::filesystem::exists(td.path + "/" +
                                      key_for(t3100, Q4SlabSnapshotOrigin::PrefillBatched) + ".q4svd"));
        CHECK(c.store_vision(parent1, true)); // no origin1 parent yet -> full .q4sv
        CHECK(std::filesystem::exists(td.path + "/" +
                                      key_for(t2050, Q4SlabSnapshotOrigin::SlabSerial) + ".q4sv"));
        CHECK(c.store_vision(child1, true));
        const std::string child1_key = key_for(t3100, Q4SlabSnapshotOrigin::SlabSerial);
        CHECK(std::filesystem::exists(td.path + "/" + child1_key + ".q4svd"));
        const int fd = ::open((td.path + "/" + child1_key + ".q4svd").c_str(), O_RDONLY);
        CHECK(fd >= 0);
        const auto h = read_q4_slab_vision_delta_header_from_fd(fd, child1_key + ".q4svd");
        ::close(fd);
        CHECK(h.origin == Q4SlabSnapshotOrigin::SlabSerial &&
              h.parent_origin == Q4SlabSnapshotOrigin::SlabSerial);
        // Origin preference for exact lookup: origin0 wins when both exist for same tokens/images.
        auto hit = c.find_exact_vision(t2050, imgs);
        CHECK(hit && hit->origin == Q4SlabSnapshotOrigin::PrefillBatched);
        c.clear_memory();
        auto hit1 = c.find_exact_vision(t3100, imgs);
        CHECK(hit1 && hit1->origin == Q4SlabSnapshotOrigin::PrefillBatched);
    }
    // Different image metadata, reordered images and non-prefix / noncanonical / threshold
    // all fall back to full .q4sv (never mix image sets).
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent * 32, 16, 256ULL << 20, true, 4);
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.store_vision(s2050, true));
        const uint64_t base_fallbacks = c.vision_delta_fallbacks();
        auto diff = make_vision_snap(t3100, {make_vision_image(9, 100, 256)}, 11);
        const std::string kdiff =
            q4_slab_snapshot_cache_key_hex_for_origin_vision(t3100, diff->images, diff->origin);
        CHECK(c.store_vision(diff, true));
        CHECK(std::filesystem::exists(td.path + "/" + kdiff + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kdiff + ".q4svd"));
        CHECK(c.vision_delta_fallbacks() == base_fallbacks + 1);
        // Divergent tokens with same images: not a strict prefix.
        auto diverge_tok = t3100;
        diverge_tok[2049] = -4242;
        auto diverge = make_vision_snap(diverge_tok, imgs, 11);
        const std::string kdiv = q4_slab_snapshot_cache_key_hex_vision(diverge_tok, imgs);
        CHECK(c.store_vision(diverge, true));
        CHECK(std::filesystem::exists(td.path + "/" + kdiv + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kdiv + ".q4svd"));
        // Noncanonical COW layout fallback.
        auto noncanon = std::make_shared<Q4SlabSnapshot>(*s3100);
        noncanon->snap.k_cache[0].block_bytes = 4095;
        const std::string knon =
            q4_slab_snapshot_cache_key_hex_for_origin_vision(noncanon->tokens, noncanon->images,
                                                             noncanon->origin);
        CHECK(c.store_vision(noncanon, true));
        CHECK(std::filesystem::exists(td.path + "/" + knon + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + knon + ".q4svd"));
        // Two-image identical chain deltas; reordered image set never deltas.
        const std::vector<Qwen4ImageKey> imgs2 = {make_vision_image(1, 100, 256),
                                                  make_vision_image(2, 400, 16)};
        auto p2 = make_vision_snap(t2050, imgs2, 31);
        auto c2 = make_vision_snap(t3100, imgs2, 31);
        const std::string kp2 = q4_slab_snapshot_cache_key_hex_vision(t2050, imgs2);
        const std::string kc2 = q4_slab_snapshot_cache_key_hex_vision(t3100, imgs2);
        CHECK(c.store_vision(p2, true));
        CHECK(c.store_vision(c2, true));
        CHECK(std::filesystem::exists(td.path + "/" + kp2 + ".q4sv"));
        CHECK(std::filesystem::exists(td.path + "/" + kc2 + ".q4svd"));
        const std::vector<Qwen4ImageKey> imgs2_rev = {imgs2[1], imgs2[0]};
        CHECK(throws_containing([&] {
            (void)q4_slab_snapshot_cache_key_hex_vision(t3100, imgs2_rev);
        }, "image metadata"));
        auto c2rev = make_vision_snap(t3100, imgs2_rev, 31);
        CHECK(throws_containing([&] { (void)c.store_vision(c2rev, true); }, "image metadata"));
    }
    // Threshold fallback: minimal canonical COW blocks with a 1-block parent and a long child.
    {
        TempDir td;
        const std::vector<int32_t> p1024 = delta_tokens(1024, 700);
        const std::vector<int32_t> c10000 = delta_tokens(10000, 700);
        auto parent = make_minimal_cow_vision_snap(p1024, imgs, 41);
        auto child = make_minimal_cow_vision_snap(c10000, imgs, 41);
        const size_t ent_t = q4_slab_snapshot_cache_entry_bytes(*child) * 2;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent_t, 8, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.store_vision(parent, true));
        const std::string kp = q4_slab_snapshot_cache_key_hex_vision(p1024, imgs);
        const std::string kc = q4_slab_snapshot_cache_key_hex_vision(c10000, imgs);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        const size_t full_bytes = q4_slab_snapshot_vision_file_bytes(*child);
        const size_t delta_bytes = q4_slab_snapshot_vision_delta_file_bytes(*child, 1);
        CHECK(full_bytes - delta_bytes < std::max<size_t>(1, full_bytes / 8));
        CHECK(c.store_vision(child, true));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(c.vision_delta_fallbacks() == 2);
        Q4SlabSnapshotCache reopen(cfg);
        auto h = reopen.find_exact_vision(c10000, imgs);
        CHECK(h && snapshot_payload_equal(*h, *child));
    }
    // Async chain: parent committed via flush_disk() then child delta; pending uncommitted parent
    // never becomes a delta parent.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent * 16, 16, 256ULL << 20, false, 4);
        {
            Q4SlabSnapshotCache c(cfg);
            CHECK(c.store_vision(s2050, true));
            c.flush_disk();
            CHECK(std::filesystem::exists(td.path + "/" + key_for(t2050) + ".q4sv"));
            CHECK(c.store_vision(s3100, true));
            c.flush_disk();
            CHECK(std::filesystem::exists(td.path + "/" + key_for(t3100) + ".q4svd"));
            CHECK(c.vision_delta_disk_writes() == 1 && c.vision_full_disk_writes() == 1);
        }
        Q4SlabSnapshotCache reopen(cfg);
        auto h = reopen.find_exact_vision(t3100, imgs);
        CHECK(h && snapshot_payload_equal(*h, *s3100));
    }
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent * 16, 16, 256ULL << 20, false, 4);
        auto gate = std::make_shared<LoadGate>();
        cfg.disk_write_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.store_vision(s2050, true));
        gate->wait_entered();
        // Parent is still pending (not committed); child must fall back to full .q4sv.
        CHECK(c.store_vision(s3100, true));
        gate->release();
        c.flush_disk();
        CHECK(std::filesystem::exists(td.path + "/" + key_for(t2050) + ".q4sv"));
        CHECK(std::filesystem::exists(td.path + "/" + key_for(t3100) + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + key_for(t3100) + ".q4svd"));
        CHECK(c.vision_delta_disk_writes() == 0 && c.vision_full_disk_writes() == 2);
    }
}

void test_vision_delta_resident_preview_eviction_and_scan() {
    const std::vector<int32_t> pt = delta_tokens(2050, 200);
    const std::vector<int32_t> ct = delta_tokens(3100, 200);
    const std::vector<int32_t> gt = delta_tokens(4150, 200);
    const std::vector<Qwen4ImageKey> imgs = {make_vision_image(3, 100, 256)};
    auto parent = make_vision_snap(pt, imgs, 51);
    auto child = make_vision_snap(ct, imgs, 51);
    auto grand = make_vision_snap(gt, imgs, 51);
    const std::string kp = q4_slab_snapshot_cache_key_hex_vision(pt, imgs);
    const std::string kc = q4_slab_snapshot_cache_key_hex_vision(ct, imgs);
    const std::string kg = q4_slab_snapshot_cache_key_hex_vision(gt, imgs);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*grand) * 8;

    // Preview/ticket for .q4svd with parent/parent-chain fds pinned, unlink race safety.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
            CHECK(seed.store_vision(grand, true));
        }
        auto gate = std::make_shared<CondGate>();
        cfg.disk_load_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache c(cfg);
        auto p = c.preview_exact_vision(gt, imgs);
        CHECK(p.disk_match && p.has_open_fd() && p.vision_layout() && p.vision_delta_layout() &&
              p.delta_layout());
        CHECK(p.layout == slab_snapshot_cache_detail::DiskLayout::VisionDelta);
        CHECK(p.key_hex == kg && p.filename == kg + ".q4svd");
        CHECK(p.images == imgs && p.parent_key == kc && p.parent_token_count == (uint32_t)ct.size());
        CHECK(p.shared_full_blocks == 3 && p.chain_depth == 2);
        gate->arm();
        auto t = c.start_load(p);
        gate->wait_entered();
        std::filesystem::remove(td.path + "/" + kp + ".q4sv");
        std::filesystem::remove(td.path + "/" + kc + ".q4svd");
        std::filesystem::remove(td.path + "/" + kg + ".q4svd");
        gate->release();
        auto snap = t.wait();
        CHECK(snap && snapshot_payload_equal(*snap, *grand));
        CHECK(c.memory_entries() == 1);
        auto hit = c.find_exact_vision(gt, imgs);
        CHECK(hit != nullptr);
        auto snap2 = t.wait();
        CHECK(snap2.get() == snap.get());
    }
    // Eviction of the gated vision delta child while loading: opened fds keep bytes valid.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 2, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
        }
        auto gate = std::make_shared<CondGate>();
        cfg.disk_load_test_hook = [gate] { (*gate)(); };
        Q4SlabSnapshotCache c(cfg);
        auto p = c.preview_exact_vision(ct, imgs);
        CHECK(p.disk_match && p.vision_delta_layout());
        gate->arm();
        auto t = c.start_load(p);
        gate->wait_entered();
        const std::vector<int32_t> ut = delta_tokens(190, 904);
        auto unrelated = make_snap(ut, 81);
        const std::string ku = q4_slab_snapshot_cache_key_hex(ut);
        CHECK(c.store(unrelated, true)); // evicts leaf vision delta; non-leaf parent protected
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(std::filesystem::exists(td.path + "/" + ku + ".q4sl"));
        gate->release();
        auto snap = t.wait();
        CHECK(snap && snapshot_payload_equal(*snap, *child));
        CHECK(c.memory_entries() == 2);
    }
    // Resident RAM parent fast path: parent file on disk may be corrupt; prefix blocks shared.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
        }
        Q4SlabSnapshotCache c(cfg);
        bool from_mem = true;
        auto ph = c.find_exact_vision(pt, imgs, &from_mem);
        CHECK(ph && !from_mem);
        // Corrupt the parent file payload on disk; resident parent avoids reading it.
        {
            const std::string ppath = td.path + "/" + kp + ".q4sv";
            auto raw = read_whole_file(ppath);
            const size_t rank_start = kQ4SlabVisionHeaderBytes + 8 + 48 + 8 +
                                      pt.size() * sizeof(int32_t) + 8 +
                                      (size_t)ph->vocab_size * sizeof(float);
            raw[rank_start + 20] ^= 0x44;
            write_whole_file(ppath, raw);
        }
        from_mem = true;
        auto ch = c.find_exact_vision(ct, imgs, &from_mem);
        CHECK(ch && !from_mem && snapshot_payload_equal(*ch, *child));
        CHECK(ch->snap.k_cache[0].blocks[0].get() == ph->snap.k_cache[0].blocks[0].get());
        CHECK(ch->snap.v_cache[0].blocks[1].get() == ph->snap.v_cache[0].blocks[1].get());
        CHECK(ch->snap.k_cache[0].blocks.back().get() != ph->snap.k_cache[0].blocks.back().get());
        CHECK(c.memory_entries() == 2);
        CHECK(c.memory_bytes() < q4_slab_snapshot_cache_entry_bytes(*ph) +
                                    q4_slab_snapshot_cache_entry_bytes(*ch));
        c.clear_memory();
        CHECK(throws_containing([&] { (void)c.find_exact_vision(pt, imgs); }, "Fail-closed"));
    }
    // Preview/ticket resident parent fast path succeeds despite corrupt parent file.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
        }
        Q4SlabSnapshotCache c(cfg);
        auto ph2 = c.find_exact_vision(pt, imgs);
        CHECK(ph2 != nullptr);
        {
            auto raw = read_whole_file(td.path + "/" + kp + ".q4sv");
            raw[raw.size() - 100] ^= 0x44;
            write_whole_file(td.path + "/" + kp + ".q4sv", raw);
        }
        auto pv = c.preview_exact_vision(ct, imgs);
        CHECK(pv.disk_match && pv.vision_delta_layout() && pv.has_open_fd());
        auto t = c.start_load(pv);
        auto ch2 = t.wait();
        CHECK(ch2 && snapshot_payload_equal(*ch2, *child));
        CHECK(ch2->snap.k_cache[0].blocks[0].get() == ph2->snap.k_cache[0].blocks[0].get());
    }
    // Corrupt parent payload CRC (non-resident) / corrupt child payload CRC fail closed on wait().
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
        }
        {
            const std::string ppath = td.path + "/" + kp + ".q4sv";
            auto raw = read_whole_file(ppath);
            const size_t rank_start = kQ4SlabVisionHeaderBytes + 8 + 48 + 8 +
                                      pt.size() * sizeof(int32_t) + 8 +
                                      (size_t)parent->vocab_size * sizeof(float);
            raw[rank_start + 20] ^= 0x44;
            write_whole_file(ppath, raw);
        }
        Q4SlabSnapshotCache c(cfg);
        auto p = c.preview_exact_vision(ct, imgs);
        CHECK(p.disk_match && p.has_open_fd());
        auto t = c.start_load(p);
        CHECK(throws_containing([&] { (void)t.wait(); }, "CRC"));
        CHECK(c.memory_entries() == 0);
    }
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
        }
        {
            const std::string cpath = td.path + "/" + kc + ".q4svd";
            auto raw = read_whole_file(cpath);
            const size_t rank_start = kQ4SlabVisionDeltaHeaderBytes + 8 + 48 + 8 +
                                      ct.size() * sizeof(int32_t) + 8 +
                                      (size_t)child->vocab_size * sizeof(float);
            raw[rank_start + 20] ^= 0x33;
            write_whole_file(cpath, raw);
        }
        Q4SlabSnapshotCache c(cfg);
        auto p = c.preview_exact_vision(ct, imgs);
        CHECK(p.disk_match && p.vision_delta_layout());
        auto t = c.start_load(p);
        CHECK(throws_containing([&] { (void)t.wait(); }, "CRC"));
        CHECK(c.memory_entries() == 0);
    }
    // Startup vision delta graph validation: orphan, wrong depth, parent image/token mismatch,
    // duplicate key full+delta, invalid header/key fail closed.
    {
        TempDir td;
        const std::vector<Qwen4ImageKey> other_imgs = {make_vision_image(4, 100, 256)};
        auto child_other = make_vision_snap(ct, other_imgs, 51);
        const std::string kc_other = q4_slab_snapshot_cache_key_hex_vision(ct, other_imgs);
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        // Child delta filename/header/images are self-consistent (other images) but point at the
        // existing parent entry whose images differ.
        Q4SlabDeltaParentInfo bogus_pi = vision_parent_info(*parent, ct, 1);
        save_q4_slab_snapshot_vision_delta(td.path + "/" + kc_other + ".q4svd", *child_other,
                                           bogus_pi, pt, other_imgs);
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "image metadata mismatch"));
    }
    {
        TempDir td;
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        Q4SlabDeltaParentInfo pi = vision_parent_info(*parent, ct, 1);
        save_q4_slab_snapshot_vision_delta(td.path + "/" + kc + ".q4svd", *child, pi, pt, imgs);
        // Orphan child (parent file removed).
        std::filesystem::remove(td.path + "/" + kp + ".q4sv");
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "orphan"));
    }
    {
        TempDir td;
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        Q4SlabDeltaParentInfo pi = vision_parent_info(*parent, ct, 1);
        save_q4_slab_snapshot_vision_delta(td.path + "/" + kc + ".q4svd", *child, pi, pt, imgs);
        // Depth mismatch (child claims depth 2 over a full root).
        auto raw = read_whole_file(td.path + "/" + kc + ".q4svd");
        put_u32_le(raw, 144, 2);
        write_whole_file(td.path + "/" + kc + ".q4svd", raw);
        rewrite_vision_delta_crcs(td.path + "/" + kc + ".q4svd");
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "chain depth"));
    }
    {
        TempDir td;
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        Q4SlabDeltaParentInfo pi = vision_parent_info(*parent, ct, 1);
        save_q4_slab_snapshot_vision_delta(td.path + "/" + kc + ".q4svd", *child, pi, pt, imgs);
        // Duplicate key full + delta.
        save_q4_slab_snapshot_vision(td.path + "/" + kc + ".q4sv", *child);
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "duplicate"));
    }
    {
        TempDir td;
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        write_whole_file(td.path + "/not-a-key.q4svd", {1, 2, 3});
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "invalid vision delta"));
    }
    {
        TempDir td;
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        Q4SlabDeltaParentInfo pi = vision_parent_info(*parent, ct, 1);
        save_q4_slab_snapshot_vision_delta(td.path + "/" + kc + ".q4svd", *child, pi, pt, imgs);
        // Tampered parent_key -> points to a different existing text-less key / missing parent.
        auto raw = read_whole_file(td.path + "/" + kc + ".q4svd");
        for (size_t i = 96; i < 128; ++i) raw[i] = (uint8_t)(i * 3 + 1);
        write_whole_file(td.path + "/" + kc + ".q4svd", raw);
        rewrite_vision_delta_crcs(td.path + "/" + kc + ".q4svd");
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "Fail-closed"));
    }
    {
        TempDir td;
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        Q4SlabDeltaParentInfo pi = vision_parent_info(*parent, ct, 1);
        save_q4_slab_snapshot_vision_delta(td.path + "/" + kc + ".q4svd", *child, pi, pt, imgs);
        // Parent token prefix mismatch: create a different parent with same token count but diverging.
        auto bad_pt = pt;
        bad_pt[2049] = -5555;
        auto bad_parent = make_vision_snap(bad_pt, imgs, 53);
        const std::string kbp = q4_slab_snapshot_cache_key_hex_vision(bad_pt, imgs);
        save_q4_slab_snapshot_vision(td.path + "/" + kbp + ".q4sv", *bad_parent);
        auto raw = read_whole_file(td.path + "/" + kc + ".q4svd");
        const Sha256Digest bp_digest =
            q4_slab_snapshot_cache_key_for_origin_vision(bad_pt, imgs, Q4SlabSnapshotOrigin::PrefillBatched);
        std::memcpy(raw.data() + 96, bp_digest.data(), 32);
        write_whole_file(td.path + "/" + kc + ".q4svd", raw);
        rewrite_vision_delta_crcs(td.path + "/" + kc + ".q4svd");
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "strict prefix"));
    }

    // Leaf-first eviction protects non-leaf vision parents and cascades leaves in order.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 3, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
            CHECK(seed.store_vision(grand, true));
            CHECK(seed.disk_vision_entries() == 3 && seed.disk_vision_delta_entries() == 2);
        }
        Q4SlabSnapshotCache c(cfg);
        const std::vector<int32_t> ut = delta_tokens(150, 900);
        auto unrelated = make_snap(ut, 77);
        const std::string ku = q4_slab_snapshot_cache_key_hex(ut);
        CHECK(c.store(unrelated, true));
        CHECK(c.disk_vision_entries() == 2 && c.disk_vision_full_entries() == 1 &&
              c.disk_vision_delta_entries() == 1);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(!std::filesystem::exists(td.path + "/" + kg + ".q4svd"));
        CHECK(std::filesystem::exists(td.path + "/" + ku + ".q4sl"));
        const std::vector<int32_t> ut2 = delta_tokens(160, 901);
        auto unrelated2 = make_snap(ut2, 78);
        CHECK(c.store(unrelated2, true));
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(c.disk_vision_entries() == 1 && c.disk_vision_full_entries() == 1);
    }
    // Physical byte budget counts delta file bytes and evicts the leaf, keeping the chain root.
    {
        TempDir td;
        const size_t pbytes = q4_slab_snapshot_vision_file_bytes(*parent);
        const size_t cbytes = q4_slab_snapshot_vision_delta_file_bytes(*child, 2);
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, pbytes + cbytes, true, 4);
        Q4SlabSnapshotCache seed(cfg);
        CHECK(seed.store_vision(parent, true));
        CHECK(seed.store_vision(child, true));
        CHECK(seed.disk_bytes() == pbytes + cbytes);
        CHECK(seed.disk_vision_bytes() == pbytes + cbytes);
        CHECK(seed.disk_vision_full_bytes() == pbytes &&
              seed.disk_vision_delta_bytes() == cbytes);
        const std::vector<int32_t> ut = delta_tokens(170, 902);
        auto unrelated = make_snap(ut, 79);
        CHECK(seed.store(unrelated, true));
        CHECK(seed.disk_vision_entries() == 1);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(seed.disk_bytes() <= cfg.disk_max_bytes);
    }
    // Replacement of a vision parent cascades its delta descendants; replacement delta stays valid.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.store_vision(parent, true));
        CHECK(c.store_vision(child, true));
        CHECK(c.store_vision(grand, true));
        CHECK(c.disk_vision_entries() == 3);
        auto parent_new = make_vision_snap(pt, imgs, 61);
        CHECK(c.store_vision(parent_new, true));
        CHECK(c.disk_vision_entries() == 1 && c.disk_vision_full_entries() == 1);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(!std::filesystem::exists(td.path + "/" + kg + ".q4svd"));
        CHECK(c.store_vision(child, true));
        CHECK(c.store_vision(grand, true));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        auto child_new = make_vision_snap(ct, imgs, 62);
        CHECK(c.store_vision(child_new, true));
        CHECK(c.disk_vision_entries() == 2 && c.disk_vision_delta_entries() == 1);
        CHECK(!std::filesystem::exists(td.path + "/" + kg + ".q4svd"));
        Q4SlabSnapshotCache reopen(cfg);
        auto hc = reopen.find_exact_vision(ct, imgs);
        CHECK(hc && hc->prefill_logits == child_new->prefill_logits);
    }
    // Pinned text system base + vision delta coexistence: unpinned leaf delta evicts first.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent * 2, 3, 64ULL << 20, true, 4);
        cfg.system_map = 1;
        const std::vector<int32_t> pinned_tok = delta_tokens(2112, 500);
        auto pinned = make_cow_snap(pinned_tok, 71, Q4SlabSnapshotOrigin::PrefillBatched, 2112);
        pinned->pinned_base = true;
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.store(pinned, true));
        CHECK(c.store_vision(parent, true));
        CHECK(c.store_vision(child, true));
        CHECK(c.disk_entries() == 3);
        // Force one eviction: pinned base + non-leaf vision parent are protected, leaf delta evicts.
        const std::vector<int32_t> ut = delta_tokens(180, 903);
        auto unrelated = make_snap(ut, 80);
        CHECK(c.store(unrelated, true));
        CHECK(std::filesystem::exists(td.path + "/" +
                                      q4_slab_snapshot_cache_key_hex(pinned_tok) + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(c.disk_pinned_entries() == 1);
    }
    // Rollback: VISION=0 ignores .q4sv/.q4svd and tmp without deleting; VISION=1 DELTA=0 ignores
    // .q4svd/.tmp, cleans .q4sv tmp; VISION=1 DELTA=1 scans both and cleans .q4svd tmp.
    {
        TempDir td;
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        Q4SlabDeltaParentInfo pi = vision_parent_info(*parent, ct, 1);
        save_q4_slab_snapshot_vision_delta(td.path + "/" + kc + ".q4svd", *child, pi, pt, imgs);
        write_whole_file(td.path + "/" + kc + ".q4svd.tmp.88", {4, 5, 6});
        write_whole_file(td.path + "/" + kp + ".q4sv.tmp.77", {7, 8, 9});
        {
            auto cfg0 = disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true);
            Q4SlabSnapshotCache c(cfg0);
            CHECK(c.disk_entries() == 0);
            CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
            CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
            CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4svd.tmp.88"));
            CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv.tmp.77"));
        }
        {
            auto cfg1 = vision_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true);
            Q4SlabSnapshotCache c(cfg1);
            CHECK(c.disk_vision_entries() == 1 && c.disk_vision_full_entries() == 1 &&
                  c.disk_vision_delta_entries() == 0);
            CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
            CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4svd.tmp.88"));
            CHECK(!std::filesystem::exists(td.path + "/" + kp + ".q4sv.tmp.77"));
            CHECK(c.find_exact_vision(ct, imgs) == nullptr);
        }
        {
            auto cfg2 = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
            Q4SlabSnapshotCache c(cfg2);
            CHECK(c.disk_vision_entries() == 2 && c.disk_vision_delta_entries() == 1);
            CHECK(!std::filesystem::exists(td.path + "/" + kc + ".q4svd.tmp.88"));
            auto hit = c.find_exact_vision(ct, imgs);
            CHECK(hit && snapshot_payload_equal(*hit, *child));
        }
    }
    // Env/config: VISION=1 + DELTA=0 vs DELTA=1 + depth guards remain strict.
    {
        clear_cache_env();
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_VISION", "1", 1);
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "0", 1);
        auto e0 = q4_slab_snapshot_cache_env_from_env();
        CHECK(e0.cache.vision_cache && !e0.cache.delta_enabled);
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "1", 1);
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH", "2", 1);
        auto e1 = q4_slab_snapshot_cache_env_from_env();
        CHECK(e1.cache.vision_cache && e1.cache.delta_enabled && e1.cache.delta_max_depth == 2);
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH", "0", 1);
        CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                                "must be an integer"));
        clear_cache_env();
    }
}

void test_vision_delta_unchanged_rewrite_preserves_descendants() {
    const std::vector<int32_t> pt = delta_tokens(2050, 200);
    const std::vector<int32_t> ct = delta_tokens(3100, 200);
    const std::vector<int32_t> gt = delta_tokens(4150, 200);
    const std::vector<Qwen4ImageKey> imgs = {make_vision_image(3, 100, 256)};
    auto parent = make_vision_snap(pt, imgs, 51);
    auto child = make_vision_snap(ct, imgs, 51);
    auto grand = make_vision_snap(gt, imgs, 51);
    const std::string kp = q4_slab_snapshot_cache_key_hex_vision(pt, imgs);
    const std::string kc = q4_slab_snapshot_cache_key_hex_vision(ct, imgs);
    const std::string kg = q4_slab_snapshot_cache_key_hex_vision(gt, imgs);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*grand) * 8;

    // Unchanged vision full/vision-delta rewrite skips the disk write and preserves the chain.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.store_vision(parent, true));
        CHECK(c.store_vision(child, true));
        CHECK(c.store_vision(grand, true));
        CHECK(c.disk_vision_entries() == 3 && c.disk_vision_full_entries() == 1 &&
              c.disk_vision_delta_entries() == 2);
        CHECK(c.vision_full_disk_writes() == 1 && c.vision_delta_disk_writes() == 2);
        const uint64_t bytes_before = c.disk_vision_bytes();
        auto parent_same = make_vision_snap(pt, imgs, 51);
        CHECK(c.store_vision(parent_same, true));
        CHECK(c.unchanged_disk_skips() == 1);
        CHECK(c.disk_vision_entries() == 3 && c.disk_vision_delta_entries() == 2);
        CHECK(c.vision_full_disk_writes() == 1 && c.vision_delta_disk_writes() == 2);
        CHECK(c.disk_vision_bytes() == bytes_before);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(std::filesystem::exists(td.path + "/" + kg + ".q4svd"));
        auto child_same = make_vision_snap(ct, imgs, 51);
        CHECK(c.store_vision(child_same, true));
        CHECK(c.unchanged_disk_skips() == 2);
        CHECK(c.disk_vision_entries() == 3 && c.disk_vision_delta_entries() == 2);
        CHECK(std::filesystem::exists(td.path + "/" + kg + ".q4svd"));
    }
    // Restart loads the preserved vision delta chain; changed same-key parent still cascades.
    {
        TempDir td;
        auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
            CHECK(seed.store_vision(grand, true));
            CHECK(seed.store_vision(make_vision_snap(pt, imgs, 51), true));
            CHECK(seed.unchanged_disk_skips() == 1);
        }
        Q4SlabSnapshotCache reopen(cfg);
        CHECK(reopen.disk_vision_entries() == 3 && reopen.disk_vision_delta_entries() == 2);
        auto hg = reopen.find_exact_vision(gt, imgs);
        CHECK(hg && snapshot_payload_equal(*hg, *grand));
        auto parent_diff = make_vision_snap(pt, imgs, 52);
        CHECK(reopen.store_vision(parent_diff, true));
        CHECK(reopen.unchanged_disk_skips() == 0);
        CHECK(reopen.disk_vision_entries() == 1 && reopen.disk_vision_delta_entries() == 0);
        CHECK(reopen.vision_full_disk_writes() == 1);
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(!std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(!std::filesystem::exists(td.path + "/" + kg + ".q4svd"));
        reopen.clear_memory();
        auto hp = reopen.find_exact_vision(pt, imgs);
        CHECK(hp && hp->prefill_logits == parent_diff->prefill_logits);
        CHECK(reopen.find_exact_vision(ct, imgs) == nullptr);
    }
}

void test_vision_delta_post_turn_roundtrip() {
    const std::vector<int32_t> pt = delta_tokens(2050, 300);
    const std::vector<int32_t> ct = delta_tokens(2200, 300);
    const std::vector<Qwen4ImageKey> imgs = {make_vision_image(5, 100, 256)};
    auto parent = make_vision_snap(pt, imgs, 71, Q4SlabSnapshotOrigin::SlabSerial);
    auto child = make_vision_snap(ct, imgs, 71, Q4SlabSnapshotOrigin::SlabSerial);
    const std::string kp =
        q4_slab_snapshot_cache_key_hex_for_origin_vision(pt, imgs, Q4SlabSnapshotOrigin::SlabSerial);
    const std::string kc =
        q4_slab_snapshot_cache_key_hex_for_origin_vision(ct, imgs, Q4SlabSnapshotOrigin::SlabSerial);
    const size_t ent = q4_slab_snapshot_cache_entry_bytes(*child) * 8;
    TempDir td;
    auto cfg = vision_delta_disk_cfg(td.path, 4, ent, 8, 64ULL << 20, true, 4);
    {
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.store_vision(parent, true));
        CHECK(c.store_vision(child, true));
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sv"));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4svd"));
        CHECK(c.vision_delta_disk_writes() == 1 && c.vision_full_disk_writes() == 1);
        const int fd = ::open((td.path + "/" + kc + ".q4svd").c_str(), O_RDONLY);
        CHECK(fd >= 0);
        const auto h = read_q4_slab_vision_delta_header_from_fd(fd, kc + ".q4svd");
        ::close(fd);
        CHECK(h.origin == Q4SlabSnapshotOrigin::SlabSerial &&
              h.parent_origin == Q4SlabSnapshotOrigin::SlabSerial);
        CHECK(sha256_hex(h.parent_key) == kp && h.chain_depth == 1 && h.shared_full_blocks == 2);
    }
    {
        Q4SlabSnapshotCache c(cfg);
        CHECK(c.disk_vision_entries() == 2 && c.disk_vision_delta_entries() == 1);
        auto hit = c.find_exact_vision(ct, imgs);
        CHECK(hit && snapshot_payload_equal(*hit, *child));
        CHECK(hit->origin == Q4SlabSnapshotOrigin::SlabSerial);
        c.clear_memory();
        std::vector<int32_t> ext = ct;
        ext.push_back(42);
        auto pm = c.find_longest_prefix_vision(ext, imgs, 1);
        CHECK(pm.snapshot && pm.prefix_len == (int)ct.size() && pm.images == imgs);
        CHECK(snapshot_payload_equal(*pm.snapshot, *child));
        // Loaded delta snapshot dedups against resident prefix snapshot with equal images.
        auto loaded = pm.snapshot;
        auto same_imgs = make_vision_snap(ext, imgs, 71, Q4SlabSnapshotOrigin::SlabSerial);
        CHECK(c.store_vision(same_imgs, false));
        CHECK(loaded->snap.k_cache[0].blocks[0].get() == same_imgs->snap.k_cache[0].blocks[0].get());
        auto diff_imgs = make_vision_snap(ext, {make_vision_image(6, 100, 256)}, 71,
                                          Q4SlabSnapshotOrigin::SlabSerial);
        CHECK(c.store_vision(diff_imgs, false));
        CHECK(diff_imgs->snap.k_cache[0].blocks[0].get() != loaded->snap.k_cache[0].blocks[0].get());
    }
}

} // namespace

int main() {
    test_keys_and_matching();
    test_lru_and_budget();
    test_disk_persistence_and_corruption();
    test_disk_budget_lru();
    test_planner();
    test_cache_planner_integration();
    test_metadata_and_origin_keys();
    test_origin_entries_ram_and_disk();
    test_cow_dedup_and_accounting();
    test_durability_fail_closed();
    test_pinned_cache_ram_disk();
    test_planner_system_base();
    test_env_parse();
    test_preview_exact_and_prefix_disk();
    test_preview_fail_closed();
    test_preview_races_and_eviction();
    test_preview_accounting_cow_and_budget();
    test_ticket_lifecycle_and_overlap();
    test_env_delta_parse();
    test_delta_format_roundtrip_and_validation();
    test_delta_cache_chain_resident_and_disk();
    test_delta_disabled_and_startup_fail_closed();
    test_delta_eviction_replacement_and_budget();
    test_delta_async_parent_protection_and_failures();
    test_delta_unchanged_rewrite_preserves_descendants();
    test_delta_unchanged_rewrite_system_base_and_eviction();
    test_delta_preview_ticket_overlap();
    test_env_vision_parse();
    test_vision_key_domains_and_format();
    test_vision_cache_memory_exact_prefix_and_budget();
    test_vision_cache_disk_restart_delta_and_rollback();
    test_vision_cache_cow_dedup_and_pinned_text();
    test_vision_cache_preview_ticket_and_corrupt_scan();
    test_vision_delta_format_roundtrip_and_validation();
    test_vision_delta_disabled_chain_and_fallbacks();
    test_vision_delta_resident_preview_eviction_and_scan();
    test_vision_delta_unchanged_rewrite_preserves_descendants();
    test_vision_delta_post_turn_roundtrip();
    std::printf("test_qwen4_slab_snapshot_cache_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
