// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the host-only explicit session/branch layer over the chunked slab snapshot
// cache (src/qwen4_session_branches.hpp):
//   1. strict env/config parsing, default-off disabled path.
//   2. stable id lifecycle, session/root/branch/fork/restore/drop semantics.
//   3. exact-parent lineage + geometry/origin/split/vision validation before device writes.
//   4. parent chain, fork siblings, bounded LRU drop/eviction, cache-evicted snapshot rejection.
//   5. disk compatibility (Q4SL131K/Q4SLD1 magic/bytes unchanged) and restart adoption.
//   6. async persistence ordering/drain, delta parent protection, drop during in-flight write.
//   7. Windows portability: the new header uses no POSIX-only includes.

#include "qwen4_session_branches.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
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
        static std::atomic<unsigned> counter{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto dir = std::filesystem::temp_directory_path() /
                         ("xe_session_branches_" + std::to_string(stamp) + "_" +
                          std::to_string(++counter));
        std::filesystem::create_directories(dir);
        path = dir.string();
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

void clear_branch_env() {
    ::unsetenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES");
    ::unsetenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_MAX_BRANCHES");
    ::unsetenv("XE_KV_SLAB_SNAPSHOT_CACHE");
}

std::shared_ptr<Q4SlabSnapshot> make_snap(const std::vector<int32_t>& tokens, uint8_t seed) {
    auto s = std::make_shared<Q4SlabSnapshot>();
    s->max_seq = 4096;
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

// Multi-block COW snapshot (tokens / 1024 full blocks) so base+delta disk chain is exercised.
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

Qwen4ImageKey make_image(uint8_t seed, int pos, int num_tokens) {
    Qwen4ImageKey k;
    for (size_t i = 0; i < k.digest.size(); ++i) k.digest[i] = static_cast<uint8_t>(seed + i);
    k.prompt_pos = pos;
    k.num_tokens = num_tokens;
    k.grid_h = 2;
    k.grid_w = 2;
    return k;
}

std::shared_ptr<Q4SlabSnapshot> make_vision_snap(const std::vector<int32_t>& tokens,
                                                  const std::vector<Qwen4ImageKey>& images,
                                                  uint8_t seed) {
    auto s = make_snap(tokens, seed);
    s->images = images;
    s->prefill_split = 0;
    s->pinned_base = false;
    return s;
}

Q4SlabSnapshotCacheConfig mem_cache_cfg(int max_entries, size_t max_bytes) {
    Q4SlabSnapshotCacheConfig cfg;
    cfg.enabled = true;
    cfg.max_entries = max_entries;
    cfg.max_bytes = max_bytes;
    return cfg;
}

Q4SlabSnapshotCacheConfig disk_cache_cfg(const std::string& dir, int mem_entries, size_t mem_bytes,
                                         int disk_entries, size_t disk_bytes, bool sync = true,
                                         bool delta = false) {
    auto cfg = mem_cache_cfg(mem_entries, mem_bytes);
    cfg.dir = dir;
    cfg.disk_max_entries = disk_entries;
    cfg.disk_max_bytes = disk_bytes;
    cfg.async_disk_write = !sync;
    cfg.delta_enabled = delta;
    return cfg;
}

Q4SessionBranchConfig branch_cfg(int max_branches = 64) {
    Q4SessionBranchConfig cfg;
    cfg.enabled = true;
    cfg.max_branches = max_branches;
    return cfg;
}

std::vector<int32_t> seq_tokens(int n, int base) {
    std::vector<int32_t> out((size_t)n);
    for (int i = 0; i < n; ++i) out[(size_t)i] = base + i;
    return out;
}

std::vector<uint8_t> read_prefix(const std::string& path, size_t n) {
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> buf(n);
    in.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)n);
    if (!in) throw std::runtime_error("read_prefix failed");
    return buf;
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
}

struct ArmableHook {
    std::mutex mu;
    std::condition_variable cv;
    int calls = 0;
    bool armed = false;
    bool entered = false;
    bool released = false;

    void operator()() {
        std::unique_lock<std::mutex> lk(mu);
        ++calls;
        if (armed && !entered) {
            entered = true;
            cv.notify_all();
            cv.wait(lk, [&] { return released; });
        }
    }
    void arm() {
        std::lock_guard<std::mutex> lk(mu);
        armed = true;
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

void test_env_and_disabled_path() {
    clear_branch_env();
    {
        auto e = q4_session_branch_env_from_env();
        CHECK(!e.branches.enabled);
        CHECK(e.branches.max_branches == kQ4SessionBranchMaxBranchesDefault);
    }
    // Sub-knob without the opt-in flag fails closed.
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_MAX_BRANCHES", "8", 1);
    CHECK(throws_containing([] { (void)q4_session_branch_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES=1"));
    clear_branch_env();
    // Enabling session branches requires the slab snapshot cache.
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES", "1", 1);
    CHECK(throws_containing([] { (void)q4_session_branch_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE=1"));
    clear_branch_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES", "true", 1);
    CHECK(throws_containing([] { (void)q4_session_branch_env_from_env(); }, "must be 0 or 1"));
    clear_branch_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES", "0", 1);
    {
        auto e = q4_session_branch_env_from_env();
        CHECK(!e.branches.enabled);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_BRANCHES", "1", 1);
    {
        auto e = q4_session_branch_env_from_env();
        CHECK(e.branches.enabled);
        CHECK(e.branches.max_branches == 64);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_MAX_BRANCHES", "3", 1);
    {
        auto e = q4_session_branch_env_from_env();
        CHECK(e.branches.enabled && e.branches.max_branches == 3);
    }
    for (const char* bad : {"0", "257", "abc", "-1", "2x"}) {
        ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SESSION_MAX_BRANCHES", bad, 1);
        CHECK(throws_containing([] { (void)q4_session_branch_env_from_env(); },
                                "must be an integer"));
    }
    clear_branch_env();

    // Programmatic config validation fails closed.
    {
        auto ccfg = mem_cache_cfg(4, 1ULL << 20);
        Q4SlabSnapshotCache cache(ccfg);
        Q4SessionBranchConfig off;
        CHECK(throws_containing([&] { Q4SlabSessionBranches b(cache, off); }, "disabled"));
        auto bad = branch_cfg(0);
        CHECK(throws_containing([&] { Q4SlabSessionBranches b(cache, bad); }, "max_branches"));
        bad.max_branches = 257;
        CHECK(throws_containing([&] { Q4SlabSessionBranches b(cache, bad); }, "max_branches"));
        Q4SlabSessionBranches ok(cache, branch_cfg(1));
        CHECK(ok.size() == 0 && !ok.active());
    }

    // Disabled path: existing cache bytes/magic stay untouched when the branch layer is off.
    {
        TempDir td;
        const auto tokens = seq_tokens(2049, 40);
        auto s = make_cow_snap(tokens, 7);
        Q4SlabSnapshotCache cache(disk_cache_cfg(td.path, 4, 8ULL << 20, 4, 8ULL << 20, true));
        CHECK(cache.store(s, true));
        const std::string path =
            (std::filesystem::path(td.path) / (q4_slab_snapshot_cache_key_hex(tokens) + ".q4sl"))
                .string();
        CHECK(std::filesystem::exists(path));
        const auto magic = read_prefix(path, 8);
        CHECK(std::memcmp(magic.data(), "Q4SL131K", 8) == 0);
        auto loaded = load_q4_slab_snapshot(path);
        CHECK(loaded.tokens == tokens);
    }
}

void test_id_lifecycle_and_lineage() {
    const std::vector<int32_t> a = seq_tokens(6, 100);
    std::vector<int32_t> ab = a;
    ab.insert(ab.end(), {201, 202});
    std::vector<int32_t> ac = a;
    ac.insert(ac.end(), {301, 302});
    std::vector<int32_t> abc = ab;
    abc.insert(abc.end(), {401, 402});

    auto sa = make_snap(a, 1);
    auto sab = make_snap(ab, 2);
    auto sac = make_snap(ac, 3);
    auto sabc = make_snap(abc, 4);
    Q4SlabSnapshotCache cache(mem_cache_cfg(8, 1ULL << 24));
    Q4SlabSessionBranches branches(cache, branch_cfg(8));

    // Root gets a stable auto id; session id equals root id.
    const auto r1 = branches.save_root(sa);
    CHECK(r1 == 1);
    CHECK(branches.active_branch_id() == r1);
    Q4SessionBranchInfo info;
    CHECK(branches.info(r1, &info));
    CHECK(info.parent_id == 0 && info.session_id == r1);
    CHECK(info.from_pos == 0 && info.to_pos == (int)a.size());
    CHECK(info.key_hex == q4_slab_snapshot_cache_key_hex(a));
    CHECK(info.parent_key_hex.empty());
    CHECK(branches.session_id_of(r1) == r1);

    // save_branch requires the active parent (root is active right after save_root).
    const auto b10 = branches.save_branch(r1, sab, 10);
    CHECK(b10 == 10);
    CHECK(branches.active_branch_id() == 10);
    CHECK(branches.info(10, &info));
    CHECK(info.parent_id == 1 && info.session_id == 1);
    CHECK(info.from_pos == (int)a.size() && info.to_pos == (int)ab.size());
    CHECK(info.parent_key_hex == q4_slab_snapshot_cache_key_hex(a));
    CHECK(info.parent_key_hex != info.key_hex);

    // Chain continues from the active edge.
    const auto b11 = branches.save_branch(10, sabc);
    CHECK(b11 == 11 && branches.active_branch_id() == 11);
    CHECK(branches.session_id_of(11) == 1);
    CHECK(branches.info(11, &info));
    CHECK(info.parent_id == 10 && info.from_pos == (int)ab.size() &&
          info.to_pos == (int)abc.size());

    // save_branch/restore enforce exact active parent lineage.
    CHECK(throws_containing([&] { branches.save_branch(1, sac, 12); },
                            "lineage mismatch"));
    CHECK(branches.fork(1, sac, 20) == 20);
    CHECK(branches.active_branch_id() == 20);
    CHECK(throws_containing([&] { branches.restore(10); }, "lineage mismatch"));

    // Restore root resets lineage; restoring parent then child works and returns cached snapshots.
    auto ra = branches.restore(1);
    CHECK(ra && ra->tokens == a);
    CHECK(branches.active_branch_id() == 1);
    auto rab = branches.restore(10);
    CHECK(rab && rab->tokens == ab);
    CHECK(branches.active_branch_id() == 10);
    auto rabc = branches.restore(11);
    CHECK(rabc && rabc->tokens == abc);
    CHECK(branches.active_branch_id() == 11);

    // Fork sibling is reachable after restoring its exact parent.
    CHECK(throws_containing([&] { branches.restore(20); }, "lineage mismatch"));
    CHECK(branches.restore(1) != nullptr);
    auto rac = branches.restore(20);
    CHECK(rac && rac->tokens == ac);

    // Self-parent/unknown parent/branch id errors.
    CHECK(branches.restore(1) != nullptr);
    CHECK(throws_containing([&] { branches.save_branch(1, sab, 1); }, "id conflict"));
    CHECK(throws_containing([&] { branches.fork(999, sab); }, "unknown parent"));
    CHECK(throws_containing([&] { branches.restore(999); }, "unknown branch id"));
    CHECK(throws_containing([&] { branches.session_id_of(999); }, "unknown branch id"));

    // Metadata lineage mismatch rejections: origin, prefill_split, geometry/KV tags.
    CHECK(branches.restore(1) != nullptr);
    auto wrong_origin = make_snap(ab, 5);
    wrong_origin->origin = Q4SlabSnapshotOrigin::SlabSerial;
    CHECK(throws_containing([&] { branches.fork(1, wrong_origin, 30); },
                            "lineage mismatch"));
    auto long_ab = a;
    while (long_ab.size() < 70) long_ab.push_back((int32_t)(500 + long_ab.size()));
    auto wrong_split = make_snap(long_ab, 5);
    wrong_split->prefill_split = 64;
    CHECK(throws_containing([&] { branches.fork(1, wrong_split, 30); },
                            "lineage mismatch"));
    auto wrong_kv = make_snap(ab, 5);
    wrong_kv->kv_k_quant_wire = 2;
    CHECK(throws_containing([&] { branches.fork(1, wrong_kv, 30); },
                            "lineage mismatch"));
    auto wrong_tokens = make_snap({1, 2, 3, 4, 5, 6, 7}, 5);
    CHECK(throws_containing([&] { branches.fork(1, wrong_tokens, 30); },
                            "lineage mismatch"));
    CHECK(!branches.contains(30));
}

void test_restore_apply_no_device_write_on_mismatch() {
    const std::vector<int32_t> a = seq_tokens(5, 10);
    std::vector<int32_t> ab = a;
    ab.push_back(999);
    auto sa = make_snap(a, 1);
    auto sab = make_snap(ab, 2);
    Q4SlabSnapshotCache cache(mem_cache_cfg(4, 1ULL << 24));
    Q4SlabSessionBranches branches(cache, branch_cfg(8));
    const auto root = branches.save_root(sa);
    const auto child = branches.save_branch(root, sab);

    int device_writes = 0;
    // Restore the exact parent root first -> validated apply runs exactly once.
    CHECK(branches.restore(root) != nullptr);
    auto snap = branches.restore_apply(child, [&](const std::shared_ptr<Q4SlabSnapshot>& s) {
        ++device_writes;
        return s;
    });
    CHECK(device_writes == 1);
    CHECK(snap && snap->tokens == ab);

    // Active sibling is not the child's parent: mismatch throws BEFORE apply.
    const auto other = branches.fork(root, sab, 0);
    CHECK(other != child);
    CHECK(throws_containing([&] {
        branches.restore_apply(child, [&](const std::shared_ptr<Q4SlabSnapshot>&) {
            ++device_writes;
        });
    }, "lineage mismatch"));
    CHECK(device_writes == 1);

    // If the apply/device callback throws, active lineage is cleared fail-closed.
    CHECK(branches.restore(root) != nullptr);
    CHECK(throws_containing([&] {
        branches.restore_apply(child, [&](const std::shared_ptr<Q4SlabSnapshot>&) -> void {
            throw std::runtime_error("device copy failed");
        });
    }, "device copy failed"));
    CHECK(branches.active_branch_id() == 0);
    CHECK(throws_containing([&] { branches.restore(child); }, "lineage mismatch"));

    // Cache content replaced under the same token key with different geometry: restore rejects
    // before device writes (key excludes split/geometry, so metadata must be revalidated).
    CHECK(branches.restore(root) != nullptr);
    auto mutated = make_snap(ab, 2);
    mutated->max_seq = 8192;
    CHECK(cache.store(mutated, false));
    CHECK(throws_containing([&] {
        branches.restore_apply(child, [&](const std::shared_ptr<Q4SlabSnapshot>&) {
            ++device_writes;
        });
    }, "metadata mismatch"));
    CHECK(device_writes == 1);

    // Vision image keys are part of the lineage identity.
    {
        Q4SlabSnapshotCacheConfig vcfg = mem_cache_cfg(4, 1ULL << 24);
        vcfg.vision_cache = true;
        Q4SlabSnapshotCache vcache(vcfg);
        Q4SlabSessionBranches vb(vcache, branch_cfg(8));
        const auto vroot_tokens = seq_tokens(6, 500);
        std::vector<int32_t> vchild_tokens = vroot_tokens;
        vchild_tokens.insert(vchild_tokens.end(), {601, 602});
        const auto img = make_image(9, 1, 4);
        auto vroot = make_vision_snap(vroot_tokens, {img}, 3);
        auto vchild = make_vision_snap(vchild_tokens, {img}, 4);
        const auto vrid = vb.save_root(vroot);
        const auto vcid = vb.save_branch(vrid, vchild);
        CHECK(vcid != 0);
        auto vloaded = vb.restore(vrid);
        CHECK(vloaded && vloaded->images.size() == 1);
        auto vc = vb.restore(vcid);
        CHECK(vc && vc->tokens == vchild_tokens);
        CHECK(vb.restore(vrid) != nullptr);
        auto wrong_img = make_image(10, 1, 4);
        auto vbad = make_vision_snap(vchild_tokens, {wrong_img}, 5);
        CHECK(throws_containing([&] { vb.fork(vrid, vbad, 0); }, "lineage mismatch"));
    }
}

void test_chain_fork_drop_and_eviction() {
    const std::vector<int32_t> t1 = seq_tokens(4, 10);
    std::vector<int32_t> t2 = t1;
    t2.push_back(100);
    std::vector<int32_t> t3 = t2;
    t3.push_back(101);
    std::vector<int32_t> t4 = t3;
    t4.push_back(102);
    auto s1 = make_snap(t1, 1);
    auto s2 = make_snap(t2, 2);
    auto s3 = make_snap(t3, 3);
    auto s4 = make_snap(t4, 4);

    // Bounded branch LRU: max_branches=2 evicts the oldest id and reports it.
    Q4SlabSnapshotCache cache(mem_cache_cfg(8, 1ULL << 24));
    Q4SlabSessionBranches branches(cache, branch_cfg(2));
    const auto id1 = branches.save_root(s1);
    const auto id2 = branches.save_branch(id1, s2);
    std::vector<Q4SessionBranchId> evicted;
    const auto id3 = branches.save_branch(id2, s3, 0, true, &evicted);
    CHECK(id1 == 1 && id2 == 2 && id3 == 3);
    CHECK(evicted.size() == 1 && evicted[0] == 1);
    CHECK(!branches.contains(1));
    CHECK(branches.size() == 2);
    CHECK(branches.session_id_of(3) == 1);
    // Root evicted -> chain restore fails closed.
    CHECK(throws_containing([&] { branches.restore(1); }, "unknown branch id"));
    CHECK(throws_containing([&] { branches.restore(3); }, "lineage mismatch"));
    CHECK(throws_containing([&] { branches.restore(2); }, "lineage mismatch"));
    // Drop is idempotent and clears active when dropping the active node.
    CHECK(branches.drop(3));
    CHECK(!branches.drop(3));
    CHECK(branches.active_branch_id() == 0);
    CHECK(branches.drop(2));
    CHECK(branches.size() == 0);
    // Auto ids are not reused after drop/eviction.
    const auto id4 = branches.save_root(s4);
    CHECK(id4 > 3);

    // Touch root before adding a second entry so LRU eviction keeps the touched node.
    {
        Q4SlabSnapshotCache c2(mem_cache_cfg(8, 1ULL << 24));
        Q4SlabSessionBranches b2(c2, branch_cfg(2));
        const auto r = b2.save_root(s1);
        const auto c = b2.save_branch(r, s2);
        CHECK(b2.restore(r) != nullptr);
        CHECK(b2.restore(c) != nullptr);
        CHECK(b2.restore(r) != nullptr);
        std::vector<Q4SessionBranchId> ev;
        const auto n = b2.save_branch(r, make_snap(t2, 9), 0, true, &ev);
        CHECK(n != 0);
        CHECK(ev.size() == 1 && ev[0] == c);
        CHECK(b2.contains(r));
    }

    // Cache eviction of the mapped snapshot makes restore fail closed before device writes.
    {
        const size_t one = q4_slab_snapshot_cache_entry_bytes(*s1);
        Q4SlabSnapshotCache tiny(mem_cache_cfg(2, one * 8));
        Q4SlabSessionBranches b(tiny, branch_cfg(8));
        const auto r = b.save_root(s1);
        const auto c = b.save_branch(r, s2);
        // Touch root so the unrelated store evicts the child from RAM instead.
        CHECK(b.restore(r) != nullptr);
        CHECK(tiny.store(s3, false));
        CHECK(b.restore(r) != nullptr);
        int writes = 0;
        CHECK(throws_containing([&] {
            b.restore_apply(c, [&](const std::shared_ptr<Q4SlabSnapshot>&) { ++writes; });
        }, "evicted"));
        CHECK(writes == 0);
        CHECK(b.active_branch_id() == r);
    }
}

void test_disk_bytes_compat_and_async_protection() {
    const auto root_tokens = seq_tokens(2050, 1000);
    std::vector<int32_t> child_tokens = root_tokens;
    child_tokens.insert(child_tokens.end(), {4001, 4002, 4003, 4004, 4005});
    auto root = make_cow_snap(root_tokens, 7);
    auto child = make_cow_snap(child_tokens, 8);

    // Synchronous disk persistence with delta: branch layer does not change Q4SL/Q4SLD bytes.
    {
        TempDir ref;
        {
            Q4SlabSnapshotCache ref_cache(
                disk_cache_cfg(ref.path, 4, 64ULL << 20, 4, 64ULL << 20, true, true));
            CHECK(ref_cache.store(root, true));
            CHECK(ref_cache.store(child, true));
        }
        TempDir td;
        Q4SlabSnapshotCache cache(disk_cache_cfg(td.path, 4, 64ULL << 20, 4, 64ULL << 20,
                                                 true, true));
        Q4SlabSessionBranches branches(cache, branch_cfg(8));
        const auto rid = branches.save_root(root, 0, true);
        const auto cid = branches.save_branch(rid, child, 0, true);
        CHECK(rid == 1 && cid == 2);
        const std::string root_file =
            (std::filesystem::path(td.path) /
             (q4_slab_snapshot_cache_key_hex_for_origin(root_tokens, root->origin) + ".q4sl"))
                .string();
        const std::string child_file =
            (std::filesystem::path(td.path) /
             (q4_slab_snapshot_cache_key_hex_for_origin(child_tokens, child->origin) + ".q4sld"))
                .string();
        CHECK(std::filesystem::exists(root_file));
        CHECK(std::filesystem::exists(child_file));
        const auto rmagic = read_prefix(root_file, 8);
        const auto cmagic = read_prefix(child_file, 8);
        CHECK(std::memcmp(rmagic.data(), "Q4SL131K", 8) == 0);
        CHECK(std::memcmp(cmagic.data(), kQ4SlabDeltaMagic.data(), 8) == 0);
        const std::string ref_root_file =
            (std::filesystem::path(ref.path) /
             (q4_slab_snapshot_cache_key_hex_for_origin(root_tokens, root->origin) + ".q4sl"))
                .string();
        const std::string ref_child_file =
            (std::filesystem::path(ref.path) /
             (q4_slab_snapshot_cache_key_hex_for_origin(child_tokens, child->origin) + ".q4sld"))
                .string();
        CHECK(read_file_bytes(root_file) == read_file_bytes(ref_root_file));
        CHECK(read_file_bytes(child_file) == read_file_bytes(ref_child_file));
        // Existing format readers load the files unchanged.
        auto loaded_root = load_q4_slab_snapshot(root_file);
        CHECK(loaded_root.tokens == root_tokens);
        Q4SlabDeltaParentInfo pinfo;
        pinfo.parent_key = q4_slab_snapshot_cache_key_for_origin(root_tokens, root->origin);
        pinfo.parent_token_count = (uint32_t)root_tokens.size();
        pinfo.parent_origin = root->origin;
        pinfo.parent_prefill_split = root->prefill_split;
        pinfo.parent_pinned_base = root->pinned_base;
        pinfo.shared_full_blocks = (uint32_t)(root_tokens.size() / Q4CowBuf::kBlockTokens);
        pinfo.chain_depth = 1;
        auto loaded_child = load_q4_slab_snapshot_delta(child_file, loaded_root);
        CHECK(loaded_child.tokens == child_tokens);

        // Restart: branch metadata is in-memory only; disk cache reloads snapshots by key.
        Q4SlabSnapshotCache reopened(disk_cache_cfg(td.path, 4, 64ULL << 20, 4, 64ULL << 20,
                                                    true, true));
        CHECK(reopened.find_by_key(q4_slab_snapshot_cache_key_hex_for_origin(root_tokens, root->origin)) != nullptr);
        CHECK(reopened.find_by_key(q4_slab_snapshot_cache_key_hex_for_origin(child_tokens, child->origin)) != nullptr);
    }

    // Async writer ordering/drop protection + delta parent protection.
    {
        TempDir td;
        auto hook = std::make_shared<ArmableHook>();
        auto cfg = disk_cache_cfg(td.path, 4, 64ULL << 20, 2, 64ULL << 20, false, true);
        cfg.disk_write_test_hook = [hook] { (*hook)(); };
        Q4SlabSnapshotCache cache(cfg);
        Q4SlabSessionBranches branches(cache, branch_cfg(8));

        // First write blocks; dropping the branch while the write is in flight must not free the
        // payload (the cache job owns a shared_ptr) and the full file must still be committed.
        hook->arm();
        const auto rid = branches.save_root(root, 0, true);
        hook->wait_entered();
        CHECK(branches.drop(rid));
        CHECK(branches.size() == 0 && !branches.active());
        hook->release();
        branches.drain();
        const std::string root_file =
            (std::filesystem::path(td.path) /
             (q4_slab_snapshot_cache_key_hex_for_origin(root_tokens, root->origin) + ".q4sl"))
                .string();
        CHECK(std::filesystem::exists(root_file));
        CHECK(load_q4_slab_snapshot(root_file).tokens == root_tokens);

        // New branch store over the same cache (disk catalog still has root). Save a second full
        // snapshot to fill the 2-entry disk budget, then persist a delta child while the async
        // writer is gated: the root parent must be protected from eviction.
        Q4SlabSessionBranches b2(cache, branch_cfg(8));
        const auto r2 = b2.save_root(make_cow_snap(root_tokens, 11), 0, false);
        std::vector<int32_t> other_tokens = seq_tokens(2050, 5000);
        auto other = make_cow_snap(other_tokens, 12);
        CHECK(cache.store(other, true));
        cache.flush_disk();
        CHECK(cache.disk_entries() == 2);
        const std::string other_file =
            (std::filesystem::path(td.path) /
             (q4_slab_snapshot_cache_key_hex_for_origin(other_tokens, other->origin) + ".q4sl"))
                .string();
        CHECK(std::filesystem::exists(root_file));
        CHECK(std::filesystem::exists(other_file));

        // The existing cache captured cfg_.disk_write_test_hook at construction; reuse the first
        // hook object, which permits all calls after the first release.
        CHECK(b2.restore(r2) != nullptr);
        // Child delta persist is routed through the existing cache writer; drain completes it.
        const auto c2 = b2.save_branch(r2, make_cow_snap(child_tokens, 13), 0, true);
        CHECK(c2 != 0);
        b2.drain();
        const std::string child_file =
            (std::filesystem::path(td.path) /
             (q4_slab_snapshot_cache_key_hex_for_origin(child_tokens, child->origin) + ".q4sld"))
                .string();
        CHECK(std::filesystem::exists(child_file));
        const auto cmagic = read_prefix(child_file, 8);
        CHECK(std::memcmp(cmagic.data(), kQ4SlabDeltaMagic.data(), 8) == 0);
    }
}

void test_async_parent_protection_gated() {
    TempDir td;
    const auto root_tokens = seq_tokens(2050, 2000);
    std::vector<int32_t> child_tokens = root_tokens;
    child_tokens.insert(child_tokens.end(), {8001, 8002, 8003, 8004, 8005});
    std::vector<int32_t> other_tokens = seq_tokens(2050, 7000);
    auto root = make_cow_snap(root_tokens, 21);
    auto child = make_cow_snap(child_tokens, 22);
    auto other = make_cow_snap(other_tokens, 23);

    // An armable hook: false -> writes pass; arm() -> next write blocks in the worker.
    struct SwitchHook {
        std::mutex mu;
        std::condition_variable cv;
        bool block_next = false;
        bool entered = false;
        bool released = false;
        void operator()() {
            std::unique_lock<std::mutex> lk(mu);
            if (block_next) {
                block_next = false;
                entered = true;
                cv.notify_all();
                cv.wait(lk, [&] { return released; });
            }
        }
        void arm() {
            std::lock_guard<std::mutex> lk(mu);
            block_next = true;
            entered = false;
            released = false;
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
    auto hook = std::make_shared<SwitchHook>();
    auto cfg = disk_cache_cfg(td.path, 4, 64ULL << 20, 2, 64ULL << 20, false, true);
    cfg.disk_write_test_hook = [hook] { (*hook)(); };
    Q4SlabSnapshotCache cache(cfg);
    Q4SlabSessionBranches branches(cache, branch_cfg(8));

    // Commit root full file synchronously via drain, then another root file to fill budget.
    const auto rid = branches.save_root(root, 0, true);
    branches.drain();
    const std::string root_file =
        (std::filesystem::path(td.path) /
         (q4_slab_snapshot_cache_key_hex_for_origin(root_tokens, root->origin) + ".q4sl"))
            .string();
    const std::string other_file =
        (std::filesystem::path(td.path) /
         (q4_slab_snapshot_cache_key_hex_for_origin(other_tokens, other->origin) + ".q4sl"))
            .string();
    CHECK(cache.store(other, true));
    branches.drain();
    CHECK(cache.disk_entries() == 2);
    CHECK(std::filesystem::exists(root_file));
    CHECK(std::filesystem::exists(other_file));

    // Arm the hook, schedule a delta child write. prepare_job must evict the unrelated leaf,
    // not the protected root parent, and the child file is committed only after release.
    const std::string child_file =
        (std::filesystem::path(td.path) /
         (q4_slab_snapshot_cache_key_hex_for_origin(child_tokens, child->origin) + ".q4sld"))
            .string();
    hook->arm();
    CHECK(branches.restore(rid) != nullptr);
    const auto cid = branches.save_branch(rid, child, 0, true);
    CHECK(cid != 0);
    hook->wait_entered();
    CHECK(std::filesystem::exists(root_file));
    CHECK(!std::filesystem::exists(other_file));
    CHECK(!std::filesystem::exists(child_file));
    hook->release();
    branches.drain();
    CHECK(std::filesystem::exists(child_file));
    const auto cmagic = read_prefix(child_file, 8);
    CHECK(std::memcmp(cmagic.data(), kQ4SlabDeltaMagic.data(), 8) == 0);
    auto loaded_root = load_q4_slab_snapshot(root_file);
    auto loaded_child = load_q4_slab_snapshot_delta(child_file, loaded_root);
    CHECK(loaded_child.tokens == child_tokens);
}

void test_observe_restore_adopt_and_lineage() {
    const std::vector<int32_t> a = seq_tokens(5, 70);
    std::vector<int32_t> ab = a;
    ab.push_back(88);
    std::vector<int32_t> ac = a;
    ac.push_back(99);
    auto sa = make_snap(a, 1);
    auto sab = make_snap(ab, 2);
    auto sac = make_snap(ac, 3);
    Q4SlabSnapshotCache cache(mem_cache_cfg(4, 1ULL << 24));
    Q4SlabSessionBranches branches(cache, branch_cfg(8));

    // Snapshot only in cache (for example loaded from disk after restart): observe adopts root.
    CHECK(cache.store(sa, false));
    const auto adopted = branches.observe_restore(sa);
    CHECK(adopted >= 1 && branches.active_branch_id() == adopted);
    Q4SessionBranchInfo info;
    CHECK(branches.info(adopted, &info));
    CHECK(info.parent_id == 0 && info.session_id == adopted);

    const auto child = branches.save_branch(adopted, sab);
    CHECK(branches.active_branch_id() == child);
    // Observing the active node itself or its exact parent chain is allowed.
    CHECK(branches.observe_restore(sab) == child);
    CHECK(branches.observe_restore(sa) == adopted);
    // Sibling saved by fork; active is root so observe child is exact-parent valid.
    const auto sibling = branches.fork(adopted, sac);
    CHECK(branches.restore(adopted) != nullptr);
    CHECK(branches.observe_restore(sac) == sibling);
    // Active sibling: observing the other child without restoring parent fails closed.
    CHECK(throws_containing([&] { branches.observe_restore(sab); }, "lineage mismatch"));
    CHECK(branches.active_branch_id() == sibling);
}

void test_windows_portability_includes() {
    const std::filesystem::path header =
        std::filesystem::path(__FILE__).parent_path().parent_path() / "src" /
        "qwen4_session_branches.hpp";
    std::ifstream in(header);
    CHECK(in.good());
    if (!in) return;
    std::string line;
    bool has_posix_include = false;
    while (std::getline(in, line)) {
        const auto pos = line.find("#include");
        if (pos == std::string::npos) continue;
        for (const char* bad : {"<unistd.h>", "<fcntl.h>", "<sys/stat.h>", "<sys/mman.h>",
                                "<dirent.h>", "<pthread.h>", "<sys/types.h>"}) {
            if (line.find(bad) != std::string::npos) has_posix_include = true;
        }
    }
    CHECK(!has_posix_include);
}

} // namespace

int main() {
    test_env_and_disabled_path();
    test_id_lifecycle_and_lineage();
    test_restore_apply_no_device_write_on_mismatch();
    test_chain_fork_drop_and_eviction();
    test_disk_bytes_compat_and_async_protection();
    test_async_parent_protection_gated();
    test_observe_restore_adopt_and_lineage();
    test_windows_portability_includes();
    std::printf("test_qwen4_session_branches_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
