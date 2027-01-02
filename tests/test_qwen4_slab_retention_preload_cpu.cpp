// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for opt-in slab snapshot retention policies and startup disk payload preload:
//   1. strict env parsing / config validation (default off, fail-closed combinations).
//   2. prompt-boundary/system-base anchors, bounded multi-root pinning, one-bit second chance,
//      deterministic victim selection, disabled-path compatibility.
//   3. startup preload validation/adoption/file-identity promotion/stale or corrupt fallback,
//      bounded work, no-symlink/regular-file policy, vision/delta/session-branch interaction.

#include "qwen4_session_branches.hpp"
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
#include <sys/stat.h>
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
            (std::filesystem::temp_directory_path() / "slabretXXXXXX").string();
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

std::vector<int32_t> seq_tokens(int n, int base = 100) {
    std::vector<int32_t> t((size_t)n);
    for (int i = 0; i < n; ++i) t[(size_t)i] = base + i;
    return t;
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

Qwen4ImageKey make_vision_image(uint8_t digest_tag, int pos, int num_tokens) {
    Qwen4ImageKey k;
    k.digest.fill(0);
    k.digest[0] = digest_tag;
    k.digest[31] = static_cast<uint8_t>(digest_tag ^ 0x5au);
    k.prompt_pos = pos;
    k.num_tokens = num_tokens;
    k.grid_h = 4;
    k.grid_w = 4;
    return k;
}

std::shared_ptr<Q4SlabSnapshot> make_vision_snap(const std::vector<int32_t>& tokens,
                                                 const std::vector<Qwen4ImageKey>& images,
                                                 uint8_t seed) {
    auto s = tokens.size() >= (size_t)Q4CowBuf::kBlockTokens
                 ? make_cow_snap(tokens, seed)
                 : make_snap(tokens, seed);
    s->origin = Q4SlabSnapshotOrigin::PrefillBatched;
    s->prefill_split = 0;
    s->pinned_base = false;
    s->images = images;
    return s;
}

std::shared_ptr<Q4SlabSnapshot> make_pinned(const std::vector<int32_t>& tokens, uint8_t seed) {
    auto s = make_snap(tokens, seed);
    s->origin = Q4SlabSnapshotOrigin::PrefillBatched;
    s->prefill_split = (int)tokens.size();
    s->pinned_base = true;
    return s;
}

bool same_snapshot(const Q4SlabSnapshot& a, const Q4SlabSnapshot& b) {
    if (a.tokens != b.tokens || a.prefill_logits != b.prefill_logits ||
        a.images != b.images || a.origin != b.origin ||
        a.prefill_split != b.prefill_split || a.pinned_base != b.pinned_base ||
        a.token_count != b.token_count || a.snap.bytes() != b.snap.bytes()) {
        return false;
    }
    return true;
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

Q4SlabSnapshotCacheConfig preload_cfg(const std::string& dir, int mem_entries = 8,
                                      size_t mem_bytes = 1ULL << 24, int disk_entries = 16) {
    auto cfg = disk_cfg(dir, mem_entries, mem_bytes, disk_entries, 1ULL << 24, true);
    cfg.preload_enabled = true;
    cfg.preload_threads = 2;
    cfg.preload_max_entries = 8;
    cfg.preload_max_bytes = 1ULL << 24;
    return cfg;
}

std::string key_for(const std::vector<int32_t>& tok) {
    return q4_slab_snapshot_cache_key_hex(tok);
}

std::string key_for_vision(const std::vector<int32_t>& tok,
                           const std::vector<Qwen4ImageKey>& imgs) {
    return q4_slab_snapshot_cache_key_hex_vision(tok, imgs);
}

void set_mtime_ns(const std::string& path, int64_t mtime_ns) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) throw std::runtime_error("stat failed");
    struct timespec times[2];
    times[0] = st.st_atim;
    times[1].tv_sec = static_cast<time_t>(mtime_ns / 1000000000LL);
    times[1].tv_nsec = static_cast<long>(mtime_ns % 1000000000LL);
    if (times[1].tv_nsec < 0) {
        times[1].tv_nsec += 1000000000L;
        --times[1].tv_sec;
    }
    if (::utimensat(AT_FDCWD, path.c_str(), times, 0) != 0) {
        throw std::runtime_error("utimensat failed");
    }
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

void clear_retention_env() {
    const char* names[] = {
        "XE_KV_SLAB_SNAPSHOT_CACHE", "XE_KV_SLAB_SNAPSHOT_CACHE_DIR",
        "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_ENTRIES", "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_MB",
        "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_ENTRIES", "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_MAX_MB",
        "XE_KV_SLAB_SNAPSHOT_CACHE_CAPTURE_POST", "XE_KV_SLAB_SNAPSHOT_CACHE_DISK_SYNC",
        "XE_KV_SLAB_SNAPSHOT_CACHE_OVERLAP",
        "XE_KV_SLAB_SNAPSHOT_CACHE_SYSTEM_MAP", "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_M1_SUFFIX",
        "XE_KV_SLAB_SNAPSHOT_CACHE_DELTA", "XE_KV_SLAB_SNAPSHOT_CACHE_DELTA_MAX_DEPTH",
        "XE_KV_SLAB_SNAPSHOT_CACHE_VISION",
        "XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS", "XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS",
        "XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_NEIGHBOR",
        "XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS",
        "XE_KV_SLAB_SNAPSHOT_CACHE_MAX_PINNED_ROOTS",
        "XE_KV_SLAB_SNAPSHOT_CACHE_SECOND_CHANCE",
        "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD", "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_THREADS",
        "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_ENTRIES",
        "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_MB",
    };
    for (const char* n : names) ::unsetenv(n);
}

void test_env_parse() {
    clear_retention_env();
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(!e.cache.enabled);
        CHECK(!e.cache.prompt_anchors && !e.cache.multi_root_pins &&
              !e.cache.second_chance && !e.cache.preload_enabled);
    }
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.enabled);
        CHECK(!e.cache.prompt_anchors && !e.cache.prompt_neighbor_eviction);
        CHECK(e.cache.prompt_max_anchors == kQ4SlabCachePromptAnchorsDefault);
        CHECK(!e.cache.multi_root_pins);
        CHECK(e.cache.multi_root_max_pins == kQ4SlabCacheMultiRootPinsDefault);
        CHECK(!e.cache.second_chance);
        CHECK(!e.cache.preload_enabled);
        CHECK(e.cache.preload_threads == kQ4SlabCachePreloadThreadsDefault);
        CHECK(e.cache.preload_max_entries == kQ4SlabCachePreloadMaxEntriesDefault);
        CHECK(e.cache.preload_max_bytes == kQ4SlabCachePreloadMaxBytesDefault);
    }
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS", "7", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_NEIGHBOR", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_PINNED_ROOTS", "3", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SECOND_CHANCE", "1", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.prompt_anchors && e.cache.prompt_max_anchors == 7);
        CHECK(e.cache.prompt_neighbor_eviction);
        CHECK(e.cache.multi_root_pins && e.cache.multi_root_max_pins == 3);
        CHECK(e.cache.second_chance);
    }
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DIR", "/tmp/opencode/preload-env-test", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_THREADS", "3", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_ENTRIES", "5", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_MAX_MB", "64", 1);
    {
        auto e = q4_slab_snapshot_cache_env_from_env();
        CHECK(e.cache.preload_enabled && e.cache.preload_threads == 3);
        CHECK(e.cache.preload_max_entries == 5);
        CHECK(e.cache.preload_max_bytes == (64ULL << 20));
    }
    // Dependent knobs fail closed.
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS", "2", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS=1"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_NEIGHBOR", "1", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS=1"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_PINNED_ROOTS", "2", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS=1"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD", "1", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE_DIR"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DIR", "/tmp/opencode/preload-env-test", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_THREADS", "2", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                            "requires XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD=1"));
    // Invalid values and ranges fail closed.
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS", "true", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be 0 or 1"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS", "2", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be 0 or 1"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_SECOND_CHANCE", "yes", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be 0 or 1"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD", "on", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be 0 or 1"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS", "0", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_MAX_ANCHORS", "257", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_MAX_PINNED_ROOTS", "0", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    clear_retention_env();
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_DIR", "/tmp/opencode/preload-env-test", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD", "1", 1);
    ::setenv("XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD_THREADS", "5", 1);
    CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); }, "must be an integer"));
    // Any new cache env with the cache off fails closed.
    for (const char* name : {"XE_KV_SLAB_SNAPSHOT_CACHE_PROMPT_ANCHORS",
                             "XE_KV_SLAB_SNAPSHOT_CACHE_MULTI_ROOT_PINS",
                             "XE_KV_SLAB_SNAPSHOT_CACHE_SECOND_CHANCE",
                             "XE_KV_SLAB_SNAPSHOT_CACHE_PRELOAD"}) {
        clear_retention_env();
        ::setenv(name, "1", 1);
        CHECK(throws_containing([] { (void)q4_slab_snapshot_cache_env_from_env(); },
                                "requires XE_KV_SLAB_SNAPSHOT_CACHE=1"));
    }
    clear_retention_env();
    // Programmatic config validation.
    {
        auto cfg = mem_cfg(2, 1ULL << 20);
        cfg.prompt_max_anchors = 2;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "prompt_max_anchors"));
        cfg = mem_cfg(2, 1ULL << 20);
        cfg.prompt_neighbor_eviction = true;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "prompt_neighbor_eviction"));
        cfg = mem_cfg(2, 1ULL << 20);
        cfg.multi_root_max_pins = 2;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "multi_root_max_pins"));
        cfg = mem_cfg(2, 1ULL << 20);
        cfg.preload_enabled = true;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "requires dir"));
        cfg.preload_threads = 1;
        cfg = mem_cfg(2, 1ULL << 20);
        cfg.preload_threads = 3;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "preload_"));
        cfg = mem_cfg(2, 1ULL << 20);
        cfg.prompt_anchors = true;
        cfg.prompt_max_anchors = 0;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "prompt_max_anchors"));
        cfg = mem_cfg(2, 1ULL << 20);
        cfg.multi_root_pins = true;
        cfg.multi_root_max_pins = 0;
        CHECK(throws_containing([&] { Q4SlabSnapshotCache c(cfg); }, "multi_root_max_pins"));
    }
}

void test_retention_disabled_compat() {
    const auto ta = seq_tokens(8, 10);
    const auto tb = seq_tokens(9, 20);
    const auto tc = seq_tokens(10, 30);
    auto sa = make_snap(ta, 1);
    auto sb = make_snap(tb, 2);
    auto sc = make_snap(tc, 3);
    auto cfg = mem_cfg(2, 1ULL << 24);
    Q4SlabSnapshotCache cache(cfg);
    CHECK(!cache.prompt_anchors_enabled() && !cache.multi_root_pins_enabled());
    CHECK(!cache.second_chance_enabled() && !cache.preload_enabled());
    CHECK(cache.store(sa, false));
    CHECK(cache.store(sb, false));
    const auto ka = key_for(ta);
    const auto kb = key_for(tb);
    // Inert marking APIs.
    CHECK(!cache.mark_prompt_boundary(ka));
    CHECK(!cache.mark_system_base_anchor(kb));
    CHECK(!cache.pin_root(ka));
    CHECK(!cache.mark_restored(ka));
    CHECK(!cache.is_anchor(ka) && !cache.is_root_pinned(ka) && !cache.is_restored(ka));
    CHECK(cache.anchored_entries() == 0 && cache.root_pinned_entries() == 0 &&
          cache.second_chance_entries() == 0);
    // Original LRU order unchanged: lookup A, then C evicts B.
    CHECK(cache.find_exact(ta) != nullptr);
    CHECK(cache.store(sc, false));
    CHECK(cache.find_exact(ta) != nullptr);
    CHECK(cache.find_exact(tb) == nullptr);
    CHECK(cache.find_exact(tc) != nullptr);
    // Malformed content keys fail closed in the new APIs.
    CHECK(throws_containing([&] { (void)cache.mark_prompt_boundary("bad"); }, "invalid content key"));
    CHECK(throws_containing([&] { (void)cache.pin_root(std::string(64, 'z')); }, "invalid content key"));
    CHECK(throws_containing([&] { (void)cache.mark_restored("short"); }, "invalid content key"));
}

void test_prompt_anchors_and_system_base() {
    const auto ta = seq_tokens(8, 100);
    const auto tb = seq_tokens(9, 200);
    const auto tc = seq_tokens(10, 300);
    const auto td = seq_tokens(11, 400);
    auto sa = make_snap(ta, 1);
    auto sb = make_snap(tb, 2);
    auto sc = make_snap(tc, 3);
    auto sd = make_snap(td, 4);
    const auto ka = key_for(ta);
    const auto kb = key_for(tb);
    const auto kc = key_for(tc);

    // Bounded anchors: oldest anchor released deterministically when cap is exceeded.
    {
        auto cfg = mem_cfg(4, 1ULL << 24);
        cfg.prompt_anchors = true;
        cfg.prompt_max_anchors = 2;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        CHECK(cache.store(sc, false));
        CHECK(cache.mark_prompt_boundary(ka));
        CHECK(cache.mark_prompt_boundary(ka)); // refresh existing
        CHECK(cache.mark_prompt_boundary(kb));
        CHECK(cache.anchored_entries() == 2 && cache.is_anchor(ka) && cache.is_anchor(kb));
        CHECK(cache.mark_prompt_boundary(kc)); // releases oldest anchor A
        CHECK(cache.anchored_entries() == 2);
        CHECK(!cache.is_anchor(ka) && cache.is_anchor(kb) && cache.is_anchor(kc));
        // unmark is idempotent; marking an unknown key returns false.
        CHECK(cache.unmark_anchor(kb));
        CHECK(!cache.unmark_anchor(kb));
        CHECK(!cache.mark_prompt_boundary(std::string(64, 'a')));
        // Re-anchor B (oldest tick now A? A no; only C anchored).
        CHECK(cache.mark_prompt_boundary(kb));
        CHECK(cache.is_anchor(kb) && cache.is_anchor(kc));
    }
    // Anchors survive ordinary LRU churn; last-resort eviction is oldest anchor.
    {
        auto cfg = mem_cfg(2, 1ULL << 24);
        cfg.prompt_anchors = true;
        cfg.prompt_max_anchors = 2;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sa, false));
        CHECK(cache.mark_prompt_boundary(ka));
        CHECK(cache.store(sb, false));
        CHECK(cache.store(sc, false)); // evicts unprotected B, keeps anchor A
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.find_exact(tb) == nullptr);
        CHECK(cache.find_exact(tc) != nullptr);
        CHECK(cache.mark_prompt_boundary(kc)); // now both A and C anchored
        CHECK(cache.anchored_entries() == 2);
        CHECK(cache.store(sd, false)); // forced: oldest anchor A evicted
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tc) != nullptr);
        CHECK(cache.find_exact(td) != nullptr);
        CHECK(cache.anchored_entries() == 1 && cache.is_anchor(kc));
    }
    // System-base auto anchor when system_map=0 and explicit system-base marking rules.
    {
        const auto base_tok = seq_tokens(64, 700);
        auto base = make_pinned(base_tok, 5);
        const auto kbase = key_for(base_tok);
        auto cfg = mem_cfg(2, 1ULL << 24);
        cfg.prompt_anchors = true;
        cfg.prompt_max_anchors = 2;
        cfg.system_map = 0;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(base, false));
        CHECK(cache.anchored_entries() == 1 && cache.is_anchor(kbase));
        CHECK(cache.pinned_entries() == 0);
        CHECK(!cache.mark_system_base_anchor(ka));
        CHECK(cache.mark_system_base_anchor(kbase));
        CHECK(cache.unmark_anchor(kbase));
        CHECK(!cache.is_anchor(kbase));
        CHECK(cache.mark_system_base_anchor(kbase));
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false)); // evicts ordinary A, retains anchored base
        CHECK(cache.find_exact(base_tok) != nullptr);
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tb) != nullptr);
        // Disk auto anchor also works across restart without changing header bytes.
        TempDir td;
        auto dcfg = disk_cfg(td.path, 2, 1ULL << 24, 4, 1ULL << 24, true);
        dcfg.prompt_anchors = true;
        dcfg.prompt_max_anchors = 2;
        dcfg.system_map = 0;
        const std::string path = td.path + "/" + kbase + ".q4sl";
        save_q4_slab_snapshot(path, *base);
        const auto before = std::filesystem::file_size(path);
        {
            Q4SlabSnapshotCache dc(dcfg);
            CHECK(dc.disk_anchored_entries() == 1);
            CHECK(dc.is_anchor(kbase));
            CHECK(dc.find_exact(base_tok) != nullptr);
            CHECK(dc.anchored_entries() == 1 && dc.is_anchor(kbase));
        }
        CHECK(std::filesystem::file_size(path) == before);
    }
    // Neighbor-closeness victim selection picks the entry closest to another (ties newer).
    {
        const auto t10 = seq_tokens(10, 1000);
        const auto t20 = seq_tokens(20, 2000);
        const auto t30 = seq_tokens(30, 3000);
        const auto t40 = seq_tokens(40, 4000);
        auto cfg = mem_cfg(3, 1ULL << 24);
        cfg.prompt_anchors = true;
        cfg.prompt_max_anchors = 2;
        cfg.prompt_neighbor_eviction = true;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(make_snap(t10, 1), false));
        CHECK(cache.store(make_snap(t20, 2), false));
        CHECK(cache.store(make_snap(t30, 3), false));
        CHECK(cache.store(make_snap(t40, 4), false));
        // Distances: 10->10, 20->10, 30->10; tie prefers larger position (30).
        CHECK(cache.find_exact(t30) == nullptr);
        CHECK(cache.find_exact(t10) != nullptr);
        CHECK(cache.find_exact(t20) != nullptr);
        CHECK(cache.find_exact(t40) != nullptr);
    }
}

void test_multi_root_pins_and_second_chance() {
    const auto ta = seq_tokens(8, 1100);
    const auto tb = seq_tokens(9, 1200);
    const auto tc = seq_tokens(10, 1300);
    const auto td = seq_tokens(11, 1400);
    auto sa = make_snap(ta, 1);
    auto sb = make_snap(tb, 2);
    auto sc = make_snap(tc, 3);
    auto sd = make_snap(td, 4);
    const auto ka = key_for(ta);
    const auto kb = key_for(tb);
    const auto kc = key_for(tc);
    const size_t one = q4_slab_snapshot_cache_entry_bytes(*sa);

    // Multi-root pin cap replaces oldest root pin deterministically.
    {
        auto cfg = mem_cfg(4, one * 16);
        cfg.prompt_anchors = true;
        cfg.prompt_max_anchors = 2;
        cfg.multi_root_pins = true;
        cfg.multi_root_max_pins = 1;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        CHECK(cache.store(sc, false));
        CHECK(cache.pin_root(ka));
        CHECK(cache.root_pinned_entries() == 1 && cache.is_root_pinned(ka));
        CHECK(cache.pin_root(ka)); // refresh
        CHECK(cache.pin_root(kb));
        CHECK(cache.root_pinned_entries() == 1);
        CHECK(!cache.is_root_pinned(ka) && cache.is_root_pinned(kb));
        CHECK(cache.mark_prompt_boundary(ka));
        CHECK(cache.pin_root(ka)); // pin clears anchor
        CHECK(!cache.is_anchor(ka));
        CHECK(cache.unpin_root(ka));
        CHECK(!cache.is_root_pinned(ka));
        CHECK(!cache.unpin_root(ka));
    }
    // Root pins protect from LRU; forced eviction takes oldest root pin.
    {
        auto cfg = mem_cfg(2, one * 8);
        cfg.multi_root_pins = true;
        cfg.multi_root_max_pins = 2;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sa, false));
        CHECK(cache.pin_root(ka));
        CHECK(cache.store(sb, false));
        CHECK(cache.store(sc, false)); // evicts ordinary B
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.find_exact(tb) == nullptr);
        CHECK(cache.pin_root(kc));
        CHECK(cache.root_pinned_entries() == 2);
        CHECK(cache.store(sd, false)); // forced: oldest root pin A evicted
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tc) != nullptr);
        CHECK(cache.find_exact(td) != nullptr);
        CHECK(cache.root_pinned_entries() == 1 && cache.is_root_pinned(kc));
    }
    // Second chance: restored bit survives one eviction sweep, is spent, then normal LRU.
    {
        auto cfg = mem_cfg(2, one * 8);
        cfg.second_chance = true;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        CHECK(cache.mark_restored(ka));
        CHECK(cache.is_restored(ka) && cache.second_chance_entries() == 1);
        CHECK(cache.store(sc, false)); // A oldest but spends bit; B evicted
        CHECK(!cache.is_restored(ka)); // bit spent
        CHECK(cache.second_chance_entries() == 0);
        CHECK(cache.memory_entries() == 2);
        CHECK(cache.store(sd, false)); // A now ordinary LRU victim (no lookup in between)
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tb) == nullptr);
        CHECK(cache.find_exact(tc) != nullptr);
        CHECK(cache.find_exact(td) != nullptr);
    }
    // Restored via lookup is marked automatically when second_chance is enabled.
    {
        auto cfg = mem_cfg(3, one * 16);
        cfg.second_chance = true;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sa, false));
        CHECK(!cache.is_restored(ka));
        CHECK(cache.find_exact(ta) != nullptr);
        CHECK(cache.is_restored(ka));
        CHECK(cache.mark_restored(ka));
        cache.clear_memory();
        CHECK(cache.second_chance_entries() == 0);
        CHECK(cache.mark_restored(ka) == false); // unknown key
    }
    // All entries protected: ordinary oldest evicted, bits left deterministic.
    {
        auto cfg = mem_cfg(2, one * 8);
        cfg.second_chance = true;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sa, false));
        CHECK(cache.store(sb, false));
        CHECK(cache.mark_restored(ka));
        CHECK(cache.mark_restored(kb));
        CHECK(cache.store(sc, false)); // all protected -> oldest A evicted
        CHECK(cache.is_restored(kb));
        CHECK(cache.store(sd, false)); // B spends bit, C evicted
        CHECK(!cache.is_restored(kb));
        CHECK(cache.find_exact(ta) == nullptr);
        CHECK(cache.find_exact(tb) != nullptr);
        CHECK(cache.find_exact(tc) == nullptr);
        CHECK(cache.find_exact(td) != nullptr);
    }
    // Disk tier: anchors, root pins, second chance and metadata propagation into RAM.
    {
        TempDir td;
        const auto ta2 = seq_tokens(8, 1500);
        const auto tb2 = seq_tokens(9, 1600);
        const auto tc2 = seq_tokens(10, 1700);
        auto a = make_snap(ta2, 1);
        auto b = make_snap(tb2, 2);
        auto c = make_snap(tc2, 3);
        const auto ka2 = key_for(ta2);
        const auto kb2 = key_for(tb2);
        auto cfg = disk_cfg(td.path, 4, one * 16, 3, 1ULL << 24, true);
        cfg.prompt_anchors = true;
        cfg.prompt_max_anchors = 2;
        cfg.multi_root_pins = true;
        cfg.multi_root_max_pins = 2;
        cfg.second_chance = true;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(a, true));
        CHECK(cache.store(b, true));
        CHECK(cache.mark_prompt_boundary(ka2));
        CHECK(cache.is_anchor(ka2) && cache.disk_anchored_entries() == 1);
        CHECK(cache.pin_root(kb2));
        CHECK(cache.is_root_pinned(kb2) && cache.disk_root_pinned_entries() == 1);
        cache.clear_memory();
        CHECK(cache.anchored_entries() == 0 && cache.root_pinned_entries() == 0);
        CHECK(cache.disk_anchored_entries() == 1 && cache.disk_root_pinned_entries() == 1);
        // Promoting A into RAM copies the disk anchor; B copies the disk root pin.
        CHECK(cache.find_exact(ta2) != nullptr);
        CHECK(cache.is_anchor(ka2) && cache.anchored_entries() == 1);
        CHECK(cache.find_exact(tb2) != nullptr);
        CHECK(cache.is_root_pinned(kb2) && cache.root_pinned_entries() == 1);
        // Second chance on disk: A marked restored (but pinned) stays; restore B touches.
        cache.clear_memory();
        CHECK(cache.mark_restored(ka2));
        CHECK(cache.is_restored(ka2));
        CHECK(cache.disk_second_chance_entries() >= 1);
        CHECK(cache.store(c, true));
        CHECK(cache.disk_delta_entries() == 0);
        CHECK(cache.disk_entries() == 3);
    }
    // Disk second chance spends once on ordinary leaves.
    {
        TempDir td;
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 2, 1ULL << 24, true);
        cfg.second_chance = true;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store(sa, true));
        CHECK(cache.store(sb, true));
        CHECK(cache.mark_restored(ka));
        CHECK(cache.disk_second_chance_entries() == 1);
        CHECK(cache.store(sc, true)); // A spends bit; B evicted
        CHECK(std::filesystem::exists(td.path + "/" + ka + ".q4sl"));
        CHECK(!std::filesystem::exists(td.path + "/" + kb + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4sl"));
        CHECK(cache.disk_second_chance_entries() == 0);
        CHECK(cache.store(sd, true)); // A now ordinary LRU victim
        CHECK(!std::filesystem::exists(td.path + "/" + ka + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kc + ".q4sl"));
    }
}

void test_retention_vision_delta_and_sessions() {
    // Vision entries participate in anchor/pin/second-chance policies.
    {
        auto t = seq_tokens(2050, 2000);
        std::vector<Qwen4ImageKey> imgs = {make_vision_image(1, 100, 256)};
        auto sa = make_vision_snap(t, imgs, 11);
        auto sb = make_vision_snap(t, {make_vision_image(2, 100, 256)}, 12);
        const auto ka = key_for_vision(t, imgs);
        auto cfg = mem_cfg(2, 1ULL << 24);
        cfg.vision_cache = true;
        cfg.second_chance = true;
        cfg.multi_root_pins = true;
        cfg.multi_root_max_pins = 2;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.store_vision(sa, false));
        CHECK(cache.store_vision(sb, false));
        CHECK(cache.mark_restored(ka));
        CHECK(cache.is_restored(ka) && cache.second_chance_entries() == 1);
        auto sc = make_vision_snap(t, {make_vision_image(3, 100, 256)}, 13);
        CHECK(cache.store_vision(sc, false));
        CHECK(cache.find_exact_vision(t, imgs, nullptr) != nullptr);
        CHECK(cache.find_exact_vision(t, sb->images, nullptr) == nullptr);
        CHECK(cache.pin_root(key_for_vision(t, sc->images)));
        CHECK(cache.root_pinned_entries() == 1);
    }
    // Delta text chain: parent protection and leaf policy remain intact.
    {
        TempDir td;
        const auto pt = seq_tokens(2050, 3000);
        const auto c1 = seq_tokens(2200, 3000);
        const auto c2 = seq_tokens(2300, 3000);
        const auto unrel = seq_tokens(50, 9000);
        auto parent = make_cow_snap(pt, 11);
        auto child1 = make_cow_snap(c1, 11);
        auto child2 = make_cow_snap(c2, 11);
        auto other = make_snap(unrel, 21);
        const auto kp = key_for(pt);
        const auto kc1 = key_for(c1);
        const auto kc2 = key_for(c2);
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 3, 1ULL << 24, true);
        cfg.delta_enabled = true;
        cfg.multi_root_pins = true;
        cfg.multi_root_max_pins = 2;
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(child1, true));
            CHECK(seed.store(child2, true));
            CHECK(seed.disk_delta_entries() == 2);
        }
        cfg.preload_enabled = true;
        cfg.preload_threads = 2;
        Q4SlabSnapshotCache cache(cfg);
        CHECK(cache.pin_root(kc1));
        CHECK(cache.disk_root_pinned_entries() == 1);
        // Store an unrelated entry: disk budget evicts the unpinned leaf child2 before
        // the root-pinned child1; parent is protected as non-leaf.
        CHECK(cache.store(other, true));
        CHECK(std::filesystem::exists(td.path + "/" + kp + ".q4sl"));
        CHECK(std::filesystem::exists(td.path + "/" + kc1 + ".q4sld"));
        CHECK(!std::filesystem::exists(td.path + "/" + kc2 + ".q4sld"));
        CHECK(cache.find_exact(c1) != nullptr);
        cache.wait_preload();
    }
    // Session branch layer: restore marks the content entry restored and policies use its key.
    {
        auto t = seq_tokens(20, 4000);
        auto snap = make_snap(t, 31);
        auto cfg = mem_cfg(4, 1ULL << 24);
        cfg.second_chance = true;
        cfg.prompt_anchors = true;
        cfg.prompt_max_anchors = 2;
        Q4SlabSnapshotCache cache(cfg);
        Q4SessionBranchConfig bcfg;
        bcfg.enabled = true;
        Q4SlabSessionBranches branches(cache, bcfg);
        const auto id = branches.save_root(snap, 0, false);
        Q4SessionBranchInfo info;
        CHECK(branches.info(id, &info));
        CHECK(cache.mark_prompt_boundary(info.key_hex));
        CHECK(cache.is_anchor(info.key_hex));
        CHECK(!cache.is_restored(info.key_hex));
        auto restored = branches.restore(id);
        CHECK(restored && restored->tokens == t);
        CHECK(cache.is_restored(info.key_hex));
    }
}

void test_preload_disabled_and_basic() {
    TempDir td;
    const auto ta = seq_tokens(12, 5000);
    const auto tb = seq_tokens(13, 5100);
    auto sa = make_snap(ta, 41);
    auto sb = make_snap(tb, 42);
    const auto ka = key_for(ta);
    const auto kb = key_for(tb);
    save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
    save_q4_slab_snapshot(td.path + "/" + kb + ".q4sl", *sb);

    // Disabled path: no background adoption, ordinary lazy disk load unchanged.
    {
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
        Q4SlabSnapshotCache cache(cfg);
        CHECK(!cache.preload_enabled() && cache.preload_planned() == 0);
        cache.wait_preload();
        CHECK(cache.memory_entries() == 0 && cache.preload_adopted() == 0);
        auto hit = cache.find_exact(ta);
        CHECK(hit && same_snapshot(*hit, *sa));
        CHECK(cache.memory_entries() == 1);
        CHECK(cache.preload_loaded() == 0 && cache.preload_promoted() == 0);
    }
    // Enabled preload validates, adopts, pins via existing system map and promotes on lookup.
    {
        auto cfg = preload_cfg(td.path);
        Q4SlabSnapshotCache cache(cfg);
        cache.wait_preload();
        CHECK(cache.preload_scanned() == 2);
        CHECK(cache.preload_planned() == 2 && cache.preload_done() == 2);
        CHECK(cache.preload_loaded() == 2 && cache.preload_adopted() == 2);
        CHECK(cache.preload_rejected() == 0);
        CHECK(cache.memory_entries() == 2 && cache.preloaded_entries() == 2);
        auto hit = cache.find_exact(ta);
        CHECK(hit && same_snapshot(*hit, *sa));
        CHECK(cache.preload_promoted() == 1 && cache.preloaded_entries() == 1);
        auto hit2 = cache.find_exact(tb);
        CHECK(hit2 && same_snapshot(*hit2, *sb));
        CHECK(cache.preload_promoted() == 2 && cache.preloaded_entries() == 0);
        // Subsequent lookup is an ordinary memory hit.
        auto hit3 = cache.find_exact(ta);
        CHECK(hit3 && same_snapshot(*hit3, *sa));
        CHECK(cache.preload_promoted() == 2);
    }
    // Preload overlaps construction: constructor returns while worker is gated and cache mutex
    // stays free; release lets adoption finish.
    {
        LoadGate gate;
        auto cfg = preload_cfg(td.path, 4, 1ULL << 24, 4);
        cfg.preload_threads = 1;
        cfg.preload_test_hook = [&gate] { gate(); };
        Q4SlabSnapshotCache cache(cfg);
        gate.wait_entered();
        CHECK(cache.memory_entries() == 0);
        CHECK(cache.store(make_snap(seq_tokens(7, 6000), 9), false));
        CHECK(cache.memory_entries() == 1);
        gate.release();
        cache.wait_preload();
        CHECK(cache.preload_done() == cache.preload_planned());
        CHECK(cache.preload_adopted() >= 1);
        CHECK(cache.preload_complete());
        CHECK(cache.memory_entries() >= 1 && cache.memory_entries() <= 4);
    }
}

void test_preload_identity_and_corrupt() {
    TempDir td;
    const auto ta = seq_tokens(12, 7000);
    auto old_snap = make_snap(ta, 0);
    auto new_snap = make_snap(ta, 1);
    const auto ka = key_for(ta);
    const std::string path = td.path + "/" + ka + ".q4sl";
    save_q4_slab_snapshot(path, *old_snap);
    // Capture exact identity/header for direct verification unit checks.
    slab_snapshot_cache_detail::Q4SlabFileIdentity ident;
    CHECK(slab_snapshot_cache_detail::stat_regular_file_identity(path, &ident, nullptr));
    std::vector<uint8_t> header;
    {
        const int fd = ::open(path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        slab_snapshot_cache_detail::Q4SlabFileIdentity hident;
        std::string why;
        CHECK(slab_snapshot_cache_detail::read_fd_identity_header(
            fd, kQ4SlabSnapshotHeaderBytes, &header, &hident, &why));
        CHECK(hident == ident);
        ::close(fd);
    }
    CHECK(slab_snapshot_cache_detail::verify_file_identity_and_header(path, ident, header, nullptr));

    // Replacement with a valid new payload after preload: identity changes, lookup must discard
    // the stale preload and strictly reload the new disk bytes from scratch.
    {
        auto cfg = preload_cfg(td.path, 4, 1ULL << 24, 4);
        Q4SlabSnapshotCache cache(cfg);
        cache.wait_preload();
        CHECK(cache.preload_adopted() == 1 && cache.preloaded_entries() == 1);
        save_q4_slab_snapshot(path, *new_snap);
        auto hit = cache.find_exact(ta);
        CHECK(hit && hit->prefill_logits == new_snap->prefill_logits);
        CHECK(cache.preload_stale() == 1);
        CHECK(cache.preloaded_entries() == 0);
        CHECK(cache.memory_entries() == 1);
    }
    // In-place header change with preserved dev/ino/size/mtime: header byte comparison rejects.
    {
        save_q4_slab_snapshot(path, *old_snap);
        slab_snapshot_cache_detail::Q4SlabFileIdentity old_ident;
        CHECK(slab_snapshot_cache_detail::stat_regular_file_identity(path, &old_ident, nullptr));
        std::vector<uint8_t> old_header;
        {
            const int fd = ::open(path.c_str(), O_RDONLY);
            slab_snapshot_cache_detail::Q4SlabFileIdentity hi;
            std::string why;
            CHECK(slab_snapshot_cache_detail::read_fd_identity_header(
                fd, kQ4SlabSnapshotHeaderBytes, &old_header, &hi, &why));
            ::close(fd);
        }
        auto cfg = preload_cfg(td.path, 4, 1ULL << 24, 4);
        Q4SlabSnapshotCache cache(cfg);
        cache.wait_preload();
        CHECK(cache.preload_adopted() == 1 && cache.preloaded_entries() == 1);
        // Rewrite in place with a valid new snapshot of identical size and restore exact mtime.
        const auto new_bytes = [&] {
            TempDir tmp;
            const std::string p = tmp.path + "/n.q4sl";
            save_q4_slab_snapshot(p, *new_snap);
            std::ifstream in(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
        }();
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(new_bytes.data()),
                      static_cast<std::streamsize>(new_bytes.size()));
            out.flush();
        }
        set_mtime_ns(path, old_ident.mtime_ns);
        slab_snapshot_cache_detail::Q4SlabFileIdentity now_ident;
        CHECK(slab_snapshot_cache_detail::stat_regular_file_identity(path, &now_ident, nullptr));
        CHECK(now_ident == old_ident);
        CHECK(!slab_snapshot_cache_detail::verify_file_identity_and_header(
            path, old_ident, old_header, nullptr));
        auto hit = cache.find_exact(ta);
        CHECK(hit && hit->prefill_logits == new_snap->prefill_logits);
        CHECK(cache.preload_stale() == 1 && cache.preloaded_entries() == 0);
    }
    // Corrupt payload CRC: background preload rejects; strict lookup fails closed (never serves
    // the old preloaded payload or corrupt bytes).
    {
        save_q4_slab_snapshot(path, *old_snap);
        {
            std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
            const std::streamoff off =
                static_cast<std::streamoff>(kQ4SlabSnapshotHeaderBytes + 8 +
                                            ta.size() * sizeof(int32_t) + 8 + 1);
            fs.seekg(off);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x5A;
            fs.seekp(off);
            fs.write(&c, 1);
            fs.flush();
        }
        auto cfg = preload_cfg(td.path, 4, 1ULL << 24, 4);
        Q4SlabSnapshotCache cache(cfg);
        cache.wait_preload();
        CHECK(cache.preload_rejected() == 1);
        CHECK(cache.preload_adopted() == 0 && cache.preloaded_entries() == 0);
        CHECK(cache.memory_entries() == 0);
        CHECK(throws_containing([&] { (void)cache.find_exact(ta); }, "CRC"));
    }
    // Valid preload then on-disk payload corruption before lookup: identity/header check drops
    // the stale entry and strict fallback fails closed with CRC error.
    {
        save_q4_slab_snapshot(path, *old_snap);
        auto cfg = preload_cfg(td.path, 4, 1ULL << 24, 4);
        Q4SlabSnapshotCache cache(cfg);
        cache.wait_preload();
        CHECK(cache.preload_adopted() == 1 && cache.preloaded_entries() == 1);
        {
            std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
            const std::streamoff off =
                static_cast<std::streamoff>(kQ4SlabSnapshotHeaderBytes + 8 +
                                            ta.size() * sizeof(int32_t) + 8 + 1);
            fs.seekg(off);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x5A;
            fs.seekp(off);
            fs.write(&c, 1);
            fs.flush();
        }
        CHECK(throws_containing([&] { (void)cache.find_exact(ta); }, "CRC"));
        CHECK(cache.preload_stale() == 1 && cache.preloaded_entries() == 0);
    }
    // Symlink entry is rejected fail-closed; foreign files are ignored.
    {
        TempDir sd;
        const std::string target = td.path + "/" + ka + ".q4sl";
        save_q4_slab_snapshot(target, *old_snap);
        std::filesystem::create_symlink(target, sd.path + "/" + ka + ".q4sl");
        CHECK(throws_containing([&] {
            auto cfg = disk_cfg(sd.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
            Q4SlabSnapshotCache cache(cfg);
        }, "Fail-closed"));
        std::filesystem::remove(sd.path + "/" + ka + ".q4sl");
        std::filesystem::remove(target);
        save_q4_slab_snapshot(sd.path + "/" + ka + ".q4sl", *old_snap);
        {
            std::ofstream out(sd.path + "/foreign.txt");
            out << "foreign";
        }
        auto cfg = preload_cfg(sd.path, 4, 1ULL << 24, 4);
        Q4SlabSnapshotCache cache(cfg);
        cache.wait_preload();
        CHECK(cache.preload_adopted() == 1);
        CHECK(cache.find_exact(ta) != nullptr);
    }
}

void test_preload_caps_vision_delta() {
    // Bounded preload selection: newest mtime first, entry/byte caps, memory slot/byte cap.
    {
        TempDir td;
        const auto ta = seq_tokens(8, 8000);
        const auto tb = seq_tokens(9, 8100);
        const auto tc = seq_tokens(10, 8200);
        auto sa = make_snap(ta, 1);
        auto sb = make_snap(tb, 2);
        auto sc = make_snap(tc, 3);
        const auto ka = key_for(ta);
        const auto kb = key_for(tb);
        const auto kc = key_for(tc);
        save_q4_slab_snapshot(td.path + "/" + ka + ".q4sl", *sa);
        save_q4_slab_snapshot(td.path + "/" + kb + ".q4sl", *sb);
        save_q4_slab_snapshot(td.path + "/" + kc + ".q4sl", *sc);
        set_mtime_ns(td.path + "/" + ka + ".q4sl", 1000000000000LL);
        set_mtime_ns(td.path + "/" + kb + ".q4sl", 2000000000000LL);
        set_mtime_ns(td.path + "/" + kc + ".q4sl", 3000000000000LL);
        auto cfg = preload_cfg(td.path, 4, 1ULL << 24, 4);
        cfg.preload_max_entries = 2;
        Q4SlabSnapshotCache cache(cfg);
        cache.wait_preload();
        CHECK(cache.preload_scanned() == 3);
        CHECK(cache.preload_planned() == 2 && cache.preload_adopted() == 2);
        CHECK(cache.memory_entries() == 2);
        // Newest two (B, C) were selected; A was skipped.
        CHECK(cache.find_exact(tb) != nullptr);
        CHECK(cache.find_exact(tc) != nullptr);
        CHECK(cache.find_exact(ta) != nullptr); // strict fallback load
        CHECK(cache.preload_loaded() == 2);
        CHECK(cache.preload_promoted() == 2);
        // Byte cap selects only one candidate.
        auto bcfg = preload_cfg(td.path, 4, 1ULL << 24, 4);
        bcfg.preload_max_bytes =
            static_cast<size_t>(std::filesystem::file_size(td.path + "/" + kc + ".q4sl"));
        Q4SlabSnapshotCache bcap(bcfg);
        bcap.wait_preload();
        CHECK(bcap.preload_planned() == 1 && bcap.preload_adopted() == 1);
        // Memory max_entries cap is honored during adoption.
        auto mcfg = preload_cfg(td.path, 1, 1ULL << 24, 4);
        mcfg.preload_max_entries = 3;
        mcfg.preload_threads = 1;
        Q4SlabSnapshotCache small(mcfg);
        small.wait_preload();
        CHECK(small.memory_entries() <= 1);
        CHECK(small.memory_bytes() <= mcfg.max_bytes);
        CHECK(small.preload_adopted() >= 1);
        CHECK(small.preload_complete());
    }
    // Preload with pinned system base respects existing system_map pin cap.
    {
        TempDir td;
        const auto t1 = seq_tokens(64, 9000);
        const auto t2 = seq_tokens(64, 9100);
        const auto k1 = key_for(t1);
        const auto k2 = key_for(t2);
        save_q4_slab_snapshot(td.path + "/" + k1 + ".q4sl", *make_pinned(t1, 1));
        save_q4_slab_snapshot(td.path + "/" + k2 + ".q4sl", *make_pinned(t2, 2));
        auto cfg = preload_cfg(td.path, 4, 1ULL << 24, 4);
        cfg.system_map = 1;
        cfg.max_m1_suffix = 1536;
        Q4SlabSnapshotCache cache(cfg);
        cache.wait_preload();
        CHECK(cache.preload_adopted() == 2);
        CHECK(cache.pinned_entries() <= 1);
        CHECK(cache.disk_pinned_entries() <= 1);
        CHECK(cache.pinned_entries() == 1);
    }
    // Vision preload and vision-delta chain identity verification.
    {
        TempDir td;
        const auto pt = seq_tokens(2050, 10000);
        const auto ct = seq_tokens(2200, 10000);
        const std::vector<Qwen4ImageKey> imgs = {make_vision_image(7, 100, 256)};
        auto parent = make_vision_snap(pt, imgs, 51);
        auto child = make_vision_snap(ct, imgs, 51);
        const auto kp = key_for_vision(pt, imgs);
        const auto kc = key_for_vision(ct, imgs);
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
        cfg.vision_cache = true;
        cfg.delta_enabled = true;
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store_vision(parent, true));
            CHECK(seed.store_vision(child, true));
            CHECK(seed.disk_vision_entries() == 2 && seed.disk_vision_delta_entries() == 1);
        }
        auto pcfg = cfg;
        pcfg.preload_enabled = true;
        pcfg.preload_threads = 2;
        pcfg.preload_max_entries = 4;
        Q4SlabSnapshotCache cache(pcfg);
        cache.wait_preload();
        CHECK(cache.preload_adopted() == 2 && cache.preloaded_entries() == 2);
        // Change the ancestor file before promoting the preloaded child: identity/header check
        // makes the stale child preload fall back to strict disk load of the new chain.
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        auto hit2 = cache.find_exact_vision(ct, imgs);
        CHECK(hit2 && same_snapshot(*hit2, *child));
        CHECK(cache.preload_stale() >= 1);
        CHECK(cache.find_exact_vision(pt, imgs) != nullptr);
        // Corrupt ancestor payload after preload: child lookup fails closed on strict fallback.
        save_q4_slab_snapshot_vision(td.path + "/" + kp + ".q4sv", *parent);
        auto cfg2 = pcfg;
        Q4SlabSnapshotCache cache2(cfg2);
        cache2.wait_preload();
        CHECK(cache2.preload_adopted() == 2);
        {
            std::fstream fs(td.path + "/" + kp + ".q4sv",
                            std::ios::in | std::ios::out | std::ios::binary);
            fs.seekp(static_cast<std::streamoff>(kQ4SlabVisionHeaderBytes + 8));
            char c = 0;
            fs.seekg(static_cast<std::streamoff>(kQ4SlabVisionHeaderBytes + 8));
            fs.read(&c, 1);
            c ^= 0x55;
            fs.seekp(static_cast<std::streamoff>(kQ4SlabVisionHeaderBytes + 8));
            fs.write(&c, 1);
            fs.flush();
        }
        CHECK(throws_containing([&] { (void)cache2.find_exact_vision(ct, imgs); }, "Fail-closed"));
    }
    // Text delta preload chain: adoption of full+delta, stale ancestor fallback, corrupt ancestor.
    {
        TempDir td;
        const auto pt = seq_tokens(2050, 11000);
        const auto ct = seq_tokens(2200, 11000);
        auto parent = make_cow_snap(pt, 61);
        auto child = make_cow_snap(ct, 61);
        const auto kp = key_for(pt);
        const auto kc = key_for(ct);
        auto cfg = disk_cfg(td.path, 4, 1ULL << 24, 4, 1ULL << 24, true);
        cfg.delta_enabled = true;
        {
            Q4SlabSnapshotCache seed(cfg);
            CHECK(seed.store(parent, true));
            CHECK(seed.store(child, true));
            CHECK(seed.disk_full_entries() == 1 && seed.disk_delta_entries() == 1);
        }
        auto pcfg = cfg;
        pcfg.preload_enabled = true;
        pcfg.preload_threads = 2;
        pcfg.preload_max_entries = 4;
        {
            Q4SlabSnapshotCache cache(pcfg);
            cache.wait_preload();
            CHECK(cache.preload_adopted() == 2);
            // Rewrite ancestor with a new valid full snapshot before promoting the preloaded child:
            // child preload is stale and strict disk fallback reconstructs from the new ancestor.
            auto parent_new = make_cow_snap(pt, 62);
            save_q4_slab_snapshot(td.path + "/" + kp + ".q4sl", *parent_new);
            auto hit2 = cache.find_exact(ct);
            CHECK(hit2 && hit2->tokens == ct);
            CHECK(cache.preload_stale() >= 1);
            auto hitp = cache.find_exact(pt);
            CHECK(hitp && hitp->prefill_logits == parent_new->prefill_logits);
        }
        // Corrupt ancestor before lookup after successful preload: strict fallback fails closed.
        {
            auto parent2 = make_cow_snap(pt, 63);
            save_q4_slab_snapshot(td.path + "/" + kp + ".q4sl", *parent2);
            Q4SlabSnapshotCache cache(pcfg);
            cache.wait_preload();
            CHECK(cache.preload_adopted() == 2);
            {
                std::fstream fs(td.path + "/" + kp + ".q4sl",
                                std::ios::in | std::ios::out | std::ios::binary);
                fs.seekg(static_cast<std::streamoff>(kQ4SlabSnapshotHeaderBytes + 8));
                char c = 0;
                fs.read(&c, 1);
                c ^= 0x33;
                fs.seekp(static_cast<std::streamoff>(kQ4SlabSnapshotHeaderBytes + 8));
                fs.write(&c, 1);
                fs.flush();
            }
            CHECK(throws_containing([&] { (void)cache.find_exact(ct); }, "CRC"));
            CHECK(cache.preload_stale() >= 1);
            CHECK(cache.preloaded_entries() <= 1);
        }
    }
}

} // namespace

int main() {
    test_env_parse();
    test_retention_disabled_compat();
    test_prompt_anchors_and_system_base();
    test_multi_root_pins_and_second_chance();
    test_retention_vision_delta_and_sessions();
    test_preload_disabled_and_basic();
    test_preload_identity_and_corrupt();
    test_preload_caps_vision_delta();
    std::printf("test_qwen4_slab_retention_preload_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
