// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for Qwen3.8-Flash-Next EXL3 PLE io_uring + LRU + SIMD ring decode:
//  - bit-exact 0-ULP scalar vs AVX2 (and AVX-512 when supported) decode for K=1..8 at row_dim=128 & 160
//  - multi-shard contiguous & gapped row_file_off() mapping
//  - io_uring vs pread vs RAM bit-exact gather parity (gather_batch, multi_positions, with_embeds)
//  - exact 8-way set-associative LRU hit/eviction, (head, row_id) keying, disabled=0 mode
//  - zero heap allocation on steady-state decode hot path (both LRU hit and NVMe miss)
//
//   g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -Isrc -DXE_SAFETENSORS_CPU_ONLY
//       -o /tmp/test_qwen4_exl3_ple_iouring_cpu tests/test_qwen4_exl3_ple_iouring_cpu.cpp src/safetensors.cpp
//   /tmp/test_qwen4_exl3_ple_iouring_cpu

#include "../src/qwen4_ngram_exl3.hpp"
#include "../src/qwen4_ple_table.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <random>
#include <unistd.h>
#include <vector>

using namespace xe2;

static std::atomic<bool> g_count_alloc{false};
static std::atomic<size_t> g_alloc_count{0};

__attribute__((noinline)) void* operator new(std::size_t sz) {
    if (g_count_alloc.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static void append_bytes(std::vector<uint8_t>& v, const void* p, size_t n) {
    const uint8_t* u = static_cast<const uint8_t*>(p);
    v.insert(v.end(), u, u + n);
}

static void pack_row_ref(uint8_t* dst, int D, int K, uint16_t scale_h, const uint16_t* syms) {
    const size_t rb = 2 + (size_t)D * (size_t)K / 8;
    std::memset(dst, 0, rb);
    std::memcpy(dst, &scale_h, 2);
    for (int i = 0; i < D; ++i) {
        const uint32_t sym = syms[i] & ((1u << K) - 1u);
        for (int b = 0; b < K; ++b) {
            const int bp = i * K + b;
            if ((sym >> b) & 1u) dst[2 + bp / 8] |= (uint8_t)(1u << (bp & 7));
        }
    }
}

static void decode_row_naive(const uint8_t* row, int D, int K, const uint16_t* bias_h, uint16_t* dst) {
    const auto& lut = exl3_mul1_lut();
    uint16_t scale_h = 0;
    std::memcpy(&scale_h, row, 2);
    const float scale = exl3_f16_to_f32(scale_h);
    for (int i = 0; i < D; ++i) {
        uint32_t state = 0;
        for (int j = 0; j * K < 16; ++j) {
            const int pos = (i - j + D) % D;
            uint32_t sym = 0;
            for (int b = 0; b < K; ++b) {
                const int bp = pos * K + b;
                sym |= (uint32_t)((row[2 + bp / 8] >> (bp & 7)) & 1u) << b;
            }
            state |= sym << (j * K);
        }
        const float bias = exl3_f16_to_f32(bias_h[i]);
        dst[i] = Qwen4NgramTable::f32_to_bf16_rn(lut[state & 0xFFFFu] * scale + bias);
    }
}

static std::string write_sharded_sidecar(const std::string& path, int D, int K, int rows, int n_shards,
                                         size_t gap_bytes, uint32_t seed) {
    const int words = 1 + D * K / 16;
    const size_t rb = (size_t)words * 2;
    std::mt19937 rng(seed);
    std::vector<uint16_t> bias(16 * (size_t)D);
    for (auto& b : bias) {
        float v = ((float)((int)(rng() % 2001) - 1000)) * 0.001f;
        b = exl3_f32_to_f16_rtne(v);
    }

    int64_t mult[3] = {1000003, 998244353, 19260817};
    int64_t vocab[16], offs[16];
    const int per_h = rows / 16;
    for (int h = 0; h < 16; ++h) {
        vocab[h] = per_h;
        offs[h] = (int64_t)h * per_h;
    }

    std::vector<uint8_t> data;
    auto add_blob = [&](const void* p, size_t n) {
        size_t o = data.size();
        append_bytes(data, p, n);
        return o;
    };
    size_t o_mult = add_blob(mult, sizeof(mult));
    size_t o_vocab = add_blob(vocab, sizeof(vocab));
    size_t o_offs = add_blob(offs, sizeof(offs));
    size_t o_bias = add_blob(bias.data(), bias.size() * 2);

    const std::string p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    auto ent = [&](const std::string& n, const char* dt, const std::string& shape, size_t a, size_t b) {
        return "\"" + n + "\":{\"dtype\":\"" + dt + "\",\"shape\":" + shape +
               ",\"data_offsets\":[" + std::to_string(a) + "," + std::to_string(b) + "]},";
    };

    std::string hdr = "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"version\":\"1\",\"K\":\"" +
                      std::to_string(K) + "\",\"codebook\":\"mul1\",\"row_dim\":\"" + std::to_string(D) +
                      "\",\"rows\":\"" + std::to_string(rows) + "\"}," +
                      ent(p + ".layer_multipliers", "I64", "[3]", o_mult, o_mult + 24) +
                      ent(p + ".head_vocab_sizes", "I64", "[16]", o_vocab, o_vocab + 128) +
                      ent(p + ".head_offsets", "I64", "[16]", o_offs, o_offs + 128) +
                      ent(p + ".head_bias", "F16", "[16," + std::to_string(D) + "]", o_bias, o_bias + bias.size() * 2);

    const int shard_rows = rows / n_shards;
    std::vector<uint16_t> syms((size_t)D);
    for (int s = 0; s < n_shards; ++s) {
        if (s > 0 && gap_bytes > 0) data.resize(data.size() + gap_bytes, 0xA5);
        const int rcount = (s + 1 == n_shards) ? (rows - s * shard_rows) : shard_rows;
        const size_t o_s = data.size();
        data.resize(o_s + (size_t)rcount * rb);
        for (int r = 0; r < rcount; ++r) {
            for (int i = 0; i < D; ++i) syms[i] = (uint16_t)rng();
            float sf = (r % 17 == 0) ? 0.0f : (r % 19 == 0) ? -0.375f : ((float)((int)(rng() % 200) - 100) * 0.03125f);
            pack_row_ref(data.data() + o_s + (size_t)r * rb, D, K, exl3_f32_to_f16_rtne(sf), syms.data());
        }
        const std::string tname = (n_shards == 1) ? (p + ".trellis") : (p + ".shard_" + std::to_string(s) + ".trellis");
        hdr += ent(tname, "I16", "[" + std::to_string(rcount) + "," + std::to_string(words) + "]", o_s, o_s + (size_t)rcount * rb);
    }
    hdr.pop_back();
    hdr += "}";
    std::ofstream f(path, std::ios::binary);
    uint64_t hl = hdr.size();
    f.write(reinterpret_cast<const char*>(&hl), 8);
    f.write(hdr.data(), (std::streamsize)hdr.size());
    f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
    return path;
}

static void test_simd_exactness() {
    std::mt19937 rng(777);
    const float test_scales[] = {0.0f, -0.0f, 1.0f, -0.75f, 0.00006103515625f, 12.5f, -3.140625f};
    __builtin_cpu_init();
    const bool has_avx2 = __builtin_cpu_supports("avx2");
    const bool has_avx512 = __builtin_cpu_supports("avx512f");

    for (int D : {128, 160}) {
        for (int K = 1; K <= 8; ++K) {
            const size_t rb = 2 + (size_t)D * (size_t)K / 8;
            std::vector<uint8_t> raw(rb);
            std::vector<uint16_t> syms((size_t)D);
            std::vector<uint16_t> bias_h((size_t)D);
            std::vector<float> bias_f((size_t)D);
            std::vector<uint16_t> ref(D), sc(D), v2(D), v512(D);

            int bad_sc = 0, bad_v2 = 0, bad_v512 = 0;
            for (int trial = 0; trial < 16; ++trial) {
                for (int i = 0; i < D; ++i) {
                    syms[i] = (uint16_t)rng();
                    float bv = (trial % 4 == 0) ? 0.0f : ((float)((int)(rng() % 4001) - 2000) * 0.002f);
                    bias_h[i] = exl3_f32_to_f16_rtne(bv);
                    bias_f[i] = exl3_f16_to_f32(bias_h[i]);
                }
                const uint16_t sc_h = exl3_f32_to_f16_rtne(test_scales[trial % 7]);
                pack_row_ref(raw.data(), D, K, sc_h, syms.data());

                decode_row_naive(raw.data(), D, K, bias_h.data(), ref.data());
                Qwen4Exl3NgramTable::decode_raw_scalar(raw.data(), D, K, bias_f.data(), sc.data());
                for (int i = 0; i < D; ++i) if (sc[i] != ref[i]) ++bad_sc;

                if (has_avx2) {
                    Qwen4Exl3NgramTable::decode_raw_avx2(raw.data(), D, K, bias_f.data(), v2.data());
                    for (int i = 0; i < D; ++i) if (v2[i] != ref[i]) ++bad_v2;
                }
                if (has_avx512) {
                    Qwen4Exl3NgramTable::decode_raw_avx512(raw.data(), D, K, bias_f.data(), v512.data());
                    for (int i = 0; i < D; ++i) if (v512[i] != ref[i]) ++bad_v512;
                }
            }
            CHECK(bad_sc == 0);
            if (has_avx2) CHECK(bad_v2 == 0);
            if (has_avx512) CHECK(bad_v512 == 0);
        }
    }
    std::printf("  SIMD exactness: avx2=%s avx512=%s active=%s\n",
                has_avx2 ? "yes" : "no", has_avx512 ? "yes" : "no", Qwen4Exl3NgramTable::active_isa_name());
}

static void test_lru_cache() {
    Exl3PleLruCache cache;
    cache.init_bytes(0, 62);
    CHECK(!cache.enabled() && cache.memory_bytes() == 0);
    uint8_t dummy[62]{}, out[62]{};
    CHECK(!cache.get(0, 42, out));
    cache.put(0, 42, dummy);
    CHECK(!cache.get(0, 42, out));

    // Exact 1-set, 8-way LRU eviction test.
    cache.init_sets(1, 62);
    CHECK(cache.enabled() && cache.num_sets() == 1 && cache.num_slots() == 8);
    for (uint64_t r = 0; r < 8; ++r) {
        std::memset(dummy, (int)(r + 10), 62);
        cache.put(0, r, dummy);
    }
    // Same row_id under a different head must NOT alias.
    CHECK(!cache.get(1, 0, out));
    // Touch row 0 (previously LRU) so row 1 becomes LRU.
    CHECK(cache.get(0, 0, out));
    CHECK(out[0] == 10 && out[61] == 10);
    // Insert row 8 -> must evict row 1, keeping row 0.
    std::memset(dummy, 99, 62);
    cache.put(0, 8, dummy);
    CHECK(!cache.get(0, 1, out));
    CHECK(cache.get(0, 0, out) && out[0] == 10);
    CHECK(cache.get(0, 8, out) && out[0] == 99);
    CHECK(cache.get(0, 7, out) && out[0] == 17);

    // Budget bound check.
    cache.init_bytes(1 << 20, 62);
    CHECK(cache.memory_bytes() > 0 && cache.memory_bytes() <= (1 << 20));
    cache.init_bytes(1 << 20, 162);
    CHECK(cache.memory_bytes() > 0 && cache.memory_bytes() <= (1 << 20));
}

static void test_io_parity_and_zero_alloc(const std::string& tmp_dir) {
    // Use 4096 rows (row_dim=160, K=3 -> 62 B/row -> ~254 KiB, spans 62+ 4 KiB pages) across 4 shards.
    const std::string p_contig = tmp_dir + "/q38_ple_w2a_contig.safetensors";
    const std::string p_gapped = tmp_dir + "/q38_ple_w2a_gapped.safetensors";
    const std::string p_d128 = tmp_dir + "/q38_ple_w2a_d128.safetensors";
    write_sharded_sidecar(p_contig, 160, 3, 4096, 4, 0, 1001);
    write_sharded_sidecar(p_gapped, 160, 3, 4096, 4, 137, 2002);
    write_sharded_sidecar(p_d128, 128, 5, 2048, 2, 0, 3003);

    auto verify_file = [&](const std::string& path, int D, bool expect_gap) {
        Qwen4Exl3NgramTable t_ram, t_uring, t_pread;
        ::setenv("XE_PLE_IO_URING", "1", 1);
        t_ram.load(path, "ram", 0, 0);
        t_uring.load(path, "nvme", 0, 1);
        ::setenv("XE_PLE_IO_URING", "0", 1);
        t_pread.load(path, "nvme", 0, 0); // LRU disabled -> forces real NVMe reads on every call
        ::unsetenv("XE_PLE_IO_URING");

        CHECK(t_ram.active_residency() == Qwen4NgramResidency::RAM);
        CHECK(t_uring.active_residency() == Qwen4NgramResidency::NVME);
        CHECK(t_pread.active_residency() == Qwen4NgramResidency::NVME);
        CHECK(t_uring.residency_mode_label() == "nvme");
        CHECK(t_uring.cache_bytes() > 0);
        CHECK(t_pread.cache_bytes() == 0);
        CHECK(!t_pread.io_uring_active());

        // Check row_file_off matches shard geometry (including non-contiguous gaps).
        const uint64_t expected_contig_span = (t_ram.num_rows - 1) * t_ram.row_bytes();
        const uint64_t actual_span = t_uring.row_file_off(t_ram.num_rows - 1) - t_uring.row_file_off(0);
        if (expect_gap) CHECK(actual_span > expected_contig_span);
        else CHECK(actual_span == expected_contig_span);

        NgramWorkerPool pool(4);
        std::mt19937 rng(4242 + D);
        std::vector<int32_t> tok_hist(256);
        for (auto& tk : tok_hist) tk = (int32_t)(rng() % 50000);
        // Repeat a few tokens to exercise duplicate-miss coalescing + LRU hits.
        for (int i = 64; i < 96; ++i) tok_hist[i] = tok_hist[i - 64];

        for (int M : {1, 4, 16, 128}) {
            const size_t n_el = (size_t)M * 16 * (size_t)D;
            std::vector<uint16_t> out_ram(n_el), out_uring(n_el), out_pread(n_el);
            t_ram.gather_batch(tok_hist.data(), 10, M, out_ram.data(), pool);
            t_uring.gather_batch(tok_hist.data(), 10, M, out_uring.data(), pool);
            t_pread.gather_batch(tok_hist.data(), 10, M, out_pread.data(), pool);
            CHECK(out_ram == out_uring);
            CHECK(out_ram == out_pread);
            // Repeat call on LRU-enabled table -> all hits.
            const uint64_t hits_before = t_uring.lru_hits();
            t_uring.gather_batch(tok_hist.data(), 10, M, out_uring.data(), pool);
            CHECK(out_ram == out_uring);
            CHECK(t_uring.lru_hits() > hits_before);
        }

        // gather_multi_positions parity.
        {
            const int M = 24;
            std::vector<const int32_t*> hists(M, tok_hist.data());
            std::vector<int> pos(M);
            for (int m = 0; m < M; ++m) pos[m] = (m * 7) % 200;
            const size_t n_el = (size_t)M * 16 * (size_t)D;
            std::vector<uint16_t> out_ram(n_el), out_uring(n_el), out_pread(n_el);
            t_ram.gather_multi_positions(hists.data(), pos.data(), M, out_ram.data(), pool);
            t_uring.gather_multi_positions(hists.data(), pos.data(), M, out_uring.data(), pool);
            t_pread.gather_multi_positions(hists.data(), pos.data(), M, out_pread.data(), pool);
            CHECK(out_ram == out_uring);
            CHECK(out_ram == out_pread);
        }

        // gather_batch_with_embeds parity.
        {
            const int M = 32, H = 64;
            std::vector<int32_t> small_tok(64);
            std::vector<uint16_t> emb_tbl(1024 * H);
            for (auto& tk : small_tok) tk = (int32_t)(rng() % 1024);
            for (auto& e : emb_tbl) e = (uint16_t)rng();
            std::vector<uint16_t> ple_r(M * 16 * D), ple_u(M * 16 * D);
            std::vector<uint16_t> emb_r(M * H), emb_u(M * H);
            std::vector<int> pos_r(M), pos_u(M);
            t_ram.gather_batch_with_embeds(small_tok.data(), 5, M, ple_r.data(), emb_tbl.data(), H, emb_r.data(), pos_r.data(), pool);
            t_uring.gather_batch_with_embeds(small_tok.data(), 5, M, ple_u.data(), emb_tbl.data(), H, emb_u.data(), pos_u.data(), pool);
            CHECK(ple_r == ple_u && emb_r == emb_u && pos_r == pos_u);
        }

        CHECK(t_pread.pread_batches() > 0);
        if (t_uring.io_uring_active()) CHECK(t_uring.io_uring_batches() > 0);
        CHECK(t_uring.nvme_reads() > 0 && t_pread.nvme_reads() > 0);

        // Zero-alloc steady-state decode (Gate G3): both LRU hits AND uncached NVMe misses (M=1, M=16).
        {
            std::vector<uint16_t> dst(16 * 16 * (size_t)D);
            // Warm up once.
            t_uring.gather_batch(tok_hist.data(), 20, 16, dst.data(), pool);
            t_pread.gather_batch(tok_hist.data(), 20, 16, dst.data(), pool);
            g_alloc_count.store(0, std::memory_order_relaxed);
            g_count_alloc.store(true, std::memory_order_relaxed);
            for (int iter = 0; iter < 8; ++iter) {
                t_uring.gather_batch(tok_hist.data(), 20, 16, dst.data(), pool); // LRU hit
                t_uring.gather_batch(tok_hist.data(), 20, 1, dst.data(), pool);  // single-tok hit
                t_pread.gather_batch(tok_hist.data(), 20, 16, dst.data(), pool); // uncached miss batch
                t_pread.decode_row_to_bf16((uint64_t)(iter * 7 + 1), iter % 16, dst.data()); // single-row miss
            }
            g_count_alloc.store(false, std::memory_order_relaxed);
            const size_t allocs = g_alloc_count.load(std::memory_order_relaxed);
            if (allocs != 0) std::printf("  UNEXPECTED steady-state allocs=%zu\n", allocs);
            CHECK(allocs == 0);
        }

        // Fail-closed bounds checks.
        uint16_t one[160];
        bool threw = false;
        try { t_uring.decode_row_to_bf16(t_uring.num_rows, 0, one); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { t_uring.decode_row_to_bf16(0, 16, one); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { t_uring.load(path, "bogus"); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    };

    verify_file(p_contig, 160, false);
    verify_file(p_gapped, 160, true);
    verify_file(p_d128, 128, false);

    ::unlink(p_contig.c_str());
    ::unlink(p_gapped.c_str());
    ::unlink(p_d128.c_str());
}

int main() {
    const char* base = std::getenv("XE_NGRAM_TEST_DIR");
    const std::string dir = base && base[0] ? std::string(base) : std::string("/tmp");

    test_simd_exactness();
    test_lru_cache();
    test_io_parity_and_zero_alloc(dir);

    std::printf("qwen4-exl3-ple-iouring-cpu: PASS %d checks, FAIL %d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
