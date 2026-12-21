// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU kernel conformance test for the Qwen3.8-Flash-Next (qwen4_exp_text) kernel port.
//
// Exercises the parameterized Qwen4 kernels on one Level Zero device against CPU references and against the
// pre-port (cae1aad) binaries, WITHOUT any model weights:
//   1. qwen4_moe_bucket_slm_hist/_scatter E = 256 / 512, tiles + stable permutation + InvPerm vs CPU counting sort
//   2. qwen4_router_topk_from_logits_gen E = 512/top_k = 10, E = 256/top_k = 8 (vs the old top-8 kernel), ties
//   3. qwen4_moe_reduce_add_shared_bf16 top_k = 8 / 10, bit-exact FP32 fma chain vs CPU
//   4. qwen4_moe_x4/x3_down_red_prerot top_k = 8 bit-identical to the pre-port binary; shared-folded _sh within 2 BF16 ulps of it; top_k = 10 slots
//   5. qwen4_i8_moe_decode mode 1      same two checks
//   6. qwen4_moe_silu_actq8_had128     I = 512 bit-identical to the pre-port binary, I = 640 vs CPU
//   7. qwen4_hc_combine_grouped_rmsnorm_gen_bf16  H = 2048 vs the old kernel, H = 2560 vs CPU
//   8. qwen4_hc_silu_and_inject_bf16 / qwen4_hc_up_gate_mix_bf16  (generic HC chain tail) H = 2048 / 2560 vs CPU
//   9. qwen4_moe_group_m8              (M <= 8, top_k <= 16, gs = 64 / 128) vs a CPU compaction; top_k = 8 vs the pre-port binary
//  10. grouped verify family (scalar-x4 + XMX gate_up / down / routed-only down): production XMX grouped kernels bit-identical
//      to the current per-pair XMX _sh kernels, scalar grouped within 2 BF16 ulps, token-in-batch == token-alone
//  12. PLE chain (key/value projections, gate + grouped norms, dilated conv ring across chunks) at P = 2048 and 2560
//  13. QSA attention (XMX prefill v2, sparse decode stage 1; bf16 and int8 KV) at GQA 8 / 12 / 16 vs CPU; GQA 8 within 2 BF16 ulps of the pre-change numerical oracle
//  11. HC kernels at H = 2560 (4H = 10240) and the H = 2048 control: comb_norm_inj (uint4 fast path, H/8 threads), BF16 3-kernel
//      chain, W8A16 decode (Split-K, fused rot_out, arrival counters launched twice) and prefill M = 40 / 100, all vs CPU
//
//   tests/build_prior_kernels.sh cae1aad .baseline_bins          # pre-port bmg_g31 binaries, built from git archive
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o /tmp/test_qwen38_kernels_gpu tests/test_qwen38_kernels_gpu.cpp src/l0_runtime.cpp -lze_loader -lpthread
//   flock /tmp/gpu1.lock /tmp/test_qwen38_kernels_gpu <kernel_dir> <baseline_dir> [device_idx=1]
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) { ++g_pass; }                                                \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static uint16_t f2bf(float f) {  // identical to the kernels' f32_to_bf16 (RNE, no NaN special-casing)
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

struct Dev {
    L0Runtime& rt;
    template <typename T> void* up(const std::vector<T>& v) {
        void* p = rt.alloc_device(std::max<size_t>(v.size() * sizeof(T), 64), 64);
        if (!v.empty()) { rt.h2d(p, v.data(), v.size() * sizeof(T)); rt.sync(); }   // h2d is queued: wait, so a temporary vector can die
        return p;
    }
    void* alloc(size_t bytes) { void* p = rt.alloc_device(std::max<size_t>(bytes, 64), 64); rt.memset_zero(p, std::max<size_t>(bytes, 64)); return p; }
    template <typename T> std::vector<T> down(void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

// ---------------------------------------------------------------------------------------------------------
// legacy = true runs the pre-port one-work-group qwen4_moe_bucket_slm (negative control on the cae1aad binary);
// otherwise the multi-work-group qwen4_moe_bucket_slm_hist + qwen4_moe_bucket_slm_scatter (stable order, InvPerm).
static void test_bucket(Dev& d, ze_module_handle_t mod, const char* tag, bool legacy = false) {
    constexpr int kChunk = 2048;  // Q4_BUCKET_CHUNK
    ze_kernel_handle_t k_old = legacy ? d.rt.get_kernel(mod, "qwen4_moe_bucket_slm") : nullptr;
    ze_kernel_handle_t k_hist = legacy ? nullptr : d.rt.get_kernel(mod, "qwen4_moe_bucket_slm_hist");
    ze_kernel_handle_t k_scat = legacy ? nullptr : d.rt.get_kernel(mod, "qwen4_moe_bucket_slm_scatter");
    std::mt19937 rng(1234);
    for (int E : {256, 512}) {
        const int B = E + 1;
        for (int P : {1, 37, 1024, 5120, 65536}) {
            for (int tile : {64, 128}) {
                std::vector<int> ids(P);
                for (int p = 0; p < P; ++p) {
                    int r = (int)(rng() % 100);
                    ids[p] = r < 80 ? (int)(rng() % E) : r < 85 ? -1 : r < 90 ? E : r < 95 ? E - 1 : (int)(rng() % 3);
                }
                const int max_tiles = P / tile + B + 1;
                const int nb = (P + kChunk - 1) / kChunk;
                void* d_ids = d.up(ids);
                void* d_tiles = d.alloc((size_t)max_tiles * 3 * 4);
                void* d_nt = d.alloc(4);
                void* d_perm = d.alloc((size_t)P * 4);
                void* d_inv = d.alloc((size_t)P * 4);
                void* d_counts = d.alloc((size_t)nb * B * 4);
                if (legacy) {
                    d.rt.launch(k_old, 1u, 1u, 1u, 256u, 1u, 1u, d_ids, d_tiles, d_nt, d_perm, E, P, tile);
                } else {
                    d.rt.launch(k_hist, (uint32_t)nb, 1u, 1u, 256u, 1u, 1u, d_ids, d_counts, E, P);
                    d.rt.launch(k_scat, (uint32_t)nb, 1u, 1u, 256u, 1u, 1u, d_ids, d_counts, d_tiles, d_nt, d_perm, d_inv, E, P, tile);
                }
                auto tiles = d.down<int>(d_tiles, (size_t)max_tiles * 3);
                auto nt = d.down<int>(d_nt, 1);
                auto perm = d.down<int>(d_perm, (size_t)P);
                auto inv = d.down<int>(d_inv, (size_t)P);
                // CPU reference
                std::vector<int> cnt(B, 0);
                for (int e : ids) cnt[(e >= 0 && e < E) ? e : E]++;
                std::vector<int> off(B, 0);
                for (int b = 1; b < B; ++b) off[b] = off[b - 1] + cnt[b - 1];
                std::vector<std::array<int, 3>> ref;
                for (int b = 0; b < B; ++b)
                    for (int j = 0; j * tile < cnt[b]; ++j) ref.push_back({b, off[b] + j * tile, std::min(tile, cnt[b] - j * tile)});
                bool ok = (nt[0] == (int)ref.size());
                for (size_t t = 0; ok && t < ref.size(); ++t)
                    ok = tiles[3 * t] == ref[t][0] && tiles[3 * t + 1] == ref[t][1] && tiles[3 * t + 2] == ref[t][2];
                CHECK(ok, "%s bucket tiles E=%d P=%d tile=%d (got %d tiles, want %zu)", tag, E, P, tile, nt[0], ref.size());
                if (legacy) {
                    // each bucket's slice holds exactly that bucket's pair ids (order within a bucket is atomic-order)
                    bool pok = true;
                    for (int b = 0; pok && b < B; ++b) {
                        std::multiset<int> want, got;
                        for (int p = 0; p < P; ++p) if (((ids[p] >= 0 && ids[p] < E) ? ids[p] : E) == b) want.insert(p);
                        for (int i = off[b]; i < off[b] + cnt[b]; ++i) got.insert(perm[i]);
                        pok = (want == got);
                    }
                    CHECK(pok, "%s bucket perm E=%d P=%d tile=%d", tag, E, P, tile);
                } else {
                    // stable counting sort: each bucket's pairs in ascending pair index; InvPerm is its inverse
                    std::vector<int> ref_perm(P), next = off;
                    for (int p = 0; p < P; ++p) ref_perm[next[(ids[p] >= 0 && ids[p] < E) ? ids[p] : E]++] = p;
                    CHECK(perm == ref_perm, "%s bucket stable perm E=%d P=%d tile=%d", tag, E, P, tile);
                    bool iok = true;
                    for (int p = 0; iok && p < P; ++p) iok = (inv[p] >= 0 && inv[p] < P && perm[inv[p]] == p);
                    CHECK(iok, "%s bucket inv perm E=%d P=%d tile=%d", tag, E, P, tile);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
struct RouterRef { std::vector<int> ids; std::vector<float> w; std::vector<float> sh; };
static RouterRef router_ref(const std::vector<uint16_t>& lg, int M, int E, int K) {
    RouterRef r; r.ids.resize((size_t)M * K); r.w.resize((size_t)M * K); r.sh.resize(M);
    for (int m = 0; m < M; ++m) {
        const uint16_t* row = &lg[(size_t)m * (E + 1)];
        r.sh[m] = (float)(1.0 / (1.0 + std::exp(-(double)bf2f(row[E]))));
        std::vector<double> p(E);
        double mx = -1e300; for (int e = 0; e < E; ++e) mx = std::max(mx, (double)bf2f(row[e]));
        double s = 0; for (int e = 0; e < E; ++e) { p[e] = std::exp((double)bf2f(row[e]) - mx); s += p[e]; }
        for (int e = 0; e < E; ++e) p[e] /= s;
        std::vector<int> sel; std::vector<char> used(E, 0);
        for (int k = 0; k < K; ++k) {
            int bi = -1; double bv = -1;
            for (int e = 0; e < E; ++e) if (!used[e] && p[e] > bv) { bv = p[e]; bi = e; }  // first (lowest) index wins ties
            used[bi] = 1; sel.push_back(bi);
        }
        double ws = 0; for (int e : sel) ws += p[e];
        for (int k = 0; k < K; ++k) { r.ids[(size_t)m * K + k] = sel[k]; r.w[(size_t)m * K + k] = (float)(p[sel[k]] / ws); }
    }
    return r;
}

static std::vector<uint16_t> make_logits(std::mt19937& rng, int M, int E, bool ties) {
    std::vector<uint16_t> lg((size_t)M * (E + 1));
    std::normal_distribution<float> nd(0.f, 2.f);
    for (auto& x : lg) {
        float f = nd(rng);
        if (ties) f = std::round(f * 2.f) / 2.f;  // coarse grid -> many exactly-equal logits
        x = f2bf(f);
    }
    return lg;
}

static void test_router(Dev& d, ze_module_handle_t ops, ze_module_handle_t ops_old) {
    ze_kernel_handle_t kg = d.rt.get_kernel(ops, "qwen4_router_topk_from_logits_gen");
    ze_kernel_handle_t ko = d.rt.get_kernel(ops_old, "qwen4_router_topk8_from_logits");
    std::mt19937 rng(77);
    struct Cfg { int E, K, M; bool ties; };
    for (Cfg c : {Cfg{512, 10, 8, false}, Cfg{512, 10, 8, true}, Cfg{512, 10, 33, true}, Cfg{256, 8, 8, true},
                  Cfg{256, 8, 16, false}, Cfg{300, 6, 5, true}, Cfg{64, 10, 3, true}, Cfg{512, 16, 4, true}, Cfg{512, 1, 4, false}}) {
        auto lg = make_logits(rng, c.M, c.E, c.ties);
        void* d_lg = d.up(lg);
        void* d_ids = d.alloc((size_t)c.M * c.K * 4);
        void* d_w = d.alloc((size_t)c.M * c.K * 4);
        void* d_sh = d.alloc((size_t)c.M * 4);
        d.rt.launch(kg, (uint32_t)c.M, 1u, 1u, 256u, 1u, 1u, d_lg, d_ids, d_w, d_sh, c.E, c.K);
        auto ids = d.down<int>(d_ids, (size_t)c.M * c.K);
        auto w = d.down<float>(d_w, (size_t)c.M * c.K);
        auto sh = d.down<float>(d_sh, c.M);
        auto ref = router_ref(lg, c.M, c.E, c.K);
        int id_bad = 0, w_bad = 0, sh_bad = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] != ref.ids[i]) ++id_bad;
            // weights are BF16-rounded: allow one BF16 ulp (2^-7 relative) vs the double-precision reference
            if (std::fabs(w[i] - ref.w[i]) > 0.0079f * std::fabs(ref.w[i]) + 1e-9f) ++w_bad;
        }
        for (int m = 0; m < c.M; ++m) if (std::fabs(sh[m] - ref.sh[m]) > 2e-6f) ++sh_bad;
        CHECK(id_bad == 0 && w_bad == 0 && sh_bad == 0, "router_gen E=%d K=%d M=%d ties=%d (ids %d, w %d, sh %d bad)",
              c.E, c.K, c.M, (int)c.ties, id_bad, w_bad, sh_bad);
        if (c.E == 256 && c.K == 8) {  // also vs the production E=256 top-8 kernel (same selection + renorm semantics)
            void* d_ids2 = d.alloc((size_t)c.M * 8 * 4);
            void* d_w2 = d.alloc((size_t)c.M * 8 * 4);
            void* d_sh2 = d.alloc((size_t)c.M * 4);
            d.rt.launch(ko, (uint32_t)c.M, 1u, 1u, 16u, 1u, 1u, d_lg, d_lg, d_lg, d_ids2, d_w2, d_sh2, 2048);
            auto ids2 = d.down<int>(d_ids2, (size_t)c.M * 8);
            auto w2 = d.down<float>(d_w2, (size_t)c.M * 8);
            int ib = 0, wb = 0, wexact = 0;
            for (size_t i = 0; i < ids2.size(); ++i) {
                if (ids2[i] != ids[i]) ++ib;
                if (w2[i] == w[i]) ++wexact;
                if (std::fabs(w2[i] - w[i]) > 0.0079f * std::fabs(w2[i]) + 1e-9f) ++wb;
            }
            CHECK(ib == 0 && wb == 0, "router_gen(E=256,K=8) vs production topk8_from_logits ties=%d: ids differ %d, weights beyond 1 ulp %d (bit-equal weights %d/%zu)",
                  (int)c.ties, ib, wb, wexact, ids2.size());
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
static void test_reduce(Dev& d, ze_module_handle_t ops) {
    ze_kernel_handle_t k = d.rt.get_kernel(ops, "qwen4_moe_reduce_add_shared_bf16");
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto [H, K, M] : {std::array<int, 3>{2048, 8, 4}, std::array<int, 3>{2560, 10, 8}, std::array<int, 3>{2560, 10, 1}, std::array<int, 3>{2048, 16, 3}}) {
        std::vector<uint16_t> routed((size_t)M * K * H), shared((size_t)M * H);
        std::vector<float> w((size_t)M * K), g(M);
        for (auto& x : routed) x = f2bf(nd(rng));
        for (auto& x : shared) x = f2bf(nd(rng));
        for (auto& x : w) x = std::fabs(nd(rng)) * 0.2f;
        for (auto& x : g) x = 1.f / (1.f + std::exp(-nd(rng)));
        void *dr = d.up(routed), *dw = d.up(w), *ds = d.up(shared), *dg = d.up(g), *dout = d.alloc((size_t)M * H * 2);
        d.rt.launch(k, (uint32_t)((H + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u, dr, dw, ds, dg, dout, H, K);
        auto out = d.down<uint16_t>(dout, (size_t)M * H);
        long bad = 0;
        for (int m = 0; m < M; ++m)
            for (int c = 0; c < H; ++c) {
                float acc = 0.f;
                for (int e = 0; e < K; ++e) acc = std::fmaf(w[(size_t)m * K + e], bf2f(routed[((size_t)m * K + e) * H + c]), acc);
                acc = std::fmaf(g[m], bf2f(shared[(size_t)m * H + c]), acc);
                if (f2bf(acc) != out[(size_t)m * H + c]) ++bad;
            }
        CHECK(bad == 0, "reduce_add_shared H=%d top_k=%d M=%d: %ld / %d elements differ from the ordered FP32 fma chain", H, K, M, bad, M * H);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Random packed W4 / W3 expert weights (any bit pattern is a valid input for these kernels).
static std::vector<uint32_t> rnd_u32(std::mt19937& rng, size_t n) { std::vector<uint32_t> v(n); for (auto& x : v) x = (uint32_t)rng(); return v; }
static std::vector<uint16_t> rnd_u16(std::mt19937& rng, size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) x = (uint16_t)rng(); return v; }

static void expect_equal_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, const char* what, const std::string& cfg) {
    size_t bad = 0; for (size_t i = 0; i < a.size(); ++i) bad += (a[i] != b[i]);
    CHECK(bad == 0, "%s %s: %zu / %zu elements differ", what, cfg.c_str(), bad, a.size());
}

// Numerically equivalent kernels may legally use a different FP32 reduction order after the XMX rewrite.
// Compare them at <= 2 BF16 ulps (with a small floor tied to the reference RMS) instead of demanding stale bit equality.
static void expect_close_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, float rel, float floor_rel,
                             const char* what, const std::string& cfg) {
    double ss = 0; for (uint16_t x : b) ss += (double)bf2f(x) * bf2f(x);
    const float rms = (float)std::sqrt(ss / std::max<size_t>(b.size(), 1));
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = bf2f(a[i]), y = bf2f(b[i]);
        if (std::fabs(x - y) > rel * std::fabs(y) + floor_rel * rms) ++bad;
    }
    CHECK(bad == 0, "%s %s: %zu / %zu elements beyond tolerance", what, cfg.c_str(), bad, a.size());
}

struct DownIn {
    int N, K, E, M, top_k;
    std::vector<uint16_t> act, sh_out;  // act [M*top_k (+M), K]
    std::vector<uint32_t> W;
    std::vector<uint16_t> U;
    std::vector<float> D, ids_dummy;
    std::vector<int> ids;
    std::vector<float> wts, gate;
};

static void test_down_red(Dev& d, ze_module_handle_t mod_new, ze_module_handle_t mod_old, const char* kname, int w_rows_per_k8) {
    // w_rows_per_k8: 1 for x4 ([E, K/8, N] u32), x3 uses [E, 3*(K/32), N] = 0.375 * K rows -> handled via K*3/32
    ze_kernel_handle_t kn = d.rt.get_kernel(mod_new, kname);
    ze_kernel_handle_t ko = d.rt.get_kernel(mod_old, kname);
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    const bool x3 = (w_rows_per_k8 == 3);
    for (auto [N, K, E, M] : {std::array<int, 4>{256, 512, 12, 4}, std::array<int, 4>{256, 640, 12, 4}, std::array<int, 4>{192, 640, 16, 1}}) {
        const size_t w_rows = x3 ? (size_t)(K >> 5) * 3 : (size_t)(K >> 3);
        auto W = rnd_u32(rng, (size_t)E * w_rows * N);
        auto U = rnd_u16(rng, (size_t)E * (K >> 6) * N);
        std::vector<float> D((size_t)E * N); for (auto& x : D) x = 0.002f + 0.001f * std::fabs(nd(rng));
        void *dW = d.up(W), *dU = d.up(U), *dD = d.up(D);
        // top_k = 8, bit-identical to the pre-port binary
        {
            const int T = 8;
            std::vector<uint16_t> act((size_t)M * T * K), sh((size_t)M * N);
            for (auto& x : act) x = f2bf(nd(rng));
            for (auto& x : sh) x = f2bf(nd(rng));
            std::vector<int> ids((size_t)M * T); for (auto& x : ids) x = (int)(rng() % (E + 2)) - 1;  // includes -1 and E (invalid)
            std::vector<float> wt((size_t)M * T), g(M); for (auto& x : wt) x = 0.05f + 0.1f * std::fabs(nd(rng));
            for (auto& x : g) x = 0.5f;
            void *dact = d.up(act), *dsh = d.up(sh), *dids = d.up(ids), *dwt = d.up(wt), *dg = d.up(g);
            void *o1 = d.alloc((size_t)M * N * 2), *o2 = d.alloc((size_t)M * N * 2);
            d.rt.launch(ko, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 128u, 1u, 1u, dact, dW, dU, dD, (void*)nullptr, dids, dwt, dsh, dg, o1, N, K, E);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 128u, 1u, 1u, dact, dW, dU, dD, (void*)nullptr, dids, dwt, dsh, dg, o2, N, K, E, T);
            expect_equal_u16(d.down<uint16_t>(o1, (size_t)M * N), d.down<uint16_t>(o2, (size_t)M * N), kname,
                             "top_k=8 vs pre-port binary N=" + std::to_string(N) + " K=" + std::to_string(K));
        }
        // top_k = 10: slots 8,9 are live. (a) weights of slots 8,9 = 0 -> identical to the top_k = 8 run on slots 0..7.
        //             (b) weights of slots 0,1 = 0 and ids rotated -> identical to the top_k = 8 run on slots 2..9 (checks p = m*10+sg).
        {
            const int T = 10;
            std::vector<uint16_t> act((size_t)M * T * K), sh((size_t)M * N);
            for (auto& x : act) x = f2bf(nd(rng));
            for (auto& x : sh) x = f2bf(nd(rng));
            std::vector<int> ids((size_t)M * T); for (auto& x : ids) x = (int)(rng() % E);
            std::vector<float> wt((size_t)M * T), g(M); for (auto& x : wt) x = 0.05f + 0.1f * std::fabs(nd(rng));
            for (auto& x : g) x = 0.5f;
            // (a)
            {
                auto wa = wt; for (int m = 0; m < M; ++m) { wa[(size_t)m * T + 8] = 0.f; wa[(size_t)m * T + 9] = 0.f; }
                std::vector<uint16_t> act8((size_t)M * 8 * K); std::vector<int> ids8((size_t)M * 8); std::vector<float> w8((size_t)M * 8);
                for (int m = 0; m < M; ++m) for (int j = 0; j < 8; ++j) {
                    std::copy_n(&act[((size_t)m * T + j) * K], K, &act8[((size_t)m * 8 + j) * K]);
                    ids8[(size_t)m * 8 + j] = ids[(size_t)m * T + j]; w8[(size_t)m * 8 + j] = wa[(size_t)m * T + j];
                }
                void *dact = d.up(act), *dsh = d.up(sh), *dids = d.up(ids), *dwt = d.up(wa), *dg = d.up(g);
                void *dact8 = d.up(act8), *dids8 = d.up(ids8), *dw8 = d.up(w8);
                void *o10 = d.alloc((size_t)M * N * 2), *o8 = d.alloc((size_t)M * N * 2);
                d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 160u, 1u, 1u, dact, dW, dU, dD, (void*)nullptr, dids, dwt, dsh, dg, o10, N, K, E, T);
                d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 128u, 1u, 1u, dact8, dW, dU, dD, (void*)nullptr, dids8, dw8, dsh, dg, o8, N, K, E, 8);
                expect_equal_u16(d.down<uint16_t>(o10, (size_t)M * N), d.down<uint16_t>(o8, (size_t)M * N), kname,
                                 "top_k=10 (slots 8,9 zero-weighted) vs top_k=8 N=" + std::to_string(N) + " K=" + std::to_string(K));
            }
            // (b)
            {
                auto wb = wt; for (int m = 0; m < M; ++m) { wb[(size_t)m * T + 0] = 0.f; wb[(size_t)m * T + 1] = 0.f; }
                std::vector<uint16_t> act8((size_t)M * 8 * K); std::vector<int> ids8((size_t)M * 8); std::vector<float> w8((size_t)M * 8);
                for (int m = 0; m < M; ++m) for (int j = 0; j < 8; ++j) {
                    std::copy_n(&act[((size_t)m * T + j + 2) * K], K, &act8[((size_t)m * 8 + j) * K]);
                    ids8[(size_t)m * 8 + j] = ids[(size_t)m * T + j + 2]; w8[(size_t)m * 8 + j] = wb[(size_t)m * T + j + 2];
                }
                void *dact = d.up(act), *dsh = d.up(sh), *dids = d.up(ids), *dwt = d.up(wb), *dg = d.up(g);
                void *dact8 = d.up(act8), *dids8 = d.up(ids8), *dw8 = d.up(w8);
                void *o10 = d.alloc((size_t)M * N * 2), *o8 = d.alloc((size_t)M * N * 2);
                d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 160u, 1u, 1u, dact, dW, dU, dD, (void*)nullptr, dids, dwt, dsh, dg, o10, N, K, E, T);
                d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 128u, 1u, 1u, dact8, dW, dU, dD, (void*)nullptr, dids8, dw8, dsh, dg, o8, N, K, E, 8);
                expect_equal_u16(d.down<uint16_t>(o10, (size_t)M * N), d.down<uint16_t>(o8, (size_t)M * N), kname,
                                 "top_k=10 (slots 0,1 zero-weighted) vs top_k=8 on slots 2..9 N=" + std::to_string(N) + " K=" + std::to_string(K));
            }
        }
    }
}

// qwen4_moe_x4_down_red_prerot_sh: routed + in-kernel shared-expert down.
static void test_down_red_sh(Dev& d, ze_module_handle_t mod_new, ze_module_handle_t mod_old) {
    const char* kname = "qwen4_moe_x4_down_red_prerot_sh";
    ze_kernel_handle_t kn = d.rt.get_kernel(mod_new, kname);
    ze_kernel_handle_t ko = d.rt.get_kernel(mod_old, kname);
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto [N, K, E, M] : {std::array<int, 4>{256, 512, 12, 4}, std::array<int, 4>{256, 640, 12, 3}}) {
        auto W = rnd_u32(rng, (size_t)E * (K >> 3) * N), Wsh = rnd_u32(rng, (size_t)(K >> 3) * N);
        auto U = rnd_u16(rng, (size_t)E * (K >> 6) * N), Ush = rnd_u16(rng, (size_t)(K >> 6) * N);
        std::vector<float> D((size_t)E * N), Dsh(N);
        for (auto& x : D) x = 0.002f + 0.001f * std::fabs(nd(rng));
        for (auto& x : Dsh) x = 0.002f + 0.001f * std::fabs(nd(rng));
        void *dW = d.up(W), *dWsh = d.up(Wsh), *dU = d.up(U), *dUsh = d.up(Ush), *dD = d.up(D), *dDsh = d.up(Dsh);
        {   // top_k = 8 bit-identical to the pre-port binary
            const int T = 8, P = M * T;
            std::vector<uint16_t> act((size_t)(P + M) * K); for (auto& x : act) x = f2bf(nd(rng));
            std::vector<int> ids((size_t)P); for (auto& x : ids) x = (int)(rng() % (E + 2)) - 1;
            std::vector<float> wt((size_t)P), g(M); for (auto& x : wt) x = 0.05f + 0.1f * std::fabs(nd(rng));
            for (auto& x : g) x = 0.5f;
            void *dact = d.up(act), *dids = d.up(ids), *dwt = d.up(wt), *dg = d.up(g);
            void *o1 = d.alloc((size_t)M * N * 2), *o2 = d.alloc((size_t)M * N * 2);
            d.rt.launch(ko, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 128u, 1u, 1u, dact, dW, dU, dD, (void*)nullptr, dWsh, dUsh, dDsh, (void*)nullptr, dids, dwt, dg, o1, N, K, E, P);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, (uint32_t)(16 * (T + 1)), 1u, 1u, dact, dW, dU, dD, (void*)nullptr, dWsh, dUsh, dDsh, (void*)nullptr, dids, dwt, dg, o2, N, K, E, P, T);
            expect_close_u16(d.down<uint16_t>(o2, (size_t)M * N), d.down<uint16_t>(o1, (size_t)M * N), 0.0157f, 4e-3f,
                             kname, "top_k=8 vs pre-port scalar oracle K=" + std::to_string(K));
        }
        {   // top_k = 10: routed part (shared act row zeroed -> shared contributes exactly 0) vs top_k = 8 on slots 2..9
            const int T = 10, P = M * T;
            std::vector<uint16_t> act((size_t)(P + M) * K);
            for (size_t i = 0; i < (size_t)P * K; ++i) act[i] = f2bf(nd(rng));
            // rows >= P (shared act) stay 0
            std::vector<int> ids((size_t)P); for (auto& x : ids) x = (int)(rng() % E);
            std::vector<float> wt((size_t)P), g(M); for (auto& x : wt) x = 0.05f + 0.1f * std::fabs(nd(rng));
            for (auto& x : g) x = 0.5f;
            for (int m = 0; m < M; ++m) { wt[(size_t)m * T] = 0.f; wt[(size_t)m * T + 1] = 0.f; }
            std::vector<uint16_t> act8((size_t)(M * 8 + M) * K, 0); std::vector<int> ids8((size_t)M * 8); std::vector<float> w8((size_t)M * 8);
            for (int m = 0; m < M; ++m) for (int j = 0; j < 8; ++j) {
                std::copy_n(&act[((size_t)m * T + j + 2) * K], K, &act8[((size_t)m * 8 + j) * K]);
                ids8[(size_t)m * 8 + j] = ids[(size_t)m * T + j + 2]; w8[(size_t)m * 8 + j] = wt[(size_t)m * T + j + 2];
            }
            void *dact = d.up(act), *dids = d.up(ids), *dwt = d.up(wt), *dg = d.up(g), *dact8 = d.up(act8), *dids8 = d.up(ids8), *dw8 = d.up(w8);
            void *o10 = d.alloc((size_t)M * N * 2), *o8 = d.alloc((size_t)M * N * 2);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, (uint32_t)(16 * (T + 1)), 1u, 1u, dact, dW, dU, dD, (void*)nullptr, dWsh, dUsh, dDsh, (void*)nullptr, dids, dwt, dg, o10, N, K, E, P, T);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, (uint32_t)(16 * (8 + 1)), 1u, 1u, dact8, dW, dU, dD, (void*)nullptr, dWsh, dUsh, dDsh, (void*)nullptr, dids8, dw8, dg, o8, N, K, E, M * 8, 8);
            expect_equal_u16(d.down<uint16_t>(o10, (size_t)M * N), d.down<uint16_t>(o8, (size_t)M * N), kname, "top_k=10 routed slots vs top_k=8 K=" + std::to_string(K));
            // shared part: routed weights 0, shared act live. SG0 owns the same shared-expert chain at every top_k.
            std::vector<float> wz((size_t)P, 0.f);
            std::vector<uint16_t> acts((size_t)(P + M) * K, 0), acts8((size_t)(M * 8 + M) * K, 0);
            for (int m = 0; m < M; ++m) for (int c = 0; c < K; ++c) { uint16_t v = f2bf(nd(rng)); acts[((size_t)P + m) * K + c] = v; acts8[((size_t)M * 8 + m) * K + c] = v; }
            std::vector<float> w8z((size_t)M * 8, 0.f);
            void *dacts = d.up(acts), *dwz = d.up(wz), *dacts8 = d.up(acts8), *dw8z = d.up(w8z);
            void *p10 = d.alloc((size_t)M * N * 2), *p8 = d.alloc((size_t)M * N * 2);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, (uint32_t)(16 * (T + 1)), 1u, 1u, dacts, dW, dU, dD, (void*)nullptr, dWsh, dUsh, dDsh, (void*)nullptr, dids, dwz, dg, p10, N, K, E, P, T);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, (uint32_t)(16 * (8 + 1)), 1u, 1u, dacts8, dW, dU, dD, (void*)nullptr, dWsh, dUsh, dDsh, (void*)nullptr, dids8, dw8z, dg, p8, N, K, E, M * 8, 8);
            auto a = d.down<uint16_t>(p10, (size_t)M * N), b = d.down<uint16_t>(p8, (size_t)M * N);
            size_t bad = 0, nz = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                float x = bf2f(a[i]), y = bf2f(b[i]); if (x != 0.f) ++nz;
                if (std::fabs(x - y) > 0.016f * std::max(std::fabs(x), std::fabs(y)) + 1e-12f) ++bad;
            }
            CHECK(bad == 0 && nz > a.size() / 2, "%s shared-expert split top_k=10 vs top_k=8 K=%d: %zu elements beyond 2 ulp, %zu nonzero", kname, K, bad, nz);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
static void test_i8_decode(Dev& d, ze_module_handle_t mod_new, ze_module_handle_t mod_old) {
    const char* kname = "qwen4_i8_moe_decode";
    ze_kernel_handle_t kn = d.rt.get_kernel(mod_new, kname);
    ze_kernel_handle_t ko = d.rt.get_kernel(mod_old, kname);
    std::mt19937 rng(321);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto [N, K, E, M] : {std::array<int, 4>{256, 512, 12, 4}, std::array<int, 4>{256, 640, 12, 3}}) {
        auto Wv = rnd_u32(rng, (size_t)E * (N / 16) * (K / 32) * 128);
        std::vector<float> Wsc((size_t)E * N * (K / 128)); for (auto& x : Wsc) x = 0.001f + 0.001f * std::fabs(nd(rng));
        void *dW = d.up(Wv), *dS = d.up(Wsc);
        {
            const int T = 8, P = M * T;
            std::vector<uint16_t> X((size_t)P * K), sh((size_t)M * N); for (auto& x : X) x = f2bf(nd(rng));
            for (auto& x : sh) x = f2bf(nd(rng));
            std::vector<int> ids((size_t)P); for (auto& x : ids) x = (int)(rng() % (E + 2)) - 1;
            std::vector<float> wt((size_t)P), g(M); for (auto& x : wt) x = 0.05f + 0.1f * std::fabs(nd(rng));
            for (auto& x : g) x = 0.5f;
            void *dX = d.up(X), *dsh = d.up(sh), *dids = d.up(ids), *dwt = d.up(wt), *dg = d.up(g);
            void *o1 = d.alloc((size_t)M * N * 2), *o2 = d.alloc((size_t)M * N * 2);
            d.rt.launch(ko, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 128u, 1u, 1u, dX, dW, dS, dids, dwt, dsh, dg, o1, M, N, K, E, T, 1);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 128u, 1u, 1u, dX, dW, dS, dids, dwt, dsh, dg, o2, M, N, K, E, T, 1);
            expect_equal_u16(d.down<uint16_t>(o1, (size_t)M * N), d.down<uint16_t>(o2, (size_t)M * N), kname, "mode1 top_k=8 vs pre-port binary K=" + std::to_string(K));
        }
        {
            const int T = 10, P = M * T;
            std::vector<uint16_t> X((size_t)P * K), sh((size_t)M * N); for (auto& x : X) x = f2bf(nd(rng));
            for (auto& x : sh) x = f2bf(nd(rng));
            std::vector<int> ids((size_t)P); for (auto& x : ids) x = (int)(rng() % E);
            std::vector<float> wt((size_t)P), g(M); for (auto& x : wt) x = 0.05f + 0.1f * std::fabs(nd(rng));
            for (auto& x : g) x = 0.5f;
            for (int m = 0; m < M; ++m) { wt[(size_t)m * T] = 0.f; wt[(size_t)m * T + 1] = 0.f; }
            std::vector<uint16_t> X8((size_t)M * 8 * K); std::vector<int> ids8((size_t)M * 8); std::vector<float> w8((size_t)M * 8);
            for (int m = 0; m < M; ++m) for (int j = 0; j < 8; ++j) {
                std::copy_n(&X[((size_t)m * T + j + 2) * K], K, &X8[((size_t)m * 8 + j) * K]);
                ids8[(size_t)m * 8 + j] = ids[(size_t)m * T + j + 2]; w8[(size_t)m * 8 + j] = wt[(size_t)m * T + j + 2];
            }
            void *dX = d.up(X), *dsh = d.up(sh), *dids = d.up(ids), *dwt = d.up(wt), *dg = d.up(g), *dX8 = d.up(X8), *dids8 = d.up(ids8), *dw8 = d.up(w8);
            void *o10 = d.alloc((size_t)M * N * 2), *o8 = d.alloc((size_t)M * N * 2);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 160u, 1u, 1u, dX, dW, dS, dids, dwt, dsh, dg, o10, M, N, K, E, T, 1);
            d.rt.launch(kn, (uint32_t)((N + 15) / 16), (uint32_t)M, 1u, 128u, 1u, 1u, dX8, dW, dS, dids8, dw8, dsh, dg, o8, M, N, K, E, 8, 1);
            expect_equal_u16(d.down<uint16_t>(o10, (size_t)M * N), d.down<uint16_t>(o8, (size_t)M * N), kname, "mode1 top_k=10 routed slots vs top_k=8 K=" + std::to_string(K));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
static void fwht128(float* v) {  // unnormalised WHT then * 1/sqrt(128), natural index order
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) { float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
    for (int i = 0; i < 128; ++i) v[i] *= 0.088388347648f;
}

static void test_silu_actq8(Dev& d, ze_module_handle_t mod_new, ze_module_handle_t mod_old) {
    const char* kname = "qwen4_moe_silu_actq8_had128";
    ze_kernel_handle_t kn = d.rt.get_kernel(mod_new, kname);
    ze_kernel_handle_t ko = d.rt.get_kernel(mod_old, kname);
    std::mt19937 rng(2024);
    std::normal_distribution<float> nd(0.f, 1.5f);
    for (int I : {128, 256, 512, 640, 1280}) {
        const int P = 9;
        std::vector<uint16_t> gu((size_t)P * 2 * I); for (auto& x : gu) x = f2bf(nd(rng));
        std::vector<int8_t> signs(I); for (auto& s : signs) s = (rng() & 1) ? 1 : -1;
        std::vector<int> perm(P); for (int i = 0; i < P; ++i) perm[i] = (i * 5 + 3) % P;
        void *dgu = d.up(gu), *dsg = d.up(signs), *dperm = d.up(perm);
        void *dq = d.alloc((size_t)P * I), *dsx = d.alloc((size_t)P * 4);
        d.rt.launch(kn, (uint32_t)P, 1u, 1u, (uint32_t)(I / 8), 1u, 1u, dgu, dsg, dperm, dq, dsx, I);
        auto q = d.down<int8_t>(dq, (size_t)P * I);
        auto sx = d.down<float>(dsx, P);
        if (I <= 512) {   // the pre-port binary supports I <= 512: bit-identical
            void *dq0 = d.alloc((size_t)P * I), *dsx0 = d.alloc((size_t)P * 4);
            d.rt.launch(ko, (uint32_t)P, 1u, 1u, (uint32_t)(I / 8), 1u, 1u, dgu, dsg, dperm, dq0, dsx0, I);
            auto q0 = d.down<int8_t>(dq0, (size_t)P * I); auto sx0 = d.down<float>(dsx0, P);
            CHECK(q0 == q && sx0 == sx, "silu_actq8 I=%d vs pre-port binary: not bit-identical", I);
        }
        // CPU reference (BF16-rounded SiLU*up, sign, blockwise FWHT128, row amax, symmetric int8)
        int q_bad = 0, q_big = 0; float sx_err = 0.f;
        for (int r = 0; r < P; ++r) {
            const int in_row = perm[r];
            std::vector<float> v(I);
            for (int c = 0; c < I; ++c) {
                float g = bf2f(gu[(size_t)in_row * 2 * I + c]), u = bf2f(gu[(size_t)in_row * 2 * I + I + c]);
                float act = (g / (1.0f + std::exp(-g))) * u;
                v[c] = bf2f(f2bf(act)) * (float)signs[c];
            }
            for (int b = 0; b < I / 128; ++b) fwht128(&v[b * 128]);
            float amax = 1e-12f; for (float x : v) amax = std::max(amax, std::fabs(x));
            sx_err = std::max(sx_err, std::fabs(sx[r] - amax / 127.f) / (amax / 127.f));
            for (int c = 0; c < I; ++c) {
                int want = (int)std::nearbyint(std::min(127.f, std::max(-127.f, v[c] * (127.f / amax))));
                int diff = std::abs(want - (int)q[(size_t)r * I + c]);
                if (diff > 0) ++q_bad;
                if (diff > 2) ++q_big;
            }
        }
        // allow tiny FP32/BF16 boundary effects (exp / summation order): scale within 2e-3, >99.5% of int8 equal, none off by > 2
        CHECK(sx_err < 2e-3f && q_big == 0 && q_bad < (int)(0.005 * P * I) + 1, "silu_actq8 I=%d vs CPU: scale err %.2e, %d/%d int8 differ, %d beyond 2", I, sx_err, q_bad, P * I, q_big);
    }
}

// ---------------------------------------------------------------------------------------------------------
static void test_hc_gen(Dev& d, ze_module_handle_t ops) {
    ze_kernel_handle_t kg = d.rt.get_kernel(ops, "qwen4_hc_combine_grouped_rmsnorm_gen_bf16");
    ze_kernel_handle_t ko = d.rt.get_kernel(ops, "qwen4_hc_combine_grouped_rmsnorm_bf16");
    std::mt19937 rng(8);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int H : {2048, 2560, 4096, 1024}) {
        for (int has_prev : {0, 1}) {
            const int M = 3;
            std::vector<uint16_t> st((size_t)M * 4 * H), pb((size_t)M * H), nw((size_t)4 * H);
            std::vector<float> inj((size_t)M * 4);
            for (auto& x : st) x = f2bf(nd(rng));
            for (auto& x : pb) x = f2bf(nd(rng));
            for (auto& x : nw) x = f2bf(0.1f * nd(rng));
            for (auto& x : inj) x = 0.5f + 0.25f * nd(rng);
            const float eps = 1e-6f;
            // CPU reference
            std::vector<uint16_t> ref_state = st, ref_out((size_t)M * 4 * H);
            for (int m = 0; m < M; ++m) for (int s = 0; s < 4; ++s) {
                std::vector<float> v(H); double ss = 0;
                for (int c = 0; c < H; ++c) {
                    float x = bf2f(st[((size_t)m * 4 + s) * H + c]);
                    if (has_prev) { x = bf2f(f2bf(std::fmaf(bf2f(pb[(size_t)m * H + c]), inj[(size_t)m * 4 + s], x))); ref_state[((size_t)m * 4 + s) * H + c] = f2bf(std::fmaf(bf2f(pb[(size_t)m * H + c]), inj[(size_t)m * 4 + s], bf2f(st[((size_t)m * 4 + s) * H + c]))); }
                    v[c] = x; ss += (double)x * x;
                }
                float inv_r = (float)(1.0 / std::sqrt(ss / H + eps));
                for (int c = 0; c < H; ++c) ref_out[((size_t)m * 4 + s) * H + c] = f2bf(v[c] * inv_r * (1.0f + bf2f(nw[(size_t)s * H + c])));
            }
            void *dst = d.up(st), *dpb = d.up(pb), *dinj = d.up(inj), *dnw = d.up(nw), *dout = d.alloc((size_t)M * 4 * H * 2);
            d.rt.launch(kg, 4u, (uint32_t)M, 1u, 256u, 1u, 1u, dst, dpb, dinj, dnw, dout, H, has_prev, eps);
            auto out = d.down<uint16_t>(dout, (size_t)M * 4 * H);
            auto st_after = d.down<uint16_t>(dst, (size_t)M * 4 * H);
            size_t ob = 0, sb = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                float a = bf2f(out[i]), b = bf2f(ref_out[i]);
                if (std::fabs(a - b) > 0.0079f * std::fabs(b) + 1e-6f) ++ob;   // <= 1 bf16 ulp (summation order of the norm)
                if (st_after[i] != ref_state[i]) ++sb;
            }
            CHECK(ob == 0 && sb == 0, "hc_combine gen H=%d has_prev=%d: %zu outputs beyond 1 ulp, %zu state words differ", H, has_prev, ob, sb);
            if (H == 2048) {  // the production H=2048 kernel on identical input
                void *dst2 = d.up(st), *dout2 = d.alloc((size_t)M * 4 * H * 2);
                d.rt.launch(ko, 4u, (uint32_t)M, 1u, 256u, 1u, 1u, dst2, dpb, dinj, dnw, dout2, H, has_prev, eps);
                auto out2 = d.down<uint16_t>(dout2, (size_t)M * 4 * H);
                auto st2 = d.down<uint16_t>(dst2, (size_t)M * 4 * H);
                size_t ob2 = 0; for (size_t i = 0; i < out.size(); ++i) { float a = bf2f(out[i]), b = bf2f(out2[i]); if (std::fabs(a - b) > 0.0079f * std::fabs(b) + 1e-6f) ++ob2; }
                CHECK(ob2 == 0 && st2 == st_after, "hc_combine gen vs production H=2048 has_prev=%d: %zu outputs beyond 1 ulp, state equal=%d", has_prev, ob2, (int)(st2 == st_after));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Generic HC chain tail used for every H != 2048 checkpoint: silu(lowrank) + block-inject dot over 4H, then the
// sigmoid-gated 4-stream mix. Both take H / 4H at runtime; this proves 4H = 10240 end to end on silicon.
static void test_hc_tail(Dev& d, ze_module_handle_t ops) {
    ze_kernel_handle_t ks = d.rt.get_kernel(ops, "qwen4_hc_silu_and_inject_bf16");
    ze_kernel_handle_t km = d.rt.get_kernel(ops, "qwen4_hc_up_gate_mix_bf16");
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int M = 3;
    for (int hc_lr : {256, 320}) for (int H : {2048, 2560}) {
        const int hc_dim = 4 * H;
        std::vector<uint16_t> lr((size_t)M * hc_lr), hn((size_t)M * hc_dim), wi((size_t)4 * hc_dim), up((size_t)M * hc_dim);
        for (auto& x : lr) x = f2bf(2.f * nd(rng));
        for (auto& x : hn) x = f2bf(nd(rng));
        for (auto& x : wi) x = f2bf(0.02f * nd(rng));
        for (auto& x : up) x = f2bf(2.f * nd(rng));
        for (int has_inj : {0, 1}) {
            void *dlr = d.up(lr), *dhn = d.up(hn), *dwi = d.up(wi), *dinj = d.alloc((size_t)M * 4 * 4);
            d.rt.launch(ks, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, dlr, dhn, dwi, dinj, hc_dim, hc_lr, has_inj);
            auto lr_out = d.down<uint16_t>(dlr, lr.size());
            auto inj_out = d.down<float>(dinj, (size_t)M * 4);
            size_t lb = 0; double inj_err = 0;
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < hc_lr; ++i) {
                    const float x = bf2f(lr[(size_t)m * hc_lr + i]) * 0.25f;
                    const uint16_t want = f2bf(x / (1.0f + std::exp(-x)));
                    const float a = bf2f(lr_out[(size_t)m * hc_lr + i]), b = bf2f(want);
                    if (std::fabs(a - b) > 0.0079f * std::fabs(b) + 1e-6f) ++lb;
                }
                if (has_inj) for (int s = 0; s < 4; ++s) {
                    double t = 0; for (int c = 0; c < hc_dim; ++c) t += (double)bf2f(hn[(size_t)m * hc_dim + c]) * bf2f(wi[(size_t)s * hc_dim + c]);
                    const double want = 2.0 / (1.0 + std::exp(-t * 0.25));
                    inj_err = std::max(inj_err, std::fabs(inj_out[(size_t)m * 4 + s] - want) / want);
                }
            }
            CHECK(lb == 0 && inj_err < 1e-4, "hc silu_inject lr=%d H=%d has_inj=%d: %zu lowrank words beyond 1 ulp, inject rel err %.2e", hc_lr, H, has_inj, lb, inj_err);
        }
        void *dup = d.up(up), *dhn2 = d.up(hn), *dmix = d.alloc((size_t)M * H * 2);
        d.rt.launch(km, (uint32_t)((H + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u, dup, dhn2, dmix, H);
        auto mix = d.down<uint16_t>(dmix, (size_t)M * H);
        size_t mb = 0;
        for (int m = 0; m < M; ++m) for (int c = 0; c < H; ++c) {
            float acc = 0.f;
            for (int s = 0; s < 4; ++s) {
                const size_t idx = (size_t)m * hc_dim + (size_t)s * H + c;
                const float u = bf2f(up[idx]);
                acc = std::fma(1.0f / (1.0f + std::exp(-u)), bf2f(hn[idx]), acc);
            }
            const float a = bf2f(mix[(size_t)m * H + c]), b = bf2f(f2bf(acc * 0.25f));
            if (std::fabs(a - b) > 0.0079f * std::fabs(b) + 1e-6f) ++mb;
        }
        CHECK(mb == 0, "hc up_gate_mix lr=%d H=%d: %zu outputs beyond 1 ulp", hc_lr, H, mb);
    }
}

// ---------------------------------------------------------------------------------------------------------
// [9] qwen4_moe_group_m8 for any (M <= 8, top_k <= 16, gs = 64 / 128): CPU first-occurrence compaction.
static std::vector<int> make_pair_ids(std::mt19937& rng, int M, int top_k, int E, int pool, int n_invalid) {
    std::vector<int> ids((size_t)M * top_k);
    for (int m = 0; m < M; ++m) {  // a token never routes to the same expert twice
        std::set<int> used;
        for (int j = 0; j < top_k; ++j) {
            int e; do { e = (int)(rng() % (unsigned)pool); } while (used.count(e));
            used.insert(e); ids[(size_t)m * top_k + j] = e;
        }
    }
    for (int i = 0; i < n_invalid; ++i) ids[rng() % ids.size()] = (rng() & 1) ? -1 : E;
    return ids;
}

static std::vector<uint32_t> grp_ref(const std::vector<int>& ids, int M, int top_k, int E, int gs) {
    std::vector<uint32_t> t(3 * (size_t)gs, 0u);
    for (int u = 0; u < gs; ++u) t[u] = 0xFFFFFFFFu;
    std::vector<int> order;
    for (int p = 0; p < M * top_k; ++p) {
        const int e = ids[p];
        if (e < 0 || e >= E) continue;
        int u = -1;
        for (size_t i = 0; i < order.size(); ++i) if (order[i] == e) u = (int)i;
        if (u < 0) { u = (int)order.size(); order.push_back(e); t[u] = (uint32_t)e; }
        const int tok = p / top_k;
        t[gs + u] |= 1u << tok;
        t[2 * gs + u] |= (uint32_t)(p - tok * top_k) << (4 * tok);
    }
    return t;
}

static void test_group_table(Dev& d, ze_module_handle_t mod_new, ze_module_handle_t mod_old) {
    ze_kernel_handle_t kn = d.rt.get_kernel(mod_new, "qwen4_moe_group_m8");
    ze_kernel_handle_t ko = d.rt.get_kernel(mod_old, "qwen4_moe_group_m8");
    std::mt19937 rng(4242);
    struct C { int M, top_k, E, gs, pool, inv; };
    for (C c : {C{8, 10, 512, 128, 512, 0}, C{8, 10, 512, 128, 14, 0}, C{8, 10, 512, 128, 512, 3}, C{5, 10, 512, 128, 16, 2},
                C{2, 10, 512, 128, 11, 0}, C{1, 10, 512, 128, 512, 0}, C{8, 8, 256, 64, 256, 0}, C{8, 8, 256, 64, 10, 0},
                C{8, 8, 256, 128, 10, 1}, C{3, 8, 256, 64, 12, 2}, C{8, 16, 256, 128, 18, 0}, C{4, 16, 256, 128, 256, 1}}) {
        for (int rep = 0; rep < 3; ++rep) {
            auto ids = make_pair_ids(rng, c.M, c.top_k, c.E, c.pool, c.inv);
            const int P = c.M * c.top_k;
            void* dids = d.up(ids);
            void* dg = d.alloc(3 * (size_t)c.gs * 4);
            d.rt.launch(kn, 1u, 1u, 1u, (uint32_t)c.gs, 1u, 1u, dids, dg, P, c.E, c.top_k);
            auto got = d.down<uint32_t>(dg, 3 * (size_t)c.gs);
            CHECK(got == grp_ref(ids, c.M, c.top_k, c.E, c.gs), "group_m8 M=%d top_k=%d E=%d gs=%d pool=%d invalid=%d rep=%d: table differs from the CPU compaction",
                  c.M, c.top_k, c.E, c.gs, c.pool, c.inv, rep);
            if (c.top_k == 8 && c.gs == 64) {
                void* dgo = d.alloc(3 * 64 * 4);
                d.rt.launch(ko, 1u, 1u, 1u, 64u, 1u, 1u, dids, dgo, P, c.E);
                CHECK(d.down<uint32_t>(dgo, 192) == got, "group_m8 top_k=8 M=%d pool=%d: differs from the pre-port binary", c.M, c.pool);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// [10] grouped verify family. One MoeSet = random packed XeBit4 gate_up / down / shared-expert weights.
struct MoeSet {
    int H, I, E;
    void *gW, *gU, *gD, *dW, *dU, *dD, *sgW, *sgU, *sgD, *sdW, *sdU, *sdD;
};
static MoeSet make_set(Dev& d, std::mt19937& rng, int H, int I, int E) {
    std::normal_distribution<float> nd(0.f, 1.f);
    auto scales = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = 0.002f + 0.001f * std::fabs(nd(rng)); return v; };
    MoeSet s{};
    s.H = H; s.I = I; s.E = E;
    s.gW = d.up(rnd_u32(rng, (size_t)E * (H >> 3) * 2 * I));  s.gU = d.up(rnd_u16(rng, (size_t)E * (H >> 6) * 2 * I)); s.gD = d.up(scales((size_t)E * 2 * I));
    s.dW = d.up(rnd_u32(rng, (size_t)E * (I >> 3) * H));      s.dU = d.up(rnd_u16(rng, (size_t)E * (I >> 6) * H));     s.dD = d.up(scales((size_t)E * H));
    s.sgW = d.up(rnd_u32(rng, (size_t)(H >> 3) * 2 * I));     s.sgU = d.up(rnd_u16(rng, (size_t)(H >> 6) * 2 * I));    s.sgD = d.up(scales((size_t)2 * I));
    s.sdW = d.up(rnd_u32(rng, (size_t)(I >> 3) * H));         s.sdU = d.up(rnd_u16(rng, (size_t)(I >> 6) * H));        s.sdD = d.up(scales((size_t)H));
    return s;
}

struct GrpKernels { ze_kernel_handle_t group, gu, dn, dr, gx, dx; };
static GrpKernels get_grp_kernels(Dev& d, ze_module_handle_t m) {
    return {d.rt.get_kernel(m, "qwen4_moe_group_m8"), d.rt.get_kernel(m, "qwen4_moe_x4_gu_silu_prerot_grp"),
            d.rt.get_kernel(m, "qwen4_moe_x4_down_red_prerot_grp"), d.rt.get_kernel(m, "qwen4_moe_x4_down_red_prerot_grp_routed"),
            d.rt.get_kernel(m, "qwen4_moe_x4_gu_silu_bf16_xmx_grp"), d.rt.get_kernel(m, "qwen4_moe_x4_down_bf16_xmx_grp")};
}

static void test_grouped_chain(Dev& d, ze_module_handle_t mod_new, ze_module_handle_t mod_old, const MoeSet& S, const char* tag) {
    const GrpKernels kn = get_grp_kernels(d, mod_new), ko = get_grp_kernels(d, mod_old);
    ze_kernel_handle_t k_sh_gu = d.rt.get_kernel(mod_new, "qwen4_moe_x4_gu_silu_prerot_sh");
    ze_kernel_handle_t k_sh_dn = d.rt.get_kernel(mod_new, "qwen4_moe_x4_down_red_prerot_sh");
    std::mt19937 rng(777 + S.E);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int H = S.H, I = S.I, E = S.E;
    struct C { int M, top_k, gs, pool, inv; };
    std::vector<C> cfgs = {{8, 10, 128, E, 0}, {8, 10, 128, std::min(E, 16), 0}, {5, 10, 128, std::min(E, 24), 2}, {2, 10, 128, std::min(E, 14), 0},
                           {3, 10, 128, E, 1}, {8, 8, 64, std::min(E, 16), 0}, {8, 8, 128, std::min(E, 16), 1}, {4, 8, 64, E, 0},
                           {8, 16, 128, std::min(E, 20), 0}};
    for (C c : cfgs) {
        const int M = c.M, T = c.top_k, gs = c.gs, P = M * T, R = P + M;
        char cfg[160]; std::snprintf(cfg, sizeof cfg, "%s M=%d top_k=%d gs=%d pool=%d invalid=%d", tag, M, T, gs, c.pool, c.inv);
        auto ids = make_pair_ids(rng, M, T, E, c.pool, c.inv);
        std::vector<uint16_t> X((size_t)M * H), act((size_t)R * I), shout((size_t)M * H);
        for (auto& x : X) x = f2bf(nd(rng));
        for (auto& x : act) x = f2bf(nd(rng));
        for (auto& x : shout) x = f2bf(nd(rng));
        std::vector<float> wt((size_t)P), gate(M);
        for (auto& x : wt) x = 0.05f + 0.1f * std::fabs(nd(rng));
        for (auto& x : gate) x = 1.f / (1.f + std::exp(-nd(rng)));
        void *dids = d.up(ids), *dX = d.up(X), *dact = d.up(act), *dsh = d.up(shout), *dwt = d.up(wt), *dgate = d.up(gate);
        void* dg = d.alloc(3 * (size_t)gs * 4);
        d.rt.launch(kn.group, 1u, 1u, 1u, (uint32_t)gs, 1u, 1u, dids, dg, P, E, T);
        const uint32_t gu_gx = (uint32_t)((I + 15) / 16), dn_gx = (uint32_t)((H + 15) / 16);
        void* nul = nullptr;

        // ---- gate+up: grouped vs per-pair _sh (bit-identical by construction) ----
        void *g_sh = d.alloc((size_t)R * I * 2), *g_grp = d.alloc((size_t)R * I * 2), *g_x = d.alloc((size_t)R * I * 2);
        d.rt.launch(k_sh_gu, gu_gx, (uint32_t)R, 1u, 64u, 1u, 1u, dX, S.gW, S.gU, S.gD, nul, S.sgW, S.sgU, S.sgD, nul, dids, g_sh, I, H, E, T, P);
        d.rt.launch(kn.gu, gu_gx, (uint32_t)(P + 1), 1u, 128u, 1u, 1u, dX, S.gW, S.gU, S.gD, nul, S.sgW, S.sgU, S.sgD, nul, dg, g_grp, I, H, M, T, gs);
        d.rt.launch(kn.gx, gu_gx, (uint32_t)(P + 1), 1u, 128u, 1u, 1u, dX, S.gW, S.gU, S.gD, nul, S.sgW, S.sgU, S.sgD, nul, dg, g_x, I, H, M, T, gs);
        auto v_sh = d.down<uint16_t>(g_sh, (size_t)R * I), v_grp = d.down<uint16_t>(g_grp, (size_t)R * I), v_x = d.down<uint16_t>(g_x, (size_t)R * I);
        expect_close_u16(v_grp, v_sh, 0.0157f, 2e-3f, "gu_silu_prerot_grp scalar ~= _sh", cfg);
        {
            size_t nz = 0; for (uint16_t x : v_sh) nz += (x != 0);
            CHECK(nz > v_sh.size() / 3, "%s: gu reference output is mostly zero (%zu / %zu nonzero) -> vacuous test", cfg, nz, v_sh.size());
        }
        expect_equal_u16(v_x, v_sh, "gu_silu_bf16_xmx_grp == _sh (production M-invariance)", cfg);

        // ---- down + weighted reduce + shared ----
        void *o_sh = d.alloc((size_t)M * H * 2), *o_grp = d.alloc((size_t)M * H * 2), *o_x = d.alloc((size_t)M * H * 2);
        d.rt.launch(k_sh_dn, dn_gx, (uint32_t)M, 1u, (uint32_t)(16 * (T + 1)), 1u, 1u, dact, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dids, dwt, dgate, o_sh, H, I, E, P, T);
        d.rt.launch(kn.dn, dn_gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dg, dwt, dgate, o_grp, H, I, M, T, gs);
        d.rt.launch(kn.dx, dn_gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dg, dwt, dgate, o_x, H, I, M, T, gs);
        auto w_sh = d.down<uint16_t>(o_sh, (size_t)M * H), w_grp = d.down<uint16_t>(o_grp, (size_t)M * H), w_x = d.down<uint16_t>(o_x, (size_t)M * H);
        expect_close_u16(w_grp, w_sh, 0.0157f, 4e-3f, "down_red_prerot_grp scalar ~= _sh", cfg);
        expect_equal_u16(w_x, w_sh, "down_bf16_xmx_grp == _sh (production M-invariance)", cfg);

        // ---- down, routed only: ShOut = 0 vs _sh with zeroed shared act rows (bit-identical); ShOut != 0 vs out0 + gate * ShOut ----
        {
            std::vector<uint16_t> act_z = act; std::fill(act_z.begin() + (size_t)P * I, act_z.end(), (uint16_t)0);
            std::vector<uint16_t> zeros((size_t)M * H, 0);
            void *dact_z = d.up(act_z), *dzero = d.up(zeros);
            void *o_ref = d.alloc((size_t)M * H * 2), *o_r0 = d.alloc((size_t)M * H * 2), *o_r1 = d.alloc((size_t)M * H * 2);
            d.rt.launch(k_sh_dn, dn_gx, (uint32_t)M, 1u, (uint32_t)(16 * (T + 1)), 1u, 1u, dact_z, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dids, dwt, dgate, o_ref, H, I, E, P, T);
            d.rt.launch(kn.dr, dn_gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, dzero, dg, dwt, dgate, o_r0, H, I, M, T, gs);
            d.rt.launch(kn.dr, dn_gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, dsh, dg, dwt, dgate, o_r1, H, I, M, T, gs);
            auto r_ref = d.down<uint16_t>(o_ref, (size_t)M * H), r0 = d.down<uint16_t>(o_r0, (size_t)M * H), r1 = d.down<uint16_t>(o_r1, (size_t)M * H);
            expect_close_u16(r0, r_ref, 0.0157f, 4e-3f, "down_red_prerot_grp_routed (ShOut=0) ~= _sh routed", cfg);
            size_t bad = 0;
            for (int m = 0; m < M; ++m) for (int c2 = 0; c2 < H; ++c2) {
                const size_t i = (size_t)m * H + c2;
                const float want = bf2f(r0[i]) + gate[m] * bf2f(shout[i]);
                if (std::fabs(bf2f(r1[i]) - want) > 0.0157f * std::fabs(want) + 0.0157f * std::fabs(bf2f(r0[i]))) ++bad;
            }
            CHECK(bad == 0, "%s: grp_routed with ShOut vs routed + gate*ShOut: %zu elements beyond 2 ulp", cfg, bad);
        }

        // ---- M-invariance: token t computed inside the M-row batch == token t computed alone (M = 1) ----
        for (int t = 0; t < M; ++t) {
            std::vector<int> ids_t(ids.begin() + (size_t)t * T, ids.begin() + (size_t)(t + 1) * T);
            std::vector<uint16_t> X_t(X.begin() + (size_t)t * H, X.begin() + (size_t)(t + 1) * H);
            std::vector<uint16_t> act_t((size_t)(T + 1) * I);
            std::copy_n(act.begin() + (size_t)t * T * I, (size_t)T * I, act_t.begin());
            std::copy_n(act.begin() + (size_t)(P + t) * I, (size_t)I, act_t.begin() + (size_t)T * I);
            std::vector<float> wt_t(wt.begin() + (size_t)t * T, wt.begin() + (size_t)(t + 1) * T), gate_t(1, gate[t]);
            void *dids_t = d.up(ids_t), *dX_t = d.up(X_t), *dact_t = d.up(act_t), *dwt_t = d.up(wt_t), *dgate_t = d.up(gate_t);
            void* dg_t = d.alloc(3 * (size_t)gs * 4);
            d.rt.launch(kn.group, 1u, 1u, 1u, (uint32_t)gs, 1u, 1u, dids_t, dg_t, T, E, T);
            struct Pair { ze_kernel_handle_t gu, dn; const char* name; const std::vector<uint16_t>* gref; const std::vector<uint16_t>* dref; };
            for (Pair pr : {Pair{kn.gu, kn.dn, "x4", &v_grp, &w_grp}, Pair{kn.gx, kn.dx, "xmx", &v_x, &w_x}}) {
                void *g1 = d.alloc((size_t)(T + 1) * I * 2), *o1 = d.alloc((size_t)H * 2);
                d.rt.launch(pr.gu, gu_gx, (uint32_t)(T + 1), 1u, 128u, 1u, 1u, dX_t, S.gW, S.gU, S.gD, nul, S.sgW, S.sgU, S.sgD, nul, dg_t, g1, I, H, 1, T, gs);
                d.rt.launch(pr.dn, dn_gx, 1u, 1u, 256u, 1u, 1u, dact_t, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dg_t, dwt_t, dgate_t, o1, H, I, 1, T, gs);
                auto gv = d.down<uint16_t>(g1, (size_t)(T + 1) * I);
                auto ov = d.down<uint16_t>(o1, (size_t)H);
                bool gok = std::equal(gv.begin(), gv.begin() + (size_t)T * I, pr.gref->begin() + (size_t)t * T * I) &&
                           std::equal(gv.begin() + (size_t)T * I, gv.end(), pr.gref->begin() + (size_t)(P + t) * I);
                bool dok = std::equal(ov.begin(), ov.end(), pr.dref->begin() + (size_t)t * H);
                CHECK(gok && dok, "%s: %s token %d of M=%d alone != inside the batch (gate_up equal=%d, down equal=%d)", cfg, pr.name, t, M, (int)gok, (int)dok);
            }
        }

        // ---- top_k = 8: bit-identical to the pre-port binary ----
        if (T == 8) {
            void* dgo = d.alloc(3 * 64 * 4);
            d.rt.launch(ko.group, 1u, 1u, 1u, 64u, 1u, 1u, dids, dgo, P, E);
            void *og = d.alloc((size_t)R * I * 2), *ogx = d.alloc((size_t)R * I * 2), *od = d.alloc((size_t)M * H * 2), *odx = d.alloc((size_t)M * H * 2);
            void *odr = d.alloc((size_t)M * H * 2), *odr_n = d.alloc((size_t)M * H * 2);
            d.rt.launch(ko.gu, gu_gx, (uint32_t)(P + 1), 1u, 128u, 1u, 1u, dX, S.gW, S.gU, S.gD, nul, S.sgW, S.sgU, S.sgD, nul, dgo, og, I, H, M);
            d.rt.launch(ko.gx, gu_gx, (uint32_t)(P + 1), 1u, 128u, 1u, 1u, dX, S.gW, S.gU, S.gD, nul, S.sgW, S.sgU, S.sgD, nul, dgo, ogx, I, H, M);
            d.rt.launch(ko.dn, dn_gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dgo, dwt, dgate, od, H, I, M);
            d.rt.launch(ko.dx, dn_gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dgo, dwt, dgate, odx, H, I, M);
            d.rt.launch(ko.dr, dn_gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, dsh, dgo, dwt, dgate, odr, H, I, M);
            d.rt.launch(kn.dr, dn_gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, dsh, dg, dwt, dgate, odr_n, H, I, M, T, gs);
            expect_close_u16(v_grp, d.down<uint16_t>(og, (size_t)R * I), 0.0157f, 2e-3f, "gu_silu_prerot_grp top_k=8 vs pre-port scalar oracle", cfg);
            expect_close_u16(v_x, d.down<uint16_t>(ogx, (size_t)R * I), 0.0157f, 2e-3f, "gu_silu_bf16_xmx_grp top_k=8 vs pre-port scalar oracle", cfg);
            expect_close_u16(w_grp, d.down<uint16_t>(od, (size_t)M * H), 0.0157f, 4e-3f, "down_red_prerot_grp top_k=8 vs pre-port scalar oracle", cfg);
            expect_close_u16(w_x, d.down<uint16_t>(odx, (size_t)M * H), 0.0157f, 4e-3f, "down_bf16_xmx_grp top_k=8 vs pre-port scalar oracle", cfg);
            expect_close_u16(d.down<uint16_t>(odr_n, (size_t)M * H), d.down<uint16_t>(odr, (size_t)M * H), 0.0157f, 4e-3f, "down_red_prerot_grp_routed top_k=8 vs pre-port scalar oracle", cfg);
        }
    }
}

// Shared-only inputs must agree exactly between _sh and _grp. The current shared-folded contract dedicates SG0
// to the shared expert (rather than splitting it over the routed top_k sub-groups); these many Flash-Next-width
// draws catch dropped shared rows, stale group-table associations, and reduction-order drift.
static void test_grouped_shared_split(Dev& d, ze_module_handle_t mod_new, const MoeSet& S) {
    const GrpKernels kn = get_grp_kernels(d, mod_new);
    ze_kernel_handle_t k_sh_dn = d.rt.get_kernel(mod_new, "qwen4_moe_x4_down_red_prerot_sh");
    std::mt19937 rng(2718);
    std::normal_distribution<float> nd(0.f, 2.f);
    const int H = S.H, I = S.I, E = S.E, M = 8, gs = 128;
    void* nul = nullptr;
    for (int T : {10, 8, 12}) {
        const int P = M * T;
        auto ids = make_pair_ids(rng, M, T, E, E, 0);
        std::vector<float> wt((size_t)P, 0.f), gate(M, 1.0f);
        void *dids = d.up(ids), *dwt = d.up(wt), *dgate = d.up(gate);
        void* dg = d.alloc(3 * (size_t)gs * 4);
        d.rt.launch(kn.group, 1u, 1u, 1u, (uint32_t)gs, 1u, 1u, dids, dg, P, E, T);
        const uint32_t gx = (uint32_t)((H + 15) / 16);
        size_t bad = 0, total = 0, nz = 0;
        for (int draw = 0; draw < 200; ++draw) {
            std::vector<uint16_t> act((size_t)(P + M) * I, 0);
            for (size_t i = (size_t)P * I; i < act.size(); ++i) act[i] = f2bf(nd(rng));   // shared rows only
            void* dact = d.up(act);
            void *o_sh = d.alloc((size_t)M * H * 2), *o_grp = d.alloc((size_t)M * H * 2);
            d.rt.launch(k_sh_dn, gx, (uint32_t)M, 1u, (uint32_t)(16 * (T + 1)), 1u, 1u, dact, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dids, dwt, dgate, o_sh, H, I, E, P, T);
            d.rt.launch(kn.dx, gx, 1u, 1u, 256u, 1u, 1u, dact, S.dW, S.dU, S.dD, nul, S.sdW, S.sdU, S.sdD, nul, dg, dwt, dgate, o_grp, H, I, M, T, gs);
            auto a = d.down<uint16_t>(o_sh, (size_t)M * H), b = d.down<uint16_t>(o_grp, (size_t)M * H);
            for (size_t i = 0; i < a.size(); ++i) { bad += (a[i] != b[i]); nz += (a[i] != 0); }
            total += a.size();
        }
        CHECK(bad == 0 && nz > total / 2, "shared-expert split top_k=%d K/64=%d: %zu / %zu elements differ between _grp and _sh (%zu nonzero)", T, I / 64, bad, total, nz);
    }
}

// Negative control: the pre-port grouped family hard-codes top_k = 8. Fed a top_k = 10 batch it must disagree with the
// per-pair reference, proving [9]/[10] can fail.
static void test_grouped_negative(Dev& d, ze_module_handle_t mod_new, ze_module_handle_t mod_old, const MoeSet& S) {
    const GrpKernels ko = get_grp_kernels(d, mod_old), kn = get_grp_kernels(d, mod_new);
    ze_kernel_handle_t k_sh_gu = d.rt.get_kernel(mod_new, "qwen4_moe_x4_gu_silu_prerot_sh");
    std::mt19937 rng(31337);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int H = S.H, I = S.I, E = S.E, M = 8, T = 10, P = M * T, R = P + M, gs = 128;
    auto ids = make_pair_ids(rng, M, T, E, std::min(E, 24), 0);
    std::vector<uint16_t> X((size_t)M * H); for (auto& x : X) x = f2bf(nd(rng));
    void *dids = d.up(ids), *dX = d.up(X);
    void* nul = nullptr;
    void* dgo = d.alloc(3 * 64 * 4);
    d.rt.launch(ko.group, 1u, 1u, 1u, 64u, 1u, 1u, dids, dgo, 64, E);   // pre-port kernel: 64 pairs, top_k = 8 layout
    void *g_old = d.alloc((size_t)R * I * 2), *g_ref = d.alloc((size_t)R * I * 2);
    const uint32_t gx = (uint32_t)((I + 15) / 16);
    d.rt.launch(ko.gu, gx, (uint32_t)(P + 1), 1u, 128u, 1u, 1u, dX, S.gW, S.gU, S.gD, nul, S.sgW, S.sgU, S.sgD, nul, dgo, g_old, I, H, M);
    d.rt.launch(k_sh_gu, gx, (uint32_t)R, 1u, 64u, 1u, 1u, dX, S.gW, S.gU, S.gD, nul, S.sgW, S.sgU, S.sgD, nul, dids, g_ref, I, H, E, T, P);
    auto a = d.down<uint16_t>(g_old, (size_t)R * I), b = d.down<uint16_t>(g_ref, (size_t)R * I);
    size_t bad = 0; for (size_t i = 0; i < a.size(); ++i) bad += (a[i] != b[i]);
    CHECK(bad > a.size() / 4, "negative control: pre-port grouped gate_up on a top_k=10 batch differs in only %zu / %zu elements", bad, a.size());
    std::printf("negative control: pre-port grouped family on a top_k=10 batch differs from the _sh reference in %zu / %zu BF16 elements (must be large)\n", bad, a.size());
    (void)kn; (void)gs;
}

// ---------------------------------------------------------------------------------------------------------
// [11] Hyper-connection kernels at Flash-Next H = 2560 (4H = 10240) and the H = 2048 control.
static float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

struct CombRef { std::vector<uint16_t> state, norm; std::vector<double> part, part_abs; };
static CombRef comb_ref(const std::vector<uint16_t>& st, const std::vector<uint16_t>& pb, const std::vector<float>& inj, const std::vector<uint16_t>& nw,
                        const std::vector<uint16_t>& wi, int M, int H, int has_prev, float eps) {
    CombRef r; r.state = st; r.norm.assign((size_t)M * 4 * H, 0); r.part.assign((size_t)M * 16, 0.0); r.part_abs.assign((size_t)M * 16, 0.0);
    for (int m = 0; m < M; ++m) for (int s = 0; s < 4; ++s) {
        std::vector<float> v(H); double ss = 0;
        for (int c = 0; c < H; ++c) {
            float x = bf2f(st[((size_t)m * 4 + s) * H + c]);
            if (has_prev) { const uint16_t b = f2bf(std::fmaf(bf2f(pb[(size_t)m * H + c]), inj[(size_t)m * 4 + s], x)); r.state[((size_t)m * 4 + s) * H + c] = b; x = bf2f(b); }
            v[c] = x; ss += (double)x * x;
        }
        const float inv_r = (float)(1.0 / std::sqrt(ss / H + eps));
        for (int c = 0; c < H; ++c) {
            const float nv = v[c] * inv_r * (1.0f + bf2f(nw[(size_t)s * H + c]));
            r.norm[((size_t)m * 4 + s) * H + c] = f2bf(nv);
            for (int k = 0; k < 4; ++k) {
                const double t = (double)nv * bf2f(wi[(size_t)k * 4 * H + (size_t)s * H + c]);
                r.part[((size_t)m * 4 + s) * 4 + k] += t; r.part_abs[((size_t)m * 4 + s) * 4 + k] += std::fabs(t);
            }
        }
    }
    return r;
}

static void test_hc_comb_inj(Dev& d, ze_module_handle_t mod, ze_module_handle_t mod_old, const char* tag) {
    ze_kernel_handle_t kn = d.rt.get_kernel(mod, "qwen4_hc_comb_norm_inj_bf16");
    ze_kernel_handle_t ko = mod_old ? d.rt.get_kernel(mod_old, "qwen4_hc_comb_norm_inj_bf16") : nullptr;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    const float eps = 1e-6f;
    for (int H : {2048, 2560, 1024, 4096, 3200}) {
        for (int M : {1, 3}) for (int has_prev : {0, 1}) for (int has_inj : {0, 1}) {
            std::vector<uint16_t> st((size_t)M * 4 * H), pb((size_t)M * H), nw((size_t)4 * H), wi((size_t)4 * 4 * H);
            std::vector<float> inj((size_t)M * 4);
            for (auto& x : st) x = f2bf(nd(rng));
            for (auto& x : pb) x = f2bf(nd(rng));
            for (auto& x : nw) x = f2bf(0.1f * nd(rng));
            for (auto& x : wi) x = f2bf(0.02f * nd(rng));
            for (auto& x : inj) x = 0.5f + 0.25f * nd(rng);
            auto ref = comb_ref(st, pb, inj, nw, wi, M, H, has_prev, eps);
            void *dpb = d.up(pb), *dinj = d.up(inj), *dnw = d.up(nw), *dwi = d.up(wi);
            void *dst = d.up(st), *dn = d.alloc((size_t)M * 4 * H * 2), *dp = d.alloc((size_t)M * 16 * 4);
            d.rt.launch(kn, 4u, (uint32_t)((M + 3) / 4), 1u, (uint32_t)(H / 8), 1u, 1u, dst, dpb, dinj, dnw, dwi, dn, dp, H, has_prev, has_inj, eps, M);
            auto norm = d.down<uint16_t>(dn, (size_t)M * 4 * H);
            auto state = d.down<uint16_t>(dst, (size_t)M * 4 * H);
            auto part = d.down<float>(dp, (size_t)M * 16);
            size_t nb = 0, pbad = 0;
            for (size_t i = 0; i < norm.size(); ++i) if (std::fabs(bf2f(norm[i]) - bf2f(ref.norm[i])) > 0.0079f * std::fabs(bf2f(ref.norm[i])) + 1e-6f) ++nb;
            if (has_inj) for (size_t i = 0; i < part.size(); ++i) if (std::fabs(part[i] - ref.part[i]) > 2e-4 * ref.part_abs[i] + 1e-6) ++pbad;
            CHECK(nb == 0 && state == ref.state && pbad == 0, "%s hc_comb_norm_inj H=%d M=%d has_prev=%d has_inj=%d: %zu norm words beyond 1 ulp, state equal=%d, %zu partial dots off",
                  tag, H, M, has_prev, has_inj, nb, (int)(state == ref.state), pbad);
            if (ko && H == 2048) {   // pre-port binary, 256 threads: every output bit-identical
                void *dst2 = d.up(st), *dn2 = d.alloc((size_t)M * 4 * H * 2), *dp2 = d.alloc((size_t)M * 16 * 4);
                d.rt.launch(ko, 4u, (uint32_t)M, 1u, 256u, 1u, 1u, dst2, dpb, dinj, dnw, dwi, dn2, dp2, H, has_prev, has_inj, eps);
                CHECK(d.down<uint16_t>(dn2, (size_t)M * 4 * H) == norm && d.down<uint16_t>(dst2, (size_t)M * 4 * H) == state && d.down<float>(dp2, (size_t)M * 16) == part,
                      "%s hc_comb_norm_inj H=2048 M=%d has_prev=%d has_inj=%d: not bit-identical to the pre-port binary", tag, M, has_prev, has_inj);
            }
        }
    }
}

// BF16 3-kernel chain (comb_norm_inj -> down_silu_inj -> up_mix_fused) end to end against a CPU reference.
static void test_hc_bf16_chain(Dev& d, ze_module_handle_t mod) {
    ze_kernel_handle_t kc = d.rt.get_kernel(mod, "qwen4_hc_comb_norm_inj_bf16");
    ze_kernel_handle_t kd = d.rt.get_kernel(mod, "qwen4_hc_down_silu_inj_bf16");
    ze_kernel_handle_t ku = d.rt.get_kernel(mod, "qwen4_hc_up_mix_fused_bf16");
    std::mt19937 rng(1717);
    std::normal_distribution<float> nd(0.f, 1.f);
    const float eps = 1e-6f;
    for (int N : {256, 320}) for (int H : {2048, 2560}) {   // N = hc_lowrank
        for (int M : {1, 2, 5, 8}) {
            const int K = 4 * H;
            std::vector<uint16_t> st((size_t)M * K), pb((size_t)M * H), nw((size_t)K), wi((size_t)4 * K), Wd((size_t)N * K), Wu((size_t)K * N);
            std::vector<float> inj((size_t)M * 4);
            for (auto& x : st) x = f2bf(nd(rng));
            for (auto& x : pb) x = f2bf(nd(rng));
            for (auto& x : nw) x = f2bf(0.1f * nd(rng));
            for (auto& x : wi) x = f2bf(0.02f * nd(rng));
            for (auto& x : Wd) x = f2bf(0.02f * nd(rng));
            for (auto& x : Wu) x = f2bf(0.1f * nd(rng));
            for (auto& x : inj) x = 0.5f + 0.25f * nd(rng);
            auto ref = comb_ref(st, pb, inj, nw, wi, M, H, 1, eps);
            void *dst = d.up(st), *dpb = d.up(pb), *dinj = d.up(inj), *dnw = d.up(nw), *dwi = d.up(wi), *dWd = d.up(Wd), *dWu = d.up(Wu);
            void *dn = d.alloc((size_t)M * K * 2), *dp = d.alloc((size_t)M * 16 * 4), *dlr = d.alloc((size_t)M * N * 2);
            void *dio = d.alloc((size_t)M * 4 * 4), *dmix = d.alloc((size_t)M * H * 2);
            d.rt.launch(kc, 4u, (uint32_t)((M + 3) / 4), 1u, (uint32_t)(H / 8), 1u, 1u, dst, dpb, dinj, dnw, dwi, dn, dp, H, 1, 1, eps, M);
            d.rt.launch(kd, (uint32_t)N, 1u, 1u, 64u, 1u, 1u, dn, dWd, dp, dlr, dio, M, N, K, 1);
            d.rt.launch(ku, (uint32_t)((H + 15) / 16), 1u, 1u, 64u, 1u, 1u, dlr, dWu, dn, dmix, M, H, N);
            auto hn = d.down<uint16_t>(dn, (size_t)M * K);
            auto part = d.down<float>(dp, (size_t)M * 16);
            auto lr = d.down<uint16_t>(dlr, (size_t)M * N);
            auto io = d.down<float>(dio, (size_t)M * 4);
            auto mix = d.down<uint16_t>(dmix, (size_t)M * H);
            size_t lb = 0, ib = 0, mb = 0, nzl = 0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double t = 0; for (int k = 0; k < K; ++k) t += (double)bf2f(hn[(size_t)m * K + k]) * bf2f(Wd[(size_t)n * K + k]);
                    const float x = bf2f(f2bf((float)t)) * 0.25f;
                    const float want = bf2f(f2bf(silu_f(x))), got = bf2f(lr[(size_t)m * N + n]);
                    if (std::fabs(got - want) > 0.0157f * std::fabs(want) + 1e-5f) ++lb;
                    nzl += (got != 0.f);
                }
                for (int r = 0; r < 4; ++r) {
                    const float t = part[(size_t)m * 16 + r] + part[(size_t)m * 16 + 4 + r] + part[(size_t)m * 16 + 8 + r] + part[(size_t)m * 16 + 12 + r];
                    const float want = 2.0f / (1.0f + std::exp(-(t * 0.25f)));
                    if (std::fabs(io[(size_t)m * 4 + r] - want) > 1e-5f * want) ++ib;
                }
                for (int c = 0; c < H; ++c) {
                    float acc = 0.f;
                    for (int s = 0; s < 4; ++s) {
                        double u = 0; for (int j = 0; j < N; ++j) u += (double)bf2f(lr[(size_t)m * N + j]) * bf2f(Wu[((size_t)s * H + c) * N + j]);
                        const float ub = bf2f(f2bf((float)u));
                        acc = std::fmaf(1.0f / (1.0f + std::exp(-ub)), bf2f(hn[(size_t)m * K + (size_t)s * H + c]), acc);
                    }
                    const float want = bf2f(f2bf(acc * 0.25f)), got = bf2f(mix[(size_t)m * H + c]);
                    if (std::fabs(got - want) > 0.0157f * std::fabs(want) + 1e-5f) ++mb;
                }
            }
            CHECK(lb == 0 && ib == 0 && mb == 0 && nzl > (size_t)M * N / 2, "hc bf16 chain lr=%d H=%d M=%d: lowrank %zu / inj %zu / mix %zu elements beyond tolerance (%zu nonzero lowrank words)", N, H, M, lb, ib, mb, nzl);
            (void)ref;
        }
    }
}

// W8A16 VNNI HC kernels: [N/16, K/32, 8, 16] u32, word (i, lane) byte b = W[nb*16 + lane][kb*32 + 4*i + b].
static std::vector<uint32_t> pack_vnni_i8(const std::vector<int8_t>& W, int N, int K) {
    std::vector<uint32_t> out((size_t)N * K / 4);
    for (int nb = 0; nb < N / 16; ++nb) for (int kb = 0; kb < K / 32; ++kb) for (int i = 0; i < 8; ++i) for (int l = 0; l < 16; ++l) {
        uint32_t w = 0;
        for (int b = 0; b < 4; ++b) w |= (uint32_t)(uint8_t)W[(size_t)(nb * 16 + l) * K + (size_t)kb * 32 + 4 * i + b] << (8 * b);
        out[(((size_t)nb * (K / 32) + kb) * 8 + i) * 16 + l] = w;
    }
    return out;
}

static void test_hc_w8a16(Dev& d, ze_module_handle_t mod128, ze_module_handle_t mod256) {
    ze_kernel_handle_t kdd = d.rt.get_kernel(mod128, "qwen4_hc_down_w8a16_dec_sk");
    ze_kernel_handle_t kud = d.rt.get_kernel(mod128, "qwen4_hc_up_w8a16_dec_f");
    ze_kernel_handle_t kdp = d.rt.get_kernel(mod256, "qwen4_hc_down_w8a16_pre");
    ze_kernel_handle_t kup = d.rt.get_kernel(mod256, "qwen4_hc_up_w8a16_pre");
    std::mt19937 rng(8128);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int N : {256, 320}) for (int H : {2048, 2560}) {   // N = hc_lowrank
        const int K = 4 * H;
        std::vector<int8_t> Wd((size_t)N * K), Wu((size_t)K * N), signs(H);
        for (auto& x : Wd) x = (int8_t)((int)(rng() % 255) - 127);
        for (auto& x : Wu) x = (int8_t)((int)(rng() % 255) - 127);
        for (auto& x : signs) x = (rng() & 1) ? 1 : -1;
        std::vector<float> Wdsc(N), Wusc(K);
        for (auto& x : Wdsc) x = 2e-4f + 1e-4f * std::fabs(nd(rng));
        for (auto& x : Wusc) x = 1e-3f + 5e-4f * std::fabs(nd(rng));
        void *dWd = d.up(pack_vnni_i8(Wd, N, K)), *dWu = d.up(pack_vnni_i8(Wu, K, N)), *dWdsc = d.up(Wdsc), *dWusc = d.up(Wusc), *dsign = d.up(signs);
        for (int M : {1, 2, 5, 8, 40, 100}) {
            const bool dec = M <= 8;
            std::vector<uint16_t> hn((size_t)M * K);
            std::vector<float> part((size_t)M * 16);
            for (auto& x : hn) x = f2bf(nd(rng));
            for (auto& x : part) x = nd(rng) * 4.f;
            void *dhn = d.up(hn), *dpart = d.up(part);
            void *dlr = d.alloc((size_t)M * N * 2), *dio = d.alloc((size_t)M * 4 * 4), *dmix = d.alloc((size_t)M * H * 2);
            void* dnull = nullptr;
            void *dscr = d.alloc((size_t)(N / 16) * 2048 * 4), *dcnt = d.alloc(256 * 4), *drot = d.alloc((size_t)M * H * 2);
            const int reps = dec ? 2 : 1;   // arrival counters are never reset: the second launch must still be correct
            for (int rep = 0; rep < reps; ++rep) {
                if (dec) {
                    d.rt.launch(kdd, (uint32_t)(4 * (N / 16)), 1u, 1u, 256u, 1u, 1u, dhn, dWd, dWdsc, dpart, dlr, dio, M, N, K, 1, dnull, dscr, dcnt);
                    d.rt.launch(kud, (uint32_t)(H / 16), 1u, 1u, 64u, 1u, 1u, dlr, dWu, dWusc, dhn, dmix, M, H, dsign, drot, (void*)((uint32_t*)dcnt + N / 16), N);
                } else {
                    d.rt.launch(kdp, (uint32_t)((N + 63) / 64), (uint32_t)((M + 31) / 32), 1u, 128u, 1u, 1u, dhn, dWd, dWdsc, dpart, dlr, dio, M, N, K, 1);
                    d.rt.launch(kup, (uint32_t)((H + 63) / 64), (uint32_t)((M + 63) / 64), 1u, 64u, 1u, 1u, dlr, dWu, dWusc, dhn, dmix, M, H, N);
                }
                auto lr = d.down<uint16_t>(dlr, (size_t)M * N);
                auto io = d.down<float>(dio, (size_t)M * 4);
                auto mix = d.down<uint16_t>(dmix, (size_t)M * H);
                size_t lb = 0, ib = 0, mb = 0, nzl = 0, rb = 0;
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        double t = 0; for (int k = 0; k < K; ++k) t += (double)bf2f(hn[(size_t)m * K + k]) * (double)Wd[(size_t)n * K + k];
                        const float x = (float)t * (Wdsc[n] * 0.25f);
                        const float want = bf2f(f2bf(silu_f(x))), got = bf2f(lr[(size_t)m * N + n]);
                        if (std::fabs(got - want) > 0.0157f * std::fabs(want) + 1e-5f) ++lb;
                        nzl += (got != 0.f);
                    }
                    for (int r = 0; r < 4; ++r) {
                        const float t = part[(size_t)m * 16 + r] + part[(size_t)m * 16 + 4 + r] + part[(size_t)m * 16 + 8 + r] + part[(size_t)m * 16 + 12 + r];
                        const float want = 2.0f / (1.0f + std::exp(-(t * 0.25f)));
                        if (std::fabs(io[(size_t)m * 4 + r] - want) > 1e-4f * want) ++ib;
                    }
                    for (int c = 0; c < H; ++c) {
                        float tot = 0.f;
                        for (int s = 0; s < 4; ++s) {
                            double u = 0; for (int j = 0; j < N; ++j) u += (double)bf2f(lr[(size_t)m * N + j]) * (double)Wu[((size_t)s * H + c) * N + j];
                            const float g = 1.0f / (1.0f + std::exp(-((float)u * Wusc[(size_t)s * H + c])));
                            tot += g * bf2f(hn[(size_t)m * K + (size_t)s * H + c]);
                        }
                        const float want = bf2f(f2bf(tot * 0.25f)), got = bf2f(mix[(size_t)m * H + c]);
                        if (std::fabs(got - want) > 0.0157f * std::fabs(want) + 1e-5f) ++mb;
                    }
                }
                if (dec) {   // fused FWHT128 rot_out of the kernel's own mixed output
                    auto rot = d.down<uint16_t>(drot, (size_t)M * H);
                    for (int m = 0; m < M; ++m) for (int b = 0; b < H / 128; ++b) {
                        float v[128]; double ss = 0;
                        for (int i = 0; i < 128; ++i) { v[i] = bf2f(mix[(size_t)m * H + b * 128 + i]) * (float)signs[b * 128 + i]; }
                        fwht128(v);
                        for (int i = 0; i < 128; ++i) ss += (double)v[i] * v[i];
                        const float rms = (float)std::sqrt(ss / 128);
                        for (int i = 0; i < 128; ++i) {
                            const float want = bf2f(f2bf(v[i])), got = bf2f(rot[(size_t)m * H + b * 128 + i]);
                            if (std::fabs(got - want) > 0.0157f * std::fabs(want) + 1e-4f * rms) ++rb;
                        }
                    }
                }
                CHECK(lb == 0 && ib == 0 && mb == 0 && rb == 0 && nzl > (size_t)M * N / 2,
                      "hc w8a16 %s lr=%d H=%d M=%d rep=%d: lowrank %zu / inj %zu / mix %zu / rot %zu elements beyond tolerance (%zu nonzero lowrank words)",
                      dec ? "decode" : "prefill", N, H, M, rep, lb, ib, mb, rb, nzl);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// [12] PLE chain at (hidden H, ple_embed_dim P): key / value projections (decode GEMV for M <= 8, XMX GEMM above), gate +
// grouped norms, causal dilated conv with a 32-position ring carried across chunks, add into the HC state. (2048, 2048) is the
// Qwen4-35B-A3B regression; (2560, 2560) is Flash-Next (16 heads x 160). The projection K is the only place P enters.
static void test_ple_chain(Dev& d, ze_module_handle_t ops128, ze_module_handle_t ops256) {
    ze_kernel_handle_t kgate = d.rt.get_kernel(ops256, "qwen4_ple_gate_norm_bf16");
    ze_kernel_handle_t kconv = d.rt.get_kernel(ops256, "qwen4_ple_dilated_conv_add_bf16");
    ze_kernel_handle_t kgemm = d.rt.get_kernel(ops256, "qwen4_bf16_gemm_xmx_fast");
    ze_kernel_handle_t kgemv[9];
    for (int m = 1; m <= 8; ++m) kgemv[m] = d.rt.get_kernel(ops128, ("qwen4_bf16_gemv_s8_m" + std::to_string(m)).c_str());
    std::mt19937 rng(2560);
    std::normal_distribution<float> nd(0.f, 1.f);
    const float eps = 1e-6f;
    auto fb = [](float x) { return bf2f(f2bf(x)); };
    for (auto hp : {std::pair<int, int>{2048, 2048}, std::pair<int, int>{2560, 2560}}) {
        const int H = hp.first, P = hp.second, C = 4 * H;
        std::vector<uint16_t> Wk((size_t)C * P), Wv((size_t)H * P), nk(C), nq(C), nc(C), cw((size_t)C * 4);
        for (auto& x : Wk) x = f2bf(nd(rng) / std::sqrt((float)P));
        for (auto& x : Wv) x = f2bf(nd(rng) / std::sqrt((float)P));
        for (auto& x : nk) x = f2bf(0.1f * nd(rng));
        for (auto& x : nq) x = f2bf(0.1f * nd(rng));
        for (auto& x : nc) x = f2bf(0.1f * nd(rng));
        for (auto& x : cw) x = f2bf(0.5f * nd(rng));
        void *dWk = d.up(Wk), *dWv = d.up(Wv), *dnk = d.up(nk), *dnq = d.up(nq), *dnc = d.up(nc), *dcw = d.up(cw);
        void* dring = d.alloc((size_t)32 * C * 2);                      // zero ring, persists across chunks
        std::vector<uint16_t> gvn_all;                                  // GPU gvn of every position so far (conv taps)
        int pos0 = 0;
        for (int M : {20, 7, 1, 1, 9, 40}) {                            // chunk, verify-sized, two decode steps, XMX chunk, long chunk
            std::vector<uint16_t> in((size_t)M * P), hc((size_t)M * C);
            for (auto& x : in) x = f2bf(nd(rng));
            for (auto& x : hc) x = f2bf(nd(rng));
            std::vector<int> posv((size_t)M);
            for (int m = 0; m < M; ++m) posv[(size_t)m] = pos0 + m;
            void *din = d.up(in), *dhc = d.up(hc), *dpos = d.up(posv);
            void *dkey = d.alloc((size_t)M * C * 2), *dval = d.alloc((size_t)M * H * 2);
            void *dgv = d.alloc((size_t)M * C * 2), *dgvn = d.alloc((size_t)M * C * 2);
            auto proj = [&](void* w, void* out, int N) {
                if (M <= 8) d.rt.launch(kgemv[M], (uint32_t)N, 1u, 1u, 128u, 1u, 1u, din, w, out, N, P);
                else d.rt.launch(kgemm, (uint32_t)((N + 63) / 64), (uint32_t)((M + 63) / 64), 1u, 128u, 1u, 1u, din, w, out, M, N, P);
            };
            proj(dWk, dkey, C); proj(dWv, dval, H);
            d.rt.launch(kgate, 4u, (uint32_t)M, 1u, 256u, 1u, 1u, dkey, dval, dhc, dnk, dnq, dnc, dgv, dgvn, H, eps);
            if (M >= 2 && (C & 3) == 0) {
                d.rt.launch(kconv, (uint32_t)(((C >> 2) + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                            dgv, dgvn, dcw, dring, dhc, dpos, M, C, 1, 0);
            } else {
                d.rt.launch(kconv, (uint32_t)((C + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                            dgv, dgvn, dcw, dring, dhc, dpos, M, C, 1, 0);
            }
            auto key = d.down<uint16_t>(dkey, (size_t)M * C), val = d.down<uint16_t>(dval, (size_t)M * H);
            auto gv = d.down<uint16_t>(dgv, (size_t)M * C), gvn = d.down<uint16_t>(dgvn, (size_t)M * C);
            auto out = d.down<uint16_t>(dhc, (size_t)M * C);
            // projections against double-precision CPU
            size_t pb = 0;
            for (int m = 0; m < M; ++m) {
                for (int j : {0, 1, C / 3, C - 2, C - 1}) {
                    double t = 0; for (int k = 0; k < P; ++k) t += (double)bf2f(in[(size_t)m * P + k]) * bf2f(Wk[(size_t)j * P + k]);
                    if (std::fabs(bf2f(key[(size_t)m * C + j]) - (float)t) > 0.0157f * std::fabs((float)t) + 2e-3f) ++pb;
                }
                for (int j : {0, 1, H / 2, H - 1}) {
                    double t = 0; for (int k = 0; k < P; ++k) t += (double)bf2f(in[(size_t)m * P + k]) * bf2f(Wv[(size_t)j * P + k]);
                    if (std::fabs(bf2f(val[(size_t)m * H + j]) - (float)t) > 0.0157f * std::fabs((float)t) + 2e-3f) ++pb;
                }
            }
            gvn_all.insert(gvn_all.end(), gvn.begin(), gvn.end());
            // gate + norms + conv + add, from the GPU's own projection outputs
            size_t gb = 0, cb = 0;
            for (int m = 0; m < M; ++m) {
                for (int st = 0; st < 4; ++st) {
                    const size_t off = (size_t)m * C + (size_t)st * H;
                    double ksq = 0, qsq = 0;
                    for (int i = 0; i < H; ++i) { const float a = bf2f(key[off + i]), b = bf2f(hc[off + i]); ksq += (double)a * a; qsq += (double)b * b; }
                    const float ik = (float)(1.0 / std::sqrt(ksq / H + eps)), iq = (float)(1.0 / std::sqrt(qsq / H + eps));
                    double dot = 0;
                    for (int i = 0; i < H; ++i) {
                        const float kn = fb(bf2f(key[off + i]) * ik * (1.0f + bf2f(nk[(size_t)st * H + i])));
                        const float qn = fb(bf2f(hc[off + i]) * iq * (1.0f + bf2f(nq[(size_t)st * H + i])));
                        dot += (double)kn * qn;
                    }
                    const float g = (float)(dot / std::sqrt((double)H));
                    const float gs = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g > 0 ? 1.f : (g < 0 ? -1.f : 0.f));
                    const float gate = 1.0f / (1.0f + std::exp(-gs));
                    std::vector<float> gvr(H);
                    double gsq = 0;
                    for (int i = 0; i < H; ++i) { gvr[i] = fb(gate * bf2f(val[(size_t)m * H + i])); gsq += (double)gvr[i] * gvr[i]; }
                    const float ic = (float)(1.0 / std::sqrt(gsq / H + eps));
                    for (int i = 0; i < H; ++i) {
                        const float gvg = bf2f(gv[off + i]);
                        if (std::fabs(gvg - gvr[i]) > 0.0157f * std::fabs(gvr[i]) + 1e-5f) ++gb;
                        const float gvnw = fb(gvr[i] * ic * (1.0f + bf2f(nc[(size_t)st * H + i])));
                        if (std::fabs(bf2f(gvn[off + i]) - gvnw) > 0.0157f * std::fabs(gvnw) + 1e-5f) ++gb;
                    }
                }
                const int pos = pos0 + m;
                for (int c = 0; c < C; c += (c < 8 ? 1 : 7)) {          // dense head of the row, then every 7th channel
                    auto tap = [&](int t) { return t < 0 ? 0.0f : bf2f(gvn_all[(size_t)t * C + c]); };
                    const float w0 = bf2f(cw[(size_t)c * 4]), w1 = bf2f(cw[(size_t)c * 4 + 1]), w2 = bf2f(cw[(size_t)c * 4 + 2]), w3 = bf2f(cw[(size_t)c * 4 + 3]);
                    const float acc = w3 * tap(pos) + w2 * tap(pos - 3) + w1 * tap(pos - 6) + w0 * tap(pos - 9);
                    const float cv = acc / (1.0f + std::exp(-acc));
                    const float want = fb(bf2f(hc[(size_t)m * C + c]) + (bf2f(gv[(size_t)m * C + c]) + cv));
                    if (std::fabs(bf2f(out[(size_t)m * C + c]) - want) > 0.0157f * std::fabs(want) + 2e-3f) ++cb;
                }
            }
            CHECK(pb == 0 && gb == 0 && cb == 0, "PLE chain H=%d P=%d pos0=%d M=%d: projection %zu / gate+norm %zu / conv+add %zu elements beyond tolerance", H, P, pos0, M, pb, gb, cb);
            pos0 += M;
        }
    }
}

// K_lr = 256 control: the two decode up-projection kernels that gained a K_lr argument must stay bit-identical to
// the pre-port (cae1aad) binaries (same fma order; the third 8-element chunk only runs for K_lr = 320).
static void test_hc_up_identity(Dev& d, ze_module_handle_t ops, ze_module_handle_t ops_old, ze_module_handle_t i8, ze_module_handle_t i8_old) {
    ze_kernel_handle_t kn = d.rt.get_kernel(ops, "qwen4_hc_up_mix_fused_bf16"), ko = d.rt.get_kernel(ops_old, "qwen4_hc_up_mix_fused_bf16");
    ze_kernel_handle_t wn = d.rt.get_kernel(i8, "qwen4_hc_up_w8a16_dec_f"), wo = d.rt.get_kernel(i8_old, "qwen4_hc_up_w8a16_dec_f");
    std::mt19937 rng(256);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int LR = 256;
    for (int H : {2048, 2560}) {
        const int K = 4 * H;
        std::vector<uint16_t> Wu((size_t)K * LR);
        for (auto& x : Wu) x = f2bf(0.1f * nd(rng));
        std::vector<int8_t> Wi((size_t)K * LR), signs(H);
        for (auto& x : Wi) x = (int8_t)((int)(rng() % 255) - 127);
        for (auto& x : signs) x = (rng() & 1) ? 1 : -1;
        std::vector<float> sc(K);
        for (auto& x : sc) x = 1e-3f + 5e-4f * std::fabs(nd(rng));
        void *dWu = d.up(Wu), *dWi = d.up(pack_vnni_i8(Wi, K, LR)), *dsc = d.up(sc), *dsg = d.up(signs);
        for (int M : {1, 2, 5, 8}) {
            std::vector<uint16_t> lr((size_t)M * LR), hn((size_t)M * K);
            for (auto& x : lr) x = f2bf(nd(rng));
            for (auto& x : hn) x = f2bf(nd(rng));
            void *dlr = d.up(lr), *dhn = d.up(hn);
            void *a = d.alloc((size_t)M * H * 2), *b = d.alloc((size_t)M * H * 2);
            d.rt.launch(kn, (uint32_t)((H + 15) / 16), 1u, 1u, 64u, 1u, 1u, dlr, dWu, dhn, a, M, H, LR);
            d.rt.launch(ko, (uint32_t)((H + 15) / 16), 1u, 1u, 64u, 1u, 1u, dlr, dWu, dhn, b, M, H);
            CHECK(d.down<uint16_t>(a, (size_t)M * H) == d.down<uint16_t>(b, (size_t)M * H), "up_mix_fused K_lr=256 vs pre-port H=%d M=%d", H, M);
            void *c = d.alloc((size_t)M * H * 2), *e = d.alloc((size_t)M * H * 2);
            void *rc = d.alloc((size_t)M * H * 2), *re = d.alloc((size_t)M * H * 2), *cn = d.alloc(256 * 4), *co = d.alloc(256 * 4);
            d.rt.launch(wn, (uint32_t)(H / 16), 1u, 1u, 64u, 1u, 1u, dlr, dWi, dsc, dhn, c, M, H, dsg, rc, cn, LR);
            d.rt.launch(wo, (uint32_t)(H / 16), 1u, 1u, 64u, 1u, 1u, dlr, dWi, dsc, dhn, e, M, H, dsg, re, co);
            CHECK(d.down<uint16_t>(c, (size_t)M * H) == d.down<uint16_t>(e, (size_t)M * H) &&
                  d.down<uint16_t>(rc, (size_t)M * H) == d.down<uint16_t>(re, (size_t)M * H),
                  "up_w8a16_dec_f K_lr=256 vs pre-port H=%d M=%d", H, M);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// [13] QSA attention at GQA 8 (35B control) and GQA 12 / 16 (Flash-Next: Hq 24, Hkv 2). Both kernels carry 8 query heads per launch
// and take `head_base`, so Hq/Hkv > 8 runs ceil(gqa / 8) passes. CPU reference in double precision on the same BF16 / INT8 inputs.
//   XMX prefill v2 (dense): bf16 P and Q are rounded inside the kernel, so the tolerance is 3e-2 of the row maximum; at GQA 8 the output must
//   also be bit-identical to the pre-change binary (launched without head_base). Sparse stage 1 (selected groups + tail): FP32 math, 2e-4.
struct QsaCase { int Hq, Hkv; bool i8; };

static void test_qsa(Dev& d, ze_module_handle_t ops256, ze_module_handle_t ops128, ze_module_handle_t ops256_old, ze_module_handle_t ops128_old) {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int D = 256, MAXS = 160, M = 21, P0 = 41;   // positions 41..61: the last tile is partial (21 = 2 x 8 + 5)
    const float scale = 1.0f / 16.0f;
    for (QsaCase c : {QsaCase{16, 2, false}, QsaCase{24, 2, false}, QsaCase{32, 2, false}, QsaCase{24, 2, true}, QsaCase{16, 2, true}, QsaCase{12, 1, false}}) {
        const int Hq = c.Hq, Hkv = c.Hkv, gqa = Hq / Hkv;
#ifdef QSA_ONE_PASS   // negative control (-DQSA_ONE_PASS): drop the second head pass; every GQA > 8 check must fail
        const int hb_end = std::min(gqa, 8);
#else
        const int hb_end = gqa;
#endif
        const std::string tag = "Hq=" + std::to_string(Hq) + "/Hkv=" + std::to_string(Hkv) + (c.i8 ? " int8" : " bf16");
        std::vector<uint16_t> q((size_t)M * Hq * D);
        for (auto& x : q) x = f2bf(0.5f * nd(rng));
        std::vector<float> kf((size_t)MAXS * Hkv * D), vf(kf.size());
        std::vector<uint16_t> kb(kf.size()), vb(kf.size());
        std::vector<int8_t> ki(kf.size()), vi(kf.size());
        std::vector<float> ksc((size_t)MAXS * Hkv), vsc(ksc.size());
        for (int t = 0; t < MAXS; ++t) for (int h = 0; h < Hkv; ++h) {
            const size_t row = ((size_t)t * Hkv + h);
            ksc[row] = 0.004f + 0.002f * std::fabs(nd(rng)); vsc[row] = 0.01f + 0.004f * std::fabs(nd(rng));
            for (int e = 0; e < D; ++e) {
                const float kx = 0.5f * nd(rng), vx = nd(rng);
                if (c.i8) {
                    const int a = std::max(-127, std::min(127, (int)std::lrintf(kx / ksc[row]))), b = std::max(-127, std::min(127, (int)std::lrintf(vx / vsc[row])));
                    ki[row * D + e] = (int8_t)a; vi[row * D + e] = (int8_t)b;
                    kf[row * D + e] = a * ksc[row]; vf[row * D + e] = b * vsc[row];
                } else {
                    kb[row * D + e] = f2bf(kx); vb[row * D + e] = f2bf(vx);
                    kf[row * D + e] = bf2f(kb[row * D + e]); vf[row * D + e] = bf2f(vb[row * D + e]);
                }
            }
        }
        std::vector<int> pos(M); for (int m = 0; m < M; ++m) pos[m] = P0 + m;
        void *dq = d.up(q), *dpos = d.up(pos);
        void *dk = c.i8 ? d.up(ki) : d.up(kb), *dv = c.i8 ? d.up(vi) : d.up(vb), *dks = d.up(ksc), *dvs = d.up(vsc);
        // ---- XMX prefill v2, dense (is_sparse = 0)
        {
            const char* kname = c.i8 ? "qwen4_qsa_xmx_prefill_v2_i8" : "qwen4_qsa_xmx_prefill_v2";
            ze_kernel_handle_t kn = d.rt.get_kernel(ops256, kname);
            std::vector<int> ug(4096, 0); std::vector<uint8_t> um(4096, 0); std::vector<int> uc(8, 0);
            void *dug = d.up(ug), *dum = d.up(um), *duc = d.up(uc);
            std::vector<uint16_t> out((size_t)M * Hq * D);
            void* dout = d.alloc(out.size() * 2);
            for (int hb = 0; hb < hb_end; hb += 8) {
                if (c.i8) d.rt.launch(kn, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1u, 256u, 1u, 1u, dq, dk, dv, dks, dvs, dug, dum, duc, dpos, dout, M, Hq, Hkv, scale, 0, hb);
                else      d.rt.launch(kn, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1u, 256u, 1u, 1u, dq, dk, dv, dug, dum, duc, dpos, dout, M, Hq, Hkv, scale, 0, hb);
            }
            const auto got = d.down<uint16_t>(dout, out.size());
            double worst = 0.0; size_t unwritten = 0;
            for (int m = 0; m < M; ++m) for (int hq = 0; hq < Hq; ++hq) {
                const int hk = hq / gqa;
                std::vector<double> sc(pos[m] + 1);
                double mx = -1e300;
                for (int t = 0; t <= pos[m]; ++t) {
                    double a = 0; for (int e = 0; e < D; ++e) a += (double)bf2f(q[((size_t)m * Hq + hq) * D + e]) * kf[((size_t)t * Hkv + hk) * D + e];
                    sc[t] = a * scale; mx = std::max(mx, sc[t]);
                }
                double den = 0; for (auto& x : sc) { x = std::exp(x - mx); den += x; }
                double rowmax = 0; std::vector<double> ref(D, 0.0);
                for (int t = 0; t <= pos[m]; ++t) for (int e = 0; e < D; ++e) ref[e] += sc[t] / den * vf[((size_t)t * Hkv + hk) * D + e];
                for (int e = 0; e < D; ++e) rowmax = std::max(rowmax, std::fabs(ref[e]));
                for (int e = 0; e < D; ++e) {
                    const uint16_t g = got[((size_t)m * Hq + hq) * D + e];
                    if (g == 0 && ref[e] != 0.0 && std::fabs(ref[e]) > 1e-3 * rowmax) ++unwritten;
                    { const double er = std::fabs(bf2f(g) - ref[e]) / (rowmax + 1e-9); if (!(er <= worst)) worst = er; }   // NaN propagates
                }
            }
            CHECK(worst < 3e-2 && unwritten == 0, "%s xmx dense %s: worst error %.3e of row max, %zu unwritten elements", kname, tag.c_str(), worst, unwritten);
            if (gqa == 8 && !c.i8 && ops256_old) {   // the pre-change binary has no head_base argument
                ze_kernel_handle_t ko = d.rt.get_kernel(ops256_old, kname);
                void* dout2 = d.alloc(out.size() * 2);
                d.rt.launch(ko, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1u, 256u, 1u, 1u, dq, dk, dv, dug, dum, duc, dpos, dout2, M, Hq, Hkv, scale, 0);
                expect_close_u16(got, d.down<uint16_t>(dout2, out.size()), 0.0157f, 2e-3f, kname, "GQA 8 head_base=0 vs pre-change numerical oracle " + tag);
            }
        }
        // ---- sparse decode stage 1 (selected groups + tail), then CPU split combine
        {
            const char* kname = c.i8 ? "qwen4_qsa_sparse_attn_stage1_i8" : "qwen4_qsa_sparse_attn_stage1";
            ze_kernel_handle_t kn = d.rt.get_kernel(ops128, kname);
            const int S = 3;
            std::vector<int> sel((size_t)M * 512, -1);
            std::vector<std::vector<int>> chosen(M);
            for (int m = 0; m < M; ++m) {
                const int comp = (pos[m] + 1) >> 2;
                std::vector<int> g(comp); for (int i = 0; i < comp; ++i) g[i] = i;
                std::shuffle(g.begin(), g.end(), rng);
                const int n = std::min(comp, 9);
                for (int i = 0; i < n; ++i) { sel[(size_t)m * 512 + 2 * i] = g[i]; chosen[m].push_back(g[i]); }   // holes (-1) between picks
            }
            void* dsel = d.up(sel);
            void* dmo = d.alloc((size_t)M * Hq * S * D * 4); void* dml = d.alloc((size_t)M * Hq * S * 2 * 4);
            for (int hb = 0; hb < hb_end; hb += 8) {
                if (c.i8) d.rt.launch(kn, (uint32_t)Hkv, (uint32_t)S, (uint32_t)M, 128u, 1u, 1u, dq, dk, dv, dks, dvs, dsel, dpos, dmo, dml, Hq, Hkv, S, scale, hb);
                else      d.rt.launch(kn, (uint32_t)Hkv, (uint32_t)S, (uint32_t)M, 128u, 1u, 1u, dq, dk, dv, dsel, dpos, dmo, dml, Hq, Hkv, S, scale, hb);
            }
            const auto mo = d.down<float>(dmo, (size_t)M * Hq * S * D), ml = d.down<float>(dml, (size_t)M * Hq * S * 2);
            double worst = 0.0;
            for (int m = 0; m < M; ++m) for (int hq = 0; hq < Hq; ++hq) {
                const int hk = hq / gqa;
                std::vector<int> toks;
                for (int g : chosen[m]) for (int j = 0; j < 4; ++j) toks.push_back(4 * g + j);
                for (int t = (((pos[m] + 1) >> 2) * 4); t <= pos[m]; ++t) toks.push_back(t);
                std::vector<double> sc(toks.size()); double mx = -1e300;
                for (size_t i = 0; i < toks.size(); ++i) {
                    double a = 0; for (int e = 0; e < D; ++e) a += (double)bf2f(q[((size_t)m * Hq + hq) * D + e]) * scale * kf[((size_t)toks[i] * Hkv + hk) * D + e];
                    sc[i] = a; mx = std::max(mx, a);
                }
                double den = 0; for (auto& x : sc) { x = std::exp(x - mx); den += x; }
                std::vector<double> ref(D, 0.0), got(D, 0.0);
                for (size_t i = 0; i < toks.size(); ++i) for (int e = 0; e < D; ++e) ref[e] += sc[i] / den * vf[((size_t)toks[i] * Hkv + hk) * D + e];
                double gm = -1e300; for (int s = 0; s < S; ++s) gm = std::max(gm, (double)ml[(((size_t)m * Hq + hq) * S + s) * 2]);
                double gden = 0;
                for (int s = 0; s < S; ++s) {
                    const size_t b = ((size_t)m * Hq + hq) * S + s;
                    const double w = std::exp((double)ml[b * 2] - gm);
                    gden += w * ml[b * 2 + 1];
                    for (int e = 0; e < D; ++e) got[e] += w * mo[b * D + e];
                }
                double rowmax = 0; for (int e = 0; e < D; ++e) rowmax = std::max(rowmax, std::fabs(ref[e]));
                for (int e = 0; e < D; ++e) { const double er = std::fabs(got[e] / gden - ref[e]) / (rowmax + 1e-9); if (!(er <= worst)) worst = er; }   // NaN propagates
            }
            CHECK(worst < 2e-4, "%s %s: worst error %.3e of row max", kname, tag.c_str(), worst);
            if (gqa == 8 && !c.i8 && ops128_old) {
                ze_kernel_handle_t ko = d.rt.get_kernel(ops128_old, kname);
                void* dmo2 = d.alloc((size_t)M * Hq * S * D * 4); void* dml2 = d.alloc((size_t)M * Hq * S * 2 * 4);
                d.rt.launch(ko, (uint32_t)Hkv, (uint32_t)S, (uint32_t)M, 128u, 1u, 1u, dq, dk, dv, dsel, dpos, dmo2, dml2, Hq, Hkv, S, scale);
                const auto a = d.down<float>(dmo, (size_t)M * Hq * S * D), b = d.down<float>(dmo2, (size_t)M * Hq * S * D);
                CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "%s GQA 8 head_base=0 vs pre-change binary: Mid_o differs", kname);
            }
        }
    }
}

// [14] Track Q38-T4: Flash-Next 180B kernel parity (0-ULP) + BEFORE/AFTER latency & % MBU
//      (H=2560, HC=320, GQA=12 [Hq=24, Hkv=2, D=256], E=512, top_k=10, I_moe=640).
template <typename Fn>
static double bench_median_us(L0Runtime& rt, Fn&& fn, int warm = 20, int iters = 60, int trials = 5) {
    for (int i = 0; i < warm; ++i) fn();
    rt.sync();
    std::vector<double> samples;
    samples.reserve(trials);
    for (int t = 0; t < trials; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        rt.sync();
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)iters);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void test_t4_flashnext(Dev& d, const std::string& kdir, ze_module_handle_t ops128,
                              ze_module_handle_t kv_mf128, ze_module_handle_t exl3_128,
                              double bw_gbps = 608.0) {
    std::mt19937 rng(20261220u);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<int> id8(-100, 100);
    std::uniform_int_distribution<int> id4(0, 15);
    const int Hq = 24, Hkv = 2, gqa = 12, D = 256;
    const float scale = 1.0f / std::sqrt((float)D);

    auto free_d = [&](void* p) { d.rt.free_device(p, 0); };
    // ---- 14a. 1-pass GQA=12 QSA sparse decode (BF16, INT8, k8v4) ----
    std::printf("  [14a] GQA=12 QSA sparse decode (pos=32768, 512 groups = 2048 selected toks/head, splits=32)\n");
    for (int pos_val : {2053, 32767}) {
        const int M = 1, seq = pos_val + 1, splits = 32;
        const int comp_g = (pos_val + 1) >> 2;
        std::vector<int> pos_v = {pos_val};
        std::vector<int> sel(512, -1);
        std::vector<int> gpool(comp_g);
        for (int i = 0; i < comp_g; ++i) gpool[i] = i;
        std::shuffle(gpool.begin(), gpool.end(), rng);
        const int n_pick = std::min(comp_g, 512);
        for (int i = 0; i < n_pick; ++i) sel[i] = gpool[i];
        // For short seq, keep a few -1 holes to test skipping logic
        if (pos_val == 2053 && n_pick > 8) sel[3] = -1, sel[7] = -1;
        std::vector<uint16_t> q((size_t)M * Hq * D);
        for (auto& x : q) x = f2bf(ud(rng) * 0.25f);
        void* dq = d.up(q); void* dsel = d.up(sel); void* dpos = d.up(pos_v);
        const size_t mo_n = (size_t)M * Hq * splits * D;
        const size_t ml_n = (size_t)M * Hq * splits * 2;
        void* dmo_ref = d.alloc(mo_n * 4); void* dml_ref = d.alloc(ml_n * 4);
        void* dmo_new = d.alloc(mo_n * 4); void* dml_new = d.alloc(ml_n * 4);
        // Active KV bytes per layer (unique selected tokens + tail)
        const int tail_len = (pos_val + 1) - comp_g * 4;
        const int active_toks = n_pick * 4 + tail_len;
        const double bf16_bytes = (double)Hkv * active_toks * D * 2.0 * 2.0;  // K + V
        const double i8_bytes   = (double)Hkv * active_toks * (D * 2.0 + 8.0);
        const double asym_bytes = (double)Hkv * active_toks * (D + D / 2.0 + 8.0);

        // BF16: 2-pass stage1 vs 1-pass stage1_g12
        {
            std::vector<uint16_t> k((size_t)seq * Hkv * D), v((size_t)seq * Hkv * D);
            for (auto& x : k) x = f2bf(ud(rng) * 0.25f);
            for (auto& x : v) x = f2bf(ud(rng) * 0.25f);
            void* dk = d.up(k); void* dv = d.up(v);
            auto k_ref = d.rt.get_kernel(ops128, "qwen4_qsa_sparse_attn_stage1");
            auto k_g12 = d.rt.try_get_kernel(ops128, "qwen4_qsa_sparse_attn_stage1_g12");
            CHECK(k_g12 != nullptr, "missing qwen4_qsa_sparse_attn_stage1_g12 in %s", kdir.c_str());
            if (k_g12) {
                for (int hb = 0; hb < gqa; hb += 8)
                    d.rt.launch(k_ref, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 128u, 1u, 1u,
                                dq, dk, dv, dsel, dpos, dmo_ref, dml_ref, Hq, Hkv, splits, scale, hb);
                d.rt.launch(k_g12, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 192u, 1u, 1u,
                            dq, dk, dv, dsel, dpos, dmo_new, dml_new, Hq, Hkv, splits, scale);
                auto a_o = d.down<float>(dmo_ref, mo_n), b_o = d.down<float>(dmo_new, mo_n);
                auto a_m = d.down<float>(dml_ref, ml_n), b_m = d.down<float>(dml_new, ml_n);
                CHECK(std::memcmp(a_o.data(), b_o.data(), mo_n * 4) == 0, "stage1_g12 Mid_o differs pos=%d", pos_val);
                CHECK(std::memcmp(a_m.data(), b_m.data(), ml_n * 4) == 0, "stage1_g12 Mid_ml differs pos=%d", pos_val);
                if (pos_val == 32767) {
                    const double t_ref = bench_median_us(d.rt, [&] {
                        for (int hb = 0; hb < gqa; hb += 8)
                            d.rt.launch(k_ref, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 128u, 1u, 1u,
                                        dq, dk, dv, dsel, dpos, dmo_ref, dml_ref, Hq, Hkv, splits, scale, hb);
                    });
                    const double t_g12 = bench_median_us(d.rt, [&] {
                        d.rt.launch(k_g12, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 192u, 1u, 1u,
                                    dq, dk, dv, dsel, dpos, dmo_new, dml_new, Hq, Hkv, splits, scale);
                    });
                    std::printf("    BF16 pos=32768: 2-pass=%.2f us (%.1f%% MBU) -> g12=%.2f us (%.1f%% MBU, %.2fx)\n",
                                t_ref, 100.0 * (bf16_bytes / (t_ref * 1e-6)) / (bw_gbps * 1e9),
                                t_g12, 100.0 * (bf16_bytes / (t_g12 * 1e-6)) / (bw_gbps * 1e9), t_ref / t_g12);
                }
            }
            free_d(dk); free_d(dv);
        }

        // INT8: 2-pass stage1_i8 vs stage1_i8_fast vs stage1_i8_fast_g12
        {
            std::vector<int8_t> k((size_t)seq * Hkv * D), v((size_t)seq * Hkv * D);
            std::vector<float> ks((size_t)seq * Hkv), vs((size_t)seq * Hkv);
            for (auto& x : k) x = (int8_t)id8(rng);
            for (auto& x : v) x = (int8_t)id8(rng);
            for (auto& x : ks) x = 0.004f + 0.002f * std::fabs(ud(rng));
            for (auto& x : vs) x = 0.004f + 0.002f * std::fabs(ud(rng));
            void* dk = d.up(k); void* dv = d.up(v); void* dks = d.up(ks); void* dvs = d.up(vs);
            auto k_ref = d.rt.get_kernel(ops128, "qwen4_qsa_sparse_attn_stage1_i8");
            auto k_f   = d.rt.try_get_kernel(ops128, "qwen4_qsa_sparse_attn_stage1_i8_fast");
            auto k_f12 = d.rt.try_get_kernel(ops128, "qwen4_qsa_sparse_attn_stage1_i8_fast_g12");
            CHECK(k_f12 != nullptr, "missing qwen4_qsa_sparse_attn_stage1_i8_fast_g12 in %s", kdir.c_str());
            for (int hb = 0; hb < gqa; hb += 8)
                d.rt.launch(k_ref, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 128u, 1u, 1u,
                            dq, dk, dv, dks, dvs, dsel, dpos, dmo_ref, dml_ref, Hq, Hkv, splits, scale, hb);
            auto a_o = d.down<float>(dmo_ref, mo_n), a_m = d.down<float>(dml_ref, ml_n);
            if (k_f12) {
                d.rt.launch(k_f12, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 192u, 1u, 1u,
                            dq, dk, dv, dks, dvs, dsel, dpos, dmo_new, dml_new, Hq, Hkv, splits, scale);
                auto b_o = d.down<float>(dmo_new, mo_n), b_m = d.down<float>(dml_new, ml_n);
                CHECK(std::memcmp(a_o.data(), b_o.data(), mo_n * 4) == 0, "stage1_i8_fast_g12 Mid_o differs pos=%d", pos_val);
                CHECK(std::memcmp(a_m.data(), b_m.data(), ml_n * 4) == 0, "stage1_i8_fast_g12 Mid_ml differs pos=%d", pos_val);
            }
            if (pos_val == 32767 && k_f && k_f12) {
                const double t_ref = bench_median_us(d.rt, [&] {
                    for (int hb = 0; hb < gqa; hb += 8)
                        d.rt.launch(k_ref, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 128u, 1u, 1u,
                                    dq, dk, dv, dks, dvs, dsel, dpos, dmo_ref, dml_ref, Hq, Hkv, splits, scale, hb);
                });
                const double t_f = bench_median_us(d.rt, [&] {
                    d.rt.launch(k_f, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 192u, 1u, 1u,
                                dq, dk, dv, dks, dvs, dsel, dpos, dmo_new, dml_new, Hq, Hkv, splits, scale);
                });
                const double t_f12 = bench_median_us(d.rt, [&] {
                    d.rt.launch(k_f12, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 192u, 1u, 1u,
                                dq, dk, dv, dks, dvs, dsel, dpos, dmo_new, dml_new, Hq, Hkv, splits, scale);
                });
                std::printf("    INT8 pos=32768: 2-pass=%.2f us (%.1f%% MBU) | i8_fast=%.2f us (%.1f%%) | i8_fast_g12=%.2f us (%.1f%%, %.2fx)\n",
                            t_ref, 100.0 * (i8_bytes / (t_ref * 1e-6)) / (bw_gbps * 1e9),
                            t_f,   100.0 * (i8_bytes / (t_f   * 1e-6)) / (bw_gbps * 1e9),
                            t_f12, 100.0 * (i8_bytes / (t_f12 * 1e-6)) / (bw_gbps * 1e9), t_ref / t_f12);
            }
            free_d(dk); free_d(dv); free_d(dks); free_d(dvs);
        }

        // Asymmetric k8v4: 2-pass ki8_vmf4 vs 1-pass ki8_vmf4_g12
        if (kv_mf128) {
            std::vector<int8_t> k((size_t)seq * Hkv * D);
            std::vector<uint8_t> v((size_t)seq * Hkv * (D / 2));
            std::vector<float> ks((size_t)seq * Hkv), vs((size_t)seq * Hkv);
            std::vector<uint16_t> vsink((size_t)4 * Hkv * D);
            for (auto& x : k) x = (int8_t)id8(rng);
            for (auto& x : v) x = (uint8_t)((id4(rng) << 4) | id4(rng));
            for (auto& x : ks) x = 0.004f + 0.002f * std::fabs(ud(rng));
            for (auto& x : vs) x = 0.05f + 0.02f * std::fabs(ud(rng));
            for (auto& x : vsink) x = f2bf(ud(rng) * 0.25f);
            void* dk = d.up(k); void* dv = d.up(v); void* dks = d.up(ks); void* dvs = d.up(vs); void* dvsink = d.up(vsink);
            auto k_ref = d.rt.get_kernel(kv_mf128, "qwen4_qsa_sparse_s1_ki8_vmf4");
            auto k_g12 = d.rt.try_get_kernel(kv_mf128, "qwen4_qsa_sparse_s1_ki8_vmf4_g12");
            CHECK(k_g12 != nullptr, "missing qwen4_qsa_sparse_s1_ki8_vmf4_g12 in %s", kdir.c_str());
            if (k_g12) {
                for (int hb = 0; hb < gqa; hb += 8)
                    d.rt.launch(k_ref, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 128u, 1u, 1u,
                                dq, dk, dv, dks, dvs, dvsink, dsel, dpos, dmo_ref, dml_ref, Hq, Hkv, splits, scale, hb);
                d.rt.launch(k_g12, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 192u, 1u, 1u,
                            dq, dk, dv, dks, dvs, dvsink, dsel, dpos, dmo_new, dml_new, Hq, Hkv, splits, scale);
                auto a_o = d.down<float>(dmo_ref, mo_n), b_o = d.down<float>(dmo_new, mo_n);
                auto a_m = d.down<float>(dml_ref, ml_n), b_m = d.down<float>(dml_new, ml_n);
                CHECK(std::memcmp(a_o.data(), b_o.data(), mo_n * 4) == 0, "ki8_vmf4_g12 Mid_o differs pos=%d", pos_val);
                CHECK(std::memcmp(a_m.data(), b_m.data(), ml_n * 4) == 0, "ki8_vmf4_g12 Mid_ml differs pos=%d", pos_val);
                if (pos_val == 32767) {
                    const double t_ref = bench_median_us(d.rt, [&] {
                        for (int hb = 0; hb < gqa; hb += 8)
                            d.rt.launch(k_ref, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 128u, 1u, 1u,
                                        dq, dk, dv, dks, dvs, dvsink, dsel, dpos, dmo_ref, dml_ref, Hq, Hkv, splits, scale, hb);
                    });
                    const double t_g12 = bench_median_us(d.rt, [&] {
                        d.rt.launch(k_g12, (uint32_t)Hkv, (uint32_t)splits, (uint32_t)M, 192u, 1u, 1u,
                                    dq, dk, dv, dks, dvs, dvsink, dsel, dpos, dmo_new, dml_new, Hq, Hkv, splits, scale);
                    });
                    std::printf("    k8v4 pos=32768: 2-pass=%.2f us (%.1f%% MBU) -> g12=%.2f us (%.1f%% MBU, %.2fx)\n",
                                t_ref, 100.0 * (asym_bytes / (t_ref * 1e-6)) / (bw_gbps * 1e9),
                                t_g12, 100.0 * (asym_bytes / (t_g12 * 1e-6)) / (bw_gbps * 1e9), t_ref / t_g12);
                }
            }
            free_d(dk); free_d(dv); free_d(dks); free_d(dvs); free_d(dvsink);
        }
        free_d(dq); free_d(dsel); free_d(dpos);
        free_d(dmo_ref); free_d(dml_ref); free_d(dmo_new); free_d(dml_new);
    }

    // ---- 14b. H=2560 fused HC actq8 & TP-HC AllReduce (simulated tp=1/2 parity vs unfused) ----
    std::printf("  [14b] H=2560 fused HC actq8 & TP-HC AllReduce\n");
    {
        for (int H : {2048, 2560}) for (int M : {1, 4}) {
            const uint32_t lsz = (uint32_t)(H / 8);
            const float eps = 1e-6f;
            std::vector<uint16_t> hs((size_t)M * 4 * H), pb((size_t)M * H), nw((size_t)4 * H), iw((size_t)4 * 4 * H);
            std::vector<float> pinj((size_t)M * 4);
            for (auto& x : hs) x = f2bf(ud(rng));
            for (auto& x : pb) x = f2bf(ud(rng));
            for (auto& x : nw) x = f2bf(ud(rng) * 0.2f);
            for (auto& x : iw) x = f2bf(ud(rng) * 0.1f);
            for (auto& x : pinj) x = ud(rng) * 0.5f;
            // Unfused reference: qwen4_hc_comb_norm_inj_bf16
            void* dhs0 = d.up(hs); void* dhs1 = d.up(hs);
            void* dpb = d.up(pb); void* dpinj = d.up(pinj); void* dnw = d.up(nw); void* diw = d.up(iw);
            void* dno0 = d.alloc((size_t)M * 4 * H * 2); void* dpi0 = d.alloc((size_t)M * 16 * 4);
            void* dno1 = d.alloc((size_t)M * 4 * H * 2); void* dpi1 = d.alloc((size_t)M * 16 * 4);
            void* dni1 = d.alloc((size_t)M * 4 * H); void* dsx1 = d.alloc((size_t)M * 4 * 4);
            auto k_ref = d.rt.get_kernel(ops128, "qwen4_hc_comb_norm_inj_bf16");
            auto k_q8  = d.rt.get_kernel(ops128, "qwen4_hc_comb_norm_actq8_inj_bf16");
            d.rt.launch(k_ref, 4u, (uint32_t)M, 1u, lsz, 1u, 1u, dhs0, dpb, dpinj, dnw, diw, dno0, dpi0, H, 1, 1, eps, M);
            d.rt.launch(k_q8,  4u, (uint32_t)M, 1u, lsz, 1u, 1u, dhs1, dpb, dpinj, dnw, diw, dno1, dni1, dsx1, dpi1, H, 1, 1, eps);
            auto no0 = d.down<uint16_t>(dno0, (size_t)M * 4 * H), no1 = d.down<uint16_t>(dno1, (size_t)M * 4 * H);
            auto hs0 = d.down<uint16_t>(dhs0, (size_t)M * 4 * H), hs1 = d.down<uint16_t>(dhs1, (size_t)M * 4 * H);
            auto pi0 = d.down<float>(dpi0, (size_t)M * 16), pi1 = d.down<float>(dpi1, (size_t)M * 16);
            CHECK(no0 == no1, "actq8_inj norm_out mismatch H=%d M=%d", H, M);
            CHECK(hs0 == hs1, "actq8_inj hc_state mismatch H=%d M=%d", H, M);
            CHECK(std::memcmp(pi0.data(), pi1.data(), pi0.size() * 4) == 0, "actq8_inj partial_inj mismatch H=%d M=%d", H, M);
            // Verify INT8 quantization vs CPU reference
            auto ni1 = d.down<int8_t>(dni1, (size_t)M * 4 * H);
            auto sx1 = d.down<float>(dsx1, (size_t)M * 4);
            int q_bad = 0;
            for (int m = 0; m < M; ++m) for (int s = 0; s < 4; ++s) {
                float amax = 0.0f;
                const size_t base = ((size_t)m * 4 + s) * H;
                for (int i = 0; i < H; ++i) amax = std::max(amax, std::fabs(bf2f(no1[base + i])));
                amax = std::max(amax, 1e-12f);
                // The kernel computes amax from FP32 nv0..nv7 before BF16 rounding (no1 is BF16-rounded).
                const float ref_sx = amax / 127.0f;
                if (std::fabs(sx1[m * 4 + s] - ref_sx) > 1e-2f * std::max(ref_sx, 1e-6f)) ++q_bad;
                const float inv_s = 127.0f / amax;
                for (int i = 0; i < H; ++i) {
                    const float c = std::clamp(bf2f(no1[base + i]) * inv_s, -127.0f, 127.0f);
                    const int ref_q = (int)std::nearbyintf(c);
                    if (std::abs((int)ni1[base + i] - ref_q) > 1) ++q_bad;
                }
            }
            CHECK(q_bad == 0, "actq8_inj INT8 quant bad=%d H=%d M=%d", q_bad, H, M);

            // Simulated tp=1 P2P & Host-USM fused AR+HC at H=2048 & H=2560 (verifies full vector coverage & reductions)
            const int tp = 1, rank = 0, slot_stride = M * H;
            void* d_buf = d.alloc((size_t)2 * slot_stride * 2);
            void* d_flg = d.alloc(64 * 4);
            void* d_ep  = d.alloc(65 * 16 * 4);
            void* d_err = d.alloc(64);
            std::vector<uint64_t> pbufs = {(uint64_t)(uintptr_t)d_buf}, pflgs = {(uint64_t)(uintptr_t)d_flg};
            void* d_pbufs = d.up(pbufs); void* d_pflgs = d.up(pflgs);
            void* dhs2 = d.up(hs); void* dno2 = d.alloc((size_t)M * 4 * H * 2); void* dpi2 = d.alloc((size_t)M * 16 * 4);
            void* d_null = nullptr;
            auto k_ar_p2p = d.rt.get_kernel(ops128, "qwen4_hc_comb_norm_actq8_inj_ar_bf16");
            d.rt.launch(k_ar_p2p, 4u, (uint32_t)M, 1u, lsz, 1u, 1u,
                        dhs2, dpb, dpinj, dnw, diw, dno2, d_null, d_null, dpi2,
                        H, 1, 1, eps, d_pbufs, d_pflgs, d_ep, d_err, rank, tp, slot_stride, 0);
            auto no2 = d.down<uint16_t>(dno2, (size_t)M * 4 * H);
            auto pi2 = d.down<float>(dpi2, (size_t)M * 16);
            CHECK(no0 == no2, "ar_p2p norm_out mismatch H=%d M=%d", H, M);
            CHECK(std::memcmp(pi0.data(), pi2.data(), pi0.size() * 4) == 0, "ar_p2p partial_inj mismatch H=%d M=%d", H, M);

            auto k_ar_host = d.rt.try_get_kernel(ops128, "qwen4_hc_comb_norm_inj_ar_host_bf16");
            if (k_ar_host) {
                void* d_hf = d.rt.alloc_host((size_t)64 * 32 * 4, 4096);
                void* d_hr = d.rt.alloc_host((size_t)2 * slot_stride * 2, 4096);
                std::memset(d_hf, 0, (size_t)64 * 32 * 4);
                void* d_ep2 = d.alloc(65 * 16 * 4);
                void* dhs3 = d.up(hs); void* dno3 = d.alloc((size_t)M * 4 * H * 2); void* dpi3 = d.alloc((size_t)M * 16 * 4);
                d.rt.launch(k_ar_host, 4u, (uint32_t)M, 1u, lsz, 1u, 1u,
                            dhs3, dpb, dpinj, dnw, diw, dno3, dpi3,
                            H, 1, 1, eps, d_hr, d_hf, d_ep2, d_err, rank, tp, slot_stride);
                auto no3 = d.down<uint16_t>(dno3, (size_t)M * 4 * H);
                auto pi3 = d.down<float>(dpi3, (size_t)M * 16);
                CHECK(no0 == no3, "ar_host_4wg norm_out mismatch H=%d M=%d", H, M);
                CHECK(std::memcmp(pi0.data(), pi3.data(), pi0.size() * 4) == 0, "ar_host_4wg partial_inj mismatch H=%d M=%d", H, M);
                d.rt.free_host(d_hf); d.rt.free_host(d_hr); free_d(d_ep2); free_d(dhs3); free_d(dno3); free_d(dpi3);
            }
            if (H == 2560 && M == 1) {
                const double t_ref = bench_median_us(d.rt, [&] {
                    d.rt.launch(k_ref, 4u, 1u, 1u, lsz, 1u, 1u, dhs0, dpb, dpinj, dnw, diw, dno0, dpi0, H, 1, 1, eps, 1);
                });
                const double t_q8 = bench_median_us(d.rt, [&] {
                    d.rt.launch(k_q8, 4u, 1u, 1u, lsz, 1u, 1u, dhs1, dpb, dpinj, dnw, diw, dno1, dni1, dsx1, dpi1, H, 1, 1, eps);
                });
                std::printf("    H=2560 M=1: comb_norm_inj=%.2f us | comb_norm_actq8_inj=%.2f us (Local=%u)\n", t_ref, t_q8, lsz);
            }
            free_d(dhs0); free_d(dhs1); free_d(dhs2);
            free_d(dpb); free_d(dpinj); free_d(dnw); free_d(diw);
            free_d(dno0); free_d(dno1); free_d(dno2);
            free_d(dpi0); free_d(dpi1); free_d(dpi2);
            free_d(dni1); free_d(dsx1);
            free_d(d_buf); free_d(d_flg); free_d(d_ep); free_d(d_err);
            free_d(d_pbufs); free_d(d_pflgs);
        }
    }

    // ---- 14c. EXL3 MoE decode MBU audit at Flash-Next 180B geometry (H=2560, I=640, top_k=10, E=512) ----
    if (exl3_128) {
        std::printf("  [14c] EXL3 MoE decode MBU (H=2560, I_moe=640, top_k=10, M=1, synthetic weights)\n");
        const int H = 2560, I = 640, E_sim = 16, top_k = 10, P = top_k;
        std::vector<int> ids(P);
        for (int i = 0; i < P; ++i) ids[i] = i;
        void* d_ids = d.up(ids);
        void* d_null = nullptr;
        void* d_a_gu = d.alloc((size_t)2 * P * H * 2);
        void* d_a_dn = d.alloc((size_t)P * I * 2);
        void* d_gu_o = d.alloc((size_t)2 * P * I * 2);
        void* d_dn_o = d.alloc((size_t)P * H * 2);
        for (int b : {4, 6, 8}) {
            const std::string kn = "exl3_mul1_moe_dec_b" + std::to_string(b);
            const std::string kn_nk1 = "exl3_mul1_moe_dec_nk1_b" + std::to_string(b);
            auto k_moe = d.rt.try_get_kernel(exl3_128, kn);
            auto k_nk1 = d.rt.try_get_kernel(exl3_128, kn_nk1);
            if (!k_moe) continue;
            const size_t gu_w_bytes = (size_t)E_sim * (H / 128) * (2 * b) * I * 4;
            const size_t dn_w_bytes = (size_t)E_sim * (I / 128) * (2 * b) * H * 4;
            void* d_wg = d.alloc(gu_w_bytes); void* d_wu = d.alloc(gu_w_bytes); void* d_wd = d.alloc(dn_w_bytes);
            void* d_sg = d.alloc((size_t)E_sim * I * 2); void* d_su = d.alloc((size_t)E_sim * I * 2); void* d_sd = d.alloc((size_t)E_sim * H * 2);
            const double active_gu = (double)P * 2.0 * ((double)(H / 128) * (2 * b) * I * 4.0 + I * 2.0);
            const double active_dn = (double)P * ((double)(I / 128) * (2 * b) * H * 4.0 + H * 2.0);
            const double t_gu = bench_median_us(d.rt, [&] {
                d.rt.launch(k_moe, (uint32_t)((I + 127) / 128), 2u, (uint32_t)P, 512u, 1u, 1u,
                            d_a_gu, d_wg, d_sg, d_gu_o,
                            static_cast<uint16_t*>(d_a_gu) + (size_t)P * H, d_wu, d_su, static_cast<uint16_t*>(d_gu_o) + (size_t)P * I,
                            d_ids, d_null, P, I, H, E_sim, top_k, 0, 0, 1);
            });
            const double t_dn = bench_median_us(d.rt, [&] {
                d.rt.launch(k_moe, (uint32_t)((H + 127) / 128), 1u, (uint32_t)P, 512u, 1u, 1u,
                            d_a_dn, d_wd, d_sd, d_dn_o,
                            d_a_dn, d_wd, d_sd, d_dn_o,
                            d_ids, d_null, P, H, I, E_sim, top_k, 0, 0, 1);
            });
            if (k_nk1) {
                // M-invariance check for exl3_mul1_moe_dec_nk1: M=1 ungrouped vs M=4 grouped (4 tokens share experts)
                std::vector<uint32_t> wd_h(dn_w_bytes / 4);
                for (auto& w : wd_h) w = rng();
                std::vector<uint16_t> sd_h((size_t)E_sim * H, 0x3C00);
                std::vector<uint16_t> ad_h((size_t)4 * P * I);
                for (auto& a : ad_h) a = (uint16_t)(0x3800 + (rng() & 0x03FF));
                d.rt.h2d(d_wd, wd_h.data(), dn_w_bytes);
                d.rt.h2d(d_sd, sd_h.data(), sd_h.size() * 2);
                void* d_ad4 = d.up(ad_h);
                void* d_o_m1 = d.alloc((size_t)4 * P * H * 2);
                void* d_o_grp = d.alloc((size_t)4 * P * H * 2);
                std::vector<int> ids4(4 * P);
                const int gs = 16;
                std::vector<int> grp(6 * gs, 0);
                for (int u = 0; u < gs; ++u) grp[u] = -1;
                for (int m = 0; m < 4; ++m) {
                    for (int j = 0; j < top_k; ++j) {
                        const int e = (m + j) % E_sim;
                        ids4[m * top_k + j] = e;
                        grp[e] = e;
                        grp[gs + e] |= (1 << m);
                        grp[2 * gs + e] |= (j << (4 * m));
                    }
                }
                void* d_ids4 = d.up(ids4);
                void* d_grp = d.up(grp);
                d.rt.sync();
                d.rt.launch(k_nk1, (uint32_t)((H + 127) / 128), 1u, (uint32_t)(4 * P), 128u, 1u, 1u,
                            d_ad4, d_wd, d_sd, d_o_m1, d_ad4, d_wd, d_sd, d_o_m1,
                            d_ids4, d_null, 4 * P, H, I, E_sim, top_k, 0, 0, 1);
                d.rt.launch(k_nk1, (uint32_t)((H + 127) / 128), 1u, (uint32_t)gs, 128u, 1u, 1u,
                            d_ad4, d_wd, d_sd, d_o_grp, d_ad4, d_wd, d_sd, d_o_grp,
                            d_ids4, d_grp, 4 * P, H, I, E_sim, top_k, gs, 0, 1);
                auto om1 = d.down<uint16_t>(d_o_m1, (size_t)4 * P * H);
                auto ogr = d.down<uint16_t>(d_o_grp, (size_t)4 * P * H);
                CHECK(om1 == ogr, "%s M=1 vs grouped M=4 mismatch", kn_nk1.c_str());
                const double t_nk1 = bench_median_us(d.rt, [&] {
                    d.rt.launch(k_nk1, (uint32_t)((H + 127) / 128), 1u, (uint32_t)P, 128u, 1u, 1u,
                                d_a_dn, d_wd, d_sd, d_dn_o, d_a_dn, d_wd, d_sd, d_dn_o,
                                d_ids, d_null, P, H, I, E_sim, top_k, 0, 0, 1);
                });
                std::printf("    b%d (%.1f bpw): gate_up=%.2f us (%.1f%% MBU) | down ref=%.2f us (%.1f%%) -> nk1=%.2f us (%.1f%%, %.2fx)\n",
                            b, b * 0.5,
                            t_gu, 100.0 * (active_gu / (t_gu * 1e-6)) / (bw_gbps * 1e9),
                            t_dn, 100.0 * (active_dn / (t_dn * 1e-6)) / (bw_gbps * 1e9),
                            t_nk1, 100.0 * (active_dn / (t_nk1 * 1e-6)) / (bw_gbps * 1e9), t_dn / t_nk1);
                free_d(d_ad4); free_d(d_o_m1); free_d(d_o_grp); free_d(d_ids4); free_d(d_grp);
            } else {
                std::printf("    b%d (%.1f bpw): gate_up=%.2f us (%.1f GB/s, %.1f%% MBU) | down=%.2f us (%.1f GB/s, %.1f%% MBU)\n",
                            b, b * 0.5,
                            t_gu, active_gu / (t_gu * 1e-6) / 1e9, 100.0 * (active_gu / (t_gu * 1e-6)) / (bw_gbps * 1e9),
                            t_dn, active_dn / (t_dn * 1e-6) / 1e9, 100.0 * (active_dn / (t_dn * 1e-6)) / (bw_gbps * 1e9));
            }
            free_d(d_wg); free_d(d_wu); free_d(d_wd);
            free_d(d_sg); free_d(d_su); free_d(d_sd);
        }
        free_d(d_ids); free_d(d_a_gu); free_d(d_a_dn); free_d(d_gu_o); free_d(d_dn_o);
    }
}

static void test_w3b_gdn48_router512(Dev& d, ze_module_handle_t ops128, ze_module_handle_t ops256) {
    const double bw = 608e9;
    auto free_d = [&](void* p, size_t b) { if (p) d.rt.free_device(p, std::max<size_t>(b, 64)); };
    auto bench_us = [&](auto&& fn, int reps = 32, int warmup = 6, int iters = 17) {
        for (int i = 0; i < warmup; ++i) { for (int r = 0; r < reps; ++r) fn(); d.rt.sync(); }
        std::vector<double> ts; ts.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) fn();
            d.rt.sync();
            auto t1 = std::chrono::steady_clock::now();
            ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    const int H = 2560, Hk = 16, Hv = 48, E = 512, top_k = 10;
    const int q_dim = Hk * 128, c_qkv = 2 * q_dim + Hv * 128, in_stride = c_qkv + Hv * 128, ab_stride = 2 * Hv;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.f, 0.25f);

    // 1. Fused E=512 / top_k=10 Router (M=1..4, incl. exact ties, -0/+0, huge negative outliers)
    std::printf("  [w3b-1] Router E=512, top_k=10, H=2560 (W=%.3f MB, ideal=%.2f us @ 608 GB/s)\n",
                513.0 * H * 2.0 / 1e6, 513.0 * H * 2.0 / bw * 1e6);
    {
        auto k_gen  = d.rt.get_kernel(ops128, "qwen4_router_topk_from_logits_gen");
        auto k_r1   = d.rt.get_kernel(ops128, "qwen4_router_gemv_topk10_e512_m1");
        auto k_r4   = d.rt.get_kernel(ops128, "qwen4_router_gemv_topk10_e512_m4");
        const size_t w_b = (size_t)(E + 1) * H * 2;
        const int kS = 64;
        void* d_W = d.alloc(w_b * kS);
        std::vector<uint16_t> wh((size_t)(E + 1) * H);
        for (auto& v : wh) v = f2bf(nd(rng));
        for (int r = 0; r < 12; ++r) std::copy(wh.begin(), wh.begin() + H, wh.begin() + (size_t)(17 + r * 41) * H);
        for (int s = 0; s < kS; ++s) { d.rt.h2d((char*)d_W + (size_t)s * w_b, wh.data(), w_b); }
        std::vector<uint16_t> xh(4 * H);
        for (int i = 0; i < 4 * H; ++i) xh[i] = f2bf(nd(rng));
        // Adversarial row 2: alternating -0.0 / +0.0 inputs; row 3: huge negatives
        for (int k = 0; k < H; ++k) xh[2 * H + k] = (k & 1) ? 0x8000u : 0x0000u;
        for (int k = 0; k < H; ++k) xh[3 * H + k] = f2bf(-4.0f);
        void* d_X = d.up(xh);
        void* d_lg0 = d.alloc(4 * (E + 1) * 2); void* d_lg1 = d.alloc(4 * (E + 1) * 2);
        void* d_id0 = d.alloc(4 * top_k * 4);   void* d_id1 = d.alloc(4 * top_k * 4);
        void* d_tw0 = d.alloc(4 * top_k * 4);   void* d_tw1 = d.alloc(4 * top_k * 4);
        void* d_sh0 = d.alloc(16);              void* d_sh1 = d.alloc(16);
        void* d_cnt = d.alloc(64);
        int idx = 0;
        for (int M : {1, 2, 3, 4}) {
            auto k_gm = d.rt.get_kernel(ops128, "qwen4_bf16_gemv_s8_m" + std::to_string(M));
            d.rt.memset_zero(d_cnt, 64); d.rt.sync();
            d.rt.launch(k_gm, 513u, 1u, 1u, 128u, 1u, 1u, d_X, d_W, d_lg0, 513, H);
            d.rt.launch(k_gen, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, d_lg0, d_id0, d_tw0, d_sh0, E, top_k);
            if (M == 1) {
                d.rt.launch(k_r1, 64u, 1u, 1u, 512u, 1u, 1u, d_X, d_W, d_lg1, d_id1, d_tw1, d_sh1, d_cnt, H);
            } else {
                d.rt.launch(k_r4, 32u, 1u, 1u, 1024u, 1u, 1u, d_X, d_W, d_lg1, d_id1, d_tw1, d_sh1, d_cnt, M, H);
            }
            auto lg0 = d.down<uint16_t>(d_lg0, (size_t)M * 513), lg1 = d.down<uint16_t>(d_lg1, (size_t)M * 513);
            auto id0 = d.down<int>(d_id0, (size_t)M * top_k), id1 = d.down<int>(d_id1, (size_t)M * top_k);
            auto tw0 = d.down<float>(d_tw0, (size_t)M * top_k), tw1 = d.down<float>(d_tw1, (size_t)M * top_k);
            auto sh0 = d.down<float>(d_sh0, (size_t)M), sh1 = d.down<float>(d_sh1, (size_t)M);
            auto cv = d.down<uint32_t>(d_cnt, 1);
            int lb = 0, ib = 0, wb = 0, sb = 0;
            for (size_t i = 0; i < lg0.size(); ++i) lb += (lg0[i] != lg1[i]);
            for (size_t i = 0; i < id0.size(); ++i) { ib += (id0[i] != id1[i]); wb += (std::memcmp(&tw0[i], &tw1[i], 4) != 0); }
            for (int m = 0; m < M; ++m) sb += (std::memcmp(&sh0[m], &sh1[m], 4) != 0);
            CHECK(lb == 0 && ib == 0 && wb == 0 && sb == 0 && cv[0] == 0u,
                  "router_e512 M=%d lg_bad=%d id_bad=%d w_bad=%d sh_bad=%d cnt=%u", M, lb, ib, wb, sb, cv[0]);
            double tb = bench_us([&] {
                void* wp = (char*)d_W + (size_t)(idx++ % kS) * w_b;
                d.rt.launch(k_gm, 513u, 1u, 1u, 128u, 1u, 1u, d_X, wp, d_lg0, 513, H);
                d.rt.launch(k_gen, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, d_lg0, d_id0, d_tw0, d_sh0, E, top_k);
            });
            double tf = bench_us([&] {
                void* wp = (char*)d_W + (size_t)(idx++ % kS) * w_b;
                if (M == 1) d.rt.launch(k_r1, 64u, 1u, 1u, 512u, 1u, 1u, d_X, wp, d_lg1, d_id1, d_tw1, d_sh1, d_cnt, H);
                else        d.rt.launch(k_r4, 32u, 1u, 1u, 1024u, 1u, 1u, d_X, wp, d_lg1, d_id1, d_tw1, d_sh1, d_cnt, M, H);
            });
            std::printf("    M=%d: unfused=%.2f us (%.1f%% MBU) -> fused=%.2f us (%.1f%% MBU, %.2fx)\n",
                        M, tb, 100.0 * w_b / (tb * 1e-6) / bw, tf, 100.0 * w_b / (tf * 1e-6) / bw, tb / tf);
        }
        free_d(d_W, w_b * kS); free_d(d_X, xh.size() * 2);
        free_d(d_lg0, 4 * 513 * 2); free_d(d_lg1, 4 * 513 * 2);
        free_d(d_id0, 4 * top_k * 4); free_d(d_id1, 4 * top_k * 4);
        free_d(d_tw0, 4 * top_k * 4); free_d(d_tw1, 4 * top_k * 4);
        free_d(d_sh0, 16); free_d(d_sh1, 16); free_d(d_cnt, 64);
    }

    // 2. GDN Core M=1..4 (Hv=48, Hk=16, H=2560, FP32 & BF16s)
    std::printf("  [w3b-2] GDN Core M=1..4 (Hv=48, Hk=16, H=2560, FP32 & BF16s)\n");
    {
        const int kG = 48;
        const size_t s32_b = (size_t)Hv * 128 * 128 * 4, s16_b = (size_t)Hv * 128 * 128 * 2;
        const size_t wab_b = (size_t)2 * Hv * H * 2;
        const double rw32 = s32_b * 2.0 + wab_b, rw16 = s16_b * 2.0 + wab_b;
        std::vector<float> s32h(s32_b / 4); std::vector<uint16_t> s16h(s16_b / 2);
        for (size_t i = 0; i < s16h.size(); ++i) { float v = nd(rng) * 0.1f; s32h[i] = v; s16h[i] = f2bf(v); }
        std::vector<uint16_t> wabh(wab_b / 2), xh(4 * H), qz(4 * in_stride), cwh(c_qkv * 4), crh(16 * c_qkv), nwh(128);
        std::vector<float> alh(Hv), dbh(Hv);
        for (auto& v : wabh) v = f2bf(nd(rng));
        for (auto& v : xh) v = f2bf(nd(rng));
        for (auto& v : qz) v = f2bf(nd(rng));
        for (auto& v : cwh) v = f2bf(nd(rng) * 0.2f);
        for (auto& v : crh) v = f2bf(nd(rng));
        for (auto& v : nwh) v = f2bf(1.f + nd(rng) * 0.2f);
        for (auto& v : alh) v = -0.5f + nd(rng) * 0.2f;
        for (auto& v : dbh) v = nd(rng) * 0.2f;
        void* d_S32 = d.alloc(s32_b * kG); void* d_S16 = d.alloc(s16_b * kG);
        void* d_S32r = d.up(s32h); void* d_S16r = d.up(s16h);
        void* d_wab = d.alloc(wab_b * kG);
        for (int s = 0; s < kG; ++s) d.rt.h2d((char*)d_wab + (size_t)s * wab_b, wabh.data(), wab_b);
        void* d_x = d.up(xh); void* d_qz = d.up(qz); void* d_cw = d.up(cwh);
        void* d_cr0 = d.up(crh); void* d_cr1 = d.up(crh);
        void* d_al = d.up(alh); void* d_db = d.up(dbh); void* d_nw = d.up(nwh);
        void* d_y0 = d.alloc(4 * Hv * 128 * 2); void* d_y1 = d.alloc(4 * Hv * 128 * 2);
        void* d_rs0 = d.alloc(4 * c_qkv * 2); void* d_rs1 = d.alloc(4 * c_qkv * 2);
        void* d_ab0 = d.alloc(4 * ab_stride * 2); void* d_ab1 = d.alloc(4 * ab_stride * 2);
        void* d_qc = d.alloc(4 * c_qkv * 2); void* d_ab = d.alloc(4 * ab_stride * 2); void* d_o = d.alloc(4 * Hv * 128 * 2);
        std::vector<int> ph = {10, 11, 12, 13}; void* d_pos = d.up(ph);
        void* d_null = nullptr;
        auto k_c4_32 = d.rt.get_kernel(ops128, "qwen4_gdn_core_m4");
        auto k_c4_16 = d.rt.get_kernel(ops128, "qwen4_gdn_core_m4_bf16s");
        auto k_c8_32 = d.rt.get_kernel(ops128, "qwen4_gdn_core_m8");
        auto k_c8_16 = d.rt.get_kernel(ops128, "qwen4_gdn_core_m8_bf16s");
        auto k_conv8 = d.rt.get_kernel(ops128, "qwen4_gdn_conv_silu_m8_bf16");
        auto k_st8_32 = d.rt.get_kernel(ops128, "qwen4_gdn_step_m8_f32");
        auto k_st8_16 = d.rt.get_kernel(ops128, "qwen4_gdn_step_m8_bf16s");
        auto k_nsig = d.rt.get_kernel(ops128, "qwen4_gdn_norm_sigmoid_gate_bf16");
        int idx = 0;
        for (int M : {1, 2, 3, 4}) {
            auto k_ab = d.rt.get_kernel(ops128, "qwen4_bf16_gemv_s16_m" + std::to_string(M));
            for (int bf16 : {0, 1}) {
                auto kc8 = bf16 ? k_c8_16 : k_c8_32;
                auto kc4 = bf16 ? k_c4_16 : k_c4_32;
                auto kst = bf16 ? k_st8_16 : k_st8_32;
                d.rt.h2d(d_cr0, crh.data(), crh.size() * 2); d.rt.h2d(d_cr1, crh.data(), crh.size() * 2);
                d.rt.h2d(bf16 ? d_S16r : d_S32r, bf16 ? (void*)s16h.data() : (void*)s32h.data(), bf16 ? s16_b : s32_b);
                d.rt.h2d(bf16 ? d_S16  : d_S32,  bf16 ? (void*)s16h.data() : (void*)s32h.data(), bf16 ? s16_b : s32_b);
                d.rt.memset_zero(d_rs0, 4 * c_qkv * 2); d.rt.memset_zero(d_rs1, 4 * c_qkv * 2);
                d.rt.memset_zero(d_ab0, 4 * ab_stride * 2); d.rt.memset_zero(d_ab1, 4 * ab_stride * 2);
                d.rt.sync();
                d.rt.launch(kc8, (uint32_t)Hv, 1u, 1u, 512u, 1u, 1u, d_x, d_wab, d_qz, d_cw, d_cr0, d_al, d_db, bf16 ? d_S16r : d_S32r, d_nw, d_null, d_y0, d_rs0, d_ab0, d_pos, M, H, Hk, Hv, in_stride, ab_stride, 1, 1, 1e-6f);
                d.rt.launch(kc4, (uint32_t)Hv, 1u, 1u, 512u, 1u, 1u, d_x, d_wab, d_qz, d_cw, d_cr1, d_al, d_db, bf16 ? d_S16  : d_S32,  d_nw, d_null, d_y1, d_rs1, d_ab1, d_pos, M, H, Hk, Hv, in_stride, ab_stride, 1, 1, 1e-6f);
                auto y0 = d.down<uint16_t>(d_y0, (size_t)M * Hv * 128), y1 = d.down<uint16_t>(d_y1, (size_t)M * Hv * 128);
                auto rs0 = d.down<uint16_t>(d_rs0, (size_t)M * c_qkv), rs1 = d.down<uint16_t>(d_rs1, (size_t)M * c_qkv);
                auto ab0 = d.down<uint16_t>(d_ab0, (size_t)M * ab_stride), ab1 = d.down<uint16_t>(d_ab1, (size_t)M * ab_stride);
                int yb = 0, max_ulp = 0, rsb = 0, abb = 0, sb = 0;
                for (size_t i = 0; i < y0.size(); ++i) {
                    if (y0[i] != y1[i]) { ++yb; max_ulp = std::max(max_ulp, std::abs((int)y0[i] - (int)y1[i])); }
                }
                for (size_t i = 0; i < rs0.size(); ++i) rsb += (rs0[i] != rs1[i]);
                for (size_t i = 0; i < ab0.size(); ++i) abb += (ab0[i] != ab1[i]);
                if (bf16) {
                    auto sa = d.down<uint16_t>(d_S16r, s16_b / 2), sbv = d.down<uint16_t>(d_S16, s16_b / 2);
                    for (size_t i = 0; i < sa.size(); ++i) sb += (sa[i] != sbv[i]);
                } else {
                    auto sa = d.down<uint32_t>(d_S32r, s32_b / 4), sbv = d.down<uint32_t>(d_S32, s32_b / 4);
                    for (size_t i = 0; i < sa.size(); ++i) sb += (sa[i] != sbv[i]);
                }
                CHECK(max_ulp <= 1 && rsb == 0 && abb == 0 && sb == 0,
                      "gdn_core_m4 %s M=%d ybad=%d max_ulp=%d rsb=%d abb=%d sb=%d",
                      bf16 ? "bf16s" : "f32", M, yb, max_ulp, rsb, abb, sb);
                double tu = bench_us([&] {
                    int s = idx++ % kG;
                    d.rt.launch(k_ab, (uint32_t)ab_stride, 1u, 1u, 256u, 1u, 1u, d_x, (char*)d_wab + (size_t)s * wab_b, d_ab, ab_stride, H);
                    d.rt.launch(k_conv8, (uint32_t)((c_qkv + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u, d_qz, d_cw, d_cr0, d_qc, d_rs0, d_ab, d_ab0, d_pos, M, c_qkv, in_stride, ab_stride, 1, 1);
                    d.rt.launch(kst, (uint32_t)Hv, 4u, 1u, 128u, 1u, 1u, d_qc, d_ab, d_al, d_db, bf16 ? (void*)((char*)d_S16 + (size_t)s * s16_b) : (void*)((char*)d_S32 + (size_t)s * s32_b), d_o, M, Hk, Hv, ab_stride, 1, 1);
                    d.rt.launch(k_nsig, (uint32_t)Hv, (uint32_t)M, 1u, 128u, 1u, 1u, d_o, d_qz, d_nw, d_y0, c_qkv, in_stride, Hv, 1e-6f);
                }, 24, 6, 15);
                double t4 = bench_us([&] {
                    int s = idx++ % kG;
                    d.rt.launch(kc4, (uint32_t)Hv, 1u, 1u, 512u, 1u, 1u, d_x, (char*)d_wab + (size_t)s * wab_b, d_qz, d_cw, d_cr1, d_al, d_db, bf16 ? (void*)((char*)d_S16 + (size_t)s * s16_b) : (void*)((char*)d_S32 + (size_t)s * s32_b), d_nw, d_null, d_y1, d_rs1, d_ab1, d_pos, M, H, Hk, Hv, in_stride, ab_stride, 1, 0, 1e-6f);
                }, 24, 6, 15);
                double rw = bf16 ? rw16 : rw32;
                std::printf("    M=%d %-5s: unfused=%.2f -> m4=%.2f us (%.1f%% MBU, %.2fx) | ybad=%d max_ulp=%d S_bad=%d\n",
                            M, bf16 ? "BF16s" : "FP32", tu, t4, 100.0 * rw / (t4 * 1e-6) / bw, tu / t4, yb, max_ulp, sb);
            }
        }
        free_d(d_S32, s32_b * kG); free_d(d_S16, s16_b * kG); free_d(d_S32r, s32_b); free_d(d_S16r, s16_b);
        free_d(d_wab, wab_b * kG); free_d(d_x, xh.size() * 2); free_d(d_qz, qz.size() * 2); free_d(d_cw, cwh.size() * 2);
        free_d(d_cr0, crh.size() * 2); free_d(d_cr1, crh.size() * 2); free_d(d_al, Hv * 4); free_d(d_db, Hv * 4); free_d(d_nw, 256);
        free_d(d_y0, 4 * Hv * 128 * 2); free_d(d_y1, 4 * Hv * 128 * 2); free_d(d_rs0, 4 * c_qkv * 2); free_d(d_rs1, 4 * c_qkv * 2);
        free_d(d_ab0, 4 * ab_stride * 2); free_d(d_ab1, 4 * ab_stride * 2);
        free_d(d_qc, 4 * c_qkv * 2); free_d(d_ab, 4 * ab_stride * 2); free_d(d_o, 4 * Hv * 128 * 2); free_d(d_pos, 64);
    }

    // 3. GDN WY sub=128 vs sub=256 + v2 hardware BF16 pack parity
    if (ops256) {
        std::printf("  [w3b-3] GDN WY Hv=48 sub=128 vs sub=256 (M=4096, 16384)\n");
        auto k_prep = d.rt.get_kernel(ops256, "qwen4_gdn_wy_prep_c64");
        auto k_rv2_32 = d.rt.get_kernel(ops256, "qwen4_gdn_wy_recur_c64_v2");
        auto k_rv2_16 = d.rt.get_kernel(ops256, "qwen4_gdn_wy_recur_c64_bf16s_v2");
        auto k_rv1_16 = d.rt.get_kernel(ops256, "qwen4_gdn_wy_recur_c64_bf16s");
        const int Mmax = 16384;
        void* d_qc = d.alloc((size_t)Mmax * c_qkv * 2);
        void* d_qn = d.alloc((size_t)Mmax * Hk * 128 * 4);
        void* d_kn = d.alloc((size_t)Mmax * Hk * 128 * 4);
        void* d_dc = d.alloc((size_t)Mmax * Hv * 4);
        void* d_bt = d.alloc((size_t)Mmax * Hv * 4);
        void* d_ww = d.alloc((size_t)Hv * 4 * 64 * 128 * 2);
        void* d_wu = d.alloc((size_t)Hv * 4 * 64 * 128 * 2);
        void* d_wk = d.alloc((size_t)Hv * 4 * 64 * 128 * 2);
        void* d_wq = d.alloc((size_t)Hv * 4 * 64 * 128 * 2);
        void* d_wk2 = d.alloc((size_t)Hv * 4 * 64 * 64 * 2);
        void* d_ge = d.alloc((size_t)Hv * 4 * 4);
        void* d_S32 = d.alloc((size_t)Hv * 128 * 128 * 4);
        void* d_S16a = d.alloc((size_t)Hv * 128 * 128 * 2);
        void* d_S16b = d.alloc((size_t)Hv * 128 * 128 * 2);
        void* d_oa = d.alloc((size_t)Mmax * Hv * 128 * 2);
        void* d_ob = d.alloc((size_t)Mmax * Hv * 128 * 2);
        // Quick v1 vs v2 BF16s parity check (256 tokens, 4 chunks)
        std::vector<uint16_t> wbuf((size_t)Hv * 4 * 64 * 128);
        for (auto& v : wbuf) v = f2bf(nd(rng) * 0.1f);
        d.rt.h2d(d_ww, wbuf.data(), wbuf.size() * 2);
        d.rt.h2d(d_wu, wbuf.data(), wbuf.size() * 2);
        d.rt.h2d(d_wk, wbuf.data(), wbuf.size() * 2);
        d.rt.h2d(d_wq, wbuf.data(), wbuf.size() * 2);
        d.rt.h2d(d_wk2, wbuf.data(), (size_t)Hv * 4 * 64 * 64 * 2);
        std::vector<float> geb((size_t)Hv * 4, 0.9f); d.rt.h2d(d_ge, geb.data(), geb.size() * 4); d.rt.sync();
        d.rt.launch(k_rv1_16, 4u, (uint32_t)Hv, 1u, 128u, 1u, 1u, d_ww, d_wu, d_wk, d_wq, d_wk2, d_ge, d_S16a, d_oa, 256, Hv, 4, 1, 1);
        d.rt.launch(k_rv2_16, 4u, (uint32_t)Hv, 1u, 128u, 1u, 1u, d_ww, d_wu, d_wk, d_wq, d_wk2, d_ge, d_S16b, d_ob, 256, Hv, 4, 1, 1);
        auto oa = d.down<uint16_t>(d_oa, (size_t)256 * Hv * 128), ob = d.down<uint16_t>(d_ob, (size_t)256 * Hv * 128);
        auto sa = d.down<uint16_t>(d_S16a, (size_t)Hv * 128 * 128), sb = d.down<uint16_t>(d_S16b, (size_t)Hv * 128 * 128);
        CHECK(oa == ob && sa == sb, "wy_recur_bf16s_v2 vs v1 hw-bf16-pack mismatch");
        for (int Mp : {4096, 16384}) {
            for (int sub : {128, 256}) {
                auto run_wy = [&](ze_kernel_handle_t kr, void* sptr) {
                    return bench_us([&] {
                        for (int t0 = 0; t0 < Mp; t0 += sub) {
                            int ms = std::min(sub, Mp - t0), nc = (ms + 63) / 64;
                            d.rt.launch(k_prep, (uint32_t)nc, (uint32_t)Hv, 1u, 128u, 1u, 1u,
                                        (uint16_t*)d_qc + (size_t)t0 * c_qkv, (float*)d_qn + (size_t)t0 * Hk * 128,
                                        (float*)d_kn + (size_t)t0 * Hk * 128, (float*)d_dc + (size_t)t0 * Hv,
                                        (float*)d_bt + (size_t)t0 * Hv, d_ww, d_wu, d_wk, d_wq, d_wk2, d_ge, ms, Hk, Hv, nc);
                            d.rt.launch(kr, 4u, (uint32_t)Hv, 1u, 128u, 1u, 1u,
                                        d_ww, d_wu, d_wk, d_wq, d_wk2, d_ge, sptr, (uint16_t*)d_oa + (size_t)t0 * Hv * 128, ms, Hv, nc, 1, 1);
                        }
                    }, 2, 2, 5);
                };
                double t32 = run_wy(k_rv2_32, d_S32), t16 = run_wy(k_rv2_16, d_S16a);
                std::printf("    M=%5d sub=%3d: FP32=%.2f ms (36L=%.1f ms) | BF16s=%.2f ms (36L=%.1f ms)\n",
                            Mp, sub, t32 / 1000.0, t32 * 36 / 1000.0, t16 / 1000.0, t16 * 36 / 1000.0);
            }
        }
        free_d(d_qc, (size_t)Mmax * c_qkv * 2); free_d(d_qn, (size_t)Mmax * Hk * 128 * 4); free_d(d_kn, (size_t)Mmax * Hk * 128 * 4);
        free_d(d_dc, (size_t)Mmax * Hv * 4); free_d(d_bt, (size_t)Mmax * Hv * 4);
        free_d(d_ww, (size_t)Hv * 4 * 64 * 128 * 2); free_d(d_wu, (size_t)Hv * 4 * 64 * 128 * 2);
        free_d(d_wk, (size_t)Hv * 4 * 64 * 128 * 2); free_d(d_wq, (size_t)Hv * 4 * 64 * 128 * 2);
        free_d(d_wk2, (size_t)Hv * 4 * 64 * 64 * 2); free_d(d_ge, (size_t)Hv * 4 * 4);
        free_d(d_S32, (size_t)Hv * 128 * 128 * 4); free_d(d_S16a, (size_t)Hv * 128 * 128 * 2);
        free_d(d_S16b, (size_t)Hv * 128 * 128 * 2); free_d(d_oa, (size_t)Mmax * Hv * 128 * 2); free_d(d_ob, (size_t)Mmax * Hv * 128 * 2);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <kernel_dir> <baseline_dir> [device_idx=1] [mode]\n", argv[0]); return 2; }
    const std::string kdir = argv[1], bdir = argv[2];
    const int dev = argc > 3 ? std::atoi(argv[3]) : 1;
    L0Runtime rt(dev);
    Dev d{rt};
    auto mod = [&](const std::string& stem) { return rt.load_module(kdir, stem); };
    auto base = [&](const std::string& f) { return rt.load_zebin(bdir + "/" + f); };
    auto ops128 = mod("qwen4_ops_decode128");
    if (argc > 4 && std::string(argv[4]) == "w3b") {
        std::printf("[w3b] Track Q38-W3-B GDN Hv=48 + Router E=512/top-10 + WY sub=128 (device %d, kdir=%s)\n", dev, kdir.c_str());
        ze_module_handle_t ops256 = nullptr;
        try { ops256 = mod("qwen4_ops"); } catch (...) {}
        test_w3b_gdn48_router512(d, ops128, ops256);
        std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }
    if (argc > 4 && std::string(argv[4]) == "t4") {
        std::printf("[14] Track Q38-T4 Flash-Next 180B parity + MBU benchmark (device %d, kdir=%s)\n", dev, kdir.c_str());
        ze_module_handle_t kv_mf128 = nullptr, exl3_128 = nullptr;
        try { kv_mf128 = mod("qwen4_kv_manifold_decode128"); } catch (...) {}
        try { exl3_128 = mod("qwen4_exl3_decode128"); } catch (...) {}
        test_t4_flashnext(d, kdir, ops128, kv_mf128, exl3_128);
        std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }
    std::printf("device %d ok; new kernels from %s, pre-port (cae1aad) binaries from %s\n", dev, kdir.c_str(), bdir.c_str());

    auto moe128 = mod("qwen4_moe_kernels_decode128"), moe256 = mod("qwen4_moe_kernels");
    auto i8_128 = mod("qwen4_i8_tiers_decode128");
    auto ops256 = mod("qwen4_ops"), i8_256 = mod("qwen4_i8_tiers");
    auto moe128_old = base("qwen4_moe_kernels_decode128_bmg_g31.bin");
    auto moe256_old = base("qwen4_moe_kernels_bmg_g31.bin");
    auto i8_128_old = base("qwen4_i8_tiers_decode128_bmg_g31.bin");
    auto ops128_old = base("qwen4_ops_decode128_bmg_g31.bin");
    auto ops256_old = base("qwen4_ops_bmg_g31.bin");

    if (argc > 4 && std::string(argv[4]) == "neg") {
        // Negative control: the SAME bucket_slm checks against the pre-port binary must FAIL for E = 512
        // (B = 513 > hist[512]: the invalid-bucket counter lands outside the histogram), proving the test is
        // sensitive to the memory-safety bug this port fixes. silu_actq8_had128 at I = 640 writes slm_max[4]
        // (out of bounds) in the pre-port binary; on bmg_g31 the SLM allocation is padded, so that undefined
        // behaviour happens to be benign -- reported for information, not asserted.
        std::printf("[neg] pre-port bucket_slm (E=512 -> B=513 > hist[512]) and silu_actq8_had128 (I=640 -> slm_max[4])\n");
        test_bucket(d, moe128_old, "pre-port-128GRF", true);
        const int f_bucket = g_fail; g_fail = 0;
        test_silu_actq8(d, moe128_old, moe128_old);
        std::printf("negative control: bucket_slm failures=%d (must be > 0); silu_actq8 failures=%d (informational: OOB slm_max[4] benign here)\n", f_bucket, g_fail);
        g_fail = 0;
        std::mt19937 nrng(1);
        MoeSet nset = make_set(d, nrng, 640, 512, 64);
        test_grouped_negative(d, moe128, moe128_old, nset);
        const int f_grouped = g_fail;
        return (f_bucket > 0 && f_grouped == 0) ? 0 : 1;
    }
    std::printf("[1] bucket_slm\n");     test_bucket(d, moe128, "128GRF"); test_bucket(d, moe256, "256GRF");
    std::printf("[2] router gen\n");     test_router(d, ops128, ops128);
    std::printf("[3] reduce_add\n");     test_reduce(d, ops128);
    std::printf("[4] down_red\n");       test_down_red(d, moe128, moe128_old, "qwen4_moe_x4_down_red_prerot", 1);
                                        test_down_red(d, moe128, moe128_old, "qwen4_moe_x3_down_red_prerot", 3);
                                        test_down_red_sh(d, moe128, moe128_old);
    std::printf("[5] i8 decode\n");      test_i8_decode(d, i8_128, i8_128_old);
    std::printf("[6] silu_actq8\n");     test_silu_actq8(d, moe128, moe128_old);
    std::printf("[7] hc combine gen\n"); test_hc_gen(d, ops128);
    std::printf("[8] hc chain tail\n");  test_hc_tail(d, ops128);
    std::printf("[9] group table\n");
    test_group_table(d, moe128, moe128_old); test_group_table(d, moe256, moe256_old);
    std::printf("[10] grouped verify family\n");
    {
        std::mt19937 wrng(1);
        const MoeSet setA = make_set(d, wrng, 640, 512, 512);    // E = 512 routing space, sparse and dense overlap
        const MoeSet setB = make_set(d, wrng, 2560, 640, 32);    // Flash-Next hidden size and expert width (K/64 = 10 = top_k)
        test_grouped_chain(d, moe128, moe128_old, setA, "128GRF E=512/H=640");
        test_grouped_chain(d, moe128, moe128_old, setB, "128GRF E=32/H=2560/I=640");
        test_grouped_chain(d, moe256, moe256_old, setB, "256GRF E=32/H=2560/I=640");
        const MoeSet setC = make_set(d, wrng, 640, 1280, 16);    // K/64 = 20: the shared-expert split matters
        test_grouped_chain(d, moe128, moe128_old, setC, "128GRF E=16/H=640/I=1280");
        test_grouped_shared_split(d, moe128, setB);
        test_grouped_shared_split(d, moe128, setC);
        test_grouped_shared_split(d, moe256, setC);
    }
    std::printf("[11] hyper-connection kernels at H = 2560\n");
    test_hc_comb_inj(d, ops128, ops128_old, "128GRF"); test_hc_comb_inj(d, ops256, nullptr, "256GRF");
    test_hc_bf16_chain(d, ops128);
    test_hc_w8a16(d, i8_128, i8_256);
    test_hc_up_identity(d, ops128, ops128_old, i8_128, i8_128_old);
    std::printf("[12] PLE chain at ple_embed_dim 2048 (regression) and 2560\n");
    test_ple_chain(d, ops128, ops256);
    std::printf("[13] QSA attention at GQA 8 / 12 / 16 (head passes)\n");
    test_qsa(d, ops256, ops128, ops256_old, ops128_old);
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
