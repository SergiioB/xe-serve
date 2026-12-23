// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU test: the NemotronH multi-slot kernels of kernels/xe2_ops.cl against their single-sequence kernels, bit for bit,
// at the published geometry (conv_dim 6144, conv 4, 64 heads x 64 channels, 8 groups, state 128; attention Hq 32 /
// Hkv 2 / D 128):
//   nh_mamba_conv_silu_step_slots_bf16  vs nh_mamba_conv_silu_step_bf16  (output row and conv state of every slot)
//   nh_mamba_ssm_step_slots_bf16        vs nh_mamba_ssm_step_bf16        (y row and SSM state of every slot)
//   nh_qkv_rope_store_slots_bf16        vs llama_qkv_rope_store_bf16     (has_qk_norm 0: q rows, K and V caches)
//   attn_gqa_bf16_d128_slots (+ stage2) vs attn_gqa_bf16_d128 (+ stage2) (one launch per split bucket)
// One slots launch covers M rows of distinct slots in an arbitrary order; the reference runs the single-sequence
// kernel once per row on that slot's own state (cache, or a copy of it). Every byte must match, and a slot without a
// row must not change. Random BF16 / FP32 inputs: no checkpoint is needed.
//
//   cmake --build build --target test_nemotron_h_slots_ops_gpu
//   flock /tmp/xe-gpu<N>.lock build/test_nemotron_h_slots_ops_gpu <kernel_dir> [device_idx=0]
#include "../src/l0_runtime.hpp"
#include "../src/nemotron_h_model.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (cond) { ++g_pass; }                                                                              \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

struct Dev {
    L0Runtime& rt;
    template <typename T> void* up(const std::vector<T>& v) {
        void* p = rt.alloc_device(std::max<size_t>(v.size() * sizeof(T), 64), 64);
        if (!v.empty()) { rt.h2d(p, v.data(), v.size() * sizeof(T)); rt.sync(); }
        return p;
    }
    template <typename T> void put(void* p, const std::vector<T>& v) { rt.h2d(p, v.data(), v.size() * sizeof(T)); rt.sync(); }
    void* alloc(size_t bytes) { void* p = rt.alloc_device(std::max<size_t>(bytes, 64), 64); rt.memset_zero(p, std::max<size_t>(bytes, 64)); return p; }
    template <typename T> std::vector<T> down(void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

static uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2bf(nd(rng));
    return v;
}

static std::vector<float> rand_f32(std::mt19937& rng, size_t n, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

template <typename T>
static bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0]\n", argv[0]); return 2; }
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    L0Runtime rt(dev);
    Dev d{rt};
    auto mod = rt.load_module(argv[1], "xe2_ops");
    ze_kernel_handle_t k_conv1 = rt.get_kernel(mod, "nh_mamba_conv_silu_step_bf16");
    ze_kernel_handle_t k_conv = rt.get_kernel(mod, "nh_mamba_conv_silu_step_slots_bf16");
    ze_kernel_handle_t k_ssm1 = rt.get_kernel(mod, "nh_mamba_ssm_step_bf16");
    ze_kernel_handle_t k_ssm = rt.get_kernel(mod, "nh_mamba_ssm_step_slots_bf16");
    ze_kernel_handle_t k_qkv1 = rt.get_kernel(mod, "llama_qkv_rope_store_bf16");
    ze_kernel_handle_t k_qkv = rt.get_kernel(mod, "nh_qkv_rope_store_slots_bf16");
    ze_kernel_handle_t k_attn1 = rt.get_kernel(mod, "attn_gqa_bf16_d128");
    ze_kernel_handle_t k_attn = rt.get_kernel(mod, "attn_gqa_bf16_d128_slots");
    ze_kernel_handle_t k_s2 = rt.get_kernel(mod, "attn_gqa_bf16_stage2");
    std::mt19937 rng(11);
    constexpr int S = 4;  // slots
    struct Rows {
        int n;
        int slot[4];
        int pos[4];
    };

    // ---- Mamba-2 conv step: rows of distinct slots, one launch, against the single-sequence kernel per row.
    {
        constexpr int CD = 6144, K = 4, XS = 10304;
        const auto w = rand_bf16(rng, (size_t)CD * K, 0.3f), b = rand_bf16(rng, CD, 0.1f);
        void* dw = d.up(w); void* db = d.up(b);
        for (const Rows rows : {Rows{4, {3, 0, 2, 1}, {0, 0, 0, 0}}, Rows{2, {1, 3, 0, 0}, {0, 0, 0, 0}}, Rows{1, {2, 0, 0, 0}, {0, 0, 0, 0}}}) {
            const int M = rows.n;
            std::vector<std::vector<uint16_t>> state0((size_t)S), out_ref((size_t)M), state_ref((size_t)S);
            std::vector<uint16_t> states_flat((size_t)S * (K - 1) * CD, 0), x((size_t)M * XS, 0);
            std::vector<int> slot((size_t)M);
            for (int m = 0; m < M; ++m) {
                slot[(size_t)m] = rows.slot[m];
                const auto xm = rand_bf16(rng, CD, 1.0f);
                std::memcpy(x.data() + (size_t)m * XS, xm.data(), CD * 2);
            }
            for (int s = 0; s < S; ++s) {
                state0[(size_t)s] = rand_bf16(rng, (size_t)(K - 1) * CD, 0.5f);
                std::memcpy(states_flat.data() + (size_t)s * (K - 1) * CD, state0[(size_t)s].data(), (size_t)(K - 1) * CD * 2);
            }
            void* dstates = d.up(states_flat); void* dx = d.up(x); void* dslot = d.up(slot);
            void* dout = d.alloc((size_t)M * CD * 2);
            // Reference: the single-sequence kernel per row on a copy of its slot's state.
            void* dst1 = d.alloc((size_t)(K - 1) * CD * 2); void* dx1 = d.alloc((size_t)XS * 2); void* dco1 = d.alloc((size_t)CD * 2);
            std::array<bool, S> touched = {};
            for (int m = 0; m < M; ++m) {
                const int s = rows.slot[m];
                d.put(dst1, state0[(size_t)s]);
                d.put(dx1, std::vector<uint16_t>(x.begin() + (size_t)m * XS, x.begin() + (size_t)m * XS + CD));
                rt.launch(k_conv1, (uint32_t)((CD + 255) / 256), 1u, 1u, 256u, 1u, 1u, dx1, dst1, dw, db, dco1, CD, K);
                out_ref[(size_t)m] = d.down<uint16_t>(dco1, CD);
                state_ref[(size_t)s] = d.down<uint16_t>(dst1, (size_t)(K - 1) * CD);
                state0[(size_t)s] = state_ref[(size_t)s];  // a slot with two rows (not here) would continue
                touched[(size_t)s] = true;
            }
            for (int s = 0; s < S; ++s) if (!touched[(size_t)s]) state_ref[(size_t)s] = state0[(size_t)s];
            rt.launch(k_conv, (uint32_t)((CD + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u, dx, dstates, dw, db, dout, dslot, CD, K, XS);
            const auto out = d.down<uint16_t>(dout, (size_t)M * CD);
            const auto states = d.down<uint16_t>(dstates, (size_t)S * (K - 1) * CD);
            bool ok = true;
            for (int m = 0; m < M; ++m) ok = ok && std::memcmp(out.data() + (size_t)m * CD, out_ref[(size_t)m].data(), (size_t)CD * 2) == 0;
            for (int s = 0; s < S; ++s) ok = ok && std::memcmp(states.data() + (size_t)s * (K - 1) * CD, state_ref[(size_t)s].data(), (size_t)(K - 1) * CD * 2) == 0;
            CHECK(ok, "conv step slots M=%d: an output row or a slot's conv state differs from the single-sequence kernel", M);
        }
    }

    // ---- Mamba-2 SSM step: same shape of check, with a row stride on xBC and dt.
    {
        constexpr int H = 64, P = 64, G = 8, N = 128, I = H * P, CD = 6144, XS = 10304;
        const auto dtb = rand_bf16(rng, H, 1.0f), Al = rand_bf16(rng, H, 0.5f), Ds = rand_bf16(rng, H, 0.5f);
        void* ddtb = d.up(dtb); void* dA = d.up(Al); void* dD = d.up(Ds);
        for (const Rows rows : {Rows{4, {2, 3, 0, 1}, {0, 0, 0, 0}}, Rows{3, {3, 1, 0, 0}, {0, 0, 0, 0}}, Rows{1, {1, 0, 0, 0}, {0, 0, 0, 0}}}) {
            const int M = rows.n;
            std::vector<float> ssm0((size_t)S * I * N, 0.0f);
            std::vector<uint16_t> xbc((size_t)M * CD), dt((size_t)M * XS, 0);
            std::vector<int> slot((size_t)M);
            const auto xb = rand_bf16(rng, (size_t)M * CD, 1.0f);
            std::memcpy(xbc.data(), xb.data(), xbc.size() * 2);
            std::vector<std::vector<uint16_t>> y_ref((size_t)M);
            std::vector<std::vector<float>> ssm_ref((size_t)S);
            for (int s = 0; s < S; ++s) {
                const auto v = rand_f32(rng, (size_t)I * N, 0.3f);
                std::memcpy(ssm0.data() + (size_t)s * I * N, v.data(), (size_t)I * N * 4);
            }
            for (int m = 0; m < M; ++m) {
                slot[(size_t)m] = rows.slot[m];
                const auto dtr = rand_bf16(rng, H, 1.5f);
                std::memcpy(dt.data() + (size_t)m * XS, dtr.data(), (size_t)H * 2);
            }
            void* dssm = d.up(ssm0); void* dxbc = d.up(xbc); void* ddt = d.up(dt); void* dslot = d.up(slot);
            void* dy = d.alloc((size_t)M * I * 2);
            void* dssm1 = d.alloc((size_t)I * N * 4); void* dxbc1 = d.alloc((size_t)CD * 2); void* ddt1 = d.alloc((size_t)H * 2); void* dy1 = d.alloc((size_t)I * 2);
            std::array<bool, S> touched = {};
            for (int m = 0; m < M; ++m) {
                const int s = rows.slot[m];
                const std::vector<float> st(ssm0.begin() + (size_t)s * I * N, ssm0.begin() + (size_t)(s + 1) * I * N);
                d.put(dssm1, st);
                d.put(dxbc1, std::vector<uint16_t>(xbc.begin() + (size_t)m * CD, xbc.begin() + (size_t)(m + 1) * CD));
                d.put(ddt1, std::vector<uint16_t>(dt.begin() + (size_t)m * XS, dt.begin() + (size_t)m * XS + H));
                rt.launch(k_ssm1, (uint32_t)H, (uint32_t)(P / 8), 1u, 128u, 1u, 1u, dxbc1, ddt1, ddtb, dA, dD, dssm1, dy1, H, P, G, N,
                          0.0f, INFINITY);
                y_ref[(size_t)m] = d.down<uint16_t>(dy1, I);
                ssm_ref[(size_t)s] = d.down<float>(dssm1, (size_t)I * N);
                std::memcpy(ssm0.data() + (size_t)s * I * N, ssm_ref[(size_t)s].data(), (size_t)I * N * 4);
                touched[(size_t)s] = true;
            }
            for (int s = 0; s < S; ++s) {
                if (!touched[(size_t)s]) ssm_ref[(size_t)s].assign(ssm0.begin() + (size_t)s * I * N, ssm0.begin() + (size_t)(s + 1) * I * N);
            }
            rt.launch(k_ssm, (uint32_t)H, (uint32_t)(P / 8), (uint32_t)M, 128u, 1u, 1u, dxbc, ddt, ddtb, dA, dD, dssm, dy, dslot, H, P, G, N,
                      0.0f, INFINITY, CD, XS);
            const auto y = d.down<uint16_t>(dy, (size_t)M * I);
            const auto ssm = d.down<float>(dssm, (size_t)S * I * N);
            bool ok = true;
            for (int m = 0; m < M; ++m) ok = ok && std::memcmp(y.data() + (size_t)m * I, y_ref[(size_t)m].data(), (size_t)I * 2) == 0;
            for (int s = 0; s < S; ++s) ok = ok && std::memcmp(ssm.data() + (size_t)s * I * N, ssm_ref[(size_t)s].data(), (size_t)I * N * 4) == 0;
            CHECK(ok, "SSM step slots M=%d: a y row or a slot's SSM state differs from the single-sequence kernel", M);
        }
    }

    // ---- QKV store: q rows and the K/V rows of every slot, against llama_qkv_rope_store_bf16 (has_qk_norm 0).
    {
        constexpr int Hq = 32, Hkv = 2, D = 128, QKV = (Hq + 2 * Hkv) * D, MAX_SEQ = 4096, STRIDE = MAX_SEQ * Hkv * D;
        std::vector<float> inv_freq(D / 2, 0.0f);  // NemotronH: no RoPE
        void* dinvf = d.up(inv_freq);
        void* dummy = d.alloc(64);
        const Rows rows{4, {0, 3, 1, 2}, {130, 4095, 0, 2048}};
        const int M = rows.n;
        const auto qkv = rand_bf16(rng, (size_t)M * QKV, 1.0f);
        std::vector<int> slot((size_t)M), pos((size_t)M);
        for (int m = 0; m < M; ++m) { slot[(size_t)m] = rows.slot[m]; pos[(size_t)m] = rows.pos[m]; }
        void* dqkv = d.up(qkv); void* dslot = d.up(slot); void* dpos = d.up(pos);
        void* dq = d.alloc((size_t)M * Hq * D * 2);
        // Sentinel caches: a byte the kernels never write must stay.
        std::vector<uint16_t> kc0((size_t)S * STRIDE), vc0((size_t)S * STRIDE);
        for (size_t i = 0; i < kc0.size(); ++i) { kc0[i] = (uint16_t)(0x3F80u + ((i * 7919u) & 0x7Fu)); vc0[i] = (uint16_t)(0xBF80u + ((i * 104729u) & 0xFFu)); }
        void* dkc = d.up(kc0); void* dvc = d.up(vc0);
        rt.launch(k_qkv, (uint32_t)(Hq + Hkv), (uint32_t)M, 1u, (uint32_t)(D / 2), 1u, 1u, dqkv, dpos, dslot, dinvf, dq, dkc, dvc, Hq, Hkv, D,
                  STRIDE);
        const auto q_out = d.down<uint16_t>(dq, (size_t)M * Hq * D);
        const auto kc = d.down<uint16_t>(dkc, kc0.size());
        const auto vc = d.down<uint16_t>(dvc, vc0.size());
        // Reference per row on a copy of the untouched caches.
        void* dqkv1 = d.alloc((size_t)QKV * 2); void* dpos1 = d.alloc(64); void* dq1 = d.alloc((size_t)Hq * D * 2);
        void* dkc1 = d.up(kc0); void* dvc1 = d.up(vc0);
        for (int m = 0; m < M; ++m) {
            const int s = rows.slot[m];
            d.put(dqkv1, std::vector<uint16_t>(qkv.begin() + (size_t)m * QKV, qkv.begin() + (size_t)(m + 1) * QKV));
            d.put(dpos1, std::vector<int>{rows.pos[m]});
            rt.launch(k_qkv1, (uint32_t)(Hq + Hkv), 1u, 1u, (uint32_t)(D / 2), 1u, 1u, dqkv1, dpos1, dinvf, dummy, dummy, dq1,
                      (uint8_t*)dkc1 + (size_t)s * STRIDE * 2, (uint8_t*)dvc1 + (size_t)s * STRIDE * 2, Hq, Hkv, D, 0, 0.0f);
            const auto qr = d.down<uint16_t>(dq1, (size_t)Hq * D);
            CHECK(std::memcmp(q_out.data() + (size_t)m * Hq * D, qr.data(), (size_t)Hq * D * 2) == 0,
                  "QKV store slots: q row %d differs from llama_qkv_rope_store_bf16", m);
        }
        const auto kcr = d.down<uint16_t>(dkc1, kc0.size());
        const auto vcr = d.down<uint16_t>(dvc1, vc0.size());
        CHECK(same_bytes(kc, kcr), "QKV store slots: the K caches differ from llama_qkv_rope_store_bf16");
        CHECK(same_bytes(vc, vcr), "QKV store slots: the V caches differ from llama_qkv_rope_store_bf16");
        // The controls can fail: the written rows differ from the sentinels (K and V of M rows, Hkv heads, D lanes)
        // and the slots kernel left every other byte alone.
        int k_changed = 0, v_changed = 0, other_changed = 0;
        for (int m = 0; m < M; ++m) {
            const size_t base = (size_t)rows.slot[m] * STRIDE + (size_t)rows.pos[m] * Hkv * D;
            for (int e = 0; e < Hkv * D; ++e) {
                k_changed += kc[base + (size_t)e] != kc0[base + (size_t)e];
                v_changed += vc[base + (size_t)e] != vc0[base + (size_t)e];
            }
        }
        for (size_t i = 0; i < kc0.size(); ++i) {
            const bool written = [&] {
                for (int m = 0; m < M; ++m) {
                    const size_t base = (size_t)rows.slot[m] * STRIDE + (size_t)rows.pos[m] * Hkv * D;
                    if (i >= base && i < base + (size_t)(Hkv * D)) return true;
                }
                return false;
            }();
            if (!written) other_changed += (kc[i] != kc0[i]) || (vc[i] != vc0[i]);
        }
        CHECK(k_changed > M * Hkv * D / 2 && v_changed > M * Hkv * D / 2,
              "QKV store slots: the written K/V rows barely differ from the sentinels (control: %d, %d)", k_changed, v_changed);
        CHECK(other_changed == 0, "QKV store slots: %d bytes outside the written rows changed", other_changed);
    }

    // ---- Split-KV attention: rows of distinct slots at positions of several split buckets, one slots launch per
    // bucket, against attn_gqa_bf16_d128 (+ stage2) per row on its slot's cache.
    {
        constexpr int Hq = 32, Hkv = 2, D = 128, G = Hq / Hkv, MAX_SEQ = 4096, STRIDE = MAX_SEQ * Hkv * D;
        const float scale = 1.0f / std::sqrt((float)D);
        const auto kc = rand_bf16(rng, (size_t)S * STRIDE, 1.0f), vc = rand_bf16(rng, (size_t)S * STRIDE, 1.0f);
        void* dkc = d.up(kc); void* dvc = d.up(vc);
        void* dmo = d.alloc((size_t)S * Hq * 128 * D * 4); void* dml = d.alloc((size_t)S * Hq * 128 * 2 * 4);
        void* dmo1 = d.alloc((size_t)Hq * 128 * D * 4); void* dml1 = d.alloc((size_t)Hq * 128 * 2 * 4);
        for (const Rows rows : {Rows{4, {0, 1, 2, 3}, {127, 128, 2048, 4095}}, Rows{4, {3, 2, 1, 0}, {3000, 4095, 130, 2047}},
                                 Rows{2, {1, 3, 0, 0}, {2049, 5, 0, 0}}, Rows{1, {2, 0, 0, 0}, {1500, 0, 0, 0}}}) {
            const int M = rows.n;
            const auto q = rand_bf16(rng, (size_t)M * Hq * D, 1.0f);
            std::vector<int> slot((size_t)M), pos((size_t)M);
            for (int m = 0; m < M; ++m) { slot[(size_t)m] = rows.slot[m]; pos[(size_t)m] = rows.pos[m]; }
            // Reference per row.
            void* dq1 = d.alloc((size_t)Hq * D * 2); void* dpos1 = d.alloc(64); void* dout1 = d.alloc((size_t)Hq * D * 2);
            std::vector<std::vector<uint16_t>> out_ref((size_t)M);
            for (int m = 0; m < M; ++m) {
                const int s = rows.slot[m];
                const int ns = kNhSplits[nh_split_bucket(rows.pos[m])];
                d.put(dq1, std::vector<uint16_t>(q.begin() + (size_t)m * Hq * D, q.begin() + (size_t)(m + 1) * Hq * D));
                d.put(dpos1, std::vector<int>{rows.pos[m]});
                rt.launch(k_attn1, (uint32_t)ns, (uint32_t)Hkv, 1u, (uint32_t)(G * 16), 1u, 1u, dq1,
                          (uint8_t*)dkc + (size_t)s * STRIDE * 2, (uint8_t*)dvc + (size_t)s * STRIDE * 2, dpos1, dmo1, dml1, dout1, Hq, Hkv, D,
                          ns, 0, 0, scale);
                if (ns > 1) rt.launch(k_s2, (uint32_t)Hq, 1u, 1u, (uint32_t)D, 1u, 1u, dmo1, dml1, dout1, Hq, D, ns);
                out_ref[(size_t)m] = d.down<uint16_t>(dout1, (size_t)Hq * D);
            }
            // Slots kernel: rows grouped by split bucket (ascending), one launch per run, as the engine orders them.
            int order[4];
            for (int m = 0; m < M; ++m) order[m] = m;
            for (int i = 1; i < M; ++i) {
                for (int j = i; j > 0 && nh_split_bucket(pos[(size_t)order[j - 1]]) > nh_split_bucket(pos[(size_t)order[j]]); --j)
                    std::swap(order[j - 1], order[j]);
            }
            std::vector<int> slot_o((size_t)M), pos_o((size_t)M);
            std::vector<uint16_t> q_o((size_t)M * Hq * D);
            for (int r = 0; r < M; ++r) {
                slot_o[(size_t)r] = slot[(size_t)order[r]];
                pos_o[(size_t)r] = pos[(size_t)order[r]];
                std::memcpy(q_o.data() + (size_t)r * Hq * D, q.data() + (size_t)order[r] * Hq * D, (size_t)Hq * D * 2);
            }
            void* dqo = d.up(q_o); void* dsloto = d.up(slot_o); void* dposo = d.up(pos_o);
            void* douto = d.alloc((size_t)M * Hq * D * 2);
            for (int r0 = 0; r0 < M;) {
                int r1 = r0 + 1;
                const int b = nh_split_bucket(pos_o[(size_t)r0]);
                while (r1 < M && nh_split_bucket(pos_o[(size_t)r1]) == b) ++r1;
                const int ns = kNhSplits[b], n = r1 - r0;
                rt.launch(k_attn, (uint32_t)ns, (uint32_t)Hkv, (uint32_t)n, (uint32_t)(G * 16), 1u, 1u,
                          (uint8_t*)dqo + (size_t)r0 * Hq * D * 2, dkc, dvc, (int*)dposo + r0, dmo, dml,
                          (uint8_t*)douto + (size_t)r0 * Hq * D * 2, Hq, Hkv, D, ns, 0, 0, scale, (int*)dsloto + r0, (long)STRIDE);
                if (ns > 1) rt.launch(k_s2, (uint32_t)Hq, (uint32_t)n, 1u, (uint32_t)D, 1u, 1u, dmo, dml,
                                      (uint8_t*)douto + (size_t)r0 * Hq * D * 2, Hq, D, ns);
                r0 = r1;
            }
            const auto out = d.down<uint16_t>(douto, (size_t)M * Hq * D);
            bool ok = true;
            for (int r = 0; r < M; ++r) ok = ok && std::memcmp(out.data() + (size_t)r * Hq * D, out_ref[(size_t)order[r]].data(), (size_t)Hq * D * 2) == 0;
            CHECK(ok, "attention slots M=%d (pos %d %d %d %d): an output row differs from attn_gqa_bf16_d128", M, rows.pos[0], rows.pos[1],
                  rows.pos[2], rows.pos[3]);
        }
        // The comparison can fail: attention outputs of different rows differ.
        CHECK(kc.size() == vc.size() && kc[0] != kc[1], "random caches are not constant (control)");
    }

    std::printf("test_nemotron_h_slots_ops_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
