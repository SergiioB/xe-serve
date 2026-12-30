// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Standalone Level Zero microbenchmark + bit-parity verifier for Moonshot M4:
//   - XQ-I8 3-plane exact s8 x s8 XMX shared-KV attention (qwen4_qsa_xq_i8_{q_digits,max,attn,finalize})
//   - Legacy per-row INT8 sparse attention (qwen4_qsa_sparse_attn_stage1_i8_fast[_g12] + attn_gqa_bf16_stage2)
//   - Shared-KV BF16 XMX sparse verify (qwen4_qsa_sparse_verify_xmx_s1 + attn_gqa_bf16_stage2)
//
// Sweeps M = 1, 4, 8, 16 across gqa = {8, 12} and ctx = {8192, 65536, 262144}, verifying:
//   1. Bit-exact invariance (ndiff = 0) of XQ-I8 between M = 1 serial decode and M = 8 / M = 16 shared verify.
//   2. Numerical agreement vs legacy FP32 scalar INT8 attention.
//   3. Median GPU wall latency (us) and speedup across M, GQA, and context lengths.
//
// Usage:
//   ./bench_qsa_3plane_verify_gpu [--kernels DIR] [--device IDX] [--iters N] [--warmup N]

#include "l0_runtime.hpp"
#include "xe_core/xq_int8_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using xe2::L0Runtime;

namespace {

using xe2::core::xq_bf16_to_f32;
using xe2::core::xq_f32_to_bf16;

constexpr int kHeadDim = 256;
constexpr int kHkv = 2;
constexpr int kSelGroups = 512;
constexpr int kMaxM = 16;
constexpr int kSplits = 16;

struct BenchOpts {
    std::string kernel_dir = "build/k";
    int device_idx = 0;
    int warmup = 5;
    int iters = 40;
    bool run_bf16 = true;
};

BenchOpts parse_args(int argc, char** argv) {
    BenchOpts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_str = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--kernels") o.kernel_dir = next_str();
        else if (a == "--device") o.device_idx = std::atoi(next_str().c_str());
        else if (a == "--iters") o.iters = std::max(1, std::atoi(next_str().c_str()));
        else if (a == "--warmup") o.warmup = std::max(0, std::atoi(next_str().c_str()));
        else if (a == "--no-bf16") o.run_bf16 = false;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--kernels DIR] [--device IDX] [--iters N] [--warmup N] [--no-bf16]\n", argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            std::exit(2);
        }
    }
    return o;
}

template <class Fn>
double bench_median_us(L0Runtime& l0, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    l0.sync();
    std::vector<double> samples((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        l0.sync();
        const auto t1 = std::chrono::steady_clock::now();
        samples[(size_t)i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[(size_t)iters / 2];
}

struct DeviceBuf {
    L0Runtime* l0 = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;

    DeviceBuf() = default;
    DeviceBuf(L0Runtime& rt, size_t nbytes) : l0(&rt), ptr(rt.alloc_device(nbytes)), bytes(nbytes) {}
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : l0(o.l0), ptr(o.ptr), bytes(o.bytes) {
        o.l0 = nullptr;
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            l0 = o.l0;
            ptr = o.ptr;
            bytes = o.bytes;
            o.l0 = nullptr;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (l0 && ptr) l0->free_device(ptr, bytes);
        l0 = nullptr;
        ptr = nullptr;
        bytes = 0;
    }
    ~DeviceBuf() { reset(); }
};

struct Kernels {
    ze_kernel_handle_t tile8_union = nullptr;
    ze_kernel_handle_t xq_q_digits = nullptr;
    ze_kernel_handle_t xq_max = nullptr;
    ze_kernel_handle_t xq_attn = nullptr;
    ze_kernel_handle_t xq_finalize = nullptr;
    ze_kernel_handle_t i8_fast = nullptr;
    ze_kernel_handle_t i8_fast_g12 = nullptr;
    ze_kernel_handle_t bf16_verify = nullptr;
    ze_kernel_handle_t dec_s2 = nullptr;
};

int run_case(L0Runtime& l0, const Kernels& k, const BenchOpts& opts, int gqa, int ctx) {
    const int Hkv = kHkv;
    const int Hq = Hkv * gqa;
    const int D = kHeadDim;
    const float scale = 1.0f / std::sqrt((float)D);
    const size_t ntok = (size_t)ctx + (size_t)kMaxM;

    // Deterministic synthetic INT8 KV + Q + realistic ~88% overlap top-512 groups.
    std::mt19937 rng((uint32_t)(10007 * gqa + ctx));
    std::vector<int8_t> h_k(ntok * (size_t)Hkv * (size_t)D, 0);
    std::vector<int8_t> h_v(ntok * (size_t)Hkv * (size_t)D, 0);
    std::vector<float> h_ks(ntok * (size_t)Hkv, 0.02f);
    std::vector<float> h_vs(ntok * (size_t)Hkv, 0.02f);

    const int ngroups = ctx / 4;
    std::uniform_int_distribution<int> gdist(0, ngroups - 1);
    std::vector<int> base_g(kSelGroups);
    for (int i = 0; i < kSelGroups; ++i) base_g[(size_t)i] = (i * (ngroups / kSelGroups)) % ngroups;

    std::vector<int> h_sel((size_t)kMaxM * (size_t)kSelGroups);
    std::vector<int> h_pos(kMaxM);
    std::vector<uint8_t> touched(ntok, 0);
    for (int r = 0; r < kMaxM; ++r) {
        h_pos[(size_t)r] = ctx + r;
        std::vector<int> g = base_g;
        for (int j = 0; j < 60; ++j) g[(size_t)(rng() % (uint32_t)kSelGroups)] = gdist(rng);
        std::sort(g.begin(), g.end());
        for (int j = 0; j < kSelGroups; ++j) {
            h_sel[(size_t)r * kSelGroups + (size_t)j] = g[(size_t)j];
            for (int t = 0; t < 4; ++t) touched[(size_t)(4 * g[(size_t)j] + t)] = 1;
        }
        touched[(size_t)(ctx + r)] = 1;
    }
    for (int t = (ctx & ~3); t < ctx + kMaxM; ++t) touched[(size_t)t] = 1;

    // Fill only touched tokens so 256K setup finishes in a few milliseconds on CPU.
    uint64_t xs = 0x9e3779b97f4a7c15ULL ^ (uint64_t)ctx ^ ((uint64_t)gqa << 32);
    auto next_u64 = [&]() {
        xs ^= xs >> 12;
        xs ^= xs << 25;
        xs ^= xs >> 27;
        return xs * 2685821657736338717ULL;
    };
    for (size_t t = 0; t < ntok; ++t) {
        if (!touched[t]) continue;
        for (int h = 0; h < Hkv; ++h) {
            const size_t base = (t * (size_t)Hkv + (size_t)h) * (size_t)D;
            for (int d = 0; d < D; ++d) {
                const uint64_t v = next_u64();
                h_k[base + (size_t)d] = (int8_t)((int)(v % 255u) - 127);
                h_v[base + (size_t)d] = (int8_t)((int)((v >> 16) % 255u) - 127);
            }
            h_ks[t * (size_t)Hkv + (size_t)h] = 0.004f + 0.04f * (float)(next_u64() & 0xffffu) / 65535.f;
            h_vs[t * (size_t)Hkv + (size_t)h] = 0.004f + 0.04f * (float)(next_u64() & 0xffffu) / 65535.f;
        }
    }

    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<uint16_t> h_q((size_t)kMaxM * (size_t)Hq * (size_t)D);
    for (auto& b : h_q) b = xq_f32_to_bf16(nd(rng));

    // Device allocations.
    DeviceBuf d_q(l0, h_q.size() * sizeof(uint16_t));
    DeviceBuf d_k(l0, h_k.size());
    DeviceBuf d_v(l0, h_v.size());
    DeviceBuf d_ks(l0, h_ks.size() * sizeof(float));
    DeviceBuf d_vs(l0, h_vs.size() * sizeof(float));
    DeviceBuf d_sel(l0, h_sel.size() * sizeof(int));
    DeviceBuf d_pos(l0, h_pos.size() * sizeof(int));
    const size_t max_tiles = (size_t)((kMaxM + 7) / 8);
    DeviceBuf d_ug(l0, max_tiles * 4096u * sizeof(int));
    DeviceBuf d_um(l0, max_tiles * 4096u * sizeof(uint8_t));
    DeviceBuf d_uc(l0, max_tiles * sizeof(int));
    DeviceBuf d_xq_dig(l0, (size_t)kMaxM * (size_t)Hq * 3u * (size_t)D);
    DeviceBuf d_xq_exp(l0, (size_t)kMaxM * (size_t)Hq * sizeof(int));
    DeviceBuf d_xq_stats(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * 4u * sizeof(float));
    DeviceBuf d_xq_lsum(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * 2u * sizeof(int64_t));
    DeviceBuf d_mid_o(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * (size_t)D * sizeof(int64_t));
    DeviceBuf d_mid_ml(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * 2u * sizeof(float));
    DeviceBuf d_out_xq(l0, (size_t)kMaxM * (size_t)Hq * (size_t)D * sizeof(uint16_t));
    DeviceBuf d_out_i8(l0, (size_t)kMaxM * (size_t)Hq * (size_t)D * sizeof(uint16_t));
    DeviceBuf d_out_bf(l0, (size_t)kMaxM * (size_t)Hq * (size_t)D * sizeof(uint16_t));

    l0.h2d(d_q.ptr, h_q.data(), d_q.bytes);
    l0.h2d(d_k.ptr, h_k.data(), d_k.bytes);
    l0.h2d(d_v.ptr, h_v.data(), d_v.bytes);
    l0.h2d(d_ks.ptr, h_ks.data(), d_ks.bytes);
    l0.h2d(d_vs.ptr, h_vs.data(), d_vs.bytes);
    l0.h2d(d_sel.ptr, h_sel.data(), d_sel.bytes);
    l0.h2d(d_pos.ptr, h_pos.data(), d_pos.bytes);

    DeviceBuf d_k_bf16, d_v_bf16;
    if (opts.run_bf16) {
        std::vector<uint16_t> h_kbf(h_k.size(), 0), h_vbf(h_v.size(), 0);
        for (size_t t = 0; t < ntok; ++t) {
            if (!touched[t]) continue;
            for (int h = 0; h < Hkv; ++h) {
                const float ks = h_ks[t * (size_t)Hkv + (size_t)h];
                const float vs = h_vs[t * (size_t)Hkv + (size_t)h];
                const size_t base = (t * (size_t)Hkv + (size_t)h) * (size_t)D;
                for (int d = 0; d < D; ++d) {
                    h_kbf[base + (size_t)d] = xq_f32_to_bf16((float)h_k[base + (size_t)d] * ks);
                    h_vbf[base + (size_t)d] = xq_f32_to_bf16((float)h_v[base + (size_t)d] * vs);
                }
            }
        }
        d_k_bf16 = DeviceBuf(l0, h_kbf.size() * sizeof(uint16_t));
        d_v_bf16 = DeviceBuf(l0, h_vbf.size() * sizeof(uint16_t));
        l0.h2d(d_k_bf16.ptr, h_kbf.data(), d_k_bf16.bytes);
        l0.h2d(d_v_bf16.ptr, h_vbf.data(), d_v_bf16.bytes);
    }
    l0.sync();

    auto launch_xq = [&](int m, void* out_ptr) {
        const uint32_t nt = (uint32_t)((m + 7) / 8);
        l0.launch(k.tile8_union, nt, 1u, 1u, 256u, 1u, 1u,
                  d_sel.ptr, d_pos.ptr, d_ug.ptr, d_um.ptr, d_uc.ptr, m);
        l0.launch(k.xq_q_digits, (uint32_t)Hq, (uint32_t)m, 1u, 16u, 1u, 1u,
                  d_q.ptr, d_xq_dig.ptr, d_xq_exp.ptr, Hq);
        for (int hb = 0; hb < gqa; hb += 8) {
            l0.launch(k.xq_max, nt, (uint32_t)Hkv, (uint32_t)kSplits, 512u, 1u, 1u,
                      d_xq_dig.ptr, d_xq_exp.ptr, d_k.ptr, d_ks.ptr, d_vs.ptr,
                      d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr, d_xq_stats.ptr,
                      m, Hq, Hkv, kSplits, scale, hb);
        }
        for (int hb = 0; hb < gqa; hb += 8) {
            l0.launch(k.xq_attn, nt, (uint32_t)Hkv, (uint32_t)kSplits, 512u, 1u, 1u,
                      d_xq_dig.ptr, d_xq_exp.ptr, d_k.ptr, d_v.ptr, d_ks.ptr, d_vs.ptr,
                      d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr, d_xq_stats.ptr,
                      d_mid_o.ptr, d_xq_lsum.ptr, m, Hq, Hkv, kSplits, scale, hb);
        }
        l0.launch(k.xq_finalize, (uint32_t)Hq, (uint32_t)m, 1u, 256u, 1u, 1u,
                  d_mid_o.ptr, d_xq_lsum.ptr, d_xq_stats.ptr, out_ptr, Hq, kSplits);
    };

    auto launch_i8_perrow = [&](int m, void* out_ptr) {
        if (gqa == 12) {
            l0.launch(k.i8_fast_g12, (uint32_t)Hkv, (uint32_t)kSplits, (uint32_t)m, 192u, 1u, 1u,
                      d_q.ptr, d_k.ptr, d_v.ptr, d_ks.ptr, d_vs.ptr, d_sel.ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, Hq, Hkv, kSplits, scale);
        } else {
            l0.launch(k.i8_fast, (uint32_t)Hkv, (uint32_t)kSplits, (uint32_t)m, (uint32_t)(gqa * 16), 1u, 1u,
                      d_q.ptr, d_k.ptr, d_v.ptr, d_ks.ptr, d_vs.ptr, d_sel.ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, Hq, Hkv, kSplits, scale);
        }
        l0.launch(k.dec_s2, (uint32_t)Hq, (uint32_t)m, 1u, 256u, 1u, 1u,
                  d_mid_o.ptr, d_mid_ml.ptr, out_ptr, Hq, D, kSplits);
    };

    auto launch_bf16_xmx = [&](int m, void* out_ptr) {
        const uint32_t nt = (uint32_t)((m + 7) / 8);
        l0.launch(k.tile8_union, nt, 1u, 1u, 256u, 1u, 1u,
                  d_sel.ptr, d_pos.ptr, d_ug.ptr, d_um.ptr, d_uc.ptr, m);
        for (int hb = 0; hb < gqa; hb += 8) {
            l0.launch(k.bf16_verify, nt, (uint32_t)Hkv, (uint32_t)kSplits, 256u, 1u, 1u,
                      d_q.ptr, d_k_bf16.ptr, d_v_bf16.ptr,
                      d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, m, Hq, Hkv, kSplits, scale, hb);
        }
        l0.launch(k.dec_s2, (uint32_t)Hq, (uint32_t)m, 1u, 256u, 1u, 1u,
                  d_mid_o.ptr, d_mid_ml.ptr, out_ptr, Hq, D, kSplits);
    };

    // 1. Parity check: XQ-I8 M=1 vs M=8 vs M=16 (row 0) must be bit-exact (ndiff = 0), and agree with I8-perrow.
    const size_t row_elems = (size_t)Hq * (size_t)D;
    std::vector<uint16_t> out_m1(row_elems), out_m8(row_elems), out_m16(row_elems), out_ref(row_elems);
    launch_xq(1, d_out_xq.ptr);
    l0.d2h(out_m1.data(), d_out_xq.ptr, row_elems * sizeof(uint16_t));
    l0.sync();
    launch_xq(8, d_out_xq.ptr);
    l0.d2h(out_m8.data(), d_out_xq.ptr, row_elems * sizeof(uint16_t));
    l0.sync();
    launch_xq(16, d_out_xq.ptr);
    l0.d2h(out_m16.data(), d_out_xq.ptr, row_elems * sizeof(uint16_t));
    l0.sync();
    launch_i8_perrow(1, d_out_i8.ptr);
    l0.d2h(out_ref.data(), d_out_i8.ptr, row_elems * sizeof(uint16_t));
    l0.sync();

    size_t ndiff_m8 = 0, ndiff_m16 = 0;
    double max_abs_vs_i8 = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < row_elems; ++i) {
        if (out_m1[i] != out_m8[i]) ++ndiff_m8;
        if (out_m1[i] != out_m16[i]) ++ndiff_m16;
        const double a = xq_bf16_to_f32(out_m1[i]);
        const double b = xq_bf16_to_f32(out_ref[i]);
        max_abs_vs_i8 = std::max(max_abs_vs_i8, std::fabs(a - b));
        max_ref = std::max(max_ref, std::fabs(b));
    }
    const double rel_vs_i8 = (max_ref > 0.0) ? (max_abs_vs_i8 / max_ref) : max_abs_vs_i8;
    std::printf("\n=== gqa=%d (Hq=%d, Hkv=%d) ctx=%d | parity: ndiff(M1 vs M8)=%zu ndiff(M1 vs M16)=%zu | "
                "vs I8-perrow rel=%.3e ===\n",
                gqa, Hq, Hkv, ctx, ndiff_m8, ndiff_m16, rel_vs_i8);
    if (ndiff_m8 != 0 || ndiff_m16 != 0) {
        std::fprintf(stderr, "FAIL: XQ-I8 M-invariance broken (ndiff_m8=%zu ndiff_m16=%zu)\n", ndiff_m8, ndiff_m16);
        return 1;
    }

    // 2. Latency sweep across M = 1, 4, 8, 16.
    std::printf("%-4s | %11s | %11s | %11s | %9s\n", "M", "XQ-I8 (us)", "I8-row (us)", "BF16-XMX", "Speedup");
    for (int m : {1, 4, 8, 16}) {
        const double us_xq = bench_median_us(l0, opts.warmup, opts.iters, [&]() { launch_xq(m, d_out_xq.ptr); });
        const double us_i8 = bench_median_us(l0, opts.warmup, opts.iters, [&]() { launch_i8_perrow(m, d_out_i8.ptr); });
        const double us_bf = opts.run_bf16
                                 ? bench_median_us(l0, opts.warmup, opts.iters, [&]() { launch_bf16_xmx(m, d_out_bf.ptr); })
                                 : 0.0;
        std::printf("%-4d | %11.2f | %11.2f | %11.2f | %8.2fx\n",
                    m, us_xq, us_i8, us_bf, (us_xq > 0.0) ? (us_i8 / us_xq) : 0.0);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const BenchOpts opts = parse_args(argc, argv);
    L0Runtime l0(opts.device_idx);
    ze_module_handle_t mod_q4 = l0.load_module(opts.kernel_dir, "qwen4_ops");
    ze_module_handle_t mod_xe = l0.load_module(opts.kernel_dir, "xe2_ops");

    Kernels k;
    k.tile8_union = l0.get_kernel(mod_q4, "qwen4_qsa_tile8_union");
    k.xq_q_digits = l0.get_kernel(mod_q4, "qwen4_qsa_xq_i8_q_digits");
    k.xq_max      = l0.get_kernel(mod_q4, "qwen4_qsa_xq_i8_max");
    k.xq_attn     = l0.get_kernel(mod_q4, "qwen4_qsa_xq_i8_attn");
    k.xq_finalize = l0.get_kernel(mod_q4, "qwen4_qsa_xq_i8_finalize");
    k.i8_fast     = l0.get_kernel(mod_q4, "qwen4_qsa_sparse_attn_stage1_i8_fast");
    k.i8_fast_g12 = l0.get_kernel(mod_q4, "qwen4_qsa_sparse_attn_stage1_i8_fast_g12");
    k.bf16_verify = l0.get_kernel(mod_q4, "qwen4_qsa_sparse_verify_xmx_s1");
    k.dec_s2      = l0.get_kernel(mod_xe, "attn_gqa_bf16_stage2");

    int rc = 0;
    for (int gqa : {8, 12}) {
        for (int ctx : {8192, 65536, 262144}) {
            rc |= run_case(l0, k, opts, gqa, ctx);
        }
    }
    return rc;
}
