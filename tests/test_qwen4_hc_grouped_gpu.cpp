// SPDX-License-Identifier: Apache-2.0
// Usage: test_qwen4_hc_grouped_gpu ORIGINAL_KERNEL_DIR REBUILT_KERNEL_DIR
#include "../src/l0_runtime.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using xe2::L0Runtime;
using u16 = uint16_t;
using u32 = uint32_t;
std::mt19937 rng(193);
template <class T> struct Buf {
    L0Runtime& r;
    std::vector<T> host;
    size_t sz;
    void* ptr;
    Buf(L0Runtime& rt, int n) : r(rt), host(n), sz(n * sizeof(T)), ptr(rt.alloc_device(sz)) {}
    void up() {
        L0Runtime::DmaUnwindGuard guard(r);
        r.h2d(ptr, host.data(), sz);
        r.sync();
    }
    void clear() {
        std::fill(host.begin(), host.end(), T(112));
        up();
    }
    auto down() {
        L0Runtime::DmaUnwindGuard guard(r);
        r.d2h(host.data(), ptr, sz);
        r.sync();
        return host;
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { r.free_device(ptr, sz); }
};
} // namespace
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    L0Runtime rt(0);
    // Compare the original and candidate modules in the same context.
    ze_kernel_handle_t d[2], u[2], e[2], single[2], grouped[2], row[2];
    for (int i : {0, 1}) {
        auto hc = rt.load_module(argv[i + 1], "qwen4_i8_tiers_decode128");
        grouped[i] = rt.get_kernel(hc, "qwen4_i8_g128_decode");
        row[i] = rt.get_kernel(hc, "qwen4_i8_row_decode");
        d[i] = rt.get_kernel(hc, "qwen4_hc_down_w8g32_dec_sk4");
        single[i] = rt.get_kernel(hc, "qwen4_hc_up_w8g32_dec_fast_sk4_m1");
        u[i] = rt.get_kernel(hc, "qwen4_hc_up_w8g32_dec_fast_sk4_m8");
        e[i] = rt.get_kernel(rt.load_module(argv[i + 1], "qwen4_exl3_decode128"), "exl3_mul1_moe_dec_b8");
    }
    // The shared reduction changes the general row and grouped kernels even with M4 disabled.
    for (int K : {128, 384, 2048}) {
        constexpr int N = 144;
        Buf<u16> x(rt, 16 * K), y(rt, 16 * N + 64);
        Buf<u32> w(rt, N * K / 4);
        Buf<float> scales(rt, N * (K / 128));
        for (auto& v : w.host) v = rng();
        for (auto& v : x.host) v = (rng() & 0x8000u) | (0x3c00u + rng() % 1024u);
        for (auto& v : scales.host) v = (1u + rng() % 2048u) / 65536.0f;
        x.up();
        w.up();
        scales.up();
        for (auto* kernels : {row, grouped}) {
            for (int m = 1; m <= 16; ++m) {
                std::vector<u16> ref;
                for (int i : {0, 1}) {
                    y.clear();
                    rt.launch(kernels[i], N / 16, (m + 7) / 8, 1, 128, 1, 1,
                              x.ptr, w.ptr, scales.ptr, y.ptr, m, N, K);
                    rt.sync();
                    auto out = y.down();
                    if (!std::all_of(out.begin() + m * N, out.end(), [](u16 v) { return v == 112; }))
                        throw std::runtime_error("INT8 output guard overwritten");
                    if (i == 0) ref = out;
                    else if (out != ref) throw std::runtime_error("INT8 reduction mismatch");
                }
            }
        }
    }
    std::puts("PASS 96 INT8 reductions vs original pack");
    void* nil = nullptr;
    int cases = 0;
    for (int H : {2048, 2560}) {
        int R = H / 8, K = 4 * H;
        Buf<u16> x(rt, 8 * K), s(rt, K * R / 32), y(rt, 8 * H + 64);
        Buf<u32> w(rt, K * R / 4);
        Buf<float> part(rt, 4 * 8 * R + 64);
        for (auto& v : w.host)
            v = rng();
        for (auto& v : x.host)
            v = (rng() & 0x8000) | (0x3c00 + rng() % 1024);
        for (auto& v : s.host)
            v = 0x3980 + rng() % 512;
        w.up();
        x.up();
        s.up();
        for (int m = 2; m <= 8; ++m) {
            std::vector<float> p;
            std::vector<u16> q;
            for (int i : {0, 1}) {
                part.clear();
                y.clear();
                rt.launch(d[i], R / 4, 1, 1, 128, 1, 1, x.ptr, w.ptr, s.ptr, nil, part.ptr, nil, m, R, K, 0, nil);
                rt.sync();
                if (!i)
                    p = part.down();
                else if (p != part.down())
                    throw std::runtime_error("HC down: baseline mismatch");
                rt.launch(u[i], H / 32, 1, 1, 128, 1, 1, part.ptr, w.ptr, s.ptr, x.ptr, y.ptr, m, H, nil, nil, nil, R);
                rt.sync();
                if (!i)
                    q = y.down();
                else if (q != y.down())
                    throw std::runtime_error("baseline output mismatch");
                for (int row = 0; row < m; ++row) {
                    auto in = static_cast<u16*>(x.ptr) + row * K;
                    part.clear();
                    y.clear();
                    rt.launch(d[i], R / 4, 1, 1, 128, 1, 1, in, w.ptr, s.ptr, nil, part.ptr, nil, 1, R, K, 0, nil);
                    rt.sync();
                    auto vec = part.down();
                    for (int t = 0; t < 4; t++)
                        for (int j = 0; j < R; j++)
                            if (vec[t * 8 * R + j] != p[(t * 8 + row) * R + j])
                                throw std::runtime_error("HC down: serial mismatch");
                    rt.launch(single[i], H / 32, 1, 1, 128, 1, 1, part.ptr, w.ptr, s.ptr, in, y.ptr, H, nil, nil, nil,
                              R);
                    rt.sync();
                    auto out = y.down();
                    for (int j = 0; j < H; j++)
                        if (out[j] != q[row * H + j]) throw std::runtime_error("HC up: serial mismatch");
                }
            }
            ++cases;
        }
    }
    printf("PASS %d HC down/up cases\n", cases);
    // One group per expert. Exercise shared, staggered and random top-8 masks.
    Buf<u32> ids(rt, 32 * 8);
    int E = 16, N = 256, T = 8, gs = 16;
    for (int K : {768, 2048}) {
        Buf<u16> x(rt, 32 * T * K), s(rt, E * N), y(rt, 32 * T * N + 64);
        Buf<u32> w(rt, E * N * K / 8), g(rt, gs * 6);
        for (auto& v : w.host)
            v = rng();
        for (auto& v : x.host)
            v = (rng() & 0x8000) | (0x2a00 + rng() % 4096);
        for (auto& v : s.host)
            v = 0x2900 + rng() % 2048;
        w.up();
        x.up();
        s.up();
        for (int m = 1; m <= 32; ++m) {
            for (int variant : {0, 1, 2}) {
                std::fill(g.host.begin(), g.host.end(), 0);
                for (int j = 0; j < E; ++j)
                    g.host[j] = j;
                for (int row = 0; row < m; ++row) {
                    int first = variant == 0 ? 0 : variant == 1 ? row : rng() % 16;
                    for (int t = 0; t < T; ++t) {
                        int j = (first + t) % E;
                        ids.host[row * T + t] = j;
                        g.host[gs + j] |= 1u << row;
                        g.host[(2 + row / 8) * gs + j] |= u32(t) << (4 * (row % 8));
                    }
                }
                g.up();
                ids.up();
                std::vector<u16> q;
                for (int i : {0, 1}) {
                    y.clear();
                    rt.launch(e[i], N / 128, 1, gs, 512, 1, 1, x.ptr, w.ptr, s.ptr, y.ptr, nil, nil, nil, nil, nil,
                              g.ptr, m * T, N, K, E, T, gs, int(m > 16 ? 2 : m > 8), 1);
                    rt.sync();
                    if (!i)
                        q = y.down();
                    else if (q != y.down())
                        throw std::runtime_error("baseline output mismatch");
                    y.clear();
                    rt.launch(e[i], N / 128, 1, m * T, 512, 1, 1, x.ptr, w.ptr, s.ptr, y.ptr, nil, nil, nil, nil,
                              ids.ptr, nil, m * T, N, K, E, T, gs, int(m > 16 ? 2 : m > 8), 1);
                    rt.sync();
                    auto flat = y.down();
                    if (flat != q) {
                        std::fprintf(stderr, "MoE difference build=%d M=%d K=%d variant=%d\n", i, m, K, variant);
                        return 1;
                    }
                }
                ++cases;
            }
        }
    }
    printf("PASS %d total including grouped MoE through M=32\n", cases);
}
