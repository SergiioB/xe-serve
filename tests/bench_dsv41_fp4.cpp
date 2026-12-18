// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Differential test and paired microbenchmark of DeepSeek MXFP4 x FP8.
// The numbers are synchronized microseconds per six-expert projection,
// alternating AB / BA order, with output columns always A then B.
// Edge cases include every finite E4M3 code, all E2M1 nibbles, E8M0 codes
// 0..254 and partial K-block and routing tiles.
// g++ -std=c++20 -O2 -Isrc tests/bench_dsv41_fp4.cpp src/l0_runtime.cpp -lze_loader -pthread -o build/bench_fp4
// build/bench_fp4 SEED KERNEL_DIR_A KERNEL_DIR_B
#include "../src/l0_runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;
using Clock = std::chrono::steady_clock;

struct Pair {
    ze_kernel_handle_t moe, dense;
};

struct Arena {
    L0Runtime& rt;
    std::vector<std::pair<void*, size_t>> bufs;

    template<class T>
    void* upload(const std::vector<T>& data) {
        const size_t n = data.size() * sizeof(T);
        void* p = rt.alloc_device(n, 256);
        bufs.emplace_back(p, n);
        rt.h2d(p, data.data(), n);
        rt.sync();
        return p;
    }

    ~Arena() {
        for (auto [ptr, n] : bufs) rt.free_device(ptr, n);
    }
};

static void run(L0Runtime& rt, const std::vector<Pair>& kernels, std::mt19937& rng,
                int N, int K, int slots, int rows, int rounds) {
    const int M = rows * slots;
    const size_t codes = size_t(N) * K / 2, scales = codes / 16;
    const uint64_t woff = 256, soff = (woff + codes + 255) & ~255ull;
    const uint64_t stride = (soff + scales + 255) & ~255ull;
    std::vector<uint8_t> x(size_t(M) * K), xs(x.size() / 32), w(slots * stride);
    std::vector<int> tiles, ids;
    const bool edge = !rounds;
    for (int s = 0; s < slots; ++s) {
        tiles.insert(tiles.end(), {s, s * rows, rows});
        // The first projection gathers from shared token rows. Down reads each routed row.
        for (int i = 0; i < rows; ++i) ids.push_back(K == 5120 ? i : s * rows + i);
        for (size_t i = 0; i < codes; ++i) w[s * stride + woff + i] = edge ? i & 255 : rng();
        for (size_t i = 0; i < scales; ++i)
            w[s * stride + soff + i] = edge ? i % 255 : 113 + rng() % 11;
    }
    if (edge) std::shuffle(ids.begin(), ids.end(), rng);
    for (size_t i = 0; i < x.size(); ++i) {
        uint8_t c = edge ? i & 255 : rng();
        if ((c & 127) == 127) --c; // exclude E4M3FN NaN
        x[i] = c;
    }
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = edge ? i % 255 : 116 + rng() % 6;

    Arena arena{rt, {}};
    void *dx = arena.upload(x), *ds = arena.upload(xs), *dw = arena.upload(w);
    void *dt = arena.upload(tiles), *di = arena.upload(ids);
    std::vector<uint16_t> y(size_t(M) * N), expected(y.size());
    void* dy = arena.upload(y);
    auto dispatch = [&](int j) {
        rt.launch(kernels[j].moe, N, slots, 1, 16, 1, 1, dx, ds, dw, dt, di, dy, N, K, stride, woff, soff);
    };
    // Poison the buffer independently before each dispatch to catch missed stores.
    const int count = (int)kernels.size();
    for (int dense = 0; dense <= (int)edge; ++dense) {
        for (int j = 0; j < count; ++j) {
            std::fill(y.begin(), y.end(), 0xcafe + j);
            rt.h2d(dy, y.data(), y.size() * 2);
            rt.sync();
            if (dense) {
                rt.launch(kernels[j].dense, N, (M+7)/8, 1, 16, 1, 1, dx, ds,
                          (uint8_t*)dw + woff, (uint8_t*)dw + soff, dy, M, N, K);
            } else {
                dispatch(j);
            }
            rt.sync();
            rt.d2h(y.data(), dy, y.size() * 2);
            rt.sync();
            if (!edge && std::any_of(y.begin(), y.end(), [](uint16_t v) { return (v & 0x7f80) == 0x7f80; }))
                throw std::runtime_error("non-finite BF16 output on benchmark case");
            if (!j) expected = y;
            if (expected != y) throw std::runtime_error("output differs on variant " + std::to_string(j));
        }
    }
    if (!rounds) return;
    std::printf("N=%d K=%d slots=%d rows=%d\n", N, K, slots, rows);
    // Recover GPU clocks after generating each set of host inputs.
    const auto warm = Clock::now();
    do {
        for (int j = 0; j < count; ++j) dispatch(j);
        rt.sync();
    } while (Clock::now() - warm < std::chrono::milliseconds(100));
    std::vector<double> us(count);
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < count; ++i) {
            int j = r % 2 ? count - 1 - i : i;
            auto start = Clock::now();
            dispatch(j);
            rt.sync();
            us[j] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }
        for (int j = 0; j < count; ++j) std::printf("%s%.3f", j ? " " : "", us[j]);
        std::puts("");
    }
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    L0Runtime rt(0);
    std::mt19937 rng(std::stoul(argv[1]));
    std::printf("seed=%s\n", argv[1]);
    // Compare the actual dispatch first, then isolate the code change
    // holding the register budget fixed. Dense calls are correctness-only.
    for (std::string stem : {"dispatch", "deepseek_v41_ops", "deepseek_v41_ops_decode128"}) {
        std::printf("module=%s\n", stem.c_str());
        std::vector<Pair> kernels;
        for (int i = 2; i < argc; ++i) {
            auto name = stem == "dispatch" ? (i == 2 ? "deepseek_v41_ops" : "deepseek_v41_ops_decode128") : stem;
            auto mod = rt.load_module(argv[i], name);
            kernels.push_back({rt.get_kernel(mod, "dsv41_moe_fp4_linear"), rt.get_kernel(mod, "dsv41_fp4_linear")});
        }
        for (int k : {32, 224, 256, 288, 544}) {
            for (int rows = 1; rows <= 8; ++rows) run(rt, kernels, rng, 37, k, 3, rows, 0);
        }
        for (int rows : {1, 4, 8}) {
            run(rt, kernels, rng, 2304, 5120, 6, rows, 32);
            run(rt, kernels, rng, 5120, 2304, 6, rows, 32);
        }
    }
    std::puts("PASS");
}
