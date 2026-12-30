// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Standalone N-GPU (default 2x B70) microbenchmark comparing:
//   (A) In-graph 64B-coalesced posted-P2P / Host-USM mailbox (`kernels/xe_p2p_mailbox.cl`:
//       `xe_p2p_push_bf16_64b` + `xe_p2p_poll_reduce_bf16_n`, zero host sync per layer)
//   (B) Host-barrier BCS / D2D copy + reduction baseline (~12-65 us per layer)
//   (C) Exact-associative INT32 Ring Reduce-Scatter + All-Gather (`xe_p2p_ring_rs_i32` +
//       `xe_p2p_ring_ag_i32`) across N = 2..8 GPUs
//
// Also verifies 0 ULP (ndiff = 0) bit-exact parity across all ranks against a deterministic
// ascending-rank CPU FP32->BF16 RNE oracle (and INT32 reference sum).
//
// Usage (Wave 3 GPU validation — DO NOT RUN while peer GPU jobs occupy /dev/dri/renderD*):
//   ./bench_p2p_mailbox_vs_bcs_gpu <kernel_dir> [--iters 2000] [--graph-layers 48]
//                                  [--M 1] [--H 2048] [--devs 0,1] [--host-usm]

#include "l0_runtime.hpp"
#include "tp_collective.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using xe2::L0Runtime;
using xe2::ze_check;

namespace {

inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

std::vector<int> parse_devs(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1))));
    return v[idx];
}

struct RankBuffers {
    L0Runtime* l0 = nullptr;
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t k_push = nullptr;
    ze_kernel_handle_t k_poll = nullptr;
    ze_kernel_handle_t k_rs = nullptr;
    ze_kernel_handle_t k_ag = nullptr;

    void* d_src = nullptr;
    void* d_dst = nullptr;
    void* d_mbox = nullptr;
    void* d_flags = nullptr;
    void* d_push_ep = nullptr;
    void* d_poll_ep = nullptr;
    void* d_err = nullptr;
    void* d_peer_mboxes = nullptr;
    void* d_peer_flags = nullptr;

    // BCS baseline staging buffer (peer copy destination).
    void* d_bcs_peer = nullptr;

    // INT32 ring buffers.
    void* d_i32_in = nullptr;
    void* d_i32_acc = nullptr;
    void* d_i32_mbox = nullptr;
    void* d_i32_flag = nullptr;
    void* d_i32_ep = nullptr;

    ~RankBuffers() {
        if (!l0) return;
        auto df = [&](void*& p) {
            if (p) {
                l0->free_device(p);
                p = nullptr;
            }
        };
        df(d_src);
        df(d_dst);
        df(d_mbox);
        df(d_flags);
        df(d_push_ep);
        df(d_poll_ep);
        df(d_err);
        df(d_peer_mboxes);
        df(d_peer_flags);
        df(d_bcs_peer);
        df(d_i32_in);
        df(d_i32_acc);
        df(d_i32_mbox);
        df(d_i32_flag);
        df(d_i32_ep);
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: %s <kernel_dir> [--iters 2000] [--graph-layers 48] [--M 1] [--H 2048] "
                     "[--devs 0,1] [--host-usm]\n",
                     argv[0]);
        return 2;
    }

    const std::string kernel_dir = argv[1];
    int iters = 2000;
    int graph_layers = 48;
    int M = 1;
    int H = 2048;
    bool force_host_usm = false;
    std::vector<int> devs = {0, 1};

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--graph-layers" && i + 1 < argc) graph_layers = std::atoi(argv[++i]);
        else if (a == "--M" && i + 1 < argc) M = std::atoi(argv[++i]);
        else if (a == "--H" && i + 1 < argc) H = std::atoi(argv[++i]);
        else if (a == "--devs" && i + 1 < argc) devs = parse_devs(argv[++i]);
        else if (a == "--host-usm") force_host_usm = true;
    }

    const int tp = static_cast<int>(devs.size());
    if (!xe2::tp_size_supported(tp) || tp < 2) {
        std::fprintf(stderr, "Fail-closed: benchmark requires 2..8 devices (got %d)\n", tp);
        return 1;
    }

    const auto lay = xe2::tp_mailbox_layout(tp, M, H, M * H);
    const size_t bf16_bytes = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(uint16_t);
    const size_t i32_bytes = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(int32_t);

    std::vector<std::unique_ptr<L0Runtime>> l0s(static_cast<size_t>(tp));
    for (int r = 0; r < tp; ++r) {
        ze_context_handle_t shared_ctx = (r == 0) ? nullptr : l0s[0]->context_;
        l0s[static_cast<size_t>(r)] = std::make_unique<L0Runtime>(devs[static_cast<size_t>(r)], shared_ctx);
        l0s[static_cast<size_t>(r)]->init_copy_engine(4u, true);
    }

    bool p2p_ok = !force_host_usm;
    for (int i = 0; i < tp && p2p_ok; ++i) {
        for (int j = 0; j < tp && p2p_ok; ++j) {
            if (i != j && !L0Runtime::can_access_peer(*l0s[static_cast<size_t>(i)], *l0s[static_cast<size_t>(j)])) {
                p2p_ok = false;
            }
        }
    }

    std::printf("[bench-p2p-mailbox] tp=%d M=%d H=%d bytes=%zu path=%s graph_layers=%d iters=%d\n",
                tp, M, H, bf16_bytes, p2p_ok ? "posted-P2P-VRAM" : "Host-USM-WC", graph_layers, iters);

    void* shared_host_mbox = nullptr;
    void* shared_host_flags = nullptr;
    if (!p2p_ok) {
        shared_host_mbox = l0s[0]->alloc_host_wc(static_cast<size_t>(lay.mailbox_bytes), 64);
        shared_host_flags = l0s[0]->alloc_host_uncached(static_cast<size_t>(lay.flag_bytes), 64);
        std::memset(shared_host_mbox, 0, static_cast<size_t>(lay.mailbox_bytes));
        std::memset(shared_host_flags, 0, static_cast<size_t>(lay.flag_bytes));
    }

    std::vector<RankBuffers> rb(static_cast<size_t>(tp));
    for (int r = 0; r < tp; ++r) {
        L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
        auto& b = rb[static_cast<size_t>(r)];
        b.l0 = &l0;
        b.mod = l0.load_module(kernel_dir, "xe_p2p_mailbox", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        b.k_push = l0.get_kernel(b.mod, "xe_p2p_push_bf16_64b");
        b.k_poll = l0.get_kernel(b.mod, "xe_p2p_poll_reduce_bf16_n");
        b.k_rs = l0.get_kernel(b.mod, "xe_p2p_ring_rs_i32");
        b.k_ag = l0.get_kernel(b.mod, "xe_p2p_ring_ag_i32");
        ze_check(zeKernelSetIndirectAccess(b.k_push,
                                           ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST),
                 "zeKernelSetIndirectAccess(xe_p2p_push_bf16_64b)");

        b.d_src = l0.alloc_device(bf16_bytes, 64);
        b.d_dst = l0.alloc_device(bf16_bytes, 64);
        b.d_mbox = l0.alloc_device_peer(static_cast<size_t>(lay.mailbox_bytes), 64);
        b.d_flags = l0.alloc_device_peer(static_cast<size_t>(lay.flag_bytes), 64);
        b.d_push_ep = l0.alloc_device(static_cast<size_t>(lay.epoch_bytes), 64);
        b.d_poll_ep = l0.alloc_device(static_cast<size_t>(lay.epoch_bytes), 64);
        b.d_err = l0.alloc_device(64, 64);
        b.d_peer_mboxes = l0.alloc_device(static_cast<size_t>(tp) * sizeof(uint64_t), 64);
        b.d_peer_flags = l0.alloc_device(static_cast<size_t>(tp) * sizeof(uint64_t), 64);
        b.d_bcs_peer = l0.alloc_device_peer(static_cast<size_t>(tp) * bf16_bytes, 64);

        b.d_i32_in = l0.alloc_device(i32_bytes, 64);
        b.d_i32_acc = l0.alloc_device(i32_bytes, 64);
        b.d_i32_mbox = l0.alloc_device_peer(static_cast<size_t>(lay.ring_mailbox_bytes), 64);
        b.d_i32_flag = l0.alloc_device_peer(128, 64);
        b.d_i32_ep = l0.alloc_device(static_cast<size_t>(lay.epoch_bytes), 64);

        l0.memset_zero(b.d_mbox, static_cast<size_t>(lay.mailbox_bytes));
        l0.memset_zero(b.d_flags, static_cast<size_t>(lay.flag_bytes));
        l0.memset_zero(b.d_push_ep, static_cast<size_t>(lay.epoch_bytes));
        l0.memset_zero(b.d_poll_ep, static_cast<size_t>(lay.epoch_bytes));
        l0.memset_zero(b.d_err, 64);
        l0.memset_zero(b.d_i32_acc, i32_bytes);
        l0.memset_zero(b.d_i32_mbox, static_cast<size_t>(lay.ring_mailbox_bytes));
        l0.memset_zero(b.d_i32_flag, 128);
        l0.memset_zero(b.d_i32_ep, static_cast<size_t>(lay.epoch_bytes));
        l0.sync();
    }

    // Populate peer pointer tables.
    std::vector<uint64_t> mbox_ptrs(static_cast<size_t>(tp), 0u);
    std::vector<uint64_t> flag_ptrs(static_cast<size_t>(tp), 0u);
    for (int r = 0; r < tp; ++r) {
        mbox_ptrs[static_cast<size_t>(r)] =
            reinterpret_cast<uint64_t>(p2p_ok ? rb[static_cast<size_t>(r)].d_mbox : shared_host_mbox);
        flag_ptrs[static_cast<size_t>(r)] =
            reinterpret_cast<uint64_t>(p2p_ok ? rb[static_cast<size_t>(r)].d_flags : shared_host_flags);
    }
    for (int r = 0; r < tp; ++r) {
        l0s[static_cast<size_t>(r)]->h2d(rb[static_cast<size_t>(r)].d_peer_mboxes, mbox_ptrs.data(),
                                         mbox_ptrs.size() * sizeof(uint64_t));
        l0s[static_cast<size_t>(r)]->h2d(rb[static_cast<size_t>(r)].d_peer_flags, flag_ptrs.data(),
                                         flag_ptrs.size() * sizeof(uint64_t));
        l0s[static_cast<size_t>(r)]->sync();
    }

    // Deterministic synthetic BF16 partials + golden ascending-rank FP32->BF16 RNE reference.
    std::mt19937 rng(0xB70C0DEu);
    std::uniform_real_distribution<float> fdist(-2.5f, 2.5f);
    std::vector<std::vector<uint16_t>> h_partials(static_cast<size_t>(tp),
                                                  std::vector<uint16_t>(static_cast<size_t>(M * H)));
    std::vector<uint16_t> h_golden(static_cast<size_t>(M * H), 0u);
    for (int r = 0; r < tp; ++r) {
        for (int i = 0; i < M * H; ++i) {
            h_partials[static_cast<size_t>(r)][static_cast<size_t>(i)] = f32_to_bf16_rne(fdist(rng));
        }
        l0s[static_cast<size_t>(r)]->h2d(rb[static_cast<size_t>(r)].d_src,
                                         h_partials[static_cast<size_t>(r)].data(), bf16_bytes);
        l0s[static_cast<size_t>(r)]->sync();
    }
    for (int i = 0; i < M * H; ++i) {
        float acc = 0.0f;
        for (int r = 0; r < tp; ++r) acc += bf16_to_f32(h_partials[static_cast<size_t>(r)][static_cast<size_t>(i)]);
        h_golden[static_cast<size_t>(i)] = f32_to_bf16_rne(acc);
    }

    // -------------------------------------------------------------------------
    // (A) Record and benchmark In-Graph 64B-Coalesced Mailbox (zero host sync!)
    // -------------------------------------------------------------------------
    const uint32_t lsz = 128u;
    const int posted_flag = p2p_ok ? 1 : 0;
    const int push_self = p2p_ok ? 0 : 1;
    const int read_self = p2p_ok ? 0 : 1;
    const int poll_mode = p2p_ok ? 0 : 1;

    std::vector<ze_command_list_handle_t> graphs(static_cast<size_t>(tp), nullptr);
    for (int r = 0; r < tp; ++r) {
        L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
        auto& b = rb[static_cast<size_t>(r)];
        void* my_mbox = p2p_ok ? b.d_mbox : shared_host_mbox;
        void* my_flags = p2p_ok ? b.d_flags : shared_host_flags;
        graphs[static_cast<size_t>(r)] = l0.begin_record();
        for (int layer = 0; layer < graph_layers; ++layer) {
            l0.launch(b.k_push, static_cast<uint32_t>(M), 1u, 1u, lsz, 1u, 1u,
                      b.d_src, b.d_peer_mboxes, b.d_peer_flags, b.d_push_ep,
                      r, tp, H, lay.slot_stride_u4, lay.row_stride_u4, lay.flag_stride_u32,
                      posted_flag, push_self);
            l0.launch(b.k_poll, static_cast<uint32_t>(M), 1u, 1u, lsz, 1u, 1u,
                      b.d_dst, b.d_src, my_mbox, my_flags, b.d_poll_ep, b.d_err,
                      r, tp, H, lay.slot_stride_u4, lay.row_stride_u4, lay.flag_stride_u32,
                      read_self, poll_mode);
        }
        l0.end_record(graphs[static_cast<size_t>(r)]);
    }

    auto run_graph_once = [&]() {
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r) {
            th.emplace_back([&, r]() {
                l0s[static_cast<size_t>(r)]->submit_recorded_async(graphs[static_cast<size_t>(r)]);
                l0s[static_cast<size_t>(r)]->sync_queue();
            });
        }
        for (auto& t : th) t.join();
    };

    // Warmup + correctness check (0 ULP parity across all ranks).
    run_graph_once();
    int total_bf16_diffs = 0;
    for (int r = 0; r < tp; ++r) {
        uint32_t err = 0u;
        l0s[static_cast<size_t>(r)]->d2h(&err, rb[static_cast<size_t>(r)].d_err, sizeof(err));
        std::vector<uint16_t> out(static_cast<size_t>(M * H));
        l0s[static_cast<size_t>(r)]->d2h(out.data(), rb[static_cast<size_t>(r)].d_dst, bf16_bytes);
        int diffs = 0;
        for (int i = 0; i < M * H; ++i) {
            if (out[static_cast<size_t>(i)] != h_golden[static_cast<size_t>(i)]) ++diffs;
        }
        std::printf("  [parity-bf16] rank=%d timeout_flag=%u ndiff=%d / %d\n", r, err, diffs, M * H);
        total_bf16_diffs += diffs + static_cast<int>(err);
    }

    const int graph_runs = std::max(5, iters / std::max(1, graph_layers));
    std::vector<double> mbox_us;
    mbox_us.reserve(static_cast<size_t>(graph_runs));
    for (int k = 0; k < graph_runs; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        run_graph_once();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        mbox_us.push_back(us / static_cast<double>(graph_layers));
    }

    // -------------------------------------------------------------------------
    // (B) Baseline: Host-Barrier BCS/D2D Peer Copy (per-layer host sync)
    // -------------------------------------------------------------------------
    const int bcs_runs = std::min(iters, 400);
    std::vector<double> bcs_us;
    bcs_us.reserve(static_cast<size_t>(bcs_runs));
    for (int k = 0; k < bcs_runs; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r) {
            th.emplace_back([&, r]() {
                L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
                for (int dst = 0; dst < tp; ++dst) {
                    if (dst == r) continue;
                    void* dst_ptr = p2p_ok
                                        ? static_cast<uint8_t*>(rb[static_cast<size_t>(dst)].d_bcs_peer) +
                                              static_cast<size_t>(r) * bf16_bytes
                                        : static_cast<uint8_t*>(shared_host_mbox) + static_cast<size_t>(r) * bf16_bytes;
                    if (l0.has_copy_engine()) {
                        l0.copy_bcs(dst_ptr, rb[static_cast<size_t>(r)].d_src, bf16_bytes, nullptr);
                        l0.sync_bcs();
                    } else {
                        l0.d2d(dst_ptr, rb[static_cast<size_t>(r)].d_src, bf16_bytes);
                        l0.sync();
                    }
                }
            });
        }
        for (auto& t : th) t.join();
        bcs_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }

    // -------------------------------------------------------------------------
    // (C) INT32 Ring Reduce-Scatter + All-Gather exactness check across N ranks
    // -------------------------------------------------------------------------
    int total_i32_diffs = 0;
    if (p2p_ok) {
        std::uniform_int_distribution<int32_t> idist(-100000, 100000);
        const int total_i32 = M * H;
        std::vector<std::vector<int32_t>> h_i32(static_cast<size_t>(tp), std::vector<int32_t>(static_cast<size_t>(total_i32)));
        std::vector<int32_t> h_i32_golden(static_cast<size_t>(total_i32), 0);
        for (int r = 0; r < tp; ++r) {
            for (int i = 0; i < total_i32; ++i) {
                h_i32[static_cast<size_t>(r)][static_cast<size_t>(i)] = idist(rng);
                h_i32_golden[static_cast<size_t>(i)] += h_i32[static_cast<size_t>(r)][static_cast<size_t>(i)];
            }
            l0s[static_cast<size_t>(r)]->h2d(rb[static_cast<size_t>(r)].d_i32_in,
                                             h_i32[static_cast<size_t>(r)].data(), i32_bytes);
            l0s[static_cast<size_t>(r)]->sync();
        }

        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r) {
            th.emplace_back([&, r]() {
                L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
                auto& b = rb[static_cast<size_t>(r)];
                const int next_r = (r + 1) % tp;
                auto& nb = rb[static_cast<size_t>(next_r)];
                for (int s = 0; s < tp - 1; ++s) {
                    const auto sr = xe2::tp_ring_chunk_range(total_i32, tp, (r - s + tp) % tp);
                    const auto rr = xe2::tp_ring_chunk_range(total_i32, tp, (r - s - 1 + tp) % tp);
                    l0.launch(b.k_rs, 4u, 1u, 1u, lsz, 1u, 1u,
                              b.d_i32_in, b.d_i32_acc, nb.d_i32_mbox, nb.d_i32_flag, b.d_i32_mbox, b.d_i32_flag,
                              b.d_i32_ep, b.d_err, sr.start, sr.count, rr.start, rr.count, s,
                              lay.ring_max_chunk_u4, 1, 0);
                }
                for (int s = 0; s < tp - 1; ++s) {
                    const auto sr = xe2::tp_ring_chunk_range(total_i32, tp, (r + 1 - s + tp) % tp);
                    const auto rr = xe2::tp_ring_chunk_range(total_i32, tp, (r - s + tp) % tp);
                    l0.launch(b.k_ag, 4u, 1u, 1u, lsz, 1u, 1u,
                              b.d_i32_acc, nb.d_i32_mbox, nb.d_i32_flag, b.d_i32_mbox, b.d_i32_flag,
                              b.d_i32_ep, b.d_err, sr.start, sr.count, rr.start, rr.count,
                              lay.ring_max_chunk_u4, 1, 0);
                }
                l0.sync();
            });
        }
        for (auto& t : th) t.join();

        for (int r = 0; r < tp; ++r) {
            std::vector<int32_t> out(static_cast<size_t>(total_i32));
            l0s[static_cast<size_t>(r)]->d2h(out.data(), rb[static_cast<size_t>(r)].d_i32_acc, i32_bytes);
            int diffs = 0;
            for (int i = 0; i < total_i32; ++i) {
                if (out[static_cast<size_t>(i)] != h_i32_golden[static_cast<size_t>(i)]) ++diffs;
            }
            std::printf("  [parity-i32-ring] rank=%d ndiff=%d / %d\n", r, diffs, total_i32);
            total_i32_diffs += diffs;
        }
    }

    const double mbox_p50 = percentile(mbox_us, 0.50);
    const double mbox_p95 = percentile(mbox_us, 0.95);
    const double bcs_p50 = percentile(bcs_us, 0.50);
    const double bcs_p95 = percentile(bcs_us, 0.95);
    std::printf("\n=== RESULTS (tp=%d, M=%d, H=%d, %zu B) ===\n", tp, M, H, bf16_bytes);
    std::printf("  In-graph 64B mailbox : p50 = %6.2f us | p95 = %6.2f us\n", mbox_p50, mbox_p95);
    std::printf("  Host-barrier BCS/D2D : p50 = %6.2f us | p95 = %6.2f us\n", bcs_p50, bcs_p95);
    if (mbox_p50 > 0.0) {
        std::printf("  Speedup (BCS / Mbox) : %6.2fx\n", bcs_p50 / mbox_p50);
    }

    for (int r = 0; r < tp; ++r) {
        if (graphs[static_cast<size_t>(r)]) l0s[static_cast<size_t>(r)]->destroy_recorded(graphs[static_cast<size_t>(r)]);
    }
    if (shared_host_mbox) l0s[0]->free_host(shared_host_mbox);
    if (shared_host_flags) l0s[0]->free_host(shared_host_flags);

    return (total_bf16_diffs == 0 && total_i32_diffs == 0) ? 0 : 1;
}
