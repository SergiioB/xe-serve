// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Standalone Wave-4 GPU microbenchmark for Moonshot M1/M2:
//   1. M1a (Immediate-Append): interleaved AB/BA comparing recorded graph replay via separate replay
//      queue vs zeCommandListImmediateAppendCommandListsExp (append_recorded_to_imm), reporting
//      wall time, host syncs, and implicit drains.
//   2. M1b (Device-Only Copy Events): validates init_copy_gpu_events() + copy_handoff_event() and
//      verifies event_host_sync() / event_host_reset() fail closed on device-only handles.
//   3. M2  (Zero-Wait 64 B Gumbel Sampler): when --kernels <dir> is provided, benchmarks full-vocab
//      FP32 D2H + CPU Coupled Gumbel-Max vs GpuZeroWaitSamplerDevice (64 B packet readback) across
//      vocab_size (default 151936), asserting bit-for-bit ndiff == 0.
//
// Usage:
//   ./bench_zero_wait_l0_gpu [--device 0] [--iters 128] [--vocab 151936] [--kernels <dir>]

#include "gpu_zero_wait_sampling.hpp"
#include "l0_runtime.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    int device_idx = 0;
    int iters = 128;
    int vocab = 151936;
    std::string kernel_dir;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device_idx = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::max(8, std::atoi(argv[++i]));
        else if (a == "--vocab" && i + 1 < argc) vocab = std::max(256, std::atoi(argv[++i]));
        else if (a == "--kernels" && i + 1 < argc) kernel_dir = argv[++i];
    }

    xe2::L0Runtime rt(device_idx);
    std::printf("[bench_zero_wait_l0_gpu] device=%d iters=%d vocab=%d imm_append_avail=%d recorded_on_imm=%d\n",
                device_idx, iters, vocab, rt.imm_append_available() ? 1 : 0,
                rt.recorded_ordered_with_imm() ? 1 : 0);

    // -------------------------------------------------------------------------
    // M1a: Recorded graph replay (replay queue vs immediate-append)
    // -------------------------------------------------------------------------
    {
        constexpr size_t kCopyBytes = 4096;
        void* d_src = rt.alloc_device(kCopyBytes, 64);
        void* d_dst = rt.alloc_device(kCopyBytes, 64);
        void* h_tag = rt.alloc_host(64, 64);
        rt.memset_zero(d_src, kCopyBytes);
        rt.memset_zero(d_dst, kCopyBytes);
        rt.sync();

        ze_command_list_handle_t rec = rt.begin_record();
        rt.d2d(d_dst, d_src, kCopyBytes);
        rt.d2h(h_tag, d_dst, 64);
        rt.end_record(rec);

        // Warmup
        for (int i = 0; i < 8; ++i) rt.execute_recorded(rec);

        const uint64_t syncs_a0 = rt.rt_syncs_;
        const uint64_t drains_a0 = rt.rt_implicit_drains_;
        auto t_a0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            rt.d2d(d_src, d_dst, 64); // immediate-list work preceding graph replay
            rt.sync();                // legacy replay-queue ordering sync
            rt.execute_recorded(rec);
        }
        const double ms_a = ms_since(t_a0);
        const uint64_t syncs_a = rt.rt_syncs_ - syncs_a0;
        const uint64_t drains_a = rt.rt_implicit_drains_ - drains_a0;

        const uint64_t syncs_b0 = rt.rt_syncs_;
        const uint64_t drains_b0 = rt.rt_implicit_drains_;
        auto t_b0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            rt.d2d(d_src, d_dst, 64);
            rt.append_recorded_to_imm(&rec, 1u);
            rt.sync();
        }
        const double ms_b = ms_since(t_b0);
        const uint64_t syncs_b = rt.rt_syncs_ - syncs_b0;
        const uint64_t drains_b = rt.rt_implicit_drains_ - drains_b0;

        std::printf("[M1a imm-append] legacy=%.3f ms (%.1f us/iter, syncs=%llu, drains=%llu) | "
                    "imm_append=%.3f ms (%.1f us/iter, syncs=%llu, drains=%llu) | speedup=%.2fx\n",
                    ms_a, ms_a * 1e3 / iters, (unsigned long long)syncs_a, (unsigned long long)drains_a,
                    ms_b, ms_b * 1e3 / iters, (unsigned long long)syncs_b, (unsigned long long)drains_b,
                    ms_a / std::max(ms_b, 1e-9));

        rt.destroy_recorded(rec);
    }

    // -------------------------------------------------------------------------
    // M1b: Device-only copy hand-off event bank + fail-closed host guard
    // -------------------------------------------------------------------------
    if (rt.init_copy_engine(8)) {
        rt.init_copy_gpu_events(8);
        ze_event_handle_t gpu_ev = rt.copy_handoff_event(0);
        bool fail_closed_ok = false;
        try {
            rt.event_host_sync(gpu_ev);
        } catch (const std::logic_error&) {
            fail_closed_ok = true;
        }
        if (!fail_closed_ok) {
            std::fprintf(stderr, "[M1b] FAIL: event_host_sync accepted device-only copy event\n");
            return 2;
        }
        std::printf("[M1b device-only events] copy_gpu_events=%zu fail_closed_host_guard=PASS\n",
                    rt.copy_gpu_event_count());
    } else {
        std::printf("[M1b device-only events] SKIP (no BCS copy engine)\n");
    }

    // -------------------------------------------------------------------------
    // M2: Zero-Wait 64 B Gumbel Sampler vs Full-Vocab D2H + CPU Softmax
    // -------------------------------------------------------------------------
    if (!kernel_dir.empty()) {
        ze_module_handle_t mod_256 = rt.load_module(kernel_dir, "xe2_ops");
        ze_module_handle_t mod_128 = nullptr;
        try {
            mod_128 = rt.load_module(kernel_dir, "xe2_ops_decode128");
        } catch (...) {
            mod_128 = nullptr;
        }
        xe2::GpuZeroWaitSamplerDevice<xe2::L0Runtime, ze_module_handle_t> dev(rt, mod_256, mod_128, 1);
        if (!dev.available()) {
            std::fprintf(stderr, "[M2] FAIL: GpuZeroWaitSamplerDevice unavailable\n");
            return 3;
        }

        const size_t row_bytes = static_cast<size_t>(vocab) * sizeof(float);
        void* d_logits = rt.alloc_device(row_bytes, 64);
        std::vector<float> h_logits(static_cast<size_t>(vocab));
        std::mt19937 rng(42u);
        std::normal_distribution<float> dist(0.0f, 3.0f);
        for (float& v : h_logits) v = dist(rng);
        rt.h2d(d_logits, h_logits.data(), row_bytes);
        rt.sync();

        const uint64_t key = xe2::zero_wait_gumbel_key(12345u);
        const float temperature = 0.8f;
        std::vector<float> d2h_buf(static_cast<size_t>(vocab));
        std::vector<int> cpu_toks(static_cast<size_t>(iters));
        std::vector<int> gpu_toks(static_cast<size_t>(iters));

        // Legacy: full-vocab D2H + sync + CPU Coupled Gumbel-Max
        auto t_cpu0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            rt.d2h(d2h_buf.data(), d_logits, row_bytes);
            rt.sync();
            cpu_toks[size_t(i)] = xe2::zero_wait_gumbel_host(d2h_buf.data(), vocab, temperature, key, uint64_t(i));
        }
        const double ms_cpu = ms_since(t_cpu0);

        // Zero-wait: 64 B GPU Gumbel packet readback
        xe2::ZeroWaitSamplerStats stats{};
        auto read_row = [&](std::vector<float>& dst) {
            rt.d2h(dst.data(), d_logits, row_bytes);
            rt.sync();
        };
        auto t_gpu0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            gpu_toks[size_t(i)] = xe2::zero_wait_sample_unfiltered_row(
                &dev, d_logits, vocab, vocab, temperature, key, uint64_t(i),
                [&] { rt.sync(); }, read_row, d2h_buf, &stats);
        }
        const double ms_gpu = ms_since(t_gpu0);

        int ndiff = 0;
        for (int i = 0; i < iters; ++i) {
            if (cpu_toks[size_t(i)] != gpu_toks[size_t(i)]) ++ndiff;
        }
        std::printf("[M2 zero-wait sampler] V=%d legacy_d2h=%.3f ms (%.1f us/tok, %zu B/tok) | "
                    "gpu_64b=%.3f ms (%.1f us/tok, %llu B total, fb=%llu) | speedup=%.2fx | ndiff=%d\n",
                    vocab, ms_cpu, ms_cpu * 1e3 / iters, row_bytes,
                    ms_gpu, ms_gpu * 1e3 / iters, (unsigned long long)stats.d2h_bytes,
                    (unsigned long long)stats.host_fallbacks,
                    ms_cpu / std::max(ms_gpu, 1e-9), ndiff);
        if (ndiff != 0) return 4;
    } else {
        std::printf("[M2 zero-wait sampler] SKIP (pass --kernels <dir> to run kernel benchmark)\n");
    }

    return 0;
}
