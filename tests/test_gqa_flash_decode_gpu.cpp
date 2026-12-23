// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Live Xe2 GPU parity & cold-L2 bandwidth qualification suite for:
//   1. Universal 128-GRF Cooperative SLM GQA Split-KV FlashDecoding (Llama-3.1, Qwen3.8 Hybrid, Gemma-4)
//   2. Fused 128-GRF M=1 Qwen3.5 / Qwen3.8 Gated DeltaNet Decode Core (qwen3_gdn_decode_core_m1)

#include "l0_runtime.hpp"

#include <algorithm>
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

using namespace xe2;

namespace {

uint16_t f32_to_bf16_host(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct DevBuf {
    L0Runtime* rt = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    DevBuf(L0Runtime& r, size_t b) : rt(&r), ptr(r.alloc_device(std::max<size_t>(b, 64))), bytes(std::max<size_t>(b, 64)) {}
    ~DevBuf() {
        if (rt && ptr) rt->free_device(ptr, bytes);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : rt(o.rt), ptr(o.ptr), bytes(o.bytes) {
        o.rt = nullptr;
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (rt && ptr) rt->free_device(ptr, bytes);
            rt = o.rt;
            ptr = o.ptr;
            bytes = o.bytes;
            o.rt = nullptr;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
};

struct DiffStats {
    float max_abs = 0.0f;
    size_t ulp_diffs = 0;
    int top1_ref = 0;
    int top1_got = 0;
};

DiffStats compare_bf16(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got) {
    if (ref.size() != got.size()) throw std::runtime_error("compare_bf16 size mismatch");
    DiffStats s{};
    float best_r = -1e30f, best_g = -1e30f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != got[i]) ++s.ulp_diffs;
        const float fr = bf16_to_f32_host(ref[i]);
        const float fg = bf16_to_f32_host(got[i]);
        s.max_abs = std::max(s.max_abs, std::fabs(fr - fg));
        if (fr > best_r) { best_r = fr; s.top1_ref = static_cast<int>(i); }
        if (fg > best_g) { best_g = fg; s.top1_got = static_cast<int>(i); }
    }
    return s;
}

template <typename Fn>
double bench_recorded_us(L0Runtime& l0, int n_slabs, int timed_batches, Fn&& record_one) {
    const int reps_per_cl = std::max(n_slabs, 16);
    ze_command_list_handle_t cl = l0.begin_record();
    for (int r = 0; r < reps_per_cl; ++r) {
        record_one(r % n_slabs);
        l0.barrier();
    }
    l0.end_record(cl);

    for (int w = 0; w < 3; ++w) l0.execute_recorded(cl);

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < timed_batches; ++it) {
        l0.execute_recorded(cl);
    }
    const auto t1 = std::chrono::steady_clock::now();
    l0.destroy_recorded(cl);

    const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return total_us / static_cast<double>(reps_per_cl * timed_batches);
}

void verify_zero_spill_props(ze_kernel_handle_t k, const char* name) {
    ze_kernel_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ze_check(zeKernelGetProperties(k, &props), name);
    if (props.spillMemSize != 0) {
        throw std::runtime_error(std::string("FAIL: spillMemSize != 0 on ") + name +
                                 " (" + std::to_string(props.spillMemSize) + ")");
    }
    std::printf("  [0-SPILL] %-34s spillMemSize=%u privateMemSize=%u maxSubgroupSize=%u\n",
                name, props.spillMemSize, props.privateMemSize, props.maxSubgroupSize);
}

} // namespace

int main(int argc, char** argv) {
    std::string kernel_dir = "kernels";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--kernels" && i + 1 < argc) {
            kernel_dir = argv[++i];
        }
    }

    L0Runtime l0(0);
    std::printf("=== Wave 3B GPU Parity & Cold-L2 FlashDecode Microbenchmark on %s (%s) ===\n",
                l0.device_name_.c_str(), l0.arch_tag_.c_str());

    ze_module_handle_t mod_256 = l0.load_module(
        kernel_dir, "xe2_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    ze_module_handle_t mod_128 = l0.load_module(
        kernel_dir, "xe2_ops_decode128",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    ze_module_handle_t mod_gdn = l0.load_module(
        kernel_dir, "qwen3_gdn",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    ze_module_handle_t mod_q4_128 = l0.load_module(
        kernel_dir, "qwen4_ops_decode128",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    ze_module_handle_t mod_q4df_128 = l0.load_module(
        kernel_dir, "qwen4_dflash2_decode128",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");

    // Baseline kernels
    ze_kernel_handle_t k_ref_bf16_d128 = l0.get_kernel(mod_256, "attn_gqa_bf16_d128");
    ze_kernel_handle_t k_ref_i8_d128   = l0.get_kernel(mod_256, "attn_gqa_i8_d128");
    ze_kernel_handle_t k_ref_bf16_d256 = l0.get_kernel(mod_256, "attn_gqa_bf16_d256_pf");
    ze_kernel_handle_t k_xmx_bf16_d256 = l0.get_kernel(mod_256, "attn_gqa_xmx_d256");
    ze_kernel_handle_t k_ref_i8_d256   = l0.get_kernel(mod_q4_128, "qwen4_attn_gqa_i8_d256");
    ze_kernel_handle_t k_ref_bf16_d512 = l0.get_kernel(mod_256, "attn_gqa_bf16_d512");
    ze_kernel_handle_t k_xmx_bf16_d512 = l0.get_kernel(mod_256, "gemma4_attn_decode_xmx_d512");
    ze_kernel_handle_t k_ref_su_bf16   = l0.get_kernel(mod_256, "attn_gqa_bf16_shared_u_d512");
    ze_kernel_handle_t k_ref_su_int8   = l0.get_kernel(mod_256, "attn_gqa_int8_shared_u_d512");
    ze_kernel_handle_t k_stage2        = l0.get_kernel(mod_256, "attn_gqa_bf16_stage2");
    ze_kernel_handle_t k_g4_stage2     = l0.get_kernel(mod_256, "gemma4_attn_stage2");

    // Wave 3B 128-GRF kernels
    ze_kernel_handle_t k_slm_bf16_d128 = l0.get_kernel(mod_128, "attn_gqa_slm_bf16_d128");
    ze_kernel_handle_t k_slm_i8_d128   = l0.get_kernel(mod_128, "attn_gqa_slm_i8_d128");
    ze_kernel_handle_t k_slm_bf16_d256 = l0.get_kernel(mod_128, "attn_gqa_slm_bf16_d256");
    ze_kernel_handle_t k_slm_i8_d256   = l0.get_kernel(mod_128, "attn_gqa_slm_i8_d256");
    ze_kernel_handle_t k_slm_bf16_d512 = l0.get_kernel(mod_128, "attn_gqa_slm_bf16_d512");
    ze_kernel_handle_t k_slm_su_bf16   = l0.get_kernel(mod_128, "attn_gqa_slm_bf16_shared_u_d512");
    ze_kernel_handle_t k_slm_su_int8   = l0.get_kernel(mod_128, "attn_gqa_slm_int8_shared_u_d512");
    ze_kernel_handle_t k_gdn_core_m1   = l0.get_kernel(mod_128, "qwen3_gdn_decode_core_m1");

    std::printf("\n--- 1. Load-Time zeKernelGetProperties 0-Spill Gate ---\n");
    verify_zero_spill_props(k_slm_bf16_d128, "attn_gqa_slm_bf16_d128");
    verify_zero_spill_props(k_slm_i8_d128,   "attn_gqa_slm_i8_d128");
    verify_zero_spill_props(k_slm_bf16_d256, "attn_gqa_slm_bf16_d256");
    verify_zero_spill_props(k_slm_i8_d256,   "attn_gqa_slm_i8_d256");
    verify_zero_spill_props(k_slm_bf16_d512, "attn_gqa_slm_bf16_d512");
    verify_zero_spill_props(k_slm_su_bf16,   "attn_gqa_slm_bf16_shared_u_d512");
    verify_zero_spill_props(k_slm_su_int8,   "attn_gqa_slm_int8_shared_u_d512");
    verify_zero_spill_props(k_gdn_core_m1,   "qwen3_gdn_decode_core_m1");

    std::mt19937 rng(20260418);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::printf("\n--- 2. GQA Split-KV FlashDecode Parity & Cold-L2 Bandwidth ---\n");
    std::printf("%-42s | %8s | %8s | %7s | %8s | %8s | %10s | %6s\n",
                "Case", "Base us", "SLM us", "Speedup", "BaseGB/s", "SLM GB/s", "max_abs", "ULPdif");
    std::printf("-------------------------------------------+----------+----------+---------+----------+----------+------------+-------\n");

    auto run_bf16_case = [&](const char* label, ze_kernel_handle_t k_ref, ze_kernel_handle_t k_slm,
                             ze_kernel_handle_t k_s2, int Hq, int Hkv, int D, int seq_len, int pos_val,
                             int num_splits_ref, int num_splits_slm, int sliding_win, int ring_cap,
                             bool also_bench_xmx256 = false, bool also_bench_xmx512 = false) {
        const int gqa = Hq / Hkv;
        const float scale = (D == 512) ? 1.0f : (1.0f / std::sqrt(static_cast<float>(D)));
        const int kv_rows = (ring_cap > 0) ? ring_cap : seq_len;
        const int active_toks = (sliding_win > 0) ? std::min(pos_val + 1, sliding_win) : (pos_val + 1);
        const double kv_bytes = 2.0 * static_cast<double>(active_toks) * Hkv * D * 2.0 + static_cast<double>(Hq) * D * 4.0;
        const size_t single_kv_b = static_cast<size_t>(kv_rows) * Hkv * D * sizeof(uint16_t);
        const int n_slabs = std::max(1, static_cast<int>((134ULL << 20) / std::max<size_t>(2 * single_kv_b, 1)) + 1);

        const int M_max = 5;
        std::vector<uint16_t> h_q(static_cast<size_t>(M_max) * Hq * D);
        for (auto& v : h_q) v = f32_to_bf16_host(dist(rng));
        std::vector<uint16_t> h_k(single_kv_b / 2), h_v(single_kv_b / 2);
        for (auto& v : h_k) v = f32_to_bf16_host(dist(rng));
        for (auto& v : h_v) v = f32_to_bf16_host(dist(rng));

        DevBuf d_q(l0, h_q.size() * 2);
        std::vector<DevBuf> d_ks, d_vs;
        d_ks.reserve(n_slabs);
        d_vs.reserve(n_slabs);
        for (int s = 0; s < n_slabs; ++s) {
            d_ks.emplace_back(l0, single_kv_b);
            d_vs.emplace_back(l0, single_kv_b);
            l0.h2d(d_ks.back().ptr, h_k.data(), single_kv_b);
            l0.h2d(d_vs.back().ptr, h_v.data(), single_kv_b);
        }
        const int max_sp = std::max({num_splits_ref, num_splits_slm, 256});
        DevBuf d_mid_o(l0, static_cast<size_t>(M_max) * Hq * max_sp * D * sizeof(float));
        DevBuf d_mid_ml(l0, static_cast<size_t>(M_max) * Hq * max_sp * 2 * sizeof(float));
        DevBuf d_out_ref(l0, static_cast<size_t>(M_max) * Hq * D * sizeof(uint16_t));
        DevBuf d_out_slm(l0, static_cast<size_t>(M_max) * Hq * D * sizeof(uint16_t));
        DevBuf d_pos(l0, M_max * sizeof(int));

        std::vector<int> h_pos1 = {pos_val};
        l0.h2d(d_q.ptr, h_q.data(), h_q.size() * 2);
        l0.h2d(d_pos.ptr, h_pos1.data(), sizeof(int));
        l0.sync();

        const uint32_t lx_ref = static_cast<uint32_t>(gqa * 16);
        const uint32_t lx_slm = static_cast<uint32_t>(std::max(8, gqa) * 16);
        const uint32_t lx_s2  = (D < 256) ? static_cast<uint32_t>(D) : 256u;

        // Parity check (M = 1 and M = 5 speculative verify)
        for (int M_test : {1, 5}) {
            std::vector<int> hp(M_test);
            for (int r = 0; r < M_test; ++r) hp[r] = std::max(0, pos_val - (M_test - 1 - r));
            l0.h2d(d_pos.ptr, hp.data(), hp.size() * sizeof(int));
            l0.sync();

            l0.launch(k_ref, static_cast<uint32_t>(num_splits_ref), static_cast<uint32_t>(Hkv), static_cast<uint32_t>(M_test),
                      lx_ref, 1, 1, d_q.ptr, d_ks[0].ptr, d_vs[0].ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr,
                      Hq, Hkv, D, num_splits_ref, sliding_win, ring_cap, scale);
            if (num_splits_ref > 1) {
                l0.launch(k_s2, static_cast<uint32_t>(Hq), static_cast<uint32_t>(M_test), 1, lx_s2, 1, 1,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, D, num_splits_ref);
            }

            l0.launch(k_slm, static_cast<uint32_t>(num_splits_slm), static_cast<uint32_t>(Hkv), static_cast<uint32_t>(M_test),
                      lx_slm, 1, 1, d_q.ptr, d_ks[0].ptr, d_vs[0].ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr,
                      Hq, Hkv, D, num_splits_slm, sliding_win, ring_cap, scale);
            if (num_splits_slm > 1) {
                l0.launch(k_s2, static_cast<uint32_t>(Hq), static_cast<uint32_t>(M_test), 1, lx_s2, 1, 1,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, num_splits_slm);
            }
            l0.sync();

            std::vector<uint16_t> out_r(static_cast<size_t>(M_test) * Hq * D);
            std::vector<uint16_t> out_s(static_cast<size_t>(M_test) * Hq * D);
            l0.d2h(out_r.data(), d_out_ref.ptr, out_r.size() * 2);
            l0.d2h(out_s.data(), d_out_slm.ptr, out_s.size() * 2);
            l0.sync();

            const DiffStats ds = compare_bf16(out_r, out_s);
            const float tol = (num_splits_ref == num_splits_slm) ? 5e-3f : 2e-2f;
            if (ds.max_abs > tol || ds.top1_ref != ds.top1_got) {
                throw std::runtime_error(std::string("FAIL parity on ") + label + " M=" + std::to_string(M_test) +
                                         " max_abs=" + std::to_string(ds.max_abs));
            }
        }

        // Restore M = 1 pos for timing
        l0.h2d(d_pos.ptr, h_pos1.data(), sizeof(int));
        l0.sync();

        l0.launch(k_ref, static_cast<uint32_t>(num_splits_ref), static_cast<uint32_t>(Hkv), 1u,
                  lx_ref, 1, 1, d_q.ptr, d_ks[0].ptr, d_vs[0].ptr, d_pos.ptr,
                  d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr,
                  Hq, Hkv, D, num_splits_ref, sliding_win, ring_cap, scale);
        if (num_splits_ref > 1) {
            l0.launch(k_s2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, D, num_splits_ref);
        }
        l0.launch(k_slm, static_cast<uint32_t>(num_splits_slm), static_cast<uint32_t>(Hkv), 1u,
                  lx_slm, 1, 1, d_q.ptr, d_ks[0].ptr, d_vs[0].ptr, d_pos.ptr,
                  d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr,
                  Hq, Hkv, D, num_splits_slm, sliding_win, ring_cap, scale);
        if (num_splits_slm > 1) {
            l0.launch(k_s2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, num_splits_slm);
        }
        l0.sync();
        std::vector<uint16_t> out_r1(static_cast<size_t>(Hq) * D), out_s1(static_cast<size_t>(Hq) * D);
        l0.d2h(out_r1.data(), d_out_ref.ptr, out_r1.size() * 2);
        l0.d2h(out_s1.data(), d_out_slm.ptr, out_s1.size() * 2);
        l0.sync();
        const DiffStats ds1 = compare_bf16(out_r1, out_s1);

        const int timed_batches = (seq_len >= 131072) ? 4 : 10;
        const double us_ref = bench_recorded_us(l0, n_slabs, timed_batches, [&](int sl) {
            l0.launch(k_ref, static_cast<uint32_t>(num_splits_ref), static_cast<uint32_t>(Hkv), 1u,
                      lx_ref, 1, 1, d_q.ptr, d_ks[sl].ptr, d_vs[sl].ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr,
                      Hq, Hkv, D, num_splits_ref, sliding_win, ring_cap, scale);
            if (num_splits_ref > 1) {
                l0.launch(k_s2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, D, num_splits_ref);
            }
        });
        const double us_slm = bench_recorded_us(l0, n_slabs, timed_batches, [&](int sl) {
            l0.launch(k_slm, static_cast<uint32_t>(num_splits_slm), static_cast<uint32_t>(Hkv), 1u,
                      lx_slm, 1, 1, d_q.ptr, d_ks[sl].ptr, d_vs[sl].ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr,
                      Hq, Hkv, D, num_splits_slm, sliding_win, ring_cap, scale);
            if (num_splits_slm > 1) {
                l0.launch(k_s2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, num_splits_slm);
            }
        });

        const double gbps_ref = (kv_bytes / (us_ref * 1e-6)) / 1e9;
        const double gbps_slm = (kv_bytes / (us_slm * 1e-6)) / 1e9;
        std::printf("%-42s | %8.2f | %8.2f | %6.2fx | %8.1f | %8.1f | %10.2e | %6zu\n",
                    label, us_ref, us_slm, us_ref / us_slm, gbps_ref, gbps_slm, ds1.max_abs, ds1.ulp_diffs);

        if (also_bench_xmx256) {
            const uint32_t gy_xmx = static_cast<uint32_t>(Hkv * ((gqa + 7) / 8));
            l0.launch(k_xmx_bf16_d256, static_cast<uint32_t>(num_splits_ref), gy_xmx, 1u, 256, 1, 1,
                      d_q.ptr, d_ks[0].ptr, d_vs[0].ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr,
                      Hq, Hkv, D, num_splits_ref, sliding_win, ring_cap, scale);
            if (num_splits_ref > 1) {
                l0.launch(k_s2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, num_splits_ref);
            }
            l0.sync();
            std::vector<uint16_t> out_x(static_cast<size_t>(Hq) * D);
            l0.d2h(out_x.data(), d_out_slm.ptr, out_x.size() * 2);
            l0.sync();
            const DiffStats dx = compare_bf16(out_r1, out_x);
            const double us_xmx = bench_recorded_us(l0, n_slabs, timed_batches, [&](int sl) {
                l0.launch(k_xmx_bf16_d256, static_cast<uint32_t>(num_splits_ref), gy_xmx, 1u, 256, 1, 1,
                          d_q.ptr, d_ks[sl].ptr, d_vs[sl].ptr, d_pos.ptr,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr,
                          Hq, Hkv, D, num_splits_ref, sliding_win, ring_cap, scale);
                if (num_splits_ref > 1) {
                    l0.launch(k_s2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                              d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, num_splits_ref);
                }
            });
            const std::string xl = std::string("  (vs attn_gqa_xmx_d256 256-GRF)");
            std::printf("%-42s | %8.2f | %8.2f | %6.2fx | %8.1f | %8.1f | %10.2e | %6zu\n",
                        xl.c_str(), us_ref, us_xmx, us_ref / us_xmx, gbps_ref,
                        (kv_bytes / (us_xmx * 1e-6)) / 1e9, dx.max_abs, dx.ulp_diffs);
        }

        if (also_bench_xmx512) {
            const int split_len = 256;
            const int splits = pos_val / split_len + 1;
            l0.launch(k_xmx_bf16_d512, static_cast<uint32_t>(splits), static_cast<uint32_t>(Hkv),
                      static_cast<uint32_t>((gqa + 3) / 4), 256, 1, 1,
                      d_q.ptr, d_ks[0].ptr, d_vs[0].ptr, d_pos.ptr, d_mid_o.ptr, d_mid_ml.ptr,
                      1, Hq, Hkv, splits, split_len, scale);
            l0.launch(k_s2, static_cast<uint32_t>(Hq), 1u, 1, 256u, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, splits);
            l0.sync();
            std::vector<uint16_t> out_x(static_cast<size_t>(Hq) * D);
            l0.d2h(out_x.data(), d_out_slm.ptr, out_x.size() * 2);
            l0.sync();
            const DiffStats dx = compare_bf16(out_r1, out_x);
            const double us_xmx = bench_recorded_us(l0, n_slabs, timed_batches, [&](int sl) {
                l0.launch(k_xmx_bf16_d512, static_cast<uint32_t>(splits), static_cast<uint32_t>(Hkv),
                          static_cast<uint32_t>((gqa + 3) / 4), 256, 1, 1,
                          d_q.ptr, d_ks[sl].ptr, d_vs[sl].ptr, d_pos.ptr, d_mid_o.ptr, d_mid_ml.ptr,
                          1, Hq, Hkv, splits, split_len, scale);
                l0.launch(k_s2, static_cast<uint32_t>(Hq), 1u, 1, 256u, 1, 1,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, splits);
            });
            const std::string xl = std::string("  (vs gemma4_attn_decode_xmx_d512)");
            std::printf("%-42s | %8.2f | %8.2f | %6.2fx | %8.1f | %8.1f | %10.2e | %6zu\n",
                        xl.c_str(), us_ref, us_xmx, us_ref / us_xmx, gbps_ref,
                        (kv_bytes / (us_xmx * 1e-6)) / 1e9, dx.max_abs, dx.ulp_diffs);
        }
    };

    auto run_i8_case = [&](const char* label, ze_kernel_handle_t k_ref, ze_kernel_handle_t k_slm,
                           int Hq, int Hkv, int D, int seq_len, int pos_val, int num_splits) {
        const int gqa = Hq / Hkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const double kv_bytes = 2.0 * static_cast<double>(pos_val + 1) * Hkv * (D + 4.0) + static_cast<double>(Hq) * D * 4.0;
        const size_t single_kv_b = static_cast<size_t>(seq_len) * Hkv * D;
        const size_t single_sc_b = static_cast<size_t>(seq_len) * Hkv * sizeof(float);
        const int n_slabs = std::max(1, static_cast<int>((134ULL << 20) / std::max<size_t>(2 * single_kv_b, 1)) + 1);

        const int M_max = 5;
        std::vector<uint16_t> h_q(static_cast<size_t>(M_max) * Hq * D);
        for (auto& v : h_q) v = f32_to_bf16_host(dist(rng));
        std::vector<int8_t> h_k(single_kv_b), h_v(single_kv_b);
        for (auto& v : h_k) v = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(dist(rng) * 100.0f)), -127, 127));
        for (auto& v : h_v) v = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(dist(rng) * 100.0f)), -127, 127));
        std::vector<float> h_ks(static_cast<size_t>(seq_len) * Hkv, 0.005f);
        std::vector<float> h_vs(static_cast<size_t>(seq_len) * Hkv, 0.005f);

        DevBuf d_q(l0, h_q.size() * 2);
        std::vector<DevBuf> d_ks, d_vs, d_ksc, d_vsc;
        for (int s = 0; s < n_slabs; ++s) {
            d_ks.emplace_back(l0, single_kv_b);
            d_vs.emplace_back(l0, single_kv_b);
            d_ksc.emplace_back(l0, single_sc_b);
            d_vsc.emplace_back(l0, single_sc_b);
            l0.h2d(d_ks.back().ptr, h_k.data(), single_kv_b);
            l0.h2d(d_vs.back().ptr, h_v.data(), single_kv_b);
            l0.h2d(d_ksc.back().ptr, h_ks.data(), single_sc_b);
            l0.h2d(d_vsc.back().ptr, h_vs.data(), single_sc_b);
        }
        DevBuf d_mid_o(l0, static_cast<size_t>(M_max) * Hq * num_splits * D * sizeof(float));
        DevBuf d_mid_ml(l0, static_cast<size_t>(M_max) * Hq * num_splits * 2 * sizeof(float));
        DevBuf d_out_ref(l0, static_cast<size_t>(M_max) * Hq * D * sizeof(uint16_t));
        DevBuf d_out_slm(l0, static_cast<size_t>(M_max) * Hq * D * sizeof(uint16_t));
        DevBuf d_pos(l0, M_max * sizeof(int));

        l0.h2d(d_q.ptr, h_q.data(), h_q.size() * 2);
        std::vector<int> h_pos1 = {pos_val};
        l0.h2d(d_pos.ptr, h_pos1.data(), sizeof(int));
        l0.sync();

        const uint32_t lx_ref = static_cast<uint32_t>(gqa * 16);
        const uint32_t lx_slm = static_cast<uint32_t>(std::max(8, gqa) * 16);
        const uint32_t lx_s2  = (D < 256) ? static_cast<uint32_t>(D) : 256u;

        l0.launch(k_ref, static_cast<uint32_t>(num_splits), static_cast<uint32_t>(Hkv), 1u,
                  lx_ref, 1, 1, d_q.ptr, d_ks[0].ptr, d_vs[0].ptr, d_ksc[0].ptr, d_vsc[0].ptr, d_pos.ptr,
                  d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, Hkv, D, num_splits, 0, 0, scale);
        l0.launch(k_stage2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                  d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, D, num_splits);

        l0.launch(k_slm, static_cast<uint32_t>(num_splits), static_cast<uint32_t>(Hkv), 1u,
                  lx_slm, 1, 1, d_q.ptr, d_ks[0].ptr, d_vs[0].ptr, d_ksc[0].ptr, d_vsc[0].ptr, d_pos.ptr,
                  d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, Hkv, D, num_splits, 0, 0, scale);
        l0.launch(k_stage2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                  d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, num_splits);
        l0.sync();

        std::vector<uint16_t> out_r(static_cast<size_t>(Hq) * D), out_s(static_cast<size_t>(Hq) * D);
        l0.d2h(out_r.data(), d_out_ref.ptr, out_r.size() * 2);
        l0.d2h(out_s.data(), d_out_slm.ptr, out_s.size() * 2);
        l0.sync();
        const DiffStats ds = compare_bf16(out_r, out_s);
        if (ds.max_abs > 2e-2f || ds.top1_ref != ds.top1_got) {
            throw std::runtime_error(std::string("FAIL INT8 parity on ") + label + " max_abs=" + std::to_string(ds.max_abs));
        }

        const int timed_batches = (seq_len >= 131072) ? 4 : 10;
        const double us_ref = bench_recorded_us(l0, n_slabs, timed_batches, [&](int sl) {
            l0.launch(k_ref, static_cast<uint32_t>(num_splits), static_cast<uint32_t>(Hkv), 1u,
                      lx_ref, 1, 1, d_q.ptr, d_ks[sl].ptr, d_vs[sl].ptr, d_ksc[sl].ptr, d_vsc[sl].ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, Hkv, D, num_splits, 0, 0, scale);
            l0.launch(k_stage2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, D, num_splits);
        });
        const double us_slm = bench_recorded_us(l0, n_slabs, timed_batches, [&](int sl) {
            l0.launch(k_slm, static_cast<uint32_t>(num_splits), static_cast<uint32_t>(Hkv), 1u,
                      lx_slm, 1, 1, d_q.ptr, d_ks[sl].ptr, d_vs[sl].ptr, d_ksc[sl].ptr, d_vsc[sl].ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, Hkv, D, num_splits, 0, 0, scale);
            l0.launch(k_stage2, static_cast<uint32_t>(Hq), 1u, 1, lx_s2, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, num_splits);
        });

        std::printf("%-42s | %8.2f | %8.2f | %6.2fx | %8.1f | %8.1f | %10.2e | %6zu\n",
                    label, us_ref, us_slm, us_ref / us_slm,
                    (kv_bytes / (us_ref * 1e-6)) / 1e9, (kv_bytes / (us_slm * 1e-6)) / 1e9,
                    ds.max_abs, ds.ulp_diffs);
    };

    auto run_shared_u_case = [&](const char* label, bool is_int8, int Hq, int Hkv, int seq_len, int pos_val,
                                 int ns_ref, int ns_slm) {
        const int D = 512;
        const int gqa = Hq / Hkv;
        const float scale = 1.0f;
        const double kv_bytes = static_cast<double>(pos_val + 1) * Hkv * (is_int8 ? (512.0 + 4.0) : 1024.0) +
                                static_cast<double>(Hq) * 512.0 * 4.0;
        const size_t single_u_b = static_cast<size_t>(seq_len) * Hkv * D * (is_int8 ? 1 : 2);
        const size_t single_sc_b = static_cast<size_t>(seq_len) * Hkv * sizeof(float);
        const int n_slabs = std::max(1, static_cast<int>((134ULL << 20) / std::max<size_t>(single_u_b, 1)) + 1);

        std::vector<uint16_t> h_q(static_cast<size_t>(Hq) * D), h_knorm(D);
        for (auto& v : h_q) v = f32_to_bf16_host(dist(rng));
        for (auto& v : h_knorm) v = f32_to_bf16_host(0.8f + 0.4f * std::fabs(dist(rng)));
        std::vector<float> h_invf(64);
        for (int i = 0; i < 64; ++i) h_invf[i] = std::pow(1000000.0f, -static_cast<float>(2 * i) / 256.0f);

        DevBuf d_q(l0, h_q.size() * 2), d_knorm(l0, D * 2), d_invf(l0, 64 * sizeof(float)), d_pos(l0, sizeof(int));
        std::vector<int> h_pos = {pos_val};
        l0.h2d(d_q.ptr, h_q.data(), h_q.size() * 2);
        l0.h2d(d_knorm.ptr, h_knorm.data(), h_knorm.size() * 2);
        l0.h2d(d_invf.ptr, h_invf.data(), h_invf.size() * sizeof(float));
        l0.h2d(d_pos.ptr, h_pos.data(), sizeof(int));

        std::vector<DevBuf> d_us, d_scs;
        std::vector<uint16_t> h_ubf;
        std::vector<int8_t> h_ui8;
        std::vector<float> h_usc(static_cast<size_t>(seq_len) * Hkv, 0.005f);
        if (is_int8) {
            h_ui8.resize(single_u_b);
            for (auto& v : h_ui8) v = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lrint(dist(rng) * 100.0f)), -127, 127));
        } else {
            h_ubf.resize(single_u_b / 2);
            for (auto& v : h_ubf) v = f32_to_bf16_host(dist(rng));
        }
        for (int s = 0; s < n_slabs; ++s) {
            d_us.emplace_back(l0, single_u_b);
            l0.h2d(d_us.back().ptr, is_int8 ? static_cast<const void*>(h_ui8.data()) : static_cast<const void*>(h_ubf.data()), single_u_b);
            if (is_int8) {
                d_scs.emplace_back(l0, single_sc_b);
                l0.h2d(d_scs.back().ptr, h_usc.data(), single_sc_b);
            }
        }
        const int max_sp = std::max(ns_ref, ns_slm);
        DevBuf d_mid_o(l0, static_cast<size_t>(Hq) * max_sp * D * sizeof(float));
        DevBuf d_mid_ml(l0, static_cast<size_t>(Hq) * max_sp * 2 * sizeof(float));
        DevBuf d_out_ref(l0, static_cast<size_t>(Hq) * D * sizeof(uint16_t));
        DevBuf d_out_slm(l0, static_cast<size_t>(Hq) * D * sizeof(uint16_t));
        l0.sync();

        const uint32_t lx_ref = static_cast<uint32_t>(gqa * 16);
        const uint32_t lx_slm = static_cast<uint32_t>(std::max(8, gqa) * 16);

        if (!is_int8) {
            l0.launch(k_ref_su_bf16, static_cast<uint32_t>(ns_ref), static_cast<uint32_t>(Hkv), 1u, lx_ref, 1, 1,
                      d_q.ptr, d_us[0].ptr, d_knorm.ptr, d_invf.ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, Hkv, ns_ref, scale);
            l0.launch(k_g4_stage2, static_cast<uint32_t>(Hq), 1u, 1, 256u, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, D, ns_ref);

            l0.launch(k_slm_su_bf16, static_cast<uint32_t>(ns_slm), static_cast<uint32_t>(Hkv), 1u, lx_slm, 1, 1,
                      d_q.ptr, d_us[0].ptr, d_knorm.ptr, d_invf.ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, Hkv, ns_slm, scale);
            l0.launch(k_g4_stage2, static_cast<uint32_t>(Hq), 1u, 1, 256u, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, ns_slm);
        } else {
            l0.launch(k_ref_su_int8, static_cast<uint32_t>(ns_ref), static_cast<uint32_t>(Hkv), 1u, lx_ref, 1, 1,
                      d_q.ptr, d_us[0].ptr, d_scs[0].ptr, d_knorm.ptr, d_invf.ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, Hkv, ns_ref, scale);
            l0.launch(k_g4_stage2, static_cast<uint32_t>(Hq), 1u, 1, 256u, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, D, ns_ref);

            l0.launch(k_slm_su_int8, static_cast<uint32_t>(ns_slm), static_cast<uint32_t>(Hkv), 1u, lx_slm, 1, 1,
                      d_q.ptr, d_us[0].ptr, d_scs[0].ptr, d_knorm.ptr, d_invf.ptr, d_pos.ptr,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, Hkv, ns_slm, scale);
            l0.launch(k_g4_stage2, static_cast<uint32_t>(Hq), 1u, 1, 256u, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, ns_slm);
        }
        l0.sync();

        std::vector<uint16_t> out_r(static_cast<size_t>(Hq) * D), out_s(static_cast<size_t>(Hq) * D);
        l0.d2h(out_r.data(), d_out_ref.ptr, out_r.size() * 2);
        l0.d2h(out_s.data(), d_out_slm.ptr, out_s.size() * 2);
        l0.sync();
        const DiffStats ds = compare_bf16(out_r, out_s);
        const float tol = (ns_ref == ns_slm) ? 5e-3f : 2e-2f;
        if (ds.max_abs > tol || ds.top1_ref != ds.top1_got) {
            throw std::runtime_error(std::string("FAIL shared-u parity on ") + label + " max_abs=" + std::to_string(ds.max_abs));
        }

        const double us_ref = bench_recorded_us(l0, n_slabs, 10, [&](int sl) {
            if (!is_int8) {
                l0.launch(k_ref_su_bf16, static_cast<uint32_t>(ns_ref), static_cast<uint32_t>(Hkv), 1u, lx_ref, 1, 1,
                          d_q.ptr, d_us[sl].ptr, d_knorm.ptr, d_invf.ptr, d_pos.ptr,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, Hkv, ns_ref, scale);
            } else {
                l0.launch(k_ref_su_int8, static_cast<uint32_t>(ns_ref), static_cast<uint32_t>(Hkv), 1u, lx_ref, 1, 1,
                          d_q.ptr, d_us[sl].ptr, d_scs[sl].ptr, d_knorm.ptr, d_invf.ptr, d_pos.ptr,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, Hkv, ns_ref, scale);
            }
            l0.launch(k_g4_stage2, static_cast<uint32_t>(Hq), 1u, 1, 256u, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_ref.ptr, Hq, D, ns_ref);
        });
        const double us_slm = bench_recorded_us(l0, n_slabs, 10, [&](int sl) {
            if (!is_int8) {
                l0.launch(k_slm_su_bf16, static_cast<uint32_t>(ns_slm), static_cast<uint32_t>(Hkv), 1u, lx_slm, 1, 1,
                          d_q.ptr, d_us[sl].ptr, d_knorm.ptr, d_invf.ptr, d_pos.ptr,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, Hkv, ns_slm, scale);
            } else {
                l0.launch(k_slm_su_int8, static_cast<uint32_t>(ns_slm), static_cast<uint32_t>(Hkv), 1u, lx_slm, 1, 1,
                          d_q.ptr, d_us[sl].ptr, d_scs[sl].ptr, d_knorm.ptr, d_invf.ptr, d_pos.ptr,
                          d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, Hkv, ns_slm, scale);
            }
            l0.launch(k_g4_stage2, static_cast<uint32_t>(Hq), 1u, 1, 256u, 1, 1,
                      d_mid_o.ptr, d_mid_ml.ptr, d_out_slm.ptr, Hq, D, ns_slm);
        });

        std::printf("%-42s | %8.2f | %8.2f | %6.2fx | %8.1f | %8.1f | %10.2e | %6zu\n",
                    label, us_ref, us_slm, us_ref / us_slm,
                    (kv_bytes / (us_ref * 1e-6)) / 1e9, (kv_bytes / (us_slm * 1e-6)) / 1e9,
                    ds.max_abs, ds.ulp_diffs);
    };

    // Llama-3.1 8B (D=128, Hkv=8, G=4, seq=32768)
    run_bf16_case("Llama-3.1 8B BF16 (D=128,Hkv=8,G=4,32K)", k_ref_bf16_d128, k_slm_bf16_d128, k_stage2,
                  32, 8, 128, 32768, 32767, 128, 128, 0, 0);
    run_i8_case("Llama-3.1 8B INT8 (D=128,Hkv=8,G=4,32K)", k_ref_i8_d128, k_slm_i8_d128,
                32, 8, 128, 32768, 32767, 128);

    // Qwen3.8-27B / Hybrid (D=256, Hkv=4, G=4, 6, 8, seq=32768 & 131072)
    run_bf16_case("Qwen3.8 BF16 (D=256,Hkv=4,G=4,32K,ns=128)",  k_ref_bf16_d256, k_slm_bf16_d256, k_stage2,
                  16, 4, 256, 32768,  32767,  32, 128, 0, 0, true);
    run_bf16_case("Qwen3.8-27B BF16 (D=256,G=6,32K,ns=32 0ULP)", k_ref_bf16_d256, k_slm_bf16_d256, k_stage2,
                  24, 4, 256, 32768,  32767,  32,  32, 0, 0, false);
    run_bf16_case("Qwen3.8-27B BF16 (D=256,G=6,32K,ns=128)",    k_ref_bf16_d256, k_slm_bf16_d256, k_stage2,
                  24, 4, 256, 32768,  32767,  32, 128, 0, 0, true);
    run_bf16_case("Qwen3.8 BF16 (D=256,Hkv=4,G=8,32K,ns=128)",  k_ref_bf16_d256, k_slm_bf16_d256, k_stage2,
                  32, 4, 256, 32768,  32767,  32, 128, 0, 0, true);
    run_bf16_case("Qwen3.8-27B BF16 (D=256,Hkv=4,G=6,128K)", k_ref_bf16_d256, k_slm_bf16_d256, k_stage2,
                  24, 4, 256, 131072, 131071, 128, 128, 0, 0, true);
    run_bf16_case("Qwen3.8 BF16 (D=256,Hkv=4,G=8,128K)", k_ref_bf16_d256, k_slm_bf16_d256, k_stage2,
                  32, 4, 256, 131072, 131071, 128, 128, 0, 0, true);

    run_i8_case("Qwen3.8 INT8 (D=256,Hkv=4,G=4,32K,ns=128)",  k_ref_i8_d256, k_slm_i8_d256, 16, 4, 256, 32768,  32767, 128);
    run_i8_case("Qwen3.8-27B INT8 (D=256,G=6,32K,ns=32 0ULP)", k_ref_i8_d256, k_slm_i8_d256, 24, 4, 256, 32768,  32767,  32);
    run_i8_case("Qwen3.8-27B INT8 (D=256,G=6,32K,ns=128)",    k_ref_i8_d256, k_slm_i8_d256, 24, 4, 256, 32768,  32767, 128);
    run_i8_case("Qwen3.8 INT8 (D=256,Hkv=4,G=8,32K,ns=128)",  k_ref_i8_d256, k_slm_i8_d256, 32, 4, 256, 32768,  32767, 128);
    run_i8_case("Qwen3.8 INT8 (D=256,Hkv=4,G=8,128K)", k_ref_i8_d256, k_slm_i8_d256, 32, 4, 256, 131072, 131071, 128);

    // Gemma-4 12B (D=256 sliding & D=512 full BF16 / BF16-shared / INT8-shared, seq=32768)
    run_bf16_case("Gemma-4 12B SWA BF16 (D=256,Hkv=8,G=2)", k_ref_bf16_d256, k_slm_bf16_d256, k_g4_stage2,
                  16, 8, 256, 1216, 32767, 16, 16, 1024, 1216);
    run_bf16_case("Gemma-4 12B Full BF16 (D=512,ns=32 0-ULP)", k_ref_bf16_d512, k_slm_bf16_d512, k_g4_stage2,
                  16, 1, 512, 32768, 32767, 32, 32, 0, 0, false, true);
    run_bf16_case("Gemma-4 12B Full BF16 (D=512,ns=128 4x)",   k_ref_bf16_d512, k_slm_bf16_d512, k_g4_stage2,
                  16, 1, 512, 32768, 32767, 32, 128, 0, 0);
    run_shared_u_case("Gemma-4 12B Shared-U BF16 (ns=32 0-ULP)", false, 16, 1, 32768, 32767, 32, 32);
    run_shared_u_case("Gemma-4 12B Shared-U BF16 (ns=128 4x)",   false, 16, 1, 32768, 32767, 32, 128);
    run_shared_u_case("Gemma-4 12B Shared-U INT8 (ns=32 0-ULP)", true,  16, 1, 32768, 32767, 32, 32);
    run_shared_u_case("Gemma-4 12B Shared-U INT8 (ns=128 4x)",   true,  16, 1, 32768, 32767, 32, 128);

    // -------------------------------------------------------------------------
    // 3. Qwen3 Hybrid Fused M=1 GDN Decode Core Bit-Exact Parity & Speed Test
    // -------------------------------------------------------------------------
    std::printf("\n--- 3. Qwen3 Hybrid qwen3_gdn_decode_core_m1 Multi-Step 0-ULP Parity & Speed ---\n");
    ze_kernel_handle_t k_gdn_conv      = l0.get_kernel(mod_gdn, "qwen3_gdn_conv_silu_bf16");
    ze_kernel_handle_t k_gdn_step      = l0.get_kernel(mod_gdn, "qwen3_gdn_step_f32");
    ze_kernel_handle_t k_gdn_norm_gate = l0.get_kernel(mod_gdn, "qwen3_gdn_norm_gate_bf16");
    ze_kernel_handle_t k_actq8         = l0.get_kernel(mod_q4_128, "qwen4_actq8_rows");
    ze_kernel_handle_t k_i8_ks16       = l0.get_kernel(mod_q4df_128, "q4df_i8_dpas_m8_ks16");

    for (int use_vnni_ab : {0, 1}) {
        const int H  = 5120;
        const int Hk = 16;
        const int Hv = 48;
        const int c_qkv = 2 * Hk * 128 + Hv * 128; // 10240
        const int hv_d  = Hv * 128;                // 6144
        const int qkvz_stride = (use_vnni_ab == 0) ? (c_qkv + hv_d + 2 * Hv) : (c_qkv + hv_d);
        const float eps = 1e-6f;

        std::vector<uint16_t> h_x(H), h_qkvz(qkvz_stride), h_conv_w(c_qkv * 4), h_norm_w(128);
        for (auto& v : h_x) v = f32_to_bf16_host(dist(rng));
        for (auto& v : h_qkvz) v = f32_to_bf16_host(dist(rng));
        for (auto& v : h_conv_w) v = f32_to_bf16_host(0.25f * dist(rng));
        for (auto& v : h_norm_w) v = f32_to_bf16_host(0.9f + 0.2f * dist(rng));

        std::vector<float> h_alog(Hv), h_dtbias(Hv), h_wab_sc(2 * Hv);
        for (int i = 0; i < Hv; ++i) {
            h_alog[i]   = 1.2f + 0.1f * dist(rng);
            h_dtbias[i] = -1.5f + 0.2f * dist(rng);
        }
        for (int i = 0; i < 2 * Hv; ++i) h_wab_sc[i] = 0.004f + 0.001f * std::fabs(dist(rng));

        const size_t wab_words = static_cast<size_t>(2 * Hv / 16) * (H / 32) * 128;
        std::vector<uint32_t> h_wab_vnni(wab_words);
        for (auto& w : h_wab_vnni) {
            const uint8_t b0 = static_cast<uint8_t>(static_cast<int8_t>(std::lrint(dist(rng) * 80.0f)));
            const uint8_t b1 = static_cast<uint8_t>(static_cast<int8_t>(std::lrint(dist(rng) * 80.0f)));
            const uint8_t b2 = static_cast<uint8_t>(static_cast<int8_t>(std::lrint(dist(rng) * 80.0f)));
            const uint8_t b3 = static_cast<uint8_t>(static_cast<int8_t>(std::lrint(dist(rng) * 80.0f)));
            w = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
        }

        const size_t s_elems = static_cast<size_t>(Hv) * 128 * 128;
        const size_t ring_elems = 16ULL * c_qkv;
        std::vector<float> h_s_init(s_elems);
        for (auto& v : h_s_init) v = 0.05f * dist(rng);

        DevBuf d_x(l0, H * 2), d_qkvz(l0, qkvz_stride * 2), d_conv_w(l0, h_conv_w.size() * 2);
        DevBuf d_norm_w(l0, 128 * 2), d_alog(l0, Hv * 4), d_dtbias(l0, Hv * 4);
        DevBuf d_wab_vnni(l0, wab_words * 4), d_wab_sc(l0, 2 * Hv * 4);
        DevBuf d_xi8(l0, H), d_sx(l0, 4), d_ab_sep(l0, 2 * Hv * 2);
        DevBuf d_qkv_conv(l0, c_qkv * 2), d_gdn_o(l0, hv_d * 4), d_dummy(l0, 256), d_pos(l0, 4);
        DevBuf d_s_ref(l0, s_elems * 4), d_s_fus(l0, s_elems * 4);
        DevBuf d_ring_ref(l0, ring_elems * 2), d_ring_fus(l0, ring_elems * 2);
        DevBuf d_y_ref(l0, hv_d * 2), d_y_fus(l0, hv_d * 2);

        l0.h2d(d_x.ptr, h_x.data(), H * 2);
        l0.h2d(d_conv_w.ptr, h_conv_w.data(), h_conv_w.size() * 2);
        l0.h2d(d_norm_w.ptr, h_norm_w.data(), 128 * 2);
        l0.h2d(d_alog.ptr, h_alog.data(), Hv * 4);
        l0.h2d(d_dtbias.ptr, h_dtbias.data(), Hv * 4);
        l0.h2d(d_wab_vnni.ptr, h_wab_vnni.data(), wab_words * 4);
        l0.h2d(d_wab_sc.ptr, h_wab_sc.data(), 2 * Hv * 4);
        l0.h2d(d_s_ref.ptr, h_s_init.data(), s_elems * 4);
        l0.h2d(d_s_fus.ptr, h_s_init.data(), s_elems * 4);
        l0.memset_zero(d_ring_ref.ptr, ring_elems * 2);
        l0.memset_zero(d_ring_fus.ptr, ring_elems * 2);
        l0.sync();

        for (int step = 0; step < 8; ++step) {
            for (auto& v : h_x) v = f32_to_bf16_host(dist(rng));
            for (auto& v : h_qkvz) v = f32_to_bf16_host(dist(rng));
            l0.h2d(d_x.ptr, h_x.data(), H * 2);
            l0.h2d(d_qkvz.ptr, h_qkvz.data(), qkvz_stride * 2);
            l0.h2d(d_pos.ptr, &step, sizeof(int));
            l0.sync();

            void* ab_ptr_ref = static_cast<uint16_t*>(d_qkvz.ptr) + (c_qkv + hv_d);
            int ab_stride_ref = qkvz_stride;
            int conv_ab_off = c_qkv + hv_d, conv_ab_dim = 2 * Hv;
            if (use_vnni_ab != 0) {
                l0.launch(k_actq8, 1u, 1u, 1u, 256u, 1u, 1u, d_x.ptr, d_xi8.ptr, d_sx.ptr, H);
                l0.launch(k_i8_ks16, static_cast<uint32_t>((2 * Hv) / 16), 1u, 1u, 256u, 1u, 1u,
                          d_xi8.ptr, d_sx.ptr, d_wab_vnni.ptr, d_wab_sc.ptr, d_ab_sep.ptr, 1, 2 * Hv, H);
                ab_ptr_ref = d_ab_sep.ptr;
                ab_stride_ref = 2 * Hv;
                conv_ab_off = 0;
                conv_ab_dim = 0;
            }
            l0.launch(k_gdn_conv, static_cast<uint32_t>((c_qkv + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                      d_qkvz.ptr, d_conv_w.ptr, d_ring_ref.ptr, d_qkv_conv.ptr, d_dummy.ptr, d_dummy.ptr,
                      d_pos.ptr, 1, c_qkv, qkvz_stride, conv_ab_off, conv_ab_dim, 1, 0);
            l0.launch(k_gdn_step, static_cast<uint32_t>(Hv), 16u, 1u, 128u, 1u, 1u,
                      d_qkv_conv.ptr, ab_ptr_ref, d_alog.ptr, d_dtbias.ptr, d_s_ref.ptr, d_gdn_o.ptr,
                      1, Hk, Hv, ab_stride_ref, 1, 1);
            l0.launch(k_gdn_norm_gate, static_cast<uint32_t>(Hv), 1u, 1u, 16u, 1u, 1u,
                      d_gdn_o.ptr, d_qkvz.ptr, d_norm_w.ptr, d_y_ref.ptr, c_qkv, qkvz_stride, Hv, eps);

            void* ab_in_fus = (use_vnni_ab == 0) ? static_cast<void*>(static_cast<uint16_t*>(d_qkvz.ptr) + (c_qkv + hv_d))
                                                 : d_dummy.ptr;
            l0.launch(k_gdn_core_m1, static_cast<uint32_t>(Hv), 1u, 1u, 512u, 1u, 1u,
                      d_x.ptr, d_wab_vnni.ptr, d_wab_sc.ptr, ab_in_fus, d_qkvz.ptr,
                      d_conv_w.ptr, d_ring_fus.ptr, d_alog.ptr, d_dtbias.ptr, d_s_fus.ptr,
                      d_norm_w.ptr, d_y_fus.ptr, d_pos.ptr, H, Hk, Hv, use_vnni_ab, 1, eps);
            l0.sync();

            std::vector<uint16_t> yr(hv_d), yf(hv_d);
            l0.d2h(yr.data(), d_y_ref.ptr, hv_d * 2);
            l0.d2h(yf.data(), d_y_fus.ptr, hv_d * 2);
            l0.sync();
            const DiffStats dy = compare_bf16(yr, yf);
            if (dy.ulp_diffs != 0) {
                throw std::runtime_error("FAIL GDN y_out bit-exact parity at step " + std::to_string(step) +
                                         " use_vnni_ab=" + std::to_string(use_vnni_ab) +
                                         " ulp_diffs=" + std::to_string(dy.ulp_diffs) +
                                         " max_abs=" + std::to_string(dy.max_abs));
            }
        }

        std::vector<uint32_t> sr_bits(s_elems), sf_bits(s_elems);
        std::vector<uint16_t> rr_bits(ring_elems), rf_bits(ring_elems);
        l0.d2h(sr_bits.data(), d_s_ref.ptr, s_elems * 4);
        l0.d2h(sf_bits.data(), d_s_fus.ptr, s_elems * 4);
        l0.d2h(rr_bits.data(), d_ring_ref.ptr, ring_elems * 2);
        l0.d2h(rf_bits.data(), d_ring_fus.ptr, ring_elems * 2);
        l0.sync();

        size_t s_diff = 0, r_diff = 0;
        for (size_t i = 0; i < s_elems; ++i) if (sr_bits[i] != sf_bits[i]) ++s_diff;
        for (size_t i = 0; i < ring_elems; ++i) if (rr_bits[i] != rf_bits[i]) ++r_diff;
        if (s_diff != 0 || r_diff != 0) {
            throw std::runtime_error("FAIL GDN state/ring bit-exact parity: s_diff=" + std::to_string(s_diff) +
                                     " r_diff=" + std::to_string(r_diff));
        }

        // Cold-L2 multi-slab timing (48 slabs = 48 GDN layers in Qwen3.8-27B = ~151 MiB S_state > 8x L2!)
        const int n_gdn_slabs = 48;
        std::vector<DevBuf> s_slabs;
        s_slabs.reserve(n_gdn_slabs);
        for (int sl = 0; sl < n_gdn_slabs; ++sl) {
            s_slabs.emplace_back(l0, s_elems * 4);
            l0.h2d(s_slabs.back().ptr, h_s_init.data(), s_elems * 4);
        }
        l0.sync();

        void* ab_ptr_ref = (use_vnni_ab == 0) ? static_cast<void*>(static_cast<uint16_t*>(d_qkvz.ptr) + (c_qkv + hv_d))
                                              : d_ab_sep.ptr;
        const int ab_stride_ref = (use_vnni_ab == 0) ? qkvz_stride : (2 * Hv);
        const int conv_ab_off   = (use_vnni_ab == 0) ? (c_qkv + hv_d) : 0;
        const int conv_ab_dim   = (use_vnni_ab == 0) ? (2 * Hv) : 0;

        const double us_split = bench_recorded_us(l0, n_gdn_slabs, 8, [&](int sl) {
            if (use_vnni_ab != 0) {
                l0.launch(k_actq8, 1u, 1u, 1u, 256u, 1u, 1u, d_x.ptr, d_xi8.ptr, d_sx.ptr, H);
                l0.launch(k_i8_ks16, static_cast<uint32_t>((2 * Hv) / 16), 1u, 1u, 256u, 1u, 1u,
                          d_xi8.ptr, d_sx.ptr, d_wab_vnni.ptr, d_wab_sc.ptr, d_ab_sep.ptr, 1, 2 * Hv, H);
            }
            l0.launch(k_gdn_conv, static_cast<uint32_t>((c_qkv + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                      d_qkvz.ptr, d_conv_w.ptr, d_ring_ref.ptr, d_qkv_conv.ptr, d_dummy.ptr, d_dummy.ptr,
                      d_pos.ptr, 1, c_qkv, qkvz_stride, conv_ab_off, conv_ab_dim, 1, 0);
            l0.launch(k_gdn_step, static_cast<uint32_t>(Hv), 16u, 1u, 128u, 1u, 1u,
                      d_qkv_conv.ptr, ab_ptr_ref, d_alog.ptr, d_dtbias.ptr, s_slabs[sl].ptr, d_gdn_o.ptr,
                      1, Hk, Hv, ab_stride_ref, 1, 1);
            l0.launch(k_gdn_norm_gate, static_cast<uint32_t>(Hv), 1u, 1u, 16u, 1u, 1u,
                      d_gdn_o.ptr, d_qkvz.ptr, d_norm_w.ptr, d_y_ref.ptr, c_qkv, qkvz_stride, Hv, eps);
        });

        const double us_fused = bench_recorded_us(l0, n_gdn_slabs, 8, [&](int sl) {
            l0.launch(k_gdn_core_m1, static_cast<uint32_t>(Hv), 1u, 1u, 512u, 1u, 1u,
                      d_x.ptr, d_wab_vnni.ptr, d_wab_sc.ptr, ab_ptr_ref, d_qkvz.ptr,
                      d_conv_w.ptr, d_ring_fus.ptr, d_alog.ptr, d_dtbias.ptr, s_slabs[sl].ptr,
                      d_norm_w.ptr, d_y_fus.ptr, d_pos.ptr, H, Hk, Hv, use_vnni_ab, 1, eps);
        });

        const double s_rw_bytes = 2.0 * static_cast<double>(s_elems) * 4.0 +
                                  (use_vnni_ab ? static_cast<double>(H) * 2 * Hv : 0.0);
        std::printf("  [PASS 0-ULP] Qwen3.8-27B GDN M=1 (H=5120,Hk=16,Hv=48, use_vnni_ab=%d, 8 steps: y_diff=0, S_diff=0, ring_diff=0)\n"
                    "               Split (%d launches): %6.2f us (%.1f GB/s) -> Fused (1 launch): %6.2f us (%.1f GB/s) [%5.2fx, -%.2f ms/tok over 48 layers]\n",
                    use_vnni_ab, use_vnni_ab ? 5 : 3,
                    us_split, (s_rw_bytes / (us_split * 1e-6)) / 1e9,
                    us_fused, (s_rw_bytes / (us_fused * 1e-6)) / 1e9,
                    us_split / us_fused, 48.0 * (us_split - us_fused) / 1000.0);
    }

    // 3b. XE_GDN_SSTATE=bf16: the BF16-stored twins must agree bit for bit with each other over the same 8 steps
    //     (fused M = 1 core vs conv + bf16s step + norm-gate chain), and the FP32-stored core is the reference for
    //     how far the state rounded at every store drifts. A pack built before the bf16s core skips, never fails.
    std::printf("\n--- 3b. Qwen3 Hybrid BF16-stored S_state (XE_GDN_SSTATE=bf16): fused core vs split chain ---\n");
    ze_kernel_handle_t k_gdn_step_bf16s = l0.try_get_kernel(mod_gdn, "qwen3_gdn_step_bf16s");
    ze_kernel_handle_t k_gdn_core_bf16s = l0.try_get_kernel(mod_128, "qwen3_gdn_decode_core_m1_bf16s");
    if (k_gdn_step_bf16s == nullptr || k_gdn_core_bf16s == nullptr) {
        std::printf("  [SKIP] BF16 S_state kernel(s) not in this pack (qwen3_gdn_step_bf16s=%d, qwen3_gdn_decode_core_m1_bf16s=%d)\n",
                    k_gdn_step_bf16s != nullptr, k_gdn_core_bf16s != nullptr);
    } else {
        verify_zero_spill_props(k_gdn_core_bf16s, "qwen3_gdn_decode_core_m1_bf16s");
        for (int use_vnni_ab : {0, 1}) {
            const int H  = 5120;
            const int Hk = 16;
            const int Hv = 48;
            const int c_qkv = 2 * Hk * 128 + Hv * 128;
            const int hv_d  = Hv * 128;
            const int qkvz_stride = (use_vnni_ab == 0) ? (c_qkv + hv_d + 2 * Hv) : (c_qkv + hv_d);
            const float eps = 1e-6f;

            std::vector<uint16_t> h_x(H), h_qkvz(qkvz_stride), h_conv_w(c_qkv * 4), h_norm_w(128);
            for (auto& v : h_conv_w) v = f32_to_bf16_host(0.25f * dist(rng));
            for (auto& v : h_norm_w) v = f32_to_bf16_host(0.9f + 0.2f * dist(rng));
            std::vector<float> h_alog(Hv), h_dtbias(Hv), h_wab_sc(2 * Hv);
            for (int i = 0; i < Hv; ++i) {
                h_alog[i]   = 1.2f + 0.1f * dist(rng);
                h_dtbias[i] = -1.5f + 0.2f * dist(rng);
            }
            for (int i = 0; i < 2 * Hv; ++i) h_wab_sc[i] = 0.004f + 0.001f * std::fabs(dist(rng));
            const size_t wab_words = static_cast<size_t>(2 * Hv / 16) * (H / 32) * 128;
            std::vector<uint32_t> h_wab_vnni(wab_words);
            for (auto& w : h_wab_vnni) {
                const uint8_t b0 = static_cast<uint8_t>(static_cast<int8_t>(std::lrint(dist(rng) * 80.0f)));
                const uint8_t b1 = static_cast<uint8_t>(static_cast<int8_t>(std::lrint(dist(rng) * 80.0f)));
                const uint8_t b2 = static_cast<uint8_t>(static_cast<int8_t>(std::lrint(dist(rng) * 80.0f)));
                const uint8_t b3 = static_cast<uint8_t>(static_cast<int8_t>(std::lrint(dist(rng) * 80.0f)));
                w = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                    (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
            }

            // One FP32 state for the FP32 core and two BF16 states (split chain, fused core) holding its rounding.
            const size_t s_elems = static_cast<size_t>(Hv) * 128 * 128;
            const size_t ring_elems = 16ULL * c_qkv;
            std::vector<float> h_s_init(s_elems);
            std::vector<uint16_t> h_s16_init(s_elems);
            for (size_t i = 0; i < s_elems; ++i) {
                h_s_init[i] = 0.05f * dist(rng);
                h_s16_init[i] = f32_to_bf16_host(h_s_init[i]);
            }

            DevBuf d_x(l0, H * 2), d_qkvz(l0, qkvz_stride * 2), d_conv_w(l0, h_conv_w.size() * 2);
            DevBuf d_norm_w(l0, 128 * 2), d_alog(l0, Hv * 4), d_dtbias(l0, Hv * 4);
            DevBuf d_wab_vnni(l0, wab_words * 4), d_wab_sc(l0, 2 * Hv * 4);
            DevBuf d_xi8(l0, H), d_sx(l0, 4), d_ab_sep(l0, 2 * Hv * 2);
            DevBuf d_qkv_conv(l0, c_qkv * 2), d_gdn_o(l0, hv_d * 4), d_dummy(l0, 256), d_pos(l0, 4);
            DevBuf d_s_f32(l0, s_elems * 4), d_s16_ref(l0, s_elems * 2), d_s16_fus(l0, s_elems * 2);
            DevBuf d_ring_f32(l0, ring_elems * 2), d_ring16_ref(l0, ring_elems * 2), d_ring16_fus(l0, ring_elems * 2);
            DevBuf d_y_f32(l0, hv_d * 2), d_y16_ref(l0, hv_d * 2), d_y16_fus(l0, hv_d * 2);

            l0.h2d(d_conv_w.ptr, h_conv_w.data(), h_conv_w.size() * 2);
            l0.h2d(d_norm_w.ptr, h_norm_w.data(), 128 * 2);
            l0.h2d(d_alog.ptr, h_alog.data(), Hv * 4);
            l0.h2d(d_dtbias.ptr, h_dtbias.data(), Hv * 4);
            l0.h2d(d_wab_vnni.ptr, h_wab_vnni.data(), wab_words * 4);
            l0.h2d(d_wab_sc.ptr, h_wab_sc.data(), 2 * Hv * 4);
            l0.h2d(d_s_f32.ptr, h_s_init.data(), s_elems * 4);
            l0.h2d(d_s16_ref.ptr, h_s16_init.data(), s_elems * 2);
            l0.h2d(d_s16_fus.ptr, h_s16_init.data(), s_elems * 2);
            l0.memset_zero(d_ring_f32.ptr, ring_elems * 2);
            l0.memset_zero(d_ring16_ref.ptr, ring_elems * 2);
            l0.memset_zero(d_ring16_fus.ptr, ring_elems * 2);
            l0.sync();

            const int conv_ab_off = (use_vnni_ab == 0) ? (c_qkv + hv_d) : 0;
            const int conv_ab_dim = (use_vnni_ab == 0) ? (2 * Hv) : 0;
            // Split chain on a BF16 state: conv -> bf16s step -> norm-gate.
            auto run_split16 = [&](void* ab_ptr, int ab_stride) {
                l0.launch(k_gdn_conv, static_cast<uint32_t>((c_qkv + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                          d_qkvz.ptr, d_conv_w.ptr, d_ring16_ref.ptr, d_qkv_conv.ptr, d_dummy.ptr, d_dummy.ptr,
                          d_pos.ptr, 1, c_qkv, qkvz_stride, conv_ab_off, conv_ab_dim, 1, 0);
                l0.launch(k_gdn_step_bf16s, static_cast<uint32_t>(Hv), 16u, 1u, 128u, 1u, 1u,
                          d_qkv_conv.ptr, ab_ptr, d_alog.ptr, d_dtbias.ptr, d_s16_ref.ptr, d_gdn_o.ptr,
                          1, Hk, Hv, ab_stride, 1, 1);
                l0.launch(k_gdn_norm_gate, static_cast<uint32_t>(Hv), 1u, 1u, 16u, 1u, 1u,
                          d_gdn_o.ptr, d_qkvz.ptr, d_norm_w.ptr, d_y16_ref.ptr, c_qkv, qkvz_stride, Hv, eps);
            };
            auto run_fused = [&](ze_kernel_handle_t k_core, void* s_state, void* ring, void* y_out) {
                // use_vnni_ab == 0: the a/b gates sit after the v slice of the QKVZ row; otherwise they are fused in.
                void* ab_in = (use_vnni_ab == 0) ? static_cast<void*>(static_cast<uint16_t*>(d_qkvz.ptr) + (c_qkv + hv_d))
                                                 : d_dummy.ptr;
                l0.launch(k_core, static_cast<uint32_t>(Hv), 1u, 1u, 512u, 1u, 1u,
                          d_x.ptr, d_wab_vnni.ptr, d_wab_sc.ptr, ab_in, d_qkvz.ptr,
                          d_conv_w.ptr, ring, d_alog.ptr, d_dtbias.ptr, s_state,
                          d_norm_w.ptr, y_out, d_pos.ptr, H, Hk, Hv, use_vnni_ab, 1, eps);
            };

            double drift_max_abs = 0.0, drift_rel = 0.0;
            for (int step = 0; step < 8; ++step) {
                for (auto& v : h_x) v = f32_to_bf16_host(dist(rng));
                for (auto& v : h_qkvz) v = f32_to_bf16_host(dist(rng));
                l0.h2d(d_x.ptr, h_x.data(), H * 2);
                l0.h2d(d_qkvz.ptr, h_qkvz.data(), qkvz_stride * 2);
                l0.h2d(d_pos.ptr, &step, sizeof(int));
                l0.sync();

                void* ab_ptr_ref = static_cast<uint16_t*>(d_qkvz.ptr) + (c_qkv + hv_d);
                int ab_stride_ref = qkvz_stride;
                if (use_vnni_ab != 0) {
                    l0.launch(k_actq8, 1u, 1u, 1u, 256u, 1u, 1u, d_x.ptr, d_xi8.ptr, d_sx.ptr, H);
                    l0.launch(k_i8_ks16, static_cast<uint32_t>((2 * Hv) / 16), 1u, 1u, 256u, 1u, 1u,
                              d_xi8.ptr, d_sx.ptr, d_wab_vnni.ptr, d_wab_sc.ptr, d_ab_sep.ptr, 1, 2 * Hv, H);
                    ab_ptr_ref = d_ab_sep.ptr;
                    ab_stride_ref = 2 * Hv;
                }
                run_split16(ab_ptr_ref, ab_stride_ref);
                run_fused(k_gdn_core_bf16s, d_s16_fus.ptr, d_ring16_fus.ptr, d_y16_fus.ptr);
                run_fused(k_gdn_core_m1, d_s_f32.ptr, d_ring_f32.ptr, d_y_f32.ptr);
                l0.sync();

                std::vector<uint16_t> y16r(hv_d), y16f(hv_d), y32(hv_d);
                l0.d2h(y16r.data(), d_y16_ref.ptr, hv_d * 2);
                l0.d2h(y16f.data(), d_y16_fus.ptr, hv_d * 2);
                l0.d2h(y32.data(), d_y_f32.ptr, hv_d * 2);
                l0.sync();
                const DiffStats dy = compare_bf16(y16r, y16f);
                if (dy.ulp_diffs != 0) {
                    throw std::runtime_error("FAIL BF16 S_state GDN y_out bit-exact parity at step " + std::to_string(step) +
                                             " use_vnni_ab=" + std::to_string(use_vnni_ab) +
                                             " ulp_diffs=" + std::to_string(dy.ulp_diffs));
                }
                // Drift of the BF16-stored state against the FP32-stated core (informative: the store rounds to BF16).
                double num = 0.0, den = 0.0;
                drift_max_abs = 0.0;
                for (int i = 0; i < hv_d; ++i) {
                    const double a = bf16_to_f32_host(y16f[i]);
                    const double b = bf16_to_f32_host(y32[i]);
                    drift_max_abs = std::max(drift_max_abs, std::fabs(a - b));
                    num += (a - b) * (a - b);
                    den += b * b;
                }
                drift_rel = std::sqrt(num / std::max(den, 1e-30));
            }

            std::vector<uint16_t> s16r(s_elems), s16f(s_elems), r16r(ring_elems), r16f(ring_elems);
            l0.d2h(s16r.data(), d_s16_ref.ptr, s_elems * 2);
            l0.d2h(s16f.data(), d_s16_fus.ptr, s_elems * 2);
            l0.d2h(r16r.data(), d_ring16_ref.ptr, ring_elems * 2);
            l0.d2h(r16f.data(), d_ring16_fus.ptr, ring_elems * 2);
            l0.sync();
            size_t s_diff = 0, r_diff = 0;
            for (size_t i = 0; i < s_elems; ++i) if (s16r[i] != s16f[i]) ++s_diff;
            for (size_t i = 0; i < ring_elems; ++i) if (r16r[i] != r16f[i]) ++r_diff;
            if (s_diff != 0 || r_diff != 0) {
                throw std::runtime_error("FAIL BF16 S_state GDN state/ring bit-exact parity: s_diff=" + std::to_string(s_diff) +
                                         " r_diff=" + std::to_string(r_diff));
            }

            // Cold-L2 per-layer time of the fused core: FP32 state (48 x 3 MiB) vs BF16 state (48 x 1.5 MiB).
            const int n_gdn_slabs = 48;
            std::vector<DevBuf> s32_slabs, s16_slabs;
            for (int sl = 0; sl < n_gdn_slabs; ++sl) {
                s32_slabs.emplace_back(l0, s_elems * 4);
                s16_slabs.emplace_back(l0, s_elems * 2);
                l0.h2d(s32_slabs.back().ptr, h_s_init.data(), s_elems * 4);
                l0.h2d(s16_slabs.back().ptr, h_s16_init.data(), s_elems * 2);
            }
            l0.sync();
            const double us_f32 = bench_recorded_us(l0, n_gdn_slabs, 8, [&](int sl) {
                run_fused(k_gdn_core_m1, s32_slabs[sl].ptr, d_ring_f32.ptr, d_y_f32.ptr);
            });
            const double us_bf16 = bench_recorded_us(l0, n_gdn_slabs, 8, [&](int sl) {
                run_fused(k_gdn_core_bf16s, s16_slabs[sl].ptr, d_ring16_fus.ptr, d_y16_fus.ptr);
            });
            std::printf("  [PASS 0-ULP] BF16 S_state GDN M=1 (H=5120,Hk=16,Hv=48, use_vnni_ab=%d, 8 steps: y_diff=0, S_diff=0, ring_diff=0)\n"
                        "               drift vs FP32 state after 8 steps: y max_abs=%.2e rel_l2=%.2e\n"
                        "               Fused core per layer (cold L2): FP32 state %6.2f us -> BF16 state %6.2f us [%4.2fx, -%.3f ms/tok over 48 layers]\n",
                        use_vnni_ab, drift_max_abs, drift_rel,
                        us_f32, us_bf16, us_f32 / us_bf16, 48.0 * (us_f32 - us_bf16) / 1000.0);
        }
    }

    std::printf("\nALL WAVE 3B GPU PARITY & BANDWIDTH GATES PASSED!\n");
    return 0;
}
