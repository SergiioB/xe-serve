// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Persistent AVX2+FMA hybrid CPU-Cold MXFP4 MoE evaluator for 3-tier NemoChonk decode (Flash 422B / 1x-GPU Nano 95B).
// Executes RAM-resident (Tier-2) routed MXFP4 experts (w1 + clamped_relu2 + w2) directly in host DDR4 (~40-45 GB/s)
// in parallel with GPU Wave 0 (VRAM experts) and NVMe io_uring reads, eliminating 11.5 MiB/expert PCIe H2D copies
// and VRAM probation-slot thrashing during M=1..4 decode/verify steps.

#include "adaptive_wait.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define NC_CPU_COLD_X86_64 1
#else
#define NC_CPU_COLD_X86_64 0
#endif

namespace xe2 {

struct NcCpuColdExpertJob {
    const uint8_t* w1 = nullptr;   // [I, L/2] packed e2m1
    const uint8_t* w1s = nullptr;  // [I, L/32] ue8m0
    const uint8_t* w2 = nullptr;   // [L, I/2] packed e2m1
    const uint8_t* w2s = nullptr;  // [L, I/32] ue8m0
    int count = 0;                 // 1..4 pairs sharing this expert
    int tok_idx[4] = {0, 0, 0, 0}; // row m in u_in [M, L]
    int mk_idx[4] = {0, 0, 0, 0};  // output row mk in y_out [M * TK, L]
};

class NcCpuColdPool {
public:
    static const char* isa_name() {
#if NC_CPU_COLD_X86_64 && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return "AVX2+FMA";
#endif
        return "scalar";
    }

    explicit NcCpuColdPool(int n_threads) {
        n_threads = std::max(1, std::min(16, n_threads));
        init_tables();
        n_workers_ = n_threads;
        workers_.reserve((size_t)n_workers_);
        for (int i = 0; i < n_workers_; ++i) {
            workers_.emplace_back([this, i] { worker_loop(i); });
        }
    }

    ~NcCpuColdPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_go_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    NcCpuColdPool(const NcCpuColdPool&) = delete;
    NcCpuColdPool& operator=(const NcCpuColdPool&) = delete;

    // Submit a batch of RAM-resident experts to evaluate asynchronously on CPU threads.
    // u_bf16: [M, L] BF16 (host pinned, must stay valid until wait()).
    // y_bf16: [total_jobs_pairs, L] BF16 flat output buffer (indexed by out_off[job] + p).
    void start_async(const uint16_t* u_bf16, int M, int L, int I,
                     float clamp_scale, float inv_clamp_scale,
                     std::vector<NcCpuColdExpertJob> jobs,
                     uint16_t* y_bf16) {
        if (jobs.empty()) {
            active_ = false;
            return;
        }
        // Convert [M, L] BF16 -> FP32 once on calling thread (~2 us for M<=4, L=1536)
        u_f32_.resize((size_t)M * (size_t)L);
        for (int i = 0; i < M * L; ++i) {
            uint32_t bits = static_cast<uint32_t>(u_bf16[i]) << 16;
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            u_f32_[(size_t)i] = f;
        }
        // Build flat output offsets and allocate intermediate h_f32 buffer [total_pairs, I]
        int total_pairs = 0;
        out_offs_.resize(jobs.size());
        for (size_t j = 0; j < jobs.size(); ++j) {
            out_offs_[j] = total_pairs;
            total_pairs += jobs[j].count;
        }
        h_f32_.resize((size_t)total_pairs * (size_t)I);
        jobs_ = std::move(jobs);
        L_ = L;
        I_ = I;
        clamp_scale_ = clamp_scale;
        inv_clamp_scale_ = inv_clamp_scale;
        y_bf16_ = y_bf16;
        // Partition work: each job is split into 4 W1 chunks + 2 W2 chunks? Simpler & zero sync:
        // Phase 1: W1 parallel across (job, row_block of 128); Phase 2: W2 parallel across (job, row_block of 64).
        // Even simpler with 1 barrier-free dispatch: each worker runs a dynamic atomic cursor over (job, chunk) for W1,
        // spins on a lightweight atomic phase barrier, then dynamic cursor for W2!
        const int w1_blk = 128;
        const int w2_blk = 64;
        w1_blocks_per_job_ = (I + w1_blk - 1) / w1_blk;
        w2_blocks_per_job_ = (L + w2_blk - 1) / w2_blk;
        total_w1_tasks_ = (int)jobs_.size() * w1_blocks_per_job_;
        total_w2_tasks_ = (int)jobs_.size() * w2_blocks_per_job_;
        w1_cursor_.store(0, std::memory_order_relaxed);
        w2_cursor_.store(0, std::memory_order_relaxed);
        w1_done_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        active_ = true;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++epoch_;
        }
        cv_go_.notify_all();
    }

    void wait() {
        if (!active_) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return done_workers_.load(std::memory_order_acquire) >= n_workers_; });
        active_ = false;
    }

    const std::vector<NcCpuColdExpertJob>& jobs() const { return jobs_; }
    const std::vector<int>& out_offs() const { return out_offs_; }

private:
    static inline float bf2f(uint16_t b) {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    static inline uint16_t f2bf(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }
    static inline float clamped_relu2(float v, float clamp_scale, float inv_clamp_scale) {
        if (v <= 0.0f) return 0.0f;
        const float z = v * inv_clamp_scale;
        const float t = (z >= 9.0f) ? 1.0f : std::tanh(z);
        const float c = bf2f(f2bf(clamp_scale * t));
        return bf2f(f2bf(c * c));
    }

    void init_tables() {
        static constexpr float kRaw[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        for (int i = 0; i < 16; ++i) e2m1_lut_[i] = kRaw[i];
        e8m0_half_[0] = 0.0f;
        e8m0_full_[0] = 0.0f;
        for (int e = 1; e < 256; ++e) {
            e8m0_full_[e] = std::ldexp(1.0f, e - 127);
            e8m0_half_[e] = std::ldexp(0.5f, e - 127);
        }
#if NC_CPU_COLD_X86_64 && (defined(__GNUC__) || defined(__clang__))
        has_avx2_ = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
#else
        has_avx2_ = false;
#endif
    }

#if NC_CPU_COLD_X86_64 && (defined(__GNUC__) || defined(__clang__))
    // 2-row unrolled AVX2+FMA MXFP4 GEMV (reads x once across 2 output rows + software prefetch -> ~2x DDR4 bandwidth!).
    __attribute__((target("avx2,fma")))
    void eval_mxfp4_2rows_avx2(const uint8_t* wrow0, const uint8_t* srow0,
                               const uint8_t* wrow1, const uint8_t* srow1,
                               const float* const* x_ptrs, int count, int K,
                               float* out0, float* out1) const {
        const int K32 = K >> 5;
        const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
        const float* x0 = x_ptrs[0];
        const float* x1 = (count > 1) ? x_ptrs[1] : x0;
        const float* x2 = (count > 2) ? x_ptrs[2] : x0;
        const float* x3 = (count > 3) ? x_ptrs[3] : x0;

        for (int kb = 0; kb < K32; ++kb) {
            const int woff = kb << 4;
            _mm_prefetch(reinterpret_cast<const char*>(wrow0 + woff + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wrow1 + woff + 256), _MM_HINT_T0);
            const int k = kb << 5;
            const __m256 xv0 = _mm256_loadu_ps(x0 + k +  0);
            const __m256 xv1 = _mm256_loadu_ps(x0 + k +  8);
            const __m256 xv2 = _mm256_loadu_ps(x0 + k + 16);
            const __m256 xv3 = _mm256_loadu_ps(x0 + k + 24);

            // Row 0
            {
                const __m256 vsc = _mm256_set1_ps(e8m0_half_[srow0[kb]]);
                const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow0 + woff));
                const __m128i w_ev = _mm_shuffle_epi8(lut, _mm_and_si128(pk, mask_lo));
                const __m128i w_od = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo));
                const __m128i w0_15 = _mm_unpacklo_epi8(w_ev, w_od);
                const __m128i w16_31 = _mm_unpackhi_epi8(w_ev, w_od);
                const __m256 wf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_15)), vsc);
                const __m256 wf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_15, 8))), vsc);
                const __m256 wf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16_31)), vsc);
                const __m256 wf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16_31, 8))), vsc);
                a00 = _mm256_fmadd_ps(xv0, wf0, a00);
                a00 = _mm256_fmadd_ps(xv1, wf1, a00);
                a00 = _mm256_fmadd_ps(xv2, wf2, a00);
                a00 = _mm256_fmadd_ps(xv3, wf3, a00);
                if (count > 1) {
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k +  0), wf0, a01);
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k +  8), wf1, a01);
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k + 16), wf2, a01);
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k + 24), wf3, a01);
                }
                if (count > 2) {
                    a02 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k +  0), wf0, a02);
                    a02 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k +  8), wf1, a02);
                    a02 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k + 16), wf2, a02);
                    a02 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k + 24), wf3, a02);
                }
                if (count > 3) {
                    a03 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k +  0), wf0, a03);
                    a03 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k +  8), wf1, a03);
                    a03 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k + 16), wf2, a03);
                    a03 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k + 24), wf3, a03);
                }
            }
            // Row 1
            {
                const __m256 vsc = _mm256_set1_ps(e8m0_half_[srow1[kb]]);
                const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow1 + woff));
                const __m128i w_ev = _mm_shuffle_epi8(lut, _mm_and_si128(pk, mask_lo));
                const __m128i w_od = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo));
                const __m128i w0_15 = _mm_unpacklo_epi8(w_ev, w_od);
                const __m128i w16_31 = _mm_unpackhi_epi8(w_ev, w_od);
                const __m256 wf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_15)), vsc);
                const __m256 wf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_15, 8))), vsc);
                const __m256 wf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16_31)), vsc);
                const __m256 wf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16_31, 8))), vsc);
                a10 = _mm256_fmadd_ps(xv0, wf0, a10);
                a10 = _mm256_fmadd_ps(xv1, wf1, a10);
                a10 = _mm256_fmadd_ps(xv2, wf2, a10);
                a10 = _mm256_fmadd_ps(xv3, wf3, a10);
                if (count > 1) {
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k +  0), wf0, a11);
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k +  8), wf1, a11);
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k + 16), wf2, a11);
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k + 24), wf3, a11);
                }
                if (count > 2) {
                    a12 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k +  0), wf0, a12);
                    a12 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k +  8), wf1, a12);
                    a12 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k + 16), wf2, a12);
                    a12 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k + 24), wf3, a12);
                }
                if (count > 3) {
                    a13 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k +  0), wf0, a13);
                    a13 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k +  8), wf1, a13);
                    a13 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k + 16), wf2, a13);
                    a13 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k + 24), wf3, a13);
                }
            }
        }
#define NC_STORE_HSUM256(V, DST, IDX) do { \
            __m128 _lo = _mm256_castps256_ps128((V)); \
            __m128 _hi = _mm256_extractf128_ps((V), 1); \
            __m128 _s = _mm_add_ps(_lo, _hi); \
            _s = _mm_hadd_ps(_s, _s); \
            _s = _mm_hadd_ps(_s, _s); \
            (DST)[(IDX)] = _mm_cvtss_f32(_s); \
        } while (0)
        NC_STORE_HSUM256(a00, out0, 0); NC_STORE_HSUM256(a10, out1, 0);
        if (count > 1) { NC_STORE_HSUM256(a01, out0, 1); NC_STORE_HSUM256(a11, out1, 1); }
        if (count > 2) { NC_STORE_HSUM256(a02, out0, 2); NC_STORE_HSUM256(a12, out1, 2); }
        if (count > 3) { NC_STORE_HSUM256(a03, out0, 3); NC_STORE_HSUM256(a13, out1, 3); }
#undef NC_STORE_HSUM256
    }

    __attribute__((target("avx2,fma")))
    void eval_mxfp4_row_avx2(const uint8_t* wrow, const uint8_t* srow,
                             const float* const* x_ptrs, int count, int K, float* out_vals) const {
        const int K32 = K >> 5;
        const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        const float* x0 = x_ptrs[0];
        const float* x1 = (count > 1) ? x_ptrs[1] : x0;
        const float* x2 = (count > 2) ? x_ptrs[2] : x0;
        const float* x3 = (count > 3) ? x_ptrs[3] : x0;

        for (int kb = 0; kb < K32; ++kb) {
            const __m256 vsc = _mm256_set1_ps(e8m0_half_[srow[kb]]);
            const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + (kb << 4)));
            const __m128i lo_nib = _mm_and_si128(pk, mask_lo);
            const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo);
            const __m128i w_even = _mm_shuffle_epi8(lut, lo_nib);
            const __m128i w_odd  = _mm_shuffle_epi8(lut, hi_nib);
            const __m128i w0_15  = _mm_unpacklo_epi8(w_even, w_odd);
            const __m128i w16_31 = _mm_unpackhi_epi8(w_even, w_odd);

            const __m256 wf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_15)), vsc);
            const __m256 wf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_15, 8))), vsc);
            const __m256 wf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16_31)), vsc);
            const __m256 wf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16_31, 8))), vsc);

            const int k = kb << 5;
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k +  0), wf0, acc0);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k +  8), wf1, acc0);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k + 16), wf2, acc0);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k + 24), wf3, acc0);
            if (count > 1) {
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k +  0), wf0, acc1);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k +  8), wf1, acc1);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k + 16), wf2, acc1);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k + 24), wf3, acc1);
            }
            if (count > 2) {
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k +  0), wf0, acc2);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k +  8), wf1, acc2);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k + 16), wf2, acc2);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k + 24), wf3, acc2);
            }
            if (count > 3) {
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k +  0), wf0, acc3);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k +  8), wf1, acc3);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k + 16), wf2, acc3);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k + 24), wf3, acc3);
            }
        }
#define NC_STORE_HSUM256(V, IDX) do { \
            __m128 _lo = _mm256_castps256_ps128((V)); \
            __m128 _hi = _mm256_extractf128_ps((V), 1); \
            __m128 _s = _mm_add_ps(_lo, _hi); \
            _s = _mm_hadd_ps(_s, _s); \
            _s = _mm_hadd_ps(_s, _s); \
            out_vals[(IDX)] = _mm_cvtss_f32(_s); \
        } while (0)
        NC_STORE_HSUM256(acc0, 0);
        if (count > 1) NC_STORE_HSUM256(acc1, 1);
        if (count > 2) NC_STORE_HSUM256(acc2, 2);
        if (count > 3) NC_STORE_HSUM256(acc3, 3);
#undef NC_STORE_HSUM256
    }
#endif

    void eval_mxfp4_2rows(const uint8_t* wrow0, const uint8_t* srow0,
                          const uint8_t* wrow1, const uint8_t* srow1,
                          const float* const* x_ptrs, int count, int K,
                          float* out0, float* out1) const {
#if NC_CPU_COLD_X86_64 && (defined(__GNUC__) || defined(__clang__))
        if (has_avx2_) {
            eval_mxfp4_2rows_avx2(wrow0, srow0, wrow1, srow1, x_ptrs, count, K, out0, out1);
            return;
        }
#endif
        eval_mxfp4_row(wrow0, srow0, x_ptrs, count, K, out0);
        eval_mxfp4_row(wrow1, srow1, x_ptrs, count, K, out1);
    }

    // Compute 1 output row dot product for 1..4 input vectors (reading MXFP4 weights ONCE across count=1..4!).
    void eval_mxfp4_row(const uint8_t* wrow, const uint8_t* srow,
                        const float* const* x_ptrs, int count, int K, float* out_vals) const {
#if NC_CPU_COLD_X86_64 && (defined(__GNUC__) || defined(__clang__))
        if (has_avx2_) {
            eval_mxfp4_row_avx2(wrow, srow, x_ptrs, count, K, out_vals);
            return;
        }
#endif
        const int K32 = K >> 5;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int kb = 0; kb < K32; ++kb) {
            const float sc = e8m0_full_[srow[kb]];
            const uint8_t* wp = wrow + (kb << 4);
            const int k = kb << 5;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = wp[i];
                const float w0 = e2m1_lut_[b & 15u] * sc;
                const float w1 = e2m1_lut_[b >> 4] * sc;
                for (int c = 0; c < count; ++c) {
                    acc[c] += x_ptrs[c][k + 2 * i] * w0 + x_ptrs[c][k + 2 * i + 1] * w1;
                }
            }
        }
        for (int c = 0; c < count; ++c) out_vals[c] = acc[c];
    }

    void worker_loop(int /*wid*/) {
        uint64_t my_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&] { return epoch_ != my_epoch; });
                my_epoch = epoch_;
                if (stop_) return;
            }
            const int L = L_;
            const int I = I_;
            const int L2 = L >> 1, L32 = L >> 5;
            const int I2 = I >> 1, I32 = I >> 5;
            const int w1_blk = 128;
            const int w2_blk = 64;

            // Phase 1: W1 + clamped_relu2
            while (true) {
                const int tid = w1_cursor_.fetch_add(1, std::memory_order_relaxed);
                if (tid >= total_w1_tasks_) break;
                const int ji = tid / w1_blocks_per_job_;
                const int bi = tid - ji * w1_blocks_per_job_;
                const auto& job = jobs_[(size_t)ji];
                const int r0 = bi * w1_blk;
                const int r1 = std::min(I, r0 + w1_blk);
                const float* x_ptrs[4];
                for (int c = 0; c < job.count; ++c) {
                    x_ptrs[c] = u_f32_.data() + (size_t)job.tok_idx[c] * (size_t)L;
                }
                const int hbase = out_offs_[(size_t)ji];
                int r = r0;
                for (; r + 1 < r1; r += 2) {
                    float v0[4], v1[4];
                    eval_mxfp4_2rows(job.w1 + (size_t)r * (size_t)L2, job.w1s + (size_t)r * (size_t)L32,
                                     job.w1 + (size_t)(r + 1) * (size_t)L2, job.w1s + (size_t)(r + 1) * (size_t)L32,
                                     x_ptrs, job.count, L, v0, v1);
                    for (int c = 0; c < job.count; ++c) {
                        h_f32_[(size_t)(hbase + c) * (size_t)I + (size_t)r] =
                            clamped_relu2(v0[c], clamp_scale_, inv_clamp_scale_);
                        h_f32_[(size_t)(hbase + c) * (size_t)I + (size_t)(r + 1)] =
                            clamped_relu2(v1[c], clamp_scale_, inv_clamp_scale_);
                    }
                }
                if (r < r1) {
                    float vals[4];
                    eval_mxfp4_row(job.w1 + (size_t)r * (size_t)L2,
                                   job.w1s + (size_t)r * (size_t)L32,
                                   x_ptrs, job.count, L, vals);
                    for (int c = 0; c < job.count; ++c) {
                        h_f32_[(size_t)(hbase + c) * (size_t)I + (size_t)r] =
                            clamped_relu2(vals[c], clamp_scale_, inv_clamp_scale_);
                    }
                }
            }
            // Wait for all workers to finish Phase 1 (batched pause-spin then yield -> no yield storm or dead-spin).
            w1_done_.fetch_add(1, std::memory_order_release);
            spin_until_bounded([&] { return w1_done_.load(std::memory_order_acquire) >= n_workers_; });

            // Phase 2: W2 -> y_bf16_
            while (true) {
                const int tid = w2_cursor_.fetch_add(1, std::memory_order_relaxed);
                if (tid >= total_w2_tasks_) break;
                const int ji = tid / w2_blocks_per_job_;
                const int bi = tid - ji * w2_blocks_per_job_;
                const auto& job = jobs_[(size_t)ji];
                const int r0 = bi * w2_blk;
                const int r1 = std::min(L, r0 + w2_blk);
                const int hbase = out_offs_[(size_t)ji];
                const float* h_ptrs[4];
                for (int c = 0; c < job.count; ++c) {
                    h_ptrs[c] = h_f32_.data() + (size_t)(hbase + c) * (size_t)I;
                }
                int r = r0;
                for (; r + 1 < r1; r += 2) {
                    float v0[4], v1[4];
                    eval_mxfp4_2rows(job.w2 + (size_t)r * (size_t)I2, job.w2s + (size_t)r * (size_t)I32,
                                     job.w2 + (size_t)(r + 1) * (size_t)I2, job.w2s + (size_t)(r + 1) * (size_t)I32,
                                     h_ptrs, job.count, I, v0, v1);
                    for (int c = 0; c < job.count; ++c) {
                        y_bf16_[(size_t)(hbase + c) * (size_t)L + (size_t)r] = f2bf(v0[c]);
                        y_bf16_[(size_t)(hbase + c) * (size_t)L + (size_t)(r + 1)] = f2bf(v1[c]);
                    }
                }
                if (r < r1) {
                    float vals[4];
                    eval_mxfp4_row(job.w2 + (size_t)r * (size_t)I2,
                                   job.w2s + (size_t)r * (size_t)I32,
                                   h_ptrs, job.count, I, vals);
                    for (int c = 0; c < job.count; ++c) {
                        y_bf16_[(size_t)(hbase + c) * (size_t)L + (size_t)r] = f2bf(vals[c]);
                    }
                }
            }

            if (done_workers_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_workers_) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    int n_workers_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    bool active_ = false;
    bool has_avx2_ = false;

    float e2m1_lut_[16]{};
    float e8m0_full_[256]{};
    float e8m0_half_[256]{};

    std::vector<float> u_f32_;
    std::vector<float> h_f32_;
    std::vector<NcCpuColdExpertJob> jobs_;
    std::vector<int> out_offs_;
    int L_ = 0, I_ = 0;
    float clamp_scale_ = 16.0f, inv_clamp_scale_ = 1.0f / 16.0f;
    uint16_t* y_bf16_ = nullptr;
    int w1_blocks_per_job_ = 0;
    int w2_blocks_per_job_ = 0;
    int total_w1_tasks_ = 0;
    int total_w2_tasks_ = 0;
    std::atomic<int> w1_cursor_{0};
    std::atomic<int> w2_cursor_{0};
    std::atomic<int> w1_done_{0};
    std::atomic<int> done_workers_{0};
};

} // namespace xe2
