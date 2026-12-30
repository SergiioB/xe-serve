// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Provably lossless two-stage certified lm_head (CPU reference + packer).
//
// For a BF16 head weight row w_v in R^D and post-final-RMSNorm activation x:
//   w_hat_v = INT6-g128 quantization of w_v
//   r_v     = w_v - w_hat_v,  eps_v >= ||r_v||_2 (certified FP32/24-bit radius)
// Then |w_v.x - w_hat_v.x| <= ||r_v||_2 * ||x||_2 <= B_v.  Stage 1 computes
// [lb_v, ub_v] = w_hat_v.x +/- B_v for every row; tau is the K-th largest lb.
// Every true top-K row satisfies ub_v >= tau, so rescoring only S = {v : ub_v >= tau}
// with the exact BF16 dot product is bit-identical to the full BF16 head for all
// top-K candidates (ndiff = 0).  If |S| / V exceeds the fail-closed threshold or the
// caller needs the full softmax distribution, the step falls back to the full head.
//
// The packed layout matches kernels/xe_certified_lm_head.cl exactly:
//   per row, per 128-weight group:
//     16 lanes x 8 weights, each weight biased 6-bit unsigned (u = q + 32, 1..63)
//     packed as three ushort words per lane, laid out [word=0..2][lane=0..15]
//     so each SIMD16 lane load is coalesced across the subgroup.
//   scales: BF16 per group (2 bytes / 128 weights).
//   eps_row: one certified FP32 radius per row.
// Zero dynamic allocations on the per-step hot path (reuse a prepared workspace).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace xe2::core {

inline constexpr int kCertLmHeadGroupSize = 128;
inline constexpr int kCertLmHeadLaneGroup = 8;
inline constexpr int kCertLmHeadInt6Bits = 6;
inline constexpr int kCertLmHeadInt6Max = 31;
inline constexpr int kCertLmHeadWordsPerLane = 3;
inline constexpr int kCertLmHeadMaxSurvivorK = 64;
inline constexpr float kCertLmHeadMaxSurvivorFraction = 0.12f;
inline constexpr float kCertLmHeadBoundMargin = 1.001f;
inline constexpr float kCertLmHeadBoundAdd = 1e-5f;
// 2^-24: FP32 unit roundoff used for the analytic coarse-GEMV accumulation radius.
inline constexpr double kCertLmHeadUnitRoundoff = 5.960464477539063e-08;

inline float cert_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t cert_f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline bool certified_lm_head_supported(int hidden) noexcept {
    return hidden > 0 && (hidden % kCertLmHeadGroupSize) == 0;
}

// Load-time quantization result. Vectors are sized once; no hot-path allocations.
struct CertifiedLmHeadPack {
    int vocab = 0;
    int hidden = 0;
    int groups = 0;
    std::vector<uint16_t> packed_w; // [vocab, groups, 3, 16]
    std::vector<uint16_t> scales;   // [vocab, groups] BF16
    std::vector<float> eps_row;     // [vocab] certified residual radius
};

inline constexpr size_t cert_packed_words_per_row(int groups) noexcept {
    return static_cast<size_t>(groups) * 48u;
}

inline size_t cert_packed_bytes(const CertifiedLmHeadPack& p) noexcept {
    return p.packed_w.size() * sizeof(uint16_t) + p.scales.size() * sizeof(uint16_t) +
           p.eps_row.size() * sizeof(float);
}

// Pack one BF16 row.  Returns the exact residual L2 norm in double for tests and diagnostics.
inline double cert_quantize_row(const uint16_t* w_bf16, int hidden, uint16_t* packed_row,
                                uint16_t* scales_row, float* eps_out,
                                double* what_norm_out = nullptr) noexcept {
    const int groups = hidden / kCertLmHeadGroupSize;
    double residual_sq = 0.0;
    double what_sq = 0.0;
    for (int g = 0; g < groups; ++g) {
        const int base = g * kCertLmHeadGroupSize;
        float wf[kCertLmHeadGroupSize];
        float amax = 0.0f;
        for (int i = 0; i < kCertLmHeadGroupSize; ++i) {
            wf[i] = cert_bf16_to_f32(w_bf16[base + i]);
            const float a = std::fabs(wf[i]);
            if (a > amax) amax = a;
        }
        const float raw_scale = amax / static_cast<float>(kCertLmHeadInt6Max);
        const uint16_t scale_bits = cert_f32_to_bf16_rn(raw_scale);
        const float scale = cert_bf16_to_f32(scale_bits);
        scales_row[g] = scale_bits;
        int q[kCertLmHeadGroupSize];
        for (int i = 0; i < kCertLmHeadGroupSize; ++i) {
            int qi = 0;
            if (scale > 0.0f) {
                const float v = wf[i] / scale;
                const float r = std::nearbyintf(v);
                const int ri = static_cast<int>(std::max(-static_cast<float>(kCertLmHeadInt6Max),
                                                         std::min(static_cast<float>(kCertLmHeadInt6Max), r)));
                qi = ri;
            }
            q[i] = qi;
            const float what = static_cast<float>(qi) * scale;
            const double r = static_cast<double>(wf[i]) - static_cast<double>(what);
            residual_sq += r * r;
            what_sq += static_cast<double>(what) * static_cast<double>(what);
        }
        // Lane l owns coordinates l*8 .. l*8+7 inside the 128-weight group.
        uint16_t* grp = packed_row + static_cast<size_t>(g) * 48u;
        for (int lane = 0; lane < 16; ++lane) {
            uint64_t bits = 0;
            for (int j = 0; j < 8; ++j) {
                const int u = q[lane * 8 + j] + 32; // biased unsigned 6-bit (1..63)
                bits |= (static_cast<uint64_t>(static_cast<uint32_t>(u) & 63u)) << (6 * j);
            }
            grp[lane] = static_cast<uint16_t>(bits & 0xFFFFu);
            grp[16 + lane] = static_cast<uint16_t>((bits >> 16) & 0xFFFFu);
            grp[32 + lane] = static_cast<uint16_t>((bits >> 32) & 0xFFFFu);
        }
    }
    const double residual_l2 = std::sqrt(residual_sq);
    const double what_l2 = std::sqrt(what_sq);
    if (what_norm_out) *what_norm_out = what_l2;
    // Analytic FP32 accumulation radius: gamma_H * ||w_hat||_2 with gamma_H = H*u/(1-H*u).
    const double u = kCertLmHeadUnitRoundoff;
    const double hu = static_cast<double>(hidden) * u;
    const double gamma = hu / (1.0 - hu);
    const double rho = residual_l2 + gamma * what_l2;
    // Round up to the next FP32 grid, then add a small safety margin.
    float eps = static_cast<float>(rho * 1.001 + 1e-6);
    if (!std::isfinite(eps)) eps = std::numeric_limits<float>::infinity();
    *eps_out = eps;
    return residual_l2;
}

inline CertifiedLmHeadPack pack_certified_lm_head(const uint16_t* w_bf16, int vocab, int hidden) {
    if (!w_bf16 || vocab <= 0 || !certified_lm_head_supported(hidden)) {
        return {};
    }
    CertifiedLmHeadPack pack;
    pack.vocab = vocab;
    pack.hidden = hidden;
    pack.groups = hidden / kCertLmHeadGroupSize;
    const size_t words_per_row = cert_packed_words_per_row(pack.groups);
    pack.packed_w.resize(static_cast<size_t>(vocab) * words_per_row);
    pack.scales.resize(static_cast<size_t>(vocab) * static_cast<size_t>(pack.groups));
    pack.eps_row.resize(static_cast<size_t>(vocab));
    for (int v = 0; v < vocab; ++v) {
        cert_quantize_row(w_bf16 + static_cast<size_t>(v) * hidden, hidden,
                          pack.packed_w.data() + static_cast<size_t>(v) * words_per_row,
                          pack.scales.data() + static_cast<size_t>(v) * pack.groups,
                          &pack.eps_row[static_cast<size_t>(v)]);
    }
    return pack;
}

// Reconstruct one packed row in FP32 (test/reference helper).
inline void cert_dequant_row(const CertifiedLmHeadPack& pack, int row, float* out) noexcept {
    const int groups = pack.groups;
    const uint16_t* packed_row = pack.packed_w.data() + static_cast<size_t>(row) * cert_packed_words_per_row(groups);
    const uint16_t* scales_row = pack.scales.data() + static_cast<size_t>(row) * groups;
    for (int g = 0; g < groups; ++g) {
        const float scale = cert_bf16_to_f32(scales_row[g]);
        const uint16_t* grp = packed_row + static_cast<size_t>(g) * 48u;
        for (int lane = 0; lane < 16; ++lane) {
            const uint64_t bits = static_cast<uint64_t>(grp[lane]) |
                                  (static_cast<uint64_t>(grp[16 + lane]) << 16) |
                                  (static_cast<uint64_t>(grp[32 + lane]) << 32);
            for (int j = 0; j < 8; ++j) {
                const int q = static_cast<int>((bits >> (6 * j)) & 63u) - 32;
                out[g * kCertLmHeadGroupSize + lane * 8 + j] = static_cast<float>(q) * scale;
            }
        }
    }
}

// Canonical CPU BF16 dot product.  Mirrors the 16-lane SIMD16 accumulation order of
// lm_head_bf16_gemv_softcap / xe_lmhead_rescore_bf16_sparse (lane owns chunks c = lane,
// lane + 16, ...; each chunk is 8 BF16 weights, accumulated in order j = 0..7).
inline float bf16_dot_row_ref(const uint16_t* wrow, const uint16_t* x, int hidden) noexcept {
    const int chunks = hidden >> 3;
    float lane_acc[16];
    for (int k = 0; k < 16; ++k) lane_acc[k] = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const int lane = c & 15;
        float s = lane_acc[lane];
        const uint16_t* wp = wrow + static_cast<size_t>(c) * 8u;
        const uint16_t* xp = x + static_cast<size_t>(c) * 8u;
        for (int j = 0; j < 8; ++j) {
            s = std::fma(cert_bf16_to_f32(xp[j]), cert_bf16_to_f32(wp[j]), s);
        }
        lane_acc[lane] = s;
    }
    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) sum += lane_acc[k];
    return sum;
}

inline void bf16_lm_head_logits_ref(const uint16_t* w_bf16, const uint16_t* x, int vocab,
                                    int hidden, float* out_logits) noexcept {
    for (int v = 0; v < vocab; ++v) {
        out_logits[v] = bf16_dot_row_ref(w_bf16 + static_cast<size_t>(v) * hidden, x, hidden);
    }
}

struct CertifiedLmHeadTelemetry {
    int vocab_rows = 0;
    int threshold_k = 1;
    int survivor_count = 0;
    double survivor_fraction = 0.0;
    float tau_lb = -std::numeric_limits<float>::infinity();
    uint64_t certified_steps = 0;
    uint64_t fallback_count = 0;
    bool fell_back_full = false;
    bool certified_exact = true; // the interval certificate included every top-K row
};

struct CertifiedLmHeadWorkspace {
    std::vector<float> shat;
    std::vector<float> lb;
    std::vector<float> ub;
    std::vector<int> survivors;
    std::vector<float> order_scratch; // K-th largest selection scratch
    uint64_t certified_steps = 0;
    uint64_t fallback_count = 0;

    void prepare(int vocab) {
        shat.resize(static_cast<size_t>(vocab));
        lb.resize(static_cast<size_t>(vocab));
        ub.resize(static_cast<size_t>(vocab));
        order_scratch.resize(static_cast<size_t>(vocab));
        survivors.clear();
        survivors.reserve(static_cast<size_t>(vocab));
    }
    bool ready(int vocab) const noexcept {
        return static_cast<int>(lb.size()) >= vocab && static_cast<int>(ub.size()) >= vocab &&
               static_cast<int>(order_scratch.size()) >= vocab &&
               survivors.capacity() >= static_cast<size_t>(vocab);
    }
};

// Fail-closed sampling predicate: full softmax / tail mass is needed whenever a caller
// uses Gumbel-Max, nucleus (top-p < 1), full-distribution temperature sampling, or an
// explicit full-logits request.  Greedy and top-k<=64 only need the exact top-K rows.
struct CertifiedSamplingRequest {
    bool uses_gumbel_max = false;
    bool requires_full_logits = false;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
};

inline bool sampling_needs_full_distribution(const CertifiedSamplingRequest& s) noexcept {
    if (s.uses_gumbel_max || s.requires_full_logits) return true;
    if (s.temperature > 0.0f) {
        if (s.top_p < 1.0f) return true;
        if (s.top_k <= 0 || s.top_k > kCertLmHeadMaxSurvivorK) return true;
    }
    return false;
}

inline bool certified_survivor_within_limit(int survivor_count, int vocab,
                                            float max_fraction = kCertLmHeadMaxSurvivorFraction) noexcept {
    if (vocab <= 0 || survivor_count < 0) return false;
    if (survivor_count > vocab) return false;
    return static_cast<double>(survivor_count) <=
           static_cast<double>(vocab) * static_cast<double>(max_fraction) + 1e-9;
}

// Stage 1 (CPU reference): compute interval bounds for every row and compact survivors
// with tau = K-th largest lower bound (K in 1..64).  Fails closed when the survivor
// fraction exceeds max_fraction; the caller then rescores the full BF16 head.
inline CertifiedLmHeadTelemetry certified_bounds_and_survivors(
    const CertifiedLmHeadPack& pack, const uint16_t* x_bf16, int threshold_k,
    CertifiedLmHeadWorkspace& ws,
    float max_fraction = kCertLmHeadMaxSurvivorFraction) {
    CertifiedLmHeadTelemetry t;
    const int V = pack.vocab;
    const int H = pack.hidden;
    t.vocab_rows = V;
    t.threshold_k = std::max(1, std::min(kCertLmHeadMaxSurvivorK, threshold_k));
    if (V <= 0 || !ws.ready(V) || !certified_lm_head_supported(H)) {
        t.certified_exact = false;
        return t;
    }
    double nx2 = 0.0;
    for (int i = 0; i < H; ++i) {
        const double xi = cert_bf16_to_f32(x_bf16[i]);
        nx2 += xi * xi;
    }
    const double normx = std::sqrt(nx2);
    const int groups = pack.groups;
    // Coarse scores and bounds.
    for (int v = 0; v < V; ++v) {
        const uint16_t* packed_row = pack.packed_w.data() + static_cast<size_t>(v) * cert_packed_words_per_row(groups);
        const uint16_t* scales_row = pack.scales.data() + static_cast<size_t>(v) * groups;
        double dot = 0.0;
        for (int g = 0; g < groups; ++g) {
            const float scale = cert_bf16_to_f32(scales_row[g]);
            const uint16_t* grp = packed_row + static_cast<size_t>(g) * 48u;
            for (int lane = 0; lane < 16; ++lane) {
                const uint64_t bits = static_cast<uint64_t>(grp[lane]) |
                                      (static_cast<uint64_t>(grp[16 + lane]) << 16) |
                                      (static_cast<uint64_t>(grp[32 + lane]) << 32);
                const int base = g * kCertLmHeadGroupSize + lane * 8;
                for (int j = 0; j < 8; ++j) {
                    const int q = static_cast<int>((bits >> (6 * j)) & 63u) - 32;
                    dot += static_cast<double>(static_cast<float>(q) * scale) *
                           static_cast<double>(cert_bf16_to_f32(x_bf16[base + j]));
                }
            }
        }
        const float shat = static_cast<float>(dot);
        const double bound_d = normx * static_cast<double>(pack.eps_row[static_cast<size_t>(v)]) *
                                   static_cast<double>(kCertLmHeadBoundMargin) +
                               static_cast<double>(kCertLmHeadBoundAdd);
        const float bound = static_cast<float>(bound_d);
        ws.shat[static_cast<size_t>(v)] = shat;
        ws.lb[static_cast<size_t>(v)] = shat - bound;
        ws.ub[static_cast<size_t>(v)] = shat + bound;
    }
    // tau = K-th largest lower bound (deterministic nth_element on a copy).
    std::memcpy(ws.order_scratch.data(), ws.lb.data(), static_cast<size_t>(V) * sizeof(float));
    const int k1 = t.threshold_k - 1;
    std::nth_element(ws.order_scratch.begin(), ws.order_scratch.begin() + k1, ws.order_scratch.end(),
                     [](float a, float b) { return a > b; });
    const float tau = ws.order_scratch[static_cast<size_t>(k1)];
    t.tau_lb = tau;
    ws.survivors.clear();
    for (int v = 0; v < V; ++v) {
        if (ws.ub[static_cast<size_t>(v)] >= tau) ws.survivors.push_back(v);
    }
    t.survivor_count = static_cast<int>(ws.survivors.size());
    t.survivor_fraction = static_cast<double>(t.survivor_count) / static_cast<double>(V);
    if (!certified_survivor_within_limit(t.survivor_count, V, max_fraction)) {
        t.fell_back_full = true;
        ++ws.fallback_count;
        t.fallback_count = ws.fallback_count;
        ++ws.certified_steps;
        t.certified_steps = ws.certified_steps;
        ws.survivors.clear();
        return t;
    }
    ++ws.certified_steps;
    t.certified_steps = ws.certified_steps;
    t.fallback_count = ws.fallback_count;
    return t;
}

// Stage 2 (CPU reference): exact BF16 rescoring of survivor rows only.  On a fail-closed
// fallback the full BF16 head is rescored.  Writes exact reference logits to out_logits;
// non-survivors are left untouched (the GPU kernel pre-fills them with -inf in stage 1).
inline int certified_rescore_logits(const uint16_t* w_bf16, const uint16_t* x_bf16, int vocab,
                                    int hidden, const CertifiedLmHeadWorkspace& ws,
                                    const CertifiedLmHeadTelemetry& t, float* out_logits) noexcept {
    int rescored = 0;
    if (t.fell_back_full) {
        for (int v = 0; v < vocab; ++v) {
            out_logits[v] = bf16_dot_row_ref(w_bf16 + static_cast<size_t>(v) * hidden, x_bf16, hidden);
            ++rescored;
        }
        return rescored;
    }
    for (int v : ws.survivors) {
        out_logits[v] = bf16_dot_row_ref(w_bf16 + static_cast<size_t>(v) * hidden, x_bf16, hidden);
        ++rescored;
    }
    return rescored;
}

} // namespace xe2::core
