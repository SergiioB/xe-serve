// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU proof test for the provably lossless two-stage certified lm_head
// (src/xe_core/certified_lm_head.hpp). No GPU, no Level-Zero headers.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_certified_lm_head_cpu.cpp -o /tmp/t_cert_lmhead
//   /tmp/t_cert_lmhead
//
// Asserts:
//  1. Packing round-trip: certified INT6-g128 layout, exact semantic residual radius,
//     exact per-row ||w - w_hat||_2 <= eps_row, and byte model.
//  2. 100+ distributions (Gaussian, Laplace, heavy-tailed Student-t-like, spiky outliers,
//     adversarial residual-aligned, ties/duplicates, flat logits): 0 missed top-1 and
//     0 missed top-64; every certified interval contains the exact BF16 score.
//  3. Exact bit-for-bit rescored logit equality vs the full BF16 reference for every
//     survivor and every true top-64 row (K = 1 and K = 64 thresholds).
//  4. Fail-closed full fallback: flat/Gumbel-Max sampling predicate and >12 % survivor
//     threshold fall back to the exact full BF16 matvec.
#include "xe_core/certified_lm_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <vector>

using namespace xe2::core;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what);
    }
}

uint16_t to_bf16(float f) { return cert_f32_to_bf16_rn(f); }

void topk_desc(const float* logits, int V, int K, std::vector<int>& ids, std::vector<float>& vals) {
    ids.clear();
    vals.clear();
    ids.reserve(static_cast<size_t>(std::min(K, V)));
    for (int v = 0; v < V; ++v) {
        if (!std::isfinite(logits[v])) continue;
        ids.push_back(v);
    }
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });
    if (static_cast<int>(ids.size()) > K) ids.resize(static_cast<size_t>(K));
    vals.reserve(ids.size());
    for (int v : ids) vals.push_back(logits[v]);
}

int missed_count(const std::vector<int>& truth, const std::vector<int>& got) {
    std::set<int> got_set(got.begin(), got.end());
    int miss = 0;
    for (int v : truth) {
        if (!got_set.count(v)) ++miss;
    }
    return miss;
}

// Build a BF16 weight row distribution.
enum class WKind { Gaussian, HeavyTail, LowRankTies, Flat };
void fill_weights(std::vector<uint16_t>& W, int V, int H, WKind kind, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.0f, 0.05f);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    W.resize(static_cast<size_t>(V) * H);
    if (kind == WKind::Flat) {
        std::fill(W.begin(), W.end(), to_bf16(0.01f));
        return;
    }
    std::vector<float> f(static_cast<size_t>(V) * H);
    for (int v = 0; v < V; ++v) {
        const float row_scale = (v % 17 == 0) ? 2.5f : 1.0f;
        for (int i = 0; i < H; ++i) {
            float w = g(rng) * row_scale;
            if (kind == WKind::HeavyTail && (v % 5 == 0) && (i % 31 == 0)) w *= 12.0f;
            if (kind == WKind::LowRankTies && v >= 8) {
                // Duplicate earlier rows to exercise exact ties.
                const int src = v % 8;
                w = f[static_cast<size_t>(src) * H + i];
            }
            f[static_cast<size_t>(v) * H + i] = w;
        }
    }
    for (size_t i = 0; i < f.size(); ++i) W[i] = to_bf16(f[i]);
}

int seed_mix(int seed, int k) {
    uint32_t h = static_cast<uint32_t>(seed) * 2654435761u + static_cast<uint32_t>(k) * 40503u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return static_cast<int>(h & 0x7fffffffu);
}

// Build a post-RMSNorm-like BF16 activation for the requested family.
void make_x(std::vector<uint16_t>& x_bf16, int H, int family, int seed, const uint16_t* W,
            int adversarial_row) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(H));
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(H));
    for (int i = 0; i < H; ++i) {
        switch (family % 7) {
            case 0: // Gaussian
                x[i] = g(rng);
                break;
            case 1: // Laplace
                {
                    const float p = std::max(1.0e-6f, u(rng));
                    const float sgn = (u(rng) < 0.5f) ? 1.0f : -1.0f;
                    x[i] = sgn * std::log(1.0f / p);
                }
                break;
            case 2: // Heavy-tailed Student-t-like (df=3)
                {
                    const float z = g(rng);
                    float c = 0.0f;
                    for (int k = 0; k < 3; ++k) {
                        const float v = g(rng);
                        c += v * v;
                    }
                    x[i] = z / std::sqrt(0.5f + c / 3.0f);
                }
                break;
            case 3: // spiky single outlier
                x[i] = g(rng) * 0.5f;
                break;
            case 4: // spiky 8 outliers
                x[i] = g(rng) * 0.7f;
                break;
            case 5: // spiky 32 outliers
                x[i] = g(rng) * 0.8f;
                break;
            default: // flat / near-uniform
                x[i] = (u(rng) < 0.5f ? 1.0f : -1.0f) * 0.2f;
                break;
        }
    }
    if (family % 7 == 3) x[static_cast<size_t>(seed) % H] = 20.0f;
    if (family % 7 == 4) {
        for (int k = 0; k < 8; ++k) x[static_cast<size_t>(seed_mix(seed, k)) % H] = (k & 1 ? -10.0f : 10.0f);
    }
    if (family % 7 == 5) {
        for (int k = 0; k < 32; ++k) x[static_cast<size_t>(seed_mix(seed, k + 17)) % H] = (k & 1 ? -5.0f : 5.0f);
    }
    if (family == 99) {
        // Adversarial: normalized residual direction of a chosen row (maximizes r_v . x).
        const CertifiedLmHeadPack pack = pack_certified_lm_head(W, adversarial_row + 1, H);
        if (pack.vocab == adversarial_row + 1 && !pack.packed_w.empty()) {
            std::vector<float> what(static_cast<size_t>(H));
            cert_dequant_row(pack, adversarial_row, what.data());
            for (int i = 0; i < H; ++i) {
                x[i] = cert_bf16_to_f32(W[static_cast<size_t>(adversarial_row) * H + i]) - what[static_cast<size_t>(i)];
            }
        }
    }
    // RMSNorm scale: ||x||_2 ~= sqrt(H).
    double n2 = 0.0;
    for (int i = 0; i < H; ++i) n2 += static_cast<double>(x[i]) * x[i];
    const float norm = static_cast<float>(std::sqrt(n2));
    const float target = std::sqrt(static_cast<float>(H));
    const float s = (norm > 0.0f) ? target / norm : inv_sqrt;
    for (int i = 0; i < H; ++i) x[i] *= s;
    x_bf16.resize(static_cast<size_t>(H));
    for (int i = 0; i < H; ++i) x_bf16[static_cast<size_t>(i)] = to_bf16(x[static_cast<size_t>(i)]);
}

} // namespace

int main() {
    // ------------------------------------------------------------------ 1. Packing round-trip
    {
        const int V = 64, H = 256;
        std::vector<uint16_t> W;
        fill_weights(W, V, H, WKind::Gaussian, 1234u);
        const CertifiedLmHeadPack pack = pack_certified_lm_head(W.data(), V, H);
        check(pack.vocab == V && pack.hidden == H && pack.groups == H / 128, "pack geometry");
        const size_t expect_words = static_cast<size_t>(V) * (H / 128) * 48u;
        check(pack.packed_w.size() == expect_words, "packed_w layout size");
        check(pack.scales.size() == static_cast<size_t>(V) * (H / 128), "scales size");
        check(pack.eps_row.size() == static_cast<size_t>(V), "eps_row size");
        const double expect_bpp = 6.0 / 8.0 + 2.0 / 128.0 + 4.0 / static_cast<double>(H);
        const double got_bpp = static_cast<double>(cert_packed_bytes(pack)) /
                               (static_cast<double>(V) * static_cast<double>(H));
        check(std::fabs(got_bpp - expect_bpp) < 1e-12, "byte model bpp == INT6-g128 + BF16 scale + FP32 radius");

        std::vector<float> what(static_cast<size_t>(H));
        double max_ratio = 0.0;
        bool eps_cert = true;
        for (int v = 0; v < V; ++v) {
            cert_dequant_row(pack, v, what.data());
            double r2 = 0.0;
            for (int i = 0; i < H; ++i) {
                const double w = cert_bf16_to_f32(W[static_cast<size_t>(v) * H + i]);
                const double r = w - static_cast<double>(what[static_cast<size_t>(i)]);
                r2 += r * r;
            }
            const double rl2 = std::sqrt(r2);
            if (!(pack.eps_row[static_cast<size_t>(v)] >= rl2)) eps_cert = false;
            if (rl2 > 0.0) max_ratio = std::max(max_ratio, static_cast<double>(pack.eps_row[static_cast<size_t>(v)]) / rl2);
            // Pack/dequant round trip: values are finite and within [-32,32] * scale.
            for (int g = 0; g < H / 128; ++g) {
                const float sc = cert_bf16_to_f32(pack.scales[static_cast<size_t>(v) * (H / 128) + g]);
                for (int i = 0; i < 128; ++i) {
                    const float got = what[static_cast<size_t>(g * 128 + i)];
                    if (!std::isfinite(got) || std::fabs(got) > 32.0f * sc + 1e-6f) eps_cert = false;
                }
            }
        }
        check(eps_cert, "row residual radius >= exact ||w - w_hat||_2 and dequant bounds");
        check(max_ratio < 1.5, "certified radius stays within 1.5x of exact residual norm");
    }

    // ------------------------------------------------------------------ 2. Certificate + exactness suite
    const int V = 1024, H = 256;
    const int kVec = 140; // >= 100 randomized + heavy-tail + adversarial + tie + flat
    std::vector<CertifiedLmHeadWorkspace> ws_by_thread(1);
    CertifiedLmHeadWorkspace& ws = ws_by_thread[0];
    ws.prepare(V);
    std::vector<float> ref(V), out(V);
    std::vector<uint16_t> x_bf16;
    std::vector<uint16_t> W;
    int tested_noncert = 0, tested_fallback = 0;
    int total_miss1 = 0, total_miss64 = 0;
    bool all_intervals = true, all_bitwise = true, all_topk_exact = true;

    for (int kind = 0; kind < 4; ++kind) {
        const WKind wk = kind == 0 ? WKind::Gaussian : kind == 1 ? WKind::HeavyTail
                       : kind == 2 ? WKind::LowRankTies : WKind::Flat;
        fill_weights(W, V, H, wk, 600u + static_cast<uint32_t>(kind) * 31u);
        const CertifiedLmHeadPack pack = pack_certified_lm_head(W.data(), V, H);
        for (int vec = 0; vec < kVec; ++vec) {
            const int fam = (kind == 3) ? 6 : (vec % 7);
            make_x(x_bf16, H, fam, 1000 + kind * 1000 + vec, W.data(), vec % V);
            bf16_lm_head_logits_ref(W.data(), x_bf16.data(), V, H, ref.data());
            for (int thr_k : {1, 64}) {
                CertifiedLmHeadTelemetry t = certified_bounds_and_survivors(pack, x_bf16.data(), thr_k, ws);
                check(t.certified_exact, "telemetry certified_exact");
                // Exact top-1 / top-64 truth.
                std::vector<int> ids64;
                std::vector<float> vals64;
                topk_desc(ref.data(), V, 64, ids64, vals64);
                const int truth1 = ids64[0];
                // Interval containment check (all rows) using exact scores.
                if (!t.fell_back_full) {
                    ++tested_noncert;
                    for (int v = 0; v < V; ++v) {
                        const double s = static_cast<double>(ref[static_cast<size_t>(v)]);
                        if (s < static_cast<double>(ws.lb[static_cast<size_t>(v)]) - 1e-6 ||
                            s > static_cast<double>(ws.ub[static_cast<size_t>(v)]) + 1e-6) {
                            all_intervals = false;
                            break;
                        }
                    }
                    // Survivor set must contain all true top-K rows for both K values.
                    std::set<int> surv(ws.survivors.begin(), ws.survivors.end());
                    if (thr_k == 1 && !surv.count(truth1)) {
                        total_miss1++;
                    }
                    if (thr_k == 64) {
                        for (int v : ids64) {
                            if (!surv.count(v)) ++total_miss64;
                        }
                    }
                }
                // Stage 2 rescoring.
                std::fill(out.begin(), out.end(), -std::numeric_limits<float>::infinity());
                const int rescored = certified_rescore_logits(W.data(), x_bf16.data(), V, H, ws, t, out.data());
                if (t.fell_back_full) {
                    ++tested_fallback;
                    check(rescored == V, "fallback rescores all V rows");
                } else {
                    check(rescored == t.survivor_count, "sparse rescore count matches survivor count");
                }
                // Bit-for-bit equality vs full BF16 reference on every rescored/survivor row.
                if (t.fell_back_full) {
                    for (int v = 0; v < V; ++v) {
                        if (std::memcmp(&out[static_cast<size_t>(v)], &ref[static_cast<size_t>(v)], sizeof(float)) != 0)
                            all_bitwise = false;
                    }
                } else {
                    for (int v : ws.survivors) {
                        if (std::memcmp(&out[static_cast<size_t>(v)], &ref[static_cast<size_t>(v)], sizeof(float)) != 0)
                            all_bitwise = false;
                    }
                }
                // Top-1 and top-64 from the certified tensor (non-survivors are -inf) must match truth.
                std::vector<int> gid1, gid64;
                std::vector<float> gval1, gval64;
                topk_desc(out.data(), V, 1, gid1, gval1);
                topk_desc(out.data(), V, 64, gid64, gval64);
                if (gid1.empty() || gid1[0] != truth1) {
                    if (thr_k == 1) ++total_miss1;
                    all_topk_exact = false;
                }
                if (thr_k == 64) {
                    if (missed_count(ids64, gid64) != 0) ++total_miss64;
                    if (gid64 != ids64) all_topk_exact = false;
                    if (gval64.size() != vals64.size()) all_topk_exact = false;
                    for (size_t i = 0; i < gval64.size() && i < vals64.size(); ++i) {
                        if (std::memcmp(&gval64[i], &vals64[i], sizeof(float)) != 0) all_topk_exact = false;
                    }
                }
                // Flat weight pack must fail closed once survivor fraction > 12%.
                if (kind == 3) {
                    check(t.fell_back_full, "flat-logit pack fails closed to full BF16");
                }
            }
        }
    }
    check(tested_noncert > 150, "tested >150 certified non-fallback steps");
    check(tested_fallback > 0, "flat distributions triggered fail-closed fallback");
    check(all_intervals, "Cauchy-Schwarz intervals contain every exact BF16 score");
    check(total_miss1 == 0, "0 missed top-1 across all distributions");
    check(total_miss64 == 0, "0 missed top-64 across all distributions");
    check(all_bitwise, "rescored logits bit-identical to full BF16 reference");
    check(all_topk_exact, "top-1/top-64 ordering and values bit-identical");

    // ------------------------------------------------------------------ 3. Adversarial residual-aligned x
    {
        // Construct a weight row and x aligned with its quantization residual so the coarse
        // score is maximally wrong; the certificate must still keep the row if it wins.
        const int Va = 256, Ha = 256;
        std::vector<uint16_t> Wa;
        fill_weights(Wa, Va, Ha, WKind::Gaussian, 777u);
        const CertifiedLmHeadPack pack = pack_certified_lm_head(Wa.data(), Va, Ha);
        std::vector<float> what(static_cast<size_t>(Ha));
        cert_dequant_row(pack, 3, what.data());
        std::vector<float> xf(static_cast<size_t>(Ha));
        double n2 = 0.0;
        for (int i = 0; i < Ha; ++i) {
            xf[static_cast<size_t>(i)] = cert_bf16_to_f32(Wa[static_cast<size_t>(3) * Ha + i]) - what[static_cast<size_t>(i)];
            n2 += static_cast<double>(xf[static_cast<size_t>(i)]) * xf[static_cast<size_t>(i)];
        }
        const float sc = (n2 > 0.0) ? static_cast<float>(std::sqrt(Ha / n2)) : 0.0f;
        std::vector<uint16_t> xb(static_cast<size_t>(Ha));
        for (int i = 0; i < Ha; ++i) xb[static_cast<size_t>(i)] = to_bf16(xf[static_cast<size_t>(i)] * sc);
        CertifiedLmHeadWorkspace wsa;
        wsa.prepare(Va);
        CertifiedLmHeadTelemetry t = certified_bounds_and_survivors(pack, xb.data(), 64, wsa);
        std::vector<float> r(Va), o(Va, -std::numeric_limits<float>::infinity());
        bf16_lm_head_logits_ref(Wa.data(), xb.data(), Va, Ha, r.data());
        certified_rescore_logits(Wa.data(), xb.data(), Va, Ha, wsa, t, o.data());
        std::vector<int> ids, got;
        std::vector<float> vals, gvals;
        topk_desc(r.data(), Va, 64, ids, vals);
        topk_desc(o.data(), Va, 64, got, gvals);
        check(missed_count(ids, got) == 0, "adversarial residual-aligned x: 0 missed top-64");
        for (int v : ids) {
            if (!t.fell_back_full) {
                check(std::memcmp(&o[static_cast<size_t>(v)], &r[static_cast<size_t>(v)], sizeof(float)) == 0,
                      "adversarial top-64 logit bit-exact");
            }
        }
    }

    // ------------------------------------------------------------------ 4. Sampling / fallback policy
    {
        CertifiedSamplingRequest greedy;
        greedy.temperature = 0.0f;
        check(!sampling_needs_full_distribution(greedy), "greedy T=0 does not need full distribution");
        CertifiedSamplingRequest topk;
        topk.temperature = 0.7f;
        topk.top_k = 64;
        check(!sampling_needs_full_distribution(topk), "top-k<=64 T>0 uses exact top-K rows");
        CertifiedSamplingRequest topk_wide;
        topk_wide.temperature = 0.7f;
        topk_wide.top_k = 0;
        check(sampling_needs_full_distribution(topk_wide), "top-k disabled needs full distribution");
        CertifiedSamplingRequest nucleus;
        nucleus.temperature = 0.9f;
        nucleus.top_p = 0.9f;
        nucleus.top_k = 64;
        check(sampling_needs_full_distribution(nucleus), "nucleus top-p needs full distribution");
        CertifiedSamplingRequest gumbel;
        gumbel.uses_gumbel_max = true;
        gumbel.temperature = 0.0f;
        check(sampling_needs_full_distribution(gumbel), "Gumbel-Max needs full distribution");
        CertifiedSamplingRequest high_temp;
        high_temp.temperature = 1.8f;
        high_temp.top_p = 1.0f;
        high_temp.top_k = 0;
        check(sampling_needs_full_distribution(high_temp), "high-temp flat sampling needs full distribution");
        check(!certified_survivor_within_limit(static_cast<int>(0.13f * V), V), ">12% survivors rejected");
        check(certified_survivor_within_limit(static_cast<int>(0.05f * V), V), "<=12% survivors accepted");
    }

    std::printf("test_certified_lm_head_cpu: %s (%d passed, %d failed; noncert steps=%d, fallback steps=%d)\n",
                g_fail ? "FAILED" : "OK", g_pass, g_fail, tested_noncert, tested_fallback);
    return g_fail ? 1 : 0;
}
