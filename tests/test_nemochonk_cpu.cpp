// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "hardware_policy.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_cold.hpp"
#include "nemochonk_exl3.hpp"
#include "nemochonk_tier_io.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline float bf2f(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float bfr(float f) { return bf2f(f2bf(f)); }
inline float sigmoidf_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf_ref(float x) { return x * sigmoidf_ref(x); }
inline float softplus_ref(float x) { return x <= 20.0f ? std::log(1.0f + std::exp(x)) : x; }

// Exact OCP E2M1 table (4-bit signed float: bit3=sign, bits2..0=mag)
inline float e2m1_to_f(uint8_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kMag[c & 7u];
    return (c & 8u) ? -v : v;
}
inline float e8m0_to_f(uint8_t c) {
    if (c == 0u) return std::ldexp(1.0f, -127);
    uint32_t u = ((uint32_t)c) << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float pow2_ceil(float v) {
    if (v <= 0.0f) return 0.0f;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    uint32_t bits = (b + 0x007FFFFFu) & 0x7F800000u;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline uint8_t f_to_e4m3(float x) {
    uint32_t ux;
    std::memcpy(&ux, &x, 4);
    uint32_t sign = (ux >> 24) & 0x80u;
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a < std::ldexp(1.0f, -6)) {
        uint32_t m = (uint32_t)std::nearbyint(a * 512.0f);
        return (uint8_t)(sign | m);
    }
    uint32_t b;
    std::memcpy(&b, &a, 4);
    uint32_t r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint32_t e = (r >> 23) - 120u;
    return (uint8_t)(sign | (e << 3) | ((r >> 20) & 7u));
}
inline float e4m3_to_f(uint8_t c) {
    uint32_t sign = c & 0x80u;
    uint32_t exp = (c >> 3) & 0x0Fu;
    uint32_t man = c & 0x07u;
    float val = (exp == 0) ? std::ldexp((float)man, -9) : std::ldexp(1.0f + (float)man / 8.0f, (int)exp - 7);
    return sign ? -val : val;
}

void test_config_nano_and_flash() {
    const std::string nano_json = R"({
      "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
      "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
      "tied_embeddings": false, "max_position_embeddings": 1048576,
      "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
      "unemb_logits_in_fp32": true,
      "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
      "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64,
              "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null},
              "num_householder": 3},
      "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1}}},
      "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true,
              "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true},
      "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_shared_experts": 1,
              "expert_latent_dim": 768, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
              "expert_hidden_dim": 4096, "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID",
              "use_load_balancing_bias": true, "router_bias_space": "score", "experts_fake_quant": "mxfp4"},
      "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true, "norm_strategy": "megatron",
              "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": false}},
      "converted": {"PackMxfp4RoutedExperts": true}
    })";
    auto nano = xe2::NemoChonkConfig::from_json_text(nano_json);
    assert(nano.num_blocks() == 40);
    assert(nano.num_gdp_layers == 32);
    assert(nano.num_dsa_layers == 8);
    assert(nano.num_moe_layers == 28);
    assert(nano.num_dense_ffn_layers == 4);
    assert(!nano.router_bias_on_logits);
    assert(!nano.gdp_has_decay_lower_bound);
    assert(nano.blocks[0].is_gdp && nano.blocks[0].ffn == xe2::NemoChonkFfnKind::Dense && nano.blocks[0].ffn_sublayer == 1);
    assert(nano.blocks[2].is_gdp && nano.blocks[2].ffn == xe2::NemoChonkFfnKind::None && nano.blocks[2].ffn_sublayer == -1);
    assert(!nano.blocks[3].is_gdp && nano.blocks[3].mixer_sublayer == 5 &&
           nano.blocks[3].ffn == xe2::NemoChonkFfnKind::ShortcutMoe && nano.blocks[3].ffn_sublayer == 5);

    const std::string flash_json = R"({
      "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
      "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
      "tied_embeddings": false, "max_position_embeddings": 1048576,
      "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
      "unemb_logits_in_fp32": true,
      "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
      "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64,
              "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": -20.0},
              "num_householder": 3},
      "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1}}},
      "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "match_nope": true,
              "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true},
      "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_shared_experts": 1,
              "expert_latent_dim": 1536, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
              "expert_hidden_dim": 7168, "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID",
              "use_load_balancing_bias": true, "router_bias_space": "logit", "experts_fake_quant": "mxfp4"},
      "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "norm_strategy": "megatron",
              "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": false}},
      "converted": {"PackMxfp4RoutedExperts": true}
    })";
    auto flash = xe2::NemoChonkConfig::from_json_text(flash_json);
    assert(flash.num_blocks() == 52);
    assert(flash.num_gdp_layers == 40);
    assert(flash.num_dsa_layers == 12);
    assert(flash.num_moe_layers == 36);
    assert(flash.num_dense_ffn_layers == 4);
    assert(flash.router_bias_on_logits);
    assert(flash.gdp_has_decay_lower_bound && flash.gdp_decay_lower_bound == -20.0f);
    assert(!flash.mtp_shortcut_moe);

    // Fail-closed test: reject unsupported ffn_type
    bool caught = false;
    try {
        std::string bad = nano_json;
        auto pos = bad.find("squared_relu");
        bad.replace(pos, 12, "swiglu");
        (void)xe2::NemoChonkConfig::from_json_text(bad);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    assert(caught);
}

void test_gdp_householder3_vs_expanded_gdn() {
    // Verify fused 3-Householder GDP recurrence is identical to 3 expanded GDN steps
    // with expanded_g = [g, 0, 0] and expanded_q = [0, 0, q].
    constexpr int T = 7, DK = 128, DV = 64, H = 3;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> q(T * DK), k(T * H * DK), v(T * H * DV), g(T), beta(T * H);
    for (auto& x : q) x = bfr(nd(rng));
    for (auto& x : k) x = bfr(nd(rng));
    for (auto& x : v) x = bfr(nd(rng));
    for (int t = 0; t < T; ++t) g[t] = -0.3f * softplus_ref(nd(rng));
    for (auto& x : beta) x = sigmoidf_ref(nd(rng));

    // Path A: Native GDP (decay once, 3 Householder updates, read once)
    std::vector<float> S_a(DV * DK, 0.0f);
    std::vector<float> out_a(T * DV, 0.0f);
    const float qscale = 1.0f / std::sqrt((float)DK);
    for (int t = 0; t < T; ++t) {
        float dec = std::exp(g[t]);
        for (float& s : S_a) s *= dec;
        for (int r = 0; r < H; ++r) {
            const float* kr = &k[(t * H + r) * DK];
            const float* vr = &v[(t * H + r) * DV];
            float n2 = 0.0f;
            for (int i = 0; i < DK; ++i) n2 += kr[i] * kr[i];
            float inv = 1.0f / std::sqrt(n2 + 1e-6f);
            float kn[DK];
            for (int i = 0; i < DK; ++i) kn[i] = kr[i] * inv;
            float br = beta[t * H + r];
            for (int j = 0; j < DV; ++j) {
                float pred = 0.0f;
                for (int i = 0; i < DK; ++i) pred += S_a[j * DK + i] * kn[i];
                float delta = br * (vr[j] - pred);
                for (int i = 0; i < DK; ++i) S_a[j * DK + i] += delta * kn[i];
            }
        }
        const float* qt = &q[t * DK];
        float qn2 = 0.0f;
        for (int i = 0; i < DK; ++i) qn2 += qt[i] * qt[i];
        float qinv = qscale / std::sqrt(qn2 + 1e-6f);
        for (int j = 0; j < DV; ++j) {
            float acc = 0.0f;
            for (int i = 0; i < DK; ++i) acc += S_a[j * DK + i] * (qt[i] * qinv);
            out_a[t * DV + j] = acc;
        }
    }

    // Path B: Expanded 3T-step standard GDN (exact reference from gdp.py:_expand_householder_updates)
    std::vector<float> S_b(DV * DK, 0.0f);
    std::vector<float> out_b(T * DV, 0.0f);
    for (int step = 0; step < T * H; ++step) {
        int t = step / H;
        int r = step % H;
        float gs = (r == 0) ? g[t] : 0.0f;
        float dec = std::exp(gs);
        for (float& s : S_b) s *= dec;
        const float* kr = &k[step * DK];
        const float* vr = &v[step * DV];
        float n2 = 0.0f;
        for (int i = 0; i < DK; ++i) n2 += kr[i] * kr[i];
        float inv = 1.0f / std::sqrt(n2 + 1e-6f);
        float kn[DK];
        for (int i = 0; i < DK; ++i) kn[i] = kr[i] * inv;
        float br = beta[step];
        for (int j = 0; j < DV; ++j) {
            float pred = 0.0f;
            for (int i = 0; i < DK; ++i) pred += S_b[j * DK + i] * kn[i];
            float delta = br * (vr[j] - pred);
            for (int i = 0; i < DK; ++i) S_b[j * DK + i] += delta * kn[i];
        }
        if (r == H - 1) {
            const float* qt = &q[t * DK];
            float qn2 = 0.0f;
            for (int i = 0; i < DK; ++i) qn2 += qt[i] * qt[i];
            float qinv = qscale / std::sqrt(qn2 + 1e-6f);
            for (int j = 0; j < DV; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < DK; ++i) acc += S_b[j * DK + i] * (qt[i] * qinv);
                out_b[t * DV + j] = acc;
            }
        }
    }
    for (size_t i = 0; i < out_a.size(); ++i) assert(out_a[i] == out_b[i]);
    for (size_t i = 0; i < S_a.size(); ++i) assert(S_a[i] == S_b[i]);
}

void test_wide_residual_and_clamped_relu2() {
    constexpr int D = 64;
    float streams[3][D];
    float update[D];
    for (int d = 0; d < D; ++d) {
        update[d] = 0.01f * (float)(d - 32);
        for (int s = 0; s < 3; ++s) streams[s][d] = 0.1f * (float)(s + 1);
    }
    float w_logit[3] = {-4.5f, 0.0f, 1.0f};
    float r_logit[3] = {0.0f, 1.0f, -1.0f};
    float ret_logit[3] = {6.9f, 2.0f, -2.0f};
    constexpr float max_forget = 0.1f;

    float mix[D] = {};
    for (int s = 0; s < 3; ++s) {
        float w = 2.0f * sigmoidf_ref(w_logit[s]);
        float ret = 1.0f - max_forget * sigmoidf_ref(-ret_logit[s]);
        float rd = bfr(sigmoidf_ref(r_logit[s]));
        for (int d = 0; d < D; ++d) {
            streams[s][d] = bfr(streams[s][d] * ret + update[d] * w);
            mix[d] += rd * streams[s][d];
        }
    }
    assert(std::isfinite(mix[0]) && std::isfinite(mix[D - 1]));

    // Clamped ReLU2: relu(16 * tanh(x/16))^2
    auto cr2 = [](float x) {
        float c = 16.0f * std::tanh(x / 16.0f);
        float r = c > 0.0f ? c : 0.0f;
        return r * r;
    };
    assert(cr2(-5.0f) == 0.0f);
    assert(cr2(0.0f) == 0.0f);
    assert(std::fabs(cr2(1000.0f) - 256.0f) < 1e-4f);
    assert(std::fabs(cr2(1.0f) - std::pow(16.0f * std::tanh(1.0f / 16.0f), 2.0f)) < 1e-6f);
}

void test_mxfp4_and_fp8_kv_roundtrip() {
    // Verify OCP MXFP4 (lo nibble = even col, hi nibble = odd col, ue8m0 scale per 32)
    uint8_t packed[16];
    for (int i = 0; i < 16; ++i) packed[i] = (uint8_t)((i & 0xF) | (((15 - i) & 0xF) << 4));
    uint8_t scale_u8 = 128; // 2^(128-127) = 2.0
    float sc = e8m0_to_f(scale_u8);
    assert(sc == 2.0f);
    assert(e2m1_to_f(packed[0] & 0xF) * sc == 0.0f);
    assert(e2m1_to_f(packed[0] >> 4) * sc == -12.0f); // 0xF = -6.0 * 2.0

    // Verify 528-byte FP8 KV cache quantization (128-elem groups, pow2_ceil scale)
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    float vec[128];
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) { vec[i] = nd(rng); amax = std::max(amax, std::fabs(vec[i])); }
    float kscale = pow2_ceil(std::max(amax, 1e-10f) / 448.0f);
    float inv = kscale == 0.0f ? 0.0f : 1.0f / kscale;
    float max_rel = 0.0f;
    for (int i = 0; i < 128; ++i) {
        uint8_t q = f_to_e4m3(vec[i] * inv);
        float dq = e4m3_to_f(q) * kscale;
        max_rel = std::max(max_rel, std::fabs(dq - vec[i]) / std::max(amax, 1e-6f));
    }
    assert(max_rel < 0.08f);
}

void test_router_score_vs_logit_bias() {
    constexpr int E = 512, K = 10;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> logits(E), bias(E);
    for (int i = 0; i < E; ++i) { logits[i] = nd(rng); bias[i] = 0.25f * nd(rng); }

    auto route = [&](bool on_logits) {
        std::vector<std::pair<float, int>> keys(E);
        for (int i = 0; i < E; ++i) {
            float k = on_logits ? (logits[i] + bias[i]) : (sigmoidf_ref(logits[i]) + bias[i]);
            keys[i] = {k, -i}; // higher key wins; tie-break: smaller expert index wins
        }
        std::partial_sort(keys.begin(), keys.begin() + K, keys.end(),
                          [](const auto& a, const auto& b) { return a > b; });
        std::vector<int> ids(K);
        std::vector<float> w(K);
        float sum = 0.0f;
        for (int j = 0; j < K; ++j) {
            ids[j] = -keys[j].second;
            w[j] = sigmoidf_ref(logits[ids[j]]);
            sum += w[j];
        }
        for (int j = 0; j < K; ++j) w[j] = (w[j] / sum) * 3.16f;
        float wsum = 0.0f;
        for (float v : w) wsum += v;
        assert(std::fabs(wsum - 3.16f) < 1e-5f);
        return ids;
    };
    auto ids_score = route(false);
    auto ids_logit = route(true);
    assert(ids_score.size() == K && ids_logit.size() == K);
}

void test_cpu_cold_mxfp4_parity() {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const int M = 4, L = 128, I = 256;
    const float clamp = 16.0f, inv_clamp = 1.0f / 16.0f;
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> exp_d(120, 130);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<uint16_t> u_bf16((size_t)M * L);
    for (auto& v : u_bf16) v = f2bf(nd(rng));

    std::vector<uint8_t> w1((size_t)I * (L / 2)), w1s((size_t)I * (L / 32));
    std::vector<uint8_t> w2((size_t)L * (I / 2)), w2s((size_t)L * (I / 32));
    for (auto& b : w1) b = (uint8_t)byte_d(rng);
    for (auto& b : w1s) b = (uint8_t)exp_d(rng);
    for (auto& b : w2) b = (uint8_t)byte_d(rng);
    for (auto& b : w2s) b = (uint8_t)exp_d(rng);

    xe2::NcCpuColdPool pool(4);
    xe2::NcCpuColdExpertJob job;
    job.w1 = w1.data(); job.w1s = w1s.data();
    job.w2 = w2.data(); job.w2s = w2s.data();
    job.count = 4;
    for (int c = 0; c < 4; ++c) { job.tok_idx[c] = c; job.mk_idx[c] = c; }
    std::vector<uint16_t> y_out((size_t)M * L, 0);
    pool.start_async(u_bf16.data(), M, L, I, clamp, inv_clamp, {job}, y_out.data());
    pool.wait();

    // Scalar reference check
    float max_err = 0.0f;
    for (int c = 0; c < M; ++c) {
        std::vector<float> h(I, 0.0f);
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int kb = 0; kb < L / 32; ++kb) {
                float sc = std::ldexp(1.0f, (int)w1s[(size_t)r * (L / 32) + kb] - 127);
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = w1[(size_t)r * (L / 2) + kb * 16 + i];
                    acc += bf2f(u_bf16[(size_t)c * L + kb * 32 + 2 * i]) * (kE2M1[b & 15] * sc);
                    acc += bf2f(u_bf16[(size_t)c * L + kb * 32 + 2 * i + 1]) * (kE2M1[b >> 4] * sc);
                }
            }
            if (acc > 0.0f) {
                float cc = bf2f(f2bf(clamp * std::tanh(acc * inv_clamp)));
                h[r] = bf2f(f2bf(cc * cc));
            }
        }
        for (int r = 0; r < L; ++r) {
            float acc = 0.0f;
            for (int kb = 0; kb < I / 32; ++kb) {
                float sc = std::ldexp(1.0f, (int)w2s[(size_t)r * (I / 32) + kb] - 127);
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = w2[(size_t)r * (I / 2) + kb * 16 + i];
                    acc += h[kb * 32 + 2 * i] * (kE2M1[b & 15] * sc);
                    acc += h[kb * 32 + 2 * i + 1] * (kE2M1[b >> 4] * sc);
                }
            }
            float ref = bf2f(f2bf(acc));
            float got = bf2f(y_out[(size_t)c * L + r]);
            max_err = std::max(max_err, std::fabs(ref - got));
        }
    }
    assert(max_err <= 1e-2f);
}

void test_exl3_hf_config_parsing() {
    const std::string hf_nano_260 = R"({
      "model_type": "nemochonk",
      "num_hidden_layers": 40,
      "quantization_config": {
        "quant_method": "exl3",
        "version": "1.7.4",
        "bits": 2.6,
        "head_bits": 4,
        "codebook": "mul1",
        "vision_bits": 6,
        "mtp_bits": 2
      },
      "text_config": {
        "model_type": "nemochonk_text",
        "hidden_size": 3072,
        "num_hidden_layers": 40,
        "head_dim": 256,
        "intermediate_size": 12288,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-5,
        "vocab_size": 262144,
        "tie_word_embeddings": false,
        "max_position_embeddings": 1048576,
        "ffn_type": "squared_relu",
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "gdp_n_qk_heads": 24,
        "gdp_n_v_heads": 24,
        "gdp_qk_head_dim": 128,
        "gdp_v_head_dim": 64,
        "gdp_conv_kernel_size": 4,
        "gdp_num_householder": 3,
        "wide_residual_num_streams": 3,
        "wide_residual_retention_max_forget": 0.1,
        "dsa_topk": 2048,
        "dsa_n_heads": 4,
        "dsa_head_dim": 128,
        "dsa_norm_eps": 1e-6,
        "dsa_fp8_indexer": true,
        "dsa_fp8_kv_cache": true,
        "moe_num_experts": 512,
        "moe_num_experts_per_tok": 10,
        "moe_num_shared_experts": 1,
        "moe_expert_latent_dim": 768,
        "moe_expert_latent_rms_norm": true,
        "moe_shortcut_pos1": true,
        "moe_expert_hidden_dim": 4096,
        "moe_routed_scale": 3.16,
        "moe_use_load_balancing_bias": true,
        "moe_router_bias_space": "score",
        "moe_packed_mxfp4": true,
        "squared_relu_tanh_clamp_scale": 16.0,
        "mtp_num_hidden_layers": 1,
        "mtp_depth": 3,
        "mtp_is_moe": true,
        "mtp_shortcut_moe": true,
        "mtp_dsa_topk": 2048,
        "mtp_dsa_n_heads": 4,
        "mtp_dsa_head_dim": 128,
        "mtp_dsa_fp8_kv_cache": false
      }
    })";
    auto cfg = xe2::NemoChonkConfig::from_hf_config_json(hf_nano_260);
    assert(cfg.is_exl3());
    assert(cfg.exl3_codebook == "mul1");
    assert(std::fabs(cfg.exl3_bits - 2.6) < 1e-6);
    assert(cfg.exl3_head_bits == 4);
    assert(cfg.exl3_mtp_bits == 2);
    assert(cfg.dim == 3072);
    assert(cfg.num_blocks() == 40);
    assert(cfg.num_gdp_layers == 32);
    assert(cfg.num_dsa_layers == 8);
    assert(cfg.num_moe_layers == 28);
    assert(cfg.num_dense_ffn_layers == 4);
    assert(cfg.hybrid_layer_pattern.size() == 72);
    assert(cfg.has_mtp && cfg.mtp_shortcut_moe);
    assert(xe2::NemoChonkConfig::is_nemochonk_hf_config_json(hf_nano_260));

    // sc_2.12bpw variant + non-default wide_residual_retention_max_forget
    std::string hf_nano_212 = hf_nano_260;
    hf_nano_212.replace(hf_nano_212.find("\"bits\": 2.6"), 11, "\"bits\": 2.12");
    hf_nano_212.replace(hf_nano_212.find("\"head_bits\": 4"), 14, "\"head_bits\": 3");
    hf_nano_212.replace(hf_nano_212.find("\"wide_residual_retention_max_forget\": 0.1"), 41,
                        "\"wide_residual_retention_max_forget\": 0.25");
    auto cfg212 = xe2::NemoChonkConfig::from_hf_config_json(hf_nano_212);
    assert(cfg212.is_exl3());
    assert(std::fabs(cfg212.exl3_bits - 2.12) < 1e-6);
    assert(cfg212.exl3_head_bits == 3);
    assert(std::fabs(cfg212.wide_residual_max_forget - 0.25f) < 1e-6f);

    // Hardened extract_json_top_string: must NOT grab next key name when value is null/number
    {
        std::string val;
        const std::string null_head = R"({"quant_method": null, "codebook": "mul1"})";
        assert(!xe2::NemoChonkConfig::extract_json_top_string(null_head, "quant_method", val));
        assert(xe2::NemoChonkConfig::extract_json_top_string(null_head, "codebook", val) && val == "mul1");
        const std::string after_ts = R"({"tensor_storage": {"x": {"codebook": "mcg"}}})";
        assert(!xe2::NemoChonkConfig::extract_json_top_string(after_ts, "codebook", val));
        // Numeric metadata extracted from quantization_config.json head when omitted from config.json
        std::string no_qc = hf_nano_260;
        const size_t q0 = no_qc.find("\"quantization_config\"");
        const size_t q1 = no_qc.find("\"text_config\"");
        no_qc.erase(q0, q1 - q0);
        const std::string qhead = R"({"quant_method": "exl3", "codebook": "mul1", "bits": 2.6, "head_bits": 4, "mtp_bits": 2, "tensor_storage": {}})";
        auto cfg_qh = xe2::NemoChonkConfig::from_hf_config_json(no_qc, qhead);
        assert(cfg_qh.is_exl3());
        assert(std::fabs(cfg_qh.exl3_bits - 2.6) < 1e-6);
        assert(cfg_qh.exl3_head_bits == 4 && cfg_qh.exl3_mtp_bits == 2);
    }

    // Large "tensor_storage" (>8 KiB) placed BEFORE "quant_method"/"bits"/"codebook",
    // containing nested "bits"/"codebook" keys and escaped quotes — must still parse via streaming top-level scanner.
    {
        std::string no_qc = hf_nano_260;
        const size_t qpos = no_qc.find("\"quantization_config\"");
        const size_t qend = no_qc.find("},", qpos);
        no_qc.erase(qpos, (qend + 2) - qpos);

        std::string big_qc = "{\"tensor_storage\": {";
        for (int i = 0; i < 160; ++i) {
            if (i > 0) big_qc += ", ";
            big_qc += "\"layers." + std::to_string(i) + "\": {\"bits\": 99, \"codebook\": \"bogus\", \"note\": \"\\\"bits\\\": 77\"}";
        }
        big_qc += "}, \"quant_method\": \"exl3\", \"bits\": 2.5, \"head_bits\": 4, \"mtp_bits\": 2, \"codebook\": \"mul1\"}";
        assert(big_qc.size() > 8192);

        const auto tmp_dir = std::filesystem::temp_directory_path() /
                             ("xe_test_nc_exl3_bigqc_" + std::to_string((long long)::getpid()));
        std::filesystem::create_directories(tmp_dir);
        {
            std::ofstream f1(tmp_dir / "config.json", std::ios::binary);
            f1 << no_qc;
            std::ofstream f2(tmp_dir / "quantization_config.json", std::ios::binary);
            f2 << big_qc;
        }
        auto cfg_dir = xe2::NemoChonkConfig::from_dir(tmp_dir.string());
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        assert(cfg_dir.is_exl3());
        assert(std::fabs(cfg_dir.exl3_bits - 2.5) < 1e-6);
        assert(cfg_dir.exl3_head_bits == 4 && cfg_dir.exl3_mtp_bits == 2);
        assert(cfg_dir.exl3_codebook == "mul1");
    }

    // Empty "dsa_sharing": "" must NOT break DSA block indexer detection (has_indexer stays true).
    {
        std::string empty_sh = hf_nano_260;
        const size_t p = empty_sh.find("\"dsa_fp8_kv_cache\"");
        assert(p != std::string::npos);
        empty_sh.insert(p, "\"dsa_sharing\": \"\", ");
        auto cfg_sh = xe2::NemoChonkConfig::from_hf_config_json(empty_sh);
        bool saw_dsa = false;
        for (const auto& b : cfg_sh.blocks) {
            if (!b.is_gdp) {
                saw_dsa = true;
                assert(b.has_indexer);
            }
        }
        assert(saw_dsa);
    }

    // Fail-closed: non-mul1 codebook rejected
    bool threw_cb = false;
    try {
        std::string bad = hf_nano_260;
        bad.replace(bad.find("\"mul1\""), 6, "\"mcg\"");
        (void)xe2::NemoChonkConfig::from_hf_config_json(bad);
    } catch (const std::runtime_error&) { threw_cb = true; }
    assert(threw_cb);

    // Fail-closed: unsupported quant_method rejected
    bool threw_qm = false;
    try {
        std::string bad = hf_nano_260;
        bad.replace(bad.find("\"exl3\""), 6, "\"awq\"");
        (void)xe2::NemoChonkConfig::from_hf_config_json(bad);
    } catch (const std::runtime_error&) { threw_qm = true; }
    assert(threw_qm);
}

void test_exl3_tensor_names_and_schema() {
    xe2::NcTensorNames mistral(false), hf(true);
    assert(mistral.tok_emb_base() == "tok_embeddings");
    assert(hf.tok_emb_base() == "model.language_model.embed_tokens");
    assert(mistral.lm_head_base() == "output");
    assert(hf.lm_head_base() == "lm_head");
    assert(hf.mtp_linear() == "mtp.fc");
    assert(hf.idx_wq_b("m.") == "m.mixer.indexer_wq_b");
    assert(hf.attn_ret_logit("m.") == "m.attention_connection.writer.retention_logit");
    assert(mistral.attn_ret_logit("m.") == "m.attention_connection.writer.discount.retention_logit");

    const std::string mini_json = R"({
      "model_type": "nemochonk",
      "num_hidden_layers": 2,
      "quantization_config": {"quant_method": "exl3", "bits": 2.5, "head_bits": 4, "codebook": "mul1", "mtp_bits": 2},
      "text_config": {
        "model_type": "nemochonk_text",
        "hidden_size": 256, "num_hidden_layers": 2, "head_dim": 256, "intermediate_size": 256,
        "num_attention_heads": 1, "num_key_value_heads": 1, "rms_norm_eps": 1e-5,
        "vocab_size": 256, "tie_word_embeddings": false, "max_position_embeddings": 4096,
        "ffn_type": "squared_relu", "hybrid_layer_pattern": "M*E",
        "gdp_n_qk_heads": 1, "gdp_n_v_heads": 1, "gdp_qk_head_dim": 128, "gdp_v_head_dim": 64,
        "gdp_conv_kernel_size": 4, "gdp_num_householder": 3,
        "wide_residual_num_streams": 3, "wide_residual_retention_max_forget": 0.1,
        "dsa_topk": 64, "dsa_n_heads": 2, "dsa_head_dim": 128, "dsa_norm_eps": 1e-6,
        "dsa_fp8_indexer": true, "dsa_fp8_kv_cache": true,
        "moe_num_experts": 2, "moe_num_experts_per_tok": 1, "moe_num_shared_experts": 1,
        "moe_expert_latent_dim": 128, "moe_expert_hidden_dim": 128,
        "moe_routed_scale": 1.0, "moe_use_load_balancing_bias": true, "moe_router_bias_space": "score",
        "moe_packed_mxfp4": true, "squared_relu_tanh_clamp_scale": 16.0,
        "mtp_num_hidden_layers": 1, "mtp_depth": 1, "mtp_is_moe": true, "mtp_shortcut_moe": true,
        "mtp_dsa_topk": 64, "mtp_dsa_n_heads": 2, "mtp_dsa_head_dim": 128, "mtp_dsa_fp8_kv_cache": false
      }
    })";
    auto cfg = xe2::NemoChonkConfig::from_hf_config_json(mini_json);
    assert(cfg.num_blocks() == 2);

    auto make_mini_tensors = [&]() {
        std::vector<xe2::NemoChonkTensorInfo> ts;
        auto add_t = [&](const std::string& n, const std::string& dt, std::vector<int64_t> sh, uint64_t elem_b) {
            uint64_t nb = elem_b;
            for (int64_t d : sh) nb *= (uint64_t)d;
            ts.push_back({n, dt, std::move(sh), nb});
        };
        auto add_exl3 = [&](const std::string& base, int64_t out_N, int64_t out_K, int bits2) {
            const int64_t pK = ((out_K + 127) / 128) * 128;
            const int64_t pN = ((out_N + 127) / 128) * 128;
            add_t(base + ".trellis", "I16", {pK / 16, pN / 16, bits2 * 8}, 2);
            add_t(base + ".suh", "F16", {pK}, 2);
            add_t(base + ".svh", "F16", {pN}, 2);
            add_t(base + ".mul1", "I32", {}, 4);
        };
        auto add_f16 = [&](const std::string& base, int64_t out_N, int64_t out_K) {
            add_t(base + ".weight", "F16", {out_N, out_K}, 2);
        };

        // EXL3 ring embed_tokens (dim=256 => 1 group, ring K=2 => 1 + 2*16 = 33 words)
        add_t(hf.tok_emb_base() + ".trellis", "I16", {256, 33}, 2);
        add_t(hf.tok_emb_base() + ".signs", "F16", {1, 256}, 2);
        add_exl3(hf.lm_head_base(), 256, 256, 8);
        add_t(hf.final_norm_w(), "BF16", {256}, 2);
        add_t(hf.final_read_logit(), "BF16", {3}, 2);

        // Block 0: GDP, no FFN
        const std::string m0 = hf.mixer_prefix(cfg.blocks[0]);
        add_t(hf.attn_norm_w(m0), "BF16", {256}, 2);
        add_t(hf.attn_read_logit(m0), "BF16", {3}, 2);
        add_t(hf.attn_write_logit(m0), "BF16", {3}, 2);
        add_t(hf.attn_ret_logit(m0), "BF16", {3}, 2);
        add_exl3(hf.gdp_wq(m0), 128, 256, 6);
        add_exl3(hf.gdp_wk(m0), 384, 256, 6);
        add_exl3(hf.gdp_wv(m0), 192, 256, 6);
        add_exl3(hf.gdp_wo_gate(m0), 64, 256, 6);
        add_exl3(hf.gdp_wo(m0), 256, 64, 6);
        add_f16(hf.gdp_w_decay(m0), 1, 256);
        add_f16(hf.gdp_w_beta(m0), 3, 256);
        add_t(hf.gdp_fused_conv1d_w(m0), "BF16", {704, 1, 4}, 2);
        add_t(hf.gdp_a_log(m0), "BF16", {1}, 2);
        add_t(hf.gdp_dt_bias(m0), "BF16", {1}, 2);
        add_t(hf.gdp_o_norm_w(m0), "BF16", {64}, 2);

        // Block 1: DSA + ShortcutMoe (main experts b5)
        const std::string m1 = hf.mixer_prefix(cfg.blocks[1]);
        add_t(hf.attn_norm_w(m1), "BF16", {256}, 2);
        add_t(hf.attn_read_logit(m1), "BF16", {3}, 2);
        add_t(hf.attn_write_logit(m1), "BF16", {3}, 2);
        add_t(hf.attn_ret_logit(m1), "BF16", {3}, 2);
        add_exl3(hf.dsa_wq(m1), 256, 256, 6);
        add_exl3(hf.dsa_wk(m1), 256, 256, 6);
        add_exl3(hf.dsa_wv(m1), 256, 256, 6);
        add_exl3(hf.dsa_wo(m1), 256, 256, 6);
        add_t(hf.idx_q_ln_w(m1), "F16", {256}, 2);
        add_t(hf.idx_q_ln_b(m1), "F16", {256}, 2);
        add_f16(hf.idx_wq_b(m1), 256, 256);
        add_f16(hf.idx_wk(m1), 128, 256);
        add_t(hf.idx_k_ln_w(m1), "F16", {128}, 2);
        add_t(hf.idx_k_ln_b(m1), "F16", {128}, 2);
        add_f16(hf.idx_weights_proj(m1), 2, 256);
        const std::string f1 = hf.ffn_prefix(cfg.blocks[1]);
        const std::string r1 = hf.moe_root(f1);
        add_t(hf.ffn_norm_w(f1), "BF16", {256}, 2);
        add_t(hf.ffn_read_logit(f1), "BF16", {3}, 2);
        add_t(hf.ffn_write_logit(f1), "BF16", {3}, 2);
        add_t(hf.ffn_ret_logit(f1), "BF16", {3}, 2);
        add_t(hf.sc_read_logit(r1), "BF16", {3}, 2);
        add_t(hf.sc_pre_norm_w(r1), "BF16", {256}, 2);
        add_f16(hf.gate(r1), 2, 256);
        add_t(hf.router_bias(r1), "F32", {2}, 4);
        add_exl3(hf.down_proj(r1), 128, 256, 6);
        add_t(hf.latent_norm_w(r1), "BF16", {128}, 2);
        add_exl3(hf.up_proj(r1), 256, 128, 6);
        add_exl3(hf.shared_w1(r1), 128, 256, 6);
        add_exl3(hf.shared_w2(r1), 256, 128, 6);
        for (int e = 0; e < 2; ++e) {
            add_exl3(hf.expert_prefix(r1, e) + "w1", 128, 128, 5);
            add_exl3(hf.expert_prefix(r1, e) + "w2", 128, 128, 5);
        }

        // MTP layer 0 (experts b4 -> different from main b5!)
        add_exl3(hf.mtp_linear(), 256, 512, 6);
        add_t(hf.mtp_norm_w(), "BF16", {256}, 2);
        add_t(hf.mtp_norm_e_w(), "BF16", {256}, 2);
        add_t(hf.mtp_norm_h_w(), "BF16", {256}, 2);
        const std::string mp = hf.mtp_layer_prefix();
        const std::string mr = hf.moe_root(mp);
        add_t(hf.mtp_attn_norm_w(), "BF16", {256}, 2);
        add_t(hf.mtp_ffn_norm_w(), "BF16", {256}, 2);
        add_exl3(hf.dsa_wq(mp), 256, 256, 6);
        add_exl3(hf.dsa_wk(mp), 256, 256, 6);
        add_exl3(hf.dsa_wv(mp), 256, 256, 6);
        add_exl3(hf.dsa_wo(mp), 256, 256, 6);
        add_t(hf.idx_q_ln_w(mp), "F16", {256}, 2);
        add_t(hf.idx_q_ln_b(mp), "F16", {256}, 2);
        add_f16(hf.idx_wq_b(mp), 256, 256);
        add_f16(hf.idx_wk(mp), 128, 256);
        add_t(hf.idx_k_ln_w(mp), "F16", {128}, 2);
        add_t(hf.idx_k_ln_b(mp), "F16", {128}, 2);
        add_f16(hf.idx_weights_proj(mp), 2, 256);
        add_t(hf.sc_pre_norm_w(mr), "BF16", {256}, 2);
        add_f16(hf.gate(mr), 2, 256);
        add_t(hf.router_bias(mr), "F32", {2}, 4);
        add_exl3(hf.down_proj(mr), 128, 256, 6);
        add_t(hf.latent_norm_w(mr), "BF16", {128}, 2);
        add_exl3(hf.up_proj(mr), 256, 128, 6);
        add_exl3(hf.shared_w1(mr), 128, 256, 6);
        add_exl3(hf.shared_w2(mr), 256, 128, 6);
        for (int e = 0; e < 2; ++e) {
            add_exl3(hf.expert_prefix(mr, e) + "w1", 128, 128, 4);
            add_exl3(hf.expert_prefix(mr, e) + "w2", 128, 128, 4);
        }
        return ts;
    };

    auto ts = make_mini_tensors();
    auto rep = xe2::nemochonk_exl3_validate_schema(cfg, ts);
    assert(rep.embed_is_exl3);
    assert(rep.has_mtp);
    assert(rep.moe_w1_bits2.size() == 1 && rep.moe_w1_bits2[0] == 5 && rep.moe_w2_bits2[0] == 5);
    assert(rep.mtp_w1_bits2 == 4 && rep.mtp_w2_bits2 == 4);
    assert(rep.max_expert_slot_bytes > 0 && (rep.max_expert_slot_bytes % xe2::kExl3NcSlotAlign) == 0);

    // Fail-closed: .mcg marker rejected
    bool threw_mcg = false;
    try {
        auto bad = make_mini_tensors();
        bad.push_back({hf.lm_head_base() + ".mcg", "I32", {}, 4});
        (void)xe2::nemochonk_exl3_validate_schema(cfg, bad);
    } catch (const std::runtime_error&) { threw_mcg = true; }
    assert(threw_mcg);

    // Fail-closed: mixed bitrates inside one layer rejected
    bool threw_mix = false;
    try {
        auto bad = make_mini_tensors();
        for (auto& t : bad) {
            if (t.name == "model.language_model.layers.1.ffn.experts.1.w1.trellis") {
                t.shape[2] = 32; // b4 != expert 0's b5
                t.nbytes = 8 * 8 * 32 * 2;
            }
        }
        (void)xe2::nemochonk_exl3_validate_schema(cfg, bad);
    } catch (const std::runtime_error&) { threw_mix = true; }
    assert(threw_mix);

    // Fail-closed: oversized dense/head trellis padding rejected (must be exact align_up(dim, 128))
    bool threw_pad = false;
    try {
        auto bad = make_mini_tensors();
        for (auto& t : bad) {
            if (t.name == hf.lm_head_base() + ".trellis") {
                t.shape[0] = 384 / 16; // 384 != align_up(256, 128)
                t.nbytes = (uint64_t)t.shape[0] * (uint64_t)t.shape[1] * (uint64_t)t.shape[2] * 2ULL;
            } else if (t.name == hf.lm_head_base() + ".suh") {
                t.shape[0] = 384;
                t.nbytes = 384 * 2ULL;
            }
        }
        (void)xe2::nemochonk_exl3_validate_schema(cfg, bad);
    } catch (const std::runtime_error&) { threw_pad = true; }
    assert(threw_pad);

    // Fail-closed: bad mul1 constant
    bool threw_m1 = false;
    try {
        uint32_t bad_m1 = 0x12345678u;
        xe2::nemochonk_exl3_check_mul1("lm_head", &bad_m1, 4);
    } catch (const std::runtime_error&) { threw_m1 = true; }
    assert(threw_m1);
    uint32_t good_m1 = xe2::kExl3Mul1Const;
    xe2::nemochonk_exl3_check_mul1("lm_head", &good_m1, 4);
}

void test_exl3_pack_unpack_and_layout() {
    const auto lay = xe2::exl3_nc_make_expert_layout(768, 4096, 5, 5);
    assert((lay.w1_w_off % xe2::kExl3NcSlotAlign) == 0);
    assert((lay.w1_suh_off % xe2::kExl3NcSlotAlign) == 0);
    assert((lay.w1_svh_off % xe2::kExl3NcSlotAlign) == 0);
    assert((lay.w2_w_off % xe2::kExl3NcSlotAlign) == 0);
    assert((lay.w2_suh_off % xe2::kExl3NcSlotAlign) == 0);
    assert((lay.w2_svh_off % xe2::kExl3NcSlotAlign) == 0);
    assert((lay.slot_bytes % xe2::kExl3NcSlotAlign) == 0);

    const auto mini = xe2::exl3_nc_make_expert_layout(128, 128, 4, 5);
    std::vector<uint16_t> w1_tr((128 / 16) * (128 / 16) * (4 * 8), 0x1357u);
    std::vector<uint16_t> w2_tr((128 / 16) * (128 / 16) * (5 * 8), 0x2468u);
    std::vector<uint16_t> suh(128, 0x3C00u), svh(128, 0x3C00u); // FP16 1.0
    std::vector<uint8_t> slot(mini.slot_bytes, 0xAAu);
    xe2::exl3_nc_pack_expert_slot(mini, w1_tr.data(), suh.data(), svh.data(),
                                 w2_tr.data(), suh.data(), svh.data(),
                                 slot.data(), slot.size(), 1);
    assert(std::memcmp(slot.data() + mini.w1_suh_off, suh.data(), mini.w1_suh_bytes) == 0);
    assert(std::memcmp(slot.data() + mini.w2_svh_off, svh.data(), mini.w2_svh_bytes) == 0);

    // F16 -> BF16 sanity
    uint16_t h1[2] = {0x3C00u, 0xC000u}; // 1.0, -2.0
    uint16_t bf[2] = {0, 0};
    xe2::nemochonk_exl3_f16_to_bf16(h1, 2, bf);
    assert(bf2f(bf[0]) == 1.0f && bf2f(bf[1]) == -2.0f);

    // Unpack linear BF16 sanity (finite & non-zero) + fail-closed b3
    std::vector<uint16_t> out(128 * 128, 0);
    xe2::nemochonk_exl3_unpack_linear_bf16(w1_tr.data(), suh.data(), svh.data(), 128, 128, 128, 128, 4, out.data(), 1);
    bool any_nz = false;
    for (uint16_t v : out) {
        const float f = bf2f(v);
        assert(std::isfinite(f));
        if (f != 0.0f) any_nz = true;
    }
    assert(any_nz);
    bool threw_b3 = false;
    try {
        std::vector<uint16_t> tr3((128 / 16) * (128 / 16) * (3 * 8), 0x1111u);
        xe2::nemochonk_exl3_unpack_linear_bf16(tr3.data(), suh.data(), svh.data(), 128, 128, 128, 128, 3, out.data(), 1);
    } catch (const std::runtime_error&) { threw_b3 = true; }
    assert(threw_b3);

    // Row-slice unpack bit-exact parity against full unpack (aligned + tail-cropped + fail-closed unaligned)
    {
        const int out_K = 256, out_N = 300;
        const int full_K = 256, full_N = 384;
        std::mt19937 rng(42);
        std::vector<uint16_t> s_suh(full_K), s_svh(full_N);
        for (auto& v : s_suh) v = (rng() & 1u) ? 0x3C00u : 0xBC00u; // +-1.0 FP16
        for (auto& v : s_svh) v = (rng() & 1u) ? 0x3800u : 0xB800u; // +-0.5 FP16
        for (int b2 : {5, 6}) {
            std::vector<uint16_t> tr((size_t)(full_K / 16) * (size_t)(full_N / 16) * (size_t)(b2 * 8));
            for (auto& w : tr) w = static_cast<uint16_t>(rng() & 0xFFFFu);
            std::vector<uint16_t> full_bf((size_t)out_N * (size_t)out_K, 0);
            xe2::nemochonk_exl3_unpack_linear_bf16(tr.data(), s_suh.data(), s_svh.data(),
                                                   full_K, full_N, out_K, out_N, b2, full_bf.data(), 2);

            // Slice 0: [0, 128)
            std::vector<uint16_t> sl0((size_t)128 * (size_t)out_K, 0);
            xe2::nemochonk_exl3_unpack_linear_bf16_row_slice(tr.data(), s_suh.data(), s_svh.data(),
                                                             full_K, full_N, out_K, out_N, 0, 128, b2, sl0.data(), 2);
            assert(std::memcmp(sl0.data(), full_bf.data(), sl0.size() * 2) == 0);

            // Slice 1 (tail-cropped): [128, 300)
            std::vector<uint16_t> sl1((size_t)172 * (size_t)out_K, 0);
            xe2::nemochonk_exl3_unpack_linear_bf16_row_slice(tr.data(), s_suh.data(), s_svh.data(),
                                                             full_K, full_N, out_K, out_N, 128, 172, b2, sl1.data(), 2);
            assert(std::memcmp(sl1.data(), full_bf.data() + (size_t)128 * (size_t)out_K, sl1.size() * 2) == 0);
        }
        bool threw_unaligned = false;
        try {
            std::vector<uint16_t> tr((size_t)(full_K / 16) * (size_t)(full_N / 16) * (size_t)(5 * 8), 0x1234u);
            std::vector<uint16_t> dummy((size_t)64 * (size_t)out_K, 0);
            xe2::nemochonk_exl3_unpack_linear_bf16_row_slice(tr.data(), s_suh.data(), s_svh.data(),
                                                             full_K, full_N, out_K, out_N, 64, 64, 5, dummy.data(), 1);
        } catch (const std::runtime_error&) { threw_unaligned = true; }
        assert(threw_unaligned);
    }

    // Ring embed_tokens unpack sanity (vocab=4, dim=256, ring K=2 => 33 words/row)
    std::vector<uint16_t> etr(4 * 33, 0x3333u);
    std::vector<float> esigns(256, 1.0f);
    std::vector<uint16_t> eout(4 * 256, 0);
    xe2::exl3_unpack_embed_tokens_bf16(etr.data(), 4, 33, esigns.data(), 256, eout.data());
    bool emb_nz = false;
    for (uint16_t v : eout) {
        const float f = bf2f(v);
        assert(std::isfinite(f));
        if (f != 0.0f) emb_nz = true;
    }
    assert(emb_nz);
}

void test_exl3_wave_planner_and_inv_pmk() {
    // M=292, TK=1: exp 0 gets 4 rows (Dec), exp 1 gets 32 rows (I8), exp 2 gets 256 rows (Strip),
    // exp 3 gets 4 rows (unowned: smap[3] == -1).
    const int M = 296, TK = 1, E = 4;
    std::vector<int32_t> ids;
    for (int i = 0; i < 4; ++i) ids.push_back(0);
    for (int i = 0; i < 32; ++i) ids.push_back(1);
    for (int i = 0; i < 256; ++i) ids.push_back(2);
    for (int i = 0; i < 4; ++i) ids.push_back(3);
    const int32_t smap[4] = {10, 11, 12, -1};
    std::vector<int32_t> inv_pmk(M * TK, -1);
    auto plan = xe2::exl3_nc_plan_moe_wave(ids.data(), M, TK, E, smap, 0, inv_pmk.data(), true, true, 256, 4);
    assert(plan.n_pairs == 292);
    assert(plan.n_dec_pairs == 4 && plan.n_dec_grp == 1);
    assert(plan.n_q_pairs == 288 && plan.n_i8_tiles == 1);
    assert(plan.n_strip_items == 1 && plan.n_strip_rt == 1);
    for (int mk = 0; mk < 292; ++mk) {
        const int srow = inv_pmk[mk];
        assert(srow >= 0 && srow < plan.n_pairs);
        assert(plan.sorted_mk[(size_t)srow] == mk);
    }
    for (int mk = 292; mk < 296; ++mk) assert(inv_pmk[mk] == -1);
    assert(xe2::exl3_nc_inv_pmk_is_identity(inv_pmk.data(), 292));

    // Identity false check
    int32_t swapped[4] = {0, 2, 1, 3};
    assert(!xe2::exl3_nc_inv_pmk_is_identity(swapped, 4));

    // Multi-chunk wave planner test (mirrors exl3_dispatch_wave chunking across max_pairs=128)
    {
        const int ctk = 2;
        std::vector<int32_t> counts = {150, 100, 150};
        std::vector<int32_t> offs = {0, 150, 250};
        std::vector<int32_t> exp_mk(400), exp_tok(400);
        for (int i = 0; i < 400; ++i) {
            exp_mk[(size_t)i] = (i * 7) % 400; // permuted mk order
            exp_tok[(size_t)i] = exp_mk[(size_t)i] / ctk;
        }
        std::vector<std::pair<int, int>> exp_slots = {{0, 5}, {1, 6}, {2, 7}};
        std::vector<int32_t> inv(400, -1);
        xe2::Exl3NcMoeWaveGroupPlan scratch;
        int n_chunks = 0;
        int sum_pairs = 0;
        std::vector<int32_t> all_sorted_mk(400, -1);
        const int prod = xe2::exl3_nc_plan_moe_wave_chunks(
            exp_slots, counts, offs, exp_mk, exp_tok, 0, inv.data(),
            /*max_pairs=*/128, /*allow_i8=*/true, /*allow_strip=*/true,
            /*min_strip_rows=*/100, /*max_strip_items=*/1, /*strip_wg_tile_m=*/256,
            scratch, [&](const xe2::Exl3NcMoeWaveGroupPlan& pl, int base, bool) {
                ++n_chunks;
                assert(pl.n_pairs > 0 && pl.n_pairs <= 128);
                assert(pl.n_strip_items <= 1);
                for (int r = 0; r < pl.n_pairs; ++r) {
                    all_sorted_mk[(size_t)(base + r)] = pl.sorted_mk[(size_t)r];
                }
                sum_pairs += pl.n_pairs;
            });
        assert(prod == 400 && sum_pairs == 400 && n_chunks >= 4);
        for (int mk = 0; mk < 400; ++mk) {
            const int srow = inv[(size_t)mk];
            assert(srow >= 0 && srow < 400);
            assert(all_sorted_mk[(size_t)srow] == mk);
        }
    }
}

void test_exl3_disk_reader_and_mul1() {
    const auto lay = xe2::exl3_nc_make_expert_layout(128, 128, 4, 5);
    std::vector<uint16_t> w1_tr((128 / 16) * (128 / 16) * (4 * 8), 0x1234u);
    std::vector<uint16_t> w2_tr((128 / 16) * (128 / 16) * (5 * 8), 0x5678u);
    std::vector<uint16_t> suh(128, 0x3C00u), svh(128, 0xBC00u);
    const uint32_t good_m1 = xe2::kExl3Mul1Const;
    const uint32_t bad_m1 = 0xDEADBEEFu;

    const auto tmp = std::filesystem::temp_directory_path() / "xe_test_nc_exl3_reader.bin";
    uint64_t off[6] = {}, bytes[6] = {}, m_good_off = 0, m_bad_off = 0;
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        assert(ofs.good());
        auto append = [&](const void* ptr, size_t n) -> uint64_t {
            const uint64_t pos = static_cast<uint64_t>(ofs.tellp());
            ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n));
            return pos;
        };
        off[0] = append(w1_tr.data(), bytes[0] = w1_tr.size() * 2);
        off[1] = append(suh.data(),   bytes[1] = suh.size() * 2);
        off[2] = append(svh.data(),   bytes[2] = svh.size() * 2);
        off[3] = append(w2_tr.data(), bytes[3] = w2_tr.size() * 2);
        off[4] = append(suh.data(),   bytes[4] = suh.size() * 2);
        off[5] = append(svh.data(),   bytes[5] = svh.size() * 2);
        m_good_off = append(&good_m1, sizeof(good_m1));
        m_bad_off = append(&bad_m1, sizeof(bad_m1));
    }

    int fd = ::open(tmp.c_str(), O_RDONLY);
    assert(fd >= 0);
    std::vector<uint8_t> ref_slot(lay.slot_bytes, 0xAAu);
    std::vector<uint8_t> io_slot(lay.slot_bytes, 0x55u);
    xe2::exl3_nc_pack_expert_slot(lay, w1_tr.data(), suh.data(), svh.data(),
                                  w2_tr.data(), suh.data(), svh.data(),
                                  ref_slot.data(), lay.slot_bytes, 1);

    xe2::NemoChonkExl3DiskReader reader(2);
    xe2::NemoChonkExl3ReadJob job;
    for (int p = 0; p < 6; ++p) {
        job.fd[p] = fd;
        job.dfd[p] = -1;
        job.off[p] = off[p];
        job.bytes[p] = bytes[p];
    }
    job.mul1_fd[0] = job.mul1_fd[1] = fd;
    job.mul1_off[0] = job.mul1_off[1] = m_good_off;
    job.verify_mul1 = true;
    job.lay = lay;
    job.dst_slot = io_slot.data();
    job.dst_stride_bytes = lay.slot_bytes;
    reader.submit({job});
    reader.wait();
    assert(std::memcmp(ref_slot.data(), io_slot.data(), lay.slot_bytes) == 0);

    // mul1_only pass & fail-closed rejection on bad mul1
    xe2::NemoChonkExl3ReadJob mjob = job;
    mjob.mul1_only = true;
    mjob.dst_slot = nullptr;
    reader.submit({mjob});
    reader.wait();

    mjob.mul1_off[1] = m_bad_off;
    bool threw_bad_mul1 = false;
    try {
        reader.submit({mjob});
        reader.wait();
    } catch (const std::runtime_error&) { threw_bad_mul1 = true; }
    assert(threw_bad_mul1);

    // Fail-closed: mismatched piece byte length rejected (prevents heap over-read in pack)
    {
        xe2::NemoChonkExl3ReadJob bad_sz = job;
        bad_sz.bytes[0] -= 4;
        bool threw_sz = false;
        try {
            reader.submit({bad_sz});
            reader.wait();
        } catch (const std::runtime_error&) { threw_sz = true; }
        assert(threw_sz);
    }

    // Coalesced span with .mul1 interleaved between w1 and w2, plus >64 KiB gap split
    {
        const auto tmp2 = std::filesystem::temp_directory_path() / "xe_test_nc_exl3_coalesce.bin";
        uint64_t o2[6] = {}, b2[6] = {}, mg0 = 0, mg1 = 0, mb1 = 0;
        std::vector<uint8_t> gap(72 * 1024, 0xCCu);
        {
            std::ofstream ofs(tmp2, std::ios::binary | std::ios::trunc);
            assert(ofs.good());
            auto append = [&](const void* ptr, size_t n) -> uint64_t {
                const uint64_t pos = static_cast<uint64_t>(ofs.tellp());
                ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n));
                return pos;
            };
            o2[0] = append(w1_tr.data(), b2[0] = w1_tr.size() * 2);
            mg0 = append(&good_m1, sizeof(good_m1));
            o2[1] = append(suh.data(),   b2[1] = suh.size() * 2);
            o2[2] = append(svh.data(),   b2[2] = svh.size() * 2);
            append(gap.data(), gap.size()); // force second coalesced span (>64 KiB gap)
            o2[3] = append(w2_tr.data(), b2[3] = w2_tr.size() * 2);
            mg1 = append(&good_m1, sizeof(good_m1));
            mb1 = append(&bad_m1, sizeof(bad_m1));
            o2[4] = append(suh.data(),   b2[4] = suh.size() * 2);
            o2[5] = append(svh.data(),   b2[5] = svh.size() * 2);
        }
        int fd2 = ::open(tmp2.c_str(), O_RDONLY);
        assert(fd2 >= 0);
        std::vector<uint8_t> io2(lay.slot_bytes, 0x33u);
        xe2::NemoChonkExl3ReadJob j2;
        for (int p = 0; p < 6; ++p) {
            j2.fd[p] = fd2;
            j2.dfd[p] = -1;
            j2.off[p] = o2[p];
            j2.bytes[p] = b2[p];
        }
        j2.mul1_fd[0] = j2.mul1_fd[1] = fd2;
        j2.mul1_off[0] = mg0;
        j2.mul1_off[1] = mg1;
        j2.verify_mul1 = true;
        j2.lay = lay;
        j2.dst_slot = io2.data();
        j2.dst_stride_bytes = lay.slot_bytes;
        reader.submit({j2});
        reader.wait();
        assert(std::memcmp(ref_slot.data(), io2.data(), lay.slot_bytes) == 0);

        // Bad .mul1 inside coalesced span must fail closed too
        j2.mul1_off[1] = mb1;
        bool threw_coalesced_m1 = false;
        try {
            reader.submit({j2});
            reader.wait();
        } catch (const std::runtime_error&) { threw_coalesced_m1 = true; }
        assert(threw_coalesced_m1);

        // drain_nothrow() swallows errors safely for RAII unwind
        reader.submit({j2});
        reader.drain_nothrow();

        ::close(fd2);
        std::error_code ec2;
        std::filesystem::remove(tmp2, ec2);
    }

    ::close(fd);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

void test_exl3_hardware_policy() {
    xe2::hwpolicy::Topology topo;
    topo.gpu.count = 1;
    topo.gpu.arch = "bmg_g31";
    topo.gpu.vram_bytes = 30ULL << 30;
    topo.mem.total = 30ULL << 30;
    topo.mem.available = 20ULL << 30;
    topo.mem.budget = 20ULL << 30;
    topo.storage.kind = xe2::hwpolicy::StorageKind::Nvme;
    topo.storage.nvme_gen = 4;

    xe2::hwpolicy::ModelProfile res_212;
    res_212.model_type = "nemochonk";
    res_212.format = xe2::hwpolicy::ModelFormat::Exl3Mul1;
    res_212.moe = true;
    res_212.expert_offload = false;
    res_212.weights_bytes = 26ULL << 30;
    xe2::hwpolicy::Decision cold{};
    auto r1 = xe2::hwpolicy::recommend(topo, res_212, cold);
    assert(r1.profile == "nemochonk-nano-95b");
    assert(r1.quant == "EXL3 mul1");
    assert(r1.command.find("--moe-host-gb") == std::string::npos);
    assert(r1.command.find("--moe-cpu-cold") == std::string::npos);

    xe2::hwpolicy::ModelProfile off_260 = res_212;
    off_260.expert_offload = true;
    off_260.weights_bytes = 32ULL << 30;
    off_260.cold_expert_bytes = 3ULL << 30;
    auto fs = xe2::hwpolicy::cpu_cold_format_support(off_260);
    assert(fs.support == xe2::hwpolicy::Support::No);
    auto r2 = xe2::hwpolicy::recommend(topo, off_260, cold);
    assert(r2.profile == "nemochonk-nano-95b");
    assert(r2.command.find("--moe-host-gb 8") != std::string::npos);
    assert(r2.command.find("--moe-cpu-cold") == std::string::npos);
    assert(!r2.notes.empty());

    // Flash 422B EXL3 must NOT suggest MXFP4-only --moe-hot-profile
    xe2::hwpolicy::ModelProfile flash_exl3 = off_260;
    flash_exl3.weights_bytes = 140ULL << 30;
    flash_exl3.cold_expert_bytes = 110ULL << 30;
    auto r3 = xe2::hwpolicy::recommend(topo, flash_exl3, cold);
    assert(r3.profile == "nemochonk-flash-422b");
    assert(r3.quant == "EXL3 mul1");
    assert(r3.command.find("--moe-hot-profile") == std::string::npos);

    // Multi-GPU resident EXL3 Nano: 2x B60 (48 GiB total) -> --tp 2; 3x B50 (48 GiB total) -> --pp auto --devices all
    {
        xe2::hwpolicy::Topology t2 = topo;
        t2.gpu.count = 2;
        t2.gpu.vram_bytes = 24ULL << 30;
        auto r2g = xe2::hwpolicy::recommend(t2, res_212, cold);
        assert(r2g.command.find("--tp 2") != std::string::npos);

        xe2::hwpolicy::Topology t3 = topo;
        t3.gpu.count = 3;
        t3.gpu.vram_bytes = 16ULL << 30;
        auto r3g = xe2::hwpolicy::recommend(t3, res_212, cold);
        assert(r3g.command.find("--pp auto --devices all") != std::string::npos);
    }

    // Monotonic --moe-host-gb cap across 16..30 GiB RAM (no dip at 24 GiB)
    {
        auto parse_host_gb = [](const std::string& cmd) -> int {
            const size_t p = cmd.find("--moe-host-gb ");
            assert(p != std::string::npos);
            return std::atoi(cmd.c_str() + p + 14);
        };
        xe2::hwpolicy::ModelProfile big_cold = off_260;
        big_cold.cold_expert_bytes = 24ULL << 30;
        int prev_h = 0;
        for (uint64_t ram_g : {16ULL, 18ULL, 20ULL, 22ULL, 24ULL, 30ULL}) {
            xe2::hwpolicy::Topology tr = topo;
            tr.mem.total = ram_g << 30;
            tr.mem.available = (ram_g - 2) << 30;
            tr.mem.budget = (ram_g - 2) << 30;
            auto rr = xe2::hwpolicy::recommend(tr, big_cold, cold);
            const int h = parse_host_gb(rr.command);
            assert(h >= prev_h);
            prev_h = h;
        }
    }
}

void test_exl3_lm_head_helpers() {
    // Mode classification across all valid and invalid bitrates + alignment/bounds checks
    for (int b2 : {8, 10, 12, 16}) {
        assert(xe2::nemochonk_exl3_lm_head_mode(b2, 3072, 262144, 0, 262144) == xe2::Exl3NcLmHeadMode::Direct);
        assert(xe2::nemochonk_exl3_lm_head_mode(b2, 3072, 262144, 131072, 131072) == xe2::Exl3NcLmHeadMode::Direct);
    }
    for (int b2 : {4, 5, 6, 7, 14}) {
        assert(xe2::nemochonk_exl3_lm_head_mode(b2, 3072, 262144, 0, 262144) == xe2::Exl3NcLmHeadMode::SplitK1Pass);
        assert(xe2::nemochonk_exl3_lm_head_mode(b2, 3072, 262144, 0, 131072) == xe2::Exl3NcLmHeadMode::SplitK1Pass);
    }
    for (int b2 : {0, 1, 2, 3, 9, 11, 13, 15, 17, 18}) {
        assert(xe2::nemochonk_exl3_lm_head_mode(b2, 256, 256, 0, 256) == xe2::Exl3NcLmHeadMode::Unsupported);
    }
    assert(xe2::nemochonk_exl3_lm_head_mode(8, 192, 256, 0, 256) == xe2::Exl3NcLmHeadMode::Unsupported);
    assert(xe2::nemochonk_exl3_lm_head_mode(8, 256, 192, 0, 192) == xe2::Exl3NcLmHeadMode::Unsupported);
    assert(xe2::nemochonk_exl3_lm_head_mode(8, 256, 256, 64, 128) == xe2::Exl3NcLmHeadMode::Unsupported);
    assert(xe2::nemochonk_exl3_lm_head_mode(8, 256, 256, 128, 64) == xe2::Exl3NcLmHeadMode::Unsupported);
    assert(xe2::nemochonk_exl3_lm_head_mode(8, 256, 256, 128, 256) == xe2::Exl3NcLmHeadMode::Unsupported);
    assert(xe2::nemochonk_exl3_lm_head_mode(8, 256, 256, -128, 128) == xe2::Exl3NcLmHeadMode::Unsupported);

    // Mathematical exactness: TP=2 column-sliced EXL3 supertile packing (zero-copy via exl3_pack_supertile_slice_into)
    // matches the corresponding columns of the full supertile bit-for-bit across odd/even & direct/SK1 bitrates.
    for (int bits2 : {5, 6, 8}) {
        const int K = 128, N = 256;
        const size_t words = (size_t)bits2 * 8;
        std::vector<uint16_t> tr_full((size_t)(K / 16) * (size_t)(N / 16) * words);
        uint32_t rng = 0x13579BDFu + (uint32_t)bits2;
        auto next_u16 = [&]() -> uint16_t {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<uint16_t>(rng >> 16);
        };
        for (auto& v : tr_full) v = next_u16();

        std::vector<uint32_t> full_pack(xe2::exl3_supertile_words(K, N, bits2), 0);
        xe2::exl3_pack_supertile_into(tr_full.data(), K, N, bits2, full_pack.data(), 1);
        const size_t total_rows = (size_t)(K / 128) * (size_t)(2 * bits2);

        for (int rank = 0; rank < 2; ++rank) {
            const int c0 = rank * 128;
            const size_t half_words = xe2::exl3_supertile_words(K, 128, bits2);
            std::vector<uint32_t> half_pack(half_words, 0);
            xe2::exl3_pack_supertile_slice_into(tr_full.data(), K, N, bits2, 0, K, c0, 128, half_pack.data(), 1);
            for (size_t r = 0; r < total_rows; ++r) {
                assert(std::memcmp(half_pack.data() + r * 128u,
                                   full_pack.data() + r * (size_t)N + (size_t)c0,
                                   128u * sizeof(uint32_t)) == 0);
            }
            const size_t w_bytes = half_words * sizeof(uint32_t);
            assert(xe2::exl3_weight_bytes(K, 128, bits2) == w_bytes + (size_t)(K + 128) * sizeof(uint16_t));
        }
    }

    // Fail-closed null & out-of-bounds slice throws
    bool threw = false;
    std::vector<uint32_t> dst(16, 0);
    try {
        xe2::exl3_pack_supertile_slice_into(nullptr, 128, 256, 8, 0, 128, 0, 128, dst.data(), 1);
    } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    threw = false;
    std::vector<uint16_t> dummy(16, 0);
    try {
        xe2::exl3_pack_supertile_slice_into(dummy.data(), 128, 256, 8, 0, 128, 192, 128, dst.data(), 1);
    } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
}

} // namespace

int main() {
    test_config_nano_and_flash();
    test_gdp_householder3_vs_expanded_gdn();
    test_wide_residual_and_clamped_relu2();
    test_mxfp4_and_fp8_kv_roundtrip();
    test_router_score_vs_logit_bias();
    test_cpu_cold_mxfp4_parity();
    test_exl3_hf_config_parsing();
    test_exl3_tensor_names_and_schema();
    test_exl3_pack_unpack_and_layout();
    test_exl3_wave_planner_and_inv_pmk();
    test_exl3_disk_reader_and_mul1();
    test_exl3_hardware_policy();
    test_exl3_lm_head_helpers();
    std::puts("test_nemochonk_cpu: ALL PASSED");
    return 0;
}
