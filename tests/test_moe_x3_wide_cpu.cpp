// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU verification for the opt-in wide-batch exact XeBit3 MoE kernels (XE_MOE_X3_WIDE_EXACT=1):
//   - qwen4_moe_x3_plan_wide16: full-batch [P] pair grouping into <=16-pair expert chunks
//     (compact, deterministic first-occurrence order, count/chunks bound, bijection over P).
//   - qwen4_moe_x3_gu_silu_bf16_xmx_grp_wide16 / _down_bf16_xmx_grp_wide16 /
//     qwen4_moe_x3_reduce_add_shared_exact_bf16 simulated with the M=1 reduction order
//     (4-way K-split gate_up, 2-half K-split down, separate rounded products reduce):
//     0-ULP bit-exact with serial M=1 rows for M={9,16,17,32,64,129}, all-same / mixed ids.
//   - Weight-pass count: sum_e ceil(count(e)/16) chunks vs 8-row slice unique-expert passes
//     (>=8x fewer at M=1024, E=256, top-8 realistic random routing).
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_moe_x3_wide_cpu.cpp -o /tmp/test_moe_x3_wide_cpu && /tmp/test_moe_x3_wide_cpu

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_fail;
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

std::vector<uint16_t> make_bf16(size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16(dist(rng));
    return v;
}
std::vector<float> make_f32(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

// Exact OpenCL q4_fwht128_sg16 reference (same as test_m16_single_pass_cpu).
void fwht128_sg16_ref(float block[128]) {
    float v[8][16];
    for (int j = 0; j < 8; ++j)
        for (int lane = 0; lane < 16; ++lane) v[j][lane] = block[j * 16 + lane];
    for (int mask : {1, 2, 4, 8}) {
        for (int j = 0; j < 8; ++j) {
            float nxt[16];
            for (int lane = 0; lane < 16; ++lane) {
                const float a = v[j][lane], b = v[j][lane ^ mask];
                nxt[lane] = ((lane & mask) == 0) ? (a + b) : (b - a);
            }
            for (int lane = 0; lane < 16; ++lane) v[j][lane] = nxt[lane];
        }
    }
    const float inv = 0.08838834764831845f;
    for (int lane = 0; lane < 16; ++lane) {
        auto bfly = [](float& a, float& b) { const float s = a + b, d = a - b; a = s; b = d; };
        for (int j = 0; j < 8; j += 2) bfly(v[j][lane], v[j + 1][lane]);
        for (int j = 0; j < 8; j += 4) { bfly(v[j][lane], v[j + 2][lane]); bfly(v[j + 1][lane], v[j + 3][lane]); }
        for (int j = 0; j < 4; ++j)    bfly(v[j][lane], v[j + 4][lane]);
        for (int j = 0; j < 8; ++j)    block[j * 16 + lane] = v[j][lane] * inv;
    }
}
std::vector<uint16_t> fwht_rows_bf16(const std::vector<uint16_t>& x, const std::vector<int8_t>& signs,
                                     int rows, int K) {
    std::vector<uint16_t> out((size_t)rows * K);
    for (int r = 0; r < rows; ++r) {
        for (int blk = 0; blk < K / 128; ++blk) {
            float buf[128];
            const int base = blk * 128;
            for (int i = 0; i < 128; ++i)
                buf[i] = bf16_to_f32(x[(size_t)r * K + base + i]) * (float)signs[base + i];
            fwht128_sg16_ref(buf);
            for (int i = 0; i < 128; ++i)
                out[(size_t)r * K + base + i] = f32_to_bf16(buf[i]);
        }
    }
    return out;
}

// CPU model of the DG2 SG8 x3 16-k dot: two DPAS calls (offset bf16(-12) + packed bf16(8+q)),
// q is the logical 3-bit code q-4 stored here as 0..7. The same routine is used by M=1 and
// wide kernels, so only grouping/reduction structure is under test.
inline float x3_k16_dot(const uint16_t* a16, const uint8_t* q16) {
    float d = 0.0f;
    for (int j = 0; j < 16; ++j) d += bf16_to_f32(a16[j]) * (-12.0f);
    for (int j = 0; j < 16; ++j) {
        const uint16_t bq = (uint16_t)(0x4100u | ((uint32_t)(q16[j] & 7u) << 4));
        d += bf16_to_f32(a16[j]) * bf16_to_f32(bq);
    }
    return d;
}

struct MockX3 {
    int E, N, K;
    std::vector<uint8_t> q;  // [E, K, N] logical 3-bit code 0..7
    std::vector<uint16_t> u; // [E, K/64, N] 16-bit scale word (4 nibbles +1)
    std::vector<float> d;    // [E, N]
    std::vector<float> b;    // [E, N]
};
MockX3 make_x3(int E, int N, int K, std::mt19937& rng) {
    MockX3 t{E, N, K, {}, {}, {}, {}};
    t.q.resize((size_t)E * K * N);
    t.u.resize((size_t)E * (K / 64) * N);
    for (auto& v : t.q) v = (uint8_t)(rng() & 7u);
    for (auto& v : t.u) v = (uint16_t)(rng() & 0xFFFFu);
    t.d = make_f32((size_t)E * N, rng, -0.02f, 0.02f);
    t.b = make_f32((size_t)E * N, rng, -0.1f, 0.1f);
    return t;
}

// one pair's GU (gate+up+silu) exactly in the M=1 / wide kernel reduction order.
void x3_gu_pair(const std::vector<uint16_t>& X_rot, const MockX3& eg, int e, int token, int top_k,
                int col, std::vector<uint16_t>& out_act, int p) {
    const int I = eg.N / 2;
    const int K = eg.K;
    const int n_blk = K >> 7;
    const int N2 = 2 * I;
    const int cw_g = col;
    const int cw_u = I + col;
    float pg[4] = {}, pu[4] = {};
    for (int ks = 0; ks < 4; ++ks) {
        float ag = 0.0f, au = 0.0f;
        for (int blk = ks; blk < n_blk; blk += 4) {
            const int uk0 = blk * 2;
            const uint16_t ug0 = eg.u[((size_t)e * (K / 64) + uk0) * N2 + cw_g];
            const uint16_t ug1 = eg.u[((size_t)e * (K / 64) + uk0 + 1) * N2 + cw_g];
            const uint16_t uu0 = eg.u[((size_t)e * (K / 64) + uk0) * N2 + cw_u];
            const uint16_t uu1 = eg.u[((size_t)e * (K / 64) + uk0 + 1) * N2 + cw_u];
            for (int b32 = 0; b32 < 4; ++b32) {
                const int g0 = b32 * 2;
                const int k0 = blk * 128 + g0 * 16;
                const int sh0 = (b32 & 1) * 8;
                const uint16_t ug4 = (b32 < 2) ? ug0 : ug1;
                const uint16_t uu4 = (b32 < 2) ? uu0 : uu1;
                uint8_t qg0[16], qg1[16], qu0[16], qu1[16];
                for (int j = 0; j < 16; ++j) {
                    qg0[j] = eg.q[((size_t)e * K + k0 + j) * N2 + cw_g];
                    qg1[j] = eg.q[((size_t)e * K + k0 + 16 + j) * N2 + cw_g];
                    qu0[j] = eg.q[((size_t)e * K + k0 + j) * N2 + cw_u];
                    qu1[j] = eg.q[((size_t)e * K + k0 + 16 + j) * N2 + cw_u];
                }
                ag = std::fma((float)(((ug4 >> sh0) & 0xFu) + 1u),
                              x3_k16_dot(&X_rot[(size_t)token * K + k0], qg0), ag);
                ag = std::fma((float)(((ug4 >> (sh0 + 4)) & 0xFu) + 1u),
                              x3_k16_dot(&X_rot[(size_t)token * K + k0 + 16], qg1), ag);
                au = std::fma((float)(((uu4 >> sh0) & 0xFu) + 1u),
                              x3_k16_dot(&X_rot[(size_t)token * K + k0], qu0), au);
                au = std::fma((float)(((uu4 >> (sh0 + 4)) & 0xFu) + 1u),
                              x3_k16_dot(&X_rot[(size_t)token * K + k0 + 16], qu1), au);
            }
        }
        pg[ks] = ag;
        pu[ks] = au;
    }
    const float tg = pg[0] + pg[1] + pg[2] + pg[3];
    const float tu = pu[0] + pu[1] + pu[2] + pu[3];
    const float gv = std::fma(tg, eg.d[(size_t)e * N2 + cw_g], eg.b[(size_t)e * N2 + cw_g]);
    const float uv = std::fma(tu, eg.d[(size_t)e * N2 + cw_u], eg.b[(size_t)e * N2 + cw_u]);
    const float act = (gv / (1.0f + std::exp(-gv))) * uv;
    out_act[(size_t)p * I + col] = f32_to_bf16(act);
    (void)top_k;
}

// one pair's down (unscaled out_e = bf16(fma(tot, d, b))) in M=1 / wide kernel order.
uint16_t x3_down_pair(const std::vector<uint16_t>& Act_rot, const MockX3& ed, int e, int p, int col) {
    const int K = ed.K;
    const int N = ed.N;
    const int n_blk = K >> 7;
    const int n_half = (n_blk + 1) >> 1;
    float part[2] = {};
    for (int ks = 0; ks < 2; ++ks) {
        const int b0 = ks * n_half;
        const int b1 = (ks == 0) ? n_half : n_blk;
        float acc = 0.0f;
        for (int blk = b0; blk < b1; ++blk) {
            const int uk0 = blk * 2;
            const uint16_t u0 = ed.u[((size_t)e * (K / 64) + uk0) * N + col];
            const uint16_t u1 = ed.u[((size_t)e * (K / 64) + uk0 + 1) * N + col];
            for (int b32 = 0; b32 < 4; ++b32) {
                const int g0 = b32 * 2;
                const int k0 = blk * 128 + g0 * 16;
                const int sh0 = (b32 & 1) * 8;
                const uint16_t u4 = (b32 < 2) ? u0 : u1;
                uint8_t q0[16], q1[16];
                for (int j = 0; j < 16; ++j) {
                    q0[j] = ed.q[((size_t)e * K + k0 + j) * N + col];
                    q1[j] = ed.q[((size_t)e * K + k0 + 16 + j) * N + col];
                }
                acc = std::fma((float)(((u4 >> sh0) & 0xFu) + 1u),
                               x3_k16_dot(&Act_rot[(size_t)p * K + k0], q0), acc);
                acc = std::fma((float)(((u4 >> (sh0 + 4)) & 0xFu) + 1u),
                               x3_k16_dot(&Act_rot[(size_t)p * K + k0 + 16], q1), acc);
            }
        }
        part[ks] = acc;
    }
    const float tot = part[0] + part[1];
    const float out_e_f = std::fma(tot, ed.d[(size_t)e * N + col], ed.b[(size_t)e * N + col]);
    return f32_to_bf16(out_e_f);
}

// Exact simulator of qwen4_moe_x3_plan_wide16 (offsets by expert ascending, pairs ascending).
// Plan layout: [0..max_chunks) expert, [max_chunks..2*max_chunks) count,
// [2*max_chunks + c*16 + j] pair p. Returns total chunks.
int sim_plan_wide16(const std::vector<int>& ids, int P, int E, int max_chunks, std::vector<int>& plan) {
    plan.assign((size_t)(2 * max_chunks + max_chunks * 16), 0);
    for (int c = 0; c < max_chunks; ++c) { plan[(size_t)c] = -1; plan[(size_t)(max_chunks + c)] = 0; }
    std::vector<int> cnt(E, 0);
    for (int p = 0; p < P; ++p) {
        const int e = ids[(size_t)p];
        if (e >= 0 && e < E) ++cnt[(size_t)e];
    }
    std::vector<int> off(E, 0);
    int total = 0;
    for (int e = 0; e < E; ++e) {
        off[(size_t)e] = total;
        total += (cnt[(size_t)e] + 15) >> 4;
    }
    std::vector<int> pos(E, 0);
    for (int p = 0; p < P; ++p) {
        const int e = ids[(size_t)p];
        if (e < 0 || e >= E) continue;
        const int j = pos[(size_t)e] & 15;
        const int c = off[(size_t)e] + (pos[(size_t)e] >> 4);
        if (j == 0) {
            plan[(size_t)c] = e;
            const int rem = cnt[(size_t)e] - pos[(size_t)e];
            plan[(size_t)(max_chunks + c)] = (rem < 16) ? rem : 16;
        }
        plan[(size_t)(2 * max_chunks + c * 16 + j)] = p;
        ++pos[(size_t)e];
    }
    return total;
}

int wide_chunk_bound(int P, int E) {
    return std::min(P, (P + 15 * E) / 16);
}

// Exact simulator of qwen4_moe_x3_plan_wide16_fast: 64 segments of <=256 pairs build per-segment
// expert histograms (local ushort s_pos[64][256]), turn them into exclusive segment bases, emit
// chunk descriptors, then fill pair rows from each segment in ascending p. Must match
// sim_plan_wide16 bit-for-bit including invalid-pair handling and [total..max_chunks) fill.
int sim_plan_wide16_fast(const std::vector<int>& ids, int P, int E, int max_chunks, std::vector<int>& plan) {
    plan.assign((size_t)(2 * max_chunks + max_chunks * 16), 0);
    for (int c = 0; c < max_chunks; ++c) { plan[(size_t)c] = -1; plan[(size_t)(max_chunks + c)] = 0; }
    if (P < 0 || P > 16384 || E > 256) return 0;
    const int nseg = (P + 255) >> 8;
    std::vector<int> pos((size_t)nseg * 256, 0);
    for (int s = 0; s < nseg; ++s) {
        const int p0 = s * 256, p1 = std::min(P, p0 + 256);
        for (int p = p0; p < p1; ++p) {
            const int e = ids[(size_t)p];
            if (e >= 0 && e < E) ++pos[(size_t)s * 256 + e];
        }
    }
    std::vector<int> total(E, 0), nch(E, 0), off(E, 0);
    for (int e = 0; e < E; ++e) {
        int acc = 0;
        for (int s = 0; s < nseg; ++s) {
            const int c = pos[(size_t)s * 256 + e];
            pos[(size_t)s * 256 + e] = acc;
            acc += c;
        }
        total[(size_t)e] = acc;
        nch[(size_t)e] = (acc + 15) >> 4;
    }
    int total_chunks = 0;
    for (int e = 0; e < E; ++e) { off[(size_t)e] = total_chunks; total_chunks += nch[(size_t)e]; }
    for (int e = 0; e < E; ++e) {
        for (int c = 0; c < nch[(size_t)e]; ++c) {
            const int chunk = off[(size_t)e] + c;
            const int rem = total[(size_t)e] - c * 16;
            plan[(size_t)chunk] = e;
            plan[(size_t)(max_chunks + chunk)] = (rem < 16) ? rem : 16;
        }
    }
    for (int s = 0; s < nseg; ++s) {
        const int p0 = s * 256, p1 = std::min(P, p0 + 256);
        for (int p = p0; p < p1; ++p) {
            const int e = ids[(size_t)p];
            if (e < 0 || e >= E) continue;
            const int rank = pos[(size_t)s * 256 + e]++;
            const int chunk = off[(size_t)e] + (rank >> 4);
            const int j = rank & 15;
            plan[(size_t)(2 * max_chunks + chunk * 16 + j)] = p;
        }
    }
    for (int q = total_chunks; q < max_chunks; ++q) {
        plan[(size_t)q] = -1;
        plan[(size_t)(max_chunks + q)] = 0;
    }
    return total_chunks;
}

void test_plan_wide16() {
    std::mt19937 rng(12345);
    bool ok = true;
    int checked = 0;
    const int E = 256, top_k = 8;
    std::vector<int> ms = {9, 16, 17, 32, 33, 64, 129, 1024};
    for (int M : ms) {
        const int P = M * top_k;
        const int maxc = wide_chunk_bound(P, E);
        std::vector<int> ids((size_t)P);
        // Random unique experts per token (top-8).
        std::vector<int> pool(E);
        for (int i = 0; i < E; ++i) pool[(size_t)i] = i;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k) {
                const int j = k + (int)(rng() % (uint32_t)(E - k));
                std::swap(pool[(size_t)k], pool[(size_t)j]);
                ids[(size_t)m * top_k + k] = pool[(size_t)k];
            }
        }
        std::vector<int> plan;
        const int total = sim_plan_wide16(ids, P, E, maxc, plan);
        if (total <= 0 || total > maxc) ok = false;
        // Expected chunk count = sum ceil(cnt/16).
        std::vector<int> cnt(E, 0);
        for (int p = 0; p < P; ++p) ++cnt[(size_t)ids[(size_t)p]];
        int expect = 0;
        for (int e = 0; e < E; ++e) expect += (cnt[(size_t)e] + 15) >> 4;
        if (total != expect) ok = false;
        // Verify bijection over pairs and per-chunk invariants.
        std::vector<int> seen((size_t)P, 0);
        for (int c = 0; c < total; ++c) {
            const int e = plan[(size_t)c];
            const int n = plan[(size_t)(maxc + c)];
            if (e < 0 || e >= E || n < 1 || n > 16) { ok = false; break; }
            int prev = -1;
            for (int j = 0; j < n; ++j) {
                const int p = plan[(size_t)(2 * maxc + c * 16 + j)];
                if (p < 0 || p >= P || p <= prev || ids[(size_t)p] != e) { ok = false; break; }
                prev = p;
                ++seen[(size_t)p];
            }
        }
        for (int c = total; c < maxc; ++c)
            if (plan[(size_t)c] != -1 || plan[(size_t)(maxc + c)] != 0) ok = false;
        for (int p = 0; p < P; ++p) if (seen[(size_t)p] != 1) ok = false;
        ++checked;
    }
    // All tokens route to the same 8 experts: each expert splits into ceil(M/16) chunks.
    for (int M : {9, 17, 32, 33}) {
        const int P = M * top_k;
        const int maxc = wide_chunk_bound(P, E);
        std::vector<int> ids((size_t)P);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < top_k; ++k) ids[(size_t)m * top_k + k] = k;
        std::vector<int> plan;
        const int total = sim_plan_wide16(ids, P, E, maxc, plan);
        const int expect = top_k * ((M + 15) / 16);
        if (total != expect) ok = false;
        // Every chunk count is 16 except the last chunk of each expert.
        for (int e = 0; e < top_k; ++e) {
            int chunks = (M + 15) / 16;
            int remaining = M;
            for (int ci = 0; ci < chunks; ++ci) {
                const int c = e * chunks + ci;
                const int want = (remaining < 16) ? remaining : 16;
                if (plan[(size_t)c] != e || plan[(size_t)(maxc + c)] != want) ok = false;
                for (int j = 0; j < want; ++j) {
                    const int p = plan[(size_t)(2 * maxc + c * 16 + j)];
                    const int want_p = (ci * 16 + j) * top_k + e;
                    if (p != want_p || ids[(size_t)p] != e) ok = false;
                }
                remaining -= want;
            }
        }
        ++checked;
    }
    check(ok && checked == (int)ms.size() + 4,
          "plan_wide16: compact deterministic <=16-pair chunks, bijection & bounds (M=9..1024, E=256)");

    // Fast plan kernel algorithm must produce the same Plan table as plan_wide16 for every P,
    // including 256-pair segment boundaries and the kernel's P <= 16384 scheduling bound.
    bool fast_ok = true;
    int fast_checked = 0;
    const int E_fast = 256;
    std::vector<int> m_fast = {9, 16, 17, 32, 33, 64, 129, 1024, 2048};
    for (int M : m_fast) {
        const int P = M * 8;
        const int maxc = wide_chunk_bound(P, E_fast);
        std::vector<int> ids((size_t)P);
        std::vector<int> pool(E_fast);
        for (int i = 0; i < E_fast; ++i) pool[(size_t)i] = i;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < 8; ++k) {
                const int j = k + (int)(rng() % (uint32_t)(E_fast - k));
                std::swap(pool[(size_t)k], pool[(size_t)j]);
                ids[(size_t)m * 8 + k] = pool[(size_t)k];
            }
        }
        if (M == 33) {  // exercise P=264 across segment 0/1 and a sparse tail
            for (int p = 250; p < P; ++p) ids[(size_t)p] = (p & 1) ? -1 : 999;
        }
        std::vector<int> p_old, p_fast;
        const int t_old = sim_plan_wide16(ids, P, E_fast, maxc, p_old);
        const int t_fast = sim_plan_wide16_fast(ids, P, E_fast, maxc, p_fast);
        if (t_old != t_fast || p_old != p_fast) fast_ok = false;
        ++fast_checked;
    }
    // All-same routing at the maximum fast-kernel P=16384 and at P=256 (one full segment).
    for (int M : {32, 2048}) {
        const int P = M * 8;
        const int maxc = wide_chunk_bound(P, E_fast);
        std::vector<int> ids((size_t)P);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < 8; ++k) ids[(size_t)m * 8 + k] = k;
        std::vector<int> p_old, p_fast;
        const int t_old = sim_plan_wide16(ids, P, E_fast, maxc, p_old);
        const int t_fast = sim_plan_wide16_fast(ids, P, E_fast, maxc, p_fast);
        if (t_old != t_fast || p_old != p_fast) fast_ok = false;
        ++fast_checked;
    }
    check(fast_ok && fast_checked == (int)m_fast.size() + 2,
          "plan_wide16_fast: segmented histogram matches plan_wide16 exactly (P=72..16384, segments/edges)");

    // Weight-pass reduction vs the current <=8-row exact slice loop at M=1024 realistic routing.
    const int M = 1024, P = M * top_k;
    std::vector<int> ids((size_t)P);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) ids[(size_t)m * top_k + k] = (int)(rng() % E);
    }
    // Make each token's top-8 distinct (sorted sample; router top-k is unique).
    for (int m = 0; m < M; ++m) {
        std::set<int> used;
        for (int k = 0; k < top_k; ) {
            const int e = (int)(rng() % E);
            if (used.insert(e).second) ids[(size_t)m * top_k + k++] = e;
        }
    }
    std::vector<int> plan;
    const int chunks = sim_plan_wide16(ids, P, E, wide_chunk_bound(P, E), plan);
    int old_passes = 0;
    for (int r0 = 0; r0 < M; r0 += 8) {
        std::set<int> uniq;
        for (int m = r0; m < r0 + 8 && m < M; ++m)
            for (int k = 0; k < top_k; ++k) uniq.insert(ids[(size_t)m * top_k + k]);
        old_passes += (int)uniq.size();
    }
    const bool speed_ok = chunks > 0 && chunks * 8 <= old_passes && old_passes <= 128 * E;
    check(speed_ok, "weight passes M=1024 E=256: chunks=" + std::to_string(chunks) +
                    " vs 8-row exact slices=" + std::to_string(old_passes) +
                    " (" + std::to_string((double)old_passes / chunks) + "x fewer)");
}

void test_wide_parity() {
    const int top_k = 8, E = 32, K_gu = 256, I = 128, N_dn = 64;
    const int E_small = E;
    std::mt19937 rng(2026);
    auto eg = make_x3(E_small, 2 * I, K_gu, rng);
    auto ed = make_x3(E_small, N_dn, I, rng);
    auto signs = std::vector<int8_t>(I);
    for (auto& s : signs) s = (rng() & 1u) ? int8_t(1) : int8_t(-1);
    bool ok = true;
    for (int M : {9, 16, 17, 32, 64, 129}) {
        const int P = M * top_k;
        const int maxc = wide_chunk_bound(P, E_small);
        auto X_rot = make_bf16((size_t)M * K_gu, rng, 0.3f);
        auto sh_out = make_bf16((size_t)M * N_dn, rng, 0.3f);
        auto wts = make_f32((size_t)P, rng, 0.05f, 0.3f);
        auto sh_gate = make_f32((size_t)M, rng, 0.1f, 0.9f);
        std::vector<int> ids((size_t)P);
        for (int m = 0; m < M; ++m) {
            if (m % 3 == 0) {
                // hot 8 experts for every token: exercises >16-token chunk splitting
                for (int k = 0; k < top_k; ++k) ids[(size_t)m * top_k + k] = k;
            } else {
                std::set<int> used;
                for (int k = 0; k < top_k; ) {
                    const int e = (int)(rng() % E_small);
                    if (used.insert(e).second) ids[(size_t)m * top_k + k++] = e;
                }
            }
        }
        // Reference M=1 serial rows.
        std::vector<uint16_t> ref_act((size_t)P * I);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < top_k; ++k) {
                const int p = m * top_k + k;
                for (int col = 0; col < I; ++col)
                    x3_gu_pair(X_rot, eg, ids[(size_t)p], m, top_k, col, ref_act, p);
            }
        auto ref_arot = fwht_rows_bf16(ref_act, signs, P, I);
        std::vector<uint16_t> ref_pair((size_t)P * N_dn);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < top_k; ++k) {
                const int p = m * top_k + k;
                for (int col = 0; col < N_dn; ++col)
                    ref_pair[(size_t)p * N_dn + col] = x3_down_pair(ref_arot, ed, ids[(size_t)p], p, col);
            }
        std::vector<uint16_t> ref_out((size_t)M * N_dn);
        for (int m = 0; m < M; ++m)
            for (int col = 0; col < N_dn; ++col) {
                float sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int p = m * top_k + k;
                    const float out_e = bf16_to_f32(ref_pair[(size_t)p * N_dn + col]);
                    const float val = out_e * wts[(size_t)p];
                    if (k == 0) sum = val; else sum += val;
                }
                const float sh = bf16_to_f32(sh_out[(size_t)m * N_dn + col]) * sh_gate[(size_t)m];
                ref_out[(size_t)m * N_dn + col] = f32_to_bf16(sum + sh);
            }

        // Wide exact chunk path (same kernel order, driven by the chunk plan).
        std::vector<int> plan;
        const int total = sim_plan_wide16(ids, P, E_small, maxc, plan);
        if (total <= 0 || total > maxc) ok = false;
        std::vector<uint16_t> w_act((size_t)P * I, 0);
        int gu_chunk_passes = 0;
        for (int c = 0; c < total; ++c) {
            const int e = plan[(size_t)c];
            const int n = plan[(size_t)(maxc + c)];
            ++gu_chunk_passes;
            for (int j = 0; j < n; ++j) {
                const int p = plan[(size_t)(2 * maxc + c * 16 + j)];
                const int m = p / top_k;
                for (int col = 0; col < I; ++col)
                    x3_gu_pair(X_rot, eg, e, m, top_k, col, w_act, p);
            }
        }
        auto w_arot = fwht_rows_bf16(w_act, signs, P, I);
        std::vector<uint16_t> w_pair((size_t)P * N_dn, 0);
        int dn_chunk_passes = 0;
        for (int c = 0; c < total; ++c) {
            const int e = plan[(size_t)c];
            const int n = plan[(size_t)(maxc + c)];
            ++dn_chunk_passes;
            for (int j = 0; j < n; ++j) {
                const int p = plan[(size_t)(2 * maxc + c * 16 + j)];
                for (int col = 0; col < N_dn; ++col)
                    w_pair[(size_t)p * N_dn + col] = x3_down_pair(w_arot, ed, e, p, col);
            }
        }
        std::vector<uint16_t> w_out((size_t)M * N_dn);
        // wide reduce kernel simulation (same separate-product order as M=1/grouped).
        int bad_out = 0, bad_pair = 0;
        for (int m = 0; m < M; ++m)
            for (int col = 0; col < N_dn; ++col) {
                float sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int p = m * top_k + k;
                    const float out_e = bf16_to_f32(w_pair[(size_t)p * N_dn + col]);
                    const float val = out_e * wts[(size_t)p];
                    if (k == 0) sum = val; else sum += val;
                }
                const float sh = bf16_to_f32(sh_out[(size_t)m * N_dn + col]) * sh_gate[(size_t)m];
                const uint16_t got = f32_to_bf16(sum + sh);
                w_out[(size_t)m * N_dn + col] = got;
                if (got != ref_out[(size_t)m * N_dn + col]) ++bad_out;
            }
        for (size_t i = 0; i < ref_pair.size(); ++i) if (ref_pair[i] != w_pair[i]) ++bad_pair;
        if (bad_out != 0 || bad_pair != 0 || w_act != ref_act || w_arot != ref_arot) ok = false;
        if (gu_chunk_passes != total || dn_chunk_passes != total) ok = false;
    }
    check(ok, "wide16 exact kernels: 0 bit-diff vs M=1 serial for M={9,16,17,32,64,129} "
              "(gate_up, FWHT, down pair outputs, exact reduce+shared)");
}

} // namespace

int main() {
    test_plan_wide16();
    test_wide_parity();
    if (g_fail > 0) {
        std::printf("\nFAILED %d checks\n", g_fail);
        return 1;
    }
    std::printf("\nALL WIDE XEBIT3 MOE CPU CHECKS PASSED\n");
    return 0;
}
