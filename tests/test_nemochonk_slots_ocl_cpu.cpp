// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Bit-exact parity of the NemoChonk *_slots kernels (shared decode step of several sequence slots) against the
// single-sequence kernels, run on the Intel OpenCL *CPU* runtime (no GPU is opened: only the CPU ICD is loaded).
//
// For every step a random subset of slots decodes one token in random row order. The reference runs the existing
// kernel with M = 1 for each slot in turn on that slot's own state; the candidate runs the *_slots kernel once over
// all rows. As in the engine, every slot's state lives in its own range, reached through a device table of slot base
// addresses (here SVM ranges in shuffled order with sentinel gaps), and the GDP state is a ring whose live entry is
// given per row. Outputs and every state byte must match (ndiff = 0), and nothing outside the slots may change.
//
//   g++ -std=c++20 -O2 tests/test_nemochonk_slots_ocl_cpu.cpp -lOpenCL -o /tmp/t && /tmp/t [kernels/nemochonk_ops.cl]
//
// Prints SKIP and exits 0 when no Intel CPU OpenCL runtime is installed. This proves the kernels' indexing and
// operation order; GPU (IGC) code generation still needs the live ndiff = 0 check.

#include "nemochonk_ocl_cpu_harness.hpp"

#include <array>
#include <functional>

namespace {

using namespace nc_ocl;

// Decode step: n distinct slots in random row order. The first steps force the batch-size edges (all slots, 1, 5, 9:
// a full chunk of 4 plus the 1-row tail), later steps are random.
std::vector<int> pick_rows(std::mt19937& rng, int num_slots, int step) {
    std::vector<int> all(num_slots);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    const int forced[4] = {num_slots, 1, std::min(5, num_slots), std::min(9, num_slots)};
    const int n = (step < 4) ? forced[step] : 1 + (int)(rng() % (uint32_t)num_slots);
    all.resize((size_t)n);
    return all;
}

// Candidate batch: the reference rows plus, optionally, one padding row (slot -1) at a random index. src[i] is the
// reference row behind candidate row i, or -1 for the padding row (its outputs are ignored, it must write nothing).
struct Cand {
    std::vector<int32_t> slot;
    std::vector<int> src;
    int size() const { return (int)slot.size(); }
};
Cand make_cand(std::mt19937& rng, const std::vector<int>& rows, bool pad) {
    Cand c;
    for (size_t m = 0; m < rows.size(); ++m) {
        c.slot.push_back(rows[m]);
        c.src.push_back((int)m);
    }
    if (pad) {
        const size_t at = rng() % (rows.size() + 1);
        c.slot.insert(c.slot.begin() + (long)at, -1);
        c.src.insert(c.src.begin() + (long)at, -1);
    }
    return c;
}
template <class T>
std::vector<T> gather_rows(const std::vector<T>& in, size_t row_elems, const Cand& c) {
    std::vector<T> out((size_t)c.size() * row_elems);
    for (int i = 0; i < c.size(); ++i) {
        const int sr = c.src[(size_t)i] >= 0 ? c.src[(size_t)i] : 0;  // padding row: arbitrary real data
        std::copy(in.begin() + (long)((size_t)sr * row_elems), in.begin() + (long)((size_t)(sr + 1) * row_elems),
                  out.begin() + (long)((size_t)i * row_elems));
    }
    return out;
}

// ---- GDP conv + recurrence ------------------------------------------------------------------------------------
void test_gdp(Cl& cl, int n_heads, int num_slots, int steps, uint32_t seed, bool has_lb, bool pad = false) {
    std::mt19937 rng(seed);
    const int q_dim = n_heads * 128, k_dim = n_heads * 384, v_dim = n_heads * 192;
    const int C = q_dim + k_dim + v_dim;
    const int in_stride = C + 24;                 // conv input lives inside a wider qkvg row
    const int db_off = 5, db_stride = db_off + n_heads * 4 + 3;
    const size_t s_elems = (size_t)n_heads * 64 * 128;
    const float lb = -20.0f;

    const auto conv_w = rand_vec(rng, (size_t)C * 4, 0.5f, false);
    const auto a_log = rand_vec(rng, (size_t)n_heads, 1.0f, false);
    const auto dt_bias = rand_vec(rng, (size_t)n_heads, 1.0f, false);

    // Reference state per slot (host): a ring of kRing entries (the engine keeps 5 with MTP rollback, 1 without);
    // candidate state in slot ranges reached through pointer tables.
    constexpr int kRing = 3;
    const size_t c_elems = (size_t)3 * C;
    std::vector<std::vector<uint16_t>> ref_ring((size_t)num_slots);
    std::vector<std::vector<float>> ref_s((size_t)num_slots);
    SlotPool ring_pool(cl, num_slots, (size_t)kRing * c_elems * 2, seed * 3u + 1u);
    SlotPool s_pool(cl, num_slots, (size_t)kRing * s_elems * 4, seed * 3u + 2u);
    std::uniform_real_distribution<float> us(-0.05f, 0.05f);
    for (int s = 0; s < num_slots; ++s) {
        ref_ring[(size_t)s] = rand_vec(rng, (size_t)kRing * c_elems, 1.0f, true);
        ref_s[(size_t)s].resize((size_t)kRing * s_elems);
        for (auto& x : ref_s[(size_t)s]) x = us(rng);
        ring_pool.write(s, ref_ring[(size_t)s].data(), ref_ring[(size_t)s].size() * 2);
        s_pool.write(s, ref_s[(size_t)s].data(), ref_s[(size_t)s].size() * 4);
    }

    Kern k_conv1(cl.kernel("nc_gdp_conv_silu_bf16"));
    Kern k_recur1(cl.kernel("nc_gdp_recur_h3_bf16"));
    Kern k_conv_n(cl.kernel("nc_gdp_conv_silu_slots_bf16"));
    Kern k_recur_n(cl.kernel("nc_gdp_recur_h3_slots_bf16"));

    Mem d_conv_w(cl.buf(conv_w.size() * 2, conv_w.data()));
    Mem d_alog(cl.buf(a_log.size() * 2, a_log.data()));
    Mem d_dtb(cl.buf(dt_bias.size() * 2, dt_bias.data()));
    k_conv_n.svm_ptrs({ring_pool.base});
    k_recur_n.svm_ptrs({s_pool.base});
    Mem d_ring1(cl.buf((size_t)3 * C * 2));
    Mem d_s1(cl.buf(s_elems * 4));
    Mem d_in1(cl.buf((size_t)in_stride * 2));
    Mem d_conv1(cl.buf((size_t)C * 2));
    Mem d_db1(cl.buf((size_t)db_stride * 2));
    Mem d_out1(cl.buf((size_t)n_heads * 64 * 2));

    int checked_rows = 0;
    bool nontrivial = false;
    for (int step = 0; step < steps; ++step) {
        const auto rows = pick_rows(rng, num_slots, step);
        const int M = (int)rows.size();
        const int has_init = (step == 0 && (seed & 1u)) ? 0 : 1;
        const auto in = rand_vec(rng, (size_t)M * in_stride, 1.0f, true);
        const auto db = rand_vec(rng, (size_t)M * db_stride, 2.0f, false);
        std::vector<int> live((size_t)num_slots);
        for (auto& r : live) r = (int)(rng() % kRing);   // the live ring entry (gdp_cur_slot) of every slot

        // Reference: one session at a time with the single-session kernels (M = 1).
        std::vector<uint16_t> ref_conv((size_t)M * C), ref_out((size_t)M * n_heads * 64);
        for (int m = 0; m < M; ++m) {
            const int s = rows[(size_t)m];
            uint16_t* ring_live = ref_ring[(size_t)s].data() + (size_t)live[(size_t)s] * c_elems;
            float* s_live = ref_s[(size_t)s].data() + (size_t)live[(size_t)s] * s_elems;
            cl.write(d_ring1.m, ring_live, (size_t)3 * C * 2);
            cl.write(d_in1.m, in.data() + (size_t)m * in_stride, (size_t)in_stride * 2);
            k_conv1.args(d_in1, d_conv_w, d_ring1, d_ring1, d_conv1, 1, C, in_stride, has_init, 1, 0);
            cl.run(k_conv1.k, (size_t)(C + 255) / 256, 1, 256);
            cl.read(d_ring1.m, ring_live, (size_t)3 * C * 2);
            cl.read(d_conv1.m, ref_conv.data() + (size_t)m * C, (size_t)C * 2);

            cl.write(d_s1.m, s_live, s_elems * 4);
            cl.write(d_db1.m, db.data() + (size_t)m * db_stride, (size_t)db_stride * 2);
            k_recur1.args(d_conv1, d_db1, d_alog, d_dtb, d_s1, d_s1, d_out1, 1, n_heads, db_stride, db_off,
                          has_lb ? 1 : 0, lb, 1, 0);
            cl.run(k_recur1.k, (size_t)n_heads * 8, 1, 32);
            cl.read(d_s1.m, s_live, s_elems * 4);
            cl.read(d_out1.m, ref_out.data() + (size_t)m * n_heads * 64, (size_t)n_heads * 64 * 2);
        }

        // Candidate: one launch per kernel over all rows (plus an optional padding row).
        const Cand cd = make_cand(rng, rows, pad);
        const int MC = cd.size();
        const auto in_c = gather_rows(in, (size_t)in_stride, cd);
        const auto db_c = gather_rows(db, (size_t)db_stride, cd);
        std::vector<int32_t> ring_c((size_t)MC, 0);
        for (int i = 0; i < MC; ++i) {
            if (cd.slot[(size_t)i] >= 0) ring_c[(size_t)i] = live[(size_t)cd.slot[(size_t)i]];
        }
        Mem d_rows(cl.buf((size_t)MC * 4, cd.slot.data()));
        Mem d_ring_rows(cl.buf((size_t)MC * 4, ring_c.data()));
        Mem d_in(cl.buf(in_c.size() * 2, in_c.data()));
        Mem d_db(cl.buf(db_c.size() * 2, db_c.data()));
        Mem d_conv(cl.buf((size_t)MC * C * 2));
        Mem d_out(cl.buf((size_t)MC * n_heads * 64 * 2));
        k_conv_n.args(d_in, d_conv_w, TabArg{ring_pool.tab}, d_conv, d_rows, d_ring_rows, C, in_stride, has_init);
        cl.run(k_conv_n.k, (size_t)(C + 255) / 256, (size_t)MC, 256);
        k_recur_n.args(d_conv, d_db, d_alog, d_dtb, TabArg{s_pool.tab}, d_out, d_rows, d_ring_rows, n_heads, db_stride,
                       db_off, has_lb ? 1 : 0, lb);
        cl.run(k_recur_n.k, (size_t)n_heads * 8, (size_t)MC, 32);

        std::vector<uint16_t> got_conv((size_t)MC * C), got_out((size_t)MC * n_heads * 64);
        cl.read(d_conv.m, got_conv.data(), got_conv.size() * 2);
        cl.read(d_out.m, got_out.data(), got_out.size() * 2);

        for (int i = 0; i < MC; ++i) {
            const int m = cd.src[(size_t)i];
            if (m < 0) continue;
            expect_same("gdp conv out", ref_conv.data() + (size_t)m * C, got_conv.data() + (size_t)i * C, (size_t)C * 2, step);
            expect_same("gdp recur out", ref_out.data() + (size_t)m * n_heads * 64, got_out.data() + (size_t)i * n_heads * 64,
                        (size_t)n_heads * 64 * 2, step);
        }
        for (int s = 0; s < num_slots; ++s) {  // every ring entry: the live one updated, the others untouched
            std::vector<uint16_t> got_ring(ref_ring[(size_t)s].size());
            std::vector<float> got_s(ref_s[(size_t)s].size());
            ring_pool.read(s, got_ring.data(), got_ring.size() * 2);
            s_pool.read(s, got_s.data(), got_s.size() * 4);
            expect_same("gdp conv ring", ref_ring[(size_t)s].data(), got_ring.data(), got_ring.size() * 2, step);
            expect_same("gdp S state", ref_s[(size_t)s].data(), got_s.data(), got_s.size() * 4, step);
        }
        if (ring_pool.gap_damage() || s_pool.gap_damage()) {
            if (!g_quiet) std::printf("  [FAIL] gdp step %d: write outside the slot ranges\n", step);
            ++g_fail;
        }
        for (uint16_t v : got_out) nontrivial = nontrivial || ((v & 0x7FFF) != 0);
        checked_rows += M;
    }
    if (!nontrivial) {
        std::printf("  [FAIL] gdp: recurrence output is all zero (runtime did not execute the kernels)\n");
        ++g_fail;
    }
    std::printf("  gdp H=%d slots=%d steps=%d lb=%d pad=%d: %d rows checked\n", n_heads, num_slots, steps, has_lb ? 1 : 0,
                pad ? 1 : 0, checked_rows);
}

// Sanity of the reference itself: the CPU runtime's conv output must match a scalar C++ evaluation closely.
void test_conv_matches_scalar(Cl& cl) {
    std::mt19937 rng(7);
    const int C = 1408, in_stride = C;
    const auto w = rand_vec(rng, (size_t)C * 4, 0.5f, false);
    const auto ring = rand_vec(rng, (size_t)3 * C, 1.0f, false);
    const auto x = rand_vec(rng, (size_t)C, 1.0f, false);
    std::vector<int32_t> rs{0}, rr{0};
    Kern k(cl.kernel("nc_gdp_conv_silu_slots_bf16"));
    SlotPool ring_pool(cl, 1, ring.size() * 2, 5u);
    ring_pool.write(0, ring.data(), ring.size() * 2);
    k.svm_ptrs({ring_pool.base});
    Mem d_in(cl.buf((size_t)C * 2, x.data())), d_w(cl.buf(w.size() * 2, w.data())), d_out(cl.buf((size_t)C * 2)),
        d_rs(cl.buf(4, rs.data())), d_rr(cl.buf(4, rr.data()));
    k.args(d_in, d_w, TabArg{ring_pool.tab}, d_out, d_rs, d_rr, C, in_stride, 1);
    cl.run(k.k, (size_t)(C + 255) / 256, 1, 256);
    std::vector<uint16_t> out((size_t)C);
    cl.read(d_out.m, out.data(), out.size() * 2);
    int bad = 0;
    for (int c = 0; c < C; ++c) {
        const float acc = bf2f(ring[(size_t)c]) * bf2f(w[(size_t)c * 4]) + bf2f(ring[(size_t)C + c]) * bf2f(w[(size_t)c * 4 + 1]) +
                          bf2f(ring[(size_t)2 * C + c]) * bf2f(w[(size_t)c * 4 + 2]) + bf2f(x[(size_t)c]) * bf2f(w[(size_t)c * 4 + 3]);
        const float ref = acc / (1.0f + std::exp(-acc));
        const float got = bf2f(out[(size_t)c]);
        if (std::fabs(got - ref) > 1e-2f * std::max(1.0f, std::fabs(ref))) ++bad;
    }
    if (bad) {
        std::printf("  [FAIL] conv vs scalar C++: %d of %d channels off\n", bad, C);
        ++g_fail;
    } else {
        std::printf("  conv slots kernel agrees with scalar C++ on %d channels\n", C);
    }
}

// ---- DSA FP8 KV store + indexer K store -----------------------------------------------------------------------
void test_dsa_store(Cl& cl, int num_slots, int slot_seq, int steps, uint32_t seed, bool pad = false) {
    std::mt19937 rng(seed);
    const int k_stride = 600, k_off = 40, v_off = 300;     // K and V inside a wider qkv row
    const int kw_stride = 136;                              // indexer K (128) + weights
    const float eps = 1e-6f;
    const auto ln_w = rand_vec(rng, 128, 1.0f, false);
    const auto ln_b = rand_vec(rng, 128, 0.1f, false);

    std::vector<std::vector<uint8_t>> ref_kv((size_t)num_slots, std::vector<uint8_t>((size_t)slot_seq * 528, 0));
    std::vector<std::vector<uint8_t>> ref_ik((size_t)num_slots, std::vector<uint8_t>((size_t)slot_seq * 128, 0));
    std::vector<std::vector<float>> ref_isc((size_t)num_slots, std::vector<float>((size_t)slot_seq, 0.0f));
    std::vector<int> next_pos((size_t)num_slots);
    for (auto& p : next_pos) p = 1 + (int)(rng() % 4);

    Kern k_kv1(cl.kernel("nc_dsa_kv_store_fp8"));
    Kern k_ik1(cl.kernel("nc_dsa_idx_k_store_fp8"));
    Kern k_kv_n(cl.kernel("nc_dsa_kv_store_fp8_slots"));
    Kern k_ik_n(cl.kernel("nc_dsa_idx_k_store_fp8_slots"));

    const int32_t null_pos[2] = {-1, -1};
    Mem d_null_pos(cl.buf(8, null_pos));
    Mem d_lnw(cl.buf(256, ln_w.data())), d_lnb(cl.buf(256, ln_b.data()));
    SlotPool kv_pool(cl, num_slots, (size_t)slot_seq * 528, seed * 5u + 1u);
    SlotPool ik_pool(cl, num_slots, (size_t)slot_seq * 128, seed * 5u + 2u);
    SlotPool isc_pool(cl, num_slots, (size_t)slot_seq * 4, seed * 5u + 3u);
    {
        std::vector<uint8_t> z((size_t)slot_seq * 528, 0);
        for (int s = 0; s < num_slots; ++s) {
            kv_pool.write(s, z.data(), (size_t)slot_seq * 528);
            ik_pool.write(s, z.data(), (size_t)slot_seq * 128);
            isc_pool.write(s, z.data(), (size_t)slot_seq * 4);
        }
    }
    k_kv_n.svm_ptrs({kv_pool.base});
    k_ik_n.svm_ptrs({ik_pool.base, isc_pool.base});
    Mem d_kv1(cl.buf((size_t)slot_seq * 528)), d_ik1(cl.buf((size_t)slot_seq * 128)), d_isc1(cl.buf((size_t)slot_seq * 4));
    Mem d_row1(cl.buf((size_t)k_stride * 2)), d_kw1(cl.buf((size_t)kw_stride * 2));

    int checked = 0;
    for (int step = 0; step < steps; ++step) {
        auto rows = pick_rows(rng, num_slots, step);
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](int s) { return next_pos[(size_t)s] >= slot_seq; }), rows.end());
        if (rows.empty()) break;
        const int M = (int)rows.size();
        auto qkv = rand_vec(rng, (size_t)M * k_stride, 2.0f, true);
        auto kw = rand_vec(rng, (size_t)M * kw_stride, 1.5f, true);
        if (step == 1) {  // an all-zero K half exercises the scale == 0 branch; Inf/NaN reach the FP8 encoder
            std::fill(qkv.begin() + k_off, qkv.begin() + k_off + 128, 0);
            qkv[(size_t)v_off + 3] = 0x7F80;  // +Inf
            qkv[(size_t)v_off + 7] = 0x7FC0;  // NaN
        }
        std::vector<int32_t> row_slot(rows.begin(), rows.end()), row_pos((size_t)M);
        for (int m = 0; m < M; ++m) row_pos[(size_t)m] = next_pos[(size_t)rows[(size_t)m]];

        for (int m = 0; m < M; ++m) {
            const int s = rows[(size_t)m];
            const int pos = row_pos[(size_t)m];
            cl.write(d_kv1.m, ref_kv[(size_t)s].data(), ref_kv[(size_t)s].size());
            cl.write(d_row1.m, qkv.data() + (size_t)m * k_stride, (size_t)k_stride * 2);
            k_kv1.args(d_row1, d_row1, d_kv1, pos, k_stride, k_off, k_stride, v_off, d_null_pos);
            cl.run(k_kv1.k, 1, 4, 128);
            cl.read(d_kv1.m, ref_kv[(size_t)s].data(), ref_kv[(size_t)s].size());

            cl.write(d_ik1.m, ref_ik[(size_t)s].data(), ref_ik[(size_t)s].size());
            cl.write(d_isc1.m, ref_isc[(size_t)s].data(), ref_isc[(size_t)s].size() * 4);
            cl.write(d_kw1.m, kw.data() + (size_t)m * kw_stride, (size_t)kw_stride * 2);
            k_ik1.args(d_kw1, d_lnw, d_lnb, d_ik1, d_isc1, pos, kw_stride, eps, d_null_pos);
            cl.run(k_ik1.k, 1, 1, 128);
            cl.read(d_ik1.m, ref_ik[(size_t)s].data(), ref_ik[(size_t)s].size());
            cl.read(d_isc1.m, ref_isc[(size_t)s].data(), ref_isc[(size_t)s].size() * 4);
        }

        const Cand cd = make_cand(rng, rows, pad);
        const int MC = cd.size();
        std::vector<int32_t> pos_c((size_t)MC);
        for (int i = 0; i < MC; ++i) pos_c[(size_t)i] = cd.src[(size_t)i] >= 0 ? row_pos[(size_t)cd.src[(size_t)i]] : 1;
        const auto qkv_c = gather_rows(qkv, (size_t)k_stride, cd);
        const auto kw_c = gather_rows(kw, (size_t)kw_stride, cd);
        Mem d_rs(cl.buf((size_t)MC * 4, cd.slot.data())), d_rp(cl.buf((size_t)MC * 4, pos_c.data()));
        Mem d_qkv(cl.buf(qkv_c.size() * 2, qkv_c.data())), d_kw(cl.buf(kw_c.size() * 2, kw_c.data()));
        k_kv_n.args(d_qkv, d_qkv, TabArg{kv_pool.tab}, d_rs, d_rp, slot_seq, k_stride, k_off, k_stride, v_off);
        cl.run(k_kv_n.k, (size_t)MC, 4, 128);
        k_ik_n.args(d_kw, d_lnw, d_lnb, TabArg{ik_pool.tab}, TabArg{isc_pool.tab}, d_rs, d_rp, slot_seq, kw_stride, eps);
        cl.run(k_ik_n.k, (size_t)MC, 1, 128);

        std::vector<uint8_t> kv((size_t)slot_seq * 528), ik((size_t)slot_seq * 128);
        std::vector<float> isc((size_t)slot_seq);
        for (int s = 0; s < num_slots; ++s) {
            kv_pool.read(s, kv.data(), kv.size());
            ik_pool.read(s, ik.data(), ik.size());
            isc_pool.read(s, isc.data(), isc.size() * 4);
            expect_same("dsa kv pool", ref_kv[(size_t)s].data(), kv.data(), kv.size(), step);
            expect_same("dsa idx k pool", ref_ik[(size_t)s].data(), ik.data(), ik.size(), step);
            expect_same("dsa idx scale pool", ref_isc[(size_t)s].data(), isc.data(), isc.size() * 4, step);
        }
        if (kv_pool.gap_damage() || ik_pool.gap_damage() || isc_pool.gap_damage()) {
            if (!g_quiet) std::printf("  [FAIL] dsa store step %d: write outside the slot ranges\n", step);
            ++g_fail;
        }
        for (int m = 0; m < M; ++m) ++next_pos[(size_t)rows[(size_t)m]];
        checked += M;
    }
    std::printf("  dsa store slots=%d slot_seq=%d pad=%d: %d rows checked\n", num_slots, slot_seq, pad ? 1 : 0, checked);
}

// ---- DSA indexer score + top-k + split-K attention + reduce ----------------------------------------------------
// Reference = exactly what NemoChonkModel::Impl::run_dsa launches for one session decoding one token (M = 1):
// scalar indexer score, radix multi-WG top-k at seq_len >= 24576 (else the sorted top-k), split-K attention with
// that session's own n_splits, then the split-K reduce.
struct AttnCase {
    int num_slots = 4, slot_seq = 200, topk = 64, n_idx_heads = 4, H = 8, steps = 4;
    uint32_t seed = 1;
    int min_pos = 1;
    bool has_indexer = true;     // false: dense attention over the whole span (indexer never runs)
    bool ties = false;           // indexer keys from 3 patterns with equal scales: massive score ties
    bool pad = false;            // candidate gets a padding row
    std::vector<int> edge_pos;   // positions drawn half of the time (e.g. topk-2 .. topk+1)
};

void test_dsa_attn(Cl& cl, const AttnCase& tc) {
    const int num_slots = tc.num_slots, slot_seq = tc.slot_seq, topk = tc.topk, n_idx_heads = tc.n_idx_heads;
    const int H = tc.H, steps = tc.steps, min_pos = tc.min_pos;
    const uint32_t seed = tc.seed;
    std::mt19937 rng(seed);
    const int q_stride = H * 256 + 512;
    const float attn_scale = 1.0f / 16.0f;
    const int kRadixSeq = 24576;
    std::uniform_real_distribution<float> uw(-1.0f, 1.0f);
    const float pow2s[6] = {0.0f, 0.0078125f, 0.03125f, 0.25f, 1.0f, 2.0f};

    // Session caches (pools): FP8 KV rows [K 256 | V 256 | 4 x F32 scales], indexer K FP8 + F32 scale.
    std::vector<uint8_t> kv_pool((size_t)num_slots * slot_seq * 528);
    std::vector<uint8_t> ik_pool((size_t)num_slots * slot_seq * 128);
    std::vector<float> isc_pool((size_t)num_slots * slot_seq);
    for (size_t r = 0; r < (size_t)num_slots * slot_seq; ++r) {
        uint8_t* row = kv_pool.data() + r * 528;
        for (int i = 0; i < 512; ++i) row[i] = rand_fp8(rng);
        float sc[4];
        for (auto& x : sc) x = pow2s[1 + rng() % 5];
        if (rng() % 97 == 0) sc[0] = 0.0f;  // an all-zero K half stores scale 0
        std::memcpy(row + 512, sc, 16);
        for (int i = 0; i < 128; ++i) ik_pool[r * 128 + (size_t)i] = rand_fp8(rng);
        isc_pool[r] = pow2s[1 + rng() % 5];
    }
    if (tc.ties) {  // 3 distinct indexer keys and one scale: almost every score ties with thousands of others
        std::vector<uint8_t> pat[3];
        for (auto& pt : pat) { pt.resize(128); for (auto& b : pt) b = rand_fp8(rng); }
        for (size_t r = 0; r < (size_t)num_slots * slot_seq; ++r) {
            std::copy(pat[r % 3].begin(), pat[r % 3].end(), ik_pool.begin() + (long)(r * 128));
            isc_pool[r] = 0.25f;
        }
    }
    SlotPool kv_slots(cl, num_slots, (size_t)slot_seq * 528, seed * 7u + 1u);
    SlotPool ik_slots(cl, num_slots, (size_t)slot_seq * 128, seed * 7u + 2u);
    SlotPool isc_slots(cl, num_slots, (size_t)slot_seq * 4, seed * 7u + 3u);
    for (int s = 0; s < num_slots; ++s) {
        kv_slots.write(s, kv_pool.data() + (size_t)s * slot_seq * 528, (size_t)slot_seq * 528);
        ik_slots.write(s, ik_pool.data() + (size_t)s * slot_seq * 128, (size_t)slot_seq * 128);
        isc_slots.write(s, isc_pool.data() + (size_t)s * slot_seq, (size_t)slot_seq * 4);
    }

    Kern k_score1(cl.kernel("nc_dsa_idx_score_fp8"));
    Kern k_topk1(cl.kernel("nc_dsa_topk_sorted"));
    Kern k_hist(cl.kernel("nc_dsa_topk_hist_wg"));
    Kern k_pick(cl.kernel("nc_dsa_topk_pick"));
    Kern k_wgc(cl.kernel("nc_dsa_topk_wg_count"));
    Kern k_wgs(cl.kernel("nc_dsa_topk_wg_scatter"));
    Kern k_attn1(cl.kernel("nc_dsa_mqa_attn_fp8_splitk"));
    Kern k_red(cl.kernel("nc_dsa_mqa_splitk_reduce"));
    Kern k_score_n(cl.kernel("nc_dsa_idx_score_fp8_slots"));
    Kern k_topk_n(cl.kernel("nc_dsa_topk_sorted_slots"));
    Kern k_attn_n(cl.kernel("nc_dsa_mqa_attn_fp8_splitk_slots"));
    k_score_n.svm_ptrs({ik_slots.base, isc_slots.base});
    k_attn_n.svm_ptrs({kv_slots.base});

    const int32_t null_pos[2] = {-1, -1};
    Mem d_null_pos(cl.buf(8, null_pos));
    std::vector<uint32_t> zeros_hist((size_t)16 * 2048, 0u);
    Mem d_hist(cl.buf(zeros_hist.size() * 4, zeros_hist.data()));
    Mem d_meta(cl.buf((size_t)16 * 8 * 4, zeros_hist.data()));
    Mem d_wgc(cl.buf((size_t)16 * 32 * 2 * 4, zeros_hist.data()));

    int checked = 0, sparse_rows = 0, radix_rows = 0;
    for (int step = 0; step < steps; ++step) {
        const auto rows = pick_rows(rng, num_slots, step);
        const int M = (int)rows.size();
        std::vector<int32_t> row_slot(rows.begin(), rows.end()), row_pos((size_t)M);
        int max_seq = 0, max_splits = 1;
        for (int m = 0; m < M; ++m) {
            // Mix of dense rows (seq <= topk), sparse rows, and the exact boundary.
            int pos;
            const int r = (int)(rng() % 4);
            if (!tc.edge_pos.empty() && (rng() & 1)) pos = tc.edge_pos[rng() % tc.edge_pos.size()];
            else if (r == 0) pos = std::min(slot_seq - 1, std::max(min_pos, topk - 1));      // seq == topk (dense)
            else if (r == 1) pos = std::min(slot_seq - 1, std::max(min_pos, topk));     // seq == topk + 1 (sparse)
            else pos = min_pos + (int)(rng() % (uint32_t)(slot_seq - min_pos));
            row_pos[(size_t)m] = pos;
            const int seq = pos + 1;
            max_seq = std::max(max_seq, seq);
            const bool sparse = tc.has_indexer && seq > topk;
            const int steps_row = sparse ? topk : seq;
            max_splits = std::max(max_splits, (steps_row + 31) / 32);
        }
        const int score_stride = max_seq;

        std::vector<uint8_t> q_fp8((size_t)M * n_idx_heads * 128);
        for (auto& b : q_fp8) b = rand_fp8(rng);
        std::vector<float> w_sc((size_t)M * n_idx_heads);
        for (auto& w : w_sc) w = uw(rng);
        const auto q_bf16 = rand_vec(rng, (size_t)M * q_stride, 1.0f, false);

        // ---- reference, one session at a time ----
        std::vector<float> ref_scores((size_t)M * score_stride, 0.0f);
        std::vector<int32_t> ref_topk((size_t)M * topk);
        std::vector<uint16_t> ref_out((size_t)M * H * 256);
        for (int m = 0; m < M; ++m) {
            const int s = rows[(size_t)m];
            const int pos = row_pos[(size_t)m];
            const int seq = pos + 1;
            const bool sparse = tc.has_indexer && seq > topk;
            const size_t kv_off = (size_t)s * slot_seq;
            Mem d_kv1(cl.buf((size_t)slot_seq * 528, kv_pool.data() + kv_off * 528));
            Mem d_ik1(cl.buf((size_t)slot_seq * 128, ik_pool.data() + kv_off * 128));
            Mem d_isc1(cl.buf((size_t)slot_seq * 4, isc_pool.data() + kv_off));
            Mem d_q1(cl.buf((size_t)n_idx_heads * 128, q_fp8.data() + (size_t)m * n_idx_heads * 128));
            Mem d_w1(cl.buf((size_t)n_idx_heads * 4, w_sc.data() + (size_t)m * n_idx_heads));
            Mem d_sc1(cl.buf((size_t)seq * 4));
            Mem d_tk1(cl.buf((size_t)topk * 4));
            std::vector<int32_t> tk_fill((size_t)topk, -7);
            cl.write(d_tk1.m, tk_fill.data(), tk_fill.size() * 4);
            if (sparse) {
                k_score1.args(d_q1, d_w1, d_ik1, d_isc1, d_sc1, pos, seq, n_idx_heads, d_null_pos);
                cl.run(k_score1.k, (size_t)(seq + 127) / 128, 1, 128);
                if (seq >= kRadixSeq) {
                    for (int pass = 0; pass < 3; ++pass) {
                        k_hist.args(d_sc1, d_meta, d_hist, pos, seq, pass, d_null_pos);
                        cl.run(k_hist.k, 32, 1, 256);
                        k_pick.args(d_hist, d_meta, topk, pass);
                        cl.run(k_pick.k, 1, 1, 256);
                    }
                    k_wgc.args(d_sc1, d_meta, d_wgc, pos, seq, d_null_pos);
                    cl.run(k_wgc.k, 32, 1, 256);
                    k_wgs.args(d_sc1, d_meta, d_wgc, d_tk1, pos, seq, topk, d_null_pos);
                    cl.run(k_wgs.k, 32, 1, 256);
                    ++radix_rows;
                } else {
                    k_topk1.args(d_sc1, d_tk1, pos, seq, topk, d_null_pos);
                    cl.run(k_topk1.k, 1, 1, 256);
                }
                cl.read(d_sc1.m, ref_scores.data() + (size_t)m * score_stride, (size_t)seq * 4);
                cl.read(d_tk1.m, ref_topk.data() + (size_t)m * topk, (size_t)topk * 4);
                ++sparse_rows;
            }
            const int n_splits = std::max(1, ((sparse ? topk : seq) + 31) / 32);
            Mem d_qr(cl.buf((size_t)q_stride * 2, q_bf16.data() + (size_t)m * q_stride));
            Mem d_pm(cl.buf((size_t)H * n_splits * 4)), d_ps(cl.buf((size_t)H * n_splits * 4)),
                d_po(cl.buf((size_t)H * n_splits * 256 * 4)), d_o1(cl.buf((size_t)H * 256 * 2));
            k_attn1.args(d_qr, d_kv1, d_tk1, d_pm, d_ps, d_po, pos, H, q_stride, topk, sparse ? 1 : 0, attn_scale,
                         n_splits, d_null_pos);
            {  // 3-D grid: (heads / 4, rows, n_splits)
                const size_t g[3] = {(size_t)((H + 3) / 4) * 64, 1, (size_t)n_splits};
                const size_t l[3] = {64, 1, 1};
                CL_OK(clEnqueueNDRangeKernel(cl.q, k_attn1.k, 3, nullptr, g, l, 0, nullptr, nullptr));
                CL_OK(clFinish(cl.q));
            }
            k_red.args(d_pm, d_ps, d_po, d_o1, H, n_splits);
            cl.run(k_red.k, (size_t)H, 1, 64);
            cl.read(d_o1.m, ref_out.data() + (size_t)m * H * 256, (size_t)H * 256 * 2);
        }

        // ---- candidate, all rows at once (plus an optional padding row); scratch pre-poisoned with NaN / -1 ----
        const Cand cd = make_cand(rng, rows, tc.pad);
        const int MC = cd.size();
        std::vector<int32_t> pos_c((size_t)MC);
        for (int i = 0; i < MC; ++i) {
            // A padding row's position stays inside the batch's score stride (the engine sizes it from real rows).
            pos_c[(size_t)i] = cd.src[(size_t)i] >= 0 ? row_pos[(size_t)cd.src[(size_t)i]]
                                                      : 1 + (int)(rng() % (uint32_t)std::max(1, max_seq - 1));
        }
        const auto q_fp8_c = gather_rows(q_fp8, (size_t)n_idx_heads * 128, cd);
        const auto w_sc_c = gather_rows(w_sc, (size_t)n_idx_heads, cd);
        const auto q_bf16_c = gather_rows(q_bf16, (size_t)q_stride, cd);
        auto poisoned = [&](size_t bytes) {
            std::vector<uint8_t> junk(bytes, 0xFF);  // NaN floats, -1 ints
            return cl.buf(bytes, junk.data());
        };
        Mem d_rs(cl.buf((size_t)MC * 4, cd.slot.data())), d_rp(cl.buf((size_t)MC * 4, pos_c.data()));
        Mem d_q(cl.buf(q_fp8_c.size(), q_fp8_c.data())), d_w(cl.buf(w_sc_c.size() * 4, w_sc_c.data()));
        Mem d_sc(poisoned((size_t)MC * score_stride * 4)), d_tk(poisoned((size_t)MC * topk * 4));
        if (tc.has_indexer && max_seq > topk) {
            k_score_n.args(d_q, d_w, TabArg{ik_slots.tab}, TabArg{isc_slots.tab}, d_sc, d_rs, d_rp, score_stride, n_idx_heads);
            cl.run(k_score_n.k, (size_t)(max_seq + 127) / 128, (size_t)MC, 128);
            k_topk_n.args(d_sc, d_tk, d_rs, d_rp, score_stride, topk);
            cl.run(k_topk_n.k, (size_t)MC, 1, 256);
        }
        Mem d_qb(cl.buf(q_bf16_c.size() * 2, q_bf16_c.data()));
        Mem d_pm(poisoned((size_t)MC * H * max_splits * 4)), d_ps(poisoned((size_t)MC * H * max_splits * 4)),
            d_po(poisoned((size_t)MC * H * max_splits * 256 * 4)), d_o(poisoned((size_t)MC * H * 256 * 2));
        k_attn_n.args(d_qb, TabArg{kv_slots.tab}, d_tk, d_pm, d_ps, d_po, d_rs, d_rp, H, q_stride, topk,
                      tc.has_indexer ? 1 : 0, attn_scale, max_splits);
        cl.run3(k_attn_n.k, (size_t)(H + 3) / 4, (size_t)MC, (size_t)max_splits, 64);
        k_red.args(d_pm, d_ps, d_po, d_o, H, max_splits);
        cl.run(k_red.k, (size_t)H, (size_t)MC, 64);

        std::vector<float> got_sc((size_t)MC * score_stride);
        std::vector<int32_t> got_tk((size_t)MC * topk);
        std::vector<uint16_t> got_out((size_t)MC * H * 256);
        cl.read(d_sc.m, got_sc.data(), got_sc.size() * 4);
        cl.read(d_tk.m, got_tk.data(), got_tk.size() * 4);
        cl.read(d_o.m, got_out.data(), got_out.size() * 2);
        for (int i = 0; i < MC; ++i) {
            const int m = cd.src[(size_t)i];
            if (m < 0) continue;
            const int seq = row_pos[(size_t)m] + 1;
            if (tc.has_indexer && seq > topk) {
                expect_same("dsa idx scores", ref_scores.data() + (size_t)m * score_stride,
                            got_sc.data() + (size_t)i * score_stride, (size_t)seq * 4, step);
                expect_same("dsa top-k", ref_topk.data() + (size_t)m * topk, got_tk.data() + (size_t)i * topk,
                            (size_t)topk * 4, step);
            }
            expect_same("dsa attn out", ref_out.data() + (size_t)m * H * 256, got_out.data() + (size_t)i * H * 256,
                        (size_t)H * 256 * 2, step);
        }
        checked += M;
    }
    std::printf("  dsa attn slots=%d slot_seq=%d topk=%d idx_heads=%d H=%d indexer=%d ties=%d pad=%d: %d rows (%d sparse, %d radix)\n",
                num_slots, slot_seq, topk, n_idx_heads, H, tc.has_indexer ? 1 : 0, tc.ties ? 1 : 0, tc.pad ? 1 : 0,
                checked, sparse_rows, radix_rows);
}


// In-test negative controls: each perturbed kernel must make its parity test fail. Without this a future change
// could leave the comparisons green without exercising anything.
void run_negative_controls(Cl& cl, const std::string& src) {
    struct Ctl {
        const char* name;
        std::vector<std::array<const char*, 3>> edits;  // kernel, old, new
        std::function<void()> run;
    };
    AttnCase small;
    small.num_slots = 4; small.slot_seq = 120; small.topk = 32; small.steps = 4; small.seed = 77u;
    small.edge_pos = {30, 31, 32, 33};
    const std::vector<Ctl> ctls = {
        {"recurrence decay x(1+1e-7)", {{"nc_gdp_recur_h3_slots_bf16", "float dec = exp(g);", "float dec = exp(g) * 1.0000001f;"}},
         [&] { test_gdp(cl, 2, 5, 4, 91u, true); }},
        {"recurrence reads the next ring entry", {{"nc_gdp_recur_h3_slots_bf16", "((long)row_ring[t] * n_heads + h)",
                                                   "((long)((row_ring[t] + 1) % 3) * n_heads + h)"}},
         [&] { test_gdp(cl, 2, 5, 4, 93u, true); }},
        {"kv store writes the neighbouring slot", {{"nc_dsa_kv_store_fp8_slots", "(global uchar*)kv_tab[max(slot, 0)]",
                                                    "(global uchar*)kv_tab[(max(slot, 0) + 1) % 6]"}},
         [&] { test_dsa_store(cl, 6, 12, 5, 94u); }},
        {"kv store K/V halves swapped", {{"nc_dsa_kv_store_fp8_slots", "const int is_v = grp >> 1;", "const int is_v = 1 - (grp >> 1);"}},
         [&] { test_dsa_store(cl, 6, 12, 5, 92u); }},
        // (">=" would be no control: a row with seq == topk is identical dense or "sparse" over top-k = all positions.)
        {"attention sparse threshold off by one", {{"nc_dsa_mqa_attn_fp8_splitk_slots", "(row_pos[m] + 1 > topk)", "(row_pos[m] + 1 > topk + 1)"}},
         [&] { test_dsa_attn(cl, small); }},
        {"top-k span one short", {{"nc_dsa_topk_sorted_slots", "const int lim = row_pos[m] + 1;", "const int lim = row_pos[m];"}},
         [&] { test_dsa_attn(cl, small); }},
        {"indexer score x(1+1e-7)", {{"nc_dsa_idx_score_fp8_slots", "s_dst[s] = total * (k_scale[s] * 65536.0f);",
                                        "s_dst[s] = total * (k_scale[s] * 65536.0f) * 1.0000001f;"}},
         [&] { test_dsa_attn(cl, small); }},
    };
    for (const auto& c : ctls) {
        std::string mutated = src;
        for (const auto& e : c.edits) mutated = mutate_kernel(mutated, e[0], e[1], e[2]);
        cl.build(mutated);
        const int base = g_fail;
        g_quiet = true;
        std::printf("  negative control '%s':\n", c.name);
        c.run();
        g_quiet = false;
        const int caught = g_fail - base;
        g_fail = base;
        if (caught > 0) {
            std::printf("    -> caught (%d mismatching comparisons)\n", caught);
        } else {
            std::printf("  [FAIL] negative control '%s' was NOT detected\n", c.name);
            ++g_fail;
        }
    }
    cl.build(src);
}
} // namespace

int main(int argc, char** argv) {
    const std::string cl_path = nemochonk_cl_path(argc, argv, __FILE__);
    if (!restrict_to_cpu_icd()) {
        return skip_or_fail("no Intel CPU OpenCL runtime (libintelocl) registered");
    }
    try {
        Cl cl;
        const std::string src = read_file(cl_path);
        if (!cl.init(src)) {
            return skip_or_fail("no OpenCL CPU device");
        }
        char name[256] = {};
        clGetDeviceInfo(cl.dev, CL_DEVICE_NAME, sizeof(name), name, nullptr);
        std::printf("[nemochonk *_slots / OpenCL %s] %s\n", ocl_test_on_gpu() ? "GPU" : "CPU", name);
        // XE_OCL_TEST_STRESS=N (GPU window): repeat the real-size sparse DSA case N times, to catch an
        // intermittent difference (a race) that one pass may miss.
        if (const char* st = std::getenv("XE_OCL_TEST_STRESS"); st != nullptr && std::atoi(st) > 0) {
            g_quiet = true;
            for (int it = 0; it < std::atoi(st); ++it) {
                AttnCase c; c.num_slots = 4; c.slot_seq = 2400; c.topk = 2048; c.H = 8; c.steps = 8;
                c.seed = 1000u + (uint32_t)it; c.min_pos = 2040;
                test_dsa_attn(cl, c);
            }
            std::printf("stress: %s iterations, %d mismatching comparisons\n", st, g_fail);
            return g_fail ? 1 : 0;
        }
        test_conv_matches_scalar(cl);
        test_gdp(cl, 2, 5, 6, 11u, true);
        test_gdp(cl, 2, 16, 5, 12u, false, /*pad=*/true);
        test_gdp(cl, 3, 1, 3, 13u, true);      // one slot: degenerates to the serial kernel
        test_gdp(cl, 12, 9, 5, 14u, true, true); // real TP=2 Nano head count (Hv = 12)
        test_dsa_store(cl, 6, 12, 10, 21u);
        test_dsa_store(cl, 16, 8, 8, 22u, /*pad=*/true);
        {   // Nano indexer heads (4), TP=2 local DSA heads (8), small top-k, padding row
            AttnCase c; c.num_slots = 6; c.slot_seq = 200; c.topk = 64; c.H = 8; c.steps = 6; c.seed = 31u; c.pad = true;
            c.edge_pos = {62, 63, 64, 65};
            test_dsa_attn(cl, c);
        }
        {   // generic indexer path (3 heads), odd local head count, 16 slots
            AttnCase c; c.num_slots = 16; c.slot_seq = 160; c.topk = 48; c.n_idx_heads = 3; c.H = 4; c.steps = 5; c.seed = 32u;
            test_dsa_attn(cl, c);
        }
        {   // real top-k 2048 in the sorted-top-k regime (serial < 24576): dense, boundary and sparse rows mixed
            AttnCase c; c.num_slots = 5; c.slot_seq = 9000; c.topk = 2048; c.steps = 5; c.seed = 34u;
            c.edge_pos = {2046, 2047, 2048, 2049};
            test_dsa_attn(cl, c);
        }
        {   // long context: serial uses the multi-WG radix top-k, the batch the sorted one
            AttnCase c; c.num_slots = 3; c.slot_seq = 30000; c.topk = 2048; c.steps = 2; c.seed = 33u; c.min_pos = 24600;
            test_dsa_attn(cl, c);
        }
        {   // massive score ties at the radix boundary: radix and sorted top-k must pick the same positions
            AttnCase c; c.num_slots = 3; c.slot_seq = 26000; c.topk = 2048; c.steps = 2; c.seed = 35u; c.min_pos = 24700;
            c.ties = true;
            test_dsa_attn(cl, c);
        }
        {   // DSA block without indexer: dense attention past top-k (the kernel supports it; the engine caps the context)
            AttnCase c; c.num_slots = 4; c.slot_seq = 600; c.topk = 64; c.steps = 4; c.seed = 36u; c.has_indexer = false;
            test_dsa_attn(cl, c);
        }
        run_negative_controls(cl, src);
    } catch (const std::exception& e) {
        std::printf("[FAIL] %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("[FAIL] %d mismatching comparisons\n", g_fail);
        return 1;
    }
    std::printf("[PASS] NemoChonk *_slots kernels are byte-identical to the single-sequence kernels\n");
    return 0;
}
