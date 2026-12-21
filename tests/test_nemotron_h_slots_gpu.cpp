// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU test: NemotronH multi-slot decode (serve --max-concurrent) against serial decode, on the real checkpoint.
//
// Reference: every sequence alone on slot 0 through the serial API (prefill chunks, then forward_batch M = 1): the
// prefill token and recurrent state, and per decode step the greedy token, the FP32 logits, the GPU top-20 and the
// recurrent state. Then, on an engine with kMaxSlots slots, every sequence is prefilled on its own slot
// (prefill_slot) and T batched decode_slots steps follow with changing slot subsets. At every step each row must give
// its serial token, the serial logits and top-20 bit for bit, and its slot's recurrent state must be the serial state;
// a slot that sits a step out continues as if it had decoded alone (its state moves only on its own rows). Run with
// the one-row recorded step on and off. Sampled decode: the dense scheduler samples each row from the GPU top-64 of
// decode_slots; two same-seed samplers fed the serial top-20 and the batched top-64 (top_k 20, top_p 0.95, T 1.0)
// must emit the same tokens. Prompt lengths cover a one-token prompt, a chunk tail of one row (4097 = kMaxChunk + 1),
// several chunks, and positions of every attention split bucket below max_seq; the 124-token prompt crosses 128 while
// decoding. Fail-closed API checks at the end.
//
//   cmake --build build --target test_nemotron_h_slots_gpu
//   flock /tmp/xe-gpu0.lock build/test_nemotron_h_slots_gpu <kernel_dir> <model_dir> [device_idx=0]
#include "../src/l0_runtime.hpp"
#include "../src/nemotron_h_model.hpp"
#include "../src/sampler.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (cond) { ++g_pass; }                                                                              \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

template <class F>
static bool throws(F&& f) {
    try { f(); } catch (...) { return true; }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <kernel_dir> <model_dir> [device_idx=0]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1], mdir = argv[2];
    const int dev = argc > 3 ? std::atoi(argv[3]) : 0;
    constexpr int S = NemotronHEngine::kMaxSlots, T = 24, K = 20, MAX_SEQ = 33000;
    // The slot limit fails closed in the constructor, before any weight loads.
    {
        L0Runtime l0(dev);
        CHECK(throws([&] { NemotronHEngine bad(l0, kdir, mdir, 4096, S + 1); }), "num_slots above kMaxSlots refused");
        CHECK(throws([&] { NemotronHEngine bad(l0, kdir, mdir, 4096, 0); }), "num_slots 0 refused");
    }
    L0Runtime l0(dev);
    NemotronHEngine e(l0, kdir, mdir, MAX_SEQ, S);
    CHECK(e.num_slots_ == S, "engine built with %d slots", e.num_slots_);
    const int V = e.cfg_.vocab_size;
    std::mt19937 rng(20261220);
    const int lens[S] = {1, 40, 124, 900, 2044, 4097, 8200, 32900};
    std::vector<std::vector<int>> prompts((size_t)S);
    for (int s = 0; s < S; ++s) {
        prompts[(size_t)s].resize((size_t)lens[s]);
        for (int& t : prompts[(size_t)s]) t = 1000 + (int)(rng() % 60000u);
    }
    struct Ref {
        int first = 0;
        std::vector<uint8_t> state0;  // after the prefill
        std::vector<int> toks;        // greedy token of each decode step
        std::vector<std::vector<float>> logits;
        std::vector<std::array<float, K>> tk_v;
        std::vector<std::array<int, K>> tk_i;
        std::vector<std::vector<uint8_t>> state;  // after each decode step
        std::vector<std::array<GpuTop64Mass, 2>> t64;  // GPU top-64 + mass at T = 1.0 and 0.6
    };
    std::vector<Ref> ref((size_t)S);

    const float temps[2] = {1.0f, 0.6f};  // row i of a batched step uses temps[i % 2]
    // Reference: each sequence alone on slot 0, serial API.
    for (int s = 0; s < S; ++s) {
        const auto& p = prompts[(size_t)s];
        std::vector<int> pos(p.size()), out(p.size());
        for (size_t i = 0; i < p.size(); ++i) pos[i] = (int)i;
        e.forward_batch(p.data(), pos.data(), (int)p.size(), out.data(), true);
        Ref& r = ref[(size_t)s];
        r.first = out.back();
        r.state0 = e.read_recurrent_state();
        int tok = r.first;
        for (int t = 0; t < T; ++t) {
            int p1 = lens[s] + t, next = -1;
            e.forward_batch(&tok, &p1, 1, &next, true);
            r.toks.push_back(next);
            r.logits.emplace_back((size_t)V);
            r.tk_v.emplace_back();
            r.tk_i.emplace_back();
            e.read_all_logits(r.logits.back().data(), 1);
            e.read_topk_logits(1, K, r.tk_v.back().data(), r.tk_i.back().data());
            r.t64.emplace_back();
            for (int q = 0; q < 2; ++q) e.read_top64_and_mass(temps[q], r.t64.back()[(size_t)q]);
            r.state.push_back(e.read_recurrent_state());
            tok = next;
        }
    }
    // The comparison can fail: consecutive states and different sequences differ.
    CHECK(ref[3].state[0] != ref[3].state[1], "consecutive serial states are equal (the comparison would be blind)");
    CHECK(ref[3].toks != ref[4].toks, "two sequences decoded alike (the comparison would be blind)");
    CHECK(ref[2].state[0] != ref[2].state[T - 1], "first and last serial state are equal");

    // Prefill every sequence on its own slot; returns per-slot positions and first tokens.
    auto prefill_slots = [&](std::vector<int>& pos, std::vector<int>& tok, const char* tag) {
        pos.assign((size_t)S, 0);
        tok.assign((size_t)S, 0);
        for (int s = 0; s < S; ++s) {
            const auto& p = prompts[(size_t)s];
            std::vector<int> positions(p.size()), out(p.size());
            for (size_t i = 0; i < p.size(); ++i) positions[i] = (int)i;
            e.prefill_slot(s, p.data(), positions.data(), (int)p.size(), out.data(), true, nullptr);
            const Ref& r = ref[(size_t)s];
            CHECK(out.back() == r.first, "%s: slot %d prefill token %d differs from serial %d", tag, s, out.back(), r.first);
            CHECK(e.slot_pos(s) == lens[s], "%s: slot %d is at position %d after its prefill", tag, s, e.slot_pos(s));
            CHECK(e.read_recurrent_state(s) == r.state0, "%s: slot %d recurrent state after the prefill differs", tag, s);
            pos[(size_t)s] = lens[s];
            tok[(size_t)s] = r.first;
        }
    };

    // Batched decode: T decode_slots steps over changing slot subsets, every row against its serial reference.
    const char* tag = "";
    auto run_batched = [&]() {
        std::vector<int> pos, tok, done((size_t)S, 0);
        prefill_slots(pos, tok, tag);
        for (int t = 0; t < T; ++t) {
            const int n = 1 + (t * 5) % S;  // 1..S rows
            int slots[S], toks[S], poss[S], out[S];
            for (int i = 0; i < n; ++i) {
                slots[i] = (t * 3 + i) % S;
                toks[i] = tok[(size_t)slots[i]];
                poss[i] = pos[(size_t)slots[i]];
            }
            std::vector<float> lg((size_t)n * (size_t)V);
            e.decode_slots(n, slots, toks, poss, out, lg.data());
            std::array<float, S * K> tv;
            std::array<int, S * K> ti;
            e.read_topk_logits(n, K, tv.data(), ti.data());
            std::array<GpuTop64Mass, S> t64;
            std::array<float, S> trow;
            for (int i = 0; i < n; ++i) trow[(size_t)i] = temps[i % 2];
            e.read_top64_and_mass_rows(n, trow.data(), t64.data());
            bool rows_ok = true, logits_ok = true, topk_ok = true, state_ok = true, mass_ok = true;
            for (int i = 0; i < n; ++i) {
                const int s = slots[i], k = done[(size_t)s]++;
                const Ref& r = ref[(size_t)s];
                rows_ok = rows_ok && out[i] == r.toks[(size_t)k];
                logits_ok = logits_ok && std::memcmp(lg.data() + (size_t)i * V, r.logits[(size_t)k].data(), (size_t)V * 4) == 0;
                topk_ok = topk_ok && std::memcmp(tv.data() + (size_t)i * K, r.tk_v[(size_t)k].data(), (size_t)K * 4) == 0 &&
                          std::memcmp(ti.data() + (size_t)i * K, r.tk_i[(size_t)k].data(), (size_t)K * 4) == 0;
                // The dense scheduler's nucleus input: the serial step's top-64 + mass at this row's temperature.
                const GpuTop64Mass& g = t64[(size_t)i];
                const GpuTop64Mass& gr = r.t64[(size_t)k][(size_t)(i % 2)];
                mass_ok = mass_ok && std::memcmp(g.val, gr.val, sizeof g.val) == 0 && std::memcmp(g.idx, gr.idx, sizeof g.idx) == 0 &&
                          std::memcmp(&g.mass, &gr.mass, 4) == 0 && g.row_has_nan == gr.row_has_nan;
                state_ok = state_ok && e.read_recurrent_state(s) == r.state[(size_t)k];
                state_ok = state_ok && e.slot_pos(s) == pos[(size_t)s] + 1;
                tok[(size_t)s] = out[i];
                pos[(size_t)s] += 1;
            }
            CHECK(rows_ok, "%s: step %d: a row's greedy token differs from serial decode", tag, t);
            CHECK(logits_ok, "%s: step %d: a row's FP32 logits differ from the serial step", tag, t);
            CHECK(topk_ok, "%s: step %d: a row's GPU top-%d differs from the serial step", tag, t, K);
            CHECK(state_ok, "%s: step %d: a slot's recurrent state or position differs from serial decode", tag, t);
            CHECK(mass_ok, "%s: step %d: a row's GPU top-64 + softmax mass differs from the serial step", tag, t);
        }
    };
    tag = "recorded one-row step";
    run_batched();
    tag = "immediate one-row step";
    e.use_graph_replay_ = false;
    run_batched();

    // Sampled decode (the model card: T 1.0, top_p 0.95, no top_k). Serial decode draws from the GPU top-64 + mass
    // of its row and falls back to the full row when that draw is not proven equal to the full-row draw; the dense
    // scheduler does the same on read_top64_and_mass_rows / read_last_logits_row of the batched step. Same seed and
    // settings: the same tokens, one draw per emitted token.
    {
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 0;
        sp.seed = 7;
        std::vector<int> pos, tok, done((size_t)S, 0);
        prefill_slots(pos, tok, "sampled");
        std::vector<Sampler> serial_s, batched_s;
        for (int s = 0; s < S; ++s) {
            serial_s.emplace_back(sp, prompts[(size_t)s]);
            batched_s.emplace_back(sp, prompts[(size_t)s]);
        }
        int differing = 0, serial_fallbacks = 0, batched_fallbacks = 0;
        std::vector<float> row((size_t)V);
        for (int t = 0; t < T; ++t) {
            const int n = 1 + (t * 5) % S;
            int slots[S], toks[S], poss[S], out[S];
            for (int i = 0; i < n; ++i) {
                slots[i] = (t * 3 + i) % S;
                toks[i] = tok[(size_t)slots[i]];
                poss[i] = pos[(size_t)slots[i]];
            }
            e.decode_slots(n, slots, toks, poss, out, nullptr);
            std::array<float, S> trow;
            std::array<GpuTop64Mass, S> t64;
            trow.fill(1.0f);
            e.read_top64_and_mass_rows(n, trow.data(), t64.data());
            for (int i = 0; i < n; ++i) {
                const int s = slots[i], k = done[(size_t)s]++;
                const Ref& r = ref[(size_t)s];
                int a = 0, b = 0;
                if (!serial_s[(size_t)s].sample_nucleus_from_topk(r.t64[(size_t)k][0], V, sp, a)) {
                    a = serial_s[(size_t)s].sample_one(r.logits[(size_t)k].data(), V, sp);
                    ++serial_fallbacks;
                }
                if (!batched_s[(size_t)s].sample_nucleus_from_topk(t64[(size_t)i], V, sp, b)) {
                    e.read_last_logits_row(i, row.data());
                    b = batched_s[(size_t)s].sample_one(row.data(), V, sp);
                    ++batched_fallbacks;
                }
                if (a != b) ++differing;
                // The greedy token keeps the rows on the reference path; the sampled tokens are only compared.
                tok[(size_t)s] = out[i];
                pos[(size_t)s] += 1;
            }
        }
        std::printf("sampled nucleus draws: %d serial and %d batched full-row fallbacks\n", serial_fallbacks, batched_fallbacks);
        CHECK(serial_fallbacks == batched_fallbacks, "serial and batched nucleus draws fell back to the full row differently");
        CHECK(differing == 0, "%d sampled draws of the batched step differ from the serial draws", differing);
    }

    // Fail-closed API checks.
    {
        std::vector<int> p(16, 1234), positions(16), out(16);
        for (int i = 0; i < 16; ++i) positions[i] = i;
        for (int s = 0; s < S; ++s) e.prefill_slot(s, p.data(), positions.data(), 16, out.data(), true, nullptr);
        const std::vector<uint8_t> state16 = e.read_recurrent_state(0);
        int tok16 = out.back();
        int at16[S], at16b[S], o[S + 1];
        for (int s = 0; s < S; ++s) { at16[s] = 16; at16b[s] = tok16; }
        CHECK(throws([&] { e.decode_slots(S + 1, at16, at16b, at16, o, nullptr); }), "more rows than kMaxVerifyRows refused");
        int dup[2] = {1, 1}, two[2] = {2, 3}, pair_tok[2] = {tok16, tok16}, stale[2] = {15, 16};
        CHECK(throws([&] { e.decode_slots(2, dup, pair_tok, at16, o, nullptr); }), "a slot listed twice refused");
        CHECK(throws([&] { e.decode_slots(2, two, pair_tok, stale, o, nullptr); }), "a stale position refused");
        int bad_tok[2] = {V, 0};
        CHECK(throws([&] { e.decode_slots(2, two, bad_tok, at16, o, nullptr); }), "a token outside the vocabulary refused");
        int outside[1] = {S};
        CHECK(throws([&] { e.decode_slots(1, outside, at16b, at16, o, nullptr); }), "a slot id outside num_slots refused");
        CHECK(throws([&] { e.decode_slots(0, two, pair_tok, at16, o, nullptr); }), "zero rows refused");
        int fresh[2] = {tok16, tok16};
        e.decode_slots(2, two, fresh, at16, o, nullptr);  // slots 2 and 3 are now at 17
        CHECK(e.slot_pos(2) == 17 && e.slot_pos(3) == 17 && e.slot_pos(4) == 16, "only the decoded slots moved");
        CHECK(e.read_recurrent_state(2) != state16, "a decode step leaves the recurrent state unchanged (control)");
        CHECK(throws([&] { e.read_topk_logits(1, K, nullptr, nullptr); }), "top-k of another row count than the last step refused");
        std::array<float, 2 * K> tv2;
        std::array<int, 2 * K> ti2;
        e.read_topk_logits(2, K, tv2.data(), ti2.data());
        // A serial step on slot 0 puts the serial row back: read_topk_logits(1, K) reads it.
        int at16one[1] = {16}, o1[1] = {0};
        e.forward_batch(&tok16, at16one, 1, o1, true);
        std::array<float, K> tv;
        std::array<int, K> ti;
        e.read_topk_logits(1, K, tv.data(), ti.data());
        // A prefill must continue its slot; position 0 restarts the slot (state = the same prompt on slot 0).
        int moved[1] = {4};
        e.decode_slots(1, moved, &tok16, at16one, o1, nullptr);
        CHECK(e.slot_pos(4) == 17 && e.read_recurrent_state(4) == e.read_recurrent_state(2),
              "slot 4 decoded once: the state equals slot 2's after the same row");
        CHECK(throws([&] { e.prefill_slot(4, &tok16, at16one, 1, out.data(), true, nullptr); }),
              "a one-row prefill at a stale position refused");
        int late[2] = {16, 17};
        CHECK(throws([&] { e.prefill_slot(4, p.data(), late, 2, out.data(), true, nullptr); }), "a prefill at a stale position refused");
        CHECK(throws([&] { e.prefill_slot(S, p.data(), positions.data(), 16, out.data(), true, nullptr); }),
              "a prefill on a slot outside num_slots refused");
        e.prefill_slot(4, p.data(), positions.data(), 16, out.data(), true, nullptr);
        CHECK(e.slot_pos(4) == 16 && e.read_recurrent_state(4) == state16, "a prefill from position 0 restarts its slot");
        e.prefill_slot(4, &tok16, at16one, 1, out.data(), true, nullptr);  // one more row through the slot step
        CHECK(e.slot_pos(4) == 17 && e.read_recurrent_state(4) == e.read_recurrent_state(2) && out[0] == o[0],
              "a one-row prefill continuing a slot equals a decode step of that row");
        CHECK(throws([&] { e.read_recurrent_state(S); }), "a state read outside num_slots refused");
        // A single-slot engine keeps the serial API only.
        L0Runtime l0b(dev);
        NemotronHEngine one_slot(l0b, kdir, mdir, 4096, 1);
        CHECK(one_slot.num_slots_ == 1, "the default engine has one slot");
        one_slot.forward_batch(p.data(), positions.data(), 16, out.data(), true);
        int slot0[1] = {0}, pos16[1] = {16}, o16[1] = {0};
        CHECK(throws([&] { one_slot.decode_slots(1, slot0, &tok16, pos16, o16, nullptr); }),
              "decode_slots on a single-slot engine refused");
        one_slot.forward_batch(&tok16, pos16, 1, o16, true);
        one_slot.read_topk_logits(1, K, tv.data(), ti.data());
        CHECK(o16[0] == o[0], "single-slot engine: the serial step gives the batched engine's serial step token");
    }
    std::printf("test_nemotron_h_slots_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
