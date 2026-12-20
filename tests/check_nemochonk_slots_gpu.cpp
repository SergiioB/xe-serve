// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Manual GPU check of shared NemoChonk decode steps: the same fixed tokens run once alone and once together with three
// other sequences; the top logits of every position must agree up to rounding. Also prints alone against alone, and
// alone against a wrong neighbour sequence, as scale.
// Usage: check_nemochonk_slots_gpu <model_dir> <kernel_dir> <hot_profile> [steps] [reference_file]
// The first run writes the reference file, later runs (for example with other kernels) are compared with it.

#include "nemochonk_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace xe2;
using Rows = std::vector<NemoChonkTopKRow>;

static std::vector<int32_t> text(int seed, int n) {
    std::vector<int32_t> t((size_t)n);
    uint32_t x = 12345u + 777u * (uint32_t)seed;
    for (auto& v : t) {
        x = x * 1664525u + 1013904223u;
        v = (int32_t)(1000 + (x >> 8) % 20000);
    }
    return t;
}

// Largest and mean difference over the ids both rows hold, and whether the first id is the same.
static void compare(const char* name, const Rows& a, const Rows& b) {
    double mx = 0, sum = 0;
    int n = 0, top = 0, exact = 0;
    for (size_t r = 0; r < a.size(); ++r) {
        top += a[r].idx[0] == b[r].idx[0];
        bool same = true;
        for (int i = 0; i < std::min(a[r].count, 10); ++i) {
            for (int j = 0; j < b[r].count; ++j) {
                if (a[r].idx[i] != b[r].idx[j]) continue;
                const double d = std::fabs((double)a[r].val[i] - b[r].val[j]);
                mx = std::max(mx, d);
                sum += d;
                same = same && d == 0.0;
                ++n;
            }
        }
        exact += same && a[r].idx[0] == b[r].idx[0];
    }
    std::printf("%-44s same first id %3d/%zu  bit-equal rows %3d  mean diff %.4f  max %.3f\n", name, top, a.size(), exact,
                n ? sum / n : -1.0, mx);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const int steps = argc > 4 ? std::atoi(argv[4]) : 48;
    NemoChonkPipelineOptions po;
    po.model.kernel_dir = argv[2];
    po.model.moe_hot_profile = argv[3];
    po.model.max_seq_len = 32768;
    po.model.slots = 4;
    po.model.rollback = true;
    NemoChonkPipeline pipe(argv[1], po);
    const int lens[4] = {40, 700, 2600, 9000};  // dense and sparse attention
    std::vector<std::vector<int32_t>> prompt, forced;
    for (int s = 0; s < 4; ++s) {
        prompt.push_back(text(s, lens[s]));
        forced.push_back(text(100 + s, steps));
    }
    auto fill = [&] {
        for (int s = 0; s < 4; ++s) {
            pipe.activate_slot(s);
            if (!std::getenv("CHECK_NO_RESET")) pipe.reset();
            (void)pipe.prefill_from(prompt[(size_t)s], 0, 2048, nullptr, true);
        }
    };
    Rows alone[4], alone2[4], shared[4], verify[4], one;
    Rows mtp_alone[4], mtp_shared[4], mtp_same[4], pair[4], pair_same[4];
    auto hist_at = [&](int s, int i) {  // tokens up to the pending one
        std::vector<int32_t> h = prompt[(size_t)s];
        h.insert(h.end(), forced[(size_t)s].begin(), forced[(size_t)s].begin() + i + 1);
        return h;
    };
    for (int pass = 0; pass < 2; ++pass) {
        fill();
        for (int s = 0; s < 4; ++s) {
            pipe.activate_slot(s);
            for (int i = 0; i < steps; ++i) {
                if (pass) {
                    std::vector<int32_t> d;
                    std::vector<std::vector<int>> qi;
                    std::vector<std::vector<float>> qp;
                    auto take = [&](const NemoChonkTopKRow& row, std::vector<int>&, std::vector<float>&) {
                        mtp_alone[s].push_back(row);
                        return row.idx[0];
                    };
                    (void)pipe.mtp_propose_sampled_topk(hist_at(s, i), lens[s] + i, 1, take, d, qi, qp);
                }
                pipe.forward_topk({forced[(size_t)s][(size_t)i]}, lens[s] + i, false, one);
                (pass ? alone2 : alone)[s].push_back(one[0]);
            }
        }
    }
    fill();  // existing MTP verify path: three tokens of one sequence per step
    for (int s = 0; s < 4; ++s) {
        pipe.activate_slot(s);
        for (int i = 0; i + 3 <= steps; i += 3) {
            const auto& f = forced[(size_t)s];
            std::vector<int32_t> hist = prompt[(size_t)s], draft;  // as in a real round: the draft comes first
            hist.insert(hist.end(), f.begin(), f.begin() + i + 1);
            (void)pipe.mtp_propose(hist, lens[s] + i, 2, draft);
            pipe.forward_topk({f[(size_t)i], f[(size_t)i + 1], f[(size_t)i + 2]}, lens[s] + i, true, one);
            for (auto& r : one) verify[s].push_back(r);
        }
    }
    fill();
    for (int i = 0; i < steps; ++i) {
        std::vector<NemoChonkSlotRow> rows;
        for (int k = 0; k < 4; ++k) {
            const int s = (k + i) % 4;  // changing row order
            rows.push_back({s, forced[(size_t)s][(size_t)i], lens[s] + i});
        }
        pipe.forward_slots_topk(rows, one);
        for (int k = 0; k < 4; ++k) shared[(k + i) % 4].push_back(one[(size_t)k]);
    }
    fill();  // rounds of two sequences with one draft each; every third draft is wrong and taken back
    for (int first = 0; first < 2; ++first) {
        const int who[2] = {first, first + 2};
        int at[2] = {0, 0};
        for (int round = 0; at[0] + 2 <= steps && at[1] + 2 <= steps; ++round) {
            std::vector<int32_t> h[2] = {hist_at(who[0], at[0]), hist_at(who[1], at[1])};
            std::vector<NemoChonkSlotDraft> ask;
            for (int k = 0; k < 2; ++k) ask.push_back({who[k], &h[k], lens[who[k]] + at[k]});
            std::vector<bool> ok;
            pipe.mtp_propose_slots(ask, one, ok);
            for (int k = 0; k < 2; ++k) {
                if (!ok[(size_t)k]) { std::printf("no draft for sequence %d at %d\n", who[k], at[k]); return 1; }
                mtp_shared[who[k]].push_back(one[(size_t)k]);
                mtp_same[who[k]].push_back(mtp_alone[who[k]][(size_t)at[k]]);
            }
            std::vector<NemoChonkSlotRow> rows;
            bool wrong[2];
            for (int k = 0; k < 2; ++k) {
                const auto& f = forced[(size_t)who[k]];
                wrong[k] = (round + k) % 3 == 2;
                rows.push_back({who[k], f[(size_t)at[k]], lens[who[k]] + at[k]});
                rows.push_back({who[k], wrong[k] ? 777 : f[(size_t)at[k] + 1], lens[who[k]] + at[k] + 1});
            }
            pipe.forward_slots_topk(rows, one);
            for (int k = 0; k < 2; ++k) {
                for (int d = 0; d < (wrong[k] ? 1 : 2); ++d) {
                    pair[who[k]].push_back(one[(size_t)(2 * k + d)]);
                    pair_same[who[k]].push_back(alone[who[k]][(size_t)(at[k] + d)]);
                }
                at[k] += wrong[k] ? 1 : 2;
                if (wrong[k]) pipe.rollback_slot(who[k], lens[who[k]] + at[k]);
            }
        }
    }
    for (int s = 0; s < 4; ++s) {
        std::printf("sequence %d, prompt %d\n", s, lens[s]);
        compare("  alone / shared rounds with drafts", pair_same[s], pair[s]);
        compare("  MTP draft alone / shared", mtp_same[s], mtp_shared[s]);
        compare("  alone / alone again", alone[s], alone2[s]);
        alone2[s].resize(verify[s].size());
        std::copy(alone[s].begin(), alone[s].begin() + (long)verify[s].size(), alone2[s].begin());
        compare("  alone / three tokens per step (MTP verify)", alone2[s], verify[s]);
        compare("  alone / shared step", alone[s], shared[s]);
        compare("  alone / neighbour (must differ)", alone[s], shared[(s + 1) % 4]);
    }
    if (argc > 5) {
        Rows all, ref;
        for (auto& a : alone) all.insert(all.end(), a.begin(), a.end());
        if (FILE* f = std::fopen(argv[5], "rb")) {
            ref.resize(all.size());
            if (std::fread(ref.data(), sizeof(NemoChonkTopKRow), ref.size(), f) != ref.size()) return 1;
            std::fclose(f);
            for (int s = 0; s < 4; ++s) {
                const auto at = (long)(s * steps);
                std::printf("sequence %d, prompt %d\n", s, lens[s]);
                compare("  reference / this run", Rows(ref.begin() + at, ref.begin() + at + steps), alone[s]);
            }
        } else if (FILE* w = std::fopen(argv[5], "wb")) {
            std::fwrite(all.data(), sizeof(NemoChonkTopKRow), all.size(), w);
            std::fclose(w);
        }
    }
    return 0;
}
