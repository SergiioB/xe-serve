// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/qwen4_ep.hpp"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace xe2;

static bool throws_runtime(void (*fn)()) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

static void test_sharding_exact_50_50(int E) {
    const int c0 = q4_ep_local_count(E, 0, 2);
    const int c1 = q4_ep_local_count(E, 1, 2);
    assert(c0 == E / 2);
    assert(c1 == E / 2);
    assert(c0 + c1 == E);

    std::vector<int> seen0(c0, 0), seen1(c1, 0);
    for (int e = 0; e < E; ++e) {
        const bool o0 = q4_ep_owns(e, 0, 2);
        const bool o1 = q4_ep_owns(e, 1, 2);
        assert(o0 != o1);  // strictly disjoint partition covering all E experts
        const int l0 = q4_ep_map_expert_id(e, 0, 2);
        const int l1 = q4_ep_map_expert_id(e, 1, 2);
        if (o0) {
            assert(l0 >= 0 && l0 < c0);
            assert(l1 == -1);
            ++seen0[(size_t)l0];
        } else {
            assert(l1 >= 0 && l1 < c1);
            assert(l0 == -1);
            ++seen1[(size_t)l1];
        }
    }
    for (int v : seen0) assert(v == 1);
    for (int v : seen1) assert(v == 1);

    // Out-of-range / sentinel expert IDs never map to any owned local expert.
    assert(!q4_ep_owns(-1, 0, 2));
    assert(!q4_ep_owns(-1, 1, 2));
    assert(q4_ep_map_expert_id(-1, 0, 2) == -1);
    assert(q4_ep_map_expert_id(-1, 1, 2) == -1);
}

static void test_row_exchange_and_p2p_parsing() {
    assert(q4_ep_use_row_exch(1, 8));
    assert(q4_ep_use_row_exch(16, 8));
    assert(q4_ep_use_row_exch(16, 16));
    assert(!q4_ep_use_row_exch(0, 8));
    assert(!q4_ep_use_row_exch(17, 8));
    assert(!q4_ep_use_row_exch(32, 8));
    assert(!q4_ep_use_row_exch(1, 0));
    assert(!q4_ep_use_row_exch(1, 17));

    assert(!q4_ep_no_p2p(nullptr, nullptr));
    assert(!q4_ep_no_p2p("", ""));
    assert(!q4_ep_no_p2p("0", "0"));
    assert(q4_ep_no_p2p("1", nullptr));
    assert(q4_ep_no_p2p(nullptr, "1"));
    assert(q4_ep_no_p2p("0", "1"));
    assert(q4_ep_no_p2p("1", "0"));
    assert(throws_runtime([]() { (void)q4_ep_no_p2p("true", nullptr); }));
    assert(throws_runtime([]() { (void)q4_ep_no_p2p(nullptr, "2"); }));
}

static void test_geometry_validation() {
    Q4MlpGeometry q4_35b{};
    q4_35b.num_experts = 256;
    q4_35b.expert_intermediate = 512;
    assert(q4_ep_geometry_errors(q4_35b, 2, 2048, 256).empty());
    assert(q4_ep_geometry_errors(q4_35b, 1, 2048, 256).empty());

    Q4MlpGeometry q38_180b{};
    q38_180b.num_experts = 512;
    q38_180b.expert_intermediate = 640;
    assert(q4_ep_geometry_errors(q38_180b, 2, 2560, 320).empty());

    // Fail-closed cases: ep=3, dense, odd expert count, bad hidden size, bad hc_lowrank.
    assert(!q4_ep_geometry_errors(q38_180b, 3, 2560, 320).empty());
    Q4MlpGeometry dense{};
    dense.num_experts = 0;
    dense.shared_intermediate = 17408;
    assert(!q4_ep_geometry_errors(dense, 2, 2048, 256).empty());
    Q4MlpGeometry odd{};
    odd.num_experts = 255;
    assert(!q4_ep_geometry_errors(odd, 2, 2048, 256).empty());
    assert(!q4_ep_geometry_errors(q38_180b, 2, 2500, 320).empty());
    assert(!q4_ep_geometry_errors(q38_180b, 2, 2560, 128).empty());
}

static void test_pp_mtp_eligibility() {
    // Only final PP stage (pp_back == true) hosts MTP when not --no-mtp (both PP and EP=2).
    assert(q4_pp_mtp_stage_ok(/*pp_back=*/true, /*ep_active=*/false, /*no_mtp=*/false));
    assert(!q4_pp_mtp_stage_ok(/*pp_back=*/false, /*ep_active=*/false, /*no_mtp=*/false));
    assert(q4_pp_mtp_stage_ok(/*pp_back=*/true, /*ep_active=*/true, /*no_mtp=*/false));
    assert(!q4_pp_mtp_stage_ok(/*pp_back=*/false, /*ep_active=*/true, /*no_mtp=*/false));
    assert(!q4_pp_mtp_stage_ok(/*pp_back=*/true, /*ep_active=*/false, /*no_mtp=*/true));
    assert(!q4_pp_mtp_stage_ok(/*pp_back=*/true, /*ep_active=*/true, /*no_mtp=*/true));

    // Stage 0 always needs host embed_tokens; final PP stage and EP=2 ranks need it iff MTP is active; middle stages never.
    assert(q4_pp_embed_load_needed(true, false, false, false, false, 0));
    assert(!q4_pp_embed_load_needed(true, false, false, false, false, 1));
    assert(!q4_pp_embed_load_needed(false, false, false, false, true, 0));
    assert(q4_pp_embed_load_needed(false, true, false, false, true, 0));
    assert(!q4_pp_embed_load_needed(false, true, false, false, false, 0));
    assert(!q4_pp_embed_load_needed(false, true, false, true, true, 0));
    assert(q4_pp_embed_load_needed(false, true, true, false, true, 0));
    assert(!q4_pp_embed_load_needed(false, true, true, true, true, 0));
}

static void test_slot_bytes() {
    const size_t b_35b = q4_ep_slot_bytes(1024, 2048, 8);
    assert(b_35b >= (size_t)1024 * 2048 * sizeof(float));
    assert(b_35b >= (size_t)kQ4EpRowExchMaxM * 8 * 2048 * sizeof(uint16_t));

    const size_t b_180b = q4_ep_slot_bytes(1024, 2560, 10);
    assert(b_180b >= (size_t)1024 * 2560 * sizeof(float));
    assert(b_180b >= (size_t)kQ4EpRowExchMaxM * 10 * 2560 * sizeof(uint16_t));
}

int main() {
    test_sharding_exact_50_50(256);
    test_sharding_exact_50_50(384);
    test_sharding_exact_50_50(512);
    test_row_exchange_and_p2p_parsing();
    test_geometry_validation();
    test_pp_mtp_eligibility();
    test_slot_bytes();
    std::printf("[PASS] test_qwen4_ep_and_pp_mtp_cpu\n");
    return 0;
}
