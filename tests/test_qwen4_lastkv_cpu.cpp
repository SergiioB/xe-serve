// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// LastKV (Qwen4 `qwen4_exp`) routing rule + config validation, pinned to the upstream vLLM V1
// reference fixture (Zefan-Cai/LastKV @8888e41,
// tests/golden_parity/qwen4_preview_vllm_boundary_traces.json).
//
// The boundary cases matter because xe-serve dispatches Qwen4 attention in GROUPS of four tokens:
// the sink -> donor transition (q = 3071..3075) and the sliding-window edge (q = 5118..5121) put
// different source layers inside one group, so a single per-group source flag is wrong.

#include "qwen4_lastkv.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

std::string join(const std::vector<int>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

void expect_row(const char* label, const std::vector<int>& got, const std::vector<int>& want) {
    const bool ok = (got == want);
    if (!ok) ++g_fail;
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", label);
    if (!ok) std::printf("        got %s  want %s\n", join(got).c_str(), join(want).c_str());
}

void expect_eq(const char* label, long long got, long long want) {
    const bool ok = (got == want);
    if (!ok) ++g_fail;
    std::printf("  %s  %s (got %lld, want %lld)\n", ok ? "PASS" : "FAIL", label, got, want);
}

void expect_true(const char* label, bool ok) {
    if (!ok) ++g_fail;
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", label);
}

xe2::Q4LastKVConfig preview_cfg() {
    xe2::Q4LastKVConfig c;
    c.enabled = true;
    c.chunk_size = xe2::kQ4LastKVPreviewChunk;
    c.sink_tokens = xe2::kQ4LastKVPreviewSink;
    c.donor_layer = xe2::kQ4LastKVPreviewDonor;
    c.consumers = xe2::q4_lastkv_preview_consumers();
    c.dyn_rank = xe2::kQ4LastKVPreviewDynRank;
    c.keep_own_indexer = true;
    c.use_cross_head_dual_donor = true;
    c.use_kv_adapter = true;
    c.use_dyn_adapter = true;
    c.use_prev_chunk_blend = false;
    c.prev_chunk_mode = xe2::Q4LastKVPrevChunkMode::Sliding1C;
    return c;
}

// Row for the reference consumer L3 -> donor L27, C=2048, sink=1024.
std::vector<int> row(long long q, long long t0, long long t1) {
    return xe2::q4_lastkv_source_layers(3, 27, 2048, 1024, q, t0, t1);
}

}  // namespace

int main() {
    std::printf("test_qwen4_lastkv_cpu\n");

    std::printf("\n-- sink -> donor onset on L3 (t = 1022..1029) --\n");
    expect_row("q=3070 all own", row(3070, 1022, 1029), {3, 3, 3, 3, 3, 3, 3, 3});
    expect_row("q=3071 all own", row(3071, 1022, 1029), {3, 3, 3, 3, 3, 3, 3, 3});
    expect_row("q=3072 first donor", row(3072, 1022, 1029), {3, 3, 27, 3, 3, 3, 3, 3});
    expect_row("q=3073", row(3073, 1022, 1029), {3, 3, 27, 27, 3, 3, 3, 3});
    expect_row("q=3074", row(3074, 1022, 1029), {3, 3, 27, 27, 27, 3, 3, 3});
    expect_row("q=3075", row(3075, 1022, 1029), {3, 3, 27, 27, 27, 27, 3, 3});

    std::printf("\n-- sliding-window edge on L3 (t = 3070..3075) --\n");
    expect_row("q=5118", row(5118, 3070, 3075), {27, 3, 3, 3, 3, 3});
    expect_row("q=5119", row(5119, 3070, 3075), {27, 27, 3, 3, 3, 3});
    expect_row("q=5120", row(5120, 3070, 3075), {27, 27, 27, 3, 3, 3});
    expect_row("q=5121", row(5121, 3070, 3075), {27, 27, 27, 27, 3, 3});

    std::printf("\n-- the four-token group pitfall: one group, two sources --\n");
    // Group [1024,1025,1026,1027] at q=3072 is [donor, own, own, own].
    expect_row("group 1024..1027 @ q=3072", row(3072, 1024, 1027), {27, 3, 3, 3});

    std::printf("\n-- first donor query, shift invariance and C=1536 --\n");
    expect_eq("first donor query C=2048", xe2::q4_lastkv_first_donor_query(2048, 1024), 3072);
    expect_eq("first donor query C=1536", xe2::q4_lastkv_first_donor_query(1536, 1024), 2560);
    // q=4096 is exactly 2*C: the donor interval [1024, 2048] is continuous - t=2048 is still donor,
    // t=2049 flips to the local window. No chunk-boundary reset.
    expect_row("no boundary reset at q=4096", row(4096, 2040, 2049),
               {27, 27, 27, 27, 27, 27, 27, 27, 27, 3});
    expect_true("C=1536 onset q=2560 donor at t=1024",
                xe2::q4_lastkv_source_layers(3, 27, 1536, 1024, 2560, 1024, 1024)[0] == 27);
    expect_true("C=1536 no donor at q=2559",
                xe2::q4_lastkv_source_layers(3, 27, 1536, 1024, 2559, 1024, 1024)[0] == 3);

    std::printf("\n-- masking and the prefill hand-off --\n");
    expect_eq("future key masked", xe2::q4_lastkv_source_layer(3, 27, 2048, 1024, 3072, 3073), -1);
    expect_eq("negative key masked", xe2::q4_lastkv_source_layer(3, 27, 2048, 1024, 3072, -1), -1);
    // Consumer L3 runs before donor L27: donor positions written in the CURRENT chunk are not
    // readable yet, so they fall back to L3's own KV.
    // t=1500 is donor-eligible at q=4000 (donor interval is [1024, 1952]).
    expect_eq("t=1500 is donor by the reference rule",
              xe2::q4_lastkv_source_layer(3, 27, 2048, 1024, 4000, 1500), 27);
    expect_eq("own when donor not yet written (chunk_start=1200)",
              xe2::q4_lastkv_source_layer_prefill(3, 27, 2048, 1024, 4000, 1500, 1200), 3);
    expect_eq("donor when written in a prior chunk (chunk_start=1600)",
              xe2::q4_lastkv_source_layer_prefill(3, 27, 2048, 1024, 4000, 1500, 1600), 27);
    expect_eq("single decode step (chunk_start=q) keeps the donor",
              xe2::q4_lastkv_source_layer_prefill(3, 27, 2048, 1024, 4000, 1500, 4000), 27);

    std::printf("\n-- adapter rows index SORTED consumer ids --\n");
    const std::vector<int>& cons = xe2::q4_lastkv_preview_consumers();
    expect_eq("row(L3)", xe2::q4_lastkv_consumer_row(cons, 3), 0);
    expect_eq("row(L31)", xe2::q4_lastkv_consumer_row(cons, 31), 6);
    expect_eq("row(L39)", xe2::q4_lastkv_consumer_row(cons, 39), 8);
    expect_eq("row(donor L27) is not a consumer", xe2::q4_lastkv_consumer_row(cons, 27), -1);

    std::printf("\n-- config validation (only the Preview layout is accepted) --\n");
    expect_true("Preview config accepted", xe2::q4_lastkv_is_supported(preview_cfg()));
    {
        auto c = preview_cfg(); c.enabled = false;
        expect_true("ordinary qwen4 accepted (lastkv disabled)", xe2::q4_lastkv_is_supported(c));
    }
    {
        auto c = preview_cfg(); c.donor_layer = 26;
        expect_true("wrong donor rejected", !xe2::q4_lastkv_is_supported(c));
    }
    {
        auto c = preview_cfg(); c.chunk_size = 1536;
        expect_true("wrong chunk rejected", !xe2::q4_lastkv_is_supported(c));
    }
    {
        auto c = preview_cfg(); c.sink_tokens = 512;
        expect_true("wrong sink rejected", !xe2::q4_lastkv_is_supported(c));
    }
    {
        auto c = preview_cfg(); c.prev_chunk_mode = xe2::Q4LastKVPrevChunkMode::Blend;
        expect_true("blend mode rejected", !xe2::q4_lastkv_is_supported(c));
    }
    {
        auto c = preview_cfg(); c.use_prev_chunk_blend = true;
        expect_true("alpha blend rejected", !xe2::q4_lastkv_is_supported(c));
    }
    {
        auto c = preview_cfg(); c.dyn_rank = 64;
        expect_true("wrong adapter rank rejected", !xe2::q4_lastkv_is_supported(c));
    }
    {
        auto c = preview_cfg(); c.consumers = {3, 7, 11, 15, 19, 27, 31, 35, 39};
        expect_true("donor in consumer set rejected", !xe2::q4_lastkv_is_supported(c));
    }
    {
        auto c = preview_cfg(); c.consumers.pop_back();  // drop L39
        expect_true("incomplete consumer map rejected", !xe2::q4_lastkv_is_supported(c));
    }

    std::printf("\n%s: %s\n", g_fail == 0 ? "ALL PASS" : "FAILURES", g_fail == 0 ? "ok" : "see above");
    return g_fail == 0 ? 0 : 1;
}
