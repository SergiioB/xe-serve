// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free edge-case tests for the compact P4DX byte interval set.

#include "pd_interval_set.hpp"
#include "qwen4_pd_protocol.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

static xe2::PdPrefillStart interval_meta(uint64_t state_bytes) {
    xe2::PdPrefillStart meta{};
    meta.model_hash32 = 0x50344458u;
    meta.n_layers = 1;
    meta.n_gdn_layers = 1;
    meta.n_qsa_layers = 0;
    meta.prompt_tokens = 1;
    meta.first_decode_pos = 1;
    meta.kv_dtype = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int8);
    meta.rope_dim = 256;
    meta.hidden = 2048;
    meta.hc_dim = 8192;
    meta.total_kv_bytes = 0;
    meta.total_state_bytes = state_bytes;
    return meta;
}

static xe2::PdExpectedModel interval_expected(const xe2::PdPrefillStart& meta) {
    xe2::PdExpectedModel exp{};
    exp.model_hash32 = meta.model_hash32;
    exp.n_layers = meta.n_layers;
    exp.n_gdn_layers = meta.n_gdn_layers;
    exp.n_qsa_layers = meta.n_qsa_layers;
    exp.kv_dtype = meta.kv_dtype;
    exp.rope_dim = meta.rope_dim;
    exp.hidden = meta.hidden;
    exp.hc_dim = meta.hc_dim;
    exp.max_seq = 16;
    return exp;
}

static void append_state_chunk(std::vector<uint8_t>& wire, uint32_t off, uint32_t count, uint32_t total,
                               const std::vector<uint8_t>& bytes) {
    const xe2::PdStateChunk hdr{static_cast<uint32_t>(xe2::PdStateKind::GdnSState), 0u, off, count, total,
                                static_cast<uint32_t>(xe2::PdStateDtype::Fp32)};
    const auto payload = xe2::pd_serialize_state_chunk(hdr, {bytes.data() + off, count});
    xe2::pd_encode_frame(wire, xe2::PdMsgType::StateChunk, 9u, 3u, xe2::kPdFlagGdnState, payload);
}

static std::vector<uint8_t> make_state_stream(const std::vector<uint8_t>& bytes,
                                              const std::vector<std::pair<uint32_t, uint32_t>>& chunks,
                                              bool include_done = true) {
    const uint32_t total = static_cast<uint32_t>(bytes.size());
    xe2::PdSnapshot snap;
    snap.meta = interval_meta(total);
    snap.first_token_id = 123;
    snap.state_tensors.push_back(xe2::PdStateTensor{static_cast<uint32_t>(xe2::PdStateKind::GdnSState), 0u,
                                                    static_cast<uint32_t>(xe2::PdStateDtype::Fp32), bytes});

    std::vector<uint8_t> wire;
    xe2::pd_encode_frame(wire, xe2::PdMsgType::PrefillStart, 9u, 3u, xe2::kPdFlagGdnState,
                         xe2::pd_serialize_prefill_start(snap.meta));
    for (const auto& [off, count] : chunks) append_state_chunk(wire, off, count, total, bytes);
    if (include_done) {
        xe2::PdPrefillDone done{};
        done.total_kv_bytes = 0;
        done.total_state_bytes = total;
        done.kv_chunks_sent = 0;
        done.state_chunks_sent = static_cast<uint32_t>(chunks.size());
        done.first_token_id = snap.first_token_id;
        const auto sha = xe2::pd_snapshot_digest(snap);
        std::memcpy(done.snapshot_sha256, sha.data(), 32);
        xe2::pd_encode_frame(wire, xe2::PdMsgType::PrefillDone, 9u, 3u,
                             xe2::kPdFlagGdnState | xe2::kPdFlagLastChunk, xe2::pd_serialize_prefill_done(done));
    }
    return wire;
}

int main() {
    {
        xe2::PdByteIntervalSet set(300);
        check("out-of-order adjacent intervals merge exactly",
              set.insert(100, 200) && set.insert(200, 300) && set.insert(0, 100) &&
              set.interval_count() == 1 && set.covered_bytes() == 300 && set.complete());
    }
    {
        xe2::PdByteIntervalSet set(100);
        check("overlapping interval rejected without changing coverage",
              set.insert(10, 40) && !set.insert(30, 50) && !set.insert(10, 40) &&
              set.covered_bytes() == 30 && set.interval_count() == 1 && !set.complete());
    }
    {
        xe2::PdByteIntervalSet set(100);
        check("disjoint gaps remain incomplete",
              set.insert(0, 25) && set.insert(75, 100) && set.covered_bytes() == 50 &&
              set.interval_count() == 2 && !set.complete());
    }
    {
        xe2::PdByteIntervalSet set(64);
        check("empty and out-of-bounds intervals rejected",
              !set.insert(5, 5) && !set.insert(20, 10) && !set.insert(63, 65) && set.covered_bytes() == 0);
    }
    {
        constexpr uint32_t total = 128u * 1024u * 576u; // 128K tokens at a 576 B state-row scale
        xe2::PdByteIntervalSet set(total);
        bool ok = true;
        for (uint32_t begin = 0; begin < total; begin += 1024u * 1024u) {
            const uint32_t end = std::min(total, begin + 1024u * 1024u);
            ok = ok && set.insert(begin, end);
        }
        check("128K-scale contiguous byte coverage completes in one interval",
              ok && set.complete() && set.interval_count() == 1 && set.covered_bytes() == total);

        xe2::PdByteIntervalSet gapped(total);
        ok = gapped.insert(0, total / 2) && gapped.insert(total / 2 + 1, total);
        check("128K-scale single-byte gap remains incomplete",
              ok && gapped.covered_bytes() == total - 1 && !gapped.complete());
    }

    {
        constexpr uint32_t total = 512;
        xe2::PdByteIntervalSet set(total);
        std::vector<uint8_t> bitmap(total, 0);
        std::mt19937 rng(0x1A7E5E7u);
        bool exact = true;
        uint64_t covered = 0;
        for (int step = 0; step < 2000 && exact; ++step) {
            const uint32_t a = rng() % total;
            const uint32_t b = rng() % total;
            const uint32_t begin = std::min(a, b);
            const uint32_t end = std::max(a, b) + 1u;
            bool want = end <= total;
            for (uint32_t x = begin; want && x < end; ++x) want = bitmap[x] == 0;
            const bool got = set.insert(begin, end);
            if (got != want) exact = false;
            if (want) {
                for (uint32_t x = begin; x < end; ++x) bitmap[x] = 1;
                covered += end - begin;
            }
            if (set.covered_bytes() != covered) exact = false;
        }
        xe2::PdByteIntervalSet complete(total);
        for (uint32_t x = total; x > 0; --x) exact = exact && complete.insert(x - 1, x);
        check("randomized interval acceptance and coverage exactly match a byte bitmap",
              exact && complete.complete() && complete.interval_count() == 1);
    }

    std::vector<uint8_t> bytes(1024);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
    const auto meta = interval_meta((uint64_t)bytes.size());
    const auto exp = interval_expected(meta);
    {
        const auto wire = make_state_stream(bytes, {{512, 512}, {0, 512}});
        xe2::PdDecodeConsumer consumer(exp);
        check("P4DX consumer accepts out-of-order adjacent StateChunk coverage",
              consumer.ingest_stream(wire) == xe2::PdErrorCode::Ok && consumer.ready() &&
              consumer.snapshot().state_tensors.size() == 1 &&
              consumer.snapshot().state_tensors[0].data == bytes);
    }
    {
        const auto wire = make_state_stream(bytes, {{0, 512}, {256, 512}});
        xe2::PdDecodeConsumer consumer(exp);
        check("P4DX consumer still rejects overlapping StateChunk bytes",
              consumer.ingest_stream(wire) == xe2::PdErrorCode::DuplicateOrOverlap && !consumer.ready());
    }
    {
        const auto wire = make_state_stream(bytes, {{0, 256}, {768, 256}});
        xe2::PdDecodeConsumer consumer(exp);
        check("P4DX consumer rejects StateChunk coverage holes at PrefillDone",
              consumer.ingest_stream(wire) == xe2::PdErrorCode::IncompleteSnapshot && !consumer.ready());
    }

    if (g_failed) {
        std::printf("\n%d CHECK(S) FAILED\n", g_failed);
        return 1;
    }
    std::printf("\nALL P4DX INTERVAL SET CHECKS PASSED!\n");
    return 0;
}
