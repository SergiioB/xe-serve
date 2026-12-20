// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free loopback TCP/HTTP integration tests for src/pd_http_bridge.hpp (P4DX v1).
//   g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Werror -Isrc tests/test_pd_http_bridge_cpu.cpp -pthread -o /tmp/test_pd_http && /tmp/test_pd_http
#include "pd_http_bridge.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

static xe2::PdSnapshot make_snapshot(uint32_t model_hash32, uint32_t prompt_tokens, uint32_t kv_fmt,
                                     xe2::PdStateDtype gdn_dtype = xe2::PdStateDtype::Fp32) {
    xe2::PdSnapshot snap;
    snap.meta.model_hash32 = model_hash32;
    snap.meta.n_layers = 40;
    snap.meta.n_gdn_layers = 30;
    snap.meta.n_qsa_layers = 10;
    snap.meta.prompt_tokens = prompt_tokens;
    snap.meta.first_decode_pos = prompt_tokens;
    snap.meta.kv_dtype = kv_fmt;
    snap.meta.rope_dim = 256;
    snap.meta.hidden = 2048;
    snap.meta.hc_dim = 8192;
    snap.first_token_id = 151645;

    std::mt19937 rng(0x50445831u);
    auto fill = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = (uint8_t)(rng() & 0xFFu);
        return v;
    };
    const uint32_t bpt = 264;
    for (uint32_t layer : {3u, 7u}) {
        for (uint32_t kind : {static_cast<uint32_t>(xe2::PdKvKind::K), static_cast<uint32_t>(xe2::PdKvKind::V)}) {
            xe2::PdKvTensor t{layer, kind, prompt_tokens, bpt, kv_fmt, fill((size_t)prompt_tokens * bpt)};
            snap.kv_tensors.push_back(std::move(t));
        }
    }
    auto add_st = [&](xe2::PdStateKind k, uint32_t layer, xe2::PdStateDtype dt, size_t n) {
        snap.state_tensors.push_back({static_cast<uint32_t>(k), layer, static_cast<uint32_t>(dt), fill(n)});
    };
    add_st(xe2::PdStateKind::GdnSState, 0u, gdn_dtype, 4096);
    add_st(xe2::PdStateKind::GdnConvRing, 0u, xe2::PdStateDtype::Bf16, 1024);
    add_st(xe2::PdStateKind::PleConvRing, 1u, xe2::PdStateDtype::Bf16, 512);
    add_st(xe2::PdStateKind::LastHcRow, 0xFFFFFFFFu, xe2::PdStateDtype::Bf16, 4096);
    add_st(xe2::PdStateKind::DFlashTaps, 0xFFFFFFFFu, xe2::PdStateDtype::Bf16, 2048);
    uint64_t kv_b = 0, st_b = 0;
    for (const auto& t : snap.kv_tensors) kv_b += t.data.size();
    for (const auto& t : snap.state_tensors) st_b += t.data.size();
    snap.meta.total_kv_bytes = kv_b;
    snap.meta.total_state_bytes = st_b;
    return snap;
}

static xe2::PdExpectedModel expected_for(const xe2::PdSnapshot& snap,
                                         xe2::PdStateDtype gdn_dt = xe2::PdStateDtype::Fp32) {
    xe2::PdExpectedModel e;
    e.model_hash32 = snap.meta.model_hash32;
    e.n_layers = snap.meta.n_layers;
    e.n_gdn_layers = snap.meta.n_gdn_layers;
    e.n_qsa_layers = snap.meta.n_qsa_layers;
    e.kv_dtype = snap.meta.kv_dtype;
    e.rope_dim = snap.meta.rope_dim;
    e.hidden = snap.meta.hidden;
    e.hc_dim = snap.meta.hc_dim;
    e.max_seq = 131072;
    e.expected_gdn_state_dtype = static_cast<uint32_t>(gdn_dt);
    return e;
}

static xe2::pd::PdPrefillRequest make_req(uint64_t rid, uint32_t epoch, uint32_t hash32,
                                          uint32_t kv_fmt, const std::string& layout,
                                          xe2::PdStateDtype gdn_dt = xe2::PdStateDtype::Fp32,
                                          uint32_t n_toks = 640) {
    xe2::pd::PdPrefillRequest req;
    req.request_id = rid;
    req.slot_epoch = epoch;
    req.model_hash32 = hash32;
    req.kv_dtype = kv_fmt;
    req.gdn_state_dtype = static_cast<uint32_t>(gdn_dt);
    req.kv_layout = layout;
    req.prompt_ids.resize(n_toks);
    for (uint32_t i = 0; i < n_toks; ++i) req.prompt_ids[i] = (int32_t)(100 + i);
    return req;
}

static std::string peer_of(uint16_t port) { return "127.0.0.1:" + std::to_string(port); }

static bool tensors_equal(const xe2::PdSnapshot& a, const xe2::PdSnapshot& b) {
    if (a.first_token_id != b.first_token_id || a.kv_tensors.size() != b.kv_tensors.size() ||
        a.state_tensors.size() != b.state_tensors.size()) return false;
    std::map<std::pair<uint32_t, uint32_t>, const xe2::PdKvTensor*> km;
    for (const auto& t : b.kv_tensors) km[{t.layer_id, t.kind}] = &t;
    for (const auto& t : a.kv_tensors) {
        auto it = km.find({t.layer_id, t.kind});
        if (it == km.end() || it->second->data != t.data || it->second->fmt != t.fmt) return false;
    }
    std::map<std::pair<uint32_t, uint32_t>, const xe2::PdStateTensor*> sm;
    for (const auto& t : b.state_tensors) sm[{t.kind, t.layer_id}] = &t;
    for (const auto& t : a.state_tensors) {
        auto it = sm.find({t.kind, t.layer_id});
        if (it == sm.end() || it->second->data != t.data || it->second->state_dtype != t.state_dtype) return false;
    }
    return true;
}

int main() {
    const uint32_t m4 = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Manifold4b);
    const uint32_t i8 = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int8);
    const uint32_t model_hash = 0xCAFEBABEu;
    const auto orig = make_snapshot(model_hash, 129, m4, xe2::PdStateDtype::Fp32);
    const auto exp = expected_for(orig, xe2::PdStateDtype::Fp32);
    const auto orig_sha = xe2::pd_snapshot_digest(orig);

    // 1. Local bypass threshold (< pd_min_tokens)
    {
        xe2::pd::PdDisaggConfig dc;
        dc.role = xe2::pd::PdRole::Decode;
        dc.prefill_peer = "127.0.0.1:9000";
        dc.min_tokens = 512;
        check("should_delegate bypasses prompt < pd_min_tokens",
              !dc.should_delegate(0) && !dc.should_delegate(511) && dc.should_delegate(512) && dc.should_delegate(4096));
        dc.role = xe2::pd::PdRole::Prefill;
        check("should_delegate false for Prefill role", !dc.should_delegate(4096));
        dc.role = xe2::pd::PdRole::Decode;
        dc.prefill_peer.clear();
        check("should_delegate false without peer", !dc.should_delegate(4096));
    }

    // 2. Full loopback transfer + bit-exact sink & snapshot + SHA-256 + auth success
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        scfg.shared_key = "top-secret-pd-key";
        scfg.kv_layout = "manifold_4b";
        std::atomic<uint32_t> seen_prompt_len{0};
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) {
                seen_prompt_len.store((uint32_t)req.prompt_ids.size());
                return w.send_snapshot(orig, req.request_id, req.slot_epoch, /*max_kv_toks=*/31, /*max_st_bytes=*/777);
            });
        std::string err;
        check("loopback server starts on ephemeral port", srv.start(err) && srv.bound_port() > 0);

        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());
        ccfg.shared_key = "top-secret-pd-key";
        ccfg.kv_layout = "manifold_4b";
        xe2::pd::PdPrefillClient cli(ccfg, exp);

        int starts = 0, commits = 0, aborts = 0, kv_cb = 0, st_cb = 0;
        size_t kv_bytes_cb = 0, st_bytes_cb = 0;
        bool commit_after_data = false;
        xe2::pd::PdPrefillSink sink;
        sink.on_start = [&](const xe2::PdPrefillStart& s, uint64_t rid, uint32_t ep) {
            ++starts; return rid == 77u && ep == 5u && s.prompt_tokens == 129u;
        };
        sink.on_kv_chunk = [&](const xe2::PdKvChunk&, std::span<const uint8_t> raw) {
            ++kv_cb; kv_bytes_cb += raw.size(); return true;
        };
        sink.on_state_chunk = [&](const xe2::PdStateChunk&, std::span<const uint8_t> raw) {
            ++st_cb; st_bytes_cb += raw.size(); return true;
        };
        sink.on_commit = [&](const xe2::PdSnapshot&, uint32_t tok) {
            ++commits;
            commit_after_data = (starts == 1 && kv_bytes_cb == orig.meta.total_kv_bytes &&
                                 st_bytes_cb == orig.meta.total_state_bytes && tok == orig.first_token_id);
        };
        sink.on_abort = [&](xe2::PdErrorCode, const std::string&) { ++aborts; };

        const auto req = make_req(77u, 5u, model_hash, m4, "manifold_4b");
        const auto res = cli.request_prefill(req, sink);
        check("full loopback P4DX transfer succeeds with bit-exact snapshot & SHA-256",
              res.ok && res.http_status == 200 && res.pd_error == xe2::PdErrorCode::Ok &&
              res.snapshot_sha256 == orig_sha && tensors_equal(res.snapshot, orig) &&
              seen_prompt_len.load() == req.prompt_ids.size() && res.kv_chunks == (uint32_t)kv_cb &&
              res.state_chunks == (uint32_t)st_cb && commits == 1 && aborts == 0 && commit_after_data);

        // 3. Auth-key mismatch / missing key -> HTTP 401
        {
            auto bad_auth = ccfg; bad_auth.shared_key = "wrong-key";
            int c2 = 0, a2 = 0;
            xe2::pd::PdPrefillSink s2;
            s2.on_commit = [&](const xe2::PdSnapshot&, uint32_t) { ++c2; };
            s2.on_abort = [&](xe2::PdErrorCode, const std::string&) { ++a2; };
            const auto r2 = xe2::pd::PdPrefillClient(bad_auth, exp).request_prefill(req, s2);
            check("auth-key mismatch rejected with HTTP 401", !r2.ok && r2.http_status == 401 && c2 == 0 && a2 == 1);

            auto no_auth = ccfg; no_auth.shared_key.clear();
            const auto r3 = xe2::pd::PdPrefillClient(no_auth, exp).request_prefill(req);
            check("missing X-Xe-PD-Key rejected fail-closed with HTTP 401", !r3.ok && r3.http_status == 401);
        }

        // 4. Server-side fail-closed metadata mismatches (409)
        {
            const auto bad_hash = make_req(78u, 1u, model_hash ^ 1u, m4, "manifold_4b");
            const auto r_h = cli.request_prefill(bad_hash);
            check("server rejects model_identity_hash mismatch (HTTP 409)", !r_h.ok && r_h.http_status == 409);

            const auto bad_lay = make_req(79u, 1u, model_hash, m4, "int8");
            const auto r_l = cli.request_prefill(bad_lay);
            check("server rejects kv_layout mismatch (HTTP 409)", !r_l.ok && r_l.http_status == 409);

            const auto bad_fmt = make_req(80u, 1u, model_hash, i8, "manifold_4b");
            const auto r_f = cli.request_prefill(bad_fmt);
            check("server rejects kv_dtype mismatch (HTTP 409)", !r_f.ok && r_f.http_status == 409);

            const auto bad_gdn = make_req(81u, 1u, model_hash, m4, "manifold_4b", xe2::PdStateDtype::Bf16);
            const auto r_g = cli.request_prefill(bad_gdn);
            check("server rejects gdn_state_dtype mismatch (HTTP 409)", !r_g.ok && r_g.http_status == 409);
        }
        srv.stop();
    }

    // 5. Client-side fault injection: corrupt CRC32C, corrupt SHA-256, truncations, trailing byte, rogue hash/epoch
    auto run_fault_test = [&](const std::string& label, const std::vector<uint8_t>& raw_stream,
                              xe2::PdErrorCode want_err, uint64_t req_id = 42u, uint32_t epoch = 9u) {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest&, xe2::pd::PdFrameWriter& w, std::string&) {
                return w.send_raw_bytes(raw_stream);
            });
        std::string err;
        if (!srv.start(err)) { check(label + " (server start)", false); return; }
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());
        int commits = 0, aborts = 0;
        xe2::pd::PdPrefillSink sink;
        sink.on_commit = [&](const xe2::PdSnapshot&, uint32_t) { ++commits; };
        sink.on_abort = [&](xe2::PdErrorCode, const std::string&) { ++aborts; };
        const auto res = xe2::pd::PdPrefillClient(ccfg, exp).request_prefill(make_req(req_id, epoch, model_hash, m4, ""), sink);
        srv.stop();
        check(label, !res.ok && res.pd_error == want_err && commits == 0 && aborts == 1);
    };

    const auto good_wire = xe2::PdPrefillProducer::emit_stream(orig, 42u, 9u, 64u, 2048u);
    {
        auto bad_crc = good_wire;
        bad_crc[sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillStart) + sizeof(xe2::PdHeader) + 28] ^= 0x40u;
        run_fault_test("mid-stream corrupted byte rejected by CRC32C before commit", bad_crc, xe2::PdErrorCode::CrcMismatch);
    }
    {
        auto bad_sha = good_wire;
        const size_t done_off = bad_sha.size() - (sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillDone));
        bad_sha[bad_sha.size() - 1] ^= 0x01u;
        const uint32_t crc = xe2::xe_crc32c(bad_sha.data() + done_off + sizeof(xe2::PdHeader), sizeof(xe2::PdPrefillDone));
        for (int b = 0; b < 4; ++b) bad_sha[done_off + 24 + b] = (uint8_t)((crc >> (8 * b)) & 0xFFu);
        run_fault_test("tampered canonical SHA-256 rejected even with valid CRC32C", bad_sha, xe2::PdErrorCode::DigestMismatch);
    }
    {
        const std::vector<uint8_t> no_done(good_wire.begin(), good_wire.end() - (sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillDone)));
        run_fault_test("EOF before PrefillDone rejected (IncompleteSnapshot)", no_done, xe2::PdErrorCode::IncompleteSnapshot);
    }
    {
        const std::vector<uint8_t> mid_trunc(good_wire.begin(), good_wire.begin() + 200);
        run_fault_test("mid-frame truncated socket EOF rejected (TruncatedFrame)", mid_trunc, xe2::PdErrorCode::TruncatedFrame);
    }
    {
        auto trail = good_wire;
        trail.push_back(0xAAu);
        run_fault_test("trailing garbage after PrefillDone rejected", trail, xe2::PdErrorCode::UnexpectedSequence);
    }
    {
        auto wrong_ep = xe2::PdPrefillProducer::emit_stream(orig, 42u, 10u, 64u, 2048u);
        run_fault_test("slot_epoch mismatch from peer rejected", wrong_ep, xe2::PdErrorCode::RequestIdMismatch);
    }
    {
        auto bad_snap = orig;
        bad_snap.meta.model_hash32 ^= 0xFFu;
        run_fault_test("model_hash32 mismatch in PrefillStart rejected by client",
                       xe2::PdPrefillProducer::emit_stream(bad_snap, 42u, 9u, 64u, 2048u), xe2::PdErrorCode::ModelHashMismatch);
    }
    {
        auto bad_gdn_snap = make_snapshot(model_hash, 129, m4, xe2::PdStateDtype::Bf16);
        run_fault_test("gdn_state_dtype mismatch in StateChunk rejected by client",
                       xe2::PdPrefillProducer::emit_stream(bad_gdn_snap, 42u, 9u, 64u, 2048u), xe2::PdErrorCode::InvalidField);
    }

    // 6. Clean stop() teardown under concurrent in-flight requests
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        scfg.max_concurrent_workers = 8;
        std::atomic<int> in_handler{0};
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) {
                in_handler.fetch_add(1);
                const auto start_pay = xe2::pd_serialize_prefill_start(orig.meta);
                if (!w.send_frame(xe2::PdMsgType::PrefillStart, req.request_id, req.slot_epoch, xe2::kPdFlagKv, start_pay))
                    return false;
                while (!w.cancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                return false;
            });
        std::string err;
        check("concurrent teardown server started", srv.start(err));
        std::vector<std::thread> clients;
        std::atomic<int> commits{0}, failed{0};
        for (int i = 0; i < 4; ++i) {
            clients.emplace_back([&, i] {
                xe2::pd::PdDisaggConfig ccfg;
                ccfg.role = xe2::pd::PdRole::Decode;
                ccfg.prefill_peer = peer_of(srv.bound_port());
                ccfg.io_timeout_ms = 5000;
                xe2::pd::PdPrefillSink sink;
                sink.on_commit = [&](const xe2::PdSnapshot&, uint32_t) { commits.fetch_add(1); };
                const auto r = xe2::pd::PdPrefillClient(ccfg, exp).request_prefill(
                    make_req(1000u + (uint64_t)i, 1u, model_hash, m4, ""), sink);
                if (!r.ok) failed.fetch_add(1);
            });
        }
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (in_handler.load() < 4 && std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const auto t_stop = std::chrono::steady_clock::now();
        srv.stop();
        const double stop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stop).count();
        for (auto& t : clients) t.join();
        check("clean stop() teardown under 4 concurrent streams (< 2000 ms, 0 commits)",
              in_handler.load() == 4 && !srv.running() && stop_ms < 2000.0 && commits.load() == 0 && failed.load() == 4);
    }

    // 10. Pre-200 vocab bounds check (HTTP 400) + asymmetric k8v4 expected_v_dtype check
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        scfg.vocab_size = 1024;
        auto asym_exp = exp;
        asym_exp.kv_dtype = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int8);
        asym_exp.expected_v_dtype = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int4);
        std::atomic<int> handler_calls{0};
        xe2::pd::PdPrefillWorkerServer srv(
            scfg, asym_exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) -> bool {
                handler_calls.fetch_add(1);
                auto snap = orig;
                snap.meta.kv_dtype = asym_exp.kv_dtype;
                for (auto& t : snap.kv_tensors) {
                    t.fmt = (t.kind == static_cast<uint32_t>(xe2::PdKvKind::V))
                                ? asym_exp.expected_v_dtype : asym_exp.kv_dtype;
                }
                return w.send_snapshot(snap, req.request_id, req.slot_epoch);
            });
        std::string err;
        check("vocab-bounded asymmetric server started", srv.start(err));
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());

        auto bad_req = make_req(2001u, 1u, model_hash, asym_exp.kv_dtype, "");
        bad_req.prompt_ids = {1, 1024}; // >= vocab_size (1024)
        const auto bad_r = xe2::pd::PdPrefillClient(ccfg, asym_exp).request_prefill(bad_req);
        check("out-of-range prompt token rejected with HTTP 400 before handler",
              !bad_r.ok && bad_r.http_status == 400 && handler_calls.load() == 0);

        auto ok_req = make_req(2002u, 1u, model_hash, asym_exp.kv_dtype, "");
        ok_req.prompt_ids = {1, 1023};
        const auto ok_r = xe2::pd::PdPrefillClient(ccfg, asym_exp).request_prefill(ok_req);
        check("asymmetric k8v4 (K=Int8, V=Int4) snapshot verified end-to-end",
              ok_r.ok && ok_r.http_status == 200 && handler_calls.load() == 1);
    }

    if (g_failed) {
        std::printf("\n%d CHECK(S) FAILED\n", g_failed);
        return 1;
    }
    std::printf("\nALL P4DX HTTP BRIDGE CHECKS PASSED!\n");
    return 0;
}
