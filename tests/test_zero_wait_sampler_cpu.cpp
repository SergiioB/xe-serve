// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for Moonshot M1/M2 (Zero-Wait L0 Policy + Zero-Wait GPU Sampler):
//   1. xe_core/zero_wait_policy.hpp: immediate-append routing, drain/replay-sync predicates,
//      device-only event registry, pinned argument ring sync math, verify top-K cache & hint FSM.
//   2. gpu_zero_wait_sampling.hpp: eligibility guards, rollback switches (XE_ZERO_WAIT_SAMPLER=0 and
//      XE_DISABLE_ZERO_WAIT_SAMPLER=1), engine shape checks, 64 B packet validation, single-row and
//      multi-row mock GPU execution vs CPU host oracle parity, non-finite fallback & D2H accounting.
//   3. Exact sampling equivalence vs CPU Sampler: greedy tie-breaking (lowest id wins), temperature,
//      top-k, top-p, min-p, and repetition/frequency/presence penalties (GPU reference oracle vs CPU).
//   4. L0Runtime-equivalent sync/batching/device-only fail-closed bookkeeping without touching GPUs.

#include "../src/gpu_zero_wait_sampling.hpp"
#include "../src/sampler.hpp"
#include "../src/xe_core/zero_wait_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace xe2;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (cond) {                                                                                \
            ++g_passed;                                                                            \
        } else {                                                                                   \
            ++g_failed;                                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
        }                                                                                          \
    } while (0)

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

// -----------------------------------------------------------------------------
// 1. zero_wait_policy.hpp tests
// -----------------------------------------------------------------------------
void test_imm_append_policy() {
    using namespace xe2::core;
    for (int ext = 0; ext < 2; ++ext) {
        for (int fn = 0; fn < 2; ++fn) {
            const ImmAppendCaps c{ext != 0, fn != 0};
            const bool usable = (ext != 0) && (fn != 0);
            CHECK(imm_append_usable(c) == usable);
            CHECK(imm_append_route_enabled(c, false) == false);
            CHECK(imm_append_route_enabled(c, true) == usable);
        }
    }

    // Drain predicate: only needed when deferred_seq > synced_seq on the immediate list AND replays
    // are on the separate replay queue (!recorded_on_imm).
    CHECK(needs_imm_drain(5, 4, true, false) == true);
    CHECK(needs_imm_drain(5, 5, true, false) == false);
    CHECK(needs_imm_drain(5, 4, false, false) == false); // recording onto a replay CL
    CHECK(needs_imm_drain(5, 4, true, true) == false);   // unified immediate stream: zero drain!
    CHECK(needs_imm_drain(0, 0, true, false) == false);

    // Replay host sync predicate: skipped when recorded graphs share the in-order immediate list.
    CHECK(needs_replay_host_sync(true, false) == true);
    CHECK(needs_replay_host_sync(false, false) == false);
    CHECK(needs_replay_host_sync(true, true) == false);
    CHECK(needs_replay_host_sync(false, true) == false);
}

void test_device_only_event_set() {
    using namespace xe2::core;
    DeviceOnlyEventSet<uintptr_t> set;
    CHECK(set.empty());
    CHECK(set.size() == 0);
    CHECK(!set.contains(0x1000u));

    // Insert out of order + duplicates.
    std::array<uintptr_t, 8> handles{0x5000u, 0x1000u, 0x3000u, 0x1000u, 0x7000u, 0x2000u, 0x3000u, 0x4000u};
    set.add_range(handles.begin(), handles.end());
    CHECK(!set.empty());
    CHECK(set.size() == 6);
    for (uintptr_t h : handles) CHECK(set.contains(h));
    CHECK(!set.contains(0x0500u));
    CHECK(!set.contains(0x2500u));
    CHECK(!set.contains(0x9000u));

    // Index bounds for device-only hand-off bank.
    CHECK(device_only_index_ok(0, 16) == true);
    CHECK(device_only_index_ok(15, 16) == true);
    CHECK(device_only_index_ok(16, 16) == false);
    CHECK(device_only_index_ok(0, 0) == false);

    set.clear();
    CHECK(set.empty());
    CHECK(!set.contains(0x1000u));
}

void test_pinned_arg_ring() {
    using namespace xe2::core;
    constexpr PinnedArgRing ring{64};
    CHECK(ring.slot_of(0) == 0);
    CHECK(ring.slot_of(63) == 63);
    CHECK(ring.slot_of(64) == 0);
    CHECK(ring.slot_of(65) == 1);
    CHECK(!ring.sync_before(0));
    CHECK(!ring.sync_before(1));
    CHECK(!ring.sync_before(63));
    CHECK(ring.sync_before(64));
    CHECK(!ring.sync_before(65));
    CHECK(ring.sync_before(128));

    // Degenerate/zero edge cases.
    CHECK(ingest_host_syncs_legacy(0, 256, true) == 0);
    CHECK(ingest_host_syncs_ring(0, 256, 64, true) == 0);
    CHECK(ingest_host_syncs_legacy(100, 0, true) == 0);
    CHECK(ingest_host_syncs_ring(100, 0, 64, true) == 0);

    // 2048-row prefill batch (8 x 256-row chunks):
    //   without pinned args: 7 -> 0 host syncs
    //   with pinned args:    8 -> 1 host sync
    CHECK(ingest_host_syncs_legacy(2048, 256, false) == 7);
    CHECK(ingest_host_syncs_ring(2048, 256, 64, false) == 0);
    CHECK(ingest_host_syncs_legacy(2048, 256, true) == 8);
    CHECK(ingest_host_syncs_ring(2048, 256, 64, true) == 1);

    // 256K prompt in one span (1024 x 256-row chunks):
    //   without pinned args: 1023 -> 0 host syncs
    //   with pinned args:    1024 -> 16 host syncs (15 ring wraps + 1 final)
    CHECK(ingest_host_syncs_legacy(262144, 256, false) == 1023);
    CHECK(ingest_host_syncs_ring(262144, 256, 64, false) == 0);
    CHECK(ingest_host_syncs_legacy(262144, 256, true) == 1024);
    CHECK(ingest_host_syncs_ring(262144, 256, 64, true) == 16);

    // Exact ring wrap boundary (64 chunks -> 1 final sync; 65 chunks -> 1 wrap + 1 final = 2).
    CHECK(ingest_host_syncs_ring(64 * 256, 256, 64, true) == 1);
    CHECK(ingest_host_syncs_ring(65 * 256, 256, 64, true) == 2);
}

void test_verify_topk_cache_and_hint() {
    using namespace xe2::core;
    VerifyTopkCache cache{};
    CHECK(!cache.can_serve(1, 1));
    CHECK(!cache.can_serve(4, 32));

    cache.arm(5, 64);
    CHECK(cache.can_serve(5, 64));
    CHECK(cache.can_serve(5, 40));
    CHECK(cache.can_serve(3, 16));
    CHECK(cache.can_serve(1, 1));
    CHECK(!cache.can_serve(6, 40));  // more rows than armed
    CHECK(!cache.can_serve(5, 65));  // K > k_ready
    CHECK(!cache.can_serve(0, 16));
    CHECK(!cache.can_serve(2, 0));

    // Prefix copy layout verification: [rows, 64] -> [rows, K]
    constexpr int rows = 4;
    constexpr int k_stride = 64;
    constexpr int K = 12;
    std::vector<float> src_v(rows * k_stride);
    std::vector<int> src_i(rows * k_stride);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < k_stride; ++k) {
            src_v[size_t(r) * k_stride + k] = 100.0f - float(k) + 0.01f * float(r);
            src_i[size_t(r) * k_stride + k] = r * 1000 + k;
        }
    }
    std::vector<float> dst_v(rows * K, -1.0f);
    std::vector<int> dst_i(rows * K, -1);
    verify_topk_copy_prefix(src_v.data(), src_i.data(), rows, k_stride, K, dst_v.data(), dst_i.data());
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < K; ++k) {
            CHECK(dst_v[size_t(r) * K + k] == src_v[size_t(r) * k_stride + k]);
            CHECK(dst_i[size_t(r) * K + k] == src_i[size_t(r) * k_stride + k]);
        }
    }

    cache.invalidate();
    CHECK(!cache.can_serve(1, 1));

    // Hint state machine: cold -> immediate multi-row read arms -> folded replay -> served stays armed ->
    // next unread invalidation disarms.
    VerifyTopkHint hint{};
    CHECK(!hint.want);
    hint.on_immediate_read(1, true); // single row does not arm verify hint
    CHECK(!hint.want);
    hint.on_immediate_read(4, false); // graph replay off does not arm
    CHECK(!hint.want);
    hint.on_immediate_read(4, true); // multi-row verify read arms folding
    CHECK(hint.want);
    hint.on_folded_replay();
    CHECK(hint.armed_unread);
    hint.on_served();
    CHECK(!hint.armed_unread);
    hint.on_invalidate(); // was served -> stays armed for next round!
    CHECK(hint.want);
    hint.on_folded_replay();
    hint.on_invalidate(); // folded result went unread -> automatically disarms!
    CHECK(!hint.want);
    CHECK(!hint.armed_unread);

    CHECK(gemma4_verify_round_syncs(false) == 2);
    CHECK(gemma4_verify_round_syncs(true) == 1);
}

// -----------------------------------------------------------------------------
// 2. Fake L0Runtime batching / sync bookkeeping & fail-closed device-only events
// -----------------------------------------------------------------------------
struct MockZeroWaitL0Bookkeeping {
    core::ImmAppendCaps caps{};
    bool recorded_on_imm = false;
    bool active_is_imm = true;
    uint64_t submit_seq = 0;
    uint64_t deferred_seq = 0;
    uint64_t synced_seq = 0;
    uint64_t host_syncs = 0;
    uint64_t implicit_drains = 0;
    uint64_t imm_appends = 0;
    uint64_t queue_submits = 0;
    std::vector<uintptr_t> copy_events;
    std::vector<uintptr_t> copy_gpu_events;
    core::DeviceOnlyEventSet<uintptr_t> device_only_events;

    void configure(core::ImmAppendCaps c, bool opt_in) {
        caps = c;
        recorded_on_imm = core::imm_append_route_enabled(c, opt_in);
    }

    void init_copy_banks(uint32_t host_n, uint32_t gpu_n) {
        for (uint32_t i = 0; i < host_n; ++i) copy_events.push_back(0x10000u + i);
        for (uint32_t i = 0; i < gpu_n; ++i) {
            const uintptr_t h = 0x20000u + i;
            copy_gpu_events.push_back(h);
            device_only_events.add(h);
        }
    }

    uintptr_t copy_handoff_event(uint32_t i) const {
        return core::device_only_index_ok(i, copy_gpu_events.size()) ? copy_gpu_events[i] : copy_events.at(i);
    }

    void event_host_sync(uintptr_t ev) {
        if (device_only_events.contains(ev)) {
            throw std::logic_error("event_host_sync: device-only event");
        }
        ++host_syncs;
    }

    void event_host_reset(uintptr_t ev) {
        if (device_only_events.contains(ev)) {
            throw std::logic_error("event_host_reset: device-only event");
        }
    }

    void sync_imm() {
        ++host_syncs;
        if (recorded_on_imm) synced_seq = submit_seq;
    }

    void sync_queue() {
        if (synced_seq >= submit_seq) return;
        ++host_syncs;
        synced_seq = submit_seq;
    }

    void drain_before_imm_append() {
        if (core::needs_imm_drain(deferred_seq, synced_seq, active_is_imm, recorded_on_imm)) {
            ++implicit_drains;
            sync_queue();
        }
    }

    void sync_before_recorded_replay(bool& imm_dirty) {
        if (core::needs_replay_host_sync(imm_dirty, recorded_on_imm)) sync_imm();
        imm_dirty = false;
    }

    uint64_t submit_recorded_batch(uint32_t count) {
        if (count == 0) return submit_seq;
        if (recorded_on_imm) {
            ++imm_appends;
            return ++submit_seq;
        }
        ++queue_submits;
        return ++submit_seq;
    }

    uint64_t defer_last_submission() {
        deferred_seq = submit_seq;
        return submit_seq;
    }
};

void test_l0_runtime_bookkeeping() {
    // Separate replay queue (legacy): immediate work -> replay needs host sync; deferred replay ->
    // immediate append triggers implicit drain + host sync.
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.configure({true, true}, false);
        CHECK(!rt.recorded_on_imm);
        bool imm_dirty = true;
        rt.sync_before_recorded_replay(imm_dirty);
        CHECK(!imm_dirty);
        CHECK(rt.host_syncs == 1);
        rt.submit_recorded_batch(4);
        CHECK(rt.queue_submits == 1 && rt.imm_appends == 0);
        rt.defer_last_submission();
        rt.drain_before_imm_append();
        CHECK(rt.implicit_drains == 1);
        CHECK(rt.host_syncs == 2);
        CHECK(rt.synced_seq == rt.submit_seq);
    }

    // Unified immediate-append stream (XE_L0_IMM_APPEND=1 with extension present):
    // 0 replay-entry syncs AND 0 implicit drains across batched submissions!
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.configure({true, true}, true);
        CHECK(rt.recorded_on_imm);
        bool imm_dirty = true;
        rt.sync_before_recorded_replay(imm_dirty);
        CHECK(!imm_dirty);
        CHECK(rt.host_syncs == 0);
        rt.submit_recorded_batch(4);
        CHECK(rt.imm_appends == 1 && rt.queue_submits == 0);
        rt.defer_last_submission();
        rt.drain_before_imm_append();
        CHECK(rt.implicit_drains == 0);
        CHECK(rt.host_syncs == 0);
        rt.sync_imm();
        CHECK(rt.host_syncs == 1);
        CHECK(rt.synced_seq == rt.submit_seq);
    }

    // Deterministic fallback when driver lacks extension even if opt-in is true.
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.configure({true, false}, true);
        CHECK(!rt.recorded_on_imm);
        rt.submit_recorded_batch(2);
        CHECK(rt.queue_submits == 1 && rt.imm_appends == 0);
    }

    // Fail-closed device-only copy event bank.
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.init_copy_banks(8, 4);
        CHECK(rt.copy_handoff_event(0) == 0x20000u);
        CHECK(rt.copy_handoff_event(3) == 0x20003u);
        CHECK(rt.copy_handoff_event(4) == 0x10004u); // overflow falls back to host-visible bank
        bool threw_sync = false;
        try {
            rt.event_host_sync(rt.copy_handoff_event(0));
        } catch (const std::logic_error&) {
            threw_sync = true;
        }
        CHECK(threw_sync);
        bool threw_reset = false;
        try {
            rt.event_host_reset(rt.copy_handoff_event(3));
        } catch (const std::logic_error&) {
            threw_reset = true;
        }
        CHECK(threw_reset);
        rt.event_host_sync(rt.copy_handoff_event(4));
        rt.event_host_reset(rt.copy_handoff_event(4));
        CHECK(rt.host_syncs == 1);
    }
}

// -----------------------------------------------------------------------------
// 3. gpu_zero_wait_sampling.hpp eligibility, rollback, engine checks & mock GPU
// -----------------------------------------------------------------------------
struct MockZeroWaitSamplerRuntime {
    using Kernel = const char*;
    int supported_mod = 2;
    int gumbel_s1_launches = 0;
    int gumbel_s2_launches = 0;
    int d2h_calls = 0;
    size_t d2h_bytes = 0;
    bool inject_nan_flag = false;

    std::vector<std::byte> dev_mass_part;
    std::vector<std::byte> dev_mass_out;
    std::vector<std::byte> dev_gumbel_val;
    std::vector<std::byte> dev_gumbel_idx;
    std::vector<std::byte> dev_packets;
    std::vector<std::byte> host_packets;

    int alloc_idx = 0;

    Kernel try_get_kernel(int mod, Kernel name) const { return mod == supported_mod ? name : nullptr; }

    void* alloc_device(size_t n) {
        switch (alloc_idx++) {
            case 0: dev_mass_part.assign(n, std::byte{0}); return dev_mass_part.data();
            case 1: dev_mass_out.assign(n, std::byte{0}); return dev_mass_out.data();
            case 2: dev_gumbel_val.assign(n, std::byte{0}); return dev_gumbel_val.data();
            case 3: dev_gumbel_idx.assign(n, std::byte{0}); return dev_gumbel_idx.data();
            default: dev_packets.assign(n, std::byte{0}); return dev_packets.data();
        }
    }
    void* alloc_host(size_t n) {
        host_packets.assign(n, std::byte{0});
        return host_packets.data();
    }
    void free_host(void*) {}
    void free_device(void*, size_t) {}

    // Mirror xe2_sample_gumbel_argmax_s1 (partial per-WG reduction using core::coupled_gumbel_argmax law).
    void launch(Kernel k, uint32_t gx, uint32_t gy, uint32_t, uint32_t, uint32_t, uint32_t,
                const void* d_logits, void* d_gval, void* d_gidx,
                int vocab, int row_stride, float inv_temp, uint64_t key, uint64_t base_pos) {
        CHECK(std::string_view(k) == "xe2_sample_gumbel_argmax_s1");
        ++gumbel_s1_launches;
        const auto* logits = static_cast<const float*>(d_logits);
        auto* gval = static_cast<float*>(d_gval);
        auto* gidx = static_cast<int32_t*>(d_gidx);
        const int num_wg = static_cast<int>(gx);
        const int rows = static_cast<int>(gy);
        for (int r = 0; r < rows; ++r) {
            const float* row = logits + size_t(r) * size_t(row_stride);
            const uint64_t pos = base_pos + static_cast<uint64_t>(r);
            for (int wg = 0; wg < num_wg; ++wg) {
                float best_s = -std::numeric_limits<float>::infinity();
                int best_id = -1;
                for (int id = wg; id < vocab; id += num_wg) {
                    const float v = row[id];
                    if (!std::isfinite(v)) continue;
                    const float s = core::gumbel_perturbed_score(v, inv_temp, key, pos, static_cast<uint32_t>(id));
                    if (s > best_s || (s == best_s && (best_id < 0 || id < best_id))) {
                        best_s = s;
                        best_id = id;
                    }
                }
                gval[size_t(r) * size_t(num_wg) + size_t(wg)] = best_s;
                gidx[size_t(r) * size_t(num_wg) + size_t(wg)] = best_id;
            }
        }
    }

    // Mirror xe2_sample_gumbel_argmax_s2 (final reduction -> 64 B XeSamplerOutDev packet per row).
    void launch(Kernel k, uint32_t, uint32_t gy, uint32_t, uint32_t, uint32_t, uint32_t,
                void* d_gval, void* d_gidx, const void* d_logits, void* d_out,
                int num_wg, int row_stride) {
        CHECK(std::string_view(k) == "xe2_sample_gumbel_argmax_s2");
        ++gumbel_s2_launches;
        const auto* gval = static_cast<const float*>(d_gval);
        const auto* gidx = static_cast<const int32_t*>(d_gidx);
        const auto* logits = static_cast<const float*>(d_logits);
        auto* out = static_cast<core::XeSamplerOutDev*>(d_out);
        const int rows = static_cast<int>(gy);
        for (int r = 0; r < rows; ++r) {
            float best_s = -std::numeric_limits<float>::infinity();
            int best_id = -1;
            for (int wg = 0; wg < num_wg; ++wg) {
                const float s = gval[size_t(r) * size_t(num_wg) + size_t(wg)];
                const int id = gidx[size_t(r) * size_t(num_wg) + size_t(wg)];
                if (id < 0) continue;
                if (s > best_s || (s == best_s && (best_id < 0 || id < best_id))) {
                    best_s = s;
                    best_id = id;
                }
            }
            core::XeSamplerOutDev pkt{};
            if (inject_nan_flag || best_id < 0 || !std::isfinite(best_s)) {
                pkt.token_id = 0;
                pkt.row_max = std::numeric_limits<float>::quiet_NaN();
                pkt.flags = core::kXeSampleOutFlagNonFinite;
            } else {
                pkt.token_id = best_id;
                pkt.token_logit = logits[size_t(r) * size_t(row_stride) + size_t(best_id)];
                pkt.row_max = best_s;
                pkt.flags = 0u;
            }
            out[r] = pkt;
        }
    }

    void d2h(void* dst, const void* src, size_t n) {
        ++d2h_calls;
        d2h_bytes += n;
        std::memcpy(dst, src, n);
    }
};

void test_zero_wait_eligibility_and_rollback() {
    // Default ON, both rollback flags turn it OFF.
    {
        ScopedEnv e1("XE_ZERO_WAIT_SAMPLER", nullptr);
        ScopedEnv e2("XE_DISABLE_ZERO_WAIT_SAMPLER", nullptr);
        CHECK(zero_wait_sampler_enabled() == true);
    }
    {
        ScopedEnv e1("XE_ZERO_WAIT_SAMPLER", "0");
        ScopedEnv e2("XE_DISABLE_ZERO_WAIT_SAMPLER", nullptr);
        CHECK(zero_wait_sampler_enabled() == false);
    }
    {
        ScopedEnv e1("XE_ZERO_WAIT_SAMPLER", nullptr);
        ScopedEnv e2("XE_DISABLE_ZERO_WAIT_SAMPLER", "1");
        CHECK(zero_wait_sampler_enabled() == false);
    }
    {
        ScopedEnv e1("XE_ZERO_WAIT_SAMPLER", "1");
        ScopedEnv e2("XE_DISABLE_ZERO_WAIT_SAMPLER", "0");
        CHECK(zero_wait_sampler_enabled() == true);
    }

    // Eligibility matrix.
    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    CHECK(zero_wait_unfiltered_eligible(sp, false) == true);
    CHECK(zero_wait_unfiltered_eligible(sp, true) == false); // structured output excluded

    // Greedy (T=0) and denormal T must never enter zero-wait unfiltered path.
    {
        SamplingParams g = sp;
        g.temperature = 0.0f;
        CHECK(zero_wait_unfiltered_eligible(g, false) == false);
        g.temperature = -0.5f;
        CHECK(zero_wait_unfiltered_eligible(g, false) == false);
        g.temperature = std::numeric_limits<float>::denorm_min();
        CHECK(zero_wait_unfiltered_eligible(g, false) == false);
    }
    // Truncation / penalties / logprobs / suppression disqualify unfiltered path.
    {
        SamplingParams a = sp; a.top_k = 40;
        CHECK(zero_wait_unfiltered_eligible(a, false) == false);
        SamplingParams b = sp; b.top_p = 0.95f;
        CHECK(zero_wait_unfiltered_eligible(b, false) == false);
        SamplingParams c = sp; c.min_p = 0.05f;
        CHECK(zero_wait_unfiltered_eligible(c, false) == false);
        SamplingParams d = sp; d.repetition_penalty = 1.1f;
        CHECK(zero_wait_unfiltered_eligible(d, false) == false);
        SamplingParams e = sp; e.presence_penalty = 0.5f;
        CHECK(zero_wait_unfiltered_eligible(e, false) == false);
        SamplingParams f = sp; f.frequency_penalty = 0.2f;
        CHECK(zero_wait_unfiltered_eligible(f, false) == false);
        SamplingParams g = sp; g.logit_bias.push_back({42, -10.0f});
        CHECK(zero_wait_unfiltered_eligible(g, false) == false);
        SamplingParams h = sp; h.logprob_top = 5;
        CHECK(zero_wait_unfiltered_eligible(h, false) == false);
        SamplingParams i = sp; i.suppressed_token_id = 7;
        CHECK(zero_wait_unfiltered_eligible(i, false) == false);
    }

    // Engine shape guard matrix.
    struct FakeEngine {
        void* d_logits_ = reinterpret_cast<void*>(0x1000);
        int l0_ = 0;
        int tp_size_ = 1;
        struct { int size = 1; } shard_;
        std::vector<int> peers_;
        int vocab_local_ = 151936;
        struct { int vocab_size = 151936; } cfg_;
        bool softcap_ = false;
        bool exl3_deferred_softcap() const noexcept { return softcap_; }
    };
    FakeEngine eng;
    CHECK(engine_zero_wait_logits_ok(eng) == true);
    { auto e = eng; e.d_logits_ = nullptr; CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.tp_size_ = 2; CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.shard_.size = 2; CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.peers_.push_back(1); CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.vocab_local_ = 75968; CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.softcap_ = true; CHECK(!engine_zero_wait_logits_ok(e)); }
}

void test_zero_wait_gpu_vs_host_parity_and_fallback() {
    constexpr int V = 4096;
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    MockZeroWaitSamplerRuntime rt;
    GpuZeroWaitSamplerDevice<MockZeroWaitSamplerRuntime, int> dev(rt, 1, 2, /*max_rows=*/8, /*num_wg=*/32);
    CHECK(dev.available());
    CHECK(sizeof(core::XeSamplerOutDev) == 64);

    std::vector<float> logits(V);
    std::vector<float> host_row;
    ZeroWaitSamplerStats stats{};

    const uint64_t key = zero_wait_gumbel_key(123456789ULL);
    int sync_count = 0;
    int full_read_count = 0;
    auto do_sync = [&] { ++sync_count; };
    auto read_full = [&](std::vector<float>& dst) {
        ++full_read_count;
        dst = logits;
    };

    // Single-row exact parity across 32 positions and 4 temperatures.
    const std::array<float, 4> temps{0.2f, 0.7f, 1.0f, 1.5f};
    for (int step = 0; step < 32; ++step) {
        for (int i = 0; i < V; ++i) logits[i] = dist(rng);
        // Inject exact duplicate max logits to stress lowest-id tie breaking.
        logits[17] = 12.5f;
        logits[1029] = 12.5f;
        const float T = temps[size_t(step) % temps.size()];
        const uint64_t pos = static_cast<uint64_t>(step * 13 + 5);
        const int gpu_tok = zero_wait_sample_unfiltered_row(
            &dev, logits.data(), V, V, T, key, pos, do_sync, read_full, host_row, &stats);
        const int host_tok = zero_wait_gumbel_host(logits.data(), V, T, key, pos);
        CHECK(gpu_tok == host_tok);
    }
    CHECK(stats.device_rows == 32);
    CHECK(stats.host_fallbacks == 0);
    CHECK(full_read_count == 0);
    CHECK(sync_count == 32);
    CHECK(stats.d2h_bytes == 32u * 64u); // 64 B/token instead of V*4!

    // Multi-row parity (rows = 6).
    constexpr int R = 6;
    std::vector<float> multi_logits(size_t(R) * V);
    for (float& v : multi_logits) v = dist(rng);
    std::vector<float> multi_host;
    std::array<int, R> gpu_toks{};
    int multi_reads = 0;
    zero_wait_sample_unfiltered_rows(
        &dev, multi_logits.data(), R, V, V, 0.8f, key, 1000u, do_sync,
        [&](std::vector<float>& dst, int rows) {
            ++multi_reads;
            dst.assign(multi_logits.begin(), multi_logits.begin() + size_t(rows) * V);
        },
        multi_host, gpu_toks.data(), &stats);
    CHECK(multi_reads == 0);
    for (int r = 0; r < R; ++r) {
        const int ref = zero_wait_gumbel_host(multi_logits.data() + size_t(r) * V, V, 0.8f, key, 1000u + uint64_t(r));
        CHECK(gpu_toks[size_t(r)] == ref);
    }
    CHECK(stats.device_rows == 38);

    // Non-finite flag triggers clean host fallback with exact same output and stats accounting.
    rt.inject_nan_flag = true;
    const int fb_tok = zero_wait_sample_unfiltered_row(
        &dev, logits.data(), V, V, 0.7f, key, 500u, do_sync, read_full, host_row, &stats);
    const int fb_ref = zero_wait_gumbel_host(logits.data(), V, 0.7f, key, 500u);
    CHECK(fb_tok == fb_ref);
    CHECK(full_read_count == 1);
    CHECK(stats.host_fallbacks == 1);

    // All-NaN logits -> deterministic token 0 (matches CPU Sampler::build_dist).
    std::vector<float> all_nan(64, std::numeric_limits<float>::quiet_NaN());
    CHECK(zero_wait_gumbel_host(all_nan.data(), 64, 0.8f, key, 0u) == 0);
}

// -----------------------------------------------------------------------------
// 4. Sampling equivalence: greedy ties, temperature, top-k, top-p, min-p, penalties
// -----------------------------------------------------------------------------
void test_sampling_equivalence_comprehensive() {
    // 4a. Greedy tie-breaking (lowest token ID wins, ignores NaN/+Inf).
    {
        std::vector<float> logits(128, -5.0f);
        logits[10] = std::numeric_limits<float>::quiet_NaN();
        logits[20] = std::numeric_limits<float>::infinity();
        logits[55] = 3.25f;
        logits[33] = 3.25f;
        logits[99] = 3.25f;
        SamplingParams sp;
        sp.temperature = 0.0f;
        Sampler s(42);
        CHECK(s.sample_one(logits.data(), static_cast<int>(logits.size()), sp) == 33);
    }

    // 4b. GPU top-64 draw oracle (`sample_top64_draw_ref`) vs independent CPU filtered CDF across
    //     temperature, top-k, top-p, and min-p.
    {
        constexpr int K = 64;
        std::mt19937 rng(987654u);
        std::normal_distribution<float> dist(0.0f, 2.5f);
        std::vector<std::pair<float, int>> items(K);
        for (int i = 0; i < K; ++i) items[size_t(i)] = {dist(rng), i * 17 + 3};
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::array<float, K> top_v{};
        std::array<int32_t, K> top_i{};
        for (int i = 0; i < K; ++i) {
            top_v[size_t(i)] = items[size_t(i)].first;
            top_i[size_t(i)] = items[size_t(i)].second;
        }

        const uint64_t key = zero_wait_gumbel_key(777u);
        struct Case { int top_k; float temp; float top_p; float min_p; };
        const std::array<Case, 5> cases{{
            {20, 0.7f, 1.0f, 0.0f},
            {40, 0.8f, 0.9f, 0.0f},
            {64, 1.0f, 0.95f, 0.05f},
            {1,  0.9f, 0.5f, 0.2f},
            {32, 0.6f, 0.8f, 0.1f},
        }};
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& c = cases[ci];
            const uint64_t pos = 100u + ci;
            const auto pkt = top64_draw_cpu_ref(
                top_v.data(), top_i.data(), K, c.top_k, /*use_mass=*/false, 0.0f, /*nan_flag=*/0.0f,
                c.temp, c.top_p, c.min_p, key, pos);
            CHECK(pkt.flags == 0u);
            // Recompute exact reference draw independently.
            const int lim = std::min(K, c.top_k);
            const float mx = top_v[0];
            const float inv_t = 1.0f / c.temp;
            std::vector<float> w(size_t(lim), 0.0f);
            float sum = 0.0f;
            for (int i = 0; i < lim; ++i) {
                w[size_t(i)] = std::exp((top_v[size_t(i)] - mx) * inv_t);
                sum += w[size_t(i)];
            }
            const float min_w = c.min_p > 0.0f ? c.min_p * w[0] : 0.0f;
            int kept = 0;
            float cum = 0.0f;
            for (int i = 0; i < lim; ++i) {
                const float p = w[size_t(i)] / sum;
                if (i > 0 && min_w > 0.0f && w[size_t(i)] < min_w) break;
                ++kept;
                cum += p;
                if (c.top_p < 1.0f && cum >= c.top_p) break;
            }
            float kept_sum = 0.0f;
            for (int i = 0; i < kept; ++i) kept_sum += w[size_t(i)];
            const float target = core::sample_step_uniform01(key, pos) * kept_sum;
            float acc = 0.0f;
            int chosen = kept - 1;
            for (int i = 0; i < kept; ++i) {
                acc += w[size_t(i)];
                if (acc >= target) { chosen = i; break; }
            }
            CHECK(pkt.token_id == top_i[size_t(chosen)]);
            if (c.top_k == 1) CHECK(pkt.token_id == top_i[0]);
        }
    }

    // 4c. Repetition / frequency / presence penalties match GpuLogitFilterPlan vs CPU Sampler.
    {
        constexpr int V = 256;
        std::vector<float> base_logits(V);
        for (int i = 0; i < V; ++i) base_logits[size_t(i)] = -2.0f + 0.01f * float(i);
        base_logits[100] = 6.0f; // repeated token
        base_logits[101] = 5.5f; // non-repeated runner-up

        SamplingParams sp;
        sp.seed = 123;
        sp.temperature = 0.0f;
        sp.repetition_penalty = 1.5f;
        sp.frequency_penalty = 0.6f;
        sp.presence_penalty = 0.4f;
        sp.penalty_last_n = 16;

        std::vector<int> prompt{100, 100, 100, 50};
        Sampler cpu_sampler(sp, prompt);
        const int cpu_tok = cpu_sampler.sample_one(base_logits.data(), V, sp);

        // Apply GpuLogitFilterPlan sparse penalty upload identically to GPU kernel.
        GpuLogitFilterPlan plan(sp, V, prompt);
        std::vector<float> gpu_logits = base_logits;
        CHECK(apply_gpu_filter_plan_cpu_ref(gpu_logits.data(), V, plan));
        SamplingParams clean;
        clean.seed = 123;
        clean.temperature = 0.0f;
        Sampler gpu_ref_sampler(123);
        const int gpu_tok = gpu_ref_sampler.sample_one(gpu_logits.data(), V, clean);
        CHECK(cpu_tok == gpu_tok);
        CHECK(cpu_tok == 101); // token 100 penalized from 6.0 -> 6.0/1.5 - 3*0.6 - 0.4 = 1.8 < 5.5
    }
}

} // namespace

int main() {
    test_imm_append_policy();
    test_device_only_event_set();
    test_pinned_arg_ring();
    test_verify_topk_cache_and_hint();
    test_l0_runtime_bookkeeping();
    test_zero_wait_eligibility_and_rollback();
    test_zero_wait_gpu_vs_host_parity_and_fallback();
    test_sampling_equivalence_comprehensive();

    std::printf("test_zero_wait_sampler_cpu: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
