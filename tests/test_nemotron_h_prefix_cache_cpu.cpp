// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU checks for NemotronH recurrent-state prefix snapshots: byte layout, validation, one-sync restore,
// fail-closed position updates, and integration with the generic lineage cache; and the DFlash lineage protocol
// (restore_for_dflash): target and drafter return to the same has_spec position, a serial lineage is never continued
// by a DFlash request beyond a has_spec checkpoint, and a drafter context shorter than the match fails closed.
#include "nemotron_h_prefix_cache.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int passes = 0, failures = 0;
void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    ++(ok ? passes : failures);
}

template <class F>
bool throws(F&& f) {
    try { f(); } catch (...) { return true; }
    return false;
}

struct FakeL0 {
    bool fail_sync = false;
    int syncs = 0;
    int h2d_calls = 0;
    int d2h_calls = 0;
    bool dma_fault_poisoned_ = false;
    void h2d(void* dst, const void* src, size_t n) {
        ++h2d_calls;
        std::memcpy(dst, src, n);
    }
    void d2h(void* dst, const void* src, size_t n) {
        ++d2h_calls;
        std::memcpy(dst, src, n);
    }
    void sync() {
        ++syncs;
        if (fail_sync) throw std::runtime_error("sync failed");
    }
    class DmaUnwindGuard {
    public:
        explicit DmaUnwindGuard(FakeL0& rt) noexcept : rt_(rt), uncaught_(std::uncaught_exceptions()) {}
        ~DmaUnwindGuard() {
            if (std::uncaught_exceptions() <= uncaught_) return;
            try { rt_.sync(); } catch (...) { rt_.dma_fault_poisoned_ = true; }
        }
    private:
        FakeL0& rt_;
        int uncaught_;
    };
};

struct FakeLayer {
    xe2::NemotronHLayer type = xe2::NemotronHLayer::Mamba;
    void* conv_state = nullptr;
    void* ssm_state = nullptr;
};

struct FakeEngine {
    FakeL0 l0_;
    xe2::NemotronHConfig cfg_;
    int max_seq_ = 128;
    int next_pos_ = 0;
    int verify_m_ = 0;
    std::vector<FakeLayer> layers_;
    std::vector<std::vector<uint8_t>> conv_backing;
    std::vector<std::vector<uint8_t>> ssm_backing;

    int next_pos() const { return next_pos_; }
    void set_next_pos(int p) { next_pos_ = p; }
};

// The rule of NemotronHDFlashDrafter::rewind_to (src/nemotron_h_dflash.cpp), without the GPU: the context ends at
// ctx_pos and may only shrink.
struct FakeDrafter {
    int ctx_pos_ = 0;
    void rewind_to(int pos) {
        if (pos < 0 || pos > ctx_pos_) throw std::runtime_error("rewind beyond the context");
        ctx_pos_ = pos;
    }
};

FakeEngine make_engine() {
    FakeEngine e;
    e.cfg_.mamba_num_heads = 2;
    e.cfg_.mamba_head_dim = 2;
    e.cfg_.mamba_n_groups = 1;
    e.cfg_.ssm_state_size = 2;
    e.cfg_.conv_kernel = 3;
    e.cfg_.layers = {xe2::NemotronHLayer::Mamba, xe2::NemotronHLayer::Attention, xe2::NemotronHLayer::Mamba};
    const size_t cs = xe2::NemotronHPrefixAccess::conv_bytes(e);
    const size_t ss = xe2::NemotronHPrefixAccess::ssm_bytes(e);
    e.conv_backing.assign(2, std::vector<uint8_t>(cs));
    e.ssm_backing.assign(2, std::vector<uint8_t>(ss));
    int mamba = 0;
    for (size_t i = 0; i < e.cfg_.layers.size(); ++i) {
        FakeLayer l;
        l.type = e.cfg_.layers[i];
        if (l.type == xe2::NemotronHLayer::Mamba) {
            for (size_t k = 0; k < cs; ++k) e.conv_backing[(size_t)mamba][k] = (uint8_t)(0x10 + mamba * 0x20 + k);
            for (size_t k = 0; k < ss; ++k) e.ssm_backing[(size_t)mamba][k] = (uint8_t)(0x80 + mamba * 0x20 + k);
            l.conv_state = e.conv_backing[(size_t)mamba].data();
            l.ssm_state = e.ssm_backing[(size_t)mamba].data();
            ++mamba;
        }
        e.layers_.push_back(l);
    }
    return e;
}

std::vector<int> toks(int n, int base = 1000) {
    std::vector<int> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = base + i;
    return v;
}

} // namespace

int main() {
    using Access = xe2::NemotronHPrefixAccess;
    auto e = make_engine();
    const size_t cs = Access::conv_bytes(e);
    const size_t ss = Access::ssm_bytes(e);
    check(cs == 32 && ss == 32 && Access::bytes(e) == 128,
          "snapshot bytes use nm * ((conv_kernel-1)*conv_dim*2 + inner*state*4)");

    // Capture: exact position and layout (all conv states in layer order, then all SSM states).
    e.next_pos_ = 12;
    auto snap = Access::capture_prefix_snapshot(e, 12);
    check(snap && snap->size() == Access::bytes(e), "capture returns one correctly sized snapshot");
    check(e.l0_.d2h_calls == 4 && e.l0_.syncs == 1, "capture uses four host copies and exactly one sync");
    bool layout = true;
    for (int layer = 0; layer < 2; ++layer) {
        layout &= std::memcmp(snap->data() + (size_t)layer * cs, e.conv_backing[(size_t)layer].data(), cs) == 0;
        layout &= std::memcmp(snap->data() + 2 * cs + (size_t)layer * ss, e.ssm_backing[(size_t)layer].data(), ss) == 0;
    }
    check(layout, "capture layout is conv(layer0..n), then ssm(layer0..n); non-Mamba skipped");

    // Capture validation.
    check(throws([&] { (void)Access::capture_prefix_snapshot(e, 11); }), "capture rejects a position other than next_pos");
    check(throws([&] { (void)Access::capture_prefix_snapshot(e, 0); }), "capture rejects position zero");
    e.verify_m_ = 2;
    check(throws([&] { (void)Access::capture_prefix_snapshot(e, 12); }), "capture rejects a pending verify");
    e.verify_m_ = 0;

    // Restore copies every conv first, then every ssm, uses one synchronization, then updates position.
    for (auto& v : e.conv_backing) std::fill(v.begin(), v.end(), 0);
    for (auto& v : e.ssm_backing) std::fill(v.begin(), v.end(), 0);
    e.next_pos_ = 40;
    e.l0_.syncs = 0;
    e.l0_.h2d_calls = 0;
    Access::restore_prefix_snapshot(e, 12, snap);
    bool restored = true;
    for (int layer = 0; layer < 2; ++layer) {
        restored &= std::memcmp(snap->data() + (size_t)layer * cs, e.conv_backing[(size_t)layer].data(), cs) == 0;
        restored &= std::memcmp(snap->data() + 2 * cs + (size_t)layer * ss, e.ssm_backing[(size_t)layer].data(), ss) == 0;
    }
    check(restored, "restore writes the exact conv/ssm bytes back");
    check(e.l0_.h2d_calls == 4 && e.l0_.syncs == 1 && e.next_pos_ == 12,
          "restore uses four layer copies, exactly one sync, then sets next_pos");

    // Failed sync is fail-closed: next_pos is not moved.
    e.next_pos_ = 40;
    e.l0_.fail_sync = true;
    const int before_syncs = e.l0_.syncs;
    check(throws([&] { Access::restore_prefix_snapshot(e, 12, snap); }) && e.next_pos_ == 40 &&
              e.l0_.syncs > before_syncs && e.l0_.dma_fault_poisoned_,
          "failed restore sync does not update position and unwinds DMA fail-closed");
    e.l0_.fail_sync = false;

    // Malformed snapshots and invalid states are rejected before copies.
    e.l0_.h2d_calls = 0;
    check(throws([&] { Access::restore_prefix_snapshot(e, 12, {}); }), "restore rejects null snapshot");
    auto short_snap = std::make_shared<std::vector<uint8_t>>(snap->size() - 1);
    check(throws([&] { Access::restore_prefix_snapshot(e, 12, short_snap); }), "restore rejects malformed size");
    check(throws([&] { Access::restore_prefix_snapshot(e, 41, snap); }), "restore rejects a future position");
    check(throws([&] { Access::restore_prefix_snapshot(e, 0, snap); }), "restore rejects position zero");
    e.verify_m_ = 1;
    check(throws([&] { Access::restore_prefix_snapshot(e, 12, snap); }), "restore rejects a pending verify");
    e.verify_m_ = 0;
    const void* saved = e.layers_[0].conv_state;
    e.layers_[0].conv_state = nullptr;
    check(throws([&] { Access::restore_prefix_snapshot(e, 12, snap); }), "restore rejects missing recurrent pointers");
    e.layers_[0].conv_state = const_cast<void*>(saved);
    check(e.l0_.h2d_calls == 0, "validation failures happen before any device copy");

    // Real lineage-cache branch behavior with these snapshots: miss, checkpoint, snapshot hit/truncation,
    // and live continuation.
    xe2::NemotronHCache cache(true, 1 << 20, 4);
    const auto p1 = toks(64);
    xe2::NemotronHSnapshot out;
    auto m0 = cache.match_and_prepare(p1, false, &out);
    check(m0.kind == xe2::NemotronHCache::MatchKind::Miss && m0.miss_reason == "empty",
          "real cache first request misses empty lineage");
    const auto pfx32 = std::vector<int>(p1.begin(), p1.begin() + 32);
    check(cache.record_checkpoint(pfx32, false, Access::bytes(e), snap), "system boundary checkpoint records");
    const auto pfx63 = std::vector<int>(p1.begin(), p1.begin() + 63);
    check(cache.record_checkpoint(pfx63, false, Access::bytes(e), snap), "prompt-end checkpoint records");
    auto live = p1;
    live.push_back(2001);
    live.push_back(2002);
    cache.set_live(live, false);
    auto continued = live;
    continued.push_back(2003);
    auto ml = cache.match_and_prepare(continued, false, &out);
    check(ml.kind == xe2::NemotronHCache::MatchKind::Live && ml.matched_len == (int)live.size(),
          "real cache extends live consumed history");
    auto diverged = pfx32;
    diverged.push_back(9999);
    auto ms = cache.match_and_prepare(diverged, false, &out);
    check(ms.kind == xe2::NemotronHCache::MatchKind::Snapshot && ms.matched_len == 32 && out == snap &&
              cache.num_checkpoints() == 1,
          "real cache snapshot hit truncates overwritten deeper lineage");

    // DFlash lineage protocol (restore_for_dflash): a fake drafter tracks the context the real one would hold.
    {
        xe2::NemotronHCache sc(true, 1 << 20, 4);  // a fresh lineage: every checkpoint flag is set by this block
        FakeDrafter dr;
        // First DFlash request: nothing to reuse; the drafter's context restarts at 0.
        dr.ctx_pos_ = 0;
        auto m0 = Access::restore_for_dflash(e, dr, sc, p1);
        check(m0.kind == xe2::NemotronHCache::MatchKind::Miss && m0.cached_tokens == 0 && m0.miss_reason == "empty" && dr.ctx_pos_ == 0,
              "dflash: the first request misses empty and the drafter starts at 0");
        // Its lineage: a has_spec checkpoint at 32, live history = p1 + 2 generated tokens, drafter context at its end.
        check(sc.record_checkpoint(pfx32, true, Access::bytes(e), snap), "dflash: system boundary checkpoint records (has_spec)");
        auto live1 = p1;
        live1.push_back(2001);
        live1.push_back(2002);
        sc.set_live(live1, true);
        const int live_len = (int)live1.size();
        e.next_pos_ = live_len;
        dr.ctx_pos_ = live_len;
        auto cont = live1;
        cont.push_back(2003);
        e.l0_.h2d_calls = 0;
        auto ml = Access::restore_for_dflash(e, dr, sc, cont);
        check(ml.kind == xe2::NemotronHCache::MatchKind::Live && ml.cached_tokens == live_len && dr.ctx_pos_ == live_len &&
                  e.l0_.h2d_calls == 0,
              "dflash: a continuing request is live, with no restore and the drafter already in place");
        // A divergent request: the has_spec checkpoint restores target and drafter to the same position.
        auto diverged = pfx32;
        diverged.push_back(9999);
        e.next_pos_ = live_len;
        dr.ctx_pos_ = live_len;
        e.l0_.h2d_calls = 0;
        auto ms = Access::restore_for_dflash(e, dr, sc, diverged);
        bool restored32 = e.next_pos_ == 32 && dr.ctx_pos_ == 32 && e.l0_.h2d_calls == 4;
        for (int layer = 0; layer < 2; ++layer) {
            restored32 &= std::memcmp(snap->data() + (size_t)layer * cs, e.conv_backing[(size_t)layer].data(), cs) == 0;
        }
        check(ms.kind == xe2::NemotronHCache::MatchKind::Snapshot && ms.cached_tokens == 32 && restored32,
              "dflash: a divergent request restores the Mamba state and rewinds the drafter to the has_spec checkpoint");
        // A serial request continues the live DFlash lineage and marks it has_spec = false (run_llama_session); it may
        // record serial checkpoints, here at 40.
        sc.set_live(live1, true);
        e.next_pos_ = live_len;
        dr.ctx_pos_ = live_len;
        xe2::NemotronHSnapshot out2;
        const auto mser = sc.match_and_prepare(cont, false, &out2);  // the serial session needs no drafter lineage
        auto live2 = cont;
        live2.push_back(2004);
        sc.set_live(live2, false);
        const auto pfx40 = std::vector<int>(live2.begin(), live2.begin() + 40);
        check(mser.kind == xe2::NemotronHCache::MatchKind::Live && sc.record_checkpoint(pfx40, false, Access::bytes(e), snap),
              "serial: the serial turn continues the live lineage and records a serial checkpoint above the has_spec one");
        // A DFlash request continuing the serial lineage: never live (has_spec false), and the serial checkpoint at 40
        // is skipped for the has_spec one at 32, where the drafter's context is still valid.
        dr.ctx_pos_ = 66;  // the drafter still holds the DFlash lineage (64 tokens) and nothing of the serial turn
        auto next = live2;
        next.push_back(2005);
        auto md = Access::restore_for_dflash(e, dr, sc, next);
        check(md.kind == xe2::NemotronHCache::MatchKind::Snapshot && md.cached_tokens == 32 && e.next_pos_ == 32 && dr.ctx_pos_ == 32,
              "dflash: after a serial turn the request continues the has_spec checkpoint, not the serial lineage");
        // Fail closed: the match lies beyond the drafter's context, or the engine is not where a live match expects it.
        dr.ctx_pos_ = 31;
        e.l0_.h2d_calls = 0;
        check(throws([&] { (void)Access::restore_for_dflash(e, dr, sc, diverged); }) && dr.ctx_pos_ == 31 &&
                  e.next_pos_ == 32 && e.l0_.h2d_calls == 0,
              "dflash: a match beyond the drafter's context throws before the target or the drafter moves");
        sc.clear();
        sc.set_live(live1, true);
        dr.ctx_pos_ = live_len;
        e.next_pos_ = live_len - 1;
        check(throws([&] { (void)Access::restore_for_dflash(e, dr, sc, cont); }),
              "dflash: a live match at a stale engine position throws");
    }

    std::printf("%d passed, %d failed\n", passes, failures);
    return failures == 0 ? 0 : 1;
}
