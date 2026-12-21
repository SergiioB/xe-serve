// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "media/media_registry.hpp"
#include "media/media_residency.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failed; \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
    } \
} while (0)

template <typename Fn>
bool expect_throws(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void test_registry_defaults_and_validation() {
    auto reg = xe2::media::MediaRegistry::with_defaults();
    CHECK(reg.profiles().size() == 3, "3 default image profiles registered");
    CHECK(reg.find("ideogram-4.6-dev") != nullptr, "ideogram profile present");
    CHECK(reg.find("flux3-klein") != nullptr, "flux3 profile present");
    CHECK(reg.find("anima-turbo-1.2b") != nullptr, "anima profile present");

    xe2::media::MediaRequestSpec ok;
    ok.model_id = "ideogram-4.6-dev";
    ok.prompt = "a watercolor of Venice at dusk";
    ok.width = 1152;
    ok.height = 768;
    ok.reference_count = 2;
    ok.is_edit = true;
    ok.has_native_layout = true;
    reg.validate_request(ok);

    CHECK(expect_throws([&] {
        auto bad = ok;
        bad.model_id = "unknown-model";
        reg.validate_request(bad);
    }), "reject unknown model profile");

    CHECK(expect_throws([&] {
        auto bad = ok;
        bad.width = 1153;
        reg.validate_request(bad);
    }), "reject non-multiple-of-16 width");

    CHECK(expect_throws([&] {
        auto bad = ok;
        bad.model_id = "anima-turbo-1.2b";
        bad.is_edit = true;
        reg.validate_request(bad);
    }), "reject edits on Anima");

    CHECK(expect_throws([&] {
        auto bad = ok;
        bad.model_id = "flux3-klein";
        bad.has_native_layout = true;
        reg.validate_request(bad);
    }), "reject native layout on FLUX.3");

    // Extensibility check: Phase 2 video profile registers cleanly on the same trait.
    reg.register_profile(xe2::media::MediaModelProfile{
        .id = "wan-2.2-video",
        .label = "Wan 2.2 Video",
        .kind = xe2::media::MediaKind::Video,
        .max_width = 1280,
        .max_height = 720,
        .dim_multiple = 16,
        .max_references = 1,
        .max_frames = 81,
        .default_steps = 30,
        .supports_edits = false,
        .layout = xe2::media::LayoutCapability::None,
    });
    xe2::media::MediaRequestSpec vid;
    vid.model_id = "wan-2.2-video";
    vid.prompt = "camera pans across a misty fjord";
    vid.width = 1280;
    vid.height = 720;
    vid.frames = 81;
    reg.validate_request(vid);
    CHECK(expect_throws([&] {
        auto bad = vid;
        bad.frames = 82;
        reg.validate_request(bad);
    }), "reject frames > max_frames");
}

void test_shared_and_dedicated_residency() {
    // 1. Shared single GPU (device 0 for both LLM and Media)
    xe2::media::MediaResidencyManager shared(0, 0);
    CHECK(shared.shared_gpu(), "same device is shared_gpu");
    shared.activate_llm();
    CHECK(shared.llm_resident() && !shared.media_resident(), "LLM active");
    shared.activate_media("flux3-klein");
    CHECK(!shared.llm_resident() && shared.media_resident() && shared.active_media_id() == "flux3-klein",
          "activating media evicts LLM on shared GPU");
    shared.activate_media("flux3-klein");
    CHECK(shared.stats().media_loads == 1, "idempotent media activate skips reload");
    shared.activate_media("ideogram-4.6-dev");
    CHECK(shared.stats().media_loads == 2 && shared.stats().media_unloads == 1,
          "switching media model unloads previous model first");
    shared.activate_llm();
    CHECK(shared.llm_resident() && !shared.media_resident() && shared.stats().llm_loads == 2,
          "returning to LLM evicts media and reloads LLM");
    shared.sleep_all();
    CHECK(!shared.llm_resident() && !shared.media_resident() && shared.stats().sleeps == 1,
          "sleep_all frees all resident slots");

    // 2. Dedicated multi-GPU (LLM on GPU 0, Media on GPU 1)
    xe2::media::MediaResidencyManager dual(0, 1);
    CHECK(!dual.shared_gpu(), "different devices are non-shared");
    dual.activate_llm();
    dual.activate_media("flux3-klein");
    CHECK(dual.llm_resident() && dual.media_resident(), "both LLM and Media stay resident on 2x GPU");
    CHECK(dual.stats().llm_unloads == 0 && dual.stats().media_unloads == 0, "zero swaps on 2x GPU");
}

}  // namespace

int main() {
    test_registry_defaults_and_validation();
    test_shared_and_dedicated_residency();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_media_residency_cpu: %d/%d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("test_media_residency_cpu: %d/%d checks passed\n", g_checks, g_checks);
    return 0;
}
