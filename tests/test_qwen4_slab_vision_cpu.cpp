// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the host-only vision/mRoPE slab planning helpers
// (src/qwen4_slab_vision.hpp):
//   1. slab vision residency guard (ram required, vram fails closed).
//   2. baseline-only vs slab MOE reserve split math.
//   3. image-key equality/coverage and live-suffix vision eligibility.
//   4. previous-group mRoPE coordinate selection for the indexer pool pointer.

#include "qwen4_slab_vision.hpp"
#include "qwen4_vision.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace xe2;

namespace {
int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

template <class F>
bool throws_containing(F&& f, const std::string& needle) {
    try { f(); } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

Qwen4ImageKey make_key(uint8_t digest, int pos, int tokens, int gh, int gw) {
    Qwen4ImageKey k;
    k.digest.fill(0);
    k.digest[0] = digest;
    k.prompt_pos = pos;
    k.num_tokens = tokens;
    k.grid_h = gh;
    k.grid_w = gw;
    return k;
}

void test_residency_and_reserve() {
    const Qwen4VisionConfig cfg;
    CHECK(q4_slab_vision_residency_error(false, VisionWeightResidency::Device).empty());
    CHECK(q4_slab_vision_residency_error(false, VisionWeightResidency::HostRam).empty());
    CHECK(q4_slab_vision_residency_error(true, VisionWeightResidency::HostRam).empty());
    const std::string err = q4_slab_vision_residency_error(true, VisionWeightResidency::Device);
    CHECK(err.find("--vision-residency ram") != std::string::npos);
    CHECK(err.find("--no-vision") != std::string::npos);
    CHECK(vision::vision_transient_vram_bytes(cfg) == 650117120ULL);
    CHECK(vision::vision_vram_reserve_bytes(cfg, VisionWeightResidency::HostRam) == 650117120ULL);

    const uint64_t base = 2ULL << 30;
    const uint64_t vis = 650117120ULL;
    CHECK(q4_slab_vision_strip_main_moe_reserve(base + vis, vis, true) == base);
    CHECK(q4_slab_vision_strip_main_moe_reserve(base, vis, false) == base);
    CHECK(q4_slab_vision_strip_main_moe_reserve(base, 0, true) == base);
    CHECK(throws_containing([&] { (void)q4_slab_vision_strip_main_moe_reserve(vis - 1, vis, true); },
                            "underflow"));
    CHECK(q4_slab_vision_engine_moe_reserve(base, vis, /*slab_engine=*/false) == base + vis);
    CHECK(q4_slab_vision_engine_moe_reserve(base, vis, /*slab_engine=*/true) == base);
    CHECK(q4_slab_vision_engine_moe_reserve(base, 0, false) == base);
    CHECK(throws_containing([] {
        (void)q4_slab_vision_engine_moe_reserve(UINT64_MAX - 4, 16, /*slab_engine=*/false);
    }, "overflow"));
}

void test_image_keys_and_live_suffix() {
    const Qwen4ImageKey k1 = make_key(1, 10, 4, 4, 4);
    const Qwen4ImageKey k2 = make_key(2, 20, 6, 4, 6);
    const std::vector<Qwen4ImageKey> two = {k1, k2};
    Qwen4ImageKey k1b = k1;
    k1b.grid_h = 6;
    Qwen4ImageKey k1c = k1;
    k1c.digest[0] = 7;
    Qwen4ImageKey k1d = k1;
    k1d.prompt_pos = 11;

    CHECK(q4_slab_vision_keys_equal(two, two));
    CHECK(!q4_slab_vision_keys_equal(std::span<const Qwen4ImageKey>(two).first(1),
                                     std::span<const Qwen4ImageKey>(two)));
    CHECK(!q4_slab_vision_keys_equal(std::span<const Qwen4ImageKey>(&k1, 1),
                                     std::span<const Qwen4ImageKey>(&k1b, 1)));
    CHECK(!q4_slab_vision_keys_equal(std::span<const Qwen4ImageKey>(&k1, 1),
                                     std::span<const Qwen4ImageKey>(&k1c, 1)));
    CHECK(!q4_slab_vision_keys_equal(std::span<const Qwen4ImageKey>(&k1, 1),
                                     std::span<const Qwen4ImageKey>(&k1d, 1)));

    CHECK(q4_slab_vision_images_covered({}, 0));
    CHECK(q4_slab_vision_images_covered(two, 26));
    CHECK(q4_slab_vision_images_covered(two, 100));
    CHECK(!q4_slab_vision_images_covered(two, 25));
    CHECK(!q4_slab_vision_images_covered(two, -1));
    const Qwen4ImageKey bad_pos = make_key(3, -1, 4, 4, 4);
    const Qwen4ImageKey bad_num = make_key(4, 0, 0, 4, 4);
    CHECK(!q4_slab_vision_images_covered(std::span<const Qwen4ImageKey>(&bad_pos, 1), 100));
    CHECK(!q4_slab_vision_images_covered(std::span<const Qwen4ImageKey>(&bad_num, 1), 100));

    const std::vector<Qwen4ImageKey> empty;
    // Text-only state + text-only request: live suffix allowed.
    CHECK(q4_slab_vision_live_suffix_eligible(true, false, empty, false, empty, 2048));
    // Vision request on a text-only state: baseline prefill with new vision context.
    CHECK(!q4_slab_vision_live_suffix_eligible(true, false, empty, true, two, 2048));
    // Inconsistent active keys without active_vision_valid: reject.
    CHECK(!q4_slab_vision_live_suffix_eligible(true, false, two, false, empty, 2048));
    // Vision state + matching image keys fully covered by live prefix: allowed.
    CHECK(q4_slab_vision_live_suffix_eligible(true, true, two, true, two, 26));
    CHECK(q4_slab_vision_live_suffix_eligible(true, true, two, true, two, 2048));
    // Text-only continuation of active vision state (no new images): allowed only while all
    // active image spans lie within the live prefix.
    CHECK(q4_slab_vision_live_suffix_eligible(true, true, two, false, empty, 26));
    CHECK(q4_slab_vision_live_suffix_eligible(true, true, two, false, empty, 2048));
    CHECK(!q4_slab_vision_live_suffix_eligible(true, true, two, false, empty, 25));
    // Image end beyond live prefix: reject (do not use slab M=1 suffix).
    CHECK(!q4_slab_vision_live_suffix_eligible(true, true, two, true, two, 25));
    // Changed image digest/grid/prompt position/count: reject.
    const std::vector<Qwen4ImageKey> digest_changed = {k1c, k2};
    const std::vector<Qwen4ImageKey> grid_changed = {k1b, k2};
    const std::vector<Qwen4ImageKey> pos_changed = {k1d, k2};
    const std::vector<Qwen4ImageKey> count_changed = {k1};
    CHECK(!q4_slab_vision_live_suffix_eligible(true, true, two, true, digest_changed, 2048));
    CHECK(!q4_slab_vision_live_suffix_eligible(true, true, two, true, grid_changed, 2048));
    CHECK(!q4_slab_vision_live_suffix_eligible(true, true, two, true, pos_changed, 2048));
    CHECK(!q4_slab_vision_live_suffix_eligible(true, true, two, true, count_changed, 2048));
    // Active vision state must carry keys.
    CHECK(!q4_slab_vision_live_suffix_eligible(true, true, empty, true, empty, 2048));
    // No strict token prefix or no live prefix: reject.
    CHECK(!q4_slab_vision_live_suffix_eligible(false, true, two, true, two, 2048));
    CHECK(!q4_slab_vision_live_suffix_eligible(true, true, two, true, two, 0));
    CHECK(!q4_slab_vision_live_suffix_eligible(true, false, empty, false, empty, 0));
}

void test_mrope_prev_coords() {
    Qwen4VisionContext ctx;
    ctx.pos_t = {0, 1, 2, 3, 3, 3, 4, 5, 6, 7};
    ctx.pos_h = {0, 1, 2, 3, 3, 4, 4, 5, 6, 7};
    ctx.pos_w = {0, 1, 2, 3, 4, 3, 4, 5, 6, 7};
    ctx.mrope_delta = -2;
    ctx.rotary_tail = ctx.decode_tail(); // len 10 -> tail group starts at 8
    CHECK(ctx.rotary_tail.pos == 8);
    CHECK(q4_slab_mrope_pool_prev_pos(5) == 4);
    CHECK(q4_slab_mrope_pool_prev_pos(0) == 0);
    CHECK(q4_slab_mrope_pool_prev_pos(2051) == 2048);
    const auto p5 = q4_slab_mrope_pool_prev_coords(ctx, 5);
    CHECK((p5 == std::array<int, 3>{ctx.pos_t[4], ctx.pos_h[4], ctx.pos_w[4]}));
    CHECK((p5 == std::array<int, 3>{3, 3, 4}));
    const auto p11 = q4_slab_mrope_pool_prev_coords(ctx, 11);
    CHECK((p11 == std::array<int, 3>{ctx.pos_t[8], ctx.pos_h[8], ctx.pos_w[8]}));
    const auto p13 = q4_slab_mrope_pool_prev_coords(ctx, 13); // pos 12 beyond prompt -> shifted text
    CHECK((p13 == std::array<int, 3>{10, 10, 10}));
    CHECK(throws_containing([] { (void)q4_slab_mrope_pool_prev_pos(-1); }, "non-negative"));

    // Text-only continuation extends stored vision context coordinates from the decode tail.
    ctx.spans.push_back({4, 3, reinterpret_cast<const uint16_t*>(0x1234)});
    Qwen4VisionContext ext = q4_slab_vision_extend_context(ctx, 13);
    CHECK(ext.pos_t.size() == 13 && ext.pos_h.size() == 13 && ext.pos_w.size() == 13);
    CHECK(std::equal(ext.pos_t.begin(), ext.pos_t.begin() + 10, ctx.pos_t.begin()));
    CHECK(ext.pos_t[10] == 8 && ext.pos_h[10] == 8 && ext.pos_w[10] == 8);
    CHECK(ext.pos_t[11] == 9 && ext.pos_t[12] == 10);
    CHECK(ext.mrope_delta == ctx.mrope_delta);
    CHECK(ext.spans.size() == 1 && ext.spans[0].prompt_pos == 4 && ext.spans[0].num_tokens == 3);
    CHECK(ext.spans[0].embeds_bf16 == nullptr);
    CHECK(ext.rotary_tail.pos == -1);
    const auto ext_tail = ext.decode_tail();
    CHECK(ext_tail.pos == 12 &&
          (ext_tail.position(12, ext.mrope_delta) == std::array<int, 3>{10, 10, 10}));
    const Qwen4VisionContext same = q4_slab_vision_extend_context(ctx, 10);
    CHECK(same.pos_t == ctx.pos_t && same.pos_h == ctx.pos_h && same.pos_w == ctx.pos_w);
    CHECK(throws_containing([&] { (void)q4_slab_vision_extend_context(ctx, 9); }, "shorter"));
}

void test_vision_cache_eligibility_helpers() {
    const Qwen4ImageKey k1 = make_key(1, 10, 4, 4, 4);
    const Qwen4ImageKey k2 = make_key(2, 40, 6, 4, 6);
    const std::vector<Qwen4ImageKey> two = {k1, k2};
    const std::vector<Qwen4ImageKey> one = {k1};
    Qwen4ImageKey k1_zero = k1;
    k1_zero.grid_h = 0;

    CHECK(q4_slab_vision_cache_exact_eligible(two, two, 100));
    CHECK(q4_slab_vision_cache_exact_eligible(two, two, 46));
    CHECK(!q4_slab_vision_cache_exact_eligible(two, two, 45));
    CHECK(!q4_slab_vision_cache_exact_eligible(two, one, 100));
    CHECK(!q4_slab_vision_cache_exact_eligible(two, two, 0));
    CHECK(!q4_slab_vision_cache_exact_eligible({}, {}, 100));
    CHECK(!q4_slab_vision_cache_exact_eligible(one, two, 100));

    // Prefix: all request images must be identical to candidate images and contained in prefix.
    const std::vector<Qwen4ImageKey> changed_pos = {k1, make_key(2, 41, 6, 4, 6)};
    const std::vector<Qwen4ImageKey> changed_digest = {k1, make_key(3, 40, 6, 4, 6)};
    const std::vector<Qwen4ImageKey> swapped = {make_key(2, 10, 4, 4, 4), make_key(1, 40, 6, 4, 6)};
    const std::vector<Qwen4ImageKey> after_prefix = {k1, k2, make_key(4, 120, 4, 4, 4)};
    CHECK(q4_slab_vision_cache_prefix_eligible(two, two, 46, 100));
    CHECK(q4_slab_vision_cache_prefix_eligible(two, two, 50, 100));
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, two, 45, 100)); // k2 crosses prefix
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, two, 10, 100)); // k1 crosses prefix
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, two, 100, 100)); // not strict
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, two, 0, 100));
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, changed_pos, 100, 100));
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, changed_digest, 100, 100));
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, swapped, 100, 100));
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, after_prefix, 100, 150)); // new image after prefix
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, {}, 100, 100));
    CHECK(!q4_slab_vision_cache_prefix_eligible({}, two, 100, 100));
    const std::vector<Qwen4ImageKey> zero_grid = {k1_zero};
    CHECK(!q4_slab_vision_cache_prefix_eligible(two, zero_grid, 100, 100));
}

} // namespace

int main() {
    test_residency_and_reserve();
    test_image_keys_and_live_suffix();
    test_mrope_prev_coords();
    test_vision_cache_eligibility_helpers();
    std::printf("test_qwen4_slab_vision_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
