// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks of the Mistral 5 / NemoChonk Pixtral vision path: mistral-common image geometry and token
// layout, Tekken chat rendering of image parts, prompt alignment (fail-closed), prefix-cache keys, RoPE tables,
// OpenCV-compatible cubic resize and patchify.

#include "nemochonk_vision_cpu.hpp"
#include "tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (...) {
        return true;
    }
    return false;
}

std::string b64_encode(const std::string& raw) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < raw.size(); i += 3) {
        uint32_t v = ((uint32_t)(unsigned char)raw[i]) << 16;
        if (i + 1 < raw.size()) v |= ((uint32_t)(unsigned char)raw[i + 1]) << 8;
        if (i + 2 < raw.size()) v |= (uint32_t)(unsigned char)raw[i + 2];
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(i + 1 < raw.size() ? kTab[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < raw.size() ? kTab[v & 63] : '=');
    }
    return out;
}

// Minimal Tekken v15 checkpoint dir: tekken.json with the image specials + params.json with a vision_encoder.
std::filesystem::path write_fixture() {
    auto dir = std::filesystem::temp_directory_path() / "xe_nemochonk_vision_test";
    std::filesystem::create_directories(dir);
    {
        std::ofstream ofs(dir / "tekken.json", std::ios::binary);
        ofs << R"({
  "config": {
    "pattern": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "num_vocab_tokens": 1256,
    "default_vocab_size": 1256,
    "default_num_special_tokens": 1000,
    "version": "v15"
  },
  "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
  "special_tokens": [
    {"rank": 0, "token_str": "<unk>", "is_control": true},
    {"rank": 1, "token_str": "<s>", "is_control": true},
    {"rank": 2, "token_str": "</s>", "is_control": true},
    {"rank": 3, "token_str": "[INST]", "is_control": true},
    {"rank": 4, "token_str": "[/INST]", "is_control": true},
    {"rank": 10, "token_str": "[IMG]", "is_control": true},
    {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
    {"rank": 13, "token_str": "[IMG_END]", "is_control": true},
    {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
    {"rank": 34, "token_str": "[THINK]", "is_control": false},
    {"rank": 35, "token_str": "[/THINK]", "is_control": false}
  ],
  "vocab": [
)";
        for (int b = 0; b < 256; ++b) {
            ofs << "    {\"rank\": " << b << ", \"token_bytes\": \"" << b64_encode(std::string(1, (char)b))
                << "\", \"token_str\": null}" << (b + 1 < 256 ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }
    {
        std::ofstream ofs(dir / "params.json", std::ios::binary);
        ofs << R"({"dim": 3072, "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12,
  "image_end_token_id": 13, "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
  "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3,
  "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
  "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true}})";
    }
    return dir;
}

} // namespace

int main() {
    using namespace xe2;
    const auto dir = write_fixture();
    const NcVisionConfig c = NcVisionConfig::from_dir(dir.string());
    check(c.head_dim() == 128 && c.pad_patch_k() == 608 && c.token_px() == 28, "config geometry");
    check(c.text_dim == 3072 && c.pre_mm_projector_norm && c.gelu_tanh, "config flags");
    check(c.max_patches() == 110 * 110, "max patches");

    // mistral-common _image_to_num_tokens: (w - 1) // 28 + 1, downscale by max(w, h) / 1540 with Python round().
    check(ncv::image_token_grid(100, 75, c) == std::make_pair(4, 3), "grid 100x75");
    check(ncv::image_token_grid(28, 28, c) == std::make_pair(1, 1), "grid 28x28");
    check(ncv::image_token_grid(29, 1, c) == std::make_pair(2, 1), "grid 29x1");
    check(ncv::image_token_grid(1540, 1540, c) == std::make_pair(55, 55), "grid max");
    check(ncv::image_token_grid(3080, 1000, c) == std::make_pair(55, 18), "grid downscale (500 -> 18 rows)");
    check(ncv::image_token_grid(4000, 10, c) == std::make_pair(55, 1), "grid extreme aspect keeps >= 1 px");

    // Token layout: ([IMG] x cols + [IMG_BREAK]) x rows, last [IMG_BREAK] -> [IMG_END].
    const auto t = ncv::image_tokens(3, 2, c);
    const std::vector<int32_t> want_t = {10, 10, 10, 12, 10, 10, 10, 13};
    check(t == want_t, "image token layout");

    // Tekken chat rendering of an image part keeps request order inside [INST].
    {
        Tokenizer tok;
        check(tok.load(dir.string()), "load tekken fixture");
        ChatMessage m;
        m.role = "user";
        m.content = "AB";
        m.parts.push_back({ChatContentPart::Kind::Text, "A", 0});
        m.parts.push_back({ChatContentPart::Kind::Image, "", 6, 3});
        m.parts.push_back({ChatContentPart::Kind::Text, "B", 0});
        ChatTemplateOptions opt;
        opt.add_generation_prompt = true;
        opt.enable_thinking = true;
        const auto ids = tok.encode_chat("nemochonk", {m}, opt);
        // <s> [INST] 'A' [IMG]x3 [IMG_BREAK] [IMG]x3 [IMG_END] 'B' [/INST]
        const std::vector<int32_t> want = {1, 3, 1000 + 'A', 10, 10, 10, 12, 10, 10, 10, 13, 1000 + 'B', 4};
        check(ids == want, "nemochonk image chat render");
        if (ids != want) {
            for (int32_t i : ids) std::fprintf(stderr, "%d ", i);
            std::fprintf(stderr, "\n");
        }
        // A malformed grid fails closed.
        ChatMessage bad = m;
        bad.parts[1].image_cols = 4; // 6 % 4 != 0
        check(throws([&] { tok.encode_chat("nemochonk", {bad}, opt); }), "bad image grid throws");
        // Images in a system message are refused.
        ChatMessage sys = m;
        sys.role = "system";
        check(throws([&] { tok.encode_chat("nemochonk", {sys, m}, opt); }), "system image throws");
    }

    // Alignment pairs images with layouts in order and fails closed on any mismatch.
    {
        std::vector<int> prompt = {1, 3, 77};
        auto a = ncv::image_tokens(2, 2, c);
        auto b = ncv::image_tokens(1, 1, c);
        prompt.insert(prompt.end(), a.begin(), a.end());
        prompt.push_back(78);
        prompt.insert(prompt.end(), b.begin(), b.end());
        prompt.push_back(4);
        const auto rows = ncv::align_image_rows(prompt, {{2, 2}, {1, 1}}, c);
        check(rows.size() == 3, "aligned row count");
        check(rows[0].pos == 3 && rows[0].count == 2 && rows[0].image == 0 && rows[0].row == 0, "row 0");
        check(rows[1].pos == 6 && rows[1].row == 1, "row 1 skips [IMG_BREAK]");
        check(rows[2].pos == 10 && rows[2].count == 1 && rows[2].image == 1, "image 1 row");
        check(throws([&] { ncv::align_image_rows(prompt, {{2, 2}}, c); }), "leftover [IMG] throws");
        check(throws([&] { ncv::align_image_rows(prompt, {{2, 2}, {1, 1}, {1, 1}}, c); }), "missing layout throws");
        check(throws([&] { ncv::align_image_rows(prompt, {{1, 4}, {1, 1}}, c); }), "wrong grid throws");

        // Cache keys: same image -> same key; different image -> different key; text positions untouched.
        const auto k1 = ncv::cache_key_prompt(prompt, rows, {111, 222});
        const auto k2 = ncv::cache_key_prompt(prompt, rows, {111, 222});
        const auto k3 = ncv::cache_key_prompt(prompt, rows, {111, 333});
        check(k1 == k2, "cache key deterministic");
        check(k1 != k3, "cache key depends on image hash");
        check(std::equal(k1.begin(), k1.begin() + 10, k3.begin()), "first image prefix shared");
        check(k1[0] == 1 && k1[2] == 77 && k1[5] == 12 && k1[9] == 78, "text and break ids preserved");
        bool neg = true;
        for (const auto& r : rows)
            for (int k = 0; k < r.count; ++k) neg = neg && k1[(size_t)r.pos + k] < 0;
        check(neg, "image positions get negative ids");
    }

    // Pixtral 2D RoPE: first 32 angles use row * f[0::2], last 32 use col * f[1::2].
    {
        std::vector<float> cs, sn;
        ncv::rope_tables(2, 3, 128, 10000.0, cs, sn);
        check(cs.size() == 6 * 64, "rope table size");
        const size_t p = (size_t)1 * 3 + 2; // row 1, col 2
        const double f0 = 1.0, f1 = std::pow(10000.0, -2.0 / 128.0), f2 = std::pow(10000.0, -4.0 / 128.0);
        check(std::fabs(cs[p * 64 + 0] - std::cos(1.0 * f0)) < 1e-6, "rope row angle 0");
        check(std::fabs(sn[p * 64 + 1] - std::sin(1.0 * f2)) < 1e-6, "rope row angle 1");
        check(std::fabs(cs[p * 64 + 32] - std::cos(2.0 * f1)) < 1e-6, "rope col angle 0");
        check(std::fabs(sn[0] - 0.0) < 1e-7, "rope origin");
    }

    // OpenCV INTER_CUBIC: constant images stay constant; 2x upsample of a ramp matches cv2.resize.
    {
        std::vector<float> src(4 * 3 * 3, 7.0f), dst;
        ncv::resize_cubic_hwc3(src.data(), 4, 3, 9, 5, dst);
        bool flat = true;
        for (float v : dst) flat = flat && std::fabs(v - 7.0f) < 1e-4f;
        check(flat, "cubic resize preserves constants");
        std::vector<float> ramp(4 * 1 * 3);
        for (int x = 0; x < 4; ++x)
            for (int ch = 0; ch < 3; ++ch) ramp[x * 3 + ch] = (float)(x * 10);
        ncv::resize_cubic_hwc3(ramp.data(), 4, 1, 8, 1, dst);
        // cv2.resize(np.array([[0,10,20,30]],np.float32),(8,1),interpolation=cv2.INTER_CUBIC)
        const float want[8] = {-1.0546875f, 1.9140625f, 6.6796875f, 12.96875f, 17.03125f, 23.3203125f, 28.0859375f, 31.0546875f};
        bool ok = true;
        for (int x = 0; x < 8; ++x) ok = ok && std::fabs(dst[(size_t)x * 3] - want[x]) < 1e-4f;
        check(ok, "cubic resize matches cv2 on a ramp");
        if (!ok) {
            for (int x = 0; x < 8; ++x) std::fprintf(stderr, "%f ", dst[(size_t)x * 3]);
            std::fprintf(stderr, "\n");
        }
    }

    // RGBA over white (PIL paste) and patchify (k = c * 196 + ky * 14 + kx, CLIP mean/std).
    {
        const uint8_t px[8] = {255, 0, 0, 255, 0, 0, 0, 0}; // opaque red, fully transparent black
        std::vector<float> rgb;
        ncv::rgba_over_white(px, 2, rgb);
        check(rgb[0] == 255 && rgb[1] == 0 && rgb[2] == 0, "opaque pixel kept");
        check(rgb[3] == 255 && rgb[4] == 255 && rgb[5] == 255, "transparent pixel -> white");

        std::vector<float> img(28 * 28 * 3, 255.0f);
        img[(size_t)(14 * 28 + 15) * 3 + 2] = 0.0f; // patch (1, 1), ky = 0, kx = 1, blue channel
        const auto pp = ncv::preprocess_rgb(img, 28, 28, c);
        check(pp.cols == 1 && pp.rows == 1 && pp.gh == 2 && pp.gw == 2, "preprocess grid");
        check(pp.patches_bf16.size() == 4 * 608, "patch buffer size");
        const float white_r = (1.0f - 0.48145466f) / 0.26862954f;
        const float black_b = (0.0f - 0.40821073f) / 0.27577711f;
        check(std::fabs(ncv::bf16_to_f32(pp.patches_bf16[0]) - white_r) < 0.02f, "white red normalized");
        check(std::fabs(ncv::bf16_to_f32(pp.patches_bf16[3 * 608 + 2 * 196 + 0 * 14 + 1]) - black_b) < 0.02f,
              "patch index layout");
        check(pp.patches_bf16[3 * 608 + 600] == 0, "K padding is zero");
    }

    std::filesystem::remove_all(dir);
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_vision_cpu: all checks passed\n");
    return 0;
}
