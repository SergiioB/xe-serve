// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GPU-free pieces of the Mistral 5 / NemoChonk Pixtral vision path (tested in tests/test_nemochonk_vision_cpu.cpp):
//   * NcVisionConfig from params.json "vision_encoder" + tekken.json "image"
//   * mistral-common ImageEncoder geometry (token grid, resize target) and preprocessing
//     (RGBA over white, OpenCV INTER_CUBIC float resize, CLIP mean/std normalization)
//   * patchify for the 14x14 patch conv, Pixtral 2D RoPE tables
//   * [IMG] x cols + [IMG_BREAK] per row, [IMG_END] last, layout and its alignment against a rendered prompt.

#include "json_mini.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

struct NcVisionConfig {
    int hidden_size = 2048;
    int num_hidden_layers = 30;
    int num_attention_heads = 16;
    int intermediate_size = 6144;
    int num_channels = 3;
    int patch_size = 14;
    int spatial_merge_size = 2;
    int max_image_size = 1540;
    double rope_theta = 10000.0;
    float norm_eps = 1e-5f;
    bool pre_mm_projector_norm = true;
    bool gelu_tanh = true;
    int text_dim = 3072;
    int32_t image_token_id = 10;
    int32_t image_break_token_id = 12;
    int32_t image_end_token_id = 13;

    int head_dim() const { return hidden_size / num_attention_heads; }
    int raw_patch_k() const { return num_channels * patch_size * patch_size; }
    int pad_patch_k() const { return (raw_patch_k() + 31) / 32 * 32; }
    int token_px() const { return patch_size * spatial_merge_size; }
    int max_patches() const {
        const int side = (max_image_size + token_px() - 1) / token_px() * spatial_merge_size;
        return side * side;
    }

    static bool read_json(const std::string& path, JsonVal& out) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return JsonParser::try_parse_strict(txt, out) && out.type == JsonVal::Object;
    }

    // True when params.json declares a Pixtral vision_encoder with the patch_merge projector this engine supports.
    static bool declared_in(const std::string& model_dir) {
        JsonVal p;
        if (!read_json(model_dir + "/params.json", p) || !p.has("vision_encoder")) return false;
        const JsonVal& v = p.at("vision_encoder");
        return v.type == JsonVal::Object;
    }

    static NcVisionConfig from_dir(const std::string& model_dir) {
        JsonVal p;
        if (!read_json(model_dir + "/params.json", p)) {
            throw std::runtime_error("NemoChonkVision: missing or malformed params.json in " + model_dir);
        }
        if (!p.has("vision_encoder") || p.at("vision_encoder").type != JsonVal::Object) {
            throw std::runtime_error("NemoChonkVision: params.json has no vision_encoder block");
        }
        const JsonVal& v = p.at("vision_encoder");
        NcVisionConfig c;
        auto gi = [&](const JsonVal& o, const char* k, int def) {
            return o.has(k) && o.at(k).type == JsonVal::Number ? (int)o.at(k).as_int(def) : def;
        };
        auto gb = [&](const JsonVal& o, const char* k, bool def) {
            return o.has(k) && o.at(k).type == JsonVal::Bool ? o.at(k).b : def;
        };
        c.hidden_size = gi(v, "hidden_size", c.hidden_size);
        c.num_hidden_layers = gi(v, "num_hidden_layers", c.num_hidden_layers);
        c.num_attention_heads = gi(v, "num_attention_heads", c.num_attention_heads);
        c.intermediate_size = gi(v, "intermediate_size", c.intermediate_size);
        c.num_channels = gi(v, "num_channels", c.num_channels);
        c.patch_size = gi(v, "patch_size", c.patch_size);
        c.spatial_merge_size = gi(v, "spatial_merge_size", c.spatial_merge_size);
        c.max_image_size = gi(v, "max_image_size", gi(v, "image_size", c.max_image_size));
        if (v.has("rope_theta") && v.at("rope_theta").type == JsonVal::Number) c.rope_theta = v.at("rope_theta").num;
        c.pre_mm_projector_norm = gb(v, "add_pre_mm_projector_layer_norm", false);
        c.gelu_tanh = gb(v, "projector_gelu_tanh_approximate", false);
        c.image_token_id = gi(v, "image_token_id", c.image_token_id);
        c.image_break_token_id = gi(v, "image_break_token_id", c.image_break_token_id);
        c.image_end_token_id = gi(v, "image_end_token_id", c.image_end_token_id);
        c.text_dim = gi(p, "dim", c.text_dim);
        const std::string proj = v.has("mm_projector_id") ? v.at("mm_projector_id").as_str() : "";
        if (proj != "patch_merge") {
            throw std::runtime_error("NemoChonkVision: unsupported mm_projector_id '" + proj + "' (patch_merge only)");
        }
        if (gb(v, "adapter_bias", false)) {
            throw std::runtime_error("NemoChonkVision: adapter_bias=true is not supported");
        }
        // tekken.json "image" (mistral-common ImageConfig) is what the tokenizer uses: it wins when present.
        JsonVal t;
        if (read_json(model_dir + "/tekken.json", t) && t.has("image") && t.at("image").type == JsonVal::Object) {
            const JsonVal& im = t.at("image");
            c.patch_size = gi(im, "image_patch_size", c.patch_size);
            c.max_image_size = gi(im, "max_image_size", c.max_image_size);
            c.spatial_merge_size = gi(im, "spatial_merge_size", c.spatial_merge_size);
        }
        if (c.hidden_size % c.num_attention_heads != 0 || c.head_dim() != 128) {
            throw std::runtime_error("NemoChonkVision: head_dim must be 128 (got hidden " +
                                     std::to_string(c.hidden_size) + " / heads " +
                                     std::to_string(c.num_attention_heads) + ")");
        }
        if (c.spatial_merge_size != 2 || c.num_channels != 3 || c.hidden_size % 32 != 0 ||
            c.intermediate_size % 32 != 0 || c.text_dim % 32 != 0) {
            throw std::runtime_error("NemoChonkVision: unsupported vision geometry");
        }
        return c;
    }
};

namespace ncv {

// mistral-common ImageEncoder._image_to_num_tokens: (cols, rows) of merged image tokens.
// Python round() is half-to-even; std::nearbyint under the default FE_TONEAREST matches it.
inline std::pair<int, int> image_token_grid(int w, int h, const NcVisionConfig& c) {
    if (w <= 0 || h <= 0) throw std::invalid_argument("NemoChonkVision: empty image");
    double wf = w, hf = h;
    const double ratio = std::max(hf / c.max_image_size, wf / c.max_image_size);
    int wi = w, hi = h;
    if (ratio > 1.0) {
        wi = std::max((int)std::nearbyint(wf / ratio), 1);
        hi = std::max((int)std::nearbyint(hf / ratio), 1);
    }
    const int tp = c.token_px();
    return {(wi - 1) / tp + 1, (hi - 1) / tp + 1};
}

// PIL paste of RGBA over an opaque white canvas, then RGB: c' = (c * a + 255 * (255 - a)) / 255 (PIL rounding).
inline void rgba_over_white(const uint8_t* rgba, size_t n_px, std::vector<float>& rgb) {
    rgb.resize(n_px * 3);
    for (size_t i = 0; i < n_px; ++i) {
        const uint32_t a = rgba[i * 4 + 3];
        for (int ch = 0; ch < 3; ++ch) {
            const uint32_t c = rgba[i * 4 + ch];
            uint32_t v = c;
            if (a != 255) {
                // PIL BLEND: tmp = in1 * mask + in2 * (255 - mask) + 128; out = (tmp + (tmp >> 8)) >> 8
                const uint32_t tmp = c * a + 255u * (255u - a) + 128u;
                v = (tmp + (tmp >> 8)) >> 8;
            }
            rgb[i * 3 + ch] = (float)v;
        }
    }
}

// OpenCV cv::resize(INTER_CUBIC) on a float32 HWC image (A = -0.75, half-pixel centers, replicated border).
inline void cubic_coeffs(float x, float* c) {
    const float A = -0.75f;
    c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    c[3] = 1.f - c[0] - c[1] - c[2];
}

inline void resize_cubic_hwc3(const float* src, int sw, int sh, int dw, int dh, std::vector<float>& dst) {
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) throw std::invalid_argument("resize_cubic_hwc3: bad size");
    dst.assign((size_t)dw * dh * 3, 0.0f);
    if (sw == dw && sh == dh) {
        std::memcpy(dst.data(), src, dst.size() * sizeof(float));
        return;
    }
    const double sx_scale = (double)sw / dw, sy_scale = (double)sh / dh;
    std::vector<int> xi((size_t)dw * 4);
    std::vector<float> xc((size_t)dw * 4);
    for (int x = 0; x < dw; ++x) {
        float fx = (float)((x + 0.5) * sx_scale - 0.5);
        const int sx = (int)std::floor(fx);
        fx -= (float)sx;
        cubic_coeffs(fx, &xc[(size_t)x * 4]);
        for (int k = 0; k < 4; ++k) xi[(size_t)x * 4 + k] = std::clamp(sx - 1 + k, 0, sw - 1);
    }
    // Horizontal pass on every source row, then vertical pass.
    std::vector<float> tmp((size_t)dw * sh * 3);
    for (int y = 0; y < sh; ++y) {
        const float* row = src + (size_t)y * sw * 3;
        float* out = tmp.data() + (size_t)y * dw * 3;
        for (int x = 0; x < dw; ++x) {
            const int* ix = &xi[(size_t)x * 4];
            const float* cx = &xc[(size_t)x * 4];
            for (int ch = 0; ch < 3; ++ch) {
                out[x * 3 + ch] = row[ix[0] * 3 + ch] * cx[0] + row[ix[1] * 3 + ch] * cx[1] +
                                  row[ix[2] * 3 + ch] * cx[2] + row[ix[3] * 3 + ch] * cx[3];
            }
        }
    }
    for (int y = 0; y < dh; ++y) {
        float fy = (float)((y + 0.5) * sy_scale - 0.5);
        const int sy = (int)std::floor(fy);
        fy -= (float)sy;
        float cy[4];
        cubic_coeffs(fy, cy);
        const float* r[4];
        for (int k = 0; k < 4; ++k) r[k] = tmp.data() + (size_t)std::clamp(sy - 1 + k, 0, sh - 1) * dw * 3;
        float* out = dst.data() + (size_t)y * dw * 3;
        for (int i = 0; i < dw * 3; ++i) {
            out[i] = r[0][i] * cy[0] + r[1][i] * cy[1] + r[2][i] * cy[2] + r[3][i] * cy[3];
        }
    }
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Preprocessed image: normalized pixels packed as conv patches [gh * gw, pad_k] BF16, k = c * P*P + ky * P + kx.
struct NcPreprocessed {
    int cols = 0, rows = 0; // merged token grid
    int gh = 0, gw = 0;     // patch grid (rows * merge, cols * merge)
    std::vector<uint16_t> patches_bf16;
};

// rgb: float [h, w, 3] in 0..255 (alpha already composited).
inline NcPreprocessed preprocess_rgb(const std::vector<float>& rgb, int w, int h, const NcVisionConfig& c) {
    static const float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static const float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    NcPreprocessed out;
    const auto [cols, rows] = image_token_grid(w, h, c);
    out.cols = cols;
    out.rows = rows;
    out.gw = cols * c.spatial_merge_size;
    out.gh = rows * c.spatial_merge_size;
    const int tw = cols * c.token_px(), th = rows * c.token_px();
    std::vector<float> rs;
    resize_cubic_hwc3(rgb.data(), w, h, tw, th, rs);
    const int P = c.patch_size, K = c.pad_patch_k();
    out.patches_bf16.assign((size_t)out.gh * out.gw * K, 0);
    for (int py = 0; py < out.gh; ++py) {
        for (int px = 0; px < out.gw; ++px) {
            uint16_t* dst = out.patches_bf16.data() + ((size_t)py * out.gw + px) * K;
            for (int ch = 0; ch < 3; ++ch) {
                for (int ky = 0; ky < P; ++ky) {
                    const float* src = rs.data() + ((size_t)(py * P + ky) * tw + (size_t)px * P) * 3 + ch;
                    for (int kx = 0; kx < P; ++kx) {
                        const float v = (src[(size_t)kx * 3] / 255.0f - kMean[ch]) / kStd[ch];
                        dst[ch * P * P + ky * P + kx] = f32_to_bf16(v);
                    }
                }
            }
        }
    }
    return out;
}

// Pixtral precompute_freqs_cis_2d gathered at each patch: angles [gh * gw, head_dim / 2] as cos / sin tables.
inline void rope_tables(int gh, int gw, int head_dim, double theta, std::vector<float>& cos_t, std::vector<float>& sin_t) {
    const int half = head_dim / 2, quarter = head_dim / 4;
    std::vector<float> freqs((size_t)half);
    for (int k = 0; k < half; ++k) freqs[(size_t)k] = (float)(1.0 / std::pow(theta, (2.0 * k) / head_dim));
    cos_t.resize((size_t)gh * gw * half);
    sin_t.resize(cos_t.size());
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            const size_t base = ((size_t)y * gw + x) * half;
            for (int i = 0; i < half; ++i) {
                const float a = (i < quarter) ? (float)y * freqs[(size_t)(2 * i)]
                                              : (float)x * freqs[(size_t)(2 * (i - quarter) + 1)];
                cos_t[base + i] = std::cos(a);
                sin_t[base + i] = std::sin(a);
            }
        }
    }
}

// mistral-common token layout of one image.
inline std::vector<int32_t> image_tokens(int cols, int rows, const NcVisionConfig& c) {
    std::vector<int32_t> t;
    t.reserve((size_t)rows * (cols + 1));
    for (int r = 0; r < rows; ++r) {
        t.insert(t.end(), (size_t)cols, c.image_token_id);
        t.push_back(r + 1 == rows ? c.image_end_token_id : c.image_break_token_id);
    }
    return t;
}

struct NcImageRowSpan {
    int pos = 0;      // prompt index of the first [IMG] of the row
    int count = 0;    // cols
    int image = 0;    // image index
    int row = 0;      // row within the image
};

// Pairs images (in render order) with their [IMG]/[IMG_BREAK]/[IMG_END] layouts in `prompt`. Fails closed when
// a layout is missing, has the wrong shape, or [IMG] tokens are left over.
inline std::vector<NcImageRowSpan> align_image_rows(const std::vector<int>& prompt,
                                                    const std::vector<std::pair<int, int>>& grids, // (cols, rows)
                                                    const NcVisionConfig& c) {
    std::vector<NcImageRowSpan> spans;
    size_t cur = 0;
    for (size_t i = 0; i < grids.size(); ++i) {
        const auto [cols, rows] = grids[i];
        while (cur < prompt.size() && prompt[cur] != c.image_token_id) ++cur;
        if (cur == prompt.size()) {
            throw std::runtime_error("NemoChonk vision alignment failed: prompt has fewer [IMG] layouts than images (" +
                                     std::to_string(i) + " < " + std::to_string(grids.size()) + ")");
        }
        const std::vector<int32_t> want = image_tokens(cols, rows, c);
        if (cur + want.size() > prompt.size() ||
            !std::equal(want.begin(), want.end(), prompt.begin() + (ptrdiff_t)cur)) {
            throw std::runtime_error("NemoChonk vision alignment failed: [IMG] layout of image " + std::to_string(i) +
                                     " does not match its " + std::to_string(cols) + "x" + std::to_string(rows) +
                                     " token grid");
        }
        for (int r = 0; r < rows; ++r) {
            spans.push_back({(int)cur + r * (cols + 1), cols, (int)i, r});
        }
        cur += want.size();
    }
    if (std::find(prompt.begin() + (ptrdiff_t)cur, prompt.end(), c.image_token_id) != prompt.end()) {
        throw std::runtime_error("NemoChonk vision alignment failed: prompt has more [IMG] layouts than images");
    }
    return spans;
}

// Prefix-cache identity for a multimodal prompt: [IMG] positions get negative ids derived from the image
// content hash and patch index, so two prompts that differ only in image pixels never share cached state.
inline std::vector<int> cache_key_prompt(const std::vector<int>& prompt, const std::vector<NcImageRowSpan>& spans,
                                         const std::vector<uint64_t>& image_hashes) {
    std::vector<int> key = prompt;
    for (const auto& s : spans) {
        const uint64_t h = image_hashes.at((size_t)s.image);
        for (int k = 0; k < s.count; ++k) {
            uint64_t x = h ^ (0x9E3779B97F4A7C15ULL * (uint64_t)((int64_t)s.row * 65536 + k + 1));
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            key[(size_t)s.pos + (size_t)k] = -1 - (int)(x & 0x3FFFFFFFULL);
        }
    }
    return key;
}

} // namespace ncv
} // namespace xe2
