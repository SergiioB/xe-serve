// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "muse_glimmer_vision.hpp"
#include "json_mini.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#define STBI_NO_STDIO
#include "../third_party/stb_image.h"
#pragma GCC diagnostic pop

namespace xe2 {

namespace {

constexpr const char* kPatchEmbKey = "vision_tower.patch_embedder.patch_embedding.weight";
constexpr size_t kImageCacheCapacity = 8;

inline uint32_t ceil_div_u32(int a, int b) noexcept {
    return static_cast<uint32_t>((a + b - 1) / b);
}

inline float f16_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_host(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int sh = 14 - e;
        uint32_t hm = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u);
        const uint32_t mid = 1u << (sh - 1);
        if (rem > mid || (rem == mid && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            ++e;
            if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | hm);
}

inline size_t tensor_num_elems(const TensorView& tv) noexcept {
    size_t n = 1;
    for (int64_t d : tv.shape) n *= static_cast<size_t>(d);
    return n;
}

bool read_json_file(const std::filesystem::path& path, JsonVal& out) {
    if (!std::filesystem::exists(path)) return false;
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return JsonParser::try_parse_strict(txt, out) && out.type == JsonVal::Object;
}

int opt_int_field(const JsonVal& obj, const char* key, int def, const char* ctx) {
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null) return def;
    if (!obj.at(key).is_integral_number()) {
        throw std::runtime_error(std::string(ctx) + ": expected integer for '" + key + "'");
    }
    return static_cast<int>(obj.at(key).as_int());
}

double opt_num_field(const JsonVal& obj, const char* key, double def, const char* ctx) {
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null) return def;
    if (obj.at(key).type != JsonVal::Number || !std::isfinite(obj.at(key).num)) {
        throw std::runtime_error(std::string(ctx) + ": expected finite number for '" + key + "'");
    }
    return obj.at(key).num;
}

std::string opt_str_field(const JsonVal& obj, const char* key, const std::string& def, const char* ctx) {
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null) return def;
    if (obj.at(key).type != JsonVal::String) {
        throw std::runtime_error(std::string(ctx) + ": expected string for '" + key + "'");
    }
    return obj.at(key).str;
}

struct MuseVisionConfig {
    int image_token_id = 200092;
    int adapter_in_dim = 6144;         // config.out_hidden_size
    int projector_hidden_size = 4096;  // config.projector_hidden_size
    std::string projector_act = "gelu";
    int text_hidden_size = 6656;       // text_config.hidden_size
    float perception_norm_eps = 1e-6f; // text_config.rms_norm_eps (default 1e-6 if absent)

    int hidden_size = 1536;
    int intermediate_size = 8960;
    int num_attention_heads = 16;
    int head_dim = 96;
    int num_hidden_layers = 50;
    float layer_norm_eps = 1e-5f;
    int patch_size = 14;
    int patch_temporal = 2;
    int merge_size = 2;
    int pos_emb_height = 32;
    int pos_emb_width = 32;
    float rope_theta = 10000.0f;
    std::string hidden_act = "gelu";
    std::vector<std::string> layer_types;

    // Processor defaults
    int max_image_tokens = 4096;
    std::array<float, 3> image_mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std{0.5f, 0.5f, 0.5f};

    int raw_patch_k() const noexcept { return patch_temporal * 3 * patch_size * patch_size; }
    int pad_patch_k() const noexcept { return ((raw_patch_k() + 63) / 64) * 64; }

    static MuseVisionConfig from_dir(const std::string& model_dir) {
        constexpr const char* kCtx = "MuseGlimmerVision";
        const std::filesystem::path dir(model_dir);
        JsonVal root;
        if (!read_json_file(dir / "config.json", root)) {
            throw std::runtime_error("MuseGlimmerVision: missing or malformed config.json in " + model_dir);
        }
        if (root.has("language_model_only") && root.at("language_model_only").type == JsonVal::Bool &&
            root.at("language_model_only").b) {
            throw std::runtime_error("MuseGlimmerVision: checkpoint is marked language_model_only=true");
        }
        if (!root.has("vision_config") || root.at("vision_config").type != JsonVal::Object) {
            throw std::runtime_error("MuseGlimmerVision: config.json has no vision_config object");
        }
        const JsonVal& vc = root.at("vision_config");
        const JsonVal* tc = (root.has("text_config") && root.at("text_config").type == JsonVal::Object)
                                ? &root.at("text_config")
                                : nullptr;

        MuseVisionConfig c;
        if (root.has("image_token_id") && root.at("image_token_id").type != JsonVal::Null) {
            c.image_token_id = opt_int_field(root, "image_token_id", 200092, kCtx);
        } else if (tc && tc->has("image_token_id") && tc->at("image_token_id").type != JsonVal::Null) {
            c.image_token_id = opt_int_field(*tc, "image_token_id", 200092, kCtx);
        }
        c.adapter_in_dim        = opt_int_field(root, "out_hidden_size", 6144, kCtx);
        c.projector_hidden_size = opt_int_field(root, "projector_hidden_size", 4096, kCtx);
        c.projector_act         = opt_str_field(root, "projector_hidden_act", "gelu", kCtx);
        if (tc) {
            c.text_hidden_size    = opt_int_field(*tc, "hidden_size", 6656, kCtx);
            c.perception_norm_eps = static_cast<float>(opt_num_field(*tc, "rms_norm_eps", 1e-6, kCtx));
        }

        c.hidden_size         = opt_int_field(vc, "hidden_size", 1536, kCtx);
        c.intermediate_size   = opt_int_field(vc, "intermediate_size", 8960, kCtx);
        c.num_attention_heads = opt_int_field(vc, "num_attention_heads", 16, kCtx);
        c.num_hidden_layers   = opt_int_field(vc, "num_hidden_layers", 50, kCtx);
        c.layer_norm_eps      = static_cast<float>(opt_num_field(vc, "layer_norm_eps", 1e-5, kCtx));
        c.patch_size          = opt_int_field(vc, "patch_size", 14, kCtx);
        c.patch_temporal      = opt_int_field(vc, "patch_temporal", 2, kCtx);
        c.merge_size          = opt_int_field(vc, "merge_size", 2, kCtx);
        c.pos_emb_height      = opt_int_field(vc, "pos_emb_height", 32, kCtx);
        c.pos_emb_width       = opt_int_field(vc, "pos_emb_width", 32, kCtx);
        c.hidden_act          = opt_str_field(vc, "hidden_act", "gelu", kCtx);

        if (vc.has("rope_parameters") && vc.at("rope_parameters").type == JsonVal::Object &&
            vc.at("rope_parameters").has("rope_theta")) {
            c.rope_theta = static_cast<float>(opt_num_field(vc.at("rope_parameters"), "rope_theta", 10000.0, kCtx));
        } else if (vc.has("rope_theta") && vc.at("rope_theta").type != JsonVal::Null) {
            c.rope_theta = static_cast<float>(opt_num_field(vc, "rope_theta", 10000.0, kCtx));
        }

        if (vc.has("layer_types") && vc.at("layer_types").type == JsonVal::Array) {
            c.layer_types.reserve(vc.at("layer_types").arr.size());
            for (const auto& item : vc.at("layer_types").arr) {
                if (item.type != JsonVal::String ||
                    (item.str != "window_attention" && item.str != "full_attention")) {
                    throw std::runtime_error("MuseGlimmerVision: unsupported vision_config.layer_types entry");
                }
                c.layer_types.push_back(item.str);
            }
        } else {
            c.layer_types.assign(static_cast<size_t>(std::max(0, c.num_hidden_layers)), "full_attention");
        }

        // Optional processor_config.json / preprocessor_config.json
        JsonVal proc;
        if (read_json_file(dir / "processor_config.json", proc) ||
            read_json_file(dir / "preprocessor_config.json", proc)) {
            const JsonVal& ip = (proc.has("image_processor") && proc.at("image_processor").type == JsonVal::Object)
                                    ? proc.at("image_processor")
                                    : proc;
            c.max_image_tokens = opt_int_field(ip, "max_image_tokens", c.max_image_tokens, kCtx);
            c.patch_size       = opt_int_field(ip, "patch_size", c.patch_size, kCtx);
            c.merge_size       = opt_int_field(ip, "merge_size", c.merge_size, kCtx);
            c.patch_temporal   = opt_int_field(ip, "temporal_patch_size", c.patch_temporal, kCtx);

            auto parse_vec3 = [&](const char* key, std::array<float, 3>& dst) {
                if (!ip.has(key) || ip.at(key).type == JsonVal::Null) return;
                const auto& v = ip.at(key);
                if (v.type == JsonVal::Number && std::isfinite(v.num)) {
                    dst = {static_cast<float>(v.num), static_cast<float>(v.num), static_cast<float>(v.num)};
                } else if (v.type == JsonVal::Array && v.arr.size() == 3u) {
                    for (size_t i = 0; i < 3; ++i) {
                        if (v.arr[i].type != JsonVal::Number || !std::isfinite(v.arr[i].num)) {
                            throw std::runtime_error(std::string(kCtx) + ": invalid numeric entry in " + key);
                        }
                        dst[i] = static_cast<float>(v.arr[i].num);
                    }
                } else {
                    throw std::runtime_error(std::string(kCtx) + ": expected 3-element array for " + key);
                }
            };
            parse_vec3("image_mean", c.image_mean);
            parse_vec3("image_std", c.image_std);
        }

        c.validate();
        return c;
    }

    void validate() const {
        if (hidden_size <= 0 || (hidden_size % 64) != 0) {
            throw std::runtime_error("MuseGlimmerVision: hidden_size must be a positive multiple of 64");
        }
        if (intermediate_size <= 0 || (intermediate_size % 64) != 0) {
            throw std::runtime_error("MuseGlimmerVision: intermediate_size must be a positive multiple of 64");
        }
        if (num_attention_heads <= 0 || (hidden_size % num_attention_heads) != 0) {
            throw std::runtime_error("MuseGlimmerVision: hidden_size must be divisible by num_attention_heads");
        }
        const int hd = hidden_size / num_attention_heads;
        if (hd != 96) {
            throw std::runtime_error("MuseGlimmerVision: unsupported vision head_dim=" + std::to_string(hd) +
                                     " (expected 96)");
        }
        if (num_hidden_layers <= 0 || layer_types.size() != static_cast<size_t>(num_hidden_layers)) {
            throw std::runtime_error("MuseGlimmerVision: layer_types length must equal num_hidden_layers");
        }
        if (patch_size <= 0 || patch_temporal <= 0 || merge_size != 2) {
            throw std::runtime_error("MuseGlimmerVision: requires patch_size>0, patch_temporal>0, merge_size==2");
        }
        if (pos_emb_height <= 0 || pos_emb_height != pos_emb_width) {
            throw std::runtime_error("MuseGlimmerVision: requires square positive pos_emb_height == pos_emb_width");
        }
        if (adapter_in_dim != hidden_size * merge_size * merge_size) {
            throw std::runtime_error("MuseGlimmerVision: out_hidden_size must equal hidden_size * merge_size^2");
        }
        if (projector_hidden_size <= 0 || (projector_hidden_size % 64) != 0 ||
            text_hidden_size <= 0 || (text_hidden_size % 64) != 0) {
            throw std::runtime_error("MuseGlimmerVision: projector/text hidden sizes must be positive multiples of 64");
        }
        if (hidden_act != "gelu" || projector_act != "gelu") {
            throw std::runtime_error("MuseGlimmerVision: unsupported activation (expected 'gelu')");
        }
        if (!(layer_norm_eps > 0.0f) || !(perception_norm_eps > 0.0f) || !(rope_theta > 0.0f) || max_image_tokens <= 0) {
            throw std::runtime_error("MuseGlimmerVision: eps, rope_theta, and max_image_tokens must be > 0");
        }
        for (float s : image_std) {
            if (!(s > 0.0f)) throw std::runtime_error("MuseGlimmerVision: image_std must be > 0");
        }
    }
};

enum class VisLinFmt : uint8_t {
    BF16 = 0,
    Q4_G32 = 1,
    I8_G32 = 2,
};

struct VisLinear {
    VisLinFmt fmt = VisLinFmt::BF16;
    int N = 0;
    int K = 0;
    void* w_dev = nullptr;    // BF16 [N, K] | Q4 U8 [N, K/2] | I8 [N, K]
    void* sc_dev = nullptr;   // F16 [N, K/32]
    void* mn_dev = nullptr;   // F16 [N, K/32] (Q4 only)
    void* bias_dev = nullptr; // optional BF16 [N]
};

struct VisLayerNorm {
    void* w_dev = nullptr; // BF16 [D]
    void* b_dev = nullptr; // BF16 [D]
};

struct VisLayerWeights {
    VisLayerNorm norm1;
    VisLayerNorm norm2;
    VisLinear q_proj;
    VisLinear k_proj;
    VisLinear v_proj;
    VisLinear proj;
    VisLinear fc1;
    VisLinear fc2;
};

struct DevBuf {
    L0Runtime* rt = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    DevBuf(L0Runtime& r, size_t nbytes) : rt(&r), bytes(std::max<size_t>(nbytes, 64)) {
        ptr = rt->alloc_device(bytes, 64);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : rt(o.rt), ptr(o.ptr), bytes(o.bytes) {
        o.rt = nullptr;
        o.ptr = nullptr;
        o.bytes = 0;
    }
    ~DevBuf() { reset(); }
    void reset() noexcept {
        if (rt && ptr) {
            try {
                rt->free_device(ptr, bytes);
            } catch (...) {
            }
        }
        rt = nullptr;
        ptr = nullptr;
        bytes = 0;
    }
};

template <typename T>
void upload_vec_synced(L0Runtime& rt, void* dst_dev, const std::vector<T>& src) {
    if (src.empty()) return;
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(dst_dev, src.data(), src.size() * sizeof(T));
    rt.sync();
}

void read_tensor_bf16_host(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                           const TensorView& tv, std::vector<uint16_t>& out) {
    const size_t n = tensor_num_elems(tv);
    out.resize(n);
    if (tv.dtype == "BF16") {
        stream.read_host(st, tv, out.data());
    } else if (tv.dtype == "F16") {
        std::vector<uint16_t> tmp(n);
        stream.read_host(st, tv, tmp.data());
        for (size_t i = 0; i < n; ++i) out[i] = muse_vision::f32_to_bf16(f16_to_f32_host(tmp[i]));
    } else if (tv.dtype == "F32") {
        std::vector<float> tmp(n);
        stream.read_host(st, tv, tmp.data());
        for (size_t i = 0; i < n; ++i) out[i] = muse_vision::f32_to_bf16(tmp[i]);
    } else {
        throw std::runtime_error("MuseGlimmerVision: unsupported floating tensor dtype '" + tv.dtype + "'");
    }
}

void read_tensor_f16_host(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                          const TensorView& tv, std::vector<uint16_t>& out) {
    const size_t n = tensor_num_elems(tv);
    out.resize(n);
    if (tv.dtype == "F16") {
        stream.read_host(st, tv, out.data());
    } else if (tv.dtype == "BF16") {
        std::vector<uint16_t> tmp(n);
        stream.read_host(st, tv, tmp.data());
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_host(muse_vision::bf16_to_f32(tmp[i]));
    } else if (tv.dtype == "F32") {
        std::vector<float> tmp(n);
        stream.read_host(st, tv, tmp.data());
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_host(tmp[i]);
    } else {
        throw std::runtime_error("MuseGlimmerVision: unsupported scale/min dtype '" + tv.dtype + "'");
    }
}

} // namespace

struct MuseGlimmerVisionEncoder::Impl {
    L0Runtime* rt = nullptr;
    MuseVisionConfig cfg;
    size_t weight_bytes = 0;
    std::vector<std::pair<void*, size_t>> weight_allocs;

    // Modules & kernels
    ze_module_handle_t mod256 = nullptr;
    ze_module_handle_t mod128 = nullptr;
    ze_kernel_handle_t k_bf16_gemm_xmx = nullptr;
    ze_kernel_handle_t k_vis_dequant_q4 = nullptr;
    ze_kernel_handle_t k_vis_dequant_i8 = nullptr;
    ze_kernel_handle_t k_vis_add_pos_emb = nullptr;
    ze_kernel_handle_t k_vis_norm = nullptr;
    ze_kernel_handle_t k_vis_bias_act_res = nullptr;
    ze_kernel_handle_t k_vis_gather_rows = nullptr;
    ze_kernel_handle_t k_vis_rope_2d = nullptr;
    ze_kernel_handle_t k_vis_attn = nullptr;
    ze_kernel_handle_t k_vis_pixel_shuffle = nullptr;

    // Weights
    void* w_patch_emb = nullptr; // BF16 [D, pad_k]
    void* w_pos_table = nullptr; // BF16 [side*side, D]
    VisLayerNorm ln_pre;
    VisLayerNorm ln_post;
    std::vector<VisLayerWeights> layers;
    VisLinear adapter_fc1; // [4096, 6144]
    VisLinear adapter_fc2; // [4096, 4096]
    VisLinear vision_proj; // [6656, 4096]

    // Reusable BF16 dequant scratch (max N*K across quantized vision linears, ~26.25 MiB)
    void* d_w_tmp = nullptr;
    size_t d_w_tmp_bytes = 0;

    // Thread safety & LRU cache (8 entries)
    std::mutex gpu_mu;
    std::mutex cache_mu;
    std::vector<MuseGlimmerImageInput> lru_cache;

    ~Impl() {
        if (!rt) return;
        for (auto it = weight_allocs.rbegin(); it != weight_allocs.rend(); ++it) {
            try {
                rt->free_device(it->first, it->second);
            } catch (...) {
            }
        }
        weight_allocs.clear();
    }

    void* alloc_weight(size_t bytes) {
        const size_t sz = std::max<size_t>(bytes, 64);
        void* p = rt->alloc_device(sz, 64);
        weight_allocs.emplace_back(p, sz);
        weight_bytes += sz;
        return p;
    }

    void* upload_bf16_tensor(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                             const std::string& name, size_t expected_elems) {
        if (!st.has(name)) {
            throw std::runtime_error("MuseGlimmerVision: missing required tensor '" + name + "'");
        }
        const TensorView& tv = st.get(name);
        if (tensor_num_elems(tv) != expected_elems) {
            throw std::runtime_error("MuseGlimmerVision: shape mismatch for '" + name + "' (expected " +
                                     std::to_string(expected_elems) + " elems, got " +
                                     std::to_string(tensor_num_elems(tv)) + ")");
        }
        void* dev = alloc_weight(expected_elems * 2u);
        if (tv.dtype == "BF16") {
            stream.upload(st, tv, dev);
        } else {
            std::vector<uint16_t> host;
            read_tensor_bf16_host(st, stream, tv, host);
            upload_vec_synced(*rt, dev, host);
        }
        return dev;
    }

    VisLayerNorm load_ln(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                         const std::string& base, int D) {
        VisLayerNorm ln;
        ln.w_dev = upload_bf16_tensor(st, stream, base + ".weight", static_cast<size_t>(D));
        ln.b_dev = upload_bf16_tensor(st, stream, base + ".bias", static_cast<size_t>(D));
        return ln;
    }

    VisLinear load_linear(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                          const std::string& base, int N, int K, bool allow_bias) {
        VisLinear lin;
        lin.N = N;
        lin.K = K;

        const std::string k_packed = base + ".weight_packed";
        const std::string k_weight = base + ".weight";
        const std::string k_scale  = base + ".weight_scale";
        const std::string k_min    = base + ".weight_min";
        const std::string k_offset = base + ".weight_offset";
        const std::string k_bias   = base + ".bias";

        if (st.has(k_offset)) {
            throw std::runtime_error("MuseGlimmerVision: unexpected weight_offset on vision linear '" + base +
                                     "' (expected int4_affine weight_min, int8_symmetric, or BF16)");
        }

        if (st.has(k_packed)) {
            if (!st.has(k_scale) || !st.has(k_min)) {
                throw std::runtime_error("MuseGlimmerVision: int4_affine linear '" + base +
                                         "' missing weight_scale or weight_min");
            }
            if ((K % 32) != 0) {
                throw std::runtime_error("MuseGlimmerVision: int4_affine linear '" + base + "' requires K % 32 == 0");
            }
            const TensorView& tv_p = st.get(k_packed);
            const TensorView& tv_s = st.get(k_scale);
            const TensorView& tv_m = st.get(k_min);
            const size_t exp_p = static_cast<size_t>(N) * static_cast<size_t>(K / 2);
            const size_t exp_g = static_cast<size_t>(N) * static_cast<size_t>(K / 32);
            if (tv_p.dtype != "U8" || tv_p.shape.size() != 2 || tv_p.shape[0] != N || tv_p.shape[1] != K / 2 ||
                tv_p.nbytes != exp_p) {
                throw std::runtime_error("MuseGlimmerVision: invalid weight_packed dtype/shape for '" + base + "'");
            }
            if (tv_s.shape.size() != 2 || tv_s.shape[0] != N || tv_s.shape[1] != K / 32 ||
                tv_m.shape.size() != 2 || tv_m.shape[0] != N || tv_m.shape[1] != K / 32) {
                throw std::runtime_error("MuseGlimmerVision: invalid weight_scale/weight_min shape for '" + base +
                                         "' (expected gs=32 [" + std::to_string(N) + "," + std::to_string(K / 32) + "])");
            }
            lin.fmt = VisLinFmt::Q4_G32;
            lin.w_dev  = alloc_weight(exp_p);
            lin.sc_dev = alloc_weight(exp_g * 2u);
            lin.mn_dev = alloc_weight(exp_g * 2u);
            stream.upload(st, tv_p, lin.w_dev);
            if (tv_s.dtype == "F16") {
                stream.upload(st, tv_s, lin.sc_dev);
            } else {
                std::vector<uint16_t> h;
                read_tensor_f16_host(st, stream, tv_s, h);
                upload_vec_synced(*rt, lin.sc_dev, h);
            }
            if (tv_m.dtype == "F16") {
                stream.upload(st, tv_m, lin.mn_dev);
            } else {
                std::vector<uint16_t> h;
                read_tensor_f16_host(st, stream, tv_m, h);
                upload_vec_synced(*rt, lin.mn_dev, h);
            }
        } else if (st.has(k_weight) && st.has(k_scale)) {
            if (st.has(k_min)) {
                throw std::runtime_error("MuseGlimmerVision: unexpected weight_min on int8 linear '" + base + "'");
            }
            if ((K % 32) != 0) {
                throw std::runtime_error("MuseGlimmerVision: int8_symmetric linear '" + base + "' requires K % 32 == 0");
            }
            const TensorView& tv_w = st.get(k_weight);
            const TensorView& tv_s = st.get(k_scale);
            const size_t exp_w = static_cast<size_t>(N) * static_cast<size_t>(K);
            const size_t exp_g = static_cast<size_t>(N) * static_cast<size_t>(K / 32);
            if (tv_w.dtype != "I8" || tv_w.shape.size() != 2 || tv_w.shape[0] != N || tv_w.shape[1] != K ||
                tv_w.nbytes != exp_w) {
                throw std::runtime_error("MuseGlimmerVision: invalid I8 weight dtype/shape for '" + base + "'");
            }
            if (tv_s.shape.size() != 2 || tv_s.shape[0] != N || tv_s.shape[1] != K / 32) {
                throw std::runtime_error("MuseGlimmerVision: invalid I8 weight_scale shape for '" + base + "'");
            }
            lin.fmt = VisLinFmt::I8_G32;
            lin.w_dev  = alloc_weight(exp_w);
            lin.sc_dev = alloc_weight(exp_g * 2u);
            stream.upload(st, tv_w, lin.w_dev);
            if (tv_s.dtype == "F16") {
                stream.upload(st, tv_s, lin.sc_dev);
            } else {
                std::vector<uint16_t> h;
                read_tensor_f16_host(st, stream, tv_s, h);
                upload_vec_synced(*rt, lin.sc_dev, h);
            }
        } else if (st.has(k_weight)) {
            const TensorView& tv_w = st.get(k_weight);
            if (tv_w.shape.size() != 2 || tv_w.shape[0] != N || tv_w.shape[1] != K) {
                throw std::runtime_error("MuseGlimmerVision: shape mismatch for BF16 linear '" + base + "'");
            }
            lin.fmt = VisLinFmt::BF16;
            lin.w_dev = upload_bf16_tensor(st, stream, k_weight, static_cast<size_t>(N) * static_cast<size_t>(K));
        } else {
            throw std::runtime_error("MuseGlimmerVision: missing weight tensor for '" + base + "'");
        }

        if (allow_bias && st.has(k_bias)) {
            lin.bias_dev = upload_bf16_tensor(st, stream, k_bias, static_cast<size_t>(N));
        }
        return lin;
    }

    // Launches: optional dequant -> BF16 XMX GEMM (A[M, K] @ W[N, K]^T) -> optional bias/GELU/residual.
    // When act_mode == 2, residual `res_io` is updated in-place: res_io = res_io + bf16(gemm_out + bias).
    void run_linear(const VisLinear& lin, void* d_in, void* d_gemm_out, int M,
                    void* d_res_io, int act_mode) {
        void* w_bf16 = lin.w_dev;
        if (lin.fmt == VisLinFmt::Q4_G32) {
            const int total_g = lin.N * (lin.K >> 5);
            rt->launch(k_vis_dequant_q4, ceil_div_u32(total_g, 8), 1, 1, 128, 1, 1,
                       lin.w_dev, lin.sc_dev, lin.mn_dev, d_w_tmp, lin.N, lin.K);
            w_bf16 = d_w_tmp;
        } else if (lin.fmt == VisLinFmt::I8_G32) {
            const int total_g = lin.N * (lin.K >> 5);
            rt->launch(k_vis_dequant_i8, ceil_div_u32(total_g, 8), 1, 1, 128, 1, 1,
                       lin.w_dev, lin.sc_dev, d_w_tmp, lin.N, lin.K);
            w_bf16 = d_w_tmp;
        }

        rt->launch(k_bf16_gemm_xmx, ceil_div_u32(lin.N, 64), ceil_div_u32(M, 32), 1, 64, 1, 1,
                   d_in, w_bf16, d_gemm_out, M, lin.K, lin.N);

        const int has_bias = (lin.bias_dev != nullptr) ? 1 : 0;
        if (has_bias || act_mode != 0) {
            void* bias_ptr = lin.bias_dev ? lin.bias_dev : d_gemm_out;
            void* res_ptr  = (act_mode == 2 && d_res_io) ? d_res_io : d_gemm_out;
            void* out_ptr  = (act_mode == 2 && d_res_io) ? d_res_io : d_gemm_out;
            rt->launch(k_vis_bias_act_res, ceil_div_u32(lin.N, 128), static_cast<uint32_t>(M), 1, 128, 1, 1,
                       d_gemm_out, bias_ptr, res_ptr, out_ptr, M, lin.N, has_bias, act_mode);
        }
    }

    void init_kernels(const std::string& kernel_dir) {
        mod256 = rt->load_module(kernel_dir, "muse_glimmer_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod128 = rt->load_module(kernel_dir, "muse_glimmer_ops_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");

        k_bf16_gemm_xmx     = rt->get_kernel(mod256, "mg_bf16_gemm_xmx_bf16");
        k_vis_dequant_q4    = rt->get_kernel(mod128, "mg_vis_dequant_q4_g32_bf16");
        k_vis_dequant_i8    = rt->get_kernel(mod128, "mg_vis_dequant_i8_g32_bf16");
        k_vis_add_pos_emb   = rt->get_kernel(mod128, "mg_vis_add_pos_emb_bf16");
        k_vis_norm          = rt->get_kernel(mod128, "mg_vis_norm_bf16");
        k_vis_bias_act_res  = rt->get_kernel(mod128, "mg_vis_add_bias_act_res_bf16");
        k_vis_gather_rows   = rt->get_kernel(mod128, "mg_vis_gather_rows_bf16");
        k_vis_rope_2d       = rt->get_kernel(mod128, "mg_vis_rope_2d_bf16");
        k_vis_attn          = rt->get_kernel(mod128, "mg_vis_attn_bf16");
        k_vis_pixel_shuffle = rt->get_kernel(mod128, "mg_vis_pixel_shuffle_bf16");
    }

    void run_forward(int grid_h, int grid_w, int N_p, int N_tok,
                     const std::vector<uint16_t>& patches_bf16,
                     const std::vector<int32_t>& idx4, const std::vector<float>& w4,
                     const std::vector<int32_t>& win_idx, const std::vector<int32_t>& rev_idx,
                     const std::vector<int32_t>& cu_win, const std::vector<int32_t>& cu_full,
                     const std::vector<float>& cos_tbl, const std::vector<float>& sin_tbl,
                     std::vector<uint16_t>& out_embeds_bf16) {
        std::lock_guard<std::mutex> gpu_lk(gpu_mu);
        const int D = cfg.hidden_size;
        const int pad_k = cfg.pad_patch_k();

        const size_t n_d_elems = static_cast<size_t>(N_p) * static_cast<size_t>(D);
        const size_t qk_elems = std::max({
            n_d_elems,
            static_cast<size_t>(N_p) * static_cast<size_t>(pad_k),
            static_cast<size_t>(N_tok) * static_cast<size_t>(cfg.projector_hidden_size),
        });
        const size_t mlp_elems = std::max(
            static_cast<size_t>(N_p) * static_cast<size_t>(cfg.intermediate_size),
            static_cast<size_t>(N_tok) * static_cast<size_t>(cfg.text_hidden_size));

        DevBuf d_x(*rt, n_d_elems * sizeof(uint16_t));
        DevBuf d_h(*rt, n_d_elems * sizeof(uint16_t));
        DevBuf d_q(*rt, qk_elems * sizeof(uint16_t));
        DevBuf d_k(*rt, qk_elems * sizeof(uint16_t));
        DevBuf d_v(*rt, n_d_elems * sizeof(uint16_t));
        DevBuf d_mlp(*rt, mlp_elems * sizeof(uint16_t));

        DevBuf d_idx4(*rt, idx4.size() * sizeof(int32_t));
        DevBuf d_w4(*rt, w4.size() * sizeof(float));
        DevBuf d_win_idx(*rt, win_idx.size() * sizeof(int32_t));
        DevBuf d_rev_idx(*rt, rev_idx.size() * sizeof(int32_t));
        DevBuf d_cu_win(*rt, cu_win.size() * sizeof(int32_t));
        DevBuf d_cu_full(*rt, cu_full.size() * sizeof(int32_t));
        DevBuf d_cos(*rt, cos_tbl.size() * sizeof(float));
        DevBuf d_sin(*rt, sin_tbl.size() * sizeof(float));

        upload_vec_synced(*rt, d_q.ptr, patches_bf16);
        upload_vec_synced(*rt, d_idx4.ptr, idx4);
        upload_vec_synced(*rt, d_w4.ptr, w4);
        upload_vec_synced(*rt, d_win_idx.ptr, win_idx);
        upload_vec_synced(*rt, d_rev_idx.ptr, rev_idx);
        upload_vec_synced(*rt, d_cu_win.ptr, cu_win);
        upload_vec_synced(*rt, d_cu_full.ptr, cu_full);
        upload_vec_synced(*rt, d_cos.ptr, cos_tbl);
        upload_vec_synced(*rt, d_sin.ptr, sin_tbl);

        // 1. Patch embedding + bilinear pos embedding + ln_pre + window gather
        rt->launch(k_bf16_gemm_xmx, ceil_div_u32(D, 64), ceil_div_u32(N_p, 32), 1, 64, 1, 1,
                   d_q.ptr, w_patch_emb, d_x.ptr, N_p, pad_k, D);
        rt->launch(k_vis_add_pos_emb, ceil_div_u32(D, 128), static_cast<uint32_t>(N_p), 1, 128, 1, 1,
                   d_x.ptr, w_pos_table, d_idx4.ptr, d_w4.ptr, N_p, D);
        rt->launch(k_vis_norm, static_cast<uint32_t>(N_p), 1, 1, 256, 1, 1,
                   d_x.ptr, ln_pre.w_dev, ln_pre.b_dev, d_h.ptr, N_p, D, cfg.layer_norm_eps, 0);
        rt->launch(k_vis_gather_rows, ceil_div_u32(D, 128), static_cast<uint32_t>(N_p), 1, 128, 1, 1,
                   d_h.ptr, d_win_idx.ptr, d_x.ptr, N_p, D);

        // 2. 50 ViT encoder layers
        const int H = cfg.num_attention_heads;
        const int hd = cfg.head_dim;
        const int n_win_segs = static_cast<int>(cu_win.size()) - 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& L = layers[static_cast<size_t>(l)];
            const bool is_full = (cfg.layer_types[static_cast<size_t>(l)] == "full_attention");

            rt->launch(k_vis_norm, static_cast<uint32_t>(N_p), 1, 1, 256, 1, 1,
                       d_x.ptr, L.norm1.w_dev, L.norm1.b_dev, d_h.ptr, N_p, D, cfg.layer_norm_eps, 0);
            run_linear(L.q_proj, d_h.ptr, d_q.ptr, N_p, nullptr, 0);
            run_linear(L.k_proj, d_h.ptr, d_k.ptr, N_p, nullptr, 0);
            run_linear(L.v_proj, d_h.ptr, d_v.ptr, N_p, nullptr, 0);

            rt->launch(k_vis_rope_2d, ceil_div_u32(H * (hd / 2), 128), static_cast<uint32_t>(N_p), 1, 128, 1, 1,
                       d_q.ptr, d_k.ptr, d_cos.ptr, d_sin.ptr, N_p, H, hd);

            void* cu_ptr = is_full ? d_cu_full.ptr : d_cu_win.ptr;
            const int n_segs = is_full ? 1 : n_win_segs;
            rt->launch(k_vis_attn, ceil_div_u32(N_p, 8), static_cast<uint32_t>(H), 1, 128, 1, 1,
                       d_q.ptr, d_k.ptr, d_v.ptr, cu_ptr, d_h.ptr, n_segs, N_p, H, hd, attn_scale);

            run_linear(L.proj, d_h.ptr, d_v.ptr, N_p, d_x.ptr, 2);

            rt->launch(k_vis_norm, static_cast<uint32_t>(N_p), 1, 1, 256, 1, 1,
                       d_x.ptr, L.norm2.w_dev, L.norm2.b_dev, d_h.ptr, N_p, D, cfg.layer_norm_eps, 0);
            run_linear(L.fc1, d_h.ptr, d_mlp.ptr, N_p, nullptr, 1);
            run_linear(L.fc2, d_mlp.ptr, d_v.ptr, N_p, d_x.ptr, 2);
        }

        // 3. Reverse window reorder -> ln_post -> 2x2 pixel_shuffle -> adapter -> vision_projection -> perception_emb_norm
        rt->launch(k_vis_gather_rows, ceil_div_u32(D, 128), static_cast<uint32_t>(N_p), 1, 128, 1, 1,
                   d_x.ptr, d_rev_idx.ptr, d_h.ptr, N_p, D);
        rt->launch(k_vis_norm, static_cast<uint32_t>(N_p), 1, 1, 256, 1, 1,
                   d_h.ptr, ln_post.w_dev, ln_post.b_dev, d_x.ptr, N_p, D, cfg.layer_norm_eps, 0);
        rt->launch(k_vis_pixel_shuffle, ceil_div_u32(D, 128), static_cast<uint32_t>(N_tok), 1, 128, 1, 1,
                   d_x.ptr, d_h.ptr, grid_h, grid_w, D);

        run_linear(adapter_fc1, d_h.ptr, d_q.ptr, N_tok, nullptr, 1);
        run_linear(adapter_fc2, d_q.ptr, d_k.ptr, N_tok, nullptr, 1);
        run_linear(vision_proj, d_k.ptr, d_mlp.ptr, N_tok, nullptr, 0);
        rt->launch(k_vis_norm, static_cast<uint32_t>(N_tok), 1, 1, 256, 1, 1,
                   d_mlp.ptr, d_mlp.ptr, d_mlp.ptr, d_mlp.ptr,
                   N_tok, cfg.text_hidden_size, cfg.perception_norm_eps, 1);

        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->d2h(out_embeds_bf16.data(), d_mlp.ptr, out_embeds_bf16.size() * sizeof(uint16_t));
        rt->sync();
    }
};

bool MuseGlimmerVisionEncoder::has_vision_weights(const std::string& model_dir) {
    try {
        const std::filesystem::path dir(model_dir);
        JsonVal cfg;
        if (!read_json_file(dir / "config.json", cfg)) return false;
        if (cfg.has("language_model_only") && cfg.at("language_model_only").type == JsonVal::Bool &&
            cfg.at("language_model_only").b) {
            return false;
        }
        if (!cfg.has("vision_config") || cfg.at("vision_config").type != JsonVal::Object) {
            return false;
        }

        auto has_supported_qproj = [](auto&& has_key, const std::string& pfx) {
            const std::string qbase = pfx + "vision_tower.layers.0.attn.q_proj";
            if (has_key(qbase + ".trellis")) {
                std::fprintf(stderr,
                             "[MuseVision] Auto-disabled: checkpoint stores EXL3 vision tensors (not yet supported in vision encoder; text LLM runs normally)\n");
                return false;
            }
            return has_key(qbase + ".weight_packed") || has_key(qbase + ".weight");
        };

        JsonVal idx;
        if (read_json_file(dir / "model.safetensors.index.json", idx) &&
            idx.has("weight_map") && idx.at("weight_map").type == JsonVal::Object) {
            const auto& wm = idx.at("weight_map");
            auto has_wm = [&](const std::string& k) { return wm.has(k); };
            if (has_wm(std::string("model.") + kPatchEmbKey)) return has_supported_qproj(has_wm, "model.");
            if (has_wm(kPatchEmbKey)) return has_supported_qproj(has_wm, "");
            return false;
        }

        SafetensorsStore st;
        st.open_dir(model_dir);
        auto has_st = [&](const std::string& k) { return st.has(k); };
        if (has_st(std::string("model.") + kPatchEmbKey)) return has_supported_qproj(has_st, "model.");
        if (has_st(kPatchEmbKey)) return has_supported_qproj(has_st, "");
        return false;
    } catch (...) {
        return false;
    }
}

MuseGlimmerVisionEncoder::MuseGlimmerVisionEncoder(L0Runtime& rt, const std::string& kernel_dir,
                                                   const std::string& model_dir)
    : impl_(std::make_unique<Impl>()) {
    impl_->rt = &rt;
    impl_->cfg = MuseVisionConfig::from_dir(model_dir);
    const auto& cfg = impl_->cfg;

    // Load 256-GRF XMX GEMM + 128-GRF 0-spill vision kernels
    impl_->init_kernels(kernel_dir);

    SafetensorsStore st;
    st.open_dir(model_dir);
    SafetensorsStore::H2DStream stream(rt);

    std::string pfx;
    if (st.has(std::string("model.") + kPatchEmbKey)) {
        pfx = "model.";
    } else if (st.has(kPatchEmbKey)) {
        pfx = "";
    } else {
        throw std::runtime_error("MuseGlimmerVision: checkpoint has no vision_tower.patch_embedder weights");
    }

    // 1. Patch embedding: [D, raw_patch_k] -> zero-padded [D, pad_patch_k] BF16 for XMX GEMM
    {
        const std::string pname = pfx + kPatchEmbKey;
        const TensorView& tv = st.get(pname);
        const int raw_k = cfg.raw_patch_k();
        const int pad_k = cfg.pad_patch_k();
        const size_t exp_elems = static_cast<size_t>(cfg.hidden_size) * static_cast<size_t>(raw_k);
        if (tensor_num_elems(tv) != exp_elems) {
            throw std::runtime_error("MuseGlimmerVision: patch_embedding size mismatch (expected " +
                                     std::to_string(exp_elems) + ", got " +
                                     std::to_string(tensor_num_elems(tv)) + ")");
        }
        std::vector<uint16_t> raw_bf16;
        read_tensor_bf16_host(st, stream, tv, raw_bf16);
        std::vector<uint16_t> padded(static_cast<size_t>(cfg.hidden_size) * static_cast<size_t>(pad_k), 0u);
        for (int r = 0; r < cfg.hidden_size; ++r) {
            std::memcpy(padded.data() + static_cast<size_t>(r) * static_cast<size_t>(pad_k),
                        raw_bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(raw_k),
                        static_cast<size_t>(raw_k) * sizeof(uint16_t));
        }
        impl_->w_patch_emb = impl_->alloc_weight(padded.size() * sizeof(uint16_t));
        upload_vec_synced(rt, impl_->w_patch_emb, padded);
    }

    // 2. Position embedding table + pre/post LayerNorms
    const size_t pos_elems = static_cast<size_t>(cfg.pos_emb_height) * static_cast<size_t>(cfg.pos_emb_width) *
                             static_cast<size_t>(cfg.hidden_size);
    impl_->w_pos_table = impl_->upload_bf16_tensor(
        st, stream, pfx + "vision_tower.patch_embedder.position_embedding_table.weight", pos_elems);
    impl_->ln_pre  = impl_->load_ln(st, stream, pfx + "vision_tower.ln_pre", cfg.hidden_size);
    impl_->ln_post = impl_->load_ln(st, stream, pfx + "vision_tower.ln_post", cfg.hidden_size);

    // 3. 50 ViT encoder layers
    size_t max_quant_elems = 0;
    auto track_quant = [&](const VisLinear& lin) {
        if (lin.fmt != VisLinFmt::BF16) {
            max_quant_elems = std::max(max_quant_elems, static_cast<size_t>(lin.N) * static_cast<size_t>(lin.K));
        }
    };

    impl_->layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string lp = pfx + "vision_tower.layers." + std::to_string(l) + ".";
        auto& L = impl_->layers[static_cast<size_t>(l)];
        L.norm1  = impl_->load_ln(st, stream, lp + "norm1", cfg.hidden_size);
        L.norm2  = impl_->load_ln(st, stream, lp + "norm2", cfg.hidden_size);
        L.q_proj = impl_->load_linear(st, stream, lp + "attn.q_proj", cfg.hidden_size, cfg.hidden_size, true);
        L.k_proj = impl_->load_linear(st, stream, lp + "attn.k_proj", cfg.hidden_size, cfg.hidden_size, true);
        L.v_proj = impl_->load_linear(st, stream, lp + "attn.v_proj", cfg.hidden_size, cfg.hidden_size, true);
        L.proj   = impl_->load_linear(st, stream, lp + "attn.proj",   cfg.hidden_size, cfg.hidden_size, true);
        L.fc1    = impl_->load_linear(st, stream, lp + "mlp.fc1",     cfg.intermediate_size, cfg.hidden_size, true);
        L.fc2    = impl_->load_linear(st, stream, lp + "mlp.fc2",     cfg.hidden_size, cfg.intermediate_size, true);
        track_quant(L.q_proj);
        track_quant(L.k_proj);
        track_quant(L.v_proj);
        track_quant(L.proj);
        track_quant(L.fc1);
        track_quant(L.fc2);
    }

    // 4. Adapter (fc1: 6144->4096, fc2: 4096->4096) & vision_projection (4096->6656), all bias-free
    impl_->adapter_fc1 = impl_->load_linear(st, stream, pfx + "vision_adapter.fc1",
                                            cfg.projector_hidden_size, cfg.adapter_in_dim, false);
    impl_->adapter_fc2 = impl_->load_linear(st, stream, pfx + "vision_adapter.fc2",
                                            cfg.projector_hidden_size, cfg.projector_hidden_size, false);
    impl_->vision_proj = impl_->load_linear(st, stream, pfx + "vision_projection",
                                            cfg.text_hidden_size, cfg.projector_hidden_size, false);
    track_quant(impl_->adapter_fc1);
    track_quant(impl_->adapter_fc2);
    track_quant(impl_->vision_proj);

    if (max_quant_elems > 0) {
        impl_->d_w_tmp_bytes = max_quant_elems * sizeof(uint16_t);
        impl_->d_w_tmp = impl_->alloc_weight(impl_->d_w_tmp_bytes);
    }
    st.drop_pages();
}

MuseGlimmerVisionEncoder::~MuseGlimmerVisionEncoder() = default;

bool MuseGlimmerVisionEncoder::probe_image(const uint8_t* bytes, size_t len, int& grid_h, int& grid_w,
                                           int& num_tokens, std::string& err) const {
    if (!bytes || len == 0 || len > static_cast<size_t>(INT32_MAX)) {
        err = "Empty or oversized image buffer";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(bytes, static_cast<int>(len), &w, &h, &comp)) {
        const char* reason = stbi_failure_reason();
        err = std::string("Unsupported or corrupt image: ") + (reason ? reason : "decode failed");
        return false;
    }
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 ||
        static_cast<int64_t>(w) * static_cast<int64_t>(h) > 64LL * 1024LL * 1024LL) {
        err = "Image dimensions out of safe bounds (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    const auto& cfg = impl_->cfg;
    const int factor = cfg.patch_size * cfg.merge_size;
    const auto [target_h, target_w] = muse_vision::smart_resize(h, w, factor, cfg.max_image_tokens);
    grid_h = target_h / cfg.patch_size;
    grid_w = target_w / cfg.patch_size;
    num_tokens = (grid_h / cfg.merge_size) * (grid_w / cfg.merge_size);
    return true;
}

MuseGlimmerImageInput MuseGlimmerVisionEncoder::encode_image(const uint8_t* bytes, size_t len) {
    if (!bytes || len == 0 || len > static_cast<size_t>(INT32_MAX)) {
        throw std::runtime_error("MuseGlimmerVision: empty or oversized image buffer");
    }

    const uint64_t content_hash = muse_vision::fnv1a64(bytes, len);
    {
        std::lock_guard<std::mutex> lk(impl_->cache_mu);
        for (size_t i = 0; i < impl_->lru_cache.size(); ++i) {
            if (impl_->lru_cache[i].content_hash == content_hash) {
                if (i > 0) {
                    MuseGlimmerImageInput hit = impl_->lru_cache[i];
                    impl_->lru_cache.erase(impl_->lru_cache.begin() + static_cast<ptrdiff_t>(i));
                    impl_->lru_cache.insert(impl_->lru_cache.begin(), hit);
                }
                return impl_->lru_cache.front();
            }
        }
    }

    int probe_h = 0, probe_w = 0, probe_toks = 0;
    std::string probe_err;
    if (!probe_image(bytes, len, probe_h, probe_w, probe_toks, probe_err)) {
        throw std::runtime_error("MuseGlimmerVision: " + probe_err);
    }

    int src_w = 0, src_h = 0, src_comp = 0;
    unsigned char* raw_rgb = stbi_load_from_memory(bytes, static_cast<int>(len), &src_w, &src_h, &src_comp, 3);
    if (!raw_rgb) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::string("MuseGlimmerVision: failed to decode image: ") +
                                 (reason ? reason : "unknown error"));
    }

    const auto& cfg = impl_->cfg;
    const int factor = cfg.patch_size * cfg.merge_size;
    const auto [target_h, target_w] = muse_vision::smart_resize(src_h, src_w, factor, cfg.max_image_tokens);
    std::vector<float> rgb_01;
    try {
        muse_vision::resize_rgb_lanczos3(raw_rgb, src_w, src_h, target_w, target_h, rgb_01);
    } catch (...) {
        stbi_image_free(raw_rgb);
        throw;
    }
    stbi_image_free(raw_rgb);

    const int grid_h = target_h / cfg.patch_size;
    const int grid_w = target_w / cfg.patch_size;
    const int N_p = grid_h * grid_w;
    const int N_tok = (grid_h / cfg.merge_size) * (grid_w / cfg.merge_size);
    const int pad_k = cfg.pad_patch_k();

    const float inv_std[3] = {1.0f / cfg.image_std[0], 1.0f / cfg.image_std[1], 1.0f / cfg.image_std[2]};
    std::vector<uint16_t> patches_bf16;
    muse_vision::patchify_rgb_bf16_norm(rgb_01.data(), target_h, target_w, cfg.patch_size, cfg.patch_temporal,
                                        pad_k, cfg.image_mean.data(), inv_std, patches_bf16);

    std::vector<int32_t> idx4, win_idx, rev_idx, cu_win;
    std::vector<float> w4, cos_tbl, sin_tbl;
    muse_vision::build_bilinear_pos_weights(grid_h, grid_w, cfg.pos_emb_height, idx4, w4);
    muse_vision::build_window_index(grid_h, grid_w, cfg.pos_emb_height, win_idx, rev_idx, cu_win);
    muse_vision::build_vision_rope_cos_sin(grid_h, grid_w, win_idx, cfg.head_dim, cfg.rope_theta, cos_tbl, sin_tbl);
    const std::vector<int32_t> cu_full{0, N_p};

    MuseGlimmerImageInput result;
    result.grid_h = grid_h;
    result.grid_w = grid_w;
    result.num_tokens = N_tok;
    result.content_hash = content_hash;
    result.embeds_bf16.resize(static_cast<size_t>(N_tok) * static_cast<size_t>(cfg.text_hidden_size));

    impl_->run_forward(grid_h, grid_w, N_p, N_tok, patches_bf16, idx4, w4,
                       win_idx, rev_idx, cu_win, cu_full, cos_tbl, sin_tbl, result.embeds_bf16);

    {
        std::lock_guard<std::mutex> lk(impl_->cache_mu);
        for (size_t i = 0; i < impl_->lru_cache.size(); ++i) {
            if (impl_->lru_cache[i].content_hash == content_hash) {
                impl_->lru_cache.erase(impl_->lru_cache.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
        impl_->lru_cache.insert(impl_->lru_cache.begin(), result);
        if (impl_->lru_cache.size() > kImageCacheCapacity) {
            impl_->lru_cache.pop_back();
        }
    }
    return result;
}

MuseGlimmerImageInput MuseGlimmerVisionEncoder::encode_image_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("MuseGlimmerVision: failed to open image file '" + path + "'");
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("MuseGlimmerVision: empty image file '" + path + "'");
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("MuseGlimmerVision: failed to read image file '" + path + "'");
    }
    return encode_image(buf.data(), buf.size());
}

size_t MuseGlimmerVisionEncoder::weight_vram_bytes() const { return impl_->weight_bytes; }
int MuseGlimmerVisionEncoder::out_hidden_size() const { return impl_->cfg.text_hidden_size; }
int MuseGlimmerVisionEncoder::image_token_id() const { return impl_->cfg.image_token_id; }

} // namespace xe2
