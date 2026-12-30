// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// PEFT LoRA for the dense Qwen3.5 hybrid (--lora). The tensor readers are the ones of qwen4_lora.hpp; here are the names and shapes of a dense model:
// mlp.gate_proj / up_proj / down_proj instead of the shared expert. Everything that is not understood is refused: other modules (vision tower, lm_head,
// embeddings), DoRA magnitudes, ranks or alphas that differ from module to module, half pairs, wrong shapes, values that are not finite.

#include "qwen3_hybrid_layout.hpp"
#include "qwen4_lora.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class Q3LoraModule : int { InQKV, InZ, InA, InB, GdnOut, Q, K, V, O, Gate, Up, Down, Count };

struct Q3LoraShape {
    const char* path;
    int in = 0, out = 0;
    int layers = 0; // 1: linear_attention only, 2: full_attention only, 3: every layer
};

inline Q3LoraShape q3_lora_shape(Q3LoraModule m, const Q3Dims& g) {
    const int v = g.hv_d(), q = g.Hq * 2 * g.D, kv = g.Hkv * g.D;
    switch (m) {
        case Q3LoraModule::InQKV:  return {"linear_attn.in_proj_qkv", g.H, g.c_qkv(), 1};
        case Q3LoraModule::InZ:    return {"linear_attn.in_proj_z", g.H, v, 1};
        case Q3LoraModule::InA:    return {"linear_attn.in_proj_a", g.H, g.Hv, 1};
        case Q3LoraModule::InB:    return {"linear_attn.in_proj_b", g.H, g.Hv, 1};
        case Q3LoraModule::GdnOut: return {"linear_attn.out_proj", v, g.H, 1};
        case Q3LoraModule::Q:      return {"self_attn.q_proj", g.H, q, 2};
        case Q3LoraModule::K:      return {"self_attn.k_proj", g.H, kv, 2};
        case Q3LoraModule::V:      return {"self_attn.v_proj", g.H, kv, 2};
        case Q3LoraModule::O:      return {"self_attn.o_proj", g.q_n(), g.H, 2};
        case Q3LoraModule::Gate:   return {"mlp.gate_proj", g.H, g.I, 3};
        case Q3LoraModule::Up:     return {"mlp.up_proj", g.H, g.I, 3};
        case Q3LoraModule::Down:   return {"mlp.down_proj", g.I, g.H, 3};
        case Q3LoraModule::Count:  break;
    }
    throw std::runtime_error("Fail-closed: invalid Qwen3 LoRA module");
}

struct Q3LoraProjection {
    int layer = -1;
    Q3LoraModule module = Q3LoraModule::InQKV;
    int in = 0, out = 0;
    std::vector<float> a; // [rank, in]
    std::vector<float> b; // [out, rank]
};

struct Q3LoraAdapter {
    int rank = 0;
    double alpha = 0;
    float scale = 0; // alpha / rank (rsLoRA: alpha / sqrt(rank)) times --lora-scale
    std::vector<Q3LoraProjection> projections;
};

inline Q3LoraAdapter load_q3_lora_adapter(const std::string& dir, const Q3Dims& g, const std::vector<bool>& is_linear, float user_scale) {
    const auto fail = [&](const std::string& why) { throw std::runtime_error("Fail-closed: LoRA " + dir + ": " + why); };
    std::ifstream f(dir + "/adapter_config.json");
    if (!f) fail("cannot open adapter_config.json");
    const std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    JsonVal cfg;
    if (!JsonParser::try_parse_strict(txt, cfg, true) || cfg.type != JsonVal::Object) fail("adapter_config.json is no valid JSON");
    if (!cfg.has("peft_type") || cfg.at("peft_type").type != JsonVal::String || cfg.at("peft_type").str != "LORA") fail("peft_type must be LORA");
    const auto on = [&](const char* k) { return cfg.has(k) && cfg.at(k).type == JsonVal::Bool && cfg.at(k).as_bool(); };
    for (const char* k : {"rank_pattern", "alpha_pattern"})
        if (cfg.has(k) && cfg.at(k).type == JsonVal::Object && !cfg.at(k).obj.empty()) fail(std::string(k) + " is not supported");
    for (const char* k : {"use_dora", "fan_in_fan_out", "lora_bias"})
        if (on(k)) fail(std::string(k) + " is not supported");
    Q3LoraAdapter out;
    const int64_t r = detail::json_required_int(cfg, "r");
    if (r < 1 || r > kQwen4LoraMaxRank) fail("r must be in 1..128");
    out.rank = (int)r;
    if (!cfg.has("lora_alpha") || cfg.at("lora_alpha").type != JsonVal::Number || !(cfg.at("lora_alpha").num > 0)) fail("lora_alpha must be positive");
    out.alpha = cfg.at("lora_alpha").num;
    out.scale = (float)(out.alpha / (on("use_rslora") ? std::sqrt((double)r) : (double)r) * user_scale);
    if (!std::isfinite(out.scale)) fail("the scale is not finite");

    SafetensorsStore st;
    st.open_file(dir + "/adapter_model.safetensors");
    std::map<std::pair<int, int>, std::array<std::string, 2>> pairs;
    for (const auto& kv : st.tensors()) {
        const std::string& key = kv.first;
        size_t pos = std::string::npos;
        for (const char* p : {"base_model.model.model.language_model.layers.", "base_model.model.model.layers.", "base_model.model.language_model.layers."})
            if (key.rfind(p, 0) == 0) { pos = std::string(p).size(); break; }
        int layer = -1;
        if (pos == std::string::npos || !detail::parse_decimal_int(key, pos, layer) || pos >= key.size() || key[pos] != '.') fail("unknown tensor " + key);
        const std::string rest = key.substr(pos + 1);
        bool found = false;
        for (int m = 0; m < (int)Q3LoraModule::Count && !found; ++m) {
            const std::string path = q3_lora_shape((Q3LoraModule)m, g).path;
            for (int ab = 0; ab < 2 && !found; ++ab) {
                if (rest != path + (ab ? ".lora_B.weight" : ".lora_A.weight")) continue;
                auto& slot = pairs[{layer, m}][(size_t)ab];
                if (!slot.empty()) fail("tensor given twice: " + key);
                slot = key;
                found = true;
            }
        }
        if (!found) fail("unknown tensor " + key);
    }
    if (pairs.empty()) fail("no tensors");
    for (const auto& kv : pairs) {
        Q3LoraProjection p;
        p.layer = kv.first.first;
        p.module = (Q3LoraModule)kv.first.second;
        const Q3LoraShape s = q3_lora_shape(p.module, g);
        const std::string name = "layers." + std::to_string(p.layer) + "." + s.path;
        if (kv.second[0].empty() || kv.second[1].empty()) fail("only half of the pair for " + name);
        if (p.layer < 0 || p.layer >= (int)is_linear.size()) fail("no such layer: " + name);
        if (!(s.layers & (is_linear[(size_t)p.layer] ? 1 : 2))) fail("that layer has no such module: " + name);
        p.in = s.in;
        p.out = s.out;
        const TensorView& ta = st.get(kv.second[0]);
        const TensorView& tb = st.get(kv.second[1]);
        if (ta.shape != std::vector<int64_t>{r, s.in} || tb.shape != std::vector<int64_t>{s.out, r}) fail("wrong shape for " + name);
        p.a = detail::tensor_to_f32(ta, kv.second[0]);
        p.b = detail::tensor_to_f32(tb, kv.second[1]);
        for (const auto* v : {&p.a, &p.b})
            for (float x : *v)
                if (!std::isfinite(x)) fail("a value that is not finite in " + name);
        out.projections.push_back(std::move(p));
    }
    st.close_all();
    return out;
}

} // namespace xe2
