// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen3_lora.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

using namespace xe2;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            ++g_fail;                                                                    \
        } else {                                                                         \
            ++g_pass;                                                                    \
        }                                                                                \
    } while (0)

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_safetensors(const std::filesystem::path& path, const std::map<std::string, TensorEntry>& tensors) {
    std::string hdr = "{";
    size_t offset = 0;
    bool first = true;
    for (const auto& kv : tensors) {
        if (!first) hdr += ",";
        first = false;
        hdr += "\"" + kv.first + "\":{\"dtype\":\"" + kv.second.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < kv.second.shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(kv.second.shape[i]);
        }
        const size_t end = offset + kv.second.bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
        offset = end;
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize)hdr.size());
    for (const auto& kv : tensors) {
        f.write(reinterpret_cast<const char*>(kv.second.bytes.data()), (std::streamsize)kv.second.bytes.size());
    }
}

static std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

namespace fs = std::filesystem;
using Tensors = std::map<std::string, TensorEntry>;

static const std::string kRoot = "base_model.model.model.language_model.layers.";
static const std::string kConfig = R"({"peft_type":"LORA","r":2,"lora_alpha":4})";
static constexpr int kRank = 2;

// Layer 0 is linear attention, layer 1 full attention.
static Q3Dims dims() {
    Q3Dims d;
    d.H = 16; d.I = 32; d.Hq = 2; d.Hkv = 1; d.D = 16; d.Hk = 1; d.Hv = 1;
    return d;
}
static const std::vector<bool> kIsLinear = {true, false};

static TensorEntry f32(int rows, int cols, float first) {
    std::vector<float> v((size_t)rows * cols);
    for (size_t i = 0; i < v.size(); ++i) v[i] = first + (float)i;
    return {"F32", {rows, cols}, f32_bytes(v)};
}

static void add_pair(Tensors& t, const std::string& root, int layer, Q3LoraModule m) {
    const Q3LoraShape s = q3_lora_shape(m, dims());
    const std::string name = root + std::to_string(layer) + "." + s.path;
    t[name + ".lora_A.weight"] = f32(kRank, s.in, 1.0f);
    t[name + ".lora_B.weight"] = f32(s.out, kRank, 1000.0f);
}

static fs::path g_dir;

static Q3LoraAdapter load(const std::string& cfg, const Tensors& t, float scale = 1.0f) {
    std::ofstream(g_dir / "adapter_config.json") << cfg;
    write_safetensors(g_dir / "adapter_model.safetensors", t);
    return load_q3_lora_adapter(g_dir.string(), dims(), kIsLinear, scale);
}

static bool refused(const std::string& cfg, const Tensors& t, const std::string& why) {
    try {
        (void)load(cfg, t);
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(why) != std::string::npos) return true;
        std::cerr << "refused for another reason: " << e.what() << "\n";
    }
    return false;
}

static void test_every_module() {
    Tensors t;
    for (int m = 0; m < (int)Q3LoraModule::Count; ++m) {
        const int layers = q3_lora_shape((Q3LoraModule)m, dims()).layers;
        for (int l = 0; l < 2; ++l) if (layers & (kIsLinear[(size_t)l] ? 1 : 2)) add_pair(t, kRoot, l, (Q3LoraModule)m);
    }
    const Q3LoraAdapter ad = load(kConfig, t, 0.5f);
    CHECK(ad.rank == kRank && ad.scale == 1.0f, "scale is alpha / rank * user scale");
    CHECK(ad.projections.size() == t.size() / 2, "one projection per pair");
    for (const auto& p : ad.projections) {
        const Q3LoraShape s = q3_lora_shape(p.module, dims());
        CHECK(p.in == s.in && p.out == s.out, "shape of the module");
        CHECK((int)p.a.size() == kRank * s.in && p.a.front() == 1.0f && p.a[1] == 2.0f, "A is read row-major");
        CHECK((int)p.b.size() == kRank * s.out && p.b.front() == 1000.0f && p.b[1] == 1001.0f, "B is read row-major");
    }
    // The fused projections hold their parts side by side; the engine adds each pair at its column.
    const Q3Dims d = dims();
    const auto out = [&](Q3LoraModule m) { return q3_lora_shape(m, d).out; };
    CHECK(out(Q3LoraModule::InQKV) + out(Q3LoraModule::InZ) + out(Q3LoraModule::InA) + out(Q3LoraModule::InB) == d.in_proj_n(), "GDN input columns");
    CHECK(out(Q3LoraModule::Q) + out(Q3LoraModule::K) + out(Q3LoraModule::V) == d.qkv_gate_n(), "attention input columns");
}

static void test_names_and_scale() {
    for (const char* root : {"base_model.model.model.language_model.layers.", "base_model.model.model.layers.", "base_model.model.language_model.layers."}) {
        Tensors t;
        add_pair(t, root, 1, Q3LoraModule::Down);
        CHECK(load(kConfig, t).projections.size() == 1, std::string("prefix ") + root);
    }
    Tensors t;
    add_pair(t, kRoot, 1, Q3LoraModule::O);
    CHECK(std::fabs(load(R"({"peft_type":"LORA","r":2,"lora_alpha":4,"use_rslora":true})", t).scale - 4.0f / std::sqrt(2.0f)) < 1e-6f, "rsLoRA scale");
    CHECK(load(kConfig, t, 0.0f).scale == 0.0f, "--lora-scale 0");
}

static void test_refusals() {
    Tensors ok;
    add_pair(ok, kRoot, 1, Q3LoraModule::Q);
    CHECK(refused(R"({"peft_type":"IA3","r":2,"lora_alpha":4})", ok, "peft_type"), "other PEFT type");
    CHECK(refused(R"({"peft_type":"LORA","r":0,"lora_alpha":4})", ok, "r must be"), "rank 0");
    CHECK(refused(R"({"peft_type":"LORA","r":129,"lora_alpha":4})", ok, "r must be"), "rank above the kernels' limit");
    CHECK(refused(R"({"peft_type":"LORA","r":2})", ok, "lora_alpha"), "no alpha");
    CHECK(refused(R"({"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true})", ok, "use_dora"), "DoRA");
    CHECK(refused(R"({"peft_type":"LORA","r":2,"lora_alpha":4,"rank_pattern":{"q_proj":4}})", ok, "rank_pattern"), "rank per module");
    CHECK(refused(R"({"peft_type":"LORA","r":4,"lora_alpha":4})", ok, "wrong shape"), "rank does not match the tensors");
    CHECK(refused("{", ok, "no valid JSON"), "broken config");
    CHECK(refused(kConfig, {}, "no tensors"), "empty adapter");

    Tensors t = ok;
    t.erase(kRoot + "1.self_attn.q_proj.lora_B.weight");
    CHECK(refused(kConfig, t, "half of the pair"), "A without B");
    t = ok;
    t["base_model.model.lm_head.lora_A.weight"] = f32(kRank, 16, 0.0f);
    CHECK(refused(kConfig, t, "unknown tensor"), "lm_head");
    t = ok;
    t["base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight"] = f32(kRank, 16, 0.0f);
    CHECK(refused(kConfig, t, "unknown tensor"), "vision tower");
    t.clear();
    add_pair(t, kRoot, 0, Q3LoraModule::Q);
    CHECK(refused(kConfig, t, "no such module"), "q_proj on a linear-attention layer");
    t.clear();
    add_pair(t, kRoot, 2, Q3LoraModule::Down);
    CHECK(refused(kConfig, t, "no such layer"), "layer out of range");
    t = ok;
    t[kRoot + "1.self_attn.q_proj.lora_A.weight"] = f32(kRank, 16, std::numeric_limits<float>::infinity());
    CHECK(refused(kConfig, t, "not finite"), "infinite value");
}

int main() {
    g_dir = fs::temp_directory_path() / ("xe_test_qwen3_lora_cpu_" + std::to_string(::getpid()));
    fs::create_directories(g_dir);
    test_every_module();
    test_names_and_scale();
    test_refusals();
    fs::remove_all(g_dir);
    std::printf("QWEN3-LORA %s (%d checks, %d failed)\n", g_fail ? "FAIL" : "PASS", g_pass + g_fail, g_fail);
    return g_fail ? 1 : 0;
}
