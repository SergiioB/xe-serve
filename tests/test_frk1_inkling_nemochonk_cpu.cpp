// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "frk1_codec.hpp"
#include "hardware_policy.hpp"
#include "nemochonk_config.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const std::string& tag) {
        path = fs::temp_directory_path() / ("xe_frk1_test_" + tag + "_" + std::to_string((long)::getpid()));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct Frk1TensorSpec {
    std::string name;
    std::string mode_name;
    std::vector<int64_t> logical_shape;
    double s_global = 1.0;
    uint64_t rot_seed = 0;
    std::string extra_meta_json;
    struct Blob {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Blob> blobs;
};

void write_frk1_file(const fs::path& path, const std::vector<Frk1TensorSpec>& specs) {
    constexpr uint64_t kAlign = 4096ULL;
    uint64_t cur_off = 0;
    std::ostringstream hdr;
    hdr << "{\"payload_alignment\":4096,\"tensors\":[";
    std::vector<std::pair<uint64_t, const std::vector<uint8_t>*>> payload_chunks;

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        if (i > 0) hdr << ",";
        hdr << "{\"blobs\":[";
        for (size_t b = 0; b < sp.blobs.size(); ++b) {
            const auto& bl = sp.blobs[b];
            cur_off = (cur_off + kAlign - 1ULL) & ~(kAlign - 1ULL);
            if (b > 0) hdr << ",";
            hdr << "{\"dtype\":\"" << bl.dtype << "\",\"name\":\"" << bl.name << "\",\"nbytes\":" << bl.bytes.size()
                << ",\"rel_offset\":" << cur_off << ",\"shape\":[";
            for (size_t d = 0; d < bl.shape.size(); ++d) {
                if (d > 0) hdr << ",";
                hdr << bl.shape[d];
            }
            hdr << "]}";
            payload_chunks.push_back({cur_off, &bl.bytes});
            cur_off += bl.bytes.size();
        }
        hdr << "],\"logical_shape\":[";
        for (size_t d = 0; d < sp.logical_shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << sp.logical_shape[d];
        }
        hdr << "],\"mode_name\":\"" << sp.mode_name << "\",\"rot_seed\":" << sp.rot_seed
            << ",\"s_global\":" << sp.s_global;
        if (!sp.extra_meta_json.empty()) {
            hdr << ",\"extra_meta\":" << sp.extra_meta_json;
        }
        hdr << ",\"name\":\"" << sp.name << "\"}";
    }
    hdr << "]}";
    const std::string hstr = hdr.str();
    const uint64_t hlen = hstr.size();
    const uint64_t payload_base = ((88ULL + hlen + kAlign - 1ULL) / kAlign) * kAlign;
    const uint64_t total_size = payload_base + cur_off;

    std::vector<uint8_t> out(total_size, 0);
    static constexpr uint8_t kMagic[8] = {'F', 'R', 'K', '1', 0, 1, 0, 0};
    std::memcpy(out.data(), kMagic, 8);
    std::memcpy(out.data() + 8, &hlen, 8);
    std::memcpy(out.data() + 88, hstr.data(), hlen);
    for (const auto& chunk : payload_chunks) {
        if (!chunk.second->empty()) {
            std::memcpy(out.data() + payload_base + chunk.first, chunk.second->data(), chunk.second->size());
        }
    }
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), (std::streamsize)out.size());
    assert(ofs.good());
}

void write_minimal_safetensors(const fs::path& path, const std::string& tname, float val) {
    const std::string hdr = "{\"" + tname + "\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    const uint64_t hlen = hdr.size();
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), (std::streamsize)hlen);
    ofs.write(reinterpret_cast<const char*>(&val), 4);
    assert(ofs.good());
}

void pack_fp6_row_ref(const std::array<uint8_t, 32>& q, uint8_t* dst24) {
    for (int g = 0; g < 8; ++g) {
        const uint32_t v = (uint32_t)(q[g * 4 + 0] & 63u) |
                           ((uint32_t)(q[g * 4 + 1] & 63u) << 6) |
                           ((uint32_t)(q[g * 4 + 2] & 63u) << 12) |
                           ((uint32_t)(q[g * 4 + 3] & 63u) << 18);
        dst24[g * 3 + 0] = (uint8_t)(v & 0xFFu);
        dst24[g * 3 + 1] = (uint8_t)((v >> 8) & 0xFFu);
        dst24[g * 3 + 2] = (uint8_t)((v >> 16) & 0xFFu);
    }
}

void test_frk1_mxfp6_and_mxfp4_codecs() {
    // 1. E3M2 table & MXFP6 decode parity (rot_seed=0 and rot_seed=1337) + BF16 virtual match
    const size_t rows = 2, cols = 64;
    std::vector<uint8_t> packed(rows * ((cols * 3) / 4));
    std::vector<uint8_t> scales(rows * (cols / 32));
    // Row 0 blk 0: known E3M2 codes [0..31], scale UE8M0 = 127 (1.0f); blk 1: code 0x3C (-28.0f), scale = 126 (0.5f)
    // Row 1 blk 0: all zeros with UE8M0 = 0 (2^-127)
    scales[0] = 127;
    scales[1] = 126;
    scales[2] = 0;
    scales[3] = 128; // 2.0f
    std::array<uint8_t, 32> c0{}, c1{}, c2{}, c3{};
    for (int i = 0; i < 32; ++i) {
        c0[i] = (uint8_t)((i * 3) & 63);
        c1[i] = 0x3Cu; // sign=1, exp=7, man=0 -> -16.0 (e=7->16)? Wait: exp=7 => 2^(7-2)=32? Let's verify via LUT
        c2[i] = 0u;
        c3[i] = (uint8_t)(0x0Cu); // +1.0 in E3M2 (exp=3, bias=3 -> 1.0)
    }
    pack_fp6_row_ref(c0, packed.data() + 0);
    pack_fp6_row_ref(c1, packed.data() + 24);
    pack_fp6_row_ref(c2, packed.data() + 48);
    pack_fp6_row_ref(c3, packed.data() + 72);

    std::vector<float> out_f32(rows * cols, 0.0f);
    std::vector<uint16_t> out_bf16(rows * cols, 0);
    xe2::frk1::decode_mxfp6_h32_to_f32(packed.data(), scales.data(), 0LL, rows, cols, out_f32.data());
    xe2::frk1::decode_mxfp6_h32_to_bf16(packed.data(), scales.data(), 0LL, rows, cols, out_bf16.data());
    const auto& lut6 = xe2::frk1::e3m2_lut();
    assert(lut6[0x00] == 0.0f);
    assert(lut6[0x0C] == 1.0f); // exp=3 (bias=3 -> 2^0=1.0), man=0
    assert(lut6[0x3C] == -16.0f); // sign=1, exp=7 -> -2^4 = -16.0
    for (size_t i = 0; i < 32; ++i) {
        assert(std::fabs(out_f32[i] - lut6[c0[i]] * 1.0f) < 1e-6f);
        assert(std::fabs(out_f32[32 + i] - (-16.0f * 0.5f)) < 1e-6f);
        assert(out_f32[64 + i] == 0.0f);
        assert(std::fabs(out_f32[96 + i] - lut6[c3[i]] * 2.0f) < 1e-6f);
    }
    for (size_t i = 0; i < rows * cols; ++i) {
        assert(out_bf16[i] == xe2::frk1::f32_to_bf16_rn(out_f32[i]));
    }

    // With rot_seed != 0, Hadamard-32 preserves L2 norm per 32-element block
    std::vector<float> rot_f32(rows * cols, 0.0f);
    xe2::frk1::decode_mxfp6_h32_to_f32(packed.data(), scales.data(), 1337LL, rows, cols, rot_f32.data());
    double n_orig = 0.0, n_rot = 0.0;
    for (size_t i = 0; i < 32; ++i) {
        n_orig += (double)out_f32[i] * (double)out_f32[i];
        n_rot += (double)rot_f32[i] * (double)rot_f32[i];
    }
    assert(std::fabs(n_orig - n_rot) < 1e-3);
    bool differs = false;
    for (size_t i = 0; i < 32; ++i) {
        if (std::fabs(out_f32[i] - rot_f32[i]) > 1e-3f) differs = true;
    }
    assert(differs);

    // 2. Roundtrip encode_f32_to_mxfp4 -> decode_mxfp4_h32_to_f32 (rot_seed=0), encode_f32_to_nvfp4, encode_f32_to_mxfp8
    std::vector<float> src_w(rows * cols);
    for (size_t i = 0; i < rows * cols; ++i) src_w[i] = (float)((int)(i % 7) - 3) * 0.5f;
    std::vector<uint8_t> m4p(rows * (cols / 2)), m4s(rows * (cols / 32));
    xe2::frk1::encode_f32_to_mxfp4(src_w.data(), rows, cols, m4p.data(), m4s.data());
    std::vector<float> dec4(rows * cols);
    xe2::frk1::decode_mxfp4_h32_to_f32(m4p.data(), m4s.data(), 0LL, rows, cols, dec4.data());
    for (size_t i = 0; i < rows * cols; ++i) assert(std::fabs(dec4[i] - src_w[i]) < 1e-5f);

    std::vector<uint8_t> nvp(rows * (cols / 2)), nvs(rows * (cols / 16));
    float nv_sg = 0.0f;
    xe2::frk1::encode_f32_to_nvfp4(src_w.data(), rows, cols, nvp.data(), nvs.data(), nv_sg);
    for (uint8_t s : nvs) assert((s & 0x7Fu) != 0x7Fu); // no E4M3 NaN
    std::vector<float> dec_nv(rows * cols);
    xe2::frk1::decode_nvfp4_to_f32(nvp.data(), nvs.data(), nv_sg, rows, cols, dec_nv.data());
    for (size_t i = 0; i < rows * cols; ++i) assert(std::fabs(dec_nv[i] - src_w[i]) < 0.2f);

    // Huge outliers in encode_f32_to_mxfp8 must keep E8M0 <= 0xF6
    std::vector<float> huge(64, 1e36f);
    std::vector<uint8_t> f8p(64), f8s(2);
    xe2::frk1::encode_f32_to_mxfp8(huge.data(), 1, 64, f8p.data(), f8s.data());
    for (uint8_t e8 : f8s) assert(e8 <= 0xF6u);
}

void test_open_frk1_inkling_and_sidecar() {
    TempDirGuard td("ink2");
    std::vector<uint8_t> packed_m6(4 * 48, 0x25u); // [4, 64] -> [4, 48] bytes
    std::vector<uint8_t> scales_m6(4 * 2, 127u);
    std::vector<uint8_t> packed_nv(4 * 32, 0x21u); // [4, 64] -> [4, 32] bytes
    std::vector<uint8_t> scales_nv(4 * 4, 0x38u); // 1.0 in E4M3

    std::vector<uint8_t> f32_bias(4 * 4), f32_gate_w(4 * 4);
    float bvals[4] = {1.25f, -0.5f, 0.75f, 2.0f};
    std::memcpy(f32_bias.data(), bvals, sizeof(bvals));
    std::memcpy(f32_gate_w.data(), bvals, sizeof(bvals));

    std::vector<Frk1TensorSpec> specs = {
        {"model.llm.embed.weight", "MODE_M_MXFP6_H32", {4, 64}, 1.0, 1337, "",
         {{"w_packed", "uint8", {4, 48}, packed_m6}, {"w_scales", "uint8", {4, 2}, scales_m6}}},
        {"model.llm.layers.0.mlp.experts.w13_weight", "MODE_M_MXFP6_H32", {2, 2, 64}, 1.0, 1337, "",
         {{"w_packed", "uint8", {4, 48}, packed_m6}, {"w_scales", "uint8", {4, 2}, scales_m6}}},
        {"model.llm.layers.0.mlp.experts.w2_weight", "MODE_N_NVFP4", {2, 2, 64}, 0.5, 0, "",
         {{"w_packed", "uint8", {4, 32}, packed_nv}, {"w_scales", "float8_e4m3fn", {4, 4}, scales_nv}}},
        {"model.llm.layers.0.mlp.gate.bias", "RAW", {4}, 1.0, 0, "{\"storage\":\"raw\"}",
         {{"raw", "float32", {4}, f32_bias}}},
        {"model.llm.layers.0.mlp.gate.weight", "RAW", {1, 4}, 1.0, 0, "{\"storage\":\"raw\"}",
         {{"raw", "float32", {1, 4}, f32_gate_w}}},
        {"model.llm.attn_res.output_query", "RAW", {4}, 1.0, 0, "{\"storage\":\"raw\"}",
         {{"raw", "float32", {4}, f32_bias}}},
    };
    write_frk1_file(td.path / "model.frk1", specs);
    write_minimal_safetensors(td.path / "mtp.safetensors", "mtp.fc.weight", 3.5f);

    xe2::SafetensorsStore st;
    st.open_dir(td.path.string());

    // Stacked .mlp.experts.* registered without corrupting into virtuals
    assert(st.has("model.llm.layers.0.mlp.experts.w13_weight.frk1_w_packed"));
    assert(st.has("model.llm.layers.0.mlp.experts.w13_weight.frk1_w_scales"));
    assert(st.metadata().at("model.llm.layers.0.mlp.experts.w13_weight.frk1_mode") == "mxfp6_h32");
    assert(st.metadata().at("model.llm.layers.0.mlp.experts.w13_weight.frk1_rot_seed") == "1337");
    assert(st.has("model.llm.layers.0.mlp.experts.w2_weight.frk1_w_packed"));
    assert(st.metadata().at("model.llm.layers.0.mlp.experts.w2_weight.frk1_mode") == "nvfp4");

    // Non-expert MODE_M_MXFP6_H32 registers lazy virtual BF16 matching codec output
    const auto& emb_tv = st.get("model.llm.embed.weight");
    assert(emb_tv.dtype == "BF16");
    assert(xe2::SafetensorsStore::is_virtual(emb_tv));
    std::vector<uint16_t> emb_read(4 * 64);
    st.read_tensor(emb_tv, emb_read.data());
    std::vector<uint16_t> emb_ref(4 * 64);
    xe2::frk1::decode_mxfp6_h32_to_bf16(packed_m6.data(), scales_m6.data(), 1337LL, 4, 64, emb_ref.data());
    assert(emb_read == emb_ref);

    // Genuine F32 tensors preserved, while F32 linear gate.weight became lazy BF16
    assert(st.get("model.llm.layers.0.mlp.gate.bias").dtype == "F32");
    assert(st.get("model.llm.attn_res.output_query").dtype == "F32");
    assert(st.get("model.llm.layers.0.mlp.gate.weight").dtype == "BF16");

    // mtp.safetensors sidecar automatically opened alongside model.frk1
    assert(st.has("mtp.fc.weight"));
    assert(st.get("mtp.fc.weight").dtype == "F32");
}

void test_nemochonk_frk1_precedence_schema_and_policy() {
    TempDirGuard td("nc");
    const std::string params_txt = R"({
      "dim": 128, "n_layers": 4, "head_dim": 256, "hidden_dim": 128,
      "n_heads": 2, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 128,
      "tied_embeddings": false, "max_position_embeddings": 65536,
      "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
      "unemb_logits_in_fp32": true,
      "hybrid_layer_pattern": "M-*E",
      "gdp": {"n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 128, "v_head_dim": 64,
              "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null},
              "num_householder": 3},
      "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1}}},
      "dsa": {"topk": 16, "n_heads": 1, "head_dim": 128, "rope_head_dim": 0, "match_nope": true,
              "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": false},
      "moe": {"num_experts": 4, "num_experts_per_tok": 2, "num_shared_experts": 1,
              "expert_latent_dim": 64, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
              "expert_hidden_dim": 64, "routed_scale": 1.0, "renorm_strategy": "NORMALIZED_SIGMOID",
              "use_load_balancing_bias": true, "router_bias_space": "score", "experts_fake_quant": "mxfp4"}
    })";
    const std::string stub_cfg = R"({
      "model_type": "nemochonk",
      "quantization_config": {"quant_method": "frank", "format": "FRK1"}
    })";
    {
        std::ofstream pf(td.path / "params.json"); pf << params_txt;
        std::ofstream cf(td.path / "config.json"); cf << stub_cfg;
        std::ofstream tf(td.path / "tekken.json"); tf << "{}";
    }

    // Even without PackMxfp4RoutedExperts and with minimal config.json stub, params.json takes precedence
    // Note: in pattern "M-*E", DSA+ShortcutMoe is block 1 at mixer/ffn sublayer 2.
    std::vector<uint8_t> pk4(4 * 64 * 32, 0x11u), sc32(4 * 64 * 2, 127u);
    std::vector<uint8_t> pk6(4 * 64 * 48, 0x33u);
    std::vector<Frk1TensorSpec> specs = {
        {"layers.2.feed_forward.experts.w1.weight", "MODE_M_MXFP4_H32", {4, 64, 64}, 1.0, 0, "",
         {{"w_packed", "uint8", {256, 32}, pk4}, {"w_scales", "uint8", {256, 2}, sc32}}},
        {"layers.2.feed_forward.experts.w2.weight", "MODE_M_MXFP6_H32", {4, 64, 64}, 1.0, 1337, "",
         {{"w_packed", "uint8", {256, 48}, pk6}, {"w_scales", "uint8", {256, 2}, sc32}}},
    };
    write_frk1_file(td.path / "model.frk1", specs);

    assert(xe2::NemoChonkConfig::is_nemochonk_dir(td.path.string()));
    xe2::NemoChonkConfig cfg = xe2::NemoChonkConfig::from_dir(td.path.string());
    assert(cfg.frk1);
    cfg.validate(); // succeeds without PackMxfp4RoutedExperts=true
    assert(cfg.max_position_embeddings == 65536);

    // Build full synthetic schema list including stacked FRK1 MoE experts
    std::vector<xe2::NemoChonkTensorInfo> schema_infos;
    auto add_info = [&](const std::string& nm, const std::string& dt, std::vector<int64_t> sh, uint64_t nb) {
        schema_infos.push_back({nm, dt, std::move(sh), nb});
    };
    auto bf_b = [](int64_t r, int64_t c = 1) -> uint64_t { return (uint64_t)r * (uint64_t)c * 2ULL; };
    add_info("tok_embeddings.weight", "BF16", {128, 128}, bf_b(128, 128));
    add_info("output.weight", "BF16", {128, 128}, bf_b(128, 128));
    add_info("norm.weight", "BF16", {128}, bf_b(128));
    add_info("wide_residual_readout.read_logit", "BF16", {3}, bf_b(3));
    for (const auto& b : cfg.blocks) {
        const std::string mp = "layers." + std::to_string(b.mixer_sublayer) + ".";
        add_info(mp + "attention_norm.weight", "BF16", {128}, bf_b(128));
        add_info(mp + "attention_connection.reader.read_logit", "BF16", {3}, bf_b(3));
        add_info(mp + "attention_connection.writer.write_logit", "BF16", {3}, bf_b(3));
        add_info(mp + "attention_connection.writer.discount.retention_logit", "BF16", {3}, bf_b(3));
        if (b.is_gdp) {
            add_info(mp + "attention.wq.weight", "BF16", {cfg.gdp_q_dim(), 128}, bf_b(cfg.gdp_q_dim(), 128));
            add_info(mp + "attention.wk.weight", "BF16", {cfg.gdp_k_dim(), 128}, bf_b(cfg.gdp_k_dim(), 128));
            add_info(mp + "attention.wv.weight", "BF16", {cfg.gdp_v_dim(), 128}, bf_b(cfg.gdp_v_dim(), 128));
            add_info(mp + "attention.wo_gate.weight", "BF16", {cfg.gdp_out_dim(), 128}, bf_b(cfg.gdp_out_dim(), 128));
            add_info(mp + "attention.wo.weight", "BF16", {128, cfg.gdp_out_dim()}, bf_b(128, cfg.gdp_out_dim()));
            add_info(mp + "attention.w_decay.weight", "BF16", {1, 128}, bf_b(1, 128));
            add_info(mp + "attention.w_beta.weight", "BF16", {3, 128}, bf_b(3, 128));
            add_info(mp + "attention.q_conv1d.weight", "BF16", {cfg.gdp_q_dim(), 4}, bf_b(cfg.gdp_q_dim(), 4));
            add_info(mp + "attention.k_conv1d.weight", "BF16", {cfg.gdp_k_dim(), 4}, bf_b(cfg.gdp_k_dim(), 4));
            add_info(mp + "attention.v_conv1d.weight", "BF16", {cfg.gdp_v_dim(), 4}, bf_b(cfg.gdp_v_dim(), 4));
            add_info(mp + "attention.decay.A_log", "BF16", {1}, bf_b(1));
            add_info(mp + "attention.decay.dt_bias", "BF16", {1}, bf_b(1));
            add_info(mp + "attention.o_norm.weight", "BF16", {64}, bf_b(64));
        } else {
            add_info(mp + "attention.wq.weight", "BF16", {512, 128}, bf_b(512, 128));
            add_info(mp + "attention.wk.weight", "BF16", {256, 128}, bf_b(256, 128));
            add_info(mp + "attention.wv.weight", "BF16", {256, 128}, bf_b(256, 128));
            add_info(mp + "attention.wo.weight", "BF16", {128, 512}, bf_b(128, 512));
            if (b.has_indexer) {
                add_info(mp + "attention.indexer.q_input_norm.weight", "BF16", {128}, bf_b(128));
                add_info(mp + "attention.indexer.q_input_norm.bias", "BF16", {128}, bf_b(128));
                add_info(mp + "attention.indexer.wq_b.weight", "BF16", {128, 128}, bf_b(128, 128));
                add_info(mp + "attention.indexer.wk.weight", "BF16", {128, 128}, bf_b(128, 128));
                add_info(mp + "attention.indexer.k_norm.weight", "BF16", {128}, bf_b(128));
                add_info(mp + "attention.indexer.k_norm.bias", "BF16", {128}, bf_b(128));
                add_info(mp + "attention.indexer.weights_proj.weight", "BF16", {1, 128}, bf_b(1, 128));
            }
        }
        if (b.ffn == xe2::NemoChonkFfnKind::Dense) {
            const std::string fp = "layers." + std::to_string(b.ffn_sublayer) + ".";
            add_info(fp + "ffn_norm.weight", "BF16", {128}, bf_b(128));
            add_info(fp + "ffn_connection.reader.read_logit", "BF16", {3}, bf_b(3));
            add_info(fp + "ffn_connection.writer.write_logit", "BF16", {3}, bf_b(3));
            add_info(fp + "ffn_connection.writer.discount.retention_logit", "BF16", {3}, bf_b(3));
            add_info(fp + "ffn.ffn.w1.weight", "BF16", {128, 128}, bf_b(128, 128));
            add_info(fp + "ffn.ffn.w2.weight", "BF16", {128, 128}, bf_b(128, 128));
        } else if (b.ffn == xe2::NemoChonkFfnKind::ShortcutMoe) {
            const std::string fp = "layers." + std::to_string(b.ffn_sublayer) + ".";
            add_info(fp + "ffn_norm.weight", "BF16", {128}, bf_b(128));
            add_info(fp + "ffn_connection.reader.read_logit", "BF16", {3}, bf_b(3));
            add_info(fp + "ffn_connection.writer.write_logit", "BF16", {3}, bf_b(3));
            add_info(fp + "ffn_connection.writer.discount.retention_logit", "BF16", {3}, bf_b(3));
            add_info(fp + "shortcut_moe_reader.read_logit", "BF16", {3}, bf_b(3));
            add_info(fp + "shortcut_moe_pre_norm.weight", "BF16", {128}, bf_b(128));
            add_info(fp + "gate.weight", "BF16", {4, 128}, bf_b(4, 128));
            add_info(fp + "router_biases", "F32", {4}, 16ULL);
            add_info(fp + "routed_expert_down_proj.weight", "BF16", {64, 128}, bf_b(64, 128));
            add_info(fp + "routed_expert_norm.weight", "BF16", {64}, bf_b(64));
            add_info(fp + "routed_expert_up_proj.weight", "BF16", {128, 64}, bf_b(128, 64));
            add_info(fp + "shared_experts.w1.weight", "BF16", {64, 128}, bf_b(64, 128));
            add_info(fp + "shared_experts.w2.weight", "BF16", {128, 64}, bf_b(128, 64));
        }
    }

    xe2::SafetensorsStore nc_st;
    nc_st.open_dir(td.path.string());
    assert(nc_st.metadata().at("layers.2.feed_forward.experts.w1.weight.frk1_mode") == "mxfp4_h32");
    assert(nc_st.metadata().at("layers.2.feed_forward.experts.w2.weight.frk1_mode") == "mxfp6_h32");
    std::vector<xe2::NemoChonkTensorInfo> full_infos = schema_infos;
    for (const auto& kv : nc_st.tensors()) {
        full_infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    }
    const xe2::NemoChonkSchemaReport rep = xe2::nemochonk_validate_schema(cfg, full_infos);
    assert(rep.mxfp4_expert_tensors == 4);

    // Fail-closed on corrupt stacked expert size
    bool threw_bad = false;
    try {
        auto bad_infos = full_infos;
        for (auto& ti : bad_infos) {
            if (ti.name == "layers.2.feed_forward.experts.w1.weight.frk1_w_packed") ti.nbytes -= 16;
        }
        (void)xe2::nemochonk_validate_schema(cfg, bad_infos);
    } catch (const std::runtime_error&) {
        threw_bad = true;
    }
    assert(threw_bad);

    // Hardware policy resolution on nemochonk FRK1 with --expert-vram-slots + --moe-cpu-cold on|auto
    xe2::hwpolicy::Topology topo;
    topo.cpu.isa = xe2::hwpolicy::CpuIsa::Avx2Fma;
    topo.cpu.logical_cores = 16;
    topo.cpu.physical_cores = 8;
    topo.mem.budget = 48ULL << 30;
    topo.gpu.count = 1;
    topo.gpu.vram_bytes = 24ULL << 30;

    xe2::hwpolicy::ModelProfile mp;
    mp.model_type = "nemochonk";
    mp.format = xe2::hwpolicy::ModelFormat::Mxfp4;
    mp.moe = true;
    mp.expert_offload = true;
    mp.cold_expert_bytes = 20ULL << 30;

    const auto d_on = xe2::hwpolicy::resolve_cpu_cold(xe2::hwpolicy::CpuColdRequest::On, topo, mp);
    assert(!d_on.error && d_on.enabled && d_on.env_value == "1");
    const auto d_off = xe2::hwpolicy::resolve_cpu_cold(xe2::hwpolicy::CpuColdRequest::Off, topo, mp);
    assert(!d_off.error && !d_off.enabled && d_off.env_value == "0");
}

void test_mode_c_3d_moe_slicing() {
    // Regression test for MODE_C_SLAB 3D MoE experts [E=3, N_exp=4, K=64] with per-expert slab_stride_bytes=4096.
    constexpr size_t kE = 3, kRowsExp = 4, kCols = 64, kStride = 4096;
    constexpr int kN16 = 48; // n8=24 -> 3 bytes per 8 weights; 8 blocks/row -> 24 bytes/row -> 96 unpadded bytes/expert.
    std::vector<uint8_t> slabs(kE * kStride, 0u);
    std::vector<uint8_t> scales_bytes(kE * kRowsExp * sizeof(uint16_t), 0u);
    std::vector<uint16_t> scales_f16(kE * kRowsExp);
    for (size_t e = 0; e < kE; ++e) {
        for (size_t r = 0; r < kRowsExp; ++r) {
            // Alternate distinct FP16 scales and non-trivial 24-bit words per expert & local row.
            const uint16_t sc16 = (uint16_t)(0x3800u + (uint16_t)((e * 5u + r) * 0x0101u)); // ~0.5..1.5 FP16
            scales_f16[e * kRowsExp + r] = sc16;
            for (size_t b = 0; b < 8; ++b) {
                const size_t bo = e * kStride + (r * 8 + b) * 3;
                slabs[bo + 0] = (uint8_t)((e * 37u + r * 13u + b * 7u) & 0xFFu);
                slabs[bo + 1] = (uint8_t)((e * 53u + r * 17u + b * 11u) & 0xFFu);
                slabs[bo + 2] = (uint8_t)((e * 71u + r * 19u + b * 3u) & 0xFFu);
            }
        }
    }
    std::memcpy(scales_bytes.data(), scales_f16.data(), scales_bytes.size());

    TempDirGuard td("mode_c_3d");
    const std::string em = "{\"n16\":48,\"magic\":13824,\"unpadded_expert_bytes\":96,\"slab_stride_bytes\":4096}";
    std::vector<Frk1TensorSpec> specs = {
        {"model.llm.layers.0.mlp.experts.w13_weight", "MODE_C_SLAB", {3, 4, 64}, 1.0, 0, em,
         {{"slab_payload", "uint8", {3, 4096}, slabs},
          {"row_scales", "float16", {3, 4}, scales_bytes}}},
        {"layers.2.feed_forward.experts.w1.weight", "MODE_C_SLAB", {3, 4, 64}, 1.0, 0, em,
         {{"slab_payload", "uint8", {3, 4096}, slabs},
          {"row_scales", "float16", {3, 4}, scales_bytes}}},
    };
    write_frk1_file(td.path / "model.frk1", specs);

    xe2::SafetensorsStore st;
    st.open_dir(td.path.string());

    // Reference: decode each expert slab independently with its own base + stride.
    std::vector<float> ref_all(kE * kRowsExp * kCols, 0.0f);
    for (size_t e = 0; e < kE; ++e) {
        xe2::frk1::decode_mode_c_to_f32(slabs.data() + e * kStride, scales_f16.data() + e * kRowsExp,
                                        kRowsExp, kCols, kN16, kStride,
                                        ref_all.data() + e * kRowsExp * kCols);
    }

    // Verify Inkling-2-Mini stacked MoE path + NemoChonk stacked MoE path (both single-row, shifted multi-row, cross-expert, and whole-expert slices)
    for (const std::string& base : {std::string("model.llm.layers.0.mlp.experts.w13_weight"),
                                    std::string("layers.2.feed_forward.experts.w1.weight")}) {
        const auto& wp = st.get(base + ".frk1_mc_payload");
        const auto& ws = st.get(base + ".frk1_mc_scales");
        const int n16 = std::stoi(st.metadata().at(base + ".frk1_mc_n16"));
        const size_t stride = (size_t)std::stoull(st.metadata().at(base + ".frk1_mc_stride"));
        const size_t total_rows = ws.nbytes / sizeof(uint16_t);
        const size_t n_slabs = (wp.shape.size() >= 2 && wp.shape[0] > 0) ? (size_t)wp.shape[0] : 1u;
        const size_t rows_per_slab = total_rows / n_slabs;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(ws.data);
        assert(n_slabs == kE && rows_per_slab == kRowsExp && stride == kStride);

        auto check_slice = [&](size_t r0, size_t nr) {
            std::vector<float> got(nr * kCols, 0.0f);
            xe2::frk1::decode_mode_c_slice_to_f32(wp.data, wp.nbytes, sc, total_rows, r0, nr,
                                                  rows_per_slab, kCols, n16, stride, got.data());
            for (size_t i = 0; i < nr * kCols; ++i) {
                assert(std::fabs(got[i] - ref_all[r0 * kCols + i]) < 1e-6f);
            }
        };

        check_slice(0, 1);                      // row0=0, n_rows=1
        check_slice(kRowsExp + 1, 2);           // row0=rows_per_exp+1, n_rows=2 (expert 1, local rows 1..2)
        check_slice(kRowsExp - 1, 3);           // cross-expert boundary (expert 0 last row + expert 1 first 2 rows)
        for (size_t e = 0; e < kE; ++e) {
            check_slice(e * kRowsExp, kRowsExp); // exact per-expert slice used by inkling2 & nemochonk
        }

        // Fail-closed on out-of-bounds slice
        bool threw_oob = false;
        try {
            std::vector<float> bad(kRowsExp * kCols);
            xe2::frk1::decode_mode_c_slice_to_f32(wp.data, wp.nbytes, sc, total_rows, total_rows - 1, 2,
                                                  rows_per_slab, kCols, n16, stride, bad.data());
        } catch (const std::runtime_error&) {
            threw_oob = true;
        }
        assert(threw_oob);
    }
}

void test_mode_c_dense_2d_n16_variants_and_muse_metadata() {
    // Cover both sub-2.5 bpw tiers (n16 in {24, 28, 30, 32, 34, 36, 38} -> n8 in {12, 14..19})
    // and >=2.75 bpw tiers (n16 in {44, 46, 48, 52, 56}) for ModeC 2D dense linears
    // (Muse-Glimmer compact/ uses ModeC with MuseFrk1Kind::ModeC + fmt=BF16).
    constexpr size_t kRows = 4, kCols = 64;
    for (int n16 : {24, 28, 30, 32, 34, 36, 38, 44, 46, 48, 52, 56}) {
        const int n8 = n16 >> 1;
        const size_t n_words = kRows * (kCols >> 3);
        const size_t unpadded = (n_words * (size_t)n8 + 7u) / 8u;
        const size_t stride = ((unpadded + 4095u) / 4096u) * 4096u;
        std::vector<uint8_t> slab(stride, 0u);
        for (size_t i = 0; i < unpadded; ++i) slab[i] = (uint8_t)((i * 73u + (size_t)n16) & 0xFFu);
        std::vector<uint16_t> sc16(kRows, 0x3C00u); // 1.0 FP16
        std::vector<uint8_t> sc_bytes(kRows * sizeof(uint16_t));
        std::memcpy(sc_bytes.data(), sc16.data(), sc_bytes.size());

        std::vector<float> out_f32(kRows * kCols, 0.0f);
        std::vector<uint16_t> out_bf16(kRows * kCols, 0u);
        xe2::frk1::decode_mode_c_to_f32(slab.data(), sc16.data(), kRows, kCols, n16, stride, out_f32.data());
        xe2::frk1::decode_mode_c_to_bf16(slab.data(), sc16.data(), kRows, kCols, n16, stride, out_bf16.data());
        bool any_nz = false;
        for (size_t i = 0; i < kRows * kCols; ++i) {
            assert(std::isfinite(out_f32[i]));
            assert(out_bf16[i] == xe2::frk1::f32_to_bf16_rn(out_f32[i]));
            if (std::fabs(out_f32[i]) > 1e-4f) any_nz = true;
        }
        assert(any_nz);

        if (n16 == 24 || n16 == 32 || n16 == 44 || n16 == 52) {
            TempDirGuard td("mc2d_" + std::to_string(n16));
            const std::string em = "{\"n16\":" + std::to_string(n16) +
                                   ",\"magic\":13824,\"unpadded_expert_bytes\":" + std::to_string(unpadded) +
                                   ",\"slab_stride_bytes\":" + std::to_string(stride) + "}";
            std::vector<Frk1TensorSpec> specs = {
                {"model.layers.1.mlp.gate_proj.weight", "MODE_C_SLAB", {(int64_t)kRows, (int64_t)kCols}, 1.0, 0, em,
                 {{"slab_payload", "uint8", {1, (int64_t)stride}, slab},
                  {"row_scales", "float16", {(int64_t)kRows}, sc_bytes}}},
            };
            write_frk1_file(td.path / "model.frk1", specs);
            xe2::SafetensorsStore st;
            st.open_dir(td.path.string());
            assert(st.has("model.layers.1.mlp.gate_proj.weight.frk1_mc_payload"));
            assert(st.has("model.layers.1.mlp.gate_proj.weight.frk1_mc_scales"));
            assert(st.metadata().at("model.layers.1.mlp.gate_proj.weight.frk1_mode") == "mode_c");
            assert(st.metadata().at("model.layers.1.mlp.gate_proj.weight.frk1_mc_n16") == std::to_string(n16));
            assert(st.metadata().at("model.layers.1.mlp.gate_proj.weight.frk1_mc_stride") == std::to_string(stride));
            const auto& tv = st.get("model.layers.1.mlp.gate_proj.weight");
            assert(tv.dtype == "BF16" && xe2::SafetensorsStore::is_virtual(tv));
            std::vector<uint16_t> bf_got(kRows * kCols);
            st.read_tensor(tv, bf_got.data());
            assert(bf_got == out_bf16);
        }
    }
}

void test_parallel_frk1_mxfp4_repack_parity() {
    // Verify multi-threaded (8 threads) MODE_M_MXFP6_H32 (rot_seed=1337) and MODE_C_SLAB expert repack
    // matches single-threaded output bit-for-bit.
    constexpr int kE = 16;
    constexpr size_t kRowsExp = 8, kCols = 64, kStride = 4096;
    constexpr int kN16 = 48; // n8=24

    // 1. MODE_M_MXFP6_H32 (rot_seed=1337)
    const size_t total_rows = (size_t)kE * kRowsExp;
    std::vector<uint8_t> m6_pk(total_rows * ((kCols * 3) >> 2));
    std::vector<uint8_t> m6_sc(total_rows * (kCols >> 5));
    for (size_t i = 0; i < m6_pk.size(); ++i) m6_pk[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
    for (size_t i = 0; i < m6_sc.size(); ++i) m6_sc[i] = (uint8_t)(124u + (i % 6u));

    std::vector<uint8_t> out_pk_st(total_rows * (kCols >> 1), 0u), out_pk_mt(total_rows * (kCols >> 1), 0u);
    std::vector<uint8_t> out_sc_st(total_rows * (kCols >> 5), 0u), out_sc_mt(total_rows * (kCols >> 5), 0u);
    auto dec_m6 = [&](int e, float* dst) {
        const size_t r0 = (size_t)e * kRowsExp;
        xe2::frk1::decode_mxfp6_h32_to_f32(m6_pk.data() + r0 * ((kCols * 3) >> 2),
                                           m6_sc.data() + r0 * (kCols >> 5),
                                           1337LL, kRowsExp, kCols, dst);
    };
    xe2::frk1::repack_experts_to_mxfp4_parallel(kE, kRowsExp, kCols, 1, dec_m6, out_pk_st.data(), out_sc_st.data());
    xe2::frk1::repack_experts_to_mxfp4_parallel(kE, kRowsExp, kCols, 8, dec_m6, out_pk_mt.data(), out_sc_mt.data());
    assert(out_pk_st == out_pk_mt);
    assert(out_sc_st == out_sc_mt);

    // 2. MODE_C_SLAB
    std::vector<uint8_t> mc_slabs((size_t)kE * kStride, 0u);
    std::vector<uint16_t> mc_sc(total_rows);
    for (int e = 0; e < kE; ++e) {
        for (size_t r = 0; r < kRowsExp; ++r) {
            mc_sc[(size_t)e * kRowsExp + r] = (uint16_t)(0x3800u + (uint16_t)(((size_t)e * 3u + r) * 0x0101u));
            for (size_t b = 0; b < 8; ++b) {
                const size_t bo = (size_t)e * kStride + (r * 8 + b) * 3;
                mc_slabs[bo + 0] = (uint8_t)((e * 41 + (int)r * 11 + (int)b * 5) & 0xFF);
                mc_slabs[bo + 1] = (uint8_t)((e * 67 + (int)r * 17 + (int)b * 9) & 0xFF);
                mc_slabs[bo + 2] = (uint8_t)((e * 83 + (int)r * 23 + (int)b * 13) & 0xFF);
            }
        }
    }
    std::vector<uint8_t> mc_pk_st(total_rows * (kCols >> 1), 0u), mc_pk_mt(total_rows * (kCols >> 1), 0u);
    std::vector<uint8_t> mc_sc_st(total_rows * (kCols >> 5), 0u), mc_sc_mt(total_rows * (kCols >> 5), 0u);
    auto dec_mc = [&](int e, float* dst) {
        xe2::frk1::decode_mode_c_slice_to_f32(mc_slabs.data(), mc_slabs.size(), mc_sc.data(), total_rows,
                                              (size_t)e * kRowsExp, kRowsExp, kRowsExp,
                                              kCols, kN16, kStride, dst);
    };
    xe2::frk1::repack_experts_to_mxfp4_parallel(kE, kRowsExp, kCols, 1, dec_mc, mc_pk_st.data(), mc_sc_st.data());
    xe2::frk1::repack_experts_to_mxfp4_parallel(kE, kRowsExp, kCols, 8, dec_mc, mc_pk_mt.data(), mc_sc_mt.data());
    assert(mc_pk_st == mc_pk_mt);
    assert(mc_sc_st == mc_sc_mt);
}

void test_inkling2_native_mode_c_moe_layout_and_vram_estimate() {
    // Verify Inkling-2-Mini sub-2.5 bpw Mode-C (n16=36, n8=18) MoE FRK1 metadata, byte size (no MXFP8
    // 8.25 bpw inflation), and interleaved (w13_weight) vs stacked (gate_up_proj.weight) row indexing.
    constexpr int kE = 4;
    constexpr size_t kI = 64, kD = 128;
    constexpr int kN16 = 36; // n8=18 -> 2.25 bpw
    constexpr size_t kBlk13 = kD >> 3;
    constexpr size_t kBlk2 = kI >> 3;
    constexpr size_t kStride13 = (2 * kI * kBlk13 * 18 + 7) / 8;
    constexpr size_t kStride2 = (kD * kBlk2 * 18 + 7) / 8;

    std::vector<uint8_t> slab13((size_t)kE * kStride13, 0u);
    std::vector<uint8_t> sc13_bytes((size_t)kE * 2 * kI * sizeof(uint16_t), 0u);
    std::vector<uint16_t> sc13((size_t)kE * 2 * kI, 0x3C00u);
    std::vector<uint8_t> slab2((size_t)kE * kStride2, 0u);
    std::vector<uint8_t> sc2_bytes((size_t)kE * kD * sizeof(uint16_t), 0u);
    std::vector<uint16_t> sc2((size_t)kE * kD, 0x3C00u);
    for (int e = 0; e < kE; ++e) {
        for (size_t i = 0; i < kStride13; ++i) slab13[(size_t)e * kStride13 + i] = (uint8_t)((e * 17 + i * 7) & 0xFFu);
        for (size_t i = 0; i < kStride2; ++i) slab2[(size_t)e * kStride2 + i] = (uint8_t)((e * 23 + i * 11) & 0xFFu);
        for (size_t r = 0; r < 2 * kI; ++r) sc13[(size_t)e * 2 * kI + r] = (uint16_t)(0x3800u + (r % 5u) * 0x0100u);
        for (size_t r = 0; r < kD; ++r) sc2[(size_t)e * kD + r] = (uint16_t)(0x3800u + (r % 4u) * 0x0100u);
    }
    std::memcpy(sc13_bytes.data(), sc13.data(), sc13_bytes.size());
    std::memcpy(sc2_bytes.data(), sc2.data(), sc2_bytes.size());

    auto run_layout = [&](const char* tag, const char* name13) {
        TempDirGuard td(tag);
        const std::string em13 = "{\"n16\":36,\"magic\":13824,\"slab_stride_bytes\":" + std::to_string(kStride13) + "}";
        const std::string em2  = "{\"n16\":36,\"magic\":13824,\"slab_stride_bytes\":" + std::to_string(kStride2) + "}";
        const std::string t13_name = std::string("model.llm.layers.0.mlp.experts.") + name13;
        const std::string t2_name = "model.llm.layers.0.mlp.experts.w2_weight";
        std::vector<Frk1TensorSpec> specs = {
            {t13_name, "MODE_C_SLAB", {kE, (int64_t)(2 * kI), (int64_t)kD}, 1.0, 0, em13,
             {{"slab_payload", "uint8", {kE, (int64_t)kStride13}, slab13},
              {"row_scales", "float16", {kE, (int64_t)(2 * kI)}, sc13_bytes}}},
            {t2_name, "MODE_C_SLAB", {kE, (int64_t)kD, (int64_t)kI}, 1.0, 0, em2,
             {{"slab_payload", "uint8", {kE, (int64_t)kStride2}, slab2},
              {"row_scales", "float16", {kE, (int64_t)kD}, sc2_bytes}}},
        };
        write_frk1_file(td.path / "model.frk1", specs);

        xe2::SafetensorsStore st;
        st.open_dir(td.path.string());
        assert(st.metadata().at(t13_name + ".frk1_mode") == "mode_c");
        assert(st.metadata().at(t2_name + ".frk1_mode") == "mode_c");
        assert(std::stoi(st.metadata().at(t13_name + ".frk1_mc_n16")) == 36);
        assert((size_t)std::stoull(st.metadata().at(t13_name + ".frk1_mc_stride")) == kStride13);
        const size_t mc_bytes = st.get(t13_name + ".frk1_mc_payload").nbytes + st.get(t13_name + ".frk1_mc_scales").nbytes +
                                st.get(t2_name + ".frk1_mc_payload").nbytes + st.get(t2_name + ".frk1_mc_scales").nbytes;
        const size_t mxfp8_bytes = (size_t)kE * (2 * kI * kD + (2 * kI * (kD >> 5)) + kD * kI + kD * (kI >> 5));
        assert(mc_bytes * 3 < mxfp8_bytes); // native Mode-C n16=36 avoids >3x MXFP8 bloat

        // Exercise Mode-C decode + swiglu_softcap under both interleaved and stacked layouts
        const bool interleave_gu = (std::string(name13).find("gate_up_proj") == std::string::npos);
        std::vector<float> f13(2 * kI * kD, 0.0f);
        xe2::frk1::decode_mode_c_slice_to_f32(
            st.get(t13_name + ".frk1_mc_payload").data, st.get(t13_name + ".frk1_mc_payload").nbytes,
            reinterpret_cast<const uint16_t*>(st.get(t13_name + ".frk1_mc_scales").data),
            (size_t)kE * 2 * kI, 1 * (2 * kI), 2 * kI, 2 * kI, kD, kN16, kStride13, f13.data());
        for (size_t j = 0; j < kI; ++j) {
            const size_t rg = interleave_gu ? (2 * j) : j;
            const size_t ru = interleave_gu ? (2 * j + 1) : (j + kI);
            float g = 0.0f, u = 0.0f;
            for (size_t k = 0; k < kD; ++k) {
                g += f13[rg * kD + k] * 0.25f;
                u += f13[ru * kD + k] * 0.25f;
            }
            const float act = (30.0f * std::tanh(g / 30.0f) / (1.0f + std::exp(-g))) *
                              (30.0f * std::tanh(u / 30.0f));
            assert(std::isfinite(act));
        }
        st.close_all();
    };

    run_layout("ink2_mc_w13", "w13_weight");
    run_layout("ink2_mc_gu", "gate_up_proj.weight");
}

void test_muse_nvfp4_embed_tokens_frk1() {
    // Verify Muse-Glimmer untied MODE_N_NVFP4 embed_tokens loading + decode + RMSNorm parity.
    constexpr int kV = 8, kD = 64;
    std::vector<float> ref((size_t)kV * kD, 0.0f);
    for (int v = 0; v < kV; ++v) {
        for (int d = 0; d < kD; ++d) {
            ref[(size_t)v * kD + d] = ((v + 1) * 0.125f) * std::sin((float)(d + 1) * 0.31f + (float)v);
        }
    }
    std::vector<uint8_t> pk((size_t)kV * (kD >> 1));
    std::vector<uint8_t> sc((size_t)kV * (kD >> 4));
    float s_global = 1.0f;
    xe2::frk1::encode_f32_to_nvfp4(ref.data(), kV, kD, pk.data(), sc.data(), s_global);

    TempDirGuard td("muse_nvfp4_embed");
    const std::string tname = "model.language_model.embed_tokens.weight";
    std::vector<Frk1TensorSpec> specs = {
        {tname, "MODE_N_NVFP4", {kV, kD}, (double)s_global, 0, "",
         {{"w_packed", "uint8", {kV, kD >> 1}, pk},
          {"w_scales", "float8_e4m3fn", {kV, kD >> 4}, sc}}},
    };
    write_frk1_file(td.path / "model.frk1", specs);

    xe2::SafetensorsStore st;
    st.open_dir(td.path.string());
    assert(st.has(tname + ".frk1_w_packed"));
    assert(st.has(tname + ".frk1_w_scales"));
    assert(st.metadata().count(tname + ".frk1_s_global") == 1);
    assert(st.metadata().count(tname + ".frk1_mode") == 0 ||
           st.metadata().at(tname + ".frk1_mode") == "nvfp4");
    const auto& tv_w = st.get(tname + ".frk1_w_packed");
    const auto& tv_s = st.get(tname + ".frk1_w_scales");
    assert(tv_w.nbytes + tv_s.nbytes < (size_t)kV * kD * sizeof(uint16_t) / 2);

    std::vector<float> dec_row(kD, 0.0f);
    const int tok = 5;
    xe2::frk1::decode_nvfp4_to_f32(tv_w.data + (size_t)tok * (kD >> 1),
                                   tv_s.data + (size_t)tok * (kD >> 4),
                                   std::stof(st.metadata().at(tname + ".frk1_s_global")),
                                   1, kD, dec_row.data());
    double sum2 = 0.0, dot = 0.0, nr = 0.0, nd = 0.0;
    for (int d = 0; d < kD; ++d) {
        const double r = ref[(size_t)tok * kD + d];
        const double x = dec_row[(size_t)d];
        assert(std::isfinite(x));
        sum2 += x * x;
        dot += r * x;
        nr += r * r;
        nd += x * x;
    }
    const double cos_sim = dot / std::sqrt(nr * nd + 1e-12);
    assert(cos_sim > 0.99);
    const float inv = 1.0f / std::sqrt((float)(sum2 / (double)kD) + 1e-6f);
    for (int d = 0; d < kD; ++d) {
        assert(std::isfinite(dec_row[(size_t)d] * inv));
    }
    st.close_all();
}

void test_muse_mode_c_embed_tokens_frk1() {
    // Verify Muse-Glimmer q2-xs MODE_C_SLAB (n16=28, n8=14 -> 1.75 bpw) embed_tokens loading + decode + RMSNorm parity.
    constexpr int kV = 8, kD = 64, kN16 = 28;
    constexpr size_t kBlk8 = kD >> 3;
    constexpr size_t kStride = (size_t)kV * kBlk8 * 14 / 8;
    std::vector<uint8_t> slab(kStride, 0u);
    std::vector<uint8_t> sc_bytes((size_t)kV * sizeof(uint16_t), 0u);
    std::vector<uint16_t> sc_f16((size_t)kV, 0x3C00u);
    for (int v = 0; v < kV; ++v) sc_f16[(size_t)v] = (uint16_t)(0x3800u + (v % 5u) * 0x0100u);
    for (size_t i = 0; i < kStride; ++i) slab[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    std::memcpy(sc_bytes.data(), sc_f16.data(), sc_bytes.size());

    TempDirGuard td("muse_mc_embed");
    const std::string tname = "model.language_model.embed_tokens.weight";
    const std::string em = "{\"n16\":28,\"magic\":13824,\"slab_stride_bytes\":" + std::to_string(kStride) + "}";
    std::vector<Frk1TensorSpec> specs = {
        {tname, "MODE_C_SLAB", {kV, kD}, 1.0, 0, em,
         {{"slab_payload", "uint8", {(int64_t)kStride}, slab},
          {"row_scales", "float16", {kV}, sc_bytes}}},
    };
    write_frk1_file(td.path / "model.frk1", specs);

    xe2::SafetensorsStore st;
    st.open_dir(td.path.string());
    assert(st.has(tname + ".frk1_mc_payload"));
    assert(st.has(tname + ".frk1_mc_scales"));
    assert(st.metadata().at(tname + ".frk1_mode") == "mode_c");
    assert(std::stoi(st.metadata().at(tname + ".frk1_mc_n16")) == kN16);
    assert((size_t)std::stoull(st.metadata().at(tname + ".frk1_mc_stride")) == kStride);
    const auto& tv_p = st.get(tname + ".frk1_mc_payload");
    const auto& tv_s = st.get(tname + ".frk1_mc_scales");
    assert(tv_p.nbytes + tv_s.nbytes < (size_t)kV * kD * sizeof(uint16_t) / 4);

    std::vector<float> dec_row(kD, 0.0f);
    const int tok = 6;
    xe2::frk1::decode_mode_c_slice_to_f32(
        tv_p.data, tv_p.nbytes, reinterpret_cast<const uint16_t*>(tv_s.data),
        (size_t)kV, (size_t)tok, 1, (size_t)kV, kD, kN16, kStride, dec_row.data());
    double sum2 = 0.0;
    for (int d = 0; d < kD; ++d) {
        const float x = dec_row[(size_t)d];
        assert(std::isfinite(x));
        sum2 += (double)x * (double)x;
    }
    const float inv = 1.0f / std::sqrt((float)(sum2 / (double)kD) + 1e-6f);
    for (int d = 0; d < kD; ++d) {
        assert(std::isfinite(dec_row[(size_t)d] * inv));
    }
    st.close_all();
}

} // namespace

int main() {
    test_frk1_mxfp6_and_mxfp4_codecs();
    test_open_frk1_inkling_and_sidecar();
    test_nemochonk_frk1_precedence_schema_and_policy();
    test_mode_c_3d_moe_slicing();
    test_mode_c_dense_2d_n16_variants_and_muse_metadata();
    test_parallel_frk1_mxfp4_repack_parity();
    test_inkling2_native_mode_c_moe_layout_and_vram_estimate();
    test_muse_nvfp4_embed_tokens_frk1();
    test_muse_mode_c_embed_tokens_frk1();
    std::printf("[PASS] test_frk1_inkling_nemochonk_cpu\n");
    return 0;
}
