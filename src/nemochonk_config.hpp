// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemoChonk / Mistral 5 configuration, hybrid layer-pattern parser, and fail-closed schema validator.
// Pure C++20, free of Level-Zero dependencies so every contract is verified in CPU unit tests.

#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

enum class NemoChonkCheckpointFormat : uint8_t {
    MistralMxfp4 = 0,
    HfExl3 = 1,
};

enum class NemoChonkFfnKind : uint8_t {
    None = 0,
    Dense = 1,
    ShortcutMoe = 2,
};

struct NemoChonkBlockSpec {
    int block_idx = 0;
    int mixer_sublayer = 0;   // index into checkpoint `layers.<N>.*` for mixer (and ShortcutMoe weights)
    int ffn_sublayer = -1;    // index into checkpoint `layers.<N>.*` for FFN (`mixer_sublayer` for ShortcutMoe, separate for Dense, -1 for None)
    bool is_gdp = true;       // true = Gated DeltaProduct ('M'), false = DSA Sparse MQA ('*')
    NemoChonkFfnKind ffn = NemoChonkFfnKind::None;
    bool has_indexer = false; // true for DSA blocks with their own indexer ("full")
    int gdp_idx = -1;         // 0..num_gdp-1 if is_gdp
    int dsa_idx = -1;         // 0..num_dsa-1 if !is_gdp
    int moe_idx = -1;         // 0..num_moe-1 if ffn == ShortcutMoe
};

struct NemoChonkTensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t nbytes = 0;
};

struct NemoChonkSchemaReport {
    size_t required_tensors = 0;
    size_t mxfp4_expert_tensors = 0;
    size_t bf16_linear_tensors = 0;
    size_t fp8_qscale_tensors = 0;
    size_t exl3_linear_groups = 0;
    size_t exl3_expert_groups = 0;
    bool embed_is_exl3 = false;
    int expert_w1_bits2 = 0;
    int expert_w2_bits2 = 0;
    int mtp_w1_bits2 = 0;
    int mtp_w2_bits2 = 0;
    std::vector<int> moe_w1_bits2;
    std::vector<int> moe_w2_bits2;
    uint64_t text_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t max_expert_slot_bytes = 0;
    bool has_mtp = false;
};

struct NemoChonkConfig {
    NemoChonkCheckpointFormat format = NemoChonkCheckpointFormat::MistralMxfp4;
    std::string exl3_codebook;
    double exl3_bits = 0.0;
    int exl3_head_bits = 0;
    int exl3_mtp_bits = 0;

    // Core dimensions
    int dim = 0;
    int n_sublayers = 0;
    int head_dim = 0;
    int hidden_dim = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    float norm_eps = 1e-5f;
    int vocab_size = 0;
    bool tied_embeddings = false;
    int max_position_embeddings = 0;
    bool unemb_logits_in_fp32 = true;
    std::string nope;
    std::string ffn_type;
    float squared_relu_tanh_clamp_scale = 16.0f;

    // Hybrid pattern & decoded blocks
    std::string hybrid_layer_pattern;
    std::vector<NemoChonkBlockSpec> blocks;
    int num_gdp_layers = 0;
    int num_dsa_layers = 0;
    int num_moe_layers = 0;
    int num_dense_ffn_layers = 0;

    // Gated DeltaProduct (GDP)
    int gdp_n_qk_heads = 0;
    int gdp_n_v_heads = 0;
    int gdp_qk_head_dim = 0;
    int gdp_v_head_dim = 0;
    int gdp_conv_kernel = 0;
    int gdp_num_householder = 0;
    std::string gdp_output_gate;
    std::string gdp_decay_activation;
    bool gdp_has_decay_lower_bound = false;
    float gdp_decay_lower_bound = 0.0f;

    // Wide Residual
    int num_residuals = 0;
    bool wide_embedding = false;
    float wide_residual_max_forget = 0.1f;

    // DSA Sparse Attention
    int dsa_topk = 0;
    int dsa_n_heads = 0;
    int dsa_head_dim = 0;
    int dsa_rope_head_dim = 0;
    bool dsa_match_nope = false;
    float dsa_norm_eps = 1e-6f;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = true;
    std::vector<std::string> dsa_sharing;

    // Shortcut Latent MoE
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int num_shared_experts = 0;
    int expert_latent_dim = 0;
    bool expert_latent_rms_norm = true;
    bool shortcut_moe_pos1 = true;
    int expert_hidden_dim = 0;
    float routed_scale = 1.0f;
    std::string renorm_strategy;
    bool use_load_balancing_bias = true;
    bool router_bias_on_logits = false; // true = "logit" (Flash), false = "score" (Nano)
    std::string experts_fake_quant;
    bool packed_mxfp4_routed_experts = false;

    // Optional FP8 quantization metadata (present on Nano, absent on Flash)
    bool has_fp8_qscales_config = false;
    int fp8_block_out = 1;
    int fp8_block_in = 32;

    // Built-in Depth-K MoE MTP
    bool has_mtp = false;
    int mtp_n_layers = 0;
    int mtp_depth = 0;
    bool mtp_is_moe = false;
    bool mtp_shortcut_moe = false;
    std::string mtp_norm_strategy;
    int mtp_dsa_topk = 0;
    int mtp_dsa_n_heads = 0;
    int mtp_dsa_head_dim = 0;
    float mtp_dsa_norm_eps = 1e-6f;
    bool mtp_dsa_fp8_indexer = true;
    bool mtp_dsa_fp8_kv_cache = false;

    bool is_exl3() const { return format == NemoChonkCheckpointFormat::HfExl3; }
    int num_blocks() const { return (int)blocks.size(); }
    int gdp_q_dim() const { return gdp_n_qk_heads * gdp_qk_head_dim; }
    int gdp_k_dim() const { return gdp_n_qk_heads * gdp_num_householder * gdp_qk_head_dim; }
    int gdp_v_dim() const { return gdp_n_v_heads * gdp_num_householder * gdp_v_head_dim; }
    int gdp_out_dim() const { return gdp_n_v_heads * gdp_v_head_dim; }
    int gdp_conv_channels() const { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }

    static bool is_nemochonk_params_json(const std::string& json_text) {
        JsonVal j;
        if (!JsonParser::try_parse_strict(json_text, j) || j.type != JsonVal::Object) return false;
        return j.has("hybrid_layer_pattern") && j.has("gdp") && j.has("residual") &&
               j.at("residual").type == JsonVal::Object && j.at("residual").has("wide_residual");
    }

    static bool is_nemochonk_hf_config_json(const std::string& json_text) {
        JsonVal j;
        if (!JsonParser::try_parse_strict(json_text, j) || j.type != JsonVal::Object) return false;
        std::string top_mt;
        if (j.has("model_type") && j.at("model_type").type == JsonVal::String) top_mt = j.at("model_type").str;
        const bool has_tc = j.has("text_config") && j.at("text_config").type == JsonVal::Object;
        const JsonVal& tc = has_tc ? j.at("text_config") : j;
        std::string tc_mt;
        if (tc.has("model_type") && tc.at("model_type").type == JsonVal::String) tc_mt = tc.at("model_type").str;
        const bool mt_ok = (top_mt == "nemochonk" || top_mt == "nemochonk_text" || tc_mt == "nemochonk_text");
        return mt_ok && tc.has("hybrid_layer_pattern") &&
               (tc.has("moe_num_experts") || tc.has("wide_residual_num_streams"));
    }

    static std::string read_file_head(const std::string& path, size_t max_bytes = 8192) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return {};
        std::string out(max_bytes, '\0');
        ifs.read(out.data(), static_cast<std::streamsize>(max_bytes));
        out.resize(static_cast<size_t>(ifs.gcount()));
        return out;
    }

    static bool extract_json_top_string(const std::string& head, const char* key, std::string& out) {
        const size_t ts = head.find("\"tensor_storage\"");
        const size_t limit = (ts != std::string::npos) ? ts : head.size();
        const std::string pat = std::string("\"") + key + "\"";
        size_t pos = head.find(pat);
        if (pos == std::string::npos || pos >= limit) return false;
        pos = head.find(':', pos + pat.size());
        if (pos == std::string::npos || pos >= limit) return false;
        ++pos;
        while (pos < limit && (head[pos] == ' ' || head[pos] == '\t' || head[pos] == '\r' || head[pos] == '\n')) ++pos;
        if (pos >= limit || head[pos] != '"') return false;
        const size_t q0 = pos;
        const size_t q1 = head.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 >= limit) return false;
        out = head.substr(q0 + 1, q1 - q0 - 1);
        return true;
    }

    static bool extract_json_top_number(const std::string& head, const char* key, double& out) {
        const size_t ts = head.find("\"tensor_storage\"");
        const size_t limit = (ts != std::string::npos) ? ts : head.size();
        const std::string pat = std::string("\"") + key + "\"";
        size_t pos = head.find(pat);
        if (pos == std::string::npos || pos >= limit) return false;
        pos = head.find(':', pos + pat.size());
        if (pos == std::string::npos || pos >= limit) return false;
        ++pos;
        while (pos < limit && (head[pos] == ' ' || head[pos] == '\t' || head[pos] == '\r' || head[pos] == '\n')) ++pos;
        if (pos >= limit) return false;
        const char ch = head[pos];
        if (!((ch >= '0' && ch <= '9') || ch == '-' || ch == '+')) return false;
        size_t end = pos + 1;
        while (end < limit && ((head[end] >= '0' && head[end] <= '9') || head[end] == '.' ||
                               head[end] == 'e' || head[end] == 'E' || head[end] == '+' || head[end] == '-')) {
            ++end;
        }
        char* ep = nullptr;
        const std::string tok = head.substr(pos, end - pos);
        const double v = std::strtod(tok.c_str(), &ep);
        if (ep != tok.c_str() + tok.size() || !std::isfinite(v)) return false;
        out = v;
        return true;
    }

    static bool is_nemochonk_dir(const std::string& model_dir) {
        {
            std::ifstream ifs(model_dir + "/params.json");
            if (ifs) {
                std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                if (is_nemochonk_params_json(txt)) return true;
            }
        }
        {
            std::ifstream ifs(model_dir + "/config.json");
            if (ifs) {
                std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                if (is_nemochonk_hf_config_json(txt)) return true;
            }
        }
        return false;
    }

    static NemoChonkConfig from_dir(const std::string& model_dir) {
        {
            std::ifstream ifs(model_dir + "/params.json");
            if (ifs) {
                std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                if (is_nemochonk_params_json(txt)) return from_json_text(txt);
            }
        }
        {
            std::ifstream ifs(model_dir + "/config.json");
            if (ifs) {
                std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                if (is_nemochonk_hf_config_json(txt)) {
                    const std::string qhead = read_file_head(model_dir + "/quantization_config.json", 8192);
                    return from_hf_config_json(txt, qhead);
                }
                throw std::runtime_error("NemoChonk: " + model_dir + "/config.json is not a NemoChonk HF config");
            }
        }
        throw std::runtime_error("NemoChonk: neither params.json nor HF config.json found in " + model_dir);
    }

    static NemoChonkConfig from_hf_config_json(const std::string& config_json_text,
                                                const std::string& quant_json_head = "") {
        JsonVal j;
        if (!JsonParser::try_parse_strict(config_json_text, j) || j.type != JsonVal::Object) {
            throw std::runtime_error("NemoChonk: malformed HF config.json");
        }
        if (!is_nemochonk_hf_config_json(config_json_text)) {
            throw std::runtime_error("NemoChonk: HF config.json is not a supported NemoChonk model");
        }
        auto req_int = [&](const JsonVal& o, const char* k) -> int {
            if (!o.has(k) || o.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk HF: missing integer field '") + k + "'");
            return (int)o.at(k).as_int();
        };
        auto opt_int = [&](const JsonVal& o, const char* k, int def) -> int {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk HF: expected integer for '") + k + "'");
            return (int)o.at(k).as_int();
        };
        auto req_float = [&](const JsonVal& o, const char* k) -> float {
            if (!o.has(k) || o.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk HF: missing numeric field '") + k + "'");
            return (float)o.at(k).num;
        };
        auto opt_float = [&](const JsonVal& o, const char* k, float def) -> float {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk HF: expected number for '") + k + "'");
            return (float)o.at(k).num;
        };
        auto req_str = [&](const JsonVal& o, const char* k) -> std::string {
            if (!o.has(k) || o.at(k).type != JsonVal::String)
                throw std::runtime_error(std::string("NemoChonk HF: missing string field '") + k + "'");
            return o.at(k).str;
        };
        auto opt_str = [&](const JsonVal& o, const char* k, const std::string& def) -> std::string {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::String)
                throw std::runtime_error(std::string("NemoChonk HF: expected string for '") + k + "'");
            return o.at(k).str;
        };
        auto opt_bool = [&](const JsonVal& o, const char* k, bool def) -> bool {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::Bool)
                throw std::runtime_error(std::string("NemoChonk HF: expected bool for '") + k + "'");
            return o.at(k).b;
        };

        const JsonVal& tc = (j.has("text_config") && j.at("text_config").type == JsonVal::Object)
                                ? j.at("text_config") : j;

        NemoChonkConfig c;
        c.format = NemoChonkCheckpointFormat::HfExl3;

        // Parse quantization metadata from config.json['quantization_config'] and/or quantization_config.json head.
        std::string q_method;
        std::string q_codebook;
        if (j.has("quantization_config") && j.at("quantization_config").type == JsonVal::Object) {
            const auto& qc = j.at("quantization_config");
            q_method = opt_str(qc, "quant_method", "");
            q_codebook = opt_str(qc, "codebook", "");
            if (qc.has("bits") && qc.at("bits").type == JsonVal::Number) c.exl3_bits = qc.at("bits").num;
            c.exl3_head_bits = opt_int(qc, "head_bits", 0);
            c.exl3_mtp_bits = opt_int(qc, "mtp_bits", 0);
        }
        if (!quant_json_head.empty()) {
            std::string hm, hc;
            if (extract_json_top_string(quant_json_head, "quant_method", hm)) {
                if (!q_method.empty() && q_method != hm) {
                    throw std::runtime_error("NemoChonk HF: quantization_config.json quant_method='" + hm +
                                             "' disagrees with config.json '" + q_method + "'");
                }
                q_method = hm;
            }
            if (extract_json_top_string(quant_json_head, "codebook", hc)) {
                if (!q_codebook.empty() && q_codebook != hc) {
                    throw std::runtime_error("NemoChonk HF: quantization_config.json codebook='" + hc +
                                             "' disagrees with config.json '" + q_codebook + "'");
                }
                q_codebook = hc;
            }
            double num = 0.0;
            if (c.exl3_bits == 0.0 && extract_json_top_number(quant_json_head, "bits", num) && num > 0.0) {
                c.exl3_bits = num;
            }
            if (c.exl3_head_bits == 0 && extract_json_top_number(quant_json_head, "head_bits", num) && num > 0.0) {
                c.exl3_head_bits = (int)std::llround(num);
            }
            if (c.exl3_mtp_bits == 0 && extract_json_top_number(quant_json_head, "mtp_bits", num) && num > 0.0) {
                c.exl3_mtp_bits = (int)std::llround(num);
            }
        }
        if (q_method != "exl3") {
            throw std::runtime_error("NemoChonk HF: unsupported quant_method '" + q_method +
                                     "' (only EXL3 'exl3' with codebook='mul1' is supported for HF NemoChonk)");
        }
        if (q_codebook != "mul1") {
            throw std::runtime_error("NemoChonk HF: unsupported EXL3 codebook '" + q_codebook +
                                     "' (only 'mul1' 0x83DCD12D is supported)");
        }
        c.exl3_codebook = q_codebook;
        c.experts_fake_quant = "exl3";
        c.packed_mxfp4_routed_experts = false;

        c.dim = req_int(tc, "hidden_size");
        c.hidden_dim = req_int(tc, "intermediate_size");
        c.head_dim = req_int(tc, "head_dim");
        c.n_heads = req_int(tc, "num_attention_heads");
        c.n_kv_heads = req_int(tc, "num_key_value_heads");
        c.norm_eps = opt_float(tc, "rms_norm_eps", 1e-5f);
        c.vocab_size = req_int(tc, "vocab_size");
        c.tied_embeddings = opt_bool(tc, "tie_word_embeddings", opt_bool(j, "tie_word_embeddings", false));
        c.max_position_embeddings = req_int(tc, "max_position_embeddings");
        c.unemb_logits_in_fp32 = opt_bool(tc, "unemb_logits_in_fp32", true);
        c.nope = opt_str(tc, "nope", "nope");
        c.ffn_type = req_str(tc, "ffn_type");
        c.squared_relu_tanh_clamp_scale = req_float(tc, "squared_relu_tanh_clamp_scale");
        c.hybrid_layer_pattern = req_str(tc, "hybrid_layer_pattern");
        c.n_sublayers = (int)c.hybrid_layer_pattern.size();

        c.gdp_n_qk_heads = req_int(tc, "gdp_n_qk_heads");
        c.gdp_n_v_heads = req_int(tc, "gdp_n_v_heads");
        c.gdp_qk_head_dim = req_int(tc, "gdp_qk_head_dim");
        c.gdp_v_head_dim = req_int(tc, "gdp_v_head_dim");
        c.gdp_conv_kernel = req_int(tc, "gdp_conv_kernel_size");
        c.gdp_num_householder = req_int(tc, "gdp_num_householder");
        c.gdp_output_gate = opt_str(tc, "gdp_output_gate", "mamba2");
        c.gdp_decay_activation = opt_str(tc, "gdp_decay_activation", "softplus");
        if (tc.has("gdp_decay_lower_bound") && tc.at("gdp_decay_lower_bound").type == JsonVal::Number) {
            c.gdp_has_decay_lower_bound = true;
            c.gdp_decay_lower_bound = (float)tc.at("gdp_decay_lower_bound").num;
        }

        c.num_residuals = req_int(tc, "wide_residual_num_streams");
        c.wide_embedding = opt_bool(tc, "wide_embedding", false);
        c.wide_residual_max_forget = tc.has("wide_residual_retention_max_forget")
            ? opt_float(tc, "wide_residual_retention_max_forget", 0.1f)
            : opt_float(tc, "wide_residual_max_forget", 0.1f);

        c.dsa_topk = req_int(tc, "dsa_topk");
        c.dsa_n_heads = req_int(tc, "dsa_n_heads");
        c.dsa_head_dim = req_int(tc, "dsa_head_dim");
        c.dsa_rope_head_dim = opt_int(tc, "dsa_rope_head_dim", 0);
        c.dsa_match_nope = opt_bool(tc, "dsa_match_nope", true);
        c.dsa_norm_eps = opt_float(tc, "dsa_norm_eps", 1e-6f);
        c.dsa_fp8_indexer = opt_bool(tc, "dsa_fp8_indexer", true);
        c.dsa_fp8_kv_cache = opt_bool(tc, "dsa_fp8_kv_cache", true);
        if (tc.has("dsa_sharing") && tc.at("dsa_sharing").type == JsonVal::String) {
            const std::string& sh = tc.at("dsa_sharing").str;
            size_t pos = 0;
            while (pos <= sh.size()) {
                size_t comma = sh.find(',', pos);
                c.dsa_sharing.push_back(comma == std::string::npos ? sh.substr(pos) : sh.substr(pos, comma - pos));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }

        c.num_experts = req_int(tc, "moe_num_experts");
        c.num_experts_per_tok = req_int(tc, "moe_num_experts_per_tok");
        c.num_shared_experts = req_int(tc, "moe_num_shared_experts");
        c.expert_latent_dim = req_int(tc, "moe_expert_latent_dim");
        c.expert_latent_rms_norm = opt_bool(tc, "moe_expert_latent_rms_norm", true);
        c.shortcut_moe_pos1 = opt_bool(tc, "moe_shortcut_pos1", true);
        c.expert_hidden_dim = req_int(tc, "moe_expert_hidden_dim");
        c.routed_scale = req_float(tc, "moe_routed_scale");
        c.renorm_strategy = opt_str(tc, "moe_renorm_strategy", "NORMALIZED_SIGMOID");
        c.use_load_balancing_bias = opt_bool(tc, "moe_use_load_balancing_bias", true);
        const std::string bias_space = req_str(tc, "moe_router_bias_space");
        if (bias_space == "logit") c.router_bias_on_logits = true;
        else if (bias_space == "score") c.router_bias_on_logits = false;
        else throw std::runtime_error("NemoChonk HF: unsupported moe_router_bias_space '" + bias_space + "'");

        c.mtp_n_layers = opt_int(tc, "mtp_num_hidden_layers", 0);
        c.mtp_depth = opt_int(tc, "mtp_depth", 0);
        c.has_mtp = (c.mtp_n_layers > 0 && c.mtp_depth > 0);
        if (c.has_mtp) {
            c.mtp_is_moe = opt_bool(tc, "mtp_is_moe", false);
            c.mtp_shortcut_moe = opt_bool(tc, "mtp_shortcut_moe", false);
            c.mtp_norm_strategy = opt_str(tc, "mtp_norm_strategy", "megatron");
            c.mtp_dsa_topk = opt_int(tc, "mtp_dsa_topk", 0);
            c.mtp_dsa_n_heads = opt_int(tc, "mtp_dsa_n_heads", 0);
            c.mtp_dsa_head_dim = opt_int(tc, "mtp_dsa_head_dim", 0);
            c.mtp_dsa_norm_eps = opt_float(tc, "mtp_dsa_norm_eps", 1e-6f);
            c.mtp_dsa_fp8_indexer = opt_bool(tc, "mtp_dsa_fp8_indexer", true);
            c.mtp_dsa_fp8_kv_cache = opt_bool(tc, "mtp_dsa_fp8_kv_cache", false);
        }

        c.parse_blocks();
        if (tc.has("num_hidden_layers") && tc.at("num_hidden_layers").type == JsonVal::Number) {
            const int want_blocks = (int)tc.at("num_hidden_layers").as_int();
            if (c.num_blocks() != want_blocks) {
                throw std::runtime_error("NemoChonk HF: parsed " + std::to_string(c.num_blocks()) +
                                         " blocks from hybrid_layer_pattern != num_hidden_layers=" +
                                         std::to_string(want_blocks));
            }
        }
        c.validate();
        return c;
    }

    static NemoChonkConfig from_file(const std::string& params_json_path) {
        std::ifstream ifs(params_json_path);
        if (!ifs) throw std::runtime_error("NemoChonk: failed to open " + params_json_path);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return from_json_text(txt);
    }

    static NemoChonkConfig from_json_text(const std::string& json_text) {
        JsonVal j;
        if (!JsonParser::try_parse_strict(json_text, j) || j.type != JsonVal::Object) {
            throw std::runtime_error("NemoChonk: malformed params.json");
        }
        auto req_int = [&](const JsonVal& o, const char* k) -> int {
            if (!o.has(k) || o.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk: missing integer field '") + k + "'");
            return (int)o.at(k).as_int();
        };
        auto req_float = [&](const JsonVal& o, const char* k) -> float {
            if (!o.has(k) || o.at(k).type != JsonVal::Number)
                throw std::runtime_error(std::string("NemoChonk: missing numeric field '") + k + "'");
            return (float)o.at(k).num;
        };
        auto req_str = [&](const JsonVal& o, const char* k) -> std::string {
            if (!o.has(k) || o.at(k).type != JsonVal::String)
                throw std::runtime_error(std::string("NemoChonk: missing string field '") + k + "'");
            return o.at(k).str;
        };
        auto opt_bool = [&](const JsonVal& o, const char* k, bool def) -> bool {
            if (!o.has(k) || o.at(k).type == JsonVal::Null) return def;
            if (o.at(k).type != JsonVal::Bool)
                throw std::runtime_error(std::string("NemoChonk: expected bool for '") + k + "'");
            return o.at(k).b;
        };

        NemoChonkConfig c;
        c.dim = req_int(j, "dim");
        c.n_sublayers = req_int(j, "n_layers");
        c.head_dim = req_int(j, "head_dim");
        c.hidden_dim = req_int(j, "hidden_dim");
        c.n_heads = req_int(j, "n_heads");
        c.n_kv_heads = req_int(j, "n_kv_heads");
        c.norm_eps = req_float(j, "norm_eps");
        c.vocab_size = req_int(j, "vocab_size");
        c.tied_embeddings = opt_bool(j, "tied_embeddings", false);
        c.max_position_embeddings = req_int(j, "max_position_embeddings");
        c.unemb_logits_in_fp32 = opt_bool(j, "unemb_logits_in_fp32", true);
        c.nope = req_str(j, "nope");
        c.ffn_type = req_str(j, "ffn_type");
        c.squared_relu_tanh_clamp_scale = req_float(j, "squared_relu_tanh_clamp_scale");
        c.hybrid_layer_pattern = req_str(j, "hybrid_layer_pattern");

        if (!j.has("gdp") || j.at("gdp").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'gdp' object");
        const auto& gdp = j.at("gdp");
        c.gdp_n_qk_heads = req_int(gdp, "n_qk_heads");
        c.gdp_n_v_heads = req_int(gdp, "n_v_heads");
        c.gdp_qk_head_dim = req_int(gdp, "qk_head_dim");
        c.gdp_v_head_dim = req_int(gdp, "v_head_dim");
        c.gdp_conv_kernel = req_int(gdp, "conv_kernel_size");
        c.gdp_num_householder = req_int(gdp, "num_householder");
        c.gdp_output_gate = req_str(gdp, "output_gate");
        if (!gdp.has("decay") || gdp.at("decay").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'gdp.decay' object");
        const auto& dec = gdp.at("decay");
        c.gdp_decay_activation = req_str(dec, "activation");
        if (dec.has("lower_bound") && dec.at("lower_bound").type == JsonVal::Number) {
            c.gdp_has_decay_lower_bound = true;
            c.gdp_decay_lower_bound = (float)dec.at("lower_bound").num;
        }

        if (!j.has("residual") || j.at("residual").type != JsonVal::Object ||
            !j.at("residual").has("wide_residual") || j.at("residual").at("wide_residual").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'residual.wide_residual' object");
        const auto& wr = j.at("residual").at("wide_residual");
        c.num_residuals = req_int(wr, "num_residuals");
        c.wide_embedding = opt_bool(wr, "wide_embedding", false);
        if (wr.has("retention") && wr.at("retention").type == JsonVal::Object &&
            wr.at("retention").has("max_forget") && wr.at("retention").at("max_forget").type == JsonVal::Number) {
            c.wide_residual_max_forget = (float)wr.at("retention").at("max_forget").num;
        }

        if (!j.has("dsa") || j.at("dsa").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'dsa' object");
        const auto& dsa = j.at("dsa");
        c.dsa_topk = req_int(dsa, "topk");
        c.dsa_n_heads = req_int(dsa, "n_heads");
        c.dsa_head_dim = req_int(dsa, "head_dim");
        c.dsa_rope_head_dim = dsa.has("rope_head_dim") && dsa.at("rope_head_dim").type == JsonVal::Number
                                  ? (int)dsa.at("rope_head_dim").as_int() : 0;
        c.dsa_match_nope = opt_bool(dsa, "match_nope", true);
        c.dsa_norm_eps = dsa.has("norm_eps") && dsa.at("norm_eps").type == JsonVal::Number
                             ? (float)dsa.at("norm_eps").num : 1e-6f;
        c.dsa_fp8_indexer = opt_bool(dsa, "fp8_indexer", true);
        c.dsa_fp8_kv_cache = opt_bool(dsa, "fp8_kv_cache", true);
        if (dsa.has("sharing") && dsa.at("sharing").type == JsonVal::String) {
            const std::string& sh = dsa.at("sharing").str;
            size_t pos = 0;
            while (pos <= sh.size()) {
                size_t comma = sh.find(',', pos);
                c.dsa_sharing.push_back(comma == std::string::npos ? sh.substr(pos) : sh.substr(pos, comma - pos));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }

        if (!j.has("moe") || j.at("moe").type != JsonVal::Object)
            throw std::runtime_error("NemoChonk: missing 'moe' object");
        const auto& moe = j.at("moe");
        c.num_experts = req_int(moe, "num_experts");
        c.num_experts_per_tok = req_int(moe, "num_experts_per_tok");
        c.num_shared_experts = req_int(moe, "num_shared_experts");
        c.expert_latent_dim = req_int(moe, "expert_latent_dim");
        c.expert_latent_rms_norm = opt_bool(moe, "expert_latent_rms_norm", true);
        c.shortcut_moe_pos1 = opt_bool(moe, "shortcut_moe_pos1", true);
        c.expert_hidden_dim = req_int(moe, "expert_hidden_dim");
        c.routed_scale = req_float(moe, "routed_scale");
        c.renorm_strategy = req_str(moe, "renorm_strategy");
        c.use_load_balancing_bias = opt_bool(moe, "use_load_balancing_bias", true);
        const std::string bias_space = req_str(moe, "router_bias_space");
        if (bias_space == "logit") c.router_bias_on_logits = true;
        else if (bias_space == "score") c.router_bias_on_logits = false;
        else throw std::runtime_error("NemoChonk: unsupported router_bias_space '" + bias_space + "'");
        c.experts_fake_quant = req_str(moe, "experts_fake_quant");

        if (j.has("converted") && j.at("converted").type == JsonVal::Object) {
            c.packed_mxfp4_routed_experts = opt_bool(j.at("converted"), "PackMxfp4RoutedExperts", false);
        }
        if (j.has("quantization") && j.at("quantization").type == JsonVal::Object) {
            const auto& q = j.at("quantization");
            c.has_fp8_qscales_config = true;
            if (q.has("block_size_out") && q.at("block_size_out").type == JsonVal::Number)
                c.fp8_block_out = (int)q.at("block_size_out").as_int();
            if (q.has("block_size_in") && q.at("block_size_in").type == JsonVal::Number)
                c.fp8_block_in = (int)q.at("block_size_in").as_int();
        }

        if (j.has("mtp") && j.at("mtp").type == JsonVal::Object) {
            const auto& mtp = j.at("mtp");
            c.mtp_n_layers = req_int(mtp, "n_layers");
            c.mtp_depth = req_int(mtp, "depth");
            c.has_mtp = (c.mtp_n_layers > 0 && c.mtp_depth > 0);
            c.mtp_is_moe = opt_bool(mtp, "is_moe", false);
            c.mtp_shortcut_moe = opt_bool(mtp, "shortcut_moe", false);
            c.mtp_norm_strategy = mtp.has("norm_strategy") && mtp.at("norm_strategy").type == JsonVal::String
                                      ? mtp.at("norm_strategy").str : "megatron";
            if (mtp.has("dsa") && mtp.at("dsa").type == JsonVal::Object) {
                const auto& mdsa = mtp.at("dsa");
                c.mtp_dsa_topk = req_int(mdsa, "topk");
                c.mtp_dsa_n_heads = req_int(mdsa, "n_heads");
                c.mtp_dsa_head_dim = req_int(mdsa, "head_dim");
                c.mtp_dsa_norm_eps = mdsa.has("norm_eps") && mdsa.at("norm_eps").type == JsonVal::Number
                                         ? (float)mdsa.at("norm_eps").num : 1e-6f;
                c.mtp_dsa_fp8_indexer = opt_bool(mdsa, "fp8_indexer", true);
                c.mtp_dsa_fp8_kv_cache = opt_bool(mdsa, "fp8_kv_cache", false);
            }
        }

        c.parse_blocks();
        c.validate();
        return c;
    }

    void parse_blocks() {
        blocks.clear();
        num_gdp_layers = 0;
        num_dsa_layers = 0;
        num_moe_layers = 0;
        num_dense_ffn_layers = 0;
        if ((int)hybrid_layer_pattern.size() != n_sublayers) {
            throw std::runtime_error("NemoChonk: hybrid_layer_pattern length (" +
                                     std::to_string(hybrid_layer_pattern.size()) +
                                     ") != n_layers (" + std::to_string(n_sublayers) + ")");
        }
        for (int i = 0; i < n_sublayers; ++i) {
            char sym = hybrid_layer_pattern[(size_t)i];
            if (sym == 'M' || sym == '*') {
                NemoChonkBlockSpec b;
                b.block_idx = (int)blocks.size();
                b.mixer_sublayer = i;
                b.ffn_sublayer = -1;
                b.is_gdp = (sym == 'M');
                b.ffn = NemoChonkFfnKind::None;
                if (b.is_gdp) {
                    b.gdp_idx = num_gdp_layers++;
                } else {
                    b.dsa_idx = num_dsa_layers++;
                    b.has_indexer = dsa_sharing.empty() || ((size_t)i < dsa_sharing.size() && dsa_sharing[(size_t)i] == "full");
                }
                blocks.push_back(b);
            } else if ((sym == '-' || sym == 'E') && !blocks.empty() && blocks.back().ffn == NemoChonkFfnKind::None) {
                auto& b = blocks.back();
                if (sym == '-') {
                    b.ffn = NemoChonkFfnKind::Dense;
                    b.ffn_sublayer = i; // dense FFN weights live at sublayer i
                    ++num_dense_ffn_layers;
                } else {
                    b.ffn = NemoChonkFfnKind::ShortcutMoe;
                    // In NemoChonk consolidated checkpoints with shortcut_moe_pos1=true, MoE weights live at mixer_sublayer.
                    b.ffn_sublayer = shortcut_moe_pos1 ? b.mixer_sublayer : i;
                    b.moe_idx = num_moe_layers++;
                }
            } else {
                throw std::runtime_error(std::string("NemoChonk: invalid hybrid_layer_pattern symbol '") + sym +
                                         "' at position " + std::to_string(i));
            }
        }
    }

    void validate() const {
        if (dim <= 0 || (dim % 128) != 0)
            throw std::runtime_error("NemoChonk: dim must be positive multiple of 128");
        if (vocab_size <= 0 || n_sublayers <= 0 || blocks.empty())
            throw std::runtime_error("NemoChonk: invalid vocab_size or layer count");
        if (tied_embeddings)
            throw std::runtime_error("NemoChonk: tied_embeddings=true is unsupported");
        if (nope != "nope")
            throw std::runtime_error("NemoChonk: only nope='nope' is supported (got '" + nope + "')");
        if (ffn_type != "squared_relu")
            throw std::runtime_error("NemoChonk: only ffn_type='squared_relu' is supported (got '" + ffn_type + "')");
        if (squared_relu_tanh_clamp_scale <= 0.0f)
            throw std::runtime_error("NemoChonk: squared_relu_tanh_clamp_scale must be > 0");
        if (n_kv_heads != 1 || head_dim != 256)
            throw std::runtime_error("NemoChonk: DSA sparse MQA requires n_kv_heads=1 and head_dim=256");
        if (dsa_head_dim != 128 || dsa_rope_head_dim != 0 || !dsa_match_nope)
            throw std::runtime_error("NemoChonk: DSA indexer requires head_dim=128, rope_head_dim=0, match_nope=true");
        if (dsa_n_heads <= 0 || dsa_topk <= 0)
            throw std::runtime_error("NemoChonk: invalid DSA heads/topk");
        if (num_residuals != 3 || wide_embedding)
            throw std::runtime_error("NemoChonk: wide_residual requires num_residuals=3 and wide_embedding=false");
        if (gdp_n_qk_heads <= 0 || gdp_n_v_heads != gdp_n_qk_heads || gdp_qk_head_dim != 128 ||
            gdp_v_head_dim != 64 || gdp_conv_kernel != 4 || gdp_num_householder != 3)
            throw std::runtime_error("NemoChonk: unsupported GDP geometry (requires Hqk=Hv, dk=128, dv=64, conv=4, H=3)");
        if (gdp_output_gate != "mamba2" || gdp_decay_activation != "softplus")
            throw std::runtime_error("NemoChonk: GDP requires output_gate='mamba2' and decay.activation='softplus'");
        if (num_experts <= 0 || num_experts_per_tok <= 0 || num_experts_per_tok > num_experts || num_shared_experts != 1)
            throw std::runtime_error("NemoChonk: invalid MoE expert counts");
        if (expert_latent_dim <= 0 || (expert_latent_dim % 32) != 0 || expert_hidden_dim <= 0 || (expert_hidden_dim % 32) != 0)
            throw std::runtime_error("NemoChonk: MoE latent/hidden dims must be multiples of 32");
        if (!expert_latent_rms_norm || renorm_strategy != "NORMALIZED_SIGMOID")
            throw std::runtime_error("NemoChonk: MoE requires expert_latent_rms_norm=true and NORMALIZED_SIGMOID");
        if (format == NemoChonkCheckpointFormat::HfExl3) {
            if (exl3_codebook != "mul1")
                throw std::runtime_error("NemoChonk EXL3: only codebook='mul1' is supported (got '" + exl3_codebook + "')");
            if ((expert_latent_dim % 128) != 0 || (expert_hidden_dim % 128) != 0)
                throw std::runtime_error("NemoChonk EXL3: expert_latent_dim and expert_hidden_dim must be multiples of 128");
        } else {
            if (experts_fake_quant != "mxfp4" || !packed_mxfp4_routed_experts)
                throw std::runtime_error("NemoChonk: routed experts must be packed MXFP4 (PackMxfp4RoutedExperts=true)");
        }
        if (has_mtp) {
            if (mtp_n_layers != 1 || mtp_depth < 1 || !mtp_is_moe || mtp_norm_strategy != "megatron")
                throw std::runtime_error("NemoChonk: unsupported MTP configuration");
            if (mtp_dsa_head_dim != 128 || mtp_dsa_n_heads <= 0 || mtp_dsa_topk <= 0)
                throw std::runtime_error("NemoChonk: invalid MTP DSA configuration");
        }
    }
};

inline NemoChonkSchemaReport nemochonk_validate_schema(const NemoChonkConfig& cfg,
                                                       const std::vector<NemoChonkTensorInfo>& tensors) {
    cfg.validate();
    std::unordered_map<std::string, const NemoChonkTensorInfo*> by_name;
    by_name.reserve(tensors.size() * 2);
    for (const auto& t : tensors) by_name[t.name] = &t;

    NemoChonkSchemaReport rep;
    auto check_t = [&](const std::string& name, const char* exp_dtype, std::initializer_list<int64_t> exp_shape,
                       bool is_mtp = false, bool is_mxfp4 = false, bool is_bf16_lin = false) {
        auto it = by_name.find(name);
        if (it == by_name.end())
            throw std::runtime_error("NemoChonk schema: missing required tensor '" + name + "'");
        const auto& t = *it->second;
        if (t.dtype != exp_dtype)
            throw std::runtime_error("NemoChonk schema: tensor '" + name + "' dtype=" + t.dtype + " expected " + exp_dtype);
        std::vector<int64_t> want(exp_shape);
        if (t.shape != want)
            throw std::runtime_error("NemoChonk schema: tensor '" + name + "' shape mismatch");
        ++rep.required_tensors;
        if (is_mxfp4) ++rep.mxfp4_expert_tensors;
        if (is_bf16_lin) ++rep.bf16_linear_tensors;
        if (is_mtp) rep.mtp_bytes += t.nbytes;
        else rep.text_bytes += t.nbytes;
    };
    auto check_opt_qscale = [&](const std::string& base_name, int64_t rows, int64_t cols) {
        std::string qname = base_name + ".qscale_weight";
        auto it = by_name.find(qname);
        if (it != by_name.end()) {
            const auto& t = *it->second;
            if (t.dtype != "F32" || t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols / 32) {
                throw std::runtime_error("NemoChonk schema: malformed qscale_weight '" + qname + "'");
            }
            ++rep.fp8_qscale_tensors;
        }
    };

    check_t("tok_embeddings.weight", "BF16", {cfg.vocab_size, cfg.dim});
    check_t("output.weight", "BF16", {cfg.vocab_size, cfg.dim}, false, false, true);
    check_t("norm.weight", "BF16", {cfg.dim});
    check_t("wide_residual_readout.read_logit", "BF16", {cfg.num_residuals});

    for (const auto& b : cfg.blocks) {
        const std::string mp = "layers." + std::to_string(b.mixer_sublayer) + ".";
        check_t(mp + "attention_norm.weight", "BF16", {cfg.dim});
        check_t(mp + "attention_connection.reader.read_logit", "BF16", {cfg.num_residuals});
        check_t(mp + "attention_connection.writer.write_logit", "BF16", {cfg.num_residuals});
        check_t(mp + "attention_connection.writer.discount.retention_logit", "BF16", {cfg.num_residuals});
        if (b.is_gdp) {
            check_t(mp + "attention.wq.weight", "BF16", {cfg.gdp_q_dim(), cfg.dim}, false, false, true);
            check_t(mp + "attention.wk.weight", "BF16", {cfg.gdp_k_dim(), cfg.dim}, false, false, true);
            check_t(mp + "attention.wv.weight", "BF16", {cfg.gdp_v_dim(), cfg.dim}, false, false, true);
            check_t(mp + "attention.wo_gate.weight", "BF16", {cfg.gdp_out_dim(), cfg.dim}, false, false, true);
            check_t(mp + "attention.wo.weight", "BF16", {cfg.dim, cfg.gdp_out_dim()}, false, false, true);
            check_t(mp + "attention.w_decay.weight", "BF16", {cfg.gdp_n_v_heads, cfg.dim}, false, false, true);
            check_t(mp + "attention.w_beta.weight", "BF16", {cfg.gdp_n_v_heads * cfg.gdp_num_householder, cfg.dim}, false, false, true);
            check_t(mp + "attention.q_conv1d.weight", "BF16", {cfg.gdp_q_dim(), cfg.gdp_conv_kernel});
            check_t(mp + "attention.k_conv1d.weight", "BF16", {cfg.gdp_k_dim(), cfg.gdp_conv_kernel});
            check_t(mp + "attention.v_conv1d.weight", "BF16", {cfg.gdp_v_dim(), cfg.gdp_conv_kernel});
            check_t(mp + "attention.decay.A_log", "BF16", {cfg.gdp_n_v_heads});
            check_t(mp + "attention.decay.dt_bias", "BF16", {cfg.gdp_n_v_heads});
            check_t(mp + "attention.o_norm.weight", "BF16", {cfg.gdp_out_dim()});
        } else {
            check_t(mp + "attention.wq.weight", "BF16", {cfg.n_heads * cfg.head_dim, cfg.dim}, false, false, true);
            check_t(mp + "attention.wk.weight", "BF16", {cfg.head_dim, cfg.dim}, false, false, true);
            check_t(mp + "attention.wv.weight", "BF16", {cfg.head_dim, cfg.dim}, false, false, true);
            check_t(mp + "attention.wo.weight", "BF16", {cfg.dim, cfg.n_heads * cfg.head_dim}, false, false, true);
            check_opt_qscale(mp + "attention.wq", cfg.n_heads * cfg.head_dim, cfg.dim);
            check_opt_qscale(mp + "attention.wk", cfg.head_dim, cfg.dim);
            check_opt_qscale(mp + "attention.wv", cfg.head_dim, cfg.dim);
            check_opt_qscale(mp + "attention.wo", cfg.dim, cfg.n_heads * cfg.head_dim);
            if (b.has_indexer) {
                check_t(mp + "attention.indexer.q_input_norm.weight", "BF16", {cfg.dim});
                check_t(mp + "attention.indexer.q_input_norm.bias", "BF16", {cfg.dim});
                check_t(mp + "attention.indexer.wq_b.weight", "BF16", {cfg.dsa_n_heads * cfg.dsa_head_dim, cfg.dim}, false, false, true);
                check_opt_qscale(mp + "attention.indexer.wq_b", cfg.dsa_n_heads * cfg.dsa_head_dim, cfg.dim);
                check_t(mp + "attention.indexer.wk.weight", "BF16", {cfg.dsa_head_dim, cfg.dim}, false, false, true);
                check_t(mp + "attention.indexer.k_norm.weight", "BF16", {cfg.dsa_head_dim});
                check_t(mp + "attention.indexer.k_norm.bias", "BF16", {cfg.dsa_head_dim});
                check_t(mp + "attention.indexer.weights_proj.weight", "BF16", {cfg.dsa_n_heads, cfg.dim}, false, false, true);
            }
        }
        if (b.ffn != NemoChonkFfnKind::None) {
            const std::string fp = "layers." + std::to_string(b.ffn_sublayer) + ".";
            check_t(fp + "ffn_norm.weight", "BF16", {cfg.dim});
            check_t(fp + "ffn_connection.reader.read_logit", "BF16", {cfg.num_residuals});
            check_t(fp + "ffn_connection.writer.write_logit", "BF16", {cfg.num_residuals});
            check_t(fp + "ffn_connection.writer.discount.retention_logit", "BF16", {cfg.num_residuals});
            if (b.ffn == NemoChonkFfnKind::Dense) {
                check_t(fp + "ffn.ffn.w1.weight", "BF16", {cfg.hidden_dim, cfg.dim}, false, false, true);
                check_t(fp + "ffn.ffn.w2.weight", "BF16", {cfg.dim, cfg.hidden_dim}, false, false, true);
                check_opt_qscale(fp + "ffn.ffn.w1", cfg.hidden_dim, cfg.dim);
                check_opt_qscale(fp + "ffn.ffn.w2", cfg.dim, cfg.hidden_dim);
            } else {
                check_t(fp + "shortcut_moe_reader.read_logit", "BF16", {cfg.num_residuals});
                check_t(fp + "shortcut_moe_pre_norm.weight", "BF16", {cfg.dim});
                check_t(fp + "gate.weight", "BF16", {cfg.num_experts, cfg.dim}, false, false, true);
                if (cfg.use_load_balancing_bias) check_t(fp + "router_biases", "F32", {cfg.num_experts});
                check_t(fp + "routed_expert_down_proj.weight", "BF16", {cfg.expert_latent_dim, cfg.dim}, false, false, true);
                check_t(fp + "routed_expert_norm.weight", "BF16", {cfg.expert_latent_dim});
                check_t(fp + "routed_expert_up_proj.weight", "BF16", {cfg.dim, cfg.expert_latent_dim}, false, false, true);
                check_t(fp + "shared_experts.w1.weight", "BF16", {cfg.expert_hidden_dim, cfg.dim}, false, false, true);
                check_t(fp + "shared_experts.w2.weight", "BF16", {cfg.dim, cfg.expert_hidden_dim}, false, false, true);
                check_opt_qscale(fp + "shared_experts.w1", cfg.expert_hidden_dim, cfg.dim);
                check_opt_qscale(fp + "shared_experts.w2", cfg.dim, cfg.expert_hidden_dim);
                for (int e = 0; e < cfg.num_experts; ++e) {
                    const std::string ep = fp + "experts." + std::to_string(e) + ".";
                    check_t(ep + "w1.weight", "U8", {cfg.expert_hidden_dim, cfg.expert_latent_dim / 2}, false, true);
                    check_t(ep + "w1.weight_scale", "U8", {cfg.expert_hidden_dim, cfg.expert_latent_dim / 32}, false, true);
                    check_t(ep + "w2.weight", "U8", {cfg.expert_latent_dim, cfg.expert_hidden_dim / 2}, false, true);
                    check_t(ep + "w2.weight_scale", "U8", {cfg.expert_latent_dim, cfg.expert_hidden_dim / 32}, false, true);
                }
            }
        }
    }

    if (cfg.has_mtp && by_name.count("mtp_linear.weight")) {
        rep.has_mtp = true;
        check_t("mtp_linear.weight", "BF16", {cfg.dim, cfg.dim * 2}, true, false, true);
        check_t("mtp_norm.weight", "BF16", {cfg.dim}, true);
        check_t("mtp_norm_e.weight", "BF16", {cfg.dim}, true);
        check_t("mtp_norm_h.weight", "BF16", {cfg.dim}, true);
        const std::string mp = "mtp_layers.0.";
        check_t(mp + "attention_norm.weight", "BF16", {cfg.dim}, true);
        check_t(mp + "ffn_norm.weight", "BF16", {cfg.dim}, true);
        check_t(mp + "attention.wq.weight", "BF16", {cfg.n_heads * cfg.head_dim, cfg.dim}, true, false, true);
        check_t(mp + "attention.wk.weight", "BF16", {cfg.head_dim, cfg.dim}, true, false, true);
        check_t(mp + "attention.wv.weight", "BF16", {cfg.head_dim, cfg.dim}, true, false, true);
        check_t(mp + "attention.wo.weight", "BF16", {cfg.dim, cfg.n_heads * cfg.head_dim}, true, false, true);
        check_t(mp + "attention.indexer.q_input_norm.weight", "BF16", {cfg.dim}, true);
        check_t(mp + "attention.indexer.q_input_norm.bias", "BF16", {cfg.dim}, true);
        check_t(mp + "attention.indexer.wq_b.weight", "BF16", {cfg.mtp_dsa_n_heads * cfg.mtp_dsa_head_dim, cfg.dim}, true, false, true);
        check_t(mp + "attention.indexer.wk.weight", "BF16", {cfg.mtp_dsa_head_dim, cfg.dim}, true, false, true);
        check_t(mp + "attention.indexer.k_norm.weight", "BF16", {cfg.mtp_dsa_head_dim}, true);
        check_t(mp + "attention.indexer.k_norm.bias", "BF16", {cfg.mtp_dsa_head_dim}, true);
        check_t(mp + "attention.indexer.weights_proj.weight", "BF16", {cfg.mtp_dsa_n_heads, cfg.dim}, true, false, true);
        if (cfg.mtp_shortcut_moe) check_t(mp + "shortcut_moe_pre_norm.weight", "BF16", {cfg.dim}, true);
        check_t(mp + "gate.weight", "BF16", {cfg.num_experts, cfg.dim}, true, false, true);
        if (cfg.use_load_balancing_bias) check_t(mp + "router_biases", "F32", {cfg.num_experts}, true);
        check_t(mp + "routed_expert_down_proj.weight", "BF16", {cfg.expert_latent_dim, cfg.dim}, true, false, true);
        check_t(mp + "routed_expert_norm.weight", "BF16", {cfg.expert_latent_dim}, true);
        check_t(mp + "routed_expert_up_proj.weight", "BF16", {cfg.dim, cfg.expert_latent_dim}, true, false, true);
        check_t(mp + "shared_experts.w1.weight", "BF16", {cfg.expert_hidden_dim, cfg.dim}, true, false, true);
        check_t(mp + "shared_experts.w2.weight", "BF16", {cfg.dim, cfg.expert_hidden_dim}, true, false, true);
        for (int e = 0; e < cfg.num_experts; ++e) {
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            check_t(ep + "w1.weight", "U8", {cfg.expert_hidden_dim, cfg.expert_latent_dim / 2}, true, true);
            check_t(ep + "w1.weight_scale", "U8", {cfg.expert_hidden_dim, cfg.expert_latent_dim / 32}, true, true);
            check_t(ep + "w2.weight", "U8", {cfg.expert_latent_dim, cfg.expert_hidden_dim / 2}, true, true);
            check_t(ep + "w2.weight_scale", "U8", {cfg.expert_latent_dim, cfg.expert_hidden_dim / 32}, true, true);
        }
    }
    return rep;
}

} // namespace xe2
