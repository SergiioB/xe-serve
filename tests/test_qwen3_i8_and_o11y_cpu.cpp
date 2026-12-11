// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for:
//   1. grafanalabs/o11y-1-flash exact chat_template.jinja rendering, reasoning-effort tiers
//      (default/medium -> "", low/minimal -> low sentence, explicit high/max/xhigh -> xhigh sentence,
//      off -> closed empty <think> block), Qwen3.8 XML tool definitions/calls, json_respace argument
//      formatting, grouped consecutive <tool_response> user turns, preserve_thinking wrt last_query_index,
//      and ToolCallStreamParser XML round-trip.
//   2. Qwen3Hybrid 8-bit int8_had128 (XeBit8.6 / XeBit5.8) TP=2 geometry, Xe2 2D block-write 64-byte
//      pitch guard on GDN in_proj_ab, VNNI packing, TP=2 column/row-parallel numerical equivalence,
//      and checkpoint_inspect SHA-256 verification on mixed INT8 + XeBit4 (I16 u_pack) checkpoints.

#include "../src/checkpoint_inspect.hpp"
#include "../src/hadamard_signs.hpp"
#include "../src/http_server.cpp"
#include "../src/qwen3_hybrid_layout.hpp"
#include "../src/qwen4_i8_tiers.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (ok) ++g_pass;
    else ++g_fail;
}

Tokenizer make_qwen_tokenizer(bool with_o11y_marker) {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() /
                     ("xe-o11y-tok-" + std::to_string(getpid()) + "-" + (with_o11y_marker ? "1" : "0"));
    fs::create_directories(dir);
    std::string vocab_json = "{\"\\n\":0";
    int next_id = 1;
    for (int ch = 32; ch <= 126; ++ch) {
        char c = (char)ch;
        std::string key;
        if (c == '"' || c == '\\') key.push_back('\\');
        key.push_back(c);
        // ByteLevelQwen2 maps space (32) to U+0120 ("Ġ")
        if (ch == 32) vocab_json += ",\"\\u0120\":" + std::to_string(next_id++);
        else vocab_json += ",\"" + key + "\":" + std::to_string(next_id++);
    }
    vocab_json += ",\"\\u010a\":" + std::to_string(next_id++) + "}"; // ByteLevel '\n' -> U+010A ("Ċ")
    std::ofstream(dir / "tokenizer.json") << "{\n"
      << "  \"model\":{\"type\":\"BPE\",\"vocab\":" << vocab_json << ",\"merges\":[]},\n"
      << R"(  "added_tokens":[
        {"id":248044,"content":"<|endoftext|>","special":true},
        {"id":248045,"content":"<|im_start|>","special":true},
        {"id":248046,"content":"<|im_end|>","special":true},
        {"id":248068,"content":"<think>","special":true},
        {"id":248069,"content":"</think>","special":true},
        {"id":248058,"content":"<tool_call>","special":true},
        {"id":248059,"content":"</tool_call>","special":true},
        {"id":248060,"content":"<tool_response>","special":true},
        {"id":248061,"content":"</tool_response>","special":true}
      ]
    })";
    if (with_o11y_marker) {
        std::ofstream(dir / "chat_template.jinja") << "{#- O11y-1 Flash chat template. -#}\n";
    }
    Tokenizer tok;
    const bool loaded = tok.load(dir.string());
    fs::remove_all(dir);
    check(loaded, std::string("fixture tokenizer loads (o11y=") + (with_o11y_marker ? "true)" : "false)"));
    return tok;
}

void test_o11y_flash_template() {
    Tokenizer generic_tok = make_qwen_tokenizer(false);
    Tokenizer o11y_tok = make_qwen_tokenizer(true);
    check(!generic_tok.is_o11y_flash_template(), "generic qwen3_5 tokenizer does not enable O11y-1 Flash template");
    check(o11y_tok.is_o11y_flash_template(), "chat_template.jinja marker enables O11y-1 Flash template");

    const std::vector<ChatMessage> basic_msgs = {
        {"user", "  Check 5xx error ratio on checkout-api  "}
    };

    // 1. Default effort (unspecified -> "medium" -> empty reasoning_instructions, mandatory o11y_instructions present)
    {
        ChatTemplateOptions opt;
        const std::string rendered = o11y_tok.apply_chat_template("qwen3_5", basic_msgs, opt);
        check(rendered.find("Reasoning effort is set to") == std::string::npos,
              "default O11y-1 Flash effort is medium (no reasoning_instructions sentence)");
        check(rendered.find("<|im_start|>system\nWhenever a step needs a total, count, average, peak or ratio") == 0,
              "default system prompt starts directly with mandatory O11y-1 Flash PromQL/LogQL/TraceQL paragraph");
        check(rendered.find("write variable references with braces, ${name} or ${name:regex}; $name:regex is invalid.") != std::string::npos,
              "mandatory Grafana dashboard variable-braces rule is rendered verbatim");
        check(rendered.find("<|im_start|>user\nCheck 5xx error ratio on checkout-api<|im_end|>\n") != std::string::npos,
              "user message content is trimmed cleanly");
        check(rendered.ends_with("<|im_start|>assistant\n<think>\n"),
              "thinking-on generation prompt opens <think>\\n");
        const auto ids = o11y_tok.encode_chat("qwen3_5", basic_msgs, opt);
        check(o11y_tok.prompt_reasoning("qwen3_5", ids) == PromptReasoning::Open,
              "prompt_reasoning reports Open on thinking-on O11y-1 Flash prompt");
    }

    // 2. HTTP parse_thinking_options across medium / low / high / xhigh / off
    {
        std::string err;
        ChatTemplateOptions opt_med;
        check(parse_thinking_options(JsonParser::parse(R"({"reasoning_effort":"medium"})"), true, ThinkEffort::High, opt_med, err),
              "parse_thinking_options accepts medium");
        const std::string r_med = o11y_tok.apply_chat_template("qwen3_5", basic_msgs, opt_med);
        check(r_med.find("Reasoning effort is set to") == std::string::npos &&
              r_med.find("PromQL, LogQL or TraceQL") != std::string::npos,
              "explicit reasoning_effort=medium omits reasoning sentence and keeps O11y instructions");

        ChatTemplateOptions opt_low;
        check(parse_thinking_options(JsonParser::parse(R"({"reasoning_effort":"low"})"), true, ThinkEffort::High, opt_low, err),
              "parse_thinking_options accepts low");
        const std::string r_low = o11y_tok.apply_chat_template("qwen3_5", basic_msgs, opt_low);
        check(r_low.find("<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, "
                         "moving directly to the conclusion without unnecessary elaboration.\n\nWhenever a step needs") == 0,
              "reasoning_effort=low renders exact O11y low sentence before O11y instructions");

        ChatTemplateOptions opt_high;
        check(parse_thinking_options(JsonParser::parse(R"({"reasoning_effort":"high"})"), true, ThinkEffort::High, opt_high, err),
              "parse_thinking_options accepts high");
        const std::string r_high = o11y_tok.apply_chat_template("qwen3_5", basic_msgs, opt_high);
        check(r_high.find("<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task") == 0,
              "explicit reasoning_effort=high maps to xhigh sentence in O11y-1 Flash");

        ChatTemplateOptions opt_off;
        check(parse_thinking_options(JsonParser::parse(R"({"enable_thinking":false})"), true, ThinkEffort::High, opt_off, err),
              "parse_thinking_options accepts enable_thinking=false");
        const std::string r_off = o11y_tok.apply_chat_template("qwen3_5", basic_msgs, opt_off);
        check(r_off == "<|im_start|>user\nCheck 5xx error ratio on checkout-api<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n",
              "enable_thinking=false omits system block when no client system/tools exist and closes empty <think>");
        const auto ids_off = o11y_tok.encode_chat("qwen3_5", basic_msgs, opt_off);
        check(o11y_tok.prompt_reasoning("qwen3_5", ids_off) == PromptReasoning::Closed,
              "prompt_reasoning reports Closed on thinking-off O11y-1 Flash prompt");
    }

    // 3. Leading system + developer merge with '\n' and mid-conversation system rejection
    {
        const std::vector<ChatMessage> sys_msgs = {
            {"system", "  Cluster: eu-central-1  "},
            {"developer", "  Prefer PromQL range vectors of 5m.  "},
            {"user", "Latency spike?"}
        };
        ChatTemplateOptions opt;
        const std::string r = o11y_tok.apply_chat_template("qwen3_5", sys_msgs, opt);
        check(r.find("<|im_start|>system\nCluster: eu-central-1\nPrefer PromQL range vectors of 5m.\n\nWhenever a step needs") == 0,
              "leading system and developer messages merge with single newline before O11y instructions");

        bool rejected = false;
        try {
            (void)o11y_tok.apply_chat_template("qwen3_5", {
                {"user", "hi"},
                {"system", "late system"}
            }, opt);
        } catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()).find("System message must be at the beginning") != std::string::npos;
        }
        check(rejected, "mid-conversation system message fails closed with exact Jinja error");
    }

    // 4. Qwen3.8 XML tools, multi-call assistant turn, json_respace, grouped <tool_response>, preserve_thinking=false
    {
        ChatTemplateOptions opt;
        opt.preserve_thinking = false;
        opt.tools_json = {
            R"json({"type": "function", "function": {"name": "query_prometheus", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}, "opts": {"type": "object"}}}}})json"
        };
        const std::vector<ChatMessage> conv = {
            {"system", "Grafana MCP agent."},
            {"user", "First question"},
            {"assistant", "First answer", "old thought that should drop", "", {}},
            {"user", "Check CPU and memory"},
            {"assistant", "Running queries now.", "plan both queries", "", {
                {"c1", "query_prometheus", R"json({"expr":"sum(rate(cpu[5m]))","opts":{"step":15,"instant":false}})json"},
                {"c2", "query_prometheus", R"json({"expr":"node_memory_Active_bytes"})json"}
            }},
            {"tool", R"json({"status":"success","value":"4.2"})json", "", "c1"},
            {"tool", R"json({"status":"success","value":"8589934592"})json", "", "c2"}
        };
        const std::string r = o11y_tok.apply_chat_template("qwen3_5", conv, opt);
        check(r.find("# Tools\n\nYou have access to the following functions:\n\n<tools>\n") != std::string::npos &&
              r.find("<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format") != std::string::npos,
              "O11y-1 Flash renders Qwen3.8 XML # Tools preamble and <IMPORTANT> block");
        check(r.find("</IMPORTANT>\n\nGrafana MCP agent.\n\nWhenever a step needs") != std::string::npos,
              "O11y instructions appear at the very end of system message after tools and client system text");
        check(r.find("<|im_start|>assistant\nFirst answer<|im_end|>\n") != std::string::npos &&
              r.find("old thought that should drop") == std::string::npos,
              "preserve_thinking=false drops assistant thinking prior to last_query_index");
        const std::string want_assistant_turn =
            "<|im_start|>assistant\n<think>\nplan both queries\n</think>\n\nRunning queries now.\n\n"
            "<tool_call>\n<function=query_prometheus>\n"
            "<parameter=expr>\nsum(rate(cpu[5m]))\n</parameter>\n"
            "<parameter=opts>\n{\"step\": 15, \"instant\": false}\n</parameter>\n"
            "</function>\n</tool_call>\n"
            "<tool_call>\n<function=query_prometheus>\n"
            "<parameter=expr>\nnode_memory_Active_bytes\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>\n";
        check(r.find(want_assistant_turn) != std::string::npos,
              "assistant turn after last_query_index preserves <think> and renders exact XML <function>/<parameter> with json_respace");
        const std::string want_grouped_tools =
            "<|im_start|>user\n<tool_response>\n{\"status\":\"success\",\"value\":\"4.2\"}\n</tool_response>"
            "\n<tool_response>\n{\"status\":\"success\",\"value\":\"8589934592\"}\n</tool_response><|im_end|>\n";
        check(r.find(want_grouped_tools) != std::string::npos,
              "consecutive tool turns are grouped into a single user turn with <tool_response> blocks");

        // Verify ToolCallStreamParser parses the emitted XML tool call back into OpenAI JSON
        std::unordered_map<std::string, ToolParamSchema> schemas;
        schemas["query_prometheus"].param_types["expr"] = "string";
        schemas["query_prometheus"].param_types["opts"] = "object";
        ToolCallStreamParser parser(schemas, /*gemma=*/false);
        const auto parsed = parser.push(
            "<tool_call>\n<function=query_prometheus>\n"
            "<parameter=expr>\nsum(rate(cpu[5m]))\n</parameter>\n"
            "<parameter=opts>\n{\"step\": 15, \"instant\": false}\n</parameter>\n"
            "</function>\n</tool_call>");
        (void)parser.finish();
        check(parsed.calls.size() == 1 && parsed.calls[0].name == "query_prometheus",
              "ToolCallStreamParser extracts O11y-1 Flash XML function call");
        if (parsed.calls.size() == 1) {
            const JsonVal aj = JsonParser::parse(parsed.calls[0].arguments_json);
            check(aj.at("expr").as_str() == "sum(rate(cpu[5m]))" &&
                  aj.at("opts").at("step").as_int() == 15 &&
                  aj.at("opts").at("instant").as_bool() == false,
                  "ToolCallStreamParser coerces string and object XML parameters accurately");
        }

        // Verify tool_choice="function" when thinking is off
        ChatTemplateOptions tc_opt = opt;
        tc_opt.enable_thinking = false;
        tc_opt.effort = ThinkEffort::Off;
        tc_opt.tool_choice_mode = "function";
        tc_opt.tool_choice_name = "query_prometheus";
        const std::string prefill = o11y_tok.chat_tool_choice_prefill("qwen3_5", tc_opt);
        check(prefill == "<tool_call>\n<function=query_prometheus>\n",
              "chat_tool_choice_prefill uses Qwen3.8 XML prefix for O11y-1 Flash");
        const auto tc_ids = o11y_tok.encode_chat("qwen3_5", basic_msgs, tc_opt);
        check(o11y_tok.prompt_reasoning("qwen3_5", tc_ids, prefill) == PromptReasoning::Closed,
              "prompt_reasoning stays Closed when XML tool_choice prefill follows empty <think>");
    }
}

void test_qwen3_i8_tp2_and_inspect() {
    // 1. Verify Qwen3.8-27B / O11y-1 Flash TP=2 geometry and Xe2 2D block-write 64B pitch guard
    const xe2::Q3Dims global{
        /*H=*/5120, /*I=*/17408, /*Hq=*/24, /*Hkv=*/4, /*D=*/256, /*Hk=*/16, /*Hv=*/48
    };
    const xe2::Q3Shard tp0{0, 2};
    const xe2::Q3Shard tp1{1, 2};
    const auto local0 = xe2::q3_local_dims(global, tp0);
    const auto local1 = xe2::q3_local_dims(global, tp1);
    check(local0.Hq == 12 && local0.Hkv == 2 && local0.Hk == 8 && local0.Hv == 24 && local0.I == 8704,
          "TP=2 splits O11y-1 Flash 27B heads and MLP intermediate cleanly");
    const int fused_qkvzab_local_n = local0.c_qkv() + local0.hv_d() + 2 * local0.Hv; // 5120 + 3072 + 48 = 8240
    const int unfused_qkvz_local_n = local0.c_qkv() + local0.hv_d();                 // 5120 + 3072 = 8192
    const int unfused_ab_local_n   = 2 * local0.Hv;                                  // 48
    check((fused_qkvzab_local_n % 32) != 0 && (unfused_qkvz_local_n % 32) == 0 && (unfused_ab_local_n % 16) == 0,
          "TP=2 GDN pitch invariant: unfused qkvz (8192) is 32-col (64B) aligned while ab (48) stays 16-col VNNI aligned");
    check((local0.qkv_gate_n() % 32) == 0 && ((2 * local0.I) % 32) == 0 && (local0.H % 32) == 0,
          "all other TP=2 projections (qkv_gate=7168, gate_up=17408, row-parallel N=5120) are 32-col aligned");
    check((local0.hv_d() % 128) == 0 && (local0.q_n() % 128) == 0 && (local0.I % 128) == 0,
          "all TP=2 row-parallel K slices (3072, 3072, 8704) are 128-element Hadamard-block aligned");
    (void)local1;

    // 1b. Verify v0.14.0 q3_validate_quant_config accepts int8_had128_v1 (group_size=0) & xebit_mixed_v1 (group_size=16)
    {
        const JsonVal cfg_86 = JsonParser::parse(R"json({
          "quantization_config": {
            "quant_method": "xebit",
            "format_version": "int8_had128/1",
            "layout": "int8_had128_v1",
            "xebit_tier": "XeBit8.6",
            "group_size": 0,
            "rotation": "Had128NoPerm",
            "had_block": 128,
            "had_seed": 101,
            "sign_sha256_by_k": {"5120": "0000000000000000000000000000000000000000000000000000000000000000"}
          }
        })json");
        const auto qh86 = xe2::q3_validate_quant_config(cfg_86);
        check(qh86.default_bits == 8 && qh86.xebit_tier == "XeBit8.6" && qh86.require_sign_sha,
              "q3_validate_quant_config accepts int8_had128_v1 with group_size=0");

        bool bad_gs_rejected = false;
        try {
            (void)xe2::q3_validate_quant_config(JsonParser::parse(R"json({
              "quantization_config": {
                "quant_method": "xebit",
                "layout": "xe2_dpas_native_v1",
                "group_size": 0,
                "rotation": "Had128NoPerm"
              }
            })json"));
        } catch (const std::runtime_error&) {
            bad_gs_rejected = true;
        }
        check(bad_gs_rejected, "q3_validate_quant_config rejects group_size=0 on 4-bit xe2_dpas_native_v1");
    }

    // 2. Verify i8tiers::i8_validate_module + i8_pack_vnni + TP=2 column & row slicing numerical exactness
    {
        constexpr int N = 64, K = 256;
        std::vector<int8_t> w(N * K);
        std::vector<float> sc(N);
        for (int n = 0; n < N; ++n) {
            sc[n] = 0.0125f * (float)(n + 1);
            for (int k = 0; k < K; ++k) {
                w[(size_t)n * K + k] = (int8_t)(((n * 17 + k * 31) % 255) - 127);
            }
        }
        const std::string verr = xe2::i8tiers::i8_validate_module(
            xe2::i8tiers::Meta{0, 128},
            xe2::i8tiers::TensorInfo{"I8", {N, K}, (size_t)N * K},
            xe2::i8tiers::TensorInfo{"F32", {N}, (size_t)N * sizeof(float)},
            false, 0, K, N);
        check(verr.empty(), "i8_validate_module accepts valid int8_had128 [N, K] I8 + [N] F32");

        // Pack full and pack two TP=2 row-parallel K halves [0..128) and [128..256)
        const std::vector<uint32_t> vnni_full = xe2::i8tiers::i8_pack_vnni(w.data(), N, K);

        std::vector<int8_t> w_r0(N * (K / 2)), w_r1(N * (K / 2));
        for (int n = 0; n < N; ++n) {
            std::memcpy(w_r0.data() + (size_t)n * (K / 2), w.data() + (size_t)n * K, K / 2);
            std::memcpy(w_r1.data() + (size_t)n * (K / 2), w.data() + (size_t)n * K + (K / 2), K / 2);
        }
        const std::vector<uint32_t> vnni_r0 = xe2::i8tiers::i8_pack_vnni(w_r0.data(), N, K / 2);
        const std::vector<uint32_t> vnni_r1 = xe2::i8tiers::i8_pack_vnni(w_r1.data(), N, K / 2);

        // Decode VNNI layout [N/16, K/32, 128] uint32 back to int8 and verify dot product parity
        auto dot_from_vnni = [](const std::vector<uint32_t>& vnni, const std::vector<float>& x,
                                const std::vector<float>& scales, int n_cols, int k_dim, int x_off) {
            std::vector<float> y(n_cols, 0.0f);
            const int kb_tot = k_dim / 32;
            for (int nb = 0; nb < n_cols / 16; ++nb) {
                for (int kb = 0; kb < kb_tot; ++kb) {
                    const uint32_t* tile = vnni.data() + ((size_t)nb * kb_tot + kb) * 128;
                    for (int half = 0; half < 2; ++half) {
                        for (int lane = 0; lane < 16; ++lane) {
                            for (int d = 0; d < 4; ++d) {
                                const uint32_t word = tile[half * 64 + d * 16 + lane];
                                for (int b = 0; b < 4; ++b) {
                                    const int8_t wv = (int8_t)((word >> (8 * b)) & 0xFFu);
                                    const int k = kb * 32 + half * 16 + d * 4 + b;
                                    y[nb * 16 + lane] += x[x_off + k] * (float)wv;
                                }
                            }
                        }
                    }
                }
            }
            for (int c = 0; c < n_cols; ++c) y[c] *= scales[c];
            return y;
        };

        std::vector<float> x(K);
        for (int k = 0; k < K; ++k) x[k] = 0.03f * (float)((k % 19) - 9);
        const auto y_full = dot_from_vnni(vnni_full, x, sc, N, K, 0);
        const auto y_0 = dot_from_vnni(vnni_r0, x, sc, N, K / 2, 0);
        const auto y_1 = dot_from_vnni(vnni_r1, x, sc, N, K / 2, K / 2);
        float max_diff = 0.0f;
        for (int n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) ref += x[k] * (float)w[(size_t)n * K + k];
            ref *= sc[n];
            max_diff = std::max(max_diff, std::fabs(y_full[n] - ref));
            max_diff = std::max(max_diff, std::fabs((y_0[n] + y_1[n]) - ref));
        }
        check(max_diff < 1e-4f, "VNNI pack + TP=2 row-parallel split matches exact FP32 dot product");
    }

    // 3. Verify inspect_checkpoint + --verify-sha256 on mixed XeBit5.8 (INT8 + XeBit4 I16 u_pack + BF16)
    {
        namespace fs = std::filesystem;
        const auto dir = fs::temp_directory_path() / ("xe-o11y-inspect-" + std::to_string(getpid()));
        fs::create_directories(dir);
        const std::string k128_sha = xe2::sha256_hex(
            reinterpret_cast<const uint8_t*>(xe2::make_hadamard_signs(128, 101, "", false).data()), 128);
        std::string lt_json = "[";
        for (int l = 0; l < 64; ++l) {
            if (l > 0) lt_json += ",";
            lt_json += ((l + 1) % 4 == 0) ? "\"full_attention\"" : "\"linear_attention\"";
        }
        lt_json += "]";
        std::ofstream(dir / "config.json") << R"json({
          "model_type": "qwen3_5",
          "language_model_only": true,
          "text_config": {
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "hidden_size": 5120,
            "mtp_num_hidden_layers": 1,
            "layer_types": )json" << lt_json << R"json(
          },
          "quantization_config": {
            "quant_method": "xebit",
            "format_version": "xebit_mixed/2",
            "layout": "xebit_mixed_v1",
            "tier": "XeBit5.8",
            "xebit_tier": "XeBit5.8",
            "group_size": 16,
            "rotation": "Had128NoPerm",
            "had_block": 128,
            "had_seed": 101,
            "sign_sha256_by_k": {"128": ")json" << k128_sha << R"json("}
          }
        })json";

        // 16x128 INT8 module (2048 B + 64 B) + 16x128 XeBit4 module (q_pack I32 [16,16]=1024 B, u_pack I16 [2,16]=64 B, d_row F32 [16]=64 B)
        const std::string hdr = R"json({)json"
            R"json("attn.i8_weight":{"dtype":"I8","shape":[16,128],"data_offsets":[0,2048]},)json"
            R"json("attn.i8_scale":{"dtype":"F32","shape":[16],"data_offsets":[2048,2112]},)json"
            R"json("mlp.q_pack":{"dtype":"I32","shape":[16,16],"data_offsets":[2112,3136]},)json"
            R"json("mlp.u_pack":{"dtype":"I16","shape":[2,16],"data_offsets":[3136,3200]},)json"
            R"json("mlp.d_row":{"dtype":"F32","shape":[16],"data_offsets":[3200,3264]},)json"
            R"json("norm.weight":{"dtype":"BF16","shape":[16],"data_offsets":[3264,3296]})json"
            R"json(})json";
        std::vector<uint8_t> payload(3296, 0x2A);
        {
            std::ofstream sf(dir / "model-00001-of-00001.safetensors", std::ios::binary);
            const uint64_t hlen = hdr.size();
            sf.write(reinterpret_cast<const char*>(&hlen), 8);
            sf.write(hdr.data(), (std::streamsize)hdr.size());
            sf.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
        }
        std::ofstream(dir / "model.safetensors.index.json") << R"({
          "metadata": {"total_size": 3296},
          "weight_map": {
            "attn.i8_weight": "model-00001-of-00001.safetensors",
            "attn.i8_scale": "model-00001-of-00001.safetensors",
            "mlp.q_pack": "model-00001-of-00001.safetensors",
            "mlp.u_pack": "model-00001-of-00001.safetensors",
            "mlp.d_row": "model-00001-of-00001.safetensors",
            "norm.weight": "model-00001-of-00001.safetensors"
          }
        })";
        auto h_slice = [&](size_t a, size_t b) {
            return xe2::sha256_hex(payload.data() + a, b - a);
        };
        std::ofstream(dir / "tensor_sha256_manifest.json")
            << "{\"num_tensors\":6,\"tensors\":{"
            << "\"attn.i8_weight\":\"" << h_slice(0, 2048) << "\","
            << "\"attn.i8_scale\":\"" << h_slice(2048, 2112) << "\","
            << "\"mlp.q_pack\":\"" << h_slice(2112, 3136) << "\","
            << "\"mlp.u_pack\":\"" << h_slice(3136, 3200) << "\","
            << "\"mlp.d_row\":\"" << h_slice(3200, 3264) << "\","
            << "\"norm.weight\":\"" << h_slice(3264, 3296) << "\"}}";

        std::ostringstream out;
        xe2::inspect_checkpoint(dir.string(), /*verify_hashes=*/true, /*json=*/true, out);
        const JsonVal rep = JsonParser::parse(out.str());
        check(rep.at("tier").as_str() == "XeBit5.8" &&
              rep.at("verified_tensors").as_int() == 6 &&
              rep.at("tensors").at("INT8").at("count").as_int() == 1 &&
              rep.at("tensors").at("XeBit4").at("count").as_int() == 1 &&
              rep.at("tensors").at("BF16").at("count").as_int() == 1,
              "inspect_checkpoint verifies SHA-256 and classifies XeBit5.8 INT8 + XeBit4 (I16 u_pack) + BF16");
        const auto& est256k = rep.at("vram_estimates").arr.at(3);
        check(est256k.at("context").as_int() == 262144 &&
              est256k.at("fits_dual_b70").as_bool() &&
              est256k.at("tp2_gib_per_gpu").as_double() < 11.0,
              "inspect_checkpoint counts only full_attention layer_types + MTP for 256K hybrid KV estimate");
        fs::remove_all(dir);
    }
}

} // namespace

int main() {
    test_o11y_flash_template();
    test_qwen3_i8_tp2_and_inspect();
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
