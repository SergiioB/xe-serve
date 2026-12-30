// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression:
//   1. Zero-flag auto-tune recommendations across all 12 engine families + unknown model_type:
//      no Qwen4-only flags leak into engines that reject them.
//   2. A malformed sibling tool call preserves already-parsed valid tool calls and is surfaced
//      as content instead of wiping the turn (fail-closed only when zero valid calls remain).
//   3. GPU logit filter capability policy and double-buffered upload/launch slot bookkeeping.

#include "../src/auto_profile.hpp"
#include "../src/gpu_sampler_filter.hpp"
#include "../src/http_server.cpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

using namespace xe2;
using namespace xe2::hwpolicy;

std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n')) ++i;
        if (i >= s.size()) break;
        std::size_t j = i;
        while (j < s.size() && s[j] != ' ' && s[j] != '\t' && s[j] != '\n') ++j;
        out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

bool has_token(const std::vector<std::string>& t, const std::string& flag) {
    for (const auto& x : t) if (x == flag) return true;
    return false;
}

bool has_token_value(const std::vector<std::string>& t, const std::string& flag, const std::string& value) {
    for (std::size_t i = 0; i + 1 < t.size(); ++i)
        if (t[i] == flag && t[i + 1] == value) return true;
    return false;
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

Topology make_topology(int gpus = 1, uint64_t vram_gib = 32, uint64_t ram_gib = 64) {
    Topology t;
    t.cpu.isa = CpuIsa::Avx2Fma;
    t.cpu.physical_cores = 8;
    t.cpu.logical_cores = 16;
    t.cpu.l3_bytes = 96ULL << 20;
    t.mem.total = ram_gib << 30;
    t.mem.available = (ram_gib - 8) << 30;
    t.mem.budget = t.mem.available;
    t.gpu.count = gpus;
    t.gpu.arch = vram_gib >= 28 ? "bmg_g31" : "bmg_g21";
    t.gpu.vram_bytes = vram_gib << 30;
    t.gpu.pcie_gt_s = 32.0;
    t.gpu.pcie_width = 16;
    t.gpu.bcs_copy_engine = true;
    t.storage.kind = StorageKind::Nvme;
    t.storage.nvme_gen = 4;
    t.storage.nvme_width = 4;
    return t;
}

ModelProfile make_profile(const std::string& model_type, ModelFormat fmt = ModelFormat::Exl3Mul1) {
    ModelProfile m;
    m.model_type = model_type;
    m.format = fmt;
    m.moe = false;
    m.weights_bytes = 16ULL << 30;
    return m;
}

void test_family_engine_mapping() {
    const std::vector<std::string> non_other = {
        "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text",
        "qwen3_5", "qwen3_5_text", "qwen3_next",
        "llama", "qwen3",
        "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text",
        "deepseek_v41", "deepseek_v41_text",
        "glm5_next", "glm5_next_text",
        "hy_v4_flash", "hy_v4_flash_text",
        "nemochonk", "nemochonk_text", "mistral5", "mistral_large5",
        "muse_glimmer", "muse_glimmer_text",
        "nemotron_h", "nemotron_h_cascade3",
        "lfm3",
        "inkling2", "inkling2_loop",
    };
    for (const auto& mt : non_other) {
        check(engine_from_model_type(mt) != Engine::Other, "engine_from_model_type maps " + mt);
    }
    check(engine_from_model_type("not_a_real_family") == Engine::Other, "unknown model_type maps to Engine::Other");
}

void test_zero_flag_recommendations() {
    const Topology t1 = make_topology(1, 32, 64);
    const Topology t2 = make_topology(2, 32, 128);

    // Qwen4 MoE keeps its hardware-mapped matrix.
    {
        const ModelProfile m = make_profile("qwen4_moe");
        const Recommendation r = recommend(t1, m, resolve_cpu_cold(CpuColdRequest::Off, t1, m));
        check(r.profile == "qwen4-32gb", "Qwen4 MoE keeps qwen4-32gb profile");
        const auto tok = split_ws(r.command);
        check(has_token_value(tok, "--kv-quant", "int8") && has_token_value(tok, "--max-seq", "262144") &&
                  has_token_value(tok, "--prefill-layer-slice", "2"),
              "Qwen4 MoE still receives its validated hardware flags");
        check(r.command.rfind("xe-serve serve --model <model-dir>", 0) == 0, "Qwen4 command prefix");
    }

    struct Family {
        const char* model_type;
        const char* profile;
        std::vector<const char*> allowed_flags;
    };
    const std::vector<Family> families = {
        {"qwen4", "qwen4-dense-default", {"--max-seq"}},
        {"qwen3_5", "qwen3-hybrid-default", {"--kv-quant", "--max-seq"}},
        {"qwen3_next", "qwen3-hybrid-default", {"--kv-quant", "--max-seq"}},
        {"llama", "llama-dense-default", {"--kv-quant", "--max-seq"}},
        {"qwen3", "llama-dense-default", {"--kv-quant", "--max-seq"}},
        {"gemma4", "gemma4-default", {"--max-seq"}},
        {"gemma4_text", "gemma4-default", {"--max-seq"}},
        {"nemotron_h", "nemotron-h-default", {"--max-seq"}},
        {"nemotron_h_cascade3", "nemotron-h-default", {"--max-seq"}},
        {"lfm3", "lfm3-single-gpu", {"--max-seq"}},
        {"hy_v4_flash", "hy41-default", {"--max-seq"}},
        {"inkling2", "inkling2-default", {"--max-seq"}},
        {"inkling2_loop", "inkling2-default", {"--max-seq"}},
    };
    for (const Family& f : families) {
        const ModelProfile m = make_profile(f.model_type);
        const Recommendation r = recommend(t1, m, resolve_cpu_cold(CpuColdRequest::Off, t1, m));
        check(r.profile == f.profile, std::string(f.model_type) + " picks " + f.profile + " (got " + r.profile + ")");
        check(r.command.rfind("xe-serve serve --model <model-dir>", 0) == 0,
              std::string(f.model_type) + " command prefix");
        check(r.command.find("/home/") == std::string::npos, std::string(f.model_type) + " command has no host paths");
        const auto tok = split_ws(r.command);
        check(tok.size() >= 4 && tok[0] == "xe-serve" && tok[1] == "serve" && tok[2] == "--model" &&
                  tok[3] == "<model-dir>",
              std::string(f.model_type) + " base command tokens");
        std::set<std::string> allowed;
        for (const char* a : f.allowed_flags) allowed.insert(a);
        // Every flag after the base tokens must be in the family allow-list (with a small set of value tokens).
        std::set<std::string> values = {"int8", "131072", "65536", "32768"};
        bool only_allowed = true;
        for (std::size_t i = 4; i < tok.size(); ++i) {
            if (!tok[i].empty() && tok[i][0] == '-' && tok[i].rfind("--", 0) == 0) {
                if (!allowed.count(tok[i])) only_allowed = false;
            } else if (!values.count(tok[i])) {
                only_allowed = false;
            }
        }
        check(only_allowed, std::string(f.model_type) + " emits only engine-compatible flags: " + r.command);
        // Explicitly forbid the Qwen4-35B-A3B MoE-only defaults on every non-Qwen4 family here.
        for (const char* bad : {"--max-concurrent", "--mtp-k", "--prefill-layer-slice", "--moe-cache-slots",
                                "--dflash", "--dflash-k", "--tp", "--pp", "--ep", "--moe-host-gb", "--moe-cpu-cold"}) {
            check(!has_token(tok, bad), std::string(f.model_type) + " omits " + bad);
        }
        if (r.profile == "lfm3-single-gpu" || r.profile == "gemma4-default" || r.profile == "nemotron-h-default" ||
            r.profile == "hy41-default" || r.profile == "inkling2-default") {
            check(!has_token(tok, "--kv-quant"), std::string(f.model_type) + " omits --kv-quant (engine accepts BF16 only)");
        }
        // The autoprofile plan must preserve the same safe flags (minus placeholders).
        const auto plan = xe2::autoprofile::plan_from_recommendation(r, {"xe-serve", "serve", "--model", "/models/x"});
        const std::vector<std::string> defaults = {"--max-seq", "131072", "65536", "32768", "--kv-quant", "int8"};
        for (const auto& a : plan.applied_args) {
            bool ok = false;
            for (const auto& d : defaults) if (a == d) ok = true;
            check(ok, std::string(f.model_type) + " autoprofile applies only safe default tokens (got " + a + ")");
        }
    }

    // Existing tuned families must not receive Qwen4-only incompatible flags.
    {
        const ModelProfile m = make_profile("muse_glimmer", ModelFormat::Int4);
        const Recommendation r = recommend(t1, m, resolve_cpu_cold(CpuColdRequest::Off, t1, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "muse-glimmer-15-32gb", "Muse profile unchanged");
        check(has_token_value(tok, "--kv-quant", "int4"), "Muse gets int4 KV");
        check(!has_token_value(tok, "--kv-quant", "int8") && !has_token(tok, "--mtp-k") &&
                  !has_token(tok, "--max-concurrent") && !has_token(tok, "--prefill-layer-slice") &&
                  !has_token(tok, "--moe-cache-slots"),
              "Muse omits Qwen4-only incompatible flags");
    }
    {
        ModelProfile m = make_profile("nemochonk", ModelFormat::Mxfp4);
        m.moe = true;
        const Recommendation r = recommend(t2, m, resolve_cpu_cold(CpuColdRequest::Off, t2, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "nemochonk-nano-95b", "NemoChonk profile unchanged");
        check(!has_token(tok, "--kv-quant") && !has_token(tok, "--max-concurrent") &&
                  !has_token(tok, "--prefill-layer-slice") && !has_token(tok, "--dflash"),
              "NemoChonk omits Qwen4-only incompatible flags");
    }
    {
        ModelProfile m = make_profile("deepseek_v41");
        m.moe = true;
        const Recommendation r = recommend(t2, m, resolve_cpu_cold(CpuColdRequest::Off, t2, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "giant-moe-deepseek-v41", "DeepSeek profile unchanged");
        check(!has_token(tok, "--kv-quant") && !has_token(tok, "--max-concurrent") &&
                  !has_token(tok, "--mtp-k") && !has_token(tok, "--prefill-layer-slice") &&
                  !has_token(tok, "--moe-cache-slots"),
              "DeepSeek omits Qwen4-only incompatible flags");
        check(has_token(tok, "--moe-host-gb") && has_token_value(tok, "--max-seq", "131072"),
              "DeepSeek keeps validated host/max-seq flags");
    }
    {
        ModelProfile m = make_profile("glm5_next");
        m.moe = true;
        const Recommendation r = recommend(t2, m, resolve_cpu_cold(CpuColdRequest::Off, t2, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "giant-moe-glm-flash", "GLM profile unchanged");
        check(!has_token(tok, "--kv-quant") && !has_token(tok, "--max-concurrent") &&
                  !has_token(tok, "--mtp-k") && !has_token(tok, "--prefill-layer-slice") &&
                  !has_token(tok, "--moe-cache-slots") && !has_token(tok, "--dflash"),
              "GLM omits Qwen4-only incompatible flags");
    }

    // Unknown model_type: conservative fail-safe, zero injected flags.
    {
        const ModelProfile m = make_profile("brand_new_arch");
        const Recommendation r = recommend(t1, m, resolve_cpu_cold(CpuColdRequest::Off, t1, m));
        check(r.profile == "generic-failsafe", "unknown model_type uses generic-failsafe profile");
        check(r.command == "xe-serve serve --model <model-dir>",
              "unknown model_type command injects zero flags (got " + r.command + ")");
        check(!r.notes.empty(), "unknown model_type explains the fail-safe default");
    }
}

// ---- malformed sibling tool-call recovery ----------------------------------------------------------

Tokenizer make_byte_tokenizer() {
    std::vector<int> bs, cs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b)
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n++); }
    std::string vocab;
    for (size_t i = 0; i < cs.size(); ++i) {
        std::string ch;
        json_append_utf8(ch, (uint32_t)cs[i]);
        vocab += (i ? "," : "") + json_escape(ch) + ":" + std::to_string(i);
    }
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe-zero-flag-tools-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "tokenizer.json")
        << "{\"model\":{\"type\":\"BPE\",\"vocab\":{" << vocab << "},\"merges\":[]},\"added_tokens\":["
        << "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},"
        << "{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},"
        << "{\"id\":248068,\"content\":\"<think>\",\"special\":true},"
        << "{\"id\":248069,\"content\":\"</think>\",\"special\":true}]}";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, "fixture: byte tokenizer loads");
    return tok;
}

GenResult run_nemochonk_tool_turn(const Tokenizer& tok, const std::string& output) {
    HttpServerConfig cfg;
    cfg.model_family = "nemochonk";
    cfg.max_seq = 1 << 16;
    cfg.default_thinking = false;
    PreparedChat p;
    p.is_chat = true;
    p.tools_enabled = true;
    p.tool_schemas["edit"] = {};
    p.prompt_reasoning = PromptReasoning::None;
    p.greq.prompt_ids = {1, 2};
    p.greq.max_tokens = 64;
    p.greq.sampling.temperature = 0.0f;
    p.greq.stop_on_eos = true;
    p.greq.thinking_close_id = -1;
    p.greq.thinking_tool_call_id = -1;
    const std::vector<int32_t> script = tok.encode(output, /*add_bos=*/false, /*allow_special=*/false);
    GenerateFn gen = [&](const GenerateRequest&, TokenCallback cb) {
        GenerateStats st;
        st.prompt_tokens = 2;
        for (int32_t t : script) {
            if (!cb(t, nullptr)) break;
            ++st.completion_tokens;
        }
        st.finish_reason = "stop";
        return st;
    };
    xe2::HttpMetricsRegistry metrics;
    return run_generation(cfg, tok, gen, p, /*cfd=*/-1, GenSink{}, metrics);
}

void test_malformed_sibling_preserves_valid_calls() {
    const Tokenizer tok = make_byte_tokenizer();
    // Valid call followed by a truncated/malformed sibling call.
    {
        const std::string output =
            "before [TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"} [TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\"";
        const GenResult r = run_nemochonk_tool_turn(tok, output);
        check(!r.failed, "mixed valid+malformed turn is recoverable (not HTTP 500): " + r.error);
        check(r.error_code.empty(), "mixed turn leaves error_code empty");
        check(r.tool_calls.size() == 1, "mixed turn preserves the valid sibling tool call");
        if (r.tool_calls.size() == 1) {
            check(r.tool_calls[0].name == "edit" && contains(r.tool_calls[0].arguments_json, "a.txt"),
                  "preserved tool call keeps its name/arguments");
        }
        check(contains(r.full_content, "before"), "content before the valid call is preserved");
        check(contains(r.full_content, "[TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\""),
              "malformed sibling text is surfaced in content: " + r.full_content);
    }
    // Malformed closed JSON sibling after a valid call.
    {
        const std::string output =
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"}[TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\",\"x\":}";
        const GenResult r = run_nemochonk_tool_turn(tok, output);
        check(!r.failed && r.tool_calls.size() == 1, "malformed closed sibling preserves the valid call");
        check(contains(r.full_content, "\"x\":}"), "malformed closed sibling text is surfaced: " + r.full_content);
    }
    // Zero valid calls + unrecoverable corruption stays fail-closed (no body leak).
    {
        const std::string output = "before [TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\"";
        const GenResult r = run_nemochonk_tool_turn(tok, output);
        check(r.failed && r.error_code == "invalid_tool_call" && r.tool_calls.empty(),
              "malformed-only turn still fails closed with invalid_tool_call");
        check(!contains(r.full_content, "[TOOL_CALLS]") && !contains(r.full_content, "b.txt"),
              "malformed-only turn keeps the broken frame out of content: " + r.full_content);
    }
    // Parser-level: valid call parsed before malformed sibling is returned with invalid_call()=true
    // and a non-empty invalid_call_text().
    {
        const std::unordered_map<std::string, ToolParamSchema> schemas{{"edit", {}}};
        ToolCallStreamParser parser(schemas, ToolFormat::MistralV15);
        const std::string input =
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"}[TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\"";
        auto out = parser.push(input);
        auto tail = parser.finish();
        out.calls.insert(out.calls.end(), tail.calls.begin(), tail.calls.end());
        check(parser.invalid_call(), "parser reports invalid_subsequent sibling");
        check(!parser.invalid_call_text().empty() && contains(parser.invalid_call_text(), "b.txt"),
              "parser keeps malformed call text for recovery");
        check(out.calls.size() == 1 && out.calls[0].name == "edit" && contains(out.calls[0].arguments_json, "a.txt"),
              "parser keeps the valid sibling call");
    }
}

// ---- GPU filter capability and double-buffer bookkeeping --------------------------------------------

struct CapEngine {
    int l0_ = 0;
    float logits[8]{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    void* d_logits_ = logits;
    struct { int size = 1; } shard_;
    std::vector<void*> peers_;
    int tp_size_ = 1;
    int tp_rank_ = 0;
    int vocab_local_ = 8;
    struct { int vocab_size = 8; } cfg_{};
    bool softcap = false;
    bool exl3_deferred_softcap() const noexcept { return softcap; }
};

struct PingPongRt {
    using Kernel = const char*;
    int active_cl_ = 2; // graph recording: legacy apply() must refuse this state
    int cmdlist_ = 1;
    int launches = 0;
    int alloc_count = 0;
    std::vector<std::unique_ptr<std::byte[]>> slabs;
    std::vector<void*> device_allocs;
    std::vector<void*> h2d_dsts;
    Kernel try_get_kernel(int mod, Kernel name) const { return mod == 2 ? name : nullptr; }
    void* alloc_host(size_t n) {
        slabs.push_back(std::make_unique<std::byte[]>(n ? n : 1));
        return slabs.back().get();
    }
    void* alloc_device(size_t n) {
        slabs.push_back(std::make_unique<std::byte[]>(n ? n : 1));
        device_allocs.push_back(slabs.back().get());
        return slabs.back().get();
    }
    void free_host(void*) {}
    void free_device(void*, size_t) {}
    void h2d(void* dst, const void*, size_t) { h2d_dsts.push_back(dst); }
    template <class... Args>
    void launch(Kernel, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const Args&...) {
        ++launches;
    }
};

struct FilterEngine {
    PingPongRt l0_;
    float logits[8]{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    void* d_logits_ = logits;
    struct { int size = 1; } shard_;
    std::vector<void*> peers_;
    bool softcap = false;
    bool exl3_deferred_softcap() const noexcept { return softcap; }
    void read_topk_logits(int, int K, float* out_v, int* out_i) {
        for (int k = 0; k < K; ++k) { out_v[k] = -std::numeric_limits<float>::infinity(); out_i[k] = 0; }
        out_v[0] = 42.0f;
        out_i[0] = 3;
    }
    void read_all_logits(float* dst, int) { std::memcpy(dst, logits, sizeof(logits)); }
};

void test_gpu_filter_capability_and_double_buffer() {
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.logit_bias = {{1, 0.5f}};

    CapEngine eng;
    check(engine_can_gpu_filter_logits(eng, sp, true), "single-GPU greedy filter is enabled");
    check(!engine_can_gpu_filter_logits(eng, sp, false), "disabled filter is refused");
    SamplingParams lp = sp;
    lp.logprob_top = 5;
    check(!engine_can_gpu_filter_logits(eng, lp, true), "logprobs preserves host fallback");
    eng.softcap = true;
    check(!engine_can_gpu_filter_logits(eng, sp, true), "deferred softcap preserves host fallback");
    eng.softcap = false;
    eng.shard_.size = 2;
    check(!engine_can_gpu_filter_logits(eng, sp, true), "sharded logits preserve host fallback");
    eng.shard_.size = 1;
    eng.peers_.push_back(&eng);
    check(!engine_can_gpu_filter_logits(eng, sp, true), "TP peers preserve host fallback");
    eng.peers_.clear();
    eng.tp_size_ = 2;
    eng.tp_rank_ = 0;
    eng.vocab_local_ = 8;
    check(engine_can_gpu_filter_logits(eng, sp, true), "tp>1 rank 0 with full logits is allowed");
    eng.tp_rank_ = 1;
    check(!engine_can_gpu_filter_logits(eng, sp, true), "tp rank 1 is refused");
    eng.tp_rank_ = 0;
    eng.vocab_local_ = 4;
    check(!engine_can_gpu_filter_logits(eng, sp, true), "tp sharded vocab is refused");
    eng.vocab_local_ = 8;
    eng.tp_size_ = 1;

    // Double-buffer bookkeeping and try_sample using the prepare/launch path during graph recording.
    {
        FilterEngine e;
        GpuLogitFilterDevice<PingPongRt, int> dev(e.l0_, 1, 2, 8);
        check(dev.available(), "filter device available");
        const size_t stride = dev.slot_stride_bytes();
        check(stride >= 64 && (stride & 63u) == 0u, "slot stride aligned");
        GpuLogitFilterPlan plan(sp, 8);
        Sampler sampler(sp, {});
        std::set<int> eos;
        std::vector<float> host;
        int fb = 0, tok = -1;
        check(try_sample_gpu_filtered_row(e, &dev, plan, 8, sp, sampler, nullptr, eos, host, fb, tok),
              "try_sample works through the double-buffered path under graph recording");
        check(tok == 3, "try_sample returned the engine top token");
        check(!dev.slot_pending(0) && !dev.slot_pending(1), "slot cleared after readback");
        check(e.l0_.h2d_dsts.size() == 1 && e.l0_.h2d_dsts[0] == e.l0_.device_allocs[0],
              "first upload used slot 0");
        check(try_sample_gpu_filtered_row(e, &dev, plan, 8, sp, sampler, nullptr, eos, host, fb, tok),
              "second try_sample succeeds");
        check(e.l0_.h2d_dsts.size() == 2 && e.l0_.h2d_dsts[1] == static_cast<std::byte*>(e.l0_.device_allocs[0]) + stride,
              "second upload ping-ponged to slot 1");
        check(!dev.slot_pending(0) && !dev.slot_pending(1), "second slot cleared after readback");
        // Direct slot bookkeeping: slot 0 and 1 can both be pending, duplicate slot 0 refused.
        GpuLogitFilterDevice<PingPongRt, int>::PreparedSlot ps0{}, ps1{};
        check(dev.prepare_upload_slot(0, plan, {}, ps0) && dev.slot_pending(0), "prepare slot 0");
        check(!dev.prepare_upload_slot(0, plan, {}, ps1), "pending slot 0 refused");
        check(dev.prepare_upload_slot(1, plan, {}, ps1) && dev.slot_pending(1), "prepare slot 1 while slot 0 pending");
        check(dev.pick_upload_slot() == -1, "pick_upload_slot refuses when both slots pending");
        dev.after_sync_slot(0);
        check(!dev.slot_pending(0) && dev.slot_pending(1), "after_sync_slot clears only slot 0");
        check(dev.pick_upload_slot() == 0, "pick_upload_slot returns freed slot 0");
        dev.after_sync_all();
        check(!dev.slot_pending(0) && !dev.slot_pending(1), "after_sync_all clears both slots");
    }
}

}  // namespace

int main() {
    test_family_engine_mapping();
    test_zero_flag_recommendations();
    test_malformed_sibling_preserves_valid_calls();
    test_gpu_filter_capability_and_double_buffer();
    std::printf("test_zero_flag_autotune_and_tools_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
