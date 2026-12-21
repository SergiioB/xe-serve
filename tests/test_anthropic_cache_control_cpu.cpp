// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for Anthropic cache_control breakpoint translation and usage accounting.
#include "anthropic_api.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace xe2;

static int g_fail = 0;

static void check(bool ok, const std::string& what, const std::string& detail = {}) {
    std::printf("[%s] %s%s\n", ok ? "PASS" : "FAIL", what.c_str(),
                (!ok && !detail.empty()) ? (" :: " + detail).c_str() : "");
    if (!ok) ++g_fail;
}

static JsonVal translate(const std::string& body, std::vector<std::string>* warnings = nullptr) {
    JsonVal out;
    std::string err;
    std::vector<std::string> local_warnings;
    const bool ok = anthropic::translate_request(JsonParser::parse(body), out, err, local_warnings, true);
    check(ok, "cache_control request translates", err);
    if (warnings) *warnings = local_warnings;
    return out;
}

static std::vector<long long> bps_of(const JsonVal& out) {
    std::vector<long long> bps;
    const JsonVal* arr = proto::jget(out, "_xe_cache_breakpoints_msg_idx");
    if (!arr || arr->type != JsonVal::Array) return bps;
    for (const auto& v : arr->arr) bps.push_back(v.as_int(-999));
    return bps;
}

static void test_tools_breakpoint() {
    const JsonVal out = translate(R"({
        "model":"m","max_tokens":8,
        "tools":[
          {"name":"a","input_schema":{"type":"object","properties":{}}},
          {"name":"b","input_schema":{"type":"object","properties":{}},"cache_control":{"type":"ephemeral"}}
        ],
        "messages":[{"role":"user","content":"hello"}]
    })");
    const auto bps = bps_of(out);
    check(bps.size() == 1 && bps[0] == -1, "tools[] cache_control produces the tools-prefix breakpoint");
}

static void test_system_coalesces_tools_prefix() {
    const JsonVal out = translate(R"({
        "model":"m","max_tokens":8,
        "tools":[{"name":"a","input_schema":{"type":"object","properties":{}},"cache_control":{"type":"ephemeral"}}],
        "system":[{"type":"text","text":"static system","cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"user","content":"hello"}]
    })");
    const auto bps = bps_of(out);
    check(bps.size() == 1 && bps[0] == 0, "system breakpoint represents the complete tools+system prefix");
}

static void test_first_breakpoint_is_stable_across_turns() {
    const std::string prefix = R"({
        "model":"m","max_tokens":8,
        "system":[{"type":"text","text":"static system","cache_control":{"type":"ephemeral"}}],
        "messages":[
          {"role":"user","content":[{"type":"text","text":"turn one"}]},
          {"role":"assistant","content":[{"type":"text","text":"working"}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"result","cache_control":{"type":"ephemeral"}}]}]})";
    const JsonVal first = translate(prefix);
    const JsonVal second = translate(R"({
        "model":"m","max_tokens":8,
        "system":[{"type":"text","text":"static system","cache_control":{"type":"ephemeral"}}],
        "messages":[
          {"role":"user","content":[{"type":"text","text":"turn one"}]},
          {"role":"assistant","content":[{"type":"text","text":"working"}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"result","cache_control":{"type":"ephemeral"}}]},
          {"role":"assistant","content":[{"type":"text","text":"continuing"}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"t2","content":"new result","cache_control":{"type":"ephemeral"}}]}]})");
    const auto a = bps_of(first);
    const auto b = bps_of(second);
    check(!a.empty() && !b.empty() && a[0] == 0 && b[0] == 0,
          "breakpoint #0 remains pinned to the static system prefix across turns");
    check(b.size() >= 3 && b[1] == 3 && b.back() == 5,
          "later cache_control blocks append ordered breakpoints instead of replacing breakpoint #0");
}

static void test_four_breakpoint_cap() {
    std::vector<std::string> warnings;
    const JsonVal out = translate(R"({
        "model":"m","max_tokens":8,
        "system":[{"type":"text","text":"static system","cache_control":{"type":"ephemeral"}}],
        "messages":[
          {"role":"user","content":[{"type":"text","text":"u1","cache_control":{"type":"ephemeral"}}]},
          {"role":"assistant","content":[{"type":"text","text":"a1","cache_control":{"type":"ephemeral"}}]},
          {"role":"user","content":[{"type":"text","text":"u2","cache_control":{"type":"ephemeral"}}]},
          {"role":"assistant","content":[{"type":"text","text":"a2","cache_control":{"type":"ephemeral"}}]},
          {"role":"user","content":"tail"}]})", &warnings);
    const auto bps = bps_of(out);
    check(bps.size() == 4 && bps[0] == 0, "at most four cache_control breakpoints are retained");
    bool warned = false;
    for (const auto& w : warnings) warned = warned || w.find("beyond the first 4") != std::string::npos;
    check(warned, "ignored fifth cache_control breakpoint is reported as a warning");
}

static void test_usage_accounting_identity() {
    anthropic::MessageAssembler asm_msg("msg_test", "m");
    const std::string start = asm_msg.start(1000, 750, 100);
    check(start.find("\"input_tokens\":150") != std::string::npos &&
              start.find("\"cache_creation_input_tokens\":100") != std::string::npos &&
              start.find("\"cache_read_input_tokens\":750") != std::string::npos,
          "message_start reports input/cache_creation/cache_read as a disjoint partition", start);

    proto::UsageCounts usage;
    usage.prompt_tokens = 1000;
    usage.cached_tokens = 750;
    usage.cache_creation_tokens = 100;
    usage.completion_tokens = 7;
    const std::string json = anthropic::MessageAssembler::usage_json(usage);
    check(json.find("\"input_tokens\":150") != std::string::npos &&
              json.find("\"cache_creation_input_tokens\":100") != std::string::npos &&
              json.find("\"cache_read_input_tokens\":750") != std::string::npos,
          "final usage reports non-zero cache creation and cache reads", json);
}

int main() {
    test_tools_breakpoint();
    test_system_coalesces_tools_prefix();
    test_first_breakpoint_is_stable_across_turns();
    test_four_breakpoint_cap();
    test_usage_accounting_identity();
    if (g_fail == 0) std::puts("test_anthropic_cache_control_cpu: all tests passed");
    return g_fail ? 1 : 0;
}
