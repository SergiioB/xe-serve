// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free tests of the one-enum tool prefill (src/tool_enum_prefill.hpp): which schemas qualify, that the prompt ends with
// exactly the text the stream parser is primed with, and that prefill + generated value parse to the full call.
#include "../src/http_server.cpp"
#include "../src/gemma_tool_format.hpp"
#include "../src/json_mini.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const std::string& what, const std::string& detail = "") {
    ++(ok ? g_pass : g_fail);
    if (!ok) std::fprintf(stderr, "FAIL: %s\n  %s\n", what.c_str(), detail.c_str());
}

static std::string byte_token(int b) {
    int cp = b;
    if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))) {
        int n = 0;
        for (int x = 0; x < b; ++x)
            if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255))) ++n;
        cp = 256 + n;
    }
    std::string out;
    json_append_utf8(out, (uint32_t)cp);
    return out;
}

static Tokenizer make_tokenizer() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-enum-prefill-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::string vocab;
    for (int b = 0; b < 256; ++b) vocab += (b ? "," : "") + json_escape(byte_token(b)) + ":" + std::to_string(b + 2);
    std::ofstream(dir / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{)" << vocab << R"(},"merges":[]},
      "added_tokens":[
        {"id":300,"content":"<|im_start|>","special":true},{"id":301,"content":"<|im_end|>","special":true},
        {"id":302,"content":"<think>","special":true},{"id":303,"content":"</think>","special":true},
        {"id":304,"content":"<tool_call>","special":true},{"id":305,"content":"</tool_call>","special":true}]})";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, "fixture byte-level tokenizer loads");
    return tok;
}

static std::string tool(const std::string& name, const std::string& parameters) {
    return R"({"type":"function","function":{"name":")" + name + R"(","parameters":)" + parameters + "}}";
}
static std::string one_arg(const std::string& arg, const std::string& tail = R"(,"required":["dir"],"additionalProperties":false)") {
    return tool("move", R"({"type":"object","properties":{"dir":)" + arg + "}" + tail + "}");
}
static const std::string kEnum = R"({"type":"string","enum":["up","down"]})";

static ChatTemplateOptions named(const std::vector<std::string>& tools) {
    ChatTemplateOptions o;
    o.enable_thinking = false;
    o.effort = ThinkEffort::Off;
    o.tools_json = tools;
    o.tool_choice_mode = "function";
    o.tool_choice_name = "move";
    return o;
}

static void test_schemas() {
    const auto key = [](const std::string& t) { return xe2::forced_enum_key(named({t})); };
    check(key(one_arg(kEnum)) == "dir", "one required string enum");
    check(xe2::forced_enum_key(named({tool("other", "{}"), one_arg(kEnum)})) == "dir", "the named tool is found among several");
    check(key(one_arg(R"({"type":"string"})")).empty(), "free string");
    check(key(one_arg(R"({"type":"string","enum":[]})")).empty(), "empty enum");
    check(key(one_arg(R"({"type":"string","enum":["up",1]})")).empty(), "mixed enum");
    check(key(one_arg(R"({"type":"integer","enum":[1,2]})")).empty(), "number enum");
    check(key(one_arg(R"({"type":["string","null"],"enum":["up",null]})")).empty(), "nullable enum");
    check(key(one_arg(kEnum, R"(,"required":[],"additionalProperties":false)")).empty(), "optional argument");
    check(key(one_arg(kEnum, R"(,"required":["dir"])")).empty(), "additional properties allowed");
    check(key(tool("move", R"({"type":"object","properties":{"dir":)" + kEnum +
                           R"(,"n":{"type":"integer"}},"required":["dir"],"additionalProperties":false})")).empty(), "second argument");
    check(key(tool("move", "{}")).empty() && key(R"({"type":"function","function":{"name":"move"}})").empty(), "no parameters");
    ChatTemplateOptions o = named({one_arg(kEnum)});
    for (const char* mode : {"", "auto", "required"}) {
        o.tool_choice_mode = mode;
        check(xe2::forced_enum_key(o).empty(), std::string("tool_choice ") + mode);
    }
}

static void test_family(const Tokenizer& tok, const std::string& family, ToolFormat format, const std::string& opened, const std::string& rest) {
    const ChatTemplateOptions opt = named({one_arg(kEnum)});
    const std::string prompt = tok.apply_chat_template(family, {{"user", "Go up."}}, opt);
    const std::string prefill = tok.chat_tool_choice_prefill(family, opt);
    check(prefill == opened, family + ": prefill", prefill);
    check(prompt.ends_with(prefill), family + ": the prompt ends with the text the parser is primed with", prompt);

    std::unordered_map<std::string, ToolParamSchema> schemas;
    schemas["move"].param_types = {{"dir", "string"}};
    for (const size_t chunk : {(size_t)1, (size_t)4096}) {
        ToolCallStreamParser parser(schemas, format);
        std::vector<ParsedToolCall> calls;
        const auto take = [&](ToolParseOut out) { for (auto& c : out.calls) calls.push_back(std::move(c)); };
        take(parser.push(prefill));
        for (size_t i = 0; i < rest.size(); i += chunk) take(parser.push(rest.substr(i, chunk)));
        take(parser.finish());
        check(calls.size() == 1 && calls[0].name == "move" && JsonParser::parse(calls[0].arguments_json).at("dir").str == "up",
              family + ": prefill + value parse to the call", calls.empty() ? "no call" : calls[0].arguments_json);
    }
    // Any other schema keeps the shorter opening, which is a prefix of this one.
    const std::string open = tok.chat_tool_choice_prefill(family, named({one_arg(R"({"type":"string"})")}));
    check(prefill.starts_with(open) && open.size() < prefill.size(), family + ": free arguments are generated whole", open);
}

int main() {
    test_schemas();
    const Tokenizer tok = make_tokenizer();
    for (const char* family : {"qwen3_5", "qwen3_next"}) {
        test_family(tok, family, ToolFormat::Qwen, "<tool_call>\n{\"name\": \"move\", \"arguments\": {\"dir\": \"", "up\"}}\n</tool_call>");
    }
    test_family(tok, "gemma4", ToolFormat::Gemma, "<|tool_call>call:move{dir:<|\"|>", "up<|\"|>}<tool_call|>");
    std::printf("test_tool_enum_prefill_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
