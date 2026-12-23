// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "json_mini.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

using namespace xe2;
namespace fs = std::filesystem;

int main() {
    const auto dir = fs::temp_directory_path() / ("xe-live-structured-" + std::to_string(getpid()));
    fs::create_directories(dir / "repo/src");
    std::ofstream(dir / "repo/src/a.cpp") << "before xyz after\n";
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{"{":0,"}":1,"\"Path\":":2,"\"Target\":":3,"\"":4,",":5,"\"s":20,"\",":21,"\"x":22,"\"}":23,
        "/":6,"s":7,"r":8,"c":9,"a":10,"i":11,"n":12,".":13,"p":14,"x":15,"y":16,"z":17," ":18},"merges":[]},
      "added_tokens":[{"id":19,"content":"<eos>","special":true}]
    })";
    Tokenizer tok;
    assert(tok.load(dir.string()));
    const auto vocab = build_structured_vocabulary(tok);
    auto runtime = create_live_repo_runtime(tok, (dir / "repo").string());

    const auto spec = parse_response_format(JsonParser::parse(R"({
      "response_format":{"type":"json_schema","json_schema":{"name":"edit","strict":true,"schema":{
        "type":"object",
        "properties":{
          "Path":{"type":"string","x-xe-live-path":true},
          "Target":{"type":"string","x-xe-live-substring":true,"x-xe-require-unique-close":true}
        },
        "required":["Path","Target"],"additionalProperties":false
      }}}
    })"));

    StructuredOutput out(spec, tok, vocab, false, "</think>", -1, runtime);
    const auto allows = [](StructuredOutput& so, int token) {
        const auto mv = so.prepare_gpu_bitmask({19}, -1, (int)20);
        if (mv.kind == GrammarGpuMaskView::Kind::Passthrough) return true;
        if (mv.kind == GrammarGpuMaskView::Kind::ForcedSingle) return mv.forced_token_id == token;
        return mv.bitmask_words && (mv.bitmask_words[token >> 5] & (1u << (token & 31)));
    };
    const auto expect = [&](int token) {
        assert(allows(out, token));
        out.accept(token);
    };
    expect(0);  // {
    expect(2);  // "Path":
    expect(4);  // opening quote activates the repository path automaton
    for (int token : {7, 8, 9, 6, 10, 13, 9, 14, 14}) expect(token); // src/a.cpp
    assert(allows(out, 4) && !allows(out, 15));
    expect(4);  // close Path, prefetch src/a.cpp
    expect(5);  // ,
    expect(3);  // "Target":
    expect(4);  // opening quote activates the live substring automaton
    assert(allows(out, 15) && !allows(out, 7));
    const auto checkpoint = out.save_state();
    expect(15); // x
    expect(16); // y
    expect(17); // z
    assert(allows(out, 4) && !allows(out, 7));
    expect(4);  // close Target exactly at the unique occurrence
    expect(1);  // }
    assert(out.complete());

    // Checkpoints clone the dynamic cursor, so rollback cannot replay or corrupt it.
    out.restore_state(checkpoint);
    expect(15);
    expect(16);
    expect(17);
    expect(4);
    expect(1);
    assert(out.complete());

    // Boundary-split tokenizer fragments are exact too: an opening quote plus the first
    // constrained byte, a close quote plus a comma, and a close quote plus the final brace.
    StructuredOutput split(spec, tok, vocab, false, "</think>", -1, runtime);
    const auto split_allows = [&](int token) {
        const auto mv = split.prepare_gpu_bitmask({19}, -1, (int)24);
        if (mv.kind == GrammarGpuMaskView::Kind::Passthrough) return true;
        if (mv.kind == GrammarGpuMaskView::Kind::ForcedSingle) return mv.forced_token_id == token;
        return mv.bitmask_words && (mv.bitmask_words[token >> 5] & (1u << (token & 31)));
    };
    const auto split_expect = [&](int token) {
        assert(split_allows(token));
        split.accept(token);
    };
    split_expect(0);
    split_expect(2);
    assert(split_allows(20) && !split_allows(22)); // "s enters Path; "x is not a path prefix
    split_expect(20);
    for (int token : {8, 9, 6, 10, 13, 9, 14, 14}) split_expect(token);
    split_expect(21); // close Path and emit the property comma atomically
    split_expect(3);
    assert(split_allows(22));
    split_expect(22); // opening quote plus x enters Target atomically
    split_expect(16);
    split_expect(17);
    split_expect(23); // close Target and the root object atomically
    assert(split.complete());

    // The same annotated schema is fail-closed when the server was started without a root.
    bool disabled_rejected = false;
    try {
        StructuredOutput disabled(spec, tok, vocab, false);
        (void)disabled;
    } catch (const std::invalid_argument&) {
        disabled_rejected = true;
    }
    assert(disabled_rejected);

    // A wrong target byte is not merely dispreferred: it is absent from the exact bitmask.
    StructuredOutput wrong(spec, tok, vocab, false, "</think>", -1, runtime);
    for (int token : {0, 2, 4, 7, 8, 9, 6, 10, 13, 9, 14, 14, 4, 5, 3, 4}) wrong.accept(token);
    assert(!allows(wrong, 7));
    bool wrong_throws = false;
    try {
        wrong.accept(7);
    } catch (const std::runtime_error&) {
        wrong_throws = true;
    }
    assert(wrong_throws);

    // A root live-path string closes exactly once and then EOS remains available;
    // completion must not look like a fresh root value to the boundary filter.
    const auto root_spec = parse_response_format(JsonParser::parse(R"({
      "response_format":{"type":"json_schema","json_schema":{"name":"path","strict":true,"schema":{
        "type":"string","x-xe-live-path":true
      }}}
    })"));
    StructuredOutput root_out(root_spec, tok, vocab, false, "</think>", -1, runtime);
    for (int token : {4, 7, 8, 9, 6, 10, 13, 9, 14, 14, 4}) root_out.accept(token);
    assert(root_out.complete());
    assert(allows(root_out, 19));

    // Unsupported nested placement and a missing required sibling path are rejected
    // explicitly instead of silently becoming unconstrained strings.
    const auto nested_bad = parse_response_format(JsonParser::parse(R"({
      "response_format":{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":{
        "type":"object","properties":{"outer":{"type":"object","properties":{
          "Target":{"type":"string","x-xe-live-substring":true}},"required":["Target"]}},
        "required":["outer"],"additionalProperties":false
      }}}
    })"));
    bool nested_rejected = false;
    try {
        StructuredOutput bad(nested_bad, tok, vocab, false, "</think>", -1, runtime);
        (void)bad;
    } catch (const std::invalid_argument&) {
        nested_rejected = true;
    }
    assert(nested_rejected);

    fs::remove_all(dir);
    std::puts("test_live_repo_structured: PASS");
    return 0;
}
