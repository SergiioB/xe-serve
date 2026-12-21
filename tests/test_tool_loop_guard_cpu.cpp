// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for xe2::ToolLoopGuard.

#include "tool_loop_guard.hpp"
#include "proto_common.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

ChatToolCall chat_call(std::string id, std::string name, std::string arguments) {
    ChatToolCall call;
    call.id = std::move(id);
    call.name = std::move(name);
    call.arguments_json = std::move(arguments);
    return call;
}

ChatMessage tool_message(std::string id, std::string content) {
    ChatMessage message;
    message.role = "tool";
    message.tool_call_id = std::move(id);
    message.content = std::move(content);
    return message;
}

void append_turn(std::vector<ChatMessage>& history, const std::vector<ChatToolCall>& calls,
                 const std::vector<std::string>& results = {}) {
    ChatMessage assistant;
    assistant.role = "assistant";
    assistant.tool_calls = calls;
    history.push_back(assistant);
    for (size_t i = 0; i < results.size(); ++i) {
        const std::string id = i < calls.size() ? calls[i].id : std::string();
        history.push_back(tool_message(id, results[i]));
    }
}

template <class ResultFor>
void append_repeated_turns(std::vector<ChatMessage>& history, int turns, const std::string& arguments,
                           ResultFor&& result_for, bool include_results = true,
                           const std::string& name = "lookup") {
    for (int i = 0; i < turns; ++i) {
        const std::string id = "call_" + std::to_string(history.size()) + "_" + std::to_string(i);
        append_turn(history, {chat_call(id, name, arguments)});
        if (include_results) history.push_back(tool_message(id, result_for(i)));
    }
}

template <class ResultFor>
std::vector<ChatMessage> repeated_history(int turns, const std::string& arguments, ResultFor&& result_for,
                                          bool include_results = true) {
    std::vector<ChatMessage> history;
    ChatMessage user;
    user.role = "user";
    user.content = "start";
    history.push_back(user);
    append_repeated_turns(history, turns, arguments, std::forward<ResultFor>(result_for), include_results);
    return history;
}

std::span<const ChatMessage> as_span(const std::vector<ChatMessage>& history) {
    return {history.data(), history.size()};
}

bool constructor_throws(int threshold, xe2::ToolLoopGuard::Action action = xe2::ToolLoopGuard::Action::Finish) {
    try {
        xe2::ToolLoopGuard guard(threshold, action);
        (void)guard;
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

void test_thresholds_and_streaming() {
    using xe2::ToolLoopGuard;
    check(!ToolLoopGuard::valid_threshold(-1) && !ToolLoopGuard::valid_threshold(1) &&
              !ToolLoopGuard::valid_threshold(2) && !ToolLoopGuard::valid_threshold(17),
          "invalid threshold values rejected by valid_threshold");
    check(ToolLoopGuard::valid_threshold(0) && ToolLoopGuard::valid_threshold(3) &&
              ToolLoopGuard::valid_threshold(16),
          "0, 3, and 16 are valid thresholds");
    for (const int threshold : {-1, 1, 2, 17}) {
        check(constructor_throws(threshold), "invalid constructor threshold throws");
    }
    check(!constructor_throws(0) && !constructor_throws(3) && !constructor_throws(16),
          "valid constructor thresholds do not throw");
    check(constructor_throws(0, static_cast<ToolLoopGuard::Action>(99)),
          "invalid action throws even when the guard is disabled");

    ToolLoopGuard disabled;
    check(!disabled.enabled(), "threshold zero is disabled");
    for (int i = 0; i < 8; ++i) {
        check(!disabled.observe("lookup", R"({"a":1})"), "disabled guard never trips");
    }

    const std::string arguments = R"({"a":1,"b":{"x":2,"y":3}})";
    for (const int threshold : {3, 16}) {
        ToolLoopGuard exact(threshold);
        for (int i = 1; i < threshold; ++i) {
            check(!exact.observe("lookup", arguments), "never trips below the configured threshold");
        }
        const auto triggered = exact.observe("lookup", arguments);
        check(triggered && triggered->reason == ToolLoopGuard::Reason::SameTurn &&
                  triggered->repeats == static_cast<size_t>(threshold) &&
                  triggered->calls_per_turn == static_cast<size_t>(threshold),
              "same-turn run trips exactly at threshold");
    }

    ToolLoopGuard finish(3);
    (void)finish.observe("lookup", R"({"secret":"SENTINEL-ARG"})");
    (void)finish.observe("lookup", R"({"secret":"SENTINEL-ARG"})");
    const auto finished = finish.observe("lookup", R"({"secret":"SENTINEL-ARG"})");
    check(finished && finished->finish_reason == "tool_loop" && finished->http_status == 0 &&
              finished->diagnostic.empty(),
          "finish action yields tool_loop finish without an HTTP diagnostic");

    ToolLoopGuard refuse(3, ToolLoopGuard::Action::Refuse);
    (void)refuse.observe("lookup", R"({"secret":"SENTINEL-ARG"})");
    (void)refuse.observe("lookup", R"({"secret":"SENTINEL-ARG"})");
    const auto refused = refuse.observe("lookup", R"({"secret":"SENTINEL-ARG"})");
    check(refused && refused->finish_reason.empty() && refused->http_status == 400 &&
              refused->diagnostic == "tool_loop: repeated tool calls" &&
              refused->diagnostic.find("SENTINEL-ARG") == std::string_view::npos,
          "refusal action yields fixed sanitized 400 diagnostic");
}

void test_streaming_state_and_barriers() {
    using xe2::ToolLoopGuard;
    const std::string arguments = R"({"a":1,"b":{"x":2,"y":3}})";
    const std::string reordered = R"( { "b" : { "y" : 3, "x" : 2 }, "a" : 1 } )";

    ToolLoopGuard canonical(3);
    check(!canonical.observe("lookup", arguments), "first canonical streaming call");
    check(!canonical.observe("lookup", reordered), "reordered keys canonicalize to the same streaming call");
    const auto canonical_trigger = canonical.observe("lookup", arguments);
    check(canonical_trigger && canonical_trigger->reason == ToolLoopGuard::Reason::SameTurn,
          "key order does not break a streaming repeat");

    ToolLoopGuard unicode_canonical(3);
    const std::string escaped_pair = R"({"a":"\uD834\uDD1E","v":1e-2})";
    const std::string raw_utf8 = "{\"v\":0.01,\"a\":\"\xf0\x9d\x84\x9e\"}";
    check(!unicode_canonical.observe("lookup", escaped_pair), "valid escaped surrogate pair first");
    check(!unicode_canonical.observe("lookup", raw_utf8),
          "raw four-byte UTF-8 canonicalizes with the escaped pair");
    const auto unicode_trigger = unicode_canonical.observe("lookup", escaped_pair);
    check(unicode_trigger && unicode_trigger->reason == ToolLoopGuard::Reason::SameTurn,
          "valid surrogate pairs, raw UTF-8, key order, and representable decimals canonicalize together");

    ToolLoopGuard intervening(3);
    check(!intervening.observe("lookup", arguments), "intervening sequence first");
    check(!intervening.observe("lookup", arguments), "intervening sequence second");
    check(!intervening.observe("other", arguments), "an intervening different tool resets the streaming run");
    check(!intervening.observe("lookup", arguments), "first call after intervening reset");
    check(!intervening.observe("lookup", arguments), "second call after intervening reset does not trip");
    check(intervening.observe("lookup", arguments).has_value(), "third call after intervening reset trips");

    ToolLoopGuard explicit_reset(3);
    check(!explicit_reset.observe("lookup", arguments), "explicit reset first");
    check(!explicit_reset.observe("lookup", arguments), "explicit reset second");
    explicit_reset.reset_turn();
    check(!explicit_reset.observe("lookup", arguments), "first after explicit reset");
    check(!explicit_reset.observe("lookup", arguments), "second after explicit reset does not trip");
    check(explicit_reset.observe("lookup", arguments).has_value(), "third after explicit reset trips");

    std::string raw_control = "{\"a\":\"x";
    raw_control.push_back('\x01');
    raw_control += "y\"}";
    const std::vector<std::string> bad_arguments = {
        "",
        "{",
        R"({"a":1} trailing)",
        R"({"a":1,"a":2})",
        R"([1])",
        R"(null)",
        R"({"a":1e999})",
        R"({"a":-1e999})",
        R"({"a":1e-999})",
        R"({"a":"\uD834"})",
        R"({"a":"\uDD1E"})",
        R"({"a":"\uD834\u0041"})",
        std::string("{\"a\":\"\xc0\x80\"}"),
        R"({"id":9223372036854775808})",
        R"({"id":-9223372036854775809})",
        R"({"a":01})",
        "{\"a\":\"x\\qy\"}",
        "{\"a\":\"x\\u12\"}",
        raw_control,
    };
    for (const auto& bad : bad_arguments) {
        ToolLoopGuard malformed_run(3);
        bool malformed_tripped = false;
        for (int i = 0; i < 4; ++i) {
            malformed_tripped = malformed_tripped || malformed_run.observe("lookup", bad).has_value();
        }
        check(!malformed_tripped, "repeating malformed arguments never forms a valid run");

        ToolLoopGuard guard(3);
        check(!guard.observe("lookup", arguments), "barrier setup first valid call");
        check(!guard.observe("lookup", arguments), "barrier setup second valid call");
        check(!guard.observe("lookup", bad), "malformed arguments are a barrier, not a call");
        check(!guard.observe("lookup", arguments), "first valid call after malformed barrier");
        check(!guard.observe("lookup", arguments), "malformed barrier reset the consecutive run");
        check(guard.observe("lookup", arguments).has_value(), "a fresh post-barrier run can still trip");
    }

    ToolLoopGuard int64_boundary(3);
    check(!int64_boundary.observe("lookup", R"({"id":9223372036854775807})"), "max int64 first");
    check(!int64_boundary.observe("lookup", R"({"id":9223372036854775807})"), "max int64 second");
    check(int64_boundary.observe("lookup", R"({"id":9223372036854775807})").has_value(),
          "in-range int64 numeric ids remain valid arguments");

    for (const std::string& bad_name : {std::string(), std::string("bad name"), std::string("bad\tname")}) {
        ToolLoopGuard guard(3);
        bool any = false;
        for (int i = 0; i < 5; ++i) any = any || guard.observe(bad_name, arguments).has_value();
        check(!any, "bad tool names never form a streaming run");
    }
}

void test_history_classification() {
    using xe2::ToolLoopGuard;
    const std::string arguments = R"({"query":"SENTINEL-QUERY","nested":{"b":2,"a":1}})";

    const auto error_for = [](int i) {
        switch (i % 9) {
            case 0: return std::string("Error: backend failure ") + std::to_string(i);
            case 1: return std::string("failed to read row ") + std::to_string(i);
            case 2: return std::string("failure in worker ") + std::to_string(i);
            case 3: return std::string("exception while handling ") + std::to_string(i);
            case 4: return std::string("traceback frame ") + std::to_string(i);
            case 5: return std::string("timeout after retry ") + std::to_string(i);
            case 6: return std::string(R"({"error":"backend failure )") + std::to_string(i) + "\"}";
            case 7: return std::string(R"({"is_error":true,"detail":)") + std::to_string(i) + "}";
            default: return std::string(R"({"ok":false,"detail":)") + std::to_string(i) + "}";
        }
    };
    const auto failures = repeated_history(59, arguments, error_for);
    ToolLoopGuard failure_guard(3);
    const auto failure = failure_guard.check_history(as_span(failures));
    check(failure && failure->reason == ToolLoopGuard::Reason::ErrorResults && failure->repeats == 3 &&
              failure->calls_per_turn == 1,
          "59 differing error-like failures classify as ErrorResults at the bounded threshold");

    const auto identical_success =
        repeated_history(3, arguments, [](int) { return std::string(R"({"value":42})"); });
    const auto identical = failure_guard.check_history(as_span(identical_success));
    check(identical && identical->reason == ToolLoopGuard::Reason::IdenticalResults,
          "identical successful results classify as IdenticalResults");

    const auto identical_errors =
        repeated_history(3, arguments, [](int) { return std::string("Error: same failure"); });
    const auto both = failure_guard.check_history(as_span(identical_errors));
    check(both && both->reason == ToolLoopGuard::Reason::ErrorResults,
          "ErrorResults is preferred when identical results are also errors");

    const auto json_errors = repeated_history(3, arguments, [](int i) {
        if (i == 0) return std::string(R"({"error":"backend failure"})");
        if (i == 1) return std::string(R"({"is_error":true,"detail":"different"})");
        return std::string(R"({"ok":false,"detail":"different again"})");
    });
    const auto json_error_trigger = failure_guard.check_history(as_span(json_errors));
    check(json_error_trigger && json_error_trigger->reason == ToolLoopGuard::Reason::ErrorResults,
          "JSON error, is_error=true, and ok=false results are error-like even when text differs");

    const auto changing_success =
        repeated_history(3, arguments, [](int i) { return std::string("result ") + std::to_string(i); });
    const auto changing = failure_guard.check_history(as_span(changing_success));
    check(changing && changing->reason == ToolLoopGuard::Reason::RepeatedCalls,
          "changing successful outputs fall back to unconditional RepeatedCalls");

    const auto no_results = repeated_history(3, arguments, [](int) { return std::string(); }, false);
    const auto missing = failure_guard.check_history(as_span(no_results));
    check(missing && missing->reason == ToolLoopGuard::Reason::RepeatedCalls,
          "missing tool results still permit only unconditional RepeatedCalls");

    const auto two_turns = repeated_history(2, arguments, [](int) { return std::string("same success"); });
    check(!failure_guard.check_history(as_span(two_turns)),
          "two repeated history turns never trip threshold three");
}

void test_parallel_multiset_and_breaks() {
    using xe2::ToolLoopGuard;
    ToolLoopGuard guard(3);
    const std::string a1 = R"({"x":"s","outer":{"z":1,"a":[true,{"b":2,"a":1}]}})";
    const std::string a2 = R"({"outer":{"a":[true,{"a":1,"b":2}],"z":1},"x":"s"})";
    const std::string b = R"({"mode":"fast"})";

    std::vector<ChatMessage> parallel;
    for (int turn = 0; turn < 3; ++turn) {
        std::vector<ChatToolCall> calls;
        auto first = chat_call("a_" + std::to_string(turn), "alpha", turn % 2 ? a2 : a1);
        auto second = chat_call("b_" + std::to_string(turn), "beta", b);
        if (turn % 2) {
            calls.push_back(std::move(second));
            calls.push_back(std::move(first));
        } else {
            calls.push_back(std::move(first));
            calls.push_back(std::move(second));
        }
        append_turn(parallel, calls, {"left result", "right result"});
    }
    const auto parallel_trigger = guard.check_history(as_span(parallel));
    check(parallel_trigger && parallel_trigger->reason == ToolLoopGuard::Reason::IdenticalResults &&
              parallel_trigger->calls_per_turn == 2,
          "parallel permutations, changing ids, and reordered nested JSON keys still match as a multiset");

    const std::string base_args = R"({"a":[1,2],"k":"x"})";
    const auto base_call = [&](std::string id) { return chat_call(std::move(id), "lookup", base_args); };
    auto no_trigger_with_oldest = [&](const std::vector<ChatToolCall>& oldest) {
        std::vector<ChatMessage> history;
        append_turn(history, oldest);
        append_turn(history, {base_call("newer_1")});
        append_turn(history, {base_call("newer_2")});
        return !guard.check_history(as_span(history));
    };

    check(no_trigger_with_oldest({chat_call("old", "lookup", R"({"a":[2,1],"k":"x"})")}),
          "reordered array elements break the repeated multiset");
    check(no_trigger_with_oldest({chat_call("old", "lookup", R"({"a":[1,2],"k":"x","extra":1})")}),
          "an added key breaks the repeated multiset");
    check(no_trigger_with_oldest({chat_call("old", "lookup", R"({"a":[1,2],"k":"y"})")}),
          "a changed string breaks the repeated multiset");
    check(no_trigger_with_oldest({chat_call("old", "Lookup", base_args)}),
          "tool names compare case-sensitively");
    check(no_trigger_with_oldest({base_call("old_1"), base_call("old_2")}),
          "changing call multiplicity breaks the repeated multiset");

    std::vector<ChatMessage> same;
    append_turn(same, {base_call("same_0")});
    append_turn(same, {base_call("same_1")});
    append_turn(same, {base_call("same_2")});
    check(guard.check_history(as_span(same)).has_value(), "the exact same multiset still trips as a control");
}

void test_history_resets_and_malformed() {
    using xe2::ToolLoopGuard;
    ToolLoopGuard guard(3);
    const std::string arguments = R"({"a":1})";
    const auto constant_result = [](int) { return std::string("same success"); };

    for (int kind = 0; kind < 3; ++kind) {
        std::vector<ChatMessage> history;
        append_repeated_turns(history, 3, arguments, constant_result, false);
        ChatMessage interruption;
        if (kind == 0) {
            interruption.role = "user";
            interruption.content = "interruption";
        } else if (kind == 1) {
            interruption.role = "system";
            interruption.content = "interruption";
        } else {
            interruption.role = "assistant";
            interruption.content = "plain assistant answer";
        }
        history.push_back(interruption);
        append_repeated_turns(history, 2, arguments, constant_result, false);
        check(!guard.check_history(as_span(history)),
              "user/system/plain assistant boundaries reset history scanning");
    }

    const auto empty_arguments = repeated_history(3, "", constant_result, false);
    check(!guard.check_history(as_span(empty_arguments)), "empty malformed arguments are never coerced to {}");

    std::vector<ChatMessage> invalid_oldest;
    append_turn(invalid_oldest, {chat_call("bad", "lookup", "{")});
    append_turn(invalid_oldest, {chat_call("good_1", "lookup", arguments)});
    append_turn(invalid_oldest, {chat_call("good_2", "lookup", arguments)});
    check(!guard.check_history(as_span(invalid_oldest)),
          "an invalid older call breaks a two-turn trailing streak");
}

void test_check_turn_proto_and_independence() {
    using xe2::ToolLoopGuard;
    const std::string first_order = R"({"a":1,"b":{"x":2,"y":3}})";
    const std::string second_order = R"({"b":{"y":3,"x":2},"a":1})";

    std::vector<ChatToolCall> same_turn;
    for (int i = 0; i < 3; ++i) {
        same_turn.push_back(
            chat_call("stream_id_" + std::to_string(i), "streamed", i % 2 ? second_order : first_order));
    }
    ToolLoopGuard streamed_turn(3);
    const auto streamed_trigger = streamed_turn.check_turn(same_turn);
    check(streamed_trigger && streamed_trigger->reason == ToolLoopGuard::Reason::SameTurn &&
              streamed_trigger->repeats == 3,
          "same-turn duplicates trip at threshold despite changing ids and key order");

    std::vector<xe2::proto::ToolCallOut> two_calls;
    for (int i = 0; i < 2; ++i) {
        xe2::proto::ToolCallOut call;
        call.id = "proto_" + std::to_string(i);
        call.name = "outside";
        call.arguments_json = i % 2 ? second_order : first_order;
        two_calls.push_back(call);
    }

    ToolLoopGuard guard(3);
    check(!guard.check_turn(two_calls), "two post-turn proto calls are below threshold");
    check(!guard.check_turn(two_calls), "post-turn checks do not accumulate across independent invocations");

    std::vector<xe2::proto::ToolCallOut> three_calls = two_calls;
    xe2::proto::ToolCallOut third;
    third.id = "proto_changed_id";
    third.name = "outside";
    third.arguments_json = second_order;
    three_calls.push_back(third);
    const auto post_turn = guard.check_turn(three_calls);
    check(post_turn && post_turn->reason == ToolLoopGuard::Reason::SameTurn && post_turn->repeats == 3,
          "proto post-turn calls trip at threshold despite changed ids and key order");

    check(!guard.observe("outside", first_order), "first streaming call after independent check_turn");
    check(!guard.observe("outside", second_order), "check_turn does not mutate the streaming guard state");
    check(guard.observe("outside", first_order).has_value(), "the independent streaming run still trips normally");
}

void test_oscillation_detection() {
    using xe2::ToolLoopGuard;
    const std::string a = R"({"path":"src/main.cpp"})";
    const std::string b = R"({"path":"src/http_server.cpp"})";
    const std::string c = R"({"path":"src/tokenizer.cpp"})";

    // Same-turn A->B->A->B->A->B oscillation trips at 2 * threshold_ calls.
    {
        ToolLoopGuard guard(3);
        check(!guard.observe("read_file", a), "osc stream 1 (A)");
        check(!guard.observe("edit_file", b), "osc stream 2 (B)");
        check(!guard.observe("read_file", a), "osc stream 3 (A)");
        check(!guard.observe("edit_file", b), "osc stream 4 (B)");
        check(!guard.observe("read_file", a), "osc stream 5 (A)");
        const auto trig = guard.observe("edit_file", b);
        check(trig && trig->reason == ToolLoopGuard::Reason::Oscillation &&
                  trig->repeats == 3 && trig->calls_per_turn == 6 &&
                  trig->finish_reason == "tool_loop",
              "same-turn A->B->A->B->A->B trips with Oscillation at 6 calls");
    }

    // A non-alternating third tool resets the oscillation window.
    {
        ToolLoopGuard guard(3);
        (void)guard.observe("read_file", a);
        (void)guard.observe("edit_file", b);
        (void)guard.observe("read_file", a);
        (void)guard.observe("edit_file", b);
        check(!guard.observe("search", c), "third tool breaks A->B oscillation");
        check(!guard.observe("read_file", a), "post-break call does not trip");
    }

    // Cross-turn history A->B->A->B->A->B trips with Oscillation.
    {
        ToolLoopGuard guard(3);
        std::vector<ChatMessage> history;
        for (int i = 0; i < 3; ++i) {
            append_turn(history, {chat_call("ra_" + std::to_string(i), "read_file", a)}, {"content A"});
            append_turn(history, {chat_call("eb_" + std::to_string(i), "edit_file", b)}, {"ok B"});
        }
        const auto trig = guard.check_history(as_span(history));
        check(trig && trig->reason == ToolLoopGuard::Reason::Oscillation &&
                  trig->repeats == 3 && trig->calls_per_turn == 1,
              "history A->B->A->B->A->B trips with Oscillation");

        // Removing one turn keeps it below threshold.
        history.pop_back();
        history.pop_back();
        check(!guard.check_history(as_span(history)), "5 alternating turns do not trip threshold 3");
    }

    // Malformed call resets streaming oscillation state cleanly.
    {
        ToolLoopGuard guard(3);
        (void)guard.observe("read_file", a);
        (void)guard.observe("edit_file", b);
        (void)guard.observe("read_file", a);
        (void)guard.observe("edit_file", b);
        check(!guard.observe("read_file", "{"), "malformed call resets oscillation state");
        check(!guard.observe("read_file", a), "after malformed barrier A");
        check(!guard.observe("edit_file", b), "after malformed barrier B does not trip");
    }
}

} // namespace

int main() {
    test_thresholds_and_streaming();
    test_streaming_state_and_barriers();
    test_history_classification();
    test_parallel_multiset_and_breaks();
    test_history_resets_and_malformed();
    test_check_turn_proto_and_independence();
    test_oscillation_detection();
    std::printf("tool_loop_guard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
