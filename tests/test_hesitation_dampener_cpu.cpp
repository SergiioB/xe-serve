// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for xe2::HesitationDampener, parse_hesitation_config,
// resolve_hesitation_bias_ids, SpiralMonitor integration, and ThinkingBudget sentinel flow.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_hesitation_dampener_cpu.cpp -o /tmp/test_hesitation_dampener_cpu && /tmp/test_hesitation_dampener_cpu

#include "hesitation_dampener.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <vector>

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "[FAIL] %s\n", msg); }
}

struct FakeTokenizer {
    std::map<std::string, std::vector<int32_t>> table;
    std::vector<int32_t> encode(const std::string& s, bool) const {
        auto it = table.find(s);
        if (it != table.end()) return it->second;
        return {};
    }
};

static ::JsonVal parse_json_ok(const char* s) {
    ::JsonVal v;
    const bool ok = JsonParser::try_parse_strict(s, v);
    check(ok, "JsonParser::try_parse_strict helper succeeded");
    return v;
}

static xe2::ThinkingBudget make_tb(xe2::ThinkingBudget::Phase initial_phase,
                                   int budget = xe2::kHesitationSentinelBudget) {
    return xe2::ThinkingBudget(budget,
                               initial_phase == xe2::ThinkingBudget::Phase::InThink,
                               151667, 151668, -1, {198, 200, 201});
}

int main() {
    using namespace xe2;

    // 1. Default-OFF zero-overhead bypass contract.
    {
        HesitationConfig cfg;
        check(!cfg.enabled(), "default config is disabled");
        check(!cfg.needs_think_tracking(), "default config needs no think tracking");
        check(!cfg.needs_close_trigger(), "default config needs no close trigger");
        check(!cfg.has_soft_bias(), "default config has no soft bias");
        std::string err;
        check(cfg.validate(err), "default config validates");

        HesitationDampener hd(cfg);
        check(!hd.enabled(), "default dampener is disabled");
        check(!hd.dampening_active(true), "disabled dampener never active in think");
        check(!hd.observe_token(1, "Hmm Hmm Hmm ", true), "disabled dampener never trips");
        check(hd.count() == 0, "disabled dampener count stays 0");
        check(hd.bias_steps() == 0, "disabled dampener bias_steps stays 0");
    }

    // 2. Dynamic single-token bias ID resolution: Qwen4 (1-tok) vs Muse (2-tok "H"+"mm").
    {
        FakeTokenizer qwen_tok;
        qwen_tok.table["Hmm"] = {8023};
        qwen_tok.table[" Hmm"] = {87148};
        qwen_tok.table["hmm"] = {11223};
        qwen_tok.table[" hmm"] = {99123};
        qwen_tok.table["Actually"] = {12345};
        qwen_tok.table[" Actually"] = {54321};
        const auto qids = resolve_hesitation_bias_ids(qwen_tok, hesitation_preset_words("default"));
        check(qids.size() == 6, "Qwen4 resolves all 6 single-token encodings");
        check(qids.front() == 8023 && qids.back() == 99123, "resolved IDs are sorted");

        // Muse tokenizer: "Hmm" splits into 2 tokens [52, 5520] — MUST NOT bias prefix 52 ("H")!
        FakeTokenizer muse_tok;
        muse_tok.table["Hmm"] = {52, 5520};
        muse_tok.table[" Hmm"] = {465, 5520};
        muse_tok.table["hmm"] = {327, 5520};
        muse_tok.table[" hmm"] = {327, 5520};
        muse_tok.table["Actually"] = {8888};
        muse_tok.table[" Actually"] = {9999};
        muse_tok.table["Wait"] = {7777};
        muse_tok.table[" Wait"] = {7778};
        const auto mids = resolve_hesitation_bias_ids(muse_tok, hesitation_preset_words("extended"));
        check(mids.size() == 4, "Muse only resolves single-token words, skipping 2-token Hmm");
        for (int32_t id : mids) {
            check(id != 52 && id != 465 && id != 327 && id != 5520, "Muse never biases subword prefix/suffix");
        }
        // Duplicate IDs deduplicate cleanly.
        FakeTokenizer dup_tok;
        dup_tok.table["Hmm"] = {42};
        dup_tok.table[" Hmm"] = {42};
        const auto dids = resolve_hesitation_bias_ids(dup_tok, {"Hmm"});
        check(dids.size() == 1 && dids[0] == 42, "duplicate bias IDs deduplicated");
    }

    // 3. Causal streaming word-boundary matcher & chunk-boundary invariance (1-byte splits, 2-token Muse).
    {
        HesitationConfig cfg;
        cfg.dampen_at = 2;
        cfg.dampen_bias = -4.0f;
        cfg.close_at = 4;
        cfg.words = hesitation_preset_words("default");
        cfg.bias_ids = {8023, 87148};

        const std::string text =
            "Hmm, let me check. Hmmming is not a hit, myHmm neither, hmm_var neither! "
            "Actually, hmm: wait. Hmm. Actually? ";
        // Expected hits: "Hmm", "Actually", "hmm", "Hmm", "Actually" = 5 hits.

        // (a) Single chunk
        HesitationDampener hd_one(cfg);
        hd_one.observe_token(1, text, true);
        check(hd_one.count() == 5, "word-boundary matcher counts exact 5 words, ignores substrings");
        check(hd_one.close_tripped(), "close_at=4 tripped on single chunk");

        // (b) 1-byte chunks
        HesitationDampener hd_byte(cfg);
        int trip_idx = -1;
        for (size_t i = 0; i < text.size(); ++i) {
            if (hd_byte.observe_token(1, std::string_view(text.data() + i, 1), true) && trip_idx < 0) {
                trip_idx = static_cast<int>(i);
            }
        }
        check(hd_byte.count() == hd_one.count(), "1-byte split matches single-chunk count exactly");
        check(hd_byte.close_tripped(), "1-byte split trips close_at");
        check(trip_idx > 0, "1-byte split records exact trip boundary");

        // (c) Muse 2-token split: "H" + "mm" + ","
        HesitationDampener hd_muse(cfg);
        check(!hd_muse.observe_token(52, "H", true), "Muse part 1 'H' does not count");
        check(!hd_muse.observe_token(5520, "mm", true), "Muse part 2 'mm' waits for delimiter");
        check(hd_muse.count() == 0, "word not flushed mid-word");
        hd_muse.observe_token(11, ",", true);
        check(hd_muse.count() == 1, "Muse 2-token 'H'+'mm'+',' counts as 1 hit");
        check(!hd_muse.dampening_active(true), "count 1 < dampen_at 2");
        hd_muse.observe_token(465, " H", true);
        hd_muse.observe_token(5520, "mm ", true);
        check(hd_muse.count() == 2, "Muse 2-token ' H'+'mm ' counts as 2nd hit");
        check(hd_muse.dampening_active(true), "count 2 >= dampen_at 2 inside <think>");
        check(!hd_muse.dampening_active(false), "dampening inactive outside <think>");

        // (d) Overlong token (> kMaxHesitationWordLen) never false-matches its tail.
        HesitationDampener hd_long(cfg);
        const std::string overlong = std::string(kMaxHesitationWordLen + 5, 'a') + "Hmm ";
        hd_long.observe_token(1, overlong, true);
        check(hd_long.count() == 0, "overflowed word ending in Hmm does not false-match");
        hd_long.observe_token(1, "Hmm ", true);
        check(hd_long.count() == 1, "matcher recovers cleanly after overflowed word");

        // (e) High-bit UTF-8 bytes do not cause UB in std::isalnum/isspace and act as word delimiters.
        HesitationDampener hd_utf8(cfg);
        hd_utf8.observe_token(1, "Hmm\xE2\x80\x99s ", true);
        check(hd_utf8.count() == 1, "UTF-8 smart apostrophe cleanly terminates Hmm");
    }

    // 4. Token-ID-only mode (word_match = false).
    {
        HesitationConfig cfg;
        cfg.dampen_at = 2;
        cfg.close_at = 3;
        cfg.word_match = false;
        cfg.bias_ids = {8023, 87148};
        HesitationDampener hd(cfg);
        check(!hd.observe_token(999, "Hmm Hmm Hmm ", true), "word_match=false ignores text pieces");
        check(hd.count() == 0, "word_match=false count stays 0 on non-matching ID");
        check(!hd.observe_token(8023, "x", true), "token-ID hit 1");
        check(!hd.observe_token(87148, "y", true), "token-ID hit 2");
        check(hd.dampening_active(true), "token-ID mode activates soft bias at count 2");
        check(hd.observe_token(8023, "z", true), "token-ID hit 3 trips close_at");
    }

    // 5. apply_bias_to_logits preserves -inf/+inf/NaN and leaves unrelated tokens untouched.
    {
        HesitationConfig cfg;
        cfg.dampen_at = 1;
        cfg.dampen_bias = -4.0f;
        cfg.bias_ids = {1, 2, 3, 4, 999}; // 999 out of bounds, must be ignored safely
        HesitationDampener hd(cfg);
        std::vector<float> logits = {
            1.5f,
            3.0f,
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            7.25f,
        };
        hd.apply_bias_to_logits(logits.data(), static_cast<int>(logits.size()));
        check(logits[0] == 1.5f, "unrelated token 0 untouched");
        check(logits[1] == -1.0f, "finite bias token 1 shifted by -4.0");
        check(std::isinf(logits[2]) && logits[2] < 0.0f, "-inf preserved");
        check(std::isinf(logits[3]) && logits[3] > 0.0f, "+inf preserved");
        check(std::isnan(logits[4]), "NaN preserved");
        check(logits[5] == 7.25f, "unrelated token 5 untouched");
        check(hd.bias_steps() == 1, "bias_steps incremented");

        // Null/empty vocab must be safe no-op.
        hd.apply_bias_to_logits(nullptr, 10);
        hd.apply_bias_to_logits(logits.data(), 0);
        check(hd.bias_steps() == 1, "null/empty apply_bias_to_logits is no-op");
    }

    // 6. Strict in_think scoping & ThinkingBudget sentinel trigger_spiral() integration.
    {
        HesitationConfig cfg;
        cfg.dampen_at = 2;
        cfg.dampen_bias = -4.0f;
        cfg.close_at = 3;
        cfg.words = hesitation_preset_words("default");
        cfg.bias_ids = {8023};
        HesitationDampener hd(cfg);

        // Before <think> opens, nothing counts or trips.
        auto tb = make_tb(ThinkingBudget::Phase::BeforeThink);
        hd.observe_and_apply(8023, "Hmm Hmm Hmm ", tb);
        check(hd.count() == 0 && !hd.close_tripped(), "BeforeThink ignores hesitation words");
        check(!tb.must_force_close(), "BeforeThink does not force close");

        // Enter <think> via open_id.
        tb.on_token(151667);
        check(tb.phase() == ThinkingBudget::Phase::InThink, "entered InThink");
        hd.observe_and_apply(8023, "Hmm, ", tb);
        hd.observe_and_apply(8023, "Actually, ", tb);
        check(hd.count() == 2 && hd.dampening_active(true), "count 2 activates dampening inside <think>");
        check(!tb.must_force_close(), "not forcing close yet at count 2");

        // 3rd hit trips trigger_spiral() even under sentinel budget 1<<20!
        hd.observe_and_apply(8023, "hmm. ", tb);
        check(hd.close_tripped(), "close_tripped set at count 3");
        check(tb.must_force_close(), "ThinkingBudget sentinel enters force-close after trigger_spiral()");
        const int close_tok1 = tb.apply_step(8023);
        check(close_tok1 == 198, "first forced wrap-up token emitted");

        // After phase transitions past InThink (Closed), dampening stops immediately.
        while (tb.must_force_close()) (void)tb.apply_step(8023);
        check(tb.phase() == ThinkingBudget::Phase::Closed, "sentinel budget closes cleanly");
        check(!hd.dampening_active(tb.phase() == ThinkingBudget::Phase::InThink), "dampening stops once Closed");
        hd.observe_and_apply(8023, "Hmm Hmm ", tb);
        check(hd.count() == 3, "Closed phase no longer increments count");

        // Verify Disabled ThinkingBudget (budget=-1) would NOT fire trigger_spiral().
        ThinkingBudget tb_off(-1, true, 151667, 151668);
        tb_off.trigger_spiral();
        check(!tb_off.must_force_close(), "disabled ThinkingBudget ignores trigger_spiral (why sentinel exists)");

        // Verify reset() clears all counters and flags cleanly.
        hd.reset();
        check(hd.count() == 0 && !hd.close_tripped() && !hd.spiral_tripped() && hd.bias_steps() == 0,
              "reset() clears runtime state cleanly");
    }

    // 7. SpiralMonitor integration inside HesitationDampener.
    {
        HesitationConfig cfg;
        cfg.spiral_monitor = true;
        HesitationDampener hd(cfg);
        auto tb = make_tb(ThinkingBudget::Phase::InThink);
        const std::string_view windows[] = {
            "First I should inspect src/worker.cpp and trace compute_loss with batch_size returning 0x70000001 during step execution now. ",
            "Wait, actually maybe compute_loss in src/worker.cpp fails with 0x70000001 because batch_size was not reset properly yet here. ",
            "Hmm, on second thought I ought to check src/worker.cpp again: compute_loss keeps producing 0x70000001 for the same batch_size. ",
            "Alternatively let me re-check compute_loss inside src/worker.cpp and see if batch_size still causes error 0x70000001 right now. ",
            "Checking src/worker.cpp again because compute_loss and batch_size still produce 0x70000001 on every retry step right now. ",
            "Still stuck on src/worker.cpp where compute_loss with batch_size outputs 0x70000001 repeatedly without any change at all. ",
        };
        for (int rep = 0; rep < 2; ++rep) {
            for (auto w : windows) hd.observe_and_apply(10, w, tb);
        }
        check(hd.spiral_tripped(), "SpiralMonitor trips via HesitationDampener");
        check(tb.must_force_close(), "SpiralMonitor triggers ThinkingBudget force-close");
    }

    // 8. Fail-closed parse_hesitation_config tests.
    {
        HesitationConfig defs, out;
        std::string err;

        check(parse_hesitation_config(parse_json_ok(R"({})"), defs, out, err), "empty object ok");
        check(!out.enabled(), "empty object stays disabled");

        check(parse_hesitation_config(
            parse_json_ok(R"({"hesitation_dampen_at":6,"hesitation_dampen_bias":-4.0,"hesitation_close_at":10,"hesitation_phrases":"extended","spiral_monitor":false})"),
            defs, out, err), "valid full override ok");
        check(out.dampen_at == 6 && out.close_at == 10 && out.dampen_bias == -4.0f, "parsed values exact");
        check(out.words.size() == 4, "extended preset populates 4 words");

        check(parse_hesitation_config(
            parse_json_ok(R"({"hesitation_dampen_at":4,"hesitation_phrases":"Hmm,Wait,Maybe"})"),
            defs, out, err), "valid CSV override ok");
        check(out.words.size() == 3 && out.words[2] == "Maybe", "CSV entries parsed");

        // Reject invalid types, ranges, positive bias, bad CSV.
        const char* bad_inputs[] = {
            R"({"hesitation_dampen_at":-1})",
            R"({"hesitation_dampen_at":10001})",
            R"({"hesitation_dampen_at":2.5})",
            R"({"hesitation_dampen_at":"6"})",
            R"({"hesitation_dampen_at":true})",
            R"({"hesitation_close_at":-5})",
            R"({"hesitation_close_at":true})",
            R"({"hesitation_dampen_at":6,"hesitation_close_at":4})",
            R"({"hesitation_dampen_at":6,"hesitation_dampen_bias":0.0})",
            R"({"hesitation_dampen_at":6,"hesitation_dampen_bias":-0.0})",
            R"({"hesitation_dampen_at":6,"hesitation_phrases":"none"})",
            R"({"hesitation_close_at":4,"hesitation_phrases":"off"})",
            R"({"hesitation_dampen_bias":0.5})",
            R"({"hesitation_dampen_bias":-51.0})",
            R"({"hesitation_dampen_bias":"-4"})",
            R"({"spiral_monitor":1})",
            R"({"hesitation_word_match":"yes"})",
            R"({"hesitation_word_match":1})",
            R"({"hesitation_phrases":123})",
            R"({"hesitation_phrases":"Hmm,123"})",
            R"({"hesitation_phrases":"Hmm,"})",
            R"({"hesitation_phrases":"a,b,c,d,e,f,g,h,i"})",
            R"({"hesitation_dampen_at":100000})",
        };
        for (const char* bad : bad_inputs) {
            err.clear();
            const bool ok = parse_hesitation_config(parse_json_ok(bad), defs, out, err);
            check(!ok && !err.empty(), bad);
        }

        // Whitespace-padded preset resolves cleanly as preset, not literal CSV word.
        check(parse_hesitation_config(
            parse_json_ok(R"({"hesitation_dampen_at":4,"hesitation_phrases":" extended "})"),
            defs, out, err), "whitespace-padded preset ok");
        check(out.words.size() == 4 && out.words[3] == "Wait", "whitespace-padded preset resolves to 4 words");

        // phrases="none" is valid when only spiral_monitor is active.
        check(parse_hesitation_config(
            parse_json_ok(R"({"spiral_monitor":true,"hesitation_phrases":"none"})"),
            defs, out, err), "phrases=none allowed when only spiral_monitor is active");

        // Non-finite dampen_bias rejected directly by validate().
        HesitationConfig nan_cfg;
        nan_cfg.dampen_at = 1;
        nan_cfg.dampen_bias = std::numeric_limits<float>::quiet_NaN();
        check(!nan_cfg.validate(err), "NaN dampen_bias rejected");
        nan_cfg.dampen_bias = -std::numeric_limits<float>::infinity();
        check(!nan_cfg.validate(err), "-inf dampen_bias rejected");

        // Null overrides leave defaults intact.
        HesitationConfig d2;
        d2.dampen_at = 6;
        d2.close_at = 10;
        check(parse_hesitation_config(
            parse_json_ok(R"({"hesitation_dampen_at":null,"hesitation_close_at":null,"hesitation_dampen_bias":null,"hesitation_phrases":null})"),
            d2, out, err), "null overrides accepted");
        check(out.dampen_at == 6 && out.close_at == 10, "null overrides preserve defaults");

        // Explicit phrases override clears stale pre-resolved bias_ids.
        HesitationConfig d3;
        d3.dampen_at = 6;
        d3.bias_ids = {123, 456};
        d3.words = {"Old"};
        check(parse_hesitation_config(parse_json_ok(R"({"hesitation_phrases":"extended"})"), d3, out, err),
              "phrases override succeeds");
        check(out.bias_ids.empty() && out.words.size() == 4, "phrases override forces re-resolution");

        // Cap at kMaxHesitationBiasIds (16) and ignore negative token IDs.
        FakeTokenizer big_tok;
        std::vector<std::string> many_words = {"wa", "wb", "wc", "wd", "we", "wf", "wg", "wh", "wi", "wj"};
        for (size_t i = 0; i < many_words.size(); ++i) {
            big_tok.table[many_words[i]] = {static_cast<int32_t>(100 + i)};
            big_tok.table[" " + many_words[i]] = {static_cast<int32_t>(200 + i)};
        }
        big_tok.table["neg"] = {-5};
        many_words.push_back("neg");
        const auto capped = resolve_hesitation_bias_ids(big_tok, many_words);
        check(capped.size() == kMaxHesitationBiasIds, "bias_ids capped at kMaxHesitationBiasIds");
        for (int32_t id : capped) check(id >= 0, "negative token IDs ignored");

        // needs_token_text() returns false in token-ID-only mode without spiral_monitor.
        HesitationConfig id_only;
        id_only.dampen_at = 2;
        id_only.word_match = false;
        id_only.bias_ids = {8023};
        HesitationDampener hd_id(id_only);
        check(!hd_id.needs_token_text(), "needs_token_text false when word_match=false and spiral=false");

        // configure() reuse switches spiral_monitor from true -> false cleanly.
        HesitationConfig sp_on;
        sp_on.spiral_monitor = true;
        hd_id.configure(sp_on);
        check(hd_id.spiral_enabled() && hd_id.needs_token_text(), "configure enables spiral_monitor");
        hd_id.configure(id_only);
        check(!hd_id.spiral_enabled() && !hd_id.needs_token_text(), "configure disables spiral_monitor");

        // Zero bias apply_bias_to_logits is a safe no-op.
        std::vector<float> lbuf = {1.0f, 2.0f};
        HesitationConfig zb;
        zb.dampen_at = 1;
        zb.dampen_bias = 0.0f;
        zb.bias_ids = {0};
        HesitationDampener hd_zb(zb);
        hd_zb.apply_bias_to_logits(lbuf.data(), static_cast<int>(lbuf.size()));
        check(lbuf[0] == 1.0f && hd_zb.bias_steps() == 0, "zero dampen_bias is no-op");

        // Transition guard: <think> open token must not be counted when caller checks was_in_think.
        HesitationConfig tr_cfg;
        tr_cfg.close_at = 1;
        tr_cfg.words = {"think"};
        HesitationDampener hd_tr(tr_cfg);
        auto tb_tr = make_tb(ThinkingBudget::Phase::BeforeThink);
        const bool was_in = (tb_tr.phase() == ThinkingBudget::Phase::InThink);
        tb_tr.on_token(151667);
        if (was_in) hd_tr.observe_and_apply(151667, "<think>", tb_tr);
        check(hd_tr.count() == 0 && !hd_tr.close_tripped(), "open <think> transition skipped when guarded by was_in_think");

        // Case-sensitivity verification on default preset {"Hmm", "hmm", "Actually"}.
        HesitationConfig cs_cfg;
        cs_cfg.dampen_at = 1;
        cs_cfg.words = hesitation_preset_words("default");
        HesitationDampener hd_cs(cs_cfg);
        hd_cs.observe_token(1, "actually HMM ACTUALLY Hmm ", true);
        check(hd_cs.count() == 1, "default preset matching is explicitly case-sensitive");

        // kMaxHesitationWords (8) truncation check on direct hesitation_preset_words CSV.
        const auto eight = hesitation_preset_words("a,b,c,d,e,f,g,h,i,j");
        check(eight.size() == kMaxHesitationWords, "hesitation_preset_words truncates at kMaxHesitationWords");
    }

    // 9. Inline observe_spec_token tests (exact serial parity & close_id/tool_id ordering).
    {
        // (a) Stops inline when dampen_at activates (soft bias) without tripping close_at.
        HesitationConfig cfg;
        cfg.dampen_at = 2;
        cfg.dampen_bias = -4.0f;
        cfg.close_at = 4;
        cfg.words = {"Hmm"};
        cfg.bias_ids = {8023};
        HesitationDampener hd(cfg);
        auto phase = ThinkingBudget::Phase::InThink;
        auto o1 = hd.observe_spec_token(8023, "Hmm ", phase, 151667, 151668, 151657, false, false);
        check(!o1.stop_here && !o1.trip_spiral && hd.count() == 1, "spec hit 1 does not stop");
        auto o2 = hd.observe_spec_token(8023, "Hmm ", phase, 151667, 151668, 151657, false, false);
        check(o2.stop_here && !o2.trip_spiral && hd.count() == 2, "spec hit 2 stops inline when dampen_at activates");

        // (b) Once dampening is already active, does not stop again until close_at.
        auto o3 = hd.observe_spec_token(8023, "Hmm ", phase, 151667, 151668, 151657, false, true);
        check(!o3.stop_here && !o3.trip_spiral && hd.count() == 3, "spec hit 3 continues while dampen already active");
        auto o4 = hd.observe_spec_token(8023, "Hmm ", phase, 151667, 151668, 151657, false, true);
        check(o4.stop_here && o4.trip_spiral && hd.close_tripped(), "spec hit 4 stops inline and trips spiral");

        // (c) close_id (</think>) checked BEFORE observe_token -> never falsely trips on </think>.
        HesitationConfig ccfg;
        ccfg.close_at = 1;
        ccfg.words = {"think"};
        HesitationDampener hdc(ccfg);
        auto p2 = ThinkingBudget::Phase::InThink;
        auto oc = hdc.observe_spec_token(151668, "</think>", p2, 151667, 151668, 151657, false, false);
        check(!oc.stop_here && !oc.trip_spiral && hdc.count() == 0 && p2 == ThinkingBudget::Phase::Closed,
              "close_id closes phase before observe_token and never trips");

        // (d) tool_id (<tool_call>) also closes phase without tripping.
        HesitationDampener hdt(ccfg);
        auto p3 = ThinkingBudget::Phase::InThink;
        auto ot = hdt.observe_spec_token(151657, "think ", p3, 151667, 151668, 151657, false, false);
        check(!ot.stop_here && !ot.trip_spiral && hdt.count() == 0 && p3 == ThinkingBudget::Phase::Closed,
              "tool_id closes phase before observe_token and never trips");

        // (e) open_id transitions BeforeThink -> InThink without counting itself, then next token counts.
        HesitationDampener hdo(ccfg);
        auto p4 = ThinkingBudget::Phase::BeforeThink;
        auto oo = hdo.observe_spec_token(151667, "<think>", p4, 151667, 151668, 151657, false, false);
        check(!oo.stop_here && !oo.trip_spiral && hdo.count() == 0 && p4 == ThinkingBudget::Phase::InThink,
              "open_id opens InThink without counting itself");
        auto on = hdo.observe_spec_token(99, "think ", p4, 151667, 151668, 151657, false, false);
        check(on.stop_here && on.trip_spiral && hdo.count() == 1,
              "token immediately after open_id is observed inside InThink");
    }

    std::printf("[hesitation_dampener_cpu] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
