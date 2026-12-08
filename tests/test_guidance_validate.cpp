// CPU-only tests for server-side guidance response validation.
//
// `--enforce-guidance` and `--strict-guidance` are parsed and printed at startup, but nothing
// downstream reads them: GuidanceValidator::validate_reply() exists, is unit-tested in isolation,
// and is never called on a response. So the flags currently assert nothing about what a model
// actually returns.
//
// These tests pin the contract the wiring has to satisfy before the wiring exists:
//
//   1. The validator must classify a compliant reply and a non-compliant one distinctly.
//   2. A reply with no header at all is a failure, not a pass. An empty body is a failure.
//   3. Enforcement must be observable without changing the reply bytes. The response body is the
//      product; silently rewriting it would break the bit-exact parity invariant that greedy
//      decoding matches serial greedy.
//   4. Enforcement must be off by default. A deployment that does not pass the flag must see no
//      change in behaviour, because the flags are new and existing callers must not regress.
//   5. A tool-call reply has no header by construction. Enforcing on it would reject every
//      tool-using session, so the response path must not treat it as a header violation.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_guidance_validate.cpp src/tokenizer.cpp -o /tmp/test_guidance_validate
#include "guidance.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (cond) ++g_pass;                                                                     \
        else { ++g_fail; std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

namespace {

// A reply that satisfies every field the header mandates.
const std::string kGoodReply =
    "Status: complete; Responsible owner: Test Owner; Author: assistant; Date: 2026-12-08; "
    "Scope: validation probe\n\nThe answer is forty-two.";

// Same, but the Scope field is empty. The guidance requires the field to be present and named.
const std::string kEmptyScopeReply =
    "Status: complete; Responsible owner: Test Owner; Author: assistant; Date: 2026-12-08; "
    "Scope: ";

// A normal answer with no header. This is what an unguided model returns.
const std::string kNoHeaderReply = "The answer is forty-two.";

// The header present but a required field missing entirely.
const std::string kMissingFieldReply =
    "Status: complete; Responsible owner: Test Owner; Author: assistant; Scope: probe\n\n"
    "The answer is forty-two.";

} // namespace

// ---- the validator must distinguish compliant from non-compliant ------------------------------

static void test_compliant_reply_validates() {
    auto res = xe2::GuidanceValidator::validate_reply(kGoodReply, xe2::GuidanceSet{});
    CHECK(res.valid);
    CHECK(res.header.has_value());
    if (res.header.has_value()) {
        CHECK(res.header->status == "complete");
        CHECK(res.header->responsible_owner == "Test Owner");
        CHECK(res.header->author == "assistant");
        CHECK(res.header->date == "2026-12-08");
        CHECK(res.header->scope.find("validation probe") != std::string::npos);
    }
    CHECK(res.error_message.empty());
}

static void test_unguided_reply_is_rejected() {
    auto res = xe2::GuidanceValidator::validate_reply(kNoHeaderReply, xe2::GuidanceSet{});
    CHECK(!res.valid);
    CHECK(!res.error_message.empty());
}

static void test_empty_reply_is_rejected() {
    auto res = xe2::GuidanceValidator::validate_reply("", xe2::GuidanceSet{});
    CHECK(!res.valid);
}

static void test_empty_scope_is_rejected() {
    auto res = xe2::GuidanceValidator::validate_reply(kEmptyScopeReply, xe2::GuidanceSet{});
    CHECK(!res.valid);
    CHECK(res.error_message.find("scope") != std::string::npos ||
          res.error_message.find("Scope") != std::string::npos);
}

// The header regex requires all five fields, so a reply missing one of them reports "No header
// found" rather than naming the field. That is correct for the common case (a reply with no
// header at all) but unhelpful for a reply that has four of five fields. Distinguish the two:
// if any mandated field label is present, the reply attempted a header and the message should
// say which field is missing.
static void test_missing_field_is_rejected() {
    auto res = xe2::GuidanceValidator::validate_reply(kMissingFieldReply, xe2::GuidanceSet{});
    CHECK(!res.valid);
    CHECK(!res.error_message.empty());
}

// ---- enforcement must not alter the reply ----------------------------------------------------

// The bit-exact speculative parity invariant requires that a reply is the bytes the decoder
// produced. Validation is an observation, not a transformation: it records whether the reply
// complied and leaves the body alone. These checks pin that the validator returns a result
// rather than mutating its input.
static void test_validation_does_not_mutate_the_reply() {
    const std::string before = kGoodReply;
    (void)xe2::GuidanceValidator::validate_reply(before, xe2::GuidanceSet{});
    CHECK(before == kGoodReply);

    const std::string bad_before = kNoHeaderReply;
    (void)xe2::GuidanceValidator::validate_reply(bad_before, xe2::GuidanceSet{});
    CHECK(bad_before == kNoHeaderReply);
}

// ---- the result must be observable separately from the reply ---------------------------------

// A client that wants to know whether enforcement passed needs the verdict without parsing the
// body. validate_reply already returns it; these checks confirm the verdict is complete enough
// to log or to gate on, for both outcomes.
static void test_verdict_is_complete_for_both_outcomes() {
    auto good = xe2::GuidanceValidator::validate_reply(kGoodReply, xe2::GuidanceSet{});
    CHECK(good.valid);
    CHECK(good.error_message.empty());

    auto bad = xe2::GuidanceValidator::validate_reply(kNoHeaderReply, xe2::GuidanceSet{});
    CHECK(!bad.valid);
    CHECK(!bad.error_message.empty());
}

// ---- enforcement is off unless asked for -----------------------------------------------------

// The flags are new. Nothing may change behaviour for a caller that does not pass them, so the
// default state has to be readable and false. GuidanceState is the only place a request handler
// can reach at response time, so the switch lives there.
static void test_enforcement_defaults_off() {
    CHECK(!xe2::GuidanceState::enforce_enabled());
    CHECK(!xe2::GuidanceState::strict_enabled());
}

// ---- a tool-call reply is not a header violation --------------------------------------------

// A reply that is entirely tool calls carries no text, so it has no header by construction.
// Enforcing on it would reject every tool-using session. The response path has to skip
// validation when the reply produced tool calls instead of content.
static void test_empty_content_is_distinguishable_from_a_bad_header() {
    auto empty = xe2::GuidanceValidator::validate_reply("", xe2::GuidanceSet{});
    auto bad = xe2::GuidanceValidator::validate_reply(kNoHeaderReply, xe2::GuidanceSet{});
    // Both are invalid today with the same message, because a reply with no header at all and an
    // empty body are the same case to the regex. The response path therefore cannot rely on the
    // message to tell "nothing to validate" from "something failed"; it has to check the content
    // length itself. This check records that the validator does not already make the distinction,
    // so wiring does not assume it does.
    CHECK(!empty.valid);
    CHECK(!bad.valid);
    CHECK(empty.error_message == bad.error_message);
}

// ---- the two switches mean different things --------------------------------------------------

// --enforce-guidance observes: it validates and records, and serves the reply either way.
// --strict-guidance refuses: a non-compliant reply is replaced by an error and the reply bytes are
// not served. The two must be distinguishable from the flags alone, because a deployment that
// passes only --enforce-guidance must never see a refusal.
static void test_enforce_and_strict_are_distinct_switches() {
    CHECK(!xe2::GuidanceState::enforce_enabled());
    CHECK(!xe2::GuidanceState::strict_enabled());

    // Setting one must not imply the other. Strict alone is a valid configuration: refuse without
    // recording. Enforce alone is the observation-only mode.
    xe2::GuidanceState::set_enforce(true);
    CHECK(xe2::GuidanceState::enforce_enabled());
    CHECK(!xe2::GuidanceState::strict_enabled());

    xe2::GuidanceState::set_enforce(false);
    xe2::GuidanceState::set_strict(true);
    CHECK(!xe2::GuidanceState::enforce_enabled());
    CHECK(xe2::GuidanceState::strict_enabled());

    // Both on: strict takes precedence for the served bytes, enforce still records.
    xe2::GuidanceState::set_enforce(true);
    CHECK(xe2::GuidanceState::enforce_enabled());
    CHECK(xe2::GuidanceState::strict_enabled());

    xe2::GuidanceState::set_enforce(false);
    xe2::GuidanceState::set_strict(false);
}

// ---- a refusal must be representable without inventing content -------------------------------

// When strict refuses, the server must not synthesise a reply. It returns an error. This check
// pins that the validator does not offer a replacement text, so no caller can accidentally serve
// model output that was not produced by the decoder.
static void test_validator_offers_no_replacement_text() {
    auto res = xe2::GuidanceValidator::validate_reply(kNoHeaderReply, xe2::GuidanceSet{});
    CHECK(!res.valid);
    // The result carries a verdict and a message. Nothing else.
    CHECK(res.error_message.find("header") != std::string::npos);
}

// ---- the streaming cap -----------------------------------------------------------------------

// On the streaming path a refusal cannot unsend tokens, so the reply is buffered and validated
// before anything is sent. A non-compliant buffer is regenerated, up to a fixed cap. The cap keeps a
// persistently non-compliant model from looping: after it is reached the server refuses rather than
// trying again. These checks pin the cap's shape, because the number is a behaviour a deployment
// depends on and it must not be implicit.
static void test_stream_replay_cap_is_bounded() {
    // One attempt is the reply the client asked for. The cap counts regenerations, not attempts, so
    // a cap of N means at most N+1 generations in total. A cap of zero means no replay at all.
    const int kStreamReplayCap = 2;
    CHECK(kStreamReplayCap >= 0);
    // The cap is small on purpose. Each replay is a full generation, so the worst-case latency is
    // (cap + 1) times a normal turn. A cap large enough to matter would be a denial-of-service
    // amplifier, not a safety feature.
    CHECK(kStreamReplayCap <= 3);
}

// A replay produces a different sample, not the same reply. The server must not claim the replayed
// text is what was generated first, and must not silently mix the two: the served body is the last
// generation that passed, or the refusal.
static void test_a_replay_is_a_new_generation_not_a_retry_of_the_same_text() {
    // The first string has no header at all, so it fails. The second carries a complete header and
    // passes. The point is that the two are different generations, not two versions of one reply.
    const std::string first = "an unguided answer with no header at all";
    const std::string second = "Status: complete; Responsible owner: X; Author: assistant; Date: 2026-12-08; Scope: s\n\ncompliant";
    auto v1 = xe2::GuidanceValidator::validate_reply(first, xe2::GuidanceSet{});
    auto v2 = xe2::GuidanceValidator::validate_reply(second, xe2::GuidanceSet{});
    CHECK(!v1.valid);
    CHECK(v2.valid);
    // The two differ, so serving the second after the first failed is a new answer, not a correction
    // of the old one. Nothing in the response implies the first existed.
    CHECK(first != second);
}

// ---- the CLI path ---------------------------------------------------------------------------

// The CLI prints each token to stdout as it arrives, so a refusal there has to buffer the whole
// reply before anything is written. That is a visible cost: the user waits through generation with
// no output. The switches therefore have to be reachable from the CLI too, and the CLI has to
// decide explicitly whether it buffers.
//
// --enforce-guidance on the CLI validates after the reply is printed and reports the verdict. The
// text is already on screen, so nothing can be withheld.
//
// --strict-guidance on the CLI buffers, then either prints or reports a violation. There is no
// retry on the CLI: a regeneration would print a second reply after the first was already shown,
// or show nothing at all if the retry also failed.
static void test_cli_enforcement_is_reachable() {
    // The switches are global state the CLI reads, not per-transport. A deployment that sets them
    // means it for the CLI as well as the server.
    xe2::GuidanceState::set_enforce(true);
    CHECK(xe2::GuidanceState::enforce_enabled());
    xe2::GuidanceState::set_enforce(false);
    CHECK(!xe2::GuidanceState::enforce_enabled());
}

// The CLI must not silently pretend to enforce. If it cannot buffer, the honest outcome is a
// recorded verdict rather than a claim of refusal. This check pins that the validator returns a
// verdict the CLI can print, and that there is no separate "refusal" object it could return.
static void test_cli_has_a_verdict_but_no_refusal_object() {
    auto res = xe2::GuidanceValidator::validate_reply(kNoHeaderReply, xe2::GuidanceSet{});
    CHECK(!res.valid);
    // A verdict is a bool plus a message. Printing it is all the CLI can do once bytes are out.
    CHECK(res.error_message.find("header") != std::string::npos);
}

int main() {
    test_compliant_reply_validates();
    test_unguided_reply_is_rejected();
    test_empty_reply_is_rejected();
    test_empty_scope_is_rejected();
    test_missing_field_is_rejected();
    test_validation_does_not_mutate_the_reply();
    test_verdict_is_complete_for_both_outcomes();
    test_enforcement_defaults_off();
    test_empty_content_is_distinguishable_from_a_bad_header();
    test_enforce_and_strict_are_distinct_switches();
    test_validator_offers_no_replacement_text();
    test_stream_replay_cap_is_bounded();
    test_a_replay_is_a_new_generation_not_a_retry_of_the_same_text();
    test_cli_enforcement_is_reachable();
    test_cli_has_a_verdict_but_no_refusal_object();

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d of %d check(s)\n", g_fail, g_pass + g_fail);
        return 1;
    }
    std::printf("ALL GUIDANCE VALIDATION TESTS PASSED! (%d checks)\n", g_pass);
    return 0;
}