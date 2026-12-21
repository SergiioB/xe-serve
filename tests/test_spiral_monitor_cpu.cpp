// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for xe2::SpiralMonitor and ThinkingBudget::trigger_spiral().
//
//   g++ -std=c++20 -O3 -Wall -Wextra -Werror -Isrc tests/test_spiral_monitor_cpu.cpp -o /tmp/test_spiral_monitor_cpu && /tmp/test_spiral_monitor_cpu

#include "thinking_budget.hpp"

#include <cstdio>
#include <string>
#include <string_view>

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "[FAIL] %s\n", msg); }
}

int main() {
    using xe2::SpiralMonitor;

    // 1. Entity classifier ignores English prose & pivot words, captures code-like anchors.
    {
        const char* english[] = {
            "Wait", "wait", "Actually", "actually", "However", "however",
            "Alternatively", "Therefore", "Hmm", "maybe", "instead", "because",
            "should", "could", "would", "check", "reconsider", "second", "thought",
            "WAIT", "NOTE", "IMPORTANT", "TRUE", "FALSE",
            "e.g", "i.e", "1st", "2nd", "3rd", "4th", "21st", "100ms", "64GB",
            "a", "to", "in", "of", "42", "..."
        };
        for (const char* w : english) {
            check(!SpiralMonitor::is_code_entity(w), "English/pivot word must not be tracked as code entity");
        }

        const char* code[] = {
            "src/repetition_guard.hpp",
            "src/main.cpp",
            "foo/bar.py",
            "config.json",
            "rep_guard",
            "MAX_RETRY_COUNT",
            "__init__",
            "SpiralMonitor",
            "RepetitionGuard",
            "hashRing",
            "getHTTPStatus",
            "xe2::RepetitionGuard",
            "ptr->field",
            "obj.member",
            "0x70000001",
            "0x1f",
            "404",
            "1024",
            "v0.18.0",
        };
        for (const char* tok : code) {
            check(SpiralMonitor::is_code_entity(tok), "code-like entity must be tracked");
        }
        check(!SpiralMonitor::is_code_entity("404", false), "numeric constant ignored when disabled");
        check(!SpiralMonitor::is_code_entity("0x70000001", false), "hex constant ignored when disabled");
    }

    // 2. Long genuine prose stuffed with English pivot words never trips.
    {
        SpiralMonitor::Config cfg;
        cfg.window_chars = 160;
        cfg.stall_windows = 3;
        SpiralMonitor mon(cfg);
        const std::string_view prose =
            "Wait, actually let me reconsider that carefully. However, maybe I should think "
            "about whether the assumption holds. Hmm, alternatively, on second thought, "
            "perhaps we need to double check the reasoning step by step instead of rushing. ";
        for (int i = 0; i < 40; ++i) {
            check(!mon.observe_text(prose), "pivot-word prose never trips SpiralMonitor");
        }
        check(!mon.finish_window() && !mon.tripped(), "finish_window keeps prose untripped");
        check(mon.stats().entities_seen == 0, "pivot-word prose emits 0 tracked code entities");
    }

    // 3. Genuine technical reasoning progressing across new files/symbols/constants never trips.
    {
        SpiralMonitor::Config cfg;
        cfg.window_chars = 128;
        cfg.stall_windows = 3;
        SpiralMonitor mon(cfg);
        for (int i = 0; i < 30; ++i) {
            const std::string win =
                "Checking src/mod_" + std::to_string(i) + ".cpp symbol parseStep" + std::to_string(i) +
                " and revisiting src/main.cpp with helper_fn_" + std::to_string(i) +
                " for error code " + std::to_string(1000 + i) + ". ";
            check(!mon.observe_text(win), "progressing code reasoning never trips");
        }
        check(!mon.finish_window() && !mon.tripped(), "progressing reasoning finishes cleanly");
        check(mon.stats().novel_entities >= 60, "progressing reasoning accumulates novel entities");
    }

    // 4. Repetitive <think> spiral with paraphrased English connectors trips early (3x-10x+ sooner).
    {
        SpiralMonitor::Config cfg;
        cfg.window_chars = 140;
        cfg.stall_windows = 3;
        SpiralMonitor mon(cfg);

        const std::string_view windows[] = {
            "First I should inspect src/worker.cpp and trace compute_loss with batch_size returning 0x70000001 during step execution now. ",
            "Wait, actually maybe compute_loss in src/worker.cpp fails with 0x70000001 because batch_size was not reset properly yet here. ",
            "Hmm, on second thought I ought to check src/worker.cpp again: compute_loss keeps producing 0x70000001 for the same batch_size. ",
            "Alternatively let me re-check compute_loss inside src/worker.cpp and see if batch_size still causes error 0x70000001 right now. ",
        };
        check(!mon.observe_text(windows[0]), "initial spiral window establishes anchors");
        check(!mon.observe_text(windows[1]), "1st repeated window increments streak to 1");
        check(!mon.observe_text(windows[2]), "2nd repeated window increments streak to 2");
        const bool hit = mon.observe_text(windows[3]) || mon.finish_window();
        check(hit && mon.tripped(), "3rd consecutive stalled window trips SpiralMonitor");
        // Rough token estimate (~4 chars/tok): trips around ~130 tokens vs a 4096-token budget (>30x earlier).
        const uint64_t approx_tokens = mon.stats().total_chars / 4u;
        check(approx_tokens < 4096u / 3u, "spiral aborts at least 3x earlier than a 4096-token budget");
    }

    // 5. Hyphenated English prose ("re-check", "well-known") never masquerades as code entity.
    {
        SpiralMonitor::Config cfg;
        cfg.window_chars = 128;
        cfg.stall_windows = 2;
        SpiralMonitor mon(cfg);
        const std::string_view hyphen_prose =
            "Wait let me re-check this well-known trade-off in a step-by-step high-level double-check "
            "before making a long-term follow-up decision. ";
        for (int i = 0; i < 10; ++i) check(!mon.observe_text(hyphen_prose), "hyphenated prose ignored");
        check(mon.stats().entities_seen == 0, "hyphenated prose produces zero code entities");
    }

    // 6. Chunk-boundary invariance: 1-byte feeding equals whole-string feeding.
    {
        SpiralMonitor::Config cfg;
        cfg.window_chars = 120;
        cfg.stall_windows = 3;
        const std::string stream =
            "Inspecting xe2::LoopState via ptr->retry_count in src/loop_core.cpp with mask 0xdeadbeef while validating state. "
            "Wait actually ptr->retry_count in src/loop_core.cpp for xe2::LoopState still shows 0xdeadbeef every single time. "
            "Hmm reconsidering src/loop_core.cpp again because xe2::LoopState and ptr->retry_count hit 0xdeadbeef repeatedly. "
            "Alternatively maybe xe2::LoopState inside src/loop_core.cpp fails on ptr->retry_count with 0xdeadbeef right now. ";

        SpiralMonitor whole(cfg), byte_by_byte(cfg);
        const bool w = whole.observe_text(stream) || whole.finish_window();
        bool b = false;
        for (char c : stream) {
            if (byte_by_byte.observe_text(std::string_view(&c, 1))) {
                b = true;
                break;
            }
        }
        if (!b) b = byte_by_byte.finish_window();
        check(w == b && w, "1-byte streaming matches whole-string spiral detection");
        check(whole.stats().windows_evaluated == byte_by_byte.stats().windows_evaluated,
              "window counts match across chunk boundaries");
    }

    // 7. Oversized unbroken token (> kMaxTokenLen) is safely dropped without crashing or splitting.
    {
        SpiralMonitor mon;
        const std::string giant(512, 'a');
        check(!mon.observe_text(giant + "_tail"), "oversized unbroken token dropped safely");
        check(mon.stats().entities_seen == 0, "oversized token tail is not falsely recorded");
    }

    // 8. Seen-set rotation handles > 500 unique entities without saturation or tripping.
    {
        SpiralMonitor::Config cfg;
        cfg.window_chars = 96;
        cfg.stall_windows = 3;
        SpiralMonitor mon(cfg);
        for (int i = 0; i < 600; ++i) {
            const std::string win = "Step foo_sym_" + std::to_string(i) + " and bar_sym_" + std::to_string(i) + " ok. ";
            check(!mon.observe_text(win), "seen-set rotation never stalls on novel entities");
        }
        check(!mon.tripped() && mon.stats().novel_entities >= 1000, "all novel entities tracked through rotation");
    }

    // 9. Reset clears sticky tripped state and counters.
    {
        SpiralMonitor::Config cfg;
        cfg.window_chars = 64;
        cfg.stall_windows = 2;
        SpiralMonitor mon(cfg);
        const std::string_view rep = "src/a.cpp foo_bar baz_qux 0x1234 repeated again and again now.  "; // 64 chars
        mon.observe_text(rep);
        mon.observe_text(rep);
        mon.observe_text(rep);
        check(mon.tripped(), "setup tripped before reset");
        mon.reset();
        check(!mon.tripped() && mon.stall_streak() == 0 && mon.stats().total_chars == 0,
              "reset clears tripped state and stats");
    }

    // 10. ThinkingBudget::trigger_spiral() closes early through the normal cue + close_id sequence.
    {
        constexpr int OPEN = 100, CLOSE = 101, CUE = 200, ANS = 300;
        xe2::ThinkingBudget tb(4096, true, OPEN, CLOSE, -1, {CUE});
        check(tb.apply_step(10) == 10 && tb.apply_step(11) == 11, "normal thinking tokens pass");
        check(!tb.must_force_close(), "not closing yet far below 4096 budget");
        tb.trigger_spiral();
        check(tb.must_force_close(), "trigger_spiral immediately arms wrap-up close");
        check(tb.apply_step(99) == CUE, "trigger_spiral emits wrap-up cue token first");
        check(tb.apply_step(99) == CLOSE, "trigger_spiral emits CLOSE next");
        check(tb.forced() && tb.phase() == xe2::ThinkingBudget::Phase::Closed,
              "trigger_spiral transitions to Closed with forced=true");
        check(tb.apply_step(ANS) == ANS, "answer token passes after spiral close");
    }

    // 11. trigger_spiral() is a no-op outside InThink or when budget <= 0.
    {
        xe2::ThinkingBudget before(4096, false, 100, 101);
        before.trigger_spiral();
        check(!before.must_force_close(), "trigger_spiral ignored in BeforeThink");

        xe2::ThinkingBudget off(-1, true, 100, 101);
        off.trigger_spiral();
        check(!off.must_force_close(), "trigger_spiral ignored when disabled");
    }

    std::printf("spiral_monitor: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
