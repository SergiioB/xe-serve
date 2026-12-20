// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the DeepSeek-V4.1 decode wait elimination contract:
//   W1 spin_then_block: immediate completion, bounded spin then query, block fallback after the limit
//   W2 L0Runtime event_host_sync() and sync_bcs() route through the bounded host_wait() poll (no hardcoded UINT64_MAX)
//   W3 spin_sync_ defaults to true and XE_L0_SPIN_SYNC=0 disables it
//   W4 launch() caches the kernel group size across launches
//   W5 XE_DSV41_XMX_SMALL lowers the XMX/bf16_linear/indexer threshold to M >= 1 with env rollback
//   W6 the new decode kernels exist (dsv41_argmax_rows, dsv41_conf_dot_rows)
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off tests/test_dsv41_decode_wait_cpu.cpp -o test_dsv41_decode_wait_cpu

#include "../src/spin_wait.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

std::string read_text(const char* rel) {
    for (const char* prefix : {"", "../", "../../"}) {
        std::ifstream f(std::string(prefix) + rel);
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            return ss.str();
        }
    }
    return {};
}

// Function body starting at `sig` up to the matching closing brace of the function.
std::string function_body(const std::string& src, const std::string& sig) {
    const size_t p = src.find(sig);
    if (p == std::string::npos) return {};
    const size_t b = src.find('{', p);
    if (b == std::string::npos) return {};
    int depth = 0;
    for (size_t i = b; i < src.size(); ++i) {
        if (src[i] == '{') ++depth;
        else if (src[i] == '}') {
            if (--depth == 0) return src.substr(b, i - b + 1);
        }
    }
    return {};
}

size_t count_of(const std::string& s, const std::string& pat) {
    size_t n = 0, pos = 0;
    while ((pos = s.find(pat, pos)) != std::string::npos) { ++n; pos += pat.size(); }
    return n;
}

// Deterministic fake clock: each now() advances 100 us, so the bounded spin/yield/block transitions are exact.
struct FakeClock {
    static long long us;
    static std::chrono::steady_clock::time_point now() {
        us += 100;
        return std::chrono::steady_clock::time_point(std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::microseconds(us)));
    }
};
long long FakeClock::us = 0;

void test_spin_then_block() {
    std::printf("[W1] bounded spin_then_block\n");
    using namespace std::chrono_literals;
    {
        FakeClock::us = 0;
        int queries = 0, blocks = 0;
        const int r = xe2::spin_then_block<FakeClock>(-1, 200us, 20000us,
                                                       [&] { return ++queries, 7; },
                                                       [&] { ++blocks; return 9; });
        CHECK(r == 7 && queries == 1 && blocks == 0, "ready query returns at once (%d, q=%d b=%d)", r, queries, blocks);
    }
    {
        FakeClock::us = 0;
        int queries = 0, blocks = 0;
        const int r = xe2::spin_then_block<FakeClock>(-1, 200us, 20000us,
                                                       [&] { return ++queries < 4 ? -1 : 5; },
                                                       [&] { ++blocks; return 9; });
        CHECK(r == 5 && queries == 4 && blocks == 0, "polling completes before the block limit (r=%d q=%d b=%d)", r, queries,
              blocks);
    }
    {
        FakeClock::us = 0;
        int queries = 0, blocks = 0;
        const int r = xe2::spin_then_block<FakeClock>(-1, 200us, 1000us,
                                                       [&] { ++queries; return -1; },
                                                       [&] { ++blocks; return 42; });
        CHECK(r == 42 && blocks == 1 && queries >= 2, "busy query falls back to block() after the limit (q=%d b=%d)", queries,
              blocks);
    }
}

void test_l0_runtime_routing() {
    std::printf("[W2/W3/W4] L0Runtime wait routing, spin default and group-size cache\n");
    const std::string hpp = read_text("src/l0_runtime.hpp");
    const std::string cpp = read_text("src/l0_runtime.cpp");
    CHECK(!hpp.empty() && !cpp.empty(), "src/l0_runtime.{hpp,cpp} found");
    if (hpp.empty() || cpp.empty()) return;

    CHECK(hpp.find("bool spin_sync_ = true;") != std::string::npos, "spin_sync_ defaults to true in L0Runtime");
    CHECK(cpp.find("if (const char* e = std::getenv(\"XE_L0_SPIN_SYNC\")) spin_sync_ = !(e[0] == '0' && e[1] == '\\0');") !=
              std::string::npos,
          "XE_L0_SPIN_SYNC=0 disables spin-wait (other values keep it on)");

    const std::string ev = function_body(cpp, "void L0Runtime::event_host_sync(ze_event_handle_t ev)");
    CHECK(!ev.empty(), "event_host_sync body found");
    CHECK(ev.find("host_wait(") != std::string::npos && ev.find("zeEventHostSynchronize") != std::string::npos,
          "event_host_sync polls through host_wait()");
    CHECK(ev.find("UINT64_MAX") == std::string::npos, "event_host_sync has no hardcoded blocking wait");

    const std::string bcs = function_body(cpp, "void L0Runtime::sync_bcs()");
    CHECK(!bcs.empty(), "sync_bcs body found");
    CHECK(count_of(bcs, "host_wait(") >= 2, "sync_bcs routes copy list(s) and the replay queue through host_wait()");
    CHECK(bcs.find("UINT64_MAX") == std::string::npos, "sync_bcs has no hardcoded blocking wait");

    const std::string launch = function_body(hpp, "void launch(ze_kernel_handle_t k,");
    CHECK(!launch.empty(), "launch() body found");
    CHECK(launch.find("kernel_dispatch_cache_[k]") != std::string::npos &&
              launch.find("kernel_dispatch_cache_[k]") < launch.find("ze_check(zeKernelSetGroupSize"),
          "launch() checks the cached group size before zeKernelSetGroupSize");
    CHECK(hpp.find("kernel_dispatch_cache_;") != std::string::npos, "kernel dispatch cache member declared");
}

void test_xmx_small_and_kernels() {
    std::printf("[W5/W6] XE_DSV41_XMX_SMALL thresholds and new decode kernels\n");
    const std::string model = read_text("src/deepseek_v41_model.cpp");
    const std::string cl = read_text("kernels/deepseek_v41_ops.cl");
    CHECK(!model.empty() && !cl.empty(), "model and kernel source found");
    if (model.empty() || cl.empty()) return;

    CHECK(model.find("xmx_small_ = ds_parse_switch(\"XE_DSV41_XMX_SMALL\", std::getenv(\"XE_DSV41_XMX_SMALL\"), false);") !=
              std::string::npos,
          "XE_DSV41_XMX_SMALL parsed (default 0 for #174 S<=16 M-invariance, fail-closed)");
    CHECK(model.find("dsv41_pick_bf16_linear(") != std::string::npos &&
              model.find("dsv41_pick_indexer_score(") != std::string::npos &&
              model.find("dsv41_pick_engram_wkv(") != std::string::npos,
          "bf16_linear, indexer_score and engram e_wkv route through M-invariant dsv41_pick_* selectors");
    CHECK(cl.find("kernel void dsv41_argmax_rows(") != std::string::npos && cl.find("isfinite(v)") != std::string::npos,
          "dsv41_argmax_rows kernel present and skips non-finite logits");
    CHECK(cl.find("kernel void dsv41_conf_dot_rows(") != std::string::npos, "dsv41_conf_dot_rows kernel present");
}

}  // namespace

int main() {
    std::printf("=== DeepSeek-V4.1 decode wait elimination CPU tests ===\n");
    test_spin_then_block();
    test_l0_runtime_routing();
    test_xmx_small_and_kernels();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
