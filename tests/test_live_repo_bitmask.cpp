// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "live_repo_bitmask.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <sys/syscall.h>
#include <unistd.h>

using namespace xe2::m5;
namespace fs = std::filesystem;

namespace {
int failures = 0;
void check(bool ok, const char* name) {
    if (!ok) {
        ++failures;
        std::printf("[FAIL] %s\n", name);
    }
}

std::shared_ptr<TargetVocabIndex> build_ascii_vocab() {
    constexpr int32_t V = 248320;
    std::vector<std::string> pieces(V);
    std::vector<uint8_t> special(V, 1);
    for (int c = 32; c < 127; ++c) {
        pieces[c] = std::string(1, static_cast<char>(c));
        special[c] = 0;
    }
    pieces[9] = "\\t";
    pieces[10] = "\\n";
    special[9] = special[10] = 0;
    return TargetVocabIndex::build_from_pieces(std::move(pieces), std::move(special));
}

bool allows(const xe2::GrammarGpuMaskView& mv, int32_t tid) {
    if (tid < 0 || tid >= mv.vocab_size) return false;
    if (mv.kind == xe2::GrammarGpuMaskView::Kind::Passthrough) return true;
    if (mv.kind == xe2::GrammarGpuMaskView::Kind::ForcedSingle) return mv.forced_token_id == tid;
    return mv.bitmask_words && (mv.bitmask_words[tid >> 5] & (1u << (tid & 31))) != 0;
}

OuterFollowMask ascii_outer(const TargetVocabIndex& vocab) {
    return vocab.build_outer_follow_mask([](std::string_view suffix) {
        if (suffix.empty()) return true;
        const char c = suffix.front();
        return c == ',' || c == '}' || c == ']' || c == ' ' || c == '\n' || c == '\r' || c == '\t';
    });
}

void test_substring_and_path(const std::shared_ptr<TargetVocabIndex>& vocab) {
    const OuterFollowMask outer = ascii_outer(*vocab);
    const std::string bytes =
        "int alpha() { return 1; }\n"
        "// target-anchor-xyz\n"
        "int beta() { return 2; }\n";
    LiveFileSamConfig cfg;
    cfg.heavy_occ_threshold = 4;
    cfg.max_heavy_states = 256;
    auto sam = LiveFileSamIndex::build("fixture.cpp", bytes, vocab, cfg);
    TargetSubstringOptions opts;
    opts.require_unique_close = true;
    TargetSubstringMasker masker(sam, outer, 1, opts);
    const std::string target = "target-anchor-xyz";
    bool sequence_ok = true;
    for (char c : target) {
        const auto mv = masker.prepare_gpu_bitmask({}, -1, vocab->vocab_size);
        const int32_t tid = static_cast<uint8_t>(c);
        if (!allows(mv, tid) || !masker.accept(tid)) {
            sequence_ok = false;
            break;
        }
    }
    check(sequence_ok, "substring mask admits every oracle continuation byte");
    const auto close_mv = masker.prepare_gpu_bitmask({}, -1, vocab->vocab_size);
    check(sequence_ok && allows(close_mv, static_cast<int32_t>('"')) && masker.accept(static_cast<int32_t>('"')),
          "unique target close quote is admitted");
    check(masker.closed() && masker.matched_bytes() == target.size(),
          "substring masker closes after exact intended target");

    auto paths = LiveRepoPathIndex::build({"src/main.cpp", "src/http_server.cpp", "README.md"});
    RepoPathMasker path_masker(paths, vocab, outer);
    const std::string want = "src/main.cpp";
    bool path_ok = true;
    for (char c : want) {
        const auto mv = path_masker.prepare_gpu_bitmask();
        const int32_t tid = static_cast<uint8_t>(c);
        if (!allows(mv, tid) || !path_masker.accept(tid)) {
            path_ok = false;
            break;
        }
    }
    check(path_ok, "repo path mask admits canonical path bytes");
    check(path_ok && path_masker.accept(static_cast<int32_t>('"')) && path_masker.closed(),
          "repo path terminal admits closing quote");
}

void test_line_window() {
    check(slice_line_window("a\n", {1, 1}).bytes == "a\n", "line window first line exact");
    bool phantom_rejected = false;
    try {
        (void)slice_line_window("a\n", {2, 2});
    } catch (const std::runtime_error&) {
        phantom_rejected = true;
    }
    check(phantom_rejected, "trailing-newline phantom empty line is rejected");
    check(slice_line_window("a\n\n", {2, 2}).bytes == "\n", "real empty second line remains valid");
    check(slice_line_window("", {1, 1}).bytes.empty(), "empty file compatibility exception remains explicit");
}

void test_security_cache_and_toctou(const std::shared_ptr<TargetVocabIndex>& vocab) {
    const fs::path base = fs::temp_directory_path() / ("xe_w9_pr11_" + std::to_string(getpid()));
    fs::remove_all(base);
    const fs::path root = base / "repo";
    fs::create_directories(root / "src");
    fs::create_directories(root / ".git");
    {
        std::ofstream(root / "src/main.cpp") << "int main() { return 0; }\n";
        std::ofstream(root / ".env") << "TOKEN=secret\n";
        std::ofstream(root / ".git/config") << "[core]\n";
        std::ofstream(base / "outside.txt") << std::string(1024 * 1024, 'B');
    }
    std::error_code ec;
    fs::create_symlink("../outside.txt", root / "escape", ec);
    fs::create_symlink("src/main.cpp", root / "inroot_link", ec);

    RepoGroundingRoot gate(root);
    check(!gate.read_file("../outside.txt", 1024).ok, "dot-dot traversal rejected");
    check(!gate.read_file(".env", 1024).ok, "dotenv secret rejected");
    check(!gate.read_file(".git/config", 1024).ok, ".git object rejected");
    check(!gate.read_file("escape", 1024).ok, "escaping symlink rejected");
    check(!gate.read_file("inroot_link", 1024).ok, "RESOLVE_NO_SYMLINKS rejects even in-root symlinks");
    const auto good = gate.read_file("src/main.cpp", 1024);
    check(good.ok && good.bytes.find("int main") != std::string::npos, "ordinary in-root UTF-8 file readable");

    // Exercise the component-wise pinned-fd fallback deterministically. It must retain
    // the same security verdicts even when openat2 is unavailable or blocked.
    RepoGroundingRoot::set_force_openat_fallback_for_test(true);
    check(gate.read_file("src/main.cpp", 1024).ok, "openat fallback reads ordinary in-root file");
    check(!gate.read_file("escape", 1024).ok, "openat fallback rejects escaping symlink");
    check(!gate.read_file("inroot_link", 1024).ok, "openat fallback rejects in-root symlink");
    RepoGroundingRoot::set_force_openat_fallback_for_test(false);

    // Red-team A1 reproducer: atomically exchange victim.txt with an escaping symlink while reading.
    const fs::path victim = root / "victim.txt";
    const fs::path evil = root / "evil_link";
    {
        std::ofstream(victim) << std::string(1024 * 1024, 'A');
    }
    fs::remove(evil, ec);
    fs::create_symlink((base / "outside.txt").string(), evil, ec);
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> swaps{0};
    std::thread racer([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            if (::syscall(SYS_renameat2, AT_FDCWD, victim.c_str(), AT_FDCWD, evil.c_str(), RENAME_EXCHANGE) == 0)
                swaps.fetch_add(1, std::memory_order_relaxed);
            if (::syscall(SYS_renameat2, AT_FDCWD, victim.c_str(), AT_FDCWD, evil.c_str(), RENAME_EXCHANGE) == 0)
                swaps.fetch_add(1, std::memory_order_relaxed);
        }
    });
    bool escaped = false;
    bool unexpected_ok = false;
    for (int i = 0; i < 200; ++i) {
        auto r = gate.read_file("victim.txt", 2 * 1024 * 1024);
        if (r.ok) {
            if (!r.bytes.empty() && r.bytes[0] == 'B') escaped = true;
            if (!r.bytes.empty() && r.bytes[0] != 'A') unexpected_ok = true;
        }
    }
    stop.store(true);
    racer.join();
    check(swaps.load() > 0, "TOCTOU rename racer actually exchanged pathnames");
    check(!escaped && !unexpected_ok, "rename/symlink TOCTOU never returns outside-root bytes");
    fs::remove(victim, ec);
    fs::remove(evil, ec);

    LiveFileSamConfig cfg;
    cfg.heavy_occ_threshold = 4;
    cfg.max_heavy_states = 64;
    RepoIndexCache cache(gate, vocab, cfg, 1024 * 1024, 64 * 1024, 1);
    const auto key = cache.prefetch_async("src/main.cpp");
    auto built = cache.wait_ready(key, std::chrono::milliseconds(5000));
    check(built != nullptr, "async SAM cache build becomes ready");
    check(cache.lookup_hit_fast(key) != nullptr, "warm SAM cache hit");
    cache.invalidate(key);
    check(cache.lookup_hit_fast(key) == nullptr, "cache invalidation removes stale SAM entry");
    fs::remove_all(base);
}
} // namespace

int main() {
    try {
        auto vocab = build_ascii_vocab();
        check(vocab->vocab_size == 248320 && vocab->num_words == 7760 &&
              vocab->num_words * sizeof(uint32_t) == 31040,
              "exact Qwen4 zero-D2H uint32 bitmask geometry");
        test_substring_and_path(vocab);
        test_line_window();
        test_security_cache_and_toctou(vocab);
    } catch (const std::exception& e) {
        ++failures;
        std::printf("[FAIL] exception: %s\n", e.what());
    }
    if (!failures) std::printf("test_live_repo_bitmask: PASS\n");
    return failures ? 1 : 0;
}
