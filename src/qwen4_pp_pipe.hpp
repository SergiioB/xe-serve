// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GPU-free scheduling and double-buffer wave executor for pipeline-parallel (--pp N, N >= 2) chunk prefill.
//
// In causal Transformer / GDN / QSA prefill across prompt chunks 0..C-1, stage s chunk c depends only on:
//   - stage s's own recurrent/KV state from chunks 0..c-1 (already resident on stage s), and
//   - stage s-1's flushed Hyper-Connection output for chunk c (produced in wave c + s - 1).
//
// Running wave w = 0..(C + S - 2) dispatches stage s on chunk c = w - s (when 0 <= c < C) concurrently across all
// active stages. Adjacent stage pairs share 2 hop buffers indexed by (c & 1): in any wave, stage s writes (c & 1)
// while stage s+1 reads ((c - 1) & 1), so read and write slots never collide.
//
// Every wave drains all stage workers before the next wave begins, creating a full happens-before barrier before
// host staging buffers are rewritten for the next wave. Worker threads are always joined via RAII even on throw.

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xe2 {

struct Q4PPPrefillChunk {
    int offset = 0;
    int len = 0;
};

inline std::vector<Q4PPPrefillChunk> q4_pp_build_prefill_chunks(int n_tokens, int chunk_size) {
    if (n_tokens < 0 || chunk_size < 1) {
        throw std::invalid_argument("Fail-closed: invalid PP prefill chunking (n_tokens=" +
                                    std::to_string(n_tokens) + ", chunk_size=" + std::to_string(chunk_size) + ")");
    }
    std::vector<Q4PPPrefillChunk> out;
    out.reserve((size_t)((n_tokens + chunk_size - 1) / chunk_size));
    for (int off = 0; off < n_tokens; off += chunk_size) {
        out.push_back(Q4PPPrefillChunk{off, std::min(chunk_size, n_tokens - off)});
    }
    return out;
}

struct Q4PPPipeEligibilityInput {
    bool rollback_env = false;    // XE_NO_PP_PREFILL_PIPE=1
    int pp_size = 2;
    int n_chunks = 0;
    bool vision_active = false;
    bool profile_enabled = false;
    bool ts_enabled = false;
};

inline bool q4_pp_prefill_pipe_eligible(const Q4PPPipeEligibilityInput& in) noexcept {
    return !in.rollback_env && in.pp_size >= 2 && in.n_chunks >= 2 &&
           !in.vision_active && !in.profile_enabled && !in.ts_enabled;
}

inline constexpr int q4_pp_hop_slot(int chunk_idx) noexcept {
    return chunk_idx & 1;
}

inline constexpr int q4_pp_total_waves(int pp_size, int n_chunks) noexcept {
    return (pp_size >= 2 && n_chunks >= 2) ? (n_chunks + pp_size - 1) : 0;
}

struct Q4PPPipeTask {
    int stage = 0;
    int chunk = 0;
    int hop_read_slot = -1;   // [0, 1] for stage > 0; -1 for stage 0
    int hop_write_slot = -1;  // [0, 1] for stage < pp_size - 1; -1 for last stage
    bool is_first_stage = false;
    bool is_last_stage = false;
    bool is_last_chunk = false;
};

inline std::vector<Q4PPPipeTask> q4_pp_wave_tasks(int pp_size, int n_chunks, int wave) {
    if (pp_size < 2 || n_chunks < 2 || wave < 0 || wave >= n_chunks + pp_size - 1) {
        throw std::invalid_argument("Fail-closed: invalid PP prefill wave query");
    }
    std::vector<Q4PPPipeTask> tasks;
    tasks.reserve((size_t)std::min(pp_size, n_chunks));
    for (int s = 0; s < pp_size; ++s) {
        const int c = wave - s;
        if (c < 0 || c >= n_chunks) continue;
        Q4PPPipeTask t;
        t.stage = s;
        t.chunk = c;
        t.hop_read_slot = (s > 0) ? q4_pp_hop_slot(c) : -1;
        t.hop_write_slot = (s + 1 < pp_size) ? q4_pp_hop_slot(c) : -1;
        t.is_first_stage = (s == 0);
        t.is_last_stage = (s + 1 == pp_size);
        t.is_last_chunk = (c + 1 == n_chunks);
        tasks.push_back(t);
    }
    return tasks;
}

// Persistent wave executor for pp_size >= 2. Stage 0 runs on the calling thread; stages 1..pp_size-1 run on
// dedicated worker threads spawned once per prefill and ALWAYS joined by ~Q4PPWaveExecutor() even on exception.
// Returns true if all waves ran to completion, or false if `before_wave(wave)` returned false to abort cleanly.
template <class BeforeWave, class RunTask>
inline bool q4_pp_run_wave_schedule(int pp_size, int n_chunks, BeforeWave&& before_wave, RunTask&& run_task) {
    if (pp_size < 2 || n_chunks < 2) {
        throw std::invalid_argument("Fail-closed: q4_pp_run_wave_schedule requires pp_size >= 2 and n_chunks >= 2");
    }
    const int n_workers = pp_size - 1;
    const int total_waves = q4_pp_total_waves(pp_size, n_chunks);

    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    uint64_t epoch = 0;
    int pending = 0;
    bool stop = false;
    std::vector<Q4PPPipeTask> slot_task((size_t)n_workers);
    std::vector<uint8_t> slot_active((size_t)n_workers, 0);
    std::vector<std::exception_ptr> worker_errs((size_t)n_workers);
    std::vector<std::thread> workers;
    workers.reserve((size_t)n_workers);

    struct JoinGuard {
        std::mutex& mu;
        std::condition_variable& cv_work;
        bool& stop;
        std::vector<std::thread>& workers;
        ~JoinGuard() noexcept {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& th : workers) {
                if (th.joinable()) th.join();
            }
        }
    } guard{mu, cv_work, stop, workers};

    for (int w = 0; w < n_workers; ++w) {
        workers.emplace_back([&, w]() {
            uint64_t seen = 0;
            for (;;) {
                Q4PPPipeTask task{};
                bool active = false;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_work.wait(lk, [&]() { return stop || epoch != seen; });
                    if (stop) return;
                    seen = epoch;
                    active = (slot_active[(size_t)w] != 0);
                    if (active) task = slot_task[(size_t)w];
                }
                if (!active) continue;
                std::exception_ptr err;
                try {
                    run_task(task);
                } catch (...) {
                    err = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (err) worker_errs[(size_t)w] = std::move(err);
                    if (--pending == 0) cv_done.notify_one();
                }
            }
        });
    }

    for (int wave = 0; wave < total_waves; ++wave) {
        if (!before_wave(wave)) return false;
        const auto tasks = q4_pp_wave_tasks(pp_size, n_chunks, wave);
        bool has_stage0 = false;
        Q4PPPipeTask stage0_task{};
        int wave_workers = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            std::fill(slot_active.begin(), slot_active.end(), (uint8_t)0);
            std::fill(worker_errs.begin(), worker_errs.end(), std::exception_ptr{});
            for (const auto& t : tasks) {
                if (t.stage == 0) {
                    has_stage0 = true;
                    stage0_task = t;
                } else {
                    const int w = t.stage - 1;
                    slot_task[(size_t)w] = t;
                    slot_active[(size_t)w] = 1;
                    ++wave_workers;
                }
            }
            pending = wave_workers;
            if (wave_workers > 0) ++epoch;
        }
        if (wave_workers > 0) cv_work.notify_all();

        std::exception_ptr stage0_err;
        if (has_stage0) {
            try {
                run_task(stage0_task);
            } catch (...) {
                stage0_err = std::current_exception();
            }
        }
        if (wave_workers > 0) {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return pending == 0; });
        }
        if (stage0_err) std::rethrow_exception(stage0_err);
        for (auto& err : worker_errs) {
            if (err) std::rethrow_exception(err);
        }
    }
    return true;
}

} // namespace xe2
