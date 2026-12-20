// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for the process pinned-host budget and the strict FIFO GPU request gate.
#include "../src/host_pin_budget.hpp"
#include "../src/http_worker_pool.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

namespace {

int test_fd() {
    const int fd = ::open("/dev/null", O_RDWR);
    assert(fd >= 0);
    return fd;
}

void wait_waiting(const xe2::GpuRequestGate& gate, size_t want) {
    for (int i = 0; i < 1000; ++i) {
        if (gate.waiting() == want) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    assert(gate.waiting() == want);
}

void test_pin_budget() {
    constexpr uint64_t gib = 1ULL << 30;
    xe2::HostPinBudget budget(8 * gib);
    assert(budget.remaining() == 4 * gib);
    assert(budget.try_acquire(2 * gib, 8 * gib));
    assert(budget.used() == 2 * gib);
    assert(!budget.try_acquire(2 * gib + 1, 8 * gib));
    assert(budget.used() == 2 * gib); // refused acquisition leaves no partial charge to roll back

    // The current MemAvailable sample is a second incremental limit; zero means the sample is unknown.
    assert(!budget.try_acquire(1 * gib, xe2::HostPinBudget::headroom + (512ULL << 20)));
    assert(budget.try_acquire(1 * gib, 0));
    budget.release(3 * gib);
    assert(budget.used() == 0);

    std::atomic<bool> bad{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < 200; ++i) {
                if (!budget.try_acquire(4ULL << 20, 0)) {
                    bad.store(true, std::memory_order_relaxed);
                    continue;
                }
                if (budget.used() > 4 * gib) bad.store(true, std::memory_order_relaxed);
                budget.release(4ULL << 20);
            }
        });
    }
    for (auto& th : threads) th.join();
    assert(!bad.load(std::memory_order_relaxed));
    assert(budget.used() == 0);
}

void test_gate_strict_fifo() {
    xe2::GpuRequestGate gate;
    const int fd = test_fd();
    auto never_stop = [] { return false; };
    std::vector<int> order;
    std::mutex order_mu;
    {
        auto first = std::make_unique<xe2::GpuRequestGate::Lease>(gate, true, fd, never_stop);
        assert(first->allowed);

        // A non-serialized request bypasses the FIFO even while the serialized slot is occupied.
        {
            xe2::GpuRequestGate::Lease bypass(gate, false, fd, never_stop);
            assert(bypass.allowed);
        }

        std::vector<std::thread> waiters;
        for (int id = 1; id <= 3; ++id) {
            waiters.emplace_back([&, id] {
                xe2::GpuRequestGate::Lease lease(gate, true, fd, never_stop);
                if (!lease.allowed) return;
                std::lock_guard lk(order_mu);
                order.push_back(id);
            });
            wait_waiting(gate, static_cast<size_t>(id));
        }
        first.reset();
        for (auto& th : waiters) th.join();
    }
    assert((order == std::vector<int>{1, 2, 3}));
    assert(gate.waiting() == 0);
    ::close(fd);
}

void test_gate_aborted_waiter_advances() {
    xe2::GpuRequestGate gate;
    const int fd = test_fd();
    auto never_stop = [] { return false; };
    std::atomic<bool> cancel{false};
    std::atomic<int> acquired{0};
    {
        auto first = std::make_unique<xe2::GpuRequestGate::Lease>(gate, true, fd, never_stop);
        assert(first->allowed);
        std::thread aborted([&] {
            auto stop = [&] { return cancel.load(std::memory_order_relaxed); };
            xe2::GpuRequestGate::Lease lease(gate, true, fd, stop);
            assert(!lease.allowed);
        });
        wait_waiting(gate, 1);
        std::thread normal([&] {
            xe2::GpuRequestGate::Lease lease(gate, true, fd, never_stop);
            if (lease.allowed) acquired.fetch_add(1, std::memory_order_relaxed);
        });
        wait_waiting(gate, 2);
        cancel.store(true, std::memory_order_relaxed);
        // Releasing the active lease gives the cancelled ticket its turn; it must yield immediately to the next.
        first.reset();
        aborted.join();
        normal.join();
    }
    assert(acquired.load(std::memory_order_relaxed) == 1);
    assert(gate.waiting() == 0);
    ::close(fd);
}

void test_gate_shutdown() {
    xe2::GpuRequestGate gate;
    const int fd = test_fd();
    auto never_stop = [] { return false; };
    std::atomic<bool> waiter_done{false};
    {
        xe2::GpuRequestGate::Lease active(gate, true, fd, never_stop);
        assert(active.allowed);
        std::thread waiter([&] {
            xe2::GpuRequestGate::Lease lease(gate, true, fd, never_stop);
            assert(!lease.allowed);
            waiter_done.store(true, std::memory_order_relaxed);
        });
        wait_waiting(gate, 1);
        gate.shutdown();
        waiter.join();
        assert(waiter_done.load(std::memory_order_relaxed));
    }
    assert(gate.waiting() == 0);
    xe2::GpuRequestGate::Lease serialized(gate, true, fd, never_stop);
    assert(!serialized.allowed);
    xe2::GpuRequestGate::Lease bypass(gate, false, fd, never_stop);
    assert(!bypass.allowed);
    ::close(fd);
}


void test_serve_signal_lifecycle() {
    xe2::serve_stop.store(0, std::memory_order_relaxed);
    xe2::install_serve_signals();
    std::raise(SIGINT);
    assert(xe2::serve_stop.load(std::memory_order_relaxed) != 0);
    xe2::serve_stop.store(0, std::memory_order_relaxed);
    xe2::install_serve_signals();
    std::raise(SIGTERM);
    assert(xe2::serve_stop.load(std::memory_order_relaxed) != 0);
    xe2::serve_stop.store(0, std::memory_order_relaxed);
}

} // namespace

int main() {
    test_serve_signal_lifecycle();
    std::puts("PASS: SIGINT and SIGTERM set and reset the shared serve stop flag");
    test_pin_budget();
    std::puts("PASS: host pin budget enforces total/current headroom, concurrency, and refusal rollback");
    test_gate_strict_fifo();
    std::puts("PASS: GPU request gate is strict FIFO and non-serialized requests bypass it");
    test_gate_aborted_waiter_advances();
    std::puts("PASS: aborted FIFO waiter advances the next ticket without dangling state");
    test_gate_shutdown();
    std::puts("PASS: GPU request gate shutdown wakes waiters and refuses new leases");
    return 0;
}
