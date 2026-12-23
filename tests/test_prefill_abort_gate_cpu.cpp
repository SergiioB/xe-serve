// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only validation of the prefill abort gate (#266): the event protocol it drives on the runtime.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_prefill_abort_gate_cpu.cpp -o /tmp/test_prefill_abort_gate_cpu
//   /tmp/test_prefill_abort_gate_cpu
#include "prefill_abort_gate.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const std::string& name) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else {
        std::printf("[FAIL] %s\n", name.c_str());
        ++failures;
    }
}

// Models an in-order command list: a barrier queued behind chunk i signals its event once chunk i has run.
// The fake runs the GPU exactly as far as the host waits, which is the earliest a real one can be.
struct FakeRuntime {
    enum State { Idle, Queued, Signalled };
    bool create_ok = true;
    bool sync_throws = false;
    State ev[2] = {Idle, Idle};
    int ev_chunk[2] = {-1, -1}; // chunk whose barrier refers to the event
    int chunks_queued = 0;      // set by the test loop
    int chunks_done = 0;
    int creates = 0, destroys = 0, syncs = 0, barriers = 0, waits = 0, resets = 0;
    bool protocol_ok = true;
    bool destroyed_while_queued = false;

    bool create_host_event_pair(int& pool, int& e0, int& e1) {
        ++creates;
        if (!create_ok) return false;
        pool = 7; e0 = 0; e1 = 1;
        return true;
    }
    void destroy_host_event_pair(int& pool, int& e0, int& e1) noexcept {
        ++destroys;
        if (ev[0] == Queued || ev[1] == Queued) destroyed_while_queued = true;
        pool = 0; e0 = -1; e1 = -1;
    }
    void sync() {
        ++syncs;
        if (sync_throws) throw std::runtime_error("device lost");
        chunks_done = chunks_queued;
        for (int i = 0; i < 2; ++i) if (ev[i] == Queued) ev[i] = Signalled;
    }
    void ccs_barrier_signal(int e) {
        ++barriers;
        if (ev[e] != Idle) protocol_ok = false; // a pending or unreset event must not be queued again
        ev[e] = Queued;
        ev_chunk[e] = chunks_queued - 1;
    }
    void event_host_sync(int e) {
        ++waits;
        if (ev[e] != Queued) protocol_ok = false; // waiting on an event nothing will signal would hang
        ev[e] = Signalled;
        chunks_done = ev_chunk[e] + 1;
    }
    void event_host_reset(int e) {
        ++resets;
        if (ev[e] != Signalled) protocol_ok = false; // reset only once no queued command refers to it
        ev[e] = Idle;
    }
};

using Gate = xe2::PrefillAbortGate<FakeRuntime, int, int>;

} // namespace

int main() {
    {
        FakeRuntime rt;
        {
            Gate gate(rt, /*has_probe=*/false);
            for (int i = 0; i < 64; ++i) {
                ++rt.chunks_queued;
                gate.chunk_queued();
            }
        }
        check(rt.creates + rt.destroys + rt.syncs + rt.barriers + rt.waits + rt.resets == 0,
              "no probe (CLI): the runtime is never touched");
    }
    {
        FakeRuntime rt;
        int max_ahead = 0;
        bool second_poll_saw_progress = false;
        {
            Gate gate(rt, true);
            for (int i = 0; i < 257; ++i) {
                ++rt.chunks_queued;
                gate.chunk_queued();
                // The abort probe is polled here.
                const int ahead = rt.chunks_queued - rt.chunks_done;
                if (ahead > max_ahead) max_ahead = ahead;
                if (i == 1) second_poll_saw_progress = (rt.chunks_done == 1);
            }
            check(rt.protocol_ok, "every event is queued, waited for and reset in order");
            check(rt.barriers == 257 && rt.waits == 256 && rt.resets == 256, "one barrier per chunk, one wait per earlier chunk");
            check(second_poll_saw_progress, "the poll after the second chunk sees the first one finished");
            check(max_ahead == 1, "a poll is never more than the newest chunk ahead of the GPU");
            check(rt.syncs == 0, "the queue is never drained while the loop runs");
        }
        check(rt.syncs == 1 && rt.destroys == 1 && !rt.destroyed_while_queued,
              "the last barrier is drained before its event is destroyed");
    }
    {
        FakeRuntime rt;
        rt.create_ok = false;
        {
            Gate gate(rt, true);
            for (int i = 0; i < 5; ++i) {
                ++rt.chunks_queued;
                gate.chunk_queued();
            }
            check(rt.syncs == 5 && rt.chunks_done == 5, "without events the gate waits for the queue instead");
            check(rt.barriers + rt.waits + rt.resets == 0, "without events no event call is made");
        }
        check(rt.destroys == 0, "nothing to destroy when the events were never created");
    }
    {
        FakeRuntime rt;
        {
            Gate gate(rt, true);
            ++rt.chunks_queued;
            gate.chunk_queued();
            rt.sync_throws = true;
        }
        check(rt.destroys == 1, "a failing drain in the destructor does not escape and the events are released");
    }
    {
        FakeRuntime rt;
        { Gate gate(rt, true); }
        check(rt.creates == 1 && rt.destroys == 1 && rt.barriers == 0, "a prompt of one chunk queues no barrier");
    }

    if (failures) {
        std::printf("%d FAILED\n", failures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
