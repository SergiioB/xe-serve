// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

namespace xe2 {

// Keeps the abort poll of a prefill loop honest while the host stays queued ahead of the GPU.
//
// A chunk forward that skips its output only queues work, so the host loop runs far ahead of the GPU: it
// passes the poll in front of every chunk within milliseconds, and a server stop or a dropped client is
// then noticed only after the whole prompt has been prefilled (#266). Waiting for the whole queue before
// each poll would fix that, but the GPU would idle while the host prepares the next chunk. The gate queues
// a barrier behind every chunk instead and waits for the barrier of the chunk before it: the GPU always
// has the newest chunk to run, and a poll is at most two chunks ahead of what has finished.
//
// Without a probe (CLI) the gate does nothing. If the events cannot be created it waits for the queue.
// `Runtime` is L0Runtime (see L0PrefillAbortGate); the template keeps this header free of Level Zero so
// the cadence has a CPU test.
template <class Runtime, class Pool, class Event>
class PrefillAbortGate {
public:
    PrefillAbortGate(Runtime& rt, bool has_probe) : rt_(rt), active_(has_probe) {
        if (active_) events_ = rt_.create_host_event_pair(pool_, ev_[0], ev_[1]);
    }
    PrefillAbortGate(const PrefillAbortGate&) = delete;
    PrefillAbortGate& operator=(const PrefillAbortGate&) = delete;
    ~PrefillAbortGate() {
        if (!events_) return;
        // A barrier that is still queued refers to its event: drain before the events go away.
        try {
            rt_.sync();
        } catch (...) {
        }
        rt_.destroy_host_event_pair(pool_, ev_[0], ev_[1]);
    }

    // Call after a chunk has been queued and before the abort probe is polled.
    void chunk_queued() {
        if (!active_) return;
        if (!events_) {
            rt_.sync();
            return;
        }
        const int cur = queued_ & 1, prev = cur ^ 1;
        rt_.ccs_barrier_signal(ev_[cur]);
        if (queued_ > 0) {
            rt_.event_host_sync(ev_[prev]);  // the chunk before this one has finished
            rt_.event_host_reset(ev_[prev]); // signalled and no longer referenced: free for the next chunk
        }
        ++queued_;
    }

private:
    Runtime& rt_;
    bool active_;
    bool events_ = false;
    Pool pool_{};
    Event ev_[2]{};
    int queued_ = 0;
};

} // namespace xe2
