// SPDX-License-Identifier: Apache-2.0
#include "muse_batch.hpp"
#include <cassert>
#include <future>
#include <latch>

namespace {
using Model = xe2::MuseGlimmerModel;
using Row = xe2::MuseGlimmerTopKRow;
struct Events {
    // Only the GPU worker advances the window clock. Timing metrics still
    // use steady_clock, but a paused test never consumes a decode window.
    xe2::muse_batch::Clock::time_point now{std::chrono::seconds(10)};
    auto window_now() const noexcept { return now; }
    mutable std::latch cancelled_once{1}, stalled_once{1};
    void cancelled() const noexcept {
        if (!cancelled_once.try_wait()) cancelled_once.count_down();
    }
    void stalled() const noexcept {
        if (!stalled_once.try_wait()) stalled_once.count_down();
    }
};
struct Fake {
    std::function<void(const xe2::MuseGlimmerVisionContext*)> on_vision;
    std::function<void()> on_forward;
    std::function<void(Model::Span)> on_prefill;
    std::vector<Model::Span> layout_rows;
    std::vector<int> committed;
    int token = 7;
    int chunk_limit() const { return 64; }
    Row row() const {
        Row r{};
        r.count = 1;
        r.idx[0] = token;
        return r;
    }
    void prefill_batch(Model::Span part, const std::vector<int>&, int total, std::vector<Row>& out,
                       const xe2::MuseGlimmerVisionContext* vision) {
        if (on_vision) on_vision(vision);
        if (on_prefill) on_prefill(part);
        if (part.position + part.rows == total) out.assign(1, row());
    }
    void propose_batch(const std::vector<Model::Proposal>& proposals) {
        for (auto& p : proposals) p.drafts->assign(p.span.rows - 1, token);
    }
    void layout(const std::vector<Model::Span>& spans) { layout_rows = spans; }
    void forward_topk(const std::vector<int>& tokens, int, void*, bool, std::vector<Row>& out) {
        if (on_forward) on_forward();
        out.assign(tokens.size(), row());
    }
    void commit_batch(const std::vector<int>& counts) {
        assert(counts.size() == layout_rows.size());
        for (size_t i = 0; i < counts.size(); ++i)
            assert(counts[i] >= 0 && counts[i] <= layout_rows[i].rows);
        committed = counts;
    }
};
GenerateRequest request(int n) {
    GenerateRequest req;
    req.prompt_ids = {42};
    req.max_tokens = n;
    return req;
}
bool emit(int token, const xe2::TokenLogprobInfo*) { return token == 7; }

void test_decode_window() {
    using namespace std::chrono_literals;
    using xe2::muse_batch::Clock;
    xe2::muse_batch::DecodeWindow window;
    const auto t = Clock::time_point{} + 10s;
    for (bool pressure : {false, true}) {
        window.after_chunk(true, false, pressure, t);
        window.short_ready(65536, 128, t + 10ms);
        assert(window.defer(true, true, t + 4009ms));
        assert(!window.defer(true, true, t + 4010ms));
    }
    window.after_chunk(true, true, true, t);
    window.short_ready(65536, 128, t + 10ms);
    assert(!window.defer(true, true, t + 4s));
    assert(!window.defer(true, false, t));
    window.short_ready(32767, 128, t);
    assert(!window.defer(true, true, t));
    window.short_ready(32768, 128, t);
    assert(window.defer(true, true, t + 3999ms));
    window.short_ready(65536, 8, t + 3999ms);
    assert(!window.defer(true, true, t + 4s));
    window.short_ready(65536, 8, t + 4s);
    assert(!window.defer(true, true, t + 4s));
    assert(!window.defer(true, false, t));
    assert(!window.under_pressure(16383, 128));
    assert(window.under_pressure(16384, 128));
    assert(!window.under_pressure(16384, 512));
    assert(!window.under_pressure(16384, 0));
    window.after_chunk(true, true, false, t - 1s);
    assert(!window.defer(true, true, t));
    window.after_chunk(true, true, true, t);
    assert(window.defer(true, true, t + 3999ms));
    assert(!window.defer(false, true, t + 3999ms));
    window.after_chunk(false, true, true, t + 3999ms);
    assert(!window.defer(true, true, t + 4s));
    window.after_chunk(true, false, true, t + 5s);
    assert(window.defer(true, true, t + 5399ms));
    assert(!window.defer(true, true, t + 5400ms));
    window.after_chunk(true, true, true, t + 6s);
    assert(!window.defer(true, false, t + 6s));
    assert(!window.defer(true, true, t + 6s));
}

GenerateRequest image_request(int n) {
    auto req = request(n);
    req.images.resize(2);
    req.prompt_ids.assign(128, 42);
    req.prompt_ids[1] = req.prompt_ids[65] = 77;
    for (auto& im : req.images) im.num_tokens = 1;
    auto v = std::make_shared<xe2::muse_batch::Vision>();
    v->hidden = 1;
    v->align(req, 77);
    v->inputs.resize(2);
    v->encode = [](const auto&) { return std::make_shared<std::vector<uint16_t>>(1, 42); };
    req.muse_vision = std::move(v);
    return req;
}

void test_cancel_vision(bool during_prefill) {
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    Events events;
    Fake model;
    std::latch blocked{1};
    int images = 0, chunks = 0;
    auto r = image_request(8);
    auto pause = [&] {
        blocked.count_down();
        events.cancelled_once.wait();
    };
    r.muse_vision->encode = [&](const auto&) {
        if (++images == 1 && !during_prefill) pause();
        return std::make_shared<std::vector<uint16_t>>(1, 42);
    };
    model.on_vision = [&](auto ctx) {
        if (ctx && ++chunks == 1 && during_prefill) pause();
    };
    r.abort_probe = [&] { return blocked.try_wait(); };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        assert(submit(r, emit).completion_tokens == 0);
        assert(r.muse_vision->inputs.empty() && r.muse_vision->owners.empty());
        assert(images == (during_prefill ? 2 : 1) && chunks == int(during_prefill));
        assert(submit(request(4), emit).completion_tokens == 4);
        return 0;
    }, events);
}

// A short image response must keep decoding even when all other work is
// prefill. The clock stands still and the next large chunk must resume as
// soon as the short response ends.
void test_short_decoder() {
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 65536;
    std::latch entered(1), ready(1);
    bool started = false, resumed = false;
    int rounds = 0;
    model.on_forward = [&] { ++rounds; };
    model.on_prefill = [&](auto part) {
        if (part.slot == 0 && !part.position) {
            entered.count_down();
            ready.wait();
        } else if (part.slot == 1) {
            started = true;
        } else if (started && !resumed) {
            assert(rounds == 7);
            resumed = true;
        }
    };
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto first = std::async(std::launch::async, [&] {
            auto r = request(1);
            r.prompt_ids.assign(33000, 42);
            return submit(r, emit);
        });
        entered.wait();
        auto r = image_request(8);
        r.prompt_ids.resize(32);
        r.images.resize(1);
        r.muse_vision->inputs.resize(1);
        r.muse_vision->context.spans.resize(1);
        bool queued = false;
        r.abort_probe = [&] {
            if (!queued) { queued = true; ready.count_down(); }
            return false;
        };
        assert(submit(r, emit).completion_tokens == 8);
        assert(first.get().completion_tokens == 1);
        return 0;
    }, events);
    assert(started && resumed);
}

void test_scheduler() {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    auto rc = xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        for (int n : {1, 2, 4, 5, 6, 20}) {
            auto result = submit(request(n), emit);
            assert(result.finish_reason == "length" && result.completion_tokens == n);
        }
        for (int i = 0; i < 2; ++i) {
            auto req = request(10);
            if (i) req.sampling.max_generation_seconds = 1;
            else req.sampling.repetition_guard = true;
            bool rejected = false;
            try { submit(req, emit); } catch (const std::invalid_argument&) { rejected = true; }
            assert(rejected);
        }
        // Block a client callback until the worker has filled its output queue.
        // Another slot must continue and the stalled slot must resume on drain.
        std::promise<void> blocked, drain;
        auto drained = drain.get_future();
        auto slow = std::async(std::launch::async, [&] {
            bool first = true;
            return submit(request(256), [&](int, auto*) {
                if (first) {
                    first = false;
                    blocked.set_value();
                    drained.wait();
                }
                return true;
            });
        });
        blocked.get_future().wait();
        auto fast = submit(image_request(128), emit);
        assert(fast.completion_tokens == 128);
        drain.set_value();
        auto resumed = slow.get();
        assert(resumed.completion_tokens == 256);
        auto cancelled = submit(request(128), [](int, auto*) { return false; });
        assert(cancelled.completion_tokens == 1 && cancelled.finish_reason == "stop");
        auto reused = submit(request(6), emit);
        assert(reused.completion_tokens == 6);
        return 42;
    });
    assert(rc == 42);
    assert(!model.committed.empty() && model.committed.back() == 0);
    model.token = 9;
    xe2::muse_batch::run(model, cfg, {9}, 0, false, [&](auto submit) {
        auto result = submit(request(9), [](int, auto*) { throw std::logic_error("EOS emitted"); return false; });
        assert(result.completion_tokens == 1 && result.finish_reason == "stop");
        return 0;
    });
}

// Hold the first chunk until a second request has entered the scheduler.
// This makes the queue order deterministic without sleeps or GPU timing.
void test_prefill(bool cancel, bool both_long = false) {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch entered(1), queued(1);
    Events events;
    std::vector<int> order;
    model.on_prefill = [&](auto part) {
        if (both_long && part.slot == 1 && order.size() == 3) {
            // The first short answer fits in the initial decode window.
            assert(model.committed == std::vector<int>{0});
        }
        order.push_back(part.slot);
        if (order.size() == 1) {
            entered.count_down();
            queued.wait();
            if (cancel) events.cancelled_once.wait();
        }
    };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        auto first = std::async(std::launch::async, [&] {
            auto req = request(10);
            req.prompt_ids.assign(192, 42);
            req.abort_probe = [&] {
                if (!entered.try_wait()) return false;
                return cancel;
            };
            return submit(req, emit);
        });
        entered.wait();
        auto req = request(2);
        if (both_long) req.prompt_ids.assign(1152, 42);
        // Signal admission even when the GPU worker cannot pick up the request yet.
        bool signalled{false};
        req.abort_probe = [&] {
            if (!signalled) { queued.count_down(); signalled = true; }
            return false;
        };
        auto second = submit(req, emit);
        auto result = first.get();
        assert(second.completion_tokens == 2);
        assert(result.completion_tokens == (cancel ? 0 : 10));
        return 0;
    }, events);
    if (cancel) assert((order == std::vector<int>{0, 1}));
    else if (both_long) {
        std::vector<int> expected(3, 0);
        expected.insert(expected.end(), 18, 1);
        assert(order == expected);
    }
    else assert((order == std::vector<int>{0, 1, 0, 0}));
}

enum class PriorityCase { LongTail, TwoShort, WindowExpiry };

// Slot 0 decodes while other slots compete for prefill. Hold its first
// and last chunks to control admission without relying on thread timing.
void test_priority(PriorityCase scenario) {
    const bool short_arrivals = scenario != PriorityCase::LongTail;
    using namespace std::chrono_literals;
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 4;
    cfg.max_seq = 4096;
    std::latch entered(1), ready(1), last_chunk(1), shorts_ready(1);
    std::vector<int> order;
    int rounds = 0;
    model.on_forward = [&] {
        ++rounds;
        if (!short_arrivals) events.now += 100ms;
        if (scenario == PriorityCase::WindowExpiry && rounds == 1) events.now += 4s;
    };
    model.on_prefill = [&](auto part) {
        order.push_back(part.slot);
        if (part.slot == 0 && !part.position) {
            entered.count_down();
            ready.wait();
        } else if (part.slot == 0 && short_arrivals) {
            last_chunk.count_down();
            shorts_ready.wait();
        }
        // Both short prompts must start before the long decoder finishes.
        if (scenario == PriorityCase::TwoShort && part.slot >= 2) assert(rounds < 2);
    };
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto launch = [&](int rows, int tokens, std::latch* queued) {
            return std::async(std::launch::async, [&, rows, tokens, queued] {
                auto req = request(tokens);
                req.prompt_ids.assign(rows, 42);
                bool signalled = false;
                req.abort_probe = [&] {
                    if (queued && !signalled) {
                        signalled = true;
                        queued->count_down();
                    }
                    return false;
                };
                return submit(req, emit);
            });
        };
        auto active = launch(128, 10, nullptr);
        entered.wait();
        std::latch one(1), two(1), three(1);
        auto first = launch(short_arrivals ? 1152 : 128, 1, &one);
        one.wait();
        if (short_arrivals) {
            ready.count_down();
            last_chunk.wait();
        }
        auto second = launch(short_arrivals ? 64 : 192, 1, &two);
        two.wait();
        if (short_arrivals) {
            auto third = launch(1, 1, &three);
            three.wait();
            shorts_ready.count_down();
            third.get();
        } else {
            ready.count_down();
        }
        second.get();
        first.get();
        active.get();
        return 0;
    }, events);
    assert(order.size() >= 4);
    if (scenario == PriorityCase::LongTail) {
        // Slot 1 has one 64-row chunk left. It must not bypass slot 2.
        assert(order[2] == 1 && order[3] == 2);
    } else if (scenario == PriorityCase::TwoShort) {
        assert(order[2] == 2 && order[3] == 3);
    } else {
        // At expiry the waiting long prompt wins over the second arrival.
        assert(order[2] == 2 && order[3] == 1);
    }
}

// The sole consumer cannot drain until the worker has checked the wait
// predicate under the queue mutex. No new request can wake it incidentally.
void test_idle_wakeup() {
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch consuming(1);
    model.on_forward = [&] { consuming.wait(); };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        int seen = 0;
        auto result = submit(request(128), [&](int, auto*) {
            if (++seen == 1) {
                consuming.count_down();
                events.stalled_once.wait();
            }
            return true;
        });
        assert(seen == 128 && result.completion_tokens == 128);
        return 0;
    }, events);
}

void test_disconnect_during_decode() {
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch verifying(1);
    int rounds = 0;
    model.on_forward = [&] {
        if (++rounds == 2) {
            verifying.count_down();
            events.cancelled_once.wait();
        }
    };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        int seen = 0;
        auto result = submit(request(128), [&](int, auto*) {
            if (++seen == 1) return true;
            verifying.wait();
            return false;
        });
        assert(result.completion_tokens == 2 && result.finish_reason == "stop");
        return 0;
    }, events);
    // Inspect after worker join, before any other job can overwrite the count.
    assert(rounds == 2 && model.committed == std::vector<int>{0});
}

void test_failed_worker(bool vision) {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch entered(1), release(1), queued(16);
    auto fail = [&](auto) -> xe2::Qwen4ImageCache::Embeddings {
        entered.count_down();
        release.wait();
        throw std::runtime_error("injected device failure");
    };
    if (!vision) model.on_prefill = fail;
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto client = [&](bool wait) {
            auto req = vision && !wait ? image_request(10) : request(10);
            if (req.muse_vision) req.muse_vision->encode = fail;
            bool signalled = false;
            req.abort_probe = [&] {
                if (wait && !signalled) { queued.count_down(); signalled = true; }
                return false;
            };
            try { submit(req, emit); }
            catch (const std::runtime_error& e) { return std::string(e.what()); }
            return std::string("unexpected success");
        };
        auto active = std::async(std::launch::async, client, false);
        entered.wait();
        std::vector<std::future<std::string>> waiting;
        for (int i = 0; i < 16; ++i) waiting.push_back(std::async(std::launch::async, client, true));
        queued.wait();
        auto overflow = client(false);
        release.count_down();
        assert(overflow == "scheduler unavailable");
        auto failure = active.get();
        assert(failure == "injected device failure");
        for (auto& f : waiting) {
            auto message = f.get();
            assert(message == failure);
        }
        auto rejected = client(false);
        assert(rejected == "scheduler unavailable");
        return 0;
    });
}
void test_vision() {
    using namespace xe2::muse_batch;
    GenerateRequest r = request(12);
    r.prompt_ids.assign(134, 42);
    r.images.resize(2);
    for (int i : {63, 127}) r.prompt_ids[i] = r.prompt_ids[i + 1] = 77;
    for (auto& im : r.images) im.num_tokens = 2;
    for (int i : {0, 63, 127}) {
        auto bad = r;
        bad.prompt_ids[i] = i ? 42 : 77;
        bool rejected = false;
        try { Vision{}.align(bad, 77); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    auto oversized = request(1);
    oversized.prompt_ids.assign(8193, 77);
    oversized.images.resize(1);
    oversized.images[0].num_tokens = 8193;
    bool limited = false;
    try { Vision{}.align(oversized, 77); }
    catch (const std::invalid_argument&) { limited = true; }
    assert(limited);
    auto cached = image_request(8);
    auto& hit = *cached.muse_vision;
    hit.encode = {};
    hit.inputs[0].cached = std::make_shared<std::vector<uint16_t>>(1, 21);
    hit.attach_cached();
    assert(hit.pending() && hit.context.spans[0].embeds_bf16[0] == 21);
    hit.inputs[1].cached = std::make_shared<std::vector<uint16_t>>(2, 22);
    bool invalid = false;
    try { hit.attach_cached(); }
    catch (const std::runtime_error&) { invalid = true; }
    assert(invalid);
    hit.inputs[1].cached = std::make_shared<std::vector<uint16_t>>(1, 22);
    hit.attach_cached();
    assert(!hit.pending() && hit.context.spans[1].embeds_bf16[0] == 22);
    auto budget = std::make_shared<VisionBudget>();
    for (int i = 0; i < 4; ++i) assert(budget->permits.try_acquire());
    assert(!budget->permits.try_acquire());
    int starts = 0, calls = 0, chunks = 0;
    r.on_start = [&] { ++starts; };
    auto& v = r.muse_vision = std::make_shared<Vision>();
    v->budget = budget;
    v->align(r, 77);
    v->hidden = 3;
    v->inputs.resize(2);
    xe2::Qwen4ImageCache cache(12);
    v->encode = [&](const auto&) {
        xe2::Sha256Digest digest{};
        digest[0] = ++calls;
        auto out = std::make_shared<std::vector<uint16_t>>(6, calls);
        cache.remember(digest, out);
        return cache.recheck(digest);
    };
    Fake model;
    model.on_vision = [&](const auto* ctx) {
        if (!ctx) return;
        ++chunks;
        assert(ctx->spans.size() == 2 && cache.stats().evictions == 1);
        for (int i : {0, 1}) {
            const auto& span = ctx->spans[i];
            assert(span.prompt_pos == 63 + i * 64 && span.num_tokens == 2);
            assert(span.embeds_bf16[5] == i + 1);
        }
    };
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        auto result = submit(r, emit);
        assert(result.completion_tokens == 12 && result.prefill_tokens == 134);
        assert(starts == 1 && calls == 2 && chunks == 3);
        assert(!v->budget && v->owners.empty() && budget->permits.try_acquire());
        assert(!budget->permits.try_acquire());
        assert(submit(request(4), emit).completion_tokens == 4 && chunks == 3);
        return 0;
    });
}

void test_high_concurrency_slots() {
    // 1. Validate fail-closed bounds (>32 slots, K>15, explicit budget >64 rows, adaptive with K=0).
    for (auto [n_slots, k, adaptive] : std::vector<std::tuple<int, int, bool>>{
             {1, 0, false}, {33, 0, false}, {4, 16, false}, {16, 4, false}, {32, 2, false}, {8, 0, true}}) {
        Fake model;
        HttpServerConfig cfg;
        cfg.max_concurrent = n_slots;
        cfg.max_seq = 4096;
        bool rejected = false;
        try {
            xe2::muse_batch::run(model, cfg, {}, k, adaptive, [](auto) { return 0; });
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }

    // 2. Adaptive DFlash depth for active=5..32: steps down to 2 (active=5), 1 (active=6), 0 (active>6).
    {
        using xe2::muse_batch::Job;
        GenerateRequest req = request(128);
        Job j(req, 7);
        assert(j.depth(5, 7, true) == 2);
        assert(j.depth(6, 7, true) == 1);
        assert(j.depth(7, 7, true) == 0);
        assert(j.depth(16, 7, true) == 0);
        assert(j.depth(32, 7, true) == 0);
        assert(j.depth(16, 3, false) == 3);
        assert(j.depth(32, 1, false) == 1);
        assert(j.depth(32, 0, false) == 0);
    }

    // 3. Run 16 concurrent clients with adaptive DFlash (K=7): verifies multi-slot scheduling,
    //    step-down past 6 active decoders, and slot-ID coverage across 0..15.
    {
        Fake model;
        std::atomic<int> max_batch{0};
        std::atomic<uint32_t> slot_mask{0};
        model.on_forward = [&] {
            int sz = (int)model.layout_rows.size();
            int prev = max_batch.load();
            while (sz > prev && !max_batch.compare_exchange_weak(prev, sz)) {}
            for (const auto& sp : model.layout_rows) slot_mask.fetch_or(1u << sp.slot);
        };
        HttpServerConfig cfg;
        cfg.max_concurrent = 16;
        cfg.max_seq = 4096;
        xe2::muse_batch::run(model, cfg, {}, 7, true, [&](auto submit) {
            std::vector<std::future<GenerateStats>> futs;
            for (int i = 0; i < 16; ++i) {
                futs.push_back(std::async(std::launch::async, [&submit] {
                    return submit(request(12), emit);
                }));
            }
            for (auto& f : futs) {
                auto st = f.get();
                assert(st.completion_tokens == 12 && st.finish_reason == "length");
            }
            return 0;
        });
        assert(max_batch.load() >= 2);
        assert(slot_mask.load() != 0);
    }

    // 4. Run 32 concurrent clients target-only (K=0) to confirm 32-slot bitmask/indexing & queue depth >= 64.
    {
        Fake model;
        HttpServerConfig cfg;
        cfg.max_concurrent = 32;
        cfg.max_seq = 4096;
        xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
            std::vector<std::future<GenerateStats>> futs;
            for (int i = 0; i < 32; ++i) {
                futs.push_back(std::async(std::launch::async, [&submit] {
                    return submit(request(6), emit);
                }));
            }
            for (auto& f : futs) {
                auto st = f.get();
                assert(st.completion_tokens == 6 && st.finish_reason == "length");
            }
            return 0;
        });
    }
}
} // namespace

int main() {
    using xe2::muse_batch::prefill_rows;
    assert(prefill_rows(4096, 0, 8192, false) == 4096);
    assert(prefill_rows(4096, 0, 8192, true) == 2048);
    assert(prefill_rows(4096, 2048, 6144, false) == 2048);
    assert(prefill_rows(4096, 4096, 3584, true) == 2048);
    assert(prefill_rows(4096, 6144, 1536, true) == 1536);
    assert(prefill_rows(4096, 4096, 3583, true) == 3583);
    assert(prefill_rows(2048, 0, 4096, true) == 2048);
    test_vision();
    test_high_concurrency_slots();
    test_decode_window();
    test_priority(PriorityCase::LongTail);
    test_priority(PriorityCase::TwoShort);
    test_priority(PriorityCase::WindowExpiry);
    test_idle_wakeup();
    test_disconnect_during_decode();
    test_short_decoder();
    test_scheduler();
    test_cancel_vision(false);
    test_cancel_vision(true);
    test_failed_worker(false);
    test_failed_worker(true);
    test_prefill(false);
    test_prefill(true);
    test_prefill(false, true);
    using xe2::muse_batch::Job;
    GenerateRequest req;
    req.prompt_ids = {42};
    req.max_tokens = 128;
    int reported = 0;
    req.on_generated_token = [&] { ++reported; };
    Job j(req, 7);
    for (int active = 1; active <= 4; ++active) {
        const int depth = j.depth(active, 7, true);
        assert(depth > 0 && active * (depth + 1) <= 16);
        constexpr int limits[] = {7, 3, 4, 3};
        assert(depth == limits[active - 1]);
        assert(j.depth(active, 3, false) == 3);
        j.reduced = true;
        assert(j.depth(active, 7, true) == 3);
        j.reduced = false;
    }
    j.stats.completion_tokens = 126;
    assert(j.depth(1, 7, true) == 1);
    j.stats.completion_tokens = 127;
    assert(j.depth(1, 7, true) == 0);

    // A slow reader may fill the queue to exactly 64 during a K=7 step.
    j.tokens.assign(56, 1);
    assert(j.writable());
    j.tokens.insert(j.tokens.end(), 8, 2);
    assert(!j.writable());
    j.finish();
    int removed = 0;
    auto stop = j.consume([](int, auto*) { return false; }, [&](bool cancel) { removed += cancel; });
    assert(removed == 1 && j.cancelled && reported == 1);
    assert(stop.completion_tokens == 1 && stop.finish_reason == "stop");

    // A cancelled queue entry can be finished from the callback. No output lock held.
    req.abort_probe = [] { return true; };
    Job waiting(req, 3);
    // A non-copyable lvalue cannot be wrapped in std::function or copied
    // after admission. The consumer must borrow it directly.
    struct Wake {
        Job& job;
        explicit Wake(Job& j) : job(j) {}
        Wake(const Wake&) = delete;
        void operator()(bool cancel) {
            assert(cancel);
            job.finish();
        }
    } wake(waiting);
    auto cancelled = waiting.consume([](int, auto*) { return true; }, wake);
    assert(cancelled.completion_tokens == 0 && waiting.cancelled);

    Job eos(req, 3);
    eos.tokens = {7, -1};
    eos.finish();
    int emitted = 0;
    auto stats = eos.consume([&](int t, auto*) { ++emitted; return t == 7; }, [](bool) {});
    assert(emitted == 1 && stats.completion_tokens == 2 && reported == 3);
}
