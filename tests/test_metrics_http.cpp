// GPU-free HTTP test for GET /metrics against a fake generation backend.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -pthread tests/test_metrics_http.cpp src/http_server.cpp src/tokenizer.cpp -o /tmp/test_metrics_http
//   /tmp/test_metrics_http
//
#include "http_server.hpp"
#include "tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

// ---------------------------------------------------------------- HTTP client

struct HttpResp {
    int status = 0;
    std::string headers;
    std::string body;
};

static HttpResp http_req(int port, const std::string& request) {
    HttpResp r;
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return r;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, (sockaddr*)&addr, sizeof(addr)) < 0) { ::close(fd); return r; }
    timeval timeout{5, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    for (size_t sent = 0; sent < request.size();) {
        ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) { ::close(fd); return r; }
        sent += static_cast<size_t>(n);
    }
    std::string raw;
    char buf[8192];
    for (;;) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
        if (raw.size() > (4 << 20)) break;
    }
    ::close(fd);
    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return r;
    r.headers = raw.substr(0, hdr_end);
    r.body = raw.substr(hdr_end + 4);
    size_t sp1 = r.headers.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : r.headers.find(' ', sp1 + 1);
    if (sp1 != std::string::npos && sp2 != std::string::npos)
        r.status = std::atoi(r.headers.substr(sp1 + 1, sp2 - sp1 - 1).c_str());
    return r;
}

static HttpResp get_health(int port) {
    return http_req(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
}

static HttpResp get_metrics(int port) {
    return http_req(port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
}

static HttpResp post_completion(int port, const std::string& prompt, int max_tokens, bool stream = false) {
    std::string body = "{\"model\":\"test\",\"prompt\":\"" + prompt +
                       "\",\"max_tokens\":" + std::to_string(max_tokens) +
                       ",\"stream\":" + (stream ? "true" : "false") + "}";
    std::string req = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                      "\r\nConnection: close\r\n\r\n" + body;
    return http_req(port, req);
}

// ------------------------------------------------------------- metrics parser

static bool has_metric(const std::string& text, const std::string& name, const std::string& type) {
    return text.find("# TYPE " + name + " " + type + "\n") != std::string::npos;
}

static double metric_value(const std::string& text, const std::string& name) {
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind(name + " ", 0) == 0) return std::atof(line.c_str() + name.size() + 1);
    }
    return std::numeric_limits<double>::quiet_NaN();
}

static bool nearly(double a, double b) { return std::fabs(a - b) < 1e-9; }

template <typename P>
static bool wait_for(P pred, int timeout_ms = 5000) {
    auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        if (pred()) return true;
        if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() >= timeout_ms)
            return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

// Minimal tokenizer: single-char printable-ASCII vocab (JSON-significant chars skipped). Every ASCII
// char maps to its own byte-level token, so encode() needs no BPE merges at all.
static bool write_test_tokenizer(const std::string& dir) {
    std::string j = "{\"model\":{\"vocab\":{";
    bool first = true;
    for (int c = 33; c <= 126; ++c) {
        if (c == '"' || c == '\\') continue;
        if (!first) j += ",";
        first = false;
        j += std::string("\"") + (char)c + "\":" + std::to_string(c);
    }
    j += "}}}";
    std::ofstream ofs(dir + "/tokenizer.json", std::ios::binary);
    if (!ofs) return false;
    ofs << j;
    return (bool)ofs;
}

int main() {
    namespace fs = std::filesystem;
    const int port_m = 18391;   // server with --metrics
    const int port_off = 18392; // server without --metrics
    const int port_batch = 18393; // server with a scheduler queue

    fs::path tdir = fs::temp_directory_path() / ("xe_serve_metrics_test_" + std::to_string((long)::getpid()));
    fs::create_directories(tdir);
    if (!write_test_tokenizer(tdir.string())) {
        std::fprintf(stderr, "cannot write test tokenizer to %s\n", tdir.string().c_str());
        return 1;
    }
    Tokenizer tok;
    if (!tok.load(tdir.string())) {
        std::fprintf(stderr, "test tokenizer failed to load\n");
        return 1;
    }
    const int n1 = (int)tok.encode("hi").size();
    const int n2 = (int)tok.encode("abcdefgh").size();
    check(n1 == 2 && n2 == 8, "test tokenizer encodes 'hi'->2 and 'abcdefgh'->8 tokens");
    if (g_fail) return 1;

    // ---- fake backend -------------------------------------------------------
    struct FakeSpec { int cached; int completion; double prefill_ms; double decode_ms; int drafted; int accepted; };
    const FakeSpec specs[] = {
        {0, 5, 100.0, 50.0, 3, 2}, // A: cold prompt
        {0, 5, 100.0, 50.0, 3, 2}, // B: cold prompt
        {1, 5, 100.0, 50.0, 3, 2}, // C: one prefix-cache hit
        {0, 5, 100.0, 50.0, 3, 2}, // D: longer prompt
        {2, 1, 0.0, 0.0, 0, 0},    // E: fully cached and no decode timing
    };
    std::atomic<int> gen_count{0};
    std::atomic<int> entered{0};
    std::atomic<bool> release{false};
    const int32_t kTokA = 97; // 'a' in the test vocab
    auto fake_gen = [&](const GenerateRequest& req, TokenCallback on_token) -> GenerateStats {
        const int idx = gen_count.fetch_add(1);
        if (idx < 2) {
            // Gauge phase: hold the engine until the test observed processing/deferred.
            entered.fetch_add(1);
            while (!release.load(std::memory_order_acquire))
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (idx == 5) throw std::runtime_error("fake generation failure");
        const FakeSpec& s = specs[idx];
        GenerateStats st;
        st.prompt_tokens = (int)req.prompt_ids.size();
        st.cached_tokens = s.cached;
        st.completion_tokens = s.completion;
        st.prefill_ms = s.prefill_ms;
        st.decode_ms = s.decode_ms;
        st.spec_drafted = s.drafted;
        st.spec_accepted = s.accepted;
        st.finish_reason = "stop";
        for (int i = 0; i < s.completion && on_token; ++i) {
            if (!on_token(kTokA)) break;
        }
        return st;
    };

    // ---- server with --metrics ---------------------------------------------
    HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = port_m;
    cfg.model_id = "test-model";
    cfg.model_family = "qwen3_5";
    cfg.max_seq = 4096;
    cfg.max_concurrent = 1;
    cfg.metrics_enabled = true;
    cfg.cors_origin = "https://example.test";

    int srv_rc = -1;
    std::thread srv([&] { srv_rc = run_openai_http_server(cfg, tok, fake_gen); });
    if (!wait_for([&] { return get_health(port_m).status == 200; }, 10000)) {
        std::fprintf(stderr, "metrics server did not become ready\n");
        ::raise(SIGTERM);
        srv.join();
        return 1;
    }

    // 1) Idle exposition format.
    HttpResp r0 = get_metrics(port_m);
    check(r0.status == 200, "GET /metrics -> 200 with --metrics");
    check(r0.headers.find("Content-Type: text/plain; version=0.0.4; charset=utf-8") != std::string::npos,
          "Content-Type identifies Prometheus text format 0.0.4");
    check(r0.headers.find("Access-Control-Allow-Origin: https://example.test") != std::string::npos,
          "metrics response honors CORS configuration");
    const std::string t0 = r0.body;
    static const char* kCounters[] = {
        "xe_serve:prompt_tokens_total",
        "xe_serve:prompt_tokens_cached_total",
        "xe_serve:prompt_seconds_total",
        "xe_serve:tokens_predicted_total",
        "xe_serve:tokens_predicted_seconds_total",
        "xe_serve:spec_decode_num_draft_tokens_total",
        "xe_serve:spec_decode_num_accepted_tokens_total",
        "xe_serve:n_tokens_max",
    };
    static const char* kGauges[] = {
        "xe_serve:prompt_tokens_seconds",
        "xe_serve:predicted_tokens_seconds",
        "xe_serve:requests_processing",
        "xe_serve:requests_deferred",
    };
    bool types_ok = true;
    for (const char* n : kCounters) types_ok &= has_metric(t0, n, "counter");
    for (const char* n : kGauges) types_ok &= has_metric(t0, n, "gauge");
    check(types_ok, "all 12 metrics present with correct types");
    bool samples_ok = true;
    {
        std::istringstream iss(t0);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] == '#') continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos) { samples_ok = false; break; }
            char* end = nullptr;
            std::strtod(line.c_str() + sp + 1, &end);
            if (!end || *end != '\0') { samples_ok = false; break; }
        }
    }
    check(samples_ok, "every sample line is 'name value' with a numeric value");
    check(nearly(metric_value(t0, "xe_serve:prompt_tokens_total"), 0) &&
          nearly(metric_value(t0, "xe_serve:tokens_predicted_total"), 0) &&
          nearly(metric_value(t0, "xe_serve:requests_processing"), 0) &&
          nearly(metric_value(t0, "xe_serve:requests_deferred"), 0),
          "idle server: zeroed counters and gauges");

    // 2) Gauges under concurrent load (max_concurrent = 1 -> one slot).
    std::thread thrA([&] { post_completion(port_m, "hi", 5); });
    check(wait_for([&] { return entered.load() == 1; }), "request A entered the engine");
    std::thread thrB([&] { post_completion(port_m, "hi", 5); });
    check(wait_for([&] {
              HttpResp r = get_metrics(port_m);
              return r.status == 200 &&
                     nearly(metric_value(r.body, "xe_serve:requests_processing"), 1) &&
                     nearly(metric_value(r.body, "xe_serve:requests_deferred"), 1);
          }),
          "blocked concurrent request shows requests_processing=1, requests_deferred=1");
    release.store(true);
    thrA.join();
    thrB.join();
    check(wait_for([&] {
              HttpResp r = get_metrics(port_m);
              return r.status == 200 && nearly(metric_value(r.body, "xe_serve:tokens_predicted_total"), 10);
          }),
          "both gauge-phase completions recorded");

    // 3) Two more completions (one with a cached token, one with a longer prompt).
    check(post_completion(port_m, "hi", 5).status == 200, "request C (1 cached token) -> 200");
    const HttpResp streamed = post_completion(port_m, "abcdefgh", 5, true);
    check(streamed.status == 200 && streamed.body.find("data: [DONE]") != std::string::npos,
          "request D streams to completion");

    // 4) Exact counter/gauge accounting.
    const std::string tf = get_metrics(port_m).body;
    check(nearly(metric_value(tf, "xe_serve:prompt_tokens_total"), 3.0 * n1 - 1 + n2),
          "prompt_tokens_total = prefilled tokens only (cached excluded)");
    check(nearly(metric_value(tf, "xe_serve:prompt_tokens_cached_total"), 1), "prompt_tokens_cached_total = 1");
    check(nearly(metric_value(tf, "xe_serve:tokens_predicted_total"), 20), "tokens_predicted_total = 20");
    check(nearly(metric_value(tf, "xe_serve:prompt_seconds_total"), 0.4), "prompt_seconds_total = 0.4 s");
    check(nearly(metric_value(tf, "xe_serve:tokens_predicted_seconds_total"), 0.2), "tokens_predicted_seconds_total = 0.2 s");
    check(nearly(metric_value(tf, "xe_serve:spec_decode_num_draft_tokens_total"), 12), "spec draft tokens = 12");
    check(nearly(metric_value(tf, "xe_serve:spec_decode_num_accepted_tokens_total"), 8), "spec accepted tokens = 8");
    check(nearly(metric_value(tf, "xe_serve:n_tokens_max"), std::max(n1, n2) + 5), "n_tokens_max is the high-water mark");
    check(nearly(metric_value(tf, "xe_serve:prompt_tokens_seconds"), n2 * 10.0),
          "prompt_tokens_seconds = last-request prefill tok/s");
    check(nearly(metric_value(tf, "xe_serve:predicted_tokens_seconds"), 100.0),
          "predicted_tokens_seconds = last-request decode tok/s");
    check(nearly(metric_value(tf, "xe_serve:requests_processing"), 0) &&
          nearly(metric_value(tf, "xe_serve:requests_deferred"), 0),
          "gauges back to zero when idle");

    check(post_completion(port_m, "hi", 1).status == 200, "fully cached request completes");
    check(post_completion(port_m, "hi", 5).status == 500, "backend error returns HTTP 500");
    const std::string after_error = get_metrics(port_m).body;
    check(nearly(metric_value(after_error, "xe_serve:prompt_tokens_seconds"), 0) &&
          nearly(metric_value(after_error, "xe_serve:predicted_tokens_seconds"), 0),
          "throughput resets for a completion with no prefill or decode");
    check(nearly(metric_value(after_error, "xe_serve:prompt_tokens_cached_total"), 3) &&
          nearly(metric_value(after_error, "xe_serve:tokens_predicted_total"), 21) &&
          nearly(metric_value(after_error, "xe_serve:n_tokens_max"), n2 + 5) &&
          nearly(metric_value(after_error, "xe_serve:requests_processing"), 0),
          "smaller completion preserves the high-water mark and errors leave counters intact");

    ::raise(SIGTERM);
    srv.join();
    check(srv_rc == 0, "server with --metrics exited cleanly on SIGTERM");

    // ---- server without --metrics -------------------------------------------
    HttpServerConfig cfg2 = cfg;
    cfg2.port = port_off;
    cfg2.metrics_enabled = false;
    int srv2_rc = -1;
    std::thread srv2([&] { srv2_rc = run_openai_http_server(cfg2, tok, fake_gen); });
    if (!wait_for([&] { return get_health(port_off).status == 200; }, 10000)) {
        std::fprintf(stderr, "second server did not become ready\n");
        ::raise(SIGTERM);
        srv2.join();
        fs::remove_all(tdir);
        return 1;
    }
    HttpResp r5 = get_metrics(port_off);
    check(r5.status == 501, "GET /metrics -> 501 without --metrics");
    check(r5.body.find("not_supported_error") != std::string::npos, "501 body carries not_supported_error type");
    ::raise(SIGTERM);
    srv2.join();
    check(srv2_rc == 0, "server without --metrics exited cleanly on SIGTERM");

    // Wait for all three callbacks, with one paused in the fake scheduler queue.
    HttpServerConfig batch_cfg = cfg;
    batch_cfg.port = port_batch;
    batch_cfg.max_concurrent = 2;
    std::atomic<int> batch_entries{0};
    std::atomic<int> queued{0};
    std::atomic<bool> batch_release{false};
    batch_cfg.queue_depth_probe = [&] { return queued.load(); };
    int batch_rc = -1;
    std::thread batch_server([&] {
        batch_rc = run_openai_http_server(batch_cfg, tok, [&](const GenerateRequest& req, TokenCallback) {
            if (batch_entries.fetch_add(1) == 2) queued.store(1);
            while (!batch_release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            queued.store(0);
            GenerateStats stats;
            stats.prompt_tokens = static_cast<int>(req.prompt_ids.size());
            return stats;
        });
    });
    if (wait_for([&] { return get_health(port_batch).status == 200; }, 10000)) {
        const std::string fresh = get_metrics(port_batch).body;
        check(nearly(metric_value(fresh, "xe_serve:tokens_predicted_total"), 0), "new server starts with fresh counters");
        auto send = [&] { post_completion(port_batch, "hi", 5); };
        std::thread first(send), second(send), third(send);
        check(wait_for([&] {
            const std::string body = get_metrics(port_batch).body;
            return nearly(metric_value(body, "xe_serve:requests_processing"), 2) &&
                   nearly(metric_value(body, "xe_serve:requests_deferred"), 1);
        }), "scheduler queue contributes to deferred requests");
        batch_release.store(true);
        first.join();
        second.join();
        third.join();
        const std::string idle = get_metrics(port_batch).body;
        check(nearly(metric_value(idle, "xe_serve:requests_processing"), 0) &&
              nearly(metric_value(idle, "xe_serve:requests_deferred"), 0) &&
              nearly(metric_value(idle, "xe_serve:prompt_tokens_total"), 6),
              "batched completions drain the gauges and accumulate all tokens");
    } else {
        check(false, "batched server did not become ready");
    }
    ::raise(SIGTERM);
    batch_server.join();
    check(batch_rc == 0, "batched server exited cleanly on SIGTERM");

    fs::remove_all(tdir);
    std::printf("\n%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILURES", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
