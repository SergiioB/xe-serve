// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "xecores_bench.hpp"
#include "json_mini.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failed; \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
    } \
} while (0)

xe2::bench::BenchOptions parse_cli(std::initializer_list<const char*> args, bool* help_out = nullptr) {
    std::vector<std::string> owned = {"xe-serve", "bench"};
    for (const char* a : args) owned.emplace_back(a);
    std::vector<char*> argv;
    argv.reserve(owned.size());
    for (auto& s : owned) argv.push_back(s.data());
    bool h = false;
    auto opt = xe2::bench::parse_bench_args(static_cast<int>(argv.size()), argv.data(), h);
    if (help_out) *help_out = h;
    return opt;
}

template <typename Fn>
bool expect_throws(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

struct EphemeralHttpServer {
    int listen_fd = -1;
    int port = 0;
    std::atomic<bool> stop{false};
    std::thread worker;
    std::atomic<int> challenge_hits{0};
    std::atomic<int> results_hits{0};
    std::string last_results_body;
    std::string last_results_ua;
    bool emit_looping_text = false;
    int forced_chunks = 6;

    void start() {
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) throw std::runtime_error("socket() failed");
        int one = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("bind() failed");
        }
        socklen_t len = sizeof(addr);
        if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            throw std::runtime_error("getsockname() failed");
        }
        port = ntohs(addr.sin_port);
        if (::listen(listen_fd, 16) != 0) throw std::runtime_error("listen() failed");

        worker = std::thread([this]() { serve_loop(); });
    }

    ~EphemeralHttpServer() {
        stop.store(true);
        if (listen_fd >= 0) {
            ::shutdown(listen_fd, SHUT_RDWR);
            ::close(listen_fd);
            listen_fd = -1;
        }
        if (worker.joinable()) worker.join();
    }

    static void send_all(int fd, const std::string& s) {
        size_t off = 0;
        while (off < s.size()) {
            const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
            if (n <= 0) break;
            off += static_cast<size_t>(n);
        }
    }

    static void send_chunk(int fd, const std::string& payload) {
        char hex[32];
        std::snprintf(hex, sizeof(hex), "%zx\r\n", payload.size());
        send_all(fd, std::string(hex) + payload + "\r\n");
    }

    void serve_loop() {
        while (!stop.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            const int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) {
                if (stop.load()) break;
                continue;
            }
            handle_conn(cfd);
            ::close(cfd);
        }
    }

    void handle_conn(int cfd) {
        std::string raw;
        char buf[4096];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;
        for (;;) {
            const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = raw.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    const std::string hdrs = raw.substr(0, hdr_end);
                    std::istringstream iss(hdrs);
                    std::string line;
                    while (std::getline(iss, line)) {
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        std::string low = line;
                        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                        if (low.rfind("content-length:", 0) == 0) {
                            content_len = static_cast<size_t>(std::stoul(line.substr(15)));
                        } else if (low.rfind("user-agent:", 0) == 0) {
                            std::string ua = line.substr(11);
                            while (!ua.empty() && ua.front() == ' ') ua.erase(ua.begin());
                            last_results_ua = ua;
                        }
                    }
                }
            }
            if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) break;
        }
        if (hdr_end == std::string::npos) return;
        const size_t rl_end = raw.find("\r\n");
        const std::string req_line = raw.substr(0, rl_end);
        const std::string body = raw.substr(hdr_end + 4, content_len);

        if (req_line.rfind("GET /health ", 0) == 0) {
            const std::string jb = "{\"status\":\"ok\",\"model\":\"Qwen4-35B-A3B-EXL3-4.17bpw\","
                                   "\"device\":\"tp2 x2\",\"version\":\"0.17.0\"}";
            send_all(cfd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(jb.size()) + "\r\nConnection: close\r\n\r\n" + jb);
            return;
        }
        if (req_line.rfind("GET /api/v1/challenge ", 0) == 0) {
            ++challenge_hits;
            const std::string jb = "{\"id\":\"ch_unit_01\",\"token\":\"tok_unit_secret_01\"}";
            send_all(cfd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(jb.size()) + "\r\nConnection: close\r\n\r\n" + jb);
            return;
        }
        if (req_line.rfind("POST /api/v1/results ", 0) == 0) {
            ++results_hits;
            last_results_body = body;
            const std::string jb = "{\"id\":\"res_unit_99\",\"status\":\"pending\"}";
            send_all(cfd, "HTTP/1.1 202 Accepted\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(jb.size()) + "\r\nConnection: close\r\n\r\n" + jb);
            return;
        }
        if (req_line.rfind("POST /v1/chat/completions ", 0) == 0) {
            // Extract passkey if present in prompt so NIAH check succeeds deterministically.
            std::string passkey = "XECORES-42";
            const size_t pk = body.find("XECORES-");
            if (pk != std::string::npos) {
                size_t end = pk + 8;
                while (end < body.size() && std::isdigit(static_cast<unsigned char>(body[end]))) ++end;
                passkey = body.substr(pk, end - pk);
            }
            send_all(cfd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
            const std::vector<std::string> pieces = emit_looping_text
                ? std::vector<std::string>{
                      "loop word same token ", "loop word same token ", "loop word same token ",
                      "loop word same token ", "loop word same token ", "loop word same token "}
                : std::vector<std::string>{
                      "Passkey " + passkey + " verified. ",
                      "GDDR6 bandwidth governs single-stream decode latency on Xe2 GPUs. ",
                      "Systolic XMX arrays accelerate dense prefill throughput across long contexts. ",
                      "Zero-spill kernels avoid scratch traffic and preserve full occupancy. ",
                      "Paged virtual memory pools keep multi-slot KV allocations contiguous. ",
                      "Speculative verification commits accepted tokens in one forward pass."};
            const int n_emit = std::max(1, std::min(forced_chunks, static_cast<int>(pieces.size())));
            for (int i = 0; i < n_emit; ++i) {
                const std::string ev = "data: {\"choices\":[{\"delta\":{\"content\":" +
                                       json_escape(pieces[static_cast<size_t>(i)]) + "}}]}\n\n";
                send_chunk(cfd, ev);
            }
            const std::string usage_ev = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":" +
                                         std::to_string(n_emit) + "}}\n\ndata: [DONE]\n\n";
            send_chunk(cfd, usage_ev);
            send_all(cfd, "0\r\n\r\n");
            return;
        }
        send_all(cfd, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    }
};

void test_cli_validation() {
    bool help = false;
    (void)parse_cli({"--help"}, &help);
    CHECK(help, "--help sets out_help");

    CHECK(expect_throws([] { parse_cli({"--temperature", "0"}); }), "reject greedy temperature=0");
    CHECK(expect_throws([] { parse_cli({"--temperature", "-0.5"}); }), "reject negative temperature");
    CHECK(expect_throws([] { parse_cli({"--temperature", "2.1"}); }), "reject temperature > 2.0");
    CHECK(expect_throws([] { parse_cli({"--endpoint", "https://example.com/v1"}); }), "reject non-http endpoint");
    CHECK(expect_throws([] { parse_cli({"--endpoint", "http://user:secret@127.0.0.1:8000/v1"}); }), "reject credentials in endpoint");
    CHECK(expect_throws([] { parse_cli({"--api-base", "http://evil.example/api/v1"}); }), "reject plain-HTTP remote api-base");
    CHECK(expect_throws([] { parse_cli({"--credit-url", "https://github.com/example"}); }), "reject credit-url without credit");
    CHECK(expect_throws([] { parse_cli({"--credit", "alice", "--credit-url", "http://github.com/alice"}); }), "reject non-https credit-url");
    CHECK(expect_throws([] { parse_cli({"--concurrency", "c3"}); }), "reject unsupported concurrency C3");
    CHECK(expect_throws([] { parse_cli({"--topology", "tp3"}); }), "reject unsupported topology");
    CHECK(expect_throws([] { parse_cli({"--kv-quant", "fp8"}); }), "reject unsupported kv-quant");

    const auto opt = parse_cli({
        "--endpoint", "http://127.0.0.1:8090/v1",
        "--api-base", "http://127.0.0.1:8090/api/v1",
        "--concurrency", "c1,C8",
        "--prompt-tokens", "128,4096",
        "--output-tokens", "64",
        "--temperature", "0.7",
        "--topology", "tp2",
        "--kv-quant", "int8",
        "--drafter", "dflash2-k7",
        "--accept-rate-pct", "78.5",
        "--effective-bpw", "4.17",
        "--kl-vs-bf16", "0.012",
        "--vram-cap-sim",
        "--credit", "tester",
        "--credit-url", "https://github.com/tester",
        "--no-check-coverage",
        "--hf-auth",
        "--hf-token", "hf_test_dummy_token"
    });
    CHECK(!opt.check_coverage, "--no-check-coverage disables coverage check");
    CHECK(opt.hf_auth && opt.hf_token == "hf_test_dummy_token", "--hf-token sets hf_auth and token");
    CHECK(opt.concurrencies.size() == 2 && opt.concurrencies[0] == 1 && opt.concurrencies[1] == 8, "parsed concurrencies");
    CHECK(opt.prompt_tokens.size() == 2 && opt.prompt_tokens[0] == 128 && opt.prompt_tokens[1] == 4096, "parsed prompt tokens");
    CHECK(opt.vram_cap_sim, "parsed vram_cap_sim");
}

void test_e2e_run_and_submit() {
    EphemeralHttpServer srv;
    srv.start();

    const std::string out_path = "/tmp/test_xecores_bench_" + std::to_string(::getpid()) + ".json";
    ::unlink(out_path.c_str());

    const std::string ep = "http://127.0.0.1:" + std::to_string(srv.port) + "/v1";
    const std::string api = "http://127.0.0.1:" + std::to_string(srv.port) + "/api/v1";
    std::vector<std::string> args = {
        "xe-serve", "bench",
        "--endpoint", ep,
        "--api-key", "local_secret_token_never_leak",
        "--api-base", api,
        "--concurrency", "c1",
        "--prompt-tokens", "64",
        "--output-tokens", "16",
        "--warmups", "1",
        "--requests-per-worker", "2",
        "--kv-quant", "int8",
        "--drafter", "glimpse-v1",
        "--output", out_path,
        "--submit"
    };
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(s.data());

    const int rc = xe2::bench::run_xecores_bench_subcommand(
        static_cast<int>(argv.size()), argv.data(),
        []() -> std::vector<xe2::bench::DetectedBenchGpu> {
            return {
                {"Intel(R) Arc(TM) Pro B70 Graphics", 32ULL * 1024ULL * 1024ULL * 1024ULL, 0xE211},
                {"Intel(R) Arc(TM) Pro B70 Graphics", 32ULL * 1024ULL * 1024ULL * 1024ULL, 0xE211},
                {"Intel(R) Arc(TM) B580 Graphics", 12ULL * 1024ULL * 1024ULL * 1024ULL, 0xE20B},
            };
        });
    CHECK(rc == 0, "run_xecores_bench_subcommand returned 0");
    CHECK(srv.challenge_hits.load() == 1, "fetched 1 single-use challenge");
    CHECK(srv.results_hits.load() == 1, "submitted 1 profile payload");
    CHECK(srv.last_results_ua == "xecores-runner/0.2.0", "sent canonical xecores-runner/0.2.0 User-Agent");

    std::ifstream f(out_path);
    std::string local_bundle((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    CHECK(!local_bundle.empty(), "wrote local receipt file");
    CHECK(local_bundle.find("local_secret_token_never_leak") == std::string::npos, "local JSON never leaks --api-key");
    CHECK(srv.last_results_body.find("local_secret_token_never_leak") == std::string::npos, "submitted JSON never leaks --api-key");
    CHECK(srv.last_results_body.find("127.0.0.1") == std::string::npos, "submitted JSON never leaks private endpoint host");

    const JsonVal sub = JsonParser::parse_document(srv.last_results_body);
    CHECK(sub.at("schema_version").as_str() == "1.0", "schema_version 1.0");
    CHECK(sub.at("challenge").at("id").as_str() == "ch_unit_01", "challenge id attached");
    CHECK(sub.at("engine").at("name").as_str() == "xe-serve", "engine.name == xe-serve");
    CHECK(sub.at("engine").at("version").as_str() == "0.17.0", "auto-discovered engine version from /health");
    CHECK(sub.at("model").at("id").as_str() == "Qwen4-35B-A3B-EXL3-4.17bpw", "auto-discovered model from /health");
    CHECK(sub.at("model").at("quantization").as_str() == "exl3-mul1", "auto-inferred exl3-mul1 quantization");
    CHECK(sub.at("hardware").at("gpu_model").as_str() == "Intel(R) Arc(TM) Pro B70 Graphics",
          "used probe_gpus model name when /health device was 'tp2 x2'");
    CHECK(sub.at("hardware").at("gpu_count").as_int() == 2,
          "used /health 'tp2 x2' active GPU count (2) rather than total host GPUs (3)");
    CHECK(sub.at("quant_viability").at("topology").as_str() == "tp2", "auto-inferred tp2 topology from /health");
    CHECK(sub.at("quant_viability").at("coherence_pass").as_bool(), "viability coherence_pass == true");
    CHECK(sub.at("quant_viability").at("niah_pass").as_bool(), "viability niah_pass == true");

    // Verify 1-token output edge case produces finite 0.0 tpot_ms / inter_token_latency_ms (never null)
    srv.forced_chunks = 1;
    srv.emit_looping_text = true;
    std::vector<std::string> args2 = {
        "xe-serve", "bench",
        "--endpoint", ep,
        "--concurrency", "c1",
        "--prompt-tokens", "32",
        "--output-tokens", "1",
        "--warmups", "0",
        "--requests-per-worker", "1",
        "--output", out_path
    };
    srv.forced_chunks = 6; // let viability see looping 6-chunk text first, Wait: test 1-chunk separately!
    std::vector<char*> argv2;
    for (auto& s : args2) argv2.push_back(s.data());
    CHECK(xe2::bench::run_xecores_bench_subcommand(static_cast<int>(argv2.size()), argv2.data()) == 0, "looping probe run finishes");
    {
        std::ifstream f2(out_path);
        const std::string b2((std::istreambuf_iterator<char>(f2)), std::istreambuf_iterator<char>());
        const JsonVal j2 = JsonParser::parse_document(b2);
        const auto& r0 = j2.at("results").arr.at(0);
        CHECK(!r0.at("quant_viability").at("coherence_pass").as_bool(), "degenerate loop flagged coherence_pass == false");
    }

    srv.forced_chunks = 1;
    srv.emit_looping_text = false;
    std::vector<std::string> args3 = {
        "xe-serve", "bench",
        "--endpoint", ep,
        "--no-check-viability",
        "--concurrency", "c1",
        "--prompt-tokens", "32",
        "--output-tokens", "1",
        "--warmups", "0",
        "--requests-per-worker", "1",
        "--output", out_path
    };
    std::vector<char*> argv3;
    for (auto& s : args3) argv3.push_back(s.data());
    CHECK(xe2::bench::run_xecores_bench_subcommand(static_cast<int>(argv3.size()), argv3.data()) == 0, "1-token run succeeds");
    {
        std::ifstream f3(out_path);
        const std::string b3((std::istreambuf_iterator<char>(f3)), std::istreambuf_iterator<char>());
        const JsonVal j3 = JsonParser::parse_document(b3);
        const auto& s0 = j3.at("results").arr.at(0).at("samples").arr.at(0);
        CHECK(s0.at("tpot_ms").type == JsonVal::Number, "1-token sample tpot_ms is numeric (not null)");
        CHECK(s0.at("inter_token_latency_ms").type == JsonVal::Number, "1-token sample itl_ms is numeric (not null)");
    }

    ::unlink(out_path.c_str());
}

} // namespace

int main() {
    test_cli_validation();
    test_e2e_run_and_submit();
    std::printf("[xecores-bench] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
