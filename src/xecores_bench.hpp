// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace xe2::bench {

struct DetectedBenchGpu {
    std::string name;
    uint64_t vram_bytes = 0;
    uint32_t device_id = 0;
};

struct BenchOptions {
    std::string endpoint = "http://127.0.0.1:8000/v1";
    std::string api_key;
    std::string model;
    std::string model_revision = "main";
    std::string quantization;
    std::string dtype = "bf16";
    std::string engine_version;
    std::vector<int> concurrencies = {1};
    std::vector<int> prompt_tokens = {4096};
    std::vector<int> output_tokens = {128};
    int warmups = 2;
    int requests_per_worker = 3;
    double timeout_s = 300.0;
    double temperature = 1.0;
    int seed = 42;
    bool ignore_eos = false;
    bool check_viability = true;
    bool check_coverage = true;
    bool submit = false;
    bool vram_cap_sim = false;
    bool hf_auth = false;
    std::string hf_token;

    std::string gpu_model;
    int gpu_count = 0;
    double vram_gib = 0.0;
    std::optional<double> power_limit_w;

    std::string topology;
    std::string kv_quant;
    std::string drafter;
    std::optional<double> accept_rate_pct;
    std::optional<double> effective_bpw;
    std::optional<double> kl_vs_bf16;

    std::string credit;
    std::string credit_url;
    std::string api_base = "https://xecores.com/api/v1";
    std::string output_path = "xecores-results.json";
};

// Parse CLI flags after `xe-serve bench ...`; throws std::invalid_argument on bad input.
// Sets out_help=true when `-h` or `--help` is requested.
BenchOptions parse_bench_args(int argc, char** argv, bool& out_help);

// Entry point wired to `xe-serve bench`.
int run_xecores_bench_subcommand(
    int argc,
    char** argv,
    std::function<std::vector<DetectedBenchGpu>()> probe_gpus = nullptr);

} // namespace xe2::bench
