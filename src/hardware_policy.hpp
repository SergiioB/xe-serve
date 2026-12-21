// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Portable hardware detector and deterministic policy advisor.
//
// Two jobs, no Level Zero and no vendor SDK:
//   1. Describe the host (CPU ISA, cores, L3, RAM and cgroup budget, storage link) from injectable
//      /proc and /sys roots, so every topology is CPU-testable with synthetic fixtures.
//   2. Resolve `--moe-cpu-cold auto|on|off` and the copy-paste launch command from those facts.
//      Nothing here names a CPU model: the decision follows ISA, physical cores, measured memory
//      bandwidth and the GPU's PCIe link only.
//
// The core rule (measured on real silicon, 2026-12):
//   Running RAM-resident cold experts on the CPU wins only when the CPU can decode packed expert
//   bytes faster than the PCIe copy engine (BCS) can move them. An AVX2 desktop at ~5 GB/s loses
//   to a ~15 GB/s BCS link; a many-core host at 20-60 GB/s wins by cutting PCIe weight traffic
//   by two to three orders of magnitude. `auto` therefore keeps PCIe BCS primary unless the CPU
//   estimate beats it by a margin, and never claims CPU-cold for a format the engine cannot run.
//
// GPU facts (arch, VRAM, PCIe link) come from the caller: hardware_doctor.hpp already scans DRM
// sysfs and fills `GpuTopology`.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace xe2::hwpolicy {

namespace fs = std::filesystem;

// ---- CPU -------------------------------------------------------------------------------------------

enum class CpuIsa { Scalar = 0, Avx2Fma = 1, Avx512 = 2, Avx512Bf16 = 3 };

inline const char* cpu_isa_name(CpuIsa isa) noexcept {
    switch (isa) {
        case CpuIsa::Avx512Bf16: return "avx512+bf16/fp16";
        case CpuIsa::Avx512:     return "avx512";
        case CpuIsa::Avx2Fma:    return "avx2+fma";
        default:                 return "scalar";
    }
}

struct CpuInfo {
    CpuIsa isa = CpuIsa::Scalar;
    int logical_cores = 0;
    int physical_cores = 0;   // 0 = unknown, estimated from logical in cpu_cold_cores()
    uint64_t l3_bytes = 0;    // sum over distinct L3 instances (0 = unknown)
};

inline std::string trim_copy(std::string s) {
    auto ws = [](unsigned char c) { return std::isspace(c) != 0; };
    s.erase(s.begin(), std::find_if_not(s.begin(), s.end(), ws));
    s.erase(std::find_if_not(s.rbegin(), s.rend(), ws).base(), s.end());
    return s;
}

inline std::string read_first_line(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    return trim_copy(line);
}

// "32768K", "96M", "1G", "512" (bytes).
inline uint64_t parse_cache_size(const std::string& raw) {
    const std::string s = trim_copy(raw);
    if (s.empty()) return 0;
    size_t idx = 0;
    unsigned long long v = 0;
    try { v = std::stoull(s, &idx); } catch (...) { return 0; }
    uint64_t mult = 1;
    if (idx < s.size()) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(s[idx])));
        if (u == 'K') mult = 1ULL << 10;
        else if (u == 'M') mult = 1ULL << 20;
        else if (u == 'G') mult = 1ULL << 30;
        else return 0;
    }
    return static_cast<uint64_t>(v) * mult;
}

inline CpuIsa classify_cpu_flags(const std::set<std::string>& flags) {
    auto has = [&](const char* f) { return flags.count(f) != 0; };
    if (has("avx512f") && has("avx512bw") && has("avx512vl")) {
        return (has("avx512_bf16") || has("avx512_fp16")) ? CpuIsa::Avx512Bf16 : CpuIsa::Avx512;
    }
    if (has("avx2") && has("fma")) return CpuIsa::Avx2Fma;
    return CpuIsa::Scalar;
}

inline CpuInfo detect_cpu(const std::string& proc_root = "/proc", const std::string& sys_root = "/sys") {
    CpuInfo cpu;
    std::set<std::string> flags;
    bool flags_seen = false;
    std::set<std::string> physical_ids;
    int cpu_cores_field = 0;
    {
        std::ifstream f(fs::path(proc_root) / "cpuinfo");
        std::string line;
        std::string cur_physical = "0";
        while (std::getline(f, line)) {
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = trim_copy(line.substr(0, colon));
            const std::string val = trim_copy(line.substr(colon + 1));
            if (key == "processor") ++cpu.logical_cores;
            else if (key == "physical id") { cur_physical = val; physical_ids.insert(val); }
            else if (key == "cpu cores" && cpu_cores_field == 0) {
                try { cpu_cores_field = std::stoi(val); } catch (...) { cpu_cores_field = 0; }
            } else if ((key == "flags" || key == "Features") && !flags_seen) {
                std::istringstream is(val);
                std::string tok;
                while (is >> tok) flags.insert(tok);
                flags_seen = true;
            }
        }
    }
    cpu.isa = classify_cpu_flags(flags);

    // Physical cores: distinct (package, core_id) pairs from sysfs topology.
    std::set<std::string> cores;
    std::error_code ec;
    const fs::path cpu_dir = fs::path(sys_root) / "devices" / "system" / "cpu";
    std::set<std::string> l3_lists;
    uint64_t l3_total = 0;
    if (fs::is_directory(cpu_dir, ec)) {
        for (const auto& ent : fs::directory_iterator(cpu_dir, ec)) {
            const std::string name = ent.path().filename().string();
            if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
                !std::all_of(name.begin() + 3, name.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) continue;
            const std::string core = read_first_line(ent.path() / "topology" / "core_id");
            const std::string pkg = read_first_line(ent.path() / "topology" / "physical_package_id");
            if (!core.empty()) cores.insert(pkg + ":" + core);
            for (int idx = 0; idx < 8; ++idx) {
                const fs::path c = ent.path() / "cache" / ("index" + std::to_string(idx));
                if (!fs::is_directory(c, ec)) continue;
                if (read_first_line(c / "level") != "3") continue;
                const std::string type = read_first_line(c / "type");
                if (type == "Instruction") continue;
                std::string shared = read_first_line(c / "shared_cpu_list");
                if (shared.empty()) shared = name;   // no sharing info: count each CPU's L3 once
                if (l3_lists.insert(shared).second) l3_total += parse_cache_size(read_first_line(c / "size"));
            }
        }
    }
    if (!cores.empty()) cpu.physical_cores = static_cast<int>(cores.size());
    else if (cpu_cores_field > 0) cpu.physical_cores = cpu_cores_field * std::max<int>(1, static_cast<int>(physical_ids.size()));
    cpu.l3_bytes = l3_total;
    return cpu;
}

// ---- host memory -----------------------------------------------------------------------------------

struct HostMemory {
    uint64_t total = 0;
    uint64_t available = 0;
    uint64_t cgroup_limit = 0;   // 0 = no cgroup limit below MemTotal
    uint64_t cgroup_free = 0;    // limit - current usage when a limit applies
    uint64_t budget = 0;         // what xe-serve may plan against
};

inline uint64_t parse_u64_or_zero(const std::string& s) {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) return 0;
    try { return std::stoull(s); } catch (...) { return 0; }
}

inline HostMemory detect_host_memory(const std::string& proc_root = "/proc", const std::string& sys_root = "/sys") {
    HostMemory m;
    std::ifstream f(fs::path(proc_root) / "meminfo");
    std::string key, unit;
    uint64_t kb = 0;
    while (f >> key >> kb) {
        std::getline(f, unit);
        if (key == "MemTotal:") m.total = kb * 1024ULL;
        else if (key == "MemAvailable:") m.available = kb * 1024ULL;
    }
    const fs::path cg = fs::path(sys_root) / "fs" / "cgroup";
    uint64_t limit = parse_u64_or_zero(read_first_line(cg / "memory.max"));                 // cgroup v2 ("max" parses to 0)
    uint64_t used = parse_u64_or_zero(read_first_line(cg / "memory.current"));
    if (limit == 0) {                                                                       // cgroup v1
        limit = parse_u64_or_zero(read_first_line(cg / "memory" / "memory.limit_in_bytes"));
        used = parse_u64_or_zero(read_first_line(cg / "memory" / "memory.usage_in_bytes"));
    }
    m.budget = m.available;
    if (limit > 0 && (m.total == 0 || limit < m.total)) {
        m.cgroup_limit = limit;
        m.cgroup_free = limit > used ? limit - used : 0;
        m.budget = m.available == 0 ? m.cgroup_free : std::min(m.available, m.cgroup_free);
    }
    return m;
}

// ---- GPU, storage, topology ------------------------------------------------------------------------

struct GpuTopology {
    int count = 0;                // Battlemage GPUs visible
    std::string arch;             // "bmg_g21" | "bmg_g31" | "" (unknown / none)
    uint64_t vram_bytes = 0;      // per card (smallest card when mixed)
    double pcie_gt_s = 0.0;       // current link speed per lane, 0 = unknown
    int pcie_width = 0;           // current link width, 0 = unknown
    // The copy engine (BCS) exists on every Xe2 part; peer-to-peer needs a runtime handshake that
    // sysfs cannot answer, so it is reported as unverified rather than guessed.
    bool bcs_copy_engine = false;
    bool p2p_verified = false;
};

enum class StorageKind { Unknown, Hdd, Ssd, Nvme };

inline const char* storage_kind_name(StorageKind k) noexcept {
    switch (k) {
        case StorageKind::Hdd:  return "hdd";
        case StorageKind::Ssd:  return "ssd";
        case StorageKind::Nvme: return "nvme";
        default:                return "unknown";
    }
}

struct StorageInfo {
    StorageKind kind = StorageKind::Unknown;
    int nvme_gen = 0;             // PCIe generation of the NVMe link (3, 4, 5), 0 = unknown
    int nvme_width = 0;
    double used_fraction = 0.0;   // 0..1, 0 when unknown
    double free_gib = 0.0;
};

struct Topology {
    CpuInfo cpu;
    HostMemory mem;
    GpuTopology gpu;
    StorageInfo storage;
    double measured_host_read_gbps = 0.0;   // 0 = not measured
};

// PCIe generation from the per-lane transfer rate (GT/s).
inline int pcie_gen_from_gt_s(double gt_s) noexcept {
    if (gt_s >= 31.0) return 5;
    if (gt_s >= 15.0) return 4;
    if (gt_s >= 7.5) return 3;
    if (gt_s >= 4.5) return 2;
    return gt_s > 0.0 ? 1 : 0;
}

// A link that reads 2.5 GT/s x1 is the internal virtual bridge inside a Battlemage card, not a slot.
inline bool is_virtual_bridge_link(double gt_s, int width) noexcept {
    return gt_s > 0.0 && gt_s <= 2.6 && width == 1;
}

// Raw one-direction link bandwidth in GB/s after line coding (8b/10b below Gen3, 128b/130b above).
inline double pcie_link_raw_gbps(double gt_s, int width) noexcept {
    if (gt_s <= 0.0 || width <= 0) return 0.0;
    const double coding = gt_s <= 5.5 ? 0.8 : 128.0 / 130.0;
    return gt_s * coding / 8.0 * static_cast<double>(width);
}

// Sequential-read roofline of one NVMe drive by link, GB/s. Gen3 and Gen4 x4 are measured
// (2.4 and 6.5 GB/s model-streaming reads); Gen5 is inferred as twice Gen4.
inline double nvme_read_roof_gbps(int gen, int width) noexcept {
    const double x4 = gen <= 0 ? 0.0 : gen == 3 ? 2.4 : gen == 4 ? 6.5 : gen >= 5 ? 13.0 : 0.5;
    if (x4 <= 0.0) return 0.0;
    return width > 0 ? x4 * std::min(width, 4) / 4.0 : x4;
}

// ---- bandwidth model -------------------------------------------------------------------------------

// Copy-engine ceiling measured for host->device expert uploads on a Gen5 x16 Pro B70 (~15 GB/s).
// Narrower or slower links are limited by the link itself, so the estimate is min(link*0.8, ceiling).
inline constexpr double kMeasuredBcsCeilingGbps = 15.0;
inline constexpr double kBcsLinkEfficiency = 0.8;

// EXL3 `mul1` decode throughput per physical core, GB/s of packed expert bytes. The AVX2+F16C path
// measured ~5 GB/s on an 8-core AVX2 desktop (0.6 per core). The shipped CPU-cold kernels are AVX2
// and scalar only, so AVX-512 hosts run the AVX2 path until an AVX-512 kernel lands.
inline constexpr double kCpuColdGbpsPerCoreAvx2 = 0.6;
inline constexpr double kCpuColdGbpsPerCoreScalar = 0.12;
inline constexpr CpuIsa kCpuColdKernelMaxIsa = CpuIsa::Avx2Fma;
inline constexpr int kCpuColdMaxWorkers = 64;
inline constexpr double kMemBandwidthUsable = 0.8;     // share of measured read bandwidth the workers can use
inline constexpr double kCpuAdvantageMargin = 1.25;    // auto needs CPU >= 1.25x BCS, so near-ties stay on PCIe
inline constexpr uint64_t kHostHeadroomBytes = 4ULL << 30;

inline CpuIsa cpu_cold_kernel_isa(CpuIsa host) noexcept {
    return static_cast<int>(host) > static_cast<int>(kCpuColdKernelMaxIsa) ? kCpuColdKernelMaxIsa : host;
}

inline int cpu_cold_workers(const CpuInfo& cpu) noexcept {
    int n = cpu.physical_cores > 0 ? cpu.physical_cores : std::max(1, cpu.logical_cores / 2);
    return std::max(1, std::min(n, kCpuColdMaxWorkers));
}

inline double pcie_bcs_gbps(const GpuTopology& gpu) noexcept {
    // A virtual-bridge reading means the slot link was not found: treat it as unknown, never as 0.2 GB/s.
    const double raw = is_virtual_bridge_link(gpu.pcie_gt_s, gpu.pcie_width) ? 0.0 : pcie_link_raw_gbps(gpu.pcie_gt_s, gpu.pcie_width);
    return raw > 0.0 ? std::min(raw * kBcsLinkEfficiency, kMeasuredBcsCeilingGbps) : kMeasuredBcsCeilingGbps;
}

// Estimated CPU decode rate in GB/s of packed expert bytes, and where the number came from.
struct CpuDecodeEstimate {
    double gbps = 0.0;
    std::string source;   // "cores" (model) | "cores+mem" (model capped by a measured read bandwidth)
};

inline CpuDecodeEstimate estimate_cpu_cold_gbps(const CpuInfo& cpu, double measured_host_read_gbps) {
    const double per_core = cpu_cold_kernel_isa(cpu.isa) == CpuIsa::Scalar ? kCpuColdGbpsPerCoreScalar
                                                                            : kCpuColdGbpsPerCoreAvx2;
    CpuDecodeEstimate e;
    e.gbps = per_core * static_cast<double>(cpu_cold_workers(cpu));
    e.source = "cores";
    if (measured_host_read_gbps > 0.0 && measured_host_read_gbps * kMemBandwidthUsable < e.gbps) {
        e.gbps = measured_host_read_gbps * kMemBandwidthUsable;
        e.source = "cores+mem";
    } else if (measured_host_read_gbps > 0.0) {
        e.source = "cores+mem";
    }
    return e;
}

inline const char* host_memory_tier_name(double measured_read_gbps) noexcept {
    if (measured_read_gbps <= 0.0) return "unknown (not measured)";
    if (measured_read_gbps < 40.0) return "desktop-class (<40 GB/s)";
    if (measured_read_gbps < 100.0) return "workstation-class (40-100 GB/s)";
    return "server-class (>=100 GB/s)";
}

// Short streaming read over a buffer split across `threads`; best of two passes. About 150 ms.
// Returns 0 when the buffer cannot be allocated. Non-deterministic: callers inject it, tests skip it.
inline double measure_host_read_gbps(int threads, size_t total_bytes = 512ULL << 20) {
    threads = std::max(1, std::min(threads, kCpuColdMaxWorkers));
    const size_t per = (total_bytes / static_cast<size_t>(threads)) & ~size_t{63};
    if (per == 0) return 0.0;
    std::vector<std::vector<uint64_t>> bufs;
    try {
        bufs.resize(static_cast<size_t>(threads));
        for (auto& b : bufs) b.assign(per / sizeof(uint64_t), 0x9E3779B97F4A7C15ULL);
    } catch (...) { return 0.0; }
    std::atomic<uint64_t> sink{0};
    double best = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            ts.emplace_back([&, t] {
                const uint64_t* p = bufs[static_cast<size_t>(t)].data();
                const size_t n = bufs[static_cast<size_t>(t)].size();
                uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (size_t i = 0; i + 4 <= n; i += 4) { a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3]; }
                sink.fetch_add(a0 + a1 + a2 + a3, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) best = std::max(best, static_cast<double>(per) * threads / sec / 1e9);
    }
    return sink.load() == 1 ? best + 1e-12 : best;   // keeps the reads observable
}

// ---- model profile and CPU-cold support ------------------------------------------------------------

enum class ModelFormat { Unknown, XeBit, Exl3Mul1, Fp8, Mxfp4, Bf16, Int4, Nvfp4 };

inline const char* model_format_name(ModelFormat f) noexcept {
    switch (f) {
        case ModelFormat::XeBit:    return "xebit";
        case ModelFormat::Exl3Mul1: return "exl3-mul1";
        case ModelFormat::Fp8:      return "fp8";
        case ModelFormat::Mxfp4:    return "mxfp4";
        case ModelFormat::Bf16:     return "bf16";
        case ModelFormat::Int4:     return "int4";
        case ModelFormat::Nvfp4:    return "nvfp4";
        default:                    return "unknown";
    }
}

enum class Engine { Other, Qwen4Moe, DeepSeekV41, GlmFlash, NemoChonk, MuseGlimmer };

inline Engine engine_from_model_type(const std::string& t) noexcept {
    if (t == "qwen4_moe" || t == "qwen4_moe_text" || t == "qwen4_exp" || t == "qwen4_exp_text") return Engine::Qwen4Moe;
    if (t == "deepseek_v41" || t == "deepseek_v41_text") return Engine::DeepSeekV41;
    if (t.rfind("glm", 0) == 0) return Engine::GlmFlash;
    if (t == "nemochonk" || t == "nemochonk_text" || t == "mistral5" || t == "mistral_large5") return Engine::NemoChonk;
    if (t == "muse_glimmer" || t == "muse_glimmer_text") return Engine::MuseGlimmer;
    return Engine::Other;
}

// The standalone EXL3 CPU-cold module (src/exl3_cpu_cold_moe.hpp) evaluates mul1 experts with
// bits2 = 4, 5, 6, 7, 8, 10, 12. The DeepSeek-V4.1 and GLM engines must call it before this flips.
inline constexpr bool kDeepSeekGlmCpuColdWired = false;
inline constexpr bool kExl3CpuColdModuleBits2[13] = {false, false, false, false, true, true, true, true, true,
                                                    false, true, false, true};
// The Qwen4 engine checks each layer: EXL3 bits2 in {4, 6, 8}; XeBit3/XeBit4 experts, not INT8 tiers.
inline constexpr bool qwen4_cpu_cold_bits2(int b) noexcept { return b == 4 || b == 6 || b == 8; }

struct ModelProfile {
    std::string model_type;
    ModelFormat format = ModelFormat::Unknown;
    bool moe = false;
    bool expert_offload = false;     // some routed experts live outside VRAM (cache, host tier, NVMe)
    uint64_t weights_bytes = 0;      // total checkpoint bytes, 0 = unknown
    uint64_t cold_expert_bytes = 0;  // expert bytes that do not fit in VRAM, 0 = unknown
    int exl3_expert_bits2 = 0;       // uniform expert bits2 when known, 0 = unknown / per layer
};

enum class Support { No, PerLayer, Yes };

inline const char* support_name(Support s) noexcept {
    return s == Support::Yes ? "yes" : s == Support::PerLayer ? "per-layer" : "no";
}

struct FormatSupport {
    Support support = Support::No;
    std::string reason;
};

inline FormatSupport cpu_cold_format_support(const ModelProfile& m) {
    auto mk = [](Support s, std::string r) { return FormatSupport{s, std::move(r)}; };
    if (!m.moe) return mk(Support::No, "dense checkpoint: there are no routed experts to run on the CPU");
    const Engine eng = engine_from_model_type(m.model_type);
    const std::string fmt = model_format_name(m.format);
    switch (eng) {
        case Engine::Qwen4Moe:
            if (m.format == ModelFormat::XeBit) {
                return mk(Support::PerLayer, "XeBit3/4.3/4 experts run exactly on the CPU; INT8-tier layers (XeBit6.1/8.6) stay on PCIe");
            }
            if (m.format == ModelFormat::Exl3Mul1) {
                if (m.exl3_expert_bits2 == 0) return mk(Support::PerLayer, "EXL3 mul1 experts with bits2 4, 6 or 8 run on the CPU; other layers stay on PCIe");
                return qwen4_cpu_cold_bits2(m.exl3_expert_bits2)
                           ? mk(Support::Yes, "EXL3 mul1 bits2=" + std::to_string(m.exl3_expert_bits2) + " is supported by the Qwen4 CPU-cold path")
                           : mk(Support::No, "EXL3 bits2=" + std::to_string(m.exl3_expert_bits2) + " is not supported by the Qwen4 CPU-cold path (4, 6, 8 only)");
            }
            return mk(Support::No, "format '" + fmt + "' has no CPU-cold path in the Qwen4 engine");
        case Engine::DeepSeekV41:
        case Engine::GlmFlash: {
            if (m.format != ModelFormat::Exl3Mul1) {
                return mk(Support::No, "the CPU-cold module evaluates EXL3 mul1 experts only; format '" + fmt + "' stays on PCIe");
            }
            if (m.exl3_expert_bits2 != 0) {
                const bool ok = m.exl3_expert_bits2 > 0 && m.exl3_expert_bits2 <= 12 && kExl3CpuColdModuleBits2[m.exl3_expert_bits2];
                if (!ok) return mk(Support::No, "EXL3 bits2=" + std::to_string(m.exl3_expert_bits2) + " is outside the CPU-cold module (4-8, 10, 12)");
            }
            if (!kDeepSeekGlmCpuColdWired) {
                return mk(Support::No, "the EXL3 CPU-cold module exists but this engine does not call it yet; PCIe BCS stays primary");
            }
            return mk(m.exl3_expert_bits2 == 0 ? Support::PerLayer : Support::Yes, "EXL3 mul1 experts run through the CPU-cold module");
        }
        case Engine::NemoChonk:
            if (m.format == ModelFormat::Mxfp4 || m.format == ModelFormat::Unknown) {
                return mk(Support::Yes, "NemoChonk MXFP4 experts support opt-in AVX2+FMA/scalar CPU-cold (off by default)");
            }
            return mk(Support::No, "format '" + fmt + "' has no CPU-cold path in the NemoChonk engine");
        case Engine::MuseGlimmer:
            return mk(Support::No, "Muse Glimmer 1.5 is a dense model: there are no routed experts to run on the CPU");
        default:
            return mk(Support::No, "engine '" + (m.model_type.empty() ? std::string("unknown") : m.model_type) + "' has no CPU-cold path");
    }
}

// ---- --moe-cpu-cold resolution ---------------------------------------------------------------------

enum class CpuColdRequest { Auto, On, Off };

inline const char* cpu_cold_request_name(CpuColdRequest r) noexcept {
    return r == CpuColdRequest::On ? "on" : r == CpuColdRequest::Off ? "off" : "auto";
}

// Strict parser for the CLI/config value. Returns false for anything but auto|on|off.
inline bool parse_cpu_cold_request(const std::string& s, CpuColdRequest& out) noexcept {
    if (s == "auto") { out = CpuColdRequest::Auto; return true; }
    if (s == "on")   { out = CpuColdRequest::On;   return true; }
    if (s == "off")  { out = CpuColdRequest::Off;  return true; }
    return false;
}

struct Alternative {
    std::string policy;
    std::string rejected_because;
};

struct Decision {
    CpuColdRequest requested = CpuColdRequest::Auto;
    bool error = false;               // a forced `on` that cannot run: callers fail closed with `reason`
    bool enabled = false;             // CPU-cold executes cold RAM experts
    std::string policy;               // "pcie-bcs" | "cpu-cold"
    std::string reason;
    std::vector<Alternative> rejected;
    FormatSupport format;
    double cpu_gbps = 0.0;
    double pcie_bcs_gbps = 0.0;
    std::string bandwidth_source;
    std::string env_value;            // value for XE_MOE_CPU_COLD: "1" (exact) or "0"
};

inline std::string fmt1(double v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.1f", v);
    return b;
}

inline Decision resolve_cpu_cold(CpuColdRequest req, const Topology& t, const ModelProfile& m) {
    Decision d;
    d.requested = req;
    d.format = cpu_cold_format_support(m);
    const CpuDecodeEstimate est = estimate_cpu_cold_gbps(t.cpu, t.measured_host_read_gbps);
    d.cpu_gbps = est.gbps;
    d.bandwidth_source = est.source;
    d.pcie_bcs_gbps = pcie_bcs_gbps(t.gpu);

    auto choose_pcie = [&](const std::string& why) {
        d.enabled = false;
        d.policy = "pcie-bcs";
        d.reason = why;
        d.env_value = "0";
    };
    auto reject_cpu = [&](const std::string& why) { d.rejected.push_back({"cpu-cold", why}); };

    if (req == CpuColdRequest::Off) {
        choose_pcie("--moe-cpu-cold off: PCIe BCS moves every cold expert");
        reject_cpu("disabled by request");
        return d;
    }
    auto refuse = [&](const std::string& why) {
        if (req == CpuColdRequest::On) {
            d.error = true;
            d.enabled = false;
            d.policy = "pcie-bcs";
            d.reason = "--moe-cpu-cold on cannot run: " + why;
            d.env_value = "0";
        } else {
            choose_pcie("auto keeps PCIe BCS: " + why);
        }
        reject_cpu(why);
    };

    if (d.format.support == Support::No) { refuse(d.format.reason); return d; }
    if (!m.expert_offload) { refuse("no routed experts live outside VRAM, so nothing is cold (Qwen4 MoE: add --moe-cache-slots auto)"); return d; }
    if (m.cold_expert_bytes > 0) {
        const uint64_t room = t.mem.budget > kHostHeadroomBytes ? t.mem.budget - kHostHeadroomBytes : 0;
        if (room == 0) { refuse("host RAM budget leaves no room for RAM-resident cold experts"); return d; }
    }

    const std::string cmp = "CPU est " + fmt1(d.cpu_gbps) + " GB/s vs PCIe BCS " + fmt1(d.pcie_bcs_gbps) + " GB/s (" + d.bandwidth_source + ")";
    if (req == CpuColdRequest::On) {
        d.enabled = true;
        d.policy = "cpu-cold";
        d.env_value = "1";
        d.reason = "--moe-cpu-cold on: " + cmp + (d.cpu_gbps < d.pcie_bcs_gbps ? "; forced although the CPU is slower than PCIe" : "");
        d.rejected.push_back({"pcie-bcs", "overridden by --moe-cpu-cold on"});
        return d;
    }
    if (d.cpu_gbps >= kCpuAdvantageMargin * d.pcie_bcs_gbps) {
        d.enabled = true;
        d.policy = "cpu-cold";
        d.env_value = "1";
        d.reason = "CPU decodes cold experts faster than PCIe moves them: " + cmp;
        d.rejected.push_back({"pcie-bcs", "CPU is at least 1.25x faster, so PCIe weight traffic is skipped"});
    } else {
        choose_pcie("PCIe BCS is not slower than the CPU by the 1.25x margin: " + cmp);
        reject_cpu("CPU is not 1.25x faster than PCIe BCS");
    }
    return d;
}

// True when `auto` is decided by the core model alone and a bandwidth probe would change nothing.
// The probe only matters when the core model says "on": memory bandwidth can then cap it below PCIe.
inline bool cpu_cold_wants_bandwidth_probe(const Topology& t, const ModelProfile& m) {
    Topology probe_free = t;
    probe_free.measured_host_read_gbps = 0.0;
    return resolve_cpu_cold(CpuColdRequest::Auto, probe_free, m).enabled;
}

// ---- recommendation --------------------------------------------------------------------------------

struct Recommendation {
    std::string profile;                // stable id of the matrix row
    std::string model;
    std::string quant;
    std::string command;                // copy-paste `xe-serve serve ...`
    std::vector<std::string> notes;
};

inline uint64_t gib(uint64_t bytes) { return bytes >> 30; }

inline std::string host_cache_gb(const HostMemory& mem) {
    const uint64_t total_gib = gib(mem.total ? mem.total : mem.budget);
    return std::to_string(total_gib > 32 ? total_gib - 24 : std::max<uint64_t>(8, total_gib / 2));
}

// Rows follow the Quick Card Picker (Qwen4-35B-A3B) and the giant-MoE matrix in
// skills/xe-serve-model-playbooks/large-moe-shared.md. VRAM is per card.
inline Recommendation recommend(const Topology& t, const ModelProfile& m, const Decision& cold) {
    Recommendation r;
    const uint64_t vram = gib(t.gpu.vram_bytes);
    const int gpus = std::max(1, t.gpu.count);
    const uint64_t ram_gib = gib(t.mem.total ? t.mem.total : t.mem.budget);
    const Engine eng = engine_from_model_type(m.model_type);
    std::string cc;
    if (cold.requested != CpuColdRequest::Off && cold.enabled) cc = " --moe-cpu-cold on";

    if (eng == Engine::MuseGlimmer) {
        const uint64_t total_vram = vram * static_cast<uint64_t>(gpus);
        const bool is_bf16 = (m.format == ModelFormat::Bf16) ||
                             (m.format == ModelFormat::Unknown && m.weights_bytes > (40ULL << 30));
        const bool is_nvfp4 = (m.format == ModelFormat::Nvfp4);
        if (is_bf16) {
            r.model = "Muse-Glimmer-1.5-30B";
            r.quant = "BF16 (~56 GiB LLM)";
        } else if (is_nvfp4) {
            r.model = "Muse-Glimmer-1.5-30B-NVFP4";
            r.quant = "NVFP4 (~16 GiB)";
        } else {
            r.model = "Muse-Glimmer-1.5-30B-INT4";
            r.quant = "INT4 QAT fractional_q4 gs=256 (~14.1 GiB LLM, 16.0 GB w/ vision)";
        }
        std::string cmd = "xe-serve serve --model <model-dir>";
        if (gpus >= 3) {
            r.profile = "muse-glimmer-15-multi-pp";
            cmd += " --pp auto --devices all --max-seq 1048576";
            if (is_bf16 && total_vram < 72) cmd += " --kv-quant int4 --no-vision";
            else if (!is_bf16 && total_vram < 36) cmd += " --kv-quant int4";
        } else if (gpus == 2) {
            if (is_bf16 && total_vram < 72) {
                r.profile = "muse-glimmer-15-2gpu-pp-bf16";
                cmd += " --pp auto --devices all --kv-quant int4 --max-seq 262144 --no-vision";
                if (total_vram < 60) {
                    r.notes.push_back("BF16 30B (~56 GiB) needs at least 2x 32 GB (64 GB total) VRAM; prefer INT4 QAT or EXL3 on smaller rigs.");
                }
            } else {
                r.profile = "muse-glimmer-15-2gpu-tp";
                cmd += " --tp 2 --dflash <assistant-dir> --dflash-k 15 --max-seq 1048576";
                if (total_vram < 36 || is_bf16) cmd += " --kv-quant int4";
                if (vram < 15) cmd += " --no-vision";
                if (total_vram < 22) {
                    r.notes.push_back("Dense INT4 + DFlash-2 needs at least 2x 12 GB (24 GB total) for --tp 2.");
                }
            }
        } else if (vram >= 28) {
            r.profile = "muse-glimmer-15-32gb";
            cmd += " --dflash <assistant-dir> --dflash-k 15 --kv-quant int4 --max-seq 262144";
            r.notes.push_back("100% resident (~14.1 GiB INT4 LLM + ~1.8 GiB DFlash-2 + ~1.0 GiB Q4 KV @ 256K). For 1M single-card context, raise --max-seq 1048576 (~3.9 GiB Q4 KV).");
        } else if (vram >= 20) {
            r.profile = "muse-glimmer-15-24gb";
            cmd += " --dflash <assistant-dir> --dflash-k 15 --kv-quant int4 --max-seq 262144";
            r.notes.push_back("100% resident (~14.1 GiB INT4 LLM + ~1.8 GiB DFlash-2 + ~1.0 GiB Q4 KV @ 256K).");
        } else if (vram >= 14) {
            r.profile = "muse-glimmer-15-16gb";
            cmd += " --kv-quant int4 --max-seq 65536 --no-vision";
            r.notes.push_back("100% resident on 16 GB (~14.1 GiB INT4 LLM + ~0.25 GiB Q4 KV @ 64K; vision and DFlash-2 omitted for 16 GB headroom).");
            if (is_nvfp4) {
                r.notes.push_back("NVFP4 (~16 GiB) is tight on 16 GB VRAM; prefer Muse-Glimmer-1.5-30B-INT4 (~14.1 GiB LLM) with --no-vision.");
            }
        } else {
            r.profile = "muse-glimmer-15-insufficient-vram";
            cmd += " --kv-quant int4 --max-seq 65536 --no-vision";
            r.notes.push_back("Dense checkpoint (~14.1 GiB INT4 LLM, no MoE offload) exceeds a single 10-12 GB card; use 1x 16 GB (Pro B50) or 2x 12 GB (2x B580 --tp 2).");
        }
        r.command = cmd;
        if (is_bf16 && total_vram < 56) {
            r.notes.push_back("BF16 checkpoint (~56 GiB LLM) exceeds available VRAM; use Muse-Glimmer-1.5-30B-INT4 (~14.1 GiB), NVFP4 (~16 GiB), or 2x 32 GB / 4x GPUs.");
        }
        r.notes.push_back("KV cache uses only 13 global NoPE layers (2 KV heads x 128; 39 SWA-2048 layers = fixed ~40 MiB): BF16 ~13.0 GiB @ 1M (~3.25 GiB @ 256K), Q4 int4 ~3.9 GiB @ 1M (~1.0 GiB @ 256K).");
        r.notes.push_back("Dense model (no MoE offload): CPU-cold stays off.");
        return r;
    }

    if (eng == Engine::NemoChonk) {
        const bool is_exl3 = (m.format == ModelFormat::Exl3Mul1);
        const bool is_flash = is_exl3 ? (m.weights_bytes > (90ULL << 30)) : (m.weights_bytes > (120ULL << 30));
        const uint64_t total_vram = vram * static_cast<uint64_t>(gpus);
        r.profile = is_flash ? "nemochonk-flash-422b" : "nemochonk-nano-95b";
        if (is_exl3) {
            r.model = is_flash ? "Mistral 5 / NemoChonk Flash 422B-A24B EXL3" : "Mistral 5 / NemoChonk Nano 95B-A7B EXL3";
            r.quant = "EXL3 mul1";
        } else {
            r.model = is_flash ? "Mistral 5 / NemoChonk Flash 422B-A24B MXFP4" : "Mistral 5 / NemoChonk Nano 95B-A7B MXFP4";
            r.quant = "Native MXFP4 + FP8 dense";
        }
        std::string cmd = "xe-serve serve --model <model-dir>";
        if (is_flash) {
            const std::string hot_flag = is_exl3 ? "" : " --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp";
            if (total_vram >= 248) {
                cmd += " --pp auto --devices all --mtp-k 3 --max-seq 262144";
            } else if (gpus >= 4) {
                cmd += " --pp auto --devices all --moe-host-gb " + host_cache_gb(t.mem) +
                       " --mtp-k 3" + hot_flag + " --max-seq 131072";
            } else if (gpus == 2 && total_vram >= 56) {
                const uint64_t safe_h = (ram_gib <= 68)
                    ? std::min<uint64_t>(42, ram_gib > 22 ? ram_gib - 20 : 16)
                    : std::min<uint64_t>(190, ram_gib > 24 ? (uint64_t)(ram_gib * 78ULL / 100ULL) : 42);
                cmd += " --tp 2 --moe-host-gb " + std::to_string(safe_h) +
                       " --mtp-k 3" + hot_flag + " --max-seq 65536";
            } else {
                if (gpus > 1) cmd += " --pp auto --devices all";
                cmd += " --moe-host-gb " + host_cache_gb(t.mem) +
                       " --mtp-k 3" + hot_flag + " --max-seq 65536";
            }
        } else if (is_exl3) {
            if (gpus == 2 && (!m.expert_offload || total_vram >= 56)) {
                cmd += " --tp 2 --mtp-k 3 --max-seq 262144";
            } else if (!m.expert_offload) {
                if (gpus > 1) cmd += " --pp auto --devices all";
                cmd += " --mtp-k 3 --max-seq 262144";
            } else {
                if (gpus > 1) cmd += " --pp auto --devices all";
                const uint64_t need_gb = std::max<uint64_t>(8ULL, (m.cold_expert_bytes + (2ULL << 30)) >> 30);
                const uint64_t max_h = std::max<uint64_t>(4ULL, std::max<uint64_t>(ram_gib / 2, (ram_gib > 14) ? (ram_gib - 14) : 0ULL));
                const uint64_t rec_h = std::min<uint64_t>(need_gb, max_h);
                cmd += " --moe-host-gb " + std::to_string(rec_h) + " --mtp-k 3 --max-seq 262144";
            }
        } else {
            if (gpus == 2 && total_vram >= 56) {
                cmd += " --tp 2 --mtp-k 3 --max-seq 262144";
            } else if (gpus >= 3 && total_vram >= 66) {
                cmd += " --pp auto --devices all --mtp-k 3 --max-seq 262144";
            } else {
                if (gpus > 1) cmd += " --pp auto --devices all";
                cmd += " --moe-host-gb " + host_cache_gb(t.mem) +
                       " --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/nano95b.nchp --max-seq 131072";
            }
        }
        if (!is_exl3 && m.expert_offload && !cc.empty()) cmd += cc;
        r.command = cmd;
        if (!is_exl3 && m.expert_offload && !cold.enabled) {
            r.notes.push_back("CPU-cold stays off by default; opt in with --moe-cpu-cold on (or XE_MOE_CPU_COLD=1) only on fast AVX2+FMA CPUs if 3-tier RAM-bound.");
        }
        if (is_exl3 && m.expert_offload) {
            r.notes.push_back("EXL3 missing experts pre-pack into pinned host RAM at load time (0 disk reads after load when --moe-host-gb covers the spill).");
        }
        if (t.storage.kind == StorageKind::Nvme && t.storage.nvme_gen == 3) r.notes.push_back("NVMe Gen3 reads about 2.4 GB/s; Gen4 reads about 6.5 GB/s.");
        if (t.storage.kind == StorageKind::Ssd || t.storage.kind == StorageKind::Hdd) r.notes.push_back("Cold experts stream from the models directory; SATA and HDD are several times slower than NVMe.");
        return r;
    }

    const bool giant = eng == Engine::DeepSeekV41 || eng == Engine::GlmFlash;
    if (giant) {
        r.profile = eng == Engine::DeepSeekV41 ? "giant-moe-deepseek-v41" : "giant-moe-glm-flash";
        r.model = eng == Engine::DeepSeekV41 ? "DeepSeek-V4.1-Flash 1214 EXL3 2.5bpw + matching Engram" : "GLM-5.3-Flash EXL3 2.5bpw";
        r.quant = "EXL3 mul1 2.5 bpw";
        std::string cmd = "xe-serve serve --model <model-dir>";
        if (eng == Engine::DeepSeekV41) cmd += " --engram-dir <engram-dir>";
        if (gpus > 1) cmd += " --pp auto --devices all";
        cmd += " --moe-host-gb " + host_cache_gb(t.mem);
        if (eng == Engine::DeepSeekV41) cmd += std::string(" --max-seq ") + (gpus > 1 ? "131072" : "65536") + " --dspark 5 --compact-threshold 0.85";
        r.command = cmd;
        if (t.storage.kind == StorageKind::Nvme && t.storage.nvme_gen == 3) r.notes.push_back("NVMe Gen3 reads about 2.4 GB/s; Gen4 reads about 6.5 GB/s. Keep more experts in RAM or move the models to a Gen4 drive.");
        if (t.storage.kind == StorageKind::Ssd || t.storage.kind == StorageKind::Hdd) r.notes.push_back("Cold experts stream from the models directory; SATA and HDD are several times slower than NVMe.");
        if (ram_gib < 64) r.notes.push_back("Below 64 GiB RAM the host expert tier is small; expect most cold experts to stream from NVMe.");
        return r;
    }

    // Qwen3.8-Flash-Next 180B-class checkpoints are sized from the actual census rather than
    // the 35B one-card recipe. A single 32 GB card keeps the dense spine resident and streams the
    // routed experts through the RAM/NVMe cache; two cards use the pipeline census planner, which
    // decides resident-vs-cache from the real per-layer bytes and device reserve.
    const bool flash180 = (m.model_type == "qwen4_exp" || m.model_type == "qwen4_exp_text");
    if (flash180) {
        r.model = "Qwen3.8-Flash-Next 180B";
        r.quant = m.format == ModelFormat::Exl3Mul1 ? "EXL3 mul1" : (m.format == ModelFormat::XeBit ? "XeBit3" : model_format_name(m.format));
        const double weights_gib = m.weights_bytes ? (double)m.weights_bytes / (double)(1ULL << 30) : 0.0;
        std::string flags;
        if (gpus >= 2) {
            r.profile = "qwen38-flashnext-180b-2gpu-pp";
            flags = " --pp auto --devices all --max-concurrent 1 --kv-quant k8v4 --max-seq 262144 --no-vision";
            if (weights_gib > 0.0) {
                std::ostringstream ns;
                ns.setf(std::ios::fixed); ns << std::setprecision(1) << weights_gib;
                r.notes.push_back("Checkpoint census is " + ns.str() + " GiB; --pp auto validates the resident/cached split against each card's reserve.");
            }
        } else {
            r.profile = "qwen38-flashnext-180b-32gb-cache";
            flags = " --moe-cache-slots auto --moe-host-gb " + host_cache_gb(t.mem) +
                    " --mtp-k 2 --kv-quant k8v4 --max-seq 262144 --no-vision";
            if (weights_gib > 0.0 && vram > 0) {
                const double cold_gib = weights_gib - 0.85 * (double)vram;
                if (cold_gib > 0.0) {
                    std::ostringstream ns;
                    ns.setf(std::ios::fixed); ns << std::setprecision(1) << cold_gib;
                    r.notes.push_back("About " + ns.str() + " GiB of routed experts are outside one 32 GB card; keep the host tier in RAM for best decode.");
                }
            }
        }
        if (flags.find("--moe-cache-slots") != std::string::npos) flags += cc;
        r.command = "xe-serve serve --model <model-dir>" + flags;
        if (ram_gib < 64) r.notes.push_back("64 GiB host RAM is the practical minimum for the 180B expert cache plus the native PLE sidecar.");
        return r;
    }

    // Qwen4-35B-A3B EXL3 (default family).
    r.model = "Qwen4-35B-A3B";
    std::string flags;
    if (gpus >= 2) {
        r.profile = "qwen4-2gpu-tp";
        r.quant = "EXL3 4.17";
        flags = " --tp 2 --tp-collective-dtype int8 --max-concurrent 4 --mtp-k 3 --max-seq 1048576";
    } else if (vram >= 28) {
        r.profile = "qwen4-32gb";
        r.quant = "EXL3 4.17";
        flags = " --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2";
    } else if (vram >= 20) {
        r.profile = "qwen4-24gb";
        r.quant = "EXL3 4.17";
        flags = " --max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072";
    } else if (vram >= 14) {
        r.profile = "qwen4-16gb";
        r.quant = "EXL3 4.17 (3.65 on 16 GiB RAM)";
        flags = " --moe-cache-slots auto --moe-host-gb " + std::string(ram_gib >= 32 ? "16" : "14") +
                " --mtp-k 2 --kv-quant int8 --max-seq 131072 --mtp-weights <mtp_1207_xebit4.safetensors>";
    } else if (vram >= 11) {
        r.profile = "qwen4-12gb";
        r.quant = "EXL3 3.65";
        flags = " --moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --mtp-weights <mtp_1207_xebit4.safetensors>";
    } else {
        r.profile = "qwen4-10gb";
        r.quant = "EXL3 3.17";
        flags = " --moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --kv-quant int8 --max-seq 32768 --no-vision --mtp-weights <mtp_1207_xebit4.safetensors>";
    }
    if (vram > 0 && vram < 14 && ram_gib > 0 && ram_gib < 20) {
        flags += " --ngram-table <ngram_lm4_row128.bin> --prefix-cache-mb 1024";
        r.notes.push_back("16 GB-class RAM: LM4 PLE table keeps the N-gram engram at 9.54 GiB.");
    }
    if (flags.find("--moe-cache-slots") != std::string::npos) flags += cc;
    r.command = "xe-serve serve --model <model-dir>" + flags;
    if (t.cpu.isa == CpuIsa::Scalar && t.cpu.logical_cores > 0) r.notes.push_back("No AVX2+FMA detected: CPU-cold stays off and cold experts use PCIe BCS.");
    return r;
}

}  // namespace xe2::hwpolicy
