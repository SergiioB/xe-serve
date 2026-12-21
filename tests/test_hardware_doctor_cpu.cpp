// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for `xe-serve doctor`: synthetic Linux sysfs/procfs/dev fixtures cover
// healthy workstations, display/ReBAR/PCIe/i915/SATA traps, degraded containers, JSON escaping,
// kernel-pack integrity, and exact remediation text without requiring root or a GPU.

#include "../src/hardware_doctor.hpp"
#include "../src/json_mini.hpp"

#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace xe2::doctor;
namespace fs = std::filesystem;

static int g_fail = 0;
static int g_checks = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

struct Fixture {
    fs::path root;
    fs::path sys;
    fs::path proc;
    fs::path dev;
    fs::path etc;
    fs::path models;
    fs::path kernels;

    explicit Fixture(const std::string& name) {
        root = fs::temp_directory_path() / ("xe-doctor-fixture-" + name + "-" + std::to_string(static_cast<long long>(::getpid())));
        sys = root / "sys";
        proc = root / "proc";
        dev = root / "dev";
        etc = root / "etc";
        models = root / "models";
        kernels = root / "kernels";
        for (const fs::path& p : {sys / "class" / "drm", proc / "sys" / "vm", dev / "dri", etc, models, kernels}) {
            fs::create_directories(p);
        }
    }

    ~Fixture() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

static void write_file(const fs::path& path, const std::string& text, mode_t mode = 0644) {
    fs::create_directories(path.parent_path());
    {
        std::ofstream f(path, std::ios::binary);
        f << text;
    }
    ::chmod(path.c_str(), mode);
}

static void write_u64(const fs::path& path, uint64_t value) {
    write_file(path, std::to_string(value) + "\n");
}

struct GpuSpec {
    std::string card = "card0";
    std::string bdf = "0000:03:00.0";
    uint32_t device_id = 0xE220;
    std::string driver = "xe";
    bool connected = false;
    std::string cur_speed = "16.0 GT/s PCIe";
    std::string max_speed = "16.0 GT/s PCIe";
    int cur_width = 16;
    int max_width = 16;
    uint64_t bar2_bytes = 32ULL << 30;
    uint64_t vram_bytes = 32ULL << 30;
    uint64_t power_cap_uw = 190000000;
    uint64_t power_max_uw = 190000000;
    uint64_t temp_millic = 43000;
};

static void make_gpu(Fixture& f, const GpuSpec& spec) {
    const fs::path pci = f.sys / "devices" / "pci0000:00" / spec.bdf;
    const fs::path carddir = pci / "drm" / spec.card;
    const fs::path conn = carddir / (spec.card + "-DP-1");
    fs::create_directories(conn);
    write_file(conn / "status", spec.connected ? "connected\n" : "disconnected\n");

    write_file(pci / "vendor", "0x8086\n");
    write_file(pci / "device", "0x" + [] (uint32_t v) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%04x", v);
        return std::string(buf);
    }(spec.device_id) + "\n");
    write_file(pci / "current_link_speed", spec.cur_speed + "\n");
    write_file(pci / "max_link_speed", spec.max_speed + "\n");
    write_file(pci / "current_link_width", "x" + std::to_string(spec.cur_width) + "\n");
    write_file(pci / "max_link_width", "x" + std::to_string(spec.max_width) + "\n");
    write_u64(pci / "mem_info_vram_total", spec.vram_bytes);

    const uint64_t bar0_end = 0x1000ULL + 16ULL * 1024ULL * 1024ULL - 1ULL;
    const uint64_t bar2_start = 0x0000004000000000ULL;
    std::ostringstream resource;
    resource << "0x0000000000001000 0x" << std::hex << bar0_end << " 0x000000000014220c\n";
    resource << "0x0000000000000000 0x0000000000000000 0x0000000000000000\n";
    resource << "0x" << std::hex << bar2_start << " 0x" << (bar2_start + spec.bar2_bytes - 1ULL) << " 0x000000000014220c\n";
    write_file(pci / "resource", resource.str());

    write_u64(pci / "hwmon" / "hwmon0" / "power1_cap", spec.power_cap_uw);
    write_u64(pci / "hwmon" / "hwmon0" / "power1_max", spec.power_max_uw);
    write_u64(pci / "hwmon" / "hwmon0" / "temp1_input", spec.temp_millic);

    const fs::path driver_dir = f.sys / "bus" / "pci" / "drivers" / spec.driver;
    fs::create_directories(driver_dir);
    fs::create_symlink(driver_dir, pci / "driver");
    fs::create_symlink(pci, carddir / "device");
    fs::create_symlink(carddir, f.sys / "class" / "drm" / spec.card);
    fs::create_symlink(conn, f.sys / "class" / "drm" / (spec.card + "-DP-1"));
}

static void make_host_proc(Fixture& f, uint64_t total_gib, uint64_t avail_gib, uint64_t swap_gib, uint64_t max_map_count) {
    write_file(f.proc / "meminfo",
               "MemTotal:       " + std::to_string(total_gib * 1024ULL * 1024ULL) + " kB\n"
               "MemFree:         1048576 kB\n"
               "MemAvailable:   " + std::to_string(avail_gib * 1024ULL * 1024ULL) + " kB\n"
               "SwapTotal:      " + std::to_string(swap_gib * 1024ULL * 1024ULL) + " kB\n"
               "SwapFree:       " + std::to_string(swap_gib * 1024ULL * 1024ULL) + " kB\n");
    write_file(f.proc / "sys" / "vm" / "max_map_count", std::to_string(max_map_count) + "\n");
}

static void make_groups(Fixture& f) {
    write_file(f.etc / "group", "video:x:985:\nrender:x:984:\n");
}

static void make_render_nodes(Fixture& f, int count, mode_t mode = 0660) {
    for (int i = 0; i < count; ++i) {
        write_file(f.dev / "dri" / ("renderD" + std::to_string(128 + i)), "node", mode);
    }
}

static void make_kernel_pack(Fixture& f, bool sha_manifest = true) {
    std::ostringstream manifest;
    for (const std::string& name : required_kernel_files()) {
        const std::string bytes = "kernel:" + name + "\n";
        write_file(f.kernels / name, bytes);
        if (sha_manifest) manifest << sha256_hex_text(bytes) << "  " << name << "\n";
    }
    if (sha_manifest) write_file(f.kernels / "SHA256SUMS", manifest.str());
}

static void make_mounts(Fixture& f, const std::string& source) {
    write_file(f.proc / "mounts", source + " " + f.models.string() + " ext4 rw,relatime 0 0\n");
}

static Options opts_for(Fixture& f, int l0_count = 0) {
    Options o;
    o.roots.sys_root = f.sys.string();
    o.roots.proc_root = f.proc.string();
    o.roots.dev_root = f.dev.string();
    o.roots.etc_root = f.etc.string();
    o.kernel_dir = f.kernels.string();
    o.models_dir = f.models.string();
    o.group_probe = [] { return std::vector<int>{984, 985}; };
    o.memlock_probe = [] { return UINT64_MAX; };
    o.level_zero_probe = [l0_count] { return l0_count; };
    o.storage_free_probe = [](const std::string&) { return 512ULL << 30; };
    o.odirect_probe = [](const std::string&, std::string&) { return true; };
    o.access_probe = [](const std::string&) { return true; };
    return o;
}

static const Check* find_check(const Report& r, const std::string& id) {
    for (const Check& c : r.checks) if (c.id == id) return &c;
    return nullptr;
}

static void expect_status(const Report& r, const std::string& id, Status want) {
    const Check* c = find_check(r, id);
    check(c != nullptr, id + " exists");
    if (c) check(c->status == want, id + " status is " + std::string(status_name(want)) + " (got " + status_name(c->status) + ": " + c->summary + ")");
}

static void test_zfs_recordsize() {
    Fixture f("zfs");
    Options o = opts_for(f);
    const auto mounts = f.proc / "mounts";
    const std::string dataset = "pool/models " + f.models.string() + " zfs rw 0 0\n";
    write_file(mounts, dataset);
    uint64_t bytes = 131072;
    o.block_size_probe = [&](const std::string&) { return bytes; };
    const auto large = collect_report(o);
    expect_status(large, "storage.zfs_recordsize", Status::Warn);
    const auto* c = find_check(large, "storage.zfs_recordsize");
    check(c && c->fix.find("zfs create -o recordsize=4K") != std::string::npos, "ZFS remedy");
    for (bytes = 4096; bytes <= 16384; bytes *= 4)
        expect_status(collect_report(o), "storage.zfs_recordsize", Status::Pass);
    make_mounts(f, "/dev/nvme0n1p2");
    bytes = 4096;
    check(!find_check(collect_report(o), "storage.zfs_recordsize"), "ext4 has no ZFS advisory");

    o.ngram_table = (f.models / "tables" / "ple.bin").string();
    write_file(o.ngram_table, "table");
    write_file(mounts, "pool/ple " + (f.models / "tables").string() + " zfs rw 0 0\n"
                       "/dev/nvme0n1p2 " + f.models.string() + " ext4 rw 0 0\n");
    bytes = 131072;
    const auto nested = collect_report(o);
    expect_status(nested, "storage.zfs_ngram", Status::Warn);
    check(!find_check(nested, "storage.zfs_recordsize"), "large ext4 block is not a ZFS warning");
}

static void test_sha256_vector() {
    check(sha256_hex_text("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 known answer for empty input");
    check(sha256_hex_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 known answer for abc");
    check(sha256_hex_text(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
          "SHA-256 known answer for one million a bytes");
}

static void test_healthy_dual_b70_nvme() {
    Fixture f("healthy");
    GpuSpec a;
    make_gpu(f, a);
    GpuSpec b;
    b.card = "card1";
    b.bdf = "0000:04:00.0";
    make_gpu(f, b);
    make_host_proc(f, 64, 48, 8, 1048576);
    make_groups(f);
    make_render_nodes(f, 2);
    make_kernel_pack(f);
    make_mounts(f, "/dev/nvme0n1p2");
    write_file(f.sys / "block" / "nvme0n1" / "queue" / "rotational", "0\n");

    Options o = opts_for(f, 2);
    const Report r = collect_report(o);
    check(r.exit_code == 0, "healthy fixture exits 0");
    check(r.fail_count == 0, "healthy fixture has zero FAIL checks");
    check(r.warn_count == 0, "healthy fixture has zero WARN checks");
    check(r.pass_count == static_cast<int>(r.checks.size()), "healthy fixture every check PASS");
    expect_status(r, "gpu.battlemage", Status::Pass);
    expect_status(r, "gpu.card0.display", Status::Pass);
    expect_status(r, "gpu.card1.pcie", Status::Pass);
    expect_status(r, "gpu.card1.rebar", Status::Pass);
    expect_status(r, "drm.render_nodes", Status::Pass);
    expect_status(r, "level_zero.visibility", Status::Pass);
    expect_status(r, "storage.tier", Status::Pass);
    expect_status(r, "storage.odirect", Status::Pass);
    expect_status(r, "kernels.pack", Status::Pass);
    const Check* kp = find_check(r, "kernels.pack");
    const size_t want_files = required_kernel_stems().size() * 3;
    check(kp && kp->detail.find("Verified " + std::to_string(want_files) + " files") != std::string::npos,
          "healthy kernel pack SHA256SUMS verifies all required files");
}

static void test_trap_b580_fixture() {
    Fixture f("traps");
    GpuSpec bad;
    bad.device_id = 0xE20B;
    bad.driver = "i915";
    bad.connected = true;
    bad.cur_speed = "8.0 GT/s PCIe";
    bad.max_speed = "16.0 GT/s PCIe";
    bad.cur_width = 4;
    bad.max_width = 16;
    bad.bar2_bytes = 256ULL << 20;
    bad.vram_bytes = 12ULL << 30;
    bad.power_cap_uw = 100000000;
    bad.power_max_uw = 190000000;
    bad.temp_millic = 92000;
    make_gpu(f, bad);
    make_host_proc(f, 16, 8, 0, 65530);
    make_groups(f);
    make_render_nodes(f, 1, 0000);
    make_mounts(f, "/dev/sda1");
    write_file(f.sys / "block" / "sda" / "queue" / "rotational", "0\n");
    write_file(f.kernels / "xe2_ops.spv", "only-one-file");

    Options o = opts_for(f, 0);
    o.group_probe = [] { return std::vector<int>{}; };
    o.memlock_probe = [] { return 64ULL << 20; };
    o.storage_free_probe = [](const std::string&) { return 48ULL << 30; };
    o.access_probe = [](const std::string&) { return false; };
    const Report r = collect_report(o);
    check(r.exit_code == 1, "trap fixture exits 1");
    expect_status(r, "gpu.card0.driver", Status::Fail);
    expect_status(r, "gpu.card0.display", Status::Warn);
    expect_status(r, "gpu.card0.pcie", Status::Warn);
    expect_status(r, "gpu.card0.rebar", Status::Warn);
    expect_status(r, "gpu.card0.power", Status::Warn);
    expect_status(r, "gpu.card0.temperature", Status::Warn);
    expect_status(r, "drm.render_nodes", Status::Fail);
    expect_status(r, "level_zero.visibility", Status::Fail);
    expect_status(r, "host.memory", Status::Warn);
    expect_status(r, "host.max_map_count", Status::Warn);
    expect_status(r, "host.memlock", Status::Warn);
    expect_status(r, "host.swap", Status::Warn);
    expect_status(r, "storage.tier", Status::Warn);
    expect_status(r, "storage.free", Status::Warn);
    expect_status(r, "kernels.pack", Status::Fail);

    const Check* display = find_check(r, "gpu.card0.display");
    check(display && display->detail.find("nearly in half") != std::string::npos && display->detail.find("#29") != std::string::npos,
          "display diagnostic cites the #29 throughput trap");
    check(display && display->fix.find("Move the monitor cable") != std::string::npos,
          "display diagnostic has actionable monitor remediation");
    const Check* driver = find_check(r, "gpu.card0.driver");
    check(driver && driver->summary.find("i915") != std::string::npos && driver->fix.find("readlink /sys/class/drm/card0/device/driver") != std::string::npos,
          "i915 diagnostic and driver verification remediation");
    const Check* pcie = find_check(r, "gpu.card0.pcie");
    check(pcie && pcie->detail.find("8.0 GT/s PCIe x4") != std::string::npos && pcie->detail.find("16.0 GT/s PCIe x16") != std::string::npos,
          "PCIe downgrade reports exact current and maximum link");
    const Check* rebar = find_check(r, "gpu.card0.rebar");
    check(rebar && rebar->detail.find("256 MiB") != std::string::npos && rebar->fix.find("Above 4G Decoding") != std::string::npos,
          "ReBAR-off diagnostic reports 256 MiB aperture and BIOS remediation");
    const Check* render = find_check(r, "drm.render_nodes");
    check(render && render->fix == "sudo usermod -aG render,video $USER && newgrp render",
          "render-node remediation is the exact one-line group fix");
    const Check* lz = find_check(r, "level_zero.visibility");
    check(lz && lz->fix.find("libze1 intel-level-zero-gpu") != std::string::npos,
          "Level-Zero remediation names runtime packages");
    const Check* maxmap = find_check(r, "host.max_map_count");
    check(maxmap && maxmap->fix.find("vm.max_map_count=1048576") != std::string::npos,
          "max_map_count remediation is copy-pasteable");
    const Check* storage = find_check(r, "storage.tier");
    check(storage && storage->summary.find("SATA/SAS SSD") != std::string::npos && storage->detail.find("DeepSeek-V4.1") != std::string::npos,
          "SATA storage warning names the DeepSeek streaming hazard");
    const Check* kernels = find_check(r, "kernels.pack");
    const size_t want_missing = required_kernel_stems().size() * 3 - 1;
    check(kernels && kernels->detail.find(std::to_string(want_missing) + " missing") != std::string::npos && kernels->fix == "./install.sh --install-bin",
          "kernel-pack diagnostic counts missing files and gives installer remediation");
}

static void test_kernel_sha_mismatch() {
    Fixture f("sha");
    make_kernel_pack(f);
    write_file(f.kernels / "xe2_ops.spv", "corrupted\n");
    make_host_proc(f, 64, 48, 8, 1048576);
    make_groups(f);
    make_render_nodes(f, 1);
    GpuSpec gpu;
    make_gpu(f, gpu);
    make_mounts(f, "/dev/nvme0n1p2");
    write_file(f.sys / "block" / "nvme0n1" / "queue" / "rotational", "0\n");
    Options o = opts_for(f, 1);
    const Report r = collect_report(o);
    expect_status(r, "kernels.pack", Status::Fail);
    const Check* kp = find_check(r, "kernels.pack");
    check(kp && kp->detail.find("SHA-256 mismatches") != std::string::npos && kp->detail.find("xe2_ops.spv") != std::string::npos,
          "SHA256SUMS mismatch names the corrupted kernel file");
}

static void test_degraded_missing_sysfs() {
    Fixture f("degraded");
    std::error_code ec;
    fs::remove_all(f.sys / "class" / "drm", ec);
    make_host_proc(f, 64, 48, 8, 1048576);
    Options o = opts_for(f, 0);
    o.kernel_dir.clear();
    o.models_dir.clear();
    const Report r = collect_report(o);
    check(!r.checks.empty(), "degraded fixture still emits checks");
    check(r.exit_code == 1, "degraded fixture exits 1 because GPU stack is absent");
    expect_status(r, "drm.sysfs", Status::Fail);
    expect_status(r, "gpu.intel", Status::Fail);
    expect_status(r, "drm.render_nodes", Status::Fail);
    const std::string json = report_json(r);
    JsonVal parsed;
    check(JsonParser::try_parse_strict(json, parsed), "degraded JSON remains strict-valid");
}

static void test_json_escaping_and_schema() {
    Report r;
    add_check(r, "escape.test", "json", Status::Warn,
              "quotes \" and backslash \\ and newline\nplus ctrl \x01",
              "detail with UTF-8 xe-serve ✓ and\ttabs", "fix \"quoted\"");
    r.exit_code = 0;
    const std::string json = report_json(r);
    JsonVal j;
    check(JsonParser::try_parse_strict(json, j), "doctor JSON parses strictly with escaped special characters");
    check(j.at("schema").as_str() == "xe-serve.doctor.v1", "JSON schema marker");
    check(j.at("summary").at("warn").as_int() == 1, "JSON summary warn count");
    const JsonVal& c = j.at("checks").arr.at(0);
    check(c.at("id").as_str() == "escape.test", "JSON check id round-trip");
    check(c.at("summary").as_str().find("newline\nplus ctrl") != std::string::npos, "JSON newline/control escape round-trip");
    check(c.at("fix").as_str() == "fix \"quoted\"", "JSON fix quote round-trip");
}

static void test_human_badges() {
    Report r;
    add_check(r, "a", "driver", Status::Pass, "passed");
    add_check(r, "b", "driver", Status::Warn, "warned", "detail", "fix command");
    add_check(r, "c", "driver", Status::Fail, "failed", "detail", "fix command");
    r.exit_code = 1;
    const std::string plain = report_human(r, false);
    check(plain.find("[PASS] passed") != std::string::npos, "human PASS badge");
    check(plain.find("[WARN] warned") != std::string::npos, "human WARN badge");
    check(plain.find("[FAIL] failed") != std::string::npos, "human FAIL badge");
    check(plain.find("summary: 1 pass, 1 warn, 1 fail; exit 1") != std::string::npos, "human summary counts");
    check(plain.find("\x1b[") == std::string::npos, "color disabled output has no ANSI escapes");
    const std::string colored = report_human(r, true);
    check(colored.find("\x1b[33mWARN\x1b[0m") != std::string::npos, "TTY color WARN badge when enabled");
}

static void test_battlemage_pci_ids() {
    check(battlemage_arch(0xE202u) == "bmg_g21", "0xE202 classified as bmg_g21");
    check(battlemage_arch(0xE20Bu) == "bmg_g21", "0xE20B classified as bmg_g21");
    check(battlemage_arch(0xE211u) == "bmg_g21", "0xE211 classified as bmg_g21");
    check(battlemage_arch(0xE220u) == "bmg_g31", "0xE220 classified as bmg_g31");
    check(battlemage_arch(0xE223u) == "bmg_g31", "0xE223 (Arc Pro B70) classified as bmg_g31");
    check(battlemage_arch(0x56A0u).empty(), "Alchemist 0x56A0 not classified as Battlemage");
}

static void test_exl3_large_quantization_config_detect() {
    Fixture f("exl3-big-qcfg");
    const fs::path mdir = f.models / "nemochonk-exl3";
    fs::create_directories(mdir);
    write_file(mdir / "config.json", R"({
      "model_type": "nemochonk",
      "text_config": {"model_type": "nemochonk_text", "moe_num_experts": 128}
    })");
    std::string big_qc = "{\"tensor_storage\": {";
    for (int i = 0; i < 200; ++i) {
        if (i > 0) big_qc += ", ";
        big_qc += "\"layer." + std::to_string(i) + "\": {\"bits\": 99, \"codebook\": \"bogus\"}";
    }
    big_qc += "}, \"quant_method\": \"exl3\", \"codebook\": \"mul1\", \"bits\": 2.6}";
    check(big_qc.size() > 8192, "fixture quantization_config.json exceeds 8 KiB");
    write_file(mdir / "quantization_config.json", big_qc);
    write_file(mdir / "model.safetensors", std::string(1024, '\0'));

    xe2::hwpolicy::GpuTopology gpu{};
    gpu.count = 1;
    gpu.vram_bytes = 32ULL << 30;
    gpu.arch = "bmg_g31";
    bool known = false;
    const auto prof = load_model_profile(mdir.string(), gpu, known);
    check(known, "large quant_config marks model profile known");
    check(prof.model_type == "nemochonk", "large quant_config detects nemochonk");
    check(prof.format == xe2::hwpolicy::ModelFormat::Exl3Mul1,
          "large quant_config with tensor_storage first still detects Exl3Mul1");
}

int main() {
    test_zfs_recordsize();
    test_sha256_vector();
    test_battlemage_pci_ids();
    test_healthy_dual_b70_nvme();
    test_trap_b580_fixture();
    test_kernel_sha_mismatch();
    test_degraded_missing_sysfs();
    test_json_escaping_and_schema();
    test_human_badges();
    test_exl3_large_quantization_config_detect();

    if (g_fail != 0) {
        std::fprintf(stderr, "test_hardware_doctor_cpu: %d/%d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("test_hardware_doctor_cpu: all %d checks passed\n", g_checks);
    return 0;
}
