// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Zero-flag hardware-mapped auto-profile resolver (`xe-serve serve --auto` / `xe-serve run`).
// Reuses `xe2::hwpolicy::recommend(...)` as the single source of truth, never overrides explicit
// user CLI flags, never injects placeholder paths or unavailable optional sidecars, and prints the
// exact resolved flags so runs remain 100% transparent and reproducible.

#include "hardware_doctor.hpp"
#include "hardware_policy.hpp"

#include <cstdlib>
#include <filesystem>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace xe2::autoprofile {

struct AutoPlan {
    std::string profile;
    std::string model_label;
    std::vector<std::string> applied_args;
    std::vector<std::string> skipped_notes;
};

inline bool has_any_flag(const std::set<std::string>& present, std::initializer_list<const char*> flags) {
    for (const char* f : flags) {
        if (present.count(f) != 0) return true;
    }
    return false;
}

inline std::set<std::string> collect_cli_flags(const std::vector<std::string>& args) {
    std::set<std::string> out;
    for (const auto& a : args) {
        if (a.size() >= 2 && a[0] == '-' && a[1] == '-') {
            const size_t eq = a.find('=');
            out.insert(eq == std::string::npos ? a : a.substr(0, eq));
        }
    }
    return out;
}

inline bool is_placeholder(const std::string& v) {
    return v.size() >= 2 && v.front() == '<' && v.back() == '>';
}

inline std::string expand_tilde(const std::string& path, const char* home_env = nullptr) {
    if (path.size() >= 2 && path[0] == '~' && path[1] == '/') {
        const char* home = home_env ? home_env : std::getenv("HOME");
        if (home && home[0] != '\0') return std::string(home) + path.substr(1);
        return {};
    }
    return path;
}

// Parse `rec.command` (`xe-serve serve --model <model-dir> ...`) into safe, non-conflicting CLI args.
inline AutoPlan plan_from_recommendation(const hwpolicy::Recommendation& rec,
                                         const std::vector<std::string>& user_args,
                                         bool has_optional_dflash_sidecar = false,
                                         const char* home_env = nullptr) {
    AutoPlan plan;
    plan.profile = rec.profile;
    plan.model_label = rec.model;

    const std::set<std::string> user_flags = collect_cli_flags(user_args);
    const bool user_set_topology = has_any_flag(user_flags, {"--tp", "--pp", "--ep", "--device", "--devices"});
    const bool user_set_drafter = has_any_flag(user_flags, {"--dflash", "--dflash-model", "--dflash-k", "--mtp-k", "--mtp-model", "--mtp-weights", "--no-mtp", "--dspark", "--solospec"});
    const bool user_set_kv = has_any_flag(user_flags, {"--kv-quant", "--kv-dtype"});
    const bool user_set_vision = has_any_flag(user_flags, {"--vision", "--no-vision"});

    std::istringstream is(rec.command);
    std::vector<std::string> toks;
    std::string tok;
    while (is >> tok) toks.push_back(tok);

    size_t i = 0;
    while (i < toks.size() && (toks[i] == "xe-serve" || toks[i] == "serve")) ++i;

    while (i < toks.size()) {
        const std::string& f = toks[i];
        if (f.size() < 2 || f[0] != '-' || f[1] != '-') { ++i; continue; }

        const bool has_val = (i + 1 < toks.size()) && !(toks[i + 1].size() >= 2 && toks[i + 1][0] == '-' && toks[i + 1][1] == '-');
        const std::string val = has_val ? toks[i + 1] : std::string{};
        const size_t step = has_val ? 2 : 1;

        if (f == "--model") { i += step; continue; }

        // Never inject placeholder paths (<assistant-dir>, <engram-dir>, <mtp_1207...>, etc.).
        if (has_val && is_placeholder(val)) {
            plan.skipped_notes.push_back("optional sidecar flag " + f + " skipped (pass explicitly if downloaded)");
            i += step;
            continue;
        }

        // Never inject --dflash / --dflash-k without confirming a sidecar exists.
        if (f == "--dflash" || f == "--dflash-k") {
            if (!has_optional_dflash_sidecar || user_set_drafter) {
                if (!has_optional_dflash_sidecar && f == "--dflash") {
                    plan.skipped_notes.push_back("optional --dflash skipped (no local drafter sidecar detected)");
                }
                i += step;
                continue;
            }
        }

        // Explicit user flags always win.
        if ((f == "--tp" || f == "--pp" || f == "--ep" || f == "--device" || f == "--devices" ||
             f == "--tp-collective-dtype") && user_set_topology) {
            i += step;
            continue;
        }
        if ((f == "--mtp-k" || f == "--dspark") && user_set_drafter) {
            i += step;
            continue;
        }
        if ((f == "--kv-quant" || f == "--kv-dtype") && user_set_kv) {
            i += step;
            continue;
        }
        if ((f == "--no-vision" || f == "--vision") && user_set_vision) {
            i += step;
            continue;
        }
        if (user_flags.count(f) != 0) {
            i += step;
            continue;
        }

        // Expand ~ for cache profile paths; drop if HOME is unavailable.
        if (f == "--moe-hot-profile" && has_val) {
            const std::string expanded = expand_tilde(val, home_env);
            if (expanded.empty()) { i += step; continue; }
            plan.applied_args.push_back(f);
            plan.applied_args.push_back(expanded);
            i += step;
            continue;
        }

        plan.applied_args.push_back(f);
        if (has_val) plan.applied_args.push_back(val);
        i += step;
    }

    return plan;
}

inline std::string format_applied_args(const std::vector<std::string>& args) {
    std::string out;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) out += ' ';
        out += args[i];
    }
    return out;
}

// Probe the live host + model directory using `xe2::doctor` and produce the exact AutoPlan.
inline AutoPlan resolve_for_model(const std::string& model_dir,
                                  const std::vector<std::string>& user_args,
                                  doctor::TopologyProbe topology_probe = nullptr,
                                  const doctor::FsRoots& roots = {}) {
    doctor::Options dopts;
    dopts.roots = roots;
    dopts.model_dir = model_dir;
    dopts.cpu_cold_request = "off"; // Hardware-mapping-first baseline: never silently force CPU-cold.
    dopts.topology_probe = std::move(topology_probe);
    const doctor::Report rep = doctor::collect_report(dopts);
    return plan_from_recommendation(rep.policy.recommendation, user_args, /*has_optional_dflash_sidecar=*/false);
}

}  // namespace xe2::autoprofile
