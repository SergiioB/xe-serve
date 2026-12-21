// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/auto_profile.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

static bool contains_arg(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

static bool contains_pair(const std::vector<std::string>& v, const std::string& k, const std::string& val) {
    for (size_t i = 0; i + 1 < v.size(); ++i) {
        if (v[i] == k && v[i + 1] == val) return true;
    }
    return false;
}

int main() {
    using namespace xe2::hwpolicy;
    using namespace xe2::autoprofile;

    // 1. NemoChonk Nano 95B on 2x 32 GiB B70 -> applies --tp 2 --mtp-k 3 --max-seq 262144
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        t.mem.budget = 56ULL << 30;
        ModelProfile m;
        m.model_type = "nemochonk";
        m.weights_bytes = 58ULL << 30;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/models/nano"});
        assert(plan.profile == "nemochonk-nano-95b");
        assert(contains_pair(plan.applied_args, "--tp", "2"));
        assert(contains_pair(plan.applied_args, "--mtp-k", "3"));
        assert(contains_pair(plan.applied_args, "--max-seq", "262144"));
        assert(!contains_arg(plan.applied_args, "--model"));
    }

    // 2. Explicit user overrides ALWAYS win (--pp auto, --max-seq 65536, --mtp-k 0)
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "nemochonk";
        m.weights_bytes = 58ULL << 30;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(
            rec, {"xe-serve", "serve", "--model", "/models/nano", "--pp", "auto", "--max-seq", "65536", "--mtp-k", "0"});
        assert(!contains_arg(plan.applied_args, "--tp"));
        assert(!contains_arg(plan.applied_args, "--max-seq"));
        assert(!contains_arg(plan.applied_args, "--mtp-k"));
    }

    // 3. Muse Glimmer 1.5 on 1x 32 GiB B70 skips placeholder --dflash <assistant-dir> cleanly
    {
        Topology t;
        t.gpu.count = 1;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "muse_glimmer";
        m.format = ModelFormat::Int4;
        m.weights_bytes = 15ULL << 30;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/models/muse"});
        assert(plan.profile == "muse-glimmer-15-32gb");
        assert(!contains_arg(plan.applied_args, "--dflash"));
        assert(!contains_arg(plan.applied_args, "--dflash-k"));
        assert(contains_pair(plan.applied_args, "--kv-quant", "int4"));
        assert(contains_pair(plan.applied_args, "--max-seq", "262144"));
    }

    // 4. Qwen4 on 1x 32 GiB B70 skips --dflash when no local drafter sidecar exists, keeps KV/max-seq/slice
    {
        Topology t;
        t.gpu.count = 1;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "qwen4_moe";
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/models/qwen4"}, false);
        assert(plan.profile == "qwen4-32gb");
        assert(!contains_arg(plan.applied_args, "--dflash"));
        assert(!contains_arg(plan.applied_args, "--dflash-k"));
        assert(contains_pair(plan.applied_args, "--kv-quant", "int8"));
        assert(contains_pair(plan.applied_args, "--max-seq", "262144"));
        assert(contains_pair(plan.applied_args, "--prefill-layer-slice", "2"));
    }

    // 5. NemoChonk Flash 422B expands ~ in --moe-hot-profile using home_env
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        t.mem.budget = 56ULL << 30;
        ModelProfile m;
        m.model_type = "nemochonk";
        m.weights_bytes = 241ULL << 30;
        m.expert_offload = true;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/models/flash"}, false, "/tmp/testhome");
        assert(plan.profile == "nemochonk-flash-422b");
        assert(contains_pair(plan.applied_args, "--moe-hot-profile", "/tmp/testhome/.cache/xe-serve/flash422b.nchp"));
        assert(!contains_arg(plan.applied_args, "--moe-cpu-cold"));
    }

    // 6. Qwen3.8-Flash-Next 180B flows through the same policy: EP on homogeneous 2x B70,
    //    with explicit user topology still taking precedence.
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "qwen4_exp";
        m.format = ModelFormat::Exl3Mul1;
        m.moe = true;
        m.expert_offload = true;
        m.weights_bytes = 44ULL << 30;
        m.routed_expert_bytes = 37906317312ULL;
        m.ngram_sidecar_bytes = 19840121896ULL;
        m.embedded_mtp = true;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "run", "--model", "/models/q38"});
        assert(plan.profile == "qwen38-flashnext-180b-2gpu-ep");
        assert(contains_pair(plan.applied_args, "--ep", "2"));
        assert(contains_pair(plan.applied_args, "--devices", "all"));
        assert(contains_pair(plan.applied_args, "--ngram-residency", "nvme"));
        assert(contains_pair(plan.applied_args, "--kv-quant", "k8v4"));
        assert(contains_pair(plan.applied_args, "--mtp-k", "2"));
        const AutoPlan override_plan = plan_from_recommendation(
            rec, {"xe-serve", "run", "--model", "/models/q38", "--pp", "auto"});
        assert(!contains_arg(override_plan.applied_args, "--ep"));
        assert(!contains_arg(override_plan.applied_args, "--devices"));
        const AutoPlan no_mtp_plan = plan_from_recommendation(
            rec, {"xe-serve", "run", "--model", "/models/q38", "--no-mtp"});
        assert(!contains_arg(no_mtp_plan.applied_args, "--mtp-k"));
    }

    std::printf("test_auto_profile_cpu: ALL PASS\n");
    return 0;
}
