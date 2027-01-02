// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the Qwen4 slab decode vision/mRoPE kernels (DG2 / acm_g10,
// pci 0x5690):
//   - qwen4_qkv_gate_norm_mrope_store_i8    vs qwen4_qkv_gate_norm_mrope_store_i8_v2_slab
//   - qwen4_qsa_indexer_pool_mrope_bf16     vs qwen4_qsa_indexer_pool_mrope_ptr_bf16
//
// The mRoPE store candidate keeps the reference 128-thread-per-head arithmetic and only
// routes K/V/scales into the packed block-of-4 slab. Q/gate outputs and slab K/V/scales
// must match the reference linear outputs byte-for-byte for M=1..4, unequal (T,H,W)
// coordinates, shared/fresh/permuted tail slots, nonzero local rows and zero K/V rows.
// The indexer pool pointer candidate reads prev (t,h,w) from prev_mrope[3]; its k_pool
// bytes must match the scalar reference across positions, batches, prev coordinates and
// ring wrap-around.
//
// Build/run: tests/dg2_slab_vision_oracle.sh (Docker only, DG2 only, no SYCL).
// usage: dg2_slab_vision_oracle <qwen4_ops_decode128_dg2.bin> <qwen4_vision_dg2.bin>

#include <level_zero/ze_api.h>

#include "qwen4_slab_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace xe2;

void check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "FATAL %s ze_result_t=0x%08x\n", what, (unsigned)r);
        std::exit(2);
    }
}

struct Dev {
    ze_driver_handle_t drv = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t list = nullptr;

    void init() {
        check(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
        uint32_t nd = 0;
        check(zeDriverGet(&nd, nullptr), "zeDriverGet(count)");
        std::vector<ze_driver_handle_t> drv_v(nd);
        check(zeDriverGet(&nd, drv_v.data()), "zeDriverGet");
        bool found = false;
        for (uint32_t d = 0; d < nd && !found; ++d) {
            uint32_t nde = 0;
            check(zeDeviceGet(drv_v[d], &nde, nullptr), "zeDeviceGet(count)");
            std::vector<ze_device_handle_t> devs(nde);
            check(zeDeviceGet(drv_v[d], &nde, devs.data()), "zeDeviceGet");
            for (uint32_t i = 0; i < nde; ++i) {
                ze_device_properties_t p{};
                p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                check(zeDeviceGetProperties(devs[i], &p), "zeDeviceGetProperties");
                if (p.deviceId == 0x5690) {
                    drv = drv_v[d];
                    dev = devs[i];
                    ze_context_desc_t cd{};
                    cd.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
                    check(zeContextCreate(drv, &cd, &ctx), "zeContextCreate");
                    found = true;
                    std::printf("device: %s pci=0x%04x\n", p.name, p.deviceId);
                    break;
                }
            }
        }
        if (!found) {
            std::fprintf(stderr, "FATAL no A770/A770M (pci 0x5690) found\n");
            std::exit(2);
        }
        uint32_t ordinal = 0, ng = 0;
        check(zeDeviceGetCommandQueueGroupProperties(dev, &ng, nullptr), "queue groups");
        std::vector<ze_command_queue_group_properties_t> groups(ng);
        for (auto& g : groups) g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        check(zeDeviceGetCommandQueueGroupProperties(dev, &ng, groups.data()), "queue groups");
        for (uint32_t i = 0; i < ng; ++i)
            if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { ordinal = i; break; }
        ze_command_queue_desc_t qd{};
        qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qd.ordinal = ordinal;
        qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        check(zeCommandQueueCreate(ctx, dev, &qd, &queue), "zeCommandQueueCreate");
        ze_command_list_desc_t ld{};
        ld.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        ld.commandQueueGroupOrdinal = ordinal;
        check(zeCommandListCreate(ctx, dev, &ld, &list), "zeCommandListCreate");
    }

    ze_module_handle_t module(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::perror(path.c_str()); std::exit(2); }
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<char> buf((size_t)sz);
        if (std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) { std::perror("read"); std::exit(2); }
        std::fclose(f);
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        const bool spv = path.size() >= 4 && path.substr(path.size() - 4) == ".spv";
        md.format = spv ? ZE_MODULE_FORMAT_IL_SPIRV : ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = buf.size();
        md.pInputModule = reinterpret_cast<const uint8_t*>(buf.data());
        md.pBuildFlags = spv ? "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DXE_TARGET_DG2" : nullptr;
        ze_module_build_log_handle_t log = nullptr;
        ze_module_handle_t m = nullptr;
        ze_result_t r = zeModuleCreate(ctx, dev, &md, &m, &log);
        if (log) {
            size_t n = 0;
            zeModuleBuildLogGetString(log, &n, nullptr);
            if (n > 1) {
                std::string s(n, '\0');
                zeModuleBuildLogGetString(log, &n, s.data());
                std::printf("build log: %s\n", s.c_str());
            }
            zeModuleBuildLogDestroy(log);
        }
        check(r, path.c_str());
        return m;
    }

    ze_kernel_handle_t kernel(ze_module_handle_t m, const char* name) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), name);
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        check(zeKernelGetProperties(k, &kp), "zeKernelGetProperties");
        std::printf("kernel %-48s spill=%u private=%u local=%u reqSG=%u\n",
                    name, kp.spillMemSize, kp.privateMemSize, kp.localMemSize, kp.requiredSubgroupSize);
        return k;
    }

    void* alloc_dev(size_t bytes) {
        ze_device_mem_alloc_desc_t dd{};
        dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        dd.ordinal = 0;
        void* p = nullptr;
        check(zeMemAllocDevice(ctx, &dd, bytes ? bytes : 64, 64, dev, &p), "alloc_dev");
        return p;
    }
    void copy(void* dst, const void* src, size_t bytes) {
        if (!bytes) return;
        check(zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr), "memcpy");
        check(zeCommandListClose(list), "close copy");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec copy");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync copy");
        check(zeCommandListReset(list), "reset copy");
    }
    void exec() {
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
    }
    void free_dev(void* p) { if (p) check(zeMemFree(ctx, p), "zeMemFree"); }
};

struct Alloc {
    Dev& L0;
    std::vector<void*> ptrs;
    explicit Alloc(Dev& d) : L0(d) {}
    ~Alloc() { for (void* p : ptrs) L0.free_dev(p); }
    void* add(size_t bytes) {
        void* p = L0.alloc_dev(bytes);
        ptrs.push_back(p);
        return p;
    }
};

struct Rng {
    uint64_t s = 0x123456789abcdef0ULL;
    explicit Rng(uint64_t seed = 0x123456789abcdef0ULL) : s(seed) {}
    uint32_t u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t)((s * 2685821657736338717ULL) >> 32);
    }
    float unit() { return (float)(u32() & 0xFFFFFFu) / (float)0x1000000u; }
    float sym() { return unit() * 2.0f - 1.0f; }
    float gauss() {
        float v = 0.0f;
        for (int i = 0; i < 6; ++i) v += sym();
        return v * 0.40824829f;
    }
};

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

bool run_store_case(Dev& L0, ze_kernel_handle_t k_ref, ze_kernel_handle_t k_slab,
                    const char* label, const std::vector<int>& positions,
                    const std::vector<int>& tail_slots, const std::vector<int>& mrope,
                    float eps, int zero_kv_row, uint64_t seed) {
    const int M = (int)positions.size();
    const int Hq = 16, Hkv = 2, D = 256;
    if ((int)tail_slots.size() != M || (int)mrope.size() != M * 3) {
        std::fprintf(stderr, "bad store case %s\n", label);
        return false;
    }
    int max_pos = 0, max_slot = 0;
    for (int i = 0; i < M; ++i) {
        max_pos = std::max(max_pos, positions[i]);
        max_slot = std::max(max_slot, tail_slots[i]);
    }
    const int max_seq = max_pos + 4;
    const int num_slots = max_slot + 2;  // +1 spare poisoned slot
    const size_t row_stride = (size_t)Hq * 512 + (size_t)2 * Hkv * 256;
    const size_t block_bytes = q4_slab_block_bytes(Hkv);

    Rng rng(seed);
    std::vector<uint16_t> qkv((size_t)M * row_stride);
    for (auto& x : qkv) x = f32_to_bf16(rng.gauss() * 0.7f);
    if (zero_kv_row >= 0 && zero_kv_row < M) {
        for (size_t i = (size_t)zero_kv_row * row_stride + (size_t)Hq * 512;
             i < (size_t)(zero_kv_row + 1) * row_stride; ++i)
            qkv[i] = 0;
    }
    std::vector<float> inv_freq(32);
    for (auto& x : inv_freq) x = 0.0005f + 0.04f * rng.unit();
    std::vector<uint16_t> qnw(256), knw(256);
    for (auto& x : qnw) x = f32_to_bf16(1.0f + 0.2f * rng.sym());
    for (auto& x : knw) x = f32_to_bf16(1.0f + 0.2f * rng.sym());

    const uint8_t kpoison = 0xAA, vpoison = 0xBB, slab_poison = 0x55;
    std::vector<uint8_t> k_lin_host((size_t)max_seq * Hkv * D, kpoison);
    std::vector<uint8_t> v_lin_host((size_t)max_seq * Hkv * D, vpoison);
    std::vector<float> ks_host((size_t)max_seq * Hkv, -7.0f);
    std::vector<float> vs_host((size_t)max_seq * Hkv, -9.0f);
    std::vector<uint8_t> slab_host((size_t)num_slots * block_bytes, slab_poison);
    std::vector<uint16_t> qb((size_t)M * Hq * D, 0), gb = qb, qs = qb, gs = qb;

    Alloc A(L0);
    void* d_qkv = A.add(qkv.size() * 2);
    void* d_pos = A.add((size_t)M * 4);
    void* d_mrope = A.add((size_t)M * 3 * 4);
    void* d_inv = A.add(inv_freq.size() * 4);
    void* d_qnw = A.add(qnw.size() * 2);
    void* d_knw = A.add(knw.size() * 2);
    void* d_ts = A.add((size_t)M * 4);
    void* d_klin = A.add(k_lin_host.size());
    void* d_vlin = A.add(v_lin_host.size());
    void* d_kslin = A.add(ks_host.size() * 4);
    void* d_vslin = A.add(vs_host.size() * 4);
    void* d_qb = A.add(qb.size() * 2);
    void* d_gb = A.add(gb.size() * 2);
    void* d_qs = A.add(qs.size() * 2);
    void* d_gs = A.add(gs.size() * 2);
    void* d_slab = A.add(slab_host.size());
    L0.copy(d_qkv, qkv.data(), qkv.size() * 2);
    L0.copy(d_pos, positions.data(), (size_t)M * 4);
    L0.copy(d_mrope, mrope.data(), (size_t)M * 3 * 4);
    L0.copy(d_inv, inv_freq.data(), inv_freq.size() * 4);
    L0.copy(d_qnw, qnw.data(), qnw.size() * 2);
    L0.copy(d_knw, knw.data(), knw.size() * 2);
    L0.copy(d_ts, tail_slots.data(), (size_t)M * 4);
    L0.copy(d_klin, k_lin_host.data(), k_lin_host.size());
    L0.copy(d_vlin, v_lin_host.data(), v_lin_host.size());
    L0.copy(d_kslin, ks_host.data(), ks_host.size() * 4);
    L0.copy(d_vslin, vs_host.data(), vs_host.size() * 4);
    L0.copy(d_qb, qb.data(), qb.size() * 2);
    L0.copy(d_gb, gb.data(), gb.size() * 2);
    L0.copy(d_qs, qs.data(), qs.size() * 2);
    L0.copy(d_gs, gs.data(), gs.size() * 2);
    L0.copy(d_slab, slab_host.data(), slab_host.size());

    int hq = Hq, hkv = Hkv;
    float deps = eps;
    {
        uint32_t idx = 0;
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_qkv), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_pos), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_mrope), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_inv), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_qnw), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_knw), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_qb), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_gb), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_klin), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_vlin), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_kslin), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_vslin), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 4, &hq), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 4, &hkv), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 4, &deps), "arg");
        check(zeKernelSetGroupSize(k_ref, 128, 1, 1), "grp ref");
        ze_group_count_t gc{(uint32_t)(Hq + Hkv), (uint32_t)M, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, k_ref, &gc, nullptr, 0, nullptr), "launch ref");
        L0.exec();
    }
    {
        uint32_t idx = 0;
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_qkv), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_pos), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_mrope), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_inv), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_qnw), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_knw), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_qs), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_gs), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_slab), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 8, &d_ts), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 4, &hq), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 4, &hkv), "arg");
        check(zeKernelSetArgumentValue(k_slab, idx++, 4, &deps), "arg");
        check(zeKernelSetGroupSize(k_slab, 128, 1, 1), "grp slab");
        ze_group_count_t gc{(uint32_t)(Hq + Hkv), (uint32_t)M, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, k_slab, &gc, nullptr, 0, nullptr), "launch slab");
        L0.exec();
    }
    L0.copy(k_lin_host.data(), d_klin, k_lin_host.size());
    L0.copy(v_lin_host.data(), d_vlin, v_lin_host.size());
    L0.copy(ks_host.data(), d_kslin, ks_host.size() * 4);
    L0.copy(vs_host.data(), d_vslin, vs_host.size() * 4);
    L0.copy(qb.data(), d_qb, qb.size() * 2);
    L0.copy(gb.data(), d_gb, gb.size() * 2);
    L0.copy(qs.data(), d_qs, qs.size() * 2);
    L0.copy(gs.data(), d_gs, gs.size() * 2);
    L0.copy(slab_host.data(), d_slab, slab_host.size());

    const bool qgate_ok = std::memcmp(qb.data(), qs.data(), qb.size() * 2) == 0 &&
                          std::memcmp(gb.data(), gs.data(), gb.size() * 2) == 0;
    size_t mismatch_fields = 0;
    std::vector<uint8_t> written((size_t)num_slots * 4, 0);
    for (int m = 0; m < M; ++m) {
        const int pos = positions[m];
        const int slot = tail_slots[m];
        const int row = pos & 3;
        written[(size_t)slot * 4 + row] = 1;
        const uint8_t* blk = slab_host.data() + q4_slab_block_offset(Hkv, slot);
        for (int h = 0; h < Hkv; ++h) {
            const uint8_t* k_lin = k_lin_host.data() + ((size_t)pos * Hkv + h) * D;
            const uint8_t* v_lin = v_lin_host.data() + ((size_t)pos * Hkv + h) * D;
            const uint8_t* k_slab = blk + q4_slab_k_offset(Hkv, row, h);
            const uint8_t* v_slab = blk + q4_slab_v_offset(Hkv, row, h);
            const uint8_t* ks_lin = reinterpret_cast<const uint8_t*>(&ks_host[(size_t)pos * Hkv + h]);
            const uint8_t* vs_lin = reinterpret_cast<const uint8_t*>(&vs_host[(size_t)pos * Hkv + h]);
            const uint8_t* ks_slab = blk + q4_slab_k_scale_offset(Hkv, row, h);
            const uint8_t* vs_slab = blk + q4_slab_v_scale_offset(Hkv, row, h);
            if (std::memcmp(k_lin, k_slab, D) != 0) ++mismatch_fields;
            if (std::memcmp(v_lin, v_slab, D) != 0) ++mismatch_fields;
            if (std::memcmp(ks_lin, ks_slab, 4) != 0) ++mismatch_fields;
            if (std::memcmp(vs_lin, vs_slab, 4) != 0) ++mismatch_fields;
        }
    }
    size_t poison_bad = 0;
    for (int slot = 0; slot < num_slots; ++slot) {
        const uint8_t* blk = slab_host.data() + q4_slab_block_offset(Hkv, slot);
        for (int row = 0; row < 4; ++row) {
            if (written[(size_t)slot * 4 + row]) continue;
            for (int h = 0; h < Hkv; ++h) {
                for (int d = 0; d < D; ++d) {
                    if (blk[q4_slab_k_offset(Hkv, row, h) + d] != slab_poison) ++poison_bad;
                    if (blk[q4_slab_v_offset(Hkv, row, h) + d] != slab_poison) ++poison_bad;
                }
                for (int b = 0; b < 4; ++b) {
                    if (blk[q4_slab_k_scale_offset(Hkv, row, h) + b] != slab_poison) ++poison_bad;
                    if (blk[q4_slab_v_scale_offset(Hkv, row, h) + b] != slab_poison) ++poison_bad;
                }
            }
        }
    }
    const bool ok = qgate_ok && mismatch_fields == 0 && poison_bad == 0;
    std::printf("[%s] mrope_slab %-30s M=%d eps=%g zero=%d qgate=%d mismatch=%zu poison_bad=%zu\n",
                ok ? "PASS" : "FAIL", label, M, (double)eps, zero_kv_row,
                qgate_ok ? 1 : 0, mismatch_fields, poison_bad);
    return ok;
}

bool run_pool_case(Dev& L0, ze_kernel_handle_t k_ref, ze_kernel_handle_t k_ptr,
                   const char* label, int pos0, int M, float eps,
                   int prev_t, int prev_h, int prev_w, uint64_t seed) {
    const int g_start = pos0 >> 2;
    const int g_end = (pos0 + M) >> 2;
    if (M <= 0 || g_end <= g_start) {
        std::fprintf(stderr, "bad pool case %s\n", label);
        return false;
    }
    const int max_groups = std::max(g_end + 2, 8);
    Rng rng(seed);
    std::vector<uint16_t> iqk((size_t)M * 640);
    for (auto& x : iqk) x = f32_to_bf16(rng.gauss() * 0.6f);
    std::vector<uint16_t> raw((size_t)64 * 128);
    for (auto& x : raw) x = f32_to_bf16(rng.gauss() * 0.6f);
    std::vector<float> inv_freq(32);
    for (auto& x : inv_freq) x = 0.0005f + 0.04f * rng.unit();
    std::vector<uint16_t> klnw(128);
    for (auto& x : klnw) x = f32_to_bf16(1.0f + 0.2f * rng.sym());
    std::vector<int> positions(M);
    for (int i = 0; i < M; ++i) positions[i] = pos0 + i;
    std::vector<int> mrope((size_t)M * 3);
    for (int i = 0; i < M; ++i) {
        const int p = pos0 + i;
        mrope[(size_t)i * 3 + 0] = 1000 + 17 * p;
        mrope[(size_t)i * 3 + 1] = 100 + 5 * p;
        mrope[(size_t)i * 3 + 2] = 37 + 11 * p;
    }
    std::vector<int> prev = {prev_t, prev_h, prev_w};
    const uint16_t poison = 0xCDCDu;
    std::vector<uint16_t> pool_ref((size_t)max_groups * 128, poison);
    std::vector<uint16_t> pool_ptr = pool_ref;

    Alloc A(L0);
    void* d_iqk = A.add(iqk.size() * 2);
    void* d_raw = A.add(raw.size() * 2);
    void* d_inv = A.add(inv_freq.size() * 4);
    void* d_klnw = A.add(klnw.size() * 2);
    void* d_pos = A.add((size_t)M * 4);
    void* d_mrope = A.add((size_t)M * 3 * 4);
    void* d_prev = A.add((size_t)3 * 4);
    void* d_pref = A.add(pool_ref.size() * 2);
    void* d_pptr = A.add(pool_ptr.size() * 2);
    L0.copy(d_iqk, iqk.data(), iqk.size() * 2);
    L0.copy(d_raw, raw.data(), raw.size() * 2);
    L0.copy(d_inv, inv_freq.data(), inv_freq.size() * 4);
    L0.copy(d_klnw, klnw.data(), klnw.size() * 2);
    L0.copy(d_pos, positions.data(), (size_t)M * 4);
    L0.copy(d_mrope, mrope.data(), (size_t)M * 3 * 4);
    L0.copy(d_prev, prev.data(), (size_t)3 * 4);
    L0.copy(d_pref, pool_ref.data(), pool_ref.size() * 2);
    L0.copy(d_pptr, pool_ptr.data(), pool_ptr.size() * 2);

    int dM = M;
    float deps = eps;
    int pt = prev_t, ph = prev_h, pw = prev_w;
    const uint32_t grid_x = (uint32_t)(g_end - g_start);
    {
        uint32_t idx = 0;
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_iqk), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_raw), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_inv), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_klnw), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_pref), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_pos), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 4, &dM), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 4, &deps), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 8, &d_mrope), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 4, &pt), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 4, &ph), "arg");
        check(zeKernelSetArgumentValue(k_ref, idx++, 4, &pw), "arg");
        check(zeKernelSetGroupSize(k_ref, 64, 1, 1), "grp ref");
        ze_group_count_t gc{grid_x, 1, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, k_ref, &gc, nullptr, 0, nullptr), "launch ref");
        L0.exec();
    }
    {
        uint32_t idx = 0;
        check(zeKernelSetArgumentValue(k_ptr, idx++, 8, &d_iqk), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 8, &d_raw), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 8, &d_inv), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 8, &d_klnw), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 8, &d_pptr), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 8, &d_pos), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 4, &dM), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 4, &deps), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 8, &d_mrope), "arg");
        check(zeKernelSetArgumentValue(k_ptr, idx++, 8, &d_prev), "arg");
        check(zeKernelSetGroupSize(k_ptr, 64, 1, 1), "grp ptr");
        ze_group_count_t gc{grid_x, 1, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, k_ptr, &gc, nullptr, 0, nullptr), "launch ptr");
        L0.exec();
    }
    L0.copy(pool_ref.data(), d_pref, pool_ref.size() * 2);
    L0.copy(pool_ptr.data(), d_pptr, pool_ptr.size() * 2);

    size_t diff = 0;
    for (size_t i = 0; i < pool_ref.size(); ++i)
        if (pool_ref[i] != pool_ptr[i]) ++diff;
    size_t untouched_bad = 0, written_noop = 0;
    for (int g = 0; g < max_groups; ++g) {
        const uint16_t* row = pool_ptr.data() + (size_t)g * 128;
        if (g >= g_start && g < g_end) {
            bool changed = false;
            for (int j = 0; j < 128; ++j)
                if (row[j] != poison) { changed = true; break; }
            if (!changed) ++written_noop;
        } else {
            for (int j = 0; j < 128; ++j)
                if (row[j] != poison) ++untouched_bad;
        }
    }
    const bool ok = diff == 0 && untouched_bad == 0 && written_noop == 0;
    std::printf("[%s] pool_ptr %-34s pos0=%d M=%d groups=%d..%d prev=(%d,%d,%d) "
                "diff=%zu untouched_bad=%zu written_noop=%zu\n",
                ok ? "PASS" : "FAIL", label, pos0, M, g_start, g_end,
                prev_t, prev_h, prev_w, diff, untouched_bad, written_noop);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <qwen4_ops_decode128_dg2.bin> <qwen4_vision_dg2.bin>\n", argv[0]);
        return 2;
    }
    Dev L0;
    L0.init();
    ze_module_handle_t mod_ops = L0.module(argv[1]);
    ze_module_handle_t mod_vis = L0.module(argv[2]);
    ze_kernel_handle_t k_mrope_ref = L0.kernel(mod_ops, "qwen4_qkv_gate_norm_mrope_store_i8");
    ze_kernel_handle_t k_mrope_slab = L0.kernel(mod_ops, "qwen4_qkv_gate_norm_mrope_store_i8_v2_slab");
    ze_kernel_handle_t k_pool_ref = L0.kernel(mod_vis, "qwen4_qsa_indexer_pool_mrope_bf16");
    ze_kernel_handle_t k_pool_ptr = L0.kernel(mod_vis, "qwen4_qsa_indexer_pool_mrope_ptr_bf16");

    int failures = 0;

    // mRoPE store: M=1..4, fresh/shared/permuted tail slots, nonzero local rows, zero K/V.
    if (!run_store_case(L0, k_mrope_ref, k_mrope_slab, "m1_pos4_fresh_slot",
                        {4}, {0}, {211, 37, 89}, 1e-6f, -1, 0x9801))
        ++failures;
    if (!run_store_case(L0, k_mrope_ref, k_mrope_slab, "m2_pos4_5_shared_slot",
                        {4, 5}, {0, 0}, {211, 37, 89, 211, 38, 89}, 1e-6f, -1, 0x9802))
        ++failures;
    if (!run_store_case(L0, k_mrope_ref, k_mrope_slab, "m4_pos0_3_all_rows_zero_kv",
                        {0, 1, 2, 3}, {0, 0, 0, 0},
                        {500, 17, 71, 500, 17, 72, 501, 17, 71, 501, 18, 72},
                        1e-6f, 1, 0x9803))
        ++failures;
    {
        Q4SlabTailSlot ts;
        ts.slot_for_pos(8);  // allocates slot 0 for the group; positions 9..11 reuse it
        std::vector<int> slots = {ts.slot_for_pos(9), ts.slot_for_pos(10), ts.slot_for_pos(11)};
        if (!run_store_case(L0, k_mrope_ref, k_mrope_slab, "m3_pos9_11_rows1_3",
                            {9, 10, 11}, slots,
                            {77, 31, 53, 77, 32, 53, 78, 32, 54}, 1e-6f, -1, 0x9804))
            ++failures;
    }
    if (!run_store_case(L0, k_mrope_ref, k_mrope_slab, "m4_pos12_15_permuted_slots",
                        {12, 13, 14, 15}, {7, 3, 5, 1},
                        {333, 9, 44, 334, 9, 44, 334, 10, 44, 334, 10, 45},
                        1e-5f, -1, 0x9805))
        ++failures;
    if (!run_store_case(L0, k_mrope_ref, k_mrope_slab, "m1_pos0_zero_kv_eps1e5",
                        {0}, {2}, {13, 7, 5}, 1e-5f, 0, 0x9806))
        ++failures;
    {
        Q4SlabTailSlot ts;
        std::vector<int> slots;
        for (int p = 100; p < 104; ++p) slots.push_back(ts.slot_for_pos(p));
        if (!run_store_case(L0, k_mrope_ref, k_mrope_slab, "m4_pos100_103_high_pos",
                            {100, 101, 102, 103}, slots,
                            {611, 23, 91, 611, 24, 91, 612, 24, 91, 612, 24, 92},
                            1e-6f, -1, 0x9807))
            ++failures;
    }

    // Indexer K_pool pointer variant: scalar reference vs prev_mrope[3] device pointer.
    struct PoolCase {
        const char* name;
        int pos0, M;
        float eps;
        int pt, ph, pw;
        uint64_t seed;
    };
    const PoolCase pcases[] = {
        {"g0_aligned_mrope",        0,   4, 1e-6f, 999, 998, 997, 0x9901},
        {"pos3_m1_prev_axes",       3,   1, 1e-6f,  41,  17,   5, 0x9902},
        {"pos5_m3_prev_mixed",      5,   3, 1e-6f,  73,  29,  11, 0x9903},
        {"pos7_m6_prev_and_mrope",  7,   6, 1e-5f, 101,  53,  19, 0x9904},
        {"pos4_m4_aligned_no_prev", 4,   4, 1e-6f,   7,   3,   2, 0x9905},
        {"pos253_m4_ring_wrap",   253,   4, 1e-6f, 211,  89,  37, 0x9906},
        {"pos11_m5_two_groups",    11,   5, 1e-6f,  83,  47,  23, 0x9907},
    };
    for (const PoolCase& c : pcases) {
        if (!run_pool_case(L0, k_pool_ref, k_pool_ptr, c.name, c.pos0, c.M, c.eps,
                           c.pt, c.ph, c.pw, c.seed))
            ++failures;
    }

    zeKernelDestroy(k_mrope_ref);
    zeKernelDestroy(k_mrope_slab);
    zeKernelDestroy(k_pool_ref);
    zeKernelDestroy(k_pool_ptr);
    if (failures) {
        std::printf("SLAB VISION ORACLE FAILED (%d failure(s))\n", failures);
        return 1;
    }
    std::printf("ALL SLAB VISION ORACLE CHECKS PASSED (byte-exact reference vs candidate)\n");
    return 0;
}
