// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-side rules of the NemoChonk shared decode step (several sequence slots in one forward): row chunking that
// keeps every row bit-identical to a step of at most four rows, the draft policy, the slot configuration gate,
// and the KV reservation across the two ranks of --tp 2. Pure logic, no GPU; tests/test_nemochonk_slot_rows_cpu.cpp.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace xe2 {

// Linear GEMVs (BF16, FP8, INT8 head) and the routed MoE decode kernels give the same bits per row for any
// M <= 4; above that run_linear / run_moe switch to XMX or grouped kernels with another reduction order.
inline constexpr int kNemoChonkRowChunk = 4;
// Largest shared step: the forward scratch and the pinned top-K readback hold NemoChonkModel::kMaxVerify rows.
inline constexpr int kNemoChonkSlotRowsMax = 16;

struct NcRowChunk {
    int r0 = 0;
    int n = 0;
};

// Consecutive chunks of at most kNemoChonkRowChunk rows covering [0, M) in order.
inline std::vector<NcRowChunk> nc_row_chunks(int M) {
    std::vector<NcRowChunk> out;
    for (int r0 = 0; r0 < M; r0 += kNemoChonkRowChunk) {
        const int n = (M - r0 < kNemoChonkRowChunk) ? (M - r0) : kNemoChonkRowChunk;
        out.push_back({r0, n});
    }
    return out;
}

// A shared step gives every writer an MTP draft only while all rows (pending token + draft) fit in one chunk:
// a second chunk would cost every large linear layer again.
inline bool nc_slot_step_drafts(size_t writers) {
    return writers > 0 && 2 * writers <= (size_t)kNemoChonkRowChunk;
}

struct NcSlotsConfig {
    int slots = 1;
    int tp_size = 1;
    int ep_size = 1;            // pure expert parallelism (--ep), not the expert split inside --tp
    int block_begin = 0;
    int block_end = 0;
    int num_blocks = 0;
    bool exl3 = false;
};

// Empty when the engine may hold several slots with this layout; otherwise the reason (fail-closed).
inline std::string nc_slots_config_error(const NcSlotsConfig& c) {
    if (c.slots <= 1) return {};
    if (c.slots > kNemoChonkSlotRowsMax) return "NemoChonk: at most 16 sequence slots";
    if (c.block_begin != 0 || c.block_end != c.num_blocks) return "NemoChonk: several slots do not run with --pp";
    if (c.ep_size > 1) return "NemoChonk: several slots do not run with --ep";
    if (c.tp_size > 2) return "NemoChonk: several slots run on one GPU or --tp 2";
    if (c.exl3 && c.tp_size > 1) return "NemoChonk: several slots on an EXL3 checkpoint need one GPU";
    return {};
}

// What a slot-mode load should lower when the memory does not fit.
inline constexpr const char* kNcSlotsFitHint =
    "lower --max-seq, XE_NC_KV_POOL_TOKENS, --max-concurrent or --prefill-chunk, or use --mtp-k 0";

// Checked once the expert tier is decided: the streamed (3-tier) expert path is validated only for EXL3.
inline std::string nc_slots_residency_error(int slots, bool exl3, bool tier_active, double need_gib = 0.0,
                                            double avail_gib = 0.0) {
    if (slots > 1 && !exl3 && tier_active) {
        std::string msg = "NemoChonk: several slots on a non-EXL3 checkpoint need every routed expert resident in VRAM";
        if (need_gib > 0.0) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), " (experts %.2f GiB, %.2f GiB left after KV and scratch)", need_gib, avail_gib);
            msg += buf;
        }
        return msg + ": " + kNcSlotsFitHint;
    }
    return {};
}

// Rows of one prefill forward, the same rule NemoChonkPipeline::prefill_from applies: XE_NC_PREFILL_CHUNK
// (`env_chunk`, 0 = unset), else --prefill-chunk capped to 2048 (3-tier) or 4096, else 2048 / 4096 (TP) / 1024.
inline int nc_prefill_step(int env_chunk, int chunk, bool is_3tier, bool tp) {
    if (env_chunk > 0) return env_chunk;
    if (chunk > 0) return chunk < (is_3tier ? 2048 : 4096) ? chunk : (is_3tier ? 2048 : 4096);
    return is_3tier ? 2048 : (tp ? 4096 : 1024);
}
inline int nc_env_prefill_chunk() {
    if (const char* ev = std::getenv("XE_NC_PREFILL_CHUNK")) {
        const int v = std::atoi(ev);
        if (v >= 256 && v <= 32768) return v;
    }
    return 0;
}

// Rows the forward scratch must hold from load on with several slots, so that no request allocates device memory:
// a prefill chunk, an MTP catch-up of `mtp_catchup_rows` hidden states, or a shared / verify step of `step_rows`.
inline int nc_slot_scratch_rows(int prefill_step, int mtp_catchup_rows, int step_rows) {
    int r = prefill_step;
    if (mtp_catchup_rows > r) r = mtp_catchup_rows;
    if (step_rows > r) r = step_rows;
    return r;
}

// Device bytes a slot-mode load still allocates after the routed experts are sized, with every expert resident: one
// int32 slot map of `num_experts` per MoE layer (MTP's included), the peer buffers of --tp 2 / --ep (two all-reduce
// slots of `ar_rows` rows, the INT8 pack buffer, flags, sync word and the two peer tables) and the 64-byte position
// buffer. The scratch and the whole KV memory are taken before the experts, so no request allocates afterwards.
inline uint64_t nc_slot_after_experts_bytes(int moe_layers, int num_experts, bool peer_bufs, int dim, int latent,
                                            int ar_rows) {
    uint64_t b = (uint64_t)moe_layers * (uint64_t)num_experts * sizeof(int32_t) + 64;
    if (peer_bufs) {
        const uint64_t row_b = ((uint64_t)dim * 2 > (uint64_t)latent * 4) ? (uint64_t)dim * 2 : (uint64_t)latent * 4;
        const uint64_t wide = (uint64_t)(dim > latent ? dim : latent);
        const uint64_t pack = ((((uint64_t)ar_rows * wide) + 15ULL) & ~15ULL) + (uint64_t)ar_rows * sizeof(float);
        b += 2ULL * (uint64_t)ar_rows * row_b + pack + 64 + 256 + 2 * sizeof(uint64_t) + 2 * sizeof(uint64_t);
    }
    return b;
}

// Device memory a slot-mode load keeps free after the experts: the driver margin (--vram-reserve-mb /
// XE_VRAM_RESERVE_MB, which L0Runtime also enforces on every allocation) plus any extra reserve, each counted once, plus
// what the load allocates after the experts. The scratch is already allocated, so no scratch term remains.
inline uint64_t nc_slot_vram_reserve(uint64_t driver_margin, uint64_t after_experts) {
    return driver_margin + after_experts;
}

// Grows the KV memory of one slot on every rank before a parallel forward. `fits(rank)` maps the memory on that rank
// (each rank must try, so no short-circuit), `make_room()` frees an idle slot on every rank and returns false when
// there is none. Returns false when the memory stays short.
template <class Fits, class MakeRoom>
inline bool nc_reserve_all_ranks(int n_ranks, Fits&& fits, MakeRoom&& make_room) {
    for (int guard = 0; guard < (1 << 16); ++guard) {
        bool ok = true;
        for (int r = 0; r < n_ranks; ++r) ok = fits(r) && ok;
        if (ok) return true;
        if (!make_room()) return false;
    }
    return false;
}

} // namespace xe2
