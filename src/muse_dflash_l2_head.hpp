// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in XeDraft-v2 L2-resident shortlist draft head (INT4 g128, split static + dynamic LRU prompt ring)
// for Muse Glimmer 1.5 DFlash-2 (kernels/xedraft_v2_l2_head.cl).
//
// Zero external checkpoint conversion: repacks Muse's existing lm_head (EXL3 mul1, fractional_q4, or BF16)
// into per-row signed INT4 g128 at load time in host RAM, uploads static + ring tiers to GPU in the exact
// q4df_w4 [N/16, K/128, 16, 16] layout, and applies dirty LRU ring updates via batched block H2D.

#include "l0_runtime.hpp"
#include "muse_glimmer_config.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace xe2 {

struct MuseDFlashL2Head {
    static constexpr int kTopKOut = 16;
    static constexpr int kDefaultStaticN = 12288;
    static constexpr int kDefaultRingN = 4096;

    bool enabled = false;
    bool ready = false;
    int vocab = 0;
    int K = 0;
    int ng = 0;          // K / 128
    int static_n = 0;
    int ring_n = 0;
    int total_v = 0;
    int n_chunks = 0;    // total_v / 128

    // Kernel module & handles (kernels/xedraft_v2_l2_head.cl)
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t k_m8 = nullptr;
    ze_kernel_handle_t k_m16 = nullptr;
    ze_kernel_handle_t k_merge = nullptr;

    // Device buffers (static immutable tier + dynamic LRU ring tier)
    void* d_w_static = nullptr;
    void* d_sc_static = nullptr;
    void* d_ids_static = nullptr;
    void* d_w_ring = nullptr;
    void* d_sc_ring = nullptr;
    void* d_ids_ring = nullptr;
    void* d_part_val = nullptr;
    void* d_part_idx = nullptr;
    void* d_out_val = nullptr;
    void* d_out_vocab = nullptr;
    float* h_out_val = nullptr;    // pinned [16, 16]
    int32_t* h_out_vocab = nullptr; // pinned [16, 16]

    // Pre-repacked full-vocab INT4 g128 host table (row-major per token ID)
    // words: [V, K/8] uint32, scales: [V, K/128] float
    std::vector<uint32_t> host_words;
    std::vector<float> host_scales;

    // Host mirror of the dynamic ring tier in tiled GPU layout for coalesced dirty-block uploads
    std::vector<uint32_t> ring_w_host;
    std::vector<float> ring_sc_host;
    std::vector<int32_t> ring_ids_host;
    std::vector<int32_t> ring_init;
    std::vector<uint8_t> dirty_blk; // [ring_n / 16]
    bool ring_dirty_any = false;

    // Exact deterministic LRU table
    std::vector<int32_t> id_slot;    // [V] -> [0, static_n + ring_n) or -1
    std::vector<int32_t> slot_id;    // [static_n + ring_n] -> vocab id
    std::vector<int32_t> lru_older;  // [ring_n]
    std::vector<int32_t> lru_newer;  // [ring_n]
    int lru_old = -1;
    int lru_new = -1;

    // Telemetry
    uint64_t calls = 0;
    uint64_t obs_total = 0;
    uint64_t obs_static_hit = 0;
    uint64_t obs_ring_hit = 0;
    uint64_t obs_miss = 0;
    uint64_t ring_flushes = 0;
    uint64_t ring_blocks_uploaded = 0;

    static int parse_env_int_mult128(const char* name, int dflt, int lo, int hi) {
        const char* raw = std::getenv(name);
        if (!raw || raw[0] == '\0') return dflt;
        char* end = nullptr;
        const long v = std::strtol(raw, &end, 10);
        if (!end || *end != '\0' || v < lo || v > hi || (v % 128) != 0) {
            throw std::runtime_error(std::string("MuseDFlashL2Head: invalid ") + name + "='" + raw +
                                     "' (expected multiple of 128 in [" + std::to_string(lo) + ", " +
                                     std::to_string(hi) + "])");
        }
        return (int)v;
    }

    static bool env_requested() {
        const char* raw = std::getenv("XE_MUSE_DFLASH_L2_HEAD");
        if (!raw || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
        if (std::strcmp(raw, "1") == 0) return true;
        throw std::runtime_error("MuseDFlashL2Head: XE_MUSE_DFLASH_L2_HEAD must be 0 or 1 (got '" +
                                 std::string(raw) + "')");
    }

    static std::vector<int32_t> try_load_vocab_map(const std::string& path, int vocab_sz) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return {};
        f.seekg(0, std::ios::end);
        const std::streamoff bytes = f.tellg();
        if (bytes <= 0 || (bytes % 4) != 0 || bytes > (std::streamoff)vocab_sz * 4) {
            throw std::runtime_error("MuseDFlashL2Head: invalid vocab map size in " + path);
        }
        f.seekg(0);
        std::vector<int32_t> out((size_t)(bytes / 4));
        if (!f.read(reinterpret_cast<char*>(out.data()), bytes)) {
            throw std::runtime_error("MuseDFlashL2Head: failed reading vocab map " + path);
        }
        std::vector<uint8_t> seen((size_t)vocab_sz, 0);
        for (size_t i = 0; i < out.size(); ++i) {
            const int32_t id = out[i];
            if (id < 0 || id >= vocab_sz || seen[(size_t)id]) {
                throw std::runtime_error("MuseDFlashL2Head: invalid/duplicate id in vocab map " + path);
            }
            seen[(size_t)id] = 1;
        }
        return out;
    }

    static float f16_to_f32(uint16_t h) noexcept {
        return exl3_f16_to_f32(h);
    }

    static float bf16_to_f32(uint16_t b) noexcept {
        return exl3_bf16_to_f32(b);
    }

    static void quantize_row_w4_g128(const float* src, int K_dim, uint32_t* dst_w, float* dst_sc) noexcept {
        const int n_grp = K_dim >> 7;
        for (int g = 0; g < n_grp; ++g) {
            const float* gp = src + (size_t)g * 128;
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) {
                const float v = gp[i];
                const float a = std::isfinite(v) ? std::fabs(v) : 0.0f;
                if (a > amax) amax = a;
            }
            const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            dst_sc[g] = amax / 7.0f;
            for (int j = 0; j < 16; ++j) {
                uint32_t word = 0u;
                for (int t = 0; t < 8; ++t) {
                    const float v = gp[j * 8 + t];
                    const int q = (amax > 0.0f && std::isfinite(v))
                                      ? std::clamp((int)std::lrintf(v * inv), -7, 7)
                                      : 0;
                    word |= ((uint32_t)q & 15u) << (4 * t);
                }
                dst_w[(size_t)g * 16 + (size_t)j] = word;
            }
        }
    }

    void repack_exl3_lm_head(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                             const std::string& base_name, const Exl3Config& exl3_cfg) {
        const auto& meta = exl3_cfg.require_exl3_mul1(base_name);
        const TensorView& tv_tr = st.has(base_name + ".trellis") ? st.get(base_name + ".trellis")
                                                                 : st.get(base_name + ".qweight");
        const TensorView& tv_suh = st.get(base_name + ".suh");
        const TensorView& tv_svh = st.get(base_name + ".svh");
        const int stored_k = tv_suh.shape.empty() ? 0 : (int)tv_suh.shape[0];
        const int stored_n = tv_svh.shape.empty() ? 0 : (int)tv_svh.shape[0];
        if (stored_k != K || (K & 127) != 0 || stored_n < vocab || (stored_n & 127) != 0) {
            throw std::runtime_error("MuseDFlashL2Head: EXL3 lm_head geometry mismatch");
        }
        std::vector<uint16_t> raw_tr(tv_tr.nbytes / 2);
        stream.read_host(st, tv_tr, raw_tr.data());
        std::vector<uint16_t> suh_u16(tv_suh.nbytes / 2), svh_u16(tv_svh.nbytes / 2);
        stream.read_host(st, tv_suh, suh_u16.data());
        stream.read_host(st, tv_svh, svh_u16.data());
        std::vector<float> suh((size_t)K), svh((size_t)stored_n);
        for (int k = 0; k < K; ++k) suh[(size_t)k] = f16_to_f32(suh_u16[(size_t)k]);
        for (int n = 0; n < stored_n; ++n) svh[(size_t)n] = f16_to_f32(svh_u16[(size_t)n]);

        const auto& lut = exl3_mul1_lut();
        const auto win = exl3_make_bit_windows(meta.bits2);
        const int n_kblk = K / 128;
        const int n_nblk = stored_n / 128;
        const int full_tn = stored_n / 16;
        const int nw16 = 8 * meta.bits2;
        const int nwords = 4 * meta.bits2;

        host_words.assign((size_t)vocab * (size_t)(K / 8), 0u);
        host_scales.assign((size_t)vocab * (size_t)ng, 0.0f);

        auto worker = [&](int nb0, int nb1) {
            alignas(64) float tile128[128 * 128];
            std::vector<float> w_stripe(128u * (size_t)K);
            for (int nb = nb0; nb < nb1; ++nb) {
                const int n0 = nb * 128;
                const int valid_n = std::min(128, vocab - n0);
                if (valid_n <= 0) break;
                const float* sv_blk = svh.data() + n0;
                for (int kb = 0; kb < n_kblk; ++kb) {
                    const int k0 = kb * 128;
                    const float* su_blk = suh.data() + k0;
                    for (int kt = 0; kt < 8; ++kt) {
                        const size_t tr_row = (size_t)(kb * 8 + kt) * (size_t)full_tn + (size_t)(nb * 8);
                        for (int nt = 0; nt < 8; ++nt) {
                            const uint16_t* tsrc = raw_tr.data() + (tr_row + (size_t)nt) * (size_t)nw16;
                            exl3_decode_tile16_fast(tsrc, nwords, win, lut,
                                                    tile128 + (size_t)(kt * 16) * 128u + (size_t)(nt * 16), 128u);
                        }
                    }
                    for (int len = 1; len < 128; len <<= 1) {
                        for (int i = 0; i < 128; i += 2 * len) {
                            for (int j = 0; j < len; ++j) {
                                float* r0 = tile128 + (size_t)(i + j) * 128u;
                                float* r1 = tile128 + (size_t)(i + j + len) * 128u;
                                for (int c = 0; c < 128; ++c) {
                                    const float a = r0[c], b = r1[c];
                                    r0[c] = a + b;
                                    r1[c] = a - b;
                                }
                            }
                        }
                    }
                    for (int k = 0; k < 128; ++k) {
                        float* row = tile128 + (size_t)k * 128u;
                        const float su = su_blk[k] * kExl3InvSqrt128;
                        for (int c = 0; c < 128; ++c) row[c] *= su;
                        exl3_fwht_inplace(row, 128);
                        for (int c = 0; c < valid_n; ++c) {
                            w_stripe[(size_t)c * (size_t)K + (size_t)(k0 + k)] = row[c] * sv_blk[c];
                        }
                    }
                }
                for (int c = 0; c < valid_n; ++c) {
                    const size_t r = (size_t)(n0 + c);
                    quantize_row_w4_g128(w_stripe.data() + (size_t)c * (size_t)K, K,
                                         host_words.data() + r * (size_t)(K / 8),
                                         host_scales.data() + r * (size_t)ng);
                }
            }
        };

        const int hw = (int)std::thread::hardware_concurrency();
        const int nt = std::max(1, std::min({16, hw > 0 ? hw : 4, n_nblk}));
        std::vector<std::thread> threads;
        threads.reserve((size_t)(nt - 1));
        for (int t = 1; t < nt; ++t) {
            threads.emplace_back([&, t] { worker((t * n_nblk) / nt, ((t + 1) * n_nblk) / nt); });
        }
        worker(0, n_nblk / nt);
        for (auto& th : threads) th.join();
    }

    void repack_q4_lm_head(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                           const std::string& base_name) {
        const TensorView* tv_w = st.has(base_name + ".weight_packed") ? &st.get(base_name + ".weight_packed") : nullptr;
        const TensorView* tv_s = st.has(base_name + ".weight_scale") ? &st.get(base_name + ".weight_scale")
                               : st.has(base_name + ".weight_scales") ? &st.get(base_name + ".weight_scales") : nullptr;
        const TensorView* tv_o = st.has(base_name + ".weight_offset") ? &st.get(base_name + ".weight_offset")
                               : st.has(base_name + ".weight_offsets") ? &st.get(base_name + ".weight_offsets") : nullptr;
        if (!tv_w || !tv_s || !tv_o || (K % 256) != 0) {
            throw std::runtime_error("MuseDFlashL2Head: missing/unsupported fractional_q4 lm_head tensors");
        }
        const int G = K / 256;
        std::vector<uint8_t> wp(tv_w->nbytes), rs(tv_s->nbytes), ro(tv_o->nbytes);
        stream.read_host(st, *tv_w, wp.data());
        stream.read_host(st, *tv_s, rs.data());
        stream.read_host(st, *tv_o, ro.data());
        const bool trans_s = (tv_s->shape.size() == 2 && tv_s->shape[0] == G && tv_s->shape[1] == vocab);
        auto read_f = [&](const std::vector<uint8_t>& buf, const TensorView& tv, int r, int g) -> float {
            const size_t idx = trans_s ? ((size_t)g * (size_t)vocab + (size_t)r) : ((size_t)r * (size_t)G + (size_t)g);
            if (tv.dtype == "F16") {
                uint16_t h = 0; std::memcpy(&h, buf.data() + idx * 2, 2); return f16_to_f32(h);
            }
            if (tv.dtype == "BF16") {
                uint16_t b = 0; std::memcpy(&b, buf.data() + idx * 2, 2); return bf16_to_f32(b);
            }
            float f = 0.0f; std::memcpy(&f, buf.data() + idx * 4, 4); return f;
        };
        host_words.assign((size_t)vocab * (size_t)(K / 8), 0u);
        host_scales.assign((size_t)vocab * (size_t)ng, 0.0f);
        std::vector<float> row((size_t)K);
        for (int r = 0; r < vocab; ++r) {
            const uint8_t* wr = wp.data() + (size_t)r * (size_t)(K / 2);
            for (int g = 0; g < G; ++g) {
                const float sc = read_f(rs, *tv_s, r, g);
                const float of = read_f(ro, *tv_o, r, g);
                for (int j = 0; j < 128; ++j) {
                    const uint8_t b = wr[(size_t)g * 128 + (size_t)j];
                    row[(size_t)g * 256 + (size_t)(2 * j)]     = ((float)(b & 0xFu) + of) * sc;
                    row[(size_t)g * 256 + (size_t)(2 * j + 1)] = ((float)(b >> 4)   + of) * sc;
                }
            }
            quantize_row_w4_g128(row.data(), K,
                                 host_words.data() + (size_t)r * (size_t)(K / 8),
                                 host_scales.data() + (size_t)r * (size_t)ng);
        }
    }

    void repack_bf16_lm_head(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                             const std::string& base_name) {
        const TensorView& tv = st.get(base_name + ".weight");
        const size_t elem_b = (tv.dtype == "F32") ? 4 : 2;
        std::vector<uint8_t> raw(tv.nbytes);
        stream.read_host(st, tv, raw.data());
        host_words.assign((size_t)vocab * (size_t)(K / 8), 0u);
        host_scales.assign((size_t)vocab * (size_t)ng, 0.0f);
        std::vector<float> row((size_t)K);
        for (int r = 0; r < vocab; ++r) {
            const uint8_t* rp = raw.data() + (size_t)r * (size_t)K * elem_b;
            for (int k = 0; k < K; ++k) {
                if (tv.dtype == "BF16") {
                    uint16_t b = 0; std::memcpy(&b, rp + (size_t)k * 2, 2); row[(size_t)k] = bf16_to_f32(b);
                } else if (tv.dtype == "F16") {
                    uint16_t h = 0; std::memcpy(&h, rp + (size_t)k * 2, 2); row[(size_t)k] = f16_to_f32(h);
                } else {
                    float f = 0.0f; std::memcpy(&f, rp + (size_t)k * 4, 4); row[(size_t)k] = f;
                }
            }
            quantize_row_w4_g128(row.data(), K,
                                 host_words.data() + (size_t)r * (size_t)(K / 8),
                                 host_scales.data() + (size_t)r * (size_t)ng);
        }
    }

    void write_tiled_row(int slot_local, int vocab_id, uint32_t* dst_w, float* dst_sc) const noexcept {
        const int nb = slot_local >> 4;
        const int sub = slot_local & 15;
        const uint32_t* rw = host_words.data() + (size_t)vocab_id * (size_t)(K / 8);
        const float* rs = host_scales.data() + (size_t)vocab_id * (size_t)ng;
        for (int g = 0; g < ng; ++g) {
            const size_t grp = (size_t)nb * (size_t)ng + (size_t)g;
            dst_sc[grp * 16 + (size_t)sub] = rs[g];
            for (int j = 0; j < 16; ++j) {
                dst_w[grp * 256 + (size_t)j * 16 + (size_t)sub] = rw[(size_t)g * 16 + (size_t)j];
            }
        }
    }

    void lru_reset_links() {
        lru_older.resize((size_t)ring_n);
        lru_newer.resize((size_t)ring_n);
        for (int r = 0; r < ring_n; ++r) {
            lru_older[(size_t)r] = (r + 1 < ring_n) ? (r + 1) : -1;
            lru_newer[(size_t)r] = r - 1;
        }
        lru_old = ring_n - 1;
        lru_new = (ring_n > 0) ? 0 : -1;
    }

    void lru_touch(int r) noexcept {
        if (r == lru_new) return;
        const int older = lru_older[(size_t)r];
        const int newer = lru_newer[(size_t)r];
        if (older != -1) lru_newer[(size_t)older] = newer;
        else lru_old = newer;
        lru_older[(size_t)newer] = older;
        lru_older[(size_t)r] = lru_new;
        lru_newer[(size_t)r] = -1;
        lru_newer[(size_t)lru_new] = r;
        lru_new = r;
    }

    void init(L0Runtime& rt, const std::string& kernel_dir, const std::string& model_dir,
              const std::string& draft_dir, const MuseGlimmerConfig& cfg,
              const Exl3Config* exl3_cfg) {
        enabled = env_requested();
        if (!enabled) return;
        vocab = cfg.vocab_size;
        K = cfg.hidden_size;
        if (vocab <= 0 || K <= 0 || (K & 127) != 0) {
            throw std::runtime_error("MuseDFlashL2Head: invalid model geometry");
        }
        ng = K >> 7;
        static_n = parse_env_int_mult128("XE_MUSE_DFLASH_L2_STATIC_N", kDefaultStaticN, 128, vocab);
        ring_n = parse_env_int_mult128("XE_MUSE_DFLASH_L2_RING_N", kDefaultRingN, 0, 4096);
        if ((int64_t)static_n + ring_n > vocab) {
            throw std::runtime_error("MuseDFlashL2Head: static_n + ring_n exceeds vocab_size");
        }
        total_v = static_n + ring_n;
        n_chunks = total_v >> 7;

        const auto t0 = std::chrono::steady_clock::now();
        mod = rt.load_module(kernel_dir, "xedraft_v2_l2_head",
                             "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_m8 = rt.get_kernel(mod, "muse_xedraft_v2_head_w4_top16_m8");
        k_m16 = rt.get_kernel(mod, "muse_xedraft_v2_head_w4_top16_m16");
        k_merge = rt.get_kernel(mod, "muse_xedraft_v2_head_top16_merge_remap");

        // Build static + initial ring token lists
        std::vector<int32_t> mapped;
        if (const char* mp = std::getenv("XE_MUSE_DFLASH_L2_MAP"); mp && mp[0] != '\0') {
            mapped = try_load_vocab_map(mp, vocab);
            if (mapped.empty()) throw std::runtime_error("MuseDFlashL2Head: cannot open XE_MUSE_DFLASH_L2_MAP=" + std::string(mp));
        } else {
            for (const std::string& cand : {draft_dir + "/dflash_vocab_map.i32", model_dir + "/dflash_vocab_map.i32"}) {
                if (std::filesystem::exists(cand)) {
                    mapped = try_load_vocab_map(cand, vocab);
                    break;
                }
            }
        }
        id_slot.assign((size_t)vocab, -1);
        slot_id.assign((size_t)total_v, 0);
        std::vector<uint8_t> taken((size_t)vocab, 0);
        int fill = 0;
        if (!mapped.empty()) {
            for (int32_t id : mapped) {
                if (fill >= static_n) break;
                slot_id[(size_t)fill] = id;
                id_slot[(size_t)id] = fill;
                taken[(size_t)id] = 1;
                ++fill;
            }
        } else {
            // Byte-level BPE IDs 0..N are frequency-ordered merges; reserve top 32 slots for special BOS/EOS/PAD tokens.
            const int special_base = 200000;
            const int special_cnt = (vocab > special_base) ? std::min(32, vocab - special_base) : 0;
            const int bpe_limit = std::max(0, static_n - special_cnt);
            for (int32_t id = 0; id < bpe_limit && fill < static_n; ++id) {
                slot_id[(size_t)fill] = id;
                id_slot[(size_t)id] = fill;
                taken[(size_t)id] = 1;
                ++fill;
            }
            for (int s = 0; s < special_cnt && fill < static_n; ++s) {
                const int32_t id = special_base + s;
                if (!taken[(size_t)id]) {
                    slot_id[(size_t)fill] = id;
                    id_slot[(size_t)id] = fill;
                    taken[(size_t)id] = 1;
                    ++fill;
                }
            }
        }
        for (int32_t id = 0; id < vocab && fill < static_n; ++id) {
            if (taken[(size_t)id]) continue;
            slot_id[(size_t)fill] = id;
            id_slot[(size_t)id] = fill;
            taken[(size_t)id] = 1;
            ++fill;
        }
        ring_init.clear();
        ring_init.reserve((size_t)ring_n);
        for (size_t i = (size_t)static_n; i < mapped.size() && (int)ring_init.size() < ring_n; ++i) {
            if (!taken[(size_t)mapped[i]]) {
                taken[(size_t)mapped[i]] = 1;
                ring_init.push_back(mapped[i]);
            }
        }
        for (int32_t id = 0; id < vocab && (int)ring_init.size() < ring_n; ++id) {
            if (taken[(size_t)id]) continue;
            taken[(size_t)id] = 1;
            ring_init.push_back(id);
        }
        for (int r = 0; r < ring_n; ++r) {
            const int32_t id = ring_init[(size_t)r];
            slot_id[(size_t)(static_n + r)] = id;
            id_slot[(size_t)id] = static_n + r;
        }
        lru_reset_links();

        // Repack Muse target lm_head rows into host INT4 g128 table
        SafetensorsStore st;
        st.open_dir(model_dir);
        SafetensorsStore::H2DStream stream(rt);
        std::string pfx = (st.has("model.language_model.embed_tokens.weight") ||
                           st.has("model.language_model.embed_tokens.weight_packed"))
                              ? "model.language_model."
                              : "model.";
        std::string lm_base = "lm_head";
        if (!(st.has("lm_head.weight") || st.has("lm_head.weight_packed") ||
              st.has("lm_head.trellis") || st.has("lm_head.qweight"))) {
            lm_base = pfx + "embed_tokens";
        }
        if (cfg.quant_format == MuseQuantFormat::EXL3_MUL1 && exl3_cfg != nullptr &&
            (st.has(lm_base + ".trellis") || st.has(lm_base + ".qweight"))) {
            repack_exl3_lm_head(st, stream, lm_base, *exl3_cfg);
        } else if (cfg.quant_format == MuseQuantFormat::FRACTIONAL_Q4 &&
                   st.has(lm_base + ".weight_packed")) {
            repack_q4_lm_head(st, stream, lm_base);
        } else if (st.has(lm_base + ".weight")) {
            repack_bf16_lm_head(st, stream, lm_base);
        } else {
            throw std::runtime_error("MuseDFlashL2Head: unsupported lm_head format for " + lm_base);
        }
        st.drop_pages();

        // Pack static tier + initial ring tier and upload to GPU
        const size_t st_w_elems = (size_t)static_n * (size_t)(K / 8);
        const size_t st_sc_elems = (size_t)static_n * (size_t)ng;
        std::vector<uint32_t> st_w(st_w_elems, 0u);
        std::vector<float> st_sc(st_sc_elems, 0.0f);
        for (int s = 0; s < static_n; ++s) {
            write_tiled_row(s, slot_id[(size_t)s], st_w.data(), st_sc.data());
        }
        d_w_static = rt.alloc_device(st_w_elems * sizeof(uint32_t), 64);
        d_sc_static = rt.alloc_device(st_sc_elems * sizeof(float), 64);
        d_ids_static = rt.alloc_device((size_t)static_n * sizeof(int32_t), 64);
        {
            L0Runtime::DmaUnwindGuard guard(rt);
            rt.h2d(d_w_static, st_w.data(), st_w_elems * sizeof(uint32_t)); // h2d-batch-synced
            rt.h2d(d_sc_static, st_sc.data(), st_sc_elems * sizeof(float)); // h2d-batch-synced
            rt.h2d(d_ids_static, slot_id.data(), (size_t)static_n * sizeof(int32_t)); // h2d-batch-synced
            rt.sync();
        }

        if (ring_n > 0) {
            const size_t rg_w_elems = (size_t)ring_n * (size_t)(K / 8);
            const size_t rg_sc_elems = (size_t)ring_n * (size_t)ng;
            ring_w_host.assign(rg_w_elems, 0u);
            ring_sc_host.assign(rg_sc_elems, 0.0f);
            ring_ids_host.assign((size_t)ring_n, 0);
            dirty_blk.assign((size_t)(ring_n >> 4), 0);
            for (int r = 0; r < ring_n; ++r) {
                const int32_t id = ring_init[(size_t)r];
                ring_ids_host[(size_t)r] = id;
                write_tiled_row(r, id, ring_w_host.data(), ring_sc_host.data());
            }
            d_w_ring = rt.alloc_device(rg_w_elems * sizeof(uint32_t), 64);
            d_sc_ring = rt.alloc_device(rg_sc_elems * sizeof(float), 64);
            d_ids_ring = rt.alloc_device((size_t)ring_n * sizeof(int32_t), 64);
            {
                L0Runtime::DmaUnwindGuard guard(rt);
                rt.h2d(d_w_ring, ring_w_host.data(), rg_w_elems * sizeof(uint32_t)); // h2d-batch-synced
                rt.h2d(d_sc_ring, ring_sc_host.data(), rg_sc_elems * sizeof(float)); // h2d-batch-synced
                rt.h2d(d_ids_ring, ring_ids_host.data(), (size_t)ring_n * sizeof(int32_t)); // h2d-batch-synced
                rt.sync();
            }
        }

        // Scratch for top-16 partial + merged remapped output (supports up to 16 rows)
        const size_t part_elems = 16ULL * (size_t)n_chunks * 16ULL;
        d_part_val = rt.alloc_device(part_elems * sizeof(float), 64);
        d_part_idx = rt.alloc_device(part_elems * sizeof(int32_t), 64);
        d_out_val = rt.alloc_device(16ULL * kTopKOut * sizeof(float), 64);
        d_out_vocab = rt.alloc_device(16ULL * kTopKOut * sizeof(int32_t), 64);
        h_out_val = static_cast<float*>(rt.alloc_host(16ULL * kTopKOut * sizeof(float)));
        h_out_vocab = static_cast<int32_t*>(rt.alloc_host(16ULL * kTopKOut * sizeof(int32_t)));

        const double init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double total_mib = (double)((size_t)total_v * ((size_t)(K / 2) + (size_t)ng * 4)) / (1024.0 * 1024.0);
        const double host_mib = (double)((size_t)vocab * ((size_t)(K / 2) + (size_t)ng * 4)) / (1024.0 * 1024.0);
        std::fprintf(stderr,
                     "[MuseDFlashL2Head] ON: static=%d ring=%d total=%d K=%d (%.2f MiB GPU, %.1f MiB host table, map=%s, init=%.0fms)\n",
                     static_n, ring_n, total_v, K, total_mib, host_mib,
                     mapped.empty() ? "bpe+special" : "file", init_ms);
        ready = true;
    }

    void observe(const int32_t* ids, int n) noexcept {
        if (!ready || ring_n <= 0 || !ids || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= vocab) continue;
            ++obs_total;
            int slot = id_slot[(size_t)id];
            if (slot >= 0 && slot < static_n) {
                ++obs_static_hit;
                continue;
            }
            if (slot >= static_n) {
                ++obs_ring_hit;
                lru_touch(slot - static_n);
                continue;
            }
            ++obs_miss;
            const int r = lru_old;
            slot = static_n + r;
            const int32_t old_id = slot_id[(size_t)slot];
            id_slot[(size_t)old_id] = -1;
            slot_id[(size_t)slot] = id;
            id_slot[(size_t)id] = slot;
            ring_ids_host[(size_t)r] = id;
            write_tiled_row(r, id, ring_w_host.data(), ring_sc_host.data());
            dirty_blk[(size_t)(r >> 4)] = 1;
            ring_dirty_any = true;
            lru_touch(r);
        }
    }

    void reset() noexcept {
        if (!ready || ring_n <= 0) return;
        for (int r = 0; r < ring_n; ++r) {
            const int slot = static_n + r;
            const int32_t want = ring_init[(size_t)r];
            const int32_t cur = slot_id[(size_t)slot];
            if (cur != want) {
                id_slot[(size_t)cur] = -1;
                slot_id[(size_t)slot] = want;
                id_slot[(size_t)want] = slot;
                ring_ids_host[(size_t)r] = want;
                write_tiled_row(r, want, ring_w_host.data(), ring_sc_host.data());
                dirty_blk[(size_t)(r >> 4)] = 1;
                ring_dirty_any = true;
            }
        }
        lru_reset_links();
    }

    void flush_dirty_ring(L0Runtime& rt) {
        if (!ready || ring_n <= 0 || !ring_dirty_any) return;
        const int n_blk = ring_n >> 4;
        const size_t blk_w_elems = (size_t)ng * 256ULL;
        const size_t blk_sc_elems = (size_t)ng * 16ULL;
        size_t uploaded = 0;
        {
            L0Runtime::DmaUnwindGuard guard(rt);
            int b = 0;
            while (b < n_blk) {
                if (!dirty_blk[(size_t)b]) { ++b; continue; }
                const int b0 = b;
                while (b < n_blk && dirty_blk[(size_t)b]) {
                    dirty_blk[(size_t)b] = 0;
                    ++b;
                }
                const int cnt = b - b0;
                rt.h2d(static_cast<uint32_t*>(d_w_ring) + (size_t)b0 * blk_w_elems,
                       ring_w_host.data() + (size_t)b0 * blk_w_elems,
                       (size_t)cnt * blk_w_elems * sizeof(uint32_t)); // h2d-batch-synced
                rt.h2d(static_cast<float*>(d_sc_ring) + (size_t)b0 * blk_sc_elems,
                       ring_sc_host.data() + (size_t)b0 * blk_sc_elems,
                       (size_t)cnt * blk_sc_elems * sizeof(float)); // h2d-batch-synced
                rt.h2d(static_cast<int32_t*>(d_ids_ring) + (size_t)b0 * 16ULL,
                       ring_ids_host.data() + (size_t)b0 * 16ULL,
                       (size_t)cnt * 16ULL * sizeof(int32_t)); // h2d-batch-synced
                uploaded += (size_t)cnt;
            }
            rt.sync();
        }
        ring_dirty_any = false;
        ++ring_flushes;
        ring_blocks_uploaded += uploaded;
    }

    size_t active_weight_bytes() const noexcept {
        return (size_t)total_v * ((size_t)(K / 2) + (size_t)ng * sizeof(float));
    }

    void enqueue_top16(L0Runtime& rt, void* h_mask, int M) {
        void* wr = (ring_n > 0) ? d_w_ring : d_w_static;
        void* sr = (ring_n > 0) ? d_sc_ring : d_sc_static;
        void* ir = (ring_n > 0) ? d_ids_ring : d_ids_static;
        ze_kernel_handle_t kh = (M <= 8) ? k_m8 : k_m16;
        rt.ts_project(M, -1, "df_lm_head", [&] { return active_weight_bytes(); }, [&] {
            rt.launch(kh, (uint32_t)n_chunks, 1u, 1u, 128u, 1u, 1u,
                      h_mask, d_w_static, d_sc_static, wr, sr,
                      d_part_val, d_part_idx, M, static_n, ring_n, K);
            rt.launch(k_merge, 1u, (uint32_t)M, 1u, 256u, 1u, 1u,
                      d_part_val, d_part_idx, d_ids_static, ir,
                      d_out_val, d_out_vocab, static_n, n_chunks, kTopKOut);
        });
        rt.d2h(h_out_vocab, d_out_vocab, (size_t)M * kTopKOut * sizeof(int32_t));
        rt.d2h(h_out_val, d_out_val, (size_t)M * kTopKOut * sizeof(float));
        ++calls;
    }

    std::string stats() const {
        if (!ready) return "";
        const double hit_pct = obs_total > 0
                                   ? 100.0 * (double)(obs_static_hit + obs_ring_hit) / (double)obs_total
                                   : 0.0;
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "l2head=%d+%d(calls=%llu,hit=%.1f%%,miss=%llu,flushes=%llu,blks=%llu)",
                      static_n, ring_n, (unsigned long long)calls, hit_pct,
                      (unsigned long long)obs_miss, (unsigned long long)ring_flushes,
                      (unsigned long long)ring_blocks_uploaded);
        return buf;
    }
};

} // namespace xe2
