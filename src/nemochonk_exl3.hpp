// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native zero-conversion EXL3 (mul1) contract, tensor name mapper, schema validator,
// 2-matrix Shortcut-Latent MoE slab layout, and CPU grouping/un-permutation planner
// for Mistral 5 / NemoChonk (Nano 95B-A7B & Flash 422B-A24B).
//
// Pure host C++20, free of Level-Zero dependencies so every contract is verified in CPU unit tests.

#include "nemochonk_config.hpp"
#include "qwen4_exl3.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

// =========================================================================
// Tensor Name Mapper: Mistral Consolidated (params.json) vs. HF EXL3
// =========================================================================

struct NcTensorNames {
    bool hf = false;

    explicit NcTensorNames(bool is_hf = false) : hf(is_hf) {}

    std::string tok_emb_base() const { return hf ? "model.language_model.embed_tokens" : "tok_embeddings"; }
    std::string lm_head_base() const { return hf ? "lm_head" : "output"; }
    std::string final_norm_w() const { return hf ? "model.language_model.norm.weight" : "norm.weight"; }
    std::string final_read_logit() const {
        return hf ? "model.language_model.wide_residual_readout.read_logit" : "wide_residual_readout.read_logit";
    }

    std::string mixer_prefix(const NemoChonkBlockSpec& b) const {
        return hf ? ("model.language_model.layers." + std::to_string(b.block_idx) + ".")
                  : ("layers." + std::to_string(b.mixer_sublayer) + ".");
    }
    std::string ffn_prefix(const NemoChonkBlockSpec& b) const {
        return hf ? ("model.language_model.layers." + std::to_string(b.block_idx) + ".")
                  : ("layers." + std::to_string(b.ffn_sublayer) + ".");
    }
    std::string mtp_layer_prefix() const { return hf ? "mtp.layers.0." : "mtp_layers.0."; }

    std::string attn_read_logit(const std::string& mp) const { return mp + "attention_connection.reader.read_logit"; }
    std::string attn_write_logit(const std::string& mp) const { return mp + "attention_connection.writer.write_logit"; }
    std::string attn_ret_logit(const std::string& mp) const {
        return mp + (hf ? "attention_connection.writer.retention_logit"
                        : "attention_connection.writer.discount.retention_logit");
    }
    std::string attn_norm_w(const std::string& mp) const { return mp + "attention_norm.weight"; }

    std::string ffn_read_logit(const std::string& fp) const { return fp + "ffn_connection.reader.read_logit"; }
    std::string ffn_write_logit(const std::string& fp) const { return fp + "ffn_connection.writer.write_logit"; }
    std::string ffn_ret_logit(const std::string& fp) const {
        return fp + (hf ? "ffn_connection.writer.retention_logit"
                        : "ffn_connection.writer.discount.retention_logit");
    }
    std::string ffn_norm_w(const std::string& fp) const { return fp + "ffn_norm.weight"; }

    // GDP mixer
    std::string gdp_wq(const std::string& mp) const { return mp + (hf ? "mixer.q_proj" : "attention.wq"); }
    std::string gdp_wk(const std::string& mp) const { return mp + (hf ? "mixer.k_proj" : "attention.wk"); }
    std::string gdp_wv(const std::string& mp) const { return mp + (hf ? "mixer.v_proj" : "attention.wv"); }
    std::string gdp_wo_gate(const std::string& mp) const { return mp + (hf ? "mixer.o_gate_proj" : "attention.wo_gate"); }
    std::string gdp_wo(const std::string& mp) const { return mp + (hf ? "mixer.o_proj" : "attention.wo"); }
    std::string gdp_w_decay(const std::string& mp) const { return mp + (hf ? "mixer.decay_proj" : "attention.w_decay"); }
    std::string gdp_w_beta(const std::string& mp) const { return mp + (hf ? "mixer.beta_proj" : "attention.w_beta"); }
    std::string gdp_a_log(const std::string& mp) const { return mp + (hf ? "mixer.A_log" : "attention.decay.A_log"); }
    std::string gdp_dt_bias(const std::string& mp) const { return mp + (hf ? "mixer.dt_bias" : "attention.decay.dt_bias"); }
    std::string gdp_o_norm_w(const std::string& mp) const { return mp + (hf ? "mixer.o_norm.weight" : "attention.o_norm.weight"); }
    std::string gdp_fused_conv1d_w(const std::string& mp) const { return mp + "mixer.conv1d.weight"; }
    std::string gdp_q_conv1d_w(const std::string& mp) const { return mp + "attention.q_conv1d.weight"; }
    std::string gdp_k_conv1d_w(const std::string& mp) const { return mp + "attention.k_conv1d.weight"; }
    std::string gdp_v_conv1d_w(const std::string& mp) const { return mp + "attention.v_conv1d.weight"; }

    // DSA sparse attention mixer (shared by main DSA blocks and MTP layer)
    std::string dsa_wq(const std::string& mp) const { return mp + (hf ? "mixer.q_proj" : "attention.wq"); }
    std::string dsa_wk(const std::string& mp) const { return mp + (hf ? "mixer.k_proj" : "attention.wk"); }
    std::string dsa_wv(const std::string& mp) const { return mp + (hf ? "mixer.v_proj" : "attention.wv"); }
    std::string dsa_wo(const std::string& mp) const { return mp + (hf ? "mixer.o_proj" : "attention.wo"); }
    std::string idx_q_ln_w(const std::string& mp) const {
        return mp + (hf ? "mixer.indexer_q_input_norm.weight" : "attention.indexer.q_input_norm.weight");
    }
    std::string idx_q_ln_b(const std::string& mp) const {
        return mp + (hf ? "mixer.indexer_q_input_norm.bias" : "attention.indexer.q_input_norm.bias");
    }
    std::string idx_wq_b(const std::string& mp) const {
        return mp + (hf ? "mixer.indexer_wq_b" : "attention.indexer.wq_b");
    }
    std::string idx_wk(const std::string& mp) const {
        return mp + (hf ? "mixer.indexer_wk" : "attention.indexer.wk");
    }
    std::string idx_weights_proj(const std::string& mp) const {
        return mp + (hf ? "mixer.indexer_weights_proj" : "attention.indexer.weights_proj");
    }
    std::string idx_k_ln_w(const std::string& mp) const {
        return mp + (hf ? "mixer.indexer_k_norm.weight" : "attention.indexer.k_norm.weight");
    }
    std::string idx_k_ln_b(const std::string& mp) const {
        return mp + (hf ? "mixer.indexer_k_norm.bias" : "attention.indexer.k_norm.bias");
    }

    // Dense FFN
    std::string dense_w1(const std::string& fp) const { return fp + (hf ? "ffn.w1" : "ffn.ffn.w1"); }
    std::string dense_w2(const std::string& fp) const { return fp + (hf ? "ffn.w2" : "ffn.ffn.w2"); }

    // Shortcut Latent MoE (shared by main MoE blocks and MTP layer)
    std::string moe_root(const std::string& fp) const { return hf ? (fp + "ffn.") : fp; }
    std::string sc_read_logit(const std::string& mr) const { return mr + "shortcut_moe_reader.read_logit"; }
    std::string sc_pre_norm_w(const std::string& mr) const { return mr + "shortcut_moe_pre_norm.weight"; }
    std::string gate(const std::string& mr) const { return mr + "gate"; }
    std::string router_bias(const std::string& mr) const { return mr + "router_biases"; }
    std::string down_proj(const std::string& mr) const { return mr + "routed_expert_down_proj"; }
    std::string latent_norm_w(const std::string& mr) const { return mr + "routed_expert_norm.weight"; }
    std::string up_proj(const std::string& mr) const { return mr + "routed_expert_up_proj"; }
    std::string shared_w1(const std::string& mr) const { return mr + (hf ? "shared_w1" : "shared_experts.w1"); }
    std::string shared_w2(const std::string& mr) const { return mr + (hf ? "shared_w2" : "shared_experts.w2"); }
    std::string expert_prefix(const std::string& mr, int e) const { return mr + "experts." + std::to_string(e) + "."; }

    // MTP top-level tensors
    std::string mtp_linear() const { return hf ? "mtp.fc" : "mtp_linear"; }
    std::string mtp_norm_w() const { return hf ? "mtp.norm.weight" : "mtp_norm.weight"; }
    std::string mtp_norm_e_w() const { return hf ? "mtp.pre_fc_norm_embedding.weight" : "mtp_norm_e.weight"; }
    std::string mtp_norm_h_w() const { return hf ? "mtp.pre_fc_norm_hidden.weight" : "mtp_norm_h.weight"; }
    std::string mtp_attn_norm_w() const { return mtp_layer_prefix() + "attention_norm.weight"; }
    std::string mtp_ffn_norm_w() const { return mtp_layer_prefix() + "ffn_norm.weight"; }
};

// =========================================================================
// Fail-Closed EXL3 Helper Checks & Unpacking
// =========================================================================

inline void nemochonk_exl3_check_mul1(const std::string& base_name, const void* data, size_t nbytes) {
    if (data == nullptr || nbytes != 4) {
        throw std::runtime_error("NemoChonk EXL3: '" + base_name + ".mul1' must be one I32 scalar (4 bytes)");
    }
    uint32_t v = 0;
    std::memcpy(&v, data, 4);
    if (v != kExl3Mul1Const) {
        throw std::runtime_error("NemoChonk EXL3: '" + base_name + ".mul1' value " + std::to_string(v) +
                                 " != 0x83DCD12D (fail-closed)");
    }
}

inline void nemochonk_exl3_f16_to_bf16(const uint16_t* src, size_t count, uint16_t* dst) {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
    }
}

inline void nemochonk_exl3_f16_to_f32(const uint16_t* src, size_t count, float* dst) {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = exl3_f16_to_f32(src[i]);
    }
}

// Unpacks an EXL3 mul1 matrix into [out_N, out_K] BF16 (RTNE), handling optional 128-padded trellis dims.
// If b3 ever appears on a non-routed matrix, fails closed cleanly (exl3_unpack_matrix_bf16_crop requires b4..b16).
inline void nemochonk_exl3_unpack_linear_bf16(const uint16_t* trellis_u16,
                                              const uint16_t* suh_f16,
                                              const uint16_t* svh_f16,
                                              int full_K, int full_N,
                                              int out_K, int out_N,
                                              int bits2,
                                              uint16_t* out_bf16,
                                              int num_threads = 0) {
    if (!exl3_valid_bits2(bits2)) {
        throw std::runtime_error("NemoChonk EXL3: unsupported non-routed EXL3 bitrate bits2=" + std::to_string(bits2));
    }
    std::vector<float> suh(static_cast<size_t>(full_K));
    std::vector<float> svh(static_cast<size_t>(full_N));
    nemochonk_exl3_f16_to_f32(suh_f16, static_cast<size_t>(full_K), suh.data());
    nemochonk_exl3_f16_to_f32(svh_f16, static_cast<size_t>(full_N), svh.data());
    exl3_unpack_matrix_bf16_crop(trellis_u16, suh.data(), svh.data(),
                                 full_K, full_N, out_K, out_N, bits2, out_bf16, num_threads);
}

// Unpacks a 128-row-aligned slice [row_start, row_start + row_cnt) of an EXL3 mul1 matrix into
// [row_cnt, out_K] BF16 (RTNE), skipping out-of-range N-blocks (3x lower peak RAM & 2x faster on --tp 2).
// Bit-for-bit identical to slicing the output of nemochonk_exl3_unpack_linear_bf16.
inline void nemochonk_exl3_unpack_linear_bf16_row_slice(const uint16_t* trellis_u16,
                                                        const uint16_t* suh_f16,
                                                        const uint16_t* svh_f16,
                                                        int full_K, int full_N,
                                                        int out_K, int out_N,
                                                        int row_start, int row_cnt,
                                                        int bits2,
                                                        uint16_t* out_bf16,
                                                        int num_threads = 0) {
    if (!exl3_valid_bits2(bits2) ||
        full_K <= 0 || (full_K & 127) != 0 || full_N <= 0 || (full_N & 127) != 0 ||
        out_K <= 0 || out_K > full_K || out_N <= 0 || out_N > full_N ||
        row_start < 0 || (row_start & 127) != 0 || row_cnt <= 0 || row_start + row_cnt > out_N) {
        throw std::runtime_error("NemoChonk EXL3: invalid geometry/slice in unpack_linear_bf16_row_slice");
    }
    if (!trellis_u16 || !suh_f16 || !svh_f16 || !out_bf16) {
        throw std::runtime_error("NemoChonk EXL3: null pointer in unpack_linear_bf16_row_slice");
    }
    std::vector<float> suh(static_cast<size_t>(full_K));
    std::vector<float> svh(static_cast<size_t>(full_N));
    nemochonk_exl3_f16_to_f32(suh_f16, static_cast<size_t>(full_K), suh.data());
    nemochonk_exl3_f16_to_f32(svh_f16, static_cast<size_t>(full_N), svh.data());

    const auto& lut = exl3_mul1_lut();
    const auto win = exl3_make_bit_windows(bits2);
    const int n_kblk = (out_K + 127) / 128;
    const int nb_start = row_start / 128;
    const int nb_cnt = (row_cnt + 127) / 128;
    const int full_tn = full_N / 16;
    const int nw16 = 8 * bits2;
    const int nwords = 4 * bits2;

    auto run_nblks = [&](int rel0, int rel1) {
        alignas(64) float tile128[128 * 128];
        const float inv_s128 = 1.0f / std::sqrt(128.0f);
        for (int rnb = rel0; rnb < rel1; ++rnb) {
            const int nb = nb_start + rnb;
            const int n0 = nb * 128;
            const int dst_n0 = n0 - row_start;
            const int n_lim = std::min(128, row_start + row_cnt - n0);
            const float* sv_blk = svh.data() + n0;
            for (int kb = 0; kb < n_kblk; ++kb) {
                const int k0 = kb * 128;
                const int k_lim = std::min(128, out_K - k0);
                const float* su_blk = suh.data() + k0;
                for (int kt = 0; kt < 8; ++kt) {
                    const size_t tr_row = static_cast<size_t>(kb * 8 + kt) * static_cast<size_t>(full_tn) +
                                          static_cast<size_t>(nb * 8);
                    for (int nt = 0; nt < 8; ++nt) {
                        const uint16_t* tsrc = trellis_u16 + (tr_row + static_cast<size_t>(nt)) * static_cast<size_t>(nw16);
                        exl3_decode_tile16_fast(tsrc, nwords, win, lut,
                                                tile128 + static_cast<size_t>(kt * 16) * 128u + static_cast<size_t>(nt * 16),
                                                128u);
                    }
                }
                for (int len = 1; len < 128; len <<= 1) {
                    for (int i = 0; i < 128; i += 2 * len) {
                        for (int j = 0; j < len; ++j) {
                            float* r0 = tile128 + static_cast<size_t>(i + j) * 128u;
                            float* r1 = tile128 + static_cast<size_t>(i + j + len) * 128u;
                            for (int c = 0; c < 128; ++c) {
                                const float a = r0[c];
                                const float b = r1[c];
                                r0[c] = a + b;
                                r1[c] = a - b;
                            }
                        }
                    }
                }
                for (int k = 0; k < k_lim; ++k) {
                    float* row = tile128 + static_cast<size_t>(k) * 128u;
                    const float su = su_blk[k];
                    for (int c = 0; c < 128; ++c) row[c] = (row[c] * inv_s128) * su;
                    exl3_fwht_inplace(row, 128);
                    const size_t k_col = static_cast<size_t>(k0 + k);
                    for (int c = 0; c < n_lim; ++c) {
                        out_bf16[static_cast<size_t>(dst_n0 + c) * static_cast<size_t>(out_K) + k_col] =
                            exl3_f32_to_bf16_rtne(row[c] * sv_blk[c]);
                    }
                }
            }
        }
    };

    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    int nt = (num_threads > 0) ? num_threads : std::max(1, std::min(16, hw > 0 ? hw : 4));
    nt = std::max(1, std::min(nt, nb_cnt));
    if (nt <= 1 || static_cast<size_t>(out_K) * static_cast<size_t>(row_cnt) < (1ULL << 18)) {
        run_nblks(0, nb_cnt);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        const int r0 = (t * nb_cnt) / nt;
        const int r1 = ((t + 1) * nb_cnt) / nt;
        workers.emplace_back([=]() { run_nblks(r0, r1); });
    }
    run_nblks(0, nb_cnt / nt);
    for (auto& w : workers) w.join();
}

// =========================================================================
// 2-Matrix Shortcut-Latent MoE EXL3 Slab Layout (256B-aligned sub-pieces)
//   Slot layout: [w1_supertile | w1_suh | w1_svh | w2_supertile | w2_suh | w2_svh]
// =========================================================================

inline constexpr size_t kExl3NcSlotAlign = 256;

inline size_t exl3_nc_align_up(size_t n, size_t align = kExl3NcSlotAlign) noexcept {
    return (n + align - 1u) / align * align;
}

struct Exl3NcExpertLayout {
    int L = 0;          // expert_latent_dim (input of w1, output of w2)
    int I = 0;          // expert_hidden_dim (output of w1, input of w2)
    int w1_bits2 = 0;
    int w2_bits2 = 0;
    size_t w1_w_off = 0, w1_suh_off = 0, w1_svh_off = 0;
    size_t w2_w_off = 0, w2_suh_off = 0, w2_svh_off = 0;
    size_t w1_w_bytes = 0, w1_suh_bytes = 0, w1_svh_bytes = 0;
    size_t w2_w_bytes = 0, w2_suh_bytes = 0, w2_svh_bytes = 0;
    size_t slot_bytes = 0; // 256-byte aligned total stride per slot

    bool valid() const noexcept { return slot_bytes > 0 && L > 0 && I > 0; }
};

inline Exl3NcExpertLayout exl3_nc_make_expert_layout(int L, int I, int w1_bits2, int w2_bits2) {
    if (L <= 0 || (L & 127) != 0 || I <= 0 || (I & 127) != 0) {
        throw std::runtime_error("NemoChonk EXL3: routed expert layout requires L,I positive multiples of 128 (got L=" +
                                 std::to_string(L) + ", I=" + std::to_string(I) + ")");
    }
    if (!exl3_valid_bits2_with_b3(w1_bits2) || !exl3_valid_bits2_with_b3(w2_bits2)) {
        throw std::runtime_error("NemoChonk EXL3: unsupported routed expert bits2 (w1=" +
                                 std::to_string(w1_bits2) + ", w2=" + std::to_string(w2_bits2) + ")");
    }
    Exl3NcExpertLayout lay;
    lay.L = L;
    lay.I = I;
    lay.w1_bits2 = w1_bits2;
    lay.w2_bits2 = w2_bits2;

    lay.w1_w_bytes   = exl3_supertile_words(L, I, w1_bits2) * sizeof(uint32_t);
    lay.w1_suh_bytes = static_cast<size_t>(L) * sizeof(uint16_t);
    lay.w1_svh_bytes = static_cast<size_t>(I) * sizeof(uint16_t);
    lay.w2_w_bytes   = exl3_supertile_words(I, L, w2_bits2) * sizeof(uint32_t);
    lay.w2_suh_bytes = static_cast<size_t>(I) * sizeof(uint16_t);
    lay.w2_svh_bytes = static_cast<size_t>(L) * sizeof(uint16_t);

    size_t off = 0;
    lay.w1_w_off   = off; off = exl3_nc_align_up(off + lay.w1_w_bytes);
    lay.w1_suh_off = off; off = exl3_nc_align_up(off + lay.w1_suh_bytes);
    lay.w1_svh_off = off; off = exl3_nc_align_up(off + lay.w1_svh_bytes);
    lay.w2_w_off   = off; off = exl3_nc_align_up(off + lay.w2_w_bytes);
    lay.w2_suh_off = off; off = exl3_nc_align_up(off + lay.w2_suh_bytes);
    lay.w2_svh_off = off; off = exl3_nc_align_up(off + lay.w2_svh_bytes);
    lay.slot_bytes = off;
    return lay;
}

// Expected raw safetensors byte lengths for the 6 expert pieces:
//   [0] w1.trellis (U16/I16), [1] w1.suh (F16), [2] w1.svh (F16),
//   [3] w2.trellis (U16/I16), [4] w2.suh (F16), [5] w2.svh (F16).
inline void exl3_nc_expected_piece_bytes(const Exl3NcExpertLayout& lay, uint64_t out[6]) noexcept {
    out[0] = static_cast<uint64_t>(lay.L / 16) * static_cast<uint64_t>(lay.I / 16) *
             static_cast<uint64_t>(lay.w1_bits2 * 8) * sizeof(uint16_t);
    out[1] = static_cast<uint64_t>(lay.w1_suh_bytes);
    out[2] = static_cast<uint64_t>(lay.w1_svh_bytes);
    out[3] = static_cast<uint64_t>(lay.I / 16) * static_cast<uint64_t>(lay.L / 16) *
             static_cast<uint64_t>(lay.w2_bits2 * 8) * sizeof(uint16_t);
    out[4] = static_cast<uint64_t>(lay.w2_suh_bytes);
    out[5] = static_cast<uint64_t>(lay.w2_svh_bytes);
}

inline void exl3_nc_pack_expert_slot(const Exl3NcExpertLayout& lay,
                                     const uint16_t* w1_trellis, const uint16_t* w1_suh, const uint16_t* w1_svh,
                                     const uint16_t* w2_trellis, const uint16_t* w2_suh, const uint16_t* w2_svh,
                                     uint8_t* dst_slot, size_t dst_stride_bytes, int num_threads = 1) {
    if (!lay.valid() || dst_slot == nullptr || dst_stride_bytes < lay.slot_bytes) {
        throw std::runtime_error("NemoChonk EXL3: invalid expert slot destination buffer");
    }
    if (!w1_trellis || !w1_suh || !w1_svh || !w2_trellis || !w2_suh || !w2_svh) {
        throw std::runtime_error("NemoChonk EXL3: null pointer packing routed expert slot");
    }
    // Zero only alignment padding gaps (avoids extra full-slot memset bandwidth).
    auto zero_gap = [&](size_t end_data, size_t next_off) {
        if (next_off > end_data) std::memset(dst_slot + end_data, 0, next_off - end_data);
    };
    exl3_pack_supertile_into(w1_trellis, lay.L, lay.I, lay.w1_bits2,
                             reinterpret_cast<uint32_t*>(dst_slot + lay.w1_w_off), num_threads);
    zero_gap(lay.w1_w_off + lay.w1_w_bytes, lay.w1_suh_off);
    std::memcpy(dst_slot + lay.w1_suh_off, w1_suh, lay.w1_suh_bytes);
    zero_gap(lay.w1_suh_off + lay.w1_suh_bytes, lay.w1_svh_off);
    std::memcpy(dst_slot + lay.w1_svh_off, w1_svh, lay.w1_svh_bytes);
    zero_gap(lay.w1_svh_off + lay.w1_svh_bytes, lay.w2_w_off);

    exl3_pack_supertile_into(w2_trellis, lay.I, lay.L, lay.w2_bits2,
                             reinterpret_cast<uint32_t*>(dst_slot + lay.w2_w_off), num_threads);
    zero_gap(lay.w2_w_off + lay.w2_w_bytes, lay.w2_suh_off);
    std::memcpy(dst_slot + lay.w2_suh_off, w2_suh, lay.w2_suh_bytes);
    zero_gap(lay.w2_suh_off + lay.w2_suh_bytes, lay.w2_svh_off);
    std::memcpy(dst_slot + lay.w2_svh_off, w2_svh, lay.w2_svh_bytes);
    zero_gap(lay.w2_svh_off + lay.w2_svh_bytes, lay.slot_bytes);
}

// =========================================================================
// Fail-Closed HF EXL3 Schema Validator
// =========================================================================

inline NemoChonkSchemaReport nemochonk_exl3_validate_schema(const NemoChonkConfig& cfg,
                                                            const std::vector<NemoChonkTensorInfo>& tensors) {
    cfg.validate();
    if (!cfg.is_exl3()) {
        throw std::runtime_error("NemoChonk EXL3 schema: config format is not HfExl3");
    }
    std::unordered_map<std::string, const NemoChonkTensorInfo*> by_name;
    by_name.reserve(tensors.size() * 2);
    for (const auto& t : tensors) by_name[t.name] = &t;

    NemoChonkSchemaReport rep;
    const NcTensorNames nm(true);

    auto req_t = [&](const std::string& name, bool is_mtp) -> const NemoChonkTensorInfo& {
        auto it = by_name.find(name);
        if (it == by_name.end()) {
            throw std::runtime_error("NemoChonk EXL3 schema: missing required tensor '" + name + "'");
        }
        ++rep.required_tensors;
        if (is_mtp) rep.mtp_bytes += it->second->nbytes;
        else rep.text_bytes += it->second->nbytes;
        return *it->second;
    };

    auto check_plain_1d_or_nd = [&](const std::string& name, const std::vector<int64_t>& shape,
                                    bool allow_f16, bool allow_f32_only, bool is_mtp) {
        const auto& t = req_t(name, is_mtp);
        if (allow_f32_only) {
            if (t.dtype != "F32") {
                throw std::runtime_error("NemoChonk EXL3 schema: '" + name + "' dtype=" + t.dtype + " expected F32");
            }
        } else if (t.dtype != "BF16" && !(allow_f16 && t.dtype == "F16")) {
            throw std::runtime_error("NemoChonk EXL3 schema: '" + name + "' dtype=" + t.dtype +
                                     (allow_f16 ? " expected BF16/F16" : " expected BF16"));
        }
        if (t.shape != shape) {
            throw std::runtime_error("NemoChonk EXL3 schema: '" + name + "' shape mismatch");
        }
    };

    auto check_conv1d = [&](const std::string& name, int64_t channels, int64_t kernel) {
        const auto& t = req_t(name, false);
        if (t.dtype != "BF16" && t.dtype != "F16") {
            throw std::runtime_error("NemoChonk EXL3 schema: '" + name + "' dtype=" + t.dtype + " expected BF16/F16");
        }
        const bool ok2d = (t.shape.size() == 2 && t.shape[0] == channels && t.shape[1] == kernel);
        const bool ok3d = (t.shape.size() == 3 && t.shape[0] == channels && t.shape[1] == 1 && t.shape[2] == kernel);
        if (!ok2d && !ok3d) {
            throw std::runtime_error("NemoChonk EXL3 schema: '" + name + "' expected [" +
                                     std::to_string(channels) + ",(1,)" + std::to_string(kernel) + "]");
        }
    };

    // Checks a linear stored as either EXL3 mul1 ({trellis,suh,svh,mul1}) or plain BF16/F16 (.weight).
    // Returns bits2 when EXL3, or 0 when plain.
    auto check_linear = [&](const std::string& base, int64_t out_N, int64_t out_K,
                            bool is_mtp, bool is_expert, bool allow_plain) -> int {
        const std::string t_name = base + ".trellis";
        if (by_name.count(base + ".mcg") || by_name.count(base + ".3inst")) {
            throw std::runtime_error("NemoChonk EXL3 schema: unsupported codebook marker at '" + base +
                                     "' (only 'mul1' is supported)");
        }
        if (by_name.count(t_name)) {
            const auto& tr = req_t(t_name, is_mtp);
            if (tr.dtype != "I16" && tr.dtype != "U16") {
                throw std::runtime_error("NemoChonk EXL3 schema: '" + t_name + "' dtype=" + tr.dtype + " expected I16/U16");
            }
            if (tr.shape.size() != 3 || tr.shape[0] <= 0 || tr.shape[1] <= 0 || tr.shape[2] <= 0 ||
                (tr.shape[2] % 8) != 0) {
                throw std::runtime_error("NemoChonk EXL3 schema: malformed trellis shape at '" + t_name + "'");
            }
            const int64_t full_K = tr.shape[0] * 16;
            const int64_t full_N = tr.shape[1] * 16;
            const int bits2 = static_cast<int>(tr.shape[2] / 8);
            if (is_expert) {
                if (full_K != out_K || full_N != out_N || !exl3_valid_bits2_with_b3(bits2)) {
                    throw std::runtime_error("NemoChonk EXL3 schema: invalid routed expert trellis at '" + t_name +
                                             "' bits2=" + std::to_string(bits2));
                }
            } else {
                const int64_t pad_K = static_cast<int64_t>(exl3_nc_align_up(static_cast<size_t>(out_K), 128));
                const int64_t pad_N = static_cast<int64_t>(exl3_nc_align_up(static_cast<size_t>(out_N), 128));
                if (full_K != pad_K || full_N != pad_N || !exl3_valid_bits2(bits2)) {
                    throw std::runtime_error("NemoChonk EXL3 schema: invalid dense/head trellis at '" + t_name +
                                             "' bits2=" + std::to_string(bits2));
                }
            }
            const auto& suh = req_t(base + ".suh", is_mtp);
            const auto& svh = req_t(base + ".svh", is_mtp);
            const auto& mul1 = req_t(base + ".mul1", is_mtp);
            if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{full_K}) {
                throw std::runtime_error("NemoChonk EXL3 schema: malformed '" + base + ".suh'");
            }
            if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{full_N}) {
                throw std::runtime_error("NemoChonk EXL3 schema: malformed '" + base + ".svh'");
            }
            if (mul1.dtype != "I32" || !mul1.shape.empty() || mul1.nbytes != 4) {
                throw std::runtime_error("NemoChonk EXL3 schema: malformed '" + base + ".mul1' (expected I32 scalar)");
            }
            if (is_expert) {
                ++rep.exl3_expert_groups;
                rep.expert_bytes += tr.nbytes + suh.nbytes + svh.nbytes + mul1.nbytes;
            } else {
                ++rep.exl3_linear_groups;
            }
            return bits2;
        }
        if (!allow_plain) {
            throw std::runtime_error("NemoChonk EXL3 schema: routed expert '" + base + "' must be EXL3 mul1");
        }
        const auto& w = req_t(base + ".weight", is_mtp);
        if (w.dtype != "BF16" && w.dtype != "F16") {
            throw std::runtime_error("NemoChonk EXL3 schema: '" + base + ".weight' dtype=" + w.dtype + " expected BF16/F16");
        }
        if (w.shape != std::vector<int64_t>{out_N, out_K}) {
            throw std::runtime_error("NemoChonk EXL3 schema: '" + base + ".weight' shape mismatch");
        }
        ++rep.bf16_linear_tensors;
        return 0;
    };

    // Embeddings (EXL3 ring OR plain BF16/F16)
    const std::string emb_base = nm.tok_emb_base();
    if (by_name.count(emb_base + ".trellis")) {
        if ((cfg.dim % 256) != 0) {
            throw std::runtime_error("NemoChonk EXL3 schema: EXL3 embed_tokens requires dim % 256 == 0 (got " +
                                     std::to_string(cfg.dim) + ")");
        }
        const auto& et = req_t(emb_base + ".trellis", false);
        const auto& es = req_t(emb_base + ".signs", false);
        if (et.dtype != "I16" && et.dtype != "U16") {
            throw std::runtime_error("NemoChonk EXL3 schema: embed_tokens.trellis must be I16/U16");
        }
        if (et.shape.size() != 2 || et.shape[0] != cfg.vocab_size || et.shape[1] <= 0) {
            throw std::runtime_error("NemoChonk EXL3 schema: embed_tokens.trellis shape mismatch");
        }
        const int groups = cfg.dim / 256;
        const int row_words = static_cast<int>(et.shape[1]);
        if ((row_words % groups) != 0) {
            throw std::runtime_error("NemoChonk EXL3 schema: embed_tokens row_words not divisible by dim/256");
        }
        const int wpg = row_words / groups;
        if (wpg <= 1 || ((wpg - 1) * 16) % 256 != 0) {
            throw std::runtime_error("NemoChonk EXL3 schema: embed_tokens invalid words-per-group=" + std::to_string(wpg));
        }
        const int ring_k = ((wpg - 1) * 16) / 256;
        if (ring_k < 1 || ring_k > 8) {
            throw std::runtime_error("NemoChonk EXL3 schema: embed_tokens unsupported ring rate K=" + std::to_string(ring_k));
        }
        const bool signs_ok_1d = (es.shape.size() == 1 && es.shape[0] == cfg.dim);
        const bool signs_ok_2d = (es.shape.size() == 2 && es.shape[0] == groups && es.shape[1] == 256);
        const bool signs_dtype_ok = (es.dtype == "F16" || es.dtype == "BF16" || es.dtype == "F32");
        if (!signs_dtype_ok || (!signs_ok_1d && !signs_ok_2d)) {
            throw std::runtime_error("NemoChonk EXL3 schema: malformed embed_tokens.signs");
        }
        rep.embed_is_exl3 = true;
    } else {
        check_plain_1d_or_nd(emb_base + ".weight", {cfg.vocab_size, cfg.dim}, true, false, false);
    }

    (void)check_linear(nm.lm_head_base(), cfg.vocab_size, cfg.dim, false, false, true);
    check_plain_1d_or_nd(nm.final_norm_w(), {cfg.dim}, true, false, false);
    check_plain_1d_or_nd(nm.final_read_logit(), {cfg.num_residuals}, true, false, false);

    rep.moe_w1_bits2.assign(static_cast<size_t>(cfg.num_moe_layers), 0);
    rep.moe_w2_bits2.assign(static_cast<size_t>(cfg.num_moe_layers), 0);

    for (const auto& b : cfg.blocks) {
        const std::string mp = nm.mixer_prefix(b);
        check_plain_1d_or_nd(nm.attn_norm_w(mp), {cfg.dim}, true, false, false);
        check_plain_1d_or_nd(nm.attn_read_logit(mp), {cfg.num_residuals}, true, false, false);
        check_plain_1d_or_nd(nm.attn_write_logit(mp), {cfg.num_residuals}, true, false, false);
        check_plain_1d_or_nd(nm.attn_ret_logit(mp), {cfg.num_residuals}, true, false, false);
        if (b.is_gdp) {
            (void)check_linear(nm.gdp_wq(mp), cfg.gdp_q_dim(), cfg.dim, false, false, true);
            (void)check_linear(nm.gdp_wk(mp), cfg.gdp_k_dim(), cfg.dim, false, false, true);
            (void)check_linear(nm.gdp_wv(mp), cfg.gdp_v_dim(), cfg.dim, false, false, true);
            (void)check_linear(nm.gdp_wo_gate(mp), cfg.gdp_out_dim(), cfg.dim, false, false, true);
            (void)check_linear(nm.gdp_wo(mp), cfg.dim, cfg.gdp_out_dim(), false, false, true);
            (void)check_linear(nm.gdp_w_decay(mp), cfg.gdp_n_v_heads, cfg.dim, false, false, true);
            (void)check_linear(nm.gdp_w_beta(mp), cfg.gdp_n_v_heads * cfg.gdp_num_householder, cfg.dim, false, false, true);
            check_conv1d(nm.gdp_fused_conv1d_w(mp), cfg.gdp_conv_channels(), cfg.gdp_conv_kernel);
            check_plain_1d_or_nd(nm.gdp_a_log(mp), {cfg.gdp_n_v_heads}, true, false, false);
            check_plain_1d_or_nd(nm.gdp_dt_bias(mp), {cfg.gdp_n_v_heads}, true, false, false);
            check_plain_1d_or_nd(nm.gdp_o_norm_w(mp), {cfg.gdp_out_dim()}, true, false, false);
        } else {
            (void)check_linear(nm.dsa_wq(mp), cfg.n_heads * cfg.head_dim, cfg.dim, false, false, true);
            (void)check_linear(nm.dsa_wk(mp), cfg.head_dim, cfg.dim, false, false, true);
            (void)check_linear(nm.dsa_wv(mp), cfg.head_dim, cfg.dim, false, false, true);
            (void)check_linear(nm.dsa_wo(mp), cfg.dim, cfg.n_heads * cfg.head_dim, false, false, true);
            if (b.has_indexer) {
                check_plain_1d_or_nd(nm.idx_q_ln_w(mp), {cfg.dim}, true, false, false);
                check_plain_1d_or_nd(nm.idx_q_ln_b(mp), {cfg.dim}, true, false, false);
                (void)check_linear(nm.idx_wq_b(mp), cfg.dsa_n_heads * cfg.dsa_head_dim, cfg.dim, false, false, true);
                (void)check_linear(nm.idx_wk(mp), cfg.dsa_head_dim, cfg.dim, false, false, true);
                check_plain_1d_or_nd(nm.idx_k_ln_w(mp), {cfg.dsa_head_dim}, true, false, false);
                check_plain_1d_or_nd(nm.idx_k_ln_b(mp), {cfg.dsa_head_dim}, true, false, false);
                (void)check_linear(nm.idx_weights_proj(mp), cfg.dsa_n_heads, cfg.dim, false, false, true);
            }
        }
        if (b.ffn != NemoChonkFfnKind::None) {
            const std::string fp = nm.ffn_prefix(b);
            check_plain_1d_or_nd(nm.ffn_norm_w(fp), {cfg.dim}, true, false, false);
            check_plain_1d_or_nd(nm.ffn_read_logit(fp), {cfg.num_residuals}, true, false, false);
            check_plain_1d_or_nd(nm.ffn_write_logit(fp), {cfg.num_residuals}, true, false, false);
            check_plain_1d_or_nd(nm.ffn_ret_logit(fp), {cfg.num_residuals}, true, false, false);
            if (b.ffn == NemoChonkFfnKind::Dense) {
                (void)check_linear(nm.dense_w1(fp), cfg.hidden_dim, cfg.dim, false, false, true);
                (void)check_linear(nm.dense_w2(fp), cfg.dim, cfg.hidden_dim, false, false, true);
            } else {
                const std::string mr = nm.moe_root(fp);
                check_plain_1d_or_nd(nm.sc_read_logit(mr), {cfg.num_residuals}, true, false, false);
                check_plain_1d_or_nd(nm.sc_pre_norm_w(mr), {cfg.dim}, true, false, false);
                (void)check_linear(nm.gate(mr), cfg.num_experts, cfg.dim, false, false, true);
                if (cfg.use_load_balancing_bias) {
                    check_plain_1d_or_nd(nm.router_bias(mr), {cfg.num_experts}, false, true, false);
                }
                (void)check_linear(nm.down_proj(mr), cfg.expert_latent_dim, cfg.dim, false, false, true);
                check_plain_1d_or_nd(nm.latent_norm_w(mr), {cfg.expert_latent_dim}, true, false, false);
                (void)check_linear(nm.up_proj(mr), cfg.dim, cfg.expert_latent_dim, false, false, true);
                (void)check_linear(nm.shared_w1(mr), cfg.expert_hidden_dim, cfg.dim, false, false, true);
                (void)check_linear(nm.shared_w2(mr), cfg.dim, cfg.expert_hidden_dim, false, false, true);
                int b1_ref = 0, b2_ref = 0;
                for (int e = 0; e < cfg.num_experts; ++e) {
                    const std::string ep = nm.expert_prefix(mr, e);
                    const int b1 = check_linear(ep + "w1", cfg.expert_hidden_dim, cfg.expert_latent_dim, false, true, false);
                    const int b2 = check_linear(ep + "w2", cfg.expert_latent_dim, cfg.expert_hidden_dim, false, true, false);
                    if (e == 0) {
                        b1_ref = b1;
                        b2_ref = b2;
                    } else if (b1 != b1_ref || b2 != b2_ref) {
                        throw std::runtime_error("NemoChonk EXL3 schema: mixed expert bitrates inside block " +
                                                 std::to_string(b.block_idx) + " (expert 0=" +
                                                 std::to_string(b1_ref) + "/" + std::to_string(b2_ref) +
                                                 ", expert " + std::to_string(e) + "=" +
                                                 std::to_string(b1) + "/" + std::to_string(b2) + ")");
                    }
                }
                rep.moe_w1_bits2[static_cast<size_t>(b.moe_idx)] = b1_ref;
                rep.moe_w2_bits2[static_cast<size_t>(b.moe_idx)] = b2_ref;
                if (rep.expert_w1_bits2 == 0) {
                    rep.expert_w1_bits2 = b1_ref;
                    rep.expert_w2_bits2 = b2_ref;
                }
                const auto lay = exl3_nc_make_expert_layout(cfg.expert_latent_dim, cfg.expert_hidden_dim, b1_ref, b2_ref);
                rep.max_expert_slot_bytes = std::max<uint64_t>(rep.max_expert_slot_bytes, lay.slot_bytes);
            }
        }
    }

    const std::string mtp_fc = nm.mtp_linear();
    if (cfg.has_mtp && (by_name.count(mtp_fc + ".trellis") || by_name.count(mtp_fc + ".weight"))) {
        rep.has_mtp = true;
        (void)check_linear(mtp_fc, cfg.dim, cfg.dim * 2, true, false, true);
        check_plain_1d_or_nd(nm.mtp_norm_w(), {cfg.dim}, true, false, true);
        check_plain_1d_or_nd(nm.mtp_norm_e_w(), {cfg.dim}, true, false, true);
        check_plain_1d_or_nd(nm.mtp_norm_h_w(), {cfg.dim}, true, false, true);
        const std::string mp = nm.mtp_layer_prefix();
        check_plain_1d_or_nd(nm.mtp_attn_norm_w(), {cfg.dim}, true, false, true);
        check_plain_1d_or_nd(nm.mtp_ffn_norm_w(), {cfg.dim}, true, false, true);
        (void)check_linear(nm.dsa_wq(mp), cfg.n_heads * cfg.head_dim, cfg.dim, true, false, true);
        (void)check_linear(nm.dsa_wk(mp), cfg.head_dim, cfg.dim, true, false, true);
        (void)check_linear(nm.dsa_wv(mp), cfg.head_dim, cfg.dim, true, false, true);
        (void)check_linear(nm.dsa_wo(mp), cfg.dim, cfg.n_heads * cfg.head_dim, true, false, true);
        check_plain_1d_or_nd(nm.idx_q_ln_w(mp), {cfg.dim}, true, false, true);
        check_plain_1d_or_nd(nm.idx_q_ln_b(mp), {cfg.dim}, true, false, true);
        (void)check_linear(nm.idx_wq_b(mp), cfg.mtp_dsa_n_heads * cfg.mtp_dsa_head_dim, cfg.dim, true, false, true);
        (void)check_linear(nm.idx_wk(mp), cfg.mtp_dsa_head_dim, cfg.dim, true, false, true);
        check_plain_1d_or_nd(nm.idx_k_ln_w(mp), {cfg.mtp_dsa_head_dim}, true, false, true);
        check_plain_1d_or_nd(nm.idx_k_ln_b(mp), {cfg.mtp_dsa_head_dim}, true, false, true);
        (void)check_linear(nm.idx_weights_proj(mp), cfg.mtp_dsa_n_heads, cfg.dim, true, false, true);
        const std::string mr = nm.moe_root(mp);
        if (cfg.mtp_shortcut_moe) check_plain_1d_or_nd(nm.sc_pre_norm_w(mr), {cfg.dim}, true, false, true);
        (void)check_linear(nm.gate(mr), cfg.num_experts, cfg.dim, true, false, true);
        if (cfg.use_load_balancing_bias) {
            check_plain_1d_or_nd(nm.router_bias(mr), {cfg.num_experts}, false, true, true);
        }
        (void)check_linear(nm.down_proj(mr), cfg.expert_latent_dim, cfg.dim, true, false, true);
        check_plain_1d_or_nd(nm.latent_norm_w(mr), {cfg.expert_latent_dim}, true, false, true);
        (void)check_linear(nm.up_proj(mr), cfg.dim, cfg.expert_latent_dim, true, false, true);
        (void)check_linear(nm.shared_w1(mr), cfg.expert_hidden_dim, cfg.dim, true, false, true);
        (void)check_linear(nm.shared_w2(mr), cfg.dim, cfg.expert_hidden_dim, true, false, true);
        int b1_ref = 0, b2_ref = 0;
        for (int e = 0; e < cfg.num_experts; ++e) {
            const std::string ep = nm.expert_prefix(mr, e);
            const int b1 = check_linear(ep + "w1", cfg.expert_hidden_dim, cfg.expert_latent_dim, true, true, false);
            const int b2 = check_linear(ep + "w2", cfg.expert_latent_dim, cfg.expert_hidden_dim, true, true, false);
            if (e == 0) {
                b1_ref = b1;
                b2_ref = b2;
            } else if (b1 != b1_ref || b2 != b2_ref) {
                throw std::runtime_error("NemoChonk EXL3 schema: mixed expert bitrates inside MTP layer");
            }
        }
        rep.mtp_w1_bits2 = b1_ref;
        rep.mtp_w2_bits2 = b2_ref;
        const auto lay = exl3_nc_make_expert_layout(cfg.expert_latent_dim, cfg.expert_hidden_dim, b1_ref, b2_ref);
        rep.max_expert_slot_bytes = std::max<uint64_t>(rep.max_expert_slot_bytes, lay.slot_bytes);
    }
    return rep;
}

// =========================================================================
// Host-Built Slab Grouping & Un-Permutation Planner (sorted -> mk order)
// =========================================================================

struct Exl3NcMoeWaveGroupPlan {
    int n_pairs = 0;

    // Split into Dec (<= 16 rows/group), I8 (1..128 rows/tile), and optional Strip (>= min_strip_rows/expert).
    std::vector<int32_t> dec_tok;
    std::vector<int32_t> dec_slot;
    std::vector<int32_t> dec_grp;     // [3 * n_dec_grp]: (slot, row0, rows in 1..16)
    int n_dec_pairs = 0;
    int n_dec_grp = 0;

    std::vector<int32_t> q_tok;       // INT8 (I8 + Strip) pair token indices [0..n_q_pairs)
    std::vector<int32_t> q_slot;      // INT8 pair slab slots [0..n_q_pairs)
    std::vector<int32_t> i8_tiles;    // [3 * n_i8_tiles]: (slot, row0, rows in 1..128)
    int n_q_pairs = 0;
    int n_i8_tiles = 0;

    std::vector<int32_t> strip_items; // [n_strip_items]: slab slot per distinct Strip expert
    std::vector<int32_t> strip_rt;    // [4 * n_strip_rt]: (item, slot, row0, rows in 1..strip_wg_tile_m)
    int n_strip_items = 0;
    int n_strip_rt = 0;

    // Row positions of dec/q pairs inside wave output [0..n_pairs) (in sorted order):
    //   dec outputs occupy [0, n_dec_pairs), q outputs occupy [n_dec_pairs, n_pairs).
    std::vector<int32_t> sorted_mk;   // [n_pairs] original mk for each row of wave output

    // Reusable planner scratch (zero per-wave heap allocations on decode/prefill hot path).
    struct SliceItem { int sl; int base; int count; };
    std::vector<SliceItem> scratch_slices;
    std::vector<size_t> scratch_dec_idx;
    std::vector<size_t> scratch_i8_idx;
    std::vector<size_t> scratch_strip_idx;

    void clear() noexcept {
        n_pairs = n_dec_pairs = n_dec_grp = n_q_pairs = n_i8_tiles = n_strip_items = n_strip_rt = 0;
        dec_tok.clear();
        dec_slot.clear();
        dec_grp.clear();
        q_tok.clear();
        q_slot.clear();
        i8_tiles.clear();
        strip_items.clear();
        strip_rt.clear();
        sorted_mk.clear();
    }
};

// Splits one wave of active (expert_id, vram_slot) pairs into chunks holding at most `max_pairs` pairs
// (and at most `max_strip_items` Strip experts per chunk), fills `inv_pmk[mk] = sorted_base + row` across
// all chunks so a single nc_moe_gather_bf16 restores mk order, and invokes `on_chunk(plan, chunk_sorted_base, is_last)`.
// Returns total pairs produced across all chunks.
template <typename ChunkFn>
inline int exl3_nc_plan_moe_wave_chunks(const std::vector<std::pair<int, int>>& exp_slots,
                                        const std::vector<int32_t>& exp_counts,
                                        const std::vector<int32_t>& exp_offs,
                                        const std::vector<int32_t>& exp_mk,
                                        const std::vector<int32_t>& exp_tok,
                                        int sorted_base, int32_t* inv_pmk,
                                        int max_pairs,
                                        bool allow_i8, bool allow_strip,
                                        int min_strip_rows, int max_strip_items,
                                        int strip_wg_tile_m,
                                        Exl3NcMoeWaveGroupPlan& plan,
                                        ChunkFn&& on_chunk) {
    if (exp_slots.empty() || max_pairs <= 0) return 0;
    auto& slices = plan.scratch_slices;
    slices.clear();
    for (const auto& es : exp_slots) {
        const int c = exp_counts[static_cast<size_t>(es.first)];
        const int base = exp_offs[static_cast<size_t>(es.first)];
        for (int off = 0; off < c; off += max_pairs) {
            slices.push_back({es.second, base + off, std::min(max_pairs, c - off)});
        }
    }
    int produced = 0;
    size_t s0 = 0;
    auto& dec_idx = plan.scratch_dec_idx;
    auto& i8_idx = plan.scratch_i8_idx;
    auto& strip_idx = plan.scratch_strip_idx;
    while (s0 < slices.size()) {
        size_t s1 = s0;
        int acc = 0;
        while (s1 < slices.size()) {
            if (s1 > s0 && acc + slices[s1].count > max_pairs) break;
            acc += slices[s1].count;
            ++s1;
        }
        plan.clear();
        plan.n_pairs = acc;
        plan.sorted_mk.reserve(static_cast<size_t>(acc));
        dec_idx.clear();
        i8_idx.clear();
        strip_idx.clear();
        for (size_t si = s0; si < s1; ++si) {
            const int c = slices[si].count;
            if (allow_i8 && c > 16) {
                if (allow_strip && c >= min_strip_rows && static_cast<int>(strip_idx.size()) < max_strip_items) {
                    strip_idx.push_back(si);
                } else {
                    i8_idx.push_back(si);
                }
            } else {
                dec_idx.push_back(si);
            }
        }
        for (size_t si : dec_idx) {
            const auto& sc = slices[si];
            const int row0 = plan.n_dec_pairs;
            for (int i = 0; i < sc.count; ++i) {
                const int mk = exp_mk[static_cast<size_t>(sc.base + i)];
                const int tok = exp_tok[static_cast<size_t>(sc.base + i)];
                if (inv_pmk) inv_pmk[mk] = sorted_base + produced + static_cast<int>(plan.sorted_mk.size());
                plan.dec_tok.push_back(tok);
                plan.dec_slot.push_back(sc.sl);
                plan.sorted_mk.push_back(mk);
            }
            plan.n_dec_pairs += sc.count;
            for (int off = 0; off < sc.count; off += 16) {
                plan.dec_grp.push_back(sc.sl);
                plan.dec_grp.push_back(row0 + off);
                plan.dec_grp.push_back(std::min(16, sc.count - off));
                ++plan.n_dec_grp;
            }
        }
        for (size_t si : i8_idx) {
            const auto& sc = slices[si];
            const int qrow0 = plan.n_q_pairs;
            for (int i = 0; i < sc.count; ++i) {
                const int mk = exp_mk[static_cast<size_t>(sc.base + i)];
                const int tok = exp_tok[static_cast<size_t>(sc.base + i)];
                if (inv_pmk) inv_pmk[mk] = sorted_base + produced + static_cast<int>(plan.sorted_mk.size());
                plan.q_tok.push_back(tok);
                plan.q_slot.push_back(sc.sl);
                plan.sorted_mk.push_back(mk);
            }
            plan.n_q_pairs += sc.count;
            for (int off = 0; off < sc.count; off += 128) {
                plan.i8_tiles.push_back(sc.sl);
                plan.i8_tiles.push_back(qrow0 + off);
                plan.i8_tiles.push_back(std::min(128, sc.count - off));
                ++plan.n_i8_tiles;
            }
        }
        for (size_t si : strip_idx) {
            const auto& sc = slices[si];
            const int qrow0 = plan.n_q_pairs;
            const int item = plan.n_strip_items++;
            plan.strip_items.push_back(sc.sl);
            for (int i = 0; i < sc.count; ++i) {
                const int mk = exp_mk[static_cast<size_t>(sc.base + i)];
                const int tok = exp_tok[static_cast<size_t>(sc.base + i)];
                if (inv_pmk) inv_pmk[mk] = sorted_base + produced + static_cast<int>(plan.sorted_mk.size());
                plan.q_tok.push_back(tok);
                plan.q_slot.push_back(sc.sl);
                plan.sorted_mk.push_back(mk);
            }
            plan.n_q_pairs += sc.count;
            for (int off = 0; off < sc.count; off += strip_wg_tile_m) {
                plan.strip_rt.push_back(item);
                plan.strip_rt.push_back(sc.sl);
                plan.strip_rt.push_back(qrow0 + off);
                plan.strip_rt.push_back(std::min(strip_wg_tile_m, sc.count - off));
                ++plan.n_strip_rt;
            }
        }
        on_chunk(plan, sorted_base + produced, s1 >= slices.size());
        produced += acc;
        s0 = s1;
    }
    return produced;
}

// Convenience single-wave planner for small batches / unit tests (wraps exl3_nc_plan_moe_wave_chunks).
inline Exl3NcMoeWaveGroupPlan exl3_nc_plan_moe_wave(const int32_t* host_ids, int M, int TK, int E,
                                                    const int32_t* smap, int sorted_base,
                                                    int32_t* inv_pmk,
                                                    bool allow_i8,
                                                    bool allow_strip,
                                                    int min_strip_rows = 256,
                                                    int max_strip_items = 4,
                                                    int strip_wg_tile_m = 256) {
    Exl3NcMoeWaveGroupPlan p;
    const int total_mk = M * TK;
    if (total_mk <= 0 || E <= 0 || !host_ids || !smap) return p;

    std::vector<int32_t> counts(static_cast<size_t>(E), 0);
    std::vector<int> touched;
    touched.reserve(static_cast<size_t>(std::min(E, total_mk)));
    for (int mk = 0; mk < total_mk; ++mk) {
        const int32_t e = host_ids[mk];
        if (e >= 0 && e < E && smap[e] >= 0) {
            if (counts[static_cast<size_t>(e)] == 0) touched.push_back(e);
            ++counts[static_cast<size_t>(e)];
        }
    }
    if (touched.empty()) return p;

    std::vector<int32_t> offs(static_cast<size_t>(E), 0);
    std::vector<std::pair<int, int>> exp_slots;
    exp_slots.reserve(touched.size());
    int run = 0;
    for (int e : touched) {
        offs[static_cast<size_t>(e)] = run;
        run += counts[static_cast<size_t>(e)];
        exp_slots.push_back({e, smap[e]});
    }
    std::vector<int32_t> cur = offs;
    std::vector<int32_t> exp_mk(static_cast<size_t>(run));
    std::vector<int32_t> exp_tok(static_cast<size_t>(run));
    for (int mk = 0; mk < total_mk; ++mk) {
        const int32_t e = host_ids[mk];
        if (e >= 0 && e < E && smap[e] >= 0) {
            const int pos = cur[static_cast<size_t>(e)]++;
            exp_mk[static_cast<size_t>(pos)] = mk;
            exp_tok[static_cast<size_t>(pos)] = mk / TK;
        }
    }
    (void)exl3_nc_plan_moe_wave_chunks(exp_slots, counts, offs, exp_mk, exp_tok,
                                       sorted_base, inv_pmk, run, allow_i8, allow_strip,
                                       min_strip_rows, max_strip_items, strip_wg_tile_m,
                                       p, [](const Exl3NcMoeWaveGroupPlan&, int, bool) {});
    return p;
}

// Returns true when inv_pmk[mk] == mk for every mk in [0, total_mk), allowing nc_moe_gather_bf16 to be skipped.
inline bool exl3_nc_inv_pmk_is_identity(const int32_t* inv_pmk, int total_mk) noexcept {
    if (!inv_pmk || total_mk <= 0) return true;
    for (int mk = 0; mk < total_mk; ++mk) {
        if (inv_pmk[mk] != mk) return false;
    }
    return true;
}

// =========================================================================
// Native EXL3 lm_head Helpers (Direct FP32 b8/b10/b12/b16 & 2-pass SK=1 FP32)
// =========================================================================

enum class Exl3NcLmHeadMode {
    Unsupported = 0,
    Direct = 1,       // exl3_mul1_lmhead_dec_b{8,10,12,16} -> direct FP32 output (0 partial scratch)
    SplitK1Pass = 2,  // exl3_mul1_dense_dec_sk_b{4..7,14} (SK=1) + reduce_f32 -> exact FP32 output
};

inline constexpr Exl3NcLmHeadMode nemochonk_exl3_lm_head_mode(int bits2, int full_K, int full_N,
                                                              int col_start, int col_cnt) noexcept {
    if (full_K <= 0 || (full_K & 127) != 0 || full_N <= 0 || (full_N & 127) != 0) {
        return Exl3NcLmHeadMode::Unsupported;
    }
    if (col_start < 0 || col_cnt <= 0 || (col_start & 127) != 0 || (col_cnt & 127) != 0 ||
        col_start > full_N - col_cnt) {
        return Exl3NcLmHeadMode::Unsupported;
    }
    if (exl3_lmhead_bits2_index(bits2) >= 0) {
        return Exl3NcLmHeadMode::Direct;
    }
    if (exl3_valid_bits2(bits2)) {
        return Exl3NcLmHeadMode::SplitK1Pass;
    }
    return Exl3NcLmHeadMode::Unsupported;
}

} // namespace xe2
