// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cstdint>
#include <string_view>

namespace xe2 {

// XE_ALLOW_KERNEL_SPILLS is intentionally exact: only the string "1" disables the fail-closed gate.
inline bool kernel_spill_override_enabled(const char* env_value) {
    return env_value != nullptr && env_value[0] == '1' && env_value[1] == '\0';
}

enum class KernelSpillCreateAction {
    None,
    FailAtCreate,
    FailAtFirstDispatch,
};

struct KernelSpillBaselineEntry {
    std::string_view module_stem;
    std::string_view kernel_name;
    uint32_t max_spill_bytes;
};

// Tier-2 known-spill baseline for acm_g10 Qwen4 serving, derived from the exact
// per-kernel spill_size values in the current acm_g10 kernel pack .ze_info.
// Only module/kernel pairs actually loaded or probed by Qwen4Engine / Qwen4 vision on
// acm_g10 are listed. Any other module, kernel, architecture, or spill larger than
// the recorded maximum stays on the fail-closed zero-spill gate.
inline constexpr KernelSpillBaselineEntry kAcmG10Qwen4SpillBaseline[] = {
    {"hf_int4_kernels", "hf_dpas_m128_n16", 5312},
    {"hf_int4_kernels", "hf_dpas_m128_n16_wg8", 5312},
    {"hf_int4_kernels", "hf_dpas_m64_n16_wg16", 1248},
    {"hf_int4_kernels_decode128", "hf_decode_fused_m2", 4480},
    {"hf_int4_kernels_decode128", "hf_decode_fused_m3", 7328},
    {"hf_int4_kernels_decode128", "hf_decode_fused_m4", 12096},
    {"hf_int4_kernels_decode128", "hf_decode_fused_m5", 7616},
    {"hf_int4_kernels_decode128", "hf_decode_fused_m6", 4320},
    {"hf_int4_kernels_decode128", "hf_decode_fused_m7", 5152},
    {"hf_int4_kernels_decode128", "hf_decode_fused_m8", 6112},
    {"hf_int4_kernels_decode128", "hf_dpas_m16_sk4", 4288},
    {"hf_int4_kernels_decode128", "hf_dpas_m8_sk4", 576},
    {"qwen4_i8_tiers", "qwen4_hc_down_w8a16_pre", 5856},
    {"qwen4_i8_tiers", "qwen4_hc_down_w8g32_pre_m16_n160_sk2", 2912},
    {"qwen4_i8_tiers", "qwen4_hc_down_w8g32_pre_m32_n160_sk2", 4352},
    {"qwen4_i8_tiers", "qwen4_hc_down_w8g32_pre_m32_n256", 4320},
    {"qwen4_i8_tiers", "qwen4_hc_down_w8g32_pre_m32_n320", 4448},
    {"qwen4_i8_tiers", "qwen4_hc_down_w8g32_pre_m64_n64", 7008},
    {"qwen4_i8_tiers", "qwen4_hc_up_w8a16_pre", 9376},
    {"qwen4_i8_tiers", "qwen4_hc_up_w8g32_pre_m64", 7520},
    {"qwen4_i8_tiers", "qwen4_i8_g128_prefill", 10144},
    {"qwen4_i8_tiers", "qwen4_i8_moe_prefill", 8480},
    {"qwen4_i8_tiers", "qwen4_i8_moe_prefill_tile128", 5792},
    {"qwen4_i8_tiers", "qwen4_i8_row_prefill", 10176},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_down_w8a16_dec_sk4", 864},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_down_w8a16_dec_sk4_m16", 1920},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_down_w8a16_dec_sk8", 1536},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_down_w8a16_pre_s16", 2624},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_down_w8g32_dec_sk8", 2464},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_down_w8g32_pre_n64", 8512},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_up_w8a16_dec_f_sk8_m1", 2464},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_up_w8a16_dec_fast", 1248},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_up_w8a16_dec_fast_sk4_m16", 1024},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_up_w8a16_dec_fast_sk4_m8", 352},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_up_w8a16_pre_v2", 6336},
    {"qwen4_i8_tiers_decode128", "qwen4_hc_up_w8g32_dec_fast_sk8_m8", 4512},
    {"qwen4_i8_tiers_decode128", "qwen4_i8_g128_decode", 1600},
    {"qwen4_i8_tiers_decode128", "qwen4_i8_moe_decode", 2944},
    {"qwen4_i8_tiers_decode128", "qwen4_i8_row_decode", 1248},
    {"qwen4_i8_tiers_decode128", "qwen4_i8_row_decode_nosplit", 960},
    {"qwen4_i8_tiers_decode128", "qwen4_i8_row_decode_pf", 4864},
    {"qwen4_i8_tiers_decode128", "qwen4_i8_silu_had128_row_decode", 1984},
    {"qwen4_kv_int4", "qwen4_qsa_sparse_verify_xmx_s1_i4", 6144},
    {"qwen4_kv_int4", "qwen4_qsa_xmx_prefill_v2_i4", 5408},
    {"qwen4_kv_int4_decode128", "qwen4_attn_gqa_i4_d256", 3264},
    {"qwen4_kv_manifold", "qwen4_qsa_sparse_verify_xmx_s1_ki8_vmf4", 6272},
    {"qwen4_kv_manifold", "qwen4_qsa_sparse_verify_xmx_s1_m2", 6496},
    {"qwen4_kv_manifold", "qwen4_qsa_sparse_verify_xmx_s1_m3", 6080},
    {"qwen4_kv_manifold", "qwen4_qsa_sparse_verify_xmx_s1_m4", 6144},
    {"qwen4_kv_manifold", "qwen4_qsa_sparse_verify_xmx_s1_m4_s4d2", 6688},
    {"qwen4_kv_manifold", "qwen4_qsa_sparse_verify_xmx_s1_m5", 6208},
    {"qwen4_kv_manifold", "qwen4_qsa_sparse_verify_xmx_s1_ms4d2", 6464},
    {"qwen4_kv_manifold", "qwen4_qsa_xmx_prefill_v2_ki8_vmf4", 5696},
    {"qwen4_kv_manifold", "qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g4_m16", 5696},
    {"qwen4_kv_manifold", "qwen4_qsa_xmx_prefill_v2_m2", 5568},
    {"qwen4_kv_manifold", "qwen4_qsa_xmx_prefill_v2_m3", 5600},
    {"qwen4_kv_manifold", "qwen4_qsa_xmx_prefill_v2_m4", 5536},
    {"qwen4_kv_manifold", "qwen4_qsa_xmx_prefill_v2_m4_s4d2", 5696},
    {"qwen4_kv_manifold", "qwen4_qsa_xmx_prefill_v2_m5", 5728},
    {"qwen4_kv_manifold", "qwen4_qsa_xmx_prefill_v2_ms4d2", 5600},
    {"qwen4_kv_manifold_decode128", "qwen4_attn_gqa_m2_d256", 1344},
    {"qwen4_kv_manifold_decode128", "qwen4_attn_gqa_m4_s4d2_d256", 1824},
    {"qwen4_kv_manifold_decode128", "qwen4_attn_gqa_m5_d256", 1856},
    {"qwen4_kv_manifold_decode128", "qwen4_attn_gqa_ms4d2_d256", 2016},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_attn_gqa_m2_d256_s1", 1696},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_attn_gqa_m3_d256_s1", 1120},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_attn_gqa_m4_d256_s1", 1152},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_attn_gqa_m4_s4d2_d256_s1", 2368},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_attn_gqa_m5_d256_s1", 2496},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_attn_gqa_ms4d2_d256_s1", 2976},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qkv_gate_rope_store_m2", 576},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qkv_gate_rope_store_m3", 576},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qkv_gate_rope_store_m4", 576},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qkv_gate_rope_store_m4_s4d2", 736},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qkv_gate_rope_store_m5", 704},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qkv_gate_rope_store_ms4d2", 672},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qsa_sparse_s1_m2", 2176},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qsa_sparse_s1_m3", 1632},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qsa_sparse_s1_m4", 1504},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qsa_sparse_s1_m4_s4d2", 2848},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qsa_sparse_s1_m5", 3040},
    {"qwen4_kv_manifold_decode128", "qwen4_ms_qsa_sparse_s1_ms4d2", 2944},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_mrope_store_m2", 640},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_mrope_store_m3", 512},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_mrope_store_m4", 512},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_mrope_store_m4_s4d2", 704},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_mrope_store_m5", 640},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_mrope_store_ms4d2", 832},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_rope_store_m2", 448},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_rope_store_m3", 448},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_rope_store_m4", 448},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_rope_store_m4_s4d2", 576},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_rope_store_m5", 544},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_norm_rope_store_ms4d2", 640},
    {"qwen4_kv_manifold_decode128", "qwen4_qkv_gate_rope_ki8_vmf4", 512},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_attn_stage1_m2", 1664},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_attn_stage1_m3", 608},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_attn_stage1_m4", 480},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_attn_stage1_m4_s4d2", 2304},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_attn_stage1_m5", 2176},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_attn_stage1_ms4d2", 2208},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_s1_ki8_vmf4", 544},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_s1_ki8_vmf4_g12", 320},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_s1_ki8_vmf4_g12_h2", 2560},
    {"qwen4_kv_manifold_decode128", "qwen4_qsa_sparse_s1_ki8_vmf4_g12_lut256", 352},
    {"qwen4_loop", "qwen4_loop_lr_up_xmx", 960},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_dpas_tile64_bf16", 1472},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_gu_silu_had128_actq8", 21632},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_gu_silu_had128_actq8_i128", 21888},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_gu_silu_had128_actq8_i256", 21632},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_gu_silu_had128_actq8_i384", 21600},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_gu_silu_had128_actq8_v3", 22720},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i128", 22528},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i256", 22720},
    {"qwen4_moe_kernels", "qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i384", 22688},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_reduce_add_shared_inv_w_bf16", 4480},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_down_bf16_xmx_grp", 6784},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_down_bf16_xmx_grp_m16", 11264},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_down_bf16_xmx_grp_routed", 7200},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_down_bf16_xmx_grp_routed_m16", 9056},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_down_red_prerot_grp", 384},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_gu_silu_bf16_xmx_grp", 1024},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_gu_silu_bf16_xmx_grp_m16", 3744},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_gu_silu_bf16_xmx_grp_routed", 832},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_gu_silu_bf16_xmx_grp_routed_m16", 3456},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_gu_silu_had128_bf16_xmx_grp", 1952},
    {"qwen4_moe_kernels_decode128", "qwen4_moe_x4_gu_silu_had128_bf16_xmx_grp_routed", 2080},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_m2", 1280},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_m3", 768},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_m4", 1920},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_m5", 3328},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_m6", 3904},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_m7", 4416},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_m8", 4544},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s16_m6", 2560},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s16_m7", 2560},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s16_m8", 4160},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s8_m2", 1280},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s8_m3", 992},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s8_m4", 1952},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s8_m5", 3360},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s8_m6", 3936},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s8_m7", 4448},
    {"qwen4_moe_kernels_decode128", "qwen4_x4_dec_prerot_s8_m8", 4576},
    {"qwen4_multislot", "qwen4_ms_attn_gqa_bf16_d256_s1", 12096},
    {"qwen4_multislot", "qwen4_ms_gdn_commit_spans", 2240},
    {"qwen4_multislot", "qwen4_ms_gdn_commit_spans_bf16s", 1600},
    {"qwen4_multislot", "qwen4_ms_gdn_decode_core_m1", 1024},
    {"qwen4_multislot", "qwen4_ms_gdn_decode_core_m1_bf16s", 704},
    {"qwen4_multislot", "qwen4_ms_gdn_verify_spans", 2208},
    {"qwen4_multislot", "qwen4_ms_gdn_verify_spans_bf16s", 2112},
    {"qwen4_multislot", "qwen4_ms_qsa_sparse_s1_i8", 704},
    {"qwen4_ops", "qwen4_bf16_gemm_xmx_fast", 1056},
    {"qwen4_ops", "qwen4_bf16_gemm_xmx_v2", 18208},
    {"qwen4_ops", "qwen4_gdn_conv_wy_prep_c64", 4768},
    {"qwen4_ops", "qwen4_gdn_wy_prep_c64_kbf16", 6720},
    {"qwen4_ops", "qwen4_gdn_wy_recur_c64_bf16s_v2", 16384},
    {"qwen4_ops", "qwen4_gdn_wy_recur_c64_bf16s_v2_4v", 16928},
    {"qwen4_ops", "qwen4_gdn_wy_recur_c64_v2", 11392},
    {"qwen4_ops", "qwen4_gdn_wy_recur_c64_v2_4v", 11520},
    {"qwen4_ops", "qwen4_hc_comb_norm_down_w8g32_a8_pre_m16_n256", 4352},
    {"qwen4_ops", "qwen4_hc_down_i8_vnni_pre", 4640},
    {"qwen4_ops", "qwen4_hc_down_w8g32_a8_pre_m16_n256", 448},
    {"qwen4_ops", "qwen4_hc_up_i8_vnni_pre", 2368},
    {"qwen4_ops", "qwen4_hc_up_w8g32_a8_i8hn_pre_m64", 8832},
    {"qwen4_ops", "qwen4_i8_gemm_s8s8_32x32", 1888},
    {"qwen4_ops", "qwen4_i8_gemm_xmx_fast", 3296},
    {"qwen4_ops", "qwen4_qsa_indexer_score_xmx_bf16", 4000},
    {"qwen4_ops", "qwen4_qsa_sparse_verify_xmx_s1", 6368},
    {"qwen4_ops", "qwen4_qsa_xmx_prefill_dense_2d_bf16", 8544},
    {"qwen4_ops", "qwen4_qsa_xmx_prefill_sparse_2d_bf16", 8128},
    {"qwen4_ops", "qwen4_qsa_xmx_prefill_v2", 5664},
    {"qwen4_ops", "qwen4_qsa_xmx_prefill_v2_g12", 5952},
    {"qwen4_ops", "qwen4_qsa_xmx_prefill_v2_i8_g12", 5632},
    {"qwen4_ops", "qwen4_qsa_xq_i8_attn", 3936},
    {"qwen4_ops_decode128", "qwen4_attn_gate_mul_had128_actq8", 1312},
    {"qwen4_ops_decode128", "qwen4_attn_gqa_i8_d256", 3488},
    {"qwen4_ops_decode128", "qwen4_gdn_conv_silu_prefill_bf16", 1824},
    {"qwen4_ops_decode128", "qwen4_gdn_conv_silu_prefill_qkab", 1408},
    {"qwen4_ops_decode128", "qwen4_gdn_core_m8", 1952},
    {"qwen4_ops_decode128", "qwen4_gdn_core_m8_bf16s", 3008},
    {"qwen4_ops_decode128", "qwen4_gdn_decode_core_m1_bf16s", 1824},
    {"qwen4_ops_decode128", "qwen4_gdn_norm_sig_fwht128_actq", 320},
    {"qwen4_ops_decode128", "qwen4_gdn_step_m8_bf16s", 1152},
    {"qwen4_ops_decode128", "qwen4_gdn_step_m8_f32", 2464},
    {"qwen4_ops_decode128", "qwen4_gdn_step_pipelined_bf16s", 1376},
    {"qwen4_ops_decode128", "qwen4_gdn_step_pipelined_f32", 1440},
    {"qwen4_ops_decode128", "qwen4_hc_comb_norm_actq8_pre_bf16", 1792},
    {"qwen4_ops_decode128", "qwen4_hc_comb_norm_i8only_pre_bf16", 1216},
    {"qwen4_ops_decode128", "qwen4_hc_down_i8_vnni_dec_sk", 2080},
    {"qwen4_ops_decode128", "qwen4_hc_up_i8_vnni_dec_f", 5792},
    {"qwen4_ops_decode128", "qwen4_moe_reduce_add_shared_inv_w_rs_i8_bf16", 11680},
    {"qwen4_ops_decode128", "qwen4_qsa_sparse_attn_stage1_i8_fast", 1312},
    {"qwen4_ops_decode128", "qwen4_qsa_sparse_attn_stage1_i8_fast_g12", 1344},
    {"qwen4_ops_decode128", "qwen4_qsa_topk512_select", 384},
    {"qwen4_ops_decode128", "qwen4_router_topk_e512_k10_sg16", 4032},
    {"qwen4_tree", "attn_gqa_bf16_d256_tree_pf", 960},
    {"qwen4_tree", "qwen4_gdn_step_tree_m8_f32", 1376},
    {"qwen4_vision", "vis_gemm_bf16_bias", 3648},
    {"qwen4_vision", "vis_gemm_bf16_bias_2d", 15168},
    {"xe2_ops", "attn_gqa_bf16_d256_pf", 3936},
    {"xe2_ops", "attn_gqa_xmx_d256", 4992},
    {"xe2_ops", "lm_head_bf16_xmx_f32", 5696},
    {"xe2_ops", "qwen4_ms_attn_gqa_xmx_d256_s1", 4832},
};

// Returns the maximum known baseline spill bytes for acm_g10 + module stem + kernel,
// or 0 when the pair is not allowlisted or the architecture is not acm_g10.
inline uint32_t kernel_spill_known_baseline_limit(std::string_view arch_tag,
                                                  std::string_view module_stem,
                                                  std::string_view kernel_name) {
    if (arch_tag != "acm_g10") return 0;
    if (module_stem == "qwen4_dg2_sg8") return 0;  // strict 0-spill always on DG2
    for (const auto& e : kAcmG10Qwen4SpillBaseline) {
        if (e.module_stem == module_stem && e.kernel_name == kernel_name) return e.max_spill_bytes;
    }
    return 0;
}

inline bool kernel_spill_matches_known_baseline(std::string_view arch_tag,
                                                std::string_view module_stem,
                                                std::string_view kernel_name,
                                                uint32_t spill_mem_size) {
    if (spill_mem_size == 0) return false;
    const uint32_t limit = kernel_spill_known_baseline_limit(arch_tag, module_stem, kernel_name);
    return limit != 0 && spill_mem_size <= limit;
}

// Required kernels are part of the selected execution path and fail when created. Optional kernels
// are probed for feature/variant availability, so creation is allowed but the first actual dispatch
// fails closed. This avoids false positives for a probed kernel that is never selected. A known
// acm_g10 Qwen4 baseline kernel (within its exact maximum) is allowed in both cases.
inline KernelSpillCreateAction kernel_spill_create_action(uint32_t spill_mem_size,
                                                          bool optional_kernel,
                                                          bool override_enabled,
                                                          bool known_baseline_allowed = false) {
    if (spill_mem_size == 0 || override_enabled || known_baseline_allowed) return KernelSpillCreateAction::None;
    return optional_kernel ? KernelSpillCreateAction::FailAtFirstDispatch
                           : KernelSpillCreateAction::FailAtCreate;
}

inline bool kernel_spill_blocks_dispatch(uint32_t spill_mem_size, bool override_enabled,
                                         bool known_baseline_allowed = false) {
    return spill_mem_size != 0 && !override_enabled && !known_baseline_allowed;
}

}  // namespace xe2
