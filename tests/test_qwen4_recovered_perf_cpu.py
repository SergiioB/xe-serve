#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static gate for the recovered 53df837c DG2 Qwen4 prefill/decode opt-in chain.

Checks the strict opt-in env switches, fail-closed DG2 guards, kernel source/ABI
attributes, acm_g10 build counts, docs rows, strict prefix+suffix gating and the
qwen4_model.hpp budget. No GPU/ocloc required.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP = (ROOT / "src/qwen4_model.cpp").read_text()
HPP = (ROOT / "src/qwen4_model.hpp").read_text()
BUILD = (ROOT / "kernels/build_all.sh").read_text()
DOC = (ROOT / "docs/CLI-REFERENCE.md").read_text()
OPS = (ROOT / "kernels/qwen4_ops.cl").read_text() + (ROOT / "kernels/dg2_sg8_ops.h").read_text()
QGD = (ROOT / "kernels/dg2_qsa_gdn_sg8.h").read_text()
HC = (ROOT / "kernels/dg2_hc_sg8.h").read_text()
LMH = (ROOT / "kernels/dg2_lmh_sg8.h").read_text()
MOE = (ROOT / "kernels/qwen4_moe_kernels.cl").read_text()
SLAB = (ROOT / "src/qwen4_slab_live_suffix.hpp").read_text()

fails = []


def check(cond, msg):
    print(("[PASS] " if cond else "[FAIL] ") + msg)
    if not cond:
        fails.append(msg)


# 1. Every recovered flag is strict env_switch and documented.
flags = [
    "XE_MOE_APACK_PARTIAL", "XE_MOE_APACK_FUSED", "XE_DENSE_M64_PREFETCH",
    "XE_QSA_PREFILL_BAL", "XE_QSA_PREFILL_CTX", "XE_QSA_IDX_FULL",
    "XE_QSA_TOPK_FUSED_PRE", "XE_GDN_WY_SLIM", "XE_GDN_WY_PREP_FIXED",
    "XE_GDN_WY_RECUR_FIX", "XE_HC_COMB_PRE_FIX", "XE_HC_UP_PRE_FIXED",
    "XE_HC_UP_PRE_M32", "XE_HC_DOWN_PRE_N64", "XE_HC_DOWN_PRE_M64",
    "XE_MOE_GU_R64", "XE_MOE_DN_ASH", "XE_MOE_X3_BLK", "XE_MOE_X3_UNPACK",
    "XE_LMH_M1_DC_PF", "XE_HC_COMB_M1", "XE_SILU_MUL_PAR",
    "XE_QKV_SLAB_PACKED", "XE_QKV_SLAB_TRIG", "XE_QKV_SLAB_TRIG4",
    "XE_QKV_SLAB_FIX", "XE_QKV_SLAB_TRIGTAB", "XE_QSA_QK_POOL_TRIGTAB",
    "XE_QSA_SLAB_ATTN_FAST", "XE_QSA_SLAB_ATTN_GEOM", "XE_QSA_SLAB_ATTN_GEOM2",
    "XE_QSA_IDX_SCORE_HIST", "XE_QSA_TOPK_SELECT_256", "XE_QSA_TOPK_HIST_FAST",
    "XE_QSA_TOPK_COLLECT_V2", "XE_ROUTER_ROWS4_EXACT", "XE_GDN_M1_STATE_PF",
    "XE_GDN_M1_CORE_PF2", "XE_GDN_M1_UNPACK", "XE_X4_M1_FIX",
    "XE_HC_M1_PREFETCH", "XE_HC_M1_FIX", "XE_HC_DOWN_XSLM",
    "XE_HC_UP_NOROT", "XE_HC_TAIL_FUSE",
]
for flag in flags:
    check(f'env_switch("{flag}", false)' in CPP, f"{flag} parsed with strict env_switch default false")
    check(f"`{flag}`" in DOC, f"{flag} documented in CLI reference")

# 2. DG2 / missing-kernel fail-closed guards.
for flag in flags:
    check(f"Fail-closed: {flag}=1 requires DG2/acm_g10" in CPP,
          f"{flag} has fail-closed DG2 guard")
check("Fail-closed: XE_HC_COMB_M1=1 requires W8A16 g32 HC at H=2048/hc_lowrank=256" in CPP,
      "HC_COMB_M1 geometry guard")
check('mod_i8_tiers128_, "qwen4_hc_down_w8g32_pre_m64n64_fix"' in CPP,
      "HC_DOWN_PRE_M64 loads the 0-spill 128-GRF decode128 module")
for frag in (
    "XE_QKV_SLAB_TRIG=1 requires XE_QKV_SLAB_PACKED=1",
    "XE_QKV_SLAB_TRIG4=1 requires XE_QKV_SLAB_PACKED=1",
    "XE_QKV_SLAB_FIX=1 requires XE_QKV_SLAB_PACKED=1",
    "XE_QKV_SLAB_FIX=1 requires DG2/acm_g10",
    "XE_QKV_SLAB_TRIG4=1 requires DG2/acm_g10",
    "XE_QKV_SLAB_TRIG=1 requires DG2/acm_g10",
    "XE_QKV_SLAB_TRIGTAB=1 requires DG2/acm_g10",
    "XE_QSA_QK_POOL_TRIGTAB=1 requires DG2/acm_g10",
    "XE_QSA_QK_POOL_TRIGTAB=1 requires rotary_dim=64",
    "XE_QSA_SLAB_ATTN_GEOM2 requires exact Qwen4 M=1 Hq=16 Hkv=2 gqa=8 sp_splits=32 slab decode",
    "XE_QSA_SLAB_ATTN_GEOM requires exact Qwen4 M=1 Hq=16 Hkv=2 gqa=8 sp_splits=32 slab decode",
    "XE_QKV_SLAB_TRIGTAB requires exact Qwen4 M=1 Hq=16 Hkv=2 slab decode",
    "XE_HC_M1_PREFETCH=1 requires W8A16 g32 HC at H=2048/hc_lowrank=256",
    "XE_HC_M1_FIX=1 requires W8A16 g32 HC at H=2048/hc_lowrank=256",
    "XE_HC_DOWN_XSLM=1 requires W8A16 g32 HC at H=2048/hc_lowrank=256",
    "XE_HC_UP_NOROT=1 requires W8A16 g32 HC at H=2048/hc_lowrank=256",
    "XE_GDN_M1_STATE_PF=1 requires XE_GDN_SSTATE=fp32",
    "XE_GDN_M1_CORE_PF2=1 requires XE_GDN_SSTATE=fp32",
):
    check(frag in CPP, f"fail-closed guard: {frag}")

# 3. Kernel definitions and subgroup annotations.
kernels = {
    "qwen4_dense_x4_i8_sg8_m64n128_v2_pf": OPS,
    "qwen4_hc_comb_norm_inj_bf16_pre_fix": OPS,
    "qwen4_silu_mul_bf16_par": OPS,
    "qwen4_hc_comb_norm_inj_m1_bf16": OPS,
    "qwen4_qsa_topk512_select_fused": OPS,
    "qwen4_qsa_xmx_prefill_v2_i8_qh_bal": QGD,
    "qwen4_qsa_xmx_prefill_v2_i8_qh_bal_ctx": QGD,
    "qwen4_qsa_indexer_score_xmx_bf16_nb4_full": QGD,
    "qwen4_gdn_wy_prep_c64_slim": QGD,
    "qwen4_gdn_wy_prep_c64_slim_fix": QGD,
    "qwen4_gdn_wy_recur_c64_fix": QGD,
    "qwen4_hc_up_w8g32_pre_v3_m16_fix": HC,
    "qwen4_hc_up_w8g32_pre_v3_m32_fix": HC,
    "qwen4_hc_down_w8g32_pre_m32n64_v2": HC,
    "qwen4_hc_down_w8g32_pre_m64n64_fix": HC,
    "qwen4_i8_lm_head_row_w8a16_dc_pf": LMH,
    "qwen4_moe_pack_a8_tiles_pk_fused": MOE,
    "qwen4_moe_w3a8_gu_silu_had128_actq8_i512_pk_r64": MOE,
    "qwen4_moe_w3a8_dpas_tile128_bf16_r32_pk_ash": MOE,
    "qwen4_moe_x3_gu_silu_prerot_fast_blk": MOE,
    "qwen4_moe_x3_down_red_prerot_fast_blk": MOE,
    "qwen4_moe_x3_gu_silu_prerot_fast_blk_fu": MOE,
    "qwen4_moe_x3_down_red_prerot_fast_blk_fu": MOE,
    "qwen4_gdn_decode_core_m1_pf": OPS,
    "qwen4_gdn_decode_core_m1_pf2": OPS,
    "qwen4_router_gemv_topk8_m1_rows4": OPS,
    "qwen4_qsa_sparse_attn_stage1_i8_slab_fast": OPS,
    "qwen4_qsa_sparse_attn_stage1_i8_slab_geom": OPS,
    "qwen4_qsa_sparse_attn_stage1_i8_slab_geom2": OPS,
    "qwen4_qkv_gate_norm_rope_store_i8_v2_slab_fix": OPS,
    "qwen4_qkv_gate_norm_rope_store_i8_v2_slab_tab": OPS,
    "qwen4_qkv_gate_norm_rope_store_i8_v2_slab_trig": OPS,
    "qwen4_qkv_gate_norm_rope_store_i8_v2_slab_trig4": OPS,
    "qwen4_qsa_rope_cos_sin_table_m1": OPS,
    "qwen4_qsa_indexer_qk_pool_tab_bf16": OPS,
    "qwen4_qsa_topk512_hist_fast": OPS,
    "qwen4_qsa_topk512_collect_v2": OPS,
    "qwen4_hc_down_w8g32_dec_sk4_m1_pf": HC,
    "qwen4_hc_up_w8g32_dec_fast_sk4_m1_pf": HC,
    "qwen4_hc_down_w8g32_dec_sk4_m1_fix": HC,
    "qwen4_hc_up_w8g32_dec_fast_sk4_m1_fix": HC,
    "qwen4_hc_down_w8g32_dec_sk4_m1_xslm": HC,
    "qwen4_hc_up_w8g32_dec_fast_sk4_m1_nr": HC,
    "qwen4_qsa_indexer_score_exact_hist_bf16": QGD,
}
for name, src in kernels.items():
    marker = f"kernel void {name}("
    check(marker in src, f"kernel {name} present")
    if marker in src:
        idx = src.index(marker)
        pre = src[max(0, idx - 120):idx + len(marker)]
        check(("intel_reqd_sub_group_size" in pre) or ("reqd_work_group_size" in pre) or ("HC_DG2_SG8" in pre) or ("T6O_SG8" in pre) or ("T6_LMH_SG8" in pre),
              f"kernel {name} has SG/group annotation")

# 4. Build counts and prefix filter.
for stem, count in (
    ("qwen4_ops", 220), ("qwen4_ops_decode128", 220),
    ("qwen4_moe_kernels", 104), ("qwen4_moe_kernels_decode128", 92),
    ("qwen4_i8_tiers", 70), ("qwen4_i8_tiers_decode128", 57),
):
    check(f'("{stem}", "acm_g10"): {count},' in BUILD, f"acm_g10 count {stem}={count}")
check('("qwen4_dg2_sg8", "qwen4_dg2_sg8.cl",\n'
      '     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",\n'
      '     22, True, None)' in BUILD, "acm_g10 count qwen4_dg2_sg8=22")
for frag in ("qwen4_qsa_rope_cos_sin_table_m1",
             "qwen4_hc_down_w8g32_dec_sk4_m1_fix",
             "qwen4_hc_down_w8g32_dec_sk4_m1_xslm"):
    check(f'"{frag}"' in BUILD, f"decode128 spill-coverage tuple includes {frag}")
check('"qwen4_silu_mul_bf16_par"' in BUILD, "decode128 spill-coverage tuple includes silu_par")

# 5. Strict prefix+suffix parity policy gates only newer upstream non-row-invariant
# prefill fusions (Wave 10B GDN/QSA/HC + EXL3 shared-MLP row ActQ); recovered 53df
# bit-exact prefill opt-ins stay enabled in strict mode.
check("q4_slab_prefix_suffix_exact_required" in SLAB and "slab_strict_prefill_exact_" in CPP,
      "strict prefix+suffix policy wired into Qwen4Engine")
for frag in (
    "!slab_strict_prefill_exact_ && !use_conv_wy_fuse",
    "!slab_strict_prefill_exact_ && !no_gdn_norm_pipe",
    "!slab_strict_prefill_exact_ && !no_wy_recur_v2",
    "!slab_strict_prefill_exact_ && g32_hc",
    "!slab_strict_prefill_exact_ && !no_qsa_2d",
    "!slab_strict_prefill_exact_ && !no_qsa_sparse_2d",
    "const bool fuse_out_exl3_actq = (!slab_strict_prefill_exact_",
    "if (!exact_m1 && !slab_strict_prefill_exact_ && M > kMaxSingleVerifyM && !has_sh_down_lora",
    "} else if (!exact_m1 && !slab_strict_prefill_exact_ && M > kMaxSingleVerifyM && !has_sh_down_lora",
):
    check(frag in CPP, f"strict upstream prefill gate: {frag}")
for frag in (
    "if (dense_m64_v2 && !exact_m1 && mr >= 64 &&",
    "const bool recur_fix_geom = (k_gdn_wy_recur_fix_ != nullptr &&",
    "ze_kernel_handle_t k_wy_prep = (k_gdn_wy_prep_slim_ != nullptr)",
    "const bool wy_prep_fix_geom = (fresh_prefill &&",
    "if (!hist_done && fresh_prefill_active_ && k_idx_topk512_fused_ != nullptr &&",
    "const bool qsa_prefill_ctx = qsa_qhoist &&",
    "const bool qsa_prefill_bal = qsa_qhoist &&",
    "const bool idx_full = !idx_kpack && idx_dg2 &&",
    "explicit FreshPrefillScope(bool& f)",
    "const bool apack_partial_ok = !resident_moe &&",
    "if (!moe_apack_fused_ ||",
    "const ze_kernel_handle_t gu_pk_k =",
    "(k_moe_w3a8_gu_silu_i512_pk_r64_ != nullptr)",
):
    check(frag in CPP, f"recovered 53df opt-in enabled in strict mode: {frag}")
for frag in (
    "!slab_strict_prefill_exact_ && mr >= 64",
    "!slab_strict_prefill_exact_ && k_gdn_wy_recur_fix_",
    "!slab_strict_prefill_exact_ && k_gdn_wy_prep_slim_",
    "fresh_prefill && !slab_strict_prefill_exact_",
    "fresh_prefill_active_ && !slab_strict_prefill_exact_ && k_idx_topk512_fused_",
    "qsa_qhoist && !slab_strict_prefill_exact_",
    "idx_dg2 && !slab_strict_prefill_exact_",
    "fresh_prefill_active_, !slab_strict_prefill_exact_",
    "!slab_strict_prefill_exact_ && !resident_moe",
    "if (slab_strict_prefill_exact_ || !moe_apack_fused_",
    "apack_opt_ok",
):
    check(frag not in CPP, f"overbroad strict gate removed: {frag}")

# 6. Recovered decode/slab kernel source invariants and generated macro kernels.
for frag in (
    "if ((pos & 3) == 3)",
    "Q4_SF_PREFETCH_TOKEN",
    "Q4_SF_LOAD_STAGE",
    "qsa_hist_level0_fast",
    "qsa_find_desc_global",
    "local uint sg_tmp[2][16]",
):
    check(frag in OPS, f"recovered kernel invariant present: {frag}")
check("atomic_add(ghist + (long)m * 2048 + (key >> 20), 1u)" in QGD,
      "recovered fused score+hist atomic invariant present")
for frag in (
    "q4o_unpack_k16_bf16_plus16_fu",
    "DEFINE_T6O_X4_M1C2_FU(qwen4_x4_bf16_dpas_m1c2_sk16_n1_fu, 16, 1)",
    "DEFINE_T6O_X4_M1C2_FU(qwen4_x4_bf16_dpas_m1c2_sk4_n2_fu,   4, 4)",
    "DEFINE_T6O_X4_M1_FU_FIX(qwen4_x4_bf16_dpas_m1_sk4_n2_fu_shdn, 4, 4, 2048, 512)",
    "DEFINE_T6O_X4_M1_FU_FIX(qwen4_x4_bf16_dpas_m1_sk4_n2_fu_qkvg, 4, 4, 9216, 2048)",
):
    check(frag in OPS, f"recovered X4 macro/helper present: {frag}")
check("local uint  X_slm[1024]" in HC and "local ushort A_slm[320]" in HC,
      "recovered HC xslm/nr SLM layouts present")
check("#pragma unroll\n    for (int pass = 0; pass < 4; ++pass)" in HC and
      "#pragma unroll 1\n    for (int pass = 0; pass < 4; ++pass)" not in HC,
      "HC_DOWN_PRE_M64 four-pass reduction is fully unrolled (0-spill 128-GRF)")
check("Fail-closed: XE_HC_TAIL_FUSE=1 requires DG2/acm_g10" in CPP,
      "tail fuse fail-closed DG2 guard")

# 7. Header budget.
lines = len(HPP.splitlines())
check(lines <= 2673, f"qwen4_model.hpp budget {lines} <= 2673")

print(f"qwen4_recovered_perf_cpu: {'PASS' if not fails else 'FAIL'} ({len(fails)} failures)")
sys.exit(1 if fails else 0)
