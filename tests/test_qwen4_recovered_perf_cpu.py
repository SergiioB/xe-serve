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
check('mod_i8_tiers_, "qwen4_hc_down_w8g32_pre_m64n64_fix"' in CPP,
      "HC_DOWN_PRE_M64 loads the 0-spill 256-GRF module")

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
}
for name, src in kernels.items():
    marker = f"kernel void {name}("
    check(marker in src, f"kernel {name} present")
    if marker in src:
        idx = src.index(marker)
        pre = src[max(0, idx - 120):idx + len(marker)]
        check(("intel_reqd_sub_group_size" in pre) or ("HC_DG2_SG8" in pre) or ("T6O_SG8" in pre) or ("T6_LMH_SG8" in pre),
              f"kernel {name} has SG annotation")

# 4. Build counts and prefix filter.
for stem, count in (
    ("qwen4_ops", 202), ("qwen4_ops_decode128", 202),
    ("qwen4_moe_kernels", 104), ("qwen4_moe_kernels_decode128", 92),
    ("qwen4_i8_tiers", 64), ("qwen4_i8_tiers_decode128", 51),
):
    check(f'("{stem}", "acm_g10"): {count},' in BUILD, f"acm_g10 count {stem}={count}")
check('("qwen4_dg2_sg8", "qwen4_dg2_sg8.cl",\n'
      '     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",\n'
      '     21, True, None)' in BUILD, "acm_g10 count qwen4_dg2_sg8=21")
check('"qwen4_silu_mul_bf16_par"' in BUILD, "decode128 spill-coverage tuple includes silu_par")

# 5. Strict prefix+suffix parity policy gates Wave10B and the recovered fresh-prefill opt-ins.
check("q4_slab_prefix_suffix_exact_required" in SLAB and "slab_strict_prefill_exact_" in CPP,
      "strict prefix+suffix policy wired into Qwen4Engine")
for frag in (
    "!slab_strict_prefill_exact_ && !use_conv_wy_fuse",
    "!slab_strict_prefill_exact_ && !no_gdn_norm_pipe",
    "!slab_strict_prefill_exact_ && !no_wy_recur_v2",
    "!slab_strict_prefill_exact_ && g32_hc",
    "!slab_strict_prefill_exact_ && !no_qsa_2d",
    "!slab_strict_prefill_exact_ && !no_qsa_sparse_2d",
    "fresh_prefill_active_, !slab_strict_prefill_exact_",
    "if (fresh_prefill_active_ && !slab_strict_prefill_exact_ && k_idx_topk512_fused_ != nullptr",
):
    check(frag in CPP, f"strict prefill gate: {frag}")

# 6. Header budget.
lines = len(HPP.splitlines())
check(lines <= 2673, f"qwen4_model.hpp budget {lines} <= 2673")

print(f"qwen4_recovered_perf_cpu: {'PASS' if not fails else 'FAIL'} ({len(fails)} failures)")
sys.exit(1 if fails else 0)
