# Q38-W5-B — 2× Arc Pro B70 180B Prefill Turbo

## Status & Readiness Table

| Configuration | Prompt Length | Baseline (`OLD` rollback, `n=3` median) | New Default (`n=3` median) | Speedup | Parity (`4K` greedy, 32 tok) |
|---|---:|---:|---:|---:|---|
| `--tp 2 --tp-collective-dtype int8` | `4,804` tok (`4K`) | `3,522.0 tok/s` (`1,364.00 ms`) | **`4,640.5 tok/s` (`1,035.23 ms`)** | **`+31.8%` (`1.32×`)** | `first_tok=271`, `ndiff=0/32` vs `NO_OV`/`NO_N320` |
| `--tp 2 --tp-collective-dtype int8` | `18,203` tok (`16K`) | `4,022.7 tok/s` (`4,525.07 ms`) | **`5,770.7 tok/s` (`3,154.36 ms`)** | **`+43.5%` (`1.43×`)** | `first_tok=271` (6/6 runs) |
| `--tp 2 --tp-collective-dtype int8` | `33,899` tok (`32K`) | `4,195.4 tok/s` (`8,080.06 ms`) | **`5,965.1 tok/s` (`5,682.87 ms`)** | **`+42.2%` (`1.42×`)** | `first_tok=271` (6/6 runs) |
| `--pp 2 --prefill-chunk 2048` | `4,804` tok (`4K`) | `3,321.6 tok/s` (`1,446.27 ms`) | **`4,358.8 tok/s` (`1,102.13 ms`)** | **`+31.2%` (`1.31×`)** | `first_tok=271`, `ndiff=0/32` vs `TP2`/`NO_GOV`/`NO_N320` |
| `--pp 2 --prefill-chunk 2048` | `18,203` tok (`16K`) | `3,712.0 tok/s` (`4,903.77 ms`) | **`6,177.6 tok/s` (`2,946.63 ms`)** | **`+66.4%` (`1.66×`)** | `first_tok=271` (6/6 runs) |
| `--pp 2 --prefill-chunk 4096` | `33,899` tok (`32K`) | `3,996.1 tok/s` (`8,483.05 ms`) | **`6,620.8 tok/s` (`5,120.04 ms`)** *(peak `6,772.0`)* | **`+65.7%` (`1.66×`)** | `first_tok=271` (6/6 runs) |

All speed figures use real model-card sampling (`T=1.0, P=0.95, K=20`, seeds `42, 43, 44`, interleaved AB/BA `n=3` medians, cold prompt with `--no-prefix-cache`). Greedy mode (`--greedy`) was used exclusively for token parity verification.

## Disclosure Tuple

- **Model:** `Qwen3.8-Flash-Next-EXL3-2.50bpw` (`180B`, `48L`, `H=2560`, `hc_count=4`, `hc_lowrank=320`, `E=512`, `top_k=10`, `I_moe=640`, mixed `b4`/`b6` routed experts, `b8` dense spine, NVMe PLE `ngram_embedding.safetensors` `18.48 GiB`).
- **Hardware:** `2× Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable VRAM/card, `608 GB/s` GDDR6/card, direct P2P VRAM).
- **Flags:** `--kv-quant k8v4 --max-seq 65536 --no-vision --no-prefix-cache --ngram-residency nvme --no-mtp --max-tokens 4 --temp 1.0 --top-p 0.95 --top-k 20`.
- **Base commit:** `971070eb` (`perf(qwen4): fuse TP=2 EXL3 b8 shared expert to 2 launches and default XE_TP_FUSED_AR_M8=1 (#314)`).
- **VRAM:** `23.68 GiB / 30.30 GiB` (dev 0), `23.74 GiB / 30.30 GiB` (dev 1) on `--tp 2` (zero extra VRAM added by these changes).

## Immediate Wins (What Problem It Solved & How)

1. **Generalized zero-bias `i8×u8` INT8 XMX MoE prefill (`use_i8u8_gen` + `exl3_mul1_moe_pre_i8u8_t128_b{4..10}` + 2-row/WG `exl3_moe_silu_mul_had128_actq_row`):**
   `180B` (`I_moe=640`, `TP=2` alternating `384`/`256`, `top_k=10`) missed `use_fast_raw_moe` (which required `I in {256, 512}` and `top_k <= 8`) and fell back to exact-FP16 `exl3_mul1_moe_pre_f16_{b4,b6}` (`414.6 ms` at `M=8192`). Generalized `i8×u8` INT8 DPAS cuts routed MoE GEMM time from `414.6 ms` to `211.6 ms` (`1.96×`), reusing `d_exl3_a_f16_` and `d_exl3_sx_` with zero extra VRAM.
2. **Dense `b8` spine `StripInt8` auto-selection (`auto_int8 = true`):**
   `src/qwen4_model.cpp` previously passed `auto_int8 = false` to `exl3_dp_choose_opt`, forcing the `180B` `b8` dense spine onto `exl3_dp_gemm_f16` (`237.3 ms`). Enabling `auto_int8` switches to `exl3_dp_gemm_i8_row` (`136.2 ms`, **`1.74×`**).
3. **Single-pass token-order MoE input transform `exl3_moe_input_had128_gu_tok_i8_k2560` (`Local=320`, 20 SGs):**
   `K=2560` (`n_blk=20`) missed `K=2048`'s `n_blk==16` fast path and read `X_bf16` 20× per token (`160.9 ms`). The new 20-SG kernel reads `X_bf16` once per token and uses BF16 XMX `H_16` (`106.3 ms`, **`1.51×`**, `-121 ms` end-to-end on `16K` `TP=2`).
4. **Full-layer BCS/CCS `Q4TPOverlap` unlocked for `H=2560, hc_lowrank=320`:**
   `q4tp_overlap_hc_eligible` and the `Qwen4TPGroup` constructor previously restricted overlap to `H=2048`. Unlocking `H=2560` eliminates `64.8 ms/8K` of `qwen4_tp_barrier_peer`, shrinks `M=8192` GPU gaps from `220.8 ms` to `65.9 ms` (`3.35×`), hides cold `PLE`+embed gather behind parallel 2-rank CL recording (`gather` `304 ms -> 0.03 ms`), and is bit-exact (`ndiff=0/32`).
5. **Double-buffered background CPU `PLE`+embed gather in `forward_prefill_pp_pipe` + `top_k==10` reducer + `qwen4_hc_down_w8g32_pre_m32_n320` + default `hc_m_sub=1024`:**
   - Overlapping chunk `wave+1` CPU `PLE`+embed gather with wave `wave` GPU compute cut `PP=2` `gather` exposure dramatically (`3,871 ms -> 3,236 ms` on `16K`, bit-exact `ndiff=0/32`).
   - Added zero-SLM, zero-barrier `qwen4_hc_down_w8g32_pre_m32_n320` (`Local=320`, 1× `X` read across all 320 cols) and bumped default `hc_m_sub` from `512` to `1024` (`32` WGs = 1 full wave on `B70`, bit-exact `ndiff=0/32`).
   - Added `else if (top_k == 10)` double-buffered 2-row fast path in `qwen4_moe_reduce_add_shared_inv_w_bf16`.

## `TS=1` Profile Comparison (`TP=2`, `M=8192 pos0=8192`, `bkt=3`)

- **Baseline (`971070eb`):** `gpu_active = 1,570.7 ms | gpu_span = 1,796.4 ms | gaps = 225.7 ms`
- **Final (`W4`):** **`gpu_active = 1,181.5 ms | gpu_span = 1,247.5 ms | gaps = 65.9 ms`** (**`-549 ms / 8K` GPU span!**)

Top kernels at `M=8192 pos0=8192` (`W4`):
- `qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12`: `213.4 ms` (`18.1%`)
- `exl3_dp_gemm_i8_row`: `136.2 ms` (`11.5%`, was `237.3 ms` `f16`)
- `exl3_moe_input_had128_gu_tok_i8_k2560`: `106.3 ms` (`9.0%`, was `160.9 ms`)
- `exl3_mul1_moe_pre_i8u8_t256_{b4,b6}`: `62.8 + 62.9 = 125.6 ms` (`10.6%`)
- `exl3_mul1_moe_pre_i8u8_t128_{b4,b6}`: `46.1 + 39.8 = 86.0 ms` (`7.3%`, total routed MoE `211.6 ms` vs `414.6 ms` `f16`)
- `qwen4_hc_down_w8g32_pre_m32_n320`: `63.5 ms` (`5.4%`, was `74.0 ms` `m64_n64`)
- `qwen4_moe_reduce_add_shared_inv_w_bf16`: `46.4 ms` (`3.9%`)
- `qwen4_hc_comb_norm_inj_bf16`: `44.1 ms` (`3.7%`)
- `qwen4_hc_up_w8g32_pre_m64`: `43.9 ms` (`3.7%`)
- `exl3_input_had128_actq_row`: `42.9 ms` (`3.6%`)

## Failed / Reverted Experiments (Kept for Honesty)

1. **Zero-SLM `sub_group_shuffle` Manifold4b decode in `qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12`:**
   Regressed `200.4 -> 284.2 ms` (`+83.7 ms/8K`, `1.42×` slower) on `bmg_g31` because 16-lane cross-lane `intel_sub_group_shuffle` was slower than `lut_slm` lookup. **Reverted.**
2. **Inline `if (hb_live)` tail-guard inside `EXL3_DEFINE_MOE_PRE_I8U8_FAST`:**
   Even on `N=2560` where `hb_live` is always true, wrapping the `blk` loop broke IGC software pipelining and regressed `t256_{b4,b6}` from `101.4 -> 218.1 ms` (`+116.7 ms/8K`, `2.15×` slower). **Reverted.**
3. **Opt-in `XE_GDN_CONV_WY_FUSE=1` on `180B`:**
   Measured slightly slower (`2,823.6 vs 2,778.9 ms` on `TP=2`, `3,263.7 vs 3,235.5 ms` on `PP=2`). Left opt-in.
4. **Tail-safe `t256` vs `t128` on `I=640`/`I=384` (post-fix):**
   With `hb_live` correctly present, `t256` vs `t128` was within noise on `TP=2` (`3,294.7 vs 3,297.4 ms`) and slightly slower on `PP=2` (`3,106.0 vs 3,079.7 ms`). Dropped in favor of keeping `t256` pure and fast.

## Rollback Env Flags

- `XE_EXL3_NO_I8U8_GEN=1` — disable generalized `i8×u8` MoE prefill (fallback to legacy `f16`).
- `XE_NO_EXL3_DENSE_AUTO_I8=1` — disable `StripInt8` auto-selection for `b8` dense spine.
- `XE_NO_GU_TOK_K2560=1` — disable `exl3_moe_input_had128_gu_tok_i8_k2560` (fallback to `gu_pos_i8`).
- `XE_NO_TP_OVERLAP_H2560=1` — disable `Q4TPOverlap` for `H=2560, hc_lowrank=320`.
- `XE_HC_NO_M32_N320=1` — disable `qwen4_hc_down_w8g32_pre_m32_n320` (fallback to `m64_n64`).
- `XE_HC_PRE_M_SUB=512` — restore prior HC prefill sub-chunk size for `H > 2048`.
- `XE_NO_PP_GATHER_OVERLAP=1` — disable background CPU `PLE`+embed gather overlap in `PP=2`.

## Parity & Verification Boundaries

- **Bit-exact (`ndiff=0/32` at `4K` greedy, `first_tok=271`):** `Q4TPOverlap (H=2560)`, `qwen4_hc_down_w8g32_pre_m32_n320`, `PP=2` background `PLE`+embed gather, and `TP=2 == PP=2` cross-mode parity.
- **Numerical note (`gu_tok_i8_k2560` + `i8×u8` / `StripInt8`):** `exl3_moe_input_had128_gu_tok_i8_k2560` matches the existing `K=2048` `gu_tok_i8` convention (BF16 XMX `H_16`), so it has minor BF16 vs FP32 rounding relative to `gu_pos_i8` on `4K` greedy (same `first_tok=271`, diverges at token 2). All `36/36` AB/BA real-sampling runs at `4K`/`16K`/`32K` returned `first_tok=271`.
- **Hardware boundary:** Live measurements cover `2× Arc Pro B70` (`bmg_g31`, direct P2P). `bmg_g21` and portable SPIR-V passed compile, 0-spill, and zero-FP64 static checks.
- **Verification gates passed:** `0` spills on `bmg_g21` & `bmg_g31` (`qwen4_exl3` `165/165`, `qwen4_i8_tiers` `54/54`, `qwen4_kv_manifold` `47/47`, `qwen4_moe_kernels` `88/88`), `0` warnings Release build, `test_kernel_spill_gate.py`, `test_kernel_manifest.py` (`1,134` unique symbols), `test_engine_parity_matrix.py` (`10×7`), `audit_static.py` (all 19+ static gates), and `cpu_suites.py --group cpp,py -j 4` (`218/218`).

## Strategic Next Steps (Not Done Here)

To push `180B` (`2× B70`) from `6.0–6.6K` toward `8–10K+ tok/s`:
1. **`qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12` (`213.4 ms`, `18.1%`):** explore wider Q tiling (`Q16`) or pre-decoded V cache tile reuse without cross-lane `sub_group_shuffle`.
2. **`exl3_dp_gemm_i8_row` (`136.2 ms`, `11.5%`):** tune `M/N` tile sizes and prefetch distance for `180B` dense `b8` shapes.
3. **Separate `t256_tail` kernel (without touching `EXL3_DEFINE_MOE_PRE_I8U8_FAST`) or dedicated `t384` kernel** for `TP=2`'s `I=384` layers (`86.0 ms` in `t128`).
