# Qwen3.8-Flash-Next 180B EXL3 — Non-MoE Spine, HC (`HC=320`), and `lm_head` Decode Optimization

- **Model:** `r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw` (`H=2560`, `48L`, `hc_count=4`, `hc_lowrank=320`, `vocab=248320`, dense spine `4.0 bpw` / `bits2=8`, `lm_head` `6.0 bpw` / `bits2=12`, routed MoE `512` experts / `top-10` / `inter=640`, shared `inter=640`)
- **Hardware measured:** Intel Arc Pro B70 (`bmg_g31`, `30.30 GiB` reported VRAM, `608 GB/s` peak GDDR6); AOT 0-spill gate verified on both `bmg_g21` and `bmg_g31` plus SPIR-V
- **Base commit:** `a69bb60b` (`origin/main` after PR #272, #275, #278, #281)

## 1. Status & Readiness Summary

| Surface | Status | Key Result (`bmg_g31`, `608 GB/s`) | Scope / Boundary |
|---|---|---|---|
| Dense `4 bpw` EXL3 paired `b8` (`qkv+z`, `sh_gate_up`, `q_proj`) | Ready | `1x_qkv+z`: `51.12 -> 40.35 us` (`1.27x`, `gemv=39.10 us` / **`88.2%` MBU**) at `M=1`; `57.88 -> 42.48 us` (`1.36x`) at `M=4`. Live `gdn.qkvz`: `4 -> 2` launches, **`-0.318 ms/tok`**. Live `shared.gate_up`: `6 -> 2` launches, **`-0.150 ms/tok`**. | `1x` & `TP2` (`tp2_qkv+z`: `1.34x` `M=1`, `1.46x` `M=4`). `qsa.qkvg` (3-part) untouched (follow-up). |
| Dense `4 bpw` EXL3 balanced `sk=3` hoisted-`Asum` (`out_proj`/`o_proj`) | Ready | `K=6144` `M=1`: **`19.86 us`** (`sk=15.18 us` / **`85.2%` MBU**) vs `sk=4` `24.13 us` / `sk=8` `21.63 us`. Live `gdn.out`: **`-0.037 ms/tok`**. | Exact `4.0` blk/SG (`1x`) and `2.0` blk/SG (`TP2`). |
| `HC` `w8g32` (`H=2560, K_lr=320`, `10240 <-> 320`) | Ready | `sk4` specialized `K_lr=320` + `sk8` (`160` WGs = `5.0` WGs/core): cold `hc_up` `M=2..4` **`1.20-1.22x`**; live `1x B70` `attn+mlp+final hc`: **`-0.217 ms/tok`** (`up` `57.4% -> 69.7%` MBU). | `0-ULP` M-invariant (`cos=1.000000000`, `bad=0` vs `sk4`). |
| `lm_head` `6 bpw` EXL3 `b12` hoisted-`Asum` + `XE_EXL3_MTP_COLS` | Ready (1x/TP2/PP-back code) | Full `N=248320`: `M=1` **`833.14 us` (`94.1%` MBU)**, `M=2` **`858.05 us` (`91.4%`, `+3.0%`)**, `M=4` **`888.52 us` (`88.3%`, `+4.1%`)**. Draft `N=65536` `M=4`: **`234.68 us` (`3.70x` faster)**; `N=32768`: **`119.50 us` (`7.17x` faster)**. | `160/160` bitwise prefix parity passed. **Blocker:** upstream `r0b0tlab` checkpoint omits `mtp.*` from `tensor_storage` with mixed bitrates (`5/6/4 bpw`), so live `--mtp-k 2` fails closed intact. |
| Dual-SKU 0-spill & static/CPU gates | Ready | `8` AOT modules `0 B` spill on `bmg_g21` + `bmg_g31`; `42/42` `.spv` `fp64_caps=0`; full `audit_static.py` **ALL PASS** on rebased tree; `cpu_suites`: `209/209` passed (pre-rebase). | `audit_static.py` + manifest + parity + spill gates all pass on `a69bb60b`. |

**Immediate wins:** `qkv+z` and `sh_gate_up` wave-fill pairing with zero-copy concatenated output (`cat_out=true`), `sk=3` balanced hoisted-`Asum` on `out_proj`/`o_proj`, `K_lr=320` specialized + `sk8` HC `w8g32`, and hoisted-`Asum` `lm_head` `b12` across all `rm >= 1` (`ndiff = 0` between `M=1` and `M=2..16`).

**Strategic wins:** Unlocked `XE_EXL3_MTP_COLS` auto-shortlist (`65536` for `1x`, `32768` for `TP2` when `vocab_total >= 131072`, clamped to `(vocab_local / 2) & ~127` on `tp_rank_ == 0 && pp_back()`) so MTP draft stops reading `477 MB` full vocab once a checkpoint with valid MTP metadata loads. Fixed `Qwen4TPGroup::read_all_logits` to use `r0.mtp_draft_vocab()`.

**Claim boundaries:**
- Live E2E runs are **`1x B70`** offloaded (`17,994 / 24,576` slots in VRAM, `k8v4` KV, `--ngram-residency nvme`). Live `2x B70 --tp 2` AB/BA was not run because dual-GPU locks were occupied during the window; `TP2` evidence is from cold-GDDR6 microbenchmarks and `160/160` bitwise prefix parity.
- Never quote `--greedy` (`temp=0`) throughput as a headline speed; `--greedy` is used strictly for `ndiff = 0` verification.

## 2. Changes & Root Causes

1. **Wave-fill paired `4 bpw` (`bits2=8`) EXL3 (`kernels/qwen4_exl3.cl`, `src/exl3_dense_dec_sk.hpp`, `src/qwen4_model.cpp`):**
   - *Problem:* Launching `in_proj_qkv` and `in_proj_z` (or `shared.gate` and `shared.up`) separately leaves waves under-filled and pays redundant `had128` rotation, `asum` computation, and `d2d_2d` concatenation copies.
   - *Fix:* Added `exl3_pair_rot_asum` and `exl3_pair_dec_b8` (under `#ifdef EXL3_DECODE128_ONLY`, keeping 256-GRF `qwen4_exl3` at `156` kernels) with a shared `EXL3_DEC_EPI_SLICE_TYPED_PITCH` epilogue macro and `cat_out` flag for zero-copy concatenated `[M, N0 + N1]` output. Wired for 2-part `b8` (`in_proj_qkvz`, `sh_gate_up` with `cat_out=true`) and 1-part `q_proj`. Disable with `XE_EXL3_NO_PAIR_B8=1` or `XE_EXL3_NO_SK=1`.
2. **Balanced `sk=3` hoisted-`Asum` `b8` (`kernels/qwen4_exl3.cl`, `src/qwen4_model.cpp`):**
   - *Problem:* At `K=6144` (`48` blocks of `128`), `sk=8` gives `1.5` blocks/SG (2:1 subgroup load imbalance: `ks_glob=0..15` run 2 blocks, `16..31` run 1). `sk=4` had `3.0` blocks/SG and higher tail cost.
   - *Fix:* Added `exl3_mul1_dense_dec_sk_b8_ha` (hoisted `Asum`, drops in-loop `asum` math and half-block prefetches) and wired `sk=3` when `(part.K % 1536) == 0 && (part.K / 128) >= 24 && (part.N / 128) < target_wgs` (`4.0` exact blocks/SG at `K=6144`, `2.0` at `TP2 K=3072`).
3. **`HC w8g32` at `H=2560, K_lr=320` (`kernels/qwen4_i8_tiers.cl`, `src/qwen4_model.{hpp,cpp}`):**
   - *Problem:* `qwen4_hc_up_w8g32_dec_fast_sk4_m8` only specialized `K_lr == 256` and `M == 4`, falling back to runtime integer division `i / K_lr` at `K_lr=320` and `M=2,3`. At `sk=4`, `hc_down`/`hc_up` only launched `80` WGs (2.5 WGs/core on 32 Xe-cores).
   - *Fix:* Widened `M == 4` checks to `M <= 4` (with `r < M` guards), added compile-time `K_lr == 320` (`nkb = 10`) specialized `float4` (`M <= 4`) and `float8` (`M <= 8`) paths, and added `sk8` kernels (`160` WGs = exact `5.0` WGs/core, `5` exact `kb`/SG at `K=10240` and `K_lr=320`). Disable with `XE_HC_NO_SK8=1`.
4. **Hoisted-`Asum` `lm_head` `b12` & `XE_EXL3_MTP_COLS` (`kernels/qwen4_exl3.cl`, `src/qwen4_verify_rows.hpp`, `src/qwen4_model.cpp`):**
   - Added `exl3_mul1_lmhead_dec_b12_ha` for all `rm >= 1` (same kernel for `M=1` and verify `M=2..16`, preserving `ndiff = 0`).
   - Added `q4_exl3_mtp_auto_cols(vocab_local, vocab_total, tp_size)` returning `65536` (`1x`), `32768` (`TP2`), clamped to `(vocab_local / 2) & ~127` for overlap-free `M > 1` compaction. Removed the `tp_size_ != 1 || pp_stage()` rejection; scoped to `tp_rank_ == 0 && pp_back()` (`XE_EXL3_MTP_COLS=0` opts out). Fixed `Qwen4TPGroup::read_all_logits` to read `r0.mtp_draft_vocab()`.

## 3. Cold-GDDR6 Microbenchmarks (`bmg_g31`, `608 GB/s`, rotating `>=160 MiB` pool)

### Dense `4 bpw` (`b8`) EXL3

| Shape | M | Base (us) | Base MBU | Opt (us) | Opt MBU | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `1x_qkv+z` (`2560 -> 10240+6144`) | 1 | `50.44` / `51.12` | `68.4%` / `67.5%` | **`40.35`** (`gemv=39.10`) | `85.5%` (**`88.2%`** gemv) | **`1.27x`** |
| `1x_qkv+z` (`2560 -> 10240+6144`) | 2 | `55.95` / `55.85` | `61.6%` / `61.8%` | **`42.02`** | `82.1%` | **`1.33x`** |
| `1x_qkv+z` (`2560 -> 10240+6144`) | 4 | `57.82` / `57.88` | `59.7%` / `59.6%` | **`42.48`** (`gemv=40.56`) | `81.2%` (**`85.0%`** gemv) | **`1.36x`** |
| `1x_qkv+z` (`2560 -> 10240+6144`) | 8 | `60.74` / `60.94` | `56.8%` / `56.6%` | **`44.51`** | `77.5%` | **`1.37x`** |
| `tp2_qkv+z` (`2560 -> 5120+3072`) | 1 | `28.70` / `28.91` | `60.1%` / `59.7%` | **`21.53`** (`gemv=19.97`) | `80.1%` (**`86.4%`** gemv) | **`1.34x`** |
| `tp2_qkv+z` (`2560 -> 5120+3072`) | 4 | `32.92` / `32.86` | `52.4%` / `52.5%` | **`22.46`** (`gemv=20.80`) | `76.8%` (**`82.9%`** gemv) | **`1.46x`** |
| `1x_sh_gu` (`2560 -> 640+640`) | 1 | `13.42` | `20.1%` | **`10.66`** | `25.3%` | **`1.26x`** |
| `1x_sh_gu` (`2560 -> 640+640`) | 4 | `16.28` / `16.12` | `16.6%` / `16.7%` | **`12.27`** | `22.0%` | **`1.31x`** |
| `1x_q_proj` (`2560 -> 12288`) | 4 | `37.54` / `37.86` | `68.9%` / `68.3%` | **`35.78`** | `72.3%` | **`1.06x`** |

Note: Where two base figures are shown, they are the standalone baseline run and the in-run baseline from the opt binary respectively; speedup is computed against the in-run baseline.

### Balanced `sk` Sweep (`out_proj`/`o_proj`, `ha`, `b8`)

| Shape | M | `sk=2` | `sk=3` (shipped) | `sk=4` | `sk=6` | `sk=8` |
|---|---:|---:|---:|---:|---:|---:|
| `1x_out_o` (`K=6144, N=2560`) | 1 | `21.53 us` (`76.3%` sk) | **`19.86 us`** (`rot=3.02`, **`sk=15.18 / 85.2%`**, `red=1.66`) | `24.13 us` (`66.5%` sk) | `21.01 us` (`80.8%` sk) | `21.63 us` (`78.7%` sk) |
| `1x_out_o` (`K=6144, N=2560`) | 4 | `23.09 us` (`69.5%` sk) | **`20.80 us`** (`rot=3.02`, **`sk=16.12 / 80.2%`**, `red=1.66`) | `25.79 us` (`61.6%` sk) | `22.26 us` (`75.4%` sk) | `23.50 us` (`71.1%` sk) |
| `tp2_out_o` (`K=3072, N=2560`) | 1 | `12.90 us` (`68.3%` sk) | **`11.96 us`** (`rot=1.98`, **`sk=8.42 / 76.8%`**, `red=1.56`) | `12.38 us` (`73.2%` sk) | `12.90 us` (`70.7%` sk) | — |
| `tp2_out_o` (`K=3072, N=2560`) | 4 | `14.04 us` (`61.0%` sk) | **`12.90 us`** (`rot=1.98`, **`sk=9.36 / 69.1%`**, `red=1.56`) | `13.52 us` (`66.2%` sk) | `13.94 us` (`63.5%` sk) | — |

### `HC w8g32` (`H=2560, K_lr=320`)

Specialized `sk4` (`K_lr=320`, `M <= 4`/`M <= 8`):
- `hc_up`: `M=2` `11.44 -> 9.36 us` (**`1.22x`**), `M=3` `11.91 -> 9.88 us` (**`1.21x`**), `M=4` `12.32 -> 10.30 us` (**`1.20x`**), `M=8` `14.66 -> 13.52 us` (`1.08x`).
- `hc_down`: `7.49 us` (`76.5%` MBU) across `M=1..8`.

Quiet-clock `sk4` vs `sk8` (`M=3..8`; `M=1..2` in that sweep hit a transient clock drop and are excluded in favor of live `1x B70` `[TS-MBU]` below):
- `M=3`: `sk8` `dn=7.38 us (77.6%)`, `up=9.78 us (58.6%)`, `sum=17.16 us (66.7%)`.
- `M=4`: `sk4` `dn=7.59 / up=10.71 / sum=18.30 us` -> `sk8` **`dn=7.38 / up=10.61 / sum=17.99 us`** (`63.7%`).
- `M=8`: `sk4` `dn=7.70 / up=14.14 / sum=21.84 us` vs `sk8` `dn=7.59 / up=14.66 / sum=22.26 us`.

### `lm_head` `6 bpw` EXL3 `b12` (`K=2560`)

| N | M | `lmh_b12` (us) | MBU | `lmh_b12_ha` (us) | MBU | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| `248320` (full) | 1 | `832.68` | `94.2%` | `833.14` | `94.1%` | tie (`-0.1%`) |
| `248320` (full) | 2 | `887.28` | `88.4%` | **`858.05`** | **`91.4%`** | **`+3.0%` MBU** |
| `248320` (full) | 4 | `931.68` | `84.2%` | **`888.52`** | **`88.3%`** | **`+4.1%` MBU** |
| `124160` (`TP2`) | 4 | `488.12` | `80.3%` | **`461.76`** | **`84.9%`** | **`+4.6%` MBU** |
| `65536` (`1x` draft) | 4 | `248.98` | `83.1%` | **`234.68`** | **`88.2%`** | **`+5.1%` MBU** (**`3.70x` vs full**) |
| `32768` (`TP2` draft) | 4 | `127.19` | `81.4%` | **`119.50`** | **`86.6%`** | **`+5.2%` MBU** (**`7.17x` vs full**) |

## 4. Live `1x B70` Verification (`Qwen3.8-Flash-Next-EXL3-2.50bpw`)

### `[TS-MBU]` Before vs After (`--moe-host-gb 8`, `XE_SERVE_TS_MBU_GBPS=608`, 30 decoded layers × exact `L`)

MoE cache hit rate was identical across both runs: **`94.3%` (`13584/14400`, `27.20` misses/tok) vs `94.3%` (`13585/14400`, `27.17` misses/tok)**. Wall decode in that single TS pass moved **`47.03 -> 52.13 tok/s`** (`predicted_ms`: `318.92 -> 287.72 ms` for 16 tok).

| Class | `L` | Launches | Weight (MB) | Base (us) | Opt (us) | MBU Base -> Opt | Speedup | Delta (`ms/tok`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gdn.qkvz.exl3` | `36` | `4 -> 2` | `21.01` | `54.70` | **`45.86`** | `63.2% -> 75.4%` | **`1.193x`** | **`-0.318`** |
| `gdn.out.exl3` | `36` | `3 -> 3` | `7.88` | `23.30` | **`22.26`** | `55.6% -> 58.2%` | **`1.047x`** | **`-0.037`** |
| `shared.gate_up.exl3` | `48` | `6 -> 2` | `1.65` | `16.85` | **`13.73`** | `16.1% -> 19.8%` | **`1.227x`** | **`-0.150`** |
| `attn.hc.down.8g32` | `48` | `1 -> 1` | `3.48` | `8.53` | **`8.01`** | `67.1% -> 71.5%` | **`1.065x`** | **`-0.025`** |
| `attn.hc.up.8g32` | `48` | `1 -> 1` | `3.48` | `9.98` | **`8.22`** | `57.4% -> 69.7%` | **`1.215x`** | **`-0.085`** |
| `mlp.hc.down.8g32` | `48` | `1 -> 1` | `3.48` | `8.22` | **`7.80`** | `69.7% -> 73.4%` | **`1.053x`** | **`-0.020`** |
| `mlp.hc.up.8g32` | `48` | `1 -> 1` | `3.48` | `10.09` | **`8.32`** | `56.8% -> 68.8%` | **`1.212x`** | **`-0.085`** |
| `final.hc.down.8g32` | `1` | `1 -> 1` | `3.48` | `8.37` | **`7.96`** | `68.4% -> 72.0%` | `1.052x` | `-0.000` |
| `final.hc.up.8g32` | `1` | `1 -> 1` | `3.48` | `9.72` | **`8.22`** | `58.9% -> 69.7%` | **`1.184x`** | `-0.002` |
| `qsa.out.exl3` | `12` | `3 -> 3` | `7.88` | `24.02` | `23.92` | `54.0% -> 54.2%` | `1.004x` | `-0.001` |
| `qsa.qkvg.exl3` *(untouched 3-part)* | `12` | `8 -> 8` | `17.08` | `53.56` | `53.87` | `52.5% -> 52.2%` | `0.994x` | `+0.004` |
| `shared.down.exl3` *(untouched)* | `48` | `2 -> 2` | `0.83` | `7.07` | `7.49` | `19.2% -> 18.1%` | `0.944x` | `+0.020` |
| `lm_head.exl3` | `1` | `2 -> 2` | `477.28` | `833.87` | `844.74` | `94.1% -> 92.9%` | `0.987x` | `+0.011` |
| **Target total (spine + HC + `lm_head`)** | — | — | — | **`7.506 ms/tok`** | **`6.818 ms/tok`** | — | — | **`-0.689 ms/tok` (`-9.2%`)** |

Skipping token 0 yields `7.506 -> 6.812 ms/tok` (`-0.694 ms/tok`). Across all `[TS-MBU]` classes (including MoE/router/index), total dropped `11.097 -> 10.388 ms/tok` (`-0.709 ms/tok`).

### Real-Sampling Server AB (`T=1.0, P=0.95, K=20`, `n=3`, `128` tok, `--moe-host-gb 16`, `--kv-quant k8v4`, `--ngram-residency nvme`)

- **Greedy parity (`64` tok):** `OPT_plain vs BASE_plain`: **`exact=True`**.
- **Real sampling (`n=3` median):** `BASE_plain` **`49.90 tok/s`** (`[42.53, 49.90, 54.81]`) -> `OPT_plain` **`52.67 tok/s`** (`[46.29, 52.67, 56.78]`, `+5.55%` E2E; steady-state peak `54.81 -> 56.78 tok/s` = `-0.63 ms/tok`).
- **Disclosure:** `BASE_plain` recorded `5,786` Tier-3 reads (`12.61` misses/tok, `3,655 ms`) vs `OPT_plain` `5,472` (`11.92` misses/tok, `3,461 ms`) over `459` decode tokens — `~0.42 ms/tok` lower Tier-3 wait in `OPT_plain`. The matched-hit-rate `[TS-MBU]` run above isolates the pure kernel gain at **`-0.689 ms/tok`**.

## 5. Upstream Blocker: Mixed-Bitrate `mtp.*` Metadata

Running `xe-serve serve --mtp-k 2` printed:

```text
[Qwen4-MTP] EXL3 draft vocabulary 65536 of 248320 (tp_size=1), target unchanged
Error: Fail-closed EXL3 geometry mismatch for mtp.fc_embedding (K=2560, N=2560, words=80, bits2=8)
```

In `r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw`, `quantization_config.json` omits all `mtp.*` tensors from `tensor_storage` and lists only scalar `"mtp_bits": 4`, while `model-00006-of-00006.safetensors` stores mixed bitrates:
- `mtp.fc_embedding`, `mtp.fc_hidden`: `5.0 bpw` (`words=80`, `bits2=10`)
- `mtp.layers.0.mlp.shared_expert.*`, `mtp.layers.0.self_attn.{q,k,v,o}_proj`: `6.0 bpw` (`words=96`, `bits2=12`)
- `mtp.layers.0.mlp.experts.*`, `index_qk_proj`: `4.0 bpw` (`words=64`, `bits2=8`)

PR #272's fail-closed `require_exl3_mul1` / `mtp_fallback_meta` contract is kept intact; no silent format inference was added.

## 6. Verification

### Dual-SKU AOT 0-Spill & Zero-FP64 SPIR-V

| Module | `bmg_g21` | `bmg_g31` | Size (KiB) | `.spv` (KiB) |
|---|---|---|---:|---:|
| `qwen4_ops` | `147/147` 0 spills | `147/147` 0 spills | `5683` | `2410` |
| `qwen4_ops_decode128` | `123/123` 0 spills | `123/123` 0 spills | `4354` | `1960` |
| `qwen4_kv_manifold` | `47/47` 0 spills | `47/47` 0 spills | `4607` | `1661` |
| `qwen4_kv_manifold_decode128` | `40/40` 0 spills | `40/40` 0 spills | `3295` | `1036` |
| `qwen4_i8_tiers` | `53/53` 0 spills | `53/53` 0 spills | `2335` | `966` |
| `qwen4_i8_tiers_decode128` | `39/39` 0 spills | `39/39` 0 spills | `1440` | `568` |
| `qwen4_exl3` | `156/156` 0 spills | `156/156` 0 spills | `27256` | `12037` |
| `qwen4_exl3_decode128` | `77/77` 0 spills | `77/77` 0 spills | `6646` | `3186` |

- Zero-FP64 SPIR-V check: `42/42` `.spv` files report `fp64_caps=0`.
- GPU parity: `w2d_parity_gpu` `11/11` passed (`pair_dec_b8 cat_out=1` `ndiff=0`, `cat_out=0 vs 1` `sep_bad=0`, `sk_b8_ha` `cos=1.000000000`, `lmhead_b12_ha` `ndiff=0`, `hc_w8g32 K_lr=320 M=2,3,4,5,8 vs M=1` `bad=0`); `sk8` vs `sk4` `cos=1.000000000`, `bad=0`; `test_qwen4_exl3_mtp_prefix_gpu`: **`PASS 160 bitwise cases`**.
- CPU suites & static gates: full `tests/audit_static.py` **`ALL STATIC STABILITY GATES PASSED!`** (rebased onto `a69bb60b`: G1 `1986/2056 = 96.6%` / 0 mismatches, Qwen3.8 GPU harness ABI `37/37`, G7 `1112` unique kernels / 0 collisions, VER-019 `602` lookups covered, 0 compiler warnings, 0 privacy leaks across `765` files, SPDX `612` files, `test_xe_core_cpu` `3117/3117`, doc CLI/env parity `574` uses / `0` unknown), `test_exl3_dec_sk_cpu` `27/27`, `test_qwen4_verify_rows_cpu` `ALL PASS`, `test_kernel_manifest.py` `PASS`, `test_engine_parity_matrix.py` `PASS`, `test_kernel_spill_gate.py` `PASS`, `cpu_suites.py --group cpp,py` `209/209` passed (pre-rebase).

## 7. Follow-Ups

1. Pair `qsa.qkvg.exl3` (3 parts: `12288, 512, 512`, currently `8` launches / `53.87 us` / `52.2%` MBU).
2. Reduce `exl3_pair_rot_asum` single-WG overhead at `K=6144` (`3.02 us` vs `0.94 us` for `exl3_input_had128_bf16`).
3. Run live `2x B70 --tp 2` interleaved AB/BA real-sampling once both GPUs are free.
4. Resolve per-tensor `mtp.*` bitrate loading for checkpoints that omit `mtp.*` from `tensor_storage` (without weakening fail-closed checks).
