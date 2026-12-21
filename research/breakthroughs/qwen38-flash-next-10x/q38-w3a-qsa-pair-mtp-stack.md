# Qwen3.8-Flash-Next 180B EXL3 — 3-Part `qsa.qkvg`, Multi-WG `rot_asum`, and Live Embedded MTP Stack (`Q38-W3-A`)

- **Model:** `r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw` (`H=2560`, `48L`, `hc_count=4`, `hc_lowrank=320`, `vocab=248320`, dense spine `4.0 bpw` / `bits2=8`, `lm_head` `6.0 bpw` / `bits2=12`, embedded MTP `4/5/6 bpw` mixed, routed MoE `512` experts / `top-10` / `inter=640`, shared `inter=640`)
- **Hardware measured:** Intel Arc Pro B70 (`bmg_g31`, `30.30 GiB` usable VRAM, `608 GB/s` peak GDDR6), `1x` and `2x --tp 2` (direct P2P VRAM); AOT `0 B` spill gate verified on both `bmg_g21` and `bmg_g31` plus zero-FP64 SPIR-V (`42/42`)
- **Stack base:** PR #286 (`perf/q38-w2d-spine-hc-lmhead`, `1df41de8`) + cherry-picked PR #284 (`fix/q38-mixed-exl3-mtp-bitrates`, `0da8efdd` -> `99dc215c`)

## 1. Status & Readiness Summary

| Surface | Status | Key Result (`bmg_g31`, `608 GB/s`) | Scope / Boundary |
|---|---|---|---|
| 3-part `qsa.qkvg.exl3` (`12288+512+512`, `8 -> 2` launches) | Ready | Cold `1x_qkvg`: `M=1` **`54.91 -> 40.33 us` (`1.36x`)**, `M=2` **`66.09 -> 40.92 us` (`1.61x`)**, `M=4` **`68.72 -> 42.07 us` (`1.63x`)**, `M=8` **`73.35 -> 46.46 us` (`1.58x`)**. Cold `tp2_qkvg`: `M=1` **`1.59x`**, `M=2` **`2.00x`**. Live `1x` `[TS-MBU]`: `53.87 ->` **`41.02 us` avg / `40.35 us` med** (`L47` `37.44 us` / `75.0%` MBU), **`-0.154 ms/tok`**. | `M=1..8` `ndiff=0`, `cos >= 0.999999999` vs legacy 8-launch path. |
| Multi-WG `exl3_pair_rot_asum_mwg` + parallel SG reduce (`sk=3` `out_proj`/`o_proj`) | Ready | Cold `1x_out_o` (`K=6144`): `M=1` **`23.63 -> 22.46 us`**, `M=2` **`23.74 -> 22.75 us`**, `M=3` **`23.63 -> 23.37 us`**, `M=4` `24.05 -> 24.02 us` (eliminated `+5.33 us` serial-reduce regression). Live `1x` `[TS-MBU]`: `gdn.out` **`-0.027 ms/tok`**, `qsa.out` **`-0.013 ms/tok`**. | `0-ULP` M-invariant (`ndiff=0`, `M=4` vs `M=1`). |
| Embedded EXL3 MTP load fixes (`index_qk_proj` + `mtp_fc_hid_` chunking) | Ready | Loaded `mtp.layers.0.self_attn.indexer.index_qk_proj` via `exl3_mtp_shape_bits2` and chunked `mtp_fc_hid_` (`4 * M > max_batch_`) to eliminate HTTP 500 `M=12520 out of range` on `4K`/`16K` prompts. | Preserves strict fail-closed validation on non-`mtp.*` tensors. |
| Live `1x B70` warm-serve MTP (`T=1.0, P=0.95, K=20`, `n=3`) | Ready | `plain_bf16s` **`49.87 tok/s`** -> **`--mtp-k 2` (`65K`) `66.29 tok/s` (`1.33x`, peak `82.35`)** -> **`--mtp-k 3` (`65K`) `83.41 tok/s` (`1.67x`, peak `95.26`)**. | `k8v4`, `65K` context, `--moe-host-gb 12`, `XE_GDN_SSTATE=bf16`. |
| Live `2x B70 --tp 2` warm-serve MTP (`4K` & `16K`, `n=3`) | Ready | `4K`: `plain` **`76.08`** -> **`--mtp-k 2` (`32K`) `103.81` (`1.36x`)** -> **`--mtp-k 3` (`32K`) `112.73 tok/s` (`1.48x`, peak `126.24`)**. `16K`: `plain` **`75.97`** -> **`--mtp-k 2` (`32K`) `106.13` (`1.40x`)** -> **`--mtp-k 3` (`32K`) `96.79` (`1.27x`, peak `109.08`)**. | Direct P2P VRAM, `k8v4`, `65K` context, `XE_GDN_SSTATE=bf16`. |
| Dual-SKU 0-spill, SPIR-V, static & CPU gates | Ready | `qwen4_exl3` `156/156`, `qwen4_exl3_decode128` **`78/78`**, `qwen4_i8_tiers` `53/53`, `qwen4_i8_tiers_decode128` `39/39` (`0 B` spill on `bmg_g21` + `bmg_g31`); `42/42` `.spv` `fp64_caps=0`; `audit_static.py` **ALL PASS**; `cpu_suites` **`209/209`**. | `test_qwen4_exl3_mtp_prefix_gpu`: **`PASS 160 bitwise cases`**. |

**Immediate wins:** `qsa.qkvg.exl3` cut from `8` to `2` launches (`-0.154 ms/tok` live), `exl3_pair_rot_asum_mwg` + parallel `sub_group_reduce_add` trimmed `gdn.out`/`qsa.out` by `-0.040 ms/tok` live (`-0.194 ms/tok` over PR #286, `-0.883 ms/tok` combined over `a69bb60b`), and live embedded MTP on `180B` reached **`83.41 tok/s` median (`95.26` peak) on `1x B70`** and **`112.73 tok/s` median (`126.24` peak) on `2x B70 --tp 2`** under real model-card sampling.

**Strategic wins:** Completed end-to-end loading and serving of mixed-bitrate embedded EXL3 MTP on `180B` (`index_qk_proj` + `mtp_fc_hid_` `max_batch_` chunking + greedy `--suffix-draft` redundant-chain skip). Verified `XE_EXL3_MTP_COLS=65536` cuts `1x` draft latency **`2.77 -> 1.58 ms` (`1.75x`)** while holding acceptance at `78.4%` (vs `65.7%` at `32K`).

**Claim boundaries:**
- All throughput figures use real model-card sampling (`T=1.0, P=0.95, K=20`, `n=3` median). `--greedy` is used strictly for `ndiff = 0` parity.
- Cold 128-tok `1x` CLI runs hit `30–47` Tier-3 NVMe reads/tok (`verify_ms ~90–125 ms`), whereas warm `1x` server runs (`--moe-host-gb 12`) settle at `10.07–11.90` misses/tok (`96.9–97.5%` hit rate).
- On `2x B70 --tp 2` with `--tp-collective-dtype int8` (approximate prefill collectives), `tp2_mtp_k2_32k` and `tp2_mtp_k3_32k` matched `1x_plain` **64/64 tokens exact**, while `tp2_plain` diverged at token 2 and `tp2_plain_nopair` at token 20.

## 2. Changes & Root Causes

1. **Multi-WG `exl3_pair_rot_asum_mwg` + parallel SG reduction (`kernels/qwen4_exl3.cl`, `src/exl3_dense_dec_sk.hpp`):**
   - Replaced the single-WG `exl3_pair_rot_asum` on the `b8` and `sk=3` paths with `exl3_pair_rot_asum_mwg` (`Local=(16,1,1)`, `Grid=(n_part, M, n_proj)`, zero SLM, zero barriers, `EXL3_ASUM_PART_STRIDE=64`).
   - Initial serial `for (i = 0; i < n_part; ++i)` reduction inside `ks_glob == 0` regressed `1x_out_o` `M=4` by `+5.33 us` (`23.43 -> 28.76 us`). Switching `exl3_sum_asum_parts` to parallel `for (i = lane; i < n_part; i += 16)` + `sub_group_reduce_add(s)` eliminated the regression (`24.05 -> 24.02 us` at `M=4`, `23.63 -> 22.46 us` at `M=1`) while staying 100% deterministic and M-invariant (`ndiff = 0`).
   - Kept `exl3_pair_rot_asum` intact for `exl3_mul1_lmhead_dec_b12_ha`. Added `qwen4_exl3_decode128` count `77 -> 78` in `kernels/build_all.sh`.
2. **3-part `qsa.qkvg.exl3` pairing (`kernels/qwen4_exl3.cl`, `src/exl3_dense_dec_sk.hpp`, `src/qwen4_model.cpp`):**
   - Extended `exl3_pair_dec_b8` to accept 1, 2, or 3 parts (`W2, Svh2, Out2, N2`, `n_asum_parts`) with `cat_out=1` zero-copy concatenated pitch `N0 + N1 + N2`.
   - Wired contiguous 3-part `bits2=8` projections (`q_proj`, `k_proj`, `v_proj`) through `exl3_pair_b8_launch`, cutting `qsa.qkvg.exl3` from `8` launches (plus `3` `d2d_2d` copies at `M > 1`) down to `2` launches.
3. **Embedded EXL3 MTP loading & `4K`/`16K` prefill chunking (`src/qwen4_model.cpp`, `src/main.cpp`):**
   - Updated `upload_exl3_unpacked_bf16` to resolve `mtp.*` aux tensors (`mtp.layers.0.self_attn.indexer.index_qk_proj`) via PR #284's `exl3_mtp_shape_bits2`, while keeping non-`mtp.*` tensors strictly fail-closed on `ecfg.find_matrix(prefix)`.
   - Chunked `mtp_fc_hid_` in `enqueue_mtp_body` (`4 * M` rows in slices of `max_batch_`) to fix HTTP 500 `Fail-closed: launch_exl3_linear M=12520 out of range` on `4K`/`16K` prompts with `--mtp-k >= 1`.
   - Short-circuited greedy `--suffix-draft` in `run_qwen4_session` to skip redundant chained `mtp_forward` calls when `suffix.num_draft >= k_want - 1` (the next round's `from_target_h=true` pass refills `mtp_k_cache` for all committed tokens).
4. **CPU tests (`tests/test_exl3_dec_sk_cpu.cpp`):**
   - Added unit assertions for `exl3_rot_asum_n_part` at `K=128, 2560, 3072, 6144, 8192`.

## 3. Cold-GDDR6 Microbenchmarks (`bmg_g31`, `608 GB/s`, rotating `>= 160 MiB` pool)

### 3-Part `qsa.qkvg.exl3` (`b8`, `8 -> 2` launches)

| Shape | M | Legacy (us) | Legacy MBU | New (us) | New MBU | GEMV (us / MBU) | Speedup | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `1x_qkvg` (`12288+512+512`) | 1 | `54.91` | `51.2%` | **`40.33`** | `69.7%` | `36.76 / 76.4%` | **`1.36x`** | `ndiff=0`, `cos=0.999999999` |
| `1x_qkvg` (`12288+512+512`) | 2 | `66.09` | `42.5%` | **`40.92`** | `68.6%` | `37.67 / 74.6%` | **`1.61x`** | `ndiff=0`, `cos=0.999999999` |
| `1x_qkvg` (`12288+512+512`) | 3 | `67.34` | `41.7%` | **`41.65`** | `67.5%` | `38.01 / 73.9%` | **`1.62x`** | `ndiff=0`, `cos=0.999999999` |
| `1x_qkvg` (`12288+512+512`) | 4 | `68.72` | `40.9%` | **`42.07`** | `66.8%` | `39.08 / 71.9%` | **`1.63x`** | `ndiff=0`, `cos=0.999999999` |
| `1x_qkvg` (`12288+512+512`) | 8 | `73.35` | `38.3%` | **`46.46`** | `60.5%` | `42.87 / 65.5%` | **`1.58x`** | `ndiff=0`, `cos=0.999999999` |
| `tp2_qkvg` (`6144+256+256`) | 1 | `40.14` | `35.0%` | **`25.30`** | `55.6%` | `21.32 / 65.9%` | **`1.59x`** | `ndiff=0`, `cos=1.000000000` |
| `tp2_qkvg` (`6144+256+256`) | 2 | `50.41` | `27.9%` | **`25.19`** | `55.8%` | `21.27 / 66.1%` | **`2.00x`** | `ndiff=0`, `cos=1.000000000` |
| `tp2_qkvg` (`6144+256+256`) | 3 | `49.14` | `28.6%` | **`25.19`** | `55.8%` | `22.00 / 63.9%` | **`1.95x`** | `ndiff=0`, `cos=1.000000000` |
| `tp2_qkvg` (`6144+256+256`) | 4 | `49.76` | `28.3%` | **`26.47`** | `53.1%` | `21.79 / 64.5%` | **`1.88x`** | `ndiff=0`, `cos=1.000000000` |
| `tp2_qkvg` (`6144+256+256`) | 8 | `51.14` | `27.5%` | **`27.53`** | `51.1%` | `23.82 / 59.0%` | **`1.86x`** | `ndiff=0`, `cos=1.000000000` |

### `sk=3` `out_proj`/`o_proj` (`K=6144 / 3072, N=2560`) with `exl3_pair_rot_asum_mwg` + Parallel SG Reduce

| Shape | M | `1wg` (us) | `mwg` Serial Reduce (us) | `mwg` Parallel SG Reduce (us) |
|---|---:|---:|---:|---:|
| `1x_out_o` (`K=6144`) | 1 | `23.63` | `23.04` | **`22.46`** (`p48`) |
| `1x_out_o` (`K=6144`) | 2 | `23.74` | `24.83` | **`22.75`** (`p48`) |
| `1x_out_o` (`K=6144`) | 3 | `23.63` | `26.86` | **`23.37`** (`p48`) |
| `1x_out_o` (`K=6144`) | 4 | `24.05` | `28.76` | **`24.02`** (`p48`) |
| `tp2_out_o` (`K=3072`) | 1 | `18.80` | `15.83` | **`17.06`** (`p24`) / **`16.30`** (`p16`) |
| `tp2_out_o` (`K=3072`) | 2 | `17.34` | `16.80` | **`16.41`** (`p24`) |

*(Note: the two microbench invocations ran under separate host GPU sessions; the serial vs parallel SG reduce comparison on `1x_out_o` `M=1..4` shows the exact removal of the `+5.33 us` `M=4` serial loop stall.)*

## 4. Live `180B` Verification (`Qwen3.8-Flash-Next-EXL3-2.50bpw`, `k8v4`, `65K`, `XE_GDN_SSTATE=bf16`)

### `1x B70` `[TS-MBU]` (all 48 layers, `XE_SERVE_TS_MBU_GBPS=608`, `--moe-host-gb 8`)

| Class | `L` | Launches | Weight (MB) | W2-D (us) | W3-A avg / med (us) | W3-A MBU | Delta (`ms/tok`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qsa.qkvg.exl3` | `12` | `8 -> 2` | `17.08` | `53.87` | **`41.02 / 40.35`** (`L47: 37.44`) | `68.5%` (`L47: 75.0%`) | **`-0.154`** |
| `gdn.out.exl3` | `36` | `3 -> 3` | `7.88` | `22.26` | **`21.51 / 21.32`** | `60.3%` | **`-0.027`** |
| `qsa.out.exl3` | `12` | `3 -> 3` | `7.88` | `23.92` | **`22.85 / 22.67`** | `56.7%` | **`-0.013`** |
| `gdn.qkvz.exl3` | `36` | `2` | `21.01` | `45.86` | `46.42 / 45.81` | `74.5%` | — |
| `shared.gate_up.exl3` | `48` | `2` | `1.65` | `13.73` | `12.67 / 12.58` | `21.4%` | — |
| `lm_head.exl3` | `1` | `2` | `477.28` | `844.74` | `851.87 / 847.81` | `92.1%` | — |

W3-A delta over W2-D on the targeted projections: **`-0.194 ms/tok`** (`-0.883 ms/tok` combined spine+HC+`lm_head` over `a69bb60b`).

### `1x B70` Cold CLI Shortlist Sweep (`T=1.0, P=0.95, K=20`, `n=3`, `128` tok, `30–47` Tier-3 reads/tok)

| Config | `XE_EXL3_MTP_COLS` | Draft (ms) | Verify (ms) | Accept % | Avg tok/step | Median `tok/s` | Runs (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `plain_fp32s` | — | — | — | — | `1.00` | `23.42` | `[23.42, 19.98, 24.47]` |
| `plain_bf16s` | — | — | — | — | `1.00` | `20.31` | `[24.02, 20.15, 20.31]` |
| `mtp_k2_full` | `0` (`248K`) | `2.77` | `102.89` | `80.2%` | `2.54` | `22.40` | `[21.17, 27.33, 22.40]` |
| **`mtp_k2_65k`** | **`65536`** | **`1.58`** | `90.11` | **`78.4%`** | **`2.49`** | **`26.55`** | `[23.51, 26.88, 26.55]` |
| `mtp_k2_32k` | `32768` | `1.36` | `96.51` | `65.7%` | `2.27` | `22.25` | `[22.25, 22.08, 25.48]` |
| `mtp_k3_65k` | `65536` | `2.30` | `120.87` | `62.6%` | `2.82` | `22.30` | `[22.30, 27.91, 19.36]` |
| `mtp_k3_32k` | `32768` | `1.95` | `115.48` | `62.1%` | `2.76` | `21.75` | `[19.89, 26.23, 21.75]` |

`1x B70` greedy `ndiff = 0` parity (64 tokens): `plain`, `mtp_k2_full`, `mtp_k2_65k`, `mtp_k2_32k`, `mtp_k3_65k`, and `mtp_k2_suffix` (`--suffix-draft 5`) **all `exact=True`**.

### `1x B70` Warm Server AB (`--moe-host-gb 12`, `T=1.0, P=0.95, K=20`, `n=3`, `128` tok)

| Config | VRAM Weights | Slots (Hit %) | Misses/tok | Median `tok/s` | Runs (`tok/s`) | Speedup |
|---|---:|---:|---:|---:|---|---:|
| `plain_bf16s` | `2.68 GiB` | `17,671` (`97.5%`) | `11.90` | **`49.87`** | `[49.87, 57.62, 42.45]` | `1.00x` |
| **`mtp_k2_65k`** | `3.93 GiB` | `16,727` (`96.9%`) | `10.93` | **`66.29`** | `[57.32, 82.35, 66.29]` | **`1.33x`** |
| **`mtp_k3_65k`** | `3.93 GiB` | `16,727` (`96.9%`) | `10.07` | **`83.41`** | `[83.41, 95.26, 78.24]` | **`1.67x`** *(peak `95.26`)* |

### `2x B70 --tp 2` Warm Server (`k8v4`, `65K`, `T=1.0, P=0.95, K=20`, `n=3`, `128` tok)

| Context | Config | Prefill (`tok/s`) | Median Decode (`tok/s`) | Runs (`tok/s`) | Speedup |
|---|---|---:|---:|---|---:|
| `~4K` | `plain` | **`4,253.79`** | **`76.08`** | `[76.00, 77.57, 76.08]` | `1.00x` |
| `~4K` | **`--mtp-k 2` (`32K`)** | `3,798.85` | **`103.81`** | `[103.81, 100.42, 108.99]` | **`1.36x`** |
| `~4K` | **`--mtp-k 3` (`32K`)** | `3,960.21` | **`112.73`** | `[108.43, 126.24, 112.73]` | **`1.48x`** *(peak `126.24`)* |
| `~16K` | `plain` | **`4,322.27`** | **`75.97`** | `[76.24, 75.94, 75.97]` | `1.00x` |
| `~16K` | **`--mtp-k 2` (`32K`)** | `3,785.07` | **`106.13`** | `[73.08, 109.92, 106.13]` | **`1.40x`** |
| `~16K` | **`--mtp-k 3` (`32K`)** | `4,092.25` | **`96.79`** | `[61.70, 96.79, 109.08]` | **`1.27x`** |

`2x B70 --tp 2` greedy step breakdown (64 tokens):
- `tp2_mtp_k2_32k`: `draft=1.51 ms`, `verify=16.48 ms`, `commit=0.04 ms`, `accept=84.8%`, `avg=2.62 tok/step` (**`64/64` exact vs `1x_plain`**).
- `tp2_mtp_k3_32k`: `draft=2.23 ms`, `verify=18.28 ms`, `commit=0.24 ms`, `accept=66.1%`, `avg=2.86 tok/step` (**`64/64` exact vs `1x_plain`**; exact match vs `tp2_mtp_k2_32k`).
- `tp2_plain` diverged from `1x_plain` at token 2 and `tp2_plain_nopair` diverged at token 20 (`--tp-collective-dtype int8` approximate prefill collectives).

## 5. Verification

- **Dual-SKU AOT `0 B` spill & zero-FP64 SPIR-V:** `qwen4_exl3` (`156/156`), `qwen4_exl3_decode128` (`78/78`), `qwen4_i8_tiers` (`53/53`), `qwen4_i8_tiers_decode128` (`39/39`) — `0` spills on both `bmg_g21` and `bmg_g31`; `42/42` `.spv` files `fp64_caps=0`.
- **Static & manifest gates:** `tests/audit_static.py` **`ALL STATIC STABILITY GATES PASSED!`** (19/19 gates, 0 C++ warnings, 0 privacy leaks across 767 files, G1 `1986/2056 = 96.6%` / 0 mismatches, G7 `1113` unique kernels / 0 collisions, VER-019 `602` lookups); `tests/test_kernel_manifest.py` `PASS`; `tests/test_engine_parity_matrix.py` `PASS`; `tests/test_kernel_spill_gate.py` `PASS`.
- **CPU & GPU suites:** `tests/cpu_suites.py --group cpp,py` **`209/209 passed`**; `test_qwen4_exl3_mtp_prefix_gpu` **`PASS 160 bitwise cases`**; standalone 3-part/`sk=3`/`mwg` parity harness **`DONE: fails=0`**.
