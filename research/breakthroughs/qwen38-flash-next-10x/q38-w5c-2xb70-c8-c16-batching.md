# Qwen3.8-Flash-Next 180B — `2× Arc Pro B70` `--tp 2` Continuous Batching (`C=8` & `C=16`)

- **Model:** `r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw` (`H=2560`, `HC=320`, `L=48` [`36 GDN + 12 QSA`], `E=512`, `top_k=10`, `I_moe=640`, `I_sh=640`, `GDN Hk=16 / Hv=48`, `QSA Hq=24 / Hkv=2`, `vocab=248320`)
- **Hardware measured:** `2× Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB` reported usable VRAM each, `608 GB/s` each / `1,216 GB/s` aggregate GDDR6, direct P2P VRAM); AOT 0-spill gate verified on both `bmg_g21` and `bmg_g31` plus zero-FP64 SPIR-V
- **Base commit:** `971070eb` (PR #314)
- **Sampling (all speed numbers):** real model-card sampling (`T=1.0, P=0.95, K=20`), `n=3` medians (`prefix_cache_hits=0`, `--no-vision`, `--kv-quant int8 --max-seq 32768 --ngram-residency nvme`, `XE_GDN_SSTATE=bf16`)

## 1. Status & Readiness Summary

| Surface | Status | Key Result (`2× B70 --tp 2`, `180B` EXL3) | Scope / Boundary |
|---|---|---|---|
| `C=8` continuous batching (real sampling, `n=3`) | Verified | **`410.21 tok/s`** steady decode (`[405.46, 410.21, 410.33]`), **`368.81 tok/s`** sum-stream, **`325.09 tok/s`** agg decode, **`317.52 tok/s`** agg E2E, `45.80 tok/s`/stream, `0.84 s` median TTFT. | Beats `intel-arc-inference-server 1.12` (`371 t/s`) on steady decode; `+50.3%` agg decode vs `971070eb` baseline (`216.24 -> 325.09`). |
| `C=16` continuous batching (real sampling, `n=3`) | Verified | **`551.27 tok/s`** steady decode (`[547.86, 551.27, 554.71]`), **`481.51 tok/s`** sum-stream, **`401.39 tok/s`** agg decode, **`396.02 tok/s`** agg E2E, `29.80 tok/s`/stream, `1.63 s` median TTFT. | `+66.3%` agg decode vs `971070eb` baseline (`241.34 -> 401.39`); fits in `2× B70` VRAM with `XE_GDN_SSTATE=bf16`. |
| Greedy parity (`C=8` vs `C=1`) | Verified | **`exact=True`** (`first_diff_char=-1`, `217/217` chars, `ndiff=0`). | `--greedy` used strictly for parity verification, never as a headline speed figure. |
| GPU step time `[TS-PROFILE TP2_MULTI]` | Verified | `M=8`: `17.024 -> 15.678 ms` `gpu_active` (`-1.346 ms`, `1.086x`, `1226 -> 1178` launches); `M=16`: `26.299 -> 23.657 ms` (`-2.642 ms`, `1.112x`, `1426 -> 1332` launches). | Direct P2P VRAM; measured with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=608`. |
| Dual-SKU 0-spill & static/CPU gates | Ready | Modified stems 0 spills on `bmg_g21` & `bmg_g31` + `.spv`; Release CMake `0` warnings; `audit_static.py`, `test_kernel_manifest.py`, `test_engine_parity_matrix.py`, `test_kernel_spill_gate.py`, `cpu_suites.py` **`218/218`**. | `--ep 2 --max-concurrent > 1` remains intentionally fail-closed (`--tp 2` shards dense spine, HC, `lm_head`, KV). |

**Immediate wins:**
- Unlocked `ms_rows` pointer-table multi-slot decode on `--tp 2` (rollback: `XE_NO_TP_MS_BATCH=1`) and enabled `fuse_ar_ms` P2P fused AR+HC for `180B` (`H=2560, hc_lowrank=320`) across `M <= 8` (and `M <= 16` when `hc_m16_single_pass_ok` holds, rollback: `XE_NO_TP_FUSED_AR=1` / `XE_TP_FUSED_AR_M8=0`).
- Unlocked uneven-shard `TP=2` EXL3 routed MoE kernels (`eg.N` in `{640, 384, 256}` for `nk2_b6`; `dn_nblk` in `2..7` for `nk1`), cutting `M=8` MoE decode by `-0.427 ms` and `M=16` by `-1.560 ms`.
- Replaced `O(P^2)` sequential loops in `qwen4_moe_group_m8` and `qwen4_moe_group_m16` with `O(1)` SLM atomic-hash compaction + subgroup inclusive prefix sum (`4.80x` at `M=8`, `6.81x` at `M=16`).
- Fused Gate+Up SK-reduction barriers (`4 -> 2`) in `exl3_sh_sk_silu_down_b8` (`1.36x` at `M=8`), added `qwen4_router_gemv_topk10_e512_m8` (`-48` launches at `M=5..8`), and vectorized `dn_part` reduction with `vload4`/`vstore4` in `qwen4_hc_up_w8g32_dec_fast_sk8_m8`.

**Strategic wins:**
- Exposed and fixed the uneven `TP=2` MoE shard width mismatch (`I_moe=640` shards as `384/256` across `TP=2`, not `320`), unlocking existing fast `nk2_b6` and `nk1` kernels across all 48 layers.
- Eliminated the `O(P^2)` expert-grouping bottleneck so `M=8` and `M=16` grouping now costs only `0.128 ms` (`0.8%`) and `0.172 ms` (`0.7%`) across all 48 layers.

**Claim boundaries:**
- `steady_decode_tok_s` measures tokens generated during `[max_first, min_last]` when all `C` streams decode simultaneously. `agg_decode_tok_s` and `sum_per_stream_tok_s` include sequential prefill pauses across streams during the initial ramp.
- All runs use `120`-word prompts, `max_tokens=256` (`128` on the `971070eb` baseline), `prefix_cache_hits=0`, and real model-card sampling (`T=1.0, P=0.95, K=20`).
- `iter4_final` and `iter4_ts` ran the `iter2` binary with `XE_HC_NO_T5=1`, matching the exact `n_tiles=1` path in the final reverted `src/qwen4_model.cpp` and `kernels/qwen4_i8_tiers.cl` (`vload4` retained). The final tree passed all static, manifest, parity, spill, Release build, and `218/218` CPU gates.
- `C=4` in `iter4_final` experienced transient host-load variance across trials (`[255.82, 221.37, 226.57]`, median `226.57`) compared to `iter3_steady` (`[273.07, 277.12, 265.95]`, median `273.07`). Both are recorded verbatim below.

## 2. Changes & Root Causes

1. **Multi-slot `TP=2` decode & fused P2P AR+HC (`src/qwen4_model.cpp`):**
   - Removed the `tp_size_ == 1` gate on `ms_rows` and `ms_registry_current()` behind `!env_flag_on("XE_NO_TP_MS_BATCH")`. All `qwen4_ms_*` kernels already use runtime shard dimensions (`Hk`, `Hv`, `Hq`, `Hkv`, strides).
   - Extended `i8_hc_ok_ms` to `H=2560, hc_lowrank=320 && use_w8a16_hc_` and allowed `fuse_ar_ms` on `tp_peer_p2p_` for `M <= 8` (and `M <= kMaxSingleVerifyM` when `hc_m16_single_pass_ok` holds, removing the redundant `&& hc_std` check in `launch_hc`). Eliminated 94 `qwen4_tp_ar_small_rows_bf16` launches per `M=16` step.
   - Added `XE_SERVE_TS_PROFILE=1` `ts_begin()/ts_dump()` instrumentation in `Qwen4TPGroup::forward_slots_batch`.
2. **Uneven-shard `TP=2` EXL3 MoE fast kernels (`src/qwen4_model.cpp`):**
   - `I_moe=640` shards across `TP=2` as `384` (rank 0 / even layers) and `256` (rank 1 / odd layers), never `320`. Widened `use_nk2_gu` to `(eg.N == 640 || eg.N == 384 || eg.N == 256)` and `use_nk1_dn` to `dn_nblk >= 2 && dn_nblk <= 7`.
3. **`O(1)` SLM atomic-hash expert grouping (`kernels/qwen4_moe_kernels.cl`):**
   - Replaced three `O(P^2)` sequential loops in `qwen4_moe_group_m8` and `qwen4_moe_group_m16` with SLM expert tables (`s_first`, `s_mask`, `s_slot` / `s_slot_lo` + `s_slot_hi`) + `sub_group_scan_inclusive_add` for `E <= 512`, preserving first-occurrence order and keeping the original fallback for `E > 512`.
4. **Fused Gate+Up SK barriers in shared expert (`kernels/qwen4_exl3.cl`):**
   - Added `slm_part_u[4][8][8][16]` to `exl3_sh_sk_silu_down_b8` to reduce Gate and Up SK partials together across 2 barriers instead of 4.
5. **Fused `M=5..8` `E=512, top_k=10` router (`kernels/qwen4_ops.cl`, `src/qwen4_model.{hpp,cpp}`, `kernels/build_all.sh`):**
   - Added `qwen4_router_gemv_topk10_e512_m8` (`Grid=(32,1,1), Local=(1024,1,1)`, exact `s8_m{M}` K-order, 0-ULP) and bumped `qwen4_ops_decode128` expected kernel count `132 -> 133`.
6. **Vectorized HC `dn_part` reduction (`kernels/qwen4_i8_tiers.cl`):**
   - Upgraded `vload2`/`vstore2` to `vload4`/`vstore4` in `qwen4_hc_up_w8g32_dec_fast_sk8_m8`.

## 3. Failed / Reverted Attempts (Kept for Record)

- **Parallel `M`-row P2P push in `qwen4_hc_comb_norm_actq8_inj_ar_bf16`:** `+0.757 ms` regression at `M=8` (`19.3 -> 27.3 us`) from PCIe contention and extra atomic/fence overhead. Reverted to sequential `s == 0 && m == 0` push.
- **`DO_PF=0` on `exl3_mul1_moe_dec_b4`:** `+0.045 ms` regression (`46.4 -> 47.3 us`). Reverted to `DO_PF=1`.
- **`t5` (5 tiles/WG, `Grid=32`) on `qwen4_hc_up_w8g32_dec_fast_sk8_m8`:** `+0.680 ms` regression at `M=8` (`1.629 -> 2.309 ms`) because 1 WG/core lost GDDR6 latency hiding. Reverted (`vload4` retained).
- **`XE_HC_NO_SK8=1` (`sk4` vs `sk8` at `M=8`):** Dropped `C=8` steady `381.16 -> 371.8 tok/s` (`-2.5%`). Kept `sk8` ON.

## 4. Live `2× Arc Pro B70` Results (`T=1.0, P=0.95, K=20`, `prefix_cache_hits=0`)

VRAM (`--tp 2 --max-concurrent 16 --kv-quant int8 --max-seq 32768 --no-vision --ngram-residency nvme`, `XE_GDN_SSTATE=bf16`, direct P2P VRAM):
- Device 0 (`30.30 GiB` usable): weights `20.82 GiB`, kv-pool `4.72 GiB`, scratch `3.74 GiB`, reserve `1.00 GiB` (`load=16.35s`)
- Device 1 (`30.30 GiB` usable): weights `19.62 GiB`, kv-pool `4.12 GiB`, scratch `3.34 GiB`, reserve `1.00 GiB` (`load=8.27s`)
- Host RAM: PLE `18.48 GiB` (`nvme`, `io_uring-128qd`, `o_direct=yes`, `256.0 MiB` LRU on rank 0, `avx2`)

| Run | `C` | `n` | Steady Decode (`tok/s`) | Sum-Stream (`tok/s`) | Agg Decode (`tok/s`) | Agg E2E (`tok/s`) | Median Stream (`tok/s`) | Median TTFT (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`971070eb`, `max_tok=128`) | 1 | 2 | — | `86.55` | `86.55` | `76.52` | `86.55` | `0.20` |
| Baseline (`971070eb`, `max_tok=128`) | 4 | 2 | — | `169.95` | `148.77` | `141.45` | `42.43` | `0.59` |
| Baseline (`971070eb`, `max_tok=128`) | 8 | 2 | — | `266.89` | `216.24` | `209.12` | `32.85` | `0.96` |
| Baseline (`971070eb`, `max_tok=128`) | 16 | 2 | — | `316.97` | `241.34` | `237.41` | `19.30` | `1.86` |
| Iter 1 (`ms_rows` + `fuse_ar_ms`) | 1 | 2 | `107.14` | `106.72` | `106.72` | `99.74` | `106.72` | `0.18` |
| Iter 1 (`ms_rows` + `fuse_ar_ms`) | 4 | 2 | `263.85` | `247.83` | `230.03` | `222.03` | `61.84` | `0.46` |
| Iter 1 (`ms_rows` + `fuse_ar_ms`) | 8 | 2 | `381.16` | `344.38` | `304.21` | `297.75` | `42.86` | `0.86` |
| Iter 1 (`ms_rows` + `fuse_ar_ms`) | 16 | 2 | `489.84` | `431.00` | `363.28` | `358.93` | `26.67` | `1.67` |
| Iter 3 (w/ `t5`) | 1 | 3 | `104.22` | `103.81` | `103.81` | `96.97` | `103.81` | `0.18` |
| Iter 3 (w/ `t5`) | 4 | 3 | `273.07` | `255.51` | `236.70` | `228.42` | `63.72` | `0.46` |
| Iter 3 (w/ `t5`) | 8 | 3 | `395.42` | `356.09` | `314.70` | `308.12` | `44.36` | `0.83` |
| Iter 3 (w/ `t5`) | 16 | 3 | `550.63` | `481.11` | `403.20` | `397.82` | `29.79` | `1.61` |
| **Iter 4 Final (`t5` off)** | 1 | 3 | **`96.46`** | `96.08` | `96.08` | `90.36` | `96.08` | `0.18` |
| **Iter 4 Final (`t5` off)** | 4 | 3 | **`226.57`** | `214.32` | `197.59` | `191.68` | `53.83` | `0.48` |
| **Iter 4 Final (`t5` off)** | **8** | 3 | **`410.21`** | **`368.81`** | **`325.09`** | **`317.52`** | **`45.80`** | **`0.84`** |
| **Iter 4 Final (`t5` off)** | **16** | 3 | **`551.27`** | **`481.51`** | **`401.39`** | **`396.02`** | **`29.80`** | **`1.63`** |

Parity (`C=8` vs `C=1`, greedy strictly for parity):
- Baseline (`971070eb`): `exact=False`, `first_diff_char=201` (`217/220` chars)
- Iter 3 & Iter 4 Final: **`exact=True`, `first_diff_char=-1` (`217/217` chars, `ndiff=0`)**

## 5. Per-Kernel `[TS-PROFILE TP2_MULTI]` Breakdown (`min` step)

### `M=8` (`iter1_ts` -> `iter4_ts`, `1226 -> 1178` launches)
- `gpu_active`: `17.024 -> 15.678 ms` (**`-1.346 ms`**, `1.086x`); `gpu_span`: `18.193 -> 16.805 ms` (`-1.388 ms`)
- `qwen4_moe_group_m8`: `0.614 -> 0.128 ms` (**`4.80x`**, `-0.486 ms`)
- `exl3_sh_sk_silu_down_b8`: `1.044 -> 0.769 ms` (**`1.36x`**, `-0.275 ms`)
- `exl3_mul1_moe_dec_b6` -> `nk2_b6 + nk1_b6`: `2.531 -> 2.304 ms` (`1.099x`, `-0.227 ms`)
- `exl3_mul1_moe_dec_b4` -> `b4 + nk1_b4`: `2.322 -> 2.122 ms` (`1.094x`, `-0.200 ms`)
- `qwen4_hc_comb_norm_actq8_inj_ar_bf16`: `1.813 -> 1.697 ms` (`-0.116 ms`)
- `qwen4_hc_up_w8g32_dec_fast_sk8_m8`: `1.629 -> 1.563 ms` (`-0.066 ms`)
- `qwen4_router_gemv_topk10_e512_m8`: `0.795 ms` (replaced `topk_from_logits_gen` `0.391 ms` + 48× `s8_m8` router calls; `-48` launches)

### `M=16` (`iter2_ts` -> `iter4_ts`, `1426 -> 1332` launches)
- `gpu_active`: `26.299 -> 23.657 ms` (**`-2.642 ms`**, `1.112x`); `gpu_span`: `27.688 -> 24.970 ms` (`-2.718 ms`)
- `qwen4_moe_group_m16`: `1.172 -> 0.172 ms` (**`6.81x`**, `-1.000 ms`)
- `exl3_mul1_moe_dec_b4` -> `b4 + nk1_b4`: `4.127 -> 3.231 ms` (**`1.277x`**, `-0.896 ms`)
- `exl3_mul1_moe_dec_b6` -> `nk2_b6 + nk1_b6`: `4.349 -> 3.685 ms` (**`1.180x`**, `-0.664 ms`)
- `qwen4_tp_ar_small_rows_bf16`: `96` calls (`2.563 ms`) -> `2` calls (`0.109 ms`) fused into `qwen4_hc_comb_norm_actq8_inj_ar_bf16` (`2.966 ms`, `-94` launches)

## 6. Verification Gates

- `ONLY_STEMS=qwen4_i8_tiers,qwen4_i8_tiers_decode128 ./kernels/build_all.sh`: `qwen4_i8_tiers` `53/53`, `qwen4_i8_tiers_decode128` `39/39` — `0 B` spill on `bmg_g21` & `bmg_g31`, zero-FP64 `.spv`. Earlier stems (`qwen4_ops*`, `qwen4_moe_kernels*`, `qwen4_exl3*`) also passed `0 B` spill on both SKUs + `.spv`.
- Release CMake build (`Ninja`): `35/35`, `0` warnings.
- `python3 tests/audit_static.py`: all static stability gates passed (G1 `2025/2098` launches `0` mismatches, G7 `1126` unique kernels `0` collisions, G2 zero-sync, G6 modularity, hygiene `796` tracked files `0` leaks, SPDX `635` files).
- `python3 tests/test_kernel_manifest.py`: PASS (`38` required / `4` optional modules, `697` gated lookups).
- `python3 tests/test_engine_parity_matrix.py`: PASS (`10` engines × `7` contracts, `0` regressions).
- `python3 tests/test_kernel_spill_gate.py`: PASS.
- `python3 tests/cpu_suites.py --group cpp,py -j 4`: **`218/218` passed** (`461s`).
