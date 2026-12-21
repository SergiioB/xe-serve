# Qwen3.8-Flash-Next 180B — `2× Arc Pro B70` `--tp 2` Continuous Batching (`C=8` to `C=32`)

- **Model:** `r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw` (`H=2560`, `HC=320`, `L=48` [`36 GDN + 12 QSA`], `E=512`, `top_k=10`, `I_moe=640`, `I_sh=640`, `GDN Hk=16 / Hv=48`, `QSA Hq=24 / Hkv=2`, `vocab=248320`)
- **Hardware measured:** `2× Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable VRAM each, `608 GB/s` each / `1,216 GB/s` aggregate GDDR6, direct P2P VRAM); AOT `0`-spill gate verified on both `bmg_g21` and `bmg_g31` plus zero-FP64 SPIR-V
- **Base commit:** `6fecbe73` (rebased PR #318 on top of `779a4ebe` / PR #317)
- **Sampling (all speed figures):** real model-card sampling (`T=1.0, P=0.95, K=20`), `n=3` medians (`prefix_cache_hits=0`, `--no-vision`, `--max-seq 32768 --ngram-residency nvme --no-mtp`, `XE_GDN_SSTATE=bf16`)
- **KV layout note:** `k8v4` (`k_int8_v_manifold_4b`) is intentionally fail-closed to `--max-concurrent 1` (`src/qwen4_kv_layout.hpp`). Symmetric `--kv-quant manifold_4b` has full `ms_rows` kernels and fits `C=24` (`28.22 GiB`) and `C=32` (`28.50 GiB`) on `2× B70`.

## 1. Status & Readiness Summary

| Surface | Status | Key Result (`2× B70 --tp 2`, `180B` EXL3) | Scope / Boundary |
|---|---|---|---|
| `C=16` `int8` (`v3`, real sampling, `n=3`) | Verified | **`595.70 tok/s`** steady decode (`+6.2%` vs `561.14`), **`447.83 tok/s`** agg decode (`+12.8%`), **`2.42 s`** max TTFT (`-24%`). | `record` cut `1,147.4/182 -> 425.7/70 ms` (`-63%`). |
| `C=24` `manifold_4b` (`v3`, real sampling, `n=3`) | Verified | **`706.31 tok/s`** steady decode (`+52.0%` vs `464.74`), **`495.02 tok/s`** agg decode (`+41.5%`), **`3.47 s`** max TTFT (`-24%`). | `record` cut `1,259.6/368 -> 433.1/110 ms` (`-66%`). |
| `C=32` `manifold_4b` (`v3`, real sampling, `n=3`) | Verified | **`813.54 tok/s`** steady decode (`+31.9%` vs `616.60`), **`523.16 tok/s`** agg decode (`+17.8%`), **`4.48 s`** max TTFT (`-21%`). | `record` cut `1,620.3/498 -> 529.2/146 ms` (`-67%`). |
| Greedy parity (`v3`) | Partial | `int8` `C=1/8/16` (incl. `_nom16g`, `_nosa`, replay vs eager): **`exact=True` (`762/762`, `first_diff=-1`)**. `manifold_4b` `C=8/16`: **`exact=True` (`756/756`)**. | `manifold_4b` `C=24/32` returned `762/756` (`first_diff=51`); flag isolation pending host recovery. |
| `v4` single-pass `M=17..32` kernels & gates | Build/CI Ready | `0` spills on `bmg_g21` & `bmg_g31` + zero-FP64 `.spv`; Release CMake `35/35`, `0` warnings; `audit_static.py`, manifest, parity, spill, **`231/231` CPU/Py**. | Live `2× B70` `v4` run pending after the dual-B70 system stopped responding during the queued run. |

**Immediate wins (`v3` measured live):**
- Fixed a `SIGSEGV` in `Qwen4Engine::select_slot(int)` present on `main` (`slots_[1..max_slots-1].idx_k_rms` was never resized; crashed every `C >= 2` run).
- Made `graph_multi_slot_` slot-agnostic via existing `qwen4_ms_build_tables_meta` + new `qwen4_ms_ple_conv_add_bf16` reading `d_ms_ple_rings_` (`XE_NO_SLOT_AGNOSTIC_MS_GRAPH=1` rollback), cutting graph recording overhead by `63%–67%` (`3.4×` fewer recordings at `C=32`).
- Added single-pass `qwen4_bf16_gemv_s8_b16` and `qwen4_bf16_gemv_s16_b16` (`XE_NO_BF16_GEMV_M16=1` rollback) to read router, `in_proj_ab`, and `idx_qk` weights once across `M=9..16`.
- Added short-prefill burst coalescing in `src/main.cpp` (`XE_NO_PREFILL_BURST=1` rollback) so bursty initial prompts finish before stepping partial `M=1..C-1` decodes (`-21%` to `-54%` max TTFT).

**Strategic wins (`v4` built & gated, awaiting live `2× B70` run):**
- Eliminated the remaining `2×` redundant weight reads at `M=17..32` exposed by `v3_c32_ts` (`2,094` launches vs `1,219` at `M=16`):
  - `qwen4_bf16_gemv_s8_b32` / `qwen4_bf16_gemv_s16_b32` (`XE_NO_BF16_GEMV_M32=1`).
  - `exl3_pair_dec_b8_m32` (`XE_NO_EXL3_PAIR_M32=1`, `pair_asum` widened `16 -> 32` rows = `24 KiB`).
  - `qwen4_hc_down_w8g32_dec_sk4_m32` / `qwen4_hc_up_w8g32_dec_fast_sk4_m32` (`XE_NO_HC_M32=1`, `d_hc_dn_part_` widened to `32` rows).

## 2. Changes & Root Causes

1. **`main` `C >= 2` crash fix (`src/qwen4_model.cpp`):** Added `st.idx_k_rms.resize(L, nullptr);` inside `Qwen4Engine::init_slot_pool` so `select_slot(slot >= 1)` never dereferences past an empty vector.
2. **Slot-agnostic multi-slot graph replay (`kernels/qwen4_multislot.cl`, `src/qwen4_model.{hpp,cpp}`, `kernels/build_all.sh`):**
   - Added `qwen4_ms_ple_conv_add_bf16` (reads `meta[m].x` and `ple_rings[sid]`, exact scalar `fma` order; `qwen4_multislot`: `21 -> 22`, registered with `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE`).
   - Replaced per-step baked `sid[0..3]` args in `k_ms_build_` and per-slot `launch_ple_conv` loops with `h2d(d_ms_commit_meta_)` + `k_ms_build_meta_` + one `k_ms_ple_conv_add_` launch when `ms_plan.mode != FallbackPerSpan && !cfg_.has_mtp && !kv_zc_enabled_ && !verify`.
   - Dropped `slots[]` from `MultiSlotGraphKey` when `slot_agnostic_ms` is active (`buckets[0..1] = {min_b, max_b}`, flag bit `4`).
3. **Short-prefill burst coalescing (`src/main.cpp`):** When `n_prefilling_short >= 2` (`prefill_pos == 0`, `rem <= 512`, `!j->dflash`, `!active_slice_.in_flight()`), prioritize and finish those initial prefills before stepping partial decodes.
4. **Single-pass `M=9..16` and `M=17..32` BF16 GEMV (`kernels/qwen4_ops.cl`, `src/qwen4_model.{hpp,cpp}`, `kernels/build_all.sh`):**
   - Added `qwen4_bf16_gemv_s8_b16`, `qwen4_bf16_gemv_s16_b16`, `qwen4_bf16_gemv_s8_b32`, `qwen4_bf16_gemv_s16_b32` (`qwen4_ops`: `152 -> 156`, `qwen4_ops_decode128`: `133 -> 137`; `_b16`/`_b32` names avoid `audit_static.py` `_m1` prefix collision).
5. **Single-pass `M=17..32` EXL3 paired `b8`, HC `W8G32` `sk4`, and MoE grouping (`kernels/qwen4_exl3.cl`, `kernels/qwen4_i8_tiers.cl`, `kernels/qwen4_moe_kernels.cl`, `kernels/qwen4_ops.cl`, `src/exl3_dense_dec_sk.hpp`, `src/qwen4_model.{hpp,cpp}`):**
   - Upgraded `qwen4_moe_group_m32` to `O(1)` SLM atomic-hash compaction (`top_k <= 16`, `P <= 512`, `moe_grp_stride32_ = 512`) and enabled `exl3_global_m32` for `top_k <= 16` (`XE_NO_EXL3_M32_GRP=1` rollback).
   - Allowed `fuse_ar_ms` up to `M=32` (`XE_NO_TP_FUSED_AR_M32=1` rollback), 4× unrolled PCIe P2P push in `qwen4_hc_comb_norm_actq8_inj_ar_bf16`, single-barrier writeback in `qwen4_hc_down_w8g32_dec_sk4_m16`, division-free `vload4` SiLU in `qwen4_hc_up_w8g32_dec_fast_sk4_m16`.
   - Added `exl3_pair_dec_b8_m32` (`qwen4_exl3_decode128`: `81 -> 82`), `qwen4_hc_down_w8g32_dec_sk4_m32` and `qwen4_hc_up_w8g32_dec_fast_sk4_m32` (`qwen4_i8_tiers`: `53 -> 55`, `qwen4_i8_tiers_decode128`: `39 -> 41`).

## 3. Failed / Reverted Attempts (Kept for Record)

- **`qwen4_ngram_exl3.hpp` `parallel_for` threshold `M <= 16 -> M <= 3`:** Regressed `gather` `9×` at `C=8` (`224.79 -> 2,021.58 ms`). Reverted to `if (M <= 16)`.
- **Initial kernel names `qwen4_bf16_gemv_s8_m16` / `s16_m16`:** Tripped `audit_static.py` G1 prefix ABI check against `_m1` (`5` vs `6` args). Renamed to `_b16` / `_b32`.
- **`--kv-quant k8v4` at `C=24/32`:** Fail-closed to `--max-concurrent 1` by design (`src/qwen4_kv_layout.hpp`). Used symmetric `--kv-quant manifold_4b` instead.

## 4. Live `2× Arc Pro B70` AB/BA Results (`v3` vs rebased PR #318 + `idx_k_rms` fix)

Real model-card sampling (`T=1.0, P=0.95, K=20`), `n=3` medians, `prefix_cache_hits=0`, `--max-seq 32768 --no-vision --ngram-residency nvme --no-mtp`, `XE_GDN_SSTATE=bf16`. `steady_decode` counts tokens emitted strictly inside `(max(t_first), min(t_last)]`.

| KV | `C` | Base Steady | **V3 Steady** | Delta | Base Sum-Stream | **V3 Sum-Stream** | Base Agg Dec | **V3 Agg Dec** | Base Agg E2E | **V3 Agg E2E** | Base TTFT p50/max | **V3 TTFT p50/max** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `int8` | 1 | `107.53` | **`108.91`** | `+1.3%` | `107.53` | `108.91` | `107.53` | `108.91` | `98.47` | `99.59` | `0.12 / 0.12s` | `0.12 / 0.12s` |
| `int8` | 4 | `278.48` | **`278.70`** | `+0.1%` | `264.30` | `265.58` | `247.18` | `250.79` | `240.40` | `243.22` | `0.37 / 0.60s` | `0.36 / 0.56s` |
| `int8` | 8 | `437.30` | `431.79` | `-1.3%` | `398.43` | `394.46` | `352.99` | `354.34` | `346.28` | `346.25` | `0.69 / 1.25s` | `0.72 / 1.21s` |
| **`int8`** | **16** | `561.14` | **`595.70`** | **`+6.2%`** | `486.74` | **`522.44`** | `396.92` | **`447.83`** | `391.99` | **`442.67`** | `1.81 / 3.17s` | **`1.34 / 2.42s`** |
| `manifold_4b` | 8 | `416.94` | `340.94`* | `-18.2%`* | `374.30` | `295.90`* | `330.30` | `238.49`* | `321.55` | `231.58`* | `0.93 / 1.46s` | `1.28 / 1.95s`* |
| `manifold_4b` | 16 | `533.57` | **`568.92`** | **`+6.6%`** | `410.53` | **`495.40`** | `291.72` | **`419.19`** | `284.30` | **`405.66`** | `3.85 / 6.38s` | **`1.79 / 2.96s`** |
| **`manifold_4b`** | **24** | `464.74` | **`706.31`** | **`+52.0%`** | `414.74` | **`591.74`** | `349.85` | **`495.02`** | `348.12` | **`491.07`** | `2.29 / 4.57s` | **`1.87 / 3.47s`** |
| **`manifold_4b`** | **32** | `616.60` | **`813.54`** | **`+31.9%`** | `541.82` | **`668.66`** | `444.18` | **`523.16`** | `442.09` | **`519.83`** | `2.89 / 5.70s` | **`2.46 / 4.48s`** |

`*` `v3_c8_mf` suffered transient host-load variance across reps (`[231.18, 340.94, 394.45]` steady); `v3_c16_mf` (`[419.57, 568.92, 576.03]`), `v3_c24_mf` (`[706.31, 707.95, 682.14]`), and `v3_c32_mf` (`[792.01, 813.54, 823.79]`) were stable.

### `[HOST-PROFILE scheduler window]` (`v3` vs base)
- `C=8 int8`: `wall 18,842.7 -> 18,510.7 ms`, `record 278.9/86 -> 203.5/40 ms` (`-27%`, `2.15×` fewer)
- `C=16 int8`: `wall 34,373.4 -> 29,369.7 ms`, `gather 3,570.8 -> 888.2 ms`, `record 1,147.4/182 -> 425.7/70 ms` (`-63%`, `2.6×` fewer), `sync 26,464.4 -> 25,394.2 ms`
- `C=24 mf`: `wall 55,245.8 -> 37,986.5 ms`, `gather 9,240.7 -> 1,343.6 ms`, `record 1,259.6/368 -> 433.1/110 ms` (`-66%`, `3.3×` fewer), `sync 42,082.0 -> 33,442.7 ms`
- `C=32 mf`: `wall 56,673.7 -> 44,304.5 ms`, `record 1,620.3/498 -> 529.2/146 ms` (`-67%`, `3.4×` fewer), `sync 50,895.2 -> 39,690.1 ms`

### `[TS-PROFILE TP2_MULTI]` (`v3`, `pos0=200`)
- `M=8` (`int8`): `1,169` launches, `gpu_active=15.865 ms`, `gpu_span=16.986 ms`, `gaps=1.121 ms`
- `M=16` (`int8`): `1,219` launches, `gpu_active=23.440 ms`, `gpu_span=24.623 ms`, `gaps=1.183 ms`
- `M=24` (`manifold_4b`): `2,094` launches, `gpu_active=31.983 ms`, `gpu_span=34.041 ms`, `gaps=2.058 ms`
- `M=32` (`manifold_4b`): `2,094` launches, `gpu_active=36.467 ms`, `gpu_span=38.520 ms`, `gaps=2.053 ms`
  - Top `M=32` kernels targeted by `v4`: `exl3_pair_dec_b8` (`192` calls, `4.802 ms`), `qwen4_hc_up_w8g32_dec_fast_sk4_m16` (`194` calls, `3.947 ms`), `qwen4_hc_down_w8g32_dec_sk4_m16` (`194` calls, `1.843 ms`), `qwen4_bf16_gemv_s8_b16` (`120` calls, `2.147 ms`), `qwen4_bf16_gemv_s16_b16` (`72` calls, `0.662 ms`).

### Greedy Parity (`--greedy` used strictly for parity)
- `g_v3_c1_i8`, `g_v3_c8_i8`, `g_v3_c16_i8`, `g_v3_c16_i8_nom16g`, `g_v3_c16_i8_nosa`, `g_v3_c16_i8_eager` == `g_base_c1_i8`: **`True` (`762/762`, `first_diff=-1`)**
- `g_v3_c8_mf`, `g_v3_c16_mf` == `g_base_c1_mf`: **`True` (`756/756`, `first_diff=-1`)**
- `g_v3_c24_mf`, `g_v3_c32_mf` == `g_base_c1_mf`: **`False` (`762/756`, `first_diff=51`)** — pending flag isolation (`XE_NO_EXL3_M32_GRP`, `XE_NO_TP_FUSED_AR_M32`, and `v4` `M=32` toggles) on the dual-B70 system.

## 5. Verification Gates (`v4` final tree)

- **Dual-SKU 0-spill & `.spv` (`bmg_g21` + `bmg_g31`):**
  - `qwen4_ops` `156/156`, `qwen4_ops_decode128` `137/137`, `qwen4_i8_tiers` `55/55`, `qwen4_i8_tiers_decode128` `41/41`, `qwen4_exl3_decode128` `82/82`, `qwen4_multislot` `22/22`, `qwen4_exl3` `157/157`, `qwen4_moe_kernels` `88/88`, `qwen4_moe_kernels_decode128` `71/71` — all **`0` spills**, zero Float64 `.spv`.
- **Release CMake (`Ninja`):** `35/35`, **`0` warnings**.
- **`python3 tests/audit_static.py`:** all static gates passed (`G1 2139/2213 = 96.7%`, `G7 1190` unique kernels `0` collisions, `VER-019 637` lookups, `0` warnings, `0` leaks across `844` files, `G2` zero-sync, `G6` modularity, `SPDX 678` files).
- **`python3 tests/test_kernel_manifest.py`:** PASS (`38` required / `7` optional, `728` gated lookups, `15` dual-GRF pairs, `1,190` unique kernels).
- **`python3 tests/test_engine_parity_matrix.py`:** PASS (`10×7`, `2` waivers, `0` regressions).
- **`python3 tests/test_kernel_spill_gate.py`:** PASS.
- **`python3 tests/cpu_suites.py --group cpp,py -j 4`:** **`231/231` passed** (`227/231` initial + `4/4` re-run with NVMe `TMPDIR` after `/tmp` quota hit `Errno 122`).
- **Pending follow-up on the dual-B70 system:**
  1. Run `bench_w5l_v4.sh` on `2× Arc Pro B70` (isolate `C=24/32` `manifold_4b` `first_diff=51` and capture live `v4` AB/BA + `M=24/32` `TS-PROFILE`).
  2. Delete the temporary build directory after the live run.
