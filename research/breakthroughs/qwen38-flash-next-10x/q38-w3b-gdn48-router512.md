# Qwen3.8-Flash-Next 180B — GDN `Hv=48` (`M=1..4`, FP32/BF16s) and Fused `E=512, top_k=10` Router

- **Model:** `r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw` (`H=2560`, `L=48` [`36 GDN + 12 QSA`], `GDN Hk=16 / Hv=48` [`Hv/Hk=3`], `E=512`, `top_k=10`)
- **Hardware measured:** Intel Arc Pro B70 (`bmg_g31`, `30.30 GiB` reported VRAM, `608 GB/s` peak GDDR6); AOT 0-spill gate verified on both `bmg_g21` and `bmg_g31` plus zero-FP64 SPIR-V
- **Base commit:** `fd91e22f` (`origin/main` including PR #272, #275, #278, #281, #284, #286)

## 1. Status & Readiness Summary

| Surface | Status | Key Result (`bmg_g31`, `608 GB/s`) | Scope / Boundary |
|---|---|---|---|
| Fused 1-launch `E=512, top_k=10` router (`qwen4_router_gemv_topk10_e512_m{1,4}`) | Ready | Cold `M=1`: `14.32 -> 9.89 us` (**`1.45x`**, `43.7%` wall MBU); `M=2..4`: **`1.35-1.42x`**. Live `[TS-MBU]` (`L=48`): `lch 2 -> 1`, `15.18 -> 11.65 us` (**`1.304x`**, **`-0.170 ms/tok`**, `28.4% -> 37.1%` MBU). | `0-ULP` bit-exact (`lg/id/w/sh bad=0, cnt=0`) incl. ties and `-0.0/+0.0`. Cuts **`48` launches/tok**. Rollback: `XE_NO_ROUTER_E512_FUSE=1`. |
| Fused `M=1..4` GDN core (`qwen4_gdn_core_m4{,_bf16s}`) | Ready | Cold `M=1..4` vs unfused: FP32 **`1.14-1.20x`** (`17.38 us` / `64.2%` at `M=1`), BF16s **`1.16-1.31x`** (`10.94 us` / `54.7%` at `M=1`). `8,736 B` SLM vs `17,408 B` in `core_m8`. | `0-ULP` (`ybad=0, max_ulp=0, S_bad=0`) across all `M=1..4` FP32 & BF16s. `M=1` `!save_flag` keeps `qwen4_gdn_decode_core_m1`. Rollback: `XE_NO_GDN_CORE_M4=1`. |
| `wy_recur_v2` hardware BF16 pack (`intel_convert_bfloat168_as_ushort8`) | Ready | Bit-identical vs scalar `f32_to_bf16`. AB/BA `M=16384, sub=256, Hv=48`: FP32 `6.043 -> 6.012 ms` (`1.005x`), BF16s `6.758 -> 6.771 ms` (`0.998x`). | Neutral cleanup replacing 16 scalar shifts/ors; `sub_cfg=256` retained (faster than `sub=128`). |
| `PLE` projections (`H=2560, 16x160`) | Untouched | `M=1`: `ple_key` `91.08 us` (**`94.7%` MBU**), `ple_val` `24.72 us` (**`87.2%` MBU**); `M=4`: `93.92 us` (`91.8%`), `25.47 us` (`84.6%`). | Already well above the 80% MBU target. |
| Live `1x B70` AB/BA (real sampling `T=1.0, P=0.95, K=20`, `n=3`) | Verified (plain) | `plain_fp32`: `50.28 -> 51.86 tok/s` (**`+3.14%`**, `greedy_exact=True`); `plain_bf16s`: `53.57 -> 54.55 tok/s` (**`+1.83%`**, `greedy_exact=True`, exact matched `4,303` Tier-3 reads). Combined `FP32 base -> BF16s opt`: **`+8.49%`** (`+37` MoE slots / `+54 MiB` freed). | Live `--mtp-k 2` remains blocked upstream (fail-closed `index_qk_proj` missing from `quantization_config.json`). |
| Dual-SKU 0-spill & static/CPU gates | Ready | `qwen4_ops` `147/147` (`5675 KiB`), `qwen4_ops_decode128` `127/127` (`4640 KiB`) — `0 B` spill on `bmg_g21` & `bmg_g31`, `fp64_caps=0`. `209/209` `cpu_suites.py --group cpp,py`, `audit_static.py` all gates pass. | `test_kernel_manifest.py`, `test_engine_parity_matrix.py`, `test_kernel_spill_gate.py` all pass. |

**Immediate wins:**
- Replaced the 2-launch `E=512, top_k=10` router + generic top-k fallback with a single `128-GRF`, zero-barrier, zero-SLM fused kernel (`48` fewer launches/tok, `-0.170 ms/tok` live `[TS-MBU]`).
- Added `qwen4_gdn_core_m4{,_bf16s}` (FP32 and BF16 S-state) for `M=1..4` verify and `save_flag` decode paths: precomputes normalized `q/k` + `decay/beta` in parallel while `S_state` reads are in flight (zero `exp/log/rsqrt` inside the sequential recurrence loop) and halves SLM footprint (`8,736 B` vs `17,408 B`).

**Strategic wins:**
- Characterized the `bmg_g31` router atomic serialization ceiling (`~2.5 us` inter-launch HW barrier + `~0.03-0.04 us/WG` atomic), proving why wall MBU on a `2.63 MB` (`4.32 us` ideal) router with a global barrier tops out around `~44%` cold / `~37%` live even when the underlying `gemv_w128` hits `~96%` MBU.
- Characterized the `Hv=48` GDN streaming ceiling (`48x512` vs `192x128` within `0.02 us`), confirming `48 % 32` wave-tail imbalance is negligible.

**Claim boundaries:**
- Live E2E runs are **`1x B70`** offloaded (`--moe-cache-slots auto --moe-host-gb 16 --kv-quant k8v4 --ngram-residency nvme`, `17,846` FP32 / `17,883` BF16s MoE cache slots).
- The live AB/BA server runs reused pre-PR #286 `qwen4_exl3` stems alongside the new `qwen4_ops{,_decode128}` stems (`gdn.qkvz.exl3` shows `lch=4` identically in both `base` and `opt`), keeping the comparison strictly apples-to-apples for this change.
- `--greedy` (`temp=0`) is used **strictly** for `ndiff = 0` parity verification, never as a headline speed figure.
- `gdn_core` is a recurrent state kernel and does not currently emit a `[TS-MBU]` projection range line; its `1.14-1.31x` gain is measured in `test_qwen38_kernels_gpu` (`w3b`).
- `ts_bf16s_base` was skipped after a transient sibling host RAM spike left `10.99 GiB` `MemAvailable` (triggering fail-closed `--moe-host-gb 16.00`); `plain_bf16s` live AB/BA and `ts_fp32` `[TS-MBU]` completed cleanly.

## 2. Changes & Root Causes

1. **Fused 1-launch `E=512, top_k=10` Router (`kernels/qwen4_ops.cl`, `src/qwen4_model.{hpp,cpp}`):**
   - *Problem:* `Qwen4-35B` (`E=256, top_k=8`) uses a fused 1-launch router, while `180B` (`E=512, top_k=10, H=2560`) fell back to `launch_bf16_linear` + `qwen4_router_topk_from_logits_gen` (`96` launches/tok across 48 layers), running `exp()` on all 512 logits with 10 barriers and 256 threads.
   - *Fix:* Under `#ifdef QWEN4_OPS_DECODE128_ONLY`, added `q4o_bf16_sort_key`, `q4o_sort_key_to_bf16`, `q4o_r512_topk10_fast_1sg` (alignment-safe coalesced `row[j*16+lane]` read for odd `M*513` BF16 pitches; packs `(bf16_sort_key << 16) | (511 - idx)` so a single `sub_group_reduce_max` yields exact value-max + lowest-index tie-break including `-0.0 == +0.0`, then evaluates `exp()` only on the 10 winners; 0 barriers, 0 SLM).
   - `qwen4_router_gemv_topk10_e512_m1`: `Grid=(64,1,1), Local=(512,1,1)` (4 row-groups × 2 rows/group = 8 rows/WG, shared-gate row `512` folded into `wg==0, r_loc==0`, exact `s8_m1` K-order).
   - `qwen4_router_gemv_topk10_e512_m4`: `Grid=(32,1,1), Local=(1024,1,1)` (1.0 exact wave on 32-core B70, 8 row-groups × 2 rows/group = 16 rows/WG, parallel `sg < M` top-10 selection for `1 <= M <= 4`).
   - Wired in `launch_moe` behind `!env_flag_on("XE_NO_ROUTER_E512_FUSE")`, `!disable_router_fuse`, `!disable_bf16_fast_r`, `E==512 && top_k==10`, `(H & 127)==0 && H>=1024 && H<=8192`. Preserves `k_moe_group_m*` when `will_group`.
2. **Fused `M=1..4` GDN Core (`kernels/qwen4_ops.cl`, `src/qwen4_model.{hpp,cpp}`):**
   - *Problem:* `M=2..4` verify and `M=1` `save_flag` paths either ran unfused kernels or fell back to `qwen4_gdn_core_m8` (`17,408 B` SLM).
   - *Fix:* Added `qwen4_gdn_core_m4` and `qwen4_gdn_core_m4_bf16s` (`Grid=(Hv,1,1), Local=(512,1,1)`, `8,736 B` SLM) under `#ifdef QWEN4_OPS_DECODE128_ONLY`. Precomputes normalized `q/k` + `decay/beta` in parallel across `sg 0..11` while `S_state` reads are in flight (zero `exp/log/rsqrt` inside the sequential `S` loop), hoists `a_exp = exp(A_log[hv])` and final `S_state` writebacks ahead of the last token's `o0..o3` dot products, and matches exact Phase 4 reduction order for `0-ULP` parity. Supports `raw_save`, `ab_save`, and `signs`.
   - Wired in `launch_gdn` for `M=1..4` (keeping `qwen4_gdn_decode_core_m1` for `M==1 && !save_flag` and excluding `tree_verify_active_ && is_verify && M==4`), behind `!env_flag_on("XE_NO_GDN_CORE_M4")`.
3. **WY Hardware BF16 Pack (`kernels/qwen4_ops.cl`):**
   - Replaced 16 scalar `f32_to_bf16` shifts/ors inside `DEFINE_GDN_WY_RECUR_V2` with `as_uint4(intel_convert_bfloat168_as_ushort8(...))` matching `qwen4_gdn_wy_recur_c64`.
4. **Build Manifest & GPU Test Suite (`kernels/build_all.sh`, `tests/test_qwen38_kernels_gpu.cpp`):**
   - Bumped `qwen4_ops_decode128` expected kernel count `123 -> 127` and added `"qwen4_gdn_core_m4"` to `dec_prefixes` (`"qwen4_router_"` covers the two new routers).
   - Added `test_w3b_gdn48_router512()` (`mode == "w3b"`) covering router/GDN conformance (`0-ULP`), cold microbenchmarks, and `sub=128` vs `sub=256` WY timings.

## 3. Diagnostic Laws & Failed Attempts (Kept for Record)

- **Router atomic serialization law (`bmg_g31`):**
  - Empty atomic launch: `64 WGs = 4.90 us`, `128 WGs = 6.55 us`, `256 WGs = 9.86 us` (~`2.5 us` inter-launch HW barrier + ~`0.03-0.04 us/WG` atomic).
  - `gemv_w128` without atomics: **`6.99 us`** (`61.8%` wall MBU; ~`4.49 us` true kernel time ≈ `~96%` MBU on `2.627 MB`).
  - `topk10_gen` (256T, 10 barriers, 512 `exp`): `7.66-8.49 us`. `topk10_1sg` (16T): `5.81-5.84 us`. `topk10_fast_1sg` (16T, `bf16_sort_key`, 10 `exp`): **`3.49 us`** (`M=1`) / **`3.58 us`** (`M=4`).
  - **Bug fixed during prototyping:** `intel_sub_group_block_read_us8(row + ...)` caused `ids=527/2000` bad on odd `m` rows because `m * 513 * 2` is only 2B-aligned; switching to coalesced `row[j * 16 + lane]` eliminated every mismatch (`bad=0`).
- **GDN streaming ceiling (`bmg_g31`, `Hv=48`):**
  - `stream_s32`: `48x512 = 13.19 us` (`78.4%`) vs `192x128 = 13.21 us` (`78.3%`).
  - `stream_s16`: `48x512 = 6.86 us` (`75.5%`) vs `192x128 = 6.87 us` (`75.3%`).
  - `48 % 32` wave-tail imbalance costs `~0.02 us` (negligible).
- **Failed attempt 1 — `vblk=2/4` split GDN:** Adding `atomic_fetch_add` + 2× `CLK_GLOBAL_MEM_FENCE` + duplicated `in_proj_ab`/`conv_q/k` + `o_tmp` round-trip made `vb2`/`vb4` slower than single-WG `48x512` (abandoned).
- **Failed attempt 2 — Hoisting `S_state` reads to line 1 of `core_m4`:** Keeping `s0..s3` (`32 GRFs`) live across Phase 1a `acc[4]` loop reduced occupancy (`m4_opt` `20.42 us` vs `core_m8` `19.01 us` at `M=2`, `18.23 us` vs `16.92 us` at `M=4 BF16s`). Moving `S_state` loads after the Phase 1b barrier while overlapping `q/k/dec/bet` precompute won cleanly.
- **Failed attempt 3 — `gdn_m1_opt` / `gdn_m4_pre` 1-ULP diffs:** Changing Phase 4 reduction (`fma(ov,ov,sq_sg)`) or omitting hoisted `a_exp = exp(A_log[hv])` produced `ybad=1..5`. Keeping `qwen4_gdn_decode_core_m1` intact and restoring exact `a_exp` + Phase 4 order achieved `ybad=0, max_ulp=0`.
- **Failed attempt 4 — `sub_cfg=128` at `Hv=48`:** Tested `sub=128` vs `sub=256` after hw-BF16-pack: `sub=256` won on BF16s (`6.55 ms` vs `7.16 ms` at `M=16384`) and tied FP32 (`6.08 ms` vs `6.10 ms`). Reverted `sub_cfg` back to `((Hv <= 16) ? 1024 : 256)`.

## 4. Cold-GDDR6 Microbenchmarks (`bmg_g31`, `608 GB/s`)

### Fused Router `E=512, top_k=10, H=2560` (`W=2.627 MB`, `ideal=4.32 us`)

| `M` | Unfused (us) | Unfused MBU | Fused (us) | Fused MBU | Speedup | Parity (`lg/id/w/sh/cnt`) |
|---:|---:|---:|---:|---:|---:|---|
| 1 | `14.32` | `30.2%` | **`9.89`** | `43.7%` | **`1.45x`** | `bad=0` |
| 2 | `14.52` | `29.7%` | **`10.75`** | `40.2%` | **`1.35x`** | `bad=0` |
| 3 | `15.66` | `27.6%` | **`11.04`** | `39.1%` | **`1.42x`** | `bad=0` |
| 4 | `15.80` | `27.3%` | **`11.24`** | `38.4%` | **`1.41x`** | `bad=0` |

### GDN Core `M=1..4` (`Hv=48, Hk=16, H=2560`, FP32 & BF16s)

| `M` | State | Unfused (us) | `core_m4` (us) | MBU | Speedup | Parity |
|---:|---|---:|---:|---:|---:|---|
| 1 | FP32 | `20.83` | **`17.38`** | `64.2%` | **`1.20x`** | `ybad=0 max_ulp=0 S_bad=0` |
| 1 | BF16s | `14.31` | **`10.94`** | `54.7%` | **`1.31x`** | `ybad=0 max_ulp=0 S_bad=0` |
| 2 | FP32 | `22.17` | **`18.56`** | `60.1%` | **`1.19x`** | `ybad=0 max_ulp=0 S_bad=0` |
| 2 | BF16s | `15.67` | **`12.33`** | `48.5%` | **`1.27x`** | `ybad=0 max_ulp=0 S_bad=0` |
| 3 | FP32 | `23.04` | **`19.79`** | `56.4%` | **`1.16x`** | `ybad=0 max_ulp=0 S_bad=0` |
| 3 | BF16s | `16.57` | **`13.80`** | `43.3%` | **`1.20x`** | `ybad=0 max_ulp=0 S_bad=0` |
| 4 | FP32 | `24.05` | **`21.10`** | `52.9%` | **`1.14x`** | `ybad=0 max_ulp=0 S_bad=0` |
| 4 | BF16s | `17.85` | **`15.38`** | `38.9%` | **`1.16x`** | `ybad=0 max_ulp=0 S_bad=0` |

### GDN WY `Hv=48` (`sub=128` vs `sub=256`, and `wy_recur_v2` AB/BA)

- `M=4096`: `sub=128` FP32 `1.53 ms` (`36L=55.0 ms`) / BF16s `1.80 ms` (`64.6 ms`); `sub=256` FP32 **`1.52 ms`** (`54.8 ms`) / BF16s **`1.64 ms`** (`58.9 ms`).
- `M=16384`: `sub=128` FP32 `6.10 ms` (`36L=219.5 ms`) / BF16s `7.16 ms`; `sub=256` FP32 **`6.08 ms`** (`218.8 ms`) / BF16s **`6.55 ms`** (`235.9 ms`).
- Interleaved AB/BA `wy_recur_v2` (`M=16384, sub=256, Hv=48`, hw-BF16-pack vs prior scalar `f32_to_bf16`):
  - `wy_recur_v2_fp32`: `old=6.043 ms [6.043, 6.042]` -> `new=6.012 ms [6.012, 6.012]` (`1.005x`, `36L: 217.5 -> 216.4 ms`).
  - `wy_recur_v2_bf16s`: `old=6.758 ms [6.755, 6.762]` -> `new=6.771 ms [6.769, 6.772]` (`0.998x`, `36L: 243.3 -> 243.7 ms`).

### `PLE` Baseline (`P=2560`, `key=10240x2560`, `val=2560x2560`)

- `M=1`: `ple_key=91.08 us` (`94.7%` MBU) | `ple_val=24.72 us` (`87.2%` MBU).
- `M=4`: `ple_key=93.92 us` (`91.8%` MBU) | `ple_val=25.47 us` (`84.6%` MBU).

## 5. Live `1x B70` Verification (`Qwen3.8-Flash-Next-EXL3-2.50bpw`)

### `[TS-MBU]` Before vs After (`FP32` S-state, `XE_SERVE_TS_MBU_GBPS=608`, `31` decode tok)

Both runs matched identically: **`hit 91.8% (13667/14880, 39.13 misses/token)`**, `prefill: 48 chunks 314 waves`, `H2D 12.96 GiB`.

| Class | `L` | Launches | Weight (MB) | Base (us) | Opt (us) | MBU Base -> Opt | Speedup | Delta (`ms/tok`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`router_topk.bf16`** | **`48`** | **`2 -> 1`** | **`2.63`** | **`15.18`** | **`11.65`** | **`28.4% -> 37.1%`** | **`1.304x`** | **`-0.170`** |
| `gdn.qkvz.exl3` *(pre-#286 stem)* | `36` | `4 -> 4` | `21.01` | `55.02` | `55.43` | `62.8% -> 62.4%` | `0.992x` | `+0.015` |
| `gdn.out.exl3` | `36` | `3 -> 3` | `7.88` | `22.88` | `23.09` | `56.7% -> 56.1%` | `0.991x` | `+0.007` |
| `attn.hc.down.8g32` | `48` | `1 -> 1` | `3.48` | `8.53` | `8.53` | `67.2% -> 67.2%` | `1.000x` | `0.000` |
| `attn.hc.up.8g32` | `48` | `1 -> 1` | `3.48` | `10.09` | `10.09` | `56.8% -> 56.8%` | `1.000x` | `0.000` |
| `mlp.hc.down.8g32` | `48` | `1 -> 1` | `3.48` | `8.53` | `8.53` | `67.2% -> 67.2%` | `1.000x` | `0.000` |
| `mlp.hc.up.8g32` | `48` | `1 -> 1` | `3.48` | `10.09` | `10.30` | `56.8% -> 55.6%` | `0.980x` | `+0.010` |
| `moe.gate_up` | `48` | `2 -> 2` | `12.42` | `37.80` | `37.60` | `38.9% -> 38.7%` | `1.006x` | `-0.010` |
| `moe.down` | `48` | `2 -> 2` | `6.21` | `23.09` | `23.19` | `32.9% -> 33.1%` | `0.996x` | `+0.005` |
| `qsa.index_qk.bf16` | `12` | `1 -> 1` | `3.28` | `8.84` | `8.84` | `61.0% -> 61.0%` | `1.000x` | `0.000` |
| `qsa.out.exl3` | `12` | `3 -> 3` | `7.88` | `24.13` | `24.23` | `53.7% -> 53.5%` | `0.996x` | `+0.001` |
| `qsa.qkvg.exl3` | `12` | `8 -> 8` | `17.08` | `53.46` | `54.29` | `52.6% -> 51.8%` | `0.985x` | `+0.010` |
| `shared.gate_up.exl3` *(pre-#286 stem)* | `48` | `6 -> 6` | `1.65` | `16.85` | `16.95` | `16.1% -> 16.0%` | `0.994x` | `+0.005` |
| `shared.down.exl3` | `48` | `2 -> 2` | `0.83` | `7.18` | `7.18` | `18.9% -> 18.9%` | `1.000x` | `0.000` |
| `lm_head.exl3` | `1` | `2 -> 2` | `477.28` | `834.60` | `838.71` | `94.1% -> 93.6%` | `0.995x` | `+0.004` |

`moe-cache` `route` wait also moved `292.2 -> 274.1 ms` (`stage 6377.1 -> 5712.4 ms`).

### Real-Sampling Server AB/BA (`T=1.0, P=0.95, K=20`, `n=3`, `96` tok, `--moe-cache-slots auto --moe-host-gb 16 --kv-quant k8v4 --ngram-residency nvme`)

| Mode | Slots / VRAM | Tier-3 Decode Reads (Base vs Opt) | Base Median (`tok/s`) | Opt Median (`tok/s`) | Delta | Greedy Parity |
|---|---|---|---:|---:|---:|---|
| `plain_fp32` | `17,846` (`25.64 GiB`) | `4,454` (`3,094 ms`) vs `4,503` (`3,072 ms`) | `50.28` `[50.28, 57.58, 49.68]` | **`51.86`** `[51.86, 58.75, 46.82]` | **`+3.14%`** | `exact=True` |
| `plain_bf16s` (`XE_GDN_SSTATE=bf16`) | **`17,883`** (`25.69 GiB`, **`+37` slots**) | **`4,303`** (`2,943 ms`) vs **`4,303`** (`2,959 ms`) | `53.57` `[53.57, 59.63, 52.01]` | **`54.55`** `[52.31, 57.97, 54.55]` | **`+1.83%`** | `exact=True` |

Combined `plain_fp32` base -> `plain_bf16s` opt: `50.28 -> 54.55 tok/s` (**`+8.49%`**), with `XE_GDN_SSTATE=bf16` freeing **`+37` MoE cache slots (`+54 MiB` VRAM)**.

## 6. Upstream Blocker: `--mtp-k 2` Missing `mtp.*` Metadata

Running `xe-serve serve --mtp-k 2` on `r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw` exits fail-closed:

```text
[Qwen4-MTP] EXL3 draft vocabulary 65536 of 248320 (tp_size=1), target unchanged
Error: Fail-closed: EXL3 aux tensor 'mtp.layers.0.self_attn.indexer.index_qk_proj' missing from quantization_config.json
```

PR #284 resolved the earlier mixed-bitrate `mtp.fc_embedding` check, exposing the missing `index_qk_proj` entry in the checkpoint's `quantization_config.json`. Fail-closed validation is preserved intact.

## 7. Verification

### Dual-SKU AOT 0-Spill & Zero-FP64 SPIR-V (`ONLY_STEMS=qwen4_ops,qwen4_ops_decode128 ./build_all.sh`)

| Module | `bmg_g21` | `bmg_g31` | Size (KiB) | `.spv` (KiB) | `fp64_caps` |
|---|---|---|---:|---:|---:|
| `qwen4_ops` | `147/147` 0 spills | `147/147` 0 spills | `5675` | `2403` | `0` |
| `qwen4_ops_decode128` | `127/127` 0 spills | `127/127` 0 spills | `4640` | `2090` | `0` |

### Tests & Static Gates

- GPU conformance & microbench (`test_qwen38_kernels_gpu ... 1 w3b`): **`13 checks passed, 0 failed`**, `SYNTAX_OK_0_WARN` (`-Wall -Wextra -Wuninitialized`).
- `python3 tests/cpu_suites.py --group cpp,py`: **`209/209 passed in 331s`** (note: excluded `test_prefill_track2_cpu` pre-existing clang warning unchanged).
- `tests/audit_static.py`: all gates passed (`G1 1990/2060 = 96.6%` / 0 mismatches, Qwen3.8 GPU harness ABI `48/0`, `G7 1116` unique / 0 collisions, `VER-019 606` covered, C++ `-Wall -Wextra -Wuninitialized` 0 warnings, privacy 0 leaks, DMA h2d 0, G2 0 syncs, G6 194 headers, CI wiring `219/58/281`, SPDX `613` tracked source files).
- `python3 tests/test_kernel_manifest.py`: **PASS** (`38 required and 4 optional modules listed, 686 gated kernel lookups covered, 15 dual-GRF pairs pruned, 1116 unique __kernel symbols (0 collisions)`).
- `python3 tests/test_engine_parity_matrix.py`: **PASS** (`10 engines x 7 contracts, 2 explicit waiver(s), 0 regressions`).
- `python3 tests/test_kernel_spill_gate.py`: **PASS** (`ALL 0-SPILL GATE CHECKS PASSED!`).

## 8. Follow-Ups

1. Fix upstream `quantization_config.json` metadata / per-tensor loader for `mtp.layers.0.self_attn.indexer.index_qk_proj` so live `--mtp-k 2` verify exercises `qwen4_router_gemv_topk10_e512_m4` and `qwen4_gdn_core_m4{,_bf16s}` end-to-end.
2. Add `[TS-MBU]` range emission for GDN recurrent core (`gdn_core`) to observe FP32 vs BF16s live latency directly in `[TS-MBU]` tables.
3. Re-measure live `1x B70` combined with PR #286 `qwen4_exl3` stems and `ts_bf16s` once host RAM headroom permits.
