# Q38-W5-D — 180B Speculative Drafter Investigation (`2x Arc Pro B70 --tp 2`)

## Status & Readiness Table

| Surface | Status | Measured Real-Sampling Result (`T=1.0, P=0.95, K=20`, `n=3` median) | Greedy Parity |
|---|---|---|---|
| **Full rank-0 EXL3 MTP draft vocab (`TP>=2` default `0` = `124,160` cols)** | **SHIPPED** | `4K` CLI: `103.31` -> **`126.50` (`K=5`) / `129.05` (`K=7`, peak `142.60`) tok/s** (`+24.9%`); `16K` `K=3`: **`131.87 tok/s`**; `code` `K=3`: **`165.21 tok/s`** (peak `167.53`); `4K` HTTP `serve`: `102.22` -> **`134.31 tok/s`** (`+31.4%`) | `ndiff = 0` (`531/531` chars dense; `first_diff = -1` on `4K` `K=3/K=7`) |
| **Skip redundant `argmax_s1/s2` on `TP>1` target forward** | **SHIPPED** | `4K` HTTP `serve` (`32K` controlled): `102.22` -> **`111.43 tok/s`** (`+9.0%`); `code`: `141.53` -> **`152.22 tok/s`** (`+7.6%`) | `ndiff = 0` |
| **Fused `E=512` top-10 router `qwen4_router_gemv_topk10_e512_m8` (`M=5..8`)** | **SHIPPED** | `0 B` spill (`bmg_g21` & `bmg_g31`); keeps `M=8` verify at `1,624` launches (same as `M=4`; `18.39 ms` GPU active vs `14.02 ms` `M=4`) | `ndiff = 0` (`first_diff = -1` on `4K` `K=7`) |
| **`hc_m16_ar_ok` shape guard (`H=2048, hc_lowrank=256`)** | **SHIPPED** | Fixes `M=9..15` `TP=2` abort (`Fail-closed: fused TP all-reduce needs INT8 decode HC with previous block`) on `--dflash-k 7 --suffix-draft 7`; live `code` `120.97 tok/s` | `ndiff = 0` (`531/531` chars) |
| **`Qwen3.8-Flash-Next-DFlash2` (`H=2560, L=48`, 5L drafter)** | **READY (NO CODE CHANGE)** | Runs cleanly on `2x B70 --tp 2` (rank-0 `2.18–2.32 ms/draft` and `XE_DFLASH_TP=1` `1.92–2.01 ms/draft`), but acceptance trails native MTP (`avg = 1.88–2.11` vs `2.77–4.11` on `4K`, `2.36–2.97` vs `3.23–4.11` on `code`), yielding `92.65–96.22 tok/s` (`4K`) and `120.97–121.21 tok/s` (`code`) | `ndiff = 0` (`531/531` chars) |
| **Root-fork MTP tree (`XE_MTP_TREE`, `5+2` / `4+3` / `auto`)** | **REVERTED (NOT SHIPPED)** | `4K` `auto`: `107.74 tok/s` (`-16.5%` vs linear `K=7`); `code` `auto + suffix-7`: `99.08 tok/s` (`-40.0%` vs linear `K=3`). High `d0` (`75–92%`) with full `124K` draft vocab makes branching unprofitable | Dense mismatch (chars `220`/`307`); sparse mismatch (tokens `49`/`56`) |

## Immediate Wins vs Strategic Findings

### Immediate Wins (Included in PR)
1. **Unblocking rank-0's full `124,160`-token EXL3 MTP draft shard on `TP>=2` (`src/qwen4_verify_rows.hpp`):**
   `q4_exl3_mtp_auto_cols()` previously capped `TP=2` EXL3 draft vocabulary at `32,768` cols (one quarter of the `248,320`-token vocabulary). On `Qwen3.8-Flash-Next`, `[32768, 65536)` contains almost as many ASCII and code tokens as `[0, 32768)` (`31,494` vs `31,807`), plus `28,831` in `[65536, 124160)`. Raising the `TP>=2` auto default to `0` (full rank-0 shard `124,160` cols) costs `+0.75 ms` per 3-token draft (`2.60 -> 3.37 ms`) while lifting `d0/d1/d2` from `58%/54%/47%` to `90%/78%/71%` (`avg_tok_per_step` `2.02 -> 3.02` in paired smoke; `2.22 -> 2.77` median `K=3`, `3.75–4.11` at `K=7`).
2. **Skipping dead `k_argmax_s1_`/`k_argmax_s2_` launches on `TP>1` target forward (`src/qwen4_model.cpp`):**
   When `compute_topk && tp_size_ > 1 && !use_shadow_draft`, `merge_rank_topk` reads `d_topk_val_`/`d_topk_idx_` and ignores `d_out_tok_`. Skipping both argmax stages improved controlled `32K` HTTP `serve` medians by `+9.0%` (`4K`) and `+7.6%` (`code`).
3. **Fusing `E=512` top-10 router for `M=5..8` (`kernels/qwen4_ops.cl`, `kernels/build_all.sh`):**
   `qwen4_router_gemv_topk10_e512_m8` extends the fused `M=1..4` router to `M=5..8` by looping `m0 = 0; m0 < M; m0 += 4` inside 128 GRFs (`0 B` spill on both `bmg_g21` and `bmg_g31`), keeping `M=8` verify at `1,624` launches (same as `M=4`).
4. **Fixing `M=9..15` `TP=2` abort on `180B` (`src/qwen4_model.cpp`):**
   `hc_m16_ar_ok` previously omitted `(cfg_.hidden_size == 2048 && cfg_.hc_lowrank == 256)`, so `180B` (`H=2560, hc_lowrank=320`) enabled fused TP all-reduce for `M=9..15` (such as `--dflash-k 7 --suffix-draft 7`) and threw inside `launch_hc`.

### Strategic Findings & Roofline Reality
Why `Qwen3.8-Flash-Next 180B` (`E=512, top_k=10`) on `2x B70 --tp 2` does not hit `250–380 tok/s` from MTP drafting alone:
- **`M=1` baseline (`[TS-PROFILE TP2 M=1 pos0=4805 bkt=2 ver=0]`):** `gpu_active = 10.89 ms`, `gpu_span = 12.41 ms`, `gaps = 1.52 ms`, `launches = 1,576`.
- **`M=4` verify (`[TS-PROFILE TP2 M=4 pos0=4814 bkt=2 ver=1]`):** `gpu_active = 14.02 ms`, `gpu_span = 16.16 ms`, `gaps = 2.14 ms`, `launches = 1,624` (`+3.13 ms` GPU active over `M=1`, or `~1.04 ms` per extra row).
- **`M=8` verify (`[TS-PROFILE TP2 M=8 pos0=4810 bkt=2 ver=1]`):** `gpu_active = 18.39 ms`, `gpu_span = 20.63 ms`, `gaps = 2.25 ms`, `launches = 1,624` (`+4.37 ms` GPU active over `M=4`, or `~1.09 ms` per extra row).
- **Intuition:** Out of `512` routed experts, each extra verified token activates ~`9.5` distinct experts per layer across `48` layers (~`1.54 MB` per expert per GPU at `2.50 bpw` EXL3). At `608 GB/s` GDDR6 peak bandwidth, each extra verify row adds `~1.0–1.1 ms` of pure weight reads even at high MBU. Combined with `~0.9–1.1 ms` per sequential MTP draft call, the marginal cost is `~2.0 ms/drafted token`. Reaching `250–380 tok/s` on real sampling requires a parallel drafter with acceptance matching or beating native MTP (`d0 >= 80%`) **and** lower per-row verify weight traffic (or higher hit rate on shared experts / suffix spans on repetitive code).

## Real-Sampling Results (`2x Arc Pro B70 --tp 2`, `k8v4`, `XE_GDN_SSTATE=bf16`, `T=1.0, P=0.95, K=20`)

### A. Final `n=3` CLI Matrix (`256` tokens, seeds `42/43/44`)

| Configuration | Prompt | Median `tok/s` | All Trials (`tok/s`) | `avg_tok/step` (s42/s43/s44) | `draft / verify` (ms, clean) |
|---|---|---:|---|---|---|
| `base` `--no-mtp` | `4K` (`4,805` tok) | `78.43` | `[78.49, 75.68, 78.43]` | `1.00` | — |
| `base` `--mtp-k 3` (`32K` draft) | `4K` (`4,805` tok) | `103.31` | `[103.31, 115.76, 96.43]` | `2.22 / 2.50 / 2.07` | `2.54 / 18.30` |
| `new` `--mtp-k 3` (`124K` draft) | `4K` (`4,805` tok) | `109.98`* | `[131.46, 91.01, 109.98]` | `2.77 / 2.83 / 2.60` | `3.37 / 17.48` (s42) |
| `new` `--mtp-k 5` (`124K` draft) | `4K` (`4,805` tok) | `126.50` | `[126.50, 121.67, 134.83]` | `3.15 / 3.07 / 3.36` | `5.28 / 19.41` |
| `new` `--mtp-k 7` (`124K` draft) | `4K` (`4,805` tok) | **`129.05`** | `[129.05, 142.60, 110.08]` | `3.75 / 4.11 / 2.93` | `7.21 / 21.61` |
| `new` `XE_MTP_TREE=auto` (reverted) | `4K` (`4,805` tok) | `107.74` | `[107.74, 110.59, 106.24]` | `3.15 / 3.23 / 3.07` | `6.67 / 22.27` |
| `new` `--mtp-k 3` (`124K` draft) | `16K` (`16,384` tok) | **`131.87`** | `[131.87, 131.12, 138.02]` | `2.71 / 2.71 / 2.87` | `3.37 / 16.86` |
| `new` `--mtp-k 3` (`124K` draft) | `code` (`2,397` tok) | **`165.21`** | `[165.21, 167.53, 159.43]` | `3.36 / 3.40 / 3.23` | `3.39 / 16.73` |
| `new` `--mtp-k 3 --suffix-draft 7` | `code` (`2,397` tok) | `154.32` | `[157.35, 154.32, 141.11]` | `3.36 / 3.27 / 3.04` | `2.57 / 18.36` |
| `new` `--mtp-k 7 --suffix-draft 7` | `code` (`2,397` tok) | `148.62` | `[148.39, 148.62, 153.61]` | `3.98 / 3.81 / 4.11` | `4.22–5.28 / 21.17` |

*\*Note: `new_mtp3_full_4k` trial `s43` (`91.01 tok/s`) experienced transient host CPU contention (`verify = 27.15 ms` vs clean `17.48 ms` on `s42`, `16.86 ms` at `16K`, `16.73 ms` on `code`).*

### B. Controlled HTTP `serve --max-concurrent 1` Ablation (`n=3`, `128` tok)

| Configuration | `4K` Median (`tok/s`) | `code` Median (`tok/s`) | Isolates |
|---|---:|---:|---|
| `base_mtp3_32k` | `102.22` (`[31.20, 110.76, 102.22]`) | `141.53` (`[141.53, 130.02, 148.09]`) | Baseline |
| `new_mtp3_32k` | `111.43` (`+9.0%`) | `152.22` (`+7.6%`) | `TP>1` `argmax_s1/s2` skip |
| `new_mtp3_61952` | `127.55` (`+24.8%`) | `138.53` (`peak 180.80`) | `61,952`-col draft vocab |
| `new_mtp3_full124k` | **`134.31`** (`+31.4%`) | `151.10` (`peak 174.13`) | Full rank-0 `124,160`-col draft vocab |
| `new_mtp5_61952` | `111.54` | `132.30` (`peak 207.47`) | `M=6` verify + `e512_m8` router |

### C. `Qwen3.8-Flash-Next-DFlash2` Single-Seed Ablation (`256` tok, `seed=42`)

| Configuration | Prompt | `tok/s` | `avg_tok/step` | `d0` accept | `draft / verify` (ms) |
|---|---|---:|---:|---:|---|
| `dflash2` rank-0 `K=3` (INT8) | `4K` | `96.22` | `1.88` | `47%` | `2.26 / 17.07` |
| `dflash2` rank-0 `K=7` (INT8) | `4K` | `92.65` | `2.11` | `53%` | `2.32 / 20.32` |
| `dflash2` `XE_DFLASH_TP=1` `K=7` | `4K` | `94.32` | `2.04` | `53%` | `2.01 / 19.50` |
| `dflash2` rank-0 `K=7` (`BF16`) | `4K` | `79.34` | `2.02` | `46%` | `4.99 / 20.31` |
| `dflash2` rank-0 `K=3` (INT8) | `code` | **`121.21`** | `2.36` | `69%` | `2.24 / 17.14` |
| `dflash2` rank-0 `K=7 --suffix-draft 7` | `code` | `120.97` | `2.77` | `74%` | `2.18 / 20.62` |
| `dflash2` rank-0 `K=7` (`BF16`) | `code` | `106.23` | `2.74` | `69%` | `5.02 / 20.62` |
| `dflash2` rank-0 `K=7` (`TOPK64`) | `code` | `93.44` | `2.97` | `76%` | `2.32 / 29.22` |

`DFlash-2` matches `ndiff = 0` and drafts 7 tokens in `1.92–2.32 ms` (roughly `3x` faster than 7 sequential MTP calls), confirming full `H=2560, L=48` readiness on `2x B70 --tp 2`. However, on the `2.50 bpw` EXL3 target, `dflash2` acceptance (`d0 = 46–53%` on `4K`, `65–76%` on `code`) trails native MTP with the full `124,160`-col rank-0 shard (`d0 = 75–83%` on `4K`, `86–92%` on `code`).

## Failed Experiment Retained for Record: `XE_MTP_TREE` v2

We implemented an arbitrary-topology `M <= 8` DFS root-fork tree (`5+2`, `4+3`, `auto`) using `k8v4` tree attention and a 3-checkpoint GDN state kernel, and measured it against linear MTP-K3/K5/K7 on `2x B70 --tp 2`:
- `4K` real sampling (`n=3`): `auto` averaged `107.74 tok/s` (`avg_tok/step = 3.15`, `tree = 31–36`, `alt_wins = 4–5`), **`-16.5%` slower** than linear `--mtp-k 7` (`129.05 tok/s`, `avg_tok/step = 3.75–4.11`).
- `code` real sampling: `auto --suffix-draft 7` hit `99.08 tok/s` (`avg = 3.59`), **`-40.0%` slower** than linear `--mtp-k 3` (`165.21 tok/s`, `avg = 3.36`).
- Greedy parity failed on both dense (`pos < 2051`, diff at chars `220`/`307` of `531`) and sparse (`pos >= 4805`, diff at tokens `49`/`56` of `64`).
- **Decision:** Reverted all `XE_MTP_TREE` v2 code from the PR so only `ndiff = 0`, positive-gain changes ship.

## Verification & Gates

- **0-spill kernel build (`qwen4_ops`, `qwen4_ops_decode128`):** `152/152` and `133/133` kernels compiled with `0 B` spill on both `bmg_g21` and `bmg_g31`, zero FP64 in `.spv`.
- **Static & manifest gates:** `test_kernel_manifest.py`, `test_engine_parity_matrix.py`, `test_kernel_spill_gate.py`, and full 19-gate `audit_static.py` (including Gate 13 SPDX).
- **Greedy parity (`ndiff = 0` check only, never speed headline):**
  - `d_mtp3` vs `d_plain`: exact match (`531/531` chars).
  - `d_df2_r0_k7` & `d_df2_r0_k7_s7` vs `d_plain`: exact match (`531/531` chars).
  - `4K` `greedy_mtp3_full`, `greedy_mtp7_full`, `greedy_mtp3_suf7` vs `greedy_plain`: `first_diff = -1` (`64/64` tokens).

## Claim Boundaries
- Measured on `2x Arc Pro B70` (`32 GB`, `608 GB/s` GDDR6 peak/card, direct P2P) running `Qwen3.8-Flash-Next-EXL3-2.50bpw` with `--tp 2 --kv-quant k8v4 --ngram-residency nvme` and `XE_GDN_SSTATE=bf16`.
- All speed figures use real model-card sampling (`T=1.0, P=0.95, K=20`). Greedy runs are cited strictly for `ndiff = 0` parity.
- Transient sibling CPU/GPU host contention inflated individual trials (`new_mtp3_full_4k_s43`, `df_code_r0_k7_tk64`, `df_code_tp_k7_s7`); clean uncontended `verify` timings are reported alongside all raw trial lists.
- `1x B70` EXL3 `180B` (`--tp 1`) uses a `65,536`-col draft shortlist (unchanged by this PR).
