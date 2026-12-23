# Track Q38-W5-K: 180B QSA Prefill, QSA Sparse Verify (`M=4..16`), and HC Down Prefill

## Scope

Targets three zero-overlap bottlenecks for `Qwen3.8-Flash-Next-EXL3-2.50bpw` (`--tp 2`, `Hq=12 / Hkv=1`, `gqa=12`, `H=2560`, `hc_count=4`, `hc_lowrank=320`, `--kv-quant k8v4`) on `2x Intel Arc Pro B70` (`bmg_g31`, `32` Xe-cores, `608 GB/s` GDDR6/card):

1. **QSA `k8v4` XMX prefill (`kernels/qwen4_kv_manifold.cl`):**
   - Replaced branchy `if ((TL) >= 0)` / `if ((TK) >= 4)` K/V global loads in `ki8_vmf4` with branchless `max(t, 0)` clamped loads (INT8 K and 4-bit Manifold codebook indices are always finite), eliminating the PHI join stall blocking global-load overlap with DPAS.
   - Added **`qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g4_m16`** (`Local=256`, `16` SGs = `2 M8-halves x 4 heads x 2 D-halves`, exact `65,536 B` SLM with conflict-free `lut_slm[4096]`): achieves **2 WGs/Xe-core = 32/32 SGs (100% occupancy at 256-GRF)**, **100% active SGs**, 2x KV tile reuse across 16 Q rows, and a 1-pass FWHT-256 epilogue (`32 KiB <= 48 KiB`), paired with **`qwen4_qsa_tile16_union`** (16-bit row mask, 16 KiB SLM).
   - Default `XE_QSA_G12_PREFILL_MODE=g4_m16`; also supports `2pass` (`hb=0,8`) and `orig` (`g12`). Rollback: `XE_NO_QSA_G12_PREFILL_OPT=1`.

2. **QSA `k8v4` sparse stage 1 (`kernels/qwen4_kv_manifold.cl`, `M=1..16`):**
   - Added **`qwen4_qsa_sparse_s1_ki8_vmf4_g12_lut256`** (`Local=192`, `12` SGs, compact 1 KiB `lut256` -> `7,616 B` SLM vs `22,976 B`), eliminating the per-WG 16 KiB LUT fill on short decode/verify splits (`0-ULP` exact).
   - Added **`qwen4_qsa_sparse_s1_ki8_vmf4_g12_h2`** (`Local=96`, `6` SGs, 2 Q heads/SG, `7,616 B` SLM -> `10` WGs/core = `320` WGs/wave, `0-ULP` exact) for `M > 8`.
   - Dispatch (under `!XE_NO_QSA_G12_SPARSE_M8_OPT`): `n > 8` -> `h2` (`splits=32`), `4 <= n <= 7` -> `lut256` (`splits=64` when `splits == 32` and `d_mid_o_` fits), else `lut256` (`splits=32`). Rollback: `XE_NO_QSA_G12_SPARSE_M8_OPT=1`.

3. **HC W8G32 down prefill (`kernels/qwen4_i8_tiers.cl`, `src/qwen4_model.{hpp,cpp}`):**
   - Added **`qwen4_hc_down_w8g32_pre_m32_n160_sk2`** (`Local=320`, `SK=2`, `20 KiB` SLM, `1` barrier, exact `32` WGs = `1.00` wave at `M_sub=512, N=320`, 2x `X_bf16` reads vs 5x in `m64_n64`) and **`qwen4_hc_down_w8g32_pre_m16_n160_sk2`** (`Local=320`, `SK=2`, `10 KiB` SLM, `1` barrier, for `ms < 512`).
   - Kept `M_sub=512` (L2-hot `comb` at `36.9 us` vs `123.0 us` at `M_sub=1024`) and `qwen4_hc_up_w8g32_pre_m64` (faster than tested 1-SG 4-stream prototype at `M_sub=256, 512`). Rollback: `XE_NO_HC_PREFILL_OPT=1`.

## Standalone Microbench & Parity (`1x Arc Pro B70`, `bmg_g31`)

### QSA XMX Prefill (`Hq=12, Hkv=1, k8v4`)

| Shape | `g12` (post-bl) | `2pass` (bl) | **`3x g4_m16`** | `i8_g12` ref | Parity (`3x g4_m16` vs `g12`) |
|---|---:|---:|---:|---:|---|
| Dense `M=2048` | `1,145.7 us` *(iter-2 pre-bl: `1,478.6 us`)* | `915.3 us` (`1.25x`) | **`871.0 us`** (`1.32x` / `1.70x` vs pre-bl) | `774.7 us` | `ndiff=0/6,291,456`, `cos=1.000000000` |
| Sparse `M=8192` | `23,621.2 us` (+`u8 111.6`) | `19,134.1 us` (`1.23x`) | **`15,433.3 us`** (+`u16 74.7`, **`1.53x`**) | `17,000.0 us` | `ndiff=0/25,165,824`, `cos=1.000000000` |

### QSA Sparse Stage 1 (`Hq=12, Hkv=1, 16K ctx`, `ndiff=0/589,824` Mid_o, `0/4,608` Mid_ml for both `lut256` and `h2`)

| `M` | `orig` (`splits=32`) | `lut256` (`splits=32`) | `lut256` (`splits=64`) | `h2` (`splits=32`) | Selected |
|---:|---:|---:|---:|---:|---|
| `1` | `47.22 us` | **`44.72 us`** (`1.06x`) | `64.17 us` | `78.83 us` | `lut256_32` |
| `4` | `137.28 us` | `111.80 us` (`1.23x`) | **`70.20 us`** (`1.96x`) | `151.94 us` | `lut256_64` |
| `5` | `121.16 us` | `111.70 us` (`1.08x`) | **`57.93 us`** (`2.09x`) | `87.05 us` | `lut256_64` |
| `6` | `77.58 us` | `74.88 us` (`1.04x`) | **`61.05 us`** (`1.27x`) | `87.36 us` | `lut256_64` |
| `7` | `80.08 us` | `75.82 us` (`1.06x`) | **`61.67 us`** (`1.30x`) | `87.98 us` | `lut256_64` |
| `8` | `81.33 us` | **`76.23 us`** (`1.07x`) | `80.18 us` | `88.61 us` | `lut256_32` |
| `12` | `119.29 us` | `112.74 us` (`1.06x`) | `99.42 us` | **`93.70 us`** (`1.27x`) | `h2_32` |
| `16` | `156.73 us` | `149.66 us` (`1.05x`) | `138.01 us` | **`100.46 us`** (`1.56x`) | `h2_32` |

### HC Prefill (`H=2560, K=10240, K_lr=320`)

| `M_sub` | `comb` | `dn_m64` | **`m32_n160_sk2`** | `m16_n160_sk2` | `up_m64` | 8K HC sum |
|---:|---:|---:|---:|---:|---:|---|
| `256` | `19.1 us` | `74.9 us` | `64.0 us` (`1.17x`) | **`61.6 us`** (`1.22x`) | `38.3 us` | `4.23 -> 3.81 ms` |
| **`512`** | **`36.9 us`** | `102.8 us` | **`65.3 us`** (`1.57x`) | `120.8 us` | **`49.8 us`** | **`3.03 -> 2.43 ms` (`1.25x`)** |
| `1024` | `123.0 us` | `156.3 us` | `120.0 us` (`1.30x`) | `257.9 us` | `109.0 us` | `3.11 -> 2.82 ms` |

Parity at `M_sub=512`: `m32_n160_sk2` vs `m64_n64`: `ndiff=69/163,840`, `max_abs=0.125`, `rel_l2=0.000025`, `cos=1.000000000`; `inj_out`: `ndiff=0/2,048`.

## Live `2x Arc Pro B70 --tp 2` Results (`Qwen3.8-Flash-Next-EXL3-2.50bpw`, `k8v4`, `XE_GDN_SSTATE=bf16`)

Sampling: `T=1.0, P=0.95, K=20` (`n=3` medians, TS OFF for wall-clock; `--greedy` used strictly for parity).

| Metric | `BEFORE` (`rollback flags=1`, post-bl `g12`) | **`AFTER` (`3x g4_m16` + `m32_n160_sk2` + `lut256`)** | Delta |
|---|---:|---:|---|
| `[TS-PROFILE]` `16K` QSA XMX prefill | `375.524 ms` (`36x`) | **`303.668 ms`** (`108x`) | **`-71.856 ms` (`1.24x`)** |
| `[TS-PROFILE]` `16K` QSA tile union | `3.480 ms` (`tile8`, `24x`) | **`2.457 ms`** (`tile16`, `24x`) | **`-1.023 ms` (`1.42x`)** |
| `[TS-PROFILE]` `16K` HC down prefill | `144.325 ms` (`1568x` `m64_n64`) | **`96.672 ms`** (`1568x` `m32_n160_sk2`) | **`-47.653 ms` (`1.49x`)** |
| `[TS-PROFILE]` `16K` QSA + HC subtotal | `731.750 ms` | **`610.805 ms`** | **`-120.945 ms`** |
| `[TS-PROFILE]` `16K` total `gpu_active` | `3,854.407 ms` | **`3,728.784 ms`** | **`-125.623 ms`** |
| **Wall `16K` prefill (`n=3` med)** | `4,209.4 tok/s` (`3,892.3 ms`) | **`4,344.5 tok/s`** (`3,771.2 ms`) | **`+135.1 tok/s` (`+3.2%`)** |
| **Wall `32K` prefill (`n=3` med)** | `4,124.6 tok/s` (`7,944.4 ms`) | **`4,257.6 tok/s`** (`7,696.3 ms`) | **`+133.0 tok/s` (`+3.2%`)** |
| `[TS-PROFILE]` `M=6` (`MTP K=5`) sparse s1 | `0.919 ms` (`76.6 us/L`) + `0.060` s2 | **`0.752 ms`** (`62.7 us/L`) + `0.091` s2 | **`-0.167 ms` s1 (`-0.136 ms` net, `1.22x`)** |
| `[TS-PROFILE]` `M=8` (`MTP K=7`) sparse s1 | `0.984 ms` (`82.0 us/L`) + `0.060` s2 | **`0.928 ms`** (`77.4 us/L`) + `0.060` s2 | **`-0.056 ms` (`1.06x`)** |

*Alternate `2pass` mode (`XE_QSA_G12_PREFILL_MODE=2pass`): `306.039 ms` QSA (`16K` `4,341.4 tok/s`, `32K` `4,266.4 tok/s`).*

### Greedy Parity (`--greedy`, 64 tokens, chat prompt — parity only, never speed)

- `plain_after == plain_before`: **exact (`279/279` chars)**
- `plain_qsaonly == plain_before`: **exact (`279/279` chars)**
- `mtp5_before == plain_before`: **exact (`279/279` chars)**
- `mtp5_after == plain_before`: **exact (`279/279` chars)**
- `mtp7_before == plain_before`: **exact (`279/279` chars)**
- `mtp7_after == plain_before`: **exact (`279/279` chars)**

### Disclosure Notes

- Baseline comparison uses live re-measurement on `github-release/main` `1736f74a` with rollback flags `XE_NO_QSA_G12_PREFILL_OPT=1 XE_NO_QSA_G12_SPARSE_M8_OPT=1 XE_NO_HC_PREFILL_OPT=1` (note: `WAVE5_2XB70_FLAMEGRAPH.md` was not present in the checkout; the branchless `max(t,0)` K/V load improvement also benefits the fallback `g12` kernel vs pre-branchless `1,478.6 us` dense).
- On the raw `prompt16384.ids` completion prompt, EOS token `248044` appeared at step 0 on some seeds in `/v1/completions`, so `MTP K=5`/`K=7` verification deltas above are reported directly from live `[TS-PROFILE]` verify steps on `16K` context alongside the `6/6` exact greedy chat parity matrix.

## Verification Gates

- `ONLY_STEMS=qwen4_kv_manifold,qwen4_kv_manifold_decode128,qwen4_i8_tiers,qwen4_i8_tiers_decode128 ./kernels/build_all.sh`: **PASS**, `0` spills on `bmg_g21` & `bmg_g31` (`51/51`, `42/42`, `55/55`, `39/39`) + `Float64=0` on all 4 `.spv` files.
- Release CMake build (`xe-serve`): **PASS**, `0` warnings.
- `tests/audit_static.py`: **13/13** non-git gates PASS (`G1` `2126/2200`, `0` mismatches; `G7` `1187` unique kernels, `0` collisions; `VER-019` `632` lookups; `0` `-Wall -Wextra -Wuninitialized` warnings; `0` privacy leaks) + local `tests/add_spdx_headers.py --check` exit `0`.
- `tests/test_kernel_manifest.py`, `tests/test_engine_parity_matrix.py`, `tests/test_kernel_spill_gate.py`: **ALL PASS**.
- `tests/cpu_suites.py --group cpp,py -j 4`: **`231/231` passed** (`424s`).
