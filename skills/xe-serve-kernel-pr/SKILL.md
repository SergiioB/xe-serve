---
name: xe-serve-kernel-pr
description: Write, modify, or benchmark OpenCL C kernels in kernels/*.cl — Battlemage GRF/ALU laws, -D*_DECODE128_ONLY lean twins, 0-spill .ze_info gates, ONLY_STEMS scratch builds, AB/BA benchmarking, and differential parity.
---

# xe-serve kernel PR recipe

> **Jump:** §1 Measure step share · §2 Xe2 microarchitecture laws · §3 Lean `_decode128` & manifest gates · §4 Reusable Xe2 patterns · §5 `ONLY_STEMS` & AB/BA · §6 Correctness

Pair with `xe-serve-xe2-xmx-playbooks` (levers & dead ends), `xe-serve-contracts` (pre-merge gates), and `xe-serve-catch-up` (when rebasing/modernizing stale kernel PRs).

## 1. Measure real step-time share first

1. Capture a baseline on the exact model, quant, context depth, concurrency, drafter, and **real model-card sampling** (never `--greedy` for speed).
2. Attribute GPU kernel time & `% MBU` with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (`src/ts_mbu.hpp`) and host phases with `XE_SERVE_HOST_PROFILE=1`. TS profiling disables graph replay — measure production wall time separately with TS OFF (never use `XE_SERVE_PROFILE=1`, which injects forced `sync()` barriers).
3. Compute FLOPs/bytes before coding (`python3 skills/xe-serve-kernel-pr/scripts/qwen4_flops_bytes.py <dir>/config.json --mode prefill|decode ...`; test `tests/test_qwen4_flops_bytes.py`) and state the Amdahl ceiling `step_ms_without_kernel / step_ms_total`.

## 2. Battlemage Xe2 microarchitecture & ABI laws

| Law | Numbers & hard rule |
|---|---|
| **XMX DPAS peaks (B70)** | **`183.5 TFLOPS` BF16** (`K=16`) · **`367 TOPS` INT8 / W4A8** (`K=32`, `i8×u8` zero-bias) · **`734 TOPS` `INT4×INT4`** (`K=64`, opt-in dense `M >= 453` GDDR6 / `M >= 64` L2 break-even). |
| **GRF occupancy (Little's Law)** | **`128-GRF`** (`*_decode128`) = **`2,048` threads/Xe-core** (`M <= 16` decode/verify latency hiding). **`256-GRF`** = **`1,024` threads/Xe-core** (tall prefill GEMM/attention tiles). Pareto-filter per kernel via `[TS-PROFILE]`. |
| **Decode `ALU1` budget** | **Pro B60** (`bmg_g21`, `20 Xe @ 2.40 GHz`, `456 GB/s`) allows `3.37` pin / `3.92` sustained `ALU1` ops/wt at `2.0 bpw` (B70: `4.72`/`5.46`). Use `ushort` (`16×32`) `mul`, 1-cycle `dp4a` (`dot_acc_sat`), zero SLM LUTs; on `256-GRF` INT8 XMX prefer `128M×16N/SG` (`4.00 ops/wt` budget) over `64M×32N/SG`. |
| **IGC compiler traps** | Gate 18 bans non-uniform `uchar4` `dot_acc_sat`; **Gate 19 bans `(private ushort*)&vec` / OpenCL vector arguments on `intel_sub_group_2d_block_{write,read}*`** (`libigc2 2.28.4 / ze_info 1.73` silently miscompiles vector-pointer layout at `M >= 32` into `[0, 0, ...]` / NaN — always pass scalar `ushort arr[8]`!); never read one base pointer through mixed-width casts (`ushort*` + `uchar*`) in one function; add `__attribute__((opencl_unroll_hint(1)))` on tight `256-GRF` loops across IGC upgrades. |
| **Shared header & exactness** | Put shared helpers in `kernels/xe2_common.h` (`xe2_f32_to_bf16_rne`, `xe2_fwht128_sg16`, `xe2_dpas_s4_s4_8x8_k64`; hashed by `install.sh`). Keep subgroup size, signature, and reduction order fixed (`NemotronH` `add_rmsnorm_bf16` sum order; `-cl-fp32-correctly-rounded-divide-sqrt` on fused TP INT8 quant; 64-bit `((long)c_hi << 8) + (long)c_lo` above `K > 1024`). |

## 3. Lean `-D<MOD>_DECODE128_ONLY` twins & dynamic manifest

Source of truth: **`install.sh` (`KERNEL_STEMS` / `OPTIONAL_KERNEL_STEMS`)** (`37` required + `3` optional modules = `111` required / `120` total files in `v0.17.0`+), synced with `src/hardware_doctor.hpp` and `kernels/build_all.sh`:

- **Fail-closed `0 B` spill & `.ze_info` gate:** `kernels/build_all.sh` `parse_stats()` enforces exact kernel counts, `0 B` spill on both `bmg_g21` and `bmg_g31`, and `.ze_info` schema presence (`spill_size:` or `execution_environment`+`simd_size`); `L0Runtime` enforces `spillMemSize == 0` at load.
- **Lean twins & optional stems:** prune prefill-only kernels from `*_decode128` with `-D<MOD>_DECODE128_ONLY`. Optional stems (including `*_kernels.cl` stems like `qwen4_tree`) stay excluded from `install.sh` `SRC_SHA`, copy conditionally in `install_prebuilt`/`download_kernels`, and load via `try_get_kernel` with fallback (`kernels/.src_sha256` stays gitignored).
- **Pointer tables & pruning:** set `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE` on kernels dereferencing device pointer tables (`k_ptrs`/`v_ptrs`); grep both `src/` and `tests/` before deleting kernels; wire every new `tests/test_*.{cpp,py}` into `tests/cpu_suites.py`.

## 4. Verified Xe2 kernel patterns to reuse

- **Hardware 2D block reads** (value-returning builtins inside consuming loop; never scalar `uint4` B-tiles) & **`CLK_LOCAL_MEM_FENCE`** on SLM-local loops.
- **Cooperative SLM FlashDecoding** (`attn_gqa_slm_{bf16,i8}_d{128,256,512}` in `xe2_ops_decode128`) & **single-launch ViT XMX FlashAttention** (`vis_sdpa_xmx_bf16`, `20,736 -> 27` launches/image).
- **Zero-stall INT8 / `k8v4` QSA XMX prefill** (`qwen4_qsa_xmx_prefill_v2_{i8,ki8_vmf4}`), **single-pass `M=9..16` INT8 DPAS** (`q4df_i8_dpas_m16_*`), **32-row multislot `lm_head`** (`qwen4_ms_lm_head_row_w8a16`), **64-WG folded router** (`qwen4_router_gemv_topk8_m1`), and **SKU-capped L2-Strip EXL3 prefill** (`exl3_dense_prefill_l2`).

## 5. Fast `ONLY_STEMS` scratch build & AB/BA protocol

```bash
cp <official-pack>/* "$SCRATCH"/ && cp kernels/*.cl kernels/*.h kernels/build_all.sh "$SCRATCH"/
chmod u+w "$SCRATCH"/* && (cd "$SCRATCH" && ONLY_STEMS=qwen4_ops,qwen4_ops_decode128 ./build_all.sh)
xe-serve ... --kernels "$SCRATCH"
```

Keep a `XE_NO_<FEATURE>=1` rollback toggle; run interleaved **AB/BA** blocks (`n >= 3` median + spread, canary drift check) in one exclusive session (`flock` GPU locks; clean up test servers strictly by recorded PID, never `pkill xe-serve`) with TS profiling OFF and real model-card sampling; label `--vram-cap` runs `VRAM-cap sim on B70`.

## 6. Differential correctness & PR gates

Test `>= 3` seeds (normal, extreme, NaN/Inf/signed-zero/subnormal, unaligned tails, `M` and depth boundaries `128 / 2051 / 8K / 32K / 64K`). Prove batch-invariant bit equality on lossless paths, KL/`rel_l2` vs BF16 + `ndiff = 0` vs CPU format reference on lossy formats, and run the canonical verification ladder in **`xe-serve-contracts §8`**.
