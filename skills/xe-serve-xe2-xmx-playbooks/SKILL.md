---
name: xe-serve-xe2-xmx-playbooks
description: Use when diagnosing slow prefill/decode or choosing Xe2/XMX optimizations in xe-serve — covering 4 roofline regimes, [TS-MBU]/[TS-PROFILE] laws, EXL3 mul1 & dense QAT W4A8 math, SLM FlashDecoding, FP8/INT4 DPAS break-evens, and verified dead ends.
---

# Xe2/XMX max-performance playbook

> **Jump:** §1 Four roofline regimes · §2 `[TS-MBU]`, QAT `W4A8` & DPAS break-even laws · §3 Shipped Xe2 primitives · §4 Verified dead ends

Applies to all Intel Arc Battlemage SKUs (`bmg_g21`: B570/B580/B50/B60; `bmg_g31`: Pro B65/B70). Pair with `xe-serve-kernel-pr` (build/AB-BA workflow) and `xe-serve-multi-gpu-and-graphs` (TP/PP/replay).

## 1. Four roofline regimes (classify BEFORE editing)

| Regime | Workload | Ceiling (`B70 / B60 / B580 / B570 / B50`) | Primary lever |
|---|---|---|---|
| **1. DRAM-bound decode** | `M = 1..16` dense/MoE/KV | `608 / 456 / 456 / 380 / 224 GB/s` GDDR6 | Fewer weight/KV bytes (EXL3/QAT W4A8/FP8/`k8v4`), `128-GRF` occupancy, launch fusion, `[TS-MBU] >= 85–90%` |
| **2. XMX compute prefill** | `M >= 64` dense/attn/resident MoE | `183.5 TF` BF16 · `367 TOPS` INT8/W4A8 · `734 TOPS` INT4 (`K=64`) | `256-GRF` DPAS + 2D block reads, L2-Strip, zero-sync grouped MoE (`step >= 4096`), chunkwise WY XMX |
| **3. Offload-bound MoE** | `> VRAM` (`180B`, `318B`, `422B`, `763B`) | PCIe BCS `~15 GB/s` · NVMe `~2.4 / 6.5 / 12+ GB/s` | Exclusive 3-tier slab, 1-sweep strip-layered prefill, `io_uring` `128-QD` `PRE_COLD`, `--moe-hot-profile` |
| **4. Host / launch-bound** | Small models, eager loops, `d2h+sync` | `~1.93 µs`/in-order boundary + host sync latency | Recorded graph replay (with in-graph top-K), `KernelDispatchCache`, `BCS1` overlap, GPU logit filter + top-64 |

Execution order: `ndiff = 0` parity → `0 B` spill (`bmg_g21`+`bmg_g31`) → `[TS-MBU]`/`[TS-PROFILE]` attribution → upgrade **shared** primitive → remove host syncs → interleaved AB/BA real-sampling proof.

## 2. `[TS-MBU]`, dense QAT `W4A8` & DPAS break-even laws

Profile attribution with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (`src/ts_mbu.hpp`); time E2E with TS OFF.
- **Decode MBU floor:** **`>= 85–90%` MBU** on dense/MoE/HC/`lm_head` (`>= 75%` routers). Any major linear `< 80%` MBU or `> 25%` avoidable BF16 decode bytes blocks publication (`xe-serve-contracts §7`).
- **EXL3 `mul1` is bandwidth-bound (`95.6%` MBU), never ALU-bound:** lookup-free shift-register `mul1` + `dp4a` runs in `3.63–4.00 ops/wt` (`0 B` SLM LUT), moving `4.96%` fewer bytes than W4A16-g64 at `4 bpw` (`564 GB/s` achieved vs `590 GB/s` L0 read roof on `1× B70`). Note: per-tile `exl3_mul1_dense_pre_f16_b*` (`M=17..1535`) uses a `128`-row / `128`-thread (`8` SG) grid `(M + 127) / 128, local_x = 128`.
- **Three-regime `0-ULP` dense QAT `W4A8` stack (Muse Glimmer 1.5 `30B`, `gs=256`):** transpose linear scales `Wsc/Woff` to `[G, N]` at load time (keep `embed_tokens` `[V, G]`), concat `[Q|K|V|Gate]`, and match exact `int32` group dots across `M=1` (`128-GRF` 2-row uniform-branchless `dp4a` GEMV, `94.2–96.8%` MBU), `M=2..16` (single-launch `128-GRF` direct register-unpack XMX `mg_q4_xmx_m16_i8_*`, `0 B` SLM, `0` barriers, `0-ULP ndiff = 0`), and `M>16` (`12–16 MiB` L2-Strip `256-GRF` XMX `mg_dp_gemm_i8`). Pair with grouped-by-`hkv` `128-GRF` SLM Split-KV FlashDecoding (`16×` KV reuse, fixed per-layer-type `n_splits`) and on-the-fly `27 MiB` BF16 ViT dequant scratch feeding `mg_bf16_gemm_xmx_bf16`.
- **Opt-in `734 TOPS` `INT4×INT4` (`K=64`) break-even (`xe2_common.h`, `Exl3DpPath::StripInt4`, `q4df_w4a4_dpas_k64`):** `INT8×INT4` runs at `K=32` (`367 TOPS`); `734 TOPS` requires 4-bit activations (`s4×s4`, `K=64`). Keep `--exl3-prefill-dtype int4` / `XE_EXL3_DP_INT4=1` **strictly opt-in** (never use uncalibrated `W4A4` on `W4A8`/BF16 QAT models — discard any path that degrades coherence/KL): it targets large-`(K,N)` EXL3 dense projections above $M \gtrsim 453$ GDDR6 ($M \gtrsim 64$ L2 strip) or `W4A4` drafters verified by target `ndiff = 0`, whereas on sparse MoE (`Qwen4-35B-A3B` `4K`: `8,520.7` vs `~9,617 tok/s` `StripInt8`) routed MoE dominates prefill.
- **Large-MoE prefill invariants:** map `chunk <= 0` (`auto`) to `kMaxPrefill` before clamping; size `max_exl3_k` to include `attention_heads * v_head_dim` (`(size_t)M * l.K <= scratch_elems` fail-closed); compute `lm_head` on the last row only and tile indexer scores in `64`-row blocks.

## 3. Shipped cross-engine primitives

| Primitive | Key win & parity / rollback contract |
|---|---|
| **Cooperative SLM FlashDecoding** (`attn_gqa_slm_{bf16,i8}_d*`, `mg_gqa_splitkv_*`, `qwen4_qsa_sparse_attn_stage1_i8_fast`) | `128-GRF`, `0-ULP` across Llama/Qwen3.8/Gemma-4 (`2.02–3.43×` cold-L2), Muse (`5.5×` `4K` attn), and Qwen4 INT8 QSA (`XE_NO_SLM_ATTN=1` / `XE_NO_FAST_QSA_I8=1`). |
| **Fused ViT XMX FlashAttention + `BCS1` prefetch** (`vis_sdpa_xmx_bf16`, `muse_glimmer_vision`) | `20,736 → 27` launches/image, `333 → 1` load H2D `sync()`, `BCS1` RAM block prefetch; Muse 50L ViT in `1.54 GiB` via `27 MiB` BF16 XMX scratch (`XE_VISION_LEGACY_ATTN=1`). |
| **Multi-row FP8/MXFP4 XMX GEMM & `M=1..16` MLA XMX** (`glm5_fp8w128_xmx_bf16`, `dsv41_fp8_xmx_gemm`, `glm5_mla_*_xmx_bf16`) | `18.55–20.90 TF` FP8 (`M >= 17`); default-ON 8-row-sliced `M=1..16` GLM MLA XMX (`#199`, `3.56–5.26×`, `ndiff = 0`). |
| **EXL3 L2-Strip prefill + paired Split-K + fused GDN `M=1`** | `2/9/12 MiB` SKU strips (`auto` = INT8 Qwen3.8/Llama, FP16 Gemma-4 12B/Muse); `-150` launches/tok on Qwen4 (`+4.51%`). |
| **GPU grammar bitmask + sparse penalties + single-sync top-K replay** | Zero-D2H `<= 32 KiB` bitmask + `<= 4,096` penalties/bias (`xe2_logit_*_f32`, `0 ULP`) + `516 B` top-64 across all engines (`0` G5 waivers on GLM/Cascade-3); `2 → 1` sampled syncs/tok. |
| **32-row multislot `lm_head`, 64-WG router & Split-KV sparse attn** | `-930 MiB/step` `lm_head` reads at `C=32`; `0` router stragglers; `4.4–4.7×` DeepSeek Split-KV sparse attn (`#174` `S=1..16` `M`-invariant). |
| **Exclusive 3-tier slab + `io_uring` `PRE_COLD` + VMEM GDDR6 Radix Cache** | `<= 2 GiB` pinned chunks, `50.8×` Engram I/O, `+3.79%` route overlap, elastic whole-chunk `offset == 0` GDDR6 KV block reuse. |

## 4. Verified dead ends (do NOT retry)

- **Memory / driver:** direct Host-USM GPU cold-MoE reads (`-31%` vs BCS+VRAM); single `> 4 GiB` `alloc_imported_host()` (`DEVICE_LOST`); sub-offset (`offset > 0`) `zeVirtualMemMap` VMEM slab slicing on Intel NEO (`SIGSEGV` in `zeVirtualMemUnmap`); reusing one chunk-sized pinned `h_tok_ids` across un-synced prefill chunks (DMA overwrite race); permanent pinned host copy when `slots == E` (`0x70000003` OOM); blocking prefill host population when `l2 == 0`.
- **Kernels / GRF / QAT:** uncalibrated `W4A4` (`INT4` activations) on `W4A8`/BF16 QAT models (false refusal on Muse Glimmer — **always discard**); `if (lane == 0)` scale loads in `mg_q4_gemv_2r_i8_*` (`-21%`); conditional software-pipelined prefetch in `128-GRF` `mg_q4_xmx_m16_i8_*` (`0x70000001` hang) or SLM-transposing 16-row Q4 weights (`+57%` verify wall) or running L2-Strip for `M <= 16` (`3,608` launches/step); transposing `embed_tokens` scales to `[G, V]`; enabling target logit transform on Muse `DFlash-2` (`4.97 → 1.54 tok/step`); SLM LUT low-bit (`QuIP#`/`HYB-256`, `236–441 GB/s` bank-conflict cap); SLM tree → subgroup exact reductions (`11.9 → 66.5 µs`); blanket `128-GRF` without `[TS-PROFILE]` Pareto check; explicit key-row prefetch in Split-KV (`-10%`); branchless `select()` replacing uniform `if (ch == 0)` (`+18%` slower); extra `+8/+16` LSC prefetches (`+11–12%` slower) or extra live register across `EXL3_I8_STEP_K64` (`2.8 KiB` spill); single-SG scalar FP8 (`~11 GB/s`); Ozaki INT8 BF16 / Blelloch GDN / 2-stage DRAM-spilling Mamba-2 SSD / non-exact verify-only BF16 WY GDN.
- **Tiling / multi-GPU:** `WY_SUB=512` on `1×` (`Hv=32`); BF16 VNNI HC weights / `hc_m_sub=512` on TP=2; tile-order MoE Hadamard (`gu_tile_i8`); N-strip-mined MoE `down_proj + reduce`; defaulting `StripInt4` ON for sparse MoE; short `~5 ms` `--ep 2` P2P spin cap; unconditional PP micro-chunking on NVMe MoE.

Attach regime + `% MBU`/TOPS, AB/BA + rollback result, `ndiff = 0`, `0 B` spill, disclosure tuple, and pass **`xe-serve-contracts §8`**.
