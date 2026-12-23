# Wave 5 — Q38-W5-N: SG16 Router Top-K, L2-Aware GDN Sub-Chunking, and Wide Top-10 MoE Reduce

Public-safe measurement receipt for `perf/q38-w5n-gdn-and-moe-reduce-prefill`.

- **Hardware:** `2x Intel Arc Pro B70` (`bmg_g31`, 608 GB/s per card, direct P2P VRAM)
- **Model:** `Qwen3.8-Flash-Next-EXL3-2.50bpw` (`H=2560`, `E=512`, `top_k=10`, `Hk_local=8`, `Hv_local=24`, 36 GDN + 12 QSA layers)
- **Flags:** `--tp 2 --devices 0,1 --tp-collective-dtype int8 --kv-quant k8v4 --max-seq 65536 --no-vision --no-prefix-cache --ngram-residency nvme --no-mtp`, `XE_GDN_SSTATE=bf16`
- **Sampling:** Real model-card sampling (`--temp 1.0 --top-p 0.95 --top-k 20`, `n=3` interleaved AB/BA medians). `--greedy` is used strictly for `ndiff = 0` parity.
- **Base commit:** `a11799d0` (`main`)

## Headline AB/BA Results (TS OFF, `n=3` Medians, Real Sampling)

| Workload | OLD (`XE_NO_*=1`) | NEW (default) | Delta | Speedup |
|---|---:|---:|---:|---:|
| `16K` prefill (`16384` tok) | `3649.66 ms` (`4489.2 tok/s`) | **`3592.17 ms` (`4561.0 tok/s`)** | **`-57.49 ms`** | **`+1.60%`** |
| `32K` prefill (`32768` tok) | `7554.96 ms` (`4337.3 tok/s`) | **`7386.27 ms` (`4436.3 tok/s`)** | **`-168.69 ms`** | **`+2.28%`** |

Per-trial raw wall times (interleaved `NEW / OLD / OLD / NEW / NEW / OLD`, seeds `42, 43, 44`):
- `16K` OLD: `3649.66 ms`, `3656.07 ms`, `3647.43 ms` (`first_tok=4779`)
- `16K` NEW: `3585.54 ms`, `3607.99 ms`, `3592.17 ms` (`first_tok=4779`)
- `32K` OLD: `7457.22 ms`, `7554.96 ms`, `7579.12 ms` (`first_tok=29997`)
- `32K` NEW: `7366.03 ms`, `7386.27 ms`, `7399.15 ms` (`first_tok=29997`)

## Per-Kernel `[TS-PROFILE]` Delta (`16K` = 2 × `M=8192`, diagnostic `TS=1`)

| Kernel | OLD launches | OLD ms | NEW launches | NEW ms | Delta | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `qwen4_router_topk_*` | `96` | `54.173` | `96` | **`4.170`** | **`-50.003 ms`** | **`12.99x`** |
| `qwen4_gdn_conv_silu_prefill_bf16` | `2304` | `41.225` | `1152` | **`32.892`** | **`-8.333 ms`** | **`1.25x`** |
| `qwen4_gdn_wy_recur_c64_bf16s_v2` | `2304` | `57.207` | `1152` | **`50.752`** | **`-6.455 ms`** | **`1.13x`** |
| `qwen4_gdn_wy_prep_c64` | `2304` | `66.291` | `1152` | **`63.039`** | **`-3.252 ms`** | **`1.05x`** |
| `qwen4_gdn_prep_qkab_f32` | `2304` | `8.579` | `1152` | **`8.296`** | **`-0.283 ms`** | **`1.03x`** |
| `qwen4_gdn_norm_sigmoid_gate_bf16` | `72` | `21.964` | `72` | `22.509` | `+0.545 ms` | `0.98x` |
| `qwen4_gdn_conv_commit_ring_bf16` | `72` | `0.189` | `72` | `0.229` | `+0.040 ms` | `0.83x` |
| `qwen4_moe_reduce_add_shared_inv*` | `96` | `91.118` | `96` | **`90.748`** | **`-0.370 ms`** | `1.00x` |
| **Total 3 target sinks** | **`9552`** | **`340.746`** | **`4944`** | **`272.635`** | **`-68.111 ms`** | **`1.25x`** |

Total `16K` prefill launches dropped `19,511 -> 14,903` (**`-4,608` launches, `-23.6%`**).

## Why `sub=512` Won and Why Decoupled Conv Was Rejected

- On `180B` TP=2, `Hv_local = 24`, so the previous `(Hv <= 16) ? 1024 : 256` rule fell back to `sub=256` (`7.08 MiB` `d_wy_*`, `96` WGs = 37.5% GPU fill, `9,216` launches).
- `sub=512` keeps `d_wy_*` at `14.16 MiB` (inside the 18 MiB L2 cache) while doubling WGs to `192` and halving launches (`9,216 -> 4,608`).
- `sub=640` (`17.7 MiB`) regressed `wy_prep + wy_recur` from `113.79 ms` to `116.32 ms` in TS profiling.
- `sub=1024` (`28.3 MiB`) spilled L2 and regressed `wy_prep + wy_recur` from `113.79 ms` to `130.47 ms` (`+16.68 ms`).
- An opt-in decoupled full-chunk `conv_pre + prep_qkab` experiment cut `conv_pre` by `-9.88 ms`, but increased `prep_qkab` by `+7.17 ms` and blew out L2 residency for `wy_prep` (`63.04 -> 81.08 ms`, `+18.04 ms`), regressing `32K` AB/BA by `+102.29 ms` (`7488.56` vs `7386.27 ms`). It was discarded before commit.

## Roofline Note on `qwen4_moe_reduce_add_shared_inv_w_bf16`

For `M=8192, H=2560, top_k=10`: `10` routed reads + `1` shared read + `1` write = `503.32 MB`/layer (`48.32 GB` across 96 launches). At `608 GB/s` pin bandwidth, the physical minimum is `79.47 ms`. Both the existing kernel (`91.118 ms`, `530.4 GB/s`, `87.2%` pin BW) and the new wide double-buffered `top_k=10` path (`90.748 ms`, `532.5 GB/s`, `87.6%` pin BW) sit right near sustained GDDR6 read/write bandwidth. (`XE_MOE_RED_256=1` measured `90.342 ms` / `534.9 GB/s` in TS=1, `3610.62 ms` TS=0.)

## Parity (`--greedy`, strictly for exactness)

`16K` prefill + 32 decoded tokens (`ndiff = 0` across all 32 tokens):
- `OLD`, `NEW_512`, `only_gdn`, `only_moered`, `only_router`, and `XE_MOE_RED_256=1` all produced identical token streams starting with `4779 32288 11 6830 29997 11 77352 44670 11 321 15167 6007 47785 3808 1248 61485 41163 321 13094 12 51319 13224 383 41755 68022 13 79091 279 1328 14246 6355 31410`.

## Gates Verified

- `bmg_g21` & `bmg_g31` `0 B` spill gate: 8 rebuilt modules (`qwen4_ops` 153/153, `qwen4_ops_decode128` 134/134, `qwen4_moe_kernels` 88/88, `qwen4_moe_kernels_decode128` 71/71, `qwen4_i8_tiers` 53/53, `qwen4_i8_tiers_decode128` 39/39, `qwen4_exl3` 157/157, `qwen4_exl3_decode128` 81/81), 0 spills.
- Portable SPIR-V: 24/24 `.spv` files have 0 `Float64` capabilities.
- Release CMake build: 0 warnings.
- `tests/audit_static.py`: all 19 gates passed.
- `tests/test_kernel_manifest.py`, `tests/test_engine_parity_matrix.py`, `tests/test_kernel_spill_gate.py`: passed.
- `tests/cpu_suites.py --group cpp,py`: 230/231 passed in parallel (`test_muse_batch_cpu` hit a timing assertion under concurrent CPU load and passed 1/1 standalone in 12.7s).

## Rollback Flags

- `XE_NO_GDN_PREFILL_OPT=1` — restores `(Hv <= 16) ? 1024 : 256` `XE_WY_SUB` default.
- `XE_NO_MOE_RED_PRE_OPT=1` — restores fallback `qwen4_moe_reduce_add_shared_inv_bf16` for `top_k=10`.
- `XE_NO_ROUTER_TOPK_PRE_OPT=1` — restores `qwen4_router_topk_from_logits_gen` for `E=512, top_k=10`.
