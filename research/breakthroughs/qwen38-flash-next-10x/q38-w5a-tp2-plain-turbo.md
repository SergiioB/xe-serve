# Q38-W5-A: `2x Arc Pro B70` `180B` `TP=2` Plain Decode Optimization

- **Model:** `Qwen3.8-Flash-Next-EXL3-2.50bpw` (`180B`, `48L`, `H=2560`, `E=512`, `top_k=10`, `TP=2`, `bmg_g31`, `608 GB/s` GDDR6/GPU, direct P2P VRAM)
- **Base commit:** `971070eb` (`github-release/main`, includes Wave 1–4 through PR #314)
- **Branch:** `perf/q38-w5a-tp2-plain-turbo`
- **Launch config:** `--tp 2 --devices 0,1 --kv-quant k8v4 --max-seq 65536 --no-vision --no-prefix-cache --ngram-residency nvme`, `XE_GDN_SSTATE=bf16`
- **Sampling (all speed headlines):** `temperature=1.0, top_p=0.95, top_k=20`, `n=3` medians (`seeds 42, 43, 44`, `max_tokens=128`, `max_concurrent=1`). `--greedy` (`temp=0`, `max_tokens=64`) is used strictly for `ndiff = 0` parity.

## Headline Results (`2x Arc Pro B70`, Real Sampling)

| Metric | Baseline (`971070eb`) | Final (`fin_all`) | Delta |
|---|---:|---:|---:|
| `[TS-PROFILE TP2 M=1]` launches/tok | `1,038` | **`956`** | **`-82`** |
| `gpu_active` (ms/tok) | `8.894` | **`8.490`** | **`-0.404 ms`** (`-4.5%`) |
| `gpu_span` (ms/tok) | `9.889` | **`9.426`** | **`-0.463 ms`** (`-4.7%`) |
| Inter-kernel `gaps` (ms/tok) | `0.995` | **`0.936`** | **`-0.059 ms`** (`-5.9%`) |
| `host_wall` (ms/tok) | `14.379` | **`13.326`** | **`-1.053 ms`** (`-7.3%`) |
| `serve` `tp2_plain` median (`T=1.0, P=0.95, K=20`) | `104.96 tok/s` (`104.08/105.23/104.96`) | **`108.71 tok/s`** (`107.76/108.71/109.17`) | **`+3.75 tok/s`** (`+3.6%`) |
| `serve` `tp2_mtp3` median (`T=1.0, P=0.95, K=20`) | `170.47 tok/s` (`175.19/170.47/170.17`) | **`183.02 tok/s`** (`183.02/199.96/179.42`) | **`+12.55 tok/s`** (`+7.4%`) |
| `serve` `tp2_mtp4` median (`T=1.0, P=0.95, K=20`) | `172.59 tok/s` (`158.71/172.59/180.76`) | **`178.85 tok/s`** (`178.85/162.49/214.67`) | **`+6.26 tok/s`** (`+3.6%`, peak `214.67`) |

Same-session rollback reference (`fin_ref`, with `XE_NO_EXL3_MOE_NK2=1 XE_NO_EXL3_MOE_NK1=1 XE_NO_HC_MOERED_FUSE=1 XE_NO_GDN_EXL3_ROT_FUSE=1 XE_ROUTER_E512_NO_W32=1`): `106.90 tok/s` (`105.86 / 107.34 / 106.90`). Note `fin_ref` retains the always-on `qwen4_hc_comb_norm_actq8_inj_ar_bf16` prefetch/register-reuse optimization (`wv_pre` + `cf0..cf7`), branchless `exl3_b4_build_v4`, `top_k==10` block read, and `hc_sk8` `M=1` `part_buf` packing.

## Greedy Parity (`ndiff = 0`, `reasoning_content + content`, `max_tokens=64`)

| Run | Match vs `fin_ref` | Chars |
|---|---|---:|
| `fin_plain` | `True` | `290 / 290` |
| `fin_mtp3` | `True` | `290 / 290` |
| `fin_mtp4` | `True` | `290 / 290` |
| `fin_ref` | `True` | `290 / 290` |

## What Shipped (Every Change Verified `0 B` Spill on `bmg_g21` & `bmg_g31` + Zero-FP64 `.spv`)

1. **Fused `M=1` `top_k==10` MoE reduce + shared add + TP P2P AR + W8A16 HC combine/norm/inj (`qwen4_hc_comb_norm_inj_moered10_ar_bf16`, `qwen4_ops.cl`, `qwen4_model.{hpp,cpp}`):**
   - Fired on `46/46` eligible EXL3 layers via `launch_exl3_moe(..., skip_moe_red_out)` (`46×` at `8.8 us` avg = `0.407 ms`), eliminating `46× qwen4_moe_reduce_add_shared_bf16` (`-46` launches/tok) and the `d_blk_out_` roundtrip.
   - Rollback: `XE_NO_HC_MOERED_FUSE=1`. Fail-closed: `!loop_.enabled`, `M==1`, `top_k==10`, `(H&127)==0`, `use_w8a16_hc_`, `tp_peer_p2p_`, `!ep_active()`, `!moe_cpu_cold_active_`.
2. **HC P2P AR prefetch + register reuse (`qwen4_hc_comb_norm_actq8_inj_ar_bf16`, `qwen4_ops.cl`):**
   - Prefetches `hc_state[s]` (`hv_pre`) and `norm_w[s]` (`wv_pre`) before waiting on the peer P2P flag, and keeps post-combine `cf0..cf7` in registers across the `inv_rms` barrier (drops the Pass-2 `hr[lid]` reload).
   - Combined with `moered10`: `94× 1.164 ms` (`12.4 us`) -> `48× 0.459 + 46× 0.407 = 0.866 ms` (`9.2 us`, **`-0.298 ms`**) plus eliminated `46× qwen4_moe_reduce_add_shared_bf16` (`0.145 ms`).
3. **Fused `M=1` GDN core + EXL3 `Suh * FWHT128 -> FP16` + `Asum` (`qwen4_gdn_decode_core_m1_bf16s_exl3`, `qwen4_ops.cl`, `qwen4_model.{hpp,cpp}`):**
   - Eliminates `36× exl3_pair_rot_asum_mwg` (`-36` launches/tok). Runs in `0.277 ms` (`7.7 us` avg, faster than the unfused `0.287 ms` / `8.0 us` baseline).
   - `gdn.out.exl3` improved from `0.505 ms` (`46.3%` MBU) to **`0.435 ms` (`53.7%` MBU, `-0.070 ms`)**.
   - Rollback: `XE_NO_GDN_EXL3_ROT_FUSE=1`. Fail-closed: `M==1`, `bits2==8`, `Hv*128 == K`, `(K%1536)==0`, `exl3_rot_asum_n_part(K) == Hv`.
4. **Broadened `TP=2` routed MoE `nk2` (`b6` `N=256|384`) & `nk1` (`dn_nblk in 2..7`) + branchless `exl3_b4_build_v4` (`qwen4_model.cpp`, `qwen4_exl3.cl`):**
   - `moe.down` improved from `0.685 ms` (`29.6%` MBU) to **`0.650 ms` (`31.2%` MBU)**.
5. **Lean 1-wave `M=1` 32-WG E=512 router (`qwen4_router_gemv_topk10_e512_m1_w32`) + alignment-safe `q4o_r512_topk10_fast_1sg` (`qwen4_ops.cl`):**
   - Replaces 64-WG `m1` with 32-WG × 1024 threads (no `M` loop, 4× smaller SLM than `m4`).
   - Uses 4× `intel_sub_group_block_read_us8` only when `(((uintptr_t)row) & 3u) == 0u` (protects odd-stride `513` rows for `m=1,3` in `M=4` verify; verified `fin_mtp3 == fin_ref`, `290/290`).
   - Single `exp()` per lane (`lane < 10`) instead of 10× per lane. Rollback: `XE_ROUTER_E512_NO_W32=1`.
6. **Parallel `top_k==10` `qwen4_moe_reduce_add_shared_bf16` + `hc_sk8` `M=1` `part_buf` packing (`qwen4_ops.cl`, `qwen4_i8_tiers.cl`):**
   - Uses `intel_sub_group_block_read4` for `top_k==10 && (H&127)==0` (same exact FP32 `fma` chain).
   - Packs `qwen4_hc_down_w8g32_dec_sk8` / `qwen4_hc_up_w8g32_dec_fast_sk8_m1` `M=1` `part_buf` to `[8, 320]` (`10 KB` contiguous vs `80 KB` strided) and prefetches `sc0` before barrier + skips redundant last-iteration `intel_sub_group_block_read8`.

## Reverted / Rejected Experiments (Kept Out of This PR)

| Experiment | Measured Result on `2x B70` | Why Dropped |
|---|---|---|
| Wave 1 multi-row fused `moe_sh` (`6 -> 2` lch/layer) | `gpu_span = 10.251 ms`, `99.87–101.97 tok/s` (`moe_sh = 2.578 ms` vs `2.422 ms` base) | `18.5 KiB` SLM + `opencl_unroll_hint(1)` + redundant `Part` reads hurt occupancy |
| Wave 2 `exl3_pair_dec_b8_rot` + `exl3_mul1_dense_dec_sk_b8_rot` | `+0.198 ms` kernel regression (`gdn.qkvz +0.130 ms`, `qsa.qkvg +0.039 ms`, `gdn/qsa.out +0.029 ms`) | Per-WG redundant FWHT128+Asum cost more than `-96` launch gaps |
| Wave 3 lean `M=1` `exl3_moe_m1_{gu,dn}_sh_b{4,6}` | `+0.468 ms` active / `+0.290 ms` span (`9.988` vs `9.698 ms`, `102.50` vs `106.99 tok/s`) | Fusing `b8` shared + `b4/b6` routed under-filled waves vs separate `nk2`/`nk1`/`shared.fused` |
| Wave 5A `exl3_mul1_dense_dec_sk_b8_ha_red` | `+0.294 ms` kernel / `+0.186 ms` span (`9.845` vs `9.659 ms`, `gdn.out 0.663` vs `0.438 ms`) | Device-scope `work_group_barrier` + `atomic_fetch_add` across 60 WGs killed wave overlap |

## Final `[TS-MBU]` Breakdown (`fin_all`, `ref=608 GB/s`)

| Projection | `n` | `lch` | `ms` | `MB` | `MBU` |
|---|---:|---:|---:|---:|---:|
| `moe.gate_up` | 48 | 96 | `1.070` | `248.8` | `38.3%` |
| `gdn.qkvz.exl3` | 36 | 72 | `0.899` | `378.4` | `69.3%` |
| `shared.fused.exl3` | 48 | 96 | `0.672` | `59.8` | `14.6%` |
| `moe.down` | 48 | 96 | `0.650` | `124.4` | `31.2%` |
| `router_topk.bf16` | 48 | 48 | `0.534` | `126.1` | `39.6%` |
| `lm_head.exl3` | 1 | 2 | `0.441` | `238.6` | `89.1%` |
| `gdn.out.exl3` | 36 | 72 | `0.435` | `142.0` | `53.7%` |
| `attn.hc.up.8g32` | 48 | 48 | `0.403` | `167.1` | `68.4%` |
| `mlp.hc.up.8g32` | 48 | 48 | `0.397` | `167.1` | `69.2%` |
| `attn.hc.down.8g32` | 48 | 48 | `0.374` | `167.1` | `73.7%` |
| `mlp.hc.down.8g32` | 48 | 48 | `0.364` | `167.1` | `75.6%` |
| `qsa.qkvg.exl3` | 12 | 24 | `0.266` | `102.6` | `63.6%` |
| `qsa.out.exl3` | 12 | 36 | `0.184` | `47.3` | `42.3%` |
| `qsa.index_qk.bf16` | 12 | 12 | `0.108` | `39.3` | `59.7%` |
| `final.hc.up/down` | 1/1 | 1/1 | `0.008/0.008` | `3.5/3.5` | `68.0/72.5%` |

## Remaining Headroom to `125–150+ tok/s` Plain

This PR captures `-0.463 ms` (`-82` launches/tok) cleanly on `2x B70` (`104.96 -> 108.71 tok/s` plain, `170.47 -> 183.02 tok/s` MTP3, `172.59 -> 178.85 tok/s` MTP4). Reaching `125–150+ tok/s` plain (`<= 7.5–8.0 ms/tok`) still needs wave-level redesign of:
- `moe.gate_up + moe.down + shared.fused.exl3` (`2.392 ms` vs `0.712 ms` floor)
- `hc.up + hc.down` (`1.538 ms` vs `1.110 ms` floor)
- `router_topk.bf16` (`0.534 ms` vs `0.207 ms` floor)
- `94×` P2P HC exchanges (`0.866 ms`, PCIe latency floor)

## Verification Gates

- `ONLY_STEMS=qwen4_ops_decode128,qwen4_exl3_decode128 ./kernels/build_all.sh`: `qwen4_ops_decode128` `135/135` (`0` spills), `qwen4_exl3_decode128` `81/81` (`0` spills) on both `bmg_g21` & `bmg_g31` + `.spv`; earlier `qwen4_ops` `152/152`, `qwen4_i8_tiers` `53/53`, `qwen4_i8_tiers_decode128` `39/39` (`0` spills)
- Release CMake build: `100%`, `0` warnings
- `python3 tests/test_kernel_manifest.py`: `38` required / `4` optional modules, `699` gated lookups, `1,128` unique `__kernel` symbols, `0` collisions
- `python3 tests/test_engine_parity_matrix.py`: `10 × 7` PASS (`0` regressions)
- `python3 tests/test_kernel_spill_gate.py`: PASS (`0` spills `bmg_g21`/`bmg_g31`, zero `OpCapability Float64`)
- `python3 tests/audit_static.py`: all 13 non-`.git` gates PASS + local `add_spdx_headers.py --check` PASS
- `python3 tests/cpu_suites.py --group cpp,py -j 4`: **`218 / 218` PASS (`466s`)**
