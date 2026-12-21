# Qwen3.8-Flash-Next 180B EXL3 CPU-Cold AVX2 Direct Decode Receipt

- **Base:** `fcfd9740` (PR #288 multi-row exact CPU-cold baseline); the CPU-cold sources are unchanged through verification `origin/main` `81c65adc`
- **Patch:** `perf/q38-w2g-avx2-exl3-cpucold` rebased onto `81c65adc`
- **Measurement host:** Ryzen 7 5700X3D, pure CPU, no GPU lock or GPU dependency
- **Shape:** Qwen3.8-Flash-Next expert `H=2560`, `I=640`; gate+up+down projections; `bits2=b4..b8`; `M=1,4,8`; 1 and 8 pool threads
- **Method:** 96 synthetic resident-in-RAM experts per epoch, 8 experts per batch, row-major task order, one warmup epoch plus 3 measured epochs. BEFORE and AFTER binaries alternated per case on the same host. `GB/s` counts packed trellis words plus FP16 scale bytes for all three expert projections.

## Result summary

The rebase preserves both sides of the merge contract:

- **Single-row hot path (`M=1`, one row per expert group):** PR #293's direct packed-supertile AVX2+FMA affine-mul1 kernels run for `b4..b8`; integer bit-domain FP16 RTNE avoids conversion round-trips.
- **Grouped multi-row path:** PR #288's exact unpack-sharing multi-row kernels remain in force, so grouped rows do not regress to the slower affine multi-row fallback.
- **Correctness guard:** the pool now uses each group's `first_task` as its representative weight tuple. A scattered-expert regression test fails with `rel_l2~0.83` when the representative is incorrectly indexed by group number and passes after the fix.

Across `b4..b8` and both thread counts, the single-row geometric-mean speedup is **2.68x**. Even-bitrates gain most (`b4` up to **4.65x**, `b6` up to **3.59x**, `b8` up to **3.51x/3.17x** depending on thread count); fractional `b5/b7` remain correct but gain less because their trellis windows touch more source words. Grouped `M=4/8` is intentionally near parity because it still uses PR #288's exact kernels; small deltas are measurement noise.

## 1-thread measurements

| threads | bits2 | M | before us/expert | after us/expert | speedup | before GB/s | after GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | b4 | 1 | 3303.04 | 805.18 | 4.10x | 0.38 | 1.55 |
| 1 | b5 | 1 | 3571.85 | 2076.59 | 1.72x | 0.44 | 0.75 |
| 1 | b6 | 1 | 3806.29 | 1094.47 | 3.48x | 0.49 | 1.70 |
| 1 | b7 | 1 | 3626.60 | 2394.34 | 1.51x | 0.60 | 0.91 |
| 1 | b8 | 1 | 3922.81 | 1116.47 | 3.51x | 0.63 | 2.22 |
| 1 | b4 | 4 | 3989.79 | 3918.29 | 1.02x | 0.31 | 0.32 |
| 1 | b5 | 4 | 4068.86 | 4060.61 | 1.00x | 0.38 | 0.38 |
| 1 | b6 | 4 | 4357.40 | 4325.92 | 1.01x | 0.43 | 0.43 |
| 1 | b7 | 4 | 4446.80 | 4370.16 | 1.02x | 0.49 | 0.50 |
| 1 | b8 | 4 | 4880.22 | 4804.69 | 1.02x | 0.51 | 0.52 |
| 1 | b4 | 8 | 4933.19 | 4949.66 | 1.00x | 0.25 | 0.25 |
| 1 | b5 | 8 | 5150.12 | 4800.91 | 1.07x | 0.30 | 0.32 |
| 1 | b6 | 8 | 5084.28 | 5063.41 | 1.00x | 0.37 | 0.37 |
| 1 | b7 | 8 | 5094.47 | 5104.90 | 1.00x | 0.43 | 0.43 |
| 1 | b8 | 8 | 5865.77 | 5467.60 | 1.07x | 0.42 | 0.45 |

## 8-thread measurements

| threads | bits2 | M | before us/expert | after us/expert | speedup | before GB/s | after GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | b4 | 1 | 627.36 | 134.85 | 4.65x | 1.99 | 9.26 |
| 8 | b5 | 1 | 665.26 | 388.86 | 1.71x | 2.34 | 4.00 |
| 8 | b6 | 1 | 846.54 | 235.97 | 3.59x | 2.20 | 7.89 |
| 8 | b7 | 1 | 800.72 | 503.06 | 1.59x | 2.71 | 4.31 |
| 8 | b8 | 1 | 916.55 | 289.51 | 3.17x | 2.70 | 8.56 |
| 8 | b4 | 4 | 851.62 | 800.00 | 1.06x | 1.47 | 1.56 |
| 8 | b5 | 4 | 852.88 | 888.36 | 0.96x | 1.82 | 1.75 |
| 8 | b6 | 4 | 940.71 | 901.32 | 1.04x | 1.98 | 2.07 |
| 8 | b7 | 4 | 940.38 | 918.72 | 1.02x | 2.31 | 2.36 |
| 8 | b8 | 4 | 992.10 | 978.74 | 1.01x | 2.50 | 2.53 |
| 8 | b4 | 8 | 1105.24 | 1089.17 | 1.01x | 1.13 | 1.15 |
| 8 | b5 | 8 | 1102.42 | 1142.03 | 0.97x | 1.41 | 1.36 |
| 8 | b6 | 8 | 1256.86 | 1218.29 | 1.03x | 1.48 | 1.53 |
| 8 | b7 | 8 | 1263.42 | 1271.82 | 0.99x | 1.72 | 1.71 |
| 8 | b8 | 8 | 1302.19 | 1313.84 | 0.99x | 1.90 | 1.89 |

## Verification receipt

- `test_qwen4_offload_replay_and_cpucold_cpu`: PASS, including the new scattered grouped-representative regression test.
- Negative control for that regression test: reverting only the representative lookup makes it fail (`rel_l2=8.305e-01` row 0, `8.328e-01` row 1); restoring the lookup passes.
- `test_exl3_cpu_cold_moe_cpu`: PASS.
- `test_qwen4_exl3_cpu`: PASS.
- `audit_static.py`: ALL STATIC STABILITY GATES PASSED.
- Full `cpu_suites.py --jobs 4` on the rebased branch: 213/213 passed in 381s.

## Claim boundaries

This is a pure CPU-cold microbenchmark on synthetic packed EXL3 expert weights. It measures the CPU expert-decode hot loop and memory streaming behavior directly; it is not an end-to-end model tokens/s claim. The affine-mul1 fast path is intentionally not bit-identical to the exact FP16-rounding scalar path before final BF16 rounding, and the updated tests enforce the CPU-cold end-to-end contract (`cos > 0.9999`, relative L2 below `5e-3`) rather than demanding pre-rounding bitwise equality.
