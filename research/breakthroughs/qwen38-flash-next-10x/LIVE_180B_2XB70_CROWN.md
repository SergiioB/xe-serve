# Live `2x Arc Pro B70` `180B` EXL3 Crown Benchmark

- **Model:** `Qwen3.8-Flash-Next-EXL3-2.50bpw` (`180B` MoE, `48L`, `H=2560`, `HC=320`, `E=512`, `top_k=10`, `I_moe=640`, `vocab=248320`, mixed `4/5/6 bpw` embedded MTP)
- **Hardware:** `2x Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable VRAM/card, `608 GB/s` GDDR6, direct P2P VRAM)
- **Rebased base:** `e97dbb6d` (`origin/main` with PRs `#272`, `#275`, `#278`, `#281`, `#284`, `#286`, `#287`)
- **Sampling (all speed figures):** `T=1.0`, `P=0.95`, `K=20`, `n=3` median (seeds `42, 43, 44`), `128` generated tokens, `prefix_cache_hits = 0`
- **Common flags:** `--kv-quant k8v4 --max-seq 65536 --no-vision --no-prefix-cache --ngram-residency nvme --max-concurrent 1`
- **Machine-readable receipt:** [`LIVE_180B_2XB70_CROWN.json`](LIVE_180B_2XB70_CROWN.json)

## 1. Status & Readiness Matrix

| Mode | Flags | Cold Load | Peak VRAM (GPU0 / GPU1) | `6,110` tok Prefill / Decode | `24,220` tok Prefill / Decode | MTP Accept (`6.1K / 24.2K`) | MTP Draft Vocab |
|---|---|---:|---:|---:|---:|---:|---:|
| **`pp2_plain`** | `--pp 2 --devices 0,1 --no-mtp` | `27.82 s` | `20.30 / 20.40 GiB` | `2,948.97 / 68.46 tok/s` | `2,664.43 / 69.59 tok/s` | — | — |
| **`pp2_mtp2`** | `--pp 2 --devices 0,1 --mtp-k 2` | `32.61 s` | `20.30 / 21.80 GiB` | `2,879.65 / 75.53 tok/s` | `2,633.36 / 90.04 tok/s` | `74.83% / 72.79%` | `65536 / 248320` |
| **`tp2_plain`** | `--tp 2 --devices 0,1 --tp-collective-dtype int8 --no-mtp` | `31.33 s` | `23.04 / 23.10 GiB` | **`4,485.85`** / `57.26 tok/s` | **`4,448.68`** / `72.94 tok/s` | — | — |
| **`tp2_mtp2`** | `--tp 2 --devices 0,1 --tp-collective-dtype int8 --mtp-k 2` | `29.31 s` | `24.77 / 23.12 GiB` | **`4,344.53`** / `113.81 tok/s` | **`4,146.03`** / `111.24 tok/s` | `62.76% / 62.09%` | `32768 / 124160` |
| **`ep2_plain`** | `--ep 2 --devices 0,1 --no-mtp` | `36.33 s` | `23.06 / 23.06 GiB` | `2,877.72 / 61.39 tok/s` | `2,664.27 / 71.32 tok/s` | — | — |
| **`ep2_mtp2`** | `--ep 2 --devices 0,1 --mtp-k 2` | `35.32 s` | `23.95 / 23.95 GiB` | `2,835.79` / **`115.55 tok/s`** | `2,595.57` / **`122.44 tok/s`** | **`75.08% / 77.70%`** | `65536 / 248320` |

## 2. Headline Wins

- **Fastest decode (100% resident `180B`):** `--ep 2 --mtp-k 2` (`256/512` symmetric experts, direct P2P VRAM) hits **`115.55 tok/s` @ `6.1K`** (`126.17` peak) and **`122.44 tok/s` @ `24.2K`** (`126.85` peak) with `75.1%–77.7%` acceptance — **`+71.7%`** over `ep2_plain` at `24.2K`.
- **Fastest balanced prefill + decode:** `--tp 2 --mtp-k 2` hits **`4,344.53 tok/s` prefill / `113.81 tok/s` decode** at `6.1K` and **`4,146.03 tok/s` prefill / `111.24 tok/s` decode** at `24.2K` (with `32K` draft shortlist; lower acceptance `62.1%–62.8%` vs `65K` on `pp2`/`ep2`).
- **Lowest VRAM + fastest cold load:** `--pp 2 --no-mtp` loads in **`27.82 s`** (`20.30 / 20.40 GiB`, P2P hop `M=1` mean `10.2 us` / min `9.2 us`). Adding final-stage MTP (`--pp 2 --mtp-k 2`) adds only `+1.4 GiB` on stage 1 (`21.80 GiB` peak) and lifts `24.2K` decode from `69.59` to **`90.04 tok/s`** (`98.42` peak).

## 3. Greedy Exactness Probe (strictly for parity, never published as speed)

32-token greedy (`T=0.0`, `seed=42`) comparison:

| Comparison | Exact Match | First Diff Char |
|---|---|---:|
| `pp2_mtp2` vs `pp2_plain` | **`true`** (`ndiff = 0`, `151/151` chars) | `-1` |
| `ep2_mtp2` vs `ep2_plain` | **`true`** (`ndiff = 0`, `157/157` chars) | `-1` |
| `tp2_mtp2` vs `ep2_mtp2` | **`true`** (`157/157` chars) | `-1` |
| `tp2_mtp2` vs `tp2_plain` | `false` (`157` vs `151` chars; see note) | `20` |

Note: `tp2_plain` uses `int8` collectives with `M=1` while `tp2_mtp2` verifies `M=3`; `tp2_mtp2` matched `ep2_mtp2` and `ep2_plain` character-for-character (`157/157`).

## 4. Bugs Found & Fixed During Live Integration

1. **Missed PR #284 call site (`src/qwen4_model.cpp`, `upload_exl3_unpacked_bf16`):** `mtp.layers.0.self_attn.indexer.index_qk_proj` (`4.0 bpw`, omitted from `quantization_config.json`) still called `ecfg.find_matrix()` and failed closed on all three `--mtp-k 2` modes. Switched it to `exl3_mtp_shape_bits2` (non-MTP aux tensors remain fail-closed).
2. **EXL3 `mtp_fc_hid_` row cap (`src/qwen4_model.cpp`, `enqueue_mtp_body` & `enqueue_mtp_slots_body`):** `mtp_fc_hid_` projects `hc_count * M` (`4 * M`) rows, tripping `launch_exl3_linear M=8192/24440/32768 out of range` during prefill across all three `--mtp-k 2` modes. Added chunking in `max_batch_`-row slices when `mtp_fc_hid_.is_exl3 && cfg_.hc_count * M > max_batch_`.
3. **Final-stage PP auto draft shortlist (`src/qwen4_model.cpp`):** Enabled `q4_exl3_mtp_auto_cols` (`65536` of `248320`) on `pp_back()` instead of excluding `!pp_stage()`.
4. **Pure `--ep 2` MTP support (`src/qwen4_ep.hpp`, `src/qwen4_ep_group.hpp`, `src/qwen4_model.cpp`, `src/main.cpp`):** Enabled `--ep 2 --mtp-k > 0` by replicating dense MTP weights and sharding routed MTP experts `50/50` (`256/256`), guarding `cache_only` with `!ep_active()`, and running both ranks in lockstep inside `Qwen4EPGroup::mtp_forward`.
5. **Rebase hygiene:** Rebased onto `e97dbb6d` (`kernels/build_all.sh` updated to `qwen4_ops` `152` / `qwen4_ops_decode128` `128`, `load_exl3_moe_proj_ep` updated to physical expert order + `make_unique_for_overwrite`, `src/qwen4_model.hpp` kept at `2,417 <= 2,427` lines for G6).

## 5. Claim Boundaries & Follow-ups

- **Effective KV format:** `pp2_*` and `tp2_*` ran `k_int8_v_manifold_4b` (`--kv-quant k8v4`). `ep2_*` ran **`bf16` KV** because `Qwen4EPGroup` currently passes `Q4KvLayout::symmetric(kv_quant)` instead of the resolved asymmetric layout; both `ep2_plain` (`23.06 GiB`) and `ep2_mtp2` (`23.95 GiB`) still fit comfortably inside `30.30 GiB` usable VRAM/card. Wiring asymmetric KV into `Qwen4EPGroup` is a small follow-up that will further lower `ep2` VRAM.
- **Prompt lengths:** The synthetic audit-log prompt generator produced `6,110` and `24,220` tokens (reported verbatim above rather than rounded to `4K`/`16K`).
- **Scope:** All figures are native `2x Arc Pro B70` (`bmg_g31`) measurements — not `VRAM-cap sim`, not greedy `temp=0` headlines.
- **Verification:** `8` rebuilt AOT kernel modules verified `0 B` spill on both `bmg_g21` and `bmg_g31` plus zero-FP64 `.spv`; full `audit_static.py` (`19/19`), `test_kernel_manifest.py`, `test_engine_parity_matrix.py`, `test_kernel_spill_gate.py`, and `cpu_suites.py --group cpp,py` (`211/211`) passed.
