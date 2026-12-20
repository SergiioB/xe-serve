# Agent Upgrade Guide — `xe-serve v0.17.0`

> **New 0-spill kernel pack required (`xe-serve-kernels-v0.17.0.tar.gz`, SHA-256 `57eef91d310ae390dfae69059de2e81b5dd5a91befed5ce360b36aff7e78fa1e`):** `111` required files (`37` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`; `120` files total with optional `qwen3_verify_shared_kv`, `xe2_ops_decode128`, and `qwen4_tree`; `1,084` unique kernels, `0 B` spill across `bmg_g21` & `bmg_g31`, `0/40` `.spv` declaring `OpCapability Float64`).
> Run `./install.sh --install-bin` (or `bash kernels/build_all.sh` locally with `ocloc`) to install the `v0.17.0` kernel pack and rebuild `xe-serve`.

<p align="center">
  <img src="assets/v017-release-overview.png" alt="xe-serve v0.17.0 real-sampling 4K-256K scaling curves and 10-engine matrix" width="100%" />
</p>
<p align="center">
  <img src="assets/v017-systems-breakthroughs.png" alt="xe-serve v0.17.0 systems, multi-GPU, KV hierarchy, Xe2 kernel, and 18-gate engineering breakthroughs" width="100%" />
</p>

---

## 1. Map Your Hardware & Multi-GPU Topology First

Always run `xe-serve doctor` before downloading weights or picking launch flags — in `v0.17.0` it inspects homogeneous cliques, mixed-VRAM/bandwidth heterogeneous pipelines, PCIe P2P reachability, ReBAR, host RAM, CPU ISA, and NVMe tier across all **10 model families**, printing both homogeneous `--tp 2` / split-fleet and single-endpoint `--pp auto` strategies:

```bash
xe-serve doctor
xe-serve doctor --model ~/models/Muse-Glimmer-1.5-30B-INT4
xe-serve doctor --model ~/models/Qwen4-35B-A3B-EXL3-4.17bpw
```

For multi-family selection, load the narrowest skill:
- **[`skills/xe-serve-rig-advisor/SKILL.md`](../skills/xe-serve-rig-advisor/SKILL.md)** — GPU × RAM × CPU × storage matrix across all 10 model families.
- **[`skills/xe-serve-model-playbooks/meta/muse-glimmer-15.md`](../skills/xe-serve-model-playbooks/meta/muse-glimmer-15.md)** — Meta Muse Glimmer 1.5 (`30B`) exact recipes (`1× / 2× / 4× / 8×` GPUs, Vision, `DFlash-2`, `1M` Q4 KV, EXL3 `mul1`).
- **[`skills/xe-serve-quant-finder/SKILL.md`](../skills/xe-serve-quant-finder/SKILL.md)** — inspect Hugging Face checkpoints before pulling shards.

---

## 2. What Changed in `v0.17.0`

### 1. Native Meta Muse Glimmer 1.5 (`30B` Dense Hybrid SWA/Global-NoPE + 50L Vision + `DFlash-2` + `1M` Context + EXL3 `mul1`) & `Cascade-3` XML Tool Calling
- **Full Xe2 XMX native engine (`src/muse_glimmer_model.hpp`, `src/muse_glimmer_model.cpp`, `src/muse_glimmer_config.hpp`, `src/muse_glimmer_vision.hpp`, `src/muse_glimmer_vision.cpp`, `kernels/muse_glimmer_ops.cl`):**
  - **Exact QAT `INT4w/INT8a` (`W4A8`) + native `EXL3 (mul1)` + `BF16`:** Transposed `[G, N]` scales, fused `[Q|K|V|Gate]` & `MLP gate+up` (`SiLU`), 128-GRF uniform-branchless `dp4a` `M=1` GEMV (`91–94%` MBU on `1× B70`: `572.5 GB/s` `lm_head`, `554–560 GB/s` `mlp_gu`, `535–550 GB/s` `mlp_down`), 0-ULP register-unpack 128-GRF XMX verify (`M <= 16`, `35.4 ms` full 52L `M=12` active at `99.66%` GPU busy), and `12 MiB` L2-Strip `256-GRF` XMX prefill (zero lossy `W4A4`; includes the `M=17..1535` `(M + 127) / 128, local_x = 128` EXL3 FP16 tile grid).
  - **Native 50-layer GPU Vision Tower (`1.57 GiB` VRAM, ON by default; `--no-vision` opt-out):** Verified against the official Meta PyTorch/Transformers vision oracle, supporting CLI `--image` and OpenAI/Anthropic/Responses multimodal requests (auto-disabled fail-closed on text-only/EXL3 checkpoints that quantize vision weights).
  - **Native `DFlash-2` (`K=1..15`, `ndiff = 0` greedy parity) & `1M` single-card context (`--kv-quant int4`):** 5-layer bidirectional diffusion assistant with grouped depthwise conv + 2-layer candidate selector (`K=11` sweet spot on `1× B70`, `K=15` on `2× B70 --tp 2`), supporting both official `INT4` QAT and community `EXL3 (mul1)` target + assistant checkpoints (`aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` + `SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw`). Only 13 of 52 layers use global attention (`39` SWA-2048 ring layers), fitting **`1,048,576` tokens** on `1× Pro B70` (`19.15 GiB` total, `11 GiB` free!) or `1M` BF16 KV on `2× Pro B70 --tp 2` (`15.10 GiB/GPU`).
  - **Harmony/Muse v1.5 native reasoning, ATEM tool calling & default-on `LineagePrefixCache` (`1024 MiB` host budget):** Verified token-for-token against official `chat_template.jinja` across OpenAI Chat, Anthropic `/v1/messages`, and OpenAI `/v1/responses`, including declared-allowlist ATEM namespace normalization (`read.read` -> `read`), `reasoning_effort=off` tool routing, explicit `reset_kv()` on cache miss, and `1× / 2× (--tp 2) / 4× / 8× (--pp auto)` GPU scaling.
  - **Exact copy-paste Muse Glimmer 1.5 launch commands:**
    ```bash
    # Download official INT4 QAT checkpoint (13.38 GiB LLM + 1.57 GiB Vision) + DFlash-2 assistant (1.44 GiB)
    hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir ~/models/Muse-Glimmer-1.5-30B-INT4
    hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir ~/models/Muse-Glimmer-1.5-30B-INT4-assistant

    # 1x Arc Pro B65 / B70 (32 GB) — Vision ON + DFlash-2 K=11 + 256K INT4 KV (use --max-seq 1048576 --no-vision for 1M in 19.15 GiB)
    xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
      --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 11 \
      --kv-quant int4 --max-seq 262144 --port 8000

    # 2x Arc Pro B60 / B70 (--tp 2) — Vision ON + DFlash-2 K=15 + 256K–1M KV (71.7–186.5 tok/s across 4K–256K, 3,772 tok/s 4K prefill)
    xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
      --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
      --tp 2 --kv-quant int4 --max-seq 262144 --port 8000
    ```
- **Native `Nemotron-Labs-Cascade-3-30B-A3B` XML Tool Calling & Stream Quantizer (`src/tokenizer.cpp`, `src/nemotron_h_config.hpp`, `tools/quantize_nemotron_h_xebit4.py`):** Full `<tool_call><function=name>...</function></tool_call>` rendering + streaming/non-streaming parsing across OpenAI Chat, Anthropic `/v1/messages`, and OpenAI `/v1/responses`, `hybrid_override_pattern` HF stream quantization, and default-ON `~46.8 MiB` SSM `LineagePrefixCache` in plain serial `serve`.

### 2. Multi-GPU Supremacy (`--devices`, Heterogeneous `--pp auto`, TP2 Swarm, `180B` TP2 & Cold-Load Race Fix)
- **Universal `--devices <csv|all|auto>` (`src/device_topology.hpp`, `src/hardware_doctor.hpp`, `src/main.cpp`):** physical Level-Zero ordinal selection with homogeneous matched-SKU clique discovery for `--tp 2` / `--tp 4` (preferring P2P-connected pairs and rejecting `>15%` VRAM mismatch) and explicit split-fleet recipes for mixed rigs (e.g., running `--devices 0,1 --tp 2` on `2× Arc Pro B70` alongside a second `xe-serve` instance on `--devices 2` for an `Arc B580`).
- **VRAM + GDDR6 bandwidth + endpoint-weighted heterogeneous `--pp auto` (`src/qwen4_pp_split.hpp`, `src/deepseek_v41_model.cpp`, `src/glm5_next_engine.cpp`):** balances pipeline stages across unequal cards (such as `2× B70 32GB + 1× B580 12GB` = `76 GB` total VRAM) by usable VRAM capacity, peak memory bandwidth, and stage-0/last-stage embedding + `lm_head` / MTP residency, while switching GLM-5.3 PP decode/verify handoff to direct GPU-Direct P2P (`XE_GLM5_PP_HOST_BOUNCE=1` diagnostic fallback).
- **Qwen4 `--tp 2` & `--pp` cold-cache shared-context load fix (`src/qwen4_model.cpp`):** constructs `Qwen4TPGroup` ranks and `Qwen4PPGroup` stages sequentially on the shared `ze_context_handle_t`, eliminating the intermittent cold-disk rank-1 state corruption race.
- **Default-ON resident `--tp 2` batched DFlash-2 / Glimpse swarm (`#169`, PR `#114`) & `Qwen3.8-Flash-Next 180B` (`qwen4_exp`) `--tp 2`:** shares drafter weights across `2..16` per-slot state replicas (`XE_NO_TP2_SWARM=1` disables), removes the unconditional `1 GiB` `--no-vision` prefill reserve charge on `--tp 2`, adds `180B` alternating `384/256`-expert `--tp 2` sharding, fixes `Qwen3Hybrid` `#159` TP2 MTP prefill all-reduce alignment, and adds `--tp`/`--pp`/`--ep`/`--devices` support to `tools/xe_release_bench.py` (`#186`).

### 3. `xe-core v3` Runtime, Zero-D2H GPU Logit Filter, GDDR6 Radix Cache, `DenseBatchScheduler v2`, `ToolLoopGuard` & Disaggregated `P4DX v1`
- **Zero-D2H GPU grammar bitmask, sparse penalties & OpenAI `logit_bias` (`src/gpu_sampler_filter.hpp`, `src/structured_output.{hpp,cpp}`, `kernels/xe2_ops.cl`):** `xe2_logit_sparse_penalties_f32` and `xe2_logit_bitmask_f32` filter device logits in place (`<= 32 KiB` bitmask + `<= 4,096` sparse penalty/bias items, `0 ULP` double-intermediate parity) before `516 B` GPU top-64 readback (`XE_NO_GPU_LOGIT_FILTER=1` fallback), plus validated OpenAI `logit_bias` (`[-100, 100]`, `-100` hard veto) on Completions, Chat, and Responses.
- **Elastic VMEM-backed GDDR6 Tier-1 Radix Cache (`src/qwen4_vram_radix_cache.hpp`):** borrows idle whole (`offset == 0`) VMEM chunks for exact `1,024`-token Qwen4 KV blocks (`D2D` restore, automatic O(1) KV reclamation on slot growth, `XE_NO_VRAM_RADIX_CACHE=1` rollback).
- **`DenseBatchScheduler v2` (`src/dense_batch_scheduler.hpp`):** multi-slot continuous batching for dense `Llama` (`C=2..32`), `Qwen3` (`C=2..32`), and `Inkling-2` (`C=2..16`) HTTP `serve`, adding longest idle-slot live prefix reuse (`Llama`/`Qwen3`), mid-stream client-disconnect slot release, `/metrics` queue wait telemetry, and privacy-safe `--log-requests` (refuses `--prefix-cache-mb > 0`, `--dspark`, `--suffix-draft`, `--tp`, and `--pp` fail-closed).
- **Behavioral `ToolLoopGuard` (`#167`, `src/tool_loop_guard.hpp`, `--tool-loop-guard <0|3..16>`, env `XE_TOOL_LOOP_GUARD`) & Live Disaggregated `P4DX v1` HTTP Bridge (`src/pd_http_bridge.hpp`, `src/qwen4_pd_adapter.hpp`, `--pd-role <none|prefill|decode>`, `--pd-bind`, `--pd-prefill-peer`, `--pd-min-tokens`, `--pd-key-env` / `XE_PD_KEY`):** detects canonical JSON cross-turn / same-turn repeated tool-call loops, and streams CRC32C + SHA-256 verified `P4DX v1` prefill snapshots across dedicated prefill and decode Qwen4 servers.
- **GLM-5.3 certified GPU Top-64 (`0` `G5` waivers) & default-ON `M=1..16` Absorbed-MLA XMX (`#199`), DeepSeek-V4.1 `#174` DSpark `S=1..16` `M`-invariance, Qwen4 cooperative QSA (`qwen4_qsa_sparse_attn_stage1_i8_fast`, `XE_NO_FAST_QSA_I8=1` toggle), Qwen4/180B `--solospec` (`#160`, `src/qwen4_solospec.hpp`), and 180B DFlash geometry validation (`#184`).**
- **Low-VMA physical chunk widening (`#139`, 1:1 `offset == 0` default + `2 -> 4/8 MiB` widening), clean `SIGINT`/`SIGTERM` teardown (`#140`) + strict FIFO `GpuRequestGate` + `HostPinBudget`, rolling `2,048`-token KV admission & decoder parking (`#103`, `XE_KV_ADMIT_STRICT=1` override), `Gemma-4 31B`/`E2B` geometry, bounded O(1) `SuffixDrafter`, and lazy vision VRAM sizing.**

### 4. Xe2 Silicon Levers, Expanded Qwen4 LoRA (`#190`/`#160`), Runtime WebP (`#188`), 19 Merged PRs & 18 Static Gates
- **`kernels/xe2_common.h`, strictly opt-in `734 TOPS` `INT4×INT4` DPAS (`K=64`, `--exl3-prefill-dtype int4` / `XE_EXL3_PREFILL_DTYPE=int4` / `XE_EXL3_DP_INT4=1`), Qwen4 ViT `20,736 -> 27` launches/image collapse (`vis_sdpa_xmx_bf16` + `333 -> 1` load H2D `sync()` + `BCS1` RAM prefetch), single-sync in-graph sampled top-K replay (`Llama`, `Gemma-4`, `Inkling-2`), 32-row multislot `lm_head` (`-930 MiB/step` at `C=32`), 64-WG zero-straggler router, `DEFINE_ATTN_GQA_BF16` split-bucket alignment, and NemoChonk `1`-sync prefix capture + GPU Top-64 overflow sorting.**
- **Qwen4 LoRA (`src/qwen4_lora.hpp`, `tools/collapse_qwen4_moe_lora.py`):** adds `mlp.moe_out` and `linear_attn.in_proj_{a,b}` (`13` modules total), rank up to `128`, exact `--lora-scale 0` (`ndiff = 0`), and `tools/collapse_qwen4_moe_lora.py`.
- **Optional runtime WebP (`src/webp_dynload.hpp`, `#188`):** zero-compile-bloat RAII-guarded `dlopen("libwebp.so.7")` support for `RIFF....WEBP` images.
- **19 merged community PRs:** `#99` (`ManifoldKV v2` + `--kv-quant manifold_s4d2b`), `#101` (hardware Xe2 BF16 RTNE + conflict-free `U_blk`), `#102` (fused HC `comb_norm_actq8`), `#110` (Gemma-4 `26B-A4B` Assistant MTP + XMX), `#114` (`--tp 2` batched DFlash-2), `#119` (literal `<tool_call>` tags inside JSON strings), `#121` (OpenAI stop-sequence logprob withholding), `#124` (isolated NVMe prefix cache locking & quota), `#126` (Inkling-2 XMX prefill & decode), `#134` (`--response-token-cache-mb`), `#145` (grouped `M=2..8` `XeBit3` XMX verify), `#146` (optional `qwen4_tree` dense-QSA `< 2051` 1-fork DFlash-2 verify with race-free fork indexer repair + PLE `mlock` warning), `#156` (parallel EXL3 compaction + `XE_I8_DEC_M4` / `XE_MOE_ROUTER_M4`), `#168` (`--repetition-guard` + `--max-generation-seconds`), `#176` (`--prefix-cache-system-map`), `#179` & `#180` (async worker Tier-2 prefix capture & BCS restore), `#194` (opt-in HTTP model unload/reload residency), and `#200` (DeepSeek-V4.1 MXFP4 pair unpacking).
- **18 static gates (`G1–G8`), 10-engine `G5` parity matrix (`9/10` engines `7/7` with `0` waivers), zero-FP64 `.spv` gate, `-Os`/`-O2` PCH + optional CMake LTO, 11-object `.o` test cache, CI ASan/UBSan + TSan `sanitizers`, and `-54%` trimmed 15-skill agent pack (`skills/xe-serve-*/SKILL.md`, `10/10` model playbooks) + synced 38-file `skills/intel-xpu-inference-optimisation/` (`v1.1`).**

---

## 3. Upgrade Steps (`v0.16.1` / `v0.17.0-rc.*` -> `v0.17.0`)

```bash
cd xe-serve
git fetch --tags
git checkout v0.17.0
./install.sh --install-bin          # verifies SHA-256 of xe-serve-kernels-v0.17.0.tar.gz & builds xe-serve
xe-serve --version                  # verify 0.17.0
```

Docker:
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.17.0
```

---

## 4. Verify & Optional Community Benchmark Report

1. Confirm `/v1/capabilities` reports `"version": "0.17.0"` and `"prefix_cache": true` (and `GET /v1/models` reports `"input_modalities": ["text", "image"]` on multimodal checkpoints).
2. Send two multi-turn requests and verify Turn 2 reports `prompt_tokens_details.cached_tokens > 0`.
3. **Optional (ask the user first — never auto-upload):** submit structured real-sampling + quant-viability results directly to **[xecores.com/results](https://xecores.com/results)** via built-in C++20 `xe-serve bench --endpoint http://127.0.0.1:8000/v1 --submit` (or `https://xecores.com/xecores-runner.py`, full guide in [`docs/BENCHMARKS.md`](BENCHMARKS.md#automated-community--agent-submissions-xecorescomresults)), share a multi-depth Markdown report via `python3 tools/xe_release_bench.py report` + the [Native Hardware Benchmark template](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml), or request a new architecture with the [Model Request template](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml).
