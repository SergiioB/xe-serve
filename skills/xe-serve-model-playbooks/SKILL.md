---
name: xe-serve-model-playbooks
description: Use when optimizing, debugging, or configuring a specific model family (Large MoE 100B-1T+, Meta Muse Glimmer 1.5 30B, Qwen4-35B/27B/180B, Mistral 5 NemoChonk, DeepSeek-V4.1, GLM-5.3, Gemma-4, Cascade-3/NemotronH, LFM3, GPT-OSS). Index to focused per-model playbooks.
---

# Per-model focused playbooks

Load **only** the playbook matching your checkpoint (`config.json` `model_type` or NemoChonk `params.json`), paired with the relevant subsystem skill (`xe-serve-xe2-xmx-playbooks`, `xe-serve-quantization-and-moe-offload`, `xe-serve-kv-and-prefix-cache`, `xe-serve-multi-gpu-and-graphs`, or `xe-serve-rig-advisor`).

| Model family / variant | Focused playbook | Load when working on |
|---|---|---|
| **Large MoE Shared (`100B–1T+`)** | `large-moe-shared.md` | **Read FIRST for any `> VRAM` MoE:** 7 Day-0 Xe2 pillars (exclusive 3-tier slab, BCS wave split, GPU EXL3 repack, 5-launch slab MoE, grouped prefill, `128-GRF`, `1× → N×` `--pp auto`/`--ep 2`) |
| **Meta Muse Glimmer 1.5** (`30B` Dense) | `meta/muse-glimmer-15.md` | Dense `30B` `INT4` QAT `W4A8` (`gs=256`) + EXL3 `mul1` + `BF16`, 50L GPU Vision, 13 global NoPE + 39 SWA-2048 (`1M` Q4 KV), `DFlash-2 K=15`, ATEM tools, `--tp 2`/`--pp auto` |
| **Qwen4-35B-A3B** | `qwen4/35b-a3b.md` | `hc_count=4` + GDN/QSA + PLE + Vision/WebP + 13-mod/r128 LoRA + `1207` MTP / DFlash-2 / Glimpse / `qwen4_tree` / SoloSpec + GDDR6 Radix Cache + `1M` `k8v4` + `--tp 2`/`--pp auto` |
| **Qwen4-27B / Qwen3.8-180B** (`qwen4_exp`) | `qwen4/27b.md` | Dense/hybrid bring-up, EXL3 L2-Strip prefill, KV/VRAM fit, `180B` `--tp 2` & SoloSpec |
| **Mistral 5 / NemoChonk** (`95B` & `422B`) | `mistral/nemochonk.md` | GDP `H=3` + DSA Sparse MQA (`528 B` FP8 KV, `1M`), Wide Residual `R=3`, Shortcut Latent MXFP4, Depth-3 MTP, Tekken v15, `--tp 2`/`--pp auto`/`--ep 2` |
| **DeepSeek-V4.1-Flash** (`763B` / `748B`) | `deepseek/v41-flash.md` | CED/YOCO, shared KV, matching `1214`/`1017` Engram, EXL3/FP8/MXFP4, `--dspark 5` (`#174` `M`-invariant), `io_uring` `PRE_COLD`, `--pp auto`/`--ep 2`, `LineagePrefixCache` |
| **Z.AI GLM-5.3-Flash** (`318B` `Glm5Next`) | `glm/glm53-flash.md` | 34 KDA + 11 absorbed MLA (`M=1..16` XMX `#199`), Sinkhorn HC, Compact Arena, GPU top-64, Layer-45 MTP `--mtp-k 2` + SoloSpec, P2P `--pp auto`/`--ep 2`, `LineagePrefixCache` |
| **Gemma-4** (`E2B/E4B/12B/26B/31B`) | `gemma4/gemma4.md` | Shared-KV dtype, exact FP16 L2-Strip auto (`12B`), DFlash + `26B-A4B` Assistant MTP, `gemma4_t2_v1` COW cache, single-sync top-K replay |
| **LiquidAI LFM3** / **OpenAI GPT-OSS** | `lfm/lfm3.md` · `gpt-oss/gpt-oss.md` | LFM3 conv/sliding/full + sandwich RMSNorm + head gates; GPT-OSS MXFP4 + learned sinks + YaRN + Harmony tools |
| **Cascade-3 / NemotronH · Llama · Inkling-2** | `xe-serve-architecture` + `xe-serve-rig-advisor` | Mamba-2 + Cascade-3 XML tools + `serve --dflash` with the SSM `LineagePrefixCache`; `DenseBatchScheduler v2` (`Llama`/`Qwen3` `C=2..32`, `Inkling-2` `C=2..16`, `NemotronH` `C=2..8`); NVFP4/MXFP8 XMX + DSpark |

Treat every speed number inside a playbook as scoped to its stated hardware/quant/sampling tuple, and verify flags/kernels in `src/` before citing them.
