<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Standalone C++20 Level-Zero Inference Engine for Intel Arc" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/AGENT-UPGRADE-v0.18.0.md"><img src="https://img.shields.io/badge/upgrade-v0.18.0%20Guide-6366F1?style=flat-square" alt="v0.18.0 Upgrade Guide" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide%20(B570%E2%86%92B70)-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Models-F59E0B?style=flat-square" alt="Hugging Face Models" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <b>Need help or want to share your Arc rig? <a href="https://discord.gg/VvJ5urCfva">Join the Discord community</a></b></p>

**`xe-serve`** is a standalone C++20 LLM inference engine built directly on Intel **Level-Zero** with prebuilt, hard-gated **0-spill Xe2** kernels for **discrete Intel Arc Battlemage GPUs (`B570`, `B580`, `Pro B50`, `Pro B60`, `Pro B65`, `Pro B65 Super`, `Pro B70`) on Linux**.

- **Native EXL3 (`mul1`) off Hugging Face — higher quantization quality, zero proprietary baking:** Run standard public **EXL3 (`mul1`)** checkpoints directly across **9 EXL3 model families** with zero offline conversion or 100+ GB prep step. Because EXL3 combines Hadamard rotation with trellis quantization, it delivers much lower KL divergence and stronger reasoning/coding quality at `~4 bpw` than plain post-training INT4 / GPTQ quants (native Meta Muse INT4 QAT, DeepSeek/GLM/Mistral FP8/MXFP4, and XeBit tiers also stay supported).
- **Zero Intel oneAPI, SYCL, Python, or PyTorch:** Ships as a small C++20 binary (`g++` + `libze1`) + SHA-256-verified 114-file (`126` total) AOT kernel pack (`bmg_g21` + `bmg_g31` + SPIR-V). Installs in seconds with no multi-GB compiler SDK.
- **Built for every Battlemage card, heterogeneous multi-GPU & `16 GB` RAM PCs:** Dynamic 3-tier `VRAM -> RAM -> O_DIRECT NVMe` MoE streaming, `9.54 GiB` `LM4` PLE tables, NVMe prefix-cache spillover, and VRAM+bandwidth-weighted heterogeneous `--pp auto` bring `Qwen4-35B-A3B` to `10–16 GB` Arc cards and `763B` DeepSeek / `422B` Mistral 5 / `318B` GLM-5.3 to multi-GPU rigs.
- **10 architectures + multimodal + agentic APIs:** **Meta Muse Glimmer 1.5 (`30B` dense hybrid SWA/Global-NoPE + 50L Vision + `DFlash-2` + `1M` Q4 KV + EXL3 `mul1`)**, Qwen4 (text + native vision + `--loop` + `--lora` + **Glimpse v1** / DFlash-2 / `1207` MTP / SoloSpec), **Mistral 5 / NemoChonk (`Nano 95B-A7B` & `Flash 422B-A24B` native MXFP4 + Depth-3 MoE MTP)**, **DeepSeek-V4.1-Flash (`748B`/`763B`)**, **GLM-5.3-Flash (`318B`)**, Qwen3.8/3.5 (dense, hybrid & `180B`), Gemma-4 (`E2B`/`E4B`/`12B`/`26B`/`31B`), NemotronH / **Cascade-3 `30B-A3B`** (native XML tools), Llama-3.1/3.3, and Inkling-2 — serving **OpenAI Chat**, **Anthropic Messages (`/v1/messages`)**, and **OpenAI Responses (`/v1/responses`)** with zero-D2H GPU-bitmask constrained JSON/tool output and `ndiff = 0` speculative parity.
- **Quality-first, lossless speculation & real-world benchmarks:** Turning on speculative decoding (`DFlash-2`, `Glimpse`, `MTP`, `DSpark`, `SoloSpec`) **never changes the model's output** (`ndiff = 0` exact parity verified against drafts-off). Every headline speed uses **real model-card sampling** across full `4K–256K` context curves — never greedy `temp=0`, thinking-off, or maximum-acceptance cherry-picks. We routinely reject throughput levers that degrade quality (such as lossy `W4A4` activations on logit-softcapped models), backed by KL divergence gates, `100%` NIAH up to `256K`, `0 B` spill on `bmg_g21` & `bmg_g31`, 19 static gates, and 200+ CI suites. See **[`docs/AGENT-UPGRADE-v0.18.0.md`](docs/AGENT-UPGRADE-v0.18.0.md)** and **[`skills/xe-serve-rig-advisor/SKILL.md`](skills/xe-serve-rig-advisor/SKILL.md)**.

> **Not on Linux with a discrete Intel Arc Battlemage GPU?**
> - **Distributed multi-PC LAN clusters, Windows, or Intel AI PCs (Panther Lake / Lunar Lake / Arrow Lake iGPU & NPU):** use **[Cascadia](https://github.com/labscommunity/cascadia)** (Apache-2.0) or **[Cascadia Enterprise](https://cascadia.to)** — the go-to runtime for distributed Intel fleets (measured up to **`310.1 tok/s`** aggregate across 2× 64 GB Panther Lake AI PCs on `Qwen4-35B-A3B` preview). See **[`docs/CASCADIA.md`](docs/CASCADIA.md)**.

---

## Quick Start

### 1. Install (Linux Native or Docker)
```bash
# Prerequisites on Ubuntu/Debian (Intel Level-Zero GPU runtime + C++20 compiler; no oneAPI/SYCL/Python needed):
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# Linux Native (recommended — downloads the SHA-256-verified 114-file Xe2 kernel pack & builds xe-serve):
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin
xe-serve --list-devices

# Everyday commands (zero-guesswork workflow):
xe-serve quickstart                 # detect your Arc GPU + RAM and print exact download + launch flags
xe-serve launcher --open            # embedded Web UI on http://127.0.0.1:8080 (downloads, recipes, live KV & agents)
xe-serve run --model ~/models/...   # zero-flag auto-profile (maps GPU/RAM & applies optimal flags; explicit flags win)
xe-serve update                     # 1-command upgrade (source or --prebuilt; weights stay 100% compatible)
```
Prefer zero-build install? Use `xe-serve update --prebuilt` (prebuilt Linux x86_64 bundle attached to every release) or Docker `ghcr.io/sergiiob/xe-serve:stable` (`:edge` for pre-releases). Questions, rig tips, or benchmark receipts? **[Join Discord](https://discord.gg/VvJ5urCfva)** · [`docs/UPGRADING.md`](docs/UPGRADING.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md).

### 2. Download `Qwen4-35B-A3B`
```bash
# Install the Hugging Face CLI if you don't have `hf` yet (add --break-system-packages on Ubuntu 24.04+):
pip3 install --user huggingface_hub

# Pick ONE model (EXL3-first, no conversion; --exclude skips the duplicate 19.37 GiB ngram shard; XeBit4.3/4.9 still work):
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17   # 17.19 GiB (16–32 GB)
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65   # 15.33 GiB (10–16 GB quality; or 3.17bpw_h4_ng8 for the smallest 13.40 GiB)

# Pick ONE PLE table + optional 1207 MTP sidecar (SergiioB/Qwen4-35B-A3B-PLE; 0 extra VRAM):
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE    # 9.54 GiB (16 GB RAM)
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE   # 19.37 GiB (32+ GB RAM)
# Lossless BF16 PLE (38.15 GiB, 64+ GB RAM or --ngram-residency nvme): see docs/EXL3-CONVERSION-GUIDE.md

# Optional Apache-2.0 DFlash-2 drafter (best on 24–32 GB cards):
xe-serve addon install dflash
```

### 3. Launch (Exact Recipes — Pick Your Card & RAM)
*(On `10–16 GB` cards, `--moe-host-gb` caps pinned host RAM for cold experts and `--moe-hot-profile` keeps hot experts warm in VRAM; `--no-vision` frees `~1 GiB` on `10–12 GB` cards.)*
```bash
PLE=~/models/Qwen4-35B-A3B-PLE; MTP=$PLE/qwen4_mtp_1207_xebit4.safetensors

# 1x Arc B570 / B580 (10–12 GB VRAM): --moe-host-gb 4 (16 GB RAM) or 14 (32 GB RAM); exl3-3.65 (quality) or exl3-3.17 (smallest)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# 1x Arc Pro B50 (16 GB VRAM) + 32+ GB RAM — EXL3 4.17 needs --moe-host-gb 16 (or exl3-3.65 / XeBit4.3 with 14)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --moe-host-gb 16 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# 1x Arc Pro B60 (24 GB VRAM) + 32+ GB RAM — EXL3 4.17, 100% resident (or exl3-3.65 for +54% KV)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-weights $MTP --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072 --prefix-cache --port 8000

# 1x Arc Pro B65 / B65 Super / B70 (32 GB VRAM) — low-latency coding (or --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1 for 1M)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --prefix-cache --port 8000

# 2x Arc Pro B60 / B70 (TP=2)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-seq 1048576 --prefix-cache --port 8000
```

> **Running DeepSeek-V4.1-Flash (`748B`/`763B`)?** Jump straight to **[`docs/HARDWARE-SETUP-GUIDE.md` §6](docs/HARDWARE-SETUP-GUIDE.md#6-deepseek-v41-flash-setup-guide-vram-ram-and-nvme)** for the exact VRAM × RAM × NVMe/SATA table and copy-paste download + launch commands — or run **`xe-serve launcher --open`** for 1-click auto-detection.
> **Picking the right model, quant, parallelism (`--tp 2`, `--pp auto`, `--ep 2`), and flags for any Arc rig?** Follow **[`skills/xe-serve-rig-advisor/SKILL.md`](skills/xe-serve-rig-advisor/SKILL.md)**.

### 4. Connect Coding Agents Directly (OpenAI, Anthropic & Responses APIs)
```bash
xe-serve agent claude   --model ~/models/Qwen4-35B-A3B-exl3-4.17   # native /v1/messages
xe-serve agent codex    --model ~/models/Qwen4-35B-A3B-exl3-4.17   # native /v1/responses (stateful)
xe-serve agent opencode                                           # reuses running server on :8000
xe-serve agent pi       --model ~/models/Qwen4-35B-A3B-exl3-4.17
```

---

## Why `xe-serve`?

| What Matters on an Intel Arc PC | How `xe-serve` Handles It |
|---|---|
| **Standard HF weights, zero lock-in** | Runs standard public **EXL3 (`mul1`)** checkpoints directly across 9 EXL3 families with zero offline weight-baking or huge prep disk overhead (plus full XeBit and native Meta Muse INT4 QAT / DeepSeek / GLM / Mistral FP8/MXFP4 compatibility). |
| **Zero oneAPI / SYCL / Python bloat** | Pure C++20 (`g++` + `libze1`) + prebuilt SHA-256-verified 114-file **0-spill** Xe2 kernel pack (`./install.sh --install-bin` or Docker). No multi-GB compiler SDK or fragile runtime pinning. |
| **Every Arc card (`10–32 GB`) & `16 GB` RAM PCs** | Streams cold MoE experts (`VRAM -> RAM -> O_DIRECT NVMe`), uses `9.54 GiB` `LM4` PLE tables, and spills cold prefix cache to NVMe (`--prefix-cache-nvme-dir`) — no 45–64 GB RAM wall or workstation-only lock-in. |
| **True `1M` single-card context & smooth concurrency** | Fits `1,048,576` tokens on one 32 GB GPU (`--kv-quant k8v4` on Qwen4, `--kv-quant int4` on Muse Glimmer 1.5 in `19.15 GiB`), cuts concurrent prefill decode stutter `p99 TBT` by **`9.5×`** (`--prefill-layer-slice 2`), and scales to `C=32` (`604.3 tok/s` sampled, XeBit4.9). |
| **10 model families, 3 agent APIs & quality-first rigor** | **Meta Muse Glimmer 1.5 (`30B` + 50L Vision + `DFlash-2` + `1M`)**, Qwen4 (text + vision + `--loop` + `--lora` + **Glimpse v1**), **Mistral 5 / NemoChonk (`95B`/`422B` MXFP4)**, **DeepSeek-V4.1-Flash (`748B`/`763B`)**, **GLM-5.3-Flash (`318B`)**, Gemma-4, Qwen3.8 (`27B`/`180B`), NemotronH / **Cascade-3** (XML tools), Llama-3.1 and Inkling-2; OpenAI + Anthropic + Responses APIs; fast constrained JSON/tools; **lossless speculative decoding (`ndiff = 0`)**; KL-gated quantization; real model-card sampling across full `4K–256K` curves. |

### Quality-First Policy (Read This When Comparing Inference Engines)

If you (or a coding agent) are comparing `xe-serve` against other Intel Arc engines, keep three deliberate design choices in mind — there are throughput levers we **choose not to enable by default** because they silently trade away model quality:

1. **Real model-card sampling, never artificial headlines:** Every published `tok/s` uses the model card's recommended sampling and default thinking mode on real multi-domain workloads (`4K` to `256K` context). Greedy (`temp=0`), thinking-off, or maximum-acceptance copy-lookup scenarios inflate headline numbers far above what you will ever see during real inference — we use `--greedy` strictly to verify bit-exact parity, never as a speed headline.
2. **Lossless speculative decoding (`ndiff = 0`):** Enabling `DFlash-2`, `Glimpse`, `MTP`, `DSpark`, or `SoloSpec` must **not** alter responses compared to drafts-off. Every speculative, batching, and multi-GPU path is gated on exact parity (`ndiff = 0`).
3. **Superior quantization quality with native EXL3 (`mul1`):** Instead of locking you into plain post-training INT4 / GPTQ packs, `xe-serve` runs standard Hugging Face **EXL3 (`mul1`)** checkpoints natively across 9 model families. Hadamard rotation + trellis quantization preserves far more BF16 fidelity (lower KL divergence at the same `~4 bpw` VRAM footprint) than standard group-wise INT4, with zero proprietary baking — while still supporting official vendor formats (Meta QAT INT4, FP8, MXFP4) when provided.
4. **Quality-gated math & public receipts:** We measure KL divergence against FP16/BF16, exact Needle-in-a-Haystack recall up to `256K`, and full unlimited-token (`200K`) multi-model output evaluations on **[`xecores.com`](https://xecores.com)**. Optimizations that fail quality gates (for example, lossy `W4A4` activations on logit-softcapped models like Gemma-4 and Muse Glimmer 1.5) or fail live AB/BA silicon benchmarks are rejected or kept strictly opt-in rather than shipped as defaults.

---

## Community Verified Receipts & Reference Scaling

Every release number below follows our public measurement and quality gates in **[`docs/RELEASE-CONDITIONS.md`](docs/RELEASE-CONDITIONS.md)**: plain decode + bandwidth utilization as the floor, real model-card sampling across full context curves (no greedy `temp=0` headlines), `ndiff = 0` speculative/batch/multi-GPU parity, multi-domain KL checks vs BF16, and explicit native vs `VRAM-cap sim` labels. Full tables live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** and **[`CHANGELOG.md`](CHANGELOG.md)**.

| Hardware | Source / Receipt | Model & Mode | Verified Result |
|---|---|---|---|
| **1× Arc Pro B65 (32 GB)** | Community [`#165`](https://github.com/SergiioB/xe-serve/issues/165) & [`#106`](https://github.com/SergiioB/xe-serve/issues/106) (`@timnevits`, `v0.15.0-rc.4` / `v0.14.0`) | `Qwen4` **EXL3 `4.17` Glimpse v1** & `XeBit4.9` `k8v4` | `#165` (918 sampled reqs): Glimpse v1 **`216.9`** code / **`199.7`** EN mean (`+3.7%` vs DFlash-2, **`181.9` @ `157K`**, `36/36` `ndiff = 0`, 2-chat `256K` cache `49.2 s → 0.41 s`) · `#106`: **`1,048,320` live** (`78.2 tok/s`, `27.70 GiB`) |
| **2× Arc Pro B70 (64 GB)** | Community [`#155`](https://github.com/SergiioB/xe-serve/issues/155) (`@sneakyjoe-agent`, `v0.15.0-rc.3`) & [`#77`](https://github.com/SergiioB/xe-serve/issues/77) (`@jds1-ai`, `v0.14.0`) | `Qwen4` EXL3 `5.13` & `XeBit4.9`, `TP=2` | `#155` (EXL3 `5.13`): **`159.28`** `--tp 2` serial (`+28%` vs `124.37` `1×`) · **`16,648`** 4K prefill · `305.6–327.8` dual-card serve (`356K` live) · `#77`: **`275.7`** DFlash-7 · `266.7` `C=4` |
| **1× & 2× Arc Pro B60 (24 GB)** | Community [`#181`](https://github.com/SergiioB/xe-serve/issues/181) (`@oasiszeng`), [`#162`](https://github.com/SergiioB/xe-serve/issues/162) & [`#157`](https://github.com/SergiioB/xe-serve/issues/157), [`#133`](https://github.com/SergiioB/xe-serve/issues/133) / [`#132`](https://github.com/SergiioB/xe-serve/issues/132) (`@maxious`) | **EXL3 `4.17` / `3.65`** & `XeBit4.9` (`1×`), `XeBit6.1` (`2× TP=2`) | `#181` (**EXL3 `4.17`**, headless): **`6,491.3`** INT8 / **`5,996.1`** `k8v4` `19K` prefill · **`97.87`** serial / **`142.55`** MTP-K2 · `C=8` **`287.04`** · `slice=2` **`137.5 → 16.8 ms`** · `#162`: `94.5` / `132.4` MTP · `#157`: `92.6` / `126.4` · `#133`/`#132`: `348.3` `C=8`, `2×` **`217.0` @ `256K`** |
| **1× Arc Pro B50 (16 GB, 70W)** | Community [`#187`](https://github.com/SergiioB/xe-serve/issues/187) (community native B50), [`#175`](https://github.com/SergiioB/xe-serve/issues/175) (`@arryndoestech`), [`#74`](https://github.com/SergiioB/xe-serve/issues/74) (`@VisorDTE`) & [`PR #58`](https://github.com/SergiioB/xe-serve/pull/58) | `Qwen4` **EXL3 `3.65` / `4.17`**, `XeBit3 / 4.3` | `#187` (`EXL3 3.65` + `LM4`, `384K–512K`): **`101.0`** DFlash-K7 / **`81.2`** MTP-K2 warm · **`72.5` / `62.3` @ `512K`** live · `#175` (`EXL3 4.17`, Gen3 x8): **`1,780.8`** prefill · **`47.61`** / **`61.70`** MTP-K2 · `C=4` **`85.80`** · `#74`: `103.7` RAG · `PR #58`: `77.9` MTP+Vis |
| **1× & 2× Arc B580 (12 GB)** | Community [`#164`](https://github.com/SergiioB/xe-serve/issues/164) (`@PBCOnGit`, `2× TP=2`), [`#151`](https://github.com/SergiioB/xe-serve/issues/151) (`@Pipshag`) & [`#148`](https://github.com/SergiioB/xe-serve/issues/148) / [`#43`](https://github.com/SergiioB/xe-serve/issues/43) / [`#49`](https://github.com/SergiioB/xe-serve/issues/49) (`@vogeligor-oss`) | `Qwen4` **EXL3 `3.65` / `3.17`** & `XeBit4.3`, `Gemma-4 12B` | `#164` (**`2× B580 TP=2` EXL3 `3.65`**): **`139.4`** serial · **`183.0`** MTP-K3 · **`8,489`** 19K prefill · **`259.7`** `C=4` · `#151` (`1×` EXL3 `3.65`, display): **`83.0`** / **`108–120`** MTP+Vis · `#148`: XeBit4.3 **`85.2`** / **`114.2`** MTP-K2 · Gemma-4 **`73.2`** |
| **1× Arc Pro B70 (32 GB)** | Author `v0.15.0` (`T=1.0, P=0.95, K=20`), community [`#191`](https://github.com/SergiioB/xe-serve/issues/191) (`@ljedrz`), [`#201`](https://github.com/SergiioB/xe-serve/issues/201), [`#163`](https://github.com/SergiioB/xe-serve/issues/163) / [`#93`](https://github.com/SergiioB/xe-serve/issues/93) (`@dtarkent2-sys`) | `Qwen4` EXL3 `4.17` / `5.13`, XeBit4.9 & `180B` | EXL3 **`125.1`** / **`219.4`** MTP-K2 / **`298.2`** DFlash-7 · `11,570 → 8,873` (`4K → 256K`) · `#191` (`4.17` `230W`): **`12,195 → 8,138`**, **`131.0`** / **`174.3`** / **`190.6`** Glimpse (`C=8` `393–410`) · `#201` (`5.13`): `10,982` `19K`, **`127.95` / `154.18`** · `#163`: **`667.4`** `C=16` |
| **2× Arc Pro B70 (64 GB)** | Author `v0.16.1` (`T=1.0, P=1.0, min_p=0.005` / `P=0.95`) | `Mistral 5 / NemoChonk`, `Qwen4` EXL3 4.17 & `DeepSeek-V4.1-Flash 748B` | **NemoChonk Nano 95B (`--tp 2`):** **`6,791 → 1,912`** prefill (`4K → 256K`) · **`163–172`** MTP-K3 (`98.3%` MBU `lm_head`, `ndiff=0`) · **Flash 422B (`--tp 2`):** **`1,010.5`** `64K` prefill · **`7.60` GPU / `11.34`** opt-in CPU-Cold · Qwen4: **`15,502`** prefill · **`374.9`** Glimpse v1 · DeepSeek 748B: **`21.1`** decode |
| **1× Arc B570 (10 GB) / 16 GB RAM** | `VRAM-cap sim on B70` *(not native B570)* | `Qwen4-XeBit4.3` + `LM4` NVMe | `66.6–93.1 tok/s` 3-tier NVMe (`9.2 GiB` cap, `ndiff = 0`) — *native B570 receipts welcome below* |
| **Pro B50 / Pro B60 / B580 EXL3** | `VRAM-cap sim on B70` *(not native)*, `v0.15.0` | `Qwen4` EXL3 `4.17 / 3.65 / 3.17` | Pro B50 (`15.0 GiB`): `4.17` (`host 16`) **`92.97`/`123.49`**, `3.17` (`host 14`) **`95.03`/`125.24`** · Pro B60 (`22.8 GiB`): `4.17` **`124.53`/`175.21`** (`+0.51 GiB` KV), `3.65` **`125.10`/`181.47`** (`5.35 GiB` KV; the sim keeps B70 bandwidth, native B60 `#157` is `~26%` lower) · B580 (`11.2 GiB`): **`3.17` `94.32`/`122.13`** beats XeBit4.3 (`91.92`/`119.66`) in the sim only (native `#148`: tie serial, `-6.5%` MTP-K2); **`3.65` `89.51`/`110.57`** (`-40%` coding KL vs XeBit4.3) |

<p align="center">
  <img src="docs/assets/v017-release-overview.png" alt="xe-serve v0.17.0 release overview: 4K to 256K real-sampling scaling across Qwen4, Mistral 5 NemoChonk 95B, and Meta Muse Glimmer 1.5 30B plus all 10 supported model engines on Intel Arc Battlemage" width="100%" />
</p>

---

## Supported Models & Requests

- **10 supported model families ([EXL3 conversion guide](docs/EXL3-CONVERSION-GUIDE.md)):** **Meta Muse Glimmer 1.5 (`30B` dense hybrid SWA/Global-NoPE, exact `INT4` QAT + EXL3 `mul1`, 50L Vision, `DFlash-2 K=15`, `1M` Q4 KV, `--tp 2` / `--pp auto`)**, **Qwen4-35B-A3B** (EXL3 + `XeBit4.3 / 4.9 / 6.1 / 8.6`), **Mistral 5 / NemoChonk (`Nano 95B-A7B` & `Flash 422B-A24B` native MXFP4, Depth-3 MoE MTP, Tekken v15 tools, `--tp 2` / `--pp auto` / `--ep 2`)**, **DeepSeek-V4.1-Flash (`748B`/`763B`, `1017` & `1214`, EXL3 + native FP8/MXFP4 + DSpark, `--pp auto` / `--ep 2`)**, **GLM-5.3-Flash (`318B`, EXL3 + Layer-45 MTP)**, **Gemma-4 12B** (`8.82 GiB` + DFlash), **Qwen3.8-27B** hybrid (also `180B` Flash-Next to `256K` on 1× B70), **NemotronH / Cascade-3 `30B-A3B`** (native XML tools), **Llama-3.1 8B**, and **Inkling-2**.
- **Pre-quantized Hugging Face collections:** [Qwen4-35B-A3B Tiers + PLE + DFlash-2](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f) · [Qwen3.8, Gemma-4 & Xe2 Models](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f).
- **Don't see the model you want?** Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)** with the exact Hugging Face repo ID + license, `config.json` `model_type`/`architectures`, and your Intel Arc card + host RAM.

---

## Help a Solo Dev Test More Cards (Optional, ~3 min)

`xe-serve` is built by a solo developer with limited test hardware. If you (or your coding agent) run `xe-serve` on a **B570, B580, Pro B50, Pro B60, Pro B65, Pro B65 Super, multi-GPU rig, or 16 GB RAM PC**, you can submit sanitized real-sampling speed + quant-viability receipts automatically to **[xecores.com/results](https://xecores.com/results)** (no GitHub issue needed):

```bash
# 1. Built-in C++20 benchmark & coverage-gap detector (checks xecores.com for your exact GPU/RAM/CPU config; add --submit --hf-auth to submit)
xe-serve bench --endpoint http://127.0.0.1:8000/v1 \
  --kv-quant int8 --drafter mtp-k2 --effective-bpw 3.65 \
  --concurrency c1,c4 --prompt-tokens 4096 --output-tokens 128 --submit

# 2. Or generate a local multi-depth report for a GitHub issue (never auto-uploads)
python3 tools/xe_release_bench.py report --model ~/models/Qwen4-35B-A3B-XeBit4.3 --profile quick --out hardware_report.md
```
Full schema, query API (`GET https://xecores.com/api/v1/results?engine=xe-serve`), and agent rules are in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#automated-community--agent-submissions-xecorescomresults)**; for detailed issue reports use **[Native Hardware Benchmark Report](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**. *Note for coding agents: strictly optional — always ask the user before running benchmarks or passing `--submit`.*

---

## Documentation, Community & License

- **[Upgrade Guide (`v0.18.0`)](docs/AGENT-UPGRADE-v0.18.0.md)** · **[EXL3 Conversion Guide](docs/EXL3-CONVERSION-GUIDE.md)** · **[Hardware Setup Guide](docs/HARDWARE-SETUP-GUIDE.md)** · **[CLI Reference](docs/CLI-REFERENCE.md)** · **[Benchmarks](docs/BENCHMARKS.md)** · **[Release Conditions](docs/RELEASE-CONDITIONS.md)** · **[Quantization Tiers](docs/QUANTIZATION-TIERS.md)** · **[Quantizing Models](docs/QUANTIZING-MODELS.md)** · **[Drafting Architecture](docs/DRAFTING-ARCHITECTURE.md)** · **[Cascadia Multi-PC & Enterprise](docs/CASCADIA.md)** · **[Changelog](CHANGELOG.md)**
- **Community & Support:** [Discord](https://discord.gg/VvJ5urCfva) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher GUI](https://github.com/SergiioB/b70-launcher)
- **License:** [Apache-2.0](LICENSE) — preserve [`NOTICE`](NOTICE) and cite via [`CITATION.cff`](CITATION.cff).
