# Agent Upgrade Guide — `xe-serve v0.18.0`

> **Mandatory 0-spill kernel pack (`xe-serve-kernels-v0.18.0.tar.gz`, SHA-256 `a2c1b5ecb1ae257c8dbd07b041f4f09b78d61fadfcd66452a2d7922be1df0314`):** `114` required files (`38` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`; `126` files total with optional `qwen3_verify_shared_kv`, `xe2_ops_decode128`, `qwen4_tree`, and `nemochonk_vision`; `1,092` unique kernels, `0 B` spill across `bmg_g21` & `bmg_g31`, `0/42` `.spv` declaring `OpCapability Float64`).
> Run `xe-serve update` (or `git pull --ff-only && ./install.sh --install-bin`, or `bash kernels/build_all.sh` locally with `ocloc`) when upgrading from `v0.17.x` or earlier.

---

## 1. Upgrade in One Command

```bash
# Native source / prebuilt upgrade
git pull --ff-only
./install.sh --install-bin
xe-serve --version

# Or via Docker
docker pull ghcr.io/sergiiob/xe-serve:v0.18.0
```

Verify `--version` reports `0.18.0` and kernel pack `v0.18.0` (`a2c1b5ecb1ae...`).

---

## 2. What Changed in `v0.18.0`

### 1. Mistral 5 / NemoChonk EXL3 (`mul1`), `--max-concurrent 1..4` & Native Pixtral Vision
- **EXL3 (`mul1`) & shared-step batching (PR #225, `@florianhoffmann305`):** run native EXL3 NemoChonk checkpoints on a single 32 GB Battlemage card (adds required module `nemochonk_exl3_ops`) and opt into `--max-concurrent 1..4` with growable shared KV memory and MTP drafts. Fixes request-order greedy state divergence on full cache misses (`#212`).
- **Native Pixtral Vision (PR #228, `@fcourchesne`):** loads `vision_encoder.*` / `patch_merger.*` / `vision_language_adapter.*` weights via optional 7-kernel `128-GRF` module `nemochonk_vision` (`--vision-residency ram|vram`), enabling image input on OpenAI Chat, Anthropic Messages, OpenAI Responses, and CLI `--image` with content-hashed prefix-cache keys.

### 2. Muse Glimmer 1.5 EXL3 Continuous Batching & DFlash-2 Tap Fix
- **Continuous batching + joint DFlash-2 (PR #214, `@Danmoreng`):** opt-in single-GPU `--max-concurrent 2..4` for mixed text + image requests with a bounded SHA-256 image cache (`--vision-image-cache-mb`), independent INT4 KV slots, and short-decoder prefill protection. See [`docs/MUSE-BATCHING.md`](MUSE-BATCHING.md).
- **DFlash-2 `target_layer_ids` off-by-one fix (`#229`, `@florianhoffmann305`):** maps 0-based `target_layer_ids` to post-layer residuals `hidden_states[L + 1]`, recovering `+0.29` accepted tokens/step (`+4–9 tok/s`).

### 3. Ergonomics & Bug Fixes
- **1-command updater & zero-flag launcher:** `xe-serve update`, `xe-serve run --model <dir>`, `xe-serve serve --auto`, prebuilt Linux x86_64 release tarballs, and calm `:stable`/`:edge` GHCR tags.
- **Accurate SSE `ttfr` / `llama-benchy` prefill timing (`#230`, `@WizardlyBump17`):** defers the initial OpenAI chat `role: "assistant"` chunk until the first generated token arrives so streaming prefill benchmarks measure post-prefill TTFT.
- **NemotronH / Cascade-3 RTN solver provenance (`#221`, `@jds1-ai`):** records `"solver"` per shard in `xe_quant_progress.json` and warns when resuming across PyTorch and native Rust RTN solvers.
