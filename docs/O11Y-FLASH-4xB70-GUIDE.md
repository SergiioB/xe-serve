# Deploying `grafanalabs/o11y-1-flash` on `xe-serve v0.14.1+` (2× / 4× Intel Arc Pro B70)

This guide documents the end-to-end conversion and deployment pipeline for running Grafana Labs' **`grafanalabs/o11y-1-flash`** (`Qwen3.5` / `Qwen3.8-27B` hybrid 48× Gated-DeltaNet + 16× gated Full-Attention + embedded MTP head) on **`xe-serve v0.14.1+`** with **2× or 4× Intel Arc Pro B70 (`32 GiB` / `30.30 GiB` usable Level-Zero VRAM per GPU)**.

### What `xe-serve v0.14.1` Provides for This Setup
- **78-file `v0.14.0` 0-spill Xe2 AOT kernel pack** (`bf2708b37bb85fe5dec639e72528fc4a7d181d0c701989f335736b4847f13133`) + load-time **runtime 0-spill hardware gate** (`zeKernelGetProperties().spillMemSize == 0`).
- **8-bit `int8_had128` (`XeBit8.6` / `XeBit5.8`) path in `Qwen3HybridEngine`** (`W8A16` decode/verify + `W8A8` prefill via `qwen4_i8_tiers_decode128`) plus full-vocab `--tp 2` + `--mtp-k 3` sampled Top-K drafting.
- **0-spill `sk8_wgn1` dense verify kernels** for `Qwen3Hybrid` (faster speculative verify on 4-bit `XeBit5.8` / `XeBit4` projections) + `DSpine` `M <= 16` drafter support.
- **`XE_STRUCTURED_SPEC=1`** opt-in structured-output speculative acceleration, **`--default-max-tokens`** serve output cap, and **stateful `/v1/responses` continuations** (`previous_response_id`).

---

## 1. Design Summary & Why BF16 -> `XeBit8.6` Wins

| Design Choice | Decision | Technical Rationale |
|---|---|---|
| **Source Checkpoint** | [`grafanalabs/o11y-1-flash`](https://huggingface.co/grafanalabs/o11y-1-flash) (`BF16`, rev `fa9d1604...`) | Avoids double quantization noise (`BF16 -> FP8 E4M3 -> INT8/INT4`) and preserves embedded `mtp.*` speculative decoding weights (`o11y-1-flash-fp8` omits or pre-quantizes tensors for vLLM/SGLang). |
| **Context Window** | **`262,144` tokens (256K native)** | Matches the model's trained `max_position_embeddings = 262144` (`rope_theta = 10,000,000`, `partial_rotary_factor = 0.25`) with zero RoPE extrapolation degradation. Because 48 of 64 layers are linear-attention GDN (constant recurrent state), full 262,144 uncompressed **BF16 KV cache** across the 16 full-attention layers takes only **16.0 GiB total (`8.0 GiB/GPU` under `--tp 2`)**. |
| **Primary Quality Tier** | **`XeBit8.6` (`--tier 8.6`)** | Uses `int8_had128` (`W8A16` decode/verify + `W8A8` prefill via `xe-serve`'s precompiled `bmg_g31` 0-spill Xe2 kernels) across **all 64 layers** (`41.06 dB` measured mean SQNR across `496` rotated modules vs BF16 — near-lossless). |
| **Topology on 2× / 4× B70** | **`--tp 2` on 2× B70** (`--devices 0,1`, plus optional 2nd replica on `2,3`) | `Qwen3HybridEngine` natively supports `--tp 2` (`Hkv = 4` splits into `2` KV heads/GPU) over direct P2P VRAM, allocating `26.29 GiB` (Rank 0 incl. MTP) and `23.39 GiB` (Rank 1) out of `30.30 GiB` usable at full `262,144` BF16 context. |

---

## 2. VRAM Budget & Verified `2× Arc Pro B70` Performance (`--tp 2`, `--max-seq 262144 --kv-quant bf16`)

| Tier (`--tier`) | Attention & GDN (LoRA-adapted) | MLP (`gate`/`up`/`down`, frozen) | Disk Size | Per-GPU VRAM @ 262K BF16 KV (`--tp 2`) | Free Headroom (`30.30 GiB` usable) |
|---|---|---|---|---|---|
| **`8.6` (`XeBit8.6` Max)** | 8-bit `int8_had128` | 8-bit `int8_had128` | **28.23 GiB** (`18` shards) | **`26.29 GiB` (R0) / `23.39 GiB` (R1)** | **`4.01 GiB` (R0) / `6.91 GiB` (R1)** |
| **`5.8` (`XeBit5.8` Ultra)** | 8-bit `int8_had128` (100% of LoRA targets) | 4-bit `XeBit4` (`g16`) | ~19.7 GiB | **~21.6 GiB (R0) / ~18.7 GiB (R1)** | **~8.7 GiB / ~11.6 GiB** |
| **`4.0` (`XeBit4` Standard)** | 4-bit `XeBit4` (`g16`) | 4-bit `XeBit4` (`g16`) | ~16.5 GiB | **~20.0 GiB (R0) / ~17.1 GiB (R1)** | **~10.3 GiB / ~13.2 GiB** |

*(Rank-0 VRAM includes the full-vocab INT8 MTP draft head + `mtp.layers.0` + 262K MTP KV cache; both ranks include 48-layer FP32 GDN state, 8.0 GiB/GPU 262K BF16 KV cache, and prefill/verify scratch.)*

### Verified Native Hardware Throughput (`2× Intel Arc Pro B70`, `bmg_g31`, real model-card sampling `T=1.0, P=0.95, K=20`)
- **`DFlash-2 K=7` Block Drafter (`--no-mtp --dflash2 ... --dflash2-lmhead ...`, `--max-seq 262144 --kv-quant bf16`, `seed=42`, `384` tok):** **`80.48 tok/s`** decode (`2.90 tok/step`, `3.96 ms` 7-token block draft, **`25.01 GiB` Rank 0 / `23.39 GiB` Rank 1** VRAM — `1.28 GiB` less Rank-0 VRAM than MTP).
- **Embedded `MTP-K3` Drafter (`--max-seq 262144 --kv-quant bf16 --mtp-k 3`, `seed=42`, `384` tok):** **`1,111.4 tok/s`** prefill (`301` tok in `270.8 ms`), **`68.22 tok/s`** decode (`61.7%` MTP-K3 acceptance, `2.84 tok/step`, `d0=85%, d1=68%, d2=72%`).
- **Live HTTP `/v1/chat/completions` Parallel XML Tool-Call Request (`578` prompt tok, `449` completion tok, `MTP-K3`):** **`1,771.0 tok/s`** prefill (`326.4 ms`), **`65.97 tok/s`** decode (`59.4%` MTP-K3 acceptance).
- **Exactness (`ndiff`):** `ndiff = 0` greedy parity verified across `--mtp-k 0`, `--mtp-k 3`, and `--dflash2` (`109.09 tok/s` exactness-only PromQL greedy parity check).

---

## 3. Quick Start (Preconverted Download or Self-Conversion)

### Fast Path: Preconverted `XeBit8.6` Checkpoint (Zero Python / PyTorch Required)
A ready-to-run, SHA-256-manifested `XeBit8.6` checkpoint is published at [`SebaKremer/o11y-1-flash-XeBit8.6`](https://huggingface.co/SebaKremer/o11y-1-flash-XeBit8.6):

```bash
./install.sh

hf download SebaKremer/o11y-1-flash-XeBit8.6 \
  --revision b13259bc890033ce7bf325eb98cf7d1075687952 \
  --local-dir /path/to/models/o11y-1-flash-XeBit8.6

./build/xe-serve inspect /path/to/models/o11y-1-flash-XeBit8.6 --verify-sha256

# Optional DFlash-2 K=7 block drafter (+18% sampled decode speed, 1.28 GiB lower Rank-0 VRAM):
hf download SebaKremer/o11y-1-flash-DFlash2-XeBit4 \
  --local-dir /path/to/models/o11y-1-flash-DFlash2-XeBit4
```

### Self-Conversion Path (From Upstream `grafanalabs/o11y-1-flash` BF16)

#### Prerequisites
- Ubuntu 24.04+ / Linux kernel 6.12+ with Intel Xe KMD, Intel Compute Runtime (`libze1`, `libze-dev`, `intel-opencl-icd`, `libze-intel-gpu1`), `cmake`, `g++` (C++20).
- Python 3.10+ (for the one-time offline conversion only — no GPU required during conversion; `xe-serve` itself is a pure C++20 binary):
  ```bash
  python3 -m venv ~/venv-xebit
  source ~/venv-xebit/bin/activate
  pip install --upgrade pip torch numpy safetensors huggingface_hub
  ```

#### Step-by-Step Conversion & Verification

1. **Build `xe-serve` (automatically fetches & verifies the prebuilt 78-file `bmg_g31` kernel pack — no `ocloc` required):**
   ```bash
   ./install.sh
   ```

2. **Download `grafanalabs/o11y-1-flash` (merged BF16):**
   ```bash
   hf download grafanalabs/o11y-1-flash \
     --revision fa9d1604b16a9f6bbbca0604132d75925a3a186c \
     --local-dir /path/to/models/o11y-1-flash-bf16
   ```

3. **Convert to `XeBit8.6` (verifies source `SHA256SUMS`, runs Hadamard-128 round-trip SQNR gates, writes `tensor_sha256_manifest.json`):**
   ```bash
   python3 tools/quantize_o11y_flash_xebit.py \
     --src /path/to/models/o11y-1-flash-bf16 \
     --dst /path/to/models/o11y-1-flash-XeBit8.6 \
     --tier 8.6
   ```
   *(For the LoRA-aware hybrid tier, pass `--tier 5.8`; for 4-bit, pass `--tier 4.0`.)*

4. **Audit the converted checkpoint before serving:**
   ```bash
   python3 tools/xe_census.py /path/to/models/o11y-1-flash-XeBit8.6
   ./build/xe-serve inspect /path/to/models/o11y-1-flash-XeBit8.6 --verify-sha256
   ```

5. **Optional — Convert 5-Layer `DFlash-2` Block Drafter (`incoai/Qwen3.8-27B-DFlash2` + 64K `o11y-1-flash` compact `lm_head`):**
   ```bash
   hf download incoai/Qwen3.8-27B-DFlash2 \
     --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 \
     --local-dir /path/to/models/Qwen3.8-27B-DFlash2-bf16

   python3 tools/quantize_o11y_dflash2_xebit4.py \
     --drafter-src /path/to/models/Qwen3.8-27B-DFlash2-bf16 \
     --target-model /path/to/models/o11y-1-flash-XeBit8.6 \
     --dst /path/to/models/o11y-1-flash-DFlash2-XeBit4 \
     --compact-vocab 65536
   ```

---

## 4. Production Serving on 2× (or 4×) Arc Pro B70

### Recommended: `DFlash-2 K=7` Block Drafter (`--tp 2` on GPUs `0,1`, port `8000`)
```bash
./build/xe-serve serve \
  --model /path/to/models/o11y-1-flash-XeBit8.6 \
  --tp 2 --devices 0,1 \
  --max-seq 262144 \
  --kv-quant bf16 \
  --no-mtp \
  --dflash2 /path/to/models/o11y-1-flash-DFlash2-XeBit4 \
  --dflash2-lmhead /path/to/models/o11y-1-flash-DFlash2-XeBit4/o11y_c_lmhead_64k.safetensors \
  --default-max-tokens 16384 \
  --served-model-name grafanalabs/o11y-1-flash \
  --host 0.0.0.0 --port 8000
```

### Self-Contained Alternative: Embedded `MTP-K3` (`--tp 2` on GPUs `0,1`, port `8000`)
```bash
./build/xe-serve serve \
  --model /path/to/models/o11y-1-flash-XeBit8.6 \
  --tp 2 --devices 0,1 \
  --max-seq 262144 \
  --kv-quant bf16 \
  --mtp-k 3 \
  --default-max-tokens 16384 \
  --served-model-name grafanalabs/o11y-1-flash \
  --host 0.0.0.0 --port 8000
```

### Optional Second Replica (GPUs `2,3` on a 4× B70 host, port `8001`)
```bash
./build/xe-serve serve \
  --model /path/to/models/o11y-1-flash-XeBit8.6 \
  --tp 2 --devices 2,3 \
  --max-seq 262144 \
  --kv-quant bf16 \
  --mtp-k 3 \
  --default-max-tokens 16384 \
  --served-model-name grafanalabs/o11y-1-flash \
  --host 0.0.0.0 --port 8001
```

*(Note: `generation_config.json` from `grafanalabs/o11y-1-flash` is loaded automatically at startup: `temperature=1.0`, `top_p=0.95`, `top_k=20`.)*

---

## 5. `O11y-1 Flash` Chat Template, Reasoning Effort & Tool Calling

`xe-serve` auto-detects `O11y-1 Flash` from `chat_template.jinja` / `tokenizer_config.json` and renders prompts byte-for-byte identical to Grafana's Jinja template:

- **Mandatory Observability & Dashboard System Rules:** Automatically appended to the end of the `system` turn whenever thinking is enabled (enforcing PromQL/LogQL/TraceQL aggregation over manual arithmetic, classic Grafana dashboard JSON rules, `${var}` brace syntax, and query validation before save).
- **Reasoning Effort Tiers (`reasoning_effort` in `/v1/chat/completions` or `--reasoning-effort` CLI):**
  - Omitted or `"medium"` *(default)*: Standard O11y-1 Flash thinking depth (no extra effort sentence).
  - `"low"` / `"minimal"`: Brief, focused thinking sentence.
  - `"high"` / `"max"` / `"xhigh"`: Deep validation & alternatives (`xhigh` sentence, recommended by Grafana for complex multi-datasource root-cause investigations).
  - `"off"` or `"enable_thinking": false`: Closes `<think>\n\n</think>\n\n` immediately.
- **Native XML Tool Calling (`mcp-grafana` compatible):** Renders OpenAI `tools` in Qwen3.8 `<tools>...</tools>` + `<function=...><parameter=...>...</parameter></function>` XML format, groups consecutive `role="tool"` turns into `<tool_response>` blocks, and streams parsed OpenAI `tool_calls` JSON back to clients.

### Smoke-Test Request (`curl`)
```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "grafanalabs/o11y-1-flash",
    "reasoning_effort": "medium",
    "messages": [
      {"role": "user", "content": "Write a PromQL query for the 5-minute 5xx error ratio by service on http_requests_total."}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "query_prometheus",
          "description": "Execute an instant or range PromQL query",
          "parameters": {
            "type": "object",
            "properties": {
              "expr": {"type": "string"},
              "datasourceUid": {"type": "string"}
            },
            "required": ["expr"]
          }
        }
      }
    ]
  }'
```
