# LiquidAI LFM3 (`1.7B`+) focused playbook

> **Jump:** §1 Architecture invariants · §2 Verified `1× B70` receipts · §3 Optimization & quantization rules

## 1. Architecture invariants

- **Layer cadence (`conv / conv / full / conv / sliding`):** read exact schedule from `config.json` fail-closed; test sliding-window boundaries (`W-1`, `W`, `W+1`) and short conv-ring speculative rollback explicitly.
- **Sandwich RMSNorm & per-head sigmoid gate:** fuse sandwich `RMSNorm + residual + RMSNorm` and attention epilogue gate only with exact scale/epsilon/reduction order; attention gate is **per head** (never per channel group).

## 2. Verified `1× Arc Pro B70` bring-up receipts (re-verify in checkout before release claims)

`4K` XMX prefill **`22,758 tok/s`** · `20K` XMX prefill **`15,585 tok/s`** (`2.67–3.46×` vs pre-XMX) · BF16 decode (`--int8-lm-head`) **`154.52 tok/s`** · greedy parity **`ndiff = 0`** · native tool calling **`45/45`** checks passing.

## 3. Xe2 optimization & quantization priorities

1. **Launch-bound small-model regime:** recorded graph replay (including window boundary + depth bucket + single-sync in-graph top-K), `KernelDispatchCache`, fused sandwich norms, and `--int8-lm-head` dominate (`XE_L0_SPIN_SYNC=1` is noise when memory-bound).
2. **Quantization:** BF16 exact reference → EXL3 **`mul1`** (`0 B` spill; `mcg` is rejected fail-closed) + W8A16 `lm_head` gated on KL vs BF16.
3. **Whole tool calling:** verify single/parallel calls, key order, reasoning split, `#203` truncation safety, and tool-choice prefill across Chat, Messages, and Responses.
