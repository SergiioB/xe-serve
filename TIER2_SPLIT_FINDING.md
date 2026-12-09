# Tier-2 system-boundary split parity — finding and reproduction

Status: accepted as a working handoff; Responsible owner: Harper Sanford; Author: X (assistant);
Date: 2026-12-05; Scope: why forcing a prefill chunk boundary at the system prompt changed model
output on xe-serve, how that was established, and how to reproduce the result.

This file is intentionally untracked. It is not shipped code and not part of any release. Its
purpose is that a later reader, human or AI, can redo the reasoning without the original
conversation. Where this file and the repository disagree, the repository is authoritative; the
commit messages and `tests/test_tier2_split_parity.py` are the shipped record.

## The defect in one sentence

A request whose system prompt is 256 tokens or longer forced a prefill chunk boundary at the exact
token count of that prompt. That count is arbitrary, so it is not a multiple of 64, and forcing a
boundary there changed the run's output even when the request restored nothing from the cache.

## The environment the numbers come from

- Inference host: an Intel Arc Pro B70 (PCI id 0xe223 per the health endpoint), two cards. Tests ran
  on card1 (`/dev/dri/renderD129`). card0 hosts a live production instance and was not touched.
  The host name and network address are omitted deliberately; substitute your own.
- Model directory `<models>/Qwen4-35B-A3B-XeBit4.9`, ngram table
  `<models>/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin`.
- Build checkout `<workdir>/xe-serve`, binary `build/xe-serve`, version 0.5.0.
- Branch `fix/tier2-split-parity` at `e4ecb0a` on fork `harpsychord/xe-serve`.
- Upstream proposal: https://github.com/SergiioB/xe-serve/pull/30

## The mechanism, step by step

Each step cites the file and the construct it rests on. Line numbers are from `e4ecb0a` and will
drift; the quoted text is the stable part.

### 1. The WY recurrence works in 64-row blocks

`kernels/qwen4_ops.cl`, `qwen4_gdn_wy_recur_c64`:

```c
for (int c = 0; c < n_chunks; ++c) {
    int t0 = c * 64;
    int L  = min(64, M - t0);
```

`n_chunks` is computed at the launch site in `src/qwen4_model.cpp` as `(M + 63) / 64`, where `M` is
the number of rows in this launch. So the block grid is anchored at the launch start and steps by 64.

### 2. Every block quantises the carried state to BF16

Top of the same loop body:

```c
// 1. Pack exact FP32 (sA, sB) -> S_bf16_t
S_bf16_t[kp0 + 0][     lane] = (uint)f32_to_bf16(sA0.s0) | ((uint)f32_to_bf16(sA0.s1) << 16);
```

The running state `sA0`/`sB0` is FP32 and is carried across blocks in registers. But at the start of
every block it is packed into a BF16 local array.

### 3. That BF16 array feeds the recurrence

Step 2 of the loop body computes the correction against it:

```c
// 2. U_corr = U - W @ S^T using 2D block reads ...
wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, LOAD_BS(kp,      0), wsA);
```

and `LOAD_BS` reads `S_bf16_t`:

```c
#define LOAD_BS(KP, VOFF) (int8)( \
    as_int(S_bf16_t[(KP)+0][(VOFF)+lane]), ...
```

`U_corr` then feeds the state update in step 4:

```c
sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buA0, sA0);
```

So the FP32 register state is not what each block corrects against. The BF16 view of it is. Which
means the row at which a block boundary falls determines which state value gets rounded, and that
rounding propagates forward.

### 4. The split was not 64-aligned

`src/qwen4_prefix_cache.hpp`, `Tier2CheckpointPlan::make`, before the fix:

```cpp
if (system_prefix_tokens >= kMinSystemPrefix && system_prefix_tokens < n_prompt) {
    p.system_len = system_prefix_tokens;
    if (cached_tokens < system_prefix_tokens) p.split_at = system_prefix_tokens;
}
```

`system_prefix_tokens` is the token count of the client's system message, computed per request in
`src/http_server.cpp` by `chat_system_prefix_tokens`. It is arbitrary.

For the suite fixture `S` came out as 1039, and `1039 % 64 == 15`. The second launch therefore starts
15 rows off the grid an unsplit run would have used, and every block after it quantises a different
state value. That count is an output of the fixture, not an input; see the fixture description under
reproduction.

### 5. The header already warned about this

`src/qwen4_prefix_cache.hpp` comment block above `Tier2CheckpointPlan`:

```
// the WY recurrence (M >= 64) works in 64-row chunks relative to the launch
// start. Every chunk cap in xe-serve is a multiple of 64, so chunk boundaries are
// invisible to a snapshot; the system boundary is not 64-aligned and has to be forced.
```

The reasoning was correct about chunk caps. The error was treating "has to be forced" as though the
forcing were free. It is not free; it is the perturbation.

## The fix

Round the split down to a multiple of 64. `Tier2CheckpointPlan::make` now:

```cpp
const int aligned = (system_prefix_tokens / 64) * 64;
if (aligned >= kMinSystemPrefix) {
    p.system_len = aligned;
    const bool will_store = !snapshot_fits || snapshot_fits(aligned);
    if (cached_tokens < aligned && will_store) p.split_at = aligned;
}
```

The block grid then matches what an unsplit run would use, so the split is numerically neutral.

Two supporting changes on the same branch:

- `a8b626b` stops `Q4PrefillCheckpoint` clamping the final chunk to `n_prompt - 1`. That clamp fired
  on every request with a cache budget. `clamp_for_save_` is now true only when the prompt is at or
  below `kTailMargin` (64), where the forced save boundary is still needed.
- `9a1e4c1` adds the `snapshot_fits` predicate so a request whose capture cannot fit the budget does
  not force a boundary at all. An unset predicate keeps the historical behaviour.

## Cost, stated plainly

The alignment loses `S mod 64` tokens of reuse, averaging 31.5 and peaking at 63 for arbitrary `S`.
It is not a gain. Before the fix a restore gave back `S` tokens; after, it gives back `S & ~63`.

What improved is that the reused state is now the state an uncached run would have produced. Before,
the cached and uncached paths gave different answers, so a warm cache changed the output.

Worst relative case is near the threshold: a system prompt of 319 tokens splits at 256 and loses 63
of 319, about twenty percent. At 1039 tokens the loss is 15, about 1.4 percent.

## Measured result

`tests/test_tier2_split_parity.py`, cache-enabled cold runs against a `--no-prefix-cache` baseline.
Labels `C0` to `C3` are the suite's four prompts, defined in the file.

| gate | before | after |
| --- | --- | --- |
| G0 vacuity | PASS, Tier-2 fired on C1, C2, C3 | PASS |
| G1 parity | FAIL, 1/4 identical, diverged C1 C2 C3 | PASS, 4/4 identical |
| G2 plan reference | PASS | PASS |
| G3 attribution | void, see below | void, see below |

Reuse reading moved from `cached=1039` to `cached=1024` on C1, C2 and C3, which is the alignment
cost showing up as expected. Those two numbers are fixture-specific; the general statement is that a
restore gives back `S & ~63` where it previously gave back `S`.

## Dead ends, so they are not re-walked

Each of these was believed at the time and is now known to be wrong or unsupported.

- **"C0 matched the baseline, so the split is innocent."** C0 is a false negative. Argmax stability
  hid the divergence on that one prompt. C1 alone on a fresh cache-enabled server diverged with
  `cached=0`, and `XE_NO_TIER2_MID=1` made it match. That pair is the real evidence.
- **"The checkpoint clamp was the only source."** It was one of two. Removing it made G2 green and
  left G1 failing. The split is a separate source.
- **"The gate on `snapshot_fits` fixes it."** It narrows the perturbation but does not remove it,
  because the first request does store a snapshot, so its split is still forced, and later requests
  restore the state that request captured under the split. Measured: G1 still failed on C1, C2, C3
  at `9a1e4c1`.
- **"G3 proves the split rather than the capture is responsible."** `XE_TIER2_NO_CAPTURE` exists only
  on `fix/vision-prefix-cache-gate`. On this branch the variable is set and ignored, the phase is
  identical to the cache phase, and a phase that refused every snapshot could not report cache hits.
  G3 is void here and the suite header says so.
- **"A 64-aligned split should be neutral, so the kernel must be boundary-sensitive somewhere else."**
  This was the long detour. Reading `qwen4_gdn_conv_silu_prefill_bf16`, the conv ring halo, and
  `attn_prefill_gqa_bf16_d256` all came back clean, which left an apparent contradiction. The
  resolution was step 3 above: the carried state is FP32 but the correction is computed against its
  BF16 view, and that view is taken per block. The grid alignment is the whole story.

## How to reproduce

The suite is `tests/test_tier2_split_parity.py` on this branch. It is self-contained: it starts its
own servers on temporary ports, drives `/v1/chat/completions`, and compares text against a
`--no-prefix-cache` baseline.

Required arguments:

- `--model` path to the model directory.
- `--ngram-table` path to the ngram table, if the model uses one.

Optional, with the values this run used:

- `--bin` defaults to `<checkout>/build/xe-serve`.
- `--kernels` defaults to `<checkout>/kernels`.
- `--device` defaults to 0. This run used 1 to avoid the card hosting the live instance.
- `--port-base` defaults to 8400. Phases take port-base, +1, +2, +3 and +4.
- `--max-seq` defaults to 8192, `--max-tokens` to 96, `--load-timeout` to 300.

Example invocation, with paths substituted:

```
python3 tests/test_tier2_split_parity.py \
  --model <models>/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table <models>/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --device 1
```

Steps taken:

1. Build on the inference host in a checkout that is not the live instance:
   `cmake --build build -j 16`.
2. Run the suite above against a free card.
3. To see the pre-fix behaviour, check out `9a1e4c1` and rebuild. G1 fails.
4. To isolate the split from the capture on this branch, set `XE_NO_TIER2_MID=1`, which keeps the
   pre-split numerics. `XE_TIER2_NO_CAPTURE` does nothing here.

### What the fixture is

The prompts are defined in the suite as module constants, not passed in, so the run is reproducible
without any local state. `SYS` is a fixed sentence repeated 60 times and `PRE` a fixed paragraph
repeated 12 times; together they render a chat system block long enough to clear
`kMinSystemPrefix`. Four prompts `C0` to `C3` share `SYS` and `PRE` and differ only in the question,
so they all force the split at the same boundary. Generation is long enough that a single changed
token or an added preamble shows up in the comparison.

The specific token count `S = 1039` quoted elsewhere in this document is an output of that fixture on
this tokenizer and model, not an input. It is reported because it makes the arithmetic concrete:
`1039 % 64 == 15`. Another tokenizer or model will produce a different `S`, and the defect and the
fix apply the same way for any `S` that is not a multiple of 64.

## What is still open

- The TTFT effect of the alignment cost has not been measured across system prompt lengths. The
  reuse number is known; the latency consequence is not.
- The production system prompt size on the live instance is unknown, so whether the worst case bites
  there is unknown.
- Deploying `81e3e51` to the live instance changes token-level output relative to the currently
  running binary for prompts with a system prompt above 256 tokens. That is a maintainer decision,
  not a code one.
- `fix/vision-prefix-cache-gate` at `1822ba6` is parked. Its V1 parity failure was most likely this
  same misalignment, but that has not been verified.

## Verification commands

- Branch and head: `git log --oneline -1` in the checkout.
- Live instance on the inference host, do not disturb: `curl -s http://<host>:8000/health`
- Upstream proposal state: `gh pr view 30 --repo SergiioB/xe-serve`