# xe-serve KV prefix cache — working status / handoff

Status: in progress; Responsible owner: Harper Sanford; Author: X (assistant); Date: 2026-12-05 (last updated); Scope: KV prefix caching for the Qwen4-35B-A3B hybrid engine in xe-serve (ADR-008).

This file is a self-contained handoff. A fresh session should be able to pick up the work from here without the prior conversation. It is a working document, not part of the shipped code; it is intentionally untracked in git.

## What the project is

xe-serve is a C++ LLM inference server for Intel Xe2 GPUs (Arc Pro B50/B60/B70, "bmg" class) built on Level Zero — no Python runtime, no Docker, no PyTorch. Upstream is `SergiioB/xe-serve`; the working fork is `harpsychord/xe-serve`.

The goal is to implement server-side KV prefix caching for the Qwen4-35B-A3B hybrid engine, per ADR-008. The intent is that this becomes a contribution/gift back to SergiioB.

## Machines and access

- Dev host: `shalim` (user `harpsychord`). This is where code is edited. Local checkout: `~/xe-serve`, branch `kv-prefill-caching`.
- Inference host: `hordak.local` (SSH as `harpsychord`; keys already set up). Two Intel Arc Pro B70 GPUs (`bmg_g31`, 30.30 GiB VRAM each), as `/dev/dri/renderD128` (card0) and `renderD129` (card1).
- On hordak:
  - `~/xe-serve` — the LIVE production instance (v0.3.4, upstream `main`), serving `192.168.50.217:8000`, GPU card0, launched via `~/xe-serve/run.sh`. **This instance hosts the assistant. Do not kill, restart, or disturb it.**
  - `~/Documents/xe-serve` — clone of the fork's `kv-prefill-caching` branch. Built with `./install.sh`. A test instance runs here on GPU card1, port 8001.
- Build on hordak: `./install.sh` — checks deps, downloads the SHA-256-verified v0.4.0 kernel pack (because `ocloc` is absent), then `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build`. Level Zero headers/loader are present. Select GPU with `--device <idx>`; `--list-devices` enumerates.

## Decisions (settled — authoritative source is docs/adr/ADR-008-kv-prefix-caching-qwen4-hybrid.md)

- Option A only: server-side prefix caching, no API change. Cache is keyed on the final prompt token ids the server already computes.
- Target engine: Qwen4-35B-A3B hybrid — the hardest of the set, chosen deliberately.
- A bounded shared pool with eviction, sized by `--kv-pool-tokens`. Not unbounded caching.
- A cache hit restores the FULL engine state at the prefix boundary, not just KV: GDN `S_state`/`conv_ring`, QSA `k_cache`/`v_cache`/`idx_raw_k_ring`/`idx_k_pool`, PLE conv ring plus committed `token_history`, the MTP layer's ring, and drafter context. A partial restore diverges from a full recompute.
- Bit-exactness is a hard gate: a cached-prefix generation must be identical to a full recompute, with fail-closed fallback to full prefill.
- Out of scope: session handles (Option B), NVMe-persistent KV (Option C), extending to the other engines.

## Done so far (branch `kv-prefill-caching`, pushed to origin)

- `85a1ba0` — ADR-008 + `KV_PREFILL_CACHING_REVIEW.md` + ADR index.
- `0ac1e28` — first implementation increment:
  - `src/kv_prefix_cache.hpp` — cache infra: chained block-hash prefix keying, bounded token pool, LRU eviction (skips pinned entries), longest-prefix lookup with collision verification. Mutex-guarded.
  - `src/qwen4_state_snapshot.hpp` — snapshot layout + size math mirroring `Qwen4Engine::alloc_scratch_and_kv` / `reset_state`, plus a save/restore interface scaffold (the device copy path is documented but NOT implemented).
  - `tests/test_kv_prefix_cache.cpp` — standalone test (no Level-Zero / GPU). Compiles and passes: insert, longest-prefix lookup at two granularities, collision miss, eviction invariant, snapshot size arithmetic.

Notable finding: a full-state snapshot at L=2048 is ~164 MiB, so per-checkpoint footprint is heavy and the bounded pool has real work to do.

## Current position

Cache infrastructure and snapshot layout exist and are unit-tested. **Nothing is wired into the engine yet.** The next work is the save/restore path and the engine wiring.

Orientation into `src/qwen4_model.cpp` (3289 lines) was in progress. Anchors found so far:
- `alloc_scratch_and_kv()` at ~line 1109 (KV + scratch allocation).
- `reset_state()` at ~line 1290 (per-session state reset).
- Engine init sequence: `load_kernels` -> `load_config_and_weights` -> `alloc_scratch_and_kv` -> `reset_state`.
- Layer launch helpers: `launch_qsa`, `launch_moe`, `launch_hc`, `launch_ple_linear`, `launch_bf16_linear`, `enqueue_lm_head`.

Layer state shapes (from the layer struct; re-confirm against code before relying on them):
- GDN: `S_state` [32,128,128] FP32; `conv_ring` [16,8192] BF16.
- QSA: `k_cache`/`v_cache` [max_seq,2,256] BF16; `idx_raw_k_ring` [64,128]; `idx_k_pool` [max_seq/4,128].
- PLE: `ple_conv_ring` [32,8192].
- Per-slot state lives in `Q4SlotState`.

Other relevant files: `src/qwen4_model.hpp` (713 lines, layer struct + `Q4SlotState`), `src/main.cpp` (3179 lines, CLI: `--device`, `--port`, `--max-seq`, `--list-devices`), `src/http_server.cpp` (1547 lines), `src/l0_runtime.hpp/.cpp` (Level Zero wrapper, device selection).

## Next steps

1. Finish orienting in `qwen4_model.cpp` / `main.cpp`: the chunked prefill loops in `forward_batch`, where `reset_state`/`reset_slot` are called, and the `Qwen4BatchScheduler` path.
2. Implement the device save/restore path (host<->device copies of the hybrid state at a prefix boundary), replacing the scaffold in `qwen4_state_snapshot.hpp`.
3. Wire the cache into the request path: lookup before prefill; on hit restore state and skip the cached tokens; insert a checkpoint after prefill. Fail closed to full prefill on any mismatch.
4. Build on hordak and test the card1 instance (port 8001) against the parity gate (cached-prefix output identical to full recompute).

## Open questions (each needs a specific resolution)

- Are GDN `raw_qkv_save` / `ab_save` per-step scratch or restorable state? (Deliberately excluded from the snapshot so far.)
- Does the QSA indexer ever read a pooled `idx_k_pool` row past the prefix?
- Drafter / DFlash-2 context rings and `kv_i8` are not covered by the snapshot layout at all.
- Pool parameters are placeholders: `block_size = 16`, `max_tokens = 32768`; the pinned/in-use guard is a `TODO`. Needs sizing against real per-token snapshot cost and a decision on eviction policy.

## Deferred ideas

- **Subagent mechanism (`/v1/agents`).** The batch scheduler (`Qwen4BatchScheduler`, `--max-concurrent 1..8`) already provides the concurrency plumbing; what's missing is an HTTP route that accepts a sub-task, routes it to a free slot, and returns the result. Discovery without mentioning it in the prompt: add the route to `/v1/capabilities` endpoints (harnesses already probe it) and/or register a `spawn_agent` tool schema so the model finds it via tool calling. Open design questions: request/response shape, sync vs streaming, whether subagents inherit the parent's guidance injection.
- Concurrency ceiling on the guidance server is set by DFlash: with `--dflash` active, `--max-concurrent` is capped at 2 (per-user ~144-158 tok/s). Dropping DFlash for `--mtp-k` unlocks `C=4` (~78-85 tok/s each, 312.9 aggregate). Pick per workload, not per version.

## Gotchas

- Do not disturb the live instance on hordak (`~/xe-serve`, port 8000, card0) — it hosts the assistant.
- Launching a background server over SSH makes the SSH command hang even though the process starts fine. Use `setsid` plus full fd redirection (`> log 2>&1 < /dev/null &`), and verify with a separate health check rather than trusting the launch command's return code.
- The test instance on card1 should be run with a reduced `--max-seq` (e.g. 32768) to leave VRAM headroom. Full `--max-seq 265000` used 30.11 of 30.30 GiB and warned of PCIe spillover; 32768 uses ~19.8 GiB.
- 2026-12-05: the owner explicitly confirmed the conversational voice profile is relaxed for this work. The operational guidance set (decision-record format, reply headers, memory authorization) still applies.

## How to verify current state

- Git: `git -C ~/xe-serve branch --show-current` and `git -C ~/xe-serve log --oneline -3`.
- hordak live instance: `curl -s http://192.168.50.217:8000/health`.
- hordak test instance: `curl -s http://192.168.50.217:8001/health`.
- Cache unit test (no GPU needed): `g++ -std=c++20 -Wall -Wextra -I src -o /tmp/kvc tests/test_kv_prefix_cache.cpp && /tmp/kvc`.