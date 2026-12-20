# Contributing to `xe-serve`

Thanks for helping build native Intel Arc Battlemage inference! Because `main` iterates rapidly across 10 model engines and 19 static CI gates, this guide shows how to land PRs cleanly on your first push without rebase churn.

## 1. Run the 1-Command Pre-Flight Locally (No GPU Required)

Every PR must pass the exact same CPU + static gates that GitHub Actions runs:
```bash
./scripts/check-pr.sh
```
This runs (all GPU-free, takes ~1–2 minutes with `ninja`/`ccache`):
1. `tests/audit_static.py` (all 19 static gates: ABI parity, 0-spill coverage, SPDX headers, `<= 900`-line header budget, DMA lifetimes, hot-decode sync ban, CLI/env doc parity, IGC 2.28 `2d_block_write` safety, privacy hygiene).
2. `tests/test_kernel_manifest.py`, `tests/test_engine_parity_matrix.py`, `tests/test_install_pack_pin.py`, `tests/test_kernel_spill_gate.py`.
3. Every C++20 CPU unit suite (`-O2 -Wall -Wextra -Werror`) and Python CPU suite in `tests/cpu_suites.py`.

## 2. Low-Churn Areas (Best Places to Contribute Without Merge Conflicts)

If you want a PR that merges cleanly without colliding with fast kernel/engine work:
- **CLI & developer tooling:** `tools/` (`xe_census.py`, `xe_check_hf_quant.py`, `xe_release_bench.py`, quantizers), `src/xecores_bench.{hpp,cpp}`, `src/updater.hpp`, `src/auto_profile.hpp`.
- **HTTP protocols & clients:** `src/anthropic_api.hpp`, `src/responses_api.hpp`, `src/proto_common.hpp`, `src/agent_launcher.hpp`, `src/launcher_server.cpp`.
- **Tokenizers & tool-call parsers:** `src/tokenizer.cpp`, `tests/test_*_tokenizer*.py`.
- **CPU unit tests & fuzz/edge-case coverage:** add `tests/test_<feature>_cpu.cpp` (or `.py`) and register it in `tests/cpu_suites.py` (Gate 12 enforces CI wiring).
- **Hardware receipts & docs:** `docs/HARDWARE-SETUP-GUIDE.md`, `docs/BENCHMARKS.md`, community card reports (`B570`, `B580`, `Pro B50`, `Pro B60`, `Pro B65`).

## 3. Core PR Rules

- **SPDX header required** on every new source/script/test file:
  ```cpp
  // SPDX-License-Identifier: Apache-2.0
  // Copyright 2026 xe-serve contributors
  ```
- **Keep new headers `<= 900` lines** (put heavy implementations in `.cpp` files; Gate 10 enforces this).
- **Document every new CLI flag or `XE_*` env var** in [`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md) (Gate 15 enforces this).
- **Register every new test** in `tests/cpu_suites.py` (Gate 12 enforces this).
- **Kernel PRs (`kernels/*.cl`):** must pass `./kernels/build_all.sh` with **`0 B` register spills** on BOTH `bmg_g21` and `bmg_g31`, never pass `(private T*)&vector` to `intel_sub_group_2d_block_write*` (use `ushort arr[8]`; Gate 19 enforces this), and prove `ndiff = 0` greedy parity.
- **Benchmarks:** always measure with **real model-card sampling** across the context curve (`4K → 64K+`), never greedy `temp=0` headline speed numbers.
- **Privacy hygiene:** no personal host paths (`/home/<user>/...`), LAN IPs, tokens, or credentials in code, tests, or commit messages (Gate 7 enforces this).
