# Upgrading `xe-serve` (From Any `v0.14+` Release)

`xe-serve` moves fast, so upgrading is designed to take **one command** and **zero weight re-downloads**.

## 1. One-Command Upgrade

### From a git checkout (source build)
```bash
xe-serve update
# or directly inside the repo:
./install.sh --update
```
- Checks the latest stable release on GitHub.
- Fetches the tag, verifies the SHA-256 kernel pack (skips download if your pack is unchanged), and runs an incremental Release rebuild.
- Use `--check` to see what's new without changing anything, or `--pre` to opt into release candidates (`-rc.N`).

### Without `cmake` / `g++` (prebuilt Linux x86_64 bundle)
Every release automatically attaches a SHA-256-verified `xe-serve-<tag>-linux-x86_64.tar.gz` bundle (portable x86-64-v2 binary + all 0-spill Xe2 AOT kernels):
```bash
xe-serve update --prebuilt
# or from scratch:
curl -fsSL https://raw.githubusercontent.com/SergiioB/xe-serve/main/install.sh | bash -s -- --update --prebuilt
```

### Docker (`ghcr.io/sergiiob/xe-serve`)
```bash
docker pull ghcr.io/sergiiob/xe-serve:stable   # calm stable track (same as :latest)
docker pull ghcr.io/sergiiob/xe-serve:edge     # optional pre-release (-rc.N) track
```
The image runs as the non-root `xe` user. Keep passing `--device /dev/dri` plus the host render node's numeric group, for example `--group-add "$(stat -c %g /dev/dri/renderD128)"`, so the GPU remains accessible without `--user root`.

For cache files, set `XE_SERVE_CACHE_DIR` or `XDG_CACHE_HOME` to a mounted volume or an ephemeral directory. Do not set `HOME` to the source tree: that writes `.cache/` into the checkout.

---

## 2. Stop Chasing Launch Flags: Use `xe-serve run`

Instead of updating 8–12 CLI flags every time we add a faster kernel or better KV/multi-GPU default, run:
```bash
xe-serve run --model /path/to/your-model --port 8000
# equivalent to: xe-serve serve --model /path/to/your-model --auto --port 8000
```
- Automatically maps your Intel Arc GPUs, VRAM, host RAM, and model checkpoint via `xe-serve doctor`.
- Applies optimal `--tp`/`--pp`, `--kv-quant`, `--max-seq`, `--moe-host-gb`, and `--mtp-k` defaults and prints the exact `[auto-profile]` flags it chose.
- Any flag you pass explicitly (e.g. `--max-seq 65536` or `--port 8080`) always overrides the auto-profile.
- When you upgrade `xe-serve`, your exact same `xe-serve run` command automatically inherits new defaults.

---

## 3. Compatibility Matrix (`v0.14.0` → Latest)

| Question | Answer |
|---|---|
| **Do I need to re-download model weights?** | **No.** All EXL3 (`mul1`), XeBit, MXFP4, FP8, and Meta Muse QAT INT4 weights remain 100% compatible across versions. |
| **Do I need to re-download the kernel pack manually?** | **No.** `install.sh` / `xe-serve update` compares `kernels/.src_sha256` and only fetches a new SHA-256-verified pack when `.cl` kernels changed. |
| **Did my OpenAI / Anthropic / Responses client break?** | **No.** `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` remain backwards-compatible across the `v0.x` line. |
| **Which release channel should I track?** | Stay on **Stable** (`Latest` / `:stable`) for daily use; only pull `-rc.N` (`:edge`) if you want early access to a new model family before full qualification. |

## 4. Deep Version-by-Version Notes
Need low-level engineering receipts or kernel SHA-256 tables for a specific hop? See the per-release `docs/AGENT-UPGRADE-v0.*.md` guides and [`CHANGELOG.md`](../CHANGELOG.md).
