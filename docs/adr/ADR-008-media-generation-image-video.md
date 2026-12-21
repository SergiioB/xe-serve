# ADR-008: Native Image & Video Generation in `xe-serve` (Integrating `xe-imagen`)

- **Status:** Proposed
- **Date:** 2026-12-20
- **Reference implementation:** [`Danmoreng/xe-imagen`](https://github.com/Danmoreng/xe-imagen) (Apache-2.0, C++20, Intel Level-Zero + Xe2 OpenCL XMX)

---

## 1. Context & Motivation

`xe-serve` already delivers standalone C++20 Level-Zero LLM + Vision-input serving across 10 text/multimodal families on Intel Arc Battlemage (`bmg_g21` / `bmg_g31`) with zero Python, oneAPI, or SYCL dependencies.

[`xe-imagen`](https://github.com/Danmoreng/xe-imagen) (by `@Danmoreng`) proves the exact same architecture works for native local image generation on Battlemage — sharing `L0Runtime`, XMX W8A8/BF16 projections, 0-spill Battlemage OpenCL kernels, and an embedded browser Studio UI — while beating stock ComfyUI XPU by **2–3×** with near-identical perceptual fidelity (`SSIM ~0.990`, `LPIPS ~0.004` on Ideogram 4.6 Dev `1152×768`: `10.32 s` Quality / `6.41 s` Speed vs `~19.8 s` ComfyUI on `1× Arc Pro B70`; plus FLUX.3 Image Klein and Anima Turbo 1.2B).

Users should not need two separate daemons, two ports, two model managers, or manual GPU memory juggling to run local LLMs and local image (and later video) generation on an Intel Arc workstation.

---

## 2. Target User Flow (Zero-Friction UX)

### One-command CLI
```bash
# Text-to-image (auto-detects GPU, downloads/validates manifest, saves PNG)
xe-serve image --model ~/models/flux3 "a watercolor of Venice at dusk" -o venice.png

# Reference-guided edit
xe-serve image --model ~/models/ideogram --edit photo.png "replace sky with sunset" -o sunset.png

# Unified server: LLM + OpenAI Images API + embedded Studio on ONE port
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 \
  --image-model ~/models/flux3 --port 8000
# -> OpenAI /v1/chat/completions, /v1/images/generations, /v1/images/edits
# -> Browser Studio UI at http://127.0.0.1:8000/studio

# 2x GPU rig: zero-swap concurrent LLM (GPU 0) + Image Studio (GPU 1)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --device 0 \
  --image-model ~/models/flux3 --image-device 1 --port 8000
```

### Phase 2 (Video Generation — Same Pattern)
```bash
xe-serve video --model ~/models/wan2.2 "camera pans across a misty fjord at sunrise" --frames 81 -o fjord.mp4
# HTTP: POST /v1/videos/generations (async job polling via GET /v1/videos/{id})
```

---

## 3. Architecture & Module Boundaries

Keep diffusion/media generation cleanly decoupled from the 10 autoregressive LLM engines so LLM decode paths and compile times pay zero overhead:

| Layer | Directory / Files | Responsibility |
|---|---|---|
| **Shared GPU Runtime** | `src/l0_runtime.{hpp,cpp}` | Single Level-Zero context, command lists, `KernelDispatchCache`, `spillMemSize == 0` gate |
| **Unified Residency** | `src/media/media_residency.hpp` | Coordinates single-GPU sleep/evict (`LLM <-> Image <-> Video`) or dedicated `--image-device` pinning |
| **Media Registry & Contract** | `src/media/media_registry.hpp` | Model-agnostic trait (`configure`, `validate_manifest`, `memory_plan`, `render`) — CPU-testable without GPU |
| **Image Backends (Phase 1)** | `src/media/backends/{ideogram,flux3,anima}/` | Ideogram 4.6 Dev, FLUX.3 Image Klein, Anima Turbo 1.2B (from `xe-imagen`) |
| **Video Backends (Phase 2)** | `src/media/backends/{wan,ltx}/` | 3D RoPE DiT + tiled spatiotemporal 3D VAE + MP4/WebM muxer (reuses text encoders, XMX GEMMs, FlowMatch integrators) |
| **HTTP & Studio Surface** | `src/http_server.cpp`, `src/media/image_api.hpp` | OpenAI `/v1/images/generations`, `/v1/images/edits`, `/v1/options`, plus embedded Studio UI in `xe-serve launcher` |
| **Optional Kernel Modules** | `kernels/imagen_*.cl` (`OPTIONAL_KERNEL_STEMS`) | Built by `kernels/build_all.sh` with `0 B` spill gate on `bmg_g21` & `bmg_g31`; optional so LLM-only users never break |

### Single-GPU Coexistence Policy (`MediaResidencyManager`)
1. **Dedicated GPU (`--image-device != --device`):** Both LLM and Image backend stay resident concurrently with zero swap latency.
2. **Shared Single GPU (`1× B50/B60/B65/B70`):** Mutual-exclusion residency slot with automatic GPU Sleep:
   - Incoming `/v1/images/generations` cleanly suspends the resident LLM (via existing `/v1/unload` residency lifecycle), loads/renders the image backend, and keeps it warm until an LLM request arrives (or idle GPU Sleep timeout triggers).
   - Optional `--keep-enhancer` retains a small prompt-enhancer model only when `memory_plan()` proves both fit inside usable VRAM.

---

## 4. Phased Rollout Plan

1. **Phase 1A — Core Integration (Image CLI + OpenAI `/v1/images/*`):**
   - Bring in `xe-imagen` (`@Danmoreng`) preserving full git authorship and Apache-2.0 `NOTICE` attribution.
   - Deduplicate `L0Runtime` and register `xe-imagen`'s OpenCL modules in `OPTIONAL_KERNEL_STEMS` (`kernels/build_all.sh` 0-spill gate).
   - Wire `xe-serve image` CLI and OpenAI `/v1/images/generations` + `/v1/images/edits` into `http_server.cpp`.
2. **Phase 1B — Unified Residency & Embedded Studio:**
   - Wire `MediaResidencyManager` into `/v1/residency` so single-GPU rigs swap LLM ↔ Image automatically without OOM.
   - Embed Studio UI tab inside `xe-serve launcher --open`.
3. **Phase 2 — Video Generation (`xe-serve video` & `/v1/videos/generations`):**
   - Reuse `media_registry.hpp`, `media_residency.hpp`, XMX W8A8/FP8/BF16 GEMM launchers, and FlowMatch schedulers.
   - Add 3D RoPE + chunked/tiled spatiotemporal 3D VAE + async job queue (`POST /v1/videos/generations`, `GET /v1/videos/{id}`).
   - Enforce the same paired quality & timing gate as `xe-imagen/benchmarks/PAIRED.md` (cold page cache, deterministic reference SSIM/LPIPS/FVD, `0 B` spill).
