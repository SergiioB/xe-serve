---
name: xe-serve-release-visuals
description: Use when creating or reviewing xe-serve release charts, social launch cards, README graphics, ffmpeg demo videos, or social/release announcements — covering the canonical 3200x1800 5-layer glassmorphic HTML/SVG design system, 4-quadrant inspection, and 6 hard truth/provenance gates.
---

# xe-serve release visuals & consumer storytelling

> **Jump:** §1 Canonical `3200×1800` 5-layer glassmorphic pipeline · §2 Visual tokens & 3-panel launch-card anatomy · §3 Six hard truth & visual gates · §4 Release asset kit & plain-text social copy rules

Every asset must be understood by an Intel Arc owner in **5 seconds** (one takeaway, plain-English headline, honest Win-vs-Lose trade-offs) while upholding `xe-serve-contracts §6`.

## 1. Canonical rendering pipeline (NEVER fall back to flat-navy `1440×860` boxes or `matplotlib` walls)

- **Static Launch & Systems Cards (`1600×900` @ `2×` DPI = `3200×1800` 16:9 HTML/CSS + inline SVG → headless Chromium):**
  Author self-contained HTML/SVG templates in an untracked scratch folder and load every number directly from verified receipts (`docs/BENCHMARKS.md`, `CHANGELOG.md`, `tools/xe_release_bench.py` JSON), never hand-invented:
  ```bash
  chromium --headless=new --disable-gpu --no-sandbox --hide-scrollbars --no-first-run --disable-extensions \
    --font-render-hinting=none --force-device-scale-factor=2 --window-size=1600,900 \
    --virtual-time-budget=2000 --screenshot=out/<name>.png file:///abs/path/to/card.html
  ```
- **Mandatory 4-quadrant full-res inspection slices** (run immediately after Chromium render so every pixel is audited at native 2× resolution):
  ```python
  from PIL import Image
  im = Image.open("out/<name>.png"); W, H = im.size  # must be (3200, 1800)
  im.resize((W//2, H//2), Image.LANCZOS).save("out/<name>_small.png")
  for tag, box in [("tl",(0,0,W//2,H//2)),("tr",(W//2,0,W,H//2)),("bl",(0,H//2,W//2,H)),("br",(W//2,H//2,W,H))]:
      im.crop(box).save(f"out/<name>_q_{tag}.png")
  ```
- **Motion explainers (`ffmpeg` `.mp4` + 2-pass palette `.gif` for zero-stall prefill / warm-cache pacing):**
  ```bash
  ffmpeg -y -framerate 30 -i frames/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart demo.mp4
  ffmpeg -y -framerate 20 -i frames/f_%04d.png -vf "scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" demo.gif
  ```

## 2. Canonical 5-layer atmosphere & glassmorphic tokens (`v0.15+` standard)

| Role | Token / Value | Usage |
|---|---|---|
| Base canvas & 5-layer atmosphere | `#0B0E13` + 4 radial glows (`cobalt .30`, `teal .20`, `amber .13`, `cobalt .10`) + masked `22px` dot grid + `feTurbulence` grain overlay | Depth without clutter — never flat solid `#090D14` boxes |
| Glass card surface | `rgba(17,21,30,.70)`, `1px solid rgba(255,255,255,.075)`, `border-radius: 14px`, `backdrop-filter: blur(8px)`, specular top highlight `inset 0 1px 0 rgba(255,255,255,.10)` | Main panels; `44px` horizontal / `34px` top page padding |
| Typography | `Adwaita Sans / Inter` (`font-feature-settings: "tnum" 1,"cv11" 1`) + `JetBrains Mono` (`font-variant-ligatures: none`) | Zero ligature mangling on `<tool_call>`, `<|think|>`, `--tp 2` |
| Ink hierarchy | `--ink #EEF2F7`, `--ink2 #A7B3C6`, `--ink3 #6B788D`, gradient headline `.l2` (`#C9D6EE → #9FB4D8 → #E7C9A6`) | High contrast; pills MUST set `white-space: nowrap` |
| Semantic accents | Cobalt `#4F7DFF` (prefill / multi-GPU) · Mint `#2DD4BF` (decode / 1M ctx / XMX) · Copper `#E0954A` (tier-1 / secondary series / community) · Emerald `#34D399` (`NATIVE SILICON` / `REAL SAMPLING`) · Amber `#F59E0B` (`VRAM-CAP SIM`) · Coral `#F43F5E` (stalls / rejected NC2) | Direct endpoint labels on smooth Fritsch-Carlson monotone cubic curves — no detached legends |

**Launch-Card Anatomy (`1600×900` @2×):**
1. **Header (`150px`):** Rotated 4-tile Xe diamond emblem + `xe-serve` wordmark + version pill + eyebrow; crisp 2-line `h1` (line 1 bold outcome + line 2 metallic gradient); right-aligned 3-pill provenance stack (`REAL SAMPLING · ZERO GREEDY`, `0 B SPILL · N KERNELS · M GATES`, `NATIVE SILICON + COMMUNITY`).
2. **Main body (`626–636px`):** Either **3-panel Launch Card** (Left `904px`: Panel `01` full-context stacked prefill/decode curves + right KPI column; Right column: Panel `02` architecture/tier diagram + 4 feature badges over Panel `03` 3×2 Native Silicon Receipt tiles) OR **3×2 Systems Architecture Card** (6 glass cards with top kicker/tag, 3 crisp bullets, bottom stat bar).
3. **Footer (`bottom: 18–20px`):** Left 2–3 line reproducible disclosure (models, exact sampling tuples, provenance, pack SHA-256); right receipts + license + `github.com/SergiioB/xe-serve`.

## 3. Six mandatory truth & visual inspection gates (HARD RULES)

1. **Zero `--greedy` speed headlines:** `--greedy` (`temp=0`) is strictly for `ndiff = 0`. Every `tok/s` chart/post must use real model-card sampling and print the exact sampling tuple on the graphic.
2. **Full-context scaling curves:** Plot prefill + **both speculative and serial** decode across `4K → 16K → 32K → 64K → 128K → 256K / 512K+` (never `0K`/`8K` cherry-picks).
3. **True max-context accuracy (HARD GATE):** Never mislabel a single benchmark point (e.g., `32K` peak speed) as a model's max context window when `256K` or `1M` fits in VRAM (e.g., Muse Glimmer 1.5 fits **`1M` Q4 KV in `19.15 GiB` on `1× B70`** and `256K` with 50L Vision ON). Always state true max verified context alongside the benchmark depth.
4. **Honest hardware provenance:** Visually and textually separate `NATIVE SILICON` (emerald) from `VRAM-CAP SIM ON B70` (amber); credit community native receipts by version and `#issue`/`PR`.
5. **Honest `Shipped` vs `Coming Next` boundaries:** Tag offline contracts/trainers with amber pills — never imply unshipped serving support.
6. **100% 4-quadrant visual inspection before commit/post:** Inspect `_small.png` AND all 4 full-res quadrants (`_q_tl`, `_q_tr`, `_q_bl`, `_q_br`) of every `.png` (plus `start/mid/peak/end` frames of any `.mp4`/`.gif`) to guarantee zero header/pill wrapping, zero label-on-curve overlap, zero clipping, zero missing glyphs, and zero privacy leaks under `audit_static.py`.

## 4. Standard release asset kit & plain-text social copy rules

1. **Release Launch Card** (`docs/assets/v0XX-launch-card.png`, `3200×1800` @2×) · 2. **Systems & Architecture Card** (`docs/assets/v0XX-systems-card.png`, `3200×1800` @2×) · 3. **Optional Deep-Dive / Trade-Off Card** (`3200×1800` @2×) · 4. **Animated Latency Explainer** (`1280×720` `30 fps` `.mp4`).

- **Social copy rule (HARD RULE):** X/Twitter and Discord posts MUST be **100% plain text with ZERO Markdown** (no `**bold**`, `` `backticks` ``, `#`, or decimal walls — let the attached `3200×1800` glassmorphic cards carry the tables). Keep raw HTML/frames/drafts untracked outside git; commit only verified `docs/assets/*` and pass `audit_static.py` + `sync_xpu_skill.sh --check`.
