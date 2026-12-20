#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Keeps hand-written kernel lists in step with the code. No GPU or ocloc needed.

1. install.sh lists exactly the required and optional modules kernels/build_all.sh builds.
2. src/hardware_doctor.hpp audits exactly install.sh's required modules.
3. In a module whose 0-spill gate checks only a prefix list, every kernel that src/ loads is on the list.
4. G7: Every dual-compiled *_decode128 build passes an explicit -D pruning/GRF flag and has expected_n <= 256-GRF.
5. G7: Zero preprocessed __kernel symbol names collide across distinct kernels/*.cl files.
6. install.sh derives printed kernel counts dynamically from KERNEL_STEMS (no stale hardcoded counts).
"""
import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
build = (ROOT / "kernels/build_all.sh").read_text()
targets = ast.literal_eval(build[build.index("TARGETS = ["):build.index("def ze_info_text")].split("=", 1)[1].strip())
inst_text = (ROOT / "install.sh").read_text()
installed = re.search(r'^KERNEL_STEMS="([^"]*)"', inst_text, re.M).group(1).split()
optional = re.search(r'^OPTIONAL_KERNEL_STEMS="([^"]*)"', inst_text, re.M).group(1).split()

failures = [f"install.sh and build_all.sh differ on module {s}"
            for s in sorted({t[0] for t in targets} ^ set(installed + optional))]

doctor_txt = (ROOT / "src/hardware_doctor.hpp").read_text()
doctor_block = re.search(
    r"required_kernel_stems\(\).*?static const std::vector<std::string> stems = \{(.*?)\n\s*\};",
    doctor_txt, re.S)
doctor_stems = re.findall(r'"([^"]+)"', doctor_block.group(1)) if doctor_block else []
if doctor_stems != installed:
    failures.append("src/hardware_doctor.hpp required_kernel_stems differs from install.sh KERNEL_STEMS")

gated = {t[0]: t[5] for t in targets if not t[4]}
load = re.compile(r'\b(\w+)\s*=\s*[\w.\->]*load_module\(\s*[^,]+,\s*"(\w+)"')
lookup = re.compile(r'(?:try_)?get_kernel\(\s*([^,;]+?)\s*,\s*"(\w+)"')
sources = {p: p.read_text() for p in sorted((ROOT / "src").glob("*.[ch]pp"))}
# A module handle may be declared in one file and used through another (target_.mod_q4_128_).
shared = {}
for text in sources.values():
    for var, stem in load.findall(text):
        shared.setdefault(var, set()).add(stem)
checked = 0
for path, text in sources.items():
    local = {}
    for var, stem in load.findall(text):
        local.setdefault(var, set()).add(stem)
    for expr, kernel in lookup.findall(text):
        var = re.findall(r"\w+", expr)[-1]
        for stem in local.get(var, shared.get(var, set())) & gated.keys():
            checked += 1
            # A name built at run time ("hf_decode_fused_m" + ...) is checked by its literal prefix.
            if not kernel.startswith(gated[stem]):
                failures.append(f"{path.name}: {kernel} is loaded from {stem} but its 0-spill gate skips it")

if checked == 0:
    failures.append("no kernel lookups found: the source patterns no longer match")

# G7a: Every dual-compiled (base, base_decode128) target pair must pass a -D flag on the decode128 build
# and never compile more kernels in 128-GRF than in 256-GRF.
by_cl = {}
for t in targets:
    by_cl.setdefault(t[1], []).append(t)
dual_pairs = 0
for cl_file, tlist in sorted(by_cl.items()):
    if len(tlist) < 2:
        continue
    base = next((t for t in tlist if not t[0].endswith("_decode128")), None)
    dec = next((t for t in tlist if t[0].endswith("_decode128")), None)
    if base and dec:
        dual_pairs += 1
        dec_defs = [tok for tok in dec[2].split() if tok.startswith("-D")]
        if not dec_defs:
            failures.append(f"dual-compiled {dec[0]} ({cl_file}) is missing a -D*_DECODE128_ONLY/-D*GRF128 compile flag")
        if dec[3] > base[3]:
            failures.append(f"dual-compiled {dec[0]} expects {dec[3]} kernels > {base[0]}'s {base[3]}")

# G7b: Zero preprocessed __kernel symbol collisions across distinct kernels/*.cl files.
unique_kernels = 0
if shutil.which("gcc"):
    cl_flags = {}
    for _stem, cl_file, opts, *_ in targets:
        defs = tuple(tok for tok in opts.split() if tok.startswith("-D"))
        cl_flags.setdefault(cl_file, set()).add(defs)
    seen = {}
    for cl_path in sorted((ROOT / "kernels").glob("*.cl")):
        file_kernels = set()
        for defs in sorted(cl_flags.get(cl_path.name, {()})):
            r = subprocess.run(["gcc", "-E", "-P", "-x", "c", *defs, str(cl_path)], capture_output=True, text=True)
            if r.returncode != 0:
                failures.append(f"gcc -E failed for kernels/{cl_path.name}: {r.stderr[-200:]}")
                continue
            for m in re.finditer(r"\b(?:__)?kernel\s+void\s+([A-Za-z_]\w*)\s*\(", r.stdout):
                file_kernels.add(m.group(1))
        for kn in sorted(file_kernels):
            if kn in seen and seen[kn] != cl_path.name:
                failures.append(f"duplicate preprocessed __kernel symbol {kn!r} in {seen[kn]} and {cl_path.name}")
            else:
                seen[kn] = cl_path.name
    unique_kernels = len(seen)

# G7c: install.sh must not hardcode stale kernel counts in user-facing progress lines.
for stale_pat, desc in (
    (r"all\s+93\s+Xe2\s+kernel", "stale hardcoded '93 Xe2 kernel' string in install.sh"),
    (r"Found\s+all\s+33\s+compiled\s+kernel", "stale hardcoded '33 compiled kernel' string in install.sh"),
):
    if re.search(stale_pat, inst_text):
        failures.append(desc)

for f in sorted(set(failures)):
    print(f"[FAIL] {f}")
if not failures:
    print(f"[PASS] {len(installed)} required and {len(optional)} optional modules listed, "
          f"{checked} gated kernel lookups covered, {dual_pairs} dual-GRF pairs pruned, "
          f"{unique_kernels} unique __kernel symbols (0 collisions)")
sys.exit(1 if failures else 0)
