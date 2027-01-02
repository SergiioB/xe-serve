#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Regression for the 0-spill gate itself, not for the kernels it gates.

`kernels/build_all.sh` decides PASS from `.ze_info` YAML that it parses inline. That parser is the
only thing standing between a spilled kernel and a release, and nothing runs it unless ocloc is
installed. The failure it must never have is the silent one: a renamed or missing IGC field turns
every kernel into "0 spills" and the gate keeps printing PASS.

No GPU, no ocloc, no network. The parser is lifted out of the script text and called directly.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = (ROOT / "kernels/build_all.sh").read_text()

failures = []


def check(ok, what):
    print(("[PASS] " if ok else "[FAIL] ") + what)
    if not ok:
        failures.append(what)


# Lift `parse_stats` (and the `ze_info_text` it belongs to) out of the embedded Python.
start = SCRIPT.index("def ze_info_text")
end = SCRIPT.index("ocloc_bin = os.environ.get")
ns = {"re": re, "struct": __import__("struct"), "os": __import__("os")}
exec(SCRIPT[start:end], ns)
parse_stats = ns["parse_stats"]

# 1. A spilled kernel is reported with its spill size, and a clean one with 0.
yaml = """
kernels:
  - name: q4_matmul_w8a16
    grf_count: 256
    spill_size: 0
  - name: q4_decode_fused_m4
    grf_count: 128
    spill_size: 16
kernels_misc_info:
  - name: q4_matmul_w8a16
    spill_size: 4
"""
stats = parse_stats(yaml)
check(stats.get("q4_matmul_w8a16") == (256, 0), "spill_size: 0 parses as 0 spills")
check(stats.get("q4_decode_fused_m4") == (128, 16), "8-byte spill is reported, not rounded away")
check(len(stats) == 2, "kernels after the kernels_misc_info split are not counted (got %d of 2)" % len(stats))

# 2. IGC omits `spill_size: 0` on clean kernels while keeping `execution_environment:` / `simd_size:`,
#    whereas missing execution metadata or renamed `per_thread_scratch_size` fails closed in build_all.sh.
check(
    parse_stats("kernels:\n  - name: k\n    execution_environment:\n      grf_count: 128\n      simd_size: 16\n")
    == {"k": (128, 0)},
    "0-spill kernel omitting spill_size: 0 with valid execution_environment/simd_size parses as 0 spills",
)
for bad_label, bad_yaml in (
    ("bare block missing execution metadata", "kernels:\n  - name: k\n    grf_count: 128\n"),
    (
        "renamed per_thread_scratch_size without spill_size",
        "kernels:\n  - name: k\n    execution_environment:\n      grf_count: 128\n      simd_size: 16\n      per_thread_scratch_size: 64\n",
    ),
):
    raised = False
    try:
        parse_stats(bad_yaml)
    except SystemExit:
        raised = True
    check(raised, f"build_all.sh parse_stats() fails closed on {bad_label}")

# 3. A block without grf_count is dropped entirely from the gate. Same story, so the exact kernel
# count is the guard that keeps the gate honest. It must stay in the script and it must be an equality.
check('if len(stats) != exp_n:' in SCRIPT and 'DEV_EXPECTED_COUNTS.get((stem, dev), expected_n)' in SCRIPT,
      "kernel-count gate compares with != (not a lower bound)")
check('relaxed_count = dev in GATE_FREE and stem != "qwen4_dg2_sg8"' in SCRIPT,
      "shared-module counts are advisory on gate-free DG2 while qwen4_dg2_sg8 stays strict")
check("KERNEL COUNT GATE FAILED" in SCRIPT, "kernel-count gate raises instead of warning")
check("DISPATCHED KERNEL FILTER EMPTY" in SCRIPT,
      "a prefix filter that matches nothing raises instead of gating zero kernels")
check('if spills:' in SCRIPT and "HARD 0-SPILL GATE FAILED" in SCRIPT,
      "a non-zero spill raises HARD 0-SPILL GATE FAILED")
check("spv_declares_fp64" in SCRIPT and "HARD ZERO-FP64 SPIR-V GATE FAILED" in SCRIPT,
      "build_all.sh enforces the zero-FP64 SPIR-V gate at build time")
check("source_sha256" in SCRIPT and "ocloc_version" in SCRIPT and "source_deps" in SCRIPT,
      "kernel cache keys cover .cl sources, recursive local headers, ocloc provenance, and build flags")
check('FORCE = "--force" in sys.argv[1:]' in SCRIPT,
      "kernel cache supports an explicit --force bypass")

# 4. Every module is gated on both device profiles, and the decode modules are gated on 128 GRF too.
check('DEVS = [d.strip() for d in os.environ.get("KERNEL_DEVS", "bmg_g21,bmg_g31")' in SCRIPT
      and 'for dev in DEVS:' in SCRIPT, "both bmg_g21 and bmg_g31 are checked by default")
check("(g != 128 or sp != 0)" in SCRIPT, "128-GRF decode modules fail on the wrong GRF count as well as spills")

# 5. G7: Fail-closed .ze_info schema drift detector and synthetic ELF64 extraction check.
#    IGC omits `spill_size: 0` on some 0-spill kernels while keeping `execution_environment:` / `simd_size:`
#    intact. A renamed IGC spill/scratch key (e.g. `per_thread_scratch_size:` or `spill_mem_size:`) with zero
#    `spill_size:` entries must be rejected instead of silently passing as 0 spills.
RENAMED_SPILL_RE = re.compile(
    r"^\s*(?:spill_mem_size|per_thread_scratch(?:_size)?|scratch_size|register_spill_size)\s*:\s*\d+",
    re.M,
)


def validate_ze_info_schema(ze_yaml: str, parsed_stats: dict) -> tuple[bool, str]:
    kblock = ze_yaml.split("kernels_misc_info:", 1)[0]
    if "kernels:" not in kblock:
        return False, "missing top-level kernels: section"
    if not parsed_stats:
        return False, "parsed zero kernels from .ze_info"
    has_spill_key = bool(re.search(r"^\s*spill_size\s*:\s*\d+", kblock, re.M))
    renamed = RENAMED_SPILL_RE.findall(kblock)
    if renamed and not has_spill_key:
        return False, f"IGC schema drift: found {renamed[0].strip()!r} without spill_size:"
    if not has_spill_key:
        # Omitted spill_size: 0 is only accepted when standard execution_environment metadata is present.
        if not re.search(r"^\s*(?:execution_environment|simd_size)\s*:", kblock, re.M):
            return False, "zero spill_size entries and missing execution_environment/simd_size schema markers"
    return True, "ok"


ok_explicit, _ = validate_ze_info_schema(yaml, stats)
check(ok_explicit, "schema validator accepts standard .ze_info with explicit spill_size:")

clean_omitted_yaml = """
kernels:
  - name: q4_clean_zero_spill
    execution_environment:
      grf_count: 128
      simd_size: 16
"""
ok_omitted, _ = validate_ze_info_schema(clean_omitted_yaml, parse_stats(clean_omitted_yaml))
check(ok_omitted, "schema validator accepts 0-spill kernel omitting spill_size: 0 when execution_environment/simd_size present")

renamed_yaml = """
kernels:
  - name: q4_spilled_renamed_key
    execution_environment:
      grf_count: 128
      simd_size: 16
      per_thread_scratch_size: 64
"""
ok_renamed, why_renamed = validate_ze_info_schema(renamed_yaml, {"q4_spilled_renamed_key": (128, 0)})
check(not ok_renamed and "schema drift" in why_renamed,
      "schema validator fails closed when IGC renames spill_size to per_thread_scratch_size")

bare_missing_yaml = "kernels:\n  - name: bare_k\n    grf_count: 128\n"
ok_bare, _ = validate_ze_info_schema(bare_missing_yaml, {"bare_k": (128, 0)})
check(not ok_bare, "schema validator fails closed when both spill_size and execution_environment/simd_size are absent")

# 6. Verify ze_info_text() ELF64 section extractor on a minimal synthetic ELF64 binary (and missing .ze_info).
import struct as _struct

ze_info_text = ns["ze_info_text"]


def _make_synthetic_elf64(sections: list[tuple[str, bytes]]) -> bytes:
    shstr = bytearray(b"\0")
    offsets = []
    for name, _ in sections:
        offsets.append(len(shstr))
        shstr.extend(name.encode("ascii") + b"\0")
    shstr_name_off = len(shstr)
    shstr.extend(b".shstrtab\0")
    all_secs = [("", 0, b"")] + [(n, o, d) for (n, d), o in zip(sections, offsets)] + [(".shstrtab", shstr_name_off, bytes(shstr))]
    ehdr_size = 64
    cur = ehdr_size
    data_blob = bytearray()
    sec_meta = []
    for name, noff, payload in all_secs:
        if not name:
            sec_meta.append((0, 0, 0, 0))
            continue
        sec_meta.append((noff, 1, cur, len(payload)))
        data_blob.extend(payload)
        cur += len(payload)
    shoff = cur
    shdrs = bytearray()
    for noff, stype, off, size in sec_meta:
        shdrs.extend(_struct.pack("<IIQQQQIIQQ", noff, stype, 0, 0, off, size, 0, 0, 1, 0))
    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    _struct.pack_into("<Q", ehdr, 0x28, shoff)
    _struct.pack_into("<HHH", ehdr, 0x3A, 64, len(all_secs), len(all_secs) - 1)
    return bytes(ehdr) + bytes(data_blob) + bytes(shdrs)


synth_ok = _make_synthetic_elf64([(".ze_info", clean_omitted_yaml.encode("ascii"))])
check(ze_info_text(synth_ok) == clean_omitted_yaml, "ze_info_text() extracts .ze_info payload from ELF64")

synth_missing = _make_synthetic_elf64([(".text", b"\x00\x00")])
missing_failed_closed = False
try:
    ze_info_text(synth_missing)
except SystemExit:
    missing_failed_closed = True
check(missing_failed_closed, "ze_info_text() fails closed with SystemExit when .ze_info section is absent")

# 7. Defense-in-depth: runtime Level-Zero spillMemSize fail-closed check in src/l0_runtime.cpp must stay wired.
l0_src = (ROOT / "src/l0_runtime.cpp").read_text()
check("zeKernelGetProperties" in l0_src and "spillMemSize" in l0_src and "zero-spill kernel contract violated" in l0_src,
      "runtime Level-Zero zeKernelGetProperties().spillMemSize fail-closed guard is wired in src/l0_runtime.cpp")

# 8. If compiled AOT .bin files are present locally, validate every .ze_info section's schema and 0-spill status.
local_bins = sorted((ROOT / "kernels").glob("*_bmg_g*.bin"))
for bp in local_bins:
    ztxt = ze_info_text(bp.read_bytes())
    bstats = parse_stats(ztxt)
    ok_b, why_b = validate_ze_info_schema(ztxt, bstats)
    spilling = [(k, sp) for k, (_, sp) in bstats.items() if sp != 0]
    check(ok_b and not spilling,
          f"local AOT binary {bp.name} passes .ze_info schema & 0-spill check ({why_b}, spills={len(spilling)})")

# 9. If portable .spv files are present locally, ensure none declare OpCapability Float64 (breaks non-FP64 Intel GPUs).
local_spvs = sorted((ROOT / "kernels").glob("*.spv"))
for sp in local_spvs:
    raw = sp.read_bytes()
    has_fp64 = False
    if len(raw) >= 20 and len(raw) % 4 == 0:
        words = _struct.unpack(f"<{len(raw) // 4}I", raw)
        idx = 5
        while idx < len(words):
            wc = words[idx] >> 16
            op = words[idx] & 0xFFFF
            if wc == 0:
                break
            if op == 17 and wc >= 2 and words[idx + 1] == 10:  # OpCapability(17) Float64(10)
                has_fp64 = True
                break
            idx += wc
    check(not has_fp64, f"portable SPIR-V {sp.name} declares zero OpCapability Float64")

print()
if failures:
    print("%d CHECK(S) FAILED" % len(failures))
    sys.exit(1)
print("ALL 0-SPILL GATE CHECKS PASSED!")
