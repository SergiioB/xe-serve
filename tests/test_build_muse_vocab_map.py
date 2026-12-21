#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU-free contract tests for tools/build_muse_vocab_map.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "build_muse_vocab_map.py"


def main() -> int:
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--self-test"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
    )
    print(proc.stdout, end="")
    if proc.returncode != 0:
        print(f"build_muse_vocab_map --self-test exited {proc.returncode}", file=sys.stderr)
        return 1
    no_corpus = subprocess.run(
        [sys.executable, str(TOOL), "--tokenizer", "missing", "--out", "missing.i32"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=10,
    )
    if no_corpus.returncode != 2 or "never benchmark inputs or outputs" not in no_corpus.stderr:
        print("CLI must reject a missing corpus before touching the tokenizer", file=sys.stderr)
        return 1
    print("[PASS] build_muse_vocab_map CLI rejects corpus-free eval-leakage-prone builds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
