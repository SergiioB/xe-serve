#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU checks for tools/xe_host_cache.py cache-root precedence.

XE_SERVE_CACHE_DIR wins over XDG_CACHE_HOME, which wins over $HOME/.cache.
A tmpfs override falls through; serve is never aborted.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import xe_host_cache  # noqa: E402

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + detail) if detail and not ok else ''}")
    failures += 0 if ok else 1


def main() -> int:
    saved = {key: os.environ.get(key) for key in ("HOME", "XDG_CACHE_HOME", "XE_SERVE_CACHE_DIR")}
    try:
        with tempfile.TemporaryDirectory(prefix="xe-host-cache-py-") as tmp:
            root = Path(tmp)
            if xe_host_cache.path_is_ram_backed(root):
                print("[SKIP] temporary directory is RAM-backed")
                return 0
            override = root / "override-root"
            xdg = root / "xdg-home"
            home = root / "home"
            override.mkdir()
            xdg.mkdir()
            home.mkdir()

            os.environ["HOME"] = str(home)
            os.environ["XDG_CACHE_HOME"] = str(xdg)
            os.environ["XE_SERVE_CACHE_DIR"] = str(override)
            check("override wins", xe_host_cache.user_cache_root() == override)

            del os.environ["XE_SERVE_CACHE_DIR"]
            check("xdg wins over home", xe_host_cache.user_cache_root() == xdg / "xe-serve")

            del os.environ["XDG_CACHE_HOME"]
            check("home cache default", xe_host_cache.user_cache_root() == home / ".cache" / "xe-serve")

            if Path("/dev/shm").is_dir():
                os.environ["XE_SERVE_CACHE_DIR"] = "/dev/shm/xe-serve-cache-override"
                os.environ["XDG_CACHE_HOME"] = str(xdg)
                check(
                    "tmpfs override falls through to xdg",
                    xe_host_cache.user_cache_root() == xdg / "xe-serve",
                )
                os.environ["XDG_CACHE_HOME"] = "/dev/shm/xe-serve-xdg"
                check(
                    "tmpfs xdg falls through to home",
                    xe_host_cache.user_cache_root() == home / ".cache" / "xe-serve",
                )

            checkout = root / "checkout"
            (checkout / ".git").mkdir(parents=True)
            check(
                "detects cache root inside a checkout",
                xe_host_cache.path_inside_git_checkout(checkout / ".cache" / "xe-serve"),
            )
            xe_host_cache._HINTED_SOURCE_TREE = False
            os.environ.pop("XE_SERVE_CACHE_DIR", None)
            os.environ.pop("XDG_CACHE_HOME", None)
            os.environ["HOME"] = str(checkout)
            hinted = xe_host_cache.user_cache_root()
            check("in-tree home still resolves", hinted == checkout / ".cache" / "xe-serve")
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    if failures:
        print(f"{failures} checks failed")
        return 1
    print("test_xe_host_cache: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
