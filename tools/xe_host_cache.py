#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Disk-only host cache roots for Python tools and kernel builds.

Mirrors src/xe_host_cache.hpp: large caches refuse tmpfs/ramfs, and scratch
files are unlinked immediately after creation.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def path_is_ram_backed(path: str | Path) -> bool:
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        st = os.statvfs(probe)
    except OSError:
        return False
    # Linux statvfs does not expose f_type; use /proc/mounts when available.
    try:
        resolved = str(probe.resolve())
    except OSError:
        resolved = str(probe)
    if resolved == "/dev/shm" or resolved.startswith("/dev/shm/") or resolved == "/run" or resolved.startswith("/run/"):
        return True
    try:
        mounts = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    best = ""
    fstype = ""
    for line in mounts:
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt, typ = parts[1], parts[2]
        if resolved == mnt or resolved.startswith(mnt.rstrip("/") + "/"):
            if len(mnt) >= len(best):
                best, fstype = mnt, typ
    return fstype in {"tmpfs", "ramfs"}


_HINTED_SOURCE_TREE = False


def path_inside_git_checkout(path: str | Path) -> bool:
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        probe = probe.resolve()
    except OSError:
        probe = Path(path)
    for cand in (probe, *probe.parents):
        if (cand / ".git").exists():
            return True
    return False


def hint_cache_in_source_tree(root: Path) -> None:
    global _HINTED_SOURCE_TREE
    if _HINTED_SOURCE_TREE or not path_inside_git_checkout(root):
        return
    _HINTED_SOURCE_TREE = True
    print(
        f"[cache] hint: cache root '{root}' is inside the source tree; set "
        "XE_SERVE_CACHE_DIR or XDG_CACHE_HOME to a directory outside the checkout",
        file=sys.stderr,
    )


def _warn_skip_cache_dir(path: str, what: str, reason: str) -> None:
    print(f"[cache] warning: {what} '{path}' {reason}", file=sys.stderr)


def _accept_disk_cache_dir(raw: str, what: str, append_xe_serve: bool) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        _warn_skip_cache_dir(raw, what, "is not an absolute path")
        return None
    if path_is_ram_backed(path):
        _warn_skip_cache_dir(raw, what, "is on tmpfs/ramfs; falling back")
        return None
    root = path / "xe-serve" if append_xe_serve else path
    if path_is_ram_backed(root):
        _warn_skip_cache_dir(str(root), what, "is on tmpfs/ramfs; falling back")
        return None
    hint_cache_in_source_tree(root)
    return root


def user_cache_root() -> Path | None:
    """Disk cache root. Precedence: XE_SERVE_CACHE_DIR > XDG_CACHE_HOME > $HOME/.cache."""
    override = os.environ.get("XE_SERVE_CACHE_DIR", "").strip()
    if override:
        accepted = _accept_disk_cache_dir(override, "XE_SERVE_CACHE_DIR", False)
        if accepted is not None:
            return accepted
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        accepted = _accept_disk_cache_dir(xdg, "XDG_CACHE_HOME", True)
        if accepted is not None:
            return accepted
    home = os.environ.get("HOME", "").strip()
    if home and not path_is_ram_backed(home) and not path_is_ram_backed(Path(home) / ".cache"):
        root = Path(home) / ".cache" / "xe-serve"
        hint_cache_in_source_tree(root)
        return root
    return None


def pick_disk_dir(candidates: list[Path]) -> Path | None:
    for cand in candidates:
        if path_is_ram_backed(cand):
            continue
        try:
            cand.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if not path_is_ram_backed(cand):
            return cand
    return None


def scratch_file(prefix: str, suffix: str = "") -> tuple[int, str]:
    """Create a scratch file and unlink its directory entry immediately."""
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.unlink(path)
    return fd, path


def named_scratch(prefix: str, suffix: str = "") -> tuple[int, str]:
    """Create a named scratch file. The caller must unlink `path` when finished."""
    return tempfile.mkstemp(prefix=prefix, suffix=suffix)
