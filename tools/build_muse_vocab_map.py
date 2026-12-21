#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Build Muse Glimmer's split static/ring ``dflash_vocab_map.i32``.

The XeDraft-v2 L2 draft head interprets the first ``--static-n`` entries as its
 immutable hot-token shortlist and the next ``--ring-n`` entries as the initial
 dynamic LRU ring. This tool ranks tokens by frequency in user-supplied code and
 prose corpora, with deterministic tokenizer-merge order as the tie-break and an
 ASCII-first fallback for unobserved tokens. It writes exactly
 ``static_n + ring_n`` little-endian int32 ids (12,288 + 4,096 by default).

Use at least one broad code corpus and one broad English prose corpus. Balance
mixed-domain input with one aligned ``--corpus-weight`` per ``--corpus`` when
the byte sizes of the input domains differ. Do not use benchmark prompts or
benchmark outputs as corpus input: the map should be a general traffic prior,
not eval leakage.

The optional ``tokenizers`` Python package is used for exact Muse byte-level BPE
counting when installed. Without it, the stdlib byte-level BPE fallback in
``build_dflash_vocab_map.py`` is used; ranking semantics and output format are
unchanged.

``python3 tools/build_muse_vocab_map.py --self-test`` runs GPU-free tests.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_dflash_vocab_map as base  # noqa: E402


class MuseVocabMapError(Exception):
    """The tokenizer, corpus, or requested map is invalid. Fail closed."""


_DEFAULT_STATIC_N = 12_288
_DEFAULT_RING_N = 4_096
_DEFAULT_MAX_FILE_BYTES = 2_000_000
_DEFAULT_MAX_CORPUS_BYTES_PER_ROOT = 32_000_000
_TEXT_SUFFIXES = set(base._TEXT_SUFFIXES) | {".csv", ".diff", ".patch"}
_TEXT_NAMES = set(base._TEXT_NAMES)
_SKIP_DIRS = set(base._SKIP_DIRS) | {".tox", ".venv", "venv", "build", "out"}
_FUNCTIONAL_SPECIALS = (
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|eom|>",
    "<|eot|>",
    "<|finetune_right_pad|>",
    "<|start|>",
    "<|message|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|vid_start|>",
    "<|vid_end|>",
    "<|vid_frame_separator|>",
    "<|image|>",
    "<|video|>",
    "<|patch|>",
)


def tokenizer_path(path: Path) -> Path:
    """Accept either a model directory or its tokenizer.json."""
    if path.is_dir():
        cand = path / "tokenizer.json"
        if cand.is_file():
            return cand
        raise MuseVocabMapError(f"model directory has no tokenizer.json: {path}")
    if not path.is_file():
        raise MuseVocabMapError(f"tokenizer does not exist: {path}")
    return path


def _iter_corpus_files(root: Path, max_file_bytes: int) -> list[Path]:
    if root.is_file():
        return [root] if root.stat().st_size > 0 else []
    if not root.is_dir():
        raise MuseVocabMapError(f"corpus path does not exist: {root}")
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(x for x in dirnames if x not in _SKIP_DIRS and not x.startswith("."))
        for name in filenames:
            if name.startswith("."):
                continue
            lower = name.lower()
            if Path(lower).suffix not in _TEXT_SUFFIXES and lower not in _TEXT_NAMES:
                continue
            path = Path(dirpath) / name
            try:
                if path.stat().st_size > 0:
                    out.append(path)
            except OSError:
                continue
    out.sort()
    return out


def _read_corpus_texts(
    roots: list[Path],
    max_file_bytes: int,
    max_bytes_per_root: int,
) -> tuple[list[str], dict[str, int]]:
    """Read deterministic text chunks, applying the byte cap independently per root."""
    texts: list[str] = []
    stats = {"files": 0, "bytes": 0, "roots": 0}
    for root in roots:
        used = 0
        root_files = 0
        stats["roots"] += 1
        for path in _iter_corpus_files(root, max_file_bytes):
            if used >= max_bytes_per_root:
                break
            try:
                raw = path.read_bytes()[: max_file_bytes]
            except OSError:
                continue
            if not raw:
                continue
            take = min(len(raw), max_bytes_per_root - used)
            if take <= 0:
                break
            text = raw[:take].decode("utf-8", errors="replace")
            if not text:
                continue
            texts.append(text)
            used += take
            root_files += 1
            stats["files"] += 1
            stats["bytes"] += take
        if root_files == 0:
            raise MuseVocabMapError(f"corpus path has no readable text files: {root}")
    return texts, stats


def _count_exact_tokenizers(tokenizer_file: Path, texts: list[str]) -> Counter[int]:
    try:
        from tokenizers import Tokenizer  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on host environment
        raise MuseVocabMapError("tokenizers package unavailable") from exc
    tok = Tokenizer.from_file(str(tokenizer_file))
    counts: Counter[int] = Counter()
    for text in texts:
        for enc in tok.encode_batch([text], add_special_tokens=False):
            counts.update(enc.ids)
    return counts


def count_corpus(
    tokenizer_file: Path,
    vocab: dict[str, int],
    merges: list[tuple[str, str]],
    roots: list[Path],
    *,
    backend: str = "auto",
    max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
    max_bytes_per_root: int = _DEFAULT_MAX_CORPUS_BYTES_PER_ROOT,
) -> tuple[Counter[int], dict[str, int | str]]:
    """Count corpus token ids with the exact tokenizer when available."""
    if not roots:
        return Counter(), {"backend": "none", "files": 0, "bytes": 0, "roots": 0, "tokens": 0}
    texts, stats = _read_corpus_texts(roots, max_file_bytes, max_bytes_per_root)
    counts: Counter[int]
    used_backend = "approx"
    if backend in ("auto", "exact"):
        try:
            counts = _count_exact_tokenizers(tokenizer_file, texts)
            used_backend = "exact"
        except MuseVocabMapError:
            if backend == "exact":
                raise
            counts = Counter()
    if backend == "approx" or used_backend == "approx":
        counts = Counter()
        # Reuse the stdlib byte-level BPE counter. It already owns its own file
        # walking, so feed it one temporary corpus tree at a time only when the
        # caller selected approximate mode. In auto mode use the texts read above
        # through a small in-memory-compatible implementation below.
        if backend == "approx":
            merged: Counter[int] = Counter()
            total_tokens = 0
            for root in roots:
                part, _files, tokens = base.count_corpus(vocab, merges, root)
                merged.update(part)
                total_tokens += tokens
            counts = merged
        else:
            # The fallback is intentionally conservative: it uses the same GPT-2
            # word regex as build_dflash_vocab_map.py and the exact merge ranks.
            encoder = base.bytes_to_unicode()
            ranks = {pair: i for i, pair in enumerate(merges)}
            for text in texts:
                for match in base._WORD_RE.finditer(text):
                    piece = match.group(0)
                    if not piece:
                        continue
                    word = "".join(encoder[b] for b in piece.encode("utf-8"))
                    for part_token in base._bpe_word(word, ranks):
                        tid = vocab.get(part_token)
                        if tid is not None:
                            counts[tid] += 1
    total = sum(counts.values())
    return counts, {
        "backend": used_backend,
        "files": int(stats["files"]),
        "bytes": int(stats["bytes"]),
        "roots": int(stats["roots"]),
        "tokens": int(total),
    }


def _decode_bytes(token: str, decoder: dict[str, int]) -> bytes | None:
    try:
        return bytes(decoder[ch] for ch in token)
    except KeyError:
        return None


def _is_ascii_token(token: str, decoder: dict[str, int]) -> bool:
    raw = _decode_bytes(token, decoder)
    return raw is not None and bool(raw) and all(b < 128 for b in raw)


def _merge_order(vocab: dict[str, int], merges: list[tuple[str, str]], vocab_size: int) -> dict[int, int]:
    order: dict[int, int] = {}
    for i, (left, right) in enumerate(merges):
        tid = vocab.get(left + right)
        if tid is not None and tid not in order:
            order[tid] = i
    return order


def functional_special_ids(vocab: dict[str, int]) -> list[int]:
    """Small set of control/media tokens that real Muse prompts can contain."""
    return [vocab[name] for name in _FUNCTIONAL_SPECIALS if name in vocab]


# Muse chat traffic exercises a small set of protocol and Markdown-format pieces
# whose sparse corpus frequency understates their importance in interactive use.
# Keep this list deliberately small and generic: it is not tied to any benchmark
# prompt or generated output.
_MUSE_PROTOCOL_FORMAT_TOKENS = (
    "```",
    "cpp",
    "python",
    "bash",
    "###",
    "=user",
    "=self",
)


def functional_format_ids(vocab: dict[str, int]) -> list[int]:
    return [vocab[name] for name in _MUSE_PROTOCOL_FORMAT_TOKENS if name in vocab]


def rank_muse_ids(
    id_to_token: list[str],
    vocab: dict[str, int],
    merges: list[tuple[str, str]],
    counts: Counter[int] | dict[int, int],
    static_n: int = _DEFAULT_STATIC_N,
    ring_n: int = _DEFAULT_RING_N,
) -> list[int]:
    """Return exactly ``static_n + ring_n`` unique ids, hottest first.

    Frequency is the primary ordering after a small fixed set of Muse control and
    Markdown-format tokens. Among the remaining unobserved tokens, ASCII
    coding/English/punctuation pieces come before multilingual byte fragments,
    both in stable BPE-merge order.
    """
    vocab_size = len(id_to_token)
    if static_n <= 0 or ring_n < 0 or (static_n % 128) or (ring_n % 128):
        raise MuseVocabMapError("static-n and ring-n must be positive multiples of 128 (ring may be 0)")
    total_n = static_n + ring_n
    if total_n > vocab_size:
        raise MuseVocabMapError(f"requested {total_n} ids from a {vocab_size}-token vocabulary")
    for tid, n in counts.items():
        if not isinstance(tid, int) or tid < 0 or tid >= vocab_size or not isinstance(n, int) or n < 0:
            raise MuseVocabMapError("corpus counts must be non-negative integer counts keyed by in-range ids")

    decoder = {ch: b for b, ch in base.bytes_to_unicode().items()}
    merge_order = _merge_order(vocab, merges, vocab_size)
    head: list[int] = []
    seen: set[int] = set()

    def push(tid: int) -> None:
        if 0 <= tid < vocab_size and tid not in seen:
            seen.add(tid)
            head.append(tid)

    for tid in functional_special_ids(vocab):
        push(tid)
    for tid in functional_format_ids(vocab):
        push(tid)

    all_ids = set(range(vocab_size))
    observed = [tid for tid, n in counts.items() if n > 0 and tid not in seen]
    observed.sort(key=lambda tid: (-int(counts.get(tid, 0)), merge_order.get(tid, len(merges) + tid), tid))
    for tid in observed:
        push(tid)

    unobserved_ascii: list[int] = []
    unobserved_other: list[int] = []
    for tid in sorted(all_ids - seen):
        token = id_to_token[tid]
        row = (merge_order.get(tid, len(merges) + tid), tid)
        if _is_ascii_token(token, decoder):
            unobserved_ascii.append((row, tid))
        else:
            unobserved_other.append((row, tid))
    unobserved_ascii.sort()
    unobserved_other.sort()
    for _, tid in unobserved_ascii + unobserved_other:
        push(tid)

    out = head[:total_n]
    if len(out) != total_n or len(set(out)) != len(out):
        raise MuseVocabMapError("internal: ranked map is incomplete or contains duplicates")
    return out


def write_ids(path: Path, ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(b"".join(struct.pack("<i", i) for i in ids))
    tmp.replace(path)


def coverage_report(ids: list[int], counts: Counter[int] | dict[int, int], static_n: int) -> dict[str, float | int]:
    total = sum(int(n) for n in counts.values())
    static = set(ids[:static_n])
    initial = set(ids)
    static_hits = sum(int(n) for tid, n in counts.items() if tid in static)
    initial_hits = sum(int(n) for tid, n in counts.items() if tid in initial)
    return {
        "corpus_tokens": total,
        "corpus_unique_ids": sum(1 for n in counts.values() if int(n) > 0),
        "static_corpus_coverage_pct": round(100.0 * static_hits / total, 3) if total else 0.0,
        "static_plus_initial_ring_corpus_coverage_pct": round(100.0 * initial_hits / total, 3) if total else 0.0,
    }


def build_file(
    tokenizer: Path,
    out: Path,
    corpora: list[Path],
    *,
    static_n: int = _DEFAULT_STATIC_N,
    ring_n: int = _DEFAULT_RING_N,
    backend: str = "auto",
    vocab_size: int = 202048,
    report_json: Path | None = None,
    max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
    max_bytes_per_root: int = _DEFAULT_MAX_CORPUS_BYTES_PER_ROOT,
    corpus_weights: list[float] | None = None,
) -> tuple[list[int], dict[str, object]]:
    tok_file = tokenizer_path(tokenizer)
    id_to_token, vocab, merges, _specials = base.load_tokenizer(tok_file)
    if vocab_size and len(vocab) != vocab_size:
        raise MuseVocabMapError(f"tokenizer vocab {len(vocab)} != --vocab-size {vocab_size}")
    if max_file_bytes <= 0 or max_bytes_per_root <= 0:
        raise MuseVocabMapError("corpus byte caps must be positive")
    weights = list(corpus_weights) if corpus_weights is not None else [1.0] * len(corpora)
    if len(weights) != len(corpora):
        raise MuseVocabMapError("--corpus-weight must be repeated exactly once per --corpus")
    if any((not math.isfinite(w)) or w < 0.0 for w in weights):
        raise MuseVocabMapError("corpus weights must be finite non-negative numbers")
    if corpora and not any(w > 0.0 for w in weights):
        raise MuseVocabMapError("at least one corpus weight must be positive")
    counts: Counter[int] = Counter()
    count_stats: dict[str, object] = {"backend": "none", "files": 0, "bytes": 0, "roots": 0, "tokens": 0}
    for corpus, weight in zip(corpora, weights):
        part, part_stats = count_corpus(
            tok_file, vocab, merges, [corpus], backend=backend,
            max_file_bytes=max_file_bytes, max_bytes_per_root=max_bytes_per_root)
        if weight > 0.0:
            for tid, n in part.items():
                scaled = int(round(n * weight))
                if scaled > 0:
                    counts[tid] += scaled
        count_stats["backend"] = part_stats["backend"]
        for key in ("files", "bytes", "roots"):
            count_stats[key] = int(count_stats[key]) + int(part_stats[key])
    count_stats["tokens"] = sum(counts.values())
    if weights:
        count_stats["weights"] = weights
    ids = rank_muse_ids(id_to_token, vocab, merges, counts, static_n, ring_n)
    write_ids(out, ids)
    report: dict[str, object] = {
        "schema": "muse_vocab_map_v1",
        "tokenizer": str(tok_file),
        "vocab_size": len(vocab),
        "static_n": static_n,
        "ring_n": ring_n,
        "total_ids": len(ids),
        "functional_format_tokens": list(_MUSE_PROTOCOL_FORMAT_TOKENS),
        "sha256_input_note": "sha256 depends on tokenizer, corpus content, and backend",
        "counting": count_stats,
        "coverage": coverage_report(ids, counts, static_n),
    }
    import hashlib

    report["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ids, report


def _check(name: str, ok: bool, failed: list[str], passed: list[int]) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
    if ok:
        passed[0] += 1
    else:
        failed.append(name)


def self_test() -> int:
    failed: list[str] = []
    passed = [0]
    space = base.bytes_to_unicode()[32]
    newline = base.bytes_to_unicode()[10]
    vocab = {
        "a": 0, "b": 1, "c": 2, space: 3, "ab": 4, ".": 5, "<|begin_of_text|>": 6,
        "x": 7, "y": 8, "z": 9, "xy": 10, "q": 11, "w": 12, "e": 13, "r": 14, "t": 15,
        newline: 16, "def": 17, "the": 18, "á": 19, "abx": 20, "qr": 21, "zz": 22, "9": 23,
        "```": 24,
    }
    merges = [("a", "b"), ("x", "y"), ("q", "r"), (space, "t"), ("d", "e"), ("z", "z")]
    # Pad the synthetic byte-level vocab to 256 rows so the production 128-row
    # alignment contract is exercised end to end.
    for tid in range(len(vocab), 256):
        vocab[f"~pad{tid}"] = tid
    id_to_token = [""] * len(vocab)
    for token, tid in vocab.items():
        id_to_token[tid] = token

    counts = Counter({10: 100, 17: 90, 5: 80, 18: 70, 16: 60, 23: 50})
    ids = rank_muse_ids(id_to_token, vocab, merges, counts, 128, 128)
    _check("default-shaped synthetic map has exact length", len(ids) == 256 and len(set(ids)) == 256, failed, passed)
    _check("functional BOS special is first", ids[0] == 6, failed, passed)
    _check("generic Markdown fence is functionally prioritized", ids[1] == 24, failed, passed)
    _check("corpus frequency beats unobserved ascii", ids.index(10) < ids.index(4), failed, passed)
    _check("higher corpus count comes before lower count", ids.index(10) < ids.index(17) < ids.index(5), failed, passed)
    _check("observed punctuation beats unobserved ascii fallback", ids.index(5) < ids.index(3), failed, passed)
    _check("unobserved non-ascii falls behind ascii fallback", ids.index(3) < ids.index(19), failed, passed)

    try:
        rank_muse_ids(id_to_token, vocab, merges, counts, 127, 128)
        bad_static = False
    except MuseVocabMapError:
        bad_static = True
    _check("non-multiple-of-128 static size is rejected", bad_static, failed, passed)
    try:
        rank_muse_ids(id_to_token, vocab, merges, {999: 1}, 128, 128)
        bad_count = False
    except MuseVocabMapError:
        bad_count = True
    _check("out-of-range corpus ids are rejected", bad_count, failed, passed)

    cov = coverage_report(ids, counts, 128)
    _check("coverage report is exact on synthetic corpus", cov["corpus_tokens"] == 450 and cov["static_corpus_coverage_pct"] == 100.0, failed, passed)

    with tempfile.TemporaryDirectory(prefix="xe_muse_vocab_") as tmp:
        root = Path(tmp)
        tok_path = root / "tokenizer.json"
        added = [{"id": 6, "content": "<|begin_of_text|>", "special": True}]
        tok_path.write_text(json.dumps({
            "added_tokens": added,
            "model": {"type": "BPE", "vocab": vocab, "merges": ["a b", "x y", "q r", f"{space} t", "d e", "z z"]},
        }), encoding="utf-8")
        corpus = root / "corpus"
        corpus.mkdir()
        (corpus / "sample.py").write_text("xy xy xy def def the.\n", encoding="utf-8")
        large = corpus / "large.txt"
        large.write_text("xy" * 64, encoding="utf-8")
        truncated, trunc_stats = _read_corpus_texts([large], 32, 128)
        _check("oversized corpus files are truncated rather than skipped", len(truncated) == 1 and
               len(truncated[0]) == 32 and trunc_stats["bytes"] == 32, failed, passed)
        corpus_xy = root / "corpus_xy"
        corpus_qr = root / "corpus_qr"
        corpus_xy.mkdir()
        corpus_qr.mkdir()
        (corpus_xy / "xy.txt").write_text("xy xy xy", encoding="utf-8")
        (corpus_qr / "qr.txt").write_text("qr qr", encoding="utf-8")
        unweighted, unweighted_report = build_file(tok_path, root / "unweighted.i32", [corpus_xy, corpus_qr],
                                                 static_n=128, ring_n=128, backend="approx", vocab_size=0)
        weighted, weighted_report = build_file(tok_path, root / "weighted.i32", [corpus_xy, corpus_qr],
                                               static_n=128, ring_n=128, backend="approx", vocab_size=0,
                                               corpus_weights=[1.0, 3.0])
        _check("corpus weights scale counted frequency deterministically",
               weighted_report["counting"]["tokens"] == 6 + unweighted_report["counting"]["tokens"] and
               unweighted.index(10) < unweighted.index(21) and weighted.index(21) < weighted.index(10), failed, passed)
        try:
            build_file(tok_path, root / "badweights.i32", [corpus], static_n=128, ring_n=128,
                       backend="approx", vocab_size=0, corpus_weights=[1.0, 2.0])
            bad_weights = False
        except MuseVocabMapError:
            bad_weights = True
        _check("misaligned corpus weights are rejected", bad_weights, failed, passed)
        out = root / "dflash_vocab_map.i32"
        report_path = root / "report.json"
        # Exercise file output and validation without depending on tokenizers.
        got, report = build_file(tok_path, out, [], static_n=128, ring_n=128, backend="approx", vocab_size=0,
                                 report_json=report_path)
        raw = out.read_bytes()
        _check("sidecar is exact little-endian int32 length", len(raw) == 256 * 4, failed, passed)
        _check("written ids round-trip exactly", list(struct.unpack("<256i", raw)) == got, failed, passed)
        _check("json report has sha256 and fixed geometry", isinstance(report.get("sha256"), str) and
               report.get("static_n") == 128 and report.get("ring_n") == 128 and report_path.is_file(), failed, passed)

    if failed:
        print(f"{len(failed)} failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"all {passed[0]} muse vocab-map self-tests passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in argv:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, type=Path, help="Muse model directory or tokenizer.json")
    ap.add_argument("--out", required=True, type=Path, help="destination dflash_vocab_map.i32")
    ap.add_argument("--corpus", type=Path, action="append", default=[], help="code/prose corpus file or directory; repeatable")
    ap.add_argument("--static-n", type=int, default=_DEFAULT_STATIC_N, help="static hot-token rows (default 12288)")
    ap.add_argument("--ring-n", type=int, default=_DEFAULT_RING_N, help="initial dynamic ring rows (default 4096)")
    ap.add_argument("--backend", choices=["auto", "exact", "approx"], default="auto",
                    help="exact uses optional tokenizers package; approx is stdlib byte-level BPE")
    ap.add_argument("--max-file-bytes", type=int, default=_DEFAULT_MAX_FILE_BYTES,
                    help="per-file truncation cap (default 2000000)")
    ap.add_argument("--max-corpus-bytes-per-root", type=int, default=_DEFAULT_MAX_CORPUS_BYTES_PER_ROOT,
                    help="per-corpus-root byte budget (default 32000000)")
    ap.add_argument("--corpus-weight", type=float, action="append", default=[],
                    help="frequency multiplier aligned with each --corpus; repeat once per corpus")
    ap.add_argument("--vocab-size", type=int, default=202048, help="fail closed unless tokenizer vocab has this size (0 disables)")
    ap.add_argument("--report-json", type=Path, default=None, help="optional reproducibility/coverage report")
    args = ap.parse_args(argv)
    if not args.corpus:
        print("error: pass at least one broad --corpus directory/file (never benchmark inputs or outputs)", file=sys.stderr)
        return 2
    try:
        ids, report = build_file(
            args.tokenizer,
            args.out,
            args.corpus,
            static_n=args.static_n,
            ring_n=args.ring_n,
            backend=args.backend,
            vocab_size=args.vocab_size,
            report_json=args.report_json,
            max_file_bytes=args.max_file_bytes,
            max_bytes_per_root=args.max_corpus_bytes_per_root,
            corpus_weights=args.corpus_weight or None,
        )
    except (MuseVocabMapError, base.VocabMapError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    cov = report["coverage"]  # type: ignore[index]
    print(
        f"wrote {len(ids)} ids to {args.out} "
        f"({args.static_n}+{args.ring_n}, backend={report['counting']['backend']}, "  # type: ignore[index]
        f"static corpus coverage={cov['static_corpus_coverage_pct']}%, "  # type: ignore[index]
        f"sha256={report['sha256']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
