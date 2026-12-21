#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Generate, inspect, merge, and verify CRC32C-valid XEH1 v1 hot-expert profiles.

Matches ``src/qwen4_moe_hot_profile.hpp`` byte-for-byte:
  - Little-endian, exact size ``36 + 4 * L * E`` bytes:
      0  u32 magic   0x31484558 ('X','E','H','1')
      4  u32 version 1
      8  u64 model identity hash (FNV-1a 64-bit, matching moe_hot_profile_identity)
     16  u32 num_layers L
     20  u32 num_experts E
     24  u64 routed pairs counted
     32  u32 counts[L * E]   (key = layer * E + expert)
     32 + 4LE  u32 CRC32C (Castagnoli 0x82F63B78) over bytes [0, 32 + 4LE)

Consumes native ``XE_MOE_ROUTE_DUMP`` (``XEMRD001``) traces produced by ``xe-serve``
(``src/qwen4_moe_route_dump.hpp``) and computes the exact Qwen4 EXL3 identity hash from
``--model-dir`` (or ``--hash 0`` for portable Colab validation).

Pure Python standard library (zero external dependencies).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

XEH1_MAGIC = 0x31484558  # LE 'X','E','H','1'
XEH1_VERSION = 1
XEH1_HEADER_BYTES = 32
XEMRD_MAGIC = b"XEMRD001"
_CRC32C_POLY = 0x82F63B78
_FNV1A_OFFSET = 0xCBF29CE484222325
_FNV1A_PRIME = 0x100000001B3


def _make_crc32c_table() -> List[int]:
    tbl: List[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ _CRC32C_POLY) if (c & 1) else (c >> 1)
        tbl.append(c)
    return tbl


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes) -> int:
    """Castagnoli CRC32C matching src/crc32c.hpp (check: crc32c(b'123456789') == 0xE3069283)."""
    c = 0xFFFFFFFF
    t = _CRC32C_TABLE
    for b in data:
        c = t[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def _exl3_supertile_words(k: int, n: int, bits2: int) -> int:
    return (k // 128) * (2 * bits2) * n


def compute_qwen4_exl3_layer_sigs(model_dir: Path, layer_begin: int, layer_end: int) -> Tuple[int, int, List[str]]:
    """Compute exact Qwen4 EXL3 layer signatures matching src/qwen4_model.cpp:8351-8368."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    H = int(tc["hidden_size"])
    I = int(tc["moe_intermediate_size"])
    E = int(tc["num_experts"])
    top_k = int(tc["num_experts_per_tok"])

    qc = json.loads((model_dir / "quantization_config.json").read_text(encoding="utf-8"))
    if qc.get("quant_method") != "exl3" or qc.get("codebook") != "mul1":
        raise ValueError("compute_qwen4_exl3_layer_sigs requires an EXL3 mul1 checkpoint")
    ts = qc["tensor_storage"]

    def _bits2(layer: int, proj: str) -> int:
        key0 = f"model.language_model.layers.{layer}.mlp.experts.0.{proj}_proj"
        if key0 not in ts:
            raise KeyError(f"Missing {key0} in quantization_config.json")
        bpw = float(ts[key0]["bits_per_weight"])
        b2 = int(round(bpw * 2.0))
        if abs(bpw * 2.0 - b2) > 1e-6 or b2 not in (4, 5, 6, 7, 8, 10, 12):
            raise ValueError(f"Unsupported EXL3 MoE bits_per_weight={bpw} at {key0}")
        return b2

    sigs: List[str] = []
    for l in range(layer_begin, layer_end):
        bg = _bits2(l, "gate")
        bu = _bits2(l, "up")
        bd = _bits2(l, "down")
        gq = _exl3_supertile_words(H, I, bg) * 4
        uq = _exl3_supertile_words(H, I, bu) * 4
        dq = _exl3_supertile_words(I, H, bd) * 4
        gsu, gsv = H * 2, I * 2
        usu, usv = H * 2, I * 2
        dsu, dsv = I * 2, H * 2
        sig = (
            f"exl3:g={bg}/{H}/{I}|u={bu}/{H}/{I}|d={bd}/{I}/{H}|"
            f"g.q={gq};g.su={gsu};g.sv={gsv};"
            f"u.q={uq};u.su={usu};u.sv={usv};"
            f"d.q={dq};d.su={dsu};d.sv={dsv};"
        )
        sigs.append(sig)
    return E, top_k, sigs


def moe_hot_profile_identity(
    model_dir: str,
    layer_begin: int,
    layer_end: int,
    experts: int,
    top_k: int,
    layer_sigs: Sequence[str],
) -> int:
    """Exact 64-bit FNV-1a identity matching moe_hot_profile_identity() in src/qwen4_moe_hot_profile.hpp."""
    h = _FNV1A_OFFSET
    mask = 0xFFFFFFFFFFFFFFFF

    def mix(data: bytes) -> None:
        nonlocal h
        for b in data:
            h = ((h ^ b) * _FNV1A_PRIME) & mask

    def mix_u64(v: int) -> None:
        mix(struct.pack("<Q", v & mask))

    def mix_str(s: str) -> None:
        b = s.encode("utf-8")
        mix_u64(len(b))
        mix(b)

    canon = os.path.realpath(model_dir) if model_dir else ""
    mix_str(canon if canon else model_dir)
    mix_u64(layer_begin)
    mix_u64(layer_end)
    mix_u64(experts)
    mix_u64(top_k)
    mix_u64(len(layer_sigs))
    for s in layer_sigs:
        mix_str(s)
    return h


def read_xemrd001(path: Path) -> Tuple[int, int, int, List[List[int]], Dict[str, float]]:
    """Parse an XE_MOE_ROUTE_DUMP (XEMRD001) binary trace into [L][E] counts."""
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != XEMRD_MAGIC:
        raise ValueError(f"{path} is not a valid XEMRD001 route dump")
    layers, experts, top_k, _reserved = struct.unpack_from("<4I", raw, 8)
    if layers < 1 or experts < 1 or top_k < 1:
        raise ValueError(f"Invalid XEMRD001 header in {path}: L={layers}, E={experts}, top_k={top_k}")
    counts = [[0] * experts for _ in range(layers)]
    off = 24
    records = 0
    tokens_l0 = 0
    total_pairs = 0
    uniq_sum = 0
    uniq_n = 0
    while off + 8 <= len(raw):
        _tok0, layer, rows, _pad = struct.unpack_from("<IBBH", raw, off)
        off += 8
        n = rows * top_k
        nbytes = 2 * n
        if off + nbytes > len(raw):
            break
        ids = struct.unpack_from(f"<{n}h", raw, off)
        off += nbytes
        if layer >= layers:
            continue
        uniq = set()
        for eid in ids:
            if eid < 0 or eid >= experts:
                raise ValueError(f"Out-of-range expert id {eid} in {path} (expected 0..{experts - 1})")
            counts[layer][eid] += 1
            uniq.add(eid)
        total_pairs += n
        uniq_sum += len(uniq)
        uniq_n += 1
        records += 1
        if layer == 0:
            tokens_l0 += rows
    return layers, experts, top_k, counts, {
        "records": float(records),
        "tokens_layer0": float(tokens_l0),
        "total_pairs": float(total_pairs),
        "mean_unique_per_call_layer": (uniq_sum / uniq_n) if uniq_n else 0.0,
    }


def serialize_xeh1(counts_le: Sequence[Sequence[int]], model_hash: int, total_pairs: Optional[int] = None) -> bytes:
    """Serialize counts[L][E] to XEH1 v1 bytes (exact size 36 + 4*L*E)."""
    layers = len(counts_le)
    experts = len(counts_le[0]) if layers else 0
    if layers < 1 or experts < 1:
        raise ValueError("counts_le must be non-empty [L][E]")
    flat: List[int] = []
    s = 0
    for row in counts_le:
        if len(row) != experts:
            raise ValueError("All layers must share identical expert count E")
        for v in row:
            iv = int(v)
            if iv < 0 or iv > 0xFFFFFFFF:
                raise ValueError(f"Count out of u32 range: {iv}")
            flat.append(iv)
            s += iv
    pairs = s if total_pairs is None else int(total_pairs)
    hdr = struct.pack("<IIQIIQ", XEH1_MAGIC, XEH1_VERSION, model_hash & 0xFFFFFFFFFFFFFFFF, layers, experts, pairs)
    body = hdr + struct.pack(f"<{len(flat)}I", *flat)
    crc = crc32c(body)
    return body + struct.pack("<I", crc)


def write_xeh1_atomic(path: Path, payload: bytes) -> None:
    """Atomic write matching MoeHotProfile::save_atomic() (tmp + fsync + replace + dir fsync)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        view = memoryview(payload)
        off = 0
        while off < len(view):
            n = os.write(fd, view[off:])
            if n <= 0:
                raise OSError(f"Short write to {tmp}")
            off += n
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(str(tmp), str(path))
    parent = str(path.parent) if str(path.parent) else "."
    dfd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(dfd)
    except OSError:
        pass
    finally:
        os.close(dfd)


def parse_xeh1(path: Path, expected_hash: Optional[int] = None, expected_shape: Optional[Tuple[int, int]] = None):
    raw = path.read_bytes()
    if len(raw) < XEH1_HEADER_BYTES + 4:
        raise ValueError(f"XEH1 {path}: truncated ({len(raw)} bytes)")
    magic, version, mhash, layers, experts, pairs = struct.unpack_from("<IIQIIQ", raw, 0)
    if magic != XEH1_MAGIC:
        raise ValueError(f"XEH1 {path}: bad magic 0x{magic:08x}")
    if version != XEH1_VERSION:
        raise ValueError(f"XEH1 {path}: unsupported version {version}")
    expected_bytes = XEH1_HEADER_BYTES + 4 * layers * experts + 4
    if len(raw) != expected_bytes:
        raise ValueError(f"XEH1 {path}: size {len(raw)} != expected {expected_bytes}")
    stored_crc = struct.unpack_from("<I", raw, len(raw) - 4)[0]
    calc_crc = crc32c(raw[:-4])
    if stored_crc != calc_crc:
        raise ValueError(f"XEH1 {path}: CRC32C mismatch (stored 0x{stored_crc:08x} != calc 0x{calc_crc:08x})")
    if expected_hash is not None and mhash != (expected_hash & 0xFFFFFFFFFFFFFFFF):
        raise ValueError(f"XEH1 {path}: model_hash 0x{mhash:016x} != expected 0x{expected_hash:016x}")
    if expected_shape is not None and (layers, experts) != expected_shape:
        raise ValueError(f"XEH1 {path}: shape ({layers},{experts}) != expected {expected_shape}")
    flat = struct.unpack_from(f"<{layers * experts}I", raw, XEH1_HEADER_BYTES)
    counts = [list(flat[l * experts : (l + 1) * experts]) for l in range(layers)]
    return {
        "model_hash": mhash,
        "layers": layers,
        "experts": experts,
        "pairs": pairs,
        "crc32c": calc_crc,
        "file_bytes": len(raw),
    }, counts


def analyze_counts(counts_le: Sequence[Sequence[int]], top_keep: int = 128) -> Dict[str, object]:
    """Compute per-layer coverage, dead experts, entropy, and B580 resident fit table."""
    L = len(counts_le)
    E = len(counts_le[0]) if L else 0
    dead_rates = []
    entropies = []
    mass_at_keep = []
    cov90, cov95, cov98 = [], [], []
    log_e = math.log(max(2, E))

    for row in counts_le:
        tot = sum(row)
        dead = sum(1 for c in row if c == 0)
        dead_rates.append(dead / max(1, E))
        if tot == 0:
            entropies.append(0.0)
            mass_at_keep.append(0.0)
            cov90.append(0)
            cov95.append(0)
            cov98.append(0)
            continue
        sr = sorted(row, reverse=True)
        ent = 0.0
        for c in sr:
            if c > 0:
                p = c / tot
                ent -= p * math.log(p)
        entropies.append(ent / log_e)
        mass_at_keep.append(sum(sr[: min(top_keep, E)]) / tot)
        acc = 0.0
        c90 = c95 = c98 = E
        for idx, c in enumerate(sr, 1):
            acc += c / tot
            if c90 == E and acc >= 0.90:
                c90 = idx
            if c95 == E and acc >= 0.95:
                c95 = idx
            if c98 == E and acc >= 0.98:
                c98 = idx
        cov90.append(c90)
        cov95.append(c95)
        cov98.append(c98)

    # Exact Qwen4-35B-A3B B580 12 GB (11.2 GiB usable, 128K INT8 KV + 0.65 GiB scratch) fit math.
    non_routed_gib = 2.044
    kv_128k_gib = (131072 * (10 * 1040 + 10 * 64)) / (1024 ** 3) + (60.0 / 1024.0)
    scratch_gib = 0.65
    fixed_gib = non_routed_gib + kv_128k_gib + scratch_gib
    b580_fits = []
    for label, kept, eb_bytes in (
        ("EXL3 4.0b E=256", 256, 1_588_224),
        ("EXL3 4.0b E=128", 128, 1_588_224),
        ("EXL3 3.5b E=128", 128, 1_391_616),
        ("EXL3 3.0b E=128", 128, 1_195_008),
    ):
        moe_gib = (40 * kept * eb_bytes) / (1024 ** 3)
        tot_gib = fixed_gib + moe_gib
        b580_fits.append({
            "config": label,
            "moe_gib": round(moe_gib, 3),
            "total_gib": round(tot_gib, 3),
            "fits_b580_11p2": tot_gib <= 11.2,
            "headroom_gib": round(11.2 - tot_gib, 3),
        })

    return {
        "layers": L,
        "experts": E,
        "nonzero_entries": sum(1 for row in counts_le for c in row if c > 0),
        "total_pairs": sum(sum(row) for row in counts_le),
        "mean_dead_expert_pct": round(100.0 * sum(dead_rates) / max(1, L), 2),
        "mean_norm_entropy": round(sum(entropies) / max(1, L), 4),
        "top_keep": top_keep,
        "mean_mass_at_top_keep_pct": round(100.0 * sum(mass_at_keep) / max(1, L), 2),
        "mean_experts_for_90pct": round(sum(cov90) / max(1, L), 1),
        "mean_experts_for_95pct": round(sum(cov95) / max(1, L), 1),
        "mean_experts_for_98pct": round(sum(cov98) / max(1, L), 1),
        "b580_128k_int8_fit": b580_fits,
    }


def _resolve_model_hash(args: argparse.Namespace, layers: int) -> int:
    if getattr(args, "model_dir", None):
        md = Path(args.model_dir)
        l0 = int(args.layer_begin)
        l1 = int(args.layer_end) if args.layer_end is not None else (l0 + layers)
        e, top_k, sigs = compute_qwen4_exl3_layer_sigs(md, l0, l1)
        return moe_hot_profile_identity(str(md), l0, l1, e, top_k, sigs)
    raw_h = getattr(args, "hash", "0")
    return int(str(raw_h), 0)


def _cmd_build(args: argparse.Namespace) -> int:
    counts: Optional[List[List[int]]] = None
    dump_stats: List[Dict[str, float]] = []
    layers = experts = 0
    for dp in args.route_dump:
        dl, de, _dtk, dc, st = read_xemrd001(Path(dp))
        if counts is None:
            layers, experts = dl, de
            counts = [[0] * experts for _ in range(layers)]
        elif (dl, de) != (layers, experts):
            raise ValueError(f"Route dump shape mismatch on {dp}: ({dl},{de}) != ({layers},{experts})")
        for l in range(layers):
            row_dst = counts[l]
            row_src = dc[l]
            for e in range(experts):
                row_dst[e] = min(0xFFFFFFFF, row_dst[e] + row_src[e])
        dump_stats.append({"file": Path(dp).name, **st})
    assert counts is not None

    mhash = _resolve_model_hash(args, layers)
    payload = serialize_xeh1(counts, mhash)
    out_path = Path(args.out)
    write_xeh1_atomic(out_path, payload)
    analysis = analyze_counts(counts, top_keep=args.top_keep)
    res = {
        "ok": True,
        "out": str(out_path),
        "file_bytes": len(payload),
        "model_hash": f"0x{mhash:016x}",
        "crc32c": f"0x{struct.unpack_from('<I', payload, len(payload) - 4)[0]:08x}",
        "dumps": dump_stats,
        "analysis": analysis,
    }
    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    expected_hash = None
    if args.model_dir:
        meta_tmp, _ = parse_xeh1(Path(args.profile))
        expected_hash = _resolve_model_hash(args, meta_tmp["layers"])
    meta, counts = parse_xeh1(Path(args.profile), expected_hash=expected_hash)
    analysis = analyze_counts(counts, top_keep=args.top_keep)
    print(json.dumps({
        "ok": True,
        "profile": Path(args.profile).name,
        "file_bytes": meta["file_bytes"],
        "model_hash": f"0x{meta['model_hash']:016x}",
        "hash_verified": expected_hash is not None,
        "crc32c": f"0x{meta['crc32c']:08x}",
        "analysis": analysis,
    }, indent=2))
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    merged: Optional[List[List[int]]] = None
    layers = experts = 0
    for spec in args.input:
        if "=" in spec:
            p_str, w_str = spec.rsplit("=", 1)
            weight = float(w_str)
        else:
            p_str, weight = spec, 1.0
        if weight < 0.0:
            raise ValueError(f"Negative weight for {p_str}: {weight}")
        meta, counts = parse_xeh1(Path(p_str))
        if merged is None:
            layers, experts = meta["layers"], meta["experts"]
            merged = [[0] * experts for _ in range(layers)]
        elif (meta["layers"], meta["experts"]) != (layers, experts):
            raise ValueError(f"Shape mismatch merging {p_str}")
        for l in range(layers):
            for e in range(experts):
                merged[l][e] = min(0xFFFFFFFF, merged[l][e] + int(round(counts[l][e] * weight)))
    assert merged is not None
    mhash = _resolve_model_hash(args, layers)
    payload = serialize_xeh1(merged, mhash)
    write_xeh1_atomic(Path(args.out), payload)
    print(json.dumps({
        "ok": True,
        "out": str(args.out),
        "file_bytes": len(payload),
        "model_hash": f"0x{mhash:016x}",
        "crc32c": f"0x{struct.unpack_from('<I', payload, len(payload) - 4)[0]:08x}",
        "analysis": analyze_counts(merged, top_keep=args.top_keep),
    }, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    ma, ca = parse_xeh1(Path(args.profile_a))
    mb, cb = parse_xeh1(Path(args.profile_b))
    if (ma["layers"], ma["experts"]) != (mb["layers"], mb["experts"]):
        raise ValueError("Profile shapes differ")
    L, E = ma["layers"], ma["experts"]
    k = min(args.top_k, E)
    overlaps = []
    b_mass_on_a_top = []
    for l in range(L):
        top_a = set(sorted(range(E), key=lambda e: (-ca[l][e], e))[:k])
        top_b = set(sorted(range(E), key=lambda e: (-cb[l][e], e))[:k])
        overlaps.append(len(top_a & top_b) / max(1, k))
        tot_b = sum(cb[l])
        b_mass_on_a_top.append((sum(cb[l][e] for e in top_a) / tot_b) if tot_b > 0 else 0.0)
    print(json.dumps({
        "layers": L,
        "experts": E,
        "top_k": k,
        "mean_topk_overlap_pct": round(100.0 * sum(overlaps) / max(1, L), 2),
        "mean_b_mass_covered_by_a_topk_pct": round(100.0 * sum(b_mass_on_a_top) / max(1, L), 2),
    }, indent=2))
    return 0


def _add_hash_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model-dir", default="", help="Qwen4 EXL3 model dir to compute exact moe_hot_profile_identity hash")
    p.add_argument("--layer-begin", type=int, default=0)
    p.add_argument("--layer-end", type=int, default=None)
    p.add_argument("--hash", default="0", help="Explicit 64-bit model hash (hex or int) when --model-dir is omitted")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build an XEH1 v1 hot-expert profile from one or more XEMRD001 route dumps")
    pb.add_argument("--route-dump", action="append", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--top-keep", type=int, default=128)
    pb.add_argument("--report-json", default="")
    _add_hash_args(pb)
    pb.set_defaults(func=_cmd_build)

    pi = sub.add_parser("inspect", help="Verify CRC32C (and optional model identity hash) and analyze coverage")
    pi.add_argument("profile")
    pi.add_argument("--top-keep", type=int, default=128)
    _add_hash_args(pi)
    pi.set_defaults(func=_cmd_inspect)

    pm = sub.add_parser("merge", help="Merge weighted XEH1 profiles (path or path=weight)")
    pm.add_argument("--input", action="append", required=True)
    pm.add_argument("--out", required=True)
    pm.add_argument("--top-keep", type=int, default=128)
    _add_hash_args(pm)
    pm.set_defaults(func=_cmd_merge)

    pc = sub.add_parser("compare", help="Compare top-K overlap and cross-domain mass coverage of two XEH1 profiles")
    pc.add_argument("profile_a")
    pc.add_argument("profile_b")
    pc.add_argument("--top-k", type=int, default=128)
    pc.set_defaults(func=_cmd_compare)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
