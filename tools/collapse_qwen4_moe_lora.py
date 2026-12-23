#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Collapse 3D per-expert Qwen4 `mlp.experts.down_proj` abliteration LoRAs into 2D `mlp.moe_out`.

For a MoE block whose output is:
    y = sum_{e in top_k} w_e * (W_e @ h_e) + g_s * (W_s @ h_s)

A post-output directional/abliteration LoRA applies the same output-space projection B @ M to
every expert:
    B_e = B  (uniform across all E experts, [H, r])
    A_e = M @ W_e  ([r, I])

Such an adapter is algebraically equivalent to a single compact 2D `mlp.moe_out` LoRA with:
    mlp.moe_out.lora_B.weight = B  ([H, r])
    mlp.moe_out.lora_A.weight = M  ([r, H])

This tool fails closed if:
- `B_e` is non-uniform across experts (beyond `--b-tol`), or disagrees with `shared_expert.down_proj.lora_B`.
- `--base-model` is supplied and the least-squares fit `A_e ~= M @ W_e` exceeds `--a-tol`.
- Writing an output adapter without `--base-model` or `--explicit-a-mode` (`neg_bt` / `pos_bt`), so an
  unknown `A` matrix is never fabricated silently.

Pure Python standard library (zero PyTorch / NumPy dependency).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_PREFIXES = (
    "base_model.model.model.language_model.layers.",
    "base_model.model.model.layers.",
    "model.language_model.layers.",
)

_EXPERT_DOWN_RE = re.compile(
    r"^(?P<pfx>(?:base_model\.model\.)?model(?:\.language_model)?\.layers\.)"
    r"(?P<layer>\d+)\.mlp\.experts\.down_proj\.lora_(?P<ab>[AB])\.weight$"
)
_SHARED_DOWN_RE = re.compile(
    r"^(?P<pfx>(?:base_model\.model\.)?model(?:\.language_model)?\.layers\.)"
    r"(?P<layer>\d+)\.mlp\.shared_expert\.down_proj\.lora_(?P<ab>[AB])\.weight$"
)


def _bf16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u & 0xFFFF) << 16))[0]


def _f32_to_bf16(v: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def _f16_to_f32(h: int) -> float:
    return struct.unpack("<f", struct.pack("<f", struct.unpack("<e", struct.pack("<H", h))[0]))[0]


def read_safetensors_header(path: Path) -> Tuple[int, Dict[str, dict]]:
    with path.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Oversized safetensors header ({hdr_len} bytes) in {path}")
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Short safetensors header read in {path}")
    header = json.loads(hdr_bytes.decode("utf-8"))
    header.pop("__metadata__", None)
    return 8 + hdr_len, header


def read_tensor_f32(path: Path, data_start: int, info: dict) -> Tuple[List[int], List[float]]:
    dtype = info["dtype"]
    shape = [int(d) for d in info["shape"]]
    off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    nbytes = off1 - off0
    numel = 1
    for d in shape:
        numel *= d
    with path.open("rb") as f:
        f.seek(data_start + off0)
        raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError(f"Short tensor read in {path}")
    if dtype == "F32":
        if nbytes != numel * 4:
            raise ValueError(f"F32 byte mismatch for shape {shape}: {nbytes}")
        return shape, list(struct.unpack(f"<{numel}f", raw))
    if dtype == "BF16":
        if nbytes != numel * 2:
            raise ValueError(f"BF16 byte mismatch for shape {shape}: {nbytes}")
        vals = struct.unpack(f"<{numel}H", raw)
        return shape, [_bf16_to_f32(u) for u in vals]
    if dtype == "F16":
        if nbytes != numel * 2:
            raise ValueError(f"F16 byte mismatch for shape {shape}: {nbytes}")
        vals = struct.unpack(f"<{numel}H", raw)
        return shape, [_f16_to_f32(u) for u in vals]
    raise ValueError(f"Unsupported safetensors dtype {dtype!r} (supported: F32, BF16, F16)")


def write_safetensors(path: Path, tensors: Dict[str, Tuple[str, List[int], List[float]]]) -> None:
    header: Dict[str, dict] = {}
    chunks: List[bytes] = []
    off = 0
    for name in sorted(tensors.keys()):
        dtype, shape, vals = tensors[name]
        if dtype == "F32":
            blob = struct.pack(f"<{len(vals)}f", *vals)
        elif dtype == "BF16":
            blob = struct.pack(f"<{len(vals)}H", *[_f32_to_bf16(v) for v in vals])
        elif dtype == "F16":
            blob = struct.pack(f"<{len(vals)}e", *vals)
        else:
            raise ValueError(f"Unsupported output dtype {dtype!r}")
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(blob)]}
        chunks.append(blob)
        off += len(blob)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _fro_norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _check_b_uniformity(b_3d: List[float], e_count: int, h_dim: int, r_dim: int) -> Tuple[List[float], float]:
    """Return (mean_B [H*r], max_rel_diff_across_experts)."""
    stride = h_dim * r_dim
    mean_b = [0.0] * stride
    inv_e = 1.0 / float(e_count)
    for e in range(e_count):
        base = e * stride
        for i in range(stride):
            mean_b[i] += b_3d[base + i]
    for i in range(stride):
        mean_b[i] *= inv_e
    mean_norm = _fro_norm(mean_b)
    if mean_norm == 0.0:
        max_abs = max((abs(x) for x in b_3d), default=0.0)
        return mean_b, max_abs
    max_rel = 0.0
    for e in range(e_count):
        base = e * stride
        diff_sq = 0.0
        for i in range(stride):
            d = b_3d[base + i] - mean_b[i]
            diff_sq += d * d
        rel = math.sqrt(diff_sq) / mean_norm
        if rel > max_rel:
            max_rel = rel
    return mean_b, max_rel


def _rel_diff(a: List[float], b: List[float]) -> float:
    denom = _fro_norm(b)
    diff_sq = sum((x - y) * (x - y) for x, y in zip(a, b))
    if denom == 0.0:
        return math.sqrt(diff_sq)
    return math.sqrt(diff_sq) / denom


def _solve_linear_system(mat: List[List[float]], rhs: List[List[float]]) -> List[List[float]]:
    """Gaussian elimination with partial pivoting for mat (n x n) * X = rhs (n x m)."""
    n = len(mat)
    m = len(rhs[0]) if rhs else 0
    a = [row[:] for row in mat]
    b = [row[:] for row in rhs]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-18:
            raise ValueError(f"Singular Gram matrix while solving for moe_out lora_A (pivot {col})")
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
        diag = a[col][col]
        for j in range(col, n):
            a[col][j] /= diag
        for j in range(m):
            b[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n):
                a[r][j] -= factor * a[col][j]
            for j in range(m):
                b[r][j] -= factor * b[col][j]
    return b


def _solve_moe_out_a_from_experts(
    a_3d: List[float],
    w_experts: List[List[float]],
    e_count: int,
    r_dim: int,
    h_dim: int,
    i_dim: int,
    shared_a: Optional[List[float]] = None,
    shared_w: Optional[List[float]] = None,
    ridge: float = 1e-8,
) -> Tuple[List[float], float]:
    """Solve M ([r, H]) minimizing sum_e ||M @ W_e - A_e||_F^2 (+ optional shared expert).

    Uses normal equations: M @ (sum W_e W_e^T + ridge*I) = sum A_e W_e^T.
    Returns (M_row_major [r*H], max_rel_residual).
    """
    gram = [[0.0] * h_dim for _ in range(h_dim)]
    for h in range(h_dim):
        gram[h][h] = ridge
    rhs = [[0.0] * r_dim for _ in range(h_dim)]

    pairs: List[Tuple[List[float], List[float]]] = []
    for e in range(e_count):
        ae = a_3d[e * r_dim * i_dim : (e + 1) * r_dim * i_dim]
        pairs.append((ae, w_experts[e]))
    if shared_a is not None and shared_w is not None:
        pairs.append((shared_a, shared_w))

    for ae, we in pairs:
        # Accumulate Gram = sum_e W_e W_e^T and RHS^T = sum_e W_e A_e^T
        for i in range(h_dim):
            wi = we[i * i_dim : (i + 1) * i_dim]
            for j in range(i, h_dim):
                wj = we[j * i_dim : (j + 1) * i_dim]
                s = 0.0
                for k in range(i_dim):
                    s += wi[k] * wj[k]
                gram[i][j] += s
                if j != i:
                    gram[j][i] += s
            for r in range(r_dim):
                ar = ae[r * i_dim : (r + 1) * i_dim]
                s = 0.0
                for k in range(i_dim):
                    s += wi[k] * ar[k]
                rhs[i][r] += s

    # Solve Gram @ M^T = RHS -> x[h][r] = M[r, h]
    x = _solve_linear_system(gram, rhs)
    m_mat = [0.0] * (r_dim * h_dim)
    for r in range(r_dim):
        for h in range(h_dim):
            m_mat[r * h_dim + h] = x[h][r]

    # Residual check: max_e ||M @ W_e - A_e||_F / (||A_e||_F + eps)
    max_rel_res = 0.0
    for ae, we in pairs:
        err_sq = 0.0
        ref_sq = 0.0
        for r in range(r_dim):
            mr = m_mat[r * h_dim : (r + 1) * h_dim]
            ar = ae[r * i_dim : (r + 1) * i_dim]
            for k in range(i_dim):
                pred = 0.0
                for h in range(h_dim):
                    pred += mr[h] * we[h * i_dim + k]
                d = pred - ar[k]
                err_sq += d * d
                ref_sq += ar[k] * ar[k]
        rel = math.sqrt(err_sq) / (math.sqrt(ref_sq) + 1e-12)
        if rel > max_rel_res:
            max_rel_res = rel
    return m_mat, max_rel_res


def _index_base_model_tensors(base_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    idx_file = base_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        for name, shard in data.get("weight_map", {}).items():
            index[name] = base_dir / shard
        return index
    single = base_dir / "model.safetensors"
    if single.is_file():
        _, hdr = read_safetensors_header(single)
        for name in hdr:
            index[name] = single
        return index
    for shard in sorted(base_dir.glob("*.safetensors")):
        _, hdr = read_safetensors_header(shard)
        for name in hdr:
            index[name] = shard
    return index


def _load_layer_down_weights(
    base_dir: Path,
    tensor_index: Dict[str, Path],
    header_cache: Dict[Path, Tuple[int, Dict[str, dict]]],
    layer: int,
    e_count: int,
    h_dim: int,
    i_dim: int,
) -> Tuple[List[List[float]], Optional[List[float]]]:
    def _get(name: str) -> Optional[Tuple[List[int], List[float]]]:
        p = tensor_index.get(name)
        if p is None or not p.is_file():
            return None
        if p not in header_cache:
            header_cache[p] = read_safetensors_header(p)
        dstart, hdr = header_cache[p]
        if name not in hdr:
            return None
        return read_tensor_f32(p, dstart, hdr[name])

    lp = f"model.language_model.layers.{layer}"
    packed = _get(f"{lp}.mlp.experts.down_proj.weight")
    if packed is None:
        packed = _get(f"model.layers.{layer}.mlp.experts.down_proj.weight")

    experts: List[List[float]] = []
    if packed is not None:
        sh, vals = packed
        if sh != [e_count, h_dim, i_dim]:
            raise ValueError(
                f"Layer {layer}: base experts down_proj shape {sh} != expected [{e_count}, {h_dim}, {i_dim}]"
            )
        stride = h_dim * i_dim
        for e in range(e_count):
            experts.append(vals[e * stride : (e + 1) * stride])
    else:
        for e in range(e_count):
            one = _get(f"{lp}.mlp.experts.{e}.down_proj.weight")
            if one is None:
                one = _get(f"model.layers.{layer}.mlp.experts.{e}.down_proj.weight")
            if one is None:
                raise ValueError(
                    f"Layer {layer}: missing base expert down_proj weight for expert {e} in {base_dir}"
                )
            sh, vals = one
            if sh != [h_dim, i_dim]:
                raise ValueError(
                    f"Layer {layer} expert {e}: shape {sh} != expected [{h_dim}, {i_dim}]"
                )
            experts.append(vals)

    shared = _get(f"{lp}.mlp.shared_expert.down_proj.weight")
    if shared is None:
        shared = _get(f"model.layers.{layer}.mlp.shared_expert.down_proj.weight")
    shared_w = None
    if shared is not None:
        sh, vals = shared
        if sh != [h_dim, i_dim]:
            raise ValueError(f"Layer {layer}: shared down_proj shape {sh} != expected [{h_dim}, {i_dim}]")
        shared_w = vals
    return experts, shared_w


def _transpose_b_scaled(mean_b: List[float], h_dim: int, r_dim: int, scale: float) -> List[float]:
    out = [0.0] * (r_dim * h_dim)
    for h in range(h_dim):
        for r in range(r_dim):
            out[r * h_dim + h] = scale * mean_b[h * r_dim + r]
    return out


def collapse_adapter(
    adapter_dir: Path,
    out_dir: Optional[Path] = None,
    base_model_dir: Optional[Path] = None,
    check_only: bool = False,
    b_tol: float = 1e-3,
    a_tol: float = 1e-2,
    explicit_a_mode: Optional[str] = None,
    out_dtype: str = "F32",
) -> dict:
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    data_start, header = read_safetensors_header(st_path)

    expert_pairs: Dict[int, Dict[str, str]] = {}
    shared_pairs: Dict[int, Dict[str, str]] = {}
    passthrough: List[str] = []
    prefix_by_layer: Dict[int, str] = {}

    for key in sorted(header.keys()):
        m_exp = _EXPERT_DOWN_RE.match(key)
        if m_exp:
            layer = int(m_exp.group("layer"))
            expert_pairs.setdefault(layer, {})[m_exp.group("ab")] = key
            prefix_by_layer[layer] = m_exp.group("pfx")
            continue
        m_sh = _SHARED_DOWN_RE.match(key)
        if m_sh:
            layer = int(m_sh.group("layer"))
            shared_pairs.setdefault(layer, {})[m_sh.group("ab")] = key
            prefix_by_layer.setdefault(layer, m_sh.group("pfx"))
            continue
        passthrough.append(key)

    if not expert_pairs:
        raise ValueError(f"No 3D mlp.experts.down_proj LoRA pairs found in {st_path}")

    base_index: Dict[str, Path] = {}
    header_cache: Dict[Path, Tuple[int, Dict[str, dict]]] = {}
    if base_model_dir is not None:
        base_index = _index_base_model_tensors(base_model_dir)
        if not base_index:
            raise FileNotFoundError(f"No safetensors tensors found in --base-model {base_model_dir}")

    report_layers = []
    out_tensors: Dict[str, Tuple[str, List[int], List[float]]] = {}
    ok = True

    # Copy any pass-through tensors unchanged (preserving exact dtype).
    if not check_only and out_dir is not None:
        for key in passthrough:
            info = header[key]
            sh, vals = read_tensor_f32(st_path, data_start, info)
            keep_dtype = info["dtype"] if info["dtype"] in ("F32", "BF16", "F16") else out_dtype
            out_tensors[key] = (keep_dtype, sh, vals)

    for layer in sorted(expert_pairs.keys()):
        ep = expert_pairs[layer]
        if "A" not in ep or "B" not in ep:
            raise ValueError(f"Layer {layer}: incomplete 3D mlp.experts.down_proj LoRA A/B pair")
        sh_a, a_3d = read_tensor_f32(st_path, data_start, header[ep["A"]])
        sh_b, b_3d = read_tensor_f32(st_path, data_start, header[ep["B"]])
        if len(sh_a) != 3 or len(sh_b) != 3:
            raise ValueError(
                f"Layer {layer}: expected 3D expert LoRA tensors, got A={sh_a}, B={sh_b}"
            )
        e_count, r_a, i_dim = sh_a
        e_b, h_dim, r_b = sh_b
        if e_count != e_b or r_a != r_b or r_a != rank:
            raise ValueError(
                f"Layer {layer}: shape mismatch A={sh_a}, B={sh_b}, adapter_config r={rank}"
            )

        mean_b, b_max_rel = _check_b_uniformity(b_3d, e_count, h_dim, rank)
        layer_info = {
            "layer": layer,
            "experts": e_count,
            "hidden_size": h_dim,
            "intermediate_size": i_dim,
            "rank": rank,
            "b_uniformity_max_rel": b_max_rel,
            "b_uniform": b_max_rel <= b_tol,
        }
        if not layer_info["b_uniform"]:
            ok = False

        # Check optional shared_expert.down_proj pair on the same layer.
        shared_a_vals: Optional[List[float]] = None
        if layer in shared_pairs:
            sp = shared_pairs[layer]
            if "A" not in sp or "B" not in sp:
                raise ValueError(f"Layer {layer}: incomplete mlp.shared_expert.down_proj LoRA A/B pair")
            ssha, sa = read_tensor_f32(st_path, data_start, header[sp["A"]])
            sshb, sb = read_tensor_f32(st_path, data_start, header[sp["B"]])
            if ssha != [rank, i_dim] or sshb != [h_dim, rank]:
                raise ValueError(
                    f"Layer {layer}: shared_expert.down_proj shape mismatch A={ssha}, B={sshb}"
                )
            sh_b_rel = _rel_diff(sb, mean_b)
            layer_info["shared_b_rel_diff"] = sh_b_rel
            if sh_b_rel > b_tol:
                layer_info["b_uniform"] = False
                ok = False
            shared_a_vals = sa

        if base_model_dir is not None:
            w_experts, w_shared = _load_layer_down_weights(
                base_model_dir, base_index, header_cache, layer, e_count, h_dim, i_dim
            )
            m_mat, a_rel_res = _solve_moe_out_a_from_experts(
                a_3d, w_experts, e_count, rank, h_dim, i_dim,
                shared_a=shared_a_vals, shared_w=w_shared if shared_a_vals is not None else None,
            )
            layer_info["a_fit_max_rel_residual"] = a_rel_res
            layer_info["a_fit_ok"] = a_rel_res <= a_tol
            if not layer_info["a_fit_ok"]:
                ok = False
        elif explicit_a_mode == "neg_bt":
            m_mat = _transpose_b_scaled(mean_b, h_dim, rank, -1.0)
            layer_info["a_source"] = "neg_bt"
        elif explicit_a_mode == "pos_bt":
            m_mat = _transpose_b_scaled(mean_b, h_dim, rank, 1.0)
            layer_info["a_source"] = "pos_bt"
        else:
            m_mat = None
            layer_info["a_source"] = "skipped_check_only" if check_only else "missing"

        if not check_only and out_dir is not None:
            if not layer_info["b_uniform"]:
                raise ValueError(
                    f"Fail-closed: layer {layer} lora_B is non-uniform across experts "
                    f"(max_rel={b_max_rel:.6g} > b_tol={b_tol:.6g})"
                )
            if m_mat is None:
                raise ValueError(
                    f"Fail-closed: layer {layer} cannot derive mlp.moe_out.lora_A.weight without "
                    "--base-model or --explicit-a-mode {neg_bt,pos_bt}"
                )
            if "a_fit_ok" in layer_info and not layer_info["a_fit_ok"]:
                raise ValueError(
                    f"Fail-closed: layer {layer} A_e ~= M @ W_e residual "
                    f"{layer_info['a_fit_max_rel_residual']:.6g} > a_tol={a_tol:.6g}"
                )
            pfx = prefix_by_layer[layer]
            out_tensors[f"{pfx}{layer}.mlp.moe_out.lora_A.weight"] = (out_dtype, [rank, h_dim], m_mat)
            out_tensors[f"{pfx}{layer}.mlp.moe_out.lora_B.weight"] = (out_dtype, [h_dim, rank], mean_b)

        report_layers.append(layer_info)

    summary = {
        "ok": ok,
        "adapter": str(adapter_dir),
        "rank": rank,
        "layers_checked": len(report_layers),
        "passthrough_tensors": len(passthrough),
        "b_tol": b_tol,
        "a_tol": a_tol,
        "layers": report_layers,
    }

    if not check_only and out_dir is not None:
        if not ok:
            raise ValueError("Fail-closed: adapter failed uniformity or residual checks")
        out_cfg = dict(cfg)
        tm = out_cfg.get("target_modules")
        if isinstance(tm, list):
            new_tm = [t for t in tm if t not in ("down_proj", "mlp.experts.down_proj")]
            if "moe_out" not in new_tm:
                new_tm.append("moe_out")
            out_cfg["target_modules"] = new_tm
        elif isinstance(tm, str):
            out_cfg["target_modules"] = ["moe_out"]
        else:
            out_cfg["target_modules"] = ["moe_out"]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "adapter_config.json").write_text(
            json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8"
        )
        write_safetensors(out_dir / "adapter_model.safetensors", out_tensors)
        summary["out_dir"] = str(out_dir)

    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Collapse uniform 3D Qwen4 mlp.experts.down_proj LoRAs into 2D mlp.moe_out adapters."
    )
    ap.add_argument("--adapter", required=True, type=Path, help="Input PEFT LoRA adapter directory.")
    ap.add_argument("--out", type=Path, default=None, help="Output collapsed adapter directory.")
    ap.add_argument(
        "--base-model",
        type=Path,
        default=None,
        help="Optional BF16/F16/F32 base model directory with down_proj weights for exact least-squares A fit.",
    )
    ap.add_argument(
        "--explicit-a-mode",
        choices=("neg_bt", "pos_bt"),
        default=None,
        help="Derive moe_out lora_A directly as -B^T or +B^T when no --base-model is provided.",
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Verify B_e uniformity (and A_e fit residual if --base-model is set) without writing output.",
    )
    ap.add_argument("--b-tol", type=float, default=1e-3, help="Max relative Frobenius diff for B_e uniformity.")
    ap.add_argument("--a-tol", type=float, default=1e-2, help="Max relative Frobenius residual for A_e ~= M @ W_e.")
    ap.add_argument(
        "--dtype",
        choices=("F32", "BF16", "F16"),
        default="F32",
        help="Output tensor dtype for collapsed moe_out weights (default: F32).",
    )
    ap.add_argument("--json", action="store_true", help="Print structured JSON summary.")
    args = ap.parse_args(argv)

    if not args.check_only and args.out is None:
        ap.error("--out is required unless --check-only is specified")

    try:
        summary = collapse_adapter(
            adapter_dir=args.adapter,
            out_dir=args.out,
            base_model_dir=args.base_model,
            check_only=args.check_only,
            b_tol=args.b_tol,
            a_tol=args.a_tol,
            explicit_a_mode=args.explicit_a_mode,
            out_dtype=args.dtype,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        status = "PASS" if summary["ok"] else "FAIL"
        print(f"[{status}] checked {summary['layers_checked']} layer(s) in {summary['adapter']} (r={summary['rank']})")
        for ly in summary["layers"]:
            msg = f"  layer {ly['layer']:2d}: B_max_rel={ly['b_uniformity_max_rel']:.3e} (uniform={ly['b_uniform']})"
            if "shared_b_rel_diff" in ly:
                msg += f", shared_B_rel={ly['shared_b_rel_diff']:.3e}"
            if "a_fit_max_rel_residual" in ly:
                msg += f", A_fit_rel={ly['a_fit_max_rel_residual']:.3e} (ok={ly['a_fit_ok']})"
            elif "a_source" in ly:
                msg += f", A_source={ly['a_source']}"
            print(msg)
        if "out_dir" in summary:
            print(f"Wrote collapsed adapter to {summary['out_dir']}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
