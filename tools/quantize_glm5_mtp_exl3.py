#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Quantize a GLM-5.3-Flash layer-45 NextN ("MTP") sidecar from FP8 to native EXL3 (mul1).

Input is an extracted FP8 sidecar directory as produced by
``tools/extract_glm5_mtp_sidecar.py`` (``model.safetensors`` + ``config.json`` holding
``model.language_model.layers.<L>.*``).  Output is a standalone EXL3 ``mul1`` sidecar
directory that ``xe-serve --mtp-weights <out> --mtp-k 3`` loads with zero extra conversion:
the 288 routed experts and the shared expert move from FP8 e4m3 + [128,128] block scales to
EXL3 ``mul1`` (trellis/suh/svh/mul1 tensors, Hadamard-128 incoherence transform), which
shrinks a 6.752 GiB FP8 draft block to ~2.12-2.54 GiB, frees ~629 backbone VRAM slots and
unlocks the engine's batched ``exl3_mul1_moe_dec_slab`` decode path.

What is quantized / what is kept (this mirrors ``glm5_validate_mtp_sidecar`` +
``validate_mtp_layer_tensors`` + ``validate_mlp_tensors`` in ``src/glm5_next_model.cpp``,
fail-closed):

* routed experts ``mlp.experts.<e>.{gate,up,down}_proj``      -> EXL3 mul1
* shared experts ``mlp.shared_experts.{gate,up,down}_proj``   -> EXL3 mul1 (the validator
  requires the whole sparse MoE to switch together; ``mlp.gate.weight`` is stored F16)
* ``mlp.gate.weight``                                          -> F16 (cast from BF16)
* ``mlp.gate.e_score_correction_bias``                         -> F32 (byte-identical)
* ``self_attn.*`` FP8/BF16, all RMS norms, ``eh_proj``/``enorm``/``hnorm``/
  ``shared_head.norm`` and the indexer tensors                  -> byte-identical copies

The EXL3 bitstream, mul1 codebook, super-tile geometry and the decode path implemented here
are exact ports of ``src/qwen4_exl3.hpp`` (``exl3_mul1_codebook_f32``,
``exl3_bit_end_positions``, ``exl3_tensor_core_perm``, ``exl3_decode_raw_trellis_to_T``,
``exl3_unpack_matrix_bf16``) and ``kernels/qwen4_exl3.cl`` so the produced ``.trellis`` /
``.suh`` / ``.svh`` / ``.mul1`` tensors decode bit-compatibly with the engine.

Encoder: per 16x16 trellis tile a beam search over the 16-bit mul1 state chain (targets are
the Hadamard-128-rotated matrix normalized to the codebook's unit sigma), followed by an
exact cyclic seam repair (a mini Viterbi over the ~12 wrap-around symbols that the linear
pass cannot see) and optional coordinate-descent rounds that re-run the interior beam
conditioned on the repaired seam.  Measured SNR vs the FP8 reference on Gaussian-like expert
matrices: ~16 dB at 3.0 bpw (beam 64, 2 rounds), ~15.5 dB at beam 32, ~13.3 dB at 2.5 bpw.
``--encode viterbi`` swaps the beam for the exact full-state Viterbi DP (small matrices
only; minutes per matrix).

Pure NumPy + standard library: no torch, no safetensors, no network.  CPU only, deterministic
for a given --seed (random-sign Hadamard vectors are seeded from the tensor name).

Examples::

    python3 tools/quantize_glm5_mtp_exl3.py ./glm5-mtp --out ./glm5-mtp-exl3
    python3 tools/quantize_glm5_mtp_exl3.py ./glm5-mtp --out ./glm5-mtp-exl3 --bpw 2.5
    python3 tools/quantize_glm5_mtp_exl3.py ./glm5-mtp --out ./glm5-mtp-exl3 --beam 64 --rounds 2 --verify

    xe-serve --model <main_model_dir> --mtp-weights ./glm5-mtp-exl3 --mtp-k 3 ...

Exit codes: 0 ok, 2 usage/schema error, 1 quantization or verification failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ====================================================================================
# EXL3 mul1 constants - pinned to src/qwen4_exl3.hpp / kernels/qwen4_exl3.cl
# ====================================================================================

EXL3_MUL1_CONST = 0x83DCD12D
EXL3_C_MUL1 = 0.00676727294921875
EXL3_D_MUL1 = -10.3828125
# MoE-decodable bitrates (kExl3NumMoeBitrates); bits2 = 2 * bpw.
SUPPORTED_BITS2 = (4, 5, 6, 7, 8, 10, 12)
BPW_TO_BITS2 = {2.0: 4, 2.5: 5, 3.0: 6, 3.5: 7, 4.0: 8, 5.0: 10, 6.0: 12}
BITS2_TO_BPW = {b: b / 2.0 for b in SUPPORTED_BITS2}

DTYPE_SIZE = {"F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I16": 2, "U8": 1, "I8": 1}

_TILE = 16           # trellis tile edge
_BLK = 128           # Hadamard block edge
_NWIN = 256          # 16x16 outputs per tile


class QuantError(Exception):
    """Usage / schema / verification problem (exit 2)."""


class RunError(Exception):
    """Quantization / verification failure (exit 1)."""


# ====================================================================================
# mul1 codebook, bit windows, tensor-core permutation, Hadamard-128
# ====================================================================================


def mul1_lut() -> np.ndarray:
    """[65536] f32 codebook; exact port of exl3_mul1_codebook_f32 (final value f16-rounded)."""
    s = np.arange(65536, dtype=np.uint64)
    h = (s * np.uint64(EXL3_MUL1_CONST)) & np.uint64(0xFFFFFFFF)
    bsum = np.zeros(65536, dtype=np.int64)
    for i in range(4):
        bsum += ((h >> np.uint64(8 * i)) & np.uint64(255)).astype(np.int64)
    vals = (1024.0 + bsum.astype(np.float64)) * EXL3_C_MUL1 + EXL3_D_MUL1
    return vals.astype(np.float16).astype(np.float32)


_LUT = mul1_lut()
_LUT_B = np.ascontiguousarray(_LUT, dtype=np.float32)


def bit_ends(bits2: int) -> np.ndarray:
    """Window end positions (exl3_bit_end_positions)."""
    if bits2 % 2 == 0:
        k = bits2 // 2
        return np.arange(1, _NWIN + 1, dtype=np.int64) * k
    ka = bits2 // 2
    ds = np.array([ka + ((0xAAAA >> j) & 1) for j in range(16)], dtype=np.int64)
    csum = np.cumsum(ds)
    bpb = int(csum[-1])
    return (np.arange(_NWIN) // 16) * bpb + csum[np.arange(_NWIN) % 16]


def bit_shifts(bits2: int) -> np.ndarray:
    """ds[j] = symbol width feeding window j (bits [ends[j-1], ends[j]))."""
    return np.diff(bit_ends(bits2), prepend=0).astype(np.int64)


def tensor_core_perm() -> np.ndarray:
    """exl3_tensor_core_perm: stream output j lands at tile-flat position perm[j]."""
    p = np.empty(_NWIN, dtype=np.int64)
    idx = 0
    for t in range(32):
        r0 = 2 * (t % 4)
        c0 = t // 4
        for r, c in ((r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
                     (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8)):
            p[idx] = _TILE * r + c
            idx += 1
    return p


_PERM = tensor_core_perm()


def hadamard_128() -> np.ndarray:
    """Normalized symmetric Sylvester Hadamard H128 (H @ H == I)."""
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < _BLK:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(_BLK)).astype(np.float32)


_HM = hadamard_128()


def h_transform(x: np.ndarray) -> np.ndarray:
    """T = H128 x H128 per 128x128 block (block-diagonal Hadamard on both axes)."""
    k, n = x.shape
    bk, bn = k // _BLK, n // _BLK
    xb = x.reshape(bk, _BLK, bn, _BLK).transpose(0, 2, 1, 3).reshape(-1, _BLK, _BLK)
    y = np.einsum("ij,bjk,lk->bil", _HM, xb, _HM, optimize=True)
    return y.reshape(bk, bn, _BLK, _BLK).transpose(0, 2, 1, 3).reshape(k, n)


# ====================================================================================
# Trellis stream <-> tensors (decode = exact port of the engine's reader)
# ====================================================================================


def states_to_stream(states: np.ndarray, bits2: int) -> np.ndarray:
    """Window states [nt, 256] -> cyclic bit stream [nt, 128*bits2] (uint8 0/1)."""
    ds = bit_shifts(bits2)
    nbits = 128 * bits2
    nt = states.shape[0]
    stream = np.zeros((nt, nbits), dtype=np.uint8)
    pos = 0
    for j in range(_NWIN):
        w = int(ds[j])
        sym = (states[:, j] & np.uint32((1 << w) - 1)).astype(np.int64)
        for b in range(w):
            stream[:, pos + w - 1 - b] = ((sym >> b) & 1).astype(np.uint8)
        pos += w
    assert pos == nbits
    return stream


def stream_to_trellis(stream: np.ndarray, k: int, n: int, bits2: int) -> np.ndarray:
    """Stream bits [nt, nbits] -> trellis u16 [k/16, n/16, 8*bits2].

    Stream bit p lives in u32 word p>>5 at bit 31-(p&31); words are stored as little-endian
    u16 halves (tile[2w] = low half) - the exact inverse of exl3_decode_tile16_fast's
    words[w] = tile[2w] | tile[2w+1]<<16.
    """
    nwords = 4 * bits2
    nt = stream.shape[0]
    packed = np.packbits(stream.reshape(nt * nwords, 32), axis=1, bitorder="big")
    words = np.ascontiguousarray(packed[:, ::-1]).view(np.uint32).reshape(nt, nwords)
    inter = np.empty((nt, nwords, 2), dtype=np.uint16)
    inter[:, :, 0] = (words & np.uint32(0xFFFF)).astype(np.uint16)
    inter[:, :, 1] = (words >> np.uint32(16)).astype(np.uint16)
    return inter.reshape(k // _TILE, n // _TILE, 8 * bits2)


def stream_window_states(stream: np.ndarray, bits2: int) -> np.ndarray:
    """The window states the DECODER sees (exact cyclic read; ports exl3_make_bit_windows)."""
    ends = bit_ends(bits2)
    nbits = 128 * bits2
    nt = stream.shape[0]
    cyc = np.concatenate([stream, stream[:, :32]], axis=1)
    starts = ends - 16
    starts = np.where(starts < 0, starts + nbits, starts)
    st = np.zeros((nt, _NWIN), dtype=np.uint32)
    for i in range(16):
        bits = cyc[np.arange(nt)[:, None], (starts[None, :] + i)]
        st |= bits.astype(np.uint32) << np.uint32(15 - i)
    return st


def decode_trellis_t(trellis: np.ndarray, k: int, n: int, bits2: int) -> np.ndarray:
    """trellis u16/i16 [k/16, n/16, 8*bits2] -> T [k, n] f32 (exl3_decode_raw_trellis_to_T)."""
    stream_t = np.ascontiguousarray(trellis).view(np.uint16).reshape(k // _TILE, n // _TILE, 4 * bits2, 2)
    words = stream_t[..., 0].astype(np.uint32) | (stream_t[..., 1].astype(np.uint32) << np.uint32(16))
    wf = words.reshape(-1, 4 * bits2)
    ends = bit_ends(bits2)
    nbits = 128 * bits2
    start = ends - 16
    start = np.where(start < 0, start + nbits, start)
    w0 = start >> 5
    bo = start & 31
    nwords = 4 * bits2
    w1 = np.where(w0 + 1 == nwords, 0, w0 + 1)
    st = np.empty((wf.shape[0], _NWIN), dtype=np.uint32)
    for j in range(_NWIN):
        a, bb, o = int(w0[j]), int(w1[j]), int(bo[j])
        if o <= 16:
            st[:, j] = (wf[:, a] >> np.uint32(16 - o)) & np.uint32(0xFFFF)
        else:
            st[:, j] = ((wf[:, a] << np.uint32(o - 16)) |
                        (wf[:, bb] >> np.uint32(48 - o))) & np.uint32(0xFFFF)
    vals = _LUT_B[st & np.uint32(0xFFFF)]
    out = np.empty((wf.shape[0], _NWIN), dtype=np.float32)
    out[:, _PERM] = vals
    return out.reshape(k // _TILE, n // _TILE, _TILE, _TILE).transpose(0, 2, 1, 3).reshape(k, n)


def decode_matrix(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, bits2: int) -> np.ndarray:
    """Full EXL3 matrix decode: W(in, out) [k, n] = suh * (H128 T H128) * svh."""
    t = decode_trellis_t(trellis, suh.shape[0], svh.shape[0], bits2)
    return h_transform(t) * suh[:, None] * svh[None, :]


# ====================================================================================
# Encoders (beam / Viterbi + cyclic seam repair + coordinate descent)
# ====================================================================================


def _tile_targets(t: np.ndarray, bits2: int) -> np.ndarray:
    """T [k, n] -> per-tile stream-order targets [nt, 256] (t_j = T_tile.flat[perm[j]])."""
    tk, tn = t.shape[0] // _TILE, t.shape[1] // _TILE
    tiles = t.reshape(tk, _TILE, tn, _TILE).transpose(0, 2, 1, 3).reshape(-1, _NWIN)
    return np.ascontiguousarray(tiles[:, _PERM])


def _beam_dp(targets: np.ndarray, bits2: int, beam: int, wins: Sequence[int],
             seed_regs: np.ndarray, fixed: Optional[Dict[int, np.ndarray]] = None) -> np.ndarray:
    """Beam search over a window range.

    targets: [nt, 256] stream-order targets.  wins: window indices in bit order.
    seed_regs: [nt, S] register frontier *entering* wins[0] - use all 65536 registers (cost
    0) for a free start, or the single fixed interior register for boundary conditioning.
    fixed: optional {window j -> [nt] symbol} for steps whose symbol is held fixed (the
    seam's flush windows keep their interior symbols; only their emissions are counted).
    Returns window states [nt, 256]; windows outside `wins` are zero.
    """
    ds = bit_shifts(bits2)
    nt = targets.shape[0]
    rows = np.arange(nt)
    hist_states: List[np.ndarray] = [seed_regs.astype(np.uint32).copy()]
    hist_parent: List[np.ndarray] = [np.zeros((nt, seed_regs.shape[1]), dtype=np.int32)]
    cur_states, cur_cost = hist_states[0], np.zeros((nt, seed_regs.shape[1]), dtype=np.float32)
    for j in wins:
        j = int(j)
        d = int(ds[j])
        fixed_sym = None if fixed is None else fixed.get(j)
        if fixed_sym is None:
            cand = ((cur_states[:, :, None] << np.uint32(d)) & np.uint32(0xFFFF)) + \
                   np.arange(1 << d, dtype=np.uint32)[None, None, :]
            ce = (_LUT_B[cand.reshape(-1)].reshape(nt, cur_states.shape[1], -1) -
                  targets[:, j:j + 1, None]) ** 2
            total = (ce + cur_cost[:, :, None]).reshape(nt, -1)
        else:
            cand = (((cur_states[:, :, None] << np.uint32(d)) & np.uint32(0xFFFF)) |
                    fixed_sym.astype(np.uint32)[:, None, None])
            ce = (_LUT_B[cand[:, :, 0]] - targets[:, j][:, None]) ** 2  # [nt, B]
            total = ce + cur_cost  # one candidate per frontier register
        width = min(beam, total.shape[1])
        if width < total.shape[1]:
            part = np.argpartition(total, width - 1, axis=1)[:, :width]
        else:
            part = np.arange(total.shape[1])[None, :].repeat(nt, 0)
        cur_cost = np.take_along_axis(total, part, axis=1)
        # free steps lay candidates out as (parent, symbol) pairs; fixed steps have one
        # candidate per parent, so the flat index IS the parent index
        parent = (part if fixed_sym is not None else (part // (1 << d))).astype(np.int32)
        cur_states = np.take_along_axis(cand.reshape(nt, -1), part, axis=1).astype(np.uint32)
        hist_states.append(cur_states.copy())
        hist_parent.append(parent)
    states = np.zeros((nt, _NWIN), dtype=np.uint32)
    last = len(wins)
    b = cur_cost.argmin(axis=1)
    for k in range(last, 0, -1):
        states[:, int(wins[k - 1])] = hist_states[k][rows, b]
        b = hist_parent[k][rows, b]
    return states


def _viterbi_dp(targets: np.ndarray, bits2: int, wins: Sequence[int],
                seed_regs: np.ndarray, chunk: int = 16) -> np.ndarray:
    """Exact 65536-state DP over a window range (free start = all-registers seed)."""
    ds = bit_shifts(bits2)
    nt = targets.shape[0]
    states = np.zeros((nt, _NWIN), dtype=np.uint32)
    for c0 in range(0, nt, chunk):
        c1 = min(c0 + chunk, nt)
        n = c1 - c0
        rows = np.arange(n)
        tg = targets[c0:c1]
        seed = seed_regs[c0:c1]
        cost = np.zeros((n, 65536), dtype=np.float32)
        if seed.shape[1] == 1:
            cost[rows, seed[:, 0]] = 0.0
            mask = np.ones_like(cost)
            mask[rows, seed[:, 0]] = 0.0
            cost += mask * 1e9
        backs = []
        for j in wins:
            d = int(ds[j])
            cc = cost.reshape(n, 1 << d, 1 << (16 - d))
            mn = cc.min(axis=1)
            backs.append(cc.argmin(axis=1).astype(np.uint16))
            cost = (_LUT_B[None, :] - tg[:, int(j):int(j) + 1]) ** 2 + np.repeat(mn, 1 << d, axis=1)
        s = cost.argmin(axis=1).astype(np.int64)
        for k in range(len(wins) - 1, -1, -1):
            d = int(ds[int(wins[k])])
            states[c0:c1, int(wins[k])] = s.astype(np.uint32)
            m = s >> d
            y = backs[k][rows, m].astype(np.int64)
            s = m | (y << (16 - d))
    return states


def seam_bounds(bits2: int) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """(ends, ds, j0, j_free, j_flush): cyclic seam symbol/window layout."""
    ends = bit_ends(bits2)
    ds = bit_shifts(bits2)
    nbits = int(ends[255])
    j0 = int(np.searchsorted(ends, nbits - 16, side="right")) - 1  # last interior window
    j_free = int(np.searchsorted(ends, 16, side="right"))          # windows 0..j_free-1 wrap
    j_flush = j_free
    while int(ends[j_flush]) - 16 < int(ends[j_free - 1]):
        j_flush += 1
    return ends, ds, j0, j_free, j_flush


def _seam_repair(states: np.ndarray, targets: np.ndarray, bits2: int, seam_beam: int,
                 chunk: int = 16) -> np.ndarray:
    """Mini-Viterbi over the cyclic seam symbols (exact when seam_beam == 65536).

    The interior windows are fixed boundary conditions; the wrap symbols (windows j0+1..255
    and 0..j_flush-1) are re-optimized jointly, with the flush windows keeping their interior
    symbols while their emissions are counted.  This removes the phantom-window error a
    linear pass suffers at the cyclic boundary.
    """
    ends, ds, j0, j_free, j_flush = seam_bounds(bits2)
    nbits = int(ends[255])
    steps = list(range(j0 + 1, _NWIN)) + list(range(0, j_flush))
    nt = states.shape[0]
    out = states.copy()
    for c0 in range(0, nt, chunk):
        c1 = min(c0 + chunk, nt)
        tg = targets[c0:c1]
        stream = states_to_stream(states[c0:c1], bits2)
        e0 = int(ends[j0])
        reg = np.zeros((c1 - c0,), dtype=np.uint32)
        for i in range(16):
            reg |= stream[:, (e0 - 16 + i) % nbits].astype(np.uint32) << np.uint32(15 - i)
        fixed = {}
        for j in range(j_free, j_flush):
            fixed[j] = states[c0:c1, j] & np.uint32((1 << int(ds[j])) - 1)
        repaired = _beam_dp(tg, bits2, seam_beam, steps, reg[:, None], fixed)
        out[c0:c1, steps] = repaired[:, steps]
    return out


def _interior_beam(states: np.ndarray, targets: np.ndarray, bits2: int, beam: int,
                   dp_mode: str, chunk: int) -> np.ndarray:
    """Re-run the interior windows conditioned on the repaired seam (coordinate descent)."""
    ends, ds, j0, j_free, j_flush = seam_bounds(bits2)
    nbits = int(ends[255])
    nt = states.shape[0]
    stream = states_to_stream(states, bits2)
    e_s = int(ends[j_flush - 1])
    reg = np.zeros((nt,), dtype=np.uint32)
    for i in range(16):
        reg |= stream[:, (e_s - 16 + i) % nbits].astype(np.uint32) << np.uint32(15 - i)
    wins = list(range(j_flush, j0 + 1))
    if dp_mode == "viterbi":
        new = _viterbi_dp(targets, bits2, wins, reg[:, None], min(chunk, 16))
    else:
        new = _beam_dp(targets, bits2, beam, wins, reg[:, None])
    out = states.copy()
    out[:, wins] = new[:, wins]
    return out


def quantize_tile_targets(t_norm_targets: np.ndarray, bits2: int, beam: int, rounds: int,
                          dp_mode: str, seam_beam: int, exact_seam: bool, chunk: int) -> np.ndarray:
    """Encode tile targets [nt, 256] -> window states [nt, 256]."""
    nt = t_norm_targets.shape[0]
    free_seed = np.arange(65536, dtype=np.uint32)[None, :].repeat(min(nt, chunk), axis=0)
    sb = 65536 if exact_seam else seam_beam
    # main pass (free start); tile-chunked because the seed frontier is the full state space
    main_chunk = min(nt, chunk, 32 if sb >= 65536 or dp_mode == "viterbi" else 64)
    best_states = np.zeros((nt, _NWIN), dtype=np.uint32)
    best_cost = math.inf
    for c0 in range(0, nt, main_chunk):
        c1 = min(c0 + main_chunk, nt)
        tg = t_norm_targets[c0:c1]
        seed = free_seed[:c1 - c0]
        if dp_mode == "viterbi":
            states = _viterbi_dp(tg, bits2, list(range(_NWIN)), seed, min(chunk, 16))
        else:
            states = _beam_dp(tg, bits2, beam, list(range(_NWIN)), seed)
        states = _seam_repair(states, tg, bits2, sb, min(chunk, 16))
        best_states[c0:c1] = states
    best_cost = _measured_cost(best_states, t_norm_targets, bits2)
    for _ in range(max(0, rounds)):
        cand = _interior_beam(best_states, t_norm_targets, bits2, beam, dp_mode, chunk)
        cand = _seam_repair(cand, t_norm_targets, bits2, sb, min(chunk, 16))
        c = _measured_cost(cand, t_norm_targets, bits2)
        if c < best_cost:
            best_cost = c
            best_states = cand
    return best_states


def _measured_cost(states: np.ndarray, targets: np.ndarray, bits2: int) -> float:
    """True decode error energy: the decoder's own window readback vs targets."""
    stream = states_to_stream(states, bits2)
    got = _LUT_B[stream_window_states(stream, bits2)]
    return float(((got - targets) ** 2).sum())


# ====================================================================================
# One projection matrix: FP8 [N, K] -> EXL3 mul1 tensors
# ====================================================================================


def sign_vectors(base: str, k: int, n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic random-sign Hadamard vectors suh [k], svh [n] (float32, values +-1)."""
    digest = hashlib.sha256(base.encode("utf-8")).digest()
    key = [seed] + list(struct.unpack("<4I", digest[:16]))
    rng = np.random.default_rng(key)
    suh = (rng.integers(0, 2, k) * 2 - 1).astype(np.float32)
    svh = (rng.integers(0, 2, n) * 2 - 1).astype(np.float32)
    return suh, svh


def encode_one(base: str, w_nk: np.ndarray, bits2: int, seed: int, beam: int, rounds: int,
               dp_mode: str, seam_beam: int, exact_seam: bool, tile_chunk: int) -> Dict:
    """w_nk: dequantized FP8 reference [N, K] float32 (N = out, K = in). Returns EXL3 tensors."""
    n, k = w_nk.shape
    if k % _BLK or n % _BLK:
        raise QuantError(f"{base}: EXL3 needs N,K multiples of {_BLK} (got {n}x{k})")
    suh, svh = sign_vectors(base, k, n, seed)
    # Forward incoherence transform: T = H128 (W^T * suh * svh) H128, normalized to codebook sigma.
    wt = np.ascontiguousarray(w_nk.T, dtype=np.float32)
    t_raw = h_transform(wt * suh[:, None] * svh[None, :])
    if not np.isfinite(t_raw).all():
        raise RunError(f"{base}: FP8 dequantization produced non-finite values")
    std = float(np.sqrt(np.mean(t_raw * t_raw, dtype=np.float64)))
    if not math.isfinite(std) or std <= 0.0:
        # degenerate (all-zero) matrix: emit zero trellis with unit signs; engine decodes zeros
        tk, tn = k // _TILE, n // _TILE
        z = np.zeros((tk, tn, 8 * bits2), dtype=np.uint16)
        return {"trellis": z, "suh": suh.astype(np.float16),
                "svh": svh.astype(np.float16), "snr_db": float("inf"),
                "max_abs_err": 0.0, "zero": True}
    t_norm = t_raw * (1.0 / std)
    targets = _tile_targets(t_norm, bits2)
    states = quantize_tile_targets(targets, bits2, beam, rounds, dp_mode, seam_beam,
                                   exact_seam, tile_chunk)
    stream = states_to_stream(states, bits2)
    trellis = stream_to_trellis(stream, k, n, bits2)
    # stored svh carries the magnitude so the engine decode reproduces the original scale
    svh_stored = (svh * np.float32(std)).astype(np.float16)
    suh_stored = suh.astype(np.float16)
    # honest SNR: decode the artifact bytes with the engine-exact reader
    what = decode_matrix(trellis.astype(np.uint16), suh_stored.astype(np.float16),
                         svh_stored.astype(np.float16), bits2)  # [k, n]
    what_nk = np.ascontiguousarray(what.T)  # [n, k]
    err = what_nk - w_nk
    sig = float(np.sum(w_nk.astype(np.float64) ** 2))
    noise = float(np.sum(err.astype(np.float64) ** 2))
    if sig > 0:
        snr_db = 10.0 * math.log10(sig / max(noise, 1e-30))
    else:
        snr_db = float("inf") if noise == 0 else float("-inf")
    return {"trellis": trellis.astype(np.uint16), "suh": suh_stored, "svh": svh_stored,
            "snr_db": snr_db, "max_abs_err": float(np.max(np.abs(err))), "zero": False}


# ====================================================================================
# FP8 e4m3 decoding (exact e4m3fn semantics, NaN at 0x7F/0xFF like torch.float8_e4m3fn)
# ====================================================================================


def _build_e4m3_table() -> np.ndarray:
    tab = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            tab[b] = np.nan
        elif e == 0:
            tab[b] = m * 2.0 ** -9
        else:
            tab[b] = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        if s:
            tab[b] = -tab[b]
    return tab


_E4M3 = _build_e4m3_table()


def dequant_fp8(w_u8: np.ndarray, scale_inv: np.ndarray) -> np.ndarray:
    """W [N, K] f32 = e4m3(w) * scale_inv[n//128, k//128]."""
    n, k = int(w_u8.shape[0]), int(w_u8.shape[1])
    vals = _E4M3[np.ascontiguousarray(w_u8, dtype=np.uint8).reshape(-1)].reshape(n, k)
    sn, sk = scale_inv.shape
    need = ((n + 127) // 128, (k + 127) // 128)
    if (sn, sk) != need:
        raise QuantError(f"weight_scale_inv shape {(sn, sk)} != expected {need}")
    block = np.repeat(np.repeat(scale_inv.astype(np.float32), 128, axis=0), 128, axis=1)[:n, :k]
    return vals * block


# ====================================================================================
# Minimal safetensors reader/writer (header JSON + data, no external deps)
# ====================================================================================


class StReader:
    """MMap-backed safetensors reader."""

    def __init__(self, path: str):
        self.path = path
        self._mm = None
        with open(path, "rb") as f:
            head = f.read(8)
        if len(head) != 8:
            raise QuantError(f"{path}: not a safetensors file (short header)")
        n = struct.unpack("<Q", head)[0]
        if n <= 0 or n > 256 * 1024 * 1024:
            raise QuantError(f"{path}: implausible safetensors header length {n}")
        with open(path, "rb") as f:
            f.seek(8)
            js = f.read(n)
        try:
            hdr = json.loads(js.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise QuantError(f"{path}: safetensors header is not valid JSON ({e})")
        if not isinstance(hdr, dict):
            raise QuantError(f"{path}: safetensors header is not a JSON object")
        self._base = 8 + n
        self.entries: Dict[str, dict] = {}
        for name, ent in hdr.items():
            if name == "__metadata__":
                continue
            if not isinstance(ent, dict) or "dtype" not in ent or "shape" not in ent \
                    or "data_offsets" not in ent:
                raise QuantError(f"{path}: malformed header entry for {name!r}")
            a, b = ent["data_offsets"]
            item = DTYPE_SIZE.get(ent["dtype"])
            if item is None:
                raise QuantError(f"{path}: tensor {name!r} has unsupported dtype {ent['dtype']!r}")
            want = math.prod(ent["shape"]) * item
            if b - a != want:
                raise QuantError(f"{path}: tensor {name!r} spans {b - a} bytes, dtype*shape needs {want}")
            self.entries[name] = {"dtype": ent["dtype"], "shape": list(ent["shape"]),
                                  "off": self._base + a, "nbytes": want}

    def mmap(self) -> "mmap.mmap":
        import mmap
        if self._mm is None:
            with open(self.path, "rb") as f:
                self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mm

    def has(self, name: str) -> bool:
        return name in self.entries

    def get(self, name: str) -> dict:
        if name not in self.entries:
            raise QuantError(f"missing tensor '{name}'")
        return self.entries[name]

    def data(self, name: str) -> np.ndarray:
        ent = self.get(name)
        mm = self.mmap()
        dt = {"F8_E4M3": np.uint8, "BF16": np.uint16, "F16": np.uint16, "F32": np.float32,
              "I32": np.int32, "I16": np.int16, "U8": np.uint8, "I8": np.int8}[ent["dtype"]]
        arr = np.frombuffer(mm, dtype=dt, count=math.prod(ent["shape"]), offset=ent["off"])
        return arr.reshape(ent["shape"])

    def raw(self, name: str) -> bytes:
        ent = self.get(name)
        with open(self.path, "rb") as f:
            f.seek(ent["off"])
            return f.read(ent["nbytes"])

    def infos(self) -> List[Tuple[str, str, List[int]]]:
        return [(k, v["dtype"], v["shape"]) for k, v in self.entries.items()]


def write_safetensors(path: str, header_entries: List[Tuple[str, str, List[int], int]]) -> int:
    """Pre-size the file and return (8+header) data base offset. Entries: (name, dtype, shape, nbytes)."""
    hdr: Dict[str, object] = {"__metadata__": {"format": "pt"}}
    off = 0
    for name, dtype, shape, nbytes in sorted(header_entries, key=lambda x: x[0]):
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    js = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 8)
    with open(path, "wb") as f:
        f.truncate(8 + len(js) + off)
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
    return 8 + len(js)


def write_tensor_at(path: str, offset: int, data: bytes) -> None:
    with open(path, "r+b") as f:
        f.seek(offset)
        f.write(data)


# ====================================================================================
# Schema contract (fail-closed mirror of glm5_validate_mtp_sidecar)
# ====================================================================================


def parse_config_dims(cfg_path: str) -> dict:
    try:
        with open(cfg_path, "rb") as f:
            cfg = json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as e:
        raise QuantError(f"{cfg_path}: cannot parse config.json ({e})")
    t = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = cfg.get("model_type", "")
    if model_type not in ("glm5_next", "glm5", "glm5_next_text") and \
            t.get("model_type") not in ("glm5_next_text", "glm5_next"):
        raise QuantError("config.json is not a glm5_next model (model_type mismatch)")
    need = ("num_hidden_layers", "hidden_size", "moe_intermediate_size", "n_routed_experts",
            "n_shared_experts", "q_lora_rank", "kv_lora_rank", "num_attention_heads",
            "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    dims = {}
    for key in need:
        v = t.get(key)
        if not isinstance(v, int) or v < 0:
            raise QuantError(f"config.json: missing/invalid {key}")
        dims[key] = v
    for key in ("num_hidden_layers", "hidden_size", "moe_intermediate_size", "n_routed_experts",
                "q_lora_rank", "kv_lora_rank", "num_attention_heads", "qk_nope_head_dim",
                "v_head_dim"):
        if dims[key] <= 0:
            raise QuantError(f"config.json: {key} must be positive")
    qk = t.get("qk_head_dim")
    dims["qk_head_dim"] = qk if isinstance(qk, int) and qk > 0 else \
        dims["qk_nope_head_dim"] + dims["qk_rope_head_dim"]
    q = cfg.get("quantization_config")
    if not isinstance(q, dict):
        raise QuantError("config.json has no quantization_config")
    fmt = q.get("fmt", q.get("quant_method", ""))
    blocks = q.get("weight_block_size", [])
    if fmt not in ("e4m3", "fp8") or blocks != [128, 128]:
        raise QuantError("input sidecar is not FP8 e4m3 with weight_block_size [128,128]; "
                         "this tool quantizes the extracted FP8 sidecar only")
    return dims


def expect_schema(st: StReader, prefix: str, dims: dict, mode: str) -> None:
    """Fail-closed tensor inventory check mirroring glm5_validate_mtp_sidecar ->
    validate_mtp_layer_tensors -> validate_mlp_tensors in src/glm5_next_model.cpp.

    mode "fp8": the extracted FP8 sidecar (attention stays FP8/BF16, experts FP8+scale,
    gate BF16, shared experts must NOT be EXL3 already).
    mode "exl3": the quantized sidecar (attention still FP8/BF16 exactly as the validator
    hard-codes, experts shared+routed EXL3 mul1, gate F16).
    """
    h = dims["hidden_size"]
    ah = dims["num_attention_heads"]
    qk = dims["qk_head_dim"]
    vv = dims["v_head_dim"]
    ql = dims["q_lora_rank"]
    kl = dims["kv_lora_rank"]
    if mode not in ("fp8", "exl3"):
        raise QuantError(f"internal: bad schema mode {mode!r}")

    def expect(name: str, dtype: str, shape: List[int]) -> None:
        ent = st.get(name)
        if ent["dtype"] != dtype or ent["shape"] != shape:
            raise QuantError(f"tensor '{name}' must be {dtype}{shape}, "
                             f"got {ent['dtype']}{ent['shape']}")

    def expect_exl3_linear(base: str, n_rows: int, k_cols: int) -> None:
        expect(base + ".suh", "F16", [k_cols])
        expect(base + ".svh", "F16", [n_rows])
        expect(base + ".mul1", "I32", [])
        trellis = st.get(base + ".trellis")
        if trellis["dtype"] != "I16" or len(trellis["shape"]) != 3 \
                or trellis["shape"][0] != k_cols // 16 or trellis["shape"][1] != n_rows // 16 \
                or trellis["shape"][2] <= 0 or trellis["shape"][2] % 8:
            raise QuantError(f"tensor '{base}.trellis' must be I16 [K/16,N/16,8*bits2], "
                             f"got {trellis['dtype']}{trellis['shape']}")
        bits2 = trellis["shape"][2] // 8
        if bits2 not in SUPPORTED_BITS2:
            raise QuantError(f"tensor '{base}.trellis' has unsupported bits2={bits2}")

    def expect_fp8_linear(base: str, n_rows: int, k_cols: int) -> None:
        expect(base + ".weight", "F8_E4M3", [n_rows, k_cols])
        expect(base + ".weight_scale_inv", "F32", [(n_rows + 127) // 128, (k_cols + 127) // 128])

    for nm, shape in (("eh_proj.weight", [h, 2 * h]), ("enorm.weight", [h]), ("hnorm.weight", [h]),
                      ("shared_head.norm.weight", [h]), ("input_layernorm.weight", [h]),
                      ("post_attention_layernorm.weight", [h])):
        expect(prefix + nm, "BF16", shape)
    # attention is FP8/BF16 in BOTH modes (hard-coded by validate_mtp_layer_tensors)
    for base, (n_rows, k_cols) in (("self_attn.q_a_proj", (ql, h)),
                                   ("self_attn.q_b_proj", (ah * qk, ql)),
                                   ("self_attn.kv_a_proj_with_mqa", (kl, h)),
                                   ("self_attn.o_proj", (h, ah * vv))):
        expect_fp8_linear(prefix + base, n_rows, k_cols)
    expect(prefix + "self_attn.q_a_layernorm.weight", "BF16", [ql])
    expect(prefix + "self_attn.kv_a_layernorm.weight", "BF16", [kl])
    expect(prefix + "self_attn.kv_b_proj.weight", "BF16", [ah * (dims["qk_nope_head_dim"] + vv), kl])
    ih, idim = 32, 128
    expect(prefix + "self_attn.indexer.wq_b.weight", "BF16", [ih * idim, ql])
    expect(prefix + "self_attn.indexer.wk.weight", "BF16", [idim, h])
    expect(prefix + "self_attn.indexer.k_norm.weight", "BF16", [idim])
    expect(prefix + "self_attn.indexer.k_norm.bias", "BF16", [idim])
    expect(prefix + "self_attn.indexer.weights_proj.weight", "BF16", [ih, h])
    expect(prefix + "self_attn.indexer.index_kpool_compress_ape", "BF16", [4, idim])
    expect(prefix + "self_attn.indexer.index_kpool_compress_gate", "BF16", [idim, h])
    e = dims["n_routed_experts"]
    expect(prefix + "mlp.gate.weight", "F16" if mode == "exl3" else "BF16", [e, h])
    expect(prefix + "mlp.gate.e_score_correction_bias", "F32", [e])
    mi = dims["moe_intermediate_size"]
    shapes = (("gate_proj", (mi, h)), ("up_proj", (mi, h)), ("down_proj", (h, mi)))
    for nm, (n_rows, k_cols) in shapes:
        base = f"{prefix}mlp.shared_experts.{nm}"
        if mode == "exl3":
            expect_exl3_linear(base, n_rows, k_cols)
        else:
            expect_fp8_linear(base, n_rows, k_cols)
            if st.has(base + ".trellis") or st.has(base + ".mul1"):
                raise QuantError(f"'{base}' is already EXL3; this tool quantizes the FP8 sidecar")
    for eid in range(e):
        for nm, (n_rows, k_cols) in shapes:
            base = f"{prefix}mlp.experts.{eid}.{nm}"
            if mode == "exl3":
                expect_exl3_linear(base, n_rows, k_cols)
            else:
                expect_fp8_linear(base, n_rows, k_cols)
                if st.has(base + ".trellis") or st.has(base + ".mul1"):
                    raise QuantError(f"'{base}' is already EXL3; this tool quantizes the FP8 sidecar")


def exl3_schema_entries(prefix: str, dims: dict, bits_by_base: Dict[str, int],
                        require_experts: bool) -> List[Tuple[str, str, List[int], int]]:
    """Output inventory for the EXL3 parts, mirroring expect_exl3_linear's geometry checks."""
    mi = dims["moe_intermediate_size"]
    out: List[Tuple[str, str, List[int], int]] = []
    bases: List[Tuple[str, int, int]] = []
    for nm, (n_rows, k_cols) in (("gate_proj", (mi, dims["hidden_size"])),
                                 ("up_proj", (mi, dims["hidden_size"])),
                                 ("down_proj", (dims["hidden_size"], mi))):
        bases.append((f"{prefix}mlp.shared_experts.{nm}", n_rows, k_cols))
    if require_experts:
        for eid in range(dims["n_routed_experts"]):
            for nm, (n_rows, k_cols) in (("gate_proj", (mi, dims["hidden_size"])),
                                         ("up_proj", (mi, dims["hidden_size"])),
                                         ("down_proj", (dims["hidden_size"], mi))):
                bases.append((f"{prefix}mlp.experts.{eid}.{nm}", n_rows, k_cols))
    for base, n_rows, k_cols in bases:
        b2 = bits_by_base[base]
        if b2 not in SUPPORTED_BITS2:
            raise QuantError(f"unsupported bits2={b2} at {base}")
        out.append((base + ".trellis", "I16", [k_cols // 16, n_rows // 16, 8 * b2],
                    (k_cols // 16) * (n_rows // 16) * 8 * b2 * 2))
        out.append((base + ".suh", "F16", [k_cols], k_cols * 2))
        out.append((base + ".svh", "F16", [n_rows], n_rows * 2))
        out.append((base + ".mul1", "I32", [], 4))
    return out


# ====================================================================================
# Multiprocessing task
# ====================================================================================

_TASK_ENV: dict = {}


def _worker_init(in_path: str, params: dict) -> None:
    _TASK_ENV["reader"] = StReader(in_path)
    _TASK_ENV["params"] = params


def _worker_task(task: dict) -> dict:
    reader: StReader = _TASK_ENV["reader"]
    p = _TASK_ENV["params"]
    base, n_rows, k_cols, bits2 = task["base"], task["n"], task["k"], task["bits2"]
    w_u8 = reader.data(base + ".weight")
    scale = reader.data(base + ".weight_scale_inv")
    w_nk = dequant_fp8(np.asarray(w_u8), np.asarray(scale, dtype=np.float32))
    if not np.isfinite(w_nk).all():
        raise RunError(f"{base}: FP8 weight bytes decode to NaN/Inf "
                       "(codes 0x7F/0xFF are not supported in expert weights)")
    res = encode_one(base, w_nk, bits2, p["seed"], p["beam"], p["rounds"], p["encode"],
                     p["seam_beam"], p["exact_seam"], p["tile_chunk"])
    res["base"] = base
    res["bits2"] = bits2
    res["trellis_bytes"] = np.ascontiguousarray(res["trellis"].astype(np.uint16)).tobytes()
    res["suh_bytes"] = np.ascontiguousarray(res["suh"].astype(np.float16)).tobytes()
    res["svh_bytes"] = np.ascontiguousarray(res["svh"].astype(np.float16)).tobytes()
    res["mul1_bytes"] = struct.pack("<i", 1)
    del res["trellis"], res["suh"], res["svh"]
    return res


# ====================================================================================
# CLI
# ====================================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="quantize_glm5_mtp_exl3.py",
        description="Quantize a GLM-5.3 layer-45 MTP sidecar from FP8 e4m3 to native EXL3 mul1 "
                    "(trellis/suh/svh/mul1) for xe-serve --mtp-weights with zero extra conversion.")
    ap.add_argument("input", help="extracted FP8 sidecar directory (model.safetensors + config.json)")
    ap.add_argument("--out", required=True, help="output EXL3 sidecar directory")
    ap.add_argument("--bpw", type=float, default=3.0,
                    help="expert bitrate: 2.0, 2.5, 3.0 (default), 3.5, 4.0, 5.0 or 6.0")
    ap.add_argument("--bpw-down", type=float, default=None,
                    help="separate bitrate for down_proj (default: same as --bpw)")
    ap.add_argument("--seed", type=int, default=0, help="Hadamard sign seed (default 0)")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel expert workers (default: CPU count, capped at 16)")
    ap.add_argument("--encode", choices=("beam", "viterbi"), default="beam",
                    help="trellis encoder: beam (default, fast) or viterbi (exact full-state DP; "
                         "small matrices only)")
    ap.add_argument("--beam", type=int, default=32, help="beam width (default 32; 64 recommended "
                                                          "for max quality)")
    ap.add_argument("--seam-beam", type=int, default=256,
                    help="seam-repair beam width (default 256; 65536 = exact, small matrices)")
    ap.add_argument("--rounds", type=int, default=2,
                    help="coordinate-descent rounds over interior+seam (default 2)")
    ap.add_argument("--tile-chunk", type=int, default=256, help="tiles per DP chunk (default 256)")
    ap.add_argument("--verify", action="store_true",
                    help="after writing, re-read the output, decode sampled experts with the "
                         "engine-exact reader and assert the SNR floor")
    ap.add_argument("--verify-experts", type=int, default=8,
                    help="how many routed experts to decode in --verify (default 8, all shared)")
    ap.add_argument("--min-snr", type=float, default=12.0,
                    help="--verify SNR floor in dB (default 12; ~15-16 dB is typical at 3.0 bpw)")
    args = ap.parse_args(argv)
    if args.bpw not in BPW_TO_BITS2:
        ap.error(f"--bpw must be one of {sorted(BPW_TO_BITS2)}")
    if args.bpw_down is not None and args.bpw_down not in BPW_TO_BITS2:
        ap.error(f"--bpw-down must be one of {sorted(BPW_TO_BITS2)}")
    if args.beam < 1 or args.rounds < 0 or args.seam_beam < 1 or args.tile_chunk < 1:
        ap.error("--beam/--seam-beam/--tile-chunk must be >= 1 and --rounds >= 0")
    if args.verify and args.verify_experts < 0:
        ap.error("--verify-experts must be >= 0")
    return args


def build_tasks(prefix: str, dims: dict, bits_up: int, bits_down: int) -> List[dict]:
    mi = dims["moe_intermediate_size"]
    h = dims["hidden_size"]
    e = dims["n_routed_experts"]
    tasks: List[dict] = []
    shapes = (("gate_proj", mi, h, bits_up), ("up_proj", mi, h, bits_up), ("down_proj", h, mi, bits_down))
    for nm, n_rows, k_cols, b2 in shapes:
        tasks.append({"base": f"{prefix}mlp.shared_experts.{nm}", "n": n_rows, "k": k_cols, "bits2": b2})
    for eid in range(e):
        for nm, n_rows, k_cols, b2 in shapes:
            tasks.append({"base": f"{prefix}mlp.experts.{eid}.{nm}", "n": n_rows, "k": k_cols, "bits2": b2})
    return tasks


def run(args: argparse.Namespace) -> int:
    t_start = time.monotonic()
    in_dir = args.input
    in_st = os.path.join(in_dir, "model.safetensors")
    in_cfg = os.path.join(in_dir, "config.json")
    if not os.path.isfile(in_st):
        raise QuantError(f"{in_st} not found (run tools/extract_glm5_mtp_sidecar.py first)")
    if not os.path.isfile(in_cfg):
        raise QuantError(f"{in_cfg} not found")
    dims = parse_config_dims(in_cfg)
    layer = dims["num_hidden_layers"]
    prefix = f"model.language_model.layers.{layer}."
    reader = StReader(in_st)
    expect_schema(reader, prefix, dims, "fp8")

    bits_up = BPW_TO_BITS2[args.bpw]
    bits_down = BPW_TO_BITS2[args.bpw_down if args.bpw_down is not None else args.bpw]
    tasks = build_tasks(prefix, dims, bits_up, bits_down)
    bits_by_base = {t["base"]: t["bits2"] for t in tasks}

    mi = dims["moe_intermediate_size"]
    h = dims["hidden_size"]
    e = dims["n_routed_experts"]
    fp8_bytes = 3 * (2 * mi * h + h * mi) * (e + 1)  # weights only; scales add ~1.7 MB
    out_bytes = sum(x[3] for x in exl3_schema_entries(prefix, dims, bits_by_base, True))
    out_bytes += h * 2  # F16 gate weight
    print(f"[quantize] layer {layer}: {len(tasks)} matrices ({e} routed + 1 shared expert), "
          f"experts {args.bpw:g} bpw (bits2={bits_up})"
          + (f", down_proj {args.bpw_down:g} bpw (bits2={bits_down})" if args.bpw_down else "")
          + f"; FP8 {fp8_bytes / 1073741824:.3f} GiB -> EXL3 {out_bytes / 1073741824:.3f} GiB "
          f"({out_bytes / fp8_bytes * 100:.1f}%)", flush=True)
    print(f"[quantize] encoder: {args.encode} beam={args.beam} seam_beam={args.seam_beam} "
          f"rounds={args.rounds} seed={args.seed} tile_chunk={args.tile_chunk}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    out_st = os.path.join(args.out, "model.safetensors")
    out_tmp = out_st + ".tmp"

    # Output inventory: copied tensors + F16 gate + EXL3 parts.
    gate_name = prefix + "mlp.gate.weight"
    gate_vals = _bf16_to_f16(np.asarray(reader.data(gate_name)))
    entries: List[Tuple[str, str, List[int], int]] = []
    copied: List[Tuple[str, str, List[int]]] = []
    for name, dtype, shape in reader.infos():
        if name.startswith(prefix + "mlp.experts.") or name.startswith(prefix + "mlp.shared_experts."):
            continue  # replaced by EXL3 tensors
        if name == gate_name:
            entries.append((name, "F16", shape, math.prod(shape) * 2))
            continue
        ent = reader.get(name)
        entries.append((name, dtype, shape, ent["nbytes"]))
        copied.append((name, dtype, shape))
    entries.extend(exl3_schema_entries(prefix, dims, bits_by_base, True))

    offs: Dict[str, int] = {}
    hdr_entries = [(n, d, s, nb) for (n, d, s, nb) in entries]
    data_base = write_safetensors(out_tmp, hdr_entries)
    for name, dtype, shape, nbytes in sorted(hdr_entries, key=lambda x: x[0]):
        offs[name] = data_base
        data_base += nbytes

    for name, _dtype, _shape in copied:
        ent = reader.get(name)
        with open(in_st, "rb") as fi, open(out_tmp, "r+b") as fo:
            fi.seek(ent["off"])
            remaining = ent["nbytes"]
            fo.seek(offs[name])
            while remaining > 0:
                chunk = fi.read(min(1 << 22, remaining))
                if not chunk:
                    raise RunError(f"short read copying '{name}'")
                fo.write(chunk)
                remaining -= len(chunk)
    write_tensor_at(out_tmp, offs[gate_name], gate_vals.tobytes())

    workers = args.workers if args.workers > 0 else min(16, os.cpu_count() or 1)
    params = {"seed": args.seed, "beam": args.beam, "rounds": args.rounds, "encode": args.encode,
              "seam_beam": args.seam_beam, "exact_seam": args.encode == "viterbi",
              "tile_chunk": args.tile_chunk}
    records: List[dict] = []
    max_err = 0.0
    done = 0
    t0 = time.monotonic()
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    if workers > 1:
        with ctx.Pool(workers, initializer=_worker_init, initargs=(in_st, params)) as pool:
            results = pool.imap_unordered(_worker_task, tasks, chunksize=1)
            for res in results:
                _absorb(res, out_tmp, offs, records)
                max_err = max(max_err, res["max_abs_err"])
                done += 1
                _progress(done, len(tasks), t0)
    else:
        _worker_init(in_st, params)
        for task in tasks:
            res = _worker_task(task)
            _absorb(res, out_tmp, offs, records)
            max_err = max(max_err, res["max_abs_err"])
            done += 1
            _progress(done, len(tasks), t0)

    os.replace(out_tmp, out_st)
    _write_aux(out_dir=args.out, in_cfg=in_cfg, bits_by_base=bits_by_base, args=args)
    total_s = time.monotonic() - t_start
    records.sort(key=lambda r: r["base"])
    for rec in records:
        print(f"[snr] {rec['base']}  bits2={rec['bits2']}  snr={rec['snr_db']:.2f} dB  "
              f"max|err|={rec['max_abs_err']:.4g}", file=sys.stderr, flush=True)
    with open(os.path.join(args.out, "quantization_report.json"), "w", encoding="utf-8") as f:
        json.dump({"generator": "xe-serve tools/quantize_glm5_mtp_exl3.py",
                   "layer": layer, "bpw": args.bpw,
                   "bpw_down": args.bpw_down if args.bpw_down is not None else args.bpw,
                   "seed": args.seed, "encode": args.encode, "beam": args.beam,
                   "rounds": args.rounds, "seam_beam": args.seam_beam,
                   "input_expert_gib": fp8_bytes / 1073741824,
                   "output_expert_gib": out_bytes / 1073741824,
                   "matrices": records}, f, indent=1)
        f.write("\n")
    snr_arr = np.array([r["snr_db"] for r in records if math.isfinite(r["snr_db"])],
                       dtype=np.float64)
    worst = min(records, key=lambda r: r["snr_db"]) if records else None
    print(f"[quantize] wrote {out_st} ({os.path.getsize(out_st) / 1073741824:.3f} GiB) + "
          f"quantization_config.json + quantization_report.json + config.json in {total_s:.1f}s",
          flush=True)
    if len(snr_arr):
        print(f"[quantize] SNR dB: min {snr_arr.min():.2f} (worst {worst['base']}), "
              f"median {float(np.median(snr_arr)):.2f}, mean {snr_arr.mean():.2f}; "
              f"max |err| {max_err:.4g}", flush=True)
    print(f"next: xe-serve --model <main_model_dir> --mtp-weights {args.out} --mtp-k 3 ...", flush=True)

    if args.verify:
        ok = _verify(args, dims, bits_by_base)
        if not ok:
            raise RunError("--verify failed the SNR floor")
    return 0


def _absorb(res: dict, out_tmp: str, offs: Dict[str, int], records: List[dict]) -> None:
    base = res["base"]
    write_tensor_at(out_tmp, offs[base + ".trellis"], res["trellis_bytes"])
    write_tensor_at(out_tmp, offs[base + ".suh"], res["suh_bytes"])
    write_tensor_at(out_tmp, offs[base + ".svh"], res["svh_bytes"])
    write_tensor_at(out_tmp, offs[base + ".mul1"], res["mul1_bytes"])
    records.append({"base": base, "bits2": res["bits2"], "snr_db": res["snr_db"],
                    "max_abs_err": res["max_abs_err"]})


def _progress(done: int, total: int, t0: float) -> None:
    if done % 8 == 0 or done == total:
        dt = max(1e-9, time.monotonic() - t0)
        print(f"[quantize] {done}/{total} matrices ({done / dt:.2f} matrices/s)", file=sys.stderr,
              flush=True)


def _bf16_to_f16(u16: np.ndarray) -> np.ndarray:
    """BF16 bit-cast -> F16 (RTNE via f32), numpy-native."""
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float16)


def _write_aux(out_dir: str, in_cfg: str, bits_by_base: Dict[str, int], args: argparse.Namespace) -> None:
    with open(in_cfg, "rb") as f:
        cfg_bytes = f.read()
    with open(os.path.join(out_dir, "config.json"), "wb") as f:
        f.write(cfg_bytes)
    storage = {}
    for base, b2 in sorted(bits_by_base.items()):
        storage[base] = {
            "quant_format": "exl3",
            "bits_per_weight": b2 / 2.0,
            "stored_tensors": {
                f"{base}.trellis": {"dtype": "I16"},
                f"{base}.suh": {"dtype": "F16"},
                f"{base}.svh": {"dtype": "F16"},
                f"{base}.mul1": {"dtype": "I32"},
            },
        }
    qcfg = {
        "quant_method": "exl3",
        "version": "1.7.1",
        "codebook": "mul1",
        "bits": args.bpw,
        "head_bits": 6,
        "generator": "xe-serve tools/quantize_glm5_mtp_exl3.py",
        "tensor_storage": storage,
    }
    with open(os.path.join(out_dir, "quantization_config.json"), "w", encoding="utf-8") as f:
        json.dump(qcfg, f, indent=1)
        f.write("\n")


def _verify(args: argparse.Namespace, dims: dict, bits_by_base: Dict[str, int]) -> bool:
    """Re-read the OUTPUT, check the full schema contract and decode sampled experts."""
    prefix = f"model.language_model.layers.{dims['num_hidden_layers']}."
    out_reader = StReader(os.path.join(args.out, "model.safetensors"))
    in_reader = StReader(os.path.join(args.input, "model.safetensors"))
    # 1. output schema: EXL3 parts + untouched parts + F16 gate
    expect_schema(out_reader, prefix, dims, "exl3")
    mi = dims["moe_intermediate_size"]
    h = dims["hidden_size"]
    shapes = {"gate_proj": (mi, h), "up_proj": (mi, h), "down_proj": (h, mi)}
    for base, b2 in bits_by_base.items():
        n_rows, k_cols = shapes[base.split(".")[-1]]
        ent = out_reader.get(base + ".trellis")
        if ent["dtype"] != "I16" or ent["shape"] != [k_cols // 16, n_rows // 16, 8 * b2]:
            raise QuantError(f"output '{base}.trellis' must be I16 [{k_cols // 16},{n_rows // 16},"
                             f"{8 * b2}] (bits2={b2}), got {ent['dtype']}{ent['shape']}")
        for leaf, dt, ln in ((".suh", "F16", [k_cols]), (".svh", "F16", [n_rows]), (".mul1", "I32", [])):
            e2 = out_reader.get(base + leaf)
            if e2["dtype"] != dt or e2["shape"] != ln:
                raise QuantError(f"output '{base}{leaf}' must be {dt}{ln}, got {e2['dtype']}{e2['shape']}")
    gate = out_reader.get(prefix + "mlp.gate.weight")
    if gate["dtype"] != "F16":
        raise QuantError("output mlp.gate.weight must be F16")
    # 2. untouched tensors byte-identical
    for name, dtype, shape in in_reader.infos():
        if name.startswith(prefix + "mlp.experts.") or name.startswith(prefix + "mlp.shared_experts."):
            continue
        if name == prefix + "mlp.gate.weight":
            continue
        if not out_reader.has(name):
            raise QuantError(f"output is missing copied tensor '{name}'")
        if in_reader.raw(name) != out_reader.raw(name):
            raise QuantError(f"copied tensor '{name}' differs from input")
    # 3. decode sampled experts
    e = dims["n_routed_experts"]
    sample = sorted({0} | {(i * max(1, e // max(1, args.verify_experts))) % e
                           for i in range(max(1, args.verify_experts))})
    worst = (float("inf"), "")
    for eid in sample:
        for nm in ("gate_proj", "up_proj", "down_proj"):
            worst = min(worst, _verify_one(in_reader, out_reader, f"{prefix}mlp.experts.{eid}.{nm}",
                                           bits_by_base), key=lambda x: x[0])
    for nm in ("gate_proj", "up_proj", "down_proj"):
        worst = min(worst, _verify_one(in_reader, out_reader, f"{prefix}mlp.shared_experts.{nm}",
                                       bits_by_base), key=lambda x: x[0])
    print(f"[verify] sampled {len(sample)} routed experts + shared: worst SNR {worst[0]:.2f} dB "
          f"({worst[1]}), floor {args.min_snr:.1f} dB", flush=True)
    return worst[0] >= args.min_snr


def _verify_one(in_reader: StReader, out_reader: StReader, base: str,
                bits_by_base: Dict[str, int]) -> Tuple[float, str]:
    b2 = bits_by_base[base]
    w_u8 = np.asarray(in_reader.data(base + ".weight"))
    scale = np.asarray(in_reader.data(base + ".weight_scale_inv"), dtype=np.float32)
    ref = dequant_fp8(w_u8, scale)  # [N, K]
    trellis = np.asarray(out_reader.data(base + ".trellis"), dtype=np.uint16)
    suh = np.asarray(out_reader.data(base + ".suh"), dtype=np.uint16)  # f16 bits
    svh = np.asarray(out_reader.data(base + ".svh"), dtype=np.uint16)
    what = decode_matrix(trellis, suh.view(np.float16).astype(np.float32),
                         svh.view(np.float16).astype(np.float32), b2)  # [K, N]
    what_nk = np.ascontiguousarray(what.T)
    err = what_nk - ref
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    noise = float(np.sum(err.astype(np.float64) ** 2))
    if sig > 0:
        snr = 10.0 * math.log10(sig / max(noise, 1e-30))
    else:
        snr = float("inf") if noise == 0 else float("-inf")
    if not np.isfinite(what_nk).all():
        raise RunError(f"--verify: decoded '{base}' contains non-finite values")
    return snr, base


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except QuantError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except RunError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
