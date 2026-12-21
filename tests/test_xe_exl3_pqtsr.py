#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import xe_exl3_pqtsr as pq


def _write_fake_safetensors(path: Path, tensors: dict) -> None:
    hdr = {}
    chunks = []
    off = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr)
        dt = {np.dtype(np.float16): "F16", np.dtype(np.uint16): "I16"}[a.dtype]
        raw = a.tobytes()
        hdr[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))


class TestXeExl3Pqtsr(unittest.TestCase):
    def test_hadamard_orthonormal_and_mul1_lut(self):
        h = pq.hadamard_128_np()
        gram = h @ h.T
        self.assertLess(float(np.max(np.abs(gram - np.eye(128, dtype=np.float32)))), 1e-5)
        lut = pq._mul1_lut_np()
        self.assertEqual(lut.shape, (65536,))
        self.assertTrue(np.all(np.isfinite(lut)))
        self.assertAlmostEqual(float(lut[0]), np.float32(np.float16(-3.453125)), places=3)

    def test_decode_trellis_shapes_integer_and_fractional(self):
        rng = np.random.default_rng(0)
        for bits2 in (5, 7, 8, 10):
            raw = rng.integers(0, 65536, size=(8, 8, 8 * bits2), dtype=np.uint16)
            t = pq.decode_trellis_mul1_to_T(raw, 128, 128, bits2)
            self.assertEqual(t.shape, (128, 128))
            self.assertTrue(np.all(np.isfinite(t)))

    def test_refine_scales_converges_and_preserves_zero_svh(self):
        rng = np.random.default_rng(7)
        k, n, m = 128, 128, 256
        h = pq.hadamard_128_np()
        t_kn = rng.standard_normal((k, n), dtype=np.float32) * 0.2
        m_kn = pq.reconstruct_exl3_weight(t_kn, np.ones(k, np.float32), np.ones(n, np.float32), h)
        su_true = rng.uniform(0.5, 1.5, size=k).astype(np.float32)
        sv_true = rng.uniform(0.5, 1.5, size=n).astype(np.float32)
        sv_true[-16:] = 0.0  # simulated zero-padded columns
        x = rng.standard_normal((m, k), dtype=np.float32)
        y_ref = ((x * su_true[None, :]) @ m_kn) * sv_true[None, :]
        su_init = su_true * rng.uniform(0.8, 1.25, size=k).astype(np.float32)
        sv_init = np.where(sv_true == 0.0, 0.0, sv_true * rng.uniform(0.8, 1.25, size=n).astype(np.float32))
        su_out, sv_out, st = pq.refine_scales_alternating_ls(m_kn, su_init, sv_init, x, y_ref, iters=12)
        self.assertEqual(su_out.dtype, np.float16)
        self.assertEqual(sv_out.dtype, np.float16)
        self.assertTrue(np.all(sv_out[-16:] == 0.0))
        self.assertEqual(st["svh_zero_preserved"], 16)
        self.assertGreater(st["mse_reduction_pct"], 80.0)

    def test_inspect_rewrite_and_verify_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "a"
            d2 = Path(td) / "b"
            d1.mkdir()
            d2.mkdir()
            trellis = np.arange(8 * 8 * 64, dtype=np.uint16).reshape(8, 8, 64)
            suh = np.ones(128, dtype=np.float16)
            svh = np.ones(128, dtype=np.float16)
            svh[-8:] = 0.0
            base = "model.language_model.layers.0.mlp.experts.0.down_proj"
            tensors = {f"{base}.trellis": trellis, f"{base}.suh": suh, f"{base}.svh": svh}
            _write_fake_safetensors(d1 / "model-00001-of-00001.safetensors", tensors)
            idx = {"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}
            qc = {
                "quant_method": "exl3",
                "codebook": "mul1",
                "bits": 4.0,
                "head_bits": 5,
                "tensor_storage": {
                    base: {
                        "quant_format": "exl3",
                        "bits_per_weight": 4,
                        "mul1_multiplier": pq.EXL3_MUL1_CONST,
                        "stored_tensors": {
                            f"{base}.trellis": {"shape": list(trellis.shape), "n_bytes": trellis.nbytes},
                            f"{base}.suh": {"shape": [128], "n_bytes": 256},
                            f"{base}.svh": {"shape": [128], "n_bytes": 256},
                        },
                    }
                },
            }
            for d in (d1, d2):
                (d / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
                (d / "quantization_config.json").write_text(json.dumps(qc), encoding="utf-8")

            info = pq.inspect_checkpoint(d1, scan_scales=True)
            self.assertEqual(info["pqtsr_extra_bytes"], 0)
            self.assertEqual(info["scale_scan"]["zero_svh"], 8)
            self.assertEqual(info["scale_scan"]["nonfinite_fp16"], 0)

            svh_new = svh.copy()
            svh_new[:120] = np.float16(1.05)
            rw = pq.rewrite_safetensors_scales(
                d1 / "model-00001-of-00001.safetensors",
                d2 / "model-00001-of-00001.safetensors",
                {f"{base}.svh": svh_new},
            )
            self.assertEqual(rw["extra_bytes"], 0)
            ver = pq.verify_exl3_pair(d1, d2, sample_trellis=4)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["extra_bytes"], 0)
            self.assertEqual(ver["scales_changed"], 1)
            self.assertEqual(ver["zero_svh_preserved"], 8)

            # Fail-closed: violating zero-padded svh must throw.
            svh_bad = svh.copy()
            svh_bad[-1] = np.float16(1.0)
            pq.rewrite_safetensors_scales(
                d1 / "model-00001-of-00001.safetensors",
                d2 / "model-00001-of-00001.safetensors",
                {f"{base}.svh": svh_bad},
            )
            with self.assertRaises(ValueError):
                pq.verify_exl3_pair(d1, d2)

            # Fail-closed: refusing to override .trellis.
            with self.assertRaises(ValueError):
                pq.rewrite_safetensors_scales(
                    d1 / "model-00001-of-00001.safetensors",
                    d2 / "model-00001-of-00001.safetensors",
                    {f"{base}.trellis": trellis},
                )


if __name__ == "__main__":
    unittest.main()
