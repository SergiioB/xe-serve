#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import xe_moe_profile_xeh1 as xeh


def _write_xemrd(path: Path, layers: int, experts: int, top_k: int, records):
    chunks = [struct.pack("<8s4I", b"XEMRD001", layers, experts, top_k, 0)]
    for tok0, layer, rows, ids in records:
        chunks.append(struct.pack("<IBBH", tok0, layer, rows, 0))
        chunks.append(struct.pack(f"<{len(ids)}h", *ids))
    path.write_bytes(b"".join(chunks))


class TestXeMoeProfileXeh1(unittest.TestCase):
    def test_crc32c_known_vector(self):
        self.assertEqual(xeh.crc32c(b"123456789"), 0xE3069283)

    def test_xeh1_roundtrip_and_exact_size(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.xeh1"
            counts = [[0] * 256 for _ in range(40)]
            counts[0][3] = 42
            counts[39][255] = 7
            payload = xeh.serialize_xeh1(counts, model_hash=0x0123456789ABCDEF)
            self.assertEqual(len(payload), 36 + 4 * 40 * 256)
            xeh.write_xeh1_atomic(p, payload)
            meta, parsed = xeh.parse_xeh1(p, expected_hash=0x0123456789ABCDEF, expected_shape=(40, 256))
            self.assertEqual(meta["pairs"], 49)
            self.assertEqual(parsed[0][3], 42)
            self.assertEqual(parsed[39][255], 7)

    def test_xeh1_fail_closed_rejects(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.xeh1"
            payload = bytearray(xeh.serialize_xeh1([[1, 2, 3]], model_hash=123))
            p.write_bytes(bytes(payload))
            with self.assertRaises(ValueError):
                xeh.parse_xeh1(p, expected_hash=999)
            with self.assertRaises(ValueError):
                xeh.parse_xeh1(p, expected_shape=(2, 3))
            corrupt = bytearray(payload)
            corrupt[-5] ^= 1
            p.write_bytes(bytes(corrupt))
            with self.assertRaises(ValueError):
                xeh.parse_xeh1(p)
            p.write_bytes(bytes(payload[:12]))
            with self.assertRaises(ValueError):
                xeh.parse_xeh1(p)

    def test_xemrd_build_merge_compare_and_b580_fit(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            dump_a = d / "code.xemrd"
            dump_b = d / "en.xemrd"
            _write_xemrd(dump_a, 2, 8, 2, [(0, 0, 2, [0, 1, 0, 2]), (0, 1, 1, [3, 3])])
            _write_xemrd(dump_b, 2, 8, 2, [(0, 0, 1, [4, 5]), (0, 1, 1, [3, 6])])
            out_a = d / "code.xeh1"
            out_b = d / "en.xeh1"
            out_m = d / "merged.xeh1"
            self.assertEqual(xeh.main(["build", "--route-dump", str(dump_a), "--out", str(out_a), "--hash", "0x55"]), 0)
            self.assertEqual(xeh.main(["build", "--route-dump", str(dump_b), "--out", str(out_b), "--hash", "0x55"]), 0)
            self.assertEqual(xeh.main(["merge", "--input", f"{out_a}=2", "--input", f"{out_b}=1", "--out", str(out_m), "--hash", "0x55"]), 0)
            meta, cm = xeh.parse_xeh1(out_m, expected_hash=0x55, expected_shape=(2, 8))
            self.assertEqual(cm[0][0], 4)  # 2 * 2
            self.assertEqual(cm[0][4], 1)
            self.assertEqual(cm[1][3], 5)  # 2 * 2 + 1
            self.assertEqual(meta["pairs"], 16)
            analysis = xeh.analyze_counts(cm, top_keep=4)
            fit_map = {r["config"]: r["fits_b580_11p2"] for r in analysis["b580_128k_int8_fit"]}
            self.assertFalse(fit_map["EXL3 4.0b E=256"])
            self.assertTrue(fit_map["EXL3 3.5b E=128"])
            self.assertTrue(fit_map["EXL3 3.0b E=128"])

    def test_qwen4_exl3_identity_hash_matches_spec(self):
        with tempfile.TemporaryDirectory() as td:
            md = Path(td)
            (md / "config.json").write_text(json.dumps({
                "text_config": {
                    "hidden_size": 2048,
                    "moe_intermediate_size": 512,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                }
            }), encoding="utf-8")
            ts = {}
            for l in range(2):
                for p, bpw in (("gate", 4.0), ("up", 4.0), ("down", 5.0)):
                    ts[f"model.language_model.layers.{l}.mlp.experts.0.{p}_proj"] = {"bits_per_weight": bpw}
            (md / "quantization_config.json").write_text(json.dumps({
                "quant_method": "exl3",
                "codebook": "mul1",
                "tensor_storage": ts,
            }), encoding="utf-8")
            e, tk, sigs = xeh.compute_qwen4_exl3_layer_sigs(md, 0, 2)
            self.assertEqual((e, tk, len(sigs)), (256, 8, 2))
            self.assertIn("g=8/2048/512|u=8/2048/512|d=10/512/2048|", sigs[0])
            h1 = xeh.moe_hot_profile_identity(str(md), 0, 2, e, tk, sigs)
            h2 = xeh.moe_hot_profile_identity(str(md / "."), 0, 2, e, tk, sigs)
            h3 = xeh.moe_hot_profile_identity(str(md), 0, 1, e, tk, sigs[:1])
            self.assertEqual(h1, h2)
            self.assertNotEqual(h1, h3)

    def test_bad_route_dump_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.xemrd"
            _write_xemrd(bad, 1, 4, 2, [(0, 0, 1, [0, 99])])
            with self.assertRaises(ValueError):
                xeh.read_xemrd001(bad)


if __name__ == "__main__":
    unittest.main()
