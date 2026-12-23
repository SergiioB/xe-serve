#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Pure-stdlib unit tests for tools/collapse_qwen4_moe_lora.py."""

import importlib.util
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "collapse_qwen4_moe_lora.py"

spec = importlib.util.spec_from_file_location("collapse_qwen4_moe_lora", TOOL)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)


def matmul(a, m, k, b, n):
    out = [0.0] * (m * n)
    for i in range(m):
        for j in range(n):
            s = 0.0
            for t in range(k):
                s += a[i * k + t] * b[t * n + j]
            out[i * n + j] = s
    return out


class TestCollapseQwen4MoeLora(unittest.TestCase):
    def _make_synth_abliteration(self, tmp: Path, nonuniform_b: bool = False, bad_shared_b: bool = False,
                                 non_collapsible_a: bool = False, include_shared: bool = True,
                                 rank: int = 2):
        rng = random.Random(190160)
        e_count, h_dim, i_dim = 4, 6, 10
        b_shared = [rng.uniform(-0.5, 0.5) for _ in range(h_dim * rank)]
        m_true = [rng.uniform(-0.4, 0.4) for _ in range(rank * h_dim)]

        w_experts = [[rng.uniform(-0.5, 0.5) for _ in range(h_dim * i_dim)] for _ in range(e_count)]
        w_shared = [rng.uniform(-0.5, 0.5) for _ in range(h_dim * i_dim)]

        a_3d = []
        b_3d = []
        for e in range(e_count):
            ae = matmul(m_true, rank, h_dim, w_experts[e], i_dim)
            if non_collapsible_a and e == 1:
                ae = [v + rng.uniform(-0.5, 0.5) for v in ae]
            a_3d.extend(ae)
            be = b_shared[:]
            if nonuniform_b and e == 2:
                be[0] += 0.25
            b_3d.extend(be)

        adapter_dir = tmp / "adapter_in"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": float(rank * 2),
            "target_modules": ["down_proj", "q_proj"],
        }), encoding="utf-8")

        pfx = "base_model.model.model.language_model.layers.0."
        tensors = {
            f"{pfx}mlp.experts.down_proj.lora_A.weight": ("F32", [e_count, rank, i_dim], a_3d),
            f"{pfx}mlp.experts.down_proj.lora_B.weight": ("F32", [e_count, h_dim, rank], b_3d),
            # Pass-through dense projection must survive untouched.
            "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight": ("F32", [rank, h_dim], [0.1] * (rank * h_dim)),
        }
        if include_shared:
            sa = matmul(m_true, rank, h_dim, w_shared, i_dim)
            sb = b_shared[:]
            if bad_shared_b:
                sb[1] += 0.2
            tensors[f"{pfx}mlp.shared_expert.down_proj.lora_A.weight"] = ("F32", [rank, i_dim], sa)
            tensors[f"{pfx}mlp.shared_expert.down_proj.lora_B.weight"] = ("F32", [h_dim, rank], sb)
        mod.write_safetensors(adapter_dir / "adapter_model.safetensors", tensors)

        base_dir = tmp / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        base_tensors = {
            "model.language_model.layers.0.mlp.experts.down_proj.weight": (
                "F32", [e_count, h_dim, i_dim], [v for w in w_experts for v in w]
            ),
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": (
                "F32", [h_dim, i_dim], w_shared
            ),
        }
        mod.write_safetensors(base_dir / "model.safetensors", base_tensors)
        return adapter_dir, base_dir, b_shared, m_true, w_experts, w_shared, a_3d, b_3d, (e_count, h_dim, i_dim, rank)

    def test_help(self):
        r = subprocess.run([sys.executable, str(TOOL), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("--check-only", r.stdout)

    def test_roundtrip_collapse_exact(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter_dir, base_dir, b_shared, m_true, w_experts, w_shared, a_3d, b_3d, dims = self._make_synth_abliteration(tmp)
            e_count, h_dim, i_dim, rank = dims
            out_dir = tmp / "adapter_out"
            rc = mod.main(["--adapter", str(adapter_dir), "--base-model", str(base_dir), "--out", str(out_dir)])
            self.assertEqual(rc, 0)

            out_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertIn("moe_out", out_cfg["target_modules"])
            self.assertNotIn("down_proj", out_cfg["target_modules"])

            dstart, hdr = mod.read_safetensors_header(out_dir / "adapter_model.safetensors")
            ka = "base_model.model.model.language_model.layers.0.mlp.moe_out.lora_A.weight"
            kb = "base_model.model.model.language_model.layers.0.mlp.moe_out.lora_B.weight"
            kp = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"
            self.assertIn(ka, hdr)
            self.assertIn(kb, hdr)
            self.assertIn(kp, hdr)

            sha, m_got = mod.read_tensor_f32(out_dir / "adapter_model.safetensors", dstart, hdr[ka])
            shb, b_got = mod.read_tensor_f32(out_dir / "adapter_model.safetensors", dstart, hdr[kb])
            self.assertEqual(sha, [rank, h_dim])
            self.assertEqual(shb, [h_dim, rank])
            self.assertLess(max(abs(x - y) for x, y in zip(b_got, b_shared)), 1e-6)
            self.assertLess(max(abs(x - y) for x, y in zip(m_got, m_true)), 1e-5)

            # Verify full MoE forward equivalence: sum_e w_e B_e A_e h_e == B_got M_got (sum_e w_e W_e h_e)
            rng = random.Random(42)
            weights = [0.4, 0.3, 0.2, 0.1]
            g_sh = 0.6
            h_routed = [[rng.uniform(-1.0, 1.0) for _ in range(i_dim)] for _ in range(e_count)]
            h_sh = [rng.uniform(-1.0, 1.0) for _ in range(i_dim)]

            y_base = [0.0] * h_dim
            dy_orig = [0.0] * h_dim
            for e in range(e_count):
                ye = matmul(w_experts[e], h_dim, i_dim, h_routed[e], 1)
                ae = a_3d[e * rank * i_dim : (e + 1) * rank * i_dim]
                be = b_3d[e * h_dim * rank : (e + 1) * h_dim * rank]
                dye = matmul(be, h_dim, rank, matmul(ae, rank, i_dim, h_routed[e], 1), 1)
                for j in range(h_dim):
                    y_base[j] += weights[e] * ye[j]
                    dy_orig[j] += weights[e] * dye[j]
            y_sh = matmul(w_shared, h_dim, i_dim, h_sh, 1)
            sa = matmul(m_true, rank, h_dim, w_shared, i_dim)
            dy_sh = matmul(b_shared, h_dim, rank, matmul(sa, rank, i_dim, h_sh, 1), 1)
            for j in range(h_dim):
                y_base[j] += g_sh * y_sh[j]
                dy_orig[j] += g_sh * dy_sh[j]

            dy_collapsed = matmul(b_got, h_dim, rank, matmul(m_got, rank, h_dim, y_base, 1), 1)
            max_err = max(abs(x - y) for x, y in zip(dy_orig, dy_collapsed))
            self.assertLess(max_err, 1e-5)

    def test_fail_closed_nonuniform_b(self):
        with tempfile.TemporaryDirectory() as td:
            adapter_dir, base_dir, *_ = self._make_synth_abliteration(Path(td), nonuniform_b=True)
            rc = mod.main(["--adapter", str(adapter_dir), "--check-only"])
            self.assertNotEqual(rc, 0)
            rc2 = mod.main(["--adapter", str(adapter_dir), "--base-model", str(base_dir), "--out", str(Path(td) / "out")])
            self.assertNotEqual(rc2, 0)

    def test_fail_closed_bad_shared_b(self):
        with tempfile.TemporaryDirectory() as td:
            adapter_dir, *_ = self._make_synth_abliteration(Path(td), bad_shared_b=True)
            rc = mod.main(["--adapter", str(adapter_dir), "--check-only"])
            self.assertNotEqual(rc, 0)

    def test_fail_closed_non_collapsible_a(self):
        with tempfile.TemporaryDirectory() as td:
            adapter_dir, base_dir, *_ = self._make_synth_abliteration(Path(td), non_collapsible_a=True)
            rc = mod.main(["--adapter", str(adapter_dir), "--base-model", str(base_dir), "--check-only"])
            self.assertNotEqual(rc, 0)

    def test_fail_closed_write_without_a_source(self):
        with tempfile.TemporaryDirectory() as td:
            adapter_dir, *_ = self._make_synth_abliteration(Path(td))
            rc = mod.main(["--adapter", str(adapter_dir), "--out", str(Path(td) / "out")])
            self.assertNotEqual(rc, 0)

    def test_explicit_a_mode_neg_bt(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter_dir, _, b_shared, *_ = self._make_synth_abliteration(tmp, include_shared=False, rank=1)
            out_dir = tmp / "out"
            rc = mod.main(["--adapter", str(adapter_dir), "--explicit-a-mode", "neg_bt", "--out", str(out_dir)])
            self.assertEqual(rc, 0)
            dstart, hdr = mod.read_safetensors_header(out_dir / "adapter_model.safetensors")
            ka = "base_model.model.model.language_model.layers.0.mlp.moe_out.lora_A.weight"
            _, m_got = mod.read_tensor_f32(out_dir / "adapter_model.safetensors", dstart, hdr[ka])
            self.assertTrue(all(math.isclose(x, -y, rel_tol=1e-6, abs_tol=1e-6) for x, y in zip(m_got, b_shared)))


if __name__ == "__main__":
    unittest.main()
