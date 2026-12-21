#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only tests for tools/xe_census.py declared-format validation.

Builds tiny synthetic safetensors headers (no model weights, no GPU, no network) and checks:
  1. quantization_config.json takes precedence over config.json quantization_config.
  2. Declared XeBit bits are validated against q_pack/u_pack shape ratios.
  3. Legacy undeclared checkpoints fall back to the ratio only with an explicit warning.
  4. Hadamard sign_sha256_by_k entries are regenerated and validated against actual tensor K.
  5. The dropped High rung never reappears in the tier ladder.

  python3 tests/test_xe_census.py
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import xe_census  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + detail) if detail and not ok else ''}")
    failures += 0 if ok else 1


def write_safetensors(path, tensors):
    dtype_size = {"I32": 4, "U16": 2, "I16": 2, "F32": 4, "F16": 2, "I8": 1, "BF16": 2}
    header = {}
    off = 0
    for name, (dtype, shape) in tensors.items():
        ne = 1
        for d in shape:
            ne *= d
        nb = ne * dtype_size[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + bytes(off))


def packed_dir(tmp, name, bits=4, k=64, n=2, base="model.layers.0.self_attn.q_proj"):
    d = tmp / name
    d.mkdir()
    ratio = bits * 2
    u_k = k // 64
    q_k = u_k * ratio
    write_safetensors(d / "model.safetensors", {
        base + ".q_pack": ("I32", (q_k, n)),
        base + ".u_pack": ("U16", (u_k, n)),
        base + ".d_row": ("F32", (n,)),
    })
    (d / "config.json").write_text(json.dumps({
        "max_position_embeddings": 32768,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_hidden_layers": 1,
    }))
    return d, base


def expect_raises(name, fn, needle):
    try:
        fn()
    except RuntimeError as e:
        check(name, needle in str(e), str(e))
        return
    check(name, False, "expected RuntimeError")


def main():
    check("Hadamard SHA-256 matches the fixed K=512 oracle",
          xe_census.hadamard_sign_sha256(512, 101)
          == "9656c7da1b7e56512dd48f540de6737f19ed24e8013638709865094ac54ee0df")
    check("shape ratio maps 8/6/4 to 4/3/2 bits",
          [xe_census.shape_ratio_xebit_bits(r, 1, "x") for r in (8, 6, 4)] == [4, 3, 2])
    check("dropped High rung is absent and the 5.2-5.9 band is unclassified",
          xe_census.rung_for_bpw(5.19) == "Standard"
          and xe_census.rung_for_bpw(5.5) == "Unclassified"
          and xe_census.rung_for_bpw(6.9) == "Ultra")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        d, base = packed_dir(tmp, "declared", bits=4, k=64)
        good_qcfg = {
            "quant_method": "hf_int4_g16",
            "bits": 4,
            "group_size": 16,
            "had_block": 128,
            "had_seed": 101,
            "sign_sha256_by_k": {"64": xe_census.hadamard_sign_sha256(64, 101)},
        }
        (d / "quantization_config.json").write_text(json.dumps(good_qcfg))
        info = xe_census.parse_safetensors_dir(d)
        check("standalone quantization_config declares 4-bit format cleanly",
              info["warnings"] == []
              and info["quantization"]["source"] == "quantization_config.json"
              and info["quantization"]["declared_groups"] == 1
              and info["quantization"]["shape_fallback_groups"] == 0
              and info["quantization"]["sign_hashes"]["entries_validated"] == 1)
        check("packed tensor params use actual K", info["categories"]["dense_attn_gdn"]["params"] == 128)

        cfg = json.loads((d / "config.json").read_text())
        cfg["quantization_config"] = dict(good_qcfg, bits=3)
        (d / "config.json").write_text(json.dumps(cfg))
        info2 = xe_census.parse_safetensors_dir(d)
        check("standalone quantization_config shadows conflicting embedded config",
              info2["warnings"] == [] and info2["quantization"]["source"] == "quantization_config.json")

        (d / "quantization_config.json").unlink()
        expect_raises("embedded declared bits=3 conflicts with 4-bit shapes",
                      lambda: xe_census.parse_safetensors_dir(d), "declared XeBit bits=3")

        cfg["quantization_config"] = dict(good_qcfg)
        cfg["quantization_config"].pop("sign_sha256_by_k")
        (d / "config.json").write_text(json.dumps(cfg))
        info3 = xe_census.parse_safetensors_dir(d)
        check("embedded config.json quantization_config is used when standalone is absent",
              info3["warnings"] == [] and info3["quantization"]["source"] == "config.json")

        bad = dict(good_qcfg)
        bad["sign_sha256_by_k"] = {"64": "0" * 64}
        cfg["quantization_config"] = bad
        (d / "config.json").write_text(json.dumps(cfg))
        expect_raises("tampered sign hash fails closed",
                      lambda: xe_census.parse_safetensors_dir(d), "SHA-256 mismatch")

        missing = dict(good_qcfg)
        missing["sign_sha256_by_k"] = {"128": xe_census.hadamard_sign_sha256(128, 101)}
        cfg["quantization_config"] = missing
        (d / "config.json").write_text(json.dumps(cfg))
        expect_raises("missing sign-hash coverage for observed K fails closed",
                      lambda: xe_census.parse_safetensors_dir(d), "observed packed tensor K")

        bad_group = dict(good_qcfg)
        bad_group["group_size"] = 32
        cfg["quantization_config"] = bad_group
        (d / "config.json").write_text(json.dumps(cfg))
        expect_raises("declared group_size other than 16 fails closed",
                      lambda: xe_census.parse_safetensors_dir(d), "group_size=16")

        legacy, _ = packed_dir(tmp, "legacy", bits=4, k=64)
        legacy_info = xe_census.parse_safetensors_dir(legacy)
        check("undeclared legacy checkpoint emits shape-ratio fallback warning",
              legacy_info["quantization"]["source"] == "none"
              and legacy_info["quantization"]["shape_fallback_groups"] == 1
              and any("shape-ratio fallback" in w for w in legacy_info["warnings"]))

        moe, moe_base = packed_dir(tmp, "moe3", bits=3, k=64,
                                   base="model.language_model.layers.0.mlp.experts.gate_up_proj")
        mcfg = json.loads((moe / "config.json").read_text())
        mcfg["quantization_config"] = {
            "quant_method": "hf_int4_g16",
            "group_size": 16,
            "had_block": 128,
            "moe_bits": {"gate_up": 3, "down": 4},
        }
        (moe / "config.json").write_text(json.dumps(mcfg))
        minfo = xe_census.parse_safetensors_dir(moe)
        check("moe_bits.gate_up declares XeBit3 without shape fallback",
              minfo["warnings"] == []
              and minfo["quantization"]["declared_groups"] == 1
              and minfo["quantization"]["shape_fallback_groups"] == 0)


        mtp_dir, mtp_base = packed_dir(tmp, "mtp_sidecar", bits=4, k=64,
                                       base="mtp.hyper_connection_mixer.proj")
        mtp_cfg = json.loads((mtp_dir / "config.json").read_text())
        mtp_cfg["quantization_config"] = {
            "quant_method": "xebit_mixed",
            "group_size": 16,
            "dense_bits": {"hc": 16, "qsa": 8, "gdn": 4, "shared": 4},
        }
        (mtp_dir / "config.json").write_text(json.dumps(mtp_cfg))
        mtp_info = xe_census.parse_safetensors_dir(mtp_dir)
        check("packed MTP sidecars ignore main dense_bits and accept 4-bit shape ratio",
              mtp_info["warnings"] == []
              and mtp_info["quantization"]["shape_fallback_groups"] == 0
              and mtp_info["quantization"]["declared_groups"] == 1)
        check("main decoder dense_bits remain strict",
              xe_census.declared_xebit_bits("model.layers.0.self_attn.q_proj", mtp_cfg["quantization_config"]) == 8)

        cli = subprocess.run([sys.executable, str(REPO / "tools" / "xe_census.py"), str(moe), "--json"],
                             capture_output=True, text=True)
        payload = json.loads(cli.stdout) if cli.returncode == 0 else {}
        check("CLI JSON carries quantization metadata and warnings",
              cli.returncode == 0
              and payload.get("quantization", {}).get("source") == "config.json"
              and payload.get("warnings") == []
              and payload.get("rung") != "High",
              cli.stderr)

        # Synthetic qwen4_exp EXL3 checkpoint: rank-2 ngram trellis rows are PLE table payloads
        # (not weight trellises), embedded MTP is a sidecar, and the routed/spine split feeds fit output.
        q38 = tmp / "qwen38_180b_exl3"
        q38.mkdir()
        write_safetensors(q38 / "model-00001-of-00001.safetensors", {
            "model.language_model.layers.0.mlp.experts.0.gate_proj.trellis": ("I16", (160, 4, 4)),
            "model.language_model.layers.0.self_attn.q_proj.trellis": ("I16", (160, 4, 4)),
            "mtp.fc_hidden.trellis": ("I16", (160, 2, 4)),
            "model.visual.blocks.0.attn.qkv.weight": ("BF16", (8, 8)),
        })
        write_safetensors(q38 / "ngram_embedding.safetensors", {
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis": ("I16", (2, 31)),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.trellis": ("I16", (2, 31)),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias": ("F16", (16, 160)),
        })
        # Inject metadata by rewriting the compact test header.
        npath = q38 / "ngram_embedding.safetensors"
        raw = npath.read_bytes()
        hlen = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + hlen])
        hdr["__metadata__"] = {
            "format": "exl3_ngram_trellis", "version": "1", "K": "3", "codebook": "mul1",
            "row_dim": "160", "rows": "4", "shard_rows": "2",
        }
        h2 = json.dumps(hdr).encode()
        npath.write_bytes(struct.pack("<Q", len(h2)) + h2 + raw[8 + hlen:])
        (q38 / "config.json").write_text(json.dumps({
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "max_position_embeddings": 262144,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "num_experts": 512,
            },
        }))
        (q38 / "quantization_config.json").write_text(json.dumps({
            "quant_method": "exl3", "bits": 2.52, "head_bits": 6, "mtp_bits": 4,
            "codebook": "mul1", "tensor_storage": {},
        }))
        qinfo = xe_census.parse_safetensors_dir(q38)
        check("qwen4_exp exl3_ngram_trellis row_dim=160 shards validate as PLE sidecar",
              qinfo["quantization"]["ngram_rows"] == 4
              and qinfo["categories"]["ple_table"]["params"] >= 640
              and "mtp" in qinfo["categories"] and "routed_moe" in qinfo["categories"])
        qcli = subprocess.run([sys.executable, str(REPO / "tools" / "xe_census.py"), str(q38), "--json"],
                              capture_output=True, text=True)
        qpayload = json.loads(qcli.stdout) if qcli.returncode == 0 else {}
        qfit = qpayload.get("qwen4_exp_fit") or {}
        check("qwen4_exp census reports spine/routed split and 1x/2x B70 fit modes",
              qcli.returncode == 0
              and qpayload.get("spine_gib") is not None
              and qpayload.get("routed_experts_gib") is not None
              and {m.get("mode") for m in qfit.get("modes", [])}
                  == {"1x_b70_host_mirror", "2x_b70_ep2", "2x_b70_pp2", "2x_b70_tp2"}
              and all("--kv-quant k8v4" in m.get("command", "") for m in qfit.get("modes", []))
              and "--ngram-residency nvme" in qfit["modes"][0]["command"],
              qcli.stderr)

        bad_ngram = tmp / "bad_ngram"
        bad_ngram.mkdir()
        for f in q38.iterdir():
            if f.is_file():
                (bad_ngram / f.name).write_bytes(f.read_bytes())
        raw = (bad_ngram / "ngram_embedding.safetensors").read_bytes()
        hlen = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + hlen])
        hdr["__metadata__"]["K"] = "4"
        h2 = json.dumps(hdr).encode()
        (bad_ngram / "ngram_embedding.safetensors").write_bytes(struct.pack("<Q", len(h2)) + h2 + raw[8 + hlen:])
        expect_raises("wrong exl3_ngram_trellis row words fail closed",
                      lambda: xe_census.parse_safetensors_dir(bad_ngram), "exl3_ngram_trellis")

    print("FAILED" if failures else "ALL PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
