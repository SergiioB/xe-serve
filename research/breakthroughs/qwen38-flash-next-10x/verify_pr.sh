#!/usr/bin/env bash
# Public PR verifier for Qwen3.8-Flash-Next 180B EXL3 Day-0 loading.
# Runs host-safe static gates, CPU suites, the dual-SKU zero-spill kernel gate when ocloc is
# installed, and an opt-in AB/BA real-sampling benchmark when XE_Q38_MODEL is provided.
set -euo pipefail
cd "$(dirname "$0")/../../.."

echo '[1/5] static gates'
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/test_engine_parity_matrix.py
python3 tests/test_kernel_spill_gate.py

echo '[2/5] CPU suites'
python3 tests/cpu_suites.py --group cpp,py

echo '[3/5] dual-SKU zero-spill gate'
if command -v ocloc >/dev/null 2>&1; then
  ONLY_STEMS="${ONLY_STEMS:-qwen4_exl3,qwen4_exl3_moe,qwen4_exl3_dense}" ./kernels/build_all.sh
else
  echo 'ocloc not installed; skipping AOT rebuild (test_kernel_spill_gate.py already validated the gate)'
fi

echo '[4/5] real-sampling AB/BA benchmark'
if [[ -n "${XE_Q38_MODEL:-}" ]]; then
  python3 tools/xe_release_bench.py --model "$XE_Q38_MODEL" ${XE_Q38_BENCH_ARGS:-}
else
  echo 'XE_Q38_MODEL unset; skipping GPU benchmark'
fi

echo '[5/5] PASS'
