#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Static wiring checks for the v0.21 launch P0 fixes (#575, #536, #199, #535)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
main = (ROOT / "src/main.cpp").read_text()
qwen4 = (ROOT / "src/qwen4_model.cpp").read_text()
lineage = (ROOT / "src/lineage_prefix_cache.hpp").read_text()
muse_batch = (ROOT / "src/muse_batch.hpp").read_text()
glm5 = (ROOT / "src/glm5_next_model.hpp").read_text()

failures = []


def need(cond, msg):
    if not cond:
        failures.append(msg)


# #575: CLI filter copy uses the explicit bitmask; NemoChonk HTTP serve propagates budget message.
need("copy_sampling_filters(cli_sampling, sp, cli_sampling_explicit)" in main,
     "#575: copy_sampling_filters must receive the explicit CLI mask")
need("cli_sampling_explicit |= option->explicit_bit;" in main,
     "#575: sampling filters must mark their explicit bit when parsed")
need(main.count("default_thinking_budget_message = thinking_budget_message;") >= 6,
     "#575: every HTTP serve block (including NemoChonk) must propagate default_thinking_budget_message")

# #536: abort/error guards invalidate live state only, never committed host checkpoints.
need("void invalidate_live()" in lineage, "#536: LineagePrefixCache::invalidate_live missing")
need("invalidate_live" in lineage and "void invalidate_live() {" in lineage,
     "#536: invalidate_live definition missing")
blocks = re.findall(r"struct CacheFailClosed\s*\{.*?\n    \} cache_guard[^;]*;", main, re.S)
need(len(blocks) >= 4, "#536: expected 4+ CacheFailClosed guards in main.cpp")
for i, block in enumerate(blocks):
    need("invalidate_live()" in block and "invalidate_all" not in block,
         f"#536: CacheFailClosed #{i} must call invalidate_live only")
need(re.search(r"struct Qwen3LineageCacheGuard\s*\{.*?invalidate_live\(\)", main, re.S) is not None,
     "#536: Qwen3LineageCacheGuard must call invalidate_live")
need(main.count("invalidate_live()") >= 5,
     "#536: Muse/GLM5/DeepSeek/Qwen3 fail-closed guards must call invalidate_live")
need("slot_pc[(size_t)i].invalidate_live();" in muse_batch,
     "#536: Muse batch cancel must preserve committed slot checkpoints")

# #199: default GLM5 MLA XMX threshold restored to kMaxVerify + 1.
need("inline constexpr int kGlm5MlaXmxDefaultMinM = 17;" in glm5,
     "#199: GLM5 MLA XMX default min_m must be 17")

# #535: runtime uses accurate SP-MoE budget, deferred-MoE pool subtraction, and chunk planner.
need("q4_tp_sp_moe_fits(budget)" in qwen4, "#535: q4_tp_sp_moe_eligible must use q4_tp_sp_moe_fits budget")
need("q4_deferred_exl3_moe_rank_bytes(" in qwen4, "#535: deferred EXL3 MoE bytes helper missing")
need("q4_tp_pick_prefill_chunk(" in qwen4, "#535: prefill chunk planner not wired into Qwen4Engine ctor")
need("q4_kv_pool_target_bytes(" in qwen4, "#535: KV pool target does not subtract deferred MoE weights")
need("tp_engine.ranks_[0]->max_batch_ < chunk" in main,
     "#535: Qwen4 group serving must clamp prefill chunk to the auto-reduced engine arena")

if failures:
    for f in failures:
        print("FAIL", f)
    raise SystemExit(1)
print("test_v021_p0_static: PASS")
