#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Static CPU gate for the recovered 53df837c host/slab/swap opt-ins.

Covers:
  - XE_SLAB_BATCH_FUTURE_EVICT / EARLY_FIRST / PRETOUCH / HOST_FAST / TILE_PIPELINE
  - XE_MIRROR_BCS shared-MoE-mirror BCS upload + handoff swap reuse
  - handoff-shared packed INT8 / PLE+embed / dense raw host artifacts
No GPU or ocloc required.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP = (ROOT / "src/qwen4_model.cpp").read_text()
HPP = (ROOT / "src/qwen4_model.hpp").read_text()
ENG = (ROOT / "src/qwen4_slab_engine.hpp").read_text()
SLAB = (ROOT / "src/qwen4_slab_live_suffix.hpp").read_text()
MAIN = (ROOT / "src/main.cpp").read_text()
ART = (ROOT / "src/qwen4_shared_artifacts.hpp").read_text()
L0H = (ROOT / "src/l0_runtime.hpp").read_text()
L0C = (ROOT / "src/l0_runtime.cpp").read_text()
STH = (ROOT / "src/safetensors.hpp").read_text()
STC = (ROOT / "src/safetensors.cpp").read_text()
DOC = (ROOT / "docs/CLI-REFERENCE.md").read_text()
DG2 = (ROOT / "docs/DG2.md").read_text()
CHANGELOG = (ROOT / "CHANGELOG.md").read_text()

fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)
    print(("[PASS] " if cond else "[FAIL] ") + msg)


new_flags = [
    "XE_SLAB_BATCH_FUTURE_EVICT",
    "XE_SLAB_BATCH_EARLY_FIRST",
    "XE_SLAB_BATCH_PRETOUCH",
    "XE_SLAB_BATCH_HOST_FAST",
    "XE_SLAB_BATCH_TILE_PIPELINE",
    "XE_MIRROR_BCS",
]
for flag in new_flags:
    check(f'env_switch("{flag}", false)' in CPP, f"{flag} strict 0/1 env_switch parse")
    check(f"`{flag}`" in DOC, f"{flag} documented in CLI-REFERENCE.md")

# Fail-closed dependency guards: pre-load (main) and engine validation.
for flag in ("XE_SLAB_BATCH_FUTURE_EVICT", "XE_SLAB_BATCH_EARLY_FIRST",
             "XE_SLAB_BATCH_PRETOUCH", "XE_SLAB_BATCH_HOST_FAST"):
    check(f"Fail-closed: {flag} requires XE_KV_SLAB_BATCH_SUFFIX=1" in CPP,
          f"{flag} requires batch suffix in slab_validate_config")
    check(f"Fail-closed: {flag} requires XE_KV_SLAB_BATCH_SUFFIX=1" in MAIN,
          f"{flag} requires batch suffix pre-load")
for msg in (
    "Fail-closed: XE_SLAB_BATCH_TILE_PIPELINE requires XE_KV_SLAB_BATCH_SUFFIX=1",
    "Fail-closed: XE_SLAB_BATCH_TILE_PIPELINE requires XE_SLAB_BATCH_PREFETCH=1",
):
    check(msg in CPP and msg in MAIN, f"tile pipeline guard pre-load + engine: {msg}")

# Priority/Belady eviction + touch_groups + validated map.
for frag, where, what in (
    ("begin_priority_eviction", ENG, "priority bucket init"),
    ("end_priority_eviction", ENG, "priority bucket teardown"),
    ("update_group_bucket", ENG, "priority bucket update"),
    ("bucket_unlink", ENG, "priority bucket unlink"),
    ("bucket_link_if_evictable", ENG, "priority bucket link"),
    ("void touch_groups(int layer, const int* groups, int count)", ENG, "tile pretouch helper"),
    ("bool touch_hits = true", ENG, "map_selected touch_hits flag"),
    ("void map_selected_validated(int layer, const int* sel_groups, int tail_slot,", ENG,
     "validated map fast path"),
    ("if ((unsigned)g >= (unsigned)num_groups_)", ENG, "validated map unsigned bounds guard"),
    ("stats.hits += row_hits;", ENG, "validated map batched hit counter"),
    ("slab_batch_row_tail_slots_", CPP, "planner-derived prev tail slots"),
):
    check(frag in where, f"slab engine: {what}")
check("tile_groups_out" in SLAB and "std::vector<std::vector<int>>* tile_groups_out = nullptr" in SLAB,
      "fused tile planner emits unique tile_groups")
check("if (tile_groups_out) tile_groups_out->clear();" in SLAB,
      "fused tile planner clears stale tile_groups on rows==0/invalid")
check("use_future_evict = slab_batch_future_evict_ && tiles.size() > 1 && tiles.size() <= 64" in CPP and
      "slab_cache_.begin_priority_eviction(layer_id, future_never_bucket + 1, gb)" in CPP and
      "slab_cache_.update_group_bucket(layer_id, g, nb)" in CPP and
      "advance_tile_priority((int)ti - 1)" in CPP,
      "future-aware Belady buckets wired per planned tile with RAII end guard")
check("if (slab_batch_pretouch_) {" in CPP and
      "slab_cache_.touch_groups(layer_id, early_tile_groups[0].data(), (int)early_tile_groups[0].size())" in CPP and
      "slab_cache_.touch_groups(layer_id, tile_groups[ti].data(), (int)tile_groups[ti].size())" in CPP and
      "return map_tile_from(tiles[ti], h_slab_batch_sel_groups_, out_slots, !slab_batch_pretouch_);" in CPP,
      "pretouch touches unique tile groups then maps with touch_hits=false")
check("slab_cache_.map_selected_validated(layer_id, sel_g, tail_slot, ops, sel_s," in CPP and
      "const std::vector<int>& pg = (ti == 1 && early_launched) ? early_tile_groups[0]" in CPP and
      "if (use_future_evict || slab_batch_host_fast_)" in CPP,
      "HOST_FAST dispatch, planner prev-slot scan and shared-count reuse wired")

# Early-first events/staging + qsa chunk D2H signaling.
check("slab_ev_first_sel_ == nullptr || slab_ev_full_sel_ == nullptr" in CPP and
      "l0_.event_host_wait(slab_ev_first_sel_" in CPP and
      "l0_.event_host_wait(slab_ev_full_sel_" in CPP and
      "KV slab batch early-first tile plan mismatch" in CPP,
      "early-first waits first/full selector events and validates tile-0 plan match")
check("const uint32_t n_ev = (uint32_t)(2 * Q + 5);" in CPP and
      "else if (i == (uint32_t)(2 * Q + 1)) slab_ev_first_sel_ = ev;" in CPP and
      "else if (i == (uint32_t)(2 * Q + 2)) slab_ev_full_sel_ = ev;" in CPP and
      "else if (i == (uint32_t)(2 * Q + 3)) slab_ev_tile_[0] = ev;" in CPP and
      "else slab_ev_tile_[1] = ev;" in CPP,
      "slab event pool includes first/full selector + two tile events")
check("h_slab_batch_first_sel_groups_ = static_cast<int*>(l0_.alloc_host_cached(batch_sel_groups_bytes, 64));" in CPP and
      "batch_tail_bytes + batch_sel_groups_bytes + batch_sel_slots_bytes + batch_sel_groups_bytes" in CPP and
      "static_cast<void*>(h_slab_batch_first_sel_groups_)" in CPP,
      "early-first selector pinned buffer allocated, aligned and accounted")
check("int slab_batch_tile_row_cap(int M, int Hq, int sp_splits) const;" in HPP and
      "int Qwen4Engine::slab_batch_tile_row_cap(int M, int Hq, int sp_splits) const" in CPP and
      "if (sp_early > 0 && tile_cap > 0 && tile_cap <= q_tile) early_first_rows = tile_cap;" in CPP and
      "launch_idx_chunk(sparse_q_off, first_qm);" in CPP and
      "l0_.d2h_signal(h_slab_batch_first_sel_groups_, d_idx_sel_," in CPP and
      "l0_.d2h_signal(h_slab_batch_sel_groups_, d_idx_sel_," in CPP and
      "slab_run_batch_attention(layer_id, M, Hq, sp_splits, early_first_rows);" in CPP,
      "early-first overlaps first indexer chunk D2H with remaining indexer chunks")

# Tile pipeline: 2 banks + tile events + waits/fallback.
check("if (pipeline && (!slab_batch_prefetch_ || h_slab_batch_sel_slots_alt_ == nullptr ||" in CPP and
      "KV slab batch tile pipeline staging/events missing" in CPP and
      "if (pipeline) wait_tile_bank(bank);" in CPP and
      "wait_tile_bank(prev_bank);" in CPP and
      "l0_.ccs_barrier_signal(slab_ev_tile_[bank]);" in CPP and
      "if (pipeline) bank_busy[bank] = true;" in CPP and
      "KV slab batch tile completion event timeout" in CPP,
      "tile pipeline double-buffered banks, completion events, capacity fallback and busy tracking")
check("h_slab_batch_sel_slots_alt_ = static_cast<int*>(l0_.alloc_host_cached(batch_sel_slots_bytes, 64));" in CPP and
      "(slab_batch_tile_pipeline_ ? batch_sel_slots_bytes : 0)" in CPP and
      "pinned_ptrs.push_back(static_cast<void*>(h_slab_batch_sel_slots_alt_));" in CPP and
      "slab_batch_tile_pipeline_" in HPP and "slab_ev_tile_[2]" in HPP and
      "h_slab_batch_sel_slots_alt_" in HPP,
      "tile pipeline alt host bank accounted/allocated/aligned only when enabled")

# event_host_wait bounded spin before blocking.
check("spin_then_block_batched(" in L0C[L0C.index("bool L0Runtime::event_host_wait"):L0C.index("bool L0Runtime::event_host_wait") + 1800] and
      "zeEventQueryStatus(ev)" in L0C[L0C.index("bool L0Runtime::event_host_wait"):L0C.index("bool L0Runtime::event_host_wait") + 1800],
      "event_host_wait uses bounded spin->yield->block preserving timeout")

# Shared MoE mirror + XE_MIRROR_BCS + L0 reset-for-new-engine swap.
for frag in (
    "struct Q4MoeSharedMirror",
    "Q4MoeSharedMirrorTensor",
    "find(int layer, const std::string& name) const",
    "total_bytes() const",
):
    check(frag in ART, f"shared artifact header: {frag}")
check('#include "qwen4_shared_artifacts.hpp"' in HPP and
      "const Q4MoeSharedMirror* shared_moe_mirror = nullptr" in HPP and
      "Q4SharedHostArtifacts* shared_host_artifacts = nullptr" in HPP and
      "const Q4MoeSharedMirror& moe_shared_mirror_view() const" in HPP,
      "Qwen4Engine carries shared mirror/artifacts pointers and view accessor")
check("static Q4MoE load_q4_moe_from_shared_mirror(" in CPP and
      "if (use_bcs) l0.h2d_bcs(dst, e->ptr, nbytes, nullptr);" in CPP and
      "if (sync_now) {" in CPP and
      "Fail-closed: XE_MIRROR_BCS=1 requires a Level-Zero copy engine" in CPP and
      "const bool mirror_bcs = mirror_bcs_;" in CPP and
      "if (use_bcs) l0_.sync_bcs();" in CPP and
      "shared_resident_ok" in CPP and "shared_mirror_ok" in CPP,
      "MIRROR_BCS uploads resident slab experts on BCS with once-per-layer sync and fallback")
check("release_gpu_and_hosts(const std::unordered_set<void*>* keep_host_ptrs)" in L0H and
      "reset_for_new_engine(const std::unordered_set<void*>& keep_host_ptrs)" in L0H and
      "bool L0Runtime::release_gpu_and_hosts(" in L0C and
      "void L0Runtime::reset_for_new_engine(" in L0C and
      "keep_host_ptrs->contains(it->first)" in L0C and
      "host_allocs_.erase(it)" in L0C and
      "runtime recycled for next engine" in L0C,
      "L0Runtime recycles context/queues while preserving pinned mirror host allocations")
check("std::shared_ptr<xe2::Q4MoeSharedMirror> shared_moe_mirror_;" in MAIN and
      "std::unordered_set<void*> shared_mirror_ptrs_;" in MAIN and
      "capture_shared_mirror_from_engine()" in MAIN and
      "l0_->reset_for_new_engine(shared_mirror_ptrs_);" in MAIN and
      "shared_moe_mirror_.reset();" in MAIN and
      "shared_mirror_ptrs_.clear();" in MAIN and
      "0, 1, nullptr, false, -1, 0, 0, shared_moe_mirror_.get()," in MAIN,
      "handoff captures mirror, recycles L0Runtime, passes shared mirror, fail-safe destroy clears it")

# Shared packed INT8 / PLE+embed / dense raw host artifacts.
for frag in (
    "struct Q4SharedPackedI8",
    "struct Q4SharedHostArtifacts",
    "std::unordered_map<std::string, Q4SharedPackedI8> packed_i8;",
    "std::shared_ptr<Qwen4PleTable> ngram;",
    "std::shared_ptr<std::vector<uint16_t>> embed_tokens;",
    "std::unordered_map<uint64_t, std::vector<uint8_t>> dense_raw;",
):
    check(frag in ART, f"shared host artifacts: {frag}")
check("static Q4Linear upload_bf16_rows_as_int8_vnni_cached(" in CPP and
      "const std::string lm_cache_key = \"lm_head.weight@\"" in CPP and
      "load_bf16_as_int8_linear_slice(l0_, st, \"lm_head.weight\", cfg_.hidden_size, vocab_start_, vocab_local_," in CPP and
      "Q4SharedHostArtifacts* artifacts = nullptr" in CPP and
      "if (l0.arch_tag_ == \"acm_g10\") {" in CPP and
      "artifacts->find(key, 2, K, N)" in CPP and
      "shared_host_artifacts_, hc_stage" not in CPP and
      "nullptr, nullptr, shared_host_artifacts_);" in CPP,
      "packed INT8 lm_head/HC artifact cache hits reuse host words/scales with mismatch fallback")
check("Qwen4PleTable* ng_tbl = &ngram_table_;" in CPP and
      "shared_host_artifacts_->ngram_loaded = true;" in CPP and
      "std::vector<uint16_t>* embed_dst = &h_embed_tokens_;" in CPP and
      "if (embed_dst->empty()) {" in CPP and
      "embed_tokens().data()" in CPP and
      "ngram()." in CPP,
      "PLE table and embed_tokens reused across engine swaps via shared host artifacts")
check("explicit H2DStream(L0Runtime& l0, std::unordered_map<uint64_t, std::vector<uint8_t>>* dense_cache = nullptr);" in STH and
      "dense_cache_ = nullptr;" in STH and
      "SafetensorsStore::H2DStream::H2DStream(L0Runtime& l0, std::unordered_map<uint64_t, std::vector<uint8_t>>* dense_cache)" in STC and
      "if (cache_buf != nullptr) std::memcpy(cache_buf->data() + done, stage_[bank] + skew, len);" in STC and
      "shared_host_artifacts_ ? &shared_host_artifacts_->dense_raw : nullptr" in CPP,
      "dense H2D stream caches first-load raw bytes and serves swap hits without re-read")
check("std::shared_ptr<xe2::Q4SharedHostArtifacts> shared_host_artifacts_ =" in MAIN and
      "shared_host_artifacts_ = std::make_shared<xe2::Q4SharedHostArtifacts>();" in MAIN and
      "shared_host_artifacts_.get());" in MAIN and
      "packed INT8 host artifacts" in MAIN,
      "handoff owns shared artifacts, passes both engines, logs reuse and resets on fail-safe destroy")

# Docs/changelog/header budget.
check("XE_SLAB_BATCH_FUTURE_EVICT" in DG2 and "XE_MIRROR_BCS" in DG2 and
      "pinned routed-expert" in DG2 and "engine swaps" in DG2,
      "DG2 notes describe host slab flags and swap/mirror reuse")
check("XE_SLAB_BATCH_FUTURE_EVICT" in CHANGELOG and "XE_MIRROR_BCS" in CHANGELOG,
      "CHANGELOG entry lists new host/slab/swap flags")
check(len(HPP.splitlines()) <= 2673, f"qwen4_model.hpp budget {len(HPP.splitlines())} <= 2673")

print(f"qwen4_host_slab_opt_cpu: {'PASS' if not fails else 'FAIL'} ({len(fails)} failures)")
sys.exit(1 if fails else 0)
