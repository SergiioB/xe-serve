// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Public production entry point for the hardened M5 live-repository bitmask engine.
// The implementation is decomposed by responsibility under src/live_repo_bitmask/:
// JSON token transduction, vocabulary indexing, suffix automata, descriptor-confined
// repository reads, asynchronous index caching, substring masks, and path masks.

#include "live_repo_bitmask/json_token.hpp"
#include "live_repo_bitmask/compact_byte_trie.hpp"
#include "live_repo_bitmask/target_vocab_index.hpp"
#include "live_repo_bitmask/line_window.hpp"
#include "live_repo_bitmask/sam_index.hpp"
#include "live_repo_bitmask/secure_repo.hpp"
#include "live_repo_bitmask/index_cache.hpp"
#include "live_repo_bitmask/target_substring_core.hpp"
#include "live_repo_bitmask/target_substring_masker.hpp"
#include "live_repo_bitmask/repo_path_masker.hpp"
