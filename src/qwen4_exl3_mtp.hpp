// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "qwen4_exl3.hpp"

#include <string>

namespace xe2 {

// Authoritative bits2 for an embedded MTP projection whose tensor_storage entry is absent:
// mixed-precision sidecars may combine 4/5/6 bpw projections under one root-level mtp_bits
// fallback, but the trellis word width uniquely encodes each matrix contract.
inline int exl3_mtp_shape_bits2(const Exl3Config& ecfg, const std::string& base, int words_per_tile) {
    const int fallback = ecfg.matrix_meta_with_mtp_fallback(base).bits2;
    if (base.rfind("mtp.", 0) != 0 || ecfg.find_matrix(base) || (words_per_tile & 7) != 0) return fallback;
    const int shaped = words_per_tile / 8;
    return exl3_valid_bits2(shaped) ? shaped : fallback;
}

}  // namespace xe2
