// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "qwen4_exl3.hpp"

#include <stdexcept>
#include <string>

namespace xe2 {

// Authoritative bits2 for an embedded MTP projection whose tensor_storage entry is absent:
// mixed-precision sidecars may combine 4/5/6 bpw projections under one root-level mtp_bits
// fallback, but the trellis word width uniquely encodes each matrix contract.
inline int exl3_mtp_shape_bits2(const Exl3Config& ecfg, const std::string& base, int words_per_tile) {
    const int fallback = ecfg.matrix_meta_with_mtp_fallback(base).bits2;
    if (!Exl3Config::is_mtp_base(base) || ecfg.find_matrix(base) || (words_per_tile & 7) != 0) return fallback;
    const int shaped = words_per_tile / 8;
    return exl3_valid_bits2(shaped) ? shaped : fallback;
}

// Validates and resolves bits2 for an auxiliary EXL3 matrix unpacked to BF16 (PLE projections,
// QSA indexer index_qk_proj, and embedded mtp.* indexer). Main layers require an explicit
// tensor_storage entry; embedded mtp.* entries may omit tensor_storage and fall back to the
// checkpoint mtp_bits scalar + unambiguous trellis word width (8 * bits2).
inline int exl3_resolve_aux_bits2(const Exl3Config& ecfg, const std::string& prefix, int words_per_tile) {
    const Exl3TensorMeta meta = ecfg.matrix_meta_with_mtp_fallback(prefix);
    if (!meta.is_exl3) {
        throw std::runtime_error("Fail-closed: EXL3 aux tensor '" + prefix +
                                 "' missing from quantization_config.json");
    }
    if (meta.codebook != "mul1") {
        throw std::runtime_error("Fail-closed: unsupported EXL3 codebook '" + meta.codebook +
                                 "' at '" + prefix + "' (only 'mul1' 0x83DCD12D is supported)");
    }
    const int bits2 = exl3_mtp_shape_bits2(ecfg, prefix, words_per_tile);
    if (!exl3_valid_bits2(bits2) || words_per_tile != 8 * bits2) {
        throw std::runtime_error("Fail-closed EXL3 aux trellis bits/shape mismatch for '" + prefix +
                                 "' (words=" + std::to_string(words_per_tile) +
                                 ", bits2=" + std::to_string(bits2) + ")");
    }
    return bits2;
}

}  // namespace xe2
