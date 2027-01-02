// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only serialized payload identity helpers for Q4SL131K/Q4SLD1/Q4SV1/Q4SVD1 snapshots.
// The computed CRC32C/byte count match the on-disk payload header fields exactly, so an existing
// same-key catalog entry can be recognized as unchanged without re-reading its payload bytes.

#include "qwen4_slab_snapshot.hpp"

namespace xe2 {
namespace slab_snapshot_identity_detail {

struct PayloadCrcSink {
    uint64_t bytes = 0;
    uint32_t crc = 0;

    void write(const void* p, size_t n) {
        if (p == nullptr && n != 0) {
            throw std::runtime_error("Fail-closed: Q4SL payload identity null write");
        }
        if (n == 0) return;
        if (bytes > (1ULL << 40) - n) {
            throw std::runtime_error("Fail-closed: Q4SL payload identity too large");
        }
        crc = xe_crc32c(static_cast<const uint8_t*>(p), n, crc);
        bytes += n;
    }

    void u64(uint64_t v) { write(&v, 8); }
};

} // namespace slab_snapshot_identity_detail

// Serialized payload identity of a full text Q4SL131K snapshot (same bytes/CRC as the file payload).
inline Q4SlabPayloadIdentity q4_slab_snapshot_payload_identity(const Q4SlabSnapshot& s) {
    using namespace slab_snapshot_identity_detail;
    if (s.tokens.empty() || s.token_count != static_cast<int>(s.tokens.size())) {
        throw std::runtime_error("Fail-closed: Q4SL131K token count mismatch in payload identity");
    }
    if (!s.images.empty()) {
        throw std::runtime_error("Fail-closed: Q4SL131K payload identity does not support images");
    }
    if (s.snap.len != static_cast<int>(s.tokens.size())) {
        throw std::runtime_error("Fail-closed: Q4SL131K len/token count mismatch in payload identity");
    }
    if (s.snap.has_mtp || s.has_mtp) {
        throw std::runtime_error("Fail-closed: Q4SL131K payload identity does not support MTP");
    }
    if (static_cast<int>(s.prefill_logits.size()) != s.vocab_size || s.vocab_size <= 0) {
        throw std::runtime_error("Fail-closed: Q4SL131K logits count mismatch in payload identity");
    }
    PayloadCrcSink w;
    w.u64(static_cast<uint64_t>(s.tokens.size()));
    w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
    w.u64(static_cast<uint64_t>(s.prefill_logits.size()));
    w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
    slab_snapshot_detail::visit_rank_snapshot_payload(s.snap, [&](const void* p, size_t n) { w.write(p, n); });
    if (w.bytes > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SL131K payload identity too large");
    return Q4SlabPayloadIdentity{w.bytes, w.crc};
}

// Serialized delta payload identity (same bytes/CRC as the Q4SLD1 file payload excluding shared blocks).
inline Q4SlabPayloadIdentity q4_slab_snapshot_delta_payload_identity(const Q4SlabSnapshot& s,
                                                                    uint32_t shared_full_blocks) {
    using namespace slab_snapshot_identity_detail;
    slab_snapshot_detail::validate_delta_snapshot_layout(s, shared_full_blocks, "Q4SLD1 payload identity");
    PayloadCrcSink w;
    w.u64(static_cast<uint64_t>(s.tokens.size()));
    w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
    w.u64(static_cast<uint64_t>(s.prefill_logits.size()));
    w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
    slab_snapshot_detail::visit_delta_rank_snapshot_payload(
        s.snap, shared_full_blocks, [&](const void* p, size_t n) { w.write(p, n); });
    if (w.bytes > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SLD1 payload identity too large");
    return Q4SlabPayloadIdentity{w.bytes, w.crc};
}

// Serialized payload identity of a full vision Q4SV1 snapshot (same bytes/CRC as the file payload).
inline Q4SlabPayloadIdentity q4_slab_snapshot_vision_payload_identity(const Q4SlabSnapshot& s) {
    using namespace slab_snapshot_identity_detail;
    slab_snapshot_detail::validate_snapshot_images(s.images, static_cast<uint32_t>(s.tokens.size()),
                                                  "Q4SV1 payload identity");
    PayloadCrcSink w;
    w.u64(static_cast<uint64_t>(s.images.size()));
    for (const auto& img : s.images) {
        uint8_t rec[slab_snapshot_detail::kQ4SlabVisionImageKeyWireBytes];
        slab_snapshot_detail::serialize_vision_image_key(img, rec);
        w.write(rec, sizeof(rec));
    }
    w.u64(static_cast<uint64_t>(s.tokens.size()));
    w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
    w.u64(static_cast<uint64_t>(s.prefill_logits.size()));
    w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
    slab_snapshot_detail::visit_rank_snapshot_payload(s.snap, [&](const void* p, size_t n) { w.write(p, n); });
    if (w.bytes > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SV1 payload identity too large");
    return Q4SlabPayloadIdentity{w.bytes, w.crc};
}

// Serialized payload identity of a vision delta Q4SVD1 snapshot (payload excludes shared blocks).
inline Q4SlabPayloadIdentity q4_slab_snapshot_vision_delta_payload_identity(
        const Q4SlabSnapshot& s, uint32_t shared_full_blocks) {
    using namespace slab_snapshot_identity_detail;
    slab_snapshot_detail::validate_vision_delta_snapshot_layout(s, shared_full_blocks,
                                                                "Q4SVD1 payload identity");
    PayloadCrcSink w;
    w.u64(static_cast<uint64_t>(s.images.size()));
    for (const auto& img : s.images) {
        uint8_t rec[slab_snapshot_detail::kQ4SlabVisionImageKeyWireBytes];
        slab_snapshot_detail::serialize_vision_image_key(img, rec);
        w.write(rec, sizeof(rec));
    }
    w.u64(static_cast<uint64_t>(s.tokens.size()));
    w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
    w.u64(static_cast<uint64_t>(s.prefill_logits.size()));
    w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
    slab_snapshot_detail::visit_delta_rank_snapshot_payload(
        s.snap, shared_full_blocks, [&](const void* p, size_t n) { w.write(p, n); });
    if (w.bytes > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SVD1 payload identity too large");
    return Q4SlabPayloadIdentity{w.bytes, w.crc};
}

} // namespace xe2
