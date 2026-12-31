// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only disk metadata, identity and validation helpers for Q4SlabSnapshotCache.
// Included by qwen4_slab_snapshot_cache.hpp after key/validation helpers; not standalone.

#include "platform_compat.hpp"
#include "qwen4_slab_snapshot.hpp"
#include "qwen4_slab_snapshot_identity.hpp"
#include "sha256.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace xe2 {

class Q4SlabSnapshotCache;

namespace slab_snapshot_cache_detail {

enum class DiskLayout : uint8_t { Full = 0, Delta = 1, Vision = 2, VisionDelta = 3 };

inline bool disk_layout_is_vision(DiskLayout l) {
    return l == DiskLayout::Vision || l == DiskLayout::VisionDelta;
}

inline bool disk_layout_is_delta(DiskLayout l) {
    return l == DiskLayout::Delta || l == DiskLayout::VisionDelta;
}

inline const char* disk_layout_name(DiskLayout l) {
    switch (l) {
        case DiskLayout::Full: return "full";
        case DiskLayout::Delta: return "delta";
        case DiskLayout::Vision: return "vision";
        case DiskLayout::VisionDelta: return "vision_delta";
    }
    return "unknown";
}

struct Q4SlabDiskGeometry {
    int max_seq = 0;
    int num_layers = 0;
    int state_layers = 0;
    int hidden_size = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int vocab_size = 0;
    int gdn_dtype = 0; // 0 = F32, 1 = BF16
    int kv_k_quant_wire = 0;
    int kv_v_quant_wire = 0;
    bool has_mtp = false;
    bool operator==(const Q4SlabDiskGeometry&) const = default;
};

struct CacheAliveToken {
    std::atomic<bool> alive{true};
};

struct DiskLoadInfo {
    std::string key_hex;
    std::string filename;
    std::vector<int32_t> tokens;
    std::vector<Qwen4ImageKey> images;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    uint64_t file_bytes = 0;
    DiskLayout layout = DiskLayout::Full;
    std::string parent_key;
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
    Q4SlabDiskGeometry geom;
};

// One node in an already-opened delta parent chain. Fds are opened under the cache mutex (so
// unlink/atomic rename of any ancestor cannot swap its inode) and are owned/closed by the loader.
struct DeltaChainNode {
    std::string key_hex;
    std::string filename;
    std::string path;
    int fd = -1;
    uint32_t token_count = 0;
    std::vector<Qwen4ImageKey> images;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    uint64_t file_bytes = 0;
    DiskLayout layout = DiskLayout::Full;
    std::string parent_key;
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
    Q4SlabDiskGeometry geom;
};

// Shared state between a DiskLoadTicket and its detached background loader thread. The loader only
// touches this state and its own already-open fds (never the cache mutex or cache members), so the
// ticket can be destroyed without waiting while the thread still finishes and frees its resources.
struct DiskLoadTicketState {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool promoted = false;
    std::exception_ptr error;
    std::shared_ptr<Q4SlabSnapshot> snap;
    DiskLoadInfo info;
    std::string path;
    Q4SlabSnapshotCache* cache = nullptr;
    std::shared_ptr<CacheAliveToken> alive;
    double load_ms = 0.0;
    std::function<void()> test_hook;
    // Delta load plan (empty for legacy full .q4sl entries). Order: chain[0] is the target entry,
    // chain.back() is the lowest ancestor opened/loaded (or the full root). If resident_base is set,
    // it is the in-RAM parent captured under the cache mutex and no parent disk bytes are read.
    std::vector<DeltaChainNode> chain;
    std::shared_ptr<Q4SlabSnapshot> resident_base;
    std::string resident_base_key;
};

inline size_t checked_add(size_t a, size_t b, const char* what) {
    if (a > SIZE_MAX - b) throw std::runtime_error(std::string("Fail-closed: slab snapshot cache size overflow ") + what);
    return a + b;
}

inline size_t rank_payload_bytes(const Q4RankSnapshot& rk) {
    size_t n = 0;
    slab_snapshot_detail::visit_rank_snapshot_payload(
        rk, [&](const void*, size_t len) { n = checked_add(n, len, "rank payload"); });
    return n;
}

inline size_t snapshot_file_bytes(const Q4SlabSnapshot& s) {
    // Matches save_q4_slab_snapshot: 256 B header, u64 tok_n + tokens, u64 logits_n + logits,
    // then the rank snapshot payload.
    size_t payload = 8;
    payload = checked_add(payload, s.tokens.size() * sizeof(int32_t), "tokens");
    payload = checked_add(payload, 8, "logits count");
    payload = checked_add(payload, s.prefill_logits.size() * sizeof(float), "logits");
    payload = checked_add(payload, rank_payload_bytes(s.snap), "rank payload");
    return checked_add(kQ4SlabSnapshotHeaderBytes, payload, "file");
}

inline size_t vision_snapshot_file_bytes(const Q4SlabSnapshot& s) {
    return q4_slab_snapshot_vision_file_bytes(s);
}

inline std::string disk_path(const std::string& dir, const std::string& filename) {
    return (std::filesystem::path(dir) / filename).string();
}

inline bool parse_cache_filename(const std::string& name, std::string* key_out) {
    static constexpr const char* kExt = ".q4sl";
    if (name.size() != 64 + 5 || name.compare(64, 5, kExt) != 0) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (key_out) *key_out = name.substr(0, 64);
    return true;
}

inline bool parse_delta_cache_filename(const std::string& name, std::string* key_out) {
    static constexpr const char* kExt = ".q4sld";
    if (name.size() != 64 + 6 || name.compare(64, 6, kExt) != 0) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (key_out) *key_out = name.substr(0, 64);
    return true;
}

inline bool parse_vision_cache_filename(const std::string& name, std::string* key_out) {
    static constexpr const char* kExt = ".q4sv";
    if (name.size() != 64 + 5 || name.compare(64, 5, kExt) != 0) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (key_out) *key_out = name.substr(0, 64);
    return true;
}

inline bool parse_vision_delta_cache_filename(const std::string& name, std::string* key_out) {
    static constexpr const char* kExt = ".q4svd";
    if (name.size() != 64 + 6 || name.compare(64, 6, kExt) != 0) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (key_out) *key_out = name.substr(0, 64);
    return true;
}

struct DiskMeta {
    std::vector<int32_t> tokens;
    std::vector<Qwen4ImageKey> images;
    uint64_t file_bytes = 0; uint64_t payload_bytes = 0; uint32_t payload_crc = 0;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    DiskLayout layout = DiskLayout::Full;
    std::string parent_key;
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
    Q4SlabDiskGeometry geom;
};

inline uint32_t get_u32_local(const uint8_t* b, size_t off) { return slab_snapshot_detail::get_u32(b, off); }
inline uint64_t get_u64_local(const uint8_t* b, size_t off) { return slab_snapshot_detail::get_u64(b, off); }

// Lightweight strict metadata parse: validates the Q4SL131K v1 header (including header CRC), file
// size and payload token block, and checks the filename key equals SHA-256(tokens). Full payload
// CRC verification happens in load_q4_slab_snapshot() when the entry is actually restored.
inline DiskMeta read_disk_meta(const std::string& path, const std::string& expected_key_hex) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (g.fd < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache cannot open '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(g.fd, &st) != 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache fstat failed: " + std::string(std::strerror(errno)));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < (off_t)kQ4SlabSnapshotHeaderBytes) {
        throw std::runtime_error("Fail-closed: slab snapshot cache entry is not a regular complete file: '" + path + "'");
    }
    std::array<uint8_t, kQ4SlabSnapshotHeaderBytes> hdr{};
    slab_snapshot_detail::read_all_fd(g.fd, hdr.data(), hdr.size(), path.c_str());
    if (std::memcmp(hdr.data(), "Q4SL131K", 8) != 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache bad magic in '" + path + "'");
    }
    if (get_u32_local(hdr.data(), 8) != kQ4SlabSnapshotVersion) {
        throw std::runtime_error("Fail-closed: slab snapshot cache unsupported snapshot version in '" + path + "'");
    }
    if (get_u32_local(hdr.data(), 12) != kQ4SlabSnapshotHeaderBytes) {
        throw std::runtime_error("Fail-closed: slab snapshot cache bad header size in '" + path + "'");
    }
    const uint32_t stored_hcrc = get_u32_local(hdr.data(), 76);
    slab_snapshot_detail::put_u32(hdr, 76, 0u);
    const uint32_t calc_hcrc = xe_crc32c(hdr.data(), hdr.size(), 0);
    if (stored_hcrc != calc_hcrc) {
        throw std::runtime_error("Fail-closed: slab snapshot cache header CRC mismatch in '" + path + "'");
    }
    const uint64_t payload_bytes = get_u64_local(hdr.data(), 64);
    if (payload_bytes > (1ULL << 40) ||
        (uint64_t)st.st_size != (uint64_t)kQ4SlabSnapshotHeaderBytes + payload_bytes) {
        throw std::runtime_error("Fail-closed: slab snapshot cache file size mismatch in '" + path + "'");
    }
    const uint32_t flags = get_u32_local(hdr.data(), 60);
    if (flags != 1u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid header flags in '" + path + "'");
    }
    if (hdr[55] != 0u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache MTP snapshot is not supported");
    }
    if (hdr[52] > 1u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid GDN dtype in '" + path + "'");
    }
    if ((hdr[81] & ~1u) != 0u) {
        throw std::runtime_error("Fail-closed: slab snapshot cache unknown header metadata flags in '" + path + "'");
    }
    const uint8_t origin_u8 = hdr[80];
    const uint32_t split_u32 = get_u32_local(hdr.data(), 84);
    const bool pinned_base = (hdr[81] & 1u) != 0u;
    const uint32_t max_seq = get_u32_local(hdr.data(), 16);
    const uint32_t num_layers = get_u32_local(hdr.data(), 20);
    const uint32_t state_layers = get_u32_local(hdr.data(), 24);
    const uint32_t hidden_size = get_u32_local(hdr.data(), 28);
    const uint32_t head_dim = get_u32_local(hdr.data(), 32);
    const uint32_t num_kv_heads = get_u32_local(hdr.data(), 36);
    const uint32_t vocab_size = get_u32_local(hdr.data(), 40);
    const uint32_t token_count = get_u32_local(hdr.data(), 44);
    const uint32_t snap_len = get_u32_local(hdr.data(), 48);
    const uint32_t logits_count = get_u32_local(hdr.data(), 56);
    if (max_seq == 0 || num_layers == 0 || state_layers == 0 || hidden_size == 0 ||
        head_dim == 0 || num_kv_heads == 0 || vocab_size == 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid geometry in '" + path + "'");
    }
    if (token_count == 0 || token_count > 10000000u || snap_len != token_count || logits_count != vocab_size) {
        throw std::runtime_error("Fail-closed: slab snapshot cache token/logits header mismatch in '" + path + "'");
    }
    try {
        slab_snapshot_detail::validate_snapshot_metadata(origin_u8, split_u32, pinned_base, token_count,
                                                         "slab snapshot cache disk header");
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(e.what()) + " in '" + path + "'");
    }
    const uint64_t min_payload = 8ULL + (uint64_t)token_count * sizeof(int32_t) + 8ULL +
                                 (uint64_t)logits_count * sizeof(float);
    if (payload_bytes < min_payload) {
        throw std::runtime_error("Fail-closed: slab snapshot cache payload too short in '" + path + "'");
    }
    uint64_t tok_n = 0;
    slab_snapshot_detail::read_all_fd(g.fd, &tok_n, sizeof(tok_n), path.c_str());
    if (tok_n != (uint64_t)token_count) {
        throw std::runtime_error("Fail-closed: slab snapshot cache payload token count mismatch in '" + path + "'");
    }
    DiskMeta out;
    out.tokens.resize((size_t)token_count);
    slab_snapshot_detail::read_all_fd(g.fd, out.tokens.data(), (size_t)token_count * sizeof(int32_t), path.c_str());
    out.file_bytes = (uint64_t)st.st_size;
    out.payload_bytes = payload_bytes; out.payload_crc = get_u32_local(hdr.data(), 72);
    out.origin = origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial : Q4SlabSnapshotOrigin::PrefillBatched;
    out.prefill_split = static_cast<int>(split_u32);
    out.pinned_base = pinned_base;
    out.layout = DiskLayout::Full;
    out.geom.max_seq = (int)max_seq;
    out.geom.num_layers = (int)num_layers;
    out.geom.state_layers = (int)state_layers;
    out.geom.hidden_size = (int)hidden_size;
    out.geom.head_dim = (int)head_dim;
    out.geom.num_kv_heads = (int)num_kv_heads;
    out.geom.vocab_size = (int)vocab_size;
    out.geom.gdn_dtype = hdr[52] == 1u ? 1 : 0;
    out.geom.kv_k_quant_wire = hdr[53];
    out.geom.kv_v_quant_wire = hdr[54];
    out.geom.has_mtp = false;
    const std::string calc_key = q4_slab_snapshot_cache_key_hex_for_origin(out.tokens, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache filename/token key mismatch in '" + path + "'");
    }
    return out;
}

// Lightweight strict metadata parse for Q4SLD1 delta entries: validates the delta header (including
// header CRC), exact file size, payload token block, filename key = SHA-256(origin,tokens) and
// parent-key metadata. Full payload CRC is verified when the entry is loaded.
inline DiskMeta read_disk_delta_meta(const std::string& path, const std::string& expected_key_hex) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (g.fd < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache cannot open '" + path + "': " + std::strerror(errno));
    }
    const Q4SlabDeltaHeader hdr = read_q4_slab_delta_header_from_fd(g.fd, path);
    const uint64_t min_payload = 8ULL + (uint64_t)hdr.token_count * sizeof(int32_t) + 8ULL +
                                 (uint64_t)hdr.logits_count * sizeof(float) + 8ULL;
    if (hdr.payload_bytes < min_payload) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta payload too short in '" + path + "'");
    }
    uint64_t tok_n = 0;
    slab_snapshot_detail::read_all_fd(g.fd, &tok_n, sizeof(tok_n), path.c_str());
    if (tok_n != (uint64_t)hdr.token_count) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta payload token count mismatch in '" + path + "'");
    }
    DiskMeta out;
    out.tokens.resize((size_t)hdr.token_count);
    slab_snapshot_detail::read_all_fd(g.fd, out.tokens.data(), (size_t)hdr.token_count * sizeof(int32_t), path.c_str());
    out.file_bytes = hdr.file_bytes;
    out.payload_bytes = hdr.payload_bytes; out.payload_crc = hdr.payload_crc;
    out.origin = hdr.origin;
    out.prefill_split = hdr.prefill_split;
    out.pinned_base = false;
    out.layout = DiskLayout::Delta;
    out.parent_key = sha256_hex(hdr.parent_key);
    out.parent_token_count = hdr.parent_token_count;
    out.parent_origin = hdr.parent_origin;
    out.parent_prefill_split = hdr.parent_prefill_split;
    out.parent_pinned_base = hdr.parent_pinned_base;
    out.shared_full_blocks = hdr.shared_full_blocks;
    out.chain_depth = hdr.chain_depth;
    out.geom.max_seq = hdr.max_seq;
    out.geom.num_layers = hdr.num_layers;
    out.geom.state_layers = hdr.state_layers;
    out.geom.hidden_size = hdr.hidden_size;
    out.geom.head_dim = hdr.head_dim;
    out.geom.num_kv_heads = hdr.num_kv_heads;
    out.geom.vocab_size = hdr.vocab_size;
    out.geom.gdn_dtype = hdr.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    out.geom.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.geom.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.geom.has_mtp = false;
    const std::string calc_key = q4_slab_snapshot_cache_key_hex_for_origin(out.tokens, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta filename/token key mismatch in '" + path + "'");
    }
    if (out.parent_key == expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta parent key equals own key in '" + path + "'");
    }
    return out;
}

// Lightweight strict metadata parse for Q4SV1 vision entries: validates the vision header (including
// header CRC), exact file size, image metadata block, tokens and filename key =
// SHA-256(vision domain, tokens, image keys). Full payload CRC is verified when the entry is loaded.
inline DiskMeta read_disk_vision_meta(const std::string& path, const std::string& expected_key_hex) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (g.fd < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache cannot open '" + path + "': " + std::strerror(errno));
    }
    const Q4SlabVisionMeta meta = read_q4_slab_vision_meta_from_fd(g.fd, path);
    const Q4SlabVisionHeader& hdr = meta.header;
    DiskMeta out;
    out.tokens = meta.tokens;
    out.images = meta.images;
    out.file_bytes = hdr.file_bytes;
    out.payload_bytes = hdr.payload_bytes; out.payload_crc = hdr.payload_crc;
    out.origin = hdr.origin;
    out.prefill_split = hdr.prefill_split;
    out.pinned_base = false;
    out.layout = DiskLayout::Vision;
    out.geom.max_seq = hdr.max_seq;
    out.geom.num_layers = hdr.num_layers;
    out.geom.state_layers = hdr.state_layers;
    out.geom.hidden_size = hdr.hidden_size;
    out.geom.head_dim = hdr.head_dim;
    out.geom.num_kv_heads = hdr.num_kv_heads;
    out.geom.vocab_size = hdr.vocab_size;
    out.geom.gdn_dtype = hdr.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    out.geom.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.geom.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.geom.has_mtp = false;
    const std::string calc_key =
        q4_slab_snapshot_cache_key_hex_for_origin_vision(out.tokens, out.images, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision filename/token/image key mismatch in '" +
                                 path + "'");
    }
    return out;
}

// Lightweight strict metadata parse for Q4SVD1 vision delta entries: validates the vision delta
// header (including header CRC), exact file size, image metadata block + image CRC, tokens and
// filename key = SHA-256(vision domain, tokens, image keys). Full payload CRC is verified when the
// entry is loaded.
inline DiskMeta read_disk_vision_delta_meta(const std::string& path, const std::string& expected_key_hex) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (g.fd < 0) {
        throw std::runtime_error("Fail-closed: slab snapshot cache cannot open '" + path + "': " + std::strerror(errno));
    }
    const Q4SlabVisionDeltaMeta meta = read_q4_slab_vision_delta_meta_from_fd(g.fd, path);
    const Q4SlabVisionDeltaHeader& hdr = meta.header;
    DiskMeta out;
    out.tokens = meta.tokens;
    out.images = meta.images;
    out.file_bytes = hdr.file_bytes;
    out.payload_bytes = hdr.payload_bytes; out.payload_crc = hdr.payload_crc;
    out.origin = hdr.origin;
    out.prefill_split = hdr.prefill_split;
    out.pinned_base = false;
    out.layout = DiskLayout::VisionDelta;
    out.parent_key = sha256_hex(hdr.parent_key);
    out.parent_token_count = hdr.parent_token_count;
    out.parent_origin = hdr.parent_origin;
    out.parent_prefill_split = hdr.parent_prefill_split;
    out.parent_pinned_base = hdr.parent_pinned_base;
    out.shared_full_blocks = hdr.shared_full_blocks;
    out.chain_depth = hdr.chain_depth;
    out.geom.max_seq = hdr.max_seq;
    out.geom.num_layers = hdr.num_layers;
    out.geom.state_layers = hdr.state_layers;
    out.geom.hidden_size = hdr.hidden_size;
    out.geom.head_dim = hdr.head_dim;
    out.geom.num_kv_heads = hdr.num_kv_heads;
    out.geom.vocab_size = hdr.vocab_size;
    out.geom.gdn_dtype = hdr.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    out.geom.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.geom.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.geom.has_mtp = false;
    const std::string calc_key =
        q4_slab_snapshot_cache_key_hex_for_origin_vision(out.tokens, out.images, out.origin);
    if (calc_key != expected_key_hex) {
        throw std::runtime_error(
            "Fail-closed: slab snapshot cache vision delta filename/token/image key mismatch in '" + path + "'");
    }
    if (out.parent_key == expected_key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent key equals own key in '" +
                                 path + "'");
    }
    return out;
}

inline Q4SlabDiskGeometry geom_from_snapshot(const Q4SlabSnapshot& s) {
    Q4SlabDiskGeometry g;
    g.max_seq = s.max_seq;
    g.num_layers = s.num_layers;
    g.state_layers = s.state_layers;
    g.hidden_size = s.hidden_size;
    g.head_dim = s.head_dim;
    g.num_kv_heads = s.num_kv_heads;
    g.vocab_size = s.vocab_size;
    g.gdn_dtype = s.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    g.kv_k_quant_wire = s.kv_k_quant_wire;
    g.kv_v_quant_wire = s.kv_v_quant_wire;
    g.has_mtp = s.has_mtp;
    return g;
}

inline Q4SlabDiskGeometry geom_from_delta_header(const Q4SlabDeltaHeader& h) {
    Q4SlabDiskGeometry g;
    g.max_seq = h.max_seq;
    g.num_layers = h.num_layers;
    g.state_layers = h.state_layers;
    g.hidden_size = h.hidden_size;
    g.head_dim = h.head_dim;
    g.num_kv_heads = h.num_kv_heads;
    g.vocab_size = h.vocab_size;
    g.gdn_dtype = h.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    g.kv_k_quant_wire = h.kv_k_quant_wire;
    g.kv_v_quant_wire = h.kv_v_quant_wire;
    g.has_mtp = false;
    return g;
}

inline Q4SlabDiskGeometry geom_from_vision_delta_header(const Q4SlabVisionDeltaHeader& h) {
    Q4SlabDiskGeometry g;
    g.max_seq = h.max_seq;
    g.num_layers = h.num_layers;
    g.state_layers = h.state_layers;
    g.hidden_size = h.hidden_size;
    g.head_dim = h.head_dim;
    g.num_kv_heads = h.num_kv_heads;
    g.vocab_size = h.vocab_size;
    g.gdn_dtype = h.gdn_state_dtype == GdnStateDtype::BF16 ? 1 : 0;
    g.kv_k_quant_wire = h.kv_k_quant_wire;
    g.kv_v_quant_wire = h.kv_v_quant_wire;
    g.has_mtp = false;
    return g;
}

inline std::string snapshot_cache_key_hex_for_snapshot(const Q4SlabSnapshot& s) {
    if (!s.images.empty()) {
        return q4_slab_snapshot_cache_key_hex_for_origin_vision(s.tokens, s.images, s.origin);
    }
    return q4_slab_snapshot_cache_key_hex_for_origin(s.tokens, s.origin);
}

inline bool snapshot_images_equal(const std::vector<Qwen4ImageKey>& a,
                                  const std::vector<Qwen4ImageKey>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

inline bool snapshot_images_fit_prefix(const std::vector<Qwen4ImageKey>& images, int prefix_len) {
    if (prefix_len < 0) return false;
    for (const auto& k : images) {
        if (k.prompt_pos < 0 || k.num_tokens <= 0) return false;
        if (static_cast<long long>(k.prompt_pos) + static_cast<long long>(k.num_tokens) >
            static_cast<long long>(prefix_len)) {
            return false;
        }
    }
    return true;
}

inline void validate_layout_and_images(DiskLayout layout, bool pinned_base,
                                       const std::vector<Qwen4ImageKey>& images,
                                       const std::string& path) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache layout/image metadata mismatch (" + why +
                                 ") in '" + path + "'");
    };
    if (disk_layout_is_vision(layout)) {
        if (images.empty()) fail("vision entry has no images");
        if (pinned_base) fail("vision entry marked pinned");
    } else {
        if (!images.empty()) fail("non-vision entry carries images");
    }
    if (disk_layout_is_delta(layout) && pinned_base) fail("delta entry marked pinned");
}

inline void validate_delta_header_against_node(const Q4SlabDeltaHeader& h, const DeltaChainNode& n,
                                               const std::string& path) {
    const std::string pkey = sha256_hex(h.parent_key);
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta header mismatch (" + why + ") in '" +
                                 path + "'");
    };
    if (n.layout != DiskLayout::Delta) fail("entry layout");
    if (!n.images.empty()) fail("delta entry carries images");
    if (n.pinned_base) fail("delta entry pinned");
    if (h.token_count != static_cast<int>(n.token_count)) fail("token count");
    if (h.origin != n.origin || h.prefill_split != n.prefill_split) fail("origin/split");
    if (h.file_bytes != n.file_bytes) fail("file bytes");
    if (!(geom_from_delta_header(h) == n.geom)) fail("geometry");
    if (pkey != n.parent_key) fail("parent key");
    if (pkey == n.key_hex) fail("self-parent");
    if (h.parent_token_count != n.parent_token_count || h.parent_origin != n.parent_origin ||
        h.parent_prefill_split != n.parent_prefill_split ||
        h.parent_pinned_base != n.parent_pinned_base) {
        fail("parent metadata");
    }
    if (h.shared_full_blocks != n.shared_full_blocks || h.chain_depth != n.chain_depth) {
        fail("shared blocks/depth");
    }
}

inline void validate_vision_delta_header_against_node(const Q4SlabVisionDeltaHeader& h,
                                                      const DeltaChainNode& n,
                                                      const std::string& path) {
    const std::string pkey = sha256_hex(h.parent_key);
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta header mismatch (" + why +
                                 ") in '" + path + "'");
    };
    if (n.layout != DiskLayout::VisionDelta) fail("entry layout");
    if (n.images.empty()) fail("vision delta entry has no images");
    if (n.pinned_base) fail("vision delta entry pinned");
    if (h.token_count != static_cast<int>(n.token_count)) fail("token count");
    if (h.origin != n.origin || h.prefill_split != n.prefill_split) fail("origin/split");
    if (h.prefill_split != 0) fail("prefill_split");
    if (h.file_bytes != n.file_bytes) fail("file bytes");
    if (!(geom_from_vision_delta_header(h) == n.geom)) fail("geometry");
    if (h.image_count != n.images.size() ||
        h.images_bytes != n.images.size() * slab_snapshot_detail::kQ4SlabVisionImageKeyWireBytes) {
        fail("image metadata count/bytes");
    }
    if (h.parent_image_count != h.image_count || h.parent_images_bytes != h.images_bytes) {
        fail("parent image metadata");
    }
    if (!h.parent_images_equal) fail("parent images equality flag");
    if (h.parent_images_crc != slab_snapshot_detail::vision_snapshot_images_crc(n.images)) {
        fail("parent image metadata CRC");
    }
    if (pkey != n.parent_key) fail("parent key");
    if (pkey == n.key_hex) fail("self-parent");
    if (h.parent_token_count != n.parent_token_count || h.parent_origin != n.parent_origin ||
        h.parent_prefill_split != n.parent_prefill_split ||
        h.parent_pinned_base != n.parent_pinned_base) {
        fail("parent metadata");
    }
    if (h.shared_full_blocks != n.shared_full_blocks || h.chain_depth != n.chain_depth) {
        fail("shared blocks/depth");
    }
}

inline bool tokens_strict_prefix(const std::vector<int32_t>& parent,
                                  const std::vector<int32_t>& child) {
    return !parent.empty() && parent.size() < child.size() &&
           std::memcmp(parent.data(), child.data(), parent.size() * sizeof(int32_t)) == 0;
}

inline void validate_delta_parent_link_fields(const DeltaChainNode& child, const DeltaChainNode& parent,
                                              const std::string& path) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid delta parent link (" + why +
                                 ") in '" + path + "'");
    };
    if (child.layout != DiskLayout::Delta) fail("child not delta");
    if (!child.images.empty()) fail("child delta carries images");
    if (disk_layout_is_vision(parent.layout) || !parent.images.empty()) fail("vision parent in delta chain");
    if (child.key_hex == parent.key_hex) fail("self parent");
    if (child.parent_key != parent.key_hex) fail("parent key");
    if (!(child.geom == parent.geom)) fail("geometry mismatch");
    if (child.origin != parent.origin || child.prefill_split != parent.prefill_split) {
        fail("origin/split mismatch");
    }
    if (child.parent_origin != parent.origin ||
        child.parent_prefill_split != parent.prefill_split ||
        child.parent_pinned_base != parent.pinned_base) {
        fail("parent metadata mismatch");
    }
    if (child.parent_token_count != parent.token_count || parent.token_count == 0 ||
        parent.token_count >= child.token_count) {
        fail("parent token count");
    }
    const uint32_t shared = parent.token_count / Q4CowBuf::kBlockTokens;
    if (shared == 0 || child.shared_full_blocks != shared) fail("shared_full_blocks");
    if (parent.layout == DiskLayout::Full) {
        if (parent.chain_depth != 0) fail("full parent depth");
    } else if (parent.layout == DiskLayout::Delta) {
        if (parent.chain_depth == 0) fail("delta parent depth");
    } else {
        fail("parent layout in delta chain");
    }
    if (child.chain_depth != parent.chain_depth + 1) fail("chain depth");
}

inline void validate_vision_delta_parent_link_fields(const DeltaChainNode& child,
                                                      const DeltaChainNode& parent,
                                                      const std::string& path) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: slab snapshot cache invalid vision delta parent link (" + why +
                                 ") in '" + path + "'");
    };
    if (child.layout != DiskLayout::VisionDelta) fail("child not vision delta");
    if (child.images.empty()) fail("child vision delta has no images");
    if (!disk_layout_is_vision(parent.layout)) fail("non-vision parent in vision delta chain");
    if (parent.images.empty()) fail("vision parent has no images");
    if (!snapshot_images_equal(child.images, parent.images)) fail("image metadata mismatch");
    if (child.pinned_base || parent.pinned_base) fail("pinned vision entry");
    if (child.key_hex == parent.key_hex) fail("self parent");
    if (child.parent_key != parent.key_hex) fail("parent key");
    if (!(child.geom == parent.geom)) fail("geometry mismatch");
    if (child.origin != parent.origin || child.prefill_split != parent.prefill_split ||
        child.prefill_split != 0 || parent.prefill_split != 0) {
        fail("origin/split mismatch");
    }
    if (child.parent_origin != parent.origin ||
        child.parent_prefill_split != parent.prefill_split ||
        child.parent_pinned_base != parent.pinned_base) {
        fail("parent metadata mismatch");
    }
    if (child.parent_token_count != parent.token_count || parent.token_count == 0 ||
        parent.token_count >= child.token_count) {
        fail("parent token count");
    }
    const uint32_t shared = std::min(parent.token_count / Q4CowBuf::kBlockTokens,
                                     child.token_count / Q4CowBuf::kBlockTokens);
    if (shared == 0 || child.shared_full_blocks != shared) fail("shared_full_blocks");
    if (parent.layout == DiskLayout::Vision) {
        if (parent.chain_depth != 0) fail("full vision parent depth");
    } else if (parent.layout == DiskLayout::VisionDelta) {
        if (parent.chain_depth == 0) fail("vision delta parent depth");
    } else {
        fail("parent layout in vision delta chain");
    }
    if (child.chain_depth != parent.chain_depth + 1) fail("chain depth");
}

inline void validate_snapshot_against_node(const Q4SlabSnapshot& s, const DeltaChainNode& n,
                                           const std::vector<int32_t>* expected_tokens,
                                           const std::string& path) {
    q4_slab_snapshot_cache_validate(s);
    validate_layout_and_images(n.layout, n.pinned_base, n.images, path);
    if (s.tokens.size() != n.token_count) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + path + "'");
    }
    if (expected_tokens != nullptr && s.tokens != *expected_tokens) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + path + "'");
    }
    if (!snapshot_images_equal(s.images, n.images)) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk image metadata mismatch in '" + path + "'");
    }
    if (disk_layout_is_vision(n.layout) != !s.images.empty()) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk layout/image mismatch in '" + path + "'");
    }
    if (s.origin != n.origin || s.prefill_split != n.prefill_split || s.pinned_base != n.pinned_base) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata mismatch in '" + path + "'");
    }
    if (disk_layout_is_delta(n.layout) && (s.pinned_base || n.pinned_base)) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta entry pinned metadata mismatch in '" + path + "'");
    }
    if (!(geom_from_snapshot(s) == n.geom)) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk geometry mismatch in '" + path + "'");
    }
    if (snapshot_cache_key_hex_for_snapshot(s) != n.key_hex) {
        throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + path + "'");
    }
}

} // namespace slab_snapshot_cache_detail
} // namespace xe2
