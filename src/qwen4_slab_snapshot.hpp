// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Prototype-only 131K slab snapshot/handoff file (Q4SL131K v1).
//
// A baseline prefill process captures a complete Q4RankSnapshot after consuming the prompt and
// writes it here together with the prompt token ids and the full last-row prefill logits. A slab
// decode process loads the file, packs the 10 QSA layers' linear K/V/scale rows into the packed
// 4160-byte cold-store blocks, restores GDN/PLE/indexer state, and decodes from position len.
//
// The format is deliberately self-contained and fail-closed (magic, version, CRC32C header and
// payload, exact file size, geometry checks, canonical Q4CowBuf block lengths). It is a prototype
// bridge between two local processes; production in-server transition/prefix-cache integration
// stays out of scope.

#include "crc32c.hpp"
#include "platform_compat.hpp"
#include "qwen4_gdn_state.hpp"
#include "qwen4_kv_layout.hpp"
#include "qwen4_prefix_cache.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace xe2 {

static_assert(std::endian::native == std::endian::little,
              "Q4SL131K v1 payload assumes little-endian host byte order");

inline constexpr size_t kQ4SlabSnapshotHeaderBytes = 256;
inline constexpr uint32_t kQ4SlabSnapshotVersion = 1;

// How the captured recurrent/KV state was computed. Origin 0 is the legacy cache-key/filename
// domain (cold baseline batched prefill), so existing Q4SL131K v1 files remain byte-compatible and
// keep their SHA-256 filename. Origin 1 is the slab serial M=1 continuation path.
enum class Q4SlabSnapshotOrigin : uint8_t {
    PrefillBatched = 0,
    SlabSerial = 1,
};

struct Q4SlabSnapshot {
    int max_seq = 0;
    int num_layers = 0;
    int state_layers = 0;
    int hidden_size = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int vocab_size = 0;
    GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
    uint8_t kv_k_quant_wire = 0;
    uint8_t kv_v_quant_wire = 0;
    bool has_mtp = false;
    int token_count = 0;
    // Serialized in unused Q4SL131K v1 header bytes (legacy files have zeros here -> origin 0,
    // split 0, unpinned). prefill_split is the 64-aligned system boundary used when the state was
    // captured (0 = none). pinned_base marks an immutable system-base checkpoint (byte 81 bit0).
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    Q4RankSnapshot snap;
    std::vector<int32_t> tokens;
    std::vector<float> prefill_logits;
    // Optional image identity metadata for vision snapshots (.q4sv). Text snapshots keep this empty
    // and legacy .q4sl/.q4sld formats never serialize images.
    std::vector<Qwen4ImageKey> images;
};

// Content identity of a serialized snapshot payload (excludes the file header and, for deltas, the
// shared parent prefix blocks). Used to recognize an unchanged same-key disk entry without parsing
// the payload back from disk; matches the Q4SL131K/Q4SLD1/Q4SV1/Q4SVD1 payload CRC fields.
struct Q4SlabPayloadIdentity {
    uint64_t bytes = 0;
    uint32_t crc = 0;
    bool operator==(const Q4SlabPayloadIdentity&) const = default;
};

namespace slab_snapshot_detail {

inline void validate_snapshot_metadata(uint8_t origin, uint32_t split, bool pinned, uint32_t token_count,
                                       const std::string& context) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: " + context + " invalid snapshot metadata (" + why + ")");
    };
    if (origin > 1u) fail("origin=" + std::to_string(origin));
    if (token_count == 0u || token_count > 10000000u) fail("token_count=" + std::to_string(token_count));
    if (split > token_count) fail("prefill_split " + std::to_string(split) + " > token_count " +
                                  std::to_string(token_count));
    if (split != 0u && (split & 63u) != 0u) fail("prefill_split not 64-aligned");
    if (pinned) {
        if (origin != 0u) fail("pinned base requires origin 0");
        if (split == 0u) fail("pinned base requires prefill_split > 0");
        if (split != token_count) fail("pinned base requires tokens.size()==prefill_split");
    } else if (split != 0u && split >= token_count) {
        fail("prefill_split must be < token_count");
    }
}

inline constexpr size_t kQ4SlabVisionMaxImages = 64;
inline constexpr size_t kQ4SlabVisionImageKeyWireBytes = 48;

// Strict validation of image identity metadata serialized in .q4sv snapshots. The snapshot format
// does not know the model's image-token id, so it validates spans/order/geometry/digests only; the
// vision stack already validated prompt/token alignment before capture.
inline void validate_snapshot_images(std::span<const Qwen4ImageKey> images, uint32_t token_count,
                                     const std::string& context) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: " + context + " invalid image metadata (" + why + ")");
    };
    if (token_count == 0u) fail("zero token_count");
    if (images.empty()) fail("vision snapshot requires at least one image");
    if (images.size() > kQ4SlabVisionMaxImages) {
        fail("image_count=" + std::to_string(images.size()));
    }
    long long prev_end = 0;
    bool first = true;
    for (size_t i = 0; i < images.size(); ++i) {
        const auto& k = images[i];
        bool digest_nonzero = false;
        for (uint8_t b : k.digest) digest_nonzero |= (b != 0u);
        if (!digest_nonzero) fail("image[" + std::to_string(i) + "] zero digest");
        if (k.prompt_pos < 0) fail("image[" + std::to_string(i) + "] negative prompt_pos");
        if (k.num_tokens <= 0) fail("image[" + std::to_string(i) + "] non-positive num_tokens");
        if (k.grid_h <= 0 || k.grid_w <= 0 || k.grid_h > 1048576 || k.grid_w > 1048576) {
            fail("image[" + std::to_string(i) + "] invalid grid");
        }
        const long long end = static_cast<long long>(k.prompt_pos) +
                              static_cast<long long>(k.num_tokens);
        if (end > static_cast<long long>(token_count)) {
            fail("image[" + std::to_string(i) + "] span exceeds token_count");
        }
        if (!first && static_cast<long long>(k.prompt_pos) < prev_end) {
            fail("image[" + std::to_string(i) + "] unordered/overlapping span");
        }
        prev_end = end;
        first = false;
    }
}

} // namespace slab_snapshot_detail

namespace slab_snapshot_detail {

template <size_t N>
inline void put_u32(std::array<uint8_t, N>& b, size_t off, uint32_t v) {
    b[off + 0] = static_cast<uint8_t>(v);
    b[off + 1] = static_cast<uint8_t>(v >> 8);
    b[off + 2] = static_cast<uint8_t>(v >> 16);
    b[off + 3] = static_cast<uint8_t>(v >> 24);
}

template <size_t N>
inline void put_u64(std::array<uint8_t, N>& b, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[off + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
}

inline uint32_t get_u32(const uint8_t* b, size_t off) {
    return static_cast<uint32_t>(b[off]) |
           (static_cast<uint32_t>(b[off + 1]) << 8) |
           (static_cast<uint32_t>(b[off + 2]) << 16) |
           (static_cast<uint32_t>(b[off + 3]) << 24);
}

inline uint64_t get_u64(const uint8_t* b, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(b[off + static_cast<size_t>(i)]) << (8 * i);
    return v;
}

inline void write_all_fd(int fd, const void* data, size_t n, const char* path) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Fail-closed: Q4SL131K write failed on '" + std::string(path) +
                                     "': " + std::strerror(errno));
        }
        if (w == 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K zero-byte write on '" + std::string(path) + "'");
        }
        p += w;
        n -= static_cast<size_t>(w);
    }
}

inline void read_all_fd(int fd, void* data, size_t n, const char* path) {
    uint8_t* p = static_cast<uint8_t*>(data);
    while (n > 0) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Fail-closed: Q4SL131K read failed on '" + std::string(path) +
                                     "': " + std::strerror(errno));
        }
        if (r == 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K file is truncated: '" + std::string(path) + "'");
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
}

struct CrcWriter {
    int fd;
    const char* path;
    uint32_t crc = 0;
    uint64_t bytes = 0;

    void write(const void* p, size_t n) {
        if (p == nullptr && n != 0) throw std::runtime_error("Fail-closed: Q4SL131K null write");
        if (n == 0) return;
        crc = xe_crc32c(static_cast<const uint8_t*>(p), n, crc);
        bytes += n;
        write_all_fd(fd, p, n, path);
    }
};

struct CrcReader {
    int fd;
    const char* path;
    uint64_t payload_bytes;
    uint32_t crc = 0;
    uint64_t bytes = 0;

    void read(void* p, size_t n) {
        if (p == nullptr && n != 0) throw std::runtime_error("Fail-closed: Q4SL131K null read");
        if (n == 0) return;
        if (n > payload_bytes || bytes > payload_bytes - n) {
            throw std::runtime_error("Fail-closed: Q4SL131K payload overruns header size");
        }
        read_all_fd(fd, p, n, path);
        crc = xe_crc32c(static_cast<const uint8_t*>(p), n, crc);
        bytes += n;
    }
};

inline void emit_u8(CrcWriter& w, uint8_t v) { w.write(&v, 1); }
inline void emit_u16(CrcWriter& w, uint16_t v) { w.write(&v, 2); }
inline void emit_u32(CrcWriter& w, uint32_t v) { w.write(&v, 4); }
inline void emit_u64(CrcWriter& w, uint64_t v) { w.write(&v, 8); }

inline uint8_t take_u8(CrcReader& r) {
    uint8_t v = 0;
    r.read(&v, 1);
    return v;
}
inline uint16_t take_u16(CrcReader& r) {
    uint16_t v = 0;
    r.read(&v, 2);
    return v;
}
inline uint32_t take_u32(CrcReader& r) {
    uint32_t v = 0;
    r.read(&v, 4);
    return v;
}
inline uint64_t take_u64(CrcReader& r) {
    uint64_t v = 0;
    r.read(&v, 8);
    return v;
}

template <typename SinkFn>
void visit_rank_snapshot_payload(const Q4RankSnapshot& rk, SinkFn&& sink) {
    auto u8 = [&](uint8_t v) { sink(&v, 1); };
    auto u16 = [&](uint16_t v) { sink(&v, 2); };
    auto u32 = [&](uint32_t v) { sink(&v, 4); };
    auto u64 = [&](uint64_t v) { sink(&v, 8); };
    auto vec = [&](const std::vector<uint8_t>& v) {
        u64(static_cast<uint64_t>(v.size()));
        if (!v.empty()) sink(v.data(), v.size());
    };
    auto vvec = [&](const std::vector<std::vector<uint8_t>>& vv) {
        u32(static_cast<uint32_t>(vv.size()));
        for (const auto& v : vv) vec(v);
    };
    auto cow = [&](const Q4CowBuf& cb) {
        u64(static_cast<uint64_t>(cb.block_bytes));
        u64(static_cast<uint64_t>(cb.total_bytes));
        size_t written = 0;
        for (const auto& blk : cb.blocks) {
            if (blk && !blk->empty()) {
                sink(blk->data(), blk->size());
                written += blk->size();
            }
        }
        if (written != cb.total_bytes) {
            throw std::runtime_error("Fail-closed: Q4SL131K Q4CowBuf total_bytes mismatch during serialization");
        }
    };
    auto vcow = [&](const std::vector<Q4CowBuf>& vc) {
        u32(static_cast<uint32_t>(vc.size()));
        for (const auto& cb : vc) cow(cb);
    };

    u32(static_cast<uint32_t>(rk.len));
    u8(rk.has_mtp ? 1u : 0u);
    u8(rk.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u);
    u16(0u);
    vec(rk.ple_conv_ring);
    vvec(rk.S_state);
    vvec(rk.conv_ring);
    vcow(rk.k_cache);
    vcow(rk.v_cache);
    vcow(rk.k_scale);
    vcow(rk.v_scale);
    vvec(rk.k_sink);
    vvec(rk.v_sink);
    vvec(rk.idx_raw_k_ring);
    vcow(rk.idx_k_pool);
    cow(rk.mtp_k_cache);
    cow(rk.mtp_v_cache);
    cow(rk.mtp_k_scale);
    cow(rk.mtp_v_scale);
    vec(rk.mtp_k_sink);
    vec(rk.mtp_v_sink);
    vec(rk.mtp_idx_raw_k_ring);
    cow(rk.mtp_idx_k_pool);
}

inline std::vector<uint8_t> read_vec(CrcReader& r) {
    const uint64_t n = take_u64(r);
    if (n > (1ULL << 32)) throw std::runtime_error("Fail-closed: Q4SL131K vector length out of range");
    std::vector<uint8_t> v(static_cast<size_t>(n));
    if (n != 0) r.read(v.data(), static_cast<size_t>(n));
    return v;
}

inline std::vector<std::vector<uint8_t>> read_vvec(CrcReader& r) {
    const uint32_t n = take_u32(r);
    if (n > 1024u) throw std::runtime_error("Fail-closed: Q4SL131K vector-of-vector count out of range");
    std::vector<std::vector<uint8_t>> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) out.push_back(read_vec(r));
    return out;
}

inline Q4CowBuf read_cow(CrcReader& r, const char* what) {
    Q4CowBuf cb;
    cb.block_bytes = static_cast<size_t>(take_u64(r));
    cb.total_bytes = static_cast<size_t>(take_u64(r));
    if (cb.total_bytes == 0) {
        if (cb.block_bytes != 0 && cb.block_bytes > (1ULL << 32))
            throw std::runtime_error(std::string("Fail-closed: Q4SL131K invalid empty Q4CowBuf ") + what);
        return cb;
    }
    const size_t step = (cb.block_bytes > 0) ? cb.block_bytes : cb.total_bytes;
    if (step == 0 || step > cb.total_bytes || step > (size_t)1 << 32) {
        throw std::runtime_error(std::string("Fail-closed: Q4SL131K invalid Q4CowBuf block_bytes ") + what);
    }
    const size_t nblocks = (cb.total_bytes + step - 1) / step;
    if (nblocks > 1000000) throw std::runtime_error(std::string("Fail-closed: Q4SL131K too many Q4CowBuf blocks ") + what);
    cb.blocks.reserve(nblocks);
    size_t left = cb.total_bytes;
    while (left > 0) {
        const size_t n = std::min(step, left);
        auto blk = std::make_shared<Q4PageBytes>(n);
        r.read(blk->data(), n);
        cb.blocks.push_back(std::move(blk));
        left -= n;
    }
    return cb;
}

inline std::vector<Q4CowBuf> read_vcow(CrcReader& r, const char* what) {
    const uint32_t n = take_u32(r);
    if (n > 1024u) throw std::runtime_error("Fail-closed: Q4SL131K vector-of-cow count out of range");
    std::vector<Q4CowBuf> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) out.push_back(read_cow(r, what));
    return out;
}

} // namespace slab_snapshot_detail

inline void save_q4_slab_snapshot(const std::string& path, const Q4SlabSnapshot& s,
                                  Q4SlabPayloadIdentity* identity_out = nullptr) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SL131K empty snapshot path");
    if (s.tokens.empty() || s.token_count != static_cast<int>(s.tokens.size()))
        throw std::runtime_error("Fail-closed: Q4SL131K token count mismatch on save");
    if (!s.images.empty())
        throw std::runtime_error("Fail-closed: Q4SL131K save does not support vision image metadata");
    if (s.snap.len != static_cast<int>(s.tokens.size()))
        throw std::runtime_error("Fail-closed: Q4SL131K snapshot len/token count mismatch on save");
    if (s.snap.has_mtp || s.has_mtp)
        throw std::runtime_error("Fail-closed: Q4SL131K save does not support MTP state");
    if (static_cast<int>(s.prefill_logits.size()) != s.vocab_size || s.vocab_size <= 0)
        throw std::runtime_error("Fail-closed: Q4SL131K prefill logits count must equal vocab_size");
    if (static_cast<uint8_t>(s.origin) > 1u)
        throw std::runtime_error("Fail-closed: Q4SL131K invalid snapshot origin on save");
    validate_snapshot_metadata(static_cast<uint8_t>(s.origin), static_cast<uint32_t>(s.prefill_split),
                               s.pinned_base, static_cast<uint32_t>(s.tokens.size()),
                               "Q4SL131K save");

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot create snapshot file '" + tmp + "': " + std::strerror(errno));
    }
    bool ok = false;
    bool fd_closed = false;
    try {
        std::array<uint8_t, kQ4SlabSnapshotHeaderBytes> hdr{};
        std::memcpy(hdr.data(), "Q4SL131K", 8);
        put_u32(hdr, 8, kQ4SlabSnapshotVersion);
        put_u32(hdr, 12, static_cast<uint32_t>(kQ4SlabSnapshotHeaderBytes));
        put_u32(hdr, 16, static_cast<uint32_t>(s.max_seq));
        put_u32(hdr, 20, static_cast<uint32_t>(s.num_layers));
        put_u32(hdr, 24, static_cast<uint32_t>(s.state_layers));
        put_u32(hdr, 28, static_cast<uint32_t>(s.hidden_size));
        put_u32(hdr, 32, static_cast<uint32_t>(s.head_dim));
        put_u32(hdr, 36, static_cast<uint32_t>(s.num_kv_heads));
        put_u32(hdr, 40, static_cast<uint32_t>(s.vocab_size));
        put_u32(hdr, 44, static_cast<uint32_t>(s.token_count));
        put_u32(hdr, 48, static_cast<uint32_t>(s.snap.len));
        hdr[52] = s.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u;
        hdr[53] = s.kv_k_quant_wire;
        hdr[54] = s.kv_v_quant_wire;
        hdr[55] = 0u; // has_mtp (unsupported in prototype)
        put_u32(hdr, 56, static_cast<uint32_t>(s.prefill_logits.size()));
        put_u32(hdr, 60, 1u); // flags: bit0 = full prefill logits present
        hdr[80] = static_cast<uint8_t>(s.origin);
        hdr[81] = s.pinned_base ? 1u : 0u; // bit0 = pinned system-base checkpoint
        put_u32(hdr, 84, static_cast<uint32_t>(s.prefill_split));
        // Header is written once with placeholder payload metadata, then rewritten after the payload.
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());

        CrcWriter w{fd, tmp.c_str(), 0, 0};
        emit_u64(w, static_cast<uint64_t>(s.tokens.size()));
        w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
        emit_u64(w, static_cast<uint64_t>(s.prefill_logits.size()));
        w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
        visit_rank_snapshot_payload(s.snap, [&](const void* p, size_t n) { w.write(p, n); });
        if (w.bytes > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SL131K snapshot too large");
        if (identity_out) *identity_out = Q4SlabPayloadIdentity{w.bytes, w.crc};
        put_u64(hdr, 64, w.bytes);
        put_u32(hdr, 72, w.crc);
        put_u32(hdr, 76, 0u);
        put_u32(hdr, 76, xe_crc32c(hdr.data(), hdr.size(), 0));
        if (::lseek(fd, 0, SEEK_SET) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K seek failed: " + std::string(std::strerror(errno)));
        }
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());
        if (::fsync(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K fsync failed: " + std::string(std::strerror(errno)));
        }
        if (::close(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K close failed: " + std::string(std::strerror(errno)));
        }
        fd_closed = true;
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K rename failed: " + std::string(std::strerror(errno)));
        }
        // Make the rename durable as well as the file contents: fsync the parent directory, fail closed.
        const std::filesystem::path parent = std::filesystem::path(path).parent_path();
        const std::string dir_path = parent.empty() ? std::string(".") : parent.string();
        const int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd < 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K parent directory open failed for '" + dir_path +
                                     "': " + std::strerror(errno));
        }
        bool dir_ok = false;
        std::string dir_err;
        if (::fsync(dfd) != 0) dir_err = std::strerror(errno);
        else dir_ok = true;
        if (::close(dfd) != 0 && dir_err.empty()) {
            dir_err = std::strerror(errno);
        }
        if (!dir_ok || !dir_err.empty()) {
            throw std::runtime_error("Fail-closed: Q4SL131K parent directory fsync failed for '" + dir_path +
                                     "': " + dir_err);
        }
        ok = true;
    } catch (...) {
        if (!ok) {
            if (!fd_closed) ::close(fd);
            ::unlink(tmp.c_str());
        }
        throw;
    }
}

// Reads and fully validates a Q4SL131K v1 snapshot from an already-open regular-file descriptor.
// The descriptor is not closed and is rewound to offset 0 before reading, so a caller can open it
// early (pinning the inode against unlink/rename) and then load it asynchronously. `path` is only
// used as a diagnostic label; all format/CRC/size checks are identical to load_q4_slab_snapshot().
inline Q4SlabSnapshot load_q4_slab_snapshot_from_fd(int fd, const std::string& path) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SL131K empty snapshot path");
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open snapshot file '" + path + "': " + std::strerror(EBADF));
    }
    if (::lseek(fd, 0, SEEK_SET) != 0) {
        throw std::runtime_error("Fail-closed: Q4SL131K seek failed on '" + path + "': " +
                                 std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        throw std::runtime_error("Fail-closed: Q4SL131K fstat failed: " + std::string(std::strerror(errno)));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kQ4SlabSnapshotHeaderBytes)) {
        throw std::runtime_error("Fail-closed: Q4SL131K snapshot file is not a regular complete file");
    }
    std::array<uint8_t, kQ4SlabSnapshotHeaderBytes> hdr{};
    read_all_fd(fd, hdr.data(), hdr.size(), path.c_str());
    if (std::memcmp(hdr.data(), "Q4SL131K", 8) != 0) {
        throw std::runtime_error("Fail-closed: Q4SL131K bad magic");
    }
    const uint32_t version = get_u32(hdr.data(), 8);
    const uint32_t header_bytes = get_u32(hdr.data(), 12);
    if (version != kQ4SlabSnapshotVersion) {
        throw std::runtime_error("Fail-closed: Q4SL131K unsupported version " + std::to_string(version));
    }
    if (header_bytes != kQ4SlabSnapshotHeaderBytes) {
        throw std::runtime_error("Fail-closed: Q4SL131K bad header size " + std::to_string(header_bytes));
    }
    const uint32_t stored_hcrc = get_u32(hdr.data(), 76);
    put_u32(hdr, 76, 0u);
    const uint32_t calc_hcrc = xe_crc32c(hdr.data(), hdr.size(), 0);
    if (stored_hcrc != calc_hcrc) {
        throw std::runtime_error("Fail-closed: Q4SL131K header CRC mismatch");
    }
    const uint64_t payload_bytes = get_u64(hdr.data(), 64);
    if (payload_bytes > (1ULL << 40) ||
        static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(kQ4SlabSnapshotHeaderBytes) + payload_bytes) {
        throw std::runtime_error("Fail-closed: Q4SL131K file size does not match header payload size");
    }
    const uint32_t payload_crc = get_u32(hdr.data(), 72);
    const uint32_t flags = get_u32(hdr.data(), 60);
    if ((flags & 1u) == 0u) throw std::runtime_error("Fail-closed: Q4SL131K snapshot lacks prefill logits");
    if ((flags & ~1u) != 0u) throw std::runtime_error("Fail-closed: Q4SL131K unknown header flags");
    if (hdr[55] != 0u) throw std::runtime_error("Fail-closed: Q4SL131K MTP snapshot is not supported");
    if ((hdr[81] & ~1u) != 0u) throw std::runtime_error("Fail-closed: Q4SL131K unknown header metadata flags");
    const uint8_t origin_u8 = hdr[80];
    const uint32_t split_u32 = get_u32(hdr.data(), 84);
    const bool pinned = (hdr[81] & 1u) != 0u;
    validate_snapshot_metadata(origin_u8, split_u32, pinned,
                               static_cast<uint32_t>(get_u32(hdr.data(), 44)), "Q4SL131K load");

    Q4SlabSnapshot out;
    out.max_seq = static_cast<int>(get_u32(hdr.data(), 16));
    out.num_layers = static_cast<int>(get_u32(hdr.data(), 20));
    out.state_layers = static_cast<int>(get_u32(hdr.data(), 24));
    out.hidden_size = static_cast<int>(get_u32(hdr.data(), 28));
    out.head_dim = static_cast<int>(get_u32(hdr.data(), 32));
    out.num_kv_heads = static_cast<int>(get_u32(hdr.data(), 36));
    out.vocab_size = static_cast<int>(get_u32(hdr.data(), 40));
    out.token_count = static_cast<int>(get_u32(hdr.data(), 44));
    const uint32_t snap_len = get_u32(hdr.data(), 48);
    out.gdn_state_dtype = hdr[52] == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
    if (hdr[52] > 1u) throw std::runtime_error("Fail-closed: Q4SL131K invalid GDN dtype");
    out.kv_k_quant_wire = hdr[53];
    out.kv_v_quant_wire = hdr[54];
    out.has_mtp = false;
    out.origin = origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial : Q4SlabSnapshotOrigin::PrefillBatched;
    out.prefill_split = static_cast<int>(split_u32);
    out.pinned_base = pinned;
    const uint32_t logits_count = get_u32(hdr.data(), 56);
    if (out.token_count <= 0 || out.token_count > 10000000 || snap_len != static_cast<uint32_t>(out.token_count))
        throw std::runtime_error("Fail-closed: Q4SL131K token/snapshot length mismatch");
    if (out.vocab_size <= 0 || logits_count != static_cast<uint32_t>(out.vocab_size))
        throw std::runtime_error("Fail-closed: Q4SL131K prefill logits count mismatch");

    CrcReader r{fd, path.c_str(), payload_bytes, 0, 0};
    const uint64_t tok_n = take_u64(r);
    if (tok_n != static_cast<uint64_t>(out.token_count)) {
        throw std::runtime_error("Fail-closed: Q4SL131K payload token count mismatch");
    }
    out.tokens.resize(static_cast<size_t>(tok_n));
    if (tok_n != 0) r.read(out.tokens.data(), static_cast<size_t>(tok_n) * sizeof(int32_t));
    const uint64_t logits_n = take_u64(r);
    if (logits_n != static_cast<uint64_t>(logits_count)) {
        throw std::runtime_error("Fail-closed: Q4SL131K payload logits count mismatch");
    }
    out.prefill_logits.resize(static_cast<size_t>(logits_n));
    if (logits_n != 0) r.read(out.prefill_logits.data(), static_cast<size_t>(logits_n) * sizeof(float));

    auto& rk = out.snap;
    rk.len = static_cast<int>(take_u32(r));
    rk.has_mtp = take_u8(r) != 0u;
    const uint8_t payload_gdn_dtype = take_u8(r);
    const uint16_t payload_reserved = take_u16(r);
    if (payload_reserved != 0u) throw std::runtime_error("Fail-closed: Q4SL131K rank payload reserved field non-zero");
    if (payload_gdn_dtype > 1u) throw std::runtime_error("Fail-closed: Q4SL131K rank payload GDN dtype invalid");
    rk.gdn_state_dtype = payload_gdn_dtype == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
    if (rk.gdn_state_dtype != out.gdn_state_dtype) {
        throw std::runtime_error("Fail-closed: Q4SL131K header/payload GDN dtype mismatch");
    }
    rk.ple_conv_ring = read_vec(r);
    rk.S_state = read_vvec(r);
    rk.conv_ring = read_vvec(r);
    rk.k_cache = read_vcow(r, "k_cache");
    rk.v_cache = read_vcow(r, "v_cache");
    rk.k_scale = read_vcow(r, "k_scale");
    rk.v_scale = read_vcow(r, "v_scale");
    rk.k_sink = read_vvec(r);
    rk.v_sink = read_vvec(r);
    rk.idx_raw_k_ring = read_vvec(r);
    rk.idx_k_pool = read_vcow(r, "idx_k_pool");
    rk.mtp_k_cache = read_cow(r, "mtp_k_cache");
    rk.mtp_v_cache = read_cow(r, "mtp_v_cache");
    rk.mtp_k_scale = read_cow(r, "mtp_k_scale");
    rk.mtp_v_scale = read_cow(r, "mtp_v_scale");
    rk.mtp_k_sink = read_vec(r);
    rk.mtp_v_sink = read_vec(r);
    rk.mtp_idx_raw_k_ring = read_vec(r);
    rk.mtp_idx_k_pool = read_cow(r, "mtp_idx_k_pool");

    if (r.bytes != payload_bytes || r.crc != payload_crc) {
        throw std::runtime_error("Fail-closed: Q4SL131K payload CRC/size mismatch");
    }
    if (rk.len != static_cast<int>(snap_len) || rk.len != out.token_count) {
        throw std::runtime_error("Fail-closed: Q4SL131K rank snapshot length mismatch");
    }
    if (rk.has_mtp) throw std::runtime_error("Fail-closed: Q4SL131K rank snapshot has MTP state");
    return out;
}

inline Q4SlabSnapshot load_q4_slab_snapshot(const std::string& path) {
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SL131K empty snapshot path");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open snapshot file '" + path + "': " + std::strerror(errno));
    }
    try {
        auto out = load_q4_slab_snapshot_from_fd(fd, path);
        ::close(fd);
        return out;
    } catch (...) {
        ::close(fd);
        throw;
    }
}

// ---------------------------------------------------------------------------
// Base+delta chain format (.q4sld, Q4SLD1 v1)
// ---------------------------------------------------------------------------
// A delta file stores the complete tokens/logits and non-COW rank state of a child snapshot plus
// only the COW blocks with index >= shared_full_blocks for the five Q4CowBuf families. Prefix blocks
// [0, shared_full_blocks) are reconstructed by sharing the immutable parent blocks (in RAM or loaded
// recursively from the parent's .q4sl/.q4sld file). Legacy .q4sl v1 files are untouched.
inline constexpr size_t kQ4SlabDeltaHeaderBytes = 512;
inline constexpr uint32_t kQ4SlabDeltaVersion = 1;
inline constexpr int kQ4SlabDeltaMaxDepthLimit = 16;
inline constexpr std::array<uint8_t, 8> kQ4SlabDeltaMagic = {'Q', '4', 'S', 'L', 'D', '1', 0, 0};

struct Q4SlabDeltaParentInfo {
    Sha256Digest parent_key{};
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
};

struct Q4SlabDeltaHeader {
    int max_seq = 0;
    int num_layers = 0;
    int state_layers = 0;
    int hidden_size = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int vocab_size = 0;
    int token_count = 0;
    int snap_len = 0;
    int logits_count = 0;
    GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
    uint8_t kv_k_quant_wire = 0;
    uint8_t kv_v_quant_wire = 0;
    bool has_mtp = false;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    Sha256Digest parent_key{};
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
    uint64_t payload_bytes = 0;
    uint32_t payload_crc = 0;
    uint32_t header_crc = 0;
    uint64_t file_bytes = 0;
};

namespace slab_snapshot_detail {

inline std::array<uint8_t, 8> delta_magic_bytes() { return kQ4SlabDeltaMagic; }

inline void validate_delta_snapshot_layout_impl(const Q4SlabSnapshot& s, uint32_t shared_full_blocks,
                                                bool allow_vision_images, const std::string& context) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: " + context + " invalid delta snapshot layout (" + why + ")");
    };
    if (s.tokens.empty() || s.token_count != static_cast<int>(s.tokens.size()) ||
        s.tokens.size() > 10000000u) {
        fail("token count");
    }
    if (s.snap.len != static_cast<int>(s.tokens.size())) fail("snapshot len");
    if (s.has_mtp || s.snap.has_mtp) fail("MTP state is not supported in deltas");
    if (!allow_vision_images) {
        if (!s.images.empty()) fail("vision image metadata is not supported in deltas");
    } else {
        if (s.images.empty()) fail("vision delta requires image metadata");
        validate_snapshot_images(s.images, static_cast<uint32_t>(s.tokens.size()), context);
        if (s.prefill_split != 0) fail("vision delta prefill_split must be 0");
    }
    if (static_cast<int>(s.prefill_logits.size()) != s.vocab_size || s.vocab_size <= 0) {
        fail("prefill logits count");
    }
    if (s.pinned_base) fail("pinned base snapshot cannot be a delta");
    if (static_cast<uint8_t>(s.origin) > 1u) fail("origin");
    if (s.prefill_split < 0) fail("negative prefill_split");
    validate_snapshot_metadata(static_cast<uint8_t>(s.origin), static_cast<uint32_t>(s.prefill_split),
                               false, static_cast<uint32_t>(s.tokens.size()), context);
    if (s.max_seq <= 0 || s.num_layers <= 0 || s.state_layers <= 0 || s.hidden_size <= 0 ||
        s.head_dim <= 0 || s.num_kv_heads <= 0 || s.vocab_size <= 0) {
        fail("geometry");
    }
    const int n = s.state_layers;
    if (static_cast<int>(s.snap.S_state.size()) != s.state_layers ||
        static_cast<int>(s.snap.conv_ring.size()) != s.state_layers) {
        fail("state layer count");
    }
    if (static_cast<int>(s.snap.k_cache.size()) != n || static_cast<int>(s.snap.v_cache.size()) != n ||
        static_cast<int>(s.snap.k_scale.size()) != n || static_cast<int>(s.snap.v_scale.size()) != n ||
        static_cast<int>(s.snap.idx_k_pool.size()) != n) {
        fail("COW layer count");
    }
    if (static_cast<int>(s.snap.k_sink.size()) != n || static_cast<int>(s.snap.v_sink.size()) != n ||
        static_cast<int>(s.snap.idx_raw_k_ring.size()) != n) {
        fail("non-COW layer vector count");
    }
    if (!s.snap.mtp_k_cache.empty() || !s.snap.mtp_v_cache.empty() ||
        !s.snap.mtp_k_scale.empty() || !s.snap.mtp_v_scale.empty() ||
        !s.snap.mtp_idx_k_pool.empty() || !s.snap.mtp_k_sink.empty() ||
        !s.snap.mtp_v_sink.empty() || !s.snap.mtp_idx_raw_k_ring.empty()) {
        fail("MTP payload must be absent");
    }
    const uint32_t tok = static_cast<uint32_t>(s.tokens.size());
    const uint32_t nblocks = (tok + static_cast<uint32_t>(Q4CowBuf::kBlockTokens) - 1u) /
                             static_cast<uint32_t>(Q4CowBuf::kBlockTokens);
    if (shared_full_blocks == 0 || shared_full_blocks > tok / Q4CowBuf::kBlockTokens ||
        shared_full_blocks >= nblocks) {
        fail("shared_full_blocks out of range");
    }
    const uint32_t rem = tok % static_cast<uint32_t>(Q4CowBuf::kBlockTokens);
    const auto check_cow = [&](const Q4CowBuf& cb, const char* what) {
        if (cb.total_bytes == 0) {
            if (cb.block_bytes != 0 || !cb.blocks.empty()) fail(std::string("non-canonical empty ") + what);
            return;
        }
        if (cb.block_bytes == 0 || cb.block_bytes > (size_t)1 << 32 ||
            (cb.block_bytes % Q4CowBuf::kBlockTokens) != 0) {
            fail(std::string("block_bytes ") + what);
        }
        if (cb.blocks.size() != nblocks) fail(std::string("block count ") + what);
        const size_t full = cb.block_bytes;
        const size_t row = full / static_cast<size_t>(Q4CowBuf::kBlockTokens);
        if (cb.total_bytes <= full * (nblocks - 1) || cb.total_bytes > full * nblocks) {
            fail(std::string("total_bytes ") + what);
        }
        if (rem == 0 && cb.total_bytes != full * nblocks) fail(std::string("full-length total ") + what);
        if (rem != 0) {
            const size_t last = cb.total_bytes - full * (nblocks - 1);
            if (last < static_cast<size_t>(rem) * row || last > full) {
                fail(std::string("partial tail size ") + what);
            }
        } else if (shared_full_blocks >= nblocks) {
            fail(std::string("shared blocks ") + what);
        }
        size_t sum = 0;
        for (size_t i = 0; i < cb.blocks.size(); ++i) {
            const auto& blk = cb.blocks[i];
            if (!blk) fail(std::string("null block ") + what);
            const size_t expect = (i + 1 < cb.blocks.size())
                                      ? full
                                      : (cb.total_bytes - full * (cb.blocks.size() - 1));
            if (blk->size() != expect) fail(std::string("block size ") + what);
            if (sum > SIZE_MAX - blk->size()) fail(std::string("size overflow ") + what);
            sum += blk->size();
        }
        if (sum != cb.total_bytes) fail(std::string("block sum ") + what);
    };
    for (const auto& cb : s.snap.k_cache) check_cow(cb, "k_cache");
    for (const auto& cb : s.snap.v_cache) check_cow(cb, "v_cache");
    for (const auto& cb : s.snap.k_scale) check_cow(cb, "k_scale");
    for (const auto& cb : s.snap.v_scale) check_cow(cb, "v_scale");
    for (const auto& cb : s.snap.idx_k_pool) check_cow(cb, "idx_k_pool");
}

inline void validate_delta_snapshot_layout(const Q4SlabSnapshot& s, uint32_t shared_full_blocks,
                                           const std::string& context) {
    validate_delta_snapshot_layout_impl(s, shared_full_blocks, false, context);
}

template <typename SinkFn>
void visit_delta_rank_snapshot_payload(const Q4RankSnapshot& rk, uint32_t shared_full_blocks, SinkFn&& sink) {
    auto u8 = [&](uint8_t v) { sink(&v, 1); };
    auto u16 = [&](uint16_t v) { sink(&v, 2); };
    auto u32 = [&](uint32_t v) { sink(&v, 4); };
    auto u64 = [&](uint64_t v) { sink(&v, 8); };
    auto vec = [&](const std::vector<uint8_t>& v) {
        u64(static_cast<uint64_t>(v.size()));
        if (!v.empty()) sink(v.data(), v.size());
    };
    auto vvec = [&](const std::vector<std::vector<uint8_t>>& vv) {
        u32(static_cast<uint32_t>(vv.size()));
        for (const auto& v : vv) vec(v);
    };
    auto dcow = [&](const Q4CowBuf& cb) {
        u64(static_cast<uint64_t>(cb.block_bytes));
        u64(static_cast<uint64_t>(cb.total_bytes));
        if (cb.total_bytes == 0) return;
        for (size_t i = shared_full_blocks; i < cb.blocks.size(); ++i) {
            const auto& blk = cb.blocks[i];
            sink(blk->data(), blk->size());
        }
    };
    auto vdcow = [&](const std::vector<Q4CowBuf>& vc) {
        u32(static_cast<uint32_t>(vc.size()));
        for (const auto& cb : vc) dcow(cb);
    };

    u32(static_cast<uint32_t>(rk.len));
    u8(rk.has_mtp ? 1u : 0u);
    u8(rk.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u);
    u16(0u);
    vec(rk.ple_conv_ring);
    vvec(rk.S_state);
    vvec(rk.conv_ring);
    vdcow(rk.k_cache);
    vdcow(rk.v_cache);
    vdcow(rk.k_scale);
    vdcow(rk.v_scale);
    vvec(rk.k_sink);
    vvec(rk.v_sink);
    vvec(rk.idx_raw_k_ring);
    vdcow(rk.idx_k_pool);
}

} // namespace slab_snapshot_detail

inline size_t q4_slab_snapshot_delta_file_bytes(const Q4SlabSnapshot& s, uint32_t shared_full_blocks) {
    using namespace slab_snapshot_detail;
    const auto add = [](size_t& a, size_t b, const char* what) {
        if (a > SIZE_MAX - b) {
            throw std::runtime_error(std::string("Fail-closed: Q4SLD1 delta size overflow (") + what + ")");
        }
        a += b;
    };
    size_t payload = 8;
    add(payload, s.tokens.size() * sizeof(int32_t), "tokens");
    add(payload, 8, "logits count");
    add(payload, s.prefill_logits.size() * sizeof(float), "logits");
    visit_delta_rank_snapshot_payload(s.snap, shared_full_blocks, [&](const void*, size_t len) {
        add(payload, len, "rank payload");
    });
    add(payload, kQ4SlabDeltaHeaderBytes, "header");
    return payload;
}

inline void save_q4_slab_snapshot_delta(const std::string& path, const Q4SlabSnapshot& s,
                                        const Q4SlabDeltaParentInfo& parent_info,
                                        const std::vector<int32_t>& parent_tokens,
                                        Q4SlabPayloadIdentity* identity_out = nullptr) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SLD1 empty delta snapshot path");
    validate_delta_snapshot_layout(s, parent_info.shared_full_blocks, "Q4SLD1 save");
    if (s.snap.gdn_state_dtype != s.gdn_state_dtype) {
        throw std::runtime_error("Fail-closed: Q4SLD1 save rank GDN dtype mismatch");
    }
    if (parent_tokens.empty() || parent_tokens.size() >= s.tokens.size()) {
        throw std::runtime_error("Fail-closed: Q4SLD1 parent tokens are not a strict prefix");
    }
    if (parent_tokens.size() != parent_info.parent_token_count) {
        throw std::runtime_error("Fail-closed: Q4SLD1 parent token count mismatch");
    }
    if (std::memcmp(parent_tokens.data(), s.tokens.data(),
                    parent_tokens.size() * sizeof(int32_t)) != 0) {
        throw std::runtime_error("Fail-closed: Q4SLD1 parent tokens are not a strict prefix");
    }
    bool key_nonzero = false;
    for (uint8_t b : parent_info.parent_key) key_nonzero |= (b != 0);
    if (!key_nonzero) throw std::runtime_error("Fail-closed: Q4SLD1 invalid zero parent key");
    if (parent_info.parent_token_count == 0u || parent_info.parent_token_count >= (uint32_t)s.tokens.size()) {
        throw std::runtime_error("Fail-closed: Q4SLD1 invalid parent token count");
    }
    if (parent_info.parent_origin != s.origin || parent_info.parent_prefill_split != s.prefill_split) {
        throw std::runtime_error("Fail-closed: Q4SLD1 parent/child metadata incompatible");
    }
    if (parent_info.parent_prefill_split < 0) {
        throw std::runtime_error("Fail-closed: Q4SLD1 invalid parent prefill_split");
    }
    validate_snapshot_metadata(static_cast<uint8_t>(parent_info.parent_origin),
                               static_cast<uint32_t>(parent_info.parent_prefill_split),
                               parent_info.parent_pinned_base, parent_info.parent_token_count,
                               "Q4SLD1 parent");
    const uint32_t canonical_shared = parent_info.parent_token_count / Q4CowBuf::kBlockTokens;
    if (canonical_shared == 0u || parent_info.shared_full_blocks != canonical_shared) {
        throw std::runtime_error("Fail-closed: Q4SLD1 non-canonical shared_full_blocks");
    }
    if (parent_info.chain_depth == 0u || parent_info.chain_depth > (uint32_t)kQ4SlabDeltaMaxDepthLimit) {
        throw std::runtime_error("Fail-closed: Q4SLD1 invalid chain_depth");
    }
    const size_t calc_payload = [&]() -> size_t {
        size_t n = 8;
        n += s.tokens.size() * sizeof(int32_t);
        n += 8;
        n += s.prefill_logits.size() * sizeof(float);
        visit_delta_rank_snapshot_payload(s.snap, parent_info.shared_full_blocks,
                                          [&](const void*, size_t len) {
                                              if (n > SIZE_MAX - len) throw std::runtime_error("Fail-closed: Q4SLD1 delta too large");
                                              n += len;
                                          });
        return n;
    }();
    if (calc_payload > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SLD1 snapshot too large");

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot create delta snapshot file '" + tmp + "': " + std::strerror(errno));
    }
    bool ok = false;
    bool fd_closed = false;
    try {
        std::array<uint8_t, kQ4SlabDeltaHeaderBytes> hdr{};
        std::memcpy(hdr.data(), kQ4SlabDeltaMagic.data(), kQ4SlabDeltaMagic.size());
        put_u32(hdr, 8, kQ4SlabDeltaVersion);
        put_u32(hdr, 12, static_cast<uint32_t>(kQ4SlabDeltaHeaderBytes));
        put_u32(hdr, 16, static_cast<uint32_t>(s.max_seq));
        put_u32(hdr, 20, static_cast<uint32_t>(s.num_layers));
        put_u32(hdr, 24, static_cast<uint32_t>(s.state_layers));
        put_u32(hdr, 28, static_cast<uint32_t>(s.hidden_size));
        put_u32(hdr, 32, static_cast<uint32_t>(s.head_dim));
        put_u32(hdr, 36, static_cast<uint32_t>(s.num_kv_heads));
        put_u32(hdr, 40, static_cast<uint32_t>(s.vocab_size));
        put_u32(hdr, 44, static_cast<uint32_t>(s.token_count));
        put_u32(hdr, 48, static_cast<uint32_t>(s.snap.len));
        hdr[52] = s.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u;
        hdr[53] = s.kv_k_quant_wire;
        hdr[54] = s.kv_v_quant_wire;
        hdr[55] = 0u; // has_mtp unsupported
        put_u32(hdr, 56, static_cast<uint32_t>(s.prefill_logits.size()));
        put_u32(hdr, 60, 1u); // flags: bit0 = full prefill logits present
        hdr[80] = static_cast<uint8_t>(s.origin);
        hdr[81] = 0u; // metadata flags: pinned/unknown must be 0 for deltas
        put_u32(hdr, 84, static_cast<uint32_t>(s.prefill_split));
        std::memcpy(hdr.data() + 88, parent_info.parent_key.data(), parent_info.parent_key.size());
        put_u32(hdr, 120, parent_info.parent_token_count);
        put_u32(hdr, 124, static_cast<uint32_t>(parent_info.parent_prefill_split));
        hdr[128] = static_cast<uint8_t>(parent_info.parent_origin);
        hdr[129] = parent_info.parent_pinned_base ? 1u : 0u;
        put_u32(hdr, 132, parent_info.shared_full_blocks);
        put_u32(hdr, 136, parent_info.chain_depth);
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());

        CrcWriter w{fd, tmp.c_str(), 0, 0};
        emit_u64(w, static_cast<uint64_t>(s.tokens.size()));
        w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
        emit_u64(w, static_cast<uint64_t>(s.prefill_logits.size()));
        w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
        visit_delta_rank_snapshot_payload(s.snap, parent_info.shared_full_blocks,
                                          [&](const void* p, size_t n) { w.write(p, n); });
        if (w.bytes != calc_payload) {
            throw std::runtime_error("Fail-closed: Q4SLD1 delta payload size mismatch during serialization");
        }
        if (identity_out) *identity_out = Q4SlabPayloadIdentity{w.bytes, w.crc};
        put_u64(hdr, 64, w.bytes);
        put_u32(hdr, 72, w.crc);
        put_u32(hdr, 76, 0u);
        put_u32(hdr, 76, xe_crc32c(hdr.data(), hdr.size(), 0));
        if (::lseek(fd, 0, SEEK_SET) != 0) {
            throw std::runtime_error("Fail-closed: Q4SLD1 seek failed: " + std::string(std::strerror(errno)));
        }
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());
        if (::fsync(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SLD1 fsync failed: " + std::string(std::strerror(errno)));
        }
        if (::close(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SLD1 close failed: " + std::string(std::strerror(errno)));
        }
        fd_closed = true;
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            throw std::runtime_error("Fail-closed: Q4SLD1 rename failed: " + std::string(std::strerror(errno)));
        }
        const std::filesystem::path parent = std::filesystem::path(path).parent_path();
        const std::string dir_path = parent.empty() ? std::string(".") : parent.string();
        const int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd < 0) {
            throw std::runtime_error("Fail-closed: Q4SLD1 parent directory open failed for '" + dir_path +
                                     "': " + std::strerror(errno));
        }
        bool dir_ok = false;
        std::string dir_err;
        if (::fsync(dfd) != 0) dir_err = std::strerror(errno);
        else dir_ok = true;
        if (::close(dfd) != 0 && dir_err.empty()) dir_err = std::strerror(errno);
        if (!dir_ok || !dir_err.empty()) {
            throw std::runtime_error("Fail-closed: Q4SLD1 parent directory fsync failed for '" + dir_path +
                                     "': " + dir_err);
        }
        ok = true;
    } catch (...) {
        if (!ok) {
            if (!fd_closed) ::close(fd);
            ::unlink(tmp.c_str());
        }
        throw;
    }
}

inline Q4SlabDeltaHeader read_q4_slab_delta_header_from_fd(int fd, const std::string& path) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SLD1 empty snapshot path");
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open delta snapshot file '" + path + "': " +
                                 std::strerror(EBADF));
    }
    if (::lseek(fd, 0, SEEK_SET) != 0) {
        throw std::runtime_error("Fail-closed: Q4SLD1 seek failed on '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        throw std::runtime_error("Fail-closed: Q4SLD1 fstat failed: " + std::string(std::strerror(errno)));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kQ4SlabDeltaHeaderBytes)) {
        throw std::runtime_error("Fail-closed: Q4SLD1 snapshot file is not a regular complete file");
    }
    std::array<uint8_t, kQ4SlabDeltaHeaderBytes> hdr{};
    read_all_fd(fd, hdr.data(), hdr.size(), path.c_str());
    if (std::memcmp(hdr.data(), kQ4SlabDeltaMagic.data(), kQ4SlabDeltaMagic.size()) != 0) {
        throw std::runtime_error("Fail-closed: Q4SLD1 bad magic");
    }
    const uint32_t version = get_u32(hdr.data(), 8);
    const uint32_t header_bytes = get_u32(hdr.data(), 12);
    if (version != kQ4SlabDeltaVersion) {
        throw std::runtime_error("Fail-closed: Q4SLD1 unsupported version " + std::to_string(version));
    }
    if (header_bytes != kQ4SlabDeltaHeaderBytes) {
        throw std::runtime_error("Fail-closed: Q4SLD1 bad header size " + std::to_string(header_bytes));
    }
    const uint32_t stored_hcrc = get_u32(hdr.data(), 76);
    put_u32(hdr, 76, 0u);
    const uint32_t calc_hcrc = xe_crc32c(hdr.data(), hdr.size(), 0);
    if (stored_hcrc != calc_hcrc) {
        throw std::runtime_error("Fail-closed: Q4SLD1 header CRC mismatch");
    }
    Q4SlabDeltaHeader out;
    out.header_crc = stored_hcrc;
    out.payload_bytes = get_u64(hdr.data(), 64);
    out.payload_crc = get_u32(hdr.data(), 72);
    if (out.payload_bytes > (1ULL << 40) ||
        static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(kQ4SlabDeltaHeaderBytes) + out.payload_bytes) {
        throw std::runtime_error("Fail-closed: Q4SLD1 file size does not match header payload size");
    }
    out.file_bytes = static_cast<uint64_t>(st.st_size);
    const uint32_t flags = get_u32(hdr.data(), 60);
    if (flags != 1u) throw std::runtime_error("Fail-closed: Q4SLD1 invalid header flags");
    if (hdr[55] != 0u) throw std::runtime_error("Fail-closed: Q4SLD1 MTP snapshot is not supported");
    if (hdr[81] != 0u) throw std::runtime_error("Fail-closed: Q4SLD1 invalid delta metadata flags");
    const uint8_t origin_u8 = hdr[80];
    const uint32_t split_u32 = get_u32(hdr.data(), 84);
    const uint8_t parent_origin_u8 = hdr[128];
    const uint32_t parent_split_u32 = get_u32(hdr.data(), 124);
    const bool parent_pinned = hdr[129] != 0u;
    if (hdr[129] > 1u) throw std::runtime_error("Fail-closed: Q4SLD1 invalid parent pinned flag");
    if (hdr[82] != 0u || hdr[83] != 0u || hdr[130] != 0u || hdr[131] != 0u) {
        throw std::runtime_error("Fail-closed: Q4SLD1 non-zero reserved header field");
    }
    for (size_t i = 140; i < hdr.size(); ++i) {
        if (hdr[i] != 0u) throw std::runtime_error("Fail-closed: Q4SLD1 non-zero reserved header bytes");
    }
    out.max_seq = static_cast<int>(get_u32(hdr.data(), 16));
    out.num_layers = static_cast<int>(get_u32(hdr.data(), 20));
    out.state_layers = static_cast<int>(get_u32(hdr.data(), 24));
    out.hidden_size = static_cast<int>(get_u32(hdr.data(), 28));
    out.head_dim = static_cast<int>(get_u32(hdr.data(), 32));
    out.num_kv_heads = static_cast<int>(get_u32(hdr.data(), 36));
    out.vocab_size = static_cast<int>(get_u32(hdr.data(), 40));
    out.token_count = static_cast<int>(get_u32(hdr.data(), 44));
    out.snap_len = static_cast<int>(get_u32(hdr.data(), 48));
    out.logits_count = static_cast<int>(get_u32(hdr.data(), 56));
    if (hdr[52] > 1u) throw std::runtime_error("Fail-closed: Q4SLD1 invalid GDN dtype");
    out.gdn_state_dtype = hdr[52] == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
    out.kv_k_quant_wire = hdr[53];
    out.kv_v_quant_wire = hdr[54];
    out.has_mtp = false;
    out.pinned_base = false;
    if (out.max_seq <= 0 || out.num_layers <= 0 || out.state_layers <= 0 || out.hidden_size <= 0 ||
        out.head_dim <= 0 || out.num_kv_heads <= 0 || out.vocab_size <= 0) {
        throw std::runtime_error("Fail-closed: Q4SLD1 invalid geometry");
    }
    if (out.token_count <= 0 || out.token_count > 10000000 || out.snap_len != out.token_count ||
        out.logits_count != out.vocab_size) {
        throw std::runtime_error("Fail-closed: Q4SLD1 token/logits header mismatch");
    }
    if (origin_u8 > 1u || parent_origin_u8 > 1u) {
        throw std::runtime_error("Fail-closed: Q4SLD1 invalid snapshot/parent origin");
    }
    out.origin = origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial : Q4SlabSnapshotOrigin::PrefillBatched;
    out.prefill_split = static_cast<int>(split_u32);
    out.parent_origin = parent_origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial
                                               : Q4SlabSnapshotOrigin::PrefillBatched;
    out.parent_prefill_split = static_cast<int>(parent_split_u32);
    out.parent_token_count = get_u32(hdr.data(), 120);
    out.parent_pinned_base = parent_pinned;
    out.shared_full_blocks = get_u32(hdr.data(), 132);
    out.chain_depth = get_u32(hdr.data(), 136);
    if (split_u32 > (uint32_t)out.token_count || parent_split_u32 > out.parent_token_count) {
        throw std::runtime_error("Fail-closed: Q4SLD1 prefill_split out of range");
    }
    validate_snapshot_metadata(origin_u8, split_u32, false, static_cast<uint32_t>(out.token_count),
                               "Q4SLD1 load");
    if (out.parent_token_count == 0u || out.parent_token_count >= static_cast<uint32_t>(out.token_count)) {
        throw std::runtime_error("Fail-closed: Q4SLD1 invalid parent token count");
    }
    validate_snapshot_metadata(parent_origin_u8, parent_split_u32, parent_pinned,
                               out.parent_token_count, "Q4SLD1 parent");
    if (out.parent_origin != out.origin || out.parent_prefill_split != out.prefill_split) {
        throw std::runtime_error("Fail-closed: Q4SLD1 parent/child metadata incompatible");
    }
    std::memcpy(out.parent_key.data(), hdr.data() + 88, out.parent_key.size());
    bool parent_key_nonzero = false;
    for (uint8_t b : out.parent_key) parent_key_nonzero |= (b != 0);
    if (!parent_key_nonzero) throw std::runtime_error("Fail-closed: Q4SLD1 invalid zero parent key");
    const uint32_t canonical_shared = out.parent_token_count / Q4CowBuf::kBlockTokens;
    if (canonical_shared == 0u || out.shared_full_blocks != canonical_shared) {
        throw std::runtime_error("Fail-closed: Q4SLD1 non-canonical shared_full_blocks");
    }
    if (out.chain_depth == 0u || out.chain_depth > (uint32_t)kQ4SlabDeltaMaxDepthLimit) {
        throw std::runtime_error("Fail-closed: Q4SLD1 invalid chain_depth");
    }
    const uint64_t min_payload = 8ULL + (uint64_t)out.token_count * sizeof(int32_t) + 8ULL +
                                 (uint64_t)out.logits_count * sizeof(float) + 8ULL;
    if (out.payload_bytes < min_payload) {
        throw std::runtime_error("Fail-closed: Q4SLD1 payload too short");
    }
    return out;
}

namespace slab_snapshot_detail {

inline Q4CowBuf read_delta_cow(CrcReader& r, const Q4CowBuf& parent_cb, uint32_t shared_full_blocks,
                               uint32_t token_count, const char* what,
                               const char* format = "Q4SLD1") {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error(std::string("Fail-closed: ") + format + " " + what + " (" + why + ")");
    };
    const uint64_t block_bytes = take_u64(r);
    const uint64_t total_bytes = take_u64(r);
    if (total_bytes == 0) {
        if (block_bytes != 0) fail("empty Q4CowBuf has block_bytes");
        return {};
    }
    if (block_bytes == 0 || block_bytes > (1ULL << 32) ||
        (block_bytes % Q4CowBuf::kBlockTokens) != 0) {
        fail("invalid block_bytes");
    }
    const uint64_t nblocks = (static_cast<uint64_t>(token_count) + Q4CowBuf::kBlockTokens - 1) /
                             Q4CowBuf::kBlockTokens;
    if (nblocks == 0 || nblocks > 1000000) fail("invalid block count");
    if (shared_full_blocks == 0u || shared_full_blocks >= nblocks) fail("shared_full_blocks out of range");
    if (total_bytes <= block_bytes * (nblocks - 1) || total_bytes > block_bytes * nblocks) {
        fail("non-canonical total_bytes");
    }
    const uint32_t rem = token_count % static_cast<uint32_t>(Q4CowBuf::kBlockTokens);
    if (rem == 0 && total_bytes != block_bytes * nblocks) fail("non-full total_bytes");
    const uint64_t last_size = total_bytes - block_bytes * (nblocks - 1);
    if (last_size == 0 || last_size > block_bytes) fail("invalid tail block size");
    if (rem != 0) {
        const uint64_t row = block_bytes / Q4CowBuf::kBlockTokens;
        if (last_size < static_cast<uint64_t>(rem) * row) fail("tail block too short");
    } else if (last_size != block_bytes) {
        fail("last full block size");
    }
    if (parent_cb.block_bytes != block_bytes) fail("parent block_bytes mismatch");
    if (parent_cb.blocks.size() < shared_full_blocks) fail("parent prefix blocks missing");
    for (uint32_t i = 0; i < shared_full_blocks; ++i) {
        if (!parent_cb.blocks[i] || parent_cb.blocks[i]->size() != block_bytes) {
            fail("parent prefix block invalid");
        }
    }
    Q4CowBuf cb;
    cb.block_bytes = static_cast<size_t>(block_bytes);
    cb.total_bytes = static_cast<size_t>(total_bytes);
    cb.blocks.resize(static_cast<size_t>(nblocks));
    for (uint32_t i = 0; i < shared_full_blocks; ++i) {
        cb.blocks[i] = parent_cb.blocks[i];
    }
    for (uint64_t i = shared_full_blocks; i < nblocks; ++i) {
        const size_t n = static_cast<size_t>((i + 1 == nblocks) ? last_size : block_bytes);
        auto blk = std::make_shared<Q4PageBytes>(n);
        r.read(blk->data(), n);
        cb.blocks[static_cast<size_t>(i)] = std::move(blk);
    }
    return cb;
}

inline std::vector<Q4CowBuf> read_delta_vcow(CrcReader& r, const std::vector<Q4CowBuf>& parent_v,
                                             uint32_t shared_full_blocks, uint32_t token_count,
                                             int expected_layers, const char* what,
                                             const char* format = "Q4SLD1") {
    const uint32_t n = take_u32(r);
    if (n > 1024u) throw std::runtime_error(std::string("Fail-closed: ") + format + " vector-of-cow count out of range");
    if (static_cast<int>(n) != expected_layers || parent_v.size() != n) {
        throw std::runtime_error(std::string("Fail-closed: ") + format + " layer count mismatch in " + what);
    }
    std::vector<Q4CowBuf> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        out.push_back(read_delta_cow(r, parent_v[i], shared_full_blocks, token_count, what, format));
    }
    return out;
}

} // namespace slab_snapshot_detail

inline Q4SlabSnapshot load_q4_slab_snapshot_delta_from_fd(int fd, const std::string& path,
                                                          const Q4SlabSnapshot& parent) {
    using namespace slab_snapshot_detail;
    const Q4SlabDeltaHeader hdr = read_q4_slab_delta_header_from_fd(fd, path);
    // Parent snapshot metadata/geometry must match the header before any bytes are trusted.
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: Q4SLD1 parent incompatible (" + why + ")");
    };
    if (parent.tokens.empty() || parent.tokens.size() != hdr.parent_token_count ||
        parent.tokens.size() >= static_cast<size_t>(hdr.token_count)) {
        fail("parent token count");
    }
    if (parent.token_count != static_cast<int>(parent.tokens.size()) ||
        parent.snap.len != static_cast<int>(parent.tokens.size())) {
        fail("parent length fields");
    }
    if (parent.origin != hdr.parent_origin || parent.prefill_split != hdr.parent_prefill_split ||
        parent.pinned_base != hdr.parent_pinned_base) {
        fail("origin/split/pinned");
    }
    if (parent.max_seq != hdr.max_seq || parent.num_layers != hdr.num_layers ||
        parent.state_layers != hdr.state_layers || parent.hidden_size != hdr.hidden_size ||
        parent.head_dim != hdr.head_dim || parent.num_kv_heads != hdr.num_kv_heads ||
        parent.vocab_size != hdr.vocab_size || parent.gdn_state_dtype != hdr.gdn_state_dtype ||
        parent.snap.gdn_state_dtype != hdr.gdn_state_dtype ||
        parent.kv_k_quant_wire != hdr.kv_k_quant_wire ||
        parent.kv_v_quant_wire != hdr.kv_v_quant_wire || parent.has_mtp || parent.snap.has_mtp) {
        fail("geometry/quant/MTP");
    }
    if (static_cast<int>(parent.snap.k_cache.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.v_cache.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.k_scale.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.v_scale.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.idx_k_pool.size()) != hdr.state_layers) {
        fail("parent COW layer count");
    }
    const auto check_parent_cow = [&](const Q4CowBuf& cb, const char* what) {
        size_t sum = 0;
        for (const auto& blk : cb.blocks) {
            if (!blk) fail(std::string("null parent COW block ") + what);
            if (sum > SIZE_MAX - blk->size()) fail(std::string("parent COW size overflow ") + what);
            sum += blk->size();
        }
        if (sum != cb.total_bytes) fail(std::string("parent COW total mismatch ") + what);
        if (cb.total_bytes != 0 && cb.block_bytes == 0 && cb.blocks.size() > 1) {
            fail(std::string("parent COW block_bytes invalid ") + what);
        }
    };
    for (const auto& cb : parent.snap.k_cache) check_parent_cow(cb, "k_cache");
    for (const auto& cb : parent.snap.v_cache) check_parent_cow(cb, "v_cache");
    for (const auto& cb : parent.snap.k_scale) check_parent_cow(cb, "k_scale");
    for (const auto& cb : parent.snap.v_scale) check_parent_cow(cb, "v_scale");
    for (const auto& cb : parent.snap.idx_k_pool) check_parent_cow(cb, "idx_k_pool");
    if (::lseek(fd, static_cast<off_t>(kQ4SlabDeltaHeaderBytes), SEEK_SET) !=
        static_cast<off_t>(kQ4SlabDeltaHeaderBytes)) {
        throw std::runtime_error("Fail-closed: Q4SLD1 seek payload failed on '" + path + "': " +
                                 std::strerror(errno));
    }
    CrcReader r{fd, path.c_str(), hdr.payload_bytes, 0, 0};
    const uint64_t tok_n = take_u64(r);
    if (tok_n != static_cast<uint64_t>(hdr.token_count)) {
        throw std::runtime_error("Fail-closed: Q4SLD1 payload token count mismatch");
    }
    Q4SlabSnapshot out;
    out.tokens.resize(static_cast<size_t>(tok_n));
    if (tok_n != 0) r.read(out.tokens.data(), static_cast<size_t>(tok_n) * sizeof(int32_t));
    if (std::memcmp(parent.tokens.data(), out.tokens.data(),
                    parent.tokens.size() * sizeof(int32_t)) != 0) {
        fail("tokens are not a strict prefix");
    }
    const uint64_t logits_n = take_u64(r);
    if (logits_n != static_cast<uint64_t>(hdr.logits_count)) {
        throw std::runtime_error("Fail-closed: Q4SLD1 payload logits count mismatch");
    }
    out.prefill_logits.resize(static_cast<size_t>(logits_n));
    if (logits_n != 0) r.read(out.prefill_logits.data(), static_cast<size_t>(logits_n) * sizeof(float));

    auto& rk = out.snap;
    rk.len = static_cast<int>(take_u32(r));
    rk.has_mtp = take_u8(r) != 0u;
    const uint8_t payload_gdn_dtype = take_u8(r);
    const uint16_t payload_reserved = take_u16(r);
    if (payload_reserved != 0u) {
        throw std::runtime_error("Fail-closed: Q4SLD1 rank payload reserved field non-zero");
    }
    if (payload_gdn_dtype > 1u) {
        throw std::runtime_error("Fail-closed: Q4SLD1 rank payload GDN dtype invalid");
    }
    rk.gdn_state_dtype = payload_gdn_dtype == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
    if (rk.gdn_state_dtype != hdr.gdn_state_dtype) {
        throw std::runtime_error("Fail-closed: Q4SLD1 header/payload GDN dtype mismatch");
    }
    if (rk.len != static_cast<int>(tok_n) || rk.has_mtp) {
        throw std::runtime_error("Fail-closed: Q4SLD1 rank length/MTP mismatch");
    }
    rk.ple_conv_ring = read_vec(r);
    rk.S_state = read_vvec(r);
    rk.conv_ring = read_vvec(r);
    if (static_cast<int>(rk.S_state.size()) != hdr.state_layers ||
        static_cast<int>(rk.conv_ring.size()) != hdr.state_layers) {
        throw std::runtime_error("Fail-closed: Q4SLD1 non-COW state layer count mismatch");
    }
    rk.k_cache = read_delta_vcow(r, parent.snap.k_cache, hdr.shared_full_blocks,
                                 static_cast<uint32_t>(tok_n), hdr.state_layers, "k_cache");
    rk.v_cache = read_delta_vcow(r, parent.snap.v_cache, hdr.shared_full_blocks,
                                 static_cast<uint32_t>(tok_n), hdr.state_layers, "v_cache");
    rk.k_scale = read_delta_vcow(r, parent.snap.k_scale, hdr.shared_full_blocks,
                                 static_cast<uint32_t>(tok_n), hdr.state_layers, "k_scale");
    rk.v_scale = read_delta_vcow(r, parent.snap.v_scale, hdr.shared_full_blocks,
                                 static_cast<uint32_t>(tok_n), hdr.state_layers, "v_scale");
    rk.k_sink = read_vvec(r);
    rk.v_sink = read_vvec(r);
    rk.idx_raw_k_ring = read_vvec(r);
    if (static_cast<int>(rk.k_sink.size()) != hdr.state_layers ||
        static_cast<int>(rk.v_sink.size()) != hdr.state_layers ||
        static_cast<int>(rk.idx_raw_k_ring.size()) != hdr.state_layers) {
        throw std::runtime_error("Fail-closed: Q4SLD1 non-COW layer vector count mismatch");
    }
    rk.idx_k_pool = read_delta_vcow(r, parent.snap.idx_k_pool, hdr.shared_full_blocks,
                                    static_cast<uint32_t>(tok_n), hdr.state_layers, "idx_k_pool");
    if (r.bytes != hdr.payload_bytes || r.crc != hdr.payload_crc) {
        throw std::runtime_error("Fail-closed: Q4SLD1 payload CRC/size mismatch");
    }
    out.max_seq = hdr.max_seq;
    out.num_layers = hdr.num_layers;
    out.state_layers = hdr.state_layers;
    out.hidden_size = hdr.hidden_size;
    out.head_dim = hdr.head_dim;
    out.num_kv_heads = hdr.num_kv_heads;
    out.vocab_size = hdr.vocab_size;
    out.gdn_state_dtype = hdr.gdn_state_dtype;
    out.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.has_mtp = false;
    out.token_count = hdr.token_count;
    out.origin = hdr.origin;
    out.prefill_split = hdr.prefill_split;
    out.pinned_base = false;
    return out;
}

inline Q4SlabSnapshot load_q4_slab_snapshot_delta(const std::string& path, const Q4SlabSnapshot& parent) {
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SLD1 empty delta snapshot path");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open delta snapshot file '" + path + "': " +
                                 std::strerror(errno));
    }
    try {
        auto out = load_q4_slab_snapshot_delta_from_fd(fd, path, parent);
        ::close(fd);
        return out;
    } catch (...) {
        ::close(fd);
        throw;
    }
}

// ---------------------------------------------------------------------------
// Image-keyed vision snapshot format (.q4sv, Q4SV1 v1)
// ---------------------------------------------------------------------------
// A vision snapshot stores the complete tokens, prefill_logits, rank state and image identity
// metadata (Qwen4ImageKey records) so an exact/prefix restore can safely reconstruct the mRoPE
// vision context and skip image encoding. It is deliberately a new extension/format: old binaries
// ignore .q4sv files on rollback and never rewrite/delete them. Legacy .q4sl/.q4sld bytes are
// unchanged.
inline constexpr size_t kQ4SlabVisionHeaderBytes = 512;
inline constexpr uint32_t kQ4SlabVisionVersion = 1;
inline constexpr std::array<uint8_t, 8> kQ4SlabVisionMagic = {'Q', '4', 'S', 'V', '1', 0, 0, 0};

struct Q4SlabVisionHeader {
    int max_seq = 0;
    int num_layers = 0;
    int state_layers = 0;
    int hidden_size = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int vocab_size = 0;
    int token_count = 0;
    int snap_len = 0;
    int logits_count = 0;
    GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
    uint8_t kv_k_quant_wire = 0;
    uint8_t kv_v_quant_wire = 0;
    bool has_mtp = false;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    uint32_t image_count = 0;
    uint32_t images_bytes = 0;
    uint64_t payload_bytes = 0;
    uint32_t payload_crc = 0;
    uint32_t header_crc = 0;
    uint64_t file_bytes = 0;
};

struct Q4SlabVisionMeta {
    Q4SlabVisionHeader header;
    std::vector<Qwen4ImageKey> images;
    std::vector<int32_t> tokens;
};

namespace slab_snapshot_detail {

inline void put_u32_vision(uint8_t* b, size_t off, uint32_t v) {
    b[off + 0] = static_cast<uint8_t>(v);
    b[off + 1] = static_cast<uint8_t>(v >> 8);
    b[off + 2] = static_cast<uint8_t>(v >> 16);
    b[off + 3] = static_cast<uint8_t>(v >> 24);
}

inline void serialize_vision_image_key(const Qwen4ImageKey& k, uint8_t out[kQ4SlabVisionImageKeyWireBytes]) {
    std::memcpy(out, k.digest.data(), k.digest.size());
    put_u32_vision(out, 32, static_cast<uint32_t>(k.prompt_pos));
    put_u32_vision(out, 36, static_cast<uint32_t>(k.num_tokens));
    put_u32_vision(out, 40, static_cast<uint32_t>(k.grid_h));
    put_u32_vision(out, 44, static_cast<uint32_t>(k.grid_w));
}

inline Qwen4ImageKey parse_vision_image_key(const uint8_t in[kQ4SlabVisionImageKeyWireBytes],
                                            const std::string& context) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: " + context + " invalid image metadata (" + why + ")");
    };
    auto take_i32 = [&](size_t off, const char* what) {
        const uint32_t v = get_u32(in, off);
        if (v > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            fail(std::string(what) + " out of range");
        }
        return static_cast<int32_t>(v);
    };
    Qwen4ImageKey k;
    std::memcpy(k.digest.data(), in, k.digest.size());
    k.prompt_pos = take_i32(32, "prompt_pos");
    k.num_tokens = take_i32(36, "num_tokens");
    k.grid_h = take_i32(40, "grid_h");
    k.grid_w = take_i32(44, "grid_w");
    return k;
}

} // namespace slab_snapshot_detail

inline Q4SlabVisionHeader read_q4_slab_vision_header_from_fd(int fd, const std::string& path) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SV1 empty snapshot path");
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open vision snapshot file '" + path + "': " +
                                 std::strerror(EBADF));
    }
    if (::lseek(fd, 0, SEEK_SET) != 0) {
        throw std::runtime_error("Fail-closed: Q4SV1 seek failed on '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        throw std::runtime_error("Fail-closed: Q4SV1 fstat failed: " + std::string(std::strerror(errno)));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kQ4SlabVisionHeaderBytes)) {
        throw std::runtime_error("Fail-closed: Q4SV1 snapshot file is not a regular complete file");
    }
    std::array<uint8_t, kQ4SlabVisionHeaderBytes> hdr{};
    read_all_fd(fd, hdr.data(), hdr.size(), path.c_str());
    if (std::memcmp(hdr.data(), kQ4SlabVisionMagic.data(), kQ4SlabVisionMagic.size()) != 0) {
        throw std::runtime_error("Fail-closed: Q4SV1 bad magic");
    }
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: Q4SV1 " + why + " in '" + path + "'");
    };
    const uint32_t version = get_u32(hdr.data(), 8);
    const uint32_t header_bytes = get_u32(hdr.data(), 12);
    if (version != kQ4SlabVisionVersion) fail("unsupported version " + std::to_string(version));
    if (header_bytes != kQ4SlabVisionHeaderBytes) fail("bad header size " + std::to_string(header_bytes));
    const uint32_t stored_hcrc = get_u32(hdr.data(), 76);
    put_u32(hdr, 76, 0u);
    const uint32_t calc_hcrc = xe_crc32c(hdr.data(), hdr.size(), 0);
    if (stored_hcrc != calc_hcrc) fail("header CRC mismatch");
    const uint64_t payload_bytes = get_u64(hdr.data(), 64);
    if (payload_bytes > (1ULL << 40) ||
        static_cast<uint64_t>(st.st_size) !=
            static_cast<uint64_t>(kQ4SlabVisionHeaderBytes) + payload_bytes) {
        fail("file size does not match header payload size");
    }
    const uint32_t flags = get_u32(hdr.data(), 60);
    if (flags != 1u) fail("invalid header flags");
    if (hdr[55] != 0u) fail("MTP snapshot is not supported");
    if (hdr[81] != 0u) fail("invalid metadata flags (vision snapshots cannot be pinned)");
    if (hdr[82] != 0u || hdr[83] != 0u) fail("non-zero reserved header field");
    for (size_t i = 96; i < hdr.size(); ++i) {
        if (hdr[i] != 0u) fail("non-zero reserved header bytes");
    }
    if (hdr[52] > 1u) fail("invalid GDN dtype");
    auto take_i32 = [&](size_t off, const char* what, bool allow_zero) {
        const uint32_t v = get_u32(hdr.data(), off);
        if (v > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) fail(std::string(what) + " out of range");
        if (!allow_zero && v == 0u) fail(std::string("invalid ") + what);
        return static_cast<int>(v);
    };
    Q4SlabVisionHeader out;
    out.max_seq = take_i32(16, "max_seq", false);
    out.num_layers = take_i32(20, "num_layers", false);
    out.state_layers = take_i32(24, "state_layers", false);
    out.hidden_size = take_i32(28, "hidden_size", false);
    out.head_dim = take_i32(32, "head_dim", false);
    out.num_kv_heads = take_i32(36, "num_kv_heads", false);
    out.vocab_size = take_i32(40, "vocab_size", false);
    out.token_count = take_i32(44, "token_count", false);
    out.snap_len = take_i32(48, "snap_len", false);
    out.logits_count = take_i32(56, "logits_count", false);
    if (out.token_count > 10000000) fail("token_count out of range");
    if (out.snap_len != out.token_count) fail("token/snapshot length mismatch");
    if (out.logits_count != out.vocab_size) fail("token/logits header mismatch");
    out.gdn_state_dtype = hdr[52] == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
    out.kv_k_quant_wire = hdr[53];
    out.kv_v_quant_wire = hdr[54];
    out.has_mtp = false;
    out.prefill_split = 0;
    out.pinned_base = false;
    const uint8_t origin_u8 = hdr[80];
    const uint32_t split_u32 = get_u32(hdr.data(), 84);
    validate_snapshot_metadata(origin_u8, split_u32, false, static_cast<uint32_t>(out.token_count),
                               "Q4SV1 load");
    if (split_u32 != 0u) fail("vision snapshot prefill_split must be 0");
    if (origin_u8 > 1u) fail("invalid origin");
    out.origin = origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial : Q4SlabSnapshotOrigin::PrefillBatched;
    out.image_count = get_u32(hdr.data(), 88);
    out.images_bytes = get_u32(hdr.data(), 92);
    if (out.image_count == 0u || out.image_count > kQ4SlabVisionMaxImages) {
        fail("invalid image_count " + std::to_string(out.image_count));
    }
    if (out.images_bytes != out.image_count * kQ4SlabVisionImageKeyWireBytes) {
        fail("invalid image metadata bytes");
    }
    const uint64_t min_payload = 8ULL + out.images_bytes + 8ULL +
                                 static_cast<uint64_t>(out.token_count) * sizeof(int32_t) + 8ULL +
                                 static_cast<uint64_t>(out.logits_count) * sizeof(float) + 8ULL;
    if (payload_bytes < min_payload) fail("payload too short");
    out.payload_bytes = payload_bytes;
    out.payload_crc = get_u32(hdr.data(), 72);
    out.header_crc = stored_hcrc;
    out.file_bytes = static_cast<uint64_t>(st.st_size);
    return out;
}

inline Q4SlabVisionMeta read_q4_slab_vision_meta_from_fd(int fd, const std::string& path) {
    using namespace slab_snapshot_detail;
    Q4SlabVisionMeta out;
    out.header = read_q4_slab_vision_header_from_fd(fd, path);
    const Q4SlabVisionHeader& hdr = out.header;
    uint64_t remaining = hdr.payload_bytes;
    const auto read_exact = [&](void* dst, size_t n, const char* what) {
        if (n > remaining) {
            throw std::runtime_error(std::string("Fail-closed: Q4SV1 payload overrun reading ") + what + " in '" + path + "'");
        }
        read_all_fd(fd, dst, n, path.c_str());
        remaining -= n;
    };
    uint64_t img_n = 0;
    read_exact(&img_n, sizeof(img_n), "image count");
    if (img_n != static_cast<uint64_t>(hdr.image_count)) {
        throw std::runtime_error("Fail-closed: Q4SV1 payload image count mismatch in '" + path + "'");
    }
    std::vector<uint8_t> img_buf(hdr.images_bytes);
    if (!img_buf.empty()) read_exact(img_buf.data(), img_buf.size(), "image metadata");
    out.images.reserve(hdr.image_count);
    for (uint32_t i = 0; i < hdr.image_count; ++i) {
        out.images.push_back(parse_vision_image_key(img_buf.data() + static_cast<size_t>(i) * kQ4SlabVisionImageKeyWireBytes,
                                                     "Q4SV1 metadata"));
    }
    try {
        validate_snapshot_images(out.images, static_cast<uint32_t>(hdr.token_count), "Q4SV1 metadata");
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(e.what()) + " in '" + path + "'");
    }
    uint64_t tok_n = 0;
    read_exact(&tok_n, sizeof(tok_n), "token count");
    if (tok_n != static_cast<uint64_t>(hdr.token_count)) {
        throw std::runtime_error("Fail-closed: Q4SV1 payload token count mismatch in '" + path + "'");
    }
    out.tokens.resize(static_cast<size_t>(tok_n));
    if (tok_n != 0) {
        read_exact(out.tokens.data(), static_cast<size_t>(tok_n) * sizeof(int32_t), "tokens");
    }
    return out;
}

inline size_t q4_slab_snapshot_vision_file_bytes(const Q4SlabSnapshot& s) {
    using namespace slab_snapshot_detail;
    const auto add = [](size_t& a, size_t b, const char* what) {
        if (a > SIZE_MAX - b) {
            throw std::runtime_error(std::string("Fail-closed: Q4SV1 size overflow (") + what + ")");
        }
        a += b;
    };
    size_t payload = 8;
    add(payload, s.images.size() * kQ4SlabVisionImageKeyWireBytes, "images");
    add(payload, 8, "tokens count");
    add(payload, s.tokens.size() * sizeof(int32_t), "tokens");
    add(payload, 8, "logits count");
    add(payload, s.prefill_logits.size() * sizeof(float), "logits");
    visit_rank_snapshot_payload(s.snap, [&](const void*, size_t n) { add(payload, n, "rank payload"); });
    add(payload, kQ4SlabVisionHeaderBytes, "header");
    return payload;
}

inline void save_q4_slab_snapshot_vision(const std::string& path, const Q4SlabSnapshot& s,
                                         Q4SlabPayloadIdentity* identity_out = nullptr) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SV1 empty snapshot path");
    if (s.tokens.empty() || s.token_count != static_cast<int>(s.tokens.size()) ||
        s.tokens.size() > 10000000u) {
        throw std::runtime_error("Fail-closed: Q4SV1 token count mismatch on save");
    }
    if (s.snap.len != static_cast<int>(s.tokens.size())) {
        throw std::runtime_error("Fail-closed: Q4SV1 snapshot len/token count mismatch on save");
    }
    if (s.snap.has_mtp || s.has_mtp) {
        throw std::runtime_error("Fail-closed: Q4SV1 save does not support MTP state");
    }
    if (static_cast<int>(s.prefill_logits.size()) != s.vocab_size || s.vocab_size <= 0) {
        throw std::runtime_error("Fail-closed: Q4SV1 prefill logits count must equal vocab_size");
    }
    if (static_cast<uint8_t>(s.origin) > 1u) {
        throw std::runtime_error("Fail-closed: Q4SV1 invalid snapshot origin on save");
    }
    if (s.pinned_base) throw std::runtime_error("Fail-closed: Q4SV1 vision snapshot cannot be pinned");
    if (s.prefill_split != 0) throw std::runtime_error("Fail-closed: Q4SV1 vision snapshot prefill_split must be 0");
    if (s.max_seq <= 0 || s.num_layers <= 0 || s.state_layers <= 0 || s.hidden_size <= 0 ||
        s.head_dim <= 0 || s.num_kv_heads <= 0 || s.vocab_size <= 0) {
        throw std::runtime_error("Fail-closed: Q4SV1 invalid snapshot geometry on save");
    }
    if (s.snap.gdn_state_dtype != s.gdn_state_dtype) {
        throw std::runtime_error("Fail-closed: Q4SV1 save rank GDN dtype mismatch");
    }
    validate_snapshot_metadata(static_cast<uint8_t>(s.origin), 0u, false,
                               static_cast<uint32_t>(s.tokens.size()), "Q4SV1 save");
    validate_snapshot_images(s.images, static_cast<uint32_t>(s.tokens.size()), "Q4SV1 save");
    if (s.images.size() > kQ4SlabVisionMaxImages) {
        throw std::runtime_error("Fail-closed: Q4SV1 too many images on save");
    }

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot create vision snapshot file '" + tmp + "': " + std::strerror(errno));
    }
    bool ok = false;
    bool fd_closed = false;
    try {
        std::array<uint8_t, kQ4SlabVisionHeaderBytes> hdr{};
        std::memcpy(hdr.data(), kQ4SlabVisionMagic.data(), kQ4SlabVisionMagic.size());
        put_u32(hdr, 8, kQ4SlabVisionVersion);
        put_u32(hdr, 12, static_cast<uint32_t>(kQ4SlabVisionHeaderBytes));
        put_u32(hdr, 16, static_cast<uint32_t>(s.max_seq));
        put_u32(hdr, 20, static_cast<uint32_t>(s.num_layers));
        put_u32(hdr, 24, static_cast<uint32_t>(s.state_layers));
        put_u32(hdr, 28, static_cast<uint32_t>(s.hidden_size));
        put_u32(hdr, 32, static_cast<uint32_t>(s.head_dim));
        put_u32(hdr, 36, static_cast<uint32_t>(s.num_kv_heads));
        put_u32(hdr, 40, static_cast<uint32_t>(s.vocab_size));
        put_u32(hdr, 44, static_cast<uint32_t>(s.token_count));
        put_u32(hdr, 48, static_cast<uint32_t>(s.snap.len));
        hdr[52] = s.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u;
        hdr[53] = s.kv_k_quant_wire;
        hdr[54] = s.kv_v_quant_wire;
        hdr[55] = 0u;
        put_u32(hdr, 56, static_cast<uint32_t>(s.prefill_logits.size()));
        put_u32(hdr, 60, 1u);
        hdr[80] = static_cast<uint8_t>(s.origin);
        hdr[81] = 0u;
        put_u32(hdr, 84, 0u);
        put_u32(hdr, 88, static_cast<uint32_t>(s.images.size()));
        put_u32(hdr, 92, static_cast<uint32_t>(s.images.size() * kQ4SlabVisionImageKeyWireBytes));
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());

        CrcWriter w{fd, tmp.c_str(), 0, 0};
        emit_u64(w, static_cast<uint64_t>(s.images.size()));
        for (const auto& img : s.images) {
            uint8_t rec[kQ4SlabVisionImageKeyWireBytes];
            serialize_vision_image_key(img, rec);
            w.write(rec, sizeof(rec));
        }
        emit_u64(w, static_cast<uint64_t>(s.tokens.size()));
        w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
        emit_u64(w, static_cast<uint64_t>(s.prefill_logits.size()));
        w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
        visit_rank_snapshot_payload(s.snap, [&](const void* p, size_t n) { w.write(p, n); });
        if (w.bytes > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SV1 snapshot too large");
        if (identity_out) *identity_out = Q4SlabPayloadIdentity{w.bytes, w.crc};
        put_u64(hdr, 64, w.bytes);
        put_u32(hdr, 72, w.crc);
        put_u32(hdr, 76, 0u);
        put_u32(hdr, 76, xe_crc32c(hdr.data(), hdr.size(), 0));
        if (::lseek(fd, 0, SEEK_SET) != 0) {
            throw std::runtime_error("Fail-closed: Q4SV1 seek failed: " + std::string(std::strerror(errno)));
        }
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());
        if (::fsync(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SV1 fsync failed: " + std::string(std::strerror(errno)));
        }
        if (::close(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SV1 close failed: " + std::string(std::strerror(errno)));
        }
        fd_closed = true;
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            throw std::runtime_error("Fail-closed: Q4SV1 rename failed: " + std::string(std::strerror(errno)));
        }
        const std::filesystem::path parent = std::filesystem::path(path).parent_path();
        const std::string dir_path = parent.empty() ? std::string(".") : parent.string();
        const int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd < 0) {
            throw std::runtime_error("Fail-closed: Q4SV1 parent directory open failed for '" + dir_path +
                                     "': " + std::strerror(errno));
        }
        bool dir_ok = false;
        std::string dir_err;
        if (::fsync(dfd) != 0) dir_err = std::strerror(errno);
        else dir_ok = true;
        if (::close(dfd) != 0 && dir_err.empty()) dir_err = std::strerror(errno);
        if (!dir_ok || !dir_err.empty()) {
            throw std::runtime_error("Fail-closed: Q4SV1 parent directory fsync failed for '" + dir_path +
                                     "': " + dir_err);
        }
        ok = true;
    } catch (...) {
        if (!ok) {
            if (!fd_closed) ::close(fd);
            ::unlink(tmp.c_str());
        }
        throw;
    }
}

inline Q4SlabSnapshot load_q4_slab_snapshot_vision_from_fd(int fd, const std::string& path) {
    using namespace slab_snapshot_detail;
    const Q4SlabVisionHeader hdr = read_q4_slab_vision_header_from_fd(fd, path);
    if (::lseek(fd, static_cast<off_t>(kQ4SlabVisionHeaderBytes), SEEK_SET) !=
        static_cast<off_t>(kQ4SlabVisionHeaderBytes)) {
        throw std::runtime_error("Fail-closed: Q4SV1 seek payload failed on '" + path + "': " +
                                 std::strerror(errno));
    }
    CrcReader r{fd, path.c_str(), hdr.payload_bytes, 0, 0};
    const uint64_t img_n = take_u64(r);
    if (img_n != static_cast<uint64_t>(hdr.image_count)) {
        throw std::runtime_error("Fail-closed: Q4SV1 payload image count mismatch");
    }
    std::vector<uint8_t> img_buf(hdr.images_bytes);
    if (!img_buf.empty()) r.read(img_buf.data(), img_buf.size());
    Q4SlabSnapshot out;
    out.images.reserve(hdr.image_count);
    for (uint32_t i = 0; i < hdr.image_count; ++i) {
        out.images.push_back(parse_vision_image_key(
            img_buf.data() + static_cast<size_t>(i) * kQ4SlabVisionImageKeyWireBytes, "Q4SV1 load"));
    }
    validate_snapshot_images(out.images, static_cast<uint32_t>(hdr.token_count), "Q4SV1 load");
    const uint64_t tok_n = take_u64(r);
    if (tok_n != static_cast<uint64_t>(hdr.token_count)) {
        throw std::runtime_error("Fail-closed: Q4SV1 payload token count mismatch");
    }
    out.tokens.resize(static_cast<size_t>(tok_n));
    if (tok_n != 0) r.read(out.tokens.data(), static_cast<size_t>(tok_n) * sizeof(int32_t));
    const uint64_t logits_n = take_u64(r);
    if (logits_n != static_cast<uint64_t>(hdr.logits_count)) {
        throw std::runtime_error("Fail-closed: Q4SV1 payload logits count mismatch");
    }
    out.prefill_logits.resize(static_cast<size_t>(logits_n));
    if (logits_n != 0) r.read(out.prefill_logits.data(), static_cast<size_t>(logits_n) * sizeof(float));

    auto& rk = out.snap;
    rk.len = static_cast<int>(take_u32(r));
    rk.has_mtp = take_u8(r) != 0u;
    const uint8_t payload_gdn_dtype = take_u8(r);
    const uint16_t payload_reserved = take_u16(r);
    if (payload_reserved != 0u) throw std::runtime_error("Fail-closed: Q4SV1 rank payload reserved field non-zero");
    if (payload_gdn_dtype > 1u) throw std::runtime_error("Fail-closed: Q4SV1 rank payload GDN dtype invalid");
    rk.gdn_state_dtype = payload_gdn_dtype == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
    if (rk.gdn_state_dtype != hdr.gdn_state_dtype) {
        throw std::runtime_error("Fail-closed: Q4SV1 header/payload GDN dtype mismatch");
    }
    rk.ple_conv_ring = read_vec(r);
    rk.S_state = read_vvec(r);
    rk.conv_ring = read_vvec(r);
    rk.k_cache = read_vcow(r, "k_cache");
    rk.v_cache = read_vcow(r, "v_cache");
    rk.k_scale = read_vcow(r, "k_scale");
    rk.v_scale = read_vcow(r, "v_scale");
    rk.k_sink = read_vvec(r);
    rk.v_sink = read_vvec(r);
    rk.idx_raw_k_ring = read_vvec(r);
    rk.idx_k_pool = read_vcow(r, "idx_k_pool");
    rk.mtp_k_cache = read_cow(r, "mtp_k_cache");
    rk.mtp_v_cache = read_cow(r, "mtp_v_cache");
    rk.mtp_k_scale = read_cow(r, "mtp_k_scale");
    rk.mtp_v_scale = read_cow(r, "mtp_v_scale");
    rk.mtp_k_sink = read_vec(r);
    rk.mtp_v_sink = read_vec(r);
    rk.mtp_idx_raw_k_ring = read_vec(r);
    rk.mtp_idx_k_pool = read_cow(r, "mtp_idx_k_pool");
    if (r.bytes != hdr.payload_bytes || r.crc != hdr.payload_crc) {
        throw std::runtime_error("Fail-closed: Q4SV1 payload CRC/size mismatch");
    }
    if (rk.len != static_cast<int>(tok_n) || rk.len != hdr.snap_len) {
        throw std::runtime_error("Fail-closed: Q4SV1 rank snapshot length mismatch");
    }
    if (rk.has_mtp) throw std::runtime_error("Fail-closed: Q4SV1 rank snapshot has MTP state");
    if (rk.gdn_state_dtype != hdr.gdn_state_dtype) {
        throw std::runtime_error("Fail-closed: Q4SV1 rank snapshot GDN dtype mismatch");
    }
    out.max_seq = hdr.max_seq;
    out.num_layers = hdr.num_layers;
    out.state_layers = hdr.state_layers;
    out.hidden_size = hdr.hidden_size;
    out.head_dim = hdr.head_dim;
    out.num_kv_heads = hdr.num_kv_heads;
    out.vocab_size = hdr.vocab_size;
    out.gdn_state_dtype = hdr.gdn_state_dtype;
    out.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.has_mtp = false;
    out.token_count = hdr.token_count;
    out.origin = hdr.origin;
    out.prefill_split = 0;
    out.pinned_base = false;
    return out;
}

inline Q4SlabSnapshot load_q4_slab_snapshot_vision(const std::string& path) {
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SV1 empty snapshot path");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open vision snapshot file '" + path + "': " +
                                 std::strerror(errno));
    }
    try {
        auto out = load_q4_slab_snapshot_vision_from_fd(fd, path);
        ::close(fd);
        return out;
    } catch (...) {
        ::close(fd);
        throw;
    }
}

// ---------------------------------------------------------------------------
// Image-keyed vision base+delta chain format (.q4svd, Q4SVD1 v1)
// ---------------------------------------------------------------------------
// A vision delta stores the complete image identity block (same canonical layout as Q4SV1),
// full tokens/prefill logits/non-COW rank state and only the COW blocks with index
// >= shared_full_blocks for the five Q4CowBuf families. The parent must be a committed vision
// snapshot (.q4sv/.q4svd) with identical image metadata, origin, prefill_split and geometry and
// a strict token prefix. Vision deltas are never pinned/system bases. Legacy .q4sv/.q4sl/.q4sld
// bytes are untouched.
inline constexpr size_t kQ4SlabVisionDeltaHeaderBytes = 512;
inline constexpr uint32_t kQ4SlabVisionDeltaVersion = 1;
inline constexpr std::array<uint8_t, 8> kQ4SlabVisionDeltaMagic = {'Q', '4', 'S', 'V', 'D', '1', 0, 0};

struct Q4SlabVisionDeltaHeader {
    int max_seq = 0;
    int num_layers = 0;
    int state_layers = 0;
    int hidden_size = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int vocab_size = 0;
    int token_count = 0;
    int snap_len = 0;
    int logits_count = 0;
    GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
    uint8_t kv_k_quant_wire = 0;
    uint8_t kv_v_quant_wire = 0;
    bool has_mtp = false;
    Q4SlabSnapshotOrigin origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int prefill_split = 0;
    bool pinned_base = false;
    uint32_t image_count = 0;
    uint32_t images_bytes = 0;
    Sha256Digest parent_key{};
    uint32_t parent_token_count = 0;
    Q4SlabSnapshotOrigin parent_origin = Q4SlabSnapshotOrigin::PrefillBatched;
    int parent_prefill_split = 0;
    bool parent_pinned_base = false;
    bool parent_images_equal = false;
    uint32_t shared_full_blocks = 0;
    uint32_t chain_depth = 0;
    uint32_t parent_image_count = 0;
    uint32_t parent_images_bytes = 0;
    uint32_t parent_images_crc = 0;
    uint64_t payload_bytes = 0;
    uint32_t payload_crc = 0;
    uint32_t header_crc = 0;
    uint64_t file_bytes = 0;
};

struct Q4SlabVisionDeltaMeta {
    Q4SlabVisionDeltaHeader header;
    std::vector<Qwen4ImageKey> images;
    std::vector<int32_t> tokens;
};

namespace slab_snapshot_detail {

inline uint32_t vision_snapshot_images_crc(std::span<const Qwen4ImageKey> images) {
    uint32_t crc = 0;
    for (const auto& img : images) {
        uint8_t rec[kQ4SlabVisionImageKeyWireBytes];
        serialize_vision_image_key(img, rec);
        crc = xe_crc32c(rec, sizeof(rec), crc);
    }
    return crc;
}

inline void validate_vision_delta_snapshot_layout(const Q4SlabSnapshot& s, uint32_t shared_full_blocks,
                                                  const std::string& context) {
    validate_delta_snapshot_layout_impl(s, shared_full_blocks, true, context);
}

} // namespace slab_snapshot_detail

inline size_t q4_slab_snapshot_vision_delta_file_bytes(const Q4SlabSnapshot& s,
                                                       uint32_t shared_full_blocks) {
    using namespace slab_snapshot_detail;
    const auto add = [](size_t& a, size_t b, const char* what) {
        if (a > SIZE_MAX - b) {
            throw std::runtime_error(std::string("Fail-closed: Q4SVD1 delta size overflow (") + what + ")");
        }
        a += b;
    };
    size_t payload = 8;
    add(payload, s.images.size() * kQ4SlabVisionImageKeyWireBytes, "images");
    add(payload, 8, "tokens count");
    add(payload, s.tokens.size() * sizeof(int32_t), "tokens");
    add(payload, 8, "logits count");
    add(payload, s.prefill_logits.size() * sizeof(float), "logits");
    visit_delta_rank_snapshot_payload(s.snap, shared_full_blocks, [&](const void*, size_t len) {
        add(payload, len, "rank payload");
    });
    add(payload, kQ4SlabVisionDeltaHeaderBytes, "header");
    return payload;
}

inline void save_q4_slab_snapshot_vision_delta(
        const std::string& path, const Q4SlabSnapshot& s,
        const Q4SlabDeltaParentInfo& parent_info, const std::vector<int32_t>& parent_tokens,
        const std::vector<Qwen4ImageKey>& parent_images,
        Q4SlabPayloadIdentity* identity_out = nullptr) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SVD1 empty vision delta snapshot path");
    validate_vision_delta_snapshot_layout(s, parent_info.shared_full_blocks, "Q4SVD1 save");
    if (s.snap.gdn_state_dtype != s.gdn_state_dtype) {
        throw std::runtime_error("Fail-closed: Q4SVD1 save rank GDN dtype mismatch");
    }
    if (parent_tokens.empty() || parent_tokens.size() >= s.tokens.size()) {
        throw std::runtime_error("Fail-closed: Q4SVD1 parent tokens are not a strict prefix");
    }
    if (parent_tokens.size() != parent_info.parent_token_count) {
        throw std::runtime_error("Fail-closed: Q4SVD1 parent token count mismatch");
    }
    if (std::memcmp(parent_tokens.data(), s.tokens.data(),
                    parent_tokens.size() * sizeof(int32_t)) != 0) {
        throw std::runtime_error("Fail-closed: Q4SVD1 parent tokens are not a strict prefix");
    }
    bool key_nonzero = false;
    for (uint8_t b : parent_info.parent_key) key_nonzero |= (b != 0);
    if (!key_nonzero) throw std::runtime_error("Fail-closed: Q4SVD1 invalid zero parent key");
    if (parent_info.parent_token_count == 0u ||
        parent_info.parent_token_count >= static_cast<uint32_t>(s.tokens.size())) {
        throw std::runtime_error("Fail-closed: Q4SVD1 invalid parent token count");
    }
    if (parent_info.parent_origin != s.origin || parent_info.parent_prefill_split != s.prefill_split) {
        throw std::runtime_error("Fail-closed: Q4SVD1 parent/child metadata incompatible");
    }
    if (parent_info.parent_pinned_base) {
        throw std::runtime_error("Fail-closed: Q4SVD1 vision delta parent cannot be pinned");
    }
    if (parent_info.parent_prefill_split != 0 || s.prefill_split != 0) {
        throw std::runtime_error("Fail-closed: Q4SVD1 vision delta prefill_split must be 0");
    }
    validate_snapshot_metadata(static_cast<uint8_t>(parent_info.parent_origin),
                               static_cast<uint32_t>(parent_info.parent_prefill_split), false,
                               parent_info.parent_token_count, "Q4SVD1 parent");
    const uint32_t canonical_shared =
        std::min(parent_info.parent_token_count / static_cast<uint32_t>(Q4CowBuf::kBlockTokens),
                 static_cast<uint32_t>(s.tokens.size()) / static_cast<uint32_t>(Q4CowBuf::kBlockTokens));
    if (canonical_shared == 0u || parent_info.shared_full_blocks != canonical_shared) {
        throw std::runtime_error("Fail-closed: Q4SVD1 non-canonical shared_full_blocks");
    }
    if (parent_info.chain_depth == 0u || parent_info.chain_depth > static_cast<uint32_t>(kQ4SlabDeltaMaxDepthLimit)) {
        throw std::runtime_error("Fail-closed: Q4SVD1 invalid chain_depth");
    }
    if (parent_images.size() != s.images.size() ||
        !std::equal(parent_images.begin(), parent_images.end(), s.images.begin())) {
        throw std::runtime_error(
            "Fail-closed: Q4SVD1 parent/child image metadata mismatch on save");
    }
    const size_t calc_payload = [&]() -> size_t {
        size_t n = 8;
        n += s.images.size() * kQ4SlabVisionImageKeyWireBytes;
        n += 8;
        n += s.tokens.size() * sizeof(int32_t);
        n += 8;
        n += s.prefill_logits.size() * sizeof(float);
        visit_delta_rank_snapshot_payload(s.snap, parent_info.shared_full_blocks,
                                          [&](const void*, size_t len) {
                                              if (n > SIZE_MAX - len) {
                                                  throw std::runtime_error(
                                                      "Fail-closed: Q4SVD1 delta too large");
                                              }
                                              n += len;
                                          });
        return n;
    }();
    if (calc_payload > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SVD1 snapshot too large");

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot create vision delta snapshot file '" + tmp +
                                 "': " + std::strerror(errno));
    }
    bool ok = false;
    bool fd_closed = false;
    try {
        std::array<uint8_t, kQ4SlabVisionDeltaHeaderBytes> hdr{};
        std::memcpy(hdr.data(), kQ4SlabVisionDeltaMagic.data(), kQ4SlabVisionDeltaMagic.size());
        put_u32(hdr, 8, kQ4SlabVisionDeltaVersion);
        put_u32(hdr, 12, static_cast<uint32_t>(kQ4SlabVisionDeltaHeaderBytes));
        put_u32(hdr, 16, static_cast<uint32_t>(s.max_seq));
        put_u32(hdr, 20, static_cast<uint32_t>(s.num_layers));
        put_u32(hdr, 24, static_cast<uint32_t>(s.state_layers));
        put_u32(hdr, 28, static_cast<uint32_t>(s.hidden_size));
        put_u32(hdr, 32, static_cast<uint32_t>(s.head_dim));
        put_u32(hdr, 36, static_cast<uint32_t>(s.num_kv_heads));
        put_u32(hdr, 40, static_cast<uint32_t>(s.vocab_size));
        put_u32(hdr, 44, static_cast<uint32_t>(s.token_count));
        put_u32(hdr, 48, static_cast<uint32_t>(s.snap.len));
        hdr[52] = s.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u;
        hdr[53] = s.kv_k_quant_wire;
        hdr[54] = s.kv_v_quant_wire;
        hdr[55] = 0u;
        put_u32(hdr, 56, static_cast<uint32_t>(s.prefill_logits.size()));
        put_u32(hdr, 60, 1u);
        hdr[80] = static_cast<uint8_t>(s.origin);
        hdr[81] = 0u;
        put_u32(hdr, 84, 0u);
        put_u32(hdr, 88, static_cast<uint32_t>(s.images.size()));
        put_u32(hdr, 92, static_cast<uint32_t>(s.images.size() * kQ4SlabVisionImageKeyWireBytes));
        std::memcpy(hdr.data() + 96, parent_info.parent_key.data(), parent_info.parent_key.size());
        put_u32(hdr, 128, parent_info.parent_token_count);
        put_u32(hdr, 132, static_cast<uint32_t>(parent_info.parent_prefill_split));
        hdr[136] = static_cast<uint8_t>(parent_info.parent_origin);
        hdr[137] = parent_info.parent_pinned_base ? 1u : 0u;
        hdr[138] = 1u; // parent images must be identical (canonical requirement)
        hdr[139] = 0u;
        put_u32(hdr, 140, parent_info.shared_full_blocks);
        put_u32(hdr, 144, parent_info.chain_depth);
        put_u32(hdr, 148, static_cast<uint32_t>(s.images.size()));
        put_u32(hdr, 152, static_cast<uint32_t>(s.images.size() * kQ4SlabVisionImageKeyWireBytes));
        put_u32(hdr, 156, vision_snapshot_images_crc(s.images));
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());

        CrcWriter w{fd, tmp.c_str(), 0, 0};
        emit_u64(w, static_cast<uint64_t>(s.images.size()));
        for (const auto& img : s.images) {
            uint8_t rec[kQ4SlabVisionImageKeyWireBytes];
            serialize_vision_image_key(img, rec);
            w.write(rec, sizeof(rec));
        }
        emit_u64(w, static_cast<uint64_t>(s.tokens.size()));
        w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
        emit_u64(w, static_cast<uint64_t>(s.prefill_logits.size()));
        w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
        visit_delta_rank_snapshot_payload(s.snap, parent_info.shared_full_blocks,
                                          [&](const void* p, size_t n) { w.write(p, n); });
        if (w.bytes != calc_payload) {
            throw std::runtime_error("Fail-closed: Q4SVD1 delta payload size mismatch during serialization");
        }
        if (identity_out) *identity_out = Q4SlabPayloadIdentity{w.bytes, w.crc};
        put_u64(hdr, 64, w.bytes);
        put_u32(hdr, 72, w.crc);
        put_u32(hdr, 76, 0u);
        put_u32(hdr, 76, xe_crc32c(hdr.data(), hdr.size(), 0));
        if (::lseek(fd, 0, SEEK_SET) != 0) {
            throw std::runtime_error("Fail-closed: Q4SVD1 seek failed: " + std::string(std::strerror(errno)));
        }
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());
        if (::fsync(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SVD1 fsync failed: " + std::string(std::strerror(errno)));
        }
        if (::close(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SVD1 close failed: " + std::string(std::strerror(errno)));
        }
        fd_closed = true;
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            throw std::runtime_error("Fail-closed: Q4SVD1 rename failed: " + std::string(std::strerror(errno)));
        }
        const std::filesystem::path parent = std::filesystem::path(path).parent_path();
        const std::string dir_path = parent.empty() ? std::string(".") : parent.string();
        const int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd < 0) {
            throw std::runtime_error("Fail-closed: Q4SVD1 parent directory open failed for '" + dir_path +
                                     "': " + std::strerror(errno));
        }
        bool dir_ok = false;
        std::string dir_err;
        if (::fsync(dfd) != 0) dir_err = std::strerror(errno);
        else dir_ok = true;
        if (::close(dfd) != 0 && dir_err.empty()) dir_err = std::strerror(errno);
        if (!dir_ok || !dir_err.empty()) {
            throw std::runtime_error("Fail-closed: Q4SVD1 parent directory fsync failed for '" + dir_path +
                                     "': " + dir_err);
        }
        ok = true;
    } catch (...) {
        if (!ok) {
            if (!fd_closed) ::close(fd);
            ::unlink(tmp.c_str());
        }
        throw;
    }
}

inline Q4SlabVisionDeltaHeader read_q4_slab_vision_delta_header_from_fd(int fd, const std::string& path) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SVD1 empty snapshot path");
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open vision delta snapshot file '" + path + "': " +
                                 std::strerror(EBADF));
    }
    if (::lseek(fd, 0, SEEK_SET) != 0) {
        throw std::runtime_error("Fail-closed: Q4SVD1 seek failed on '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        throw std::runtime_error("Fail-closed: Q4SVD1 fstat failed: " + std::string(std::strerror(errno)));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kQ4SlabVisionDeltaHeaderBytes)) {
        throw std::runtime_error("Fail-closed: Q4SVD1 snapshot file is not a regular complete file");
    }
    std::array<uint8_t, kQ4SlabVisionDeltaHeaderBytes> hdr{};
    read_all_fd(fd, hdr.data(), hdr.size(), path.c_str());
    if (std::memcmp(hdr.data(), kQ4SlabVisionDeltaMagic.data(), kQ4SlabVisionDeltaMagic.size()) != 0) {
        throw std::runtime_error("Fail-closed: Q4SVD1 bad magic");
    }
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: Q4SVD1 " + why + " in '" + path + "'");
    };
    const uint32_t version = get_u32(hdr.data(), 8);
    const uint32_t header_bytes = get_u32(hdr.data(), 12);
    if (version != kQ4SlabVisionDeltaVersion) fail("unsupported version " + std::to_string(version));
    if (header_bytes != kQ4SlabVisionDeltaHeaderBytes) fail("bad header size " + std::to_string(header_bytes));
    const uint32_t stored_hcrc = get_u32(hdr.data(), 76);
    put_u32(hdr, 76, 0u);
    const uint32_t calc_hcrc = xe_crc32c(hdr.data(), hdr.size(), 0);
    if (stored_hcrc != calc_hcrc) fail("header CRC mismatch");
    const uint64_t payload_bytes = get_u64(hdr.data(), 64);
    if (payload_bytes > (1ULL << 40) ||
        static_cast<uint64_t>(st.st_size) !=
            static_cast<uint64_t>(kQ4SlabVisionDeltaHeaderBytes) + payload_bytes) {
        fail("file size does not match header payload size");
    }
    const uint32_t flags = get_u32(hdr.data(), 60);
    if (flags != 1u) fail("invalid header flags");
    if (hdr[55] != 0u) fail("MTP snapshot is not supported");
    if (hdr[81] != 0u) fail("invalid metadata flags (vision snapshots cannot be pinned)");
    if (hdr[82] != 0u || hdr[83] != 0u) fail("non-zero reserved header field");
    if (hdr[139] != 0u) fail("non-zero reserved header field");
    if (hdr[137] != 0u) fail("vision delta parent cannot be pinned");
    if (hdr[138] != 1u) fail("parent images equality flag must be 1");
    for (size_t i = 160; i < hdr.size(); ++i) {
        if (hdr[i] != 0u) fail("non-zero reserved header bytes");
    }
    if (hdr[52] > 1u) fail("invalid GDN dtype");
    auto take_i32 = [&](size_t off, const char* what, bool allow_zero) {
        const uint32_t v = get_u32(hdr.data(), off);
        if (v > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) fail(std::string(what) + " out of range");
        if (!allow_zero && v == 0u) fail(std::string("invalid ") + what);
        return static_cast<int>(v);
    };
    Q4SlabVisionDeltaHeader out;
    out.max_seq = take_i32(16, "max_seq", false);
    out.num_layers = take_i32(20, "num_layers", false);
    out.state_layers = take_i32(24, "state_layers", false);
    out.hidden_size = take_i32(28, "hidden_size", false);
    out.head_dim = take_i32(32, "head_dim", false);
    out.num_kv_heads = take_i32(36, "num_kv_heads", false);
    out.vocab_size = take_i32(40, "vocab_size", false);
    out.token_count = take_i32(44, "token_count", false);
    out.snap_len = take_i32(48, "snap_len", false);
    out.logits_count = take_i32(56, "logits_count", false);
    if (out.token_count > 10000000) fail("token_count out of range");
    if (out.snap_len != out.token_count) fail("token/snapshot length mismatch");
    if (out.logits_count != out.vocab_size) fail("token/logits header mismatch");
    out.gdn_state_dtype = hdr[52] == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
    out.kv_k_quant_wire = hdr[53];
    out.kv_v_quant_wire = hdr[54];
    out.has_mtp = false;
    out.prefill_split = 0;
    out.pinned_base = false;
    const uint8_t origin_u8 = hdr[80];
    const uint32_t split_u32 = get_u32(hdr.data(), 84);
    validate_snapshot_metadata(origin_u8, split_u32, false, static_cast<uint32_t>(out.token_count),
                               "Q4SVD1 load");
    if (split_u32 != 0u) fail("vision snapshot prefill_split must be 0");
    if (origin_u8 > 1u) fail("invalid origin");
    out.origin = origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial : Q4SlabSnapshotOrigin::PrefillBatched;
    out.image_count = get_u32(hdr.data(), 88);
    out.images_bytes = get_u32(hdr.data(), 92);
    if (out.image_count == 0u || out.image_count > kQ4SlabVisionMaxImages) {
        fail("invalid image_count " + std::to_string(out.image_count));
    }
    if (out.images_bytes != out.image_count * kQ4SlabVisionImageKeyWireBytes) {
        fail("invalid image metadata bytes");
    }
    std::memcpy(out.parent_key.data(), hdr.data() + 96, out.parent_key.size());
    bool parent_key_nonzero = false;
    for (uint8_t b : out.parent_key) parent_key_nonzero |= (b != 0);
    if (!parent_key_nonzero) fail("invalid zero parent key");
    out.parent_token_count = get_u32(hdr.data(), 128);
    if (out.parent_token_count == 0u || out.parent_token_count >= static_cast<uint32_t>(out.token_count)) {
        fail("invalid parent token count");
    }
    const uint32_t parent_split_u32 = get_u32(hdr.data(), 132);
    const uint8_t parent_origin_u8 = hdr[136];
    if (parent_origin_u8 > 1u) fail("invalid parent origin");
    if (parent_split_u32 != 0u) fail("vision delta parent prefill_split must be 0");
    if (parent_origin_u8 != origin_u8) fail("parent/child origin mismatch");
    out.parent_origin = parent_origin_u8 == 1u ? Q4SlabSnapshotOrigin::SlabSerial
                                               : Q4SlabSnapshotOrigin::PrefillBatched;
    out.parent_prefill_split = static_cast<int>(parent_split_u32);
    out.parent_pinned_base = hdr[137] != 0u;
    out.parent_images_equal = hdr[138] == 1u;
    out.shared_full_blocks = get_u32(hdr.data(), 140);
    out.chain_depth = get_u32(hdr.data(), 144);
    out.parent_image_count = get_u32(hdr.data(), 148);
    out.parent_images_bytes = get_u32(hdr.data(), 152);
    out.parent_images_crc = get_u32(hdr.data(), 156);
    if (out.parent_image_count != out.image_count || out.parent_images_bytes != out.images_bytes) {
        fail("parent image metadata mismatch");
    }
    const uint32_t canonical_shared =
        std::min(out.parent_token_count / static_cast<uint32_t>(Q4CowBuf::kBlockTokens),
                 static_cast<uint32_t>(out.token_count) / static_cast<uint32_t>(Q4CowBuf::kBlockTokens));
    if (canonical_shared == 0u || out.shared_full_blocks != canonical_shared) {
        fail("non-canonical shared_full_blocks");
    }
    const uint32_t nblocks = (static_cast<uint32_t>(out.token_count) +
                              static_cast<uint32_t>(Q4CowBuf::kBlockTokens) - 1u) /
                             static_cast<uint32_t>(Q4CowBuf::kBlockTokens);
    if (out.shared_full_blocks >= nblocks) fail("shared_full_blocks out of range");
    if (out.chain_depth == 0u || out.chain_depth > static_cast<uint32_t>(kQ4SlabDeltaMaxDepthLimit)) {
        fail("invalid chain_depth");
    }
    const uint64_t min_payload = 8ULL + out.images_bytes + 8ULL +
                                 static_cast<uint64_t>(out.token_count) * sizeof(int32_t) + 8ULL +
                                 static_cast<uint64_t>(out.logits_count) * sizeof(float) + 8ULL;
    if (payload_bytes < min_payload) fail("payload too short");
    out.payload_bytes = payload_bytes;
    out.payload_crc = get_u32(hdr.data(), 72);
    out.header_crc = stored_hcrc;
    out.file_bytes = static_cast<uint64_t>(st.st_size);
    return out;
}

inline Q4SlabVisionDeltaMeta read_q4_slab_vision_delta_meta_from_fd(int fd, const std::string& path) {
    using namespace slab_snapshot_detail;
    Q4SlabVisionDeltaMeta out;
    out.header = read_q4_slab_vision_delta_header_from_fd(fd, path);
    const Q4SlabVisionDeltaHeader& hdr = out.header;
    uint64_t remaining = hdr.payload_bytes;
    const auto read_exact = [&](void* dst, size_t n, const char* what) {
        if (n > remaining) {
            throw std::runtime_error(std::string("Fail-closed: Q4SVD1 payload overrun reading ") + what +
                                     " in '" + path + "'");
        }
        read_all_fd(fd, dst, n, path.c_str());
        remaining -= n;
    };
    uint64_t img_n = 0;
    read_exact(&img_n, sizeof(img_n), "image count");
    if (img_n != static_cast<uint64_t>(hdr.image_count)) {
        throw std::runtime_error("Fail-closed: Q4SVD1 payload image count mismatch in '" + path + "'");
    }
    std::vector<uint8_t> img_buf(hdr.images_bytes);
    if (!img_buf.empty()) read_exact(img_buf.data(), img_buf.size(), "image metadata");
    out.images.reserve(hdr.image_count);
    for (uint32_t i = 0; i < hdr.image_count; ++i) {
        out.images.push_back(parse_vision_image_key(
            img_buf.data() + static_cast<size_t>(i) * kQ4SlabVisionImageKeyWireBytes,
            "Q4SVD1 metadata"));
    }
    try {
        validate_snapshot_images(out.images, static_cast<uint32_t>(hdr.token_count), "Q4SVD1 metadata");
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(e.what()) + " in '" + path + "'");
    }
    if (vision_snapshot_images_crc(out.images) != hdr.parent_images_crc) {
        throw std::runtime_error("Fail-closed: Q4SVD1 image metadata CRC mismatch in '" + path + "'");
    }
    uint64_t tok_n = 0;
    read_exact(&tok_n, sizeof(tok_n), "token count");
    if (tok_n != static_cast<uint64_t>(hdr.token_count)) {
        throw std::runtime_error("Fail-closed: Q4SVD1 payload token count mismatch in '" + path + "'");
    }
    out.tokens.resize(static_cast<size_t>(tok_n));
    if (tok_n != 0) {
        read_exact(out.tokens.data(), static_cast<size_t>(tok_n) * sizeof(int32_t), "tokens");
    }
    return out;
}

inline Q4SlabSnapshot load_q4_slab_snapshot_vision_delta_from_fd(
        int fd, const std::string& path, const Q4SlabSnapshot& parent) {
    using namespace slab_snapshot_detail;
    const Q4SlabVisionDeltaHeader hdr = read_q4_slab_vision_delta_header_from_fd(fd, path);
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Fail-closed: Q4SVD1 parent incompatible (" + why + ")");
    };
    if (parent.tokens.empty() || parent.tokens.size() != hdr.parent_token_count ||
        parent.tokens.size() >= static_cast<size_t>(hdr.token_count)) {
        fail("parent token count");
    }
    if (parent.token_count != static_cast<int>(parent.tokens.size()) ||
        parent.snap.len != static_cast<int>(parent.tokens.size())) {
        fail("parent length fields");
    }
    if (parent.origin != hdr.parent_origin || parent.prefill_split != hdr.parent_prefill_split ||
        parent.pinned_base != hdr.parent_pinned_base) {
        fail("origin/split/pinned");
    }
    if (parent.images.empty() || parent.images.size() != hdr.image_count ||
        parent.images.size() != hdr.parent_image_count) {
        fail("parent image count");
    }
    if (hdr.images_bytes != parent.images.size() * kQ4SlabVisionImageKeyWireBytes ||
        hdr.parent_images_bytes != hdr.images_bytes) {
        fail("parent image bytes");
    }
    try {
        validate_snapshot_images(parent.images, static_cast<uint32_t>(parent.tokens.size()),
                                 "Q4SVD1 parent");
    } catch (const std::exception& e) {
        fail(std::string("parent image metadata: ") + e.what());
    }
    if (vision_snapshot_images_crc(parent.images) != hdr.parent_images_crc) {
        fail("parent image metadata CRC mismatch");
    }
    if (parent.max_seq != hdr.max_seq || parent.num_layers != hdr.num_layers ||
        parent.state_layers != hdr.state_layers || parent.hidden_size != hdr.hidden_size ||
        parent.head_dim != hdr.head_dim || parent.num_kv_heads != hdr.num_kv_heads ||
        parent.vocab_size != hdr.vocab_size || parent.gdn_state_dtype != hdr.gdn_state_dtype ||
        parent.snap.gdn_state_dtype != hdr.gdn_state_dtype ||
        parent.kv_k_quant_wire != hdr.kv_k_quant_wire ||
        parent.kv_v_quant_wire != hdr.kv_v_quant_wire || parent.has_mtp || parent.snap.has_mtp) {
        fail("geometry/quant/MTP");
    }
    if (static_cast<int>(parent.snap.k_cache.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.v_cache.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.k_scale.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.v_scale.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.idx_k_pool.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.S_state.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.conv_ring.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.k_sink.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.v_sink.size()) != hdr.state_layers ||
        static_cast<int>(parent.snap.idx_raw_k_ring.size()) != hdr.state_layers) {
        fail("parent layer count");
    }
    const auto check_parent_cow = [&](const Q4CowBuf& cb, const char* what) {
        size_t sum = 0;
        for (const auto& blk : cb.blocks) {
            if (!blk) fail(std::string("null parent COW block ") + what);
            if (sum > SIZE_MAX - blk->size()) fail(std::string("parent COW size overflow ") + what);
            sum += blk->size();
        }
        if (sum != cb.total_bytes) fail(std::string("parent COW total mismatch ") + what);
        if (cb.total_bytes != 0 && cb.block_bytes == 0 && cb.blocks.size() > 1) {
            fail(std::string("parent COW block_bytes invalid ") + what);
        }
    };
    for (const auto& cb : parent.snap.k_cache) check_parent_cow(cb, "k_cache");
    for (const auto& cb : parent.snap.v_cache) check_parent_cow(cb, "v_cache");
    for (const auto& cb : parent.snap.k_scale) check_parent_cow(cb, "k_scale");
    for (const auto& cb : parent.snap.v_scale) check_parent_cow(cb, "v_scale");
    for (const auto& cb : parent.snap.idx_k_pool) check_parent_cow(cb, "idx_k_pool");

    if (::lseek(fd, static_cast<off_t>(kQ4SlabVisionDeltaHeaderBytes), SEEK_SET) !=
        static_cast<off_t>(kQ4SlabVisionDeltaHeaderBytes)) {
        throw std::runtime_error("Fail-closed: Q4SVD1 seek payload failed on '" + path + "': " +
                                 std::strerror(errno));
    }
    CrcReader r{fd, path.c_str(), hdr.payload_bytes, 0, 0};
    const uint64_t img_n = take_u64(r);
    if (img_n != static_cast<uint64_t>(hdr.image_count)) {
        throw std::runtime_error("Fail-closed: Q4SVD1 payload image count mismatch");
    }
    std::vector<uint8_t> img_buf(hdr.images_bytes);
    if (!img_buf.empty()) r.read(img_buf.data(), img_buf.size());
    Q4SlabSnapshot out;
    out.images.reserve(hdr.image_count);
    for (uint32_t i = 0; i < hdr.image_count; ++i) {
        out.images.push_back(parse_vision_image_key(
            img_buf.data() + static_cast<size_t>(i) * kQ4SlabVisionImageKeyWireBytes, "Q4SVD1 load"));
    }
    validate_snapshot_images(out.images, static_cast<uint32_t>(hdr.token_count), "Q4SVD1 load");
    if (out.images.size() != parent.images.size() ||
        !std::equal(out.images.begin(), out.images.end(), parent.images.begin())) {
        fail("parent/child image metadata mismatch");
    }
    const uint64_t tok_n = take_u64(r);
    if (tok_n != static_cast<uint64_t>(hdr.token_count)) {
        throw std::runtime_error("Fail-closed: Q4SVD1 payload token count mismatch");
    }
    out.tokens.resize(static_cast<size_t>(tok_n));
    if (tok_n != 0) r.read(out.tokens.data(), static_cast<size_t>(tok_n) * sizeof(int32_t));
    if (std::memcmp(parent.tokens.data(), out.tokens.data(),
                    parent.tokens.size() * sizeof(int32_t)) != 0) {
        fail("tokens are not a strict prefix");
    }
    const uint64_t logits_n = take_u64(r);
    if (logits_n != static_cast<uint64_t>(hdr.logits_count)) {
        throw std::runtime_error("Fail-closed: Q4SVD1 payload logits count mismatch");
    }
    out.prefill_logits.resize(static_cast<size_t>(logits_n));
    if (logits_n != 0) r.read(out.prefill_logits.data(), static_cast<size_t>(logits_n) * sizeof(float));

    auto& rk = out.snap;
    rk.len = static_cast<int>(take_u32(r));
    rk.has_mtp = take_u8(r) != 0u;
    const uint8_t payload_gdn_dtype = take_u8(r);
    const uint16_t payload_reserved = take_u16(r);
    if (payload_reserved != 0u) {
        throw std::runtime_error("Fail-closed: Q4SVD1 rank payload reserved field non-zero");
    }
    if (payload_gdn_dtype > 1u) {
        throw std::runtime_error("Fail-closed: Q4SVD1 rank payload GDN dtype invalid");
    }
    rk.gdn_state_dtype = payload_gdn_dtype == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
    if (rk.gdn_state_dtype != hdr.gdn_state_dtype) {
        throw std::runtime_error("Fail-closed: Q4SVD1 header/payload GDN dtype mismatch");
    }
    if (rk.len != static_cast<int>(tok_n) || rk.has_mtp) {
        throw std::runtime_error("Fail-closed: Q4SVD1 rank length/MTP mismatch");
    }
    rk.ple_conv_ring = read_vec(r);
    rk.S_state = read_vvec(r);
    rk.conv_ring = read_vvec(r);
    if (static_cast<int>(rk.S_state.size()) != hdr.state_layers ||
        static_cast<int>(rk.conv_ring.size()) != hdr.state_layers) {
        throw std::runtime_error("Fail-closed: Q4SVD1 non-COW state layer count mismatch");
    }
    rk.k_cache = read_delta_vcow(r, parent.snap.k_cache, hdr.shared_full_blocks,
                                 static_cast<uint32_t>(tok_n), hdr.state_layers, "k_cache", "Q4SVD1");
    rk.v_cache = read_delta_vcow(r, parent.snap.v_cache, hdr.shared_full_blocks,
                                 static_cast<uint32_t>(tok_n), hdr.state_layers, "v_cache", "Q4SVD1");
    rk.k_scale = read_delta_vcow(r, parent.snap.k_scale, hdr.shared_full_blocks,
                                 static_cast<uint32_t>(tok_n), hdr.state_layers, "k_scale", "Q4SVD1");
    rk.v_scale = read_delta_vcow(r, parent.snap.v_scale, hdr.shared_full_blocks,
                                 static_cast<uint32_t>(tok_n), hdr.state_layers, "v_scale", "Q4SVD1");
    rk.k_sink = read_vvec(r);
    rk.v_sink = read_vvec(r);
    rk.idx_raw_k_ring = read_vvec(r);
    if (static_cast<int>(rk.k_sink.size()) != hdr.state_layers ||
        static_cast<int>(rk.v_sink.size()) != hdr.state_layers ||
        static_cast<int>(rk.idx_raw_k_ring.size()) != hdr.state_layers) {
        throw std::runtime_error("Fail-closed: Q4SVD1 non-COW layer vector count mismatch");
    }
    rk.idx_k_pool = read_delta_vcow(r, parent.snap.idx_k_pool, hdr.shared_full_blocks,
                                    static_cast<uint32_t>(tok_n), hdr.state_layers, "idx_k_pool", "Q4SVD1");
    if (r.bytes != hdr.payload_bytes || r.crc != hdr.payload_crc) {
        throw std::runtime_error("Fail-closed: Q4SVD1 payload CRC/size mismatch");
    }
    out.max_seq = hdr.max_seq;
    out.num_layers = hdr.num_layers;
    out.state_layers = hdr.state_layers;
    out.hidden_size = hdr.hidden_size;
    out.head_dim = hdr.head_dim;
    out.num_kv_heads = hdr.num_kv_heads;
    out.vocab_size = hdr.vocab_size;
    out.gdn_state_dtype = hdr.gdn_state_dtype;
    out.kv_k_quant_wire = hdr.kv_k_quant_wire;
    out.kv_v_quant_wire = hdr.kv_v_quant_wire;
    out.has_mtp = false;
    out.token_count = hdr.token_count;
    out.origin = hdr.origin;
    out.prefill_split = 0;
    out.pinned_base = false;
    return out;
}

inline Q4SlabSnapshot load_q4_slab_snapshot_vision_delta(const std::string& path,
                                                         const Q4SlabSnapshot& parent) {
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SVD1 empty vision delta snapshot path");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open vision delta snapshot file '" + path + "': " +
                                 std::strerror(errno));
    }
    try {
        auto out = load_q4_slab_snapshot_vision_delta_from_fd(fd, path, parent);
        ::close(fd);
        return out;
    } catch (...) {
        ::close(fd);
        throw;
    }
}

} // namespace xe2
