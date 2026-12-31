// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-only disk load and startup payload preload helpers for Q4SlabSnapshotCache.
// Included by qwen4_slab_snapshot_cache.hpp after qwen4_slab_cache_disk.hpp.

#include "qwen4_slab_cache_disk.hpp"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

class Q4SlabSnapshotCache;

namespace slab_snapshot_cache_detail {

// Strict regular-file identity (dev/ino/size/mtime ns) plus exact header-byte verification used by
// startup preload to promote a validated payload only while the on-disk file is unchanged.
struct Q4SlabFileIdentity {
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint64_t size = 0;
    int64_t mtime_ns = 0;
    bool operator==(const Q4SlabFileIdentity&) const = default;
};

inline Q4SlabFileIdentity file_identity_from_stat(const struct stat& st) {
    Q4SlabFileIdentity out;
    out.dev = static_cast<uint64_t>(st.st_dev);
    out.ino = static_cast<uint64_t>(st.st_ino);
    out.size = static_cast<uint64_t>(st.st_size);
#if defined(_WIN32)
    out.mtime_ns = static_cast<int64_t>(st.st_mtime) * 1000000000LL;
#else
    out.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                   static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    return out;
}

inline bool stat_regular_file_identity(const std::string& path, Q4SlabFileIdentity* out,
                                       std::string* why = nullptr) {
    if (why) why->clear();
    if (out == nullptr) {
        if (why) *why = "null identity output";
        return false;
    }
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(path, ec);
    if (ec || !std::filesystem::exists(status)) {
        if (why) *why = "missing or unreadable";
        return false;
    }
    if (std::filesystem::is_symlink(status)) {
        if (why) *why = "symlink not allowed";
        return false;
    }
    if (!std::filesystem::is_regular_file(status)) {
        if (why) *why = "not a regular file";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        if (why) *why = std::strerror(errno);
        return false;
    }
    struct stat st{};
    const int rc = ::fstat(fd, &st);
    const int saved_errno = errno;
    ::close(fd);
    if (rc != 0) {
        if (why) *why = std::strerror(saved_errno);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        if (why) *why = "not a regular file";
        return false;
    }
    *out = file_identity_from_stat(st);
    return true;
}

inline bool open_regular_file_nofollow(const std::string& path, int* fd_out,
                                       Q4SlabFileIdentity* ident, std::string* why = nullptr) {
    if (fd_out == nullptr || ident == nullptr) {
        if (why) *why = "null open output";
        return false;
    }
    Q4SlabFileIdentity expected;
    if (!stat_regular_file_identity(path, &expected, why)) return false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        if (why) *why = std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        if (why) *why = std::strerror(errno);
        ::close(fd);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        if (why) *why = "not a regular file";
        ::close(fd);
        return false;
    }
    const Q4SlabFileIdentity now = file_identity_from_stat(st);
    if (!(now == expected)) {
        if (why) *why = "file identity changed";
        ::close(fd);
        return false;
    }
    *fd_out = fd;
    *ident = now;
    return true;
}

inline bool read_fd_identity_header(int fd, size_t header_bytes, std::vector<uint8_t>* header,
                                    Q4SlabFileIdentity* ident, std::string* why = nullptr) {
    if (fd < 0 || header == nullptr || ident == nullptr || header_bytes == 0) {
        if (why) *why = "invalid header read arguments";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        if (why) *why = std::strerror(errno);
        return false;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(header_bytes)) {
        if (why) *why = "not a regular complete file";
        return false;
    }
    *ident = file_identity_from_stat(st);
    if (::lseek(fd, 0, SEEK_SET) != 0) {
        if (why) *why = std::strerror(errno);
        return false;
    }
    header->assign(header_bytes, 0);
    size_t got = 0;
    while (got < header_bytes) {
        const ssize_t r = ::read(fd, header->data() + got, header_bytes - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (why) *why = std::strerror(errno);
            return false;
        }
        if (r == 0) break;
        got += static_cast<size_t>(r);
    }
    if (got != header_bytes) {
        if (why) *why = "short header";
        return false;
    }
    return true;
}

inline bool verify_file_identity_and_header(const std::string& path,
                                            const Q4SlabFileIdentity& expected_ident,
                                            const std::vector<uint8_t>& expected_header,
                                            std::string* why = nullptr) {
    if (expected_header.empty()) {
        if (why) *why = "empty expected header";
        return false;
    }
    int fd = -1;
    Q4SlabFileIdentity now;
    if (!open_regular_file_nofollow(path, &fd, &now, why)) return false;
    if (!(now == expected_ident)) {
        ::close(fd);
        if (why) *why = "file identity changed";
        return false;
    }
    std::vector<uint8_t> hdr;
    Q4SlabFileIdentity hdr_ident;
    const bool ok = read_fd_identity_header(fd, expected_header.size(), &hdr, &hdr_ident, why);
    ::close(fd);
    if (!ok) return false;
    if (!(hdr_ident == expected_ident)) {
        if (why) *why = "file identity changed";
        return false;
    }
    if (hdr != expected_header) {
        if (why) *why = "header changed";
        return false;
    }
    return true;
}

inline std::shared_ptr<Q4SlabSnapshot> load_full_node(const DeltaChainNode& n,
                                                      const std::vector<int32_t>* expected_tokens);
inline std::shared_ptr<Q4SlabSnapshot> load_delta_node(const DeltaChainNode& n,
                                                       const std::shared_ptr<Q4SlabSnapshot>& parent,
                                                       const std::vector<int32_t>* expected_tokens);
inline std::shared_ptr<Q4SlabSnapshot> load_vision_delta_node(
    const DeltaChainNode& n, const std::shared_ptr<Q4SlabSnapshot>& parent,
    const std::vector<int32_t>* expected_tokens);

struct PreloadChainNode {
    DeltaChainNode node;
    Q4SlabFileIdentity ident;
};

struct PreloadJob {
    DiskLoadInfo info;
    std::string path;
    std::vector<PreloadChainNode> chain; // [0] = target, back() = full root
};

struct PreloadedNodeCheck {
    DeltaChainNode node; // descriptor metadata, fd == -1, path absolute
    Q4SlabFileIdentity ident;
    std::vector<uint8_t> header; // exact Q4SL/Q4SLD/Q4SV/Q4SVD header bytes
};

struct PreloadedPayloadMeta {
    DiskLoadInfo info;
    std::vector<PreloadedNodeCheck> checks; // [0] = target, back() = full root
};

struct PreloadResult {
    std::shared_ptr<Q4SlabSnapshot> snap;
    std::vector<PreloadedNodeCheck> checks;
};

inline size_t preload_header_bytes(DiskLayout layout) {
    switch (layout) {
        case DiskLayout::Full: return kQ4SlabSnapshotHeaderBytes;
        case DiskLayout::Delta: return kQ4SlabDeltaHeaderBytes;
        case DiskLayout::Vision: return kQ4SlabVisionHeaderBytes;
        case DiskLayout::VisionDelta: return kQ4SlabVisionDeltaHeaderBytes;
    }
    throw std::runtime_error("Fail-closed: slab snapshot cache preload unknown disk layout");
}

inline bool delta_node_metadata_equal(const DeltaChainNode& a, const DeltaChainNode& b) {
    return a.key_hex == b.key_hex && a.filename == b.filename && a.path == b.path &&
           a.token_count == b.token_count && snapshot_images_equal(a.images, b.images) &&
           a.origin == b.origin && a.prefill_split == b.prefill_split &&
           a.pinned_base == b.pinned_base && a.file_bytes == b.file_bytes &&
           a.layout == b.layout && a.parent_key == b.parent_key &&
           a.parent_token_count == b.parent_token_count && a.parent_origin == b.parent_origin &&
           a.parent_prefill_split == b.parent_prefill_split &&
           a.parent_pinned_base == b.parent_pinned_base &&
           a.shared_full_blocks == b.shared_full_blocks && a.chain_depth == b.chain_depth &&
           a.geom == b.geom;
}

inline PreloadResult load_preloaded_from_disk(const PreloadJob& job) {
    if (job.chain.empty()) {
        throw std::runtime_error("Fail-closed: slab snapshot cache preload job has empty chain");
    }
    std::vector<DeltaChainNode> chain;
    std::vector<PreloadedNodeCheck> checks;
    auto close_fds = [&]() {
        for (auto& n : chain) {
            if (n.fd >= 0) {
                ::close(n.fd);
                n.fd = -1;
            }
        }
    };
    try {
        for (const auto& spec : job.chain) {
            std::string why;
            int fd = -1;
            Q4SlabFileIdentity opened_ident;
            if (!open_regular_file_nofollow(spec.node.path, &fd, &opened_ident, &why)) {
                throw std::runtime_error("Fail-closed: slab snapshot cache preload cannot open '" +
                                         spec.node.path + "': " + why);
            }
            if (!(opened_ident == spec.ident)) {
                ::close(fd);
                throw std::runtime_error("Fail-closed: slab snapshot cache preload file identity changed in '" +
                                         spec.node.path + "'");
            }
            std::vector<uint8_t> header;
            Q4SlabFileIdentity hdr_ident;
            if (!read_fd_identity_header(fd, preload_header_bytes(spec.node.layout), &header,
                                         &hdr_ident, &why)) {
                ::close(fd);
                throw std::runtime_error("Fail-closed: slab snapshot cache preload header read failed in '" +
                                         spec.node.path + "': " + why);
            }
            if (!(hdr_ident == spec.ident)) {
                ::close(fd);
                throw std::runtime_error("Fail-closed: slab snapshot cache preload file identity changed in '" +
                                         spec.node.path + "'");
            }
            DeltaChainNode node = spec.node;
            node.fd = fd;
            PreloadedNodeCheck chk;
            chk.node = spec.node;
            chk.node.fd = -1;
            chk.ident = hdr_ident;
            chk.header = std::move(header);
            checks.push_back(std::move(chk));
            chain.push_back(std::move(node));
        }
        const DiskLoadInfo& info = job.info;
        const bool vision_target = info.layout == DiskLayout::VisionDelta;
        const bool vision_root_target = disk_layout_is_vision(info.layout);
        std::shared_ptr<Q4SlabSnapshot> base;
        if (chain.size() == 1) {
            const DeltaChainNode& root = chain[0];
            if (root.layout != DiskLayout::Full && root.layout != DiskLayout::Vision) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache preload delta chain has no full root");
            }
            if (disk_layout_is_vision(root.layout) != vision_root_target) {
                throw std::runtime_error("Fail-closed: slab snapshot cache preload mixed vision chain");
            }
            base = load_full_node(root, &info.tokens);
        } else {
            const DeltaChainNode& root = chain.back();
            if (vision_target) {
                if (root.layout != DiskLayout::Vision) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache preload vision delta has no vision root");
                }
            } else if (root.layout != DiskLayout::Full) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache preload delta chain has no full root");
            }
            base = load_full_node(root, nullptr);
            for (int i = static_cast<int>(chain.size()) - 2; i >= 0; --i) {
                const DeltaChainNode& node = chain[static_cast<size_t>(i)];
                const std::vector<int32_t>* expected = (i == 0) ? &info.tokens : nullptr;
                if (vision_target) {
                    if (node.layout != DiskLayout::VisionDelta) {
                        throw std::runtime_error(
                            "Fail-closed: slab snapshot cache preload mixed vision chain node");
                    }
                    base = load_vision_delta_node(node, base, expected);
                } else {
                    if (node.layout != DiskLayout::Delta) {
                        throw std::runtime_error(
                            "Fail-closed: slab snapshot cache preload mixed delta chain node");
                    }
                    base = load_delta_node(node, base, expected);
                }
            }
        }
        q4_slab_snapshot_cache_validate(*base);
        if (base->tokens != info.tokens) {
            throw std::runtime_error("Fail-closed: slab snapshot cache preload token metadata mismatch");
        }
        if (base->origin != info.origin || base->prefill_split != info.prefill_split ||
            base->pinned_base != info.pinned_base) {
            throw std::runtime_error("Fail-closed: slab snapshot cache preload metadata mismatch");
        }
        if (!snapshot_images_equal(base->images, info.images)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache preload image metadata mismatch");
        }
        if (snapshot_cache_key_hex_for_snapshot(*base) != info.key_hex) {
            throw std::runtime_error("Fail-closed: slab snapshot cache preload key mismatch");
        }
        for (size_t i = 0; i < chain.size(); ++i) {
            struct stat st{};
            if (::fstat(chain[i].fd, &st) != 0 || !S_ISREG(st.st_mode)) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache preload post-read stat failed in '" +
                    chain[i].path + "'");
            }
            if (!(file_identity_from_stat(st) == checks[i].ident)) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache preload file changed during read '" +
                    chain[i].path + "'");
            }
        }
        PreloadResult out;
        out.snap = std::move(base);
        out.checks = std::move(checks);
        close_fds();
        return out;
    } catch (...) {
        close_fds();
        throw;
    }
}

inline std::shared_ptr<Q4SlabSnapshot> load_full_node(const DeltaChainNode& n,
                                                      const std::vector<int32_t>* expected_tokens) {
    if (n.layout == DiskLayout::Vision) {
        auto snap = std::make_shared<Q4SlabSnapshot>(load_q4_slab_snapshot_vision_from_fd(n.fd, n.path));
        validate_snapshot_against_node(*snap, n, expected_tokens, n.path);
        return snap;
    }
    if (n.layout != DiskLayout::Full) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta chain missing full root for key " +
                                 n.key_hex);
    }
    auto snap = std::make_shared<Q4SlabSnapshot>(load_q4_slab_snapshot_from_fd(n.fd, n.path));
    validate_snapshot_against_node(*snap, n, expected_tokens, n.path);
    return snap;
}

inline std::shared_ptr<Q4SlabSnapshot> load_delta_node(const DeltaChainNode& n,
                                                       const std::shared_ptr<Q4SlabSnapshot>& parent,
                                                       const std::vector<int32_t>* expected_tokens) {
    if (n.layout != DiskLayout::Delta) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta chain expected delta node " +
                                 n.key_hex);
    }
    const Q4SlabDeltaHeader hdr = read_q4_slab_delta_header_from_fd(n.fd, n.path);
    validate_delta_header_against_node(hdr, n, n.path);
    if (!parent->images.empty()) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta parent carries vision images in '" +
                                 n.path + "'");
    }
    const Sha256Digest pdigest =
        q4_slab_snapshot_cache_key_for_origin(parent->tokens.data(), (int)parent->tokens.size(),
                                              parent->origin);
    if (pdigest != hdr.parent_key) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta parent key mismatch in '" + n.path + "'");
    }
    if (sha256_hex(pdigest) != n.parent_key) {
        throw std::runtime_error("Fail-closed: slab snapshot cache delta parent catalog key mismatch in '" +
                                 n.path + "'");
    }
    auto child = std::make_shared<Q4SlabSnapshot>(
        load_q4_slab_snapshot_delta_from_fd(n.fd, n.path, *parent));
    validate_snapshot_against_node(*child, n, expected_tokens, n.path);
    return child;
}

inline std::shared_ptr<Q4SlabSnapshot> load_vision_delta_node(
        const DeltaChainNode& n, const std::shared_ptr<Q4SlabSnapshot>& parent,
        const std::vector<int32_t>* expected_tokens) {
    if (n.layout != DiskLayout::VisionDelta) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta chain expected delta node " +
                                 n.key_hex);
    }
    const Q4SlabVisionDeltaHeader hdr = read_q4_slab_vision_delta_header_from_fd(n.fd, n.path);
    validate_vision_delta_header_against_node(hdr, n, n.path);
    if (!parent || parent->images.empty()) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent has no image metadata in '" +
                                 n.path + "'");
    }
    if (!snapshot_images_equal(parent->images, n.images)) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent image metadata mismatch in '" +
                                 n.path + "'");
    }
    const Sha256Digest pdigest =
        q4_slab_snapshot_cache_key_for_origin_vision(parent->tokens.data(),
                                                     static_cast<int>(parent->tokens.size()),
                                                     parent->images, parent->origin);
    if (pdigest != hdr.parent_key) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent key mismatch in '" +
                                 n.path + "'");
    }
    if (sha256_hex(pdigest) != n.parent_key) {
        throw std::runtime_error("Fail-closed: slab snapshot cache vision delta parent catalog key mismatch in '" +
                                 n.path + "'");
    }
    auto child = std::make_shared<Q4SlabSnapshot>(
        load_q4_slab_snapshot_vision_delta_from_fd(n.fd, n.path, *parent));
    validate_snapshot_against_node(*child, n, expected_tokens, n.path);
    return child;
}

inline void close_chain_fds(std::vector<DeltaChainNode>& chain) {
    for (auto& n : chain) {
        if (n.fd >= 0) {
            ::close(n.fd);
            n.fd = -1;
        }
    }
}

inline void load_disk_snapshot_for_ticket(DiskLoadTicketState& st) {
    const auto t0 = std::chrono::steady_clock::now();
    std::shared_ptr<Q4SlabSnapshot> snap;
    std::exception_ptr err;
    try {
        if (st.test_hook) st.test_hook();
        if (st.chain.empty()) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk load has empty chain");
        }
        const bool vision_target = st.chain[0].layout == DiskLayout::VisionDelta;
        const bool vision_root_target = disk_layout_is_vision(st.chain[0].layout);
        std::shared_ptr<Q4SlabSnapshot> base;
        int delta_end = (int)st.chain.size() - 1;
        if (st.resident_base) {
            if (st.chain.empty() || !slab_snapshot_cache_detail::disk_layout_is_delta(st.chain[0].layout)) {
                throw std::runtime_error(
                    "Fail-closed: slab snapshot cache resident delta parent without delta child");
            }
            q4_slab_snapshot_cache_validate(*st.resident_base);
            if (st.resident_base_key.empty() ||
                snapshot_cache_key_hex_for_snapshot(*st.resident_base) != st.resident_base_key) {
                throw std::runtime_error("Fail-closed: slab snapshot cache resident delta parent key mismatch");
            }
            if (vision_target) {
                if (st.resident_base->images.empty() ||
                    !snapshot_images_equal(st.resident_base->images, st.info.images)) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache resident vision delta parent metadata mismatch");
                }
            } else if (!st.resident_base->images.empty()) {
                throw std::runtime_error("Fail-closed: slab snapshot cache resident delta parent carries vision images");
            }
            base = st.resident_base;
        } else {
            const DeltaChainNode& root = st.chain.back();
            if (st.chain.size() == 1) {
                if (root.layout != DiskLayout::Full && root.layout != DiskLayout::Vision) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache delta chain has no full root (cycle/orphan)");
                }
                if (disk_layout_is_vision(root.layout) != vision_root_target) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache mixed vision delta chain");
                }
                base = load_full_node(root, &st.info.tokens);
                delta_end = -1;
            } else {
                if (vision_target) {
                    if (root.layout != DiskLayout::Vision) {
                        throw std::runtime_error(
                            "Fail-closed: slab snapshot cache vision delta chain has no full vision root");
                    }
                } else if (root.layout != DiskLayout::Full) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache delta chain has no full root (cycle/orphan)");
                }
                base = load_full_node(root, nullptr);
                delta_end = (int)st.chain.size() - 2;
            }
        }
        for (int i = delta_end; i >= 0; --i) {
            const DeltaChainNode& node = st.chain[(size_t)i];
            const std::vector<int32_t>* expected_tokens = (i == 0) ? &st.info.tokens : nullptr;
            if (vision_target) {
                if (node.layout != DiskLayout::VisionDelta) {
                    throw std::runtime_error(
                        "Fail-closed: slab snapshot cache mixed vision delta chain node");
                }
                base = load_vision_delta_node(node, base, expected_tokens);
            } else {
                if (node.layout != DiskLayout::Delta) {
                    throw std::runtime_error("Fail-closed: slab snapshot cache mixed delta chain node");
                }
                base = load_delta_node(node, base, expected_tokens);
            }
        }
        q4_slab_snapshot_cache_validate(*base);
        if (base->tokens != st.info.tokens) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk token metadata mismatch in '" + st.path + "'");
        }
        if (base->origin != st.info.origin || base->prefill_split != st.info.prefill_split ||
            base->pinned_base != st.info.pinned_base) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk metadata mismatch in '" + st.path + "'");
        }
        if (!snapshot_images_equal(base->images, st.info.images)) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk image metadata mismatch in '" + st.path + "'");
        }
        if (snapshot_cache_key_hex_for_snapshot(*base) != st.info.key_hex) {
            throw std::runtime_error("Fail-closed: slab snapshot cache disk key mismatch in '" + st.path + "'");
        }
        snap = std::move(base);
    } catch (...) {
        err = std::current_exception();
    }
    const auto t1 = std::chrono::steady_clock::now();
    close_chain_fds(st.chain);
    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        st.snap = std::move(snap);
        st.error = std::move(err);
        st.done = true;
    }
    st.cv.notify_all();
}

} // namespace slab_snapshot_cache_detail
} // namespace xe2

