// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "safetensors.hpp"
#include "frk1_codec.hpp"
#include "json_mini.hpp"
#include "xefitq_v4_format.hpp"
#ifndef XE_SAFETENSORS_CPU_ONLY
#include "l0_runtime.hpp"
#endif
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace xe2 {

namespace {
size_t dtype_itemsize(const std::string& dt) {
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "F8_E8M0" || dt == "BOOL") return 1;
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
    throw std::runtime_error("Unsupported safetensors dtype: " + dt);
}

#ifndef XE_SAFETENSORS_CPU_ONLY
constexpr size_t kIoAlign = 4096;

size_t align_up_io(size_t v) {
    return (v + kIoAlign - 1) / kIoAlign * kIoAlign;
}

void buffered_pread_exact(int fd, uint64_t off, uint8_t* dst, size_t bytes) {
    size_t pos = 0;
    while (pos < bytes) {
        const ssize_t n = ::pread(fd, dst + pos, bytes - pos, (off_t)(off + pos));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("safetensors pread failed: ") + std::strerror(errno));
        }
        if (n == 0) break;
        pos += (size_t)n;
    }
    if (pos < bytes) {
        throw std::runtime_error("short safetensors pread: got " + std::to_string(pos) +
                                 " of " + std::to_string(bytes) + " bytes");
    }
    if (bytes != 0) ::posix_fadvise(fd, (off_t)off, (off_t)bytes, POSIX_FADV_DONTNEED);
}

void stream_pread_range_exact(int fd_dir, int fd_buf, uint64_t file_off, size_t nbytes,
                              uint8_t* aligned_buf, size_t aligned_buf_cap,
                              size_t& out_skew, bool& direct_ok) {
    out_skew = 0;
    if (nbytes == 0) return;
    if (aligned_buf == nullptr || aligned_buf_cap < align_up_io(nbytes + kIoAlign - 1)) {
        throw std::invalid_argument("H2DStream: aligned staging buffer is too small");
    }
    const size_t skew0 = (size_t)(file_off % kIoAlign);
    const size_t min_bytes = skew0 + nbytes;
    const size_t len = align_up_io(min_bytes);
    const uint64_t base = file_off - skew0;

    if (!direct_ok || fd_dir < 0) {
        if (fd_buf < 0) throw std::runtime_error("H2DStream: no buffered file descriptor");
        buffered_pread_exact(fd_buf, file_off, aligned_buf, nbytes);
        return;
    }

    out_skew = skew0;
    size_t got = 0;
    bool fallback_buf = false;
    while (got < min_bytes) {
        if (got > 0 && ((got % kIoAlign) != 0 || ((len - got) % kIoAlign) != 0)) {
            if (fd_buf < 0) break;
            fallback_buf = true;
            break;
        }
        const ssize_t n = ::pread(fd_dir, aligned_buf + got, len - got, (off_t)(base + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EFAULT && fd_buf >= 0) {
                direct_ok = false;
                buffered_pread_exact(fd_buf, file_off, aligned_buf, nbytes);
                out_skew = 0;
                return;
            }
            if (errno == EINVAL && fd_buf >= 0) {
                fallback_buf = true;
                break;
            }
            throw std::runtime_error(std::string("safetensors O_DIRECT pread failed: ") + std::strerror(errno));
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    if (fallback_buf) {
        const size_t start_pos = std::max(got, skew0);
        size_t pos = start_pos;
        while (pos < min_bytes) {
            const ssize_t n = ::pread(fd_buf, aligned_buf + pos, min_bytes - pos, (off_t)(base + pos));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("safetensors buffered pread failed: ") + std::strerror(errno));
            }
            if (n == 0) break;
            pos += (size_t)n;
        }
        if (pos > start_pos) {
            ::posix_fadvise(fd_buf, (off_t)(base + start_pos), (off_t)(pos - start_pos), POSIX_FADV_DONTNEED);
        }
        got = pos;
    }
    if (got < min_bytes) {
        throw std::runtime_error("short safetensors streaming pread: got " + std::to_string(got) +
                                 " of " + std::to_string(min_bytes) + " bytes");
    }
}
#endif // XE_SAFETENSORS_CPU_ONLY
} // namespace

#ifndef XE_SAFETENSORS_CPU_ONLY
SafetensorsStore::H2DStream::H2DStream(L0Runtime& l0) : l0_(l0) {}

SafetensorsStore::H2DStream::~H2DStream() noexcept {
    bool synced = true;
    if (stage_[0] != nullptr || stage_[1] != nullptr) {
        try { l0_.sync(); } catch (...) { synced = false; }
    }
    if (synced) {
        for (int b = 0; b < 2; ++b) {
            if (!stage_[b]) continue;
            try {
                if (imported_[b]) l0_.free_imported_host(stage_[b], kStageCap);
                else l0_.free_host(stage_[b]);
            } catch (...) {}
        }
    }
    for (auto& kv : fds_) {
        if (kv.second.dir >= 0) ::close(kv.second.dir);
        if (kv.second.buf >= 0) ::close(kv.second.buf);
    }
}

void SafetensorsStore::H2DStream::ensure_stage() {
    if (stage_[0] != nullptr && stage_[1] != nullptr) return;
    for (int b = 0; b < 2; ++b) {
        if (stage_[b] != nullptr) continue;
        try {
            stage_[b] = static_cast<uint8_t*>(l0_.alloc_imported_host(kStageCap));
            imported_[b] = stage_[b] != nullptr;
            if (!stage_[b]) stage_[b] = static_cast<uint8_t*>(l0_.alloc_host(kStageCap, kIoAlign));
        } catch (...) {
            for (int k = 0; k < b; ++k) {
                if (!stage_[k]) continue;
                try {
                    if (imported_[k]) l0_.free_imported_host(stage_[k], kStageCap);
                    else l0_.free_host(stage_[k]);
                } catch (...) {}
                stage_[k] = nullptr;
            }
            throw;
        }
    }
}

const SafetensorsStore::H2DStream::Fds&
SafetensorsStore::H2DStream::fds_for(const SafetensorsStore& st, uint32_t file_idx) {
    const std::string& path = st.file_path(file_idx);
    auto it = fds_.find(path);
    if (it != fds_.end()) return it->second;
    Fds f;
    f.buf = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f.buf < 0) {
        throw std::runtime_error("H2DStream: cannot open " + path + ": " + std::strerror(errno));
    }
    f.dir = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    try {
        auto inserted = fds_.emplace(path, f);
        if (!inserted.second) throw std::logic_error("H2DStream: duplicate shard fd cache entry");
        return inserted.first->second;
    } catch (...) {
        if (f.dir >= 0) ::close(f.dir);
        ::close(f.buf);
        throw;
    }
}

void SafetensorsStore::H2DStream::upload(const SafetensorsStore& st, const TensorView& tv, void* dst_dev) {
    if (tv.nbytes == 0) return;
    if (dst_dev == nullptr) throw std::invalid_argument("H2DStream::upload: null destination");
    if (is_virtual(tv)) {
        std::vector<uint8_t> host(tv.nbytes);
        st.virtual_fill(tv)(host.data());
        l0_.h2d(dst_dev, host.data(), tv.nbytes);
        l0_.sync();
        return;
    }
    if (is_owned_host(tv)) {
        l0_.h2d(dst_dev, tv.data, tv.nbytes);
        l0_.sync();
        return;
    }
    if (tv.file_idx >= st.num_files()) {
        throw std::runtime_error("H2DStream::upload: tensor file index out of range");
    }
    const auto& mf = st.files_.at(tv.file_idx);
    if (tv.file_off > mf.size || tv.nbytes > mf.size - tv.file_off) {
        throw std::runtime_error("H2DStream::upload: tensor byte range exceeds its shard");
    }
    if (tv.nbytes < kMinStreamBytes) {
        l0_.h2d(dst_dev, tv.data, tv.nbytes);
        l0_.sync();
        return;
    }

    ensure_stage();
    const Fds& f = fds_for(st, tv.file_idx);
    size_t done = 0;
    int bank = 0;
    while (done < tv.nbytes) {
        const size_t len = std::min(kChunkBytes, tv.nbytes - done);
        size_t skew = 0;
        stream_pread_range_exact(f.dir, f.buf, tv.file_off + done, len,
                                 stage_[bank], kStageCap, skew, direct_ok_);
        if (done != 0) l0_.sync();
        l0_.h2d(static_cast<uint8_t*>(dst_dev) + done, stage_[bank] + skew, len);
        done += len;
        bank ^= 1;
    }
    l0_.sync();
}

void SafetensorsStore::H2DStream::read_host(const SafetensorsStore& st, const TensorView& tv, void* dst_host) {
    if (tv.nbytes == 0) return;
    if (dst_host == nullptr) throw std::invalid_argument("H2DStream::read_host: null destination");
    if (is_virtual(tv)) {
        st.virtual_fill(tv)(dst_host);
        return;
    }
    if (is_owned_host(tv)) {
        std::memcpy(dst_host, tv.data, tv.nbytes);
        return;
    }
    if (tv.file_idx >= st.num_files()) throw std::runtime_error("H2DStream::read_host: tensor file index out of range");
    const auto& mf = st.files_.at(tv.file_idx);
    if (tv.file_off > mf.size || tv.nbytes > mf.size - tv.file_off) {
        throw std::runtime_error("H2DStream::read_host: tensor byte range exceeds its shard");
    }
    if (tv.nbytes < kMinStreamBytes) {
        st.read_tensor(tv, dst_host);
        return;
    }
    ensure_stage();
    const Fds& f = fds_for(st, tv.file_idx);
    size_t done = 0;
    int bank = 0;
    while (done < tv.nbytes) {
        const size_t len = std::min(kChunkBytes, tv.nbytes - done);
        size_t skew = 0;
        stream_pread_range_exact(f.dir, f.buf, tv.file_off + done, len,
                                 stage_[bank], kStageCap, skew, direct_ok_);
        std::memcpy(static_cast<uint8_t*>(dst_host) + done, stage_[bank] + skew, len);
        done += len;
        bank ^= 1;
    }
}

void SafetensorsStore::h2d_from_tensor(L0Runtime& l0, const TensorView& tv, void* dst_dev) const {
    H2DStream stream(l0);
    stream.upload(*this, tv, dst_dev);
}

#endif // XE_SAFETENSORS_CPU_ONLY

void SafetensorsStore::read_tensor(const TensorView& tv, void* dst_host) const {
    if (tv.nbytes == 0) return;
    if (dst_host == nullptr) throw std::invalid_argument("read_tensor: null destination");
    if (is_virtual(tv)) {
        virtual_fill(tv)(dst_host);
        return;
    }
    if (is_owned_host(tv)) {
        std::memcpy(dst_host, tv.data, tv.nbytes);
        return;
    }
    if (tv.file_idx >= files_.size()) throw std::runtime_error("read_tensor: tensor file index out of range");
    const auto& mf = files_.at(tv.file_idx);
    if (tv.file_off > mf.size || tv.nbytes > mf.size - tv.file_off) {
        throw std::runtime_error("read_tensor: tensor byte range exceeds its shard");
    }
    uint8_t* dst = static_cast<uint8_t*>(dst_host);
    size_t done = 0;
    while (done < tv.nbytes) {
        const size_t len = std::min(H2DStream::kChunkBytes, tv.nbytes - done);
        size_t pos = 0;
        while (pos < len) {
            const ssize_t n = ::pread(mf.fd, dst + done + pos, len - pos, (off_t)(tv.file_off + done + pos));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("read_tensor pread failed: ") + std::strerror(errno));
            }
            if (n == 0) break;
            pos += (size_t)n;
        }
        if (pos < len) {
            throw std::runtime_error("short read_tensor pread: got " + std::to_string(done + pos) +
                                     " of " + std::to_string(tv.nbytes) + " bytes");
        }
        if (std::getenv("XE_EVICT_WEIGHTS") != nullptr) {
            ::posix_fadvise(mf.fd, (off_t)(tv.file_off + done), (off_t)len, POSIX_FADV_DONTNEED);
        }
        done += len;
    }
}

SafetensorsStore::~SafetensorsStore() { close_all(); }

std::vector<SafetensorsStore::FileByteRange> SafetensorsStore::prefix_ranges(const std::string& prefix, uint64_t merge_gap) const {
    std::vector<std::vector<FileByteRange>> by_file(files_.size());
    for (const auto& kv : tensors_) {
        if (kv.first.rfind(prefix, 0) != 0 || is_virtual(kv.second) || kv.second.nbytes == 0) continue;
        if (kv.second.file_idx >= files_.size()) throw std::runtime_error("SafetensorsStore: tensor file index out of range");
        if (kv.second.file_off > files_[kv.second.file_idx].size ||
            kv.second.nbytes > files_[kv.second.file_idx].size - kv.second.file_off) {
            throw std::runtime_error("SafetensorsStore: tensor byte range exceeds its shard");
        }
        by_file[kv.second.file_idx].push_back({kv.second.file_idx, kv.second.file_off, kv.second.file_off + kv.second.nbytes});
    }
    std::vector<FileByteRange> out;
    for (auto& rs : by_file) {
        std::sort(rs.begin(), rs.end(), [](const FileByteRange& a, const FileByteRange& b) { return a.begin < b.begin; });
        for (const auto& r : rs) {
            if (!out.empty() && out.back().file_idx == r.file_idx && r.begin <= out.back().end + merge_gap) {
                out.back().end = std::max(out.back().end, r.end);
            } else {
                out.push_back(r);
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const FileByteRange& a, const FileByteRange& b) {
        if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
        return a.begin < b.begin;
    });
    return out;
}

void SafetensorsStore::prefetch_prefix(const std::string& prefix, int max_threads) const {
    if (max_threads < 1) throw std::runtime_error("SafetensorsStore::prefetch_prefix: max_threads must be >= 1");
    const auto ranges = prefix_ranges(prefix);
    if (ranges.empty()) return;
    constexpr size_t kReadChunk = 8ULL << 20;
    constexpr uint64_t kWorkerSpan = 32ULL << 20;
    for (const auto& r : ranges) {
        const auto& mf = files_.at(r.file_idx);
        const uint64_t len = r.end - r.begin;
        ::posix_fadvise(mf.fd, (off_t)r.begin, (off_t)len, POSIX_FADV_SEQUENTIAL);
        const int nt = std::max(1, std::min<int>(max_threads, (int)((len + kWorkerSpan - 1) / kWorkerSpan)));
        std::vector<std::thread> workers;
        std::vector<std::exception_ptr> errors((size_t)nt);
        workers.reserve((size_t)nt);
        for (int t = 0; t < nt; ++t) {
            const uint64_t span = (len + (uint64_t)nt - 1) / (uint64_t)nt;
            const uint64_t begin = r.begin + (uint64_t)t * span;
            const uint64_t end = std::min(r.end, begin + span);
            workers.emplace_back([&, t, begin, end]() {
                try {
                    if (begin >= end) return;
                    std::vector<uint8_t> buf(kReadChunk);
                    uint64_t pos = begin;
                    while (pos < end) {
                        const size_t want = (size_t)std::min<uint64_t>(kReadChunk, end - pos);
                        size_t got = 0;
                        while (got < want) {
                            const ssize_t n = ::pread(mf.fd, buf.data() + got, want - got, (off_t)(pos + got));
                            if (n < 0) {
                                if (errno == EINTR) continue;
                                throw std::runtime_error(std::string("safetensors prefetch pread failed: ") + std::strerror(errno));
                            }
                            if (n == 0) throw std::runtime_error("short safetensors prefetch pread");
                            got += (size_t)n;
                        }
                        pos += want;
                    }
                } catch (...) {
                    errors[(size_t)t] = std::current_exception();
                }
            });
        }
        for (auto& th : workers) th.join();
        for (const auto& e : errors) if (e) std::rethrow_exception(e);
    }
}

void SafetensorsStore::advise_prefix_willneed(const std::string& prefix) const {
    for (const auto& r : prefix_ranges(prefix)) {
        const auto& mf = files_.at(r.file_idx);
        const uint64_t len = r.end - r.begin;
        if (mf.fd >= 0 && len > 0) {
            ::posix_fadvise(mf.fd, (off_t)r.begin, (off_t)len, POSIX_FADV_WILLNEED);
        }
    }
}

void SafetensorsStore::drop_pages_prefix(const std::string& prefix) const {
    for (const auto& r : prefix_ranges(prefix, 0)) {
        const auto& mf = files_.at(r.file_idx);
        const uint64_t aligned_begin = r.begin & ~4095ULL;
        const uint64_t aligned_end = std::min<uint64_t>((r.end + 4095ULL) & ~4095ULL, mf.size);
        if (aligned_end <= aligned_begin) continue;
        const uint64_t len = aligned_end - aligned_begin;
        if (mf.base && mf.base != MAP_FAILED) {
            madvise(static_cast<uint8_t*>(mf.base) + aligned_begin, len, MADV_DONTNEED);
        }
        if (mf.fd >= 0) ::posix_fadvise(mf.fd, (off_t)aligned_begin, (off_t)len, POSIX_FADV_DONTNEED);
    }
}

void SafetensorsStore::drop_pages() const {
    for (auto& mf : files_) {
        if (mf.base && mf.base != MAP_FAILED) {
            madvise(mf.base, mf.size, MADV_DONTNEED);
        }
    }
}

void SafetensorsStore::close_all() {
    const bool evict = (std::getenv("XE_EVICT_WEIGHTS") != nullptr);
    for (auto& mf : files_) {
        if (mf.base && mf.base != MAP_FAILED) {
            if (evict) madvise(mf.base, mf.size, MADV_DONTNEED);
            munmap(mf.base, mf.size);
        }
        if (mf.fd >= 0) {
            if (evict) posix_fadvise(mf.fd, 0, 0, POSIX_FADV_DONTNEED);
            close(mf.fd);
        }
    }
    files_.clear();
    tensors_.clear();
    metadata_.clear();
    virtuals_.clear();
    owned_bufs_.clear();
}

const std::function<void(void*)>& SafetensorsStore::virtual_fill(const TensorView& tv) const {
    if (!is_virtual(tv) || tv.file_off >= virtuals_.size()) throw std::runtime_error("SafetensorsStore: not a virtual tensor");
    return virtuals_[(size_t)tv.file_off];
}

void SafetensorsStore::add_virtual(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                                   size_t nbytes, std::function<void(void*)> fill) {
    if (!fill) throw std::invalid_argument("add_virtual: empty fill function for " + name);
    TensorView tv;
    tv.nbytes = nbytes;
    tv.dtype = dtype;
    tv.shape = shape;
    tv.file_idx = kVirtualFile;
    tv.file_off = virtuals_.size();
    if (!tensors_.emplace(name, tv).second) throw std::runtime_error("add_virtual: tensor already exists: " + name);
    virtuals_.push_back(std::move(fill));
}

void SafetensorsStore::open_dir(const std::string& model_dir) {
    close_all();
    const bool prof = (std::getenv("XE_LOAD_PROFILE") != nullptr && std::getenv("XE_LOAD_PROFILE")[0] == '1');
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> shards;
    std::string index_path = model_dir + "/model.safetensors.index.json";
    std::ifstream idx_in(index_path, std::ios::binary | std::ios::ate);
    if (!idx_in) {
        index_path = model_dir + "/consolidated.safetensors.index.json";
        idx_in.open(index_path, std::ios::binary | std::ios::ate);
    }
    if (idx_in) {
        const std::streamoff sz = idx_in.tellg();
        idx_in.seekg(0, std::ios::beg);
        std::string txt(sz > 0 ? (size_t)sz : 0, '\0');
        if (sz > 0) idx_in.read(txt.data(), sz);
        // Fast zero-DOM streaming scan for "weight_map": { "tensor": "shard.safetensors", ... }.
        auto is_optional_tensor = [](std::string_view name) {
            return name.rfind("mtp.", 0) == 0 ||
                   name.rfind("mtp_", 0) == 0 ||
                   name.rfind("model.visual.", 0) == 0 ||
                   name.rfind("visual.", 0) == 0 ||
                   name.rfind("vision_encoder.", 0) == 0 ||
                   name.rfind("vision_language_adapter.", 0) == 0 ||
                   name.rfind("model.language_model.ngram_", 0) == 0 ||
                   name.rfind("ngram_", 0) == 0;
        };
        std::map<std::string, bool> shard_all_optional;
        std::map<std::string, size_t> shard_counts;
        bool parsed_fast = false;
        const size_t wm = txt.find("\"weight_map\"");
        if (wm != std::string::npos) {
            const char* p = txt.data() + wm + 12;
            const char* end = txt.data() + txt.size();
            auto ws = [&]() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; };
            auto scan_str = [&](std::string_view& out) -> bool {
                ws();
                if (p >= end || *p != '"') return false;
                const char* s0 = ++p;
                while (p < end && *p != '"') {
                    if (*p == '\\') return false; // escaped string -> fall back to JsonParser
                    ++p;
                }
                if (p >= end) return false;
                out = std::string_view(s0, (size_t)(p - s0));
                ++p;
                return true;
            };
            ws();
            if (p < end && *p == ':') {
                ++p;
                ws();
                if (p < end && *p == '{') {
                    ++p;
                    ws();
                    parsed_fast = true;
                    if (p < end && *p == '}') {
                        ++p;
                    } else {
                        std::string shard_buf;
                        while (p < end) {
                            std::string_view k, v;
                            if (!scan_str(k)) { parsed_fast = false; break; }
                            ws();
                            if (p >= end || *p != ':') { parsed_fast = false; break; }
                            ++p;
                            if (!scan_str(v)) { parsed_fast = false; break; }
                            shard_buf.assign(v.data(), v.size());
                            auto it = shard_all_optional.find(shard_buf);
                            const bool opt = is_optional_tensor(k);
                            if (it == shard_all_optional.end()) shard_all_optional.emplace(shard_buf, opt);
                            else it->second = it->second && opt;
                            shard_counts[shard_buf]++;
                            ws();
                            if (p < end && *p == ',') { ++p; continue; }
                            if (p < end && *p == '}') { ++p; break; }
                            parsed_fast = false;
                            break;
                        }
                    }
                }
            }
        }
        if (!parsed_fast) {
            shard_all_optional.clear();
            shard_counts.clear();
            JsonVal j = JsonParser::parse(txt);
            for (const auto& kv : j.at("weight_map").obj) {
                const std::string& s = kv.second.as_str();
                auto it = shard_all_optional.find(s);
                const bool opt = is_optional_tensor(kv.first);
                if (it == shard_all_optional.end()) shard_all_optional[s] = opt;
                else it->second = it->second && opt;
                shard_counts[s]++;
            }
        }
        for (const auto& kv : shard_all_optional) {
            const std::string full = model_dir + "/" + kv.first;
            if (kv.second && ::access(full.c_str(), R_OK) != 0) {
                std::fprintf(stderr, "[safetensors] Skipping missing optional shard %s (%zu tensors)\n",
                             kv.first.c_str(), shard_counts[kv.first]);
                continue;
            }
            shards.push_back(full);
        }
    } else if (::access((model_dir + "/model.safetensors").c_str(), R_OK) == 0) {
        shards.push_back(model_dir + "/model.safetensors");
    } else if (::access((model_dir + "/consolidated.safetensors").c_str(), R_OK) == 0) {
        shards.push_back(model_dir + "/consolidated.safetensors");
    } else if (::access((model_dir + "/model.frk1").c_str(), R_OK) == 0) {
        open_frk1_file(model_dir + "/model.frk1");
        if (::access((model_dir + "/mtp.safetensors").c_str(), R_OK) == 0) {
            bool has_mtp_in_frk1 = false;
            for (const auto& kv : tensors_) {
                if (kv.first.rfind("mtp.", 0) == 0 || kv.first.rfind("mtp_", 0) == 0) {
                    has_mtp_in_frk1 = true;
                    break;
                }
            }
            if (!has_mtp_in_frk1) {
                open_file(model_dir + "/mtp.safetensors");
            }
        }
        return;
    } else {
        shards.push_back(model_dir + "/model.safetensors");
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (shards.size() <= 1) {
        for (const auto& path : shards) open_file(path);
    } else {
        struct ShardOut {
            int fd = -1;
            void* base = nullptr;
            size_t fsz = 0;
            uint64_t hlen = 0;
            std::unordered_map<std::string, TensorView> tensors;
            std::unordered_map<std::string, std::string> meta;
            std::exception_ptr err;
        };
        std::vector<ShardOut> outs(shards.size());
        std::vector<std::thread> workers;
        workers.reserve(shards.size());
        auto parse_fast = [](const char* buf, size_t len, const uint8_t* data_base, uint64_t data_sz,
                             uint32_t file_idx, uint64_t hlen,
                             std::unordered_map<std::string, TensorView>& out_t) -> bool {
            const char* p = buf;
            const char* end = buf + len;
            auto ws = [&]() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; };
            auto scan_str = [&](std::string_view& s) -> bool {
                ws(); if (p >= end || *p != '"') return false;
                const char* s0 = ++p;
                while (p < end && *p != '"') { if (*p == '\\') return false; ++p; }
                if (p >= end) return false;
                s = std::string_view(s0, (size_t)(p - s0)); ++p; return true;
            };
            auto scan_i64 = [&](int64_t& v) -> bool {
                ws(); if (p >= end) return false;
                const char* s0 = p;
                if (*p == '-') return false;
                while (p < end && *p >= '0' && *p <= '9') ++p;
                if (p == s0) return false;
                auto [ptr, ec] = std::from_chars(s0, p, v);
                return ec == std::errc{} && ptr == p;
            };
            ws(); if (p >= end || *p != '{') return false; ++p; ws();
            out_t.reserve(len / 96 + 64);
            if (p < end && *p == '}') return true;
            std::string name; name.reserve(96);
            while (p < end) {
                std::string_view k;
                if (!scan_str(k)) return false;
                if (k == "__metadata__") {
                    ws(); if (p >= end || *p != ':') return false; ++p;
                    ws(); if (p >= end || *p != '{') return false; ++p; ws();
                    if (p < end && *p == '}') { ++p; }
                    else {
                        while (p < end) {
                            std::string_view mk, mv;
                            if (!scan_str(mk)) return false;
                            ws(); if (p >= end || *p != ':') return false; ++p;
                            if (!scan_str(mv)) return false;
                            ws(); if (p < end && *p == ',') { ++p; continue; }
                            if (p < end && *p == '}') { ++p; break; }
                            return false;
                        }
                    }
                    ws(); if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; ws(); return p == end; }
                    return false;
                }
                name.assign(k.data(), k.size());
                ws(); if (p >= end || *p != ':') return false; ++p;
                ws(); if (p >= end || *p != '{') return false; ++p;
                TensorView tv; bool has_dt = false, has_sh = false, has_of = false;
                int64_t off0_s = 0, off1_s = 0; size_t numel = 1;
                ws(); if (p >= end || *p == '}') return false;
                while (p < end) {
                    std::string_view fk;
                    if (!scan_str(fk)) return false;
                    ws(); if (p >= end || *p != ':') return false; ++p;
                    if (fk == "dtype") {
                        std::string_view dv; if (!scan_str(dv) || dv.empty()) return false;
                        tv.dtype.assign(dv.data(), dv.size()); has_dt = true;
                    } else if (fk == "shape") {
                        ws(); if (p >= end || *p != '[') return false; ++p; ws();
                        if (p < end && *p != ']') {
                            for (;;) {
                                int64_t dim = 0; if (!scan_i64(dim) || dim < 0) return false;
                                if (dim > 0 && numel > std::numeric_limits<size_t>::max() / (size_t)dim) return false;
                                numel *= (size_t)dim; tv.shape.push_back(dim);
                                ws(); if (p < end && *p == ',') { ++p; continue; }
                                if (p < end && *p == ']') break;
                                return false;
                            }
                        }
                        if (p >= end || *p != ']') return false;
                        ++p;
                        has_sh = true;
                    } else if (fk == "data_offsets") {
                        ws();
                        if (p >= end || *p != '[') return false;
                        ++p;
                        if (!scan_i64(off0_s)) return false;
                        ws();
                        if (p >= end || *p != ',') return false;
                        ++p;
                        if (!scan_i64(off1_s)) return false;
                        ws();
                        if (p >= end || *p != ']') return false;
                        ++p;
                        has_of = true;
                    } else {
                        return false;
                    }
                    ws(); if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; break; }
                    return false;
                }
                if (!has_dt || !has_sh || !has_of) return false;
                const size_t item_sz = dtype_itemsize(tv.dtype);
                if (numel > std::numeric_limits<size_t>::max() / item_sz) return false;
                if (off0_s < 0 || off1_s < off0_s || (uint64_t)off1_s > data_sz) return false;
                const uint64_t off0 = (uint64_t)off0_s, off1 = (uint64_t)off1_s;
                tv.data = data_base + off0; tv.nbytes = (size_t)(off1 - off0);
                tv.file_idx = file_idx; tv.file_off = 8 + hlen + off0;
                if (tv.nbytes != numel * item_sz) return false;
                if (!out_t.emplace(name, std::move(tv)).second) return false;
                ws(); if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; ws(); return p == end; }
                return false;
            }
            return false;
        };
        for (size_t i = 0; i < shards.size(); ++i) {
            int fd = open(shards[i].c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("Cannot open safetensors shard: " + shards[i]);
#if defined(_WIN32)
            struct _stat64 st{};
            if (_fstat64(fd, &st) != 0) { close(fd); throw std::runtime_error("fstat failed: " + shards[i]); }
#else
            struct stat st{};
            if (fstat(fd, &st) != 0) { close(fd); throw std::runtime_error("fstat failed: " + shards[i]); }
#endif
            if (st.st_size < 8) { close(fd); throw std::runtime_error("Truncated safetensors (<8 B): " + shards[i]); }
            size_t fsz = (size_t)st.st_size;
            void* base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (base == MAP_FAILED) { close(fd); throw std::runtime_error("mmap failed: " + shards[i]); }
            madvise(base, fsz, MADV_SEQUENTIAL);
            files_.push_back({shards[i], fd, base, fsz});
            outs[i].fd = fd; outs[i].base = base; outs[i].fsz = fsz;
        }
        for (size_t i = 0; i < shards.size(); ++i) {
            workers.emplace_back([&, i]() {
                try {
                    const uint8_t* ptr = static_cast<const uint8_t*>(outs[i].base);
                    uint64_t hlen = 0; std::memcpy(&hlen, ptr, 8);
                    if (hlen > outs[i].fsz - 8) throw std::runtime_error("Corrupt safetensors header length in " + shards[i]);
                    outs[i].hlen = hlen;
                    const uint8_t* data_base = ptr + 8 + hlen;
                    const uint64_t data_sz = (uint64_t)(outs[i].fsz - 8 - hlen);
                    if (!parse_fast(reinterpret_cast<const char*>(ptr + 8), (size_t)hlen, data_base, data_sz, (uint32_t)i, hlen, outs[i].tensors)) {
                        outs[i].tensors.clear();
                        JsonVal hdr = JsonParser::parse(reinterpret_cast<const char*>(ptr + 8), (size_t)hlen);
                        if (hdr.type != JsonVal::Object) throw std::runtime_error("safetensors header is not a JSON object in " + shards[i]);
                        if (hdr.has("__metadata__") && hdr.at("__metadata__").type == JsonVal::Object) {
                            for (const auto& mv : hdr.at("__metadata__").obj) {
                                if (mv.second.type == JsonVal::String) outs[i].meta[mv.first] = mv.second.str;
                                else if (mv.second.type == JsonVal::Number) outs[i].meta[mv.first] = std::to_string(mv.second.i64);
                            }
                        }
                        for (const auto& kv : hdr.obj) {
                            if (kv.first == "__metadata__") continue;
                            const auto& info = kv.second;
                            if (info.type != JsonVal::Object) throw std::runtime_error("safetensors tensor entry is not a JSON object: " + kv.first);
                            const JsonVal& dtv = info.at("dtype");
                            if (dtv.type != JsonVal::String || dtv.str.empty()) throw std::runtime_error("safetensors tensor '" + kv.first + "' has a non-string or empty dtype");
                            TensorView tv; tv.dtype = dtv.str;
                            size_t item_sz = dtype_itemsize(tv.dtype);
                            const JsonVal& shp = info.at("shape");
                            if (shp.type != JsonVal::Array) throw std::runtime_error("safetensors tensor '" + kv.first + "' shape is not an array");
                            size_t numel = 1;
                            for (const auto& d : shp.arr) {
                                int64_t dim = d.req_int("shape of " + kv.first);
                                if (dim < 0) throw std::runtime_error("Negative shape dim in tensor: " + kv.first);
                                if (dim > 0 && numel > std::numeric_limits<size_t>::max() / (size_t)dim) throw std::runtime_error("Shape overflow in tensor: " + kv.first);
                                numel *= (size_t)dim; tv.shape.push_back(dim);
                            }
                            if (numel > std::numeric_limits<size_t>::max() / item_sz) throw std::runtime_error("Byte size overflow in tensor: " + kv.first);
                            const auto& offs = info.at("data_offsets");
                            if (offs.type != JsonVal::Array || offs.arr.size() != 2) throw std::runtime_error("Invalid data_offsets array size in tensor: " + kv.first);
                            int64_t off0_s = offs.arr[0].req_int("data_offsets[0] of " + kv.first);
                            int64_t off1_s = offs.arr[1].req_int("data_offsets[1] of " + kv.first);
                            if (off0_s < 0 || off1_s < off0_s || (uint64_t)off1_s > data_sz) throw std::runtime_error("Out-of-bounds data_offsets in tensor: " + kv.first);
                            const uint64_t off0 = (uint64_t)off0_s, off1 = (uint64_t)off1_s;
                            tv.data = data_base + off0; tv.nbytes = (size_t)(off1 - off0); tv.file_idx = (uint32_t)i; tv.file_off = 8 + hlen + off0;
                            if (tv.nbytes != numel * item_sz) throw std::runtime_error("Byte size mismatch in tensor " + kv.first);
                            if (!outs[i].tensors.emplace(kv.first, std::move(tv)).second) throw std::runtime_error("Duplicate tensor across shards: " + kv.first);
                        }
                    }
                } catch (...) {
                    outs[i].err = std::current_exception();
                }
            });
        }
        for (auto& th : workers) th.join();
        size_t total_t = 0;
        for (auto& o : outs) { if (o.err) std::rethrow_exception(o.err); total_t += o.tensors.size(); }
        tensors_.reserve(total_t);
        for (auto& o : outs) {
            for (auto& kv : o.meta) metadata_[kv.first] = std::move(kv.second);
            for (auto& kv : o.tensors) {
                if (!tensors_.emplace(kv.first, std::move(kv.second)).second) {
                    throw std::runtime_error("Duplicate tensor across shards: " + kv.first);
                }
            }
        }
    }
    const auto t2 = std::chrono::steady_clock::now();
    if (prof) {
        std::fprintf(stderr, "[load-prof] SafetensorsStore::open_dir index=%.1fms shards=%zu headers=%.1fms tensors=%zu\n",
                     std::chrono::duration<double, std::milli>(t1 - t0).count(),
                     shards.size(),
                     std::chrono::duration<double, std::milli>(t2 - t1).count(),
                     tensors_.size());
    }
}

void SafetensorsStore::open_frk1_file(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open FRK1 container: " + path);
#if defined(_WIN32)
    struct _stat64 st{};
    if (_fstat64(fd, &st) != 0) { close(fd); throw std::runtime_error("fstat failed: " + path); }
#else
    struct stat st{};
    if (fstat(fd, &st) != 0) { close(fd); throw std::runtime_error("fstat failed: " + path); }
#endif
    const size_t fsz = (size_t)st.st_size;
    if (fsz < 88) { close(fd); throw std::runtime_error("Truncated FRK1 (<88 B): " + path); }
    void* base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); throw std::runtime_error("mmap failed: " + path); }
    madvise(base, fsz, MADV_RANDOM);
    const uint32_t file_idx = (uint32_t)files_.size();
    files_.push_back({path, fd, base, fsz});

    const uint8_t* ptr = static_cast<const uint8_t*>(base);
    static constexpr uint8_t kMagic[8] = {'F','R','K','1',0,1,0,0};
    if (std::memcmp(ptr, kMagic, 8) != 0) {
        throw std::runtime_error("Invalid FRK1 magic in " + path);
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, ptr + 8, 8);
    if (hlen == 0 || 88 + hlen > fsz) {
        throw std::runtime_error("Corrupt FRK1 header length in " + path);
    }
    JsonVal hdr = JsonParser::parse(reinterpret_cast<const char*>(ptr + 88), (size_t)hlen);
    uint64_t align = hdr.has("payload_alignment") ? (uint64_t)hdr.at("payload_alignment").as_int() : 4096ULL;
    if (align == 0) align = 128ULL;
    const uint64_t payload_base = ((88ULL + hlen + align - 1ULL) / align) * align;

    metadata_["frk1_format"] = "1";
    metadata_["frk1_path"] = path;

    auto map_dtype = [](const std::string& dt) -> std::string {
        if (dt == "bfloat16") return "BF16";
        if (dt == "float32") return "F32";
        if (dt == "float16") return "F16";
        if (dt == "uint8") return "U8";
        if (dt == "int32") return "I32";
        if (dt == "int64") return "I64";
        return "U8";
    };

    const auto& arr = hdr.at("tensors").arr;
    size_t decoded_non_exp = 0, registered_exp = 0, registered_ple = 0;
    for (const auto& tm : arr) {
        const std::string name = tm.at("name").as_str();
        if (name.rfind("model.visual.", 0) == 0 || name.rfind("mtp.", 0) == 0) continue;
        const std::string mode_name = tm.at("mode_name").as_str();
        const double s_global = tm.has("s_global") ? tm.at("s_global").as_double(1.0) : 1.0;
        std::vector<int64_t> lshape;
        for (const auto& d : tm.at("logical_shape").arr) lshape.push_back(d.as_int());
        std::unordered_map<std::string, const JsonVal*> bmap;
        for (const auto& b : tm.at("blobs").arr) bmap[b.at("name").as_str()] = &b;
        const bool has_em = tm.has("extra_meta") && tm.at("extra_meta").type == JsonVal::Object;
        const uint64_t rot_seed =
            (tm.has("rot_seed") && tm.at("rot_seed").type == JsonVal::Number)
                ? (uint64_t)tm.at("rot_seed").as_int()
                : ((has_em && tm.at("extra_meta").has("rot_seed") &&
                    tm.at("extra_meta").at("rot_seed").type == JsonVal::Number)
                       ? (uint64_t)tm.at("extra_meta").at("rot_seed").as_int()
                       : 0ULL);
        const std::string storage = (has_em && tm.at("extra_meta").has("storage"))
                                        ? tm.at("extra_meta").at("storage").as_str()
                                        : "";
        size_t nelems = 1;
        for (int64_t d : lshape) nelems *= (size_t)d;
        const size_t cols = lshape.empty() ? 0 : (size_t)lshape.back();
        const size_t rows = (cols > 0) ? (nelems / cols) : 0;

        auto mk_blob_view = [&](const JsonVal* b) -> TensorView {
            TensorView tv;
            const uint64_t off = payload_base + (uint64_t)b->at("rel_offset").as_int();
            tv.data = ptr + off;
            tv.nbytes = (size_t)b->at("nbytes").as_int();
            tv.dtype = map_dtype(b->at("dtype").as_str());
            for (const auto& d : b->at("shape").arr) tv.shape.push_back(d.as_int());
            tv.file_idx = file_idx;
            tv.file_off = off;
            return tv;
        };

        if (name.size() > 18 &&
            (name.ends_with(".layer_multipliers") || name.ends_with(".ngram_heads_offsets") ||
             name.ends_with(".ngram_heads_vocab_sizes"))) {
            // Preserve exact int64 PLE hash metadata if present; skip lossy BF16-cast copies.
            if (!tm.at("blobs").arr.empty() && tm.at("blobs").arr[0].at("dtype").as_str() == "int64") {
                TensorView tv = mk_blob_view(&tm.at("blobs").arr[0]);
                tv.shape = lshape;
                tensors_[name] = std::move(tv);
            }
            continue;
        }

        // 1. PLE GateRQ 4-bit shards -> zero-copy mmap views
        if (name.find("ngram_embedding.shard_") != std::string::npos) {
            if (bmap.count("w_packed") && bmap.count("w_scales")) {
                tensors_[name + ".frk1_w_packed"] = mk_blob_view(bmap["w_packed"]);
                tensors_[name + ".frk1_w_scales"] = mk_blob_view(bmap["w_scales"]);
                ++registered_ple;
            }
            continue;
        }

        // 2. 3D Routed MoE experts (.mlp.experts.* or .feed_forward.experts.*) -> zero-copy packed mmap views for direct GPU upload
        if (name.find(".experts.") != std::string::npos) {
            if (mode_name == "MODE_N_NVFP4" && bmap.count("w_packed") && bmap.count("w_scales")) {
                tensors_[name + ".frk1_w_packed"] = mk_blob_view(bmap["w_packed"]);
                tensors_[name + ".frk1_w_scales"] = mk_blob_view(bmap["w_scales"]);
                metadata_[name + ".frk1_mode"] = "nvfp4";
                metadata_[name + ".frk1_s_global"] = std::to_string(s_global);
                metadata_[name + ".frk1_rows"] = std::to_string(rows);
                metadata_[name + ".frk1_cols"] = std::to_string(cols);
                ++registered_exp;
                continue;
            }
            if ((mode_name == "MODE_M_MXFP4_H32" || mode_name == "MODE_M_MXFP6_H32") &&
                bmap.count("w_packed") && bmap.count("w_scales")) {
                const bool is_6b = (mode_name == "MODE_M_MXFP6_H32");
                tensors_[name + ".frk1_w_packed"] = mk_blob_view(bmap["w_packed"]);
                tensors_[name + ".frk1_w_scales"] = mk_blob_view(bmap["w_scales"]);
                metadata_[name + ".frk1_mode"] = is_6b ? "mxfp6_h32" : "mxfp4_h32";
                metadata_[name + ".frk1_rot_seed"] = std::to_string(rot_seed);
                metadata_[name + ".frk1_rows"] = std::to_string(rows);
                metadata_[name + ".frk1_cols"] = std::to_string(cols);
                ++registered_exp;
                continue;
            }
            if (storage == "linear_compensator" && bmap.count("a_weight") && bmap.count("b_weight")) {
                tensors_[name + ".frk1_comp_a"] = mk_blob_view(bmap["a_weight"]);
                tensors_[name + ".frk1_comp_b"] = mk_blob_view(bmap["b_weight"]);
                const double sc = (has_em && tm.at("extra_meta").has("scale"))
                                      ? tm.at("extra_meta").at("scale").as_double(s_global)
                                      : s_global;
                metadata_[name + ".frk1_comp_scale"] = std::to_string(sc);
                ++decoded_non_exp;
                continue;
            }
            if (storage == "fp8_row" && bmap.count("w_fp8") && bmap.count("w_scales")) {
                tensors_[name + ".frk1_w_fp8"] = mk_blob_view(bmap["w_fp8"]);
                tensors_[name + ".frk1_w_scales"] = mk_blob_view(bmap["w_scales"]);
                metadata_[name + ".frk1_mode"] = "fp8_row";
                metadata_[name + ".frk1_rows"] = std::to_string(rows);
                metadata_[name + ".frk1_cols"] = std::to_string(cols);
                ++registered_exp;
                continue;
            }
            if ((mode_name == "MODE_C_SLAB" || mode_name == "MODE_C_TRELLIS_3B") &&
                bmap.count("slab_payload") && bmap.count("row_scales")) {
                const TensorView v_p = mk_blob_view(bmap["slab_payload"]);
                const TensorView v_s = mk_blob_view(bmap["row_scales"]);
                const int n16 = (has_em && tm.at("extra_meta").has("n16")) ? (int)tm.at("extra_meta").at("n16").as_int() : 48;
                const int magic = (has_em && tm.at("extra_meta").has("magic")) ? (int)tm.at("extra_meta").at("magic").as_int() : 0x3600;
                const int stride = (has_em && tm.at("extra_meta").has("slab_stride_bytes"))
                                       ? (int)tm.at("extra_meta").at("slab_stride_bytes").as_int()
                                       : (v_p.shape.size() >= 2 ? (int)v_p.shape[1] : (int)v_p.nbytes);
                const int unpadded = (has_em && tm.at("extra_meta").has("unpadded_expert_bytes"))
                                         ? (int)tm.at("extra_meta").at("unpadded_expert_bytes").as_int()
                                         : stride;
                tensors_[name + ".frk1_mc_payload"] = v_p;
                tensors_[name + ".frk1_mc_scales"]  = v_s;
                metadata_[name + ".frk1_mode"]      = "mode_c";
                metadata_[name + ".frk1_mc_n16"]    = std::to_string(n16);
                metadata_[name + ".frk1_mc_stride"] = std::to_string(stride);
                metadata_[name + ".frk1_mc_meta"]   = std::to_string(n16) + "," + std::to_string(stride) + "," +
                                                      std::to_string(unpadded) + "," + std::to_string(magic);
                metadata_[name + ".frk1_rows"] = std::to_string(rows);
                metadata_[name + ".frk1_cols"] = std::to_string(cols);
                ++registered_exp;
                continue;
            }
        }

        // 3. Non-expert tensors -> direct mmap view for raw, or zero-copy lazy virtuals
        //    (avoids eager multi-GB CPU decode when open_dir is called for census/inspection!)
        if (storage == "raw" && !tm.at("blobs").arr.empty()) {
            const JsonVal* b0 = &tm.at("blobs").arr[0];
            TensorView tv = mk_blob_view(b0);
            tv.shape = lshape;
            // Lazily convert FP32 linear weights/routers to BF16 while preserving genuine FP32 tensors.
            const bool keep_f32 =
                (name.find("A_log") != std::string::npos) ||
                (name.find("dt_bias") != std::string::npos) ||
                (name.find("attn_res") != std::string::npos) ||
                (name.find("cross_pass") != std::string::npos) ||
                (name.find("router_biases") != std::string::npos) ||
                (name.find("qscale_weight") != std::string::npos) ||
                (name.find("_amax") != std::string::npos) ||
                (name.find("_denominator") != std::string::npos) ||
                (name.size() >= 5 && name.compare(name.size() - 5, 5, ".bias") == 0);
            if (tv.dtype == "F32" && !keep_f32) {
                const uint8_t* src_raw = tv.data;
                const size_t n = tv.nbytes / 4;
                add_virtual(name, "BF16", lshape, n * 2, [src_raw, n](void* dst_v) {
                    const float* src_f = reinterpret_cast<const float*>(src_raw);
                    uint16_t* dst_b = reinterpret_cast<uint16_t*>(dst_v);
                    for (size_t i = 0; i < n; ++i) dst_b[i] = frk1::f32_to_bf16_rn(src_f[i]);
                });
                continue;
            }
            tensors_[name] = std::move(tv);
            continue;
        }

        if (storage == "linear_compensator" && bmap.count("a_weight") && bmap.count("b_weight")) {
            tensors_[name + ".frk1_comp_a"] = mk_blob_view(bmap["a_weight"]);
            tensors_[name + ".frk1_comp_b"] = mk_blob_view(bmap["b_weight"]);
            const double sc = (has_em && tm.at("extra_meta").has("scale"))
                                  ? tm.at("extra_meta").at("scale").as_double(s_global)
                                  : s_global;
            metadata_[name + ".frk1_comp_scale"] = std::to_string(sc);
            ++decoded_non_exp;
            continue;
        }

        if (storage == "fp8_row" && bmap.count("w_fp8") && bmap.count("w_scales")) {
            const TensorView v_w = mk_blob_view(bmap["w_fp8"]);
            const TensorView v_s = mk_blob_view(bmap["w_scales"]);
            // Expose zero-copy raw FP8 + FP32 row scales so Qwen4Engine can load dense=8b W8A16 INT8
            // and HC INT8-g32 directly from mmap with zero BF16 intermediate!
            tensors_[name + ".frk1_w_fp8"]    = v_w;
            tensors_[name + ".frk1_w_scales"] = v_s;
            const uint8_t* w_ptr = v_w.data;
            const float*   s_ptr = reinterpret_cast<const float*>(v_s.data);
            const size_t rows = (size_t)lshape[0];
            const size_t cols = nelems / std::max<size_t>(1, rows);
            add_virtual(name, "BF16", lshape, nelems * 2, [w_ptr, s_ptr, rows, cols](void* dst_v) {
                frk1::decode_fp8_row_to_bf16(w_ptr, s_ptr, rows, cols, reinterpret_cast<uint16_t*>(dst_v));
            });
            ++decoded_non_exp;
        } else if (mode_name == "MODE_N_NVFP4" && bmap.count("w_packed") && bmap.count("w_scales")) {
            const TensorView v_p = mk_blob_view(bmap["w_packed"]);
            const TensorView v_s = mk_blob_view(bmap["w_scales"]);
            tensors_[name + ".frk1_w_packed"] = v_p;
            tensors_[name + ".frk1_w_scales"] = v_s;
            metadata_[name + ".frk1_s_global"] = std::to_string(s_global);
            const uint8_t* p_ptr = v_p.data;
            const uint8_t* s_ptr = v_s.data;
            const float sg_f = (float)s_global;
            const size_t rows = (size_t)lshape[0];
            const size_t cols = nelems / std::max<size_t>(1, rows);
            add_virtual(name, "BF16", lshape, nelems * 2, [p_ptr, s_ptr, sg_f, rows, cols](void* dst_v) {
                frk1::decode_nvfp4_to_bf16(p_ptr, s_ptr, sg_f, rows, cols, reinterpret_cast<uint16_t*>(dst_v));
            });
            ++decoded_non_exp;
        } else if (mode_name == "ZIPF_MCKP_VOCAB") {
            const auto& em = tm.at("extra_meta");
            const auto& offs = em.at("tier_offsets").arr;
            const size_t o0 = (size_t)offs[0].as_int();
            const size_t o1 = (size_t)offs[1].as_int();
            const size_t o2 = (size_t)offs[2].as_int();
            const bool t0_fp8 = em.has("tier0_dtype") && em.at("tier0_dtype").as_str() == "fp8";
            const bool t1_nv  = !em.has("tier1_mode") || em.at("tier1_mode").as_str() == "nvfp4";
            const size_t t1_gs = em.has("tier1_group_size") ? (size_t)em.at("tier1_group_size").as_int() : 16;
            const TensorView v_perm = mk_blob_view(bmap["perm"]);
            const TensorView v_t0w  = mk_blob_view(bmap["tier0_weight"]);
            const bool has_t0s = bmap.count("tier0_scales") > 0;
            const bool has_t1p = bmap.count("tier1_packed") > 0;
            const bool has_t1s = bmap.count("tier1_scales") > 0;
            const TensorView v_t0s = has_t0s ? mk_blob_view(bmap["tier0_scales"]) : TensorView{};
            const TensorView v_t1p = has_t1p ? mk_blob_view(bmap["tier1_packed"]) : TensorView{};
            const TensorView v_t1s = has_t1s ? mk_blob_view(bmap["tier1_scales"]) : TensorView{};
            if (has_t0s && has_t1p && has_t1s && o0 == 0 && o1 > 0 && o2 > o1) {
                tensors_[name + ".frk1_zipf_perm"] = v_perm;
                tensors_[name + ".frk1_zipf_t0_w"] = v_t0w;
                tensors_[name + ".frk1_zipf_t0_s"] = v_t0s;
                tensors_[name + ".frk1_zipf_t1_p"] = v_t1p;
                tensors_[name + ".frk1_zipf_t1_s"] = v_t1s;
                metadata_[name + ".frk1_zipf_n0"] = std::to_string(o1 - o0);
                metadata_[name + ".frk1_zipf_n1"] = std::to_string(o2 - o1);
                metadata_[name + ".frk1_zipf_t0_fp8"] = t0_fp8 ? "1" : "0";
                metadata_[name + ".frk1_zipf_t1_nvfp4"] = t1_nv ? "1" : "0";
                metadata_[name + ".frk1_s_global"] = std::to_string(s_global);
            }
            const int32_t* perm_p = reinterpret_cast<const int32_t*>(v_perm.data);
            const uint8_t* t0w_p  = v_t0w.data;
            const float*   t0s_p  = has_t0s ? reinterpret_cast<const float*>(v_t0s.data) : nullptr;
            const uint8_t* t1p_p  = has_t1p ? v_t1p.data : nullptr;
            const uint8_t* t1s_p  = has_t1s ? v_t1s.data : nullptr;
            const size_t v_rows = (size_t)lshape[0];
            const size_t v_hid  = (size_t)lshape[1];
            const float  sg_f   = (float)s_global;
            add_virtual(name, "BF16", lshape, nelems * 2,
                        [v_rows, v_hid, perm_p, o0, o1, o2, t0w_p, t0s_p, t0_fp8, t1p_p, t1s_p, sg_f, t1_nv, t1_gs](void* dst_v) {
                frk1::decode_zipf_mckp_vocab_to_bf16(
                    v_rows, v_hid, perm_p, o0, o1, o2, t0w_p, t0s_p, t0_fp8,
                    t1p_p, t1s_p, sg_f, t1_nv, t1_gs, reinterpret_cast<uint16_t*>(dst_v));
            });
            ++decoded_non_exp;
        } else if ((mode_name == "MODE_C_SLAB" || mode_name == "MODE_C_TRELLIS_3B") &&
                   bmap.count("slab_payload") && bmap.count("row_scales")) {
            const TensorView v_p = mk_blob_view(bmap["slab_payload"]);
            const TensorView v_s = mk_blob_view(bmap["row_scales"]);
            const int n16 = (has_em && tm.at("extra_meta").has("n16")) ? (int)tm.at("extra_meta").at("n16").as_int() : 48;
            const int magic = (has_em && tm.at("extra_meta").has("magic")) ? (int)tm.at("extra_meta").at("magic").as_int() : 0x3600;
            const int stride = (has_em && tm.at("extra_meta").has("slab_stride_bytes"))
                                   ? (int)tm.at("extra_meta").at("slab_stride_bytes").as_int()
                                   : (v_p.shape.size() >= 2 ? (int)v_p.shape[1] : (int)v_p.nbytes);
            const int unpadded = (has_em && tm.at("extra_meta").has("unpadded_expert_bytes"))
                                     ? (int)tm.at("extra_meta").at("unpadded_expert_bytes").as_int()
                                     : stride;
            tensors_[name + ".frk1_mc_payload"] = v_p;
            tensors_[name + ".frk1_mc_scales"]  = v_s;
            metadata_[name + ".frk1_mode"]      = "mode_c";
            metadata_[name + ".frk1_mc_n16"]    = std::to_string(n16);
            metadata_[name + ".frk1_mc_stride"] = std::to_string(stride);
            metadata_[name + ".frk1_mc_meta"]   = std::to_string(n16) + "," + std::to_string(stride) + "," +
                                                  std::to_string(unpadded) + "," + std::to_string(magic);
            const uint8_t*  p_ptr = v_p.data;
            const uint16_t* s_ptr = reinterpret_cast<const uint16_t*>(v_s.data);
            const size_t rows = (size_t)lshape[0];
            const size_t cols = nelems / std::max<size_t>(1, rows);
            const size_t stride_sz = (size_t)stride;
            add_virtual(name, "BF16", lshape, nelems * 2, [p_ptr, s_ptr, rows, cols, n16, stride_sz](void* dst_v) {
                frk1::decode_mode_c_to_bf16(p_ptr, s_ptr, rows, cols, n16, stride_sz, reinterpret_cast<uint16_t*>(dst_v));
            });
            ++decoded_non_exp;
        } else if ((mode_name == "MODE_M_MXFP4_H32" || mode_name == "MODE_M_MXFP6_H32") &&
                   bmap.count("w_packed") && bmap.count("w_scales")) {
            const bool is_6b = (mode_name == "MODE_M_MXFP6_H32");
            const TensorView v_p = mk_blob_view(bmap["w_packed"]);
            const TensorView v_s = mk_blob_view(bmap["w_scales"]);
            tensors_[name + ".frk1_w_packed"] = v_p;
            tensors_[name + ".frk1_w_scales"] = v_s;
            metadata_[name + ".frk1_mode"] = is_6b ? "mxfp6_h32" : "mxfp4_h32";
            metadata_[name + ".frk1_rot_seed"] = std::to_string(rot_seed);
            const uint8_t* p_ptr = v_p.data;
            const uint8_t* s_ptr = v_s.data;
            add_virtual(name, "BF16", lshape, nelems * 2, [p_ptr, s_ptr, rows, cols, rot_seed, is_6b](void* dst_v) {
                if (is_6b) {
                    frk1::decode_mxfp6_h32_to_bf16(p_ptr, s_ptr, (int64_t)rot_seed, rows, cols,
                                                   reinterpret_cast<uint16_t*>(dst_v));
                } else {
                    frk1::decode_mxfp4_h32_to_bf16(p_ptr, s_ptr, (int64_t)rot_seed, rows, cols,
                                                   reinterpret_cast<uint16_t*>(dst_v));
                }
            });
            ++decoded_non_exp;
        } else if (mode_name == "MODE_N_INT4_G128" && bmap.count("w_packed") && bmap.count("w_scales")) {
            const TensorView v_p = mk_blob_view(bmap["w_packed"]);
            const TensorView v_s = mk_blob_view(bmap["w_scales"]);
            const uint8_t*  p_ptr = v_p.data;
            const uint16_t* s_ptr = reinterpret_cast<const uint16_t*>(v_s.data);
            const size_t rows = (size_t)lshape[0];
            const size_t cols = nelems / std::max<size_t>(1, rows);
            const size_t gs = tm.has("group_size") ? (size_t)tm.at("group_size").as_int() : 128;
            add_virtual(name, "BF16", lshape, nelems * 2, [p_ptr, s_ptr, rows, cols, gs](void* dst_v) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(dst_v);
                for (size_t r = 0; r < rows; ++r) {
                    frk1::decode_int4_uint4b8_row_to_bf16(
                        p_ptr + r * (cols >> 1), s_ptr + r * (cols / gs), cols, gs, dst + r * cols);
                }
            });
            ++decoded_non_exp;
        }
    }
    std::fprintf(stderr, "[FRK1] Opened %s (%.2f GiB): %zu spine lazy/zero-copy, %zu expert slabs zero-copy, %zu PLE shards\n",
                 path.c_str(), (double)fsz / (1024.0 * 1024.0 * 1024.0),
                 decoded_non_exp, registered_exp, registered_ple);
}

void SafetensorsStore::open_file(const std::string& path) {
    {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open safetensors shard: " + path);
#if defined(_WIN32)
        struct _stat64 st{};
        if (_fstat64(fd, &st) != 0) { close(fd); throw std::runtime_error("fstat failed: " + path); }
#else
        struct stat st{};
        if (fstat(fd, &st) != 0) { close(fd); throw std::runtime_error("fstat failed: " + path); }
#endif
        if (st.st_size < 8) { close(fd); throw std::runtime_error("Truncated safetensors (<8 B): " + path); }
        size_t fsz = (size_t)st.st_size;
        void* base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { close(fd); throw std::runtime_error("mmap failed: " + path); }
        madvise(base, fsz, MADV_SEQUENTIAL);
        files_.push_back({path, fd, base, fsz});

        const uint8_t* ptr = static_cast<const uint8_t*>(base);
        uint64_t hlen = 0;
        std::memcpy(&hlen, ptr, 8);
        if (hlen > fsz - 8) {
            throw std::runtime_error("Corrupt safetensors header length in " + path);
        }
        JsonVal hdr = JsonParser::parse(reinterpret_cast<const char*>(ptr + 8), (size_t)hlen);
        if (hdr.type != JsonVal::Object) {
            throw std::runtime_error("safetensors header is not a JSON object in " + path);
        }
        const uint8_t* data_base = ptr + 8 + hlen;
        const uint64_t data_sz = (uint64_t)(fsz - 8 - hlen);

        if (hdr.has("__metadata__") && hdr.at("__metadata__").type == JsonVal::Object) {
            for (const auto& mv : hdr.at("__metadata__").obj) {
                if (mv.second.type == JsonVal::String) metadata_[mv.first] = mv.second.str;
                else if (mv.second.type == JsonVal::Number) metadata_[mv.first] = std::to_string(mv.second.i64);
            }
        }
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            const auto& info = kv.second;
            if (info.type != JsonVal::Object) {
                throw std::runtime_error("safetensors tensor entry is not a JSON object: " + kv.first);
            }
            // Fail closed on field types. JsonVal::as_int()/as_str() coerce (a string or a fraction becomes a
            // number, a non-string dtype becomes ""), which would turn a structurally invalid header into an
            // accepted tensor with invented dimensions.
            const JsonVal& dtv = info.at("dtype");
            if (dtv.type != JsonVal::String || dtv.str.empty()) {
                throw std::runtime_error("safetensors tensor '" + kv.first + "' has a non-string or empty dtype");
            }
            TensorView tv;
            tv.dtype = dtv.str;
            size_t item_sz = dtype_itemsize(tv.dtype);

            const JsonVal& shp = info.at("shape");
            if (shp.type != JsonVal::Array) {
                throw std::runtime_error("safetensors tensor '" + kv.first + "' shape is not an array");
            }
            size_t numel = 1;
            for (const auto& d : shp.arr) {
                int64_t dim = d.req_int("shape of " + kv.first);
                if (dim < 0) throw std::runtime_error("Negative shape dim in tensor: " + kv.first);
                if (dim > 0 && numel > std::numeric_limits<size_t>::max() / (size_t)dim) {
                    throw std::runtime_error("Shape overflow in tensor: " + kv.first);
                }
                numel *= (size_t)dim;
                tv.shape.push_back(dim);
            }
            if (numel > std::numeric_limits<size_t>::max() / item_sz) {
                throw std::runtime_error("Byte size overflow in tensor: " + kv.first);
            }
            size_t expected_bytes = numel * item_sz;

            const auto& offs = info.at("data_offsets");
            if (offs.type != JsonVal::Array || offs.arr.size() != 2) {
                throw std::runtime_error("Invalid data_offsets array size in tensor: " + kv.first);
            }
            int64_t off0_s = offs.arr[0].req_int("data_offsets[0] of " + kv.first);
            int64_t off1_s = offs.arr[1].req_int("data_offsets[1] of " + kv.first);
            if (off0_s < 0 || off1_s < off0_s || (uint64_t)off1_s > data_sz) {
                throw std::runtime_error("Out-of-bounds data_offsets in tensor: " + kv.first);
            }
            uint64_t off0 = (uint64_t)off0_s;
            uint64_t off1 = (uint64_t)off1_s;
            tv.data = data_base + off0;
            tv.nbytes = (size_t)(off1 - off0);
            tv.file_idx = (uint32_t)(files_.size() - 1);
            tv.file_off = 8 + hlen + off0;
            if (tv.nbytes != expected_bytes) {
                throw std::runtime_error("Byte size mismatch in tensor " + kv.first +
                                         ": offsets=" + std::to_string(tv.nbytes) +
                                         " expected=" + std::to_string(expected_bytes));
            }
            auto [it, inserted] = tensors_.emplace(kv.first, std::move(tv));
            if (!inserted) {
                throw std::runtime_error("Duplicate tensor across shards: " + kv.first);
            }
        }
    }
}

const TensorView& SafetensorsStore::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor in safetensors: " + name);
    return it->second;
}

XeFitqDetectResult detect_xefitq_format(const SafetensorsStore& st) {
    XeFitqDetectResult res;
    auto fail = [&](std::string msg) -> XeFitqDetectResult {
        res.tag = QuantFormatTag::Unknown;
        res.wire_ver_u32 = 0;
        res.is_canonical_kroq = false;
        res.wire_magic.clear();
        res.error = std::move(msg);
        return res;
    };
    auto ends_with = [](const std::string& s, const char* suf) -> bool {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };
    auto meta_val = [&](const char* key) -> std::string {
        auto it = st.metadata().find(key);
        return it == st.metadata().end() ? std::string{} : it->second;
    };

    const std::string qm = meta_val("quant_method");
    const std::string ft = meta_val("format_type");
    const std::string wv = meta_val("wire_ver");
    const std::string kv = meta_val("kroq_version");

    uint32_t meta_ver = 0;
    bool meta_claims_kroq = false;
    bool meta_conflicts = false;
    if (!kv.empty()) {
        if (kv == "1.0" || kv == "1" || kv == "4.1" || kv == "41") {
            meta_claims_kroq = true;
            meta_ver = kXeFitqV4WireVer41;
        } else {
            return fail("KroQ fail-closed: unsupported metadata kroq_version='" + kv + "'");
        }
    }
    if (qm == "kroq" || qm == "kroq_v1" || qm == "kroq_v1.0" ||
        ft == "kroq" || ft == "kroq_v1" || ft == "kroq_wire_v1" ||
        qm == "xefitq_v4p1" || ft == "xefitq_wire_v4p1") {
        meta_claims_kroq = true;
        meta_ver = kXeFitqV4WireVer41;
    } else if (qm == "xefitq_v4" || qm == "xefitq" || ft == "xefitq_wire_v4") {
        meta_claims_kroq = true;
        if (meta_ver == 0) meta_ver = kXeFitqV4WireVer40;
    } else if (!qm.empty()) {
        meta_conflicts = true;
    }
    if (!wv.empty() && meta_claims_kroq) {
        uint32_t parsed_wv = 0;
        if (wv == "1" || wv == "1.0" || wv == "4.1" || wv == "41") parsed_wv = kXeFitqV4WireVer41;
        else if (wv == "4.0" || wv == "4" || wv == "40") parsed_wv = kXeFitqV4WireVer40;
        else return fail("KroQ fail-closed: unsupported metadata wire_ver='" + wv + "'");
        if (meta_ver != 0 && parsed_wv != meta_ver) {
            return fail("KroQ fail-closed: metadata quant_method/format_type conflicts with wire_ver='" + wv + "'");
        }
        meta_ver = parsed_wv;
    }

    size_t linear_headers = 0, zipf_headers = 0;
    bool has_exl3_trellis = false, has_legacy_packed_words = false, has_warped_lut = false;
    bool any_zeroslm = false;
    bool any_canonical_kroq = false;
    uint32_t hdr_ver = 0;
    std::string first_linear_magic, first_zipf_magic;

    for (const auto& [name, tv] : st.tensors()) {
        if (ends_with(name, ".trellis")) has_exl3_trellis = true;
        if (ends_with(name, ".packed_words") || name == "packed_words") has_legacy_packed_words = true;
        if (ends_with(name, ".xefitq_v4.warped_lut_s8") || name == "xefitq_v4.warped_lut_s8" ||
            ends_with(name, ".kroq_v1.warped_lut_s8") || ends_with(name, ".kroq.warped_lut_s8")) {
            has_warped_lut = true;
            if (tv.nbytes != 256u) {
                return fail("KroQ fail-closed: warped_lut_s8 '" + name + "' has " +
                            std::to_string(tv.nbytes) + " bytes (expected 256)");
            }
            continue;
        }
        if (ends_with(name, ".kroq_v1.header") || ends_with(name, ".kroq.header") ||
            ends_with(name, ".xefitq_v4p1.header") || ends_with(name, ".xefitq_v4.header") ||
            ends_with(name, ".xefitq.header")) {
            if (tv.nbytes != kXeFitqV4HeaderWords * sizeof(uint32_t)) {
                return fail("KroQ fail-closed: header '" + name + "' has " +
                            std::to_string(tv.nbytes) + " bytes (expected 48)");
            }
            std::array<uint32_t, kXeFitqV4HeaderWords> words{};
            if (SafetensorsStore::is_virtual(tv)) st.read_tensor(tv, words.data());
            else std::memcpy(words.data(), tv.data, words.size() * sizeof(uint32_t));
            XeFitqV4Header parsed{};
            std::string herr;
            if (!parse_xefitq_v4_header(words, parsed, &herr)) {
                return fail("KroQ fail-closed: invalid header '" + name + "': " + herr);
            }
            if (hdr_ver == 0) hdr_ver = parsed.wire_ver_u32;
            else if (hdr_ver != parsed.wire_ver_u32) {
                return fail("KroQ fail-closed: mixed wire_ver headers in store (" +
                            std::to_string(hdr_ver) + " vs " + std::to_string(parsed.wire_ver_u32) + ")");
            }
            if (parsed.zeroslm_3600()) any_zeroslm = true;
            if (parsed.is_canonical_kroq()) any_canonical_kroq = true;
            if (first_linear_magic.empty()) first_linear_magic = parsed.magic_name();
            ++linear_headers;
            continue;
        }
        if (ends_with(name, ".kroq_v1_zipf.header") || ends_with(name, ".kroq_zipf.header") ||
            ends_with(name, ".kroq.zipf.header") || ends_with(name, ".krz1.header") ||
            ends_with(name, ".xefitq_v4p1_zipf.header") || ends_with(name, ".xefitq_zipf.header") ||
            ends_with(name, ".xez4.header")) {
            if (tv.nbytes < 32u || (tv.nbytes % 4u) != 0u) {
                return fail("KroQ fail-closed: Zipf header '" + name + "' invalid size " + std::to_string(tv.nbytes));
            }
            std::vector<uint32_t> zwords(tv.nbytes / sizeof(uint32_t), 0u);
            if (SafetensorsStore::is_virtual(tv)) st.read_tensor(tv, zwords.data());
            else std::memcpy(zwords.data(), tv.data, tv.nbytes);
            if (!is_kroq_zipf_magic(zwords[0])) {
                return fail("KroQ fail-closed: Zipf header '" + name + "' bad magic (expected KRZ1 or legacy XEZ4)");
            }
            const bool is_krz1 = (zwords[0] == kKroqMagicKrz1);
            const bool valid_ver = is_krz1
                ? (zwords[1] == kKroqWireVer1 || zwords[1] == kXeFitqV4WireVer41)
                : (zwords[1] == kXeFitqV4WireVer40Raw || zwords[1] == kXeFitqV4WireVer40 || zwords[1] == kXeFitqV4WireVer41);
            if (!valid_ver) {
                return fail("KroQ fail-closed: Zipf header '" + name + "' unsupported wire_ver");
            }
            if (is_krz1) any_canonical_kroq = true;
            if (first_zipf_magic.empty()) first_zipf_magic = kroq_magic_name(zwords[0]);
            res.has_zipf_lmhead = true;
            ++zipf_headers;
        }
    }

    const bool has_any_kroq = meta_claims_kroq || linear_headers > 0 || zipf_headers > 0 || has_warped_lut;
    if (!has_any_kroq) {
        if (has_legacy_packed_words) {
            return fail("KroQ fail-closed: legacy scalar packed_words checkpoint is unsupported");
        }
        if (has_exl3_trellis) res.tag = QuantFormatTag::Exl3Mul1;
        else if (st.num_tensors() > 0) res.tag = QuantFormatTag::Native;
        else res.tag = QuantFormatTag::Unknown;
        return res;
    }

    if (meta_conflicts) {
        return fail("KroQ fail-closed: conflicting metadata quant_method='" + qm + "' with KroQ tensors");
    }
    if (has_legacy_packed_words) {
        return fail("KroQ fail-closed: legacy scalar packed_words tensor present in KroQ checkpoint");
    }
    if (linear_headers == 0 && zipf_headers == 0) {
        return fail("KroQ fail-closed: metadata/LUT claims KroQ but no *.kroq*.header or *.xefitq_v4*.header tensor found");
    }
    const uint32_t final_ver = (hdr_ver != 0) ? hdr_ver : (meta_ver != 0 ? meta_ver : kXeFitqV4WireVer41);
    if (meta_ver != 0 && hdr_ver != 0 && meta_ver != hdr_ver) {
        return fail("KroQ fail-closed: metadata wire_ver (" + std::to_string(meta_ver) +
                    ") conflicts with tensor headers (" + std::to_string(hdr_ver) + ")");
    }
    res.wire_ver_u32 = final_ver;
    res.tag = (final_ver == kXeFitqV4WireVer41) ? QuantFormatTag::XeFitqV4p1 : QuantFormatTag::XeFitqV4;
    res.zeroslm_3600 = any_zeroslm || (final_ver == kXeFitqV4WireVer41 && !has_warped_lut);
    res.is_canonical_kroq = any_canonical_kroq;
    res.wire_magic = !first_linear_magic.empty() ? first_linear_magic : first_zipf_magic;
    return res;
}

XeFitqDetectResult detect_xefitq_format_or_throw(const SafetensorsStore& st) {
    XeFitqDetectResult res = detect_xefitq_format(st);
    if (!res.ok()) throw std::runtime_error(res.error);
    return res;
}

} // namespace xe2
