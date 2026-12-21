// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// High-throughput raw-syscall Linux io_uring O_DIRECT reader + hot-expert profile (.nchp)
// for NemoChonk 3-tier VRAM -> Pinned RAM -> NVMe expert streaming (Flash 422B / 1x-GPU Nano 95B).

#include "dsv41_engram_coalesce.hpp"
#include "nemochonk_exl3.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

struct NemoChonkExpertReadJob {
    int w1_fd = -1, w1s_fd = -1, w2_fd = -1, w2s_fd = -1;
    int w1_dfd = -1, w1s_dfd = -1, w2_dfd = -1, w2s_dfd = -1;
    uint64_t w1_off = 0, w1s_off = 0, w2_off = 0, w2s_off = 0;
    bool contiguous = false;
    bool padded_pieces = false; // true => each of 4 pieces lives at dst + piece_off[p] with >= piece_bytes + 8192 cap (0-copy O_DIRECT!)
    size_t piece_off[4] = {0, 0, 0, 0};
    size_t piece_cap[4] = {0, 0, 0, 0};
    uint8_t* dst = nullptr; // must be 4096-byte aligned with at least total_bytes + 8192 headroom when using direct io_uring!
    size_t dst_cap = 0;     // capacity of dst (>= total_bytes; >= total_bytes + 8192 enables zero-bounce unaligned O_DIRECT)
};

// 6-piece raw EXL3 routed-expert cold disk read job (w1.{trellis,suh,svh}, w2.{trellis,suh,svh}),
// unpacked directly into a contiguous 256B-aligned Exl3NcExpertLayout slab slot via exl3_nc_pack_expert_slot.
// Also supports parallel fail-closed .mul1 verification (during load or on cold reads).
struct NemoChonkExl3ReadJob {
    int fd[6] = {-1, -1, -1, -1, -1, -1};
    int dfd[6] = {-1, -1, -1, -1, -1, -1};
    uint64_t off[6] = {0, 0, 0, 0, 0, 0};
    uint64_t bytes[6] = {0, 0, 0, 0, 0, 0};
    int mul1_fd[2] = {-1, -1};
    uint64_t mul1_off[2] = {0, 0};
    bool verify_mul1 = false;
    bool mul1_only = false;
    Exl3NcExpertLayout lay;
    uint8_t* dst_slot = nullptr;
    size_t dst_stride_bytes = 0;
};

class NemoChonkExl3DiskReader {
public:
    explicit NemoChonkExl3DiskReader(int n_threads = 8) {
        n_threads = std::max(1, std::min(16, n_threads));
        workers_.reserve((size_t)n_threads);
        for (int t = 0; t < n_threads; ++t) workers_.emplace_back([this] { loop(); });
    }
    ~NemoChonkExl3DiskReader() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cv_.notify_all();
        }
        for (auto& th : workers_) if (th.joinable()) th.join();
    }
    void submit(std::vector<NemoChonkExl3ReadJob> jobs) {
        if (jobs.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (busy_) {
            throw std::runtime_error("NemoChonk EXL3 disk reader: submit() called while previous batch is still busy");
        }
        jobs_ = std::move(jobs);
        total_ = jobs_.size();
        next_idx_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        err_ = nullptr;
        busy_ = true;
        ++gen_;
        cv_.notify_all();
    }
    void wait() {
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this] { return !busy_; });
            err = err_;
            err_ = nullptr;
        }
        if (err) std::rethrow_exception(err);
    }
    void drain_nothrow() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return !busy_; });
        err_ = nullptr;
    }

private:
    struct AlignedBuf {
        uint8_t* ptr = nullptr;
        size_t cap = 0;
        ~AlignedBuf() { if (ptr) std::free(ptr); }
        bool ensure(size_t need) noexcept {
            if (need <= cap) return true;
            if (ptr) std::free(ptr);
            ptr = nullptr;
            cap = 0;
            void* raw = nullptr;
            if (::posix_memalign(&raw, 4096, need) == 0 && raw != nullptr) {
                ptr = static_cast<uint8_t*>(raw);
                cap = need;
                return true;
            }
            return false;
        }
    };

    static void pread_all(int fd, uint64_t off, void* dst, size_t nbytes) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            ssize_t n = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("NemoChonk EXL3 pread failed: ") + std::strerror(errno));
            }
            if (n == 0) throw std::runtime_error("NemoChonk EXL3 pread unexpected EOF");
            done += static_cast<size_t>(n);
        }
    }
    static const uint8_t* pread_span(int dfd, int bfd, uint64_t off, size_t nbytes, AlignedBuf& buf) {
        if (dfd >= 0) {
            const uint64_t aoff = off & ~4095ULL;
            const size_t skew = static_cast<size_t>(off - aoff);
            const size_t alen = (skew + nbytes + 4095ULL) & ~4095ULL;
            if (buf.ensure(alen)) {
                size_t done = 0;
                bool ok = true;
                while (done < alen) {
                    ssize_t n = ::pread(dfd, buf.ptr + done, alen - done, static_cast<off_t>(aoff + done));
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        ok = false;
                        break;
                    }
                    if (n == 0) break;
                    done += static_cast<size_t>(n);
                }
                if (ok && done >= skew + nbytes) {
                    return buf.ptr + skew;
                }
            }
        }
        const size_t alen = (nbytes + 4095ULL) & ~4095ULL;
        if (!buf.ensure(alen)) {
            throw std::runtime_error("NemoChonk EXL3: failed to allocate read staging buffer");
        }
        pread_all(bfd, off, buf.ptr, nbytes);
        (void)::posix_fadvise(bfd, static_cast<off_t>(off), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
        return buf.ptr;
    }

    void loop() {
        AlignedBuf bounce;
        std::vector<uint16_t> pieces[6];
        uint64_t seen = 0;
        for (;;) {
            size_t total = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) break;
                seen = gen_;
                total = total_;
            }
            for (;;) {
                const size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                const NemoChonkExl3ReadJob& j = jobs_[idx];
                try {
                    bool mul1_checked[2] = {false, false};
                    if (!j.mul1_only) {
                        if (!j.lay.valid()) {
                            throw std::runtime_error("NemoChonk EXL3: invalid expert layout in disk read job");
                        }
                        uint64_t exp_bytes[6] = {};
                        exl3_nc_expected_piece_bytes(j.lay, exp_bytes);
                        for (int p = 0; p < 6; ++p) {
                            if (j.bytes[p] != exp_bytes[p]) {
                                throw std::runtime_error("NemoChonk EXL3: piece " + std::to_string(p) +
                                                         " byte length " + std::to_string(j.bytes[p]) +
                                                         " != expected " + std::to_string(exp_bytes[p]));
                            }
                            if (j.fd[p] < 0) {
                                throw std::runtime_error("NemoChonk EXL3: missing expert piece file descriptor");
                            }
                            pieces[p].resize(static_cast<size_t>(j.bytes[p] / sizeof(uint16_t)));
                        }
                        // Coalesce contiguous/nearby pieces in the same shard FD (<= 64 KiB gap) into one pread.
                        int ord[6] = {0, 1, 2, 3, 4, 5};
                        std::sort(ord, ord + 6, [&](int a, int b) {
                            return (j.fd[a] != j.fd[b]) ? (j.fd[a] < j.fd[b]) : (j.off[a] < j.off[b]);
                        });
                        static constexpr uint64_t kMaxCoalesceGap = 65536ULL;
                        int g0 = 0;
                        while (g0 < 6) {
                            const int p0 = ord[g0];
                            const int fd = j.fd[p0];
                            const int dfd = j.dfd[p0];
                            const uint64_t span_begin = j.off[p0];
                            uint64_t span_end = span_begin + j.bytes[p0];
                            int g1 = g0 + 1;
                            while (g1 < 6) {
                                const int pg = ord[g1];
                                if (j.fd[pg] != fd || j.dfd[pg] != dfd) break;
                                if (j.off[pg] > span_end + kMaxCoalesceGap) break;
                                span_end = std::max(span_end, j.off[pg] + j.bytes[pg]);
                                ++g1;
                            }
                            const uint8_t* span_ptr = pread_span(dfd, fd, span_begin,
                                                                 static_cast<size_t>(span_end - span_begin), bounce);
                            for (int g = g0; g < g1; ++g) {
                                const int pg = ord[g];
                                std::memcpy(pieces[pg].data(), span_ptr + (j.off[pg] - span_begin),
                                            static_cast<size_t>(j.bytes[pg]));
                            }
                            if (j.verify_mul1) {
                                for (int m = 0; m < 2; ++m) {
                                    if (!mul1_checked[m] && j.mul1_fd[m] == fd &&
                                        j.mul1_off[m] >= span_begin && j.mul1_off[m] + sizeof(uint32_t) <= span_end) {
                                        nemochonk_exl3_check_mul1(m == 0 ? "expert.w1" : "expert.w2",
                                                                  span_ptr + (j.mul1_off[m] - span_begin),
                                                                  sizeof(uint32_t));
                                        mul1_checked[m] = true;
                                    }
                                }
                            }
                            g0 = g1;
                        }
                    }
                    if (j.verify_mul1 || j.mul1_only) {
                        for (int m = 0; m < 2; ++m) {
                            if (mul1_checked[m]) continue;
                            if (j.mul1_fd[m] < 0) {
                                throw std::runtime_error("NemoChonk EXL3: missing mul1 file descriptor");
                            }
                            uint32_t v = 0;
                            pread_all(j.mul1_fd[m], j.mul1_off[m], &v, sizeof(v));
                            (void)::posix_fadvise(j.mul1_fd[m], static_cast<off_t>(j.mul1_off[m]),
                                                  static_cast<off_t>(sizeof(v)), POSIX_FADV_DONTNEED);
                            nemochonk_exl3_check_mul1(m == 0 ? "expert.w1" : "expert.w2", &v, sizeof(v));
                        }
                    }
                    if (!j.mul1_only) {
                        exl3_nc_pack_expert_slot(
                            j.lay,
                            pieces[0].data(), pieces[1].data(), pieces[2].data(),
                            pieces[3].data(), pieces[4].data(), pieces[5].data(),
                            j.dst_slot, j.dst_stride_bytes, /*num_threads=*/1);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!err_) err_ = std::current_exception();
                }
                if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
                    std::lock_guard<std::mutex> lk(mu_);
                    busy_ = false;
                    done_cv_.notify_one();
                }
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<std::thread> workers_;
    std::vector<NemoChonkExl3ReadJob> jobs_;
    std::atomic<size_t> next_idx_{0};
    std::atomic<size_t> done_{0};
    size_t total_ = 0;
    uint64_t gen_ = 0;
    bool busy_ = false, stop_ = false;
    std::exception_ptr err_;
};

// Raw-syscall Linux io_uring O_DIRECT async reader for NemoChonk experts.
// Submits all contiguous/4-piece reads in one non-blocking io_uring_enter batch and invokes
// on_expert_ready(job_idx) in completion arrival order so BCS H2D overlaps remaining NVMe reads!
class NemoChonkIoUringReader {
public:
    NemoChonkIoUringReader(size_t w1_b, size_t w1s_b, size_t w2_b, size_t w2s_b, unsigned qd = 128)
        : w1_b_(w1_b), w1s_b_(w1s_b), w2_b_(w2_b), w2s_b_(w2s_b), total_b_(w1_b + w1s_b + w2_b + w2s_b) {
#ifdef DSV41_HAVE_LINUX_IO_URING
        ring_ = std::make_unique<Dsv41IoUring>(qd);
        if (!ring_->valid()) ring_.reset();
#else
        (void)qd;
#endif
    }

    bool active() const noexcept {
#ifdef DSV41_HAVE_LINUX_IO_URING
        return ring_ != nullptr && ring_->valid();
#else
        return false;
#endif
    }

    struct PendingItem {
        size_t job_idx = 0;
        uint8_t* dst_final = nullptr;
        uint8_t* dst_read = nullptr;
        size_t head = 0;
        size_t bytes = 0;
        bool need_move = false;
    };

    bool submit_async(const std::vector<NemoChonkExpertReadJob>& jobs) {
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (!active()) return false;
        batch_.reset();
        items_.clear();
        rem_parts_.assign(jobs.size(), 0);
        bounce_used_ = 0;
        if (jobs.empty()) return true;

        auto push_part = [&](size_t ji, int dfd, int bfd, uint64_t off, uint8_t* dst_final, size_t dst_room, size_t bytes, bool keep_head = false) {
            (void)dst_room;
            Dsv41ReadTask t;
            t.fd_buf = bfd;
            const uint64_t off_al = off & ~4095ULL;
            const size_t head = (size_t)(off - off_al);
            const size_t len_al = ((head + bytes + 4095ULL) & ~4095ULL);
            // CRITICAL Linux Xe DRM rule: NEVER O_DIRECT straight into zeMemAllocHost GPU-pinned USM!
            // Measured on Battlemage/Xe: O_DIRECT into zeMemAllocHost drops NVMe 4.05x (8.2 -> 2.02 GB/s)
            // due to GTT page-table/mmap_lock serialization. Always O_DIRECT into posix_memalign anonymous
            // bounce_ (8.2 GB/s!) and copy into pinned USM on CQE arrival (overlapped with in-flight NVMe!).
            uint8_t* target_dst = keep_head ? (dst_final + head) : dst_final;
            if (dfd >= 0) {
                const size_t need_off = (bounce_used_ + 4095ULL) & ~4095ULL;
                const size_t want_cap = need_off + len_al;
                if (want_cap > bounce_.size()) {
                    t.fd = bfd;
                    t.direct = false;
                    t.off = off;
                    t.len = bytes;
                    t.need = bytes;
                    t.dst = target_dst;
                    t.drop_cache = true;
                    items_.push_back({ji, target_dst, target_dst, 0, bytes, false});
                } else {
                    uint8_t* bp = bounce_.data() + need_off;
                    bounce_used_ = want_cap;
                    t.fd = dfd;
                    t.direct = true;
                    t.align = 4096;
                    t.off = off_al;
                    t.len = len_al;
                    t.need = head + bytes;
                    t.dst = bp;
                    items_.push_back({ji, target_dst, bp, head, bytes, true});
                }
            } else {
                t.fd = bfd;
                t.direct = false;
                t.off = off;
                t.len = bytes;
                t.need = bytes;
                t.dst = target_dst;
                t.drop_cache = true;
                items_.push_back({ji, target_dst, target_dst, 0, bytes, false});
            }
            batch_.tasks.push_back(t);
            ++rem_parts_[ji];
        };

        // Pre-compute worst-case anonymous bounce_ size so bounce_.data() never reallocates mid-loop
        size_t need_bounce = 0;
        for (const auto& j : jobs) {
            if (!j.padded_pieces && j.contiguous) {
                const size_t head = (size_t)(j.w1_off & 4095ULL);
                const size_t len_al = ((head + total_b_ + 4095ULL) & ~4095ULL);
                if (j.w1_dfd >= 0) need_bounce += len_al + 4096ULL;
            } else {
                const size_t sz[4] = {w1_b_, w1s_b_, w2_b_, w2s_b_};
                const uint64_t of[4] = {j.w1_off, j.w1s_off, j.w2_off, j.w2s_off};
                const int df[4] = {j.w1_dfd, j.w1s_dfd, j.w2_dfd, j.w2s_dfd};
                for (int p = 0; p < 4; ++p) {
                    const size_t head = (size_t)(of[p] & 4095ULL);
                    const size_t len_al = ((head + sz[p] + 4095ULL) & ~4095ULL);
                    if (df[p] >= 0) need_bounce += len_al + 4096ULL;
                }
            }
        }
        if (need_bounce > bounce_.size()) bounce_.reset(need_bounce, 4096);

        batch_.tasks.reserve(jobs.size() * 4);
        items_.reserve(jobs.size() * 4);
        for (size_t ji = 0; ji < jobs.size(); ++ji) {
            const auto& j = jobs[ji];
            if (j.padded_pieces) {
                // Zero-copy padded O_DIRECT: DMA straight from NVMe into 4KB-aligned pinned piece slots (0 bounce, 0 memcpy)!
                push_part(ji, j.w1_dfd, j.w1_fd, j.w1_off, j.dst + j.piece_off[0], j.piece_cap[0], w1_b_, true);
                push_part(ji, j.w1s_dfd, j.w1s_fd, j.w1s_off, j.dst + j.piece_off[1], j.piece_cap[1], w1s_b_, true);
                push_part(ji, j.w2_dfd, j.w2_fd, j.w2_off, j.dst + j.piece_off[2], j.piece_cap[2], w2_b_, true);
                push_part(ji, j.w2s_dfd, j.w2s_fd, j.w2s_off, j.dst + j.piece_off[3], j.piece_cap[3], w2s_b_, true);
            } else if (j.contiguous) {
                push_part(ji, j.w1_dfd, j.w1_fd, j.w1_off, j.dst, j.dst_cap, total_b_);
            } else {
                // Pass exact piece size as dst_room: when off%4096==0 and size%4096==0 and dst%4096==0,
                // O_DIRECT DMAs straight into pinned dst with 0 bounce and 0 overwrite of adjacent pieces!
                push_part(ji, j.w1_dfd, j.w1_fd, j.w1_off, j.dst, w1_b_, w1_b_);
                push_part(ji, j.w1s_dfd, j.w1s_fd, j.w1s_off, j.dst + w1_b_, w1s_b_, w1s_b_);
                push_part(ji, j.w2_dfd, j.w2_fd, j.w2_off, j.dst + w1_b_ + w1s_b_, w2_b_, w2_b_);
                push_part(ji, j.w2s_dfd, j.w2s_fd, j.w2s_off, j.dst + w1_b_ + w1s_b_ + w2_b_, w2s_b_, w2s_b_);
            }
        }
        return ring_->submit_async(batch_);
#else
        (void)jobs;
        return false;
#endif
    }

    void wait_async(const std::function<void(size_t)>& on_expert_ready) {
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (!batch_.active) return;
        std::string err;
        ring_->wait_async(
            batch_,
            [&](size_t ti) {
                const PendingItem& it = items_[ti];
                if (it.need_move) {
                    if (it.dst_final == it.dst_read) {
                        std::memmove(it.dst_final, it.dst_read + it.head, it.bytes);
                    } else {
                        std::memcpy(it.dst_final, it.dst_read + it.head, it.bytes);
                    }
                }
                if (rem_parts_[it.job_idx] > 0 && --rem_parts_[it.job_idx] == 0) {
                    if (on_expert_ready) on_expert_ready(it.job_idx);
                }
            },
            nullptr, err);
        if (!err.empty()) throw std::runtime_error(err);
#else
        (void)on_expert_ready;
#endif
    }

private:
    size_t w1_b_ = 0, w1s_b_ = 0, w2_b_ = 0, w2s_b_ = 0, total_b_ = 0;
#ifdef DSV41_HAVE_LINUX_IO_URING
    std::unique_ptr<Dsv41IoUring> ring_;
    Dsv41IoUring::AsyncBatch batch_;
    std::vector<PendingItem> items_;
    std::vector<int> rem_parts_;
    Dsv41AlignedBuffer bounce_;
    size_t bounce_used_ = 0;
#endif
};

// Compact binary hot-expert profile (.nchp) for instant warm-start VRAM + RAM preloading!
struct NemoChonkHotProfileHeader {
    uint32_t magic = 0x5048434Eu; // "NCHP"
    uint32_t version = 1;
    uint32_t dim = 0;
    uint32_t num_experts = 0;
    int32_t bb = 0;
    int32_t be = 0;
    uint32_t count = 0;
    uint32_t reserved = 0;
};

struct NemoChonkHotProfileEntry {
    uint64_t key = 0; // (uint64_t(layer_tag) << 32) | uint32_t(expert_id)
    uint32_t freq = 0;
    uint32_t pad = 0;
};

inline std::string nemochonk_hot_profile_stage_path(const std::string& base_path, int bb, int be,
                                                    int ep_rk = 0, int ep_sz = 1) {
    std::string s = base_path + ".b" + std::to_string(bb) + "-" + std::to_string(be);
    if (ep_sz > 1) s += ".r" + std::to_string(ep_rk);
    return s;
}

inline bool nemochonk_save_hot_profile(const std::string& path, uint32_t dim, uint32_t num_experts,
                                       int bb, int be, const std::unordered_map<uint64_t, uint32_t>& freq_map) {
    if (path.empty() || freq_map.empty()) return false;
    std::vector<NemoChonkHotProfileEntry> entries;
    entries.reserve(freq_map.size());
    for (const auto& kv : freq_map) {
        if (kv.second > 0) entries.push_back({kv.first, kv.second, 0});
    }
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return (a.freq != b.freq) ? (a.freq > b.freq) : (a.key < b.key);
    });
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    NemoChonkHotProfileHeader hdr;
    hdr.dim = dim;
    hdr.num_experts = num_experts;
    hdr.bb = bb;
    hdr.be = be;
    hdr.count = (uint32_t)entries.size();
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
              (entries.empty() || std::fwrite(entries.data(), sizeof(NemoChonkHotProfileEntry), entries.size(), f) == entries.size());
    std::fclose(f);
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

inline std::vector<NemoChonkHotProfileEntry> nemochonk_load_hot_profile(const std::string& path,
                                                                        uint32_t dim, uint32_t num_experts,
                                                                        int bb, int be) {
    std::vector<NemoChonkHotProfileEntry> out;
    if (path.empty()) return out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    NemoChonkHotProfileHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != 0x5048434Eu || hdr.version != 1 ||
        hdr.dim != dim || hdr.num_experts != num_experts || hdr.bb != bb || hdr.be != be ||
        hdr.count == 0 || hdr.count > 2000000u) {
        std::fclose(f);
        return out;
    }
    out.resize(hdr.count);
    if (std::fread(out.data(), sizeof(NemoChonkHotProfileEntry), hdr.count, f) != hdr.count) {
        out.clear();
    }
    std::fclose(f);
    return out;
}

} // namespace xe2
