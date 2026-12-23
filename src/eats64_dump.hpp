// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// EATS64 v1 Engine-as-Teacher sparse Top-64 shard writer.
// Row layout and sectioned container mirror the public Wave-7 EATS64 contract:
// 40 B row metadata+CRC, 64 x (i32 token id + f16 log prob), f32 tail mass,
// then fp16 d_mixed target taps.  The two formerly reserved metadata words carry
// input_token and sampled/target next token respectively; readers that predate
// this extension may ignore them safely.

#include "qwen4_exl3.hpp"
#include "sampling_params.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

namespace eats64_detail {
inline void put32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)v); out.push_back((uint8_t)(v >> 8));
    out.push_back((uint8_t)(v >> 16)); out.push_back((uint8_t)(v >> 24));
}
inline void put64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t)(v >> (8 * i)));
}
inline void put16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back((uint8_t)v); out.push_back((uint8_t)(v >> 8));
}
inline void put_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}
inline void patch32(std::vector<uint8_t>& out, size_t at, uint32_t v) {
    out[at] = (uint8_t)v; out[at + 1] = (uint8_t)(v >> 8);
    out[at + 2] = (uint8_t)(v >> 16); out[at + 3] = (uint8_t)(v >> 24);
}
inline uint32_t crc32_ieee(const void* data, size_t len, uint32_t init = 0) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        ready = true;
    }
    uint32_t crc = init ^ 0xFFFFFFFFu;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}
inline size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }
} // namespace eats64_detail

class Eats64Dump {
public:
    static constexpr int kTopK = 64;
    struct Row {
        uint32_t seq_id = 0, position = 0, flags = 0, group = 0, prompt_len = 0, seed_lo = 0;
        uint32_t input_token = 0, target_token = 0xFFFFFFFFu;
        uint16_t depth = 0, known_count = 0;
        std::array<int32_t, kTopK> top_ids{};
        std::array<uint16_t, kTopK> log_probs{};
        float tail_mass = 0.0f;
        std::vector<uint16_t> taps; // fp16, tap-major [n_taps][hidden]
    };

    Eats64Dump(std::string path, int vocab_size, int hidden_size, std::vector<int> tap_layer_ids,
               uint32_t group = 0)
        : path_(std::move(path)), vocab_size_(vocab_size), hidden_size_(hidden_size),
          tap_layer_ids_(std::move(tap_layer_ids)), group_(group) {
        if (path_.empty()) throw std::invalid_argument("EATS64 output path is empty");
        if (vocab_size_ <= 0 || hidden_size_ <= 0) throw std::invalid_argument("EATS64 geometry must be positive");
        if (tap_layer_ids_.empty() || tap_layer_ids_.size() > 8)
            throw std::invalid_argument("EATS64 needs 1..8 target tap layers");
        for (size_t i = 1; i < tap_layer_ids_.size(); ++i) {
            if (tap_layer_ids_[i] <= tap_layer_ids_[i - 1])
                throw std::invalid_argument("EATS64 tap layers must be strictly increasing");
        }
    }

    int n_taps() const { return (int)tap_layer_ids_.size(); }
    size_t rows() const { return rows_.size(); }

    // vals/idx are raw target logits in descending order.  The distribution exported here is the exact
    // temperature/top-k/top-p filtered and renormalized distribution used by the serving sampler.
    void add_row(uint32_t seq_id, uint32_t position, uint32_t prompt_len, uint32_t input_token,
                 const float* vals, const int* idx, const SamplingParams& sp,
                 const uint16_t* taps_bf16, uint64_t seed = 0) {
        if (rows_.size() >= max_rows_) throw std::runtime_error("EATS64 row cap reached (set XE_EATS64_MAX_ROWS)");
        Row r;
        r.seq_id = seq_id; r.position = position; r.prompt_len = prompt_len; r.input_token = input_token;
        r.group = group_; r.seed_lo = (uint32_t)seed;
        r.taps.resize(tap_layer_ids_.size() * (size_t)hidden_size_);
        for (size_t i = 0; i < r.taps.size(); ++i)
            r.taps[i] = exl3_f32_to_f16_rtne(exl3_bf16_to_f32(taps_bf16[i]));
        r.top_ids.fill(-1); r.log_probs.fill(0);

        std::vector<std::pair<int, float>> active;
        if (sp.temperature <= 0.0f) {
            active.emplace_back(idx[0], 1.0f);
        } else {
            float mx = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < kTopK; ++i) if (std::isfinite(vals[i]) && vals[i] > mx) mx = vals[i];
            const float inv_t = 1.0f / sp.temperature;
            const float cutoff = mx - 30.0f * sp.temperature;
            const float threshold = sp.min_p > 0.0f
                ? std::max(cutoff, mx + sp.temperature * std::log(sp.min_p)) : cutoff;
            for (int i = 0; i < kTopK; ++i) {
                const float v = vals[i];
                if (!std::isfinite(v)) continue;
                if (sp.min_p > 0.0f ? (v >= threshold) : (v > threshold))
                    active.emplace_back(idx[i], std::exp((v - mx) * inv_t));
            }
            if (active.empty()) active.emplace_back(idx[0], 1.0f);
            std::sort(active.begin(), active.end(), [](const auto& a, const auto& b) {
                return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
            });
            if (sp.top_k > 0 && sp.top_k < (int)active.size()) active.resize((size_t)sp.top_k);
            double sum = 0.0;
            for (const auto& kv : active) sum += kv.second;
            if (sp.top_p < 1.0f && active.size() > 1) {
                double cum = 0.0;
                size_t keep = 0;
                const double thresh = (double)sp.top_p * sum;
                for (size_t i = 0; i < active.size(); ++i) {
                    cum += active[i].second; keep = i + 1;
                    if (cum >= thresh) break;
                }
                active.resize(keep); sum = cum;
            }
            const float inv_sum = sum > 0.0 ? (float)(1.0 / sum) : 1.0f;
            for (auto& kv : active) kv.second *= inv_sum;
        }
        const size_t n = std::min(active.size(), size_t(kTopK));
        double mass = 0.0;
        for (size_t i = 0; i < n; ++i) {
            r.top_ids[i] = active[i].first;
            r.log_probs[i] = exl3_f32_to_f16_rtne(std::log(std::max(active[i].second, 1e-45f)));
            mass += active[i].second;
        }
        r.tail_mass = (float)std::max(0.0, 1.0 - mass);
        rows_.push_back(std::move(r));
    }

    // Prompt-context-only row (flags = 1): stores exact fp16 target taps for pos < n_prompt - 1
    // (including the pos=0 attention sink) without teacher logits.
    void add_context_row(uint32_t seq_id, uint32_t position, uint32_t prompt_len, uint32_t input_token,
                         const uint16_t* taps_bf16, uint64_t seed = 0) {
        if (rows_.size() >= max_rows_) throw std::runtime_error("EATS64 row cap reached (set XE_EATS64_MAX_ROWS)");
        Row r;
        r.seq_id = seq_id; r.position = position; r.prompt_len = prompt_len; r.input_token = input_token;
        r.flags = 1u; r.group = group_; r.seed_lo = (uint32_t)seed;
        r.taps.resize(tap_layer_ids_.size() * (size_t)hidden_size_);
        for (size_t i = 0; i < r.taps.size(); ++i)
            r.taps[i] = exl3_f32_to_f16_rtne(exl3_bf16_to_f32(taps_bf16[i]));
        r.top_ids.fill(-1); r.log_probs.fill(0);
        r.tail_mass = 1.0f;
        rows_.push_back(std::move(r));
    }

    void set_last_target(uint32_t token) {
        if (!rows_.empty()) rows_.back().target_token = token;
    }

    void write() {
        using namespace eats64_detail;
        const size_t rows = rows_.size();
        const size_t n_taps = tap_layer_ids_.size();
        std::vector<uint8_t> meta, ids, lps, tail, taps;
        meta.reserve(rows * 40); ids.reserve(rows * 256); lps.reserve(rows * 128);
        tail.reserve(rows * 4); taps.reserve(rows * n_taps * (size_t)hidden_size_ * 2);
        for (const Row& r : rows_) {
            std::vector<uint8_t> row_ids, row_lps, row_tail, row_taps, m;
            row_ids.reserve(256); row_lps.reserve(128); row_tail.reserve(4); row_taps.reserve(r.taps.size() * 2);
            for (int32_t x : r.top_ids) put32(row_ids, (uint32_t)x);
            for (uint16_t x : r.log_probs) put16(row_lps, x);
            uint32_t tb = 0; std::memcpy(&tb, &r.tail_mass, 4); put32(row_tail, tb);
            for (uint16_t x : r.taps) put16(row_taps, x);
            m.reserve(40);
            put32(m, r.seq_id); put32(m, r.position); put16(m, r.depth); put16(m, r.known_count);
            put32(m, r.flags); put32(m, r.group); put32(m, r.prompt_len); put32(m, r.seed_lo);
            put32(m, r.input_token); put32(m, r.target_token); put32(m, 0);
            uint32_t crc = crc32_ieee(m.data(), 36);
            crc = crc32_ieee(row_ids.data(), row_ids.size(), crc);
            crc = crc32_ieee(row_lps.data(), row_lps.size(), crc);
            crc = crc32_ieee(row_tail.data(), row_tail.size(), crc);
            crc = crc32_ieee(row_taps.data(), row_taps.size(), crc);
            patch32(m, 36, crc);
            put_bytes(meta, m.data(), m.size()); put_bytes(ids, row_ids.data(), row_ids.size());
            put_bytes(lps, row_lps.data(), row_lps.size()); put_bytes(tail, row_tail.data(), row_tail.size());
            put_bytes(taps, row_taps.data(), row_taps.size());
        }

        const std::string metadata = std::string(
            "{\"schema\":\"EATS64\",\"top_k\":64,\"teacher_row_semantics\":\"post-filter sparse Top-64; log_prob is natural log; sum(exp)+tail_mass=1\","
            "\"tap_semantics\":\"d_mixed_: HC-mixed attention input of target layer L+1\",\"tap_dtype\":\"float16\","
            "\"reserved_word_semantics\":\"reserved=input_token,reserved2=target_next_token\"}\n");
        std::vector<uint8_t> file;
        file.reserve(256 + metadata.size() + meta.size() + ids.size() + lps.size() + tail.size() + taps.size());
        put_bytes(file, "EATS64\0\1", 8);
        put32(file, 1); put32(file, 128); put64(file, rows);
        put32(file, (uint32_t)vocab_size_); put32(file, (uint32_t)hidden_size_); put32(file, (uint32_t)n_taps);
        put32(file, kTopK); put32(file, 8); put32(file, 0);
        for (int i = 0; i < 8; ++i) put32(file, i < (int)n_taps ? (uint32_t)tap_layer_ids_[(size_t)i] : 0u);
        put32(file, (uint32_t)metadata.size()); put32(file, 0);
        file.resize(128, 0);
        put_bytes(file, metadata.data(), metadata.size());
        const size_t first = align64(file.size());
        file.resize(first, 0);
        const uint64_t off_meta = file.size(); put_bytes(file, meta.data(), meta.size()); file.resize(align64(file.size()), 0);
        const uint64_t off_ids = file.size(); put_bytes(file, ids.data(), ids.size()); file.resize(align64(file.size()), 0);
        const uint64_t off_lps = file.size(); put_bytes(file, lps.data(), lps.size()); file.resize(align64(file.size()), 0);
        const uint64_t off_tail = file.size(); put_bytes(file, tail.data(), tail.size()); file.resize(align64(file.size()), 0);
        const uint64_t off_taps = file.size(); put_bytes(file, taps.data(), taps.size());
        const uint64_t footer_offset = file.size();
        uint32_t rows_crc = 0;
        rows_crc = crc32_ieee(meta.data(), meta.size(), rows_crc);
        rows_crc = crc32_ieee(ids.data(), ids.size(), rows_crc);
        rows_crc = crc32_ieee(lps.data(), lps.size(), rows_crc);
        rows_crc = crc32_ieee(tail.data(), tail.size(), rows_crc);
        const uint32_t taps_crc = crc32_ieee(taps.data(), taps.size());
        const uint32_t total_crc = crc32_ieee(file.data(), file.size());
        put_bytes(file, "EATFEND\0", 8); put32(file, 1);
        put64(file, off_meta); put64(file, off_ids); put64(file, off_lps); put64(file, off_tail);
        put64(file, off_taps); put64(file, footer_offset); put64(file, 0);
        put32(file, rows_crc); put32(file, taps_crc); put32(file, total_crc); put32(file, 0);
        file.resize(footer_offset + 128, 0);

        const std::filesystem::path out(path_);
        if (out.has_parent_path()) std::filesystem::create_directories(out.parent_path());
        const std::filesystem::path tmp = out.string() + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) throw std::runtime_error("cannot open EATS64 output " + tmp.string());
            f.write(reinterpret_cast<const char*>(file.data()), (std::streamsize)file.size());
            if (!f) throw std::runtime_error("failed writing EATS64 output " + tmp.string());
        }
        std::filesystem::rename(tmp, out);
        written_ = true;
        std::printf("[eats64] wrote %zu rows (%zu bytes, %d taps) -> %s\n", rows, file.size(), (int)n_taps, path_.c_str());
    }

    ~Eats64Dump() {
        if (!written_ && !rows_.empty()) {
            try { write(); } catch (const std::exception& e) { std::fprintf(stderr, "[eats64] write failed: %s\n", e.what()); }
        }
    }

private:
    std::string path_;
    int vocab_size_ = 0, hidden_size_ = 0;
    std::vector<int> tap_layer_ids_;
    uint32_t group_ = 0;
    std::vector<Row> rows_;
    size_t max_rows_ = [] { const char* v = std::getenv("XE_EATS64_MAX_ROWS"); return v ? (size_t)std::strtoull(v, nullptr, 10) : size_t(65536); }();
    bool written_ = false;
};

} // namespace xe2
