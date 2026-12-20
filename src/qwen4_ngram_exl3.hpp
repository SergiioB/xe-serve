// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Streaming reader for exl3_ngram_trellis sidecars (Qwen3.8-Flash-Next PLE).
// Each row is one tail-biting mul1 trellis ring: word 0 is the fp16 row scale and the
// following row_dim*K bits are the ring stream. Element i uses the 16 ring bits ending
// at stream bit (i+1)*K-1 modulo row_dim*K, then row[i] = mul1(state)*scale + head_bias.

#include "qwen4_exl3.hpp"
#include "qwen4_ngram.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

class Qwen4Exl3NgramTable {
public:
    uint32_t num_heads = 0;
    uint32_t heads_per_ngram = 0;
    uint32_t head_dim = 0;
    uint64_t num_rows = 0;
    int64_t eos_token_id = 248044;
    int64_t multipliers[3]{};

    void load(const std::string& path) {
        close();
        st_.open_file(path);
        const auto& md = st_.metadata();
        auto meta = [&](const char* k) -> std::string {
            auto it = md.find(k);
            if (it == md.end()) throw std::runtime_error("Fail-closed: exl3_ngram_trellis missing metadata key '" + std::string(k) + "'");
            return it->second;
        };
        if (meta("format") != "exl3_ngram_trellis" || meta("codebook") != "mul1" || meta("version") != "1") {
            throw std::runtime_error("Fail-closed: unsupported ngram sidecar format/version/codebook in " + path);
        }
        K_ = std::stoi(meta("K"));
        row_dim_ = std::stoi(meta("row_dim"));
        num_rows = std::stoull(meta("rows"));
        if (K_ < 1 || K_ > 8 || row_dim_ <= 0 || (row_dim_ * K_) % 16 != 0) {
            throw std::runtime_error("Fail-closed: exl3_ngram_trellis unsupported K/row_dim");
        }
        row_bytes_ = 2 + (size_t)row_dim_ * (size_t)K_ / 8;
        row_words_ = row_bytes_ / 2;
        head_dim = (uint32_t)row_dim_;
        num_heads = 16;
        heads_per_ngram = 8;

        const std::string p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        read_i64(p + ".layer_multipliers", multipliers, 3);
        read_i64(p + ".head_vocab_sizes", (int64_t*)vocab_sizes_, 16);
        read_i64(p + ".head_offsets", (int64_t*)offsets_, 16);
        const auto& hb = st_.get(p + ".head_bias");
        if (hb.dtype != "F16" || hb.shape.size() != 2 || hb.shape[0] != 16 || hb.shape[1] != row_dim_) {
            throw std::runtime_error("Fail-closed: exl3_ngram_trellis head_bias shape/dtype mismatch");
        }
        head_bias_ = reinterpret_cast<const uint16_t*>(hb.data);

        rows_.clear();
        if (st_.has(p + ".trellis")) {
            add_rows(st_.get(p + ".trellis"));
        } else {
            for (const auto& kv : st_.tensors()) {
                const std::string& n = kv.first;
                if (n.rfind(p + ".shard_", 0) == 0 && n.size() > 8 && n.compare(n.size() - 8, 8, ".trellis") == 0) {
                    add_rows(kv.second);
                }
            }
        }
        if (rows_.empty()) throw std::runtime_error("Fail-closed: no ngram trellis rows found in " + path);
        std::sort(rows_.begin(), rows_.end(), [](const RowSpan& a, const RowSpan& b) { return a.file_off < b.file_off; });
        uint64_t expect = 0, total = 0;
        for (auto& r : rows_) {
            r.first_row = expect;
            expect += r.rows;
            total += r.rows;
        }
        if (total != num_rows) throw std::runtime_error("Fail-closed: exl3_ngram_trellis row count mismatch");
        eos_token_id = 248044; // overwritten by load_eos_ids at model scope; hashing only needs the checkpoint eos here.
    }

    void close() {
        rows_.clear();
        head_bias_ = nullptr;
        st_.close_all();
    }

    inline void hash_at(const int32_t* tok_hist, int pos, uint64_t out_rows[Qwen4NgramTable::kMaxHeads]) const {
        int64_t t0 = (int64_t)tok_hist[pos];
        int64_t t1 = (pos >= 1) ? (int64_t)tok_hist[pos - 1] : eos_token_id;
        int64_t t2 = (pos >= 2) ? (int64_t)tok_hist[pos - 2] : eos_token_id;
        if (t1 == eos_token_id) t2 = eos_token_id;
        uint64_t b2 = (uint64_t)((t0 * multipliers[0]) ^ (t1 * multipliers[1]));
        uint64_t b3 = (uint64_t)((int64_t)b2 ^ (t2 * multipliers[2]));
        for (int h = 0; h < 8; ++h) out_rows[h] = (b2 % vocab_sizes_[h]) + offsets_[h];
        for (int h = 8; h < 16; ++h) out_rows[h] = (b3 % vocab_sizes_[h]) + offsets_[h];
    }

    // Decode one logical row into BF16. `head` selects the matching bias vector (0..15).
    inline void decode_row_to_bf16(uint64_t row_id, int head, uint16_t* dst) const {
        const RowSpan* sp = nullptr;
        for (const auto& r : rows_) {
            if (row_id >= r.first_row && row_id < r.first_row + r.rows) { sp = &r; break; }
        }
        if (!sp || head < 0 || head >= 16) throw std::runtime_error("Fail-closed: exl3_ngram_trellis row/head out of range");
        const uint8_t* row = sp->data + (row_id - sp->first_row) * row_bytes_;
        const auto& lut = exl3_mul1_lut();
        uint16_t scale_h;
        std::memcpy(&scale_h, row, 2);
        const float scale = exl3_f16_to_f32(scale_h);
        for (int i = 0; i < row_dim_; ++i) {
            // unpack_rows() reference: state bit plane j*K is the symbol at position i-j (mod row_dim),
            // with each symbol stored little-bit-first at stream bit position pos*K. The ring is tail-biting.
            uint32_t state = 0;
            for (int j = 0; j * K_ < 16; ++j) {
                const int pos = (i - j + row_dim_) % row_dim_;
                uint32_t sym = 0;
                for (int b = 0; b < K_; ++b) {
                    const int bitpos = pos * K_ + b;
                    sym |= (uint32_t)((row[2 + bitpos / 8] >> (bitpos & 7)) & 1u) << b;
                }
                state |= sym << (j * K_);
            }
            const float bias = exl3_f16_to_f32(head_bias_[(size_t)head * row_dim_ + i]);
            const float v = lut[state & 0xFFFFu] * scale + bias;
            dst[i] = Qwen4NgramTable::f32_to_bf16_rn(v);
        }
    }

    inline void decode_for_heads(uint64_t row, int head, uint16_t* dst) const { decode_row_to_bf16(row, head, dst); }

    int row_dim() const { return row_dim_; }
    int k_bits() const { return K_; }
    size_t row_bytes() const { return row_bytes_; }
    uint64_t table_bytes() const { return num_rows * (uint64_t)row_bytes_; }

private:
    struct RowSpan {
        const uint8_t* data = nullptr;
        uint64_t rows = 0;
        uint64_t first_row = 0;
        uint64_t file_off = 0;
    };

    void add_rows(const TensorView& tv) {
        if (tv.dtype != "I16" || tv.shape.size() != 2 || tv.shape[1] != (int64_t)row_words_) {
            throw std::runtime_error("Fail-closed: exl3_ngram_trellis tensor shape/dtype mismatch");
        }
        rows_.push_back({tv.data, (uint64_t)tv.shape[0], 0, tv.file_off});
    }

    void read_i64(const std::string& name, int64_t* dst, size_t n) {
        const auto& tv = st_.get(name);
        if (tv.dtype != "I64") throw std::runtime_error("Fail-closed: exl3_ngram_trellis metadata tensor dtype mismatch: " + name);
        size_t elems = 1;
        for (int64_t d : tv.shape) elems *= (size_t)d;
        if (elems != n) throw std::runtime_error("Fail-closed: exl3_ngram_trellis metadata tensor shape mismatch: " + name);
        std::memcpy(dst, tv.data, n * 8);
    }

    SafetensorsStore st_;
    std::vector<RowSpan> rows_;
    const uint16_t* head_bias_ = nullptr;
    uint64_t vocab_sizes_[Qwen4NgramTable::kMaxHeads]{};
    uint64_t offsets_[Qwen4NgramTable::kMaxHeads]{};
    int K_ = 0;
    int row_dim_ = 0;
    size_t row_bytes_ = 0;
    size_t row_words_ = 0;
};

} // namespace xe2
