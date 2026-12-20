// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Unified host PLE table facade: flat XE4NGR1 binaries or native zero-conversion
// EXL3 ngram_embedding.safetensors sidecars. Both backends decode rows directly into
// the [M, ple_embed_dim] BF16 staging rows consumed by Qwen4Engine.

#include "qwen4_ngram.hpp"
#include "qwen4_ngram_exl3.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace xe2 {

class Qwen4PleTable {
public:
    Qwen4NgramTable flat;
    Qwen4Exl3NgramTable exl3;
    bool exl3_active = false;

    static bool is_exl3_sidecar(const std::string& path) {
        return path.size() >= 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0;
    }

    void close() {
        flat.close();
        exl3.close();
        exl3_active = false;
    }

    void load_flat(const std::string& path, bool require_mlock, const std::string& residency,
                   size_t cache_mb, size_t ram_reserve_bytes) {
        close();
        exl3_active = false;
        flat.load(path, require_mlock, residency, cache_mb, ram_reserve_bytes);
    }

    void load_exl3_sidecar(const std::string& path, int64_t eos_token_id) {
        close();
        exl3.load(path);
        exl3.eos_token_id = eos_token_id;
        exl3_active = true;
    }

    Qwen4NgramFormat flat_format() const { return flat.format; }
    bool uses_int4_had128() const { return !exl3_active && flat.format == Qwen4NgramFormat::INT4_HAD128_ROW128; }

    uint64_t table_bytes() const { return exl3_active ? exl3.table_bytes() : flat.table_bytes(); }
    const std::string& residency_mode_label() const {
        static const std::string exl3_label = "exl3-mmap";
        return exl3_active ? exl3_label : flat.residency_mode_label();
    }
    size_t cache_bytes() const { return exl3_active ? 0 : flat.cache_bytes(); }

    uint32_t num_heads() const { return exl3_active ? exl3.num_heads : flat.num_heads; }
    uint32_t heads_per_ngram() const { return exl3_active ? exl3.heads_per_ngram : flat.heads_per_ngram; }
    uint32_t head_dim() const { return exl3_active ? (uint32_t)exl3.row_dim() : flat.head_dim; }

    void check_geometry(int ple_embed_dim, int cfg_heads_per_ngram, int cfg_ngram_size) const {
        Qwen4NgramTable::check_geometry(num_heads(), heads_per_ngram(), head_dim(),
                                        ple_embed_dim, cfg_heads_per_ngram, cfg_ngram_size);
    }

    void gather_batch(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_bf16) const {
        if (!exl3_active) {
            flat.gather_batch(tok_hist, pos0, M, dst_bf16);
            return;
        }
        if (M <= 0) return;
        const int nh = (int)exl3.num_heads;
        const int hd = exl3.row_dim();
        const int total = M * nh;
        std::vector<uint64_t> rows((size_t)total);
        for (int m = 0; m < M; ++m) exl3.hash_at(tok_hist, pos0 + m, rows.data() + (size_t)m * nh);
        parallel_rows(total, [&](int i) {
            exl3.decode_row_to_bf16(rows[(size_t)i], i % nh, dst_bf16 + (size_t)i * (size_t)hd);
        });
    }

    void gather_multi_positions(const int32_t* const* tok_hists, const int* positions,
                                int M, uint16_t* dst_bf16) const {
        if (!exl3_active) {
            flat.gather_multi_positions(tok_hists, positions, M, dst_bf16);
            return;
        }
        if (M <= 0) return;
        const int nh = (int)exl3.num_heads;
        const int hd = exl3.row_dim();
        const int total = M * nh;
        std::vector<uint64_t> rows((size_t)total);
        for (int m = 0; m < M; ++m) exl3.hash_at(tok_hists[m], positions[m], rows.data() + (size_t)m * nh);
        parallel_rows(total, [&](int i) {
            exl3.decode_row_to_bf16(rows[(size_t)i], i % nh, dst_bf16 + (size_t)i * (size_t)hd);
        });
    }

    void gather_batch_with_embeds(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_ple,
                                  const uint16_t* embed_table, int hidden_size,
                                  uint16_t* dst_emb, int* dst_pos) const {
        if (!exl3_active) {
            flat.gather_batch_with_embeds(tok_hist, pos0, M, dst_ple, embed_table, hidden_size, dst_emb, dst_pos);
            return;
        }
        if (M <= 0) return;
        const int nh = (int)exl3.num_heads;
        const int hd = exl3.row_dim();
        const size_t row_w = (size_t)nh * (size_t)hd;
        const size_t H = (size_t)hidden_size;
        auto& pool = worker_pool();
        const int n_chunks = std::min(pool.size(), M);
        const int per = (M + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [&](int c) {
            const int m0 = c * per;
            const int m1 = std::min(M, m0 + per);
            uint64_t rows[Qwen4NgramTable::kMaxHeads];
            for (int m = m0; m < m1; ++m) {
                const int pos = pos0 + m;
                const int tid = tok_hist[pos];
                std::memcpy(dst_emb + (size_t)m * H, embed_table + (size_t)tid * H, H * 2);
                if (dst_pos) dst_pos[m] = pos;
                exl3.hash_at(tok_hist, pos, rows);
                uint16_t* out_row = dst_ple + (size_t)m * row_w;
                for (int h = 0; h < nh; ++h) {
                    exl3.decode_row_to_bf16(rows[h], h, out_row + (size_t)h * (size_t)hd);
                }
            }
        });
    }

private:
    static NgramWorkerPool& worker_pool() {
        static NgramWorkerPool pool(ngram_worker_thread_count());
        return pool;
    }

    template <typename F>
    static void parallel_rows(int total, F&& fn) {
        if (total <= 0) return;
        if (total <= 8) {
            for (int i = 0; i < total; ++i) fn(i);
            return;
        }
        auto& pool = worker_pool();
        const int n_chunks = std::min(pool.size(), total);
        const int per = (total + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [&](int c) {
            const int i0 = c * per;
            const int i1 = std::min(total, i0 + per);
            for (int i = i0; i < i1; ++i) fn(i);
        });
    }
};

} // namespace xe2
