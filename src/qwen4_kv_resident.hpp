// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Qwen4Engine members for resident-expert --kv-resident staging.
// Included only from inside the Qwen4Engine class body.
    bool kv_resident_stage_ = true;    // XE_KV_RESIDENT_STAGE=0 restores host-RAM attention reads
    bool kv_resident_sparse_ = true;   // XE_KV_RESIDENT_SPARSE=0 copies whole 1024-token decode blocks
    bool kv_stage_hold_ = false;       // layer-major prefill keeps one QSA layer staged across chunks
    int  kv_stage_ql_ = -1;            // QSA layer whose block table currently points at staging/cache
    bool kv_tbl_restore_pending_ = false;
    uint32_t kv_tbl_dirty_ = 0;
    void* d_kv_stage_ = nullptr;       // temporary VRAM for one QSA layer's cold blocks
    size_t d_kv_stage_bytes_ = 0;
    void* d_kv_res_cache_ = nullptr;   // persistent CLOCK cache of selected cold blocks
    size_t kv_res_slot_bytes_ = 0;
    int kv_res_slots_ = 0;
    int kv_res_hand_ = 0;
    bool kv_res_cache_failed_ = false;
    bool kv_stage_logged_ = false;
    bool kv_stage_fallback_logged_ = false;
    struct KvResCacheSlot {
        int ql = -1;
        int blk = -1;
        uint64_t host = 0;
        uint8_t ref = 0;
        uint8_t used = 0;
        uint64_t groups[4] = {};  // 256 QSA groups of 4 tokens inside the 1024-token slot
    };
    void* h_kv_sparse_stage_ = nullptr;
    void* d_kv_sparse_stage_ = nullptr;
    size_t kv_sparse_stage_bytes_ = 0;
    uint64_t* h_kv_sparse_dst_ = nullptr;
    int* h_kv_sparse_tok0_ = nullptr;
    int* h_kv_sparse_ntok_ = nullptr;
    int* h_kv_sparse_off_ = nullptr;
    uint64_t* d_kv_sparse_dst_ = nullptr;
    int* d_kv_sparse_tok0_ = nullptr;
    int* d_kv_sparse_ntok_ = nullptr;
    int* d_kv_sparse_off_ = nullptr;
    int kv_sparse_desc_cap_ = 0;
    bool kv_sparse_logged_ = false;
    int kv_gpu_blocks_ = 0;
    int kv_gpu_slots_ = 0;
    int kv_gpu_miss_cap_ = 0;
    uint8_t* h_kv_gpu_is_host_ = nullptr;
    uint64_t* h_kv_gpu_base_ = nullptr;
    uint8_t* d_kv_gpu_is_host_ = nullptr;
    uint64_t* d_kv_gpu_base_ = nullptr;
    uint64_t* d_kv_gpu_want_ = nullptr;
    int* d_kv_gpu_ql_ = nullptr;
    int* d_kv_gpu_blk_ = nullptr;
    uint64_t* d_kv_gpu_host_ = nullptr;
    uint8_t* d_kv_gpu_ref_ = nullptr;
    uint8_t* d_kv_gpu_used_ = nullptr;
    uint64_t* d_kv_gpu_groups_ = nullptr;
    int* d_kv_gpu_hand_ = nullptr;
    int* d_kv_gpu_status_ = nullptr;
    int* d_kv_gpu_miss_count_ = nullptr;
    int* h_kv_gpu_status_ = nullptr;
    int* h_kv_gpu_miss_count_ = nullptr;
    int* h_kv_gpu_miss_blk_ = nullptr;
    int* h_kv_gpu_miss_slot_ = nullptr;
    int* h_kv_gpu_miss_tok0_ = nullptr;
    int* h_kv_gpu_miss_ntok_ = nullptr;
    int* d_kv_gpu_miss_blk_ = nullptr;
    int* d_kv_gpu_miss_slot_ = nullptr;
    int* d_kv_gpu_miss_tok0_ = nullptr;
    int* d_kv_gpu_miss_ntok_ = nullptr;
    int* d_kv_gpu_map_ = nullptr;
    uint8_t* d_kv_gpu_wanted_ = nullptr;
    int kv_gpu_map_stride_ = 0;
    int kv_gpu_qsa_ = 0;
    std::vector<char> kv_gpu_meta_ready_;
    std::vector<KvResCacheSlot> kv_res_meta_;
    void kv_resident_release_stage();
    void kv_resident_clear_cache();
    void kv_resident_invalidate_cache();
    void kv_resident_restore_attn_tbl();
    void kv_resident_wait_tbl();
    void kv_resident_flush_tbl();
    bool kv_resident_stage_layer(int ql);
    void kv_resident_resolve_selected(int ql, int M);
    void kv_resident_release_sparse();
    void kv_resident_sparse_copy(int ql, int M, const int* sel, const int* pos, int sel_n, int ratio);
    void kv_resident_release_gpu();
    void kv_resident_ensure_gpu();
    bool kv_resident_sparse_gpu(int ql, int M);
    uint64_t kv_resident_free_bytes() const;
