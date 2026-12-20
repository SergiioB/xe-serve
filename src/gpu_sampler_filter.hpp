// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "sampler.hpp"
#include "sampling_params.hpp"
#include "structured_output.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace xe2 {

// A compact, request-local exact form of the sampler's penalty and OpenAI logit-bias state.
// It never folds a finite penalty into the [-100] veto rule: hard vetoes come only from an
// explicit bias <= -100 or the separate suppressed-token marker.
class GpuLogitFilterPlan {
public:
    static constexpr int kMaxSparseItems = 4096;
    struct Item { int32_t id; float rep_penalty = 1.0f; float add_bias = -0.0f; int count = 0; bool biased = false; };
private:
    int vocab_, capacity_, window_, suppressed_;
    float rep_, presence_, frequency_;
    std::vector<int16_t> index_;
    std::vector<Item> items_;
    std::vector<int> recent_;
    size_t oldest_ = 0;
    bool fits_ = true;
    bool counts() const { return presence_ != 0 || frequency_ != 0; }
    Item* ensure(int id) {
        if (id < 0 || id >= vocab_ || !fits_) return nullptr;
        auto& slot = index_[id];
        if (slot >= 0) return &items_[slot];
        if ((int)items_.size() == capacity_) { fits_ = false; return nullptr; }
        slot = static_cast<int16_t>(items_.size());
        items_.push_back({id});
        return &items_.back();
    }
    void evict(int id) {
        if (id < 0 || id >= vocab_ || index_.empty()) return;
        const int pos = index_[id];
        if (pos < 0) return;
        auto& item = items_[pos];
        if (--item.count || item.biased || rep_ != 1.0f) return;
        item = items_.back();
        index_[item.id] = static_cast<int16_t>(pos);
        items_.pop_back();
        index_[id] = -1;
    }
public:
    GpuLogitFilterPlan(const SamplingParams& p, int vocab_size, std::span<const int> prompt = {},
                       int max_sparse_items = kMaxSparseItems)
        : vocab_(vocab_size), capacity_(std::clamp(max_sparse_items, 0, kMaxSparseItems)),
          window_(p.penalty_last_n), suppressed_(p.suppressed_token_id), rep_(p.repetition_penalty),
          presence_(p.presence_penalty), frequency_(p.frequency_penalty) {
        if (vocab_ <= 0 || p.logit_bias.size() > SamplingParams::kMaxLogitBias) { fits_ = false; return; }
        if (!p.has_penalties()) return;
        index_.assign(vocab_, -1);
        items_.reserve(std::min(capacity_, vocab_));
        // Never allocate a client-controlled INT_MAX window. Stay exact until storage runs out, then fall back.
        if (counts() && window_ > 0) recent_.reserve(std::min(window_, 1 << 20));
        for (auto [id, bias] : p.logit_bias) if (auto* it = ensure(id)) {
            it->add_bias = bias;
            it->biased = true;
        }
        if (rep_ != 1.0f) for (int id : prompt) if (auto* it = ensure(id)) it->rep_penalty = rep_;
    }
    bool push_generated(int id) {
        if (!fits_ || (!counts() && rep_ == 1.0f)) return fits_;
        if (counts() && window_ > 0) {
            if (recent_.size() < static_cast<size_t>(window_)) {
                if (recent_.size() == recent_.capacity()) {
                    fits_ = false;
                    return false;
                }
                recent_.push_back(id);
            } else {
                evict(recent_[oldest_]);
                recent_[oldest_] = id;
                if (++oldest_ == recent_.size()) oldest_ = 0;
            }
        }
        if (auto* it = ensure(id)) {
            it->rep_penalty = rep_;
            if (counts() && ++it->count > (1 << 24)) fits_ = false; // exact float wire count
        }
        return fits_;
    }
    bool fits() const { return fits_; }
    int vocab_size() const { return vocab_; }
    int suppressed_token_id() const { return suppressed_; }
    std::span<const Item> items() const { return items_; }
    float presence_penalty() const { return presence_; }
    float frequency_penalty() const { return frequency_; }
    float repetition_penalty() const { return rep_; }
    bool vetoes(int id) const {
        return id == suppressed_ || (id >= 0 && id < vocab_ && !index_.empty() && index_[id] >= 0 &&
                                    items_[index_[id]].add_bias <= -100.0f);
    }
};

// Shape validation is total and happens before any CPU or device write. A false return means the
// caller must use its existing CPU path; distinct suppression IDs are irreconcilable.
inline bool gpu_filter_compatible(const GpuLogitFilterPlan& plan, int V, GrammarGpuMaskView m) {
    using Kind = GrammarGpuMaskView::Kind;
    if (!plan.fits() || plan.vocab_size() != V || (m.vocab_size && m.vocab_size != V)) return false;
    if (m.suppressed_token_id >= 0 && plan.suppressed_token_id() >= 0 &&
        m.suppressed_token_id != plan.suppressed_token_id()) return false;
    if (m.kind == Kind::Passthrough) return true;
    if (m.kind == Kind::ForcedSingle && (m.forced_token_id < 0 || m.forced_token_id >= V ||
        plan.vetoes(m.forced_token_id) || m.forced_token_id == m.suppressed_token_id)) return false;
    return m.bitmask_words && m.num_words == 1 + (V - 1) / 32;
}

// Independent CPU oracle for the device path. The arithmetic deliberately mirrors TokenPenaltyState:
// sign-sensitive repetition and count penalties in double, one clamp-and-narrow, then the OpenAI bias
// in float. The neutral unbiased stamp is negative zero and is not added unless explicitly biased here.
inline bool apply_gpu_filter_plan_cpu_ref(float* logits, int V, const GpuLogitFilterPlan& plan,
                                          GrammarGpuMaskView mask = {}) {
    if (!logits || !gpu_filter_compatible(plan, V, mask)) return false;
    constexpr float blocked = -std::numeric_limits<float>::infinity();
    for (const auto& item : plan.items()) {
        float& v = logits[item.id];
        if (item.add_bias <= -100.0f) { v = blocked; continue; }
        if (!std::isfinite(v)) continue;
        double x = v;
        if (item.rep_penalty != 1.0f) x = x > 0.0 ? x / item.rep_penalty : x * item.rep_penalty;
        if (item.count) x -= plan.presence_penalty() + (double)plan.frequency_penalty() * item.count;
        constexpr double limit = std::numeric_limits<float>::max();
        v = static_cast<float>(std::clamp(x, -limit, limit));
        if (item.biased) v += item.add_bias;
    }
    if (mask.kind != GrammarGpuMaskView::Kind::Passthrough)
        for (int i = 0; i < V; ++i) if (!(mask.bitmask_words[i >> 5] & (1u << (i & 31)))) logits[i] = blocked;
    const int veto = mask.suppressed_token_id >= 0 ? mask.suppressed_token_id : plan.suppressed_token_id();
    if (veto >= 0 && veto < V) logits[veto] = blocked;
    return true;
}

// Device-side wrapper. Runtime must outlive the object; the pinned host stamp and device slab are
// persistent runtime allocations rather than per-request temporary DMA buffers. apply() only enqueues
// work: it performs no sync or readback, rejects graph recording, and refuses reuse while an upload may
// still be outstanding. Call after_sync() only after the caller's ordinary immediate-list synchronization
// (for example the existing top-k readback sync). Command-submit failures propagate through Runtime.
template<class Runtime, class Module>
class GpuLogitFilterDevice {
    using Kernel = decltype(std::declval<Runtime&>().try_get_kernel(std::declval<Module>(), ""));
    Runtime& rt_;
    int vocab_;
    Kernel sparse_ = nullptr, mask_ = nullptr;
    std::byte* host_ = nullptr;
    std::byte* device_ = nullptr;
    size_t alloc_bytes_ = 0;
    bool pending_ = false;
public:
    GpuLogitFilterDevice(Runtime& rt, Module mod_xe2_256, std::type_identity_t<Module> mod_xe2_128, int vocab_size)
        : rt_(rt), vocab_(vocab_size) {
        for (auto mod_xe2_cand : {mod_xe2_128, mod_xe2_256}) {
            if (!mod_xe2_cand) continue;
            sparse_ = rt_.try_get_kernel(mod_xe2_cand, "xe2_logit_sparse_penalties_f32");
            mask_ = rt_.try_get_kernel(mod_xe2_cand, "xe2_logit_bitmask_f32");
            if (sparse_ && mask_) break;
        }
        if (!sparse_ || !mask_ || vocab_ <= 0) return;
        alloc_bytes_ = 12u * (GpuLogitFilterPlan::kMaxSparseItems + 1) + 4u * (1 + (vocab_ - 1) / 32);
        host_ = static_cast<std::byte*>(rt_.alloc_host(alloc_bytes_));
        device_ = static_cast<std::byte*>(rt_.alloc_device(alloc_bytes_));
    }
    ~GpuLogitFilterDevice() {
        try {
            if constexpr (requires { rt_.free_host(host_); rt_.free_device(device_, alloc_bytes_); }) {
                if (pending_) {
                    if constexpr (requires { rt_.sync(); }) rt_.sync();
                    pending_ = false;
                }
                if (host_) rt_.free_host(host_);
                if (device_) rt_.free_device(device_, alloc_bytes_);
            }
        } catch (...) {
        }
    }
    GpuLogitFilterDevice(const GpuLogitFilterDevice&) = delete;
    GpuLogitFilterDevice& operator=(const GpuLogitFilterDevice&) = delete;
    bool available() const { return device_ != nullptr; }
    // Only after the caller's normal immediate-list sync, e.g. for top-k readback.
    void after_sync() { pending_ = false; }
    bool apply(void* logits, int row_stride, int row, const GpuLogitFilterPlan& plan, GrammarGpuMaskView mask = {}) {
        if (!available() || pending_ || !logits || row < 0 || row_stride < vocab_ ||
            rt_.active_cl_ != rt_.cmdlist_ || !gpu_filter_compatible(plan, vocab_, mask)) return false;
        const bool bits = mask.kind != GrammarGpuMaskView::Kind::Passthrough;
        const int veto = mask.suppressed_token_id >= 0 ? mask.suppressed_token_id : plan.suppressed_token_id();
        const int n = static_cast<int>(plan.items().size());
        auto* ids = reinterpret_cast<int32_t*>(host_);
        auto* adds = reinterpret_cast<float*>(host_ + 4 * n);
        auto* reps = reinterpret_cast<float*>(host_ + 8 * n);
        bool counted = false;
        for (int i = 0; i < n; ++i) {
            const auto& t = plan.items()[i];
            ids[i] = t.id;
            adds[i] = t.add_bias;
            reps[i] = t.count ? -static_cast<float>(t.count) : t.rep_penalty;
            counted |= t.count != 0;
        }
        if (counted) {
            // Negative rep lanes carry -count; only counted rows need the three shared scalars.
            reps[n] = plan.repetition_penalty();
            reps[n + 1] = plan.presence_penalty();
            reps[n + 2] = plan.frequency_penalty();
        }
        const size_t offset = 12u * (n + counted);
        const size_t mask_bytes = bits ? 4u * mask.num_words : 0;
        if (bits) std::memcpy(host_ + offset, mask.bitmask_words, mask_bytes);
        if (offset + mask_bytes) {
            rt_.h2d(device_, host_, offset + mask_bytes);
            pending_ = true;
        }
        if (n) rt_.launch(sparse_, (n + 127) / 128, 1, 1, 128, 1, 1,
                         logits, device_, device_ + 8 * n, device_ + 4 * n, n, vocab_, row_stride, row);
        if (bits || (veto >= 0 && veto < vocab_))
            rt_.launch(mask_, bits ? (uint32_t(vocab_) + 127) / 128 : 1u, 1, 1, 128, 1, 1,
                       logits, bits ? device_ + offset : device_, vocab_, veto, int(bits), row_stride, row);
        return true;
    }
};

inline SamplingParams sampling_without_penalties(const SamplingParams& p) noexcept {
    SamplingParams clean;
    clean.temperature = p.temperature;
    clean.top_k = p.top_k;
    clean.top_p = p.top_p;
    clean.min_p = p.min_p;
    return clean;
}

template <class Engine>
bool engine_can_gpu_filter_logits(const Engine& engine, const SamplingParams& sp, bool filter_enabled) noexcept {
    if (!filter_enabled || sp.reports_logprobs()) return false;
    if constexpr (requires { engine.d_logits_; engine.l0_; }) {
        if (!engine.d_logits_) return false;
        if constexpr (requires { engine.tp_size_; }) {
            if (engine.tp_size_ != 1) return false;
        }
        if constexpr (requires { engine.shard_.size; }) {
            if (engine.shard_.size != 1) return false;
        }
        if constexpr (requires { engine.peers_; }) {
            if (!engine.peers_.empty()) return false;
        }
        if constexpr (requires { engine.exl3_deferred_softcap(); }) {
            if (engine.exl3_deferred_softcap()) return false;
        }
        const SamplingParams clean = sampling_without_penalties(sp);
        if (clean.temperature <= 0.0f) return true;
        if (clean.top_k >= 1 && clean.top_k <= 64) return true;
        if constexpr (requires(Engine& e, GpuTop64Mass& g) { e.read_top64_and_mass(1.0f, g); }) {
            return Sampler::nucleus_from_topk_ok(clean);
        }
    }
    return false;
}

template <class Engine, class FilterDev, class SamplerT, class FallbacksT>
bool try_sample_gpu_filtered_row(Engine& engine, FilterDev* filter, GpuLogitFilterPlan& plan,
                                 int vocab_size, const SamplingParams& sp, SamplerT& sampler,
                                 StructuredOutput* so, const std::set<int>& eos_ids,
                                 std::vector<float>& logits_host, FallbacksT& nucleus_fallbacks,
                                 int& out_tok) {
    if (!filter || !filter->available() || !plan.fits() || sp.reports_logprobs() ||
        !engine_can_gpu_filter_logits(engine, sp, true)) return false;
    if constexpr (!requires { engine.d_logits_; }) {
        (void)engine; (void)vocab_size; (void)sampler; (void)so; (void)eos_ids;
        (void)logits_host; (void)nucleus_fallbacks; (void)out_tok;
        return false;
    } else {
    GrammarGpuMaskView mask{};
    if (so != nullptr) mask = so->prepare_gpu_bitmask(eos_ids, sp.suppressed_token_id, vocab_size);
    if (!gpu_filter_compatible(plan, vocab_size, mask)) return false;

    if (mask.kind == GrammarGpuMaskView::Kind::ForcedSingle) {
        const int forced = mask.forced_token_id;
        sampler.advance_forced_draws(std::span<const int>(&forced, 1), sp);
        plan.push_generated(forced);
        if (so && !eos_ids.count(forced)) so->accept(forced);
        out_tok = forced;
        return true;
    }

    const SamplingParams clean = sampling_without_penalties(sp);
    const bool use_tk = (clean.temperature <= 0.0f) || (clean.top_k >= 1 && clean.top_k <= 64);
    bool use_nuc = false;
    if constexpr (requires(GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
        use_nuc = !use_tk && Sampler::nucleus_from_topk_ok(clean);
    }
    if (!use_tk && !use_nuc) return false;

    if constexpr (requires { engine.topk_ready_; }) engine.topk_ready_ = false;
    if constexpr (requires { engine.m1_topk_ready_; }) {
        engine.m1_topk_ready_ = false;
        engine.m1_mass_ready_ = false;
    }
    if (!filter->apply(engine.d_logits_, vocab_size, 0, plan, mask)) return false;

    auto check_logit_bias_finite = [&](const float* row) {
        if (!sp.logit_bias.empty() &&
            std::none_of(row, row + vocab_size, [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("no finite token remains after logit_bias");
        }
    };

    int picked = 0;
    if (use_tk) {
        float tk_v[64];
        int tk_i[64];
        engine.read_topk_logits(1, 64, tk_v, tk_i);
        filter->after_sync();
        if (!std::isfinite(tk_v[0])) {
            if ((int)logits_host.size() < vocab_size) logits_host.resize((size_t)vocab_size);
            engine.read_all_logits(logits_host.data(), 1);
            check_logit_bias_finite(logits_host.data());
            picked = sampler.sample_one(logits_host.data(), vocab_size, clean);
        } else if (clean.temperature <= 0.0f) {
            picked = tk_i[0];
        } else {
            picked = sampler.sample_from_topk(tk_v, tk_i, 64, clean);
        }
        sampler.record_penalties(picked, sp);
    } else {
        if constexpr (requires(GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
            GpuTop64Mass g{};
            engine.read_top64_and_mass(clean.temperature, g);
            filter->after_sync();
            if (!sampler.sample_nucleus_from_topk(g, vocab_size, clean, picked)) {
                if ((int)logits_host.size() < vocab_size) logits_host.resize((size_t)vocab_size);
                engine.read_all_logits(logits_host.data(), 1);
                check_logit_bias_finite(logits_host.data());
                picked = sampler.sample_one(logits_host.data(), vocab_size, clean);
                nucleus_fallbacks += 1;
            }
            sampler.record_penalties(picked, sp);
        }
    }
    plan.push_generated(picked);
    if (so && !eos_ids.count(picked)) so->accept(picked);
    out_tok = picked;
    return true;
    }
}

} // namespace xe2
