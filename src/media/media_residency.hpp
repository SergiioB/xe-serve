// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>

namespace xe2::media {

enum class ResidentSlot {
    Empty = 0,
    Llm = 1,
    Media = 2,
};

struct ResidencyHooks {
    std::function<void()> load_llm;
    std::function<void()> unload_llm;
    std::function<void(const std::string& model_id)> load_media;
    std::function<void()> unload_media;
};

struct ResidencyStats {
    int llm_loads = 0;
    int llm_unloads = 0;
    int media_loads = 0;
    int media_unloads = 0;
    int sleeps = 0;
};

// Coordinates GPU residency between autoregressive LLM serving and diffusion media generation (ADR-008):
//   - Dedicated device mode (llm_device != media_device): LLM and Media stay resident concurrently (zero swaps).
//   - Shared single-GPU mode (llm_device == media_device): mutual-exclusion slot with automatic evict/reload
//     and explicit GPU sleep().
class MediaResidencyManager {
public:
    MediaResidencyManager(int llm_device, int media_device, ResidencyHooks hooks = {})
        : llm_device_(llm_device),
          media_device_(media_device),
          shared_gpu_(llm_device == media_device),
          hooks_(std::move(hooks)) {}

    bool shared_gpu() const noexcept { return shared_gpu_; }
    int llm_device() const noexcept { return llm_device_; }
    int media_device() const noexcept { return media_device_; }

    void activate_llm() {
        std::lock_guard<std::mutex> lk(mu_);
        if (llm_resident_) return;
        if (shared_gpu_ && media_resident_) {
            unload_media_locked();
        }
        if (hooks_.load_llm) hooks_.load_llm();
        llm_resident_ = true;
        ++stats_.llm_loads;
    }

    void activate_media(const std::string& model_id) {
        if (model_id.empty()) throw std::invalid_argument("media_residency: model_id must not be empty");
        std::lock_guard<std::mutex> lk(mu_);
        if (media_resident_ && active_media_id_ == model_id) return;
        if (media_resident_) {
            unload_media_locked();
        }
        if (shared_gpu_ && llm_resident_) {
            unload_llm_locked();
        }
        if (hooks_.load_media) hooks_.load_media(model_id);
        media_resident_ = true;
        active_media_id_ = model_id;
        ++stats_.media_loads;
    }

    void sleep_all() {
        std::lock_guard<std::mutex> lk(mu_);
        if (media_resident_) unload_media_locked();
        if (llm_resident_) unload_llm_locked();
        ++stats_.sleeps;
    }

    bool llm_resident() const {
        std::lock_guard<std::mutex> lk(mu_);
        return llm_resident_;
    }

    bool media_resident() const {
        std::lock_guard<std::mutex> lk(mu_);
        return media_resident_;
    }

    std::string active_media_id() const {
        std::lock_guard<std::mutex> lk(mu_);
        return active_media_id_;
    }

    ResidencyStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    void unload_llm_locked() {
        if (hooks_.unload_llm) hooks_.unload_llm();
        llm_resident_ = false;
        ++stats_.llm_unloads;
    }

    void unload_media_locked() {
        if (hooks_.unload_media) hooks_.unload_media();
        media_resident_ = false;
        active_media_id_.clear();
        ++stats_.media_unloads;
    }

    int llm_device_ = 0;
    int media_device_ = 0;
    bool shared_gpu_ = true;
    ResidencyHooks hooks_;
    mutable std::mutex mu_;
    bool llm_resident_ = false;
    bool media_resident_ = false;
    std::string active_media_id_;
    ResidencyStats stats_;
};

}  // namespace xe2::media
