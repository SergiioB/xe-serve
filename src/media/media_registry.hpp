// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2::media {

enum class MediaKind {
    Image = 0,
    Video = 1,
};

enum class LayoutCapability {
    None = 0,
    Prompt = 1,
    Native = 2,
};

struct MediaModelProfile {
    std::string id;
    std::string label;
    MediaKind kind = MediaKind::Image;
    int max_width = 1024;
    int max_height = 1024;
    int dim_multiple = 16;
    int max_references = 0;
    int max_frames = 1;
    int default_steps = 20;
    bool supports_edits = false;
    LayoutCapability layout = LayoutCapability::None;
};

struct MediaRequestSpec {
    std::string model_id;
    std::string prompt;
    int width = 1024;
    int height = 1024;
    int frames = 1;
    int steps = 0;
    int reference_count = 0;
    bool is_edit = false;
    bool has_native_layout = false;
};

class MediaRegistry {
public:
    static MediaRegistry with_defaults() {
        MediaRegistry reg;
        // Phase 1 Image backends aligned with Danmoreng/xe-imagen (ADR-008).
        reg.register_profile(MediaModelProfile{
            .id = "ideogram-4.6-dev",
            .label = "Ideogram 4.6 Dev",
            .kind = MediaKind::Image,
            .max_width = 4096,
            .max_height = 4096,
            .dim_multiple = 16,
            .max_references = 16,
            .max_frames = 1,
            .default_steps = 28,
            .supports_edits = true,
            .layout = LayoutCapability::Native,
        });
        reg.register_profile(MediaModelProfile{
            .id = "flux3-klein",
            .label = "FLUX.3 Image Klein",
            .kind = MediaKind::Image,
            .max_width = 4096,
            .max_height = 4096,
            .dim_multiple = 16,
            .max_references = 10,
            .max_frames = 1,
            .default_steps = 20,
            .supports_edits = true,
            .layout = LayoutCapability::Prompt,
        });
        reg.register_profile(MediaModelProfile{
            .id = "anima-turbo-1.2b",
            .label = "Anima Turbo 1.2B",
            .kind = MediaKind::Image,
            .max_width = 1920,
            .max_height = 1920,
            .dim_multiple = 16,
            .max_references = 0,
            .max_frames = 1,
            .default_steps = 8,
            .supports_edits = false,
            .layout = LayoutCapability::None,
        });
        return reg;
    }

    void register_profile(MediaModelProfile profile) {
        if (profile.id.empty()) throw std::invalid_argument("media: profile id must not be empty");
        if (profile.max_width <= 0 || profile.max_height <= 0 || profile.dim_multiple <= 0) {
            throw std::invalid_argument("media: invalid profile geometry for " + profile.id);
        }
        if (profile.max_frames <= 0) throw std::invalid_argument("media: max_frames must be >= 1");
        for (const auto& existing : profiles_) {
            if (existing.id == profile.id) {
                throw std::invalid_argument("media: duplicate profile id " + profile.id);
            }
        }
        profiles_.push_back(std::move(profile));
    }

    const MediaModelProfile* find(const std::string& id) const noexcept {
        for (const auto& p : profiles_) {
            if (p.id == id) return &p;
        }
        return nullptr;
    }

    const std::vector<MediaModelProfile>& profiles() const noexcept { return profiles_; }

    // Fail-closed request validation against the registered backend profile.
    void validate_request(const MediaRequestSpec& req) const {
        const MediaModelProfile* p = find(req.model_id);
        if (!p) throw std::invalid_argument("media: unknown model profile '" + req.model_id + "'");
        if (req.prompt.empty()) throw std::invalid_argument("media: prompt must not be empty");
        if (req.width <= 0 || req.height <= 0) {
            throw std::invalid_argument("media: width and height must be positive");
        }
        if (req.width > p->max_width || req.height > p->max_height) {
            throw std::invalid_argument("media: requested resolution exceeds profile max (" +
                                        std::to_string(p->max_width) + "x" + std::to_string(p->max_height) + ")");
        }
        if ((req.width % p->dim_multiple) != 0 || (req.height % p->dim_multiple) != 0) {
            throw std::invalid_argument("media: width and height must be multiples of " +
                                        std::to_string(p->dim_multiple));
        }
        if (req.frames < 1 || req.frames > p->max_frames) {
            throw std::invalid_argument("media: frames must be in [1, " + std::to_string(p->max_frames) + "]");
        }
        if (req.reference_count < 0 || req.reference_count > p->max_references) {
            throw std::invalid_argument("media: reference_count exceeds profile limit (" +
                                        std::to_string(p->max_references) + ")");
        }
        if (req.is_edit && !p->supports_edits) {
            throw std::invalid_argument("media: model '" + p->id + "' does not support image editing");
        }
        if (req.has_native_layout && p->layout != LayoutCapability::Native) {
            throw std::invalid_argument("media: model '" + p->id + "' does not support native layout conditioning");
        }
    }

private:
    std::vector<MediaModelProfile> profiles_;
};

}  // namespace xe2::media
