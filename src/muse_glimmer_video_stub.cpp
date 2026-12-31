// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Built only when XE_FFMPEG is off or FFmpeg is unavailable (CMake defines
// XE_SERVE_NO_FFMPEG and swaps this TU in place of the FFmpeg decoder).

#include "muse_glimmer_video.hpp"

#include <stdexcept>

namespace xe2 {

bool muse_glimmer_video_available() { return false; }

std::vector<MuseGlimmerVideoFramePair> decode_muse_glimmer_video(const uint8_t*, size_t,
                                                                 const MuseGlimmerVideoLimits&,
                                                                 int, int, int) {
    throw std::runtime_error("Muse Glimmer video: xe-serve was built without FFmpeg support");
}

} // namespace xe2
