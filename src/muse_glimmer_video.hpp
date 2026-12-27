// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// CPU-only MP4 (H.264) / WebM (VP8/VP9/AV1) decoder for Muse Glimmer video
// prompts, mirroring the muse-inference design
// (third-party/executorch .../muse_glimmer_video_ffmpeg.cpp) but with no CUDA
// dependency: libavformat/libavcodec/libswscale run on the host and only RGB
// frame pairs are handed to the Xe vision encoder.
// A "pair" is two consecutive sampled frames at one grid; the vision encoder
// packs both into one temporal patch (patch_temporal == 2), exactly as for
// single images. Gated on XE_FFMPEG; without it muse_glimmer_video_available()
// returns false and video_url requests fail closed.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xe2 {

// One sampled frame pair, already resized to the target grid in pixels.
struct MuseGlimmerVideoFramePair {
    std::vector<uint8_t> rgb_first;  // [target_h * target_w * 3], row-major RGB24
    std::vector<uint8_t> rgb_second;
    int target_h = 0;                // pixels, multiple of patch_size
    int target_w = 0;
    int grid_h = 0;                  // target_h / patch_size
    int grid_w = 0;
    int num_tokens = 0;              // (grid_h / merge) * (grid_w / merge)
    double timestamp = 0.0;          // seconds of the first frame in the source
};

struct MuseGlimmerVideoLimits {
    size_t max_encoded_bytes = 20ULL << 20;
    int64_t max_source_frames = 18000;
    int64_t max_source_frame_pixels = 64LL << 20;
    int64_t max_video_tokens = 4096; // cap on total soft tokens across all pairs
};

// Returns false when FFmpeg was not linked or the decoder is unavailable.
bool muse_glimmer_video_available();

// Decodes `bytes` into frame pairs. Throws std::runtime_error on invalid or
// unsupported input (non-MP4/WebM, unsupported codec, limits exceeded).
std::vector<MuseGlimmerVideoFramePair> decode_muse_glimmer_video(
    const uint8_t* bytes, size_t len, const MuseGlimmerVideoLimits& limits,
    int patch_size, int merge_size, int max_tokens_per_pair);

} // namespace xe2
