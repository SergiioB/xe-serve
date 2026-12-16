// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// WebP image probing and decoding for the vision encoder. stb_image has no WebP decoder, so
// WebP uploads (e.g. alpha-carrying images re-encoded as WebP by OpenAI-compatible clients)
// failed with "Unsupported or corrupt image: unknown image type". This small translation unit
// wraps the vendored libwebp decode API (third_party/libwebp) behind the same RGB contract as
// vision::decode_image_rgb: 8-bit RGB, alpha dropped, single frame, first frame of an animation.
//
// Only compiled and called when the build defines XE_HAVE_WEBP (the CMake build links libwebp;
// the GPU-free cpu_suites g++ builds of qwen4_vision.cpp do not).

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xe2 {
namespace vision {

/** Whether the bytes carry a RIFF/WEBP container header (WebP sniff, like stb_image's format probe). */
bool is_webp_bytes(const uint8_t* bytes, size_t len);

/** Read a WebP's dimensions without decoding pixels. Returns false with `err` set on bad input. */
bool webp_image_info(const uint8_t* bytes, size_t len, int& out_w, int& out_h, std::string& err);

/**
 * Decode one WebP to 8-bit RGB, matching decode_image_rgb's contract: the safe-bounds check
 * (16384 per side, 64 Mpx total) runs before allocation, alpha is dropped (as stb_image's
 * 3-channel output drops it for PNG), and only the first frame of an animation is read.
 * @returns false with `err` set when the container is not decodable.
 */
bool webp_decode_rgb(const uint8_t* bytes, size_t len, int& out_w, int& out_h,
                     std::vector<uint8_t>& out_rgb, std::string& err);

}  // namespace vision
}  // namespace xe2
