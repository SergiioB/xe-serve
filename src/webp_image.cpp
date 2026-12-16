// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "webp_image.hpp"

// Empty translation unit unless the build links the vendored libwebp (the CMake build defines
// XE_HAVE_WEBP; the audit's -fsyntax-only sweep over src/*.cpp and the cpu_suites g++ builds do
// not, and must keep passing without the library).
#ifdef XE_HAVE_WEBP

#include <webp/decode.h>

#include <cstring>

namespace xe2 {
namespace vision {

namespace {
// Same safe-bounds gate as decode_image_rgb's stb_image path: WebP allows up to 16383x16383,
// so the dimension check must run before WebPDecodeRGBA allocates w*h*4 bytes.
constexpr int kMaxSide = 16384;
constexpr int64_t kMaxPixels = 64LL * 1024LL * 1024LL;

bool bounds_ok(int w, int h, std::string& err) {
    if (w <= 0 || h <= 0 || w > kMaxSide || h > kMaxSide
        || (int64_t)w * (int64_t)h > kMaxPixels) {
        err = "Image dimensions out of safe bounds (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    return true;
}
}  // namespace

bool is_webp_bytes(const uint8_t* bytes, size_t len) {
    return bytes && len >= 12
        && std::memcmp(bytes, "RIFF", 4) == 0
        && std::memcmp(bytes + 8, "WEBP", 4) == 0;
}

bool webp_image_info(const uint8_t* bytes, size_t len, int& out_w, int& out_h, std::string& err) {
    if (!bytes || len == 0) {
        err = "Empty or oversized image buffer";
        return false;
    }
    int w = 0, h = 0;
    if (!WebPGetInfo(bytes, len, &w, &h)) {
        err = "Unsupported or corrupt image: WebP header invalid";
        return false;
    }
    if (!bounds_ok(w, h, err)) return false;
    out_w = w;
    out_h = h;
    return true;
}

bool webp_decode_rgb(const uint8_t* bytes, size_t len, int& out_w, int& out_h,
                     std::vector<uint8_t>& out_rgb, std::string& err) {
    if (!bytes || len == 0) {
        err = "Empty or oversized image buffer";
        return false;
    }
    int w = 0, h = 0;
    if (!WebPGetInfo(bytes, len, &w, &h)) {
        err = "Unsupported or corrupt image: WebP header invalid";
        return false;
    }
    if (!bounds_ok(w, h, err)) return false;
    // Covers VP8 (lossy), VP8L (lossless) and the alpha/extended containers; an animated
    // WebP decodes its first frame. Alpha is dropped to keep the 3-channel RGB contract.
    uint8_t* rgba = WebPDecodeRGBA(bytes, len, &w, &h);
    if (!rgba) {
        err = "Unsupported or corrupt image: WebP decode failed";
        return false;
    }
    out_rgb.resize((size_t)w * (size_t)h * 3u);
    for (size_t i = 0, j = 0; i < (size_t)w * (size_t)h; ++i, j += 4) {
        out_rgb[3 * i + 0] = rgba[j + 0];
        out_rgb[3 * i + 1] = rgba[j + 1];
        out_rgb[3 * i + 2] = rgba[j + 2];
    }
    WebPFree(rgba);
    out_w = w;
    out_h = h;
    return true;
}

}  // namespace vision
}  // namespace xe2

#endif  // XE_HAVE_WEBP
