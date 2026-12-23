// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Optional zero-bloat runtime WebP decoder backed by dlopen(libwebp.so.{7,6,}).
// Zero build-time dependency on libwebp headers or vendored codec code.

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <vector>

namespace xe2 {
namespace webp {

// Returns true iff the buffer starts with a full 12-byte RIFF....WEBP container header.
inline bool is_webp_magic(const uint8_t* bytes, size_t len) {
    if (!bytes || len < 12) return false;
    return std::memcmp(bytes, "RIFF", 4) == 0 && std::memcmp(bytes + 8, "WEBP", 4) == 0;
}

// Returns true for truncated RIFF containers that are shorter than the 12-byte WebP signature.
inline bool is_truncated_riff_header(const uint8_t* bytes, size_t len) {
    if (!bytes || len < 4 || len >= 12) return false;
    return std::memcmp(bytes, "RIFF", 4) == 0;
}

struct WebpApi {
    using GetInfoFn = int (*)(const uint8_t* data, size_t data_size, int* width, int* height);
    using DecodeRGBFn = uint8_t* (*)(const uint8_t* data, size_t data_size, int* width, int* height);
    using DecodeRGBAFn = uint8_t* (*)(const uint8_t* data, size_t data_size, int* width, int* height);
    using FreeFn = void (*)(void* ptr);

    void* handle = nullptr;
    GetInfoFn get_info = nullptr;
    DecodeRGBFn decode_rgb = nullptr;
    DecodeRGBAFn decode_rgba = nullptr;
    FreeFn free_fn = nullptr;
    bool loaded = false;
    const char* soname = nullptr;
};

inline const char* missing_libwebp_message() {
    return "WebP image received, but system libwebp (libwebp.so.7) is not installed; install libwebp7 or convert image to PNG/JPEG";
}

inline const WebpApi& load_webp_api() {
    static WebpApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        static const char* const kCandidates[] = {"libwebp.so.7", "libwebp.so.6", "libwebp.so"};
        for (const char* name : kCandidates) {
            void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            auto get_info = reinterpret_cast<WebpApi::GetInfoFn>(dlsym(h, "WebPGetInfo"));
            auto decode_rgb = reinterpret_cast<WebpApi::DecodeRGBFn>(dlsym(h, "WebPDecodeRGB"));
            auto decode_rgba = reinterpret_cast<WebpApi::DecodeRGBAFn>(dlsym(h, "WebPDecodeRGBA"));
            auto free_fn = reinterpret_cast<WebpApi::FreeFn>(dlsym(h, "WebPFree"));
            if (get_info && decode_rgb && decode_rgba && free_fn) {
                api.handle = h;
                api.get_info = get_info;
                api.decode_rgb = decode_rgb;
                api.decode_rgba = decode_rgba;
                api.free_fn = free_fn;
                api.soname = name;
                api.loaded = true;
                return;
            }
            dlclose(h);
        }
    });
    return api;
}

inline bool is_available() {
    return load_webp_api().loaded;
}

// Header-only probe for WebP dimensions without decoding the pixel payload.
// On non-WebP input returns false with `handled == false` and `err` cleared.
inline bool probe_webp_info_if_magic(const uint8_t* bytes, size_t len,
                                     int& out_w, int& out_h,
                                     bool& handled, std::string& err) {
    handled = false;
    err.clear();
    if (!bytes || len == 0) return false;
    if (is_truncated_riff_header(bytes, len)) {
        handled = true;
        err = "Truncated RIFF/WebP image header (" + std::to_string(len) + " bytes)";
        return false;
    }
    if (!is_webp_magic(bytes, len)) return false;

    handled = true;
    const WebpApi& api = load_webp_api();
    if (!api.loaded) {
        err = missing_libwebp_message();
        return false;
    }
    int w = 0, h = 0;
    if (!api.get_info(bytes, len, &w, &h) || w <= 0 || h <= 0) {
        err = "Unsupported or corrupt WebP image header";
        return false;
    }
    if (w > 16384 || h > 16384 || static_cast<int64_t>(w) * static_cast<int64_t>(h) > 64LL * 1024LL * 1024LL) {
        err = "Image dimensions out of safe bounds (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    out_w = w;
    out_h = h;
    return true;
}

// Decodes a WebP image into tightly packed RGB (channels == 3) or RGBA (channels == 4).
// On non-WebP input returns false with `err` cleared (caller should pass through to stb_image).
// On WebP input, fails closed with an explicit actionable diagnostic when libwebp is missing,
// the header is corrupt/truncated, or dimensions exceed safe limits.
inline bool decode_webp_if_magic(const uint8_t* bytes, size_t len, int desired_channels,
                                 int& out_w, int& out_h, std::vector<uint8_t>& out_pixels,
                                 bool& handled, std::string& err) {
    handled = false;
    err.clear();
    if (!bytes || len == 0) return false;
    if (is_truncated_riff_header(bytes, len)) {
        handled = true;
        err = "Truncated RIFF/WebP image header (" + std::to_string(len) + " bytes)";
        return false;
    }
    if (!is_webp_magic(bytes, len)) return false;

    handled = true;
    if (desired_channels != 3 && desired_channels != 4) {
        err = "Unsupported WebP channel request (" + std::to_string(desired_channels) + "; expected 3 or 4)";
        return false;
    }

    const WebpApi& api = load_webp_api();
    if (!api.loaded) {
        err = missing_libwebp_message();
        return false;
    }

    int w = 0, h = 0;
    if (!api.get_info(bytes, len, &w, &h) || w <= 0 || h <= 0) {
        err = "Unsupported or corrupt WebP image header";
        return false;
    }
    if (w > 16384 || h > 16384 || static_cast<int64_t>(w) * static_cast<int64_t>(h) > 64LL * 1024LL * 1024LL) {
        err = "Image dimensions out of safe bounds (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }

    int dec_w = 0, dec_h = 0;
    uint8_t* raw = (desired_channels == 4)
        ? api.decode_rgba(bytes, len, &dec_w, &dec_h)
        : api.decode_rgb(bytes, len, &dec_w, &dec_h);
    struct WebpFreeGuard {
        uint8_t* ptr = nullptr;
        void (*free_fn)(void*) = nullptr;
        ~WebpFreeGuard() { if (ptr && free_fn) free_fn(ptr); }
    } raw_guard{raw, api.free_fn};
    if (!raw || dec_w <= 0 || dec_h <= 0) {
        err = "Failed to decode WebP image payload";
        return false;
    }
    out_w = dec_w;
    out_h = dec_h;
    const size_t nbytes = static_cast<size_t>(dec_w) * static_cast<size_t>(dec_h) * static_cast<size_t>(desired_channels);
    out_pixels.assign(raw, raw + nbytes);
    return true;
}

// Convenience wrapper matching decode_image_rgb in qwen4_vision.cpp.
inline bool decode_webp_rgb_if_magic(const uint8_t* bytes, size_t len,
                                     int& out_w, int& out_h, std::vector<uint8_t>& out_rgb,
                                     bool& handled, std::string& err) {
    return decode_webp_if_magic(bytes, len, 3, out_w, out_h, out_rgb, handled, err);
}

} // namespace webp
} // namespace xe2
