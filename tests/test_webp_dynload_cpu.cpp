// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for src/webp_dynload.hpp (optional runtime libwebp decoding).
#include "../src/webp_dynload.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

// Genuine 2x2 lossless VP8L WebP: (255,0,0), (0,255,0), (0,0,255), (255,255,0).
static const uint8_t kTiny2x2WebP[52] = {
    0x52, 0x49, 0x46, 0x46, 0x2c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50,
    0x56, 0x50, 0x38, 0x4c, 0x1f, 0x00, 0x00, 0x00, 0x2f, 0x01, 0x40, 0x00,
    0x00, 0x1f, 0x20, 0x10, 0x48, 0xda, 0x1f, 0x7a, 0x8d, 0xf9, 0x17, 0x10,
    0x14, 0xf9, 0x3f, 0xda, 0xfc, 0x07, 0x5f, 0x24, 0xe0, 0x07, 0x08, 0x11,
    0xfd, 0x0f, 0x01, 0x00
};

static const uint8_t kExpectedRgb[12] = {
    255, 0, 0,   0, 255, 0,
    0, 0, 255,   255, 255, 0
};

int main(int argc, char** argv) {
    const bool require_libwebp = argc == 2 && std::strcmp(argv[1], "--require-libwebp") == 0;
    if (argc != 1 && !require_libwebp) {
        std::fprintf(stderr, "Usage: %s [--require-libwebp]\n", argv[0]);
        return 2;
    }
    std::printf("test_webp_dynload_cpu\n");

    // 1. Magic-byte detection.
    CHECK(xe2::webp::is_webp_magic(kTiny2x2WebP, sizeof(kTiny2x2WebP)));
    CHECK(!xe2::webp::is_webp_magic(nullptr, 16));
    CHECK(!xe2::webp::is_webp_magic(kTiny2x2WebP, 11));
    const uint8_t png_magic[12] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0};
    const uint8_t wav_magic[12] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E'};
    CHECK(!xe2::webp::is_webp_magic(png_magic, sizeof(png_magic)));
    CHECK(!xe2::webp::is_webp_magic(wav_magic, sizeof(wav_magic)));

    // 2. Non-WebP passthrough (handled == false, err empty).
    {
        int w = 0, h = 0;
        std::vector<uint8_t> rgb;
        bool handled = true;
        std::string err = "dirty";
        bool ok = xe2::webp::decode_webp_rgb_if_magic(png_magic, sizeof(png_magic), w, h, rgb, handled, err);
        CHECK(!ok);
        CHECK(!handled);
        CHECK(err.empty());
    }
    {
        int w = 0, h = 0;
        std::vector<uint8_t> rgb;
        bool handled = true;
        std::string err;
        bool ok = xe2::webp::decode_webp_rgb_if_magic(wav_magic, sizeof(wav_magic), w, h, rgb, handled, err);
        CHECK(!ok && !handled && err.empty());
    }

    // 3. Truncated RIFF header rejected cleanly (handled == true).
    {
        const uint8_t trunc[8] = {'R', 'I', 'F', 'F', 0x10, 0x00, 0x00, 0x00};
        CHECK(xe2::webp::is_truncated_riff_header(trunc, sizeof(trunc)));
        int w = 0, h = 0;
        std::vector<uint8_t> rgb;
        bool handled = false;
        std::string err;
        bool ok = xe2::webp::decode_webp_rgb_if_magic(trunc, sizeof(trunc), w, h, rgb, handled, err);
        CHECK(!ok && handled && err.find("Truncated") != std::string::npos);
    }

    // 4. Unsupported channel request fails closed.
    {
        int w = 0, h = 0;
        std::vector<uint8_t> px;
        bool handled = false;
        std::string err;
        bool ok = xe2::webp::decode_webp_if_magic(kTiny2x2WebP, sizeof(kTiny2x2WebP), 2, w, h, px, handled, err);
        CHECK(!ok && handled && err.find("channel") != std::string::npos);
    }

    // 5. Missing libwebp diagnostic text contract.
    {
        const std::string msg = xe2::webp::missing_libwebp_message();
        CHECK(msg.find("libwebp.so.7") != std::string::npos);
        CHECK(msg.find("libwebp7") != std::string::npos);
        CHECK(msg.find("PNG/JPEG") != std::string::npos);
    }

    // 6. Live decode when system libwebp is installed, or clean missing-libwebp diagnostic when absent.
    {
        int w = 0, h = 0;
        std::vector<uint8_t> rgb, rgba;
        bool handled = false;
        std::string err;
        const bool ok_rgb = xe2::webp::decode_webp_rgb_if_magic(
            kTiny2x2WebP, sizeof(kTiny2x2WebP), w, h, rgb, handled, err);
        CHECK(handled);
        if (xe2::webp::is_available()) {
            CHECK(ok_rgb);
            CHECK(err.empty());
            CHECK(w == 2 && h == 2);
            CHECK(rgb.size() == 12);
            CHECK(std::memcmp(rgb.data(), kExpectedRgb, 12) == 0);

            bool h4 = false;
            std::string e4;
            int w4 = 0, h4px = 0;
            const bool ok_rgba = xe2::webp::decode_webp_if_magic(
                kTiny2x2WebP, sizeof(kTiny2x2WebP), 4, w4, h4px, rgba, h4, e4);
            CHECK(ok_rgba && h4 && e4.empty());
            CHECK(w4 == 2 && h4px == 2 && rgba.size() == 16);
            for (int i = 0; i < 4; ++i) {
                CHECK(rgba[i * 4 + 0] == kExpectedRgb[i * 3 + 0]);
                CHECK(rgba[i * 4 + 1] == kExpectedRgb[i * 3 + 1]);
                CHECK(rgba[i * 4 + 2] == kExpectedRgb[i * 3 + 2]);
                CHECK(rgba[i * 4 + 3] == 255);
            }

            // Corrupt payload with valid RIFF....WEBP header fails closed.
            const uint8_t bad_webp[16] = {'R','I','F','F', 8,0,0,0, 'W','E','B','P', 'X','X','X','X'};
            bool hb = false;
            std::string eb;
            std::vector<uint8_t> pb;
            int wb = 0, hbb = 0;
            CHECK(!xe2::webp::decode_webp_rgb_if_magic(bad_webp, sizeof(bad_webp), wb, hbb, pb, hb, eb));
            CHECK(hb && !eb.empty());
            std::printf("  (live libwebp decode verified)\n");
        } else {
            CHECK(!ok_rgb);
            CHECK(err == xe2::webp::missing_libwebp_message());
            CHECK(!require_libwebp);
            std::printf("  (libwebp absent: clean diagnostic verified)\n");
        }
    }

    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
