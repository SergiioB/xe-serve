// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU check of the Mistral 5 / NemoChonk Pixtral vision encoder against a reference (no text model loaded).
//
//   cmake --build build --target test_nemochonk_vision_gpu
//   build/test_nemochonk_vision_gpu <model_dir> <kernel_dir> <image> [ref_f32.bin] [--vram]
//
// ref_f32.bin: raw FP32 [n_tokens, text_dim] embeddings from an independent FP32 Pixtral forward (e.g. a numpy port).
// Passes when the median per-token cosine similarity is >= 0.995 and the mean is >= 0.95. The 30-layer ViT is
// sensitive to BF16 activations on a few outlier tokens: a BF16 torch-style forward of a 448x336 image scores
// median 0.9983 / mean 0.966 / min 0.11 against the FP32 forward, and this encoder scores 0.9984 / 0.971 / 0.12.

#include "l0_runtime.hpp"
#include "nemochonk_vision.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model_dir> <kernel_dir> <image> [ref_f32.bin] [--vram]\n", argv[0]);
        return 2;
    }
    std::string ref_path;
    bool vram = false;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--vram") vram = true;
        else ref_path = a;
    }
    std::ifstream ifs(argv[3], std::ios::binary);
    std::vector<uint8_t> img((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (img.empty()) {
        std::fprintf(stderr, "cannot read %s\n", argv[3]);
        return 2;
    }

    xe2::L0Runtime rt(0);
    auto t0 = std::chrono::steady_clock::now();
    xe2::NemoChonkVisionEncoder enc(rt, argv[2], argv[1], vram);
    auto t1 = std::chrono::steady_clock::now();
    std::printf("load: %.1f s | residency=%s | device %.2f GiB | host %.2f GiB\n",
                std::chrono::duration<double>(t1 - t0).count(), vram ? "vram" : "ram",
                enc.device_weight_bytes() / 1073741824.0, enc.host_weight_bytes() / 1073741824.0);

    int gh = 0, gw = 0, nt = 0;
    std::string err;
    if (!enc.probe_image(img.data(), img.size(), gh, gw, nt, err)) {
        std::fprintf(stderr, "probe failed: %s\n", err.c_str());
        return 1;
    }
    t0 = std::chrono::steady_clock::now();
    const xe2::NcImageEmbeds e = enc.encode_image(img.data(), img.size());
    t1 = std::chrono::steady_clock::now();
    std::printf("encode: %dx%d tokens (%d patches) in %.1f ms\n", e.cols, e.rows, gh * gw,
                std::chrono::duration<double, std::milli>(t1 - t0).count());
    const int T = enc.config().text_dim;
    if (e.rows * e.cols != nt || (int)e.embeds_bf16.size() != nt * T) {
        std::fprintf(stderr, "FAIL: probe/encode token count mismatch\n");
        return 1;
    }
    double mabs = 0;
    bool finite = true;
    for (uint16_t b : e.embeds_bf16) {
        const float v = xe2::ncv::bf16_to_f32(b);
        finite = finite && std::isfinite(v);
        mabs += std::fabs(v);
    }
    std::printf("mean|x| = %.5f finite=%d\n", mabs / e.embeds_bf16.size(), (int)finite);
    if (!finite) return 1;
    {
        std::ofstream o(std::string(argv[3]) + ".xe_embeds.bin", std::ios::binary);
        o.write(reinterpret_cast<const char*>(e.embeds_bf16.data()), (std::streamsize)(e.embeds_bf16.size() * 2));
    }
    if (ref_path.empty()) return 0;

    std::ifstream rf(ref_path, std::ios::binary);
    std::vector<float> ref((size_t)nt * T);
    if (!rf.read(reinterpret_cast<char*>(ref.data()), (std::streamsize)(ref.size() * 4))) {
        std::fprintf(stderr, "cannot read %zu floats from %s\n", ref.size(), ref_path.c_str());
        return 2;
    }
    double min_cos = 1.0, sum_cos = 0.0, max_rel = 0.0;
    std::vector<double> all_cos;
    for (int t = 0; t < nt; ++t) {
        double dot = 0, na = 0, nb = 0, nd = 0;
        for (int d = 0; d < T; ++d) {
            const double a = xe2::ncv::bf16_to_f32(e.embeds_bf16[(size_t)t * T + d]), b = ref[(size_t)t * T + d];
            dot += a * b;
            na += a * a;
            nb += b * b;
            nd += (a - b) * (a - b);
        }
        const double cs = dot / std::sqrt(na * nb + 1e-30);
        min_cos = std::min(min_cos, cs);
        all_cos.push_back(cs);
        sum_cos += cs;
        max_rel = std::max(max_rel, std::sqrt(nd / (nb + 1e-30)));
    }
    const double mean_cos = sum_cos / nt;
    std::nth_element(all_cos.begin(), all_cos.begin() + nt / 2, all_cos.end());
    const double median_cos = all_cos[(size_t)nt / 2];
    std::printf("vs reference: cos median %.5f mean %.5f min %.5f | max rel L2 err %.4f\n", median_cos, mean_cos,
                min_cos, max_rel);
    const bool ok = median_cos >= 0.995 && mean_cos >= 0.95;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
