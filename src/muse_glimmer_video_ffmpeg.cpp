// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU MP4/WebM decoder for Muse Glimmer video prompts. Ported in spirit from
// muse-inference's muse_glimmer_video_ffmpeg.cpp (FFmpeg 8.0.4, in-memory AVIO,
// self-contained streams only) but re-targeted at xe-serve's vision encoder:
// MP4 (mov demuxer, H.264) and WebM (matroska demuxer, VP8/VP9/AV1) are decoded
// on the CPU, frames are sampled uniformly, resized on the CPU with Lanczos-3,
// and returned as consecutive frame pairs.

#include "muse_glimmer_video.hpp"

#include "muse_glimmer_vision_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string_view>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

namespace xe2 {
namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("Muse Glimmer video: " + msg); }

uint32_t be32(std::string_view b, size_t off) {
    const auto* p = reinterpret_cast<const uint8_t*>(b.data() + off);
    return (uint32_t{p[0]} << 24) | (uint32_t{p[1]} << 16) | (uint32_t{p[2]} << 8) | p[3];
}

// Read only direct children, skipping media payloads by their box size.
std::string_view next_box(std::string_view& boxes, std::string_view type) {
    while (boxes.size() >= 8) {
        size_t header = 8;
        uint64_t size = be32(boxes, 0);
        if (size == 1 && boxes.size() >= 16) {
            header = 16;
            size = ((uint64_t)be32(boxes, 8) << 32) | be32(boxes, 12);
        } else if (size == 0) {
            size = boxes.size();
        }
        if (size < header || size > boxes.size()) break;
        auto box = boxes.substr(0, size);
        boxes.remove_prefix(size);
        if (box.substr(4, 4) == type) return box.substr(header);
    }
    return {};
}

// Display size from tkhd (16.16 fixed point); reject non-self-contained streams.
bool display_size(const uint8_t* bytes, size_t len, int id, int& w, int& h) {
    std::string_view file(reinterpret_cast<const char*>(bytes), len);
    auto moov = next_box(file, "moov");
    while (!moov.empty()) {
        auto track = next_box(moov, "trak");
        if (track.empty()) break;
        auto header = next_box(track, "tkhd");
        if (header.empty() || (header[0] != 0 && header[0] != 1)) return false;
        const bool v1 = header[0] == 1;
        const size_t offset = v1 ? 88 : 76;
        if (header.size() < offset + 8 || be32(header, v1 ? 20 : 12) != static_cast<uint32_t>(id)) continue;
        w = int(be32(header, offset) >> 16);
        h = int(be32(header, offset + 4) >> 16);
        auto media = next_box(track, "mdia");
        auto info = next_box(media, "minf");
        auto data = next_box(info, "dinf");
        auto refs = next_box(data, "dref");
        if (refs.size() < 8 || !be32(refs, 4)) return false;
        const auto count = be32(refs, 4);
        refs.remove_prefix(8);
        for (uint32_t i = 0; i < count; ++i) {
            if (refs.size() < 12 || be32(refs, 0) != 12 || refs.substr(4, 4) != "url " || be32(refs, 8) != 1) return false;
            refs.remove_prefix(12);
        }
        return refs.empty() && w > 0 && h > 0;
    }
    return false;
}

enum class Container { MP4, Matroska };

// MP4 starts with a size + "ftyp" box; Matroska/WebM starts with the EBML
// header ID (0x1A45DFA3). Both are checked on the raw bytes, before demuxing.
Container detect_container(const uint8_t* bytes, size_t len) {
    if (len >= 12 && std::memcmp(bytes + 4, "ftyp", 4) == 0) return Container::MP4;
    if (len >= 4 && bytes[0] == 0x1A && bytes[1] == 0x45 && bytes[2] == 0xDF && bytes[3] == 0xA3)
        return Container::Matroska;
    fail("expected an MP4 or WebM file");
}

struct Rotation {
    int a = 1, b = 0, c = 0, d = 1;
    bool valid() const noexcept {
        return std::abs(a) + std::abs(c) == 1 && std::abs(b) + std::abs(d) == 1 && (a * d - b * c != 0);
    }
};

Rotation display_rotation(const AVStream* stream) {
    const auto* params = stream->codecpar;
    const auto* side = av_packet_side_data_get(params->coded_side_data, params->nb_coded_side_data,
                                               AV_PKT_DATA_DISPLAYMATRIX);
    if (!side || side->size < sizeof(int32_t[9])) return {};
    int32_t matrix[9];
    std::memcpy(matrix, side->data, sizeof(matrix));
    for (int i : {0, 1, 3, 4}) {
        if (matrix[i] % 65536 != 0) return {};
    }
    return {matrix[0] / 65536, matrix[1] / 65536, matrix[3] / 65536, matrix[4] / 65536};
}

std::vector<uint8_t> orient_rgb(const uint8_t* data, int stride, int src_w, int src_h, const Rotation& r,
                                int dst_w, int dst_h) {
    std::vector<uint8_t> out(static_cast<size_t>(dst_w) * dst_h * 3);
    if (r.a == 1 && r.d == 1 && src_w == dst_w && src_h == dst_h) {
        for (int y = 0; y < src_h; ++y)
            std::memcpy(out.data() + static_cast<size_t>(y) * dst_w * 3, data + static_cast<size_t>(y) * stride,
                        static_cast<size_t>(dst_w) * 3);
        return out;
    }
    const int x0 = -std::min(0, r.a * (src_w - 1)) - std::min(0, r.c * (src_h - 1));
    const int y0 = -std::min(0, r.b * (src_w - 1)) - std::min(0, r.d * (src_h - 1));
    for (int y = 0; y < src_h; ++y) {
        for (int x = 0; x < src_w; ++x) {
            const int dx = x0 + r.a * x + r.c * y;
            const int dy = y0 + r.b * x + r.d * y;
            if (dx < 0 || dx >= dst_w || dy < 0 || dy >= dst_h) continue;
            const uint8_t* src = data + static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 3;
            uint8_t* dst = out.data() + (static_cast<size_t>(dy) * dst_w + dx) * 3;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
    }
    return out;
}

struct Decoder {
    const uint8_t* bytes = nullptr;
    size_t size = 0;
    size_t offset = 0;
    int64_t packets = 0;
    int64_t pixels_left = 8LL << 30;
    int64_t max_frame_pixels = 0;
    int max_dimension = 0;
    bool exhausted = false;

    AVFormatContext* format = nullptr;
    AVIOContext* io = nullptr;
    AVCodecContext* codec = nullptr;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    uint8_t* pixels[4]{};
    int stride[4]{};
    SwsContext* scaler = nullptr;

    ~Decoder() {
        av_freep(&pixels[0]);
        sws_freeContext(scaler);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        if (io) {
            av_freep(&io->buffer);
            avio_context_free(&io);
        }
        if (format) avformat_close_input(&format);
    }

    static int read(void* opaque, uint8_t* dst, int sz) {
        auto& d = *static_cast<Decoder*>(opaque);
        const size_t count = std::min<size_t>(static_cast<size_t>(sz), d.size - d.offset);
        if (!count) return AVERROR_EOF;
        std::memcpy(dst, d.bytes + d.offset, count);
        d.offset += count;
        return static_cast<int>(count);
    }

    static int64_t seek(void* opaque, int64_t off, int whence) {
        auto& d = *static_cast<Decoder*>(opaque);
        if (whence == AVSEEK_SIZE) return static_cast<int64_t>(d.size);
        if (whence != SEEK_SET || off < 0 || static_cast<size_t>(off) > d.size) return AVERROR(EINVAL);
        d.offset = static_cast<size_t>(off);
        return off;
    }

    static int allocate_frame(AVCodecContext* ctx, AVFrame* f, int flags) {
        auto& d = *static_cast<Decoder*>(ctx->opaque);
        const int64_t px = int64_t{f->width} * f->height;
        if (++d.frames > 18000 || f->width > d.max_dimension || f->height > d.max_dimension || px <= 0 ||
            px > d.max_frame_pixels || px > d.pixels_left) {
            d.exhausted = true;
            return AVERROR(ENOMEM);
        }
        d.pixels_left -= px;
        return avcodec_default_get_buffer2(ctx, f, flags);
    }

    int64_t frames = 0;

    bool open(Container container) {
        constexpr int kBuffer = 32768;
        auto* buffer = static_cast<uint8_t*>(av_malloc(kBuffer));
        if (!buffer) return false;
        io = avio_alloc_context(buffer, kBuffer, 0, this, read, nullptr, seek);
        if (!io) {
            av_free(buffer);
            return false;
        }
        format = avformat_alloc_context();
        packet = av_packet_alloc();
        frame = av_frame_alloc();
        if (!format || !packet || !frame) return false;
        format->pb = io;
        format->io_open = [](AVFormatContext*, AVIOContext**, const char*, int, AVDictionary**) {
            return AVERROR(EACCES);
        };
        // Explicit demuxer: "mov" for MP4 (dref disabled, no external refs),
        // "matroska" for WebM. Matroska has no dref concept.
        const char* demuxer = (container == Container::Matroska) ? "matroska" : "mov";
        const auto* fmt = av_find_input_format(demuxer);
        AVDictionary* opts = nullptr;
        if (container == Container::MP4) {
            av_dict_set(&opts, "enable_drefs", "0", 0);
            av_dict_set(&opts, "use_absolute_path", "0", 0);
        }
        const bool ok = fmt && avformat_open_input(&format, nullptr, fmt, &opts) == 0 &&
                        avformat_find_stream_info(format, nullptr) >= 0;
        av_dict_free(&opts);
        return ok;
    }

    // Next decoded frame in presentation order; false on EOF/error/exhaustion.
    bool next(int stream) {
        int status;
        while ((status = avcodec_receive_frame(codec, frame)) == AVERROR(EAGAIN)) {
            do {
                av_packet_unref(packet);
                if (exhausted) return false;
                status = av_read_frame(format, packet);
                if (status >= 0 && ++packets > 18000) {
                    exhausted = true;
                    return false;
                }
            } while (status >= 0 && packet->stream_index != stream);
            if ((status < 0 && status != AVERROR_EOF) ||
                avcodec_send_packet(codec, status < 0 ? nullptr : packet) < 0) {
                return false;
            }
        }
        return !exhausted && status == 0 && !(frame->flags & AV_FRAME_FLAG_CORRUPT);
    }
};

} // namespace

bool muse_glimmer_video_available() {
    return av_find_input_format("mov") != nullptr && avcodec_find_decoder(AV_CODEC_ID_H264) != nullptr &&
           av_find_input_format("matroska") != nullptr &&
           (avcodec_find_decoder(AV_CODEC_ID_VP9) != nullptr || avcodec_find_decoder(AV_CODEC_ID_VP8) != nullptr ||
            avcodec_find_decoder(AV_CODEC_ID_AV1) != nullptr);
}

std::vector<MuseGlimmerVideoFramePair> decode_muse_glimmer_video(const uint8_t* bytes, size_t len,
                                                                 const MuseGlimmerVideoLimits& limits,
                                                                 int patch_size, int merge_size,
                                                                 int max_tokens_per_pair) {
    if (!bytes || len < 12 || len > limits.max_encoded_bytes) {
        fail("expected an MP4 or WebM file under the size limit");
    }
    const Container container = detect_container(bytes, len);
    if (!muse_glimmer_video_available()) fail("FFmpeg video decoder unavailable");

    Decoder d;
    d.bytes = bytes;
    d.size = len;
    if (!d.open(container)) fail(container == Container::Matroska ? "cannot open WebM container" : "cannot open MP4 container");
    const int index = av_find_best_stream(d.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (index < 0) fail("no video stream");
    auto* stream = d.format->streams[index];
    const auto* params = stream->codecpar;
    const int w = params->width;
    const int h = params->height;
    // H.264 in both containers; VP9/AV1 are common in MP4 too (e.g. Chrome
    // screen recordings saved as .mp4), so accept them there as well.
    const bool codec_ok = params->codec_id == AV_CODEC_ID_H264 ||
                          params->codec_id == AV_CODEC_ID_VP8 ||
                          params->codec_id == AV_CODEC_ID_VP9 ||
                          params->codec_id == AV_CODEC_ID_AV1;
    if (!codec_ok || w <= 0 || h <= 0) {
        fail(container == Container::MP4 ? "only H.264/VP8/VP9/AV1 video is supported in MP4"
                                         : "only VP8/VP9/AV1 video is supported in WebM");
    }
    const Rotation rot = display_rotation(stream);
    if (!rot.valid()) fail("unsupported display rotation");

    // Matroska reports display size in the codecpar itself; MP4 needs the tkhd
    // check (which also rejects external references).
    int disp_w = w, disp_h = h;
    if (container == Container::MP4 && !display_size(bytes, len, stream->id, disp_w, disp_h)) {
        fail("non-self-contained or malformed MP4");
    }

    // Crop only explicitly signalled borders.
    int left = 0, top = 0, clean_w = w, clean_h = h;
    if (const auto* crop = av_packet_side_data_get(params->coded_side_data, params->nb_coded_side_data,
                                                   AV_PKT_DATA_FRAME_CROPPING)) {
        if (crop->size != 16) fail("malformed frame cropping");
        auto border = [&](int off) -> int64_t {
            const auto* p = static_cast<const uint8_t*>(crop->data + off);
            return int64_t{p[0]} | (int64_t{p[1]} << 8) | (int64_t{p[2]} << 16) | (int64_t{p[3]} << 24);
        };
        if (border(0) + border(4) >= h || border(8) + border(12) >= w) fail("invalid frame cropping");
        top = int(border(0));
        left = int(border(8));
        clean_w -= left + int(border(12));
        clean_h -= top + int(border(4));
    }
    const int64_t frame_pixels = int64_t{w} * h;
    const int64_t frame_limit = std::min<int64_t>(limits.max_source_frames, (8LL << 30) / std::max<int64_t>(1, frame_pixels));
    if (frame_pixels > limits.max_source_frame_pixels || int64_t{disp_w} * disp_h > limits.max_source_frame_pixels ||
        stream->nb_frames > frame_limit) {
        fail("video exceeds source-decode limits");
    }
    int64_t frame_count = stream->nb_frames;
    const int indexed = avformat_index_get_entries_count(stream);
    if (frame_count > 0 && indexed > 0) {
        frame_count = 0;
        for (int i = 0; i < indexed; ++i) {
            const auto* entry = avformat_index_get_entry(stream, i);
            if (entry && !(entry->flags & AVINDEX_DISCARD_FRAME)) ++frame_count;
        }
    }
    // Matroska usually has no per-stream duration / nb_frames / seek index:
    // fall back to the container duration and the stream's frame rate.
    double duration = stream->duration > 0 ? stream->duration * av_q2d(stream->time_base) : 0.0;
    if (!(duration > 0.0) && d.format->duration > 0) {
        duration = d.format->duration / 1000000.0;
    }
    if (frame_count <= 0 && duration > 0.0 &&
        (stream->avg_frame_rate.num > 0 || stream->r_frame_rate.num > 0)) {
        const auto rate = stream->avg_frame_rate.num > 0 ? stream->avg_frame_rate : stream->r_frame_rate;
        // Estimate only: sampling below stops at EOF regardless.
        frame_count = std::llround(duration * av_q2d(rate));
    }
    if (frame_count <= 0) fail("empty video stream");
    if (!(duration > 0.0) || !std::isfinite(duration)) fail("invalid stream duration");

    for (unsigned i = 0; i < d.format->nb_streams; ++i) {
        if (d.format->streams[i] != stream) d.format->streams[i]->discard = AVDISCARD_ALL;
    }
    const auto* decoder = avcodec_find_decoder(params->codec_id);
    d.codec = avcodec_alloc_context3(decoder);
    if (!decoder || !d.codec || avcodec_parameters_to_context(d.codec, params) < 0) fail("cannot set up decoder");
    d.max_frame_pixels = limits.max_source_frame_pixels;
    d.max_dimension = 16384;
    d.codec->opaque = &d;
    d.codec->get_buffer2 = Decoder::allocate_frame;
    if (av_opt_set_int(d.codec, "max_pixels", limits.max_source_frame_pixels, 0) < 0 ||
        av_opt_set_int(d.codec, "threads", 1, 0) < 0 ||
        av_opt_set_int(d.codec, "err_detect", AV_EF_EXPLODE, 0) < 0 ||
        avcodec_open2(d.codec, decoder, nullptr) < 0) {
        fail("cannot open video decoder");
    }

    // Target grid: aspect-preserving Lanczos resize, capped like the image path.
    // smart_resize caps ph*pw (patches); merged tokens are ph*pw / merge^2, so
    // scale the per-pair token cap up by merge^2 to land on max_tokens_per_pair.
    const int factor = patch_size * merge_size;
    const int max_patches = std::max(1, max_tokens_per_pair) * merge_size * merge_size;
    const auto [target_h, target_w] =
        muse_vision::smart_resize(disp_h, disp_w, factor, max_patches);
    const int grid_h = target_h / patch_size;
    const int grid_w = target_w / patch_size;
    const int num_tokens = (grid_h / merge_size) * (grid_w / merge_size);

    // Cap samples by the total soft-token budget (each pair costs num_tokens);
    // longer clips get fewer pairs rather than failing.
    const int budget_samples = std::max(2, static_cast<int>(limits.max_video_tokens / std::max(1, num_tokens)) * 2);
    const int samples = std::max(2, std::min({600, static_cast<int>(frame_count), static_cast<int>(duration * 2),
                                              budget_samples}));
    auto sample_index = [&](int n) -> int64_t { return int64_t{n} * (frame_count - 1) / (samples - 1); };
    auto grab = [&](bool take, std::vector<uint8_t>& out_rgb) -> bool {
        if (!d.next(index) || d.frame->width != w || d.frame->height != h) return false;
        if (!take) return true;
        d.scaler = sws_getCachedContext(d.scaler, w, h, static_cast<AVPixelFormat>(d.frame->format), w, h,
                                        AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!d.pixels[0] && av_image_alloc(d.pixels, d.stride, w, h, AV_PIX_FMT_RGB24, 16) < 0) return false;
        if (!d.scaler ||
            sws_scale(d.scaler, d.frame->data, d.frame->linesize, 0, h, d.pixels, d.stride) != h) {
            return false;
        }
        const int dw = rot.a ? clean_w : clean_h;
        const int dh = rot.d ? clean_h : clean_w;
        std::vector<uint8_t> oriented =
            orient_rgb(d.pixels[0] + static_cast<size_t>(top) * d.stride[0] + 3 * left, d.stride[0], clean_w,
                       clean_h, rot, dw, dh);
        std::vector<float> rgb_01;
        muse_vision::resize_rgb_lanczos3(oriented.data(), dw, dh, target_w, target_h, rgb_01);
        out_rgb.resize(static_cast<size_t>(target_h) * target_w * 3);
        for (size_t i = 0; i < rgb_01.size(); ++i)
            out_rgb[i] = static_cast<uint8_t>(std::lround(std::clamp(rgb_01[i], 0.0f, 1.0f) * 255.0f));
        return true;
    };

    std::vector<MuseGlimmerVideoFramePair> pairs;
    pairs.reserve(static_cast<size_t>(samples / 2) + 1);
    int selected = 0;
    int64_t index_i = 0;
    for (; selected < samples; ++index_i) {
        const bool take = index_i == sample_index(selected);
        std::vector<uint8_t> frame_rgb;
        if (!grab(take, frame_rgb)) {
            if (d.exhausted) fail("video exceeds source-decode limits");
            // EOF before the estimated frame count (Matroska without an index):
            // keep the pairs sampled so far instead of failing the request.
            break;
        }
        if (!take) continue;
        const double ts = index_i * duration / frame_count;
        if (selected % 2 == 0) {
            MuseGlimmerVideoFramePair pair;
            pair.rgb_first = std::move(frame_rgb);
            pair.target_h = target_h;
            pair.target_w = target_w;
            pair.grid_h = grid_h;
            pair.grid_w = grid_w;
            pair.num_tokens = num_tokens;
            pair.timestamp = ts;
            pairs.push_back(std::move(pair));
            ++selected;
            if (selected < samples && index_i + 1 == sample_index(selected)) {
                std::vector<uint8_t> second;
                ++index_i;
                if (!grab(true, second)) {
                    if (d.exhausted) fail("video exceeds source-decode limits");
                    // EOF on the second frame: duplicate the first (handled below).
                    break;
                }
                pairs.back().rgb_second = std::move(second);
                ++selected;
                    }
        } else {
            pairs.back().rgb_second = std::move(frame_rgb);
            ++selected;
        }
    }
    if (pairs.empty()) fail("no frames decoded");
    // A trailing odd frame duplicates its first half (temporal_patch == 2 needs two frames).
    for (auto& pair : pairs) {
        if (pair.rgb_second.empty()) pair.rgb_second = pair.rgb_first;
    }
    return pairs;
}

} // namespace xe2
