// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace xe2::m5 {

// ============================================================================
// RFC 3629 UTF-8 & RFC 8259 JSON String Helpers
// ============================================================================

inline int hex_digit_val(uint8_t c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline int single_escape_index(uint8_t c) noexcept {
    switch (c) {
        case '"':  return 0;
        case '\\': return 1;
        case '/':  return 2;
        case 'b':  return 3;
        case 'f':  return 4;
        case 'n':  return 5;
        case 'r':  return 6;
        case 't':  return 7;
        default:   return -1;
    }
}

inline constexpr std::array<uint8_t, 8> kSingleEscapeChar = {'"', '\\', '/', 'b', 'f', 'n', 'r', 't'};
inline constexpr std::array<uint8_t, 8> kSingleEscapeByte = {'"', '\\', '/', 0x08, 0x0C, 0x0A, 0x0D, 0x09};

inline bool is_single_escapable_raw(uint8_t b) noexcept {
    return b == '"' || b == '\\' || b == '/' || b == 0x08 || b == 0x0C || b == 0x0A || b == 0x0D || b == 0x09;
}

inline bool is_utf8_cont(uint8_t b) noexcept { return (b & 0xC0u) == 0x80u; }

// Advances incremental RFC 3629 UTF-8 state by one raw byte.
// Returns false on invalid UTF-8 byte sequence.
inline bool utf8_step(uint8_t b, uint8_t& rem, uint8_t& lead_hi) noexcept {
    if (rem == 0) {
        if (b < 0x80u) {
            lead_hi = 0;
            return true;
        }
        if (b >= 0xC2u && b <= 0xDFu) {
            rem = 1;
            lead_hi = b;
            return true;
        }
        if (b >= 0xE0u && b <= 0xEFu) {
            rem = 2;
            lead_hi = b;
            return true;
        }
        if (b >= 0xF0u && b <= 0xF4u) {
            rem = 3;
            lead_hi = b;
            return true;
        }
        return false;
    }
    uint8_t lo = 0x80u, hi = 0xBFu;
    if (lead_hi != 0) {
        if (lead_hi == 0xE0u) lo = 0xA0u;
        else if (lead_hi == 0xEDu) hi = 0x9Fu;
        else if (lead_hi == 0xF0u) lo = 0x90u;
        else if (lead_hi == 0xF4u) hi = 0x8Fu;
        lead_hi = 0;
    }
    if (b < lo || b > hi) return false;
    --rem;
    return true;
}

inline int encode_utf8_cp(uint32_t cp, uint8_t out[4]) noexcept {
    if (cp < 0x80u) {
        out[0] = static_cast<uint8_t>(cp);
        return 1;
    }
    if (cp < 0x800u) {
        out[0] = static_cast<uint8_t>(0xC0u | (cp >> 6));
        out[1] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u) {
        if (cp >= 0xD800u && cp <= 0xDFFFu) return 0;
        out[0] = static_cast<uint8_t>(0xE0u | (cp >> 12));
        out[1] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (cp <= 0x10FFFFu) {
        out[0] = static_cast<uint8_t>(0xF0u | (cp >> 18));
        out[1] = static_cast<uint8_t>(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 4;
    }
    return 0;
}

// Decodes one complete UTF-8 codepoint starting at data[pos]. Returns 0 if invalid/truncated.
inline int decode_utf8_cp_at(std::string_view data, size_t pos, uint32_t& cp_out) noexcept {
    if (pos >= data.size()) return 0;
    const uint8_t b0 = static_cast<uint8_t>(data[pos]);
    if (b0 < 0x80u) { cp_out = b0; return 1; }
    uint8_t rem = 0, lead = 0;
    if (!utf8_step(b0, rem, lead)) return 0;
    if (pos + rem >= data.size()) return 0;
    uint32_t cp = (rem == 1) ? (b0 & 0x1Fu) : (rem == 2) ? (b0 & 0x0Fu) : (b0 & 0x07u);
    const int total = 1 + rem;
    for (int k = 1; k < total; ++k) {
        const uint8_t bk = static_cast<uint8_t>(data[pos + k]);
        if (!utf8_step(bk, rem, lead)) return 0;
        cp = (cp << 6) | (bk & 0x3Fu);
    }
    cp_out = cp;
    return total;
}

// ============================================================================
// JSON String Escape Transducer State (16-byte Checkpointable Cursor)
// ============================================================================

enum class EscapePhase : uint8_t {
    Normal = 0,
    AfterBackslash,
    UHex0,
    UHex1,
    UHex2,
    UHex3,
    SurrNeedBs,
    SurrNeedU,
    SurrU0,
    SurrU1,
    SurrU2,
    SurrU3,
};

struct TargetCursor {
    int32_t sam_state = 0;       // Active SAM state when !linear_mode
    uint32_t file_pos = 0;       // Exact next raw byte offset in file when linear_mode == true
    uint32_t matched_bytes = 0;  // Raw file bytes matched so far
    uint16_t u_accum = 0;        // Accumulated \uXXXX hex value
    uint16_t high_surr = 0;      // Pending UTF-16 high surrogate (0xD800..0xDBFF)
    uint8_t utf8_rem = 0;        // Remaining UTF-8 continuation bytes (0..3)
    uint8_t utf8_lead_hi = 0;    // First byte of active UTF-8 sequence (0 once 1st cont consumed)
    EscapePhase esc = EscapePhase::Normal;
    uint8_t flags = 0;           // bit 0: linear_mode, bit 1: closed

    bool linear_mode() const noexcept { return (flags & 1u) != 0; }
    bool closed() const noexcept { return (flags & 2u) != 0; }
    void set_linear(bool v) noexcept { if (v) flags |= 1u; else flags &= ~1u; }
    void set_closed(bool v) noexcept { if (v) flags |= 2u; else flags &= ~2u; }
};
static_assert(sizeof(TargetCursor) <= 24, "TargetCursor must remain tiny for O(1) speculative rollback");

// ============================================================================
// Token Pre-Classification (Computed Once at Model Load)
// ============================================================================

struct ParsedJsonToken {
    enum class Kind : uint8_t {
        Invalid = 0,
        PureBody,       // Clean JSON string fragment, ends in EscapePhase::Normal (may start/end mid-UTF-8)
        Closing,        // raw_bytes + '"' + outer_suffix (must have utf8_rem == 0 at '"')
        DanglingBs,     // raw_bytes + '\' (must have utf8_rem == 0 at '\')
        DanglingU,      // raw_bytes + "\u" + 0..3 hex digits
        DanglingSurr,   // raw_bytes + high surrogate + optional partial low surrogate
    };
    Kind kind = Kind::Invalid;
    std::string raw_bytes;
    std::string outer_suffix;
    uint8_t lead_cont_bytes = 0;  // 0..3 leading UTF-8 continuation bytes
    bool all_cont_bytes = false;  // Entire raw_bytes consists only of continuation bytes
    bool ends_mid_utf8 = false;   // Ends with incomplete UTF-8 sequence
    uint8_t u_hex_count = 0;      // 0..3 hex digits already read in DanglingU / DanglingSurr
    uint16_t u_accum = 0;
    uint16_t high_surr = 0;
    EscapePhase end_phase = EscapePhase::Normal;
};

// Parses a JSON string fragment starting from EscapePhase::Normal.
// Handles leading UTF-8 continuation bytes (BPE-split multi-byte characters),
// trailing incomplete UTF-8, single-char escapes, \uXXXX, surrogate pairs, and closing '"'.
inline ParsedJsonToken classify_json_fragment(std::string_view bytes) {
    ParsedJsonToken out;
    if (bytes.empty()) return out;

    size_t i = 0;
    // Allow 0..3 leading UTF-8 continuation bytes (valid only when cursor.utf8_rem > 0).
    while (i < bytes.size() && is_utf8_cont(static_cast<uint8_t>(bytes[i]))) {
        out.raw_bytes.push_back(bytes[i]);
        ++i;
        if (i > 3) return {}; // >3 consecutive continuation bytes is never valid UTF-8
    }
    out.lead_cont_bytes = static_cast<uint8_t>(i);
    if (i == bytes.size()) {
        out.kind = ParsedJsonToken::Kind::PureBody;
        out.all_cont_bytes = true;
        return out;
    }

    uint8_t rem = 0, lead = 0;
    EscapePhase phase = EscapePhase::Normal;
    uint16_t u_acc = 0, hi_surr = 0;
    uint8_t u_cnt = 0;

    while (i < bytes.size()) {
        const uint8_t c = static_cast<uint8_t>(bytes[i]);
        if (phase == EscapePhase::Normal) {
            if (c < 0x20u) return {};
            if (c == '"') {
                if (rem != 0) return {}; // cannot close '"' mid-UTF-8
                out.kind = ParsedJsonToken::Kind::Closing;
                out.outer_suffix.assign(bytes.substr(i + 1));
                out.end_phase = EscapePhase::Normal;
                return out;
            }
            if (c == '\\') {
                if (rem != 0) return {}; // cannot start escape mid-UTF-8
                phase = EscapePhase::AfterBackslash;
                ++i;
                continue;
            }
            if (!utf8_step(c, rem, lead)) return {};
            out.raw_bytes.push_back(static_cast<char>(c));
            ++i;
        } else if (phase == EscapePhase::AfterBackslash) {
            const int idx = single_escape_index(c);
            if (idx >= 0) {
                out.raw_bytes.push_back(static_cast<char>(kSingleEscapeByte[idx]));
                phase = EscapePhase::Normal;
                ++i;
            } else if (c == 'u') {
                phase = EscapePhase::UHex0;
                u_acc = 0;
                u_cnt = 0;
                ++i;
            } else {
                return {};
            }
        } else if (phase >= EscapePhase::UHex0 && phase <= EscapePhase::UHex3) {
            const int hv = hex_digit_val(c);
            if (hv < 0) return {};
            u_acc = static_cast<uint16_t>((u_acc << 4) | hv);
            ++u_cnt;
            ++i;
            if (u_cnt == 4) {
                if (u_acc >= 0xD800u && u_acc <= 0xDBFFu) {
                    hi_surr = u_acc;
                    phase = EscapePhase::SurrNeedBs;
                    u_acc = 0;
                    u_cnt = 0;
                } else if (u_acc >= 0xDC00u && u_acc <= 0xDFFFu) {
                    return {}; // lone low surrogate
                } else {
                    uint8_t enc[4];
                    const int n = encode_utf8_cp(u_acc, enc);
                    if (n <= 0) return {};
                    out.raw_bytes.append(reinterpret_cast<const char*>(enc), static_cast<size_t>(n));
                    phase = EscapePhase::Normal;
                }
            } else {
                phase = static_cast<EscapePhase>(static_cast<uint8_t>(EscapePhase::UHex0) + u_cnt);
            }
        } else if (phase == EscapePhase::SurrNeedBs) {
            if (c != '\\') return {};
            phase = EscapePhase::SurrNeedU;
            ++i;
        } else if (phase == EscapePhase::SurrNeedU) {
            if (c != 'u') return {};
            phase = EscapePhase::SurrU0;
            u_acc = 0;
            u_cnt = 0;
            ++i;
        } else { // SurrU0..SurrU3
            const int hv = hex_digit_val(c);
            if (hv < 0) return {};
            u_acc = static_cast<uint16_t>((u_acc << 4) | hv);
            ++u_cnt;
            ++i;
            if (u_cnt == 4) {
                if (u_acc < 0xDC00u || u_acc > 0xDFFFu) return {};
                const uint32_t cp = 0x10000u + ((static_cast<uint32_t>(hi_surr - 0xD800u) << 10) |
                                                static_cast<uint32_t>(u_acc - 0xDC00u));
                uint8_t enc[4];
                const int n = encode_utf8_cp(cp, enc);
                if (n <= 0) return {};
                out.raw_bytes.append(reinterpret_cast<const char*>(enc), static_cast<size_t>(n));
                hi_surr = 0;
                phase = EscapePhase::Normal;
            } else {
                phase = static_cast<EscapePhase>(static_cast<uint8_t>(EscapePhase::SurrU0) + u_cnt);
            }
        }
    }

    if (phase == EscapePhase::Normal) {
        out.kind = ParsedJsonToken::Kind::PureBody;
        out.ends_mid_utf8 = (rem != 0);
        out.end_phase = EscapePhase::Normal;
    } else if (phase == EscapePhase::AfterBackslash) {
        out.kind = ParsedJsonToken::Kind::DanglingBs;
        out.end_phase = EscapePhase::AfterBackslash;
    } else if (phase >= EscapePhase::UHex0 && phase <= EscapePhase::UHex3) {
        out.kind = ParsedJsonToken::Kind::DanglingU;
        out.u_hex_count = u_cnt;
        out.u_accum = u_acc;
        out.end_phase = phase;
    } else {
        out.kind = ParsedJsonToken::Kind::DanglingSurr;
        out.high_surr = hi_surr;
        out.u_hex_count = u_cnt;
        out.u_accum = u_acc;
        out.end_phase = phase;
    }
    return out;
}



} // namespace xe2::m5
