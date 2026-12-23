// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"
#include "sampling_params.hpp"

#include <algorithm>
#include <charconv>
#include <string>

namespace xe2 {

inline bool parse_logit_bias(const JsonVal& body, SamplingParams& params, std::string& error, size_t vocab_size) {
    if (!body.has("logit_bias")) return true;
    const auto& bias = body.at("logit_bias");
    if (bias.type == JsonVal::Null) { params.logit_bias.clear(); return true; }
    if (bias.type != JsonVal::Object || bias.obj.size() > SamplingParams::kMaxLogitBias) {
        error = "logit_bias must be an object with at most 1024 entries";
        return false;
    }
    decltype(params.logit_bias) parsed;
    parsed.reserve(bias.obj.size());
    for (const auto& [key, value] : bias.obj) {
        uint32_t id = 0;
        const char* end = key.data() + key.size();
        const auto [ptr, ec] = std::from_chars(key.data(), end, id, 10);
        if (ec != std::errc{} || ptr != end || (key.size() > 1 && key.front() == '0') ||
            id > INT32_MAX || id >= vocab_size) {
            error = "logit_bias keys must be decimal token IDs in the vocabulary";
            return false;
        }
        if (value.type != JsonVal::Number || !std::isfinite(value.num) || value.num < -100.0 || value.num > 100.0) {
            error = "logit_bias values must be finite numbers in [-100, 100]";
            return false;
        }
        parsed.emplace_back(static_cast<int32_t>(id), static_cast<float>(value.num));
    }
    std::sort(parsed.begin(), parsed.end());
    params.logit_bias = std::move(parsed);
    return true;
}

inline bool parse_sampling_filters(const JsonVal& body, SamplingParams& params, std::string& error,
                                   size_t vocab_size = 0) {
    for (const auto& option : sampling_filter_options) {
        if (!body.has(option.json_name)) continue;
        const auto& value = body.at(option.json_name);
        if (value.type == JsonVal::Null) continue;
        if (value.type != JsonVal::Number || !option.accepts(value.as_double())) {
            error = std::string(option.json_name) + " must be a finite number in " + option.interval;
            return false;
        }
        params.*option.field = static_cast<float>(value.as_double());
    }
    if (body.has("penalty_last_n") && body.at("penalty_last_n").type != JsonVal::Null) {
        const auto& value = body.at("penalty_last_n");
        if (value.type != JsonVal::Number || !value.is_int || value.i64 < 0 ||
            value.i64 > std::numeric_limits<int>::max()) {
            error = "penalty_last_n must be a nonnegative integer";
            return false;
        }
        params.penalty_last_n = static_cast<int>(value.i64);
    }
    if (body.has("repetition_guard")) {
        const auto& value = body.at("repetition_guard");
        if (value.type != JsonVal::Null) {
            if (value.type != JsonVal::Bool) {
                error = "repetition_guard must be a boolean";
                return false;
            }
            params.repetition_guard = value.as_bool();
        }
    }
    if (body.has("repetition_guard_window")) {
        const auto& value = body.at("repetition_guard_window");
        if (value.type != JsonVal::Null) {
            if (value.type != JsonVal::Number || !value.is_int || value.i64 < 16 ||
                value.i64 > std::numeric_limits<int>::max()) {
                error = "repetition_guard_window must be an integer >= 16";
                return false;
            }
            params.repetition_guard_window = static_cast<int>(value.i64);
        }
    }
    if (body.has("max_generation_seconds")) {
        const auto& value = body.at("max_generation_seconds");
        if (value.type != JsonVal::Null) {
            if (value.type != JsonVal::Number || !std::isfinite(value.as_double(1.0)) ||
                value.as_double(-1.0) < 0.0 || value.as_double() > std::numeric_limits<float>::max()) {
                error = "max_generation_seconds must be a nonnegative finite number";
                return false;
            }
            params.max_generation_seconds = static_cast<float>(value.as_double(0.0));
        }
    }
    return parse_logit_bias(body, params, error, vocab_size);
}

} // namespace xe2
