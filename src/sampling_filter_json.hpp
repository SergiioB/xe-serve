// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"
#include "sampling_params.hpp"

namespace xe2 {

inline bool parse_sampling_filters(const JsonVal& body, SamplingParams& params, std::string& error) {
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
    if (body.has("penalty_last_n")) {
        const auto& value = body.at("penalty_last_n");
        if (value.type == JsonVal::Null) return true;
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
                value.as_double(-1.0) < 0.0) {
                error = "max_generation_seconds must be a nonnegative finite number";
                return false;
            }
            params.max_generation_seconds = static_cast<float>(value.as_double(0.0));
        }
    }
    return true;
}

} // namespace xe2
