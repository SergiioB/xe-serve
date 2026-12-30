// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// A named tool whose only argument is one required string enum: name, key and opening quote of the call follow from the
// schema, so the prompt can end inside that string and the model generates nothing but the value.

#include "json_mini.hpp"

#include <algorithm>
#include <string>

namespace xe2 {

// The key of that argument, or "" when tool_choice names no tool or its schema leaves the model any other choice.
template <class Options>
std::string forced_enum_key(const Options& opt) {
    if (opt.tool_choice_mode != "function") return {};
    const auto is = [](const JsonVal& v, const char* key, JsonVal::Type type) { return v.has(key) && v.at(key).type == type; };
    for (const std::string& text : opt.tools_json) {
        JsonVal tool;
        if (!JsonParser::try_parse_strict(text, tool) || !is(tool, "function", JsonVal::Object)) continue;
        const JsonVal& fn = tool.at("function");
        if (!is(fn, "name", JsonVal::String) || fn.at("name").str != opt.tool_choice_name) continue;
        if (!is(fn, "parameters", JsonVal::Object)) return {};
        const JsonVal& p = fn.at("parameters");
        if (!is(p, "type", JsonVal::String) || p.at("type").str != "object" || !is(p, "additionalProperties", JsonVal::Bool) ||
            p.at("additionalProperties").as_bool() || !is(p, "properties", JsonVal::Object) || p.at("properties").obj.size() != 1 ||
            !is(p, "required", JsonVal::Array) || p.at("required").arr.size() != 1) {
            return {};
        }
        const std::string& key = p.at("required").arr.front().str;
        if (key.empty() || !is(p.at("properties"), key.c_str(), JsonVal::Object)) return {};
        const JsonVal& arg = p.at("properties").at(key);
        if (!is(arg, "type", JsonVal::String) || arg.at("type").str != "string" || !is(arg, "enum", JsonVal::Array)) return {};
        const auto& values = arg.at("enum").arr;
        const bool strings = std::all_of(values.begin(), values.end(), [](const JsonVal& v) { return v.type == JsonVal::String; });
        return strings && !values.empty() ? key : std::string();
    }
    return {};
}

} // namespace xe2
