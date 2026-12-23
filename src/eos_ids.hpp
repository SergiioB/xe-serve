// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// End-of-sequence token ids for a checkpoint directory (header-only, no Level Zero, CPU-testable:
// tests/test_eos_ids_cpu.cpp).
//
// Order of sources:
//   1. generation_config.json "eos_token_id" (number or array). Used as is when present.
//   2. Otherwise the union of
//        - config.json "eos_token_id", or "text_config"."eos_token_id" for multimodal wrappers, and
//        - tokenizer_config.json "eos_token" (string or {"content": ...}) resolved through the tokenizer.
//      Checkpoints such as Qwen3.5-0.8B/2B/4B/9B ship no generation_config.json; their config.json only
//      names <|endoftext|> under text_config, while chat turns end with the tokenizer's <|im_end|>.
//   3. Otherwise the built-in defaults of the two families that have them (Gemma-4, Inkling-2).
//   4. Otherwise an empty set: the caller must refuse to generate until EOS instead of running with
//      another family's ids.
#include "json_mini.hpp"

#include <fstream>
#include <functional>
#include <iterator>
#include <set>
#include <string>

namespace xe2 {

struct EosIds {
    std::set<int> ids;
    std::string source; // "generation_config.json", "config.json + tokenizer_config.json", "built-in ...", or ""
};

// token_to_id returns a negative value for an unknown token or when no tokenizer is loaded.
inline EosIds load_eos_ids(const std::string& model_dir, const std::string& model_type,
                           const std::function<int(const std::string&)>& token_to_id) {
    auto read_json = [](const std::string& path, JsonVal& out) -> bool {
        std::ifstream ifs(path);
        if (!ifs) return false;
        try {
            std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            out = JsonParser::parse(txt);
            return out.type == JsonVal::Object;
        } catch (...) {
            return false;
        }
    };
    auto add_ids = [](const JsonVal& obj, std::set<int>& into) -> bool {
        if (!obj.has("eos_token_id")) return false;
        const JsonVal& v = obj.at("eos_token_id");
        const size_t before = into.size();
        if (v.type == JsonVal::Array) {
            for (const auto& e : v.arr) {
                if (e.type == JsonVal::Number) into.insert((int)e.as_int());
            }
        } else if (v.type == JsonVal::Number) {
            into.insert((int)v.as_int());
        }
        return into.size() > before;
    };

    EosIds r;
    JsonVal j;
    auto filter_muse_eom = [&](std::set<int>& ids) {
        if (model_type != "muse_glimmer" && model_type != "muse_glimmer_text") return;
        // Muse Glimmer's generation_config.json lists both <|eot|> (200001) and <|eom|> (200008).
        // <|eom|> separates sub-messages within an assistant turn (e.g. to=self -> to=user or parallel
        // to=commentary tool calls); only <|eot|> ends the assistant turn.
        const int eom_id = (token_to_id && token_to_id("<|eom|>") >= 0) ? token_to_id("<|eom|>") : 200008;
        if (ids.size() > 1 && ids.count(eom_id)) ids.erase(eom_id);
    };
    if (read_json(model_dir + "/generation_config.json", j) && add_ids(j, r.ids)) {
        filter_muse_eom(r.ids);
        r.source = "generation_config.json";
        return r;
    }

    bool from_config = false;
    if (read_json(model_dir + "/config.json", j)) {
        from_config = add_ids(j, r.ids);
        if (!from_config && j.has("text_config") && j.at("text_config").type == JsonVal::Object) {
            from_config = add_ids(j.at("text_config"), r.ids);
        }
    }
    bool from_tokenizer = false;
    if (token_to_id && read_json(model_dir + "/tokenizer_config.json", j) && j.has("eos_token")) {
        const JsonVal& e = j.at("eos_token");
        std::string name;
        if (e.type == JsonVal::String) name = e.str;
        else if (e.type == JsonVal::Object && e.has("content") && e.at("content").type == JsonVal::String) name = e.at("content").str;
        if (!name.empty()) {
            const int id = token_to_id(name);
            if (id >= 0) {
                r.ids.insert(id);
                from_tokenizer = true;
            }
        }
    }
    if (!r.ids.empty()) {
        r.source = from_config && from_tokenizer ? "config.json + tokenizer_config.json"
                 : from_config ? "config.json" : "tokenizer_config.json";
        return r;
    }

    if (model_type == "gemma4" || model_type == "gemma4_text") {
        r.ids = {1, 106, 50};
        r.source = "built-in Gemma-4 defaults";
    } else if (model_type == "inkling2_loop") {
        r.ids = {200006};
        r.source = "built-in Inkling-2 default";
    } else if (model_type == "muse_glimmer" || model_type == "muse_glimmer_text") {
        const int eot = token_to_id ? token_to_id("<|eot|>") : -1;
        r.ids = {eot >= 0 ? eot : 200001};
        r.source = eot >= 0 ? "tokenizer" : "built-in Muse Glimmer default";
    } else if (model_type == "nemochonk" || model_type == "nemochonk_text" ||
               model_type == "mistral5" || model_type == "mistral_large5") {
        int eos = token_to_id ? token_to_id("</s>") : -1;
        if (eos >= 0) {
            r.ids = {eos};
            r.source = "tekken.json";
        } else {
            r.ids = {2};
            r.source = "built-in NemoChonk default";
        }
    }
    return r;
}

} // namespace xe2
