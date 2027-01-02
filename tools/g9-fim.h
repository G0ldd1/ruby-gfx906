#pragma once

#include "g9-api.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace g9fim {

using g9api::json;

struct Unsupported : std::invalid_argument {
    Unsupported() : std::invalid_argument("this model has no autocomplete (fill-in-the-middle): load one that has it, such as Qwen3.8 or Qwen4, or leave out the suffix") {}
};

struct Controls {
    int32_t prefix = -1, suffix = -1, middle = -1, pad = -1;

    bool stops(int32_t id) const {
        return id >= 0 && (id == prefix || id == suffix || id == middle || id == pad);
    }
};

// The marker spellings select a known prefix-suffix-middle format. FIM IDs
// alone do not describe a model's expected ordering.
inline bool known_psm(const std::array<std::string_view, 3> & markers) {
    constexpr std::array<std::string_view, 3> formats[] = {
        {"<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"},
        {"<fim_prefix>", "<fim_suffix>", "<fim_middle>"},
        {"<fim-prefix>", "<fim-suffix>", "<fim-middle>"},
        {"<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"},
    };
    return std::any_of(std::begin(formats), std::end(formats), [&](const auto & format) { return markers == format; });
}

template<class IsMarker, class Spelling>
bool supported(const Controls & c, int n_vocab, IsMarker is_marker, Spelling spelling) {
    for (int32_t id : {c.prefix, c.suffix, c.middle})
        if (id < 0 || id >= n_vocab || !is_marker(id)) return false;
    return c.prefix != c.suffix && c.prefix != c.middle && c.suffix != c.middle &&
           known_psm({spelling(c.prefix), spelling(c.suffix), spelling(c.middle)});
}

template<class Tokenize>
std::vector<int32_t> prompt_tokens(const Controls & c, int32_t bos, const std::string & prefix,
                                   const std::string & suffix, Tokenize tokenize) {
    std::vector<int32_t> out;
    if (bos >= 0) out.push_back(bos);
    auto append = [&](int32_t marker, const std::string & text) {
        out.push_back(marker);
        if (text.empty()) return;
        const auto tokens = tokenize(text, false, false);
        if (std::any_of(tokens.begin(), tokens.end(), [&](int32_t id) { return c.stops(id); }))
            throw std::invalid_argument("prompt or suffix contains a reserved FIM token");
        out.insert(out.end(), tokens.begin(), tokens.end());
    };
    append(c.prefix, prefix);
    append(c.suffix, suffix);
    out.push_back(c.middle);
    return out;
}

inline std::optional<std::string> suffix_from(const json & body) {
    if (!body.contains("suffix") || body.at("suffix").is_null()) return std::nullopt;
    return g9api::str_of(body.at("suffix"), "suffix");
}

// Ollama: "" is no suffix. Its Go client sends one with every /api/generate, and Ollama itself reads it so.
inline std::optional<std::string> ollama_suffix(const json & body) {
    auto s = suffix_from(body);
    if (s && s->empty()) s.reset();
    return s;
}

inline json ollama_options(const json & body) {
    // Null top-level values have already been removed by /api/generate.
    for (const char * k : {"images", "context"})
        if (body.contains(k) && !(body.at(k).is_array() && body.at(k).empty()))
            throw std::invalid_argument(std::string(k) + " is not supported with suffix");
    for (const char * k : {"system", "template", "format"})
        if (body.contains(k) && !(body.at(k).is_string() && body.at(k).get_ref<const std::string &>().empty()))
            throw std::invalid_argument(std::string(k) + " is not supported with suffix");
    if (body.contains("think") && body.at("think") != json(false))
        throw std::invalid_argument("think is not supported with suffix");
    if (body.contains("raw") && !body.at("raw").is_boolean())
        throw std::invalid_argument("raw must be a boolean");
    json options = json::object();
    g9api::ollama_common(body, options);
    return options;
}

inline bool openai_options(json & body) {
    if (!body.is_object()) throw std::invalid_argument("the request body must be a JSON object");
    g9api::drop_nulls(body);
    if (body.contains("model") && g9api::str_of(body.at("model"), "model").empty())
        throw std::invalid_argument("model must not be empty");
    for (const char * k : {"n", "best_of"})
        if (body.contains(k) && !(body.at(k).is_number_integer() && body.at(k) == 1))
            throw std::invalid_argument(std::string(k) + " must be 1");
    for (const char * k : {"max_tokens", "max_completion_tokens"}) {
        if (!body.contains(k)) continue;
        const auto & value = body.at(k);
        if (!value.is_number_integer() || value.get<uint64_t>() < 1 || value.get<uint64_t>() > std::numeric_limits<int>::max())
            throw std::invalid_argument(std::string(k) + " must be a positive integer");
    }
    for (const char * k : {"logprobs", "logit_bias", "messages", "system", "template", "tools", "response_format"})
        if (body.contains(k)) throw std::invalid_argument(std::string(k) + " is not supported by /v1/completions");
    if (body.value("echo", false)) throw std::invalid_argument("echo is not supported by /v1/completions");
    if (!body.contains("stream_options")) return false;
    const auto & opts = body.at("stream_options");
    if (!opts.is_object() || !body.value("stream", false))
        throw std::invalid_argument("stream_options requires stream: true");
    return opts.value("include_usage", false);
}

} // namespace g9fim
