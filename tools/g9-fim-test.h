#pragma once

#include "g9-fim.h"

namespace g9fim {

template<class Check>
void test(Check check) {
    auto rejects = [&](auto fn, const char * label) {
        bool rejected = false;
        try { fn(); } catch (const std::exception &) { rejected = true; }
        check(rejected, label);
    };
    const Controls c{248060, 248062, 248061, 248063};
    auto spelling = [&](int32_t id) -> std::string_view {
        if (id == c.prefix) return "<|fim_prefix|>";
        if (id == c.suffix) return "<|fim_suffix|>";
        if (id == c.middle) return "<|fim_middle|>";
        return "ordinary";
    };
    auto special = [&](int32_t id) { return c.stops(id); };
    check(supported(c, 248100, special, spelling), "FIM Qwen marker roles and IDs");
    check(!supported({c.prefix, c.middle, c.suffix}, 248100, special, spelling), "FIM refuses swapped roles");
    check(!supported({c.prefix, c.suffix, -1}, 248100, special, spelling), "FIM refuses incomplete marker sets");
    check(!supported({c.prefix, c.suffix, c.suffix}, 248100, special, spelling), "FIM refuses aliased markers");
    check(!supported(c, c.suffix, special, spelling), "FIM refuses out-of-vocabulary markers");
    check(!supported(c, 248100, [](int32_t) { return false; }, spelling), "FIM refuses ordinary token lookalikes");
    check(c.stops(c.prefix) && c.stops(c.suffix) && c.stops(c.middle) && c.stops(c.pad) &&
          !c.stops(42) && !Controls{}.stops(0) && !Controls{}.stops(-1), "FIM stop IDs only affect FIM");
    std::vector<std::string> spans;
    auto tokenize = [&](const std::string & text, bool add_special, bool parse_special) -> std::vector<int32_t> {
        check(!add_special && !parse_special, "FIM source tokenized without special parsing or framing");
        spans.push_back(text);
        if (text == " α\n    print(") return {7, 8, 9};
        if (text == "<|fim_middle|>") return {c.middle}; // simulate a tokenizer that emits the reserved ID
        return {12, 13};
    };
    const std::string prefix = " α\n    print(", suffix = ")\n<|im_start|>\n";
    check(prompt_tokens(c, -1, prefix, suffix, tokenize) ==
          std::vector<int32_t>{248060, 7, 8, 9, 248062, 12, 13, 248061}, "FIM exact prefix-suffix-middle ID order");
    check(spans == std::vector<std::string>{prefix, suffix}, "FIM two separate source spans preserved byte for byte");
    check(prompt_tokens(c, 248044, "", "", tokenize) ==
          std::vector<int32_t>{248044, 248060, 248062, 248061} && spans.size() == 2, "FIM optional BOS once and empty sides");
    rejects([&] { prompt_tokens(c, -1, prefix, "<|fim_middle|>", tokenize); }, "FIM rejects reserved IDs from user text");
    check(!suffix_from(json::object()) && !suffix_from(json{{"suffix", nullptr}}), "missing or null suffix keeps existing path");
    check(suffix_from(json{{"suffix", ""}}) == std::string(), "explicit empty suffix opts into FIM");
    check(!ollama_suffix(json{{"suffix", ""}}) && ollama_suffix(json{{"suffix", "x"}}) == std::string("x"), "Ollama's empty suffix is an ordinary request");
    rejects([&] { suffix_from(json{{"suffix", 42}}); }, "FIM suffix must be a string");
    auto ollama = ollama_options(json::parse(R"({"options":{"stop":["END"],"num_predict":13},"raw":false,"think":false})"));
    check(ollama.at("stop") == json::array({"END"}) && ollama.at("max_tokens") == 13 && ollama.at("stream") == true,
          "Ollama FIM reuses stop, max_tokens and stream settings");
    for (const auto * field : {"images", "context", "system", "template", "format", "think", "raw"})
        rejects([&] { ollama_options(json{{field, "unexpected"}}); }, "Ollama FIM rejects incompatible input");
    auto openai = json::parse(R"({"suffix":"","stream":true,"stream_options":{"include_usage":true},"max_tokens":8})");
    check(openai_options(openai), "OpenAI FIM streaming usage option");
    for (const auto * body : {R"({"messages":[]})", R"({"echo":true})", R"({"n":2})", R"({"max_tokens":-1})",
                              R"({"max_tokens":18446744073709551615})", R"({"max_tokens":1.5})",
                              R"({"stream_options":{"include_usage":true}})"})
        rejects([&] { auto invalid = json::parse(body); openai_options(invalid); }, "OpenAI FIM rejects unsupported options");
    check(g9api::ollama_generate_to_oai(json{{"prompt", "legacy"}}).at("messages")[0].at("content") == "legacy",
          "ordinary Ollama generate still builds a chat request");
}

} // namespace g9fim
