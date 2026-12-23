#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <nlohmann/json.hpp>

namespace g9api {

// Both HTTP forms use the same accounting. Do not estimate reasoning tokens
// from UTF-8 bytes. Only an answer with no reasoning item has a known zero.
inline nlohmann::ordered_json responses_usage(int prompt, int cached, int generated,
                                              const nlohmann::ordered_json & items) {
    using J = nlohmann::ordered_json;
    J usage = {{"input_tokens", prompt}, {"input_tokens_details", {{"cached_tokens", std::min(prompt, std::max(0, cached))}}},
               {"output_tokens", generated}, {"total_tokens", int64_t(prompt) + generated}};
    for (const auto & item : items) if (item.at("type") == "reasoning") return usage;
    usage["output_tokens_details"] = J{{"reasoning_tokens", 0}};
    return usage;
}

} // namespace g9api
