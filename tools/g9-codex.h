#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <nlohmann/json.hpp>

namespace g9api {

// Only for the Codex freeform apply_patch grammar. Do not interpret file names,
// execute edits, normalize newlines or promise general grammar validation.
inline bool patch_envelope(const std::string & s) {
    if (s.find('\0') != std::string::npos) return false;
    size_t pos = 0;
    bool operation = false;
    while (pos < s.size()) {
        const size_t nl = s.find('\n', pos);
        const size_t end = nl == std::string::npos ? s.size() : nl;
        const std::string line = s.substr(pos, end - pos - (end > pos && s[end - 1] == '\r'));
        if (pos == 0) {
            if (line != "*** Begin Patch") return false;
        } else if (line == "*** End Patch") {
            return operation && (end == s.size() || end + 1 == s.size());
        } else if (line == "*** Begin Patch") {
            return false;
        } else if (!operation) {
            for (const char * prefix : {"*** Add File: ", "*** Update File: ", "*** Delete File: "}) {
                const auto n = std::char_traits<char>::length(prefix);
                if (line.size() > n && !line.compare(0, n, prefix)) operation = true;
            }
            if (!operation) return false;
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return false;
}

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
