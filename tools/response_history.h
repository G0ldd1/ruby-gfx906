#pragma once
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace g9api {
using ResponseJson = nlohmann::ordered_json;

struct StateError : std::runtime_error {
    int status;
    StateError(int status, const char *message) : std::runtime_error(message), status(status) {}
};

// A Responses item sequence, never a rendered chat prompt. Keep raw reasoning, tool
// arguments and call IDs intact. Only actual input items survive across turns.
inline ResponseJson response_history(const ResponseJson &input, const ResponseJson &output,
                                     size_t limit = 4 << 20) {
    if (!output.is_array()) throw StateError(400, "output must be a list of items");
    ResponseJson items = ResponseJson::array();
    if (input.is_string()) items.push_back(ResponseJson{{"role","user"},{"content",input}});
    else if (input.is_array()) items = input;
    else throw StateError(400, "input must be a string or a list of items");
    for (const auto &item : output) {
        // A call the token limit cut is in the reply for the record. Nobody ran it, so it has no result and is not history.
        if (item.is_object() && (item.contains("arguments") || item.contains("input")) && item.value("status", ResponseJson()) == "incomplete") continue;
        items.push_back(item);
    }
    if (items.dump().size() > limit) throw StateError(413, "Responses history exceeds the session byte limit");
    return items;
}

inline void response_expand(ResponseJson &body, const ResponseJson &history, const std::string &parent_id,
                            size_t limit = 4 << 20) {
    if (!body.is_object() || !body.contains("previous_response_id") || !body.at("previous_response_id").is_string())
        throw StateError(400, "previous_response_id must be a string");
    if (parent_id.empty() || body.at("previous_response_id") != parent_id)
        throw StateError(404, "response not found or expired");
    if (!history.is_array() || !body.contains("input")) throw StateError(400, "missing input or history");
    const auto input = response_history(body.at("input"), ResponseJson::array(), limit);
    ResponseJson expanded = history;
    expanded.insert(expanded.end(), input.begin(), input.end());
    if (expanded.dump().size() > limit) throw StateError(413, "Responses history exceeds the session byte limit");
    body["input"] = std::move(expanded);
    body.erase("previous_response_id");
}
} // namespace g9api
