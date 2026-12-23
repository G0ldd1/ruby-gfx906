// OpenAI tool batches. The client owns execution. No cross-request state.
#pragma once
#include "g9-api.h"
#include <algorithm>
#include <map>
#include <utility>

namespace g9api {
struct ParallelCalls {
    bool active = false, parallel = true;
    std::set<std::string> history, custom, offered;
    std::string choice;

    static std::string key(const json & obj, const char * field) {
        auto s = str_of(need(obj, field, "tool history"), field);
        if (s.find_first_not_of(" \r\n\t") == std::string::npos) throw bad_request("empty tool name or ID");
        return s;
    }

    // Check item kinds before the distinction is lost in the normalized Chat history.
    void response_kinds(const json & body) {
        if (!body.contains("input") || !body.at("input").is_array()) return;
        std::map<std::string, std::string> outputs;
        for (const auto & item : body.at("input")) {
            auto type = resp_str(item, "type");
            if (type == "function_call" || type == "custom_tool_call") {
                auto status = resp_str(item, "status");
                if (item.contains("status") && !item.at("status").is_null() && status != "completed") throw bad_request("unfinished response tool call");
                key(item, "name");
                outputs.emplace(key(item, "call_id"), type + "_output");
            } else if (type == "function_call_output" || type == "custom_tool_call_output") {
                auto it = outputs.find(key(item, "call_id"));
                if (it == outputs.end() || it->second != type) throw bad_request("unmatched tool output or wrong output type");
                outputs.erase(it);
            }
        }
    }

    // What this request allows its reply to call, and the call ids its history already uses.
    void policy(const json & body, const json * names = nullptr) {
        active = true;
        if (names) for (auto it = names->begin(); it != names->end(); ++it)
            if (it.value().value("custom", false)) custom.insert(it.key());
        if (body.contains("parallel_tool_calls") && !body.at("parallel_tool_calls").is_null())
            parallel = body.at("parallel_tool_calls").get<bool>();
        if (body.contains("tools") && body.at("tools").is_array())
            for (const auto & t : body.at("tools")) if (t.contains("function"))
                offered.insert(key(t.at("function"), "name"));
        if (body.contains("tool_choice")) {
            const auto & tc = body.at("tool_choice");
            if (tc == "none") offered.clear();
            if (tc.is_object() && tc.contains("function")) choice = key(tc.at("function"), "name");
        }
        if (body.contains("messages") && body.at("messages").is_array())
            for (const auto & m : body.at("messages"))
                if (m.is_object() && m.contains("tool_calls") && m.at("tool_calls").is_array())
                    for (const auto & c : m.at("tool_calls")) if (auto id = resp_str(c, "id"); !id.empty()) history.insert(id);
    }

    // Results in the order of their calls: the template shows them without ids, so the order is what tells the model which
    // result is whose. Only a group whose results are all there and match one to one; anything else stays as it was sent.
    static void order_results(json & body) {
        if (!body.is_object() || !body.contains("messages") || !body.at("messages").is_array()) return;
        auto & msgs = body.at("messages");
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (!msgs[i].is_object() || !msgs[i].contains("tool_calls") || !msgs[i].at("tool_calls").is_array()) continue;
            const auto & calls = msgs[i].at("tool_calls");
            const size_t k = calls.size();
            if (k < 2 || i + k >= msgs.size()) continue;
            std::map<std::string, size_t> at;
            for (const auto & c : calls) if (auto id = resp_str(c, "id"); !id.empty()) at.emplace(id, at.size());
            if (at.size() != k) continue;
            std::vector<size_t> from(k, 0);   // call -> its result's message, 0 none yet
            size_t found = 0;
            for (size_t j = i + 1; j <= i + k; ++j) {
                if (resp_str(msgs[j], "role") != "tool") break;
                const auto it = at.find(resp_str(msgs[j], "tool_call_id"));
                if (it == at.end() || from[it->second]) break;
                from[it->second] = j;
                ++found;
            }
            if (found != k || std::is_sorted(from.begin(), from.end())) continue;
            json ordered = json::array();
            for (size_t j : from) ordered.push_back(std::move(msgs[j]));
            for (size_t j = 0; j < k; ++j) msgs[i + 1 + j] = std::move(ordered[j]);
        }
    }

    void prepare(json & body, const json * responses = nullptr, const json * names = nullptr) {
        policy(body, names);
        check_history(body, responses);
    }

    // The whole tool history must be sound. After history expansion and Responses conversion, before rendering or caching.
    void check_history(json & body, const json * responses = nullptr) {
        if (responses) response_kinds(*responses);
        if (!body.contains("messages") || !body.at("messages").is_array()) return;
        std::set<std::string> known;
        auto & msgs = body.at("messages");
        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto & m = msgs[i];
            if (m.value("role", "") == "tool" || (m.contains("tool_call_id") && !m.at("tool_call_id").is_null()))
                throw bad_request("orphan tool result");
            if (!m.contains("tool_calls") || m.at("tool_calls").is_null()) continue;
            const auto & calls = m.at("tool_calls");
            if (!calls.is_array()) throw bad_request("tool_calls must be an array");
            if (calls.empty()) continue;
            if (m.value("role", "") != "assistant") throw bad_request("only assistant messages may contain calls");
            std::map<std::string, size_t> pending;
            for (const auto & call : calls) {
                const auto id = key(call, "id");
                if (!known.insert(id).second) throw bad_request("duplicate tool call ID");
                const auto & fn = need(call, "function", "tool call");
                key(fn, "name");
                const auto & args = need(fn, "arguments", "function");
                if (!args.is_object() && !(args.is_string() && json::parse(args.get<std::string>(), nullptr, false).is_object()))
                    throw bad_request("tool call arguments must encode an object");
                pending.emplace(id, pending.size());
            }
            // The current request's parallel flag never constrains a prior turn.
            json ordered = json::array();
            for (size_t j = 0; j < calls.size(); ++j) {
                if (++i >= msgs.size() || msgs[i].value("role", "") != "tool")
                    throw bad_request("each tool call needs a result before the next turn");
                auto & result = msgs[i];
                if (!result.contains("content") || result.at("content").is_null() || (result.contains("tool_calls") && !result.at("tool_calls").is_null()))
                    throw bad_request("invalid tool result");
                auto it = pending.find(key(result, "tool_call_id"));
                if (it == pending.end()) throw bad_request("duplicate or unmatched tool result");
                ordered[it->second] = std::move(result);
                pending.erase(it);
            }
            for (size_t j = 0; j < calls.size(); ++j) msgs[i + 1 - calls.size() + j] = std::move(ordered[j]);
        }
    }

    // Commit no wire IDs or tool deltas until every member is complete and valid.
    void finish(common_chat_msg & msg, const std::string & reason, const std::function<std::string()> & make_id) const {
        if (!active || msg.tool_calls.empty()) return;
        if (reason != "stop") { msg.tool_calls.clear(); return; }
        if (!parallel && msg.tool_calls.size() > 1) throw std::runtime_error("parallel tool calls disabled");
        auto used = history;
        for (auto & c : msg.tool_calls) {
            if (!offered.count(c.name) || (!choice.empty() && choice != c.name))
                throw std::runtime_error("unexpected tool call");
            if (!c.id.empty() && (c.id.find_first_not_of(" \t\r\n") == std::string::npos || !used.insert(c.id).second))
                throw std::runtime_error("duplicate or invalid tool call ID");
            if (c.arguments.empty()) c.arguments = "{}";
            const auto args = json::parse(c.arguments, nullptr, false);
            if (!args.is_object() || (custom.count(c.name) &&
                (args.size() != 1 || !args.contains("input") || !args.at("input").is_string())))
                throw std::runtime_error("invalid tool arguments");
        }
        for (auto & c : msg.tool_calls) if (c.id.empty()) {
            // rand_id advances monotonically. Bound retries even with a broken ID source.
            const size_t limit = used.size() + 1;
            for (size_t i = 0; i < limit; ++i) {
                auto id = make_id();
                if (!id.empty() && used.insert(id).second) { c.id = std::move(id); break; }
            }
            if (c.id.empty()) throw std::runtime_error("cannot allocate tool call ID");
        }
    }
};
} // namespace g9api
