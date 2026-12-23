// Explicit strict function tools. The same ordered schema goes to the existing
// template grammar and to this independent last check before any call is sent.
#pragma once
#include "chat.h"
#include <nlohmann/json.hpp>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace g9schema {
using json = nlohmann::ordered_json;
using std::string;

inline bool kind(const json & t, const json & v) {
    if (t.is_array()) return kind(t.at(0), v) || kind(t.at(1), v);
    return (t == "object" && v.is_object()) || (t == "array" && v.is_array()) ||
           (t == "string" && v.is_string()) || (t == "null" && v.is_null()) ||
           (t == "integer" && v.is_number_integer()) || (t == "number" && v.is_number()) ||
           (t == "boolean" && v.is_boolean());
}

inline void schema(const json & s, const string & path, unsigned depth, unsigned & budget) {
    auto fail = [&](const string & why) { throw std::invalid_argument(path + ": " + why); };
    if (depth > 10 || !budget) fail("strict schema exceeds 10 levels or 512 nodes");
    --budget;
    if (!s.is_object()) fail("expected a schema object");
    const bool alternatives = s.contains("anyOf");
    for (auto i = s.begin(); i != s.end(); ++i) {
        const string & k = i.key();
        if (k == "description" || k == "title") {
            if (!i->is_string()) fail(k + " must be a string");
        } else if (alternatives ? k != "anyOf" :
                   k != "type" && k != "enum" && k != "properties" && k != "required" &&
                   k != "additionalProperties" && k != "items")
            fail("unsupported strict keyword " + k);
    }
    if (alternatives) {
        const auto & a = s.at("anyOf");
        if (depth == 1 || !a.is_array() || a.empty()) fail("anyOf requires nested nonempty alternatives");
        for (size_t i = 0; i < a.size(); ++i)
            schema(a.at(i), path + ".anyOf[" + std::to_string(i) + "]", depth+1, budget);
        return;
    }
    if (!s.contains("type")) fail("missing type");
    const auto & t = s.at("type");
    if (depth == 1 && t != "object") fail("root must have type object");
    if (t.is_array() && (t.size() != 2 || (t.at(0) == "null") == (t.at(1) == "null")))
        fail("type union must contain one type and null");
    const auto & base = t.is_array() ? t.at(t.at(0) == "null" ? 1 : 0) : t;
    if (base != "object" && base != "array" && base != "string" && base != "integer" &&
        base != "number" && base != "boolean" && base != "null") fail("unsupported strict type");
    if (s.contains("enum")) {
        const auto & e = s.at("enum");
        if (base == "object" || base == "array" || !e.is_array() || e.empty() || e.size() > 1000)
            fail("enum requires 1..1000 scalar values");
        for (size_t i = 0; i < e.size(); ++i) {
            if (!kind(t, e.at(i))) fail("enum value does not match type");
            for (size_t j = 0; j < i; ++j) if (e.at(i) == e.at(j)) fail("duplicate enum value");
        }
    }
    if (base == "array") {
        if (!s.contains("items")) fail("array requires items");
        schema(s.at("items"), path + ".items", depth+1, budget);
    } else if (s.contains("items")) fail("items requires array type");
    if (base != "object") {
        for (auto k : {"properties", "required", "additionalProperties"})
            if (s.contains(k)) fail(string(k) + " requires object type");
        return;
    }
    if (!s.contains("additionalProperties") || s.at("additionalProperties") != false)
        fail("additionalProperties must be false");
    if (!s.contains("properties") || !s.at("properties").is_object()) fail("properties must be an object");
    if (!s.contains("required") || !s.at("required").is_array()) fail("required must list every property");
    const auto & props = s.at("properties");
    std::set<string> seen;
    for (const auto & key : s.at("required"))
        if (!key.is_string() || !props.contains(key.get<string>()) || !seen.insert(key.get<string>()).second)
            fail("required must list each declared property exactly once");
    for (auto i = props.begin(); i != props.end(); ++i) {
        if (!seen.count(i.key())) fail("missing required property " + i.key());
        schema(*i, path + ".properties." + i.key(), depth+1, budget);
    }
}

inline bool matches(const json & s, const json & v) {
    if (s.contains("anyOf")) {
        for (const auto & a : s.at("anyOf")) if (matches(a, v)) return true;
        return false;
    }
    if (!kind(s.at("type"), v)) return false;
    if (s.contains("enum")) {
        for (const auto & e : s.at("enum")) if (e == v) return true;
        return false;
    }
    if (v.is_object()) {
        const auto & props = s.at("properties");
        if (props.size() != v.size()) return false;
        for (auto i = props.begin(); i != props.end(); ++i)
            if (!v.contains(i.key()) || !matches(*i, v.at(i.key()))) return false;
    }
    if (v.is_array()) for (const auto & x : v) if (!matches(s.at("items"), x)) return false;
    return true;
}

// Reject duplicate keys rather than accepting the JSON reader's last value.
inline bool arguments(const json & s, const string & raw) {
    using event = json::parse_event_t;
    std::vector<std::set<string>> keys;
    auto check = [&](int depth, event ev, json & x) {
        if (depth > 12) throw std::invalid_argument("argument depth");
        if (ev == event::object_start) keys.emplace_back();
        if (ev == event::key && !keys.back().insert(x.get<string>()).second)
            throw std::invalid_argument("duplicate argument");
        if (ev == event::object_end) keys.pop_back();
        return true;
    };
    if (raw.find(char(0)) != string::npos) return false;
    try { return matches(s, json::parse(raw, check)); }
    catch (const json::exception &) { return false; }
    catch (const std::invalid_argument &) { return false; }
}

struct Policy {
    std::map<string,json> tools;
    string named;
    bool required = false, none = false;
    bool active() const { return !tools.empty(); }

    static Policy read(const json & body) {
        Policy p;
        if (!body.contains("tools") || !body.at("tools").is_array()) return p;
        const auto & ts = body.at("tools");
        bool enabled = false;
        for (const auto & t : ts) {
            if (t.contains("strict") && !t.at("strict").is_null())
                throw std::invalid_argument("Chat strict belongs under tools[].function");
            if (!t.contains("function") || !t.at("function").contains("strict")) continue;
            const auto & flag = t.at("function").at("strict");
            if (flag.is_null()) continue;
            if (!flag.is_boolean()) throw std::invalid_argument("tools[].function.strict must be boolean");
            enabled |= flag.get<bool>();
        }
        if (!enabled) return p;
        unsigned budget = 512;
        for (size_t i = 0; i < ts.size(); ++i) {
            const auto & t = ts.at(i);
            const string path = "tools[" + std::to_string(i) + "].function";
            if (!t.contains("type") || t.at("type") != "function" || !t.contains("function"))
                throw std::invalid_argument(path + ": expected function tool");
            const auto & f = t.at("function");
            if (!f.contains("name") || !f.at("name").is_string() || f.at("name") == "")
                throw std::invalid_argument(path + ": expected nonempty name");
            const string name = f.at("name").get<string>();
            if (!p.tools.emplace(name, nullptr).second) throw std::invalid_argument(path + ": duplicate name");
            if (!f.contains("strict") || f.at("strict") != true) continue;
            if (!f.contains("parameters")) throw std::invalid_argument(path + ": strict requires parameters");
            schema(f.at("parameters"), path + ".parameters", 1, budget);
            p.tools.at(name) = f.at("parameters");
        }
        if (!body.contains("tool_choice") || body.at("tool_choice").is_null()) return p;
        const auto & c = body.at("tool_choice");
        if (c == "required") p.required = true;
        else if (c == "none") p.none = true;
        else if (c != "auto") {
            if (!c.contains("type") || c.at("type") != "function" || !c.contains("function") ||
                !c.at("function").contains("name") || !c.at("function").at("name").is_string())
                throw std::invalid_argument("strict tool_choice must be auto, none, required or a named function");
            p.named = c.at("function").at("name").get<string>();
            if (!p.tools.count(p.named)) throw std::invalid_argument("strict tool_choice names an undeclared tool");
            p.required = true;
        }
        return p;
    }

    template<class Calls> void verify(const Calls & calls) const {
        if (!active()) return;
        if ((required && calls.empty()) || (none && !calls.empty()))
            throw std::runtime_error("strict tool_choice not satisfied");
        for (const auto & call : calls) {
            auto it = tools.find(call.name);
            if (it == tools.end() || (!named.empty() && named != call.name))
                throw std::runtime_error("unexpected function in strict reply");
            if (!it->second.is_null() && !arguments(it->second, call.arguments))
                throw std::runtime_error("invalid strict function arguments");
        }
    }
};

// API81 schema: never promote a partial parse or an earlier valid prefix.
template<class Parser> common_chat_msg final_message(const Policy & policy, const Parser & parse,
                                                      const string & text, const string & finish) {
    common_chat_msg msg;
    if (finish == "stop") {
        try { msg = parse(text, false); }
        catch (const std::exception &) { throw std::runtime_error("incomplete strict tool response"); }
        policy.verify(msg.tool_calls);
    } else if (finish == "length") {
        // Preserve ordinary text when possible, never publish a length-cut call.
        try { msg = parse(text, false); } catch (const std::exception &) {}
        msg.tool_calls.clear();
    }
    msg.role = "assistant";
    return msg;
}

// Both SSE encoders receive the same already-validated message. Never send
// index zero while a later call might still invalidate the batch.
template<class Parser, class Send>
void stream(const Policy & policy, const Parser & parse, const string & text, const string & finish,
            common_chat_msg & result, const Send & send) {
    result = final_message(policy, parse, text, finish);
    for (const auto & d : common_chat_msg_diff::compute_diffs(common_chat_msg{}, result))
        if (!send(d)) break;
}
} // namespace g9schema
