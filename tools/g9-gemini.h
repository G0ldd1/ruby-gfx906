// Stateless Gemini REST translation. No networking, tool execution or engine state.
#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <climits>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g9gemini {
using json = nlohmann::ordered_json;
using std::string;
inline void require(bool ok, const string & why) {
    if (!ok) throw std::invalid_argument(why);
}
inline bool path(const string & s) {
    return s == "/v1beta/models" || s.rfind("/v1beta/models/", 0) == 0;
}
inline json error(int code, const string & message) {
    const char * status = code == 400 ? "INVALID_ARGUMENT" : code == 401 ? "UNAUTHENTICATED" :
                          code == 404 ? "NOT_FOUND" : code == 501 ? "UNIMPLEMENTED" : "INTERNAL";
    return {{"error", {{"code", code}, {"status", status}, {"message", message}}}};
}
inline string dump(const json & j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}
inline json model(const string & alias, int ctx) {
    return {{"name", "models/" + alias}, {"displayName", alias}, {"baseModelId", alias},
            {"inputTokenLimit", ctx}, {"outputTokenLimit", ctx},
            {"supportedGenerationMethods", {"generateContent", "streamGenerateContent", "countTokens"}}};
}
// Accept proto snake_case and REST camelCase only at message boundaries.
// Preserve schema property names, function arguments and response payloads verbatim.
inline void fields(json & j, std::initializer_list<const char *> names, const string & where) {
    require(j.is_object(), where + " must be an object");
    for (const char * name : names) {
        string snake;
        for (char c : string(name)) {
            if (c >= 'A' && c <= 'Z') { snake += '_'; c += 'a' - 'A'; }
            snake += c;
        }
        if (snake != name && j.contains(snake)) {
            require(!j.contains(name), where + ": duplicate spelling of " + name);
            json value = std::move(j.at(snake));
            j.erase(snake);
            j[name] = std::move(value);
        }
    }
    for (auto it = j.begin(); it != j.end();) {
        if (it->is_null()) { it = j.erase(it); continue; }
        require(std::find(names.begin(), names.end(), it.key()) != names.end(),
                where + ": unsupported field " + it.key().substr(0, 80));
        ++it;
    }
}
inline string str(const json & j, const char * key) {
    require(j.contains(key) && j.at(key).is_string(), string(key) + " must be a string");
    return j.at(key).get<string>();
}
inline string name_of(const json & j) {
    string n = str(j, "name");
    require(!n.empty() && n.size() <= 64 && n.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-:") == string::npos &&
        !(n[0] >= '0' && n[0] <= '9') && n[0] != '.' && n[0] != '-' && n[0] != ':', "invalid function name");
    return n;
}
inline void schema(json & s, int depth = 0) {
    require(depth <= 32 && s.is_object(), "schema must be a bounded object");
    fields(s, {"type","description","title","properties","required","items","enum","minimum","maximum",
               "minItems","maxItems","minLength","maxLength","additionalProperties","format"}, "schema");
    if (s.contains("type")) {
        string t = str(s, "type");
        for (char & c : t) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        require(t=="object" || t=="array" || t=="number" || t=="integer" || t=="boolean" || t=="string" || t=="null",
                "unsupported schema type");
        s["type"] = t;
    }
    if (s.contains("properties")) {
        require(s["properties"].is_object(), "properties must be an object");
        for (auto & prop : s["properties"]) schema(prop, depth + 1);
    }
    if (s.contains("items")) schema(s["items"], depth + 1);
    if (s.contains("additionalProperties")) require(s["additionalProperties"].is_boolean(), "expected boolean additionalProperties");
    if (s.contains("required")) {
        require(s["required"].is_array(), "required must be an array");
        for (auto & k : s["required"]) require(k.is_string() && s.contains("properties") &&
            s["properties"].contains(k.get<string>()), "unknown required property");
    }
}
inline json image(json & blob) {
    fields(blob, {"data","mimeType"}, "inlineData");
    string mime = str(blob,"mimeType"), data = str(blob,"data");
    require(mime=="image/png" || mime=="image/jpeg" || mime=="image/webp", "only inline PNG, JPEG or WebP images are supported");
    auto n = data.find('=');
    if (n == string::npos) n = data.size();
    require(n >= 2 && data.size()%4 == 0 && data.size()-n <= 2 && data.find_first_not_of('=', n)==string::npos &&
            data.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/=")==string::npos,
            "inlineData.data must be base64");
    return {{"type","image_url"},{"image_url",{{"url","data:"+mime+";base64,"+data}}}};
}
inline void config(json & c, json & out) {
    fields(c, {"candidateCount","maxOutputTokens","temperature","topP","topK","presencePenalty","frequencyPenalty",
               "seed","stopSequences","responseMimeType","responseSchema","responseJsonSchema","thinkingConfig","responseModalities"}, "generationConfig");
    if (c.contains("responseModalities"))
        require(c["responseModalities"]==json::array({"TEXT"}), "only TEXT output is supported");
    auto number = [&](const char * key, const char * dest, double lo, double hi, bool integer) {
        if (!c.contains(key)) return;
        const auto & v = c.at(key);
        require(v.is_number() && (!integer || v.is_number_integer()) && v.get<double>() >= lo && v.get<double>() <= hi,
                string("invalid ") + key);
        if (dest) out[dest] = v;
    };
    number("candidateCount", nullptr, 1, 1, true);
    number("maxOutputTokens","max_tokens",1,INT_MAX,true);
    number("topK","top_k",1,INT_MAX,true);
    number("seed","seed",INT_MIN,INT_MAX,true);
    number("temperature","temperature",0,2,false);
    number("topP","top_p",0,1,false);
    number("presencePenalty","presence_penalty",-2,2,false);
    number("frequencyPenalty","frequency_penalty",-2,2,false);
    if (c.contains("stopSequences")) {
        auto & stops = c["stopSequences"];
        require(stops.is_array() && stops.size() <= 5, "expected at most five stop sequences");
        for (const auto & v : stops) require(v.is_string() && v != "", "empty or invalid stop sequence");
        out["stop"] = stops;
    }
    if (c.contains("thinkingConfig")) {
        auto & th = c["thinkingConfig"];
        fields(th, {"thinkingBudget","includeThoughts"}, "thinkingConfig");
        require(!th.contains("includeThoughts") || th["includeThoughts"]==false, "thought output is unsupported");
        if (th.contains("thinkingBudget")) {
            require(th["thinkingBudget"].is_number_integer() && th["thinkingBudget"]==0, "only thinkingBudget 0 is supported");
            out["enable_thinking"] = false;
        }
    }
    string mime = c.value("responseMimeType", "text/plain");
    require(mime=="text/plain" || mime=="application/json", "unsupported responseMimeType");
    if (c.contains("responseSchema") || c.contains("responseJsonSchema")) {
        require(mime=="application/json" && !(c.contains("responseSchema") && c.contains("responseJsonSchema")),
                "supply one schema with application/json");
        auto & s = c[c.contains("responseSchema") ? "responseSchema" : "responseJsonSchema"];
        schema(s);
        out["response_format"] = {{"type","json_schema"},{"json_schema",{{"name","result"},{"schema",s}}}};
    } else if (mime=="application/json") out["response_format"] = {{"type","json_object"}};
}

inline void tools(json & b, json & out) {
    std::set<string> declared, allowed;
    json list = json::array();
    if (b.contains("tools")) {
        require(b["tools"].is_array(), "tools must be an array");
        for (auto & tool : b["tools"]) {
            fields(tool, {"functionDeclarations"}, "tools[]");
            auto & decl = tool["functionDeclarations"];
            require(decl.is_array() && !decl.empty(), "expected functionDeclarations");
            for (auto & f : decl) {
                fields(f, {"name","description","parameters","parametersJsonSchema"}, "function declaration");
                auto name = name_of(f);
                require(declared.insert(name).second, "duplicate function name");
                require(!f.contains("parameters") || !f.contains("parametersJsonSchema"), "duplicate function parameters");
                json params = f.value("parameters", f.value("parametersJsonSchema", json{{"type","object"},{"properties",json::object()}}));
                schema(params);
                require(params.value("type","object") == "object", "function parameters must be an object schema");
                params["type"] = "object";
                list.push_back({{"type","function"},{"function",{{"name",name},{"description",f.value("description","")},{"parameters",params}}}});
            }
        }
    }
    if (b.contains("toolConfig")) {
        auto & cfg = b["toolConfig"];
        fields(cfg, {"functionCallingConfig"}, "toolConfig");
        auto & fc = cfg["functionCallingConfig"];
        fields(fc, {"mode","allowedFunctionNames"}, "functionCallingConfig");
        string mode = fc.value("mode", "AUTO");
        require(mode=="AUTO" || mode=="ANY" || mode=="NONE", "supported tool modes are AUTO, ANY and NONE");
        if (fc.contains("allowedFunctionNames")) {
            auto & names = fc["allowedFunctionNames"];
            require(mode=="ANY" && names.is_array() && !names.empty(), "allowedFunctionNames needs ANY and a nonempty list");
            for (const auto & n : names)
                require(n.is_string() && declared.count(n.get<string>()) && allowed.insert(n.get<string>()).second,
                        "unknown or duplicate allowed function");
        }
        if (mode=="ANY") require(!list.empty(), "ANY requires tools");
        out["tool_choice"] = mode=="ANY" ? "required" : mode=="NONE" ? "none" : "auto";
    }
    for (auto & t : list)
        if (allowed.empty() || allowed.count(t["function"]["name"].get<string>())) out["tools"].push_back(t);
}

inline void conversation(json & b, json & out) {
    json messages = json::array();
    if (b.contains("systemInstruction")) {
        auto & sys = b["systemInstruction"];
        fields(sys, {"role","parts"}, "systemInstruction");
        require(sys["parts"].is_array() && !sys["parts"].empty(), "systemInstruction needs text parts");
        string text;
        for (auto & p : sys["parts"]) {
            fields(p, {"text"}, "systemInstruction part");
            if (!text.empty()) text += "\n";
            text += str(p,"text");
        }
        messages.push_back({{"role","system"},{"content",text}});
    }
    auto & contents = b["contents"];
    require(contents.is_array() && !contents.empty(), "contents must be a nonempty array");
    std::vector<std::pair<string,string>> pending;
    std::set<string> ids;
    for (auto & msg : contents) {
        fields(msg, {"role","parts"}, "content");
        string role = msg.value("role","user");
        bool assistant = role=="model";
        require(assistant || role=="user" || role=="function" || role=="tool", "unsupported content role");
        auto & parts = msg["parts"];
        require(parts.is_array() && !parts.empty(), "each content needs parts");
        bool responses = !pending.empty();
        json chunks = json::array(), calls = json::array();
        string text;
        bool media = false;
        for (auto & part : parts) {
            fields(part, {"text","inlineData","functionCall","functionResponse"}, "part");
            require(part.size()==1, "part must have exactly one supported payload");
            if (responses) {
                require(!assistant && part.contains("functionResponse"), "expected function responses after model calls");
                auto & r = part["functionResponse"];
                fields(r, {"id","name","response"}, "functionResponse");
                string name = name_of(r), id = r.value("id","");
                auto it = std::find_if(pending.begin(), pending.end(), [&](const auto & call) {
                    return call.first == name && (id.empty() || id == call.second);
                });
                require(it!=pending.end() && r["response"].is_object(), "unmatched or invalid function response");
                messages.push_back({{"role","tool"},{"name",name},{"tool_call_id",it->second},{"content",r["response"].dump()}});
                pending.erase(it);
                continue;
            }
            require(assistant || role=="user", "tool role requires function responses");
            if (part.contains("text")) {
                auto s = str(part,"text");
                text += s;
                chunks.push_back({{"type","text"},{"text",s}});
            } else if (part.contains("inlineData")) {
                require(!assistant, "images require a user turn");
                chunks.push_back(image(part["inlineData"]));
                media = true;
            } else {
                require(assistant && part.contains("functionCall"), "unexpected function call or response");
                auto & f = part["functionCall"];
                fields(f, {"id","name","args"}, "functionCall");
                string name = name_of(f), id = f.value("id","gemini_"+std::to_string(ids.size()));
                require(!id.empty() && ids.insert(id).second, "empty or duplicate function call id");
                json args = f.value("args",json::object());
                require(args.is_object(), "function args must be an object");
                calls.push_back({{"id",id},{"type","function"},{"function",{{"name",name},{"arguments",args.dump()}}}});
                pending.emplace_back(name,id);
            }
        }
        if (responses) continue;
        json m = {{"role",assistant ? "assistant":"user"},{"content",media ? chunks : json(text)}};
        if (!calls.empty()) m["tool_calls"] = std::move(calls);
        messages.push_back(std::move(m));
    }
    require(pending.empty(), "missing function responses");
    out["messages"] = std::move(messages);
}

inline json request(json body, const string & alias, bool count, bool stream) {
    if (count && (body.contains("generateContentRequest") || body.contains("generate_content_request"))) {
        fields(body, {"generateContentRequest"}, "countTokens");
        json nested = body.at("generateContentRequest");
        body = std::move(nested);
    }
    fields(body, {"model","contents","systemInstruction","generationConfig","tools","toolConfig"}, "request");
    if (body.contains("model"))
        require(body["model"]==alias || body["model"]=="models/"+alias, "body model differs from URL");
    json out = {{"model",alias},{"stream",stream}};
    conversation(body,out);
    if (body.contains("generationConfig")) config(body["generationConfig"],out);
    tools(body,out);
    return out;
}
struct CallPolicy {
    std::set<string> allowed;
    bool required = false;
    explicit CallPolicy(const json & chat) {
        auto mode = chat.value("tool_choice", "auto");
        required = mode=="required";
        if (mode!="none" && chat.contains("tools"))
            for (const auto & t : chat.at("tools")) allowed.insert(name_of(t.at("function")));
    }
};
inline json chunk(const string & alias, const string & id, json parts) {
    json candidate = {{"index",0},{"content",{{"role","model"},{"parts",std::move(parts)}}}};
    return {{"modelVersion",alias},{"responseId",id},{"candidates",json::array({candidate})}};
}
inline json delta(const string & alias, const string & id, const string & text) {
    return chunk(alias,id,json::array({json{{"text",text}}}));
}
inline json final(const string & alias, const string & id, const json & message, bool streaming,
                  const string & finish, int prompt, int generated, const CallPolicy & policy) {
    require(finish=="stop" || finish=="length", "generation did not complete");
    json parts = json::array();
    if (!streaming && message.contains("content") && message["content"].is_string() && message["content"]!="")
        parts.push_back({{"text",message["content"]}});
    // Never offer executable calls when a token budget interrupted the generation.
    if (finish=="stop" && policy.required)
        require(message.contains("tool_calls") && !message.at("tool_calls").empty(), "missing required call");
    if (finish=="stop" && message.contains("tool_calls")) {
        for (const auto & call : message.at("tool_calls")) {
            const auto & fn = call.at("function");
            auto name = name_of(fn);
            require(policy.allowed.count(name), "model produced an unrequested function");
            auto args = json::parse(str(fn,"arguments"));
            require(args.is_object(), "model produced invalid function arguments");
            json f = {{"name",name},{"args",std::move(args)}};
            if (call.contains("id")) f["id"] = str(call,"id");
            parts.push_back({{"functionCall",std::move(f)}});
        }
    }
    auto result = chunk(alias,id,std::move(parts));
    result["candidates"][0]["finishReason"] = finish=="length" ? "MAX_TOKENS" : "STOP";
    result["usageMetadata"] = {{"promptTokenCount",prompt},{"candidatesTokenCount",generated},
                               {"totalTokenCount",prompt+generated}};
    return result;
}
} // namespace g9gemini
