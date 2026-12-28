// Stateless Gemini REST translation. No networking, tool execution or engine state.
#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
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
// /v1beta/models... and, for the three calls only, /v1/models/NAME:method, where google-genai for Python goes when it has a base_url
// and no api_version. Every other path under /v1 is OpenAI's.
inline bool path(const string & s) {
    if (s == "/v1beta/models" || s.rfind("/v1beta/models/", 0) == 0) return true;
    if (s.rfind("/v1/models/", 0) != 0) return false;
    const auto colon = s.rfind(':');
    const string method = colon == string::npos ? "" : s.substr(colon + 1);
    return method == "generateContent" || method == "streamGenerateContent" || method == "countTokens";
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
// `ignored`: fields the SDKs send that cannot change what this server answers. Any other unknown field is refused: the caller
// would get something else than it asked for.
inline void fields(json & j, std::initializer_list<const char *> names, const string & where, std::initializer_list<const char *> ignored = {}) {
    require(j.is_object(), where + " must be an object");
    auto camel = [&](std::initializer_list<const char *> list) {
        for (const char * name : list) {
            string snake;
            for (char c : string(name)) {
                if (c >= 'A' && c <= 'Z') { snake += '_'; c += 'a' - 'A'; }
                snake += c;
            }
            if (snake == name || !j.contains(snake)) continue;
            require(!j.contains(name), where + ": duplicate spelling of " + name);
            json value = std::move(j.at(snake));
            j.erase(snake);
            j[name] = std::move(value);
        }
    };
    camel(names);
    camel(ignored);
    for (auto it = j.begin(); it != j.end();) {
        if (it->is_null() || std::find(ignored.begin(), ignored.end(), it.key()) != ignored.end()) { it = j.erase(it); continue; }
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
    require(!n.empty() && n.size() <= 128 && n.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-:") == string::npos &&
        !(n[0] >= '0' && n[0] <= '9') && n[0] != '.' && n[0] != '-' && n[0] != ':', "invalid function name");
    return n;
}
// Gemini's own Schema (parameters, responseSchema) as JSON Schema. The *JsonSchema fields are that already and pass as they are.
inline void schema(json & s, int depth = 0) {
    require(depth <= 32 && s.is_object(), "schema must be a bounded object");
    fields(s, {"type","description","title","properties","required","items","enum","minimum","maximum","minItems","maxItems",
               "minLength","maxLength","minProperties","maxProperties","pattern","additionalProperties","format","anyOf","nullable"},
           "schema", {"propertyOrdering","example","default","$schema"});
    if (s.contains("type")) {
        string t = str(s, "type");
        for (char & c : t) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (t=="type_unspecified") s.erase("type");
        else {
            require(t=="object" || t=="array" || t=="number" || t=="integer" || t=="boolean" || t=="string" || t=="null",
                    "unsupported schema type");
            s["type"] = t;
        }
    }
    for (const char * k : {"minItems","maxItems","minLength","maxLength","minProperties","maxProperties"}) {   // int64: a string in proto JSON
        if (!s.contains(k) || !s[k].is_string()) continue;
        const string v = s[k].get<string>();
        require(!v.empty() && v.size() <= 9 && v.find_first_not_of("0123456789") == string::npos, string("invalid ") + k);
        s[k] = std::stoi(v);
    }
    if (s.contains("properties")) {
        require(s["properties"].is_object(), "properties must be an object");
        for (auto & prop : s["properties"]) schema(prop, depth + 1);
    }
    if (s.contains("items")) schema(s["items"], depth + 1);
    if (s.contains("anyOf")) {
        require(s["anyOf"].is_array() && !s["anyOf"].empty(), "anyOf must be a nonempty array");
        for (auto & x : s["anyOf"]) schema(x, depth + 1);
    }
    if (s.contains("additionalProperties") && !s["additionalProperties"].is_boolean()) schema(s["additionalProperties"], depth + 1);
    if (s.contains("required")) {
        require(s["required"].is_array(), "required must be an array");
        for (auto & k : s["required"]) require(k.is_string() && s.contains("properties") &&
            s["properties"].contains(k.get<string>()), "unknown required property");
    }
    if (!s.contains("nullable")) return;
    require(s["nullable"].is_boolean(), "nullable must be a boolean");
    const bool nullable = s["nullable"].get<bool>();
    s.erase("nullable");
    if (!nullable) return;
    if (s.contains("anyOf")) s["anyOf"].push_back({{"type","null"}});
    else if (s.contains("enum")) { if (s["enum"].is_array()) s["enum"].push_back(nullptr); s.erase("type"); s.erase("format"); }
    else if (s.contains("type") && s["type"] != "null") s["type"] = json::array({s["type"], "null"});
}
inline json image(json & blob) {
    fields(blob, {"data","mimeType"}, "inlineData", {"displayName"});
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
               "seed","stopSequences","responseMimeType","responseSchema","responseJsonSchema","thinkingConfig","responseModalities","responseLogprobs"}, "generationConfig",
           {"mediaResolution","audioTimestamp","enableEnhancedCivicAnswers"});
    require(!c.contains("responseLogprobs") || c["responseLogprobs"]==false, "log probabilities are unsupported");
    if (c.contains("responseModalities"))
        require(c["responseModalities"]==json::array({"TEXT"}), "only TEXT output is supported");
    auto number = [&](const char * key, const char * dest, double lo, double hi, bool integer) {
        if (!c.contains(key)) return;
        const auto & v = c.at(key);
        require(v.is_number() && v.get<double>() >= lo && v.get<double>() <= hi &&
                (!integer || v.is_number_integer() || v.get<double>() == std::floor(v.get<double>())), string("invalid ") + key);
        if (dest) out[dest] = integer ? json((int64_t) v.get<double>()) : v;   // python-genai sends topK as 40.0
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
        // Thoughts are never returned. Asking for them is no error: Gemini itself returns none when a model wrote none.
        fields(th, {"thinkingBudget","thinkingLevel"}, "thinkingConfig", {"includeThoughts"});
        if (th.contains("thinkingBudget")) {
            const auto & v = th["thinkingBudget"];
            require(v.is_number_integer() && v.get<int64_t>() >= -1 && v.get<int64_t>() <= INT_MAX, "invalid thinkingBudget");
            if (v == 0) out["enable_thinking"] = false;
            else if (v != -1) out["thinking_budget"] = v;   // -1: the model decides
        }
        if (th.contains("thinkingLevel")) {
            string level = str(th, "thinkingLevel");
            for (char & x : level) if (x >= 'A' && x <= 'Z') x += 'a' - 'A';
            require(level=="minimal" || level=="low" || level=="medium" || level=="high" || level=="thinking_level_unspecified", "unknown thinkingLevel");
            if (level!="thinking_level_unspecified" && !out.contains("enable_thinking")) out["reasoning_effort"] = level;
        }
    }
    string mime = c.value("responseMimeType", "text/plain");
    require(mime=="text/plain" || mime=="application/json", "unsupported responseMimeType");
    if (c.contains("responseSchema") || c.contains("responseJsonSchema")) {
        require(mime=="application/json" && !(c.contains("responseSchema") && c.contains("responseJsonSchema")),
                "supply one schema with application/json");
        auto & s = c[c.contains("responseSchema") ? "responseSchema" : "responseJsonSchema"];
        if (c.contains("responseSchema")) schema(s);
        else require(s.is_object(), "responseJsonSchema must be an object");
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
            require(decl.is_array(), "expected functionDeclarations");
            for (auto & f : decl) {
                fields(f, {"name","description","parameters","parametersJsonSchema"}, "function declaration", {"response","responseJsonSchema","behavior"});
                auto name = name_of(f);
                require(declared.insert(name).second, "duplicate function name");
                require(!f.contains("parameters") || !f.contains("parametersJsonSchema"), "duplicate function parameters");
                json params = f.value("parameters", f.value("parametersJsonSchema", json{{"type","object"},{"properties",json::object()}}));
                if (f.contains("parameters")) { if (params.is_object()) params.erase("nullable"); schema(params); }
                require(params.is_object(), "function parameters must be an object schema");
                require(params.value("type","object") == "object", "function parameters must be an object schema");
                params["type"] = "object";
                list.push_back({{"type","function"},{"function",{{"name",name},{"description",f.value("description","")},{"parameters",params}}}});
            }
        }
    }
    if (b.contains("toolConfig")) {
        auto & cfg = b["toolConfig"];
        fields(cfg, {"functionCallingConfig"}, "toolConfig", {"includeServerSideToolInvocations"});
        json fc = cfg.value("functionCallingConfig", json::object());
        fields(fc, {"mode","allowedFunctionNames"}, "functionCallingConfig", {"streamFunctionCallArguments"});
        string mode = fc.value("mode", "AUTO");
        const bool validated = mode=="VALIDATED";
        if (validated || mode=="MODE_UNSPECIFIED") mode = "AUTO";   // calls follow their schemas by the grammar in every mode
        require(mode=="AUTO" || mode=="ANY" || mode=="NONE", "supported tool modes are AUTO, ANY, VALIDATED and NONE");
        if (fc.contains("allowedFunctionNames") && fc["allowedFunctionNames"]!=json::array()) {
            auto & names = fc["allowedFunctionNames"];
            require((mode=="ANY" || validated) && names.is_array(), "allowedFunctionNames needs ANY or VALIDATED and a list");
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
            fields(p, {"text"}, "systemInstruction part", {"thoughtSignature","partMetadata"});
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
        json chunks = json::array(), calls = json::array();
        string text;
        bool media = false, results = false;
        for (auto & part : parts) {
            fields(part, {"text","inlineData","functionCall","functionResponse","thought"}, "part",
                   {"thoughtSignature","mediaResolution","partMetadata"});
            const bool thought = part.contains("thought") && part["thought"]==true;
            part.erase("thought");
            if (thought || part.empty()) continue;   // the model's thinking and its signature: not part of the prompt
            require(part.size()==1, "part must have exactly one supported payload");
            if (part.contains("functionResponse")) {   // a user turn can hold text beside its results: it follows them
                require(!assistant, "function responses belong in a user turn");
                auto & r = part["functionResponse"];
                fields(r, {"id","name","response","parts"}, "functionResponse", {"scheduling","willContinue"});
                require(!r.contains("parts") || r["parts"]==json::array(), "media in function responses is unsupported");
                string name = name_of(r), id = r.value("id","");
                auto it = std::find_if(pending.begin(), pending.end(), [&](const auto & call) {
                    return call.first == name && (id.empty() || id == call.second);
                });
                require(it!=pending.end() && r["response"].is_object(), "unmatched or invalid function response");
                messages.push_back({{"role","tool"},{"name",name},{"tool_call_id",it->second},{"content",r["response"].dump()}});
                pending.erase(it);
                results = true;
            } else if (part.contains("text")) {
                auto s = str(part,"text");
                text += s;
                chunks.push_back({{"type","text"},{"text",s}});
            } else if (part.contains("inlineData")) {
                require(!assistant, "images require a user turn");
                chunks.push_back(image(part["inlineData"]));
                media = true;
            } else {
                require(assistant, "unexpected function call");
                auto & f = part["functionCall"];
                fields(f, {"id","name","args"}, "functionCall", {"willContinue"});
                string name = name_of(f), id = f.value("id","gemini_"+std::to_string(ids.size()));
                require(!id.empty() && ids.insert(id).second, "empty or duplicate function call id");
                json args = f.value("args",json::object());
                require(args.is_object(), "function args must be an object");
                calls.push_back({{"id",id},{"type","function"},{"function",{{"name",name},{"arguments",args.dump()}}}});
                pending.emplace_back(name,id);
            }
        }
        if (!assistant && !results) pending.clear();   // the user went on without the results: the calls stay unanswered
        if (chunks.empty() && calls.empty()) continue;
        json m = {{"role",assistant ? "assistant":"user"},{"content",media ? chunks : json(text)}};
        if (!calls.empty()) m["tool_calls"] = std::move(calls);
        messages.push_back(std::move(m));
    }
    require(!messages.empty(), "contents hold no text, image, call or result");
    out["messages"] = std::move(messages);
}

inline json request(json body, const string & alias, bool count, bool stream) {
    if (count && (body.contains("generateContentRequest") || body.contains("generate_content_request"))) {
        fields(body, {"generateContentRequest"}, "countTokens");
        json nested = body.at("generateContentRequest");
        body = std::move(nested);
    }
    fields(body, {"model","contents","systemInstruction","generationConfig","tools","toolConfig"}, "request",
           {"safetySettings","labels","serviceTier"});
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
