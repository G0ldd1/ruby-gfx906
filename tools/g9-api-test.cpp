// g9-api-test: the Ollama / Anthropic / Responses request conversions and the Anthropic and Responses stream events of tools/g9-api.h, and the
// /metrics prompt-read gauges of tools/g9-server-gauge.h, on the CPU (no model). Every check prints PASS / FAIL; exit 1 on any FAIL.
#include "g9-api.h"
#include "response_state_test.h"
#include "g9-tool-guard.h"
#include "responses-compact-test.h"
#include "g9-fim-test.h"
#include "g9-gemini-test.h"
#include "json-schema-to-grammar.h"
#include "g9-server-gauge.h"
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <set>
#include <cstdio>
#include <string>
#include <vector>

using g9api::json;
static int fails = 0, n = 0;
#define CHECK(c, what) do { ++n; if (c) printf("PASS %s\n", what); else { ++fails; printf("FAIL %s (line %d)\n", what, __LINE__); } } while (0)

template <class F> static bool throws(F && f) { try { f(); } catch (const std::invalid_argument &) { return true; } catch (const std::exception &) { return true; } return false; }

// Prometheus text format, strictly: "# HELP name text" / "# TYPE name type" with a bare metric name, at most one of each
// a family, TYPE before the family's first sample, a family's samples together; samples "name[{l="v",...}] value", no
// series twice. Returns "" or the first problem.
static std::string prom_problem(const std::string & t) {
    auto name_ok = [](const std::string & n) {
        if (n.empty() || !(isalpha((unsigned char) n[0]) || n[0] == '_' || n[0] == ':')) return false;
        for (char c : n) if (!(isalnum((unsigned char) c) || c == '_' || c == ':')) return false;
        return true;
    };
    std::set<std::string> typed, helped, closed, series;
    std::string cur;
    size_t i = 0;
    int ln = 0;
    while (i < t.size()) {
        size_t e = t.find('\n', i);
        if (e == std::string::npos) return "no newline at the end";
        const std::string l = t.substr(i, e - i);
        i = e + 1; ++ln;
        const std::string at = "line " + std::to_string(ln) + ": ";
        if (l.empty()) continue;
        if (l[0] == '#') {
            if (l.rfind("# HELP ", 0) != 0 && l.rfind("# TYPE ", 0) != 0) continue;   // a comment
            const bool type = l[2] == 'T';
            const size_t sp = l.find(' ', 7);
            const std::string n = l.substr(7, sp == std::string::npos ? std::string::npos : sp - 7);
            if (!name_ok(n)) return at + "HELP/TYPE takes a bare metric name, not '" + n + "'";
            if (type) {
                const std::string ty = sp == std::string::npos ? "" : l.substr(sp + 1);
                if (ty != "gauge" && ty != "counter" && ty != "untyped" && ty != "summary" && ty != "histogram") return at + "bad type '" + ty + "'";
                if (!typed.insert(n).second) return at + "a second TYPE for " + n;
                if (series.count(n) || closed.count(n)) return at + "TYPE for " + n + " after its samples";
            } else if (!helped.insert(n).second) return at + "a second HELP for " + n;
            if (n != cur) { if (!cur.empty()) closed.insert(cur); if (closed.count(n)) return at + n + " again after another family"; cur = n; }
            continue;
        }
        size_t k = 0;
        while (k < l.size() && l[k] != '{' && l[k] != ' ') ++k;
        const std::string n = l.substr(0, k);
        if (!name_ok(n)) return at + "bad metric name '" + n + "'";
        std::string key = n;
        if (k < l.size() && l[k] == '{') {
            const size_t c = l.find('}', k);
            if (c == std::string::npos) return at + "no closing }";
            const std::string lab = l.substr(k + 1, c - k - 1);
            size_t j = 0;
            while (j < lab.size()) {   // name="value" pairs
                size_t q = lab.find('=', j);
                if (q == std::string::npos || q + 1 >= lab.size() || lab[q + 1] != '"') return at + "bad label in {" + lab + "}";
                const std::string ln2 = lab.substr(j, q - j);
                if (!name_ok(ln2) || ln2.find(':') != std::string::npos) return at + "bad label name '" + ln2 + "'";
                size_t z = q + 2;
                while (z < lab.size() && lab[z] != '"') z += lab[z] == '\\' ? 2 : 1;
                if (z >= lab.size()) return at + "unterminated label value";
                j = z + 1;
                if (j < lab.size()) { if (lab[j] != ',') return at + "labels not comma-separated"; ++j; }
            }
            key += "{" + lab + "}";
            k = c + 1;
        }
        if (k >= l.size() || l[k] != ' ') return at + "no value";
        char * end = nullptr;
        const std::string v = l.substr(k + 1);
        strtod(v.c_str(), &end);
        if (v.empty() || (*end && *end != ' ')) return at + "bad value '" + v + "'";
        if (n != cur) { if (!cur.empty()) closed.insert(cur); if (closed.count(n)) return at + n + " samples split by another family"; cur = n; }
        if (!series.insert(key).second) return at + "series twice: " + key;
    }
    return "";
}
static double prom_value(const std::string & t, const std::string & series) {   // -1e30: not there
    const std::string k = "\n" + series + " ";
    const size_t p = ("\n" + t).find(k);
    return p == std::string::npos ? -1e30 : atof(t.c_str() + p - 1 + k.size());
}

#include "../src/models/flint/flint_spec.h"

#include "g9-strict-test.h"
#include "g9-prompt-cache-test.h"
#include "g9-responses-stream-test.h"

int main() {
    test_response_state();
    CHECK(true, "Responses session state and history");
    test_strict_functions();
    // wrong requests name the field (2.2.6 sent the JSON library's "[json.exception.type_error.302] type must be number")
    CHECK(g9api::wrong_field(json{{"temperature", "hot"}}) == "temperature must be a number" && g9api::wrong_field(json{{"max_tokens", "ten"}}) == "max_tokens must be a number", "a wrong field is named");
    CHECK(g9api::wrong_field(json{{"stream", 1}}) == "stream must be true or false" && !g9api::wrong_field(json::array()).empty(), "stream and the body itself");
    CHECK(g9api::wrong_field(json{{"temperature", 0.5}, {"top_p", nullptr}, {"stream", false}}).empty(), "right fields and null pass");
    CHECK(throws([] { g9api::chat_messages(json::object()); }) && throws([] { g9api::chat_messages(json{{"messages", json::array()}}); }) &&
          throws([] { g9api::chat_messages(json{{"messages", "hi"}}); }), "messages: missing, empty, not a list");
    CHECK(g9api::plain_error("bad json: [json.exception.parse_error.101] parse error at line 1") == "bad json: parse error at line 1" && g9api::plain_error("x] y") == "x] y", "no library prefix in an error");
    cache_checks();
    responses_stream_checks();
    g9fim::test([](bool ok, const char * label) { CHECK(ok, label); });
    g9gemini::test([](bool ok, const char * label) { CHECK(ok, label); });
    // Flint's copied drafts: latest match wins ties, longest takes precedence.
    {
        g9::FlintSpec f;
        int32_t drafts[8] = {};
        const int32_t history[] = {7,1,2,3,4,5,8,1,2,3,9,7,1,2,3};
        CHECK(f.find(history, 15, drafts) == 0, "Flint disabled");
        f.dmax = 7;
        CHECK(f.find(history, 15, drafts) == 7 && drafts[0] == 4 && drafts[6] == 9, "Flint longest match");
        CHECK(f.find(history+1, 14, drafts) == 5 && drafts[0] == 9 && drafts[4] == 3, "Flint latest matching suffix");
        CHECK(f.find(history, 3, drafts) == 0, "Flint short input");
        const int32_t picture[] = {1,2,3,4,-9,-8,5,1,2,3};   // negative: a picture's rows, which are no tokens
        CHECK(f.find(picture, 10, drafts) == 1 && drafts[0] == 4, "Flint drafts end before a picture");
        f.mn = INT32_MAX;
        CHECK(f.find(history, 15, drafts) == 0, "Flint unreachable match threshold");
        f.mn = 3;
        f.fixed = true;
        CHECK(f.choose(history, 3) == 3, "Flint fixed depth");
        f.tok(7); f.tok(99);
        CHECK(f.sn == 0 && f.ok > 0 && f.ok < f.tri, "Flint mismatch clears pending offer");
        f.begin();
        CHECK(f.sn == 0 && f.si == 0 && f.ok == 0 && f.tri == 0, "Flint fresh reply");
    }
    // ---- Ollama /api/chat
    {
        json b = json::parse(R"({"model":"x","messages":[{"role":"system","content":"be brief"},
            {"role":"user","content":"look","images":["QUJD"]},
            {"role":"assistant","content":"","thinking":"hmm","tool_calls":[{"function":{"name":"f","arguments":{"a":1}}}]},
            {"role":"tool","content":"42","tool_name":"f"}],
            "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
            "options":{"temperature":0,"top_k":5,"num_predict":77,"stop":"END","seed":3},"format":"json","think":false})");
        json o = g9api::ollama_chat_to_oai(b);
        CHECK(o["stream"] == true, "ollama.chat stream defaults to true");
        CHECK(o["messages"].size() == 4, "ollama.chat four messages");
        CHECK(o["messages"][1]["content"].is_array() && o["messages"][1]["content"][1]["image_url"]["url"] == "data:image/*;base64,QUJD", "ollama.chat image -> data URL part");
        CHECK(o["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{\"a\":1}", "ollama.chat tool call arguments object -> JSON string");
        CHECK(o["messages"][2]["reasoning_content"] == "hmm", "ollama.chat thinking -> reasoning_content");
        CHECK(o["messages"][3]["role"] == "tool" && o["messages"][3]["name"] == "f", "ollama.chat tool result with tool_name");
        CHECK(o["temperature"] == 0 && o["top_k"] == 5 && o["max_tokens"] == 77 && o["seed"] == 3, "ollama.chat options -> sampler");
        CHECK(o["stop"] == json::array({"END"}), "ollama.chat stop string -> list");
        CHECK(o["response_format"]["type"] == "json_object", "ollama.chat format json -> json_object");
        CHECK(o["enable_thinking"] == false, "ollama.chat think false");
        CHECK(o["tools"].size() == 1, "ollama.chat tools passed through");
    }
    {
        json o = g9api::ollama_chat_to_oai(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"stream":false,
            "options":{"num_predict":-1},"format":{"type":"object","properties":{"a":{"type":"integer"}}},"think":"high"})"));
        CHECK(o["stream"] == false && !o.contains("max_tokens"), "ollama.chat stream false, num_predict -1 = server limit");
        CHECK(o["response_format"]["type"] == "json_schema" && o["response_format"]["json_schema"]["schema"]["properties"]["a"]["type"] == "integer", "ollama.chat format schema -> json_schema");
        CHECK(o["enable_thinking"] == true && o["reasoning_effort"] == "high", "ollama.chat think high");
    }
    CHECK(throws([] { g9api::ollama_chat_to_oai(json::parse(R"({"messages":[{"role":"robot","content":"x"}]})")); }), "ollama.chat bad role refused");
    CHECK(throws([] { g9api::ollama_chat_to_oai(json::parse(R"({"model":"x"})")); }), "ollama.chat no messages refused");
    CHECK(throws([] { g9api::ollama_chat_to_oai(json::parse(R"({"messages":[],"format":"xml"})")); }), "ollama.chat bad format refused");
    CHECK(throws([] { g9api::ollama_chat_to_oai(json::parse(R"({"messages":[],"think":"max"})")); }), "ollama.chat bad think refused");
    // ---- Ollama /api/generate
    {
        json o = g9api::ollama_generate_to_oai(json::parse(R"({"model":"x","prompt":"why","system":"sys","images":["QQ=="],"stream":false})"));
        CHECK(o["messages"].size() == 2 && o["messages"][0]["role"] == "system" && o["messages"][1]["content"][0]["text"] == "why", "ollama.generate system + user with image");
        CHECK(throws([] { g9api::ollama_generate_to_oai(json::parse(R"({"prompt":"a","suffix":"b"})")); }), "ollama chat converter keeps FIM off the chat path");
    }
    {
        json tc = json::parse(R"([{"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"x\":[1,2]}"}}])");
        json t = g9api::ollama_tool_calls(tc);
        CHECK(t[0]["function"]["arguments"]["x"][1] == 2 && t[0]["function"]["name"] == "f", "ollama.tool_calls arguments string -> object");
        CHECK(throws([] { g9api::ollama_tool_calls(json::parse(R"([{"function":{"name":"f","arguments":"{\"x\":"}}])")); }), "ollama.tool_calls cut-off arguments throw");
    }
    // ---- Anthropic /v1/messages
    {
        json b = json::parse(R"({"model":"x","max_tokens":100,"system":[{"type":"text","text":"sys"}],
            "messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"QUJD"}}]},
                        {"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"s"},{"type":"text","text":"ok"},
                                                       {"type":"tool_use","id":"toolu_1","name":"get","input":{"k":"v"}}]},
                        {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"res"}]},{"type":"text","text":"and?"}]}],
            "tools":[{"name":"get","description":"d","input_schema":{"type":"object"}},{"name":"other","input_schema":{"type":"object"}}],
            "tool_choice":{"type":"tool","name":"get"},"stop_sequences":["###"],"temperature":0.2,"stream":true,"thinking":{"type":"disabled"}})");
        json o = g9api::anthropic_to_oai(b);
        const json & m = o["messages"];
        CHECK(m.size() == 5, "anth.messages five OpenAI messages (system, user, assistant, tool, user)");
        CHECK(m[0]["role"] == "system" && m[0]["content"] == "sys", "anth.system blocks -> system message");
        CHECK(m[1]["content"][1]["image_url"]["url"] == "data:image/png;base64,QUJD", "anth.image -> data URL");
        CHECK(m[2]["reasoning_content"] == "t" && m[2]["content"] == "ok" && m[2]["tool_calls"][0]["function"]["arguments"] == "{\"k\":\"v\"}", "anth.assistant thinking, text, tool_use");
        CHECK(m[3]["role"] == "tool" && m[3]["tool_call_id"] == "toolu_1" && m[3]["content"] == "res", "anth.tool_result -> tool message first");
        CHECK(m[4]["role"] == "user" && m[4]["content"] == "and?", "anth.user text after the tool result");
        CHECK(o["tools"].size() == 1 && o["tools"][0]["function"]["name"] == "get" && o["tool_choice"] == "required", "anth.tool_choice tool -> only that tool, required");
        CHECK(o["stop"] == json::array({"###"}) && o["max_tokens"] == 100 && o["temperature"] == 0.2 && o["stream"] == true, "anth.stop_sequences, max_tokens, temperature, stream");
        CHECK(o["enable_thinking"] == false, "anth.thinking disabled");
    }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"messages":[{"role":"user","content":"x"}]})")); }), "anth.max_tokens required");
    { json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"seed":7})")); CHECK(o.contains("seed") && o["seed"] == 7, "anth.seed passed on"); }
    { json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"seed":null})")); CHECK(!o.contains("seed"), "anth.seed null ignored"); }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"seed":"7"})")); }), "anth.seed not a number refused");
    CHECK(!throws([] { g9api::anthropic_to_oai(json::parse(R"({"messages":[{"role":"user","content":"x"}]})"), false); }), "anth.count_tokens needs no max_tokens");
    { json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"system","content":"x"},{"role":"user","content":"y"}]})")); CHECK(o["messages"][0]["role"] == "system" && o["messages"][0]["content"] == "x", "anth.system role in messages accepted"); }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"http://x"}}]}]})")); }), "anth.image url refused");
    { json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"tools":[{"type":"web_search_20250305","name":"web_search"}]})")); CHECK(!o.contains("tools"), "anth.server tool skipped"); }
    { bool bad = false; try { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"tools":[{"name":"x"}]})")); } catch (const std::exception &) { bad = true; } CHECK(bad, "anth.custom tool without input_schema refused"); }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"tool_choice":{"type":"tool","name":"nope"}})")); }), "anth.tool_choice unknown tool refused");
    {   // ToolSearch results: tool_reference blocks (and images / other text-bearing blocks) inside a tool_result become text
        json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[
            {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"ToolSearch","input":{"query":"x"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"found"},
                {"type":"tool_reference","tool_name":"Read"},{"type":"tool_reference","tool_name":"Grep"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}},{"type":"search_result","text":"sr"}]}]}]})"));
        CHECK(o["messages"][1]["role"] == "tool" &&
              o["messages"][1]["content"] == "found\nLoaded tool: Read\nLoaded tool: Grep\n[image omitted: images are not supported in tool results]\nsr",
              "anth.tool_result tool_reference / image / text-bearing blocks -> text");
    }
    {   // tool_reference in a top-level user message becomes text too; unknown block types are still refused
        json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"tool_reference","tool_name":"Read"}]}]})"));
        CHECK(o["messages"][0]["role"] == "user" && o["messages"][0]["content"] == "Loaded tool: Read", "anth.tool_reference in user message -> text");
    }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"unknown_block"}]}]})")); }),
          "anth.unknown user block refused");
    {   // effort: output_config.effort, else reasoning_effort; explicit thinking: disabled always keeps thinking off
        json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"output_config":{"effort":"off"},"reasoning_effort":"high","thinking":{"type":"enabled","budget_tokens":1024}})"));
        CHECK(o["reasoning_effort"] == "off" && !o.contains("enable_thinking"), "anth.output_config.effort wins over reasoning_effort and thinking enabled");
        o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"output_config":{"effort":"high"},"thinking":{"type":"disabled"}})"));
        CHECK(o["enable_thinking"] == false && !o.contains("reasoning_effort"), "anth.thinking disabled wins over output_config.effort");
        o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"reasoning_effort":"xhigh"})"));
        CHECK(o["reasoning_effort"] == "xhigh", "anth.top-level reasoning_effort");
        o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"adaptive"}})"));
        CHECK(!o.contains("reasoning_effort") && o["enable_thinking"] == true, "anth.thinking adaptive without effort");
        o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":4096,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"enabled","budget_tokens":1024}})"));
        CHECK(o.at("reasoning_budget_tokens") == 1024, "anth.thinking explicit budget");
    }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"output_config":"high"})")); }), "anth.output_config not an object refused");
    {
        json c = g9api::anth_content(json::parse(R"({"reasoning_content":"r","content":"c","tool_calls":[{"id":"i","function":{"name":"n","arguments":"{\"a\":1}"}}]})"));
        CHECK(c.size() == 3 && c[0]["type"] == "thinking" && c[1]["text"] == "c" && c[2]["input"]["a"] == 1 && c[2]["id"] == "i", "anth.content blocks from a reply");
        CHECK(g9api::anth_stop_reason(true, "stop", "") == "tool_use" && g9api::anth_stop_reason(false, "length", "") == "max_tokens" &&
              g9api::anth_stop_reason(false, "stop", "###") == "stop_sequence" && g9api::anth_stop_reason(false, "stop", "") == "end_turn", "anth.stop_reason");
    }
    {   // streamed events: thinking, text, two tool calls -> blocks 0..3, each started, its deltas, stopped
        std::vector<std::pair<std::string, json>> ev;
        g9api::AnthBlocks bl;
        bl.send = [&](const char * e, const json & d) { ev.push_back({e, d}); return true; };
        bl.new_id = [] { return std::string("toolu_x"); };
        common_chat_msg_diff d;
        d.reasoning_content_delta = "th"; bl.feed(d); bl.feed(d);
        d = {}; d.content_delta = "hello"; bl.feed(d);
        d = {}; d.tool_call_index = 0; d.tool_call_delta.name = "f"; d.tool_call_delta.arguments = "{\"a\""; bl.feed(d);
        d = {}; d.tool_call_index = 0; d.tool_call_delta.arguments = ":1}"; bl.feed(d);
        d = {}; d.tool_call_index = 1; d.tool_call_delta.name = "g"; d.tool_call_delta.arguments = "{}"; bl.feed(d);
        bl.close();
        int starts = 0, stops = 0;
        for (auto & e : ev) { starts += e.first == "content_block_start"; stops += e.first == "content_block_stop"; }
        CHECK(starts == 4 && stops == 4 && bl.any_tool, "anth.stream four blocks, each started and stopped");
        CHECK(ev[0].second["content_block"]["type"] == "thinking" && ev[1].second["delta"]["type"] == "thinking_delta" && ev[2].second["delta"]["thinking"] == "th",
              "anth.stream thinking block and deltas");
        bool ok = false;
        std::string args;
        for (auto & e : ev) {
            if (e.first == "content_block_start" && e.second["content_block"]["type"] == "tool_use" && e.second["index"] == 2)
                ok = e.second["content_block"]["name"] == "f" && e.second["content_block"]["id"] == "toolu_x";
            if (e.first == "content_block_delta" && e.second["index"] == 2) args += e.second["delta"]["partial_json"].get<std::string>();
        }
        CHECK(ok && args == "{\"a\":1}", "anth.stream tool_use block with its input_json_delta pieces");
        int last_idx = -1;
        bool in_order = true;
        for (auto & e : ev) if (e.first == "content_block_start") { in_order = in_order && e.second["index"] == last_idx + 1; last_idx = e.second["index"]; }
        CHECK(in_order && last_idx == 3, "anth.stream block indexes 0..3 in order");
    }
    for (const char * bad : {
        R"({"input":"x","tools":[{"type":"custom","name":"a__b"},{"type":"namespace","name":"a","tools":[{"type":"function","name":"b"}]}]})",
        R"({"input":"x","tools":[{"type":"function","name":"x"}],"tool_choice":{"type":"custom","name":"x"}})",
        R"({"input":"x","tools":[{"type":"function","name":"a__b"}],"tool_choice":{"type":"function","namespace":"a","name":"b"}})"})
        CHECK(throws([&] { g9api::responses_to_oai(json::parse(bad)); }), "resp.reject ambiguous tool identity");
    for (const char * bad : {"{}", "[]", R"({"input":7})", R"({"input":"x","extra":1})"}) {
        g9api::RespItems x;
        x.new_id = [](const char * pre) { return std::string(pre) + "1"; };
        x.names["note"]["custom"] = true;
        bool done = false;
        x.send = [&](const char * type, const json &) { done |= std::string(type).find(".done") != std::string::npos; return true; };
        common_chat_msg_diff d;
        d.tool_call_index = 0;
        d.tool_call_delta.name = "note";
        d.tool_call_delta.arguments = bad;
        x.feed(d); x.close();
        CHECK(!done && x.output.at(0).at("status") == "incomplete", "resp.malformed custom input never completed");
    }
#include "g9-parallel-test.inc"
    // ---- OpenAI /v1/responses
    {
        json b = json::parse(R"({"model":"x","instructions":"sys","store":true,"include":["reasoning.encrypted_content"],"input":[
            {"type":"message","role":"developer","content":[{"type":"input_text","text":"dev"}]},
            {"role":"user","content":[{"type":"input_text","text":"look"},{"type":"input_image","image_url":"data:image/png;base64,QUJD"}]},
            {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"think"}],"encrypted_content":null},
            {"type":"message","role":"assistant","id":"msg_1","status":"completed","content":[{"type":"output_text","text":"ok","annotations":[]}]},
            {"type":"function_call","id":"fc_1","call_id":"call_1","name":"get","arguments":"{\"k\":\"v\"}"},
            {"type":"function_call","call_id":"call_2","namespace":"mcp__a","name":"list","arguments":""},
            {"type":"custom_tool_call","call_id":"call_3","name":"apply_patch","input":"*** Begin Patch"},
            {"type":"function_call_output","call_id":"call_1","output":"res"},
            {"type":"function_call_output","call_id":"call_2","output":[{"type":"input_text","text":"a"},{"type":"input_image","image_url":"data:image/png;base64,QQ=="},{"type":"input_text","text":"b"}]},
            {"type":"custom_tool_call_output","call_id":"call_3","output":"Done"},
            {"type":"message","role":"developer","content":"later"},
            {"role":"user","content":"and?"}],
            "tools":[{"type":"function","name":"get","description":"d","strict":false,"parameters":{"type":"object","properties":{"k":{"type":"string"}}}},
                     {"type":"web_search","external_web_access":false},
                     {"type":"custom","name":"apply_patch","description":"Patch files","format":{"type":"grammar","syntax":"lark","definition":"start: x"}},
                     {"type":"namespace","name":"mcp__a","description":"A","tools":[{"type":"function","name":"list","description":"l","parameters":{"type":"object"}}]}],
            "tool_choice":"auto","parallel_tool_calls":false,"max_output_tokens":100,"temperature":0.2,"top_p":0.9,"stream":true,
            "reasoning":{"effort":"low","summary":"auto"},"text":{"verbosity":"low","format":{"type":"json_schema","name":"n","strict":true,"schema":{"type":"object"}}}})");
        json names;
        json o = g9api::responses_to_oai(b, &names);
        const json & m = o["messages"];
        CHECK(m.size() == 8, "resp.input eight OpenAI messages (system, user, assistant, three tool, system, user)");
        CHECK(m[0]["role"] == "system" && m[0]["content"] == "sys\n\ndev", "resp.instructions and a leading developer message -> one system message");
        CHECK(m[1]["content"][0]["text"] == "look" && m[1]["content"][1]["image_url"]["url"] == "data:image/png;base64,QUJD", "resp.input_text / input_image -> text and image_url parts");
        CHECK(m[2]["role"] == "assistant" && m[2]["reasoning_content"] == "think" && m[2]["content"] == "ok" && m[2]["tool_calls"].size() == 3,
              "resp.adjacent reasoning, message and calls -> one assistant turn");
        CHECK(m[2]["tool_calls"][0]["id"] == "call_1" && m[2]["tool_calls"][0]["function"]["name"] == "get" && m[2]["tool_calls"][0]["function"]["arguments"] == "{\"k\":\"v\"}",
              "resp.function_call -> tool call with its call_id");
        CHECK(m[2]["tool_calls"][1]["function"]["name"] == "mcp__a__list" && m[2]["tool_calls"][1]["function"]["arguments"] == "{}", "resp.namespace call -> namespace__name, empty arguments -> {}");
        CHECK(m[2]["tool_calls"][2]["function"]["name"] == "apply_patch" && m[2]["tool_calls"][2]["function"]["arguments"] == "{\"input\":\"*** Begin Patch\"}", "resp.custom_tool_call -> arguments {input}");
        CHECK(m[3]["role"] == "tool" && m[3]["tool_call_id"] == "call_1" && m[3]["content"] == "res", "resp.function_call_output string -> tool message");
        CHECK(m[4]["content"] == "a\n[image omitted: images are not supported in tool results]\nb" && m[5]["tool_call_id"] == "call_3" && m[5]["content"] == "Done", "resp.function_call_output list, custom_tool_call_output");
        CHECK(m[6]["role"] == "system" && m[6]["content"] == "later" && m[7]["content"] == "and?", "resp.late developer directive retains its position and system authority");
        const json & t = o["tools"];
        CHECK(t.size() == 3 && t[0]["type"] == "function" && t[0]["function"]["name"] == "get" && t[0]["function"]["parameters"]["properties"]["k"]["type"] == "string" && t[0]["function"]["description"] == "d",
              "resp.flat function tool -> chat tool, hosted tool skipped");
        CHECK(t[1]["function"]["name"] == "apply_patch" && t[1]["function"]["parameters"]["required"][0] == "input" && t[1]["function"]["description"] == "Patch files\n\nThe input must follow this lark grammar:\nstart: x",
              "resp.custom tool -> function with one string argument, its grammar in the description");
        CHECK(t[2]["function"]["name"] == "mcp__a__list" && names["mcp__a__list"]["namespace"] == "mcp__a" && names["mcp__a__list"]["name"] == "list" && names["apply_patch"]["custom"] == true && !names.contains("get"),
              "resp.namespace tool flattened, names say what is custom or namespaced");
        CHECK(g9api::resp_tool_name("", "f") == "f" && g9api::resp_tool_name("mcp__a__", "list") == "mcp__a__list" && g9api::resp_tool_name("mcp__apps", "_run") == "mcp__apps_run",
              "resp.namespace + name: no second separator where one is there");
        CHECK(o["tool_choice"] == "auto" && o["parallel_tool_calls"] == false && o["max_tokens"] == 100 && o["temperature"] == 0.2 && o["top_p"] == 0.9 && o["stream"] == true,
              "resp.tool_choice, parallel_tool_calls, max_output_tokens, temperature, top_p, stream");
        CHECK(o["reasoning_effort"] == "low" && o["response_format"]["type"] == "json_schema" && o["response_format"]["json_schema"]["schema"]["type"] == "object" && g9api::response_schema(o["response_format"])["type"] == "object",
              "resp.reasoning.effort, text.format json_schema -> response_format");
        CHECK(!o.contains("store") && !o.contains("include") && !o.contains("instructions") && !o.contains("input"), "resp.only chat fields go on");
        json r = g9api::resp_object(b, "resp_1", "alias");
        CHECK(r["id"] == "resp_1" && r["object"] == "response" && r["status"] == "in_progress" && r["store"] == false && r["model"] == "alias" && r["output"].empty() && r["usage"].is_null() &&
              r["instructions"] == "sys" && r["max_output_tokens"] == 100 && r["tools"].size() == 4 && r["text"]["format"]["name"] == "n" && r["reasoning"]["effort"] == "low" && r["parallel_tool_calls"] == false,
              "resp.object echoes the request, store false");
    }
    {
        json o = g9api::responses_to_oai(json::parse(R"({"input":"hi","stream":null,"previous_response_id":null,"text":{"format":{"type":"text"}},"reasoning":{"effort":null},"background":false})"));
        CHECK(o["messages"].size() == 1 && o["messages"][0]["role"] == "user" && o["messages"][0]["content"] == "hi" && !o.contains("stream") && !o.contains("response_format") && !o.contains("reasoning_effort") &&
              !o.contains("tools") && o["max_tokens"] == (1 << 30) && !o.contains("parallel_tool_calls"), "resp.string input, nulls and defaults add nothing, no max_output_tokens: the context is the limit");
        o = g9api::responses_to_oai(json::parse(R"({"input":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_text","text":"b"}]},
            {"type":"reasoning","summary":[{"type":"summary_text","text":"sum"}],"encrypted_content":"gAAA"},{"type":"reasoning","summary":[],"encrypted_content":"gAAA"},
            {"type":"message","role":"assistant","content":"x"},{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"no"}]}],
            "text":{"format":{"type":"json_object"}},"tool_choice":{"type":"custom","name":"p"},"reasoning":{"effort":0.5}})"));
        CHECK(o["messages"].size() == 3 && o["messages"][0]["content"] == "s" && o["messages"][1]["content"] == "a\nb", "resp.items without a type, text parts joined");
        CHECK(o["messages"][2]["reasoning_content"] == "sum" && o["messages"][2]["content"] == "xno", "resp.reasoning summary read when there is no content, assistant items joined");
        CHECK(o["response_format"]["type"] == "json_object" && o["tool_choice"]["function"]["name"] == "p" && o["reasoning_effort"] == 0.5, "resp.json_object, tool_choice naming a custom tool, numeric effort");
        o = g9api::responses_to_oai(json::parse(R"({"input":"x","tool_choice":{"type":"function","name":"f"},"tools":[{"type":"function","name":"f"},{"type":"tool_search","execution":"client"}]})"));
        CHECK(o["tool_choice"]["type"] == "function" && o["tool_choice"]["function"]["name"] == "f" && o["tools"].size() == 1 && o["tools"][0]["function"]["parameters"]["type"] == "object",
              "resp.tool_choice naming a function (the chat form), a tool without parameters");
        o = g9api::responses_to_oai(json::parse(R"({"input":"x","tools":[{"type":"web_search"},{"type":"file_search","vector_store_ids":[]}]})"));
        CHECK(!o.contains("tools"), "resp.hosted tools skipped");
        for (const char * big : {"2147483648", "1099511627776", "18446744073709551615"})
            CHECK(g9api::responses_to_oai(json::parse(std::string(R"({"input":"x","max_output_tokens":)") + big + "}"))["max_tokens"] == (1 << 30), (std::string("resp.max_output_tokens clamped: ") + big).c_str());
        CHECK(g9api::responses_to_oai(json::parse(R"({"input":"x","max_output_tokens":1073741824})"))["max_tokens"] == (1 << 30) && g9api::responses_to_oai(json::parse(R"({"input":"x","max_output_tokens":7})"))["max_tokens"] == 7,
              "resp.max_output_tokens up to the clamp passes as sent");
        o = g9api::responses_to_oai(json::parse(R"({"instructions":"sys","input":[]})"));
        CHECK(o["messages"].size() == 1 && o["messages"][0]["role"] == "system" && g9api::responses_to_oai(json::parse(R"({"input":[{"role":"developer","content":"d"}]})"))["messages"].size() == 1,
              "resp.instructions or a developer message alone are a conversation");
    }
    for (const char * bad : {R"({"model":"x"})", R"({"input":5})", R"({"input":"x","previous_response_id":"resp_1"})", R"({"input":"x","conversation":"conv_1"})",
                             R"({"input":"x","prompt":{"id":"pmpt_1"}})", R"({"input":"x","background":true})", R"({"input":[{"role":"robot","content":"x"}]})",
                             R"({"input":[{"type":"item_reference","id":"msg_1"}]})", R"({"input":[{"type":"web_search_call","id":"ws_1"}]})", R"({"input":["x"]})",
                             R"({"input":[{"role":"user","content":[{"type":"input_file","file_id":"f"}]}]})", R"({"input":[{"role":"user","content":[{"type":"input_image","file_id":"f"}]}]})",
                             R"({"input":[{"type":"function_call","name":"f","arguments":"{}"}]})", R"({"input":[{"type":"function_call_output","call_id":"c"}]})",
                             R"({"input":"x","tool_choice":{"type":"web_search"}})", R"({"input":"x","tool_choice":"any"})", R"({"input":"x","tool_choice":{"type":"allowed_tools","mode":"auto","tools":[]}})",
                             R"({"input":"x","tools":{}})", R"({"input":"x","tools":[{"type":"function"}]})", R"({"input":"x","text":{"format":{"type":"xml"}}})",
                             R"({"input":"x","text":{"format":{"type":"json_schema","name":"n"}}})", R"({"input":"x","max_output_tokens":0})", R"({"input":"x","max_output_tokens":-5})", R"({"input":[]})", R"({"input":[],"instructions":""})",
                             R"({"input":[{"type":"reasoning","summary":[]}]})", R"({"input":"x","temperature":"hot"})",
                             R"({"input":"x","reasoning":"high"})", R"([])"})
        CHECK(throws([&] { g9api::responses_to_oai(json::parse(bad)); }), (std::string("resp.refused: ") + bad).c_str());
    {   // streamed events: reasoning, text, a function call, a custom and a namespaced call -> items 0..4
        std::vector<std::pair<std::string, json>> ev;
        int ids = 0;
        g9api::RespItems it;
        it.send = [&](const char * e, const json & d) { ev.push_back({e, d}); return true; };
        it.new_id = [&](const char * pre) { return pre + std::to_string(++ids); };
        it.names = json::parse(R"({"apply_patch":{"custom":true},"mcp__a__list":{"namespace":"mcp__a","name":"list"}})");
        it.emit("response.created", json{{"response", json{{"id", "resp_1"}}}});
        common_chat_msg_diff d;
        d.reasoning_content_delta = "th"; it.feed(d); it.feed(d);
        d = {}; d.content_delta = "hel"; it.feed(d); d.content_delta = "lo"; it.feed(d);
        d = {}; d.tool_call_index = 0; d.tool_call_delta.name = "f"; d.tool_call_delta.id = "call_a"; d.tool_call_delta.arguments = "{\"a\""; it.feed(d);
        d = {}; d.tool_call_index = 0; d.tool_call_delta.arguments = ":1}"; it.feed(d);
        d = {}; d.tool_call_index = 1; d.tool_call_delta.name = "apply_patch"; d.tool_call_delta.arguments = "{\"input\":"; it.feed(d);
        d = {}; d.tool_call_index = 1; d.tool_call_delta.arguments = "\"*** Begin\\nPatch\"}"; it.feed(d);
        d = {}; d.tool_call_index = 2; d.tool_call_delta.name = "mcp__a__list"; it.feed(d);
        it.close();
        bool seq_ok = true, type_ok = true;
        std::string order;
        for (size_t i = 0; i < ev.size(); ++i) {
            seq_ok = seq_ok && ev[i].second["sequence_number"] == i;
            type_ok = type_ok && ev[i].second["type"] == ev[i].first;
            order += ev[i].first.substr(9) + " ";
        }
        CHECK(seq_ok && type_ok && it.seq == (int) ev.size(), "resp.stream sequence_number counts every event, type = the event name");
        CHECK(order == "created output_item.added content_part.added reasoning_text.delta reasoning_text.delta reasoning_text.done content_part.done output_item.done "
                       "output_item.added content_part.added output_text.delta output_text.delta output_text.done content_part.done output_item.done "
                       "output_item.added function_call_arguments.delta function_call_arguments.delta function_call_arguments.done output_item.done "
                       "output_item.added custom_tool_call_input.delta custom_tool_call_input.done output_item.done "
                       "output_item.added function_call_arguments.done output_item.done ", ("resp.stream event order: " + order).c_str());
        const json & out = it.output;
        CHECK(out.size() == 5 && out[0]["type"] == "reasoning" && out[0]["content"][0]["type"] == "reasoning_text" && out[0]["content"][0]["text"] == "thth" && out[0]["summary"].empty() && out[0]["status"] == "completed",
              "resp.stream reasoning item carries its text");
        CHECK(out[1]["type"] == "message" && out[1]["role"] == "assistant" && out[1]["content"][0]["type"] == "output_text" && out[1]["content"][0]["text"] == "hello" && out[1]["content"][0]["annotations"].empty(),
              "resp.stream message item");
        CHECK(out[2]["type"] == "function_call" && out[2]["call_id"] == "call_a" && out[2]["name"] == "f" && out[2]["arguments"] == "{\"a\":1}" && out[2]["status"] == "completed", "resp.stream function_call item");
        CHECK(out[3]["type"] == "custom_tool_call" && out[3]["name"] == "apply_patch" && out[3]["input"] == "*** Begin\nPatch" && !out[3].contains("arguments") && out[3]["call_id"].get<std::string>().rfind("call_", 0) == 0,
              "resp.stream custom tool: the input argument is the call's input, an id made for a call without one");
        CHECK(out[4]["type"] == "function_call" && out[4]["namespace"] == "mcp__a" && out[4]["name"] == "list" && out[4]["arguments"] == "{}", "resp.stream namespaced call split again, no arguments -> {}");
        bool ids_ok = true, idx_ok = true;
        int added = 0;
        std::string args, text;
        for (auto & e : ev) {
            const json & x = e.second;
            if (e.first == "response.output_item.added") { idx_ok = idx_ok && x["output_index"] == added++ && x["item"]["status"] == "in_progress"; continue; }
            if (e.first == "response.output_item.done") { ids_ok = ids_ok && x["item"] == out[x["output_index"].get<size_t>()]; continue; }
            if (!x.contains("item_id")) continue;
            ids_ok = ids_ok && x["item_id"] == out[x["output_index"].get<size_t>()]["id"];
            idx_ok = idx_ok && x.contains("content_index") == (x["output_index"] < 2);
            if (e.first == "response.function_call_arguments.delta" && x["output_index"] == 2) args += x["delta"].get<std::string>();
            if (e.first == "response.output_text.delta") text += x["delta"].get<std::string>();
        }
        CHECK(ids_ok && idx_ok && added == 5, "resp.stream item ids and output indexes match, done items equal the output");
        CHECK(args == "{\"a\":1}" && text == "hello" && ev[12].second["text"] == "hello" && ev[13].second["part"]["text"] == "hello" && ev[18].second["arguments"] == "{\"a\":1}" && ev[18].second["name"] == "f" &&
              ev[21].second["delta"] == "*** Begin\nPatch" && ev[22].second["input"] == "*** Begin\nPatch", "resp.stream deltas spell the done events' text");
        // the same reply, whole: the same items (but for their ids), and sent back as input it is the assistant turn it was
        const json mj = json::parse(R"({"role":"assistant","reasoning_content":"thth","content":"hello","tool_calls":[{"id":"call_a","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},
            {"id":"call_b","type":"function","function":{"name":"apply_patch","arguments":"{\"input\":\"*** Begin\\nPatch\"}"}},{"id":"call_c","type":"function","function":{"name":"mcp__a__list","arguments":"{}"}}]})");
        g9api::RespItems w;
        w.new_id = it.new_id;
        w.names = it.names;
        w.whole(mj);
        w.close();
        bool same = w.output.size() == out.size();
        for (size_t i = 0; same && i < out.size(); ++i) {
            json a = out[i], b = w.output[i];
            a.erase("id"); b.erase("id"); a.erase("call_id"); b.erase("call_id");
            same = a == b;
        }
        CHECK(same && w.seq > 0, "resp.whole reply -> the items a stream builds");
        json in = json::array({json{{"role", "user"}, {"content", "q"}}});
        for (auto & x : w.output) in.push_back(x);
        const json back = g9api::responses_to_oai(json{{"input", in}})["messages"];
        CHECK(back.size() == 2 && back[1].size() == mj.size() && back[1]["role"] == "assistant" && back[1]["reasoning_content"] == mj["reasoning_content"] && back[1]["content"] == mj["content"] &&
              back[1]["tool_calls"] == mj["tool_calls"], "resp.round trip: the output items sent back are the assistant turn the model wrote");
    }
    {   // a reply cut by the token limit, a call that cannot be read: no done events for a call that is not whole
        std::vector<std::string> ev;
        g9api::RespItems it;
        it.send = [&](const char * e, const json &) { ev.push_back(e); return true; };
        it.new_id = [](const char * pre) { return std::string(pre) + "x"; };
        common_chat_msg_diff d;
        d.content_delta = "par"; it.feed(d);
        it.close(false);
        CHECK(it.output[0]["status"] == "incomplete" && it.output[0]["content"][0]["text"] == "par" && ev.back() == "response.output_item.done", "resp.cut message: done as incomplete");
        d = {}; d.tool_call_index = 0; d.tool_call_delta.name = "f"; d.tool_call_delta.arguments = "{\"a\":"; it.feed(d);
        d = {}; d.tool_call_index = 1; d.tool_call_delta.name = "g"; d.tool_call_delta.arguments = "{}"; it.feed(d);
        CHECK(it.output[1]["status"] == "incomplete" && it.output[1]["arguments"] == "{\"a\":" && ev[ev.size() - 3] == "response.function_call_arguments.delta" && ev[ev.size() - 2] == "response.output_item.added",
              "resp.call with unreadable arguments: incomplete, never done");
        const size_t n_ev = ev.size();
        it.close(false);
        CHECK(it.output[2]["status"] == "incomplete" && ev.size() == n_ev && it.any_tool && it.cur.empty(), "resp.cut call: incomplete, never done");
        it.send = [](const char *, const json &) { return false; };
        d = {}; d.content_delta = "x";
        CHECK(!it.feed(d), "resp.stream stops when the client is gone");
        json r = g9api::resp_object(json::object(), "resp_2", "m");
        CHECK(r["tool_choice"] == "auto" && r["tools"].empty() && r["text"]["format"]["type"] == "text" && r["metadata"].empty() && r["temperature"].is_null() && r["store"] == false, "resp.object defaults");
        const json u = {{"input_tokens", 3}};
        json c = g9api::resp_done(r, it.output, "completed", u), i = g9api::resp_done(r, it.output, "incomplete", u), f = g9api::resp_done(r, it.output, "failed", nullptr, "boom");
        CHECK(c["status"] == "completed" && c["completed_at"].is_number() && c["usage"] == u && c["output"] == it.output && c["error"].is_null() && c["incomplete_details"].is_null(), "resp.done completed");
        CHECK(i["status"] == "incomplete" && i["incomplete_details"]["reason"] == "max_output_tokens" && !i.contains("completed_at"), "resp.done incomplete: max_output_tokens");
        CHECK(f["status"] == "failed" && f["error"]["code"] == "server_error" && f["error"]["message"] == "boom" && f["usage"].is_null() && f["id"] == "resp_2", "resp.done failed carries the error");
    }
    // ---- response_format
    {
        CHECK(g9api::response_schema(json()).is_null() && g9api::response_schema(json{{"type", "text"}}).is_null(), "response_format none / text");
        CHECK((g9api::response_schema(json{{"type", "json_object"}}) == json{{"type", "object"}}), "response_format json_object -> any object");
        json s = g9api::response_schema(json::parse(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}})"));
        CHECK(s["required"][0] == "n", "response_format json_schema -> its schema");
        const std::string gm = json_schema_to_grammar(common_json::parse(s.dump()));
        CHECK(gm.find("root") != std::string::npos, "response_format schema -> a grammar with a root rule");
        CHECK(throws([] { g9api::response_schema(json{{"type", "xml"}}); }), "response_format bad type refused");
    }
    {   // tool_choice required: the tool-call grammar's optional calls made mandatory
        const std::string g = "root ::= tool-call-root\ntool-call-root ::= tool-call?\ntool-call ::= \"<tool_call>\"\n";
        CHECK(g9api::grammar_calls_required(g) == "root ::= tool-call-root\ntool-call-root ::= tool-call\ntool-call ::= \"<tool_call>\"\n", "required: tool-call? -> tool-call");
        CHECK(g9api::grammar_calls_required("tool-call-root ::= tool-call*") == "tool-call-root ::= tool-call+", "required: tool-call* -> tool-call+ (first line, no newline)");
        CHECK(g9api::grammar_calls_required("root ::= x\n").empty(), "required: no tool-call-root rule -> empty");
        CHECK(g9api::grammar_calls_required("tool-call-root ::= tool-call+\n").empty(), "required: an already mandatory rule -> empty");
        CHECK(g9api::grammar_prefix("a-1 ::= \"b \\\" c\" [d\\]e] f{1,2} | (g h)* # i\nh ::= [0-9]+", "x-") ==
              "x-a-1 ::= \"b \\\" c\" [d\\]e] x-f{1,2} | (x-g x-h)* # i\nx-h ::= [0-9]+", "prefix: rule names only");
        CHECK(g9api::grammar_calls_or_answer("root ::= c", "root ::= \"{\"") == "root ::= calls-root | answer-root\ncalls-root ::= calls-c\nanswer-root ::= \"{\"", "calls or answer");
    }
    {   // /metrics prompt-read gauges (g9-server-gauge.h): a state a slot, valid Prometheus text
        using g9gauge::Prefill;
        auto txt = [](Prefill & g, int n) { std::string o; g.text(o, n); return o; };
        Prefill g;
        std::string o = txt(g, 2);
        CHECK(prom_problem(o).empty(), ("gauge.idle text is valid Prometheus: " + prom_problem(o)).c_str());
        CHECK(prom_value(o, "ruby_prefill_slot") == -1 && prom_value(o, "ruby_prefill_tokens_total") == 0 && prom_value(o, "ruby_prefill_progress{slot=\"1\"}") == 0, "gauge.idle: slot -1, all 0");
        CHECK(o.find("# TYPE ruby_prefill_progress{") == std::string::npos && o.find("# HELP ruby_prefill_progress{") == std::string::npos, "gauge.no labels on HELP / TYPE lines");
        // the overlap reader reads a long prompt on slot 1, a short one is read on slot 0 meanwhile and ends first
        g.begin(1, 10000, 0, 0.0);
        o = txt(g, 2);
        CHECK(prom_value(o, "ruby_prefill_tok_s{slot=\"1\"}") == 0 && prom_value(o, "ruby_prefill_tokens_total{slot=\"1\"}") == 10000, "gauge.rate 0 before the first chunk (no guess)");
        g.mark(1, 2048, 1.0);
        g.begin(0, 500, 100, 1.5);
        g.mark(0, 600, 1.7);
        o = txt(g, 2);
        CHECK(prom_problem(o).empty(), ("gauge.two slots reading: valid text: " + prom_problem(o)).c_str());
        CHECK(prom_value(o, "ruby_prefill_tokens_done{slot=\"1\"}") == 2048 && prom_value(o, "ruby_prefill_tokens_done{slot=\"0\"}") == 500, "gauge.two slots reading: each its own count");
        CHECK(std::fabs(prom_value(o, "ruby_prefill_tok_s{slot=\"0\"}") - 2500) < 1e-6 && prom_value(o, "ruby_prefill_tok_s{slot=\"1\"}") == 2048, "gauge.two slots reading: each its own rate");
        CHECK(prom_value(o, "ruby_prefill_slot") == 0 && prom_value(o, "ruby_prefill_progress") == 1, "gauge.no label: the slot that started reading last");
        g.end(0);
        o = txt(g, 2);
        CHECK(prom_value(o, "ruby_prefill_tokens_total{slot=\"1\"}") == 10000 && prom_value(o, "ruby_prefill_tokens_done{slot=\"1\"}") == 2048, "gauge.the short read's end leaves the long one's gauges (PR 36 reset them)");
        CHECK(prom_value(o, "ruby_prefill_slot") == 1 && prom_value(o, "ruby_prefill_tokens_done") == 2048, "gauge.no label: back to the long read");
        g.mark(1, 4096, 2.0);
        o = txt(g, 2);
        CHECK(prom_value(o, "ruby_prefill_tok_s{slot=\"1\"}") == 2048 && std::fabs(prom_value(o, "ruby_prefill_progress{slot=\"1\"}") - 0.4096) < 1e-9, "gauge.the long read goes on: rate over its last chunk, progress");
        g.mark(1, 10000, 3.0);
        CHECK(prom_value(txt(g, 2), "ruby_prefill_progress{slot=\"1\"}") == 1, "gauge.the first chunk counts: progress reaches 1");
        g.mark(1, 12000, 3.5);
        CHECK(prom_value(txt(g, 2), "ruby_prefill_progress{slot=\"1\"}") == 1, "gauge.never past 1");
        g.end(1);
        CHECK(prom_value(txt(g, 2), "ruby_prefill_slot") == -1, "gauge.both ended: idle");
        // a read nested in another's (G9_OVERLAP=0, breathe): the inner one's end leaves the outer one reading
        g.begin(0, 8000, 0, 10.0); g.begin(1, 300, 0, 10.5); g.end(1);
        CHECK(g.reading() == 1 && prom_value(txt(g, 2), "ruby_prefill_tokens_total{slot=\"0\"}") == 8000, "gauge.nested read: the outer one still shown");
        // InkSlots: several slots start in one round, each begins just before its read and ends after it (no chunk marks)
        g.clear();
        for (int s = 0; s < 3; ++s) {
            g.begin(s, 100 + s, 0, 20.0 + s);
            o = txt(g, 4);
            CHECK(g.reading() == 1 && prom_value(o, "ruby_prefill_tokens_total{slot=\"" + std::to_string(s) + "\"}") == 100 + s && prom_value(o, "ruby_prefill_slot") == s,
                  ("gauge.InkSlots round: slot " + std::to_string(s) + " reads alone, its own size").c_str());
            g.end(s);
        }
        CHECK(g.reading() == 0, "gauge.InkSlots round: all ended");
        g.begin(2, 50, 0); g.mark(7, 10); g.end(9); g.begin(-1, 5, 0);   // slots it never saw, a negative one: ignored
        CHECK(g.reading() == 1, "gauge.unknown slots ignored");
        g.clear();
        CHECK(g.reading() == 0 && prom_value(txt(g, 3), "ruby_prefill_tokens_total{slot=\"2\"}") == 0, "gauge.clear: nothing reads");
        // --cards: the second card's engine counts its slots from per; labels up to n_slots
        g.begin(5, 64, 0);
        o = txt(g, 8);
        CHECK(prom_problem(o).empty() && prom_value(o, "ruby_prefill_tokens_total{slot=\"5\"}") == 64 && prom_value(o, "ruby_prefill_tokens_total{slot=\"8\"}") == -1e30, "gauge.--cards slot ids, labels 0..n-1");
        // the checker itself: what PR 36's first version wrote is refused
        CHECK(!prom_problem("# HELP a{slot=\"0\"} x\n# TYPE a{slot=\"0\"} gauge\na{slot=\"0\"} 1\n").empty(), "prom check: labels on a TYPE line refused");
        CHECK(!prom_problem("# TYPE a gauge\na 1\n# TYPE a gauge\na{slot=\"0\"} 1\n").empty(), "prom check: a second TYPE refused");
        CHECK(!prom_problem("# TYPE a gauge\na 1\n# TYPE b gauge\nb 1\na{s=\"1\"} 2\n").empty(), "prom check: a family split refused");
        CHECK(prom_problem("# HELP a x\n# TYPE a gauge\na 1\na{s=\"1\"} 2\n").empty(), "prom check: one family, plain and labelled samples accepted");
    }
    CHECK(g9compact_tests::run() == 0, "Responses compaction contract");
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", n, fails);
    return fails ? 1 : 0;
}
