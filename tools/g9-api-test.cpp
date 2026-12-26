// g9-api-test: the Ollama / Anthropic request conversions and the Anthropic stream events of tools/g9-api.h, and the
// /metrics prompt-read gauges of tools/g9-server-gauge.h, on the CPU (no model). Every check prints PASS / FAIL; exit 1 on any FAIL.
#include "g9-api.h"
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

int main() {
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
        CHECK(throws([] { g9api::ollama_generate_to_oai(json::parse(R"({"prompt":"a","suffix":"b"})")); }), "ollama.generate suffix refused");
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
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", n, fails);
    return fails ? 1 : 0;
}
