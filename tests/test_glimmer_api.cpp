// test_glimmer_api: g9-server's Muse Glimmer request path without a GPU or a model file. Claude Code shaped /v1/messages
// bodies go through g9api::anthropic_to_oai (tools with defer_loading marked g9_not_listed, ToolSearch tool_reference
// blocks turned into text) and then g9::glimmer::render with DeferMode::Omit, as tools/g9-server.cpp's prepare() does.
//   1. the prompt of every turn is a byte prefix of the next turn's (prefix reuse never re-reads the chat), through a
//      ToolSearch that loads a deferred tool and a deferred MCP tool added mid-chat;
//   2. a reply as the model writes it (reasoning, then an ATEM tool call) followed by the next request: how much of the
//      generated text the next prompt keeps (the reasoning of an earlier turn may be dropped by the template, which ends the
//      shared prefix there);
//   3. output_config.effort / thinking disabled map onto the template's reasoning strength.
#include "g9-api.h"
#include "glimmer_chat.h"
#include <cstdio>
#include <string>

namespace gl = g9::glimmer;
using json = nlohmann::ordered_json;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...) do { if (cond) ++g_pass; else { ++g_fail; printf("  FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); printf(__VA_ARGS__); printf("\n"); } } while (0)

static gl::Rendered render_body(const json & body) {
    const json o = g9api::anthropic_to_oai(body);
    gl::RenderOptions ro;
    ro.current_date = "2026-12-19";
    ro.deferred = gl::DeferMode::Omit;
    if (o.contains("reasoning_effort") && o["reasoning_effort"].is_string()) {
        const gl::EffortChoice ec = gl::effort_from_client(o["reasoning_effort"].get<std::string>());
        ro.effort = ec.level; ro.no_think = ec.off;
    } else if (o.contains("enable_thinking") && o["enable_thinking"] == false) { ro.effort = gl::Effort::Low; ro.no_think = true; }
    return gl::render(o.at("messages"), o.contains("tools") ? o["tools"] : json::array(), ro);
}

static size_t common_prefix(const std::string & a, const std::string & b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    return i;
}

static json tool(const char * name, const char * desc, bool deferred) {
    json t = {{"name", name}, {"description", desc},
              {"input_schema", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}, {"required", json::array({"path"})}}}};
    if (deferred) t["defer_loading"] = true;
    return t;
}

int main() {
    printf("[1] defer_loading (OpenAI tool shape): every turn's prompt starts with the previous one\n");
    {
        auto oai_tool = [](const char * name, const char * desc, bool deferred) {
            json fn = {{"name", name}, {"description", desc},
                       {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}, {"required", json::array({"path"})}}}};
            if (deferred) fn["defer_loading"] = true;
            return json{{"type", "function"}, {"function", fn}};
        };
        gl::RenderOptions ro;
        ro.current_date = "2026-12-19";
        ro.deferred = gl::DeferMode::Omit;
        json otools = json::array({oai_tool("Read", "Read a file", false), oai_tool("ToolSearch", "Load deferred tools", false),
                                   oai_tool("NotebookEdit", "Edit a notebook", true), oai_tool("WebFetch", "Fetch a URL", true)});
        json omsgs = json::array({json{{"role", "system"}, {"content", "You are Claude Code."}},
                                  json{{"role", "user"}, {"content", "Open notes.ipynb and fix cell 3."}}});
        const gl::Rendered r1 = gl::render(omsgs, otools, ro);
        CHECK(r1.prompt.find("NotebookEdit") == std::string::npos, "a deferred tool is in the system prompt");
        CHECK(r1.prompt.find("\"Read\"") != std::string::npos || r1.prompt.find("Read") != std::string::npos, "an eager tool is missing");
        CHECK(r1.deferred_omitted.size() == 2, "deferred_omitted %zu", r1.deferred_omitted.size());

        // turn 2: the model called ToolSearch; the result loads NotebookEdit
        omsgs.push_back(json{{"role", "assistant"}, {"reasoning_content", "I need the notebook tool."},
                             {"tool_calls", json::array({json{{"id", "toolu_1"}, {"type", "function"},
                                 {"function", {{"name", "ToolSearch"}, {"arguments", "{\"query\":\"select:NotebookEdit\"}"}}}}})}});
        omsgs.push_back(json{{"role", "tool"}, {"tool_call_id", "toolu_1"}, {"content", "Loaded tool: NotebookEdit"}});
        const gl::Rendered r2 = gl::render(omsgs, otools, ro);
        CHECK(r2.prompt.compare(0, r1.prompt.size() - r1.generation_prompt.size(), r1.prompt, 0, r1.prompt.size() - r1.generation_prompt.size()) == 0,
              "turn 2 does not start with turn 1 (shared %zu of %zu bytes)", common_prefix(r1.prompt, r2.prompt), r1.prompt.size());
        CHECK(r2.prompt.find("Loaded tool: NotebookEdit") != std::string::npos, "the loaded tool text is missing");

        // turn 3: a deferred MCP tool appears mid-chat; the prompt so far must not change
        otools.push_back(oai_tool("mcp__docs__search", "Search docs", true));
        omsgs.push_back(json{{"role", "assistant"},
                             {"tool_calls", json::array({json{{"id", "toolu_2"}, {"type", "function"},
                                 {"function", {{"name", "NotebookEdit"}, {"arguments", "{\"path\":\"notes.ipynb\"}"}}}}})}});
        omsgs.push_back(json{{"role", "tool"}, {"tool_call_id", "toolu_2"}, {"content", "ok"}});
        const gl::Rendered r3 = gl::render(omsgs, otools, ro);
        const size_t keep2 = r2.prompt.size() - r2.generation_prompt.size();
        CHECK(r3.prompt.compare(0, keep2, r2.prompt, 0, keep2) == 0, "turn 3 does not start with turn 2 (shared %zu of %zu bytes)",
              common_prefix(r2.prompt, r3.prompt), keep2);
    }

    printf("[2] a generated reply, then the next request (prefix kept across the model's own text)\n");
    {
        json b = {{"model", "m"}, {"max_tokens", 1000}, {"tools", json::array({tool("Read", "Read a file", false)})},
                  {"messages", json::array({json{{"role", "user"}, {"content", "Read a.txt"}}})}};
        const gl::Rendered p1 = render_body(b);
        // what the model writes after the generation prompt "<|start|>assistant" (ends with <|eot|>, an EOG not in the text)
        const std::string reply = " to=self<|message|>Read it.<|eom|><|start|>assistant to=Read<|message|><atem:function_calls>\n"
                                  "<atem:invoke name=\"Read\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n"
                                  "</atem:function_calls>";
        gl::ParseOptions po;
        po.tools = json::array({json{{"type", "function"}, {"function", {{"name", "Read"}, {"parameters", tool("Read", "", false)["input_schema"]}}}}});
        const gl::Msg m = gl::parse(reply, po);
        CHECK(m.tool_calls.size() == 1 && m.tool_calls[0].name == "Read", "the reply's call was not parsed (%zu calls)", m.tool_calls.size());
        CHECK(m.reasoning == "Read it.", "reasoning [%s]", m.reasoning.c_str());
        if (!m.tool_calls.empty()) CHECK(json::parse(m.tool_calls[0].arguments) == json({{"path", "a.txt"}}), "arguments %s", m.tool_calls[0].arguments.c_str());
        b["messages"].push_back(json{{"role", "assistant"}, {"content", json::array({
            json{{"type", "thinking"}, {"thinking", "Read it."}, {"signature", ""}},
            json{{"type", "tool_use"}, {"id", "toolu_9"}, {"name", "Read"}, {"input", {{"path", "a.txt"}}}}})}});
        b["messages"].push_back(json{{"role", "user"}, {"content", json::array({
            json{{"type", "tool_result"}, {"tool_use_id", "toolu_9"}, {"content", "hello"}}})}});
        const gl::Rendered p2 = render_body(b);
        const std::string state = p1.prompt + reply + "<|eot|>";   // the state after the reply (the EOG token is not run)
        const size_t sh = common_prefix(state, p2.prompt);
        const size_t gen_at = p1.prompt.size();
        printf("  next prompt keeps %zu of %zu bytes of prompt + reply (reply from byte %zu): %s\n", sh, state.size() - 7, gen_at,
               sh >= state.size() - 7 ? "the whole reply" : sh > gen_at ? "part of the reply" : "none of the reply");
        if (sh < state.size() - 7) printf("    differs at: state [%s] vs next [%s]\n", state.substr(sh, 60).c_str(), p2.prompt.substr(sh, 60).c_str());
        CHECK(sh >= gen_at - p1.generation_prompt.size(), "the next prompt does not even keep the previous prompt");
    }

    printf("[3] effort\n");
    {
        json b = {{"model", "m"}, {"max_tokens", 100}, {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})}};
        b["output_config"] = {{"effort", "low"}};
        CHECK(render_body(b).prompt.find("Reasoning strength: 8.") != std::string::npos, "effort low");
        b["output_config"] = {{"effort", "max"}};
        CHECK(render_body(b).prompt.find("Reasoning strength: 512.") != std::string::npos, "effort max -> xhigh");
        b.erase("output_config");
        b["thinking"] = {{"type", "disabled"}};
        const gl::Rendered r = render_body(b);
        CHECK(r.prefilled_recipient == "user", "thinking disabled: no to=user prefill ([%s])", r.prefilled_recipient.c_str());
    }
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
