// g9-q4tools-test chat_template.jinja [model.gguf]
// CPU only, no GPU. Renders a Qwen4 tools request the way g9-server does (llama.cpp common/chat), prints what the
// template analysis found, and parses sample raw replies: where reasoning, content and tool calls land, whole and
// streamed (prefix by prefix, as g9-server streams). With the model file too (its vocabulary only): the replies are
// tokenized and turned back into text the way g9-server does. Qwen4 has <think>, </think>, <tool_call> and
// </tool_call> as control tokens, which a plain piece() drops; the server prints the template's preserved tokens, and
// the text must come back whole and parse to the same reasoning, content and calls.
#include "chat.h"
#include "text.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

static int fails = 0;

static std::string js(const std::string & s) { return nlohmann::ordered_json(s).dump(); }

// whole and streamed parse; returns "reasoning|content|calls" of the whole parse
static std::string show(const char * name, const std::string & text, const common_chat_parser_params & pp) {
    printf("--- %s\n", name);
    std::string sum;
    try {
        const common_chat_msg m = common_chat_parse(common_chat_input(text), false, pp);
        printf("  reasoning: %s\n  content:   %s\n  calls:     %zu\n", js(m.reasoning_content).c_str(), js(m.content).c_str(), m.tool_calls.size());
        sum = m.reasoning_content + "|" + m.content + "|";
        for (auto & c : m.tool_calls) { printf("    %s %s\n", c.name.c_str(), c.arguments.c_str()); sum += c.name + c.arguments; }
    } catch (const std::exception & e) { printf("  parse error: %s\n", e.what()); }
    std::string rs, ct; std::vector<std::string> calls; common_chat_msg prev;
    size_t i = 1;
    try {
        for (; i <= text.size(); ++i) {
            const bool fin = i == text.size();
            const common_chat_msg cur = common_chat_parse(common_chat_input(text.substr(0, i)), !fin, pp);
            for (auto & d : common_chat_msg_diff::compute_diffs(prev, cur)) {
                rs += d.reasoning_content_delta; ct += d.content_delta;
                if (d.tool_call_index != std::string::npos) {
                    if (d.tool_call_index >= calls.size()) calls.resize(d.tool_call_index + 1);
                    calls[d.tool_call_index] += d.tool_call_delta.name + d.tool_call_delta.arguments;
                }
            }
            prev = cur;
        }
        std::string ssum = rs + "|" + ct + "|";
        for (auto & c : calls) ssum += c;
        printf("  streamed:  %s\n", ssum == sum ? "same" : "DIFFERS");
        if (ssum != sum) { ++fails; printf("    reasoning %s content %s, %zu calls\n", js(rs).c_str(), js(ct).c_str(), calls.size()); }
    } catch (const std::exception & e) {
        ++fails;
        printf("  streamed:  EXCEPTION at byte %zu of %zu: %s\n", i, text.size(), e.what());
    }
    return sum;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-q4tools-test chat_template.jinja [model.gguf]\n"); return 2; }
    std::unique_ptr<g9::Text> tx;
    if (argc > 2) tx = std::make_unique<g9::Text>(argv[2]);
    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf();
    auto tm = common_chat_templates_init(nullptr, ss.str(), "", "");
    const char * tools = R"([{"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}}}])";
    const char * msgs = R"([{"role":"system","content":"You are a coding agent."},{"role":"user","content":"Read /a/b.txt"}])";
    const std::string call = "<tool_call>\n<function=read_file>\n<parameter=file_path>\n/a/b.txt\n</parameter>\n</function>\n</tool_call>";
    const std::string bare = "<function=read_file>\n<parameter=file_path>\n/a/b.txt\n</parameter>\n</function>";
    for (int think = 1; think >= 0; --think) {
        common_chat_templates_inputs in;
        in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(msgs));
        in.tools = common_chat_tools_parse_oaicompat(common_json::parse(tools));
        in.add_generation_prompt = true; in.use_jinja = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        in.enable_thinking = think;
        common_chat_params cp = common_chat_templates_apply(tm.get(), in);
        printf("===== enable_thinking %d: format %s, generation prompt %s\n  preserved tokens:", think,
               common_chat_format_name(cp.format), js(cp.generation_prompt).c_str());
        for (auto & t : cp.preserved_tokens) printf(" %s", t.c_str());
        printf("\n");
        common_chat_parser_params pp(cp);
        pp.parser = cp.parser;
        if (think) {
            show("A </think>, call", "I should read it.</think>\n\n" + call, pp);
            show("B </think>, text, call", "I should read it.</think>\n\nReading it now.\n" + call, pp);
            show("C call before </think>", "I should read it.\n" + call, pp);
            show("D </think>, bare <function> (no <tool_call>): stays text", "I should read it.</think>\n\n" + bare, pp);
            show("E newlines around the reasoning", "\nI should read it.\n</think>\n\n" + call, pp);
        } else {
            show("F call", call, pp);
            show("G text, call", "Reading it now.\n" + call, pp);
        }
        {   // a value that holds a </parameter> line (tools.py endtag: an XML file) is one call with the whole value
            const std::string v = "<a>\n</parameter>\n</a>";
            const std::string hc = "<tool_call>\n<function=read_file>\n<parameter=file_path>\n" + v + "\n</parameter>\n</function>\n</tool_call>";
            const std::string got = show("H a value holding a </parameter> line", (think ? "I should read it.</think>\n\n" : "") + hc, pp);
            const std::string want = "read_file{\"file_path\":" + js(v) + "}";
            if (got.size() < want.size() || got.compare(got.size() - want.size(), want.size(), want) != 0) {
                ++fails; printf("  FAIL: want one call %s\n", want.c_str());
            } else printf("  ok: one call, the whole value\n");
        }
        if (!tx) continue;
        // the server's text: one piece a sampled token, the template's single-token preserved tokens printed
        std::vector<int32_t> keep;
        for (auto & t : cp.preserved_tokens) { auto v = tx->tokenize(t, false, true); if (v.size() == 1) keep.push_back(v[0]); }
        std::sort(keep.begin(), keep.end());
        const std::string raw = think ? "I should read it.\n</think>\n\nReading it.\n" + call : "Reading it.\n" + call;
        std::string plain, kept;
        for (int32_t t : tx->tokenize(raw, false, true)) {
            plain += tx->piece(t);
            kept += tx->piece(t, std::binary_search(keep.begin(), keep.end(), t));
        }
        printf("  %zu of the preserved tokens are single tokens\n", keep.size());
        printf("  text with control tokens dropped (before the fix): %s\n", js(plain).c_str());
        const std::string want = show("raw reply", raw, pp);
        const std::string got = show("server text (preserved tokens printed)", kept, pp);
        if (kept != raw || got != want) { ++fails; printf("  FAIL: the server text does not give back the raw reply\n"); }
        else printf("  ok: the server text is the raw reply\n");
    }
    printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
