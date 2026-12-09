// g9-grammar-test MODEL.gguf (vocab only, CPU): the tool-call grammar on the sampler (issue 11: a shell command written
// where the function name belongs)
#include "text.h"
#include "chat.h"
#include "json-schema-to-grammar.h"
#include "g9-api.h"
#include <cstdio>
#include <cmath>
using namespace g9;
static int fails = 0;
#define CHECK(c, what) do { const bool ok_ = (c); printf("%s: %s\n", ok_ ? "PASS" : "FAIL", what); if (!ok_) ++fails; } while (0)
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-grammar-test MODEL.gguf\n"); return 2; }
    Text tx(argv[1]);
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(R"([{"role":"user","content":"run apiq"}])"));
    in.tools = common_chat_tools_parse_oaicompat(common_json::parse(R"([{"type":"function","function":{"name":"bash","description":"run a command","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}}}])"));
    in.add_generation_prompt = true; in.use_jinja = true; in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK; in.enable_thinking = true;
    const common_chat_params cp = common_chat_templates_apply(tx.templates(), in);
    printf("grammar %zu bytes, lazy %d, triggers %zu\n", cp.grammar.size(), (int) cp.grammar_lazy, cp.grammar_triggers.size());
    SamplerParams sp; sp.temp = 0;
    Sampler s(sp, tx.n_vocab());
    CHECK(s.set_tool_grammar(tx, cp), "grammar set");
    auto ids = [&](const std::string & t) { return tx.tokenize(t, false, true); };
    auto feed = [&](const std::string & t) { for (int32_t k : ids(t)) { if (!s.allowed(k)) return false; s.accept(k); } return true; };
    CHECK(!s.constrained(), "idle while the template's thinking is open");
    CHECK(feed("I will call <tool_call>\n<function=nonsense in the thinking\n"), "thinking is free, a <tool_call> in it too");
    CHECK(feed("</think>\n\nOK.\n\n"), "end of thinking and plain content");
    CHECK(feed("<tool_call>\n<function="), "<tool_call> then <function=");
    CHECK(!s.allowed(ids("apiq")[0]), "a command where the function name belongs is rejected");
    CHECK(!s.allowed(ids("<|im_end|>")[0]), "cannot stop inside a call");
    {
        std::vector<float> lg(tx.n_vocab(), 0.f); lg[ids("apiq")[0]] = 50.f; lg[ids("bash")[0]] = 10.f;
        int32_t ki[64]; float kv[64];
        const int n = s.topk_allowed(lg.data(), 64, ki, kv);
        CHECK(n >= 1 && ki[0] == ids("bash")[0], "the fallback picks the allowed tool name");
    }
    CHECK(feed("bash>\n<parameter=command>\napiq -n 20 'org.cef.browser.CefPaintEvent.*'\n</parameter>\n"), "a well-formed command parameter");
    CHECK(feed("<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>"), "integer parameter and close");
    CHECK(s.allowed(ids("<|im_end|>")[0]), "may stop after the call");
    {   // a thought that names the tags, then a real call: the call must be read, the mention stays reasoning
        common_chat_parser_params pp(cp);
        pp.parser = cp.parser;
        const std::string think = "The text has <tool_call> and </tool_call> in it. Just write it.";
        const std::string reply = think + "\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
        const common_chat_msg m = common_chat_parse(common_chat_input(reply), false, pp);
        CHECK(m.tool_calls.size() == 1 && m.tool_calls[0].name == "bash" && m.content.empty(), "<tool_call> named in the thinking does not break the call after it");
        CHECK(m.reasoning_content.find("</tool_call> in it") != std::string::npos, "the mention stays in the reasoning");
        bool grows = true;
        common_chat_msg prev;
        for (size_t n = 1; n <= reply.size(); ++n) {
            try { const common_chat_msg s = common_chat_parse(common_chat_input(reply.substr(0, n)), true, pp);
                  if (s.reasoning_content.compare(0, prev.reasoning_content.size(), prev.reasoning_content) != 0 || !s.content.empty()) grows = false;
                  prev = s; }
            catch (const std::exception &) {}
        }
        CHECK(grows, "streamed byte by byte the reasoning only grows and nothing leaks into the content");
    }
    {   // a value with its own </parameter> line: do not force a cut-off call, but still correct an invented parameter
        auto start = [&](Sampler & q) {
            q.set_tool_grammar(tx, cp);
            for (int32_t k : ids("x</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n<a>\n</parameter>\n")) q.accept(k);
        };
        auto walk = [&](Sampler & q, const std::string & t) {   // feeds t; true once the grammar let go
            for (int32_t k : ids(t)) { if (!q.allowed(k) && q.release_if_cut(k)) return true; if (!q.allowed(k)) return false; q.accept(k); }
            return false;
        };
        Sampler a(sp, tx.n_vocab()); start(a);
        CHECK(walk(a, "</a>\n</parameter>\n</function>\n</tool_call>") && !a.constrained(), "content going on after </parameter>: grammar released");
        Sampler b(sp, tx.n_vocab()); start(b);
        CHECK(!walk(b, "</function>\n</tool_call>") && b.constrained(), "a normal end of call is untouched");
        Sampler c(sp, tx.n_vocab()); start(c);
        CHECK(!walk(c, "<parameter=bogus>") && c.constrained(), "an invented parameter name is still refused, not released");
        common_chat_parser_params pp(cp);
        pp.parser = cp.parser;
        bool whole = false;   // the parser ends a value only at a </parameter> line before <parameter= or </function>
        try { const auto m = common_chat_parse(common_chat_input("x\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n<a>\n</parameter>\n</a>\n</parameter>\n</function>\n</tool_call>"), false, pp);
              whole = m.tool_calls.size() == 1 && m.tool_calls[0].arguments == "{\"command\":\"<a>\\n</parameter>\\n</a>\"}"; }
        catch (const std::exception &) {}
        CHECK(whole, "the released reply is read as one call with the whole value, not a cut-off one");
    }
    {   // response_format: a grammar that is not lazy (from the JSON schema), free while thinking
        common_chat_params jp;
        jp.grammar = json_schema_to_grammar(common_json::parse(R"({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]})"));
        jp.grammar_lazy = false;
        auto walk = [&](Sampler & q, const std::string & t) { for (int32_t k : ids(t)) { if (!q.allowed(k)) return false; q.accept(k); } return true; };
        const int32_t think = ids("<think>").size() == 1 ? ids("<think>")[0] : -1;
        jp.generation_prompt = cp.generation_prompt;   // the template opened the thinking
        Sampler a(sp, tx.n_vocab());
        CHECK(a.set_tool_grammar(tx, jp), "response_format grammar set");
        CHECK(walk(a, "Think about {not json} and prose.</think>"), "response_format: the thinking is free");
        CHECK(!a.allowed(ids("Sure")[0]) && a.allowed(ids("{")[0]), "response_format: prose refused after the thinking, { allowed");
        CHECK(!a.allowed(ids("<|im_end|>")[0]), "response_format: cannot stop before the object");
        CHECK(walk(a, "{\"n\": 42}"), "response_format: a matching object");
        CHECK(a.allowed(ids("<|im_end|>")[0]), "response_format: may stop after the object");
        Sampler b(sp, tx.n_vocab());
        b.set_tool_grammar(tx, jp);
        CHECK(!walk(b, "x</think>{\"m\": 1}"), "response_format: a key the schema does not have is refused");
        jp.generation_prompt = "<|im_start|>assistant\n";   // no thinking in the prompt: the model may open it
        Sampler c(sp, tx.n_vocab());
        c.set_tool_grammar(tx, jp);
        CHECK(think >= 0 && c.allowed(think) && walk(c, "<think>prose</think>{\"n\": 1}"), "response_format: the model may open its thinking first");
        jp.generation_prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n";   // thinking off
        Sampler d(sp, tx.n_vocab());
        d.set_tool_grammar(tx, jp);
        CHECK(!d.allowed(think) && walk(d, "{\"n\": 7}"), "response_format, thinking off: JSON right away, no <think>");
    }
    {   // tool_choice required: the tool-call grammar (tool_choice auto) not lazy, free while thinking, then a call at once
        common_chat_params rq = cp;
        rq.grammar_lazy = false;
        rq.grammar = g9api::grammar_calls_required(rq.grammar);
        CHECK(!rq.grammar.empty(), "required: the grammar's tool-call-root rule made mandatory");
        auto walk = [&](Sampler & q, const std::string & t) { for (int32_t k : ids(t)) { if (!q.allowed(k)) return false; q.accept(k); } return true; };
        Sampler a(sp, tx.n_vocab());
        CHECK(a.set_tool_grammar(tx, rq), "required: grammar set");
        CHECK(walk(a, "Just say hello? No, a call is required.</think>"), "required: the thinking is free");
        CHECK(!a.allowed(ids("Hello")[0]), "required: no text after the thinking");
        CHECK(!a.allowed(ids("<|im_end|>")[0]), "required: no stop after the thinking");
        CHECK(walk(a, "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"), "required: the call");
        CHECK(a.allowed(ids("<|im_end|>")[0]), "required: may stop after the call");
        rq.generation_prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n";   // thinking off
        Sampler b(sp, tx.n_vocab());
        b.set_tool_grammar(tx, rq);
        CHECK(!b.allowed(ids("Hello")[0]) && b.allowed(ids("<tool_call>")[0]), "required, thinking off: <tool_call> right away");
    }
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails != 0;
}
