// g9-flint-tools-test MODEL.gguf [dump] (vocab only, CPU): Flint's tool calls with tool_choice required. The server makes
// the auto tool-call grammar non-lazy; every call that grammar lets through must come back from the parser as a tool call.
#include "text.h"
#include "chat.h"
#include "g9-api.h"
#include <cstdio>
#include <cstring>
using namespace g9;
static int fails = 0;
#define CHECK(c, what) do { const bool ok_ = (c); printf("%s: %s\n", ok_ ? "PASS" : "FAIL", what); if (!ok_) ++fails; } while (0)
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-flint-tools-test MODEL.gguf [dump]\n"); return 2; }
    const bool dump = argc > 2 && !strcmp(argv[2], "dump");
    Text tx(argv[1]);
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(R"([{"role":"user","content":"Combien de nombres premiers entre 1000 et 1200 ? Appelle enregistrer."}])"));
    in.tools = common_chat_tools_parse_oaicompat(common_json::parse(R"([{"type":"function","function":{"name":"enregistrer","description":"Enregistre le nombre","parameters":{"type":"object","properties":{"nombre":{"type":"integer"}},"required":["nombre"]}}}])"));
    in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;   // as g9-server does for required
    in.add_generation_prompt = true; in.use_jinja = true; in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK; in.enable_thinking = true;
    const common_chat_params cp = common_chat_templates_apply(tx.templates(), in);
    printf("format %s, grammar %zu bytes, lazy %d, triggers %zu, generation prompt %s\n", common_chat_format_name(cp.format),
           cp.grammar.size(), (int) cp.grammar_lazy, cp.grammar_triggers.size(), common_json(cp.generation_prompt).dump().c_str());
    const std::string req = g9api::grammar_calls_required(cp.grammar);
    printf("grammar_calls_required: %s\n", req.empty() ? "no tool-call-root rule (used as written)" : "rewritten");
    if (dump) { printf("---- grammar\n%s\n---- required\n%s\n----\n", cp.grammar.c_str(), req.c_str()); for (auto & t : cp.grammar_triggers) printf("trigger %d %s\n", (int) t.type, t.value.c_str()); }
    common_chat_parser_params pp(cp);
    pp.parser = cp.parser;
    const std::string think = "<think>Primes between 1000 and 1200: 28 of them.\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";
    struct Case { const char * name; std::string call; };
    const Case cases[] = {
        {"tight", "<tool_call>enregistrer<arg_key>nombre</arg_key><arg_value>29</arg_value></tool_call>"},
        {"space after <tool_call>", "<tool_call>\n    enregistrer<arg_key>nombre</arg_key><arg_value>29</arg_value></tool_call>"},
        {"space after the name", "<tool_call>enregistrer\n    <arg_key>nombre</arg_key><arg_value>29</arg_value></tool_call>"},
        {"space before </tool_call>", "<tool_call>enregistrer<arg_key>nombre</arg_key><arg_value>29</arg_value>\n</tool_call>"},
        {"space between key and value", "<tool_call>enregistrer<arg_key>nombre</arg_key>\n<arg_value>29</arg_value></tool_call>"},
        {"seen 16:52", "<tool_call>\n    enregistrer\n    <arg_key>nombre</arg_key><arg_value>29</arg_value>\n</tool_call>"},
    };
    for (const auto & c : cases) {
        const std::string text = think + c.call;
        // 1. the sampler: does the non-lazy grammar let this text through?
        common_chat_params gp = cp; gp.grammar_lazy = false; if (!req.empty()) gp.grammar = req;
        SamplerParams sp; sp.temp = 0;
        Sampler s(sp, tx.n_vocab());
        bool set = s.set_tool_grammar(tx, gp), ok = set;
        size_t at = 0; std::string done; (void) at;
        // the thinking and the closing sentence go through accept() unchecked, as Flint's close_think does; then the call
        for (int32_t k : tx.tokenize(think, false, true)) s.accept(k);
        for (int32_t k : tx.tokenize(c.call, false, true)) { if (!s.allowed(k)) { ok = false; break; } s.accept(k); done += tx.piece(k, true); ++at; }
        // 2. the parser
        common_chat_msg m; std::string err;
        try { m = common_chat_parse(common_chat_input(text), false, pp); } catch (const std::exception & e) { err = e.what(); }
        printf("[%s] grammar %s%s | parser: %zu call(s)%s%s, content %s\n", c.name, ok ? "accepts" : "rejects at ", ok ? "" : common_json(done.substr(done.size() > 40 ? done.size() - 40 : 0)).dump().c_str(),
               m.tool_calls.size(), m.tool_calls.empty() ? "" : (" " + m.tool_calls[0].name + " " + m.tool_calls[0].arguments).c_str(), err.empty() ? "" : (" EXCEPTION " + err).c_str(),
               common_json(m.content.substr(0, 60)).dump().c_str());
        if (!strcmp(c.name, "seen 16:52") || !strcmp(c.name, "tight")) CHECK(ok, (std::string(c.name) + ": the grammar lets it through").c_str());
        CHECK(!ok || (m.tool_calls.size() == 1 && m.tool_calls[0].name == "enregistrer"), (std::string(c.name) + ": what the grammar lets through is read as a call").c_str());
    }
    printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
