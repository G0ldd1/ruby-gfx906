// test_glimmer_api: g9-server's Muse Glimmer request path without a GPU or a model file. Claude Code shaped /v1/messages
// bodies go through g9api::anthropic_to_oai (tools with defer_loading marked g9_not_listed, ToolSearch tool_reference
// blocks turned into text) and then g9::glimmer::render with DeferMode::Omit, as tools/g9-server.cpp's prepare() does.
//   1. the prompt of every turn is a byte prefix of the next turn's (prefix reuse never re-reads the chat), through a
//      ToolSearch that loads a deferred tool and a deferred MCP tool added mid-chat;
//   2. a reply as the model writes it (reasoning, then an ATEM tool call) followed by the next request: how much of the
//      generated text the next prompt keeps (the reasoning of an earlier turn may be dropped by the template, which ends the
//      shared prefix there);
//   3. output_config.effort / thinking disabled map onto the template's reasoning strength;
//   4. the grammars of response_format and of tools, on llama.cpp's grammar engine: what they take and what they refuse;
//   5. the grammar and the thinking budget with speculation: g9-server's own code for a reply (g9-glimmer-reply.h: draw,
//      verify, close) with drafts against one token a pass, on a small stand-in for the model and the sampler.
#include "g9-api.h"
#include "g9-glimmer-reply.h"
#include "glimmer_chat.h"
#include "json-schema-to-grammar.h"
#include "../third_party/llama.cpp/src/llama-grammar.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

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

static std::string to_gbnf(const json & s) { return json_schema_to_grammar(common_json::parse(s.dump())); }

// a grammar's state; copies are independent
struct Gram {
    std::shared_ptr<llama_grammar> g;
    explicit Gram(const std::string & text) : g(llama_grammar_init_impl(nullptr, text.c_str(), "root", false, nullptr, 0, nullptr, 0), free_) {}
    static void free_(llama_grammar * p) { if (p) llama_grammar_free_impl(p); }
    explicit operator bool() const { return g != nullptr; }
    bool take(const std::string & s) {   // false: refused, the state as it was
        std::shared_ptr<llama_grammar> n(llama_grammar_clone_impl(*g), free_);
        try { llama_grammar_accept_str(*n, s); } catch (const std::exception &) { return false; }
        g = n;
        return true;
    }
    bool may_end() const { for (auto & st : llama_grammar_get_stacks(g.get())) if (st.empty()) return true; return false; }
};
enum Res { NO, OPEN, WHOLE };   // refused; a prefix of a reply; a reply that may end there
static Res run(const std::string & grammar, const std::string & reply) {
    Gram g(grammar);
    if (!g) { printf("  the grammar does not parse:\n%.2000s\n", grammar.c_str()); ++g_fail; return NO; }
    if (!g.take(reply)) return NO;
    return g.may_end() ? WHOLE : OPEN;
}

static const std::string SELF = " to=self<|message|>", USER = " to=user<|message|>", NEXT = "<|eom|><|start|>assistant";
static std::string call(const std::string & name, const std::string & params, const std::string & to = "") {
    return " to=" + (to.empty() ? name : to) + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n" + params + "</atem:invoke>\n</atem:function_calls>";
}
static std::string par(const std::string & k, const std::string & v) { return "<atem:parameter name=\"" + k + "\">" + v + "</atem:parameter>\n"; }

static json grammar_tools() {
    return json::parse(R"([
      {"type":"function","function":{"name":"Read","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]}}},
      {"type":"function","function":{"name":"Todo","parameters":{"type":"object","properties":{"items":{"type":"array","items":{"$ref":"#/$defs/Item"}}},"required":["items"],
        "$defs":{"Item":{"type":"object","properties":{"text":{"type":"string"},"done":{"type":"boolean"}},"required":["text"],"additionalProperties":false}}}}},
      {"type":"function","function":{"name":"Cart","parameters":{"type":"object","properties":{"items":{"type":"array","items":{"$ref":"#/$defs/Item"}}},"required":["items"],
        "$defs":{"Item":{"type":"object","properties":{"sku":{"type":"integer"}},"required":["sku"],"additionalProperties":false}}}}},
      {"type":"function","g9_not_listed":true,"function":{"name":"Now","parameters":{"type":"object","properties":{}}}},
      {"type":"function","function":{"name":"Any","parameters":{"type":"object","properties":{},"additionalProperties":true}}},
      {"type":"namespace","name":"git","tools":[{"name":"log","parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}]}])");
}

static void test_json_grammar() {
    printf("[4a] response_format\n");
    const json schema = json::parse(R"({"type":"object","properties":{"city":{"type":"string"},"pop":{"type":"integer"}},"required":["city","pop"],"additionalProperties":false})");
    gl::GrammarOptions think, off;
    off.prefilled_recipient = "user";   // no_think: render() put " to=user<|message|>" into the prompt
    const std::string gt = gl::reply_grammar(schema, json::array(), think, true, to_gbnf), gu = gl::reply_grammar(schema, json(), off, true, to_gbnf);
    const std::string good = R"({"city": "Kraków", "pop": 804237})";
    CHECK(run(gt, SELF + "Hmm {not json} \"<\" <| </x>" + NEXT + USER + good) == WHOLE, "reasoning, then the JSON");
    CHECK(run(gt, SELF + "a" + NEXT + SELF + "b" + NEXT + USER + good) == WHOLE, "two reasoning messages");
    CHECK(run(gt, USER + good) == WHOLE, "no reasoning");
    CHECK(run(gt, SELF + "a") == OPEN, "the reply cannot end inside the reasoning");
    CHECK(run(gt, SELF + "a" + NEXT) == OPEN, "nor before the answer");
    CHECK(run(gt, USER + "{\"city\": \"x\"") == OPEN, "nor inside the JSON");
    CHECK(run(gt, USER + "Here is the JSON") == NO, "text for an answer");
    CHECK(run(gt, USER + "```json") == NO, "a code fence");
    CHECK(run(gt, " to=commentary<|message|>") == NO, "commentary would join the JSON in the reply's content");
    CHECK(run(gt, USER + R"({"city": "x"})") == NO, "a required key left out");
    CHECK(run(gt, USER + good + " and more") == NO, "text after the JSON");
    CHECK(run(gt, good) == NO, "no header");
    CHECK(run(gu, good) == WHOLE, "no_think: the reply starts as the JSON");
    CHECK(run(gu, USER + good) == NO, "no_think: the header is in the prompt already");
    CHECK(run(gu, "Sure: {") == NO, "no_think: text");
    const json object = {{"type", "object"}};
    CHECK(run(gl::reply_grammar(object, json(), think, true, to_gbnf), SELF + "x" + NEXT + USER + R"({"a": [1, {"b": null}]})") == WHOLE, "json_object, thinking");
    CHECK(run(gl::reply_grammar(object, json(), off, true, to_gbnf), R"({"a": [1, {"b": null}]})") == WHOLE, "json_object, no_think");
    CHECK(run(gl::reply_grammar(object, json(), off, true, to_gbnf), "[1]") == NO, "json_object: a list");
    CHECK(run(gl::reply_grammar(object, json(), think, false, to_gbnf), USER + "text") == NO, "G9_TOOL_GRAMMAR=0 is about tools only");
    // with tools (codex exec --output-schema): calls or the JSON, no other text
    const std::string both = gl::reply_grammar(schema, grammar_tools(), think, true, to_gbnf), read = call("Read", par("path", "a.txt"));
    CHECK(run(both, SELF + "x" + NEXT + USER + good) == WHOLE, "schema and tools: the JSON");
    CHECK(run(both, SELF + "x" + NEXT + read) == WHOLE, "schema and tools: a call");
    CHECK(run(both, read + NEXT + read) == WHOLE, "schema and tools: two calls");
    CHECK(run(both, USER + "text") == NO, "schema and tools: text");
    CHECK(run(both, " to=commentary<|message|>") == NO, "schema and tools: commentary");
    CHECK(run(both, USER + good + NEXT) == NO, "schema and tools: the JSON ends the reply");
    CHECK(run(gl::reply_grammar(schema, grammar_tools(), off, true, to_gbnf), good) == WHOLE, "schema and tools, no_think");
    gl::GrammarOptions must; must.required = true;
    CHECK(run(gl::reply_grammar(schema, grammar_tools(), must, true, to_gbnf), USER) == NO, "schema and tools, required: only calls");
    CHECK(gl::reply_grammar(schema, grammar_tools(), think, false, to_gbnf).empty(), "schema and tools, G9_TOOL_GRAMMAR=0: none");
    // the prompt render() makes and the grammar meet: the reply after it is what the parser reads
    gl::RenderOptions ro;
    ro.current_date = "2026-12-19";
    ro.no_think = true;
    const gl::Rendered r = gl::render(json::array({json{{"role", "user"}, {"content", "x"}}}), json::array(), ro);
    CHECK(r.prefilled_recipient == off.prefilled_recipient && r.prompt.size() > USER.size() && r.prompt.compare(r.prompt.size() - USER.size(), USER.size(), USER) == 0, "the no_think prefill");
    CHECK(run(gt, SELF + "a" + gl::think_wrap_text("Enough.") + gl::think_wrap_close(false) + good) == WHOLE, "the budget's closing fits the grammar");
}

static void test_tool_grammar() {
    printf("[4b] tools\n");
    const json tools = grammar_tools();
    gl::GrammarOptions o;
    const std::string g = gl::reply_grammar(json(), tools, o, true, to_gbnf);
    const std::string read = call("Read", par("path", "a.txt"));
    CHECK(gl::reply_grammar(json(), tools, o, false, to_gbnf).empty(), "G9_TOOL_GRAMMAR=0: none");
    CHECK(gl::reply_grammar(json(), json::array(), o, true, to_gbnf).empty(), "no tools: none");
    // tool_choice auto
    CHECK(run(g, USER + "It is 5 < 6, <b>bold</b> and a <| b.") == WHOLE, "a text answer");
    CHECK(run(g, SELF + "Read it." + NEXT + read) == WHOLE, "reasoning, a call");
    CHECK(run(g, SELF + "Read it.") == OPEN, "reasoning alone is no reply");
    CHECK(run(g, " to=commentary<|message|>Let me look." + NEXT + read + NEXT + call("git.log", par("n", "3"))) == WHOLE, "commentary, two calls");
    CHECK(run(g, call("Read", par("path", "a.txt"), "tool")) == WHOLE, "the recipient \"tool\"");
    CHECK(run(g, call("Now", "")) == WHOLE, "a deferred tool, no arguments");
    CHECK(run(g, call("Read", par("limit", "5") + par("path", "x\n  y </b> <atem:parameter name=\"z\">"))) == WHOLE, "any order, a value of many lines with tags");
    CHECK(run(g, " to=Bash") == NO, "an unknown recipient");
    CHECK(run(g, " to=Read<|message|><atem:function_calls>\n<atem:invoke name=\"Bash\">") == NO, "an unknown tool");
    CHECK(run(g, " to=Read<|message|><atem:function_calls>\n<atem:invoke name=\"Now\">") == NO, "another tool than the recipient");
    CHECK(run(g, " to=Read<|message|>{\"path\"") == NO, "JSON for ATEM");
    CHECK(run(g, call("Read", par("file", "a"))) == NO, "an unknown parameter");
    CHECK(run(g, call("Read", "")) == NO, "a required parameter left out");
    CHECK(run(g, call("Read", par("path", "a") + par("path", "b"))) == NO, "a parameter twice");
    CHECK(run(g, call("Read", par("path", "a") + par("limit", "five"))) == NO, "text for an integer");
    CHECK(run(g, " to=Read<|message|><atem:function_calls>\n<atem:invoke name=\"Read\">\n<atem:parameter name=\"path\">a<|eom|>") == NO, "a message that ends inside a value");
    CHECK(run(g, " to=Read<|message|><atem:function_calls>\n<atem:invoke name=\"Read\">\n<atem:parameter name=\"path\">a") == OPEN, "a reply cannot end inside a call");
    CHECK(run(g, read + "<|start|>assistant") == NO, "a message without its <|eom|>");
    CHECK(run(g, "Hello") == NO, "no header");
    CHECK(run(g, call("Any", par("whatever", "x") + par("n", "[1]"))) == WHOLE, "additionalProperties true: any parameter");
    // two tools with a "#/$defs/Item" of their own
    CHECK(run(g, call("Todo", par("items", R"([{"text": "a", "done": true}, {"text": "b"}])"))) == WHOLE, "a list by $ref");
    CHECK(run(g, call("Cart", par("items", R"([{"sku": 7}])"))) == WHOLE, "the other tool's $ref");
    CHECK(run(g, call("Cart", par("items", R"([{"text": "a"}])"))) == NO, "the $ref of the wrong tool");
    // what it takes, the parser reads
    gl::ParseOptions po;
    po.tools = tools;
    const gl::Msg m = gl::parse(SELF + "r" + NEXT + call("Todo", par("items", R"([{"text": "a"}])")) + NEXT + call("Read", par("limit", "5") + par("path", "p")), po);
    CHECK(m.tool_calls.size() == 2 && m.tool_calls[0].arguments == R"({"items":[{"text":"a"}]})" && m.tool_calls[1].arguments == R"({"limit":5,"path":"p"})", "%zu calls", m.tool_calls.size());
    // a history's own call, as render() writes it, passes
    const json hist = json::parse(R"([{"role":"user","content":"x"},{"role":"assistant","tool_calls":[{"id":"1","function":{"name":"Read","arguments":{"path":"q\"&<b>","limit":2}}}]}])");
    gl::RenderOptions ro;
    ro.current_date = "2026-12-19";
    ro.add_generation_prompt = false;
    const std::string p = gl::render(hist, tools, ro).prompt, mark = "<|start|>assistant to=Read";
    const size_t at = p.rfind(mark);
    CHECK(at != std::string::npos && run(g, p.substr(at + 18, p.size() - at - 18 - 7)) == WHOLE, "the template's own rendering of a call");
    // parallel_tool_calls false
    gl::GrammarOptions one;
    one.parallel_tool_calls = false;
    const std::string g1 = gl::tool_grammar(tools, one, to_gbnf);
    CHECK(run(g1, SELF + "r" + NEXT + read) == WHOLE && run(g1, read + "<|eom|>") == NO, "one call, then the end");
    // tool_choice required
    gl::GrammarOptions rq;
    rq.required = true;
    const std::string gr = gl::tool_grammar(tools, rq, to_gbnf);
    CHECK(run(gr, USER + "No.") == NO && run(gr, " to=user") == NO, "required: text");
    CHECK(run(gr, " to=commentary<|message|>") == NO, "required: commentary");
    CHECK(run(gr, SELF + "r") == OPEN, "required: reasoning alone");
    CHECK(run(gr, SELF + "r" + NEXT + read) == WHOLE && run(gr, read + NEXT + read) == WHOLE, "required: calls");
    CHECK(run(gr, read + NEXT + USER) == NO, "required: text after the call");
    rq.parallel_tool_calls = false;
    CHECK(run(gl::tool_grammar(tools, rq, to_gbnf), read) == WHOLE && run(gl::tool_grammar(tools, rq, to_gbnf), read + "<|eom|>") == NO, "required, one call");
    // tool_choice naming a function: prepare() keeps that tool only, required
    CHECK(run(gl::tool_grammar(json::array({tools[0]}), rq, to_gbnf), call("Now", "")) == NO, "a named function: another tool");
    // a schema llama.cpp cannot convert: any JSON there, the call's shape still holds
    const json odd = json::parse(R"([{"name":"F","parameters":{"type":"object","properties":{"a":{"type":"array","items":{"$ref":"#/nowhere"}}}}}])");
    const std::string go = gl::tool_grammar(odd, o, to_gbnf);
    CHECK(run(go, call("F", par("a", "[1, \"x\"]"))) == WHOLE && run(go, call("F", par("a", "[1"))) == NO, "an unconvertible schema");
    // the budget's closing leaves the recipient to the model
    CHECK(run(g, SELF + "a" + gl::think_wrap_text("Enough.") + gl::think_wrap_close(true)) == OPEN, "auto: closed");
    CHECK(run(g, SELF + "a" + gl::think_wrap_text("Enough.") + gl::think_wrap_close(true) + USER + "ok") == WHOLE, "auto: then text");
    CHECK(run(gr, SELF + "a" + gl::think_wrap_text("Enough.") + gl::think_wrap_close(true) + read) == WHOLE, "required: then a call");
    // many tools with many parameters: the size and the time of one request's grammar
    json many = json::array();
    for (int k = 0; k < 100; ++k) {
        json props = json::object(), req = json::array();
        for (int i = 0; i < 4 + k % 9; ++i) { props["p" + std::to_string(i)] = {{"type", i % 3 ? "string" : "integer"}}; if (i < 2) req.push_back("p" + std::to_string(i)); }
        many.push_back({{"type", "function"}, {"function", {{"name", "tool_" + std::to_string(k)}, {"parameters", {{"type", "object"}, {"properties", props}, {"required", req}}}}}});
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::string gm = gl::tool_grammar(many, o, to_gbnf);
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(run(gm, call("tool_99", par("p1", "x") + par("p0", "1"))) == WHOLE, "tool 100 of 100");
    const auto t2 = std::chrono::steady_clock::now();
    printf("  100 tools: %zu KB of grammar, written in %.1f ms, parsed and run in %.1f ms\n", gm.size() / 1024,
           std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count());
}

// A model of its context alone: the logits after `ctx` over a small vocabulary, by a hash (words before single characters).
// Its replies are written as GlimmerEngine::generate writes them, by GlReply itself, with `width` drafts a pass, right at random.
struct Sim {
    std::vector<std::string> vocab;
    std::vector<int32_t> ids;   // a token's id: the real one for a control token
    int stuck = 0;              // draws where the grammar refused every token
    int find(const std::string & s) const { for (size_t i = 0; i < vocab.size(); ++i) if (vocab[i] == s) return (int) i; return -1; }
    int at(int32_t id) const { return (int) (std::find(ids.begin(), ids.end(), id) - ids.begin()); }
    std::string piece(int32_t id, bool) const { return vocab[at(id)]; }
    bool is_eog(int32_t id) const { return id == gl::tok::kEot; }
    std::vector<float> logits(uint64_t seed, const std::vector<int32_t> & ctx) const {
        uint64_t h = seed;
        for (int32_t t : ctx) h = (h ^ (uint64_t) (at(t) + 1)) * 1099511628211ull;
        // after a parameter the call mostly goes on, as a model's would (else nearly every call gives its grammar up)
        const bool more = !ctx.empty() && vocab[at(ctx.back())] == "</atem:parameter>" && (h >> 40) % 8;
        std::vector<float> lg(vocab.size());
        for (size_t t = 0; t < vocab.size(); ++t) {
            uint64_t x = (h ^ (uint64_t) t * 0x9E3779B97F4A7C15ull);
            x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
            if (vocab[t].size() > 1) x >>= 4;
            if (more && (vocab[t] == "</atem:invoke>" || vocab[t] == "<atem:parameter name=\"")) x >>= 24;
            lg[t] = -(float) ((double) x / 1.8446744073709552e19);
        }
        return lg;
    }
};
struct SimSampler {   // greedy
    Sim & v;
    std::unique_ptr<Gram> g;
    bool set_tool_grammar(const Sim &, const std::string & text) { g.reset(new Gram(text)); return (bool) *g; }
    int topk_needed() const { return 1; }
    int32_t best(const std::vector<float> & lg) const { return v.ids[std::max_element(lg.begin(), lg.end()) - lg.begin()]; }
    int32_t sample(const float * lg) { return best(std::vector<float>(lg, lg + v.vocab.size())); }
    int32_t sample_topk(const int32_t * ids, const float *, int) { return ids[0]; }
    bool allowed(int32_t t) const { if (t == gl::tok::kEot) return g->may_end(); Gram n = *g; return n.take(v.piece(t, true)); }
    int32_t sample_allowed(const float * lg, int32_t refused) {   // the best one
        std::vector<int> o;
        for (size_t t = 0; t < v.vocab.size(); ++t) o.push_back((int) t);
        std::sort(o.begin(), o.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        for (int t : o) if (allowed(v.ids[t])) return v.ids[t];
        ++v.stuck;
        return refused;
    }
    void accept(int32_t t) { if (g && t != gl::tok::kEot) g->take(v.piece(t, true)); }
};
struct SimReply {
    std::vector<int32_t> out, state;   // the reply; the tokens the state holds after it
    int wraps = 0, most = 0;           // closed at the budget, how often and at how many tokens
    bool released = false;
    bool operator==(const SimReply & o) const { return out == o.out && state == o.state && wraps == o.wraps && most == o.most && released == o.released; }
};
static SimReply sim_reply(Sim & v, const std::string & grammar, uint64_t seed, int budget, const std::vector<int32_t> & wrap, int width, int max_new) {
    SimReply r;
    SimSampler smp{v, nullptr};
    GlReply<Sim, SimSampler> rp(v, smp, false);
    if (!grammar.empty()) rp.grammar(grammar);
    if (budget) rp.budget(max_new, budget, grammar.empty() ? "self" : "", wrap);   // no grammar: the header would be noise
    std::mt19937 rng(7);
    std::vector<int32_t> ids(1 + width);
    std::vector<float> lg;
    // the rows of a pass: row i after what the state held before it and the tokens fed up to i
    std::vector<std::vector<int32_t>> ctx;
    const GlRows rows{ids.data(), nullptr, nullptr, [&](int i) { lg = v.logits(seed, ctx[i]); return (const float *) lg.data(); }};
    const auto rows_in = [&] { if (rp.topk() == 1) for (size_t i = 0; i < ctx.size(); ++i) ids[i] = smp.best(v.logits(seed, ctx[i])); };
    const auto draw = [&] { ctx.assign(1, r.state); rows_in(); return rp.draw(rows, 0); };
    const auto take = [&](int32_t y) { if (rp.ends(y)) return false; r.out.push_back(y); return (int) r.out.size() < max_new; };
    int32_t pend = draw();
    bool live = take(pend);
    while (live) {
        if (rp.due()) {
            const std::vector<int32_t> c = rp.close(pend, max_new - (int) r.out.size());
            if (!c.empty()) {
                ++r.wraps;
                r.most = rp.think_tokens();
                r.state.insert(r.state.end(), c.begin(), c.end());
                for (size_t k = 1; k < c.size() && live; ++k) { rp.note(c[k]); live = take(c[k]); }
                if (live) live = take(pend = draw());
                if (!live) break;
            }
        }
        std::vector<int32_t> d;
        ctx.assign(1, r.state);
        ctx[0].push_back(pend);
        while ((int) d.size() < width) {
            d.push_back(rng() % 8 ? smp.best(v.logits(seed, ctx.back())) : v.ids[rng() % v.ids.size()]);
            ctx.push_back(ctx.back());
            ctx.back().push_back(d.back());
        }
        rows_in();
        int32_t next;
        const int a = rp.verify(rows, d.data(), (int) d.size(), next);
        r.state = ctx[a];
        for (int j = 0; j < a && live; ++j) live = take(d[j]);
        if (live) live = take(pend = next);
    }
    r.released = rp.released();
    return r;
}

static void test_speculation() {
    printf("[5] the same reply with and without drafts, under a grammar and a thinking budget\n");
    Sim v;
    for (const char * s : {"<|eot|>", "<|eom|>", "<|start|>", "<|message|>", "assistant", " to", "=self", "=user", "=Read", "=commentary", "a", "b\n", " ", "<", "|",
                           "<atem:function_calls>", "<atem:invoke name=\"", "Read", "\">", "<atem:parameter name=\"", "path", "limit", "</atem:parameter>", "</atem:invoke>", "</atem:function_calls>",
                           "{", "}", "\"", ":", "1", "2", "ok", "\n\nEnough."}) v.vocab.push_back(s);
    std::string one;   // every character of these as a token of its own: a real vocabulary has them all
    for (auto & x : v.vocab) one += x;
    std::sort(one.begin(), one.end());
    one.erase(std::unique(one.begin(), one.end()), one.end());
    for (char c : one) if (v.find(std::string(1, c)) < 0) v.vocab.push_back(std::string(1, c));
    for (size_t i = 0; i < v.vocab.size(); ++i)
        v.ids.push_back(v.vocab[i] == "<|eot|>" ? gl::tok::kEot : v.vocab[i] == "<|eom|>" ? gl::tok::kEom : v.vocab[i] == "<|start|>" ? gl::tok::kStart : v.vocab[i] == "<|message|>" ? gl::tok::kMessage : (int32_t) i);
    const json tools = json::array({grammar_tools()[0]});
    gl::GrammarOptions o, rq;
    rq.required = true;
    const json schema = json::parse(R"({"type":"object","properties":{"ok":{"type":"integer"}},"required":["ok"],"additionalProperties":false})");
    const std::string gs[4] = {"", gl::tool_grammar(tools, o, to_gbnf), gl::tool_grammar(tools, rq, to_gbnf), gl::json_grammar(schema, "", to_gbnf)};
    const auto id = [&](std::initializer_list<const char *> l) { std::vector<int32_t> r; for (auto s : l) r.push_back(v.ids[v.find(s)]); return r; };
    const std::vector<int32_t> open = id({"\n\nEnough.", "<|eom|>", "<|start|>", "assistant"}), user = id({"\n\nEnough.", "<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>"});
    int differ = 0, wrapped = 0, over = 0, bad = 0, past = 0, released = 0, ended[4] = {};
    for (int k = 0; k < 4; ++k)
        for (uint64_t seed = 1; seed <= 25; ++seed)
            for (int budget : {0, 5}) {
                const auto & wrap = k == 3 ? user : open;
                const SimReply plain = sim_reply(v, gs[k], seed * 7919, budget, wrap, 0, 120);
                for (int width : {1, 4, 15}) {
                    const SimReply r = sim_reply(v, gs[k], seed * 7919, budget, wrap, width, 120);
                    differ += r.out != plain.out || r.wraps != plain.wraps || r.most != plain.most || r.released != plain.released;
                    past += std::count(r.state.begin(), r.state.end(), gl::tok::kEot) > 0;
                    differ += r.out.size() < 120 && r.state != plain.state;   // it ended by itself: the same state too
                }
                wrapped += plain.wraps;
                over += plain.wraps > 1 || (plain.wraps && plain.most != budget);
                released += plain.released;
                if (plain.out.size() < 120) {
                    ++ended[k];
                    if (k && !plain.released) {   // a whole reply of the grammar
                        std::string s;
                        for (int32_t t : plain.out) s += v.piece(t, true);
                        bad += run(gs[k], s) != WHOLE;
                    }
                }
            }
    printf("  %d replies closed at the budget, %d gave the grammar up; ended by themselves: %d free, %d tools, %d required, %d JSON\n",
           wrapped, released, ended[0], ended[1], ended[2], ended[3]);
    CHECK(differ == 0, "%d replies differ with drafts", differ);
    CHECK(past == 0, "%d replies have the stop token in the state", past);
    CHECK(wrapped >= 20 && over == 0, "closed %d times, %d not at the budget or twice", wrapped, over);
    CHECK(v.stuck == 0, "%d draws with nothing allowed", v.stuck);
    CHECK(released > 0, "no reply gave its grammar up");
    CHECK(ended[0] > 0 && ended[1] > 0 && ended[2] > 0 && ended[3] > 0 && bad == 0, "%d ended outside the grammar", bad);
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
    test_json_grammar();
    test_tool_grammar();
    test_speculation();
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
