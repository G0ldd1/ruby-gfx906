#include <random>
#include "text.h"
#include "llama.h"
#include "common.h"
#include "prompt_runs.h"
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cctype>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include "gguf.h"

namespace g9 {

static bool read_regular_file(const std::string & path, std::string & out) {
    struct stat sb{};
    if (stat(path.c_str(), &sb) != 0 || !S_ISREG(sb.st_mode)) return false;
    std::ifstream fp(path, std::ios::binary);
    if (!fp) return false;
    std::ostringstream ss;
    ss << fp.rdbuf();
    out = ss.str();
    return true;
}

std::string Text::resolve_chat_template(const std::string & spec, bool is_file, std::string * label) {
    if (spec.empty()) return "";
    std::string out;
    if (is_file) {
        if (!read_regular_file(spec, out) || out.empty())
            throw std::runtime_error("Text: cannot read chat template file: " + spec);
        if (label) *label = spec;
        return out;
    }
    const bool looks_inline = spec.find('\n') != std::string::npos ||
                              spec.find("{{") != std::string::npos ||
                              spec.find("{%") != std::string::npos;
    if (!looks_inline) {
        if (read_regular_file(spec, out)) {
            if (out.empty()) throw std::runtime_error("Text: chat template file is empty: " + spec);
            if (label) *label = spec;
            return out;
        }
        const bool looks_path = spec.find('/') != std::string::npos ||
                                (spec.size() > 6 && spec.compare(spec.size() - 6, 6, ".jinja") == 0);
        if (looks_path)
            throw std::runtime_error("Text: chat template file not found: " + spec);
        // a word that is neither: llama.cpp would take it as the template's text and send it to the model for every chat
        if (spec != "chatml")
            throw std::runtime_error("Text: unknown chat template '" + spec.substr(0, 64) + "': give a Jinja file, the template's own text, or chatml");
    }
    if (label) *label = (!looks_inline && spec.size() <= 64) ? spec : "inline";
    return spec;
}

Text::Text(const std::string & path, const std::string & chat_template_override) {
    static bool inited = false;
    if (!inited) { llama_backend_init(); llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN) fputs(t, stderr); }, nullptr); inited = true; }
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    // the vendored llama.cpp knows inkling2 but not its looped variant; the vocabulary and template are the same
    // (tokenizer.* keys, no arch prefix), and a vocab-only load reads nothing arch-specific, so load it as inkling2
    std::vector<llama_model_kv_override> ov;
    {
        gguf_init_params gp = {true, nullptr};
        if (gguf_context * g = gguf_init_from_file(path.c_str(), gp)) {
            const int64_t k = gguf_find_key(g, "general.architecture");
            const std::string arch = k < 0 ? "" : gguf_get_val_str(g, k);
            const char * vocab_arch = arch == "inkling2_loop" ? "inkling2" :
                                      arch == "clef2" ? "qwen35" :
                                      arch == "nemochonk" || arch == "dory2" ? "nemotron_h_moe" : nullptr;
            if (vocab_arch) {
                llama_model_kv_override o{};
                o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
                snprintf(o.key, sizeof(o.key), "general.architecture");
                snprintf(o.val_str, sizeof(o.val_str), "%s", vocab_arch);
                ov.push_back(o);
            }
            // the vocabulary is in file 1: the other parts are not opened (a Qwen4 n-gram table may be elsewhere: G9_PLE)
            if (const int64_t n = gguf_find_key(g, "split.count"), i = gguf_find_key(g, "split.no");
                n >= 0 && (i < 0 || (gguf_get_kv_type(g, i) == GGUF_TYPE_UINT16 && gguf_get_val_u16(g, i) == 0))) {
                llama_model_kv_override o{};
                o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
                snprintf(o.key, sizeof(o.key), "split.count");
                o.val_i64 = 1;
                ov.push_back(o);
            }
            if (!ov.empty()) ov.push_back(llama_model_kv_override{});   // terminator: empty key
            gguf_free(g);
        }
    }
    if (!ov.empty()) mp.kv_overrides = ov.data();
    model_ = llama_model_load_from_file(path.c_str(), mp);
    if (!model_) throw std::runtime_error("Text: could not load vocab from " + path);
    vocab_ = llama_model_get_vocab(model_);
    std::string tmpl_src;
    if (!chat_template_override.empty()) {
        tmpl_src = resolve_chat_template(chat_template_override, false, &tmpl_label_);
    } else if (const char * tf = getenv("G9_CHAT_TEMPLATE_FILE"); tf && *tf) {
        tmpl_src = resolve_chat_template(tf, true, &tmpl_label_);
    } else if (const char * ts = getenv("G9_CHAT_TEMPLATE"); ts && *ts) {
        tmpl_src = resolve_chat_template(ts, false, &tmpl_label_);
    }
    tmpl_ = common_chat_templates_init(model_, tmpl_src).release();
    if (!tmpl_src.empty()) {
        fprintf(stderr, "g9: chat template override active: %s (%zu bytes)\n", tmpl_label_.c_str(), tmpl_src.size());
    }
}

Text::~Text() {
    if (tmpl_) common_chat_templates_deleter()(tmpl_);
    if (model_) llama_model_free(model_);
}

std::vector<int32_t> Text::tokenize(const std::string & s, bool add_special, bool parse_special) const {
    return common_tokenize(vocab_, s, add_special, parse_special);
}

std::string Text::piece(int32_t tok, bool special) const { return common_token_to_piece(vocab_, tok, special); }
bool Text::is_eog(int32_t tok) const { return llama_vocab_is_eog(vocab_, tok); }
int Text::n_vocab() const { return llama_vocab_n_tokens(vocab_); }

std::vector<int32_t> Text::chat_tokens(const std::vector<ChatMsg> & msgs, bool add_gen, bool thinking, std::string * rendered) const {
    const common_chat_params p = chat_params(msgs, add_gen, thinking);
    if (rendered) *rendered = p.prompt.str();
    return prompt_tokens(p);
}

common_chat_params Text::chat_params(const std::vector<ChatMsg> & msgs, bool add_gen, bool thinking) const {
    common_chat_templates_inputs in;
    for (auto & m : msgs) {
        common_chat_msg cm;
        cm.role = m.role;
        cm.content = m.content;
        in.messages.push_back(cm);
    }
    in.add_generation_prompt = add_gen;
    in.use_jinja = true;
    in.enable_thinking = thinking;
    if (!thinking && inkling_chat()) in.chat_template_kwargs["reasoning_effort"] = "0";   // the template ignores enable_thinking
    return common_chat_templates_apply(tmpl_, in);
}

static const std::pair<const char *, int> k_effort_ladder[] = {
    {"none", 0}, {"off", 0}, {"minimal", 1}, {"low", 2}, {"medium", 3}, {"high", 4}, {"xhigh", 5}, {"max", 5}};

static int effort_level(const std::string & v) {
    for (auto & e : k_effort_ladder) if (v == e.first) return e.second;
    if (v == "disabled") return 0;
    if (v == "maximum" || v == "extreme") return 5;
    return -1;
}

const std::vector<std::string> & Text::effort_values() const {
    std::call_once(effort_once_, [this] {
        if (inkling_chat() || common_chat_templates_source(tmpl_).find("reasoning_effort") == std::string::npos) return;
        for (auto & e : k_effort_ladder) {
            common_chat_templates_inputs in;
            common_chat_msg m;
            m.role = "user";
            m.content = "hi";
            in.messages.push_back(m);
            in.add_generation_prompt = true;
            in.use_jinja = true;
            in.enable_thinking = e.second > 0;
            in.chat_template_kwargs["reasoning_effort"] = std::string("\"") + e.first + "\"";
            try { common_chat_templates_apply(tmpl_, in); efforts_.push_back(e.first); } catch (const std::exception &) {}
        }
    });
    return efforts_;
}

EffortPick Text::effort_for(const std::string & want) const {
    std::string w = want;
    for (auto & c : w) c = (char) tolower((unsigned char) c);
    const int lv = effort_level(w);
    if (lv < 0) throw std::invalid_argument("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max");
    const auto & ok = effort_values();
    EffortPick p;
    if (lv == 0) {   // thinking off; pass the template's own word for it when it has one (Qwen4: off)
        p.off = true;
        for (auto & v : ok) if (effort_level(v) == 0) { p.value = v; break; }
        return p;
    }
    int best = -1;
    for (auto & v : ok) {   // the nearest level the template takes; a tie goes to the higher one
        const int l = effort_level(v);
        if (l <= 0) continue;
        if (best < 0 || std::abs(l - lv) < std::abs(best - lv) || (std::abs(l - lv) == std::abs(best - lv) && l > best)) { best = l; p.value = v; }
    }
    return p;
}

bool Text::inkling_chat() const {
    const std::string s = common_chat_templates_source(tmpl_);
    return s.find("<|content_thinking|>") != std::string::npos && s.find("reasoning_effort") != std::string::npos;
}

// end of the JSON value at s[i] (after leading whitespace): one past it, npos if s ends first; *bad: it is malformed
static size_t ink_json_end(const std::string & s, size_t i, bool * bad) {
    *bad = false;
    while (i < s.size() && isspace((unsigned char) s[i])) ++i;
    if (i >= s.size()) return std::string::npos;
    const char c = s[i];
    if (c != '{' && c != '[' && c != '"') {   // a scalar ends at a delimiter, so not at the end of s
        size_t j = i;
        while (j < s.size() && (isalnum((unsigned char) s[j]) || s[j] == '-' || s[j] == '+' || s[j] == '.')) ++j;
        if (j == i) *bad = true;
        return j < s.size() || j == i ? j : std::string::npos;
    }
    int depth = 0;
    bool str = false;
    for (size_t j = i; j < s.size(); ++j) {
        const char x = s[j];
        if (str) {
            if (x == '\\') ++j;
            else if (x == '"') { str = false; if (depth == 0) return j + 1; }
        } else if (x == '"') str = true;
        else if (x == '{' || x == '[') ++depth;
        else if (x == '}' || x == ']') { if (--depth <= 0) { if (depth < 0) *bad = true; return j + 1; } }
    }
    return std::string::npos;
}

// the JSON of one <|content_invoke_tool_json|> block, so far. The call is known once the JSON's "name" is
// (the template writes {"name":"NAME","args":{...}}); from then on it only grows (streaming diffs need that): args
// = the raw args text so far. Returns false while nothing can be said yet (partial) or when the block is no call.
static bool ink_tool_call(const std::string & body, common_chat_tool_call & tc) {
    size_t i = 0;
    auto ws = [&]() { while (i < body.size() && isspace((unsigned char) body[i])) ++i; };
    auto lit = [&](const char * t) {   // 1: matched, 0: body ended inside it, -1: mismatch
        ws();
        for (size_t k = 0; t[k]; ++k, ++i) {
            if (i >= body.size()) return 0;
            if (body[i] != t[k]) return -1;
        }
        return 1;
    };
    if (lit("{") != 1 || lit("\"name\"") != 1 || lit(":") != 1) return false;
    ws();
    bool bad = false;
    const size_t ne = ink_json_end(body, i, &bad);
    if (ne == std::string::npos || bad || body[i] != '"') return false;
    try { tc.name = common_json::parse(body.substr(i, ne - i)).get<std::string>(); } catch (const std::exception &) { return false; }
    i = ne;
    tc.arguments.clear();
    if (lit(",") != 1 || lit("\"args\"") != 1 || lit(":") != 1) return true;   // the name alone, so far
    ws();
    const size_t ae = ink_json_end(body, i, &bad);
    tc.arguments = body.substr(i, ae == std::string::npos ? std::string::npos : ae - i);
    return true;
}

// the whole block, closed, that ink_tool_call could not read (keys in another order, say): the call if the JSON has a
// string "name" and an "args" object, else false
static bool ink_tool_call_any(const std::string & body, common_chat_tool_call & tc) {
    try {
        const common_json j = common_json::parse(body);
        if (!j.is_object() || !j.contains("name") || !j.at("name").is_string()) return false;
        tc.name = j.at("name").get<std::string>();
        tc.arguments = j.contains("args") ? j.at("args").dump() : "{}";
        return true;
    } catch (const std::exception &) { return false; }
}

common_chat_msg Text::inkling_parse(const std::string & text, bool tools, bool partial, size_t * end_at) {
    if (end_at) *end_at = std::string::npos;
    static const std::string H = "<|message_model|>", TH = "<|content_thinking|>", TX = "<|content_text|>",
                             TJ = "<|content_invoke_tool_json|>", END = "<|end_message|>";
    common_chat_msg m;
    m.role = "assistant";
    enum { OUT, HEAD, THINK, CONTENT, TOOL } st = OUT;
    std::string label, body;   // HEAD: the text after the header; TOOL: the label and the JSON so far
    auto sink = [&](const std::string & s) {
        if (st == THINK) m.reasoning_content += s;
        else if (st == HEAD) label += s;
        else if (st == TOOL) body += s;
        else m.content += s;
    };
    auto close_tool = [&](bool closed) {   // a tool block ends (or the text does, inside one)
        common_chat_tool_call tc;
        if (tools && (ink_tool_call(body, tc) || ((closed || !partial) && ink_tool_call_any(body, tc)))) m.tool_calls.push_back(tc);
        else if (!partial || closed || !tools) m.content += label + TJ + body + (closed ? END : "");   // not a call: as text
        label.clear(); body.clear();
    };
    size_t i = 0;
    while (i < text.size()) {
        const size_t p = text.find("<|", i);
        if (p == std::string::npos) {   // partial: a last '<' may start a control token
            sink(text.substr(i, text.size() - i - (partial && text.back() == '<' ? 1 : 0)));
            break;
        }
        sink(text.substr(i, p - i));
        auto at = [&](const std::string & t) { return text.compare(p, t.size(), t) == 0; };
        if (at(TH) || at(TX) || at(TJ)) {
            const bool tj = at(TJ);
            if (st == TOOL) close_tool(true);   // a block token inside an open tool block: that block is over
            if (!tj) { m.content += label; label.clear(); }   // a name before a thinking or text block: kept as text
            i = p + (at(TH) ? TH.size() : at(TX) ? TX.size() : TJ.size());
            st = at(TH) ? THINK : at(TX) ? CONTENT : TOOL;
        } else if (at(END)) {
            if (st == TOOL) close_tool(true);
            else if (st == HEAD) { m.content += label; label.clear(); }
            st = OUT; i = p + END.size();
            if (end_at) *end_at = i;
        } else if (at(H)) {
            if (st == TOOL) close_tool(true);   // a header inside an open tool block: that block is over
            else if (st == HEAD) { m.content += label; label.clear(); }
            st = HEAD; i = p + H.size();
        } else if (partial && text.find("|>", p) == std::string::npos) {
            break;   // a control token cut off at the end: wait for the rest
        } else { sink("<|"); i = p + 2; }
    }
    if (st == TOOL) close_tool(false);
    else if (st == HEAD && !partial) m.content += label;
    return m;
}

// The rendered prompt is tokenized as one text, as upstream and the model's own tokenizer do, except that a user part
// holding special-token text (an injected <|im_end|>, a <tool_call> pasted into a message) is tokenized on its own as
// plain text, with the runs either side of it tokenized apart. 2.1.3 tokenized every part on its own, so a BPE merge
// across a part's edge never happened: the function name in a tool call of the history read '=' 'bash' where the
// tokenizer gives '=b' 'ash' (checked against the Hugging Face tokenizer, Qwen3.8-Flash-Next). G9_PROMPT_WHOLE=0: every
// part on its own, as before.
// G9_TOK_CACHE (default 16 runs, 0 off): a chat prompt is the conversation so far plus the new turns, and tokenizing
// all of it again was most of a follow-up's time before its read (80K tokens: 42-60 ms of a 1-token read's ~75 ms
// prepare). The last N runs tokenized with parse_special are kept; a run sharing a prefix with one reuses that one's
// tokens up to a control token (<|im_end|>, <|im_start|> ..) that starts at least S bytes before the texts differ (S:
// one more than the longest special token text), and only the text from there is tokenized. Exact: llama.cpp splits
// the text at every special token before BPE (tokenizer_st_partition) and each piece between them is tokenized on its
// own, so the tokens before a control token depend only on the text before it, which is the same; a special token that
// overlapped the cut in one text and not the other would have to reach past where they differ, longer than S. A run is kept only when its tokens' pieces add up to its text byte for byte (BPE vocab, no
// whitespace stripped around a special token, no EOS added), so a token's byte offset in it is known.
// G9_TOK_CACHE_CHECK=1: every cached result is compared with a whole tokenization (mismatches print; the whole one is used).
namespace {
struct TokRun { bool first; std::string text; std::vector<int32_t> toks; };
struct TokCache {
    std::mutex mu;
    std::list<TokRun> runs;              // most recent first
    std::vector<int32_t> len;            // piece bytes a token (special = true)
    std::vector<uint8_t> ctl;            // control token
    size_t safe = 0;                     // the longest text of a token the pre-split looks for, + 1
    long hits = 0, miss = 0;
};
}
static std::vector<int32_t> tok_cached(const llama_vocab * vocab, const std::string & s, bool first) {
    static const int cap = getenv("G9_TOK_CACHE") ? atoi(getenv("G9_TOK_CACHE")) : 16;
    static const bool check = getenv("G9_TOK_CACHE_CHECK") && atoi(getenv("G9_TOK_CACHE_CHECK")) != 0;
    if (cap <= 0 || llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_BPE || llama_vocab_get_add_eos(vocab) || s.size() < 4096)
        return common_tokenize(vocab, s, first, true);
    static TokCache tc;
    const int b0 = first && llama_vocab_get_add_bos(vocab) ? 1 : 0;   // a BOS first: not in the text
    std::vector<int32_t> head;
    size_t cut = 0;
    {
        std::lock_guard<std::mutex> lk(tc.mu);
        if (tc.len.empty()) {
            const int n = llama_vocab_n_tokens(vocab);
            tc.len.resize(n); tc.ctl.resize(n);
            for (int id = 0; id < n; ++id) {
                tc.len[id] = (int32_t) common_token_to_piece(vocab, id, true).size();
                const int a = llama_vocab_get_attr(vocab, id);
                tc.ctl[id] = (a & LLAMA_TOKEN_ATTR_CONTROL) ? 1 : 0;
                if (a & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN))
                    if (const char * x = llama_vocab_get_text(vocab, id)) tc.safe = std::max(tc.safe, strlen(x) + 1);
            }
        }
        auto best = tc.runs.end();
        size_t blcp = 0;
        for (auto it = tc.runs.begin(); it != tc.runs.end(); ++it) {
            if (it->first != first) continue;
            const size_t m = std::min(it->text.size(), s.size());
            if (m <= blcp || memcmp(it->text.data(), s.data(), std::min<size_t>(m, 256)) != 0) continue;
            const size_t l = (size_t) (std::mismatch(s.begin(), s.begin() + m, it->text.begin()).first - s.begin());
            if (l > blcp) { blcp = l; best = it; }
        }
        const size_t SAFE = tc.safe;
        if (best != tc.runs.end() && blcp >= SAFE) {
            // the last control token of the kept run that starts at or before blcp - SAFE
            const std::vector<int32_t> & t = best->toks;
            size_t off = 0, ci = 0, coff = 0;
            for (size_t i = b0; i < t.size() && off + SAFE <= blcp; off += tc.len[t[i]], ++i)
                if (tc.ctl[t[i]]) { ci = i; coff = off; }
            if (ci > 0 && coff > 0 && memcmp(best->text.data() + coff, common_token_to_piece(vocab, t[ci], true).data(), tc.len[t[ci]]) == 0) {
                head.assign(t.begin(), t.begin() + ci);
                cut = coff;
            }
            tc.runs.splice(tc.runs.begin(), tc.runs, best);
        }
        if (cut) ++tc.hits; else ++tc.miss;
    }
    std::vector<int32_t> out;
    if (cut) {
        out = std::move(head);
        const auto tail = common_tokenize(vocab, s.substr(cut), false, true);
        out.insert(out.end(), tail.begin(), tail.end());
        if (check) {
            auto whole = common_tokenize(vocab, s, first, true);
            if (whole != out) {
                fprintf(stderr, "g9 tok cache: MISMATCH (%zu chars, cut at %zu: %zu tokens vs %zu whole); the whole tokenization is used\n",
                        s.size(), cut, out.size(), whole.size());
                out = std::move(whole);
            } else fprintf(stderr, "g9 tok cache: check ok (%zu chars, %zu tokens, %zu of them reused)\n", s.size(), out.size(), out.size() - tail.size());
        }
    } else out = common_tokenize(vocab, s, first, true);
    // keep the run if its pieces cover its text exactly
    size_t sum = 0;
    for (size_t i = b0; i < out.size(); ++i) sum += (size_t) tc.len[out[i]];
    if (sum == s.size()) {
        std::lock_guard<std::mutex> lk(tc.mu);
        if (!tc.runs.empty() && tc.runs.front().first == first && s.compare(0, tc.runs.front().text.size(), tc.runs.front().text) == 0 &&
            tc.runs.front().text.size() <= s.size())
            tc.runs.pop_front();   // this run extends the one it reused: keep only the longer
        tc.runs.push_front(TokRun{first, s, out});
        while ((int) tc.runs.size() > cap) tc.runs.pop_back();
    }
    return out;
}

std::vector<int32_t> Text::prompt_tokens(const common_chat_params & p) const {
    std::vector<int32_t> out;
    bool first = true;
    prompt_runs(vocab_, p, nullptr, [&](const std::string & s, bool parse, const std::vector<int32_t> * plain) {
        if (plain) {
            if (first && llama_vocab_get_add_bos(vocab_)) out.push_back(llama_vocab_bos(vocab_));
            out.insert(out.end(), plain->begin(), plain->end());
        } else {
            auto t = parse ? tok_cached(vocab_, s, first) : common_tokenize(vocab_, s, first, parse);
            out.insert(out.end(), t.begin(), t.end());
        }
        first = false;
    }, []() {});
    return out;
}

Sampler::Sampler(const SamplerParams & p, int n_vocab) : n_vocab_(n_vocab) {
    chain_ = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (p.penalties()) {   // first, so greedy / top-k see the penalised logits; accept() feeds it the reply's tokens
        pen_ = true;
        llama_sampler_chain_add(chain_, llama_sampler_init_penalties(n_vocab, p.pen_window(), p.rep_pen,
                                                                     p.freq_pen, p.pres_pen));
    }
    if (p.temp <= 0.f) {
        llama_sampler_chain_add(chain_, llama_sampler_init_greedy());
    } else {
        if (p.top_k > 0) llama_sampler_chain_add(chain_, llama_sampler_init_top_k(p.top_k));
        if (p.top_p < 1.f) llama_sampler_chain_add(chain_, llama_sampler_init_top_p(p.top_p, 1));
        if (p.min_p > 0.f) llama_sampler_chain_add(chain_, llama_sampler_init_min_p(p.min_p, 1));
        llama_sampler_chain_add(chain_, llama_sampler_init_temp(p.temp));
        ctr_ = true;   // the draw itself: draw_ctr
        seed_ = p.seed == 0xFFFFFFFFu ? ((uint64_t) std::random_device{}() << 32 | std::random_device{}()) : p.seed;
    }
    temp_ = p.temp; top_p_ = p.top_p; min_p_ = p.min_p; top_k_ = p.top_k;
    k_need_ = p.temp <= 0.f ? 1 : p.top_k > 0 && p.top_k <= 64 ? p.top_k : 0;
    if (pen_ && k_need_ <= 48 && !getenv("G9_NO_TOPK")) pen_need_ = k_need_;   // topk_try / sample_top
    if (pen_) win_max_ = (size_t) p.pen_window();
    raise_ = win_max_ > 0 && !p.pen_lowers();
    if (getenv("G9_NO_TOPK") || pen_) k_need_ = 0;   // a penalty can drop a top-k token, so the chain needs them all
}

Sampler::~Sampler() { if (chain_) llama_sampler_free(chain_); if (gmr_) llama_sampler_free(gmr_); }

// llama.cpp refuses a grammar with a repeat of more than 2000 as a minimum (a JSON schema's minLength 3000): x{3000,} is written
// as x{2000}x{1000,}, which means the same. A grammar without one comes back as it is.
static std::string split_repeats(const std::string & g) {
    constexpr size_t MAX = 2000, LIMIT = 100000;
    std::string out;
    size_t atom = std::string::npos;      // where the last whole item starts in out
    std::vector<size_t> open;             // the items that open groups start
    for (size_t i = 0; i < g.size();) {
        const char c = g[i];
        if (c == '#') { while (i < g.size() && g[i] != '\n') out += g[i++]; continue; }
        if (c == '"' || c == '[') {
            const char end = c == '"' ? '"' : ']';
            atom = out.size(); out += g[i++];
            while (i < g.size() && g[i] != end) { if (g[i] == '\\' && i + 1 < g.size()) out += g[i++]; out += g[i++]; }
            if (i < g.size()) out += g[i++];
            continue;
        }
        if (c == '(') { open.push_back(out.size()); out += g[i++]; continue; }
        if (c == ')') { if (!open.empty()) { atom = open.back(); open.pop_back(); } out += g[i++]; continue; }
        if (isalnum((unsigned char) c) || c == '-' || c == '_') {
            atom = out.size();
            while (i < g.size() && (isalnum((unsigned char) g[i]) || g[i] == '-' || g[i] == '_')) out += g[i++];
            continue;
        }
        if (c == '{' && atom != std::string::npos) {
            const size_t e = g.find('}', i);
            unsigned long long lo = 0, hi = 0; int n = 0;
            const std::string b = e == std::string::npos ? "" : g.substr(i + 1, e - i - 1);
            const bool range = b.find(',') != std::string::npos;
            const int got = range ? sscanf(b.c_str(), "%llu , %llu%n", &lo, &hi, &n) : sscanf(b.c_str(), "%llu", &lo);
            if (got >= 1 && lo > MAX && lo <= LIMIT && (got < 2 || hi >= lo)) {
                const std::string x = out.substr(atom);
                out.resize(atom);
                for (; lo > MAX; lo -= MAX, hi -= got == 2 ? MAX : 0) out += x + "{2000} ";
                out += x + "{" + std::to_string(lo) + (range ? "," : "") + (got == 2 ? std::to_string(hi) : "") + "}";
                i = e + 1;
                continue;
            }
        }
        out += g[i++];
    }
    return out;
}

bool Sampler::set_tool_grammar(const Text & tx, const common_chat_params & p) {
    if (p.grammar.empty()) return false;
    const std::string grammar = split_repeats(p.grammar);
    if (!p.grammar_lazy) {   // response_format: the whole answer (after any thinking) follows the grammar
        gmr_ = llama_sampler_init_grammar(llama_model_get_vocab(tx.model()), grammar.c_str(), "root");
        if (!gmr_) { fprintf(stderr, "g9: the response_format grammar did not parse: sampling without it\n"); return false; }
    }
    std::vector<std::string> pats;
    std::vector<llama_token> toks;
    for (const auto & t : p.grammar_triggers) {
        if (t.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) { toks.push_back(t.token); continue; }
        if (t.type != COMMON_GRAMMAR_TRIGGER_TYPE_WORD) { pats.push_back(t.value); continue; }
        const auto v = tx.tokenize(t.value, false, true);
        if (v.size() == 1) { toks.push_back(v[0]); continue; }   // a control token has no piece to match as a word
        std::string e;
        for (char c : t.value) { if (strchr(".^$|()*+?[]{}\\", c)) e += '\\'; e += c; }
        pats.push_back(e);
    }
    std::vector<const char *> pc;
    for (auto & s : pats) pc.push_back(s.c_str());
    if (p.grammar_lazy) {
        gmr_ = llama_sampler_init_grammar_lazy_patterns(llama_model_get_vocab(tx.model()), grammar.c_str(), "root",
                                                        pc.data(), pc.size(), toks.data(), toks.size());
        if (!gmr_) { fprintf(stderr, "g9: the tool-call grammar did not parse: sampling without it\n"); return false; }
    }
    auto one = [&](const char * s) { const auto v = tx.tokenize(s, false, true); return v.size() == 1 ? v[0] : -1; };
    think_start_ = one("<think>");
    think_end_ = one("</think>");
    const size_t a = p.generation_prompt.rfind("<think>"), b = p.generation_prompt.rfind("</think>");
    in_think_ = a != std::string::npos && (b == std::string::npos || b < a);   // the template opened the thinking
    // a grammar that is not lazy, after a prompt that neither opened nor closed the thinking: the model may open it
    think_first_ = !p.grammar_lazy && a == std::string::npos && b == std::string::npos && think_start_ >= 0;
    tx_ = &tx;
    xml_ = p.grammar.find("<parameter=") != std::string::npos;
    in_call_ = false;
    return true;
}

bool Sampler::allowed(int32_t tok) const {
    if (!constrained()) return true;
    if (think_first_ && tok == think_start_) return true;
    llama_token_data d{tok, 0.f, 0.f};
    llama_token_data_array a{&d, 1, -1, false};
    llama_sampler_apply(gmr_, &a);
    return d.logit > -INFINITY;
}

llama_token_data * Sampler::cand_buf(size_t n) {
    const size_t bytes = sizeof(llama_token_data) * std::max<size_t>(n, 1);
    if (cand_.size() < bytes) cand_.resize(bytes);
    return (llama_token_data *) cand_.data();
}

int Sampler::topk_allowed(const float * logits, int k, int32_t * ids, float * vals) {
    auto * c = cand_buf((size_t) n_vocab_);
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(gmr_, &a);
    auto * end = std::partition(c, c + n_vocab_, [](const llama_token_data & d) { return d.logit > -INFINITY; });
    const int n = (int) std::min<ptrdiff_t>(k, end - c);
    std::partial_sort(c, c + n, end, [](const llama_token_data & x, const llama_token_data & y) { return x.logit > y.logit; });
    for (int i = 0; i < n; ++i) { ids[i] = c[i].id; vals[i] = c[i].logit; }
    return n;
}

int32_t Sampler::sample_allowed(const float * logits, int32_t refused) {
    static const bool full = !getenv("G9_GRAMMAR_FULL") || atoi(getenv("G9_GRAMMAR_FULL")) != 0;
    if (k_need_ > 0 || !full) {
        int32_t ids[64]; float vals[64];
        const int n = topk_allowed(logits, 64, ids, vals);
        return n ? sample_topk(ids, vals, n) : refused;
    }
    auto * c = cand_buf((size_t) n_vocab_);
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(gmr_, &a);
    size_t n = 0;   // in id order, as sample() has them
    for (int i = 0; i < n_vocab_; ++i) if (c[i].logit > -INFINITY) c[n++] = c[i];
    if (!n) return refused;
    a = {c, n, -1, false};
    llama_sampler_apply(chain_, &a);
    return ctr_ ? draw_ctr(a) : a.data[a.selected].id;
}

int32_t Sampler::sample(const float * logits) {
    auto * c = cand_buf((size_t) n_vocab_);
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(chain_, &a);
    return ctr_ ? draw_ctr(a) : a.data[a.selected].id;
}

int32_t Sampler::sample_topk(const int32_t * ids, const float * vals, int k) {
    auto * c = cand_buf((size_t) k);
    for (int i = 0; i < k; ++i) c[i] = {ids[i], vals[i], 0.f};
    llama_token_data_array a{c, (size_t) k, -1, true};   // sorted, largest first
    llama_sampler_apply(chain_, &a);
    return ctr_ ? draw_ctr(a) : a.data[a.selected].id;
}

int Sampler::wide_top(int max) const {
    static const bool off = getenv("G9_NO_TOPK") != nullptr;
    if (off || pen_ || !ctr_ || k_need_ > 0 || max < 1) return 0;
    if (top_k_ > 0) return top_k_ <= max ? top_k_ : 0;
    return top_p_ < 1.f || min_p_ > 0.f ? max : 0;
}

bool Sampler::sample_wide(const int32_t * ids, const float * vals, int k, float weight, int32_t & tok) {
    if (top_k_ > 0) { tok = sample_topk(ids, vals, top_k_); return true; }   // wide_top gave all of them
    int n = -1;   // tokens kept; the steps of llama.cpp's top_p and then min_p
    if (top_p_ < 1.f) {
        float sum = 0.f;
        for (int i = 0; i < k && n < 0; ++i) if ((sum += expf(vals[i] - vals[0]) / weight) >= top_p_) n = i + 1;
    }
    if (min_p_ > 0.f) {
        const float low = vals[0] + logf(min_p_);
        const int all = n < 0 ? k : n;
        for (int i = 1; i < all; ++i) if (vals[i] < low) { n = i; break; }
    }
    if (n < 0) return false;
    auto * c = cand_buf((size_t) n);
    for (int i = 0; i < n; ++i) c[i] = {ids[i], vals[i] / temp_, 0.f};
    tok = draw_ctr({c, (size_t) n, -1, true});
    return true;
}

int Sampler::topk_try(int rows) const {
    if (!pen_need_) return k_need_;
    const int k = std::min({64, 3 * pen_need_ + 13, 512 / std::max(1, rows)});
    return k > pen_need_ ? k : 0;
}

bool Sampler::pen_ids(const int32_t * next, int n, int max, std::vector<int32_t> & ids) const {
    ids.clear();
    if (!raise_) return true;
    if ((int) win_n_.size() + n > max) return false;
    for (const auto & w : win_n_) ids.push_back(w.first);
    for (int i = 0; i < n; ++i) if (std::find(ids.begin(), ids.end(), next[i]) == ids.end()) ids.push_back(next[i]);
    return true;
}

bool Sampler::sample_top(const int32_t * ids, const float * vals, int k, const int32_t * xi, const float * xv, int nx, int32_t & tok) {
    if (!pen_) { tok = sample_topk(ids, vals, k); return true; }
    if (!pen_need_ || k <= pen_need_) return false;
    const float low = vals[k - 1];   // no unlisted token is above
    top_i_.assign(ids, ids + k); top_v_.assign(vals, vals + k);
    for (int i = 0; i < nx; ++i) {
        if (!std::isfinite(xv[i])) return false;
        if (xv[i] < low || (xv[i] == low && std::find(ids, ids + k, xi[i]) == ids + k)) { top_i_.push_back(xi[i]); top_v_.push_back(xv[i]); }
    }
    const int n = (int) top_i_.size();
    auto * c = cand_buf((size_t) n);
    for (int i = 0; i < n; ++i) c[i] = {top_i_[i], top_v_[i], 0.f};
    llama_token_data_array a{c, (size_t) n, -1, false};
    llama_sampler_apply(llama_sampler_chain_get(chain_, 0), &a);   // the penalties alone; it keeps no trace of the call
    pen_v_.resize(n);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(top_v_[i]) || !std::isfinite(c[i].logit)) return false;
        pen_v_[i] = c[i].logit;
    }
    std::partial_sort(pen_v_.begin(), pen_v_.begin() + pen_need_ + 1, pen_v_.end(), std::greater<float>());
    if (!(pen_v_[pen_need_ - 1] > low)) return false;   // the lowest logit kept: above every unlisted token
    for (int i = 0; i < pen_need_; ++i) if (!(pen_v_[i] > pen_v_[i + 1])) return false;   // a tie: top_p's cut depends on the order
    tok = sample_topk(top_i_.data(), top_v_.data(), n);
    return true;
}

static uint64_t mix64(uint64_t x) {   // splitmix64's finaliser
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// u = f(seed, index, attempt) in [0, 1), then the first token, largest logit first (ties: lower id), whose running sum
// of exp(logit - max) passes u times the total. Only the kept tokens' logits and u decide it, not their order in a.
int32_t Sampler::draw_ctr(const llama_token_data_array & a) {
    draw_v_.clear();
    if (draw_v_.capacity() < a.size) draw_v_.reserve(a.size);
    for (size_t i = 0; i < a.size; ++i) if (a.data[i].logit > -INFINITY) draw_v_.push_back({a.data[i].logit, a.data[i].id});
    if (draw_v_.empty()) return a.data[0].id;
    std::sort(draw_v_.begin(), draw_v_.end(), [](const std::pair<float, int32_t> & x, const std::pair<float, int32_t> & y) {
        return x.first != y.first ? x.first > y.first : x.second < y.second; });
    draw_e_.resize(draw_v_.size());
    double tot = 0;
    for (size_t i = 0; i < draw_v_.size(); ++i) { draw_e_[i] = std::exp((double) draw_v_[i].first - (double) draw_v_[0].first); tot += draw_e_[i]; }
    uint64_t x = mix64(seed_ ^ mix64(0x9E3779B97F4A7C15ull * (uint64_t) (pos_ + 1)));
    x = mix64(x + 0xD1B54A32D192ED03ull * (uint64_t) att_++);
    const double u = (double) (x >> 11) * 0x1.0p-53 * tot;
    double cum = 0;
    for (size_t i = 0; i < draw_v_.size(); ++i) { cum += draw_e_[i]; if (u < cum) return draw_v_[i].second; }
    return draw_v_.back().second;
}

bool Sampler::release_if_cut(int32_t wanted) {
    if (!constrained() || !xml_ || !in_call_) return false;   // JSON text may hold a </parameter> too
    static const std::string close = "</parameter>";
    const size_t at = tail_.rfind(close);
    if (at == std::string::npos || tail_.size() - at - close.size() > 24) return false;
    std::string t = tail_.substr(at + close.size()) + tx_->piece(wanted, true);
    t.erase(0, t.find_first_not_of(" \t\r\n"));
    if (t.empty()) return false;
    for (const char * next : {"<parameter=", "</function>", "</tool_call>"}) {
        const std::string n = next;
        if (t.compare(0, std::min(t.size(), n.size()), n, 0, std::min(t.size(), n.size())) == 0) return false;
    }
    fprintf(stderr, "g9: a parameter value holds a </parameter> line: tool-call grammar off for this reply\n");
    llama_sampler_free(gmr_);
    gmr_ = nullptr;
    return true;
}

// G9_PEN_ONCE (default 1): the penalties see each reply token once. 2.1.2 fed it to the chain twice when penalties were
// set (here and at the end), so frequency_penalty acted twice as strong and repeat_last_n covered half the tokens.
// 0: as 2.1.2.
bool Sampler::pen_once() { static const bool on = !getenv("G9_PEN_ONCE") || atoi(getenv("G9_PEN_ONCE")) != 0; return on; }

static size_t rpos(const std::string & s, const char * w) { const size_t p = s.rfind(w); return p == std::string::npos ? 0 : p + 1; }

void Sampler::accept(int32_t tok) {
    if (pen_ && !pen_once()) llama_sampler_accept(chain_, tok);
    if (gmr_) {
        tail_ += tx_->piece(tok, true);
        if (!in_think_ && xml_) {
            const size_t a = std::max(rpos(tail_, "<tool_call>"), rpos(tail_, "<function=")), b = rpos(tail_, "</tool_call>");
            if (a || b) in_call_ = a > b;
        }
        if (tail_.size() > 64) tail_.erase(0, tail_.size() - 64);
        if (tok == think_end_) { in_think_ = false; tail_.clear(); }   // tags the thinking named open no call
        else if (tok == think_start_) { in_think_ = true; think_first_ = false; }
        else if (!in_think_ && allowed(tok)) {
            think_first_ = false;
            try { llama_sampler_accept(gmr_, tok); }
            catch (const std::exception & e) { fprintf(stderr, "g9: tool-call grammar dropped: %s\n", e.what()); llama_sampler_free(gmr_); gmr_ = nullptr; }
        }
    }
    llama_sampler_accept(chain_, tok);
    if (win_max_) for (int i = pen_once() ? 1 : 2; i > 0; --i) {
        win_.push_back(tok); ++win_n_[tok];
        if (win_.size() <= win_max_) continue;
        const auto it = win_n_.find(win_.front());
        if (!--it->second) win_n_.erase(it);
        win_.pop_front();
    }
    ++pos_;
    att_ = 0;
}

} // namespace g9
