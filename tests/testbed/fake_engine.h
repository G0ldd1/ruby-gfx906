// The scripted engine of the CPU test server. It follows Engine's contract with the HTTP code: slots and a queue, the
// longest shared prefix reused, one token at a time through the real tokenizer (control tokens shown only when the request
// keeps them), stop strings, token limits, cancellation, slots_json. What it says comes from scripts a test posts to the
// control port; it keeps a record of every request.
//
// Control port (loopback, JSON):
//   POST /script   {match, text, ...} -> {id}. A request whose prompt contains `match` uses the script with the longest
//                  match that still has uses left, the oldest first. Fields (all but match optional):
//     text         the reply, as the model would write it (control tokens by their text)
//     think        reasoning: written first, closed with </think>, only when the prompt leaves <think> open
//     times        uses (default 1; 0: no limit)
//     delay_ms     wait before every token;  prefill_ms: wait before the first
//     hold_prefill true: stop before the first token until released;  hold_after N: stop after N tokens until released
//     fail         error text: the engine throws it, before the first token or after fail_after tokens
//     tools        true: only for a request with a grammar (tools or a schema), so that a client's title request does not take it
//     callback_only true: like the engines without slots, notice a client that left only by what on_text answers
//     finish       "stop" (default), "length" or "cancelled": how the reply ends when its text is used up
//   POST /release  {id}: let a held script go on
//   GET  /log      every request: slot, prompt, sampling, reply so far, how it ended, what the grammar thought of it
//   POST /reset    forget scripts, records and the slots' tokens; held requests go on
#pragma once
#include <list>
#include <set>
#if __has_include("g9-prompt-cache.h")
#define TB_CACHE 1            // session-keyed prompt cache (private/api81-cache): its own admission code decides the reuse
#endif
#if __has_include("g9-native-runtime.h")
#define TB_NATIVE 1           // /ruby/v1/slots (private/api81-native)
#endif

namespace testbed {

struct Script {
    int id = 0, times = 1, delay_ms = 0, prefill_ms = 0, hold_after = -1, fail_after = 0;
    bool hold_prefill = false, released = false, tools = false, callback_only = false;
    std::string match, text, think, fail, finish = "stop";
};
struct Record {
    int id = 0, script = 0, slot = -1, n_prompt = 0, n_reused = 0, n_gen = 0, max_tokens = 0;
    std::string state = "queued";   // queued, prefill, prefill-held, writing, held, done, cancelled, error
    std::string prompt, text, finish, stop_word, grammar_refused;
    bool grammar = false, grammar_lazy = false, grammar_ok = true, grammar_end_ok = true;
    float temp = 0, top_p = 0; int top_k = 0; uint32_t seed = 0;
    std::vector<std::string> stop;
    json extra = json::object();
};

static std::mutex g_mu;                 // scripts, records, slots
static std::condition_variable g_cv;    // a slot freed, a script released
static std::list<Script> g_scripts;
static std::list<Record> g_log;         // stable addresses
static int g_next = 1, g_rec = 1;
static uint64_t g_epoch = 0;            // /reset

class FakeEngine : public GenEngine {
public:
    FakeEngine(const char * gguf, int n_ctx, int n_slots) : n_ctx_(n_ctx), S_(std::max(1, n_slots)) {
        tx = std::make_unique<Text>(gguf);
        GGUFFile f; f.open(gguf);
        const ModelConfig mc = load_config(f);
        n_embd_ = mc.arch == Arch::INKLING ? mc.ink.n_embd : mc.arch == Arch::QWEN35 ? mc.qwen.n_embd : 1;
        for (int t = 0; t < tx->n_vocab() && eog_ < 0; ++t) if (tx->is_eog(t)) eog_ = t;
        self = this;
        fprintf(stderr, "g9-testbed: scripted engine, %zu slots, no GPU\n", S_.size());
    }
    int n_slots() const override { return (int) S_.size(); }
    int n_embd() const override { return n_embd_; }

#ifdef TB_NATIVE
    void native_slots(g9native::Slots & slots) const override {
        std::lock_guard<std::mutex> lk(g_mu);
        for (const Slot & x : S_) { if (slots.full()) break; slots.add(x.rec != nullptr); }
    }
#endif
    json slots_json(int off = 0) const override {
        std::lock_guard<std::mutex> lk(g_mu);
        json a = json::array();
        for (size_t s = 0; s < S_.size(); ++s) {
            const Record * r = S_[s].rec;
            a.push_back({{"id", off + (int) s}, {"id_task", r ? r->id : 0}, {"n_ctx", n_ctx_}, {"speculative", false}, {"is_processing", r != nullptr},
                         {"n_prompt_tokens", r ? r->n_prompt : 0}, {"n_prompt_tokens_cache", r ? r->n_reused : 0},
                         {"n_prompt_tokens_processed", r ? r->n_prompt - r->n_reused : 0}, {"params", {{"n_predict", r ? r->max_tokens : 0}}},
                         {"next_token", json::array({json{{"n_decoded", r ? r->n_gen : 0}, {"n_remain", r ? r->max_tokens - r->n_gen : -1}}})}});
        }
        return a;
    }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if (room_left(n_ctx_, T.size()) < 1) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        std::string prompt;
        for (int32_t t : T) prompt += t >= 0 ? tx->piece(t, true) : std::string("<image row>");
        Record * rec;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            g_log.emplace_back();
            rec = &g_log.back();
            rec->id = g_rec++; rec->n_prompt = (int) T.size(); rec->prompt = prompt; rec->max_tokens = r.max_tokens;
            rec->temp = r.sp.temp; rec->top_p = r.sp.top_p; rec->top_k = r.sp.top_k; rec->seed = r.sp.seed; rec->stop = r.stop;
            rec->grammar = (bool) r.grammar; rec->grammar_lazy = r.grammar && r.grammar->grammar_lazy;
        }
        Script sc;
        const auto gone = [&] { return !sc.callback_only && r.gone && r.gone->load(); };
        GenOut out;
        out.n_prompt = (int) T.size();
        int s = -1;
        const auto t0 = clk::now();
        {   // a slot, first come first served; a client that leaves the queue is dropped from it
            std::unique_lock<std::mutex> lk(g_mu);
            queue_.push_back(rec);
            for (;;) {
                if (gone()) { queue_.remove(rec); return end(rec, out, "cancelled", "cancelled", on_text, lk); }
                if (queue_.front() == rec && (s = pick(T, r, out.n_reused)) >= 0) break;
                g_cv.wait_for(lk, std::chrono::milliseconds(5));
            }
            queue_.pop_front();
#ifdef TB_CACHE
            g9cache::assign(S_[s], r.scope);
            S_[s].aside = r.plain_completion;
#endif
            S_[s].rec = rec; S_[s].used = ++tick_;
            rec->slot = s; rec->n_reused = out.n_reused; rec->state = "prefill";
            Script * best = nullptr;
            for (Script & x : g_scripts)
                if (x.times != 0 && (!x.tools || rec->grammar) && prompt.find(x.match) != std::string::npos && (!best || x.match.size() > best->match.size())) best = &x;
            if (best) { sc = *best; if (best->times > 0) --best->times; rec->script = sc.id; }
            else { sc.text = "This is the test engine's plain reply, always the same."; }
        }
        g_cv.notify_all();
        struct Free { FakeEngine & e; int s; ~Free() { { std::lock_guard<std::mutex> lk(g_mu); e.S_[s].rec = nullptr; } g_cv.notify_all(); } } fr{*this, s};
        const uint64_t epoch = [] { std::lock_guard<std::mutex> lk(g_mu); return g_epoch; }();
        std::vector<int32_t> cur(T.begin(), T.begin() + out.n_reused);
        const auto keep_state = [&] { std::lock_guard<std::mutex> lk(g_mu); if (epoch == g_epoch) S_[s].cur = cur; };
        const auto state = [&](const char * v) { std::lock_guard<std::mutex> lk(g_mu); rec->state = v; };
        const auto nap = [&](int ms) {   // false: the client left meanwhile
            const auto until = clk::now() + std::chrono::milliseconds(ms);
            while (clk::now() < until) { if (gone()) return false; std::this_thread::sleep_for(std::chrono::milliseconds(std::min(ms, 2))); }
            return !gone();
        };
        const auto hold = [&](const char * v) {
            state(v);
            std::unique_lock<std::mutex> lk(g_mu);
            while (!gone() && epoch == g_epoch) {
                bool rel = true;
                for (Script & x : g_scripts) if (x.id == sc.id) rel = x.released;
                if (rel) break;
                g_cv.wait_for(lk, std::chrono::milliseconds(5));
            }
            return !gone();
        };
        const auto stop_now = [&](const char * st, const std::string & fin) {
            keep_state();
            out.t_gen = std::max(1e-6, std::chrono::duration<double>(clk::now() - t0).count() - out.t_prompt);
            std::unique_lock<std::mutex> lk(g_mu);
            return end(rec, out, st, fin, on_text, lk);
        };
        const auto fail = [&] { keep_state(); state("error"); throw std::runtime_error(sc.fail); };

        if (!nap(sc.prefill_ms) || (sc.hold_prefill && !hold("prefill-held"))) return stop_now("cancelled", "cancelled");
        cur = T;
        out.t_prompt = std::max(1e-6, std::chrono::duration<double>(clk::now() - t0).count());
        if (!sc.fail.empty() && sc.fail_after <= 0) fail();
        state("writing");
        const size_t tail = prompt.find_last_not_of(" \n");   // did the template leave the thinking open?
        const bool open = tail != std::string::npos && tail >= 6 && prompt.compare(tail - 6, 7, "<think>") == 0;
        // a grammar that holds from the answer's first token (a schema, a required call) leaves no room for blank lines
        const bool strict = r.grammar && !r.grammar->grammar_lazy;
        const std::string say = open ? sc.think + (strict ? "\n</think>" : "\n</think>\n\n") + sc.text : sc.text;
        std::unique_ptr<Sampler> g;   // the request's grammar judges the scripted tokens; it does not change them
        if (r.grammar) {
            SamplerParams sp = r.sp; sp.temp = 0;
            g = std::make_unique<Sampler>(sp, tx->n_vocab());
            if (!g->set_tool_grammar(*tx, *r.grammar)) { std::lock_guard<std::mutex> lk(g_mu); rec->grammar_ok = false; rec->grammar_refused = "(the grammar did not parse)"; g.reset(); }
        }
        size_t maxstop = 0;
        for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
        const int limit = std::min(r.max_tokens, room_left(n_ctx_, T.size()));
        for (int32_t t : tx->tokenize(say, false, true)) {
            if (!nap(sc.delay_ms)) return stop_now("cancelled", "cancelled");
            if (sc.hold_after >= 0 && out.n_gen == sc.hold_after) { if (!hold("held")) return stop_now("cancelled", "cancelled"); state("writing"); }
            if (!sc.fail.empty() && out.n_gen >= sc.fail_after) fail();
            const std::string pc = tx->piece(t, std::binary_search(r.keep.begin(), r.keep.end(), t));
            if (g) {
                if (g->constrained() && !g->allowed(t)) {
                    std::lock_guard<std::mutex> lk(g_mu); rec->grammar_ok = false; rec->grammar_refused = tx->piece(t, true); g.reset();
                } else g->accept(t);
            }
            if (r.logprobs >= 0) { TokLogprob l; l.id = t; l.lp = -0.25f; for (int i = 0; i < r.logprobs; ++i) l.top.push_back({i ? i : t, -0.25f - i}); out.lps.push_back(l); }
            const size_t before = out.text.size();
            out.text += pc;
            ++out.n_gen;
            cur.push_back(t);
            { std::lock_guard<std::mutex> lk(g_mu); rec->n_gen = out.n_gen; rec->text = out.text; }
            if (trim_new_stop(out.text, before, r.stop, out.stop_word)) return stop_now("done", "stop");
            const bool last = out.n_gen >= limit;
            const size_t safe = r.whole ? 0 : utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
            if (!on_text(out.text.substr(0, safe), false)) return stop_now("cancelled", "cancelled");
            if (last) return stop_now("done", "length");
        }
        if (sc.hold_after >= 0 && out.n_gen <= sc.hold_after && !hold("held")) return stop_now("cancelled", "cancelled");
        if (!sc.fail.empty()) fail();
        if (g && sc.finish == "stop" && g->constrained() && eog_ >= 0 && !g->allowed(eog_)) { std::lock_guard<std::mutex> lk(g_mu); rec->grammar_end_ok = false; }
        return stop_now(sc.finish == "cancelled" ? "cancelled" : "done", sc.finish);
    }

    void forget() { for (auto & x : S_) x.cur.clear(); }   // g_mu held

private:
    struct Ck { size_t longest(const std::vector<int32_t> & v) const { return v.size(); } void clear() {} };   // a checkpoint at every token
    struct Slot {
        std::vector<int32_t> cur, pt;
        Record * rec = nullptr;
        uint64_t used = 0;
        std::shared_ptr<Ck> ck = std::make_shared<Ck>();
        size_t kept = 0, mtp_n = 0;
        bool bl_ok = false, in_model = false, dirty = false;
#ifdef TB_CACHE
        g9cache::Scope scope;
        bool aside = false;
#endif
    };

    // the idle slot that shares the longest prefix, else the least recently used one; -1: all busy
    int pick(const std::vector<int32_t> & T, const GenReq & r, int & reuse) const {
        size_t bl = 0;
#ifdef TB_CACHE
        const int best = g9cache::pick(S_, r.scope, T, [](const Slot & x) { return x.rec != nullptr; }, bl);
#else
        int best = -1;
        for (int s = 0; s < (int) S_.size(); ++s) {
            if (S_[s].rec) continue;
            const size_t m = std::min(T.size() - 1, S_[s].cur.size());
            const size_t l = std::mismatch(T.begin(), T.begin() + m, S_[s].cur.begin()).first - T.begin();
            if (best < 0 || l > bl || (l == bl && S_[s].used < S_[best].used)) { best = s; bl = l; }
        }
#endif
        reuse = (int) bl;
        return best;
    }
    GenOut end(Record * rec, GenOut & out, const char * state, const std::string & fin, const std::function<bool(const std::string &, bool)> & on_text,
               std::unique_lock<std::mutex> & lk) {
        out.finish = fin;
        rec->state = state; rec->finish = fin; rec->text = out.text; rec->stop_word = out.stop_word;
        lk.unlock();
        on_text(out.text, true);
        return out;
    }
    int n_ctx_, n_embd_ = 1;
    int32_t eog_ = -1;
    std::vector<Slot> S_;
    std::list<Record *> queue_;
    uint64_t tick_ = 0;
public:
    static FakeEngine * self;
};
FakeEngine * FakeEngine::self = nullptr;

static void control(int port) {
    static httplib::Server c;
    const auto js = [](httplib::Response & res, const json & j) { res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json"); };
    c.set_exception_handler([](const httplib::Request &, httplib::Response & res, std::exception_ptr ep) {
        std::string m = "?"; try { std::rethrow_exception(ep); } catch (const std::exception & e) { m = e.what(); } catch (...) {}
        res.status = 400; res.set_content(m, "text/plain");
    });
    c.Post("/script", [js](const httplib::Request & rq, httplib::Response & res) {
        const json b = json::parse(rq.body);
        static const std::set<std::string> known = {"match", "text", "think", "times", "delay_ms", "prefill_ms", "hold_prefill", "hold_after", "fail", "fail_after", "finish", "tools", "callback_only"};
        for (auto & kv : b.items()) if (!known.count(kv.key())) throw std::runtime_error("unknown field " + kv.key());
        Script s;
        s.match = b.at("match").get<std::string>(); s.text = b.value("text", ""); s.think = b.value("think", "");
        s.times = b.value("times", 1); if (s.times == 0) s.times = -1;
        s.delay_ms = b.value("delay_ms", 0); s.prefill_ms = b.value("prefill_ms", 0);
        s.hold_prefill = b.value("hold_prefill", false); s.tools = b.value("tools", false); s.callback_only = b.value("callback_only", false); s.hold_after = b.value("hold_after", -1);
        s.fail = b.value("fail", ""); s.fail_after = b.value("fail_after", 0); s.finish = b.value("finish", "stop");
        std::lock_guard<std::mutex> lk(g_mu);
        s.id = g_next++;
        g_scripts.push_back(s);
        js(res, {{"id", s.id}});
    });
    c.Post("/release", [js](const httplib::Request & rq, httplib::Response & res) {
        const int id = json::parse(rq.body).at("id").get<int>();
        bool hit = false;
        { std::lock_guard<std::mutex> lk(g_mu); for (Script & s : g_scripts) if (s.id == id) hit = s.released = true; }
        g_cv.notify_all();
        if (!hit) throw std::runtime_error("no such script");
        js(res, {{"ok", true}});
    });
    c.Get("/log", [js](const httplib::Request &, httplib::Response & res) {
        json a = json::array();
        std::lock_guard<std::mutex> lk(g_mu);
        for (const Record & r : g_log)
            a.push_back({{"id", r.id}, {"script", r.script}, {"slot", r.slot}, {"state", r.state}, {"finish", r.finish}, {"stop_word", r.stop_word},
                         {"n_prompt", r.n_prompt}, {"n_reused", r.n_reused}, {"n_gen", r.n_gen}, {"max_tokens", r.max_tokens}, {"prompt", r.prompt}, {"text", r.text},
                         {"temperature", r.temp}, {"top_p", r.top_p}, {"top_k", r.top_k}, {"seed", r.seed}, {"stop", r.stop},
                         {"grammar", r.grammar}, {"grammar_lazy", r.grammar_lazy}, {"grammar_ok", r.grammar_ok}, {"grammar_refused", r.grammar_refused},
                         {"grammar_end_ok", r.grammar_end_ok}});
        js(res, a);
    });
    c.Post("/reset", [js](const httplib::Request &, httplib::Response & res) {
        {
            std::lock_guard<std::mutex> lk(g_mu);
            ++g_epoch;
            g_scripts.clear();
            g_log.remove_if([](const Record & r) { return r.state == "done" || r.state == "cancelled" || r.state == "error"; });
            if (FakeEngine::self) FakeEngine::self->forget();
        }
        g_cv.notify_all();
        js(res, {{"ok", true}});
    });
    if (!c.listen("127.0.0.1", port)) { fprintf(stderr, "g9-testbed: cannot listen on control port %d\n", port); _exit(1); }
}

} // namespace testbed
