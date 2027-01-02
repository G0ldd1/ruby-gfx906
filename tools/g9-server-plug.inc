// g9-server with a plugged-in engine (src/engine/engine.h): PlugEngine is the GenEngine around it, plug_engine() the choice.
// The engine runs the model; here are the slots and their queue, prefix reuse, saved chats, sampling with the tool grammar, stop
// strings, the thinking budget, drafts and cancellation, by the rules of Engine and FlintEngine.
//
// One thread owns the engine. Each round reads one chunk of one waiting prompt (the one with least left) and then gives every
// writing slot one step, so a long prompt never stops the other chats for more than a chunk.

#include <optional>
#include "../src/core/pipe_groups.h"

// --engine auto | off | NAME (G9_ENGINE); --engine-check: test the engine's rules (src/engine/check.h) and end
static std::optional<std::string> engine_mode;   // command-line choice, before applying G9_ENGINE
static const std::string engine_env_mode = getenv("G9_ENGINE") && *getenv("G9_ENGINE") ? getenv("G9_ENGINE") : "auto";
static bool engine_check = false;
static bool no_hip = false;   // the plugged-in engine talks to the card itself: no HIP call from the server

// How a model's replies are written: what ends one, which control tokens stay in its text, how its thinking is closed. The same
// rules as the engine Ruby has for that family.
enum class PlugFamily { QWEN, FLINT, SOLO, INKLING, GLIMMER };   // SOLO: NemoChonk, Cascade-3, Gemma 4, Dory 2.0
static PlugFamily plug_family(Arch a, bool cascade) {
    return cascade || a == Arch::NEMOCHONK || a == Arch::GEMMA4 || a == Arch::DORY2 ? PlugFamily::SOLO : a == Arch::FLINT ? PlugFamily::FLINT : a == Arch::INKLING ? PlugFamily::INKLING :
           a == Arch::GLIMMER ? PlugFamily::GLIMMER : PlugFamily::QWEN;
}

class PlugEngine : public GenEngine {
public:
    PlugEngine(const std::string & path, std::unique_ptr<g9plug::Engine> e, std::string name, PlugFamily family,
               bool native, int drafts)
        : e_(std::move(e)), i_(e_->info()), name_(std::move(name)), fam_(family),
          native_(native ? dynamic_cast<g9plug::NativeLoop *>(e_.get()) : nullptr), pic_(dynamic_cast<g9plug::ImageReader *>(e_.get())),
          writers_(dynamic_cast<g9plug::Writers *>(e_.get())), pipe_(dynamic_cast<g9plug::Pipeline *>(e_.get())),
          weight_(dynamic_cast<g9plug::RowWeight *>(e_.get())), drafts_(drafts) {
        tx = std::make_unique<Text>(path);
        if (native && !native_) fprintf(stderr, "g9-server: engine %s has no generation loop of its own; G9_ENGINE_LOOP=1 changes nothing\n", name_.c_str());
        if (i_.n_vocab != tx->n_vocab()) throw std::runtime_error("its vocabulary is " + std::to_string(i_.n_vocab) + " tokens, the file's " + std::to_string(tx->n_vocab()));
        if (i_.slots < 1 || i_.chunk < 1 || i_.batch < 1 || i_.rows < 1 + i_.drafts || i_.rows < i_.batch) throw std::runtime_error("its sizes do not fit together");
        S_.resize(i_.slots);
        live_ = std::make_unique<LiveSlot[]>(i_.slots);
        for (int s = 0; s < i_.slots; ++s) {
            S_[s].id = s;
            S_[s].ck = std::make_unique<Saved>(*e_, s, i_.saves ? ckpt_host_bytes() / i_.slots : 0);
            live_[s].n_ctx = i_.n_ctx;
            live_[s].speculative = drafts_ > 0;
        }
        th_ = std::thread([this] { loop(); });
    }
    ~PlugEngine() {
        { std::lock_guard<std::mutex> lk(qm_); stop_ = true; }
        qcv_.notify_all();
        th_.join();
    }
    int n_slots() const override { return i_.slots; }
    int n_embd() const override { return i_.n_embd; }
    void native_slots(g9native::Slots & slots) const override {
        for (int s = 0; s < i_.slots && !slots.full(); ++s) slots.add(live_[s].processing.load(std::memory_order_relaxed));
    }
    json slots_json(int off = 0) const override {
        json a = json::array();
        for (int s = 0; s < i_.slots; ++s) {
            const LiveSlot & l = live_[s];
            const bool on = l.processing.load(std::memory_order_acquire);
            const int nd = l.n_decoded.load(std::memory_order_relaxed), mt = l.max_tokens.load(std::memory_order_relaxed);
            a.push_back({{"id", off + s}, {"id_task", on ? l.id_task.load() : 0}, {"n_ctx", i_.n_ctx}, {"speculative", drafts_ > 0}, {"is_processing", on},
                         {"n_prompt_tokens", on ? l.n_prompt_tokens.load() : 0}, {"n_prompt_tokens_cache", l.n_prompt_cache.load()},
                         {"n_prompt_tokens_processed", on ? l.n_prompt_processed.load() : 0}, {"params", {{"n_predict", mt}}},
                         {"next_token", json::array({json{{"n_decoded", on ? nd : 0}, {"n_remain", on && mt > 0 ? std::max(0, mt - nd) : -1}}})}});
        }
        return a;
    }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > i_.n_ctx) throw std::runtime_error("prompt longer than the context (" + std::to_string(i_.n_ctx) + ")");
        if (!r.imgs.empty() && !pic_) throw std::runtime_error("the engine " + name_ + " takes text only");
        for (const ImgSpan & im : r.imgs) if (im.seq != pic_->in_line() || !im.embd || im.at < 0 || im.at + im.nx * im.ny >= (int) T.size()) throw std::runtime_error("internal: a picture outside the prompt");
        auto j = std::make_shared<Job>();
        j->T = T; j->r = r;
        { std::lock_guard<std::mutex> lk(qm_); if (stop_) throw std::runtime_error("the server is stopping"); q_.push_back(j); }
        qcv_.notify_one();
        for (;;) {
            std::string t;
            bool fin;
            {
                std::unique_lock<std::mutex> lk(j->mu);
                j->cv.wait(lk, [&] { return j->fresh || j->fin; });
                t = j->text; fin = j->fin; j->fresh = false;
            }
            if (fin) break;
            if (!j->cancel && !on_text(t, false)) j->cancel = true;
        }
        if (!j->err.empty()) throw std::runtime_error(j->err);
        on_text(j->out.text, true);
        return j->out;
    }

private:
    static constexpr int SAVE_MIN = 512;   // the shortest prompt whose end is saved (Info::saves)

    // the states of a slot saved in host RAM, and what the slot can go back to with them or by itself
    struct Saved {
        struct Item { std::vector<int32_t> prefix; std::vector<uint8_t> bytes; };
        g9plug::Engine & e;
        int slot;
        size_t budget, held = 0;
        std::list<Item> items;   // newest first
        Saved(g9plug::Engine & e_, int s, size_t b) : e(e_), slot(s), budget(b) {}
        static bool within(const Item & x, const std::vector<int32_t> & T, size_t n) { return x.prefix.size() <= n && std::equal(x.prefix.begin(), x.prefix.end(), T.begin()); }
        const Item * find(const std::vector<int32_t> & T, size_t n) const {
            const Item * b = nullptr;
            for (const Item & x : items) if (within(x, T, n) && (!b || x.prefix.size() > b->prefix.size())) b = &x;
            return b;
        }
        size_t longest(const std::vector<int32_t> & T) const {   // g9cache: T is a part of what the slot holds
            const Item * x = find(T, T.size());
            return std::max(x ? x->prefix.size() : 0, (size_t) std::max(0, e.can_go_back(slot, (int) T.size())));
        }
        void drop(std::list<Item>::iterator i) { held -= i->bytes.size(); items.erase(i); }
        void drop_after(size_t n) { for (auto i = items.begin(); i != items.end();) { auto k = i++; if (k->prefix.size() > n) drop(k); } }
        void clear() { items.clear(); held = 0; }
        void save(const std::vector<int32_t> & cur) {
            const size_t n = e.save_bytes(slot);
            if (n == 0 || n > budget) return;
            drop_after(cur.size() - 1);
            while (held + n > budget) drop(std::prev(items.end()));
            Item x{cur, std::vector<uint8_t>(n)};
            e.save(slot, x.bytes.data());
            held += n;
            items.push_front(std::move(x));
        }
    };
    struct Slot {
        // what g9cache::pick and assign use
        g9cache::Scope scope;
        std::vector<int32_t> cur, pt;        // cur: the tokens the state holds
        std::unique_ptr<Saved> ck;
        std::shared_ptr<Job> job;
        uint64_t used = 0;
        bool aside = false, bl_ok = false, in_model = false, dirty = false;
        size_t kept = 0, mtp_n = 0;
        // the request
        int id = 0;
        std::vector<int32_t> T;              // what is to be read: the prompt, then a closed thinking's end
        bool ready = false, first = true;    // read: writing; first: T is the prompt itself
        int32_t y = -1;                      // the last token written, not in the state yet
        std::unique_ptr<Sampler> smp;
        std::unique_ptr<GlReply<Text, Sampler>> gl;   // Muse Glimmer: its grammar, thinking budget and end; uses smp, so it goes first
        bool gl_budget = false, thought = false;      // thought: Inkling has written a thinking block
        TokLogprob lp;                       // y's
        std::vector<int32_t> d;              // this step's drafts
        int max_new = 0;
        size_t maxstop = 0;
        clk::time_point t0, t1;
    };

    void publish(Job & j, const std::string & t, bool fin) {
        { std::lock_guard<std::mutex> lk(j.mu); if (fin) j.fin = true; else { j.text = t; j.fresh = true; } }
        j.cv.notify_one();
    }

    void loop() {
        try { e_->begin_thread(); } catch (const std::exception & x) { dead_ = "the engine " + name_ + " did not start (" + x.what() + ")"; }
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(qm_);
                qcv_.wait(lk, [&] { return stop_ || !q_.empty() || busy(); });
                if (stop_) break;
            }
            admit();
            Slot * r = nullptr;   // every fourth chunk goes to the prompt that came first, so that short ones cannot keep a long one waiting
            const bool turn = ++round_ % 4 == 0;
            for (Slot & S : S_)
                if (S.job && !S.ready && (!r || (turn ? S.t0 < r->t0 : S.T.size() - S.cur.size() < r->T.size() - r->cur.size()))) r = &S;
            if (r) guard({r}, [&] { read(*r); });
            write();
        }
        for (Slot & S : S_) if (S.job) fail(S, "the server is stopping");
        std::lock_guard<std::mutex> lk(qm_);
        for (auto & j : q_) { j->err = "the server is stopping"; publish(*j, "", true); }
        q_.clear();
    }
    bool busy() const { return std::any_of(S_.begin(), S_.end(), [](const Slot & S) { return (bool) S.job; }); }

    // f runs the engine for these slots: when it throws, their requests end with the error and the slots start over
    template<class F> void guard(const std::vector<Slot *> & v, F f) {
        try { f(); return; }
        catch (const std::exception & x) {
            for (Slot * S : v) {
                try { reset(*S); }
                catch (const std::exception & y) {
                    if (dead_.empty()) dead_ = "the engine " + name_ + " no longer answers (" + y.what() + "); restart the server";
                }
                if (S->job) fail(*S, x.what());
            }
        }
        if (!dead_.empty()) for (Slot & S : S_) if (S.job) fail(S, dead_);
    }
    void reset(Slot & S) {
        S.cur.clear();
        S.ck->clear();
        S.dirty = true;
        e_->go_back(S.id, 0);
        S.dirty = false;
    }
    void fail(Slot & S, const std::string & why) {
        S.job->err = why;
        fprintf(stderr, "g9-server: slot %d: %s\n", S.id, why.c_str());
        end(S);
    }

    // waiting requests into idle slots, the oldest first: the slot that can keep most of the prompt (g9cache::pick)
    void admit() {
        for (;;) {
            std::shared_ptr<Job> j;
            size_t keep = 0;
            int s = -1;
            {
                std::lock_guard<std::mutex> lk(qm_);
                if (q_.empty()) return;
                j = q_.front();
                if (!dead_.empty()) j->err = dead_;
                else if (!j->gone() && !j->cancel && (s = g9cache::pick(S_, j->r.scope, j->T, [](const Slot & x) { return (bool) x.job; }, keep)) < 0) return;
                q_.pop_front();
            }
            if (s < 0) {   // its client left while it waited, or the engine is gone
                if (j->err.empty()) { j->out.finish = "cancelled"; j->out.n_prompt = (int) j->T.size(); }
                publish(*j, "", true);
                continue;
            }
            Slot & S = S_[s];
            S.job = j;
            guard({&S}, [&] { start(S); });
        }
    }

    void start(Slot & S) {
        Job & j = *S.job;
        const int N = (int) j.T.size();
        g9cache::assign(S, j.r.scope);
        S.aside = j.r.plain_completion;
        S.used = ++tick_;
        S.t0 = S.t1 = clk::now();
        S.ready = false; S.first = true; S.y = -1;
        size_t L = 0;
        while (L < S.cur.size() && L < j.T.size() && S.cur[L] == j.T[L]) ++L;
        L = std::min<size_t>(L, N - 1);   // the last token is read for its logits
        if (S.dirty || L < S.cur.size()) {
            const int b = S.dirty ? 0 : std::max(0, std::min((int) L, e_->can_go_back(S.id, (int) L)));
            const Saved::Item * x = S.dirty ? nullptr : S.ck->find(j.T, L);
            if (x && (int) x->prefix.size() > b) { L = x->prefix.size(); e_->load(S.id, x->bytes.data(), x->bytes.size(), (int) L); }
            else { e_->go_back(S.id, b); L = b; }
            S.cur.resize(L);
            S.dirty = false;
        }
        S.ck->drop_after(L);   // the rows from L on are written again
        S.T = j.T;
        S.gl.reset(); S.gl_budget = S.thought = false;
        S.smp = std::make_unique<Sampler>(j.r.sp, i_.n_vocab);
        S.max_new = std::min(j.r.max_tokens, room_left(i_.n_ctx, N));
        if (fam_ == PlugFamily::GLIMMER) {
            S.gl = std::make_unique<GlReply<Text, Sampler>>(*tx, *S.smp, j.r.logprobs >= 0);
            if (j.r.grammar) S.gl->grammar(*j.r.grammar);
            if (j.r.think_room) {
                S.gl->budget(S.max_new, j.r.think_max, j.r.gl_recipient, j.r.gl_wrap);
                S.gl_budget = j.r.logprobs < 0 && !j.r.gl_wrap.empty() && g9::glimmer::think_budget(S.max_new, j.r.think_max) > 0;
            }
            S.gl->extra_stop([fim = j.r.fim](int32_t t) { return fim.stops(t); });
        } else if (j.r.grammar) S.smp->set_tool_grammar(*tx, *j.r.grammar);
        S.maxstop = 0;
        for (auto & x : j.r.stop) S.maxstop = std::max(S.maxstop, x.size());
        // G9_THINK_ROOM, as Engine: the thinking closes at three quarters of max_tokens or at the client's budget
        j.think_budget = j.n_think = 0; j.in_think = j.wrap = false;
        if (fam_ != PlugFamily::GLIMMER && fam_ != PlugFamily::INKLING && j.r.think_room && j.r.think_end >= 0 && j.r.logprobs < 0) {
            j.think_budget = S.max_new >= 1024 ? S.max_new - std::min(std::max(512, S.max_new / 4), S.max_new / 2) : 0;
            if (j.r.think_max > 0) j.think_budget = j.think_budget ? std::min(j.think_budget, j.r.think_max) : j.r.think_max;
            j.in_think = j.r.think_open;
        }
        j.out.n_prompt = N; j.out.n_reused = (int) L; j.out.finish = "length";
        LiveSlot & l = live_[S.id];
        l.id_task = ++g_live_seq_; l.n_prompt_tokens = N; l.n_prompt_cache = (int) L; l.n_prompt_processed = 0; l.n_decoded = 0; l.max_tokens = S.max_new;
        l.processing.store(true, std::memory_order_release);
        g_pf.begin(S.id, N - (int) L, (int) L);
    }

    // one chunk of S.T. A prompt whose end is saved is read to its last token, saved, then the last token: always, so that a
    // restored reply and a fresh one are read in the same passes. Where the template drops the prompt's own end from the next turn
    // (Qwen3.5 with thinking off: tool_prefix), the part that stays is saved as well
    void read(Slot & S) {
        Job & j = *S.job;
        if (j.cancel || j.gone()) { j.out.finish = "cancelled"; end(S); return; }   // what was read is kept
        const int N = (int) S.T.size(), a = (int) S.cur.size();
        const bool cut = S.first && i_.saves && N > 1, kept = cut && N > SAVE_MIN;   // a short prompt is read in the same two parts, not saved
        const int keep = kept && j.r.imgs.empty() && j.r.tool_prefix > SAVE_MIN && j.r.tool_prefix < N - 1 ? j.r.tool_prefix : 0;
        int e = a < keep ? keep : cut && a < N - 1 ? N - 1 : N, n = 0;
        const ImgSpan * pic = nullptr;   // the first picture from a on: read whole, and the text before it ends where it begins
        for (const ImgSpan & im : j.r.imgs) if (im.at >= a && (!pic || im.at < pic->at)) pic = &im;
        if (pic && pic->at == a) {
            n = pic->nx * pic->ny;
            pic_->read_image(S.id, &S.T[a], pic->embd->data(), pic->nx, pic->ny, a + n == N);
        } else {
            if (pic) e = std::min(e, pic->at);
            // Info::equal: as Ruby's own prefill cuts a range. Other pieces are other rounding, and now and then another word
            const int pieces = (e - a + i_.chunk - 1) / i_.chunk;
            // a run of them in one read where the engine asks for it: their sizes stay as they were (the larger ones come first)
            for (int k = 0, left = e - a; k < std::min(pieces, std::max(1, i_.run)); ++k) { const int m = i_.equal ? (left + pieces - k - 1) / (pieces - k) : std::min(left, i_.chunk); n += m; left -= m; }
            e_->read(S.id, &S.T[a], n, a + n == N);
        }
        S.cur.insert(S.cur.end(), S.T.begin() + a, S.T.begin() + a + n);
        if (S.first) { live_[S.id].n_prompt_processed = a + n - j.out.n_reused; g_pf.mark(S.id, a + n); }
        if (kept && (a + n == N - 1 || a + n == keep)) S.ck->save(S.cur);
        if (a + n < N) return;
        S.ready = true;
        if (S.first) {
            g_pf.end(S.id);
            S.t1 = clk::now();
            j.out.t_prompt = std::chrono::duration<double>(S.t1 - S.t0).count();
        }
        if (S.max_new <= 0) { end(S); return; }
        if (S.first && run_native(S)) return;
        next(S, pick(S, 0));
    }

    struct LoopSink final : g9plug::NativeSink {
        LoopSink(PlugEngine & owner, Slot & slot) : owner(owner), slot(slot) {}
        bool cancelled() const override {
            const Job & job = *slot.job;
            return owner.stop_.load() || job.cancel.load() || job.gone();
        }
        bool push(int32_t token) override {
            if (error) return false;
            if (stopped) { error = "native generation pushed after stop"; return false; }
            pushed = true;
            if (cancelled()) { stopped = true; slot.job->out.finish = "cancelled"; return false; }
            if (token < 0 || token >= owner.i_.n_vocab) {
                error = "native generation returned a token outside the vocabulary";
                return false;
            }
            if (slot.gl) slot.gl->note(token);   // the engine drew it, not GlReply
            // Remember a failed callback even if the engine catches the exception from emit().
            error = "native generation token emission failed";
            stopped = !owner.emit(slot, token);
            if (!stopped) kept.push_back(token);
            error = nullptr;
            return !stopped;
        }

        PlugEngine & owner;
        Slot & slot;
        std::vector<int32_t> kept;
        bool pushed = false, stopped = false;
        const char * error = nullptr;
    };

    // A handled request ends here. Only a clean decline may still use the ordinary picker.
    bool run_native(Slot & S) {
        const GenReq & r = S.job->r;
        const auto & fim = r.fim;
        if (!native_ || r.sp.temp != 0.0f || r.sp.penalties() || r.logprobs >= 0 || r.grammar ||
            fim.prefix >= 0 || fim.suffix >= 0 || fim.middle >= 0 || fim.pad >= 0 ||
            r.think_max > 0 || S.job->think_budget > 0 || S.gl_budget || r.ink_call >= 0) return false;

        LoopSink sink(*this, S);
        const g9plug::NativeRequest req{S.id, S.max_new, drafts_};
        g9plug::NativeResult result;
        bool handled = false;
        try {
            if (!sink.cancelled()) handled = native_->generate_native(req, sink, result);
        } catch (const std::exception &) { throw; }
        catch (...) { throw std::runtime_error("native generation threw an unknown exception"); }
        if (sink.error) throw std::runtime_error(sink.error);

        GenOut & out = S.job->out;
        if (sink.cancelled() || out.finish == "cancelled") {
            reset(S);
            out.finish = "cancelled";
            end(S);
            return true;
        }
        if (!handled) {
            if (sink.pushed || result.committed || result.cycles || result.proposed || result.accepted)
                throw std::runtime_error("native generation declined after starting");
            return false;
        }
        if (!sink.stopped) throw std::runtime_error("native generation ended before the reply stopped");
        if (!g9plug::native_counts_ok(result, (int) sink.kept.size(), req.drafts))
            throw std::runtime_error("native generation returned inconsistent counts");

        S.cur.insert(S.cur.end(), sink.kept.begin(), sink.kept.end());
        out.cycles = result.cycles;
        out.accepted = result.accepted;
        out.by[0] = {result.cycles, result.proposed, result.accepted};
        fprintf(stderr, "g9-server: %s, slot %d: native loop completed\n", name_.c_str(), S.id);
        end(S);
        return true;
    }

    // the sampler's token for a row of the last pass, the tool grammar's among the allowed ones when it refuses that
    int32_t pick(Slot & S, int row) {
        const GenReq & r = S.job->r;
        if (S.gl) return pick_glimmer(S, row);
        const int K = S.smp->topk_needed();
        bool whole = r.logprobs >= 0 || K <= 0 || K > i_.top;
        int32_t t = -1;
        if (const int W = whole && K <= 0 && weight_ && r.logprobs < 0 ? S.smp->wide_top(i_.top) : 0; W > 0) {
            ki_.resize(W); kv_.resize(W);
            const float w = weight_->top_weight(row, W, ki_.data(), kv_.data());
            whole = !S.smp->sample_wide(ki_.data(), kv_.data(), W, w, t);
        }
        if (whole) { lg_.resize(i_.n_vocab); e_->logits(row, lg_.data()); t = S.smp->sample(lg_.data()); }
        else if (t < 0) { ki_.resize(K); kv_.resize(K); e_->top(row, K, ki_.data(), kv_.data()); t = S.smp->sample_topk(ki_.data(), kv_.data(), K); }
        if (r.ink_call >= 0 && (t == r.ink_text || (t == r.ink_think && S.thought))) t = r.ink_call;   // Inkling: a tool call was asked for
        if (fam_ == PlugFamily::INKLING && t == r.ink_think) S.thought = true;
        if (!S.smp->allowed(t) && (fam_ == PlugFamily::INKLING || !S.smp->release_if_cut(t))) {
            if (!whole) { lg_.resize(i_.n_vocab); e_->logits(row, lg_.data()); }
            t = S.smp->sample_allowed(lg_.data(), t);
        }
        if (r.logprobs >= 0) S.lp = token_logprob(lg_.data(), i_.n_vocab, t, r.logprobs);
        return t;
    }

    // Muse Glimmer: GlReply draws, and has noted the token when it comes back
    int32_t pick_glimmer(Slot & S, int row) {
        const int K = S.gl->topk();
        const auto full = [&](int) { lg_.resize(i_.n_vocab); e_->logits(row, lg_.data()); return (const float *) lg_.data(); };
        if (K > 0) {
            ki_.resize(K); kv_.resize(K);
            if (K <= i_.top) e_->top(row, K, ki_.data(), kv_.data());
            else {   // the engine has no top(), or a shorter one
                const float * l = full(0);
                std::vector<int32_t> o(i_.n_vocab);
                for (int t = 0; t < i_.n_vocab; ++t) o[t] = t;
                std::partial_sort(o.begin(), o.begin() + K, o.end(), [&](int32_t a, int32_t b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
                for (int k = 0; k < K; ++k) { ki_[k] = o[k]; kv_[k] = l[o[k]]; }
            }
        }
        const GlRows rows{ki_.data(), ki_.data(), kv_.data(), full};
        return S.gl->draw(rows, 0, [&](const float * l, int32_t t) { if (S.job->r.logprobs >= 0) S.lp = token_logprob(l, i_.n_vocab, t, S.job->r.logprobs); });
    }
    // the largest logits a row of S will be asked for (0: all of them)
    int topk(const Slot & S) const { return S.gl ? S.gl->topk() : S.smp->topk_needed(); }

    // token t joins the reply; false: the reply ends here
    bool emit(Slot & S, int32_t t) {
        Job & j = *S.job;
        GenOut & o = j.out;
        if (j.cancel || j.gone()) { o.finish = "cancelled"; return false; }
        if (!S.gl) S.smp->accept(t);
        // Muse Glimmer: the end of one of its messages is in the vocabulary's list of ends too, but the reply goes on behind it
        if (S.gl ? S.gl->ends(t) : tx->is_eog(t) || j.r.fim.stops(t)) { o.finish = "stop"; return false; }
        if (j.r.logprobs >= 0) o.lps.push_back(S.lp);
        const size_t before = o.text.size();
        // Inkling's and Glimmer's blocks are control tokens, which their parsers read; the others print only what their template keeps
        const bool blocks = fam_ == PlugFamily::INKLING || fam_ == PlugFamily::GLIMMER;
        o.text += tx->piece(t, blocks ? !j.r.plain_completion : std::binary_search(j.r.keep.begin(), j.r.keep.end(), t));
        ++o.n_gen;
        live_[S.id].n_decoded.store(o.n_gen, std::memory_order_relaxed);
        size_t from = 0;
        if (fam_ == PlugFamily::INKLING && !j.r.plain_completion) {   // a stop string counts in a text block only, not in thinking or a call
            static const std::string TXB = "<|content_text|>";
            const size_t b = o.text.rfind("<|content_");
            from = b != std::string::npos && o.text.compare(b, TXB.size(), TXB) == 0 ? b + TXB.size() : std::string::npos;
        }
        if (trim_new_stop(o.text, before, j.r.stop, o.stop_word, from)) { o.finish = "stop"; return false; }
        if (o.n_gen >= S.max_new) { o.finish = "length"; return false; }
        if (j.think_budget > 0) {
            if (t == j.r.think_end) j.in_think = false;
            else if (t == j.r.think_start) j.in_think = true;
            else if (j.in_think) ++j.n_think;
            if (j.in_think && j.n_think >= j.think_budget && utf8_ok(o.text) == o.text.size()) j.wrap = true;
        }
        publish(j, j.r.whole ? std::string() : o.text.substr(0, utf8_ok(o.text.substr(0, o.text.size() - std::min(o.text.size(), S.maxstop ? S.maxstop - 1 : 0)))), false);
        return true;
    }
    // t is the reply's next token and not in the state yet
    void next(Slot & S, int32_t t) {
        S.y = t;
        if (!emit(S, t)) end(S);
        else if (S.gl && S.gl->due()) close_glimmer(S);
        else if (S.job->wrap) close_think(S);
    }
    // the thinking reached its budget: S.y, the closing sentence and </think> are read as a prompt is, and the answer follows.
    // With no room left the reply goes on as it was
    void close_think(Slot & S) {
        Job & j = *S.job;
        j.wrap = false; j.think_budget = 0;
        std::vector<int32_t> w = tx->tokenize("\n\n" + j.r.think_msg + "\n", false, false);
        if (fam_ == PlugFamily::SOLO) w.push_back(j.r.think_end);
        else for (int32_t t : tx->tokenize(fam_ == PlugFamily::FLINT ? "</think>" : "</think>\n\n", false, true)) w.push_back(t);
        const int k = (int) w.size();
        if (S.max_new - j.out.n_gen - k < 1) return;
        fprintf(stderr, "g9-server: slot %d: thinking closed at %d tokens, %d left for the answer\n", S.id, j.n_think, S.max_new - j.out.n_gen - k);
        j.in_think = false;
        S.T = S.cur;
        S.T.push_back(S.y);
        for (int32_t t : w) {
            S.smp->accept(t);
            j.out.text += tx->piece(t, std::binary_search(j.r.keep.begin(), j.r.keep.end(), t));
            S.T.push_back(t);
        }
        j.out.n_gen += k;
        S.first = S.ready = false;
    }

    // Muse Glimmer: the closing sentence and the next message's header. S.y has been written and is read with them
    void close_glimmer(Slot & S) {
        Job & j = *S.job;
        const std::vector<int32_t> v = S.gl->close(S.y, S.max_new - j.out.n_gen);
        if (v.empty()) return;
        fprintf(stderr, "g9-server: slot %d: thinking closed at %d tokens, %d left for the answer\n", S.id, S.gl->think_tokens(), S.max_new - j.out.n_gen - (int) v.size() + 1);
        S.T = S.cur;
        S.T.insert(S.T.end(), v.begin(), v.end());
        for (size_t k = 1; k < v.size(); ++k) S.gl->note(v[k]);
        for (size_t k = 1; k < v.size(); ++k) if (!emit(S, v[k])) { end(S); return; }
        S.first = S.ready = false;
    }

    // one step for every writing slot, as many together as the engine takes
    void write() {
        std::vector<Slot *> v;
        for (Slot & S : S_) {
            if (!S.job || !S.ready) continue;
            if (S.job->cancel || S.job->gone()) { S.job->out.finish = "cancelled"; end(S); continue; }
            v.push_back(&S);
        }
        if (piped(v)) { guard(v, [&] { pipe(v); }); return; }
        for (size_t a = 0; a < v.size() && dead_.empty();) {   // a dead engine has ended every request in v
            const size_t n = std::min<size_t>(i_.batch, v.size() - a);
            const std::vector<Slot *> g(v.begin() + a, v.begin() + a + n);
            guard(g, [&] { step(g); });
            a += n;
        }
    }
    // two groups in flight on two cards (g9plug::Pipeline): every writing chat must be able to take part, else the usual steps run
    bool piped(const std::vector<Slot *> & v) const {
        if (!pipe_ || pipe_->pipe_rows() < 2 || v.size() < 2 || v.size() > 2 * (size_t) pipe_->pipe_lanes()) return false;
        return std::all_of(v.begin(), v.end(), [&](const Slot * S) { return S->job->r.imgs.empty() && pipe_room(*S); });
    }
    bool pipe_room(const Slot & S) const { return (int) S.cur.size() + pipe_->pipe_rows() + 2 < i_.n_ctx; }
    // some rounds of it, fewer when a chat of a group ends or a request waits; one while a prompt is being read
    void pipe(const std::vector<Slot *> & v) {
        static const int most = std::max(1, (getenv("G9_PIPE_STEPS") ? atoi(getenv("G9_PIPE_STEPS")) : 16) / 2);
        const bool reading = std::any_of(S_.begin(), S_.end(), [](const Slot & S) { return S.job && !S.ready; });
        std::vector<Slot *> grp[2];
        for (size_t i = 0; i < v.size(); ++i) grp[i < (v.size() + 1) / 2 ? 0 : 1].push_back(v[i]);
        Laid laid[2];
        PipeTurns turns(reading ? 1 : most);
        pipe_groups(
            [&](int g) {
                const bool over = std::any_of(grp[g].begin(), grp[g].end(), [&](const Slot * S) { return !S->job || !S->ready || S->job->cancel || S->job->gone() || !pipe_room(*S); });
                if (!turns.next(g, over, waiting())) return false;
                const int n = (int) grp[g].size(), rows = pipe_->pipe_rows();
                laid[g] = lay(grp[g], rows, rows / n - 1);
                return true;
            },
            [&](int g) { pipe_->far(g, laid[g].runs.data(), (int) laid[g].runs.size()); },
            [&](int g) { pipe_->home(g, laid[g].whole ? 0 : laid[g].top); },
            [&](int g) { settle(grp[g]); });
    }
    bool waiting() {   // a request that could have a slot now
        if (std::all_of(S_.begin(), S_.end(), [](const Slot & S) { return (bool) S.job; })) return false;
        std::lock_guard<std::mutex> lk(qm_);
        return !q_.empty();
    }

    struct Laid { std::vector<g9plug::Run> runs; int top = 0; bool whole = false; };
    void step(const std::vector<Slot *> & g) {
        const Laid l = lay(g, i_.rows, drafts_);
        e_->step(l.runs.data(), (int) l.runs.size(), l.whole ? 0 : l.top);
        settle(g);
    }
    // the chats' runs for one pass of at most `rows` tokens: each its next token and up to `most` guesses
    Laid lay(const std::vector<Slot *> & g, int rows, int most) {
        Laid l;
        std::vector<g9plug::Run> & runs = l.runs;
        int left = rows - (int) g.size(), & top = l.top;
        bool & whole = l.whole;
        if (writers_) writers_->writers((int) g.size());
        for (Slot * p : g) {
            Slot & S = *p;
            Job & j = *S.job;
            S.d.assign(1, S.y);
            const int room = std::min({drafts_, most, left, S.max_new - j.out.n_gen, i_.n_ctx - (int) S.cur.size() - 2});
            if (room > 0) {
                S.d.resize(1 + room);
                int n = std::max(0, std::min(room, e_->draft(S.id, S.y, &S.d[1], room)));
                for (int k = 0; k < n; ++k) if (S.d[1 + k] < 0 || S.d[1 + k] >= i_.n_vocab) n = k;
                S.d.resize(1 + n);
                left -= n;
            }
            const int K = topk(S);
            if (j.r.logprobs >= 0 || K <= 0 || K > i_.top) whole = true; else top = std::max(top, K);
            runs.push_back({S.id, S.d.data(), (int) S.d.size()});
        }
        return l;
    }
    // the pass's rows: what each chat keeps and writes, and its next token
    void settle(const std::vector<Slot *> & g) {
        // every row is read before a commit: an engine may use its buffers again then
        struct Then { int keep; bool more; int32_t y; };
        std::vector<Then> then;
        int row = 0;
        for (Slot * p : g) {
            Slot & S = *p;
            Job & j = *S.job;
            const int nd = (int) S.d.size() - 1;
            Then t{0, true, -1};
            int k = 0;
            for (;;) {   // a draft is taken while it is the sampler's own token there
                const int32_t u = pick(S, row + k);
                // Glimmer: the end and the token that fills the thinking budget are never kept drafts, as in its own engine
                if (k == nd || u != S.d[1 + k] || (S.gl && (S.gl->ends(u) || S.gl->due()))) { t.y = u; break; }
                ++k;
                t.more = emit(S, u);
                if (!t.more || j.wrap) break;
            }
            // The token that ends a reply is never kept, whether it was a guess or not: the next turn then goes on from the same
            // place as with Ruby's own engine. A draft that filled the thinking budget is left pending for close_think().
            const bool discard_stop = !t.more;
            t.keep = discard_stop || (t.more && j.wrap) ? k : 1 + k;
            if (t.more && j.wrap) S.y = S.d[k];
            const int accepted = native_ && discard_stop ? k - 1 : k;   // as the native loop counts
            j.out.cycles += nd > 0; j.out.accepted += accepted;
            j.out.by[0].cycles += nd > 0; j.out.by[0].tokens += nd; j.out.by[0].kept += accepted;
            row += 1 + nd;
            then.push_back(t);
        }
        for (size_t i = 0; i < g.size(); ++i) {
            e_->commit(g[i]->id, then[i].keep);
            g[i]->cur.insert(g[i]->cur.end(), g[i]->d.begin(), g[i]->d.begin() + then[i].keep);
        }
        for (size_t i = 0; i < g.size(); ++i) {
            if (!then[i].more) end(*g[i]);
            else if (g[i]->job->wrap) close_think(*g[i]);   // with no room for that, S.y is the next step's token
            else next(*g[i], then[i].y);
        }
    }

    void end(Slot & S) {
        Job & j = *S.job;
        GenOut & o = j.out;
        const auto now = clk::now();
        if (!S.ready && S.first) { g_pf.end(S.id); o.t_prompt = std::chrono::duration<double>(now - S.t0).count(); }
        else o.t_gen = std::chrono::duration<double>(now - S.t1).count();
        if (j.err.empty())
            fprintf(stderr, "g9-server: %s, slot %d: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s, %d of %d drafts kept\n", name_.c_str(), S.id,
                    o.n_prompt, o.n_reused, o.t_prompt, o.n_gen, o.finish.c_str(), o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0, o.by[0].kept, o.by[0].tokens);
        LiveSlot & l = live_[S.id];
        l.n_prompt_cache = S.scope ? 0 : (int) S.cur.size();
        l.processing.store(false, std::memory_order_release);
        const std::shared_ptr<Job> p = std::move(S.job);
        S.job.reset(); S.gl.reset(); S.smp.reset();
        S.used = ++tick_;
        publish(*p, "", true);
    }

    std::unique_ptr<g9plug::Engine> e_;
    const g9plug::Info i_;
    const std::string name_;
    const PlugFamily fam_;
    g9plug::NativeLoop * const native_;
    g9plug::ImageReader * const pic_;
    g9plug::Writers * const writers_;
    g9plug::Pipeline * const pipe_;
    g9plug::RowWeight * const weight_;
    const int drafts_;
    std::vector<Slot> S_;
    std::unique_ptr<LiveSlot[]> live_;
    std::vector<float> lg_, kv_;
    std::vector<int32_t> ki_;
    uint64_t tick_ = 0, round_ = 0;
    std::string dead_;
    std::mutex qm_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<Job>> q_;
    std::atomic<bool> stop_{false};
    std::thread th_;
};

// The plugged-in engine for this file, card and start options, loaded, or null: Ruby's own engine runs then. not_for: a start
// option the plug-in point has no part for, or empty.
// need: the options only some engines take (g9plug::Can), for_what: their names.
static std::unique_ptr<GenEngine> plug_engine(g9plug::Want w, PlugFamily family, int card, const std::string & not_for, unsigned need, const std::string & for_what, int & n_ctx, int & drafts) {
    const std::string & mode = engine_mode ? *engine_mode : engine_env_mode;
    const std::vector<g9plug::Entry> v = g9plug::to_try(mode);
    const bool named = mode != "auto" && mode != "off";
    const char * loop = getenv("G9_ENGINE_LOOP");
    const bool requested = loop && strcmp(loop, "1") == 0;
    const bool native = requested && named && engine_mode.has_value() && w.slots == 1;
    if (engine_check && requested && !native) {
        fprintf(stderr, "g9-server: --engine-check with G9_ENGINE_LOOP=1 requires --engine NAME and --slots 1\n");
        return nullptr;
    }
    if (requested && !native && mode != "off")
        fprintf(stderr, "g9-server: G9_ENGINE_LOOP=1 is not used: it needs --engine NAME and --slots 1\n");
    const auto no = [&](const std::string & what) {
        fprintf(stderr, "g9-server: %s; Ruby's own engine runs\n", what.c_str());
        return std::unique_ptr<GenEngine>();
    };
    if (v.empty()) return named ? no("--engine " + mode + ": this build has no engine of that name") : nullptr;
    const std::string who = named ? "engine " + mode : "plugged-in engines";
    if (!not_for.empty()) return no(who + ": not with " + not_for);
#ifdef G9_TEST_ENGINE
    const std::vector<g9plug::Card> cards = g9plug::list_cards(getenv("G9_TOY_SYS") ? getenv("G9_TOY_SYS") : "/sys");
#else
    const std::vector<g9plug::Card> cards = g9plug::list_cards();
#endif
    if (card < 0 || card >= (int) cards.size()) return no(who + ": card " + std::to_string(card) + " not found");
    w.card = cards[card];
    w.print = g9plug::layout_print(*w.file);
    for (const g9plug::Entry & e : v) {
        const std::string tag = std::string("engine ") + e.name;
        try {
            if (e.api != g9plug::API) throw std::runtime_error("written for version " + std::to_string(e.api) + " of the plug-in point, this is " + std::to_string(g9plug::API));
            if (need & ~e.can) throw std::runtime_error("not with " + for_what);
            const g9plug::Offer o = e.check(w);
            if (!o.no.empty()) throw std::runtime_error(o.no);
            if (o.n_ctx < 256 || o.n_ctx > w.n_ctx || (w.ctx_given && o.n_ctx < w.n_ctx)) throw std::runtime_error("no room for a context of " + std::to_string(w.n_ctx) + " tokens");
            const auto t0 = clk::now();
            std::unique_ptr<g9plug::Engine> m = e.load(w, o);
            if (!m) throw std::runtime_error("it did not load");
            const g9plug::Info i = m->info();
            if (i.slots != w.slots || i.n_ctx != o.n_ctx) throw std::runtime_error("it loaded with other sizes than it offered");
            const int offered_drafts = w.drafts >= 0 ? std::min(w.drafts, i.drafts) : i.drafts;   // --mtp N holds, whatever the engine offers
            if (engine_check) exit(g9plug::Check(*m).run(native, offered_drafts) ? 1 : 0);
            auto g = std::make_unique<PlugEngine>(w.path, std::move(m), e.name, family, native, offered_drafts);
            no_hip = i.own_gpu;
            n_ctx = o.n_ctx; drafts = offered_drafts;
            fprintf(stderr, "g9-server: engine %s on card %d (%s, %s), file layout %s, loaded in %.1f s: %d x %d tokens, up to %d drafts a step (--engine off: Ruby's own)\n",
                    e.name, w.card.id, w.card.isa.c_str(), w.card.pci.c_str(), w.print.c_str(), std::chrono::duration<double>(clk::now() - t0).count(), i.slots, i.n_ctx, offered_drafts);
            return g;
        } catch (const std::exception & x) { fprintf(stderr, "g9-server: %s: %s (file layout %s, card %s)\n", tag.c_str(), x.what(), w.print.c_str(), w.card.isa.c_str()); }
    }
    return no("no plugged-in engine for this start");
}
