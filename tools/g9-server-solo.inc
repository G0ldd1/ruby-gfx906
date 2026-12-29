// Included by g9-server.cpp after FlintEngine. One engine for the models that run a single sequence with recurrent state and
// append-only KV rows: Nemotron-Labs-Cascade-3 and NemoChonk. It keeps a chat between requests as FlintEngine does: the prefix
// the request shares with the state, else the longest checkpoint inside it.
struct SoloModel {
    virtual ~SoloModel() = default;
    virtual const char * name() const = 0;
    virtual int n_vocab() const = 0;
    virtual int n_embd() const = 0;
    virtual int chunk() const = 0;                                        // prompt tokens a pass
    virtual int n_past() const = 0;
    virtual void reset() = 0;
    virtual void read(const int32_t * ids, int n, float * logits) = 0;    // logits: the last token's, or null
    virtual void resume(const int32_t * seq, int n) = 0;                  // the state regions hold the state after seq[0, n)
    virtual std::vector<StateRegion> regions() const = 0;
    virtual hipStream_t stream() const = 0;
    // an MTP head: verify reads y and the head's draft in one pass, settle keeps the draft's row or takes it back
    virtual bool drafts() const { return false; }
    virtual int32_t verify(int32_t, int32_t *) { return -1; }
    virtual void settle(bool) {}
    virtual void pair_logits(int, float *) {}
};

struct SoloCascade final : SoloModel {
    Cascade m;
    SoloCascade(const GGUFFile & f, int n_ctx, bool kv_fold = false) : m(f, n_ctx, kv_fold) {}
    const char * name() const override { return "Cascade-3"; }
    int n_vocab() const override { return m.n_vocab(); }
    int n_embd() const override { return 2688; }
    int chunk() const override { return Cascade::chunk; }
    int n_past() const override { return m.n_past(); }
    void reset() override { m.reset(); }
    void read(const int32_t * ids, int n, float * lg) override { m.read(ids, n, lg != nullptr); if (lg) m.logits_to_host(lg); }
    void resume(const int32_t * seq, int n) override { m.resume(seq, (size_t) n); }
    std::vector<StateRegion> regions() const override { return m.state_regions(); }
    hipStream_t stream() const override { return m.stream(); }
};

struct SoloNemoChonk final : SoloModel {
    NemoChonk m;
    int vocab, width;
    NemoMtpStats stats;
    SoloNemoChonk(const GGUFFile & f, const NemoChonkConfig & c, int n_ctx, const std::string & draft, bool kv_fold = false) : m(f, n_ctx, draft, kv_fold), vocab(c.vocab), width(c.width) {}
    ~SoloNemoChonk() override { stats.report(); }
    const char * name() const override { return "NemoChonk"; }
    int n_vocab() const override { return vocab; }
    int n_embd() const override { return width; }
    int chunk() const override { return NemoChonk::chunk; }
    int n_past() const override { return m.n_past(); }
    void reset() override { m.reset(); }
    void read(const int32_t * ids, int n, float * lg) override {
        const auto & v = m.read(ids, n, lg != nullptr);
        if (!lg) return;
        for (float x : v) if (!std::isfinite(x)) throw std::runtime_error("NemoChonk: non-finite logits");
        std::copy(v.begin(), v.end(), lg);
    }
    void resume(const int32_t *, int n) override { m.resume(n); }
    std::vector<StateRegion> regions() const override { return m.state_regions(); }
    hipStream_t stream() const override { return m.stream(); }
    bool drafts() const override { return m.has_draft(); }
    int32_t verify(int32_t y, int32_t * top) override { return m.verify(y, stats, top); }
    void settle(bool kept) override { m.settle(kept, stats); }
    void pair_logits(int row, float * lg) override { m.pair_logits(row, lg); }
};

class SoloEngine final : public GenEngine {
public:
    SoloEngine(const std::string & path, int n_ctx, int dev, const std::string & draft, bool kv_fold = false) : n_ctx_(n_ctx), dev_(dev) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));
        f_.open(path);
        const ModelConfig mc = load_config(f_);
        if (Cascade::matches(mc)) m_ = std::make_unique<SoloCascade>(f_, n_ctx, kv_fold);
        else m_ = std::make_unique<SoloNemoChonk>(f_, mc.nemo, n_ctx, kv_fold ? std::string() : draft, kv_fold);
        ck_ = std::make_unique<CheckpointStore>(m_->regions(), 0, ckpt_host_bytes());
        warmup();
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return m_->n_embd(); }
    // G9_WARMUP (default 1): a prompt of a few passes, a decode step and a draft at load, then reset
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        SoloModel & m = *m_;
        const int n = std::min(2 * m.chunk() + 32, n_ctx_ - 16);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        std::vector<float> lg(m.n_vocab());
        m.reset();
        for (int a = 0; a < n;) { const int k = std::min(m.chunk(), n - a); m.read(&w[a], k, a + k == n ? lg.data() : nullptr); a += k; }
        m.read(&w[0], 1, lg.data());
        if (m.drafts()) { int32_t top[2]; m.verify(w[1], top); m.settle(false); }
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        SoloModel & m = *m_;
        if (T.empty()) throw std::runtime_error("empty prompt");
        if (room_left(n_ctx_, T.size()) < 1) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        if (!r.imgs.empty()) throw std::runtime_error(std::string(m.name()) + " takes text only");
        std::lock_guard<std::mutex> lk(mu_);
        g9native::RunningSlot native_slot(native_active_);
        G9_CK(hipSetDevice(dev_));
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        const auto t0 = clk::now();
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min<size_t>(L, N - 1);   // at least the last prompt token is read (its logits)
        if (g9cache::moved(scope_, r.scope, *ck_)) L = 0;
        if (L < cur_.size() || m.n_past() != (int) cur_.size()) {   // the recurrent state cannot go back: a checkpoint, or from the start
            const std::vector<int32_t> pre(T.begin(), T.begin() + L);
            const size_t rr = ck_->restore_longest(pre, m.stream(), [](const std::vector<int32_t> &, const std::string &) { return true; });
            if (rr == 0) m.reset();
            else m.resume(T.data(), (int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) ck_->drop_after(L);
        out.n_reused = (int) L;
        std::vector<float> lg(m.n_vocab());
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const int n = std::min(m.chunk(), e - a);
                    m.read(&T[a], n, a + n == N ? lg.data() : nullptr);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            // a checkpoint before the prompt's changing end too: a chat template writes the last turn differently once the
            // conversation goes on (the thinking left out), and this state cannot be cut back to where the two part
            ck_->prefill(T, (int) L, m.stream(), feed, [] {}, [](size_t) { return std::string(); }, r.sys_end, true);
            feed(std::max((int) cur_.size(), N - 1), N);
            Sampler smp(r.sp, m.n_vocab());
            if (r.grammar) smp.set_tool_grammar(*tx, *r.grammar);
            const auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            const int max_new = std::min(r.max_tokens, room_left(n_ctx_, N));
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            // G9_THINK_ROOM, as FlintEngine
            int think_budget = 0, n_think = 0;
            bool in_think = false, wrap_now = false;
            std::vector<int32_t> wrap_toks;
            if (r.think_room && r.think_end >= 0 && r.logprobs < 0) {
                think_budget = max_new >= 1024 ? max_new - std::min(std::max(512, max_new / 4), max_new / 2) : 0;
                if (r.think_max > 0) think_budget = think_budget ? std::min(think_budget, r.think_max) : r.think_max;
                in_think = r.think_open;
                if (think_budget > 0) {
                    wrap_toks = tx->tokenize("\n\n" + r.think_msg + "\n", false, false);
                    wrap_toks.push_back(r.think_end);
                }
            }
            auto pick = [&]() {
                int32_t y = smp.sample(lg.data());
                if (!smp.allowed(y) && !smp.release_if_cut(y)) y = smp.sample_allowed(lg.data(), y);
                return y;
            };
            // the reply takes token y (picked on lg): false when it ends there (out.finish set)
            auto emit = [&](int32_t y) {
                smp.accept(y);
                if (tx->is_eog(y) || r.fim.stops(y)) { out.finish = "stop"; return false; }
                if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), y, r.logprobs));
                const size_t before_piece = out.text.size();
                out.text += tx->piece(y, std::binary_search(r.keep.begin(), r.keep.end(), y));
                ++out.n_gen;
                if (trim_new_stop(out.text, before_piece, r.stop, out.stop_word)) { out.finish = "stop"; return false; }
                if (out.n_gen >= max_new) return false;
                if (think_budget > 0) {
                    if (y == r.think_end) in_think = false;
                    else if (y == r.think_start) in_think = true;
                    else if (in_think) ++n_think;
                    if (in_think && n_think >= think_budget && utf8_ok(out.text) == out.text.size()) wrap_now = true;
                }
                if (r.whole) {   // nobody reads the text yet; the client may still have left
                    if (r.gone && r.gone->load(std::memory_order_relaxed)) { out.finish = "cancelled"; return false; }
                    return true;
                }
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                return true;
            };
            // y is picked but not in the state yet. The thinking reached its budget: y (held: already in the state), the closing
            // sentence and the closing tag, then the answer's first token. false: no room left, the reply goes on as it was
            int32_t y = max_new > 0 ? pick() : 0;
            auto close_think = [&](bool held) {
                wrap_now = false;
                const int k = (int) wrap_toks.size();
                if (max_new - out.n_gen - k < 1) { think_budget = 0; return false; }
                fprintf(stderr, "g9-server: %s: thinking closed at %d tokens, %d left for the answer\n", m.name(), n_think, max_new - out.n_gen - k);
                think_budget = 0; in_think = false;
                if (!held) { m.read(&y, 1, nullptr); cur_.push_back(y); }
                for (int32_t t : wrap_toks) {
                    smp.accept(t);
                    out.text += tx->piece(t, std::binary_search(r.keep.begin(), r.keep.end(), t));
                    ++out.n_gen;
                }
                for (int a = 0; a < k;) { const int n = std::min(m.chunk(), k - a); m.read(&wrap_toks[a], n, a + n == k ? lg.data() : nullptr); a += n; }
                cur_.insert(cur_.end(), wrap_toks.begin(), wrap_toks.end());
                y = pick();
                return true;
            };
            // Greedy without penalties, a grammar or log-probabilities takes the card's own picks; anything else picks on the row's logits
            const bool top1 = r.sp.temp <= 0 && smp.topk_needed() == 1 && !r.grammar && r.logprobs < 0;
            for (bool more = max_new > 0; more;) {
                if (!emit(y)) break;
                if (wrap_now && close_think(false)) continue;
                if (!m.drafts() || m.n_past() < 1 || max_new - out.n_gen < 2) {
                    m.read(&y, 1, lg.data());
                    cur_.push_back(y);
                    y = pick();
                    continue;
                }
                int32_t top[2];
                const int32_t d = m.verify(y, top);
                if (!top1) m.pair_logits(0, lg.data());
                const int32_t u = top1 ? top[0] : pick();
                const bool kept = u == d;   // the draft is the sampler's own pick
                m.settle(kept);
                cur_.push_back(y);
                ++out.cycles;
                ++out.by[0].cycles; ++out.by[0].tokens;
                y = u;
                if (!kept) continue;
                cur_.push_back(u);
                ++out.accepted;
                ++out.by[0].kept;
                if (!emit(u)) break;
                if (wrap_now && close_think(true)) continue;
                if (top1) y = top[1];
                else { m.pair_logits(1, lg.data()); y = pick(); }
            }
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (const ReadGone &) {
            if (m.n_past() == (int) cur_.size() && cur_.size() > L) {
                ck_->save(cur_, m.stream(), "");
                G9_CK(hipStreamSynchronize(m.stream()));
                fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
            } else { m.reset(); cur_.clear(); }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {
            m.reset(); cur_.clear(); ck_->clear();
            throw;
        }
        if (out.cycles) fprintf(stderr, "g9-server: %s drafts %d, kept %d (%.0f %%)\n", m.name(), out.cycles, out.accepted, 100.0 * out.accepted / out.cycles);
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        on_text(out.text, true);
        return out;
    }
private:
    GGUFFile f_;
    std::unique_ptr<SoloModel> m_;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;   // the tokens the state holds
    g9cache::Scope scope_;       // the session the state belongs to (X-Ruby-Session), or none
    int n_ctx_;
    int dev_ = 0;
    std::mutex mu_;
};
