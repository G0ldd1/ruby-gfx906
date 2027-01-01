// Included by g9-server.cpp after FlintEngine. One engine for the models that run a single sequence with recurrent state and
// append-only KV rows: Nemotron-Labs-Cascade-3, NemoChonk and Gemma 4. It keeps a chat between requests as FlintEngine does: the prefix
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
    // several drafts a cycle: check reads y, the token after `seen`, and the drafts after it (col[0] = y) in one pass and returns the columns,
    // 0: not this model; topk gives the K largest logits of each, keep the columns that stay read. drafter: whose drafts they were (GenOut::by)
    static constexpr int max_columns = 8;
    virtual int check(const std::vector<int32_t> &, int32_t, int, int32_t *) { return 0; }
    virtual int drafter() const { return 0; }
    // the token a turn starts with, or null. The last one of a prompt opens the reply: up to there the next turn's prompt is the same, whatever
    // the template then makes of the reply, so that is where the checkpoint goes (SoloEngine::prefill_turn)
    virtual const char * turn_start() const { return nullptr; }
    // pictures: n rows of n_embd floats at ordinary positions, read in one pass (lg as read's)
    virtual bool images() const { return false; }
    virtual void read_rows(const float *, int, float *) { throw std::runtime_error("this model takes text only"); }
    virtual void topk(int, int, int32_t *, float *) {}
    virtual void keep(int) {}
};

struct SoloCascade final : SoloModel {
    Cascade m;
    SoloCascade(const GGUFFile & f, int n_ctx) : m(f, n_ctx) {}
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
    // Drafts from the text so far, where the reply repeats an earlier stretch of the chat (a file being edited, a tool result): the
    // model has no drafter here. Without a match there is nothing to check, and the plain decode step runs. G9_CASCADE_LOOKUP=0: never.
    // A match of 10 tokens to start with, 6 to 32 as its drafts are kept or turned down.
    SuffixIndex ix;
    int need = 10, columns = 0;
    const bool lookup = !getenv("G9_CASCADE_LOOKUP") || atoi(getenv("G9_CASCADE_LOOKUP")) != 0;
    int check(const std::vector<int32_t> & seen, int32_t y, int room, int32_t * col) override {
        static_assert(max_columns >= Cascade::few);
        if (room < 1) return 0;
        // no draft: the token by itself, a check of one column. Its largest logits come off the card, not the whole row
        col[0] = y;
        columns = 1;
        if (!lookup || room < 2) { m.check(col, 1); return 1; }
        ix.sync(seen.data(), seen.size());
        const int n = (int) seen.size() + 1;
        auto at = [&](int i) { return i + 1 < n ? seen[i] : y; };
        const auto hit = ix.find(seen.data(), seen.size(), at, n, col + 1, std::min(room, (int) Cascade::few) - 1, need, true, true);
        columns = 1 + std::max(0, (int) hit.c);
        m.check(col, columns);
        return columns;
    }
    void topk(int rows, int K, int32_t * ids, float * vals) override { m.topk(rows, K, ids, vals); }
    void pair_logits(int row, float * lg) override { m.check_logits_to_host(lg, row); }
    int drafter() const override { return 1; }
    void keep(int n) override {
        m.keep(n);
        const int drafted = columns - 1, kept = n - 1;
        if (!drafted) return;
        need = kept == drafted ? std::max(6, need - 1) : kept * 2 < drafted ? std::min(32, need + 4) : need;
    }
};

struct SoloGemma4 final : SoloModel {
    GGUFFile head;
    std::unique_ptr<Gemma4> p;
    Gemma4 & m;
    int depth;
    float gap;
    static std::unique_ptr<Gemma4> load(const GGUFFile & f, const Gemma4Config & c, int n_ctx, const std::string & draft, GGUFFile & head) {
        if (!draft.empty()) head.open(draft);
        return std::make_unique<Gemma4>(f, c, n_ctx, draft.empty() ? nullptr : &head);
    }
    SoloGemma4(const GGUFFile & f, const Gemma4Config & c, int n_ctx, const std::string & draft, int depth, float gap)
        : p(load(f, c, n_ctx, draft, head)), m(*p), depth(draft.empty() ? 0 : depth), gap(gap) {}
    Gemma4Drafts drafts;
    int columns = 0;
    int check(const std::vector<int32_t> & seen, int32_t y, int room, int32_t * col) override {
        static_assert(max_columns >= Gemma4::few);
        col[0] = y;
        columns = 1 + drafts.propose(m, seen, y, room - 1, depth, gap, col + 1);
        m.check(col, columns);
        return columns;
    }
    void topk(int rows, int K, int32_t * ids, float * vals) override { m.topk(rows, K, ids, vals); }
    void pair_logits(int row, float * lg) override { m.logits_to_host(lg, row); }
    int drafter() const override { return drafts.from_text ? 1 : 0; }
    const char * turn_start() const override { return "<|turn>"; }
    bool images() const override { return m.takes_rows(); }
    void read_rows(const float * rows, int n, float * lg) override { m.read_rows(rows, n, lg != nullptr); if (lg) m.logits_to_host(lg); }
    void keep(int n) override { m.keep(n); drafts.result(columns - 1, n - 1); }
    const char * name() const override { return "Gemma 4"; }
    int n_vocab() const override { return m.n_vocab(); }
    int n_embd() const override { return m.n_embd(); }
    int chunk() const override { return Gemma4::chunk; }
    int n_past() const override { return m.n_past(); }
    void reset() override { m.reset(); }
    void read(const int32_t * ids, int n, float * lg) override { m.read(ids, n, lg != nullptr); if (lg) m.logits_to_host(lg); }
    void resume(const int32_t *, int n) override { m.resume(n); }
    std::vector<StateRegion> regions() const override { return m.state_regions(); }
    hipStream_t stream() const override { return m.stream(); }
};

struct SoloNemoChonk final : SoloModel {
    NemoChonk m;
    int vocab, width;
    NemoMtpStats stats;
    SoloNemoChonk(const GGUFFile & f, const NemoChonkConfig & c, int n_ctx, const std::string & draft) : m(f, n_ctx, draft), vocab(c.vocab), width(c.width) {}
    ~SoloNemoChonk() override { stats.report(); }
    const char * name() const override { return "NemoChonk"; }
    int n_vocab() const override { return vocab; }
    int n_embd() const override { return width; }
    int chunk() const override { return NemoChonk::chunk(); }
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
    SoloEngine(const std::string & path, int n_ctx, int dev, const std::string & draft, int depth = 0, float gap = 0) : n_ctx_(n_ctx), dev_(dev) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));
        f_.open(path);
        const ModelConfig mc = load_config(f_);
        if (Cascade::matches(mc)) m_ = std::make_unique<SoloCascade>(f_, n_ctx);
        else if (mc.arch == Arch::GEMMA4) m_ = std::make_unique<SoloGemma4>(f_, mc.gemma, n_ctx, draft, depth, gap);
        else m_ = std::make_unique<SoloNemoChonk>(f_, mc.nemo, n_ctx, draft);
        ck_ = std::make_unique<CheckpointStore>(m_->regions(), 0, ckpt_host_bytes());
        if (const char * t = m_->turn_start()) if (const auto id = tx->tokenize(t, false, true); id.size() == 1) turn_ = id[0];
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
        for (int32_t col[SoloModel::max_columns], n = 0; n < 2 && m.check(w, w[1], SoloModel::max_columns, col); ++n) m.keep(1);
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        SoloModel & m = *m_;
        if (T.empty()) throw std::runtime_error("empty prompt");
        if (room_left(n_ctx_, T.size()) < 1) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        if (!r.imgs.empty() && !m.images()) throw std::runtime_error(std::string(m.name()) + " takes text only");
        for (auto & im : r.imgs) {   // sequential spans, inside the prompt, not its last token; each is read in one pass
            if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: sequential image rows only");
            if (im.at < 0 || im.at + im.nx >= (int) T.size()) throw std::runtime_error("internal: an image span outside the prompt");
            if ((int) im.embd->size() != im.nx * m.n_embd()) throw std::runtime_error("internal: image rows are not the decoder width");
            if (im.nx > m.chunk()) throw std::runtime_error("an image of more than " + std::to_string(m.chunk()) + " rows");
            if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
        }
        std::lock_guard<std::mutex> lk(mu_);
        g9native::RunningSlot native_slot(native_active_);
        G9_CK(hipSetDevice(dev_));
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        const auto t0 = clk::now();
        // a length that cuts an image span: back to the span's start (a span is kept whole or read again), as InkEngine
        auto uncut = [&](size_t n) {
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        std::vector<ImgKey> req;   // this request's image spans, by full identity (position, rows, the file's SHA-256)
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min(L, img_agree(cur_imgs_, req, L));
        L = std::min<size_t>(L, N - 1);   // at least the last prompt token is read (its logits)
        if (g9cache::moved(scope_, r.scope, *ck_)) L = 0;
        L = uncut(L);
        if (L < cur_.size() || m.n_past() != (int) cur_.size()) {   // the recurrent state cannot go back: a checkpoint, or from the start
            const std::vector<int32_t> pre(T.begin(), T.begin() + L);
            size_t rr = ck_->restore_longest(pre, m.stream(), [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
            if (rr > 0 && uncut(rr) != rr) rr = 0;   // never inside an image
            if (rr == 0) m.reset();
            else m.resume(T.data(), (int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) ck_->drop_after(L);
        cur_imgs_.clear();   // the state's spans: those below L now, the request's once the prompt is read
        for (auto & k : req) if ((size_t) k.at < L) cur_imgs_.push_back(k);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        std::vector<float> lg(m.n_vocab());
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const ImgSpan * im = nullptr;
                    int n = std::min(m.chunk(), e - a);
                    for (auto & s : r.imgs) {
                        if (s.at == a) im = &s;
                        else if (s.at > a && s.at < a + n) n = s.at - a;   // text up to the next image
                    }
                    if (im) {
                        n = im->nx;
                        if (a + n > e) throw std::runtime_error("internal: a pass cut inside an image");
                        m.read_rows(im->embd->data(), n, nullptr);
                    } else m.read(&T[a], n, a + n == N ? lg.data() : nullptr);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            // a checkpoint before the prompt's changing end too: a chat template writes the last turn differently once the
            // conversation goes on (the thinking left out), and this state cannot be cut back to where the two part
            if (!prefill_turn(T, (int) L, feed, r.sys_end, r.imgs, req))
                ck_->prefill(T, (int) L, m.stream(), feed, [] {}, [&](size_t n) { return img_ident(req, n); }, r.sys_end, true);
            cur_imgs_ = req;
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
                int32_t col[SoloModel::max_columns];
                if (const int n = m.check(cur_, y, std::min(max_new - out.n_gen, room_left(n_ctx_, cur_.size())), col)) {
                    // the sampler's picks on the card's K largest logits; a grammar and log-probabilities need the whole rows
                    const int K = r.grammar || r.logprobs >= 0 ? 0 : smp.topk_needed();
                    int32_t ids[SoloModel::max_columns * 64];
                    float vals[SoloModel::max_columns * 64];
                    if (K) m.topk(n, K, ids, vals);
                    auto pick_at = [&](int row) {
                        if (K) return smp.sample_topk(ids + row * K, vals + row * K, K);
                        m.pair_logits(row, lg.data());
                        return pick();
                    };
                    int i = 0;   // columns 0 .. i are right
                    bool closed = false;
                    for (y = pick_at(0); i + 1 < n && y == col[i + 1]; y = pick_at(i)) {
                        ++i;
                        if (!(more = emit(y)) || (closed = wrap_now)) break;
                    }
                    m.keep(i + 1);
                    cur_.insert(cur_.end(), col, col + i + 1);
                    if (n > 1) {
                        ++out.cycles;
                        out.accepted += i;
                        auto & by = out.by[m.drafter()];
                        ++by.cycles; by.tokens += n - 1; by.kept += i;
                    }
                    if (more && closed && !close_think(true)) y = pick_at(i);
                    continue;
                }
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
                ck_->save(cur_, m.stream(), img_ident(req, cur_.size()));
                G9_CK(hipStreamSynchronize(m.stream()));
                fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
            } else { m.reset(); cur_.clear(); cur_imgs_.clear(); }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {
            m.reset(); cur_.clear(); cur_imgs_.clear(); ck_->clear();
            throw;
        }
        if (const int d = out.by[0].tokens + out.by[1].tokens; d) fprintf(stderr, "g9-server: %s drafts %d, kept %d (%.0f %%)\n", m.name(), d, out.accepted, 100.0 * out.accepted / d);
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        on_text(out.text, true);
        return out;
    }
private:
    // Tokens [from, size - 1) with a checkpoint where the reply's turn starts: a next turn reads that reply and its own message, no more.
    // 256 new tokens or more get one 128 to 255 before their end as well (as CheckpointStore::prefill), for a client that edits the last
    // message. None at the end: it would be a few tokens after the first. With images, one where the last of them ends, and each carries
    // the identity of the images below it. false: no turn start among the last 64, nothing done
    template <class Feed> bool prefill_turn(const std::vector<int32_t> & T, int from, Feed feed, int sys_cut, const std::vector<ImgSpan> & imgs,
                                            const std::vector<ImgKey> & req) {
        const int end = (int) T.size() - 1;
        int turn = end;
        while (turn > from && turn > end - 64 && T[turn] != turn_) --turn;
        if (turn_ < 0 || turn <= from || T[turn] != turn_) return false;
        ck_->drop_after(from);
        int after = 0;   // where the last image ends: a later question about the same images starts there
        for (auto & im : imgs) after = std::max(after, im.at + im.nx);
        const int tail = end - from < 256 ? 0 : (end / 128 - 1) * 128;
        int cuts[] = {sys_cut, after, tail, turn};
        std::sort(cuts, cuts + 4);
        for (int cut : cuts) {
            for (auto & im : imgs) if (im.at < cut && cut < im.at + im.nx) cut = im.at;   // not inside an image
            if (cut <= from || cut > turn) continue;
            feed(from, cut);
            ck_->save({T.begin(), T.begin() + cut}, m_->stream(), img_ident(req, cut), cut == tail && cut != sys_cut && cut != after && cut != turn);
            from = cut;
        }
        feed(from, end);
        return true;
    }
    int32_t turn_ = -1;
    std::vector<ImgKey> cur_imgs_;   // the image spans the state holds, by full identity (src/core/img_ident.h)
    GGUFFile f_;
    std::unique_ptr<SoloModel> m_;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;   // the tokens the state holds
    g9cache::Scope scope_;       // the session the state belongs to (X-Ruby-Session), or none
    int n_ctx_;
    int dev_ = 0;
    std::mutex mu_;
};
