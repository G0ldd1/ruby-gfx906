// Dory 2.0 behind Ruby's plug-in point (src/engine/engine.h).
//   --mtp-file FILE: the trained guesser (engines/dory2/guesser.py makes the file; for 2 loops).
//   G9_DORY_LOOPS=1 .. 4: how often the looped layers run (default 2). A chat keeps the count it began with, so it is a start option.
#include "../../src/engine/engine.h"
#include "device.h"
#include "dory2.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace {
using namespace g9;

int loops() {
    const char * e = getenv("G9_DORY_LOOPS");
    return e && *e ? atoi(e) : 2;
}

// --mtp-file, else the one mtp-*.gguf beside the model that is Dory's guesser
std::string guesser_of(const g9plug::Want & w) {
    if (!w.mtp_file.empty() || w.drafts == 0) return w.mtp_file == "none" || w.drafts == 0 ? "" : w.mtp_file;
    std::string found;
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::path(w.path).parent_path();
    for (const auto & e : std::filesystem::directory_iterator(dir.empty() ? "." : dir, ec)) {
        const std::string n = e.path().filename().string();
        if (n.rfind("mtp-", 0) != 0 || e.path().extension() != ".gguf") continue;
        try {
            GGUFFile g;
            g.open(e.path().string());
            if (g.arch() != "dory2-dflash2") continue;
        } catch (const std::exception &) { continue; }
        if (!found.empty()) { fprintf(stderr, "dory2: several guessers beside the model: none is used; name one with --mtp-file\n"); return ""; }
        found = e.path().string();
    }
    return loops() == 2 ? found : "";   // it was trained at 2 loops
}

int max_guesses(const g9plug::Want & w, const std::string & file) {
    if (file.empty()) return 0;
    return w.drafts < 0 ? Dory2::guesses : std::min(w.drafts, Dory2::guesses);
}

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// How many guesses are worth checking, from what this card and these replies have shown: the time of a pass by its rows, and how often
// a guess came true by how sure the guesser was. It only changes the speed: a checked word is the same whatever ran beside it.
struct Pace {
    static constexpr int N = Dory2::guesses, BINS = 10;
    double pass[N + 2], guess = 3.5;             // ms; pass[n]: n rows
    bool seen[N + 2] = {};
    double right[BINS], tried[BINS];
    double words = 0, spent = 0;                 // the last rounds with guesses, older ones counting less
    int rounds = 0, off = 0, wait = 32;
    float conf[N] = {}; int sent = 0;            // the round that runs
    long n_rounds[N + 1] = {}, n_plain = 0, n_kept = 0;
    Pace() {
        for (int n = 0; n < N + 2; ++n) pass[n] = 9.5 * (1 + 0.25 * (n - 1));
        for (int b = 0; b < BINS; ++b) { tried[b] = 20; right[b] = 20 * (b + 0.5) / BINS; }
    }
    static int bin(float c) { return std::min(BINS - 1, std::max(0, (int) (c * BINS))); }
    bool on() { if (off > 0) { --off; ++n_plain; return false; } return true; }
    int choose(const float * c, int max) {
        std::copy(c, c + max, conf);
        double words = 1, all = 1, best = 1 / (guess + pass[1]);
        int n = 0;
        for (int k = 1; k <= max; ++k) {
            all *= right[bin(c[k - 1])] / tried[bin(c[k - 1])];
            words += all;
            if (words / (guess + pass[k + 1]) > best) { best = words / (guess + pass[k + 1]); n = k; }
        }
        return sent = n;
    }
    void passed(int rows, double ms) {
        if (rows > N + 1) return;
        pass[rows] = seen[rows] ? pass[rows] + (std::min(ms, 2 * pass[rows]) - pass[rows]) * 0.05 : ms;
        if (!seen[rows]) { seen[rows] = true; for (int n = 1; n <= N + 1; ++n) if (!seen[n]) pass[n] = ms * (1 + 0.25 * (n - 1)) / (1 + 0.25 * (rows - 1)); }
    }
    void kept(int n, double ms) {   // n: the guesses that came true
        for (int k = 0; k < sent && k <= n; ++k) {
            const int b = bin(conf[k]);
            tried[b] = tried[b] * 0.995 + 1; right[b] = right[b] * 0.995 + (k < n);
        }
        ++n_rounds[sent]; n_kept += n;
        words = words * 0.95 + 1 + n; spent = spent * 0.95 + ms;
        if (++rounds >= 16 && words * pass[1] < spent) { off = wait; wait = std::min(2 * wait, 512); words = spent = 0; rounds = 0; }
    }
    void begin() { words = spent = 0; rounds = off = 0; wait = 32; }
    void print() const {
        fprintf(stderr, "dory2: guess %.2f ms; pass of 1 .. 6 rows", guess);
        for (int n = 1; n < N + 2; ++n) fprintf(stderr, " %.2f%s", pass[n], seen[n] ? "" : "?");
        fprintf(stderr, " ms; rounds with 0 .. 5 guesses");
        for (long n : n_rounds) fprintf(stderr, " %ld", n);
        fprintf(stderr, ", %ld words without the guesser; came true by sureness", n_plain);
        for (int b = 0; b < BINS; ++b) fprintf(stderr, " %.2f", right[b] / tried[b]);
        fprintf(stderr, "\n");
    }
};

constexpr size_t SPARE = (size_t) 512 << 20;

g9plug::Offer check(const g9plug::Want & w) {
    if (w.file->arch() != "dory2") return {"Dory 2.0 files only"};
    if (w.card.isa != "gfx906") return {"gfx906 cards only"};
    if (loops() < 1 || loops() > 4) return {"G9_DORY_LOOPS is 1 to 4"};
    if (w.slots > Dory2::max_rows) return {"at most " + std::to_string(Dory2::max_rows) + " chats"};
    if (w.kv_q8) return {"f16 attention rows only (no --kv q8_0)"};
    GGUFFile g;
    const std::string file = guesser_of(w);
    const bool guess = max_guesses(w, file) > 0;
    if (guess) try { g.open(file); } catch (const std::exception & e) { return {e.what()}; }
    const Dory2Plan p = Dory2::plan(*w.file, guess ? &g : nullptr, loops());
    if (!p.no.empty()) return {p.no};
    const size_t base = p.weights + p.fixed + p.per_chat * w.slots + SPARE;
    if (w.card.vram_free <= base) return {"too little room on the card"};
    const size_t fit = (w.card.vram_free - base) / (p.per_token * w.slots);
    int n = (int) std::min<size_t>(fit, std::min(w.n_ctx, Dory2::max_ctx));
    if (w.ctx_given && n < w.n_ctx) return {"room for " + std::to_string(n) + " tokens a chat"};
    n -= n % 256;
    if (n < 256) return {"too little room on the card"};
    return {"", w.ctx_given ? w.n_ctx : n};
}

class Plug final : public g9plug::Engine, public g9plug::RowWeight, public g9plug::Writers, public g9plug::ImageReader {
public:
    Plug(const g9plug::Want & w, int n_ctx) : dev_(w.card.id), n_ctx_(n_ctx), slots_(w.slots), file_(guesser_of(w)), drafts_(max_guesses(w, file_)) {
        G9_CK(hipSetDevice(dev_));
        GGUFFile g;
        if (drafts_) { g.open(file_); fprintf(stderr, "dory2: guesses from %s\n", file_.c_str()); }
        m_ = std::make_unique<Dory2>(*w.file, drafts_ ? &g : nullptr, loops(), n_ctx, slots_);
    }
    ~Plug() override { hipSetDevice(dev_); m_.reset(); }
    g9plug::Info info() const override {
        g9plug::Info i;
        i.n_vocab = Dory2::vocab; i.n_embd = Dory2::width; i.n_ctx = n_ctx_; i.slots = slots_;
        i.chunk = Dory2::chunk; i.batch = slots_; i.rows = Dory2::max_rows;
        i.drafts = drafts_; i.top = Dory2::top_max;
        i.saves = true;
        return i;
    }
    void begin_thread() override { G9_CK(hipSetDevice(dev_)); }
    void read(int slot, const int32_t * tok, int n, bool last) override { 
        m_->read(slot, tok, n, last);
        if (!last) return;
        if (drafts_ && getenv("G9_DORY_STATS")) pace_.print();
        pace_.begin();
    }
    bool in_line() const override { return true; }
    void read_image(int slot, const int32_t *, const float * rows, int nx, int ny, bool last) override {
        m_->read_rows(slot, rows, nx * ny, last);
        if (last) pace_.begin();
    }
    void step(const g9plug::Run * runs, int n, int) override {
        Dory2::Run r[Dory2::max_rows];
        if (n < 1 || n > Dory2::max_rows) throw std::runtime_error("dory2: runs of a step");
        for (int i = 0; i < n; ++i) r[i] = {runs[i].slot, runs[i].tok, runs[i].n};
        alone_ = n == 1; rows_ = r[0].n; waiting_ = true; t_step_ = now_ms();
        m_->step(r, n);
    }
    void commit(int slot, int n) override {
        m_->keep(slot, n);
        if (guessed_ && alone_) pace_.kept(std::max(0, n - 1), now_ms() - t_round_);
        guessed_ = false;
    }
    void logits(int row, float * out) override { m_->logits(row, out); waited(); }
    void top(int row, int k, int32_t * ids, float * vals) override { m_->top(row, k, ids, vals); waited(); }
    float top_weight(int row, int k, int32_t * ids, float * vals) override { const float w = m_->top_weight(row, k, ids, vals); waited(); return w; }
    // Chats that write together get no guesses: the guesser runs for one chat at a time, and a pass for four words of four chats
    // takes little longer than one for a single word.
    void writers(int n) override { together_ = n; }
    int draft(int slot, int32_t pending, int32_t * out, int max) override {
        int32_t t[Dory2::guesses]; float conf[Dory2::guesses];
        if (fixed_ < 0 && (together_ > 1 || !pace_.on())) return 0;
        t_round_ = now_ms();
        int n = std::min({max, drafts_, m_->guess(slot, pending, t, conf)});
        if (n < 1) return 0;
        const double ms = now_ms() - t_round_;
        pace_.guess += (std::min(ms, 2 * pace_.guess) - pace_.guess) * 0.05;
        n = pace_.choose(conf, n);
        if (fixed_ >= 0) pace_.sent = n = std::min({fixed_, max, drafts_});
        guessed_ = true;
        std::copy(t, t + n, out);
        return n;
    }
    int can_go_back(int slot, int n) const override { return n >= m_->length(slot) ? m_->length(slot) : 0; }
    void go_back(int slot, int n) override {
        if (n == 0) m_->reset(slot);
        else if (n != m_->length(slot)) throw std::runtime_error("dory2: cannot go back there");
    }
    size_t save_bytes(int) const override { return m_->state_bytes(); }
    void save(int slot, void * dst) override { m_->save(slot, dst); }
    void load(int slot, const void * src, size_t bytes, int n) override {
        if (bytes != m_->state_bytes()) throw std::runtime_error("dory2: a saved state of another size");
        m_->load(slot, src, n);
    }

private:
    int dev_, n_ctx_, slots_;
    std::string file_;   // the guesser
    int drafts_;
    void waited() { if (waiting_ && alone_) pace_.passed(rows_, now_ms() - t_step_); waiting_ = false; }
    std::unique_ptr<Dory2> m_;
    Pace pace_;
    const int fixed_ = getenv("G9_DORY_GUESSES") ? atoi(getenv("G9_DORY_GUESSES")) : -1;   // G9_DORY_GUESSES=n: always n (measuring)
    bool alone_ = false, waiting_ = false, guessed_ = false;
    int rows_ = 0, together_ = 1;
    double t_step_ = 0, t_round_ = 0;
};

std::unique_ptr<g9plug::Engine> load(const g9plug::Want & w, const g9plug::Offer & o) { return std::make_unique<Plug>(w, o.n_ctx); }

// Rank 1: Ruby has no engine of its own for this model.
g9plug::Register reg({"dory2", g9plug::API, 1, check, load, g9plug::CAN_IMAGES});
}
