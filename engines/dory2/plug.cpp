// Dory 2.0 behind Ruby's plug-in point (src/engine/engine.h).
//   G9_DORY_LOOPS=1 .. 4: how often the looped layers run (default 2). A chat keeps the count it began with, so it is a start option.
#include "../../src/engine/engine.h"
#include "device.h"
#include "dory2.h"
#include <cstdlib>
#include <cstring>

namespace {
using namespace g9;

int loops() {
    const char * e = getenv("G9_DORY_LOOPS");
    return e && *e ? atoi(e) : 2;
}

constexpr size_t SPARE = (size_t) 512 << 20;

g9plug::Offer check(const g9plug::Want & w) {
    if (w.file->arch() != "dory2") return {"Dory 2.0 files only"};
    if (w.card.isa != "gfx906") return {"gfx906 cards only"};
    if (loops() < 1 || loops() > 4) return {"G9_DORY_LOOPS is 1 to 4"};
    if (w.slots > Dory2::max_rows) return {"at most " + std::to_string(Dory2::max_rows) + " chats"};
    if (w.kv_q8) return {"f16 attention rows only (no --kv q8_0)"};
    const Dory2Plan p = Dory2::plan(*w.file, loops());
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

class Plug final : public g9plug::Engine {
public:
    Plug(const g9plug::Want & w, int n_ctx) : dev_(w.card.id), n_ctx_(n_ctx), slots_(w.slots) {
        G9_CK(hipSetDevice(dev_));
        m_ = std::make_unique<Dory2>(*w.file, loops(), n_ctx, slots_);
    }
    ~Plug() override { hipSetDevice(dev_); m_.reset(); }
    g9plug::Info info() const override {
        g9plug::Info i;
        i.n_vocab = Dory2::vocab; i.n_embd = Dory2::width; i.n_ctx = n_ctx_; i.slots = slots_;
        i.chunk = Dory2::chunk; i.batch = slots_; i.rows = std::max(slots_, Dory2::run_rows);
        i.saves = true;
        return i;
    }
    void begin_thread() override { G9_CK(hipSetDevice(dev_)); }
    void read(int slot, const int32_t * tok, int n, bool last) override { m_->read(slot, tok, n, last); }
    void step(const g9plug::Run * runs, int n, int) override {
        Dory2::Run r[Dory2::max_rows];
        if (n < 1 || n > Dory2::max_rows) throw std::runtime_error("dory2: runs of a step");
        for (int i = 0; i < n; ++i) r[i] = {runs[i].slot, runs[i].tok, runs[i].n};
        m_->step(r, n);
    }
    void commit(int slot, int n) override { m_->keep(slot, n); }
    void logits(int row, float * out) override { m_->logits(row, out); }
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
    std::unique_ptr<Dory2> m_;
};

std::unique_ptr<g9plug::Engine> load(const g9plug::Want & w, const g9plug::Offer & o) { return std::make_unique<Plug>(w, o.n_ctx); }

// Rank 1: Ruby has no engine of its own for this model.
g9plug::Register reg({"dory2", g9plug::API, 1, check, load});
}
