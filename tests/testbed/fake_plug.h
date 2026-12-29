// A made-up model behind the plug-in point (src/engine/engine.h), for the CPU test server. Its state is a hash over the tokens it
// was given, and every row of logits comes from that hash: a token lost, fed twice, put in the wrong slot or kept from a wrong
// draft changes the rest of the reply. As on a card, a prompt's rows also depend on where their pass started.
//   G9_TOY=WORD,WORD..   the engine "toy" offers itself (without it: never), "toy-named" only by --engine toy-named
//     keep      goes back to the end of any pass by itself;  without it only saved states help (as recurrent models)
//     batch     several slots a step;  plain: no top(), no drafts
//     nofit, noload, vocab, api    turns the start down, throws in load(), loads with another vocabulary, is written for another version
//     break=X   a fault for the checks to find: draft, commit, save, slot, top, back, throw (the 40th step), dead (every step
//                from the 40th, and the way back to an empty slot)
//     native-decline, native-late-decline, native-bad-token, native-overrun, native-throw,
//     native-bad-result, native-bad-accepted: inject a fault once, then allow recovery
//     native-overdraft: guess as many tokens a round as info() offers, whatever the request allows
//     more-drafts: info() offers 6 drafts whatever --mtp says;  no-loop: the engine without a generation loop of its own
//     native-slow: pace native pushes so a client can disconnect mid-generation
//     break=native-state: return the right tokens but corrupt the committed state
//   G9_TOY_SAY=TEXT|||TEXT..   it writes these instead, control tokens and all, one after each prompt it reads (a closed thinking
//                is one too), then a token that ends the reply. One draft in five is wrong here as well
#pragma once
#include <chrono>
#include <set>
#include <sstream>

namespace toy {

static bool word(const std::string & w) {
    const char * e = getenv("G9_TOY");
    std::istringstream in(e ? e : "");
    for (std::string x; std::getline(in, x, ',');) if (x == w) return true;
    return false;
}
static uint64_t mix(uint64_t h, uint64_t a, uint64_t b) {
    h ^= a * 0x9E3779B97F4A7C15ull; h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h ^= b * 0xD6E8FEB86659FD93ull; h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

class Model : public g9plug::Engine {
public:
    Model(const g9plug::Want & w, const g9plug::Offer & o) : tx_(w.path), S_(w.slots) {
        const int V = tx_.n_vocab();
        i_.n_vocab = word("vocab") ? V - 1 : V; i_.n_embd = 64; i_.n_ctx = o.n_ctx; i_.slots = w.slots;
        i_.chunk = 128; i_.batch = word("batch") ? 4 : 1;
        i_.drafts = word("more-drafts") ? 6 : word("plain") || w.drafts == 0 ? 0 : w.drafts < 0 ? 4 : std::min(w.drafts, 6);
        i_.rows = i_.batch * (1 + i_.drafts); i_.top = word("plain") ? 0 : 64; i_.saves = !word("keep"); i_.own_gpu = true;
        std::string plain = "\n .,abcdefghijklmnopqrstuvwxyz";
        for (int t = 0; t < V && say_.size() < 3000; ++t) {
            const std::string p = tx_.piece(t);
            if (p.size() >= 2 && p.find_first_not_of(plain) == std::string::npos) say_.push_back(t);
            if (eog_ < 0 && tx_.is_eog(t)) eog_ = t;
        }
        for (int t = 0; t < V && eog_ < 0; ++t) if (tx_.is_eog(t)) eog_ = t;
        const auto th = tx_.tokenize("</think>", false, true);
        close_ = th.size() == 1 ? th[0] : -1;
        const auto tb = tx_.tokenize("<|content_text|>", false, true);   // Inkling: a reply opens a text block first
        block_ = tb.size() == 1 ? tb[0] : -1;
        if (const char * say = getenv("G9_TOY_SAY"))
            for (std::string all = say; ; ) {
                const size_t p = all.find("|||");
                script_.push_back(tx_.tokenize(all.substr(0, p), false, true));
                if (p == std::string::npos) break;
                all = all.substr(p + 3);
            }
        noise_.resize(V);
        for (int t = 0; t < V; ++t) noise_[t] = -12.f - (float) (mix(7, t, 0) % 4096) / 1024.f;
        fprintf(stderr, "toy: %d slots of %d tokens, %d drafts\n", i_.slots, i_.n_ctx, i_.drafts);
    }
    g9plug::Info info() const override { return i_; }
    void begin_thread() override { th_ = std::this_thread::get_id(); }

    void read(int s, const int32_t * t, int n, bool last) override {
        here();
        Slot & S = S_.at(s);
        if (n < 1 || n > i_.chunk || S.h.size() + n > (size_t) i_.n_ctx) throw std::runtime_error("toy: a read of " + std::to_string(n) + " at " + std::to_string(S.h.size()));
        const uint64_t p0 = S.h.size();
        for (int k = 0; k < n; ++k) { S.h.push_back(mix(S.at(), token(t[k]), p0 + 1)); S.end.push_back(k == n - 1); }
        rows_.assign(1, last ? S.at() : 0);
        if (last && block_ >= 0) opens_.insert(S.at());
        if (last && !script_.empty()) { S.part = S.reads++ % script_.size(); S.base = S.h.size(); }
        said_.assign(1, last ? line(S, 0) : -1);
        for (Slot & x : S_) x.run = 0;
    }
    void step(const g9plug::Run * r, int n, int) override {
        here();
        if (word("break=throw") && ++steps_ == 40) throw std::runtime_error("toy: the card fell over");
        if (word("break=dead") && ++steps_ >= 40) throw std::runtime_error("toy: the card is gone");
        rows_.clear(); said_.clear();
        if (n < 1 || n > i_.batch) throw std::runtime_error("toy: runs");
        for (Slot & x : S_) x.run = 0;
        for (int a = 0; a < n; ++a) {
            Slot & S = S_.at(r[a].slot);
            if (S.run || r[a].n < 1 || S.h.size() + r[a].n > (size_t) i_.n_ctx) throw std::runtime_error("toy: a run");
            S.run = r[a].n; S.tail.clear();
            uint64_t h = S.at();
            if (word("break=slot") && S_.size() > 1) h ^= S_[(r[a].slot + 1) % S_.size()].at() & 1;
            for (int k = 0; k < r[a].n; ++k) { h = mix(h, token(r[a].tok[k]), word("break=draft") && k > 1); S.tail.push_back(h); rows_.push_back(h); said_.push_back(line(S, S.h.size() + k + 1 - S.base)); }
        }
        if ((int) rows_.size() > i_.rows) throw std::runtime_error("toy: rows");
    }
    void commit(int s, int n) override {
        here();
        Slot & S = S_.at(s);
        if (n < 0 || n > S.run) throw std::runtime_error("toy: commit");
        if (word("break=commit") && n < S.run) ++n;
        for (int k = 0; k < n; ++k) { S.h.push_back(S.tail[k]); S.end.push_back(1); }
        S.run = 0;
    }
    void logits(int row, float * out) override { here(); fill(rows_.at(row), out, said_.at(row)); }
    void top(int row, int k, int32_t * id, float * v) override {
        here();
        std::vector<float> l(i_.n_vocab);
        fill(rows_.at(row), l.data(), said_.at(row));
        std::vector<int32_t> o(l.size());
        for (size_t i = 0; i < o.size(); ++i) o[i] = (int32_t) i;
        std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int32_t a, int32_t b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
        if (word("break=top") && k > 2) std::swap(o[1], o[2]);
        for (int j = 0; j < k; ++j) { id[j] = o[j]; v[j] = l[o[j]]; }
    }
    int draft(int s, int32_t y, int32_t * out, int max) override {   // its own greedy reply, one in five wrong
        here();
        uint64_t h = S_.at(s).at();
        if (!script_.empty()) {
            for (int k = 0; k < max; ++k) out[k] = (S_.at(s).h.size() + k) % 5 == 0 ? say_[k] : line(S_.at(s), S_.at(s).h.size() - S_.at(s).base + 1 + k);
            return max;
        }
        std::vector<float> l(i_.n_vocab);
        for (int k = 0; k < max; ++k) {
            h = mix(h, token(y), 0);
            fill(h, l.data());
            y = (int32_t) (std::max_element(l.begin(), l.end()) - l.begin());
            if (h % 5 == 0) y = say_[h % say_.size()];
            out[k] = y;
        }
        return max;
    }
    bool generate(const g9plug::NativeRequest & req, g9plug::NativeSink & sink, g9plug::NativeResult & out) {
        here();
        out = {};
        const auto fault = [&](const char * name) {
            if (native_fault_used_ || !word(name)) return false;
            native_fault_used_ = true;
            fprintf(stderr, "toy: %s committed=%d proposed=%d\n", name, out.committed, out.proposed);
            return true;
        };
        if (fault("native-decline")) return false;
        const bool slow = word("native-slow");
        Slot & S = S_.at(req.slot);
        const int limit = std::min(req.max_new, i_.n_ctx - (int) S.h.size());
        const int depth = word("native-overdraft") ? i_.drafts : std::max(0, std::min(req.drafts, i_.drafts));
        fprintf(stderr, "toy: native-start max_new=%d drafts=%d\n", req.max_new, req.drafts);
        std::vector<float> logits(i_.n_vocab);
        const auto pick = [&](uint64_t h) {
            fill(h, logits.data());
            return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        };

        int rejected = 0, peak = 0, unoffered = 0;
        const char * end = "limit";
        while (out.committed < limit) {
            if (sink.cancelled()) { end = "cancelled"; break; }
            const int n = std::min(depth, limit - out.committed - 1);
            const int32_t first = pick(out.committed == 0 ? rows_.at(0) : S.at());
            const uint64_t first_row = mix(S.at(), token(first), 0);
            int32_t batch[7] = {first};  // the pending token and at most six guesses
            uint64_t proposal_row = first_row;
            for (int k = 1; k <= n; ++k) {
                const int32_t guess = pick(proposal_row);
                // Make the fourth guess wrong, even if the true token is a control token.
                batch[k] = k == 4 ? (guess + 1) % i_.n_vocab : guess;
                proposal_row = mix(proposal_row, token(batch[k]), 0);
            }

            uint64_t verified[7] = {first_row};
            int valid = 1;
            if (n > 0) {
                ++out.cycles;
                out.proposed += n;
                peak = std::max(peak, n);
                for (; valid <= n; ++valid) {
                    const uint64_t row = verified[valid - 1];
                    if (batch[valid] != pick(row)) { ++rejected; break; }
                    verified[valid] = mix(row, token(batch[valid]), 0);
                }
            }

            int k = 0;
            for (; k < valid; ++k) {
                if (slow) std::this_thread::sleep_for(std::chrono::milliseconds(4));
                if (sink.cancelled()) { end = "cancelled"; unoffered = valid - k; break; }
                if (!sink.push(batch[k])) {
                    end = "push-false"; unoffered = valid - k - 1;
                    if (fault("native-overrun")) sink.push(batch[k]);
                    break;
                }
                S.h.push_back(verified[k]);
                S.end.push_back(1);
                ++out.committed;
                if (k > 0) ++out.accepted;
                if (out.committed == 1) {
                    if (fault("native-late-decline")) return false;
                    if (fault("native-throw")) throw std::runtime_error("toy: threw after emission");
                    if (fault("native-bad-token")) { sink.push(i_.n_vocab); return true; }
                }
            }
            if (k < valid) break;
        }
        if (out.committed > 0 && word("break=native-state")) S.h.back() ^= 1;
        fprintf(stderr, "toy: native-end committed=%d cycles=%d proposed=%d accepted=%d rejected=%d peak=%d unoffered=%d end=%s\n",
                out.committed, out.cycles, out.proposed, out.accepted, rejected, peak, unoffered, end);
        if (fault("native-bad-result")) ++out.committed;
        if (fault("native-bad-accepted")) out.accepted = out.committed + 1;
        return true;
    }
    int can_go_back(int s, int n) const override {
        const Slot & S = S_.at(s);
        if (n == (int) S.h.size()) return n;
        if (i_.saves) return 0;
        n = std::min(n, (int) S.h.size());
        while (n > 0 && !S.end[n - 1] && !word("break=back")) --n;
        return n;
    }
    void go_back(int s, int n) override {
        here();
        if (word("break=dead") && steps_ >= 40) throw std::runtime_error("toy: the card does not answer");
        if (n != 0 && can_go_back(s, n) != n) throw std::runtime_error("toy: back to " + std::to_string(n));
        cut(S_.at(s), n);
    }
    size_t save_bytes(int) const override { return i_.saves ? 16 : 0; }
    void save(int s, void * dst) override { here(); const uint64_t b[2] = {S_.at(s).at(), S_.at(s).h.size()}; memcpy(dst, b, 16); }
    void load(int s, const void * src, size_t n, int len) override {
        here();
        uint64_t b[2];
        if (n != 16) throw std::runtime_error("toy: load");
        memcpy(b, src, 16);
        if (b[1] != (uint64_t) len || (size_t) len > S_.at(s).h.size()) throw std::runtime_error("toy: load");
        cut(S_.at(s), len);
        S_.at(s).h.back() = b[0] ^ (word("break=save") ? 1 : 0);
    }

private:
    struct Slot {
        std::vector<uint64_t> h, tail;   // after each token; the last step's rows
        std::vector<uint8_t> end;        // a pass ended there
        int run = 0;
        size_t part = 0, reads = 0, base = 0;   // G9_TOY_SAY: which text, and the state's length where it starts
        uint64_t at() const { return h.empty() ? 99 : h.back(); }
    };
    static void cut(Slot & S, int n) { S.h.resize(n); S.end.resize(n); S.run = 0; }
    uint64_t token(int32_t t) const { if (t < 0 || t >= tx_.n_vocab()) throw std::runtime_error("toy: token " + std::to_string(t)); return (uint64_t) t + 1; }
    void here() const { if (th_ != std::this_thread::get_id()) throw std::runtime_error("toy: called from another thread"); }
    int32_t line(const Slot & S, size_t k) const { return script_.empty() ? -1 : k < script_[S.part].size() ? script_[S.part][k] : eog_; }
    void fill(uint64_t h, float * out, int32_t said = -1) const {
        std::copy(noise_.begin(), noise_.begin() + i_.n_vocab, out);
        for (int k = 0; k < 40; ++k) { const uint64_t x = mix(h, k, 3); out[say_[x % say_.size()]] = 4.f - k * 0.125f + (float) (x >> 50) / 131072.f; }
        if (said >= 0) { out[said] = 20.f; return; }
        if (opens_.count(h)) out[block_] = 10.f;
        if (eog_ >= 0 && h % 211 == 0) out[eog_] = 9.f;
        if (close_ >= 0 && h % 97 == 1) out[close_] = 8.f;
    }
    Text tx_;
    g9plug::Info i_;
    std::vector<Slot> S_;
    std::vector<uint64_t> rows_;
    std::vector<int32_t> say_;
    std::vector<float> noise_;
    int32_t eog_ = -1, close_ = -1, block_ = -1;
    std::vector<std::vector<int32_t>> script_;
    std::vector<int32_t> said_;   // the scripted token of each row, or -1
    std::set<uint64_t> opens_;    // the rows behind a prompt, where Inkling opens its text block
    long steps_ = 0;
    bool native_fault_used_ = false;
    std::thread::id th_;
};

// The same engine with a generation loop of its own (G9_ENGINE_LOOP)
class LoopModel final : public Model, public g9plug::NativeLoop {
public:
    using Model::Model;
    bool generate_native(const g9plug::NativeRequest & req, g9plug::NativeSink & sink, g9plug::NativeResult & out) override { return generate(req, sink, out); }
};

static g9plug::Offer check(const g9plug::Want & w) {
    if (!getenv("G9_TOY")) return {"G9_TOY is not set"};
    if (word("require-q8") && !w.kv_q8) return {"expected a q8_0 KV request"};
    if (word("nofit")) return {"this file is not the one it was written for"};
    if (w.card.isa != "gfx906") return {"it needs a gfx906 card"};
    return {"", w.ctx_given ? w.n_ctx : std::min(w.n_ctx, 8192)};
}
static std::unique_ptr<g9plug::Engine> load(const g9plug::Want & w, const g9plug::Offer & o) {
    if (word("noload")) throw std::runtime_error("out of memory on the card");
    if (word("no-loop")) return std::make_unique<Model>(w, o);
    return std::make_unique<LoopModel>(w, o);
}
static g9plug::Register r1({"toy", g9plug::API, getenv("G9_TOY") && !word("byname") ? 1 : 0, check, load});
static g9plug::Register r2({"toy-old", g9plug::API + 1, 0, check, load});

} // namespace toy
