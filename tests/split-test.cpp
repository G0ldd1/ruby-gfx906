// CPU-only: the layer split plan (src/core/split_plan.h): G9_SPLIT parsing and its errors, the bounds of the cuts, and
// the choice of cuts: with two cards the K the fit check always picked (its loop is repeated here), with three and four
// cards the best of all combinations. No model, no card.
#include "split_plan.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace g9;

static int fails = 0, checks = 0;
static void check(bool ok, const std::string & what) {
    ++checks;
    if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); }
}

static std::string err_parse(const char * s, int nd = -1) {
    try { (void) split_parse(s, nd); } catch (const std::runtime_error & e) { return e.what(); }
    return "";
}
static std::string err_check(const char * s, int n_layer, int ple) {
    try { split_check(split_parse(s), n_layer, ple, s); } catch (const std::runtime_error & e) { return e.what(); }
    return "";
}
static bool has(const std::string & s, const char * part) { return s.find(part) != std::string::npos; }

// a model for the costs: a card's context from its free bytes, its layers' weights and KV, as FitPlan::max_ctx
struct Model {
    int L = 0, n = 0;
    std::vector<uint64_t> w, kv;   // a layer: weight bytes, KV bytes a token
    uint64_t head = 0, fixed = 0, free_[4] = {0, 0, 0, 0};
    long calls = 0;
    std::set<std::tuple<int, int, int>> seen;
    bool twice = false;
    SplitCost cost(int s, int lo, int hi) {
        ++calls;
        if (!seen.insert({s, lo, hi}).second) twice = true;
        return peek(s, lo, hi);
    }
    SplitCost peek(int s, int lo, int hi) const {
        uint64_t W = s == n - 1 ? head : 0, per = 64;
        for (int i = lo; i < hi; ++i) { W += w[i]; per += kv[i]; }
        const uint64_t base = W + fixed;
        SplitCost c;
        c.weights = (double) W;
        c.ctx = base >= free_[s] ? 0 : (int) std::min<uint64_t>((free_[s] - base) / per / 1024 * 1024, 1u << 22);
        return c;
    }
};

static uint64_t rnd_state = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { rnd_state ^= rnd_state << 13; rnd_state ^= rnd_state >> 7; rnd_state ^= rnd_state << 17; return rnd_state; }

static Model make(int L, int n, int kind) {
    Model m;
    m.L = L; m.n = n;
    for (int i = 0; i < L; ++i) {
        // kind 0: every layer alike (many ties); 1: two kinds of layer, as attention / recurrent; 2: anything
        const bool attn = kind == 0 ? true : kind == 1 ? i % 4 == 3 : rnd() % 3 == 0;
        m.w.push_back(kind == 2 ? (200 + rnd() % 400) * 1000000ull : attn ? 300000000ull : 420000000ull);
        m.kv.push_back(attn ? 2048 : 0);
    }
    m.head = (kind == 0 ? 0 : 500 + rnd() % 2000) * 1000000ull;
    m.fixed = 1500000000ull;
    for (int s = 0; s < 4; ++s) m.free_[s] = (kind == 0 ? 16000 : 6000 + rnd() % 26000) * 1000000ull;
    return m;
}

// the loop fit_qwen_ctx ran for two cards before split_plan.h (far: layers [0, K), home: the rest and the head)
static int old_two_cards(const Model & m, int k_lo, int k_hi) {
    int best = -1, best_ctx = -1;
    double best_diff = 0;
    for (int kk = k_lo; kk <= k_hi; ++kk) {
        const SplitCost a = m.peek(0, 0, kk), b = m.peek(1, kk, m.L);
        const int mx = std::min(a.ctx, b.ctx);
        const double diff = std::abs(a.weights - b.weights);
        if (mx > best_ctx || (mx == best_ctx && diff < best_diff)) { best = kk; best_ctx = mx; best_diff = diff; }
    }
    return best;
}

// every combination of cuts, in rising order: the first with the most context, then the most even weights
static std::vector<int> brute(const Model & m, int k_lo, int k_hi, int & ctx_out) {
    std::vector<int> best, cur(m.n - 1);
    int best_ctx = -1;
    double best_diff = 0;
    auto rec = [&](auto && self, int i, int from) -> void {
        if (i == m.n - 1) {
            int ctx = 1 << 30;
            double lo = 0, hi = 0;
            for (int s = 0; s < m.n; ++s) {
                const SplitCost c = m.peek(s, s ? cur[s - 1] : 0, s + 1 < m.n ? cur[s] : m.L);
                ctx = std::min(ctx, c.ctx);
                lo = s ? std::min(lo, c.weights) : c.weights;
                hi = s ? std::max(hi, c.weights) : c.weights;
            }
            if (best.empty() || ctx > best_ctx || (ctx == best_ctx && hi - lo < best_diff)) { best = cur; best_ctx = ctx; best_diff = hi - lo; }
            return;
        }
        for (int k = from; k <= k_hi - (m.n - 2 - i); ++k) { cur[i] = k; self(self, i + 1, k + 1); }
    };
    rec(rec, 0, k_lo);
    ctx_out = best_ctx;
    return best;
}

int main() {
    // ---- parsing
    {
        SplitPlan p = split_parse("1,0");
        check(p.n == 2 && p.dev[0] == 1 && p.dev[1] == 0 && p.ncut == 0 && p.str() == "1,0", "far,home");
        p = split_parse("1,0:22", 2);
        check(p.n == 2 && p.ncut == 1 && p.cut[0] == 22 && p.str() == "1,0:22" && p.lo(0) == 0 && p.hi(0, 40) == 22 && p.lo(1) == 22 && p.hi(1, 40) == 40, "far,home:K");
        p = split_parse("2,1,0");
        check(p.n == 3 && p.dev[0] == 2 && p.dev[2] == 0 && p.ncut == 0, "three cards");
        p = split_parse("2,1,0:10,20", 3);
        check(p.n == 3 && p.ncut == 2 && p.cut[0] == 10 && p.cut[1] == 20 && p.str() == "2,1,0:10,20" && p.lo(1) == 10 && p.hi(1, 40) == 20 && p.hi(2, 40) == 40, "three cards, cuts");
        p = split_parse("3,2,1,0:5,10,15", 4);
        check(p.n == 4 && p.ncut == 3 && p.cut[2] == 15 && p.dev[3] == 0 && p.str() == "3,2,1,0:5,10,15", "four cards, cuts");
        p = split_parse("0,1,2,3");
        check(p.n == 4 && p.ncut == 0 && p.dev[3] == 3, "four cards");
        p = split_parse("1,0:");
        check(p.n == 2 && p.ncut == 0, "a,b: with nothing after the colon is no cut");
        p = split_parse(" 1, 0 : 22 ");
        check(p.n == 2 && p.ncut == 1 && p.cut[0] == 22, "blanks around numbers");
    }
    // ---- parse errors
    check(has(err_parse(""), "number is missing"), "empty");
    check(has(err_parse("1"), "at least two cards"), "one card");
    check(has(err_parse("1,1"), "named twice"), "duplicate card");
    check(has(err_parse("2,1,2"), "card 2 is named twice"), "duplicate card of three");
    check(has(err_parse("0,1,2,3,4"), "too many cards"), "five cards");
    check(has(err_parse("1,5", 2), "card 5 is not visible"), "invisible card");
    check(err_parse("1,5", 6).empty() && err_parse("1,5").empty(), "visible when there are six, or unchecked");
    check(has(err_parse("2,1,0", 2), "card 2 is not visible"), "three cards, two visible");
    check(has(err_parse("1,0:5,6"), "2 cards need 1 cut, not 2"), "two cards, two cuts");
    check(has(err_parse("2,1,0:5"), "3 cards need 2 cuts, not 1"), "three cards, one cut");
    check(has(err_parse("3,2,1,0:5,6"), "4 cards need 3 cuts, not 2"), "four cards, two cuts");
    check(has(err_parse("3,2,1,0:5,6,7,8"), "4 cards need 3 cuts, not 4"), "four cards, four cuts");
    check(has(err_parse("3,2,1,0:5,6,7,8,9"), "too many cuts"), "five cuts");
    check(!err_parse("a,b").empty() && !err_parse("1,,0").empty() && !err_parse("1,0,").empty() && !err_parse(",1,0").empty(), "not numbers");
    check(!err_parse("-1,0").empty() && !err_parse("1;0").empty() && !err_parse("1,0:x").empty() && !err_parse("1,0:22abc").empty(), "signs and letters");
    check(!err_parse("1,0:22:3").empty() && !err_parse("1,0:22,").empty() && !err_parse("99999999,0").empty(), "a second colon, a trailing comma, a huge number");
    check(has(err_parse("1,1"), "G9_SPLIT=1,1:"), "the message names the value");
    // ---- bounds of the cuts
    check(err_check("1,0:1", 40, -1).empty() && err_check("1,0:39", 40, -1).empty(), "two cards: 1 .. n_layer - 1");
    check(has(err_check("1,0:0", 40, -1), "K must be 1 .. 39") && has(err_check("1,0:40", 40, -1), "K must be 1 .. 39"), "two cards: outside");
    check(has(err_check("1,0:3", 40, 3), "K must be 4 .. 39") && err_check("1,0:4", 40, 3).empty(), "two cards: past the PLE layer");
    check(has(err_check("1,0", 40, -1), "cuts are missing"), "no cuts where they are needed");
    check(err_check("2,1,0:1,2", 40, -1).empty() && err_check("2,1,0:38,39", 40, -1).empty() && err_check("3,2,1,0:1,2,3", 4, -1).empty(), "three and four cards: the edges");
    check(has(err_check("2,1,0:20,10", 40, -1), "must rise") && has(err_check("2,1,0:10,10", 40, -1), "must rise"), "cuts out of order or equal");
    check(has(err_check("3,2,1,0:5,20,10", 40, -1), "must rise"), "the last of three cuts out of order");
    check(has(err_check("2,1,0:0,10", 40, -1), "must be 1 .. 39") && has(err_check("2,1,0:10,40", 40, -1), "must be 1 .. 39"), "three cards: outside");
    check(has(err_check("2,1,0:3,10", 40, 3), "past the PLE layer 3") && err_check("2,1,0:4,5", 40, 3).empty(), "three cards: the first cut past the PLE layer");
    check(has(err_check("3,2,1,0:1,2,3", 3, -1), "too few layers") && has(err_check("2,1,0:4,5", 5, 3), "too few layers"), "fewer layers than cards");
    // ---- two cards: the K the old loop picked
    for (int t = 0; t < 600; ++t) {
        const int L = 4 + (int) (rnd() % 61), ple = t % 3 == 0 ? (int) (rnd() % (L / 2)) : -1;
        Model m = make(L, 2, t % 3);
        const int k_lo = split_k_lo(ple), k_hi = split_k_hi(L);
        SplitPlan p = split_parse("1,0");
        const int ctx = split_pick(p, L, ple, [&](int s, int lo, int hi) { return m.cost(s, lo, hi); });
        const int want = old_two_cards(m, k_lo, k_hi);
        const bool ok = p.ncut == 1 && p.cut[0] == want && ctx == std::min(m.peek(0, 0, want).ctx, m.peek(1, want, L).ctx) && !m.twice;
        check(ok, "two cards, case " + std::to_string(t) + ": K " + std::to_string(p.cut[0]) + ", the old loop " + std::to_string(want));
        try { split_check(p, L, ple, p.str()); } catch (const std::runtime_error & e) { check(false, std::string("two cards: the choice is refused: ") + e.what()); }
    }
    // ---- three and four cards: the best of every combination; each (card, range) asked once
    long most_calls = 0;
    for (int t = 0; t < 400; ++t) {
        const int n = 3 + t % 2, L = n + (int) (rnd() % 20), ple = t % 5 == 0 ? (int) (rnd() % std::max(1, L - n)) : -1;
        const int k_lo = split_k_lo(ple), k_hi = split_k_hi(L);
        if (k_hi - k_lo + 1 < n - 1) continue;
        Model m = make(L, n, t % 3);
        SplitPlan p = split_parse(n == 3 ? "2,1,0" : "3,2,1,0");
        const int ctx = split_pick(p, L, ple, [&](int s, int lo, int hi) { return m.cost(s, lo, hi); });
        int bctx = -1;
        const std::vector<int> b = brute(m, k_lo, k_hi, bctx);
        bool same = p.ncut == n - 1 && ctx == bctx;
        for (int i = 0; i < n - 1; ++i) same = same && p.cut[i] == b[i];
        check(same && !m.twice, std::to_string(n) + " cards, case " + std::to_string(t) + ": " + p.str() + ", ctx " + std::to_string(ctx) + " / " + std::to_string(bctx));
        try { split_check(p, L, ple, p.str()); } catch (const std::runtime_error & e) { check(false, std::string("the choice is refused: ") + e.what()); }
    }
    for (int n = 2; n <= 4; ++n) {   // the size of a real model: no (card, range) twice, so at most n (L + 1)^2 / 2 costs
        const int L = 64;
        Model m = make(L, n, 1);
        SplitPlan p = split_parse(n == 2 ? "1,0" : n == 3 ? "2,1,0" : "3,2,1,0");
        const int ctx = split_pick(p, L, 3, [&](int s, int lo, int hi) { return m.cost(s, lo, hi); });
        most_calls = std::max(most_calls, m.calls);
        check(!m.twice && m.calls <= (long) n * (L + 1) * (L + 1) / 2 && p.cut[0] >= 4 && ctx >= 0, std::to_string(n) + " cards, 64 layers: " + std::to_string(m.calls) + " costs");
        try { split_check(p, L, 3, p.str()); } catch (const std::runtime_error & e) { check(false, std::string("64 layers: the choice is refused: ") + e.what()); }
    }
    {   // cards alike, layers alike: the even cut
        Model m = make(40, 4, 0);
        SplitPlan p = split_parse("3,2,1,0");
        (void) split_pick(p, 40, -1, [&](int s, int lo, int hi) { return m.cost(s, lo, hi); });
        check(p.str() == "3,2,1,0:10,20,30", "four equal cards, 40 equal layers: " + p.str());
        Model m3 = make(39, 3, 0);
        p = split_parse("2,1,0");
        (void) split_pick(p, 39, -1, [&](int s, int lo, int hi) { return m3.cost(s, lo, hi); });
        check(p.str() == "2,1,0:13,26", "three equal cards, 39 equal layers: " + p.str());
    }
    {   // too few layers for the cards
        bool threw = false;
        Model m = make(3, 4, 0);
        SplitPlan p = split_parse("3,2,1,0");
        try { (void) split_pick(p, 3, -1, [&](int s, int lo, int hi) { return m.cost(s, lo, hi); }); } catch (const std::runtime_error &) { threw = true; }
        check(threw, "four cards, three layers");
    }
    printf("%d checks, %d failures (most costs asked for one choice: %ld)\n", checks, fails, most_calls);
    return fails != 0;
}
