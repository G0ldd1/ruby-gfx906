// Layer split plan (G9_SPLIT=a,b[,c[,d]][:K1[,K2[,K3]]]): the cards in layer order (the last one is home: the head, the
// embeddings, the MTP block), the cuts between them (card s runs layers [K_s, K_s+1), K_0 = 0), their bounds and the
// choice of cuts from a per-card cost. No HIP in here: the fit check (fit.cpp) and the Qwen35 constructor share it, and
// tests/split-test.cpp runs it without a card.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace g9 {

struct SplitPlan {
    static constexpr int MAXC = 4;     // cards a layer split
    int n = 0;                         // cards (0: no split)
    int dev[MAXC] = {-1, -1, -1, -1};  // in layer order; dev[n - 1] is home
    int ncut = 0;                      // 0: no cuts given (the fit check picks them), else n - 1
    int cut[MAXC - 1] = {0, 0, 0};     // the first layer of card 1 .. n - 1
    int lo(int s) const { return s ? cut[s - 1] : 0; }                    // card s runs layers [lo(s), hi(s, n_layer))
    int hi(int s, int n_layer) const { return s + 1 < n ? cut[s] : n_layer; }
    std::string str() const {          // the value of G9_SPLIT
        std::string v;
        for (int i = 0; i < n; ++i) v += (i ? "," : "") + std::to_string(dev[i]);
        for (int i = 0; i < ncut; ++i) v += (i ? "," : ":") + std::to_string(cut[i]);
        return v;
    }
};

// n_dev: the visible cards (< 0: not checked). Throws std::runtime_error with what is wrong.
inline SplitPlan split_parse(const char * s, int n_dev = -1) {
    const std::string in = s ? s : "";
    auto bad = [&](const std::string & why) {
        return std::runtime_error("G9_SPLIT=" + in + ": " + why + " (want a,b[,c[,d]] or a,b[,c[,d]]:K1[,K2[,K3]]: 2 to 4 cards in layer "
                                  "order, the last one holds the head" + (n_dev >= 0 ? "; " + std::to_string(n_dev) + " visible cards" : "") + ")");
    };
    SplitPlan p;
    // a list of numbers: digits, commas, blanks around a number
    auto list = [&](const std::string & t, const char * what, int max, int * out) {
        int n = 0;
        size_t i = 0;
        for (;;) {
            while (i < t.size() && t[i] == ' ') ++i;
            size_t j = i;
            long v = 0;
            while (j < t.size() && t[j] >= '0' && t[j] <= '9' && j - i < 7) v = v * 10 + (t[j++] - '0');
            if (j == i) throw bad(std::string(what) + ": a number is missing or is not a plain number");
            if (n == max) throw bad(std::string("too many ") + what + (out == p.dev ? " (at most 4)" : " (one fewer than cards)"));
            out[n++] = (int) v;
            i = j;
            while (i < t.size() && t[i] == ' ') ++i;
            if (i == t.size()) return n;
            if (t[i] != ',') throw bad(std::string(what) + ": '" + t.substr(i, 1) + "' is not expected");
            ++i;
        }
    };
    const size_t colon = in.find(':');
    p.n = list(in.substr(0, colon), "cards", SplitPlan::MAXC, p.dev);
    if (p.n < 2) throw bad("a layer split needs at least two cards");
    for (int i = 0; i < p.n; ++i) {
        for (int j = 0; j < i; ++j) if (p.dev[j] == p.dev[i]) throw bad("card " + std::to_string(p.dev[i]) + " is named twice");
        if (n_dev >= 0 && p.dev[i] >= n_dev) throw bad("card " + std::to_string(p.dev[i]) + " is not visible");
    }
    if (colon == std::string::npos) return p;
    const std::string k = in.substr(colon + 1);
    if (k.find_first_not_of(' ') == std::string::npos) return p;   // "a,b:": no cuts, as before
    int cut[SplitPlan::MAXC];   // one more than fits, so that as many cuts as cards gets the count message below
    const int nk = list(k, "cuts", SplitPlan::MAXC, cut);
    if (nk != p.n - 1)
        throw bad(std::to_string(p.n) + " cards need " + std::to_string(p.n - 1) + (p.n == 2 ? " cut" : " cuts") + ", not " + std::to_string(nk));
    p.ncut = nk;
    for (int i = 0; i < nk; ++i) p.cut[i] = cut[i];
    return p;
}

// the first and the last layer a cut may name: every card at least one layer, the first cut past the PLE layer
// (Qwen4; ple_layer < 0: none)
inline int split_k_lo(int ple_layer) { return ple_layer >= 0 ? ple_layer + 1 : 1; }
inline int split_k_hi(int n_layer) { return n_layer - 1; }

// the cuts given: strictly increasing, inside the bounds. in: the value of G9_SPLIT, for the message
inline void split_check(const SplitPlan & p, int n_layer, int ple_layer, const std::string & in) {
    const int k_lo = split_k_lo(ple_layer), k_hi = split_k_hi(n_layer);
    if (k_hi - k_lo + 1 < p.n - 1)
        throw std::runtime_error("G9_SPLIT=" + in + ": the model has too few layers for " + std::to_string(p.n) + " cards");
    if (p.ncut != p.n - 1) throw std::runtime_error("G9_SPLIT=" + in + ": the cuts are missing (a,b:K; the fit check picks them when it runs)");
    for (int i = 1; i < p.ncut; ++i)
        if (p.cut[i] <= p.cut[i - 1])
            throw std::runtime_error("G9_SPLIT=" + in + ": the cuts must rise (" + std::to_string(p.cut[i - 1]) + " then " + std::to_string(p.cut[i]) +
                                     "): each card runs at least one layer");
    if (p.cut[0] < k_lo || p.cut[p.ncut - 1] > k_hi) {
        if (p.n == 2) throw std::runtime_error("G9_SPLIT=" + in + ": K must be " + std::to_string(k_lo) + " .. " + std::to_string(k_hi));
        throw std::runtime_error("G9_SPLIT=" + in + ": the cuts must be " + std::to_string(k_lo) + " .. " + std::to_string(k_hi) +
                                 (ple_layer >= 0 ? " (the first one past the PLE layer " + std::to_string(ple_layer) + ")" : ""));
    }
}

// what card s costs with layers [lo, hi): the context that fits on it and its weight bytes
struct SplitCost { int ctx = 0; double weights = 0; };

// The cuts that fit the most context (the smallest of the cards' ctx), then the most even weights (the heaviest card less
// the lightest), then the lowest cuts. cost(s, lo, hi) is asked once a (card, range): a card's figures do not depend on
// the other cuts, so the search walks the cuts in order over a table and drops a branch that can no longer win (the
// smallest ctx only falls and the weight spread only grows as cards are added). With two cards this is the loop the fit
// check always ran: K rising, a strictly better (ctx, |far - home|) wins. Returns the smallest ctx of the choice; p.cut /
// p.ncut are set. Throws when the model has too few layers.
template <class Cost> int split_pick(SplitPlan & p, int n_layer, int ple_layer, Cost && cost) {
    const int k_lo = split_k_lo(ple_layer), k_hi = split_k_hi(n_layer), n = p.n, W = n_layer + 1;
    if (n < 2 || k_hi - k_lo + 1 < n - 1) throw std::runtime_error("G9_SPLIT=" + p.str() + ": the model has too few layers for " + std::to_string(n) + " cards");
    std::vector<SplitCost> memo((size_t) n * W * W);
    std::vector<char> have((size_t) n * W * W, 0);
    auto at = [&](int s, int lo, int hi) -> const SplitCost & {
        const size_t i = ((size_t) s * W + lo) * W + hi;
        if (!have[i]) { memo[i] = cost(s, lo, hi); have[i] = 1; }
        return memo[i];
    };
    int best_ctx = -1, cur[SplitPlan::MAXC - 1] = {0, 0, 0}, best[SplitPlan::MAXC - 1] = {0, 0, 0};
    double best_diff = 0;
    bool found = false;
    // card s starts at layer lo; ctx: the smallest so far, wmin / wmax: the lightest / heaviest card so far
    auto walk = [&](auto && self, int s, int lo, int ctx, double wmin, double wmax) -> void {
        auto take = [&](const SplitCost & c, int & cx, double & a, double & b) {
            cx = s ? std::min(ctx, c.ctx) : c.ctx;
            a = s ? std::min(wmin, c.weights) : c.weights;
            b = s ? std::max(wmax, c.weights) : c.weights;
        };
        int cx;
        double a, b;
        if (s == n - 1) {
            take(at(s, lo, n_layer), cx, a, b);
            if (!found || cx > best_ctx || (cx == best_ctx && b - a < best_diff)) {
                found = true; best_ctx = cx; best_diff = b - a;
                for (int i = 0; i < n - 1; ++i) best[i] = cur[i];
            }
            return;
        }
        // the cut after card s: it leaves a layer for each later card
        for (int k = std::max(lo + 1, k_lo); k <= k_hi - (n - 2 - s); ++k) {
            take(at(s, lo, k), cx, a, b);
            if (found && (cx < best_ctx || (cx == best_ctx && b - a >= best_diff))) continue;   // cannot become strictly better
            cur[s] = k;
            self(self, s + 1, k, cx, a, b);
        }
    };
    walk(walk, 0, 0, 0, 0, 0);
    p.ncut = n - 1;
    for (int i = 0; i < n - 1; ++i) p.cut[i] = best[i];
    return best_ctx;
}

} // namespace g9
