// g9-sampler-test (CPU, no model): penalties with the top-k shortcut. The same seed and logits give the same tokens through
// Sampler::sample on the full row and through sample_top (sample when it says no).
#include "text.h"
#include "../src/core/draft_tail.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <numeric>
#include <random>
using namespace g9;

// a cut draft head's logits: the cut's ids, then the special tokens' rows. Every place gives an id that gives the place back
static bool tail() {
    std::vector<int64_t> type(248320, 1);
    for (int t = 248044; t <= 248076; ++t) type[t] = t < 248058 ? 3 : 4;
    for (int t = 248077; t < 248320; ++t) type[t] = 5;
    const auto g = special_groups(type);
    if (g != std::vector<int>{3875, 3876}) return false;
    for (int cut : {65536, 98304, 98301, 248000, 248064, 248128}) {
        const DraftTail t = draft_tail(g, cut, 248320);
        if (t.n != (cut <= 248000 ? 128 : cut == 248064 ? 64 : 0) || (t.n && t.r0 < cut)) return false;
        const int nlog = cut + t.n;
        int seen = 0;
        for (int32_t id = 0; id < 248320; ++id) { const int i = t.index(id, nlog); if (i >= 0) { ++seen; if (i >= nlog || t.id(i) != id) return false; } }
        if (seen != nlog) return false;
        for (int32_t id : {248046, 248058, 248069}) if (t.index(id, nlog) < 0) return false;
        if (cut <= 98304 && (t.index(cut, nlog) >= 0 || t.index(247999, nlog) >= 0)) return false;
    }
    const DraftTail all;   // the whole vocabulary: places are ids
    if (all.id(248058) != 248058 || all.index(248058, 248320) != 248058 || all.index(98304, 98304) != -1) return false;
    type[120000] = 3;      // special tokens far apart: no tail
    return draft_tail(special_groups(type), 98304, 248320).n == 0 && draft_tail({}, 98304, 248320).n == 0;
}

// a cycle of 4 rows with one list of extra ids (the window at its start and the drafts), while tokens leave the window;
// in the last row only a raised draft, equal to the lowest listed logit, can win
static bool cycle(int window) {
    constexpr int V = 96;
    SamplerParams p; p.temp = 0; p.pres_pen = -2; p.pen_last_n = window;
    Sampler full(p, V), fast(p, V);
    for (int i = 0; i < 65; ++i) { full.accept(84 + i % 3); fast.accept(84 + i % 3); }
    const int32_t d[] = {80, 80, 81};
    std::vector<int32_t> xi;
    const int K = fast.topk_try(4);
    if (!fast.pen_ids(d, 3, 2048, xi) || K < 2) return false;
    for (int r = 0; r <= 3; ++r) {
        std::vector<float> lg(V, -4.f), vals(K, 0.f), xv;
        std::vector<int32_t> ids(K);
        std::iota(ids.begin(), ids.end(), 0);
        if (r < 3) ids[0] = d[r];
        vals[0] = r < 3 ? 5.f : 1.f;
        for (int i = 0; i < K; ++i) lg[ids[i]] = vals[i];
        if (r == 3) lg[81] = 0.f;
        for (int32_t t : xi) xv.push_back(lg[t]);
        int32_t y;
        if (!fast.sample_top(ids.data(), vals.data(), K, xi.data(), xv.data(), (int) xi.size(), y) || y != full.sample(lg.data()) ||
            y != (r < 3 ? d[r] : window ? 81 : 0)) return false;
        full.accept(y); fast.accept(y);
    }
    return true;
}

// An abandoned draft must not enter the penalty window. An ambiguous or
// incomplete shortlist must leave the sampler ready for the full row.
static bool rejected_draft() {
    SamplerParams p; p.temp = 0; p.pres_pen = -2; p.pen_last_n = 2;
    Sampler fast(p, 96), full(p, 96);
    fast.accept(90); full.accept(90);
    int32_t drafts[] = {80, 80, 81};
    std::vector<int32_t> extra;
    if (fast.pen_ids(drafts, 3, 3, extra) || !extra.empty()) return false;
    if (!fast.pen_ids(drafts, 3, 4, extra)) return false;
    std::sort(extra.begin(), extra.end());
    if (extra != std::vector<int32_t>({80, 81, 90})) return false;
    if (fast.topk_try(512) != 0 || fast.topk_try(1) < 2) return false;
    const int32_t ids[] = {0, 1, 2};
    const float vals[] = {3.f, 3.f, 0.f};
    const float xs[] = {-4.f, -4.f, -4.f};
    int32_t tok = -1;
    if (fast.sample_top(ids, vals, 3, extra.data(), xs, 3, tok)) return false;
    std::vector<float> row(96, -4.f);
    row[0] = row[1] = 3.f; row[2] = 0.f;
    tok = fast.sample(row.data());
    if (tok != full.sample(row.data())) return false;
    fast.accept(tok); full.accept(tok);
    if (!fast.pen_ids(drafts, 0, 2, extra) || extra.size() != 2) return false;
    for (auto id : extra) if (id != 90 && id != tok) return false;
    row[80] = 4.f;
    return fast.sample(row.data()) == full.sample(row.data());
}

int main(int argc, char ** argv) {   // [part parts]: every parts-th case, to run the parts side by side
    if (!rejected_draft()) { puts("FAIL rejected draft / tie fallback"); return 1; }
    if (argc == 2 && std::string(argv[1]) == "--rejected-draft") { puts("PASS rejected draft / tie fallback"); return 0; }
    const int part = argc > 2 ? atoi(argv[1]) : 0, parts = argc > 2 ? atoi(argv[2]) : 1;
    int nth = 0;
    std::mt19937_64 rng(22);
    auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    struct P { const char * name; float temp; int k; float top_p, min_p, rep, freq, pres; int last; bool fast; } sets[] = {
        {"qwen4 preset", .7f, 20, .8f, 0, 1, 0, 1.5f, 64, true}, {"greedy presence", 0, 20, .95f, 0, 1, 0, 1.5f, 64, true},
        {"greedy repeat", 0, 0, 1, 0, 1.1f, 0, 0, 64, true},      {"repeat 1.3 whole reply", .8f, 40, .95f, .05f, 1.3f, 0, 0, -1, true},
        {"frequency", 1, 20, .95f, 0, 1, .7f, 0, 256, true},      {"all three", .6f, 48, .9f, 0, 1.2f, .5f, .5f, 128, true},
        {"presence 2", 1.5f, 1, 1, 0, 1, 0, 2, 64, true},         {"negative presence", .7f, 20, .8f, 0, 1, 0, -1, 64, true}, {"negative, greedy", 0, 0, 1, 0, 1, -.4f, -1.5f, 64, true},
        {"negative, whole reply", .7f, 20, .8f, 0, 1, -.1f, -.5f, -1, true}, {"both signs", .8f, 40, .9f, 0, 1.2f, -.3f, .5f, 32, true},
        {"repeat 0.9", .7f, 20, .8f, 0, .9f, 0, 0, 64, true},    {"top_k 0", .7f, 0, .8f, 0, 1, 0, 1, 64, false},
        {"top_k 49", .7f, 49, .8f, 0, 1, 0, 1, 64, false}};
    int bad = 0;
    for (int w : {0, 1, 3, 64, -1}) if (!cycle(w)) { printf("FAIL a cycle, repeat_last_n %d\n", w); ++bad; }
    for (const auto & s : sets) for (int rows : {1, 4, 8}) for (int shape = 0; shape < 3; ++shape) {
        if (nth++ % parts != part) continue;
        rng.seed(22 + nth);   // a case gives the same rows whichever part runs it
        const int V = shape == 2 ? 248320 : 6000, N = shape == 2 ? 60 : 1500;
        SamplerParams p; p.temp = s.temp; p.top_k = s.k; p.top_p = s.top_p; p.min_p = s.min_p; p.seed = 7;
        p.rep_pen = s.rep; p.freq_pen = s.freq; p.pres_pen = s.pres; p.pen_last_n = s.last;
        Sampler a(p, V), b(p, V);
        a.begin_reply(); b.begin_reply();
        const int K = b.topk_try(rows);
        if ((K > 0) != s.fast || K > 64 || (K && K * rows > 512)) { printf("FAIL %s: topk_try(%d) = %d\n", s.name, rows, K); ++bad; continue; }
        std::vector<float> lg(V);
        std::vector<int32_t> id(V), ids(64), hist, xi;
        std::vector<float> vals(64), xv;
        long full = 0; int diff = 0;
        for (int n = 0; n < N; ++n) {
            for (auto & x : lg) x = (float) (uni(-1, 1) * 4 - 6);
            const int top = 1 + (int) uni(0, 90);   // a peak of candidates, many of them tokens the reply already holds
            for (int i = 0; i < top; ++i) {
                const int t = !hist.empty() && uni(0, 1) < .6 ? hist[(size_t) uni(0, (double) hist.size())] : (int) uni(0, V);
                lg[t] = (float) (uni(0, 1) < .3 ? std::floor(uni(-3, 9)) : uni(-3, 9));   // some exact ties
            }
            const int32_t ta = a.sample(lg.data());
            int32_t tb;
            bool ok = false;
            if (K) {
                std::iota(id.begin(), id.end(), 0);
                std::partial_sort(id.begin(), id.begin() + K, id.end(), [&](int x, int y) { return lg[x] != lg[y] ? lg[x] > lg[y] : x < y; });
                for (int i = 0; i < K; ++i) { ids[i] = id[i]; vals[i] = lg[id[i]]; }
                const int32_t next[3] = {(int) uni(0, V), ids[0], ids[0]};   // drafts, some of them listed already
                ok = b.pen_ids(next, 3, 2048, xi);
                xv.clear();
                for (int32_t t : xi) xv.push_back(lg[t]);
                ok = ok && b.sample_top(ids.data(), vals.data(), K, xi.data(), xv.data(), (int) xi.size(), tb);
            }
            if (!ok) { tb = b.sample(lg.data()); ++full; }
            if (ta != tb) ++diff;
            a.accept(ta); b.accept(ta); hist.push_back(ta);
        }
        if (diff) ++bad;
        printf("%s %-24s rows %d V %6d K %2d: %d of %d differ, %.1f %% full rows\n", diff ? "FAIL" : "ok  ", s.name, rows, V, K, diff, N, 100.0 * full / N);
    }
    const bool dt = tail();
    printf("%s draft tail\n", dt ? "ok  " : "FAIL");
    if (!dt) ++bad;
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}
