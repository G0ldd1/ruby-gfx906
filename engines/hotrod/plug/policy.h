// How many words to guess, one chat: the lab controller's rule. After each guess a learned score says whether one more is worth its
// time, seven at most; never six, which the fast steps do not take. A reply that repeats the prompt word for word gets the prompt's next
// seven words instead. pol/check.cpp holds it to the controller's own choices.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>
#include "policy_plan.inc"
struct Policy {
    static constexpr int MOST = 7, KEY = 8, WINDOW = 128, F = 23, LONGEST = 1 << 18;   // a longer prompt is not searched for copies
    std::vector<int32_t> p;                       // the prompt
    std::unordered_map<uint64_t, int> anchor;     // its eight-word runs -> the place after them; -1: more than one
    std::set<std::pair<int32_t, int32_t>> edited; // neighbours in the prompt that the reply did not keep
    int src = -1, run = 0;
    size_t pos = 0;
    double credit = 7, loss = .12, base[7] = {};
    int32_t win[WINDOW] = {};
    int len = 0;
    bool copied = false;

    static uint64_t key(const int32_t * t) { uint64_t h = 1469598103934665603ull; for (int i = 0; i < KEY; ++i) h = (h ^ (uint32_t) t[i]) * 1099511628211ull; return h; }
    void init(const std::vector<int32_t> & prompt) {
        *this = Policy();
        pos = prompt.size();
        if (prompt.size() > (size_t) LONGEST) return;
        p = prompt;
        anchor.reserve(p.size());
        for (int j = KEY; j < (int) p.size(); ++j) { const auto r = anchor.emplace(key(&p[j - KEY]), j); if (!r.second) r.first->second = -1; }
    }
    // h: everything so far, the pending word last, which the model chose with score top, lead above the second. Seven words to copy into
    // out, or 0: guess
    int start(const std::vector<int32_t> & h, double top, double lead, int32_t * out, int max) {
        const int P = (int) p.size();
        for (; pos < h.size(); ++pos) {
            if (src >= 0 && src < P) {
                if (h[pos] == p[src]) { ++src; ++run; continue; }
                edited.insert({p[src - 1], p[src]});
            }
            src = -1; run = 0;
            if (!P || pos + 1 < (size_t) P + KEY) continue;
            const int32_t * k = &h[pos + 1 - KEY];
            const auto f = anchor.find(key(k));
            if (f != anchor.end() && f->second >= 0 && std::equal(k, k + KEY, &p[f->second - KEY])) { src = f->second; run = KEY; }
        }
        round(h, top, lead);
        copied = src > 0 && run >= 16 && src + MOST <= P && max >= MOST && credit >= 7 && loss < .10;
        for (int i = src; copied && i < src + MOST; ++i) copied = p[i] >= 0 && !edited.count({p[i - 1], p[i]});   // below 0: a picture's rows
        if (copied) std::copy_n(&p[src], MOST, out);
        return copied ? MOST : 0;
    }
    bool more(const int32_t * d, const float * lead, int n) const { return n < MOST && (n == MOST - 1 || value(d, lead, n) > 0); }
    void seen(int d, int a) {   // d words guessed or copied, a of them right
        if (!d) return;
        if (copied) credit += .02 * d - (d - a);
        loss = (34. * loss + d - a) / (34. + d);
    }

private:
    void round(const std::vector<int32_t> & h, double top, double lead) {
        len = (int) std::min<size_t>(h.size(), WINDOW);
        std::copy(h.end() - len, h.end(), win);
        int again = 0;   // the longest of 16, 8, 4, 2, 1 last words that came before
        for (int w = 16; w && !again; w /= 2)
            for (int i = 0; w < len && i + w <= len - 1 && !again; ++i) if (std::equal(win + i, win + i + w, win + len - w)) again = w;
        int32_t s[WINDOW];
        std::copy_n(win, len, s);
        std::sort(s, s + len);
        const int32_t prev = win[len - 1];
        const double b[7] = {top, std::min(lead, 16.), std::tanh(.5 * lead), std::log1p((double) prev), std::log1p((double) std::count(s, s + len, prev)),
                             (double) (std::unique(s, s + len) - s) / len, (double) again};
        std::copy_n(b, 7, base);
    }
    double value(const int32_t * d, const float * lead, int n) const {
        double x[F], low = 16, sum = 0, ent = 0;
        std::copy_n(base, 7, x);
        for (int i = 0; i < n; ++i) { const double v = std::min((double) lead[i], 16.); low = std::min(low, v); sum += v; ent += std::exp(-v); }
        const int32_t w = d[n - 1], before = n > 1 ? d[n - 2] : win[len - 1];
        const double last = std::min((double) lead[n - 1], 16.);
        const bool was = std::find(win, win + len, w) != win + len || std::find(d, d + n - 1, w) != d + n - 1;
        const double y[8] = {last, low, sum / n, std::min((double) lead[0], 16.), (double) was, (double) (w == before), std::log1p((double) w), ent};
        std::copy_n(y, 8, x + 7);
        int k = 15;
        for (double cut : {1., 3., 6., 10.}) for (double v : {last, low}) x[k++] = std::tanh((v - cut) * .4);
        const double * mean = PLAN[n - 1], * sd = mean + F, * c = sd + F;
        double v = *c++;
        for (int i = 0; i < F; ++i) { x[i] = std::min(3., std::max(-3., (x[i] - mean[i]) / sd[i])); v += x[i] * *c++; }
        for (int i = 0; i < F; ++i) v += x[i] * x[i] * *c++;
        for (int j : {1, 7, 8, 10}) for (int i = 0; i < F; ++i) v += x[i] * x[j] * *c++;
        return v;
    }
};
