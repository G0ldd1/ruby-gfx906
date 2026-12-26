// src/models/muse-glimmer/read_cuts.h on the CPU: a made-up state whose rows remember the start of the pass that wrote them, which
// is what their bits depend on. A prompt read after a rewind must have the rows of a fresh read.
//   g++ -std=c++17 -Wall -Wextra -Isrc/models/muse-glimmer tests/read-cuts.cpp -o /tmp/read-cuts && /tmp/read-cuts
#include "read_cuts.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace g9;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "read-cuts: line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
using Toks = std::vector<int32_t>;

struct State {
    size_t chunk;
    Toks cur;
    std::vector<size_t> row;   // where the row's pass started
    ReadCuts cuts;
    void pass(const Toks & T, size_t a, size_t e) {
        for (size_t i = a; i < e; ++i) { cur.push_back(T[i]); row.push_back(a); }
        cuts.pass(e);
    }
    // the prompt as the server reads it: chunks, a cut where the system prompt ends, the last token on its own when it is long
    void feed(const Toks & T, size_t a, size_t e) { while (a < e) { const size_t n = std::min(chunk, e - a); pass(T, a, a + n); a += n; } }
    void read(const Toks & T, size_t L, size_t sys) {
        const size_t N = T.size();
        cur.resize(L); row.resize(L); cuts.sync(L);
        if (sys > L && sys < N - 1) { feed(T, L, sys); L = sys; }
        if (N > chunk && L < N - 1) { feed(T, L, N - 1); L = N - 1; }
        feed(T, L, N);
    }
    void reply(int n) { for (int i = 0; i < n; ++i) { row.push_back(cur.size()); cur.push_back(9000 + i); } }
    size_t shared(const Toks & T) const {
        size_t L = 0;
        while (L < cur.size() && L < T.size() && cur[L] == T[L]) ++L;
        return std::min(L, T.size() - 1);
    }
    size_t go_back(const Toks & T, size_t lowest = 0) {
        cuts.sync(cur.size());
        const size_t L = shared(T);
        return L == cur.size() ? L : cuts.back(L, lowest, chunk);
    }
};

static Toks prompt(size_t same, size_t n, int32_t tag) {
    Toks T(n);
    for (size_t i = 0; i < n; ++i) T[i] = i < same ? (int32_t) i : tag + (int32_t) i;
    return T;
}
static bool as_fresh(size_t chunk, const Toks & A, const Toks & B, size_t sa, size_t sb, int reply, bool old_rule) {
    State s{chunk, {}, {}, {}}, f{chunk, {}, {}, {}};
    s.read(A, 0, sa);
    s.reply(reply);
    const size_t back = s.go_back(B);
    s.read(B, old_rule ? s.shared(B) : back, sb);
    f.read(B, 0, sb);
    return s.cur == f.cur && s.row == f.row;
}

int main() {
    // the failing run: chunk 256, a chat of 1067 tokens (its system prompt ends at 826), then 739 tokens that share 41
    const Toks A = prompt(1067, 1067, 0), other = prompt(41, 739, 100000), mid = prompt(540, 1000, 200000);
    CHECK(!as_fresh(256, A, other, 826, 0, 12, true));
    CHECK(as_fresh(256, A, other, 826, 0, 12, false));
    // the same inside a later pass: going back to the prompt's start only when the first pass is cut would not do
    CHECK(!as_fresh(256, A, mid, 826, 0, 12, true));
    CHECK(as_fresh(256, A, mid, 826, 0, 12, false));

    State s{256, {}, {}, {}};
    s.read(A, 0, 826);
    s.reply(12);
    CHECK(s.go_back(other) == 0);
    CHECK(s.go_back(mid) == 512);
    CHECK(s.go_back(prompt(826, 900, 300000)) == 826);    // a new chat on the same system prompt: all of it kept
    CHECK(s.go_back(A) == 1066);                          // the same prompt again: one token read
    CHECK(s.go_back(prompt(1067, 1500, 300000)) == 1067); // the next turn: the whole old prompt kept
    Toks part = s.cur;                                    // ... and a reply kept in part: every token of it is a place to stop
    part.resize(1072); part.resize(1400, 7);
    CHECK(s.go_back(part) == 1072);
    CHECK(s.go_back(mid, 530) == 540);   // the ring no longer reaches back to 512: the prefix goes before equal last places
    CHECK(s.go_back(mid, 512) == 512);

    ReadCuts k;                          // a kept chat came back: its passes are not known
    k.pass(100000);
    CHECK(k.back(100000, 0, 512) == 100000);
    CHECK(k.back(90000, 0, 512) == 90000);   // not 90 000 tokens read again
    CHECK(k.back(300, 0, 512) == 0);
    k.sync(400); k.pass(700);
    CHECK(k.back(650, 0, 512) == 650);
    k.clear();
    CHECK(k.back(5, 0, 512) == 5);

    std::mt19937 rng(90);
    const auto in = [&](size_t a, size_t b) { return a + rng() % (b - a + 1); };
    long moved = 0;
    for (int i = 0; i < 20000; ++i) {
        const size_t chunk = in(25, 300), n = in(2, 1500), m = in(2, 1500);
        const size_t same = in(0, std::min(n, m));
        const Toks P = prompt(n, n, 0), Q = prompt(same, m, 100000);
        const int reply = (int) in(0, 40);
        const bool cut = in(0, 1) && n > 2;
        const size_t sys = cut ? in(1, n - 1) : 0;
        if (sys > 0 && (same < sys && in(0, 1))) continue;
        const size_t sq = sys > 0 && same >= sys ? sys : 0;   // the same system prompt, the same cut
        if (same == n && m > n) continue;                     // the next turn goes on from the end: not a fresh read's passes
        if (same >= n - 1 && m > n) continue;                 // ... nor from the token before it
        CHECK(as_fresh(chunk, P, Q, sys, sq, reply, false));
        moved += !as_fresh(chunk, P, Q, sys, sq, reply, true);
    }
    CHECK(moved > 1000);
    printf("read-cuts: PASS (the old rule moved the passes in %ld of 20000 cases)\n", moved);
    return 0;
}
