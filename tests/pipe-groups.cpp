// src/core/pipe_groups.h on the CPU: a made-up model on two made-up cards. Every reply must be plain decoding's, whatever
// the drafts, the reply lengths and the moment the round is stopped; no buffer may be reused before it is read; and both
// cards must be at work at once.
//   g++ -std=c++17 -Wall -Wextra -Isrc/core tests/pipe-groups.cpp -o /tmp/pipe-groups && /tmp/pipe-groups
#include "pipe_groups.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace g9;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "pipe-groups: line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

using Toks = std::vector<int32_t>;
constexpr int32_t EOS = 0;
static int32_t next_token(const Toks & h, size_t n) {   // the model: the next token after h[0 .. n)
    uint32_t x = 2166136261u;
    for (size_t i = 0; i < n; ++i) x = (x ^ (uint32_t) h[i]) * 16777619u;
    x ^= x >> 13;
    return (int32_t) (x % 61);
}

struct Chat { Toks h, out; int32_t y = -1; size_t max = 0; bool done = false; };   // h: committed; y: pending
static void emit(Chat & c, int32_t t) {
    if (c.done) return;
    if (t == EOS) { c.done = true; return; }
    c.out.push_back(t);
    if (c.out.size() >= c.max) c.done = true;
}
static Toks plain(Chat c) {
    while (!c.done) { c.h.push_back(c.y); c.y = next_token(c.h, c.h.size()); emit(c, c.y); }
    return c.out;
}

struct Cards {   // the time each card is busy until, and who holds what
    double far = 0, home = 0, host = 0, ready[2] = {0, 0}, busy_far = 0, busy_home = 0;
    int handoff = -1, holder = -1;
    std::array<PipeRows, 2> bank;            // a group's far rows, from far() to its commit
    std::array<std::vector<size_t>, 2> base; // its chats' committed lengths then
    bool full[2] = {false, false};
};

int main() {
    std::mt19937 r(7);
    int rounds = 0, kept[4] = {}, fillers = 0, overlaps = 0;
    for (int trial = 0; trial < 6000; ++trial) {
        const int n = 2 + (int) (r() % 7);   // 2 .. 8 chats
        const double hit = (trial % 5) * 0.25;
        std::vector<Chat> chat(n);
        std::vector<Toks> want(n);
        for (int i = 0; i < n; ++i) {
            Chat & c = chat[i];
            for (int k = 0, m = 1 + (int) (r() % 5); k < m; ++k) c.h.push_back(1 + (int32_t) (r() % 60));
            c.max = 1 + r() % 40;
            c.y = next_token(c.h, c.h.size());
            emit(c, c.y);
            want[i] = plain(c);
        }
        auto active = [&] { std::vector<int> a; for (int i = 0; i < n; ++i) if (!chat[i].done) a.push_back(i); return a; };
        for (auto act = active(); act.size() >= 2; act = active()) {
            ++rounds;
            Cards k;
            std::vector<int> grp[2];
            pipe_split(act, grp);
            CHECK(grp[0].size() + grp[1].size() == act.size() && grp[0].size() - grp[1].size() <= 1);
            CHECK(grp[0].size() <= (size_t) PIPE_LANES);
            PipeRows rows[2];
            std::vector<Toks> d[2];
            std::vector<int32_t> got[2];
            int left = 1 + (int) (r() % 12);
            bool stop = false;
            pipe_groups(
                [&](int g) {
                    CHECK(k.holder < 0);   // the last check on the home card has been read
                    for (int s : grp[g]) stop = stop || chat[s].done;
                    if (stop || --left < 0) { stop = true; return false; }
                    const int cap = pipe_drafts((int) grp[g].size());
                    CHECK(cap >= 1 && (int) grp[g].size() * (cap + 1) <= PIPE_ROWS);
                    d[g].assign(grp[g].size(), {});
                    for (size_t i = 0; i < grp[g].size(); ++i) {
                        Toks h = chat[grp[g][i]].h;
                        h.push_back(chat[grp[g][i]].y);
                        for (int j = 0, m = 1 + (int) (r() % cap); j < m; ++j) {
                            const int32_t t = next_token(h, h.size());
                            d[g][i].push_back(r() % 1000 < hit * 1000 ? t : (t + 1 + (int32_t) (r() % 59)) % 61);
                            h.push_back(d[g][i].back());
                        }
                    }
                    rows[g].lay((int) grp[g].size(), [&](int i) { return (int) d[g][i].size(); }, [&](int i, int j) { return d[g][i][j]; },
                                [&](int i) { return chat[grp[g][i]].y; });
                    for (auto & x : d[g]) fillers += rows[g].width - 1 - (int) x.size();
                    k.home = std::max(k.home, k.host) + 2; k.busy_home += 2; k.host = k.home;   // drafts are waited for
                    return true;
                },
                [&](int g) {
                    CHECK(!k.full[g] && k.handoff < 0);
                    k.full[g] = true; k.bank[g] = rows[g]; k.handoff = g;
                    k.base[g].clear();
                    for (int s : grp[g]) k.base[g].push_back(chat[s].h.size());
                    overlaps += k.holder >= 0;
                    k.far = std::max(k.far, k.host) + 10; k.busy_far += 10; k.ready[g] = k.far;
                },
                [&](int g) {
                    CHECK(k.holder < 0 && k.handoff == g && k.full[g]);
                    k.handoff = -1; k.holder = g;
                    got[g].clear();
                    for (int i = 0; i < rows[g].lanes; ++i) {   // each row sees its own chat's tokens up to itself
                        Toks h = chat[grp[g][i]].h;
                        for (int c = 0; c < rows[g].width; ++c) { h.push_back(rows[g].toks[rows[g].first(i) + c]); got[g].push_back(next_token(h, h.size())); }
                    }
                    k.home = std::max({k.home, k.host, k.ready[g]}) + 8; k.busy_home += 8;
                },
                [&](int g) {
                    CHECK(k.holder == g && k.full[g] && k.bank[g].toks == rows[g].toks);
                    k.host = std::max(k.host, k.home);
                    for (int i = 0; i < rows[g].lanes; ++i) {
                        Chat & c = chat[grp[g][i]];
                        CHECK(k.base[g][i] == c.h.size());   // nothing else moved this chat
                        const int32_t * y = &got[g][rows[g].first(i)];
                        int a = 0;
                        while (a < (int) d[g][i].size() && d[g][i][a] == y[a]) ++a;
                        ++kept[a];
                        c.h.push_back(c.y);
                        for (int j = 0; j < a; ++j) { c.h.push_back(d[g][i][j]); emit(c, d[g][i][j]); }
                        c.y = y[a];
                        emit(c, c.y);
                    }
                    k.full[g] = false; k.holder = -1;
                });
            CHECK(!k.full[0] && !k.full[1] && k.holder < 0 && k.handoff < 0);
        }
        for (int i = 0; i < n; ++i) CHECK((chat[i].done ? chat[i].out : plain(chat[i])) == want[i]);
    }
    CHECK(kept[0] > 1000 && kept[1] > 1000 && kept[2] > 1000 && fillers > 1000 && overlaps > 1000);

    // far 10, home 8, drafts 2: a check every 10, where one group alone needs 20
    for (int cycles : {1, 2, 50}) {
        double far = 0, home = 0, host = 0, ready[2] = {0, 0};
        int left[2] = {cycles, cycles}, checks = 0;
        pipe_groups([&](int g) { if (left[g]-- <= 0) return false; host = home = std::max(home, host) + 2; return true; },
                    [&](int g) { ready[g] = far = std::max(far, host) + 10; },
                    [&](int g) { home = std::max({home, host, ready[g]}) + 8; },
                    [&](int) { host = std::max(host, home); ++checks; });
        CHECK(checks == 2 * cycles && std::max(host, home) <= 10.0 * checks + 12);
    }
    // a request that waits (#166): a call ends after a check a group when it could have a slot, and never before one
    for (int most : {1, 2, 8})
        for (bool wanted : {false, true}) {
            PipeTurns t(most);
            int checks[2] = {0, 0};
            pipe_groups([&](int g) { return t.next(g, false, wanted); }, [](int) {}, [](int) {}, [&](int g) { ++checks[g]; });
            CHECK(checks[0] == (wanted ? 1 : most) && checks[1] == (wanted ? 1 : most));
        }
    for (int after = 1; after < 8; ++after)   // one that arrives meanwhile: no more than the checks in flight are finished
        for (int over = 0; over < 2; ++over) {
            PipeTurns t(8);
            int checks = 0;
            pipe_groups([&](int g) { return t.next(g, over && checks >= after, !over && checks >= after); }, [](int) {}, [](int) {}, [&](int) { ++checks; });
            CHECK(checks >= after && checks <= after + 1);
        }
    for (int bad = 0; bad < 3; ++bad) {   // no lanes, a chat without a draft, more rows than fit
        PipeRows p; bool threw = false;
        try { p.lay(bad == 0 ? 0 : bad == 1 ? 2 : 4, [&](int i) { return bad == 1 ? i : 2; }, [](int, int) { return 1; }, [](int) { return 1; }); }
        catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
    }
    printf("pipe-groups: %d rounds, replies as plain decoding's; drafts kept 0 / 1 / 2: %d / %d / %d\n", rounds, kept[0], kept[1], kept[2]);
}
