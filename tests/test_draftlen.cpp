// tools/g9-draftlen.h on the CPU (no GPU, no model): the cost of a pass by its columns and context, the calibration of the
// drafter's confidence, and the drafts a verify pass takes (GlimmerEngine, G9_GL_DRAFT_ADAPT).
//
//   test_draftlen
#include "g9-draftlen.h"
#include <cmath>
#include <cstdio>
#include <string>

static int g_fail = 0;
static void check(bool ok, const std::string & what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); g_fail += !ok; }

int main() {
    printf("draft lengths\n");
    {
        using namespace g9draft;
        PassCost c(20.0, 3.0, 16);
        check(c.ms(1) == 23.0 && c.ms(16) == 68.0 && c.ms(17) == 91.0, "an unmeasured pass costs the prior: a launch every 16 columns, and each column");
        for (int i = 0; i < 4; ++i) { c.seen(1, 24.0); c.seen(9, 40.0); }
        check(std::fabs(c.b() - 2.0) < 1e-9 && std::fabs(c.a() - 22.0) < 1e-9, "two measured widths give the column's and the launch's ms");
        check(std::fabs(c.ms(5) - 32.0) < 1e-9 && std::fabs(c.ms(12) - 46.0) < 1e-9 && std::fabs(c.ms(20) - 84.0) < 1e-9,
              "between them, past them and into the next launch");
        c.seen(4, 20.0);
        check(c.ms(4) >= c.ms(1) && c.ms(5) >= c.ms(4), "a wider pass never costs less than a narrower one");
        PassCost k(20.0, 3.0, 16);
        const double hi[6] = {0.95, 0.9, 0.85, 0.8, 0.75, 0.7}, lo[6] = {0.5, 0.2, 0.08, 0.03, 0.01, 0.004};
        std::vector<int> take;
        pick({Offer{hi, 6}}, 1, 7, k, 1.0 / 23.0, take);
        check(take[0] == 6, "drafts that are nearly sure all go in");
        pick({Offer{lo, 6}}, 1, 7, k, 1.0 / 23.0, take);
        check(take[0] == 2, "a draft goes in while its chance is more than its column's time is worth (0.13 tokens)");
        pick({Offer{lo, 6}}, 1, 7, k, 0.2, take);
        check(take[0] == 0, "none when the engine is fast enough without");
        pick({Offer{hi, 6}, Offer{lo, 6}}, 2, 14, k, 1.0 / 23.0, take);
        check(take[0] == 6 && take[1] == 2, "two chats in a pass: each its own worth");
        const double ok[15] = {0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9};
        const double v1 = pick({Offer{ok, 15}, Offer{lo, 6}}, 2, 32, k, 0.1, take);
        check(take[0] + take[1] + 2 <= 16 && v1 > 0, "a second launch is not started for a draft that does not pay for it");
        pick({Offer{ok, 15}, Offer{ok, 15}}, 2, 32, k, 0.1, take);
        check(take[0] == 15 && take[1] == 15, "it is when enough good drafts stand behind it");
        pick({Offer{ok, 15}, Offer{ok, 15}}, 2, 20, k, 0.01, take);
        check(take[0] + take[1] == 18, "never more columns than the pass has");
        Calib cal;
        check(std::fabs(cal.p(0.8f) - 0.8) < 1e-6, "an unseen confidence is taken at its word");
        for (int i = 0; i < 400; ++i) cal.seen(0.82f, i % 4 == 0);
        check(std::fabs(cal.p(0.8f) - 0.25) < 0.03 && std::fabs(cal.p(0.3f) - 0.3) < 1e-6, "a measured one at what it gave");
        const float cf[3] = {0.82f, 0.82f, 0.3f};
        double P[3];
        chain(cal, cf, 3, P);
        check(P[0] > P[1] && P[1] > P[2] && std::fabs(P[1] - P[0] * P[0]) < 1e-9, "a draft's chance is the product of those up to it");
        Rate r;
        check(r.lambda(0.04) == 0.04, "the rate starts at plain decoding's");
        for (int i = 0; i < 50; ++i) r.seen(4, 50);
        check(std::fabs(r.lambda(0.04) - 0.08) < 1e-9, "then what the passes give");
        for (int i = 0; i < 50; ++i) r.seen(1, 50);
        check(r.lambda(0.04) == 0.04, "never below plain decoding's");
        Worth w;
        check(w.draft(), "drafting starts on");
        for (int i = 0; i < 7; ++i) w.seen(0.1, 0.5);
        check(w.draft(), "seven bad drafts are too few to tell");
        w.seen(0.1, 0.5);
        const auto rest = [&] { int off = 0; while (!w.draft()) ++off; return off; };
        check(rest() == 2, "eight that gave far less than they cost: two plain passes");
        w.seen(0.1, 0.5);
        check(rest() == 4, "then four");
        w.seen(0.1, 0.5);
        check(rest() == 4, "never more");
        for (int i = 0; i < 8; ++i) w.seen(3.0, 0.5);
        check(rest() == 0 && rest() == 0, "drafts that pay: on again");
        w.reset();
        int rests = 0;
        for (int i = 0; i < 200; ++i) { w.seen(i % 4 == 3 ? 2.0 : -0.1, 0.4); rests += rest(); }
        check(rests == 0, "prose: three drafts of four keep nothing, the fourth pays for them: never rests");
        w.reset();
        for (int i = 0; i < 200; ++i) w.seen(0.35, 0.4);
        check(rest() == 0, "a little below its cost: goes on");
        w.reset();
        for (int i = 0; i < 3; ++i) w.seen(0.35, 0.4, false);
        check(rest() == 2, "several chats, three drafts a little below their cost: rests");
        for (int i = 0; i < 6; ++i) { w.seen(0.35, 0.4, false); rests = rest(); }
        check(rests == 16, "several chats: up to 16 passes");
    }
    {   // pass cost by context: k is learned from passes at different contexts, the table stays the empty-context pass
        g9draft::PassCost c(20.0, 3.0, 16);
        const double K = 0.02;   // ms a column for every 1000 tokens
        for (int it = 0; it < 400; ++it) {
            const int cols = 1 + it % 8;
            const double per = (it / 8) % 3 == 0 ? 2.0 : (it / 8) % 3 == 1 ? 60.0 : 150.0;   // thousands of tokens a column sees
            c.seen(cols, 13.0 + 1.6 * cols + K * per * cols, per * cols);
        }
        check(std::fabs(c.k() - K) < 0.004, "the context's ms a column is learned from passes at different contexts");
        check(std::fabs(c.ms(4) - (13.0 + 1.6 * 4)) < 1.5, "the table stays the pass at an empty context");
        check(std::fabs(c.ms(4) + c.ctx_ms(4 * 100.0) - (13.0 + 1.6 * 4 + K * 400.0)) < 2.0, "a pass at 100k tokens a column costs both");
        // without a context nothing changes
        g9draft::PassCost z(20.0, 3.0, 16);
        for (int it = 0; it < 50; ++it) z.seen(1 + it % 8, 13.0 + 1.6 * (1 + it % 8));
        check(z.k() == 0.0, "no context, no context cost");
        // a long chat's drafts cost more: of two equal offers the short chat gets more columns
        const double P[6] = {0.9, 0.8, 0.7, 0.6, 0.5, 0.4};
        std::vector<int> take;
        g9draft::pick({g9draft::Offer{P, 6, 0.0}, g9draft::Offer{P, 6, c.ctx_ms(150.0)}}, 2, 14, c, 0.12, take);
        check(take[0] > take[1], "of two equal offers the chat with the short context gets more columns");
        check(take[0] >= 1, "and it does get some");
    }
    {
        g9draft::Length l;
        check(l.next() == 5, "a short block at the start");
        for (int i = 0; i < 2; ++i) l.seen(l.next(), l.next());
        check(l.next() == 15, "two blocks taken whole: the whole block");
        for (int i = 0; i < 40; ++i) l.seen(l.next(), 1);
        check(l.next() == 5, "short blocks while the passes take one draft");
        for (int i = 0; i < 2; ++i) l.seen(l.next(), l.next());
        check(l.next() == 15, "two short blocks taken whole: the whole block again");
        for (int i = 0; i < 40; ++i) l.seen(l.next(), 3);
        check(l.next() == 9, "in between, twice what they take and a few");
        for (int i = 0; i < 40; ++i) l.seen(l.next(), 0);
        check(l.next() == 3, "nothing taken at all: three");
        for (int t = 0; t <= 15; ++t) { l.seen(15, t); check(l.next() % 2 == 1 && l.next() >= 3 && l.next() <= 15, "always odd, 3 to 15"); }
        l.reset();
        check(l.next() == 5, "a new reply starts over");
    }
    printf(g_fail ? "FAILED: %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
