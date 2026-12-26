// g9-greedsel-test: BL-117 / M176-S09 focused synthetic regression for the opt-in device greedy selector
// (muse_greedy_select.h/.hip). No model, no service. --cpu runs the oracle group on any x86-64 host; the
// default mode additionally runs the device group and fails SETUP if no usable device is present.
//
// The device group synthesizes each row, uploads it, runs one selection, and compares the typed record -
// winner id, runner-up id, both score words, the non-finite count and the first (lowest) non-finite index -
// against the independent CPU oracle (muse_sel_oracle): the accepted host rule from muse_diag.hip's run_head
// transcribed without reference to the kernel. Expectations are stated below as literals BEFORE grading;
// nothing is graded against the kernel's own output. On FINITE rows every field is graded against the oracle
// (and, for the N groups, against literals). On POISONED rows the winner fields are graded only against the
// stated contract - non-finite values are excluded from candidacy, validity fields are exact, and the caller
// refuses the row so no id is ever fed; the oracle's own winner fields on poisoned rows mirror the host's
// raw scan and are graded in the oracle group alone.
//
// Case groups and exact expectations:
//  C1 unique maximum      V=1024, max at id 600, runner-up at 17: ids and both words exact; nonfinite 0;
//                         first_bad ~0.
//  C2 equal-best ties     ties at (0,V-1), (255,256) [the wave-boundary lane pair], (511,512), (1000,1001)
//                         of V=4096: best is the LOWER index, second the other tied id, both words equal,
//                         margin exactly +0.0 - across lanes and across blocks.
//  C3 second-place ties   unique winner, runner-up value repeated at 300, 900 and 1000 of V=2048: second
//                         is 300 (lowest tied runner-up).
//  C4 negative-only       all values < 0: best/second are the two least-negative by the rule; margin > 0.
//  C5 signed zeros        background -1.0f (strictly negative) with the ±zero pair at ids 5 and 900:
//                         (-0 at 5, +0 at 900) -> best 5 (word 0x80000000), second 900 (word 0x00000000),
//                         margin (double)(-0.0f) - (double)(+0.0f) = -0.0 (signbit set); mirrored signs at
//                         the same ids -> same ids, words swapped in sign, margin +0.0 (signbit clear).
//                         An all-zero row instead picks ids 0 and 1 (all equal: lowest first), margin +0.0.
//  C6 near ties           std::nextafter neighbours as the top two, planted in both index orders: the
//                         strictly greater word wins regardless of position (no tolerance, exact words).
//  C7 unique last token   max at id 202047, runner-up at 202046 (adjacent, inside the partially covered
//                         final block of the V=202048 scan): exact ids and words.
//  C8 real + odd sizes    PRNG spread rows at V=255/256/257, 2047/2048/2049, 8191/8192/8193 and
//                         202047/202048/202049: full record equals the oracle, whose agreement with an
//                         independent full SORT expectation (a different algorithm) the oracle group pins.
//  C9 invalid sizes       v in {0, 1, -7, MUSE_SEL_MAX_VOCAB+1}, null row, null scratch, and a scratch one
//                         byte too small: each throws "muse-greedy-select:" - the STATIC guard (predicate +
//                         throw-name checks) AND runtime evidence that nothing launched: the device scratch
//                         and the device result slot are pre-filled with sentinel bytes before the group
//                         and must survive every invalid call byte for byte, and the d2h counter must not
//                         move. muse_sel_selectable / muse_sel_scratch_bytes agree with the refusals.
//                         (A static guard proves the refusal path; the untouched sentinels prove no device
//                         side effect; the counter alone proves neither, so all three are graded.)
//  C10 nonfinite policy   NaN at 0; NaN at first AND last; -inf at 700 + NaN at 900; +inf inside an
//                         otherwise-negative row; NaN at 1 AND 128 of ONE block; all-invalid row: count
//                         and first_bad equal the oracle exactly (the same rows the host scan refuses).
//                         On poisoned rows no candidate word may be non-finite (a non-finite value never
//                         occupies a slot) and an all-invalid row returns best = second = -1. The caller
//                         (run_head's device branch) refuses any row with nonfinite != 0 before feeding.
//  C11 no stale outputs   one workspace reused across consecutive different rows (202048 wide, then tiny,
//                         then poisoned): every record equals its OWN call (full record on finite rows,
//                         validity fields on the poisoned one), a repeat of a row returns identical bytes,
//                         and nothing from an earlier call survives.
//  C12 bounded readback   muse_sel_d2h_bytes() == sizeof(MuseSelResult) == 32 and the counter grows by
//                         exactly that per selection; the eager path moves 202048*4 = 808192 bytes per
//                         step instead - this record is the fast path's whole device-to-host transfer.
//  N1 exact same-block pair  V=2 row [2,1] -> best 0, second 1, words 2.0f/1.0f, margin +1.0. V=512 with
//                         r[5]=10, r[6]=9, r[300]=1 over -100: best 5, second 6, margin +1.0 (the true
//                         runner-up sits in the WINNER'S block; r1 reported 300).
//  N2 same-block tie      V=256, 3.0f at ids 10 AND 11 -> best 10, second 11, margin +0.0.
//  N3 three-way tie       V=2048, 7.0f at 10, 1000 and 1500 -> best 10, second 1000 (lowest two).
//  N4 all equal           V=257, every value 4.0f -> best 0, second 1, margin +0.0.
//  N5 boundaries          same planted top-two at V=255, 256 and 257 straddling the block-stride wrap:
//                         exact ids/words/margin against literals.
//  N6 min bad index       covered by C10 (1 AND 128 in one block must report 1, never 128) and the
//                         oracle group's literals.
//  N7 margin sign on ties every tied-value case's margin is exactly +0.0 (signbit clear) except the
//                         (-0 winner, +0 runner-up) case of C5 which is exactly -0.0 (signbit set).
//  N8 guard scope (r3)    muse_greedy_select's own pre-issue refusals run HERE, on a host with no device:
//                         null workspace/scratch/result/out, null row, v in {0, 1, -7, MAX+1} and a
//                         scratch one byte too small each throw "muse-greedy-select:" before any HIP call
//                         is possible; the caller's record keeps its 0x77 sentinel bytes, quarantined
//                         stays false, d2h_bytes stays 0 and failures counts every refusal exactly.
//  C13 fault paths (r3, r4) device-only; drives the failure contract through the PRODUCTION code with the
//                         test-only stage hook (muse_sel_set_fault_hook): a pre-existing HIP error is named
//                         as pre-existing and refused with nothing issued; a forced SYNC failure whose
//                         post-failure drain succeeds leaves the workspace usable and the next selection
//                         correct; forced scan/combine/copy failures the same; forced SYNC *and* drain
//                         failures QUARANTINE (first_error kept - stored allocation-free before any
//                         diagnostic - every later call refused before anything is launched with the scratch
//                         sentinel intact, no output record written, and NO d2h_bytes advance); recovery is
//                         graded BOTH ways (C13h) - a forced drain keeps the quarantine standing (refusal,
//                         zero launches, zero transfer) while a PROVEN drain lifts it, keeps first_error as
//                         provenance, and the next selection is exact; and teardown refuses to free an
//                         undrainable workspace - ALL THREE targets (scratch, result slot and the HEAP
//                         landing pad, r4) keeping pointer and allocation so nothing outlives-early (LEAKED
//                         + counted) - freeing everything only once a drain is proven. Forced failures
//                         replace only a stage's REPORTED answer - the stage itself still runs for real - so
//                         what is graded is the production state machine at each transition. No case here
//                         credits any unproven completion. The muse_diag.hip request-refusal and the
//                         leak-shelf of a quarantined request's logits buffers are production code the
//                         fixture cannot link (no engine here): they are graded statically and compiled in
//                         the project build, not claimed as fixture evidence.
//
// Failure contract (muse_greedy_select.h, "Failure contract"; r3 mechanism, r4 hardening): past the first
// launch point, work is reused only after a hipStreamSynchronize has PROVEN completion; a failed sync proves
// nothing; if the single post-failure drain cannot prove it, the failure state and first cause are stored
// allocation-free, the workspace is quarantined, no later call runs without an explicit PROVEN drain, and
// teardown frees its buffers - device scratch, result slot and heap landing pad together - only after its
// own drain succeeds (otherwise a stated leak of all three). The caller's output record is never written by
// a failing call: the readback copy lands in the workspace's heap pad, which the leak keeps alive past even
// the workspace object.
#include "muse_greedy_select.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;
static void ok(bool cond, const char * what) {
    if (cond) { ++g_pass; std::printf("PASS %s\n", what); }
    else { ++g_fail; std::printf("FAIL %s\n", what); }
}

static unsigned long long sm64(unsigned long long & s) {
    s += 0x9e3779b97f4a7c15ull;
    unsigned long long z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static unsigned int word_of(float f) { unsigned int b; std::memcpy(&b, &f, sizeof b); return b; }
static float f_of_word(unsigned int w) { float f; std::memcpy(&f, &w, sizeof f); return f; }
static double margin_words(unsigned int bw, unsigned int sw) {
    float b, s;
    std::memcpy(&b, &bw, sizeof b);
    std::memcpy(&s, &sw, sizeof s);
    return (double) b - (double) s;          // the one accepted rule, as run_head forms it
}
static bool word_is_finite(unsigned int w) { return ((w >> 23u) & 0xffu) != 0xffu; }
static bool oracle_record_agrees(const struct MuseSelResult & r, const struct MuseSelOracle & o) {
    return r.best == o.best && r.second == o.second && r.score_word == o.score_word &&
           r.second_word == o.second_word && r.nonfinite == o.nonfinite && r.first_bad == o.first_bad;
}
// The validity part alone: the fields every path grades on EVERY row, finite or not.
static bool oracle_validity_agrees(const struct MuseSelResult & r, const struct MuseSelOracle & o) {
    return r.nonfinite == o.nonfinite && r.first_bad == o.first_bad;
}

// PRNG row, finite and strictly spread (no ties): -1e6 + a 24-bit positive payload per value.
static void spread_row(std::vector<float> & r, int v, unsigned long long seed) {
    unsigned long long s = seed;
    r.assign((size_t) v, 0.0f);
    for (int i = 0; i < v; ++i) {
        const unsigned int w = (unsigned int) (sm64(s) >> 40);
        r[(size_t) i] = -1.0e6f + (float) w;
    }
}

static const unsigned int ZM = 0x80000000u;   // bit pattern of -0.0f
static const unsigned int ZP = 0x00000000u;   // bit pattern of +0.0f

// ---------- the oracle group: pure host, expectations as literals ----------
static void oracle_group() {
    std::printf("== oracle group (CPU): the accepted host rule, independent of the kernel ==\n");
    {   // C1
        std::vector<float> r(1024, -10.0f);
        r[600] = 3.5f; r[17] = 1.25f;
        struct MuseSelOracle o = muse_sel_oracle(r.data(), 1024);
        ok(o.best == 600 && o.second == 17 && o.score_word == word_of(3.5f) && o.second_word == word_of(1.25f) &&
               o.nonfinite == 0 && o.first_bad == ~(unsigned long long) 0,
           "C1 unique max: best 600, runner-up 17, exact words, nonfinite 0");
    }
    {   // C2
        const int V = 4096;
        const int pairs[][2] = {{0, 4095}, {255, 256}, {511, 512}, {1000, 1001}};
        bool all = true;
        for (auto & pr : pairs) {
            std::vector<float> r(V, -5.0f);
            r[pr[0]] = 2.0f; r[pr[1]] = 2.0f;
            struct MuseSelOracle o = muse_sel_oracle(r.data(), V);
            if (!(o.best == pr[0] && o.second == pr[1] && margin_words(o.score_word, o.second_word) == 0.0 &&
                  !std::signbit(margin_words(o.score_word, o.second_word)))) all = false;
        }
        ok(all, "C2 equal-best ties at (0,4095),(255,256),(511,512),(1000,1001): lower id wins, margin +0.0");
    }
    {   // C3
        std::vector<float> r(2048, -8.0f);
        r[10] = 9.0f; r[300] = 4.0f; r[900] = 4.0f; r[1000] = 4.0f;
        struct MuseSelOracle o = muse_sel_oracle(r.data(), 2048);
        ok(o.best == 10 && o.second == 300, "C3 runner-up tied at 300/900/1000: second is 300");
    }
    {   // C4
        std::vector<float> r(600, -1.0f);
        r[123] = -0.25f; r[456] = -0.5f;
        struct MuseSelOracle o = muse_sel_oracle(r.data(), 600);
        ok(o.best == 123 && o.second == 456 && margin_words(o.score_word, o.second_word) > 0.0,
           "C4 negative-only: least-negative wins, runner-up next, margin positive");
    }
    {   // C5 signed zeros over a strictly negative background, both sign placements, signed margin
        std::vector<float> r(1024, -1.0f);
        r[5] = -0.0f; r[900] = +0.0f;
        struct MuseSelOracle o = muse_sel_oracle(r.data(), 1024);
        const double m1 = margin_words(o.score_word, o.second_word);
        bool a = o.best == 5 && o.second == 900 && o.score_word == ZM && o.second_word == ZP &&
                 m1 == 0.0 && std::signbit(m1);                    // exactly -0.0
        std::vector<float> m(1024, -1.0f);
        m[5] = +0.0f; m[900] = -0.0f;
        struct MuseSelOracle o2 = muse_sel_oracle(m.data(), 1024);
        const double m2 = margin_words(o2.score_word, o2.second_word);
        bool b = o2.best == 5 && o2.second == 900 && o2.score_word == ZP && o2.second_word == ZM &&
                 m2 == 0.0 && !std::signbit(m2);                   // exactly +0.0
        std::vector<float> z(1024, +0.0f);                          // all equal: host picks ids 0 and 1
        struct MuseSelOracle o3 = muse_sel_oracle(z.data(), 1024);
        const double m3 = margin_words(o3.score_word, o3.second_word);
        bool c = o3.best == 0 && o3.second == 1 && o3.score_word == ZP && o3.second_word == ZP &&
                 m3 == 0.0 && !std::signbit(m3);
        ok(a && b && c, "C5 signed zeros: ids 5/900 both orders with signed margin -0.0/+0.0; all-zero row 0/1");
    }
    {   // C6 near ties: adjacent f32 neighbours, planted in both index orders
        std::vector<float> r(1024, -7.0f);
        const float hi = 0.5f, lo = std::nextafter(0.5f, 0.0f);
        r[700] = hi; r[300] = lo;
        struct MuseSelOracle o1 = muse_sel_oracle(r.data(), 1024);
        std::vector<float> q(1024, -7.0f);
        q[300] = hi; q[700] = lo;
        struct MuseSelOracle o2 = muse_sel_oracle(q.data(), 1024);
        ok(o1.best == 700 && o1.second == 300 && o2.best == 300 && o2.second == 700 &&
               margin_words(o1.score_word, o1.second_word) > 0.0,
           "C6 nextafter near-tie: the greater word wins whichever index carries it");
    }
    {   // C7
        std::vector<float> r(202048, -3.0f);
        r[202047] = 5.0f; r[202046] = 1.0f;
        struct MuseSelOracle o = muse_sel_oracle(r.data(), 202048);
        ok(o.best == 202047 && o.second == 202046 && o.score_word == word_of(5.0f) &&
               o.second_word == word_of(1.0f),
           "C7 unique last token at 202047 with runner-up 202046 in the partial final block");
    }
    {   // C8 oracle side: odd and wave-boundary sizes vs an independent SORT expectation
        const int sizes[] = {255, 256, 257, 2047, 2048, 2049, 8191, 8192, 8193, 202047, 202048, 202049};
        bool all = true;
        for (int v : sizes) {
            std::vector<float> r;
            spread_row(r, v, 0xB16B00B5ull ^ (unsigned long long) v);
            struct MuseSelOracle o = muse_sel_oracle(r.data(), v);
            std::vector<int> idx((size_t) v);
            for (int i = 0; i < v; ++i) idx[(size_t) i] = i;
            std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                if (r[(size_t) a] != r[(size_t) b]) return r[(size_t) a] > r[(size_t) b];
                return a < b;
            });
            if (!(o.best == idx[0] && o.second == idx[1])) all = false;
        }
        ok(all, "C8 odd/wave/vocab sizes 255..202049: scan matches an independent sort expectation");
    }
    {   // N1..N4 oracle side: exact same-block top-two literals (the host rule the device must reproduce)
        float two[2] = {2.0f, 1.0f};
        struct MuseSelOracle t = muse_sel_oracle(two, 2);
        bool p1 = t.best == 0 && t.second == 1 && t.score_word == word_of(2.0f) &&
                  t.second_word == word_of(1.0f) && margin_words(t.score_word, t.second_word) == 1.0;
        std::vector<float> r512(512, -100.0f);
        r512[5] = 10.0f; r512[6] = 9.0f; r512[300] = 1.0f;
        struct MuseSelOracle f = muse_sel_oracle(r512.data(), 512);
        bool p2 = f.best == 5 && f.second == 6 && margin_words(f.score_word, f.second_word) == 1.0;
        std::vector<float> r256(256, -9.0f);
        r256[10] = 3.0f; r256[11] = 3.0f;
        struct MuseSelOracle g = muse_sel_oracle(r256.data(), 256);
        bool p3 = g.best == 10 && g.second == 11 && margin_words(g.score_word, g.second_word) == 0.0 &&
                  !std::signbit(margin_words(g.score_word, g.second_word));
        std::vector<float> r2048(2048, -1.0f);
        r2048[10] = 7.0f; r2048[1000] = 7.0f; r2048[1500] = 7.0f;
        struct MuseSelOracle h = muse_sel_oracle(r2048.data(), 2048);
        bool p4 = h.best == 10 && h.second == 1000;
        std::vector<float> eq(257, 4.0f);
        struct MuseSelOracle i = muse_sel_oracle(eq.data(), 257);
        bool p5 = i.best == 0 && i.second == 1;
        ok(p1 && p2 && p3 && p4 && p5,
           "N1-N4 oracle: V=2 [2,1] -> 0/1; 512 10@5 9@6 -> 5/6 not 300; block tie 10/11; three-way 10/1000; all-eq 0/1");
    }
    {   // C10/N6 oracle side: the validity fields, including the same-block minimum-bad literal (1, never 128)
        std::vector<float> a(1024, 1.0f);
        a[0] = std::nanf("");
        struct MuseSelOracle oa = muse_sel_oracle(a.data(), 1024);
        std::vector<float> b(1024, 1.0f);
        b[0] = std::nanf(""); b[1023] = std::nanf("");
        struct MuseSelOracle ob = muse_sel_oracle(b.data(), 1024);
        std::vector<float> c(1024, -2.0f);
        c[700] = -INFINITY; c[900] = std::nanf("");
        struct MuseSelOracle oc = muse_sel_oracle(c.data(), 1024);
        std::vector<float> d(1024, -4.0f);
        d[10] = INFINITY;
        struct MuseSelOracle od = muse_sel_oracle(d.data(), 1024);
        std::vector<float> e(1024, 1.0f);
        e[1] = std::nanf(""); e[128] = -INFINITY;      // both inside the first 256-thread block's footprint
        struct MuseSelOracle oe = muse_sel_oracle(e.data(), 1024);
        std::vector<float> g(2048, 1.0f);
        g[5] = INFINITY; g[1800] = std::nanf("");       // cross-block
        struct MuseSelOracle og = muse_sel_oracle(g.data(), 2048);
        std::vector<float> hv(300, std::nanf(""));     // all invalid
        struct MuseSelOracle oh = muse_sel_oracle(hv.data(), 300);
        ok(oa.nonfinite == 1 && oa.first_bad == 0 && ob.nonfinite == 2 && ob.first_bad == 0 &&
               oc.nonfinite == 2 && oc.first_bad == 700 && od.nonfinite == 1 && od.first_bad == 10 &&
               oe.nonfinite == 2 && oe.first_bad == 1 && og.nonfinite == 2 && og.first_bad == 5 &&
               oh.nonfinite == 300 && oh.first_bad == 0,
           "C10/N6 oracle counts: 1@0; 2@0; 2@700; 1@10; bad at 1+128 -> 2@1 (min, not first-seen); cross 2@5; all 300@0");
    }
    {   // the oracle refuses its own invalid inputs by name
        bool threw = false, threw2 = false;
        try { muse_sel_oracle(nullptr, 10); } catch (const std::runtime_error & e) {
            threw = std::string(e.what()).rfind("muse-greedy-select:", 0) == 0;
        }
        try { float r[2] = {1, 2}; muse_sel_oracle(r, 1); } catch (const std::runtime_error & e) {
            threw2 = std::string(e.what()).rfind("muse-greedy-select:", 0) == 0;
        }
        ok(threw && threw2, "oracle refuses a null row and a one-value row by name");
    }
    {   // N8 (r3): muse_greedy_select's guard scope BEFORE any issue. Every case below throws during the
        // pure-host argument checks, so this runs on a machine with no device at all: the refusals are by
        // name, the caller's record is never written, no failure state moves, and failures counts exactly.
        struct MuseGreedySel s;
        s.scratch = (void *) (uintptr_t) 0xdeadbe00u;    // never dereferenced: every case throws before HIP
        s.scratch_bytes = muse_sel_scratch_bytes(MUSE_SEL_MAX_VOCAB) - 1;   // one byte short of any v
        s.result = (struct MuseSelResult *) (uintptr_t) 0xdeadbe01u;
        s.enabled = true;
        float dummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        struct MuseSelResult out;
        std::memset(&out, 0x77, sizeof out);
        const unsigned long long f0 = s.failures;
        bool all = true;
        int n_threw = 0;
        #define N8_EXPECT_THROW(call)                                                \
            do {                                                                     \
                bool t = false;                                                      \
                try { call; } catch (const std::runtime_error & e) {                 \
                    t = std::string(e.what()).rfind("muse-greedy-select:", 0) == 0;  \
                }                                                                    \
                if (t) ++n_threw; else all = false;                                  \
            } while (0)
        N8_EXPECT_THROW(muse_greedy_select(nullptr, dummy, 1024, nullptr, &out));
        {   void * sv = s.scratch; s.scratch = nullptr;
            N8_EXPECT_THROW(muse_greedy_select(&s, dummy, 1024, nullptr, &out)); s.scratch = sv; }
        {   struct MuseSelResult * rv = s.result; s.result = nullptr;
            N8_EXPECT_THROW(muse_greedy_select(&s, dummy, 1024, nullptr, &out)); s.result = rv; }
        N8_EXPECT_THROW(muse_greedy_select(&s, dummy, 1024, nullptr, nullptr));
        N8_EXPECT_THROW(muse_greedy_select(&s, nullptr, 1024, nullptr, &out));
        const int bad_v[4] = {0, 1, -7, (int) MUSE_SEL_MAX_VOCAB + 1};
        for (int i = 0; i < 4; ++i) N8_EXPECT_THROW(muse_greedy_select(&s, dummy, bad_v[i], nullptr, &out));
        N8_EXPECT_THROW(muse_greedy_select(&s, dummy, 1024, nullptr, &out));   // scratch one byte too small
        #undef N8_EXPECT_THROW
        struct MuseSelResult untouched;
        std::memset(&untouched, 0x77, sizeof untouched);
        ok(all && n_threw == 10 && std::memcmp(&out, &untouched, sizeof out) == 0 &&
               s.failures == f0 + 9 && !s.quarantined && s.first_error[0] == '\0' && s.d2h_bytes == 0,
           "N8 guard scope (r3): 10 pre-issue refusals by name (9 counted; a null workspace pointer cannot"
           " count), record untouched, no failure state moved");
    }
}

// ---------- the device group: the selector's record vs the oracle and the literals ----------
struct DevFixture {
    hipStream_t st = nullptr;
    struct MuseGreedySel sel;
    float * drow = nullptr;             // wide enough for the largest case row
    int drow_vals = 0;
};

static void dck(hipError_t e, const char * what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("device setup: ") + what + ": " +
                                                  hipGetErrorString(e));
}

// One device case on a FINITE row: upload, select, compare EVERY field to the oracle of the SAME host row.
static void dev_case(struct DevFixture & F, const char * name, const std::vector<float> & host_row, int v) {
    dck(hipMemcpyAsync(F.drow, host_row.data(), (size_t) v * sizeof(float), hipMemcpyHostToDevice, F.st),
        "upload case row");
    dck(hipStreamSynchronize(F.st), "upload case row");
    struct MuseSelResult r;
    std::memset(&r, 0, sizeof r);
    struct MuseSelOracle o = muse_sel_oracle(host_row.data(), v);
    bool threw = false;
    try { muse_greedy_select(&F.sel, F.drow, v, F.st, &r); } catch (const std::runtime_error & e) {
        threw = true;
        std::printf("     (%s threw: %s)\n", name, e.what());
    }
    ok(!threw && oracle_record_agrees(r, o), name);
}

// One device case on a POISONED row: grade the validity fields against the oracle and the candidate
// exclusion contract (no non-finite word may occupy a slot; all-invalid returns -1/-1). The winner IDS are
// not graded against the oracle there - the oracle mirrors the host raw scan, the device excludes poison by
// contract, and the row is refused for feeding either way.
static void dev_poison_case(struct DevFixture & F, const char * name, const std::vector<float> & host_row, int v) {
    dck(hipMemcpyAsync(F.drow, host_row.data(), (size_t) v * sizeof(float), hipMemcpyHostToDevice, F.st),
        "upload poison row");
    dck(hipStreamSynchronize(F.st), "upload poison row");
    struct MuseSelResult r;
    std::memset(&r, 0, sizeof r);
    struct MuseSelOracle o = muse_sel_oracle(host_row.data(), v);
    muse_greedy_select(&F.sel, F.drow, v, F.st, &r);
    const bool words_finite = word_is_finite(r.score_word) && (r.second < 0 || word_is_finite(r.second_word));
    const bool all_bad_shape = o.nonfinite == (unsigned long long) v && r.best == -1 && r.second == -1;
    ok(oracle_validity_agrees(r, o) && r.nonfinite != 0 && words_finite &&
           (o.nonfinite != (unsigned long long) v || all_bad_shape),
       name);
}

// ---- C13 (r3, r4): the stage fault hook that drives the failure contract through the PRODUCTION code.
// A forced failure replaces only a stage's REPORTED answer (the stage itself still runs for real), so what
// is graded is the selector's state machine at each transition: who may reuse the workspace, who must not,
// what a refusal quotes, and what teardown may free. Flags are armed per subcase and reset between them.
// (Forced answers use hipErrorLaunchFailure / hipErrorInvalidValue: both are real hipError_t enumerators.
// An earlier draft named hipErrorExecutionFailed, which is CUDA's name and does not exist in HIP; caught
// by the pinned-container hipcc syntax pass, preserved as logs/hipcc-syntax-r3-attempt1.log.)
static bool c13_fail_scan = false, c13_fail_combine = false, c13_fail_copy = false;
static bool c13_fail_next_sync = false, c13_fail_all_sync = false, c13_fail_drain = false;
static bool c13_fail_teardown = false;
static int c13_sync_seen = 0;
static hipError_t c13_hook(int stage, int call_index) {
    (void) call_index;
    switch (stage) {
        case MUSE_SEL_STAGE_SCAN_LAUNCH:    if (c13_fail_scan) return hipErrorInvalidValue; break;
        case MUSE_SEL_STAGE_COMBINE_LAUNCH: if (c13_fail_combine) return hipErrorInvalidValue; break;
        case MUSE_SEL_STAGE_READBACK_COPY:  if (c13_fail_copy) return hipErrorInvalidValue; break;
        case MUSE_SEL_STAGE_SYNC:
            ++c13_sync_seen;
            if (c13_fail_all_sync || (c13_fail_next_sync && c13_sync_seen == 1)) return hipErrorLaunchFailure;
            break;
        case MUSE_SEL_STAGE_DRAIN:          if (c13_fail_drain) return hipErrorLaunchFailure; break;
        case MUSE_SEL_STAGE_TEARDOWN_SYNC:  if (c13_fail_teardown) return hipErrorLaunchFailure; break;
        default: break;
    }
    return hipSuccess;
}
static void c13_reset(void) {
    c13_fail_scan = c13_fail_combine = c13_fail_copy = false;
    c13_fail_next_sync = c13_fail_all_sync = c13_fail_drain = false;
    c13_fail_teardown = false;
    c13_sync_seen = 0;
}

static void device_group() {
    std::printf("== device group: the selector's record vs the oracle and the literals ==\n");
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("SETUP-FAIL no usable HIP device is present: the device group cannot run; the oracle "
                    "group's results are host-only evidence and do not grade the kernel\n");
        ++g_fail;
        return;
    }
    struct DevFixture F;
    struct MuseGreedySel W;   // C13's separate workspace (freed in the cleanup below, whatever happened)
    try {
        dck(hipStreamCreateWithFlags(&F.st, hipStreamNonBlocking), "stream create");
        F.drow_vals = 202049;
        dck(hipMalloc((void **) &F.drow, (size_t) F.drow_vals * sizeof(float)), "row alloc");
        F.sel.scratch_bytes = muse_sel_scratch_bytes(MUSE_SEL_MAX_VOCAB);
        dck(hipMalloc(&F.sel.scratch, F.sel.scratch_bytes), "scratch alloc");
        dck(hipMalloc((void **) &F.sel.result, sizeof(struct MuseSelResult)), "result alloc");
        F.sel.enabled = true;

        {   // C1 device
            std::vector<float> r(1024, -10.0f);
            r[600] = 3.5f; r[17] = 1.25f;
            dev_case(F, "C1 device: best 600, runner-up 17, exact words, nonfinite 0", r, 1024);
        }
        {   // C2 device: ties across lane, wave and block boundaries, exact ids AND +0.0 margin
            const int V = 4096;
            const int pairs[][2] = {{0, 4095}, {255, 256}, {511, 512}, {1000, 1001}};
            bool all = true;
            for (auto & pr : pairs) {
                std::vector<float> r(V, -5.0f);
                r[pr[0]] = 2.0f; r[pr[1]] = 2.0f;
                dck(hipMemcpyAsync(F.drow, r.data(), (size_t) V * sizeof(float), hipMemcpyHostToDevice, F.st),
                    "upload tie row");
                dck(hipStreamSynchronize(F.st), "upload tie row");
                struct MuseSelResult res;
                muse_greedy_select(&F.sel, F.drow, V, F.st, &res);
                const double m = margin_words(res.score_word, res.second_word);
                if (!oracle_record_agrees(res, muse_sel_oracle(r.data(), V)) || res.best != pr[0] ||
                    res.second != pr[1] || m != 0.0 || std::signbit(m)) all = false;
            }
            ok(all, "C2 device: every equal-best tie selects the lower id and the other tied id, margin +0.0");
        }
        {   // C3 device
            std::vector<float> r(2048, -8.0f);
            r[10] = 9.0f; r[300] = 4.0f; r[900] = 4.0f; r[1000] = 4.0f;
            dev_case(F, "C3 device: runner-up tied at 300/900/1000 resolves to 300", r, 2048);
        }
        {   // C4 + C5 device
            std::vector<float> r(600, -1.0f);
            r[123] = -0.25f; r[456] = -0.5f;
            dev_case(F, "C4 device: negative-only row selects 123 then 456", r, 600);
            std::vector<float> z(1024, -1.0f);
            z[5] = -0.0f; z[900] = +0.0f;
            struct MuseSelResult rz;
            dck(hipMemcpyAsync(F.drow, z.data(), 1024 * 4, hipMemcpyHostToDevice, F.st), "u z");
            dck(hipStreamSynchronize(F.st), "u z");
            muse_greedy_select(&F.sel, F.drow, 1024, F.st, &rz);
            const double mz = margin_words(rz.score_word, rz.second_word);
            ok(rz.best == 5 && rz.second == 900 && rz.score_word == ZM && rz.second_word == ZP &&
                   mz == 0.0 && std::signbit(mz),
               "C5 device: -0 at 5, +0 at 900 -> ids 5/900, words 0x80000000/0x00000000, margin -0.0");
            std::vector<float> z2(1024, -1.0f);
            z2[5] = +0.0f; z2[900] = -0.0f;
            struct MuseSelResult rz2;
            dck(hipMemcpyAsync(F.drow, z2.data(), 1024 * 4, hipMemcpyHostToDevice, F.st), "u z2");
            dck(hipStreamSynchronize(F.st), "u z2");
            muse_greedy_select(&F.sel, F.drow, 1024, F.st, &rz2);
            const double mz2 = margin_words(rz2.score_word, rz2.second_word);
            ok(rz2.best == 5 && rz2.second == 900 && rz2.score_word == ZP && rz2.second_word == ZM &&
                   mz2 == 0.0 && !std::signbit(mz2),
               "C5 device mirrored: +0 at 5, -0 at 900 -> same ids, margin +0.0");
            std::vector<float> za(1024, +0.0f);
            dev_case(F, "C5 device all-zero row: ids 0 and 1, margin +0.0 (via oracle equality)", za, 1024);
        }
        {   // C6 + C7 device
            std::vector<float> r(1024, -7.0f);
            const float hi = 0.5f, lo = std::nextafter(0.5f, 0.0f);
            r[700] = hi; r[300] = lo;
            dev_case(F, "C6 device: nextafter near-tie selects 700 (the greater word)", r, 1024);
            std::vector<float> t(202048, -3.0f);
            t[202047] = 5.0f; t[202046] = 1.0f;
            dev_case(F, "C7 device: max 202047 with runner-up 202046 in the partial final block", t, 202048);
        }
        {   // C8 device: odd and wave-boundary sizes, full-record equality
            const int sizes[] = {255, 256, 257, 2047, 2048, 2049, 8191, 8192, 8193, 202047, 202048, 202049};
            bool all = true;
            for (int v : sizes) {
                std::vector<float> r;
                spread_row(r, v, 0xB16B00B5ull ^ (unsigned long long) v);
                dck(hipMemcpyAsync(F.drow, r.data(), (size_t) v * sizeof(float), hipMemcpyHostToDevice, F.st),
                    "upload sized row");
                dck(hipStreamSynchronize(F.st), "upload sized row");
                struct MuseSelResult res;
                muse_greedy_select(&F.sel, F.drow, v, F.st, &res);
                if (!oracle_record_agrees(res, muse_sel_oracle(r.data(), v))) all = false;
            }
            ok(all, "C8 device: all twelve odd/wave/vocab rows match the oracle field for field");
        }
        {   // N1 device: the exact same-block pair the r1 kernel lost - literals, not just oracle equality
            std::vector<float> two = {2.0f, 1.0f};
            struct MuseSelResult r2;
            dck(hipMemcpyAsync(F.drow, two.data(), 2 * 4, hipMemcpyHostToDevice, F.st), "u two");
            dck(hipStreamSynchronize(F.st), "u two");
            muse_greedy_select(&F.sel, F.drow, 2, F.st, &r2);
            bool p1 = r2.best == 0 && r2.second == 1 && r2.score_word == word_of(2.0f) &&
                      r2.second_word == word_of(1.0f) && margin_words(r2.score_word, r2.second_word) == 1.0;
            std::vector<float> r512(512, -100.0f);
            r512[5] = 10.0f; r512[6] = 9.0f; r512[300] = 1.0f;
            dck(hipMemcpyAsync(F.drow, r512.data(), 512 * 4, hipMemcpyHostToDevice, F.st), "u 512");
            dck(hipStreamSynchronize(F.st), "u 512");
            struct MuseSelResult r5;
            muse_greedy_select(&F.sel, F.drow, 512, F.st, &r5);
            bool p2 = r5.best == 5 && r5.second == 6 && r5.score_word == word_of(10.0f) &&
                      r5.second_word == word_of(9.0f) && margin_words(r5.score_word, r5.second_word) == 1.0;
            ok(p1 && p2, "N1 device: V=2 [2,1] -> 0/1 margin +1.0; 512 top-two 5/6 (not 300) margin +1.0");
        }
        {   // N2 + N3 + N4 device: same-block tie, three-way tie, all-equal - literals
            std::vector<float> r256(256, -9.0f);
            r256[10] = 3.0f; r256[11] = 3.0f;
            struct MuseSelResult ra;
            dck(hipMemcpyAsync(F.drow, r256.data(), 256 * 4, hipMemcpyHostToDevice, F.st), "u 256");
            dck(hipStreamSynchronize(F.st), "u 256");
            muse_greedy_select(&F.sel, F.drow, 256, F.st, &ra);
            const double ma = margin_words(ra.score_word, ra.second_word);
            bool p1 = ra.best == 10 && ra.second == 11 && ma == 0.0 && !std::signbit(ma);
            std::vector<float> r2048(2048, -1.0f);
            r2048[10] = 7.0f; r2048[1000] = 7.0f; r2048[1500] = 7.0f;
            struct MuseSelResult rb;
            dck(hipMemcpyAsync(F.drow, r2048.data(), 2048 * 4, hipMemcpyHostToDevice, F.st), "u 2048");
            dck(hipStreamSynchronize(F.st), "u 2048");
            muse_greedy_select(&F.sel, F.drow, 2048, F.st, &rb);
            bool p2 = rb.best == 10 && rb.second == 1000;
            std::vector<float> eq(257, 4.0f);
            struct MuseSelResult rc;
            dck(hipMemcpyAsync(F.drow, eq.data(), 257 * 4, hipMemcpyHostToDevice, F.st), "u eq");
            dck(hipStreamSynchronize(F.st), "u eq");
            muse_greedy_select(&F.sel, F.drow, 257, F.st, &rc);
            const double mc = margin_words(rc.score_word, rc.second_word);
            bool p3 = rc.best == 0 && rc.second == 1 && mc == 0.0 && !std::signbit(mc);
            ok(p1 && p2 && p3, "N2/N3/N4 device: 256 tie 10/11 margin +0.0; three-way 10/1000; all-equal 0/1 +0.0");
        }
        {   // N5 device: planted top-two straddling the block-stride wrap at 255/256/257 - literals
            bool all = true;
            const int vs[] = {255, 256, 257};
            for (int v : vs) {
                std::vector<float> r((size_t) v, -2.0f);
                r[1] = 8.0f; r[v - 2] = 6.0f;              // winner near the front, runner-up near the tail
                dck(hipMemcpyAsync(F.drow, r.data(), (size_t) v * 4, hipMemcpyHostToDevice, F.st), "u wrap");
                dck(hipStreamSynchronize(F.st), "u wrap");
                struct MuseSelResult res;
                muse_greedy_select(&F.sel, F.drow, v, F.st, &res);
                if (!(res.best == 1 && res.second == v - 2 && res.score_word == word_of(8.0f) &&
                      res.second_word == word_of(6.0f) && margin_words(res.score_word, res.second_word) == 2.0))
                    all = false;
            }
            ok(all, "N5 device: top two (1, V-2) exact with margin +2.0 at V=255, 256 and 257");
        }
        {   // C9: static refusals AND runtime proof nothing launched (sentinel-filled scratch + device slot)
            dck(hipMemsetD8(F.sel.scratch, 0x5A, F.sel.scratch_bytes), "poison scratch");
            dck(hipMemsetD8(F.sel.result, 0x5B, sizeof(struct MuseSelResult)), "poison device result slot");
            struct MuseSelResult slot;
            std::memset(&slot, 0, sizeof slot);
            slot.nonfinite = 0x5E5E5E5E5E5E5E5Eull;        // sentinel: a completed selection overwrites it
            const unsigned long long d2h_before = F.sel.d2h_bytes;
            int vbad[] = {0, 1, -7, MUSE_SEL_MAX_VOCAB + 1};
            bool threw_all = true;
            for (int v : vbad) {
                bool t = false;
                try { muse_greedy_select(&F.sel, F.drow, v, F.st, &slot); } catch (const std::runtime_error & e) {
                    t = std::string(e.what()).rfind("muse-greedy-select:", 0) == 0;
                }
                if (!t) threw_all = false;
            }
            bool tn = false, ts = false, tt = false;
            try { muse_greedy_select(&F.sel, nullptr, 1024, F.st, &slot); } catch (const std::runtime_error & e) {
                tn = std::string(e.what()).rfind("muse-greedy-select:", 0) == 0;
            }
            struct MuseGreedySel noscratch; noscratch.result = F.sel.result; noscratch.enabled = true;
            try { muse_greedy_select(&noscratch, F.drow, 1024, F.st, &slot); } catch (const std::runtime_error & e) {
                ts = std::string(e.what()).rfind("muse-greedy-select:", 0) == 0;
            }
            struct MuseGreedySel tiny = F.sel; tiny.scratch_bytes = F.sel.scratch_bytes - 1;
            try { muse_greedy_select(&tiny, F.drow, 1024, F.st, &slot); } catch (const std::runtime_error & e) {
                tt = std::string(e.what()).rfind("muse-greedy-select:", 0) == 0;
            }
            ok(threw_all && tn && ts && tt,
               "C9 static guard: v={0,1,-7,max+1}, null row, null scratch, short scratch each throw by name");
            // Runtime evidence, distinct from the static guard above: read the device buffers back. Had any
            // scan block run it would have written its candidate slot (blocks cover indices 0..grid-1
            // contiguously); had the combine run it would have written the 32-byte slot. Both are sentinel.
            std::vector<unsigned char> sb(F.sel.scratch_bytes), rb(sizeof(struct MuseSelResult));
            dck(hipMemcpy(sb.data(), (const void *) F.sel.scratch, F.sel.scratch_bytes, hipMemcpyDeviceToHost),
                "read scratch back");
            dck(hipMemcpy(rb.data(), (const void *) F.sel.result, sizeof(struct MuseSelResult), hipMemcpyDeviceToHost),
                "read slot back");
            bool sc_untouched = true, sl_untouched = true;
            for (size_t i = 0; i < sb.size(); ++i) if (sb[i] != 0x5A) sc_untouched = false;
            for (size_t i = 0; i < rb.size(); ++i) if (rb[i] != 0x5B) sl_untouched = false;
            ok(sc_untouched && sl_untouched,
               "C9 runtime proof: device scratch (0x5A) and result slot (0x5B) survived every invalid call - nothing launched");
            ok(slot.nonfinite == 0x5E5E5E5E5E5E5E5Eull && F.sel.d2h_bytes == d2h_before &&
                   !muse_sel_selectable(1) && muse_sel_selectable(2) && muse_sel_scratch_bytes(1) == 0 &&
                   muse_sel_scratch_bytes(202048) != 0,
               "C9 host slot sentinel intact, d2h counter unmoved, size predicates agree with the refusals");
        }
        {   // C10 device: poisoned rows - validity exact, poison never a candidate, all-invalid -1/-1
            std::vector<float> a(1024, 1.0f);  a[0] = std::nanf("");
            dev_poison_case(F, "C10 device: NaN at 0 -> count 1 first 0, no poison word in a slot", a, 1024);
            std::vector<float> b(1024, 1.0f);  b[0] = std::nanf(""); b[1023] = std::nanf("");
            dev_poison_case(F, "C10 device: NaN at first and last -> count 2 first 0", b, 1024);
            std::vector<float> c(1024, -2.0f); c[700] = -INFINITY; c[900] = std::nanf("");
            dev_poison_case(F, "C10 device: -inf at 700 + NaN at 900 -> count 2 first 700", c, 1024);
            std::vector<float> d(1024, -4.0f); d[10] = INFINITY;
            dev_poison_case(F, "C10 device: +inf in a negative row -> count 1 first 10", d, 1024);
            std::vector<float> e(1024, 1.0f);  e[1] = std::nanf(""); e[128] = -INFINITY;
            dev_poison_case(F, "C10/N6 device: bad at 1 AND 128 of one block -> first 1 (minimum, not 128)", e, 1024);
            std::vector<float> g(2048, 1.0f);  g[5] = INFINITY; g[1800] = std::nanf("");
            dev_poison_case(F, "C10 device: cross-block bad at 5 and 1800 -> count 2 first 5", g, 2048);
            std::vector<float> hv(300, std::nanf(""));
            dev_poison_case(F, "C10 device: all-invalid row -> count 300 first 0, best and second -1", hv, 300);
        }
        {   // C11: one workspace, three different rows back to back, then a repeat
            std::vector<float> wide; spread_row(wide, 202048, 12345);
            std::vector<float> smallr(300, -1.0f); smallr[299] = 0.5f; smallr[3] = 0.25f;
            std::vector<float> pois(300, -1.0f); pois[7] = std::nanf("");
            struct MuseSelResult r1, r2, r3, r2b;
            dck(hipMemcpyAsync(F.drow, wide.data(), 202048 * 4, hipMemcpyHostToDevice, F.st), "u1");
            dck(hipStreamSynchronize(F.st), "u1");
            muse_greedy_select(&F.sel, F.drow, 202048, F.st, &r1);
            dck(hipMemcpyAsync(F.drow, smallr.data(), 300 * 4, hipMemcpyHostToDevice, F.st), "u2");
            dck(hipStreamSynchronize(F.st), "u2");
            muse_greedy_select(&F.sel, F.drow, 300, F.st, &r2);
            dck(hipMemcpyAsync(F.drow, pois.data(), 300 * 4, hipMemcpyHostToDevice, F.st), "u3");
            dck(hipStreamSynchronize(F.st), "u3");
            muse_greedy_select(&F.sel, F.drow, 300, F.st, &r3);
            dck(hipMemcpyAsync(F.drow, smallr.data(), 300 * 4, hipMemcpyHostToDevice, F.st), "u4");
            dck(hipStreamSynchronize(F.st), "u4");
            muse_greedy_select(&F.sel, F.drow, 300, F.st, &r2b);
            const bool each = oracle_record_agrees(r1, muse_sel_oracle(wide.data(), 202048)) &&
                              oracle_record_agrees(r2, muse_sel_oracle(smallr.data(), 300)) &&
                              oracle_validity_agrees(r3, muse_sel_oracle(pois.data(), 300)) &&
                              r3.nonfinite != 0 && word_is_finite(r3.score_word) &&
                              std::memcmp(&r2, &r2b, sizeof r2) == 0;
            ok(each, "C11 one workspace across wide/tiny/poisoned rows then a repeat: no stale field survives");
        }
        {   // C12: the readback bound
            const unsigned long long before = F.sel.d2h_bytes;
            std::vector<float> r(1024, -1.0f); r[5] = 1.0f; r[6] = 0.5f;
            dev_case(F, "C12 device: a selection completes for the transfer check", r, 1024);
            ok(muse_sel_d2h_bytes() == sizeof(struct MuseSelResult) && sizeof(struct MuseSelResult) == 32 &&
                   F.sel.d2h_bytes - before == 32 && (size_t) 202048 * 4 == 808192,
               "C12 readback: 32 bytes per selection recorded; the eager step transfer was 808192");
        }

        {   // C13 (r3): the fault-path transitions, on a SEPARATE workspace so everything graded above
            // stays untouched. Fresh scratch + result slot; the stream and row memory of F are idle here.
            dck(hipMalloc(&W.scratch, muse_sel_scratch_bytes(MUSE_SEL_MAX_VOCAB)), "C13 scratch alloc");
            W.scratch_bytes = muse_sel_scratch_bytes(MUSE_SEL_MAX_VOCAB);
            dck(hipMalloc((void **) &W.result, sizeof(struct MuseSelResult)), "C13 slot alloc");
            W.enabled = true;
            std::vector<float> row(1024, -1.0f); row[5] = 1.0f; row[6] = 0.5f;
            const struct MuseSelOracle row_o = muse_sel_oracle(row.data(), 1024);
            auto upload = [&]() {
                dck(hipMemcpyAsync(F.drow, row.data(), 1024 * sizeof(float), hipMemcpyHostToDevice, F.st), "C13 up");
                dck(hipStreamSynchronize(F.st), "C13 up");
            };
            auto fill_scratch = [&](unsigned char b) {
                dck(hipMemsetAsync(W.scratch, (int) b, W.scratch_bytes, F.st), "C13 fill");
                dck(hipStreamSynchronize(F.st), "C13 fill");
            };
            auto scratch_is = [&](unsigned char b) {
                std::vector<unsigned char> buf(W.scratch_bytes);
                dck(hipMemcpyAsync(buf.data(), (const void *) W.scratch, W.scratch_bytes,
                                   hipMemcpyDeviceToHost, F.st), "C13 rd");
                dck(hipStreamSynchronize(F.st), "C13 rd");
                for (size_t i = 0; i < buf.size(); ++i) if (buf[i] != b) return false;
                return true;
            };
            auto sentinel_out = [](struct MuseSelResult & o) { std::memset(&o, 0x77, sizeof o); };
            auto out_untouched = [](const struct MuseSelResult & o) {
                struct MuseSelResult s; std::memset(&s, 0x77, sizeof s);
                return std::memcmp(&o, &s, sizeof o) == 0;
            };
            muse_sel_set_fault_hook(c13_hook);
            upload();

            {   // C13a: a pre-existing HIP error is NAMED as pre-existing, refused before issue (scratch
                // sentinel proves nothing launched), and the FOLLOWING call still succeeds normally.
                c13_reset();
                fill_scratch(0x5C);
                const hipError_t bad = hipMemcpyAsync(nullptr, nullptr, 4, hipMemcpyHostToDevice, F.st);
                const bool sticky_setup = (bad != hipSuccess);
                struct MuseSelResult out; sentinel_out(out);
                const unsigned long long f0 = W.failures;
                bool named = false;
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &out); }
                catch (const std::runtime_error & e) {
                    named = std::string(e.what()).find("existed before this call") != std::string::npos;
                }
                const bool held = sticky_setup && named && scratch_is(0x5C) && out_untouched(out) &&
                                  !W.quarantined && W.failures == f0 + 1;
                struct MuseSelResult good; bool clean_ok = false;
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &good);
                      clean_ok = oracle_record_agrees(good, row_o); } catch (const std::runtime_error &) {}
                ok(held && clean_ok && !W.quarantined,
                   "C13a pre-existing error: named and refused before issue (scratch untouched, no quarantine),"
                   " next selection exact");
            }
            {   // C13b: the sequence's own sync REPORTS failure, the post-failure drain proves completion:
                // message says completion was proven, no quarantine, out unwritten, next selection exact.
                c13_reset(); c13_fail_next_sync = true;
                struct MuseSelResult out; sentinel_out(out);
                const unsigned long long f0 = W.failures;
                bool named = false;
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &out); }
                catch (const std::runtime_error & e) {
                    const std::string w = e.what();
                    named = w.find("stream synchronize") != std::string::npos &&
                            w.find("proved completion") != std::string::npos &&
                            w.find("stays usable") != std::string::npos;
                }
                const bool held = named && out_untouched(out) && !W.quarantined && W.failures == f0 + 1;
                struct MuseSelResult good; bool reuse_ok = false;
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &good);
                      reuse_ok = oracle_record_agrees(good, row_o); } catch (const std::runtime_error &) {}
                ok(held && reuse_ok && !W.quarantined,
                   "C13b forced sync failure + proven drain: usable workspace, exact reuse, out never written");
            }
            {   // C13c/d/e: forced scan / combine / copy reports - each fails the call, the drain proves
                // completion (nothing else was outstanding), the workspace stays usable for the next call.
                bool all = true;
                const char * stages[3] = { "scan launch", "combine launch", "readback copy" };
                for (int k = 0; k < 3; ++k) {
                    c13_reset();
                    if (k == 0) c13_fail_scan = true;
                    if (k == 1) c13_fail_combine = true;
                    if (k == 2) c13_fail_copy = true;
                    struct MuseSelResult out; sentinel_out(out);
                    const unsigned long long f0 = W.failures;
                    bool named = false;
                    try { muse_greedy_select(&W, F.drow, 1024, F.st, &out); }
                    catch (const std::runtime_error & e) {
                        const std::string w = e.what();
                        named = w.find(stages[k]) != std::string::npos &&
                                w.find("proved completion") != std::string::npos;
                    }
                    c13_reset();
                    struct MuseSelResult good; bool reuse_ok = false;
                    try { muse_greedy_select(&W, F.drow, 1024, F.st, &good);
                          reuse_ok = oracle_record_agrees(good, row_o); } catch (const std::runtime_error &) {}
                    if (!named || !out_untouched(out) || W.quarantined || W.failures != f0 + 1 || !reuse_ok)
                        all = false;
                }
                c13_reset();
                ok(all, "C13c/d/e forced scan, combine and copy failures: each refused with completion"
                        " proven, workspace usable again, out never written");
            }
            {   // C13f: sync AND drain report failure - the quarantining transition. first_error kept; every
                // later call refused BEFORE anything is launched (scratch sentinel intact) and WITHOUT any
                // D2H advance (r4: the next-request block is proven launch-free and transfer-free).
                c13_reset(); c13_fail_all_sync = true; c13_fail_drain = true;
                struct MuseSelResult out; sentinel_out(out);
                const unsigned long long f0 = W.failures, d0 = W.d2h_bytes;
                bool named = false;
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &out); }
                catch (const std::runtime_error & e) {
                    const std::string w = e.what();
                    named = w.find("QUARANTINED") != std::string::npos &&
                            w.find("stream synchronize") != std::string::npos;
                }
                const bool quarantined_now = W.quarantined && W.first_error[0] != '\0';
                fill_scratch(0xA7);                       // sentinel for the refused call's no-side-effect check
                struct MuseSelResult out2; sentinel_out(out2);
                bool refused_named = false;
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &out2); }
                catch (const std::runtime_error & e) {
                    refused_named = std::string(e.what()).find("quarantined") != std::string::npos;
                }
                ok(named && quarantined_now && refused_named && scratch_is(0xA7) &&
                       out_untouched(out) && out_untouched(out2) && W.failures == f0 + 2 &&
                       W.d2h_bytes == d0,
                   "C13f sync+drain failure: QUARANTINED with first_error kept; later call refused before issue"
                   " (scratch untouched), no output record written, no D2H advance");
            }
            {   // C13h (r4): the quarantine lifts ONLY on proven completion, and ONLY when asked. With the
                // forced failures still armed, muse_sel_try_recover reports unproven (0), the workspace stays
                // quarantined, and the following call is again refused with no launch (sentinel) and no D2H.
                // With them cleared - the real stream was never poisoned, the hook only forces REPORTED
                // answers - the same call proves completion (1), lifts the quarantine, keeps first_error as
                // provenance, and the next selection is exact. This is the "recovery is proven" branch the
                // production request-refusal waits for; nothing calls it automatically.
                c13_reset();                                              // real stream healthy: lift C13f's
                (void) muse_sel_try_recover(&W, F.st);                    // quarantine with a PROVEN drain
                c13_fail_all_sync = true; c13_fail_drain = true;          // and re-issue into a REAL quarantine
                struct MuseSelResult out; sentinel_out(out);
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &out); } catch (const std::runtime_error &) {}
                const bool q_now = W.quarantined;
                fill_scratch(0x6B);
                const unsigned long long d0 = W.d2h_bytes;
                const int r0 = muse_sel_try_recover(&W, F.st);      // still forced: must report UNPROVEN
                const bool stayed_q = W.quarantined;
                struct MuseSelResult out2; sentinel_out(out2);
                bool refused = false;
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &out2); }
                catch (const std::runtime_error & e) {
                    refused = std::string(e.what()).find("quarantined") != std::string::npos;
                }
                const bool sc_untouched = scratch_is(0x6B);
                const unsigned long long d1 = W.d2h_bytes;
                c13_reset();                                        // real stream healthy: lift the forces
                const int r1 = muse_sel_try_recover(&W, F.st);      // proven drain lifts the quarantine
                struct MuseSelResult good; bool exact = false;
                try { muse_greedy_select(&W, F.drow, 1024, F.st, &good);
                      exact = oracle_record_agrees(good, row_o); } catch (const std::runtime_error &) {}
                ok(q_now && r0 == 0 && stayed_q && refused && sc_untouched && out_untouched(out2) &&
                       d1 == d0 && r1 == 1 && !W.quarantined && W.first_error[0] != '\0' && exact,
                   "C13h recovery: forced drain keeps the quarantine (refusal, no launch, no D2H); a proven"
                   " drain lifts it, first_error kept, and the next selection is exact");
            }
            {   // C13g: teardown frees ONLY after its own drain is proven; an undrainable workspace is
                // deliberately leaked and counted - ALL THREE targets (scratch, result slot, heap landing
                // pad, r4) keep their pointers and their allocations, so nothing an outstanding kernel could
                // still touch is released - then freed on the next teardown that can prove drain.
                c13_reset(); c13_fail_teardown = true;
                const unsigned long long l0 = muse_sel_teardown_leaks();
                const void * pad0 = W.result_host;      // created by the selections above; must survive leaked teardown
                const enum MuseSelTeardown t1 = muse_sel_workspace_teardown(&W, F.st);
                const bool leaked = t1 == MUSE_SEL_TEARDOWN_LEAKED_UNDRAINED && W.scratch != nullptr &&
                                    W.result != nullptr && W.result_host == pad0 && pad0 != nullptr &&
                                    muse_sel_teardown_leaks() == l0 + 1;
                c13_reset();
                const enum MuseSelTeardown t2 = muse_sel_workspace_teardown(&W, F.st);
                ok(leaked && t2 == MUSE_SEL_TEARDOWN_FREED && W.scratch == nullptr && W.result == nullptr &&
                       W.result_host == nullptr && muse_sel_teardown_leaks() == l0 + 1,
                   "C13g teardown: buffers freed only on a proven drain; the undrainable case leaked all three"
                   " (pad included, outliving the object), counted, then freed");
            }
            muse_sel_set_fault_hook(nullptr);
        }
    } catch (const std::runtime_error & e) {
        std::printf("SETUP-ABORT device group stopped: %s\n", e.what());
        ++g_fail;
    }
    muse_sel_set_fault_hook(nullptr);
    if (W.result) hipFree(W.result);
    if (W.scratch) hipFree(W.scratch);
    if (F.sel.result) hipFree(F.sel.result);
    if (F.sel.scratch) hipFree(F.sel.scratch);
    if (F.drow) hipFree(F.drow);
    if (F.st) hipStreamDestroy(F.st);
}

static void retention_unit_group() {
    // N9 (BL-117.3 r5): verify nonthrowing per-handle buffer retention without any device or heap allocation.
    struct MuseGreedySel a, b;
    int d1 = 1, d2 = 2, d3 = 3, d4 = 4;
    void * p1 = &d1, * p2 = &d2, * p3 = &d3, * p4 = &d4;
    size_t n1 = 16, n2 = 32, n3 = 48, n4 = 64;
    static_assert(noexcept(muse_sel_retain_buf(&a, p1, n1)), "muse_sel_retain_buf must be noexcept");
    muse_sel_retain_buf(&a, p1, n1);
    muse_sel_retain_buf(&a, p2, n2);
    muse_sel_retain_buf(&a, p3, n3);
    muse_sel_retain_buf(&a, p4, n4);
    ok(p1 == nullptr && p2 == nullptr && p3 == nullptr && p4 == nullptr &&
           n1 == 0 && n2 == 0 && n3 == 0 && n4 == 0 &&
           a.held_buf_count == 3 && a.held_bufs[0] == &d1 && a.held_bufs[1] == &d2 && a.held_bufs[2] == &d3 &&
           b.held_buf_count == 0 && b.held_bufs[0] == nullptr,
       "N9 per-handle noexcept retention: detaches caller DevBufs allocation-free, isolates handles, caps cleanly");
}

int main(int argc, char ** argv) {
    const bool cpu_only = argc > 1 && !std::strcmp(argv[1], "--cpu");
    oracle_group();
    retention_unit_group();
    if (!cpu_only) device_group();
    std::printf("[TOTAL] mode=%s groups=C1..C13,N1..N8 checks=%d failures=%d\n", cpu_only ? "cpu" : "cpu+device",
                g_pass + g_fail, g_fail);
    return g_fail == 0 ? 0 : 1;
}
