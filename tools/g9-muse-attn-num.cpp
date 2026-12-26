// BL-118.2: numerical parity for the Muse DFlash-2 attention component.
//
// WHAT THIS TESTS, AND WHAT IT DELIBERATELY DOES NOT.
//
// The reference below reproduces what DflashMuse::muse_attn and k_dm_attn ACTUALLY compute, in
// double precision:
//   - an UNSCALED dot product. k_dm_attn computes q.k with no 1/sqrt(HD) factor; its own comment
//     says "no scale factor: the full pass applies its own". The scale is therefore verified as a
//     COMPOSITION property (pre-scale q and the result must equal mathematically-scaled attention),
//     not as something inside this kernel.
//   - a SYMMETRIC, NON-CAUSAL window: qp - WIN < kp < qp + WIN, strict on both sides, where
//     qp = pos + r is the block row's own absolute position. A row sees keys on BOTH sides.
//   - 4:1 GQA: kv = h / (NH / NKV), so query head h reads KV head h / 4.
//   - online softmax in a fixed order, output o / l.
//
// It applies NO RoPE and NO QK-norm, because the production kernel applies neither. Both belong to
// the full block pass (BL-118.4), not to k_dm_attn. A reference that included them would not match
// production and the parity claim would be false by construction.
//
// TWO MODES.
//   --cpu   validates the oracle itself. No GPU and no model are needed, so this runs anywhere:
//           the oracle is checked against a structurally independent second implementation, against
//           hand-derived known answers, and against hand-derived window expectations on synthetic
//           rings. This is what makes the oracle trustworthy before it is used as an oracle.
//   default loads the drafter and compares the REAL muse_feed / muse_attn against the oracle on the
//           same cases. It needs a GPU; it is compiled here and run by the integrator.
//
// The attention data is synthetic and nonuniform on purpose. Every head, every row and every dim
// carries a distinct value, so a wrong head mapping, a wrong window edge or an accidental scale
// produces an O(1) error rather than a small one that could hide in a tolerance.

#include "../src/models/qwen4-35b-a3b/dflash2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using g9::DflashMuse;
using g9::MuseState;

// DflashMuse's own geometry, spelled in full and given a G prefix. The file-scope T / NH aliases in
// dflash2.hip belong to DFlash2, the Qwen drafter (T 8, NH 16, NKV 2); using one of those here
// would silently size a buffer or a loop to the wrong model.
constexpr int GT   = DflashMuse::T;      // 16 query rows in a block
constexpr int GNH  = DflashMuse::NH;     // 32 query heads
constexpr int GNKV = DflashMuse::NKV;    //  8 KV heads
constexpr int GHD  = DflashMuse::HD;     // 128 head dims
constexpr int GWIN = DflashMuse::WIN;    // 2048 ring rows
constexpr int GL   = DflashMuse::NL;     //   5 layers
constexpr int GGQA = GNH / GNKV;         //   4 query heads per KV head

// Production is float32; the oracle is double. A wrong head mapping, a wrong window edge or an
// accidental scale moves the answer by O(1). Float32 accumulation over 128 terms plus the online
// softmax rescaling moves it by roughly 1e-6, and the first GPU-2 run MEASURED 1.1e-6 .. 9.6e-6 max
// abs across all six regimes. These tolerances sit above that measured noise and far below any real
// defect.
//
// They are applied as the standard elementwise allclose, a <= TOL_ABS + TOL_REL*|want|, and NOT as
// a pointwise relative error. Pointwise relative error is unusable here: an attention output entry
// can legitimately be near zero, and dividing rounding noise by it reports a huge ratio even when
// the absolute error is at the float32 floor. That is exactly what failed the first GPU-2 run - a
// 9.6e-6 absolute error reported as a 0.168 "relative" failure because one reference entry was
// about 1e-5. The elementwise form does not blow up at zero, and rel_inf keeps the comparison
// honest about the overall scale of the result.
constexpr double TOL_ABS = 5e-5;
constexpr double TOL_REL = 1e-4;

// ---- deterministic, discriminating input ------------------------------------------------------------
// A hash of the indices rather than a PRNG stream: the same (a,b,c,d) always yields the same value,
// so a failure reproduces exactly and two different heads can never agree by accident.
static double det(int a, int b, int c, int d) {
    std::uint64_t x = (std::uint64_t) a * 0x9E3779B97F4A7C15ull;
    x ^= (std::uint64_t) b * 0xBF58476D1CE4E5B9ull;
    x ^= (std::uint64_t) c * 0x94D049BB133111EBull;
    x ^= (std::uint64_t) d * 0xD6E8FEB86659FD93ull;
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDull;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ull;
    x ^= x >> 33;
    return ((double) (x & 0xFFFFFFull) / (double) 0x1000000ull) * 2.0 - 1.0;   // [-1, 1)
}

// ring layout, exactly as k_dm_attn indexes it: [layer][kv][K|V][WIN][HD]
static size_t ridx(int layer, int kv, int isV, int row, int d) {
    return (((size_t) layer * GNKV + kv) * 2 + (size_t) isV) * (size_t) GWIN * GHD
           + (size_t) row * GHD + (size_t) d;
}

// ---- the oracle: a faithful double-precision replica of k_dm_attn ------------------------------------
static void ref_attn(const std::vector<double> & ring, int layer, int lo, int hi, int pos,
                     const std::vector<double> & q, const std::vector<double> & kb,
                     const std::vector<double> & vb, std::vector<double> & out) {
    out.assign((size_t) GT * GNH * GHD, 0.0);
    const int nh = hi - lo;
    for (int r = 0; r < GT; ++r) {
        for (int h = 0; h < GNH; ++h) {
            const int kvh = h / GGQA;                       // 4:1 GQA
            const int qp = pos + r;                         // this row's ABSOLUTE position
            // The window edges are computed wide, as the kernel does: they are the only arithmetic
            // here that could reach the top of the int range, and a wrapped edge would silently
            // admit or exclude the wrong keys.
            const long long lo_e = (long long) qp - GWIN;
            const long long hi_e = (long long) qp + GWIN;
            double m = -INFINITY, l = 0.0;
            std::array<double, GHD> o{};
            for (int i = 0; i < nh + GT; ++i) {             // history rows first, then the block
                const bool hist = i < nh;
                const int kp = hist ? lo + i : pos + (i - nh);
                if (!(lo_e < kp && kp < hi_e)) continue;    // STRICT on both sides
                const double *k, *v;
                if (hist) {
                    const size_t base = ridx(layer, kvh, 0, kp % GWIN, 0);
                    k = ring.data() + base;
                    v = ring.data() + base + (size_t) GWIN * GHD;
                } else {
                    const size_t bi = (size_t) (i - nh);
                    k = kb.data() + (bi * GNKV + kvh) * GHD;
                    v = vb.data() + (bi * GNKV + kvh) * GHD;
                }
                const double *qr = q.data() + ((size_t) r * GNH + h) * GHD;
                double s = 0.0;                             // UNSCALED, as production
                for (int d = 0; d < GHD; ++d) s += qr[d] * k[d];
                const double mn = std::max(m, s);
                const double a = std::exp(m - mn);
                const double w = std::exp(s - mn);
                l = l * a + w;
                for (int d = 0; d < GHD; ++d) o[d] = o[d] * a + w * v[d];
                m = mn;
            }
            double *orow = out.data() + ((size_t) r * GNH + h) * GHD;
            for (int d = 0; d < GHD; ++d) orow[d] = o[d] / l;
        }
    }
}

// ---- an INDEPENDENT second implementation, used only to validate the oracle -------------------------
// Structurally different on purpose: it collects every score first, takes one explicit maximum,
// normalises once, and then accumulates. The oracle above is a single online pass. Two different
// algorithms agreeing is evidence; one algorithm agreeing with itself is not.
static void ref_attn_naive(const std::vector<double> & ring, int layer, int lo, int hi, int pos,
                           const std::vector<double> & q, const std::vector<double> & kb,
                           const std::vector<double> & vb, std::vector<double> & out) {
    out.assign((size_t) GT * GNH * GHD, 0.0);
    const int nh = hi - lo;
    for (int r = 0; r < GT; ++r) {
        for (int h = 0; h < GNH; ++h) {
            const int kvh = h / GGQA;
            const int qp = pos + r;
            const long long lo_e = (long long) qp - GWIN;
            const long long hi_e = (long long) qp + GWIN;
            std::vector<double> score;
            std::vector<std::array<double, GHD>> vrow;
            for (int i = 0; i < nh + GT; ++i) {
                const bool hist = i < nh;
                const int kp = hist ? lo + i : pos + (i - nh);
                if (!(lo_e < kp && kp < hi_e)) continue;
                const double *k, *v;
                if (hist) {
                    const size_t base = ridx(layer, kvh, 0, kp % GWIN, 0);
                    k = ring.data() + base;
                    v = ring.data() + base + (size_t) GWIN * GHD;
                } else {
                    const size_t bi = (size_t) (i - nh);
                    k = kb.data() + (bi * GNKV + kvh) * GHD;
                    v = vb.data() + (bi * GNKV + kvh) * GHD;
                }
                const double *qr = q.data() + ((size_t) r * GNH + h) * GHD;
                double s = 0.0;
                for (int d = 0; d < GHD; ++d) s += qr[d] * k[d];
                score.push_back(s);
                std::array<double, GHD> vv{};
                for (int d = 0; d < GHD; ++d) vv[d] = v[d];
                vrow.push_back(vv);
            }
            double mx = -INFINITY;
            for (double s : score) mx = std::max(mx, s);
            double z = 0.0;
            for (double s : score) z += std::exp(s - mx);
            std::array<double, GHD> o{};
            for (size_t j = 0; j < score.size(); ++j) {
                const double w = std::exp(score[j] - mx) / z;
                for (int d = 0; d < GHD; ++d) o[d] += w * vrow[j][d];
            }
            double *orow = out.data() + ((size_t) r * GNH + h) * GHD;
            for (int d = 0; d < GHD; ++d) orow[d] = o[d];
        }
    }
}

// ---- which keys a row may see, stated independently of either implementation ------------------------
struct Window { int count = 0; long long first = 0, last = 0; };

static Window vis_keys(int lo, int hi, int pos, int r) {
    const int qp = pos + r;
    const long long lo_e = (long long) qp - GWIN;
    const long long hi_e = (long long) qp + GWIN;
    Window w;
    const int nh = hi - lo;
    for (int i = 0; i < nh + GT; ++i) {
        const int kp = (i < nh) ? lo + i : pos + (i - nh);
        if (lo_e < kp && kp < hi_e) {
            if (w.count == 0) w.first = kp;
            w.last = kp;
            ++w.count;
        }
    }
    return w;
}

// ---- harness ----------------------------------------------------------------------------------------
static int g_fail = 0;
static int g_checks = 0;

static void report(bool pass, const char * what, const std::string & detail) {
    ++g_checks;
    if (pass) {
        printf("ok    %s\n", what);
    } else {
        ++g_fail;
        printf("FAIL  %s\n          %s\n", what, detail.c_str());
    }
}

// The criterion, separated from the reporting so it can be unit-tested directly on synthetic
// vectors without registering those vectors as real checks.
struct Verdict {
    bool finite = true;
    double worst_abs = 0.0;
    double rel_inf = 0.0;
    double worst_ratio = 0.0;
    size_t worst_index = 0;
    bool pass() const { return finite && worst_ratio <= 1.0 && rel_inf <= TOL_REL; }
};

static Verdict compare(const std::vector<double> & got, const std::vector<double> & want) {
    Verdict v;
    double max_abs_want = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) { v.finite = false; v.worst_index = i; break; }
        const double a = std::fabs(got[i] - want[i]);
        const double aw = std::fabs(want[i]);
        if (a > v.worst_abs) { v.worst_abs = a; v.worst_index = i; }
        max_abs_want = std::max(max_abs_want, aw);
        // The elementwise allclose budget. A ratio above 1 means some entry exceeded it.
        v.worst_ratio = std::max(v.worst_ratio, a / (TOL_ABS + TOL_REL * aw));
    }
    v.rel_inf = v.worst_abs / std::max(1e-12, max_abs_want);
    return v;
}

static void cmp_report(const std::vector<double> & got, const std::vector<double> & want,
                       const char * what) {
    const Verdict v = compare(got, want);
    char buf[512];
    snprintf(buf, sizeof buf,
             "%s: max abs %.3e at index %zu, rel_inf %.3e (tol %.1e), "
             "max_allclose_ratio %.3f (must be <= 1)%s",
             what, v.worst_abs, v.worst_index, v.rel_inf, TOL_REL, v.worst_ratio,
             v.finite ? "" : " || NON-FINITE VALUE PRESENT");
    report(v.pass(), what, buf);
}

// Oracle against oracle is double arithmetic versus double arithmetic. A real disagreement there -
// a wrong window edge, a wrong head, a divergent softmax - is many orders of magnitude larger than
// rounding, so this tolerance is far tighter than the device comparison and still meaningful.
static void cmp_report_strict(const std::vector<double> & got, const std::vector<double> & want,
                              const char * what) {
    double worst = 0.0;
    size_t wi = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double a = std::fabs(got[i] - want[i]);
        if (a > worst) { worst = a; wi = i; }
    }
    char buf[256];
    snprintf(buf, sizeof buf, "max abs difference %.3e at index %zu (tolerance 1e-9)", worst, wi);
    report(worst <= 1e-9, what, buf);
}

// Fill a ring mirror the way muse_feed would: group g = (layer*NKV + kv)*2 + isV, row pos % WIN.
static void feed_mirror(std::vector<double> & ring, int pos, const std::vector<double> & kv) {
    for (int g = 0; g < GL * GNKV * 2; ++g) {
        const int layer = g / (GNKV * 2);
        const int rem = g % (GNKV * 2);
        const int kvh = rem / 2;
        const int isV = rem % 2;
        for (int d = 0; d < GHD; ++d)
            ring[ridx(layer, kvh, isV, pos % GWIN, d)] = kv[(size_t) g * GHD + d];
    }
}

static std::vector<double> make_kv(int seed) {
    std::vector<double> kv((size_t) GL * GNKV * 2 * GHD);
    for (int g = 0; g < GL * GNKV * 2; ++g)
        for (int d = 0; d < GHD; ++d)
            kv[(size_t) g * GHD + d] = det(g, d, seed, 7);
    return kv;
}

static std::vector<double> make_q() {
    std::vector<double> q((size_t) GT * GNH * GHD);
    for (int r = 0; r < GT; ++r)
        for (int h = 0; h < GNH; ++h)
            for (int d = 0; d < GHD; ++d)
                q[((size_t) r * GNH + h) * GHD + d] = det(r, h, d, 11);
    return q;
}

static std::vector<double> make_block(int nkv) {
    std::vector<double> b((size_t) GT * nkv * GHD);
    for (int i = 0; i < GT; ++i)
        for (int h = 0; h < nkv; ++h)
            for (int d = 0; d < GHD; ++d)
                b[((size_t) i * nkv + h) * GHD + d] = det(i, h, d, 13);
    return b;
}

// ============================ --cpu : validate the oracle itself =====================================
static int run_cpu() {
    printf("=== Muse attention CPU oracle validation (no GPU, no model) ===\n\n");

    // --- 1. the window predicate, against hand-derived expectations ---------------------------------
    // Each expectation is derived from the rule qp - WIN < kp < qp + WIN applied to the row's own
    // absolute position, written out here rather than computed by the code under test.
    printf("-- 1. sliding-window edges (hand-derived) --\n");
    {
        struct Case { const char * name; int lo, hi, pos, r; int count; long long first, last; };
        // Each expectation is derived by hand from qp - WIN < kp < qp + WIN applied to the keys that
        // actually EXIST: nh history rows at kp = lo..hi-1, plus GT block rows at kp = pos..pos+GT-1.
        // The bound is STRICT, so a key sitting exactly on an edge is excluded - that is what removes
        // kp = 0 in the second case. The range is therefore [first visible kp, last visible kp], not
        // the window's own edges.
        const std::vector<Case> cases = {
            // pre-window: 100 history rows plus GT block rows, all well inside the window
            {"pre-window (hi < WIN)", 0, 100, 100, 0, 100 + GT, 0, 100 + GT - 1},
            // exact window edge: qp = WIN puts the lower edge at 0, and the strict test drops kp = 0.
            //   history contributes GWIN - 1 keys (1..2047); the block adds GT at 2048..2063
            {"exact window edge (hi == WIN)", 0, GWIN, GWIN, 0, (GWIN - 1) + GT, 1, GWIN + GT - 1},
            // straddling: the band is the last WIN rows and every history key is inside the window
            {"straddling WIN", GWIN - 50, GWIN + 50, GWIN + 50, 0, 100 + GT,
             GWIN - 50, GWIN + 50 + GT - 1},
            // wrapped ring: one lap in, the band sits well above the lower edge
            {"wrapped ring (> WIN)", 2 * GWIN - 10, 2 * GWIN + 10, 2 * GWIN + 10, 0, 20 + GT,
             2 * GWIN - 10, 2 * GWIN + 10 + GT - 1},
            // second lap
            {"second lap (> 2*WIN)", 3 * GWIN - 10, 3 * GWIN + 10, 3 * GWIN + 10, 0, 20 + GT,
             3 * GWIN - 10, 3 * GWIN + 10 + GT - 1},
        };
        for (const Case & c : cases) {
            const Window w = vis_keys(c.lo, c.hi, c.pos, c.r);
            char buf[256];
            snprintf(buf, sizeof buf, "row r=%d of [%d,%d) at pos %d saw %d keys [%lld,%lld], "
                     "expected %d [%lld,%lld]", c.r, c.lo, c.hi, c.pos, w.count, w.first, w.last,
                     c.count, c.first, c.last);
            report(w.count == c.count && w.first == c.first && w.last == c.last, c.name, buf);
        }
        // The window is SYMMETRIC and NON-CAUSAL: a row sees keys AFTER its own position too. A
        // causal implementation would exclude them, so this is the discriminating check.
        const Window w = vis_keys(0, 100, 100, 0);
        report(w.last > 100, "the window is non-causal: row 0 at pos 100 sees keys beyond position 100",
               "the window excluded keys after the anchor, which would make it causal");
    }

    // --- 2. the oracle against the independent implementation ---------------------------------------
    printf("\n-- 2. oracle vs an independent two-pass implementation --\n");
    {
        std::vector<double> ring((size_t) GL * GNKV * 2 * GWIN * GHD, 0.0);
        const int pos = 64;
        for (int p = 0; p < pos; ++p) feed_mirror(ring, p, make_kv(p));
        const std::vector<double> q = make_q(), kb = make_block(GNKV), vb = make_block(GNKV);
        std::vector<double> a, b;
        ref_attn(ring, 0, 0, pos, pos, q, kb, vb, a);
        ref_attn_naive(ring, 0, 0, pos, pos, q, kb, vb, b);
        cmp_report_strict(a, b, "the online-softmax oracle and the two-pass reference agree");
    }

    // --- 3. hand-derived known answers --------------------------------------------------------------
    printf("\n-- 3. known answers derived by hand --\n");
    {
        // One visible key: softmax over a single element is 1, so the output IS that key's V row.
        std::vector<double> ring((size_t) GL * GNKV * 2 * GWIN * GHD, 0.0);
        const int pos = 1;
        for (int p = 0; p < pos; ++p) feed_mirror(ring, p, make_kv(p));
        // leave the block K/V zero so the only contribution is the history key at row 0
        std::vector<double> q((size_t) GT * GNH * GHD, 0.0), kb((size_t) GT * GNKV * GHD, 0.0),
                          vb((size_t) GT * GNKV * GHD, 0.0);
        // With q all zero every score is 0, so the weights are uniform over visible keys.
        std::vector<double> out;
        ref_attn(ring, 0, 0, pos, pos, q, kb, vb, out);
        // WHICH KEYS ARE VISIBLE, counted by hand. With lo=0, hi=1 the history contributes nh=1 row
        // (kp=0) and the block contributes GT=16 rows at kp = pos + (i - nh) = 1..16. The window is
        // +/-2048 around qp, so all 17 are visible. q is zero, so every score is zero and every
        // weight is 1/17. The block V rows are zero, so the only contribution is the history row.
        //   expected output[r][h][d] = ring[layer 0][kv h/4][V][row 0][d] / 17
        // The divisor is 17 = nh + GT, written out rather than computed, so the check does not
        // restate the implementation's own arithmetic.
        const int expected_keys = 1 + GT;                   // 1 history row + 16 block rows
        double worst = 0.0;
        for (int r = 0; r < GT; ++r)
            for (int h = 0; h < GNH; ++h)
                for (int d = 0; d < GHD; ++d) {
                    const double want = ring[ridx(0, h / GGQA, 1, 0, d)] / expected_keys;
                    const double got = out[((size_t) r * GNH + h) * GHD + d];
                    worst = std::max(worst, std::fabs(got - want));
                }
        char buf[256];
        snprintf(buf, sizeof buf, "all-zero Q over %d visible keys: worst deviation %.3e",
                 expected_keys, worst);
        report(worst < 1e-12, "all-zero Q gives uniform weights over every visible key", buf);

        // LINEARITY IN V. The softmax weights depend only on q and K, never on V, so doubling every
        // V row must double the output exactly. This tests the accumulation without having to
        // predict the weights, and it would fail if V were folded into the score or the normaliser.
        std::vector<double> ring2((size_t) GL * GNKV * 2 * GWIN * GHD, 0.0);
        for (int p = 0; p < 8; ++p) feed_mirror(ring2, p, make_kv(p));
        const std::vector<double> q2 = make_q(), kb2 = make_block(GNKV);
        std::vector<double> vb2 = make_block(GNKV);
        std::vector<double> out1, out2;
        ref_attn(ring2, 0, 0, 8, 8, q2, kb2, vb2, out1);
        for (int layer = 0; layer < GL; ++layer)
            for (int kvh = 0; kvh < GNKV; ++kvh)
                for (int row = 0; row < GWIN; ++row)
                    for (int d = 0; d < GHD; ++d)
                        ring2[ridx(layer, kvh, 1, row, d)] *= 2.0;
        for (double & v : vb2) v *= 2.0;
        ref_attn(ring2, 0, 0, 8, 8, q2, kb2, vb2, out2);
        worst = 0.0;
        for (size_t i = 0; i < out1.size(); ++i)
            worst = std::max(worst, std::fabs(out2[i] - 2.0 * out1[i]));
        snprintf(buf, sizeof buf, "worst deviation from twice the original output = %.3e", worst);
        report(worst < 1e-12, "doubling every V row doubles the output exactly (linearity in V)", buf);
    }

    // --- 4. the 4:1 GQA mapping, read straight off the output ---------------------------------------
    printf("\n-- 4. GQA head mapping (4 query heads per KV head) --\n");
    {
        // Give every KV head a DISTINCT constant V. Because the softmax weights sum to 1, the
        // output of every query head reading that KV head equals that constant exactly - so the
        // output names the KV head the kernel actually read, with no dependence on the scores.
        std::vector<double> ring((size_t) GL * GNKV * 2 * GWIN * GHD, 0.0);
        for (int kvh = 0; kvh < GNKV; ++kvh) {
            const double c = kvh + 0.25;
            for (int layer = 0; layer < GL; ++layer)
                for (int row = 0; row < 8; ++row)
                    for (int d = 0; d < GHD; ++d) {
                        ring[ridx(layer, kvh, 1, row, d)] = c;
                        ring[ridx(layer, kvh, 0, row, d)] = det(layer, kvh, row, d);
                    }
        }
        const int pos = 8;
        const std::vector<double> q = make_q(), kb((size_t) GT * GNKV * GHD, 0.0);
        // The block V rows must carry the SAME per-head constant as the history rows. With zero
        // block V the output would be only the history share of the constant - history and block
        // rows split the weights - so the check would measure that mix instead of the head mapping.
        // kb stays zero, which makes every score zero and every weight uniform, so the output is
        // exactly the constant of whichever KV head the kernel actually read.
        std::vector<double> vb((size_t) GT * GNKV * GHD);
        for (int i = 0; i < GT; ++i)
            for (int kvh = 0; kvh < GNKV; ++kvh)
                for (int d = 0; d < GHD; ++d)
                    vb[((size_t) i * GNKV + kvh) * GHD + d] = kvh + 0.25;
        std::vector<double> out;
        ref_attn(ring, 0, 0, pos, pos, q, kb, vb, out);
        int bad = 0;
        double worst = 0.0;
        for (int h = 0; h < GNH; ++h) {
            const int expect_kv = h / GGQA;
            for (int r = 0; r < GT; ++r)
                for (int d = 0; d < GHD; ++d) {
                    const double got = out[((size_t) r * GNH + h) * GHD + d];
                    worst = std::max(worst, std::fabs(got - (expect_kv + 0.25)));
                    if (std::fabs(got - (expect_kv + 0.25)) > 1e-12) ++bad;
                }
        }
        char buf[256];
        snprintf(buf, sizeof buf, "%d of %d values disagreed with the h/4 mapping; worst deviation "
                 "%.3e", bad, GT * GNH * GHD, worst);
        report(bad == 0, "query head h reads KV head h/4 for every h, r and d", buf);
    }

    // --- 5. the 1/sqrt(HD) composition property ------------------------------------------------------
    printf("\n-- 5. scaled dot-product as a composition property --\n");
    {
        // Production does not scale. Scaling q by 1/sqrt(HD) before the call must therefore produce
        // exactly softmax(q.k/sqrt(HD))V. This checks the kernel is linear in q as attention must be,
        // and it is the only honest way to test a scale that lives outside this component.
        std::vector<double> ring((size_t) GL * GNKV * 2 * GWIN * GHD, 0.0);
        const int pos = 32;
        for (int p = 0; p < pos; ++p) feed_mirror(ring, p, make_kv(p));
        const std::vector<double> q = make_q(), kb = make_block(GNKV), vb = make_block(GNKV);
        std::vector<double> q_scaled = q;
        const double s = 1.0 / std::sqrt((double) GHD);
        for (double & v : q_scaled) v *= s;
        std::vector<double> a, b;
        ref_attn(ring, 0, 0, pos, pos, q_scaled, kb, vb, a);
        ref_attn_naive(ring, 0, 0, pos, pos, q_scaled, kb, vb, b);
        cmp_report_strict(a, b, "pre-scaled Q: the oracle and the independent reference still agree");
        // And the scaled result must DIFFER from the unscaled one, or the check proves nothing.
        std::vector<double> c;
        ref_attn(ring, 0, 0, pos, pos, q, kb, vb, c);
        double delta = 0.0;
        for (size_t i = 0; i < c.size(); ++i) delta = std::max(delta, std::fabs(a[i] - c[i]));
        char buf[256];
        snprintf(buf, sizeof buf, "max difference between scaled and unscaled output = %.3e", delta);
        report(delta > 1e-6, "pre-scaling Q actually changes the result (the property is not vacuous)",
               buf);
    }

    // --- 6. the comparison criterion itself ---------------------------------
    printf("\n-- 6. the allclose criterion at a near-zero reference --\n");
    {
        // An attention output entry can legitimately be near zero. Pointwise relative error divides
        // by it and reports a huge ratio for pure rounding noise - the exact failure the first
        // GPU-2 run produced, where a 9.6e-6 absolute error became a 0.168 "relative" failure
        // because one reference entry was about 1e-5. The criterion must pass that, and must still
        // fail a real discrepancy. Both directions are one check: the property under test is that
        // the criterion DISCRIMINATES, which needs both halves to hold.
        const std::vector<double> want = {1e-5, 0.5, -0.25};
        std::vector<double> noisy = want;
        noisy[0] = want[0] + 1e-6;                 // rounding noise on a near-zero entry
        const Verdict v_ok = compare(noisy, want);

        std::vector<double> wrong = want;
        wrong[0] = want[0] + 1e-3;                 // a real discrepancy
        const Verdict v_bad = compare(wrong, want);

        char buf[384];
        snprintf(buf, sizeof buf,
                 "near-zero plus noise: ratio %.3f rel_inf %.3e (must pass); "
                 "real 1e-3 discrepancy: ratio %.3f rel_inf %.3e (must fail)",
                 v_ok.worst_ratio, v_ok.rel_inf, v_bad.worst_ratio, v_bad.rel_inf);
        report(v_ok.pass() && !v_bad.pass(),
               "the criterion passes rounding noise at a near-zero reference and fails a real discrepancy",
               buf);
    }

    printf("\n=== %d checks, %d failures ===\n", g_checks, g_fail);
    if (g_fail) {
        printf("MUSEATTN_NUM_CPU_FAILED\n");
        return 1;
    }
    printf("MUSEATTN_NUM_CPU_OK\n");
    return 0;
}

// ============================ default : real muse_feed / muse_attn ===================================
static int run_gpu(const std::string & model) {
    printf("=== Muse attention device parity: real muse_feed / muse_attn vs the double oracle ===\n\n");
    printf("model: %s\n\n", model.c_str());

    g9::DflashMuse m(model, DflashMuse::NVOC);
    printf("ok    loader ran: %zu staged weight bytes\n", m.bytes());

    // Each case feeds a history of `hist` positions, then attends at that anchor. The slot's own
    // lo / hi / cap are read back and handed to the oracle, so the oracle is tested against the
    // band production actually retained rather than one this test assumed.
    struct Case { const char * name; int hist; };
    const std::vector<Case> cases = {
        {"pre-window (hi < WIN)", 100},
        {"exact window edge (hi == WIN)", GWIN},
        {"straddling WIN", GWIN + 64},
        {"wrapped ring (> WIN)", GWIN + 512},
        {"second lap (> 2*WIN)", 2 * GWIN + 64},
    };

    for (const Case & c : cases) {
      // A refusal in one case must not abort the sweep. Every case is reported, and a throw here is
      // itself a failure worth seeing rather than a crash that hides the cases after it.
      try {
        MuseState s;
        m.muse_reset(s);
        std::vector<double> ring((size_t) GL * GNKV * 2 * GWIN * GHD, 0.0);
        for (int p = 0; p < c.hist; ++p) {
            const std::vector<double> kv = make_kv(p);
            std::vector<float> kvf(kv.begin(), kv.end());
            m.muse_feed(s, p, kvf.data());
            feed_mirror(ring, p, kv);
        }
        const int pos = s.hi;
        const std::vector<double> q = make_q(), kb = make_block(GNKV), vb = make_block(GNKV);
        std::vector<float> qf(q.begin(), q.end()), kbf(kb.begin(), kb.end()), vbf(vb.begin(), vb.end());
        std::vector<float> outf((size_t) GT * GNH * GHD, 0.0f);
        m.muse_attn(s, 0, pos, qf.data(), kbf.data(), vbf.data(), outf.data());

        std::vector<double> want;
        ref_attn(ring, 0, s.lo, s.hi, pos, q, kb, vb, want);
        std::vector<double> got(outf.begin(), outf.end());

        char name[256];
        snprintf(name, sizeof name, "%s: device output matches the oracle (lo=%d hi=%d cap=%d)",
                 c.name, s.lo, s.hi, s.cap);
        cmp_report(got, want, name);

        // Finite-value check on the device result alone: a NaN or an infinity here is a defect no
        // tolerance can excuse, and it would otherwise hide inside a comparison.
        bool allfin = true;
        for (float v : outf) if (!std::isfinite(v)) { allfin = false; break; }
        snprintf(name, sizeof name, "%s: every device output value is finite", c.name);
        report(allfin, name, "a non-finite value reached the output buffer");
      } catch (const std::exception & e) {
        ++g_checks;
        ++g_fail;
        char nm[320];
        snprintf(nm, sizeof nm, "%s: the case completed without throwing", c.name);
        printf("FAIL  %s\n          threw: %s\n", nm, e.what());
      }
    }

    // Post-rewind: feed forward, then feed BACKWARD below hi (there is no muse_rewind entry; a
    // rewind is a muse_feed to a lower position), then attend. The oracle sees the same band.
    {
        MuseState s;
        m.muse_reset(s);
        std::vector<double> ring((size_t) GL * GNKV * 2 * GWIN * GHD, 0.0);
        const int fwd = 200;
        for (int p = 0; p < fwd; ++p) {
            const std::vector<double> kv = make_kv(p);
            std::vector<float> kvf(kv.begin(), kv.end());
            m.muse_feed(s, p, kvf.data());
            feed_mirror(ring, p, kv);
        }
        const int back = fwd - 50;                       // a rewind: below the current hi
        {
            const std::vector<double> kv = make_kv(back);
            std::vector<float> kvf(kv.begin(), kv.end());
            m.muse_feed(s, back, kvf.data());
            feed_mirror(ring, back, kv);
        }
        const int pos = s.hi;
        const std::vector<double> q = make_q(), kb = make_block(GNKV), vb = make_block(GNKV);
        std::vector<float> qf(q.begin(), q.end()), kbf(kb.begin(), kb.end()), vbf(vb.begin(), vb.end());
        std::vector<float> outf((size_t) GT * GNH * GHD, 0.0f);
        m.muse_attn(s, 0, pos, qf.data(), kbf.data(), vbf.data(), outf.data());
        std::vector<double> want;
        ref_attn(ring, 0, s.lo, s.hi, pos, q, kb, vb, want);
        std::vector<double> got(outf.begin(), outf.end());
        cmp_report(got, want, "post-rewind: device output matches the oracle after a backward feed");
    }

    printf("\n=== %d checks, %d failures ===\n", g_checks, g_fail);
    if (g_fail) {
        printf("MUSEATTN_NUM_FAILED\n");
        return 1;
    }
    printf("MUSEATTN_NUM_OK\n");
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    bool cpu = false;
    std::string model;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--cpu") cpu = true;
        else model = a;
    }
    try {
        if (cpu) return run_cpu();
        if (model.empty()) {
            fprintf(stderr, "usage: %s [--cpu] DRAFTER.GGUF\n", argv[0]);
            return 2;
        }
        return run_gpu(model);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}