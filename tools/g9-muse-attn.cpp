// g9-muse-attn DRAFTER.GGUF: the Muse attention component and its retained state, exercised THROUGH THE REAL LOADER
// (Review 167 DRAFT-7, corrected under Review 168 DRAFT-8.1 / 8.2). The call chain is the production one: main ->
// DflashMuse(path, 202048) (the tested v4 loader classifies all 81 tensors and stages them) -> muse_reset / muse_feed /
// muse_attn and the k_dm_* kernels they launch. This file mirrors NO rule of its own: it builds inputs and compares
// outputs against values fixed IN ADVANCE. Two kinds of case, kept together because they catch different faults:
//   * the uniform window cases C0..C7: every K row is zero, so every score is exactly 0 and the softmax weights are
//     uniform over the keys a row may see; every V row carries [absolute position, 1, 0, ...]. out[r][h][0] is then
//     EXACTLY the mean of the visible keys' absolute positions and out[r][h][1] exactly 1, so every competing
//     visibility rule predicts a DIFFERENT exact number and the expectation is checked with NO tolerance (every mean
//     below is a whole number or a half, and every sum stays under 2^24, so the f32 result is exact).
//   * the nonuniform score cases C8a / C8b: q, K and V are nonconstant in the row, head, layer, kv head AND dimension,
//     keys come from both the retained history and the block, and the expectation is a direct f64 CPU softmax over the
//     same visible set with the same UNSCALED dot contract (score = sum_d q[d] * k[d]), for every row of every mapped
//     head. The tolerance is pinned at 1e-4 BEFORE the run; the margins under it were computed first, on paper, and are
//     stated here as what each fault class does to an output, worst case over the tensor (the check compares every
//     element, so one wrong row is enough to fail). Those paper numbers cover every one of the 128 dimensions but only a
//     SAMPLED set of rows and heads (C8a: all 16 rows x heads 0,3,4,31; C8b: rows 0,1,7,11 x heads 0,4,31, both covering
//     more than one GQA group); the tool itself then checks all 16 x 32 x 128 elements of each output. q and K carry a
//     factor of 8 (QK_SCALE below): at 1x the largest
//     score is 0.02, the softmax is flat, and a whole lost subgroup lane moves an output by only 8x / 31x the tolerance
//     on C8a / C8b. At 8x the largest score is 1.08 (expf reaches its f32 limit near 88), still tame, and://       C8a (32 keys, max |out| 1.66): a causal block shows up at 3.9e-1, one lost subgroup lane at 6.4e-2 (644x tol),
//         every dimension past lane 0 lost at 6.3e-2 (626x tol). C8a CANNOT express a window fault - all 32 keys sit
//         inside the window - which is exactly why C8b exists next to it.
//       C8b (2076 keys, wrapped, max |out| 3.02): no window at all at 2.1e0, an INCLUSIVE window - the off-by-one a
//         strict test most often gets wrong - at 2.3e-1 (2262x tol), a causal block at 1.2e-2 (115x tol), one lost
//         subgroup lane at 1.7e-1, every dimension past lane 0 lost at 1.6e-1.
// Every REJECT must name the reason it expected (an exception alone proves nothing), and must leave lo / hi / cap AND
// every ring BYTE unchanged: the device ring is read back and compared, because counter equality cannot establish byte
// equality. Nonfinite values are rejected BEFORE any error is compared - a NaN compares false against everything, so a
// worst-error scan alone would score one as the best result in the run. COVERAGE at the end states what was exercised
// and what this tool could not reach. Exit 0 = every check PASS.
#include "../src/models/qwen4-35b-a3b/dflash2.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using g9::DflashMuse;
using g9::MuseState;

static int fails = 0;
static std::vector<std::string> done_, missed_;                 // what actually ran, and what this tool could not reach

static void cover(const char * what) { done_.push_back(what); }
static void cannot(const char * what) { missed_.push_back(what); }

// ---- D9.1 fault seam driver ----
// DflashMuse::set_fault_hook names the points the production entries consult. Setting it drives the REAL
// transition logic - the refusal, the poison and the quarantine that follow are the production ones - so a case
// here exercises the guard itself rather than a copy of it. A NULL hook means production runs untouched.
// What the seam does NOT prove is that a real device reports a failure at these points; it proves the reaction.
static const char * g_fault = nullptr;
static int fault_at(const char * point) { return g_fault != nullptr && std::string(point) == g_fault; }
struct FaultOn {
    explicit FaultOn(const char * point) : prev(g_fault) { g_fault = point; }
    ~FaultOn() { g_fault = prev; }
    const char * prev;
};

// A value that cannot occur in a real attention output, so an output buffer still holding it was never written.
static constexpr float OUT_SENTINEL = -12345.0f;
static void set_out_sentinel(std::vector<float> & out) { for (float & v : out) v = OUT_SENTINEL; }
static bool out_is_sentinel(const std::vector<float> & out) {
    for (float v : out) if (v != OUT_SENTINEL) return false;
    return true;
}

static void report(bool pass, const char * what, const std::string & detail) {
    printf("%s %s%s%s\n", pass ? "ok   " : "FAIL ", what, detail.empty() ? "" : ": ", detail.c_str());
    if (!pass) ++fails;
}

// The pinned tolerances, in one place, before any run: the uniform cases get NO slack (their expectations are exact in
// f32 by construction); the nonuniform cases are compared against f64 with 1e-4.
static constexpr double TOL_EXACT = 0.0;
static constexpr double TOL_NONUNIFORM = 1e-4;

// ---- the ring as bytes: a claim about the state is not a statement about the device (Review 168 DRAFT-8.1) ----
static std::vector<float> ring_image(const MuseState & s) {
    std::vector<float> img(DflashMuse::ring_bytes() / sizeof(float));
    if (hipMemcpy(img.data(), s.ring.p, DflashMuse::ring_bytes(), hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("ring image read-back failed");
    return img;
}

// the first byte at which two ring images differ, or npos when every byte of all NL * NKV * 2 * WIN * HD floats matches
static size_t ring_first_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return 0;
    const char * pa = (const char *) a.data(), * pb = (const char *) b.data();
    for (size_t i = 0, n = a.size() * sizeof(float); i < n; ++i)
        if (pa[i] != pb[i]) return i;
    return std::numeric_limits<size_t>::max();
}

// The uniform feed writes position p as a zero K row and a V row [p, 1, 0 ...], for every layer and kv head. The feed
// kernel is a float4 copy in and out, so bit equality - not a tolerance - is the expectation for every plane of every
// position in [lo, hi).
static void check_ring_holds(const char * what, const MuseState & s, int lo, int hi) {
    const std::vector<float> img = ring_image(s);
    size_t bad = std::numeric_limits<size_t>::max();
    double worst = 0.0;
    for (int l = 0; l < DflashMuse::NL && bad == std::numeric_limits<size_t>::max(); ++l)
        for (int g = 0; g < DflashMuse::NKV && bad == std::numeric_limits<size_t>::max(); ++g)
            for (int isv = 0; isv < 2 && bad == std::numeric_limits<size_t>::max(); ++isv)
                for (int p = lo; p < hi && bad == std::numeric_limits<size_t>::max(); ++p) {
                    const size_t base = (((size_t) l * DflashMuse::NKV + g) * 2 + isv) * DflashMuse::WIN * DflashMuse::HD +
                                        (size_t) (p % DflashMuse::WIN) * DflashMuse::HD;
                    for (int d = 0; d < DflashMuse::HD; ++d) {
                        const float want = (float) (isv ? (d == 0 ? p : d == 1 ? 1 : 0) : 0);
                        const float got = img[base + d];
                        if (!std::isfinite(got) || got != want) { bad = base + d; break; }
                        if (std::fabs((double) got - (double) want) > worst) worst = std::fabs((double) got - (double) want);
                    }
                }
    char buf[256];
    const std::string tail = bad == std::numeric_limits<size_t>::max() ? std::string(" exactly as fed")
                                                                       : ", FIRST MISMATCH at float " + std::to_string(bad);
    snprintf(buf, sizeof buf, "%zu plane-positions x %d positions x %d dims of the device ring read back%s (worst dev %g)",
             (size_t) (hi - lo) * DflashMuse::NL * DflashMuse::NKV * 2, hi - lo, DflashMuse::HD, tail.c_str(), worst);
    report(bad == std::numeric_limits<size_t>::max(), what, buf);
    if (bad == std::numeric_limits<size_t>::max()) cover("ring bytes equal the rows that were fed (bit equality)");
}

// ---- expected refusals: the intended reason, and nothing moved (counters AND ring bytes) ----
struct Refusal {
    const char * what, * reason, * site;
    int lo, hi, cap;                                             // the state the refusal must have left behind
    bool bytes = false;                                          // compare every ring byte before / after
    bool poisoned = false;                                       // the poisoned flag must stay exactly as the caller set it
};

static void refuse_verdict(const Refusal & rf, bool threw, const std::string & why, const MuseState & s, size_t diff) {
    const bool named = threw && why.find(rf.reason) != std::string::npos;
    const bool state = s.lo == rf.lo && s.hi == rf.hi && s.cap == rf.cap && s.poisoned == rf.poisoned;
    std::string d = threw ? why : std::string("NO rejection at all");
    if (threw && !named) d += " || NOT the intended reason \"" + std::string(rf.reason) + "\"";
    if (!state) d += " || STATE MOVED: lo " + std::to_string(s.lo) + " hi " + std::to_string(s.hi) + " cap " + std::to_string(s.cap) +
                     (s.poisoned ? " poisoned" : "") + ", expected lo " + std::to_string(rf.lo) + " hi " + std::to_string(rf.hi) +
                     " cap " + std::to_string(rf.cap);
    if (rf.bytes && diff != std::numeric_limits<size_t>::max()) d += " || RING BYTES MOVED at byte " + std::to_string(diff);
    if (named && state && (!rf.bytes || diff == std::numeric_limits<size_t>::max())) d += " | state and every ring byte untouched";
    report(named && state && (!rf.bytes || diff == std::numeric_limits<size_t>::max()), rf.what, d);
    if (named) cover(rf.site);
}

static void expect_attn_reject(const Refusal & rf, DflashMuse & m, MuseState & s, int layer, int pos, const std::vector<float> & q,
                               const std::vector<float> & kb, const std::vector<float> & vb, std::vector<float> & out) {
    const std::vector<float> before = rf.bytes ? ring_image(s) : std::vector<float>();
    bool threw = false;
    std::string why;
    try {
        m.muse_attn(s, layer, pos, q.data(), kb.data(), vb.data(), out.data());
    } catch (const std::exception & e) {
        threw = true;
        why = e.what();
    }
    refuse_verdict(rf, threw, why, s, rf.bytes ? ring_first_diff(before, ring_image(s)) : std::numeric_limits<size_t>::max());
}

static void expect_feed_reject(const Refusal & rf, DflashMuse & m, MuseState & s, int pos, const std::vector<float> & kv) {
    const std::vector<float> before = rf.bytes ? ring_image(s) : std::vector<float>();
    bool threw = false;
    std::string why;
    try {
        m.muse_feed(s, pos, kv.data());
    } catch (const std::exception & e) {
        threw = true;
        why = e.what();
    }
    refuse_verdict(rf, threw, why, s, rf.bytes ? ring_first_diff(before, ring_image(s)) : std::numeric_limits<size_t>::max());
}

static std::vector<float> zero(size_t n) { return std::vector<float>(n, 0.0f); }

static void set_kv(std::vector<float> & kv, int pos) {                 // [l][g][K|V][HD]: zero K; V = [pos, 1, 0...]
    for (int l = 0; l < DflashMuse::NL; ++l)
        for (int g = 0; g < DflashMuse::NKV; ++g) {
            float * v = kv.data() + ((size_t) (l * DflashMuse::NKV + g) * 2 + 1) * DflashMuse::HD;
            v[0] = (float) pos;
            v[1] = 1.0f;
        }
}

static void set_blk(std::vector<float> & vb, int pos) {                // block rows' V: [pos + row, 1, 0...]
    for (int i = 0; i < DflashMuse::T; ++i)
        for (int g = 0; g < DflashMuse::NKV; ++g) {
            float * v = vb.data() + ((size_t) i * DflashMuse::NKV + g) * DflashMuse::HD;
            v[0] = (float) (pos + i);
            v[1] = 1.0f;
        }
}

// every row, every head, every dim of one attn call, against the exact mean of the visible keys' positions. The
// nonfinite scan comes FIRST: a NaN compares false against everything, so without it a NaN output would score as the
// smallest deviation of the run and pass (Review 168 DRAFT-8.1).
static void check_out(const char * what, const std::vector<float> & out, double exp_mean, const std::string & contra,
                      double tol = TOL_EXACT) {
    for (size_t i = 0; i < out.size(); ++i)
        if (!std::isfinite(out[i])) {
            report(false, what, "NONFINITE output at element " + std::to_string(i) + " (row " +
                                    std::to_string(i / ((size_t) DflashMuse::NH * DflashMuse::HD)) + ", head " +
                                    std::to_string((i / DflashMuse::HD) % DflashMuse::NH) + ", dim " + std::to_string(i % DflashMuse::HD) + ")");
            return;
        }
    double worst = 0.0;
    int r = 0, h = 0, d = 0;
    float wrong = 0.0f;
    for (int i = 0; i < DflashMuse::T; ++i)
        for (int hh = 0; hh < DflashMuse::NH; ++hh)
            for (int d2 = 0; d2 < DflashMuse::HD; ++d2) {
                const double want = d2 == 0 ? exp_mean : d2 == 1 ? 1.0 : 0.0;
                const double got = out[(((size_t) i * DflashMuse::NH + hh) * DflashMuse::HD) + d2];
                if (std::fabs(got - want) > worst) {
                    worst = std::fabs(got - want);
                    r = i; h = hh; d = d2; wrong = (float) got;
                }
            }
    char buf[256];
    snprintf(buf, sizeof buf, "worst abs dev %g (tol %g) at row %d head %d dim %d: got %g want %g", worst, tol, r, h, d, wrong, exp_mean);
    report(worst <= tol, what, worst <= tol ? std::string(buf) : std::string(buf) + " || " + contra);
}

static void feed_run(DflashMuse & m, MuseState & s, int from, int to) {
    std::vector<float> kv(zero((size_t) DflashMuse::NL * DflashMuse::NKV * 2 * DflashMuse::HD));
    for (int p = from; p < to; ++p) {
        set_kv(kv, p);
        m.muse_feed(s, p, kv.data());
    }
}

// ---- the nonuniform cases' inputs and their INDEPENDENT expectation (Review 168 DRAFT-8.2) ----
// All three are pinned here, in f64, and the device output is compared against them. q, K and V are nonconstant in the
// DIMENSION index, so lanes 1..31 of the subgroup carry real work (lane 0 alone owns only dims 0..3); K and V are both
// nonconstant in the LAYER and the kv head, so a wrong ring plane or a wrong GQA group shows up in the score AND in the
// value; V grows with the key's absolute position, so an extra or a missing key is visible. The dot is UNSCALED exactly
// as the component computes it (the full block pass applies its own factor later, and this component must not).
static constexpr double QK_SCALE = 8.0;                       // |q| <= 0.75, |k| <= 0.63: the largest score this case reaches is 1.08,
static constexpr double BIG_VALUE = 256.0;                    // so the weights span about 7:1 - peaked enough that the DOT matters
static double q_val(int r, int h, int d) { return (((r * 5 + h * 3 + d * 11) % 13) - 6) / 64.0 * QK_SCALE; }
static double k_val(int l, int g, int p, int d) { return (((d * 7 + g * 5 + l * 3 + p) % 11) - 5) / 64.0 * QK_SCALE; }
// per_pos is 0.05 for C8a (32 keys, positions 0..31: measured max |out| 1.66) and 0.0002 for C8b (2076 keys, positions
// up to 2075: measured max |out| 3.02) - both cases live at |out| ~ 1, so ONE absolute tolerance serves them. big_from..
// big_to carry BIG_VALUE times the value: in C8b those are the history positions the STRICT window hides from the later
// rows, and at 256x a key that should have stayed hidden moves an output by 2.2e-3 on the least affected sampled row and
// by 2.3e-1 at worst, against the pinned 1e-4 - a window off-by-one cannot hide inside float error.
static double v_val(int l, int g, int p, int d, double per_pos, int big_from, int big_to) {
    const double big = (p >= big_from && p <= big_to) ? BIG_VALUE : 1.0;
    return big * (per_pos * (double) p + 0.01 * (l + 1) + 0.1 * g + 0.001 * d);
}

static void fill_q(std::vector<float> & q) {
    for (int r = 0; r < DflashMuse::T; ++r)
        for (int h = 0; h < DflashMuse::NH; ++h)
            for (int d = 0; d < DflashMuse::HD; ++d)
                q[((size_t) r * DflashMuse::NH + h) * DflashMuse::HD + d] = (float) q_val(r, h, d);
}

// one position's K / V rows for one (layer, kv head) of the staged feed buffer
static void fill_kv_plane(float * k, float * v, int l, int g, int p, double per_pos, int big_from, int big_to) {
    for (int d = 0; d < DflashMuse::HD; ++d) {
        k[d] = (float) k_val(l, g, p, d);
        v[d] = (float) v_val(l, g, p, d, per_pos, big_from, big_to);
    }
}

// keys must be ASCENDING (history rows then block rows, which is also the order the kernel walks them)
static void check_nonuniform(const char * what, const std::vector<int> & keys, const std::vector<float> & out, double per_pos,
                             int big_from, int big_to, int layer, int pos, double tol) {
    for (size_t i = 0; i < out.size(); ++i)
        if (!std::isfinite(out[i])) { report(false, what, "NONFINITE output at element " + std::to_string(i)); return; }
    std::vector<int> vis;                                        // the keys this row's query may see, in the walked order
    vis.reserve(keys.size());
    std::vector<double> sc(keys.size()), w(keys.size());
    double worst = 0.0;
    int wr = 0, wh = 0, wd = 0, over = 0;
    double got_at = 0.0, want_at = 0.0;
    for (int r = 0; r < DflashMuse::T; ++r)
        for (int h = 0; h < DflashMuse::NH; ++h) {
            const int kv = h / (DflashMuse::NH / DflashMuse::NKV), qp = pos + r;
            vis.clear();
            for (int p : keys)
                if (qp - DflashMuse::WIN < p && p < qp + DflashMuse::WIN) vis.push_back(p);   // STRICT, PER QUERY
            if (vis.empty()) { report(false, what, "internal: row " + std::to_string(r) + " sees no key in the reference"); return; }
            const size_t n = vis.size();
            double mx = -INFINITY;
            for (size_t i = 0; i < n; ++i) {
                double s = 0.0;
                const int p = vis[i];
                for (int d = 0; d < DflashMuse::HD; ++d) s += q_val(r, h, d) * k_val(layer, kv, p, d);   // UNSCALED, as pinned
                sc[i] = s;
                if (s > mx) mx = s;
            }
            double den = 0.0;
            for (size_t i = 0; i < n; ++i) { w[i] = std::exp(sc[i] - mx); den += w[i]; }
            for (int d = 0; d < DflashMuse::HD; ++d) {
                double num = 0.0;
                for (size_t i = 0; i < n; ++i) num += w[i] * v_val(layer, kv, vis[i], d, per_pos, big_from, big_to);
                const double want = num / den, got = out[((size_t) r * DflashMuse::NH + h) * DflashMuse::HD + d];
                const double dev = std::fabs(got - want);
                if (dev > worst) { worst = dev; wr = r; wh = h; wd = d; got_at = got; want_at = want; }
                if (dev > tol) ++over;
            }
        }
    char buf[256];
    snprintf(buf, sizeof buf, "%d rows x %d heads x %d dims against the f64 CPU softmax: worst abs dev %g at row %d head %d (kv %d) dim %d, got %.9g want %.9g, tol %g, %d over",
             DflashMuse::T, DflashMuse::NH, DflashMuse::HD, worst, wr, wh, wh / (DflashMuse::NH / DflashMuse::NKV), wd, got_at, want_at, tol, over);
    report(worst <= tol, what, buf);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s DRAFTER.GGUF\n", argv[0]);
        return 2;
    }
    try {
        DflashMuse m(argv[1], 202048);                                   // the tested v4 loader: all 81 tensors
        printf("ok    loader ran for the checks: %s (%zu staged weight bytes)\n", argv[1], m.bytes());
        const size_t Q = (size_t) DflashMuse::T * DflashMuse::NH * DflashMuse::HD, KV = (size_t) DflashMuse::T * DflashMuse::NKV * DflashMuse::HD;
        std::vector<float> q(zero(Q)), kb(zero(KV)), vb(KV, 0.0f), out(Q, -9.0f);
        std::vector<float> kv(zero((size_t) DflashMuse::NL * DflashMuse::NKV * 2 * DflashMuse::HD));
        MuseState s;

        // G1 / G2: the slot-legality refusals a caller hits by using a slot it never reset, reachable BEFORE any
        // allocation. They are checked first because after that every case runs on an allocated ring.
        expect_feed_reject({"G1 feed on an unreset slot REJECTS", "ring is not allocated", "guard: ring not allocated (feed)", 0, 0, 0, false}, m, s, 0, kv);
        expect_attn_reject({"G2 attn on an unreset slot REJECTS", "ring is not allocated", "guard: ring not allocated (attn)", 0, 0, 0, false}, m, s, 0, 0, q, kb, vb, out);
        m.muse_reset(s);
        cover("muse_reset and the slot ring allocation");

        // C0 fresh block, no history: keys = the block rows 0..15 only. Mean 7.5 for EVERY row (same set). A miss of the
        // block rows entirely would mean count 0 - impossible by construction, since l >= 1.
        set_blk(vb, 0);
        for (int layer = 0; layer < DflashMuse::NL; ++layer) {
            m.muse_attn(s, layer, 0, q.data(), kb.data(), vb.data(), out.data());
            check_out("C0 fresh block: block rows visible, all layers/heads/rows", out, 7.5, "a ring-row leak changes the mean");
        }
        cover("C0 block-only keys through all 5 layers, 32 heads and 128 dims");

        // C1 noncausal block: history 0..999 + anchor 1000 -> every row sees [0..1015], INCLUDING future rows. Mean
        // 507.5. Causal-within-block would give 500.0 at row 0; ignoring the block rows gives 499.5.
        feed_run(m, s, 0, 1000);
        set_blk(vb, 1000);
        for (int layer = 0; layer < DflashMuse::NL; ++layer) {
            m.muse_attn(s, layer, 1000, q.data(), kb.data(), vb.data(), out.data());
            check_out("C1 future block rows ARE visible (noncausal .attention.causal=0)", out, 507.5,
                      "causal-within-block predicts row0 mean 500.0; block-blind predicts 499.5");
        }
        cover("C1 retained history and block keys together, noncausal within the block");

        // C2 strict per-query window on history: history 0..2999 (cap 3000 > WIN so lo rode to 952), anchor 3000.
        // Row 0 sees [953..3015] -> 1984.0; 952 is IN the ring but OUT of the window (first excluded). Row 7 sees
        // from 960 -> 1987.5; row 15 from 968 -> 1991.5 (an inclusive window gives 1983.5/1987.0/1991.0; a window never
        // applied reads every ring row: 1983.5 at every row - never the 1984.0/1987.5/1991.5 ladder).
        m.muse_reset(s);
        feed_run(m, s, 0, 3000);
        report(s.lo == 952 && s.hi == 3000 && s.cap == 3000, "C2 band after wrap: lo rode the floor to 952",
               "lo " + std::to_string(s.lo) + " hi " + std::to_string(s.hi) + " cap " + std::to_string(s.cap));
        check_ring_holds("C2 the wrapped ring HOLDS positions 952..2999, byte for byte", s, 952, 3000);
        set_blk(vb, 3000);
        for (int layer = 0; layer < DflashMuse::NL; ++layer) {
            m.muse_attn(s, layer, 3000, q.data(), kb.data(), vb.data(), out.data());
            bool pass = true;
            const double want[3] = {1984.0, 1987.5, 1991.5};
            const int rows[3] = {0, 7, 15};
            for (int t = 0; t < 3 && pass; ++t)
                for (int hh = 0; hh < DflashMuse::NH && pass; ++hh) {
                    const float got0 = out[((size_t) rows[t] * DflashMuse::NH + hh) * DflashMuse::HD];
                    const float got1 = out[((size_t) rows[t] * DflashMuse::NH + hh) * DflashMuse::HD + 1];
                    if (!std::isfinite(got0) || !std::isfinite(got1) || got0 != (float) want[t] || got1 != 1.0f) pass = false;
                }
            report(pass, ("C2 layer " + std::to_string(layer) + ": oldest visible 953/960/968; first excluded 952/959/967").c_str(),
                   pass ? "" : "row 0/7/15 means != 1984.0/1987.5/1991.5 (or nonfinite): an inclusive window gives 1983.5/1987.0/1991.0, no window flattens the ladder");
        }
        cover("C2 the strict per-query window over a wrapped ring, all 5 layers, exact means");

        // C3 legal rewind after a wrap: feed 0..2049 (lo 2), re-feed 2049 (legal: oldest needed 2 >= floor 2), then
        // draft at 2050: row 0 sees [3..2065] -> 1034.0 (the ring holds from 2; key 2 is the first WINDOW-excluded);
        // row 15 sees [18..2065] -> 1041.5.
        m.muse_reset(s);
        feed_run(m, s, 0, 2050);
        set_kv(kv, 2049);
        bool threw = false;
        try {
            m.muse_feed(s, 2049, kv.data());
        } catch (const std::exception &) {
            threw = true;
        }
        report(!threw && s.lo == 2 && s.hi == 2050 && s.cap == 2050, "C3 legal rewind to 2049 accepted, state (2, 2050, 2050)",
               threw ? "it threw" : "lo " + std::to_string(s.lo) + " hi " + std::to_string(s.hi) + " cap " + std::to_string(s.cap));
        if (!threw) cover("a legal rewind-and-re-feed of the last position");
        set_blk(vb, 2050);
        m.muse_attn(s, 0, 2050, q.data(), kb.data(), vb.data(), out.data());
        {
            const float got0 = out[0], got15 = out[((size_t) 15 * DflashMuse::NH + 0) * DflashMuse::HD];
            report(std::isfinite(got0) && std::isfinite(got15) && got0 == 1034.0f && got15 == 1041.5f,
                   "C3 draft after legal rewind (row0 1034.0 row15 1041.5)", "got " + std::to_string(got0) + " / " + std::to_string(got15));
        }

        // C4 overwritten history: a rewind to 2048 NEEDS key 1, and the floor is 2 (the wrap took it) -> REJECT naming
        // that, with counters AND ring bytes untouched, and the draft after the rejection still exactly right.
        set_kv(kv, 2048);
        expect_feed_reject({"C4 rewind to 2048 (oldest needed 1 < floor 2) REJECTS", "cannot restore those bytes", "feed refusal: the retained floor (stale history)", 2, 2050, 2050, true}, m, s, 2048, kv);
        m.muse_attn(s, 0, 2050, q.data(), kb.data(), vb.data(), out.data());
        {
            const float got0 = out[0];
            report(std::isfinite(got0) && got0 == 1034.0f, "C4 draft after the rejected rewind unchanged (1034.0)", "got " + std::to_string(got0));
        }

        // C5 missing prefix: a jump leaves positions unfed -> REJECT with counters and bytes untouched (at the very
        // start, then mid-history where it really matters), and the contiguous feed and draft after it are exact.
        m.muse_reset(s);
        set_kv(kv, 1500);
        expect_feed_reject({"C5 first feed jumps to 1500 (prefix 0..1499 unfed) REJECTS", "unfed", "feed refusal: a missing prefix", 0, 0, 0, true}, m, s, 1500, kv);
        feed_run(m, s, 0, 6);
        set_kv(kv, 7);
        expect_feed_reject({"C5 feed jumps 6 -> 7 (position 6 unfed) REJECTS", "unfed", "feed refusal: a gap mid-history", 0, 6, 6, true}, m, s, 7, kv);
        set_kv(kv, 6);
        m.muse_feed(s, 6, kv.data());                                       // the gap closed by feeding 6 at last
        set_blk(vb, 7);
        m.muse_attn(s, 0, 7, q.data(), kb.data(), vb.data(), out.data());
        check_out("C5 draft after closing the gap (visible [0..22])", out, 11.0, "any skipped feed shifts the mean");

        // C6 state legality: hi past cap (a claim past the high-water mark) and an anchor the ring does not end at.
        MuseState s6;
        m.muse_reset(s6);
        feed_run(m, s6, 0, 10);
        set_blk(vb, 10);
        s6.hi = 11;                                                          // crafted: a row cap never fed
        expect_attn_reject({"C6 hi (11) > cap (10) REJECTS", "lo <= hi <= cap", "guard: hi above the high-water mark", 0, 11, 10, true}, m, s6, 0, 11, q, kb, vb, out);
        s6.hi = 10;
        expect_attn_reject({"C6 anchor 11 with the ring ending at 10 REJECTS", "feed up to the anchor", "guard: the ring does not end at the anchor", 0, 10, 10, true}, m, s6, 0, 11, q, kb, vb, out);
        m.muse_attn(s6, 0, 10, q.data(), kb.data(), vb.data(), out.data());
        check_out("C6 legal anchor 10 after the state was restored (visible [0..25])", out, 12.5, "the mean shifts if 26 counted");

        // C7 reset makes stale bytes unreachable: after the wrapped state, reset + a short feed must draft purely from
        // the new history - ring rows 100..115 still hold positions 2100..2115, and reading any would wreck the mean.
        m.muse_reset(s);
        feed_run(m, s, 0, 100);
        check_ring_holds("C7 a fresh feed holds positions 0..99 in the ring, byte for byte", s, 0, 100);
        set_blk(vb, 100);
        m.muse_attn(s, 0, 100, q.data(), kb.data(), vb.data(), out.data());
        check_out("C7 reset clears trust: fresh [0..115] only (old 2100-era rows unread)", out, 57.5, "a leaked stale row pulls the mean far from 57.5");

        // G3..G12 the remaining refusals, each by its own reason and, where a write was attempted, with every ring byte
        // compared. The two muse_attn history checks G11 / G12 (Review 168 DRAFT-8.1) need a CRAFTED lo: a legal feed can
        // never leave lo outside [floor, oldest needed], so the craft is stated on the line and no legal path is implied.
        expect_feed_reject({"G3 a negative position REJECTS before any arithmetic", "is negative", "guard: negative position (feed)", 0, 100, 100, false}, m, s, -1, kv);
        expect_attn_reject({"G4 a negative anchor REJECTS before any arithmetic", "is negative", "guard: negative anchor (attn)", 0, 100, 100, false}, m, s, 0, -1, q, kb, vb, out);
        expect_attn_reject({"G5 anchor past the position ceiling REJECTS before any arithmetic", "largest anchor", "guard: position ceiling (attn)", 0, 100, 100, false},
                           m, s, 0, DflashMuse::MAX_POS + 1, q, kb, vb, out);
        expect_feed_reject({"G6 feed past the position ceiling REJECTS before any arithmetic", "largest anchor", "guard: position ceiling (feed)", 0, 100, 100, false}, m, s, DflashMuse::MAX_POS + 1, kv);
        expect_attn_reject({"G7 layer 5 REJECTS (there are 5, numbered 0..4)", "layer must be 0..4", "guard: layer range", 0, 100, 100, false}, m, s, DflashMuse::NL, 100, q, kb, vb, out);
        {
            s.lo = 101;                                                      // crafted: lo above hi
            expect_attn_reject({"G8 lo (101) above hi (100) REJECTS as an inconsistent state", "lo <= hi <= cap", "guard: lo above hi", 101, 100, 100, true}, m, s, 0, 100, q, kb, vb, out);
            s.lo = 0;
            s.poisoned = true;                                               // crafted: what a failed device write sets
            expect_attn_reject({"G9 a poisoned slot REJECTS a draft", "poisoned", "guard: poisoned slot (attn)", 0, 100, 100, true, true}, m, s, 0, 100, q, kb, vb, out);
            expect_feed_reject({"G10 a poisoned slot REJECTS a feed too", "poisoned", "guard: poisoned slot (feed)", 0, 100, 100, true, true}, m, s, 100, kv);
            s.poisoned = false;
        }
        {
            m.muse_reset(s);
            feed_run(m, s, 0, 3000);                                         // floor 952; a block at 3000 needs key 953
            set_blk(vb, 3000);
            s.lo = 951;                                                      // crafted: one row below what the wrap retained
            expect_attn_reject({"G11 lo 951 below the retained floor 952 REJECTS as stale", "overwrote (stale)", "muse_attn: the retained floor (a wrapped row would score as a key)", 951, 3000, 3000, true},
                               m, s, 0, 3000, q, kb, vb, out);
            s.lo = 954;                                                      // crafted: the key at 953 is MISSING
            expect_attn_reject({"G12 lo 954 above the oldest needed key 953 REJECTS as a gap", "gap of missing keys", "muse_attn: missing history (silently fewer keys than the reference)", 954, 3000, 3000, true},
                               m, s, 0, 3000, q, kb, vb, out);
            s.lo = 952;                                                      // restored: the same draft is exact again
            m.muse_attn(s, 0, 3000, q.data(), kb.data(), vb.data(), out.data());
            {
                bool g13_ok = true;
                for (int t = 0; t < DflashMuse::T && g13_ok; ++t) {
                    const float want0 = 1984.0f + 0.5f * (float) t;
                    for (int h = 0; h < DflashMuse::NH && g13_ok; ++h) {
                        const float * r = out.data() + ((size_t) t * DflashMuse::NH + h) * DflashMuse::HD;
                        if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || r[0] != want0 || r[1] != 1.0f) g13_ok = false;
                        for (int d = 2; d < DflashMuse::HD && g13_ok; ++d)
                            if (!std::isfinite(r[d]) || r[d] != 0.0f) g13_ok = false;
                    }
                }
                report(g13_ok, "G13 the draft after both crafted history refusals is still exactly right (row t sees [953+t..3015], mean 1984.0+0.5*t)",
                       g13_ok ? "" : "per-row strict window ladder 1984.0..1991.5 did not hold after history refusals");
            }
        }

        // C8a nonuniform scores, small: history 0..15 + the block at 16, so every row sees 16 history rows and 16 block
        // rows. Layers 0 and 4 are both read from the same fed history, so a ring plane mixed up cannot cancel out.
        {
            const double per = 0.05;                                        // outputs of order 1, as in C8b: one absolute tolerance covers both
            const int big_from = -1, big_to = -2;                            // no amplified keys here
            m.muse_reset(s);
            std::vector<float> qn(zero(Q)), kbn(zero(KV)), vbn(KV, 0.0f), outn(Q, -9.0f);
            fill_q(qn);
            for (int p = 0; p < 16; ++p) {
                for (int l = 0; l < DflashMuse::NL; ++l)
                    for (int g = 0; g < DflashMuse::NKV; ++g)
                        fill_kv_plane(kv.data() + ((size_t) (l * DflashMuse::NKV + g) * 2 + 0) * DflashMuse::HD,
                                      kv.data() + ((size_t) (l * DflashMuse::NKV + g) * 2 + 1) * DflashMuse::HD, l, g, p, per, big_from, big_to);
                m.muse_feed(s, p, kv.data());
            }
            std::vector<int> keys;
            for (int p = 0; p < 16; ++p) keys.push_back(p);
            for (int i = 0; i < DflashMuse::T; ++i) keys.push_back(16 + i);
            double tail = 0.0;
            for (int d = 4; d < DflashMuse::HD; ++d) tail += std::fabs(q_val(3, 9, d) * k_val(2, 5, 7, d));
            report(tail > 0.01, "C8a lanes 1..31 carry real work (dims 4..127 of one row's dot are nonzero)",
                   "sum |q*k| over dims 4..127 = " + std::to_string(tail) + " (lane 0 owns only dims 0..3)");
            if (tail > 0.01) cover("a dimension past lane zero contributes to the score");
            for (int layer : {0, 4}) {
                for (int i = 0; i < DflashMuse::T; ++i)
                    for (int g = 0; g < DflashMuse::NKV; ++g)
                        fill_kv_plane(kbn.data() + ((size_t) i * DflashMuse::NKV + g) * DflashMuse::HD,
                                      vbn.data() + ((size_t) i * DflashMuse::NKV + g) * DflashMuse::HD, layer, g, 16 + i, per, big_from, big_to);
                m.muse_attn(s, layer, 16, qn.data(), kbn.data(), vbn.data(), outn.data());
                char w[128];
                snprintf(w, sizeof w, "C8a layer %d: nonuniform q/K/V over history + block rows, against the f64 CPU softmax", layer);
                check_nonuniform(w, keys, outn, per, big_from, big_to, layer, 16, TOL_NONUNIFORM);
                double far = 0.0;                                            // the output must actually depend on the plane
                for (size_t i = 0; i < outn.size(); ++i) far = std::max(far, (double) std::fabs(outn[i]));
                report(std::isfinite(far) && far > 1.0, (std::string("C8a layer ") + std::to_string(layer) + ": the output rows are large and finite").c_str(),
                       "largest |out| = " + std::to_string(far));
            }
            cover("C8a nonuniform scores for all 32 heads (GQA group 4) on two layers");
        }

        // C8b the same nonuniform inputs with the window BOUNDING at a wrapped edge: history 0..2059, anchor 2060, so
        // row r must not see positions at or below 12 + r. Positions 0..30 carry 256x the value, so a key leaking across
        // the edge moves an output by 2.2e-3 on the least affected sampled row and 2.3e-1 at worst against the pinned
        // 1e-4: neither an inclusive window nor an unapplied one can hide (the paper table is in this file's header).
        {
            const double per = 0.0002;
            const int big_from = 0, big_to = 30;
            m.muse_reset(s);
            std::vector<float> qn(zero(Q)), kbn(zero(KV)), vbn(KV, 0.0f), outn(Q, -9.0f);
            fill_q(qn);
            for (int p = 0; p < 2060; ++p) {
                for (int l = 0; l < DflashMuse::NL; ++l)
                    for (int g = 0; g < DflashMuse::NKV; ++g)
                        fill_kv_plane(kv.data() + ((size_t) (l * DflashMuse::NKV + g) * 2 + 0) * DflashMuse::HD,
                                      kv.data() + ((size_t) (l * DflashMuse::NKV + g) * 2 + 1) * DflashMuse::HD, l, g, p, per, big_from, big_to);
                m.muse_feed(s, p, kv.data());
            }
            report(s.lo == 12 && s.hi == 2060 && s.cap == 2060, "C8b band after the wrap: lo 12, hi 2060, cap 2060",
                   "lo " + std::to_string(s.lo) + " hi " + std::to_string(s.hi) + " cap " + std::to_string(s.cap));
            for (int i = 0; i < DflashMuse::T; ++i)
                for (int g = 0; g < DflashMuse::NKV; ++g)
                    fill_kv_plane(kbn.data() + ((size_t) i * DflashMuse::NKV + g) * DflashMuse::HD,
                                  vbn.data() + ((size_t) i * DflashMuse::NKV + g) * DflashMuse::HD, 2, g, 2060 + i, per, big_from, big_to);
            std::vector<int> keys;
            for (int p = 0; p < 2060; ++p) keys.push_back(p);
            for (int i = 0; i < DflashMuse::T; ++i) keys.push_back(2060 + i);
            m.muse_attn(s, 2, 2060, qn.data(), kbn.data(), vbn.data(), outn.data());
            check_nonuniform("C8b strict window at a binding edge: row r sees 13+r..2075 and must not see 0..12+r", keys, outn, per, big_from, big_to, 2, 2060, TOL_NONUNIFORM);
            cover("C8b the strict per-query window over a wrapped ring with nonuniform scores and a f64 reference");
        }

        // ---- D9.1: the recovery delta's own cases (Review R10) ----
        // Install the seam once. With g_fault null, fault_at returns 0 at every point, so the entries take their
        // real device path exactly as before; FaultOn arms one named point and restores null on scope exit.
        m.set_fault_hook(fault_at);
        // D1 first use and repeated valid calls. The four staging buffers are private, so they are proved through
        // the production path that uses them rather than by inspecting them: every call below stages into all four
        // and reads the result back, so a buffer that was never allocated, or one reused across calls carrying
        // stale bytes, changes the mean. Two slots run in sequence because the staging buffers are members of the
        // DflashMuse object and every slot shares them; the second slot's output must be exactly as correct as the
        // first, which is what "a second slot does not inherit the first's bytes" means when nothing has failed.
        set_blk(vb, 0);
        MuseState s_rep;
        m.muse_reset(s_rep);
        for (int rep = 0; rep < 3; ++rep) {
            m.muse_attn(s_rep, 0, 0, q.data(), kb.data(), vb.data(), out.data());
            check_out(("D1 repeated valid attention on a fresh slot, pass " + std::to_string(rep)).c_str(), out, 7.5,
                      "a staging buffer reused across calls with stale bytes changes the mean");
        }
        // History 0..23 plus the block rows at anchor 24, so every row sees positions 0..39 and the mean is
        // (0 + 39) / 2 = 19.5. Causal-within-block would give 12.0 at row 0 and block-blind 11.5, so this number
        // separates all three. The block rows must be set for the NEW anchor, not the old one.
        feed_run(m, s_rep, 0, 24);
        set_blk(vb, 24);
        m.muse_attn(s_rep, 0, 24, q.data(), kb.data(), vb.data(), out.data());
        check_out("D1 attention after a feed on the same slot", out, 19.5,
                  "a fed history that did not land shifts the mean; causal-within-block predicts 12.0");
        // The second slot shares every staging buffer with the first. Reset, feed and attend on it: if the shared
        // buffers carried the first slot's bytes, this mean would not be 7.5.
        MuseState s_second;
        m.muse_reset(s_second);
        set_blk(vb, 0);
        m.muse_attn(s_second, 0, 0, q.data(), kb.data(), vb.data(), out.data());
        check_out("D1 a second slot on the shared staging buffers is unaffected by the first", out, 7.5,
                  "the shared staging buffers carried the first slot's bytes");
        cover("D1 first use, two repeats and a second slot establish all four staging buffers through the production path");

        // D2 a device error that was ALREADY pending must be refused by name, before anything is issued.
        // Review R10 F2: the previous induction - a copy to an invalid device pointer - was not proof of a pending
        // error, and the helpers that verify it (hipGetErrorString, ring_image) make HIP calls of their own between
        // the induction and the guard, so what they observe is not what the induction left. The seam puts the
        // pending error at the guard itself with no intervening device call, and the snapshot is taken BEFORE the
        // error is set up, so the guard is the next observation after it.
        MuseState s_err;
        m.muse_reset(s_err);
        feed_run(m, s_err, 0, 8);                                   // real history, so "nothing moved" is meaningful
        const std::vector<float> err_before = ring_image(s_err);    // snapshot BEFORE the prior error exists
        set_out_sentinel(out);
        {
            const FaultOn f("prior.error");
            expect_feed_reject({"D2a a seam-declared prior error REFUSES the feed before issuing", "already pending from earlier work",
                                "guard: a pre-existing device error (feed)", 0, 8, 8, true}, m, s_err, 8, kv);
            expect_attn_reject({"D2b a seam-declared prior error REFUSES attention before issuing", "already pending from earlier work",
                                "guard: a pre-existing device error (attn)", 0, 8, 8, true}, m, s_err, 0, 8,
                               q, kb, vb, out);
        }
        report(ring_first_diff(err_before, ring_image(s_err)) == std::numeric_limits<size_t>::max(),
               "D2 neither refusal wrote a ring byte", "the ring changed under a pre-issue rejection");
        report(out_is_sentinel(out), "D2 neither refusal wrote the output buffer",
               "the output changed under a pre-issue rejection");
        report(!s_err.poisoned && s_err.hi == 8,
               "D2 neither refusal poisoned the slot or advanced the history", "a pre-issue rejection moved the slot");
        // Review R10 review 3, F2: the busy flag is checked on the PRE-ISSUE side too. A rejection that happens
        // before anything was issued must not claim a device access, or every later refusal for "busy" is worthless.
        report(!s_err.ring_busy, "D2 neither pre-issue rejection left the slot busy",
               "a rejection before the issue point claimed a device access that never happened");
        // A pre-issue rejection changes nothing, so the slot is still usable: this is the proven half.
        m.muse_feed(s_err, 8, kv.data());
        report(s_err.hi == 9 && !s_err.poisoned, "D2 the slot is still usable after a pre-issue rejection",
               "a proven pre-issue rejection left the slot unusable");
        m.muse_reset(s_err);
        cover("D2 a pre-existing device error is refused by name on both paths, with no ring byte, no output and no state moved");

        // ---- D3..D7 the transitions the seam makes reachable (Review R10 F3) ----
        // Each case drives ONE named point and checks the reaction the source promises. The hook stands in for a
        // device failure at that point; the refusal, the poison and the quarantine that follow are the production
        // ones. What is NOT proved is that a real device reports a failure there.

        // D3 a staging copy failure lands BEFORE the kernel, so nothing was issued: no history advances, the ring
        // is untouched, and the slot stays usable. This is the proven pre-issue half on the staging path.
        MuseState s_stg;
        m.muse_reset(s_stg);
        feed_run(m, s_stg, 0, 8);
        const std::vector<float> stg_before = ring_image(s_stg);
        {
            const FaultOn f("feed.staging");
            expect_feed_reject({"D3 a staging copy failure REFUSES the feed and advances no history",
                                "muse_feed staging failed", "guard: staging copy failure (feed)", 0, 8, 8, true},
                               m, s_stg, 8, kv);
        }
        report(ring_first_diff(stg_before, ring_image(s_stg)) == std::numeric_limits<size_t>::max(),
               "D3 the staging failure wrote no ring byte", "a pre-issue staging failure touched the ring");
        report(!s_stg.poisoned && s_stg.hi == 8,
               "D3 the staging failure left the slot unpoisoned and the history unmoved",
               "a pre-issue staging failure moved the slot");
        report(!s_stg.ring_busy, "D3 the staging failure left the slot NOT busy",
               "a staging copy that never issued a kernel claimed a device access");
        m.muse_feed(s_stg, 8, kv.data());
        report(s_stg.hi == 9, "D3 the slot is still usable after a staging failure",
               "a pre-issue staging failure left the slot unusable");

        // D3b the same pre-issue promise on the attention staging path: the copy lands before the kernel, so the
        // ring is untouched, the slot is untouched, and the caller's output buffer is genuinely untouched. This is
        // the one place the strong "output buffer is untouched" wording is still proven.
        MuseState s_as;
        m.muse_reset(s_as);
        feed_run(m, s_as, 0, 8);
        set_blk(vb, 8);
        const std::vector<float> as_before = ring_image(s_as);
        set_out_sentinel(out);
        {
            const FaultOn f("attn.staging");
            expect_attn_reject({"D3b an attention staging failure leaves the ring, the slot and the output untouched",
                                "muse_attn staging failed", "guard: staging copy failure (attn)",
                                0, 8, 8, true}, m, s_as, 0, 8, q, kb, vb, out);
        }
        report(ring_first_diff(as_before, ring_image(s_as)) == std::numeric_limits<size_t>::max(),
               "D3b the attention staging failure wrote no ring byte", "a pre-issue staging failure touched the ring");
        report(out_is_sentinel(out), "D3b the output buffer really was not written",
               "a pre-issue staging failure wrote the output it claims is untouched");
        report(!s_as.poisoned && s_as.hi == 8,
               "D3b the attention staging failure left the slot unpoisoned and the history unmoved",
               "a pre-issue staging failure moved the slot");
        report(!s_as.ring_busy, "D3b the attention staging failure left the slot NOT busy",
               "an attention staging copy that never issued a kernel claimed a device access");

        // D4 a feed failure AT or AFTER the issue point is a different promise: the row may be partial, so the
        // counters must not advance, the slot must be poisoned, and the shared staging must be held.
        MuseState s_ln;
        m.muse_reset(s_ln);
        feed_run(m, s_ln, 0, 8);
        {
            const FaultOn f("feed.launch");
            expect_feed_reject({"D4a a feed launch failure poisons the slot and holds the shared staging",
                                "AFTER the write was issued", "guard: post-issue launch failure (feed)",
                                0, 8, 8, false, true}, m, s_ln, 8, kv);
        }
        report(s_ln.poisoned, "D4a the slot is poisoned after a post-issue launch failure",
               "a post-issue launch failure left the slot usable");
        // Review R10 review 3, F2: busy AND poisoned. The write was issued and never proven complete, so the busy
        // marker is what makes teardown decidable; poisoned is what makes the ring untrustworthy. Either alone is
        // a different, weaker promise.
        report(s_ln.ring_busy, "D4a the slot is BUSY after a post-issue launch failure",
               "an issued-but-unproven write left no busy marker, so teardown could not decide");
        report(s_ln.hi == 8, "D4a the history did NOT advance on a failed feed",
               "a failed feed published a row that may be partial");
        m.muse_reset(s_ln);                                         // proven drain clears the hold before D4b

        MuseState s_sy;
        m.muse_reset(s_sy);
        feed_run(m, s_sy, 0, 8);
        {
            const FaultOn f("feed.sync");
            expect_feed_reject({"D4b a feed completion failure poisons the slot and holds the shared staging",
                                "muse_feed did not complete", "guard: post-issue completion failure (feed)",
                                0, 8, 8, false, true}, m, s_sy, 8, kv);
        }
        report(s_sy.poisoned && s_sy.hi == 8,
               "D4b the completion failure poisoned the slot without advancing the history",
               "a failed completion published a row or left the slot usable");
        report(s_sy.ring_busy, "D4b the slot is BUSY after a completion failure",
               "an issued-but-unproven write left no busy marker, so teardown could not decide");
        m.muse_reset(s_sy);

        // D5 an attention failure never writes the ring, so it must NOT poison the slot - but it must hold the
        // shared staging and give no output credit. Quarantining at the ownership level actually affected.
        //
        // Review R10 review 2: the earlier version reset before testing another slot, so omitting the attention
        // quarantine entirely would still have passed. A VALID second slot is now prepared BEFORE the injection,
        // so what it meets afterwards is the staging hold and nothing else. If the hold were dropped, the second
        // slot would proceed and every D5x2..D5x5 assertion below would fail.
        MuseState s_al;
        m.muse_reset(s_al);
        feed_run(m, s_al, 0, 8);
        set_blk(vb, 8);
        MuseState s_w;                                             // ready and valid BEFORE anything fails
        m.muse_reset(s_w);
        feed_run(m, s_w, 0, 8);
        set_blk(vb, 8);
        const std::vector<float> w_before = ring_image(s_w);

        set_out_sentinel(out);
        {
            const FaultOn f("attn.launch");
            expect_attn_reject({"D5a an attention launch failure holds the staging and gives no output credit",
                                "AFTER the kernel was issued", "guard: post-issue launch failure (attn)",
                                0, 8, 8, true}, m, s_al, 0, 8, q, kb, vb, out);
        }
        report(out_is_sentinel(out), "D5a the output buffer was not credited after a launch failure",
               "a failed launch produced an output a caller could treat as valid");
        report(!s_al.poisoned && s_al.hi == 8,
               "D5a attention did NOT poison the slot: it never writes the ring",
               "an attention failure poisoned a slot whose ring it never touched");
        // Review R10 review 3, F2: busy WITHOUT poison is the exact pair this entry promises, and it is the pair
        // poisoned alone cannot express. The kernel was issued and reads the ring, so the busy marker must be set;
        // the ring was never written, so the slot must stay unpoisoned.
        report(s_al.ring_busy, "D5a the slot IS busy after an attention launch failure",
               "a kernel that reads the ring was issued but never proven complete, and nothing records it");
        // the hold must deny the READY second slot on both paths, before any reset touches anything
        expect_feed_reject({"D5a2 while the staging is held the ready second slot's FEED is denied",
                            "shared staging buffers are still held", "guard: attention hold denies a ready slot (feed)",
                            0, 8, 8, true}, m, s_w, 8, kv);
        expect_attn_reject({"D5a3 while the staging is held the ready second slot's ATTENTION is denied",
                            "shared staging buffers are still held", "guard: attention hold denies a ready slot (attn)",
                            0, 8, 8, true}, m, s_w, 0, 8, q, kb, vb, out);
        report(ring_first_diff(w_before, ring_image(s_w)) == std::numeric_limits<size_t>::max(),
               "D5a4 the denied second slot wrote no ring byte", "a denied slot moved its ring");
        {
            bool threw = false;
            std::string why;
            try { m.muse_feed(s_w, 8, kv.data()); } catch (const std::exception & e) { threw = true; why = e.what(); }
            report(threw && why.find("attention kernel in flight") != std::string::npos,
                   "D5a5 the hold retains the FIRST cause: the attention kernel in flight",
                   "the cause was displaced; it no longer names the attention launch that holds the staging");
        }
        {
            const FaultOn f("reset.drain");
            bool threw = false;
            std::string why;
            try { m.muse_reset(s_al); } catch (const std::exception & e) { threw = true; why = e.what(); }
            report(threw && why.find("the device did not drain") != std::string::npos,
                   "D5a6 a FAILED drain refuses the reset and names the drain",
                   "a failed drain did not refuse with the drain as its cause");
        }
        expect_feed_reject({"D5a7 after a FAILED drain the hold STILL denies the second slot",
                            "shared staging buffers are still held", "guard: failed drain preserves the hold",
                            0, 8, 8, true}, m, s_w, 8, kv);
        m.muse_reset(s_w);                                         // hook off: the drain is proven
        report(!s_w.poisoned && s_w.hi == 0,
               "D5a8 a proven drain clears the held slot for reuse", "a proven drain did not clear the slot");
        feed_run(m, s_w, 0, 8);
        report(s_w.hi == 8, "D5a9 the drained slot feeds again", "a drained slot could not be fed again");
        m.muse_reset(s_al);

        // D5b the same promise on the read-back path, with its own ready second slot.
        MuseState s_w2;
        m.muse_reset(s_w2);
        feed_run(m, s_w2, 0, 8);
        set_blk(vb, 8);
        const std::vector<float> w2_before = ring_image(s_w2);
        feed_run(m, s_al, 0, 8);                                   // s_al was reset above, so re-feed the anchor
        set_blk(vb, 8);
        set_out_sentinel(out);
        {
            const FaultOn f("attn.readback");
            expect_attn_reject({"D5b an attention read-back failure holds the staging and gives no output credit",
                                "read-back failed", "guard: post-issue read-back failure (attn)",
                                0, 8, 8, true}, m, s_al, 0, 8, q, kb, vb, out);
        }
        report(out_is_sentinel(out), "D5b the output buffer was not credited after a read-back failure",
               "a failed read-back produced an output a caller could treat as valid");
        report(!s_al.poisoned, "D5b the read-back failure did not poison the slot",
               "an attention read-back failure poisoned a slot whose ring it never touched");
        report(s_al.ring_busy, "D5b the slot IS busy after an attention read-back failure",
               "a kernel that reads the ring was issued but never proven complete, and nothing records it");
        expect_feed_reject({"D5b2 while the staging is held the ready second slot's FEED is denied",
                            "shared staging buffers are still held", "guard: read-back hold denies a ready slot (feed)",
                            0, 8, 8, true}, m, s_w2, 8, kv);
        expect_attn_reject({"D5b3 while the staging is held the ready second slot's ATTENTION is denied",
                            "shared staging buffers are still held", "guard: read-back hold denies a ready slot (attn)",
                            0, 8, 8, true}, m, s_w2, 0, 8, q, kb, vb, out);
        report(ring_first_diff(w2_before, ring_image(s_w2)) == std::numeric_limits<size_t>::max(),
               "D5b4 the denied second slot wrote no ring byte", "a denied slot moved its ring");
        {
            bool threw = false;
            std::string why;
            try { m.muse_attn(s_w2, 0, 8, q.data(), kb.data(), vb.data(), out.data()); }
            catch (const std::exception & e) { threw = true; why = e.what(); }
            report(threw && why.find("attention kernel in flight") != std::string::npos,
                   "D5b5 the hold retains the FIRST cause: the attention kernel in flight",
                   "the cause was displaced; it no longer names the attention launch that holds the staging");
        }
        // Review R10 review 3, F2: D5b was missing the failed-drain half that D5a already had, so the read-back
        // path proved the hold but never proved that a FAILED drain preserves it. A read-back failure holds the
        // staging exactly as a launch failure does, so the same promise must hold here.
        {
            const FaultOn f("reset.drain");
            bool threw = false;
            std::string why;
            try { m.muse_reset(s_al); } catch (const std::exception & e) { threw = true; why = e.what(); }
            report(threw && why.find("the device did not drain") != std::string::npos
                       && s_al.ring_busy && !s_al.poisoned,
                   "D5b6 a FAILED drain on the read-back path refuses, names the drain and keeps both flags",
                   "a failed drain did not refuse with the drain as its cause, or it moved the flags");
        }
        expect_feed_reject({"D5b7 after a FAILED drain the read-back hold STILL denies the second slot",
                            "shared staging buffers are still held", "guard: failed drain preserves the read-back hold",
                            0, 8, 8, true}, m, s_w2, 8, kv);
        m.muse_reset(s_w2);                                         // hook off: the drain is proven
        report(!s_w2.poisoned && s_w2.hi == 0 && !s_w2.ring_busy,
               "D5b8 a proven drain clears the read-back hold for reuse", "a proven drain did not clear the slot");
        feed_run(m, s_w2, 0, 8);
        report(s_w2.hi == 8, "D5b9 the drained slot feeds again", "a drained slot could not be fed again");
        m.muse_reset(s_al);

        // D6 while the staging is held, a SECOND slot must refuse before doing any work, and must keep the FIRST
        // cause: a later refusal may not displace the one that explains the quarantine. The second slot is reset
        // and fed BEFORE the failure, so what it hits is the staging refusal and not a missing ring.
        MuseState s_b;
        m.muse_reset(s_b);
        feed_run(m, s_b, 0, 8);
        MuseState s_h;
        m.muse_reset(s_h);
        feed_run(m, s_h, 0, 4);
        {
            const FaultOn f("feed.launch");
            bool threw = false;
            std::string why;
            try { m.muse_feed(s_h, 4, kv.data()); } catch (const std::exception & e) { threw = true; why = e.what(); }
            // Review R10 review 2: the EXACT cause, not merely any throw. A refusal for some other reason would
            // have satisfied the old check while proving nothing about the post-issue launch path.
            report(threw && why.find("AFTER the write was issued") != std::string::npos,
                   "D6 the inducing feed failed for the post-issue launch reason",
                   "the injected launch failure did not refuse with the post-issue cause");
        }
        expect_feed_reject({"D6a while the staging is held a second slot's feed refuses before work",
                            "shared staging buffers are still held", "guard: shared staging refusal (feed)",
                            0, 8, 8, true}, m, s_b, 8, kv);
        expect_attn_reject({"D6b while the staging is held a second slot's attention refuses before work",
                            "shared staging buffers are still held", "guard: shared staging refusal (attn)",
                            0, 8, 8, true}, m, s_b, 0, 8, q, kb, vb, out);
        {
            bool threw = false;
            std::string why;
            try { m.muse_feed(s_b, 8, kv.data()); } catch (const std::exception & e) { threw = true; why = e.what(); }
            report(threw && why.find("ring write in flight") != std::string::npos,
                   "D6c the second slot's refusal retains the FIRST cause",
                   "a later refusal displaced the cause that explains the quarantine");
        }

        // D7 reset is the only way out, and a drain that FAILED proves nothing - so it may clear nothing.
        {
            const FaultOn f("reset.drain");
            bool threw = false;
            std::string why;
            try { m.muse_reset(s_h); } catch (const std::exception & e) { threw = true; why = e.what(); }
            // Review R10 review 2: the EXACT cause. "Any throw" would also have accepted a refusal for an
            // unrelated reason, which would not have proved the drain path at all.
            report(threw && why.find("the device did not drain") != std::string::npos,
                   "D7a a failed drain REFUSES the reset and names the drain",
                   "a failed drain did not refuse with the drain as its cause");
        }
        report(s_h.poisoned, "D7a the slot stays poisoned after a failed drain",
               "a failed drain cleared a poisoned slot");
        // Review R10 review 3, F2: a failed drain proves nothing, so it may clear NOTHING - both flags stay exactly
        // as they were. Checking poison alone would have missed a drain that cleared busy and left poison behind.
        report(s_h.ring_busy, "D7a the slot stays BUSY after a failed drain",
               "a failed drain cleared the busy marker while the access is still unproven");
        expect_feed_reject({"D7b after a failed drain the staging is STILL held",
                            "shared staging buffers are still held", "guard: staging held after a failed drain",
                            0, 8, 8, true}, m, s_b, 8, kv);
        m.muse_reset(s_h);                                         // hook off: the drain is proven
        report(!s_h.poisoned && s_h.hi == 0,
               "D7c a proven drain clears the quarantine and the slot is reusable",
               "a proven drain did not clear the slot");
        report(!s_h.ring_busy, "D7c a proven drain clears the BUSY marker",
               "a drain that proved completion left the slot marked busy, so it could never be reused");
        feed_run(m, s_h, 0, 4);
        report(s_h.hi == 4, "D7c the slot feeds again after a proven drain",
               "a reset slot could not be fed again");

        // D7d resetting a DIFFERENT slot must not silently restore a poisoned ring: poison is per-slot.
        MuseState s_p;
        m.muse_reset(s_p);
        feed_run(m, s_p, 0, 4);
        {
            const FaultOn f("feed.sync");
            bool threw = false;
            try { m.muse_feed(s_p, 4, kv.data()); } catch (const std::exception & e) { threw = true; (void) e; }
            report(threw && s_p.poisoned, "D7d the inducing feed poisoned its slot",
                   "the injected completion failure did not poison the slot");
        }
        m.muse_reset(s_b);                                         // reset another slot entirely
        report(s_p.poisoned, "D7d resetting another slot does NOT restore the poisoned ring",
               "resetting slot B cleared slot A's poison");
        expect_feed_reject({"D7e the poisoned slot still refuses after another slot was reset",
                            "the slot is poisoned", "guard: poison survives another slot's reset",
                            0, 4, 4, false, true}, m, s_p, 4, kv);
        m.muse_reset(s_p);
        m.muse_reset(s_b);

        // D8 the slot-level busy guard (Review R10 review 3, F1). The engine's staging_busy_ belongs to ONE engine,
        // so it cannot speak for a slot that arrives from somewhere else: hand a busy slot to a second DflashMuse
        // and that engine's flag is clear from the start, its staging check would pass, and it would write a ring a
        // first engine's kernel may still be reading or writing. This reaches the same hole with ONE engine, which
        // is what makes it checkable here without loading the model twice. An attention failure leaves slot A busy;
        // resetting a DIFFERENT slot C drains the device and clears the engine's hold while leaving A's ring_busy
        // set, so A becomes a busy slot that no engine-level guard covers. Before this revision dm_check_slot never
        // looked at ring_busy, so feeding or drafting A would have proceeded. The refusal must name the slot rule,
        // and A's OWN proven drain must then clear it.
        MuseState s_a;
        m.muse_reset(s_a);
        feed_run(m, s_a, 0, 8);
        set_blk(vb, 8);
        {
            const FaultOn f("attn.launch");
            expect_attn_reject({"D8 an attention launch failure leaves the slot busy and unpoisoned",
                                "AFTER the kernel was issued", "guard: post-issue launch failure (attn)",
                                0, 8, 8, true}, m, s_a, 0, 8, q, kb, vb, out);
        }
        MuseState s_c;
        m.muse_reset(s_c);                                          // proven drain: clears the ENGINE hold and s_c only
        report(s_a.ring_busy && !s_a.poisoned,
               "D8 resetting another slot did NOT clear the first slot's busy flag",
               "resetting slot C silently cleared slot A's unproven device access");
        expect_attn_reject({"D8a the busy slot is refused by the SLOT guard even though the engine hold is gone",
                            "a device access to this slot's ring was never proven complete",
                            "guard: slot-level ring_busy refusal (attn)", 0, 8, 8, true}, m, s_a, 0, 8, q, kb, vb, out);
        expect_feed_reject({"D8b the busy slot's feed is refused by the same slot guard",
                            "a device access to this slot's ring was never proven complete",
                            "guard: slot-level ring_busy refusal (feed)", 0, 8, 8, true}, m, s_a, 8, kv);
        m.muse_reset(s_a);                                          // A's OWN proven drain
        report(!s_a.ring_busy && !s_a.poisoned,
               "D8c the slot's own proven drain clears the busy flag", "a proven drain did not clear the busy flag");
        feed_run(m, s_a, 0, 8);
        report(s_a.hi == 8, "D8d the drained slot feeds again", "a drained slot could not be fed again");
        m.muse_reset(s_c);
        cover("D8 a busy slot is refused by the slot-level guard after another slot's drain cleared the engine hold");

        cover("D3-D7 every reachable failure transition: staging, launch, completion, read-back, shared-staging refusal, failed drain and per-slot poison");

        // What this tool did NOT reach, said out loud instead of counted as a pass (Review 168 DRAFT-8.1).
        cannot("a real DEVICE failure: the poisoning is exercised by a crafted poisoned flag (G9, G10), but the failed hipDeviceSynchronize that sets it cannot be provoked from a test");
        cannot("muse_attn's cap-below-anchor condition on its own: with lo <= hi <= cap and hi == anchor it cannot happen, so it shares one refusal with the ring-not-at-the-anchor guard");
        // D9.1 limits, stated after Review R10 F3 removed the ones the seam made reachable. The seam drives the
        // PRODUCTION transition at a named point, so D3-D7 exercise the real refusal, poison and quarantine. What
        // remains unproven is narrower and is stated here rather than hidden:
        cannot("D9.1 that a REAL device reports a failure at the seam's points: the hook stands in for the failure, "
               "so D3-D7 prove the reaction to a failure at each point, not that a device produces one there. The "
               "ordering of a real failure relative to the issue point is likewise assumed, not observed");
        cannot("D9.1 a partially allocated staging set: DevBuf::alloc is fatal on every failure path (OOM exits "
               "through out_of_vram, any other HIP error aborts through G9_CK), so the state the per-buffer guard "
               "defends against cannot be observed and the guard is hardening, not a reachable fix");
        cannot("D9.1 concurrent callers: staging_busy_ is a plain bool with no lock, so the entries are "
               "single-threaded by contract and the seam cannot exercise a race between two threads");
        // Review R10 review 3, F2. These two are limits of THIS fixture, not of the seam, and they are recorded
        // separately so a reader can tell a simulated reaction from something that was never run at all.
        cannot("D9.1 the fail-closed retention paths: ~MuseState and ~DflashMuse were never observed firing. "
               "Exercising them means destroying a slot or an engine whose completion is unproven, which by design "
               "LEAKS device memory for the life of the process, so it is deliberately not run on a shared device. "
               "The flags that DECIDE retention are checked directly (D4a, D4b, D5a, D5b, D7a, D8); the leak itself "
               "is not, and no case here provokes one");
        cannot("D9.1 a SECOND engine: the cross-engine bypass is reached with ONE engine, by draining a different "
               "slot - that clears the engine's hold while leaving the first slot busy, which is the same state a "
               "second engine starts in. A literal second DflashMuse would need the model loaded twice");

        printf("COVERAGE exercised by this run (%zu):\n", done_.size());
        for (const std::string & c : done_) printf("  + %s\n", c.c_str());
        for (const std::string & c : missed_) printf("  - NOT exercised: %s\n", c.c_str());

        if (fails)
            printf("MUSEATTN_FAILS=%d\n", fails);
        else
            printf("MUSEATTN_OK\n");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "muse-attn: %s\n", e.what());
        return 1;
    }
}
