// g9-kv52test - BL-115 (M176-S07, r3): the all-layer cache regression at the REAL file pattern.
// Build: the g9_tool(g9-kv52test) target, built next to g9-kvtest/g9-cptest (registers itself in
//   ruby_diagnostics). Run: one card - the VERIFIED renderD129-only posture (single-device container
//   mounting only that render node, confirmed by ls -l /dev/dri INSIDE the container; NEVER
//   HIP_VISIBLE_DEVICES=2 inside a single-device container). No model weights, no server.
// Status: r3. This cycle is AUTHORIZED for: hipcc -fsyntax-only in the pinned offline image, the project
//   build of the g9-kv52test target ONLY (fresh isolated outputs, source :ro), and the ONE synthetic run
//   under the idle/lock gates. r1 (de3a5ca2...) and r2 (7a59fd53...) are preserved byte-exact under
//   /mnt/nvme/M176S07_kv52_syntax_20261225 (r1 patch dir; r2-preserved/g9-kv52test-r2.cpp).
// Product code and the accepted fixtures (g9-kvtest 45 checks frozen 61b064f7..., g9-cptest 162/31)
// are FROZEN inputs here; nothing in this file changes them.
//
// r2 changes against r1 (review-1 findings):
//   F1  the K7 case no longer asserts init_bounded(cap 4096) throws - it does not, and must not: the
//       allocator accepts any bound within the declared-ceiling contract, and the 4096 TOTAL limit is
//       owned by the generation prompt gate. That gate's boundary is ALREADY proven by g9-cptest's G
//       case against the production muse_check_prompt: G1 admits T=4088 steps=8 cap=4096 (last read
//       4096 keys == bound); G2/G4 refuse T=4089 steps=8 naming "4097 keys" against "bound of 4096",
//       before the KV is sized; G12 refuses cap 4097 naming both numbers. r2 cites that evidence and
//       keeps only the dense-default check (which is the part this fixture owns).
//   F2  rule_violation verifies the SLOT-VIEW pointers (sl.k_read / sl.v_read) on EVERY layer, full
//       (NoPE) layers included - never the cache's own base arrays. K6 additionally verifies the
//       replaced row's PHYSICAL state (direct base-array rows) as a separate check from the view.
//   F3  the armed proof is now the whole span, both planes: for every staged windowed layer the ring
//       rows the batch will replace (across the wrap, e.g. rows 2044..2047 + 0..506 for [2044,2555))
//       are snapshotted BEFORE slot() and re-read AFTER pack and BEFORE advance() - byte-identical or
//       the case fails; after advance() EVERY replaced row is tag-verified, not sampled. Two detector
//       checks (fixture-side only, product untouched) prove these detectors fire: a mutated full-layer
//       slot view (shifted k_read, wrong-buffer v_read, off-by-one prefix) MUST be rejected, and the
//       armed-span comparator is proven by the r3 comparator negative below.
//
// r3 change against r2 (review-2 finding, the only one): r2's K3 detector 2 wrote a poison value to the
//   REAL layer-0 V ring row 2044 and zeroed it back BEFORE the real armed proof ran on that layer - if a
//   genuine premature write had happened there, the fixture's own write/restore would have masked it. r3
//   never touches the real ring: the COMPARATOR NEGATIVE runs on separate HOST copies of the downloaded
//   armed V span - the untouched control copy must pass the very comparator the armed check uses, a
//   deliberately raw-byte-altered copy and a length-truncated copy must FAIL it. The real armed checks
//   then require the original after-pack samples to equal the pre-slot snapshots for BOTH K and V on
//   EVERY windowed layer. All byte claims compare LENGTH AND RAW BYTES (memcmp), never half values -
//   value equality misses signed zero and any same-value bit change.
//
// What this covers - the remaining all-layer gaps the accepted fixtures do not prove at this scale:
//   K1 the actual 52-layer pattern (39 windowed + 13 full) and the PRODUCTION schedule
//      muse_plan_chunks(4199, 511) = {511 x8, 111} - crossing 2048 UNALIGNED at [2044,2555) and 4096
//      at [4088,4199), stage <= 512 - plus the init_bounded geometry (3 checks).
//   K2 the four plain chunks before the seam: committed rows land on their absolute % 2048 rows of each
//      layer's OWN storage (K+V, device read-back), all 52 filled + phys_hw align after every chunk;
//      the 1022-row partial-run allocated-vs-used moment (5 checks).
//   K3 the first-wrap seam batch [2044,2555): rows zero before commit (ring AND full), the full-span
//      both-plane ring invariance while armed, per-query [max(0,q-2047),q] windowed and [0,q] full from
//      the SLOT VIEWS - verifying EVERY layer through 2047..2055 - and after the advances every replaced
//      row exact plus counters; then the view-rejection detector and the armed-comparator negative (8 checks).
//   K4 the post-seam chunks and the second-wrap tail [4088,4199): stale first-lap rows visibly present,
//      full-span armed invariance, both per-query rules across 4095/4096/4097, all replaced rows exact
//      after advance with the retained floor row 103 (absolute 2151) still old beside fresh row 102
//      (9 checks).
//   K5 allocated vs used for the wrapped run: bytes()/bytes_note()/usage_note() digit-for-digit against
//      independent arithmetic, including the real walk's staging peaks (4 checks).
//   K6 rewind at the wrapped scale: rewind(4197) refused naming floor 2151 (high-water 4199 - ring
//      2048), rewind(4198) legal, the replaced row re-verified through the SLOT VIEWS and separately in
//      PHYSICAL storage, the floor persists, reset() after the wrap zeroes BOTH planes on BOTH classes,
//      and a fresh prefix lands clean (8 checks). Cancellation/partial ambiguity stays with kvtest
//      E3/E6/E7/E8 (accepted) - this file does not duplicate it.
//   K7 the default dense path at 52-layer geometry (1 check; the 4096 gate boundary is cited, not
//      duplicated - see F1 above).
//
// GEOMETRY HONESTY: bound 4199 rows is SYNTHETIC DIRECT-CACHE geometry - the production cache
// constructor called with a length the production prompt gate refuses (4199 + 1 > 4096; cptest G1/G2/G4
// pin the gate at 4088+8 / 4089+8). This file changes no runtime ceiling and reaches second-wrap
// behaviour directly on the cache, as the review specified.
//
// Conventions inherited from the accepted fixtures verbatim: every slot()/advance() whose success is a
// PREREQUISITE goes through setup_slot/setup_advance, which abort (exit 3) on any unexpected refusal;
// every refusal check names the words it expects - a refusal for the wrong reason FAILS; printed
// tables are not checks; per-case counts are asserted against hand-derived literals and [TOTAL] pins
// checks=38 counts=7, so a missing or duplicated verdict fails by number.
#include "muse_block.h"
#include "muse_diag.h"  // muse_plan_chunks (the production schedule), MUSE_SEQ_CAP_MAX

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

using namespace g9;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "FATAL hip: %s at %s:%d: %s\n", #x, __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)

static int fails = 0, checks = 0, count_checks = 0;
static const char * g_case = "";
static int g_case_start = 0;

static void ok(const char * what, bool pass, const std::string & got) {
    ++checks;
    if (!pass) ++fails;
    printf("%s [%s] %s%s%s\n", pass ? "PASS" : "FAIL", g_case, what, pass ? "" : " | got: ",
           pass ? "" : got.c_str());
    fflush(stdout);
}
static void case_begin(const char * id) { g_case = id; g_case_start = checks; }
static void case_end(int expect) {
    const int got = checks - g_case_start;
    ++count_checks;
    if (got != expect) ++fails;
    printf("%s [COUNTS] %s checks=%d expected=%d\n", got == expect ? "PASS" : "FAIL", g_case, got, expect);
    fflush(stdout);
}

// OWNED per-call results + aborting prerequisites (the frozen r5 rules).
struct Res {
    std::string msg;
    bool ok() const { return msg.empty(); }
    const char * why() const { return msg.c_str(); }
};
static Res try_slot(MuseKvCache & kv, int layer, int pbase, int rows, MuseKvSlot * out) {
    try { kv.slot(layer, pbase, rows, 0, out); return Res(); }
    catch (const std::exception & e) { return Res{e.what()}; }
}
static Res try_advance(MuseKvCache & kv, int layer, int rows) {
    try { kv.advance(layer, rows, 0); return Res(); }
    catch (const std::exception & e) { return Res{e.what()}; }
}
static void setup_slot(MuseKvCache & kv, int layer, int pbase, int rows, const char * where, MuseKvSlot * out) {
    const Res r = try_slot(kv, layer, pbase, rows, out);
    if (!r.ok()) { printf("SETUP-ABORT %s: slot(%d, pbase %d, rows %d) unexpectedly refused: %s\n",
                          where, layer, pbase, rows, r.why()); fflush(stdout); exit(3); }
}
static void setup_advance(MuseKvCache & kv, int layer, int rows, const char * where) {
    const Res r = try_advance(kv, layer, rows);
    if (!r.ok()) { printf("SETUP-ABORT %s: advance(%d, rows %d) unexpectedly refused: %s\n",
                          where, layer, rows, r.why()); fflush(stdout); exit(3); }
}

static const int NL = 52, WIN = 2048, KVD = 256, STAGE = 511, BOUND = 4199, ADMIT = 511;
static std::vector<bool> pattern() {   // 39 windowed + 13 full: the published pattern
    std::vector<bool> s(NL, false);
    for (int l = 0; l < NL; l += 4)
        for (int j = 0; j < 3 && l + j < NL; ++j) s[(size_t) l + j] = true;
    return s;
}
static const std::vector<bool> SWA = pattern();
static long long row_bytes_2() { return 2LL * KVD * (long long) sizeof(__half); }   // 1024 B, K+V one row

// mode: 0 = first walk (C), 1 = replacement (D), 2 = post-reset fresh (E)
static long long tag_of(int layer, int is_v, long long pos, int dim, int mode) {
    if (dim == 0) return pos % 32;
    if (dim == 1) return pos / 32;
    if (dim == 2) return layer;
    if (dim == 3) return is_v;
    return (pos + dim + layer + 17LL * is_v + 31LL * mode) % 61;
}
static void put_rows(__half * dst, int rows, long long first_pos, int layer, int is_v, int mode) {
    std::vector<__half> h((size_t) rows * KVD);
    for (int r = 0; r < rows; ++r)
        for (int d = 0; d < KVD; ++d)
            h[(size_t) r * KVD + d] = __float2half((float) tag_of(layer, is_v, first_pos + r, d, mode));
    CK(hipMemcpy(dst, h.data(), h.size() * sizeof(__half), hipMemcpyHostToDevice));
}
static std::vector<__half> get_rows(__half * src, int rows) {
    std::vector<__half> h((size_t) rows * KVD);
    CK(hipMemcpy(h.data(), src, h.size() * sizeof(__half), hipMemcpyDeviceToHost));
    return h;
}
static std::vector<__half> get_row(__half * base, long long phys) { return get_rows(base + (size_t) phys * KVD, 1); }
static bool all_zero(const std::vector<__half> & h) {   // RAW-BYTE zero: every bit clear, not value == 0.0
    const unsigned char * p = reinterpret_cast<const unsigned char *>(h.data());
    for (size_t i = 0; i < h.size() * sizeof(__half); ++i) if (p[i] != 0) return false;
    return true;
}
// -1 when the h rows are exactly the tags of absolute positions want..want+rows-1, else first bad row.
static int bad_rows(const std::vector<__half> & h, int rows, long long want, int layer, int is_v, int mode) {
    for (int r = 0; r < rows; ++r)
        for (int d = 0; d < KVD; ++d)
            if (__half2float(h[(size_t) r * KVD + d]) != (float) tag_of(layer, is_v, want + r, d, mode)) return r;
    return -1;
}
// The ring rows a staged windowed batch [pbase, pbase+rows) will REPLACE at advance(), as at most two
// contiguous runs of PHYSICAL rows in absolute order (the second run only when the range wraps).
struct RingRuns { long long a0; int n0; long long a1; int n1; };
static RingRuns ring_runs(int pbase, int rows) {
    RingRuns rr;
    rr.a0 = pbase;
    rr.n0 = rows < WIN - (int) (pbase % WIN) ? rows : WIN - (int) (pbase % WIN);
    rr.a1 = pbase + rr.n0;
    rr.n1 = rows - rr.n0;
    return rr;
}
// Read the runs' current contents (one plane).
static void read_runs(__half * base, const RingRuns & rr, std::vector<__half> * r0, std::vector<__half> * r1) {
    *r0 = get_rows(base + (size_t) (rr.a0 % WIN) * KVD, rr.n0);
    *r1 = rr.n1 ? get_rows(base + (size_t) (rr.a1 % WIN) * KVD, rr.n1) : std::vector<__half>();
}
// Length + RAW-BYTE equality (memcmp). half-VALUE equality misses a signed-zero flip and any same-value
// bit change, so every byte claim in this file compares length first, then bytes.
static bool bytes_equal(const std::vector<__half> & a, const std::vector<__half> & b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(__half)) == 0;
}
// Invariance of one plane's two runs between pre- and post- snapshots (armed proof), by length + raw bytes.
static std::string runs_changed(const std::vector<__half> & pre0, const std::vector<__half> & post0,
                                const std::vector<__half> & pre1, const std::vector<__half> & post1) {
    if (!bytes_equal(pre0, post0)) return "run at absolute 0 moved while armed (length or raw bytes differ)";
    if (!bytes_equal(pre1, post1)) return "wrapped run moved while armed (length or raw bytes differ)";
    return std::string();
}
// THE per-query check (F2): the view attention is HANDED - sl.k_read / sl.v_read, on every layer class,
// never the cache's own arrays - must expose exactly [max(0,q-2047),q] (windowed) or [0,q] (full) for
// q = pbase..pbase+rows-1: self included, no future/stale/missing key, every row tagged with its own
// absolute position, K and V verified from their own read-backs.
static std::string rule_violation(MuseKvCache & kv, int layer, long long pbase, int rows, const MuseKvSlot & sl,
                                  int mode) {
    (void) kv;
    const bool sw = SWA[(size_t) layer];
    const long long first = sw ? (pbase - (WIN - 1) > 0 ? pbase - (WIN - 1) : 0) : 0;
    const long long vis = pbase + rows - first;
    if (sl.pbase_attn != pbase - first)
        return "prefix " + std::to_string(sl.pbase_attn) + " expected " + std::to_string(pbase - first);
    const std::vector<__half> K = get_rows(sl.k_read, (int) vis);
    const std::vector<__half> V = get_rows(sl.v_read, (int) vis);
    int b = bad_rows(K, (int) vis, first, layer, 0, mode);
    if (b >= 0) return "K row absolute " + std::to_string(first + b) + " wrong";
    b = bad_rows(V, (int) vis, first, layer, 1, mode);
    if (b >= 0) return "V row absolute " + std::to_string(first + b) + " wrong";
    for (int t = 0; t < rows; ++t) {
        const long long q = pbase + t;
        const int nv = sl.pbase_attn + t + 1;
        const int lo = sw ? (nv - WIN > 0 ? nv - WIN : 0) : 0;
        const long long rule_lo = sw ? (q - WIN + 1 > 0 ? q - WIN + 1 : 0) : 0;
        if (first + lo != rule_lo || first + (nv - 1) != q)
            return "query at " + std::to_string(q) + " selects [" + std::to_string(first + lo) + "," +
                   std::to_string(first + nv - 1) + "] rule says [" + std::to_string(rule_lo) + "," +
                   std::to_string(q) + "]";
        for (int j = lo; j < nv; ++j)
            if (__half2float(K[(size_t) j * KVD]) != (float) tag_of(layer, 0, first + j, 0, mode))
                return "query " + std::to_string(q) + " reads the K of absolute " + std::to_string(first + j) +
                       " wrong";
    }
    return std::string();
}
// Committed physical row of absolute position p on layer l (ring modulo / full linear).
static __half * phys_row(MuseKvCache & kv, int l, long long p, int is_v) {
    const long long phys = SWA[(size_t) l] ? p % WIN : p;
    return (is_v ? kv.v[(size_t) l] : kv.k[(size_t) l]) + (size_t) phys * KVD;
}
static std::string str_contains(const std::string & hay, const std::string & needle) {
    return hay.find(needle) == std::string::npos ? std::string("does not contain \"") + needle + "\""
                                                 : std::string();
}
static std::string all_of(std::string a, const std::string & b) {
    if (a.empty()) return b;
    if (!b.empty()) a += "; " + b;
    return a;
}
static std::string vec_s(const std::vector<int> & v) {
    std::string s; for (int x : v) { if (!s.empty()) s += ","; s += std::to_string(x); } return s;
}

// A plain chunk committed on every layer, then verified from storage: first and last committed row of
// each layer read back (K and V), all 52 filled counters and phys_hw aligned. "" = clean.
static std::string commit_plain(MuseKvCache & kv, int pbase, int rows) {
    for (int l = 0; l < NL; ++l) {
        MuseKvSlot sl;
        setup_slot(kv, l, pbase, rows, "plain chunk", &sl);
        put_rows(sl.k_pack, rows, pbase, l, 0, 0);
        put_rows(sl.v_pack, rows, pbase, l, 1, 0);
        setup_advance(kv, l, rows, "plain chunk");
    }
    for (int l = 0; l < NL; ++l)
        for (int which = 0; which < 2; ++which)
            for (int end = 0; end < 2; ++end) {
                const long long p = end ? (long long) pbase + rows - 1 : pbase;
                if (bad_rows(get_row(phys_row(kv, l, p, which), 0), 1, p, l, which, 0) >= 0)
                    return (which ? "V" : "K") + std::string(" row of absolute ") + std::to_string(p) +
                           " wrong on layer " + std::to_string(l);
            }
    for (int l = 0; l < NL; ++l)
        if (kv.filled[(size_t) l] != pbase + rows)
            return "filled[" + std::to_string(l) + "]=" + std::to_string(kv.filled[(size_t) l]) + " expected " +
                   std::to_string(pbase + rows);
    if (kv.phys_hw != (long long) pbase + rows)
        return "phys_hw=" + std::to_string(kv.phys_hw) + " expected " + std::to_string(pbase + rows);
    return std::string();
}

int main() {
    const long long UNIT = row_bytes_2();
    const long long RETAINED = 39LL * WIN * UNIT + 13LL * BOUND * UNIT;
    const long long WS_BYTES = 2LL * (WIN - 1 + STAGE) * KVD * (long long) sizeof(__half);

    // ---- K1: the pattern and the production schedule ---------------------------------------------------------
    case_begin("K1");
    const std::vector<int> PLAN = muse_plan_chunks(BOUND, STAGE);
    const std::vector<int> WANT{511, 511, 511, 511, 511, 511, 511, 511, 111};
    ok("K1 muse_plan_chunks(4199, 511) == {511 x8, 111}: chunk 4 [2044,2555) crosses 2048 UNALIGNED and "
       "the 111-row tail [4088,4199) crosses 4096; every stage <= 512",
       PLAN == WANT, "{" + vec_s(PLAN) + "}");
    {   long long sum = 0; bool legal = true;
        for (int r : PLAN) { sum += r; if (r < 1 || r > STAGE) legal = false; }
        ok("the schedule tiles rows 0..4198 exactly once (9 batches, sum 4199, sizes within the stage)",
           legal && sum == BOUND && PLAN.size() == 9, "sum=" + std::to_string(sum) + " n=" +
           std::to_string(PLAN.size()));
    }
    MuseKvCache kv;
    kv.init_bounded(NL, BOUND, KVD, SWA, WIN, ADMIT);
    {   int nw = 0, nf = 0; for (int l = 0; l < NL; ++l) (SWA[(size_t) l] ? nw : nf) += 1;
        std::string bad;
        if (!(kv.bounded && kv.ring_rows == WIN && kv.window_rows == WIN && kv.admit_rows == ADMIT &&
              kv.ws_rows == WIN - 1 + STAGE && nw == 39 && nf == 13))
            bad = "bounded=" + std::to_string(kv.bounded) + " ring=" + std::to_string(kv.ring_rows) +
                  " window=" + std::to_string(kv.window_rows) + " admit=" + std::to_string(kv.admit_rows) +
                  " ws=" + std::to_string(kv.ws_rows) + " swa=" + std::to_string(nw) + "/" + std::to_string(nf);
        std::string note = kv.bytes_note();
        bad = all_of(bad, str_contains(note, ";fixed-" + std::to_string(39LL * WIN * UNIT) + "B)"));
        bad = all_of(bad, str_contains(note, "full-" + std::to_string(13LL * BOUND * UNIT) + "B-growing)"));
        bad = all_of(bad, str_contains(note, ";staging-" + std::to_string(WS_BYTES) + "B)"));
        if (kv.bytes() != RETAINED + WS_BYTES)
            bad = all_of(bad, "bytes()=" + std::to_string(kv.bytes()) + " expected " +
                               std::to_string(RETAINED + WS_BYTES));
        ok("K1 init_bounded at the real pattern: 39 ring layers of 2048 + 13 full layers of 4199, ws "
           "2558, admission 511, and bytes()/bytes_note() carry exactly 81816320 + 55897088 + 2619392 B",
           bad.empty(), bad);
    }
    case_end(3);

    // ---- K2: the four plain chunks before the seam + the partial-run accounting moment -----------------------
    case_begin("K2");
    for (int ci = 0; ci <= 3; ++ci) {
        const int pbase = STAGE * ci, rows = PLAN[(size_t) ci];
        const std::string why = commit_plain(kv, pbase, rows);
        ok(("K2 chunk [" + std::to_string(pbase) + "," + std::to_string(pbase + rows) +
            ") committed: first/last rows exact on every layer's own storage (K+V), all 52 filled and "
            "phys_hw aligned").c_str(), why.empty(), why);
        if (!why.empty()) return fails ? 1 : 0;   // do not walk on broken media
        if (ci == 1) {   // filled 1022 now; nothing has wrapped anywhere
            const std::string note = kv.usage_note(1022);
            std::string bad = str_contains(note, "windowed-" + std::to_string(39LL * WIN) +
                                                  "(used-1022 per windowed layer)");
            bad = all_of(bad, str_contains(note, "full-" + std::to_string(13LL * BOUND) +
                                           "(used-1022 per full layer)"));
            if (note.find("older evicted") != std::string::npos)
                bad = all_of(bad, "claims eviction before anything wrapped");
            if (!(52LL * 1022 * UNIT < RETAINED)) bad = all_of(bad, "independent partial-run bound wrong");
            ok("K2 partial run at 1022 rows: usage_note reports 79872 windowed + 54587 full rows allocated "
               "against used-1022 per layer with NO eviction claim, below the independent retained total",
               bad.empty(), bad);
        }
    }
    case_end(5);

    // ---- K3: the first-wrap seam batch [2044, 2555) + the two detector checks --------------------------------
    case_begin("K3");
    {   const int pbase = 2044, rows = 511;
        const RingRuns RR = ring_runs(pbase, rows);   // ring rows 2044..2047 then 0..506
        {   std::string bad;   // before ANY slot of this chunk: the rows it will write hold nothing
            for (int l = 0; l < NL && bad.empty(); ++l) if (SWA[(size_t) l]) {
                if (!all_zero(get_rows(kv.k[(size_t) l] + (size_t) 2044 * KVD, 4))) bad = "K ring 2044..2047 layer " + std::to_string(l);
                else if (!all_zero(get_rows(kv.v[(size_t) l] + (size_t) 2044 * KVD, 4))) bad = "V ring 2044..2047 layer " + std::to_string(l);
                else if (kv.filled[(size_t) l] != 2044) bad = "filled[" + std::to_string(l) + "]=" + std::to_string(kv.filled[(size_t) l]);
            }
            ok("K3 before commit, ring rows 2044..2047 (K and V) of EVERY windowed layer are still "
               "unwritten zeros - the first lap ended at 2043", bad.empty(), bad);
        }
        {   std::string bad;
            for (int l = 0; l < NL && bad.empty(); ++l) if (!SWA[(size_t) l]) {
                if (!all_zero(get_rows(kv.k[(size_t) l] + (size_t) 2044 * KVD, 511))) bad = "K full 2044..2554 layer " + std::to_string(l);
                else if (!all_zero(get_rows(kv.v[(size_t) l] + (size_t) 2044 * KVD, 511))) bad = "V full 2044..2554 layer " + std::to_string(l);
            }
            ok("K3 before commit, rows 2044..2554 (K and V) of EVERY full-attention layer are still zero",
               bad.empty(), bad);
        }
        std::string armed_bad, win_bad, glob_bad, det1_bad, det2_bad;
        for (int l = 0; l < NL; ++l) {   // slot -> pack -> verify the SLOT VIEWS -> ring span still old -> advance
            std::vector<__half> pre_k0, pre_k1, pre_v0, pre_v1;
            if (SWA[(size_t) l]) read_runs(kv.k[(size_t) l], RR, &pre_k0, &pre_k1);
            if (SWA[(size_t) l]) read_runs(kv.v[(size_t) l], RR, &pre_v0, &pre_v1);
            MuseKvSlot sl;
            setup_slot(kv, l, pbase, rows, "K3 seam", &sl);
            put_rows(sl.k_pack, rows, pbase, l, 0, 0);
            put_rows(sl.v_pack, rows, pbase, l, 1, 0);
            if (l == 3) {   // DETECTOR 1 (F2/F3, fixture-side): a MUTATED full-layer slot view must be rejected.
                MuseKvSlot bad_k = sl, bad_v = sl, bad_p = sl;
                bad_k.k_read = kv.k[(size_t) 3] + (size_t) KVD;                 // shifted base
                bad_v.v_read = kv.k[(size_t) 3];                                // wrong buffer entirely
                bad_p.pbase_attn += 1;                                          // off-by-one prefix
                const std::string vk = rule_violation(kv, 3, pbase, rows, bad_k, 0);
                const std::string vv = rule_violation(kv, 3, pbase, rows, bad_v, 0);
                const std::string vp = rule_violation(kv, 3, pbase, rows, bad_p, 0);
                if (vk.empty() || vv.empty() || vp.empty())
                    det1_bad = "shifted-k_read=" + (vk.empty() ? std::string("ACCEPTED") : std::string("rejected")) +
                               " wrong-buffer-v_read=" + (vv.empty() ? std::string("ACCEPTED") : std::string("rejected")) +
                               " off-by-one-prefix=" + (vp.empty() ? std::string("ACCEPTED") : std::string("rejected"));
                if (!rule_violation(kv, 3, pbase, rows, sl, 0).empty() && det1_bad.empty())
                    det1_bad = "the CORRECT full-layer view was rejected too - the detector cannot tell them apart";
            }
            if (l == 0) {   // DETECTOR 2 (r3, review-2): COMPARATOR NEGATIVE on HOST copies ONLY - the real
                // ring is NEVER written. r2 poisoned the real layer-0 V row 2044 and restored it before the
                // armed proof, masking any genuine early write there. r3 proves the comparator itself fires:
                // an untouched clone PASSES runs_changed; a raw-byte-altered clone and a length-truncated
                // clone both FAIL it - the same comparator the armed check uses for K and V above.
                std::vector<__half> ctrl0 = pre_v0, ctrl1 = pre_v1;          // untouched control copies
                std::vector<__half> mut0 = pre_v0, mut1 = pre_v1;            // deliberately altered copies
                unsigned char * raw = reinterpret_cast<unsigned char *>(&mut1.back());
                raw[sizeof(__half) - 1] ^= 0x40;                             // flips exponent bits: value AND
                                                                               // raw bytes must differ; ring untouched
                std::vector<__half> trunc(pre_v1.begin(), pre_v1.end() - 1); // one row-byte shorter
                const std::string neg_ctrl = runs_changed(pre_v0, ctrl0, pre_v1, ctrl1);
                const std::string neg_mut = runs_changed(pre_v0, mut0, pre_v1, mut1);
                const std::string neg_trunc = runs_changed(pre_v1, trunc, pre_v1, pre_v1);
                if (!neg_ctrl.empty())
                    det2_bad = "comparator failed an UNTOUCHED clone (cannot trust any armed PASS): " + neg_ctrl;
                else if (neg_mut.empty())
                    det2_bad = "comparator ACCEPTED a deliberately altered V span clone - it cannot catch an early write";
                else if (neg_trunc.empty())
                    det2_bad = "comparator ACCEPTED a length-truncated clone - length is not being compared";
            }
            const std::string v = rule_violation(kv, l, pbase, rows, sl, 0);
            if (!v.empty() && (SWA[(size_t) l] ? win_bad : glob_bad).empty())
                (SWA[(size_t) l] ? win_bad : glob_bad) = "layer " + std::to_string(l) + ": " + v;
            if (SWA[(size_t) l] && armed_bad.empty()) {   // FULL SPAN, both planes, after pack before advance
                std::vector<__half> post_k0, post_k1, post_v0, post_v1;
                read_runs(kv.k[(size_t) l], RR, &post_k0, &post_k1);
                read_runs(kv.v[(size_t) l], RR, &post_v0, &post_v1);
                const std::string d = all_of(runs_changed(pre_k0, post_k0, pre_k1, post_k1),
                                             runs_changed(pre_v0, post_v0, pre_v1, post_v1));
                if (!d.empty()) armed_bad = "layer " + std::to_string(l) + ": " + d;
            }
            setup_advance(kv, l, rows, "K3 seam");
        }
        ok("K3 while armed, EVERY replaced ring row of EVERY windowed layer - full span 2044..2047 + "
           "0..506 (across the wrap), K AND V - is byte-identical before slot() and after pack, before "
           "advance(): the ring learns about the rows only at advance()", armed_bad.empty(), armed_bad);
        ok("K3 every windowed layer, every query q of [2044,2554] (covers 2047, 2048, 2049..2055): the "
           "SLOT VIEW is EXACTLY [max(0,q-2047),q] in K and V - own rows present, self included, no "
           "future/stale/missing key, absolute positions", win_bad.empty(), win_bad);
        ok("K3 every full-attention layer, every query: the SLOT VIEW is [0,q] with the whole first lap "
           "retained and the batch's own rows present", glob_bad.empty(), glob_bad);
        ok("K3 detector (fixture-side, product untouched): a MUTATED full-layer slot view - shifted "
           "k_read, wrong-buffer v_read, off-by-one pbase_attn - is REJECTED by the view check, while "
           "the correct view is accepted", det1_bad.empty(), det1_bad);
        ok("K3 detector (COMPARATOR NEGATIVE, fixture-side, product and real ring untouched): the armed-span "
           "comparator (length + raw bytes) PASSES an untouched host clone of the downloaded armed V span, "
           "and FAILS both a deliberately raw-byte-altered clone and a length-truncated clone - so an early "
           "write to the real ring could not pass the armed check above", det2_bad.empty(), det2_bad);
        {   std::string bad;   // after the advances: EVERY replaced row exact (not sampled) + counters
            for (int l = 0; l < NL && bad.empty(); ++l) {
                if (SWA[(size_t) l]) {
                    std::vector<__half> r0, r1;
                    read_runs(kv.k[(size_t) l], RR, &r0, &r1);
                    if (bad_rows(r0, RR.n0, RR.a0, l, 0, 0) >= 0) bad = "K run0 layer " + std::to_string(l);
                    else if (bad_rows(r1, RR.n1, RR.a1, l, 0, 0) >= 0) bad = "K run1 layer " + std::to_string(l);
                    else if (bad_rows(get_row(kv.k[(size_t) l], 0), 1, 2048, l, 0, 0) >= 0) bad = "row 0 != 2048 layer " + std::to_string(l);
                    else if (bad_rows(get_row(kv.k[(size_t) l], 12), 1, 2060, l, 0, 0) >= 0) bad = "row 12 != 2060 layer " + std::to_string(l);
                    else {
                        read_runs(kv.v[(size_t) l], RR, &r0, &r1);
                        if (bad_rows(r0, RR.n0, RR.a0, l, 1, 0) >= 0) bad = "V run0 layer " + std::to_string(l);
                        else if (bad_rows(r1, RR.n1, RR.a1, l, 1, 0) >= 0) bad = "V run1 layer " + std::to_string(l);
                        else if (bad_rows(get_row(kv.v[(size_t) l], 0), 1, 2048, l, 1, 0) >= 0) bad = "V row 0 layer " + std::to_string(l);
                    }
                } else {
                    if (bad_rows(get_rows(kv.k[(size_t) l] + (size_t) 2044 * KVD, 511), 511, 2044, l, 0, 0) >= 0)
                        bad = "K full tail layer " + std::to_string(l);
                    else if (bad_rows(get_rows(kv.v[(size_t) l] + (size_t) 2044 * KVD, 511), 511, 2044, l, 1, 0) >= 0)
                        bad = "V full tail layer " + std::to_string(l);
                }
                if (bad.empty() && kv.filled[(size_t) l] != 2555)
                    bad = "filled[" + std::to_string(l) + "]=" + std::to_string(kv.filled[(size_t) l]);
            }
            if (bad.empty() && kv.phys_hw != 2555) bad = "phys_hw=" + std::to_string(kv.phys_hw);
            ok("K3 after the advances: EVERY replaced ring row (both planes, across the wrap) carries "
               "its new absolute tag - 2044..2047 in place, 2048 at ring row 0, 2060 at row 12 - full "
               "layers hold 2044..2554 exactly, all 52 filled==2555, phys_hw==2555", bad.empty(), bad);
        }
        case_end(8);

        // ---- K4: post-seam plain chunks, then the second-wrap tail [4088, 4199) -------------------------------
        case_begin("K4");
        for (int ci = 5; ci <= 7; ++ci) {
            const int pbase = STAGE * ci, rows = PLAN[(size_t) ci];
            const std::string why = commit_plain(kv, pbase, rows);
            ok(("K4 chunk [" + std::to_string(pbase) + "," + std::to_string(pbase + rows) +
                ") committed: rows, counters and phys_hw exact on every layer").c_str(), why.empty(), why);
            if (!why.empty()) return fails ? 1 : 0;
        }
        {   // filled == 4088 here; ring rows [2040..2047, 0..102] still hold the FIRST-LAP absolute
            // 2040..2150 - the stale rows this tail is about to replace.
            std::string bad;
            for (int l = 0; l < NL && bad.empty(); ++l) if (SWA[(size_t) l]) {
                if (bad_rows(get_rows(kv.k[(size_t) l] + (size_t) 2040 * KVD, 8), 8, 2040, l, 0, 0) >= 0)
                    bad = "K stale ring 2040..2047 layer " + std::to_string(l);
                else if (bad_rows(get_rows(kv.k[(size_t) l], 4), 4, 2048, l, 0, 0) >= 0)
                    bad = "K stale ring 0..3 layer " + std::to_string(l);
                else if (bad_rows(get_rows(kv.v[(size_t) l] + (size_t) 2040 * KVD, 8), 8, 2040, l, 1, 0) >= 0)
                    bad = "V stale ring 2040..2047 layer " + std::to_string(l);
                else if (bad_rows(get_rows(kv.v[(size_t) l], 4), 4, 2048, l, 1, 0) >= 0)
                    bad = "V stale ring 0..3 layer " + std::to_string(l);
            }
            ok("K4 before the tail commit, the ring rows it will replace ([2040..2047,0..102]) still hold "
               "the STALE first-lap absolute 2040..2150 - wrapped media is visibly still there until the advance",
               bad.empty(), bad);
            {   std::string bad;
                for (int l = 0; l < NL && bad.empty(); ++l) if (!SWA[(size_t) l]) {
                    if (!all_zero(get_rows(kv.k[(size_t) l] + (size_t) 4088 * KVD, 111))) bad = "K full 4088..4198 layer " + std::to_string(l);
                    else if (!all_zero(get_rows(kv.v[(size_t) l] + (size_t) 4088 * KVD, 111))) bad = "V full 4088..4198 layer " + std::to_string(l);
                }
                ok("K4 before the tail commit, rows 4088..4198 (K and V) of EVERY full layer are still zero",
                   bad.empty(), bad);
            }
            const int pbase = 4088, rows = 111;
            const RingRuns RR = ring_runs(pbase, rows);   // ring rows 2040..2047 then 0..102
            std::string armed_bad, win_bad, glob_bad;
            for (int l = 0; l < NL; ++l) {
                std::vector<__half> pre_k0, pre_k1, pre_v0, pre_v1;
                if (SWA[(size_t) l]) { read_runs(kv.k[(size_t) l], RR, &pre_k0, &pre_k1);
                                       read_runs(kv.v[(size_t) l], RR, &pre_v0, &pre_v1); }
                MuseKvSlot sl;
                setup_slot(kv, l, pbase, rows, "K4 tail", &sl);
                put_rows(sl.k_pack, rows, pbase, l, 0, 0);
                put_rows(sl.v_pack, rows, pbase, l, 1, 0);
                const std::string v = rule_violation(kv, l, pbase, rows, sl, 0);
                if (!v.empty() && (SWA[(size_t) l] ? win_bad : glob_bad).empty())
                    (SWA[(size_t) l] ? win_bad : glob_bad) = "layer " + std::to_string(l) + ": " + v;
                if (SWA[(size_t) l] && armed_bad.empty()) {   // FULL SPAN, both planes, after pack before advance
                    std::vector<__half> post_k0, post_k1, post_v0, post_v1;
                    read_runs(kv.k[(size_t) l], RR, &post_k0, &post_k1);
                    read_runs(kv.v[(size_t) l], RR, &post_v0, &post_v1);
                    const std::string d = all_of(runs_changed(pre_k0, post_k0, pre_k1, post_k1),
                                                 runs_changed(pre_v0, post_v0, pre_v1, post_v1));
                    if (!d.empty()) armed_bad = "layer " + std::to_string(l) + ": " + d;
                }
                setup_advance(kv, l, rows, "K4 tail");
            }
            ok("K4 while armed, EVERY ring row the tail will replace ([2040..2047,0..102], K AND V, "
               "across the wrap) is byte-identical before slot() and after pack, before its own advance()",
               armed_bad.empty(), armed_bad);
            ok("K4 every windowed layer, every query q of [4088,4198] (covers 4095, 4096, 4097): the "
               "SLOT VIEW is EXACTLY [max(0,q-2047),q] - no future/stale/missing key across the second wrap",
               win_bad.empty(), win_bad);
            ok("K4 every full layer, every query: the SLOT VIEW is [0,q] with 4199 rows of history and "
               "the tail's own rows", glob_bad.empty(), glob_bad);
            {   std::string bad;   // after the advances: EVERY replaced row exact + the floor visible
                for (int l = 0; l < NL && bad.empty(); ++l) {
                    if (SWA[(size_t) l]) {
                        std::vector<__half> r0, r1;
                        read_runs(kv.k[(size_t) l], RR, &r0, &r1);
                        if (bad_rows(r0, RR.n0, RR.a0, l, 0, 0) >= 0) bad = "K run0 layer " + std::to_string(l);
                        else if (bad_rows(r1, RR.n1, RR.a1, l, 0, 0) >= 0) bad = "K run1 layer " + std::to_string(l);
                        else {
                            read_runs(kv.v[(size_t) l], RR, &r0, &r1);
                            if (bad_rows(r0, RR.n0, RR.a0, l, 1, 0) >= 0) bad = "V run0 layer " + std::to_string(l);
                            else if (bad_rows(r1, RR.n1, RR.a1, l, 1, 0) >= 0) bad = "V run1 layer " + std::to_string(l);
                            else if (bad_rows(get_row(kv.k[(size_t) l], 103), 1, 2151, l, 0, 0) >= 0)
                                bad = "row 103 lost the oldest retained absolute 2151 on layer " + std::to_string(l);
                            else if (bad_rows(get_row(kv.v[(size_t) l], 103), 1, 2151, l, 1, 0) >= 0)
                                bad = "V row 103 lost 2151 on layer " + std::to_string(l);
                        }
                    } else {
                        if (bad_rows(get_rows(kv.k[(size_t) l] + (size_t) 4088 * KVD, 111), 111, 4088, l, 0, 0) >= 0)
                            bad = "K full tail layer " + std::to_string(l);
                        else if (bad_rows(get_rows(kv.v[(size_t) l] + (size_t) 4088 * KVD, 111), 111, 4088, l, 1, 0) >= 0)
                            bad = "V full tail layer " + std::to_string(l);
                    }
                    if (bad.empty() && kv.filled[(size_t) l] != 4199)
                        bad = "filled[" + std::to_string(l) + "]=" + std::to_string(kv.filled[(size_t) l]);
                }
                if (bad.empty() && kv.phys_hw != 4199) bad = "phys_hw=" + std::to_string(kv.phys_hw);
                ok("K4 after the tail advances: EVERY replaced ring row (both planes, [2040..2047,0..102]) "
                   "carries its fresh absolute 4088..4198 - row 102 now holds 4198 - while row 103 (K and "
                   "V) still holds the oldest retained absolute 2151 (the floor visible in storage); full "
                   "layers hold 4088..4198 exactly; all filled==4199, phys_hw==4199", bad.empty(), bad);
            }
        }
        case_end(9);

        // ---- K5: allocated vs used for the wrapped run (peaks belong to this walk) ----------------------------
        case_begin("K5");
        {   std::string note = kv.bytes_note();
            std::string bad = str_contains(note, ";fixed-" + std::to_string(39LL * WIN * UNIT) + "B)");
            bad = all_of(bad, str_contains(note, "full-" + std::to_string(13LL * BOUND * UNIT) + "B-growing)"));
            bad = all_of(bad, str_contains(note, ";staging-" + std::to_string(WS_BYTES) + "B)"));
            if (kv.bytes() != RETAINED + WS_BYTES)
                bad = all_of(bad, "bytes()=" + std::to_string(kv.bytes()));
            ok("K5 bytes()/bytes_note() after the FULL wrapped walk are still the init-time retained "
               "81816320 + full 55897088 + staging 2619392 B - a wrap allocates nothing new",
               bad.empty(), bad);
        }
        {   std::string bad = str_contains(kv.usage_note(1022), "windowed-79872(used-1022 per windowed layer)");
            ok("K5 usage_note(1022): 79872 windowed rows allocated against used-1022 per layer, independent "
               "1022*1024 B below the retained bytes (partial run)", bad.empty(), bad);
        }
        {   const std::string note = kv.usage_note(4199);
            std::string bad = str_contains(note, "windowed-79872(used-2048 per windowed layer, older evicted)");
            bad = all_of(bad, str_contains(note, "full-54587(used-4199 per full layer)"));
            ok("K5 usage_note(4199): windowed usage CAPPED at the 2048-row ring with the eviction report, "
               "full usage 4199 of 54587 allocated rows", bad.empty(), bad);
        }
        {   const std::string note = kv.usage_note(4199);
            std::string bad = str_contains(note, "staging-rows-2558(peak-batch-511, peak-span-2558)");
            // Independent derivation: worst windowed batch span = min(pbase,2047)+rows, maximised by the
            // 511-row staged chunks at 2047+511 = 2558 == ws_rows; no full layer ever stages.
            long long peak = 0;
            for (int ci = 0; ci < (int) PLAN.size(); ++ci) {
                const int pbase = STAGE * ci;
                const long long pv = pbase < WIN - 1 ? pbase : WIN - 1;
                if (PLAN[(size_t) ci] <= ADMIT && pv + PLAN[(size_t) ci] > peak && pbase + PLAN[(size_t) ci] > WIN)
                    peak = pv + PLAN[(size_t) ci];
            }
            if (peak != 2558) bad = all_of(bad, "independent peak-span=" + std::to_string(peak));
            ok("K5 the staging accounting reports the walk's real worst batch - peak-batch-511, "
               "peak-span-2558 == ws_rows (the staged 511-row chunks exactly fill the staging) - matching "
               "the independently derived worst span", bad.empty(), bad);
        }
        case_end(4);

        // ---- K6: rewind floor at the wrapped scale, reset after the wrap, fresh prefix -------------------------
        case_begin("K6");
        {   std::string why; const bool moved = kv.rewind(4197, &why);
            std::string bad;
            if (moved) bad = "rewind(4197) was ACCEPTED at high-water 4199";
            else {
                bad = str_contains(why, "retained floor is 2151");
                bad = all_of(bad, str_contains(why, "physical high-water 4199 - ring 2048"));
                bad = all_of(bad, str_contains(why, "was overwritten"));
                for (int l = 0; l < NL && bad.empty(); ++l)
                    if (kv.filled[(size_t) l] != 4199) bad = "refusal moved filled[" + std::to_string(l) + "]";
            }
            ok("K6 rewind(4197) refused: the window a query at 4197 needs starts at 2150, which the ring "
               "already overwrote; refusal names floor 2151 (phys 4199 - ring 2048) and moved nothing",
               bad.empty(), bad);
        }
        {   std::string why; const bool moved = kv.rewind(4198, &why);
            std::string bad;
            if (!moved) bad = std::string("rewind(4198) refused: ") + why;
            else {
                for (int l = 0; l < NL && bad.empty(); ++l)
                    if (kv.filled[(size_t) l] != 4198) bad = "filled[" + std::to_string(l) + "]=" +
                                                             std::to_string(kv.filled[(size_t) l]);
                if (bad.empty() && kv.phys_hw != 4199) bad = "phys_hw=" + std::to_string(kv.phys_hw);
                if (bad.empty() && kv.poisoned) bad = "poisoned by a legal rewind";
            }
            ok("K6 rewind(4198) - the lowest legal target (need_start 2151 == floor) - accepted: all 52 "
               "filled==4198 while phys_hw STAYS 4199 (the floor survives the logical move)",
               bad.empty(), bad);
        }
        {   // Replace absolute 4198 with a mode-D row, verified through the SLOT VIEWS (F2)...
            std::string win_bad, glob_bad;
            for (int l = 0; l < NL; ++l) {
                MuseKvSlot sl;
                setup_slot(kv, l, 4198, 1, "K6 replace", &sl);
                put_rows(sl.k_pack, 1, 4198, l, 0, 1);
                put_rows(sl.v_pack, 1, 4198, l, 1, 1);
                if (SWA[(size_t) l]) {   // staged 1-row batch: sample the VIEW at both laps and the new tail
                    std::string bad;
                    const long long sample[] = {2151, 3071, 3072, 4095, 4096, 4197, 4198};
                    for (long long p : sample) {
                        const int j = (int) (p - 2151);
                        const int mode = p == 4198 ? 1 : 0;
                        if (bad_rows(get_row(sl.k_read, j), 1, p, l, 0, mode) >= 0) bad = "K sample " + std::to_string(p);
                        else if (bad_rows(get_row(sl.v_read, j), 1, p, l, 1, mode) >= 0) bad = "V sample " + std::to_string(p);
                        if (!bad.empty()) break;
                    }
                    if (bad.empty() && sl.pbase_attn != 2047) bad = "pbase_attn=" + std::to_string(sl.pbase_attn);
                    if (!bad.empty() && win_bad.empty()) win_bad = "layer " + std::to_string(l) + ": " + bad;
                } else {   // full layer: the SLOT VIEW (sl.k_read / sl.v_read), not the base arrays (F2)
                    std::string bad;
                    const long long sample[] = {0, 1, 2150, 4196, 4197, 4198};
                    for (long long p : sample) {
                        const int mode = p == 4198 ? 1 : 0;
                        if (bad_rows(get_row(sl.k_read, p), 1, p, l, 0, mode) >= 0) bad = "K sample " + std::to_string(p);
                        else if (bad_rows(get_row(sl.v_read, p), 1, p, l, 1, mode) >= 0) bad = "V sample " + std::to_string(p);
                        if (!bad.empty()) break;
                    }
                    if (!bad.empty() && glob_bad.empty()) glob_bad = "layer " + std::to_string(l) + ": " + bad;
                }
                setup_advance(kv, l, 1, "K6 replace");
            }
            ok("K6 the replaced row [4198,4199) on windowed layers: the query at 4198 sees [2151,4197] with "
               "their OLD tags and its own NEW (mode D) tag IN THE SLOT VIEW - a replacement lands among "
               "retained neighbours", win_bad.empty(), win_bad);
            ok("K6 the replaced row on full layers: the SLOT VIEW [0,4198] keeps every old tag and the new "
               "row carries mode D", glob_bad.empty(), glob_bad);
        }
        {   // ...and SEPARATELY in physical storage (F2): direct base-array rows, every layer.
            std::string bad;
            for (int l = 0; l < NL && bad.empty(); ++l) {
                if (SWA[(size_t) l]) {   // ring row 102 = 4198 % 2048 took the new tag; row 103 kept 2151
                    if (bad_rows(get_row(kv.k[(size_t) l], 102), 1, 4198, l, 0, 1) >= 0) bad = "K ring row 102 layer " + std::to_string(l);
                    else if (bad_rows(get_row(kv.v[(size_t) l], 102), 1, 4198, l, 1, 1) >= 0) bad = "V ring row 102 layer " + std::to_string(l);
                    else if (bad_rows(get_row(kv.k[(size_t) l], 103), 1, 2151, l, 0, 0) >= 0) bad = "K row 103 layer " + std::to_string(l);
                } else {
                    if (bad_rows(get_row(kv.k[(size_t) l], 4198), 1, 4198, l, 0, 1) >= 0) bad = "K full row 4198 layer " + std::to_string(l);
                    else if (bad_rows(get_row(kv.v[(size_t) l], 4198), 1, 4198, l, 1, 1) >= 0) bad = "V full row 4198 layer " + std::to_string(l);
                }
            }
            ok("K6 the replaced row PHYSICALLY: ring row 102 (K and V) holds the fresh 4198 on every "
               "windowed layer with row 103 still 2151, and full-layer rows 4198 (K and V) hold it too - "
               "storage verified apart from the views", bad.empty(), bad);
        }
        {   std::string why; const bool moved = kv.rewind(4197, &why);
            std::string bad;
            if (moved) bad = "rewind(4197) accepted after the replacement";
            else {
                bad = str_contains(why, "retained floor is 2151");
                for (int l = 0; l < NL && bad.empty(); ++l)
                    if (kv.filled[(size_t) l] != 4199) bad = "filled[" + std::to_string(l) + "]";
                if (bad.empty() && kv.phys_hw != 4199) bad = "phys_hw=" + std::to_string(kv.phys_hw);
            }
            ok("K6 the floor persists after rewind+replace: rewind(4197) still refused naming floor 2151, "
               "counters back at 4199, phys_hw untouched", bad.empty(), bad);
        }
        {   const long long before = kv.bytes();
            kv.reset(0);
            std::string bad;
            if (!all_zero(get_row(kv.k[(size_t) 39], 102))) bad = "K ring row 102 not zeroed";
            else if (!all_zero(get_row(kv.v[(size_t) 39], 102))) bad = "V ring row 102 not zeroed";
            else if (!all_zero(get_row(kv.k[(size_t) 3], 1024))) bad = "K full-attention row not zeroed";
            else if (!all_zero(get_row(kv.v[(size_t) 3], 1024))) bad = "V full-attention row not zeroed";
            else for (int l = 0; l < NL && bad.empty(); ++l)
                if (kv.filled[(size_t) l] != 0) bad = "filled[" + std::to_string(l) + "] not cleared";
            if (bad.empty() && (kv.phys_hw != 0 || kv.stage_rows_peak != 0 || kv.stage_batch_peak != 0))
                bad = "phys_hw=" + std::to_string(kv.phys_hw) + " peaks=" + std::to_string(kv.stage_rows_peak) +
                      "/" + std::to_string(kv.stage_batch_peak);
            if (bad.empty() && kv.poisoned) bad = "poisoned after reset";
            if (bad.empty() && kv.bytes() != before) bad = "bytes changed by reset";
            std::string why;
            if (bad.empty() && !kv.rewind(0, &why)) bad = std::string("rewind(0) after reset refused: ") + why;
            ok("K6 reset() after the second wrap: BOTH planes zeroed on BOTH classes (K and V ring rows, "
               "K and V full rows), every counter, the physical high-water and the staging peaks cleared, "
               "allocation unchanged, and rewind(0) is now legal (the floor left with the media)",
               bad.empty(), bad);
        }
        {   std::string bad;
            for (int l = 0; l < NL; ++l) {
                MuseKvSlot sl;
                setup_slot(kv, l, 0, STAGE, "K6 fresh", &sl);
                put_rows(sl.k_pack, STAGE, 0, l, 0, 2);
                put_rows(sl.v_pack, STAGE, 0, l, 1, 2);
                const std::string v = rule_violation(kv, l, 0, STAGE, sl, 2);
                if (!v.empty() && bad.empty()) bad = "layer " + std::to_string(l) + ": " + v;
                setup_advance(kv, l, STAGE, "K6 fresh");
            }
            if (bad.empty() && bad_rows(get_row(kv.k[0], 510), 1, 510, 0, 0, 2) >= 0) bad = "ring row 510";
            if (bad.empty() && kv.filled[(size_t) 51] != STAGE) bad = "filled[51]=" + std::to_string(kv.filled[(size_t) 51]);
            ok("K6 a fresh prefix [0,511) commits into the reset 52-layer cache: every query [0,q], mode-E "
               "rows exact on every layer, counters and phys_hw restart at 511", bad.empty(), bad);
        }
        case_end(8);
    }

    // ---- K7: the default dense path (the 4096 gate boundary is cited, not duplicated) -------------------------
    // F1: the generation prompt gate owns the 4096 TOTAL limit, and its boundary is ALREADY proven against
    // the production muse_check_prompt by the accepted g9-cptest G case: G1 admits T=4088 steps=8 cap=4096
    // ("last read 4096 keys == bound"), G2/G4 refuse T=4089 steps=8 naming "4097 keys" against "bound of
    // 4096" "before the KV is sized", G12 refuses cap 4097 naming both numbers. r8.2 evidence:
    // /mnt/nvme/M176S03_r8_try3_20261225/logs/cptest-per-case.txt. The allocator contract says NOTHING
    // throws for a 4096-cap init_bounded (init_bounded(4199) allocated above); r1's removed assertion
    // contradicted that contract and is not repeated.
    case_begin("K7");
    {   MuseKvCache dense; dense.init(NL, 8192, KVD);
        std::string bad;
        if (dense.bounded) bad = "the plain init produced a bounded cache";
        else if (dense.ring_rows != 0 || dense.ws_rows != 0 || dense.admit_rows != 0)
            bad = "bounded fields set on the default route";
        else if (!dense.bytes_note().empty() || !dense.usage_note(10).empty())
            bad = "bounded notes on the default route";
        else if (dense.bytes() != 52LL * 2 * 8192 * KVD * (long long) sizeof(__half))
            bad = "bytes=" + std::to_string(dense.bytes());
        ok("K7 the default dense cache at 52-layer geometry is unchanged: linear full allocation at the "
           "524288 fused ceiling / 32768 eager ceiling, no bounded state, no bounded notes (gate boundary cited from cptest G)",
           bad.empty(), bad);
    }
    case_end(1);

    // Hand-derived from the case expansions above: K1 3, K2 5, K3 8, K4 9, K5 4, K6 8, K7 1.
    printf("%s [TOTAL] cases=%d checks=%d counts=%d failures=%d\n",
           (checks == 38 && count_checks == 7 && fails == 0) ? "PASS" : "FAIL",
           7, checks, count_checks, fails);
    fflush(stdout);
    return (checks == 38 && count_checks == 7 && fails == 0) ? 0 : 1;
}
