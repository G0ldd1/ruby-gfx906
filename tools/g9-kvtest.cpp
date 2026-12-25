// g9-kvtest - BL-115 bounded f16 KV cache regression (no model; needs a card for hipMalloc, no weights).
//
// What this is: executable expectations against the REAL MuseKvCache interface (muse_block.h/.hip). Nothing here
// reimplements the cache's formulas: every expected value is an ABSOLUTE POSITION derived from the published
// sliding rule (BL-30) - a query at absolute position q reads keys [max(0, q - win + 1), q] - restated per query
// from the shipped clamp's own arithmetic, and read back as exact f16 position tags written by this file.
//
// r3 rules this file obeys (r2 verdict, point 5, and the controls points 1-4 ask for):
//   Order. After every slot(), this file writes the batch's own K AND V rows BEFORE any get_rows/verify_batch
//     reads a span that contains them - production attention never reads rows its pack has not written, and a
//     check that verifies unwritten rows checks nothing. Retained state is verified INDEPENDENTLY after each
//     commit: ring rows read back directly, K and V separately.
//   Sizes. verify_batch checks BOTH vectors before touching either.
//   Literals. No string literal spans lines without closing - r2 shipped two raw newlines here; the build would
//     have caught them, but a source-only cycle must not ship what the author would be embarrassed by.
// Controls added for the r2 findings: the retained floor is PHYSICAL (F1: rewind(2060) refused at the moment
//   the logical counter reads 2061, replacement verified after; F1e reset clears the floor); slot/advance pair
//   and staging reserves (E8); a REAL partial commit - K landed, V did not - poisons without publishing (E7);
//   a bound below the window sizes the ring at the bound, never above control (E9).
// r4 rules (r3 verdict): the effective admission is ONE derived number - min(requested, ring) - so short runs
//   are admitted (A6) and a request over the ring clamps (A4b/E9); every refusal asserted here must be
//   DETERMINISTIC ARITHMETIC, never a room verdict that depends on the host card (A1, A8); the floor test runs
//   BEFORE the replacement it could mask (F1c); fast-path publication is stream-ORDERED and the contract says
//   so (muse_block.h) - this file synchronizes before every read-back regardless.
// r5 rules (first device run: 41/45, four failures ALL fixture-side):
//   Owned results. try_slot/try_advance return an OWNED Res per call - the old helpers returned a pointer into
//     ONE global string, and E8 printed it after later calls had overwritten it, so the log showed the last
//     refusal instead of the one captured. No shared message buffer exists in this file anymore.
//   No silent skips. Every slot/advance whose SUCCESS is a prerequisite goes through setup_slot/setup_advance,
//     which abort the run (exit 3, printed line) on ANY unexpected refusal - the r4 device run proved that
//     try-if warm-ups can silently no-op and make a check fail for a reason nobody tested. Prerequisite state
//     is asserted at each stage: [8,8] then [12,8] (E6), [16,16] (E8), filled=12 before the E9 bound refusal.
//   Legal prerequisites. Warm-up batches respect the cache's own admission (<= 5 at WA geometry - the r4 warm-ups
//     of 8 rows violated ADMIT=5 and never armed anything); seeds are REAL batches with K AND V packed, so
//     pbase==filled contiguity (the baseline contract, pristine muse_block.hip:238) holds by construction.
//   Distinct reasons. Every refusal asserted here names the mechanism that must produce it: "past the declared
//     bound" for the bound, "admits at most" for admission, "already has a batch in flight"/"staging is reserved
//     by block"/"does not pair: in flight is 1" for pairing, "different positions" for the interrupted pass,
//     "holds N rows and this batch reads" for the contiguity gap - never just a shared prefix constant.
#include "muse_block.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace g9;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "FATAL hip: %s at %s:%d: %s\n", #x, __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)

static int fails = 0, checks = 0;
static void ok(const char * what, bool pass, const std::string & got) {
    ++checks;
    if (!pass) ++fails;
    printf("%s %s%s%s\n", pass ? "PASS" : "FAIL", what, pass ? "" : " | got: ", pass ? "" : got.c_str());
    fflush(stdout);
}

// r5: an OWNED per-call result. Empty msg = the call succeeded; msg keeps the refusal text alive as long as
// this Res lives, so any number of them can be captured in any order and printed whenever the check is made.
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
// Prerequisite calls: an unexpected refusal means every state this check derives is fiction, so the run ABORTS
// immediately with what was refused. exit(3) is neither 0 (pass) nor 1 (a check failed): it is visible.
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

// Tag domains. Every f16 here holds an exact small integer, so a read-back is exact equality, never a tolerance.
// TAG_A (win 16, seq 200, 4 layers): one dimension carries (layer, K-or-V, position) at once:
//   tag = ((layer * 2 + is_v) * 256) + pos + 1, max (3*2+1)*256 + 200 + 1 = 1929, exact in f16.
// TAG_B (file-scale geometry, positions past 2047 where one f16 can no longer hold one): position split across
//   two dimensions, K: d0 = pos % 32, d1 = pos / 32; V reverses first (2400 - pos) so K and V share no value.
enum TagMode { TAG_A, TAG_B };
static long long tag_of(int mode, int layer, int is_v, long long pos, int dim) {
    if (mode == TAG_A) return (long long) ((layer * 2 + is_v) * 256) + pos + 1;
    const long long p = is_v ? (2400 - pos) : pos;
    return dim == 0 ? (p % 32) : (p / 32);
}
static void put_rows(__half * dst, int rows, int kvd, long long first_pos, int layer, int is_v, int mode) {
    std::vector<__half> h((size_t) rows * kvd);
    for (int r = 0; r < rows; ++r)
        for (int d = 0; d < kvd; ++d)
            h[(size_t) r * kvd + d] = __float2half((float) tag_of(mode, layer, is_v, first_pos + r, d));
    CK(hipMemcpy(dst, h.data(), h.size() * sizeof(__half), hipMemcpyHostToDevice));
}
static std::vector<__half> get_rows(__half * src, int rows, int kvd) {
    std::vector<__half> h((size_t) rows * kvd);
    CK(hipMemcpy(h.data(), src, h.size() * sizeof(__half), hipMemcpyDeviceToHost));
    return h;
}
static bool all_zero(const std::vector<__half> & h) {
    for (__half x : h) if (__half2float(x) != 0.0f) return false;
    return true;
}
// Does buffer row r hold absolute position want_first + r? -1 on success, else the first bad row.
static int bad_row(const std::vector<__half> & h, int rows, int kvd, long long want_first, int layer, int is_v, int mode) {
    for (int r = 0; r < rows; ++r)
        for (int d = 0; d < kvd; ++d)
            if (__half2float(h[(size_t) r * kvd + d]) != (float) tag_of(mode, layer, is_v, want_first + r, d)) return r;
    return -1;
}

// The per-batch check. Read buffer row j holds absolute position first + j; attention is handed prefix length
// pbase_attn. For EVERY query t: the clamp's own arithmetic (nv = pbase_attn + t + 1, lo = max(0, nv - win))
// must select buffer rows whose tags are exactly the published-rule positions [max(0, q-win+1), q] for
// q = pbase + t. A right buffer with a wrong pbase_attn, or the right count in the wrong order, fails here even
// though a whole-buffer "does it span the window" check would pass. The caller MUST have packed this batch's
// own rows first - verify reads them and expects to find them.
struct Verify { bool pass = true; std::string why; };
static Verify verify_batch(const std::vector<__half> & K, const std::vector<__half> & V, int kvd, int layer, int mode,
                           int win, long long pbase, int rows, const MuseKvSlot & sl, bool swa_layer) {
    Verify vr;
    const long long first = swa_layer ? (pbase - (win - 1) > 0 ? pbase - (win - 1) : 0) : 0;
    const int vis = (int) (pbase + rows - first);
    if ((size_t) vis * kvd > K.size() || (size_t) vis * kvd > V.size()) {
        vr.pass = false; vr.why = "visible span exceeds a read-back (K " + std::to_string(K.size()) +
                                  " V " + std::to_string(V.size()) + " need " + std::to_string((size_t) vis * kvd) + ")";
        return vr;
    }
    if (sl.pbase_attn != (int) (pbase - first)) {
        vr.pass = false; vr.why = "prefix " + std::to_string(sl.pbase_attn) + " expected " + std::to_string(pbase - first);
        return vr;
    }
    int b = bad_row(K, vis, kvd, first, layer, 0, mode);
    if (b >= 0) { vr.pass = false; vr.why = "K row " + std::to_string(b) + " (absolute " + std::to_string(first + b) + ")"; return vr; }
    b = bad_row(V, vis, kvd, first, layer, 1, mode);
    if (b >= 0) { vr.pass = false; vr.why = "V row " + std::to_string(b) + " (absolute " + std::to_string(first + b) + ")"; return vr; }
    for (int t = 0; t < rows; ++t) {
        const long long q = pbase + t;
        const int nv = sl.pbase_attn + t + 1;                 // exactly what k_attn_softmax computes
        const int lo = swa_layer ? (nv - win > 0 ? nv - win : 0) : 0;
        const long long rule_lo = swa_layer ? (q - win + 1 > 0 ? q - win + 1 : 0) : 0;
        if (first + lo != rule_lo || first + (nv - 1) != q) {
            vr.pass = false;
            vr.why = "query at " + std::to_string(q) + " selects [" + std::to_string(first + lo) + "," +
                     std::to_string(first + nv - 1) + "] rule says [" + std::to_string(rule_lo) + "," +
                     std::to_string(q) + "]";
            return vr;
        }
        for (int j = lo; j < nv; ++j) {   // the K tags attention will multiply are the rule's positions
            const long long want = first + j;
            if (__half2float(K[(size_t) j * kvd]) != (float) tag_of(mode, layer, 0, want, 0)) {
                vr.pass = false; vr.why = "query " + std::to_string(q) + " reads K of " + std::to_string(want) + " wrong";
                return vr;
            }
        }
    }
    return vr;
}

int main() {
    const int WA = 16, ADMIT = 5, SEQ = 200, KVD = 3;   // A geometry: ring 16, staging 20 rows, 12+ ring lapses
    std::vector<bool> swa = {true, false, true, true};  // 3 windowed + 1 full-attention, the file's mix in miniature
    const int NL = (int) swa.size();

    {   // N0: a cache that was never initialised refuses, naming itself.
        MuseKvCache c; MuseKvSlot sl;
        const Res r = try_slot(c, 0, 0, 1, &sl);
        ok("N0 use-before-init refuses with the init gap", !r.ok() && strstr(r.why(), muse_blk_gap_cache_init) != nullptr,
           r.ok() ? "no refusal" : r.msg);
    }

    {   // A1 (r4 verdict point 2): the refusal must be DETERMINISTIC AND ARITHMETIC-ONLY, never a room verdict
        // the host card happens to give. r3's 2e9-row ask needs 24 GB, which a 32 GiB MI50 reports as free - the
        // check would then ATTEMPT the giant allocation: nondeterministic across cards, and exactly the device
        // behavior a source-only cycle must not smuggle in. INT_MAX rows x INT_MAX kv width overflows int64
        // sizing, so the arithmetic itself refuses on every machine before any room question or allocation.
        std::string msg; const char * why = nullptr;
        MuseKvCache big;
        try { big.init_bounded(1, 2147483647, 2147483647, std::vector<bool>{false}, WA, ADMIT); }
        catch (const std::exception & e) { msg = e.what(); why = msg.c_str(); }
        ok("A1 arithmetic overflow in the geometry refuses deterministically BEFORE the room question and before "
           "any allocation, on any card (r3's ask was under a big card's free memory and would have allocated)",
           why && strstr(why, muse_blk_gap_cache_room) != nullptr && strstr(why, "addressable arithmetic") != nullptr &&
           why && strstr(why, "free of") == nullptr && big.layers == 0 && !big.bounded,
           why ? why : "it accepted INT_MAX rows x INT_MAX width");
    }

    MuseKvCache kv;
    kv.init_bounded(NL, SEQ, KVD, swa, WA, ADMIT);   // ring = WA rows per windowed layer; staging = WA-1+ADMIT

    {   // A2 accounting stated here from the geometry: fixed windowed + growing full + transient staging.
        const long long unit = 2LL * KVD * (long long) sizeof(__half);
        const long long want = 3LL * WA * unit + 1LL * SEQ * unit + 2LL * (WA - 1 + ADMIT) * KVD * 2LL;
        ok("A2 bytes() equals retained-windowed(fixed) + retained-full(growing) + staging",
           kv.bytes() == want, std::to_string(kv.bytes()) + " != " + std::to_string(want));
        const std::string n = kv.bytes_note();
        ok("A2b bytes_note() states fixed/windowed, growing/full and staging as separate terms",
           n.find("fixed") != std::string::npos && n.find("growing") != std::string::npos &&
           n.find("staging") != std::string::npos && n.find(std::to_string(WA)) != std::string::npos &&
           n.find(std::to_string(ADMIT)) != std::string::npos, n);
        // A3 the r1 defect inverted: retained must be exactly the ring whatever admit or bound are, and the ONLY
        // thing a bigger admit changes is staging.
        const long long u = 2LL * KVD * (long long) sizeof(__half);
        MuseKvCache ctl_eq, bnd_eq, ctl_big, bnd_big, wide;
        ctl_eq.init(1, WA, KVD);               // control at bound == window
        bnd_eq.init_bounded(1, WA, KVD, std::vector<bool>{true}, WA, ADMIT);
        ctl_big.init(1, 8 * WA, KVD);          // control at 8x bound
        bnd_big.init_bounded(1, 8 * WA, KVD, std::vector<bool>{true}, WA, ADMIT);
        // r4 verdict point 3: r3 asked admit = 4*5 = 20 against a 16-row ring, which r3's own init rule made a
        // guaranteed uncaught throw - the fixture assumed pre-ring admission semantics one check after testing
        // them. Use a LEGAL distinct admission so the staging-only claim is actually exercised.
        wide.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, 12);
        const long long bnd_eq_rows = bnd_eq.bytes() - 2LL * (WA - 1 + ADMIT) * KVD * 2LL;   // staging removed
        ok("A3 at bound == window the retained sliding rows EQUAL the control's, and staging is the only extra",
           bnd_eq_rows == (long long) WA * u, std::to_string(bnd_eq_rows) + " vs " + std::to_string(WA * u));
        ok("A3b past the window the ring stops growing and the control does not - same windowed rows at 8x the bound",
           bnd_big.bytes() - 2LL * (WA - 1 + ADMIT) * KVD * 2LL == (long long) WA * u && bnd_big.bytes() < ctl_big.bytes(),
           "bounded=" + std::to_string(bnd_big.bytes()) + " control=" + std::to_string(ctl_big.bytes()));
        ok("A4 a distinct legal admission (12) changes staging only - retained sliding storage stays exactly the "
           "window, and staging grows by the admission change alone",
           wide.ring_rows == WA && wide.window_rows == WA && wide.admit_rows == 12 && wide.ws_rows == WA - 1 + 12,
           "ring=" + std::to_string(wide.ring_rows) + " admit=" + std::to_string(wide.admit_rows) +
           " ws=" + std::to_string(wide.ws_rows));
        {   // A4b: a requested admit ABOVE the ring is a clamp, not a refusal and not a bigger buffer (r4 point 1).
            MuseKvCache over; over.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, 4 * ADMIT);   // 20 > 16
            ok("A4b requested admit 20 on a 16-row ring clamps to admit_rows 16 / ws 15+16 - the r3 self-refusal "
               "and an over-sized staging buffer are BOTH gone",
               over.ring_rows == WA && over.admit_rows == WA && over.ws_rows == WA - 1 + WA,
               "admit=" + std::to_string(over.admit_rows) + " ws=" + std::to_string(over.ws_rows));
        }
        MuseKvSlot sl;
        const Res r = try_slot(kv, 0, 0, ADMIT + 1, &sl);   // fresh cache: pbase 0 == filled 0, so ONLY admission
        ok("A5 an over-admit batch is refused, naming admit and the no-split rule",                        // can refuse
           !r.ok() && strstr(r.why(), muse_blk_gap_cache_cap) != nullptr && strstr(r.why(), "admits") != nullptr &&
           strstr(r.why(), "split") != nullptr, r.ok() ? "no refusal" : r.msg);
    }

    {   // A6/A7/A8 (r4 verdict point 1): the effective admission must come from the ACTUAL bounds, and the
        // refusal paths must be deterministic. Window 2048 and kv width 2 keep every allocation here tiny.
        MuseKvCache sh; sh.init_bounded(1, 29, 2, std::vector<bool>{true}, 2048, 512);   // the verdict's T=5+24
        MuseKvSlot s1;
        setup_slot(sh, 0, 0, 29, "A6 full-ring batch", &s1);                    // 29 == min(512, ring 29): admitted
        const bool short_adm = sh.ring_rows == 29 && sh.admit_rows == 29 && sh.ws_rows == 28 + 29 &&
                               s1.pbase_attn == 0;                              // full ring, fast path
        setup_advance(sh, 0, 29, "A6 full-ring advance");                       // filled -> 29 == the bound
        const Res rpast = try_slot(sh, 0, 29, 1, &s1);                           // one row past the bound
        ok("A6 the verdict's short run (T=5, 24 steps -> ring 29) is ADMITTED: admission equals the ring, one "
           "29-row batch fills it on the fast path, and one row past the bound still refuses - the r3 fixed-512 "
           "self-rejection is gone at both sites",
           short_adm && !rpast.ok() && strstr(rpast.why(), "past the declared bound") != nullptr,
           "ring=" + std::to_string(sh.ring_rows) + " admit=" + std::to_string(sh.admit_rows) +
           (rpast.ok() ? " past-bound accepted" : rpast.msg));
        MuseKvCache c512; c512.init_bounded(1, 513, 2, std::vector<bool>{true}, 2048, 512);   // ring 513
        MuseKvSlot s2;
        const bool b512 = try_slot(c512, 0, 0, 512, &s2).ok();   // a 512-row batch = exactly the cap: admitted
        // A FRESH cache for the refusal: on c512 the pairing mark from the accepted slot would refuse first,
        // and the 513-row check would pass for the wrong reason.
        MuseKvCache c513g; c513g.init_bounded(1, 513, 2, std::vector<bool>{true}, 2048, 512);
        const Res r513 = try_slot(c513g, 0, 0, 513, &s2);         // one past the effective admission
        ok("A7 admission boundary 512/513 on a ring above them: a 512-row batch is admitted (exactly the cap), "
           "a 513-row batch refuses naming the effective admission",
           b512 && !r513.ok() && strstr(r513.why(), muse_blk_gap_cache_cap) != nullptr &&
           strstr(r513.why(), "admits at most 512") != nullptr,
           r513.ok() ? "513-row batch accepted" : r513.msg);
        std::string wws; bool wsref = false;
        try { MuseKvCache x; x.init_bounded(1, 2000000000, 1, std::vector<bool>{true}, 2147483647, 2000000000); }
        catch (const std::exception & e) { wws = e.what(); wsref = strstr(e.what(), "staging depth") != nullptr; }
        ok("A8 the sum guard fires BEFORE the room question: window INT_MAX, bound 2e9, admission 2e9, kvd 1 - "
           "every product fits int64 yet the staging depth 4e9-1 leaves int, so the geometry refuses by name",
           wsref, wws.empty() ? "the over-deep staging was accepted" : wws);
    }

    {   // E9 (r2 verdict point 3, r5 sequence fix): a bound BELOW the window sizes the ring at the bound. r4
        // asked prefix 11 on a fresh filled=0 cache - the BASELINE contiguity contract (pristine :238) refused
        // before admission could be reached, and the follow-on bound check then refused for the same wrong
        // reason. r5 fills 0..10 with legal batches (5+5+1, K and V packed), lands the fast-path batch ON the
        // bound edge (prefix 11 -> filled 12), and only THEN asks for the row past the exact bound.
        MuseKvCache ctl12, bnd12; ctl12.init(1, 12, KVD);
        bnd12.init_bounded(1, 12, KVD, std::vector<bool>{true}, WA, ADMIT);   // ring = min(16, 12) = 12
        const long long u = 2LL * KVD * (long long) sizeof(__half);
        const long long retained = bnd12.bytes() - 2LL * (11 + ADMIT) * KVD * 2LL;   // ws = min(15,11)+min(5,12)
        {   // prerequisite fill, every batch legal (rows <= ADMIT) and fully packed
            MuseKvSlot s;
            setup_slot(bnd12, 0, 0, 5, "E9 fill 0", &s);
            put_rows(s.k_pack, 5, KVD, 0, 0, 0, TAG_A); put_rows(s.v_pack, 5, KVD, 0, 0, 1, TAG_A);
            setup_advance(bnd12, 0, 5, "E9 fill 0");
            setup_slot(bnd12, 0, 5, 5, "E9 fill 5", &s);
            put_rows(s.k_pack, 5, KVD, 5, 0, 0, TAG_A); put_rows(s.v_pack, 5, KVD, 5, 0, 1, TAG_A);
            setup_advance(bnd12, 0, 5, "E9 fill 5");
            setup_slot(bnd12, 0, 10, 1, "E9 fill 10", &s);
            put_rows(s.k_pack, 1, KVD, 10, 0, 0, TAG_A); put_rows(s.v_pack, 1, KVD, 10, 0, 1, TAG_A);
            setup_advance(bnd12, 0, 1, "E9 fill 10");
            if (bnd12.filled[0] != 11) { printf("SETUP-ABORT E9: fill ended at %d, expected 11\n", bnd12.filled[0]);
                                         fflush(stdout); return 3; }
            // the batch at the bound edge: fast path (11 + 1 <= ring 12), own rows packed, commit lands ON 12
            setup_slot(bnd12, 0, 11, 1, "E9 edge batch", &s);
            const bool fast12 = s.pbase_attn == 11;
            put_rows(s.k_pack, 1, KVD, 11, 0, 0, TAG_A); put_rows(s.v_pack, 1, KVD, 11, 0, 1, TAG_A);
            setup_advance(bnd12, 0, 1, "E9 edge batch");
            const bool filled12 = bnd12.filled[0] == 12;        // REQUIRED before the bound refusal means what it says
            const Res rpast = try_slot(bnd12, 0, 12, 1, &s);    // contiguity passes (12 == filled 12); ONLY the
            // r4 point 1: admit > ring is now the CLAMP, not a refusal (r3 refused here, which is the very rule
            // that rejected valid short runs). The clamp must bind BOTH fields the copies read: admit_rows and ws.
            std::string why; bool clamp12 = false;
            try { MuseKvCache x; x.init_bounded(1, 12, KVD, std::vector<bool>{true}, WA, 20);
                  clamp12 = x.admit_rows == 12 && x.ws_rows == 11 + 12; }
            catch (const std::exception & e) { why = e.what(); }
            ok("E9 bound < window: ring sized at the bound (retained EQUALS control, never above), the linear fast "
               "path is total there, past-bound still refuses, and a requested admit of 20 clamps to the 12-row ring "
               "(admit_rows 12, ws 23) instead of refusing or over-sizing",
               bnd12.ring_rows == 12 && retained == 12 * u && ctl12.bytes() == 12 * u && fast12 && filled12 &&
               !rpast.ok() && strstr(rpast.why(), "past the declared bound") != nullptr && clamp12 &&
               bnd12.bytes_note().find("bound-capped") != std::string::npos,
               "ring=" + std::to_string(bnd12.ring_rows) + " retained=" + std::to_string(retained) +
               " clamp=" + (clamp12 ? "ok" : why.empty() ? "wrong fields" : why) +
               " filled=" + std::to_string(bnd12.filled[0]) +
               (rpast.ok() ? " past-bound accepted" : " refused: " + rpast.msg));
        }
    }

    {   // B1 the first boundary the Reviewer named, at 16-row scale for the file's 2048: filled lands EXACTLY on
        // the ring boundary (16), and the next one-row batch must stage with a window-1 prefix. r3 order: the
        // batch's own K AND V rows are packed BEFORE the staged span is read back and verified. r5: the warm-up
        // walk goes through setup helpers, so "walked" (r4's silent-skip flag) no longer exists.
        MuseKvCache c; c.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT);
        for (int p = 0; p < 15; p += 5) {                      // 5 + 5 + 5 = 15, all on the pre-wrap fast path
            MuseKvSlot s;
            setup_slot(c, 0, p, 5, "B1 warm-up", &s);
            put_rows(s.k_pack, 5, KVD, p, 0, 0, TAG_A); put_rows(s.v_pack, 5, KVD, p, 0, 1, TAG_A);
            setup_advance(c, 0, 5, "B1 warm-up");
        }
        { MuseKvSlot s;                                        // the row that lands ON the boundary: filled -> 16
          setup_slot(c, 0, 15, 1, "B1 boundary row", &s);
          put_rows(s.k_pack, 1, KVD, 15, 0, 0, TAG_A); put_rows(s.v_pack, 1, KVD, 15, 0, 1, TAG_A);
          setup_advance(c, 0, 1, "B1 boundary row"); }
        MuseKvSlot sl;
        setup_slot(c, 0, WA, 1, "B1 staged slot", &sl);        // must arm: staging with the window-1 prefix
        put_rows(sl.k_pack, 1, KVD, WA, 0, 0, TAG_A); put_rows(sl.v_pack, 1, KVD, WA, 0, 1, TAG_A);
        const bool staged = sl.k_read == c.ws_k && sl.pbase_attn == WA - 1;
        Verify vr = verify_batch(get_rows(sl.k_read, WA, KVD), get_rows(sl.v_read, WA, KVD), KVD,
                                 0, TAG_A, WA, WA, 1, sl, true);
        ok("B1 pbase==window, rows==1: staged read, prefix exactly window-1, own rows present, and the single "
           "query sees exactly keys [1, 16] by tag", staged && vr.pass, staged ? vr.why : "not staged or prefix wrong");
        std::string rew_msg;
        const bool rew_refused = c.rewind(WA - 1, &rew_msg) == false && rew_msg.find("in flight") != std::string::npos;
        ok("B1b with a batch in flight, a rewind underneath it is refused naming the in-flight layer", rew_refused,
           rew_msg);
        setup_advance(c, 0, 1, "B1 staged settle");
        // C2 partial last chunk landing exactly on the sequence end; one row past the end refuses on the bound.
        MuseKvCache e; e.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT);
        for (int q = 0; q < 195; q += 5) {
            MuseKvSlot s;
            setup_slot(e, 0, q, 5, "C2 warm-up", &s);
            put_rows(s.k_pack, 5, KVD, q, 0, 0, TAG_A); put_rows(s.v_pack, 5, KVD, q, 0, 1, TAG_A);
            setup_advance(e, 0, 5, "C2 warm-up");
        }
        { MuseKvSlot s;                                        // rows = 5 again: fills EXACTLY to 200
          setup_slot(e, 0, 195, 5, "C2 final fill", &s);
          put_rows(s.k_pack, 5, KVD, 195, 0, 0, TAG_A); put_rows(s.v_pack, 5, KVD, 195, 0, 1, TAG_A);
          setup_advance(e, 0, 5, "C2 final fill"); }
        { MuseKvSlot t; const Res r2 = try_slot(e, 0, 200, 1, &t);   // filled 200: contiguity passes; ONLY the bound
          ok("C2 the exact sequence end is accepted and one row past it refuses with the bound",               // can refuse
             !r2.ok() && strstr(r2.why(), muse_blk_gap_cache_cap) != nullptr &&
             strstr(r2.why(), "past the declared bound") != nullptr,
             r2.ok() ? "past-end accepted" : r2.msg); }
    }

    {   // D1-D7 THE STRADDLE at the file's own numbers: window 2048, ONE chunk carrying [2040, 2061) across the
        // wrap row 2048, with no intermediate commit. Single windowed layer so every count is unambiguous.
        // r3 order: pack the straddling batch's K and V into staging FIRST, then check the ring is still the old
        // world, then verify every query (its own rows present), then commit, then read K and V of the ring back
        // INDEPENDENTLY.
        const int WB = 2048, ADB = 32, SEQB = 2100, KB = 2;    // B-tag: position split across two exact f16 dims
        MuseKvCache c; c.init_bounded(1, SEQB, KB, std::vector<bool>{true}, WB, ADB);
        for (int p = 0; p < 2040; p += 8) {                    // pre-wrap walk lands exactly at 2040, ring linear
            MuseKvSlot s;
            setup_slot(c, 0, p, 8, "D walk", &s);
            put_rows(s.k_pack, 8, KB, p, 0, 0, TAG_B); put_rows(s.v_pack, 8, KB, p, 0, 1, TAG_B);
            setup_advance(c, 0, 8, "D walk");
        }
        MuseKvSlot sl;
        setup_slot(c, 0, 2040, 21, "D1 straddling chunk", &sl);   // must arm; everything below depends on it
        put_rows(sl.k_pack, 21, KB, 2040, 0, 0, TAG_B); put_rows(sl.v_pack, 21, KB, 2040, 0, 1, TAG_B);
        // The ring is still the OLD world: row 0 holds absolute 0 (written by the walk) and rows 2040..2047 were
        // NEVER written - this batch lives only in staging, K and V alike - no partial commit.
        auto ring0_pre = get_rows(c.k[0], 1, KB);
        auto ring_mid = get_rows(c.k[0] + (size_t) 2040 * KB, 8, KB);
        auto ring_mid_v = get_rows(c.v[0] + (size_t) 2040 * KB, 8, KB);
        const bool ring_old_row0 = bad_row(ring0_pre, 1, KB, 0, 0, 0, TAG_B) < 0;
        const bool ring_mid_zero = all_zero(ring_mid) && all_zero(ring_mid_v);
        Verify vr = verify_batch(get_rows(sl.k_read, 2061, KB), get_rows(sl.v_read, 2061, KB), KB,
                                 0, TAG_B, WB, 2040, 21, sl, true);
        ok("D1 one chunk [2040,2061) staged in a single call: prefix 2040, buffer spans absolute [0, 2060] with "
           "its own 21 rows packed, and every query's identity holds including windows starting at 2047, 2048, 2060",
           vr.pass, vr.why);
        ok("D2 staging at file geometry: prefix is min(pbase, window-1) = 2040, peak recorded, ws sized "
           "window-1+admit",
           sl.pbase_attn == 2040 && c.stage_batch_peak == 21 && c.ws_rows == WB - 1 + ADB,
           "prefix=" + std::to_string(sl.pbase_attn) + " peak=" + std::to_string(c.stage_batch_peak));
        ok("D3 no intermediate commit at the wrap: ring row 0 still holds position 0 and ring rows 2040..2047 "
           "are still unwritten zeros in K AND V while the straddling block is in flight",
           ring_old_row0 && ring_mid_zero, ring_old_row0 ? "rows 2040..2047 written early" : "ring row 0 moved early");
        std::string rew_why = "[not attempted]";
        const bool rew_denied = c.rewind(2050, &rew_why) == false;
        ok("D4 the straddling chunk in flight cannot be rewound underneath",
           rew_denied && rew_why.find("in flight") != std::string::npos, rew_why);
        setup_advance(c, 0, 21, "D5 straddle publish");
        ok("D5 one advance publishes all 21 rows - and the count moves exactly 21", c.filled[0] == 2061,
           std::to_string(c.filled[0]));
        auto ring0_post = get_rows(c.k[0], 1, KB);
        const bool ring_new_row0 = bad_row(ring0_post, 1, KB, 2048, 0, 0, TAG_B) < 0;      // 2048 % 2048 == 0
        const bool ring_new_row0_v = [&] { auto h = get_rows(c.v[0], 1, KB);
                                           return bad_row(h, 1, KB, 2048, 0, 1, TAG_B) < 0; }();
        const bool ring_row12 = [&] { auto h = get_rows(c.k[0] + 12 * KB, 1, KB);
                                      return bad_row(h, 1, KB, 2060, 0, 0, TAG_B) < 0; }();
        const bool ring_row12_v = [&] { auto h = get_rows(c.v[0] + 12 * KB, 1, KB);
                                        return bad_row(h, 1, KB, 2060, 0, 1, TAG_B) < 0; }();
        const bool ring_2040_2047 = [&] { auto h = get_rows(c.k[0] + (size_t) 2040 * KB, 8, KB);
                                          return bad_row(h, 8, KB, 2040, 0, 0, TAG_B) < 0; }();
        const bool ring_2040_2047_v = [&] { auto h = get_rows(c.v[0] + (size_t) 2040 * KB, 8, KB);
                                            return bad_row(h, 8, KB, 2040, 0, 1, TAG_B) < 0; }();
        ok("D6 after the single commit the ring holds 2040..2047 in place, 2048 at row 0 and 2060 at row 12 - "
           "read back from K and V independently", ring_new_row0 && ring_new_row0_v && ring_row12 && ring_row12_v &&
           ring_2040_2047 && ring_2040_2047_v,
           std::string(ring_new_row0 ? "" : "K row0 ") + (ring_new_row0_v ? "" : "V row0 ") +
           (ring_row12 ? "" : "K row12 ") + (ring_row12_v ? "" : "V row12 ") +
           (ring_2040_2047 ? "" : "K 2040..2047 ") + (ring_2040_2047_v ? "" : "V 2040..2047"));
        {   // The batch right after the straddle: its window [2014, 2061] crosses the ring's seam, so this is the
            // first read that needs both ring halves - and it must be per-query correct. r3 order: pack first.
            MuseKvSlot n;
            setup_slot(c, 0, 2061, 1, "D7 post-straddle batch", &n);
            put_rows(n.k_pack, 1, KB, 2061, 0, 0, TAG_B); put_rows(n.v_pack, 1, KB, 2061, 0, 1, TAG_B);
            Verify v2 = verify_batch(get_rows(n.k_read, 2048, KB), get_rows(n.v_read, 2048, KB), KB,
                                     0, TAG_B, WB, 2061, 1, n, true);
            ok("D7 the batch immediately after the straddle sees exactly [2014, 2061] read across the seam",
               v2.pass, v2.why);
            setup_advance(c, 0, 1, "D7 settle");
        }
        // F1 the PHYSICAL floor at file scale. Committed end 2062: floor = phys_hw - ring = 2062 - 2048 = 14.
        // Legality is need_start(p0) >= floor. r2 derived the floor from the mutable counter and so wrongly
        // admitted a second rewind one row lower after the first had landed; r3 keeps the floor physical.
        {   std::string why;
            const bool to2049 = c.rewind(2049, &why);
            ok("F1a rewind below the retained floor refuses naming it (p0=2049 needs position 2; floor is 14)",
               !to2049 && why.find("floor") != std::string::npos && c.filled[0] == 2062, why);
            const bool to2061 = c.rewind(2061, &why);          // need_start 14 >= 14: legal, the floor-edge case
            // F1c FIRST, before ANY replacement (r4 verdict point 4): at this instant the logical counter is
            // 2061, so a floor derived from the counter - the r2 defect - is 13 and would ADMIT rewind(2060).
            // Only the physical high-water 2062 keeps the floor at 14 and refuses it. r3 advanced the replacement
            // before this check, restoring H=2062, after which BOTH laws refuse - the check passed under the very
            // bug it was built to catch. Unmasked.
            std::string why2; const bool to2060 = c.rewind(2060, &why2);
            ok("F1c rewind(2060) refuses IMMEDIATELY after rewind to 2061 and BEFORE any replacement: the "
               "physical floor stays 14 (high-water 2062) while the logical counter reads 2061, where a "
               "counter-derived floor would be 13 and wrongly admit - refusal moves nothing",
               !to2060 && why2.find("floor") != std::string::npos && why2.find("high-water") != std::string::npos &&
               c.filled[0] == 2061, why2);
            // The replacement: legal ONLY because F1a landed on the floor edge (filled 2061). If the cache ever
            // refused its own edge case, that belongs in THIS check's got, not in an abort.
            MuseKvSlot s;
            const Res r3 = to2061 ? try_slot(c, 0, 2061, 1, &s) : Res{muse_blk_gap_cache_rows};
            if (r3.ok()) { put_rows(s.k_pack, 1, KB, 2061, 0, 0, TAG_B); put_rows(s.v_pack, 1, KB, 2061, 0, 1, TAG_B); }
            Verify v3 = r3.ok() ? verify_batch(get_rows(s.k_read, 2048, KB), get_rows(s.v_read, 2048, KB), KB,
                                               0, TAG_B, WB, 2061, 1, s, true) : Verify{};
            ok("F1b a rewind onto the floor edge is legal and its replacement batch re-reads [14, 2061] and "
               "overwrites 2061 itself - the replacement is supplied before anything reads it",
               to2061 && r3.ok() && v3.pass,
               std::string(to2061 ? "" : "2061 refused: " + why + " ") + (r3.ok() ? v3.why : r3.msg));
            if (r3.ok()) setup_advance(c, 0, 1, "F1b replacement publish");
            std::string why3; const bool back = c.rewind(100, &why3);
            ok("F1d rewinding into evicted history is refused with the floor named - never served from stale "
               "rows and never by lowering the floor",
               !back && why3.find("floor") != std::string::npos && why3.find("overwritten") != std::string::npos, why3);
            c.reset(0);
            CK(hipDeviceSynchronize());
            MuseKvSlot s4;
            setup_slot(c, 0, 0, 1, "F1e post-reset slot", &s4);
            put_rows(s4.k_pack, 1, KB, 0, 0, 0, TAG_B);
            setup_advance(c, 0, 1, "F1e post-reset publish");
            ok("F1e reset() is the only thing that clears the floor: after it the cache serves position 0 and the "
               "physical high-water restarts", c.phys_hw == 1 && c.filled[0] == 1,
               "phys_hw=" + std::to_string(c.phys_hw) + " filled=" + std::to_string(c.filled[0]));
        }
    }

    {   // E-block: failure semantics (poison-and-refuse), the pairing rules, and the two commit-fault shapes.
        // E1: pre-publication poison on a staged batch - every later call refuses, nothing moves, reset exits.
        MuseKvCache c; c.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT);
        for (int p = 0; p < 16; p += 5) {                      // 5+5+5+1: a legal walk onto the boundary
            const int rows = p + 5 <= 16 ? 5 : 16 - p;
            MuseKvSlot s;
            setup_slot(c, 0, p, rows, "E1 warm-up", &s);
            put_rows(s.k_pack, rows, KVD, p, 0, 0, TAG_A); put_rows(s.v_pack, rows, KVD, p, 0, 1, TAG_A);
            setup_advance(c, 0, rows, "E1 warm-up");
        }
        auto rows_pre = get_rows(c.k[0], WA, KVD);
        {   MuseKvSlot s;
            setup_slot(c, 0, WA, 1, "E1 staged batch", &s);
            put_rows(s.k_pack, 1, KVD, WA, 0, 0, TAG_A); put_rows(s.v_pack, 1, KVD, WA, 0, 1, TAG_A);
            c.poison("injected pre-publication fault: staging copy failed (fixture seam, same state as b_ck)");
            const Res r2 = try_slot(c, 0, WA + 1, 1, &s);      // even the NEXT position refuses
            const Res r3 = try_advance(c, 0, 1);               // and so does publishing what was already staged
            ok("E1 after a pre-publication fault every read AND the pending advance refuse, naming the cause and "
               "reset() as the only exit",
               !r2.ok() && strstr(r2.why(), muse_blk_gap_cache_poison) != nullptr && strstr(r2.why(), "injected pre-publication") &&
               !r3.ok() && strstr(r3.why(), muse_blk_gap_cache_poison) != nullptr,
               r2.ok() ? "slot accepted on a poisoned cache" : r2.msg);
            auto rows_post = get_rows(c.k[0], WA, KVD);
            ok("E1b the poisoned call sequence wrote nothing to the retained rows", rows_pre == rows_post, "rows moved");
            std::string w;
            const bool rew_refused = c.rewind(WA - 1, &w) == false && w.find("poisoned") != std::string::npos;
            ok("E1c a poisoned cache cannot be rewound - a rewind would read rows whose committed state is unknown",
               rew_refused, w);
            CK(hipDeviceSynchronize());
            c.reset(0);
            CK(hipDeviceSynchronize());
            auto after = get_rows(c.k[0], WA, KVD);
            MuseKvSlot s4;
            const bool fresh = !c.poisoned && all_zero(after) && try_slot(c, 0, 0, 1, &s4).ok();
            ok("E1d reset() clears rows, counts, reservations and poison together (and COMPLETES its zeroing "
               "before it does): the cache serves a NEW sequence only",
               fresh, "poisoned=" + std::to_string(c.poisoned));
        }
        {   // E2 mid-commit fault, shape 1 (before any enqueue): poison and throw with the count unmoved.
            MuseKvCache d; d.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT);
            for (int p = 0; p < 16; p += 5) {
                const int rows = p + 5 <= 16 ? 5 : 16 - p;
                MuseKvSlot s;
                setup_slot(d, 0, p, rows, "E2 warm-up", &s);
                put_rows(s.k_pack, rows, KVD, p, 0, 0, TAG_A); put_rows(s.v_pack, rows, KVD, p, 0, 1, TAG_A);
                setup_advance(d, 0, rows, "E2 warm-up");
            }
            MuseKvSlot s;
            setup_slot(d, 0, WA, 1, "E2 staged batch", &s);
            put_rows(s.k_pack, 1, KVD, WA, 0, 0, TAG_A); put_rows(s.v_pack, 1, KVD, WA, 0, 1, TAG_A);
            d.test_fault_commit = 1;
            const Res r = try_advance(d, 0, 1);
            ok("E2 a mid-commit fault (before enqueue) poisons and throws with the count unmoved",
               !r.ok() && strstr(r.why(), muse_blk_gap_cache_poison) != nullptr && d.filled[0] == WA && d.poisoned,
               r.ok() ? "advance succeeded despite the injected fault" : r.msg);
            d.test_fault_commit = 0;
            d.reset(0);
            MuseKvSlot s2;
            const bool e2b = try_slot(d, 0, 0, 1, &s2).ok();
            ok("E2b reset after a mid-commit fault restores a usable cache", e2b, "still poisoned");
        }
        {   // E7 mid-commit fault, shape 2 (r2 verdict point 2): the REAL partial commit - the K rows were
            // copied into the ring and the V copies failed. K lands, V does not, the count does NOT move, and
            // the ring's K/V halves are checked INDEPENDENTLY to prove the fault is exactly where it claims.
            MuseKvCache d; d.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT);
            for (int p = 0; p < 16; p += 5) {
                const int rows = p + 5 <= 16 ? 5 : 16 - p;
                MuseKvSlot s;
                setup_slot(d, 0, p, rows, "E7 warm-up", &s);
                put_rows(s.k_pack, rows, KVD, p, 0, 0, TAG_A); put_rows(s.v_pack, rows, KVD, p, 0, 1, TAG_A);
                setup_advance(d, 0, rows, "E7 warm-up");
            }
            MuseKvSlot s;
            setup_slot(d, 0, WA, 1, "E7 staged batch", &s);
            put_rows(s.k_pack, 1, KVD, WA, 0, 0, TAG_A); put_rows(s.v_pack, 1, KVD, WA, 0, 1, TAG_A);
            d.test_fault_commit = 2;
            const Res r = try_advance(d, 0, 1);
            CK(hipDeviceSynchronize());   // let the already-enqueued K copy land before reading
            auto ring_k = get_rows(d.k[0], 1, KVD);     // ring row WA % 16 == 0
            auto ring_v = get_rows(d.v[0], 1, KVD);
            const bool k_moved = bad_row(ring_k, 1, KVD, WA, 0, 0, TAG_A) < 0;      // K COMMITTED
            const bool v_stale = bad_row(ring_v, 1, KVD, 0, 0, 1, TAG_A) < 0;       // V still holds abs 0
            ok("E7 the real partial commit (K landed, V did not): poisoned, count unmoved, and the ring shows "
               "exactly that asymmetry when read back - K holds the new row, V still the old one",
               !r.ok() && d.poisoned && d.filled[0] == WA && k_moved && v_stale,
               std::string(r.ok() ? "advance succeeded; " : "") + (k_moved ? "" : "K did not land; ") +
               (v_stale ? "" : "V moved too"));
            std::string w;
            const bool rew_refused = d.rewind(WA - 1, &w) == false && w.find("poisoned") != std::string::npos;
            d.test_fault_commit = 0;
            d.reset(0);
            MuseKvSlot s2;
            const bool e7b = try_slot(d, 0, 0, 1, &s2).ok();
            ok("E7b a half-committed cache refuses rewind, and reset() zeroes the mismatch back to usable",
               rew_refused && e7b, w);
        }
        {   // E8 the pairing rules (r2 verdict point 2; r5 legal-sequence fix): one batch per layer; while a
            // staged batch is unsettled staging belongs to it - another layer cannot stage over it, the same
            // layer cannot re-enter it, and an advance with a row count slot() never handed out poisons instead
            // of publishing. r5: the warm-up uses legal 4-row batches (r4's 8-row batches violated ADMIT=5 and
            // armed NOTHING, so every later sub-claim tested fiction), asserts the [16,16] state BEFORE the
            // reservation, and each refusal keeps its OWN reason.
            std::vector<bool> two = {true, true};
            MuseKvCache d; d.init_bounded(2, SEQ, KVD, two, WA, ADMIT);
            for (int p = 0; p < 16; p += 4)
                for (int l = 0; l < 2; ++l) {
                    MuseKvSlot s;
                    setup_slot(d, l, p, 4, "E8 warm-up", &s);
                    put_rows(s.k_pack, 4, KVD, p, l, 0, TAG_A); put_rows(s.v_pack, 4, KVD, p, l, 1, TAG_A);
                    setup_advance(d, l, 4, "E8 warm-up");
                }
            const bool seeded16 = d.filled[0] == WA && d.filled[1] == WA;    // [16,16] REQUIRED pre-reservation
            MuseKvSlot a, b2;
            const Res got  = try_slot(d, 0, WA, 1, &a);       // layer 0 stages, staging reserved
            const Res cross = try_slot(d, 1, WA, 1, &b2);     // layer 1 must not stage over it
            const Res same = try_slot(d, 0, WA, 1, &a);       // layer 0 must not re-enter it
            const Res wrong = try_advance(d, 0, 3);           // rows the slot never handed out
            const bool poisoned = d.poisoned && d.filled[0] == WA;           // count UNMOVED
            std::string w;
            const Res later_slot = try_slot(d, 1, WA, 1, &b2);
            const bool later_rewind = d.rewind(WA - 1, &w) == false && w.find("poisoned") != std::string::npos;
            d.test_fault_commit = 0;
            d.reset(0);
            MuseKvSlot s2;
            const bool recovered = try_slot(d, 0, 0, 1, &s2).ok();
            ok("E8 pairing is enforced both ways: cross-layer staged slot refused naming the owner, same-layer "
               "re-entry refused, a row-count-mismatched advance poisons with the count unmoved, and only reset "
               "recovers",
               seeded16 && got.ok() &&
               !cross.ok() && strstr(cross.why(), "staging is reserved by block 0") != nullptr &&
               !same.ok() && strstr(same.why(), muse_blk_gap_cache_pair) != nullptr &&
               strstr(same.why(), "already has a batch in flight") != nullptr &&
               !wrong.ok() && strstr(wrong.why(), muse_blk_gap_cache_pair) != nullptr &&
               strstr(wrong.why(), "does not pair: in flight is 1") != nullptr && poisoned &&
               !later_slot.ok() && strstr(later_slot.why(), muse_blk_gap_cache_poison) != nullptr &&
               later_rewind && recovered,
               std::string("seed16=") + (seeded16 ? "y" : "N") + " got=" + (got.ok() ? "y" : got.msg) +
               " cross=" + (cross.ok() ? "ACCEPTED" : cross.msg) + " same=" + (same.ok() ? "ACCEPTED" : same.msg) +
               " wrong=" + (wrong.ok() ? "ACCEPTED" : wrong.msg) +
               " poisoned=" + (poisoned ? "y" : "N") +
               " later=" + (later_slot.ok() ? "ACCEPTED" : "refused") +
               " rew=" + (later_rewind ? "y" : "N") + " recovered=" + (recovered ? "y" : "N"));
        }
        {   // E3 a cancelled batch commits nothing - and fail-closed means it also BLOCKS its layer until reset:
            // the position is NOT silently re-claimable over a batch that may still be running. r5: the cancelled
            // slot is now ARMED through setup_slot first (r4 never armed it and the re-entry refusal then came
            // from the contiguity rule for the wrong reason), and the pairing refusal must name the in-flight batch.
            MuseKvCache d; d.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT);
            { MuseKvSlot s;
              setup_slot(d, 0, 0, 4, "E3 first batch", &s);
              put_rows(s.k_pack, 4, KVD, 0, 0, 0, TAG_A); put_rows(s.v_pack, 4, KVD, 0, 0, 1, TAG_A);
              setup_advance(d, 0, 4, "E3 first batch"); }
            { MuseKvSlot s; setup_slot(d, 0, 4, 3, "E3 batch to cancel", &s); }   // armed, then cancelled: never advanced
            std::string w;
            const bool refused_rw = d.rewind(2, &w) == false && w.find("in flight") != std::string::npos;
            MuseKvSlot again;
            const Res rr = try_slot(d, 0, 4, 3, &again);       // re-entry now REFUSES - naming the in-flight batch
            bool refused_cleanly = !rr.ok() && strstr(rr.why(), muse_blk_gap_cache_pair) != nullptr &&
                                   strstr(rr.why(), "already has a batch in flight") != nullptr &&
                                   d.filled[0] == 4 && !d.poisoned;   // a refusal is not a poison: no device fault
            d.reset(0);
            MuseKvSlot s2;
            const bool e3recover = try_slot(d, 0, 0, 1, &s2).ok();
            ok("E3 a cancelled batch commits nothing, blocks its layer (pairing) and refuses rewinds, but a "
               "plain refusal is NOT a poison: without any device fault reset() recovers it cleanly",
               refused_rw && refused_cleanly && e3recover, w);
        }
        {   // E6 the cross-layer ambiguity (R02 r3 NC-4): a two-layer pass that died between layer 0's advance
            // and layer 1's. Uniform-pbase retries refuse; the cache serves only reset(). r5: legal 4-row seeds
            // with the [8,8] and [12,8] states ASSERTED at each stage (r4's 8-row batches armed nothing, so
            // filled stayed [0,0] and the rewind refused at the range, not the interrupted pass).
            MuseKvCache d; d.init_bounded(2, SEQ, KVD, std::vector<bool>{true, true}, WA, ADMIT);
            for (int p = 0; p < 8; p += 4)
                for (int l = 0; l < 2; ++l) {
                    MuseKvSlot s;
                    setup_slot(d, l, p, 4, "E6 seed", &s);
                    put_rows(s.k_pack, 4, KVD, p, l, 0, TAG_A); put_rows(s.v_pack, 4, KVD, p, l, 1, TAG_A);
                    setup_advance(d, l, 4, "E6 seed");
                }
            if (!(d.filled[0] == 8 && d.filled[1] == 8)) { printf("SETUP-ABORT E6: seeds gave [%d,%d], expected [8,8]\n",
                                                                  d.filled[0], d.filled[1]); fflush(stdout); return 3; }
            { MuseKvSlot s;                                                    // pass 2: layer 0 commits...
              setup_slot(d, 0, 8, 4, "E6 layer-0 pass-2", &s);
              put_rows(s.k_pack, 4, KVD, 8, 0, 0, TAG_A); put_rows(s.v_pack, 4, KVD, 8, 0, 1, TAG_A);
              setup_advance(d, 0, 4, "E6 layer-0 pass-2"); }                   // ...then the pass dies before layer 1
            if (!(d.filled[0] == 12 && d.filled[1] == 8)) { printf("SETUP-ABORT E6: pass 2 gave [%d,%d], expected [12,8]\n",
                                                                   d.filled[0], d.filled[1]); fflush(stdout); return 3; }
            MuseKvSlot s;
            const Res retry = try_slot(d, 0, 8, 4, &s);       // uniform retry at pbase 8: the row-count gap refuses
            const bool gap_named = !retry.ok() && strstr(retry.why(), muse_blk_gap_cache_rows) != nullptr &&
                                   strstr(retry.why(), "holds 12 rows and this batch reads 8") != nullptr;
            std::string w;
            const bool rew_refused = d.rewind(8, &w) == false && w.find("different positions") != std::string::npos;
            ok("E6 a cross-layer partial write is never silently accepted: the retry refuses with the row-count gap "
               "and the rewind refuses naming the interrupted pass - only reset() serves",
               gap_named && rew_refused,
               std::string(retry.ok() ? "retry accepted; " : retry.msg + "; ") + "rewind: " + w);
            d.reset(0);
            CK(hipDeviceSynchronize());
            auto e6_head = get_rows(d.k[0], 1, KVD);
            auto e6_tail = get_rows(d.k[1] + (size_t) (WA - 1) * KVD, 1, KVD);
            MuseKvSlot s2;
            const bool e6b = all_zero(e6_head) && all_zero(e6_tail) && try_slot(d, 0, 0, 1, &s2).ok();
            ok("E6b reset clears the ambiguous state completely - sampled ring rows are zero again and pbase 0 "
               "is accepted", e6b, "rows not zero or slot refused");
        }
    }

    {   // G2 uneven multi-wrap walk on the 4-layer mix: uneven chunks so no wrap can hide behind a lucky step
        // size, every batch verified per query on every layer, pack-before-verify, ring read back independently
        // after every commit. The file's 39+13 pattern in miniature.
        std::vector<int> pbase(NL, 0);
        const int cyc[4] = {1, 5, 3, 4};
        int ci = 0;
        bool ring_ok = true; std::string first_bad; long long batches = 0;
        for (int step_i = 0;; ++step_i) {
            const int rows = cyc[(size_t) (ci++) & 3];
            for (int l = 0; l < NL; ++l) {
                if (pbase[l] + rows > SEQ) continue;
                MuseKvSlot sl;
                setup_slot(kv, l, pbase[l], rows, "G2 walk", &sl);      // any refusal aborts: nothing is skipped
                put_rows(sl.k_pack, rows, KVD, pbase[l], l, 0, TAG_A);
                put_rows(sl.v_pack, rows, KVD, pbase[l], l, 1, TAG_A);
                const long long first = swa[(size_t) l] ? (pbase[l] - (WA - 1) > 0 ? pbase[l] - (WA - 1) : 0) : 0;
                const int vis = (int) (pbase[l] + rows - first);
                Verify vr = verify_batch(get_rows(sl.k_read, vis, KVD), get_rows(sl.v_read, vis, KVD), KVD, l, TAG_A,
                                         WA, pbase[l], rows, sl, swa[(size_t) l]);
                if (!vr.pass) { first_bad = "layer " + std::to_string(l) + " pbase " +
                                            std::to_string(pbase[l]) + ": " + vr.why; break; }
                setup_advance(kv, l, rows, "G2 walk");
                // Independent retained-state check: the rows just committed must be readable from the layer's
                // OWN storage at their physical rows, not just through the buffer attention was handed.
                if (swa[(size_t) l] && pbase[l] + rows > WA) {
                    for (int rr = 0; rr < rows && ring_ok; ++rr) {
                        const long long abs_p = pbase[l] + rr;
                        const int phys = (int) (abs_p % WA);
                        auto one_k = get_rows(kv.k[(size_t) l] + (size_t) phys * KVD, 1, KVD);
                        auto one_v = get_rows(kv.v[(size_t) l] + (size_t) phys * KVD, 1, KVD);
                        if (bad_row(one_k, 1, KVD, abs_p, l, 0, TAG_A) >= 0 ||
                            bad_row(one_v, 1, KVD, abs_p, l, 1, TAG_A) >= 0) {
                            ring_ok = false;
                            first_bad = "ring check layer " + std::to_string(l) + " abs " + std::to_string(abs_p) +
                                        " phys " + std::to_string(phys);
                        }
                    }
                }
                pbase[l] += rows; ++batches;
            }
            if (!ring_ok || !first_bad.empty()) break;
            if (step_i > SEQ * 4) { first_bad = "loop guard"; break; }
            bool done = true;
            for (int l = 0; l < NL; ++l) if (pbase[l] + rows <= SEQ) done = false;
            if (done) break;
        }
        ok("G2 every batch of a 200-position uneven walk is per-query correct on all four layers across 12+ ring "
           "lapses (windowed and full-attention, K and V, distinct tag domains)",
           first_bad.empty() && batches > 100, first_bad + " batches=" + std::to_string(batches));
        ok("G2c every committed batch is independently present in its layer's own ring rows (K and V)",
           ring_ok, first_bad);
        ok("G2b staging peaks reached the admitted maximum and the usage note reports them",
           kv.stage_batch_peak == 5 && kv.stage_rows_peak > 0 &&
           kv.usage_note(SEQ).find("peak-batch-5") != std::string::npos &&
           kv.usage_note(SEQ).find("peak-span-" + std::to_string(kv.stage_rows_peak)) != std::string::npos,
           "batch=" + std::to_string(kv.stage_batch_peak) + " span=" + std::to_string(kv.stage_rows_peak));
        {   // G3 reset mid-poison-free: rows zeroed at ring head and tail, counts rewound, pbase 0 accepted,
            // a stale pbase refused.
            CK(hipDeviceSynchronize());
            kv.reset(0);
            CK(hipDeviceSynchronize());
            auto head = get_rows(kv.k[0], 1, KVD);
            auto tail = get_rows(kv.k[2] + (size_t) (WA - 1) * KVD, 1, KVD);
            MuseKvSlot s;
            const bool acc0 = try_slot(kv, 0, 0, 1, &s).ok();
            if (acc0) { put_rows(s.k_pack, 1, KVD, 0, 0, 0, TAG_A); setup_advance(kv, 0, 1, "G3 post-reset row"); }
            const Res r = try_slot(kv, 0, 5, 1, &s);            // stale pbase: the contiguity gap refuses
            const bool gap_named = !r.ok() && strstr(r.why(), muse_blk_gap_cache_rows) != nullptr &&
                                   strstr(r.why(), "holds 1 rows and this batch reads 5") != nullptr;
            ok("G3 reset zeroes every sampled row, rewinds every count, and the cache then accepts pbase 0 only",
               all_zero(head) && all_zero(tail) && acc0 && gap_named,
               r.ok() ? "pbase 5 accepted after reset" : r.msg);
        }
    }

    {   // H1 the control route is the control: no bounded state, empty notes, pbase_attn == pbase, and rewind is
        // simply not part of its contract. This runs LAST so it also proves every poison above stayed local.
        // r5: the baseline contiguity contract (pristine muse_block.hip:238: slot demands pbase == filled) binds
        // the control route too, so H1 SEEDS seven real rows (one legal control batch, K and V packed) before
        // asking for pbase 7 - r4 asked cold on filled=0 and proved only the contract it violated.
        MuseKvCache ctl; ctl.init(2, 50, KVD);
        { MuseKvSlot seed;
          setup_slot(ctl, 1, 0, 7, "H1 seed rows 0..6", &seed);
          put_rows(seed.k_pack, 7, KVD, 0, 1, 0, TAG_A); put_rows(seed.v_pack, 7, KVD, 0, 1, 1, TAG_A);
          setup_advance(ctl, 1, 7, "H1 seed rows 0..6"); }
        MuseKvSlot sl;
        const Res r = try_slot(ctl, 1, 7, 2, &sl);              // seeded: filled[1] == 7, so this MUST be accepted
        std::string w;
        const bool ctl_rewind = ctl.rewind(5, &w) == false && w.find("control") != std::string::npos;
        ok("H1 control cache: no bounded state, empty accounting notes, pbase_attn == pbase, buffer geometry "
           "unchanged, and rewind refuses as not part of its contract",
           r.ok() && !ctl.bounded && ctl.bytes_note().empty() && ctl.usage_note(9).empty() && sl.pbase_attn == 7 &&
           sl.k_read == ctl.k[1] && sl.k_pack == ctl.k[1] + 7 * KVD && ctl_rewind,
           r.ok() ? (ctl.bounded ? "bounded" : "geometry") : r.msg);
    }

    printf("g9-kvtest: %d checks, %d failures\n", checks, fails);
    fflush(stdout);
    return fails ? 1 : 0;
}
