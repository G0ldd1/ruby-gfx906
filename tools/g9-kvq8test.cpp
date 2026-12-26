// g9-kvq8test - BL-116 quantized (`q8_0`) retained KV regression: selection, admission arithmetic, pack/read bytes,
// plane protection, row identity and rewind legality (no model; needs a card for hipMalloc, no weights).
//
// What this is: executable expectations against the REAL runtime surface - `MuseKvPlanes`, `muse_kv_planes_parse`,
// `muse_kv_planes_supported`, `muse_kv_plane_row_bytes`, `muse_bounded_need` (muse_diag.h/.hip) and
// `MuseKvCache::init_bounded` / `slot` / `pack_planes` / `decode_planes` / `advance` / `reset` / `rewind`
// (muse_block.h/.hip).
//
// What it compares against, which is the point of the file: the runtime's quantized bytes are checked against the
// ACCEPTED BL-116 codec, vendored unedited into src/models/muse-glimmer/kvq8/ (muse_kv_q8.h
// b4a40c19e306951b4e58dcb94feebb6035c83ac6328c07a29ceb36f1304d39b4, muse_kv_q8_hip.h
// 29b38538e405e1da2ce4d8c86fe97ad0e569fa20cd413f7c20155cf08954d6a6). Every quantized expectation below is produced by
// calling that header's OWN host functions - `pack_kv_row`, `unpack_q8_plane_row`, `q8_row_bytes`, `f16_row_bytes` -
// on the SAME source rows, into a host buffer with the SAME row depth as the device plane it is compared against, so
// every scale offset the accepted header computes is the offset the runtime had to use. A match is the runtime and the
// accepted codec agreeing on codes bytes, scale bytes and scale placement; a mismatch is a named failure. Nothing here
// re-derives the codec's arithmetic, and no check claims a match this file did not compute.
//
// Case IDs (the acceptance IDs they serve are listed in the BL-116 handoff):
//   S1-S7   selection: unset is f16/f16; only the accepted spellings parse; near-misses and one-sided asks refuse with
//           the text that caused them and leave the caller's value untouched; q8_0 K with f16 V refuses BY NAME (the
//           accepted codec's KvMode has no such mode); a width that is not whole 32-value blocks refuses; nothing
//           falls back to f16, and the cache refuses an unlayable plane too, before allocating. S7 is the vocabulary
//           the server's startup checks rest on: an empty, blank, mis-cased, half-written or unknown word is a refusal
//           and not a default, the reverse pairing is refused as a PAIRING, and the legacy lone `f16` word still means
//           f16/f16.
//   B1-B3   arithmetic: per-plane row bytes equal the accepted codec's `q8_row_bytes`/`f16_row_bytes`; the bounded
//           estimator splits retained and staging per plane and still lands on the accepted f16/f16 totals; the read
//           scratch is charged only for a quantized plane, only once (not per layer), at the depth the cache then
//           allocates, and the pack validation word is stated as its own term; a long projection ask is PRICED and
//           stopped by the request gate rather than by arithmetic, the gate is pinned at the 4096-key ceiling, and only
//           a genuinely int64-overflowing geometry refuses in the checked chain, whose projection doubling is itself a
//           checked step.
//   P1-P8   pack/read bytes vs the accepted codec: q8/q8 including a batch that WRAPS the ring (codes and scales move
//           together, at the ring's scale base); f16 K + q8 V in one cache; a zero row, signed extrema, a scale that
//           would be inf; invalid non-finite input; a rejected batch leaves BOTH planes byte-identical and poisons
//           until reset; an injected partial pair (K landed, V did not) poisons without publishing; over-admission is
//           refused by name. P7/P8 are the two caches the typed pack entry point does NOT serve - an f16/f16 bounded
//           cache and a full-history control cache - each refused by name, with the f16 cache then written, read and
//           published by its own production route and byte-compared against the accepted f16 conversion.
//   R1-R4   row identity: every slot/advance decision, refusal reason and read extent is IDENTICAL between an f16 walk
//           (written by the accepted block's own f16 route) and a quantized walk of one geometry (10 batches x 3
//           layers through wraps, straddles and one-past), and a step counts only once both caches' own row counts
//           confirm it; the retained floor decides rewinds the same way for both; the cache's bytes do not grow across
//           the walk (no hidden full-length f16 copy); one cache's poison does not cross into another, and reset
//           zeroes codes AND scales.
//   G1-G7   the same rules at the file's OWN geometry (2048-row window, 512-row admission, 4096 bound, 256-wide
//           planes), with every expectation built from the runtime's published row-identity rules instead of a
//           hand-written map: realized geometry and byte plan against independent literals, and the estimator agreeing
//           with the cache; whole-plane byte maps after one batch, one ring lap and two ring laps; the staged straddle
//           one position past the lap (ring untouched until the commit); rewind's retained floor at 2048 and the
//           fully-wrapped read at pbase 4095 that pulls its visible prefix from ring rows 0..2046 without wrapping;
//           bound and admission refusals naming 4096 and 512; the shared staging buffer refusing a second layer's
//           staged batch and clearing the reservation on advance(); and a non-representable row in K, in V or in both
//           stopping BOTH planes with nothing written, the reject flag set, poison, and reset() as the only exit.
#include "muse_block.h"
#include "kvq8/muse_kv_q8.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

static bool named(const std::string & m, const char * w) { return m.find(w) != std::string::npos; }

// An OWNED per-call result (the g9-kvtest r5 rule: one shared message buffer made a printed line quote the LAST
// refusal instead of the captured one). Empty msg = the call succeeded.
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
static Res try_pack(MuseKvCache & kv, const MuseKvSlot & sl, const float * k, const float * v, int rows) {
    float * dk = nullptr, * dv = nullptr;
    const size_t n = (rows > 0 && kv.kv_dim > 0) ? (size_t) rows * (size_t) kv.kv_dim * sizeof(float) : 0;
    auto cleanup = [&]() {
        if (dk) (void) hipFree(dk);
        if (dv) (void) hipFree(dv);
    };
    try {
        if (n > 0 && k && v) {
            if (hipMalloc(&dk, n) != hipSuccess || hipMalloc(&dv, n) != hipSuccess) {
                cleanup();
                return Res{"g9-kvq8test: hipMalloc for pack_planes inputs failed"};
            }
            if (hipMemcpy(dk, k, n, hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(dv, v, n, hipMemcpyHostToDevice) != hipSuccess) {
                cleanup();
                return Res{"g9-kvq8test: hipMemcpyHostToDevice for pack_planes inputs failed"};
            }
        }
        kv.pack_planes(sl, dk ? dk : k, dv ? dv : v, rows, 0);
        cleanup();
        return Res();
    } catch (const std::exception & e) {
        cleanup();
        return Res{e.what()};
    }
}
static Res try_decode(MuseKvCache & kv, const MuseKvSlot & sl, __half ** k_out, __half ** v_out) {
    try { kv.decode_planes(sl, 0, k_out, v_out); return Res(); }
    catch (const std::exception & e) { return Res{e.what()}; }
}
// Prerequisite calls: an unexpected refusal makes every state a check derives fiction, so the run ABORTS with what was
// refused. exit(3) is neither 0 (all passed) nor 1 (a check failed): it is visible.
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
static void setup_pack(MuseKvCache & kv, const MuseKvSlot & sl, const float * k, const float * v, int rows,
                       const char * where) {
    const Res r = try_pack(kv, sl, k, v, rows);
    if (!r.ok()) { printf("SETUP-ABORT %s: pack_planes(rows %d) unexpectedly refused: %s\n",
                          where, rows, r.why()); fflush(stdout); exit(3); }
}
static void setup_decode(MuseKvCache & kv, const MuseKvSlot & sl, __half ** k_out, __half ** v_out, const char * where) {
    const Res r = try_decode(kv, sl, k_out, v_out);
    if (!r.ok()) { printf("SETUP-ABORT %s: decode_planes refused: %s\n", where, r.why()); fflush(stdout); exit(3); }
}

// ---- the accepted f16 write route, for a cache with no quantized plane ---------------------------------------
// Production writes an f16 batch with the block's own `k_b_kv_pack` launch into the addresses the slot hands back, and
// never calls `pack_planes` - that entry point owns the quantized route's per-batch validation word, which an f16 cache
// does not have (r1 finding 1: the fixture used it as the f16 write route, so it was testing a path production does not
// take and reaching a word the cache never allocated). Here the accepted conversion is done on the host with the
// accepted header's OWN f32->f16 contract and the halves are placed at the slot's pack addresses: same addresses, same
// bytes, no scratch and no flag involved. A null pack address means this cache has no f16 plane to write, which is a
// broken setup rather than a result.
static Res try_f16_write(MuseKvCache & kv, const MuseKvSlot & sl, const float * k, const float * v, int rows) {
    if (!sl.k_pack || !sl.v_pack)
        return Res{"the slot handed no f16 pack address, so this cache has no f16 plane to write"};
    const size_t n = (size_t) rows * (size_t) kv.kv_dim;
    std::vector<uint16_t> kh(n), vh(n);
    for (size_t i = 0; i < n; ++i) { kh[i] = musekv::f32_to_half_bits(k[i]); vh[i] = musekv::f32_to_half_bits(v[i]); }
    hipError_t e = hipMemcpy(sl.k_pack, kh.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice);
    if (e == hipSuccess) e = hipMemcpy(sl.v_pack, vh.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice);
    if (e != hipSuccess) return Res{std::string("the f16 route's write failed: ") + hipGetErrorString(e)};
    return Res{};
}
static void setup_f16_write(MuseKvCache & kv, const MuseKvSlot & sl, const float * k, const float * v, int rows,
                           const char * where) {
    const Res r = try_f16_write(kv, sl, k, v, rows);
    if (!r.ok()) { printf("SETUP-ABORT %s: the accepted f16 write route failed: %s\n", where, r.why());
                   fflush(stdout); exit(3); }
}

// ---- source rows ---------------------------------------------------------------------------------------------
// Values are exact binary fractions (an integer over 8), so the ONLY thing that can make a quantized byte differ from
// the accepted codec's byte is the codec path itself - never a decimal that could not reach f32. The block maxima move
// with position, so the scales under comparison differ per block and per row, and both signs and zeros appear: a
// one-signed or never-zero pattern would hide a sign-bit or zero-scale mistake.
static float src_at(long long pos, int, int is_v, int d) {
    const long long t = (pos * 7 + d * 3 + is_v * 11) % 129;   // -8 .. +8 in eighths, with repeats and zeros
    return (float)(t - 64) / 8.0f;
}
// Which value table the accepted-codec expectation builders and `src_rows` below read their rows from, so one set of
// expectation builders (and therefore one codec call path) serves every geometry instead of a second copy of the
// mapping rules that could drift from the first. The miniature blocks keep `src_at` (its layer argument is unused).
// The real-geometry block needs row IDENTITY, and r3 verdict 3 is why: the r2 table hashed position into the value
// lane by lane, and it mapped positions 1 and 76 to the SAME row for every lane (7*(76-1) + 3*(28-31) = 516 = 4*129),
// so a comparison that swapped those two rows could not fail. The table below stops hashing identity into the values
// and TAGS them instead. Every value it produces is an integer in [-127, 127]; lane d%32 == 0 of every 32-value block
// carries 127, so each block's amax is exactly 127, the accepted codec's scale is half(127/127) = half(1.0) exactly,
// its code is roundf(v/1.0) = v exactly, and every tag survives a real q8_0 encode-decode - and an f16 plane -
// bit-exactly, because every value is a small integer. Lanes: d%32 == 1 carries pos%100, == 2 carries (pos/100)%100,
// == 3 the layer, == 4 the plane (K 0, V 1). For every position any block here reaches (< 10000) the pair (pos%100,
// pos/100) recovers pos, so no two absolute positions share a row, and rows of different layers or different planes
// always differ; the remaining 27 lanes carry a deterministic per-(pos, layer, plane, lane) filler, so a row copied
// from anywhere else differs in dozens of lanes, not four.
static float gsrc_at(long long pos, int layer, int is_v, int d) {
    const int lane = d & 31;
    if (lane == 0) return 127.0f;                                       // the block anchor that pins the scale to 1.0
    if (lane == 1) return (float)(pos % 100LL);
    if (lane == 2) return (float)((pos / 100LL) % 100LL);
    if (lane == 3) return (float)layer;
    if (lane == 4) return (float)is_v;
    return (float)((pos * 7 + lane * 23 + layer * 13 + is_v * 53) % 201LL - 100LL);
}
static float (*g_src)(long long, int, int, int) = &src_at;   // (pos, layer, is_v, d): the layer a row was written for
static std::vector<float> src_rows(int rows, int kvd, long long first_pos, int layer, int is_v) {
    std::vector<float> f((size_t) rows * kvd);
    for (int r = 0; r < rows; ++r)
        for (int d = 0; d < kvd; ++d) f[(size_t) r * kvd + d] = g_src(first_pos + r, layer, is_v, d);
    return f;
}
static bool all_byte_zero(const std::vector<uint8_t> & b) {
    for (uint8_t x : b) if (x != 0) return false;
    return true;
}
static std::vector<uint8_t> device_bytes(void * base, size_t n) {
    std::vector<uint8_t> h(n);
    CK(hipMemcpy(h.data(), base, n, hipMemcpyDeviceToHost));
    return h;
}

// Which of the accepted codec's two-plane modes quantizes which plane: `q8_0` both, `f16-q8_0` only V, `f16` neither.
// The runtime refuses the fourth pairing, so these are the only three that can appear here.
static bool accepted_is_q8(musekv::KvMode mode, bool is_v) {
    if (mode == musekv::KvMode::Q8Both) return true;
    return is_v && mode == musekv::KvMode::F16KQ8V;
}
// The accepted codec's own host pack of explicit source rows into buffers with the SAME row depth as the device
// planes, so `q8_scale_offset(rows, row, kv_dim)` - which depends on the PLANE's depth, not the batch - is computed by
// the accepted header at the depth the runtime had to use. `depth` is therefore the ring's depth or the staging
// buffer's depth, never the batch size. K and V get their OWN buffers sized to their OWN row cost: the accepted
// `pack_kv_row` writes the two planes to two bases, and in the asymmetric mode those bases are different sizes.
static std::vector<uint8_t> accepted_explicit(musekv::KvMode mode, bool is_v, const std::vector<float> & k,
                                              const std::vector<float> & v, const std::vector<long long> & dst,
                                              long long depth, int kvd) {
    const size_t k_b = accepted_is_q8(mode, false) ? musekv::q8_row_bytes(kvd) : musekv::f16_row_bytes(kvd);
    const size_t v_b = accepted_is_q8(mode, true) ? musekv::q8_row_bytes(kvd) : musekv::f16_row_bytes(kvd);
    std::vector<uint8_t> kp((size_t) depth * k_b, 0), vp((size_t) depth * v_b, 0);
    for (int i = 0; i < (int) dst.size(); ++i)   // a row nobody packed stays zero, which is what the cache's zero-fill
        musekv::pack_kv_row(mode, k.data() + (size_t) i * kvd, v.data() + (size_t) i * kvd, kp.data(), vp.data(),
                            depth, dst[(size_t) i], kvd);   // and a zero pack both give
    return is_v ? vp : kp;
}
// The accepted codec's bytes for a whole plane whose row r holds absolute position `pos_of_row[r]` (-1 = a row nobody
// wrote, which the runtime zero-filled and which a pack of zeros reproduces exactly: zero codes on a zero scale). The
// plane's DEPTH is `pos_of_row.size()`, so every scale offset is the accepted header's own answer for that depth - the
// quantity the runtime's addressing has to get right for the ring, the full-history class and staging alike. A refused
// row turns the whole expectation to 0xa5, so an accepted/refresh disagreement is loud, not silent.
static std::vector<uint8_t> accepted_rows(musekv::KvMode mode, bool is_v, const std::vector<long long> & pos_of_row,
                                          int layer, int kvd) {
    const size_t k_b = accepted_is_q8(mode, false) ? musekv::q8_row_bytes(kvd) : musekv::f16_row_bytes(kvd);
    const size_t v_b = accepted_is_q8(mode, true) ? musekv::q8_row_bytes(kvd) : musekv::f16_row_bytes(kvd);
    const long long rows = (long long) pos_of_row.size();
    std::vector<uint8_t> kp((size_t) rows * k_b, 0), vp((size_t) rows * v_b, 0);
    std::vector<float> k((size_t) kvd, 0.0f), v((size_t) kvd, 0.0f);
    for (long long r = 0; r < rows; ++r) {
        if (pos_of_row[(size_t) r] >= 0)
            for (int d = 0; d < kvd; ++d) {
                k[(size_t) d] = g_src(pos_of_row[(size_t) r], layer, 0, d);
                v[(size_t) d] = g_src(pos_of_row[(size_t) r], layer, 1, d);
            }
        else {
            std::fill(k.begin(), k.end(), 0.0f);
            std::fill(v.begin(), v.end(), 0.0f);
        }
        if (!musekv::pack_kv_row(mode, k.data(), v.data(), kp.data(), vp.data(), rows, r, kvd)) {
            kp.assign(kp.size(), 0xa5);
            vp.assign(vp.size(), 0xa5);
            break;
        }
    }
    return is_v ? vp : kp;
}

// Compare a plane's codes region and its scale region as two facts. A plane whose codes match and whose scales do not
// is the exact "fresh code against a stale scale" failure, and one whole-plane comparison would bury it in a single FAIL.
static void cmp_plane(const char * what, const std::vector<uint8_t> & got, const std::vector<uint8_t> & want,
                      long long plane_rows, int kvd) {
    const size_t codes_b = (size_t) plane_rows * (size_t) kvd;
    const bool size_ok = got.size() == want.size() && codes_b <= got.size();
    const bool codes_eq = size_ok && std::equal(got.begin(), got.begin() + (long long) codes_b, want.begin());
    const bool scales_eq = size_ok && std::equal(got.begin() + (long long) codes_b, got.end(),
                                                 want.begin() + (long long) codes_b);
    std::string why;
    if (!size_ok) why = "plane size " + std::to_string(got.size()) + " vs " + std::to_string(want.size());
    else if (!codes_eq) why = "codes differ within the first " + std::to_string(codes_b) + " bytes";
    else if (!scales_eq) why = "scales differ from offset " + std::to_string(codes_b);
    ok(what, codes_eq && scales_eq, why);
}

// The EXPECTED decoded f16 for the rows whose ABSOLUTE positions are pos_of_row[0..n) - the ONLY source of truth the
// r3 verdict 4 accepts. r2's helper unpacked the very plane it was checking, so bytes that were internally consistent
// but addressed the wrong rows passed; this one rebuilds each row from its absolute position instead: the tag table's
// values for that position go through the accepted header's OWN host encode (`pack_kv_row` into a private n-row
// plane) and its OWN host decode (`unpack_q8_plane_row`; an f16 plane's row is the accepted f32->f16 contract of the
// source value). The bytes under test are never an input here. The private plane's depth is chosen HERE, not the
// runtime plane's, because a row's decoded VALUE depends only on its own codes and scale - which buffer and which
// row the bytes live in is a separate fact, and it is tested by `cmp_plane`/`accepted_rows` at the runtime depth.
// A row the map marks -1 has zero source values, encodes to all-zero bytes and decodes to exactly zero - so every row
// of the span is checked, none skipped.
static std::vector<uint16_t> expected_decode(musekv::KvMode mode, bool is_v,
                                             const std::vector<long long> & pos_of_row, int layer, int n, int kvd) {
    std::vector<uint16_t> want((size_t) n * kvd);
    if (!accepted_is_q8(mode, is_v)) {   // an f16 plane's row is the half of the source value, nothing else
        for (int r = 0; r < n; ++r)
            for (int d = 0; d < kvd; ++d) {
                const long long p = pos_of_row[(size_t) r];
                want[(size_t) r * kvd + d] =
                    musekv::f32_to_half_bits(p >= 0 ? g_src(p, layer, is_v ? 1 : 0, d) : 0.0f);
            }
        return want;
    }
    const size_t rb = musekv::q8_row_bytes(kvd);
    std::vector<uint8_t> kp((size_t) n * rb, 0), vp((size_t) n * rb, 0);
    std::vector<float> kf((size_t) kvd, 0.0f), vf((size_t) kvd, 0.0f), out((size_t) kvd, 0.0f);
    for (int r = 0; r < n; ++r) {
        const long long p = pos_of_row[(size_t) r];
        if (p >= 0)
            for (int d = 0; d < kvd; ++d) {
                kf[(size_t) d] = g_src(p, layer, 0, d);
                vf[(size_t) d] = g_src(p, layer, 1, d);
            }
        else {
            std::fill(kf.begin(), kf.end(), 0.0f);
            std::fill(vf.begin(), vf.end(), 0.0f);
        }
        musekv::pack_kv_row(musekv::KvMode::Q8Both, kf.data(), vf.data(), kp.data(), vp.data(), n, r, kvd);
        musekv::unpack_q8_plane_row(is_v ? vp.data() : kp.data(), n, r, kvd, out.data());
        for (int d = 0; d < kvd; ++d) want[(size_t) r * kvd + d] = musekv::f32_to_half_bits(out[d]);
    }
    return want;
}
// Compare the f16 rows decode_planes returned against `expected_decode`'s own rebuild. Returns the first row that
// differs, -1 when every row matches.
static inline uint16_t half_bits(__half h) { uint16_t b = 0; std::memcpy(&b, &h, sizeof(b)); return b; }
static int decoded_rows_match(const std::vector<__half> & got, musekv::KvMode mode, bool is_v,
                              const std::vector<long long> & pos_of_row, int layer, int n, int kvd) {
    const std::vector<uint16_t> want = expected_decode(mode, is_v, pos_of_row, layer, n, kvd);
    for (int r = 0; r < n; ++r)
        for (int d = 0; d < kvd; ++d)
            if (half_bits(got[(size_t) r * kvd + d]) != want[(size_t) r * kvd + d]) return r;
    return -1;
}

// ---- where each row of each buffer lives, from slot()'s and advance()'s own rules -----------------------------
// These three builders are the fixture's ONLY statement of the row identities, and each one restates a rule that
// exists in the runtime: the ring's "latest position congruent to r", the full-history class's "row r is position r",
// and staging's "the visible prefix, then this batch". They take the window and the depth as arguments, so the same
// rule is checkable at a miniature geometry and at the file's real 2048-row window. A row no batch ever reached stays
// the cache's zero fill, which the accepted codec reproduces exactly, so an unwritten row is asserted, not skipped.
static std::vector<long long> map_ring(long long depth, long long rows_committed) {
    std::vector<long long> m((size_t) depth, -1);
    for (long long r = 0; r < depth; ++r)
        if (rows_committed - 1 >= r) m[(size_t) r] = r + depth * ((rows_committed - 1 - r) / depth);
    return m;
}
static std::vector<long long> map_full(long long depth, long long rows_committed) {
    std::vector<long long> m((size_t) depth, -1);
    for (long long r = 0; r < depth && r < rows_committed; ++r) m[(size_t) r] = r;
    return m;
}
// `prefix_vis = min(pbase, window_rows - 1)` is the runtime's own expression (muse_block.hip:732), so the map follows
// the code and not a remembered offset. r1 derived the P1 staging map from `ws_rows - admit_rows`, which equals the
// prefix depth only once the prefix is FULL; at pbase 12 of a 16-row ring the prefix is 12 rows, so that map priced
// the wrong absolute positions for rows the batch did write (self-found while correcting the r1 verdict's items).
static std::vector<long long> map_staging(long long depth, int pbase, int rows, int window_rows) {
    std::vector<long long> m((size_t) depth, -1);
    const long long prefix = pbase < window_rows - 1 ? pbase : window_rows - 1;
    for (long long r = 0; r < depth && r < prefix + rows; ++r) m[(size_t) r] = (long long) pbase - prefix + r;
    return m;
}
static long long first_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) return (long long) i;
    return a.size() == b.size() ? -1 : (long long) n;
}

static MuseConfig file_cfg() {   // the accepted g9-cptest file shape: 39 windowed + 13 full, window 2048, kvd 256
    MuseConfig c;
    c.n_layer = 52; c.n_embd = 4096; c.n_ff = 12288; c.n_vocab = 65536; c.n_ctx_train = 32768;
    c.n_head = 32; c.n_head_kv = 2; c.head_dim = 128;
    c.is_swa.assign(52, false);
    for (int l = 0; l < 52; l += 4)
        for (int j = 0; j < 3 && l + j < 52; ++j) c.is_swa[l + j] = true;
    c.n_swa = 2048;
    return c;
}
static std::string gate(const MuseConfig & c, int T, int steps, int cap) {
    std::vector<int32_t> prompt((size_t) T, 1);
    try { muse_check_prompt(c, prompt, steps, cap); }
    catch (const std::exception & e) { return e.what(); }
    return "";
}

int main() {
    // Q geometry. KVD must be a multiple of 32 for a q8_0 plane to exist at all, so the miniature file width is 64:
    // two 32-value blocks per row, 64 codes + 4 scale bytes = 68 B/row against f16's 128 B/row.
    const int WA = 16, ADMIT = 5, SEQ = 200, KVD = 64;
    std::vector<bool> swa = {true, false, true, true};   // 3 windowed + 1 full-attention, the file's mix in miniature
    const int NL = (int) swa.size();
    const long long Q8_ROW = KVD + (KVD / 32) * 2, F16_ROW = (long long) KVD * 2;
    const MuseKvPlanes QQ{MuseKvKind::q8_0, MuseKvKind::q8_0}, FQ{MuseKvKind::f16, MuseKvKind::q8_0};
    printf("g9-kvq8test: BL-116 quantized KV runtime, geometry ring %d admit %d bound %d kvd %d (q8_0 row %lld B, "
           "f16 row %lld B)\n", WA, ADMIT, SEQ, KVD, Q8_ROW, F16_ROW);

    // ---- S: the selection surface ----------------------------------------------------------------------------
    {   // S1: unset is f16/f16 and nothing about it is quantized - the state every accepted route runs in.
        const MuseKvPlanes d;
        ok("S1 an unset selection is f16/f16, reports no quantized plane, and names itself f16 (every BL-115 route is "
           "this state)",
           d.k == MuseKvKind::f16 && d.v == MuseKvKind::f16 && !d.quantized() &&
               std::strcmp(muse_kv_kind_name(d.k), "f16") == 0, "it reports a quantized plane");
    }
    {   // S2: the accepted spellings, and only these, parse - including both halves in either order. S2b binds the
        // served set to the accepted codec's own KvMode vocabulary, which has no fourth pairing.
        const char * good[] = {"f16", "q8_0", "k=f16,v=f16", "k=q8_0,v=q8_0", "k=f16,v=q8_0", "v=q8_0,k=f16"};
        const int want_k[] = {0, 1, 0, 1, 0, 0}, want_v[] = {0, 1, 0, 1, 1, 1};
        std::string bad;
        for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); ++i) {
            MuseKvPlanes p; std::string why;
            if (!muse_kv_planes_parse(good[i], &p, &why)) { bad = std::string(good[i]) + " refused: " + why; break; }
            const int k = p.k == MuseKvKind::q8_0 ? 1 : 0, v = p.v == MuseKvKind::q8_0 ? 1 : 0;
            if (k != want_k[i] || v != want_v[i]) {
                bad = std::string(good[i]) + " parsed as K=" + muse_kv_kind_name(p.k) + " V=" + muse_kv_kind_name(p.v);
                break;
            }
        }
        ok("S2 every accepted spelling parses to the plane types it names, in either order", bad.empty(), bad);
        musekv::KvMode m;
        ok("S2b the three served pairings are exactly the accepted codec's KvMode names (f16, q8_0, f16-q8_0) and the "
           "fourth is not a mode it knows",
           musekv::kv_mode_from_string("f16", &m) && m == musekv::KvMode::F16 &&
               musekv::kv_mode_from_string("q8_0", &m) && m == musekv::KvMode::Q8Both &&
               musekv::kv_mode_from_string("f16-q8_0", &m) && m == musekv::KvMode::F16KQ8V &&
               !musekv::kv_mode_from_string("q8_0-f16", &m), "the accepted mode table is not the set this surface serves");
    }
    {   // S3: near-misses refuse and name the text; none leaves a default behind. A run that read "q8" as q8_0 would be
        // reporting a type it did not use - the failure mode this surface exists to prevent.
        const char * bad[] = {"", " ", "q8", "Q8_0", "fp8", "int8", "f16,q8_0", "k=q8_0", "v=q8_0", "k=f16,v=",
                              "k=,v=q8_0", "k=q8_0,v=q8_0,k=f16", "k=q8_0 v=f16", "K=F16,V=F16", "f16 ", "both"};
        std::string wrong;
        for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
            MuseKvPlanes p{MuseKvKind::q8_0, MuseKvKind::q8_0};   // pre-poisoned: a refusal must not half-write it
            std::string why;
            if (muse_kv_planes_parse(bad[i], &p, &why)) { wrong = std::string("'") + bad[i] + "' was ACCEPTED"; break; }
            if (why.empty()) { wrong = std::string("'") + bad[i] + "' refused with no reason"; break; }
            if (p.k != MuseKvKind::q8_0 || p.v != MuseKvKind::q8_0) {
                wrong = std::string("'") + bad[i] + "' was refused but rewrote the selection to K=" +
                        muse_kv_kind_name(p.k) + " V=" + muse_kv_kind_name(p.v);
                break;
            }
        }
        ok("S3 an unknown, empty, half-written or mis-cased selection refuses with a reason and leaves the caller's "
           "selection untouched (no silent f16 fallback, no partial write)", wrong.empty(), wrong);
    }
    {   // S4: the fourth pairing is refused BY NAME. The accepted two-plane pack has no such mode, so serving it would
        // mean swapping the caller's planes and reporting a KV type the request never asked for.
        const MuseKvPlanes qf{MuseKvKind::q8_0, MuseKvKind::f16};
        std::string why;
        const bool refused = !muse_kv_planes_supported(qf, KVD, &why);
        ok("S4 q8_0 K with an f16 V plane refuses by name at any width, naming both planes in the reason",
           refused && why.find("q8_0") != std::string::npos && why.find("f16") != std::string::npos,
           refused ? why : "it was served");
    }
    {   // S5: a width that is not a whole number of 32-value blocks refuses rather than rounds, at BOTH sites: the
        // pairing check and the row-cost function, so a caller that skipped the earlier gate still cannot get a partial
        // block. An f16 ask stays supported at any positive width - the block rule is a q8_0 rule, not a cache rule.
        std::string why33, why0;   // one reason per ask: a shared buffer makes the last refusal the one that is read
        const bool r33 = !muse_kv_planes_supported(FQ, 33, &why33);
        const bool r0 = !muse_kv_planes_supported(FQ, 0, &why0);
        std::string w2;
        const long long row96 = muse_kv_plane_row_bytes(MuseKvKind::q8_0, 96, &w2);
        std::string w3;
        const long long neg33 = muse_kv_plane_row_bytes(MuseKvKind::q8_0, 33, &w3);
        ok("S5 a q8_0 ask at kv_dim 33 or 0 refuses with the width and the remainder named, and the row-cost function "
           "refuses an unblockable width instead of rounding it, while pricing three blocks at 96 as 96+6",
           r33 && why33.find("kv_dim 33") != std::string::npos && why33.find("remainder 1") != std::string::npos &&
               r0 && why0.find("kv_dim is 0") != std::string::npos && neg33 < 0 && row96 == 102,
           "33=" + std::to_string(r33) + " 0=" + std::to_string(r0) + " row_bytes(33)=" + std::to_string(neg33) +
           " row_bytes(96)=" + std::to_string(row96) + " | " + why33 + " | " + why0);
        std::string why5b;
        ok("S5b an f16/f16 ask is supported at ANY positive width, including one a q8_0 plane could not block (33-wide "
           "f16 rows cost 66 B)",
           muse_kv_planes_supported(MuseKvPlanes{}, 33, &why5b) &&
               muse_kv_plane_row_bytes(MuseKvKind::f16, 33, &why5b) == 66, why5b);
    }
    {   // S6/S6b/S6c: the cache refuses an unlayable plane type before any allocation, so the route's earlier check is
        // not the only gate; and 96 (three blocks) sizes 3 blocks - the block rule must not be a 256-only rule.
        std::string msg; const char * why = nullptr;
        MuseKvCache bad;
        try { bad.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT,
                               MuseKvPlanes{MuseKvKind::q8_0, MuseKvKind::f16}); }
        catch (const std::exception & e) { msg = e.what(); why = msg.c_str(); }
        ok("S6 init_bounded refuses a pairing it cannot lay out with the KV-kind gap, BEFORE allocating (layers 0, not "
           "bounded)",
           why && std::strstr(why, muse_blk_gap_cache_kind) != nullptr && bad.layers == 0 && !bad.bounded,
           why ? why : "it accepted q8_0 K with f16 V");
        MuseKvCache narrow; msg.clear(); why = nullptr;
        try { narrow.init_bounded(1, SEQ, 96, std::vector<bool>{true}, WA, ADMIT, QQ); }
        catch (const std::exception & e) { msg = e.what(); why = msg.c_str(); }
        ok("S6b a legal q8_0 width that is not the file's own (96 = 3 blocks) sizes 3 blocks and stays bounded",
           why == nullptr && narrow.bounded && narrow.q8_blocks == 3,
           why ? why : std::string("blocks=") + std::to_string(narrow.q8_blocks));
        MuseKvCache odd; msg.clear(); why = nullptr;
        try { odd.init_bounded(1, SEQ, 33, std::vector<bool>{true}, WA, ADMIT, QQ); }
        catch (const std::exception & e) { msg = e.what(); why = msg.c_str(); }
        ok("S6c at kv_dim 33 the cache refuses with the KV-kind gap before allocating, rather than sizing a rounded "
           "q8_0 row",
           why && std::strstr(why, muse_blk_gap_cache_kind) != nullptr && odd.layers == 0,
           why ? why : "it sized a rounded q8_0 row");
    }

    {   // S7 (r1 verdict, finding 4): the exact words the server hands to the one parser it calls, and what each must
        // do. The server's own branches are presence and count checks that only its argument loop can run (they are
        // traced file:line in the evidence), so what is checkable here is the vocabulary behind them: an EMPTY word is
        // a refusal, not a default; a mis-cased, half-written or unknown word is a refusal; the reverse pairing is
        // refused as a pairing; and the legacy single-word f16 ask means exactly what every accepted start meant.
        std::string bad;
        const char * must_refuse[] = {"", " ", "Q8_0", "q8", "k=q8_0", "k=f16", "v=f16", "k=q8_0,f16",
                                      "k=f16,v=", "k=,v=q8_0", "k=Q8_0,v=q8_0", "k=f16;v=q8_0", "both", "F16"};
        for (size_t i = 0; i < sizeof(must_refuse) / sizeof(must_refuse[0]) && bad.empty(); ++i) {
            MuseKvPlanes p; std::string why;
            if (muse_kv_planes_parse(must_refuse[i], &p, &why))
                bad = std::string("'") + must_refuse[i] + "' was accepted, so a start would be served from a word "
                                                          "this runtime does not define";
        }
        ok("S7 every selection word the server must reject is refused by the single parser it calls - empty, blank, "
           "mis-cased, half-written, one-plane-only, wrong separator, unknown - and nothing is substituted for them",
           bad.empty(), bad);
        {   // The reverse pairing is two real words, so it parses and is then refused as a PAIRING: an operator who
            // wrote it must be told which combination is not served, not that the spelling is broken.
            MuseKvPlanes p; std::string why;
            const bool parsed = muse_kv_planes_parse("k=q8_0,v=f16", &p, &why);
            const bool pairing_no = parsed && !muse_kv_planes_supported(p, 256, &why);
            ok("S7b the reverse pairing (q8_0 K with f16 V) parses as two words and is then refused as a PAIRING, with "
               "both planes named in the reason at the file's own width",
               parsed && pairing_no && why.find("q8_0 K") != std::string::npos &&
                   why.find("f16 V") != std::string::npos,
               "parsed=" + std::to_string(parsed) + " | " + why);
            MuseKvPlanes l; std::string w2;
            ok("S7c a lone f16 word - what every accepted start wrote through --kv, and what --muse-kv f16 says - means "
               "f16/f16 on both planes and is supported at the file's width, so preserving the legacy start costs "
               "nothing and no other --kv word reaches this path at all",
               muse_kv_planes_parse("f16", &l, &w2) && l.k == MuseKvKind::f16 && l.v == MuseKvKind::f16 &&
                   muse_kv_planes_supported(l, 256, &w2) && !l.quantized(),
               w2.empty() ? "the legacy f16 word changed meaning" : w2);
        }
    }

    // ---- B: the arithmetic, against the accepted codec's own byte functions -----------------------------------
    {   // B1: one row of one plane, at the miniature width and at the file's real 256. The accepted header's own
        // q8_row_bytes/f16_row_bytes is the number it must equal: 68 vs 128 here, 272 (256 codes + 8 blocks x 2 scale
        // bytes) vs 512 at the file's width.
        std::string why;
        ok("B1 muse_kv_plane_row_bytes equals the accepted codec's q8_row_bytes/f16_row_bytes at 64 and at the file's "
           "256 (68 vs 128, 272 vs 512)",
           muse_kv_plane_row_bytes(MuseKvKind::q8_0, 64, &why) == (long long) musekv::q8_row_bytes(64) &&
               muse_kv_plane_row_bytes(MuseKvKind::f16, 64, &why) == (long long) musekv::f16_row_bytes(64) &&
               muse_kv_plane_row_bytes(MuseKvKind::q8_0, 256, &why) == 272 &&
               muse_kv_plane_row_bytes(MuseKvKind::f16, 256, &why) == 512 &&
               muse_kv_plane_row_bytes(MuseKvKind::q8_0, 64, &why) == Q8_ROW,
           "q8_0(64)=" + std::to_string(muse_kv_plane_row_bytes(MuseKvKind::q8_0, 64, &why)) + " want " +
           std::to_string(Q8_ROW));
    }
    {   // B2: the estimator's per-plane terms at the file's shape and its ceiling. 4096 keys is the route's own bound,
        // which BL-116 does not raise (checked in B2f), and admission 512 is what the route passes.
        const MuseConfig c = file_cfg();
        long long nfull = 0, nswa = 0;
        for (size_t l = 0; l < c.is_swa.size(); ++l) { if (c.is_swa[l]) ++nswa; else ++nfull; }
        const long long seq = MUSE_SEQ_CAP_MAX, win = c.n_swa, admit = 512, head = 2, kvd = c.kv_dim();
        const long long ring = win < seq ? win : seq;
        const long long stage = admit < ring ? admit : ring;
        const long long ws = (seq - 1 < win - 1 ? seq - 1 : win - 1) + stage;
        const long long r8 = 272, r16 = 512;
        const MuseBoundedNeed q8 = muse_bounded_need(c, seq, head, (int) admit, "projection", QQ);
        const MuseBoundedNeed f16 = muse_bounded_need(c, seq, head, (int) admit, "projection", MuseKvPlanes{});
        const MuseBoundedNeed fq = muse_bounded_need(c, seq, head, (int) admit, "projection", FQ);
        const long long ret_q8 = nswa * ring * r8 + nfull * seq * r8;
        const long long ret_f16 = nswa * ring * r16 + nfull * seq * r16;
        ok("B2 at the file's shape (39 windowed + 13 full, 256-wide, a 4096-key run, admit 512) a q8_0 plane's retained "
           "bytes are its own rows x 272, the total is K + V, and staging is its own term",
           nswa == 39 && nfull == 13 && q8.ring_rows == ring && q8.ws_rows == ws &&
               q8.k_row_bytes == r8 && q8.v_row_bytes == r8 && q8.retained_k_b == ret_q8 && q8.retained_v_b == ret_q8 &&
               q8.retained_b == 2 * ret_q8 && q8.staging_k_b == ws * r8 && q8.staging_v_b == ws * r8 &&
               q8.staging_b == ws * r8 + ws * r8,
           "retained_k=" + std::to_string(q8.retained_k_b) + " want " + std::to_string(ret_q8) +
           " staging=" + std::to_string(q8.staging_b));
        ok("B2b the SAME geometry with both planes f16 lands on the accepted BL-115 figures: 512 B/row, retained K + V, "
           "one shared staging charge of 2 x ws x kvd x 2 - the accepted totals survive the per-plane split",
           f16.k_row_bytes == r16 && f16.retained_k_b == ret_f16 && f16.retained_b == 2 * ret_f16 &&
               f16.staging_b == 2 * ws * kvd * 2 && f16.retained_b > q8.retained_b,
           "f16 retained=" + std::to_string(f16.retained_b) + " q8 retained=" + std::to_string(q8.retained_b));
        ok("B2c the read-decode scratch is charged ONLY for a quantized plane, once per quantized plane for the deepest "
           "read (4096 rows here, never 52 x 4096), and the lower bound is exactly retained + staging + decode + logits",
           f16.decode_b == 0 && f16.decode_rows == 0 && q8.decode_b == 2 * seq * kvd * 2 && q8.decode_rows == seq &&
               q8.lower_b == q8.retained_b + q8.staging_b + q8.decode_b + q8.logits_b &&
               f16.lower_b == f16.retained_b + f16.staging_b + f16.logits_b &&
               q8.need_b == q8.lower_b + q8.headroom_b && f16.need_b == f16.lower_b + f16.headroom_b,
           "decode_b=" + std::to_string(q8.decode_b) + " lower=" + std::to_string(q8.lower_b) +
           " parts=" + std::to_string(q8.retained_b + q8.staging_b + q8.decode_b + q8.logits_b));
        ok("B2d one quantized plane (f16 K, q8_0 V) pays ONE plane's scratch and keeps the other plane's f16 retained "
           "cost: the ask is priced as what it stores, not as the worst case",
           fq.decode_b == seq * kvd * 2 && fq.retained_k_b == ret_f16 && fq.retained_v_b == ret_q8 &&
               fq.k_row_bytes == r16 && fq.v_row_bytes == r8,
           "f16/q8 decode_b=" + std::to_string(fq.decode_b) + " retained_k=" + std::to_string(fq.retained_k_b));
        printf("INFO B2 projection at the %lld-key ceiling: q8_0/q8_0 lower %lld need %lld; f16/f16 lower %lld need "
               "%lld; f16/q8_0 need %lld (saved %lld bytes of retained plane)\n", (long long) seq,
               (long long) q8.lower_b, (long long) q8.need_b, (long long) f16.lower_b, (long long) f16.need_b,
               (long long) fq.need_b, (long long) (2 * ret_f16 - ret_q8 - ret_f16));
        {   // B2d2 (BL-116.2 review): direct quantized L=29 accounting check (ring=29, admit=29, staging=57).
            const long long L29 = 29LL;
            const MuseBoundedNeed n_ff = muse_bounded_need(c, L29, 1, (int) admit, "L29", MuseKvPlanes{});
            const MuseBoundedNeed n_fq = muse_bounded_need(c, L29, 1, (int) admit, "L29", FQ);
            const MuseBoundedNeed n_qq = muse_bounded_need(c, L29, 1, (int) admit, "L29", QQ);
            const long long rows29 = 52LL * 29LL; // 39*min(29,2048) + 13*29 = 1508
            const long long stg29 = 57LL;         // min(29-1, 2047) + min(512, 29) = 28 + 29 = 57
            const long long dq1_29 = 57LL * 512LL; // max(ring=29, cap=29, ws=57) * 512 B f16 scratch per quantized plane
            const long long LOGITS_1R = 524288LL;
            const bool ok29 =
                n_ff.ring_rows == 29 && n_ff.stage_rows == 29 && n_ff.ws_rows == stg29 &&
                n_fq.ring_rows == 29 && n_fq.stage_rows == 29 && n_fq.ws_rows == stg29 &&
                n_qq.ring_rows == 29 && n_qq.stage_rows == 29 && n_qq.ws_rows == stg29 &&
                n_ff.retained_b == rows29 * 1024LL && n_ff.staging_b == stg29 * 1024LL && n_ff.decode_b == 0 &&
                n_fq.retained_b == rows29 * 784LL  && n_fq.staging_b == stg29 * 784LL  && n_fq.decode_b == dq1_29 &&
                n_qq.retained_b == rows29 * 544LL  && n_qq.staging_b == stg29 * 544LL  && n_qq.decode_b == 2LL * dq1_29 &&
                n_ff.lower_b == n_ff.retained_b + n_ff.staging_b + LOGITS_1R &&
                n_fq.lower_b == n_fq.retained_b + n_fq.staging_b + n_fq.decode_b + LOGITS_1R &&
                n_qq.lower_b == n_qq.retained_b + n_qq.staging_b + n_qq.decode_b + LOGITS_1R;
            ok("B2d2 direct quantized L=29 accounting: ring=29, admit=29, staging=57, exact per-plane bytes and decode scratch across f16/f16, f16/q8_0, q8_0/q8_0",
               ok29,
               "ff=" + std::to_string(n_ff.lower_b) + " fq=" + std::to_string(n_fq.lower_b) + " qq=" + std::to_string(n_qq.lower_b));
        }
        {   // B2e (r1 verdict, finding 3): a 32768-row or 524288-row ask is a PROJECTION the estimator prices, not an
            // arithmetic overflow - r1 asserted a refusal here and was simply wrong, because 13 full-attention layers
            // x 524288 rows x 512 B is 7 TB, which fits int64 easily. The two facts that ARE true are pinned for all
            // three plane types with every figure written out as an independent literal from the published form:
            // retained rows = 39*2048 + 13*L, one f16 plane row 512 B, one q8_0 plane row 272 B (256 codes + 8 scales
            // of 2 B), staging its own term at 2559 rows, and the read scratch a separate term for quantized planes.
            struct Proj { long long L, rows, ff, fq, qq, stg_ff, stg_fq, stg_qq, dq_fq, dq_qq; };
            const Proj P[] = {
                { 32768LL,  505856LL,    517996544LL,  396591104LL,  275185664LL,
                  2620416LL, 2006256LL, 1392096LL,   16777216LL,   33554432LL },
                { 524288LL, 6895616LL,  7061110784LL, 5406162944LL, 3751215104LL,
                  2620416LL, 2006256LL, 1392096LL,  268435456LL,  536870912LL },
            };
            const long long LOGITS_1ROW = 524288;   // 1 projection row: 2 * 65536 vocabulary * 4 bytes
            std::string bad;
            for (size_t i = 0; i < sizeof(P) / sizeof(P[0]) && bad.empty(); ++i) {
                const Proj & p = P[i];
                const MuseBoundedNeed a = muse_bounded_need(c, p.L, 1, (int) admit, "projection", MuseKvPlanes{});
                const MuseBoundedNeed x = muse_bounded_need(c, p.L, 1, (int) admit, "projection", FQ);
                const MuseBoundedNeed d = muse_bounded_need(c, p.L, 1, (int) admit, "projection", QQ);
                if (a.retained_k_b != p.ff / 2 || a.retained_v_b != p.ff / 2 || a.retained_b != p.ff ||
                    x.retained_k_b != 512LL * p.rows || x.retained_v_b != 272LL * p.rows || x.retained_b != p.fq ||
                    d.retained_k_b != p.qq / 2 || d.retained_v_b != p.qq / 2 || d.retained_b != p.qq)
                    bad = "L=" + std::to_string(p.L) + " retained f16=" + std::to_string(a.retained_b) + " fq=" +
                          std::to_string(x.retained_b) + " qq=" + std::to_string(d.retained_b);
                else if (a.staging_b != p.stg_ff || x.staging_b != p.stg_fq || d.staging_b != p.stg_qq ||
                         x.staging_k_b != 512LL * 2559LL || x.staging_v_b != 272LL * 2559LL)
                    bad = "L=" + std::to_string(p.L) + " staging f16=" + std::to_string(a.staging_b) + " fq=" +
                          std::to_string(x.staging_b) + " qq=" + std::to_string(d.staging_b);
                else if (a.decode_rows != 0 || a.decode_b != 0 || x.decode_rows != p.L || x.decode_b != p.dq_fq ||
                         d.decode_rows != p.L || d.decode_b != p.dq_qq)
                    bad = "L=" + std::to_string(p.L) + " scratch f16=" + std::to_string(a.decode_b) + " fq=" +
                          std::to_string(x.decode_b) + " qq=" + std::to_string(d.decode_b);
                else if (a.lower_b != p.ff + p.stg_ff + LOGITS_1ROW ||
                         x.lower_b != p.fq + p.stg_fq + p.dq_fq + LOGITS_1ROW ||
                         d.lower_b != p.qq + p.stg_qq + p.dq_qq + LOGITS_1ROW)
                    bad = "L=" + std::to_string(p.L) + " lower f16=" + std::to_string(a.lower_b) + " fq=" +
                          std::to_string(x.lower_b) + " qq=" + std::to_string(d.lower_b);
            }
            ok("B2e a 32768-row and a 524288-row ask are PRICED, not refused: retained = (39*2048+13*L) rows at 512 B "
               "(f16) / 272 B (q8_0) per plane with K and V split, staging stays its own term at 2559 rows, the read "
               "scratch is a separate term charged only per quantized plane (0 / L*512 / L*1024), and each lower "
               "bound is exactly retained + staging + scratch + one projection row of logits", bad.empty(), bad);
        }
        {   // B2e2: the request gate, not the arithmetic, is what stops those rows - and the gate reads no plane type,
            // so it cannot be widened by a selection. 4088+8 keys is exactly the bound and admits; 4089+8 is one key
            // past it and refuses by name; the 32768/524288 rows above refuse here, before any sizing.
            const std::string yes = gate(c, 4088, 8, 4096);
            const std::string no = gate(c, 4089, 8, 4096);
            const std::string big1 = gate(c, 32768, 1, 4096);
            const std::string big2 = gate(c, 524288, 1, 0);   // no declared bound: the file's window is the bound
            ok("B2e2 the production gate admits 4088 prompt tokens + 8 steps at a 4096 bound (last read 4096 == bound) "
               "and refuses 4089 + 8 naming the range and the bound, and it refuses the 32768-row and 524288-row asks "
               "before the KV is sized - it takes no plane argument, so no selection can move it",
               yes.empty() && !no.empty() && named(no, "bound of 4096") && named(no, "4097") &&
                   named(big1, "before the KV is sized") && named(big2, muse_blk_gap_window),
               "4088+8=" + yes + " | 4089+8=" + no + " | 32768=" + big1 + " | 524288=" + big2);
        }
        {   // B2e3/B2e4: a GENUINE overflow, through the estimator only, with no allocation behind it. 1e15 rows at
            // 512 B x 13 full layers is 5.1e19, past int64: the chain's add of the two planes' retained bytes
            // (6.656e18 each) is where it stops, and the refusal is named before any room question - proved by the
            // absence of the card's words. B2e4 covers the projection term, which r1 doubled BEFORE testing it
            // (finding 2). Stated plainly: under two's complement the old unchecked doubling still ended in an
            // overflow refusal, so this case pins the refusal rather than a changed outcome; what the fix removes is
            // the signed-overflow undefined behaviour, by making `head_rows * 2` the chain's own first step.
            std::string m1, m2;
            try { muse_bounded_need(c, 1000000000000000LL, 1, (int) admit, "a 1e15-row ask", MuseKvPlanes{}); }
            catch (const std::exception & e) { m1 = e.what(); }
            try { muse_bounded_need(c, 4096, 5000000000000000000LL, (int) admit, "an absurd projection count",
                                    MuseKvPlanes{}); }
            catch (const std::exception & e) { m2 = e.what(); }
            ok("B2e3 a genuinely int64-overflowing geometry (1e15 rows) is refused by the checked chain BEFORE any "
               "room question - no 'free of' text, so the estimator never reached the card - and B2e4 an absurd "
               "projection count is refused by the same chain with its own doubling now tested first, never computed "
               "unchecked and wrapped into a small charge",
               named(m1, "addressable arithmetic") && named(m1, "refused before allocating") &&
                   !named(m1, "free of") && named(m2, "addressable arithmetic") && !named(m2, "free of"),
               "1e15 rows: " + m1 + " | 5e18 projections: " + m2);
        }
        {   // B2h (finding 2): what the ESTIMATOR calls the scratch depth is what the CACHE then allocates, as pairs
            // on one miniature geometry: zero rows and no buffers for f16/f16, one buffer for the mixed pairing, two
            // for q8_0/q8_0. r1 set this field unconditionally, so the estimator priced a buffer the cache never made.
            MuseConfig mc = file_cfg();
            mc.n_layer = 1; mc.n_head_kv = 1; mc.head_dim = KVD; mc.n_swa = WA; mc.is_swa = {true};
            const MuseKvPlanes ps[] = {MuseKvPlanes{}, FQ, QQ};
            std::string bad;
            for (int i = 0; i < 3 && bad.empty(); ++i) {
                const MuseBoundedNeed n = muse_bounded_need(mc, SEQ, 1, ADMIT, "pair", ps[i]);
                MuseKvCache kv;
                kv.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT, ps[i]);
                const long long want_depth = ps[i].quantized() ? (SEQ > n.ws_rows ? SEQ : n.ws_rows) : 0LL;
                const int n_q8 = (ps[i].k == MuseKvKind::q8_0 ? 1 : 0) + (ps[i].v == MuseKvKind::q8_0 ? 1 : 0);
                if (n.decode_rows != want_depth || n.decode_rows != kv.decode_rows ||
                    n.decode_b != (long long) n_q8 * want_depth * KVD * 2 ||
                    n.ring_rows != kv.ring_rows || n.stage_rows != kv.admit_rows || n.ws_rows != kv.ws_rows ||
                    n.k_row_bytes != kv.k_row_bytes || n.v_row_bytes != kv.v_row_bytes ||
                    (kv.dq_k != nullptr) != (ps[i].k == MuseKvKind::q8_0) ||
                    (kv.dq_v != nullptr) != (ps[i].v == MuseKvKind::q8_0))
                    bad = "planes=" + std::to_string(i) + " estimator depth=" + std::to_string(n.decode_rows) +
                          " cache depth=" + std::to_string(kv.decode_rows) + " estimator bytes=" +
                          std::to_string(n.decode_b) + " staging rows=" + std::to_string(n.ws_rows) + "/" +
                          std::to_string(kv.ws_rows) + " row cost=" + std::to_string(n.k_row_bytes) + "/" +
                          std::to_string(kv.k_row_bytes);
            }
            ok("B2h the estimator's scratch depth and byte term EQUAL the cache's own realized depth for the same "
               "geometry - 0 rows and no buffers for f16/f16, one for f16 K with q8_0 V, two for q8_0/q8_0 - as do "
               "the ring, effective admission, staging depth and both plane row costs", bad.empty(), bad);
        }
        {   // B2g (finding 2's other half): the pack validation word is stated, not hidden. It is a per-cache device
            // allocation rather than a per-row cost, so it is its own term in the note; folding 4 bytes into bytes()
            // would make the accepted f16 figures and this one differ in kind instead of size.
            MuseKvCache qq2, fq2, ff2;
            qq2.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT, QQ);
            fq2.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT, FQ);
            ff2.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT);
            const std::string w = qq2.bytes_note(), wf = fq2.bytes_note(), w0 = ff2.bytes_note();
            ok("B2g a quantized cache's note states the pack validation word as its own named term (present for "
               "q8_0/q8_0 and for the mixed pairing, absent for f16/f16, and the pointer exists exactly when the "
               "word is charged), so the byte plan above is complete rather than silently 4 bytes short",
               w.find("q8-pack-validation-word=4B") != std::string::npos &&
                   wf.find("q8-pack-validation-word=4B") != std::string::npos &&
                   w0.find("q8-pack-validation-word") == std::string::npos &&
                   qq2.pack_flag && fq2.pack_flag && !ff2.pack_flag,
               "qq note: " + w + " | ff note: " + w0);
        }
        {   // B2f: the gates a quantized run passes through are the accepted ones, restated here so BL-116 cannot
            // silently widen a bound. The prompt gate takes no plane argument at all, so nothing a selection says can
            // reach it; these are the accepted g9-cptest literals for the same ceiling.
            const std::string m1 = gate(c, MUSE_SEQ_CAP_MAX, 1, MUSE_SEQ_CAP_MAX);        // 4097 keys
            const std::string m2 = gate(c, MUSE_SEQ_CAP_MAX + 1, 1, MUSE_SEQ_CAP_MAX);    // a 4097-row sequence
            const std::string m3 = gate(c, MUSE_SEQ_CAP_MAX - 1, 1, MUSE_SEQ_CAP_MAX);    // exactly at the bound
            ok("B2f the 32768 ceiling is pinned, one past it still refuses before the KV is sized, a sequence exactly "
               "at it is admitted, and the gate has no plane parameter for a selection to widen",
               MUSE_SEQ_CAP_MAX == 32768 && named(m1, muse_blk_gap_window) &&
                   named(m2, "before the KV is sized") && m3.empty(),
               "gate(4097 keys)=" + m1 + " | gate(4097 rows)=" + m2 + " | gate(4096 keys)=" + m3);
        }
    }
    {   // B3: the estimator refuses a q8_0 width it cannot lay out too, so the two arithmetic sites cannot disagree
        // about what a selection costs.
        MuseConfig c = file_cfg();
        c.n_layer = 1; c.n_head_kv = 1; c.head_dim = 33; c.n_swa = 64; c.is_swa = {true};
        std::string msg; const char * why = nullptr;
        try { muse_bounded_need(c, 100, 1, 8, "a q8_0 ask at an unblockable width", QQ); }
        catch (const std::exception & e) { msg = e.what(); why = msg.c_str(); }
        ok("B3 muse_bounded_need refuses a q8_0 plane at a 33-wide kv (1 x 33) before allocating, in the same words the "
           "cache would use",
           why && std::strstr(why, "cannot lay out") != nullptr &&
               std::strstr(why, "refused before allocating") != nullptr, why ? why : "it priced a rounded row");
    }

    // ---- P: the runtime's bytes against the accepted codec's bytes --------------------------------------------
    {   // P0: a quantized cache reports what it was built with, and its byte total is the sum of THOSE realized terms -
        // including exactly one read-decode scratch per quantized plane (the thing a hidden full-length f16 copy would
        // have to hide inside).
        MuseKvCache qq;
        qq.init_bounded(NL, SEQ, KVD, swa, WA, ADMIT, QQ);
        ok("P0 a q8_0 cache reports its realized types, per-plane row cost, block count and scratch depth, and bytes() "
           "is the sum of those realized terms (retained + staging + one scratch per quantized plane)",
           qq.quantized() && qq.kinds.k == MuseKvKind::q8_0 && qq.k_row_bytes == Q8_ROW && qq.v_row_bytes == Q8_ROW &&
               qq.q8_blocks == KVD / 32 && qq.decode_rows == SEQ && qq.dq_k && qq.dq_v &&
               qq.bytes() == 3 * WA * 2 * Q8_ROW + 1 * SEQ * 2 * Q8_ROW + 2 * qq.ws_rows * Q8_ROW +
                                2 * SEQ * KVD * 2,
           "bytes=" + std::to_string(qq.bytes()) + " k_row=" + std::to_string(qq.k_row_bytes) +
           " decode_rows=" + std::to_string(qq.decode_rows));
        const std::string n = qq.bytes_note();
        ok("P0b bytes_note() states the realized types, the codes+scale split per row, K and V retained bytes, K and V "
           "staging bytes and the read scratch as separate terms",
           n.find("kv-plane-types=K-q8_0-V-q8_0") != std::string::npos &&
               n.find("q8_0 codes-64+scales-4 per row") != std::string::npos &&
               n.find("kv-retained-bytes=K-") != std::string::npos &&
               n.find("kv-staging-bytes=K-") != std::string::npos &&
               n.find("q8-read-decode-scratch=") != std::string::npos, n);
        ok("P0c an f16/f16 cache of the same geometry writes the accepted bounded note and usage text UNCHANGED (no "
           "plane-type fields appear while no plane is quantized)", [&]() {
               MuseKvCache f; f.init_bounded(NL, SEQ, KVD, swa, WA, ADMIT);
               const std::string fn = f.bytes_note(), fu = f.usage_note(SEQ);
               return fn.find("kv-plane-types") == std::string::npos && fn.find("q8") == std::string::npos &&
                   fu.find("kv-planes") == std::string::npos &&
                   fn.find("bounded-kv=windowed-layers-3") != std::string::npos && f.k_row_bytes == F16_ROW &&
                   f.decode_rows == 0 && !f.dq_k && !f.dq_v && f.plane_note() == "f16";
           }(), "an f16 route's note moved");
    }

    {   // P1: warm up to a ring that is 12 rows full, then a 5-row batch that must stage AND wrap the ring commit.
        // Both planes are checked against the accepted codec at each step: the staging bytes, then the ring bytes for
        // the wrapped runs (codes and scales move together, at the RING's scale base - not staging's).
        MuseKvCache q1;
        q1.init_bounded(NL, SEQ, KVD, swa, WA, ADMIT, QQ);
        const int fills[] = {4, 4, 4};
        for (int i = 0; i < 3; ++i) {
            MuseKvSlot s;
            setup_slot(q1, 0, 4 * i, fills[i], "P1 warm-up", &s);
            const std::vector<float> k = src_rows(fills[i], KVD, 4 * i, 0, 0), v = src_rows(fills[i], KVD, 4 * i, 0, 1);
            setup_pack(q1, s, k.data(), v.data(), fills[i], "P1 warm-up");
            setup_advance(q1, 0, fills[i], "P1 warm-up");
        }
        const int rows = 5;   // 12 + 5 = 17 > ring 16: the staging route, and its commit wraps
        const std::vector<float> k = src_rows(rows, KVD, 12, 0, 0), v = src_rows(rows, KVD, 12, 0, 1);
        MuseKvSlot sl;
        setup_slot(q1, 0, 12, rows, "P1", &sl);
        ok("P1 the slot for a quantized ring layer hands codes/scales for pack AND read, never an f16 pointer, with the "
           "buffer's own depth for scale placement and the attention read extent",
           sl.k_pack == nullptr && sl.v_pack == nullptr && sl.k_read == nullptr && sl.v_read == nullptr &&
               sl.k8.pack_codes && sl.k8.pack_scales && sl.k8.read_codes && sl.k8.read_scales &&
               sl.v8.pack_codes && sl.k8.plane_rows == q1.ws_rows && sl.read_rows == 12 + rows &&
               sl.pbase_attn == 12,
           "read_rows=" + std::to_string(sl.read_rows) + " plane_rows=" + std::to_string(sl.k8.plane_rows) +
           " ws_rows=" + std::to_string(q1.ws_rows));
        setup_pack(q1, sl, k.data(), v.data(), rows, "P1");
        // The row map is the independent derivation this comparison rests on, and it comes from the runtime's own
        // rule: staging rows [0, prefix_vis) hold the visible prefix [pbase-prefix_vis, pbase) and rows
        // [prefix_vis, prefix_vis+rows) hold this batch, with `prefix_vis = min(pbase, window - 1)`. Here pbase is 12
        // of a 16-row ring, so the prefix is 12 rows (NOT the 15-row maximum `ws_rows - admit_rows` gives), staging
        // rows 0..11 are absolutes 0..11, rows 12..16 are this batch's absolutes 12..16, and staging rows 17..19 are
        // rows nobody staged, which the cache's zero fill and a zero pack both reproduce. The accepted header
        // computes every scale offset for a plane THIS deep, so a runtime that used the batch's row count instead of
        // the buffer's shows up here.
        const std::vector<long long> ws_map = map_staging(q1.ws_rows, 12, rows, WA);
        const size_t ws_b = (size_t) q1.ws_rows * (size_t) Q8_ROW;
        const std::vector<uint8_t> want_k = accepted_rows(musekv::KvMode::Q8Both, false, ws_map, 0, KVD);
        cmp_plane("P1 the K plane's bytes in staging (codes region, then that buffer's own scale region) are the "
                  "accepted codec's bytes for the rows this staging holds, at this depth",
                  device_bytes(q1.ws_k, ws_b), want_k, q1.ws_rows, KVD);
        const std::vector<uint8_t> want_v = accepted_rows(musekv::KvMode::Q8Both, true, ws_map, 0, KVD);
        cmp_plane("P1b the V plane is quantized on its OWN values (distinct from K's, and not K's bytes with a "
                  "different scale)", device_bytes(q1.ws_v, ws_b), want_v, q1.ws_rows, KVD);
        __half * kr = nullptr, * vr = nullptr;
        setup_decode(q1, sl, &kr, &vr, "P1");
        std::vector<__half> got((size_t) sl.read_rows * KVD);
        CK(hipMemcpy(got.data(), kr, got.size() * sizeof(__half), hipMemcpyDeviceToHost));
        const int badk = decoded_rows_match(got, musekv::KvMode::Q8Both, false, ws_map, 0, sl.read_rows, KVD);
        ok("P1c the rows attention is handed (the staged prefix AND this batch) are the accepted unpack of those "
           "bytes, rounded to f16 once - for every row of the span", badk < 0,
           badk < 0 ? "" : "decoded row " + std::to_string(badk) + " of K differs");
        setup_advance(q1, 0, rows, "P1");
        {   // The wrap. This batch's rows go to ring rows 12,13,14,15 and (wrapped) ring row 0, carrying absolutes
            // 12,13,14,15 and 16. Every other ring row keeps what the warm-up wrote: ring 4..11 = absolutes 4..11, and
            // ring 0 was absolute 0 before this commit overwrote it. Ring rows 1..3 were never written.
            // The ring's identity after this commit: 17 absolutes written into a 16-row ring, so ring row r holds the
            // latest absolute position congruent to it - row 0 is absolute 16 (the wrapped one), rows 1..11 keep the
            // warm-up's absolutes 1..11, rows 12..15 this batch's 12..15. r1 wrote this map out by hand and marked
            // rows 1..3 unwritten, which is what the ring looked like BEFORE the warm-up; the rule now generates it.
            const std::vector<long long> ring_map = map_ring(q1.ring_rows, 12 + rows);
            const std::vector<uint8_t> ring_want_k = accepted_rows(musekv::KvMode::Q8Both, false, ring_map, 0, KVD);
            cmp_plane("P1d the WRAPPED ring commit moved codes AND scales together, at the ring's own scale base, and "
                      "the row that wrapped reads back as its own absolute position (a fresh code on a stale scale "
                      "cannot pass this)",
                      device_bytes(q1.k[0], (size_t) q1.ring_rows * (size_t) Q8_ROW), ring_want_k, q1.ring_rows, KVD);
            cmp_plane("P1d2 ...and the V plane's ring bytes too (both planes commit through the same wrapped walk)",
                      device_bytes(q1.v[0], (size_t) q1.ring_rows * (size_t) Q8_ROW),
                      accepted_rows(musekv::KvMode::Q8Both, true, ring_map, 0, KVD), q1.ring_rows, KVD);
            {   // P1e: the NEXT batch at absolute 17 must stage again, and the ring→staging copy must carry the wrapped
                // row (absolute 16, sitting at ring row 0) back into staging at the right depth and offset.
                MuseKvSlot s2;
                setup_slot(q1, 0, 17, 1, "P1e", &s2);
                const std::vector<float> k1 = src_rows(1, KVD, 17, 0, 0), v1 = src_rows(1, KVD, 17, 0, 1);
                setup_pack(q1, s2, k1.data(), v1.data(), 1, "P1e");
                // pbase 17 of a 16-row ring: the visible prefix is the full 15 rows (absolutes 2..16, the row that
                // wrapped being absolute 16 at ring row 0), and this batch's absolute 17 sits right behind them.
                const std::vector<long long> sm = map_staging(q1.ws_rows, 17, 1, WA);
                {
                    const std::vector<uint8_t> got_ws = device_bytes(q1.ws_k, ws_b);
                    const std::vector<uint8_t> want_ws = accepted_rows(musekv::KvMode::Q8Both, false, sm, 0, KVD);
                    const size_t act_c = (size_t) s2.read_rows * (size_t) KVD;
                    const size_t sc_off = (size_t) q1.ws_rows * (size_t) KVD;
                    const size_t act_s = (size_t) s2.read_rows * (size_t) (KVD / 32) * 2;
                    const bool c_ok = std::equal(got_ws.begin(), got_ws.begin() + (long long) act_c, want_ws.begin());
                    const bool s_ok = std::equal(got_ws.begin() + (long long) sc_off,
                                                 got_ws.begin() + (long long) (sc_off + act_s),
                                                 want_ws.begin() + (long long) sc_off);
                    ok("P1e the ring→staging copy of a ring that has wrapped lands every absolute position where "
                       "the sliding rule says, including the row the ring wrapped to row 0", c_ok && s_ok,
                       !c_ok ? "active codes differ" : (!s_ok ? "active scales differ at ws_rows depth" : ""));
                }
                __half * r2 = nullptr, * r3 = nullptr;
                setup_decode(q1, s2, &r2, &r3, "P1e");
                std::vector<__half> g2((size_t) s2.read_rows * KVD);
                CK(hipMemcpy(g2.data(), r2, g2.size() * sizeof(__half), hipMemcpyDeviceToHost));
                const int b2 = decoded_rows_match(g2, musekv::KvMode::Q8Both, false, sm, 0, s2.read_rows, KVD);
                ok("P1f the decoded read after the wrap reproduces the accepted unpack for every row it is handed, "
                   "the wrapped row included", b2 < 0,
                   b2 < 0 ? "" : "decoded row " + std::to_string(b2) + " differs after the wrap");
                setup_advance(q1, 0, 1, "P1e");
            }
        }
        const std::string u = q1.usage_note(18);
        ok("P1g the realized usage note states the plane types and the deepest read the scratch actually served",
           u.find("kv-planes K-q8_0 V-q8_0") != std::string::npos &&
               u.find("q8-read-rows-peak-17-of-" + std::to_string(q1.decode_rows)) != std::string::npos &&
               q1.decode_rows == SEQ && q1.decode_peak_rows == 17, u);
        CK(hipDeviceSynchronize());
    }

    {   // P2: an f16 K plane and a q8_0 V plane in one cache - the pairing the accepted codec calls f16-q8_0.
        MuseKvCache fq;
        fq.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT, FQ);
        const int rows = 3;
        const std::vector<float> k = src_rows(rows, KVD, 40, 0, 0), v = src_rows(rows, KVD, 40, 0, 1);
        MuseKvSlot sl;
        setup_slot(fq, 0, 0, rows, "P2", &sl);
        ok("P2 a mixed cache hands f16 addresses for its f16 plane and codes/scales for its quantized plane - one slot, "
           "two layouts, no reinterpretation of one as the other",
           sl.k_pack && sl.k_read && !sl.k8.pack_codes && sl.v_pack == nullptr && sl.v_read == nullptr &&
               sl.v8.pack_codes && sl.v8.pack_scales && sl.k8.plane_rows == 0 && sl.v8.plane_rows == fq.ring_rows,
           "plane_rows k=" + std::to_string(sl.k8.plane_rows) + " v=" + std::to_string(sl.v8.plane_rows));
        setup_pack(fq, sl, k.data(), v.data(), rows, "P2");
        std::vector<long long> ring2((size_t) fq.ring_rows, -1);
        for (long long r = 0; r < rows; ++r) ring2[(size_t) r] = 40 + r;
        const std::vector<uint8_t> want_v = accepted_rows(musekv::KvMode::F16KQ8V, true, ring2, 0, KVD);
        cmp_plane("P2b the q8_0 V plane of a mixed cache is the accepted codec's bytes for these rows at the ring's "
                  "depth (the f16 K plane beside it cannot shift a scale offset)",
                  device_bytes(fq.v[0], (size_t) fq.ring_rows * (size_t) Q8_ROW), want_v, fq.ring_rows, KVD);
        std::vector<uint16_t> expect((size_t) rows * KVD), got_bits((size_t) rows * KVD);
        for (size_t i = 0; i < expect.size(); ++i) expect[i] = musekv::f32_to_half_bits(k[i]);
        CK(hipMemcpy(got_bits.data(), sl.k_pack, got_bits.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        bool same = true;
        for (size_t i = 0; i < got_bits.size(); ++i)
            if (got_bits[i] != expect[i]) { same = false; break; }
        ok("P2c the f16 plane of a mixed cache is byte-identical to the accepted f16 conversion at f16 row bytes (128, "
           "not 68) - its neighbour's type does not reach it", same && fq.k_row_bytes == F16_ROW,
           "k_row_bytes=" + std::to_string(fq.k_row_bytes));
        __half * kr = nullptr, * vr = nullptr;
        setup_decode(fq, sl, &kr, &vr, "P2");
        ok("P2d the read is served IN PLACE for the f16 plane and from the scratch for the quantized one, and only the "
           "quantized plane pays for a buffer", kr == sl.k_read && vr != nullptr && vr != sl.v_read && fq.dq_v &&
               !fq.dq_k, "both planes were decoded, or neither");
        setup_advance(fq, 0, rows, "P2");
        CK(hipDeviceSynchronize());
    }

    {   // P3-P3d: the accepted fixture's case classes through the runtime - a zero row (zero scales), signed extrema at
        // both ends of a block, and a block whose scale would be inf. The rejection must leave BOTH planes byte-identical
        // and poison the cache until reset.
        const int rows = 2;
        std::vector<float> k((size_t) rows * KVD, 0.0f), v((size_t) rows * KVD, 0.0f);
        for (int d = 32; d < 64; ++d) k[d] = (d % 2 ? -16.0f : 16.0f);          // K row 0: both signs at the max
        for (int d = 0; d < 64; ++d) v[d] = (float)(((d * 5) % 17) - 8) / 4.0f;   // V row 0: small, both signs
        k[64] = 1e30f; k[65] = -1e30f;                                          // K row 1: amax so large d = inf
        v[64] = 1.0f;
        MuseKvCache c;
        c.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT, QQ);
        const std::vector<uint8_t> before = device_bytes(c.k[0], (size_t) c.ring_rows * Q8_ROW);
        MuseKvSlot sl;
        setup_slot(c, 0, 0, rows, "P3", &sl);
        const Res r = try_pack(c, sl, k.data(), v.data(), rows);
        ok("P3a a block whose scale would be inf is refused BEFORE either plane is written, with the pack gap named, and "
           "poisons the cache", !r.ok() && std::strstr(r.why(), muse_blk_gap_kv_pack) != nullptr && c.poisoned,
           r.ok() ? "it accepted an inf scale" : r.msg);
        ok("P3b nothing was written by the rejected batch: the plane still holds its zero fill (codes AND scales, both "
           "planes)", before == device_bytes(c.k[0], (size_t) c.ring_rows * Q8_ROW) && all_byte_zero(before) &&
               all_byte_zero(device_bytes(c.v[0], (size_t) c.ring_rows * Q8_ROW)),
               "a rejected batch still touched the plane");
        ok("P3c while poisoned, nothing is served and nothing is published: slot, advance, pack and decode all refuse "
           "with the poison named, and the row count never moved", [&]() {
               MuseKvSlot s2;
               const Res rs = try_slot(c, 0, 0, 1, &s2);
               const Res ra = try_advance(c, 0, 1);
               const Res rp = try_pack(c, sl, k.data(), v.data(), rows);
               __half * a = nullptr, * b = nullptr;
               const Res rd = try_decode(c, sl, &a, &b);
               return !rs.ok() && !ra.ok() && !rp.ok() && !rd.ok() &&
                   std::strstr(rs.why(), muse_blk_gap_cache_poison) != nullptr &&
                   std::strstr(ra.why(), muse_blk_gap_cache_poison) != nullptr &&
                   std::strstr(rp.why(), muse_blk_gap_cache_poison) != nullptr &&
                   std::strstr(rd.why(), muse_blk_gap_cache_poison) != nullptr && c.filled[0] == 0;
           }(), "a poisoned cache served a read, a pack, an advance or a decode");
        c.reset(0);
        MuseKvSlot sl3;
        setup_slot(c, 0, 0, rows, "P3d", &sl3);
        std::vector<float> k2((size_t) rows * KVD, 0.0f), v2 = v;
        for (int d = 32; d < 64; ++d) k2[d] = (d % 2 ? -16.0f : 16.0f);   // the unrepresentable block is gone
        setup_pack(c, sl3, k2.data(), v2.data(), rows, "P3d");
        std::vector<long long> dst((size_t) rows);
        for (long long r = 0; r < rows; ++r) dst[(size_t) r] = r;   // ring route, pbase 0: row i -> plane row i
        const std::vector<uint8_t> want = accepted_explicit(musekv::KvMode::Q8Both, false, k2, v2, dst, c.ring_rows,
                                                            KVD);
        ok("P3d reset() is the only exit and it works: the same batch WITHOUT the unrepresentable block now packs, "
           "matching the accepted codec byte for byte - row 0's zero-filled block included (zero codes on a zero "
           "scale), and every ring row nobody packed still zero",
           device_bytes(c.k[0], (size_t) c.ring_rows * Q8_ROW) == want, "bytes differ from the accepted codec");
        __half * kr = nullptr, * vr = nullptr;
        setup_decode(c, sl3, &kr, &vr, "P3d");
        std::vector<__half> got((size_t) rows * KVD);
        CK(hipMemcpy(got.data(), kr, got.size() * sizeof(__half), hipMemcpyDeviceToHost));
        bool zero_row = true;
        for (int d = 0; d < KVD; ++d)   // row 1 of this batch is all zeros: its codes AND its scales must be zero
            if (__half2float(got[(size_t) KVD + d]) != 0.0f) { zero_row = false; break; }
        ok("P3e an all-zero row reads back as exactly zero through the quantized path (zero scale, zero codes, no "
           "rounding residue), which is also what a row nobody wrote must read as", zero_row,
           "a zero row decoded non-zero");
        CK(hipDeviceSynchronize());
    }

    {   // P4: the accepted codec REFUSES the same rows the runtime refuses. Two implementations, one rule; if they ever
        // disagree, the bytes on the card are not the accepted codec's bytes whatever the note says.
        std::vector<float> k((size_t) KVD, 0.0f), v((size_t) KVD, 0.0f);
        k[3] = 1e30f;
        std::vector<uint8_t> kp(1 * Q8_ROW, 0), vp(1 * Q8_ROW, 0);
        const bool inf_no = !musekv::pack_kv_row(musekv::KvMode::Q8Both, k.data(), v.data(), kp.data(), vp.data(), 1,
                                                 0, KVD);
        k[3] = 0.0f; k[7] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> kp2(1 * Q8_ROW, 0), vp2(1 * Q8_ROW, 0);
        const bool nan_no = !musekv::pack_kv_row(musekv::KvMode::Q8Both, k.data(), v.data(), kp2.data(), vp2.data(), 1,
                                                 0, KVD);
        ok("P4 the accepted host codec refuses an inf-scale block and a NaN row, and leaves its buffer unwritten - the "
           "same rows the runtime refused", inf_no && nan_no && all_byte_zero(kp) && all_byte_zero(kp2),
           "the accepted codec accepted one of them");
        MuseKvCache c;
        c.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT, QQ);
        MuseKvSlot sl;
        setup_slot(c, 0, 0, 1, "P4b", &sl);
        std::vector<float> kn(KVD, 0.0f), vn(KVD, 0.0f);
        kn[7] = INFINITY;
        const Res r = try_pack(c, sl, kn.data(), vn.data(), 1);
        std::vector<float> kn2(KVD, 0.0f), vn2(KVD, INFINITY);
        c.reset(0);
        setup_slot(c, 0, 0, 1, "P4c", &sl);
        const Res r2 = try_pack(c, sl, kn2.data(), vn2.data(), 1);
        ok("P4b/P4c an inf or NaN on EITHER plane is refused before a byte is written and poisons until reset - and "
           "both planes are still the zero fill, so no non-finite value reached either one",
           !r.ok() && c.poisoned && !r2.ok() && std::strstr(r2.why(), muse_blk_gap_kv_pack) != nullptr &&
               all_byte_zero(device_bytes(c.k[0], (size_t) c.ring_rows * Q8_ROW)) &&
               all_byte_zero(device_bytes(c.v[0], (size_t) c.ring_rows * Q8_ROW)),
           r.ok() ? "it packed an inf row" : (r2.ok() ? "it packed an inf V row" : r.msg));
        CK(hipDeviceSynchronize());
    }

    {   // P5/P5b/P5c: the real partial pair - the K plane's write completed and the V plane's never did.
        MuseKvCache c;
        c.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT, QQ);
        c.test_fault_pack = 2;
        const int rows = 3;
        const std::vector<float> k = src_rows(rows, KVD, 70, 0, 0), v = src_rows(rows, KVD, 71, 0, 1);
        MuseKvSlot sl;
        setup_slot(c, 0, 0, rows, "P5", &sl);
        const Res r = try_pack(c, sl, k.data(), v.data(), rows);
        ok("P5 a partial pair (K wrote, V never completed) is a refusal, not a half-batch: poisoned, and the reason says "
           "which plane stopped", !r.ok() && c.poisoned && std::strstr(r.why(), "K plane wrote") != nullptr,
           r.ok() ? "it published a half batch" : r.msg);
        ok("P5b the rows are not committed and not readable: advance does not pair and the read is refused", [&]() {
            const Res ra = try_advance(c, 0, rows);
            __half * a = nullptr, * b = nullptr;
            const Res rd = try_decode(c, sl, &a, &b);
            return !ra.ok() && !rd.ok();
        }(), "a partial pair was committed or decoded");
        c.reset(0);
        c.test_fault_pack = 0;
        MuseKvSlot sl2;
        setup_slot(c, 0, 0, rows, "P5c", &sl2);
        setup_pack(c, sl2, k.data(), v.data(), rows, "P5c");
        std::vector<long long> dst5((size_t) rows);
        for (long long r = 0; r < rows; ++r) dst5[(size_t) r] = r;
        ok("P5c after reset the same batch packs clean and matches the accepted codec - the fault seam leaves nothing "
           "stuck behind it",
           device_bytes(c.k[0], (size_t) c.ring_rows * Q8_ROW) ==
               accepted_explicit(musekv::KvMode::Q8Both, false, k, v, dst5, c.ring_rows, KVD) &&
               device_bytes(c.v[0], (size_t) c.ring_rows * Q8_ROW) ==
                   accepted_explicit(musekv::KvMode::Q8Both, true, k, v, dst5, c.ring_rows, KVD),
           "bytes differ from the accepted codec after the reset");
        CK(hipDeviceSynchronize());
    }

    {   // P6: a batch larger than this cache's admission is refused with the numbers named - its staging tail cannot
        // hold it, and writing it short is the silent corruption this check exists for.
        MuseKvCache c;
        c.init_bounded(1, SEQ, KVD, std::vector<bool>{true}, WA, ADMIT, QQ);
        const int rows = ADMIT + 1;
        const std::vector<float> k((size_t) rows * KVD, 1.0f), v((size_t) rows * KVD, 2.0f);
        MuseKvSlot sl;
        setup_slot(c, 0, 0, ADMIT, "P6", &sl);
        const Res r = try_pack(c, sl, k.data(), v.data(), rows);
        ok("P6 a batch bigger than the admission is refused by the pack with both numbers named, and the plane it "
           "would have written is still the zero fill - writing it short is the silent corruption this refuses",
           !r.ok() && std::strstr(r.why(), muse_blk_gap_kv_pack) != nullptr &&
               std::strstr(r.why(), std::to_string(ADMIT).c_str()) != nullptr &&
               std::strstr(r.why(), std::to_string(rows).c_str()) != nullptr &&
               all_byte_zero(device_bytes(c.k[0], (size_t) c.ring_rows * Q8_ROW)) &&
               all_byte_zero(device_bytes(c.v[0], (size_t) c.ring_rows * Q8_ROW)),
           r.ok() ? "it wrote past the admission" : r.msg);
        CK(hipDeviceSynchronize());
    }

    {   // P7/P7b/P7c: the f16 route stays the f16 route, and the typed entry points refuse a cache they do not serve.
        // The r1 verdict's first finding was that the fixture used pack_planes as the f16 write route. Production
        // never does - the block converts an f16 batch into the slot's own pack addresses - and pack_planes'
        // validation word exists only on a cache with a quantized plane, so the two facts had been tested through each
        // other. Here the f16 cache is written the way its own production route writes it, and refuses the typed pack
        // by name rather than writing through a path with no verdict to read back.
        MuseKvCache f;
        f.init_bounded(NL, SEQ, KVD, swa, WA, ADMIT);   // no plane argument at all: the accepted default
        ok("P7 an f16/f16 bounded cache owns no read scratch, no decode depth and no pack validation word, its note "
           "says nothing about q8_0, and bytes() is the accepted f16 figure - nothing in the f16 route grew for the "
           "quantized route's sake",
           !f.quantized() && !f.dq_k && !f.dq_v && !f.pack_flag && f.decode_rows == 0 &&
               f.bytes() == 3 * WA * 2 * F16_ROW + 1 * SEQ * 2 * F16_ROW + 2 * f.ws_rows * F16_ROW &&
               f.bytes_note().find("q8") == std::string::npos,
           "bytes=" + std::to_string(f.bytes()) + " pack_flag=" + (f.pack_flag ? std::string("set") : std::string("null")));
        const int rows = 3;
        const std::vector<float> k = src_rows(rows, KVD, 0, 0, 0), v = src_rows(rows, KVD, 0, 0, 1);
        MuseKvSlot sl;
        setup_slot(f, 0, 0, rows, "P7", &sl);
        {   const Res r = try_pack(f, sl, k.data(), v.data(), rows);
            ok("P7b the typed pack entry point REFUSES this cache by name instead of writing it: no null dereference, "
               "no silently skipped validation, and the reason names both realized plane types",
               !r.ok() && std::strstr(r.why(), muse_blk_gap_kv_route) != nullptr &&
                   std::strstr(r.why(), "K=f16") != nullptr && std::strstr(r.why(), "V=f16") != nullptr,
               r.ok() ? "pack_planes served a cache with no quantized plane" : r.msg); }
        ok("P7c that refusal wrote nothing and stuck nothing: the cache is unpoisoned with its row count unmoved, its "
           "plane still the zero fill, and the SAME slot writes, reads in place and publishes the accepted way "
           "afterwards, with both planes' bytes equal to the accepted f16 conversion at 128 B/row", [&]() {
            if (f.poisoned || f.filled[0] != 0) return false;
            const size_t plane_b = (size_t) f.ring_rows * (size_t) F16_ROW;
            if (!all_byte_zero(device_bytes(f.k[0], plane_b))) return false;
            setup_f16_write(f, sl, k.data(), v.data(), rows, "P7c");
            __half * kr = nullptr, * vr = nullptr;
            setup_decode(f, sl, &kr, &vr, "P7c");
            if (kr != sl.k_read || vr != sl.v_read) return false;   // no scratch, no copy: served in place
            setup_advance(f, 0, rows, "P7c");
            const std::vector<long long> rm = map_ring(f.ring_rows, rows);
            const std::vector<uint8_t> got = device_bytes(f.k[0], plane_b);
            if (got != accepted_rows(musekv::KvMode::F16, false, rm, 0, KVD)) return false;
            return device_bytes(f.v[0], plane_b) == accepted_rows(musekv::KvMode::F16, true, rm, 0, KVD);
        }(), "the accepted f16 write route could not write, read in place and publish this batch, or its bytes are not "
             "the accepted f16 conversion at f16 row bytes");
    }

    {   // P8: the control route's cache is refused by the typed pack too - it has neither the bounded state nor a
        // validation word, so the entry point that owns one refuses rather than behaving as if it had both.
        MuseKvCache ctl;
        ctl.init(1, SEQ, KVD);
        MuseKvSlot csl;
        setup_slot(ctl, 0, 0, 1, "P8", &csl);
        const std::vector<float> k(1 * KVD, 1.0f), v(1 * KVD, 2.0f);
        const Res r = try_pack(ctl, csl, k.data(), v.data(), 1);
        ok("P8 a full-history (control-route) cache asked to use the typed pack refuses with the pack gap and its own "
           "named reason, poisons nothing, and its rows are still the zero fill it was allocated as",
           !r.ok() && std::strstr(r.why(), muse_blk_gap_kv_pack) != nullptr &&
               std::strstr(r.why(), "bounded cache") != nullptr && !ctl.poisoned && ctl.filled[0] == 0 &&
               all_byte_zero(device_bytes(ctl.k[0], (size_t) ctl.capacity * F16_ROW)),
           r.ok() ? "it packed through the typed route on the control cache" : r.msg);
        CK(hipDeviceSynchronize());
    }

    // ---- R: row identity is the schedule's business, not the plane type's -------------------------------------
    {
        const int W2 = 8, AD2 = 3, SEQ2 = 60;
        std::vector<bool> mix = {true, true, false};
        MuseKvCache a, b;
        a.init_bounded((int) mix.size(), SEQ2, KVD, mix, W2, AD2, MuseKvPlanes{});
        b.init_bounded((int) mix.size(), SEQ2, KVD, mix, W2, AD2, QQ);
        const int steps[] = {3, 3, 3, 1, 1, 3, 2, 3, 3, 1};   // 23 rows: three ring lapses, straddles and one-pasts
        const int NL2 = (int) mix.size();
        int pos = 0;
        bool walked = true;
        std::string differ;
        for (int step = 0; step < 10 && differ.empty(); ++step) {
            // A step counts only when every layer of BOTH caches has written and advanced, and the caches' own row
            // counts say so. r1 broke only the inner loop on a refusal and still advanced `pos`, which could book a
            // step neither cache had written as coverage (r1 verdict, finding 1's second item).
            for (int layer = 0; layer < NL2 && differ.empty(); ++layer) {
                MuseKvSlot sa, sb;
                const Res ra = try_slot(a, layer, pos, steps[step], &sa);
                const Res rb = try_slot(b, layer, pos, steps[step], &sb);
                if (ra.ok() != rb.ok()) {
                    differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                             ": slot accepted for one plane type and refused for the other";
                    break;
                }
                if (!ra.ok()) {
                    differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                             ": this schedule is not supposed to refuse, and a refusal must not be walked past: " +
                             ra.msg;
                    break;
                }
                if (sa.pbase_attn != sb.pbase_attn || sa.read_rows != sb.read_rows) {
                    differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                             ": read extent differs f16=" + std::to_string(sa.read_rows) +
                             " q8=" + std::to_string(sb.read_rows);
                    break;
                }
                const std::vector<float> k = src_rows(steps[step], KVD, pos, layer, 0), v = src_rows(steps[step], KVD, pos, layer, 1);
                // Two write routes, because production has two: the f16 cache is written the way the accepted block
                // writes it (the slot's pack addresses, no typed pack), the quantized cache through the typed pack.
                const Res wa = try_f16_write(a, sa, k.data(), v.data(), steps[step]);
                if (!wa.ok()) {
                    differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                             ": the f16 cache's own write route failed: " + wa.msg;
                    break;
                }
                const Res wb = try_pack(b, sb, k.data(), v.data(), steps[step]);
                if (!wb.ok()) {
                    differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                             ": the quantized cache refused its pack: " + wb.msg;
                    break;
                }
                {   // The read side of the same step: an f16 plane is handed to attention where it lies, a quantized
                    // plane is decoded into the scratch first. Both are the span the published rule selects.
                    __half * ka = nullptr, * va = nullptr, * kb = nullptr, * vb = nullptr;
                    setup_decode(a, sa, &ka, &va, "R1");
                    setup_decode(b, sb, &kb, &vb, "R1");
                    if (ka != sa.k_read || va != sa.v_read) {
                        differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                                 ": the f16 cache's read is no longer in place";
                        break;
                    }
                    if (!kb || !vb || kb == sb.k_read || b.dq_k != kb || b.dq_v != vb) {
                        differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                                 ": the quantized cache's read did not come from its own decode scratch";
                        break;
                    }
                }
                const Res aa = try_advance(a, layer, steps[step]);
                if (!aa.ok()) {
                    differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                             ": the f16 cache's advance refused: " + aa.msg;
                    break;
                }
                const Res ab = try_advance(b, layer, steps[step]);
                if (!ab.ok()) {
                    differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                             ": the quantized cache's advance refused: " + ab.msg;
                    break;
                }
            }
            if (!differ.empty()) { walked = false; break; }
            for (int layer = 0; layer < NL2; ++layer) {
                if (a.filled[layer] != pos + steps[step] || b.filled[layer] != pos + steps[step]) {
                    differ = "step " + std::to_string(step) + " layer " + std::to_string(layer) +
                             ": the caches report " + std::to_string(a.filled[layer]) + " and " +
                             std::to_string(b.filled[layer]) + " rows, not the " + std::to_string(pos + steps[step]) +
                             " this step ends at - a step is not coverage until the rows are published";
                    break;
                }
            }
            if (!differ.empty()) { walked = false; break; }
            pos += steps[step];
        }
        ok("R1 every slot/advance decision, refusal reason and read extent is IDENTICAL between an f16 walk and a q8_0 "
           "walk of one geometry (10 batches x 3 layers: three ring lapses, straddles, one-past), and no step is "
           "counted until both caches' own per-layer row counts confirm it (no phantom coverage)",
           differ.empty() && walked && pos == 23 && a.filled == b.filled &&
               (int) a.filled.size() == NL2 && a.filled[(size_t) 0] == 23, differ);
        {   // R1b: the refusal a schedule cannot avoid - writing past the run's bound - is the SAME text on both
            // caches. A quantized plane that priced a row cheaper must not widen what a step may write. The walk
            // itself never refuses, so this deliberate over-bound ask is what pins the refusal wording.
            std::string msg_a, msg_b;
            MuseKvSlot sa2, sb2;
            try { a.slot(2, 23, 38, 0, &sa2); } catch (const std::exception & e) { msg_a = e.what(); }
            try { b.slot(2, 23, 38, 0, &sb2); } catch (const std::exception & e) { msg_b = e.what(); }
            ok("R1b an over-bound batch (rows 23..60 against a declared bound of 60) is refused by both caches with "
               "the identical reason that names the range and the bound, so a cheaper plane buys no extra range",
               !msg_a.empty() && msg_a == msg_b &&
                   std::strstr(msg_a.c_str(), "rows 23..60") != nullptr &&
                   std::strstr(msg_a.c_str(), "bound 60") != nullptr,
               msg_a.empty() ? "the over-bound ask was accepted" : (msg_a + " / " + msg_b));
        }
        ok("R3 a quantized cache's bytes did not grow across the walk - no full-length f16 copy is built behind it, and "
           "the scratch depth is still the geometry's own deepest read",
           b.bytes() == 2 * W2 * 2 * Q8_ROW + 1 * SEQ2 * 2 * Q8_ROW + 2 * b.ws_rows * Q8_ROW +
                            2 * SEQ2 * KVD * 2 && b.decode_rows == SEQ2,
           "bytes=" + std::to_string(b.bytes()));
        {   // R2: rewind legality is decided by rows and the PHYSICAL high-water, never by bytes or by plane type.
            // This geometry: 23 rows committed (physical high-water 23), ring 8, file window 8. The floor the media
            // carries is phys_hw - ring_rows = 15, and a rewind to p0 is legal only when the window a query at p0
            // needs - [p0-(window-1), p0] - starts at or after that floor, so p0 >= 15 + 7 = 22. rewind(22) is
            // therefore legal, rewind(21) and rewind(15) are not, and the floor survives the legal rewind (the rows
            // it overwrote stay overwritten), so the second ask at 15 refuses in the SAME words as the first.
            std::string w_full_a, w_full_b, w15a, w15b, w22a, w22b, w21a, w21b, w15c, w15d;
            const bool fa = a.rewind(23, &w_full_a), fb = b.rewind(23, &w_full_b);
            const bool xa = a.rewind(15, &w15a), xb = b.rewind(15, &w15b);
            const bool ya = a.rewind(22, &w22a), yb = b.rewind(22, &w22b);
            const bool za = a.rewind(21, &w21a), zb = b.rewind(21, &w21b);
            const bool ca = a.rewind(15, &w15c), cb = b.rewind(15, &w15d);
            ok("R2 rewind-to-end, an ask below the floor, one exactly at the lowest legal position, one row below it "
               "and the first ask again are decided the same way on both plane types, with the same reason text each "
               "time and the floor stated as the media's own (phys_hw 23 - ring 8)",
               fa && fb && !xa && !xb && ya && yb && !za && !zb && !ca && !cb &&
                   w_full_a.empty() && w_full_b.empty() && w22a.empty() && w22b.empty() &&
                   w15a == w15b && w15c == w15d && w15a == w15c &&
                   std::strstr(w15b.c_str(), "retained floor is 15") != nullptr &&
                   std::strstr(w15b.c_str(), "physical high-water 23") != nullptr &&
                   std::strstr(w21b.c_str(), "retained floor is 15") != nullptr &&
                   a.filled == b.filled && a.filled[0] == 22,
               "f16=" + std::to_string(fa) + "/" + std::to_string(xa) + "/" + std::to_string(ya) + "/" +
               std::to_string(za) + "/" + std::to_string(ca) + " q8=" + std::to_string(fb) + "/" +
               std::to_string(xb) + "/" + std::to_string(yb) + "/" + std::to_string(zb) + "/" +
               std::to_string(cb) + " | " + w15b + " | " + w21b);
        }
        {   // R4: one cache's poison does not cross into another (request isolation at the cache level), and reset
            // zeroes every region a reader can reach. Both caches sit at position 22 after R2, so the slot is
            // continuous and the ONLY thing that can refuse is the injected fault.
            const int at = b.filled[0];
            b.test_fault_pack = 1;
            MuseKvSlot sb;
            setup_slot(b, 0, at, 1, "R4", &sb);
            const std::vector<float> k(1 * KVD, 1.0f), v(1 * KVD, 1.0f);
            const Res r = try_pack(b, sb, k.data(), v.data(), 1);
            MuseKvSlot sa;
            const Res other = try_slot(a, 0, at, 1, &sa);
            ok("R4 an injected rejection poisons THIS cache only - another cache's runs are unaffected (an f16 slot at "
               "the same position still serves)", !r.ok() && b.poisoned && other.ok() && !a.poisoned,
               r.ok() ? "the fault did not fire" : r.msg);
            b.reset(0);
            b.test_fault_pack = 0;
            const std::vector<uint8_t> z = device_bytes(b.k[0], (size_t) b.ring_rows * Q8_ROW);
            ok("R4b reset zeroes a quantized plane's codes AND its scales, so a row nobody wrote reads as zero rather "
               "than as another run's codes against this run's scales", all_byte_zero(z), "a byte survived the reset");
            const std::vector<uint8_t> zc = device_bytes(b.ws_k, (size_t) b.ws_rows * Q8_ROW);
            const std::vector<uint8_t> zd = device_bytes(b.dq_k, (size_t) b.decode_rows * KVD * 2);
            ok("R4c ...and the staging buffer's codes and scales too, and the read scratch, and the cache is askable "
               "again with its read-depth statistics cleared (a fresh sequence reads zeros everywhere a reader can "
               "reach - never the poisoned batch's bytes or its decode)",
               all_byte_zero(zc) && all_byte_zero(zd) && !b.poisoned && b.decode_peak_rows == 0,
               "staging or the scratch kept the poisoned batch's bytes");
            CK(hipDeviceSynchronize());
        }
    }

    // ---- G: the file's OWN geometry (r1 verdict, finding 5) ---------------------------------------------------
    // Everything above runs at a miniature geometry because a miniature is where a hand-written row map can be checked
    // by eye. That is also its limit: at a 16-row ring in a 200-row cache, a wrong row index, a wrong scale-region base
    // or a stale neighbour has to be unlucky to land on a row whose bytes happen to match. This block uses the numbers
    // this file actually runs with - a 2048-row window, 512-row admission, 4096-row bound, 256-wide planes - and builds
    // every expectation from `map_ring`/`map_full`/`map_staging` rather than writing any position down, so the ring's
    // second lap (positions 2048..4095 replacing 0..2047) is covered by the same rule as its first. With the 4096
    // bound pinned - the ceiling this ticket must not raise - a THIRD lap is out of reach of any admitted run, so
    // "fully wrapped" here means the state at pbase 4096, where every one of the 2048 ring rows has been written twice
    // and holds only its latest position. That state, the first lap's overwrite, the read that spans the wrap and the
    // bound refusal just past it are what is asserted. Every expectation below is rebuilt from ABSOLUTE positions
    // (r3 verdicts 3 and 4): the source table tags every row with its position, layer and plane, and the decode
    // expectations come from those absolutes through the accepted codec - so a wrong row shows up as wrong
    // bytes, never as the same bytes by coincidence (r2's hashed table rendered positions 1 and 76 alike).
    {
        const int GW = 2048, GADMIT = 512, GCAP = 4096, GKVD = 256;
        const long long GR8 = (long long) GKVD + ((long long) GKVD / 32LL) * 2LL;   // 256 codes + 8 scales of 2 B
        const long long GR16 = (long long) GKVD * 2LL;                              // 256 halves
        const size_t gk_b = (size_t) GW * (size_t) GR8, gf_b = (size_t) GCAP * (size_t) GR8;
        const size_t gfk_b = (size_t) GW * (size_t) GR16, gfkf_b = (size_t) GCAP * (size_t) GR16;
        // ws_rows = min(cap-1, window-1) + admit = 2047 + 512 = 2559 at THIS geometry (init_bounded's rule);
        // the same 2559 recurs in every helper call below because every cache in this block shares it.
        const size_t wsq_b = (size_t) 2559 * (size_t) GR8, wsf_b = (size_t) 2559 * (size_t) GR16;
        std::vector<bool> gswa = {true, true, false};   // two windowed + one full-attention, the file's pattern
        g_src = &gsrc_at;

        // ---- G1: the geometry the cache realizes, and the byte plan that goes with it ----------------------------
        MuseKvCache gq, gf;
        gq.init_bounded(3, GCAP, GKVD, gswa, GW, GADMIT, QQ);
        gf.init_bounded(3, GCAP, GKVD, gswa, GW, GADMIT, FQ);
        ok("G1 the real geometry realizes the published numbers - ring 2048, staging 2047+512 = 2559, read scratch "
           "4096 rows (the deeper of the bound and the staging depth), the declared bound 4096, both plane widths, and "
           "the mixed pairing holding scratch for its ONE quantized plane only",
           gq.ring_rows == GW && gq.ws_rows == 2559 && gq.decode_rows == GCAP && gq.seq_bound == GCAP &&
               gq.admit_rows == GADMIT && gq.k_row_bytes == GR8 && gq.v_row_bytes == GR8 &&
               gf.k_row_bytes == GR16 && gf.v_row_bytes == GR8 && gf.decode_rows == GCAP && gf.dq_k == nullptr &&
               gf.dq_v != nullptr && gq.dq_k != nullptr && gq.dq_v != nullptr,
           "ring=" + std::to_string(gq.ring_rows) + " ws=" + std::to_string(gq.ws_rows) +
               " dq=" + std::to_string(gq.decode_rows) + " fq-dqk=" + std::string(gf.dq_k ? "set" : "null"));
        {   // Every figure below is DERIVED from the pinned geometry (a 2048-row ring for each of the two
            // windowed layers, one 4096-row full-history plane of each kind, staging = the full visible prefix plus
            // one admitted batch, scratch = one f16 plane per QUANTIZED plane) - and every label prints FROM the
            // derived numbers, because this block's r2 arithmetic carried a hand-typed typo (8192*272 stated as
            // 2225664; it is 2228224) that no hand-typed label could catch. The two totals stay pinned by hand ON
            // PURPOSE: they stayed right in r2 while the per-plane parts were wrong, so they cross-check the parts.
            const long long G_RET = 2LL * GW + GCAP;                 // retained rows of EACH plane class mix
            const long long G_WS = (long long) (GW - 1) + GADMIT;    // staging: full visible prefix + one batch
            const long long QQ_RET = G_RET * GR8, QQ_STG = G_WS * GR8, QQ_DQ = (long long) GCAP * GKVD * 2LL;
            const long long FQ_RET_K = G_RET * GR16, FQ_RET_V = QQ_RET;
            const long long FQ_STG_K = G_WS * GR16, FQ_STG_V = QQ_STG;
            const long long QQ_TOTAL = 2LL * (QQ_RET + QQ_STG + QQ_DQ);
            const long long FQ_TOTAL = FQ_RET_K + FQ_RET_V + FQ_STG_K + FQ_STG_V + QQ_DQ;
            ok(("G1b q8_0/q8_0 at this geometry costs 2 x " + std::to_string(QQ_RET) + " retained + 2 x " +
                std::to_string(QQ_STG) + " staging + 2 x " + std::to_string(QQ_DQ) + " scratch = " +
                std::to_string(QQ_TOTAL) + " bytes, and bytes() states the same pinned total 10042848").c_str(),
               gq.bytes() == 10042848LL && QQ_TOTAL == 10042848LL && QQ_RET == 2228224LL && QQ_STG == 696048LL &&
                   QQ_DQ == 2097152LL,
               "bytes=" + std::to_string(gq.bytes()) + " derived_total=" + std::to_string(QQ_TOTAL) +
                   " retained=" + std::to_string(QQ_RET));
            ok(("G1c f16 K with q8_0 V costs K's f16 retained and staging (" + std::to_string(FQ_RET_K) + " + " +
                std::to_string(FQ_STG_K) + ") PLUS V's codes-and-scales (" + std::to_string(FQ_RET_V) + " + " +
                std::to_string(FQ_STG_V) + ") and pays scratch for its ONE quantized plane only (" +
                std::to_string(QQ_DQ) + ") = " + std::to_string(FQ_TOTAL) +
                " bytes, and bytes() states the same pinned total 10525936").c_str(),
               gf.bytes() == 10525936LL && FQ_TOTAL == 10525936LL && FQ_RET_K == 4194304LL &&
                   FQ_STG_K == 1310208LL, "bytes=" + std::to_string(gf.bytes()));
            MuseConfig gc;
            gc.n_layer = 3; gc.n_embd = 4096; gc.n_ff = 12288; gc.n_vocab = 65536; gc.n_ctx_train = GCAP;
            gc.n_head = 32; gc.n_head_kv = 2; gc.head_dim = 128;   // kv_dim 256, the file's width
            gc.is_swa = gswa; gc.n_swa = GW;
            const MuseBoundedNeed nq = muse_bounded_need(gc, GCAP, 1, GADMIT, "a real-geometry q8_0/q8_0 run", QQ);
            const MuseBoundedNeed nf = muse_bounded_need(gc, GCAP, 1, GADMIT, "a real-geometry f16/q8_0 run", FQ);
            ok("G1d the estimator charges the SAME per-plane figures the two caches realized at the same geometry - "
               "ring rows, staging rows, scratch depth, both row widths, retained and staging split per plane - so a "
               "run's admission ask and its own cache cannot disagree about what q8_0 costs",
               nq.ring_rows == gq.ring_rows && nq.ws_rows == gq.ws_rows && nq.decode_rows == gq.decode_rows &&
                   nq.nswa == 2 && nq.nfull == 1 && nq.stage_rows == GADMIT &&
                   nq.k_row_bytes == GR8 && nq.v_row_bytes == GR8 &&
                   nq.retained_k_b == QQ_RET && nq.retained_v_b == QQ_RET && nq.staging_k_b == QQ_STG &&
                   nq.staging_v_b == QQ_STG && nq.decode_b == 2 * QQ_DQ &&
                   nq.retained_b + nq.staging_b + nq.decode_b == gq.bytes() &&
                   nf.retained_k_b == FQ_RET_K && nf.retained_v_b == FQ_RET_V && nf.staging_k_b == FQ_STG_K &&
                   nf.staging_v_b == FQ_STG_V && nf.decode_b == QQ_DQ &&
                   nf.retained_b + nf.staging_b + nf.decode_b == gf.bytes(),
               "qq retained=" + std::to_string(nq.retained_k_b) + "/" + std::to_string(QQ_RET) +
                   " staging=" + std::to_string(nq.staging_b) + " scratch=" + std::to_string(nq.decode_b) +
                   " vs cache " + std::to_string(gq.bytes()));
        }

        // ---- G2/G3: one walk of ten batches through both ring laps, both caches, all three layers -----------------
        // Four 512-row batches fill the first lap exactly (pbase 2048); two 8-row batches straddle the wrap; then three
        // 512-row batches and a 496-row batch fill the second lap to the bound. The step sizes are chosen so the fast
        // path, the staged path, a batch ending EXACTLY at ring_rows, the largest batch the admission allows, and the
        // last row the bound admits all appear.
        {
            const int steps[] = {512, 512, 512, 512, 8, 8, 512, 512, 512, 496};
            const int NSTEP = (int) (sizeof(steps) / sizeof(steps[0]));
            auto dev_half = [](__half * base, size_t n) {
                std::vector<__half> h(n);
                CK(hipMemcpy(h.data(), base, n * sizeof(__half), hipMemcpyDeviceToHost));
                return h;
            };
            // An f16 plane's rows, checked against the accepted header's OWN f32->f16 contract applied to the position
            // this fixture's map says each row holds, at the layer whose tag the row carries. A quantized plane's
            // rows go through `decoded_rows_match`.
            auto f16_span_bad = [&](const __half * got, const std::vector<long long> & pos_of_row, int n,
                                    int layer, int is_v) -> long long {
                for (int r = 0; r < n; ++r)
                    for (int d = 0; d < GKVD; ++d) {
                        const long long p = pos_of_row[(size_t) r];
                        const float want = p >= 0 ? g_src(p, layer, is_v, d) : 0.0f;
                        if (half_bits(got[(size_t) r * GKVD + d]) != musekv::f32_to_half_bits(want))
                            return (long long) r * GKVD + d;
                    }
                return -1;
            };
            auto diff_plane = [&](const std::string & what, void * base, size_t bytes,
                                  const std::vector<uint8_t> & want) {
                const std::vector<uint8_t> got = device_bytes(base, bytes);
                const long long d = first_diff(got, want);
                ok(what.c_str(), d < 0, d < 0 ? std::string() : "first differing byte at offset " + std::to_string(d));
            };
            std::string bad_q, bad_f;
            int pos_q = 0, pos_f = 0;
            for (int which_cache = 0; which_cache < 2; ++which_cache) {
                MuseKvCache & kv = which_cache ? gf : gq;
                const musekv::KvMode mode = which_cache ? musekv::KvMode::F16KQ8V : musekv::KvMode::Q8Both;
                const size_t ring_k_bytes = which_cache ? gfk_b : gk_b;
                int pos = 0;
                std::string & bad = which_cache ? bad_f : bad_q;
                for (int i = 0; i < NSTEP && bad.empty(); ++i) {
                    const int rows = steps[i];
                    for (int layer = 0; layer < 3 && bad.empty(); ++layer) {
                        MuseKvSlot sl;
                        const Res rs = try_slot(kv, layer, pos, rows, &sl);
                        if (!rs.ok()) { bad = "batch " + std::to_string(i) + " layer " + std::to_string(layer) +
                                             ": slot refused: " + rs.msg; break; }
                        // The published rule, recomputed here from the geometry instead of read back from the cache.
                        const int prefix = pos < GW - 1 ? pos : GW - 1;
                        const bool staged = gswa[(size_t) layer] && (long long) pos + rows > (long long) GW;
                        const int want_attn = gswa[(size_t) layer] ? (staged ? prefix : pos) : pos;
                        const int want_read = gswa[(size_t) layer] ? (staged ? prefix + rows : pos + rows)
                                                                   : pos + rows;
                        if (sl.pbase_attn != want_attn || sl.read_rows != want_read) {
                            bad = "batch " + std::to_string(i) + " layer " + std::to_string(layer) +
                                  ": the slot publishes pbase_attn " + std::to_string(sl.pbase_attn) +
                                  " read_rows " + std::to_string(sl.read_rows) + ", the rule says " +
                                  std::to_string(want_attn) + " and " + std::to_string(want_read);
                            break;
                        }
                        const std::vector<float> k = src_rows(rows, GKVD, pos, layer, 0),
                                                  v = src_rows(rows, GKVD, pos, layer, 1);
                        // The straddle: the ring must be untouched while the batch lives only in staging.
                        std::vector<uint8_t> ring_k_before, ring_v_before;
                        const bool grab = i == 4 && layer == 0;
                        if (grab) {
                            ring_k_before = device_bytes(kv.k[0], ring_k_bytes);
                            ring_v_before = device_bytes(kv.v[0], gk_b);
                        }
                        const Res rp = try_pack(kv, sl, k.data(), v.data(), rows);
                        if (!rp.ok()) { bad = "batch " + std::to_string(i) + " layer " + std::to_string(layer) +
                                             ": pack refused: " + rp.msg; break; }
                        __half * ko = nullptr, * vo = nullptr;
                        const Res rd = try_decode(kv, sl, &ko, &vo);
                        if (!rd.ok()) { bad = "batch " + std::to_string(i) + " layer " + std::to_string(layer) +
                                             ": decode refused: " + rd.msg; break; }
                        if (grab) {
                            // G3: pbase 2048 with 8 rows. The visible prefix is the full 2047 rows (absolutes 1..2047),
                            // this batch's absolutes 2048..2055 sit behind them, and the ring still holds ONLY the
                            // first lap until advance(). `ws_start` is 0, so decode row r is staging row r. The
                            // expectations are rebuilt from those ABSOLUTE POSITIONS through the accepted codec, not
                            // read back out of the staging bytes (r3 verdict 4).
                            const std::vector<long long> sm = map_staging(2559, 2048, rows, GW);
                            const std::vector<uint8_t> wsk = device_bytes(kv.ws_k, which_cache ? wsf_b : wsq_b);
                            const long long dv = decoded_rows_match(dev_half(kv.dq_v, (size_t) sl.read_rows * GKVD),
                                                                    mode, true, sm, 0, sl.read_rows, GKVD);
                            long long dk = -1;
                            bool k_side_ok = true;
                            if (which_cache == 0)
                                dk = decoded_rows_match(dev_half(kv.dq_k, (size_t) sl.read_rows * GKVD),
                                                        mode, false, sm, 0, sl.read_rows, GKVD);
                            else
                                k_side_ok = ko == sl.k_read && f16_span_bad(dev_half(ko, (size_t) sl.read_rows * GKVD).data(), sm, sl.read_rows, 0, 0) < 0 &&
                                            wsk == accepted_rows(mode, false, sm, 0, GKVD);
                            const bool ring_same = device_bytes(kv.k[0], ring_k_bytes) == ring_k_before &&
                                                   device_bytes(kv.v[0], gk_b) == ring_v_before;
                            ok("G3 the 8-row batch at pbase 2048 (one position past the first lap) is served ENTIRELY "
                               "from staging: its 2047 visible prefix rows plus its own 8 decode to the accepted "
                               "codec's values for absolutes 1..2055 at the published 2055-row span from base 2047, and "
                               "the ring still holds only the first lap - a row of the new batch becomes reachable in "
                               "the ring only when advance() publishes it",
                               sl.pbase_attn == 2047 && sl.read_rows == 2055 && dk < 0 && dv < 0 && k_side_ok &&
                                   ring_same,
                               "pbase_attn=" + std::to_string(sl.pbase_attn) +
                                   " read=" + std::to_string(sl.read_rows) + " K row " + std::to_string(dk) +
                                   " V row " + std::to_string(dv) +
                                   (k_side_ok ? std::string() : " f16 K plane differs") +
                                   (ring_same ? std::string() : std::string(" (the ring moved before the commit)")));
                        }
                        const Res ra = try_advance(kv, layer, rows);
                        if (!ra.ok()) { bad = "batch " + std::to_string(i) + " layer " + std::to_string(layer) +
                                             ": advance refused: " + ra.msg; break; }
                    }
                    if (!bad.empty()) break;
                    pos += rows;
                    if (i == 0 || i == 3 || i == NSTEP - 1) {
                        // G2: the retained planes' FULL byte maps at three states of the ring - part-filled with rows
                        // nobody has reached yet, one full lap, two full laps. The whole plane is compared at its own
                        // depth, so every scale offset in it is under test and not only this batch's. The full-history
                        // class's rows are its absolutes, which no lap changes.
                        // BOTH windowed layers are compared against the SAME position map: their rows are
                        // identical except for the layer tag lane, so one layer's batch landing in its sibling's
                        // plane could not pass (r3 verdict 3's layer-swap negative lives inside the positives).
                        const std::vector<long long> rm = map_ring(GW, pos), fm = map_full(GCAP, pos);
                        const std::string tag = i == 0
                            ? "after one 512-row batch (rows 512..2047 hold nobody's values yet)"
                            : i == 3 ? "at pbase 2048 (first lap complete)"
                                     : "at pbase 4096 (second lap complete: every ring row holds ONLY its latest "
                                       "position, absolutes 2048..4095)";
                        if (which_cache == 0) {
                            cmp_plane(("G2 q8_0/q8_0 windowed ring K plane, layer 0 " + tag).c_str(),
                                      device_bytes(gq.k[0], gk_b), accepted_rows(mode, false, rm, 0, GKVD), GW, GKVD);
                            cmp_plane(("G2 q8_0/q8_0 windowed ring V plane, layer 0 " + tag).c_str(),
                                      device_bytes(gq.v[0], gk_b), accepted_rows(mode, true, rm, 0, GKVD), GW, GKVD);
                            cmp_plane(("G2 q8_0/q8_0 windowed ring K plane, layer 1 (the same positions as layer 0, "
                                       "rows differ only in the layer tag lane) " + tag).c_str(),
                                      device_bytes(gq.k[1], gk_b), accepted_rows(mode, false, rm, 1, GKVD), GW, GKVD);
                            cmp_plane(("G2 q8_0/q8_0 windowed ring V plane, layer 1 " + tag).c_str(),
                                      device_bytes(gq.v[1], gk_b), accepted_rows(mode, true, rm, 1, GKVD), GW, GKVD);
                            cmp_plane(("G2 q8_0/q8_0 full-history K plane " + tag).c_str(),
                                      device_bytes(gq.k[2], gf_b), accepted_rows(mode, false, fm, 2, GKVD), GCAP, GKVD);
                            cmp_plane(("G2 q8_0/q8_0 full-history V plane " + tag).c_str(),
                                      device_bytes(gq.v[2], gf_b), accepted_rows(mode, true, fm, 2, GKVD), GCAP, GKVD);
                        } else {
                            diff_plane("G2 f16-K/q8_0-V windowed ring K plane, layer 0 (f16 bytes) " + tag,
                                       gf.k[0], gfk_b, accepted_rows(mode, false, rm, 0, GKVD));
                            cmp_plane(("G2 f16-K/q8_0-V windowed ring V plane, layer 0 " + tag).c_str(),
                                      device_bytes(gf.v[0], gk_b), accepted_rows(mode, true, rm, 0, GKVD), GW, GKVD);
                            diff_plane("G2 f16-K/q8_0-V windowed ring K plane, layer 1 (f16 bytes; the same positions "
                                       "as layer 0, rows differ only in the layer tag lane) " + tag,
                                       gf.k[1], gfk_b, accepted_rows(mode, false, rm, 1, GKVD));
                            cmp_plane(("G2 f16-K/q8_0-V windowed ring V plane, layer 1 " + tag).c_str(),
                                      device_bytes(gf.v[1], gk_b), accepted_rows(mode, true, rm, 1, GKVD), GW, GKVD);
                            diff_plane("G2 f16-K/q8_0-V full-history K plane (f16 bytes) " + tag,
                                       gf.k[2], gfkf_b, accepted_rows(mode, false, fm, 2, GKVD));
                            cmp_plane(("G2 f16-K/q8_0-V full-history V plane " + tag).c_str(),
                                      device_bytes(gf.v[2], gf_b), accepted_rows(mode, true, fm, 2, GKVD), GCAP, GKVD);
                        }
                    }
                }
                if (which_cache == 0) pos_q = pos; else pos_f = pos;
            }
            ok("G2b all 30 layer-batches of that walk (10 steps x 3 layers) are accepted by both caches with the read extents the "
               "published rule states, both caches end at the bound, and neither one's refusal was walked past (a step "
               "counts only when the cache itself published its rows)",
               bad_q.empty() && bad_f.empty() && pos_q == GCAP && pos_f == GCAP &&
                   gq.filled[0] == GCAP && gq.filled[1] == GCAP && gq.filled[2] == GCAP && gf.filled == gq.filled,
               bad_q.empty() ? (bad_f.empty() ? "row counts disagree" : "f16 K: " + bad_f) : ("q8_0: " + bad_q));

            // ---- G4: the retained floor, the fully-wrapped read, and rewind's rule at this geometry ---------------
            {
                std::string why;
                const bool r1 = gq.rewind(GCAP - 2, &why);   // 4094 needs 2047..4094; 2047 was overwritten by 4095
                ok("G4 a rewind to 4094 after the second lap refuses by naming the retained floor 2048 (physical "
                   "high-water 4096 minus ring 2048), because the window a query at 4094 needs starts at 2047 and that "
                   "row now holds absolute 4095 - at the file's own ring depth, not a miniature one",
                   !r1 && named(why, "retained floor is 2048") && named(why, "physical high-water 4096"),
                   r1 ? "it accepted the rewind" : why);
                const std::vector<uint8_t> ring_k_before = device_bytes(gq.k[0], gk_b);
                const bool r2 = gq.rewind(GCAP - 1, &why);   // 4095 needs 2048..4094, all present
                ok("G4b the lowest legal rewind at this geometry is 4095 and it is accepted: its window starts at 2048, "
                   "the first row the second lap wrote; and a rewind moves only the counts - the media still holds "
                   "exactly the second-lap map it held before the call",
                   r2 && gq.filled[0] == GCAP - 1 && gq.filled[1] == GCAP - 1 && gq.filled[2] == GCAP - 1 &&
                       device_bytes(gq.k[0], gk_b) == ring_k_before,
                   r2 ? "counts=" + std::to_string(gq.filled[0]) : why);
                std::string why2;
                const bool r3 = gq.rewind(GCAP - 3, &why2);
                ok("G4c and the floor did NOT come down with the logical counter: rewinding to 4093 straight after "
                   "rewinding to 4095 still refuses with the same floor 2048 - the row stays overwritten",
                   !r3 && named(why2, "retained floor is 2048"), r3 ? "it accepted" : why2);
                // The fully-wrapped read: one row at 4095 pulls the 2047 visible rows out of a ring whose rows 0..2046
                // now hold absolutes 2048..4094 - the copy starts at ring row 0 and never wraps, which a first-lap
                // cache cannot produce. On the full-history layer the same position asks the scratch for EXACTLY
                // decode_rows (4096) rows, the boundary below which the read is refused rather than truncated.
                const std::vector<long long> sm = map_staging(2559, GCAP - 1, 1, GW);
                const std::vector<uint8_t> ws_k_before = device_bytes(gq.ws_k, wsq_b);
                bool read_ok = true;
                std::string detail;
                for (int layer = 0; layer < 3 && read_ok; ++layer) {
                    MuseKvSlot sl;
                    const Res rs = try_slot(gq, layer, GCAP - 1, 1, &sl);
                    if (!rs.ok()) { detail = "slot layer " + std::to_string(layer) + ": " + rs.msg; read_ok = false; break; }
                    const int want_attn = gswa[(size_t) layer] ? GW - 1 : GCAP - 1;
                    const int want_read = gswa[(size_t) layer] ? GW : GCAP;
                    if (sl.pbase_attn != want_attn || sl.read_rows != want_read) {
                        detail = "layer " + std::to_string(layer) + " published " + std::to_string(sl.pbase_attn) +
                                 "/" + std::to_string(sl.read_rows) + ", the rule says " + std::to_string(want_attn) +
                                 "/" + std::to_string(want_read);
                        read_ok = false; break;
                    }
                    const std::vector<float> k = src_rows(1, GKVD, GCAP - 1, layer, 0), v = src_rows(1, GKVD, GCAP - 1, layer, 1);
                    const Res rp = try_pack(gq, sl, k.data(), v.data(), 1);
                    if (!rp.ok()) { detail = "pack layer " + std::to_string(layer) + ": " + rp.msg; read_ok = false; break; }
                    __half * ko = nullptr, * vo = nullptr;
                    const Res rd = try_decode(gq, sl, &ko, &vo);
                    if (!rd.ok()) { detail = "decode layer " + std::to_string(layer) + " (read_rows " +
                                            std::to_string(sl.read_rows) + " == scratch depth): " + rd.msg;
                                    read_ok = false; break; }
                    if (layer == 0) {
                        const std::vector<__half> gk = dev_half(ko, (size_t) sl.read_rows * GKVD);
                        const std::vector<__half> gv = dev_half(vo, (size_t) sl.read_rows * GKVD);
                        const std::vector<uint8_t> wkb = device_bytes(gq.ws_k, wsq_b);
                        const long long bk = decoded_rows_match(gk, musekv::KvMode::Q8Both, false, sm, 0, sl.read_rows, GKVD);
                        const long long bv = decoded_rows_match(gv, musekv::KvMode::Q8Both, true, sm, 0,
                                                                sl.read_rows, GKVD);
                        read_ok = bk < 0 && bv < 0 && device_bytes(gq.k[0], gk_b) == ring_k_before &&
                                  wkb != ws_k_before;
                        if (!read_ok)
                            detail = "K row " + std::to_string(bk) + ", V row " + std::to_string(bv) +
                                     ", ring unchanged " + std::to_string(device_bytes(gq.k[0], gk_b) == ring_k_before);
                    }
                    const Res ra = try_advance(gq, layer, 1);
                    if (!ra.ok()) { detail = "advance layer " + std::to_string(layer) + ": " + ra.msg;
                                    read_ok = false; break; }
                }
                ok("G4d the read a fully-wrapped ring serves, on all three layers: at pbase 4095 one row pulls the 2047 "
                   "visible rows from ring rows 0..2046 (absolutes 2048..4094, no wrap in the copy) plus its own 4095, "
                   "both planes decode to the accepted codec's values for absolutes 2048..4095 over the published 2048 "
                   "rows from base 2047, the full-history layer asks the scratch for exactly its 4096-row depth and is "
                   "served, and the ring's second-lap map is unchanged by the read",
                   read_ok && gq.filled[0] == GCAP && gq.filled[1] == GCAP && gq.filled[2] == GCAP &&
                       gq.decode_peak_rows == GCAP,
                   detail.empty() ? "counts=" + std::to_string(gq.filled[0]) +
                                    " peak=" + std::to_string(gq.decode_peak_rows) : detail);
                cmp_plane("G4e after that commit the ring's byte map is STILL the second-lap map (rewriting absolute "
                          "4095 over ring row 2047 changed nothing, and no other row moved)",
                          device_bytes(gq.k[0], gk_b), accepted_rows(musekv::KvMode::Q8Both, false,
                                                                     map_ring(GW, GCAP), 0, GKVD), GW, GKVD);
            }

            // ---- G5: the bound and the admission, at the numbers an operator actually hits -------------------------
            // r3 verdict 2: every reason below must be the runtime's OWN text from the branch under test. The slot
            // admission refusal says "block 0 (bounded windowed) would write 513 rows but this cache admits at most
            // 512" (muse_block.hip:696-701); the r2 expectation "a batch of 513 rows" is pack_planes' wording, and a
            // test that expects another function's text passes only by accident. The admission branch is also asked
            // for on caches that can REACH it (on the walked caches the row-count check at :670 refuses first), and
            // every refusal must name its OWN branch and not the other one: a bound refusal that mentioned the
            // admission, or an admission refusal that mentioned the bound, is the wrong-branch failure named here.
            {
                MuseKvSlot sl;
                const Res r1 = try_slot(gq, 0, GCAP, 1, &sl);
                const Res r2 = try_slot(gq, 2, GCAP, 1, &sl);
                ok("G5 one row past the bound is refused on both layer classes with the range, the bound and the "
                   "class named (a windowed layer's refusal and a full-history layer's refusal say which) - and "
                   "neither one mentions the admission cap: the refusal is the planner's instruction, not a device "
                   "fault, and the cache is untouched by it",
                   !r1.ok() && named(r1.msg, "would write rows 4096..4096 past the declared bound 4096") &&
                       named(r1.msg, "bounded windowed layer") && !named(r1.msg, "admits at most") &&
                       !r2.ok() && named(r2.msg, "past the declared bound 4096") &&
                       named(r2.msg, "full-history layer") && !named(r2.msg, "admits at most") &&
                       !gq.poisoned && gq.in_flight[0] == 0 && gq.in_flight[2] == 0 && gq.filled[0] == GCAP,
                   "bound=" + (r1.ok() ? std::string("ACCEPTED") : r1.msg) + " | full=" +
                       (r2.ok() ? std::string("ACCEPTED") : r2.msg));
                {   // The admission branch on its own. Fresh caches at pbase 0, where the only check the ask can
                    // trip is the one under test: 513 rows is INSIDE the bound (513 <= 4096), so only the admission
                    // can be refusing it, and the refusal text must prove that is the branch that spoke.
                    std::vector<bool> one = {true};
                    MuseKvCache ga;
                    ga.init_bounded(1, GCAP, GKVD, one, GW, GADMIT, QQ);
                    const Res a1 = try_slot(ga, 0, 0, GADMIT + 1, &sl);
                    ok("G5b an oversized batch on a windowed layer is refused by the ADMISSION with the runtime's "
                       "own text - block, class, both row counts, the no-split rule and the ring depth are named - "
                       "and it does NOT name the bound; the fresh cache is unpoisoned, holds no batch in flight and "
                       "no staging owner, and every plane and staging buffer is still its init zero fill",
                       !a1.ok() && named(a1.msg, "block 0 (bounded windowed) would write 513 rows") &&
                           named(a1.msg, "this cache admits at most 512") &&
                           named(a1.msg, "oversized batches are refused, not split") &&
                           named(a1.msg, "(ring depth: 2048 rows)") && !named(a1.msg, "past the declared bound") &&
                           !ga.poisoned && ga.in_flight[0] == 0 && ga.filled[0] == 0 && ga.ws_owner == -1 &&
                           all_byte_zero(device_bytes(ga.k[0], gk_b)) && all_byte_zero(device_bytes(ga.v[0], gk_b)) &&
                           all_byte_zero(device_bytes(ga.ws_k, wsq_b)) && all_byte_zero(device_bytes(ga.ws_v, wsq_b)),
                       a1.ok() ? std::string("ACCEPTED") : a1.msg);
                    std::vector<bool> mix = gswa;
                    MuseKvCache gb;
                    gb.init_bounded(3, GCAP, GKVD, mix, GW, GADMIT, QQ);
                    const int warm[] = {512, 512, 512, 512, 512, 512, 512, 508};   // layer 0 to pbase 4092
                    for (int i = 0; i < 8; ++i) {
                        MuseKvSlot s;
                        const int wp = i == 7 ? 3584 : i * 512;
                        setup_slot(gb, 0, wp, warm[i], "G5c warm-up", &s);
                        const std::vector<float> k = src_rows(warm[i], GKVD, wp, 0, 0),
                                                  v = src_rows(warm[i], GKVD, wp, 0, 1);
                        setup_pack(gb, s, k.data(), v.data(), warm[i], "G5c warm-up");
                        setup_advance(gb, 0, warm[i], "G5c warm-up");
                    }
                    const Res a2 = try_slot(gb, 0, GCAP - 4, GADMIT + 1, &sl);   // 4092 + 513: past BOTH limits
                    ok("G5c the admission fires FIRST even when the same ask is ALSO past the bound: block 0 "
                       "genuinely holds 4092 rows, so 4092+513 must refuse by the admission - naming the bound here "
                       "would mean the branch order is not what the runtime states (the admission at :696 precedes "
                       "the bound at :702) - and the refusal poisons nothing and commits nothing",
                       gb.filled[0] == GCAP - 4 && !a2.ok() && named(a2.msg, "would write 513 rows") &&
                           named(a2.msg, "admits at most 512") && !named(a2.msg, "past the declared bound") &&
                           !named(a2.msg, "staging") && !gb.poisoned && gb.in_flight[0] == 0 &&
                           gb.ws_owner == -1 && gb.filled[0] == GCAP - 4,
                       a2.ok() ? std::string("ACCEPTED") : a2.msg);
                    const Res f1 = try_slot(gb, 2, 0, GADMIT + 1, &sl);   // full-history: no admission gate, bound only
                    bool settled = false;
                    if (f1.ok() && sl.pbase_attn == 0 && sl.read_rows == GADMIT + 1) {
                        const std::vector<float> k = src_rows(GADMIT + 1, GKVD, 0, 2, 0),
                                                  v = src_rows(GADMIT + 1, GKVD, 0, 2, 1);
                        setup_pack(gb, sl, k.data(), v.data(), GADMIT + 1, "G5d");
                        setup_advance(gb, 2, GADMIT + 1, "G5d");
                        settled = gb.filled[2] == GADMIT + 1 && !gb.poisoned;
                    }
                    ok("G5d the cap is class-conditional exactly as the code reads: 513 rows on the FULL-HISTORY "
                       "layer - whose only limit is the bound it sits well inside - is ACCEPTED with read_rows 513, "
                       "packs, and publishes 513 retained rows through advance", f1.ok() && settled,
                       f1.ok() ? std::to_string(sl.read_rows) + " settled=" + std::to_string(settled) : f1.msg);
                }
            }

            // ---- G6: the shared staging buffer cannot be written over by a second layer's live batch ---------------
            {   // This needs TWO windowed layers, which a single-layer miniature cannot show.
                std::vector<bool> two = {true, true};
                MuseKvCache gs;
                gs.init_bounded(2, GCAP, GKVD, two, GW, GADMIT, QQ);
                for (int i = 0; i < 4; ++i)
                    for (int layer = 0; layer < 2; ++layer) {
                        MuseKvSlot sl;
                        setup_slot(gs, layer, i * GADMIT, GADMIT, "G6", &sl);
                        const std::vector<float> k = src_rows(GADMIT, GKVD, i * GADMIT, layer, 0);
                        const std::vector<float> v = src_rows(GADMIT, GKVD, i * GADMIT, layer, 1);
                        setup_pack(gs, sl, k.data(), v.data(), GADMIT, "G6");
                        setup_advance(gs, layer, GADMIT, "G6");
                    }
                const std::vector<uint8_t> ring1_before = device_bytes(gs.k[1], gk_b);
                MuseKvSlot s0, s1;
                const Res a = try_slot(gs, 0, GCAP / 2, 8, &s0);   // 2048: staged, staging now owned by block 0
                const std::vector<uint8_t> ws_k_before = device_bytes(gs.ws_k, wsq_b);
                const Res b = try_slot(gs, 1, GCAP / 2, 8, &s1);   // must refuse: block 0's batch is unsettled
                ok("G6 while a staged batch is in flight, another windowed layer's staged slot is REFUSED by name (the "
                   "staged rows are ONE shared buffer, so a second writer there would be indistinguishable from "
                   "ordinary traffic): the refusal copies nothing, poisons nothing, and leaves the other layer askable",
                   a.ok() && !b.ok() && named(b.msg, "shared staging is reserved by block 0") &&
                       named(b.msg, "8-row batch") && !gs.poisoned && gs.in_flight[1] == 0 && gs.ws_owner == 0 &&
                       gs.ws_staged_rows == 8 && device_bytes(gs.ws_k, wsq_b) == ws_k_before &&
                       device_bytes(gs.k[1], gk_b) == ring1_before,
                   a.ok() ? (b.ok() ? "the second slot was ACCEPTED" : b.msg) : a.msg);
                setup_advance(gs, 0, 8, "G6");
                ok("G6b advance() settles the reservation rather than leaking it (a leak would refuse every later "
                   "staged batch forever), so the other layer's identical slot then runs and publishes the same span "
                   "the first layer published at that position",
                   gs.ws_owner == -1 && gs.ws_staged_rows == 0,
                   "ws_owner=" + std::to_string(gs.ws_owner));
                const Res c = try_slot(gs, 1, GCAP / 2, 8, &s1);
                ok("G6c ...and it is accepted at 2047/2055, exactly what block 0 published there",
                   c.ok() && s1.pbase_attn == GW - 1 && s1.read_rows == GW - 1 + 8,
                   c.ok() ? std::to_string(s1.pbase_attn) + "/" + std::to_string(s1.read_rows) : c.msg);
                CK(hipDeviceSynchronize());
            }

            // ---- G7: a row that cannot be represented stops BOTH planes, every time ------------------------------
            {   // Each case starts from a fresh cache and walks to the staged path, because the staging tail is where a
                // half-written batch would be invisible: nothing there is refused by an extent, only by this check.
                const float INF = std::numeric_limits<float>::infinity();
                const float NAN_F = std::numeric_limits<float>::quiet_NaN();
                struct Bad { const char * name; bool bad_k, bad_v; float kval, vval; };
                const Bad cases[] = {
                    {"a NaN in K",                       true,  false, NAN_F, 0.0f },
                    {"a negative infinity in K",         true,  false, -INF,  0.0f },
                    {"an infinity in V",                 false, true,  0.0f,  INF  },
                    {"a NaN in K and an infinity in V together", true, true, NAN_F, -INF },
                };
                for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
                    const Bad & bc = cases[ci];
                    std::vector<bool> one = {true};
                    MuseKvCache gm;
                    gm.init_bounded(1, GCAP, GKVD, one, GW, GADMIT, QQ);
                    for (int i = 0; i < 4; ++i) {
                        MuseKvSlot sl;
                        setup_slot(gm, 0, i * GADMIT, GADMIT, "G7", &sl);
                        const std::vector<float> k = src_rows(GADMIT, GKVD, i * GADMIT, 0, 0);
                        const std::vector<float> v = src_rows(GADMIT, GKVD, i * GADMIT, 0, 1);
                        setup_pack(gm, sl, k.data(), v.data(), GADMIT, "G7");
                        setup_advance(gm, 0, GADMIT, "G7");
                    }
                    const std::vector<uint8_t> ring_k_before = device_bytes(gm.k[0], gk_b);
                    const std::vector<uint8_t> ring_v_before = device_bytes(gm.v[0], gk_b);
                    MuseKvSlot sl;
                    setup_slot(gm, 0, GCAP / 2, 8, "G7", &sl);
                    const std::vector<uint8_t> ws_k_before = device_bytes(gm.ws_k, wsq_b);
                    const std::vector<uint8_t> ws_v_before = device_bytes(gm.ws_v, wsq_b);
                    std::vector<float> k = src_rows(8, GKVD, GCAP / 2, 0, 0), v = src_rows(8, GKVD, GCAP / 2, 0, 1);
                    if (bc.bad_k) k[3 * GKVD + 40] = bc.kval;
                    if (bc.bad_v) v[5 * GKVD + 200] = bc.vval;
                    const Res r = try_pack(gm, sl, k.data(), v.data(), 8);
                    int flag = -1;
                    CK(hipMemcpy(&flag, gm.pack_flag, sizeof(int), hipMemcpyDeviceToHost));
                    __half * xk = nullptr, * xv = nullptr;
                    const bool read_refused = !try_decode(gm, sl, &xk, &xv).ok();
                    const bool adv_refused = !try_advance(gm, 0, 8).ok();
                    const bool slot_refused = !try_slot(gm, 0, GCAP / 2, 1, &sl).ok();
                    const std::vector<float> gk = src_rows(8, GKVD, GCAP / 2, 0, 0), gv = src_rows(8, GKVD, GCAP / 2, 0, 1);
                    const Res good = try_pack(gm, sl, gk.data(), gv.data(), 8);
                    std::string why_rw;
                    const bool rw_refused = !gm.rewind(GCAP / 2, &why_rw);
                    ok((std::string("G7 ") + bc.name + ": the batch is refused BEFORE either plane is written - both "
                        "planes' every row is validated and the verdict read back from the device first - so staging "
                        "and the ring are byte-for-byte what they were, the reject flag the refusal was read from is "
                        "still set, and the cache is poisoned rather than half-written").c_str(),
                       !r.ok() && named(r.msg, muse_blk_gap_kv_pack) &&
                           named(r.msg, "not representable in the selected KV plane types") && gm.poisoned &&
                           device_bytes(gm.ws_k, wsq_b) == ws_k_before &&
                           device_bytes(gm.ws_v, wsq_b) == ws_v_before &&
                           device_bytes(gm.k[0], gk_b) == ring_k_before &&
                           device_bytes(gm.v[0], gk_b) == ring_v_before && flag != 0 && gm.filled[0] == GCAP / 2,
                       r.ok() ? std::string("it packed the batch") : (r.msg + " | ws_k differs at byte " +
                           std::to_string(first_diff(device_bytes(gm.ws_k, wsq_b), ws_k_before)) +
                           ", ws_v at " + std::to_string(first_diff(device_bytes(gm.ws_v, wsq_b), ws_v_before)) +
                           ", flag=" + std::to_string(flag) + ", filled=" + std::to_string(gm.filled[0])));
                    ok((std::string("G7b ") + bc.name + ": the poisoned cache then refuses read, publish, slot, pack "
                        "and rewind - each by its own reason - and the ONLY exit is reset()").c_str(),
                       read_refused && adv_refused && slot_refused && !good.ok() &&
                           named(good.msg, muse_blk_gap_cache_poison) && rw_refused && named(why_rw, "poisoned"),
                       "read=" + std::to_string(read_refused) + " adv=" + std::to_string(adv_refused) +
                           " slot=" + std::to_string(slot_refused) + " pack2=" +
                           (good.ok() ? std::string("ACCEPTED") : good.msg) + " rewind=" +
                           (rw_refused ? why_rw : std::string("ACCEPTED")));
                    gm.reset(0);
                    MuseKvSlot sl2;
                    setup_slot(gm, 0, 0, 8, "G7c", &sl2);
                    const std::vector<float> k2 = src_rows(8, GKVD, 0, 0, 0), v2 = src_rows(8, GKVD, 0, 0, 1);
                    setup_pack(gm, sl2, k2.data(), v2.data(), 8, "G7c");
                    cmp_plane((std::string("G7c ") + bc.name +
                               ": after reset the cache is fully askable again, and its fresh rows are the accepted "
                               "codec's bytes for absolutes 0..7 over a plane of zeros").c_str(),
                               device_bytes(gm.k[0], gk_b),
                               accepted_rows(musekv::KvMode::Q8Both, false, map_ring(GW, 8), 0, GKVD), GW, GKVD);
                    CK(hipMemcpy(&flag, gm.pack_flag, sizeof(int), hipMemcpyDeviceToHost));
                    ok((std::string("G7d ") + bc.name + ": and the flag it refused on reads back zero after reset, so "
                        "the next batch's verdict is its own and not this one's leftover").c_str(),
                       flag == 0, "flag=" + std::to_string(flag));
                    CK(hipDeviceSynchronize());
                }
                ok("G7e none of those poisoned caches touched the two running ones: poison is per cache, so a bad "
                   "batch in one cache does not stop another cache's read",
                   !gq.poisoned && !gf.poisoned, "a running cache caught the poison");
            }

            // ---- G8: the interior lap crossings a DIRECT bound exposes (r3 verdict 5) ------------------------------
            // The walk above books its laps at the gate's cap, where 512-row batches END on the boundaries - so a
            // batch that crosses a boundary in its MIDDLE (a staging batch committing ring row 0 with rows behind
            // it, or a second overwrite inside one batch) needs a bound the GATE will not allow. init_bounded has
            // no ceiling: MUSE_SEQ_CAP_MAX 4096 belongs to muse_check_bound/muse_check_prompt, pinned unmoved by
            // B2f and B2e2, and this block walks no gate (exactly the direct-cache precedent of the accepted S07
            // g9-kv52test). Bound 4199 = 8 x 511 + 111: the batch at pbase 2044 crosses the first lap inside
            // itself - its commit starts at ring row 2044 and wraps to ring row 0 after four rows - and the final
            // 111-row batch (absolutes 4088..4198) crosses the SECOND writing of ring row 0, absolute 4096
            // replacing the 2048 the first crossing left there, at its own row 8 with 102 rows still behind it. No
            // batch ends near 4096, every batch is inside the 512-row admission, and each one is pinned by the
            // position-derived oracles at ring bytes, staging bytes and decoded values, before AND after the
            // commit. The generation-limit pair at the 4096 cap itself (B2e2) and the bound cases above stay the
            // evidence the gate keeps; nothing here raises it.
            {
                const int DCAP = 4199;
                const int wsteps[] = {511, 511, 511, 511, 511, 511, 511, 511, 111};
                const int WSTEP = (int) (sizeof(wsteps) / sizeof(wsteps[0]));
                std::vector<bool> one = {true};
                std::string wbad_q, wbad_f;
                for (int which = 0; which < 2; ++which) {
                    const char * tag = which ? "f16-K/q8_0-V" : "q8_0/q8_0";
                    std::string & wbad = which ? wbad_f : wbad_q;
                    MuseKvCache gw;
                    gw.init_bounded(1, DCAP, GKVD, one, GW, GADMIT, which ? FQ : QQ);
                    const musekv::KvMode mode = which ? musekv::KvMode::F16KQ8V : musekv::KvMode::Q8Both;
                    const size_t ring_kb = which ? gfk_b : gk_b, ws_kb = which ? wsf_b : wsq_b;
                    ok((std::string("G8 ") + tag + " at a DIRECT bound of 4199 realizes ring 2048, staging the full "
                        "2047-row visible prefix + 512 = 2559, read scratch 4199 (deeper than staging) and the bound "
                        "it was asked for: the 4096 ceiling belongs to the gate (B2f, B2e2), which this fixture does "
                        "not walk past - it asks the cache directly, as the accepted S07 fixture did").c_str(),
                       gw.ring_rows == GW && gw.ws_rows == 2559 && gw.decode_rows == DCAP &&
                           gw.seq_bound == DCAP && gw.admit_rows == GADMIT,
                       "ring=" + std::to_string(gw.ring_rows) + " ws=" + std::to_string(gw.ws_rows) +
                           " dq=" + std::to_string(gw.decode_rows) + " bound=" + std::to_string(gw.seq_bound));
                    std::vector<long long> st_pos((size_t) gw.ws_rows, -1);   // what every staging row holds, absolutely
                    int wpos = 0;
                    for (int i = 0; i < WSTEP && wbad.empty(); ++i) {
                        const int rows = wsteps[i];
                        const bool staged = (long long) wpos + rows > (long long) GW;
                        const int prefix = wpos < GW - 1 ? wpos : GW - 1;
                        MuseKvSlot sl;
                        const Res rs = try_slot(gw, 0, wpos, rows, &sl);
                        bool all = rs.ok() && sl.pbase_attn == (staged ? prefix : wpos) &&
                                   sl.read_rows == prefix + rows;
                        std::string why = rs.ok() ? std::string() : "slot refused: " + rs.msg;
                        const std::vector<long long> pre_map = map_ring(GW, wpos);
                        const std::vector<long long> post_map = map_ring(GW, wpos + rows);
                        const std::vector<long long> dec_map = map_staging(gw.ws_rows, wpos, rows, GW);
                        const std::vector<uint8_t> want_pre_k = accepted_rows(mode, false, pre_map, 0, GKVD);
                        const std::vector<uint8_t> want_pre_v = accepted_rows(mode, true, pre_map, 0, GKVD);
                        const std::vector<uint8_t> want_post_k = accepted_rows(mode, false, post_map, 0, GKVD);
                        const std::vector<uint8_t> want_post_v = accepted_rows(mode, true, post_map, 0, GKVD);
                        if (all && (device_bytes(gw.k[0], ring_kb) != want_pre_k ||
                                    device_bytes(gw.v[0], gk_b) != want_pre_v)) {
                            all = false;
                            why = "the ring did not hold the committed " + std::to_string(wpos) +
                                  "-row map before the batch touched anything";
                        }
                        const std::vector<float> k = src_rows(rows, GKVD, wpos, 0, 0),
                                                  v = src_rows(rows, GKVD, wpos, 0, 1);
                        if (all) {
                            const Res rp = try_pack(gw, sl, k.data(), v.data(), rows);
                            if (!rp.ok()) { all = false; why = "pack refused: " + rp.msg; }
                        }
                        if (staged)
                            for (long long r = 0; r < (long long) prefix + rows; ++r)
                                st_pos[(size_t) r] = (long long) wpos - prefix + r;
                        const std::vector<uint8_t> want_st_k = accepted_rows(mode, false, st_pos, 0, GKVD);
                        const std::vector<uint8_t> want_st_v = accepted_rows(mode, true, st_pos, 0, GKVD);
                        if (all && (device_bytes(gw.ws_k, ws_kb) != want_st_k ||
                                    device_bytes(gw.ws_v, wsq_b) != want_st_v)) {
                            all = false;
                            why = staged
                                ? "staging after pack differs from the visible-prefix-plus-batch map (K first byte " +
                                  std::to_string(first_diff(device_bytes(gw.ws_k, ws_kb), want_st_k)) + ", V " +
                                  std::to_string(first_diff(device_bytes(gw.ws_v, wsq_b), want_st_v)) + ")"
                                : "a fast-path batch wrote into staging, which is not its buffer to write";
                        }
                        __half * ko = nullptr;
                        __half * vo = nullptr;
                        if (all) {
                            const Res rd = try_decode(gw, sl, &ko, &vo);
                            if (!rd.ok()) { all = false; why = "decode refused: " + rd.msg; }
                        }
                        if (all) {
                            const long long dv = decoded_rows_match(dev_half(vo, (size_t) sl.read_rows * GKVD),
                                                                    mode, true, dec_map, 0, sl.read_rows, GKVD);
                            bool kbad;
                            if (which == 0)
                                kbad = decoded_rows_match(dev_half(ko, (size_t) sl.read_rows * GKVD), mode, false,
                                                          dec_map, 0, sl.read_rows, GKVD) >= 0;
                            else
                                kbad = ko != sl.k_read || f16_span_bad(ko, dec_map, sl.read_rows, 0, 0) >= 0;
                            if (dv >= 0 || kbad) {
                                all = false;
                                why = "the decoded span differs from the position-rebuilt expectations (V first bad "
                                      "row " + std::to_string(dv) + ", K " +
                                      (kbad ? std::string("differs") : std::string("ok")) + ")";
                            }
                        }
                        if (all) {   // Nothing may reach the ring early: a staged batch lives ONLY in staging until
                                     // advance(); a fast-path batch owns its physical ring rows from pack onward.
                            const bool ring_now =
                                device_bytes(gw.k[0], ring_kb) == (staged ? want_pre_k : want_post_k) &&
                                device_bytes(gw.v[0], gk_b) == (staged ? want_pre_v : want_post_v);
                            if (!ring_now) {
                                all = false;
                                why = staged
                                    ? "the ring moved before advance - a pack or decode published staged rows early"
                                    : "the fast-path batch did not land on the physical ring rows its slot published";
                            }
                        }
                        if (all) {
                            const Res ra = try_advance(gw, 0, rows);
                            if (!ra.ok()) { all = false; why = "advance refused: " + ra.msg; }
                        }
                        if (all && (device_bytes(gw.k[0], ring_kb) != want_post_k ||
                                    device_bytes(gw.v[0], gk_b) != want_post_v || gw.ws_owner != -1)) {
                            all = false;
                            why = "after advance the ring is not the committed " + std::to_string(wpos + rows) +
                                  "-row map (K first byte " +
                                  std::to_string(first_diff(device_bytes(gw.k[0], ring_kb), want_post_k)) +
                                  ", V " + std::to_string(first_diff(device_bytes(gw.v[0], gk_b), want_post_v)) +
                                  ") or the staging reservation was left held (ws_owner " +
                                  std::to_string(gw.ws_owner) + ")";
                        }
                        ok((std::string("G8 ") + tag + " batch " + std::to_string(i) + ": " + std::to_string(rows) +
                            " rows at pbase " + std::to_string(wpos) + (staged ? " staged" : " fast-path") +
                            " with the published extents; the ring held the exact committed map before pack AND, "
                            "for a staged batch, until advance() (nothing publishes early; a fast-path batch lands "
                            "on the physical ring rows its slot published); staging holds exactly the visible "
                            "prefix plus this batch - both planes the accepted codec's bytes for those absolutes "
                            "at the staging depth, and a fast-path batch leaves it alone; the decoded span matches "
                            "the position-rebuilt values row for row; and advance() leaves the ring exactly the map "
                            "of the " + std::to_string(wpos + rows) + " committed rows, every wrapped row at its "
                            "congruent physical place, and settles the staging reservation").c_str(), all, why);
                        if (!all) { wbad = why; break; }
                        wpos += rows;
                    }
                    ok((std::string("G8b ") + tag + " walk: all 9 batches (8 x 511 + 111 - every batch inside the "
                        "512-row admission, no batch ending on a ring boundary anywhere near 4096, both laps "
                        "crossed mid-batch) were accepted, the walk ends exactly at the direct bound 4199, and no "
                        "refusal was walked past (a batch counts only where its own check above passed)").c_str(),
                       wbad.empty() && wpos == DCAP && gw.filled[0] == DCAP,
                       wbad.empty() ? "pos=" + std::to_string(wpos) + " filled=" + std::to_string(gw.filled[0])
                                    : wbad);
                    if (which != 0) continue;
                    {   // The wrap facts the reviewer named, at byte level, on the q8_0/q8_0 walk: the stale
                        // position must be gone, the retained floor must be the media's, the direct bound must
                        // admit exactly to itself - and reset() must return everything the walk used to zeros.
                        const std::vector<long long> stale = map_ring(GW, 4089);   // ring row 0 held 2048 HERE
                        const std::vector<long long> nowm = map_ring(GW, DCAP);    // and must hold 4096 now
                        const std::vector<uint8_t> ring_now = device_bytes(gw.k[0], gk_b);
                        ok("G8c the SECOND writing of ring row 0 is pinned both ways: the plane equals the 4199-row "
                           "map - row 0 is absolute 4096, rows 2040..2047 absolutes 4088..4095 - while the content "
                           "the same plane held when row 0 was absolute 2048 (the 4089-row map) differs byte for "
                           "byte on both planes: a run that missed the second wrap, or republished a stale wrapped "
                           "row, would still hold those bytes",
                           nowm[0] == 4096 && stale[0] == 2048 &&
                               ring_now == accepted_rows(musekv::KvMode::Q8Both, false, nowm, 0, GKVD) &&
                               ring_now != accepted_rows(musekv::KvMode::Q8Both, false, stale, 0, GKVD) &&
                               device_bytes(gw.v[0], gk_b) ==
                                   accepted_rows(musekv::KvMode::Q8Both, true, nowm, 0, GKVD) &&
                               device_bytes(gw.v[0], gk_b) !=
                                   accepted_rows(musekv::KvMode::Q8Both, true, stale, 0, GKVD),
                           "row0=" + std::to_string(nowm[0]) + " stale_row0=" + std::to_string(stale[0]));
                        std::string why_f;
                        const bool fr = gw.rewind(DCAP - 2, &why_f);   // 4197's window would start at 2150
                        ok("G8d the walk leaves the retained floor at 2151 (physical high-water 4199 minus ring "
                           "2048), so a rewind to 4197 - whose window would start at 2150, the row absolute 4198 "
                           "overwrote - refuses naming the floor, the high-water and the ring, and moves nothing",
                           !fr && named(why_f, "retained floor is 2151") && named(why_f, "starts at 2150") &&
                               named(why_f, "physical high-water 4199") && named(why_f, "ring 2048") &&
                               gw.filled[0] == DCAP && device_bytes(gw.k[0], gk_b) == ring_now,
                           fr ? std::string("it accepted the rewind") : why_f);
                        std::string why_ok;
                        const bool okr = gw.rewind(DCAP - 1, &why_ok);  // 4198's window starts exactly AT the floor
                        ok("G8e the lowest legal rewind at this geometry is 4198 - its window starts exactly at the "
                           "floor 2151 - and it is accepted: the counts move and the media does not",
                           okr && gw.filled[0] == DCAP - 1 && device_bytes(gw.k[0], gk_b) == ring_now,
                           okr ? "counts=" + std::to_string(gw.filled[0]) : why_ok);
                        MuseKvSlot bsl;
                        const Res past = try_slot(gw, 0, DCAP - 1, 2, &bsl);   // 4200 > 4199: the tail that does not fit
                        const Res fit = try_slot(gw, 0, DCAP - 1, 1, &bsl);    // 4199 = the bound, exactly
                        bool bp = !past.ok() &&
                            named(past.msg, "would write rows 4198..4199 past the declared bound 4199") &&
                            fit.ok() && bsl.pbase_attn == GW - 1 && bsl.read_rows == GW;
                        if (bp) {
                            const std::vector<float> k1 = src_rows(1, GKVD, DCAP - 1, 0, 0),
                                                      v1 = src_rows(1, GKVD, DCAP - 1, 0, 1);
                            setup_pack(gw, bsl, k1.data(), v1.data(), 1, "G8f");
                            setup_advance(gw, 0, 1, "G8f");
                            bp = gw.filled[0] == DCAP;
                        }
                        ok("G8f the DIRECT bound admits EXACTLY to itself and refuses the partial tail past it: at "
                           "pbase 4198 a 2-row ask names 'rows 4198..4199 past the declared bound 4199' (the "
                           "generation-limit pair at the 4096 cap, B2e2, re-made at this geometry's own edge), a "
                           "1-row ask is accepted with the staged extents (2047 visible + 1 = 2048) and publishes "
                           "the cache back to 4199", bp,
                           "past=" + (past.ok() ? std::string("ACCEPTED") : past.msg) + " | fit=" +
                               (fit.ok() ? std::to_string(bsl.read_rows) : fit.msg) +
                               " | filled=" + std::to_string(gw.filled[0]));
                        gw.reset(0);
                        ok("G8g reset() at this geometry empties everything the walk used: the count to zero and "
                           "both ring planes, both staging buffers and both read-scratch planes to the zero fill a "
                           "fresh sequence reads from rows it has not written",
                           gw.filled[0] == 0 && all_byte_zero(device_bytes(gw.k[0], gk_b)) &&
                               all_byte_zero(device_bytes(gw.v[0], gk_b)) &&
                               all_byte_zero(device_bytes(gw.ws_k, wsq_b)) &&
                               all_byte_zero(device_bytes(gw.ws_v, wsq_b)) &&
                               all_byte_zero(device_bytes(gw.dq_k, (size_t) DCAP * GKVD * 2ULL)) &&
                               all_byte_zero(device_bytes(gw.dq_v, (size_t) DCAP * GKVD * 2ULL)),
                           "filled=" + std::to_string(gw.filled[0]));
                    }
                }
                ok("G8h the two direct-bound walks left the two running caches untouched - poison is per cache, so "
                   "a synthetic geometry cannot contaminate the walked ones",
                   wbad_q.empty() && wbad_f.empty() && !gq.poisoned && !gf.poisoned,
                   wbad_q.empty() ? wbad_f : wbad_q);
            }

            // ---- G9: the tag discipline of r3 verdict 3 - controls that pass AND controls that must fail -----------
            // A comparison that cannot fail proves nothing, and r2's hashed table could not tell positions 1 and 76
            // apart at ALL (the arithmetic the reviewer worked: the same residue in every lane, -516 = -4*129); the
            // tag table ends that by construction. The checks below run the negatives against REAL device bytes, so
            // "the oracle could not have caught it" is now a fact with a line number, not a claim.
            {
                std::vector<bool> one = {true};
                MuseKvCache gt;
                gt.init_bounded(1, GCAP, GKVD, one, GW, GADMIT, QQ);
                MuseKvSlot sl;
                setup_slot(gt, 0, 0, 80, "G9", &sl);
                const std::vector<float> k = src_rows(80, GKVD, 0, 0, 0), v = src_rows(80, GKVD, 0, 0, 1);
                setup_pack(gt, sl, k.data(), v.data(), 80, "G9");
                __half * ko = nullptr;
                __half * vo = nullptr;
                setup_decode(gt, sl, &ko, &vo, "G9");
                const std::vector<__half> dkk = dev_half(ko, (size_t) sl.read_rows * GKVD);
                const std::vector<__half> dvv = dev_half(vo, (size_t) sl.read_rows * GKVD);
                std::vector<long long> m80((size_t) 80);
                for (int r = 0; r < 80; ++r) m80[(size_t) r] = r;
                ok("G9a the CORRECT control passes: rows 0..79 at pbase 0 decode to the tag table's own values for "
                   "exactly those absolutes - K and V both, over the whole 80-row span",
                   decoded_rows_match(dkk, musekv::KvMode::Q8Both, false, m80, 0, sl.read_rows, GKVD) < 0 &&
                       decoded_rows_match(dvv, musekv::KvMode::Q8Both, true, m80, 0, sl.read_rows, GKVD) < 0,
                   "the position-rebuilt expectations disagreed with the device read");
                std::vector<long long> swapped = m80;
                std::swap(swapped[1], swapped[76]);
                ok("G9b the r2 collision pair as a negative control: expectations built from the SAME table with "
                   "positions 1 and 76 exchanged - rows the r2 source table rendered byte-IDENTICAL, so its "
                   "comparison could not see the swap at any depth - MISMATCH the same device bytes on both planes",
                   decoded_rows_match(dkk, musekv::KvMode::Q8Both, false, swapped, 0, sl.read_rows, GKVD) >= 0 &&
                       decoded_rows_match(dvv, musekv::KvMode::Q8Both, true, swapped, 0, sl.read_rows, GKVD) >= 0,
                   "exchanging the two rows' expected positions did not change the verdict");
                ok("G9c a layer control and a plane control: the same device K rows compared against expectations "
                   "built for layer 1 (the layers' rows differ ONLY in the layer tag lane) MISMATCH, and K's bytes "
                   "never satisfy V's tags - the tags survive the real q8_0 encode-decode, so one layer's batch "
                   "cannot be accepted as its sibling's, and neither can one plane's as the other's",
                   decoded_rows_match(dkk, musekv::KvMode::Q8Both, false, m80, 1, sl.read_rows, GKVD) >= 0 &&
                       decoded_rows_match(dkk, musekv::KvMode::Q8Both, true, m80, 0, sl.read_rows, GKVD) >= 0,
                   "layer-1 expectations or V-plane tags matched K's device rows");
                std::vector<long long> shifted((size_t) 80);
                for (int r = 0; r < 80; ++r) shifted[(size_t) r] = r + 1;
                ok("G9d the wrong-row control the r2 oracle was structurally blind to: expectations for the same "
                   "span shifted by ONE absolute position MISMATCH - because the expectations come from the "
                   "positions themselves now, never from the bytes under test",
                   decoded_rows_match(dkk, musekv::KvMode::Q8Both, false, shifted, 0, sl.read_rows, GKVD) >= 0,
                   "shifting every expected absolute by one did not change the verdict");
                {   // Byte-level sensitivity controls on a private 80-row expected plane (the comparison itself is
                    // cmp_plane's, which every positive above uses): each planted fault must be refused WHERE planted.
                    const std::vector<uint8_t> exp80 = accepted_rows(musekv::KvMode::Q8Both, false, m80, 0, GKVD);
                    std::vector<uint8_t> wrong_scale = exp80;
                    wrong_scale[(size_t) 80 * GKVD + 3 * (GKVD / 32) * 2 + 4] ^= 0xff;   // row 3, block 2's scale
                    std::vector<uint8_t> wrong_row = exp80;
                    std::copy(exp80.begin() + 5 * GKVD, exp80.begin() + 6 * GKVD, wrong_row.begin() + 9 * GKVD);
                    const long long SB = (long long) 80 * GKVD, RS = ((long long) GKVD / 32LL) * 2LL;
                    std::copy(exp80.begin() + SB + 5 * RS, exp80.begin() + SB + 6 * RS,
                              wrong_row.begin() + SB + 9 * RS);   // row 9's codes AND scales := row 5's
                    ok("G9e the byte comparison is sensitive in both of its regions and to a whole copied row: "
                       "flipping ONE scale byte (row 3, block 2) in the EXPECTED plane, and overwriting row 9 with "
                       "row 5's codes and scales, both produce the first difference exactly where it was planted - "
                       "so a fresh code over a stale scale, and a plausible neighbour's row, are each visible",
                       exp80 != wrong_scale && first_diff(exp80, wrong_scale) == (long long) 80 * GKVD + 3 * 16 + 4 &&
                           exp80 != wrong_row && first_diff(exp80, wrong_row) == (long long) 9 * GKVD + 1,
                       "scale byte " + std::to_string(first_diff(exp80, wrong_scale)) + ", row copy " +
                           std::to_string(first_diff(exp80, wrong_row)));
                    const std::vector<uint8_t> ring80 = device_bytes(gt.k[0], (size_t) GW * (size_t) GR8);
                    std::vector<uint8_t> stale_ring =
                        accepted_rows(musekv::KvMode::Q8Both, false, map_ring(GW, 80), 0, GKVD);
                    stale_ring[0] ^= 0xff;   // ring row 0 is the one row a stale first lap would overwrite
                    ok("G9f the wrapped-content negative at byte level: the fast-path batch's ring plane equals the "
                       "accepted 80-row map on both planes, while a plane differing from it in ring row 0's first "
                       "byte - what a stale wrapped position left behind - is refused by the same comparison",
                       ring80 == accepted_rows(musekv::KvMode::Q8Both, false, map_ring(GW, 80), 0, GKVD) &&
                           device_bytes(gt.v[0], (size_t) GW * (size_t) GR8) ==
                               accepted_rows(musekv::KvMode::Q8Both, true, map_ring(GW, 80), 0, GKVD) &&
                           ring80 != stale_ring,
                       "the ring plane failed its own accepted-bytes comparison");
                }
                setup_advance(gt, 0, 80, "G9g");
                {   // The exactness of the anchor mechanism itself, through the codec: every tag lane of row 0 must
                    // survive the q8_0 encode-decode as its tag integer exactly (lane 0's 127 pins that block's
                    // scale to half(1.0), so the codes ARE the values there), and the tuple (pos%100,
                    // (pos/100)%100, layer, is_v) is one-to-one for positions < 10000. Both facts are what every
                    // comparison above rests on, so they are checked, not asserted.
                    const std::vector<__half> k0 = dev_half(ko, 8), v0 = dev_half(vo, 8);
                    ok("G9g a tagged row survives the real q8_0 route EXACTLY: the decoded code of every tag lane "
                       "equals the tag integer itself (lane 0's 127 anchors the block scale to exactly 1.0), K and "
                       "V agree with their own tags, and the lanes separate the pair r2's table could not (1 and "
                       "76), the hundreds neighbours (1 and 176) and the wrap pair (2048 and 4096) that G8c pins "
                       "at byte level",
                       __half2float(k0[0]) == 127.0f && __half2float(k0[1]) == 0.0f &&
                           __half2float(k0[2]) == 0.0f && __half2float(k0[3]) == 0.0f &&
                           __half2float(k0[4]) == 0.0f && __half2float(v0[4]) == 1.0f &&
                           gsrc_at(76, 0, 0, 1) != gsrc_at(1, 0, 0, 1) &&
                           gsrc_at(176, 0, 0, 2) != gsrc_at(1, 0, 0, 2) &&
                           gsrc_at(2048, 0, 0, 1) != gsrc_at(4096, 0, 0, 1) &&
                           gsrc_at(2048, 0, 0, 2) != gsrc_at(4096, 0, 0, 2),
                       "k0[0..4]=" + std::to_string(__half2float(k0[0])) + "/" +
                           std::to_string(__half2float(k0[1])) + "/" + std::to_string(__half2float(k0[2])) + "/" +
                           std::to_string(__half2float(k0[3])) + "/" + std::to_string(__half2float(k0[4])));
                }
            }

        }
        printf("INFO G byte plan: q8_0/q8_0 %lld B, f16/q8_0 %lld B (ring %d, staging %d, scratch %lld, bound %d)\n",
               gq.bytes(), gf.bytes(), gq.ring_rows, gq.ws_rows, gq.decode_rows, gq.seq_bound);
        CK(hipDeviceSynchronize());
        g_src = &src_at;
    }
    printf("\n%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", checks, fails);
    fflush(stdout);
    return fails ? 1 : 0;
}
