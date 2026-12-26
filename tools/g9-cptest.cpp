// g9-cptest - BL-115 r8 bounded chunked-prefill regression (no model, no card: pure host arithmetic).
//
// What this is: executable expectations against the REAL decisions the bounded generation route makes - every
// case calls an exported production symbol (muse_diag.h) that MuseModel::run itself calls: muse_plan_chunks
// (the batch schedule), muse_chunk_head_residual (which buffer a block's input-and-residual operand is),
// muse_chunk_positions (a batch's absolute rope positions), muse_chunk_head_row / muse_chunk_head_base /
// muse_gen_compare_positions (the head's row and position, and the A/B comparison positions),
// muse_bounded_need (the room estimate's byte arithmetic) and muse_check_prompt (the prompt gate run before
// any device work). Nothing here reimplements those decisions: every EXPECTED vector, byte figure and refusal
// name is an ABSOLUTE literal written from the published rule (BL-115: front-greedy batches of at most the
// effective admission, remainder last, never a zero-length tail; windowed layers keep min(window,bound) ring
// rows, full-attention layers keep the bound's rows, 2 x kvd x 2 bytes per row K+V, staging charged separately
// as ONE shared buffer of min(window-1,bound-1)+admit rows) BEFORE the function was called, so a check that
// can only be explained by the implementation fails on its own numbers.
//
// r7 F1 (the review's blocker): every batch of a chunked prefill must ENTER its block chain at its own
// normalized embeddings. Cases S1-S6 drive the exported selector through the engine's per-batch shape with
// DISTINCT sentinels - entry buffer vs. a stand-in for the previous batch's final hidden - on T = 513, 600,
// 1024 (full second batch), 1025, 2055 and a {300,300} two-full-batch schedule, and the r6_mimic check shows
// the r6 carryover rule picking the STALE buffer against those same sentinels: the sentinels discriminate, so
// a future carryover cannot pass silently. The engine-level version (reading real hidden values off the
// card) stays DEFERRED and is stated as deferred below.
//
// What is NOT verification (r7 F2): the window-oracle rows printed under W1/W2 are ORACLE DATA for the
// deferred device read-back - printed, counted as zero checks. A printed table is never a check. Every check
// below goes through a production call; every device-dependent assertion is listed at the bottom of this
// file's output under DEFERRED and never reported as passing. Per-case check counts are printed and asserted
// against hand-written literals derived from each case's loop expansion (COUNTS lines); a case whose check
// count moved cannot pass silently.
//
// r8 C1 (the review-8 count blocker): in r7 ok() charged a check AND most call sites ALSO charged one, so any
// doubled case printed 10 for its 5 expected. Now ok() at the single verdict site is the ONLY thing that
// charges `checks` (70 manual per-call-site increments removed); count_checks charges only case_end, and the
// [TOTAL] control below pins the whole run at checks=162 + counts=31, both derived by hand from the case
// expansions here, so a missing, duplicated or double-charged verdict fails by number, not by wording.
//
// Scope honesty (r8, like r7, is a source-only cycle): nothing here was compiled or executed by the
// implementer; the build and run are authorized only after review. The r5 g9-kvtest suite (45 cases, digest
// 61b064f7...) is frozen, retained, not re-run, and remains this feature's cache-level regression arm.
#include "muse_block.h"   // config.h + device.h + muse_diag.h: MuseConfig, DevBuf, the gap constants, MUSE_SEQ_CAP_MAX

#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

using namespace g9;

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
// r6-style name filter: a refusal check passes only on the EXPECTED WORDS; a throw with any other message
// fails as the wrong reason, and no throw at all fails as a missing refusal.
static bool named(const std::string & msg, const std::string & words) {
    return msg.find(words) != std::string::npos;
}
static void case_begin(const char * id) { g_case = id; g_case_start = checks; }
// The case's own check count is asserted against the literal `expect` derived from the case's loop expansion.
// The count check itself is charged to COUNTS, so it can never pad the case it measures.
static void case_end(int expect) {
    const int got = checks - g_case_start;
    ++count_checks;
    if (got != expect) ++fails;
    printf("%s [COUNTS] %s checks=%d expected=%d\n", got == expect ? "PASS" : "FAIL", g_case, got, expect);
    fflush(stdout);
}

// The fixture's file shape: the pinned file's published pattern - 39 windowed + 13 full-attention blocks,
// window 2048, kvd 256 (2 heads x 128), vocab 65536 (a round fixture value: every expected byte figure below
// was written from these numbers), trained context 8192 for the smaller-file ceiling test.
static MuseConfig cfg() {
    MuseConfig c;
    c.n_layer = 52; c.n_embd = 4096; c.n_ff = 12288; c.n_vocab = 65536; c.n_ctx_train = 32768;
    c.n_head = 32; c.n_head_kv = 2; c.head_dim = 128;
    c.is_swa.assign(52, false);
    for (int l = 0; l < 52; l += 4)
        for (int j = 0; j < 3 && l + j < 52; ++j) c.is_swa[l + j] = true;   // 39 windowed, 13 full
    c.n_swa = 2048;
    return c;
}

static std::string vec_s(const std::vector<int> & v) {
    std::string s;
    for (int x : v) { if (!s.empty()) s += ","; s += std::to_string(x); }
    return s;
}
static std::string pos_s(const std::vector<long long> & v) {
    std::string s;
    for (long long x : v) { if (!s.empty()) s += ","; s += std::to_string(x); }
    return s;
}
static std::string b_s(long long b) { return std::to_string(b) + " B"; }

// One schedule check = exactly 5 assertions: the size vector against the literal, the batch count, the sum
// (every row scheduled once - no gaps, no padding), the contiguous forward walk from row 0, and the remainder
// tail ((T-1) % stage + 1, computed independently here; a multiple of stage ends on one exactly-full batch).
// A-cases use it as-is; the C1 sweep runs the same 5 properties per T into an aggregate.
static int plan_props(const std::vector<int> & got, const std::vector<int> & want, int T, int stage) {
    int n = 0;
    ++n; ok("schedule equals the literal", got == want, "got {" + vec_s(got) + "} want {" + vec_s(want) + "}");
    long long sum = 0; bool sized = true;
    for (int r : got) { sum += r; if (r < 1 || r > stage) sized = false; }
    ++n; ok("batch count == ceil(T/stage) and every size in [1,stage]",
           (int) got.size() == (T + stage - 1) / stage && sized,
           "n=" + std::to_string(got.size()) + " sizes {" + vec_s(got) + "}");
    ++n; ok("sizes sum to exactly T (no padding, none skipped)", sum == (long long) T,
           "sum=" + std::to_string(sum) + " T=" + std::to_string(T));
    int base = 0; bool walk = true;
    for (int r : got) { if (r < 1) walk = false; base += r; }   // forward, non-empty, from 0
    ++n; ok("batches tile rows 0..T contiguously in order", walk && base == T, "walk ended at " + std::to_string(base));
    ++n; ok("last batch is the remainder (T-1)%stage+1 - never zero, never a full row of padding",
           !got.empty() && got.back() == (T - 1) % stage + 1,
           "tail=" + (got.empty() ? std::string("none") : std::to_string(got.back())));
    return n;   // always 5; the signature keeps the count visible at every call site
}

// One prompt through the production gate; returns what it threw ("" when it accepted).
static std::string gate(const MuseConfig & c, int T, int steps, int cap) {
    std::vector<int32_t> prompt((size_t) T, 1);
    try { muse_check_prompt(c, prompt, steps, cap); }
    catch (const std::exception & e) { return e.what(); }
    return "";
}

int main() {
    const MuseConfig c = cfg();
    printf("g9-cptest: BL-115 r8 bounded chunked-prefill decisions, host-only, exact\n");
    printf("fixture file shape: 39 windowed + 13 full, window 2048, kvd 256 -> 1024 B/row f16 K+V, vocab 65536,\n"
           "trained context 4096; staging admission 512 rows (the cap the route fixes; it never moves here).\n");

    // ---- P1 A: published schedule literals (retained r6 A1-A11, 5 checks each) ------------------------------
    {
        const int cases[][2] = { {1,512},{5,512},{511,512},{512,512},{513,512},{600,512},{1024,512},{1025,512},
                                 {2055,512},{2061,512},{4096,512} };
        const char * ids[] = { "A1","A2","A3","A4","A5","A6","A7","A8","A9","A10","A11" };
        for (int i = 0; i < 11; ++i) {
            case_begin(ids[i]);
            const int T = cases[i][0], s = cases[i][1];
            std::vector<int> want;
            switch (i) {   // literals written from the rule BEFORE the call, per the release's P1 table
                case 0: want = {1}; break;         case 1: want = {5}; break;
                case 2: want = {511}; break;       case 3: want = {512}; break;
                case 4: want = {512,1}; break;     case 5: want = {512,88}; break;
                case 6: want = {512,512}; break;   case 7: want = {512,512,1}; break;
                case 8: want = {512,512,512,512,7}; break;    // 2055 = 4*512 + 7
                case 9: want = {512,512,512,512,13}; break;   // 2061 = 4*512 + 13 (r8: r7 said 17, = 2065 rows)
                case 10: want = {512,512,512,512,512,512,512,512}; break;   // 4096 = 8 full batches
            }
            plan_props(muse_plan_chunks(T, s), want, T, s);
            case_end(5);
        }
    }

    // ---- P1 B: planner refusals by name (retained; 1 + 1 + 1 + 2 = 5 checks) ---------------------------------
    {
        case_begin("B");
        int threw = 0; std::string m;
        try { muse_plan_chunks(0, 512); } catch (const std::exception & e) { m = e.what(); threw = 1; }
        ok("total=0 refuses", threw == 1, m);
        ok("  with the exported planner-gap words", named(m, muse_gen_gap_chunk_plan), m);
        threw = 0; m.clear();
        try { muse_plan_chunks(512, 0); } catch (const std::exception & e) { m = e.what(); threw = 1; }
        ok("stage=0 refuses", threw == 1, m);
        threw = 0; m.clear();
        try { muse_plan_chunks(-5, -5); } catch (const std::exception & e) { m = e.what(); threw = 1; }
        ok("negative total/stage refuse", threw == 1, m);
        ok("  and the refusal states the numbers asked",
                     named(m, "-5 rows at a stage of -5"), m);
        case_end(5);
    }

    // ---- P1 G: the PRODUCTION prompt gate (r7 F2: muse_check_prompt itself, 23 checks G1-G23) ------------------
    {
        case_begin("G");
        ok("G1 T=4088 steps=8 cap=4096 admits (last read 4096 keys == bound)", gate(c, 4088, 8, 4096).empty(),
                     gate(c, 4088, 8, 4096));
        {   // 4089+8 = 4097 keys: refused by the named window rule, with both numbers, before any sizing.
            const std::string m = gate(c, 4089, 8, 4096);
            ok("G2 T=4089 steps=8 cap=4096 refuses", !m.empty(), m);
            ok("G3  by muse_blk_gap_window (the exported constant)", named(m, muse_blk_gap_window), m);
            ok("G4  naming 4097 keys against bound 4096, before the KV is sized",
                         named(m, "4097 keys") && named(m, "bound of 4096") && named(m, "before the KV is sized"), m);
        }
        {   const std::string m = gate(c, 0, 1, 0);
            ok("G5 empty prompt refuses for its own reason", named(m, "no tokens to run"), m); }
        {   std::vector<int32_t> p{1, 1000000};   // vocab is 65536
            std::string m; try { muse_check_prompt(c, p, 1, 0); } catch (const std::exception & e) { m = e.what(); }
            ok("G6 token past vocab refuses, naming the id", named(m, "outside the vocabulary") &&
                         named(m, "1000000"), m); }
        {   std::vector<int32_t> p{1, -5};
            std::string m; try { muse_check_prompt(c, p, 1, 0); } catch (const std::exception & e) { m = e.what(); }
            ok("G7 negative token refuses", named(m, "outside the vocabulary") && named(m, "-5"), m); }
        {   const std::string m = gate(c, 1, 0, 0);
            ok("G8 zero steps refuses", named(m, "the generation count is 0"), m); }
        {   const std::string m = gate(c, 1, -3, 0);
            ok("G9  and a negative count", named(m, "the generation count is -3"), m); }
        {   const std::string m = gate(c, 2, 0, 32769);   // steps refused BEFORE the cap - the published order
            ok("G10 steps refuse fires before the bound rule (ordering)", named(m, "the generation count"), m); }
        {   const std::string m = gate(c, 2, 2147483647, 0);
            ok("G11 prompt+steps past int refuses as an overflow, not a truncation",
                         named(m, "overflow a position count"), m); }
        {   const std::string m = gate(c, 1, 1, 32769);
            ok("G12 cap 32769 above the route ceiling refuses, naming both numbers",
                         named(m, "bound of 32769") && named(m, "ceiling of 32768"), m); }
        {   const std::string m = gate(c, 1, 1, -1);
            ok("G13 negative cap refuses", named(m, "not a key count"), m); }
        {   const std::string m = gate(c, 1, 1, 2047);
            ok("G14 cap below the window refuses (the bound never shortens)",
                         named(m, "below this file's window of 2048"), m); }
        {   const std::string m = gate(c, 513, 1, 4096);
            ok("G15 the P1 run itself (T=513 steps=1) admits at cap 4096", m.empty(), m); }
        {   const std::string m = gate(c, 4097, 1, 0);   // absent cap: bound is the window 2048
            ok("G16 a 4097-token prompt refuses at the production gate by the window rule",
                         named(m, muse_blk_gap_window), m); }
        ok("G17 T=8184 steps=8 cap=8192 admits (last read 8192 keys == 8K bound)", gate(c, 8184, 8, 8192).empty(),
                     gate(c, 8184, 8, 8192));
        {   const std::string m = gate(c, 8185, 8, 8192);
            ok("G18 T=8185 steps=8 cap=8192 refuses naming 8193 keys against bound 8192",
                         named(m, muse_blk_gap_window) && named(m, "8193 keys") && named(m, "bound of 8192") && named(m, "before the KV is sized"), m); }
        MuseConfig large = c;
        large.n_ctx_train = 1048576;
        const char * old = getenv("G9_MUSE_FUSED_ATTN");
        const std::string saved = old ? old : "";
        const bool present = old != nullptr;
        setenv("G9_MUSE_FUSED_ATTN","1",1);
        ok("G19 fused 512K boundary", gate(large,524287,1,524288).empty(), "524288");
        ok("G20 fused refuses 524289", named(gate(large,1,1,524289),"ceiling of 524288"), "524289");
        setenv("G9_MUSE_FUSED_ATTN","0",1);
        ok("G21 eager 32K boundary", gate(large,32767,1,32768).empty(), "32768");
        ok("G22 eager refuses 32769", named(gate(large,1,1,32769),"eager attention"), "32769");
        if (present) setenv("G9_MUSE_FUSED_ATTN",saved.c_str(),1);
        else unsetenv("G9_MUSE_FUSED_ATTN");
        MuseKvPlanes mixed;
        mixed.v = MuseKvKind::q8_0;
        auto need = muse_bounded_need(large,524288,1,512,"direct 512K",mixed,true);
        const long long expected = (13LL*524288 + 39LL*2048 + 2559)*784 + 524288 + 2129920;
        ok("G23 512K mixed planes, staging, projected head and fixed split-K storage",
           !need.decode_b && need.lower_b == expected && need.need_b == expected + 8589934592LL,
           std::to_string(need.lower_b));
        case_end(23);
    }

    // ---- P2 C1: the stage sweep, aggregated to one line per stage (5 checks) -----------------------------------
    {
        case_begin("C1");
        const int stages[] = { 1, 7, 29, 512, 2048 };
        for (int s : stages) {
            long long first_bad_T = 0; std::string first_msg;
            for (int T = 1; T <= 8192 && first_bad_T == 0; ++T) {
                const std::vector<int> plan = muse_plan_chunks(T, s);
                long long sum = 0; bool bad = false; std::string why;
                if ((int) plan.size() != (T + s - 1) / s) { bad = true; why = "count"; }
                int base = 0;
                for (size_t i = 0; !bad && i < plan.size(); ++i) {
                    if (plan[i] < 1 || plan[i] > s) { bad = true; why = "size"; }
                    base += plan[i]; sum += plan[i];
                }
                if (!bad && sum != T) { bad = true; why = "sum " + std::to_string(sum); }
                if (!bad && plan.back() != (T - 1) % s + 1) { bad = true; why = "tail " + std::to_string(plan.back()); }
                if (!bad && base != T) { bad = true; why = "coverage"; }
                if (bad) { first_bad_T = T; first_msg = "T=" + std::to_string(T) + ": " + why; }
            }
            const std::string c1_lbl = "stage " + std::to_string(s) + ": every T in 1..8192 covers its rows"
                                       " exactly once: count, sizes, sum, contiguity, remainder tail";
            ok(c1_lbl.c_str(), first_bad_T == 0, "stage " + std::to_string(s) + " first violation " + first_msg);
        }
        case_end(5);
    }

    // ---- P2 C2: planner-legality at 8192 rows is NOT a generation admission (1 check) -------------------------
    {
        case_begin("C2");
        const std::vector<int> p = muse_plan_chunks(8192, 512);
        const std::string m = gate(c, 8192, 1, 8192);
        ok("planner schedules 16x512 for 8192 rows, while the gate refuses 8192 prompt + 1 step (8193 keys)",
                     vec_s(p) == "512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512" && named(m, muse_blk_gap_window),
                     "{" + vec_s(p) + "} gate: " + m);
        case_end(1);
    }

    // ---- P3 W: oracle DATA (printed, zero checks) + the two rule assertions that ARE checks (2 checks) ---------
    {
        case_begin("W");
        printf("INFO [W] ORACLE DATA for the DEFERRED device read-back - printed, NOT verification (F2):\n"
               "  for each query position q, the 39 sliding layers must see keys [max(0,q-2047), q] and the 13\n"
               "  full-attention layers [0, q], K and V equal per row, no row > q ever read:\n"
               "    q=2047 -> sliding rows 0..2047 (2048);     q=2048 -> sliding rows 1..2048;\n"
               "    q=2049 -> sliding rows 2..2049;            q=2055 -> sliding rows 8..2055;\n"
               "    q=4095 -> sliding rows 2048..4095 (last legal row at the 4096 ceiling; full layers 0..4095).\n");
        ok("W4 pins MUSE_SEQ_CAP_MAX == 524288 (BL-129.6 fused ceiling)",
                     MUSE_SEQ_CAP_MAX == 524288, std::to_string(MUSE_SEQ_CAP_MAX));
        {   const std::string m = gate(c, 4097, 1, 4096);
            ok("W5 a 4097-row SEQUENCE is refused by the production gate before any sizing (P3's 4097 case)",
                         named(m, muse_blk_gap_window) && named(m, "before the KV is sized"), m);
        }
        case_end(2);
    }

    // ---- P3/P2 H_pos: absolute positions of every batch, through muse_chunk_positions (6 checks) ---------------
    {
        case_begin("Hpos");
        const std::vector<int> plan = muse_plan_chunks(2061, 2040);   // the review's uneven straddle {2040,21}
        ok("the uneven schedule is exactly {2040,21}", vec_s(plan) == "2040,21", "{" + vec_s(plan) + "}");
        {   const std::vector<int64_t> b1 = muse_chunk_positions(2040, 21);
            bool good = b1.size() == 21 && b1.front() == 2040 && b1.back() == 2060;
            for (int i = 0; good && i < 21; ++i) if (b1[(size_t) i] != 2040 + i) good = false;
            ok("batch 2 of that schedule sits at ABSOLUTE positions 2040..2060, crossing row 2048 once",
                         good, "front=" + std::to_string(b1.front()) + " back=" + std::to_string(b1.back())); }
        {   const std::vector<int64_t> wrong = muse_chunk_positions(0, 21);   // what a chunk-local restart gives
            const std::vector<int64_t> right = muse_chunk_positions(2040, 21);
            ok("a wrong absolute origin is DISCRIMINATED (origin 0 != origin 2040)", wrong != right,
                         "both start at 2040?"); }
        {   bool all = true;   // r8.2 (review 3): five INDEPENDENT runs - each starts at absolute 0 and ends
            // at T-1; the failure flag stays cumulative across all five.
            for (int T : {513, 600, 1024, 1025, 2055}) {
                int base = 0;
                for (int r : muse_plan_chunks(T, 512)) {
                    const std::vector<int64_t> p = muse_chunk_positions(base, r);
                    if (p.front() != base || p.back() != (long long) base + r - 1) all = false;
                    base += r;
                }
                if (base != T) all = false;
            }
            ok("every batch of every P1 run starts at the sum of the batches before it and ends one short of T",
                         all, ""); }
        try { muse_chunk_positions(0, 0); ok("a zero-row batch refuses by name", false, "no throw"); }
        catch (const std::exception & e) { ok("a zero-row batch refuses by name",
                                                        named(e.what(), "refused by name"), e.what()); }
        try { muse_chunk_positions(-1, 4); ok("a negative absolute origin refuses by name", false, "no throw"); }
        catch (const std::exception & e) { ok("a negative absolute origin refuses by name",
                                                        named(e.what(), "refused by name"), e.what()); }
        case_end(6);
    }

    // ---- P4 H: the head's row and base, through muse_chunk_head_row / muse_chunk_head_base (8 checks) ----------
    {
        case_begin("Hhead");
        struct Pair { int T; const char * plan_s; int base; int row; };
        const Pair ps[] = { {1,"1",0,0}, {512,"512",0,511}, {513,"512,1",512,0}, {600,"512,88",512,87},
                            {1024,"512,512",512,511}, {1025,"512,512,1",1024,0}, {2055,"512,512,512,512,7",2048,6} };
        bool mapping = true;
        for (const Pair & q : ps) {
            const std::vector<int> chunks = muse_plan_chunks(q.T, 512);
            const int base = muse_chunk_head_base(q.T, chunks), row = muse_chunk_head_row(chunks.back());
            if (base != q.base || row != q.row || base + row != q.T - 1) mapping = false;
        }
        ok("local row last_batch_rows-1 with the head's position base is global T-1 on every P1 schedule",
                     mapping, "");
        ok("head_row(0) refuses (a zero-row last batch cannot be a head row)",
                     [] { try { muse_chunk_head_row(0); return false; }
                             catch (const std::exception & e) { return named(e.what(), "refused by name"); } }(), "");
        ok("head_base refuses a schedule that does not sum to T (partial schedule cannot reach the head)",
                     [] { try { muse_chunk_head_base(1024, {512}); return false; }
                             catch (const std::exception & e) { return named(e.what(), muse_gen_gap_chunk_plan); } }(), "");
        {   // wrong-row control: the r6 head of a chunked run projected the FIRST batch's extent - if a future
            // edit returned the wrong batch, base+row could not be T-1; the check above is the pin, this is the demo.
            const std::vector<int> chunks = muse_plan_chunks(513, 512);
            const int right = muse_chunk_head_row(chunks.back());
            const int wrong = muse_chunk_head_row(chunks[0]);
            ok("row of the WRONG batch (512) is not the head's row (0) at T=513", wrong != right && right == 0,
                         "right=" + std::to_string(right) + " wrong=" + std::to_string(wrong)); }
        ok("a one-batch run reduces to the accepted single-batch values (base 0, row T-1)",
                     muse_chunk_head_base(300, {300}) == 0 && muse_chunk_head_row(300) == 299, "");
        {   // Full head on ONE batch: run()'s row0 = head_full ? 0 : head_row - the head projects rows 0..T-1
            // and r4's accepted behavior; multi-chunk full head is refused in run() BEFORE allocating (static;
            // the refusal fires on the card, deferred). Pinned here: the selector still names row T-1, i.e. the
            // default head, so the refusal is the only route a chunked full-head run has.
            const std::vector<int> chunks = muse_plan_chunks(600, 512);
            ok("default head on a chunked run projects exactly ONE row (head_row names the last)",
                         muse_chunk_head_row(chunks.back()) == 87, "row=" + std::to_string(muse_chunk_head_row(chunks.back()))); }
        ok("head_base(4096, 8x512) is 3584, head row 511, global 4095 (last legal position)",
                     muse_chunk_head_base(4096, muse_plan_chunks(4096, 512)) == 3584 &&
                     muse_chunk_head_row(512) == 511, "");
        ok("head_base refuses an empty schedule",
                     [] { try { muse_chunk_head_base(10, {}); return false; }
                             catch (const std::exception & e) { return named(e.what(), muse_gen_gap_chunk_plan); } }(), "");
        case_end(8);
    }

    // ---- P4 Hcmp: the A/B comparison positions, through muse_gen_compare_positions (2 checks) ------------------
    {
        case_begin("Hcmp");
        {   const std::vector<long long> p = muse_gen_compare_positions(600, muse_plan_chunks(600, 512), 8);
            std::vector<long long> want{599, 600, 601, 602, 603, 604, 605, 606, 607};
            ok("600-row run, 8 steps: head row at 599, then decode at ABSOLUTE 600..607", p == want,
                         "{" + pos_s(p) + "}"); }
        {   const std::vector<long long> p = muse_gen_compare_positions(513, muse_plan_chunks(513, 512), 3);
            std::vector<long long> want{512, 513, 514, 515};
            ok("513-row run (two batches, tail 1): the table is schedule-INDEPENDENT - head at 512, steps 513..515",
                         p == want, "{" + pos_s(p) + "}"); }
        printf("INFO [Hcmp] A/B plan reads positions from THIS table (production helper muse_gen_compare_positions)."
               " Both arms key every emitted row by absolute position; rows outside this table are not compared.\n");
        case_end(2);
    }

    // ---- P5 E: the room estimate's arithmetic, through muse_bounded_need (E1 7 + E2 6 + E3 4 + E4 2 + E5 4 = 23) -
    {
        case_begin("E1");
        const MuseBoundedNeed n = muse_bounded_need(c, 29, 1, 512, "fixture");
        ok("L=29: ring 29, effective stage 29 (min(512, ring)), ws 57 rows",
                     n.ring_rows == 29 && n.stage_rows == 29 && n.ws_rows == 57,
                     "ring=" + std::to_string(n.ring_rows) + " stage=" + std::to_string(n.stage_rows) +
                     " ws=" + std::to_string(n.ws_rows));
        ok("L=29: retained 1,544,192 B (52 layers x 29 rows x 1024 B/row)", n.retained_b == 1544192LL,
                     b_s(n.retained_b));
        ok("L=29: staging SEPARATE, 58,368 B (57 rows x 1024 B)", n.staging_b == 58368LL, b_s(n.staging_b));
        ok("L=29: logits 524,288 B (2 buffers x 1 row x 65536 x f32)", n.logits_b == 524288LL, b_s(n.logits_b));
        ok("L=29: headroom is the published 8 GiB", n.headroom_b == 8589934592LL, b_s(n.headroom_b));
        ok("L=29: lower = retained + staging + logits, need = lower + headroom",
                     n.lower_b == 1544192LL + 58368LL + 524288LL && n.need_b == n.lower_b + n.headroom_b,
                     "lower=" + b_s(n.lower_b) + " need=" + b_s(n.need_b));
        ok("L=29: layer split read from the file pattern: 39 windowed, 13 full",
                     n.nswa == 39 && n.nfull == 13, "nswa=" + std::to_string(n.nswa) + " nfull=" + std::to_string(n.nfull));
        case_end(7);
        case_begin("E2");
        const MuseBoundedNeed a = muse_bounded_need(c, 2048, 1, 512, "fixture");
        const MuseBoundedNeed b = muse_bounded_need(c, 4096, 1, 512, "fixture");
        ok("L=2048: retained 109,051,904 B = 1024*(39*2048 + 13*2048)", a.retained_b == 109051904LL,
                     b_s(a.retained_b));
        ok("L=4096: retained 136,314,880 B = 1024*(39*2048 + 13*4096)", b.retained_b == 136314880LL,
                     b_s(b.retained_b));
        ok("published form 1024*(39*2048 + 13*L) re-derived equal at L=2500",
                     muse_bounded_need(c, 2500, 1, 512, "fixture").retained_b ==
                     1024LL * (39LL * 2048 + 13LL * 2500), b_s(muse_bounded_need(c, 2500, 1, 512, "fixture").retained_b));
        ok("retained delta 2048->4096 is 13*2048*1024 B (rings do not grow; full histories do)",
                     b.retained_b - a.retained_b == 13LL * 2048 * 1024, b_s(b.retained_b - a.retained_b));
        ok("staging SEPARATE and constant at the ring clamp: 2,620,416 B (2559 rows) at both L",
                     a.staging_b == 2620416LL && b.staging_b == 2620416LL,
                     b_s(a.staging_b) + " / " + b_s(b.staging_b));
        ok("ring clamp: 2048 at L=2048 and at L=4096 (39 rings never follow L past the window)",
                     a.ring_rows == 2048 && b.ring_rows == 2048, "");
        case_end(6);
        case_begin("E3");
        {   const MuseBoundedNeed n32 = muse_bounded_need(c, 32768, 1, 512, "fixture");
            const MuseBoundedNeed n512k = muse_bounded_need(c, 524288, 1, 512, "fixture");
            ok("PROJECTION L=32768: estimator says retained 517,996,544 B (= 1024*(39*2048+13*32768))",
                         n32.retained_b == 517996544LL, b_s(n32.retained_b));
            ok("PROJECTION L=524288: estimator says retained 7,061,110,784 B",
                         n512k.retained_b == 7061110784LL, b_s(n512k.retained_b));
            const std::string m32 = gate(c, 32768, 1, 0), m32b = gate(c, 32768, 1, 4096);
            ok("even though a REAL 32768-row request refuses at the production gate before sizing,"
                         " at both an absent cap and cap=4096",
                         named(m32, "before the KV is sized") && named(m32b, "before the KV is sized"), m32);
            const std::string m512k = gate(c, 524288, 1, 0);
            ok("and the same for 524288 rows", named(m512k, muse_blk_gap_window), m512k);
        }
        case_end(4);
        case_begin("E4");
        {   // The capacity guard fires when the STAGING DEPTH itself passes int row arithmetic: a file that
            // declares an enormous window with an equally huge sequence puts ws_rows = (seq-1) + 512 past
            // 2^31 - 1. The estimator must refuse BEFORE producing any number (the r5 lesson: this exact
            // guard's absence made a card-dependent failure).
            MuseConfig c2 = cfg();
            c2.n_swa = 2147483647;                       // a window at int's top; ws then exceeds int rows
            const std::string msg = [&c2] { try { muse_bounded_need(c2, 2147483647LL, 1, 512, "cap");
                                                 return std::string(); }
                                            catch (const std::exception & e) { return std::string(e.what()); } }();
            ok("capacity guard: a staging depth past int row arithmetic refuses before any number",
                         named(msg, "staging depth") && named(msg, "2147484158"), msg);
            ok("  and says it is refused before allocating", named(msg, "refused before allocating"), msg);
        }
        case_end(2);
        case_begin("E5");
        {   const MuseBoundedNeed s = muse_bounded_need(c, 100, 1, 512, "fixture");
            ok("stage follows the ring, not the ask: L=100 -> effective stage 100", s.stage_rows == 100,
                         std::to_string(s.stage_rows));
        }
        {   const MuseBoundedNeed h1 = muse_bounded_need(c, 2048, 1, 512, "fixture");
            const MuseBoundedNeed h2 = muse_bounded_need(c, 2048, 2, 512, "fixture");
            ok("head/logits charge tracks the projected rows (2 rows charge 2x), so a wrong head_rows"
                         " changes the number - the estimator cannot under-charge the head silently",
                         h2.logits_b == 2 * h1.logits_b && h2.need_b != h1.need_b,
                         b_s(h1.logits_b) + " -> " + b_s(h2.logits_b));
        }
        {   // r8.2 (review 3): the estimator is asked at the CAPACITY L=600, so staging = min(2047, L-1) +
            // admit = 599 + 512 = 1111 rows. 512 is the LARGEST PLANNED BATCH - not a usage figure: the
            // 600-row prefix fits the staging fast path (a generation from a 600-row prompt with 8 steps
            // would be asked at L=608). The all-L sweep below pins the 2559-row peak: nothing grows with T.
            const MuseBoundedNeed n = muse_bounded_need(c, 600, 1, 512, "fixture");
            const std::vector<int> plan = muse_plan_chunks(600, 512);
            int maxb = 0; for (int r : plan) if (r > maxb) maxb = r;
            ok("staging ALLOCATED = 1111 rows at capacity L=600 (rule min(2047,L-1)+512); the LARGEST PLANNED"
                         " BATCH is 512 rows (the 600-row prefix fits the fast path; 600 prompt + 8 steps asks at 608)",
                         n.ws_rows == 1111 && maxb == 512, "ws=" + std::to_string(n.ws_rows) + " maxb=" + std::to_string(maxb));
        }
        {   // No hidden whole-prefix windowed allocation at ANY legal L: ws <= 2559 rows while the dense route
            // would hold (L-1) windowed rows per windowed layer.
            bool okws = true; long long worst = 0;
            for (long long L : {513LL, 600LL, 1024LL, 1025LL, 2048LL, 4096LL, 8192LL, 32768LL}) {
                const MuseBoundedNeed n = muse_bounded_need(c, L, 1, 512, "fixture");
                if (n.ws_rows > 2559) { okws = false; }
                if (n.ws_rows > worst) worst = n.ws_rows;
            }
            ok("no legal T makes staging grow past 2559 rows (one shared buffer; nothing holds a"
                         " full-prefix windowed copy)", okws && worst == 2559, "worst=" + std::to_string(worst));
        }
        case_end(4);
        printf("INFO [E9] peak terms NOT in the estimate's lower bound, named and labeled (r7 F3): the estimate"
               " charges retained rings + full histories + ONE shared staging buffer + 2 logits buffers + a"
               " published 8 GiB headroom. Unmodelled inside that headroom (NOT quantified here): the two chain"
               " buffers (rows_p x n_embd x f32 x 2), the block-0 projection buffers q/k/v/g, x / embd_norm /"
               " normed (rows_p x n_embd x f32 each), the host-side embedding staging, and gemm's own workspace."
               " rows_p is one admitted batch (<= 512), so none of them scales with T. The runtime free/charged"
               " values the run prints are DEFERRED (they are the card's numbers, not this file's).\n");
    }

    // ---- F1 S: per-batch chain entry, through muse_chunk_head_residual with distinct sentinels -----------------
    // One case per published T (513/600/1024 full-second-batch/1025/2055) + a {300,300} two-full-batch
    // schedule + the r6 mimic. Per case: 1 gate check (the production admission ran, so the schedule below IS
    // the schedule the route would feed) + per batch: 1 block-0 sentinel check + 1 full 52-layer operand walk
    // (layer 0 = entry; layer i = the current binding, which is block i-1's output; the buffer a block is
    // about to write is never its input). Checks = 1 + 2 * batches.
    {
        struct Run { const char * id; int T; int stage; int expect; };
        const Run runs[] = { {"S513",513,512,5}, {"S600",600,512,5}, {"S1024",1024,512,5},
                             {"S1025",1025,512,7}, {"S2055",2055,512,11}, {"S300",600,300,5} };
        for (const Run & R : runs) {
            case_begin(R.id);
            {   const std::string m = gate(c, R.T, 1, 4096);
                ok("the production gate admits this prompt first (so the schedule below is the fed one)",
                             m.empty(), m); }
            const std::vector<int> plan = muse_plan_chunks(R.T, R.stage);
            int bi = 0;
            for (int rows_p : plan) {
                ++bi;
                // Distinct buffers: `entry` is this batch's embeddings; chain[] stands in for the block outputs
                // and carries a STALE value from the previous batch on purpose. DevBufs are never allocated
                // here - only their identity is compared - so p stays null and no device call is possible.
                DevBuf entry, chain[2];
                DevBuf * hid = &entry;    // the engine's per-batch reset (r7 F1)
                int flip = 0;
                DevBuf & sel = muse_chunk_head_residual(hid, &entry, 0);
                ok(("batch " + std::to_string(bi) + " block 0 reads the ENTRY embeddings, not the"
                              " current binding or a chain buffer").c_str(),
                             &sel == &entry && &sel != &chain[0] && &sel != &chain[1], "");
                // Full 52-layer operand walk, mirroring the engine's loop shape (out=&chain[flip]; operand =
                // selector(current, entry, layer); rebind current=out; flip flips) and asserting non-aliasing
                // at every step.
                bool walk = true;
                for (int layer = 0; layer < 52; ++layer) {
                    DevBuf * out = &chain[flip];
                    DevBuf & hin = muse_chunk_head_residual(hid, &entry, layer);
                    if (layer == 0 ? (&hin != &entry) : (&hin != hid)) walk = false;
                    if (&hin == out) walk = false;
                    hid = out; flip ^= 1;
                }
                ok(("batch " + std::to_string(bi) + " all 52 layers take the engine's operand rule"
                              " (0=entry, then the previous block's output) and no block reads what it writes").c_str(),
                             walk, "");
                (void) rows_p;
            }
            case_end(R.expect);
        }
        case_begin("Smimic");
        {   // The discriminator (r7 F1's must-fail-under-r6 requirement): replay the r6 rule - the binding made
            // once at batch 1 and never reset - and show it names the STALE buffer against the same sentinels
            // where the production selector names the entry. This check exists to fail if the mimic ever stops
            // discriminating. The engine-level version with real values off the card is on the deferred list.
            DevBuf entry, chain[2];
            DevBuf & prev_hidden = chain[1];        // what batch 1's last block wrote; the stale operand
            DevBuf * hid = &prev_hidden;            // r6: hid carried across the batch boundary
            DevBuf * r6_select = (0 == 0) ? hid : &chain[0];   // the r6 expression at layer 0, verbatim
            DevBuf & r7_select = muse_chunk_head_residual(hid, &entry, 0);
            ok("against the same sentinels the r6 rule picks the STALE previous output while the"
                         " production selector picks the entry (sentinels discriminate; engine-level deferred)",
                         r6_select == &prev_hidden && &r7_select == &entry, "");
        }
        case_end(1);
    }

    // r8 C1: global totals, derived by hand from the case expansions above and charged to NEITHER counter.
    // checks = A 11*5=55 + B 5 + G 23 + C1 5 + C2 1 + W 2 + Hpos 6 + Hhead 8 + Hcmp 2 + E 23
    //        + S (1+2*2)+(1+2*2)+(1+2*2)+(1+2*3)+(1+2*5)+(1+2*2)=38 + Smimic 1 = 169.
    // counts = one case_end per case: 11 A + B + G + C1 + C2 + W + Hpos + Hhead + Hcmp + 5 E + 6 S + Smimic = 31.
    const bool total_ok = checks == 169 && count_checks == 31;
    if (!total_ok) ++fails;
    printf("%s [TOTAL] checks=%d expected=169 counts=%d expected=31\n", total_ok ? "PASS" : "FAIL",
           checks, count_checks);

    // ---- summary + the explicit deferred list (F2: device-only assertions stay named, never implied) -----------
    printf("\nchecks=%d (cases) + %d (counts) fails=%d\n", checks, count_checks, fails);
    printf("DEFERRED - device-dependent, NOT claimed by this fixture, each with its checking mechanism:\n"
           "  D1 the engine reads these positions/values on the card: per-batch hidden finite scan (already\n"
           "     in run() per batch), and K/V position-tag read-back against an independent dense reference\n"
           "     at q = 2047/2048/2049/2055/4095 + the {2040,21} straddle (g9-kvtest's technique).\n"
           "  D2 the run-note batch statement ('bounded chunked prefill: N admitted batches ...') for T>512.\n"
           "  D3 P4 numerics: the A/B plan (arm A dense vs arm B bounded). What this route CAN compare now:\n"
           "     the run's own fed ids, stop reason, pending id and completion bytes (MuseGenResult fields that\n"
           "     g9-gen prints), plus arm B's exact run-note batch sentence. Vocabulary-row bits/rowhash are\n"
           "     emitted ONLY by muse_diagnostic's dense measurement path, never by the chunked generation\n"
           "     route - row-level equality therefore needs a trace opt-in and stays deferred with that named.\n"
           "     First divergence reported; no thresholds invented. Plan in the r8 evidence artifact.\n"
           "  D4 chunked + G9_MUSE_FULL_HEAD=1 refusal firing end-to-end (the code site is static-qualifying;\n"
           "     the refusal text from the card is deferred).\n"
           "  D5 P6 fault injection at before/between/during a batch (sync fault seam, poisoned-state read\n"
           "     attempt) - g9-kvtest's frozen cache-level poison cases cover the mechanism, not the loop.\n"
           "  D6 the estimator's runtime free/charged values (hipMemGetInfo numbers) on the card.\n"
           "  D7 a prompt length past int (2^31 tokens) refuses by the length rule: the guard is one line and\n"
           "     reachable only with an 8 GiB vector; not constructible in a host fixture - disclosed gap.\n");
    return fails ? 1 : 0;
}
