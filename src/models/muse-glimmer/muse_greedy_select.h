// BL-117 / M176-S09 (r3, hardened in r4): opt-in device top-1 + runner-up selection for the Muse greedy
// generation path.
//
// What this is. The accepted generation path (MuseModel::run and muse_greedy through it) reads every step's
// capped logits row back to the host - the real file's row is n_vocab f32 = 202048 floats = 808,192 bytes per
// step - and runs its own argmax there (muse_diag.hip's run_head: strict > so the lowest index wins a tie,
// second place scanned over the whole row excluding the winner, the margin formed in double from the two f32
// values, a non-finite value anywhere in the projected extent refusing the whole run before anything is
// selected). This file offers the SAME selection computed on the device for the greedy route only: a bounded
// two-launch scan over the one row the run feeds from, plus one fixed 32-byte typed readback. On the eligible
// fast path the host never receives the logits at all; the device row itself is never consumed or moved here -
// it stays in the head's own buffer, which is where the scoring path (score_chunk) and the diagnostic ladder
// read their full logits, and both of those keep calling run_head WITHOUT a selector and so keep their
// accepted host path byte for byte. The caller (run_head's device branch) additionally restricts this path to
// heads that projected exactly ONE row (Tr == 1), so the device scan covers exactly the extent the accepted
// host finite-check covers for such a head; a head projecting more rows keeps the host path and its scan of
// every projected float, including under G9_MUSE_FULL_HEAD.
//
// Selection rules, stated once (identical to the host rule it replaces, per element and per tie):
//   - winner:  the first i in [0, V) whose value beats the running best under strict `>`, scanning i ascending.
//              Ties therefore go to the LOWEST index, including ties between +0.0f and -0.0f (IEEE `>` makes
//              them equal, so the earlier index wins whichever sign each carries).
//   - runner-up: EXACT top-two, every row, no exceptions. The host reaches second place by re-scanning the
//              whole row with `i != best` under strict `>` ascending; the device reproduces that result by
//              carrying TWO distinct candidates (a best and a second) through every reduction - per-thread
//              slice, block tree fold, per-block scratch slot and the final combine - merging pairs of
//              disjoint candidate sets under the total order "greater value wins, then lower index". A
//              top-two fold over disjoint sets is associative and order-independent, so the device's pair
//              equals the host's two passes exactly: same IDs, same f32 words, same margin in every case,
//              including same-block unequal pairs (V=2, [2,1] -> 0 then 1), same-block ties, ties that split
//              across blocks, three-way ties, all-equal rows (0 then 1), tied runner-ups (lower ID) and a
//              partially covered last block. With V == 1 there is no runner-up and second stays -1;
//              selection is therefore offered only for V >= 2, and on any row whose values are ALL finite
//              the returned pair is guaranteed valid (both >= 0) and distinct - the launcher throws rather
//              than returning a finite row without an exact pair.
//   - validity: the count of non-finite values (NaN, +-inf) in the row and the MINIMUM index (the first, in
//              ascending order) among them, totalled and minimised across every lane, block and combine -
//              never a first-seen-wins race. A row with a non-finite value is NOT SELECTED from: the caller
//              gets the count and the first index so it can refuse the step exactly as the host scan refuses
//              today, in the same message, and no id from such a row is ever fed. Non-finite values are also
//              excluded from candidacy entirely (bit test: all-ones exponent), so a NaN or +-inf never
//              occupies a candidate slot and cannot poison the pair; on a poisoned row the winner fields
//              therefore describe the finite subset (or -1) and carry no selection meaning - the refusal is
//              the contract. On all-finite rows the exclusion changes nothing.
//   - margin:  formed by the caller in double from the two returned f32 words - (double)f32(best) -
//              (double)f32(second) - the identical expression the host rule and the row table use, including
//              its sign on zeros ((double)(-0.0f) - (double)(+0.0f) is -0.0, the reverse +0.0).
//
// Bounded scratch, no hidden state: the caller owns one workspace (see muse_sel_scratch_bytes) and one result
// slot for the lifetime of its request (or handle); every successful launch pair fully overwrites both.
// Nothing here allocates, reads an environment variable, or persists anything between calls - a fresh request
// reusing the workspace sees only what its own launches wrote. Work is queued on the caller's stream and the
// readback is an async copy on that same stream followed by a stream synchronize, so it is ordered after the
// scale+softcap kernel that produced the row without any in-launch synchronization. SERIALIZATION: one
// workspace belongs to one handle and must be driven by at most one run at a time - exactly the contract
// MuseModel already documents ("One run at a time per handle; a caller that has several threads serialises
// them itself (the server's Muse engine holds a mutex)"); two threads sharing a handle would also share this
// workspace and must not run concurrently, which that contract already forbids. Serialization is a NORMAL-
// PATH contract and not a failure-safety argument: what happens when a call fails partway is the contract
// below, and it holds regardless of serialization.
//
// Failure contract (r3, hardened in r4; this is what a throw does and does not leave behind):
//   - The device sequence is scan launch, combine launch, async readback copy, stream synchronize. Anything
//     that can fail after work is issued is answered by ONE RULE: work is reused only after its completion is
//     PROVEN. "Proven" means a hipStreamSynchronize on the caller's stream returned success - either the
//     sequence's own sync or, when a launch or the copy threw first, a single post-failure drain attempt made
//     inside this function. A sync that itself fails proves nothing, and a success-only design does not cover
//     the failure paths at all, so:
//   - QUARANTINE: when work MIGHT have been issued (anything past the first launch point was reached) and
//     completion cannot be proven, the workspace is quarantined (quarantined becomes true, first_error names
//     the first failure that left work unproven - and BOTH are stored allocation-free, before sel_fail builds
//     any message, so even a bad_alloc from the diagnostic cannot leave unproven work unquarantined). A
//     quarantined workspace is never used again automatically: muse_greedy_select refuses every later call by
//     name BEFORE launching anything, and production refuses the affected REQUEST at entry instead of silently
//     falling through to the host path (r4; the r3 silent fallback kept issuing work on a stream whose
//     outstanding work could not be proven). Only a PROVEN drain releases the quarantine - an explicit
//     muse_sel_try_recover whose synchronize returned success - or muse_sel_workspace_teardown, which frees
//     the workspace's buffers only after its OWN drain succeeds; if even that drain fails the buffers AND the
//     host landing pad are deliberately leaked and stated on stderr, because freeing memory an outstanding
//     kernel may still read or write is worse than a bounded leak. There is no automatic retry and no
//     automatic recovery anywhere: a mid-request quarantining failure unwinds the request as it always did.
//   - The caller's output record `out` is NEVER written by a failing call. The async copy lands in the
//     workspace's own HEAP result_host pad, never in caller memory, so no throw can unwind a stack record
//     while a device write still targets it, and an unproven copy's target outlives even the workspace
//     object (it is leaked, not freed, in that case); `out` is filled last, from the local decode, only after
//     the sequence's own sync succeeded and the pair validated. A failed call therefore leaves no stale
//     result, id or word - there is nothing to distinguish it from a never-issued call except the counters.
//   - Counters: d2h_bytes advances only on a completed selection (unchanged). `failures` counts every call
//     that threw here, including argument and quarantine refusals; it never resets, so the first error stays
//     attributable alongside first_error.
//   - Pre-existing HIP errors are distinguished BEFORE anything is issued: the call consumes the thread's last
//     error first (hipGetLastError) and, if one was set, refuses with it named as pre-existing before any
//     launch - nothing of ours is outstanding then, so no quarantine, and the following call sees a clean
//     slate. Every later error is therefore attributable to this call's own launches.
//   - Lifetimes around a quarantining failure (r4): EVERY target an outstanding kernel could still READ or
//     WRITE must stay alive until completion is proven. The workspace's own targets are scratch, the result
//     slot and the HEAP landing pad result_host: teardown leaks all three together when its drain fails, so
//     they outlive even ~MuseModel. The INPUT row is the caller's - an outstanding scan may still be reading
//     it - so the contract is: keep the row (or leak it) until the call succeeded, the workspace was released,
//     or a proven drain lifted the quarantine. Production satisfies it at the one call site that exists: the
//     logits buffers a failing request had allocated (result_norm, pre-cap, capped) are moved into a
//     never-freed process-lifetime shelf in muse_diag.hip before the exception propagates, stated on stderr -
//     r3 let exactly those buffers free under a possibly-outstanding scan as run_head unwound. The stream
//     must stay valid until every call made with the workspace has returned and until teardown; the engine's
//     stream outlives both.
//   - ~MuseModel's release of this workspace, and the fixture's, go through the SAME shared transition -
//     muse_sel_workspace_teardown - so the production path and the tested path are one path.
//
// Fault seam for tests only (production never installs it): muse_sel_set_fault_hook lets a fault-path test
// force each HIP stage of this sequence to report failure and grade the transition above - pre-issue refusal,
// launch failure with drain, failed copy, failed sync and failed drain, the next call, teardown - on the real
// production code. With the hook unset (the production state) the sequence is exactly as documented.
//
// Exception safety of the ALLOCATION is the CALLER's job (production does it in the MuseModel constructor:
// if the second allocation fails it frees the first before the exception escapes, because a failed
// construction never reaches ~MuseModel). muse_greedy_select itself allocates exactly one thing (r4): the
// fixed-size HEAP landing pad for its readback, malloc'd once per workspace BEFORE that call issues anything
// (so a failure to allocate is a pre-issue refusal with nothing outstanding), freed only by a proven-drain
// teardown, and deliberately leaked otherwise. The failure paths themselves allocate nothing before storing
// their state.
//
// Integration boundary with concurrent work. BL-116 (quantized KV runtime, S06/Ember 1) and BL-117's own
// graph-replay half (Ember 3, around the frozen c7012c47 selector) touch neither these files nor the two call
// sites that opt in below; this selection step is independent of both: it changes only WHERE a step's top-1
// and runner-up are computed for the greedy route. Nothing here captures or replays a graph - a future replay
// adapter can capture these two kernel launches like any other pair because they take stable pointers and
// never synchronize inside a launch. No speed claim is made or implied; execution timing is a separate,
// later review's question.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// Selection bounds. MUSE_SEL_MAX_VOCAB caps the vocabulary this scan serves (well past the real file's
// 202048); anything outside [2, MUSE_SEL_MAX_VOCAB] is refused by name at call time, before any launch.
#define MUSE_SEL_MAX_VOCAB 1048576

// Fixed launch shape: 256 threads per block (the module's established block width), and a grid whose
// block count is capped here. V <= MUSE_SEL_MAX_VOCAB always fits the capped grid, so the cap is a shape
// bound, not a vocabulary refusal.
#define MUSE_SEL_BLOCK_THREADS 256
#define MUSE_SEL_MAX_BLOCKS 1024

// The typed readback: one fixed-size record per selection, written in full by every successful launch pair.
// score_word / second_word are the raw IEEE bit patterns of the two f32 values (so a refusal or a review
// can quote exact words, and a signed-zero tie is visible); margin is NOT stored here - the caller forms it
// in double from the two words, the one accepted rule.
struct MuseSelResult {
    int32_t best;         // winning vocabulary id; -1 only on a poisoned row whose finite subset is empty
    int32_t second;       // runner-up id; -1 only when V == 1 or a poisoned row has fewer than two finite values
    uint32_t score_word;  // bit pattern of the winner's value
    uint32_t second_word; // bit pattern of the runner-up's value; the winner's word again when there is no runner-up
    uint64_t nonfinite;   // count of non-finite values in the row
    uint64_t first_bad;   // smallest index among the non-finite values, or (uint64_t)-1 when nonfinite == 0
};

// The caller-owned workspace and result slot. Allocate `scratch` and `result` with hipMalloc on the same
// device as the logits row; muse_sel_scratch_bytes(v) is the exact size for a vocabulary v, and the scratch
// fits a call when its size is at least muse_sel_scratch_bytes(MUSE_SEL_MAX_VOCAB) for any supported v.
// `d2h_bytes` counts the bytes this interface has copied device-to-host through the workspace (the fast
// path's whole per-step readback); muse_greedy_select increments it once per completed selection.
struct MuseGreedySel {
    void * scratch = nullptr;
    size_t scratch_bytes = 0;
    int result_rows = 1;   // allocated result slots and maximum batch size
    struct MuseSelResult * result = nullptr;
    unsigned long long d2h_bytes = 0;
    // enabled is the CALLER's switch: production sets it from the per-handle opt-in after checking the
    // file's vocabulary is selectable; muse_greedy_select itself does not consult any environment.
    bool enabled = false;
    // Failure state (see the failure contract above). quarantined is set only by a failure whose completion
    // could not be proven; while it is true no call issues anything on this workspace, and production refuses
    // requests on the handle until a proven drain releases it (muse_sel_try_recover). first_error quotes the
    // quarantining failure; failures counts every call that threw. All three are maintained only by
    // muse_greedy_select. first_error is a FIXED buffer (r4): sel_fail fills it with snprintf before it
    // touches any diagnostic, so storing the first cause allocates nothing and cannot itself fail - an
    // empty string means no quarantining failure has happened.
    bool quarantined = false;
    unsigned long long failures = 0;
    char first_error[256] = {};
    // The async readback's landing point (r4): workspace-owned HEAP memory, never caller memory, so an
    // outstanding copy can only ever touch this workspace - and so it OUTLIVES the workspace object. It is
    // allocated once by muse_greedy_select before that call launches anything; muse_sel_workspace_teardown
    // frees it only when its drain proved completion, and deliberately leaks it otherwise. Freeing it
    // unproven would hand an unfinished device copy a reclaimed buffer - embedded-in-the-object staging
    // (r3) died with ~MuseModel exactly that way. NULL until first use.
    unsigned char * result_host = nullptr;
    // Nonthrowing per-handle retention for caller device buffers (result_norm, pre-cap, capped) when a
    // selection fails with completion UNPROVEN (BL-117.3 r5). Fixed capacity inside the handle itself:
    // zero heap allocation during exception unwind, zero shared global state across handles. Released
    // ONLY after a proven stream drain in muse_sel_try_recover or muse_sel_workspace_teardown; left
    // deliberately unfreed if teardown cannot prove completion.
    static constexpr int MAX_HELD_BUFS = 3;
    void * held_bufs[MAX_HELD_BUFS] = {};
    int held_buf_count = 0;
};

// Detach a caller DevBuf into the workspace's pre-owned per-handle retention slots without allocating or
// throwing. Always clears dev_ptr/dev_bytes so caller unwind cannot hipFree under an unproven kernel.
inline void muse_sel_retain_buf(struct MuseGreedySel * sel, void *& dev_ptr, size_t & dev_bytes) noexcept {
    if (dev_ptr == nullptr) return;
    if (sel != nullptr && sel->held_buf_count < MuseGreedySel::MAX_HELD_BUFS) {
        sel->held_bufs[sel->held_buf_count++] = dev_ptr;
    }
    dev_ptr = nullptr;
    dev_bytes = 0;
}

// Exact scratch size needed to select a row of `v` values (worst-case grid). Returns 0 for a v the scan
// will refuse, so a caller can size-and-check with one call.
size_t muse_sel_scratch_bytes(int v);

// Bytes one completed selection moves device-to-host (the fixed record). The eager path moves
// (size_t)v * sizeof(float) per step instead; the fast path's eligibility test is exactly this difference.
size_t muse_sel_d2h_bytes(void);

// True when a row of `v` values is selectable by this interface ([2, MUSE_SEL_MAX_VOCAB]).
bool muse_sel_selectable(int v);

// Run one selection: scans `row` (exactly v f32 values on the device) on `st`, then copies the record into
// the workspace's own result_host pad (heap; malloc'd before anything is issued if this workspace has none
// yet) on the same stream and synchronizes that stream, and only then fills *out (host). Every invalid
// argument (null row, unusable sel, null scratch/result, scratch smaller than muse_sel_scratch_bytes(v), v
// outside [2, MUSE_SEL_MAX_VOCAB]), a landing pad that cannot be allocated, throws std::runtime_error
// prefixed "muse-greedy-select:" BEFORE anything is issued, and so does a quarantined workspace (naming
// first_error) and a HIP error that existed before the call was issued (named as pre-existing). A device
// error at any launch or the copy throws with the failing call named after a single post-failure drain
// attempt: if that drain proves completion the workspace stays usable; if it does not, the workspace is
// quarantined - the failure STATE and first cause are stored first, allocation-free - and every later call
// is refused. `out` is NEVER written by a failing call - no stale result, id or counter. A finite row whose
// returned pair is not valid and distinct also throws rather than returning a selection the host rule could
// not have made (completion is proven by then, so no quarantine).
// Select each contiguous vocabulary row and transfer only the typed results.
void muse_greedy_select_rows(MuseGreedySel * sel, const float * logits, int vocab, int rows,
                             hipStream_t st, MuseSelResult * out);
void muse_greedy_select(struct MuseGreedySel * sel, const float * row, int v, hipStream_t st,
                        struct MuseSelResult * out);

// Release a workspace: attempt one drain of `st` first; only when completion is PROVEN are the device
// buffers AND the heap landing pad freed and their pointers nulled. A workspace that cannot be drained is
// left untouched (all three pointers intact - nothing any outstanding kernel could still touch is freed,
// stated on stderr, counted by muse_sel_teardown_leaks) - freeing it under an outstanding kernel is the
// failure this transition exists to prevent. A workspace with nothing allocated returns FREED without
// touching the stream. This is the single teardown path used by ~MuseModel and by the fixture.
enum MuseSelTeardown {
    MUSE_SEL_TEARDOWN_FREED = 0,
    MUSE_SEL_TEARDOWN_LEAKED_UNDRAINED = 1
};
MuseSelTeardown muse_sel_workspace_teardown(struct MuseGreedySel * sel, hipStream_t st);
unsigned long long muse_sel_teardown_leaks(void);   // workspaces deliberately kept unfreed, process-wide

// Lift a quarantine ONLY on proven completion (r4). Attempts one synchronize of `st` (the DRAIN fault-seam
// stage applies to it, so the fault-path test can force both outcomes); if it returns success the work that
// could not be proven has now been proven complete, quarantined becomes false, and 1 is returned -
// first_error is KEPT as provenance (a released quarantine still says what quarantined it). If the drain
// fails, 0 is returned and the quarantine stands unchanged. Nothing in the per-step production path calls
// this automatically (automatic retry was rejected as D9): MuseModel::run and the run_head selection point
// each ask it ONCE when a request arrives on a quarantined handle - a proven drain is exactly the
// "recovery is proven" condition under which a following request may proceed; unproven refuses that request
// before issuing anything on the handle.
int muse_sel_try_recover(struct MuseGreedySel * sel, hipStream_t st);

// Fault seam, TESTS ONLY (production never installs a hook; with none set behaviour is exactly as above).
// When installed, before reporting each stage's result the selector asks the hook; a hook answer other than
// hipSuccess replaces that stage's real answer, so a test can drive every failure transition through the
// production code. `call_index` counts calls of that stage (1-based) so a test can fail the sequence's own
// sync but let the post-failure drain through, or fail both.
#define MUSE_SEL_STAGE_SCAN_LAUNCH    1
#define MUSE_SEL_STAGE_COMBINE_LAUNCH 2
#define MUSE_SEL_STAGE_READBACK_COPY  3
#define MUSE_SEL_STAGE_SYNC           4
#define MUSE_SEL_STAGE_DRAIN          5
#define MUSE_SEL_STAGE_TEARDOWN_SYNC  6
typedef hipError_t (*muse_sel_fault_fn)(int stage, int call_index);
void muse_sel_set_fault_hook(muse_sel_fault_fn fn);

// The independent CPU oracle of the accepted host rule, for regression fixtures to compare against without
// reusing the kernel or the production call sites. It is the host rule transcribed exactly as muse_diag.hip's
// run_head applies it (best: strict > ascending from index 0; second: strict > ascending over i != best),
// plus the validity fields (count, first index) and the words. It mirrors the host literally, which means
// that on a POISONED row its winner fields are what the host's raw scan would have reached had it not
// refused the run; the device instead excludes non-finite values from candidacy there. That difference is
// gradeable only on rows the caller would refuse anyway - fixtures grade the winner fields against this
// oracle on FINITE rows and the validity fields on every row.
struct MuseSelOracle {
    int best;
    int second;
    unsigned int score_word, second_word;
    unsigned long long nonfinite, first_bad;   // first_bad == ~0ull when none
};
inline struct MuseSelOracle muse_sel_oracle(const float * r, int v) {
    if (r == nullptr || v < 2) throw std::runtime_error("muse-greedy-select: the oracle takes a row of at"
                                                        " least two values, like the device scan; refused by"
                                                        " name, not guessed");
    struct MuseSelOracle o;
    o.best = 0;
    for (int i = 1; i < v; ++i) {
        if (r[i] > r[o.best]) o.best = i;                 // strict >: lowest index wins a tie
    }
    o.second = -1;
    for (int i = 0; i < v; ++i) {
        if (i != o.best && (o.second < 0 || r[i] > r[o.second])) o.second = i;
    }
    o.nonfinite = 0; o.first_bad = ~(unsigned long long) 0;
    for (int i = 0; i < v; ++i) {
        unsigned int bits = 0;
        std::memcpy(&bits, &r[i], sizeof bits);
        // Bit test, not std::isfinite: exponent all-ones is +-inf (zero mantissa) or NaN (nonzero), and
        // the oracle keeps that visible in exactly the way the device scan classifies a value.
        const bool bad = ((bits >> 23u) & 0xffu) == 0xffu;
        if (bad) {
            if (o.nonfinite == 0) o.first_bad = (unsigned long long) i;
            ++o.nonfinite;
        }
    }
    std::memcpy(&o.score_word, &r[o.best], sizeof o.score_word);
    if (o.second >= 0) std::memcpy(&o.second_word, &r[o.second], sizeof o.second_word);
    else o.second_word = o.score_word;
    return o;
}
