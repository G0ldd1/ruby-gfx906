// BL-117 / M176-S09 (r3, hardened in r4): device side of the opt-in greedy top-1 + runner-up selection. See
// muse_greedy_select.h for the rules - including the failure contract (proven completion before any reuse,
// allocation-free quarantine state, caller records never written by a failing call, and r4: every target an
// outstanding kernel could touch - scratch, result slot, heap landing pad, and the caller's input row via
// production's leak-shelf - stays alive until completion is proven). This file implements exactly those
// rules and nothing else.
//
// Shape: two launches on the caller's stream, no in-launch synchronization; the only allocation anywhere is
// the workspace's once-created heap landing pad, made before the first launch of the first call (r4).
//   launch 1 (k_sel_scan):   grid of at most MUSE_SEL_MAX_BLOCKS blocks x MUSE_SEL_BLOCK_THREADS threads.
//                            Each thread folds its own strided slice of the row into a PAIR of distinct
//                            candidates plus a non-finite count and its minimum index, then the block folds
//                            pairs through shared memory and writes ONE pair of block candidates (plus the
//                            block's count and minimum bad index) to scratch.
//   launch 2 (k_sel_combine): one block, one thread, folding the block candidate pairs by the same rule and
//                            writing the complete fixed record. The stream orders launch 2 after every
//                            launch-1 block, so the scratch needs no atomics and no generation counter.
//
// Why the fold reproduces the host's two ascending scans exactly: order the candidates by "greater f32 value
// wins; on equal value (IEEE ==, so +0.0f and -0.0f are equal) the lower index wins" - a strict total order
// over distinct indices. Carrying the best TWO distinct elements of a set under a total order and merging two
// such pairs by re-inserting each element of one into the other yields the best two of the union, whatever
// order the merges happen (an associative top-two fold). The host's first pass is the best of the whole row
// under this order - ties to the lowest index, signed zeros equal - and its second pass (skip the winner's
// index) is exactly the second-best distinct element, so the fold's pair equals the host's two passes: same
// IDs, same words, same margin, on every finite row. Non-finite values are excluded from candidacy by the
// bit test (all-ones exponent) before any insert, so they can neither win a slot nor poison comparisons; a
// NaN or +-inf also makes IEEE `>` false, so even without the exclusion it could not displace a candidate,
// and the exclusion only also removes +-inf, which the host's raw scan WOULD have ranked first - on rows
// that every path refuses before selecting, where the winner fields carry no selection meaning by contract.
// Non-finite validity sums across lanes/blocks and takes the MINIMUM bad index at every step (never a
// first-seen-wins race: bad indices 1 and 128 in one block report 1), then again at the combine.
#include "muse_greedy_select.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

struct SelScratch {
    unsigned int count;                      // number of block candidates written by the current launch pair
    float v1[MUSE_SEL_MAX_BLOCKS];           // block best value / index
    int i1[MUSE_SEL_MAX_BLOCKS];             // -1 marks "this block held no finite candidate"
    float v2[MUSE_SEL_MAX_BLOCKS];           // block runner-up value / index (distinct from i1 when >= 0)
    int i2[MUSE_SEL_MAX_BLOCKS];
    unsigned long long nonfinite[MUSE_SEL_MAX_BLOCKS];
    unsigned long long first_bad[MUSE_SEL_MAX_BLOCKS];   // ~0ull when the block saw none
};

// The total order: true when candidate (v,i) outranks (w,j). `i < 0` is "no candidate", outranked by
// everything real. Equal values fall to the lower index; equal indices cannot occur between disjoint sets.
__host__ __device__ static inline bool sel_better(float v, int i, float w, int j) {
    return i >= 0 && (j < 0 || v > w || (v == w && i < j));
}
// Insert (v,i) - which must be distinct from every index already in the pair - into the best-two pair.
__host__ __device__ static inline void sel_insert2(float v, int i, float * v1, int * i1, float * v2, int * i2) {
    if (sel_better(v, i, *v1, *i1)) { *v2 = *v1; *i2 = *i1; *v1 = v; *i1 = i; return; }
    if (sel_better(v, i, *v2, *i2)) { *v2 = v; *i2 = i; }
}
// Merge pair (w1,j1),(w2,j2) - disjoint indices from the pair being merged into - into that pair.
__host__ __device__ static inline void sel_merge2(float w1, int j1, float w2, int j2,
                                                  float * v1, int * i1, float * v2, int * i2) {
    sel_insert2(w1, j1, v1, i1, v2, i2);
    sel_insert2(w2, j2, v1, i1, v2, i2);
}
__host__ __device__ static inline unsigned int sel_word(float x) {
    unsigned int b;
    std::memcpy(&b, &x, sizeof b);
    return b;
}
__host__ __device__ static inline bool sel_bad(float x) {
    return ((sel_word(x) >> 23) & 0xffu) == 0xffu;   // exponent all-ones: +-inf or NaN
}

__global__ static void k_sel_scan(const float * __restrict__ row, const int v, SelScratch * __restrict__ sc) {
    row += (size_t) blockIdx.y * v;
    sc += blockIdx.y;
    __shared__ float sv1[MUSE_SEL_BLOCK_THREADS], sv2[MUSE_SEL_BLOCK_THREADS];
    __shared__ int si1[MUSE_SEL_BLOCK_THREADS], si2[MUSE_SEL_BLOCK_THREADS];
    __shared__ unsigned long long sb[MUSE_SEL_BLOCK_THREADS];   // non-finite count
    __shared__ unsigned long long sf[MUSE_SEL_BLOCK_THREADS];   // minimum bad index seen, ~0 for none
    const int tid = (int) threadIdx.x;
    const int stride = (int) gridDim.x * (int) blockDim.x;
    float v1 = 0.0f, v2 = 0.0f; int i1 = -1, i2 = -1;
    unsigned long long cc = 0, cf = ~(unsigned long long) 0;
    for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < v; i += stride) {
        const float x = row[i];
        if (sel_bad(x)) {
            if ((unsigned long long) i < cf) cf = (unsigned long long) i;   // MINIMUM, never first-seen
            ++cc;
            continue;                                                        // never a candidate
        }
        sel_insert2(x, i, &v1, &i1, &v2, &i2);
    }
    sv1[tid] = v1; si1[tid] = i1; sv2[tid] = v2; si2[tid] = i2; sb[tid] = cc; sf[tid] = cf;
    __syncthreads();
    for (int off = blockDim.x / 2u; off > 0u; off >>= 1) {
        if (tid < off) {
            sel_merge2(sv1[tid + off], si1[tid + off], sv2[tid + off], si2[tid + off],
                       &sv1[tid], &si1[tid], &sv2[tid], &si2[tid]);
            sb[tid] += sb[tid + off];
            if (sf[tid + off] < sf[tid]) sf[tid] = sf[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        // The whole block candidate slot (both pairs, count, min bad) is written unconditionally so every
        // slot this launch pair covers is fully initialized; a block whose slice held no finite value marks
        // its candidates -1. The stream orders the combine launch after every scan block, so no fence or
        // flag is needed.
        sc->v1[blockIdx.x] = sv1[0];
        sc->i1[blockIdx.x] = si1[0];
        sc->v2[blockIdx.x] = sv2[0];
        sc->i2[blockIdx.x] = si2[0];
        sc->nonfinite[blockIdx.x] = sb[0];
        sc->first_bad[blockIdx.x] = sf[0];
        if (blockIdx.x == 0) sc->count = gridDim.x;
    }
}

__global__ static void k_sel_combine(SelScratch * __restrict__ sc, struct MuseSelResult * __restrict__ out) {
    if (threadIdx.x != 0) return;
    sc += blockIdx.x;
    out += blockIdx.x;
    const unsigned int n = sc->count;
    float v1 = 0.0f, v2 = 0.0f; int i1 = -1, i2 = -1;
    unsigned long long cc = 0, cf = ~(unsigned long long) 0;
    for (unsigned int b = 0; b < n; ++b) {
        sel_merge2(sc->v1[b], sc->i1[b], sc->v2[b], sc->i2[b], &v1, &i1, &v2, &i2);
        cc += sc->nonfinite[b];
        if (sc->first_bad[b] < cf) cf = sc->first_bad[b];
    }
    struct MuseSelResult r;
    r.best = i1;
    r.second = i2;
    std::memcpy(&r.score_word, &v1, sizeof v1);
    if (i2 >= 0) std::memcpy(&r.second_word, &v2, sizeof v2);
    else std::memcpy(&r.second_word, &v1, sizeof v1);
    r.nonfinite = cc;
    r.first_bad = cc != 0 ? cf : ~(unsigned long long) 0;
    *out = r;
}

size_t muse_sel_scratch_bytes(int v) {
    if (!muse_sel_selectable(v)) return 0;
    return sizeof(SelScratch);
}

size_t muse_sel_d2h_bytes(void) { return sizeof(struct MuseSelResult); }

bool muse_sel_selectable(int v) { return v >= 2 && v <= MUSE_SEL_MAX_VOCAB; }

// ---- failure machinery (r3, r4): the contract is muse_greedy_select.h's "Failure contract" section -------
//
// One rule past the first launch point: work is reused only after a hipStreamSynchronize has PROVEN it
// complete. A failed sync proves nothing, so a single post-failure drain decides: proven -> the workspace
// stays usable; not proven -> quarantine, and no later call issues anything on it. Every throw leaves the
// caller's output record untouched; the async copy lands in the workspace's heap-owned pad, so an unproven
// copy can never be writing caller (possibly stack) memory after a call unwinds, and that pad is leaked -
// never freed - when completion is unproven, so it outlives even the destructed workspace object.

static muse_sel_fault_fn sel_fault_hook = nullptr;         // production: never installed
static unsigned long long sel_stage_calls[7];              // 1-based per-stage counts, for the hook's index
static unsigned long long sel_teardown_leaks = 0;

void muse_sel_set_fault_hook(muse_sel_fault_fn fn) { sel_fault_hook = fn; }

// The hook's forced answer for a stage, or hipSuccess when no hook is set. The real call is ALWAYS executed
// as well (a forced failure stands in for the stage's report, not for the stage itself), so the test drives
// the production transitions with production side effects.
static hipError_t sel_hook(int stage) {
    if (sel_fault_hook == nullptr) return hipSuccess;
    ++sel_stage_calls[stage];
    return sel_fault_hook(stage, (int) sel_stage_calls[stage]);
}

// (r4: the old sel_msg helper is gone - every failure message is now built after the failure state is
// stored, and the post-issue paths build it with snprintf into a fixed buffer so the store path itself
// cannot fail partway.)

// A stage failed where work might be outstanding: attempt the one drain that proves completion, consume the
// thread's sticky error so the NEXT call attributes pre-existing errors cleanly, then leave the workspace
// usable (completion proven) or quarantine it (not proven). Never touches the caller's output record.
// r4 ORDERING, deliberately: the failure STATE (failures, quarantined) and the FIRST CAUSE (first_error, via
// snprintf into its fixed buffer) are stored before ANY diagnostic is built, and the store path itself
// allocates nothing - so even a std::bad_alloc from building the thrown message cannot leave work whose
// completion was not proven sitting on an unquarantined workspace.
[[noreturn]] static void sel_fail(struct MuseGreedySel * sel, bool issued, const char * what, hipError_t e,
                                  hipStream_t st) {
    bool drained = true;  // nothing issued -> nothing of ours can be outstanding on this stream
    hipError_t drain = hipSuccess;
    if (issued) {
        drain = hipStreamSynchronize(st);
        const hipError_t hk = sel_hook(MUSE_SEL_STAGE_DRAIN);
        if (hk != hipSuccess) drain = hk;
        drained = (drain == hipSuccess);
    }
    (void) hipGetLastError();
    ++sel->failures;                          // allocation-free store, first
    if (!drained) {
        if (sel->first_error[0] == '\0')      // first cause, kept verbatim (truncated only past 255 chars)
            std::snprintf(sel->first_error, sizeof sel->first_error, "%s: %s", what, hipGetErrorString(e));
        sel->quarantined = true;              // ...and the state, all before any diagnostic below
        char msg[640];
        std::snprintf(msg, sizeof msg,
                      "%s; this failure came after work was issued and the post-failure stream synchronize did"
                      " NOT prove completion (%s), so the workspace is QUARANTINED: no later call launches on"
                      " it, teardown frees its buffers only after a drain proves completion, and this request's"
                      " device input buffers are deliberately kept alive. The caller's output record was not"
                      " written", sel->first_error, hipGetErrorString(drain));
        throw std::runtime_error(msg);
    }
    char msg[512];
    std::snprintf(msg, sizeof msg,
                  "muse-greedy-select: %s: %s; the post-failure stream synchronize proved completion, so the"
                  " workspace stays usable. The caller's output record was not written",
                  what, hipGetErrorString(e));
    throw std::runtime_error(msg);
}

void muse_greedy_select_rows(MuseGreedySel * sel, const float * row, int v, int rows,
                             hipStream_t st, MuseSelResult * out) {
    if (sel == nullptr)
        throw std::runtime_error("muse-greedy-select: the selection needs a workspace; a null workspace pointer"
                                 " is refused before any launch");
    if (sel->scratch == nullptr || sel->result == nullptr || out == nullptr) {
        ++sel->failures;   // failures counts every call this function threw on (a null `sel` cannot count)
        throw std::runtime_error("muse-greedy-select: the selection needs a workspace with its scratch and"
                                 " result slot and an output record; a null argument is refused before any"
                                 " launch");
    }
    if (row == nullptr) {
        ++sel->failures;
        throw std::runtime_error("muse-greedy-select: the logits row pointer is null; nothing launched");
    }
    if (!muse_sel_selectable(v)) {
        ++sel->failures;
        throw std::runtime_error("muse-greedy-select: vocabulary " + std::to_string(v) + " is outside [2, " +
                                 std::to_string(MUSE_SEL_MAX_VOCAB) + "], the row this scan can select; nothing"
                                 " launched");
    }
    if (rows < 1 || rows > 16 || rows > sel->result_rows) {
        ++sel->failures;
        throw std::runtime_error("muse-greedy-select: batch exceeds allocated rows");
    }
    const size_t bytes = rows * sizeof(MuseSelResult);
    const size_t need = rows * muse_sel_scratch_bytes(v);
    if (sel->scratch_bytes < need) {
        ++sel->failures;
        throw std::runtime_error("muse-greedy-select: the workspace holds " + std::to_string(sel->scratch_bytes) +
                                 " bytes and a row of " + std::to_string(v) + " values needs " + std::to_string(need) +
                                 "; nothing launched");
    }
    // r3: a quarantined workspace is refused BEFORE anything else - earlier work is unproven, and issuing on
    // the same scratch or result slot while it may still be written is exactly what the quarantine prevents.
    // r4: the refusal quotes first_error from its fixed buffer with snprintf (state read, nothing allocated
    // before the throw matters here only for ordering, and there is no state to move).
    if (sel->quarantined) {
        ++sel->failures;
        char msg[512];
        std::snprintf(msg, sizeof msg,
                      "muse-greedy-select: this workspace is quarantined after \"%s\"; its completion was never"
                      " proven, so this call is refused before anything is issued. Only a proven drain"
                      " (muse_sel_try_recover) or teardown releases it", sel->first_error);
        throw std::runtime_error(msg);
    }
    // r3: a HIP error that predates this call is consumed, NAMED as pre-existing, and refused before anything
    // is issued - nothing of ours is outstanding then, so no quarantine. Consuming it here also means every
    // error seen later belongs to this call's own stages.
    const hipError_t prior = hipGetLastError();
    if (prior != hipSuccess) {
        ++sel->failures;
        throw std::runtime_error(std::string("muse-greedy-select: a HIP error existed before this call was"
                                             " issued: ") + hipGetErrorString(prior) + "; nothing launched, the"
                                             " workspace is untouched");
    }
    SelScratch * sc = (SelScratch *) sel->scratch;
    const unsigned int grid = (unsigned int) ((v + MUSE_SEL_BLOCK_THREADS - 1) / MUSE_SEL_BLOCK_THREADS);
    hipError_t e;

    // r4: the readback's landing pad is workspace-owned HEAP memory, created here - BEFORE the first launch -
    // exactly once per workspace. An allocation failure is then a pre-issue refusal with nothing outstanding
    // (no quarantine), and past this line every possible unproven copy targets a buffer that teardown can
    // only ever free on proven completion or leak, never free under an outstanding copy - not stack memory,
    // and not object-embedded memory that would die with the workspace object.
    if (sel->result_host == nullptr) {
        sel->result_host = (unsigned char *) std::malloc(sel->result_rows * sizeof(MuseSelResult) + 32);
        if (sel->result_host == nullptr) {
            ++sel->failures;
            throw std::runtime_error("muse-greedy-select: the workspace readback pad could not be allocated;"
                                     " nothing launched");
        }
    }

    // From the first launch on, every failure routes through sel_fail: one drain attempt decides reuse vs
    // quarantine. The stage names below are what a refusal quotes.
    k_sel_scan<<<dim3(grid, rows), MUSE_SEL_BLOCK_THREADS, 0, st>>>(row, v, sc);
    e = hipGetLastError();
    { const hipError_t hk = sel_hook(MUSE_SEL_STAGE_SCAN_LAUNCH); if (hk != hipSuccess) e = hk; }
    if (e != hipSuccess) sel_fail(sel, true, "greedy selection scan launch", e, st);

    k_sel_combine<<<rows, 1, 0, st>>>(sc, sel->result);
    e = hipGetLastError();
    { const hipError_t hk = sel_hook(MUSE_SEL_STAGE_COMBINE_LAUNCH); if (hk != hipSuccess) e = hk; }
    if (e != hipSuccess) sel_fail(sel, true, "greedy selection combine launch", e, st);

    // The copy lands in the workspace's own host buffer, never in caller memory: a copy left unproven can
    // only ever touch the workspace itself, which quarantine and teardown are built to handle.
    e = hipMemcpyAsync(sel->result_host, (const void *) sel->result, bytes,
                       hipMemcpyDeviceToHost, st);
    { const hipError_t hk = sel_hook(MUSE_SEL_STAGE_READBACK_COPY); if (hk != hipSuccess) e = hk; }
    if (e != hipSuccess) sel_fail(sel, true, "greedy selection readback copy", e, st);

    e = hipStreamSynchronize(st);
    { const hipError_t hk = sel_hook(MUSE_SEL_STAGE_SYNC); if (hk != hipSuccess) e = hk; }
    if (e != hipSuccess) sel_fail(sel, true, "greedy selection stream synchronize", e, st);

    // Completion proven by the sequence's own sync. Decode into a local and validate BEFORE anything the
    // caller can see; a defect refusal here therefore still leaves out untouched (and needs no quarantine -
    // everything on the stream is done).
    MuseSelResult results[16];
    std::memcpy(results, sel->result_host, bytes);
    for (int i = 0; i < rows; ++i) {
        const auto & r = results[i];
        if (r.nonfinite == 0 && (r.best < 0 || r.second < 0 || r.best >= v || r.second >= v || r.best == r.second)) {
            ++sel->failures;
            throw std::runtime_error("muse-greedy-select: the combine returned best " + std::to_string(r.best) +
                                     " second " + std::to_string(r.second) + " on a finite row; refusing the"
                                     " step rather than feeding from an unusable pair; completion was proven by"
                                     " the stream synchronize, the workspace stays usable, and the caller's"
                                     " output record was not written");
        }
    }
    std::memcpy(out, results, bytes);
    sel->d2h_bytes += bytes;
}

void muse_greedy_select(MuseGreedySel * sel, const float * row, int v, hipStream_t st, MuseSelResult * out) {
    muse_greedy_select_rows(sel, row, v, 1, st, out);
}

// ---- r3 teardown: the one release transition, shared by ~MuseModel and the fixture ----------------------
//
// Attempt a drain; free ONLY when completion is proven. An undrainable workspace is deliberately leaked and
// stated - freeing memory an outstanding kernel may still write is the failure this transition exists to
// prevent. The hook's TEARDOWN_SYNC stage lets the fault-path test drive both branches. r4: the leak keeps
// ALL THREE targets alive - scratch, the device result slot, and the HEAP landing pad - which is only
// possible because the pad is heap memory: an object-embedded pad would die with the destructed workspace
// while the copy it lands might still be outstanding (that was the r3 defect).
MuseSelTeardown muse_sel_workspace_teardown(struct MuseGreedySel * sel, hipStream_t st) {
    if (sel == nullptr) return MUSE_SEL_TEARDOWN_FREED;
    if (sel->scratch != nullptr || sel->result != nullptr || sel->held_buf_count > 0) {
        hipError_t d = hipStreamSynchronize(st);
        const hipError_t hk = sel_hook(MUSE_SEL_STAGE_TEARDOWN_SYNC);
        if (hk != hipSuccess) d = hk;
        if (d != hipSuccess) {
            fprintf(stderr, "muse-greedy-select: teardown could not prove completion of the workspace's work"
                            " (%s); the device buffers and the host landing pad are deliberately NOT freed - a"
                            " stated leak is preferred to a free an outstanding kernel could still read or"
                            " write through\n", hipGetErrorString(d));
            ++sel_teardown_leaks;
            return MUSE_SEL_TEARDOWN_LEAKED_UNDRAINED;   // all three pointers stay intact, buffers alive
        }
    }
    hipError_t e1 = hipSuccess, e2 = hipSuccess;
    if (sel->scratch != nullptr) { e1 = hipFree(sel->scratch); sel->scratch = nullptr; }
    if (sel->result != nullptr)  { e2 = hipFree((void *) sel->result); sel->result = nullptr; }
    if (e1 != hipSuccess || e2 != hipSuccess)
        fprintf(stderr, "muse-greedy-select: teardown freed the workspace but a free reported failure (scratch:"
                        " %s, result: %s)\n", hipGetErrorString(e1), hipGetErrorString(e2));
    // r4: the pad is freed only here - after proven completion above (or with nothing ever allocated, where
    // no copy was ever outstanding). std::free cannot fail.
    if (sel->result_host != nullptr) { std::free(sel->result_host); sel->result_host = nullptr; }
    for (int i = 0; i < sel->held_buf_count; ++i) {
        if (sel->held_bufs[i] != nullptr) {
            (void) hipFree(sel->held_bufs[i]);
            sel->held_bufs[i] = nullptr;
        }
    }
    sel->held_buf_count = 0;
    sel->scratch_bytes = 0;
    return MUSE_SEL_TEARDOWN_FREED;
}

// ---- r4 recovery: a quarantine lifts ONLY on proven completion ------------------------------------------
// One synchronize attempt (the DRAIN seam stage applies, so the fault-path test forces both outcomes); on
// success the previously-unproven work is proven complete and the quarantine lifts - first_error is KEPT as
// provenance, printed once on stderr. On failure the quarantine stands, the sticky error is consumed so the
// NEXT call's pre-existing-error attribution stays clean, and 0 is returned. Never called automatically per
// step (D9); production asks it once per request arriving on a quarantined handle.
int muse_sel_try_recover(struct MuseGreedySel * sel, hipStream_t st) {
    if (sel == nullptr) return 1;
    if (!sel->quarantined) return 1;
    hipError_t d = hipStreamSynchronize(st);
    const hipError_t hk = sel_hook(MUSE_SEL_STAGE_DRAIN);
    if (hk != hipSuccess) d = hk;
    (void) hipGetLastError();
    if (d != hipSuccess) return 0;
    for (int i = 0; i < sel->held_buf_count; ++i) {
        if (sel->held_bufs[i] != nullptr) {
            (void) hipFree(sel->held_bufs[i]);
            sel->held_bufs[i] = nullptr;
        }
    }
    sel->held_buf_count = 0;
    sel->quarantined = false;
    fprintf(stderr, "muse-greedy-select: quarantine released - a drain proved completion (first error kept:"
                    " %s)\n", sel->first_error);
    return 1;
}

unsigned long long muse_sel_teardown_leaks(void) { return sel_teardown_leaks; }
