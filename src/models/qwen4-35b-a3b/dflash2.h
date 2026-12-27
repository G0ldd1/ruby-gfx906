// DFlash2 block drafter for Qwen4-35B-A3B (RadixArk's GGUF, arch dflash with a selector): 7 drafts from one pass of 5 small
// layers over [last token, MASK x 7]. Its context is not tokens but the target's own states: what the hyper-connection
// mixer hands to layers 20, 24, 28, 32, 36 (one row of E each, as quartz reads them), turned into K / V rows of a 2048-row ring a slot.
// It has no embedding and no LM head of its own (the target's). Drafts only: every token is still verified by the target.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include "device.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

struct DflState {            // a slot's ring: K / V rows of positions [lo, hi), position p at row p % 2048
    DevBuf ring;             // f16 [layer][kv head][K, V][2048][128]
    int lo = 0, hi = 0;
    void clear() { lo = hi = 0; }
};

// The retained history of ONE Muse slot (Review 167 DRAFT-6). K / V f32 rows of the positions [lo, hi) live at
// row p % WIN; cap is the high-water mark of every position ever fed, so the ring's truth is [max(0, cap - WIN),
// cap) once anything has wrapped - and NEVER [lo, hi) blindly. Unlike DflState this struct is only touched through
// DflashMuse's muse_reset / muse_feed / muse_attn: every entry validates lo <= hi <= cap, the ring end, the retained
// band and the oldest required key BEFORE it reads or writes a byte, and a rejection leaves the state exactly as it was.
struct MuseState {
    DevBuf ring;             // f32 [layer][kv head][K, V][2048][128]
    int lo = 0, hi = 0, cap = 0;
    // A device failure during a feed can leave the ring row it was writing half-written, and lo / hi / cap cannot say
    // so: the counters would still describe bytes that never landed. poisoned carries what they cannot - the slot's ring
    // is no longer trustworthy, and every entry refuses it until muse_reset opens a claim this slot writes again. A
    // REJECTED input stays a different case on purpose: nothing was written, so the counters AND every ring byte are
    // exactly what they were and a retry is legitimate (Review 168 DRAFT-8.3).
    bool poisoned = false;
    // D9.1: set by the engine before it issues ANY kernel that touches this ring - a feed WRITES it, an attention
    // read READS it - and cleared only once that access is proven complete. poisoned alone is not enough to make
    // teardown safe, because an attention failure deliberately does not poison the slot yet still leaves a kernel
    // reading these bytes. ring_busy is what makes destruction decidable.
    bool ring_busy = false;

    // D9.1 (Review R10 review 3, F1): there is deliberately NO clear() on this struct. The one it used to have reset
    // lo / hi / cap AND dropped poisoned, with no drain and no check - so a caller could have wiped the only flag that
    // says the ring is untrustworthy, and then fed or drafted on it. It had no call site anywhere in the tree.
    // muse_reset is the only sanctioned way to clear a slot: it drains the device and clears the flags only after that
    // drain SUCCEEDS, and a failed drain clears nothing. Deleting the unsafe helper is smaller and stronger than
    // guarding it, and it cannot be reintroduced by a caller who forgets the guard.

    MuseState() = default;
    MuseState(const MuseState &) = delete;
    MuseState & operator=(const MuseState &) = delete;
    // D9.1 (Review R10 review 3, F1): move is DELETED, not defaulted, and that is a correctness fix rather than a
    // style choice. A defaulted move assignment moves DevBuf::ring, and DevBuf::operator=(DevBuf&&) calls release()
    // FIRST - hipFree on the DESTINATION - before taking the source pointer. On a busy or poisoned destination that
    // frees bytes a live kernel may still be reading or writing, and ~MuseState never runs, because the object is
    // reassigned rather than destroyed - so the fail-closed retention below is bypassed entirely. Nothing in the tree
    // moves a MuseState: no container holds one, none is returned by value, and no std::move names one. The
    // static_asserts after the struct are the compile-time negative proof: if a later revision re-enables move
    // assignment, or adds a copy assignment that could bind an rvalue, this stops compiling instead of silently
    // reopening the hole.
    MuseState(MuseState &&) = delete;
    MuseState & operator=(MuseState &&) = delete;

    // D9.1 fail-closed retention. If a write or a read of this ring was never proven complete, freeing it would be
    // a use-after-free for whatever kernel may still be touching it. So the pointer is DETACHED without hipFree:
    // the device memory stays allocated for the life of the process and the condition is reported on stderr.
    // Leaking is the safe direction; freeing is not. This never throws, and it never leaves a dangling pointer -
    // the member is nulled, so ~DevBuf sees nothing to release.
    ~MuseState() {
        if (ring.p != nullptr && (ring_busy || poisoned)) {
            std::fprintf(stderr,
                         "dflash-muse: a MuseState ring was destroyed while a device access to it was unproven (%s); "
                         "the ring is RETAINED, not freed\n",
                         poisoned ? "the slot is poisoned" : "a kernel may still be reading or writing it");
            ring.p = nullptr;
            ring.n = 0;
        }
    }
};

// Compile-time negative proof (Review R10 review 3, F1). MuseState must offer NO assignment of any kind, because
// every dangerous path ran through an operator= that hipFrees the DESTINATION ring before taking the source - and a
// deleted operator cannot be called at all. These asserts fail the build if a later revision re-enables either one,
// so the use-after-free cannot reopen silently. Construction stays unavailable through the same deletions above;
// that half is enforced at the point of use rather than asserted here, since a deleted constructor's effect on the
// constructibility traits is not something this revision could compile and confirm.
static_assert(!std::is_copy_assignable<MuseState>::value,
              "MuseState must not be copy-assignable: DevBuf::operator= hipFrees the destination ring");
static_assert(!std::is_move_assignable<MuseState>::value,
              "MuseState must not be move-assignable: DevBuf::operator= hipFrees the destination ring before the steal");

class DFlash2 {
public:
    static constexpr int T = 8, P = T - 1, E = 2048, F = 6144, NL = 5, NH = 16, NKV = 2, HD = 128, WIN = 2048, RK = 256, TOP = 16, GRP = 128;
    static constexpr int NTAP = 5, ZMAX = 4, NSPL = 15;
    static constexpr int TW = NTAP * E;                 // floats a tap row
    // share: another instance's weights (a reader on the same card). n_vocab: the target's
    DFlash2(const std::string & path, int n_vocab, hipStream_t st, const DFlash2 * share = nullptr);
    ~DFlash2();
    void set_stream(hipStream_t s) { st_ = s; }
    // VRAM for a drafter of `weights` bytes: those, a ring a slot, the tap rows of a 4096-token chunk (two sets) and the pass buffers
    static size_t vram_bytes(size_t weights, int slots) { return weights + (size_t) slots * ring_bytes() + (size_t) 2 * 4096 * TW * 4 + ((size_t) 128 << 20); }
    static size_t ring_bytes() { return (size_t) NL * NKV * 2 * WIN * HD * 2; }
    int tap_index(int il) const { for (int i = 0; i < NTAP; ++i) if (tap_[i] == il) return i; return -1; }
    int mask_token() const { return mask_; }
    // the target's residual R [nt][hc][E] at the input of layer tap k -> rows [nt][NTAP][E] of taps
    void tap(const float * R, int hc, int nt, int k, float * taps);
    // n committed rows of taps at positions pos .. of one sequence / one row each of n (<= 8) sequences
    void feed(DflState & s, const float * taps, int n, int pos);
    void feed_rows(DflState * const * s, const int * pos, const float * taps, int n);
    // queue the draft pass of Z (1..ZMAX) blocks: rows [Z] embedding rows (host, E floats) of the last tokens, at pos[z] =
    // the slot's n_past (its ring must end there). Leaves the normed hidden rows in h() / hq8(), and queues gate rows to the host.
    void body(DflState * const * s, const int * pos, const float * const * erow, const float * mask_row, int Z);
    const float * h() const { return xn_.as<float>(); }        // [Z * T][E]
    const void * hq8() const { return qa_.p; }                  // the same as q8_1
    // host, after the stream is idle: the walk over block z's top-TOP candidates of rows 1 .. P (ids / vals [P][TOP]);
    // out [P] tokens, conf [P] the probability the selector gives each among its candidates
    void walk(int z, int32_t last, const int32_t * ids, const float * vals, int32_t * out, float * conf);
private:
    void mvn(const std::string & n, const void * q, int K, float * out, int nt);
    const DevMat & M(const std::string & n) const { return w_.mat(n); }
    const float * V(const std::string & n) const { return w_.vec(n); }
    hipStream_t st_;
    int tap_[NTAP] = {}, mask_ = -1, nv_ = 0;
    float eps_ = 1e-6f, base_ = 1e7f;
    Weights w_;
    std::shared_ptr<std::vector<uint8_t>> sel_;             // host: selector_predecessor, then selector_successor (q8_0 rows)
    DevBuf x_, xn_, qa_, qb_, dyn_, q_, k_, v_, junk_, part_, o_, g_, u_, fx_, fq_, fk_, fv_, mrow_;
    std::shared_ptr<DevBuf> cb_;                            // conv bases [layer][attention, FFN][side][tap][E]
    bool mask_up_ = false;
    float * gate_h_ = nullptr, * erow_h_ = nullptr;         // pinned
    DevBuf gate_;
    int eri_ = 0;
};

// The Muse Glimmer 1.5 30B drafter (Review 164 DRAFT-3, corrected under Review 165 SEL-1): the same arch and weight
// naming as DFlash2's, but a file this route must never load - its geometry is T 16, E 6656, F 19968, NH 32, NKV 8,
// and every matrix is Q4_K or BF16 where Qwen's route admits q8_0 / q8_1. This class is opt-in (constructed by
// name) and independent of DFlash2 state: it validates every fact against the approved file's own metadata (its
// constructor lists them), stages its weights through the engine's v4 loader, and its walk is the callable
// selector component compared by tools/g9-dflash2-selparity. The block PASS is not implemented here: the kernels
// are Qwen-sized until the D5 work, and nothing in this class pretends otherwise.
class DflashMuse {
public:
    static constexpr int T = 16, P = T - 1, E = 6656, F = 19968, NL = 5, NH = 32, NKV = 8, HD = 128, WIN = 2048,
                         RK = 256, TOP = 16, GRP = 16, NTAP = 5, NVOC = 202048;

    // The largest anchor this component accepts. Every position it takes is used inside k_dm_attn for that row's
    // absolute position (pos + r, r < T) and for that row's far window edge (+ WIN), in a signed int: bounding pos here
    // is what makes each of those additions provably unable to wrap (Review 168 DRAFT-8.3). 2147483647 is the largest
    // signed int, spelled out to keep this header free of <climits>.
    static constexpr int MAX_POS = 2147483647 - (T - 1) - WIN;
    DflashMuse(const std::string & path, int n_vocab);
    // D9.1 fail-closed teardown. The definition retains the shared staging buffers instead of freeing them when a
    // launch's completion was never proven, so an engine that unwinds cannot free bytes a kernel still reads.
    ~DflashMuse();
    int mask_token() const { return mask_; }
    int tap_index(int il) const { for (int i = 0; i < NTAP; ++i) if (tap_[i] == il) return i; return -1; }
    size_t bytes() const { return w_.bytes(); }
    // Host walk over the staged tables: gate rows g [P][RK] (rank projections of the block rows), ids / vals [P][TOP]
    // (candidates and their unary logits from the gate's vocabulary stage), out one token per step, conf the
    // selector's own probability for each pick. Same term structure as DFlash2::walk, BF16 rows through ggml's traits.
    // Every id (the anchor and all candidates) must be a vocabulary id and g / vals finite, or this throws BEFORE
    // touching a table (Review 165 SEL-1.1): the bounds are the load's, and no arithmetic on an unvalidated id
    // indexes sel_.
    void walk(int32_t last, const float * g, const int32_t * ids, const float * vals, int32_t * out, float * conf) const;

    // ---- The Muse attention component and its retained state (Review 167 DRAFT-6) ----
    // Geometry is the loaded file's own, gated at the door: block T = 16 rows, NH = 32 query heads / NKV = 8 KV
    // heads (GQA group 4), HD = 128, WIN = 2048, NL = 5 layers, f32 ring. NON-GENERATING: muse_attn returns the
    // attention rows the full block pass will consume; nothing here touches the selector tables, an LM head or a
    // vocabulary id - tokens are out of scope, as Review 167 requires. The kernels are Muse-only (k_dm_*); the
    // Qwen block pass above is byte-identical and shares no buffer with these entries.
    //
    // muse_reset(s): allocate the slot ring once and open the empty history [0, 0).
    // muse_feed(s, pos, kv): append or rewind-re-feed ONE position; kv is host [NL][NKV][2][HD] - in the full pass
    //   the tap projection fills it, a check writes it directly. Legal: pos == hi (append; lo then rides the band
    //   floor once cap passes WIN), or pos < hi (rewind: REJECTED unless the oldest key a block at pos + 1 would
    //   query still has a live ring row - the wrap destroyed the rest and no rewind restores them); pos > hi is a
    //   JUMP over unfed positions (missing prefix) and REJECTS. Rows past a rollback are dropped from the claim,
    //   cap never moves back, and all validation happens BEFORE the row write: a rejection changes nothing.
    // muse_attn(s, layer, pos, q, kb, vb, out): attention of ONE layer for the T-row block anchored at absolute
    //   position pos. q host [T][NH][HD]; the block's own rows kb / vb host [T][NKV][HD]; out host [T][NH][HD].
    //   Keys: the ring rows [lo, hi) of that layer, then ALL T block rows - noncausal within the block, as the
    //   loaded .attention.causal 0 requires. Window is STRICT and PER QUERY: key k is visible to row r (position
    //   pos + r) iff |pos + r - k| < WIN, so the oldest visible history key moves with r and later rows see less,
    //   never more, history than the first. Before staging or launching, the state must satisfy lo <= hi <= cap,
    //   cap >= pos, hi == pos (the ring ends exactly at the anchor - no drafting off a stale end), retained-floor
    //   <= lo <= oldest_needed(pos) (below: a stale wrapped row would score as a key; above: the keys between lo
    //   and the oldest needed are MISSING - fewer keys than the pinned reference, silently, which v3 allowed).
    //   Entries stage on the default stream and return after a blocking read-back: deterministic and test-callable;
    //   binding to a run stream is the integration slice's decision, not this one's. muse_feed publishes lo / hi / cap
    //   only AFTER its kernel completes, so a caller that drafts straight after a feed cannot read a row still in
    //   flight, and a device failure at or after that point poisons the slot rather than publishing counters over bytes
    //   that may be partial. Both entries reject a pos outside [0, MAX_POS] before any arithmetic, and every refusal
    //   names the rule it hit (Review 168 DRAFT-8.3).
    static size_t ring_bytes() { return (size_t) NL * NKV * 2 * WIN * HD * 4; }
    void muse_reset(MuseState & s) const;
    void muse_feed(MuseState & s, int pos, const float * kv);
    void muse_attn(MuseState & s, int layer, int pos, const float * q, const float * kb, const float * vb, float * out);

    // D9.1 fault-injection seam, for the regression harness only. NULL in every production build, so production
    // runs exactly the code it runs today. When set, each entry consults it at a named point and a non-zero
    // return makes that point take its failure branch. It exists because a real device fault cannot be provoked
    // from a test and a guard no case reaches is unevidenced.
    //
    // THE POINTS ARE NOT ALL THE SAME, and the difference matters for what a case proves:
    //   prior.error                  reports an error as pending when the device reported none.
    //   feed.staging / attn.staging  SHORT-CIRCUIT the copy, so the staging buffer is never written.
    //   feed.launch / attn.launch    are consulted AFTER the kernel has really been launched. They do not replace
    //                                or suppress the launch - the kernel runs - they only force the launch-STATUS
    //                                check to report failure.
    //   feed.sync / attn.readback /
    //   reset.drain                  SHORT-CIRCUIT the barrier itself, so no synchronization or read-back
    //                                actually happens at all.
    //
    // So a launch case exercises a real launch plus a faked status, while a barrier case exercises no barrier.
    // Neither proves that a device produces a failure at that point; both prove the reaction to one. This is a
    // seam on the PRODUCTION transition logic, not a parallel implementation: the refusal, quarantine and poison
    // that follow are the real ones. A test drives the hook; it never reimplements what the hook makes fail.
    using FaultHook = int (*)(const char * point);
    void set_fault_hook(FaultHook hook) { fault_hook_ = hook; }

private:
    int tap_[NTAP] = {}, mask_ = -1, nv_ = 0;
    float eps_ = 1e-6f, base_ = 0;
    Weights w_;
    std::shared_ptr<std::vector<uint8_t>> sel_;             // host: selector_predecessor, then selector_successor (BF16 rows)
    std::shared_ptr<DevBuf> cb_;                            // conv bases [layer][attention, FFN][side][tap][E]
    DevBuf mq_, mkb_, mvb_, mkv_, mout_;                    // attention-entry staging (lazy; sized once by muse_reset's class of buffer)
    // D9.1: the staging buffers above are members of THIS object, so every MuseState slot shares them. A kernel
    // that may still be running holds them, and a second slot staging into the same bytes would corrupt work it
    // knows nothing about. staging_busy_ records that a write may be in flight; only a drain that SUCCEEDED may
    // clear it, so a failed drain leaves the buffers unavailable instead of guessing.
    //
    // staging_busy_why_ is a pointer to a string LITERAL, not a std::string, and that is deliberate. It is
    // written from dm_quarantine_staging, which runs AFTER a kernel has been issued. A std::string assignment
    // there can throw bad_alloc, and an exception escaping at that point would leave a launched kernel with no
    // quarantine at all - the exact state this whole mechanism exists to prevent. A literal pointer cannot
    // allocate, cannot throw, and stays valid for the life of the process. The FIRST cause is kept, because a
    // later refusal must not displace the one that explains the quarantine.
    mutable bool staging_busy_ = false;
    mutable const char * staging_busy_why_ = nullptr;
    void dm_quarantine_staging(const char * why) const;
    void dm_check_staging(const char * act) const;

    // ---- D9.1 ownership, reset and teardown, traced ----
    //
    // WHOSE BYTES. Two ownership levels, and the delta keeps them apart on purpose.
    //   - A SLOT owns its ring. MuseState::ring is a DevBuf member of the slot, so it dies with the slot and no
    //     other slot can touch it. poisoned is per-slot for the same reason: a half-written ring row belongs to
    //     the slot that was writing it.
    //   - The ENGINE owns the staging buffers mq_, mkb_, mvb_, mkv_, mout_. They are members of DflashMuse, so
    //     EVERY slot shares them. That is the whole reason staging_busy_ exists: a second slot staging into bytes
    //     a first slot's kernel may still be reading would corrupt work it knows nothing about.
    //
    // RESET. muse_reset is the only way out of either level, and it treats them differently. It drains when the
    // slot is poisoned OR staging is held, because a drain is what proves no write is in flight. It clears
    // staging_busy_ only if that drain SUCCEEDED - a failed drain proves nothing, so it clears nothing and the
    // buffers stay unavailable. Resetting slot B does NOT clear slot A's poison: poison is per-slot, and the
    // shared staging is cleared only by a proven drain.
    //
    // TEARDOWN - ENFORCED, not merely documented (Review R10 review 2). An earlier revision of this comment said
    // destruction while busy "would free bytes a live kernel is reading" and left it to the caller. That was an
    // admission of a use-after-free, so both owners now retain instead:
    //   - ~MuseState retains its ring when ring_busy or poisoned is set.
    //   - ~DflashMuse retains the five staging buffers when staging_busy_ is set.
    // Retaining means detaching the pointer WITHOUT hipFree, so ~DevBuf sees nothing to release: the device memory
    // stays allocated for the life of the process and the condition is reported on stderr. Either owner may unwind
    // first - an exception can destroy a slot while the engine lives, or the engine first - and neither path frees
    // bytes a kernel may still read or write. Neither destructor throws, and neither leaves a dangling pointer.
    // The cost of an unresolved completion is a deliberate leak, which is the safe direction to be wrong in.
    //
    // One deliberate conservatism: muse_reset on slot B drains the whole device, which does prove slot A's access
    // complete, but the engine does not track which slots exist and will not hold a raw pointer to one. So B's
    // reset cannot clear A's ring_busy, and A retains its ring on destruction even though the drain proved it safe
    // to free. Over-retention is safe; a dangling ring is not.
    //
    // SERIALIZATION. staging_busy_ is a plain bool with no lock, and the entries take no mutex. They are
    // single-threaded by contract: one caller, in program order, on the default stream. Two threads calling
    // muse_feed or muse_attn concurrently would race on staging_busy_ and on the shared staging buffers, and no
    // guard here detects that. A caller that needs concurrency must serialise the entries itself.
    // The hook itself is private; only set_fault_hook is public, so production code cannot read or change it.
    FaultHook fault_hook_ = nullptr;
    // True when the harness has declared this point failed. NULL hook means never, so production pays one
    // null test per point and takes the real device path.
    bool dm_fault(const char * point) const { return fault_hook_ && fault_hook_(point) != 0; }
};

} // namespace g9
