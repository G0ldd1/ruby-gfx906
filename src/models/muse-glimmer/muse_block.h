// One Muse Glimmer transformer block, on Ruby's own g9core/HIP path, indexed by layer so that the
// windowed class and the full-attention (NoPE) class run through the same code. This is the stage
// set the pinned reference builds (llama.cpp v1.2.0 fork src/models/muse-glimmer.cpp:79-162), and
// every epsilon, scale and operand order below is cited to it rather than chosen here.
//
// It is a diagnostic increment, not a runtime: the only caller is muse_diag.hip, g9-gen, g9-server
// and g9-info keep refusing a Muse file, and nothing here is reachable from generation.
//
// Why it is split into a head and a tail rather than one function per block:
//   - The accepted ladder already produces block 0's attn_norm and its four projections (q, k, v,
//     gate) with the arithmetic that has already been compared against the reference capture, and
//     those stage files must stay byte-for-byte what they are. Block 0 therefore enters through
//     muse_block_tail with those tensors handed in, and its accepted rungs are neither recomputed
//     nor re-rounded by this file.
//   - A block whose rungs are not on the card yet - block 3, and every block after it - calls
//     muse_block_head and then the same muse_block_tail. One implementation of the attention tail
//     and one of the FFN tail, so a block cannot quietly take a different route.
//
// Every operation this engine cannot perform today throws a named gap instead of falling back to
// another implementation, and a refusal says which tensor or which shape caused it.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>   // MuseKvCache holds __half rows, so the header that names them includes the type

#include "config.h"
#include "device.h"
#include "gemm.h"
#include "model.h"
#include "muse_diag.h"

namespace g9 {

// What the block runner reports for each stage it produces. muse_diag.hip implements this with the
// row recorder it already has - one device-to-host read, one FNV-1a over the values, one stage file,
// one row pushed onto DiagReport::stages - and the numbering of stage files continues from whatever
// rows were already recorded. This header opens no file and formats no table: the block runner knows
// what a stage IS, the recorder decides where its bytes go.
//
// A block runner's stage names are unsuffixed on the one-block route and layer-qualified (`l_out-3`, not
// `l_out`) on every multi-block route - the short four-block prefill and the full 52-block depth alike - decided by
// MuseBlockCtx::suffix_stages. Both halves are required. The one-block route must keep the names the accepted
// bring-up wrote, because those rows and files are already evidence; a chain must not, because one run produces
// fifteen stages per block and fifteen rows of one name could not be attributed. The suffix is not invented here either: the pinned reference's own
// capture rows are named `l_out-0`, `ffn_inp-0`, `ffn_post_norm-0`, `Qcur_rope-0` (Mid_511 manifest), so in
// four-block mode the two sides agree on names with no lookup table. The recorder's stage-file name inherits
// the row name, so the fact is stated once.
//
// `dev` is a device pointer holding `floats` f32 values on `st`; the read is the recorder's, because
// only the recorder knows whether it wants the bytes at all.
struct MuseStageReporter {
    virtual ~MuseStageReporter() = default;
    virtual void stage(const std::string & name, const char * op, int layer, const std::vector<int64_t> & ne,
                       const std::string & inputs, const float * dev, long long floats) = 0;
};

// What one forward pass leaves behind for the next: per-layer K and V, in the f16 row layout `Gemm::attn` already
// reads (row = absolute position, row stride = n_head_kv * head_dim, which is exactly what k_b_kv_pack writes), plus
// how many rows each layer actually holds. Plain rows and not a ring, because a diagnostic step knows the position it
// writes: a ring would make "which position is this row" a question the cache itself could not answer, and the whole
// point of retaining state here is that a row can be attributed to the token that produced it.
//
// Two rules carry the correctness, and both are enforced rather than trusted:
//   - the rows a layer holds must equal the `pbase` of the batch that writes next. A cache that is short, long, or
//     never written is therefore a refused run rather than a plausible-looking wrong attention, and that is the whole
//     defense against a cached step silently attending over the wrong prefix: the prefix a batch CLAIMS to see has to
//     be the prefix the layer actually HOLDS, checked per layer, before the read.
//   - every row is zeroed when its layer is allocated, so reading a row that was never written yields zeros instead of
//     another tensor's bytes. Zeros are wrong in a way a reader can spot; a stale hidden state is wrong in a way that
//     looks like a number.
//
// It is a diagnostic increment's cache, not the runtime's: no slot reuse, no eviction, no window trimming, and nothing
// outside muse_diag.hip constructs one.
//
// What one batch needs to know about the cache of the layer it is running: where to WRITE its own packed rows, and
// where attention READS from. They are not the same address, and the difference is the one mistake this design could
// make silently. `Gemm::attn` indexes keys from key 0 - it is handed `pbase + nt` keys and masks each row past its own
// position - so it must receive row 0 of the cache. The pack kernel writes this batch's rows at row `pbase`. Hand the
// attention call the pack address and it reads the rows AFTER the prefix in place of the prefix, and then past the end
// of the buffer, producing a logit vector with nothing wrong-looking about its shape.
struct MuseKvSlot {
    __half * k_read, * v_read;   // row 0 of this layer's K and V: what Gemm::attn is handed
    __half * k_pack, * v_pack;   // row `pbase`, where this batch's own rows are written
    // BL-115: the prefix length to hand Gemm::attn as its `pbase` argument. It is always `pbase` on the
    // full-history route, which is every route that exists today. On the bounded ring route it can be smaller:
    // attention is then handed the assembled window, whose first row is absolute position
    // `pbase - pbase_attn`, and the kernel's per-query window clamp (the published sliding rule) reproduces
    // exactly the keys that query reads when the full cache holds them all. The slot returns it so the read
    // base and the read buffer come from one decision instead of two - the same mistake MuseKvSlot exists to
    // prevent, one argument earlier.
    int pbase_attn = 0;

    // BL-116: how many rows of the read buffer the attention call is about to read: rows [0, read_rows) of
    // `k_read`/`v_read`, which is `pbase_attn + rows` - `Gemm::attn` indexes keys from key 0 and is handed
    // `pbase + nt` keys, so this is its own extent, stated once by the same call that chose the read buffer.
    // A quantized read decode is asked for exactly this many rows; no caller counts the rows a second time.
    int read_rows = 0;

    // BL-116: how one quantized (`q8_0`) plane is addressed for this batch. Every field is null or zero when that
    // plane is f16, which is every route BL-115 ran, so an f16 slot is byte-for-byte the slot it always was.
    //
    // A q8_0 plane is TWO regions of one allocation, exactly as the accepted codec lays it out: the codes of all
    // `plane_rows` rows (one i8 per value, row stride `kv_dim`), then that plane's whole scale region (one f16 per
    // 32-value block, row stride `kv_dim / 32`). The scale region's start therefore depends on how many rows the
    // PLANE holds - the ring's depth or the staging depth - which is why the slot carries `plane_rows` and why a
    // staged row cannot borrow a scale offset from the ring it came from.
    struct Q8Plane {
        uint8_t * read_codes = nullptr, * read_scales = nullptr;   // row 0 of the buffer attention reads
        uint8_t * pack_codes = nullptr, * pack_scales = nullptr;   // this batch's first row
        long long plane_rows = 0;                                  // rows whose codes precede the scale region
    };
    Q8Plane k8, v8;
    // The f16 addresses above (`k_read`/`v_read`/`k_pack`/`v_pack`) are null for a plane that is `q8_0`: that plane
    // has no f16 rows to point at, and a stale half-pointer into its codes would be exactly the silent misread
    // this struct was introduced to prevent. `Gemm::attn` is still handed f16 rows - the cache decodes the
    // `q8_0` plane's [0, read_rows) into its own bounded scratch (see MuseKvCache::decode_planes).
};

struct MuseKvCache {
    std::vector<__half *> k, v;   // device buffers, one per layer, `capacity` rows of kv_dim each
    std::vector<int> filled;      // rows written for that layer. On the bounded route this stays the ABSOLUTE
                                  // count of positions written - eviction never moves it back - so the
                                  // `filled == pbase` continuation check means the same thing on both routes.
    int layers = 0, capacity = 0, kv_dim = 0;

    // BL-115 bounded state. `bounded` is false on every route that exists today, and every field below is
    // then zero/null and read by nothing: the full-history control route does not branch on any of it.
    bool bounded = false;
    int window_rows = 0;     // the file's own sliding window (n_swa): EXACTLY this many rows retained per
                             // windowed layer - fixed storage that never grows with the prompt or a batch (r2)
    int admit_rows = 0;      // EFFECTIVE admission = min(requested admit, ring_rows), derived at init from
                             // the actual bounds (r4 point 1); the largest single batch this cache will ever stage
    int ring_rows = 0;       // retained sliding storage: min(window_rows, cap_rows) (r3). A bound BELOW the
                             // window can never wrap - the bound check makes every batch fit the linear ring -
                             // so sizing the ring at `cap` keeps bounded retained cost never above control.
                             // At the usual bound >= window this is exactly the file's window.
    int ws_rows = 0;         // transient staging depth: min(window_rows - 1, capacity - 1) + admit_rows:
                             // no staged prefix can be longer than the ring holds, no batch longer than the admission
    long long phys_hw = 0;   // PHYSICAL high-water: the greatest absolute position ever committed to the
                             // rings (advance moves it; rewind NEVER lowers it; only a completed reset or
                             // release clears it). The retained floor belongs to the media, not to the
                             // logical counter: r2 derived it from filled[] and so let a rewind lower the
                             // floor and re-admit a position whose row another position had overwritten.
    int seq_bound = 0;       // the declared sequence bound every layer still refuses to write past
    std::vector<char> swa;   // per layer: 1 = ring of `ring_rows`, 0 = full history of `capacity` rows
    __half * ws_k = nullptr, * ws_v = nullptr;   // one shared staging buffer, K and V

    // BL-116: what the retained planes ACTUALLY hold, as opposed to what was asked for. `kinds` is f16/f16 on every
    // route BL-115 ran, and then every byte rule below is the byte rule BL-115 ran: a row of each plane costs
    // `kv_dim * 2`, staging is charged for both planes together, no decode scratch exists, and no `q8_0` code path
    // is reachable. `k_row_bytes` / `v_row_bytes` are the realized per-row cost of one plane (for f16 exactly
    // `kv_dim * 2`) and are the ONLY place a row's byte cost is computed in this file - the ring allocation, the
    // staging allocation, the wrap copies and the notes all read them, so a plane cannot be sized one way and copied
    // another. The pointers `k`, `v`, `ws_k`, `ws_v` stay the raw device addresses of the planes; for a `q8_0` plane
    // those bytes are codes-then-scales, and only the addressing above interprets them.
    //
    // `dq_k` / `dq_v` are the quantized route's READ path, and they are the whole reason it is honest about its
    // cost: `Gemm::attn` is two rocBLAS GEMMs over f16 rows and nothing here changes that kernel, so a stored
    // `q8_0` row is decoded into f16 for the rows THIS block reads ([0, read_rows)) and freed back into the same
    // scratch for the next block. The scratch is therefore bounded by the deepest read any layer of this run can ask
    // for - `decode_rows` = max(`capacity`, `ws_rows`) - NOT by `layers x capacity`, and it holds no row between
    // blocks: the retained KV stays quantized, and the read cost is one kernel per quantized plane per block,
    // reported as its own term instead of being folded into another number.
    MuseKvPlanes kinds;
    long long k_row_bytes = 0, v_row_bytes = 0;
    int q8_blocks = 0;        // kv_dim / 32 once a `q8_0` plane exists; 0 while both planes are f16
    long long decode_rows = 0;   // 0 unless a plane is `q8_0`; then the scratch's row depth
    int decode_peak_rows = 0;    // the deepest read a batch of this run actually asked the scratch for
    __half * dq_k = nullptr, * dq_v = nullptr;
    int * pack_flag = nullptr;   // the pack's reject flag, device-resident, owned by THIS cache: a rejection verdict
                                 // is never read out of a buffer another cache could also be writing
    bool quantized() const { return kinds.quantized(); }

    // Pack this batch's K and V rows into the planes at the slot's pack addresses, then serve the f16 rows the
    // attention call reads. BOTH are only reachable on the quantized route; the f16 route keeps its own accepted
    // single `k_b_kv_pack` launch, byte for byte.
    //
    // The order is the accepted codec's protocol, and it is the whole failure story: every source row of BOTH
    // planes is validated FIRST (f16 plane: no non-finite value, no value whose f16 image is inf or nan; q8 plane:
    // per 32-value block, a non-zero amax must produce a finite non-zero scale, and every scaled value must be
    // finite), and if any row is rejected NEITHER plane is written. A rejection, a failed launch or a failed
    // completion POISONS the cache - the rows this batch would have written are uncommitted, `filled` has not moved,
    // and nothing may read or write this cache until reset() zeroes it. That is "both planes protected, or the cache
    // poisoned until reset", enforced rather than promised: a run cannot read a half-batched pair of planes.
    void pack_planes(const MuseKvSlot & sl, const float * k_src, const float * v_src, int rows, hipStream_t st);
    void decode_planes(const MuseKvSlot & sl, hipStream_t st, __half ** k_out, __half ** v_out);

    // Staging is ONE buffer shared by every windowed layer, so a staged batch that is still in flight makes
    // the buffer belong to that batch until it settles. r2 left that pairing to convention (r2 verdict F2);
    // r3 enforces it: slot() reserves staging (ws_owner = layer, ws_staged_rows = rows) whenever it stages,
    // and refuses ANY further staged slot - same layer or another - until advance() commits exactly the
    // reserved row count or reset() abandons everything. A cancelled batch therefore makes the cache
    // reset-only for staged work: no silent overwrite of a buffer a live block may still be reading.
    int ws_owner = -1;       // windowed layer holding the staging reservation, -1 when free
    int ws_staged_rows = 0;  // rows slot() handed out under the current reservation

    // Failure semantics (BL-115 r2/r3, reviewer points (4)+(2)): there is no transactional rollback across layers - a
    // per-layer advance that committed is not retracted by a later layer's failure - so the rule is POISON AND
    // REFUSE. Any device-op failure inside slot/advance/reset poisons the cache: every later slot/advance
    // refuses with the poison reason, because after a partial commit no promise about which rows are live can
    // be kept, and rows already evicted from a windowed ring cannot be recovered - rewinding to a floor below
    // what the ring still holds is exactly the stale read this refuses. A pair violation (advance unpaired, or
    // advancing a row count slot() never handed out) poisons too: the caller's picture of the rows and the
    // cache's can already disagree. reset() is the only exit: it completes its zeroing on `st` BEFORE it
    // clears rows, counts, poison, reservations and the physical high-water - a clear that was merely queued
    // has not cleared anything. A route that lets any other exception escape mid-pass (a failing matmul) must
    // likewise reset before reuse; the per-layer `filled == pbase` check is the backstop that turns a
    // wrong-prefix reuse into a refusal either way.
    bool poisoned = false;
    std::string poison_reason;
    void poison(const std::string & why);   // names the failed op and reason; later slot/advance then refuse
    // Test seam, exactly one: advance() behaves as if its commit stage failed at the device. 1 = before any
    // enqueue (nothing moved); 2 = AFTER the K rows were copied into the ring and before V - the real partial
    // commit, where the fixture can read a ring whose K half moved and V half did not. Both poison and throw;
    // production leaves 0.
    int test_fault_commit = 0;

    // The pack-half of that seam, same discipline (used only by g9-kvq8test, production leaves 0): 1 = as if the
    // V-plane write failed after the K-plane write COMPLETED - the real partial pair, where the fixture can read a
    // plane whose K landed and whose V did not, and must find the cache poisoned, `filled` unmoved and no read
    // served until reset().
    int test_fault_pack = 0;

    // Staging peaks, host-side counters: the largest prefix+batch row span one slot() staged and the largest
    // single batch it staged, so a run report can state staging used against staging allocated.
    int stage_rows_peak = 0;
    int stage_batch_peak = 0;
    // Per layer: slot() has been handed out for this layer and its advance() has not run yet. r3 pairs the
    // calls: slot marks its layer and the row count it handed out, advance REFUSES an unpaired call or a row
    // count that does not match what slot gave (a mismatch means two writers may target the same rows, so it
    // poisons rather than publishes), reset clears every mark. rewind() refuses while ANY mark is set.
    std::vector<char> in_flight;
    std::vector<int> in_flight_rows;   // rows slot() handed out per layer, -1 when no batch is in flight

    ~MuseKvCache() { release(); }
    // It owns those buffers outright, so a second object holding the same pointers would free them twice. Nothing
    // copies or moves one today - the only use is one cache per run, passed by address into the blocks - and the
    // refusal is here so that stays a fact about the type rather than about how the code happens to be written.
    MuseKvCache(const MuseKvCache &) = delete;
    MuseKvCache & operator=(const MuseKvCache &) = delete;
    MuseKvCache(MuseKvCache &&) = delete;
    MuseKvCache & operator=(MuseKvCache &&) = delete;
    // Naming the ones above takes away the constructor the caller actually needs, so it is named here too:
    // muse_diag.hip declares `MuseKvCache kv;` and fills it through `init`, which is the whole lifetime pattern -
    // declared where the run's depth and row count are known, allocated a few statements later, released by the
    // destructor on every exit including a throw.
    MuseKvCache() = default;
    void init(int n_layers, int cap_rows, int kvd);   // allocate and zero every layer, or throw

    // BL-115's opt-in bounded route (r2), in one statement. TWO SEPARATE storages, which is the point:
    //   RETAINED - windowed layers keep a ring of `min(window, cap_rows)` rows (row for absolute position p is
    //     p % ring): at the usual bound >= window that is EXACTLY the file's window - fixed storage that never
    //     grows with the prompt or a batch; a bound BELOW the window sizes the ring at the bound instead,
    //     because the bound check then makes every batch fit the linear ring (no wrap is reachable) and a
    //     window-deep ring would cost MORE than control for rows no sequence can reach. Full-attention (NoPE)
    //     layers keep ALL `cap_rows` rows exactly as the control route does, because the published
    //     rule never drops their history. Exactly `window` is sufficient, not lucky: after a batch ending at
    //     absolute e = pbase + r commits, the oldest resident row is e - window and the earliest key any
    //     later query can still see is (e + 1) - window > e - window, so a row the rule still needs is
    //     never the row the commit reuses.
    //   STAGING - one shared transient buffer `ws_rows = min(window - 1, cap - 1) + admit_rows` deep:
    //     after the first wrap, slot() stages up to `window - 1` visible prefix rows plus the batch's own rows
    //     (<= admit) there, attention reads ONLY staging, and advance() completes the batch's rows into the
    //     ring, COMPLETES the copies on `st`, and only then moves the count - so a chunk that straddles the
    //     wrap crosses it entirely inside staging, with no intermediate commit at the boundary row. Staging
    //     is bounded by the EFFECTIVE admission alone - one number derived from the actual bounds,
    //     `admit_rows = min(requested admit, ring_rows)`, computed identically here and in the generation
    //     route's estimator (r4 verdict point 1: r3 validated a fixed 512 against rings that short runs make
    //     far smaller, so a valid T=5 + 24-step run refused itself at BOTH sites) - so a caller bounds it
    //     without reference to its prompt length, and a larger requested admit simply clamps. A batch larger
    //     than the effective admission is REFUSED, named - safe chunking of oversized prefills is not
    //     implemented and this cache will not guess at one. Keeping the admission at or below the ring is what
    //     keeps every commit destination within two runs and every batch stageable.
    // While nothing has wrapped yet (pbase + rows <= window) slot() skips staging and hands the ring
    // itself: zero copies, and until then the ring is a plain linear buffer, so those reads are the same
    // bytes the control geometry would read. Past the wrap, attention reads the staged window with the
    // shifted pbase_attn (see MuseKvSlot): the visible-key SET, ORDER and COUNT per query match the
    // full-history route exactly; the softmax reduction's loop bounds differ, so NO bit-level equality of
    // the output is claimed off the fast path - measurement with a tolerance decides that, not a comment.
    // init_bounded ALSO checks the whole geometry against free device memory BEFORE allocating anything and
    // refuses naming required vs free bytes: checked preallocation arithmetic, so an undersized card is a
    // clean refusal rather than a half-allocated cache. A card that will not answer the free-memory question
    // is refused too - an unmeasured ask is not an admitted ask. Every vector enters its final size BEFORE
    // the first allocation and every hipMalloc writes its pointer directly into owned vector storage, so
    // there is no window in which a live pointer is unowned (r3: even push_back allocating can throw).
    // `is_swa` is the file's own per-block pattern. `admit` is a REQUEST: the effective
    // admission stored in `admit_rows` is min(admit, ring_rows) - clamped here by the same formula the route's
    // estimator uses, so one number derived from the actual bounds governs admission and staging everywhere.
    //
    // BL-116 adds the plane types, and changes only the BYTE cost of a row, never a row count: every rule above is
    // stated in rows, and rows are what the wrap, the retained floor, the rewind legality and the `filled == pbase`
    // continuation check all turn on, so a `q8_0` run and an f16 run of one geometry have identical row identities
    // (g9-kvq8test proves that by walking both). What a quantized plane changes: its retained and staging cost is
    // `rows * (kv_dim + (kv_dim / 32) * 2)` instead of `rows * kv_dim * 2`; its zero-fill still reads as zeros, because
    // zero codes against a zero scale decode to exactly zero; the checked preallocation arithmetic also charges the
    // read-decode scratch the quantized read needs (`2 * decode_rows * kv_dim * 2` bytes, or one plane's worth when
    // only one plane is quantized), and refuses naming required-vs-free before the first hipMalloc exactly as before.
    // A `q8_0` ask at a `kv_dim` that is not a whole number of 32-value blocks is a named refusal here too, so a
    // caller that skipped the route's earlier check still cannot get a rounded row.
    void init_bounded(int n_layers, int cap_rows, int kvd, const std::vector<bool> & is_swa, int window, int admit,
                      const MuseKvPlanes & kv = MuseKvPlanes{}, bool direct = false);

    void release();
    // Fill in where this batch writes and where attention reads, after checking that the layer holds exactly `pbase`
    // rows and that `pbase + rows` fits. Names the layer and both counts when it refuses. On the bounded route a
    // poisoned cache refuses first; then admission (rows <= admit_rows, refused before anything is staged or
    // written), then the sequence bound, then PAIRING: a layer with an unsettled batch (its slot handed out, its
    // advance not run) refuses a new slot, and while shared staging is reserved by a staged batch no other
    // layer's staged slot runs - staging is one buffer, and re-entering it under a live batch is the cross-layer
    // reuse r2's verdict named. A staged slot then reserves staging for that layer and row count until advance
    // or reset settles it. Past the wrap the staging copies are queued on `st` - the block's own stream, so they
    // are ordered with the pack and attention launches that read and write that staging buffer. On the bounded
    // route the slot itself marks the layer in flight and hands out no device state before that marking is set,
    // so no batch can exist unrecorded. The full-history route ignores `st` and carries none of this pairing.
    // Admission is against the EFFECTIVE admission (`admit_rows` = min(requested, ring)): a caller may ask for a
    // batch bigger than that and gets the named refusal; it is never silently served larger.
    void slot(int layer, int pbase, int rows, hipStream_t st, MuseKvSlot * out);
    // Only ever called once the block that wrote those rows has finished, so a failed block cannot lengthen the cache.
    // Bounded route: refuses an unpaired call (no batch in flight for this layer) and a row count that is not the
    // one slot() handed out - both poison, because the caller's and the cache's pictures of the rows can already
    // disagree. Completion semantics, split exactly (r4 verdict point 5: r3's single sentence promised
    // completion-backed publication everywhere but implemented it only for staged batches):
    //   STAGED batch: the commit copies into the ring are COMPLETED here (hipStreamSynchronize(st)) before the
    //     count moves - publication follows device completion, not queueing; a copy or sync failure poisons
    //     with the count unmoved.
    //   FAST-PATH batch: advance moves the host count WITHOUT a sync; the rows land on the media when `st` next
    //     completes - stream-ORDERED publication, exactly the ordering the control route has always had. The
    //     ENFORCEABLE boundary is then the caller's, and it is stated as a requirement: a bounded-route caller
    //     must pass a full completion of `st` before any host decision that consumes fast-path-published rows
    //     (next-pass sizing, rewind legality, reading a row back). The production generation route does exactly
    //     that at every step and prefill at its "block chain complete" / "cached step complete" stream syncs,
    //     which sit between a step's last advance and every later cache call; rewind is between-passes-only and
    //     so only ever reads synced state; the fixture synchronizes before every read-back (explicitly, or via
    //     a synchronous default-stream memcpy, which drains every stream).
    // Failure invalidation at that boundary: a device error reported at one of those syncs makes the run's own
    // completion check throw, and the cache belongs to that request and cannot outlive it - no state survives
    // a failed run to be reused. A future route that CAUGHT such an error while keeping the cache alive would
    // owe this contract a poison() call before any further slot/advance; E1 fixes in the refusal behavior such
    // a route would rely on, which is the coverage the route itself cannot exercise here.
    void advance(int layer, int rows, hipStream_t st);
    // Zero every row, rewind every layer to position 0 and clear the whole state: the only exit from a poisoned
    // or unsettled cache. The zeroing COMPLETES on `st` (stream sync) before any host state is cleared - a clear
    // that was merely enqueued has not cleared anything - and if the sync fails the cache stays poisoned and
    // throws. A new sequence must then claim pbase 0; no old row stays readable, and no mid-sequence resume is
    // offered - after eviction the earlier history is gone, and this cache refuses rather than pretending.
    void reset(hipStream_t st);
    // True rewind to a retained floor (BL-115 r3; R02 r3's legality model with the r2-verdict correction).
    // Between passes only, on an unpoisoned cache with NO batch in flight whose layers all end at the same
    // logical position H. The rewind target p0 replaces positions [p0, H) by re-generation, so it is legal
    // exactly when the history a query at p0 needs is still PHYSICALLY retained: need_start(p0) =
    // max(0, p0 - (window - 1)) must sit at or above floor = max(0, phys_hw - ring_rows). The floor belongs to
    // the media: phys_hw is the highest position ever committed to the rings, a rewind moves only the logical
    // counter, and so the floor SURVIVES successive rewinds - r2 derived it from the mutable counter, which
    // let rewind(2061) lower the floor and then wrongly admit rewind(2060) even though position 2061 had
    // already overwritten ring row 13. The floor is never lowered to admit a target; "resurrecting" an
    // overwritten row is the refusal this exists to make. On refusal every count is untouched; on success all
    // counts land at p0 and the stale rows [p0, H) stay in place exactly until re-generation overwrites them -
    // unreachable before that, because a batch at pbase reads only prefix rows below pbase and its own freshly
    // written rows. The replacement token at p0 is supplied by the next batch itself, before its attention
    // reads position p0, which is why rewind needs no device work.
    bool rewind(int p0, std::string * why_not);
    long long bytes() const;
    // The byte accounting named term by term: the growing full-history part, the FIXED windowed-ring part at
    // exactly the file's window, and the transient staging buffer as its own term. No headroom is hidden inside
    // another term, because in r2 the ring has none: staging carries the batch. The full-history route returns
    // the empty string, so text that appends this is byte-identical to today's.
    std::string bytes_note() const;
    // Allocated vs used, reported rather than assumed: rows retained per class, rows actually advanced (the
    // run's final per-layer count is `rows_used` for a uniform walk), and staging allocated against the batch
    // and span peaks slot() recorded. Empty on the full-history route.
    std::string usage_note(int rows_used) const;
    // BL-116: the RETAINED element types this cache was actually built with, as one fact for a diagnostic row: `f16`
    // while both planes are f16 (the text every accepted route wrote, unchanged), and `K-<type>+V-<type>` plus where
    // the attention read came from when either plane is `q8_0`. Reported, never inferred from a request.
    std::string plane_note() const {
        if (!quantized()) return "f16";
        return std::string("K-") + muse_kv_kind_name(kinds.k) + "+V-" + muse_kv_kind_name(kinds.v) +
               ",attention-read=per-block-f16-decode-of-quantized-planes";
    }
};

// Everything the block needs that does not change between its stages. `layer` is the only thing that
// makes this a block 3 runner as much as a block 0 runner: the pattern flag for that layer decides
// rotary and the mask, and the tensor names are built from it.
struct MuseBlockCtx {
    const MuseConfig * c = nullptr;
    Weights * w = nullptr;
    Gemm * gemm = nullptr;
    hipStream_t st = nullptr;

    int layer = -1;         // which block this is: 0 for the accepted bring-up and for the one-block route,
                            // 1..3 as the short prefill chain walks forward, 1..51 at full depth. It selects the
                            // weights, the rotary branch and the mask, exactly as before - a chain is this field
                            // taking more than one value in one run, not a second implementation.
    int T = 0;              // tokens in this batch
    // Keys already in front of this batch. For a prefill it is 0: the batch is the whole history. For an incremental
    // token it is the number of positions already run, which is both how many retained rows attention reads and the
    // row of the cache this block's own K and V land in.
    //
    // It is a KEY COUNT, not a position, and the distinction is the one that bites: the rotary angle never reads this
    // field, it reads pos_host, so a batch whose prefix is contiguous happens to agree with one that spells its own
    // position and a batch whose prefix is not cannot be told apart. Nothing here supports a gap, and `kv` being set
    // with a nonzero pbase is checked per layer against what that layer actually holds.
    int pbase = 0;
    // HOST memory, length T: the absolute position of each token, which is the rotary angle's source.
    // The block copies it to the device itself, on bc.st, before any kernel reads it, so a caller cannot
    // hand in a device pointer that lives on another stream or is already gone, and no kernel ever
    // dereferences a host pointer. Never pass device storage here.
    const int64_t * pos_host = nullptr;

    // Rotary pairing convention, recorded in every row this file emits so a comparison can never
    // silently switch it: "consecutive-pairs" is what the pinned reference executes for this model
    // (ggml_rope_impl mode GGML_ROPE_TYPE_NORMAL rotates ADJACENT elements, ops.cpp:6718 with
    // rotate_pairs(n_dims, 1, ...) against NEOX's halves step at :6723), and the ticket names the
    // other C++ reference as rotating halves instead. Both are implemented so the first logit
    // comparison decides by measurement; "halves" exists to be ruled out, never as a default.
    std::string rope_mode = "consecutive-pairs";

    // Whether every stage name this block emits carries its layer suffix. It is a route property, not a block
    // property, and it is set from the same integer that selects the route, so the two cannot disagree: the one-block
    // route keeps the accepted unsuffixed names (l_out, Qcur_rope) and a chain suffixes them (l_out-0 through
    // l_out-51), which is what keeps fifteen stages per block separable and matches the reference capture's own row
    // names. Default off, so a runner built without a route statement behaves like the accepted bring-up rather than
    // inventing names.
    bool suffix_stages = false;

    // The row name under which the run records this block's input tensor: embd_norm for block 0, l_out-<layer-1> for
    // a later block. Rows that consume the block's input name it from here instead of naming a placeholder, so a
    // reader of a chain's table can follow the graph from a row's inputs column to a row that exists in that table.
    // Unset behaves like the accepted one-block run, whose rows said `block_in` and whose bytes are evidence; the
    // caller sets it only where the names are suffixed, so no accepted table changes text.
    std::string in_name;

    // The layer-specific K and V this block reads and extends. Null is every route this engine has ever run: attention
    // over scratch allocated and freed inside the call, with no history retained, and `pbase` therefore required to be
    // 0. Non-null means this block's packed K and V are written at row `pbase` of its own layer's cache and attention
    // reads that cache's `pbase + T` rows, so the rows an EARLIER call wrote are the keys this call attends over. That
    // is what makes a nonzero `pbase` mean something: without a cache there is nothing in front of the batch, and
    // b_validate refuses the combination instead of letting attention read an unallocated prefix.
    //
    // Appended last so every construction of this struct that exists today keeps compiling and keeps its behavior;
    // nothing gains a cache by accident.
    MuseKvCache * kv = nullptr;

    // Appended to a suffixed stage name AFTER the layer (`l_out-0-dec`), and to every reference another row makes to
    // such a name, so one run can record a prefill chain and one incremental step in the same table without either
    // claiming the other's row. Both halves are derived from this one field, by the same function that names the row,
    // so a row cannot point at a name the table does not contain. Empty is every accepted route, and an empty suffix
    // leaves every accepted name exactly as it is.
    std::string stage_suffix;

    // How many keys in front of a query a WINDOWED block of this run may read at most - the run's declared sequence
    // bound, not the file's window. 0 is every route that exists today: a windowed block reads no more than one
    // window (b_validate refuses past it exactly as before) and no window clamp can bite. Non-zero, from a caller
    // that sized its KV for that many rows and asked for the bounded long-sequence route: a windowed block reads up
    // to that many keys, and the attention kernel drops each query's keys before position q - n_swa + 1, the
    // published sliding rule. Full-attention blocks are untouched by either form. Appended last so every
    // construction of this struct that exists today keeps compiling and keeps its behavior.
    int seq_cap = 0;

    // Whether a stage of this block waits for the device before the stage is handed to the reporter
    // (G9_MUSE_NOWAIT=1, PERF-5 candidate B; default true = today). It is a ROUTE property, set by the caller that
    // knows what its reporter does with the row: a reporter that writes comparison files reads the array, so the wait
    // is load bearing there, and a reporter that discards every row does not read it, leaving the wait to buy only a
    // place where an asynchronous failure surfaces and a stage attribution for it. A caller that leaves this true -
    // which is every construction that exists today, and every diagnostic and scoring route - runs the code that runs
    // now, wait for wait.
    //
    // What this cannot change: the nine b_launch_sync sites go on checking hipGetLastError whatever this flag says,
    // because that check is in the helper and is not gated. What it does change, and the whole cost of the flag:
    // hipStreamSynchronize is also where an error from an already-queued kernel is returned, so on a run that skips
    // the 17 stage waits, a kernel that fails during execution is reported at the next wait that survives - on the
    // generation route, the step's own "cached step complete" sync, which this diff leaves alone. Later report, same
    // error, one less stage of attribution; that is the trade being measured, not a hidden hazard.
    //
    // Two waits are not stage-feeding and are not gated: the position upload waits on a copy out of the caller's HOST
    // buffer (same-stream ordering does not cover a host source), and the K/V pack is the last checkpoint before the
    // attention GEMMs read the packed rows.
    bool stage_waits = true;
    struct MuseGraph * graph = nullptr;
    bool deferred_linear_pack = false;  // verified at the request stream barrier
    struct MuseGraph * scratch = nullptr; // reusable non-graph scratch (zero per-layer hipMalloc)
    float * fused_workspace = nullptr;   // request-owned, stream ordered
};

// The one place a block's stage row names itself: `name`, plus `-<layer>` when the batch is part of a chain, plus
// `stage_suffix`. The caller needs this function too, because a row that CONSUMES a block's output has to spell the
// producer's name the way the producer does: a chain's caller currently builds `l_out-<n>` by hand, and a second pass
// recorded into the same table needs `l_out-<n>-dec`. Deriving both from the same ctx is what makes a reference to a
// row that does not exist impossible rather than merely unlikely. An empty `suffix_stages` and an empty `stage_suffix`
// return the bare name, which is every accepted one-block row.
std::string muse_blk_stage_name(const MuseBlockCtx & bc, const char * name);

// attn_norm (weighted RMS, metadata epsilon) and the four projections taken from that same normed
// input - q, k, v and the attention gate, the last being what makes this architecture's gate a
// projection rather than a mask (muse-glimmer.cpp:93 and :97, both from `attn_inp` = cur).
// `block_in` is the block's input hidden state; `normed` receives the norm; q, k, v and gate receive
// [T][q_dim], [T][kv_dim], [T][kv_dim] and [T][q_dim] f32. Emits attn_norm, Qcur, Kcur, Vcur, gate.
void muse_block_head(const MuseBlockCtx & bc, const DevBuf & block_in, DevBuf & normed, DevBuf & q,
                     DevBuf & k, DevBuf & v, DevBuf & gate, MuseStageReporter * rep);

// From the block's raw projections to its output hidden state:
//   Q,K weighted RMS-norm at head_dim (:102-103) -> rotary on Q and K only where the pattern says so
//   (:107-111) -> K,V packed to the f16 cache layout attention reads -> causal attention with
//   kq_scale = 1/sqrtf(head_dim) (:77, :116) and the sigmoid gate folded into the same kernel
//   (:119-121, gemm.hip k_attn_gate) -> output projection (:124) -> unweighted RMS-norm at
//   post_norm_eps then the weight multiply (:128-129) -> residual add (:137) -> ffn_norm (:141) ->
//   up and gate projections and silu(gate)*up (:145-151, llama-graph.cpp:2676) -> down projection ->
//   unweighted RMS-norm at post_norm_eps then the weight multiply (:153-154) -> residual add (:157).
// `residual_in` is the block's input hidden state (the reference's inpSA), `l_out` receives the
// block output that becomes the next block's input. q, k, v and gate are read, never modified: the
// rope pass writes rotated copies so a re-run of the same block reproduces the same bytes.
//
// The buffers a caller hands IN as outputs (`normed`, q, k, v, gate here and in muse_block_head, and
// `l_out`) are allocated by this code, and DevBuf::alloc releases whatever the buffer held. So an
// output buffer must arrive empty, and a chained block must never be given the tensor it is about to
// read: passing block 2's `l_out` in as block 3's `l_out` would free block 3's residual source before
// the add. A chain therefore keeps one fresh output buffer per block and holds the earlier ones alive.
//
// When `bc.kv` is set, the packed K and V rows are written into that layer's cache at row `bc.pbase` instead of into
// scratch that dies with the call, and attention reads the cache's `bc.pbase + bc.T` rows: the rows an earlier pass
// wrote supply the keys in front of this batch and the rows this block just wrote supply the rest. Which is the whole
// mechanism of a cached step - the prefix is never recomputed, only read. The rows a layer holds are checked against
// `bc.pbase` before the read, and the count advances only after the block completes, so a block that throws leaves the
// cache exactly as it found it. The attention call itself is unchanged: `Gemm::attn` has always taken a prefix length
// and masked keys beyond it, and this is simply the first caller that gives it a nonzero one.
void muse_block_tail(const MuseBlockCtx & bc, const DevBuf & q, const DevBuf & k, const DevBuf & v,
                     const DevBuf & gate, const DevBuf & residual_in, DevBuf & l_out,
                     MuseStageReporter * rep);

// The matrices this block multiplies, in the order the block reads them: q, k, v and the attention
// gate, then the output projection, then up, gate and down. A caller that reports what the engine can
// execute (muse_diag.hip does) walks the same list, so a run names an unbuildable matrix before it
// runs any of them rather than after the one that needed it.
std::vector<std::string> muse_block_matrices(int layer);

// The names this code refuses to fake. Each one states the operation or the shape that is missing,
// so a failed run reports a hole rather than a number computed a different way.
const char * const muse_blk_gap_head_dim   = "muse-block: QK-norm needs head_dim == 128 (muse_qknorm.hip's fixed row length)";
const char * const muse_blk_gap_kv_heads   = "muse-block: n_head must be an exact multiple of n_head_kv (attention groups per KV head)";
const char * const muse_blk_gap_position   = "muse-block: this batch has keys in front of it, so it needs the layer-specific KV to read them from and none was given - a prefix with no cache is nothing to attend over";
const char * const muse_blk_gap_window     = "muse-block: the keys this batch reads pass this run's declared sequence bound for a windowed block - the sliding mask covers one window per query, and the bound is what the retained KV was sized for";
const char * const muse_blk_gap_cache_rows = "muse-block: the rows this layer's KV cache holds do not match the prefix this batch claims to read; a cached step must read exactly what the earlier pass wrote, in that order";
const char * const muse_blk_gap_cache_cap  = "muse-block: this batch would write past the retained KV cache's capacity; the cache is sized for the sequence this run declared and does not grow";
const char * const muse_blk_gap_cache_init = "muse-block: the KV cache was used before it was initialised with a layer count, a capacity and a kv width";
const char * const muse_blk_gap_cache_poison = "muse-block: this KV cache is POISONED after a failed device operation - its retained rows can no longer be trusted, so it reads and writes nothing more; reset() clears it for a NEW sequence from position 0, and a mid-sequence resume is refused because rows a windowed layer evicted are gone";
const char * const muse_blk_gap_cache_room = "muse-block: the bounded KV cache's checked preallocation arithmetic says this geometry does not fit the device's free memory; the run is refused before any allocation so no partial cache is left standing";
const char * const muse_blk_gap_cache_kind = "muse-block: a retained KV plane of the type this run asked for cannot be laid out at this kv width, or is not a pairing this runtime serves; the cache is refused before any allocation rather than served as some other type";
const char * const muse_blk_gap_kv_pack = "muse-block: a row this batch would have written to its quantized KV planes is not representable in them, or a plane write did not complete; neither plane's rows are published, the cache is POISONED, and only reset() makes it usable again";
const char * const muse_blk_gap_kv_route = "muse-block: this cache holds no quantized KV plane, so its f16 rows are written by the accepted conversion kernel the block launches; the typed pack entry point serves a cache with at least one quantized plane, because that is the route whose per-batch reject status word it allocates, and it refuses rather than write f16 rows through a path with no validation word to read";
const char * const muse_blk_gap_cache_pair = "muse-block: slot() and advance() did not pair on the bounded route - one batch per layer at a time, advancing exactly the rows slot() handed out; an unpaired or mismatched call means two writers may target the same rows, so the cache poisons rather than publishes";
const char * const muse_blk_gap_matrix     = "muse-block: this matrix has no decode and prefill kernel in this engine";
const char * const muse_blk_gap_tensor     = "muse-block: the model file does not carry this tensor";
const char * const muse_blk_gap_rope_mode  = "muse-block: rope_mode must be consecutive-pairs or halves";

} // namespace g9
