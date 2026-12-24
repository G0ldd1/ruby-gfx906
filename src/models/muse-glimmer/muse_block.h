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
};

struct MuseKvCache {
    std::vector<__half *> k, v;   // device buffers, one per layer, `capacity` rows of kv_dim each
    std::vector<int> filled;      // rows written for that layer
    int layers = 0, capacity = 0, kv_dim = 0;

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
    void release();
    // Fill in where this batch writes and where attention reads, after checking that the layer holds exactly `pbase`
    // rows and that `pbase + rows` fits. Names the layer and both counts when it refuses.
    void slot(int layer, int pbase, int rows, MuseKvSlot * out);
    // Only ever called once the block that wrote those rows has finished, so a failed block cannot lengthen the cache.
    void advance(int layer, int rows);
    long long bytes() const;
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
const char * const muse_blk_gap_matrix     = "muse-block: this matrix has no decode and prefill kernel in this engine";
const char * const muse_blk_gap_tensor     = "muse-block: the model file does not carry this tensor";
const char * const muse_blk_gap_rope_mode  = "muse-block: rope_mode must be consecutive-pairs or halves";

} // namespace g9
