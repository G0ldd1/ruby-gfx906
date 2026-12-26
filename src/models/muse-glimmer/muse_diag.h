// Diagnostic forward for muse-glimmer on Ruby's own g9core/HIP path. g9-info keeps refusing a Muse file
// ("metadata parsed, no runtime wired"), g9-gen reaches the generation path only through its experimental
// --muse-greedy option, and g9-server serves a Muse file only when started with --experimental-muse; every other
// caller refuses it. The two entry points here are the diagnostic (tools/g9-muse-diag) and the generation path
// (MuseModel below, and muse_greedy on top of it). The diagnostic runs the parity ladder - the Q3_K embedding row
// decode and the unweighted embedding RMSNorm, then all of block 0: its pre-attention norm and four IQ2_S projections
// (q, k, v, gate), the 128-wide weighted Q/K norms, rotary where the sliding-window pattern asks for it, causal
// attention with the output gate applied before the output projection, the post-attention norm and residual, the
// normalized SwiGLU, and the post-FFN norm and residual - and writes every stage's rows keyed by absolute position and
// sequence id, so a stage can be matched against the pinned reference's capture by operation and inputs rather than by
// a name either side invented. The block itself is muse_block.hip, indexed by layer, so a later rung runs block 3
// through the same code with rotary off and full attention, and the full-depth route runs all 52 blocks of the verified
// model through that same loop - 39 windowed blocks that rotate and 13 full-attention blocks that do not - and then the
// head: the weighted final norm, the untied projection to n_vocab, the metadata logit scale and the tanh softcap. Which
// of the three depths runs is `n_blocks`, and no route has its own copy of the block arithmetic.
// It also states which device it ran on (PCI bus id) and which kernel path each matrix actually took. The full-depth
// route computes a logits row for every position, which is a measurement of its own: the generation path below is the
// only thing here that produces text, and it shares the diagnostic's block, head and step code rather than the
// diagnostic producing text. It does not share the diagnostic's LOGITS extent: a generation run's prefill head
// projects only the row it samples next (BL-113), because every other row's logits would be computed, copied and
// discarded. The comparison files and the scored chunk's per-position logits - the things a comparison is written
// against - still carry every row.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <cstdint>
#include "muse_greedy_select.h"   // BL-117/S09: the opt-in device greedy selector the generation route's handle owns

namespace g9 {

struct StageRow {
    std::string name;         // this diagnostic's own label
    std::string op;           // the operation that produced it: GET_ROWS, RMS_NORM, MULMAT
    int layer = -1;
    std::string dtype;        // f32 for every stage this writes
    std::vector<int64_t> ne;  // logical extents, rows outermost
    long long bytes = 0;
    unsigned long long fnv64 = 0;
    int32_t seq_id = 0;
    int32_t pos_first = -1, pos_last = -1;
    std::string inputs;       // the tensors this stage consumed, which is what makes it matchable
    std::string file;         // stage values, raw f32, written under the out directory
};

struct DiagMatrix {
    std::string name;         // the GGUF tensor
    std::string type;         // ggml type name
    std::string layout;       // how Weights::load uploaded it
    std::string kernel_gap;   // "" when the engine has decode and prefill kernels for it, else why not
    bool int8_path = false;   // the prefill runs on quantised activations
};

// The full-depth route's block count. Named instead of spelled at the call site, and checked against the selected
// file's own block_count before anything is uploaded: "run every block, then produce logits" is written for this
// verified model, so a file of another depth must be refused rather than silently run shorter and reported as logits.
const int MUSE_BLOCKS_FULL = 52;

// The outer bound on a run's declared sequence limit (CTX-1): a caller may ask for a bound above the file's window
// only up to this number - and only up to the file's own trained context when THAT is smaller, which muse_check_bound
// in muse_diag.hip enforces at BOTH shared entry paths (muse_check_prompt, so the handle's run and muse_greedy, and
// the diagnostic ladder directly: library calls included, prefill-only runs included) before any upload or sizing.
// It bounds the ASK, not the allocation - what an ask actually sizes is muse_seq_bytes / scratch_bytes_for, and
// whether that fits the card is answered by muse_check_room inside MuseModel::run and muse_diagnostic BEFORE
// anything is allocated. Two steps of the pinned file's own 2048 window: a bounded extension, not a leap to some
// other model's 32K or 512K.
const int MUSE_SEQ_CAP_MAX = 32768;

struct MuseConfig;   // config.h: the free ceiling helper below reads its trained-context field; no include here (pimpl header)
struct DevBuf;       // core/device.h: the batch residual selector below takes it by reference; no include here

// The one ceiling a declared bound may reach: min(MUSE_SEQ_CAP_MAX, the file's trained context when stated).
// The library enforces it at both shared entry paths; every tool that refuses --ctx on its own asks THE SAME number.
long long muse_seq_ceiling(const MuseConfig & c);

// CTX-4: run the window clamp's numerical proof through the actual attention path (Gemm::attn plus its softmax
// kernel, the same call a Muse block makes) on synthetic exact inputs, and refuse non-numeric failure loudly:
// zero-value keys make every visible score zero, so each value row's one-hot marker must read back in its own
// dimension as exactly that key's uniform share, and a key dropped by the clamp or by causality must read back as
// exact 0.0f. Writes DIR/muse_attn_edge.tsv (one row per assertion) and throws naming the first failed assertion
// when any check fails. The window it proves is the FILE's: it opens `model_path` for metadata only, uploads no
// weights, and its exact shares are written for the file's 2048-key window.
void muse_attn_edge_check(const std::string & model_path, const std::string & out_dir);

struct DiagReport {
    int device_index = -1;
    std::string device_name, device_bdf, device_arch, device_target, matrix_units;
    int tokens = 0;
    // What the file's own pattern says about the blocks the run executed, counted from `is_swa` rather than asserted:
    // how many blocks rotate in the sliding-window class and how many are full-attention NoPE. Stated for the
    // full-depth route, where the 39/13 split is part of what "all 52 layers" means. Empty on the shorter routes,
    // whose per-block lines already carry the same fact block by block.
    std::string pattern;
    // One line per block actually run, stating the branch that block took and where its residual came from:
    // rope applied or not, windowed or full attention, and the name of the tensor that served as both its
    // input and its residual addend. This is the run's own statement of the block chain - which block read
    // which block - so a four-block table can be read without re-deriving the pattern from a layer number.
    std::vector<std::string> blocks;
    std::vector<StageRow> stages;
    std::vector<DiagMatrix> matrices;
    // The logits tail, present only on the full-depth route. `logit_rows` holds one line per position in exactly the
    // reference driver's own row format (`<pos> top1=<id> bits=<f32 bits of the top value> margin=<top1 - top2>
    // rowhash=<fnv64 of the row's bytes>`), so the native table and the CPU table diff line against line without a
    // converter and without grading anything by a single whole-run hash. `logits_file` is every position's row as raw
    // f32, `[T][n_vocab]`, and `logits_note` states the extents, the finite count and the byte arithmetic that was
    // checked before the file was opened.
    std::vector<std::string> logit_rows;
    // The last position of `logit_rows`, ranked five deep in the same `rank= id= bits= margin_from_top1=` form
    // `decode_top5` uses, so the two passes' final rows can be read against each other five deep rather than only by
    // their top-1. Computed from the capped values the run wrote, from no other source.
    std::vector<std::string> logit_top5;
    // `logits_precap_file` is the same [T][n_vocab] extent BEFORE both the metadata logit scale and the tanh cap: the
    // head projection's own output, which is muse-glimmer.cpp:173, while the scale is :174 and the cap :176-180. (The
    // first version of this comment said it was taken after the scale, which is what the code does NOT do: the file's
    // row says `logit_scale=not-yet-applied,softcap=not-yet-applied`, and a header that contradicts the row it
    // describes is worse than no header, because the row is what a comparison is written against.) It is kept because
    // the cap is a contraction (d/dx cap*tanh(x/cap) = sech^2(x/cap) <= 1): with only the capped values a
    // head-projection error and a cap that is hiding one look the same, and at depth that is the difference between a
    // fixable divergence and a run to discard. `logits_last_file` isolates position T-1 so it can be put against a
    // single reference row without slicing.
    std::string logits_file, logits_precap_file, logits_last_file, logits_fingerprint, logits_note;
    long long logits_bytes = 0;

    // ---- a bounded greedy loop through retained state (opt-in: muse_diagnostic's `decode_count`) ----------------
    // The prefill above can leave each layer's K and V on the card instead of throwing them away with the call. When
    // it does, this second pass runs a fixed number of single-token steps: step 1 feeds the token id whose logit was
    // largest in the prefill's last row, and every later step feeds the id THIS pass' previous step ranked first -
    // each at the next absolute position, reading the retained rows as its prefix, recomputing nothing that is
    // already there. The count is stated before the run and the loop stops by itself; this is a measurement, not a
    // sampler. Everything below is that pass' own measurement, kept in its own fields so the prefill stage table,
    // logits table and notes that a comparison is already written against stay byte for byte what they were.
    bool decode_ran = false;
    int decode_steps = 0;          // cached steps actually run; 1 is the route the single-step option runs
    int32_t decode_pos = -1;       // absolute position of the LAST step's token: tokens + decode_steps - 1
    int32_t decode_token = -1;     // the id fed into the last step (the previous step's own top-1; the prefill's at step 1)
    std::string decode_logits_file, decode_precap_file, decode_result_norm_file, decode_kv_tsv;
    // The FIRST step's logits pair and final norm, kept separately and only when more than one step ran (their rows
    // carry the `-dec1` suffix), so the first cached step of a multi-step run can be put against a single-step run's
    // `-dec` bytes: cache capacity is a number a step never reads, and whether that is invisible in the step's own
    // logits is exactly what that comparison settles. Empty when one step ran - then the `-dec` files ARE step 1's.
    std::string decode_first_logits_file, decode_first_precap_file, decode_first_result_norm_file;
    // `decode_logit_rows` holds one row per step in exactly the format `logit_rows` uses, keyed by that step's OWN
    // absolute position, so a next-token comparison reads them the same way. `decode_top5` ranks the LAST step's row
    // five deep (`rank=<n> id=<vocab id> bits=<f32 bits> margin_from_top1=<top1 - this>`), because a next token that
    // differs is only interpretable against how far behind the runner-up actually was.
    std::vector<std::string> decode_logit_rows, decode_top5;
    // The loop's ordered result as one table without a vocabulary dump per step: one line per step in
    // `decode_trace` (`step pos fed_id next_id margin` header included when written), and the file it goes to. The
    // K fed ids, one per line, also land in `decode_generated_ids_file`: the ids a later full recomputation of the
    // SAME sequence must feed are read from that file, never copied out of a log by hand.
    std::vector<std::string> decode_trace;
    std::string decode_trace_file, decode_generated_ids_file;
    // The steps' own block lines, kept OUT of `blocks`: that vector is the prefill chain's, its length is the block
    // count a reader counts, and the accepted 52-line table is what comparisons were written against. It carries the
    // LAST step's lines - every step ran the same block sequence, decode_note says so - in the same format, because
    // it is the same function, so the two lists can be read line against line.
    std::vector<std::string> decode_blocks;
    std::string decode_note, kv_note;
    // The retained cache's own size and per-layer table, so "it read what prefill wrote" is a checked statement about
    // named bytes rather than an inference from a passing exit code.
    long long kv_bytes = 0;
};

// Runs the diagnostic over `tokens` at absolute positions 0 .. n-1 for sequence id 0, writing stage values and a
// ruby_stages.tsv under out_dir. `n_blocks` selects how far the prefill runs: 1 (the default) is the accepted
// one-block bring-up, blocks 0 only; 4 runs blocks 0, 1, 2 and 3 in series, each block reading the previous block's
// device-residual output; MUSE_BLOCKS_FULL runs every block of a file that declares exactly that many and then the
// logits tail - final weighted RMS norm at the metadata epsilon, the untied projection to n_vocab, the metadata logit
// scale, then the configured tanh softcap on the scaled values. Any other value is refused rather than rounded. On the
// full-depth route only the chain's own `l_out` rows on a checkpoint grid keep their bytes; every other block stage is
// recorded as a row with no file, because 52 blocks of per-stage values would add size and a PCIe transfer without
// adding anything a row does not already state. Throws if the file is not muse-glimmer, if a stage cannot be produced,
// if the pattern does not match what the requested route claims, or if any write does not land in full - a partial
// stage file is a failure, never a smaller success.
// `decode_count` > 0 asks for a bounded greedy pass after the logits: keep each block's K and V on the card (they are
// the same f16 rows attention already read, so retaining them changes no arithmetic), then run exactly that many
// single-token steps. Step 1 feeds the id this run's own logits rank first at position `tokens` - 1; every later step
// feeds the id the previous step ranked first, at absolute position `tokens` + k - 1. Each step reads its layer's
// retained rows from row zero and appends only its own row. A count of 1 is exactly the single-step route that was
// measured first - same names, same files, same checks. It requires the full-depth route, because without logits
// there is no first greedy token to feed in, and a count that would put a windowed block past its window, or the
// position sum past an integer, is refused before the KV is sized or a byte is allocated. The pass reports through
// the `decode_*` fields; its rows carry a `-dec` (last step), `-dec1` (first step, only when the count exceeds one)
// or `-dec<k>` (middle steps, rows recorded, values not written) name suffix, so the prefill tables above it are
// untouched: two passes, one table, no ambiguous row name and no overwritten stage file. `seq_cap` (the bounded
// long-context step) raises only the key-count bound of a run that explicitly asks for it: 0 is the file's own
// window and every accepted comparison was written that way; a non-zero bound never raises the window itself -
// blocks inside one window mask as always, and past it the sliding blocks clamp per query to the window while the
// full-attention blocks read the whole prefix. A clamped block states the clamp in its own row text.
DiagReport muse_diagnostic(const std::string & model_path, const std::vector<int32_t> & tokens,
                           const std::string & out_dir, int n_blocks = 1, int decode_count = 0, int seq_cap = 0);

// What the readable generation path leaves behind: the ids it FED, in order - which is exactly the completion, since
// step 1 feeds the prefill's own top-1 and every later step feeds the previous step's - and the statements a caller
// prints to make the run checkable without opening a single file. `pending` is the LAST step's own top-1: a
// prediction with no step to consume it, reported and never included in `ids` and never fed.
struct MuseGenResult {
    std::vector<int32_t> ids;
    std::string stop;              // "requested-count" or "end-of-text" (stop_at accepted the next candidate id);
                                   // this caller passes no on_token, so never the third value "cancelled"
    std::string pattern;           // the file's own block classes, counted, as muse_diagnostic states them
    std::string device_line;       // which device executed the run
    int32_t pending = -1;          // the unfed final prediction; -1 only when no step ran
    double pending_margin = 0.0;   // its margin_top1_minus_top2, the row's own number
    double prefill_s = 0.0, decode_s = 0.0;
    std::string note;              // bound, retained-KV and per-layer row-count statements
};

// ---- BL-116: what element type the retained KV planes hold ------------------------------------------------------
// A run selects the retained K plane and the retained V plane separately, and the selection is a REALIZED property of
// the run, reported back with the bytes it cost: `q8_0` buys a smaller retained plane and nothing else - the attention
// read still consumes f16 rows, produced per block from the stored codes and scales. The point type names the accepted
// BL-116 codec's layout exactly: 32 fp32 values per block, one f16 scale per block at `amax / 127`, one i8 code per
// value, codes and scales in separate regions of the plane (codes first, then the plane's whole scale region), so a
// plane of `rows` rows at width `kv_dim` costs `rows * (kv_dim + (kv_dim / 32) * 2)` bytes against f16's
// `rows * kv_dim * 2`. Nothing here rounds, truncates or re-derives that: the codec itself is the accepted
// `muse_kv_q8.h` / `muse_kv_q8_hip.h` pair, vendored unedited, and the runtime's pack path is compared against it by
// g9-kvq8test rather than claimed to match.
//
// Exactly three pairings exist, and the fourth is refused by name rather than served: f16 K with a `q8_0` V plane is
// supported (the K plane is what the read path is most sensitive to), a `q8_0` K plane with an f16 V plane is not - it
// is not a pairing the accepted codec's own two-plane pack ever had a mode for, and a runtime that quietly swapped the
// planes to serve it would have to call its output something other than what the caller asked for. An unset selection
// is f16/f16, which is every accepted BL-115 route, byte for byte.
enum class MuseKvKind : int { f16 = 0, q8_0 = 1 };

struct MuseKvPlanes {
    MuseKvKind k = MuseKvKind::f16, v = MuseKvKind::f16;
    bool quantized() const { return k == MuseKvKind::q8_0 || v == MuseKvKind::q8_0; }
};

// The names this surface accepts, and the only parser for them: `f16` and `q8_0`, exactly, nothing else. A near-miss
// ("fp8", "q8", "Q8_0", an empty string) is a refusal that names what was accepted, never a default to f16 - silently
// serving the default is the failure mode this whole type exists to prevent.
const char * muse_kv_kind_name(MuseKvKind kind);
bool muse_kv_kind_parse(const std::string & text, MuseKvKind * out);
// One selection string from a CLI flag or an API field: either one kind for both planes (`q8_0`) or both named
// explicitly (`k=f16,v=q8_0`). Unknown keys, a missing half, a repeated half, an empty side and an unparsable kind all
// refuse with the text that caused it, and none of them leave `*out` partly written.
bool muse_kv_planes_parse(const std::string & spec, MuseKvPlanes * out, std::string * why_not);
// Which pairings this runtime serves, at this `kv_dim`: the three above, and `q8_0` only at a width that splits into
// whole 32-value blocks. On refusal `*why_not` says which plane, which value, and why - this is the check that runs
// before a byte is allocated, so a bad selection never becomes a half-sized cache.
bool muse_kv_planes_supported(const MuseKvPlanes & p, int kv_dim, std::string * why_not);
// The bytes one row of one plane costs at this width: `kv_dim * 2` for f16, `kv_dim + (kv_dim / 32) * 2` for `q8_0`.
// Returns -1 with a reason for a `q8_0` plane whose width is not a whole number of blocks. Checked: no caller may
// multiply a row count by this without its own overflow test (muse_bounded_need and MuseKvCache::init_bounded both do).
long long muse_kv_plane_row_bytes(MuseKvKind kind, int kv_dim, std::string * why_not);

// ---- the persistent handle: the model loaded once, so a request pays for its state and not for the weights --------
// One run's ask: the prompt's ids, how many cached greedy steps it may take at most, and the two questions the run
// asks its caller while it goes. `stop_at` is the question muse_greedy already asked - is this candidate the id to
// stop on - and is asked of every candidate BEFORE it is fed, so a refused id is never fed and never in `ids`.
// `on_token` is the same candidate one moment later: the run has decided to feed it and asks whether to go on at all.
// It is asked before the step runs, so a caller that has seen enough (or whose client has gone) stops the loop after
// the tokens it already took, and neither the token's forward pass nor any later one happens. Answering false is a
// request to stop, not a refusal of the token: the run keeps its arithmetic decisions to itself, and neither answer
// changes which id the argmax picked. A caller that wants neither question leaves the field empty.
struct MuseRunReq {
    std::vector<int32_t> ids;
    int max_steps = 1;
    // The run's declared sequence bound in keys (CTX-1): 0 is every route accepted so far - prompt + steps must fit
    // in the file's window, refused before anything is sized. Non-zero asks the bounded long-context step: the bound
    // must be at least the file's window, prompt + steps must fit inside it, the retained KV is sized to it, and the
    // sliding blocks then read each query's last window keys while the full-attention blocks read the whole prefix.
    // The window itself is never raised: it is the file's number, and this bound only lets reads pass it masked.
    int seq_cap = 0;
    // BL-116: the retained planes' element types for THIS request (default f16/f16 = every route accepted before it).
    // It sits with the run-shape asks and every caller here fills the struct by named field, so no existing
    // construction of it gains a quantized plane by accident. A `q8_0` ask is served on the bounded route, which such
    // an ask selects; nothing answers it with f16 planes or the reverse - the run refuses instead. This is the run's
    // own ask: the cache it describes belongs to this run and is released when the run ends, so no two runs share a
    // plane type, and no server or CLI option has to be re-read by the cache itself.
    MuseKvPlanes kv;
    std::function<bool(int32_t)> stop_at;
    std::function<bool(int32_t)> on_token;
    bool collect_margins = false;   // parity tests only
};

// What one run of the handle leaves behind: the ids it FED, in order, which is the completion; `stop` as to which
// bound ended it; the unfed final prediction and its margin; the two timings; and the note. The prompt's state is
// gone by the time this is returned, so the next run starts from nothing but the weights.
struct MuseRun {
    int graph_captures = 0, graph_replays = 0;
    unsigned long long decode_selection_bytes = 0;
    std::vector<double> decode_margins;
    std::vector<int32_t> ids;
    std::string stop;              // "requested-count", "end-of-text" or "cancelled" (on_token answered false)
    int32_t pending = -1;          // the unfed final prediction; -1 only when no step ran
    double pending_margin = 0.0;
    double prefill_s = 0.0, decode_s = 0.0;
    std::string note;
};

// The model a run reads, held open across runs: the file's mapped metadata, the uploaded weights and norms, the
// embedding table `embed_row` reads from, the stream every kernel is queued on, and the GEMM engine that owns the
// dequantising stream and its scratch. `muse_greedy` builds one, runs once and lets it go; a server that answers
// several requests from one process builds one once and calls `run`, so a second request no longer reads the file
// again or uploads the weights again - which is the whole reason for this class.
//
// What is NOT here is the state of a request. Every buffer whose row count is the prompt's length, both scratch
// chains, the per-layer KV cache and the absolute-position array are locals of `run`, sized to that request, and
// freed when it returns or throws: a request inherits no rows, no positions and no counters from the one before it,
// and an error partway through a run releases what that run allocated through the same guards. One run at a time
// per handle; a caller that has several threads serialises them itself (the server's Muse engine holds a mutex).
// The device a handle runs on is the one that is current when it is constructed: a caller whose threads start on
// another card sets that card current before opening the handle and before each run (as the server's engine does).
//
// Throws with muse_greedy's refusals - a file that is not muse-glimmer, a pattern or depth that is not the verified
// one, a missing or mis-shaped head tensor, a matrix with no kernel, no device record - before any block runs, and
// with the prompt refusals (empty, a count below one, an id outside the vocabulary, a sum past the window) from
// every `run` before its state is sized.
class MuseModel {
public:
    explicit MuseModel(const std::string & model_path);
    ~MuseModel();
    MuseModel(const MuseModel &) = delete;
    MuseModel & operator=(const MuseModel &) = delete;

    MuseRun run(const MuseRunReq & req);

    // Teacher-forced scoring of one caller's chunk (M2.0; the KLD consumer's surface, g9-kld.muse.cpp): exactly
    // n ids of `ids` are consumed at positions 0..n-1 of a FRESH per-call KV - the caller owns the template and
    // the BOS, the engine adds nothing. Rows first..n-1 of the capped full-vocab logits (the same head the
    // generation path reads) are written contiguously to `scored_logits` at (j - first) * n_vocab; every
    // returned row is finite or the call throws. prefill=true: ONE real prefill of n rows, all scored rows kept,
    // one-token prompt evaluation staying on the prefill route; prefill=false: n teacher-forced single-token
    // forwards fed in the caller's order (never an argmax) - the surface where a baseline and a candidate
    // compare row by row. Refusals (null pointer, n < 2, first outside [0, n-1), an id outside the vocabulary,
    // n past the attention window, no room) come before any device work of the chunk.
    void score_chunk(const int32_t * ids, int n, int first, bool prefill, float * scored_logits);

    // What the loaded file says about a run's bounds: prompt ids + steps must fit in `window()` (the file's own
    // sliding window - the single-window cap the refusals state) unless the run declares a larger `seq_cap`, which
    // is bounded by its caller and only lets the masked sliding reads pass the window; and no id at or above
    // `n_vocab()` is accepted.
    int window() const;
    // What the loaded file allows as a declared sequence bound: muse_seq_ceiling of its own config - the built
    // MUSE_SEQ_CAP_MAX, or the file's trained context when that is smaller. MuseEngine and the CLIs ask for it so
    // the refusal they print before loading is the refusal the library would give after.
    long long seq_ceiling() const;
    int n_vocab() const;
    int n_embd() const;
    int n_blocks() const;
    // The bytes one run of `rows` rows will size before its first block runs: the per-layer retained KV (every
    // layer's K and V, f16, `rows` rows) plus the logits head's device scratch for a full-rows prefill (pre-cap and
    // capped fp32). A caller validating a declared seq_cap asks THIS question before the model sizes any of it;
    // the answer is arithmetic the run itself would do, not an estimate.
    long long scratch_bytes_for(int rows, long long head_rows = -1) const;
    const std::string & device_line() const;   // which device a run of this handle executes on
    const std::string & pattern() const;       // the file's block classes, counted, as muse_diagnostic states them

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The generation path in one call: open the handle, run once, release it. Same code as `MuseModel` below it line for
// line - this is the one-shot caller's view, not a second implementation - and the same full-depth prefill, the same
// logits head and the same cached greedy step as
// `muse_diagnostic(..., MUSE_BLOCKS_FULL, decode_count)`, with NOTHING written and nothing read back that the next
// token does not need. Every number comes from the same code the diagnostic runs: block 0's norm and projections
// enter the way the prefill computes them, every block after through muse_block_head/muse_block_tail with a retained
// per-layer KV cache, the head through run_head with empty file paths (its rows are recorded in a throwaway report
// and its capped logits are read back because the argmax reads them), and each step's next id is that head's own
// argmax, so generation feeds itself exactly as the measured pass did. Stage values never touch disk and the caller
// needs no output directory. It shares the diagnostic's refusals before any device work: a non-muse-glimmer file, a
// pattern that is not the full-depth one, a missing or mis-shaped head tensor, a matrix with no kernel, an empty
// prompt, a step count below one, and a prompt-plus-count sum past the file's configured attention window or past
// an int. `stop_at` is consulted for each candidate before it is fed; when it accepts, the run stops with that id
// reported as `pending`, not included in `ids`. After the last step every layer's cache is checked to hold exactly
// the prompt rows plus the steps run, the same claim the diagnostic checks. Throws with the diagnostic's messages
// on any refusal or device error; a throw frees the stream and every buffer through the same guards.
MuseGenResult muse_greedy(const std::string & model_path, const std::vector<int32_t> & prompt,
                          int max_steps, const std::function<bool(int32_t)> & stop_at, int seq_cap = 0,
                          const MuseKvPlanes & kv = MuseKvPlanes{});

// BL-115 r6: what the bounded generation route refuses when asked to schedule a prefill that is not a schedule.
// MuseModel::run refuses an empty prompt, a count past int and an over-bound sequence in muse_check_prompt before
// this is ever consulted, so a non-positive argument here is a caller that planned nothing; it is named, not
// silently computed.
const char * const muse_gen_gap_chunk_plan = "muse-gen: the prefill chunk planner takes a positive row count and a"
                                             " positive batch bound; a prompt with no rows or a stage of no rows"
                                             " schedules nothing and is refused by name";

// The bounded generation route's prefill batch schedule (BL-115 r6): the rows of a `total_rows` prompt split into
// batches of at most `stage_rows` rows each - the effective admission of the cache the run will build. ONE rule,
// shared by every site that needs it: MuseModel::run feeds the prefill by this schedule and g9-cptest asserts
// against this schedule, so the plan the fixture proves is the plan the route runs; a copied rule could drift.
// Front-greedy: every batch takes `stage_rows` rows until fewer remain, and those remainder rows form the last
// batch. The function therefore states, and g9-cptest pins, these properties: every size lies in
// [1, stage_rows]; the sizes sum to exactly `total_rows` (every input row is scheduled once, no padding row);
// the batches cover the rows in forward order from row 0 (contiguous absolute positions); and there is never a
// zero-length tail - a multiple of `stage_rows` ends on one exactly-full batch - so the batch count is exactly
// ceil(total_rows / stage_rows), at least one. It is host arithmetic on two ints: no device, no allocation, and
// nothing here decides what the batches DO, only how many rows each carries.
std::vector<int> muse_plan_chunks(int total_rows, int stage_rows);

// ---- r7 F1/F2: the other per-batch decisions the bounded prefill loop makes ------------------------------------
// Exported for the same reason as muse_plan_chunks: MuseModel::run CALLS these and g9-cptest pins them, so a
// tested decision IS the running decision. All of them are host arithmetic or a reference selection: no device
// call, no allocation, nothing read from the card.

// (1) Which buffer's values feed block `block`'s input-and-residual operand. Block 0 of EVERY batch takes the
// ENTRY buffer - the normalized prompt embeddings for that batch's rows - whatever `current` was bound to
// when the batch began: a binding carried across the batch boundary makes batch 2's block 0 add the previous
// batch's last-row hidden as this batch's row-0 residual (the operand muse_block_tail adds at
// muse_block.hip:1126), which is numerically wrong while remaining finite. Blocks after 0 take `current`, the
// previous block's output exactly as the accepted single-batch chain binds it - so the selector can never
// hand back the buffer the block is about to WRITE (that would alias input over output). A null entry or
// current is a planning error and throws; neither is ever fallen back from.
DevBuf & muse_chunk_head_residual(DevBuf * current, DevBuf * entry, int block);

// (2) The absolute positions of one batch's rows: chunk_first, +1 per row. RoPE reads THIS table, never pbase,
// so a batch cannot restart the sequence locally; this is the only site a batch's positions come from.
std::vector<int64_t> muse_chunk_positions(int chunk_first, int rows);

// (3) The row of the last batch the prefill head projects: its last row, global position `total_rows - 1` on
// every schedule, which on a one-batch run is the accepted single-batch row. A batch extent below one is a
// planning error and throws.
int muse_chunk_head_row(int last_batch_rows);

// (4) The head's absolute position base: the first row of the last batch. The schedule is re-checked against
// `total_rows` here - chunks that do not sum to exactly the prompt rows throw rather than reach a head.
int muse_chunk_head_base(int total_rows, const std::vector<int> & chunks);

// (5) The exact comparison positions of one generation run, for A/B work against the dense route: the head's
// row (absolute `total_rows - 1`), then decode step k at absolute position `total_rows + k`, k = 0..steps-1.
// Both arms key every emitted row by absolute position, so two schedules cannot compare different rows; the
// P4 plan enumerates these and g9-cptest pins this table.
std::vector<long long> muse_gen_compare_positions(int total_rows, const std::vector<int> & chunks, int steps);

// The bounded route's room estimate, split out of the card query so the arithmetic is pinnable by tests.
// MuseBoundedNeed holds exactly what muse_check_room_bounded charges: ring and effective-stage rows, the ONE
// shared staging buffer's rows, per-class layer counts, and the byte terms - retained KV, staging, the
// projected logits rows, the headroom added for unmodelled scratch, their checked sum, and the total the card
// must have free. Only muse_check_room_bounded asks the card; g9-cptest compares these fields against
// independent literals (r7 F3). A geometry that does not fit countable arithmetic throws with `who`'s words.
struct MuseBoundedNeed {
    long long ring_rows = 0, stage_rows = 0, ws_rows = 0, nswa = 0, nfull = 0;
    long long retained_b = 0, staging_b = 0, logits_b = 0, headroom_b = 0, lower_b = 0, need_b = 0;
    // BL-116: the same two terms split by plane, so a `q8_0` plane's cost - codes region plus scale region - is a
    // number a reader can check against `rows * (kv_dim + (kv_dim / 32) * 2)` instead of having to trust a total.
    // `retained_b` / `staging_b` remain the sums of the two, so every BL-115 expectation of them stands.
    // `decode_b` is charged ONLY when a plane is `q8_0`: the per-block f16 rows the attention read is served from,
    // two planes x `decode_rows` rows x `kv_dim` x 2 bytes, reused by every layer and never retained between blocks.
    long long k_row_bytes = 0, v_row_bytes = 0, retained_k_b = 0, retained_v_b = 0;
    long long staging_k_b = 0, staging_v_b = 0, decode_rows = 0, decode_b = 0;
};
MuseBoundedNeed muse_bounded_need(const MuseConfig & c, long long seq_rows, long long head_rows,
                                  int admit, const char * who, const MuseKvPlanes & kv = MuseKvPlanes{});

// The prompt gate muse_greedy and the handle's run both pass through BEFORE any device work: empty prompt, step
// count below one, prompt length or prompt+steps sum past int, a token outside the vocabulary, a declared cap
// out of range (sign, ceiling, never-shortens-the-window), and the rule that the LAST step's read fits this
// run's bound - each refused by name at this one site. Exported so g9-cptest pins the published admit/refuse
// pairs (r7: a 4088-token prompt with 8 steps at cap 4096; 4089 with 8 refuses) through THIS decision itself.
void muse_check_prompt(const MuseConfig & c, const std::vector<int32_t> & prompt, int max_steps, int seq_cap);

} // namespace g9
