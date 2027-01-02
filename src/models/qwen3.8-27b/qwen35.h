// Qwen3.8 (arch qwen35) forward pass, plain (unfused) decode graph: one token at a time per sequence. Also arch qwen35moe
// (QwenConfig::moe): the same blocks with layer_moe as the FFN.
// Blocks (attention, gated delta net, MLP, MTP) are separate functions so a new release can reuse what matches.
#pragma once
#include <atomic>
#include <functional>
#include <thread>
#include <memory>
#include <initializer_list>
#include <string>
#include <utility>
#include <set>
#include <map>
#include <tuple>
#include <vector>
#include "config.h"
#include "dgraph.h"
#include "gguf_file.h"
#include "ple_io.h"
#include "model.h"
#include "ckpt.h"
#include "draft_tail.h"
#include "draft_short.h"
#include "verify_batch.h"

namespace g9 {

namespace clef { struct Record; }
class DFlash2;
struct DflState;

struct QwenOptions {
    int fit_draft_vocab = 0;  // zero includes adaptive vocabularies
    int replicas = 1, fit_checkpoints = 0;  // server layout for automatic kernel admission
    int n_ctx = 4096;
    bool load_mtp = true;
    std::string mtp_path;   // a GGUF holding blk.<n_layer> (nextn), for files without one
    std::string dflash_path;   // Qwen4 on one card or the row split: a DFlash2 drafter GGUF (dflash2.h)
    bool kv_q8 = false;     // q8_0 KV cache (272-byte rows; G9_KV=q8_0 also turns it on)
    int kv_type = 0;        // 0: f16, 1: q8_0, 2: tq4 (136-byte rotated 4-bit rows; G9_KV=tq4 also turns it on)
    bool kv_host = false;   // qwen4exp: K / V in pinned host RAM, a VRAM cache of the selected blocks (G9_KV_HOST=1 also)
    int prefill_chunk = 1024;  // batched GEMM prefill: tokens a chunk, halved until it fits in memory (0: off; G9_PCHUNK sets it exactly)
    int n_slots = 1;        // independent sequences, each with its own KV cache, GDN / conv state and MTP h (use_slot)
    const class Qwen35 * share = nullptr;   // another Qwen35 of the same file on the same card: its weights, no second copy
    bool reader = false;    // with share: prefills slots lent to it (lend); no KV cache or host rows of its own
    std::string ple_path;   // qwen4exp: the GGUF holding per_layer_token_embd (default: G9_PLE, else the model's split siblings)
};

class Gemm;
struct LowRankMul;

bool qwen35_is_mat(const TensorInfo & t, bool qwen4);   // the tensors Qwen35 uploads as matrices (Weights::load is_mat)
// The types Qwen35 routes through the fp16 dequant prefill: its fused wide-batch group, its wide-batch single matrix,
// and the load-time kernel check that refuses a matrix with no prefill route. Narrower than gemm.h dq_supported by
// Q2_0: that dequantiser exists, but the route it would take has not been compared with the matvec-chunk path it
// replaces (BL-114). Until that comparison exists every Qwen file keeps the numbers, timings and load-time refusals it
// has today. Q2_0 experts, output.weight / token_embd.weight and the raw GDN rows do not come here at all: they are
// exempt in matrix_kernel_gap before the route is asked, and mv() never sees them as prefill matrices.
bool qwen35_prefill_route(ggml_type t);
struct TsGroup;
struct TsComm;

class Qwen35 {
public:
    static double table_ms();   // Qwen4: host time spent in the n-gram table so far (all instances)
    Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o);
    ~Qwen35();

    const QwenConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    // RoPE position of KV row i is i + pos_off() for text. An image of n embedding rows on an nx x ny grid advances
    // the position by max(nx, ny), not n (llama.cpp mtmd M-RoPE), so pos_off() <= 0 after images. Per slot.
    int pos_off() const { return pos_off_; }
    void set_pos_off(int o);

    // Captures normalized rows in order. Scoped to one model and one request.
    void clef_rows(const clef::Record & record, float * device_rows);
    void reset();                                   // empty sequence: zero GDN/conv state, KV length 0 (the current slot)
    // slots (QwenOptions::n_slots): every call below works on the current slot's sequence. Switching is O(1) (the
    // state buffers swap) and stream-ordered; not between a forward_n and its commit.
    int n_slots() const { return (int) park_.size(); }
    int slot() const { return slot_; }
    void use_slot(int s);
    // one decode step for B (1..BMAX) different slots: token toks[b] of slot slots[b]. The matvecs run B columns at
    // once; the GDN and attention steps run per column on that slot's state. Returns device logits, row b for slot
    // slots[b]. Per column the arithmetic is decode()'s (the multi-column matvecs are bit-identical per column).
    static constexpr int BMAX = 8;
    const float * decode_batch(const int * slots, const int32_t * toks, int B);
    // groups of slots in flight (layer split: the far card runs one group's next step while the home card finishes
    // the other's; as many groups as cards, split_cards()). begin queues group g's step (g 0 .. GMAX - 1; B 1..BMAX slots, decode() for B = 1, else decode_batch()) and
    // its top K (1..64, B K <= 512) into g's own logits and host buffers; end waits for it: ids / vals [B][K], returns
    // its logits rows (valid until g's next begin). The same arithmetic as decode_batch() a column. Nothing else may run
    // on the model between a begin and its end except the other groups' begin / end.
    static constexpr int GMAX = 4;
    void decode_batch_begin(int g, const int * slots, const int32_t * toks, int B, int K);
    const float * decode_batch_end(int g, int32_t * ids, float * vals);
    // one decode step; token >= 0 looks up the embedding, else embd (n_embd floats, host) is the input row.
    // pos4: M-RoPE (t, h, w, e) position; nullptr = text (all four = n_past). Returns device logits.
    const float * decode(int token, const float * embd = nullptr, const int * pos4 = nullptr);
    void logits_to_host(float * out) const;         // n_vocab floats, synchronous
    void row_to_host(const float * row, float * out) const;   // a logits row of decode / forward_n / mtp (n_vocab floats), synchronous
    // the K (1..64) largest logits, ids and values, largest first (equal values: lower id first), synchronous
    void topk_to_host(int K, int32_t * ids, float * vals);
    hipStream_t stream() const { return st_; }
    // layer split (G9_SPLIT=far,home:K): layers [0, K) on card far, the rest and the head on card home; 0: one card.
    // Three and four cards (G9_SPLIT=a,b,c[,d]:K1,K2[,K3]): the first cut
    int split() const { return split_; }
    int split_cards() const { return split_ ? nst_ : 0; }   // the cards of the layer split (0: none)
    // two-card tensor split (G9_TSPLIT=a,b; tsplit.inc): this object is card a's half and drives card b's. 0 / 1 rank
    bool tsplit() const { return ts_ != nullptr; }
    bool rsplit() const { return rs_; }
    // G9_TSPLIT_CANCEL (default 1): on the tensor split a prompt's read meets yield_fn between two chunks, as on the row split
    static bool ts_cancel() { static const bool v = !getenv("G9_TSPLIT_CANCEL") || atoi(getenv("G9_TSPLIT_CANCEL")) != 0; return v; }

    // ---- multi-token forward (MTP verify, chunked prefill) and the MTP head (ruby)
    static constexpr int NMAX = 8;                  // tokens a forward_n (MTP draft depth <= 4, DFlash2 7 drafts)
    static constexpr int VMAX = 6;                  // columns a verify_batch (2 slots x 3); the saved GDN rows hold this many
    // feed n (1..NMAX) tokens at positions n_past .. n_past + n - 1 WITHOUT committing the recurrent state: logits
    // of every token (logits_n(i), device), the output-normed hidden of every token (h_n(i), device); KV rows are
    // written for all n. Per token the arithmetic is decode()'s, so the logits match decode() bit for bit.
    bool enable_verify_batch();
    // A cohort uses one vocabulary and one output projection. Packed logits
    // are transient until the next proposal or target call.
    const float *project_drafts(float *hidden, int count);
    void forward_verify(const VerifyBatch & batch);
    void commit_verify(const int * keep);
    void discard_verify() { verify_pending_ = {}; last_n_ = 0; }
    void forward_n(const int32_t * toks, int n);
    // nxt: the token that follows them, if the reply goes on (spec_far below: a right guess keeps the far card's work)
    void commit(int a, int nxt = -1);                             // keep the first a tokens of the last forward_n (GDN / conv, n_past)
    const float * logits_n(int i) const { return logits_.as<float>() + (size_t) i * c_.n_vocab; }
    const float * h_n(int i) const { return hbuf_.as<float>() + (size_t) i * h_width(); }
    int h_width() const { return c_.qwen4 ? c_.hcw() : c_.n_embd; }   // floats an MTP h row (qwen4exp: the hc-wide residual)
    bool has_mtp() const { return mtp_on_; }
    std::vector<StateRegion> state_regions();       // recurrent state + the pending MTP h (CheckpointStore)
    // chat resume (g9-server): the current slot's per-row buffers for rows [0, n), each a prefix of its buffer: K and V of
    // every attention layer (the MTP head's too) and, qwen4, the indexer's raw keys and the pooled keys of complete
    // blocks. Empty when they are not plain prefixes of device buffers: host KV or a tensor split (a layer split: each
    // region names its card's stream).
    std::vector<StateRegion> seq_regions(int n);
    // chat resume: rows [0, n) were just restored through seq_regions(n) and are text (RoPE position = row). A slot that
    // has read an image takes the position of a pool's first row from its table: those of the pools that begin in the
    // restored rows are the slot's previous conversation's until they are written again here.
    void seq_restored(int n);
    void prepare_checkpoint();
    // the next prefill() calls also write the state after pos tokens (state_regions()' bytes, in order) to dst, without reading the
    // prompt in other chunks: the same bits as without it. pos lies inside the range they read. Dense Qwen on one card (can_capture).
    bool can_capture() const;
    // the next prefill() ends its chunks at multiples of pchunk() instead of cutting its range into equal ones. A read that starts on
    // such a multiple, after a read cut the same way, then gives the bits of one read from the start.
    void grid_next() { grid_ = true; }
    void capture_state(int pos, void * dst, bool host) { cap_pos_ = pos; cap_dst_ = (uint8_t *) dst; cap_host_ = host; cap_done_ = false; }
    bool capture_end() { cap_dst_ = nullptr; return cap_done_; }   // whether it was written (queued on the stream)
    int prefill_min() const { return pf_min_; }                    // shorter ranges run as decode steps do: cutting one changes nothing
    void restore_checkpoint_prefix(const int32_t * tokens, int n);
    void set_n_past(int n);   // host KV: rows past n come from the ring again
    void bench_depth(int n);                        // bench only: n zero KV rows before the prompt (attention cost of depth n)   // after restoring a checkpoint taken at n tokens
    // the MTP head on n (1..NMAX) pairs (h rows on the device, n_embd apart; tokens) at MTP positions pos0 ..
    // pos0 + n - 1 (its own KV cache). Leaves the last pair's shared-head-normed hidden in mtp_h(); returns the
    // last pair's device logits (nullptr unless want_logits).
    const float * mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd = nullptr);   // embd (host): input rows instead of toks
    // the MTP head catches up on n pairs nobody drafts from: its K / V and index rows only, no attention, FFN or mtp_h()
    // (G9_MTP_FILL=0: the whole layer, as mtp(..., false))
    void mtp_fill(const float * h, const int32_t * toks, int n, int pos0, const float * embd = nullptr);
    const float * mtp_h() const { return mtph_.as<float>(); }
    // ---- the DFlash2 drafter (Qwen4, one card; dflash2.h): its context rows follow every commit by themselves
    bool has_dflash() const { return dfl_ != nullptr; }
    bool dfl_ready(int s);                 // slot s has context rows up to its n_past
    // 7 drafts and the drafter's confidence in each ([Z][7]) after the last token of each of Z (1..4) slots (not yet fed to
    // the model); nv > 0: only ids below nv. Synchronous. Like mtp(): not between a forward_n and its commit
    void dfl_draft(const int * slots, const int32_t * last, int Z, int32_t * out, float * conf, int nv);
    hipEvent_t prof_lm = nullptr;                   // G9_MTP_PROF (g9-gen): recorded before the lm_head of forward_n / mtp
    int mtp_vocab = 0;                              // > 0: the draft lm_head scores only ids 0 .. mtp_vocab - 1 (BPE merge order)
    int mtp_nlog() const { return mtp_nlog_; }      // logits the last mtp() call wrote (n_vocab, or the reduced count)
    // a reduced head's logits past the cut are the special tokens' (draft_tail.h): id t's place in the row, -1: not scored.
    // topk_rows gives ids; gather_rows takes places
    int mtp_index(int32_t t) const { return dtail_.index(t, mtp_nlog_); }
    // G9_DRAFT_SHORTLIST: false, the next draft heads score every row (a caller that reads more than topk_rows' ids and values)
    bool mtp_short = true;
    const float * draft_head(const DevMat & Wo, const float * x);   // the MTP lm_head (reduced vocab: mtp_vocab)
    float * hpend() { return hpend_.as<float>(); }  // a device row for the caller's pending h (zeroed by reset)
    float * hcat() { return hcat_.as<float>(); }    // NMAX device rows for the caller to assemble pairs in
    // the K largest of each of nrows device rows (stride floats apart), nrows * K <= 512; ids / vals [row][K]
    void topk_rows(const float * src, int64_t stride, int nrows, int K, int32_t * ids, float * vals, int nv = 0);   // nv: logits a row (0: n_vocab)
    // the logits ids[0 .. n) of the same rows, [row][n], queued: read them after the next topk_rows, which synchronises, and
    // before the next gather_rows. null: not here (row split, more than GATHER ids)
    static constexpr int GATHER = 2048;
    const float * gather_rows(const float * src, int64_t stride, int nrows, const int32_t * ids, int n);

    // ---- batched prefill (ruby): n tokens at n_past .. n_past + n - 1, committed, in chunks of pchunk() tokens
    // (GEMM matmuls). mtp_pairs: also run the MTP head over the (h_{j-1}, x_j) pairs (its KV cache) and leave the
    // last h in hpend(). all_logits (host, n x n_vocab floats, optional): every token's logits. Returns the last
    // token's device logits.
    int pchunk() const { return pm_; }
    // g9-server's slots: prefill() calls yield_fn while it runs, so the other slots' decode steps go in between and the
    // prefill's chunks (its arithmetic) stay as they are. yield_fn(false): before a chunk (not the first); any call is
    // allowed, another slot's prefill too. yield_fn(true): between two layers of a chunk, only when yield_want() is true
    // (one card, no image rows): decode / decode_batch / forward_n + commit / mtp of at most NMAX pairs on other slots,
    // no prefill. It must leave this prefill's slot current. Not called with a tensor split; a row split calls only
    // yield_fn(false) (both cards wait at the chunk boundary meanwhile). On a layer split with
    // hop_yield set, yield_fn(true) comes once a chunk instead: at the cards' hand-off, on the home card, after the hop.
    std::function<void(bool)> yield_fn;
    std::function<bool()> yield_want;
    std::function<void()> chunk_done;      // prefill(): after each chunk, n_past() moved on
    const float * h_dec(int b) const { return (c_.qwen4 ? hbuf_ : xn_).as<float>() + (size_t) b * h_width(); }   // after decode / decode_batch, before any other call: column b's MTP h row
    const float * h_pipe(int g, int b) const { return gh_[g].as<float>() + (size_t) b * h_width(); }   // the same for group g's last step, until its next begin
    int rows_to_flush() const;             // host KV: tokens until commit / decode copies ring rows to the host (INT_MAX without)
    // ---- a second instance that reads prompts while this one decodes (one card; the reader: QwenOptions share + reader).
    // lend: slot s's state (not the current slot) moves into r, whose calls then work on it; take_back returns it. Both
    // streams must be idle for it. Until take_back nothing here may touch slot s.
    void lend(int s, Qwen35 & r);
    void take_back(int s, Qwen35 & r);
    size_t reader_bytes() const { return scratch_b_ + ((size_t) 128 << 20); }   // what a reader allocates (measured, Qwen4 after full chunks: 1.25 GB, scratch_b_ 1.1 to 1.2)
    void set_cus(int n);                   // the stream runs on the card's first n CUs (0: all); waits for the old stream
    void ple_prefetch_tok(int32_t tok);    // async NVMe O_DIRECT hint for the next step's first token (overlaps MTP draft)
    bool hop_yield = false;                // layer split (g9-server G9_SPLIT_HOP): the in-chunk yield at the hand-off (pf_yield)
    bool card_shared = false;              // another stream runs kernels: no kernel that needs all its blocks resident at once
    // MTP verify for S slots in one pass (qwen4, one card): C tokens a slot (toks [S][C]), S * C <= VMAX columns. Column
    // g C + i is slots[g]'s token i: logits_n() / h_n() of it are forward_n's. Then one commit_col a slot (a of its C
    // tokens), in any order, before any other step.
    bool can_verify_batch(int S, int C) const;
    void verify_batch(const int * slots, int S, const int32_t * toks, int C);
    void commit_col(int s, int col, int a);
    // the same check on a layer split, two groups of slots in flight (G9_PIPE_MTP; qwen4_pipe_verify.inc, the order of the calls in
    // core/pipe_groups.h): pipe_far queues the far card's layers for S slots of C tokens (S * C <= BMAX), pipe_home the rest;
    // logits_n(), h_n() and commit_col() are that group's until the other's pipe_home. Meanwhile only the other group's calls
    // and mtp() for slots that are not in flight. enable: once, false when the model or the layout has none (or no room)
    bool enable_pipe_verify();
    void pipe_far(int g, const int * slots, int S, const int32_t * toks, int C);
    void pipe_home(int g);
    void pipe_drop();                      // after an error: waits for both cards and forgets the passes
    void drop_n();                                                     // after an error between forward_n and commit: forget the forward_n, on both cards
    const float * prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits = nullptr);
    // an image: n = nx * ny embedding rows (host, n_embd floats each, row-major over the grid) at KV rows n_past ..
    // n_past + n - 1, M-RoPE positions (p, p + row, p + col, 0) with p = n_past + pos_off; then pos_off += max(nx, ny)
    // - n. mtp_pairs: the MTP head gets the image rows as its embedding input. Committed. Returns the last row's
    // device logits.
    const float * prefill_embd(const float * embd, int nx, int ny, bool mtp_pairs);

private:
    // ---- tensor split. ts_ (rank 0 only) holds the other rank; comm_ is set on both
    struct TsRankArg { TsComm * comm; int rank, dev; bool rs; };
    Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o, const TsRankArg * peer_of);
    std::unique_ptr<TsGroup> ts_;
    TsGroup * ts_home_ = nullptr;          // rank 1: rank 0's group (its worker thread runs rank 1's calls; pf_yield)
    bool pf_hand_ = false;                 // row split: the running fanned prefill meets rank 0's yield_fn between chunks (pf_yield)
    TsComm * comm_ = nullptr;
    int ts_rank_ = 0, ts_dev_ = 0;
    std::shared_ptr<struct PartProf> parts_;   // G9_PARTS=1 (measurement only): where a Qwen4 pass's time goes, both cards of a row split too
    void part(int kind, bool end = false);
    DevBuf rsj_;                           // row split: both cards' head outputs, joined
    void out_gdn(int il, int nt);          // ssm_out on the GDN heads' q8_1 output (q8b_) -> t_
    void out_gdn_f(int il, int nt);        // the same from fp32 (gn_)
    bool rs_gdn(int il, float * zp);       // rs_gdn.inc: GDN decode head, column-split, exchange inside (G9_RS_GDN)
    bool rs_gdn_ver(int il, int nt, const float * qs, const float * ks, const float * vs, const float * gs, const float * zp, int64_t zst);   // its verify (forward_n) part
    bool rs_gdn_ver2(int il, int nt, const float * qkvs, int64_t qst, float * ks, float * vs, float * gs, const float * zp, int64_t zst);   // the verify with pre folded in
    bool rs_gdn_commit(const DevBuf & cl, int nr, int a);   // rs_gdn.inc: commit's k_gdn_commit, loads up front
    DevBuf rsg_;                           // its counters and step outputs
    bool rs_out_i8(const std::string & name, const float * x, int kd, int nt, float * out = nullptr);   // out null: t_
    void ffn_dense_rs(int il, int nt, const char * gate, const char * up, const char * down, float * out);   // rsplit27.inc
    const float * rs_draft_head(const float * x);
    void out_attn(int il, int nt);         // attn_output on ao_ -> t_
    bool rs_out(int il, int nt, bool gdn);   // rs_out.inc (G9_RS_OUT): the output matrix cut across the row split's cards
    bool rs_ = false;                      // row split (G9_RSPLIT; qwen4_rsplit.inc): block outputs are whole on both cards
    DevBuf rs_bar_;                        // its kernels' grid barrier counter, and the next arrival round
    unsigned rs_gen_ = 0;
    bool q4_moe_rs(int il, int nt);
    // row split: the lm head's rows are cut too; each card has its half of every logits row, at its place in the row
    // the head's rows are dealt out in runs of RS_RUN (so the draft's first mtp_vocab ids are halved too): rank r's j-th logit is
    // id rs_id(r, j); in a logits row it sits at r V / 2 + j
public:
    static constexpr int RS_RUN = 256;
private:
    static int rs_id(int r, int j) { return j / RS_RUN * (2 * RS_RUN) + r * RS_RUN + j % RS_RUN; }
    static void rs_merge(const float * va, const float * vb, int nrows, int K, int32_t * ids, float * vals);
    void dfl_top(const int * slots, const int32_t * last, int Z, int nv);   // dfl_draft up to the blocks' top-K tables in dtk_
    void rs_lm(const float * x, float * out, int nt, int64_t ids = 0);   // ids: only the first ids of them
    void rs_row(bool mtp, int64_t off, float * out) const;     // this card's half of a row -> its places in out
    bool q4_attn_cols(int il, int nt, int pbase, bool r8);     // forward_n's dense attention, all columns in one launch
    bool ts_fan() const;                   // a public call to run on both ranks
    template <class F> auto ts_run(F f);   // f(rank 1) on the worker thread, f(*this) here
    void ts_sum(float * x, size_t n);      // the two ranks' partial block outputs, added (no-op without tensor split)
    const float * ts_h(const float * h, size_t n);   // the MTP head's input: rank 0's rows, on both ranks
    void rs_mtp_tag(const float * h);                // rs_mtp.inc (G9_RS_MTP): the MTP head on the row split
    const float * rs_mtp_h(const float * h, size_t n);
    bool rs_mtp_moe(int il) const;
    DevBuf ts_hin_;

    std::unique_ptr<DFlash2> dfl_;
    std::unique_ptr<DflState> dst_;        // the current slot's drafter context
    DevBuf dtap_, dlog_;                   // the last pass's tap rows; draft logits
    float * dtk_ = nullptr;                // pinned: top-16 of the 7 draft rows of 4 blocks
    std::vector<float> dmask_;
    void dfl_init(const DFlash2 * share);
    void dfl_tap(int il, int nt);
    void dfl_feed(int row, int n, int pos);   // tap rows row .. of the last pass: the current slot's tokens at pos ..

    void pf_yield(bool in_chunk, bool at_hop = false);   // prefill(): yield_fn, with the chunk's live rows set aside
    DevBuf yb_[5];                         // the rows the other slots' steps use meanwhile
    // Unlike the single-token batched head, tentative rows may be rejected.
    struct VerifyBank { DevBuf gates, qkv, table; };
    std::vector<VerifyBank> verify_banks_;
    VerifyBatch verify_pending_;
    bool q4_project_qkvz(const DevMat *w, int rows);
    void layer_gdn(int il);
    void layer_gdn_n(int il, int nt, const int * slots = nullptr, int C = 0, const float *projected = nullptr);   // slots: nt / C of them, C columns each              // forward_n: no state write, saves k / v / gates for commit
    void layer_gdn_pf(int il, int nt);             // prefill: the chunk's tokens, state committed
    void layer_attn(int il, const int pos4[4], int nt, int pbase);
    void layer_ffn(int il, int nt = 1);
    // SwiGLU on xn_ (nt rows) into out: the dense FFN (ffn_gate / up / down) or qwen35moe's shared expert (*_shexp)
    void ffn_dense(int il, int nt, const char * gate, const char * up, const char * down, float * out);
    void layer_moe(int il, int nt);                // qwen35moe FFN into t_: routed experts + the gated shared expert
    void layer_gdn_b(int il, const int * slots, int B);                     // decode_batch: per-slot GDN state
    void layer_attn_b(int il, const int * slots, int B);                    // decode_batch: per-slot KV cache
    std::vector<DevBuf> & st_kv(int s, bool v) { return s == slot_ ? (v ? kv_v_ : kv_k_) : (v ? park_[s].kv_v : park_[s].kv_k); }
    std::vector<DevBuf> & st_ssm(int s) { return s == slot_ ? ssm_ : park_[s].ssm; }
    std::vector<DevBuf> & st_conv(int s) { return s == slot_ ? conv_ : park_[s].conv; }
    int & st_np(int s) { return s == slot_ ? n_past_ : park_[s].n_past; }
    int & st_po(int s) { return s == slot_ ? pos_off_ : park_[s].pos_off; }
    int mv_cols_ = NMAX;                   // matvec (not GEMM) up to this many columns (decode_batch: BMAX)
    void mv(const std::string & name, const float * x, int64_t K, float * out, int nt = 1);   // quantise x (if needed) + matvec
    // several matrices on the same x; a prefill chunk runs them as one GEMM (G9_GEMM_NOFUSE=1: separately)
    void mvm(std::initializer_list<std::pair<std::string, float *>> mo, const float * x, int64_t K, int nt);
    void mvq(const DevMat & W, float * out);
    // a LoRA beside the weights (GGUFFile::low_rank, adapter.h): mv and mvm add s B (A x) to a matrix that has one
    struct LoraMat { DevBuf A, B; int K = 0, N = 0, r = 0; float s = 1; };
    std::map<std::string, std::vector<std::shared_ptr<const LoraMat>>> lora_;
    size_t lora_passes_ = 0;
    DevBuf lora_ax_[4];                    // A x of one step, a card (layer split: side_)
    void lora_load(const std::function<TensorSlice(const TensorInfo &)> & cut, const std::function<int(const TensorInfo &)> & dev);   // dev: the card a tensor's layer is on (-1: this one)
    bool lora_mul(std::initializer_list<std::pair<std::string, float *>> mo, int64_t K, LowRankMul & m, size_t pass = 0) const;   // false: none in this pass
    void lora_add(std::initializer_list<std::pair<std::string, float *>> mo, const float * x, int64_t K, int nt);
    void mv0(const std::string & name, const float * x, int64_t K, float * out, int nt);   // mv without it
    int mv_split(const std::string & name, const float * x, int64_t K, float * out);   // split-K partials; returns their count
    void norm_q8(const float * add, const float * w, int nt = 1);                              // x += add; xn = rms(x) * w (+ q8)                                       // matvec on the current q8 buffer

    const DevMat & M(const std::string & n) const;     // trunk weights, else the drafter file's
    const float * Vv(const std::string & n) const;

    const GGUFFile & f_;
    std::unique_ptr<GGUFFile> mf_;         // drafter file (QwenOptions::mtp_path)
    Weights mw_;
    QwenConfig c_;
    QwenOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    float * clef_dst_ = nullptr;
    int clef_left_ = 0;
    void clef_append(int n);
    hipStream_t st_ = nullptr;
    int n_past_ = 0;
    int pos_off_ = 0;                      // RoPE position - KV row (images)
    const int * img_pos_ = nullptr;        // device, 4 ints a token: per-token M-RoPE positions of the current chunk (prefill_embd)
    DevBuf posb_;                          // img_pos_ storage
    void set_img_pos(const void * host, size_t bytes);   // upload a chunk's positions (both cards on a layer split)

    // per layer state
    std::vector<DevBuf> kv_k_, kv_v_;      // f16 [n_ctx][n_head_kv][head_dim], attention layers
    std::vector<DevBuf> ssm_, conv_;       // fp32 [v_heads][128][128], [conv_dim][kernel-1], recurrent layers
    // scratch
    DevBuf xres_[2];                       // residual stream, ping-pong (the fused add+norm writes the other one)
    int cur_ = 0;
    DevBuf xn_, q8_, t_, qkv_, z_, beta_, alpha_, co_, g_, b_, go_, gn_, qg_, kk_, vv_, q_, gate_, ao_, fg_, fu_, fh_, logits_, scores_;
    std::vector<float> hrow_;
    // decode_batch_begin / _end: per group its logits rows, pinned top-K (512 values, 512 ids) and input rows, its event
    DevBuf glog_[GMAX], gh_[GMAX];         // gh_: its MTP h rows
    float * gtk_[GMAX] = {}, * gin_[GMAX] = {};
    hipEvent_t gev_[GMAX] = {};
    int gB_[GMAX] = {}, gK_[GMAX] = {}, gq_ = -1;   // gq_: the group being queued (its input rows go through gin_)
    const float * up_rows(const float * rows, int n);   // rows for an upload: gin_[gq_] (pinned) while a group is queued
    void topk_enqueue(const float * src, int64_t stride, int nrows, int K, float * host, int nv = 0);
    // the MTP head's input rows (host) into mtpe_: more than NMAX (a prefill chunk's pairs) through a ring of pinned buffers
    // (two; a layer split over three or four cards: one a card, as many chunks are in flight), each reused once its last upload is done. A pageable copy of MBs holds the host until the stream gets there, and on
    // a layer split the far card would wait for its next chunk meanwhile.
    void mtp_upload(const float * rows, int n);
    float * mpin_[4] = {};
    hipEvent_t mpev_[4] = {};
    int mpi_ = 0, mpd_ = 2;                // mpd_: the ring's depth
    // G9_PF_PIPE=1 (off by default): the prefill chunk's embed rows go through the same kind of pinned ring, so the one
    // host-blocking copy left between two chunks (hrow_ is pageable) is enqueued and left to the stream instead: the far
    // card's next chunk then queues while the home card still runs the last one (the hop's event pair already orders
    // everything else; see pf_embed_slot).
    float * pf_embed_slot();               // the ring slot for this chunk's embed rows (hrow_ if the ring is off)
    float * epin_[4] = {};
    hipEvent_t epev_[4] = {};
    int epi_ = 0, epd_ = 2;                // epd_: the ring's depth, as mpd_
    int pin_ring(float ** pin, hipEvent_t * ev, size_t bytes);   // fills a ring of pinned buffers and events; its depth, 0: no memory
    DevBuf q8b_;                           // a second q8_1 buffer (fused kernels write it while q8_ is still read)
    DevBuf tkv_, tki_;                     // top-K: per-block candidates (topk_to_host)
    float * tk_mapped_ = nullptr;          // device alias of tk_host_ for small synchronous results
    float * tk_host_ = nullptr;            // pinned: K values then K ids
    float * ga_mapped_ = nullptr, * ga_host_ = nullptr;   // gather_rows: GATHER ids, then NMAX rows of values
    DevBuf attn_part_;                     // split-K attention partials (k_attn_split)
    bool attn_old_ = false;                // G9_ATTN_OLD=1: the one-block-a-head kernel
    bool kvq8_ = false;                    // q8_0 KV rows (QwenOptions::kv_q8)
    int kv_type_ = 0;                      // 0: f16, 1: q8_0, 2: tq4
    int64_t kv_rb_ = 0;                    // bytes a (position, kv head) KV row
    DevBuf gpf_;   // GDN prefill scratch
    DevBuf hbuf_, gsv_, qkvs_, cl_, mtpe_, cat_, mtph_, mtplog_, hpend_, hcat_;   // forward_n / commit / MTP
    DevBuf r19_jmajor_;   // private Qwen4 draft prefix, allocated only on demand
    const uint8_t * r19_source_ = nullptr;
    int mtp_nlog_ = 0;
    std::vector<int> spg_;                 // the lm head's 64-row groups with special tokens
    DraftTail dtail_;                      // the last draft head's rows past its cut (n 0: none)
    bool draft_special(const DevMat & Wo, int64_t cut, DevMat & Ws);
    static bool draft_special_on() { static const bool on = !getenv("G9_DRAFT_SPECIAL") || atoi(getenv("G9_DRAFT_SPECIAL")) != 0; return on; }
    DraftShort ds_;                        // G9_DRAFT_SHORTLIST=1: the lm head's signs (tab.p null: off)
    const uint8_t * ds_w_ = nullptr;       // the matrix they are of
    int ds_n_ = 0;                         // the last draft head was a shortlist of this many rows (ids in ds_.ids); 0: not
    void ds_init();
    bool ds_head(const DevMat & Wo, const float * x);
    size_t gsv_per_ = 0, qkvs_per_ = 0;
    int64_t qst_ = 0;                      // floats between forward_n's saved qkv rows (k_gdn_commit); 0: conv_dim
    int n_recr_ = 0, last_n_ = 0;
    bool mtp_on_ = false;
    bool fuse_ = true;                     // fused small-op kernels (G9_NO_FUSE=1: the separate kernels, for A/B)
    const float * q8_src_ = nullptr;       // what q8_ currently holds (to reuse a quantisation)
    int pm_ = 0;                           // prefill chunk (0: no GEMM prefill)
    int pf_min_ = 26;                      // prefill() below this many tokens: forward_n chunks (G9_PF_MIN)
    std::unique_ptr<Gemm> gemm_;
    // qwen35moe scratch: router logits [NB][n_expert]; ids [NB][K], weights [NB][K], shared gate [NB] (msel_); expert rows
    // (decode / forward_n: the (token, slot) pairs z = t K + k; a prefill chunk: rows grouped by expert, padded to 8):
    // q8_1 input (myq_), gate / up out, h (q8_1), down out; the shared expert's out; the row tables (prefill)
    DevBuf mlog_, msel_, myq_, mg_, mu_, mhq_, mdn_, msh_, mrow_;
    std::vector<int> mids_h_, mrow_h_;
    int mrows_max_ = 0, mnb_ = 0;
    bool moe_check_ = false;               // G9_MOE_CHECK=1 (debug): grouped expert matvecs vs one mv_q8 an expert, first decode step
    std::set<int> moe_checked_;            // the layers G9_MOE_CHECK has checked
    struct SlotState {                     // a parked slot's sequence state (the current slot's lives in the members)
        std::vector<DevBuf> kv_k, kv_v, ssm, conv;
        DevBuf hpend, cl, alt_cl[3];       // alt_cl: layer split, the far cards' commit tables
        int n_past = 0, pos_off = 0;
        // qwen4: the PLE conv history (+ its half) and token history, the QSA indexer cache, the image pool positions
        DevBuf pconv, pool_pos, pool_pos_alt[4];
        int pcp = 0;
        std::vector<int32_t> ptok;
        std::vector<DevBuf> ik, ip;
        // qwen4 host KV: the pinned host rows and their device views, the VRAM block cache tables, rows already on the host
        std::vector<uint8_t *> hk, hv, hik, hkd, hvd;
        std::vector<DevBuf> kmap, krev, kstamp;
        int hc = 0;
        std::unique_ptr<DflState> dst;
        SlotState(); SlotState(SlotState &&) noexcept; ~SlotState();   // DflState is complete in qwen35.hip only
    };
    std::vector<SlotState> park_;          // n_slots entries; park_[slot_] is empty while slot_ is current
    int slot_ = 0;
    void swap_state(SlotState & S);        // the current sequence's state <-> S
    size_t scratch_b_ = 0;
    std::vector<std::pair<int, hipStream_t>> cu_st_;   // set_cus: a stream a CU count
    int cus_ = 0;
    int build_commit_table(const std::vector<DevBuf> & ssm, const std::vector<DevBuf> & conv, DevBuf & cl, int lo = 0, int hi = 1 << 30);
    int nr_home_ = 0;                      // recurrent layers in cl_ (all of them on one card)

    // ---- layer split over 2 to 4 cards. One object drives all of them: every scratch buffer in reg_ has a copy on each card
    // and go() exchanges them (with the stream and the GEMM) at a cut; weights and per-layer state live on the
    // card that runs the layer. The head card (home, the last one) is the current one between calls, so stream() and every
    // device pointer the callers read are home's. The residual crosses through pinned host memory (G9_SPLIT_P2P=1: one
    // peer copy, off by default), each cut through its own buffer and events.
    int split_ = 0;                        // the first cut (0: one card)
    int nst_ = 1;                          // cards, in layer order: card s runs layers [cut_[s], cut_[s + 1]); the last one is home
    int cut_[5] = {0, 0, 0, 0, 0}, dev_[4] = {-1, -1, -1, -1};
    int side_ = 0;                         // the card whose buffers are swapped in
    Weights wf_[3];                        // the far cards' layers (card s < home)
    std::vector<DevBuf *> reg_;
    std::vector<DevBuf> alt_[4];           // card s's copies of reg_ while another card is current
    hipStream_t alt_st_[4] = {};           // and its stream, GEMM
    std::unique_ptr<Gemm> alt_gemm_[4];
    DevBuf alt_cl_[3];                     // the far cards' commit tables
    int nr_far_[3] = {0, 0, 0};
    float * xfer_[3] = {};                 // pinned: the residual rows of a hop, a cut
    hipEvent_t ev_far_[3] = {}, ev_home_[3] = {};
    bool p2p_[3] = {};                     // G9_SPLIT_P2P, a cut: the hop as one peer copy (hop_src_ holds the sending card's rows)
    const void * hop_src_[3] = {};
    int home() const { return nst_ - 1; }
    int stage(int il) const { int s = 0; while (s < nst_ - 1 && il >= cut_[s + 1]) ++s; return s; }   // the card that runs layer il (the MTP block: home)
    int owner(int il) const { return dev_[stage(il)]; }
    const Weights & wl(int il) const { const int s = stage(il); return s == nst_ - 1 ? w_ : wf_[s]; }   // the weights of layer il's card
    Weights & wl(int il) { const int s = stage(il); return s == nst_ - 1 ? w_ : wf_[s]; }
    void swap_side(int s);                 // the current members <-> card s's place in alt_
    void go_pool(int a, int b) { if (a != b) { std::swap(q4_pool_pos_, q4_pool_pos_alt_[a]); std::swap(q4_pool_pos_, q4_pool_pos_alt_[b]); } }   // q4_pool_pos_ alone from card a's to card b's
    void go(int s);                        // card s becomes current
    void go_far() { go(0); }               // the first layers' card
    // G9_PNXT_A=2: two verifies overlapped on a layer split. While the home card runs its half of verify k, the far
    // card already runs its half of verify k + 1, on the guess that k keeps every draft and is followed by toks[0].
    // The far card's part of the state exists twice (px_): the guess commits k into the other set and runs there, with its
    // own forward_n scratch, so a wrong guess leaves k's state and scratch as they were and commit(a) goes on as usual;
    // a right one swaps the two sets. KV and indexer rows of the guess lie past n_past and are written again, as rejected
    // drafts' are. Between calls the members are always verify k's.
public:
    bool px_start();                                   // the second set (allocated once); false: not applicable here
    void forward_far(const int32_t * toks, int n);     // forward_n's far half, queued; forward_n(the same toks) then runs the rest
    void spec_far(const int32_t * toks, int n);        // after forward_n: the far half of the next verify, on the guess above
    bool far_ready(const int32_t * toks, int n) const { // forward_n(toks, n) has its far half already
        return px_rdy_ && slot_ == px_slot_ && n_past_ == px_pos_ && (int) px_toks_.size() == n && std::equal(toks, toks + n, px_toks_.begin());
    }
private:
    struct PxSide {
        std::vector<DevBuf> ssm, conv;
        DevBuf gsv, qkvs, pn;
        float * pin = nullptr; hipEvent_t pin_ev = nullptr;
        int n_past = 0, pcp = 0;
        std::vector<int32_t> ptok;
    } px_;
    int px_st_ = 0;                                    // 0 not tried, 1 on, -1 no memory for it
    bool px_hold_ = false, px_rdy_ = false, px_pend_ = false, px_pass_ = false;   // px_rdy_: any other pass on the first card clears it (go)
    int px_pos_ = 0, px_slot_ = 0;
    std::vector<int32_t> px_toks_;
    std::map<std::vector<const void *>, DevBuf> px_cl_;   // k_gdn_commit tables by (state read, state written, scratch)
    const DevBuf & px_cl(bool to_other);               // far side active
    void px_flip();                                    // the two sets change places; far side active
    void px_far_pass(const int32_t * toks, int n);
    bool px_odd_ = false;                              // the slot's S / conv are in the second set's buffers
    void px_canon(bool copy);                          // back into its own (checkpoints name those), with their contents or without
    void go_home() { go(nst_ - 1); }
    bool at_cut(int il) const { return side_ + 1 < nst_ && il == cut_[side_ + 1]; }   // layer il is the next card's first: the residual hops
    hipStream_t sst(int s) const { return s == side_ ? st_ : alt_st_[s]; }   // card s's stream
    hipStream_t lst(int il) const { return sst(stage(il)); }   // layer il's card's stream
    hipStream_t rst(int il) const { const int s = stage(il); return s == nst_ - 1 ? nullptr : sst(s); }   // a region of layer il: its far card's stream (home: the caller's)
    int cap_pos_ = -1;             // capture_state
    bool grid_ = false;            // grid_next
    uint8_t * cap_dst_ = nullptr;
    bool cap_host_ = false, cap_done_ = false;
    DevBuf cap_win_;
    size_t cap_off(int il) const;
    void cap_copy(size_t off, const void * src, size_t bytes);
    void cap_gdn(int il, int n, const float * sin);
    void sync_both() { for (int s = 0; s < nst_; ++s) G9_CK(hipStreamSynchronize(sst(s))); }   // every card's stream, whichever is current
    void sync_quiet() { for (int s = 0; s < nst_; ++s) if (sst(s)) (void) hipStreamSynchronize(sst(s)); }   // the same on an error path
    void hop(DevBuf & b, size_t bytes);    // b's first bytes to the next card's b, which becomes current
    void hop_out(DevBuf & b, size_t bytes), hop_in(DevBuf & b, size_t bytes);   // its two halves: this card's copy out, the next card's copy in
    void hop_x(const float * pend, int nt); // qwen35: add the pending FFN output, hop xres_
    void zero_state(std::vector<DevBuf> & v);   // per-layer buffers on their cards (stream-ordered on one card)

    // ---- qwen4exp (QwenConfig::qwen4): qwen4.inc (kernels), qwen4_host.inc (these). DRAFT: one slot, dense QSA (phase 1)
    const float * q4_decode(int token, const float * embd, const int * pos4);
    // decode_batch for qwen4: the trunk on B columns (hc mixers, MoE, matvecs batched); per column on its slot's state:
    // the PLE conv / history, the GDN head, the attention (dense or QSA) and the indexer cache (q4_gdn_b, q4_attn_b)
    const float * q4_decode_batch(const int * slots, const int32_t * toks, int B, int half = 0);
    void q4_gdn_b(int il, const int * slots, int B);
    int vc_ = 1;                           // decode_batch's columns a slot (verify_batch: C, the slot repeated)
    int vc_last_ = 0;
    std::vector<int32_t> vtoks_;
    std::map<std::pair<int, int>, DevBuf> vcl_;   // (slot, first column): its k_gdn_commit table
    void commit_table_col(DevBuf & cl, int col, int lo, int hi);   // that table for the current slot's layers lo .. hi - 1
    // pipe_far / pipe_home: a group's pass (its columns' slots and tokens), group 1's own far rows, the far card's commit tables
    struct PipePass { std::vector<int> cols; std::vector<int32_t> toks; int C = 0, open = 0; bool at_hop = false; };   // open: slots not committed yet
    PipePass pipe_[2];
    bool pipe_on_ = false;
    int pipe_g_ = -1;                      // the group of the last pipe_home
    DevBuf pb_gsv_, pb_qkvs_, pb_pn_;
    std::map<std::tuple<const void *, int, int>, DevBuf> pipe_cl_;   // (the group's saved rows, slot, first column)
    void pipe_bank(int g);
    void pipe_commit_far(int s, int col, int a);
    void q4_attn_b(int il, const int * slots, int B, const int *offsets = nullptr);
    bool q4_attn_dense_b(int il, const int * slots, int B, const int *offsets = nullptr);
    void q4_attn_col(int il, int col);                           // column col's attention on the current slot (decode()'s launches)
    std::vector<int64_t> ple_bat_;                               // decode_batch: per column its n-gram window (ngram - 1 history + the token)
    int ple_B_ = 0;                                              // > 0: ple_gather reads ple_bat_ (B columns), else ple_all_
    void q4_forward_n(const int32_t * toks, int n);
    const float * q4_prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits);
    const float * q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd);
    bool mtp_fill_ = false;   // inside mtp_fill()
    void mtp_fill_rank(const float * h, const int32_t * toks, int n, int pos0, const float * embd);
    void q4_embed(const float * rows, int nt);                   // host embedding rows -> hres_ (hc copies)
    bool q4_body(int nt, const int pos4[4], int pbase, int mode, int part_ = 0, bool run_lm = false); // returns true if lm_head ran inside graph
    DGraphs dg_;                                                 // G9_Q4_GRAPH: captured trunk+lm_head decode/forward_n graphs
    DevBuf d_gpos_;                                              // 4 ints on device [pbase, pos_off, 0, 0] for graph replay
    const int * gpos_dev_ = nullptr;                             // non-null while capturing/running inside a Q4 graph
    int gpos_nch_ = 0;                                           // fixed dense nch while capturing inside a Q4 graph
    int gpos_nbm_ = 0;                                           // fixed QSA block grid while capturing inside a Q4 graph
                                                                 // h -> hbuf_, the final mixer's output -> xn_
    // mixer p ("blk.N.hc_attn_", "output_hc_", ..) on R -> xn_ (+ q8_), hinj_; bo (not null): first R += bo x 2 sigmoid(hinj_)
    // (the previous block's combine, fused into the mixer's norm on the decode path)
    void hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo = nullptr);
    float * q4_stage(int which, int n);   // pinned host rows (which 0: embedding, 1: PLE) for n <= pin_cap_ tokens, else null
    float * pin_ = nullptr;               // 2 pin_cap_ E floats; the last upload from it is pin_ev_ (waited before a refill)
    hipEvent_t pin_ev_ = nullptr;
    int pin_cap_ = 0;
    void hc_post(int nt);                                        // hres_ += t_ x 2 sigmoid(hinj_)
    float * q4_inj();                                            // the hinj_ half with the latest inject
    int hcc_ = 1;                                                // hc mixer columns a block (decode_batch sets it; G9_HC_C)
    int hinj_p_ = 0;                                             // hinj_ ping-pong (fused mixer: reads one half, writes the other)
    bool q4_moe(int il, int nt);                                 // the fused decode MoE (qwen4_host.inc); false: not applicable
    float * q4_qkvz(int il);                                     // GDN decode qkv + z in one matvec; returns z (null: not applicable)
    const DevMat * q4_qkvz_mat(int il);                          // its checks + tune entry: the merged qkv+z matrix, or null
    void ple_prep(const int32_t * toks, int n);                  // host: the n-gram windows (ple_all_); ple_apply gathers
    void ple_gather();                                           // host: hash + gather of ple_all_ -> pemb_ (overlaps layer 0)
    void ple_rows(const int64_t * all, int n, float * dst) const;   // host: the n-gram rows of n tokens (all: NP predecessors first)
    const float * ple_pre_ = nullptr;                            // G9_PLE_PIPE: this chunk's rows, gathered during the chunk before
    struct PleAhead {
        std::thread t;
        std::atomic<int> at{0};
        std::atomic<int> consumed{0};
        std::atomic<bool> stop{false};
        std::vector<int64_t> all;
        std::vector<uint8_t> ring;
        int ring_cap = 0;
        size_t tok_bytes = 0;
        bool direct = false;
        ~PleAhead() { stop = true; if (t.joinable()) t.join(); }
    };
    bool ple_ahead(const int32_t * toks, int n, PleAhead & a);   // prefill: a host thread reads/asks for the whole prompt's rows; false: off
    PleAhead * pla_ = nullptr;                                   // the running prefill call's (calls nest: a prompt read between two chunks of another)
    int pla_need_ = 0;                                           // the pending chunk's end in it: ple_gather waits for that
    int pla_start_ = 0;                                          // the pending chunk's start in it (for direct ring)
    std::shared_ptr<PleDirect> ple_io_;                          // G9_PLE_IO=direct: O_DIRECT + io_uring + shared hot RAM cache
    std::unique_ptr<PleDirect::IoCtx> ple_ctx_;                  // per-instance async io_uring/pread context
    bool ple_inflight_ = false;                                  // submit_rows() issued in ple_prep(), awaited in ple_gather()
    bool ple_hint_inflight_ = false;                             // submit_rows() issued in ple_prefetch_tok(), drained in ple_prep()
    std::vector<int64_t> ple_all_;                               // ngram - 1 history tokens + the ple_n_ pending ones
    int ple_n_ = 0;
    void ple_apply(int nt, const int * slots = nullptr);         // pemb_ -> hres_ (gate, dilated causal conv); slots: decode_batch columns
    void ple_advance(const int32_t * toks, int a);   // host half selector and token history after queuing the device copy
    void ple_commit(const int32_t * toks, int a, int col = 0);   // conv history + token history after a committed tokens (pn_ from column col)
    const float * q4_prefill_image(const float * embd, int nx, int ny, bool mtp_pairs);
    void q4_record_pool_positions(int pbase, int nt);
    DevBuf q4_pool_pos_alt_[4];   // layer split: the other cards' copies (go() swaps them)
    DevBuf q4_pool_pos_;   // position of each QSA pool’s first KV row; allocated on first image
    void qsa_index(int il, int nt, int pbase, bool defer);       // indexer cache: raw + pooled keys (phase 2 groundwork)
    std::unique_ptr<GGUFFile> pf_;                               // the file holding per_layer_token_embd (null: the model file)
    const TensorInfo * pemb_t_ = nullptr;
    DevBuf hres_, hxn_, hli_, hlo2_, hgate_, hinj_;              // hc residual [NB][hc E]; mixer: norms, down_inject out, silu(lo), gate, inject
    DevBuf pemb_, pkey_, pval_, pg_, pn_, pconv_;                // PLE: n-gram rows, key, value, gated value, conv input; conv history (2 halves)
    int pcp_ = 0;                                                // the current pconv_ half
    std::vector<int32_t> ptok_;                                  // the last ngram - 1 committed tokens, oldest first (-1: none)
    std::vector<int32_t> fwd_toks_;                              // the last forward_n's tokens (commit feeds the PLE history)
    std::vector<float> prow_;                                    // host n-gram rows
    std::vector<DevBuf> ik_, ip_;                                // per attention layer: raw [n_ctx][DI], pooled [n_ctx / P][DI] indexer keys (f16)
    DevBuf kidx_;
    bool idx_on_ = false;                                        // G9_QSA_IDX=1: fill the indexer cache (unused until phase 2)
    bool qsa_dense_ = false;                                     // G9_QSA_DENSE=1: dense past the exact range (not upstream's math)
    // QSA selection past the dense-exact range and the host-RAM KV cache (qwen4_qsa.inc)
    bool q4_attn(int il, const int pos4[4], int nt, int pbase, bool r8);  // false for a fully dense pass
    void qsa_init(const QwenOptions & o, size_t NB);
    void qsa_free();
    void qsa_attn_q(int il, int qt0, int a, int n, bool r8 = false);
    void qsa_bench_depth(int n);
    bool kvh_get(int il, int a, int n);
    void kvh_reset();
    size_t kvh_alloc(int n_ctx);           // host rows + cache tables of one slot into hk_ .. kstamp_; returns host bytes
    void kvh_swap(SlotState & S);
    void kvh_flush();
    void kvh_rewind(int n);
    static bool qsa_kv_host_env();
    static bool qsa_host(const QwenConfig & c, const QwenOptions & o);   // host KV asked for, and the context uses it
    static int qsa_half(const QwenOptions & o);
    static int qsa_slots();
    static int qsa_group();
    int qsa_read_group() const;
public:
    static size_t qsa_kv_rows(const QwenConfig & c, const QwenOptions & o);   // rows of an attention layer's K / V buffers
    bool kv_host() const { return kvh_; }
private:
    bool qsa_on_ = false;                                        // selection past the dense-exact range (n_ctx > top_k + P - 1; G9_QSA=0: off)
    bool kvh_ = false;                                           // host KV (G9_KV_HOST=1, QwenOptions::kv_host)
    int qsa_kb_ = 0, qsa_H_ = 0, qsa_W_ = 0, qsa_S_ = 0;         // blocks picked; host KV ring half / ring rows (n_ctx without host KV) / cache slots
    int64_t qsa_ldsc_ = 0;
    int qsa_ldsel_ = 0;
    DevBuf qir_, qiq_, qsc_, qsel_, qpart_, qq8_;                // indexer q (raw, normed + rotated), scores, lists, attention partials, q8_0 Q scratch
    std::vector<uint8_t *> hk_, hv_, hik_, hkd_, hvd_;           // host KV: pinned K / V / raw indexer rows (n_ctx), device views
    std::vector<DevBuf> kmap_, krev_, kstamp_;                   // host KV per layer: block -> slot, slot -> block, slot's last step
    DevBuf kneed_, kst_, kmiss_;
    int * kflag_ = nullptr;                                      // pinned copy of kst_
    int kstep_ = 0, hc_ = 0;                                     // host KV: step counter; rows [0, hc_) are in host RAM
};

} // namespace g9
