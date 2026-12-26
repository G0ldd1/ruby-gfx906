#include "muse_graph.h"
#include "muse_attn_fused.h"
#include "muse_spec.h"
#include "muse_diag.h"

#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "config.h"
#include "device.h"
#include "gemm.h"
#include "gguf_file.h"
#include "model.h"
#include "muse_block.h"
#include "muse_greedy_select.h"   // BL-117/S09: device greedy selection (kernels + the host-side launcher)

namespace g9 {

// This is the reduction Ruby itself uses on this card: float partials combined in a 64-lane wave butterfly and then
// across warps, with rsqrtf for the reciprocal square root. It is NOT the same arithmetic as the pinned CPU reference,
// which accumulates the F32 products in ggml_float (double), forms the mean in double, and uses 1.0f/sqrtf
// (llama.cpp v1.2.0 ggml/src/ggml-cpu/ops.cpp:4288-4296). The two differences - accumulation precision and the
// reciprocal - are separated and measured by the norm oracle, not assumed away here.
template <int BS>
static __device__ __forceinline__ float m_block_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}

// y = x * rsqrt(mean(x^2) + eps), no weight: the unweighted embedding norm the pinned reference applies before block 0
// (llama.cpp v1.2.0 src/models/muse-glimmer.cpp:70, build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)).
// The Muse GGUF stores no embedding-norm weight, so applying one here would be an invented transform.
__global__ void __launch_bounds__(256) k_m_rmsnorm_u(const float * __restrict__ x, float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    const float * xr = x + (int64_t) blockIdx.x * n;
    float * yr = y + (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = m_block_sum<256>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = scale * xr[i];
}

// y = x * rsqrt(mean(x^2) + eps) * w: the norms whose weights the file stores. Muse's are stored already +1-shifted by
// the converter, so the weight is used as it stands and never incremented here.
__global__ void __launch_bounds__(256) k_m_rmsnorm(const float * __restrict__ x, const float * __restrict__ w,
                                                   float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    const float * xr = x + (int64_t) blockIdx.x * n;
    float * yr = y + (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = m_block_sum<256>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = scale * xr[i] * w[i];
}

// y = cap * tanh(x * scale * (1/cap)) - the head's two transforms, in the order the pinned reference applies them:
// ggml_scale(cur, f_logit_scale) at muse-glimmer.cpp:174, then the three-node softcap at :176-180 whose first node is
// ggml_scale(cur, 1.0f / f_final_logit_softcapping). The four float roundings stay separate and no addition appears
// anywhere, so no multiply-add contraction can fold them into fewer roundings than the reference performs. inv_cap is
// the host-side 1.0f/cap, the same expression the reference evaluates, because 1/20 is not exact in binary and
// dividing by 20.0f is not the same arithmetic as multiplying by its rounded reciprocal - nor is it better here.
// The guard mirrors the reference's own test - `if (hparams.f_final_logit_softcapping)` at :177 - which is
// truthiness, not positivity, so a negative cap applies the cap here exactly as it would there. cap == 0 means the
// file configures no cap at all (config.cpp accepts 0.0) and only the scale runs; the stage row
// states which of the two applied, so the arithmetic a comparison assumes is the arithmetic that ran.
__global__ void __launch_bounds__(256) k_m_logit_scale_cap(const float * __restrict__ x, float * __restrict__ y,
                                                          long long n, float scale, float inv_cap, float cap) {
    const long long i = (long long) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale;
    if (cap != 0.0f) { v = v * inv_cap; v = tanhf(v); v = v * cap; }
    y[i] = v;
}

// BL-113 block B. The finiteness question the all-rows logit scan asked, asked where a projected head can still ask
// it: over the hidden rows handed to the head (T x E floats, not T x V), on the device, answering with one integer.
// `first_bad` is set to 0xffffffff by the caller; atomicMin leaves it there when every value is finite and otherwise
// holds the lowest offending flat index. The test is relational rather than isfinite() so it needs no header that
// device code might not have: a NaN fails both comparisons, +inf fails the upper one, -inf fails the lower one, and
// only a finite value passes both.
__global__ void __launch_bounds__(256) k_m_first_bad_hidden(const float * __restrict__ x, long long n,
                                                            unsigned * __restrict__ first_bad) {
    const long long i = (long long) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    if (!(v > -INFINITY && v < INFINITY)) atomicMin(first_bad, (unsigned) i);
}

static void ck(hipError_t e, const char * what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("muse-diag: ") + what + ": " + hipGetErrorString(e));
}
static unsigned long long fnv64(const void * p, size_t n) {
    unsigned long long h = 1469598103934665603ull;      // FNV-1a 64, the same binding the reference capture uses
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static void write_stage(const std::string & path, const float * host, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("muse-diag: cannot open " + path + " for writing");
    const size_t w = fwrite(host, sizeof(float), n, f);
    const int f1 = fflush(f), f2 = fclose(f);
    if (w != n || f1 != 0 || f2 != 0)
        throw std::runtime_error("muse-diag: stage write incomplete for " + path + ": " + std::to_string(w) +
                                 " of " + std::to_string(n) + " rows of floats (flush " + std::to_string(f1) +
                                 ", close " + std::to_string(f2) + ")");
}

// A text sibling of write_stage, for the tables this run reports alongside the arrays. It is as strict about a
// short write as the array writer: a truncated table would be read as a complete one, and the whole point of these
// tables is that a reader can check a claim in them without running anything.
static void write_text(const std::string & path, const std::string & text) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("muse-diag: cannot open " + path + " for writing");
    const size_t w = fwrite(text.data(), 1, text.size(), f);
    const int f1 = fflush(f), f2 = fclose(f);
    if (w != text.size() || f1 != 0 || f2 != 0)
        throw std::runtime_error("muse-diag: text write incomplete for " + path + ": " + std::to_string(w) +
                                 " of " + std::to_string(text.size()) + " bytes (flush " + std::to_string(f1) +
                                 ", close " + std::to_string(f2) + ")");
}

// blk.<n>.<tail> -> n, and -1 for anything that is not a block tensor. Which blocks a run uploads is decided from a
// tensor name because Weights::load takes predicates rather than a layer list, and "which blocks does this run
// touch" is precisely the difference between the one-block route and the four-block one. Names that are not of that
// form - "blk.", "blk.0a.x", a bare "blk" - return -1 and are treated as out of range, never as block 0.
static int blk_layer(const std::string & n) {
    if (n.rfind("blk.", 0) != 0) return -1;
    size_t i = 4;
    while (i < n.size() && n[i] >= '0' && n[i] <= '9') ++i;
    if (i == 4 || i >= n.size() || n[i] != '.') return -1;      // no digits, or digits not closed by a dot
    const long v = std::strtol(n.c_str() + 4, nullptr, 10);
    return v > 2147483647L ? -1 : (int) v;
}

// What the selected file's own pattern says about the blocks about to run, checked before a single launch. The
// multi-block route is scoped as blocks 0, 1, 2 windowed with rotary and block 3 full attention without it; if the
// file's pattern disagrees, the run refuses and quotes what it found. A block-3 comparison written against NoPE
// bytes is worthless if the block that ran rotated, and a refusal that names the layer is cheaper than a table of
// numbers nobody can interpret. One block has nothing to claim here beyond what muse_block.hip already enforces per
// block, so a one-block run is not constrained by this.
//
// The full-depth route is the same rule over more blocks, which is exactly why the check matters more there: over
// 52 layers it turns "this model has 39 rotary windowed blocks and 13 full-attention NoPE blocks" from an assumption
// into a fact the run verified, and a trunk that rotated a NoPE block at layer 39 would otherwise be reported as
// fifty-two blocks of logits. Since 52 is a multiple of 4, the route's last block is one of the NoPE ones, which is
// also the block whose output feeds the head.
//
// is_rope(i) IS is_swa(i) for this architecture - config.h records the windowed blocks as the RoPE blocks - so one
// array decides both, and testing them as two independent conditions would be a check that cannot fail.
static void expect_pattern(const MuseConfig & c, int n_blocks) {
    if (n_blocks <= 1) return;
    if ((size_t) n_blocks > c.is_swa.size())
        throw std::runtime_error("muse-diag: the file carries " + std::to_string(c.is_swa.size()) +
                                 " sliding-window pattern entries but " + std::to_string(n_blocks) +
                                 " blocks were asked for");
    for (int L = 0; L < n_blocks; ++L) {
        const bool windowed = c.is_swa[L];
        const bool want_windowed = (L % 4) != 3;      // the pattern this file type repeats: 1,1,1,0
        if (windowed == want_windowed) continue;
        throw std::runtime_error("muse-diag: block " + std::to_string(L) + " is windowed=" +
                                 (windowed ? "yes" : "no") + " and rope=" + (c.is_rope(L) ? "yes" : "no") +
                                 " in this file's pattern, but every multi-block route here is written for the"
                                 " pattern this file type repeats - blocks where (L%4)!=3 windowed with rope and"
                                 " blocks where (L%4)==3 full attention without rope, which over blocks 0-3 is"
                                 " exactly 0-2 then 3; refusing to produce bytes for a different pattern than the"
                                 " one the comparison names");
    }
}

// A block's own account of the branch it took and of the tensor it read, recorded AFTER it ran, so the statement
// describes what executed rather than what was asked for. `input` is a stage row's name - embd_norm for block 0,
// then the previous block's l_out-<n> - which is what turns the run into a readable chain instead of a loop the
// reader has to unroll. The window and mask facts are deliberately NOT repeated here: the attention row already
// carries them, and two places stating the same fact in two words is how a contradiction gets written.
static std::string block_fact(int layer, const MuseConfig & c, const std::string & input) {
    const bool windowed = (size_t) layer < c.is_swa.size() && c.is_swa[layer];
    return "block " + std::to_string(layer) + ": rope=" + (c.is_rope(layer) ? "yes" : "no") +
           ",attention=" + (windowed ? "windowed-class-block" : "full-attention-block") +
           ",pattern=is_swa=" + (windowed ? "yes" : "no") + ",so-is_rope=" + (windowed ? "yes" : "no") +
           ",weights=blk." + std::to_string(layer) + ".*" +
           ",input=" + input + ",residual=" + input +
           ",window_and_mask_facts_are_in_the_attention_row=yes";
}

namespace {

// The block runner in muse_block.hip reports each stage it produces through this, and it records a
// stage exactly the way the rungs above do: one read of the device values, one FNV-1a over those
// bytes, one stage file, one row pushed onto the report. Files are numbered from how many rows
// already exist, so the accepted 01..07 keep their names and their bytes and the block's own stages
// continue the sequence. The row template carries the sequence id and the position range, which is
// what makes a new row joinable to the reference capture by operation and inputs rather than by a
// name either side invented.
struct DiagStageReporter : MuseStageReporter {
    DiagReport & R;
    const std::string & out_dir;
    hipStream_t st;
    StageRow base;
    std::vector<float> host;

    DiagStageReporter(DiagReport & R, const std::string & out_dir, hipStream_t st, const StageRow & base)
        : R(R), out_dir(out_dir), st(st), base(base) {}

    // Which stages this run copies back and writes to disk. The default is every one, which is what both accepted
    // routes do and is why their stage bytes are comparable. The full-depth route restricts it to a checkpoint grid:
    // 52 blocks x ~19 stages is close to a thousand stage files and about 2 GB of device-to-host copying, to produce
    // bytes no comparison will read. Every stage still gets its row - what ran, on which inputs, at what extent - and
    // the grid's rows carry the values that localise where a divergence begins. A row whose values stayed on the
    // device says so where its file name would go, and carries NO hash: an all-zero fnv64 sitting next to a claimed
    // file would be a fabricated observation, and a stage that was never read cannot have been hashed.
    //
    // The layer comes with the name because the grid is a statement about BLOCKS. Reading the block out of the name's
    // characters tied it to one naming scheme: a second pass recorded in the same table names its rows `l_out-0-dec`,
    // and a rule that parses `l_out-<digits>` out of that finds nothing and silently keeps nothing - a grid that
    // quietly saves no files at all is the worst shape this can take, because the table still looks complete.
    std::function<bool(const std::string & name, int layer)> save = [](const std::string &, int) { return true; };

    void stage(const std::string & name, const char * op, int layer, const std::vector<int64_t> & ne,
               const std::string & inputs, const float * dev, long long floats) override {
        StageRow s = base;
        s.name = name;
        s.op = op;
        s.layer = layer;
        s.ne = ne;
        s.inputs = inputs;
        s.bytes = 4 * floats;
        if (!save(name, layer)) {
            s.file = "not-saved:values-stayed-on-device,and-fnv64-was-never-computed";
            R.stages.push_back(s);
            return;
        }
        host.resize((size_t) floats);
        ck(hipMemcpyAsync(host.data(), (const void *) dev, (size_t) floats * sizeof(float), hipMemcpyDeviceToHost, st),
           "read stage");
        ck(hipStreamSynchronize(st), "read stage");
        s.fnv64 = fnv64(host.data(), host.size() * sizeof(float));
        const int n = (int) R.stages.size() + 1;
        s.file = out_dir + "/" + std::string(n < 10 ? "0" : "") + std::to_string(n) + "_" + name + ".f32.bin";
        write_stage(s.file, host.data(), host.size());
        R.stages.push_back(s);
    }
};

} // namespace

// The checkpoint grid, stated once, because a prefill chain and a cached step recorded in the same run have to keep the
// SAME blocks. Deciding the cached pass' grid from its own row names would either save a different set of blocks than
// the prefill did - making a per-block comparison impossible - or, if the rule parsed `l_out-<digits>`, silently save
// nothing at all for rows named `l_out-0-dec`. The rule itself is the accepted one: blocks 0-3, so a deep run can
// still be put stage for stage against the accepted four-block bytes at identical names; then every eighth block; then
// the last block before the head; plus the head's own final norm, which is where a tail bug first shows.
static bool grid_saves(const std::string & name, int layer, int n_blocks) {
    // The head's rows have no block of their own, so they are keyed by name. `result_norm` is a PREFIX here, not an
    // exact name: a run that also records a cached step has a `result_norm-dec` row, and its 6656 floats are exactly
    // what the cached-versus-recomputed check compares first, because they are the last thing before the head
    // multiply. Anything else that reaches layer < 0 is not part of the grid and stays on the device.
    if (layer < 0) return name.rfind("result_norm", 0) == 0;
    if (name.rfind("l_out", 0) != 0) return false;
    return layer < 4 || layer == n_blocks - 1 || (layer % 8) == 7;
}

// The logits head, and the ONLY place its arithmetic exists: weighted final RMS norm at the metadata epsilon, the
// untied projection to n_vocab, the metadata logit scale, then the tanh softcap on the scaled values - in that order
// and no further (muse-glimmer.cpp:168-169 for the norm, :173 for the projection, :174 for the scale, :176-180 for the
// cap; no second scale, no shift, no re-normalisation). Both the prefill tail and the cached one-token step call this,
// because a head written twice is a head that can disagree with itself, and a disagreement between two routes would be
// indistinguishable from the divergence the run exists to measure.
//
// Row names and file paths come in as arguments rather than being chosen by a mode flag inside, so one stage table can
// hold a prefill pass (`logits`) and a cached step (`logits-dec`) with no row name claimed twice and no stage file
// overwritten by the second pass. `last_file` empty means "do not copy the final row out separately", which is the
// right answer when the run IS one row: a second file of the same 202048 floats would be a duplicate, not evidence.
struct SpecHeadBuffers {
    DevBuf norm, precap, capped;
};

struct HeadOut {
    std::vector<MuseSelResult> selected;    // each verified row when device selection is active
    std::vector<float> lg;                // the capped logits, host, [T][n_vocab] row-major by position
    long long floats = 0, bytes = 0;
    int32_t last_top1 = -1;               // this head's own greedy choice at the last position, same rule as the rows
    // The runner-up at the same position, and the margin between the two formed in double exactly the way the row's
    // margin text forms it. A greedy loop's trace states how far ahead each step's choice was, and that is the same
    // number the row already carries - read off here rather than re-derived by whoever formats the trace.
    int32_t last_top2 = -1;
    double last_margin = 0.0;
    std::string note;                     // extents, finite count, cap state: the run's own statement of what it wrote
    std::string fingerprint;              // whole-tensor observation, computed by the same rule for both routes
    std::vector<std::string> rows;        // driver-format row per position, keyed by absolute position pos_base + p
    std::vector<std::string> top5;        // the last position ranked five deep
};

// BL-117.3 r5: per-handle nonthrowing retention lives inside struct MuseGreedySel (zero global shelf/alloc).

static HeadOut run_head(DiagReport & R, DiagStageReporter & rep, Gemm & gemm, Weights & w, const GGUFFile & f,
                        const MuseConfig & c, const DevBuf & hidden, int T, int pos_base,
                        const std::string & trunk_name, const std::string & sfx, const std::string & precap_file,
                        const std::string & cap_file, const std::string & last_file, hipStream_t st,
                        int row0 = 0, struct MuseGreedySel * sel = nullptr, SpecHeadBuffers * spec = nullptr) {
    HeadOut ho;
    const int E = c.n_embd, V = c.n_vocab;
    // BL-113: which of this hidden block's T rows the head projects. 0 projects every row, which is what the
    // diagnostic route's comparison files and the scored chunk's per-position logits are written against, and what a
    // single-token step already does (T == 1). T-1 projects only the row the greedy loop feeds next, which is the only
    // row a generation run consumes: the device logits buffers, both readbacks, the finite scan and the per-position
    // row table then cost one row instead of T.
    //
    // What is given up is stated rather than discovered later: a projected head never computes the other rows' logits,
    // so the all-rows scan below cannot report a non-finite logit at a row it did not project. On the diagnostic and
    // scored routes nothing changes. On the generation prefill that coverage is what block B puts back in a different
    // form - over hidden rows on the device - and whether that substitution is acceptable is the decision BL-113
    // records, not something this projection decides for itself.
    if (row0 < 0 || row0 >= T)
        throw std::runtime_error("muse-diag: head row projection asks for row " + std::to_string(row0) +
                                 " of " + std::to_string(T) + " hidden rows");
    const int Tr = T - row0;
    const bool select_rows = spec && sel && sel->enabled && sel->scratch && sel->result &&
                             Tr <= sel->result_rows && muse_sel_selectable(V) &&
                             precap_file.empty() && cap_file.empty() && last_file.empty();
    const auto ensure = [](DevBuf & b, size_t n) { if (b.n < n) b.alloc(n); };
    const float * hin = hidden.as<float>() + (size_t) row0 * (size_t) E;
    const long long lfloats = (long long) Tr * (long long) V;
    const long long lbytes = lfloats * (long long) sizeof(float);
    ho.floats = lfloats;
    ho.bytes = lbytes;
    {
        // The extents are settled before a byte is allocated or a file opened, because the file's length IS the claim
        // a comparison is written against: T rows of n_vocab floats, 96 x 202048 x 4 = 77,586,432 bytes on the prefill
        // route. If that arithmetic, the allocation or the write disagrees, the run says so rather than writing a
        // shorter file and calling it the logits.
        const long long per_row = (long long) V * (long long) sizeof(float);
        if (per_row / (long long) sizeof(float) != V || lbytes / per_row != Tr)
            throw std::runtime_error("muse-diag: logits byte arithmetic does not hold: " + std::to_string(Tr) +
                                     " positions x " + std::to_string(V) + " vocabulary");
        // The note states the projection as a fact of the run: how many rows were projected, out of how many hidden
        // rows were offered, and the position of the first projected row. A reader comparing two runs' notes can tell
        // a projected head from a full one without knowing which route built it.
        ho.note = "logits extents: " + std::to_string(Tr) + " of " + std::to_string(T) +
                  " hidden rows projected, first at position " + std::to_string(pos_base + row0) + ", x " +
                  std::to_string(V) + " vocabulary, f32, row-major by position = " + std::to_string(lfloats) +
                  " floats = " + std::to_string(lbytes) + " bytes";
    }

    const float * onorm = w.vec("output_norm.weight");
    if (!onorm)
        throw std::runtime_error("muse-diag: output_norm.weight was selected for upload but is not present as an"
                                 " fp32 array; the final norm is weighted and refuses to run as an unweighted one");
    DevBuf local_norm, local_precap, local_capped;
    DevBuf & rnorm = select_rows ? spec->norm : local_norm;
    DevBuf & precap = select_rows ? spec->precap : local_precap;
    DevBuf & capped = select_rows ? spec->capped : local_capped;
    ensure(rnorm, (size_t) Tr * E * sizeof(float));
    k_m_rmsnorm<<<Tr, 256, 0, st>>>(hin, onorm, rnorm.as<float>(), E, c.eps);
    ck(hipGetLastError(), "result_norm launch");
    if (!select_rows) ck(hipStreamSynchronize(st), "result_norm");
    rep.stage("result_norm" + sfx, "RMS_NORM", -1, { E, Tr, 1, 1 },
              trunk_name + ",output_norm.weight,eps=" + std::to_string(c.eps) +
                  ",weighted,reference-cb-name=result_norm(muse-glimmer.cpp:168-169)" +
                  (row0 == 0 ? std::string()
                             : ",rows-projected=" + std::to_string(Tr) + "of" + std::to_string(T) +
                                   ",first-row=" + std::to_string(row0)),
              rnorm.as<float>(), (long long) Tr * E);

    const DevMat * head = w.find_mat("output.weight");
    if (!head) throw std::runtime_error("muse-diag: output.weight was selected for upload but is not on the card");
    ensure(precap, (size_t) lbytes);
    ensure(capped, (size_t) lbytes);
    gemm.run(*head, rnorm.as<float>(), E, precap.as<float>(), V, Tr);
    if (select_rows) {
        const float cap = c.softcap;
        const unsigned grid = (unsigned) ((lfloats + 255) / 256);
        k_m_logit_scale_cap<<<grid, 256, 0, st>>>(precap.as<float>(), capped.as<float>(), lfloats, c.logit_scale,
                                                 cap != 0.0f ? 1.0f / cap : 0.0f, cap);
        ho.selected.resize(Tr);
        try {
            muse_greedy_select_rows(sel, capped.as<float>(), V, Tr, st, ho.selected.data());
        } catch (...) {
            if (sel->quarantined) {
                muse_sel_retain_buf(sel, rnorm.p, rnorm.n);
                muse_sel_retain_buf(sel, precap.p, precap.n);
                muse_sel_retain_buf(sel, capped.p, capped.n);
            }
            throw;
        }
        for (int r = 0; r < Tr; ++r) {
            if (ho.selected[r].nonfinite)
                throw std::runtime_error("muse-diag: non-finite verified logit at row " +
                                         std::to_string(r) + ", vocabulary id " +
                                         std::to_string(ho.selected[r].first_bad));
        }
        const auto & last = ho.selected.back();
        float best, second;
        std::memcpy(&best, &last.score_word, sizeof best);
        std::memcpy(&second, &last.second_word, sizeof second);
        ho.last_top1 = last.best;
        ho.last_top2 = last.second;
        ho.last_margin = double(best) - double(second);
        return ho;
    }
    ck(hipStreamSynchronize(st), "lm_head multiply");

    // One bounded host buffer serves both the pre-cap and post-cap reads, so the tail's host footprint is the size of
    // the result rather than twice it.
    ho.lg.resize((size_t) lfloats);
    float * lg = ho.lg.data();
    const TensorInfo * oti = f.find("output.weight");
    const std::string head_type = oti ? ggml_type_name(oti->type) : "unknown";
    auto tail_stage = [&](const char * name, const char * op, const std::string & inputs, const float * dev,
                          const std::string & path) {
        ck(hipMemcpyAsync(lg, (const void *) dev, (size_t) lbytes, hipMemcpyDeviceToHost, st), name);
        ck(hipStreamSynchronize(st), name);
        StageRow s = rep.base;
        s.name = name;
        s.op = op;
        s.ne = { V, Tr, 1, 1 };
        s.inputs = inputs;
        s.bytes = lbytes;
        s.fnv64 = fnv64(lg, (size_t) lfloats * sizeof(float));
        // An empty path means this head ran as a MIDDLE step of a greedy loop: the values were read back because the
        // next step's input is this head's argmax, but they are not a kept output, so no file is written and the row
        // says exactly that. The fnv64 stays - it was computed over the real bytes, unlike the grid's non-saved rows
        // whose values were never read at all - and it fingerprints a step whose values a comparison does not open.
        if (path.empty()) {
            s.file = "not-saved:middle-greedy-step,values-read-back-for-the-next-token,and-fnv64-above-is-computed";
        } else {
            s.file = path;
            write_stage(path, lg, (size_t) lfloats);
        }
        R.stages.push_back(s);
    };
    tail_stage(("logits_precap" + sfx).c_str(), "MULMAT",
               ("result_norm" + sfx + ",output.weight(" + head_type + "),logit_scale=not-yet-applied,"
                "softcap=not-yet-applied,reference-cb-name=before-muse-glimmer.cpp:174").c_str(),
               precap.as<float>(), precap_file);

    const float cap = c.softcap;
    const float inv_cap = cap != 0.0f ? 1.0f / cap : 0.0f;
    const unsigned cap_grid = (unsigned) ((lfloats + 255) / 256);
    k_m_logit_scale_cap<<<cap_grid, 256, 0, st>>>(precap.as<float>(), capped.as<float>(), lfloats, c.logit_scale,
                                                  inv_cap, cap);
    ck(hipGetLastError(), "logit scale and softcap launch");
    ck(hipStreamSynchronize(st), "logit scale and softcap");

    // BL-117/S09 device greedy selection (opt-in, generation route only). The two sites that pass a selector
    // are the generation route's prefill head and its per-step head, and a selector reaches here only when no
    // comparison file was asked for - the diagnostic ladder and score_chunk call WITHOUT one and reach none of
    // this. The branch additionally requires Tr == 1: this head projected exactly the one row the run feeds
    // from (the generation prefill with BL-113 last-row projection, every chunk's tail row, and each decode
    // step), so the device scan of that single row covers exactly the extent (lfloats == V) the accepted host
    // finite-check covers. A head that projects MORE rows - G9_MUSE_FULL_HEAD, or any future multi-row
    // projection - keeps the accepted host path whole, with its finite check over every projected float: an
    // earlier poisoned row then still refuses the run before anything is fed, even when the last row is
    // clean. The device row itself is never consumed here: it lives on in the head's own buffer, which is
    // where the scoring and diagnostic paths keep reading their full logits. The finite rule is the accepted
    // host rule: any non-finite value refuses the step - the same message form, with the flat index projected
    // into this head's extent as the host scan's is. Tie and runner-up rules, including signed zeros and the
    // exact same-block top two, are the kernel's proven ones (see muse_greedy_select.h); the margin is formed
    // here in double from the two returned words, the one accepted expression.
    // r4: a workspace quarantined by an earlier selection whose completion could not be proven is NOT silently
    // dropped to the host path here (r3's `!sel->quarantined` in the gate did exactly that, and a following
    // step then kept issuing work on the handle). Work whose completion was never proven may still be
    // outstanding on this stream, so this request is refused here - one explicit recovery attempt first,
    // which proceeds only if a drain PROVES completion - at every caller of this function, one-shot included.
    // MuseModel::run additionally refuses at entry so a following request usually never allocates or launches
    // at all; this site is the last gate before any selection.
    if (sel != nullptr && sel->enabled && sel->quarantined) {
        if (!muse_sel_try_recover(sel, st))
            throw std::runtime_error("muse-diag: the device greedy workspace is quarantined after \"" +
                                     std::string(sel->first_error) + "\" and a drain at this point did not"
                                     " prove completion; this request is refused here rather than continuing"
                                     " on a stream whose outstanding work could not be proven. Only a proven"
                                     " drain or handle teardown releases the workspace");
    }
    const bool dev_sel = sel != nullptr && sel->enabled && sel->scratch != nullptr &&
                         sel->result != nullptr &&
                         precap_file.empty() && cap_file.empty() && last_file.empty() && Tr == 1 &&
                         muse_sel_selectable(V);
    if (dev_sel) {
        struct MuseSelResult sr;
        // r4: if this selection fails with completion unproven it quarantines the workspace - and an
        // outstanding scan of it could still be READING this request's capped row, while kernels of the same
        // stream earlier than it may still write the result-norm buffer and read the pre-cap buffer. Their
        // destructors would hipFree all three as the exception unwinds run_head (that was r3). Keep them
        // alive instead: move them into the process-lifetime shelf, stated, before propagating. A selection
        // failure that PROVED completion (the drain worked) leaves nothing outstanding, so it shelves nothing.
        try {
            muse_greedy_select(sel, capped.as<float>() + (size_t) (Tr - 1) * (size_t) V, V, st, &sr);
        } catch (...) {
            if (sel->quarantined) {
                muse_sel_retain_buf(sel, rnorm.p, rnorm.n);
                muse_sel_retain_buf(sel, precap.p, precap.n);
                muse_sel_retain_buf(sel, capped.p, capped.n);
                fprintf(stderr, "muse-diag: greedy selection failed with completion unproven; this request's"
                                " device logits buffers (result_norm, pre-cap, capped) are retained on this"
                                " handle (noexcept, allocation-free) until a proven drain or teardown\n");
            }
            throw;
        }
        if (sr.nonfinite != 0) {
            // Same sentence the host scan builds; first_bad here indexes the selected row, so the projection's
            // flat index adds the row's offset - which is exactly where the host scan would have found it.
            const long long first_flat = (long long) (Tr - 1) * (long long) V + (long long) sr.first_bad;
            ho.note += ", finite values " + std::to_string((long long) V - (long long) sr.nonfinite) + " of " +
                       std::to_string(V) + ", first non-finite at flat index " + std::to_string(first_flat) +
                       " of the projection (position " + std::to_string(pos_base + row0 + first_flat / V) + " = " +
                       std::to_string(pos_base) + "+" + std::to_string(row0) + "+" + std::to_string(first_flat / V) +
                       ", vocabulary id " + std::to_string(first_flat % V) + ")";
            throw std::runtime_error("muse-diag: " + ho.note);
        }
        float bval = 0.0f, sval = 0.0f;
        std::memcpy(&bval, &sr.score_word, sizeof bval);
        std::memcpy(&sval, &sr.second_word, sizeof sval);
        ho.last_top1 = sr.best;
        ho.last_top2 = sr.second;
        ho.last_margin = (double) bval - (double) sval;
        ho.fingerprint = "not-computed:device-select";
        ho.note += ", finite values " + std::to_string(V) + " of " + std::to_string(V) +
                   ", non-finite 0; logit_scale " + std::to_string(c.logit_scale) + ", softcap " +
                   std::to_string(cap) + (cap != 0.0f ? " applied after scaling" : " not applied");
        ho.note += "; this step's row was selected on the device (opt-in greedy selector): top1 and the runner-up came"
                   " from one bounded scan of the final capped row, " + std::to_string(muse_sel_d2h_bytes()) +
                   " bytes read back instead of " + std::to_string(lbytes) + "; the device row is kept in full for"
                   " the scoring and diagnostic paths, which never take this route; row tables and the whole-run"
                   " fingerprint are diagnostic-path observations and are not computed on this route";
        return ho;
    }

    // Read the capped values back and inspect them BEFORE the comparison files are written: a run that produced a
    // non-finite logit has no logits to compare, and stopping here leaves the pre-cap file as the evidence of where
    // it went wrong instead of a table of NaNs with a passing exit code.
    ck(hipMemcpyAsync(lg, (const void *) capped.p, (size_t) lbytes, hipMemcpyDeviceToHost, st), "read logits");
    ck(hipStreamSynchronize(st), "read logits");
    long long nonfinite = 0, first_bad = -1;
    for (long long i = 0; i < lfloats; ++i) {
        if (std::isfinite(lg[(size_t) i])) continue;
        if (nonfinite == 0) first_bad = i;
        ++nonfinite;
    }
    if (nonfinite != 0) {
        // The flat index is an index into THIS head's projection; the position a reader cares about is the sequence
        // position, so the projection's offset is added and the message says which is which. With row0 == 0 (every
        // route but a projected generation prefill) this reads exactly as it did before BL-113.
        ho.note += ", finite values " + std::to_string(lfloats - nonfinite) + " of " + std::to_string(lfloats) +
                   ", first non-finite at flat index " + std::to_string(first_bad) + " of the projection (position " +
                   std::to_string(pos_base + row0 + first_bad / V) + " = " + std::to_string(pos_base) + "+" +
                   std::to_string(row0) + "+" + std::to_string(first_bad / V) + ", vocabulary id " +
                   std::to_string(first_bad % V) + ")";
        throw std::runtime_error("muse-diag: " + ho.note);
    }

    tail_stage(("logits" + sfx).c_str(), "SCALE_SOFTCAP",
               ("logits_precap" + sfx + ",op-label-is-local-diagnostic=yes,realised=SCALE(logit_scale)"
                "-then-softcap(muse-glimmer.cpp:174-180),logit_scale=" + std::to_string(c.logit_scale) +
                ",softcap=" + std::to_string(cap) +
                ",softcap-applied=" + (cap != 0.0f ? "yes" : "no,file-configures-zero-cap") +
                ",bounds-final-values-after-scaling=yes").c_str(),
               capped.as<float>(), cap_file);

    // The last position's row on its own, named by the position it holds: it is the row a next-token comparison
    // actually uses, and slicing it out of a 74 MiB file invites an off-by-one in the comparison itself.
    if (!last_file.empty()) {
        write_stage(last_file, lg + (size_t) (Tr - 1) * V, (size_t) V);
    }

    // Per-position top-1 and margin, in the reference driver's own row format and derived the same way it derives them
    // (strict > so the lowest index wins a tie, second place scanned over the whole row excluding the top, the margin
    // formed in double from the two f32 values). The whole-tensor fingerprint is recorded because the reference prints
    // one and a reader will ask, but the row table is the comparison: agreement is top-1 identity with the margin
    // stated at each disagreement, and a whole-run hash that differs says nothing about which position moved.
    unsigned long long fp = 0;
    for (int p = 0; p < Tr; ++p) {
        const float * r = lg + (size_t) p * V;
        int best = 0, second = -1;
        for (int i = 1; i < V; ++i) {
            if (r[i] > r[best]) best = i;
        }
        for (int i = 0; i < V; ++i) {
            if (i != best && (second < 0 || r[i] > r[second])) second = i;
        }
        unsigned int bits = 0;
        std::memcpy(&bits, &r[best], sizeof bits);
        char line[192];
        std::snprintf(line, sizeof line, "%d top1=%d bits=%08x margin=%.9g rowhash=%016llx", pos_base + row0 + p,
                      best, bits, (double) r[best] - (double) r[second], fnv64(r, (size_t) V * sizeof(float)));
        ho.rows.push_back(line);
        fp = fnv64(r, (size_t) V * sizeof(float)) ^ (fp * 31 + (unsigned long long) (pos_base + row0 + p));
        if (p == Tr - 1) {
            ho.last_top1 = (int32_t) best;
            ho.last_top2 = (int32_t) second;
            ho.last_margin = (double) r[best] - (double) r[second];
        }
    }
    {
        char hex[24];
        std::snprintf(hex, sizeof hex, "%016llx", fp);
        ho.fingerprint = hex;
    }

    // The last row ranked five deep, with each rank's distance from the top in the same double arithmetic the margin
    // uses. A next token that differs from another run's is only interpretable against how far behind the runner-up
    // actually was: "the two runs disagree" and "the two runs disagree about a near-tie 0.0002 apart" are different
    // findings, and the row's own margin gives only the first two places.
    {
        const float * r = lg + (size_t) (Tr - 1) * V;
        std::vector<char> taken((size_t) V, 0);
        for (int rank = 1; rank <= 5 && rank <= V; ++rank) {
            int pick = -1;
            for (int i = 0; i < V; ++i) {
                if (taken[(size_t) i]) continue;
                if (pick < 0 || r[i] > r[pick]) pick = i;      // strict >: lowest index wins a tie, as the rows do
            }
            if (pick < 0) break;
            taken[(size_t) pick] = 1;
            unsigned int bits = 0;
            std::memcpy(&bits, &r[pick], sizeof bits);
            char line[128];
            std::snprintf(line, sizeof line, "rank=%d id=%d bits=%08x margin_from_top1=%.9g", rank, pick, bits,
                          (double) r[ho.last_top1 >= 0 ? ho.last_top1 : pick] - (double) r[pick]);
            ho.top5.push_back(line);
        }
    }

    ho.note += ", finite values " + std::to_string(lfloats) + " of " + std::to_string(lfloats) +
               ", non-finite 0; logit_scale " + std::to_string(c.logit_scale) + ", softcap " +
               std::to_string(cap) + (cap != 0.0f ? " applied after scaling" : " not applied");
    if (!last_file.empty()) {
        ho.note += "; last position " + std::to_string(pos_base + T - 1) + " also isolated in " + last_file;
    } else {
        ho.note += "; this pass ran one position, so the capped file is that position's row";
    }
    ho.note += "; whole-run fingerprint is an observation, not a grade";
    return ho;
}

// True when a stage row's name ends in a cached-step suffix: exactly `-dec`, or `-dec` followed by digits and
// nothing else (`-dec1`, `-dec14`). The loop names its steps that way, and the post-loop checks - one-token extents,
// and which final-norm rows have files - must see every step's rows and no others. A prefix test would miss `-dec1`
// and a substring test would let a name like `-decode` in, so the shape is matched exactly once, here.
static bool is_cached_step_row(const std::string & name) {
    const size_t i = name.rfind("-dec");
    if (i == std::string::npos) return false;
    for (size_t j = i + 4; j < name.size(); ++j)
        if (name[j] < '0' || name[j] > '9') return false;
    return true;
}

// The device bytes a run sizes at its peak, computed with the same arithmetic the allocators use, BEFORE a byte of it
// is asked for. Two extents grow with the ask, and they grow differently: the retained KV is laid out exactly as
// MuseKvCache does (every layer, K and V, f16, `kv_rows` deep - see MuseKvCache::init and ::bytes) and lives the whole
// run, while the logits head's device scratch (pre-cap and capped fp32, one row per position) is allocated for the
// longest single head call - `head_rows` rows, which is every row of a full-prefill head and ONE row of a
// projected generation head (BL-113) - and is at its peak ON TOP of the whole KV. The peak
// is therefore at least KV(kv_rows) + 2*head_rows*n_vocab*4 - an at-least, not the peak: what the card ALSO holds
// (live attention scratch budgeted by G9_ATTN_PF_MB, hidden and per-block chain buffers, FFN scratch, the GEMM
// workspace, the HIP context) is not modelled here, and muse_check_room stands in for it with a fixed headroom.
// For `kv_rows` 0 the KV term is zero: a run that sizes no cache is still asked about the buffers it does size.
// What `head_rows` is, because it is not always the prompt's row count and the difference is the whole point of
// BL-113: it is the number of rows this run's LARGEST single head call projects, which is the peak the two fp32 logits
// buffers actually reach. A diagnostic run passes every row it compares (it writes per-position logits, and its
// comparison files are written against them). A scored chunk passes its scored rows (it copies each of them to the
// host). A generation run with the projection on - the default since BL-113 - passes ONE: its prefill head projects
// only the row it samples next (run_head's `row0`), so 2 x 1 rows of n_vocab are on the card at that moment, not
// 2 x T, and a non-finite logit can only be seen at the projected row - which is why that route scans its hidden rows
// on the device instead (block B above). With G9_MUSE_FULL_HEAD=1 the same route projects every row and passes T here,
// so the control arm's estimate matches what that arm really sizes. Nothing else about the model changed: the KV term,
// the fixed headroom below, and the sequence ceiling above it are the numbers already accepted.
static long long muse_seq_bytes(const MuseConfig & c, long long kv_rows, long long head_rows) {
    const long long kv = (long long) c.n_layer * 2LL * kv_rows * (long long) c.kv_dim() * (long long) sizeof(__half);
    const long long lg = 2LL * head_rows * (long long) c.n_vocab * 4LL;
    return kv + lg;
}

// The fixed stand-in for what muse_seq_bytes does not model - and labeled as what it is: an ESTIMATE, not a
// measured margin. The one observation behind its size: the pinned Q4_K route showed a device footprint of
// 19,046,084,608 bytes during a SHORT generation run - neither a 2,048-row prefill measurement nor a measured
// peak, and no full-prefill run has been measured at all. The stand-in is sized generously above the unmodelled
// part on that one sample, on purpose. It makes the check approve an ask whose true peak could still be tight
// and refuse one where even the lower bound plus the headroom cannot fit; the allocation itself remains the
// final authority either way.
static const long long MUSE_ROOM_HEADROOM_B = 8LL * 1024 * 1024 * 1024;

// Ask the card, once, before a run sizes its buffers: what it reports free against the lower bound of what this
// ask would size, plus the headroom. Both callers get here after the weights are up and BEFORE the run's first
// big device allocation (CTX-6): the reading is the honest one, and a refusal leaves nothing on the card.
// When the card does not answer the question: an ask inside the file's window proceeds as it always has (the
// allocation itself refuses), and an ask PAST the window is refused - a route that extends how far attention
// reaches does not run on a card nobody checked.
static void muse_check_room(const MuseConfig & c, long long kv_rows, long long head_rows, const char * who) {
    const bool extended = kv_rows > (long long) c.n_swa || head_rows > (long long) c.n_swa;
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        if (extended)
            throw std::runtime_error(std::string("muse-diag: ") + who + " asks past this file's window of " +
                                     std::to_string(c.n_swa) + " rows and the card would not answer the free-memory"
                                     " question; refused before allocating");
        return;
    }
    const long long lower = muse_seq_bytes(c, kv_rows, head_rows);
    const long long need = lower + MUSE_ROOM_HEADROOM_B;
    if (need > (long long) free_b)
        throw std::runtime_error(std::string("muse-diag: ") + who + " would size AT LEAST " + std::to_string(need) +
                                 " bytes: a lower bound of " + std::to_string(lower) + " (retained KV " +
                                 std::to_string(kv_rows) + " rows + " + std::to_string(head_rows) +
                                 " projected logits rows (the peak of this run's largest head call), without the live "
                                 "attention/hidden/FFN/GEMM scratch) plus " +
                                 std::to_string(MUSE_ROOM_HEADROOM_B) + " headroom for them; the card reports " +
                                 std::to_string(free_b) + " bytes free; refused before allocating");
}

// ---- BL-116: the retained-plane type selection, and every rule about it that runs before an allocation ------------
// One name, one parser, one supported-pairing table, one row-size formula: the CLI flag, the server's request field,
// this file's room arithmetic and MuseKvCache::init_bounded all read THESE, so a selection cannot be legal at one
// site and refused at another, and a plane's byte cost cannot be derived two ways that happen to agree today.
const char * muse_kv_kind_name(MuseKvKind kind) {
    switch (kind) {
        case MuseKvKind::f16:  return "f16";
        case MuseKvKind::q8_0: return "q8_0";
    }
    return "unknown";
}

bool muse_kv_kind_parse(const std::string & text, MuseKvKind * out) {
    if (text == "f16")  { *out = MuseKvKind::f16;  return true; }
    if (text == "q8_0") { *out = MuseKvKind::q8_0; return true; }
    return false;
}

// The accepted forms are `f16`, `q8_0` (both planes), and `k=<kind>,v=<kind>`. Written as one parse so a caller that
// accepts a string has exactly one grammar to state. Trimming, case folding and abbreviations are deliberately absent:
// "q8" is not this codec, and a run that guessed which codec a near-miss meant would be reporting a type it did not use.
bool muse_kv_planes_parse(const std::string & spec, MuseKvPlanes * out, std::string * why_not) {
    auto no = [&](const std::string & m) { if (why_not) *why_not = m; return false; };
    if (spec.empty()) return no("an empty KV-type selection: ask f16, q8_0, or k=<kind>,v=<kind>");
    const std::string k_mark = "k=", v_mark = "v=";
    if (spec.find(k_mark) == std::string::npos && spec.find(v_mark) == std::string::npos) {
        MuseKvKind both;
        if (!muse_kv_kind_parse(spec, &both))
            return no("'" + spec + "' is not a KV plane type; the accepted names are f16 and q8_0");
        out->k = both;
        out->v = both;
        return true;
    }
    const size_t kc = spec.find(k_mark), vc = spec.find(v_mark);
    if (kc == std::string::npos || vc == std::string::npos)
        return no("'" + spec + "' names one plane and not the other; write k=<kind>,v=<kind> with both halves");
    if (kc == vc) return no("'" + spec + "' is not a KV plane selection");
    const size_t first = kc < vc ? kc : vc, second = kc < vc ? vc : kc;
    if (first != 0) return no("'" + spec + "' has text before its first plane; write k=<kind>,v=<kind>");
    if (second < first + 3 || spec[second - 1] != ',')
        return no("'" + spec + "' does not separate its two planes with a comma: k=<kind>,v=<kind>");
    const std::string first_key = spec.substr(first, 1);
    const std::string first_body = spec.substr(first + 2, (second - 1) - (first + 2));
    const std::string second_key = spec.substr(second, 1);
    const std::string second_body = spec.substr(second + 2);
    if (!((first_key == "k" && second_key == "v") || (first_key == "v" && second_key == "k")))
        return no("'" + spec + "' uses keys other than k and v; the two planes are k and v");
    MuseKvKind a, b;
    if (!muse_kv_kind_parse(first_body, &a))
        return no("the " + first_key + " plane type '" + first_body + "' is not a KV plane type; f16 and q8_0 only");
    if (!muse_kv_kind_parse(second_body, &b))
        return no("the " + second_key + " plane type '" + second_body + "' is not a KV plane type; f16 and q8_0 only");
    if (first_key == "k") { out->k = a; out->v = b; } else { out->v = a; out->k = b; }
    return true;
}

bool muse_kv_planes_supported(const MuseKvPlanes & p, int kv_dim, std::string * why_not) {
    auto no = [&](const std::string & m) { if (why_not) *why_not = m; return false; };
    if (p.k == MuseKvKind::q8_0 && p.v == MuseKvKind::f16)
        return no("a q8_0 K plane with an f16 V plane is not a pairing this runtime serves: the accepted two-plane"
                  " codec defines f16/f16, q8_0/q8_0 and f16 K with q8_0 V, and swapping the caller's planes to serve"
                  " the fourth would report a KV type the request did not ask for");
    if (kv_dim <= 0) return no("this file's kv_dim is " + std::to_string(kv_dim) + "; no KV plane of any type fits");
    if ((p.k == MuseKvKind::q8_0 || p.v == MuseKvKind::q8_0) && (kv_dim % 32) != 0)
        return no("a q8_0 plane blocks the row into 32-value blocks and this file's kv_dim " + std::to_string(kv_dim) +
                  " is not a whole number of blocks (remainder " + std::to_string(kv_dim % 32) + "); refused rather"
                  " than rounding the row");
    return true;
}

long long muse_kv_plane_row_bytes(MuseKvKind kind, int kv_dim, std::string * why_not) {
    if (kind == MuseKvKind::f16) return (long long) kv_dim * 2LL;
    if (kv_dim <= 0 || (kv_dim % 32) != 0) {
        if (why_not) *why_not = "a q8_0 plane needs kv_dim to be a positive multiple of 32; got " +
                                std::to_string(kv_dim);
        return -1;
    }
    return (long long) kv_dim + ((long long) kv_dim / 32LL) * 2LL;   // codes, then one f16 scale per 32-value block
}

// BL-115 r3 (r2 verdict, point 3): the bounded route's room question, with the bounded route's OWN terms -
// retained windowed rings + retained full-attention rows + staging, each exactly as init_bounded will size
// them, each product and sum overflow-checked - instead of the dense full-history estimate. It runs where
// muse_check_room runs, BEFORE the request allocates anything: r2 checked admission only at the cache's own
// line, after the run's buffers were already up. A card that will not answer the free-memory question is
// refused here too: an arithmetic-chosen geometry nobody could check is not an admitted ask. Returns what
// it charged so the run's note states the number the refusal WOULD have named (the note must not quietly
// revert to the dense figure the bounded arm never paid or would never pay).
// r7 F3: the bounded route's byte arithmetic, split out of the card query so g9-cptest pins the numbers a run
// would be charged WITHOUT a card. The terms, the overflow chain and the refusal words are the ones
// muse_check_room_bounded charged before the split; only who asks the card moved. This is a lower bound by
// construction: retained rings + full histories + the ONE shared staging buffer + projected logits rows, plus
// MUSE_ROOM_HEADROOM_B for the scratch no formula here models (gemm workspace, rope tables, chain buffers,
// the embedding upload). Fields stay separate so an accounting case can name which term it is checking.
// BL-116: the retained and staging terms are computed PER PLANE from `muse_kv_plane_row_bytes`, which for f16/f16
// multiplies out to exactly the `2 * kv_dim * sizeof(half)` row the accepted f16 route charged - every accepted
// g9-cptest literal therefore still holds - and for a quantized plane adds that plane's own scale region. The decode
// scratch appears ONLY when a plane is `q8_0`: it is the f16 rows the attention read is served from for this block,
// bounded by the deepest read any layer of this run can ask for, reused by every layer, and never retained.
MuseBoundedNeed muse_bounded_need(const MuseConfig & c, long long seq_rows, long long head_rows,
                                  int admit, const char * who, const MuseKvPlanes & kvk, bool direct) {
    MuseBoundedNeed n;
    const long long window = (long long) c.n_swa;   // >0: muse_kv_bounded_requested refused a windowless file
    n.ring_rows = window < seq_rows ? window : seq_rows;
    // The SAME effective admission the cache computes (r4 verdict point 1): min(requested, ring). r3 threw here
    // and in init_bounded on admit > ring while the route always passed 512, so a short valid run refused
    // itself at both sites; one clamped formula over identical inputs cannot disagree between the two sites.
    n.stage_rows = (long long) admit < n.ring_rows ? (long long) admit : n.ring_rows;
    for (size_t l = 0; l < c.is_swa.size(); ++l) { if (c.is_swa[l]) ++n.nswa; else ++n.nfull; }
    const long long cap_prefix = seq_rows - 1 < window - 1 ? seq_rows - 1 : window - 1;
    n.ws_rows = cap_prefix + n.stage_rows;   // mirror of init_bounded, int-depth guard included
    std::string why;
    n.k_row_bytes = muse_kv_plane_row_bytes(kvk.k, c.kv_dim(), &why);
    n.v_row_bytes = muse_kv_plane_row_bytes(kvk.v, c.kv_dim(), &why);
    if (n.k_row_bytes < 0 || n.v_row_bytes < 0)
        throw std::runtime_error(std::string("muse-diag: ") + who + " asks a KV plane this runtime cannot lay out: " +
                                 why + "; refused before allocating");
    // Finding 2 (r1 verdict): this field is the scratch DEPTH the cache will actually allocate, so it is zero when no
    // plane is quantized - an f16/f16 cache allocates no read scratch and B2c requires the estimator to say so.
    // The deepest read any layer can ask for is the run bound or the staging depth, whichever is deeper, and only a
    // `q8_0` plane needs a buffer of that depth at all.
    n.decode_rows = !direct && kvk.quantized() ? (seq_rows > n.ws_rows ? seq_rows : n.ws_rows) : 0LL;
    const long long row_bytes = n.k_row_bytes + n.v_row_bytes;     // one row of both planes, f16 route unchanged
    long long a = 0, b = 0, t1 = 0, t2 = 0, h2 = 0, kv = 0, lg = 0, lower = 0, need = 0;
    long long rk = 0, rv = 0, sk = 0, sv = 0, stg = 0, dq = 0, dq_b = 0;
    const bool bad_ws = n.ws_rows > (long long)2147483647;
    if (bad_ws)   // the same guard init_bounded runs, before any cost is charged
        throw std::runtime_error(std::string("muse-diag: ") + who + " sizes a staging depth of " +
                                 std::to_string(n.ws_rows) + " rows, past what the row arithmetic holds;"
                                 " refused before allocating");
    // One overflow chain for the plane terms: retained per plane, staging per plane, and the quantized route's decode
    // scratch. Every product is the compiler's own test, so a geometry that leaves int64 is a named refusal here rather
    // than a truncated size that a later hipMalloc would either fail or, worse, accept at the wrong depth.
    if (bad_ws ||
        __builtin_mul_overflow(n.ring_rows, n.k_row_bytes, &a) || __builtin_mul_overflow(n.nswa, a, &rk) ||
        __builtin_mul_overflow(seq_rows, n.k_row_bytes, &b) || __builtin_mul_overflow(n.nfull, b, &t1) ||
        __builtin_add_overflow(rk, t1, &rk) ||
        __builtin_mul_overflow(n.ring_rows, n.v_row_bytes, &a) || __builtin_mul_overflow(n.nswa, a, &rv) ||
        __builtin_mul_overflow(seq_rows, n.v_row_bytes, &b) || __builtin_mul_overflow(n.nfull, b, &t2) ||
        __builtin_add_overflow(rv, t2, &rv) ||
        __builtin_mul_overflow(n.ws_rows, n.k_row_bytes, &sk) ||
        __builtin_mul_overflow(n.ws_rows, n.v_row_bytes, &sv) || __builtin_add_overflow(sk, sv, &stg) ||
        (kvk.k == MuseKvKind::q8_0 && (__builtin_mul_overflow(n.decode_rows, (long long) c.kv_dim() * 2LL, &dq) ||
                                       __builtin_add_overflow(dq_b, dq, &dq_b))) ||
        (kvk.v == MuseKvKind::q8_0 && (__builtin_mul_overflow(n.decode_rows, (long long) c.kv_dim() * 2LL, &dq) ||
                                       __builtin_add_overflow(dq_b, dq, &dq_b))) ||
        __builtin_add_overflow(rk, rv, &kv) ||
        __builtin_add_overflow(kv, stg, &lower) || __builtin_add_overflow(lower, dq_b, &lower) ||
        // Finding 2 (r1 verdict): the projection is multiplied in two CHECKED steps. `2 * head_rows` inside the
        // multiply below would be computed BEFORE the compiler's test ran, so an absurd head-row count could wrap
        // into a small number and be charged as a small projection.
        __builtin_mul_overflow(head_rows, 2LL, &h2) ||
        __builtin_mul_overflow(h2, (long long) c.n_vocab * 4LL, &lg) ||
        __builtin_add_overflow(lower, lg, &lower) ||
        __builtin_add_overflow(lower, direct ? (long long)muse_attn_workspace : 0LL, &lower) ||
        __builtin_add_overflow(lower, MUSE_ROOM_HEADROOM_B, &need))
        throw std::runtime_error(std::string("muse-diag: ") + who + " has a bounded geometry (" +
                                 std::to_string(n.nswa) + " windowed x " + std::to_string(n.ring_rows) + " + " +
                                 std::to_string(n.nfull) + " full x " + std::to_string(seq_rows) + " + staging 2 x " +
                                 std::to_string(n.ws_rows) + " rows" +
                                 (dq_b > 0 ? " + q8 read-decode scratch 2 x " + std::to_string(n.decode_rows) +
                                             " rows of f16" : "") +
                                 ") that does not fit addressable arithmetic; refused before allocating");
    // For f16/f16 the accepted staging formula (`2 * ws_rows * kv_dim * sizeof(half)`, one charge for both planes)
    // and the per-plane sum must land on the same number; g9-cptest pins the accepted one, so this is the site that
    // proves the per-plane split cannot drift from it. For a quantized plane the per-plane sum is the honest cost
    // (that plane's rows are codes plus scales, not halves) and the accepted formula no longer applies to it.
    if (!kvk.quantized()) {
        long long two_ws = 0, legacy = 0;
        if (__builtin_mul_overflow(2LL, n.ws_rows, &two_ws) ||
            __builtin_mul_overflow(two_ws, (long long) c.kv_dim() * (long long) sizeof(__half), &legacy) ||
            legacy != stg)
            throw std::runtime_error(std::string("muse-diag: ") + who + "'s f16 staging terms disagree between the"
                                     " per-plane sum (" + std::to_string(stg) + ") and the accepted shared-buffer"
                                     " formula (" + std::to_string(legacy) + "); refused before allocating");
    }
    n.retained_k_b = rk;
    n.retained_v_b = rv;
    n.staging_k_b = sk;
    n.staging_v_b = sv;
    n.decode_b = dq_b;
    n.retained_b = kv;
    n.staging_b = stg;
    n.logits_b = lg;
    n.headroom_b = MUSE_ROOM_HEADROOM_B;
    n.lower_b = lower;
    n.need_b = need;
    return n;
}

static long long muse_check_room_bounded(const MuseConfig & c, long long seq_rows, long long head_rows,
                                         int admit, const char * who, const MuseKvPlanes & kvk, bool direct, long long resident, long long snapshot) {
    const MuseBoundedNeed n = muse_bounded_need(c, seq_rows, head_rows, admit, who, kvk, direct);
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess)
        throw std::runtime_error(std::string("muse-diag: ") + who + " is a bounded ask whose sizing came from"
                                 " arithmetic, and the card would not answer the free-memory question; refused"
                                 " before allocating");
    if (resident < 0 || resident > n.retained_b + n.staging_b + n.decode_b)
        throw std::runtime_error("muse: inconsistent resident KV accounting");
    long long required = 0;
    if (snapshot < 0 || __builtin_add_overflow(n.need_b - resident, snapshot, &required))
        throw std::runtime_error("muse: prefix snapshot exceeds accounting range");
    if ((long long) free_b < required)
        throw std::runtime_error(std::string("muse-diag: ") + who + " would size AT LEAST " + std::to_string(required) +
                                 " bytes: a checked lower bound of " + std::to_string(n.lower_b) +
                                 " minus resident KV " + std::to_string(resident) +
                                 " plus new snapshot " + std::to_string(snapshot) + " (retained " +
                                 std::to_string(n.nswa) + " windowed rings x " + std::to_string(n.ring_rows) +
                                 " rows + " +
                                 std::to_string(n.nfull) + " full-attention layers x " + std::to_string(seq_rows) +
                                 " rows + staging 2 x " + std::to_string(n.ws_rows) + " rows" +
                                 (n.decode_b > 0 ? " + q8 read-decode scratch " + std::to_string(n.decode_b) +
                                                   " bytes" : "") +
                                 " + " +
                                 std::to_string(head_rows) + " projected logits rows) plus " +
                                 std::to_string(MUSE_ROOM_HEADROOM_B) + " headroom for the unmodelled scratch; the"
                                 " card reports " + std::to_string((long long) free_b) + " free of " +
                                 std::to_string((long long) total_b) + "; refused before allocating");
    return required;
}

static bool muse_fused_enabled(const MuseConfig & c) {
    const char * mode = getenv("G9_MUSE_FUSED_ATTN");
    return (!mode || !strcmp(mode, "1")) && c.n_head == 32 && c.n_head_kv == 2 && c.head_dim == 128;
}

// The one ceiling a declared bound may reach: the smaller of the built MUSE_SEQ_CAP_MAX and the file's own trained
// context when that is stated and smaller. Exported so the MuseEngine startup line and the CLI Muse branches check
// the SAME number the library enforces - CTX-2 asked for one rule, not three that happen to agree.
long long muse_seq_ceiling(const MuseConfig & c) {
    const long long built = muse_fused_enabled(c) ? MUSE_SEQ_CAP_MAX : MUSE_EAGER_CAP_MAX;
    const long long trained = c.n_ctx_train > 0 ? (long long) c.n_ctx_train : built;
    return trained < built ? trained : built;
}

// The one ceiling rule for a declared sequence bound, asked at every entry point that accepts one: the diagnostic
// ladder directly, and muse_check_prompt (so the handle's run and muse_greedy both pass through it) - before any
// upload and before the KV is sized. A bound must be positive or absent: zero is not a value but the internal
// default that keeps the run on the file's own window, which is every accepted comparison. It may not pass
// muse_seq_ceiling (built ceiling vs the file's trained context, whichever is smaller), and it never sits below the
// window it extends. Tools guard their own text earlier; the library is the ceiling, so a library caller gets it too.
// BL-115's opt-in: G9_MUSE_KV_BOUNDED=1 asks the GENERATION routes to size windowed layers as bounded rings
// (see MuseKvCache::init_bounded) instead of full-history rows. Read here, once per run request, nowhere else:
// the diagnostic ladder and the teacher-forced scoring surface never call it, so the accepted routes and the
// scoring defaults cannot be moved by an environment the way a scoring gate reads them. A file without a
// sliding window has nothing to bound, and the ask is refused rather than quietly ignored.
//
// The staging admission this route asks for: a fixed number of rows per batch, decided here and never
// derived from T, so a longer prompt changes what is REFUSED and never what is allocated (BL-115 r2). At
// 512 rows the staging buffer is window - 1 + 512 rows per K and V; a step needs 1, a prefill needs T.
static constexpr int MUSE_KV_STAGE_ROWS = 512;

// BL-115 r6: the bounded route's prefill batch schedule - declared in muse_diag.h so g9-cptest pins THE SAME
// function the route runs. Front-greedy batches of at most `stage_rows`; the documented properties (sum exactly
// total, sizes in [1, stage_rows], forward order, no zero-length tail, exactly ceil(total/stage) batches) are
// what every P1/P2 case and, downstream, every per-batch admission in MuseKvCache::slot then rest on. The route
// calls this ONLY after muse_check_prompt refused the empty prompt and the past-int count, and only with the
// effective admission it computed from the run's own bounds, so both arguments are positive ints here; the
// planner still names a non-positive ask instead of computing nonsense from it.
std::vector<int> muse_plan_chunks(int total_rows, int stage_rows) {
    if (total_rows < 1 || stage_rows < 1)
        throw std::runtime_error(std::string(muse_gen_gap_chunk_plan) + ": asked for " +
                                 std::to_string(total_rows) + " rows at a stage of " +
                                 std::to_string(stage_rows) + " rows");
    std::vector<int> plan;
    for (int left = total_rows; left > 0; ) {
        const int take = left < stage_rows ? left : stage_rows;
        plan.push_back(take);
        left -= take;
    }
    return plan;
}

// r7 F1/F2: the per-batch decisions MuseModel::run makes, defined here and declared in muse_diag.h so the route
// and g9-cptest share one implementation of each. The block-0 rule is the whole content of the F1 fix: the
// batch's residual entry is the buffer handed in, selected by POSITION IN THE CHAIN, never by what a previous
// batch left bound. For block > 0 the operand is the engine's current binding - which is the previous block's
// output because the loop rebinds it after every block - never chain[flip], which at that moment names the
// buffer the block is about to write.
DevBuf & muse_chunk_head_residual(DevBuf * current, DevBuf * entry, int block) {
    if (block == 0) {
        if (!entry)
            throw std::runtime_error("muse-gen: muse_chunk_head_residual was asked which buffer a batch's block"
                                     " 0 reads with no entry buffer bound; a chain starting from nothing is a"
                                     " planning error, refused by name");
        return *entry;
    }
    if (!current)
        throw std::runtime_error("muse-gen: muse_chunk_head_residual was asked for a later block's operand with"
                                 " nothing bound by the preceding block; that is a planning error, refused by name");
    return *current;
}

std::vector<int64_t> muse_chunk_positions(int chunk_first, int rows) {
    if (chunk_first < 0 || rows < 1)
        throw std::runtime_error("muse-gen: muse_chunk_positions takes a non-negative absolute first position and"
                                 " a positive row count; a batch with no rows schedules nothing and is refused by"
                                 " name: got start " + std::to_string(chunk_first) + ", rows " +
                                 std::to_string(rows));
    std::vector<int64_t> pos((size_t) rows);
    for (int i = 0; i < rows; ++i) pos[(size_t) i] = (int64_t) chunk_first + (int64_t) i;
    return pos;
}

int muse_chunk_head_row(int last_batch_rows) {
    if (last_batch_rows < 1)
        throw std::runtime_error("muse-gen: the prefill head projects the last row of a batch of at least one"
                                 " row; a batch extent of " + std::to_string(last_batch_rows) +
                                 " is a planning error, refused by name");
    return last_batch_rows - 1;
}

int muse_chunk_head_base(int total_rows, const std::vector<int> & chunks) {
    long long sum = 0;
    for (int r : chunks) sum += r;
    if (total_rows < 1 || chunks.empty() || sum != (long long) total_rows)
        throw std::runtime_error(std::string(muse_gen_gap_chunk_plan) + " - the schedule handed to the head sums"
                                 " to " + std::to_string(sum) + " rows, not the prompt's " +
                                 std::to_string(total_rows) + "; no absolute base can be named from it");
    return total_rows - chunks.back();
}

std::vector<long long> muse_gen_compare_positions(int total_rows, const std::vector<int> & chunks, int steps) {
    const int head_base = muse_chunk_head_base(total_rows, chunks);   // checks the schedule before trusting it
    std::vector<long long> p;
    p.push_back((long long) head_base + (long long) muse_chunk_head_row(chunks.back()));
    for (int s = 0; s < steps; ++s) p.push_back((long long) total_rows + (long long) s);
    return p;
}

// The bounded route is asked for two ways, decided by one function: the environment knob, and a request whose retained
// planes are quantized (BL-116 - a `q8_0` plane IS bounded-route storage, so such an ask has no other route to be on).
// Either way the file must configure a sliding window: with none there is nothing to bound, and the refusal says which
// ask it is answering instead of blaming a knob the caller never touched.
static bool muse_kv_bounded_requested(const MuseConfig & c, bool quantized_ask = false) {
    const char * e = getenv("G9_MUSE_KV_BOUNDED");
    const bool env = e && strcmp(e, "1") == 0;
    if (!env && !quantized_ask) return false;
    if (c.n_swa <= 0)
        throw std::runtime_error(std::string("muse: ") + (env ? "G9_MUSE_KV_BOUNDED=1" : "a q8_0 KV plane") +
                                 " asks for a bounded windowed cache but this file"
                                 " configures no sliding window - there is nothing to bound");
    return true;
}

static void muse_check_bound(const MuseConfig & c, int seq_cap) {
    if (seq_cap < 0)
        throw std::runtime_error("muse-diag: a declared bound of " + std::to_string(seq_cap) +
                                 " is not a key count; a bound is a positive number of keys or absent (0)");
    if (seq_cap == 0) {
        // CTX-6: absent is not unchecked. The run's EFFECTIVE bound is then the file's own window - attention
        // reads that far whatever any caller typed - so the window itself must sit inside the ceiling. A file
        // whose window passes the built bound, or its own trained context when that is smaller, leaves the
        // verified envelope with or without a declared bound; the route refuses the file rather than run it
        // outside what was measured, at either entry, before any upload or sizing.
        const long long win = c.n_swa > 0 ? (long long) c.n_swa : (long long) c.n_ctx_train;
        const long long ceiling = muse_seq_ceiling(c);
        if (win > ceiling)
            throw std::runtime_error("muse-diag: this file's window of " + std::to_string(win) + " keys is above"
                                     " the bound this route answers (" + std::to_string(ceiling) + ": the smaller"
                                     " of the built ceiling " + std::to_string((long long) MUSE_SEQ_CAP_MAX) +
                                     " and this file's trained context " + std::to_string(c.n_ctx_train) +
                                     "); an un-declared run still reads to the window, so the route refuses the"
                                     " file rather than run outside its verified envelope");
        return;
    }
    const long long ceiling = muse_seq_ceiling(c);
    if (seq_cap > MUSE_EAGER_CAP_MAX && !muse_fused_enabled(c))
        throw std::runtime_error("muse: eager attention is limited to 32768 keys; larger bounds require fused attention");
    if ((long long) seq_cap > ceiling)
        throw std::runtime_error("muse-diag: a declared bound of " + std::to_string(seq_cap) + " keys is above this"
                                 " route's ceiling of " + std::to_string(ceiling) + " (the smaller of the built"
                                 " ceiling " + std::to_string((long long) MUSE_SEQ_CAP_MAX) + " and this file's trained"
                                 " context " + std::to_string(c.n_ctx_train) + "); refused before any upload or sizing");
    if (c.n_swa > 0 && (long long) seq_cap < (long long) c.n_swa)
        throw std::runtime_error("muse-diag: a declared bound of " + std::to_string(seq_cap) +
                                 " keys is below this file's window of " + std::to_string(c.n_swa) +
                                 "; the bound extends how far reads may reach, it never shortens the window");
}

// CTX-4: the numerical proof of the window clamp, run through the ACTUAL attention path (Gemm::attn and the
// k_attn_softmax kernel a Muse block calls), so a mask error is discriminated by values and not by what any stage
// row says about itself. The inputs are synthetic and exact: every key is zero, so every visible score is exactly
// zero and the softmax over the VISIBLE keys is uniform - 1/visible each. A value row carrying a one-hot marker at a
// distinct dimension then reads back in that dimension as exactly that key's share, and a key dropped by the clamp
// or by causality contributes EXACTLY 0.0f - the accumulation of zero terms - so exclusion is proven by an exact
// equality and inclusion by the value matching the marked share. Positions start at 3: the clamp is arithmetic on
// absolute positions, and assuming row 0 is position 0 is exactly the error this probe exists to catch (query row r
// answers position pbase + r; key row j sits at position j - what a decode's nt=1, pbase=P call already means).
// Two calls put the same numbers through the two shapes a block reads with: win = the file's window (a sliding
// block's clamp) and win = 0 (the plain causal path a full-attention block takes). Window positions on the pinned
// file: key 0 is visible at query position 2047 and excluded at 2048 (where key 1 is the new first visible key),
// in both calls; the full call retains key 0 at 2048; the key at position 2049 is future to 2048 and reads as
// exact zero there and as its share at 2049. Shares whose denominators are 2048 or 4 are exact f32 values, so they
// are checked to equality; the 2049/2050-denominator shares are checked with a tiny relative tolerance.
void muse_attn_edge_check(const std::string & model_path, const std::string & out_dir) {
    GGUFFile f;
    f.open(model_path);
    const ModelConfig mc = load_config(f);
    const MuseConfig & c = mc.muse;
    const int window = c.n_swa;
    if (window < 1)
        throw std::runtime_error("muse-diag: the edge probe wants a file that configures a sliding window; this one"
                                 " declares none, so every block is full attention and there is no clamp to prove");
    if (window != 2048)   // the probe's exact shares are written for the file's 2048-key window; anything else is
        throw std::runtime_error("muse-diag: the edge probe's exact shares are written for the file's 2048-key window;"
                                 " this file declares " + std::to_string(window) + " - the probe must be widened deliberately");
    hipStream_t st = nullptr;
    ck(hipStreamCreate(&st), "edge stream");
    // The guard is declared BEFORE the Gemm and outlives it: the stream must be alive when Gemm's destructor runs.
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() { if (s) hipStreamDestroy(s); }
    } sg{st};
    Gemm gemm(st);
    const int HD = c.head_dim > 0 ? c.head_dim : 128, NH = 1, NKV = 1;
    const int pbase = 3;                       // a nonzero query offset; see the note above
    // CTX-5: keys and queries are different extents. Gemm::attn sizes its score and probability tiles with
    // nk = pbase + (last query's nt index + 1) - every query-tile gemm reads key rows 0 .. pbase+nt-1 at FULL
    // width, and causality plus the window are applied afterwards, by softmax writing exact zeros outside
    // [lo, nv). So a query at position q READS key row q whatever the mask says, and the allocation must cover
    // it. Keys therefore span rows 0 .. window+1 (nk = window + 2 = 2050 rows, the last one existing to be
    // future to every checked query), and the queries are the nq = window + 2 - pbase = 2047 rows at offset
    // pbase: their positions run pbase .. pbase + nq - 1 = window + 1 = 2049. Last query row index 2046; last
    // key row read pbase + nq - 1 = 2049 = the last allocated row; the largest read extent pbase + nq = 2050
    // = the allocation, exactly. An nt that ran to window+2 with this pbase would have attn read rows 2050 to
    // 2052 - three rows past any allocation - which is the bug this comment used to be the code for.
    const int nk = window + 2;                 // key/V rows 0 .. window+1, as above
    const int nq = window + 2 - pbase;         // submitted queries at positions pbase .. window+1; pbase + nq = nk
    DevBuf q, kc, vc, aoA, aoB;
    q.alloc((size_t) nq * NH * HD * sizeof(float));
    kc.alloc((size_t) nk * NKV * HD * sizeof(__half));
    vc.alloc((size_t) nk * NKV * HD * sizeof(__half));
    aoA.alloc((size_t) nq * NH * HD * sizeof(float));
    aoB.alloc((size_t) nq * NH * HD * sizeof(float));
    std::vector<float> hq((size_t) nq * NH * HD, 0.5f);                        // nonzero queries: scores are zero because the keys are
    std::vector<__half> hk((size_t) nk * NKV * HD, __float2half(0.0f));        // every key zero: every visible score is exactly 0
    std::vector<__half> hv((size_t) nk * NKV * HD, __float2half(0.0f));
    const size_t vrow = (size_t) NKV * HD;
    hv[0 * vrow + 0] = __float2half(1024.0f);                                  // key 0 marker: dimension 0
    hv[1 * vrow + 1] = __float2half(512.0f);                                   // key 1 marker: dimension 1
    hv[(size_t) (window + 1) * vrow + 2] = __float2half(256.0f);               // the position-window+1 key: dimension 2
    ck(hipMemcpyAsync(q.as<float>(), hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice, st), "edge q upload");
    ck(hipMemcpyAsync(kc.as<__half>(), hk.data(), hk.size() * sizeof(__half), hipMemcpyHostToDevice, st), "edge k upload");
    ck(hipMemcpyAsync(vc.as<__half>(), hv.data(), hv.size() * sizeof(__half), hipMemcpyHostToDevice, st), "edge v upload");
    gemm.attn(q.as<float>(), kc.p, vc.p, nullptr, aoA.as<float>(), nq, pbase, NH, NKV, HD, 1.0f, window);
    ck(hipStreamSynchronize(st), "edge attn sliding");
    gemm.attn(q.as<float>(), kc.p, vc.p, nullptr, aoB.as<float>(), nq, pbase, NH, NKV, HD, 1.0f, 0);
    ck(hipStreamSynchronize(st), "edge attn full");
    std::vector<float> a((size_t) nq * NH * HD), b((size_t) nq * NH * HD);
    ck(hipMemcpyAsync(a.data(), aoA.p, a.size() * sizeof(float), hipMemcpyDeviceToHost, st), "edge read sliding");
    ck(hipMemcpyAsync(b.data(), aoB.p, b.size() * sizeof(float), hipMemcpyDeviceToHost, st), "edge read full");
    ck(hipStreamSynchronize(st), "edge read sync");
    const auto ov = [&](const std::vector<float> & o, int row, int dim) { return o[(size_t) row * NH * HD + dim]; };
    const int r0 = 0, r_w_1 = window - 1 - pbase, r_w = window - pbase, r_w1 = window + 1 - pbase;   // positions w-1, w, w+1
    // mode, query row, dim, expected, exact-zero expectation - each line states one fact about which keys contributed.
    // The expected value MODELS the kernel's fp16 probability rounding (CTX-5.2): softmax stores each probability
    // as __float2half(1/nv) - exact when nv is a power of two, rounded otherwise - and the marked output is that
    // stored probability times the f16 marker, all other V entries zero. Every visible score is exactly 0, so
    // nv = min(nv, win) visible keys share uniformly: rows at positions window-1, window and window+1 see 2048
    // keys sliding (the boundary lifts to keep the window), and full mode sees position+1 keys - 2049 and 2050.
    // The 1e-4 relative check is slack for accumulation order, not for the rounding, which is computed exactly.
    struct EdgeCase { const char * what; const char * mode; int row; int dim; int denom; double marker; bool exact_zero; };
    const std::vector<EdgeCase> cases = {
        {"key0 contributes at row0",                 "sliding", r0,   0, 4,    1024.0, false},
        {"key1 contributes at row0",                 "sliding", r0,   1, 4,     512.0, false},
        {"key0 contributes at q=window-1",           "sliding", r_w_1, 0, 2048, 1024.0, false},
        {"key1 contributes at q=window-1",           "sliding", r_w_1, 1, 2048,  512.0, false},
        {"key0 EXCLUDED at q=window",                "sliding", r_w,  0, 0,        0.0, true},
        {"key1 included as new first key at q=window", "sliding", r_w, 1, 2048,  512.0, false},
        {"future key excluded at q=window",          "sliding", r_w,  2, 0,        0.0, true},
        {"key0 excluded one step further",           "sliding", r_w1, 0, 0,        0.0, true},
        {"key1 excluded one step further",           "sliding", r_w1, 1, 0,        0.0, true},
        {"the future key is visible at its own q",   "sliding", r_w1, 2, 2048,  256.0, false},
        {"full mode matches inside the first window", "full",    r_w_1, 0, 2048, 1024.0, false},
        {"key0 RETAINED at q=window in full mode",   "full",    r_w,  0, 2049, 1024.0, false},
        {"key1 kept at its share in full mode",      "full",    r_w,  1, 2049,  512.0, false},
        {"full mode still masks the future",         "full",    r_w,  2, 0,        0.0, true},
        {"full mode keeps every earlier key at q=window+1", "full", r_w1, 0, 2050, 1024.0, false},
    };
    FILE * tsv = fopen((out_dir + "/muse_attn_edge.tsv").c_str(), "wb");
    if (!tsv) throw std::runtime_error("muse-diag: the edge probe could not write " + out_dir + "/muse_attn_edge.tsv");
    std::string table = "mode\tquery_row\tquery_position\tdim\texpected\tmeasured\tabs_error\tcheck\n";
    int fails = 0;
    std::string first_failure;
    for (const EdgeCase & e : cases) {
        const std::vector<float> & o = e.mode == std::string("sliding") ? a : b;
        const float got = ov(o, e.row, e.dim);
        const double expect = e.exact_zero ? 0.0 : (double) __float2half(1.0f / (float) e.denom) * e.marker;
        const bool ok = e.exact_zero ? (got == 0.0f)
                                     : (std::abs((double) got - expect) <= std::abs(expect) * 1e-4);
        table += std::string(e.mode) + '\t' + std::to_string(e.row) + '\t' + std::to_string(pbase + e.row) + '\t' +
                 std::to_string(e.dim) + '\t' + std::to_string(expect) + '\t' + std::to_string(got) + '\t' +
                 std::to_string(std::abs((double) got - expect)) + '\t' + (ok ? "PASS" : "FAIL") + '\n';
        if (!ok) {
            ++fails;
            if (first_failure.empty())
                first_failure = std::string(e.what) + " [" + e.mode + " q_pos " + std::to_string(pbase + e.row) +
                                " dim " + std::to_string(e.dim) + "]: expected " + std::to_string(expect) +
                                ", measured " + std::to_string(got);
        }
    }
    const size_t written = fwrite(table.data(), 1, table.size(), tsv);
    fclose(tsv);
    if (written != table.size())
        throw std::runtime_error("muse-diag: the edge probe's table could not be written completely");
    fprintf(stderr, "muse-attn-edge: %zu checks through Gemm::attn at window %d, pbase %d, %d key rows, %d queries - %s\n",
            cases.size(), window, pbase, nk, nq, fails == 0 ? "all passed" : "FAILED");
    if (fails != 0)
        throw std::runtime_error("muse-diag: the attention edge probe failed " + std::to_string(fails) + " of " +
                                 std::to_string(cases.size()) + " checks; first failure: " + first_failure);
}

DiagReport muse_diagnostic(const std::string & model_path, const std::vector<int32_t> & tokens,
                           const std::string & out_dir, int n_blocks, int decode_count, int seq_cap) {
    DiagReport R;
    if (tokens.empty()) throw std::runtime_error("muse-diag: no tokens to run");
    // Three routes exist and all three are named here, because a value in between would silently run a chain nobody
    // has reviewed: 1 is the accepted block-0 bring-up whose rung bytes are evidence, 4 is the short prefill through
    // blocks 0, 1, 2 and 3 (the first block whose attention class is different), and MUSE_BLOCKS_FULL is the full
    // depth of the verified model, which is also the only route that reaches the logits head. Anything else is
    // refused with the values that do work, not rounded to the nearest one.
    if (n_blocks != 1 && n_blocks != 4 && n_blocks != MUSE_BLOCKS_FULL)
        throw std::runtime_error("muse-diag: n_blocks must be 1 (block 0 only, the accepted bring-up), 4 (blocks 0-3"
                                 " in series) or " + std::to_string(MUSE_BLOCKS_FULL) + " (every block of a file that"
                                 " declares that many, then the logits head); got " + std::to_string(n_blocks));

    GGUFFile f;
    f.open(model_path);
    const ModelConfig mc = load_config(f);
    if (mc.arch != Arch::GLIMMER)
        throw std::runtime_error("muse-diag: " + f.arch() + " is not muse-glimmer; this diagnostic has no other arch");
    const MuseConfig & c = mc.muse;
    const int T = (int) tokens.size(), E = c.n_embd;
    const int64_t QD = c.q_dim(), KVD = c.kv_dim();
    for (int32_t t : tokens)
        if (t < 0 || t >= c.n_vocab)
            throw std::runtime_error("muse-diag: token id " + std::to_string(t) + " is outside the vocabulary " +
                                     std::to_string(c.n_vocab));
    // The pattern claim is checked here, before the device record, the stream, a single weight upload or a single
    // launch. If this file's blocks are not the blocks the route is written for, the cheapest honest outcome is a
    // run that stops immediately and quotes the pattern, not one that writes stage files for the wrong blocks.
    expect_pattern(c, n_blocks);

    // The full-depth route is written for one specific model depth, and the file itself decides whether it is that
    // model: `n_layer` comes from block_count and config.cpp already refused a block_count that disagrees with the
    // stored tensor blocks. A shallower file must be refused here, before an upload or a launch, rather than run to
    // its end and reported as "the logits of the 52-layer model". The head tensors are named and shaped here for the
    // same reason: the tail multiplies output.weight and weights its final norm by output_norm.weight, so a file
    // without either, or with a head that is not [n_embd x n_vocab], cannot produce a comparison against the
    // reference's logits table at all. Everything the shorter routes need was already enough for them; this route
    // states its own requirements instead of inheriting theirs.
    const bool full = (n_blocks == MUSE_BLOCKS_FULL);
    // The cached pass needs a first greedy token, and only the route that reaches the logits has one. Asked for on a
    // shorter route the honest answer is a refusal naming what is missing: those routes stop before the head, so
    // "the token this run would take next" does not exist yet, and inventing an input from a hidden state would be a
    // different experiment from the one this option says it runs.
    if (decode_count != 0 && !full)
        throw std::runtime_error("muse-diag: the cached greedy pass was asked for on a route that never reaches the"
                                 " logits head, so there is no first greedy token to feed in; it requires --blocks " +
                                 std::to_string(MUSE_BLOCKS_FULL));
    // A count is a count, not a mode flag: 0 means the pass does not run (the caller should not have set it), and a
    // negative one would size the cache below the prefill and turn every later row count into a coincidence. The
    // refusal is cheap, says which, and runs before the device record like everything else in this preamble.
    if (decode_count < 0)
        throw std::runtime_error("muse-diag: the cached-step count is " + std::to_string(decode_count) +
                                 "; the option runs a positive number of single-token steps or it does not run");
    if (full) {
        if (c.n_layer != MUSE_BLOCKS_FULL)
            throw std::runtime_error("muse-diag: the full-depth route runs " + std::to_string(MUSE_BLOCKS_FULL) +
                                     " blocks and this file declares " + std::to_string(c.n_layer) +
                                     "; refusing to call a shorter run full-depth logits");
        const TensorInfo * ow = f.find("output.weight");
        if (!ow)
            throw std::runtime_error("muse-diag: the full-depth route needs the untied head tensor output.weight and"
                                     " this file has none (a tied-embedding head would have to be dequantised on the"
                                     " host, which is a different run than the one this route is written for)");
        if (ow->n_dims < 2 || ow->ne[0] != c.n_embd || ow->ne[1] != c.n_vocab)
            throw std::runtime_error("muse-diag: output.weight must be [n_embd x n_vocab] = [" +
                                     std::to_string(c.n_embd) + ", " + std::to_string(c.n_vocab) + "] to produce the"
                                     " logits the comparison is written against; this file's output.weight is [" +
                                     std::to_string(ow->ne[0]) + ", " + std::to_string(ow->ne[1]) + "]");
        const TensorInfo * on = f.find("output_norm.weight");
        if (!on || on->n_dims != 1 || on->ne[0] != c.n_embd)
            throw std::runtime_error("muse-diag: the full-depth route weights its final norm by output_norm.weight of"
                                     " exactly n_embd entries (muse-glimmer.cpp:168 passes it to build_norm), and this"
                                     " file does not carry one");
        // Counted from the file's own pattern, never asserted: "all 52 layers" for this architecture means the rotary
        // windowed class and the full-attention NoPE class in whatever split the metadata states, and a reader of the
        // run record should see the split the file gave, not the split the route assumed.
        R.pattern = std::to_string(c.n_layer) + " blocks: " + std::to_string(c.n_swa_layers()) +
                    " windowed-with-rope, " + std::to_string(c.n_full_layers()) +
                    " full-attention NoPE, counted from " + (c.is_swa.size() ? "the file's is_swa array" : "no array");
    }

    // The greedy loop's bounds, all of them BEFORE the KV is sized or a byte of it allocated. The count itself is
    // positive (checked above, and the tool refuses non-numeric text before this call exists); the prompt-plus-count
    // sum is taken in long long so no wrap can disguise a too-long sequence as a short one; and the LAST step's key
    // row - prompt plus steps, because attention in the final step reads every row written before it - must stay
    // inside the window the file configures. b_validate checks the same inequality per windowed block at run time,
    // and would stop the run at the block that first reads too many keys; checking it here turns an over-long request
    // into a refusal that names its own numbers before a single weight is uploaded. Exactly-window (sum == n_swa) is
    // accepted, matching b_validate's `>`; one past it is refused, not truncated and never wrapped.
    muse_check_bound(c, seq_cap);   // sign, ceiling, trained-context and never-shortens rules: one rule, every entry
    if (seq_cap > MUSE_EAGER_CAP_MAX)
        throw std::runtime_error("muse diagnostic uses eager attention and is limited to 32768 keys");
    const long long run_bound = seq_cap > 0 ? (long long) seq_cap : (long long) c.n_swa;
    {
        const long long total_keys = (long long) T + (long long) decode_count;
        if (total_keys > (long long) 2147483647)
            throw std::runtime_error("muse-diag: " + std::to_string(T) + " prompt tokens + " +
                                     std::to_string(decode_count) + " cached steps overflow a position count");
        const int n_windowed = c.n_swa_layers();
        if (n_windowed > 0 && c.n_swa > 0 && total_keys > run_bound)
            throw std::runtime_error(std::string(muse_blk_gap_window) + ": the LAST step of this run would read " +
                                     std::to_string(total_keys) + " keys (prompt " + std::to_string(T) + " + " +
                                     std::to_string(decode_count) + " steps) against this run's bound of " +
                                     std::to_string(run_bound) + " (window " + std::to_string(c.n_swa) +
                                     "); the request is refused before the KV is sized");
    }

    DeviceCaps caps = device_caps();
    if (!caps.found()) throw std::runtime_error("muse-diag: no device record: " + caps.error);
    R.device_index = caps.index;
    R.device_name = caps.name;
    R.device_bdf = caps.bdf;
    R.device_arch = caps.arch;
    R.device_target = caps.target;
    R.matrix_units = caps.matrix;
    R.tokens = T;

    hipStream_t st = nullptr;
    ck(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream create");
    // the stream must outlive the Gemm and every buffer that feeds it, including on the throw path: a guard declared
    // here is destroyed last, and Gemm's own destructor runs while the stream is still alive
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() { if (s) (void) hipStreamDestroy(s); }
    } stream_guard{st};

    // The tensors that go on the card. For the two shorter routes they are the blocks in range and nothing else: 0 for
    // the accepted bring-up, 0..3 for the short prefill, because uploading all 52 blocks to measure a four-block
    // prefill would put the model's whole weight set on the card to read fifteen tensors, and a run that cannot
    // allocate is less useful than one that states which block it stopped at. The full-depth route has no such choice:
    // it runs every block, so every block's matrices go up, plus the two head tensors its tail multiplies and weights
    // with - output.weight as a v4 matrix and output_norm.weight as an fp32 array, the same two kinds every block's
    // own norms and projections already use, so the head needs no upload path of its own. The set is still decided per
    // tensor name: matrices of an in-range block go up in v4 layout, that block's norms go up as fp32 arrays (they are
    // not matrices and are not skipped, which is what model.h's "others with n_dims <= 2 become fp32 arrays" clause
    // means for them), and everything else is skipped outright. For n_blocks == 1 the two predicates accept and reject
    // exactly the names the previous blk.0-prefix test did, which is checked against the selected file's own list.
    auto in_blk = [&](const std::string & n) { const int L = blk_layer(n); return L >= 0 && L < n_blocks; };
    auto is_norm = [](const std::string & n) { return n.find("norm") != std::string::npos; };
    const TensorInfo & emb = f.at("token_embd.weight");
    Weights w;
    w.load(f,
           [&](const TensorInfo & t) {
               if (full && t.name == "output.weight") return true;      // the head is multiplied like any other matrix
               return in_blk(t.name) && t.n_dims >= 2 && !is_norm(t.name);
           },
           [&](const TensorInfo & t) {
               if (t.name == "token_embd.weight") return true;          // looked up on the host, never uploaded
               if (in_blk(t.name)) return false;
               if (full && (t.name == "output.weight" || t.name == "output_norm.weight")) return false;
               return true;                                             // incl. the head on the two shorter routes
           },
           false);

    // Every matrix every block in this run multiplies, in the order the blocks read them, each with the reason this
    // engine can or cannot execute it. The list is assembled for the whole run first, so a four-block route states
    // a missing kernel in block 3 before it has run a single launch - the same "say it before you need it" property
    // the one-block run already had, extended to the blocks it now walks. The first four entries of each block's
    // eight are the projection rungs; the rest are what the attention and FFN tails need.
    std::vector<std::string> mats;
    for (int L = 0; L < n_blocks; ++L) {
        const std::vector<std::string> one = muse_block_matrices(L);
        mats.insert(mats.end(), one.begin(), one.end());
    }
    // The head joins the list on the route that multiplies it, for the same reason the blocks' own matrices are all
    // listed before the first launch: output.weight is [6656 x 202048] and the largest single multiply in the run, so
    // "this engine has no prefill kernel for that type/shape" must be said before five dozen blocks have run, not
    // after them. matrix_kernel_gap answers it from the same table the serving path uses.
    if (full) mats.push_back("output.weight");
    for (const std::string & n : mats) {
        const TensorInfo * t = f.find(n);
        DiagMatrix dm;
        dm.name = n;
        if (!t) {
            dm.type = "not-in-file";
            dm.layout = "-";
            dm.kernel_gap = muse_blk_gap_tensor;
            R.matrices.push_back(dm);
            continue;
        }
        dm.type = ggml_type_name(t->type);
        dm.layout = "v4 matrix";
        dm.kernel_gap = matrix_kernel_gap(*t);
        const DevMat * m = w.find_mat(n);
        if (!m) {
            dm.kernel_gap = dm.kernel_gap.empty() ? std::string(muse_blk_gap_matrix) : dm.kernel_gap;
        } else {
            dm.int8_path = Gemm::int8_path(*m);
        }
        R.matrices.push_back(dm);
    }

    // The head is the one matrix in this run that no earlier route ever multiplied, and the largest one in it. A
    // "no kernel for this type at this shape" found after 52 blocks have run is a run thrown away, and one found at
    // the multiply itself would surface as a device error instead of what it is: an engine coverage gap. Answer it
    // here, from the same table the serving path consults, so the run says the same thing the engine would have said
    // when it came to use the kernel - before the blocks, not after them.
    if (full) {
        for (const DiagMatrix & dm : R.matrices) {
            if (dm.name != "output.weight" || dm.kernel_gap.empty()) continue;
            throw std::runtime_error("muse-diag: the head matrix output.weight (" + dm.type + ", " + dm.layout +
                                     ") has no kernel on this engine: " + dm.kernel_gap +
                                     "; the full-depth route cannot produce logits without it, and no block ran");
        }
    }

    // CTX-6: the room question is asked BEFORE this route's first big device allocation - six T-sized buffers and
    // the projection scratch below are exactly what a card that cannot hold the run should never see. The weights
    // are host-side and loaded before this point, so the card's answer is still the honest one for the run ahead.
    // The KV term is asked for when the route will retain one (decode_count > 0: prefill then greedy decode);
    // with kv_rows 0 the check still covers both logits buffers the head will size on the prefill-only route too.
    muse_check_room(c, decode_count > 0 ? (long long) T + (long long) decode_count : 0LL, T, "this measured run");

    // the buffer names carry what they hold, so a stage cannot silently read the wrong one: `x` is the raw embedding
    // rows and `embd_norm` is the unweighted norm output, which is also block 0's residual input
    DevBuf x, embd_norm, q, k, v, g;
    x.alloc((size_t) T * E * 4);
    embd_norm.alloc((size_t) T * E * 4);
    q.alloc((size_t) T * QD * 4);
    k.alloc((size_t) T * KVD * 4);
    v.alloc((size_t) T * KVD * 4);
    g.alloc((size_t) T * QD * 4);

    std::vector<float> host((size_t) T * E);
    for (int i = 0; i < T; ++i) embed_row(f, emb, tokens[i], host.data() + (size_t) i * E);
    ck(hipMemcpyAsync(x.p, host.data(), (size_t) T * E * 4, hipMemcpyHostToDevice, st), "upload embedding rows");

    StageRow row;
    row.seq_id = 0;
    row.pos_first = 0;
    row.pos_last = T - 1;
    row.dtype = "f32";

    {
        StageRow s = row;
        s.name = "embd";
        s.op = "GET_ROWS";
        s.ne = { E, T, 1, 1 };
        s.inputs = "token_embd.weight(" + std::string(ggml_type_name(emb.type)) + "),inp_tokens";
        s.bytes = (long long) host.size() * 4;
        s.fnv64 = fnv64(host.data(), host.size() * sizeof(float));
        s.file = out_dir + "/01_embd.f32.bin";
        write_stage(s.file, host.data(), host.size());
        R.stages.push_back(s);
    }

    k_m_rmsnorm_u<<<T, 256, 0, st>>>(x.as<float>(), embd_norm.as<float>(), E, c.eps);
    ck(hipGetLastError(), "unweighted embedding norm launch");
    ck(hipStreamSynchronize(st), "unweighted embedding norm");
    {
        StageRow s = row;
        s.name = "embd_norm";
        s.op = "RMS_NORM";
        s.ne = { E, T, 1, 1 };
        s.inputs = "embd,eps=" + std::to_string(c.eps) + ",unweighted";
        s.bytes = (long long) T * E * 4;
        ck(hipMemcpyAsync(host.data(), embd_norm.p, (size_t) T * E * 4, hipMemcpyDeviceToHost, st), "read embd_norm");
        ck(hipStreamSynchronize(st), "read embd_norm");
        s.fnv64 = fnv64(host.data(), (size_t) T * E * sizeof(float));
        s.file = out_dir + "/02_embd_norm.f32.bin";
        write_stage(s.file, host.data(), (size_t) T * E);
        R.stages.push_back(s);
    }

    const float * an = w.vec("blk.0.attn_norm.weight");
    if (!an) throw std::runtime_error("muse-diag: blk.0.attn_norm.weight was not uploaded as an fp32 array");
    // block 0's input is the embedding-norm output, and that same tensor is also the block's residual input (the
    // reference sets inpL to the normed embedding at muse-glimmer.cpp:69-70, then inpSA = inpL per block). Reading the
    // raw `x` here would compute a different function than the declared inputs claim.
    DevBuf normed;
    normed.alloc((size_t) T * E * 4);
    k_m_rmsnorm<<<T, 256, 0, st>>>(embd_norm.as<float>(), an, normed.as<float>(), E, c.eps);
    ck(hipGetLastError(), "block 0 attn_norm launch");
    ck(hipStreamSynchronize(st), "block 0 attn_norm");
    {
        StageRow s = row;
        s.name = "attn_norm";
        s.op = "RMS_NORM";
        s.layer = 0;
        s.ne = { E, T, 1, 1 };
        s.inputs = "embd_norm,blk.0.attn_norm.weight,eps=" + std::to_string(c.eps);
        s.bytes = (long long) T * E * 4;
        ck(hipMemcpyAsync(host.data(), normed.p, (size_t) T * E * 4, hipMemcpyDeviceToHost, st), "read attn_norm");
        ck(hipStreamSynchronize(st), "read attn_norm");
        s.fnv64 = fnv64(host.data(), (size_t) T * E * sizeof(float));
        s.file = out_dir + "/03_attn_norm.f32.bin";
        write_stage(s.file, host.data(), (size_t) T * E);
        R.stages.push_back(s);
    }

    Gemm gemm(st);
    gemm.begin();
    struct { const char * stage, * weight; DevBuf * dst; int64_t n; } proj[] = {
        { "Qcur", "blk.0.attn_q.weight",   &q, QD },
        { "Kcur", "blk.0.attn_k.weight",   &k, KVD },
        { "Vcur", "blk.0.attn_v.weight",   &v, KVD },
        { "gate", "blk.0.attn_gate.weight", &g, QD },
    };
    std::vector<float> out(host.size());
    for (auto & p : proj) {
        gemm.run(w.mat(p.weight), normed.as<float>(), E, p.dst->as<float>(), p.n, T);
        ck(hipStreamSynchronize(st), "projection");
        StageRow s = row;
        s.name = p.stage;
        s.op = "MULMAT";
        s.layer = 0;
        s.ne = { p.n, T, 1, 1 };
        s.inputs = std::string("attn_norm,") + p.weight;
        s.bytes = (long long) T * p.n * 4;
        ck(hipMemcpyAsync(out.data(), p.dst->p, (size_t) T * p.n * 4, hipMemcpyDeviceToHost, st), "read projection");
        ck(hipStreamSynchronize(st), "read projection");
        s.fnv64 = fnv64(out.data(), (size_t) T * p.n * sizeof(float));
        s.file = out_dir + "/" + std::string(R.stages.size() < 9 ? "0" : "") + std::to_string(R.stages.size() + 1) +
                 "_" + p.stage + ".f32.bin";
        write_stage(s.file, out.data(), (size_t) T * p.n);
        R.stages.push_back(s);
    }

    ck(hipStreamSynchronize(st), "projections complete");

    // The chain. Block 0 finishes here - QK-norm, rotary, causal attention with the gate, the output projection,
    // the post-attention norm and residual, the normalized SwiGLU, the post-FFN norm and the final residual -
    // through the shared block code in muse_block.hip, entering through the tail and not through the head because
    // rungs 01 to 07 above are accepted evidence whose bytes must not move: recomputing attn_norm and the four
    // projections would re-round them. Every block after it enters through the head - its attn_norm and its four
    // projections have never been on the card, so there is no rung of block 1, 2 or 3 to preserve - and then the
    // same tail. One attention tail and one FFN tail for all four blocks is the point: a windowed-with-rope block
    // and a full-attention NoPE block cannot quietly take different arithmetic because they are the same code, run
    // with a different layer.
    //
    // Absolute positions: HOST storage, length T, contiguous from zero for the documented short batch, and SHARED by
    // every block in the chain - each block rotates its own Q and K by the token's ORIGINAL absolute position, never
    // by a within-block index, because the tokens never move. muse_block_tail uploads the vector to the device on
    // this same stream before either rotary launch, so nothing here hands a host pointer to a kernel (B0-2). The
    // eighth initializer below is that host vector; the block's own field is named pos_host so the distinction
    // cannot be lost at a glance.
    std::vector<int64_t> pos((size_t) T);
    for (int i = 0; i < T; ++i) pos[(size_t) i] = i;   // absolute positions 0..T-1
    DiagStageReporter rep(R, out_dir, st, row);

    // `hid` is the hidden state the next block reads, and it is always the tensor the previous block PRODUCED on the
    // card: embd_norm for block 0 (the reference's inpL for the first block, muse-glimmer.cpp:69-70) and block L-1's
    // l_out for every block after. Nothing recomputes the embedding to feed a later block, and nothing reads a
    // stage FILE back in: the chain is device pointer to device pointer. Both of a block's uses of it are that one
    // tensor, because each block's inpSA is its own inpL (muse-glimmer.cpp:83) - block 3 reads block 2's output as
    // its projections' input AND as its residual addend.
    //
    // Each block reads the buffer its predecessor produced and writes into the OTHER of two alternating buffers, which
    // is what lets 52 blocks run without 52 hidden states alive at once (each is T x 6656 f32, so a retained one per
    // block would hold ~133 MB on the card for numbers nothing after the run reads). Alternating is safe here and the
    // reason is worth stating because the failure mode is silent: a block reads its input twice over - as the
    // projections' input and as the residual addend - and the buffer being overwritten belonged to the block two
    // steps back, whose every stage readback already ended in hipStreamSynchronize inside the reporter before that
    // block returned. Handing the SAME buffer to one block as both input and output would still be wrong, because
    // muse_block_tail allocates l_out and DevBuf::alloc releases what the buffer held: the addend would be freed
    // while the add is reading it. The head's five buffers are per-iteration locals and outlive the tail call that
    // reads them.
    //
    // `in_name` is the same route decision as `suffix_stages`, from the same integer: a row that consumes the block's
    // input names the row that produced it (embd_norm for block 0, l_out-<n-1> after that) instead of naming a
    // placeholder. Left unset for the one-block route, whose archived table is evidence and said `block_in`.
    DevBuf * hid = &embd_norm;
    std::string hid_name = "embd_norm";
    DevBuf chain[2];
    int flip = 0;
    // The full-depth checkpoint grid - stated once, in grid_saves, so a cached step recorded after this pass keeps the
    // same blocks rather than a different set that cannot be compared block for block.
    if (full) {
        rep.save = [n_blocks](const std::string & name, int layer) { return grid_saves(name, layer, n_blocks); };
    }
    // Retained KV, for the route that asked for it. Sized at T + K rows per layer: the T rows this prefill writes and
    // the K rows the greedy loop appends, one per step. One row is n_head_kv*head_dim f16 = 256 halves = 512 bytes,
    // so a full-depth run at 97 rows retains 52 x 2 x 97 x 256 x 2 = 5,165,056 bytes (4.93 MiB) and one at 104 rows
    // retains 52 x 2 x 104 x 256 x 2 = 5,537,792 bytes (5.28 MiB), on a card with gigabytes free - which is why a
    // ring or a paged cache is not worth writing today. The window bound above caps the total rows at the same
    // number the first windowed block's own attention test enforces, so sizing for prompt-plus-count is sizing for
    // the largest sequence this route is willing to run at all, and b_validate still refuses a windowed block whose
    // keys pass its window rather than letting an undersized cache stand in for a mask.
    //
    // Attaching it changes no arithmetic: the same pack kernel writes the same f16 rows at offset 0 of a longer buffer,
    // and Gemm::attn reads the same rows it always read. What changes is only whether those bytes outlive the call.
    // That is why the accepted one-block, four-block and 52-block routes are untouched by this patch - they pass a null
    // cache and take the scratch route - and why a retained run's stage table says `cache=per-layer-retained-f16` on
    // every attention row instead of the `per-call-scratch` text the accepted tables carry.
    MuseKvCache kv;
    const bool retain = decode_count > 0;   // already restricted to the full-depth route, and to a positive count
    // (CTX-6: the room question this line used to ask moved to the top of the run, before the first allocation.)
    if (retain) {
        kv.init(n_blocks, (int) ((long long) T + (long long) decode_count), (int) KVD);
        R.kv_bytes = kv.bytes();
    }
    for (int layer = 0; layer < n_blocks; ++layer) {
        MuseBlockCtx bc{ &c, &w, &gemm, st, layer, T, 0, pos.data(), "consecutive-pairs" };
        // The naming rule and the route are the same integer, which is the point: a one-block run writes the
        // unsuffixed rows and files the accepted bring-up already wrote, and a chain suffixes them so fifteen stages
        // per block stay attributable. Nothing here can produce a four-block run that names its rows like a one-block
        // run, because both come from n_blocks.
        bc.suffix_stages = (n_blocks > 1);
        if (bc.suffix_stages) bc.in_name = hid_name;
        // This pass is the prefix. It fills the cache it hands to the step that reads it, and its own names keep the
        // empty suffix, so its rows are the ones every accepted comparison already points at.
        bc.kv = retain ? &kv : nullptr;
        // The bound THIS run declared: 0 keeps the accepted one-window refusal, non-zero is the sized bound the
        // windowed blocks clamp to per query (b_validate and k_attn_softmax), stated in each clamped row's own text.
        bc.seq_cap = seq_cap;
        DevBuf * out = &chain[flip];
        if (layer == 0) {
            muse_block_tail(bc, q, k, v, g, *hid, *out, &rep);
        } else {
            DevBuf nm, pq, pk, pv, pg;
            muse_block_head(bc, *hid, nm, pq, pk, pv, pg, &rep);
            muse_block_tail(bc, pq, pk, pv, pg, *hid, *out, &rep);
        }
        R.blocks.push_back(block_fact(layer, c, hid_name));
        hid = out;
        hid_name = "l_out-" + std::to_string(layer);   // the row name the next block's input is recorded under
        flip ^= 1;
    }

    ck(hipStreamSynchronize(st), "block chain complete");

    // ---- the logits head: full depth only ---------------------------------------------------------------
    // The trunk ends where the pinned reference says it ends, and the head's order is the reference's own, read from
    // muse-glimmer.cpp rather than from a summary of it: build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1) at
    // :168 - WEIGHTED, because the weight is the second argument, which is how attn_norm (:86), the QK norms (:98-99)
    // and ffn_norm (:142) all pass theirs, and why the embedding norm at :70 passes nullptr and is unweighted - then
    // build_lora_mm(model.output, cur) at :173, then ggml_scale(cur, f_logit_scale) at :174, then the softcap at
    // :176-180. Nothing else: no second scale, no shift, no re-normalisation.
    //
    // That order now exists once, in run_head, and this is where its output is filed, so the prefill's row names, file
    // paths and note text are the ones the accepted 52-block run wrote. A non-finite logit is a failure in its own
    // right, not a caveat: the value a sample would draw from it is meaningless, and a zero exit status must not be
    // able to carry one through.
    if (!full) return R;

    const std::string last_file = out_dir + "/logits_p" + std::to_string(T - 1) + ".f32.bin";
    HeadOut pre = run_head(R, rep, gemm, w, f, c, *hid, T, 0, "l_out-" + std::to_string(n_blocks - 1), "",
                           out_dir + "/logits_precap.f32.bin", out_dir + "/logits.f32.bin", last_file, st);
    R.logits_file = out_dir + "/logits.f32.bin";
    R.logits_precap_file = out_dir + "/logits_precap.f32.bin";
    R.logits_last_file = last_file;
    R.logits_bytes = pre.bytes;
    R.logits_fingerprint = pre.fingerprint;
    R.logit_rows = std::move(pre.rows);
    R.logit_top5 = std::move(pre.top5);
    R.logits_note = std::move(pre.note);
    // The prefill's capped values are on disk and summarised in the rows above, so holding another 77 MB of host memory
    // through the step below buys nothing. Dropping it here also means the step cannot read the prefill's logits by
    // accident: `pre.last_top1` is the only thing carried forward, and it is one integer.
    std::vector<float>().swap(pre.lg);

    // ---- a bounded greedy loop at absolute positions T .. T+K-1, through the state the prefill retained ---------
    //
    // Everything above ran T positions and left each layer's K and V on the card. This runs K single-token steps:
    // step 1 feeds the id THIS run's own capped logits rank first at position T-1, and every later step feeds the id
    // the PREVIOUS step of this loop ranked first - the loop reads its own output, which is the whole difference
    // from replaying a recorded sequence. Step k runs at absolute position T+k-1, reads T+k-1 retained keys, and
    // appends its own row at every layer. Nothing already run is re-run: each projection in a step multiplies one
    // row, each attention call reads keys of which the step computed exactly one, and every row the pass records is
    // named `-dec` (the LAST step), `-dec1` (the first step, only when K > 1) or `-dec<k>` (middle steps, rows
    // recorded with their extents and inputs, values not written). A count of 1 takes the else-of-every `K > 1`
    // branch, which is the accepted single-step route: same suffix, same files, same checks, same table.
    //
    // The ids come from this run rather than from a reference capture because the loop has to be able to prove what
    // it fed: all K consumed ids, in order, also land in decode_generated_ids.txt, so the full native recompute of
    // the SAME sequence - the decisive comparison, and one that needs no reference at all - is fed ids THIS run
    // states rather than ids copied out of a log by hand.
    if (decode_count == 0) return R;

    {
        const int K = decode_count;
        R.decode_ran = true;
        R.decode_steps = K;

        // One set of per-step buffers for all K steps. The block code re-allocates every output buffer it is given,
        // so declaring the step's scratch ONCE and handing the same objects to every step keeps the pass' whole
        // device footprint at one step's size - nothing here grows with K. dchain survives between the blocks of a
        // step for the reason the prefill's chain gives: a block reads its predecessor's buffer while writing the
        // other, and DevBuf::alloc releases what a buffer held, so neither may be re-allocated mid-chain.
        DevBuf demb, demb_norm, dchain[2];
        int32_t fed = pre.last_top1;    // step 1's token: the prefill head's own choice, from its own capped logits
        std::vector<int32_t> fed_ids;   // the K consumed ids, in the order they were fed
        HeadOut last_ho;                // the final step's rows and five-deep ranking, kept after the loop
        for (int step = 1; step <= K; ++step) {
            const int dp = T + step - 1;    // absolute position this step's token runs at
            const int32_t dtok = fed;       // step 1: the prefill's top-1; step k: step k-1's own top-1
            fed_ids.push_back(dtok);
            // Names and retained bytes per step: the LAST step's rows carry `-dec` (its logits are the pass' final
            // prediction, the file a recomputation's matching row is compared against), the FIRST step of a
            // multi-step run carries `-dec1` (so its numbers can be put against a single-step run's `-dec` bytes at
            // the same position, which settles whether a longer cache is invisible to the step), and middle steps
            // carry `-dec<k>` with values unwritten - K vocabulary dumps per run would be size no comparison has
            // been written against. The single-step route hits none of the multi-step branches.
            const bool is_last = (step == K);
            const bool keep_bytes = is_last || (K > 1 && step == 1);
            const std::string sfx = is_last ? std::string("-dec") : (std::string("-dec") + std::to_string(step));
            R.decode_pos = dp;              // the loop's report names are the LAST step's; every step is in decode_trace
            R.decode_token = dtok;

            // The position vector this step's rotary reads: ONE entry, holding the token's ORIGINAL absolute
            // position T+k-1, never a within-batch index (BL-34 is the gap that made this a rule). muse_block_tail
            // uploads the host vector on the run's stream before either rotary launch, so no kernel is handed a
            // host pointer.
            const int64_t dpos_one = (int64_t) dp;

            // The new token's input is its embedding row, read out of the model file the way the prefill read its T
            // rows and uploaded on the same stream, then put through the same UNWEIGHTED norm the reference applies
            // to embeddings (muse-glimmer.cpp:69-70, weight nullptr) and no other. It is recorded because it is the
            // first place a cached step could have gone wrong silently: re-embedding the prompt would have looked
            // like the same code with a different row count, and `embd-dec` says one row. Its inputs column names
            // where the id came from, which for every step after the first is this loop's own previous head.
            demb.alloc((size_t) E * 4);
            demb_norm.alloc((size_t) E * 4);
            {
                std::vector<float> hrow((size_t) E);
                embed_row(f, emb, dtok, hrow.data());
                ck(hipMemcpyAsync(demb.p, hrow.data(), (size_t) E * 4, hipMemcpyHostToDevice, st), "upload decode embedding");
                ck(hipStreamSynchronize(st), "upload decode embedding");
            }

            StageRow drow;
            drow.seq_id = 0;
            drow.pos_first = dp;
            drow.pos_last = dp;
            drow.dtype = "f32";
            DiagStageReporter drep(R, out_dir, st, drow);
            // The same checkpoint grid as the prefill, with the same blocks, for the steps whose bytes are kept: a
            // step that saved a different set of layers could not be put against the pass that built the cache it
            // read. Middle steps record their rows and write nothing - every row still states what ran, at what
            // extent, on which inputs.
            if (keep_bytes) drep.save = rep.save;
            else drep.save = [](const std::string &, int) { return false; };

            k_m_rmsnorm_u<<<1, 256, 0, st>>>(demb.as<float>(), demb_norm.as<float>(), E, c.eps);
            ck(hipGetLastError(), "decode embedding norm launch");
            ck(hipStreamSynchronize(st), "decode embedding norm");
            drep.stage("embd" + sfx, "GET_ROWS", -1, { E, 1, 1, 1 },
                       "token_embd.weight(" + std::string(ggml_type_name(emb.type)) +
                           "),one token id " + std::to_string(dtok) + " at absolute position " + std::to_string(dp) +
                           ",taken-from=" + (step == 1
                                                 ? "this-run's-logits-top1-at-position-" + std::to_string(T - 1)
                                                 : "cached-step-" + std::to_string(step - 1) + "-logits-top1-at-position-" +
                                                       std::to_string(dp - 1)),
                       demb.as<float>(), (long long) E);
            drep.stage("embd_norm" + sfx, "RMS_NORM", -1, { E, 1, 1, 1 },
                       "embd" + sfx + ",eps=" + std::to_string(c.eps) +
                           ",unweighted,reference-cb-name=inpL(muse-glimmer.cpp:69-70)",
                       demb_norm.as<float>(), (long long) E);

            // Every block of every step enters through the head, including block 0: the accepted rungs 01-07 belong
            // to the prefill's block 0 and are not touched by anything below, so there is no rung whose bytes a head
            // pass would re-round. One ctx per block carries the layer, so the pattern flags that decided rotary and
            // the mask for the prefill decide them again here - the same 52-layer pattern, a layer at a time, one
            // token at a time, pbase grown to the rows this step sees.
            int dflip = 0;
            DevBuf * dhid = &demb_norm;
            std::string dhid_name = "embd_norm" + sfx;
            R.decode_blocks.clear();   // the report carries ONE step's chain (the last), and decode_note says so
            for (int layer = 0; layer < n_blocks; ++layer) {
                MuseBlockCtx bc{ &c, &w, &gemm, st, layer, 1, dp, &dpos_one, "consecutive-pairs" };
                bc.suffix_stages = true;
                bc.stage_suffix = sfx;
                bc.in_name = dhid_name;
                bc.kv = &kv;   // every row written before this step, at every layer; this block appends row dp
                bc.seq_cap = seq_cap;
                DevBuf dn, dq, dk, dv, dg;
                DevBuf * out = &dchain[dflip];
                muse_block_head(bc, *dhid, dn, dq, dk, dv, dg, &drep);
                muse_block_tail(bc, dq, dk, dv, dg, *dhid, *out, &drep);
                R.decode_blocks.push_back(block_fact(layer, c, dhid_name));
                dhid = out;
                dhid_name = muse_blk_stage_name(bc, "l_out");   // the name the NEXT row's input is recorded under
                dflip ^= 1;
            }
            ck(hipStreamSynchronize(st), "cached step complete");

            // The head runs for EVERY step, because the loop's next input is this head's argmax; its FILES are
            // written only for the steps whose bytes are kept (empty paths tell run_head to record the row, with the
            // hash it really computed, and write nothing).
            const std::string pre_file = (is_last ? out_dir + "/logits_precap-dec.f32.bin"
                                                  : (keep_bytes ? out_dir + "/logits_precap-dec1.f32.bin"
                                                                : std::string()));
            const std::string cap_file = (is_last ? out_dir + "/logits-dec.f32.bin"
                                                  : (keep_bytes ? out_dir + "/logits-dec1.f32.bin"
                                                                : std::string()));
            HeadOut ho = run_head(R, drep, gemm, w, f, c, *dhid, 1, dp, dhid_name, sfx, pre_file, cap_file, "", st);

            // The trace line for this step: its ordinal, its absolute position, the id it was FED, the id it chose
            // NEXT, and how far ahead that choice was. This is the loop's ordered result as one small table - one
            // line per step, no vocabulary dump - and the margin is the row's own margin number, not a fresh one.
            // Written, and fed forward, while `ho` is still whole: the scalars would survive a memberwise move,
            // but a trace that cannot care about ordering is the only kind worth writing next to a move.
            char line[128];
            std::snprintf(line, sizeof line, "%d\t%d\t%d\t%d\t%.9g", step, dp, (int) dtok, (int) ho.last_top1,
                          ho.last_margin);
            R.decode_trace.push_back(line);
            fed = ho.last_top1;   // the loop feeding itself: step k+1 consumes step k's own capped argmax

            if (is_last) last_ho = std::move(ho);
            else R.decode_logit_rows.insert(R.decode_logit_rows.end(), ho.rows.begin(), ho.rows.end());
        }

        R.decode_logit_rows.insert(R.decode_logit_rows.end(), last_ho.rows.begin(), last_ho.rows.end());
        R.decode_top5 = std::move(last_ho.top5);
        R.decode_logits_file = out_dir + "/logits-dec.f32.bin";
        R.decode_precap_file = out_dir + "/logits_precap-dec.f32.bin";
        if (K > 1) {
            R.decode_first_logits_file = out_dir + "/logits-dec1.f32.bin";
            R.decode_first_precap_file = out_dir + "/logits_precap-dec1.f32.bin";
        }

        // Three things are checked rather than asserted, because each is a failure this route could have: that every
        // row EVERY step recorded describes ONE token (a row describing more would mean the prefix was re-run while
        // the run claimed it was not - the token dimension is ne[1] for a per-token row and ne[1] divided by the
        // head count for the two shapes attention keeps per head, so the legal values are 1, n_head and n_head_kv,
        // and 96 or 1536 or 768 stops the run); that every layer's cache holds exactly what the prefill wrote plus
        // ONE row per step, which is the same claim as "the rows attention read are the rows this run produced",
        // per layer, against the positions actually processed; and that the ids the loop fed are the ids the loop
        // said it fed - step 1's from the prefill's own head, step k's from step k-1's own head, with the final
        // step's own top-1 present in the trace as this pass' NEXT prediction and consumed by NOTHING.
        long long dec_rows = 0;
        for (const StageRow & s : R.stages) {
            if (!is_cached_step_row(s.name)) continue;
            ++dec_rows;
            const long long n1 = s.ne.size() > 1 ? (long long) s.ne[1] : -1;
            if (n1 == 1 || n1 == c.n_head || n1 == c.n_head_kv) continue;
            throw std::runtime_error("muse-diag: a cached step recorded a stage that is not one token: " + s.name +
                                     " has token extent " + std::to_string(n1) +
                                     "; a cached step must run one token and read its prefix, not re-run it");
        }
        for (const StageRow & s : R.stages) {
            // The final norm of each KEPT step, by its row name. Middle steps have no file to find - their rows say
            // so where a name would go - and the search only claims files that exist.
            if (s.file.rfind("not-saved", 0) == 0) continue;
            if (s.name == "result_norm-dec") R.decode_result_norm_file = s.file;
            if (s.name == "result_norm-dec1") R.decode_first_result_norm_file = s.file;
        }
        {
            std::string t = "layer\tkv_rows_prefill\tkv_rows_decode\tkv_rows_held\tkv_capacity\tkv_layer_bytes"
                            "\tkv_row_layout\n";
            const long long lb = (long long) kv.capacity * kv.kv_dim * (long long) sizeof(__half);
            for (int l = 0; l < kv.layers; ++l) {
                const int held = kv.filled[(size_t) l];
                t += std::to_string(l) + "\t" + std::to_string(T) + "\t" + std::to_string(K) + "\t" +
                     std::to_string(held) + "\t" + std::to_string(kv.capacity) + "\t" + std::to_string(2 * lb) +
                     "\tn_head_kv*head_dim,f16,row=absolute-position\n";
                if (held != T + K)
                    throw std::runtime_error("muse-diag: block " + std::to_string(l) + "'s KV cache holds " +
                                             std::to_string(held) + " rows after " + std::to_string(K) +
                                             " cached step(s) and this run processed positions 0.." +
                                             std::to_string(T + K - 1) + " = " + std::to_string(T) + " prompt rows + " +
                                             std::to_string(K) + " step rows; the rows attention read are not the rows "
                                             "the passes produced");
            }
            R.kv_note = std::to_string(kv.layers) + " layers x K and V x " + std::to_string(kv.capacity) +
                        " rows x " + std::to_string(kv.kv_dim) + " f16 = " + std::to_string(kv.bytes()) +
                        " bytes retained, row layout n_head_kv*head_dim f16 which is exactly what Gemm::attn reads; " +
                        "every layer was checked to hold the prefill's " + std::to_string(T) +
                        " rows plus the loop's " + std::to_string(K);
            R.decode_kv_tsv = out_dir + "/kv_cache.tsv";
            write_text(R.decode_kv_tsv, t);
        }
        {
            // The trace and the generated ids, both text siblings of the strict writers above. The ids file is the
            // hook for the paired full recomputation: prompt ids then THESE ids, never ids copied from a log.
            std::string tr = "step\tabs_pos\tfed_id\tnext_id\tmargin_top1_minus_top2\n";
            for (const std::string & l : R.decode_trace) tr += l + "\n";
            R.decode_trace_file = out_dir + "/ruby_decode_trace.tsv";
            write_text(R.decode_trace_file, tr);
            std::string ids;
            for (int32_t id : fed_ids) ids += std::to_string(id) + "\n";
            R.decode_generated_ids_file = out_dir + "/decode_generated_ids.txt";
            write_text(R.decode_generated_ids_file, ids);
        }
        R.decode_note = std::to_string(K) + " cached step(s), one token each, fed at absolute positions " +
                        std::to_string(T) + ".." + std::to_string(T + K - 1) + "; step 1's token came from this run's "
                        "own top-1 at position " + std::to_string(T - 1) + " and every later step from the previous "
                        "step's own top-1, so the loop consumes its own predictions: " + std::to_string(K) +
                        " ids generated AND consumed (decode_generated_ids.txt), and the next prediction (id " +
                        std::to_string(last_ho.last_top1) + ", position " + std::to_string(T + K - 1) +
                        ", five deep above) is reported and NOT fed - it has no step to consume it here; each step "
                        "ran " + std::to_string(n_blocks) + " blocks with batch 1, reading rows grown from " +
                        std::to_string(T + 1) + " to " + std::to_string(T + K) + " of which it computed one; the "
                        "prefix was never re-run (" + std::to_string(dec_rows) + " rows of this pass recorded, every "
                        "one of them one token); rows named `-dec` for the last step" +
                        (K > 1 ? " and `-dec<k>` for the others, values kept for the first and last steps only"
                               : "") +
                        ", so no prefill row is reused or renamed; the block chain printed is the LAST step's, "
                        "every step ran the same block sequence";
    }
    return R;
}

// A reporter for a run that records nothing: every muse_block_head/muse_block_tail stage lands here and is dropped,
// which is how the generation path runs the block chain's exact code with no table and no stage file. The arithmetic
// is in the block functions and the kernels, not in the reporter; discarding the rows discards observations, never
// numbers.
struct QuietMuseReporter : MuseStageReporter {
    void stage(const std::string &, const char *, int, const std::vector<int64_t> &, const std::string &,
               const float *, long long) override {}
};

// The refusals that depend on the ask rather than on the file: an empty prompt, a count that is not a count, a prompt
// too long to name as rows, an id outside the vocabulary, and the sum of keys the LAST step's attention would read
// past the window the file configures. muse_greedy asks once, while the ask and the file are still cheap to read - so
// a bad ask is refused without a model being uploaded - and `run` asks again of its own request, so no caller reaches a
// device with a prompt that should not have been run. Same facts, same words, one place.
void muse_check_prompt(const MuseConfig & c, const std::vector<int32_t> & prompt, int max_steps, int seq_cap) {
    if (prompt.empty()) throw std::runtime_error("muse-diag: no tokens to run");
    if (max_steps < 1)
        throw std::runtime_error("muse-diag: the generation count is " + std::to_string(max_steps) +
                                 "; generation runs a positive number of tokens or it does not run");
    // The prompt's length becomes a row count and a buffer extent below, so it is tested while it is still a size_t:
    // narrowing first would turn an impossible call into a truncated run instead of a refusal.
    if ((long long) prompt.size() > (long long) 2147483647)
        throw std::runtime_error("muse-diag: the prompt holds " + std::to_string(prompt.size()) +
                                 " tokens, more than a row count can name; the run is refused before anything is sized");
    for (int32_t t : prompt)
        if (t < 0 || t >= c.n_vocab)
            throw std::runtime_error("muse-diag: token id " + std::to_string(t) + " is outside the vocabulary " +
                                     std::to_string(c.n_vocab));
    // The bound the LAST step's read must satisfy, taken in long long and refused BEFORE the KV is sized, exactly as
    // the accepted refusal was: the LAST step's attention reads prompt-plus-count keys. That bound is the window the
    // file configures, or the larger bound this run declares through seq_cap - which only extends how far a masked
    // sliding read may reach; it never shortens or replaces the window, and it must not be asked to.
    const long long total_keys = (long long) prompt.size() + (long long) max_steps;
    if (total_keys > (long long) 2147483647)
        throw std::runtime_error("muse-diag: " + std::to_string(prompt.size()) + " prompt tokens + " +
                                 std::to_string(max_steps) + " generated steps overflow a position count");
    muse_check_bound(c, seq_cap);   // sign, ceiling, trained-context and never-shortens rules: one rule, every entry
    const long long run_bound = seq_cap > 0 ? (long long) seq_cap : (long long) c.n_swa;
    const int n_windowed = c.n_swa_layers();
    if (n_windowed > 0 && c.n_swa > 0 && total_keys > run_bound)
        throw std::runtime_error(std::string(muse_blk_gap_window) + ": the LAST step of this run would read " +
                                 std::to_string(total_keys) + " keys (prompt " + std::to_string(prompt.size()) + " + " +
                                 std::to_string(max_steps) + " steps) against this run's bound of " +
                                 std::to_string(run_bound) + " (window " + std::to_string(c.n_swa) +
                                 "); the request is refused before the KV is sized");
}

// What the file itself must state before this full-depth path will run on it: the pattern the route assumes, this
// depth, the untied head at the shape the head multiply assumes, and a final norm weighted at n_embd. The one-shot
// caller reads these off the metadata before uploading anything, and the handle checks them again as it opens, so
// neither of them reaches a block with a file this path was not written for.
static void muse_check_file(const GGUFFile & f, const MuseConfig & c, int n_blocks) {
    expect_pattern(c, n_blocks);
    // The same full-depth requirements muse_diagnostic states before a byte of the accepted run was written: the file
    // declares this depth, carries the untied head at the shape the head multiply assumes, and weights its final norm.
    if (c.n_layer != n_blocks)
        throw std::runtime_error("muse-diag: the generation path runs " + std::to_string(n_blocks) +
                                 " blocks and this file declares " + std::to_string(c.n_layer) +
                                 "; refusing to call a shorter run full-depth logits");
    const TensorInfo * ow = f.find("output.weight");
    if (!ow)
        throw std::runtime_error("muse-diag: the generation path needs the untied head tensor output.weight and"
                                 " this file has none (a tied-embedding head would have to be dequantised on the"
                                 " host, which is a different run than the one this path is written for)");
    if (ow->n_dims < 2 || ow->ne[0] != c.n_embd || ow->ne[1] != c.n_vocab)
        throw std::runtime_error("muse-diag: output.weight must be [n_embd x n_vocab] = [" +
                                 std::to_string(c.n_embd) + ", " + std::to_string(c.n_vocab) +
                                 "] to produce the logits a greedy choice is taken from; this file's output.weight is [" +
                                 std::to_string(ow->ne[0]) + ", " + std::to_string(ow->ne[1]) + "]");
    const TensorInfo * on = f.find("output_norm.weight");
    if (!on || on->n_dims != 1 || on->ne[0] != c.n_embd)
        throw std::runtime_error("muse-diag: the generation path weights its final norm by output_norm.weight of"
                                 " exactly n_embd entries (muse-glimmer.cpp:168 passes it to build_norm), and this"
                                 " file does not carry one");
}

// One owner at a time. run() removes the slot before writing any suffix.
// Only a complete, synchronized request publishes it again. Global rows
// before the checkpoint are immutable. SWA rows need an independent copy
// because a later suffix can overwrite every physical ring position.
struct MusePrefix {
    MuseKvCache kv;
    DevBuf rings;
    std::vector<int32_t> ids;
    int checkpoint = 0, declared = 0;
    bool fused = false, allow_append = false;

    bool complete(int rows) const {
        return kv.bounded && !kv.poisoned && kv.ws_owner < 0 && kv.layers == MUSE_BLOCKS_FULL &&
               kv.phys_hw == rows && kv.filled.size() == (size_t)kv.layers &&
               std::all_of(kv.filled.begin(), kv.filled.end(), [rows](int n) { return n == rows; }) &&
               std::none_of(kv.in_flight.begin(), kv.in_flight.end(), [](char f) { return f != 0; });
    }

    int match(const MuseRunReq & req, bool use_fused, int capacity) const {
        if (req.seq_cap != declared || kv.capacity != capacity || req.kv.k != kv.kinds.k ||
            req.kv.v != kv.kinds.v || use_fused != fused || !complete((int)ids.size())) return 0;
        const auto & prompt = req.ids;
        // Always leave at least one new row for the logits head.
        if (allow_append && !ids.empty() && ids.size() < prompt.size() && std::equal(ids.begin(),ids.end(),prompt.begin()))
            return (int)ids.size();
        if (rings.p && checkpoint > 0 && checkpoint <= (int)ids.size() && checkpoint < (int)prompt.size() &&
            std::equal(ids.begin(),ids.begin()+checkpoint,prompt.begin())) return checkpoint;
        return 0;
    }

    void transfer(hipStream_t st, bool restore) {
        size_t offset = 0;
        auto copy = [&](void * plane, long long width) {
            size_t bytes = size_t(kv.ring_rows)*width;
            if (offset > rings.n || bytes > rings.n-offset)
                throw std::runtime_error("muse: invalid prefix snapshot size");
            void * snapshot = rings.as<unsigned char>() + offset;
            ck(hipMemcpyAsync(restore ? plane : snapshot, restore ? snapshot : plane,
                              bytes, hipMemcpyDeviceToDevice, st), "prefix ring copy");
            offset += bytes;
        };
        for (int l = 0; l < kv.layers; ++l) if (kv.swa[l]) {
            // Copy both regions of a quantized plane, including its scales.
            copy(kv.k[l],kv.k_row_bytes);
            copy(kv.v[l],kv.v_row_bytes);
        }
        ck(hipStreamSynchronize(st), "prefix ring completion");
        if (offset != rings.n) throw std::runtime_error("muse: incomplete prefix snapshot");
        if (restore) {
            std::fill(kv.filled.begin(),kv.filled.end(),checkpoint);
            kv.phys_hw = checkpoint;  // physical rings have actually been restored
        }
    }
};

struct MuseModel::Impl {
    // The prefix and GEMM scratch are destroyed before their stream.
    struct Stream {
        hipStream_t s = nullptr;
        ~Stream() { if (s) (void) hipStreamDestroy(s); }
    };
    GGUFFile f;
    ModelConfig mc;
    Stream stream;
    Weights w;
    std::unique_ptr<Gemm> gemm;
    const TensorInfo * emb = nullptr;   // token_embd.weight, which embed_row reads one row at a time
    std::string pattern, device_line;
    bool graph = false, graph_poisoned = false;
    bool mv_opt = false;               // G9_MUSE_MV=1 read per handle: this handle's decode phases may take mv.h's matvecs
    bool head_full = false;            // G9_MUSE_FULL_HEAD=1 read per handle: a generation run's prefill head projects every row
    bool stage_waits = true;           // G9_MUSE_NOWAIT=1 read per handle: false asks the generation route to skip stage waits
    // BL-117/S09: G9_MUSE_DEV_SELECT=1 asks THIS HANDLE's generation route for device top-1 + runner-up
    // selection (muse_greedy_select.h). The workspace (scratch + one fixed result slot + a readback counter)
    // is owned by the handle and allocated once here; the constructor also refuses a vocabulary the scan
    // cannot select, so an enabled handle only ever runs a selectable row. Diagnostics and scoring never
    // receive the selector and keep the accepted host path. Released in ~MuseModel.
    std::unique_ptr<MusePrefix> prefix;
    struct MuseGreedySel sel;
};

MuseModel::MuseModel(const std::string & model_path) : impl_(new Impl) {
    Impl & I = *impl_;
    I.f.open(model_path);
    I.mc = load_config(I.f);
    if (I.mc.arch != Arch::GLIMMER)
        throw std::runtime_error("muse-diag: " + I.f.arch() + " is not muse-glimmer; this generator has no other arch");
    const MuseConfig & c = I.mc.muse;
    const int n_blocks = MUSE_BLOCKS_FULL;
    muse_check_file(I.f, c, n_blocks);
    I.pattern = std::to_string(c.n_layer) + " blocks: " + std::to_string(c.n_swa_layers()) +
                " windowed-with-rope, " + std::to_string(c.n_full_layers()) +
                " full-attention NoPE, counted from " + (c.is_swa.size() ? "the file's is_swa array" : "no array");

    DeviceCaps caps = device_caps();
    if (!caps.found()) throw std::runtime_error("muse-diag: no device record: " + caps.error);
    I.device_line = caps.name + " at " + caps.bdf + ", " + caps.arch + ", target " + caps.target;

    // The stream belongs to the device that is current here: a caller that runs this handle on another card sets that
    // card current first, and every run of the handle is then queued here with the device set the same way.
    ck(hipStreamCreateWithFlags(&I.stream.s, hipStreamNonBlocking), "stream create");

    // The same upload decisions as the accepted full-depth route, predicate for predicate, so the same bytes arrive on
    // the card in the same layout: every block's matrices as v4, the norms and the head's fp32 arrays, the embedding
    // table host-side for embed_row, and nothing else. Once, for as many runs as the handle answers.
    auto in_blk = [&](const std::string & n) { const int L = blk_layer(n); return L >= 0 && L < n_blocks; };
    auto is_norm = [](const std::string & n) { return n.find("norm") != std::string::npos; };
    I.emb = &I.f.at("token_embd.weight");
    I.w.load(I.f,
             [&](const TensorInfo & t) {
                 if (t.name == "output.weight") return true;
                 return in_blk(t.name) && t.n_dims >= 2 && !is_norm(t.name);
             },
             [&](const TensorInfo & t) {
                 if (t.name == "token_embd.weight") return true;
                 if (in_blk(t.name)) return false;
                 if (t.name == "output.weight" || t.name == "output_norm.weight") return false;
                 return true;
             },
             false);

    // The head is the largest multiply in the run and no path here can recover from a missing kernel for it, so the
    // answer comes from the same table the measured run consulted - before any block runs, and now before any run.
    {
        const TensorInfo & ow = I.f.at("output.weight");
        std::string gap = matrix_kernel_gap(ow);
        if (!I.w.find_mat("output.weight")) gap = gap.empty() ? std::string(muse_blk_gap_matrix) : gap;
        if (!gap.empty())
            throw std::runtime_error("muse-diag: the head matrix output.weight (" +
                                     std::string(ggml_type_name(ow.type)) +
                                     ", v4 matrix) has no kernel on this engine: " + gap +
                                     "; the generation path cannot produce logits without it, and no block ran");
    }

    I.gemm = std::make_unique<Gemm>(I.stream.s);
    // G9_MUSE_MV=1 opts THIS HANDLE into mv.h's packed matvecs for its decode phases (PERF-1A). The variable
    // is read here, once per handle, and only the decoded bool is kept - no getenv pointer outlives this
    // constructor. Only Muse reads it, only MuseDecodePhase moves the flag, and a value that is not exactly
    // "1" says so rather than guessing.
    const char * mv_env = getenv("G9_MUSE_MV");
    I.mv_opt = mv_env && !strcmp(mv_env, "1");
    // G9_MUSE_FULL_HEAD=1 asks THIS HANDLE's generation route for today's full-row head (BL-113's control arm in the
    // same binary, so a full-vs-projected comparison does not depend on two builds). One bool is read here and it is
    // the only thing both the room check and the head call below consult, so an arm can never be charged for an extent
    // it is not projecting. Like G9_MUSE_MV, anything that is not exactly "1" says so rather than guessing.
    const char * head_env = getenv("G9_MUSE_FULL_HEAD");
    I.head_full = head_env && !strcmp(head_env, "1");
    if (head_env && !I.head_full)
        fprintf(stderr, "muse: G9_MUSE_FULL_HEAD=%s is not 1: a generation run's prefill head projects its last row\n",
                head_env);
    if (mv_env && !I.mv_opt)
        fprintf(stderr, "muse: G9_MUSE_MV=%s is not 1: the decode column keeps the slot path\n", mv_env);
    // G9_MUSE_NOWAIT=1 asks this handle's GENERATION route not to wait for the device between one stage's kernel and
    // the next (PERF-5 candidate B). It reaches the two block loops below and nowhere else, because those are the only
    // loops whose reporter reads nothing back from the device; every diagnostic and scoring route keeps stage_waits
    // true and so keeps every wait. Read once per handle like the switch above, and a value that is not "1" says so.
    const char * wait_env = getenv("G9_MUSE_NOWAIT");
    I.stage_waits = !(wait_env && !strcmp(wait_env, "1"));
    if (wait_env && !I.stage_waits)
        fprintf(stderr, "muse: G9_MUSE_NOWAIT=1: per-stage waits are skipped on the generation route only; every "
                        "diagnostic and scoring run still waits at every stage. A kernel that fails during execution "
                        "is then reported at a later stage than the one that failed it.\n");
    // G9_MUSE_DEV_SELECT=1 asks THIS HANDLE's generation route to select each step's top-1 and runner-up on the
    // device (BL-117/S09): the two head calls a generation run makes pass the selector below, and every other
    // route keeps the accepted host scan. Like the switches above the variable is read once per handle, and a
    // value that is not exactly "1" says so. The workspace is sized for the file's vocabulary NOW, at open, so
    // an unselectable vocabulary is refused at handle construction - before a block runs - rather than at the
    // first step that would have needed it.
    const char * sel_env = getenv("G9_MUSE_DEV_SELECT");
    const char * graph_env = getenv("G9_MUSE_GRAPH");
    I.graph = graph_env && !strcmp(graph_env, "1");
    if (I.graph || (sel_env && !strcmp(sel_env, "1"))) {
        const int v_sel = I.mc.muse.n_vocab;
        if (!muse_sel_selectable(v_sel)) {
            throw std::runtime_error("muse: G9_MUSE_DEV_SELECT=1 asks for device greedy selection but this file's"
                                     " vocabulary (" + std::to_string(v_sel) + ") is outside [2, " +
                                     std::to_string(MUSE_SEL_MAX_VOCAB) + "], the row the scan selects; nothing ran."
                                     " unset the variable to use the accepted host scan");
        }
        I.sel.enabled = true;
        const char * spec_fast = getenv("G9_MUSE_SPEC_FAST");
        I.sel.result_rows = spec_fast && !strcmp(spec_fast, "1") ? 16 : 1;
        I.sel.scratch_bytes = I.sel.result_rows * muse_sel_scratch_bytes(MUSE_SEL_MAX_VOCAB);
        // Exception-safe construction: a failed construction NEVER reaches ~MuseModel, so an allocation that
        // throws after one already succeeded would leak it. Allocate into locals; if the second hipMalloc
        // fails, free the first before the exception escapes (a free during unwinding is best effort: its
        // own failure cannot be reported through the active exception and is stated on stderr). The members
        // take the pointers only once BOTH hold, so no half-published workspace is ever reachable.
        void * sel_scratch = nullptr;
        struct MuseSelResult * sel_slot = nullptr;
        try {
            ck(hipMalloc(&sel_scratch, I.sel.scratch_bytes), "device-select scratch allocation");
        } catch (...) {
            I.sel.enabled = false;
            throw;
        }
        try {
            ck(hipMalloc((void **) &sel_slot, I.sel.result_rows * sizeof(struct MuseSelResult)), "device-select result slot allocation");
        } catch (...) {
            const hipError_t freed = hipFree(sel_scratch);
            if (freed != hipSuccess)
                fprintf(stderr, "muse: releasing the half-built device-select scratch failed (%s)\n",
                        hipGetErrorString(freed));
            I.sel.enabled = false;
            throw;
        }
        I.sel.scratch = sel_scratch;
        I.sel.result = sel_slot;
    } else if (sel_env) {
        fprintf(stderr, "muse: G9_MUSE_DEV_SELECT=%s is not 1: the generation route keeps the host scan\n", sel_env);
    }
}

MuseModel::~MuseModel() noexcept {
    // BL-117/S09 (r3, r4): the device-select workspace is released through the SAME shared transition the
    // fixture exercises (muse_sel_workspace_teardown): it drains the handle's stream FIRST and frees the
    // scratch, the result slot and the heap landing pad only once completion is proven; a workspace whose
    // drain fails - one quarantined with work that may still be outstanding - has ALL THREE deliberately
    // left allocated and stated on stderr (r4: the pad is heap memory precisely so this leak can outlive
    // this object - an embedded pad would be reclaimed by member destruction while its copy still landed).
    // The stream is still valid here (Impl's members release after this body, in the documented order), so
    // the drain can be attempted against the very stream the selection used. A destructor must not throw;
    // the helper does not. RESIDUAL BOUNDARY, stated not hidden: the remaining members (weights, KV, the
    // hidden buffers) still release after this body even when the workspace leaked - a full keep-alive of
    // every handle buffer under unproven work is engine-wide policy beyond this ticket's selector scope;
    // what r4 guarantees is that after an unproven quarantine NO FURTHER WORK is ever issued on the handle
    // (entry refusal), and the leak note below names the state for whoever audits the process.
    Impl & I = *impl_;
    if (I.sel.scratch != nullptr || I.sel.result != nullptr || I.sel.held_buf_count > 0) {
        const MuseSelTeardown td = muse_sel_workspace_teardown(&I.sel, I.stream.s);
        if (td == MUSE_SEL_TEARDOWN_LEAKED_UNDRAINED)
            fprintf(stderr, "muse: handle closed with the device-select workspace un-drained; its buffers are"
                            " leaked and the rest of this handle's device state is now being released under a"
                            " possibly-outstanding kernel. No request can have been accepted after the"
                            " quarantine (entry refusal), but this process should be retired promptly.\n");
    }
}   // the remaining members release themselves, in the order documented on Impl

int MuseModel::window() const { const MuseConfig & c = impl_->mc.muse; return c.n_swa > 0 ? c.n_swa : c.n_ctx_train; }
long long MuseModel::seq_ceiling() const { return muse_seq_ceiling(impl_->mc.muse); }
int MuseModel::n_vocab() const { return impl_->mc.muse.n_vocab; }
int MuseModel::n_embd() const { return impl_->mc.muse.n_embd; }
int MuseModel::n_blocks() const { return impl_->mc.muse.n_layer; }

// The handle's answer to the sizing question muse_seq_bytes asks: named here so a caller that must validate a
// declared bound before it lets a run near the card can compute what that bound would size - the retained KV and
// the full-rows prefill logits, the two extents that grow with the sequence - with the run's own arithmetic.
long long MuseModel::scratch_bytes_for(int rows, long long head_rows) const {
    if (rows <= 0)
        throw std::runtime_error("muse-diag: scratch_bytes_for asked about " + std::to_string(rows) + " rows");
    if (head_rows < 0) {
        // The sizing question with both extents at `rows`: the worst case for a sequence this long, where a single
        // prefill fills the whole sequence's rows and its logits peak lands on top of the whole KV. This is the answer
        // a caller gets when it does not know which route it will run, and it is unchanged by BL-113.
        return muse_seq_bytes(impl_->mc.muse, rows, rows);
    }
    if (head_rows == 0 || head_rows > rows)
        throw std::runtime_error("muse-diag: scratch_bytes_for asked about " + std::to_string(head_rows) +
                                 " projected head rows with a sequence of only " + std::to_string(rows));
    // The same question with the head's peak named: a generation route that projects one row asks (rows, 1), and a
    // full-head control run asks (rows, rows) - which is what MuseModel::run charges itself before allocating.
    return muse_seq_bytes(impl_->mc.muse, rows, head_rows);
}
const std::string & MuseModel::device_line() const { return impl_->device_line; }
const std::string & MuseModel::pattern() const { return impl_->pattern; }

// One request through the loaded model. What a run allocates is local to it - the buffers whose rows are the prompt's
// length, both scratch chains, the per-layer KV cache and the absolute positions - so nothing of a previous request is
// still on the card when this one starts, and an error partway through releases the same buffers through the same
// destructors. The arithmetic is the accepted path's own, line for line: block 0's norm and projections enter through
// this file's compile options and every block after them through muse_block_head/muse_block_tail.
// RAII: the handle's int8 run_multi calls take the Decode bucket - and, for a handle that opted in, the
// packed matvec column itself - for exactly this scope. The destructor restores BOTH on every exit, a throw
// included, so one failed step cannot leave a later prefill or another caller's phase on this handle.
// Arm defaults to true (an opted-in handle's incremental generation); score_chunk's prefill route passes
// false, and no other engine or diagnostic ever takes this class.
template <bool Arm = true>
struct MuseDecodePhase {
    Gemm & g;
    const bool had;
    const std::chrono::steady_clock::time_point t0;
    explicit MuseDecodePhase(Gemm & gem, bool opt_in) : g(gem), had(opt_in && Arm), t0(std::chrono::steady_clock::now()) {
        g.set_phase(Gemm::Phase::Decode);
        g.set_decode_mv(had);
    }
    ~MuseDecodePhase() { g.set_decode_mv(false); g.set_phase(Gemm::Phase::Prefill); }
};

// RAII for the head's gemm.run calls: they answer to the Head bucket wherever they run, so the per-phase
// report separates the lm_head dispatch from the block projections without touching what they compute.
// Per-call dispatch tally for one score_chunk call: reads the buckets on entry and prints the deltas on
// every exit, a throw included, for BOTH arms. Counters only - it takes no time and changes no schedule.
struct MuseScoreTally {
    Gemm & g;
    const bool opt;
    const char * route;
    unsigned long long mv[3], i8[3];
    MuseScoreTally(Gemm & gem, bool opted, const char * r) : g(gem), opt(opted), route(r) {
        for (int p = 0; p < 3; ++p) { mv[p] = g.mv_calls(Gemm::Phase(p)); i8[p] = g.i8_calls(Gemm::Phase(p)); }
    }
    ~MuseScoreTally() {
        const char * ph[3] = {"prefill", "decode", "head"};
        std::string s = "muse-score: dispatch deltas (" + std::string(route) + " route, G9_MUSE_MV=" + (opt ? "1" : "0") + "):";
        for (int p = 0; p < 3; ++p)
            s += " " + std::string(ph[p]) + " matvec " + std::to_string(g.mv_calls(Gemm::Phase(p)) - mv[p]) +
                 " int8 slot " + std::to_string(g.i8_calls(Gemm::Phase(p)) - i8[p]);
        fprintf(stderr, "%s\n", s.c_str());
    }
};

struct Gemm::PhaseGuard {
    Gemm & g;
    const Phase prev;
    PhaseGuard(Gemm & gem, Phase p) : g(gem), prev(g.phase_) { g.phase_ = p; }
    ~PhaseGuard() { g.phase_ = prev; }
};

MuseRun MuseModel::run(const MuseRunReq & req) {
    using clk = std::chrono::steady_clock;
    Impl & I = *impl_;
    MuseRun G;
    // The body below names the handle's parts by the names the one-shot path gave them, which is what keeps the two
    // callers running the same code rather than two copies of it that happen to agree. (`req` keeps its own name:
    // `q` below is block 0's query rows, as it always was.)
    const std::vector<int32_t> & prompt = req.ids;
    const int max_steps = req.max_steps;
    const auto stop_at = [&](int32_t t) { return req.stop_at && req.stop_at(t); };
    GGUFFile & f = I.f;
    Weights & w = I.w;
    if (I.graph_poisoned) throw std::runtime_error("muse: graph failure, retire this handle");
    const hipStream_t st = I.stream.s;
    const MuseConfig & c = I.mc.muse;
    const TensorInfo & emb = *I.emb;
    muse_check_prompt(c, prompt, max_steps, req.seq_cap);
    // BL-117.3 r4: a quarantined device greedy workspace is handle state, so the request is refused HERE -
    // at the entry, before this run issues a single launch or allocation on the handle - unless one explicit
    // drain PROVES completion (the r3 behaviour let every following request run on as if nothing happened,
    // continuing work on a stream whose outstanding work could never be proven). Refusal, not fallback: a
    // quarantined workspace stays quarantined until a proven drain or teardown releases it.
    if (I.sel.enabled && I.sel.quarantined) {
        if (!muse_sel_try_recover(&I.sel, st))
            throw std::runtime_error("muse-diag: the device greedy workspace is quarantined after \"" +
                                     std::string(I.sel.first_error) + "\" and a drain at request entry did not"
                                     " prove completion; this request is refused before any work is issued on"
                                     " this handle. Only a proven drain (muse_sel_try_recover) or teardown"
                                     " releases the workspace");
    }
    // Never capture a copied prefetch schedule. A fresh engine starts
    // without a prior request's dequantisation events or alternate slots.
    if (I.graph) I.gemm = std::make_unique<Gemm>(st);
    Gemm & gemm = *I.gemm;
    const char * multi = getenv("G9_MUSE_MV_MULTI");
    const bool packed_generation = I.mv_opt && !I.stage_waits && multi && !strcmp(multi, "1");
    struct PackedScope {
        Gemm & gemm;
        bool prev;
        PackedScope(Gemm & g, bool on) : gemm(g), prev(g.packed_generation()) { g.set_packed_generation(on); }
        ~PackedScope() { gemm.set_packed_generation(prev); }
    } packed_scope(gemm, packed_generation);
    const int T = (int) prompt.size(), E = c.n_embd;
    const int64_t QD = c.q_dim(), KVD = c.kv_dim();
    const int n_blocks = MUSE_BLOCKS_FULL;
    const char * spec_env = getenv("G9_MUSE_SPEC_FAST");
    const bool spec_fast = !req.dflash.empty() && spec_env && !strcmp(spec_env, "1");
    std::unique_ptr<MuseDraft> draft;
    if (!req.dflash.empty()) {
        if (req.draft_k < 4 || req.draft_k > 15 || E != 6656 || c.n_vocab != 202048)
            throw std::invalid_argument("Muse DFlash-2 needs K=4..15 and the Muse 30B geometry");
        draft.reset(new MuseDraft(req.dflash, st, spec_fast));
    }

    QuietMuseReporter quiet;
    // run_head takes the concrete reporter, so its rows land in this throwaway report; with save() refusing
    // everything, no block-stage row is ever read back, and the head's own file paths stay empty below - its logits
    // are still read to the host because the argmax that picks the next token reads them. no_dir outlives rep, whose
    // out_dir member is a reference: a generation run writes nothing, but the reference must still be to a live object.
    DiagReport r;
    const std::string no_dir;
    StageRow hbase;
    hbase.seq_id = 0;
    hbase.dtype = "f32";
    DiagStageReporter rep(r, no_dir, st, hbase);
    rep.save = [](const std::string &, int) { return false; };

    // CTX-6: ask the card before this request's first big allocation, not after six T-sized buffers and the
    // projection scratch are already on it. The KV term covers prompt + every step the run may consume - the rows
    // actually retained - and the logits term the peak of the head call below: ONE row when BL-113's projection is on
    // (the default) and T rows when G9_MUSE_FULL_HEAD=1 asks for the full head. `head_rows` is the same bool the head
    // call reads, so the estimate and the extent cannot disagree. Both before a byte of either is sized.
    // BL-115 r3 and r6: the opt-in is read HERE, at the room question, so every bounded admission - the
    // prefill's batch schedule and the exact bounded geometry - runs before this request allocates anything.
    // r3 refused a prefill larger than one admitted batch and called that refusal temporary machinery; r6
    // delivers what the machinery stood in for: muse_plan_chunks splits the prefill into admitted batches of at
    // most the SAME effective admission, so the staging cap MUSE_KV_STAGE_ROWS never moves and a longer prompt
    // changes how many batches run, never how large any batch or any retained buffer is. The bounded admission
    // below feeds both this file's schedule and MuseKvCache::slot's admission from one formula over the run's
    // actual bounds (r4 point 1), which is what makes every scheduled batch admissible by construction.
    // BL-116: the retained planes' element types, settled here - at the room question, before this request sizes
    // anything. A `q8_0` plane exists only as bounded-route storage (the ring is where its codes and scales live), so a
    // quantized ask selects that route rather than falling back to the full-history f16 control, and the windowed-file
    // requirement is the same check the environment knob makes. What is refused BY NAME before a byte is allocated is a
    // pairing or a width this runtime cannot lay out - `q8_0` K with f16 V, or a `kv_dim` that is not a whole number of
    // 32-value blocks. Nothing here answers a `q8_0` ask with f16 planes or the reverse: the types the run reports are
    // the ones `init_bounded` built, and if it could not build them the run never started.
    const bool fused = muse_fused_enabled(c);
    const MuseKvPlanes kv_types = req.kv;
    if (kv_types.quantized()) {
        std::string kv_why;
        if (!muse_kv_planes_supported(kv_types, (int) KVD, &kv_why))
            throw std::runtime_error("muse: this request asks KV planes this runtime does not serve: " + kv_why +
                                     "; refused before allocating");
    }
    const char * cache_env = getenv("G9_MUSE_PREFIX_CACHE");
    const bool cache = cache_env && !strcmp(cache_env,"1") && !I.head_full && !draft;
    const bool bounded_kv = cache || req.seq_cap > 0 || muse_kv_bounded_requested(c, kv_types.quantized());
    // Allocate the declared capacity, including for short probes. A slot
    // with no explicit bound reserves the model window for later appends.
    const long long gen_seq = req.seq_cap ? req.seq_cap : (cache ? c.n_swa : T + max_steps);
    auto slot = std::move(I.prefix);
    const int reuse = cache && slot ? slot->match(req, fused, (int)gen_seq) : 0;
    if (!reuse) slot = std::make_unique<MusePrefix>();
    slot->declared = req.seq_cap;
    slot->fused = fused;
    MuseKvCache & kv = slot->kv;
    G.reused_tokens = reuse;
    const int suffix = T - reuse;
    const long long gen_ring = (long long) c.n_swa < gen_seq ? (long long) c.n_swa : gen_seq;
    const long long gen_stage = (long long) MUSE_KV_STAGE_ROWS < gen_ring ? (long long) MUSE_KV_STAGE_ROWS : gen_ring;
    const std::vector<int> gen_chunks = bounded_kv ? muse_plan_chunks(suffix, (int) gen_stage)
                                                   : std::vector<int>{T};
    // The one unsupported pairing, stated rather than silently downgraded (BL-115 r6 P4): a full-row head projects
    // EVERY prompt row, whose hidden rows a chunked prefill does not hold past its last batch - keeping them
    // all would be exactly the whole-prompt allocation the bounded route exists to avoid. The last-row head
    // (G9_MUSE_FULL_HEAD unset) is this arm's supported head, and a bounded run that fits in ONE batch keeps
    // both heads working exactly as the accepted r4 behavior. Refused before allocating, naming both asks.
    if (bounded_kv && I.head_full && gen_chunks.size() > 1)
        throw std::runtime_error("muse: G9_MUSE_FULL_HEAD=1 and this " + std::to_string(T) + "-row prefill's"
                                 " chunked bounded route (" + std::to_string(gen_chunks.size()) + " admitted"
                                 " batches of at most " + std::to_string(gen_stage) + " rows) cannot run"
                                 " together: a full-row head projects every row of the prompt, and a chunked"
                                 " prefill holds only its last batch's hidden rows. The last-row head is the"
                                 " supported arm here; refused before allocating");
    // `gen_head_rows` stays the extent the head below actually projects: T for a full-head run (reachable only
    // unchunked), one row otherwise - the room estimate and the head call read this same value, so an arm can
    // never be charged for an extent it is not projecting.
    const long long gen_head_rows = (I.head_full && (!bounded_kv || gen_chunks.size() == 1)) ? (long long) T : 1LL;

    // Keep a full, non-final batch boundary so an identical prompt still
    // evaluates its final batch. An append preserves the original checkpoint.
    const int target = cache && !slot->checkpoint && gen_chunks.size() > 1
                     ? T - gen_chunks.back() : 0;
    const long long snapshot = target ? c.n_swa_layers() * gen_ring *
        (muse_kv_plane_row_bytes(kv_types.k,(int)KVD,nullptr) +
         muse_kv_plane_row_bytes(kv_types.v,(int)KVD,nullptr)) : 0;
    const long long gen_room_lower = bounded_kv
        ? muse_check_room_bounded(c, gen_seq, gen_head_rows, MUSE_KV_STAGE_ROWS,
                                  "this bounded request", kv_types, fused, reuse ? kv.bytes() : 0, snapshot)
        : (muse_check_room(c, (long long) T + (long long) max_steps, gen_head_rows, "this request"),
           muse_seq_bytes(c, (long long) T + (long long) max_steps, gen_head_rows));

    DevBuf workspace(fused ? muse_attn_workspace : 0);
    // Chunked-prefill buffer extents (BL-115 r6): a bounded run sizes every batch-row buffer at ONE admitted
    // batch and reuses them batch after batch, so no row buffer grows with the prompt; gen_batch_rows is the
    // largest batch muse_plan_chunks can emit here. A short bounded run's extent is exactly what r4 sized (the
    // whole prompt fits one batch), and an unbounded run keeps the accepted T-row extent untouched.
    const int gen_batch_rows = bounded_kv && (int) gen_stage < T ? (int) gen_stage : T;
    DevBuf x, embd_norm, q, k, v, g;
    x.alloc((size_t) gen_batch_rows * E * 4);
    embd_norm.alloc((size_t) gen_batch_rows * E * 4);
    q.alloc((size_t) gen_batch_rows * QD * 4);
    k.alloc((size_t) gen_batch_rows * KVD * 4);
    v.alloc((size_t) gen_batch_rows * KVD * 4);
    g.alloc((size_t) gen_batch_rows * QD * 4);
    DevBuf normed;
    normed.alloc((size_t) gen_batch_rows * E * 4);

    const clk::time_point t_pre0 = clk::now();
    std::vector<float> host((size_t) gen_batch_rows * E);
    // The chain's current-hidden binding. r7 F1: hid/hid_name are RE-BOUND at the top of every batch below -
    // bound once here and carried (r6) made batch 2's block 0 read the previous batch's final block output as
    // its input-and-residual operand. chain[] itself can live across batches: block 0 of a batch reads only
    // the entry buffer (muse_chunk_head_residual), each flip side is written by that batch's preceding block
    // before any read of it, and the last batch's output must outlive the loop for the finite scan and the
    // head. The reset therefore covers exactly the bindings (hid, hid_name, flip), and nothing else carries.
    DevBuf * hid = &embd_norm;
    std::string hid_name = "embd_norm";
    DevBuf chain[2];
    int flip = 0;
    bool kv_sized = reuse > 0;
    if (target) slot->rings.alloc((size_t)snapshot);
    if (reuse && reuse != (int)slot->ids.size()) slot->transfer(st,true);
    int chunk_first = reuse;
    // The prompt pass, batch by batch (BL-115 r6). Unbounded, gen_chunks is {T}: ONE iteration at pbase 0 with
    // every extent T - the accepted path's device statements in the accepted order. Bounded, each batch's
    // MuseBlockCtx::pbase is the row count every earlier batch committed, which is exactly what
    // MuseKvCache::slot checks per layer against what that layer HOLDS before handing out the read window: a
    // batch starting while an earlier one had not committed its rows would be a named refusal, not a
    // wrong-prefix read. Each batch finishes its 52-block chain under the stream sync below before the next is
    // queued, so at every batch boundary all 52 counts equal chunk_first: the pass is contiguous by
    // construction, and a caller that abandons the request at a boundary (a client that has gone, before the
    // first decode step asks on_token) leaves no batch in flight, no partial rows, and a cache that dies with
    // this request - there is no chunk-local state for a later request to read by mistake.
    for (size_t ci = 0; ci < gen_chunks.size(); ++ci) {
        const int p0 = chunk_first, rows_p = gen_chunks[ci];
        // r7 F1 reset, before anything is queued for this batch: the chain enters at THIS batch's normalized
        // embeddings and the flip is re-seeded. With these three bindings carried from the previous batch
        // (r6), layer 0 here fed muse_block_tail the previous batch's last hidden - muse_block.hip:1126 adds
        // that operand into every row - so at T=513 row 512's residual path carried row 0's state, a wrong
        // value that is finite and passes every numeric check the run itself makes. g9-cptest pins the
        // selection through muse_chunk_head_residual with distinct entry/chain sentinels on every batch of
        // 513/600/1024/1025/2055; the mimic there shows those sentinels catch the r6 carryover.
        hid = &embd_norm;
        hid_name = "embd_norm";
        flip = 0;
        for (int i = 0; i < rows_p; ++i) embed_row(f, emb, prompt[p0 + i], host.data() + (size_t) i * E);
        ck(hipMemcpyAsync(x.p, host.data(), (size_t) rows_p * E * 4, hipMemcpyHostToDevice, st), "upload embedding rows");

        k_m_rmsnorm_u<<<rows_p, 256, 0, st>>>(x.as<float>(), embd_norm.as<float>(), E, c.eps);
        ck(hipGetLastError(), "unweighted embedding norm launch");
        ck(hipStreamSynchronize(st), "unweighted embedding norm");

        const float * an = w.vec("blk.0.attn_norm.weight");
        if (!an) throw std::runtime_error("muse-diag: blk.0.attn_norm.weight was not uploaded as an fp32 array");
        k_m_rmsnorm<<<rows_p, 256, 0, st>>>(embd_norm.as<float>(), an, normed.as<float>(), E, c.eps);
        ck(hipGetLastError(), "block 0 attn_norm launch");
        ck(hipStreamSynchronize(st), "block 0 attn_norm");

        // A new chunk for this run: the same call the one-shot path made at the same point, on the handle's engine. The
        // engine itself outlives the run, so a second request does not build the dequantising stream and scratch again.
        if (ci == 0) gemm.begin();

        // Block 0's four projections come from the same normed input through the same GEMM path the measured prefill's
        // preamble used, in this file, under this file's compile options - the block-0 entry the accepted full-depth
        // bytes were produced by, not the -ffp-contract=off block head that would re-round them.
        struct { const char * stage, * weight; DevBuf * dst; int64_t n; } proj[] = {
            { "Qcur", "blk.0.attn_q.weight",   &q, QD },
            { "Kcur", "blk.0.attn_k.weight",   &k, KVD },
            { "Vcur", "blk.0.attn_v.weight",   &v, KVD },
            { "gate", "blk.0.attn_gate.weight", &g, QD },
        };
        for (auto & p : proj) {
            gemm.run(w.mat(p.weight), normed.as<float>(), E, p.dst->as<float>(), p.n, rows_p);
            ck(hipStreamSynchronize(st), "projection");
        }
        ck(hipStreamSynchronize(st), "projections complete");

        // Absolute positions for this batch, from the exported table builder g9-cptest pins: rope reads
        // pos_host, never pbase, so a chunked pass angles every row at its true position and a chunk cannot
        // restart the sequence locally.
        const std::vector<int64_t> pos = muse_chunk_positions(p0, rows_p);

        if (!kv_sized) {
            // (CTX-6: the room question this line used to ask moved to the top of the request, before the first allocation.)
            // BL-115 (r3): the decision was made and charged at the room question above - the batch schedule and the
            // exact bounded geometry both ran before any allocation. This line only sizes what that check admitted;
            // init_bounded re-runs its own pre-allocation arithmetic as the second pair of eyes it is. Sized once,
            // before the first batch touches it: every later batch extends the same cache through slot/advance.
            if (bounded_kv) {
                kv.init_bounded(n_blocks, (int) gen_seq, (int) KVD, c.is_swa, c.n_swa,
                                MUSE_KV_STAGE_ROWS, kv_types, fused);
            } else {
                kv.init(n_blocks, (int) ((long long) T + (long long) max_steps), (int) KVD);
            }
            kv_sized = true;
        }

        for (int layer = 0; layer < n_blocks; ++layer) {
            MuseBlockCtx bc{ &c, &w, &gemm, st, layer, rows_p, p0, pos.data(), "consecutive-pairs" };
            bc.suffix_stages = true;
            bc.in_name = hid_name;
            bc.kv = &kv;
            bc.fused_workspace = workspace.as<float>();
            if (fused && !bc.fused_workspace)
                throw std::runtime_error("muse-diag: fused attention active with null workspace");
            bc.seq_cap = req.seq_cap;
            // G9_MUSE_NOWAIT=1 applies here and in the cached-step loop below, and nowhere else: this loop's reporter is
            // `quiet`, whose stage() throws the row away, so no read of the device is waiting on that row.
            bc.stage_waits = I.stage_waits;
            DevBuf * out = &chain[flip];
            // The operand muse_block_head/muse_block_tail take as input-and-residual, chosen by the exported
            // selector: layer 0 reads this batch's entry embeddings (re-bound above; and named to the selector
            // directly, so the entry is correct by argument at layer 0 whatever `hid` carries), layers after 0
            // read the current binding - the previous block's output - and never the buffer `out` names.
            DevBuf & hin = muse_chunk_head_residual(hid, &embd_norm, layer);
            // r8 C2: this guard runs BEFORE the block is invoked. In r7 it sat AFTER muse_block_tail/muse_block_head,
            // so an aliased pair had already written through `out` (a mutation of `hin` when they were the same
            // buffer) before the refusal fired - the chain could be corrupted and then refused. A refusal must
            // mean nothing aliased ran. The S-case selector walk in g9-cptest is the discriminating control: it
            // asserts &operand != &out at all 52 layers of every batch, so an inverted selector cannot pass.
            if (&hin == out)   // structural guard: an aliased input/output pair would corrupt the chain in place
                throw std::runtime_error("muse-diag: block " + std::to_string(layer) + " of a prefill batch was"
                                         " handed its own output buffer as input; the chain is refused rather than"
                                         " run aliased");
            if (layer == 0) {
                muse_block_tail(bc, q, k, v, g, hin, *out, &quiet);
            } else {
                DevBuf nm, pq, pk, pv, pg;
                muse_block_head(bc, hin, nm, pq, pk, pv, pg, &quiet);
                muse_block_tail(bc, pq, pk, pv, pg, hin, *out, &quiet);
            }
            if (draft) draft->capture(layer, out->as<float>(), rows_p);
            hid = out;
            hid_name = "l_out-" + std::to_string(layer);
            flip ^= 1;
        }
        ck(hipStreamSynchronize(st), "block chain complete");

        // BL-113 block B, per batch: this route reads one logits row and throws the rest away, so instead of
        // copying vocabulary-sized logits to the host to look for a non-finite value, it asks the device the
        // same question about the batch's hidden rows the head may consume and reads back one integer. Four
        // bytes cross the bus, and a corrupted state is refused before anything is sampled - and before the
        // NEXT batch overwrites these rows, which is the r6 addition: with a chunked pass, "the hidden state
        // is finite" means every batch's last hidden rows, not just the last batch's. The named position is
        // a hidden row and element (global position, chunk or not), not a vocabulary id - different evidence,
        // and the message says which.
        hbase.pos_first = p0;
        hbase.pos_last = p0 + rows_p - 1;
        rep.base = hbase;
        {
            DevBuf first_bad;
            first_bad.alloc(4);
            ck(hipMemsetAsync(first_bad.p, 0xff, 4, st), "hidden-state finite scan init");
            const long long n_hidden = (long long) rows_p * E;
            k_m_first_bad_hidden<<<(unsigned) ((n_hidden + 255) / 256), 256, 0, st>>>(
                hid->as<float>(), n_hidden, first_bad.as<unsigned>());
            ck(hipGetLastError(), "hidden-state finite scan launch");
            unsigned bad = 0xffffffffu;
            ck(hipMemcpyAsync(&bad, first_bad.p, sizeof bad, hipMemcpyDeviceToHost, st), "hidden-state finite scan read");
            ck(hipStreamSynchronize(st), "hidden-state finite scan");
            if (bad != 0xffffffffu)
                throw std::runtime_error("muse-diag: the final hidden state is not finite at flat index " +
                                         std::to_string(bad) + " (position " + std::to_string(p0 + bad / (unsigned) E) +
                                         ", element " + std::to_string(bad % (unsigned) E) + "); the run refuses to"
                                         " sample from it");
        }
        if (draft) draft->feed(p0);
        chunk_first += rows_p;
        if (chunk_first == target) {
            if (!slot->complete(target)) throw std::runtime_error("muse: incomplete prefix boundary");
            slot->transfer(st,false);
            slot->checkpoint = target;
        }
    }
    // What reaches the head: the LAST batch's hidden rows and position range (hbase above already carries the
    // last batch's rows, since the scan set it). One row was projected at the accepted extent; a chunked pass
    // holds only this final batch's rows, which is exactly the pairing the G9_MUSE_FULL_HEAD refusal above
    // guarantees - the projected row is global position T-1, the head's only read, wherever the batch fell.
    // r7 F2: base and row go through the exported selectors g9-cptest pins; head_base re-checks that the
    // schedule covers exactly T, so a partial schedule cannot reach a head at all. On a one-batch run both
    // reduce to the accepted values 0 and T-1.
    const int prefill_last_rows = gen_chunks.back();
    const int prefill_first = reuse + muse_chunk_head_base(suffix, gen_chunks);
    const int head_row = muse_chunk_head_row(prefill_last_rows);

    Gemm::PhaseGuard head_ph(gemm, Gemm::Phase::Head);   // this call's dispatch lands in the head bucket
    // BL-113: with the projection on (the default) only the last hidden row is projected; with G9_MUSE_FULL_HEAD=1
    // every row is, which is today's behavior and the control arm. Positions 0..T-2 keep their KV rows and their
    // attention either way - a projected head simply does not compute logits rows this route never reads. `pre` then
    // holds the projected row(s), and `fed`/`pending_margin` below are that row's argmax and margin as before.
    //
    // A projected head is an nt == 1 call OUTSIDE any decode phase, and mv.h's packed matvec is gated on decode_mv_,
    // which only MuseDecodePhase moves and this route opens further down. That ordering is the reason the packed path
    // cannot be reached here; it is also cheap to stop asserting and start checking, so the counter is read around the
    // call: a packed call in the head bucket of a PREFILL head would mean logits computed by a different kernel than
    // the accepted prefill path, and that is a refusal, not a note.
    const long long row0 = I.head_full ? 0 : (long long) head_row;
    const unsigned long long mv_head_before = gemm.mv_calls(Gemm::Phase::Head);
    // What the card says free at the moment the head is about to size its logits scratch, so the run's own note can
    // state the extent it reached rather than leave a reader to re-derive it. A query, not a sync and not a timer.
    size_t free_at_head = 0, total_unused = 0;
    const hipError_t room_e = hipMemGetInfo(&free_at_head, &total_unused);
    HeadOut pre = run_head(r, rep, gemm, w, f, c, *hid, prefill_last_rows, prefill_first,
                           "l_out-" + std::to_string(n_blocks - 1), "",
                           std::string(), std::string(), std::string(), st, row0, &I.sel);
    const std::string head_extents = pre.note;      // run_head's own sentence about the rows it projected
    const int32_t first_id = pre.last_top1;         // the id this run feeds at position T, and its margin: the
    const double first_margin = pre.last_margin;    // value whose equality across arms BL-113 is measured on
    if (gemm.mv_calls(Gemm::Phase::Head) != mv_head_before)
        throw std::runtime_error("muse-diag: the prefill head took mv.h's packed matvec (" +
                                 std::to_string(gemm.mv_calls(Gemm::Phase::Head) - mv_head_before) +
                                 " call(s)); the head is not a decode phase and its row projection must not change"
                                 " which kernel computes the logits");
    std::vector<float>().swap(pre.lg);
    G.prefill_s = std::chrono::duration<double>(clk::now() - t_pre0).count();

    DevBuf demb, demb_norm, dchain[2];
    // `fed` is the loop's running next-token candidate: the prefill head's top-1 until the first step runs, then
    // each step's own top-1. The run ends either by exhausting max_steps or by stop_at refusing the candidate; in
    // both cases whatever `fed` holds at the end is the final prediction this run reported and did NOT feed.
    int32_t fed = pre.last_top1;
    MuseGraph graph;
    graph.poisoned = &I.graph_poisoned;
    const bool capture = I.graph && !draft && !kv.quantized() && !kv.bounded && !getenv("G9_GEMM_PROF");
    if (capture) graph.pos.alloc(sizeof(int64_t));
    const auto bytes_before = I.sel.d2h_bytes;
    double pending_margin = pre.last_margin;
    int steps = 0;
    G.stop = "requested-count";
    MuseDecodePhase<> dec_phase(gemm, I.mv_opt);   // decode bucket + the opt-in's column, restored on every exit, a throw included
    SpecHeadBuffers spec_head;
    DevBuf undo_shadow;
    struct SpecPackedScope {
        Gemm & gemm;
        SpecPackedScope(Gemm & g, bool on) : gemm(g) { gemm.set_speculative_packed(on); }
        ~SpecPackedScope() { gemm.set_speculative_packed(false); }
    };
    const bool profile_spec = draft && getenv("G9_MUSE_SPEC_PROFILE");
    int spec_profile_tokens = 0;
    double spec_propose_s = 0, spec_blocks_s = 0, spec_head_s = 0, spec_undo_s = 0, spec_feed_s = 0;
    while (steps < max_steps) {
        if (stop_at(fed)) {
            // The loop's candidate is the run's own next prediction; refusing to feed it ends the completion with
            // that id reported as the unfed final prediction, which is the same rule the measured pass' note states.
            G.stop = "end-of-text";
            break;
        }
        if (req.on_token && !req.on_token(fed)) {
            // The caller has taken as much as it wants: asked here, before the token is fed, so the step that would
            // have consumed it never runs and `ids` stays exactly the list of tokens this run fed. Which id the argmax
            // picked is already decided by the logits; answering this question changes no arithmetic.
            G.stop = "cancelled";
            break;
        }
        const int dp = T + steps;
        const int count = draft ? std::min(req.draft_k, max_steps - steps - 1) : 0;
        const int rows = 1 + count;
        SpecPackedScope spec_dispatch(gemm, spec_fast && count > 0);
        const bool timed = profile_spec && count > 0;
        auto mark = timed ? clk::now() : clk::time_point{};
        const auto account = [&](double & seconds) {
            if (!timed) return;
            const auto now = clk::now();
            seconds += std::chrono::duration<double>(now - mark).count();
            mark = now;
        };
        std::vector<int32_t> batch{fed};
        std::unique_ptr<MuseUndo> undo;
        if (count) {
            auto proposed = draft->propose(fed, dp, count, f, emb, w.mat("output.weight"));
            batch.insert(batch.end(), proposed.begin(), proposed.end());
            G.proposals += count;
            ++G.cycles;
            account(spec_propose_s);
            undo.reset(new MuseUndo(kv, st, dp, rows, spec_fast ? &undo_shadow : nullptr));
            account(spec_undo_s);
        }
        int64_t positions[16];
        if (demb.n < (size_t) rows * E * 4) demb.alloc((size_t) rows * E * 4);
        if (demb_norm.n < (size_t) rows * E * 4) demb_norm.alloc((size_t) rows * E * 4);
        if (graph.pos.n < (size_t) rows * sizeof(int64_t)) graph.pos.alloc((size_t) rows * sizeof(int64_t));
        graph.warm = (steps == 0);
        {
            std::vector<float> hrow((size_t) rows * E);
            for (int i = 0; i < rows; ++i) {
                positions[i] = dp + i;
                embed_row(f, emb, batch[i], hrow.data() + (size_t) i * E);
            }
            ck(hipMemcpyAsync(graph.pos.p, positions, (size_t) rows * sizeof(int64_t), hipMemcpyHostToDevice, st),
               "upload decode positions");
            ck(hipMemcpyAsync(demb.p, hrow.data(), hrow.size() * 4, hipMemcpyHostToDevice, st), "upload decode embedding");
            ck(hipStreamSynchronize(st), "upload decode embedding");
        }
        k_m_rmsnorm_u<<<rows, 256, 0, st>>>(demb.as<float>(), demb_norm.as<float>(), E, c.eps);
        ck(hipGetLastError(), "decode embedding norm launch");
        if (I.stage_waits) ck(hipStreamSynchronize(st), "decode embedding norm");

        int dflip = 0;
        DevBuf * dhid = &demb_norm;
        std::string dhid_name = "embd_norm";
        for (int layer = 0; layer < n_blocks; ++layer) {
            MuseBlockCtx bc{ &c, &w, &gemm, st, layer, rows, dp, positions, "consecutive-pairs" };
            bc.suffix_stages = true;
            bc.in_name = dhid_name;
            bc.kv = &kv;
            bc.fused_workspace = workspace.as<float>();
            if (fused && !bc.fused_workspace)
                throw std::runtime_error("muse-diag: fused attention active with null workspace");
            bc.seq_cap = req.seq_cap;
            bc.stage_waits = I.stage_waits;   // same route, same discarded rows: see the prefill loop's note
            if (capture) {
                bc.stage_waits = false;
                bc.graph = &graph;
            } else {
                bc.scratch = &graph;
                bc.deferred_linear_pack = spec_fast && count > 0;
            }
            DevBuf * out = &dchain[dflip];
            muse_block_head(bc, *dhid, graph.norm, graph.q, graph.k, graph.v, graph.gate, &quiet);
            muse_block_tail(bc, graph.q, graph.k, graph.v, graph.gate, *dhid, *out, &quiet);
            if (draft) draft->capture(layer, out->as<float>(), rows);
            dhid = out;
            dhid_name = "l_out-" + std::to_string(layer);
            dflip ^= 1;
        }
        if (capture) graph.check(hipStreamSynchronize(st));
        else ck(hipStreamSynchronize(st), "cached step complete");

        account(spec_blocks_s);
        hbase.pos_first = dp;
        hbase.pos_last = dp + count;
        rep.base = hbase;
        HeadOut ho = run_head(r, rep, gemm, w, f, c, *dhid, rows, dp, dhid_name, "",
                              std::string(), std::string(), std::string(), st, 0, count > 0 && !spec_fast ? nullptr : &I.sel,
                              count > 0 && spec_fast ? &spec_head : nullptr);
        // The anchor was selected by the preceding target head. Each subsequent
        // token needs its own preceding row. Never publish a rejected token.
        G.ids.push_back(fed);
        int keep = 1;
        for (int i = 0; i < rows; ++i) {
            if (i == count) {
                fed = ho.last_top1;
                pending_margin = ho.last_margin;
                if (req.collect_margins) G.decode_margins.push_back(pending_margin);
                break;
            }
            if (!ho.selected.empty()) {
                const auto & selected = ho.selected[i];
                float best, second;
                std::memcpy(&best, &selected.score_word, sizeof best);
                std::memcpy(&second, &selected.second_word, sizeof second);
                fed = selected.best;
                pending_margin = double(best) - double(second);
            } else {
                const auto * row = ho.lg.data() + (size_t) i * c.n_vocab;
                int best = 0, second = -1;
                for (int j = 1; j < c.n_vocab; ++j) {
                    if (row[j] > row[best]) { second = best; best = j; }
                    else if (second < 0 || row[j] > row[second]) second = j;
                }
                fed = best;
                pending_margin = double(row[best]) - row[second];
            }
            if (req.collect_margins) G.decode_margins.push_back(pending_margin);
            if (fed != batch[i + 1]) break;
            if (stop_at(fed)) { G.stop = "end-of-text"; break; }
            if (req.on_token && !req.on_token(fed)) { G.stop = "cancelled"; break; }
            G.ids.push_back(fed);
            ++G.accepted;
            ++keep;
        }
        account(spec_head_s);
        if (undo) undo->commit(keep);
        account(spec_undo_s);
        if (draft) {
            draft->muse_rewind(dp + keep);
            draft->feed(dp);
        }
        account(spec_feed_s);
        if (timed) spec_profile_tokens += keep;
        steps += keep;
        if (G.stop != "requested-count") break;
    }
    if (profile_spec && G.cycles) {
        const double per = 1000.0 / G.cycles;
        const double cycle = spec_propose_s + spec_blocks_s + spec_head_s + spec_undo_s + spec_feed_s;
        fprintf(stderr, "Muse speculative phases K=%d cycles=%d committed=%d propose_ms=%.3f target_blocks_ms=%.3f "
                        "target_head_ms=%.3f undo_ms=%.3f feed_ms=%.3f cycle_ms=%.3f\n",
                req.draft_k, G.cycles, spec_profile_tokens, spec_propose_s * per, spec_blocks_s * per,
                spec_head_s * per, spec_undo_s * per, spec_feed_s * per, cycle * per);
    }
    G.graph_captures = graph.captures;
    G.graph_replays = graph.replays;
    G.decode_selection_bytes = I.sel.d2h_bytes - bytes_before;
    G.decode_s = std::chrono::duration<double>(clk::now() - dec_phase.t0).count();   // read before the guard's destructor restores

    // The same per-layer claim the measured pass checks before it reports: every layer holds exactly the prompt rows
    // plus one row per step that ran - the rows attention read are the rows these passes produced.
    for (int l = 0; l < kv.layers; ++l) {
        const int held = kv.filled[(size_t) l];
        if (held != T + steps)
            throw std::runtime_error("muse-diag: block " + std::to_string(l) + "'s KV cache holds " +
                                     std::to_string(held) + " rows after " + std::to_string(steps) +
                                     " generated step(s) and this run processed positions 0.." +
                                     std::to_string(T + steps - 1) + " = " + std::to_string(T) + " prompt rows + " +
                                     std::to_string(steps) + " step rows; the rows attention read are not the rows "
                                     "the passes produced");
    }
    if (draft) {
        fprintf(stderr, "Muse DFlash-2 K=%d cycles=%d proposed=%d accepted=%d rate=%.3f rejected=%d verified=%.3f tok/s\n",
                req.draft_k, G.cycles, G.proposals, G.accepted, G.proposals ? double(G.accepted)/G.proposals : 0.,
                G.proposals - G.accepted, G.decode_s > 0 ? steps/G.decode_s : 0.);
    }
    G.pending = fed;
    G.pending_margin = pending_margin;
    std::string note = std::to_string(steps) + " cached step(s), one token each";
    if (steps > 0)
        note += ", fed at absolute positions " + std::to_string(T) + ".." + std::to_string(T + steps - 1) +
                "; step 1's token came from this run's own top-1 at position " + std::to_string(T - 1) +
                " and every later step from the previous step's own top-1, so the loop consumed its own predictions";
    else
        note += " (none ran: this run's top-1 at position " + std::to_string(T - 1) +
                " was the id stop_at refused, so it was never fed)";
    char margin_buf[32];
    std::snprintf(margin_buf, sizeof margin_buf, "%.9g", pending_margin);
    note += "; the final prediction (id " + std::to_string(fed) + ", margin " + margin_buf +
            ") is reported and NOT part of the completion";
    // BL-113's own evidence, stated by the run: the extent the head projected, the value that extent produced, and
    // what the card had free when it was sized. A full-head run and a projected run print the same shape, so the two
    // arms differ only in the numbers themselves.
    note += "; " + head_extents;
    {
        char fm[32];
        std::snprintf(fm, sizeof fm, "%.9g", first_margin);
        note += "; the first sampled id (id " + std::to_string(first_id) + ", margin " + fm + ") is position " +
                std::to_string(T - 1) + "'s head row, which this run projected as " +
                std::to_string((long long) prefill_last_rows - row0) + " of " +
                std::to_string(prefill_last_rows) + " rows";
    }
    note += "; room charged for this ask before allocating: at least " + std::to_string(gen_room_lower) +
            " bytes (retained KV " + std::to_string(gen_seq) + " rows + " + std::to_string(gen_head_rows) +
            " projected logits rows) + " + std::to_string(MUSE_ROOM_HEADROOM_B) + " of stand-in";
    note += std::string("; card free at the head call: ") +
            (room_e == hipSuccess ? std::to_string((long long) free_at_head) + " bytes"
                                  : std::string("not reported (") + hipGetErrorString(room_e) + ")");
    // BL-116: this is the one note on the generation route that names the retained element type beside the byte
    // figure, and the generation route is the only route a quantized cache is ever built on. The accepted text said
    // `f16` unconditionally; saying that while the retained rows are codes and scales would report a KV type the run
    // did not ask for. For f16/f16 the word is the SAME word in the SAME place, so every accepted run's note is
    // byte-identical; a quantized run's note names the realized type of each plane.
    const std::string kv_type_word = kv.quantized()
        ? std::string(muse_kv_kind_name(kv.kinds.k)) + "-K/" + muse_kv_kind_name(kv.kinds.v) + "-V"
        : std::string("f16");
    note += "; retained KV " + std::to_string(kv.layers) + " layers x K and V x " + std::to_string(kv.capacity) +
            " rows x " + std::to_string(kv.kv_dim) + " " + kv_type_word + " = " + std::to_string(kv.bytes()) +
            " bytes" + kv.bytes_note() + kv.usage_note(T + steps) +
            (kv.bounded
                 ? "; bounded route: every layer advanced exactly " + std::to_string(T + steps) +
                   " absolute positions; windowed layers hold the last ring rows of what they saw, full-attention" +
                   " layers hold every row; nothing was written to disk"
                 : "; every layer checked to hold " + std::to_string(T + steps) +
                   " rows, which are the rows attention read; nothing was written to disk");
    // The schedule the run actually fed (BL-115 r6): stated, not implied, so the run report answers P1's question
    // - how many admitted batches, of what sizes - from the plan object that drove the loop. Empty when there
    // was nothing to split: a single-batch run reads exactly as it did before r6.
    if (kv.bounded && gen_chunks.size() > 1) {
        note += "; bounded chunked prefill: " + std::to_string(gen_chunks.size()) +
                " admitted batches of at most " + std::to_string(gen_stage) + " rows, sizes";
        for (size_t ci = 0; ci < gen_chunks.size(); ++ci)
            note += (ci ? " + " : " ") + std::to_string(gen_chunks[ci]);
        note += " = " + std::to_string(suffix) + " prefilled rows; every batch was admitted at or below the fixed"
                " staging cap, and the retained geometry is a single-batch run's exactly";
    }
    // Per-phase dispatch deltas (AB-1.2): the buckets are prefill (everything that is neither a decode step
    // nor a head call, this run's prefill included), decode (the cached step) and head (every run_head call).
    // BOTH arms print the same shape: an arm that took no packed call reads matvec 0. Relaxed counters, no
    // timing, so the report cannot change the schedule it describes.
    {
        const char * ph[3] = {"prefill", "decode", "head"};
        for (int p = 0; p < 3; ++p)
            note += "; dispatch " + std::string(ph[p]) + ": matvec " + std::to_string(gemm.mv_calls(Gemm::Phase(p))) +
                    " int8 slot " + std::to_string(gemm.i8_calls(Gemm::Phase(p)));
        note += std::string("; dispatches counted (G9_MUSE_MV=") + (I.mv_opt ? "1" : "0") + "), no timing taken";
    }
    if (I.graph)
        note += "; Muse graph segments captured " + std::to_string(G.graph_captures) +
                ", reused " + std::to_string(G.graph_replays) +
                " (dispatch counters exclude reuse), decode selection D2H bytes " +
                std::to_string(G.decode_selection_bytes);
    if (fused) note += "; fused online GQA, direct KV, workspace bytes " + std::to_string(muse_attn_workspace);
    G.kv_capacity = kv.capacity;
    G.kv_bytes = kv.bytes();
    G.free_at_head = room_e == hipSuccess ? (long long)free_at_head : -1;
    if (cache) note += "; prefix reused " + std::to_string(reuse) + ", suffix " + std::to_string(suffix);
    G.note = std::move(note);
    if (getenv("G9_MUSE_MV_TRACE")) {
        fprintf(stderr, "muse-batch timing: prefill_s=%.9f decode_s=%.9f steps=%d first_margin=%.9g pending_margin=%.9g\n",
                G.prefill_s, G.decode_s, steps, first_margin, pending_margin);
    }
    if (cache) {
        if (G.stop != "cancelled" && slot->complete(T+steps)) {
            ck(hipStreamSynchronize(st), "prefix publication");
            // Packed matvec decode may differ from the prefill arithmetic.
            // The immutable prompt checkpoint remains valid in that mode.
            slot->allow_append = !I.mv_opt || steps == 0;
            slot->ids = prompt;
            slot->ids.insert(slot->ids.end(),G.ids.begin(),G.ids.end());
            I.prefix = std::move(slot);
        }
    }
    return G;
}

// Teacher-forced scoring of one chunk against the loaded weights (M2.0): the surface the KLD consumer
// (g9-kld.muse.cpp) calls per chunk. Exactly n ids of `ids` are consumed; the engine adds nothing - the caller owns
// the template and the BOS. Positions are file-local 0..n-1 and the KV is fresh per call: a chunk inherits no rows,
// no positions and no counters. Rows first..n-1 of the capped full-vocab logits (the same SCALE(logit_scale)-then-
// softcap head the generation path reads, run_head being the very function that produced the accepted comparison
// files) are written contiguously to `scored_logits` at (j - first) * n_vocab: n - first rows of n_vocab floats.
// Every returned row is finite or the call throws (run_head's finite scan, run per position here).
//
// prefill = true scores with ONE real prefill of n rows through the same block chain a MuseRun's prefill runs, and
// every scored row survives that pass: all rows are kept, and one-token prompt evaluation stays on the prefill
// route, out of the optimized decode. prefill = false scores by n TEACHER-FORCED single-token forwards fed in the
// caller's id order: the loop never feeds an argmax, so a baseline and a candidate score an identical forced
// sequence row by row. The forward is the same cached-step block path generation takes; the head runs only for
// rows j >= first, so scoring stays separate from the forwards.
//
// Refusals come before device work, in muse_check_prompt's style: a null pointer, fewer than two ids, a first
// outside [0, n-1), an id outside the vocabulary, an n past the file's attention window, a card without room.
void MuseModel::score_chunk(const int32_t * ids, int n, int first, bool prefill, float * scored_logits) {
    Impl & I = *impl_;
    const MuseConfig & c = I.mc.muse;
    const int V = c.n_vocab, E = c.n_embd, n_blocks = MUSE_BLOCKS_FULL;
    const hipStream_t st = I.stream.s;
    if (I.graph_poisoned) throw std::runtime_error("muse: graph failure, retire this handle");
    Gemm & gemm = *I.gemm;
    if (!ids || !scored_logits) throw std::runtime_error("muse-score: ids and scored_logits must both be set");
    if (n < 2) throw std::runtime_error("muse-score: a scored chunk needs at least two ids, got " + std::to_string(n));
    if (first < 0 || first > n - 1)
        throw std::runtime_error("muse-score: first must be a position of the chunk: 0 <= first <= n-1 = " +
                                 std::to_string(n - 1) + ", got " + std::to_string(first));
    // Bounds first, before any read of the caller's n ids (AB-1.2): the SHARED sequence ceiling every other
    // Muse entry applies, then the file's attention window, then the card's room; only then are the ids
    // themselves looked at, so a chunk whose shape cannot run is refused without touching ids[n-1].
    if ((long long) n > muse_seq_ceiling(c))
        throw std::runtime_error("muse-score: a chunk of " + std::to_string(n) +
                                 " rows is above the shared sequence ceiling " + std::to_string(muse_seq_ceiling(c)));
    const int win = c.n_swa > 0 ? c.n_swa : c.n_ctx_train;
    if (n > win)
        throw std::runtime_error("muse-score: a chunk feeds positions 0.." + std::to_string(n - 1) +
                                 " into the file's attention window of " + std::to_string(win) +
                                 " keys; score it in shorter chunks");
    muse_check_room(c, n, prefill ? n : 1, "this scored chunk");
    for (int j = 0; j < n; ++j)
        if (ids[j] < 0 || ids[j] >= V)
            throw std::runtime_error("muse-score: id " + std::to_string(j) + " of the chunk is " + std::to_string(ids[j]) +
                                     " outside the vocabulary [0, " + std::to_string(V) + ")");

    MuseScoreTally tally(gemm, I.mv_opt, prefill ? "prefill" : "decode");   // this call's dispatches, printed on every exit

    QuietMuseReporter quiet;
    DiagReport r;
    const std::string no_dir;
    StageRow hbase;
    hbase.seq_id = 0;
    hbase.dtype = "f32";
    DiagStageReporter rep(r, no_dir, st, hbase);
    rep.save = [](const std::string &, int) { return false; };   // nothing is written; the head's file paths stay empty

    if (prefill) {
        DevBuf x, embd_norm, q, k, v, g;
        x.alloc((size_t) n * E * 4);
        embd_norm.alloc((size_t) n * E * 4);
        q.alloc((size_t) n * c.q_dim() * 4);
        k.alloc((size_t) n * c.kv_dim() * 4);
        v.alloc((size_t) n * c.kv_dim() * 4);
        g.alloc((size_t) n * c.q_dim() * 4);
        std::vector<float> host((size_t) n * E);
        for (int i = 0; i < n; ++i) embed_row(I.f, *I.emb, ids[i], host.data() + (size_t) i * E);
        ck(hipMemcpyAsync(x.p, host.data(), (size_t) n * E * 4, hipMemcpyHostToDevice, st), "score upload embedding rows");
        k_m_rmsnorm_u<<<n, 256, 0, st>>>(x.as<float>(), embd_norm.as<float>(), E, c.eps);
        ck(hipGetLastError(), "score embedding norm launch");
        ck(hipStreamSynchronize(st), "score embedding norm");
        const float * an = I.w.vec("blk.0.attn_norm.weight");
        if (!an) throw std::runtime_error("muse-diag: blk.0.attn_norm.weight was not uploaded as an fp32 array");
        DevBuf normed;
        normed.alloc((size_t) n * E * 4);
        k_m_rmsnorm<<<n, 256, 0, st>>>(embd_norm.as<float>(), an, normed.as<float>(), E, c.eps);
        ck(hipGetLastError(), "score block 0 attn_norm launch");
        ck(hipStreamSynchronize(st), "score block 0 attn_norm");
        gemm.begin();
        struct { const char * weight; DevBuf * dst; int64_t n; } proj[] = {
            { "blk.0.attn_q.weight", &q, c.q_dim() },
            { "blk.0.attn_k.weight", &k, c.kv_dim() },
            { "blk.0.attn_v.weight", &v, c.kv_dim() },
            { "blk.0.attn_gate.weight", &g, c.q_dim() },
        };
        for (auto & p : proj) {
            gemm.run(I.w.mat(p.weight), normed.as<float>(), E, p.dst->as<float>(), p.n, n);
            ck(hipStreamSynchronize(st), "score projection");
        }
        std::vector<int64_t> pos((size_t) n);
        for (int i = 0; i < n; ++i) pos[(size_t) i] = i;
        MuseKvCache kv;
        kv.init(n_blocks, n, (int) c.kv_dim());
        DevBuf * hid = &embd_norm;
        std::string hid_name = "embd_norm";
        DevBuf chain[2];
        int flip = 0;
        for (int layer = 0; layer < n_blocks; ++layer) {
            MuseBlockCtx bc{ &c, &I.w, &gemm, st, layer, n, 0, pos.data(), "consecutive-pairs" };
            bc.suffix_stages = true;
            bc.in_name = hid_name;
            bc.kv = &kv;
            bc.seq_cap = 0;
            DevBuf * out = &chain[flip];
            if (layer == 0) muse_block_tail(bc, q, k, v, g, *hid, *out, &quiet);
            else {
                DevBuf nm, pq, pk, pv, pg;
                muse_block_head(bc, *hid, nm, pq, pk, pv, pg, &quiet);
                muse_block_tail(bc, pq, pk, pv, pg, *hid, *out, &quiet);
            }
            hid = out;
            hid_name = "l_out-" + std::to_string(layer);
            flip ^= 1;
        }
        ck(hipStreamSynchronize(st), "score block chain complete");
        hbase.pos_first = first;
        hbase.pos_last = n - 1;
        rep.base = hbase;
        Gemm::PhaseGuard head_ph(gemm, Gemm::Phase::Head);   // the prefill route's head dispatch: the head bucket
        HeadOut ho = run_head(r, rep, gemm, I.w, I.f, c, *hid, n, 0, "l_out-" + std::to_string(n_blocks - 1), "",
                              std::string(), std::string(), std::string(), st);
        for (int l = 0; l < kv.layers; ++l) {
            const int held = kv.filled[(size_t) l];
            if (held != n)
                throw std::runtime_error("muse-score: block " + std::to_string(l) + "'s KV cache holds " +
                                         std::to_string(held) + " rows after a prefill of positions 0.." +
                                         std::to_string(n - 1) + "; the rows attention read are not the rows the "
                                         "pass produced, so the scored rows are not the rows that were asked for");
        }
        for (int j = first; j < n; ++j)
            std::memcpy(scored_logits + (size_t) (j - first) * V, ho.lg.data() + (size_t) j * V, (size_t) V * sizeof(float));
        return;
    }

    DevBuf demb, demb_norm, dchain[2];
    MuseKvCache kv;
    kv.init(n_blocks, n, (int) c.kv_dim());
    gemm.begin();
    MuseDecodePhase<> score_phase(gemm, I.mv_opt);   // the decode bucket AND, for an opted-in handle, the packed column:
    // these forwards are one token each, exactly what the decode column is, so the gate measures the candidate
    // path instead of the baseline path twice. The prefill route above never takes either.
    for (int j = 0; j < n; ++j) {
        const int64_t dpos = j;
        demb.alloc((size_t) E * 4);
        demb_norm.alloc((size_t) E * 4);
        std::vector<float> hrow((size_t) E);
        embed_row(I.f, *I.emb, ids[j], hrow.data());
        ck(hipMemcpyAsync(demb.p, hrow.data(), (size_t) E * 4, hipMemcpyHostToDevice, st), "score upload embedding");
        ck(hipStreamSynchronize(st), "score upload embedding");
        k_m_rmsnorm_u<<<1, 256, 0, st>>>(demb.as<float>(), demb_norm.as<float>(), E, c.eps);
        ck(hipGetLastError(), "score embedding norm launch");
        ck(hipStreamSynchronize(st), "score embedding norm");
        int dflip = 0;
        DevBuf * dhid = &demb_norm;
        std::string dhid_name = "embd_norm";
        for (int layer = 0; layer < n_blocks; ++layer) {
            MuseBlockCtx bc{ &c, &I.w, &gemm, st, layer, 1, j, &dpos, "consecutive-pairs" };
            bc.suffix_stages = true;
            bc.in_name = dhid_name;
            bc.kv = &kv;
            bc.seq_cap = 0;
            DevBuf dn, dq, dk, dv, dg;
            DevBuf * out = &dchain[dflip];
            muse_block_head(bc, *dhid, dn, dq, dk, dv, dg, &quiet);
            muse_block_tail(bc, dq, dk, dv, dg, *dhid, *out, &quiet);
            dhid = out;
            dhid_name = "l_out-" + std::to_string(layer);
            dflip ^= 1;
        }
        ck(hipStreamSynchronize(st), "score step complete");
        if (j < first) continue;   // the head runs for the scored rows only: scoring is separate from the forwards
        hbase.pos_first = j;
        hbase.pos_last = j;
        rep.base = hbase;
        Gemm::PhaseGuard head_ph(gemm, Gemm::Phase::Head);   // the scored rows' head dispatch: the head bucket
        HeadOut ho = run_head(r, rep, gemm, I.w, I.f, c, *dhid, 1, j, dhid_name, "",
                              std::string(), std::string(), std::string(), st);
        std::memcpy(scored_logits + (size_t) (j - first) * V, ho.lg.data(), (size_t) V * sizeof(float));
    }
    for (int l = 0; l < kv.layers; ++l) {
        const int held = kv.filled[(size_t) l];
        if (held != n)
            throw std::runtime_error("muse-score: block " + std::to_string(l) + "'s KV cache holds " +
                                     std::to_string(held) + " rows after scoring positions 0.." + std::to_string(n - 1) +
                                     "; the rows attention read are not the rows the passes produced");
    }
}

// The one-shot view of that path, which is what the command line calls: refuse the ask and the file while both are
// still cheap to read (metadata only, before a weight is uploaded), then run once through a handle this call owns and
// releases on the way out, including on a throw. The arithmetic, the refusals and every statement below come from
// MuseModel::run above - there is no second copy of any of them here.
MuseGenResult muse_greedy(const std::string & model_path, const std::vector<int32_t> & prompt,
                          int max_steps, const std::function<bool(int32_t)> & stop_at, int seq_cap,
                          const MuseKvPlanes & kv, const std::string & dflash, int draft_k) {
    MuseGenResult G;
    {
        GGUFFile f;
        f.open(model_path);
        const ModelConfig mc = load_config(f);
        if (mc.arch != Arch::GLIMMER)
            throw std::runtime_error("muse-diag: " + f.arch() + " is not muse-glimmer; this generator has no other arch");
        muse_check_prompt(mc.muse, prompt, max_steps, seq_cap);
        muse_check_file(f, mc.muse, MUSE_BLOCKS_FULL);
    }
    MuseModel m(model_path);
    MuseRunReq q;
    q.ids = prompt;
    q.max_steps = max_steps;
    q.seq_cap = seq_cap;
    q.kv = kv;   // BL-116: unset here means f16/f16, which is every call that existed before this parameter
    q.dflash = dflash;
    q.draft_k = draft_k;
    q.stop_at = stop_at;
    const MuseRun R = m.run(q);
    G.ids = R.ids;
    G.stop = R.stop;
    G.pending = R.pending;
    G.pending_margin = R.pending_margin;
    G.prefill_s = R.prefill_s;
    G.decode_s = R.decode_s;
    G.note = R.note;
    G.pattern = m.pattern();
    G.device_line = m.device_line();
    return G;
}

} // namespace g9
