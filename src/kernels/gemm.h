// Batched prefill matmuls (ruby): weights dequantised to fp16 on the fly (any layout: ROW, R4, v4) and multiplied by
// rocBLAS. ggml's dequantisers define the values (the same numbers ggml's CPU / CUDA paths produce), so the GEMM
// differs from llama.cpp's MMQ only in activation precision (fp16 here, q8_1 there) and summation order.
#pragma once
#include <functional>
#include <hip/hip_runtime.h>
#include "mv.h"
#include "device.h"
#include <vector>
#include <atomic>

namespace g9 {

bool dq_supported(ggml_type t);
bool dq8_supported(ggml_type t);
// int8 weights of matrix 0 of W (ruby): wq [N][K], ws [N][K/32 * sp] (scale a 32 or, sp 2, a 16 weights), wm [N][K/16]
// (the additive constants of the affine types; untouched for the others)
void dq8(const DevMat & W, int8_t * wq, float * ws, float * wm, int sp, hipStream_t st, int8_t * wsi = nullptr, float * wsd = nullptr);
bool dq8_v3(const V4Layout & L);   // superblock types: the V3 per-16 GEMM (int8 sub-scales x a D a superblock)
// matrix mat of W -> out, fp16. trans = false: [N][K] row-major; trans = true: [K][N] row-major
// ldo (trans only): fp16 values between k rows (0: N), for matrices concatenated along N
void dq_f16(const DevMat & W, int64_t mat, void * out, bool trans, hipStream_t s, int64_t ldo = 0);   // out: fp16
void f32_to_f16(const float * x, void * y, int64_t n, hipStream_t s);
// tiled fp16 matrix transpose: src [rows][cols] -> dst [cols][rows]
void h_trans(const void * src, void * dst, int rows, int cols, hipStream_t s);

// a stream on the first n CUs (n <= 0: all). HIP gives a stream with a CU mask a hardware queue of its own; plain streams
// share 4, and a stream behind another one's kernels in the same queue waits for them.
hipStream_t stream_own_queue(int n);

class Gemm {
public:
    explicit Gemm(hipStream_t s, bool own_queue = false);   // own_queue: the dequantising stream on a hardware queue of its own
    ~Gemm();
    // out[nt][N] (fp32, ldo floats between tokens) = x[nt][K] (fp32, ldx) . W^T
    void run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt);
    // nw (<= 4) matrices of the same K on the same x: one GEMM over the concatenated weights; out[j] gets W[j]'s
    // [nt][N_j] (ld N_j). All types must be dq_supported.
    void run_multi(const DevMat * const * W, int nw, const float * x, int64_t ldx, float * const * out, int nt);
    // W (the fp16 path's) on fp16 rows: out[nt][N] = x[nt][K] . W^T, both packed
    void run_h(const DevMat & W, const void * x, void * out, int nt);
    // nw (<= 4) matrices of the same K on packed fp16 rows x[nt][K]: concatenated packed fp16 out[nt][sum N_j]
    void run_multi_h(const DevMat * const * W, int nw, const void * x, void * out, int nt);
    // a new chunk: the matmuls will (probably) come in the order of the last chunk; weights of matmul i + 1 are
    // dequantised on a second stream while matmul i runs (G9_GEMM_SYNC=1: off). A different order falls back.
    void begin();
    // x is half of each input row on this card (row split): K / 2 floats a token, cut in pieces of xj_kd. run() quantises its
    // half and xjoin exchanges the int8 form (the 32-blocks are independent: the whole row's numbers). Set for one run().
    std::function<void(const void * src, void * dst, int w, int n)> xjoin;   // n rows of w ints -> this half's places in n rows of 2 w
    int xj_kd = 0;
    static bool int8_path(const DevMat & W);
    // The decode column an engine opts into (Muse, PERF-1A): with a handle's flag on, its int8 run_multi at
    // nt == 1 goes through mv.h's packed matvecs - the weights read once in their quantised form, where the
    // slot path repacks every matrix a call. The mv arithmetic is q8_1 activations: equal to the slot path
    // within its rounding, not bit-identical. Only MuseDecodePhase (muse_diag.hip) ever moves the flag, and
    // only for an opted-in handle's incremental generation or teacher-forced scoring; a handle that never
    // takes that phase runs the schedule below unchanged.
    enum class Phase { Prefill, Decode, Head };   // which bucket the dispatch counters below take
    struct PhaseGuard;                             // defined in muse_diag.hip: a scoped counter bucket (a nested class sees the privates)
    void set_phase(Phase p) { phase_ = p; }
    // Opt into the measured fused routes. The fixture can force a supported
    // candidate to measure crossovers, including routes with no speedup.
    void set_skinny(bool on, bool force = false) { skinny_ = on; skinny_force_ = on && force; }
    // Scoped by the Muse generation caller. A rejected packed group launches nothing.
    void set_packed_generation(bool on) { packed_generation_ = on; }
    void set_speculative_packed(bool on) { speculative_packed_ = on; }
    bool packed_generation() const { return packed_generation_; }
    bool try_packed(const DevMat * const * W, int nw, const float * x, int64_t ldx,
                    float * const * out, int nt);
    bool try_packed_glu(const DevMat & up, const DevMat & gate, const float * x, float * out);
    void set_decode_mv(bool on) { decode_mv_ = on; }   // moved only by a MuseDecodePhase
    unsigned long long mv_calls(Phase p) const { return mv_calls_[(int) p].load(std::memory_order_relaxed); }
    unsigned long long i8_calls(Phase p) const { return i8_calls_[(int) p].load(std::memory_order_relaxed); }
    void set_stream(hipStream_t s);   // the old one must be idle
    // causal attention of nt query tokens at positions pbase .. pbase + nt - 1 over an f16 KV cache (key row stride
    // n_head_kv * hd halves): ao[nt][n_head][hd] = softmax(scale q k^T) v * sigmoid(gate) (gate null: no gate); q / gate [nt][n_head][hd] fp32
    // win 0 (the default, and every caller except the Muse sliding blocks): plain causal, exactly as every accepted
    // route ran. win > 0: a query at position q additionally drops keys before q - win + 1, the published sliding
    // rule (a window of W keeps W keys including the query's own). A query inside its first window has boundary 0:
    // the same keys, in the same order, summed the same way - bit-identical, not merely equal.
    void attn(const float * q, const void * kc, const void * vc, const float * gate, float * ao, int nt, int pbase,
              int n_head, int n_head_kv, int hd, float scale, int win = 0);
    double dq_ms = 0, mm_ms = 0;   // G9_GEMM_PROF=1: per-phase times (synchronising; turns the overlap off)
private:
    struct Grp {
        const DevMat * w[4] = {};
        int n = 0;
        bool i8 = false, mn = false;   // int8 path; affine member(s)
        bool v3 = false;               // int8 per-16 group on k_mmq3 (G9_GEMM_V3=0: off)
        int sp = 1;                    // int8: scales a 32-block
        bool q8v = false;              // int8: Q8_0 v4 weights read by k_mmq itself (no dequant, no slot)
        size_t bytes() const;          // slot bytes
        int64_t N() const { int64_t s = 0; for (int j = 0; j < n; ++j) s += w[j]->L.N; return s; }
        bool operator==(const Grp & o) const { if (n != o.n) return false; for (int j = 0; j < n; ++j) if (w[j] != o.w[j]) return false; return true; }
    };
    void prepare_packed(const float * x, int64_t K, int nt, int padded = 0);
    void prefetch(int i);
    void run_i8(const Grp & g, const float * x, int64_t ldx, float * const * out, int nt);
    void dq_group(const Grp & g, void * dst, bool trans, hipStream_t s);
    hipStream_t st_, sdq_ = nullptr;
    void * h_ = nullptr;           // rocblas_handle
    DevBuf xh_, oh_;               // fp16 activation / output scratch
    DevBuf aq_, as_, ap_, ao_;
    DevBuf part_;                  // int8 path: split-K partials [ks][T][N] (k_mmq)
    DevBuf qx_;                    // int8 path: activations (int8, scales, 16-sums)     // attention: q fp16, scores fp32, probabilities fp16, output fp32
    DevBuf qh_;                    // xjoin: this card's half of qx_
    DevBuf q8_;                    // decode column: the q8_1 form of x for the mv.h matvecs
    bool skinny_force_ = false;
    unsigned long long skinny_dispatches_ = 0;
    bool skinny_ = false;          // gfx906 fused float GEMV/GEMM, G9_GEMM_SKINNY=1
    DevBuf packed_tail_out_;
    bool speculative_packed_ = false;
    bool packed_generation_ = false;
    unsigned long long packed_groups_ = 0, packed_glus_ = 0, packed_fusions_ = 0, packed_splits_ = 0;
    bool decode_mv_ = false;       // the decode column's flag: moved only by a MuseDecodePhase (off)
    Phase phase_ = Phase::Prefill; // run_multi's counter bucket: off decode it is the prefill bucket
    // Per-phase dispatch counters (AB-1.2): the deltas between the arms are the dispatch evidence, and they
    // are relaxed atomics, so the evidence exists in BOTH arms with no timing and no schedule effect.
    std::atomic<unsigned long long> mv_calls_[3] = {}, i8_calls_[3] = {};
    void count(Phase p, bool mv) { (mv ? mv_calls_ : i8_calls_)[(int) p].fetch_add(1, std::memory_order_relaxed); }
    DevBuf slot_[2];               // fp16 weights: prefetched (slot i & 1 for matmul i), or dequantised in place (slot 0)
    Grp slot_mat_[2];
    int slot_pos_[2] = {-1, -1};
    hipEvent_t ev_dq_[2] = {}, ev_mm_[2] = {};
    std::vector<Grp> sched_, cur_;
    int pos_ = 0;
    bool off_ = false, pipe_ = true;
    bool prof_ = false;
};

} // namespace g9
