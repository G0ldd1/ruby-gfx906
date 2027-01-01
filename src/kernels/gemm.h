// Batched prefill matmuls (ruby): weights dequantised to fp16 on the fly (any layout: ROW, R4, v4) and multiplied by
// rocBLAS. ggml's dequantisers define the values (the same numbers ggml's CPU / CUDA paths produce), so the GEMM
// differs from llama.cpp's MMQ only in activation precision (fp16 here, q8_1 there) and summation order.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <hip/hip_runtime.h>
#include "mv.h"
#include "device.h"
#include <vector>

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
void h_trans(const void * src, void * dst, int rows, int cols, hipStream_t s, int ld = 0);   // ld: dst's row stride (0: rows)

// a stream on the first n CUs (n <= 0: all). HIP gives a stream with a CU mask a hardware queue of its own; plain streams
// share 4, and a stream behind another one's kernels in the same queue waits for them.
hipStream_t stream_own_queue(int n);

// out[j][nt][N[j]] += s[j] * B[j] (A[j] x), n <= 4 LoRA pairs on the same x[nt][K]: A [r][K], B [r / 4][N][4], fp16,
// r and K multiples of 4
struct LowRankMul {
    const void * A[4], * B[4];
    float * y[4];
    float s[4];
    int N[4], r0[5], g0[5];          // r0: first row of pair j in the shared A x; g0: first group of 256 outputs
    int n, K;
};
// decode: up to a few columns, each with the same arithmetic whatever nt is; ax: nt * r0[n] floats of scratch
void low_rank_ax(const LowRankMul & m, const float * x, float * ax, int nt, hipStream_t s);   // its first half
// gate (pair 0) and up (pair 1), same N: SwiGLU of y + LoRA into h (fp32) and q8 (q8_1); y is only read
void low_rank_glu(const LowRankMul & m, const float * x, float * ax, float * h, void * q8, int nt, hipStream_t s);
void low_rank_mv(const LowRankMul & m, const float * x, float * ax, int nt, hipStream_t s);

class Gemm {
public:
    explicit Gemm(hipStream_t s, bool own_queue = false);   // own_queue: the dequantising stream on a hardware queue of its own
    ~Gemm();
    // out[nt][N] (fp32, ldo floats between tokens) = x[nt][K] (fp32, ldx) . W^T
    void run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt);
    // out[nt][N] = (silu(g) u)[nt][K] . W^T, all packed; g may be overwritten with the product
    void run_glu(const DevMat & W, float * g, const float * u, float * out, int nt);
    // the same as run() for F32, F16 and BF16 weights with everything in fp32: run() rounds the weights and x to fp16. Other types: run()
    void run_f32(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt);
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
    void low_rank(const LowRankMul & m, const float * x, int nt);   // a prefill chunk: fp32 GEMMs
    // G9_HC_PQ: a kernel before the GEMM can write x's int8 rows itself. qx_for gives their places for nt rows of K
    // (run_i8's buffers and layout: xq [nt][K], xd [nt][K / 32], xs [nt][K / 16]); preq(x, nt, K) then has the next
    // run_i8, if it is on exactly that x (ldx K, nt rows, no xjoin), skip its k_qx. Any other run_i8 drops it.
    void qx_for(int nt, int64_t K, int8_t ** xq, float ** xd, float ** xs, bool need_xs = true);
    void preq(const float * x, int nt, int64_t K) { pq_x_ = x; pq_nt_ = nt; pq_K_ = K; }
    // Opt into the fused routes for reads of a few tokens (G9_GEMM_SKINNY=1, gemm_skinny.inc). force: any supported shape,
    // for the measuring tool, also where it is not faster.
    void set_skinny(bool on, bool force = false) { skinny_ = on; skinny_force_ = on && force; }
    // the int8 activations round halves to even, as decode kernels that do so (Cascade-3's for IQ4_NL, Q5_0 and Q5_1)
    void set_even(bool on) { even_ = on; }
    void set_stream(hipStream_t s);   // the old one must be idle
    // causal attention of nt query tokens at positions pbase .. pbase + nt - 1 over a KV cache (kv_type: 0 f16, 1 q8_0):
    // ao[nt][n_head][hd] = softmax(scale q k^T) v * sigmoid(gate) (gate null: no gate); q / gate [nt][n_head][hd] fp32
    void attn(const float * q, const void * kc, const void * vc, const float * gate, float * ao, int nt, int pbase,
              int n_head, int n_head_kv, int hd, float scale, int kv_type = 0, int64_t stride = 0, size_t budget_mb = 0);
    // stride: f16 values between two positions' rows (0: n_head_kv * hd); budget_mb: scores and probabilities (0: G9_ATTN_PF_MB)
    // grow what attn() will ask for over a prompt of nt_max-token chunks reaching nk_max keys, once, up front
    // (G9_PF_PIPE: a grow mid-prompt syncs the stream, and that stream's tail is the hop of the chunk before)
    void attn_reserve(int nt_max, int nk_max, int n_head, int n_head_kv, int hd, int kv_type);
    // Lightning indexer scores: scores[nt][count] = rsqrt(dim * heads) * sum_h weights[t][h] * max(0, q[t][h] . keys[pos])
    // q: [nt][heads][dim] fp32; weights: [nt][heads] fp32; keys: [count][dim] fp16; positions > base + t left untouched.
    void index_scores(const float * q, const float * weights, const void * keys, float * scores,
                      int nt, int count, int base, int heads, int dim);
    // Outlier columns. The int8 rows have one scale for 64 inputs, and in a model's hidden state a few fixed columns are far
    // larger than their neighbours, which they coarsen. While calibrate(true) is on, each Q4_K / Q5_K group that run_multi
    // sees for the first time gets the XC columns of its input whose removal lowers the scales most. From then on q4s reads leave
    // them out of the int8 rows and add them in fp32, with the mins' GEMM. false: the schedule starts anew.
    // A model that never calibrates does not read through q4s: without this its rows are too coarse.
    void calibrate(bool on, int64_t max_k = 0);   // max_k: groups with at most that many inputs
    static constexpr int XC = 16;
    // q4v by default. Its replies differ from k_mmq's, so a model asks for it; G9_MMQ_Q4V=1 is every model, 0 none.
    void q4v_default(bool on) { q4v_def_ = on; }
    double dq_ms = 0, mm_ms = 0;   // G9_GEMM_PROF=1: per-phase times (synchronising; turns the overlap off)
private:
    struct XCol { DevBuf w, idx, mask; };   // w [N][XC] fp32 weights, idx [XC], mask [K / 32]: bit j of word b is column 32 b + j
    struct Grp {
        const DevMat * w[4] = {};
        int n = 0;
        bool i8 = false, mn = false;   // int8 path; affine member(s)
        bool v3 = false;               // int8 per-16 group on k_mmq3 (G9_GEMM_V3=0: off)
        int sp = 1;                    // int8: scales a 32-block
        bool q8v = false;              // int8: Q8_0 v4 weights read by k_mmq itself (no dequant, no slot)
        bool q4v = false;              // Q4_K / Q5_K: the slot holds the Q8_0 v4 layout and the mins, for k_mmq_sg / k_mmq_pf
        bool q4s = false;              // int8: Q4_K / Q5_K weights repacked in the slot with their integer sub-scales, for k_mmq_sg<true>
        const XCol * xc = nullptr;     // q4s: outlier columns, or none
        int64_t mk() const { return w[0]->L.K / 32 + (xc ? XC : 0); }   // q4v / q4s: inner size of the mins' GEMM
        size_t bytes() const;          // slot bytes
        size_t raw_bytes() const;      // [int8 N x K][scales][mins a 16-block]: dequantised rows (q4v: in raw_, only until they are packed)
        size_t m32_off() const;        // q4v, q4s: offset of the mins in the slot, one a 32-block, behind the packed weights
        int64_t N() const { int64_t s = 0; for (int j = 0; j < n; ++j) s += w[j]->L.N; return s; }
        bool operator==(const Grp & o) const { if (n != o.n || i8 != o.i8 || mn != o.mn || v3 != o.v3 || sp != o.sp || q8v != o.q8v || q4v != o.q4v || q4s != o.q4s || xc != o.xc) return false; for (int j = 0; j < n; ++j) if (w[j] != o.w[j]) return false; return true; }
    };
    void prefetch(int i);
    void pick_columns(const Grp & g, const float * x, int64_t ldx, int nt);
    std::map<const DevMat *, std::unique_ptr<XCol>> xcol_;   // by the group's first matrix
    bool calib_ = false, calib_done_ = false, q4v_def_ = false;
    int64_t calib_k_ = 0;
    const float * glu_u_ = nullptr;   // during run_glu: the input is silu(x) times this
    void run_i8(const Grp & g, const float * x, int64_t ldx, float * const * out, int nt);
    void dq_group(const Grp & g, void * dst, bool trans, hipStream_t s);
    hipStream_t st_, sdq_ = nullptr;
    void * h_ = nullptr;           // rocblas_handle
    DevBuf xh_, oh_;               // fp16 activation / output scratch
    DevBuf aq_, as_, ap_, ao_, ak_, av_;
    DevBuf part_;                  // int8 path: split-K partials [ks][T][N] (k_mmq)
    DevBuf qx_;                    // int8 path: activations (int8, scales, 16-sums)     // attention: q fp16, scores fp32, probabilities fp16, output fp32
    DevBuf lra_, lrb_, lry_;       // low_rank: A and B in fp32, A x
    DevBuf xs32_;                  // q4v, q4s: activation sums a 32-block (q4s: fp16, k_xs16)
    DevBuf raw_;                   // q4v: one group's dequantised rows on their way into a slot; both slots use it, one after the other
    DevBuf qh_;                    // xjoin: this card's half of qx_
    DevBuf wf32_;                  // run_f32: the weights in fp32, [N][K]
    bool even_ = false;
    bool skinny_force_ = false;
    unsigned long long skinny_dispatches_ = 0;
    bool skinny_ = false;          // gfx906 fused float GEMV/GEMM, G9_GEMM_SKINNY=1
    DevBuf slot_[2];               // fp16 weights: prefetched (slot i & 1 for matmul i), or dequantised in place (slot 0)
    Grp slot_mat_[2];
    int slot_pos_[2] = {-1, -1};
    hipEvent_t ev_dq_[2] = {}, ev_mm_[2] = {};
    std::vector<Grp> sched_, cur_;
    int pos_ = 0;
    bool off_ = false, pipe_ = true;
    bool prof_ = false;
    const float * pq_x_ = nullptr;   // preq
    int pq_nt_ = 0;
    int64_t pq_K_ = 0;
};

} // namespace g9
