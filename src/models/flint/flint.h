// Flint (arch "flint", RecursiveSI) forward pass: decode one token, or a chunk of up to n_ubatch tokens (prefill)
// through the same kernels with a token dimension. The arithmetic is llama.cpp's (src/models/flint.cpp, the KLD
// reference): per-head q / k RMS norms, NEOX RoPE on the sliding-window layers only, attention with a learned sink
// logit per head, a dense SwiGLU FFN in the first layers, then a sigmoid-routed MoE plus an ungated shared expert.
#pragma once
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#include "ckpt.h"
#include "config.h"
#include "dgraph.h"
#include "fold_kv.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

bool flint_is_mat(const TensorInfo & t);   // the tensors Flint uploads as matrices (Weights::load is_mat)

struct FlintOptions {
    int n_ctx = 4096;
    int n_ubatch = 1024;       // the most tokens forward() takes at once (G9_FLINT_UB in the tools)
    bool all_logits = false;   // forward(all) of more than one token (g9-kld): a logits row a chunk token
    int spec_rows = 0;         // forward(all) of up to spec_rows (<= 8) tokens without all_logits: a speculative verify
    int swa_keep = 0;          // extra sliding-window ring rows: set_n_past back by up to n_ubatch + swa_keep tokens needs no checkpoint
    bool kv_fold = false;      // Fold-KV v4.1 on full-attention NoPE layers (--kv fold / G9_FOLD_KV=1)
};

class Flint {
public:
    Flint(const GGUFFile & f, const FlintConfig & c, const FlintOptions & o);
    ~Flint();

    const FlintConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_ubatch() const { return T_; }
    int n_past() const { return n_past_; }
    // the smallest position set_n_past can go back to without a restore: the rings still hold the window before it
    int rewind_min() const;
    void reset();                                          // empty sequence (the caches are overwritten as it grows)
    void set_n_past(int n) { n_past_ = n; }                // back within the rings (rewind_min), or after a verify
    void set_restored(int n) { n_past_ = n; hw_ = n; }     // after a restore of state_regions() taken at n
    // the most rows (<= want) a speculative verify at n_past() can take with the decode's kernel for each (it must not
    // cross the k_attn -> k_attn_gq switch of the full-attention layers)
    int verify_rows(int want) const;
    std::vector<StateRegion> state_regions();              // what a rewind needs: the sliding-window rings
    const float * decode(int token) { return forward(&token, 1, false); }
    // nt <= n_ubatch tokens at n_past ..: device logits of the last token, or (all) of each token ([nt] rows)
    const float * forward(const int * toks, int nt, bool all);
    void logits_to_host(float * out) const;                // the last forward's last token: n_vocab() floats, synchronous
    void logits_to_host(float * out, int t) const;         // token t of the last forward(all)
    void topk_to_host(int K, int32_t * ids, float * vals); // the K (1 .. 64) largest logits of the last row, sorted
    hipStream_t stream() const { return st_; }

private:
    struct Layer {
        bool swa = false, rope = false, moe = false;
        int rows = 0, ring = 0;   // cache rows; ring = rows for the sliding-window layers, 0 for full attention
        DevBuf k, v;              // f16 [n_head_kv][rows][128], head-major
        DevBuf rb;                // the router in BF16 [n_expert][n_embd] (decode)
    };
    void run(int nt, bool all);
    void layer(int il);
    int cur_il_ = 0;             // the layer layer() runs
    unsigned warmed_ = 0;        // decode graph variants that ran once without a graph
    void mvq(const DevMat & W, const void * xq, float * out, int64_t os);   // out [nt_][os] = W . xq (q8_1 rows)
    bool mmq_dense(const DevMat & W, const void * xq, float * out, int64_t os);
    void mvd(const float * W, int K, int N, const float * x, float * out);  // fp32 [N][K] (the router)
    void ffn(const std::string & p, const std::string & sfx, int F, float * out);   // dense SwiGLU of xq_ -> out [nt_][E]
    void moe(const std::string & p);                                         // routed experts of xq_ -> dn_ (+ rows_)
    const DevMat & M(const std::string & n) const { return w_.mat(n); }
    const float * V(const std::string & n) const { return w_.vec(n); }

    const GGUFFile & f_;
    FlintConfig c_;
    FlintOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    hipStream_t st_ = nullptr;
    void * rb_ = nullptr;        // rocblas_handle (prefill router GEMM)
    int n_past_ = 0, T_ = 1, nt_ = 1;
    int hw_ = 0;                 // the furthest position written to the rings (+1): rejected drafts go past n_past_
    bool all_ = false;
    std::vector<Layer> L_;
    bool kv_fold_ = false;
    std::vector<std::unique_ptr<FoldKvCache>> fold_kv_;
    std::vector<int> slim_past_;
    DevBuf fold_pf_k_, fold_pf_v_;   // shared 1-layer head-major [HK][batch + ring][D] fp16 prefill scratch for --kv fold
    // scratch (device), sized for T_ tokens
    DevBuf h_, h2_, xn_, xq_, q_, k_, v_, at_, oq_, ao_, fg_, fq_, sh_, route_, sel_, gu_, rsc_, hq_, dn_, yg_, rows_, logit_;
    DevBuf apart_, acnt_, tkv_, tki_, dit_;
    std::vector<float> hrow_;
    std::vector<int> hids_, hrow_tok_, dit_h_;
    int rows_max_ = 0, dit_nc_ = 0, dit_sl_ = 0;
    bool moe_srow_ = false;      // the last moe() grouped rows (prefill): k_moe_out reads srow
    float * tkh_ = nullptr;      // pinned top-K values / ids
    float * pin_ = nullptr;      // pinned (mapped, coherent): the decode step's embedded row, then its position (int bits)
    float * pind_ = nullptr;     // its device address
    bool vb_ = false;            // this forward is a verify batch (2 .. FLINT_VB tokens): decode kernels with a token dimension
    bool norm_ready_ = false, shexp_done_ = false;   // decode fusions: next norm done, shared expert done
    void moe_rms(int il, const float * dn, int K, const float * w);
    DevBuf gpb_, gcnt_;           // k_attn_gq: split partials, counters
    DevBuf vpb_, vcnt_;           // k_attn_vt (verify batch): split partials, counters
    DevBuf stg_;                 // the decode graph's input: that row and position on the device
    DGraphs dg_;                 // decode steps as graphs, key (1, attention split)
    const int * dpos_ = nullptr; // decode graph: the position from the device
    int att_sp_ = getenv("G9_ATT_SPLIT") ? atoi(getenv("G9_ATT_SPLIT")) : 8;
    int att_smin_ = getenv("G9_ATT_SMIN") ? atoi(getenv("G9_ATT_SMIN")) : 2048;
};

} // namespace g9
