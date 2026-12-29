#pragma once
// Fold-KV v4 HIP runtime for AMD Instinct MI50 (gfx906).
//
// Fully replaces the legacy dyadic AABB / FP64 summary tree with:
//   1. Pre-RoPE KIVI-3 cold archive (exact inverse-RoPE on ingest, forward-RoPE on decode).
//   2. Pre-RoPE RoPE-invariant subspace (M_IR) 16-token sub-block centered INT8 radar (v_dot4_i32_i8).
//   3. Z-scored Participation-Ratio adaptive page budget k_eff in [k_min, k_max].
//   4. GQA-shared Split-K Wave64 FlashDecode reading hot sinks/tail directly from d_K/d_V.
#include "fold_kv.cuh"
#include <cstddef>
#include <cstdint>

namespace g9 {

struct FoldKvConfig {
    int   d             = 256;
    int   n_query_heads = 6;     // GQA group size G = n_head / n_head_kv
    int   S             = FOLD_HOT_SINK_CAP; // sink tokens [0..S-1]
    int   C             = FOLD_CHUNK_SIZE;   // 64 tokens per cold page
    int   W             = 4;     // hot window pages (256 tokens)
    int   k_min         = 8;     // minimum unfolded cold pages per KV head
    int   k_max         = 16;    // maximum unfolded cold pages per KV head (<= FOLD_MAX_K)
    float pr_tau        = 0.7f;  // softmax temperature on top-K z-scores
    float pr_gamma      = 1.5f;  // Participation-Ratio multiplier for k_eff
    int   rope_dims     = 64;    // number of RoPE-rotated dims (partial RoPE on Qwen3.8-27B = 64)
    float rope_base     = 10000000.0f;
    int   max_chunks    = 1024;
};

struct FoldKvLayout {
    size_t row_stride  = 0; // __half elements between token slot t and t+1 (0 => Hkv * d)
    size_t head_stride = 0; // __half elements between KV head h and h+1  (0 => d)
};

// Stateful per-attention-layer Fold-KV v4 runtime for g9core integration (--kv fold / G9_FOLD_KV=1).
// Operates on post-RoPE FP16 KV slabs (token-major, head-major, or interleaved via FoldKvLayout),
// or on a compact FP16 hot ring buffer [FOLD_HOT_RING_CAP] paired with a single shared 1-layer
// FP16 prefill scratch buffer (eliminating per-layer FP16 cold storage).
class FoldKvCache {
public:
    FoldKvCache();
    ~FoldKvCache();
    FoldKvCache(const FoldKvCache &) = delete;
    FoldKvCache & operator=(const FoldKvCache &) = delete;

    // Initialize device slabs for one attention layer.
    // When skip_radar=true (e.g. models with their own sparse indexer), allocates only KIVI-3
    // cold storage and skips INT8 radar + split-K decode scratch.
    bool init(int n_head, int n_head_kv, int head_dim, int max_ctx,
              int rope_dims = 0, float rope_base = 10000.0f, bool skip_radar = false);
    void reset();

    size_t bytes() const;
    int    packed_chunks() const;

    // Pack newly aged-out cold pages into pre-RoPE KIVI-3 + 16-token M_IR centered INT8 radar.
    // When is_ring=true, d_K/d_V are indexed via fold_hot_slot(pos, S).
    void ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream,
                bool is_ring = false, FoldKvLayout layout = {});

    // Prefill helper (ring mode): reconstruct d_K_lin[0..pbase-1] / d_V_lin[0..pbase-1] from
    // KIVI-3 cold archive + FP16 hot ring buffer so prefill attention runs at full FP16 speed.
    void materialize_prefill(__half * d_K_lin, __half * d_V_lin,
                             const __half * d_K_hot, const __half * d_V_hot,
                             int pbase, hipStream_t stream,
                             FoldKvLayout lin_layout = {}, FoldKvLayout hot_layout = {});

    // Prefill helper (ring mode): pack newly aged-out cold pages from linear d_K_lin/d_V_lin
    // into KIVI-3 and update the compact FP16 hot ring buffer d_K_hot/d_V_hot.
    void ingest_prefill(const __half * d_K_lin, const __half * d_V_lin,
                        __half * d_K_hot, __half * d_V_hot,
                        int pbase, int nt, hipStream_t stream,
                        FoldKvLayout lin_layout = {}, FoldKvLayout hot_layout = {});

    // Gather n_pos arbitrary token positions (from d_positions, or 0..n_pos-1 if null) into
    // contiguous token-major FP16 buffers d_K_out/d_V_out [n_pos, Hkv, d] from KIVI-3 + hot ring.
    void gather_kv(const int32_t * d_positions, int n_pos,
                   const __half * d_K_hot, const __half * d_V_hot,
                   __half * d_K_out, __half * d_V_out,
                   int n_kv, hipStream_t stream,
                   bool is_ring = true, FoldKvLayout hot_layout = {});

    // Run Fold-KV v4 decode for a single token (n_kv keys in K/V). Returns false when n_kv is still
    // within the hot-window / short-context threshold (caller falls back to dense FP16 FlashDecode).
    // When is_ring=true, d_K/d_V are indexed via fold_hot_slot(pos, S).
    // Optional d_sink ([n_head]) adds a learned per-head attention sink logit (value 0).
    bool decode_attn(
        const float  * d_q,        // [n_head, head_dim] post-RoPE FP32 query
        const __half * d_K,        // post-RoPE FP16 keys (linear or ring)
        const __half * d_V,        // FP16 values (linear or ring)
        const float  * d_gate,     // [n_head, head_dim] optional sigmoid gate (nullable)
        float        * d_out,      // [n_head, head_dim] FP32 output
        int            n_kv,
        float          attn_scale,
        hipStream_t    stream,
        bool           is_ring = false,
        FoldKvLayout   layout  = {},
        const float  * d_sink  = nullptr
    );

private:
    struct Impl;
    Impl * impl_ = nullptr;
};

} // namespace g9
