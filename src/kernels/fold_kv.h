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
    int   S             = 4;     // sink tokens [0..S-1]
    int   C             = FOLD_CHUNK_SIZE; // 64 tokens per cold page
    int   W             = 4;     // hot window pages (256 tokens)
    int   k_min         = 4;     // minimum unfolded cold pages per KV head
    int   k_max         = 16;    // maximum unfolded cold pages per KV head (<= FOLD_MAX_K)
    float pr_tau        = 0.5f;  // softmax temperature on top-K z-scores
    float pr_gamma      = 1.5f;  // Participation-Ratio multiplier for k_eff
    int   rope_dims     = 64;    // number of RoPE-rotated dims (partial RoPE on Qwen3.8-27B = 64)
    float rope_base     = 10000000.0f;
    int   max_chunks    = 1024;
};

// Stateful per-attention-layer Fold-KV v4 runtime for g9core integration (--kv fold / G9_FOLD_KV=1).
// Operates on post-RoPE FP16 KV slabs [n_kv, n_head_kv, head_dim] produced by g9core's k_attn_prep.
class FoldKvCache {
public:
    FoldKvCache();
    ~FoldKvCache();
    FoldKvCache(const FoldKvCache &) = delete;
    FoldKvCache & operator=(const FoldKvCache &) = delete;

    // Initialize device slabs for one attention layer.
    bool init(int n_head, int n_head_kv, int head_dim, int max_ctx,
              int rope_dims = 0, float rope_base = 10000.0f);
    void reset();

    // Pack newly aged-out cold pages into pre-RoPE KIVI-3 + 16-token M_IR centered INT8 radar.
    void ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream);

    // Run Fold-KV v4 decode for a single token (n_kv keys in K/V). Returns false when n_kv is still
    // within the hot-window / short-context threshold (caller falls back to dense FP16 FlashDecode).
    bool decode_attn(
        const float  * d_q,        // [n_head, head_dim] post-RoPE FP32 query
        const __half * d_K,        // [n_kv, n_head_kv, head_dim] post-RoPE FP16 keys
        const __half * d_V,        // [n_kv, n_head_kv, head_dim] FP16 values
        const float  * d_gate,     // [n_head, head_dim] optional sigmoid gate (nullable)
        float        * d_out,      // [n_head, head_dim] FP32 output
        int            n_kv,
        float          attn_scale,
        hipStream_t    stream
    );

private:
    struct Impl;
    Impl * impl_ = nullptr;
};

} // namespace g9
