#pragma once
// Experimental MonoidFoldCache (Fold-KV v3.1) HIP kernels for AMD Instinct MI50 (gfx906).
//
// Two-kernel decode split to preserve VGPR occupancy on gfx906 (256 VGPRs/SIMD):
//   1. fold_kv_route()  : O(J log M) dyadic AABB beam search + v_dot4_i32_i8 INT8 sketch / IR-Q4 hybrid
//                         leaf radar + ||W_h||_op-weighted block selection with LRU hysteresis bonus.
//   2. fold_kv_decode() : Fused Wave64 split-KV attention over FP16 hot tokens, on-the-fly v_bfe_u32
//                         unpacked 3-bit KIVI cold blocks, and FP64 summary bins (+log|D|) with online
//                         FP64 Edmundson-Madansky Z_g^+ and W_O error certification.
#include "fold_kv.cuh"
#include <cstddef>
#include <cstdint>

namespace g9 {

enum FoldRadarMode : int {
    FOLD_RADAR_IR_Q4       = 0,
    FOLD_RADAR_INT8_SKETCH = 1,
    FOLD_RADAR_HYBRID      = 2,
};

struct FoldKvConfig {
    int   d                 = 128;
    int   n_query_heads     = 4;   // GQA group size G for one KV head
    int   S                 = 4;   // sink tokens
    int   C                 = FOLD_CHUNK_SIZE; // 64
    int   W                 = 4;   // hot window chunks
    int   J                 = 8;   // dyadic beam width
    int   P                 = 8;   // unfolded cold block cap (B = C = 64 in v3.1 kernel)
    int   k_s               = 2;   // shared top-k_s picks
    int   k_g               = 2;   // per-head top-k_g picks
    int   sketch_rank       = 16;  // d / 8 (must be multiple of 4 for v_dot4_i32_i8)
    int   eta               = 1;   // 1: include monoid summary bins, 0: truncate
    int   radar_mode        = FOLD_RADAR_HYBRID;
    float hybrid_sketch_w   = 0.5f;
    int   max_chunks        = 1024;
    bool  post_rope_keys    = false; // true when hot/cold keys are already RoPE-rotated (e.g. g9core KV cache)
};

// Contiguous SoA dyadic tree slabs on device (permanent nodes [0, max_perm) + ephemeral spine).
struct FoldTreeDeviceView {
    __half  * k_min       = nullptr; // [total_nodes, d] outward-rounded FP16 lower bound
    __half  * k_max       = nullptr; // [total_nodes, d] outward-rounded FP16 upper bound
    double  * sum_k       = nullptr; // [total_nodes, d] exact post-RoPE sum of quantized K
    double  * sum_v       = nullptr; // [total_nodes, d] exact sum of quantized V
    int32_t * count       = nullptr; // [total_nodes]
    int32_t * tok_start   = nullptr; // [total_nodes]
    int32_t * chunk_start = nullptr; // [total_nodes]
    int32_t * left        = nullptr; // [total_nodes] (-1 for leaf)
    int32_t * right       = nullptr; // [total_nodes] (-1 for leaf)
    int32_t * leaf_ids    = nullptr; // [max_chunks] chunk_idx -> leaf node_id
};

// Contiguous KIVI-3 cold archive slabs on device (or pinned host memory via UVA/zero-copy).
struct FoldColdArchiveView {
    uint32_t * k_codes = nullptr; // [max_chunks, C, ceil(d/10)] packed 3-bit K codes
    __half   * k_low   = nullptr; // [max_chunks, d]
    __half   * k_alpha = nullptr; // [max_chunks, d]
    uint32_t * v_codes = nullptr; // [max_chunks, C, ceil(d/10)] packed 3-bit V codes
    __half   * v_low   = nullptr; // [max_chunks, C, d/32]
    __half   * v_alpha = nullptr; // [max_chunks, C, d/32]
};

// Leaf radar slabs on device (INT8 whitened block sketches + optional IR-Q4 sub-block scores).
struct FoldRadarView {
    int8_t  * sketch_a_i8   = nullptr; // [max_chunks, sketch_rank]
    float   * sketch_scale  = nullptr; // [max_chunks]
    __half  * sketch_std    = nullptr; // [max_chunks, sketch_rank]
    float   * ir_scores     = nullptr; // optional pre-scored [G, J] or [G, max_chunks]
};

// Routing outputs produced by fold_kv_route() and consumed by fold_kv_decode().
struct FoldRouteResult {
    int32_t * selected_chunks = nullptr; // [P_max] chosen cold chunk indices
    int32_t * bin_node_ids    = nullptr; // [1 + 2*J*H] summary bin node IDs (pruned + unselected leaves)
    int32_t * counts          = nullptr; // [4]: [0]=n_selected, [1]=n_bins, [2]=nodes_visited, [3]=n_leaves
};

// Per-head & layer-level online error certificate output written by fold_kv_decode().
struct FoldCertDeviceOut {
    double * log_z_hat         = nullptr; // [G]
    double * log_z_plus        = nullptr; // [G]
    double * kl_upper_L        = nullptr; // [G]
    double * fp_l2_bound       = nullptr; // [G]
    double * layer_abs_l2      = nullptr; // [1] sum_g w_g * fp_l2_bound[g]
    double * layer_rel_l2      = nullptr; // [1] dimensionless weighted relative bound (-1.0 if invalid)
    double * max_head_kl_L     = nullptr; // [1]
};

// Pack one 64-token FP16 chunk [C, d] (pre-RoPE K, V) into KIVI-3 cold archive slot `chunk_idx`,
// apply RoPE at positions [tok_start .. tok_start+63], populate ULP-widened leaf AABB + FP64 monoid
// sums at `leaf_node_id`, and atomically update running quantization bounds `eps_out[3]` = {eps_k, eps_v, max_v_norm}.
hipError_t fold_kv_pack_kivi3_leaf(
    const __half * d_k0_chunk,
    const __half * d_v_chunk,
    const double * d_theta,
    int            d,
    int            chunk_idx,
    int            tok_start,
    int            leaf_node_id,
    FoldColdArchiveView cold,
    FoldTreeDeviceView  tree,
    float        * d_eps_out,   // [3]: {eps_k, eps_v, max_v_norm} (max-updated)
    hipStream_t    stream
);

// Kernel 1: Dyadic AABB beam search (O(J log M)) + v_dot4_i32_i8 INT8 sketch / hybrid leaf radar
// + ||W_h||_op-weighted top-k_s + Round-Robin selection with optional LRU residency bonus.
hipError_t fold_kv_route(
    const FoldKvConfig & cfg,
    const float        * d_x_g,            // [G, d] scaled post-RoPE queries R_t q / sqrt(d)
    const int8_t       * d_zeta_i8,        // [G, sketch_rank] quantized Phi^T x_g for v_dot4_i32_i8
    const float        * d_zeta_scale,     // [G] dequant scale for d_zeta_i8
    const float        * d_zeta_f32,       // [G, sketch_rank] FP32 Phi^T x_g (for variance term)
    const float        * d_mu_term,        // [G] x_g . mu_K
    const float        * d_w_o_op_norms,   // [G] ||W_h||_op
    const uint8_t      * d_lru_resident,   // [max_chunks] 1 if chunk in VRAM LRU, else 0 (nullable)
    float                lru_lambda,       // (beta + pi_t) * max(l_bar, l_0)
    int                  root_node_id,
    int                  num_cold_chunks,
    int                  decode_step_t,
    int                  eff_P,
    FoldTreeDeviceView   tree,
    FoldRadarView        radar,
    FoldRouteResult      route_out,
    hipStream_t          stream
);

// Kernel 2: Fused Wave64 split-KV Flash-Decode over FP16 hot tokens, on-the-fly v_bfe_u32 unpacked
// 3-bit KIVI cold chunks, and FP64 summary bins (+log|D|), emitting outputs [G, d] (FP32) and
// online FP64 Edmundson-Madansky + W_O layer certificates.
hipError_t fold_kv_decode(
    const FoldKvConfig & cfg,
    const float        * d_x_g,            // [G, d] scaled post-RoPE queries
    const double       * d_theta,          // [d/2] RoPE frequencies
    const float        * d_w_o_op_norms,   // [G]
    const __half       * d_hot_k0,         // [n_hot, d] pre-RoPE hot keys
    const __half       * d_hot_v,          // [n_hot, d] hot values
    const int32_t      * d_hot_pos,        // [n_hot] original token positions
    int                  n_hot,
    double               eps_k,
    double               eps_v,
    double               v_delta,
    FoldColdArchiveView  cold,
    FoldTreeDeviceView   tree,
    FoldRouteResult      route_in,
    float              * d_out_y,          // [G, d] FP32 attention output
    FoldCertDeviceOut    cert_out,
    hipStream_t          stream
);

// Stateful per-attention-layer Fold-KV v3.1 runtime for g9core integration (optional flag G9_FOLD_KV=1 / --kv fold).
// Operates on post-RoPE FP16 KV slabs [n_kv, n_head_kv, head_dim] produced by g9core's k_attn_prep.
class FoldKvCache {
public:
    FoldKvCache();
    ~FoldKvCache();
    FoldKvCache(const FoldKvCache &) = delete;
    FoldKvCache & operator=(const FoldKvCache &) = delete;

    // Initialize device slabs for one attention layer (n_head, n_head_kv, head_dim, max_ctx).
    bool init(int n_head, int n_head_kv, int head_dim, int max_ctx);
    void reset();

    // Pack and merge any newly aged-out cold chunks (called incrementally during prefill and before decode).
    void ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream);

    // Run Fold-KV decode for a single token (n_kv keys in K/V). Returns false if n_kv is still within
    // the hot-window threshold (caller falls back to dense FP16 FlashDecode); returns true when handled.
    bool decode_attn(
        const float  * d_q,        // [n_head, head_dim]
        const __half * d_K,        // [n_kv, n_head_kv, head_dim] (post-RoPE FP16)
        const __half * d_V,        // [n_kv, n_head_kv, head_dim] (FP16)
        const float  * d_gate,     // [n_head, head_dim] (nullable; applies sigmoid gate if non-null)
        float        * d_out,      // [n_head, head_dim]
        int            n_kv,
        float          attn_scale,
        hipStream_t    stream
    );

private:
    struct Impl;
    Impl * impl_ = nullptr;
};

} // namespace g9
