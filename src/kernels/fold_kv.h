#pragma once
// Fold-KV v5 HIP runtime for AMD Instinct MI50 (gfx906).
//
// Fully replaces the legacy dyadic AABB / FP64 summary tree with:
//   1. Pre-RoPE KIVI-3 cold archive (exact inverse-RoPE on ingest, forward-RoPE on decode).
//   2. Midpoint lab-frame 16-token sub-block centered INT8 radar (v_dot4_i32_i8).
//   3. Per-head standardized scores and square-root page budget k_eff in [k_min, k_max].
//   4. GQA-shared Split-K Wave64 FlashDecode reading hot sinks/tail directly from d_K/d_V.
#include "fold_kv.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace g9 {

enum FoldFallbackKv : int {
    FOLD_FALLBACK_F16      = 0,
    FOLD_FALLBACK_Q8_0     = 1,
    FOLD_FALLBACK_TQ4      = 2,
    FOLD_FALLBACK_F16_Q8_0 = 3,
};

inline bool fold_kv_force() {
    const char * e = std::getenv("G9_FOLD_FORCE");
    return e && *e && std::atoi(e) != 0;
}

inline int fold_kv_parse_fallback(const char * s) {
    if (!s || !*s || !std::strcmp(s, "f16") || !std::strcmp(s, "fp16")) return FOLD_FALLBACK_F16;
    if (!std::strcmp(s, "q8_0") || !std::strcmp(s, "q8")) return FOLD_FALLBACK_Q8_0;
    if (!std::strcmp(s, "tq4")) return FOLD_FALLBACK_TQ4;
    if (!std::strcmp(s, "f16-q8_0") || !std::strcmp(s, "f16:q8_0") ||
        !std::strcmp(s, "f16+q8_0") || !std::strcmp(s, "f16_q8_0")) return FOLD_FALLBACK_F16_Q8_0;
    return -1;
}

inline const char * fold_kv_fallback_name(int fb) {
    switch (fb) {
        case FOLD_FALLBACK_Q8_0:     return "q8_0";
        case FOLD_FALLBACK_TQ4:      return "tq4";
        case FOLD_FALLBACK_F16_Q8_0: return "f16-q8_0";
        default:                     return "f16";
    }
}

inline int fold_kv_fallback_type() {
    const char * e = std::getenv("G9_FOLD_FALLBACK_KV");
    if (!e || !*e) return FOLD_FALLBACK_F16;
    const int fb = fold_kv_parse_fallback(e);
    if (fb < 0) {
        std::fprintf(stderr, "fold-kv: unknown G9_FOLD_FALLBACK_KV='%s'; defaulting to f16\n", e);
        return FOLD_FALLBACK_F16;
    }
    return fb;
}

inline int fold_kv_resolve_fallback(const char * tag, int requested_fb, int supported_mask, bool log = true) {
    if (requested_fb >= 0 && requested_fb < 8 && (supported_mask & (1 << requested_fb))) {
        return requested_fb;
    }
    if (log && requested_fb != FOLD_FALLBACK_F16) {
        std::fprintf(stderr, "%s: --fallback-kv %s is not supported by this model; using f16\n",
                     tag, fold_kv_fallback_name(requested_fb));
    }
    return FOLD_FALLBACK_F16;
}

inline size_t fold_kv_fallback_bytes_per_tok(int n_head_kv, int head_dim, int fb) {
    const size_t hkv = (size_t) std::max(1, n_head_kv);
    const size_t hd  = (size_t) std::max(1, head_dim);
    const size_t q8r = hd + (hd / 32) * 2;
    switch (fb) {
        case FOLD_FALLBACK_Q8_0:     return hkv * 2 * q8r;
        case FOLD_FALLBACK_TQ4:      return hkv * 2 * (8 + hd / 2);
        case FOLD_FALLBACK_F16_Q8_0: return hkv * (hd * 2 + q8r);
        default:                     return hkv * 2 * hd * 2;
    }
}

// Exact VRAM estimate for Fold-KV v5.1 across n_folded attention layers at max_ctx:
// per-layer FP16 hot ring + 1 shared linear FP16 prefill scratch + per-layer KIVI-3 archive (+ radar).
inline size_t fold_kv_estimate_bytes(int n_folded, int n_head, int n_head_kv, int head_dim,
                                     int max_ctx, bool skip_radar = false) {
    if (n_folded <= 0 || n_head_kv <= 0 || head_dim <= 0 || max_ctx <= 0) return 0;
    const size_t L   = (size_t) n_folded;
    const size_t Hkv = (size_t) n_head_kv;
    const size_t D   = (size_t) head_dim;
    const size_t ctx = (size_t) max_ctx;

    const size_t hot_rows   = std::min<size_t>(ctx, (size_t) FOLD_HOT_RING_CAP);
    const size_t row_f16    = Hkv * 2 * D * 2;
    const size_t hot_bytes  = L * hot_rows * row_f16;
    const size_t pf_bytes   = std::min<size_t>(ctx, FOLD_HOT_RING_CAP+4096) * row_f16;

    const size_t max_chunks = (size_t) std::max(16, (max_ctx + FOLD_CHUNK_SIZE - 1) / FOLD_CHUNK_SIZE + 2);
    const size_t k_words    = (size_t) fold_kivi3_words(head_dim);
    const bool   v2bit      = (std::getenv("G9_FOLD_V2") && std::atoi(std::getenv("G9_FOLD_V2")) != 0);
    const size_t v_words    = v2bit ? (size_t) fold_v2_words(head_dim) : k_words;
    const size_t n_vg       = D / FOLD_V_GROUP_SIZE;

    const size_t k_codes = max_chunks * FOLD_CHUNK_SIZE * k_words * sizeof(uint32_t);
    const size_t v_codes = max_chunks * FOLD_CHUNK_SIZE * v_words * sizeof(uint32_t);
    const size_t k_meta  = max_chunks * D * 2;                        // __half
    const size_t v_meta  = max_chunks * FOLD_CHUNK_SIZE * n_vg * 2;   // __half
    size_t per_layer = Hkv * (k_codes + v_codes + 2 * k_meta + 2 * v_meta);

    if (!skip_radar) {
        const size_t G = (size_t) std::max(1, n_head / n_head_kv);
        int k_max = FOLD_MAX_K;
        if (const char * e = std::getenv("G9_FOLD_KMAX")) {
            k_max = std::max(1, std::min(FOLD_MAX_K, std::atoi(e)));
        }
        const size_t max_hot_s  = (FOLD_HOT_SINK_CAP + 6 * FOLD_CHUNK_SIZE + FOLD_CHUNK_SIZE - 1) / FOLD_CHUNK_SIZE;
        const size_t max_splits = max_hot_s + (size_t) k_max + (size_t) FOLD_RES_SPLITS;
        const size_t radar =
            D * sizeof(float) +
            Hkv * (
                D * sizeof(float) +
                2*k_meta +                                              // lab K/V means (__half)
                max_chunks * FOLD_SUBBLOCKS * D * sizeof(int8_t) +
                max_chunks * FOLD_SUBBLOCKS * 2 * sizeof(float) +     // d_c_scale + d_c_spread
                G * D * (2 * sizeof(float) + sizeof(int8_t)) +        // d_q_scaled + d_q_pre_ir + d_q_ir_i8
                G * 2 * sizeof(float) +                               // d_q_ir_scale + d_q_ir_nrm2
                (G+1)*(max_chunks+2*FOLD_MAX_PF_K)*sizeof(float) +
                (FOLD_MAX_K + FOLD_MAX_PF_K) * sizeof(int32_t) +      // selected and candidate IDs
                sizeof(int32_t) +
                max_splits * G * (D + 2) * sizeof(float)
            );
        per_layer += radar;
    }

    return hot_bytes + pf_bytes + L * per_layer;
}

// Memory-conservative routing gate for --kv fold:
// Returns true iff Fold-KV uses strictly less VRAM than fallback_kv at max_ctx (and max_ctx > FOLD_HOT_RING_CAP),
// or if G9_FOLD_FORCE=1 is set.
inline bool fold_kv_should_enable(const char * tag, int n_folded, int n_head, int n_head_kv, int head_dim,
                                  int max_ctx, bool skip_radar, int fallback_kv, bool log = true) {
    if (fold_kv_force()) return true;
    const size_t fold_b = fold_kv_estimate_bytes(n_folded, n_head, n_head_kv, head_dim, max_ctx, skip_radar);
    const size_t fb_b   = (size_t) std::max(0, n_folded) * (size_t) std::max(0, max_ctx) *
                          fold_kv_fallback_bytes_per_tok(n_head_kv, head_dim, fallback_kv);
    if (n_folded > 1 && max_ctx > FOLD_HOT_RING_CAP && fold_b < fb_b) {
        return true;
    }
    if (log) {
        std::fprintf(stderr,
                     "%s: --kv fold auto-routed to %s at ctx=%d (fold %.1f MB >= %s %.1f MB; set G9_FOLD_FORCE=1 to force)\n",
                     tag, fold_kv_fallback_name(fallback_kv), max_ctx,
                     fold_b / 1048576.0, fold_kv_fallback_name(fallback_kv), fb_b / 1048576.0);
    }
    return false;
}

struct FoldKvConfig {
    int   d             = 256;
    int   n_query_heads = 6;     // GQA group size G = n_head / n_head_kv
    int   S             = FOLD_HOT_SINK_CAP; // sink tokens [0..S-1]
    int   C             = FOLD_CHUNK_SIZE;   // 64 tokens per cold page
    int   W             = 4;     // hot window pages (256 tokens)
    int   k_min         = 24;     // minimum unfolded cold pages per KV head
    int   k_max         = FOLD_MAX_K;    // maximum unfolded cold pages per KV head (<= FOLD_MAX_K)
    int   rope_dims     = 64;    // number of RoPE-rotated dims (partial RoPE on Qwen3.8-27B = 64)
    float rope_base     = 10000000.0f;
    int   max_chunks    = 1024;
};

struct FoldKvLayout {
    size_t row_stride  = 0; // __half elements between token slot t and t+1 (0 => Hkv * d)
    size_t head_stride = 0; // __half elements between KV head h and h+1  (0 => d)
};

// Scratch follows the largest submitted batch. No context-length allocation.
template<class Buffer>
inline void fold_reserve(Buffer &b, size_t bytes) {
    if (b.n < bytes) b.alloc(bytes);
}

struct FoldTileView {
    const __half *k, *v, *kl, *ka, *vl, *va;
    const uint32_t *kc, *vc;
    const float *freq;
    size_t rs, hs, k_codes, v_codes, k_meta, v_meta;
    int prefix, past, d, rope, h32_start;
    bool h32, v2;
    float gain;

#if defined(__HIPCC__)
    __device__ float key(int h, int r, int j) const {
        const size_t i = h*k_meta + size_t(r/64)*d+j;
        const uint32_t w = kc[h*k_codes+size_t(r)*fold_kivi3_words(d)+j/10];
        return __half2float(kl[i]) + gain*__half2float(ka[i])*fold_lm3_dequant(fold_ubfe3(w,3*(j%10)));
    }

    // Each 32-lane group reads a contiguous H32 group of the same token.
    __device__ void load(int pos, int h, int j, float &x, float &y) const {
        const int cold = past-prefix;
        if (pos<FOLD_HOT_SINK_CAP || pos>=cold+FOLD_HOT_SINK_CAP) {
            const size_t off = size_t(pos<FOLD_HOT_SINK_CAP ? pos : pos-cold)*rs+h*hs+j;
            x=__half2float(k[off]);
            y=__half2float(v[off]);
            return;
        }
        const int r=pos-FOLD_HOT_SINK_CAP;
        x=key(h,r,j);
        if (j<rope) {
            const int half=rope/2, i=j<half ? j : j-half;
            const float partner=key(h,r,j<half ? j+half : i);
            float sn, cs;
            sincosf(pos*freq[i],&sn,&cs);
            x=x*cs+(j<half ? -partner : partner)*sn;
        } else if (h32 && j>=h32_start) x=fold_h32(x,j&31);
        const size_t m=h*v_meta+size_t(r)*(d/32)+j/32;
        const int words=v2 ? fold_v2_words(d) : fold_kivi3_words(d);
        const uint32_t w=vc[h*v_codes+size_t(r)*words+(v2 ? j/16 : j/10)];
        float code=v2 ? fold_lm2_dequant((w>>(2*(j%16)))&3) : fold_lm3_dequant(fold_ubfe3(w,3*(j%10)));
        y=__half2float(vl[m])+__half2float(va[m])*code;
        if (h32) y=fold_h32(y,j&31);
    }

#endif
    // Half mode is Glimmer's prescaled [Hkv,T,G,D] Q and interleaved gate.
    // Indexed mode uses Nemo's [T,top] positions and a single logical KV head.
    void attend(const void *q, void *out, int T, int H, int HK, int D, float scale,
                hipStream_t stream, const void *gate=nullptr, const float *sink=nullptr,
                const float *rel=nullptr, int extent=0, size_t half_gate_stride=0,
                const int *positions=nullptr, int top=0, int offset=0) const;
};

// Stateful per-attention-layer Fold-KV v5 runtime for g9core integration (--kv fold / G9_FOLD_KV=1).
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

    // Restore any archived rows needed for a shorter prefix before a single-token write.
    void prepare_ring(__half *hot_k, __half *hot_v, int past, hipStream_t stream, FoldKvLayout hot={});

    // Copy only sinks and the uncompressed tail. Append current rows at view.prefix,
    // then use the same prefix in ingest_prefill after attention.
    FoldTileView begin_prefill(__half *k, __half *v, __half *hot_k, __half *hot_v,
                               int past, hipStream_t stream, FoldKvLayout linear={}, FoldKvLayout hot={});

    // Prefill helper (ring mode): pack newly aged-out cold pages from linear d_K_lin/d_V_lin
    // into KIVI-3 and update the compact FP16 hot ring buffer d_K_hot/d_V_hot.
    // When sparse_prefix >= 0 and sparse_prefix < pbase (from begin_prefill),
    // reads newly aged-out cold pages from the compacted tail slice in d_K_lin/d_V_lin.
    // Runs asynchronously on a per-device side HIP stream when G9_FOLD_ASYNC_INGEST != 0;
    // callers must invoke wait_prefill_ingest(stream) before overwriting shared prefill scratch.
    void ingest_prefill(const __half * d_K_lin, const __half * d_V_lin,
                        __half * d_K_hot, __half * d_V_hot,
                        int pbase, int nt, hipStream_t stream,
                        FoldKvLayout lin_layout = {}, FoldKvLayout hot_layout = {},
                        int sparse_prefix = -1);

    // GPU-side stream wait ensuring any pending async ingest_prefill on the current device
    // has finished reading shared prefill scratch and writing per-layer hot/cold KV buffers.
    static void wait_prefill_ingest(hipStream_t stream);

    // Gather n_pos arbitrary token positions (from d_positions, or 0..n_pos-1 if null) into
    // contiguous token-major FP16 buffers d_K_out/d_V_out [n_pos, Hkv, d] from KIVI-3 + hot ring.
    void gather_kv(const int32_t * d_positions, int n_pos,
                   const __half * d_K_hot, const __half * d_V_hot,
                   __half * d_K_out, __half * d_V_out,
                   int n_kv, hipStream_t stream,
                   bool is_ring = true, FoldKvLayout hot_layout = {});

    // QSA in-VRAM archive helpers (S = 0, skip_radar = true):
    // 1. Pack n_rows (multiple of 64) from contiguous ring rows [ring_offset .. ring_offset + n_rows)
    //    covering absolute positions [start_pos .. start_pos + n_rows) into KIVI-3 pages [start_pos/64 ..).
    hipStream_t qsa_start(hipStream_t caller);
    void qsa_finish(hipStream_t work);
    void qsa_wait(hipStream_t caller);

    void pack_pages_range(const __half * d_K_ring, const __half * d_V_ring,
                          int start_pos, int n_rows, int ring_offset, hipStream_t stream,
                          FoldKvLayout layout = {});

    // 2. Unpack n_rows (multiple of 64) covering absolute positions [start_pos .. start_pos + n_rows)
    //    into contiguous d_K_dst/d_V_dst [0 .. n_rows) with forward RoPE (for rewind).
    void unpack_pages_range(__half * d_K_dst, __half * d_V_dst,
                            int start_pos, int n_rows, hipStream_t stream,
                            FoldKvLayout layout = {});

    // 3. Unpack d_st[1] missed P-token QSA blocks (d_miss[0..n-1] block IDs -> d_miss[MM..MM+n-1]
    //    cache slots at (Wb + slot) * P) directly into d_K_cache/d_V_cache in VRAM with forward RoPE.
    void unpack_qsa_blocks(__half * d_K_cache, __half * d_V_cache,
                           const int32_t * d_st, const int32_t * d_miss,
                           int MM, int Wb, int P, int max_blocks, hipStream_t stream,
                           FoldKvLayout layout = {});

    // Fused indexed MQA tile attention directly over FP16 hot ring + Lloyd-Max cold archive.
    // Writes partials in [n_heads, tiles, full_dim + 2] layout (unnormalized weighted V, max, sum)
    // with tile size 32, eliminating the gather_kv -> FP16 scratch round-trip on NoPE indexed MQA.
    bool indexed_mqa_decode(const float * d_q, const int32_t * d_positions,
                            const __half * d_K_hot, const __half * d_V_hot,
                            float * d_partials, int n_heads, int full_dim,
                            int limit, int n_kv, hipStream_t stream,
                            bool is_ring = true, FoldKvLayout hot_layout = {});

    // Run Fold-KV v5 decode for a single token (n_kv keys in K/V). Returns false when n_kv is still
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
        bool           is_ring   = false,
        FoldKvLayout   layout    = {},
        const float  * d_sink    = nullptr,
        const float  * d_rel_tbl = nullptr, // [n_head, rel_ext] optional relative-position bias table
        int            rel_ext   = 0
    );

private:
    friend struct FoldRegression;
    struct Impl;
    Impl * impl_ = nullptr;
};

// Tier 3 (Opt-In): SlimInfer B=64 Dynamic Block Pruning (arXiv:2508.06447) for single-turn / RAG prefill.
// Enabled via G9_FOLD_PF_SLIM=1. Optional overrides: G9_FOLD_PF_SLIM_KEEP (default 0.50),
// G9_FOLD_PF_SLIM_LAYER (default max(1, n_layers / 4)).
bool  fold_kv_slim_enabled();
float fold_kv_slim_keep_ratio();
int   fold_kv_slim_start_layer(int n_layers);

// Scores B=64 token blocks of d_x_in (+ optional d_pend) by L2 activation energy, preserves block 0
// (when pbase == 0) and the final block (containing nt - 1) plus top-scoring blocks up to keep_ratio,
// compacts them chronologically into d_x_out (in-place safe when d_x_in == d_x_out), and returns nt_slim.
int fold_kv_slim_compact(const float * d_x_in, float * d_x_out, int nt, int E, int pbase,
                         float keep_ratio, hipStream_t stream, const float * d_pend = nullptr);

// Multi-buffer variant of fold_kv_slim_compact: scores d_score_x once and compacts all n_bufs
// buffers (each [nt, E], in-place safe) with the exact same selected B=64 block indices.
int fold_kv_slim_compact_multi(const float * d_score_x, float ** d_bufs, int n_bufs, int nt, int E, int pbase,
                               float keep_ratio, hipStream_t stream, const float * d_pend = nullptr);

} // namespace g9
