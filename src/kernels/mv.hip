// The matvecs' dispatch: layouts, the tune table, which kernel runs and with how many waves. The kernels are in mv_generic.cuh,
// mv_fast.cuh, mv_mmq.cuh and mv_row.cuh, built by quant type in mv/*.hip and launched here through the shims of mv_common.cuh.
// Only the q8_1 quantiser and the fp32 matvecs are compiled in this unit.
#include "mv_common.cuh"
#include "ids2_static.h"
#include "device.h"
#include "r19.h"
#include "mv_kq.h"
#include "mv_share.h"
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <climits>
#include <map>
#include <mutex>

namespace g9 {

bool DevMat::quant() const {
    return !(L.type == GGML_TYPE_F32 || L.type == GGML_TYPE_F16 || L.type == GGML_TYPE_BF16);
}

template <ggml_type T> struct FT;
template <> struct FT<GGML_TYPE_F32>  { static constexpr int E = 32; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float(w[i]); } };
template <> struct FT<GGML_TYPE_BF16> { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float((i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu) << 16); } };
template <> struct FT<GGML_TYPE_F16>  { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) {
    __half_raw h; h.x = (uint16_t) (i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu); return __half2float(__half(h)); } };

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_f(const uint8_t * __restrict__ Wm, const float * __restrict__ x, int64_t xstride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int W = 32, E = FT<T>::E;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float * xt = x + t * xstride + (int64_t) j * E;
#pragma unroll
            for (int i = 0; i < E; ++i) acc[t] = fmaf(FT<T>::get(wv, i), xt[i], acc[t]);
        }
    }
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
        for (int t = 0; t < NT; ++t) {
            const float * xt = x + t * xstride + (int64_t) j * E;
            for (int i = 0; i < rem; ++i) acc[t] = fmaf(FT<T>::get(wv, i), xt[i], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
        }
    }
}

// ggml-cuda quantize_q8_1 math: d = amax / 127, q = round(x / d), ds = (d, d * sum q)
__global__ void k_quantize_q8_1(const float * __restrict__ x, block_q8_1 * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n % 32 == 0, so whole 32-groups exit together
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    const int64_t t = i / K, k = i % K;
    block_q8_1 * b = y + t * (K / QK8_1) + k / QK8_1;
    b->qs[k % QK8_1] = q;
    if (k % QK8_1 == 0) b->ds = make_half2(d, d * sum);
}

static std::vector<const void *> & mv_units() { static std::vector<const void *> v; return v; }
void mv_unit_add(const void * kernel) { mv_units().push_back(kernel); }
void mv_units_load() {   // once a card, the current one. Asking for a kernel's attributes loads its code object; an error shows at the launch
    static std::once_flag once[64];
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess) return;
    std::call_once(once[d & 63], [] {
        for (const void * k : mv_units()) { hipFuncAttributes a{}; (void) hipFuncGetAttributes(&a, k); }
    });
}

void quantize_q8_1(const float * x, void * y, int64_t K, int nt, hipStream_t s) {
    mv_units_load();
    const int64_t n = K * nt;
    k_quantize_q8_1<<<(unsigned) ((n + 255) / 256), 256, r19_lds(n == 16384 ? 8 : 0, 256, 0), s>>>(x, (block_q8_1 *) y, K, n);
}

// only which types they cover (Fast<T>::ok, RowOk<T>::ok, the R4 types): launch through mvk_*, a kernel named here is built again
#include "mv_fast.inc"
#include "mv_row.inc"

bool g_generic = getenv("G9_GENERIC") != nullptr;
void mv_force_generic(bool on) { g_generic = on; }

// ---- tune table (tune_get / tune_set / tune_load in mv.h): -1 = unset (the built-in rule)
static int g_tune[TUNE_NKEYS][GGML_TYPE_COUNT];
static std::unordered_map<uint64_t, int> g_tune_shape;   // (key, type, N, K) entries
static bool g_tune_init = [] { for (auto & r : g_tune) for (int & v : r) v = -1; return true; }();
static const char * const g_tune_names[TUNE_NKEYS] = {"mv_s", "ids_s", "ks", "mmq_on", "mmq_nc", "mmq_k", "gks"};
static uint64_t tune_shape_key(int k, int t, int64_t N, int64_t K) {
    return (uint64_t) k << 56 | (uint64_t) t << 48 | ((uint64_t) N & 0xFFFFFF) << 24 | ((uint64_t) K & 0xFFFFFF);
}
static bool g_tune_rec = false;
static std::unordered_map<uint64_t, int64_t> g_tune_seen;   // tune_record: lookups by (key, type, N, K)
void tune_record(bool on) { g_tune_rec = on; if (on) g_tune_seen.clear(); }
std::string tune_seen() {
    std::string s;
    char b[256];
    for (auto & e : g_tune_seen) {
        const uint64_t x = e.first;
        snprintf(b, sizeof b, "%s %s/%lldx%lld %lld\n", g_tune_names[x >> 56], ggml_type_name((ggml_type) (x >> 48 & 0xFF)),
                 (long long) (x >> 24 & 0xFFFFFF), (long long) (x & 0xFFFFFF), (long long) e.second);
        s += b;
    }
    return s;
}
int tune_get(TuneKey k, ggml_type t, int64_t N, int64_t K) {
    if (g_tune_rec) ++g_tune_seen[tune_shape_key(k, t, N, K)];
    if (!g_tune_shape.empty() && N > 0) {
        auto it = g_tune_shape.find(tune_shape_key(k, t, N, K));
        if (it != g_tune_shape.end()) return it->second;
    }
    return t >= 0 && t < GGML_TYPE_COUNT ? g_tune[k][t] : -1;
}
bool tune_set(const std::string & key, const std::string & type, int v, std::string * err) {
    int k = -1;
    for (int i = 0; i < TUNE_NKEYS; ++i) if (key == g_tune_names[i]) k = i;
    if (k < 0) { if (err) *err = "unknown tune key " + key; return false; }
    std::string tn = type;
    int64_t N = 0, K = 0;
    const size_t sl = type.find('/');   // TYPE/NxK: one matrix shape
    if (sl != std::string::npos) {
        tn = type.substr(0, sl);
        if (sscanf(type.c_str() + sl + 1, "%lldx%lld", (long long *) &N, (long long *) &K) != 2) { if (err) *err = "bad shape " + type; return false; }
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * nm = ggml_type_name((ggml_type) t);
        if (tn != "*" && (!nm || tn != nm)) continue;
        if (N > 0) { if (v < 0) g_tune_shape.erase(tune_shape_key(k, t, N, K)); else g_tune_shape[tune_shape_key(k, t, N, K)] = v; }
        else g_tune[k][t] = v;
        if (tn != "*") return true;
    }
    if (tn != "*") { if (err) *err = "unknown type " + tn; return false; }
    return true;
}
int tune_load(const std::string & path) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) return -1;
    char line[512];
    int n = 0;
    while (fgets(line, sizeof line, f)) {
        char key[64], type[128];
        int v;
        if (line[0] == '#' || sscanf(line, "%63s %127s %d", key, type, &v) != 3) continue;
        std::string err;
        if (tune_set(key, type, v, &err)) ++n; else fprintf(stderr, "tune %s: %s\n", path.c_str(), err.c_str());
    }
    fclose(f);
    return n;
}
std::string tune_dump() {
    std::string s;
    char b[256];
    for (int k = 0; k < TUNE_NKEYS; ++k)
        for (int t = 0; t < GGML_TYPE_COUNT; ++t)
            if (g_tune[k][t] >= 0) { snprintf(b, sizeof b, "%s %s %d\n", g_tune_names[k], ggml_type_name((ggml_type) t), g_tune[k][t]); s += b; }
    for (auto & e : g_tune_shape) {
        const uint64_t x = e.first;
        snprintf(b, sizeof b, "%s %s/%lldx%lld %d\n", g_tune_names[x >> 56], ggml_type_name((ggml_type) (x >> 48 & 0xFF)),
                 (long long) (x >> 24 & 0xFFFFFF), (long long) (x & 0xFFFFFF), e.second);
        s += b;
    }
    return s;
}

int waves_for(const V4Layout & L) {
    static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;   // total waves per matvec
    const int64_t want = (target + L.rgf() - 1) / L.rgf();
    int64_t S = std::min<int64_t>(8, std::max<int64_t>(1, want));
    const int tv = tune_get(TUNE_MV_S, L.type, L.Nf(), L.K);
    if (tv > 0) S = std::min(tv, 8);
    S = std::min<int64_t>(S, std::max<int64_t>(1, L.nsb()));
    return (int) S;
}

static bool row_type(ggml_type t) {
    switch (t) {
#define C(T) case T: return RowOk<T>::ok;
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(GGML_TYPE_IQ1_S)
#undef C
        default: return false;
    }
}

bool row_possible(ggml_type t, int64_t K, int64_t n_mat) {
    static const bool iq1 = !getenv("G9_ROW_IQ1") || atoi(getenv("G9_ROW_IQ1")) != 0;
    if (t == GGML_TYPE_IQ1_S && !iq1) return false;
    return row_type(t) && n_mat == 1 && K % 256 == 0 && K <= 32768;   // the fork's rules (no expert ids yet)
}

static bool g_multi = false;   // mv_set_multi
static bool g_mmq_k = false;   // mv_set_mmq_k
void mv_set_mmq_k(bool on) { g_mmq_k = on && !(getenv("G9_MMQ_K") && atoi(getenv("G9_MMQ_K")) == 0); }
// The non-exact MoE prefill MMQ (IQ2 gate/up, Q2_0 / IQ4_NL down): on by default for Flash-Next only (mv_set_mmq_fn), whose
// own bar is in docs/flash-next.md (per matrix <= 1e-6 RMS relative, KLD vs the llama.cpp base within the exact arm's error,
// coherent greedy text, tools no worse); every other model keeps the 1e-4-vs-exact bar, so off. G9_MMQ_IQ2 / G9_MMQ_Q2IQ4 =0|1
// override either way.
static bool g_mmq_fn = false;
void mv_set_mmq_fn(bool on) { g_mmq_fn = on; }
static int mmq_env(const char * k) { const char * e = getenv(k); return e ? atoi(e) != 0 : -1; }   // -1: unset

V4Layout pick_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    static const char * env0 = getenv("G9_LAYOUT");
    const char * env = env0 ? env0 : g_multi ? "row" : nullptr;   // multi-column use (MTP verify): ROW wherever it applies
    const bool can = row_possible(t, K, n_mat);
    // the fork's speed is the floor: ROW wherever it applies, except the shapes where v4 measured faster
    // (g9-mvtest side by side on the 4 Qwen3.8-27B files, 2026-11-29, baseline/20261129-2137/cmp-all.txt). ffn gate/up
    // (5120 x 17408) stay ROW for IQ4_XS / Q4_K / Q5_K (v4 0-4% ahead alone) so the fused gate+up+SWIGLU kernel runs.
    // q8_0 matrices of <= 64 rows (ssm_alpha / ssm_beta): raw rows for the fused GDN kernel (no matvec takes them)
    if (t == GGML_TYPE_Q8_0 && N <= 64 && n_mat == 1 && !getenv("G9_NO_FUSE")) return row_layout(t, K, N, n_mat);
    bool row = can;
    if (can && N > 1024) {
        const bool down = K >= 2 * N, gu = K == 5120 && N == 17408;   // down: the ffn_down shape (17408 x 5120)
        switch (t) {
            case GGML_TYPE_IQ2_S:  row = N == 12288; break;                             // else v4 x1.1-1.3
            case GGML_TYPE_IQ2_XS: row = N == 5120 || N == 12288; break;                // else v4 x1.1-1.2
            case GGML_TYPE_IQ4_NL: row = false; break;                                  // v4 x1.1-1.3
            case GGML_TYPE_IQ4_XS: row = N == 12288 || K == 6144 || N > 65536 || gu; break;
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: row = !(down || N == 6144); break;
            case GGML_TYPE_Q2_K:   row = N <= 65536; break;                             // the tied 248320-row head: v4
            default: break;
        }
    }
    if (env && !strcmp(env, "v4")) row = false;
    if (env && !strcmp(env, "row")) row = can;
    // (ruby, g9-mvtest on every UD-IQ3_XXS shape at 1-4 columns, 2026-12-08, scratch/q27p/mvt) the IQ2 / IQ3 / IQ4_XS
    // ffn_down (K >= 2N) is faster on v4 at every column count (IQ3_S 17408x5120: 473 / 422 / 367 GB/s at 1 / 2 / 3
    // columns vs ROW 415 / 281 / 164; IQ4_XS 586 / 555 / 437 vs 524 / 376 / 218). Multi-column use (MTP verify):
    // IQ4_XS on v4 at every N > 1024 (5120x17408 2 / 3 columns 656 / 591 vs 530 / 363), and the IQ3 / IQ2_XXS
    // 17408-row gate / up (IQ3_XXS 469 / 412 vs 388 / 403). G9_LAYOUT_V4RULE=0: off.
    static const bool v4rule = !getenv("G9_LAYOUT_V4RULE") || atoi(getenv("G9_LAYOUT_V4RULE")) != 0;
    const bool iq = t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_XXS ||
                    t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS;
    if (v4rule && can && iq && N > 1024 && n_mat == 1 && !(env0 && (!strcmp(env0, "row") || !strcmp(env0, "v4")))) {
        if (K >= 2 * N) return v4_layout(t, K, N, n_mat);
        if (g_multi && (t == GGML_TYPE_IQ4_XS || (N == 17408 && (t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ2_XXS))))
            return v4_layout(t, K, N, n_mat);
    }
    // R4 (ruby): lossless 4-bit repack (repack.h) of the IQ3 / IQ2 matrices where it measured faster than both ROW and v4
    // (g9-mvtest on the 4 Qwen files, baseline/r4-20261130-0039 and r4iq2-20261130-0112). Never ffn_down (K >= 2N:
    // x0.75-1.0). IQ3_XXS / IQ3_S: every other shape. IQ2_XXS: not 6144 / 5120 rows (tie / x0.95). IQ2_XS / IQ2_S: not
    // 10240 (tie with v4) or 17408 (v4 x1.04-1.06). G9_R4 = 1 (default) IQ3 only, 2 IQ3 + IQ2, 0 off. IQ2 is off by
    // default: in the model it saves 0.1 ms a token (GSQ IQ2_S rocprof, IQ2 matvecs 9.84 -> 9.74 ms), decode unchanged.
    static const int r4 = getenv("G9_R4") ? atoi(getenv("G9_R4")) : 1;
    if (can && r4 && r4_type(t) && K < 2 * N && !(env && !strcmp(env, "v4"))) {
        bool use = t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
        if (r4 >= 2 && t == GGML_TYPE_IQ2_XXS) use = N <= 1024 || N >= 10240;
        if (r4 >= 2 && (t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S)) use = N <= 1024 || N == 5120 || N == 6144 || N == 12288;
        if (use) return row4_layout(t, K, N, n_mat);
    }
    return row ? row_layout(t, K, N, n_mat) : v4_layout(t, K, N, n_mat);
}

void mv_set_multi(bool on) {
    if (getenv("G9_MULTI") && !atoi(getenv("G9_MULTI"))) on = false;
    g_multi = on;
}

int mv_splits(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.row) return 1;
    const int tv = tune_get(TUNE_KS, L.type, L.Nf(), L.K);   // callers size the partials from this (<= 16)
    if (tv > 0) return std::min(tv, 16);
    if (L.rgf() >= 30) return 1;                       // enough row groups to fill the card
    const int S = waves_for(L);
    return (int) std::max<int64_t>(1, std::min<int64_t>(16, L.nsb() / S));
}

#include "mv_r19_cap.inc"

// fn-dense (G9_FN_DENSE): k_mv_fast<T, 1> (IQ4_XS, IQ4_NL) for launches of at most 2 waves a SIMD (Flash-Next's 2560-row ssm_out and
// shared-expert down: 40 row groups x 8 waves). There the 4-waves-a-SIMD register cap of k_mv_fast buys nothing (IQ3_S
// spills under it; with two block register sets it spilled 140 here, so it stays on k_mv_fast), so this copy is built
// for 2 waves a SIMD and loads the next ggml block's words before this
// block's products (a wave has 2-3 superblocks and no other wave on its SIMD to hide its loads behind). The products,
// their order, the tail and the wave sum are mv_fast_body<T, 1, 0>'s (fast_blocks: one block's products after
// another, acc += each): bit-identical output.
template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(2))) k_mv_fast_lw(const uint8_t * __restrict__ Wm,
        const block_q8_1 * __restrict__ y, float * __restrict__ out, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    static_assert(G == 1 || G == 2, "k_mv_fast_lw: superblocks of 1 or 2 ggml blocks");
    extern __shared__ float red[];
    __shared__ uint32_t lds[Fast<T>::lds_words > 0 ? Fast<T>::lds_words : 1];
    Fast<T>::init(lds);
    __syncthreads();
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) y;
    float acc[1] = {0.0f};
    uint32_t wa[W], wb[W];
    int j = wg;
    if constexpr (G == 1) {   // whole superblocks, two register sets (mv_fast_body's G9_FAST_PF loop)
        if (j < nsb_full) load_words<W, 0, W>(base + (size_t) j * W * 256, lane, wa);
        while (j < nsb_full) {
            const int j1 = j + SG;
            if (j1 < nsb_full) load_words<W, 0, W>(base + (size_t) j1 * W * 256, lane, wb);
            fast_sb<T, 1, 0, 0, G, BS, BPQ, W>(wa, y0, 0, (int64_t) j * G * BPQ, acc, lds);
            if (j1 >= nsb_full) break;
            const int j2 = j1 + SG;
            if (j2 < nsb_full) load_words<W, 0, W>(base + (size_t) j2 * W * 256, lane, wa);
            fast_sb<T, 1, 0, 0, G, BS, BPQ, W>(wb, y0, 0, (int64_t) j1 * G * BPQ, acc, lds);
            j = j2;
        }
    } else {   // a block at a time (as fast_blocks): block 1's words load under block 0's products, the next block 0's under block 1's
        constexpr int H0 = (BS + 3) / 4, L1 = BS / 4, H1 = (2 * BS + 3) / 4;
        if (j < nsb_full) load_words<W, 0, H0>(base + (size_t) j * W * 256, lane, wa);
        while (j < nsb_full) {
            load_words<W, L1, H1>(base + (size_t) j * W * 256, lane, wb);
            fast_blk<T, 1, 0, 0>(wa, y0 + ((int64_t) j * G * BPQ) * 9, 0, lds, acc);
            const int j1 = j + SG;
            if (j1 < nsb_full) load_words<W, 0, H0>(base + (size_t) j1 * W * 256, lane, wa);
            fast_blk<T, 1, 0, BS>(wb, y0 + ((int64_t) j * G * BPQ + BPQ) * 9, 0, lds, acc);
            j = j1;
        }
    }
    if (rem && wg == nsb_full % SG) {
        const int jr = nsb_full;
        const uint8_t * sb = base + (size_t) jr * W * 256;
        uint32_t wv[W];
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
        fast_blocks_tail<T, 0, G, BS, BPQ>(wv, y0 + ((int64_t) jr * G * BPQ) * 9, acc[0], lds, rem);
    }
    red[wave * 64 + lane] = acc[0];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        float s = 0.0f;
        for (int w = 0; w < S; ++w) s += red[w * 64 + lane];
        if (row < N) out[blockIdx.y * pstride + row] = s;
    }
}

template <ggml_type T, int NT>
static void launch_q8(const DevMat & Wd, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    if constexpr (Fast<T>::ok) {
        if (!g_generic) {
            static const bool nt_old = getenv("G9_FASTN_OLD") != nullptr;   // A/B: 2..8 columns in the 4-wave kernel
            if constexpr (NT == 1 && (T == GGML_TYPE_IQ4_XS || T == GGML_TYPE_IQ4_NL)) {   // fn-dense: k_mv_fast_lw (not IQ3_S: it spilled)
                if (fn_dense_on() && L.n_rg * S * ks <= 480 && L.nsb_full > (int64_t) S * ks) {
                    k_mv_fast_lw<T><<<dim3((unsigned) L.n_rg, ks), 64 * S, S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, out,
                        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
                    return;
                }
            }
            static const int fv = getenv("G9_FASTN_V") ? atoi(getenv("G9_FASTN_V")) : 2;
            const size_t sm = r19_mv_lds(L, NT, S, ks, NT == 1 || (!nt_old && (NT > 4 || fv == 2)));
            if constexpr (T == GGML_TYPE_Q8_0)
                if (S == 1 && ks == 1 && m == 0 && (NT == 1 || ys == 64) && r19_head(Wd, y, out, os, NT, sm, s)) return;
            if constexpr (T == GGML_TYPE_Q8_0)
                if (S == 8 && ks == 1 && m == 0 && r22_proj(Wd, y, ys, out, os, NT, s)) return;
            if (NT == 1 || nt_old)
                mvk_fast<T, NT>(dim3((unsigned) L.n_rg, ks), 64 * S, sm, s, Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
                    (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
            else {
#define G9_FN(V) mvk_fastn<T, NT, V>(dim3((unsigned) L.n_rg, ks), 64 * S, sm, s, Wd.mat(m), (const block_q8_1 *) y, ys, out, os,                     (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps)
                if (NT > 4 || fv == 0) G9_FN(0);
                else if constexpr (NT <= 4) { if (fv == 1) G9_FN(1); else if (fv == 2) G9_FN(2); else if (fv == 3) G9_FN(3); else G9_FN(4); }
#undef G9_FN
            }
            return;
        }
    }
    mvk_q8<T, NT>(dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s, Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
}

template <ggml_type T, int NT>
static void launch_f(const DevMat & Wd, int64_t m, const float * x, int64_t xs, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    k_mv_f<T, NT><<<(unsigned) L.n_rg, 64 * S, r19_mv_lds(L, NT, S, 1), s>>>(Wd.mat(m), x, xs, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, 0);
}

static ggml_type r4_ptype(const V4Layout & L) {   // the kernel type of a ROW matrix (R4: a ruby pseudo type)
    switch (L.r4) { case 1: return G9_R4X; case 2: return G9_R4S; case 3: return G9_R42; case 4: case 5: return G9_R42H; default: return L.type; }
}

int row_kernel_type(const V4Layout & L) { return (int) (L.row ? r4_ptype(L) : L.type); }

template <int NC>
static void dispatch_row(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    bool ran = false;
    switch (r4_ptype(L)) {
#define C(T) case T: ran = mvk_row<T, NC>(W.mat(m), (const block_q8_1 *) y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s); break;
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(G9_R4X) C(G9_R4S) C(G9_R42) C(G9_R42H) C(GGML_TYPE_IQ1_S)
#undef C
        default: break;
    }
    if (!ran) throw std::runtime_error(std::string("mv_q8: ROW layout has no kernel for ") + ggml_type_name(L.type));
}

bool mv_q8_glu_ok(const DevMat & up, const DevMat & gate) {
    static const bool off = getenv("G9_NO_GLU") != nullptr;
    const V4Layout & L = up.L;
    if (off || !L.row || !gate.L.row || gate.L.type != L.type || gate.L.r4 != L.r4 || gate.L.K != L.K || gate.L.N != L.N) return false;
    if ((L.K / 32 + 255) / 256 > 8) return false;   // row_launch1: cpt * 1 <= 8
    switch (r4_ptype(L)) {
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL: case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS: case GGML_TYPE_Q2_K: case G9_R4X: case G9_R4S: case G9_R42: case G9_R42H: case GGML_TYPE_IQ1_S: return true;
        default: return false;
    }
}

bool mv_q8_glu(const DevMat & up, const DevMat & gate, const void * y, float * out, hipStream_t s) {
    mv_units_load();
    static const bool off = getenv("G9_NO_GLU") != nullptr;
    const V4Layout & L = up.L;
    if (off || !L.row || !gate.L.row || gate.L.type != L.type || gate.L.r4 != L.r4 || gate.L.K != L.K || gate.L.N != L.N) return false;
    switch (r4_ptype(L)) {
#define C(T) case T: return mvk_row_glu<T>(up.mat(0), gate.mat(0), (const block_q8_1 *) y, out, (int) L.K, (int) L.N, L.row_bytes, s);
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(G9_R4X) C(G9_R4S) C(G9_R42) C(G9_R42H) C(GGML_TYPE_IQ1_S)
#undef C
        default: return false;
    }
}

template <int NT>
static void dispatch_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s) {
    switch (W.L.type) {
#define C(T) case T: launch_q8<T, NT>(W, m, y, ys, out, os, ks, ps, s); break;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: throw std::runtime_error(std::string("mv_q8: no kernel for ") + ggml_type_name(W.L.type));
    }
}

template <ggml_type T> static int q8_nt_mask() {
    if constexpr (Fast<T>::ok) { if (!g_generic) return 0x11E; }
    static const int m = [] {
        static const int lim = getenv("G9_V4_SPILL") ? atoi(getenv("G9_V4_SPILL")) : 256;
        const int s1 = mvk_q8_scratch<T, 1>();
        const int sc[4] = {mvk_q8_scratch<T, 2>(), mvk_q8_scratch<T, 3>(), mvk_q8_scratch<T, 4>(), mvk_q8_scratch<T, 8>()}, nc[4] = {2, 3, 4, 8};
        int r = 2;
        for (int i = 0; i < 4; ++i) if (lim < 0 || sc[i] <= s1 + lim) r |= 1 << nc[i];
        if (getenv("G9_V4_SPILL_LOG")) fprintf(stderr, "v4 columns: type %s scratch 1/2/3/4/8 = %d/%d/%d/%d/%d -> mask 0x%x\n",
            ggml_type_name(T), s1, sc[0], sc[1], sc[2], sc[3], r);
        return r;
    }();
    return m;
}
static int q8_nt_mask(ggml_type t) {
    switch (t) {
#define C(T) case T: return q8_nt_mask<T>();
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return 0x11E;
    }
}

template <int NT>
static void dispatch_f(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, hipStream_t s) {
    switch (W.L.type) {
        case GGML_TYPE_F32:  launch_f<GGML_TYPE_F32, NT>(W, m, x, xs, out, os, s); break;
        case GGML_TYPE_F16:  launch_f<GGML_TYPE_F16, NT>(W, m, x, xs, out, os, s); break;
        case GGML_TYPE_BF16: launch_f<GGML_TYPE_BF16, NT>(W, m, x, xs, out, os, s); break;
        default: throw std::runtime_error(std::string("mv_f32: not a float type: ") + ggml_type_name(W.L.type));
    }
}

// 5 and 6 columns in one launch (Qwen4's dense Q8_0 and its Q6_K lm head: MTP verify past depth 3, 5 / 6 batched columns);
// 4 + 1 and 4 + 2 cost a second pass over the weights. G9_MV_NC6=0: split as before.
template <int NT>
static bool mv_wide(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    static const bool on = !getenv("G9_MV_NC6") || atoi(getenv("G9_MV_NC6")) != 0;
    const V4Layout & L = W.L;
    if (!on || g_generic) return false;
    if (L.row) return L.type == GGML_TYPE_Q6_K && !L.r4 && (L.K / 32 + 255) / 256 == 1 &&
                      mvk_row<GGML_TYPE_Q6_K, NT>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s);
    if (L.type != GGML_TYPE_Q8_0) return false;
    launch_q8<GGML_TYPE_Q8_0, NT>(W, m, y, ys, out, os, ks, ps, s);
    return true;
}

#include "mv_wide.inc"

void mv_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    mv_units_load();
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if (!g_generic && !W.L.row && mv_kq(W, m, y, ys, out, os, nt, waves_for(W.L), ks, ps, s)) return;   // G9_MV_KQ
    if (nt == 5 && mv_wide<5>(W, m, yb, ys, out, os, s, ks, ps)) return;
    if (nt == 6 && mv_wide<6>(W, m, yb, ys, out, os, s, ks, ps)) return;
    if (nt >= 2 && nt <= 8 && mv_q4kn(W, m, yb, ys, out, os, nt, s, ks, ps)) return;
    if (nt >= 5 && nt <= 8 && mv_wide_n(W, m, yb, ys, out, os, nt, s, ks, ps)) return;
    if (W.L.row) {   // ks is always 1 here (mv_splits)
        const int cmax = (W.L.K / 32 + 255) / 256 <= 2 ? 4 : 2;   // row_launch1: chunks a thread x columns <= 8
        while (nt > 0) {
            const int c = nt >= cmax ? cmax : nt;
            if (c == 4) dispatch_row<4>(W, m, yb, ys, out, os, s);
            else if (c == 3) dispatch_row<3>(W, m, yb, ys, out, os, s);
            else if (c == 2) dispatch_row<2>(W, m, yb, ys, out, os, s);
            else dispatch_row<1>(W, m, yb, ys, out, os, s);
            yb += c * ys; out += c * os; nt -= c;
        }
        return;
    }
    static const bool v4one = getenv("G9_V4_NT1") != nullptr;   // ruby test: v4 matrices one column a launch
    const int mask = q8_nt_mask(W.L.type);
    while (nt > 0) {
        int c = v4one ? 1 : nt >= 8 ? 8 : nt >= 4 ? 4 : nt == 3 ? 3 : nt >= 2 ? 2 : 1;
        c = mv_v4_max(W.L.type, c);
        while (c > 1 && !(mask >> c & 1)) c = c == 8 ? 4 : c - 1;
        if (c == 8) dispatch_q8<8>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 4) dispatch_q8<4>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 3) dispatch_q8<3>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 2) dispatch_q8<2>(W, m, yb, ys, out, os, ks, ps, s);
        else dispatch_q8<1>(W, m, yb, ys, out, os, ks, ps, s);
        yb += c * ys; out += c * os; nt -= c;
    }
}

__global__ void k_sum_parts(const float * __restrict__ part, int ks, int64_t ps, float * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float a = 0.0f;
    for (int k = 0; k < ks; ++k) a += part[k * ps + i];
    out[i] = a;
}
template <ggml_type T, int NT>
static void launch_f_split(const DevMat & Wd, int64_t m, const float * x, int64_t xs, float * part, int64_t os, int ks, int64_t ps, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    k_mv_f<T, NT><<<dim3((unsigned) L.n_rg, (unsigned) ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), x, xs, part, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
}
template <int NT>
static void dispatch_f_split(const DevMat & W, int64_t m, const float * x, int64_t xs, float * part, int64_t os, int ks, int64_t ps, hipStream_t s) {
    switch (W.L.type) {
        case GGML_TYPE_F32:  launch_f_split<GGML_TYPE_F32, NT>(W, m, x, xs, part, os, ks, ps, s); break;
        case GGML_TYPE_F16:  launch_f_split<GGML_TYPE_F16, NT>(W, m, x, xs, part, os, ks, ps, s); break;
        case GGML_TYPE_BF16: launch_f_split<GGML_TYPE_BF16, NT>(W, m, x, xs, part, os, ks, ps, s); break;
        default: throw std::runtime_error(std::string("mv_f32_splitk: not a float type: ") + ggml_type_name(W.L.type));
    }
}
void mv_f32_splitk(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, int nt, int ks, float * part, hipStream_t s, bool sum) {
    if (!sum && nt != 1 && nt != 2 && nt != 4) throw std::runtime_error("mv_f32_splitk: partials only for 1, 2 or 4 columns");
    while (nt > 0) {
        const int c = nt >= 4 ? 4 : nt >= 2 ? 2 : 1;
        const int64_t ps = (int64_t) c * os, n = ps;
        if (c == 4) dispatch_f_split<4>(W, m, x, xs, part, os, ks, ps, s);
        else if (c == 2) dispatch_f_split<2>(W, m, x, xs, part, os, ks, ps, s);
        else dispatch_f_split<1>(W, m, x, xs, part, os, ks, ps, s);
        if (sum) k_sum_parts<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(part, ks, ps, out, n);
        x += c * xs; out += c * os; nt -= c;
    }
}
int mv_f_waves(const DevMat & W) { return waves_for(W.L); }
void mv_f32(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, int nt, hipStream_t s) {
    mv_units_load();
    while (nt > 0) {
        const int c = nt >= 4 ? 4 : nt >= 2 ? 2 : 1;
        if (c == 4) dispatch_f<4>(W, m, x, xs, out, os, s);
        else if (c == 2) dispatch_f<2>(W, m, x, xs, out, os, s);
        else dispatch_f<1>(W, m, x, xs, out, os, s);
        x += c * xs; out += c * os; nt -= c;
    }
}

#include "mv_idsx.inc"   // G9_FN_EXP: k_mv_x_ids / k_mv_x_ids2
template <ggml_type T>
static bool launch_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt) {
    if constexpr (Fast<T>::ok) {
        if (nt < 1 || nt > 8) return false;
        QuadArgs a{};
        int mx = 0;
        const int S = waves_for(W[0]->L);
        if (f && (64 * S) % 256 != 0) return false;
        for (int i = 0; i < 4; ++i) {
            if (waves_for(W[i]->L) != S) return false;
            a.W[i] = W[i]->mat(0); a.y[i] = (const block_q8_1 *) y[i]; a.o[i] = o[i]; a.N[i] = (int) W[i]->L.N; a.nrg[i] = (int) W[i]->L.n_rg;
            a.ys[i] = W[i]->L.K / 32;
            mx = std::max(mx, a.nrg[i]);
        }
        const V4Layout & L = W[0]->L;
        int zf = 0;
        if (f) {   // the fp32 rows in extra z slices of mx blocks, RB rows a block
            a.f = *f;
            a.f.nt = nt;
            const int RB = 64 * S / 256, nfb = (f->n0[f->nj] * nt + RB - 1) / RB;
            zf = (nfb + mx - 1) / mx;
        }
        const dim3 g((unsigned) mx, 1, 4 + zf);
        const size_t sm = (size_t) nt * S * 64 * sizeof(float);
        const int nsb = (int) L.nsb_full;
        switch (nt) {
            case 1: mvk_fast_quad<T, 1>(g, 64 * S, sm, s, a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 2: mvk_fast_quad<T, 2>(g, 64 * S, sm, s, a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 3: mvk_fast_quad<T, 3>(g, 64 * S, sm, s, a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 4: mvk_fast_quad<T, 4>(g, 64 * S, sm, s, a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 5: mvk_fast_quad<T, 5>(g, 64 * S, sm, s, a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 6: mvk_fast_quad<T, 6>(g, 64 * S, sm, s, a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 7: mvk_fast_quad<T, 7>(g, 64 * S, sm, s, a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            default: mvk_fast_quad<T, 8>(g, 64 * S, sm, s, a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        }
        return true;
    }
    return false;
}

template <ggml_type T>
static bool launch_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s) {
    if constexpr (Fast<T>::ok) {
        const V4Layout & L = A.L;
        const int S = waves_for(L);
        const int cap = T == GGML_TYPE_Q8_0 && S == 8 && L.N == 512 && L.n_rg == 8 ? 12 : 0;
        mvk_fast_pair<T>(dim3((unsigned) L.n_rg, 1, 2), 64 * S, r19_lds(cap, 64 * S, 0, S * 64 * sizeof(float)), s, A.mat(0), B.mat(0), (const block_q8_1 *) ya,
            (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
        return true;
    }
    return false;
}

bool mv_q8_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s) {
    mv_units_load();
    static const bool off = getenv("G9_PAIR") && atoi(getenv("G9_PAIR")) == 0;
    if (off || g_generic || !A.quant() || !B.quant() || A.L.row || B.L.row) return false;
    const V4Layout & a = A.L, & b = B.L;
    if (a.type != b.type || a.K != b.K || a.N != b.N || a.n_rg != b.n_rg || a.nsb_full != b.nsb_full || a.rem != b.rem ||
        a.W_tail != b.W_tail || a.rg_bytes != b.rg_bytes) return false;
    switch (a.type) {
#define C(T) case T: return launch_pair<T>(A, ya, oa, B, yb, ob, s);
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

bool mv_q8_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt) {
    mv_units_load();
    static const bool off = getenv("G9_PAIR") && atoi(getenv("G9_PAIR")) == 0;
    if (off || g_generic) return false;
    const V4Layout & a = W[0]->L;
    for (int i = 0; i < 4; ++i) {
        if (!W[i]->quant() || W[i]->L.row) return false;
        const V4Layout & b = W[i]->L;
        if (a.type != b.type || a.K != b.K || a.nsb_full != b.nsb_full || a.rem != b.rem || a.W_tail != b.W_tail || a.rg_bytes != b.rg_bytes)
            return false;
    }
    switch (a.type) {
#define C(T) case T: return launch_quad<T>(W, y, o, s, f, nt);
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

template <ggml_type T> static int items_nt() {
    if constexpr (Fast<T>::ok) { if (!g_generic) return 8; }
    const int m = q8_nt_mask<T>();
    return m >> 8 & 1 ? 8 : m >> 4 & 1 ? 4 : m >> 2 & 1 ? 2 : 1;
}

template <ggml_type T>
static void launch_items(const DevMat & W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = waves_for(L), nt = items_nt<T>();
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
#define G9_IA W.d, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes
    if constexpr (Fast<T>::ok) {
        if (!g_generic) { mvk_fastn_items<T, 8>(grid, 64 * S, 8 * S * 64 * sizeof(float), s, G9_IA); return; }
    }
    if (nt == 8) mvk_q8_items<T, 8>(grid, 64 * S, 8 * S * 64 * sizeof(float), s, G9_IA);
    else if (nt == 4) mvk_q8_items<T, 4>(grid, 64 * S, 4 * S * 64 * sizeof(float), s, G9_IA);
    else if (nt == 2) mvk_q8_items<T, 2>(grid, 64 * S, 2 * S * 64 * sizeof(float), s, G9_IA);
    else mvk_q8_items<T, 1>(grid, 64 * S, 1 * S * 64 * sizeof(float), s, G9_IA);
#undef G9_IA
}

#define G9_ITEM_TYPES(C) C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) \
    C(GGML_TYPE_Q2_0) C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) \
    C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S) \
    C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)

int mv_q8_items_nt(const DevMat & W) {
    mv_units_load();
    if (W.L.row || !W.quant()) return 0;
    switch (W.L.type) {
#define C(T) case T: return items_nt<T>();
        G9_ITEM_TYPES(C)
#undef C
        default: return 0;
    }
}

bool mv_q8_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    mv_units_load();
    if (W.L.row || !W.quant() || n < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (W.L.type) {
#define C(T) case T: launch_items<T>(W, it, n, yb, ys, out, os, s); return true;
        G9_ITEM_TYPES(C)
#undef C
        default: return false;
    }
}
#undef G9_ITEM_TYPES

int mv_mmq_cols(const DevMat & W) {
    static const int env = getenv("G9_MMQ_NC") ? atoi(getenv("G9_MMQ_NC")) : 16;   // measured: 16 > 8 > 32 > 64 (Inkling UD prefill)
    const V4Layout & L = W.L;
    static const bool iq4 = !getenv("G9_MMQ_IQ4") || atoi(getenv("G9_MMQ_IQ4")) != 0;   // 0: IQ4_XS experts on the items matvec
    static const bool iq3 = !getenv("G9_MMQ_IQ3") || atoi(getenv("G9_MMQ_IQ3")) != 0;   // 0: IQ3_XXS / IQ3_S experts on the items matvec
    // a partial superblock: k_mmqk_items' one-block tail of a two-block K-quant (Q6_K, IQ3_XXS, IQ3_S; e.g. Inkling K = 2304 / 768)
    const bool tail1 = L.rem == 1 && !L.r11 && g_mmq_k &&
                       (L.type == GGML_TYPE_Q6_K || (iq3 && (L.type == GGML_TYPE_IQ3_XXS || L.type == GGML_TYPE_IQ3_S)));
    if (L.row || !W.quant() || (L.rem != 0 && !tail1) || g_generic) return 0;
    static const bool k32 = getenv("G9_MMQ_K32") && !strcmp(getenv("G9_MMQ_K32"), "1");   // 0: Q3_K / Q2_K experts on the items matvec
    static const int iq2e = mmq_env("G9_MMQ_IQ2");
    const bool iq2 = iq2e < 0 ? g_mmq_fn : iq2e;   // IQ2_XXS / IQ2_XS / IQ2_S experts (0: the items matvec)
    // Q2_0 / IQ4_NL experts (Flash-Next down) on k_mmq_items, as the K-quants only with mv_set_mmq_k (qwen35 MoE; Inkling's
    // IQ4_NL keeps its matvec). Rounding differs from the items matvec (sequential K, one integer sum a q8_1 block): prefill
    // KLD bar. 0: the items matvec
    static const int q2ne = mmq_env("G9_MMQ_Q2IQ4");
    const bool q2n = q2ne < 0 ? g_mmq_fn : q2ne;
    const bool kq = L.type == GGML_TYPE_Q4_K || L.type == GGML_TYPE_Q5_K || L.type == GGML_TYPE_Q6_K || (iq4 && L.type == GGML_TYPE_IQ4_XS) ||
                    (k32 && (L.type == GGML_TYPE_Q3_K || L.type == GGML_TYPE_Q2_K)) ||
                    (iq3 && (L.type == GGML_TYPE_IQ3_XXS || L.type == GGML_TYPE_IQ3_S)) ||
                    (iq2 && (L.type == GGML_TYPE_IQ2_XXS || L.type == GGML_TYPE_IQ2_XS || L.type == GGML_TYPE_IQ2_S)) ||
                    (q2n && (L.type == GGML_TYPE_Q2_0 || L.type == GGML_TYPE_IQ4_NL));
    if (L.type != GGML_TYPE_NVFP4 && L.type != GGML_TYPE_Q8_0 && !(kq && g_mmq_k)) return 0;
    if (tune_get(TUNE_MMQ_ON, L.type, L.N, L.K) == 0) return 0;
    const int tv = tune_get(TUNE_MMQ_NC, L.type, L.N, L.K);
    int nc = (tv == 8 || tv == 16 || tv == 32 || tv == 64) ? tv : (env == 8 || env == 32 || env == 64 ? env : 16);
    if ((L.type == GGML_TYPE_Q2_K || L.type == GGML_TYPE_Q3_K) && (nc == 8 || nc == 64)) nc = nc == 64 ? 32 : 16;
    return nc;
}

bool mv_mmq_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    mv_units_load();
    const int nc = mv_mmq_cols(W);
    if (!nc || n < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if (W.L.r11) {
        switch (W.L.type) {
            case GGML_TYPE_Q4_K: mvk_mmqk<GGML_TYPE_Q4_K, true>(W, nc, it, n, yb, ys, out, os, s); return true;
            case GGML_TYPE_Q5_K: mvk_mmqk<GGML_TYPE_Q5_K, true>(W, nc, it, n, yb, ys, out, os, s); return true;
            case GGML_TYPE_Q6_K: mvk_mmqk<GGML_TYPE_Q6_K, true>(W, nc, it, n, yb, ys, out, os, s); return true;
            default: return false;
        }
    }
    switch (W.L.type) {
        case GGML_TYPE_NVFP4: mvk_mmq<GGML_TYPE_NVFP4>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q8_0:  mvk_mmq<GGML_TYPE_Q8_0>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q2_0:  mvk_mmq<GGML_TYPE_Q2_0>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ4_NL: mvk_mmq<GGML_TYPE_IQ4_NL>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q2_K:  mvk_mmqk<GGML_TYPE_Q2_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q3_K:  mvk_mmqk<GGML_TYPE_Q3_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q4_K:  mvk_mmqk<GGML_TYPE_Q4_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q5_K:  mvk_mmqk<GGML_TYPE_Q5_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q6_K:  mvk_mmqk<GGML_TYPE_Q6_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ4_XS: mvk_mmqk<GGML_TYPE_IQ4_XS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ3_XXS: mvk_mmqk<GGML_TYPE_IQ3_XXS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ3_S: mvk_mmqk<GGML_TYPE_IQ3_S>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ2_XXS: mvk_mmqk<GGML_TYPE_IQ2_XXS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ2_XS: mvk_mmqk<GGML_TYPE_IQ2_XS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ2_S: mvk_mmqk<GGML_TYPE_IQ2_S>(W, nc, it, n, yb, ys, out, os, s); return true;
        default: return false;
    }
}

bool mv_q6_static_pair(const DevMat & A, const DevMat & B, const int * ids, int nz, const void * y,
                       int64_t yz, float * oa, float * ob, int64_t oz, hipStream_t s) {
    mv_units_load();
    if (g_generic || Fast<GGML_TYPE_Q6_K>::ok || !A.quant() || !B.quant() ||
        !ids2_static::eligible(A.L, B.L, nz, yz, oz)) return false;
    if (getenv("G9_IDS2") || getenv("G9_IDS_S") || getenv("G9_IDS_SS") || getenv("G9_IDS_RULE") ||
        tune_get(TUNE_IDS_S, A.L.type, A.L.N, A.L.K) != -1 || g_tune_rec) return false;
    hipStreamCaptureStatus status;
    if (!s || hipStreamIsCapturing(s, &status) != hipSuccess || status != hipStreamCaptureStatusNone) return false;
    const int waves = ids_waves(A.L);
    const dim3 grid(8, 1, (unsigned) (2 * nz));
    mvk_q6_static_pair(grid, 64 * waves, waves * 64 * sizeof(float), s,
        A.d, B.d, ids, nz, (const block_q8_1 *) y, oa, ob);
    return true;
}


bool mv_q8_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const void * y, int64_t yz, float * oa, float * ob, int64_t oz,
                hipStream_t s, const int * idb) {
    if (!idb) idb = ids;
    mv_units_load();
    const V4Layout & L = A.L;
    static const bool off = getenv("G9_IDS2") && atoi(getenv("G9_IDS2")) == 0;
    if (off || L.row || B.L.row || !A.quant() || nz < 1 || A.L.type != B.L.type || A.L.N != B.L.N || A.L.K != B.L.K ||
        A.L.mat_bytes != B.L.mat_bytes || A.L.rg_bytes != B.L.rg_bytes || A.L.n_rg != B.L.n_rg) return false;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) (2 * nz));
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if (x_on() && !g_generic && x_ids2_any(L, S, A.d, B.d, ids, nz, yb, yz, oa, ob, oz, idb, s)) return true;
    switch (L.type) {
#define C(T) case T:         if constexpr (Fast<T>::ok) { if (!g_generic) { mvk_fast_ids2<T>(grid, 64 * S, S * 64 * sizeof(float), s, A.d, B.d, L.mat_bytes, ids, nz,             yb, yz, oa, ob, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, idb); return true; } }         mvk_q8_ids2<T>(grid, 64 * S, S * 64 * sizeof(float), s, A.d, B.d, L.mat_bytes, ids, nz, yb, yz, oa, ob, oz, (int) L.N, (int) L.nsb_full,             L.rem, L.W_tail, L.rg_bytes, idb); return true;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

int ids_waves(const V4Layout & L) {
    // exploration: waves a block (1..8) for the grouped kernels; G9_IDS_SL / G9_IDS_SS only for >= 9 / < 9 superblocks a row
    static const int ids_s = getenv("G9_IDS_S") ? atoi(getenv("G9_IDS_S")) : 0;
    static const int ids_sl = getenv("G9_IDS_SL") ? atoi(getenv("G9_IDS_SL")) : ids_s, ids_ss = getenv("G9_IDS_SS") ? atoi(getenv("G9_IDS_SS")) : ids_s;
    static const bool ids_rule = !getenv("G9_IDS_RULE") || atoi(getenv("G9_IDS_RULE")) != 0;
    int want = L.nsb() >= 9 ? ids_sl : ids_ss;
    // measured (Inkling GSQ, IQ1_S..IQ3_S gate_up, 4.5 superblocks a row): 3 waves a block 76.9 -> 78.2 tok/s against
    // the G9_WAVES rule (5); 2 and 4 slower. Changes the sums. G9_IDS_RULE=0: the G9_WAVES rule.
    if (want <= 0 && ids_rule && L.nsb() < 9) want = 3;
    const int tv = tune_get(TUNE_IDS_S, L.type, L.N, L.K);
    if (tv > 0) want = tv;
    return want > 0 ? (int) std::min<int64_t>(std::min(want, 8), std::max<int64_t>(1, L.nsb())) : waves_for(L);
}

int mv_q8_waves(const V4Layout & L, bool grouped) { return grouped ? ids_waves(L) : waves_for(L); }

// k_quantize_q8_1's math for one value of a row (that kernel is left as it is)
static __device__ __forceinline__ void mv_store_q8_1(float xi, block_q8_1 * row, int64_t k) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = row + k / QK8_1;
    b->qs[k % QK8_1] = q;
    if (k % QK8_1 == 0) b->ds = make_half2(d, d * sum);
}

// Match k_mv_fast_ids2's order and contraction policy. Each of the two matrices
// gets three waves: superblocks (0,3,6), (1,4,7), (2,5), then a sum in wave order.
// Read the token directly instead of materializing eight copies with k_moe_rows.
__global__ void __launch_bounds__(384) k_mv_iq4_gu(const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, block_q8_1 * __restrict__ hq) {
    constexpr int W = 34, group = 8 * W * 256;
    const int z = blockIdx.y, r = blockIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const uint8_t * base = (wave < 3 ? gate : up) + ((size_t) ids[z] * 8 + r) * group;
    const CAS int * x = (const CAS int *) (y + (z / 8) * 64);
    float a[1] = {};
    for (int sb = wave % 3; sb < 8; sb += 3)
        fast_blocks<GGML_TYPE_IQ4_XS, 1, 0, 0, 1, 136, 8, W>(base + sb * W * 256, lane, x, 0, sb * 8, a, nullptr);
    __shared__ float part[6][64];
    part[wave][lane] = a[0];
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int w = 0; w < 3; ++w) { g += part[w][lane]; u += part[w + 3][lane]; }
        mv_store_q8_1((g / (1.0f + expf(-g))) * u, hq + z * 16, r * 64 + lane);
    }
}

bool mv_iq4_gu(const DevMat & gate, const DevMat & up, const int * ids, int nt, const void * y, void * hq, hipStream_t s) {
    mv_units_load();
    auto fits = [](const V4Layout & l) {
        return l.type == GGML_TYPE_IQ4_XS && !l.row && !l.r11 && !l.r4 && l.cut == 1 &&
               l.K == 2048 && l.N == 512 && l.n_mat == 256 && l.g == 1 && l.W == 34 &&
               l.nsb_full == 8 && !l.rem && l.rg_bytes == 8 * 34 * 256 && l.mat_bytes == 8 * l.rg_bytes &&
               l.bytes == 256 * l.mat_bytes;
    };
    static const bool ids2 = !getenv("G9_IDS2") || atoi(getenv("G9_IDS2")) != 0;
    if (g_generic || g_tune_rec || !ids2 || nt < 1 || nt > 8 || !fits(gate.L) || !fits(up.L) || ids_waves(gate.L) != 3)
        return false;
    k_mv_iq4_gu<<<dim3(8, nt * 8), 384, 0, s>>>(gate.d, up.d, ids, (const block_q8_1 *) y, (block_q8_1 *) hq);
    return true;
}

bool mv_q8_gate8(const DevMat & W, const int * ids, int rows, const void * y, float * out, hipStream_t s) {
    mv_units_load();
    const V4Layout & L = W.L;
    if (L.row || g_generic || rows < 2 || rows > 4) return false;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) (8 * rows));
    auto launch = [&](auto tag) {
        mvk_gate8<decltype(tag)::value>(grid, 64 * S, S * 64 * sizeof(float), s,
            W.d, L.mat_bytes, ids, (const block_q8_1 *) y, L.K / QK8, out, L.N,
            (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
    };
    if (L.type == GGML_TYPE_NVFP4) launch(std::integral_constant<ggml_type, GGML_TYPE_NVFP4>{});
    else if (L.type == GGML_TYPE_Q8_0) launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
    else return false;
    return true;
}

bool mv_q8_ids(const DevMat & W, const int * ids, int nz, const void * y, int64_t yz, float * out, int64_t oz, hipStream_t s) {
    mv_units_load();
    const V4Layout & L = W.L;
    if (L.row || !W.quant() || nz < 1) return false;
    const int S = ids_waves(L);
    static const bool ids_log = getenv("G9_IDS_LOG") != nullptr;
    if (ids_log) fprintf(stderr, "ids %s N %lld nsb %lld rem %d n_rg %lld S %d\n", ggml_type_name(L.type), (long long) L.N, (long long) L.nsb_full, L.rem, (long long) L.n_rg, S);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) nz);
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if (x_on() && !g_generic && x_ids_any(L, S, W.d, ids, yb, yz, out, oz, nz, s)) return true;
    switch (L.type) {
#define C(T) case T: \
        if constexpr (Fast<T>::ok) { if (!g_generic) { mvk_fast_ids<T>(grid, 64 * S, S * 64 * sizeof(float), s, W.d, L.mat_bytes, ids, yb, yz, out, oz, \
            (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes); return true; } } \
        mvk_q8_ids<T>(grid, 64 * S, S * 64 * sizeof(float), s, W.d, L.mat_bytes, ids, yb, yz, out, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, \
            L.rg_bytes); return true;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

#include "fn_dn4.inc"   // G9_FN_DN4: Flash-Next's fused dense launches for 2 .. 5 columns
} // namespace g9
