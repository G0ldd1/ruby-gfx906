// Muse Glimmer 1.5 forward pass (glimmer.h). Small ops follow ggml-cuda's formulas (rms_norm rsqrtf(mean + eps), silu
// x / (1 + exp(-x)), rope_norm theta = p * powf(powf(base, -2 / n_dims), i), tanh softcap) so the KLD gate measures the
// kernels, not formula drift. Layer order from llama.cpp src/models/muse-glimmer.cpp (see GlimmerConfig in config.h).
#include "glimmer.h"
#include "gemm.h"
#include "gl_w4.h"
#include "mv.h"
#include "device.h"
#include "glimmer_ts.h"
#include "../../text/glimmer_vision.h"
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

#define GL_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) { \
    fprintf(stderr, "rocBLAS error %d at %s:%d: %s\n", (int) e_, __FILE__, __LINE__, #x); abort(); } } while (0)

namespace g9 {

bool glimmer_is_mat(const TensorInfo & t) { return t.n_dims >= 2; }

GlimmerKvMode parse_glimmer_kv(const std::string & s) {
    if (s.empty() || s == "f16" || s == "fp16") return GlimmerKvMode::F16;
    if (s == "q8_0" || s == "q8") return GlimmerKvMode::Q8_0;
    if (s == "f16-q8_0" || s == "f16:q8_0" || s == "f16+q8_0" || s == "f16_q8_0") return GlimmerKvMode::F16_Q8;
    throw std::runtime_error("glimmer: unknown KV cache format '" + s + "' (expected f16, f16-q8_0, or q8_0)");
}

GlimmerKvMode glimmer_kv_of(int kv_type) {
    if (kv_type == 2) throw std::runtime_error("glimmer: --kv tq4 is for Qwen (Muse Glimmer takes f16, f16-q8_0 or q8_0)");
    return kv_type == 3 ? GlimmerKvMode::F16_Q8 : kv_type == 1 ? GlimmerKvMode::Q8_0 : GlimmerKvMode::F16;
}

GlimmerKvMode glimmer_kv_env(int kv_type) {
    const char * e = getenv("G9_KV");
    const GlimmerKvMode m = glimmer_kv_of(kv_type);
    return m == GlimmerKvMode::F16 && e && *e ? parse_glimmer_kv(e) : m;
}

const char * glimmer_kv_name(GlimmerKvMode m) {
    switch (m) {
        case GlimmerKvMode::F16_Q8: return "f16-q8_0";
        case GlimmerKvMode::Q8_0:   return "q8_0";
        default:                    return "f16";
    }
}

namespace {

struct gl_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(gl_q8_1) == 36, "q8_1");

constexpr int HD = 128;        // head dim (load_glimmer checks)
constexpr int NBS = 1024;      // fallback norm block size (E > 8192)
constexpr int MBS = 512;       // single-block-per-row norm (up to E = 8192 in registers)
constexpr int MMAXJ = 16;

// reductions over 32 lanes: four steps inside a row of 16 without the LDS unit's latency (dpp), one exchange
template <int C> __device__ __forceinline__ int gl_dpp(int x) { return __builtin_amdgcn_update_dpp(x, x, C, 0xf, 0xf, false); }
constexpr int DPP_SWAP1 = 0xB1, DPP_SWAP2 = 0x4E, DPP_MIRROR8 = 0x141, DPP_MIRROR16 = 0x140;
__device__ __forceinline__ float gl_max32(float a) {
    a = fmaxf(a, __int_as_float(gl_dpp<DPP_SWAP1>(__float_as_int(a))));
    a = fmaxf(a, __int_as_float(gl_dpp<DPP_SWAP2>(__float_as_int(a))));
    a = fmaxf(a, __int_as_float(gl_dpp<DPP_MIRROR8>(__float_as_int(a))));
    a = fmaxf(a, __int_as_float(gl_dpp<DPP_MIRROR16>(__float_as_int(a))));
    return fmaxf(a, __shfl_xor(a, 16, 32));
}
__device__ __forceinline__ int gl_sum32(int q) {
    q += gl_dpp<DPP_SWAP1>(q); q += gl_dpp<DPP_SWAP2>(q); q += gl_dpp<DPP_MIRROR8>(q); q += gl_dpp<DPP_MIRROR16>(q);
    return q + __shfl_xor(q, 16, 32);
}

// q8_1 of v at element i of rows of q8 blocks (i % 32 == lane within 32 consecutive lanes): k_quantize_q8_1's math.
// rec: also k_gl_w4's record r of the block (gl_w4.h)
__device__ __forceinline__ void gl_q8_store(float v, int64_t i, gl_q8_1 * __restrict__ yq, GlRecOut rec = {}, int64_t r = 0) {
    const float amax = gl_max32(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    const int sum = gl_sum32(q), l = (int) (i % 32);
    gl_q8_1 * bq = yq + i / 32;
    bq->qs[l] = q;
    if (l == 0) bq->ds = make_half2(d, d * sum);
    if (rec.yl) {
        int w = (int) ((uint32_t) (uint8_t) q << 8 * (l % 4));
        w |= gl_dpp<DPP_SWAP1>(w); w |= gl_dpp<DPP_SWAP2>(w);
        uint32_t * o = rec.yl + r * GLW4_REC;
        if (l % 4 == 0) o[l / 4] = (uint32_t) w;
        const float dh = __half2float(__float2half(d));   // d as the q8_1 block holds it
        if (l < 2) o[8 + l] = __float_as_uint(l ? -(dh * (float) sum) : dh);
    }
}

// Per-head q8_0 KV entry: 4 sub-blocks of 32 int8s + 4 fp16 scales = 136 bytes (8-byte aligned; 47% smaller than 256B f16)
struct GlKvQ8Head { int8_t qs[HD]; __half sc[HD / 32]; };
static_assert(sizeof(GlKvQ8Head) == 136, "GlKvQ8Head");

__device__ __forceinline__ void gl_kv_q8_store(float v, int d, GlKvQ8Head * __restrict__ dst) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float sc = amax / 127.0f;
    const float isc = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * isc);
    dst->qs[d] = (int8_t) max(-127, min(127, q));
    if ((d & 31) == 0) dst->sc[d >> 5] = __float2half(sc);
}

// Dequantise a [nk][HD] key/value tile of one KV head from q8_0 cache to fp16 for rocBLAS prefill attention
__global__ void __launch_bounds__(HD) k_gl_deq_kv(const uint8_t * __restrict__ src, size_t rb, int kvh, int k0_off, __half * __restrict__ dst) {
    const int row = blockIdx.x, d = threadIdx.x;
    const GlKvQ8Head * h = (const GlKvQ8Head *) (src + (size_t) (k0_off + row) * rb) + kvh;
    dst[(size_t) row * HD + d] = __float2half((float) h->qs[d] * __half2float(h->sc[d >> 5]));
}

template <int BS>
__device__ __forceinline__ float gl_block_sum(float v, float * sh) {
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

// single-block-per-row norm+add+norm (reads xi, t, wp, wn ONCE instead of 7x; optional fp16 t/y and optional q8_1). Every
// load starts before the first sum (xo is not xi), so the block waits for memory once and not in every round of its three loops.
// LATE: xi and the weights are read where they are used, which frees 48 registers: two blocks fit a CU. Faster from 64 rows on.
template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8, bool LATE = false>
__global__ void __launch_bounds__(MBS) k_gl_mix_row(const float * __restrict__ xi, const void * __restrict__ tv,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo, const float * __restrict__ wn, float eps2,
        void * __restrict__ yv, gl_q8_1 * __restrict__ yq, int n, GlRecOut rec) {
    __shared__ float sh[MBS / 64];
    const int64_t ro = (int64_t) blockIdx.x * n;
    xi += ro; xo += ro;
    if constexpr (WRITE_Q8) yq += ro / 32;
    const float * tf = (!T_F16 && tv) ? (const float *) tv + ro : nullptr;
    const __half * th = (T_F16 && tv) ? (const __half *) tv + ro : nullptr;
    float * yf = Y_F16 ? nullptr : (float *) yv + ro;
    __half * yh = Y_F16 ? (__half *) yv + ro : nullptr;

    const int nb = gridDim.y, mb = blockIdx.y;   // several blocks a row: each sums all of it and stores every nb-th round
    const int tid = threadIdx.x, nf = n / MBS;   // full rounds, then the tail's threads
    float buf[MMAXJ], x0[MMAXJ], p[MMAXJ], q[MMAXJ];
    const auto rounds = [&](auto && f) {
#pragma unroll
        for (int j = 0; j < MMAXJ; ++j) {
            if (j < nf) f(j, j * MBS + tid);
            else if (j == nf && j * MBS + tid < n) f(j, j * MBS + tid);
        }
    };
    rounds([&](int j, int i) {
        buf[j] = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
        if constexpr (LATE) return;
        if constexpr (MODE != 0) { x0[j] = xi[i]; p[j] = wp[i]; }
        q[j] = wn[i];
    });
    float s = 0.0f;
    rounds([&](int j, int) { s += buf[j] * buf[j]; });
    s = gl_block_sum<MBS>(s, sh);
    const float r1 = rsqrtf(s / n + eps1);

    float s2 = 0.0f;
    rounds([&](int j, int i) {
        const float v = MODE == 0 ? buf[j] * r1 : (LATE ? xi[i] : x0[j]) + (buf[j] * r1) * (LATE ? wp[i] : p[j]);
        buf[j] = v;
        if (j % nb == mb) xo[i] = v;
        s2 += v * v;
    });
    s2 = gl_block_sum<MBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);

    rounds([&](int j, int i) {
        if (j % nb != mb) return;
        const float yi = (buf[j] * r2) * (LATE ? wn[i] : q[j]);
        if constexpr (Y_F16) yh[i] = __float2half(yi);
        else yf[i] = yi;
        if constexpr (WRITE_Q8) gl_q8_store(yi, (int64_t) i, yq, rec, (int64_t) (i / 32) * rec.ntl + blockIdx.x);
    });
}

// fallback for n > MBS * MMAXJ (8192)
template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8>
__global__ void __launch_bounds__(NBS) k_gl_mix(const float * __restrict__ xi, const void * __restrict__ tv,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo, const float * __restrict__ wn, float eps2,
        void * __restrict__ yv, gl_q8_1 * __restrict__ yq, int n, GlRecOut rec) {
    __shared__ float sh[NBS / 64];
    const int64_t ro = (int64_t) blockIdx.y * n;
    xi += ro; xo += ro;
    if constexpr (WRITE_Q8) yq += ro / 32;
    const float * tf = (!T_F16 && tv) ? (const float *) tv + ro : nullptr;
    const __half * th = (T_F16 && tv) ? (const __half *) tv + ro : nullptr;
    float * yf = Y_F16 ? nullptr : (float *) yv + ro;
    __half * yh = Y_F16 ? (__half *) yv + ro : nullptr;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += NBS) {
        const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
        s += a * a;
    }
    s = gl_block_sum<NBS>(s, sh);
    const float r1 = rsqrtf(s / n + eps1);
    float s2 = 0.0f;
    for (int i = threadIdx.x; i < n; i += NBS) {
        const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
        const float v = MODE == 0 ? a * r1 : xi[i] + (a * r1) * wp[i];
        s2 += v * v;
    }
    s2 = gl_block_sum<NBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);
    const int i = blockIdx.x * NBS + threadIdx.x;
    if (i >= n) return;
    const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
    const float v = MODE == 0 ? a * r1 : xi[i] + (a * r1) * wp[i];
    xo[i] = v;
    const float yi = (v * r2) * wn[i];
    if constexpr (Y_F16) yh[i] = __float2half(yi);
    else yf[i] = yi;
    if constexpr (WRITE_Q8) gl_q8_store(yi, (int64_t) i, yq, rec, (int64_t) (i / 32) * rec.ntl + blockIdx.y);
}

template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8>
static void launch_mix(int nt, int E, const float * xi, const void * tv, const float * wp, float eps1,
                       float * xo, const float * wn, float eps2, void * yv, gl_q8_1 * yq, hipStream_t st, GlRecOut rec = {}) {
    if (E <= MBS * MMAXJ && nt >= 64)
        k_gl_mix_row<MODE, T_F16, Y_F16, WRITE_Q8, true><<<dim3(nt, 1), MBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, E, rec);
    else if (E <= MBS * MMAXJ)
        k_gl_mix_row<MODE, T_F16, Y_F16, WRITE_Q8><<<dim3(nt, std::max(1, std::min(7, 56 / nt))), MBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, E, rec);
    else
        k_gl_mix<MODE, T_F16, Y_F16, WRITE_Q8><<<dim3((E + NBS - 1) / NBS, nt), NBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, E, rec);
}

// the sliding-window layers' KV is a ring of W rows: position k is in row k % W. A pass touches fewer than W consecutive
// positions, so with base = the last multiple of W at or below its last position one compare gives the row (base 0: row = k)
__host__ __device__ __forceinline__ int gl_row(int k, int base, int W) { const int r = k - base; return r < 0 ? r + W : r; }

// forward_multi (one pass for several sequences): a column's position, its sequence's ring wrap and its sequence, and each
// sequence's K and V of a layer. In buffers of the model's own (cols_, kvt_). pad: k_gl_attn_v2_t's block list
struct GlCol { int pos, base, seq, pad; };
struct GlCol16 { GlCol c[16]; };
struct GlKv { void * k, * v; };
__global__ void k_gl_cols(GlCol * __restrict__ dst, GlCol16 v, int n) { for (int i = 0; i < n; ++i) dst[i] = v.c[i]; }
__global__ void k_gl_kvt(GlKv * __restrict__ dst, void * k, void * v) { dst->k = k; dst->v = v; }
// around a captured step (docs/dev/decode-graphs.md): the input rows from mapped host memory, a tap row, and an empty launch that a
// copy to the host waits for (ROCm 7.10: a copy right after a replayed graph can start before the graph's last kernel is done)
__global__ void __launch_bounds__(256) k_gl_take_in(const float * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
__global__ void __launch_bounds__(256) k_gl_tap(const float * __restrict__ src, float * __restrict__ dst, int E, int nj, int ti) {
    const int64_t r = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < E) dst[(r * nj + ti) * E + i] = src[r * E + i];
}
__global__ void k_gl_after(int * p) { if (threadIdx.x > 0) *p = 0; }

// per (head, token): q / k head rms norm * attn_q_norm / attn_k_norm; RoPE NORM (consecutive pairs) on sliding-window
// layers (rope_pattern = is_swa); K and V rows (f16, or q8_0: KQ8 / VQ8; k_rb / v_rb bytes each) at row gl_row(p, base, W). Blocks 0 .. Hq - 1 the q heads (in place),
// Hq .. Hq + Hkv - 1 the kv heads. TAB (forward_multi): column tk's position, ring wrap and cache come from cols[tk] / kvt
// (kc, vc, p0, base unused), the same arithmetic.
template <bool TAB, bool KQ8, bool VQ8>
__global__ void __launch_bounds__(HD) k_gl_qk(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, void * __restrict__ kc, void * __restrict__ vc,
        int Hq, int Hkv, float eps, int p0, int base, int W, int rope, float theta_scale, size_t k_rb, size_t v_rb,
        const GlCol * __restrict__ cols, const GlKv * __restrict__ kvt) {
    __shared__ float sh[HD / 64 > 0 ? HD / 64 : 1];
    __shared__ float rr[HD];
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const bool isq = h < Hq;
    const int hk = h - Hq;
    const float x = isq ? q[((int64_t) tk * Hq + h) * HD + d] : k[((int64_t) tk * Hkv + hk) * HD + d];
    const float s = gl_block_sum<HD>(x * x, sh);
    const float r = rsqrtf(s / HD + eps);
    float y = (x * r) * (isq ? qn[d] : kn[d]);
    int p = p0 + tk;
    if constexpr (TAB) {
        const GlCol c = cols[tk];
        const GlKv kv = kvt[c.seq];
        p = c.pos; base = rope ? c.base : 0; kc = kv.k; vc = kv.v;
    }
    if (rope) {
        rr[d] = y;
        __syncthreads();
        const int i = d >> 1;
        const float th = (float) p * powf(theta_scale, (float) i);
        float sn, c;
        sincosf(th, &sn, &c);
        const float x0 = rr[2 * i], x1 = rr[2 * i + 1];
        y = (d & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
    }
    if (isq) { q[((int64_t) tk * Hq + h) * HD + d] = y; return; }
    const size_t row = (size_t) gl_row(p, base, W);
    if constexpr (KQ8) gl_kv_q8_store(y, d, (GlKvQ8Head *) ((uint8_t *) kc + row * k_rb) + hk);
    else ((__half *) ((uint8_t *) kc + row * k_rb))[(int64_t) hk * HD + d] = __float2half(y);
    const float vv = v[((int64_t) tk * Hkv + hk) * HD + d];
    if constexpr (VQ8) gl_kv_q8_store(vv, d, (GlKvQ8Head *) ((uint8_t *) vc + row * v_rb) + hk);
    else ((__half *) ((uint8_t *) vc + row * v_rb))[(int64_t) hk * HD + d] = __float2half(vv);
}

// k_gl_qk for a prompt chunk with fp16 KV, the same bits: a block is a KV head of a token with its NQ query heads, so the
// rotation's angles are computed once for NQ + 1 heads
template <int NQ>
__global__ void __launch_bounds__(HD) k_gl_qk1(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, __half * __restrict__ kc, __half * __restrict__ vc,
        int Hkv, float eps, int p0, int base, int W, int rope, float theta_scale, int64_t kvrow) {
    __shared__ float sh[2][NQ + 1];
    const int hk = blockIdx.x, tk = blockIdx.y, d = threadIdx.x, w = d / 64;
    float * qr = q + (((int64_t) tk * Hkv + hk) * NQ) * HD + d;
    const int64_t kat = ((int64_t) tk * Hkv + hk) * HD + d;
    float x[NQ + 1], s[NQ + 1];
#pragma unroll
    for (int h = 0; h < NQ; ++h) x[h] = qr[h * HD];
    x[NQ] = k[kat];
    const float vv = v[kat], nq = qn[d], nk = kn[d];
#pragma unroll
    for (int h = 0; h <= NQ; ++h) {
        s[h] = x[h] * x[h];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s[h] += __shfl_xor(s[h], o, 64);
    }
    if (d % 64 == 0)
#pragma unroll
        for (int h = 0; h <= NQ; ++h) sh[w][h] = s[h];
    __syncthreads();
    float sn = 0.0f, c = 1.0f;
    const int p = p0 + tk;
    if (rope) sincosf((float) p * powf(theta_scale, (float) (d >> 1)), &sn, &c);
#pragma unroll
    for (int h = 0; h <= NQ; ++h) {
        const float r = rsqrtf((sh[0][h] + sh[1][h]) / HD + eps);
        float y = (x[h] * r) * (h < NQ ? nq : nk);
        if (rope) {
            const float o = __shfl_xor(y, 1, 64), x0 = d & 1 ? o : y, x1 = d & 1 ? y : o;
            y = (d & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
        }
        x[h] = y;
    }
#pragma unroll
    for (int h = 0; h < NQ; ++h) qr[h * HD] = x[h];
    const int64_t at = (int64_t) gl_row(p, base, W) * kvrow + (int64_t) hk * HD + d;
    kc[at] = __float2half(x[NQ]); vc[at] = __float2half(vv);
}

// fused prefill fp16 variant: reads concatenated fp16 [q | k | v | gate] (stride ntot), writes pre-scaled fp16 Q
// directly in [Hkv][nt][G][HD] layout for attn_pf_h (eliminating k_gl_q2h), and K / V straight to the f16 KV cache.
template <bool KQ8, bool VQ8>
__global__ void __launch_bounds__(HD) k_gl_qk_h(const __half * __restrict__ qkvg, int64_t ntot,
        const float * __restrict__ qn, const float * __restrict__ kn, __half * __restrict__ qh_out,
        void * __restrict__ kc, void * __restrict__ vc, int nt, int Hq, int Hkv, float eps, int p0, int base, int W,
        int rope, float theta_scale, float attn_scale, size_t k_rb, size_t v_rb) {
    __shared__ float sh[HD / 64 > 0 ? HD / 64 : 1];
    __shared__ float rr[HD];
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const bool isq = h < Hq;
    const int hk = h - Hq;
    const int64_t row_off = (int64_t) tk * ntot;
    const int64_t nq = (int64_t) Hq * HD, nk = (int64_t) Hkv * HD;
    const float x = isq ? __half2float(qkvg[row_off + (int64_t) h * HD + d])
                        : __half2float(qkvg[row_off + nq + (int64_t) hk * HD + d]);
    const float s = gl_block_sum<HD>(x * x, sh);
    const float r = rsqrtf(s / HD + eps);
    float y = (x * r) * (isq ? qn[d] : kn[d]);
    const int p = p0 + tk;
    if (rope) {
        rr[d] = y;
        __syncthreads();
        const int i = d >> 1;
        const float th = (float) p * powf(theta_scale, (float) i);
        float sn, c;
        sincosf(th, &sn, &c);
        const float x0 = rr[2 * i], x1 = rr[2 * i + 1];
        y = (d & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
    }
    if (isq) {
        const int G = Hq / Hkv, g = h / G, j = h % G;
        qh_out[(((int64_t) g * nt + tk) * G + j) * HD + d] = __float2half(y * attn_scale);
        return;
    }
    const size_t row = (size_t) gl_row(p, base, W);
    if constexpr (KQ8) gl_kv_q8_store(y, d, (GlKvQ8Head *) ((uint8_t *) kc + row * k_rb) + hk);
    else ((__half *) ((uint8_t *) kc + row * k_rb))[(int64_t) hk * HD + d] = __float2half(y);
    const __half vh = qkvg[row_off + nq + nk + (int64_t) hk * HD + d];
    if constexpr (VQ8) gl_kv_q8_store(__half2float(vh), d, (GlKvQ8Head *) ((uint8_t *) vc + row * v_rb) + hk);
    else ((__half *) ((uint8_t *) vc + row * v_rb))[(int64_t) hk * HD + d] = vh;
}

// keys a chunk of a token whose key range has R keys: at least 64, at most nchmax chunks (depends on the token's own
// range only, so a forward_n column splits as decode() does: bit-identical)
__host__ __device__ __forceinline__ int gl_ch(int R, int nchmax) {
    int ch = (R + nchmax - 1) / nchmax;
    ch = (ch + 31) & ~31;
    return ch < 64 ? 64 : ch;
}

// split-K attention for decode / forward_n: block (token, chunk, kv head), 256 threads; the G q heads of the kv head
// share every K / V load. F16Q: QK^T in packed fp16 (v_pk_fma_f16) with fp32 reduction & online softmax. V is loaded
// cooperatively into LDS (2 uint4s/thread, zero duplicate loads across head groups).
// TAB (forward_multi): column tk's position, ring wrap and K / V come from cols[tk] / kvt (K, V, p0, base unused).
template <int G, bool F16Q, bool TAB, bool KQ8, bool VQ8>
__global__ void __launch_bounds__(256) k_gl_attn(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V,
        float * __restrict__ part, int p0, int base, int W, int swa, size_t k_rb, size_t v_rb, int Hq, int nchmax, float scale,
        const GlCol * __restrict__ cols, const GlKv * __restrict__ kvt) {
    static_assert(G % 2 == 0 && G <= 16, "G");
    constexpr int GH = G / 2;
    constexpr bool USE_G4 = (G >= 4);
    constexpr int GQ = USE_G4 ? G / 4 : 1;
    constexpr bool USE_F16Q = F16Q && !KQ8;
    __shared__ float qs[USE_F16Q ? 1 : G][USE_F16Q ? 1 : HD];
    __shared__ __half2 qsh[USE_F16Q ? G : 1][USE_F16Q ? HD / 2 : 1];
    alignas(16) __shared__ __half2 vs[32][HD / 2];
    __shared__ float sc[G][32], cr[G], ml[G][2];
    const int kvh = blockIdx.z, ch = blockIdx.y, nch = gridDim.y, tk = blockIdx.x;
    const int t = threadIdx.x, key = t >> 3, part8 = t & 7;
    int p = p0 + tk;
    if constexpr (TAB) {
        const GlCol c = cols[tk];
        const GlKv kv = kvt[c.seq];
        p = c.pos; base = swa > 0 ? c.base : 0; K = kv.k; V = kv.v;
    }
    const int lo = swa > 0 ? max(0, p - swa + 1) : 0, R = p + 1 - lo;
    const int CH = gl_ch(R, nchmax);
    const int k0 = lo + ch * CH, k1 = min(p + 1, k0 + CH);
    const float * qb = q + ((int64_t) tk * Hq + kvh * G) * HD;
    if constexpr (USE_F16Q) {
        for (int i2 = t; i2 < G * (HD / 2); i2 += 256) {
            const int h = i2 / (HD / 2), d2 = i2 % (HD / 2);
            qsh[h][d2] = __floats2half2_rn(qb[h * HD + 2 * d2] * scale, qb[h * HD + 2 * d2 + 1] * scale);
        }
    } else {
        for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qb[i];
    }
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    const int d = t & (HD - 1), hh = t >> 7;
    const int d2 = t & 63, hh4 = t >> 6;
    float acc1[USE_G4 ? 1 : GH];
    float2 acc2[USE_G4 ? GQ : 1];
    if constexpr (USE_G4) {
#pragma unroll
        for (int j = 0; j < GQ; ++j) acc2[j] = make_float2(0.0f, 0.0f);
    } else {
#pragma unroll
        for (int j = 0; j < GH; ++j) acc1[j] = 0.0f;
    }
    __syncthreads();
    for (int pb = k0; pb < k1; pb += 32) {
        const int pk = pb + key;
        const size_t krow = (size_t) gl_row(min(pk, k1 - 1), base, W);
        if constexpr (KQ8) {
            const GlKvQ8Head * kh = (const GlKvQ8Head *) ((const uint8_t *) K + krow * k_rb) + kvh;
            const uint2 w0 = ((const uint2 *) kh->qs)[part8 * 2];
            const uint2 w1 = ((const uint2 *) kh->qs)[part8 * 2 + 1];
            const float ks = __half2float(kh->sc[part8 >> 1]);
            const uint32_t kw4[4] = {w0.x, w0.y, w1.x, w1.y};
            float s[G];
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] = 0.0f;
            const int d0 = part8 * 16;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t u32 = kw4[u];
                const float k0f = (float) (int8_t) (u32 & 0xFFu);
                const float k1f = (float) (int8_t) ((u32 >> 8) & 0xFFu);
                const float k2f = (float) (int8_t) ((u32 >> 16) & 0xFFu);
                const float k3f = (float) (int8_t) (u32 >> 24);
                const int i = d0 + u * 4;
#pragma unroll
                for (int h = 0; h < G; ++h)
                    s[h] += qs[h][i] * k0f + qs[h][i + 1] * k1f + qs[h][i + 2] * k2f + qs[h][i + 3] * k3f;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                s[h] *= ks;
                s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
            }
            if (part8 == 0)
#pragma unroll
                for (int h = 0; h < G; ++h) sc[h][key] = pk < k1 ? s[h] * scale : -INFINITY;
        } else {
            const uint4 * kr = (const uint4 *) ((const uint8_t *) K + krow * k_rb) + (size_t) kvh * (HD / 8);
            uint4 kw[2];
            kw[0] = kr[part8]; kw[1] = kr[part8 + 8];
            if constexpr (USE_F16Q) {
                __half2 s2[G];
#pragma unroll
                for (int h = 0; h < G; ++h) s2[h] = __float2half2_rn(0.0f);
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const __half2 * h2 = (const __half2 *) &kw[u];
#pragma clang loop unroll(disable)
                    for (int e = 0; e < 4; ++e) {
                        const int i2 = 4 * (part8 + 8 * u) + e;
                        const __half2 ke = h2[e];
#pragma unroll
                        for (int h = 0; h < G; ++h) s2[h] = __hfma2(qsh[h][i2], ke, s2[h]);
                    }
                }
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float2 sf = __half22float2(s2[h]);
                    float sh = sf.x + sf.y;
                    sh += __shfl_xor(sh, 1, 64); sh += __shfl_xor(sh, 2, 64); sh += __shfl_xor(sh, 4, 64);
                    if (part8 == 0) sc[h][key] = pk < k1 ? sh : -INFINITY;
                }
            } else {
                float s[G];
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] = 0.0f;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = __half22float2(h2[e]);
                        const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                        for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
                    }
                }
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
                }
                if (part8 == 0)
#pragma unroll
                    for (int h = 0; h < G; ++h) sc[h][key] = pk < k1 ? s[h] * scale : -INFINITY;
            }
        }
        // cooperatively load 32 keys of V while waiting for sc sync
        if constexpr (VQ8) {
            const int kk = t >> 3, c8 = t & 7;
            const GlKvQ8Head * vh = (const GlKvQ8Head *) ((const uint8_t *) V + (size_t) gl_row(min(pb + kk, k1 - 1), base, W) * v_rb) + kvh;
            const uint2 vw0 = ((const uint2 *) vh->qs)[c8 * 2];
            const uint2 vw1 = ((const uint2 *) vh->qs)[c8 * 2 + 1];
            const float vsc = __half2float(vh->sc[c8 >> 1]);
            __syncthreads();
            const uint32_t vw4[4] = {vw0.x, vw0.y, vw1.x, vw1.y};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t u32 = vw4[u];
                const float f0 = (float) (int8_t) (u32 & 0xFFu) * vsc;
                const float f1 = (float) (int8_t) ((u32 >> 8) & 0xFFu) * vsc;
                const float f2 = (float) (int8_t) ((u32 >> 16) & 0xFFu) * vsc;
                const float f3 = (float) (int8_t) (u32 >> 24) * vsc;
                vs[kk][c8 * 8 + 2 * u]     = __floats2half2_rn(f0, f1);
                vs[kk][c8 * 8 + 2 * u + 1] = __floats2half2_rn(f2, f3);
            }
        } else {
            uint4 vq[2];
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int kk = (t >> 4) + 16 * it, c4 = t & 15;
                vq[it] = ((const uint4 *) ((const uint8_t *) V + (size_t) gl_row(min(pb + kk, k1 - 1), base, W) * v_rb) + (size_t) kvh * (HD / 8))[c4];
            }
            __syncthreads();
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int kk = (t >> 4) + 16 * it, c4 = t & 15;
                ((uint4 *) vs[kk])[c4] = vq[it];
            }
        }
        for (int hb = 0; hb < G; hb += 8) {
            const int h = hb + (t >> 5), kk = t & 31;
            if (h < G) {
                const float x = sc[h][kk];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[h][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[h][kk] = e;
                if (kk == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
            }
        }
        __syncthreads();
        if constexpr (USE_G4) {
#pragma unroll
            for (int j = 0; j < GQ; ++j) { const float c = cr[hh4 * GQ + j]; acc2[j].x *= c; acc2[j].y *= c; }
#pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                const float2 vf = __half22float2(vs[kk][d2]);
#pragma unroll
                for (int j = 0; j < GQ; ++j) {
                    const float w = sc[hh4 * GQ + j][kk];
                    acc2[j].x += w * vf.x; acc2[j].y += w * vf.y;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < GH; ++j) acc1[j] *= cr[hh * GH + j];
            const __half * vsh = (const __half *) vs;
#pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                const float vv = __half2float(vsh[kk * HD + d]);
#pragma unroll
                for (int j = 0; j < GH; ++j) acc1[j] += sc[hh * GH + j][kk] * vv;
            }
        }
        __syncthreads();
    }
    const int64_t row0 = (int64_t) tk * Hq + kvh * G;
    if constexpr (USE_G4) {
#pragma unroll
        for (int j = 0; j < GQ; ++j) ((float2 *) (part + ((row0 + hh4 * GQ + j) * nch + ch) * HD))[d2] = acc2[j];
    } else {
#pragma unroll
        for (int j = 0; j < GH; ++j) part[((row0 + hh * GH + j) * nch + ch) * HD + d] = acc1[j];
    }
    float * pm = part + (int64_t) gridDim.x * Hq * nch * HD;
    if (t < G) { pm[((row0 + t) * nch + ch) * 2] = ml[t][0]; pm[((row0 + t) * nch + ch) * 2 + 1] = ml[t][1]; }
}

// merge the chunks of (q head, token) in chunk order, times sigmoid(gate): ao [token][head][d]; aq (optional): its q8_1.
// A chunk's weight is the same for every d: one thread works it out, LDS shares it. The parts are loaded 8 chunks at a time.
__global__ void __launch_bounds__(HD) k_gl_comb(const float * __restrict__ part, const float * __restrict__ gate, float * __restrict__ ao,
        int nch, int Hq, int nt, gl_q8_1 * __restrict__ aq, GlRecOut rec) {
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const int64_t row = (int64_t) tk * Hq + h;
    const float2 * pm = (const float2 *) (part + (int64_t) nt * Hq * nch * HD) + row * nch;
    __shared__ float2 cw[HD];   // a chunk's (weight, sum); weight -1: no keys
    __shared__ float mx[HD / 64];
    float M = -INFINITY;
    for (int c = d; c < nch; c += HD) M = fmaxf(M, pm[c].x);
#pragma unroll
    for (int k = 32; k > 0; k >>= 1) M = fmaxf(M, __shfl_xor(M, k, 64));
    if (d % 64 == 0) mx[d / 64] = M;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < HD / 64; ++w) M = fmaxf(M, mx[w]);
    float L = 0.0f, o = 0.0f;
    const float * pr = part + row * nch * HD + d;
    for (int c0 = 0; c0 < nch; c0 += HD) {
        __syncthreads();
        if (c0 + d < nch) {
            const float2 e = pm[c0 + d];
            cw[d] = e.x == -INFINITY ? make_float2(-1.0f, 0.0f) : make_float2(expf(e.x - M), e.y);
        }
        __syncthreads();
        const int ce = min(HD, nch - c0);
        const auto add = [&](int c, float x) {
            const float2 e = cw[c];
            if (e.x >= 0.0f) { L += e.y * e.x; o += x * e.x; }
        };
        int c = 0;
        for (; c + 8 <= ce; c += 8) {
            float x[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) x[j] = pr[(int64_t) (c0 + c + j) * HD];
#pragma unroll
            for (int j = 0; j < 8; ++j) add(c + j, x[j]);
        }
        for (; c < ce; ++c) add(c, pr[(int64_t) (c0 + c) * HD]);
    }
    const float g = gate[row * HD + d];
    const float v = (o / L) * (1.0f / (1.0f + expf(-g)));
    ao[row * HD + d] = v;
    if (aq) gl_q8_store(v, row * HD + d, aq, rec, (int64_t) (h * (HD / 32) + d / 32) * rec.ntl + tk);
}

// ---- split-K attention of decode / forward_n, v2 (G9_GL_ATTN_V2, G = 16 q heads a kv head) ----
// One load of a K / V tile serves the 16 q heads of MR tokens (k_gl_attn: of one token, a column at a time).
//
// verify == decode, bit for bit: what a token computes depends on its own position only.
//  - Chunks and key tiles sit at absolute positions: chunk j of a token is keys [j * CH, (j + 1) * CH), CH = gl_ch2(the token's own
//    key range), a multiple of the BK-key tile, cut to the token's range by masking.
//  - A row (token, head) is worked the same way whatever MR is (MR is only the rows a lane holds): dot products along d in fp16, 32
//    dims at a time into fp32; the tile's exps in one fixed tree; PV along the keys in fp16, a tile at a time into fp32.
//  - A tile that holds none of a token's keys (its neighbours' only) leaves the token's sums as they are: corr 1, weight 0.
//  - Tokens of one block whose CH differ (a verify across a step of gl_ch2) are done in two sweeps, one a CH.
// Which grid row (blockIdx.y) a chunk is in does not matter: k_gl_comb adds the chunks that have keys, in order.
// So a block of forward_multi (k_gl_attn_v2_t: neighbouring columns of one sequence) gives each column its decode() bits as well.
__host__ __device__ __forceinline__ int gl_ch2(int R, int cap) { return ((R + cap - 1) / cap + 63) & ~63; }
__host__ __device__ __forceinline__ int gl_lo(int p, int swa) { return swa > 0 && p >= swa ? p - swa + 1 : 0; }
// chunks a token's keys are cut in at most. A window that slides over absolute chunks touches one more, a pass's later columns another
__host__ __device__ __forceinline__ int gl_cap2(int nchmax, int swa) { return swa > 0 ? nchmax - 2 : nchmax; }
// tokens a block for n columns of one sequence: 4, or 3 where that takes no more blocks (3, 5, 6, 9 columns)
__host__ __forceinline__ int gl_v2_mr(int n) { return n < 3 ? n : n == 3 || n == 5 || n == 6 || n == 9 ? 3 : 4; }

// packed fp16 c + a.lo * b (lo) and c + a.hi * b (hi): one half of a against both halves of b
static __device__ __forceinline__ uint32_t gl_fa_fma_lo(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_fma_f16 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,1]" : "+v"(c) : "v"(a), "v"(b));
#else
    (void) a; (void) b;
#endif
    return c;
}
static __device__ __forceinline__ uint32_t gl_fa_fma_hi(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_fma_f16 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[1,1,1]" : "+v"(c) : "v"(a), "v"(b));
#else
    (void) a; (void) b;
#endif
    return c;
}
// acc + (fp16 low / high half of h) * w, one rounding (v_fma_mix_f32 on gfx906)
static __device__ __forceinline__ float gl_mix_lo(uint32_t h, float w, float acc) { return fmaf(__half22float2(__builtin_bit_cast(__half2, h)).x, w, acc); }
static __device__ __forceinline__ float gl_mix_hi(uint32_t h, float w, float acc) { return fmaf(__half22float2(__builtin_bit_cast(__half2, h)).y, w, acc); }

// block (MR tokens, chunk, kv head), 256 threads: lane (a, h) = (tid % 16, tid / 16) has q head h of each token; in QK it takes
// keys 4a .. 4a + 3 of the tile, in PV dims 8a .. 8a + 7. Writes k_gl_attn's part_ layout. LDS 6 MR + 4 KB.
// The block's tokens are the pass's columns t0 .. t1 (at most MR, of one sequence); column t is at position p0 + t. Grid row 0 has the
// chunk with key lo0.
template <int MR>
static __device__ __forceinline__ void gl_attn_v2_body(const float * __restrict__ q, const __half * __restrict__ K, const __half * __restrict__ V,
        float * __restrict__ part, int t0, int t1, int p0, int lo0, int base, int W, int swa, int64_t kvrow, int Hq, int nt, int nch, int cap, float scale) {
    constexpr int G = 16, BK = 64;
    constexpr int UK = 8, UV = 4;   // iterations of the QK / PV loops unrolled together: 16 / 8 have more loads in flight than 128 VGPRs hold (spills)
    typedef uint32_t rowv __attribute__((ext_vector_type(MR)));
    alignas(16) __shared__ uint32_t qs[HD / 2][G][MR];   // q * scale, dims (2i, 2i + 1)
    alignas(16) __shared__ uint32_t ps[BK / 2][G][MR];   // the tile's exps, keys (2i, 2i + 1)
    __shared__ uint4 kv[256];                            // K [32 dims][64 keys], then V [16 keys][128 dims]
    const int tid = threadIdx.x, a = tid & 15, h = tid >> 4;
    const int c = blockIdx.y, kvh = blockIdx.z;
    const int kb = gl_lo(p0 + t0, swa), ke = p0 + t1 + 1;   // the keys of all its tokens
    const auto ch_of = [&](int tk) { return gl_ch2(p0 + tk + 1 - gl_lo(p0 + tk, swa), cap); };
    const int chs[2] = {ch_of(t0), ch_of(t1)};
    const int nsw = chs[0] == chs[1] ? 1 : 2;
    int sa[2], sb[2];                                    // the sweeps' keys, from a tile's start
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int s = (lo0 / chs[u] + c) * chs[u];
        sa[u] = max(s, kb & ~(BK - 1));
        sb[u] = min(s + chs[u], ke);
    }
    const int64_t row0 = (int64_t) t0 * Hq + kvh * G + h;   // of token t0; the next token's: + Hq
    float2 * pm = (float2 *) (part + (int64_t) nt * Hq * nch * HD);
    if (sa[0] >= sb[0] && (nsw == 1 || sa[1] >= sb[1])) {   // no keys: the grid is as long as the pass's longest column
        if (a == 0)
            for (int m = 0; m <= t1 - t0; ++m) pm[(row0 + m * Hq) * nch + c] = make_float2(-INFINITY, 0.0f);
        return;
    }
#pragma unroll
    for (int m = 0; m < MR; ++m)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int i4 = tid + 256 * u, hq = i4 >> 5, d2 = 2 * (i4 & 31);
            const bool on = t0 + m <= t1;
            const float4 v = on ? ((const float4 *) (q + ((int64_t) (t0 + m) * Hq + kvh * G) * HD))[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qs[d2][hq][m]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x * scale, v.y * scale));
            qs[d2 + 1][hq][m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.z * scale, v.w * scale));
        }

    constexpr float LOG2E = 1.4426950408889634f, NONE = -3e30f, ISNONE = -1e29f;
    const __half * Kh = K + (int64_t) kvh * HD, * Vh = V + (int64_t) kvh * HD;
    // zeros outside the block's keys: those rows may never have been written (a weight of 0 does not hide a NaN)
    const auto fetch_k = [&](int k0, int d0) -> uint4 {      // key tid / 4 of the tile, dims d0 + 8 (tid % 4) ..
        const int k = k0 + (tid >> 2);
        return k >= kb && k < ke ? *(const uint4 *) (Kh + (int64_t) gl_row(k, base, W) * kvrow + d0 + (tid & 3) * 8) : make_uint4(0, 0, 0, 0);
    };
    const auto fetch_v = [&](int k0) -> uint4 {              // key k0 + tid / 16, dims 8 (tid % 16) ..
        const int k = k0 + (tid >> 4);
        return k >= kb && k < ke ? ((const uint4 *) (Vh + (int64_t) gl_row(k, base, W) * kvrow))[a] : make_uint4(0, 0, 0, 0);
    };
    float O[MR][8], mx[MR], l[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        mx[m] = NONE; l[m] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) O[m][d] = 0.0f;
    }
    __syncthreads();

#pragma clang loop unroll(disable)
    for (int u = 0; u < nsw; ++u) {
        const int ch = chs[u], k1 = sb[u];
        if (sa[u] >= k1) continue;
        uint4 cur = fetch_k(sa[u], 0);   // the next LDS fill, always loaded while the one before it is worked on
#pragma clang loop unroll(disable)
        for (int k0 = sa[u]; k0 < k1; k0 += BK) {
            // ---- s = K q
            float s[MR][4];
#pragma unroll
            for (int m = 0; m < MR; ++m) s[m][0] = s[m][1] = s[m][2] = s[m][3] = 0.0f;
#pragma clang loop unroll(disable)
            for (int d0 = 0; d0 < HD; d0 += 32) {
                {
                    uint16_t * ks = (uint16_t *) kv + (tid & 3) * 8 * BK + (tid >> 2);
                    const uint32_t w[4] = {cur.x, cur.y, cur.z, cur.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) { ks[2 * i * BK] = (uint16_t) w[i]; ks[(2 * i + 1) * BK] = (uint16_t) (w[i] >> 16); }
                }
                __syncthreads();
                cur = d0 + 32 < HD ? fetch_k(k0, d0 + 32) : fetch_v(k0);
                const uint2 * ks2 = (const uint2 *) kv;
                uint32_t acc[2][MR] = {};
#pragma clang loop unroll(disable)
                for (int i0 = 0; i0 < 16; i0 += UK) {
#pragma unroll
                    for (int i = i0; i < i0 + UK; ++i) {
                        const uint2 e = ks2[2 * i * 16 + a], o = ks2[(2 * i + 1) * 16 + a];
                        const rowv qv = *(const rowv *) qs[(d0 >> 1) + i][h];
#pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            acc[0][m] = gl_fa_fma_hi(o.x, qv[m], gl_fa_fma_lo(e.x, qv[m], acc[0][m]));
                            acc[1][m] = gl_fa_fma_hi(o.y, qv[m], gl_fa_fma_lo(e.y, qv[m], acc[1][m]));
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MR; ++m) {
                    s[m][0] = gl_mix_lo(acc[0][m], 1.0f, s[m][0]); s[m][1] = gl_mix_hi(acc[0][m], 1.0f, s[m][1]);
                    s[m][2] = gl_mix_lo(acc[1][m], 1.0f, s[m][2]); s[m][3] = gl_mix_hi(acc[1][m], 1.0f, s[m][3]);
                }
                __syncthreads();
            }
            // ---- online softmax. The tile's exps are relative to its own maximum: fp16 keeps their 11 bits however far the tile is
            // below the chunk's maximum (a long context's tail)
            const bool all = nsw == 1 && t1 - t0 == MR - 1 && k0 >= gl_lo(p0 + t1, swa) && k0 + BK <= p0 + t0 + 1;   // nothing to mask
            float wt[MR];
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (!all) {
                    const int p = p0 + t0 + m, lo = gl_lo(p, swa);
                    const bool on = t0 + m <= t1 && ch_of(t0 + m) == ch;
#pragma unroll
                    for (int i = 0; i < 4; ++i) { const int k = k0 + 4 * a + i; if (!on || k < lo || k > p) s[m][i] = NONE; }
                }
                float mt = fmaxf(fmaxf(s[m][0], s[m][1]), fmaxf(s[m][2], s[m][3]));
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 16));
                const bool none = mt < ISNONE;
                const float mo = mx[m], mn = fmaxf(mo, mt), m0 = none ? 0.0f : mt;
                const float corr = mo < ISNONE ? 0.0f : exp2f((mo - mn) * LOG2E);
                wt[m] = none ? 0.0f : exp2f((mt - mn) * LOG2E);
                const float e0 = exp2f((s[m][0] - m0) * LOG2E), e1 = exp2f((s[m][1] - m0) * LOG2E);
                const float e2 = exp2f((s[m][2] - m0) * LOG2E), e3 = exp2f((s[m][3] - m0) * LOG2E);
                float ls = (e0 + e1) + (e2 + e3);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
                l[m] = l[m] * corr + ls * wt[m];
                mx[m] = mn;
#pragma unroll
                for (int d = 0; d < 8; ++d) O[m][d] *= corr;
                ps[2 * a][h][m]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(e0, e1));
                ps[2 * a + 1][h][m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e2, e3));
            }
            // ---- o += p V
            uint32_t acc[4][MR] = {};
#pragma clang loop unroll(disable)
            for (int ks0 = 0; ks0 < BK; ks0 += 16) {
                kv[tid] = cur;
                __syncthreads();
                if (ks0 + 16 < BK) cur = fetch_v(k0 + ks0 + 16);
                else if (k0 + BK < k1) cur = fetch_k(k0 + BK, 0);
#pragma clang loop unroll(disable)
                for (int i0 = 0; i0 < 8; i0 += UV) {
#pragma unroll
                    for (int i = i0; i < i0 + UV; ++i) {
                        const uint4 e = kv[2 * i * 16 + a], o = kv[(2 * i + 1) * 16 + a];
                        const rowv pv = *(const rowv *) ps[(ks0 >> 1) + i][h];
                        const uint32_t ea[4] = {e.x, e.y, e.z, e.w}, oa[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
                        for (int n = 0; n < 4; ++n)
#pragma unroll
                            for (int m = 0; m < MR; ++m) acc[n][m] = gl_fa_fma_hi(oa[n], pv[m], gl_fa_fma_lo(ea[n], pv[m], acc[n][m]));
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int m = 0; m < MR; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    O[m][2 * n]     = gl_mix_lo(acc[n][m], wt[m], O[m][2 * n]);
                    O[m][2 * n + 1] = gl_mix_hi(acc[n][m], wt[m], O[m][2 * n + 1]);
                }
        }
    }
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if (t0 + m > t1) continue;
        const int64_t r = (row0 + m * Hq) * nch + c;
        const bool none = mx[m] < ISNONE;
        if (a == 0) pm[r] = make_float2(none ? -INFINITY : mx[m], l[m]);
        if (none) continue;   // no keys of this token: k_gl_comb does not read its part
        float4 * pr = (float4 *) (part + r * HD) + 2 * a;
        pr[0] = make_float4(O[m][0], O[m][1], O[m][2], O[m][3]);
        pr[1] = make_float4(O[m][4], O[m][5], O[m][6], O[m][7]);
    }
}

template <int MR>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_attn_v2(const float * __restrict__ q, const __half * __restrict__ K, const __half * __restrict__ V, float * __restrict__ part,
        int p0, int base, int W, int swa, int64_t kvrow, int Hq, int nt, int nch, int cap, float scale) {
    const int t0 = blockIdx.x * MR;
    gl_attn_v2_body<MR>(q, K, V, part, t0, min(nt, t0 + MR) - 1, p0, gl_lo(p0, swa), base, W, swa, kvrow, Hq, nt, nch, cap, scale);
}

// forward_multi's: block x has the columns first | last << 8 = cols[x].pad (up to MR neighbours of one sequence, set by pass_multi).
// They use that sequence's K and V, and the block's grid rows count from its own first column.
template <int MR>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_attn_v2_t(const float * __restrict__ q, float * __restrict__ part, const GlCol * __restrict__ cols, const GlKv * __restrict__ kvt,
        int W, int swa, int64_t kvrow, int Hq, int nt, int nch, int cap, float scale) {
    const int span = cols[blockIdx.x].pad, t0 = span & 255;
    const GlCol c = cols[t0];
    const GlKv kv = kvt[c.seq];
    gl_attn_v2_body<MR>(q, (const __half *) kv.k, (const __half *) kv.v, part, t0, span >> 8, c.pos - t0, gl_lo(c.pos, swa), swa > 0 ? c.base : 0, W, swa, kvrow, Hq, nt, nch, cap, scale);
}

#include "k_gl_attn_pf2.inc"
// ---- prefill attention (K-tiled online softmax + rocBLAS fp16/fp32) ----
__global__ void k_gl_q2h_scale(const float * __restrict__ q, __half * __restrict__ qh, int t0, int rows, int G, int g, int Hq, float scale) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = t0 + r / G, j = r % G;
    qh[i] = __float2half(q[((int64_t) tk * Hq + g * G + j) * HD + d] * scale);
}

__global__ void k_gl_ml_init(float2 * __restrict__ ml, int rows) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < rows) ml[i] = make_float2(-INFINITY, 0.0f);
}

// single-pass register-held online softmax for a key tile [k0, k0 + nk), nk <= 2048 (8 elements/thread).
// F16S: S is fp16 (fp16 rocBLAS compute); SINGLE: only 1 tile covers all keys (no ml / tile_w traffic).
template <bool F16S, bool SINGLE>
__global__ void __launch_bounds__(256) k_gl_softmax_tile(const void * __restrict__ Sv, __half * __restrict__ P,
        float2 * __restrict__ ml, float2 * __restrict__ tile_w, int nk, int k0, int p0, int r_lo, int G, int swa) {
    __shared__ float red[4];
    const int r = blockIdx.x, t = threadIdx.x;
    const int r_abs = r_lo + r, tk = r_abs / G, p = p0 + tk;
    const int lo = swa > 0 ? max(0, p - swa + 1) : 0;
    const int a = max(0, lo - k0), b = min(nk, p - k0 + 1);
    __half * pr = P + (int64_t) r * nk;
    if (a >= b) {
        for (int k = t; k < nk; k += 256) pr[k] = __float2half(0.0f);
        if constexpr (!SINGLE) if (t == 0) tile_w[r] = make_float2(1.0f, 0.0f);
        return;
    }
    const __half * sh = F16S ? (const __half *) Sv + (int64_t) r * nk : nullptr;
    const float * sf = F16S ? nullptr : (const float *) Sv + (int64_t) r * nk;
    float sv[8];
    float mt = -INFINITY;
    int nj = 0;
    for (int k = t; k < nk; k += 256, ++nj) {
        const float x = (k >= a && k < b) ? (F16S ? __half2float(sh[k]) : sf[k]) : -INFINITY;
        sv[nj] = x;
        mt = fmaxf(mt, x);
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 64));
    if ((t & 63) == 0) red[t >> 6] = mt;
    __syncthreads();
    mt = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();

    float mo = -INFINITY, lo_v = 0.0f, mn = mt;
    if constexpr (!SINGLE) {
        const float2 prev = ml[r_abs];
        mo = prev.x; lo_v = prev.y;
        mn = fmaxf(mo, mt);
    }
    float ev[8];
    float sum = 0.0f;
    for (int j = 0, k = t; j < nj; ++j, k += 256) {
        const float e = (k >= a && k < b) ? expf(sv[j] - mn) : 0.0f;
        ev[j] = e;
        sum += e;
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if ((t & 63) == 0) red[t >> 6] = sum;
    __syncthreads();
    const float sum_tile = red[0] + red[1] + red[2] + red[3];
    const float inv = sum_tile > 0.0f ? 1.0f / sum_tile : 0.0f;
    for (int j = 0, k = t; j < nj; ++j, k += 256) pr[k] = __float2half(ev[j] * inv);
    if constexpr (!SINGLE) {
        if (t == 0) {
            const float corr = (mo == -INFINITY) ? 0.0f : expf(mo - mn);
            const float l_old_s = lo_v * corr;
            const float l_new = l_old_s + sum_tile;
            const float alpha = l_new > 0.0f ? l_old_s / l_new : 0.0f;
            const float beta  = l_new > 0.0f ? sum_tile / l_new : 0.0f;
            ml[r_abs] = make_float2(mn, l_new);
            tile_w[r] = make_float2(alpha, beta);
        }
    }
}

// k_gl_softmax_tile for scores with the rows side by side, S [key][row] (stride ld, even), in place: the PV GEMM's own
// layout, so there is no transpose. A lane holds two rows (one token's: G is even), a wave 128 rows of a segment of the
// keys, a block the 8 segments. Pass 1: maximum and sum of each segment, rescaled when the maximum grows; then the block's.
// Pass 2: p = 2^(s log2 e + c), c = -(max log2 e + log2 sum), so the division is part of the exponent.
static __device__ __forceinline__ float gl_exp2(float x) { return __builtin_amdgcn_exp2f(x); }   // v_exp_f32 alone; tiny results are 0
template <bool SINGLE>
__global__ void __launch_bounds__(512) k_gl_softmax_t(uint32_t * __restrict__ S, float2 * __restrict__ ml, float2 * __restrict__ tile_w,
        int nk, int nrows, int ld, int k0, int p0, int r_lo, int G, int swa) {
    constexpr int NW = 8, NB = 8;
    constexpr float L2E = 1.44269504088896340736f;
    __shared__ float2 red[NW][128];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int rb = blockIdx.x * 128, r = min(rb + 2 * lane, nrows - 2);
    const bool act = rb + 2 * lane < nrows;
    const auto lo = [&](int row) { const int p = p0 + (r_lo + row) / G; return swa > 0 ? max(0, p - swa + 1 - k0) : 0; };
    const auto hi = [&](int row) { return min(nk, p0 + (r_lo + row) / G - k0 + 1); };
    const int a = lo(r), b = hi(r);                                        // this lane's keys
    const int af = lo(min(rb + 127, nrows - 1)), bf = hi(rb);              // the keys every lane has (both grow with the row)
    const int seg = (nk + NW * NB - 1) / (NW * NB) * NB, kb = wave * seg, ke = min(nk, kb + seg);
    uint32_t * col = S + r / 2;
    const int ldw = ld / 2;
    const auto h2 = [](uint32_t v, float (&x)[2]) {
        __half_raw u, w; u.x = (uint16_t) v; w.x = (uint16_t) (v >> 16);
        x[0] = __half2float(__half(u)); x[1] = __half2float(__half(w));
    };
    float m[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    const auto pass1 = [&](int k, auto nb, bool all) {
        constexpr int B = decltype(nb)::value;
        uint32_t v[B];
#pragma unroll
        for (int j = 0; j < B; ++j) v[j] = col[(int64_t) (k + j) * ldw];
        float x[B][2], mn[2] = {m[0], m[1]};
#pragma unroll
        for (int j = 0; j < B; ++j) {
            h2(v[j], x[j]);
            if (!all && !(k + j >= a && k + j < b)) x[j][0] = x[j][1] = -INFINITY;
            mn[0] = fmaxf(mn[0], x[j][0]); mn[1] = fmaxf(mn[1], x[j][1]);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float mz = mn[h] == -INFINITY ? 0.0f : mn[h];   // no key yet: every term is 2^-inf = 0
            float t = sum[h] * gl_exp2((m[h] - mz) * L2E);
#pragma unroll
            for (int j = 0; j < B; ++j) t += gl_exp2((x[j][h] - mz) * L2E);
            sum[h] = t; m[h] = mn[h];
        }
    };
    int k = kb;
    for (; k + NB <= ke; k += NB) {
        if (k >= af && k + NB <= bf) pass1(k, std::integral_constant<int, NB>(), true);
        else pass1(k, std::integral_constant<int, NB>(), false);
    }
    for (; k < ke; ++k) pass1(k, std::integral_constant<int, 1>(), false);
#pragma unroll
    for (int h = 0; h < 2; ++h) red[wave][2 * lane + h] = make_float2(m[h], sum[h]);
    __syncthreads();
    float c[2], st[2], mt[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float2 e[NW];
        float t = -INFINITY, u = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) { e[w] = red[w][2 * lane + h]; t = fmaxf(t, e[w].x); }
        const float tz = t == -INFINITY ? 0.0f : t;
#pragma unroll
        for (int w = 0; w < NW; ++w) u += e[w].y * gl_exp2((e[w].x - tz) * L2E);
        mt[h] = t; st[h] = u;
        c[h] = u > 0.0f ? -(tz * L2E + log2f(u)) : 0.0f;   // no key: the scores are -inf, so p = 0
    }
    if constexpr (!SINGLE) {
        if (wave == 0 && act) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (st[h] <= 0.0f) { tile_w[r + h] = make_float2(1.0f, 0.0f); continue; }
                const float2 prev = ml[r_lo + r + h];
                const float mn = fmaxf(prev.x, mt[h]);
                const float l_old = prev.x == -INFINITY ? 0.0f : prev.y * expf(prev.x - mn), l_tile = st[h] * expf(mt[h] - mn), l_new = l_old + l_tile;
                ml[r_lo + r + h] = make_float2(mn, l_new);
                tile_w[r + h] = make_float2(l_new > 0.0f ? l_old / l_new : 0.0f, l_new > 0.0f ? l_tile / l_new : 0.0f);
            }
        }
    }
    if (!act) return;
    const auto pass2 = [&](int k, auto nb, bool all) {
        constexpr int B = decltype(nb)::value;
        uint32_t v[B];
#pragma unroll
        for (int j = 0; j < B; ++j) v[j] = col[(int64_t) (k + j) * ldw];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            float x[2];
            h2(v[j], x);
            const bool in = all || (k + j >= a && k + j < b);
            const __half p0h = __float2half(in ? gl_exp2(x[0] * L2E + c[0]) : 0.0f), p1h = __float2half(in ? gl_exp2(x[1] * L2E + c[1]) : 0.0f);
            v[j] = (uint32_t) *(const uint16_t *) &p0h | (uint32_t) *(const uint16_t *) &p1h << 16;
        }
#pragma unroll
        for (int j = 0; j < B; ++j) col[(int64_t) (k + j) * ldw] = v[j];
    };
    for (k = kb; k + NB <= ke; k += NB) {
        if (k >= af && k + NB <= bf) pass2(k, std::integral_constant<int, NB>(), true);
        else pass2(k, std::integral_constant<int, NB>(), false);
    }
    for (; k < ke; ++k) pass2(k, std::integral_constant<int, 1>(), false);
}

template <bool F16O>
__global__ void __launch_bounds__(HD) k_gl_acc_tile(const void * __restrict__ Ov, const float2 * __restrict__ tile_w,
        float * __restrict__ ao_acc, int r_lo) {
    const int r = blockIdx.x, d = threadIdx.x, r_abs = r_lo + r;
    const float2 ab = tile_w[r];
    const float ot = F16O ? __half2float(((const __half *) Ov)[(int64_t) r * HD + d])
                          : ((const float *) Ov)[(int64_t) r * HD + d];
    float * dst = ao_acc + (int64_t) r_abs * HD + d;
    if (ab.x == 0.0f) *dst = ab.y * ot;
    else *dst = (*dst) * ab.x + ab.y * ot;
}

template <bool F16O>
__global__ void k_gl_gate(const void * __restrict__ Ov, const float * __restrict__ gate, float * __restrict__ ao,
        int rows, int G, int g, int Hq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = r / G, j = r % G;
    const int64_t o = ((int64_t) tk * Hq + g * G + j) * HD + d;
    const float ov = F16O ? __half2float(((const __half *) Ov)[i]) : ((const float *) Ov)[i];
    ao[o] = ov * (1.0f / (1.0f + expf(-gate[o])));
}

// fused fp16 prefill gate: reads gate from concatenated fp16 qkvg (stride fg_stride, offset gate_off), writes fp16 ao_h
template <bool F16O>
__global__ void k_gl_gate_h(const void * __restrict__ Ov, const __half * __restrict__ fg, int64_t fg_stride, int64_t gate_off,
        __half * __restrict__ ao_h, int rows, int G, int g, int Hq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = r / G, j = r % G;
    const int64_t h_off = (int64_t) (g * G + j) * HD + d;
    const float gv = __half2float(fg[(int64_t) tk * fg_stride + gate_off + h_off]);
    const float ov = F16O ? __half2float(((const __half *) Ov)[i]) : ((const float *) Ov)[i];
    ao_h[(int64_t) tk * Hq * HD + h_off] = __float2half(ov * (1.0f / (1.0f + expf(-gv))));
}

// fused prefill fp16 SwiGLU: reads concatenated fp16 [gate | up] ([nt][2 * F]), writes fp16 [nt][F]
__global__ void __launch_bounds__(256) k_gl_silu_mul_h(const __half * __restrict__ gu, __half * __restrict__ y, int F) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= F) return;
    const int tk = blockIdx.y;
    const float g = __half2float(gu[(int64_t) tk * 2 * F + j]);
    const float u = __half2float(gu[(int64_t) tk * 2 * F + F + j]);
    y[(int64_t) tk * F + j] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void k_gl_silu_mul(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}
// the fused GLU's epilogue (mv_row.inc GATE: a *= g / (1 + __expf(-g))): forward_n's separate gate / up, when decode fuses them
__global__ void k_gl_silu_mul_glu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); y[i] = a; }
}

// the two above with the q8_1 of the product as the output instead (n % 32 == 0; blocks of 256: whole 32-groups)
template <bool GLU>
__global__ void k_gl_silu_q8(const float * __restrict__ g, const float * __restrict__ u, gl_q8_1 * __restrict__ yq, int n, GlRecOut rec, int F) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a;
    if (GLU) { a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); }
    else a = (g[i] / (1.0f + expf(-g[i]))) * u[i];
    gl_q8_store(a, i, yq, rec, (int64_t) (i % F / 32) * rec.ntl + i / F);
}

// logits * logit_scale, then cap * tanh(. / cap) (ggml_scale, ggml_scale, ggml_tanh, ggml_scale)
__global__ void k_gl_softcap(float * __restrict__ x, int64_t n, float ls, float cap) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * ls;
    if (cap > 0.0f) { v = v * (1.0f / cap); v = tanhf(v); v = v * cap; }
    x[i] = v;
}

// the largest value of each row (lowest id among equal ones); v_off adds the rank's vocab offset, out_val optional
__global__ void __launch_bounds__(1024) k_gl_argmax(const float * __restrict__ x, int64_t V, int v_off, int * __restrict__ out,
        float * __restrict__ out_val) {
    __shared__ float bv[16];
    __shared__ int bi[16];
    const float * r = x + (int64_t) blockIdx.x * V;
    float m = -INFINITY;
    int id = INT_MAX;
    for (int64_t i = threadIdx.x; i < V; i += 1024) { const float v = r[i]; if (v > m) { m = v; id = (int) i + v_off; } }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float m2 = __shfl_xor(m, o, 64);
        const int i2 = __shfl_xor(id, o, 64);
        if (m2 > m || (m2 == m && i2 < id)) { m = m2; id = i2; }
    }
    if ((threadIdx.x & 63) == 0) { bv[threadIdx.x / 64] = m; bi[threadIdx.x / 64] = id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 16; ++w) if (bv[w] > m || (bv[w] == m && bi[w] < id)) { m = bv[w]; id = bi[w]; }
        out[blockIdx.x] = id;
        if (out_val) out_val[blockIdx.x] = m;
    }
}

// batched two-pass GPU top-K (K <= 64, ties: lower id, NaN ignored): grid (nb, nrows), 1024 threads x P values
template <int P>
__global__ void __launch_bounds__(1024) k_gl_topk(const float * __restrict__ x, const int * __restrict__ xi,
        int64_t xstride, int n, int v_off, int K, float * __restrict__ ov, int * __restrict__ oi, int64_t ostride) {
    __shared__ float rv[16]; __shared__ int ri[16]; __shared__ int win;
    const int t = threadIdx.x, row = blockIdx.y, base = blockIdx.x * 1024 * P;
    const float * xr = x + (int64_t) row * xstride;
    const int * xir = xi ? xi + (int64_t) row * xstride : nullptr;
    float * ovr = ov + (int64_t) row * ostride + (int64_t) blockIdx.x * K;
    int * oir = oi + (int64_t) row * ostride + (int64_t) blockIdx.x * K;
    float v[P]; int id[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = base + p * 1024 + t;
        const float xv = i < n ? xr[i] : -INFINITY;
        v[p] = (xv == xv) ? xv : -INFINITY;
        id[p] = i < n ? (xir ? xir[i] : i + v_off) : 0x7fffffff;
    }
    for (int k = 0; k < K; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int p = 1; p < P; ++p) if (v[p] > bv || (v[p] == bv && id[p] < bi)) { bv = v[p]; bi = id[p]; }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        if ((t & 63) == 0) { rv[t >> 6] = bv; ri[t >> 6] = bi; }
        __syncthreads();
        if (t < 64) {
            bv = t < 16 ? rv[t] : -INFINITY; bi = t < 16 ? ri[t] : 0x7fffffff;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
                if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
            }
            if (t == 0) { ovr[k] = bv; oir[k] = bi; win = bi; }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}

// k_gl_w4 (Q4_K matvecs of 1 .. 16 columns, the weights read once) is in gl_w4.{h,hip}, shared with dflash2.hip

int env_int(const char * n, int d) { const char * v = getenv(n); return v && *v ? atoi(v) : d; }

} // namespace

#include "tsplit.inc"
#include "pipeline.inc"

// ------------------------------------------------------------------ construction

Glimmer::Glimmer(const GGUFFile & f, const GlimmerConfig & c, const GlimmerOptions & o) : Glimmer(f, c, o, nullptr) {}

Glimmer::Glimmer(const GGUFFile & f, const GlimmerConfig & c0, const GlimmerOptions & o, const RankArg * peer_of)
    : f_(f), c0_(c0), c_(c0), o_(o) {
    const bool use_v4 = env_int("G9_GL_V4", 1) != 0;
    w4min_ = env_int("G9_GL_W4", use_v4 ? 1 : 2);
    vgemm_ = env_int("G9_GL_VERIFY_GEMM", 0);
    attn_bk_ = std::max(256, std::min(2048, (env_int("G9_GL_ATTN_BK", 1024) + 255) & ~255));
    attn_f16_ = env_int("G9_GL_ATTN_F16", 1) != 0;
    pf_f16_ = env_int("G9_GL_PF_F16", 1) != 0;
    attn_dec_f16_ = env_int("G9_GL_ATTN_F16_DEC", 1) != 0;
    graph_en_ = DGraphs::enabled() && env_int("G9_GL_GRAPH", 0) != 0;
    kv_ = o_.kv;   // the pipeline's halves and rank 1 get the same options
    if (const char * e = getenv("G9_KV"); kv_ == GlimmerKvMode::F16 && e && *e) kv_ = parse_glimmer_kv(e);
    k_q8_ = kv_ == GlimmerKvMode::Q8_0;
    v_q8_ = kv_ != GlimmerKvMode::F16;
    const char * tse = getenv("G9_TSPLIT");
    int b = -1;
    if (peer_of) {
        comm_ = peer_of->comm; rank_ = peer_of->rank; dev_ = peer_of->dev;
        if (peer_of->hi >= 0) { lo_ = peer_of->lo; hi_ = peer_of->hi; part_ly_ = true; }
        G9_CK(hipSetDevice(dev_));
    } else if (tse && *tse) {
        int a = -1, nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        if (sscanf(tse, "%d,%d", &a, &b) != 2 || a < 0 || b < 0 || a >= nd || b >= nd)
            throw std::runtime_error("G9_TSPLIT=a,b (two visible cards; a,a: both halves on one card, for testing)");
        if (const char * sp = getenv("G9_SPLIT"); sp && *sp) throw std::runtime_error("G9_TSPLIT and G9_SPLIT exclude each other");
        if (const char * rs = getenv("G9_RSPLIT"); rs && *rs) throw std::runtime_error("glimmer: no row split (G9_RSPLIT); use G9_TSPLIT");
        ts_ = std::make_unique<GlTsGroup>(a, b);
        comm_ = &ts_->comm; rank_ = 0; dev_ = a;
        G9_CK(hipSetDevice(a));
        fprintf(stderr, "g9: glimmer tensor split: half of every layer on card %d and half on card %d\n", a, b);
        if (const char * e = getenv("G9_GL_W4"); e || getenv("G9_GL_VERIFY_GEMM"))
            fprintf(stderr, "g9: glimmer: G9_GL_W4=%d G9_GL_VERIFY_GEMM=%d\n", env_int("G9_GL_W4", 2), env_int("G9_GL_VERIFY_GEMM", 0));
    } else
        G9_CK(hipGetDevice(&dev_));
    if (comm_) c_ = glimmer_ts_config(c0);
    const GlimmerConfig & c = c_;
    if (!part_ly_) hi_ = c.n_layer;
    if (o_.n_ctx < 1 || o_.n_ctx > c.n_ctx_train) throw std::runtime_error("glimmer: n_ctx " + std::to_string(o_.n_ctx) + " (1 .. " +
                                                                           std::to_string(c.n_ctx_train) + ")");
    // rank 1's half loads on the worker thread while rank 0 loads here
    if (ts_) {
        ts_->worker = std::make_unique<GlTsWorker>(b);
        GlTsGroup * g = ts_.get();
        const RankArg arg{comm_, 1, b};
        g->worker->post([g, &f, c0, o, arg] { g->peer.reset(new Glimmer(f, c0, o, &arg)); });
    }
    if (peer_of && peer_of->st) { st_ = peer_of->st; own_st_ = false; }
    else G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    emb_ = &f.at("token_embd.weight");
    const bool tied = f.find("output.weight") == nullptr;
    const int rk = comm_ ? rank_ : -1;
    std::function<TensorSlice(const TensorInfo &)> cut;
    if (comm_) cut = [&](const TensorInfo & t) { return glimmer_ts_slice(c0, t); };
    // two layout choices for the IQ2 / IQ3 files (#109), off by default: the same weights, other kernels, so other rounding
    const bool iq2_row = env_int("G9_GL_IQ2_ROW", 0) != 0, iq3_lm_v4 = env_int("G9_GL_IQ3_LM_V4", 0) != 0;
    std::function<V4Layout(const TensorInfo &)> lfn;
    if (use_v4 || iq2_row || iq3_lm_v4) {
        lfn = [use_v4, iq2_row, iq3_lm_v4](const TensorInfo & t) {
            const bool mat = t.ne[2] * t.ne[3] == 1;
            // v4 layout for all Q4_K matrices: same VRAM bytes as ROW, 100% coalesced loads in k_gl_w4 and k_dq_q4kv4
            if (use_v4 && mat && t.type == GGML_TYPE_Q4_K && t.ne[0] % 256 == 0) return v4_layout(t.type, t.ne[0], t.ne[1], 1);
            // the large IQ3_S head
            if (iq3_lm_v4 && mat && t.type == GGML_TYPE_IQ3_S && t.ne[1] > 65536) return v4_layout(t.type, t.ne[0], t.ne[1], 1);
            // the medium IQ2_S / IQ2_XS matrices, such as attn_gate; the large FFN ones stay v4
            if (iq2_row && mat && (t.type == GGML_TYPE_IQ2_S || t.type == GGML_TYPE_IQ2_XS) && t.ne[0] < 2 * t.ne[1] && t.ne[1] <= 4096 &&
                row_possible(t.type, t.ne[0], 1))
                return row_layout(t.type, t.ne[0], t.ne[1], 1);
            return weight_layout(t);
        };
    }
    w_.load(f, glimmer_is_mat, [&](const TensorInfo & t) { return glimmer_skip(t, rk, tied) || pipe_skip(t); }, true, cut, comm_ ? rank_ : 0, {}, lfn);
    lm_split_ = comm_ && !tied && !part_ly_ && glimmer_ts_lm_on() && (c0_.n_vocab % 2 == 0);
    v_loc_ = lm_split_ ? c0_.n_vocab / 2 : c0_.n_vocab;
    v_off_ = lm_split_ ? (int64_t) rank_ * v_loc_ : 0;
    const bool has_lm = (rank_ == 0 || lm_split_) && !part_ly_;   // not a pipeline stage's other half
    if (has_lm) lm_ = &w_.mat(tied ? "token_embd.weight" : "output.weight");
    if (lm_split_ && rank_ == 0)
        fprintf(stderr, "g9: glimmer: G9_GL_TS_LM=1 (split output.weight %lld + %lld across cards %d,%d)\n",
                (long long) v_loc_, (long long) v_loc_, comm_->dev[0], comm_->dev[1]);

    pm_ = std::max(NMAX + 1, env_int("G9_PCHUNK", o.prefill_chunk));
    pf_min_ = env_int("G9_PF_MIN", -1);
    nb_ = std::max(nb_, std::min(BMAX, o.n_batch));
    if (part_ly_) nb_ = NMAX;   // a pipeline stage's other half runs prefill chunks only
    T_ = std::max(pm_, nb_);
    const int E = c.n_embd, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
    kvrow_ = (int64_t) Hkv * HD;
    k_rb_ = k_q8_ ? (size_t) Hkv * sizeof(GlKvQ8Head) : (size_t) kvrow_ * 2;
    v_rb_ = v_q8_ ? (size_t) Hkv * sizeof(GlKvQ8Head) : (size_t) kvrow_ * 2;
    // KV: global layers n_ctx rows; sliding-window layers a ring of window + a pass (never more than n_ctx)
    W_ = std::min(o_.n_ctx, c.n_swa - 1 + T_);
    if (o_.n_slots < 1 || o_.n_slots > 64) throw std::runtime_error("glimmer: n_slots " + std::to_string(o_.n_slots) + " (1 .. 64)");
    seqs_.resize(o_.n_slots);
    alloc_kv(kc_, vc_);
    for (int s = 1; s < o_.n_slots; ++s) alloc_kv(seqs_[s].kc, seqs_[s].vc);
    const size_t T = T_;
    for (auto & x : xres_) x.alloc(T * E * 4);
    xn_.alloc(T * E * 4); t_.alloc(T * E * 4);
    q8_.alloc(T * q8_bytes(std::max({(int64_t) E, (int64_t) F, (int64_t) Hq * HD})));
    q_.alloc(T * Hq * HD * 4); g_.alloc(T * Hq * HD * 4); ao_.alloc(T * Hq * HD * 4);
    k_.alloc(T * Hkv * HD * 4); v_.alloc(T * Hkv * HD * 4);
    fg_.alloc(T * F * 4); fu_.alloc(T * F * 4);
    if (has_lm) logits_.alloc((size_t) nb_ * v_loc_ * 4);
    nchmax_ = env_int("G9_GL_NCH", comm_ ? 256 : 128);
    part_.alloc((size_t) nb_ * Hq * nchmax_ * (HD + 2) * 4);
    // k_gl_attn_v2: fp16 QK, 16 q heads a kv head, a grid with room for a sliding window's extra chunks (gl_cap2). 128 chunks a
    // column at most unless G9_GL_NCH says otherwise
    if (env_int("G9_GL_ATTN_V2", 0) != 0) {
        attn_v2_ = attn_dec_f16_ && !v_q8_ && Hq == 16 * Hkv && nchmax_ >= 4;   // it reads an f16 KV cache
        if (!attn_v2_ && rank_ == 0 && !part_ly_)
            fprintf(stderr, "g9: glimmer: G9_GL_ATTN_V2 needs an f16 KV cache, G9_GL_ATTN_F16_DEC=1, 16 q heads a kv head and G9_GL_NCH >= 4; using k_gl_attn\n");
    }
    if (attn_v2_ && graph_en_) {   // a captured step holds k_gl_attn
        graph_en_ = false;
        if (rank_ == 0 && !part_ly_) fprintf(stderr, "g9: glimmer: G9_GL_ATTN_V2 runs without G9_GL_GRAPH\n");
    }
    nch2_ = getenv("G9_GL_NCH") ? nchmax_ : std::min(nchmax_, 128);
    att_budget_ = (size_t) env_int("G9_GL_ATTN_MB", 256) << 20;
    G9_CK(hipHostMalloc((void **) &pin_, T * E * 4, hipHostMallocMapped | hipHostMallocCoherent));
    G9_CK(hipHostGetDevicePointer((void **) &pind_, pin_, 0));
    G9_CK(hipEventCreateWithFlags(&pin_ev_, hipEventDisableTiming));
    G9_CK(hipEventRecord(pin_ev_, st_));
    amax_.alloc(nb_ * 4);
    if (lm_split_) {
        amax_val_.alloc(nb_ * 4);
        G9_CK(hipHostMalloc((void **) &amax_val_h_, nb_ * 4, hipHostMallocDefault));
        G9_CK(hipEventCreateWithFlags(&lm_ev_, hipEventDisableTiming));
    }
    if (has_lm) {
        lmq8_.alloc((size_t) NMAX * q8_bytes(c0_.n_embd)); lmq8_rows_ = NMAX;   // lm_head_raw (drafter blocks <= 16 rows)
        tk_nb_ = (int) ((v_loc_ + 4095) / 4096);
        const size_t tks = (size_t) NMAX * (size_t) (tk_nb_ + 1) * 64 * 4;
        tkv_.alloc(tks); tki_.alloc(tks);
        G9_CK(hipHostMalloc((void **) &tkv_h_, (size_t) NMAX * 64 * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &tki_h_, (size_t) NMAX * 64 * 4, hipHostMallocDefault));
    }
    G9_CK(hipHostMalloc((void **) &amax_h_, nb_ * 4, hipHostMallocDefault));
    {   // forward_multi's tables: the columns' (written by each pass) and every sequence's K / V of every layer (now, for good)
        cols_.alloc(BMAX * sizeof(GlCol));
        kvt_.alloc((size_t) c.n_layer * o_.n_slots * sizeof(GlKv));
        for (int il = 0; il < c.n_layer; ++il)
            for (int sq = 0; sq < o_.n_slots; ++sq) {
                const std::vector<DevBuf> & kq = sq == 0 ? kc_ : seqs_[sq].kc, & vq = sq == 0 ? vc_ : seqs_[sq].vc;
                k_gl_kvt<<<1, 1, 0, st_>>>(kvt_.as<GlKv>() + (size_t) il * o_.n_slots + sq, kq[il].p, vq[il].p);
            }
    }
    {   // k_gl_w4's activation records at the widest K and launch (gl_w4_mv grows them past that; a grow syncs the device)
        const int64_t kmax = std::max({(int64_t) E, (int64_t) F, (int64_t) Hq * HD});
        w4y_.alloc(gl_w4_rec_bytes(kmax, GLW4_NT));
        if (has_lm) lmw4y_.alloc(gl_w4_rec_bytes(c0_.n_embd, GLW4_NT));
    }
    gemm_ = std::make_unique<Gemm>(st_, env_int("G9_GL_GEMM_OWNQ", 1) != 0);   // dequantise on a hardware queue of its own
    gemm_->q4v_default(true);
    rocblas_handle h = nullptr;
    GL_RB(rocblas_create_handle(&h));
    GL_RB(rocblas_set_stream(h, st_));
    GL_RB(rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed));   // the same bits every run (and on both cards)
    blas_ = h;
    tap_of_.assign(c.n_layer, -1);
    // Glimmer 30B Q4_K_M uses Q8_0 for every attention matrix. Those go to
    // mv_q8 at every width. Never substitute this path for split or unknown layouts.
    bool mixed = env_int("G9_GL_BATCH_Q8_ATTN", 0) == 1 && !comm_ && !part_ly_ &&
                 E == 6656 && F == 19968 && Hq == 32 && Hkv == 2 && c.n_layer == 52 &&
                 lm_ && lm_->L.type == GGML_TYPE_Q8_0;
    bool w4 = true;
    for (int il = lo_; il < hi_; ++il) {
        for (const char * n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight"}) {
            const auto & mat = M(il, n);
            w4 = w4 && gl_w4_ok(mat);
            mixed = mixed && mat.L.type == GGML_TYPE_Q8_0 && mat.L.n_mat == 1 && !mat.L.row;
        }
        for (const char * n : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const bool ok = gl_w4_ok(M(il, n));
            w4 = w4 && ok;
            mixed = mixed && ok;
        }
    }
    batch_layout_ok_ = w4 || mixed;
    if (mixed && mv_exact())
        fprintf(stderr, "g9: glimmer: Q8_0 attention / Q4_K FFN batch layout enabled\n");
    G9_CK(hipStreamSynchronize(st_));
    // the prompt GEMMs' outlier columns, from one read of fixed tokens (the same columns at every start)
    if (!peer_of && !ts_ && !comm_ && !part_ly_ && has_lm && env_int("G9_MMQ_Q4S", 1) != 0 && env_int("G9_MMQ_Q4V", 1) != 0 && pm_ >= 512 && o_.n_ctx >= 512) {
        std::vector<int32_t> ids(512);
        uint32_t r = 1;
        for (auto & t : ids) { r = r * 1664525u + 1013904223u; t = (int32_t) ((r >> 8) % (uint32_t) std::min(c0_.n_vocab, 100000)); }
        const int low = pf_min_;
        pf_min_ = 0;   // this read has to go through the GEMMs, whatever G9_PF_MIN says
        gemm_->calibrate(true, 8192);
        prefill(ids.data(), (int) ids.size());
        gemm_->calibrate(false);
        pf_min_ = low;
        reset();
    }
    if (ts_) {
        std::exception_ptr e = ts_->worker->wait();
        if (e) std::rethrow_exception(e);
        G9_CK(hipSetDevice(dev_));
        pipe_min_ = std::max(0, env_int("G9_GL_PF_PIPE", 0));   // prompts from this many tokens are read as a pipeline (pipeline.inc)
    }
}

Glimmer::~Glimmer() {
    pipe_.reset();   // before the ranks its stages run on
    if (st_) (void) hipStreamSynchronize(st_);
    dg_.invalidate();
    ts_.reset();   // rank 1 (its worker joined first)
    if (blas_) (void) rocblas_destroy_handle((rocblas_handle) blas_);
    gemm_.reset();
    if (pin_) (void) hipHostFree(pin_);
    if (amax_h_) (void) hipHostFree(amax_h_);
    if (amax_val_h_) (void) hipHostFree(amax_val_h_);
    if (tkv_h_) (void) hipHostFree(tkv_h_);
    if (tki_h_) (void) hipHostFree(tki_h_);
    if (lm_ev_) (void) hipEventDestroy(lm_ev_);
    if (lmh_in_) (void) hipHostFree(lmh_in_);
    if (lmh_out_) (void) hipHostFree(lmh_out_);
    if (pin_ev_) (void) hipEventDestroy(pin_ev_);
    if (st_ && own_st_) (void) hipStreamDestroy(st_);
}

// ------------------------------------------------------------------ tensor split plumbing

bool Glimmer::ts_fan() const { return ts_ && !ts_->inside; }

template <class F> auto Glimmer::ts_run(F f, int touch) {
    if (pipe_) pipe_gate(touch);
    GlTsGroup & g = *ts_;
    G9_CK(hipSetDevice(dev_));   // the caller may be a new thread
    struct Join {
        GlTsGroup & g;
        int uncaught = std::uncaught_exceptions();
        ~Join() {
            std::exception_ptr e = g.worker->wait();
            g.inside = false;
            if (e && std::uncaught_exceptions() == uncaught) {   // only rank 1 failed: the ranks differ now
                try { std::rethrow_exception(e); } catch (const std::exception & x) { fprintf(stderr, "g9: glimmer tensor split: card 2: %s\n", x.what()); }
                abort();
            }
            g.comm.check();
        }
    } join{g};
    g.inside = true;
    Glimmer * p = g.peer.get();
    g.worker->post([f, p] { f(*p); });
    return f(*this);
}

void Glimmer::ts_sum(float * x, size_t n) {
    if (psum_) { pipe_sum(x, n); return; }
    if (comm_) comm_->sum(rank_, x, n, st_);
}

void Glimmer::ts_sum_h(const void * x_in, float * out, size_t n) {
    if (comm_) comm_->sum_h(rank_, (const __half *) x_in, out, n, st_);
}

hipStream_t Glimmer::peer_stream() const { return ts_ ? ts_->peer->st_ : nullptr; }
int Glimmer::peer_device() const { return ts_ ? ts_->comm.dev[1] : -1; }
int64_t Glimmer::v_loc_rank(int rank) const { return (rank == 1 && ts_) ? ts_->peer->v_loc_ : v_loc_; }
int64_t Glimmer::v_off_rank(int rank) const { return (rank == 1 && ts_) ? ts_->peer->v_off_ : v_off_; }

void Glimmer::ts_sum_ext(int rank, float * x, size_t n, hipStream_t st) {
    if (!comm_) return;
    comm_->sum(rank, x, n, st);
}

void Glimmer::ts_exec(const std::function<void()> & f0, const std::function<void()> & f1) {
    if (!ts_) { f0(); return; }
    GlTsGroup & g = *ts_;
    G9_CK(hipSetDevice(dev_));
    struct Join {
        GlTsGroup & g;
        int uncaught = std::uncaught_exceptions();
        ~Join() {
            std::exception_ptr e = g.worker->wait();
            if (e && std::uncaught_exceptions() == uncaught) {
                try { std::rethrow_exception(e); } catch (const std::exception & x) { fprintf(stderr, "g9: glimmer tensor split: card 2: %s\n", x.what()); }
                abort();
            }
            g.comm.check();
        }
    } join{g};
    g.worker->post(f1);
    f0();
}

void Glimmer::lm_head_local_rank(int rank, const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st) {
    if (rank == 1) {
        if (!ts_) throw std::runtime_error("glimmer: lm_head_local_rank: no rank 1");
        ts_->peer->lm_head_local(d_h, hq8, n, d_out, ld, st);
        return;
    }
    lm_head_local(d_h, hq8, n, d_out, ld, st);
}

// ------------------------------------------------------------------ state

void Glimmer::alloc_kv(std::vector<DevBuf> & kc, std::vector<DevBuf> & vc) {
    kc.resize(c_.n_layer); vc.resize(c_.n_layer);
    for (int il = 0; il < c_.n_layer; ++il) {
        const size_t rows = !has_layer(il) ? 0 : c_.is_swa[il] ? W_ : o_.n_ctx;
        kc[il].alloc(rows * k_rb_);
        vc[il].alloc(rows * v_rb_);
    }
}

// The current sequence's KV and counters are the members; the others wait in seqs_. Nothing is copied or synchronised: the
// kernels of the passes already queued hold their buffers' addresses, and those stay valid
void Glimmer::select(int slot) {
    if (slot == sel_) return;   // both ranks hold the same one
    if (slot < 0 || slot >= (int) seqs_.size()) throw std::runtime_error("glimmer: select slot " + std::to_string(slot) + " of " + std::to_string(seqs_.size()));
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.select(slot); }, 0); return; }
    Seq & out = seqs_[sel_], & in = seqs_[slot];
    out.kc.swap(kc_); out.vc.swap(vc_);
    out.n_past = n_past_; out.sbase = sbase_;
    kc_.swap(in.kc); vc_.swap(in.vc);
    n_past_ = in.n_past; sbase_ = in.sbase;
    last_n_ = 0; tap_n_ = 0; ring_ = 0;
    sel_ = slot;
}

void Glimmer::reset() {
    if (ts_fan()) { ts_run([](Glimmer & r) { r.reset(); }); return; }
    n_past_ = 0; last_n_ = 0; sbase_ = 0; ring_ = 0; tap_n_ = 0;
    G9_CK(hipStreamSynchronize(st_));
}

int Glimmer::min_rewind() const { return sbase_ > 0 ? sbase_ + c_.n_swa - 1 : 0; }

void Glimmer::set_n_past(int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_n_past(n); }); return; }
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("glimmer: set_n_past out of range");
    if (n > 0 && n < min_rewind())
        throw std::runtime_error("glimmer: cannot rewind to " + std::to_string(n) + " tokens: the sliding-window layers hold positions from " +
                                 std::to_string(sbase_) + " only (rewind to >= " + std::to_string(min_rewind()) + ", or reset and read again)");
    if (n == 0) { sbase_ = 0; ring_ = 0; }
    n_past_ = n; last_n_ = 0;
}

// the ring rows a pass of nt tokens at p0 needs and writes: its window is still held, the oldest rows go
void Glimmer::swa_ring(int p0, int nt) {
    if (!c_.n_swa_layers()) return;
    ring_ = swa_ring_of(p0, nt, sbase_);
}

int Glimmer::swa_ring_of(int p0, int nt, int & sbase) const {
    if (!c_.n_swa_layers()) return 0;
    if (p0 > 0 && sbase > 0 && p0 < sbase + c_.n_swa - 1) throw std::runtime_error("glimmer: position below the sliding window's rows");
    if (W_ >= o_.n_ctx) return 0;   // every position has its row
    if (std::min(p0, c_.n_swa - 1) + nt > W_) throw std::runtime_error("glimmer: pass longer than the sliding window's room");
    sbase = std::max(sbase, p0 + nt - W_);
    return (p0 + nt - 1) / W_ * W_;
}

std::vector<StateRegion> Glimmer::state_regions(int rank) const {
    if (pipe_) const_cast<Glimmer *>(this)->pipe_gate(-1);   // the rows a pipeline still owes
    if (rank == 1) {
        if (!ts_) return {};
        auto r = ts_->peer->state_regions(0);
        for (auto & x : r) x.s = ts_->peer->st_;
        return r;
    }
    std::vector<StateRegion> r;
    for (int il = 0; il < c_.n_layer; ++il)
        if (c_.is_swa[il]) { r.push_back({kc_[il].p, kc_[il].n}); r.push_back({vc_[il].p, vc_[il].n}); }
    return r;
}

std::vector<StateRegion> Glimmer::seq_regions(int rank, int n) const {
    if (pipe_) const_cast<Glimmer *>(this)->pipe_gate(-1);
    if (rank == 1) return ts_ ? ts_->peer->seq_regions(0, n) : std::vector<StateRegion>{};
    std::vector<StateRegion> r;
    for (int il = 0; il < c_.n_layer; ++il)
        if (!c_.is_swa[il]) { r.push_back({kc_[il].p, (size_t) n * k_rb_}); r.push_back({vc_[il].p, (size_t) n * v_rb_}); }
    return r;
}

void Glimmer::set_restored(int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_restored(n); }); return; }
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("glimmer: set_restored out of range");
    sbase_ = W_ >= o_.n_ctx ? 0 : std::max(0, n - (c_.n_swa - 1));
    ring_ = 0;
    n_past_ = n; last_n_ = 0; tap_n_ = 0;
}

void Glimmer::copy_seq(int from, int n, bool rings) {
    if (from == sel_ || from < 0 || from >= (int) seqs_.size()) throw std::runtime_error("glimmer: copy_seq from sequence " + std::to_string(from));
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.copy_seq(from, n, rings); }); return; }
    const Seq & a = seqs_[(size_t) from];
    if (n <= 0 || n > a.n_past) throw std::runtime_error("glimmer: copy_seq of " + std::to_string(n) + " tokens, the sequence holds " + std::to_string(a.n_past));
    if (rings && a.sbase > 0 && n < a.sbase + c_.n_swa - 1) throw std::runtime_error("glimmer: copy_seq below the sliding window's rows");
    for (int il = 0; il < c_.n_layer; ++il) {
        if (c_.is_swa[il] && !rings) continue;
        const size_t kb = c_.is_swa[il] ? kc_[il].n : (size_t) n * k_rb_, vb = c_.is_swa[il] ? vc_[il].n : (size_t) n * v_rb_;
        if (kb) G9_CK(hipMemcpyAsync(kc_[il].p, a.kc[il].p, kb, hipMemcpyDeviceToDevice, st_));
        if (vb) G9_CK(hipMemcpyAsync(vc_[il].p, a.vc[il].p, vb, hipMemcpyDeviceToDevice, st_));
    }
    G9_CK(hipStreamSynchronize(st_));
    last_n_ = 0; tap_n_ = 0;
    if (rings) { sbase_ = a.sbase; ring_ = 0; n_past_ = n; }   // as from after set_n_past(n): the ring rows past n are written again
}

// ------------------------------------------------------------------ taps

void Glimmer::set_tap_both(bool on) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_tap_both(on); }, 0); return; }
    tap_both_ = on;
    if (on && rank_ != 0 && !taps_.empty() && tapb_.n == 0)
        tapb_.alloc((size_t) T_ * taps_.size() * c_.n_embd * 4);
}

// Both ranks when both feed a split drafter: its ingest is an exchange, and a rank that skips it leaves the other waiting
void Glimmer::set_tap_enabled(bool on) {
    if (on == tap_on_) return;
    if (ts_fan() && tap_both_) { ts_run([=](Glimmer & r) { r.tap_on_ = on; }, 0); return; }
    tap_on_ = on;
}

void Glimmer::set_on_tap_rank(std::function<void(int rank, const float * rows, int n, int pos0)> fn) {
    if (ts_fan()) { ts_run([fn](Glimmer & r) { r.set_on_tap_rank(fn); }, 0); return; }
    on_tap_rank_ = std::move(fn);
}

void Glimmer::set_tap_layers(std::vector<int> layers) {
    if (ts_fan()) { ts_run([layers](Glimmer & r) { r.set_tap_layers(layers); }, 0); return; }
    if ((int) layers.size() > MAX_TAPS) throw std::runtime_error("glimmer: more than 8 tap layers");
    for (int il : layers) if (il < 0 || il >= c_.n_layer) throw std::runtime_error("glimmer: tap layer " + std::to_string(il) + " out of range");
    G9_CK(hipStreamSynchronize(st_));
    dg_.invalidate();
    gwarmed_.clear();
    taps_ = std::move(layers);
    tap_of_.assign(c_.n_layer, -1);
    for (size_t j = 0; j < taps_.size(); ++j) {
        if (tap_of_[taps_[j]] >= 0) throw std::runtime_error("glimmer: a tap layer twice");
        tap_of_[taps_[j]] = (int) j;
    }
    tap_n_ = 0;
    if (rank_ == 0 || tap_both_) tapb_.alloc(taps_.empty() ? 0 : (size_t) T_ * taps_.size() * c_.n_embd * 4);
}

const float * Glimmer::tap_buffer() const { return tapb_.as<float>(); }
const float * Glimmer::tap_buffer_rank(int rank) const { return (rank == 1 && ts_) ? ts_->peer->tapb_.as<float>() : tapb_.as<float>(); }

void Glimmer::tap(int il, int nt) {
    if (!tap_on_ || (rank_ != 0 && !tap_both_) || tap_of_[il] < 0) return;
    const size_t E = c_.n_embd, nj = taps_.size();
    if (graph_) {   // in a captured step every launch is a kernel
        k_gl_tap<<<dim3((unsigned) ((E + 255) / 256), (unsigned) nt), 256, 0, st_>>>(xres_[cur_].as<float>(), tapb_.as<float>(), (int) E, (int) nj, tap_of_[il]);
        return;
    }
    G9_CK(hipMemcpy2DAsync(tapb_.as<float>() + (size_t) tap_of_[il] * E, nj * E * 4, xres_[cur_].as<float>(), E * 4, E * 4, nt,
                           hipMemcpyDeviceToDevice, st_));
}

// ------------------------------------------------------------------ the pass

const DevMat & Glimmer::M(int il, const char * n) const { return w_.mat("blk." + std::to_string(il) + "." + n); }
const float * Glimmer::V(int il, const char * n) const { return w_.vec("blk." + std::to_string(il) + "." + n); }

void Glimmer::embed_host(const int32_t * toks, int n, float * out) const {
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], out + (size_t) i * c0_.n_embd);
}

// PR 109's captured steps, on the table kernels of forward_multi: position, ring wrap and the chat's K and V come from cols_ and
// kvt_, which are written before each replay, so one graph serves every chat and a graph never holds a chat's cache address. The
// key: columns, which logits, taps, and the attention's key chunks rounded up to powers of two (empty chunks add nothing).
// false: not captured (the caller runs the step launch by launch).
bool Glimmer::graph_step(const float * rows, int nt, int lm, const void * colv) {
    const GlCol16 * cv = (const GlCol16 *) colv;
    if (!graph_en_ || comm_ || !cols_.p || nt > NMAX) return false;
    for (int & n : mnch_) { int r = 1; while (r < n && r < nchmax_) r <<= 1; n = std::min(r, nchmax_); }
    const bool taps = tap_on_ && !taps_.empty() && rank_ == 0;
    const uint64_t key = DGraphs::key(nt, mnch_[0] << 16 | mnch_[1] << 4 | lm << 1 | (taps ? 1 : 0));
    if (!dg_.has(key) && (gwarmed_.insert(key).second || dg_.captures() >= GRAPHS_MAX)) return false;   // the first time uncaptured: lazy set-up is done then
    const int64_t n = (int64_t) nt * c_.n_embd;
    G9_CK(hipEventSynchronize(pin_ev_));
    if (rows != pin_) memcpy(pin_, rows, (size_t) n * 4);
    for (int k = 0; k < nt; k += 16) k_gl_cols<<<1, 1, 0, st_>>>(cols_.as<GlCol>() + k, cv[k / 16], std::min(16, nt - k));
    k_gl_take_in<<<(unsigned) ((n + 255) / 256), 256, 0, st_>>>(pind_, t_.as<float>(), n);
    G9_CK(hipEventRecord(pin_ev_, st_));
    struct Off { bool & a, & b; ~Off() { a = b = false; } } off{multi_, graph_};
    multi_ = graph_ = true;
    dg_.launch(key, st_, [&] {
        launch_mix<0, false, false, true>(nt, c_.n_embd, t_.as<float>(), nullptr, nullptr, c_.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c_.eps, xn_.p, (gl_q8_1 *) q8_.p, st_, recs(c_.n_embd, nt));
        for (int il = 0; il < c_.n_layer; ++il) layer(il, nt, 0, false, false);
        pass_head(nt, lm, nullptr);
    });
    k_gl_after<<<1, 1, 0, st_>>>(amax_.as<int>());
    return true;
}

void Glimmer::upload_rows(const float * rows, int nt) {
    const size_t bytes = (size_t) nt * c_.n_embd * 4;
    G9_CK(hipEventSynchronize(pin_ev_));   // the last upload from pin_ is done
    if (rows != pin_) memcpy(pin_, rows, bytes);
    G9_CK(hipMemcpyAsync(t_.p, pin_, bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(pin_ev_, st_));
}

// where a kernel that fills q8_ with nt columns of K values leaves k_gl_w4's records too (none: null)
GlRecOut Glimmer::recs(int64_t K, int nt) {
    static const bool on = env_int("G9_GL_REC", 1) != 0;
    rec_K_ = 0;
    if (!on || w4min_ < 1 || nt < w4min_ || nt > GLW4_NT || !gl_w4_use_dot4() || w4y_.n < gl_w4_rec_bytes(K, nt)) return {};
    rec_K_ = K; rec_nt_ = nt;
    return {w4y_.as<uint32_t>(), gl_w4_cols(nt)};
}
// whether w4y_ holds xq's records; if not, the product about to run packs its own there
bool Glimmer::recs_of(const void * xq, int64_t K, int nt) {
    const bool ok = xq == q8_.p && rec_K_ == K && rec_nt_ == nt;
    if (!ok) rec_K_ = 0;
    return ok;
}

void Glimmer::mv(const DevMat & W, const float * x, const void * xq, float * out, int nt) {
    const int64_t K = W.L.K;
    if (!W.quant()) { mv_f32(W, 0, x ? x : xn_.as<float>(), K, out, W.L.N, nt, st_); return; }
    if (!xq) { quantize_q8_1(x, q8_.p, K, nt, st_); xq = q8_.p; rec_K_ = 0; }
    if (use_w4(W, nt)) {
        const DevMat * w1 = &W;
        const int64_t os = W.L.N;
        gl_w4_mv(&w1, 1, xq, &out, &os, nt, st_, w4y_, recs_of(xq, K, nt));
        return;
    }
    const int64_t ys = K / QK8;
    if (nt <= CMAX) { mv_q8(W, 0, xq, ys, out, W.L.N, nt, st_); return; }
    // past CMAX: launches of nearly equal width (each column's sums are those of one column)
    const int nl = (nt + CMAX - 1) / CMAX;
    for (int l = 0, r = 0; l < nl; ++l) {
        const int cw = (nt - r) / (nl - l);
        mv_q8(W, 0, (const gl_q8_1 *) xq + (size_t) r * ys, ys, out + (size_t) r * W.L.N, W.L.N, cw, st_);
        r += cw;
    }
}

int Glimmer::dec_nch(int nt, int p0, int swa) const {
    int nch = 1;
    for (int t = 0; t < nt; ++t) {
        const int p = p0 + t, lo = swa ? std::max(0, p - swa + 1) : 0, R = p + 1 - lo;
        if (attn_v2_) {   // absolute chunks, counted from the first one of column 0 (<= nch2_: gl_cap2)
            const int CH = gl_ch2(R, gl_cap2(nch2_, swa));
            nch = std::max(nch, p / CH - gl_lo(p0, swa) / CH + 1);
            continue;
        }
        nch = std::max(nch, (R + gl_ch(R, nchmax_) - 1) / gl_ch(R, nchmax_));
    }
    return nch;
}

void Glimmer::attn_dec(int il, int nt, int p0) {
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0, base = swa ? ring_ : 0, G = c.n_head / c.n_head_kv;
    const int nch = multi_ ? mnch_[swa ? 1 : 0] : dec_nch(nt, p0, swa);
    const GlCol * cols = cols_.as<GlCol>();
    const GlKv * kvt = kvt_.as<GlKv>() + (size_t) il * seqs_.size();
    const dim3 grid(nt, nch, c.n_head_kv);
    const void * K = kc_[il].p, * Vv = vc_[il].p;
    float * part = part_.as<float>();
    auto launch_dec = [&](auto f16_tag, auto kq8_tag, auto vq8_tag) {
        constexpr bool F16 = decltype(f16_tag)::value, KQ8 = decltype(kq8_tag)::value, VQ8 = decltype(vq8_tag)::value;
        if (multi_) {   // the table kernels: position, ring wrap, K and V a column
            switch (G) {
                case 16: k_gl_attn<16, F16, true, KQ8, VQ8><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, k_rb_, v_rb_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
                case 8:  k_gl_attn<8,  F16, true, KQ8, VQ8><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, k_rb_, v_rb_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
                case 4:  k_gl_attn<4,  F16, true, KQ8, VQ8><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, k_rb_, v_rb_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
                case 2:  k_gl_attn<2,  F16, true, KQ8, VQ8><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, k_rb_, v_rb_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
                default: throw std::runtime_error("glimmer: " + std::to_string(G) + " q heads a kv head (2, 4, 8 or 16)");
            }
            return;
        }
        switch (G) {
            case 16: k_gl_attn<16, F16, false, KQ8, VQ8><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, k_rb_, v_rb_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
            case 8:  k_gl_attn<8,  F16, false, KQ8, VQ8><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, k_rb_, v_rb_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
            case 4:  k_gl_attn<4,  F16, false, KQ8, VQ8><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, k_rb_, v_rb_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
            case 2:  k_gl_attn<2,  F16, false, KQ8, VQ8><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, k_rb_, v_rb_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
            default: throw std::runtime_error("glimmer: " + std::to_string(G) + " q heads a kv head (2, 4, 8 or 16)");
        }
    };
    const std::true_type on; const std::false_type no;
    auto launch_v2 = [&](auto mr_tag) {
        constexpr int MR = decltype(mr_tag)::value;   // tokens a block; any split gives the same bits
        const int cap = gl_cap2(nch2_, swa);
        if (multi_) k_gl_attn_v2_t<MR><<<dim3(mblk_, nch, c.n_head_kv), 256, 0, st_>>>(q_.as<float>(), part, cols, kvt, W_, swa, (int64_t) (k_rb_ / 2),
                c.n_head, nt, nch, cap, c.attn_scale);
        else k_gl_attn_v2<MR><<<dim3((nt + MR - 1) / MR, nch, c.n_head_kv), 256, 0, st_>>>(q_.as<float>(), (const __half *) K, (const __half *) Vv, part, p0, base, W_, swa, (int64_t) (k_rb_ / 2),
                c.n_head, nt, nch, cap, c.attn_scale);
    };
    if (attn_v2_) {
        const int mr = multi_ ? mmr_ : gl_v2_mr(nt);
        if (mr == 1)      launch_v2(std::integral_constant<int, 1>{});
        else if (mr == 2) launch_v2(std::integral_constant<int, 2>{});
        else if (mr == 3) launch_v2(std::integral_constant<int, 3>{});
        else              launch_v2(std::integral_constant<int, 4>{});
    }
    else if (k_q8_) launch_dec(no, on, on);
    else if (v_q8_) { if (attn_dec_f16_) launch_dec(on, no, on); else launch_dec(no, no, on); }
    else            { if (attn_dec_f16_) launch_dec(on, no, no); else launch_dec(no, no, no); }
    k_gl_comb<<<dim3(c.n_head, nt), HD, 0, st_>>>(part, g_.as<float>(), ao_.as<float>(), nch, c.n_head, nt, (gl_q8_1 *) q8_.p, recs((int64_t) c.n_head * HD, nt));
}

static void grow(DevBuf & b, size_t n) { if (b.n < n) b.alloc(n); }

// K-tiled online-softmax prefill attention: reads each K/V row ONCE across all nt query tokens (regardless of context
// length) and runs QK^T and PV in fp16 compute (rocblas_datatype_f16_r) when attn_f16_ is set.
void Glimmer::attn_pf_h(int il, int nt, int p0, const void * q_scaled, const void * fg_gate, int64_t fg_stride,
                        int64_t gate_off, void * ao_h) {
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0, base = swa ? ring_ : 0, G = c.n_head / c.n_head_kv;
    const int klo_all = swa ? std::max(0, p0 - swa + 1) : 0, khi_all = p0 + nt;
    const int total_k = khi_all - klo_all;
    const int BK = attn_bk_;
    const bool f16 = attn_f16_;
    const int rows = G * nt;
    const int nk_cap = std::min(BK, total_k);
    grow(as_, (size_t) (rows + 128) * nk_cap * (f16 ? 2 : 4));   // + the transpose's padding
    grow(ap_, (size_t) rows * nk_cap * 2);
    grow(ao2_, (size_t) rows * HD * (f16 ? 2 : 4));
    if (k_q8_) grow(kv_deq_k_, (size_t) nk_cap * HD * 2);
    if (v_q8_) grow(kv_deq_v_, (size_t) nk_cap * HD * 2);
    const int wrap = base > klo_all ? base : khi_all;   // the key whose row is 0 again: the GEMMs read consecutive rows, so no tile crosses it
    const bool single = total_k <= BK && wrap == khi_all;
    if (!single) {
        grow(ml_, (size_t) rows * 8);
        grow(tile_w_, (size_t) rows * 8);
        grow(ao_acc_, (size_t) rows * HD * 4);
    }
    rocblas_handle h = (rocblas_handle) blas_;
    const uint16_t h1 = 0x3C00, h0 = 0x0000;
    const float f1 = 1.0f, f0 = 0.0f;
    const void * pa = f16 ? (const void *) &h1 : &f1, * pb = f16 ? (const void *) &h0 : &f0;
    const rocblas_datatype dt_o = f16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    const rocblas_datatype dt_c = f16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;

    for (int g = 0; g < c.n_head_kv; ++g) {
        const __half * qg = q_scaled ? ((const __half *) q_scaled + (int64_t) g * rows * HD) : aq_.as<__half>();
        if (!q_scaled) {
            grow(aq_, (size_t) rows * HD * 2);
            qg = aq_.as<__half>();
            const int64_t nq = (int64_t) rows * HD;
            k_gl_q2h_scale<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(q_.as<float>(), aq_.as<__half>(), 0, rows, G, g, c.n_head, c.attn_scale);
        }
        if (!single) k_gl_ml_init<<<(rows + 255) / 256, 256, 0, st_>>>(ml_.as<float2>(), rows);
        for (int k0 = klo_all, k1; k0 < khi_all; k0 = k1) {
            k1 = std::min(k0 < wrap ? wrap : khi_all, k0 + BK);
            const int nk = k1 - k0;
            const int tk_lo = std::max(0, k0 - p0);
            const int tk_hi = swa ? std::min(nt, k1 + swa - 1 - p0) : nt;
            if (tk_lo >= tk_hi) continue;
            const int r_lo = G * tk_lo, nrows = G * (tk_hi - tk_lo);
            const int kr = gl_row(k0, base, W_);   // a tile's rows follow each other (wrap above)
            const __half * kp = k_q8_ ? kv_deq_k_.as<__half>() : kc_[il].as<__half>() + (int64_t) kr * kvrow_ + (int64_t) g * HD;
            const __half * vp = v_q8_ ? kv_deq_v_.as<__half>() : vc_[il].as<__half>() + (int64_t) kr * kvrow_ + (int64_t) g * HD;
            const rocblas_int ldk = k_q8_ ? HD : (rocblas_int) kvrow_, ldv = v_q8_ ? HD : (rocblas_int) kvrow_;
            if (k_q8_) k_gl_deq_kv<<<nk, HD, 0, st_>>>(kc_[il].as<uint8_t>(), k_rb_, g, kr, kv_deq_k_.as<__half>());
            if (v_q8_) k_gl_deq_kv<<<nk, HD, 0, st_>>>(vc_[il].as<uint8_t>(), v_rb_, g, kr, kv_deq_v_.as<__half>());
            // a power-of-two stride puts a column on one memory channel: 7 x slower at 32768 rows
            static const bool pad = env_int("G9_GL_TRPAD", 1) != 0;
            const int ldp = !pad ? nrows : (nrows + 64) % 2048 ? nrows + 64 : nrows + 128;
            static const bool pv_nt_on = env_int("G9_GEMM_BTRANS", 1) != 0;
            static const int smt = env_int("G9_GL_PF_SMT", 1);   // 2: tiles of every size (for the accuracy test's 512-token chunks)
            if (f16 && pv_nt_on && smt > 0 && (smt > 1 || (nrows >= 256 && nk >= 512)) && G % 2 == 0 && nrows % 2 == 0) {   // S[key][r] = Q_scaled(r, :) . K(key, :), turned into P in place
                GL_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, nrows, nk, HD, pa,
                    qg + (int64_t) r_lo * HD, rocblas_datatype_f16_r, HD, kp, rocblas_datatype_f16_r, ldk,
                    pb, as_.p, dt_o, ldp, as_.p, dt_o, ldp, dt_c, rocblas_gemm_algo_standard, 0, 0));
                if (single) k_gl_softmax_t<true><<<(nrows + 127) / 128, 512, 0, st_>>>(as_.as<uint32_t>(), nullptr, nullptr, nk, nrows, ldp, k0, p0, r_lo, G, swa);
                else k_gl_softmax_t<false><<<(nrows + 127) / 128, 512, 0, st_>>>(as_.as<uint32_t>(), ml_.as<float2>(), tile_w_.as<float2>(), nk, nrows, ldp, k0, p0, r_lo, G, swa);
                GL_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose, HD, nrows, nk, pa,
                    vp, rocblas_datatype_f16_r, ldv, as_.p, rocblas_datatype_f16_r, ldp,
                    pb, ao2_.p, dt_o, HD, ao2_.p, dt_o, HD, dt_c, rocblas_gemm_algo_standard, 0, 0));
                if (!single) k_gl_acc_tile<true><<<nrows, HD, 0, st_>>>(ao2_.p, tile_w_.as<float2>(), ao_acc_.as<float>(), r_lo);
                continue;
            }
            // S[r][key] = K(key, :) . Q_scaled(r, :)
            GL_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, nk, nrows, HD, pa,
                kp, rocblas_datatype_f16_r, ldk, qg + (int64_t) r_lo * HD, rocblas_datatype_f16_r, HD,
                pb, as_.p, dt_o, nk, as_.p, dt_o, nk, dt_c, rocblas_gemm_algo_standard, 0, 0));
            if (single) {
                if (f16) k_gl_softmax_tile<true,  true><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), nullptr, nullptr, nk, k0, p0, r_lo, G, swa);
                else     k_gl_softmax_tile<false, true><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), nullptr, nullptr, nk, k0, p0, r_lo, G, swa);
            } else {
                if (f16) k_gl_softmax_tile<true,  false><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), ml_.as<float2>(), tile_w_.as<float2>(), nk, k0, p0, r_lo, G, swa);
                else     k_gl_softmax_tile<false, false><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), ml_.as<float2>(), tile_w_.as<float2>(), nk, k0, p0, r_lo, G, swa);
            }
            // O_tile[r][d] = sum_key V(key, d) P(r, key). On gfx900, rocBLAS PV NN hits a 3.1 TF fallback at nk >= 512;
            // transposing P into dead S buffer (as_) and running PV NT hits ~15 TF (4.7x faster, zero extra VRAM).
            if (f16 && pv_nt_on && nrows >= 256 && nk >= 512) {
                h_trans(ap_.p, as_.p, nrows, nk, st_, ldp);
                GL_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose, HD, nrows, nk, pa,
                    vp, rocblas_datatype_f16_r, ldv, as_.p, rocblas_datatype_f16_r, ldp,
                    pb, ao2_.p, dt_o, HD, ao2_.p, dt_o, HD, dt_c, rocblas_gemm_algo_standard, 0, 0));
            } else {
                GL_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, HD, nrows, nk, pa,
                    vp, rocblas_datatype_f16_r, ldv, ap_.p, rocblas_datatype_f16_r, nk,
                    pb, ao2_.p, dt_o, HD, ao2_.p, dt_o, HD, dt_c, rocblas_gemm_algo_standard, 0, 0));
            }
            if (!single) {
                if (f16) k_gl_acc_tile<true><<<nrows, HD, 0, st_>>>(ao2_.p, tile_w_.as<float2>(), ao_acc_.as<float>(), r_lo);
                else     k_gl_acc_tile<false><<<nrows, HD, 0, st_>>>(ao2_.p, tile_w_.as<float2>(), ao_acc_.as<float>(), r_lo);
            }
        }
        const int64_t nq = (int64_t) rows * HD;
        const void * O_src = single ? ao2_.p : ao_acc_.p;
        const bool o_f16 = single && f16;
        if (ao_h) {
            if (o_f16) k_gl_gate_h<true><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, (const __half *) fg_gate, fg_stride, gate_off, (__half *) ao_h, rows, G, g, c.n_head);
            else       k_gl_gate_h<false><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, (const __half *) fg_gate, fg_stride, gate_off, (__half *) ao_h, rows, G, g, c.n_head);
        } else {
            if (o_f16) k_gl_gate<true><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, g_.as<float>(), ao_.as<float>(), rows, G, g, c.n_head);
            else       k_gl_gate<false><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, g_.as<float>(), ao_.as<float>(), rows, G, g, c.n_head);
        }
    }
}

void Glimmer::attn_pf(int il, int nt, int p0) {
    // one kernel for the scores, the softmax and the values. One card: a head split is not tested
    static const int pf2 = env_int("G9_GL_ATTN_PF2", 1);
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0;
    if (pf2 > 0 && !ts_ && !comm_ && attn_f16_ && !k_q8_ && !v_q8_ && c.n_head == 16 * c.n_head_kv) {
        k_gl_attn_pf2<<<dim3(c.n_head_kv, (nt + PF2_TQ - 1) / PF2_TQ), PF2_THREADS, 0, st_>>>(q_.as<float>(), kc_[il].as<__half>(), vc_[il].as<__half>(),
            c.n_head, nt, p0, swa, swa ? ring_ : 0, W_, kvrow_, c.attn_scale, g_.as<float>(), ao_.as<float>());
        return;
    }
    attn_pf_h(il, nt, p0, nullptr, nullptr, 0, 0, nullptr);
}

void Glimmer::layer(int il, int nt, int p0, bool gemm, bool pf_f16) {
    const GlimmerConfig & c = c_;
    auto kv_tags = [&](auto && launch) {   // the KV format as template arguments
        const std::true_type on; const std::false_type no;
        if (k_q8_) launch(on, on); else if (v_q8_) launch(no, on); else launch(no, no);
    };
    const int E = c.n_embd, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
    const bool swa = c.is_swa[il];
    const float ts = powf(swa ? c.rope_base_swa : c.rope_base, -2.0f / HD);
    const bool last = il + 1 == c.n_layer;
    tap(il, nt);
    const DevMat & Wq = M(il, "attn_q.weight"), & Wk = M(il, "attn_k.weight"), & Wv = M(il, "attn_v.weight"), & Wg = M(il, "attn_gate.weight");
    const DevMat & Wo = M(il, "attn_output.weight");
    const DevMat & Wfg = M(il, "ffn_gate.weight"), & Wfu = M(il, "ffn_up.weight"), & Wfd = M(il, "ffn_down.weight");

    if (pf_f16) {
        // ---- fused fp16 prefill path: zero k_f2h4 / k_h2f4, zero wasted q8_, fp16 P2P all-reduce
        const DevMat * W4[4] = {&Wq, &Wk, &Wv, &Wg};
        gemm_->run_multi_h(W4, 4, xn_.p, fg_.p, nt);
        const int64_t nq = (int64_t) Hq * HD, nk = (int64_t) Hkv * HD, ntot = 2 * nq + 2 * nk;
        kv_tags([&](auto kq, auto vq) {
            k_gl_qk_h<decltype(kq)::value, decltype(vq)::value><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(fg_.as<__half>(), ntot, V(il, "attn_q_norm.weight"),
                V(il, "attn_k_norm.weight"), q_.as<__half>(), kc_[il].p, vc_[il].p,
                nt, Hq, Hkv, c.eps, p0, swa ? ring_ : 0, W_, swa ? 1 : 0, ts, c.attn_scale, k_rb_, v_rb_);
        });
        attn_pf_h(il, nt, p0, q_.p, fg_.p, ntot, nq + 2 * nk, ao_.p);
        gemm_->run_h(Wo, ao_.p, fg_.p, nt);
        if (comm_) {
            ts_sum_h(fg_.p, t_.as<float>(), (size_t) nt * E);
            launch_mix<1, false, true, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
                xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
        } else {
            launch_mix<1, true, true, false>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_attention_norm.weight"), c.post_eps,
                xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
        }
        cur_ ^= 1;
        // ---- FFN
        const DevMat * W2[2] = {&Wfg, &Wfu};
        gemm_->run_multi_h(W2, 2, xn_.p, fg_.p, nt);
        k_gl_silu_mul_h<<<dim3((F + 255) / 256, nt), 256, 0, st_>>>(fg_.as<__half>(), fu_.as<__half>(), F);
        gemm_->run_h(Wfd, fu_.p, fg_.p, nt);
        const float * wn_next = last ? w_.vec("output_norm.weight") : V(il + 1, "attn_norm.weight");
        if (comm_) {
            ts_sum_h(fg_.p, t_.as<float>(), (size_t) nt * E);
            if (last)
                launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_, recs(E, nt));
            else
                launch_mix<1, false, true, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, st_);
        } else {
            if (last)
                launch_mix<1, true, false, true>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_, recs(E, nt));
            else
                launch_mix<1, true, true, false>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, st_);
        }
        cur_ ^= 1;
        return;
    }
    // G9_GL_PF_TS16: a prefill chunk's two sums cross as fp16 (tsplit.inc); never a pipeline stage's, decode's or verify's
    const bool ts16 = comm_ && comm_->pf16 && !psum_ && gemm && nt > NMAX && E % 8 == 0;

    // ---- attention on xn_ (= rms(x) * attn_norm, q8_ its q8_1)
    if (gemm) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        gemm_->run_multi(W, 4, xn_.as<float>(), E, out, nt);
    } else if (use_w4(Wq, nt) && gl_w4_ok(Wk) && gl_w4_ok(Wv) && gl_w4_ok(Wg) && Wk.L.K == Wq.L.K && Wv.L.K == Wq.L.K && Wg.L.K == Wq.L.K) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};   // one launch: the four read the same activations
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        const int64_t os[4] = {Wq.L.N, Wk.L.N, Wv.L.N, Wg.L.N};
        gl_w4_mv(W, 4, q8_.p, out, os, nt, st_, w4y_, recs_of(q8_.p, Wq.L.K, nt));
    } else {
        // same numbers, one launch (or nothing run); not when mv() would take q / gate to k_gl_w4 (G9_GL_W4=1: decode = verify)
        if (!(nt == 1 && !use_w4(Wq, nt) && !use_w4(Wg, nt) && mv_q8_pair(Wq, q8_.p, q_.as<float>(), Wg, q8_.p, g_.as<float>(), st_))) {
            mv(Wq, nullptr, q8_.p, q_.as<float>(), nt);
            mv(Wg, nullptr, q8_.p, g_.as<float>(), nt);
        }
        mv(Wk, nullptr, q8_.p, k_.as<float>(), nt);
        mv(Wv, nullptr, q8_.p, v_.as<float>(), nt);
    }
    kv_tags([&](auto kq, auto vq) {
    constexpr bool KQ8 = decltype(kq)::value, VQ8 = decltype(vq)::value;
    if (multi_)
        k_gl_qk<true, KQ8, VQ8><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
            V(il, "attn_k_norm.weight"), nullptr, nullptr, Hq, Hkv, c.eps, 0, 0, W_, swa ? 1 : 0, ts, k_rb_, v_rb_,
            cols_.as<GlCol>(), kvt_.as<GlKv>() + (size_t) il * seqs_.size());
    else if (!KQ8 && !VQ8 && nt >= 64 && Hq == 16 * Hkv)
        k_gl_qk1<16><<<dim3(Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"), V(il, "attn_k_norm.weight"),
            kc_[il].as<__half>(), vc_[il].as<__half>(), Hkv, c.eps, p0, swa ? ring_ : 0, W_, swa ? 1 : 0, ts, kvrow_);
    else
        k_gl_qk<false, KQ8, VQ8><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
            V(il, "attn_k_norm.weight"), kc_[il].p, vc_[il].p, Hq, Hkv, c.eps, p0, swa ? ring_ : 0, W_, swa ? 1 : 0, ts, k_rb_, v_rb_,
            nullptr, nullptr);
    });
    const bool pf = gemm && nt > NMAX;
    if (pf) attn_pf(il, nt, p0);
    else attn_dec(il, nt, p0);   // also the q8_1 of ao_ into q8_
    if (gemm) gemm_->run(Wo, ao_.as<float>(), (int64_t) Hq * HD, t_.as<float>(), E, nt);
    else mv(Wo, ao_.as<float>(), Wo.quant() ? q8_.p : nullptr, t_.as<float>(), nt);
    if (ts16) comm_->sum_f16x(rank_, t_.as<float>(), (size_t) nt * E, st_);
    else ts_sum(t_.as<float>(), (size_t) nt * E);
    if (gemm)
        launch_mix<1, false, false, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else
        launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_, recs(E, nt));
    cur_ ^= 1;
    // ---- FFN: down(silu(gate . xn) * (up . xn))
    static const bool glu_on = env_int("G9_NO_GLU", 0) == 0;
    const bool glu = glu_on && mv_q8_glu_ok(Wfu, Wfg);
    const int n = nt * F;
    if (gemm) {
        const DevMat * W[2] = {&Wfg, &Wfu};
        float * out[2] = {fg_.as<float>(), fu_.as<float>()};
        gemm_->run_multi(W, 2, xn_.as<float>(), E, out, nt);
        gemm_->run_glu(Wfd, fg_.as<float>(), fu_.as<float>(), t_.as<float>(), nt);
    } else {
        const bool w4gu = use_w4(Wfg, nt) && gl_w4_ok(Wfu) && Wfu.L.K == Wfg.L.K;
        if (nt == 1 && glu && !w4gu && mv_q8_glu(Wfu, Wfg, q8_.p, fg_.as<float>(), st_)) {   // decode: gate + up + SwiGLU in one kernel
            mv(Wfd, fg_.as<float>(), nullptr, t_.as<float>(), nt);
        } else {
            if (w4gu) {
                const DevMat * W[2] = {&Wfg, &Wfu};
                float * out[2] = {fg_.as<float>(), fu_.as<float>()};
                const int64_t os[2] = {Wfg.L.N, Wfu.L.N};
                gl_w4_mv(W, 2, q8_.p, out, os, nt, st_, w4y_, recs_of(q8_.p, Wfg.L.K, nt));
            } else {
                mv(Wfg, nullptr, q8_.p, fg_.as<float>(), nt);
                mv(Wfu, nullptr, q8_.p, fu_.as<float>(), nt);
            }
            if (Wfd.quant() && n % 256 == 0) {   // the product straight to q8_1 (k_quantize_q8_1's numbers, one launch less)
                const GlRecOut rec = recs(F, nt);
                if (glu) k_gl_silu_q8<true><<<n / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), (gl_q8_1 *) q8_.p, n, rec, (int) F);
                else k_gl_silu_q8<false><<<n / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), (gl_q8_1 *) q8_.p, n, rec, (int) F);
                mv(Wfd, nullptr, q8_.p, t_.as<float>(), nt);
            } else {
                if (glu) k_gl_silu_mul_glu<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
                else k_gl_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
                mv(Wfd, fg_.as<float>(), nullptr, t_.as<float>(), nt);
            }
        }
    }
    if (ts16) comm_->sum_f16x(rank_, t_.as<float>(), (size_t) nt * E, st_);
    else ts_sum(t_.as<float>(), (size_t) nt * E);
    if (gemm && !last)
        launch_mix<1, false, false, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), V(il + 1, "attn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else
        launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), last ? w_.vec("output_norm.weight") : V(il + 1, "attn_norm.weight"), c.eps, xn_.p,
            (gl_q8_1 *) q8_.p, st_, recs(E, nt));
    cur_ ^= 1;
}

// the final norm's output is in xn_ / q8_ (the last layer's mix used output_norm). lm 1: the last row's logits into row 0;
// lm 2: every row's (host: also copied out). Returns the last row's device logits.
const float * Glimmer::pass_head(int nt, int lm, float * host) {
    if ((rank_ != 0 && !lm_split_) || lm == 0) return logits_.as<float>();
    const int64_t V = v_loc_, Vfull = c0_.n_vocab, ys = c_.n_embd / QK8;
    const gl_q8_1 * q8 = (const gl_q8_1 *) q8_.p;
    float * lg = logits_.as<float>();
    if (lm == 1) {
        mv(*lm_, xn_.as<float>() + (size_t) (nt - 1) * c_.n_embd, q8 + (size_t) (nt - 1) * ys, lg, 1);
        k_gl_softcap<<<(unsigned) ((V + 255) / 256), 256, 0, st_>>>(lg, V, c_.logit_scale, c_.softcap);
        return lg;
    }
    // G9_GL_W4_DISP has launches of up to 32 columns: 25 .. 32 rows that stay on the card go to gl_w4_mv whole (it cuts them)
    const int step = !host && use_w4(*lm_, nt) && gl_w4_disp() ? nb_ : NMAX;
    int m = 0;
    for (int r0 = 0; r0 < nt; r0 += step) {
        m = std::min(step, nt - r0);
        if (!host) lg = logits_.as<float>() + (size_t) r0 * V;   // every row stays (forward_multi: up to nb_ rows)
        mv(*lm_, xn_.as<float>() + (size_t) r0 * c_.n_embd, q8 + (size_t) r0 * ys, lg, m);
        k_gl_softcap<<<(unsigned) ((m * V + 255) / 256), 256, 0, st_>>>(lg, m * V, c_.logit_scale, c_.softcap);
        if (host) {
            if (lm_split_) {
                // Stage into a per-rank host buffer so the two cards never DMA concurrently into overlapping
                // 4 KiB pages of the same pageable destination array.
                std::vector<float> tmp((size_t) m * V);
                G9_CK(hipMemcpyAsync(tmp.data(), lg, (size_t) m * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
                for (int r = 0; r < m; ++r)
                    memcpy(host + (size_t) (r0 + r) * Vfull + v_off_, tmp.data() + (size_t) r * V, (size_t) V * 4);
            } else {
                G9_CK(hipMemcpyAsync(host + (size_t) r0 * V, lg, (size_t) m * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        }
    }
    return lg + (size_t) (m - 1) * V;
}

const float * Glimmer::pass(const float * rows, int nt, int lm, float * host, bool mvp) {
    const GlimmerConfig & c = c_;
    if (nt < 1 || nt > T_) throw std::runtime_error("glimmer: pass of " + std::to_string(nt) + " tokens (1 .. " + std::to_string(T_) + ")");
    if (mvp && (nt > nb_ || lm > 1)) throw std::runtime_error("glimmer: matvec pass of " + std::to_string(nt) + " rows (1 .. " + std::to_string(nb_) + ")");
    const int p0 = n_past_;
    if (p0 + nt > o_.n_ctx) throw std::runtime_error("glimmer: context full (" + std::to_string(o_.n_ctx) + " tokens)");
    // prefill chunks; G9_GL_VERIFY_GEMM: verify too (attention stays attn_dec)
    const bool gemm = !mvp && (nt > NMAX || (vgemm_ > 0 && nt >= vgemm_));
    const bool pf_f16 = pf_f16_ && gemm && nt > NMAX && !Gemm::int8_path(M(0, "attn_q.weight")) &&
                        (int64_t) (c.n_head + c.n_head_kv) * HD <= c.n_ff && c.n_embd <= 2 * c.n_ff;
    if (gemm) gemm_->begin();
    swa_ring(p0, nt);
    if (graph_en_ && !gemm && !host && nt <= NMAX) {
        GlCol16 cv[(NMAX + 15) / 16] = {};
        for (int j = 0; j < nt; ++j) cv[j / 16].c[j % 16] = GlCol{p0 + j, ring_, sel_, 0};
        mnch_[0] = dec_nch(nt, p0, 0);
        mnch_[1] = dec_nch(nt, p0, c.n_swa);
        if (graph_step(rows, nt, lm, cv)) {
            if (tap_on_ && !taps_.empty() && rank_ == 0) {
                tap_n_ = nt; tap_p0_ = p0;
                if (on_tap) on_tap(tapb_.as<float>(), nt, p0);
            }
            return logits_.as<float>() + (lm == 2 ? (size_t) (nt - 1) * v_loc_ : 0);
        }
    }
    upload_rows(rows, nt);
    // x = rms(embd) (no weight); xn = rms(x) * attn_norm of layer 0
    if (pf_f16)
        launch_mix<0, false, true, false>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else if (gemm)
        launch_mix<0, false, false, false>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else
        launch_mix<0, false, false, true>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_, recs(c.n_embd, nt));
    for (int il = 0; il < c.n_layer; ++il) layer(il, nt, p0, gemm, pf_f16);
    if (tap_on_ && !taps_.empty() && (rank_ == 0 || tap_both_)) {
        tap_n_ = nt; tap_p0_ = p0;
        if (on_tap_rank_) on_tap_rank_(rank_, tapb_.as<float>(), nt, p0);
        else if (rank_ == 0 && on_tap) on_tap(tapb_.as<float>(), nt, p0);
    }
    return pass_head(nt, lm, host);
}

// ------------------------------------------------------------------ public passes

const float * Glimmer::decode(int32_t token) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.decode(token); });
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(&token, 1, pin_);
    const float * lg = pass(pin_, 1, 1, nullptr);
    ++n_past_; last_n_ = 0;
    return lg;
}

const float * Glimmer::step_embd(const float * embd) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.step_embd(embd); });
    const float * lg = pass(embd, 1, 1, nullptr);
    ++n_past_; last_n_ = 0;
    return lg;
}

void Glimmer::forward_n(const int32_t * toks, int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_n(toks, n); }); return; }
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: forward_n of 1 .. 24 tokens");
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(toks, n, pin_);
    pass(pin_, n, 2, nullptr);
    last_n_ = n;
}

void Glimmer::forward_n_embd(const float * rows, int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_n_embd(rows, n); }); return; }
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: forward_n of 1 .. 24 rows");
    pass(rows, n, 2, nullptr);
    last_n_ = n;
}

void Glimmer::commit(int a) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.commit(a); }); return; }
    if (a < 0 || a > last_n_) throw std::runtime_error("glimmer: commit " + std::to_string(a) + " of a forward_n of " + std::to_string(last_n_));
    n_past_ += a; last_n_ = 0;
}

// ---- one pass, several sequences

void Glimmer::forward_multi(const MultiSeg * segs, int nseg, const int32_t * toks) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_multi(segs, nseg, toks); }, pipe_in(segs, nseg)); return; }
    int nt = 0;
    uint64_t seen = 0;
    if (nseg < 1) throw std::runtime_error("glimmer: forward_multi without a segment");
    for (int i = 0; i < nseg; ++i) {
        const int sl = segs[i].slot;
        if (sl < 0 || sl >= (int) seqs_.size() || (seen >> sl & 1) || segs[i].n < 1) throw std::runtime_error("glimmer: forward_multi: a bad segment");
        seen |= (uint64_t) 1 << sl;
        if (n_past_of(sl) + segs[i].n > o_.n_ctx) throw std::runtime_error("glimmer: context full (" + std::to_string(o_.n_ctx) + " tokens)");
        nt += segs[i].n;
    }
    if (nt > nb_) throw std::runtime_error("glimmer: forward_multi of " + std::to_string(nt) + " columns (1 .. " + std::to_string(nb_) + ")");
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(toks, nt, pin_);
    pass_multi(segs, nseg, nt);
    mseg_.assign(segs, segs + nseg);
    last_n_ = 0;
}

void Glimmer::commit_multi(const int * a) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.commit_multi(a); }, pipe_in(mseg_.data(), (int) mseg_.size())); return; }
    for (size_t i = 0; i < mseg_.size(); ++i)
        if (a[i] < 0 || a[i] > mseg_[i].n) throw std::runtime_error("glimmer: commit_multi " + std::to_string(a[i]) + " of " + std::to_string(mseg_[i].n) + " columns");
    for (size_t i = 0; i < mseg_.size(); ++i) (mseg_[i].slot == sel_ ? n_past_ : seqs_[(size_t) mseg_[i].slot].n_past) += a[i];
    mseg_.clear();
}

// as pass() on the matvecs, every row's logits; the columns' positions and caches from the tables
void Glimmer::pass_multi(const MultiSeg * segs, int nseg, int nt) {
    const GlimmerConfig & c = c_;
    GlCol16 cv[BMAX / 16] = {};
    mnch_[0] = mnch_[1] = 1;
    for (int i = 0, k = 0; i < nseg; ++i) {
        const int sl = segs[i].slot, p0 = n_past_of(sl);
        const int ring = swa_ring_of(p0, segs[i].n, sl == sel_ ? sbase_ : seqs_[(size_t) sl].sbase);
        mnch_[0] = std::max(mnch_[0], dec_nch(segs[i].n, p0, 0));
        mnch_[1] = std::max(mnch_[1], dec_nch(segs[i].n, p0, c.n_swa));
        for (int j = 0; j < segs[i].n; ++j, ++k) cv[k / 16].c[k % 16] = GlCol{p0 + j, ring, sl, 0};
    }
    if (graph_step(pin_, nt, 2, cv)) {
        tap_n_ = (!tap_on_ || taps_.empty() || rank_ != 0) ? 0 : nt;
        tap_p0_ = -1;
        return;
    }
    if (attn_v2_) {   // k_gl_attn_v2_t's blocks: up to mmr_ neighbouring columns of one segment
        int most = 1;
        for (int i = 0; i < nseg; ++i) most = std::max(most, segs[i].n);
        mmr_ = gl_v2_mr(most);
        mblk_ = 0;
        for (int i = 0, k = 0; i < nseg; k += segs[i++].n)
            for (int j = 0; j < segs[i].n; j += mmr_, ++mblk_)
                cv[mblk_ / 16].c[mblk_ % 16].pad = (k + j) | (k + std::min(j + mmr_, segs[i].n) - 1) << 8;
    }
    struct Off { bool & m; ~Off() { m = false; } } off{multi_};
    multi_ = true;
    for (int k = 0; k < nt; k += 16) k_gl_cols<<<1, 1, 0, st_>>>(cols_.as<GlCol>() + k, cv[k / 16], std::min(16, nt - k));
    upload_rows(pin_, nt);
    launch_mix<0, false, false, true>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
        V(0, "attn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_, recs(c.n_embd, nt));
    for (int il = 0; il < c.n_layer; ++il) layer(il, nt, 0, false, false);
    tap_n_ = (!tap_on_ || taps_.empty() || (rank_ != 0 && !tap_both_)) ? 0 : nt;
    tap_p0_ = -1;   // rows of several sequences: the caller knows which
    pass_head(nt, 2, nullptr);
}

const float * Glimmer::logits_n(int i) const { return logits_.as<float>() + (size_t) i * v_loc_; }

// Pieces of up to 64 tokens, a short follow-up of a chat, are read in passes of NMAX columns, as drafts are checked: the prompt GEMMs
// have a floor of about 0.5 s. With k_gl_w4 the two meet at about 80 tokens with Q4_K_M and at 110 or more with UD-Q4_K_XL (MI50, 7k and
// 29k tokens of context). G9_PF_MIN: another bound.
int Glimmer::pf_min() const {
    if (pf_min_ >= 0) return pf_min_;
    return comm_ || part_ly_ || !use_w4(M(0, "ffn_up.weight"), NMAX) ? NMAX + 1 : 65;
}

// n rows (host): token ids (toks) or embedding rows (rows), in chunks; committed
const float * Glimmer::prefill_any(const int32_t * toks, const float * rows, int n, float * all_logits) {
    if (n < 1) throw std::runtime_error("glimmer: empty prefill");
    const int E = c_.n_embd;
    const int ch = n < pf_min() ? NMAX : pm_;
    const float * lg = nullptr;
    std::vector<float> buf;
    for (int j0 = 0; j0 < n; j0 += ch) {
        const int nt = std::min(ch, n - j0);
        const float * r;
        if (toks) {
            G9_CK(hipEventSynchronize(pin_ev_));
            embed_host(toks + j0, nt, pin_);
            r = pin_;
        } else r = rows + (size_t) j0 * E;
        const bool lastc = j0 + nt == n;
        lg = pass(r, nt, all_logits ? 2 : lastc ? 1 : 0, all_logits ? all_logits + (size_t) j0 * c0_.n_vocab : nullptr);
        n_past_ += nt;
    }
    last_n_ = 0;
    return lg;
}

const float * Glimmer::prefill(const int32_t * toks, int n, float * all_logits) {
    if (pipe_min_ > 0 && !all_logits && ts_fan()) {   // all but the last chunk (its logits are the call's) through the pipeline
        const int d = pipe_feed(toks, n, 0, false);
        toks += d; n -= d;
    }
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.prefill(toks, n, (r.rank_ == 0 || r.lm_split_) ? all_logits : nullptr); });
    return prefill_any(toks, nullptr, n, all_logits);
}

const float * Glimmer::prefill_embd(const float * rows, int n, float * all_logits) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.prefill_embd(rows, n, (r.rank_ == 0 || r.lm_split_) ? all_logits : nullptr); });
    return prefill_any(nullptr, rows, n, all_logits);
}

// ------------------------------------------------------------------ logits out

void Glimmer::row_to_host(const float * row, float * out) const {
    if (lm_split_ && ts_ && !ts_->inside && row >= logits_.as<float>() && row < logits_.as<float>() + (size_t) nb_ * v_loc_) {
        const int row_idx = (int) ((row - logits_.as<float>()) / v_loc_);
        GlTsGroup & g = *ts_;
        const Glimmer * p = g.peer.get();
        std::vector<float> tmp((size_t) v_loc_);   // stage rank 1 so the cards never DMA concurrently into overlapping host pages
        g.worker->post([p, row_idx, &tmp] {
            G9_CK(hipMemcpyAsync(tmp.data(), p->logits_n(row_idx), (size_t) p->v_loc_ * 4, hipMemcpyDeviceToHost, p->st_));
            G9_CK(hipStreamSynchronize(p->st_));
        });
        G9_CK(hipSetDevice(dev_));
        G9_CK(hipMemcpyAsync(out, logits_n(row_idx), (size_t) v_loc_ * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        if (std::exception_ptr e = g.worker->wait()) std::rethrow_exception(e);
        memcpy(out + p->v_off_, tmp.data(), (size_t) p->v_loc_ * 4);
        return;
    }
    G9_CK(hipMemcpyAsync(out, row, (size_t) v_loc_ * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

void Glimmer::argmax_local(int n, int32_t * ids, float * vals) {
    k_gl_argmax<<<n, 1024, 0, st_>>>(logits_.as<float>(), v_loc_, (int) v_off_, amax_.as<int>(), vals ? amax_val_.as<float>() : nullptr);
    G9_CK(hipMemcpyAsync(amax_h_, amax_.p, (size_t) n * 4, hipMemcpyDeviceToHost, st_));
    if (vals) G9_CK(hipMemcpyAsync(amax_val_h_, amax_val_.p, (size_t) n * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    for (int i = 0; i < n; ++i) {
        ids[i] = amax_h_[i];
        if (vals) vals[i] = amax_val_h_[i];
    }
}

void Glimmer::argmax_rows(int n, int32_t * ids) {
    if (n < 1 || n > nb_) throw std::runtime_error("glimmer: argmax_rows of 1 .. " + std::to_string(nb_) + " rows");
    if (lm_split_ && ts_fan()) {
        int32_t id[2][BMAX];
        float v[2][BMAX];
        ts_run([&](Glimmer & r) { r.argmax_local(n, id[r.rank_], v[r.rank_]); }, 0);
        for (int i = 0; i < n; ++i) {
            const int b = (v[1][i] > v[0][i] || (v[1][i] == v[0][i] && id[1][i] < id[0][i])) ? 1 : 0;
            ids[i] = id[b][i];
        }
        return;
    }
    argmax_local(n, ids, nullptr);
}

void Glimmer::topk_local(const float * src, int nrows, int K, int32_t * ids, float * vals) {
    const int V = (int) v_loc_;
    const int nb = tk_nb_, m = nb * K;
    const int64_t p1s = (int64_t) nb * 64;
    float * cv = tkv_.as<float>();
    int * ci = tki_.as<int>();
    float * fv = cv + (size_t) NMAX * p1s;
    int * fi = ci + (size_t) NMAX * p1s;
    k_gl_topk<4><<<dim3((unsigned) nb, (unsigned) nrows), 1024, 0, st_>>>(src, nullptr, V, V, (int) v_off_, K, cv, ci, p1s);
    if (m <= 4096)
        k_gl_topk<4><<<dim3(1, (unsigned) nrows), 1024, 0, st_>>>(cv, ci, p1s, m, 0, K, fv, fi, K);
    else
        k_gl_topk<16><<<dim3(1, (unsigned) nrows), 1024, 0, st_>>>(cv, ci, p1s, m, 0, K, fv, fi, K);
    const size_t bytes = (size_t) nrows * K * 4;
    G9_CK(hipMemcpyAsync(tkv_h_, fv, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(tki_h_, fi, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    memcpy(vals, tkv_h_, bytes);
    memcpy(ids, tki_h_, bytes);
}

void Glimmer::topk_rows(const float * src, int nrows, int K, int32_t * ids, float * vals) {
    if (K < 1 || K > 64) throw std::runtime_error("glimmer: top-k of 1 .. 64");
    if (nrows < 1) return;
    if (nrows > NMAX) {
        const int64_t stride = v_loc_;
        for (int r = 0; r < nrows; r += NMAX) {
            const int m = std::min(NMAX, nrows - r);
            topk_rows(src + (size_t) r * stride, m, K, ids + (size_t) r * K, vals + (size_t) r * K);
        }
        return;
    }
    if (lm_split_ && ts_fan() && src >= logits_.as<float>() && src < logits_.as<float>() + (size_t) nb_ * v_loc_) {
        const int row0 = (int) ((src - logits_.as<float>()) / v_loc_);
        const size_t m = (size_t) nrows * K;
        std::vector<int32_t> id(2 * m);
        std::vector<float> v(2 * m);
        ts_run([&](Glimmer & r) { r.topk_local(r.logits_n(row0), nrows, K, id.data() + (size_t) r.rank_ * m, v.data() + (size_t) r.rank_ * m); }, 0);
        for (int row = 0; row < nrows; ++row) {   // merge the two ranks' sorted lists (largest first, lower id on ties)
            size_t a = (size_t) row * K, b = m + (size_t) row * K;
            const size_t ea = a + K, eb = b + K;
            for (int k = 0; k < K; ++k) {
                const bool take_a = b >= eb || (a < ea && (v[a] > v[b] || (v[a] == v[b] && id[a] < id[b])));
                const size_t pick = take_a ? a++ : b++;
                ids[row * K + k] = id[pick];
                vals[row * K + k] = v[pick];
            }
        }
        return;
    }
    topk_local(src, nrows, K, ids, vals);
}

void Glimmer::topk_to_host(int K, int32_t * ids, float * vals) { topk_rows(logits_.as<float>(), 1, K, ids, vals); }

void Glimmer::lm_head_local(const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st) {
    if (!lm_) throw std::runtime_error("glimmer: lm_head_local on a rank without the lm head");
    if (n < 1) return;
    if (!st) st = st_;
    const int64_t E = c0_.n_embd, V = v_loc_;
    if (ld <= 0) ld = V;
    if (!lm_->quant()) { mv_f32(*lm_, 0, d_h, E, d_out, ld, n, st); return; }
    if (!hq8) {
        if (n > lmq8_rows_) { lmq8_.alloc((size_t) n * q8_bytes(E)); lmq8_rows_ = n; }
        quantize_q8_1(d_h, lmq8_.p, E, n, st);
        hq8 = lmq8_.p;
    }
    if (use_w4(*lm_, n)) {   // the head read once for up to 16 rows (mv_q8: 4 ROW columns a pass)
        const DevMat * w1 = lm_;
        gl_w4_mv(&w1, 1, hq8, &d_out, &ld, n, st, lmw4y_);
        return;
    }
    mv_q8(*lm_, 0, hq8, E / QK8, d_out, ld, n, st);
}

// Each card reaches the other's memory. If not, or with G9_RS_P2P=0 (as the text engine's exchanges): host memory, and no peer copy
// at all, as those fault on a machine where only one card has a large BAR
static bool cards_reach(int a, int b) {
    if (env_int("G9_RS_P2P", 2) <= 0) return false;
    const int dev[2] = {a, b};
    for (int r = 0; r < 2; ++r) {
        int can = 0;
        if (hipDeviceCanAccessPeer(&can, dev[r], dev[r ^ 1]) != hipSuccess || !can) { (void) hipGetLastError(); return false; }
    }
    int cur = 0;
    G9_CK(hipGetDevice(&cur));
    bool ok = true;
    for (int r = 0; r < 2 && ok; ++r) {
        G9_CK(hipSetDevice(dev[r]));
        const hipError_t e = hipDeviceEnablePeerAccess(dev[r ^ 1], 0);
        (void) hipGetLastError();
        ok = e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled;
    }
    G9_CK(hipSetDevice(cur));
    return ok;
}

void Glimmer::lm_head_raw(const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st) {
    if (rank_ != 0 || !lm_) throw std::runtime_error("glimmer: lm_head_raw on a rank without the lm head");
    if (n < 1) return;
    if (!st) st = st_;
    const int64_t E = c0_.n_embd, V = c0_.n_vocab;
    if (ld <= 0) ld = V;
    if (!lm_split_) {
        lm_head_local(d_h, hq8, n, d_out, ld, st);
        return;
    }
    // output.weight is split across both cards, while the caller (e.g. single-card DFlash-2) expects full [n][V] on card 0:
    // run both halves in parallel and copy rank 1's columns into d_out + v_off_. lm_hop_: the cards do not both reach each
    // other's memory, so the input rows and rank 1's columns go through pinned host memory (lmh_: input, then output).
    G9_CK(hipSetDevice(dev_));
    const bool quant = lm_->quant();
    if (quant && !hq8) {
        if (n > lmq8_rows_) { lmq8_.alloc((size_t) n * q8_bytes(E)); lmq8_rows_ = n; }
        quantize_q8_1(d_h, lmq8_.p, E, n, st);
        hq8 = lmq8_.p;
    }
    const size_t in_bytes = quant ? (size_t) n * q8_bytes(E) : (size_t) n * E * 4, out_bytes = (size_t) n * ts_->peer->v_loc_ * 4;
    const void * in = quant ? hq8 : (const void *) d_h;
    if (lm_hop_ < 0) lm_hop_ = ts_->peer->dev_ != dev_ && !cards_reach(dev_, ts_->peer->dev_);
    if (lm_hop_) {
        if (lmh_in_n_ < in_bytes || lmh_out_n_ < out_bytes) {
            G9_CK(hipStreamSynchronize(st));   // the last call's copies out of the old buffers
            for (void * p : {lmh_in_, lmh_out_}) if (p) (void) hipHostFree(p);
            lmh_in_ = lmh_out_ = nullptr;
            G9_CK(hipHostMalloc(&lmh_in_, in_bytes, hipHostMallocPortable));
            G9_CK(hipHostMalloc(&lmh_out_, out_bytes, hipHostMallocPortable));
            lmh_in_n_ = in_bytes; lmh_out_n_ = out_bytes;
        }
        G9_CK(hipMemcpyAsync(lmh_in_, in, in_bytes, hipMemcpyDeviceToHost, st));
    }
    G9_CK(hipEventRecord(lm_ev_, st));
    ts_run([&](Glimmer & p) {
        if (p.rank_ == 0) { lm_head_local(d_h, hq8, n, d_out, ld, st); return; }
        G9_CK(hipStreamWaitEvent(p.st_, lm_ev_, 0));
        if (p.lmraw_.n < out_bytes) p.lmraw_.alloc(out_bytes);
        DevBuf & to = quant ? p.lmq8_ : p.lmf32_;
        if (to.n < in_bytes) { to.alloc(in_bytes); if (quant) p.lmq8_rows_ = n; }
        if (lm_hop_)                G9_CK(hipMemcpyAsync(to.p, lmh_in_, in_bytes, hipMemcpyHostToDevice, p.st_));
        else if (p.dev_ == dev_)    G9_CK(hipMemcpyAsync(to.p, in, in_bytes, hipMemcpyDeviceToDevice, p.st_));
        else                        G9_CK(hipMemcpyPeerAsync(to.p, p.dev_, in, dev_, in_bytes, p.st_));
        p.lm_head_local(quant ? nullptr : to.as<float>(), quant ? to.p : nullptr, n, p.lmraw_.as<float>(), p.v_loc_, p.st_);
        if (lm_hop_) G9_CK(hipMemcpyAsync(lmh_out_, p.lmraw_.p, out_bytes, hipMemcpyDeviceToHost, p.st_));
        G9_CK(hipEventRecord(p.lm_ev_, p.st_));
    }, 0);
    const Glimmer & p = *ts_->peer;
    G9_CK(hipStreamWaitEvent(st, p.lm_ev_, 0));
    G9_CK(hipMemcpy2DAsync(d_out + p.v_off_, (size_t) ld * 4, lm_hop_ ? lmh_out_ : p.lmraw_.p, (size_t) p.v_loc_ * 4, (size_t) p.v_loc_ * 4, n,
                           lm_hop_ ? hipMemcpyHostToDevice : hipMemcpyDefault, st));
}

#include "glimmer_vision_gpu.inc"   // the vision tower on a card (G9_VISION_GPU)

} // namespace g9
