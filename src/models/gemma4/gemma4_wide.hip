// A prompt pass's attention. 64 rows (a wave; row: a token's q head) go together over the keys they can see: a strip. The matmuls are
// dot2's: fp16 in, sums in fp32. rocBLAS also adds in fp16, which cost this model more accuracy than all its other roundings, and
// for a window of 1,024 keys it ran at a quarter of the card's rate, over a rectangle a fifth of which the mask takes away again.
#include "gemma4_wide.h"
#include <algorithm>

namespace g9 {
namespace {
constexpr int ROWS = 64, TILE = 32, WAVES = 4, BAND = 512, SPAN = 1024;   // BAND, SPAN: tokens and keys whose scores are in memory together
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef int i4v __attribute__((ext_vector_type(4)));
struct Strip { int k0, n; };   // its first key, a multiple of TILE, and its tiles
struct State { float m, d, a, b; };   // a row's keys so far: the largest score, the sum of exp(score - m); then the weights of out and of this launch's sums
struct Job {   // a band of tokens over some keys
    int nt, hd, group, kv_heads, window, at, top;   // at: token 0's key; top: the last key for every row, or -1
    int strips, span, tiles;                        // span: the first of SPAN keys, or -1: each strip's own window. tiles: of a strip at most
    __host__ __device__ __forceinline__ int tok() const { return ROWS / group; }
    __host__ __device__ __forceinline__ Strip strip(int s) const {
        const int t = at + s * tok(), from = window && t >= window ? t - window + 1 : 0, last = at + nt - 1, own = t + tok() - 1;
        const int k0 = span >= 0 ? span : from / TILE * TILE, end = (top >= 0 ? top : own < last ? own : last) + 1, e = span >= 0 && end > span + SPAN ? span + SPAN : end;
        return {k0, e > k0 ? (e - k0 + TILE - 1) / TILE : 0};
    }
};

// q rows -> A [kv][strip][hd / 8][64 rows][8 values]
__global__ void k_g4_w_q(half8 * __restrict__ A, const float * __restrict__ q, Job j) {
    const int g = blockIdx.x, s = blockIdx.y, kv = blockIdx.z, r = threadIdx.x, t = min(s * j.tok() + r / j.group, j.nt - 1);
    const float * in = q + (((size_t) t * j.kv_heads + kv) * j.group + r % j.group) * j.hd + g * 8;
    half8 x;
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = (_Float16) in[i];
    A[(((size_t) kv * j.strips + s) * (j.hd / 8) + g) * ROWS + r] = x;
}
// v [keys][ldk] -> T [values][ldt], zeros behind the last key
__global__ void k_g4_w_v(half8 * __restrict__ T, const _Float16 * __restrict__ v, int keys, int ldk, int ldt) {
    const int d = blockIdx.x * 64 + threadIdx.x, k = blockIdx.y * 8;
    half8 x;
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = k + i < keys ? v[(size_t) (k + i) * ldk + d] : (_Float16) 0;
    T[((size_t) d * ldt + k) / 8] = x;
}
#include "gemma4_asm.inc"
// acc[c] = A's row (lane) . B's row c over steps x 32 values. A [steps x 4][64][8 values]; B's rows are ldb values apart
__device__ __forceinline__ void dot2(float (&acc)[32], const half8 * A, const _Float16 * B, int ldb, int steps) {
    const uint64_t wa = (uint64_t) (uintptr_t) A, yq = (uint64_t) (uintptr_t) B;
    const i4v rw = {(int) (uint32_t) wa, (int) (uint32_t) (wa >> 32), -1, 0x00020000};   // raw buffer resource (gfx9)
    uint32_t sw = 0, cnt = steps, ko, oq, od;
    const uint32_t swl = (steps - 1) * 4096, wo = threadIdx.x % 64 * 16, ys = ldb * 2;
#ifdef __HIP_DEVICE_COMPILE__
    G4_DOT2_ASM(acc);
#endif
}
#define WAVE __launch_bounds__(64 * WAVES) __attribute__((amdgpu_waves_per_eu(3, 3), amdgpu_num_vgpr(84)))
// S [kv][strip][keys from its k0][64 rows] = q . k. A wave: a strip and a tile of keys; a block: four strips, the same keys
__global__ void WAVE k_g4_w_scores(float * __restrict__ S, const half8 * __restrict__ A, const _Float16 * __restrict__ k, int ldk, Job j) {
    const int lane = threadIdx.x % 64, s0 = blockIdx.y * WAVES, s = s0 + __builtin_amdgcn_readfirstlane(threadIdx.x / 64), kv = blockIdx.z;
    if (s >= j.strips) return;
    const Strip me = j.strip(s);
    const int c0 = (j.strip(s0).k0 - me.k0) / TILE + blockIdx.x;
    if (c0 < 0 || c0 >= me.n) return;
    float acc[32] = {};
    const size_t i = (size_t) kv * j.strips + s;
    dot2(acc, A + i * (j.hd / 8) * ROWS, k + (size_t) (me.k0 + c0 * TILE) * ldk + kv * j.hd, ldk, j.hd / 32);
    float * o = S + ((i * j.tiles + c0) * TILE) * ROWS + lane;
#pragma unroll
    for (int c = 0; c < 32; ++c) o[c * ROWS] = acc[c];
}
// P [kv][strip][keys / 8][64 rows][8 keys] = exp(S - the row's largest), 0 for a key the row does not see
__global__ void __launch_bounds__(64 * WAVES) k_g4_w_exp(half8 * __restrict__ P, State * __restrict__ state, const float * __restrict__ S, Job j, bool start) {
    __shared__ float part[WAVES][64];
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64, s = blockIdx.x, kv = blockIdx.y;
    const Strip me = j.strip(s);
    const int own = j.at + s * j.tok() + lane / j.group, end = (j.top >= 0 ? j.top : own) - me.k0, lo = j.window ? own - j.window - me.k0 : -1;   // keys lo < i <= end, from k0
    const size_t at = (size_t) kv * j.strips + s;
    const float * in = S + at * j.tiles * TILE * ROWS + lane;
    half8 * out = P + at * j.tiles * (TILE / 8) * ROWS + lane;
    float m = -INFINITY, d = 0;
    for (int g = wave; g < me.n * (TILE / 8); g += WAVES) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = in[(size_t) (g * 8 + u) * ROWS];
#pragma unroll
        for (int u = 0; u < 8; ++u) if (g * 8 + u > lo && g * 8 + u <= end) m = fmaxf(m, v[u]);
    }
    part[wave][lane] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < WAVES; ++w) m = fmaxf(m, part[w][lane]);
    __syncthreads();
    for (int g = wave; g < me.n * (TILE / 8); g += WAVES) {
        float v[8];
        half8 p;
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = in[(size_t) (g * 8 + u) * ROWS];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float x = g * 8 + u > lo && g * 8 + u <= end ? expf(v[u] - m) : 0.0f;
            d += x;
            p[u] = (_Float16) x;
        }
        out[(size_t) g * ROWS] = p;
    }
    part[wave][lane] = d;
    __syncthreads();
    if (wave) return;
    d = 0;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) d += part[w][lane];
    State & st = state[at * ROWS + lane];
    if (start) st = {m, d, 0, d > 0 ? 1 / d : 0};
    else if (d == 0) { st.a = 1; st.b = 0; }   // none of these keys
    else {
        const float top = fmaxf(m, st.m), was = st.d * expf(st.m - top), now = d * expf(m - top), all = was + now;
        st = {top, all, was / all, now / (all * d)};
    }
}
// out = out a + P . v b. A wave: a strip and 32 of a head's values; a block: four strips, the same values
__global__ void WAVE k_g4_w_values(float * __restrict__ out, const half8 * __restrict__ P, const State * __restrict__ state, const _Float16 * __restrict__ T, int ldt, Job j) {
    const int lane = threadIdx.x % 64, s = blockIdx.y * WAVES + __builtin_amdgcn_readfirstlane(threadIdx.x / 64), kv = blockIdx.z, d0 = blockIdx.x * 32;
    if (s >= j.strips) return;
    const Strip me = j.strip(s);
    if (!me.n) return;
    float acc[32] = {};
    const size_t at = (size_t) kv * j.strips + s;
    dot2(acc, P + at * j.tiles * (TILE / 8) * ROWS, T + (size_t) (kv * j.hd + d0) * ldt + (j.span >= 0 ? 0 : me.k0), ldt, me.n);
    const int t = s * j.tok() + lane / j.group;
    if (t >= j.nt) return;
    const float a = state[at * ROWS + lane].a, b = state[at * ROWS + lane].b;
    float * o = out + (((size_t) t * j.kv_heads + kv) * j.group + lane % j.group) * j.hd + d0;
    if (a == 0)   // an old pass's numbers are in out
#pragma unroll
        for (int c = 0; c < 32; ++c) o[c] = acc[c] * b;
    else if (b != 0)
#pragma unroll
        for (int c = 0; c < 32; ++c) o[c] = fmaf(o[c], a, acc[c] * b);
}
struct Places { size_t A, T, S, P, state, end; int tiles, ldt; };
Places places(int nt, int hd, int group, int kv_heads, int window) {
    Places p{};
    const int tok = ROWS / group;
    p.tiles = std::max(SPAN / TILE, window ? (window + tok + 2 * (TILE - 1)) / TILE : 0);   // a window of keys, wherever it starts
    p.ldt = std::max(SPAN, window + nt) / 64 * 64 + 96;   // not a multiple of 2 KB
    const size_t n = (size_t) kv_heads * ((std::min(nt, BAND) + tok - 1) / tok) * ROWS, k = (size_t) p.tiles * TILE;
    size_t o = 0;
    auto take = [&](size_t & at, size_t b) { at = o; o += (b + 255) / 256 * 256; };
    take(p.A, n * hd * 2);
    take(p.T, (size_t) kv_heads * hd * p.ldt * 2);
    take(p.S, n * k * 4);
    take(p.P, n * k * 2);
    take(p.state, n * sizeof(State));
    p.end = o;
    return p;
}
} // namespace

size_t WideAttention::bytes(int nt, int hd, int group, int kv_heads, int window) { return places(nt, hd, group, kv_heads, window).end; }
void WideAttention::run(const float * q, const __half * k, const __half * v, float * out, void * tmp, hipStream_t st) const {
    const Places p = places(nt, hd, group, kv_heads, window);
    char * b = (char *) tmp;
    half8 * A = (half8 *) (b + p.A), * T = (half8 *) (b + p.T), * P = (half8 *) (b + p.P);
    float * S = (float *) (b + p.S);
    State * state = (State *) (b + p.state);
    const _Float16 * K = (const _Float16 *) k, * V = (const _Float16 *) v;
    const int keys = first + nt, tok = ROWS / group;
    const bool slide = window && !whole;   // every strip's keys in one go
    auto turn = [&](int from, int n) { k_g4_w_v<<<dim3(kv_heads * hd / 64, (n + TILE - 1) / TILE * TILE / 8), 64, 0, st>>>(T, V + (size_t) from * ldk, n, ldk, p.ldt); };
    if (slide) turn(0, keys);
    for (int t = 0; t < nt; t += BAND) {
        Job j{std::min(BAND, nt - t), hd, group, kv_heads, window, first + t, whole ? keys - 1 : -1, 0, -1, p.tiles};
        j.strips = (j.nt + tok - 1) / tok;
        const int blocks = (j.strips + WAVES - 1) / WAVES, end = whole ? keys : j.at + j.nt;
        const float * qt = q + (size_t) t * group * kv_heads * hd;
        float * ot = out + (size_t) t * group * kv_heads * hd;
        k_g4_w_q<<<dim3(hd / 8, j.strips, kv_heads), 64, 0, st>>>(A, qt, j);
        const int from = slide ? 0 : window ? std::max(0, j.at - window + 1) / SPAN * SPAN : 0;
        for (int span = from; span < end; span += slide ? end : SPAN) {
            if (!slide) { j.span = span; turn(span, std::min(SPAN, end - span)); }
            int wide = 0;   // tiles between a block's first key and its last
            for (int s = 0; s < j.strips; ++s) { const Strip a = j.strip(s / WAVES * WAVES), c = j.strip(s); wide = std::max(wide, (c.k0 - a.k0) / TILE + c.n); }
            k_g4_w_scores<<<dim3(wide, blocks, kv_heads), 64 * WAVES, 0, st>>>(S, A, K, ldk, j);
            k_g4_w_exp<<<dim3(j.strips, kv_heads), 64 * WAVES, 0, st>>>(P, state, S, j, span == from);
            k_g4_w_values<<<dim3(hd / 32, blocks, kv_heads), 64 * WAVES, 0, st>>>(ot, P, state, (const _Float16 *) T, p.ldt, j);
        }
    }
}
} // namespace g9
