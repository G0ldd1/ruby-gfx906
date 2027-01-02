#include "dory2.h"
#include "device.h"
#include "dgraph.h"
#include "gemm.h"
#include "model.h"
#include "repack.h"
#include "mv.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

namespace g9 {
namespace {

constexpr int D = Dory2::width, FF = 4 * D, V = Dory2::vocab;
constexpr int HV = 96, DV = 32, HK = 8, DK = 64, STEPS = 3;          // GDP: value heads x width, key heads x width, writes a token
constexpr int N_V = STEPS * D, N_K = STEPS * HK * DK, N_Q = HK * DK;
constexpr int O_K = N_V, O_Q = O_K + N_K, CONV = O_Q + N_Q;          // v, k, q go through the convolution
constexpr int O_Z = CONV, O_B = O_Z + D, O_A = O_B + STEPS * HV, IN = O_A + HV;
constexpr int PART_N[6] = {N_V, N_K, N_Q, D, STEPS * HV, HV};         // v, k, q, z, b, a
// Where the six parts of a GDP layer's input lie. Parts whose matrices have one type come from one joined matrix: row t of n of part
// p begins at n start[p] + off[p] + t ld[p].
struct Parts {
    int start[6], off[6], ld[6];
    __host__ __device__ size_t at(int p, int n, int t) const { return (size_t) n * start[p] + off[p] + (size_t) t * ld[p]; }
};
constexpr int STATE = HV * DV * DK, CELL = STATE + 3 * CONV;         // floats of one GDP visit
constexpr int QH = 24, KH = 8, HD = 128, KV = KH * HD;               // attention
constexpr int RANK = 256;
constexpr int MV_ROWS = Dory2::max_rows;
constexpr int GL = 3, GR = Dory2::guesses + 1, GFF = 6144, GRP = 96, RK = 128, TAPS = 5, TAP = TAPS * D;   // the guesser: layers, rows of its block
constexpr int GROUPS = 512, CAND = 16;
constexpr int QB = 36;                                               // bytes of 32 packed activations

constexpr char PATTERN[] = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";
constexpr int N_IN = 14, N_LOOP = 24, N_OUT = 14, N_LAYER = 52;
static_assert(sizeof(PATTERN) == N_LAYER + 1);

// One row of a pass. first: the row its run begins at. src: the state the run starts from; dst: where the state after this row goes, or -1.
// lo, end: the positions attention reads.
struct Row { int tok, slot, pos, first, n, src, dst, lo, end, pad[3]; };
struct Rows { Row r[MV_ROWS]; };

struct Q8 { __half2 ds; int8_t q[32]; };
static_assert(sizeof(Q8) == QB);

#define UNIFORM __attribute__((address_space(4)))   // constant memory: uniform reads become scalar loads

template <int C> __device__ __forceinline__ float dpp(float v) {
#ifdef __HIP_DEVICE_COMPILE__
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), C, 0xF, 0xF, false));
#else
    return v;
#endif
}
template <int C> __device__ __forceinline__ int dpp(int v) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_mov_dpp(v, C, 0xF, 0xF, false);
#else
    return v;
#endif
}
__device__ __forceinline__ float lane_at(float v, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), lane));
#else
    return v;
#endif
}
struct Add { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };
struct Max { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };
// over a row of 16 lanes, and over the wave
template <class T, class F> __device__ __forceinline__ T fold16(T a, F f) {
    a = f(a, dpp<0xB1>(a));
    a = f(a, dpp<0x4E>(a));
    a = f(a, dpp<0x141>(a));
    return f(a, dpp<0x128>(a));
}
template <class F> __device__ __forceinline__ float fold64(float a, F f) {
    a = fold16(a, f);
    return f(f(lane_at(a, 0), lane_at(a, 16)), f(lane_at(a, 32), lane_at(a, 48)));
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

// v of 32 neighbouring lanes, as quantize_q8_1 packs it: i is the value's place in the row
__device__ __forceinline__ void pack32(Q8 * out, int i, float v) {
    float m = fold16(fabsf(v), Max());
    m = fmaxf(m, __shfl_xor(m, 16, 32));
    const float d = m / 127.f;
    const int q = m ? (int) roundf(v / d) : 0;
    int n = q;
    n += dpp<0xB1>(n);
    n += dpp<0x4E>(n);
    n += dpp<0x141>(n);
    n += dpp<0x128>(n);
    n += __shfl_xor(n, 16, 32);
    out[i / 32].q[i % 32] = q;
    if (!(i % 32)) out[i / 32].ds = make_half2(d, d * n);
}

__global__ void set_rows(Row * dst, Rows v, int n) {
    if ((int) threadIdx.x < n) dst[threadIdx.x] = v.r[threadIdx.x];
}
// the rows of a prompt pass: one run
__global__ void prompt_rows(Row * dst, const int * tok, int slot, int pos, int n, int src, int out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = {tok[i], slot, pos + i, 0, n, src, i == n - 1 ? out : -1, 0, pos + i + 1, {}};
}

__device__ float half_at(const uint8_t * p) { return __half2float(*(const __half *) p); }
// weight i of a row in the file's own layout
__device__ float weight(const uint8_t * w, int type, int i) {
    if (type == GGML_TYPE_F16) return __half2float(((const __half *) w)[i]);
    if (type == GGML_TYPE_BF16) return __uint_as_float((uint32_t) ((const uint16_t *) w)[i] << 16);
    if (type == GGML_TYPE_Q8_0) {
        const uint8_t * b = w + i / 32 * 34;
        return half_at(b) * (int8_t) b[2 + i % 32];
    }
    const int j = i % 256, k = i % 32;
    if (type == GGML_TYPE_Q6_K) {
        const uint8_t * b = w + i / 256 * 210;
        const int lo = b[j / 128 * 64 + j % 64] >> (4 * (j / 64 % 2)) & 15, hi = b[128 + j / 128 * 32 + k] >> (2 * (j / 32 % 4)) & 3;
        return half_at(b + 208) * (int8_t) b[192 + j / 16] * (lo + 16 * hi - 32);
    }
    const bool five = type == GGML_TYPE_Q5_K;   // else Q4_K
    const uint8_t * b = w + i / 256 * (five ? 176 : 144), * s = b + 4;
    const int g = j / 32;
    const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | (s[g - 4] >> 6) << 4;
    const int low = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | (s[g] >> 6) << 4;
    int q = b[(five ? 48 : 16) + j / 64 * 32 + k] >> (4 * (g % 2)) & 15;
    if (five) q += (b[16 + k] >> g & 1) * 16;
    return half_at(b) * scale * q - half_at(b + 2) * low;
}
bool embed_type(ggml_type t) {
    return t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q4_K;
}
__global__ void embed(float * x, const uint8_t * w, int type, size_t row_bytes, const Row * rows) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    x[(size_t) blockIdx.y * D + i] = weight(w + rows[blockIdx.y].tok * row_bytes, type, i);
}

// What lies between two matrices that change layers, a block a row: the last mixer's output z joins the residual x (x += gate z; z
// null: nothing to add; tap: a copy of the sum for the guesser), then y = norm(x) w + b, packed as well when q is given.
constexpr int BT = 1024, BM = D / BT;
__global__ void __launch_bounds__(BT) between(float * __restrict__ x, const float * __restrict__ z, const float * __restrict__ gate, const float * __restrict__ w,
                                              const float * __restrict__ b, float * __restrict__ y, Q8 * __restrict__ q, float * __restrict__ tap) {
    __shared__ float part[BT / 64];
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    const bool copy = tap;
    x += row * D; y += row * D;
    if (copy) tap += row * TAP;
    float v[BM], a = 0;
#pragma unroll
    for (int k = 0; k < BM; ++k) v[k] = x[t + k * BT];
    if (z) {
        z += row * D;
#pragma unroll
        for (int k = 0; k < BM; ++k) {
            v[k] = fmaf(z[t + k * BT], gate[t + k * BT], v[k]);
            x[t + k * BT] = v[k];
            if (copy) tap[t + k * BT] = v[k];
        }
    }
#pragma unroll
    for (int k = 0; k < BM; ++k) a = fmaf(v[k], v[k], a);
    a = fold64(a, Add());
    if (!(t % 64)) part[t / 64] = a;
    __syncthreads();
    a = 0;
#pragma unroll
    for (int k = 0; k < BT / 64; ++k) a += part[k];
    const float s = rsqrtf(a / D + 1e-5f);
#pragma unroll
    for (int k = 0; k < BM; ++k) {
        const int i = t + k * BT;
        const float u = fmaf(v[k] * s, w[i], b[i]);
        y[i] = u;
        if (q) pack32(q + row * (D / 32), i, u);
    }
}
// the input layers' end: x + gate z, twice
__global__ void add_two(const float * __restrict__ x, const float * __restrict__ z, const float * __restrict__ gate, float * __restrict__ h, float * __restrict__ state, float * __restrict__ tap) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t at = (size_t) blockIdx.y * D + i;
    const float v = fmaf(z[at], gate[i], x[at]);
    h[at] = state[at] = v;
    if (tap) tap[(size_t) blockIdx.y * TAP + i] = v;
}
// the adapter: t = r (down y), then y += up t
__global__ void scale(float * t, const float * r) {
    const int i = threadIdx.x;
    t[(size_t) blockIdx.x * RANK + i] *= r[i];
}
// The same for the few rows of a step, in two launches: its matrices as bytes, laid out for these kernels (pack_adapter).
// down: a group makes ADG of the RANK sums; lane l reads places l + 256 k. A scale for 256 places.
constexpr int ADG = 4, ADK = D / 256;
__global__ void __launch_bounds__(256) adapt_down(const float * __restrict__ y, const int * __restrict__ w, const UNIFORM float * __restrict__ scales, const float * __restrict__ r,
                                                  float * __restrict__ t) {
    __shared__ float part[4][ADG];
    const int l = threadIdx.x, g = blockIdx.x;
    y += (size_t) blockIdx.y * D; w += g * ADK / 4 * ADG * 256; scales += g * ADK * ADG;
    float v[ADK];
#pragma unroll
    for (int k = 0; k < ADK; ++k) v[k] = y[l + 256 * k];
#pragma unroll
    for (int a = 0; a < ADG; ++a) {
        float sum = 0;
#pragma unroll
        for (int k = 0; k < ADK; ++k) {
            const int b = w[(k / 4 * ADG + a) * 256 + l];
            sum = fmaf(v[k] * scales[k * ADG + a], (float) (int8_t) (b >> (8 * (k % 4))), sum);
        }
        sum = fold64(sum, Add());
        if (!(l % 64)) part[l / 64][a] = sum;
    }
    __syncthreads();
    if (l < ADG) t[(size_t) blockIdx.y * RANK + g * ADG + l] = (part[0][l] + part[1][l] + part[2][l] + part[3][l]) * r[g * ADG + l];
}
// up: 64 places a group, wave m takes t[64 m ..]
__global__ void __launch_bounds__(256) adapt_up(const float * __restrict__ t, const int * __restrict__ w, const float * __restrict__ scales, float * __restrict__ y, Q8 * __restrict__ q) {
    __shared__ float part[4][64];
    const int l = threadIdx.x % 64, g = blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
    const int m = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
#else
    const int m = 0;
#endif
    const UNIFORM float * in = (const UNIFORM float *) (t + (size_t) blockIdx.y * RANK + 64 * m);
    w += (g * 4 + m) * 16 * 64;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int b = w[k * 64 + l];
#pragma unroll
        for (int i = 0; i < 4; ++i) sum = fmaf(in[4 * k + i], (float) (int8_t) (b >> (8 * i)), sum);
    }
    part[m][l] = sum * scales[(g * 4 + m) * 64 + l];
    __syncthreads();
    if (m) return;
    const int i = g * 64 + l;
    const float v = y[(size_t) blockIdx.y * D + i] + part[0][l] + part[1][l] + part[2][l] + part[3][l];
    y[(size_t) blockIdx.y * D + i] = v;
    pack32(q + (size_t) blockIdx.y * (D / 32), i, v);
}
__global__ void square(float * x, Q8 * q) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    float v = fmaxf(x[row * FF + i], 0.f);
    v *= v;
    x[row * FF + i] = v;
    if (q) pack32(q + row * (FF / 32), i, v);
}

// The start of a loop. e = state + h; x = e in the first loop, else norm(e) w + b + mix h. e is packed for the update gate.
__global__ void __launch_bounds__(BT) enter(const float * __restrict__ state, const float * __restrict__ h, const float * __restrict__ w, const float * __restrict__ b,
                                            const float * __restrict__ mix, float * __restrict__ e, Q8 * __restrict__ q, float * __restrict__ x) {
    __shared__ float part[BT / 64];
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    state += row * D; h += row * D; e += row * D; x += row * D;
    float v[BM], a = 0;
#pragma unroll
    for (int k = 0; k < BM; ++k) {
        const int i = t + k * BT;
        v[k] = state[i] + h[i];
        e[i] = v[k];
        if (q) pack32(q + row * (D / 32), i, v[k]);
        a = fmaf(v[k], v[k], a);
    }
    if (!w) {
#pragma unroll
        for (int k = 0; k < BM; ++k) x[t + k * BT] = v[k];
        return;
    }
    a = fold64(a, Add());
    if (!(t % 64)) part[t / 64] = a;
    __syncthreads();
    a = 0;
#pragma unroll
    for (int k = 0; k < BT / 64; ++k) a += part[k];
    const float s = rsqrtf(a / D + 1e-5f);
#pragma unroll
    for (int k = 0; k < BM; ++k) {
        const int i = t + k * BT;
        x[i] = fmaf(mix[i], h[i], fmaf(v[k] * s, w[i], b[i]));
    }
}
// Its end: the last mixer joins x, and state += g sigmoid(u + bias) (x - state)
__global__ void leave(float * __restrict__ state, const float * __restrict__ x, const float * __restrict__ z, const float * __restrict__ gate,
                      const float * __restrict__ u, const float * __restrict__ bias, const float * __restrict__ g, float * __restrict__ tap) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t at = (size_t) blockIdx.y * D + i;
    const float v = fmaf(z[at], gate[i], x[at]), s = state[at];
    state[at] = fmaf(g[i] * sigmoid(u[at] + bias[i]), v - s, s);
    if (tap) tap[(size_t) blockIdx.y * TAP + i] = v;
}

// SiLU of a four-tap convolution over the v, k and q of a run, 64 channels a wave. A wave of k or q is one key: it leaves with length 1
// (q also times 1 / sqrt(64)). state: a visit's cell of state 0; stride: floats from a state to the next.
__global__ void __launch_bounds__(64) convolve(const float * __restrict__ in, float * __restrict__ out, float * state, size_t stride, const float * __restrict__ w,
                                               const Row * rows, int n, Parts where) {
    const int c = blockIdx.x * 64 + threadIdx.x, t = blockIdx.y;
    const Row r = rows[t];
    const float * old = state + r.src * stride + STATE;
    const int p = c < O_K ? 0 : c < O_Q ? 1 : 2, each = where.ld[p];
    in += where.at(p, n, 0) + (c - (p == 0 ? 0 : p == 1 ? O_K : O_Q));
    float v[4];   // v[3]: this row's
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = t - 3 + j;
        v[j] = at >= r.first ? in[(size_t) at * each] : old[(3 + at - r.first) * CONV + c];
    }
    if (r.dst >= 0) {
        float * to = state + r.dst * stride + STATE;
#pragma unroll
        for (int j = 0; j < 3; ++j) to[j * CONV + c] = v[j + 1];
    }
    const float4 f = ((const float4 *) w)[c];
    float a = silu(fmaf(v[3], f.w, fmaf(v[2], f.z, fmaf(v[1], f.y, v[0] * f.x))));
    if (c >= O_K) {
        const float s = rsqrtf(fold64(a * a, Add()) + 1e-6f);
        a *= c >= O_Q ? s * 0.125f : s;
    }
    out[(size_t) t * CONV + c] = a;
}

// The GDP state of two value heads, which share a key head: a lane is a value column with its 64 numbers in registers, and the keys are
// the same for all lanes. Rows of a run one after another; blocks of rows that do not begin a run have nothing to do.
// A state is [48 pairs][64 key places][2 heads x 32 columns].
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(1, 2))) gdp(const float * __restrict__ in, const float * __restrict__ c, float * state, size_t stride,
        const float * __restrict__ rate, const float * __restrict__ dt_bias, float * __restrict__ out, const Row * rows, int n, Parts where) {
    typedef const UNIFORM float * U;
    const int pair = blockIdx.x, lane = threadIdx.x, t0 = blockIdx.y;
    const Row r0 = rows[t0];
    if (r0.first != t0) return;
    const int head = pair * 2 + lane / 32, col = head * DV + lane % 32, kh = pair / 6;
    float s[DK];
    const float * from = state + r0.src * stride + pair * (DK * 64) + lane;
#pragma unroll
    for (int i = 0; i < DK; ++i) s[i] = from[i * 64];
    const float ra = rate[head], bias = dt_bias[head];
    for (int t = t0; t < t0 + r0.n; ++t) {
        const float * v = c + (size_t) t * CONV, * b = in + where.at(4, n, t) + head;
        const U key = (U) (v + O_K + kh * DK), query = (U) (v + O_Q + kh * DK);
        const float dt = in[where.at(5, n, t) + head] + bias;
        const float decay = expf((fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt)))) * ra);
        float beta[STEPS], val[STEPS];
#pragma unroll
        for (int j = 0; j < STEPS; ++j) { beta[j] = sigmoid(b[j * HV]); val[j] = v[j * D + col]; }
        // each pass applies the write before it and gathers the next dot product
        float dot = 0;
#pragma unroll
        for (int i = 0; i < DK; ++i) { s[i] *= decay; dot = fmaf(s[i], key[i], dot); }
#pragma unroll
        for (int j = 0; j < STEPS; ++j) {
            const float e = (val[j] - dot) * beta[j];
            const U k = key + j * N_Q, next = j + 1 < STEPS ? k + N_Q : query;
            dot = 0;
#pragma unroll
            for (int i = 0; i < DK; ++i) { s[i] = fmaf(k[i], e, s[i]); dot = fmaf(s[i], next[i], dot); }
        }
        out[(size_t) t * D + col] = dot * silu(in[where.at(3, n, t) + col]);
        const int dst = rows[t].dst;
        if (dst >= 0) {
            float * to = state + dst * stride + pair * (DK * 64) + lane;
#pragma unroll
            for (int i = 0; i < DK; ++i) to[i * 64] = s[i];
        }
    }
}
// The same for a prompt's one run, two tokens a step. Four waves hold a quarter of the keys' width each: they take the state's products
// with the two tokens' 8 keys together, add their shares up through LDS, and every wave then works out the 6 writes by itself from the
// keys' products with each other (key_products), which are the same for all columns.
constexpr int PROD = 24, PAIR_KEYS = 2 * (STEPS + 1);
constexpr int inside(int i, int j) { return j * (j - 1) / 2 + i; }   // key i < j of one token
__global__ void key_products(const float * __restrict__ c, float * __restrict__ out, int n) {   // [n / 2][HK][PROD]: inside the first token, first by second, inside the second
    const int kh = blockIdx.x, step = blockIdx.y, lane = threadIdx.x;
    float k[PAIR_KEYS];
#pragma unroll
    for (int j = 0; j < PAIR_KEYS; ++j) k[j] = c[(size_t) min(step * 2 + j / (STEPS + 1), n - 1) * CONV + O_K + j % (STEPS + 1) * N_Q + kh * DK + lane];
    float * o = out + (size_t) (step * HK + kh) * PROD;
#pragma unroll
    for (int j = 1; j < PAIR_KEYS; ++j)
#pragma unroll
        for (int i = 0; i < j; ++i) {
            if (i == STEPS) continue;   // the reading key writes nothing
            const float d = fold64(k[i] * k[j], Add());
            const int at = j <= STEPS ? inside(i, j) : i < STEPS ? 6 + i * 4 + j - 4 : 18 + inside(i - 4, j - 4);
            if (lane == 0) o[at] = d;
        }
}
struct RowIn { float val[STEPS], beta[STEPS], dt, z; };
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(1))) gdp_read(const float * __restrict__ in, const float * __restrict__ c, const float * __restrict__ prod, float * state, size_t stride,
        const float * __restrict__ rate, const float * __restrict__ dt_bias, float * __restrict__ out, const Row * rows, int n, Parts where) {
    constexpr int W = 16, EACH = (STEPS + 1) * DK, WAVES = 4, MINE = DK / WAVES;
    typedef const UNIFORM float * U;
    __shared__ float4 keys[W][EACH / 4];
    __shared__ float share[2][WAVES][PAIR_KEYS][64];
    const int pair = blockIdx.x, wave = threadIdx.x / 64, lane = threadIdx.x % 64, head = pair * 2 + lane / 32, col = head * DV + lane % 32, kh = pair / 6;
    float s[MINE];
    const float * from = state + rows[0].src * stride + pair * (DK * 64) + lane + wave * MINE * 64;
#pragma unroll
    for (int i = 0; i < MINE; ++i) s[i] = from[i * 64];
    const float ra = rate[head], bias = dt_bias[head];
    const auto fetch = [&](int t) {
        RowIn r;
        const float * v = c + (size_t) t * CONV + col, * b = in + where.at(4, n, t) + head;
#pragma unroll
        for (int j = 0; j < STEPS; ++j) { r.val[j] = v[j * D]; r.beta[j] = b[j * HV]; }
        r.dt = in[where.at(5, n, t) + head];
        r.z = in[where.at(3, n, t) + col];
        return r;
    };
    const auto decay = [&](float x) { const float dt = x + bias; return expf((fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt)))) * ra); };
    RowIn next0 = fetch(0), next1 = fetch(min(1, n - 1));
    for (int t = 0; t < n; t += 2) {
        if (t % W == 0) {
            __syncthreads();
#pragma unroll
            for (int k = 0; k < W * EACH / 4 / 256; ++k) {
                const int i = threadIdx.x + 256 * k, w = i / (EACH / 4), at = i % (EACH / 4);
                keys[w][at] = *(const float4 *) (c + (size_t) min(t + w, n - 1) * CONV + O_K + at / (DK / 4) * N_Q + kh * DK + at % (DK / 4) * 4);
            }
            __syncthreads();
        }
        const RowIn r0 = next0, r1 = next1;
        next0 = fetch(min(t + 2, n - 1)); next1 = fetch(min(t + 3, n - 1));
        const bool both = t + 1 < n;
        const float d0 = decay(r0.dt), d1 = both ? decay(r1.dt) : 1.0f;
        float4 k[PAIR_KEYS][MINE / 4];
#pragma unroll
        for (int j = 0; j < PAIR_KEYS; ++j)
#pragma unroll
            for (int i = 0; i < MINE / 4; ++i) k[j][i] = keys[t % W + j / (STEPS + 1)][j % (STEPS + 1) * (DK / 4) + wave * (MINE / 4) + i];
        auto & sh = share[t / 2 % 2];   // the other one may still be being read
#pragma unroll
        for (int j = 0; j < PAIR_KEYS; ++j) {
            float x = 0;
#pragma unroll
            for (int i = 0; i < MINE / 4; ++i) {
                const float4 q = k[j][i];
                x = fmaf(s[4 * i + 3], q.w, fmaf(s[4 * i + 2], q.z, fmaf(s[4 * i + 1], q.y, fmaf(s[4 * i], q.x, x))));
            }
            sh[wave][j][lane] = x;
        }
        __syncthreads();
        float x[PAIR_KEYS];
#pragma unroll
        for (int j = 0; j < PAIR_KEYS; ++j) x[j] = (sh[0][j][lane] + sh[1][j][lane]) + (sh[2][j][lane] + sh[3][j][lane]);
        U g = (U) (prod + (size_t) (t / 2 * HK + kh) * PROD);
        float e[STEPS], f[STEPS];
#pragma unroll
        for (int j = 0; j <= STEPS; ++j) {
            float y = d0 * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) y = fmaf(e[i], g[inside(i, j)], y);
            if (j < STEPS) e[j] = (r0.val[j] - y) * sigmoid(r0.beta[j]);
            else if (wave == 0) out[(size_t) t * D + col] = y * silu(r0.z);
        }
#pragma unroll
        for (int j = 0; j <= STEPS; ++j) {
            float y = d0 * x[4 + j];
#pragma unroll
            for (int i = 0; i < STEPS; ++i) y = fmaf(e[i], g[6 + i * 4 + j], y);
            y *= d1;
#pragma unroll
            for (int i = 0; i < j; ++i) y = fmaf(f[i], g[18 + inside(i, j)], y);
            if (j < STEPS) f[j] = both ? (r1.val[j] - y) * sigmoid(r1.beta[j]) : 0.0f;
            else if (wave == 1 && both) out[(size_t) (t + 1) * D + col] = y * silu(r1.z);
        }
        const float d = d0 * d1;
#pragma unroll
        for (int j = 0; j < STEPS; ++j) e[j] *= d1;
#pragma unroll
        for (int i = 0; i < MINE; ++i) {
            const auto at = [&](int j) { const float4 & q = k[j][i / 4]; return i % 4 == 0 ? q.x : i % 4 == 1 ? q.y : i % 4 == 2 ? q.z : q.w; };
            float y = s[i] * d;
#pragma unroll
            for (int j = 0; j < STEPS; ++j) y = fmaf(at(4 + j), f[j], fmaf(at(j), e[j], y));
            s[i] = y;
        }
    }
    float * to = state + rows[n - 1].dst * stride + pair * (DK * 64) + lane + wave * MINE * 64;
#pragma unroll
    for (int i = 0; i < MINE; ++i) to[i * 64] = s[i];
}
// RMS norm over 8 groups of 384, a wave each, and the packed row
__global__ void __launch_bounds__(64) group_norm(float * __restrict__ x, const float * __restrict__ w, Q8 * __restrict__ q) {
    constexpr int G = D / HK, M = G / 64;
    const int at = blockIdx.x * G + threadIdx.x;
    const size_t row = blockIdx.y;
    x += row * D;
    float v[M], a = 0;
#pragma unroll
    for (int j = 0; j < M; ++j) v[j] = x[at + j * 64];
#pragma unroll
    for (int j = 0; j < M; ++j) a = fmaf(v[j], v[j], a);
    const float s = rsqrtf(fold64(a, Add()) / G + 1e-5f);
#pragma unroll
    for (int j = 0; j < M; ++j) {
        const float u = v[j] * s * w[at + j * 64];
        x[at + j * 64] = u;
        if (q) pack32(q + row * (D / 32), at + j * 64, u);
    }
}

// kv: a visit's rows, [chat][keys, values][place][KV]
__global__ void kv_save(__half * kv, const float * __restrict__ k, const float * __restrict__ v, const Row * rows, int n_ctx) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t row = blockIdx.y;
    const Row r = rows[row];
    __half * to = kv + ((size_t) r.slot * 2 * n_ctx + r.pos) * KV + i;
    to[0] = __float2half_rn(k[row * KV + i]);
    to[(size_t) n_ctx * KV] = __float2half_rn(v[row * KV + i]);
}
// Attention without positions, in two launches as Cascade-3's: a wave takes one piece of a key head's rows for the three queries that
// share them, 64 rows at a time, first a lane a key (the scores), then a lane two of the 128 values. The pieces are cut by the row's
// position alone, so every pass adds the keys in the same order. part [row][piece][query]: 128 sums, the maximum, the weights' sum.
constexpr int PIECES = 128, PART = HD + 2, GQ = QH / KH;
__device__ __forceinline__ int piece_keys(int n) { return ((n + PIECES - 1) / PIECES + 63) / 64 * 64; }
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2))) attention_pieces(float * __restrict__ part, const float * __restrict__ q, const __half * __restrict__ kv,
                                                                                               const Row * rows, int n_ctx, int ld) {
    typedef const UNIFORM float * U;
    __shared__ float weight[64][GQ];
    const int kh = blockIdx.x, row = blockIdx.y, piece = blockIdx.z, lane = threadIdx.x;
    const Row r = rows[row];
    const int n = r.end - r.lo, len = piece_keys(n), j0 = min(n, piece * len), j1 = min(n, j0 + len);
    if (j0 >= j1) return;
    const __half * keys = kv + ((size_t) r.slot * 2 * n_ctx + r.lo) * KV + kh * HD, * vals = keys + (size_t) n_ctx * KV;
    float * p = part + (((size_t) row * PIECES + piece) * QH + kh * GQ) * PART;
    const U qs = (U) (q + (size_t) row * ld + kh * GQ * HD);
    float a[GQ][2], m[GQ], d[GQ];
#pragma unroll
    for (int g = 0; g < GQ; ++g) { m[g] = -INFINITY; d[g] = a[g][0] = a[g][1] = 0; }
    for (int t = j0; t < j1; t += 64) {
        const int cnt = min(64, j1 - t);
        const bool mine = lane < cnt;
        const __half * k = keys + (size_t) (t + (mine ? lane : 0)) * KV;
        float s[GQ];
#pragma unroll
        for (int g = 0; g < GQ; ++g) s[g] = 0;
        for (int i = 0; i < HD; i += 32) {
            uint4 b[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = *(const uint4 *) (k + i + 8 * c);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t h[4] = {b[c].x, b[c].y, b[c].z, b[c].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(__builtin_bit_cast(__half2, h[j]));
#pragma unroll
                    for (int g = 0; g < GQ; ++g) s[g] = fmaf(f.y, qs[g * HD + i + 8 * c + 2 * j + 1], fmaf(f.x, qs[g * HD + i + 8 * c + 2 * j], s[g]));
                }
            }
        }
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            const float sc = s[g] * 0.08838834765f;
            const float mx = fmaxf(fold64(mine ? sc : -INFINITY, Max()), m[g]);
            const float u = expf(m[g] - mx), e = mine ? expf(sc - mx) : 0.0f;
            weight[lane][g] = e;
            d[g] = d[g] * u + fold64(e, Add());
            m[g] = mx;
            a[g][0] *= u;
            a[g][1] *= u;
        }
        __syncthreads();
        for (int j = 0; j < 64; j += 4) {
            if (j >= cnt) break;
            uint32_t b[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = ((const uint32_t *) (vals + (size_t) (t + min(j + c, cnt - 1)) * KV))[lane];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 f = __half22float2(__builtin_bit_cast(__half2, b[c]));
#pragma unroll
                for (int g = 0; g < GQ; ++g) {
                    const float e = weight[j + c][g];   // 0 past the last key
                    a[g][0] = fmaf(f.x, e, a[g][0]);
                    a[g][1] = fmaf(f.y, e, a[g][1]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        p[g * PART + 2 * lane] = a[g][0];
        p[g * PART + 2 * lane + 1] = a[g][1];
        if (lane < 2) p[g * PART + HD + lane] = lane ? d[g] : m[g];
    }
}
__global__ void __launch_bounds__(64) attention_sum(float * __restrict__ out, Q8 * __restrict__ packed, const float * __restrict__ part, const Row * rows) {
    const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int n = rows[row].end - rows[row].lo, len = piece_keys(n), used = (n + len - 1) / len;
    const float * p = part + ((size_t) row * PIECES * QH + head) * PART;
    constexpr size_t step = (size_t) QH * PART;
    float mx = -INFINITY;
    for (int j = lane; j < used; j += 64) mx = fmaxf(mx, p[j * step + HD]);
    mx = fold64(mx, Max());
    float a[2] = {0, 0}, d = 0;
    for (int j = 0; j < used; j += 4) {
        float m[4], t[4], v[4][2];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float * o = p + min(j + c, used - 1) * step;
            m[c] = o[HD]; t[c] = o[HD + 1]; v[c][0] = o[lane]; v[c][1] = o[64 + lane];
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (j + c >= used) break;
            const float u = expf(m[c] - mx);
            d = fmaf(t[c], u, d);
            a[0] = fmaf(v[c][0], u, a[0]);
            a[1] = fmaf(v[c][1], u, a[1]);
        }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float u = a[k] / d;
        out[((size_t) row * QH + head) * HD + 64 * k + lane] = u;
        if (packed) pack32(packed + (size_t) row * (D / 32), head * HD + 64 * k + lane, u);
    }
}

// ---- attention of a prompt pass. A group takes 64 queries of a key head, a lane each, over one of the pieces of the keys; each of its
// two waves has half of the head's width, and the halves of the scores meet in LDS. Keys and values are the same for all lanes: scalar
// loads, 2 x 16 of 2 x fp16 at a time, the next ones under way. Small enough for two waves on a SIMD: one works while the other waits.
typedef uint32_t Words __attribute__((ext_vector_type(16)));
__device__ __forceinline__ float mix(uint32_t a, uint32_t b, float c, bool high) {   // c + a.half * b.half
    const _Float16 x = __builtin_bit_cast(_Float16, (uint16_t) (high ? a >> 16 : a)), y = __builtin_bit_cast(_Float16, (uint16_t) (high ? b >> 16 : b));
    return __builtin_fmaf((float) x, (float) y, c);
}
__device__ __forceinline__ float mix1(uint32_t a, float b, float c, bool high) {
    return __builtin_fmaf((float) __builtin_bit_cast(_Float16, (uint16_t) (high ? a >> 16 : a)), b, c);
}
constexpr int READ_PIECES = 4, READ_KEYS = 8, HALF = HD / 2;
__global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(2))) read_pieces(const float * __restrict__ q, const __half * __restrict__ kv, float * __restrict__ part,
                                                                                         int n, int pos, int n_ctx) {
    typedef const volatile UNIFORM Words * U;
    __shared__ float share[2][2][READ_KEYS][64];
    const int kh = blockIdx.x, lane = threadIdx.x % 64, half = threadIdx.x / 64, at = blockIdx.y * 64 + lane, piece = blockIdx.z;
    const int i = min(at, n * GQ - 1), row = i / GQ, nk = pos + n, mine = pos + row + 1;
    const int len = (nk + READ_PIECES * READ_KEYS - 1) / (READ_PIECES * READ_KEYS) * READ_KEYS, j0 = min(nk, piece * len), j1 = min(nk, j0 + len);
    const float * from = q + (size_t) row * D + (kh * GQ + i % GQ) * HD + half * HALF;
    uint32_t qs[HALF / 2];
#pragma unroll
    for (int k = 0; k < HALF / 2; k += 2) {
        const float4 v = *(const float4 *) (from + 2 * k);
        qs[k] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(v.x * 0.08838834765f, v.y * 0.08838834765f)));
        qs[k + 1] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(v.z * 0.08838834765f, v.w * 0.08838834765f)));
    }
    float a[HALF], m = -1e30f, d = 0;
#pragma unroll
    for (int k = 0; k < HALF; ++k) a[k] = 0;
    const __half * keys = kv + kh * HD + __builtin_amdgcn_readfirstlane(half) * HALF;
    // Row j of a step: its keys, then their values. A scalar load can only be waited for with all the others, so one row is under way
    // while another is used: it starts after the first use of the row before it.
    Words w0, w1;
    const auto fetch = [&](int t, int j) {
        const int u = t + j / (2 * READ_KEYS) * READ_KEYS + j % READ_KEYS;
        const __half * o = keys + (size_t) min(u, nk - 1) * KV + (j / READ_KEYS % 2 ? (size_t) n_ctx * KV : 0);
        w0 = *(U) o; w1 = *(U) (o + 32);
    };
    const auto pin = [](float & x) {
#ifdef __HIP_DEVICE_COMPILE__
        asm volatile("" : "+v"(x));
#endif
    };
    fetch(j0, 0);
    for (int t = j0; t < j1; t += READ_KEYS) {
#ifdef __HIP_DEVICE_COMPILE__
#pragma unroll
        for (int k = 0; k < HALF / 2; ++k) asm volatile("" : "+v"(qs[k]));   // stay packed: unpacked ahead of the loop they fill the registers
#endif
        auto & sh = share[(t - j0) / READ_KEYS % 2];   // the other one may still be being read
#pragma unroll
        for (int k = 0; k < READ_KEYS; ++k) {
            const Words w = w0, v = w1;
            float x = mix(w[0], qs[0], 0.0f, false);
            pin(x);
            fetch(t, k + 1);
            pin(x);
            x = mix(w[0], qs[0], x, true);
#pragma unroll
            for (int e = 1; e < 32; ++e) { const uint32_t o = e < 16 ? w[e] : v[e - 16]; x = mix(o, qs[e], mix(o, qs[e], x, false), true); }
            sh[half][k][lane] = x;
        }
        __syncthreads();
        float s[READ_KEYS], top = m;
#pragma unroll
        for (int k = 0; k < READ_KEYS; ++k) {
            const float x = sh[0][k][lane] + sh[1][k][lane];
            s[k] = t + k < mine ? x : -INFINITY;
            top = fmaxf(top, s[k]);
        }
        const float u = expf(m - top);
        m = top;
        d *= u;
#pragma unroll
        for (int k = 0; k < HALF; ++k) a[k] *= u;
#pragma unroll
        for (int k = 0; k < READ_KEYS; ++k) {
            float e = expf(s[k] - top);
            d += e;
            const Words w = w0, v = w1;
            a[0] = mix1(w[0], e, a[0], false);
            pin(a[0]);
            fetch(t, READ_KEYS + k + 1);
            pin(e);
            a[1] = mix1(w[0], e, a[1], true);
#pragma unroll
            for (int f = 1; f < 32; ++f) {
                const uint32_t o = f < 16 ? w[f] : v[f - 16];
                a[2 * f] = mix1(o, e, a[2 * f], false);
                a[2 * f + 1] = mix1(o, e, a[2 * f + 1], true);
            }
        }
    }
    if (at >= n * GQ) return;
    float * out = part + ((size_t) (row * QH + kh * GQ + i % GQ) * READ_PIECES + piece) * (HD + 4);
#pragma unroll
    for (int k = 0; k < HALF; k += 4) *(float4 *) (out + half * HALF + k) = make_float4(a[k], a[k + 1], a[k + 2], a[k + 3]);
    if (!half) { out[HD] = m; out[HD + 1] = d; }
}
__global__ void __launch_bounds__(128) read_join(const float * __restrict__ part, float * __restrict__ out) {
    const int i = threadIdx.x;
    const size_t at = (size_t) blockIdx.y * QH + blockIdx.x;
    const float * p = part + at * READ_PIECES * (HD + 4);
    float m = -1e30f, a = 0, d = 0;
#pragma unroll
    for (int j = 0; j < READ_PIECES; ++j) m = fmaxf(m, p[j * (HD + 4) + HD]);
#pragma unroll
    for (int j = 0; j < READ_PIECES; ++j) {
        const float * o = p + j * (HD + 4);
        const float u = expf(o[HD] - m);
        a = fmaf(o[i], u, a);
        d = fmaf(o[HD + 1], u, d);
    }
    out[at * HD + i] = a / d;
}

// ---- the guesser (DFlash2): a block of GR rows, the last word and then masks, over the chat's taps

// RMS norm times w, then the rotation by the row's position, of a head of 128: pairs are 64 apart
__device__ __forceinline__ float2 norm_rope(const float * h, const float * w, int pos) {
    const int i = threadIdx.x;
    const float a = h[i], b = h[i + 64], s = rsqrtf(fold64(a * a + b * b, Add()) / HD + 1e-5f);
    float sn, cs;
    sincosf(pos * expf(-13.815510558f / 64 * i), &sn, &cs);   // 1e6 ^ -(i / 64)
    const float x = a * s * w[i], y = b * s * w[i + 64];
    return make_float2(x * cs - y * sn, y * cs + x * sn);
}
__global__ void __launch_bounds__(64) guess_query(float * q, int ld, const float * w, const Row * rows) {
    float * h = q + (size_t) blockIdx.y * ld + blockIdx.x * HD;
    const float2 v = norm_rope(h, w, rows[blockIdx.y].pos);
    h[threadIdx.x] = v.x; h[threadIdx.x + 64] = v.y;
}
__global__ void __launch_bounds__(64) guess_save(__half * kv, const float * __restrict__ k, const float * __restrict__ v, int ld, const float * w, const Row * rows, int n_ctx) {
    const int i = threadIdx.x;
    const size_t row = blockIdx.y, from = row * ld + blockIdx.x * HD;
    const Row r = rows[row];
    __half * to = kv + ((size_t) r.slot * 2 * n_ctx + r.pos) * KV + blockIdx.x * HD + i, * val = to + (size_t) n_ctx * KV;
    const float2 u = norm_rope(k + from, w, r.pos);
    to[0] = __float2half_rn(u.x); to[64] = __float2half_rn(u.y);
    val[0] = __float2half_rn(v[from + i]); val[64] = __float2half_rn(v[from + i + 64]);
}
// The convolution over a row and the one before it, with a kernel the row makes itself. side 0: into a block, side 1: out of it.
// dyn [row][side][tap][group], fixed [side][tap][D]
__device__ __forceinline__ float two_taps(const float * x, const float * dyn, const float * fixed, int row, int side, int i) {
    const float * d = dyn + ((size_t) row * 4 + side * 2) * GRP + i / 32, * f = fixed + side * 2 * D + i;
    float y = (d[0] + f[0]) * x[(size_t) row * D + i];
    if (row) y = fmaf(d[GRP] + f[D], x[(size_t) (row - 1) * D + i], y);
    return y;
}
__global__ void conv_in(const float * __restrict__ x, const float * __restrict__ dyn, const float * __restrict__ fixed, Q8 * __restrict__ q) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    pack32(q + (size_t) blockIdx.y * (D / 32), i, two_taps(x, dyn, fixed, blockIdx.y, 0, i));
}
__global__ void conv_out(const float * __restrict__ o, const float * __restrict__ dyn, const float * __restrict__ fixed, float * __restrict__ x) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    x[(size_t) blockIdx.y * D + i] += two_taps(o, dyn, fixed, blockIdx.y, 1, i);
}
__global__ void gated(const float * __restrict__ g, const float * __restrict__ u, Q8 * __restrict__ q) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t at = (size_t) blockIdx.y * 2 * GFF + i;   // the two come from one matrix
    pack32(q + (size_t) blockIdx.y * (GFF / 32), i, silu(g[at]) * u[at]);
}

// The largest logit of each of 512 interleaved groups of a row: group g holds the words g + 512 j. Equal ones: the lowest word.
struct Best { float v; int id; };
__global__ void __launch_bounds__(64) largest(const float * logits, Best * out) {
    const int g = blockIdx.x, row = blockIdx.y;
    const float * x = logits + (size_t) row * V + g;
    float v = -INFINITY; int at = V;
#pragma unroll
    for (int k = 0; k < V / GROUPS / 64; ++k) {
        const int j = threadIdx.x + 64 * k;
        const float u = x[j * GROUPS];
        if (u > v) { v = u; at = j; }
    }
    const float m = fold64(v, Max());
    int low = v == m ? at : V;
#pragma unroll
    for (int o = 32; o; o >>= 1) low = min(low, __shfl_xor(low, o, 64));
    if (!threadIdx.x) out[row * GROUPS + g] = {m, g + low * GROUPS};
}
// a row's 4 largest of each group, [row][place][group], and the group's sum of exp(logit - its largest)
constexpr int LEAD = 4;
__global__ void __launch_bounds__(64) leaders(const float * logits, Best * out, float * weight) {
    constexpr int M = V / GROUPS / 64;
    const int g = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const float * x = logits + (size_t) row * V + g;
    float v[M], sum = 0;
#pragma unroll
    for (int k = 0; k < M; ++k) v[k] = x[(lane + 64 * k) * GROUPS];
    for (int p = 0; p < LEAD; ++p) {
        float m = v[0]; int at = 0;
#pragma unroll
        for (int k = 1; k < M; ++k) if (v[k] > m) { m = v[k]; at = k; }
        const float top = fold64(m, Max());
        int low = m == top ? lane + 64 * at : V;
#pragma unroll
        for (int o = 32; o; o >>= 1) low = min(low, __shfl_xor(low, o, 64));
        if (p == 0) {
#pragma unroll
            for (int k = 0; k < M; ++k) sum += expf(v[k] - top);
            sum = fold64(sum, Add());
            if (!lane) weight[row * GROUPS + g] = sum;
        }
        if (!lane) out[(row * LEAD + p) * GROUPS + g] = {top, g + low * GROUPS};
#pragma unroll
        for (int k = 0; k < M; ++k) if (lane + 64 * k == low) v[k] = -INFINITY;
    }
}
__global__ void __launch_bounds__(64) gather(const float * logits, int row, const int * groups, float * out) {   // whole groups of a row
    const float * x = logits + (size_t) row * V + groups[blockIdx.x];
#pragma unroll
    for (int k = 0; k < V / GROUPS / 64; ++k) out[blockIdx.x * (V / GROUPS) + threadIdx.x + 64 * k] = x[(threadIdx.x + 64 * k) * GROUPS];
}
// The guesses, one after another: of a row's 16 best candidates the one with the largest logit + sum(h before after), where before
// belongs to the word in front and after to the candidate. conf: its share among the 16.
struct Guess { int id; float conf; };
__global__ void __launch_bounds__(64) choose(const Best * best, const float * h, const __half * before, const __half * after, const Row * rows, Guess * out) {
    __shared__ Best top[CAND];
    const int lane = threadIdx.x;
    int last = rows[0].tok;
    for (int r = 0; r < GR - 1; ++r) {
        float v[GROUPS / 64];
#pragma unroll
        for (int j = 0; j < GROUPS / 64; ++j) v[j] = best[r * GROUPS + j * 64 + lane].v;
        for (int c = 0; c < CAND; ++c) {
            float m = v[0]; int at = 0;
#pragma unroll
            for (int j = 1; j < GROUPS / 64; ++j) if (v[j] > m) { m = v[j]; at = j; }
            const float all = fold64(m, Max());
            int who = m == all ? lane : 64;
#pragma unroll
            for (int o = 32; o; o >>= 1) who = min(who, __shfl_xor(who, o, 64));
            if (lane == who) {
                top[c] = best[r * GROUPS + at * 64 + lane];
#pragma unroll
                for (int j = 0; j < GROUPS / 64; ++j) if (j == at) v[j] = -INFINITY;
            }
        }
        __syncthreads();
        const float * hr = h + r * RK + lane;
        const __half * b = before + (size_t) last * RK + lane;
        const float p0 = hr[0] * __half2float(b[0]), p1 = hr[64] * __half2float(b[64]);
        float score[CAND], m = -INFINITY, sum = 0;
        int id = 0;
#pragma unroll
        for (int c = 0; c < CAND; ++c) {
            const __half * a = after + (size_t) top[c].id * RK + lane;
            score[c] = top[c].v + fold64(p0 * __half2float(a[0]) + p1 * __half2float(a[64]), Add());
            if (score[c] > m) { m = score[c]; id = top[c].id; }
        }
#pragma unroll
        for (int c = 0; c < CAND; ++c) sum += expf(score[c] - m);
        last = id;
        if (!lane) out[r] = {id, 1.0f / sum};
        __syncthreads();
    }
}

// ---- on the host: what the loop conditioning comes to

std::vector<float> rows_of(const GGUFFile & f, const std::string & name) {
    const TensorInfo & t = f.at(name);
    std::vector<float> v(t.ne[0] * t.ne[1]);
    for (int64_t i = 0; i < t.ne[1]; ++i) embed_row(f, t, i, v.data() + i * t.ne[0]);
    return v;
}
// weight . x + bias + one
std::vector<float> linear(const GGUFFile & f, const std::string & name, const std::vector<float> & x, float one = 0) {
    const std::vector<float> w = rows_of(f, name + ".weight");
    std::vector<float> y = rows_of(f, name + ".bias");
    const size_t k = x.size();
    if (w.size() != k * y.size()) throw std::runtime_error("dory2: shape of " + name);
    for (size_t i = 0; i < y.size(); ++i) {
        double s = 0;
        for (size_t j = 0; j < k; ++j) s += (double) w[i * k + j] * x[j];
        y[i] = (float) (s + y[i] + one);
    }
    return y;
}
// a loop adapter for adapt_down and adapt_up: bytes, with a scale for 256 (down) or 64 (up) neighbours of a row
struct AdapterBytes { std::vector<int8_t> down, up; std::vector<float> down_scale, up_scale; };
AdapterBytes pack_adapter(const std::vector<float> & d, const std::vector<float> & u) {
    AdapterBytes o;
    o.down.resize((size_t) RANK * D); o.up.resize((size_t) RANK * D); o.down_scale.resize(RANK * ADK); o.up_scale.resize(D * 4);
    const auto part = [](const float * v, int n, float & scale, auto put) {
        float m = 0;
        for (int i = 0; i < n; ++i) m = std::max(m, fabsf(v[i]));
        scale = m / 127;
        for (int i = 0; i < n; ++i) put(i, (int8_t) (m ? lrintf(v[i] / scale) : 0));
    };
    for (int r = 0; r < RANK; ++r)
        for (int k = 0; k < ADK; ++k) {
            const int g = r / ADG, a = r % ADG;
            int8_t * to = o.down.data() + ((size_t) g * (ADK / 4) * ADG + k / 4 * ADG + a) * 1024;
            part(&d[(size_t) r * D + 256 * k], 256, o.down_scale[(g * ADK + k) * ADG + a], [&](int l, int8_t v) { to[4 * l + k % 4] = v; });
        }
    for (int i = 0; i < D; ++i)
        for (int m = 0; m < 4; ++m) {
            int8_t * to = o.up.data() + (size_t) (i / 64 * 4 + m) * 16 * 256;
            part(&u[(size_t) i * RANK + 64 * m], 64, o.up_scale[(i / 64 * 4 + m) * 64 + i % 64], [&](int j, int8_t v) { to[(j / 4 * 64 + i % 64) * 4 + j % 4] = v; });
        }
    return o;
}
// the vector every conditioning head reads, for loop t of K
std::vector<float> condition(const GGUFFile & f, int t, int K) {
    std::vector<float> x;
    for (const float v : {(float) (t + 1) / K, (float) std::min(K, 4) / 4}) {
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < 128; ++i) {
                const double a = 100.0 * v * exp(-log(100.0) * i / 128);
                x.push_back((float) (part ? sin(a) : cos(a)));
            }
    }
    std::vector<float> y = linear(f, "loop_cond_up", x);
    for (float & v : y) v = v / (1 + expf(-v));
    return linear(f, "loop_cond_down", y);
}

} // namespace

struct Dory2::Impl {
    struct Layer {
        char kind = 0;
        const DevMat * in[6] = {};   // GDP: n_in joined matrices; attention: q k v; feed-forward: up
        int n_in = 0, start[6] = {};
        Parts where{};
        const DevMat * out = nullptr;
        const float * down32 = nullptr, * up32 = nullptr;                 // the loop adapter for prompts
        const int * down8 = nullptr, * up8 = nullptr;                     // and for a step
        const float * down_scale = nullptr, * up_scale = nullptr;
        const float * conv = nullptr, * rate = nullptr, * dt = nullptr, * gnorm = nullptr;
    } L[N_LAYER];
    // one run of a layer: its constants (card) and its place among the states or the attention rows
    struct Visit { int layer; const float * w, * b, * gate, * r; int cell; };
    struct Seam { const float * w, * b, * mix, * g; };
    std::vector<Visit> visits;
    std::vector<Seam> seams;
    int loops, n_ctx, slots, n_gdp = 0, n_attn = 0;
    size_t stride = 0;   // floats of one state
    Weights W;
    std::vector<std::unique_ptr<DevBuf>> joined_data;
    std::vector<std::unique_ptr<DevMat>> joined_mats;
    DevBuf embedding, consts, states, kv, work, rowbuf, tokbuf;
    const float * out_norm, * su_bias;
    const DevMat * head, * su;
    ggml_type embed_t;
    size_t embed_row_bytes;
    hipStream_t s = nullptr;
    std::unique_ptr<Gemm> gemm;
    rocblas_handle blas = nullptr;
    DevBuf adapters, products;
    DGraphs graph, guess_graph;
    // the guesser
    struct GuessLayer { const DevMat * qkv, * o, * conv_a, * conv_f, * gate_up, * down; const float * na, * nf, * nq, * nk, * ca, * cf; } G[GL];
    std::unique_ptr<Weights> GW;
    const DevMat * g_fc = nullptr, * g_h = nullptr, * g_feed = nullptr;   // g_feed: the k and v of all layers
    const float * g_ctx_norm = nullptr, * g_norm = nullptr;
    DevBuf g_before, g_after, g_kv, g_work, g_rows;
    int g_mask = 0, g_ctx = 0;
    float * taps = nullptr, * gx, * gy, * gd, * ga, * gg, * go, * gh, * glogit;
    Q8 * tq, * gq, * gf;
    Best * gbest;
    Best * best = nullptr;    // on the host: leaders() of every row of the last step
    float * weight = nullptr;
    Guess * guess_out = nullptr;
    int * pick_host = nullptr; float * pick_vals = nullptr;
    int * tok_host = nullptr;
    struct Chat { int len = 0, cur = 0, pending = 0; };   // cur: the state in use; pending: tokens of the last step not yet kept or dropped
    std::vector<Chat> chats;
    std::vector<Best> picked;
    // work
    float * x, * y, * z, * a, * c, * t, * h, * st, * e, * u, * ffn, * part, * logit;
    Q8 * q, * qe, * qf;
    float * zero, * ones;

    static constexpr int RING = Dory2::run_rows + 1;
    static size_t work_floats(float ** base, Impl * m) {
        size_t n = 0;
        auto take = [&](auto *& p, size_t floats) { if (base) p = (std::remove_reference_t<decltype(p)>) (*base + n); n += (floats + 63) / 64 * 64; };
        constexpr size_t C = Dory2::chunk, R = MV_ROWS;
        Impl & i = *m;
        take(i.x, C * D); take(i.y, C * D); take(i.z, C * D); take(i.a, C * IN); take(i.c, C * CONV); take(i.t, C * RANK);
        take(i.h, C * D); take(i.st, C * D); take(i.e, C * D); take(i.u, C * QH * READ_PIECES * (HD + 4));   // also a prompt's attention pieces
         take(i.ffn, C * FF);
        take(i.part, R * PIECES * QH * PART); take(i.logit, R * V);
        take(i.q, R * D / 32 * 9); take(i.qe, R * D / 32 * 9); take(i.qf, R * FF / 32 * 9);
        return n;
    }

    static size_t guess_floats(float ** base, Impl * m) {
        size_t n = 0;
        auto take = [&](auto *& p, size_t floats) { if (base) p = (std::remove_reference_t<decltype(p)>) (*base + n); n += (floats + 63) / 64 * 64; };
        constexpr size_t C = Dory2::chunk, R = GR;
        Impl & i = *m;
        take(i.taps, C * TAP); take(i.tq, (size_t) MV_ROWS * TAP / 32 * 9);
        take(i.gx, R * D); take(i.gy, R * D); take(i.gd, R * 4 * GRP); take(i.ga, R * (D + 2 * KV));
        take(i.gg, R * 2 * GFF); take(i.go, R * D); take(i.gh, R * RK); take(i.glogit, R * V);
        take(i.gq, R * D / 32 * 9); take(i.gf, R * GFF / 32 * 9); take(i.gbest, R * GROUPS * 2);
        return n;
    }
    void load_guesser(const GGUFFile & f) {
        GW = std::make_unique<Weights>();
        GW->load(f, [](const TensorInfo & i) { return i.type == GGML_TYPE_Q8_0; }, [](const TensorInfo & t) {
            if (t.type == GGML_TYPE_F16) return true;
            for (const char * n : {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}) if (t.name.find(n) != std::string::npos) return true;
            return false;
        });
        std::vector<std::string> kv_names;
        g_fc = &GW->mat("fc.weight");
        g_h = &GW->mat("candidate_selector.hidden_projection.weight");
        g_ctx_norm = GW->vec("hidden_norm.weight");
        g_norm = GW->vec("norm.weight");
        for (int i = 0; i < GL; ++i) {
            const std::string n = "layers." + std::to_string(i) + ".";
            const auto mat = [&](const char * s) { return &GW->mat(n + s + ".weight"); };
            const auto vec = [&](const char * s) { return GW->vec(n + s); };
            G[i] = {join(f, {n + "self_attn.q_proj.weight", n + "self_attn.k_proj.weight", n + "self_attn.v_proj.weight"}), mat("self_attn.o_proj"), mat("attention_conv.kernel_projection"),
                    mat("mlp_conv.kernel_projection"), join(f, {n + "mlp.gate_proj.weight", n + "mlp.up_proj.weight"}), mat("mlp.down_proj"), vec("input_layernorm.weight"),
                    vec("post_attention_layernorm.weight"), vec("self_attn.q_norm.weight"), vec("self_attn.k_norm.weight"), vec("attention_conv.base_kernel"), vec("mlp_conv.base_kernel")};
            kv_names.push_back(n + "self_attn.k_proj.weight");
            kv_names.push_back(n + "self_attn.v_proj.weight");
        }
        g_feed = join(f, kv_names);
        const TensorInfo & b = f.at("candidate_selector.predecessor_codebook"), & a = f.at("candidate_selector.successor_codebook");
        g_before.alloc(b.nbytes); upload(g_before.p, f.data(b), b.nbytes);
        g_after.alloc(a.nbytes); upload(g_after.p, f.data(a), a.nbytes);
        g_mask = (int) f.get_int(".mask_token_id");
        g_ctx = n_ctx + GR;   // a block's own rows stand behind the chat's
        g_kv.alloc((size_t) GL * slots * 2 * g_ctx * KV * 2);
        g_work.alloc(guess_floats(nullptr, this) * 4);
        float * base = g_work.as<float>();
        guess_floats(&base, this);
        g_rows.alloc(GR * sizeof(Row));
    }
    // the taps of n rows become keys and values of the guesser
    void feed(int n, bool wide, const Row * rows) {
        if (!wide) quantize_q8_1(taps, tq, TAP, n, s);
        mul(*g_fc, taps, tq, u, D, n, wide);
        between<<<n, BT, 0, s>>>(u, nullptr, nullptr, g_ctx_norm, zero, y, wide ? nullptr : q, nullptr);
        mul(*g_feed, y, q, a, 2 * GL * KV, n, wide);
        for (int i = 0; i < GL; ++i) guess_save<<<dim3(KH, n), 64, 0, s>>>(guess_kv(i), a + 2 * i * KV, a + (2 * i + 1) * KV, 2 * GL * KV, G[i].nk, rows, g_ctx);
    }
    __half * guess_kv(int layer) const { return g_kv.as<__half>() + (size_t) layer * slots * 2 * g_ctx * KV; }
    void guess_pass(int pieces) {
        const Row * rows = g_rows.as<Row>();
        constexpr int n = GR;
        embed<<<dim3(D / 64, n), 64, 0, s>>>(gx, embedding.as<uint8_t>(), embed_t, embed_row_bytes, rows);
        for (const GuessLayer & l : G) {
            between<<<n, BT, 0, s>>>(gx, nullptr, nullptr, l.na, zero, gy, gq, nullptr);
            mul(*l.conv_a, gy, gq, gd, 4 * GRP, n, false);
            conv_in<<<dim3(D / 256, n), 256, 0, s>>>(gy, gd, l.ca, gq);
            constexpr int QKV = D + 2 * KV;
            mul(*l.qkv, nullptr, gq, ga, QKV, n, false);
            __half * kvs = guess_kv((int) (&l - G));
            guess_query<<<dim3(QH, n), 64, 0, s>>>(ga, QKV, l.nq, rows);
            guess_save<<<dim3(KH, n), 64, 0, s>>>(kvs, ga + D, ga + D + KV, QKV, l.nk, rows, g_ctx);
            attention_pieces<<<dim3(KH, n, pieces), 64, 0, s>>>(part, ga, kvs, rows, g_ctx, QKV);
            attention_sum<<<dim3(QH, n), 64, 0, s>>>(go, gq, part, rows);
            mul(*l.o, nullptr, gq, go, D, n, false);
            conv_out<<<dim3(D / 256, n), 256, 0, s>>>(go, gd, l.ca, gx);
            between<<<n, BT, 0, s>>>(gx, nullptr, nullptr, l.nf, zero, gy, gq, nullptr);
            mul(*l.conv_f, gy, gq, gd, 4 * GRP, n, false);
            conv_in<<<dim3(D / 256, n), 256, 0, s>>>(gy, gd, l.cf, gq);
            mul(*l.gate_up, nullptr, gq, gg, 2 * GFF, n, false);
            gated<<<dim3(GFF / 256, n), 256, 0, s>>>(gg, gg + GFF, gf);
            mul(*l.down, nullptr, gf, go, D, n, false);
            conv_out<<<dim3(D / 256, n), 256, 0, s>>>(go, gd, l.cf, gx);
        }
        between<<<n - 1, BT, 0, s>>>(gx + D, nullptr, nullptr, g_norm, zero, gy, gq, nullptr);
        mul(*g_h, gy, gq, gh, RK, n - 1, false);
        mul(*head, gy, gq, glogit, V, n - 1, false);
        largest<<<dim3(GROUPS, n - 1), 64, 0, s>>>(glogit, gbest);
        choose<<<1, 64, 0, s>>>(gbest, gh, g_before.as<__half>(), g_after.as<__half>(), rows, guess_out);
    }

    Impl(const GGUFFile & f, const GGUFFile * guesser, int K, int ctx, int n_slots) : loops(K), n_ctx(ctx), slots(n_slots), chats(n_slots) {
        const TensorInfo & emb = f.at("token_embd.weight");
        embed_t = emb.type;
        embed_row_bytes = emb.row_bytes();
        embedding.alloc(emb.nbytes);
        upload(embedding.p, f.data(emb), emb.nbytes);
        W.load(f, [](const TensorInfo & i) { return i.type != GGML_TYPE_F32; }, [](const TensorInfo & t) { return host_only(t) || gdp_input(t); }, true, nullptr, 0, {}, layout);
        head = &W.mat("output.weight");
        out_norm = W.vec("output_norm.weight");
        su = &W.mat("state_update.weight");
        su_bias = W.vec("state_update.bias");
        for (int i = 0; i < N_LAYER; ++i) {
            Layer & l = L[i];
            const std::string n = "blk." + std::to_string(i) + ".";
            auto mat = [&](const char * s) { return &W.mat(n + s + ".weight"); };
            l.kind = PATTERN[i];
            if (l.kind == 'M') {
                const char * in[] = {"attn_v", "attn_k", "attn_q", "attn_gate", "ssm_beta", "ssm_alpha"};
                int from = 0;
                for (int j = 0; j < 6; ++j) {
                    const ggml_type t = f.at(n + in[j] + ".weight").type;
                    bool first = true;
                    for (int o = 0; o < j; ++o) first &= f.at(n + in[o] + ".weight").type != t;
                    if (!first) continue;
                    std::vector<std::string> group;
                    int width = 0;
                    for (int o = j; o < 6; ++o)
                        if (f.at(n + in[o] + ".weight").type == t) { group.push_back(n + in[o] + ".weight"); l.where.start[o] = from; l.where.off[o] = width; width += PART_N[o]; }
                    for (int o = j; o < 6; ++o) if (f.at(n + in[o] + ".weight").type == t) l.where.ld[o] = width;
                    l.start[l.n_in] = from;
                    l.in[l.n_in++] = join(f, group);
                    from += width;
                }
                l.out = mat("ssm_out");
                l.conv = W.vec(n + "ssm_conv1d.weight");
                l.rate = W.vec(n + "ssm_a");
                l.dt = W.vec(n + "ssm_dt.bias");
                l.gnorm = W.vec(n + "ssm_norm.weight");
            } else if (l.kind == '*') {
                const char * in[] = {"attn_q", "attn_k", "attn_v"};
                for (int j = 0; j < 3; ++j) l.in[j] = mat(in[j]);
                l.out = mat("attn_output");
            } else {
                l.in[0] = mat("ffn_up");
                l.out = mat("ffn_down");
            }
        }
        constants(f);
        stride = (size_t) n_gdp * CELL;
        states.alloc(stride * 4 * RING * slots);
        kv.alloc((size_t) n_attn * slots * 2 * n_ctx * KV * 2);
        work.alloc(work_floats(nullptr, this) * 4);
        float * base = work.as<float>();
        work_floats(&base, this);
        rowbuf.alloc(chunk * sizeof(Row));
        tokbuf.alloc(chunk * 4);
        G9_CK(hipHostMalloc((void **) &tok_host, chunk * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &best, (size_t) MV_ROWS * LEAD * GROUPS * sizeof(Best), hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &weight, (size_t) MV_ROWS * GROUPS * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &guess_out, GR * sizeof(Guess), hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &pick_host, GROUPS * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &pick_vals, (size_t) V * 4, hipHostMallocDefault));
        if (guesser) load_guesser(*guesser);
        G9_CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        gemm = std::make_unique<Gemm>(s);
        if (rocblas_create_handle(&blas) != rocblas_status_success || rocblas_set_stream(blas, s) != rocblas_status_success) throw std::runtime_error("dory2: rocblas");
        products.alloc((size_t) (chunk + 1) / 2 * HK * PROD * 4);
        constexpr size_t BYTES = (size_t) RANK * D, SCALES = RANK * ADK + D * 4;
        adapters.alloc((size_t) (N_LAYER - N_IN) * (2 * BYTES * 5 + SCALES * 4));
        for (int i = N_IN; i < N_LAYER; ++i) {
            float * at = adapters.as<float>() + (size_t) (i - N_IN) * (2 * BYTES * 5 / 4 + SCALES);
            const std::string n = "blk." + std::to_string(i) + ".loop_adapter_";
            const std::vector<float> d = rows_of(f, n + "down.weight"), u = rows_of(f, n + "up.weight");
            upload(at, d.data(), d.size() * 4);
            upload(at + (size_t) RANK * D, u.data(), u.size() * 4);
            L[i].down32 = at; L[i].up32 = at + BYTES;
            const AdapterBytes b = pack_adapter(d, u);
            float * w = at + 2 * BYTES, * c = w + 2 * BYTES / 4;
            upload(w, b.down.data(), BYTES);
            upload(w + BYTES / 4, b.up.data(), BYTES);
            upload(c, b.down_scale.data(), b.down_scale.size() * 4);
            upload(c + b.down_scale.size(), b.up_scale.data(), b.up_scale.size() * 4);
            L[i].down8 = (const int *) w; L[i].up8 = (const int *) (w + BYTES / 4);
            L[i].down_scale = c; L[i].up_scale = c + b.down_scale.size();
        }
        gemm->q4v_default(!getenv("G9_DORY_Q4V") || atoi(getenv("G9_DORY_Q4V")));
        for (int i = 0; i < slots; ++i) reset(i);
        G9_CK(hipStreamSynchronize(s));
    }
    ~Impl() {
        if (s) (void) hipStreamSynchronize(s);
        graph.invalidate();
        guess_graph.invalidate();
        gemm.reset();
        if (blas) (void) rocblas_destroy_handle(blas);
        if (s) (void) hipStreamDestroy(s);
        for (void * p : {(void *) tok_host, (void *) best, (void *) weight, (void *) guess_out, (void *) pick_host, (void *) pick_vals}) if (p) (void) hipHostFree(p);
    }
    static bool host_only(const TensorInfo & t) {   // read at load only
        if (t.name == "token_embd.weight" || t.name == "state_alpha.weight") return true;
        return t.name.find("loop_") != std::string::npos;
    }
    static bool gdp_input(const TensorInfo & t) {   // these are joined
        int i = -1;
        return sscanf(t.name.c_str(), "blk.%d.", &i) == 1 && i >= 0 && i < N_LAYER && PATTERN[i] == 'M' && t.type != GGML_TYPE_F32 &&
               t.name.find("loop_") == std::string::npos && t.name.find("ssm_out") == std::string::npos;
    }
    // the fast Q4_K / Q5_K readers (mv_kq) take the v4 layout
    static V4Layout layout(const TensorInfo & t) {
        const bool v4 = t.type == GGML_TYPE_Q4_K || t.type == GGML_TYPE_Q5_K || t.type == GGML_TYPE_Q8_0;
        return v4 ? v4_layout(t.type, t.ne[0], t.ne[1]) : weight_layout(t);
    }
    // the rows of several matrices of one type and width as one matrix
    const DevMat * join(const GGUFFile & f, const std::vector<std::string> & names) {
        TensorInfo t = f.at(names[0]);
        std::vector<uint8_t> rows;
        int64_t n = 0;
        for (const std::string & name : names) {
            const TensorInfo & i = f.at(name);
            if (i.type != t.type || i.ne[0] != t.ne[0]) throw std::runtime_error("dory2: cannot join " + name);
            rows.insert(rows.end(), f.data(i), f.data(i) + i.nbytes);
            n += i.ne[1];
        }
        t.ne[1] = n;
        const V4Layout l = layout(t);
        std::vector<uint8_t> packed(l.bytes);
        v4_pack(l, rows.data(), packed.data());
        joined_data.push_back(std::make_unique<DevBuf>());
        joined_data.back()->alloc(l.bytes + 1024);   // kernels may read a superblock past a partial one
        upload(joined_data.back()->p, packed.data(), l.bytes);
        joined_mats.push_back(std::make_unique<DevMat>());
        joined_mats.back()->L = l;
        joined_mats.back()->d = joined_data.back()->as<uint8_t>();
        return joined_mats.back().get();
    }
    static void upload(void * dst, const void * src, size_t n) { G9_CK(hipMemcpy(dst, src, n, hipMemcpyHostToDevice)); }

    void constants(const GGUFFile & f) {
        std::vector<float> all;
        auto put = [&](const std::vector<float> & v) { const size_t at = all.size(); all.insert(all.end(), v.begin(), v.end()); all.resize((all.size() + 63) / 64 * 64); return at; };
        const size_t at0 = put(std::vector<float>(D, 0.f)), at1 = put(std::vector<float>(D, 1.f));
        struct V4 { int layer; size_t w, b, gate, r; int cell; };
        struct S4 { size_t w, b, mix, g; };
        std::vector<V4> vs;
        std::vector<S4> ss;
        auto norm = [&](int i) { return rows_of(f, "blk." + std::to_string(i) + ".attn_norm.weight"); };
        auto visit = [&](int i, const std::vector<float> * cond) {
            V4 v{i, 0, at0, at1, at0, PATTERN[i] == 'M' ? n_gdp++ : PATTERN[i] == '*' ? n_attn++ : -1};
            std::vector<float> w = norm(i);
            if (cond) {
                const std::string n = "blk." + std::to_string(i) + ".loop_";
                const std::vector<float> g = linear(f, n + "gamma", *cond, 1);
                for (int j = 0; j < D; ++j) w[j] *= g[j];
                v.b = put(linear(f, n + "beta", *cond));
                v.gate = put(linear(f, n + "gate", *cond, 1));
                v.r = put(linear(f, n + "adapter_gate", *cond));
            }
            v.w = put(w);
            vs.push_back(v);
        };
        for (int i = 0; i < N_IN; ++i) visit(i, nullptr);
        std::vector<float> alpha = rows_of(f, "state_alpha.weight"), cond;
        for (float & v : alpha) v = log1pf(expf(-fabsf(v))) + std::max(v, 0.f);
        for (int t = 0; t < loops; ++t) {
            cond = condition(f, t, loops);
            S4 se{at0, at0, at0, 0};
            if (t) {
                std::vector<float> w = rows_of(f, "loop_entry_norm.weight");
                const std::vector<float> g = linear(f, "loop_entry_gamma", cond, 1);
                for (int j = 0; j < D; ++j) w[j] *= g[j];
                se.w = put(w);
                se.b = put(linear(f, "loop_entry_beta", cond));
                se.mix = put(linear(f, "loop_input_mix", cond));
            }
            std::vector<float> g = linear(f, "loop_exit_gate", cond, t ? 0.f : 1.f);
            for (int j = 0; j < D; ++j) g[j] *= alpha[j];
            se.g = put(g);
            ss.push_back(se);
            for (int i = 0; i < N_LOOP; ++i) visit(N_IN + i, &cond);
        }
        for (int i = 0; i < N_OUT; ++i) visit(N_IN + N_LOOP + i, &cond);
        consts.alloc(all.size() * 4);
        upload(consts.p, all.data(), all.size() * 4);
        float * k = consts.as<float>();
        zero = k + at0; ones = k + at1;
        for (const V4 & v : vs) visits.push_back({v.layer, k + v.w, k + v.b, k + v.gate, k + v.r, v.cell});
        for (size_t t = 0; t < ss.size(); ++t) seams.push_back({t ? k + ss[t].w : nullptr, k + ss[t].b, k + ss[t].mix, k + ss[t].g});
    }

    float * state(int slot, int i) const { return states.as<float>() + ((size_t) slot * RING + i) * stride; }
    void reset(int slot) {
        chats[slot].len = chats[slot].pending = 0;
        G9_CK(hipMemsetAsync(state(slot, chats[slot].cur), 0, stride * 4, s));
    }

    // m x: rows of in (floats) or qin (packed) to out, ld floats apart
    void mul(const DevMat & m, const float * in, const Q8 * qin, float * out, int ld, int n, bool wide) {
        if (wide) gemm->run(m, in, m.L.K, out, ld, n);
        else if (m.quant()) mv_q8(m, 0, qin, m.L.K / 32, out, ld, n, s);
        else mv_f32(m, 0, in, m.L.K, out, ld, n, s);
    }

    void product(bool t, int m, int n, int k, float alpha, const float * x, int ldx, const float * y, int ldy, float beta, float * out, int ldo) {
        if (rocblas_sgemm(blas, t ? rocblas_operation_transpose : rocblas_operation_none, rocblas_operation_none, m, n, k, &alpha, x, ldx, y, ldy, &beta, out, ldo) != rocblas_status_success)
            throw std::runtime_error("dory2: a matrix product failed");
    }
    // G9_DORY_PROF=1: where a prompt pass's time goes, each part waited for (slower than a real pass)
    enum Kind { EMBED, JOIN, ADAPT, GDP_IN, CONVOLVE, GDP, NORM, GDP_OUT, ATT_IN, ATT, ATT_OUT, FFN, SEAM, FEED, KINDS };
    const bool prof = getenv("G9_DORY_PROF") != nullptr;
    double prof_ms[KINDS] = {}, prof_t = 0;
    long prof_tokens = 0;
    static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void mark(bool on, int kind) {
        if (!prof || !on) return;
        G9_CK(hipStreamSynchronize(s));
        const double t = ms();
        if (kind >= 0) prof_ms[kind] += t - prof_t;
        prof_t = t;
    }
    // one pass over n rows. wide: a prompt's, through the matrix-times-matrix kernels (its rows are one run). pieces: of the longest row.
    void pass(int n, bool wide, int pieces, int pos, int slot, int want, bool given = false) {   // given: x holds the rows already
        Row * rows = rowbuf.as<Row>();
        const auto pk = [&](Q8 * p) { return wide ? nullptr : p; };
        mark(wide, -1);
        if (wide) gemm->begin();
        if (!given) embed<<<dim3(D / 64, n), 64, 0, s>>>(x, embedding.as<uint8_t>(), embed_t, embed_row_bytes, rows);
        mark(wide, EMBED);
        const float * gate = nullptr;   // of the mixer whose output waits in z
        size_t vi = 0;
        const auto layers = [&](int count) {
            for (int j = 0; j < count; ++j, ++vi) {
                const Visit & v = visits[vi];
                const Layer & l = L[v.layer];
                float * tap = nullptr;   // the outputs of visits 65, 69 and 73
                if (taps && (vi == 66 || vi == 70 || vi == 74)) tap = taps + (2 + (vi - 66) / 4) * D;
                between<<<n, BT, 0, s>>>(x, gate ? z : nullptr, gate, v.w, v.b, y, pk(q), tap);
                mark(wide, JOIN);
                if (l.down32 && wide) {
                    product(true, RANK, n, D, 1, l.down32, D, y, D, 0, t, RANK);
                    scale<<<n, RANK, 0, s>>>(t, v.r);
                    product(true, D, n, RANK, 1, l.up32, RANK, t, RANK, 1, y, D);
                    mark(wide, ADAPT);
                } else if (l.down32) {
                    adapt_down<<<dim3(RANK / ADG, n), 256, 0, s>>>(y, l.down8, (const UNIFORM float *) l.down_scale, v.r, t);
                    adapt_up<<<dim3(D / 64, n), 256, 0, s>>>(t, l.up8, l.up_scale, y, q);
                }
                if (l.kind == 'M') {
                    float * o[6];
                    for (int i = 0; i < l.n_in; ++i) o[i] = a + (size_t) n * l.start[i];
                    if (wide) for (int i = 0; i < l.n_in; i += 4) gemm->run_multi(l.in + i, std::min(4, l.n_in - i), y, D, o + i, n);
                    else for (int i = 0; i < l.n_in; ++i) mul(*l.in[i], y, q, o[i], (int) l.in[i]->L.N, n, false);
                    mark(wide, GDP_IN);
                    float * cell = states.as<float>() + (size_t) v.cell * CELL;
                    convolve<<<dim3(CONV / 64, n), 64, 0, s>>>(a, c, cell, stride, l.conv, rows, n, l.where);
                    mark(wide, CONVOLVE);
                    if (wide) {
                        key_products<<<dim3(HK, (n + 1) / 2), 64, 0, s>>>(c, products.as<float>(), n);
                        gdp_read<<<HV / 2, 256, 0, s>>>(a, c, products.as<float>(), cell, stride, l.rate, l.dt, y, rows, n, l.where);
                    }
                    else gdp<<<dim3(HV / 2, n), 64, 0, s>>>(a, c, cell, stride, l.rate, l.dt, y, rows, n, l.where);
                    mark(wide, GDP);
                    group_norm<<<dim3(HK, n), 64, 0, s>>>(y, l.gnorm, pk(q));
                    mark(wide, NORM);
                    mul(*l.out, y, q, z, D, n, wide);
                    mark(wide, GDP_OUT);
                } else if (l.kind == '*') {
                    float * k = a + (size_t) n * D, * val = k + (size_t) n * KV;
                    __half * rowsk = kv.as<__half>() + (size_t) v.cell * slots * 2 * n_ctx * KV;
                    mul(*l.in[0], y, q, a, D, n, wide);
                    mul(*l.in[1], y, q, k, KV, n, wide);
                    mul(*l.in[2], y, q, val, KV, n, wide);
                    kv_save<<<dim3(KV / 256, n), 256, 0, s>>>(rowsk, k, val, rows, n_ctx);
                    mark(wide, ATT_IN);
                    if (wide) {
                        const __half * kc = rowsk + (size_t) slot * 2 * n_ctx * KV;
                        read_pieces<<<dim3(KH, (n * GQ + 63) / 64, READ_PIECES), 128, 0, s>>>(a, kc, u, n, pos, n_ctx);
                        read_join<<<dim3(QH, n), 128, 0, s>>>(u, y);
                    } else {
                        attention_pieces<<<dim3(KH, n, pieces), 64, 0, s>>>(part, a, rowsk, rows, n_ctx, D);
                        attention_sum<<<dim3(QH, n), 64, 0, s>>>(y, q, part, rows);
                    }
                    mark(wide, ATT);
                    mul(*l.out, y, q, z, D, n, wide);
                    mark(wide, ATT_OUT);
                } else {
                    mul(*l.in[0], y, q, ffn, FF, n, wide);
                    square<<<dim3(FF / 256, n), 256, 0, s>>>(ffn, pk(qf));
                    mul(*l.out, ffn, qf, z, D, n, wide);
                    mark(wide, FFN);
                }
                gate = v.gate;
            }
        };
        layers(N_IN);
        add_two<<<dim3(D / 256, n), 256, 0, s>>>(x, z, gate, h, st, taps);
        for (const Seam & m : seams) {
            enter<<<n, BT, 0, s>>>(st, h, m.w, m.b, m.mix, e, pk(qe), x);
            mark(wide, SEAM);
            gate = nullptr;
            layers(N_LOOP);
            mul(*su, e, qe, u, D, n, wide);
            leave<<<dim3(D / 256, n), 256, 0, s>>>(st, x, z, gate, u, su_bias, m.g, taps && &m == &seams.back() ? taps + D : nullptr);
            mark(wide, SEAM);
        }
        std::swap(x, st);   // the output layers go on from the state; swapped back below, as a graph keeps its pointers
        gate = nullptr;
        layers(N_OUT);
        if (want) {
            const size_t skip = (size_t) (n - want) * D;
            between<<<want, BT, 0, s>>>(x + skip, z + skip, gate, out_norm, zero, y, q, nullptr);
            mul(*head, y, q, logit, V, want, false);
            leaders<<<dim3(GROUPS, want), 64, 0, s>>>(logit, best, weight);
        }
        std::swap(x, st);
        if (taps) feed(n, wide, rows);
        mark(wide, FEED);
        if (prof && wide && (prof_tokens += n) >= 8192) {
            static const char * names[] = {"embed", "join", "adapter", "gdp-in", "convolve", "scan", "norm", "gdp-out", "att-in", "att", "att-out", "ffn", "seam", "feed"};
            fprintf(stderr, "dory2: %ld tokens, ms a 512:", prof_tokens);
            for (int k = 0; k < KINDS; ++k) { fprintf(stderr, " %s %.1f", names[k], prof_ms[k] * 512 / prof_tokens); prof_ms[k] = 0; }
            fprintf(stderr, "\n");
            prof_tokens = 0;
        }
    }
    static int pieces_for(int n) {   // enough for n keys, a power of two: few graphs
        int p = 1;
        while (p < PIECES && p * 64 < n) p *= 2;
        return p;
    }
};

Dory2Plan Dory2::plan(const GGUFFile & f, const GGUFFile * guesser, int loops) {
    Dory2Plan p;
    p.loops = loops;
    auto key = [&](const char * k, int64_t want) { if (p.no.empty() && f.get_int(k, -1) != want) p.no = std::string("another Dory: ") + k + " is not " + std::to_string(want); };
    key(".block_count", N_LAYER); key(".embedding_length", D); key(".feed_forward_length", FF); key(".attention.head_count", QH); key(".attention.head_count_kv", KH);
    key(".attention.key_length", HD); key(".input_layer_count", N_IN); key(".recurrent_layer_count", N_LOOP); key(".output_layer_count", N_OUT);
    key(".loop_conditioning.hidden_size", RANK); key(".loop_conditioning.max_loops", 4); key(".loop_adapter_rank", RANK); key(".ssm.conv_kernel", 4);
    key(".ssm.inner_size", D); key(".ssm.state_size", DK); key(".ssm.time_step_rank", HV); key(".ssm.group_count", HK); key(".ssm.householder_count", STEPS);
    if (p.no.empty() && f.get_str(".layer_pattern", "") != PATTERN) p.no = "another Dory: its layer pattern";
    if (!p.no.empty()) return p;
    const TensorInfo * emb = f.find("token_embd.weight");
    if (!emb || emb->ne[0] != D || emb->ne[1] != V || !embed_type(emb->type)) { p.no = "the token embedding's type"; return p; }
    for (const TensorInfo & t : f.tensors()) {
        if (t.name.size() > 6 && t.name.compare(t.name.size() - 6, 6, ".scale") == 0) { p.no = "NVFP4 files"; return p; }
        if (&t == emb) { p.weights += t.nbytes; continue; }
        if (Impl::host_only(t)) continue;
        p.weights += (t.type == GGML_TYPE_F32 ? t.nbytes : Impl::layout(t).bytes) + 512;
    }
    if (guesser) {
        const GGUFFile & g = *guesser;
        const auto want = [&](const char * k, int64_t v) { if (p.no.empty() && g.get_int(k, -1) != v) p.no = std::string("another guesser: ") + k + " is not " + std::to_string(v); };
        if (g.arch() != "dory2-dflash2") p.no = "the --mtp-file is not Dory's guesser (engines/dory2/guesser.py writes it)";
        want(".embedding_length", D); want(".feed_forward_length", GFF); want(".block_count", GL); want(".attention.head_count", QH); want(".attention.head_count_kv", KH);
        want(".block_size", GR); want(".target_visits", N_IN + N_LOOP * loops + N_OUT); want(".conv_group_size", D / GRP); want(".selector_rank", RK); want(".rope_base", 1000000);
        if (p.no.empty() && g.get_int_arr(".target_layers") != std::vector<int64_t>{13, 61, 65, 69, 73}) p.no = "another guesser: its target layers";
        if (!p.no.empty()) return p;
        for (const TensorInfo & t : g.tensors()) p.weights += t.nbytes + t.nbytes / 32 + 512;
        p.per_token += GL * 2 * KV * 2;
        p.fixed += ((size_t) chunk * TAP + (size_t) GR * (V + 8 * D + 4 * GFF) + (size_t) MV_ROWS * TAP) * 4;
    }
    p.weights += (size_t) (N_LAYER - N_IN) * 2 * RANK * D * 5;
    const size_t cells = 12 + 11 * (size_t) loops, caches = 3 + 3 * (size_t) loops;
    p.per_chat = cells * CELL * 4 * Impl::RING;
    p.per_token += caches * 2 * KV * 2;
    p.fixed += ((size_t) chunk * (7 * D + QH * READ_PIECES * (HD + 4) + IN + CONV + RANK + FF) + (size_t) MV_ROWS * (PIECES * QH * PART + V)) * 4 + ((size_t) 1 << 30);   // and the prompt kernels' own
    return p;
}
Dory2::Dory2(const GGUFFile & f, const GGUFFile * guesser, int loops, int n_ctx, int slots) {
    const Dory2Plan pl = plan(f, guesser, loops);
    if (!pl.no.empty()) throw std::runtime_error("dory2: " + pl.no);
    if (loops < 1 || loops > 4 || n_ctx < 1 || n_ctx > max_ctx || slots < 1 || slots > max_rows) throw std::runtime_error("dory2: sizes");
    p = std::make_unique<Impl>(f, guesser, loops, n_ctx, slots);
    // the first pass of each kind loads its kernels, over a second in all: here, not in the first reply
    std::vector<int32_t> t(std::min(64, n_ctx - 8), 1);
    if (t.size() < 16) return;
    int32_t g[guesses]; float conf[guesses];
    for (int i = 0; i < 2; ++i) { read(0, t.data(), (int) t.size(), true); reset(0); }
    read(0, t.data(), 16, true);
    for (int i = 1; i <= 4; ++i) { const Run r{0, t.data(), i}; (void) guess(0, 1, g, conf); step(&r, 1); keep(0, 0); }
    reset(0);
    // the prompt products' outlier columns, from one read of fixed tokens (the same columns at every start)
    if (n_ctx >= 520 && !(getenv("G9_DORY_Q4S") && !atoi(getenv("G9_DORY_Q4S")))) {
        std::vector<int32_t> ids(512);
        uint32_t x = 1;
        for (auto & id : ids) { x = x * 1664525u + 1013904223u; id = (int32_t) ((x >> 8) % 100000); }
        p->gemm->calibrate(true, 1 << 20);
        read(0, ids.data(), (int) ids.size(), true);
        p->gemm->calibrate(false);
        reset(0);
    }
    G9_CK(hipStreamSynchronize(p->s));
}
Dory2::~Dory2() = default;

// G9_DORY_GEMM=0: prompts through the decode kernels
static bool narrow() { static const bool v = getenv("G9_DORY_GEMM") && !atoi(getenv("G9_DORY_GEMM")); return v; }

void Dory2::read(int slot, const int32_t * tok, int n, bool last) {
    Impl & m = *p;
    Impl::Chat & c = m.chats.at(slot);
    if (n < 1 || n > chunk || c.len + n > m.n_ctx) throw std::runtime_error("dory2: length of a read");
    c.pending = 0;
    G9_CK(hipStreamSynchronize(m.s));   // tok_host is free again
    std::copy(tok, tok + n, m.tok_host);
    G9_CK(hipMemcpyAsync(m.tokbuf.p, m.tok_host, (size_t) n * 4, hipMemcpyHostToDevice, m.s));
    const int from = slot * Impl::RING + c.cur, next = (c.cur + 1) % Impl::RING;
    if (n >= 16 && !narrow()) {
        prompt_rows<<<(n + 63) / 64, 64, 0, m.s>>>(m.rowbuf.as<Row>(), m.tokbuf.as<int>(), slot, c.len, n, from, slot * Impl::RING + next);
        m.pass(n, true, 0, c.len, slot, last);
        c.cur = next;
        c.len += n;
    } else
        for (int i = 0; i < n; i += MV_ROWS) {
            const int k = std::min(MV_ROWS, n - i), to = (c.cur + 1) % Impl::RING;
            prompt_rows<<<1, 64, 0, m.s>>>(m.rowbuf.as<Row>(), m.tokbuf.as<int>() + i, slot, c.len, k, slot * Impl::RING + c.cur, slot * Impl::RING + to);
            m.pass(k, false, Impl::pieces_for(c.len + k), c.len, slot, last && i + k == n);
            c.cur = to;
            c.len += k;
        }
    G9_CK(hipGetLastError());
}

void Dory2::read_rows(int slot, const float * rows, int n, bool last) {
    Impl & m = *p;
    Impl::Chat & c = m.chats.at(slot);
    if (n < 16 || c.len + n > m.n_ctx) throw std::runtime_error("dory2: length of a picture");
    c.pending = 0;
    const int most = narrow() ? MV_ROWS : chunk, parts = (n + most - 1) / most;
    for (int i = 0, at = 0; i < parts; ++i) {
        const int k = n / parts + (i < n % parts), next = (c.cur + 1) % Impl::RING;
        G9_CK(hipStreamSynchronize(m.s));
        std::fill(m.tok_host, m.tok_host + k, 0);
        G9_CK(hipMemcpyAsync(m.tokbuf.p, m.tok_host, (size_t) k * 4, hipMemcpyHostToDevice, m.s));
        G9_CK(hipMemcpyAsync(m.x, rows + (size_t) at * D, (size_t) k * D * 4, hipMemcpyHostToDevice, m.s));
        prompt_rows<<<(k + 63) / 64, 64, 0, m.s>>>(m.rowbuf.as<Row>(), m.tokbuf.as<int>(), slot, c.len, k, slot * Impl::RING + c.cur, slot * Impl::RING + next);
        m.pass(k, !narrow(), narrow() ? Impl::pieces_for(c.len + k) : 0, c.len, slot, last && i == parts - 1, true);
        G9_CK(hipStreamSynchronize(m.s));   // the caller's rows are free again
        c.cur = next;
        c.len += k;
        at += k;
    }
}

void Dory2::step(const Run * runs, int n_runs) {
    Impl & m = *p;
    Rows r{};
    int n = 0, longest = 0;
    for (auto & c : m.chats) c.pending = 0;
    for (int i = 0; i < n_runs; ++i) {
        const Run & u = runs[i];
        Impl::Chat & c = m.chats.at(u.slot);
        if (u.n < 1 || u.n > run_rows || n + u.n > max_rows || c.len + u.n > m.n_ctx || c.pending) throw std::runtime_error("dory2: a step's rows");
        for (int j = 0; j < u.n; ++j)
            r.r[n + j] = {u.tok[j], u.slot, c.len + j, n, u.n, u.slot * Impl::RING + c.cur, u.slot * Impl::RING + (c.cur + 1 + j) % Impl::RING, 0, c.len + j + 1, {}};
        n += u.n;
        c.pending = u.n;
        longest = std::max(longest, c.len + u.n);
    }
    const int pieces = Impl::pieces_for(longest);
    set_rows<<<1, MV_ROWS, 0, m.s>>>(m.rowbuf.as<Row>(), r, n);
    const auto run = [&] { m.pass(n, false, pieces, 0, 0, n); };
    if (DGraphs::enabled()) m.graph.launch(DGraphs::key(n, pieces), m.s, run);
    else run();
    G9_CK(hipGetLastError());
}
void Dory2::keep(int slot, int n) {
    Impl::Chat & c = p->chats.at(slot);
    if (n < 0 || n > c.pending) throw std::runtime_error("dory2: more tokens kept than run");
    c.cur = (c.cur + n) % Impl::RING;
    c.len += n;
    c.pending = 0;
}
void Dory2::logits(int row, float * out) {
    if (row < 0 || row >= max_rows) throw std::runtime_error("dory2: no such row");
    G9_CK(hipMemcpyAsync(out, p->logit + (size_t) row * vocab, (size_t) vocab * 4, hipMemcpyDeviceToHost, p->s));
    G9_CK(hipStreamSynchronize(p->s));
}
void Dory2::top(int row, int k, int32_t * ids, float * vals) {
    Impl & m = *p;
    if (row < 0 || row >= max_rows || k < 1 || k > top_max) throw std::runtime_error("dory2: no such row");
    G9_CK(hipStreamSynchronize(m.s));
    const Best * b = m.best + (size_t) row * LEAD * GROUPS;
    const auto before = [](const Best & x, const Best & y) { return x.v != y.v ? x.v > y.v : x.id < y.id; };
    std::vector<Best> & v = m.picked;
    v.assign(b, b + GROUPS);
    std::nth_element(v.begin(), v.begin() + k - 1, v.end(), before);
    float low = v[k - 1].v;   // the row's k largest are not below it
    if (k > 1) {
        v.clear();
        for (int i = 0; i < LEAD * GROUPS; ++i) if (b[i].v >= low) v.push_back(b[i]);
    }
    std::partial_sort(v.begin(), v.begin() + k, v.end(), before);
    if (!std::isfinite(v[0].v)) throw std::runtime_error("dory2: logits that are not numbers");
    low = v[k - 1].v;
    int n = 0;   // groups that may hold more of them than their 4
    if (k > LEAD) for (int g = 0; g < GROUPS; ++g) if (b[(LEAD - 1) * GROUPS + g].v >= low) m.pick_host[n++] = g;
    if (n) {
        gather<<<n, 64, 0, m.s>>>(m.logit, row, m.pick_host, m.pick_vals);
        G9_CK(hipStreamSynchronize(m.s));
        v.clear();
        for (int i = 0; i < LEAD * GROUPS; ++i) if (b[i].v >= low && !std::binary_search(m.pick_host, m.pick_host + n, i % GROUPS)) v.push_back(b[i]);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < V / GROUPS; ++j) if (const float x = m.pick_vals[i * (V / GROUPS) + j]; x >= low) v.push_back({x, m.pick_host[i] + j * GROUPS});
        std::partial_sort(v.begin(), v.begin() + k, v.end(), before);
    }
    for (int i = 0; i < k; ++i) { ids[i] = v[i].id; vals[i] = v[i].v; }
}
float Dory2::top_weight(int row, int k, int32_t * ids, float * vals) {
    top(row, k, ids, vals);
    const Best * b = p->best + (size_t) row * LEAD * GROUPS;
    const float * w = p->weight + (size_t) row * GROUPS;
    double sum = 0;
    for (int g = 0; g < GROUPS; ++g) sum += (double) w[g] * expf(b[g].v - vals[0]);
    return (float) sum;
}
int Dory2::guess(int slot, int32_t last, int32_t * out, float * conf) {
    Impl & m = *p;
    const Impl::Chat & c = m.chats.at(slot);
    if (!m.taps || c.len < 1) return 0;
    constexpr int WINDOW = 2048;   // the keys it looks back over
    Rows r{};
    const int lo = std::max(0, c.len - WINDOW);
    for (int i = 0; i < GR; ++i) r.r[i] = {i ? m.g_mask : last, slot, c.len + i, 0, GR, 0, -1, lo, c.len + GR, {}};
    set_rows<<<1, MV_ROWS, 0, m.s>>>(m.g_rows.as<Row>(), r, GR);
    const int pieces = Impl::pieces_for(c.len + GR - lo);
    const auto run = [&] { m.guess_pass(pieces); };
    if (DGraphs::enabled()) m.guess_graph.launch(DGraphs::key(GR, pieces), m.s, run);
    else run();
    G9_CK(hipStreamSynchronize(m.s));
    for (int i = 0; i < guesses; ++i) { out[i] = m.guess_out[i].id; conf[i] = m.guess_out[i].conf; }
    return guesses;
}
int Dory2::length(int slot) const { return p->chats.at(slot).len; }
void Dory2::reset(int slot) { (void) p->chats.at(slot); p->reset(slot); }
size_t Dory2::state_bytes() const { return p->stride * 4; }
void Dory2::save(int slot, void * dst) {
    G9_CK(hipMemcpyAsync(dst, p->state(slot, p->chats.at(slot).cur), p->stride * 4, hipMemcpyDeviceToHost, p->s));
    G9_CK(hipStreamSynchronize(p->s));
}
void Dory2::load(int slot, const void * src, int n) {
    Impl::Chat & c = p->chats.at(slot);
    if (n < 0 || n > p->n_ctx) throw std::runtime_error("dory2: length of a saved chat");
    G9_CK(hipStreamSynchronize(p->s));
    G9_CK(hipMemcpyAsync(p->state(slot, c.cur), src, p->stride * 4, hipMemcpyHostToDevice, p->s));
    G9_CK(hipStreamSynchronize(p->s));
    c.len = n;
    c.pending = 0;
}

} // namespace g9
