#include "cascade_mv.h"
#include "cascade.h"
#include "dgraph.h"
#include "gemm.h"
#include "mmq_iq.h"
#include "model.h"
#include "planner.h"
#include "upload.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <string>
#include <hip/hip_fp16.h>
#include <type_traits>
namespace g9 {
namespace {
#define CASCADE_CONST __attribute__((address_space(4)))   // constant memory: uniform reads become scalar loads
// One 64-lane wave per reduction on gfx906.
__device__ float sum64(float a) {
    for (int j = 32; j; j >>= 1)
        a += __shfl_xor(a, j, 64);
    return a;
}
// Lanes trading values without the LDS: DPP inside a row of 16 lanes, v_readlane from one row to the next. __shfl_xor waits 45 ns
// for the block's LDS unit each time (measured on an MI50), and a block's waves queue for it.
template <int C> __device__ __forceinline__ float dpp(float v) {
#ifdef __HIP_DEVICE_COMPILE__
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), C, 0xF, 0xF, false));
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
// over the wave's 64 lanes without the LDS: DPP inside a row of 16, v_readlane for the four rows
template <class F> __device__ __forceinline__ float fold64(float a, F f) {
    a = f(a, dpp<0xB1>(a));
    a = f(a, dpp<0x4E>(a));
    a = f(a, dpp<0x141>(a));
    a = f(a, dpp<0x128>(a));
    return f(f(lane_at(a, 0), lane_at(a, 16)), f(lane_at(a, 32), lane_at(a, 48)));
}
__device__ __forceinline__ int lane_at(int v, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_readlane(v, lane);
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
// the wave's largest v and its id (of equals the lowest id), in every lane
__device__ __forceinline__ void best64(float &v, int &id) {
#define CASCADE_STEP(C) { const float o = dpp<C>(v); const int oi = dpp<C>(id); const bool t = (o > v) | ((o == v) & (oi < id)); v = t ? o : v; id = t ? oi : id; }
    CASCADE_STEP(0xB1) CASCADE_STEP(0x4E) CASCADE_STEP(0x141) CASCADE_STEP(0x128)
#undef CASCADE_STEP
    float bv = lane_at(v, 0);
    int bi = lane_at(id, 0);
#pragma unroll
    for (int r = 16; r < 64; r += 16) {
        const float o = lane_at(v, r);
        const int oi = lane_at(id, r);
        if (o > bv || (o == bv && oi < bi)) { bv = o; bi = oi; }
    }
    v = bv;
    id = bi;
}
// Only embeddings stay in native GGUF layout for direct graph-safe indexing.
__device__ float half_at(const unsigned char *p) { return float(*reinterpret_cast<const __half *>(p)); }
__device__ float readw(const float *w, int t, size_t i) {
    if (!t)
        return w[i];
    auto bytes = reinterpret_cast<const unsigned char *>(w);
    int k = i % 32;
    if (t == GGML_TYPE_IQ4_NL) {
        const signed char lut[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        auto b = bytes + i / 32 * 18;
        return half_at(b) * lut[(b[2 + k % 16] >> (4 * (k / 16))) & 15];
    }
    if (t == GGML_TYPE_Q2_0) {
        auto b = bytes + i / 64 * 18;
        return half_at(b) * (int((b[2 + i % 64 / 4] >> (2 * (i % 4))) & 3) - 1);
    }
    if (t == GGML_TYPE_Q8_0) {
        auto b = bytes + i / 32 * 34;
        return half_at(b) * int((signed char)b[2 + k]);
    }
    if (t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1) {
        bool affine = t == GGML_TYPE_Q5_1;
        auto b = bytes + i / 32 * (affine ? 24 : 22);
        auto h = b + (affine ? 4 : 2);
        int q = ((h[4 + k % 16] >> (4 * (k / 16))) & 15) | (((h[k / 8] >> (k % 8)) & 1) << 4);
        return affine ? half_at(b) * q + half_at(b + 2) : half_at(b) * (q - 16);
    }
    if (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1) {
        bool affine = t == GGML_TYPE_Q4_1;
        auto b = bytes + i / 32 * (affine ? 20 : 18);
        int q = (b[(affine ? 4 : 2) + k % 16] >> (4 * (k / 16))) & 15;
        return affine ? half_at(b) * q + half_at(b + 2) : half_at(b) * (q - 8);
    }
    if (t == GGML_TYPE_F16)
        return float(reinterpret_cast<const __half *>(w)[i]);
    if (t == GGML_TYPE_BF16)
        return __uint_as_float((unsigned)reinterpret_cast<const unsigned short *>(w)[i] << 16);
    int j = i % 256;
    if (t == GGML_TYPE_Q6_K) {
        auto b = bytes + i / 256 * 210;
        int lo = (b[j / 128 * 64 + j % 64] >> (4 * (j / 64 % 2))) & 15;
        int hi = (b[128 + j / 128 * 32 + j % 32] >> (2 * (j / 32 % 4))) & 3;
        return half_at(b + 208) * int((signed char)b[192 + j / 16]) * (lo + 16 * hi - 32);
    }
    bool five = t == GGML_TYPE_Q5_K;
    auto b = bytes + i / 256 * (five ? 176 : 144);
    auto sc = b + 4;
    int g = j / 32;
    int scale = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
    int minv = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
    int q = (b[(five ? 48 : 16) + j / 64 * 32 + k] >> (4 * (g % 2))) & 15;
    if (five)
        q += ((b[16 + k] >> g) & 1) * 16;
    return half_at(b) * scale * q - half_at(b + 2) * minv;
}

__global__ void embed(float *x, const float *w, int t, const int *tokens, int stride) {   // stride: ints from a row's token to the next
    int id = tokens[blockIdx.y * stride];
    x += blockIdx.y * 2688;
    int i = blockIdx.x * 64 + threadIdx.x;
    x[i] = readw(w, t, id * 2688 + i);
}
// One wave a row. Every load is issued before the first wait, so a row costs one trip to memory and not one for each of a lane's N / 64
// values; each lane adds its values in the order of a plain loop, so the sum has the same bits.
template <int N> __global__ void __launch_bounds__(64) norm(float *__restrict__ y, const float *__restrict__ x, const float *__restrict__ w, int n, int groups) {
    constexpr int M = N / 64;
    x += (size_t)blockIdx.x * N;
    y += (size_t)blockIdx.x * N;
    w += (blockIdx.x % groups) * N;
    float v[M], g[M], a = 0;
#pragma unroll
    for (int j = 0; j < M; j++)
        v[j] = x[j * 64 + threadIdx.x];
#pragma unroll
    for (int j = 0; j < M; j++)
        g[j] = w[j * 64 + threadIdx.x];
#pragma unroll
    for (int j = 0; j < M; j++)
        a = fmaf(v[j], v[j], a);   // written out: the compiler would fuse the first two squares the other way round
    const float scale = rsqrtf(sum64(a) / n + 1e-5f);
#pragma unroll
    for (int j = 0; j < M; j++)
        y[j * 64 + threadIdx.x] = v[j] * scale * g[j];
}
__global__ void residual(float *x, const float *y, const float *experts, const float *scores, const int *perm, bool parts = false) {
    int i = blockIdx.x * 64 + threadIdx.x;
    int row = blockIdx.y;
    x += row * 2688;
    y += row * 2688 * (parts ? 8 : 1);
    scores += row * 6;

    float v = 0;
    if (experts)
        for (int e = 0; e < 6; e++)
            v += experts[(perm ? perm[row * 6 + e] : row * 6 + e) * 2688 + i] * scores[e];
    float u = y[i];
    if (parts) {   // bf16_parts' eight, in order
#pragma unroll
        for (int p = 1; p < 8; p++)
            u += y[p * 2688 + i];
    }
    x[i] += v + u;
}
// F32 router weights must not be rounded to q8.
__global__ void __launch_bounds__(64) router(float *__restrict__ out, const float *__restrict__ x, const float *__restrict__ w) {
    constexpr int M = 42;
    const int h = blockIdx.x, t = blockIdx.y;
    x += (size_t)t * 2688;
    w += (size_t)h * 2688;
    float u[M], v[M], s = 0;
#pragma unroll
    for (int j = 0; j < M; j++) {
        u[j] = x[j * 64 + threadIdx.x];
        v[j] = w[j * 64 + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < M; j++)
        s = fmaf(u[j], v[j], s);
    s = sum64(s);
    if (!threadIdx.x)
        out[t * 128 + h] = s;
}
// A wave that brings 16 KB of the next matrix into the card's L2 while a small step leaves the memory idle. Nothing reads the values.
__device__ __forceinline__ void fetch16k(const uint8_t *next, int wave) {
#ifdef __HIP_DEVICE_COMPILE__
    const uint8_t *p = next + (size_t)wave * 16384 + threadIdx.x % 64 * 16;
    for (int i = 0; i < 16; i += 4) {
        const uint8_t *q = p + i * 1024;
        asm volatile("global_load_dwordx4 v[40:43], %0, off\n global_load_dwordx4 v[40:43], %0, off offset:1024\n global_load_dwordx4 v[40:43], %0, off offset:2048\n global_load_dwordx4 v[40:43], %0, off offset:3072\n"
                     :: "v"(q) : "v40", "v41", "v42", "v43", "memory");
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}
// router for a prompt pass: a wave takes R rows and H experts, so a row and an expert's weights are read once for H x R products, and
// the reductions run side by side
template <int H, int R> __global__ void __launch_bounds__(64) router_rows(float *__restrict__ out, const float *__restrict__ x, const float *__restrict__ w, int batch) {
    constexpr int M = 42, N = H * R;
    const int h = blockIdx.x * H, t0 = blockIdx.y * R, l = threadIdx.x;
    w += (size_t)h * 2688 + l;
    float s[N];
#pragma unroll
    for (int e = 0; e < N; e++)
        s[e] = 0;
    for (int j = 0; j < M; j += 2) {
        float u[2][R], v[2][H];
#pragma unroll
        for (int k = 0; k < 2; k++) {
#pragma unroll
            for (int q = 0; q < R; q++)
                u[k][q] = x[(size_t)min(t0 + q, batch - 1) * 2688 + (j + k) * 64 + l];
#pragma unroll
            for (int e = 0; e < H; e++)
                v[k][e] = w[e * 2688 + (j + k) * 64];
        }
#pragma unroll
        for (int k = 0; k < 2; k++)
#pragma unroll
            for (int q = 0; q < R; q++)
#pragma unroll
                for (int e = 0; e < H; e++)
                    s[q * H + e] = fmaf(u[k][q], v[k][e], s[q * H + e]);
    }
#pragma unroll
    for (int j = 32; j; j >>= 1) {
        float o[N];
#pragma unroll
        for (int e = 0; e < N; e++)
            o[e] = __shfl_xor(s[e], j, 64);
#pragma unroll
        for (int e = 0; e < N; e++)
            s[e] += o[e];
    }
    if (l < N && t0 + l / H < batch) {
        float v = s[0];
#pragma unroll
        for (int e = 1; e < N; e++)
            v = l == e ? s[e] : v;
        out[(size_t)(t0 + l / H) * 128 + h + l % H] = v;
    }
}
__global__ void route(const float *logits, const float *bias, int *ids, float *scores) {
    int row = blockIdx.x, l = threadIdx.x;
    float p[2];
    for (int j = 0; j < 2; j++)
        p[j] = 1.f / (1.f + expf(-logits[128 * row + l + j * 64]));
    float sum = 0, values[6];
    for (int e = 0; e < 6; e++) {
        int id = l;
        float v = p[0] + bias[l], alt = p[1] + bias[l + 64];
        if (alt > v) {
            v = alt;
            id += 64;
        }
        best64(v, id);   // the same pick as six rounds of __shfl_xor: the order of a maximum does not matter
        float s = lane_at(id / 64 ? p[1] : p[0], id % 64);
        if (l == id % 64)
            p[id / 64] = -INFINITY;
        if (!l)
            ids[row * 6 + e] = id;
        sum += s;
        values[e] = s;
    }
    if (!l)
        for (int e = 0; e < 6; e++)
            scores[row * 6 + e] = values[e] / fmaxf(sum, 6.103515625e-5f) * 2.5f;
}
// GGML's affine Q5 dot uses the unrounded scale to form the block sum.
// The shared q8_1 path rounds ties away from zero. For Q5 matrices use
// nearest-even, as in the CPU reference. ReLU squared runs before packing.
struct Activation {
    __half2 ds;
    int8_t q[32];
};
static_assert(sizeof(Activation) == Q8_BYTES);
// Q5_1 has an additive offset. Match the reference's independent offset
// accumulator and its eight lanes of four products, reading packed v4 directly.
__global__ void affine_dot(const uint8_t *weights, const Activation *x, float *out, int K, int N, const int *ids,
                           bool up) {
    int row = blockIdx.x * 8 + threadIdx.x / 8, l = threadIdx.x % 8, z = blockIdx.y;
    int blocks = K / 32;
    int expert = ids ? ids[z] : 0;
    x += blocks * (up ? z / 6 : z);
    float sum = 0, bias = 0;
    for (int i = 0; i < blocks; i++) {
        auto w = weights + ((size_t(expert) * N + row) / 64 * blocks + i) * 1536;
        auto first = w + (row % 64) * 16;
        unsigned high = first[4 + l / 2] >> (4 * (l % 2));
        const uint8_t *low = l % 4 < 2 ? first + 8 + (l % 4) * 4 : w + 1024 + (l % 4 - 2) * 256 + (row % 64) * 4;
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int u = ((low[j] >> (4 * (l / 4))) & 15) | (((high >> j) & 1) << 4);
            dot += u * x[i].q[l * 4 + j];
        }
        float2 ds = __half22float2(x[i].ds);
        sum = fmaf(float(dot), half_at(first) * ds.x, sum);
        bias += half_at(first + 2) * ds.y;
    }
    for (int j = 4; j; j >>= 1)
        sum += __shfl_xor(sum, j, 8);
    if (!l)
        out[z * N + row] = sum + bias;
}
template <bool Relu, bool Even> __global__ void pack(const float *x, Activation *out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    float v = x[i];
    if constexpr (Relu) {
        v = fmaxf(v, 0.f);
        v *= v;
    }
    float a = fabsf(v);
    for (int j = 16; j; j >>= 1)
        a = fmaxf(a, __shfl_xor(a, j, 32));
    float d = a / 127.f;
    int q = a ? (Even ? nearbyintf(v * (127.f / a)) : roundf(v / d)) : 0;
    int total = q;
    for (int j = 16; j; j >>= 1)
        total += __shfl_xor(total, j, 32);
    out[i / 32].q[i % 32] = q;
    if (!(i % 32))
        out[i / 32].ds = make_half2(d, d * total);
}
// norm<512> of a token's eight groups, with the next matrix's first `waves` pieces on their way
__global__ void __launch_bounds__(64) norm8_ahead(float *__restrict__ y, const float *__restrict__ x, const float *__restrict__ w, const uint8_t *next) {
    if (blockIdx.x >= 8) {
        fetch16k(next, blockIdx.x - 8);
        return;
    }
    x += blockIdx.x * 512;
    y += blockIdx.x * 512;
    w += blockIdx.x * 512;
    float v[8], g[8], a = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        v[j] = x[j * 64 + threadIdx.x];
        g[j] = w[j * 64 + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 8; j++)
        a = fmaf(v[j], v[j], a);
    const float scale = rsqrtf(sum64(a) / 512 + 1e-5f);
#pragma unroll
    for (int j = 0; j < 8; j++)
        y[j * 64 + threadIdx.x] = v[j] * scale * g[j];
}
// The eight partial sums of mv_f32 for a BF16 matrix of whole superblocks (64 weights of 64 rows, 8 KB), a block a wave: mv_f32 keeps a
// row group's eight waves in one block to add them, and 42 blocks leave 18 of the card's 60 compute units without work. between adds
// them, in the same order. Wave w of a row group takes superblocks w, w + 8, ..: parts [8][rows].
typedef uint32_t Words4 __attribute__((ext_vector_type(4)));
// NT columns: x [NT][4096], parts [NT][8][rows]
template <int NT> __global__ void __launch_bounds__(64) bf16_parts(const uint8_t *__restrict__ W, const float *__restrict__ x, float *__restrict__ part, size_t group, int blocks, int rows) {
    const int wave = blockIdx.x, lane = threadIdx.x;
    const uint8_t *base = W + blockIdx.y * group;
    float s[NT];
#pragma unroll
    for (int t = 0; t < NT; t++)
        s[t] = 0;
    for (int j = wave; j < blocks; j += 8) {
        Words4 v[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = __builtin_nontemporal_load((const __attribute__((address_space(1))) Words4 *)(base + (size_t)j * 8192 + i * 1024) + lane);
        const CASCADE_CONST float *a = (const CASCADE_CONST float *)(x + j * 64);
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const uint32_t u = v[i >> 2][i & 3];
            const float lo = __uint_as_float(u << 16), hi = __uint_as_float(u & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                s[t] = fmaf(lo, a[t * 4096 + 2 * i], s[t]);
                s[t] = fmaf(hi, a[t * 4096 + 2 * i + 1], s[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++)
        part[(t * 8 + wave) * rows + blockIdx.y * 64 + lane] = s[t];
}
// What lies between two layers of one token, in one launch: residual, the next layer's norm and pack<false, Even> of it, each with its own
// arithmetic and order. One block of 14 waves holds the row, a thread three of its values. Experts: the layer's six are added as well.
template <bool Even, bool Experts, bool Parts = false> __global__ void __launch_bounds__(896) between(float *__restrict__ x, const float *__restrict__ z, const float *__restrict__ experts,
        const float *__restrict__ scores, const float *__restrict__ w, float *__restrict__ y, Activation *__restrict__ out, const uint8_t *next) {
    __shared__ float row[2688], scale;
    if (blockIdx.x) {
        fetch16k(next, (blockIdx.x - 1) * 14 + threadIdx.x / 64);
        return;
    }
    constexpr int M = 3, T = 896;
    const int t = threadIdx.x;
    float a[M], r[M], g[M], v[M];
#pragma unroll
    for (int k = 0; k < M; k++) {
        a[k] = x[t + k * T];
        r[k] = z[t + k * T];
        g[k] = w[t + k * T];
        v[k] = 0;
    }
    if (Parts) {
        float o[7][M];
#pragma unroll
        for (int q = 0; q < 7; q++)
#pragma unroll
            for (int k = 0; k < M; k++)
                o[q][k] = z[(q + 1) * 2688 + t + k * T];
#pragma unroll
        for (int q = 0; q < 7; q++)
#pragma unroll
            for (int k = 0; k < M; k++)
                r[k] += o[q][k];
    }
    if (Experts) {
        const CASCADE_CONST float *s = (const CASCADE_CONST float *)scores;
        float e[6][M];
#pragma unroll
        for (int q = 0; q < 6; q++)
#pragma unroll
            for (int k = 0; k < M; k++)
                e[q][k] = experts[q * 2688 + t + k * T];
#pragma unroll
        for (int q = 0; q < 6; q++)
#pragma unroll
            for (int k = 0; k < M; k++)
                v[k] = fmaf(e[q][k], s[q], v[k]);
    }
#pragma unroll
    for (int k = 0; k < M; k++) {
        v[k] = a[k] + (v[k] + r[k]);
        x[t + k * T] = v[k];
        row[t + k * T] = v[k];
    }
    __syncthreads();
    if (t < 64) {   // norm's sum: a lane adds its 42 values in order
        float s = 0;
#pragma unroll
        for (int j = 0; j < 42; j++) {
            const float u = row[j * 64 + t];
            s = fmaf(u, u, s);
        }
        const float q = rsqrtf(sum64(s) / 2688 + 1e-5f);
        if (!t)
            scale = q;
    }
    __syncthreads();
    const float q = scale;
#pragma unroll
    for (int k = 0; k < M; k++) {
        v[k] = v[k] * q * g[k];
        y[t + k * T] = v[k];
    }
#pragma unroll
    for (int k = 0; k < M; k++) {
        float m = fabsf(v[k]);
        m = fmaxf(m, dpp<0xB1>(m));
        m = fmaxf(m, dpp<0x4E>(m));
        m = fmaxf(m, dpp<0x141>(m));
        m = fmaxf(m, dpp<0x128>(m));
        m = fmaxf(m, __shfl_xor(m, 16, 32));
        const float d = m / 127.f;
        const int c = m ? (Even ? nearbyintf(v[k] * (127.f / m)) : roundf(v[k] / d)) : 0;
        int n = c;
        n += dpp<0xB1>(n);
        n += dpp<0x4E>(n);
        n += dpp<0x141>(n);
        n += dpp<0x128>(n);
        n += __shfl_xor(n, 16, 32);
        const int i = t + k * T;
        out[i / 32].q[i % 32] = c;
        if (!(i % 32))
            out[i / 32].ds = make_half2(d, d * n);
    }
}
// pack<true, Even> of two rows of activations in one launch: nx values of x, then ny of y, each from a block of its own
template <bool Even> __global__ void pack_two(const float *__restrict__ x, Activation *__restrict__ ox, int nx, const float *__restrict__ y, Activation *__restrict__ oy, int ny) {
    const int split = (nx + 255) / 256;
    const bool second = (int)blockIdx.x >= split;
    const int i = (blockIdx.x - (second ? split : 0)) * 256 + threadIdx.x;
    if (i >= (second ? ny : nx))
        return;
    const float *in = second ? y : x;
    Activation *out = second ? oy : ox;
    float v = fmaxf(in[i], 0.f);
    v *= v;
    float a = fabsf(v);
    for (int j = 16; j; j >>= 1)
        a = fmaxf(a, __shfl_xor(a, j, 32));
    float d = a / 127.f;
    int q = a ? (Even ? nearbyintf(v * (127.f / a)) : roundf(v / d)) : 0;
    int total = q;
    for (int j = 16; j; j >>= 1)
        total += __shfl_xor(total, j, 32);
    out[i / 32].q[i % 32] = q;
    if (!(i % 32))
        out[i / 32].ds = make_half2(d, d * total);
}
__global__ void square(float *x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = fmaxf(x[i], 0.f);
        x[i] = v * v;
    }
}
__global__ void conv(float *out, float *past, const float *in, const float *w, const float *b, int batch) {
    // Serialize time within each channel; the projection batch is parallel.
    for (int row = 0; row < batch; row++, in += 10304, out += 6144) {
        int i = blockIdx.x * 64 + threadIdx.x;
        float v = b[i] + in[i] * w[4 * i + 3];
        for (int j = 0; j < 3; j++) {
            v += past[3 * i + j] * w[4 * i + j];
            past[3 * i + j] = j == 2 ? in[i] : past[3 * i + j + 1];
        }
        out[i] = v / (1 + expf(-v));
    }
}
// conv of a pass with its rows side by side: a row only needs the three inputs before it. R rows a wave. The state is read here and
// left for conv_state, which runs next.
constexpr int CONV_R = 8;
__global__ void __launch_bounds__(64) conv_rows(float *__restrict__ out, const float *__restrict__ past, const float *__restrict__ in, const float *__restrict__ w,
                                                const float *__restrict__ b, int batch) {
    const int i = blockIdx.x * 64 + threadIdx.x, r0 = blockIdx.y * CONV_R, n = min(CONV_R, batch - r0);
    const float4 f = ((const float4 *)w)[i];
    const float bi = b[i];
    float v[CONV_R + 3];
#pragma unroll
    for (int j = 0; j < CONV_R + 3; j++) {
        const int r = r0 + j - 3;
        v[j] = r < 0 ? past[3 * i + r + 3] : r < batch ? in[(size_t)r * 10304 + i] : 0.f;
    }
#pragma unroll
    for (int j = 0; j < CONV_R; j++) {
        if (j >= n)
            break;
        float a = fmaf(v[j + 3], f.w, bi);
        a = fmaf(v[j], f.x, a);
        a = fmaf(v[j + 1], f.y, a);
        a = fmaf(v[j + 2], f.z, a);
        out[(size_t)(r0 + j) * 6144 + i] = a / (1 + expf(-a));
    }
}
__global__ void conv_state(float *__restrict__ past, const float *__restrict__ in, int batch) {   // batch >= 3
    const int i = blockIdx.x * 64 + threadIdx.x;
#pragma unroll
    for (int j = 0; j < 3; j++)
        past[3 * i + j] = in[(size_t)(batch - 3 + j) * 10304 + i];
}
__global__ void scan(float *out, float *st, const float *z, const float *x, const float *A, const float *D,
                     const float *bias, int batch) {
    for (int row = 0; row < batch; row++, z += 10304, x += 6144, out += 4096) {
        int i = blockIdx.x, h = i / 64, g = h / 8;
        float dt = z[10240 + h] + bias[h];
        if (dt < 20)
            dt = log1pf(expf(dt));
        float decay = expf(dt * A[h]), s = 0;
        for (int j = threadIdx.x; j < 128; j += 64) {
            int k = 128 * i + j, p = 4096 + 128 * g + j;
            float v = st[k] * decay + x[i] * dt * x[p];
            st[k] = v;
            s += v * x[p + 1024];
        }
        s = sum64(s);
        if (!threadIdx.x)
            out[i] = (s + x[i] * D[h]) * (z[i] / (1 + expf(-z[i])));
    }
}
// The same recurrence for a run of prompt tokens, bit for bit, a head (64 inner channels) a group. A lane is a channel and a wave
// holds 32 of the head's 128 states in registers, so nothing but the inputs is read per token. scan's sum is a tree over j = 0 .. 63
// that pairs j with j ^ 32 first and j ^ 1 last: wave w takes the j with j % 4 = w, so it sums whole subtrees and the last two
// levels meet in LDS, eight rows at a time. scan_order first lays each row's b and c out in that order.
__global__ void scan_order(float *out, const float *x) {
    const int g = blockIdx.x, row = blockIdx.y;
    for (int i = threadIdx.x; i < 256; i += 64) {
        const int w = i / 64, m = i % 16, part = i / 16 % 4;   // part: b of j, b of j + 64, c of j, c of j + 64
        out[size_t(row) * 2048 + g * 256 + i] =
            x[size_t(row) * 6144 + 4096 + 128 * g + 4 * m + w + 64 * (part % 2) + 1024 * (part / 2)];
    }
}
__global__ void __launch_bounds__(256) scan_rows(float *out, float *st, const float *z, const float *x, const float *order,
                                                 const float *A, const float *D, const float *bias, int batch) {
    constexpr int rows = 8;
    __shared__ float part[4][rows][64];
    typedef const __attribute__((address_space(4))) float *Uniform;
    const int h = blockIdx.x, g = h / 8, lane = threadIdx.x % 64, i = h * 64 + lane;
    const int w = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    float v[32];
    float *cell = st + 128 * i + w;
#pragma unroll
    for (int m = 0; m < 16; m++) {
        v[m] = cell[4 * m];
        v[16 + m] = cell[4 * m + 64];
    }
    const Uniform in0 = (Uniform)(order + 256 * g + 64 * w);
    const float a = A[h], b0 = bias[h], d = D[h];
    for (int r0 = 0; r0 < batch; r0 += rows) {
        const int n = min(rows, batch - r0);
        for (int r = 0; r < n; r++) {
            const size_t row = r0 + r;
            float dt = z[row * 10304 + 10240 + h] + b0;
            if (dt < 20)
                dt = log1pf(expf(dt));
            const float decay = expf(dt * a), in = x[row * 6144 + i] * dt;
            const Uniform b = in0 + row * 2048, c = b + 32;
            float leaf[16];
#pragma unroll
            for (int m = 0; m < 32; m++)
                v[m] = fmaf(v[m], decay, in * b[m]);
#pragma unroll
            for (int m = 0; m < 16; m++)
                leaf[m] = fmaf(v[16 + m], c[16 + m], v[m] * c[m]);
#pragma unroll
            for (int step = 8; step; step /= 2)
#pragma unroll
                for (int m = 0; m < step; m++)
                    leaf[m] += leaf[m + step];
            part[w][r][lane] = leaf[0];
        }
        __syncthreads();
        for (int r = w; r < n; r += 4) {
            const size_t row = r0 + r;
            const float s = (part[0][r][lane] + part[2][r][lane]) + (part[1][r][lane] + part[3][r][lane]);
            const float gate = z[row * 10304 + i];
            out[row * 4096 + i] = fmaf(x[row * 6144 + i], d, s) * (gate / (1 + expf(-gate)));
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 16; m++) {
        cell[4 * m] = v[m];
        cell[4 * m + 64] = v[16 + m];
    }
}
// scan for one token with C channels a wave instead of a block a channel: their state is on its way at once, and the reductions over the
// lanes run side by side. A lane holds the same two of a channel's 128 values as in scan, and the lanes add up in sum64's order.
template <int C> __global__ void __launch_bounds__(64) scan_one(float *__restrict__ out, float *__restrict__ st, const float *__restrict__ z, const float *__restrict__ x,
                                                                const float *__restrict__ A, const float *__restrict__ D, const float *__restrict__ bias) {
    const int l = threadIdx.x, i = blockIdx.x * C, h = i / 64, g = h / 8;
    float *mine = st + (size_t)128 * i + l;
    float v[C][2], s[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        v[c][0] = mine[c * 128];
        v[c][1] = mine[c * 128 + 64];
    }
    const float *bc = x + 4096 + 128 * g + l;
    const float b0 = bc[0], b1 = bc[64], c0 = bc[1024], c1 = bc[1088];
    const CASCADE_CONST float *xs = (const CASCADE_CONST float *)(x + i);
    float dt = z[10240 + h] + bias[h];
    if (dt < 20)
        dt = log1pf(expf(dt));
    const float decay = expf(dt * A[h]);
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const float t = xs[c] * dt;
        v[c][0] = fmaf(v[c][0], decay, t * b0);
        v[c][1] = fmaf(v[c][1], decay, t * b1);
        s[c] = fmaf(v[c][1], c1, v[c][0] * c0);
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
        mine[c * 128] = v[c][0];
        mine[c * 128 + 64] = v[c][1];
    }
#pragma unroll
    for (int j = 32; j; j >>= 1) {
        float o[C];
#pragma unroll
        for (int c = 0; c < C; ++c)
            o[c] = __shfl_xor(s[c], j, 64);
#pragma unroll
        for (int c = 0; c < C; ++c)
            s[c] += o[c];
    }
    if (l < C) {
        float sum = s[0];
#pragma unroll
        for (int c = 1; c < C; ++c)
            sum = l == c ? s[c] : sum;
        const float zi = z[i + l];
        out[i + l] = (sum + x[i + l] * D[h]) * (zi / (1 + expf(-zi)));
    }
}
// scan_one for a few tokens in a row: the state stays in registers from the first to the last
template <int C> __global__ void __launch_bounds__(64) scan_few(float *__restrict__ out, float *__restrict__ st, const float *__restrict__ z, const float *__restrict__ x,
                                                                const float *__restrict__ A, const float *__restrict__ D, const float *__restrict__ bias, int batch) {
    const int l = threadIdx.x, i = blockIdx.x * C, h = i / 64, g = h / 8;
    float *mine = st + (size_t)128 * i + l;
    float v[C][2];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        v[c][0] = mine[c * 128];
        v[c][1] = mine[c * 128 + 64];
    }
    const float ah = A[h], dh = D[h], bh = bias[h];
    for (int row = 0; row < batch; ++row, z += 10304, x += 6144, out += 4096) {
        const float *bc = x + 4096 + 128 * g + l;
        const float b0 = bc[0], b1 = bc[64], c0 = bc[1024], c1 = bc[1088], zi = z[i + l % C], xl = x[i + l % C];
        const CASCADE_CONST float *xs = (const CASCADE_CONST float *)(x + i);
        float dt = z[10240 + h] + bh;
        if (dt < 20)
            dt = log1pf(expf(dt));
        const float decay = expf(dt * ah);
        float s[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float t = xs[c] * dt;
            v[c][0] = fmaf(v[c][0], decay, t * b0);
            v[c][1] = fmaf(v[c][1], decay, t * b1);
            s[c] = fmaf(v[c][1], c1, v[c][0] * c0);
        }
#pragma unroll
        for (int j = 32; j; j >>= 1) {
            float o[C];
#pragma unroll
            for (int c = 0; c < C; ++c)
                o[c] = __shfl_xor(s[c], j, 64);
#pragma unroll
            for (int c = 0; c < C; ++c)
                s[c] += o[c];
        }
        if (l < C) {
            float sum = s[0];
#pragma unroll
            for (int c = 1; c < C; ++c)
                sum = l == c ? s[c] : sum;
            out[i + l] = (sum + xl * dh) * (zi / (1 + expf(-zi)));
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
        mine[c * 128] = v[c][0];
        mine[c * 128 + 64] = v[c][1];
    }
}
// A check's top-k without its rows crossing to the host: a row's logits in 512 pieces of 256, each piece's largest value and where
// it is (of equals the lowest id). A piece with a value that is not finite answers NaN.
__global__ void top_pieces(const float *logits, float *best, int *where) {
    const int lane = threadIdx.x, c = blockIdx.x, row = blockIdx.y;
    const float *x = logits + (size_t)row * 131072 + c * 256;
    float v = x[lane];
    int at = lane;
    bool bad = !isfinite(v);
#pragma unroll
    for (int k = 1; k < 4; ++k) {
        const float u = x[lane + 64 * k];
        bad |= !isfinite(u);
        if (u > v) {
            v = u;
            at = lane + 64 * k;
        }
    }
    int flag = bad;
    for (int j = 32; j; j >>= 1) {
        const float u = __shfl_xor(v, j, 64);
        const int o = __shfl_xor(at, j, 64);
        flag |= __shfl_xor(flag, j, 64);
        if (u > v || (u == v && o < at)) {
            v = u;
            at = o;
        }
    }
    if (!lane) {
        best[row * 512 + c] = flag ? NAN : v;
        where[row * 512 + c] = c * 256 + at;
    }
}
// pieces[i] = (row, piece): its 256 values to out[i]
__global__ void top_gather(const float *logits, const int2 *pieces, float *out) {
    const int2 p = pieces[blockIdx.x];
    const float *x = logits + (size_t)p.x * 131072 + p.y * 256;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        out[(size_t)blockIdx.x * 256 + threadIdx.x + 64 * k] = x[threadIdx.x + 64 * k];
}
// Online softmax, no positional rotation in Nemotron-H.
// Eight independent segments per query. Each wave carries an unnormalised
// value sum and its own softmax maximum. Merge them in a fixed order so
// prefill and graph replay use the same key order for every absolute row.
__global__ void attention(float *out, const float *q, const __half *cache, const int *base) {
    constexpr int parts = 8;
    __shared__ float partial[parts][130];
    int pos = *base + blockIdx.y;
    int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    int i = blockIdx.y * 4096 + blockIdx.x * 128 + lane;
    float qa = q[i], qb = q[i + 64], m = -INFINITY, d = 0, a = 0, b = 0;
    int n = pos + 1;
    int stride = pos < 128 ? n : (n + parts - 1) / parts;
    for (int j = wave * stride; j < min(n, (wave + 1) * stride); ++j) {
        auto k = cache + size_t(j) * 512 + (blockIdx.x / 16) * 128 + lane;
        float s = sum64(qa * float(k[0]) + qb * float(k[64])) * 0.08838834765f;
        float mx = fmaxf(m, s), u = expf(m - mx), v = expf(s - mx);
        a = a * u + v * float(k[256]);
        b = b * u + v * float(k[320]);
        d = d * u + v;
        m = mx;
    }
    if (pos < 128) {
        if (!wave) {
            out[i] = a / d;
            out[i + 64] = b / d;
        }
        return;
    }
    partial[wave][lane] = a;
    partial[wave][lane + 64] = b;
    if (!lane) {
        partial[wave][128] = m;
        partial[wave][129] = d;
    }
    __syncthreads();
    if (wave)
        return;
    float mx = partial[0][128];
    for (int j = 1; j < parts; j++)
        mx = fmaxf(mx, partial[j][128]);
    a = b = d = 0;
    for (int j = 0; j < parts; j++) {
        float w = expf(partial[j][128] - mx);
        d += partial[j][129] * w;
        a += partial[j][lane] * w;
        b += partial[j][lane + 64] * w;
    }
    out[i] = a / d;
    out[i + 64] = b / d;
}
// The same attention with a lane a key instead of a lane a value, so no score needs a reduction over the lanes (the reduction is
// what a key cost above: six __shfl_xor wait 270 ns for the block's LDS unit). A block is one wave with one piece of a kv head's
// keys for the 16 q heads that share them, so a key is read once and not 16 times. It takes 64 keys at a time: first a lane a key
// (the scores), then a lane two of the 128 values (the weighted sum). The pieces are cut by the row's position alone, so prefill and
// graph replay add the keys in the same order. part [row][piece][q head]: 128 unnormalised sums, the maximum, the weight sum.
// attention_sum adds a row's pieces in order.
constexpr int PARTS = 128, PART = 130, ROWS = 16;   // ROWS: rows a launch (part holds ROWS * PARTS * 32 * PART floats)
struct FMax { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };
struct FAdd { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };
// G: the q heads a wave takes. 16 reads each key once; one token of a short chat takes fewer, as its waves have one round of keys each.
template <int G = 16> __global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2)))
attention_keys(float *__restrict__ part, const float *__restrict__ q, const __half *__restrict__ cache, const int *base, int first) {
    constexpr int HD = 128;
    __shared__ float weight[64][G];
    const int first_q = blockIdx.x * G, kh = first_q / 16, row = blockIdx.y, piece = blockIdx.z, lane = threadIdx.x;
    const int n = *base + first + row + 1;
    const int len = ((n + PARTS - 1) / PARTS + 63) / 64 * 64, j0 = min(n, piece * len), j1 = min(n, j0 + len);
    float *p = part + (((size_t)row * PARTS + piece) * 32 + first_q) * PART;
    if (j0 >= j1) {
        if (lane < G) {
            p[lane * PART + HD] = -INFINITY;
            p[lane * PART + HD + 1] = 0;
        }
        return;
    }
    const CASCADE_CONST float *qs = (const CASCADE_CONST float *)(q + ((size_t)row * 32 + first_q) * HD);
    float a[G][2], m[G], d[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        d[g] = a[g][0] = a[g][1] = 0;
    }
    for (int t = j0; t < j1; t += 64) {
        const int cnt = min(64, j1 - t);
        const bool mine = lane < cnt;
        const __half *k = cache + (size_t)(t + (mine ? lane : 0)) * 512 + kh * HD;
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g)
            s[g] = 0;
        for (int i = 0; i < HD; i += 32) {   // four loads in flight
            uint4 b[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                b[c] = *(const uint4 *)(k + i + 8 * c);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t h[4] = {b[c].x, b[c].y, b[c].z, b[c].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(__builtin_bit_cast(__half2, h[j]));
#pragma unroll
                    for (int g = 0; g < G; ++g)
                        s[g] = fmaf(f.y, qs[g * HD + i + 8 * c + 2 * j + 1], fmaf(f.x, qs[g * HD + i + 8 * c + 2 * j], s[g]));
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sc = s[g] * 0.08838834765f;
            const float mx = fmaxf(fold64(mine ? sc : -INFINITY, FMax()), m[g]);
            const float u = expf(m[g] - mx), e = mine ? expf(sc - mx) : 0.0f;
            weight[lane][g] = e;
            d[g] = d[g] * u + fold64(e, FAdd());
            m[g] = mx;
            a[g][0] *= u;
            a[g][1] *= u;
        }
        __syncthreads();
        for (int j = 0; j < 64; j += 4) {   // four keys' loads in flight; a lane holds values 2 lane and 2 lane + 1
            if (j >= cnt)
                break;
            uint32_t b[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                b[c] = ((const uint32_t *)(cache + (size_t)(t + min(j + c, cnt - 1)) * 512 + 256 + kh * HD))[lane];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 f = __half22float2(__builtin_bit_cast(__half2, b[c]));
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float e = weight[j + c][g];   // 0 past the last key
                    a[g][0] = fmaf(f.x, e, a[g][0]);
                    a[g][1] = fmaf(f.y, e, a[g][1]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        p[g * PART + 2 * lane] = a[g][0];
        p[g * PART + 2 * lane + 1] = a[g][1];
        if (lane < 2)
            p[g * PART + HD + lane] = lane ? d[g] : m[g];
    }
}
// the pieces of a head and row added in order, four waves a quarter of them each
__global__ void __launch_bounds__(256) attention_sum(float *out, const float *__restrict__ part, const int *base, int first) {
    constexpr int HD = 128;
    __shared__ float l[4], sum[4][HD];
    const int head = blockIdx.x, row = blockIdx.y, wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int n = *base + first + row + 1, len = ((n + PARTS - 1) / PARTS + 63) / 64 * 64;
    const int used = (n + len - 1) / len, each = (used + 3) / 4, j0 = min(used, wave * each), j1 = min(used, j0 + each);
    const float *p = part + ((size_t)row * PARTS * 32 + head) * PART;
    const size_t step = (size_t)32 * PART;
    float mx = -INFINITY;
    for (int j = j0 + lane; j < j1; j += 64)
        mx = fmaxf(mx, p[j * step + HD]);
    mx = fold64(mx, FMax());
    if (!lane)
        l[wave] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(l[0], l[1]), fmaxf(l[2], l[3]));
    __syncthreads();
    float a[2] = {0, 0}, d = 0;
    for (int j = j0; j < j1; j += 4) {
        float m[4], t[4], v[4][2];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float *o = p + min(j + c, j1 - 1) * step;
            m[c] = o[HD];
            t[c] = o[HD + 1];
            v[c][0] = o[lane];
            v[c][1] = o[64 + lane];
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (j + c >= j1)
                break;
            const float u = expf(m[c] - mx);
            d += t[c] * u;
            a[0] = fmaf(v[c][0], u, a[0]);
            a[1] = fmaf(v[c][1], u, a[1]);
        }
    }
    if (!lane)
        l[wave] = d;
    sum[wave][lane] = a[0];
    sum[wave][64 + lane] = a[1];
    __syncthreads();
    d = l[0] + l[1] + l[2] + l[3];
    const int i = threadIdx.x;
    if (i < HD)
        out[((size_t)row * 32 + head) * HD + i] = (sum[0][i] + sum[1][i] + sum[2][i] + sum[3][i]) / d;
}
__global__ void save(__half *dst, const float *src, int batch, const int *pos) {
    dst += size_t(*pos) * 512;
    int i = blockIdx.x * 64 + threadIdx.x;
    dst[blockIdx.y * 512 + i] = __half(src[(i / 256 * batch + blockIdx.y) * 256 + i % 256]);
}
constexpr int recurrent = 4096 * 128 + 6144 * 3;
constexpr int padded_rows = Cascade::chunk * 6 + 128 * 7;
constexpr size_t work_main = 131072 + Cascade::chunk * (3 * 2688 + 10304 + 4096 + 18) + (size_t)padded_rows * (1856 + 2688 + 756 + 5) + 4;
constexpr size_t work_part = (size_t)ROWS * PARTS * 32 * PART;
// the work buffer after a pass's own buffers: the attention's pieces, a copy of the state for a check, a check's logits
constexpr size_t snap_floats = (size_t)23 * recurrent;
constexpr size_t check_snap = (work_main + work_part) * 4;   // bytes into the work buffer
// behind a check's logits rows, its top-k: [few][512] largest values and their ids, then up to 96 pieces a row and their 256 values
constexpr int TOP_NP = 512, TOP_MAXP = 96;
constexpr size_t top_floats = (size_t)Cascade::few * TOP_NP * 2 + (size_t)Cascade::few * TOP_MAXP * (2 + 256);
} // namespace
static constexpr char pattern[] = "SESESAESESESAESESESAESESESAESESESAESESESESAESESESESE";
size_t Cascade::validate(const GGUFFile &f, const ModelConfig &mc, std::vector<const TensorInfo *> &tensors) {
    const auto &c = mc.qwen;
    tensors.clear();
    if (!matches(mc) || mc.qwen.n_vocab != 131072 || mc.qwen.eps != 1e-5f || mc.qwen.n_head != 32 ||
        f.get_int(".expert_used_count") != 6 || f.get_f(".expert_weights_scale") != 2.5 || !c.exp_weights_norm ||
        c.n_embd != 2688 || c.head_dim != 128 || c.n_expert != 128 || c.n_shexp != 1 || c.expert_ff != 1856 ||
        c.shexp_ff != 3712 || c.ssm_inner != 4096 || c.ssm_state != 128 || c.ssm_conv != 4 ||
        c.ssm_v_heads != 64 || c.ssm_k_heads != 8 || c.n_ctx_train > 1048576 ||
        f.get_int(".attention.value_length") != 128 || f.get_int(".expert_group_count", 1) != 1)
        throw std::runtime_error("expected Cascade-3 30B configuration");
    size_t bytes = 0;

    // The token embedding is read by readw. The expert matrices need a packed kernel that takes item lists, the other matrices
    // any packed kernel, and those whose input is at hand as floats may be BF16 or F16 too (ssm_out is in many files).
    auto supported = [](const TensorInfo &w) {
        const bool floats = w.type == GGML_TYPE_BF16 || w.type == GGML_TYPE_F16;
        switch (w.type) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return w.name != "token_embd.weight";
        default:
            return floats && w.ne[2] == 1 && w.name.find("ffn_down_shexp") == std::string::npos;
        }
    };
    auto require = [&](std::string name, int a, int b, int c, ggml_type t = GGML_TYPE_COUNT) {
        auto w = f.find(name);
        if (!w || w->ne[0] != a || w->ne[1] != b || w->ne[2] != c || w->ne[3] != 1 ||
            (t != GGML_TYPE_COUNT ? w->type != t : !supported(*w)))
            throw std::runtime_error("Cascade: unsupported shape or type for " + name + (w ? std::string(" (") + ggml_type_name(w->type) + ")" : " (missing)"));
        tensors.push_back(w);
        const size_t size =
            w->type == GGML_TYPE_F32 || name == "token_embd.weight" ? w->nbytes : weight_layout(*w).bytes;
        bytes += ((size + 255) & ~size_t(255)) + 256;
    };
    require("output.weight", 2688, 131072, 1);
    require("output_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
    require("token_embd.weight", 2688, 131072, 1);
    for (int i = 0; i < 52; i++) {
        std::string p = "blk." + std::to_string(i) + ".";
        if (pattern[i] == 'S') {
            require(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            require(p + "ssm_a", 1, 64, 1, GGML_TYPE_F32);
            require(p + "ssm_conv1d.bias", 6144, 1, 1, GGML_TYPE_F32);
            require(p + "ssm_conv1d.weight", 4, 6144, 1, GGML_TYPE_F32);
            require(p + "ssm_d", 1, 64, 1, GGML_TYPE_F32);
            require(p + "ssm_dt.bias", 64, 1, 1, GGML_TYPE_F32);
            require(p + "ssm_in.weight", 2688, 10304, 1);
            require(p + "ssm_norm.weight", 512, 8, 1, GGML_TYPE_F32);
            require(p + "ssm_out.weight", 4096, 2688, 1);
        }
        if (pattern[i] == 'E') {
            require(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            require(p + "exp_probs_b.bias", 128, 1, 1, GGML_TYPE_F32);
            require(p + "ffn_down_exps.weight", 1856, 2688, 128);
            require(p + "ffn_down_shexp.weight", 3712, 2688, 1);
            require(p + "ffn_gate_inp.weight", 2688, 128, 1, GGML_TYPE_F32);
            require(p + "ffn_up_exps.weight", 2688, 1856, 128);
            require(p + "ffn_up_shexp.weight", 2688, 3712, 1);
        }
        if (pattern[i] == 'A') {
            require(p + "attn_k.weight", 2688, 256, 1);
            require(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            require(p + "attn_output.weight", 4096, 2688, 1);
            require(p + "attn_q.weight", 2688, 4096, 1);
            require(p + "attn_v.weight", 2688, 256, 1);
        }
    }
    if (tensors.size() != f.tensors().size())
        throw std::runtime_error("unexpected Cascade tensors");
    return bytes;
}
struct Cascade::Engine {
    struct Layer {
        const float *norm, *conv, *bias, *dt, *a, *d, *groupNorm, *router, *correction;
        const DevMat *in, *out, *q, *k, *v, *up, *down, *sharedUp, *sharedDown;
        int upWidth, downWidth;
        bool affine, both;   // both: cascade_mv takes the layer
    } layers[52]{};
    Weights weights;
    DevBuf embedding, input;
    int type;
    const float *finalNorm;
    const DevMat *head;
    hipStream_t stream = nullptr;
    std::unique_ptr<Gemm> gemm;
    DGraphs graph;
    DStepBuf step;
    std::map<std::string, double> laps;   // G9_CASCADE_PROF: ms a section of a prompt pass
    std::chrono::steady_clock::time_point lap_t;
    long lap_n = 0;
    const bool prof = getenv("G9_CASCADE_PROF") && atoi(getenv("G9_CASCADE_PROF"));
    // G9_CASCADE_CHECK_GROUP=0: a check's experts a row, as a decode step. G9_CASCADE_CHECK_SCAN=0: its scan through memory.
    const bool check_group = !getenv("G9_CASCADE_CHECK_GROUP") || atoi(getenv("G9_CASCADE_CHECK_GROUP")) != 0;
    const bool check_scan = !getenv("G9_CASCADE_CHECK_SCAN") || atoi(getenv("G9_CASCADE_CHECK_SCAN")) != 0;
    // The kernels for a token by itself, for a check's few and for a pass's router and conv: the sums of the ones they replace, bit for bit.
    // G9_CASCADE_ONE=0: the old ones.
    const bool one = !getenv("G9_CASCADE_ONE") || atoi(getenv("G9_CASCADE_ONE")) != 0;
    bool narrow = true;   // every expert matrix has the two-column item kernels
    bool wide, even, mixed, keys, full;   // full: fp32 for the prompt's matrices that are not quantized (ssm_out)
    Engine(const GGUFFile &f) {
        auto &emb = f.at("token_embd.weight");
        // The mixed Q5_0/Q5_1 family needs separate affine offsets. Uniform
        // Q5_1 keeps the shared packed kernels, which have lower KLD there.
        type = emb.type;
        mixed = type == GGML_TYPE_Q5_0;
        even = type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_IQ4_NL;
        embedding.alloc(emb.nbytes);
        upload_pageable(embedding.p, f.data(emb), emb.nbytes, nullptr);
        weights.load(
            f, [](const TensorInfo &t) { return t.type != GGML_TYPE_F32; },
            [](const TensorInfo &t) { return t.name == "token_embd.weight"; });
        finalNorm = weights.vec("output_norm.weight");
        head = &weights.mat("output.weight");
        for (int i = 0; i < 52; i++) {
            auto &l = layers[i];
            auto p = "blk." + std::to_string(i) + ".";
            auto mat = [&](const char *name) { return &weights.mat(p + name + ".weight"); };
            auto vec = [&](const char *name) { return weights.vec(p + name); };
            l.norm = vec("attn_norm.weight");
            if (pattern[i] == 'S') {
                l.in = mat("ssm_in");
                l.out = mat("ssm_out");
                l.conv = vec("ssm_conv1d.weight");
                l.bias = vec("ssm_conv1d.bias");
                l.dt = vec("ssm_dt.bias");
                l.a = vec("ssm_a");
                l.d = vec("ssm_d");
                l.groupNorm = vec("ssm_norm.weight");
            } else if (pattern[i] == 'A') {
                l.q = mat("attn_q");
                l.k = mat("attn_k");
                l.v = mat("attn_v");
                l.out = mat("attn_output");
            } else {
                l.up = mat("ffn_up_exps");
                l.down = mat("ffn_down_exps");
                l.sharedUp = mat("ffn_up_shexp");
                l.sharedDown = mat("ffn_down_shexp");
                l.router = vec("ffn_gate_inp.weight");
                l.correction = vec("exp_probs_b.bias");
                l.affine = mixed && l.down->L.type == GGML_TYPE_Q5_1;
                l.both = one && !l.affine && cascade_mv_ok(*l.up, *l.sharedUp) && cascade_mv_ok(*l.down, *l.sharedDown);
                l.upWidth = mv_q8_items_nt(*l.up);
                l.downWidth = mv_q8_items_nt(*l.down);
                narrow = narrow && mv_q8_items_w_ok(*l.up) && mv_q8_items_w_ok(*l.down);
                if (!l.upWidth || !l.downWidth || l.upWidth > 8 || l.downWidth > 8)
                    throw std::runtime_error("Cascade needs packed expert weights");
            }
        }
        step.alloc();
        input.alloc(chunk * 4);
        full = !getenv("G9_CASCADE_SSM_OUT_F32") || atoi(getenv("G9_CASCADE_SSM_OUT_F32")) != 0;
        keys = !getenv("G9_CASCADE_KEYS") || atoi(getenv("G9_CASCADE_KEYS")) != 0;   // attention_keys; 0: the attention of 2.2.4
        G9_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        // Runs of 16 tokens and more go through the prompt kernels, which round differently from the decode kernels, as on the
        // other models. G9_CASCADE_GEMM=0: every row bit for bit as decode() computes it.
        wide = !getenv("G9_CASCADE_GEMM") || atoi(getenv("G9_CASCADE_GEMM")) != 0;
        if (wide) {
            try {
                gemm = std::make_unique<Gemm>(stream);
                gemm->set_even(even);
            } catch (...) {
                (void)hipStreamDestroy(stream);
                throw;
            }
        }
    }
    ~Engine() {
        for (auto &[k, v] : laps)
            fprintf(stderr, "cascade: %-22s %9.1f ms, %.3f ms a token\n", k.c_str(), v, v / std::max(1L, lap_n));
        graph.invalidate();
        gemm.reset();
        if (stream)
            (void)hipStreamDestroy(stream);
    }
};
Cascade::Cascade(const GGUFFile &f, int ctx) : capacity(ctx) {
    auto mc = load_config(f);
    std::vector<const TensorInfo *> tensors;
    size_t bytes = validate(f, mc, tensors);
    if (ctx <= 0)
        throw std::invalid_argument("invalid Cascade context");
    size_t free, total;
    G9_CK(hipMemGetInfo(&free, &total));
    auto plan = plan_memory(mc, bytes, free, ctx, 1, KvType::F16, 0);
    fprintf(stderr, "%s\n", plan.summary().c_str());
    work.alloc(plan.scratch);
    state.alloc(plan.state_per_slot);
    kv.alloc(ctx * plan.kv_per_token);
    engine = std::make_unique<Engine>(f);
    reset();
}
Cascade::~Cascade() {
    if (engine)
        (void)hipStreamSynchronize(engine->stream);
    if (top_host)
        (void)hipHostFree(top_host);
}
void Cascade::reset() {
    history.clear();
    G9_CK(hipMemsetAsync(state.p, 0, state.n, engine->stream));
}
hipStream_t Cascade::stream() const { return engine->stream; }
FitPlan Cascade::fit(const GGUFFile &f, const ModelConfig &mc, bool card) {
    std::vector<const TensorInfo *> tensors;
    FitPlan p;
    p.weights = validate(f, mc, tensors);
    const auto plan = plan_memory(mc, p.weights, ~size_t(0) / 4, 1024, 1, KvType::F16, 0);
    p.per_token = plan.kv_per_token;
    p.per_slot = plan.state_per_slot;
    p.fixed = plan.scratch + (size_t(512) << 20);   // the planner's reserve
    if (card) {
        p.free = device_free_bytes();
        p.total = device_total_bytes();
    }
    return p;
}
void Cascade::read(const int32_t *tokens, int n, bool logits) {
    if (n < 1 || n > chunk || size_t(n) > capacity - history.size())
        throw std::invalid_argument("Cascade read length");
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= n_vocab())
            throw std::out_of_range("Cascade token");
    forward(tokens, n, logits);
}
void Cascade::check(const int32_t *tokens, int n) {
    if (n < 1 || n > few || size_t(n) > capacity - history.size())
        throw std::invalid_argument("Cascade check length");
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= n_vocab())
            throw std::out_of_range("Cascade token");
    if (state.n != snap_floats * 4)
        throw std::logic_error("Cascade state size");
    if (n > 1)   // one column is always kept
        G9_CK(hipMemcpyAsync(work.as<char>() + check_snap, state.p, state.n, hipMemcpyDeviceToDevice, engine->stream));
    checked.assign(tokens, tokens + n);
    forward(tokens, n, true, true);
}
void Cascade::keep(int n) {
    const int read = (int)checked.size();
    if (n < 1 || n > read)
        throw std::invalid_argument("Cascade keep");
    if (n < read) {   // the state as it was before the check, then the kept tokens again
        history.resize(history.size() - read);
        G9_CK(hipMemcpyAsync(state.p, work.as<char>() + check_snap, state.n, hipMemcpyDeviceToDevice, engine->stream));
        forward(checked.data(), n, false);
    }
    checked.clear();
}
void Cascade::check_logits_to_host(float *dest, int row) {
    G9_CK(hipMemcpyAsync(dest, work.as<char>() + check_snap + snap_floats * 4 + (size_t)row * 131072 * 4, 131072 * 4, hipMemcpyDeviceToHost, engine->stream));
    G9_CK(hipStreamSynchronize(engine->stream));
    for (int i = 0; i < n_vocab(); i++)
        if (!std::isfinite(dest[i]))
            throw std::runtime_error("Cascade nonfinite logits");
}
// The card finds each row's 512 piece maxima; the host then needs only the pieces that can hold one of the K largest: those whose
// maximum reaches the K-th largest maximum. Same picks as a scan of the whole row: the largest first, of equals the lower id first.
void Cascade::topk(int rows, int K, int32_t *ids, float *vals) {
    if (rows < 1 || rows > few || K < 1 || K > 64)
        throw std::invalid_argument("Cascade top-k");
    auto &e = *engine;
    constexpr int NP = TOP_NP, MAXP = TOP_MAXP;   // pieces a row; pieces a row the host may ask for
    if (!top_host)
        G9_CK(hipHostMalloc((void **)&top_host, (size_t)few * 131072 * 4, hipHostMallocDefault));
    const float *logits = (const float *)(work.as<char>() + check_snap + snap_floats * 4);
    float *best = (float *)logits + (size_t)few * 131072, *bh = top_host;
    int *where = (int *)(best + few * NP), *wh = (int *)(bh + few * NP);
    top_pieces<<<dim3(NP, rows), 64, 0, e.stream>>>(logits, best, where);
    G9_CK(hipMemcpyAsync(bh, best, (size_t)few * NP * 8, hipMemcpyDeviceToHost, e.stream));
    G9_CK(hipStreamSynchronize(e.stream));
    for (int i = 0; i < rows * NP; i++)
        if (!std::isfinite(bh[i]))
            throw std::runtime_error("Cascade nonfinite logits");
    if (K == 1) {
        for (int r = 0; r < rows; r++) {
            int c = 0;
            for (int i = 1; i < NP; i++)
                if (bh[r * NP + i] > bh[r * NP + c])
                    c = i;
            ids[r] = wh[r * NP + c];
            vals[r] = bh[r * NP + c];
        }
        return;
    }
    int2 *ph = (int2 *)(wh + few * NP);
    float *vh = (float *)(ph + few * MAXP);
    int n = 0, first[few + 1];
    bool whole = false;
    for (int r = 0; r < rows && !whole; r++) {
        float m[NP];
        std::copy(bh + r * NP, bh + (r + 1) * NP, m);
        std::nth_element(m, m + K - 1, m + NP, std::greater<float>());
        const float t = m[K - 1];
        first[r] = n;
        for (int i = 0; i < NP; i++)
            if (bh[r * NP + i] >= t) {
                if (n - first[r] == MAXP) {
                    whole = true;
                    break;
                }
                ph[n++] = make_int2(r, i);
            }
    }
    first[rows] = n;
    if (whole) {   // many equal values: the rows themselves
        G9_CK(hipMemcpyAsync(top_host, logits, (size_t)rows * 131072 * 4, hipMemcpyDeviceToHost, e.stream));
        G9_CK(hipStreamSynchronize(e.stream));
    } else {
        int2 *pd = (int2 *)(where + few * NP);
        float *vd = (float *)(pd + few * MAXP);
        G9_CK(hipMemcpyAsync(pd, ph, (size_t)n * 8, hipMemcpyHostToDevice, e.stream));
        top_gather<<<n, 64, 0, e.stream>>>(logits, pd, vd);
        G9_CK(hipMemcpyAsync(vh, vd, (size_t)n * 256 * 4, hipMemcpyDeviceToHost, e.stream));
        G9_CK(hipStreamSynchronize(e.stream));
    }
    for (int r = 0; r < rows; r++) {
        float *v = vals + (size_t)r * K;
        int32_t *id = ids + (size_t)r * K;
        int k = 0;   // v[0 .. k) sorted, the largest first, of equals the lower id first
        auto take = [&](const float *lg, int from, int count) {
            for (int i = 0; i < count; i++) {
                const float x = lg[i];
                if (k == K && x <= v[K - 1])
                    continue;
                int j = k < K ? k++ : K - 1;
                for (; j > 0 && v[j - 1] < x; j--) {
                    v[j] = v[j - 1];
                    id[j] = id[j - 1];
                }
                v[j] = x;
                id[j] = from + i;
            }
        };
        if (whole)
            take(top_host + (size_t)r * 131072, 0, 131072);
        else
            for (int i = first[r]; i < first[r + 1]; i++)
                take(vh + (size_t)i * 256, ph[i].y * 256, 256);
    }
}
void Cascade::rewind(size_t pos) {
    if (pos > history.size())
        throw std::out_of_range("Cascade rewind");
    auto old = history;
    old.resize(pos);
    reset();
    if (pos)
        prefill(old);
}
bool Cascade::prefill(const std::vector<int32_t> &tokens, const std::function<bool()> &cancelled) {
    if (tokens.empty() || tokens.size() > capacity - history.size())
        throw std::invalid_argument("Cascade prompt length");
    for (auto t : tokens)
        if (t < 0 || t >= n_vocab())
            throw std::out_of_range("Cascade token");
    for (size_t i = 0; i < tokens.size(); i += chunk) {
        if (cancelled && cancelled()) {
            reset();
            return false;
        }
        int n = std::min<size_t>(chunk, tokens.size() - i);
        forward(tokens.data() + i, n, i + n == tokens.size());
    }
    return true;
}
void Cascade::logits_to_host(float *dest) {
    if (history.empty())
        throw std::logic_error("no Cascade logits");
    G9_CK(hipMemcpyAsync(dest, work.p, 131072 * 4, hipMemcpyDeviceToHost, engine->stream));
    G9_CK(hipStreamSynchronize(engine->stream));
    for (int i = 0; i < n_vocab(); i++)
        if (!std::isfinite(dest[i]))
            throw std::runtime_error("Cascade nonfinite logits");
}
void Cascade::decode(int32_t token) {
    if (token < 0 || token >= 131072 || history.size() >= capacity)
        throw std::out_of_range("Cascade token or position");
    forward(&token, 1, true);
}
void Cascade::forward(const int32_t *tokens, int batch, bool output, bool all) {
    auto &e = *engine;
    auto stream = e.stream;
    int pos = history.size();
    // DStepBuf is ordered by the stream. This avoids a pageable host
    // copy racing the first kernel in a replayed graph.
    const bool small = batch <= few;   // a graph can hold it: the tokens in the step's slots, the experts without a host round trip
    if (small && batch > 1) {
        int at[few];
        for (int i = 0; i < batch; i++)
            at[i] = pos + i;
        e.step.set_n(stream, batch, tokens, at);
    } else
        e.step.set(stream, 0, tokens[0], pos);
    // A few rows share experts (8 rows of a check: 56 % of their 48 picks are distinct, 83 % for 2 rows): the prompt's grouping with
    // items of two rows, for an expert's weights to cross the memory once. It asks the host for the item count, so no graph.
    const bool grouped = !small || (batch > 1 && e.check_group && e.narrow);
    if (!small)
        G9_CK(hipMemcpyAsync(e.input.p, tokens, batch * 4, hipMemcpyHostToDevice, stream));
    const bool spread = batch == 1 && e.one && pos < 2048;   // one token of a short chat: its heads over more waves
    auto run = [&] {
        // Each expert wastes at most seven rows when both item widths are
        // powers of two <= 8. Only real rows appear in the inverse map.
        constexpr int padded = padded_rows;
        auto logits = work.as<float>(), x = logits + 131072, y = x + chunk * 2688, z = y + chunk * 2688,
             a = z + chunk * 2688, b = a + chunk * 10304, c = b + padded * 1856, qbuf = c + padded * 2688,
             tmp = qbuf + chunk * 4096, scores = tmp + padded * 756;
        int *ids = (int *)(scores + 6 * chunk), *perm = ids + 6 * chunk, *src = perm + 6 * chunk,
            *used = src + padded;   // group_rows' three totals
        auto iu = reinterpret_cast<int2 *>(used + 4), idn = iu + padded;
        // behind them: attention_keys' pieces, then a check's copy of the state, its logits and its top-k
        static_assert(check_snap + (snap_floats + (size_t)few * 131072 + top_floats) * 4 <= scratch_bytes);
        float *part = logits + work_main;
        const int *base = e.step.pos();
        const bool prof = e.prof && batch > 1;
        auto lap = [&](const char *what) {
            if (!prof)
                return;
            G9_CK(hipStreamSynchronize(stream));
            const auto now = std::chrono::steady_clock::now();
            e.laps[what] += std::chrono::duration<double, std::milli>(now - e.lap_t).count();
            e.lap_t = now;
        };
        if (prof) {
            G9_CK(hipStreamSynchronize(stream));
            e.lap_t = std::chrono::steady_clock::now();
            e.lap_n += batch;
        }
        auto quant = [&](float *in, float *out, int cols, int rows, bool relu = false) {
            int count = cols * rows;
            auto dst = reinterpret_cast<Activation *>(out);
            if (relu) {
                if (e.even)
                    pack<true, true><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
                else
                    pack<true, false><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
            } else if (e.even)
                pack<false, true><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
            else
                quantize_q8_1(in, out, cols, rows, stream);
        };
        auto dense = [&](const DevMat *m, float *dst, float *in, int nt, bool ready = false) {
            if (nt >= 16 && e.wide) {
                if (e.full && !m->quant())
                    e.gemm->run_f32(*m, in, m->L.K, dst, m->L.N, nt);
                else
                    e.gemm->run(*m, in, m->L.K, dst, m->L.N, nt);
                return;
            }
            if (!m->quant()) {
                mv_f32(*m, 0, in, m->L.K, dst, m->L.N, nt, stream);
                return;
            }
            if (!ready)
                quant(in, qbuf, m->L.K, nt);
            if (e.mixed && m->L.type == GGML_TYPE_Q5_1) {
                affine_dot<<<dim3(m->L.N / 8, nt), 64, 0, stream>>>(m->d, (Activation *)qbuf, dst, m->L.K, m->L.N,
                                                                    nullptr, false);
                return;
            }
            mv_q8(*m, 0, qbuf, m->L.K / 32, dst, m->L.N, nt, stream);
        };
        if (batch >= 16 && e.wide)
            e.gemm->begin();
        embed<<<dim3(42, batch), 64, 0, stream>>>(x, e.embedding.as<float>(), e.type, small ? e.step.tok() : e.input.as<int>(),
                                                  small ? int(sizeof(DStepSlot) / 4) : 1);
        auto st = state.as<float>();
        auto cache = kv.as<__half>();
        bool parts = false;   // z holds the layer's output as eight partial sums
        bool ready = false;   // one token: y and qbuf already hold the row's norm and its q8_1, from the layer before
        for (auto &l : e.layers) {
            if (!ready)
                norm<2688><<<batch, 64, 0, stream>>>(y, x, l.norm, 2688, 1);
            lap("norm");
            if (l.in) {
                dense(l.in, a, y, batch, ready);
                lap("S in");
                if (batch >= 3 && e.one) {
                    conv_rows<<<dim3(96, (batch + CONV_R - 1) / CONV_R), 64, 0, stream>>>(b, st, a + 4096, l.conv, l.bias, batch);
                    conv_state<<<96, 64, 0, stream>>>(st, a + 4096, batch);
                } else
                    conv<<<96, 64, 0, stream>>>(b, st, a + 4096, l.conv, l.bias, batch);
                lap("S conv");
                if (batch > 1 && batch < 16 && e.one)
                    scan_few<8><<<512, 64, 0, stream>>>(c, st + 6144 * 3, a, b, l.a, l.d, l.dt, batch);
                else if (batch >= 16 || (all && batch > 1 && e.check_scan)) {   // the same sums as scan's, bit for bit
                    scan_order<<<dim3(8, batch), 64, 0, stream>>>(y, b);
                    scan_rows<<<64, 256, 0, stream>>>(c, st + 6144 * 3, a, b, y, l.a, l.d, l.dt, batch);
                } else if (batch == 1 && e.one)
                    scan_one<8><<<512, 64, 0, stream>>>(c, st + 6144 * 3, a, b, l.a, l.d, l.dt);
                else
                    scan<<<4096, 64, 0, stream>>>(c, st + 6144 * 3, a, b, l.a, l.d, l.dt, batch);
                lap("S scan");
                if (batch == 1 && e.one)
                    norm8_ahead<<<8 + std::min<size_t>(128, l.out->L.mat_bytes / 16384), 64, 0, stream>>>(b, c, l.groupNorm, l.out->d);
                else
                norm<512><<<8 * batch, 64, 0, stream>>>(b, c, l.groupNorm, 512, 8);
                lap("S norm8");
                parts = (batch == 1 ? &l != e.layers + 51 : small) && e.one && l.out->L.type == GGML_TYPE_BF16 && !l.out->L.rem && mv_q8_waves(l.out->L, false) == 8 && l.out->L.nsb_full >= 8;
                if (parts)
#define CASCADE_PARTS(N) case N: bf16_parts<N><<<dim3(8, l.out->L.n_rg), 64, 0, stream>>>(l.out->d, b, z, l.out->L.rg_bytes, l.out->L.nsb_full, 2688); break;
                    switch (batch) {
                        CASCADE_PARTS(1) CASCADE_PARTS(2) CASCADE_PARTS(3) CASCADE_PARTS(4) CASCADE_PARTS(5) CASCADE_PARTS(6) CASCADE_PARTS(7) CASCADE_PARTS(8)
                    }
#undef CASCADE_PARTS
                else
                    dense(l.out, z, b, batch);
                lap("S out");
                st += recurrent;
            } else if (l.q) {
                if (batch >= 16 && e.wide) {
                    const DevMat *m[] = {l.q, l.k, l.v};
                    float *o[] = {a, b, b + batch * 256};
                    e.gemm->run_multi(m, 3, y, 2688, o, batch);
                } else {
                    dense(l.q, a, y, batch, ready);
                    if (!l.q->quant())
                        quant(y, qbuf, 2688, batch);   // k and v read it
                    if (batch != 1 || !l.k->quant() || !l.v->quant() || !mv_q8_pair(*l.k, qbuf, b, *l.v, qbuf, b + 256, stream)) {
                        dense(l.k, b, y, batch, true);
                        dense(l.v, b + 256 * batch, y, batch, true);
                    }
                }
                lap("A qkv");
                save<<<dim3(8, batch), 64, 0, stream>>>(cache, b, batch, base);
                lap("A save");
                if (e.keys)
                    for (int r = 0; r < batch; r += ROWS) {
                        const int nr = std::min(ROWS, batch - r);
                        if (spread)
                            attention_keys<2><<<dim3(16, nr, PARTS), 64, 0, stream>>>(part, a + (size_t)r * 4096, cache, base, r);
                        else
                            attention_keys<><<<dim3(2, nr, PARTS), 64, 0, stream>>>(part, a + (size_t)r * 4096, cache, base, r);
                        attention_sum<<<dim3(32, nr), 256, 0, stream>>>(c + (size_t)r * 4096, part, base, r);
                    }
                else if (batch >= 16 && e.wide)
                    e.gemm->attn(a, cache, cache + 256, nullptr, c, batch, pos, 32, 2, 128, 0.08838834765f, 0, 512, 128);
                else
                    attention<<<dim3(32, batch), 512, 0, stream>>>(c, a, cache, base);
                lap("A attention");
                dense(l.out, z, c, batch);
                lap("A out");
                cache += capacity * 512;
            } else {
                if (batch >= 2 && e.one)
                    router_rows<8, 4><<<dim3(16, (batch + 3) / 4), 64, 0, stream>>>(a, y, l.router, batch);
                else
                    router<<<dim3(128, batch), 64, 0, stream>>>(a, y, l.router);
                lap("E router");
                route<<<batch, 64, 0, stream>>>(a, l.correction, ids, scores);
                lap("E route");
                if (!ready)
                    quant(y, qbuf, 2688, batch);
                lap("E pack");
                if (batch == 1 && l.both) {   // the experts and the shared one side by side
                    cascade_mv(*l.up, ids, qbuf, 0, b, 1856, *l.sharedUp, qbuf, a, stream);
                    lap("E up");
                    constexpr int ne = 6 * 1856, ns = 3712;
                    if (e.even)
                        pack_two<true><<<(ne + 255) / 256 + (ns + 255) / 256, 256, 0, stream>>>(b, (Activation *)tmp, ne, a, (Activation *)qbuf, ns);
                    else
                        pack_two<false><<<(ne + 255) / 256 + (ns + 255) / 256, 256, 0, stream>>>(b, (Activation *)tmp, ne, a, (Activation *)qbuf, ns);
                    lap("E pack two");
                    cascade_mv(*l.down, ids, tmp, 1856 / 32, c, 2688, *l.sharedDown, qbuf, z, stream);
                    lap("E down");
                } else {
                if (l.affine) {
                    if (l.up->L.type == GGML_TYPE_Q5_1)
                        affine_dot<<<dim3(1856 / 8, 6 * batch), 64, 0, stream>>>(l.up->d, (Activation *)qbuf, b,
                                                                                 2688, 1856, ids, true);
                    else {
                        for (int j = 0; j < batch; j++)
                            mv_q8_ids(*l.up, ids + 6 * j, 6, (Activation *)qbuf + 84 * j, 0, b + 6 * j * 1856,
                                      1856, stream);
                    }
                    quant(b, tmp, 1856, batch * 6, true);
                    if (l.down->L.type == GGML_TYPE_Q5_1)
                        affine_dot<<<dim3(2688 / 8, 6 * batch), 64, 0, stream>>>(l.down->d, (Activation *)tmp, c,
                                                                                 1856, 2688, ids, false);
                    else
                        mv_q8_ids(*l.down, ids, batch * 6, tmp, 58, c, 2688, stream);
                } else if (!grouped) {   // a row's six experts as a decode step takes them
                    for (int j = 0; j < batch; j++)
                        mv_q8_ids(*l.up, ids + 6 * j, 6, (Activation *)qbuf + 84 * j, 0, b + 6 * j * 1856, 1856, stream);
                    quant(b, tmp, 1856, 6 * batch, true);
                    mv_q8_ids(*l.down, ids, 6 * batch, tmp, 1856 / 32, c, 2688, stream);
                } else {
                    // a check: items of two rows of the decode kernels' arithmetic, and no padding past that
                    const bool fast = batch >= 16 && e.wide;
                    const int pad = small ? 2 : 8;
                    const auto up = small ? ExpertItems{2, false} : expert_items(*l.up, fast);
                    const auto down = small ? ExpertItems{2, false} : expert_items(*l.down, fast);
                    auto experts = [&](const DevMat &w, ExpertItems it, int2 *items, int count, int ys, float *out, int os) {
                        return small ? mv_q8_items_w(w, (int *)items, count, tmp, ys, out, os, stream, it.width)
                                     : run_expert_items(w, it, (int *)items, count, tmp, ys, out, os, stream);
                    };
                    int n[3] = {};
                    group_rows(ids, 6 * batch, 6, 128, up, down, perm, src, (int *)iu, (int *)idn, used, stream, pad);
                    G9_CK(hipMemcpyAsync(n, used, sizeof n, hipMemcpyDeviceToHost, stream));
                    G9_CK(hipStreamSynchronize(stream));
                    if (n[0] < batch * 6 || n[0] > padded || n[0] % pad || n[1] < 1 || n[2] < 1)
                        throw std::runtime_error("Cascade invalid expert group size");
                    lap("E group");
                    gather_rows(src, qbuf, tmp, 756, n[0], stream);
                    bool ran = experts(*l.up, up, iu, n[1], 2688 / 32, b, 1856);
                    lap("E experts up");
                    quant(b, tmp, 1856, n[0], true);
                    ran &= experts(*l.down, down, idn, n[2], 1856 / 32, c, 2688);
                    lap("E experts down");
                    if (!ran)
                        throw std::runtime_error("Cascade expert layout refused");
                }
                dense(l.sharedUp, a, y, batch, true);
                lap("E shared up");
                if (batch >= 16 && e.wide)
                    square<<<(batch * 3712 + 255) / 256, 256, 0, stream>>>(a, batch * 3712);
                else
                    quant(a, qbuf, 3712, batch, true);
                lap("E shared pack");
                dense(l.sharedDown, z, a, batch, true);
                lap("E shared down");
                }
            }
            const bool last = &l == e.layers + 51;
            ready = batch == 1 && e.one && (!last || output);
            if (ready) {
                const float *w = last ? e.finalNorm : (&l + 1)->norm;
                const auto q = reinterpret_cast<Activation *>(qbuf);
                const auto *n = &l + 1;
                const DevMat *m = last ? e.head : n->in ? n->in : n->q ? n->q : n->sharedUp;
                const uint8_t *next = m->d;
                const unsigned blocks = 1 + std::min<size_t>(8, m->L.mat_bytes / (14 * 16384));   // the row's, and 2 MB of the next matrix at most
                if (e.even)
                    l.up ? between<true, true><<<blocks, 896, 0, stream>>>(x, z, c, scores, w, y, q, next) : parts ? between<true, false, true><<<blocks, 896, 0, stream>>>(x, z, c, scores, w, y, q, next) : between<true, false><<<blocks, 896, 0, stream>>>(x, z, c, scores, w, y, q, next);
                else
                    l.up ? between<false, true><<<blocks, 896, 0, stream>>>(x, z, c, scores, w, y, q, next) : parts ? between<false, false, true><<<blocks, 896, 0, stream>>>(x, z, c, scores, w, y, q, next) : between<false, false><<<blocks, 896, 0, stream>>>(x, z, c, scores, w, y, q, next);
            } else
                residual<<<dim3(42, batch), 64, 0, stream>>>(x, z, l.up ? c : nullptr, scores,
                                                         grouped && !l.affine ? perm : nullptr, parts);
            parts = false;
            lap("residual");
        }
        if (output && all) {   // a check: every row's logits
            if (!ready)
                norm<2688><<<batch, 64, 0, stream>>>(y, x, e.finalNorm, 2688, 1);
            dense(e.head, logits + work_main + work_part + snap_floats, y, batch, ready);
        } else if (output) {
            if (!ready)
                norm<2688><<<1, 64, 0, stream>>>(y, x + (batch - 1) * 2688, e.finalNorm, 2688, 1);
            dense(e.head, logits, y, 1, ready);
        }
    };
    if (small && !grouped && !e.prof && DGraphs::enabled())
        e.graph.launch(DGraphs::key(batch, (output ? 1 : 0) | (all ? 2 : 0) | (spread ? 4 : 0)), stream, run);
    else
        run();
    if (e.prof && batch > 1) {
        fprintf(stderr, "cascade: ---- after %ld tokens\n", e.lap_n);
        for (auto &[k, v] : e.laps)
            fprintf(stderr, "cascade: %-22s %9.1f ms, %.3f ms a token\n", k.c_str(), v, v / std::max(1L, e.lap_n));
    }
    G9_CK(hipGetLastError());
    history.insert(history.end(), tokens, tokens + batch);
}
} // namespace g9
