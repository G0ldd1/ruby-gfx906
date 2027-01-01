#include "cascade.h"
#include "dgraph.h"
#include "gemm.h"
#include "model.h"
#include "planner.h"
#include "upload.h"
#include <algorithm>
#include <chrono>
#include <cmath>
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
#define CASCADE_STEP(C) { const float o = dpp<C>(v); const int oi = dpp<C>(id); if (o > v || (o == v && oi < id)) { v = o; id = oi; } }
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

__global__ void embed(float *x, const float *w, int t, const int *tokens) {
    int id = tokens[blockIdx.y];
    x += blockIdx.y * 2688;
    int i = blockIdx.x * 64 + threadIdx.x;
    x[i] = readw(w, t, id * 2688 + i);
}
__global__ void norm(float *y, const float *x, const float *w, int n, int groups = 1) {
    // Each token reuses the same norm weights. Only SSM has eight distinct groups.
    int off = blockIdx.x * n;
    int weightOffset = (blockIdx.x % groups) * n;
    float a = 0;
    for (int j = threadIdx.x; j < n; j += 64) {
        float v = x[off + j];
        a += v * v;
    }
    float scale = rsqrtf(sum64(a) / n + 1e-5f);
    for (int j = threadIdx.x; j < n; j += 64)
        y[off + j] = x[off + j] * scale * w[weightOffset + j];
}
__global__ void residual(float *x, const float *y, const float *experts, const float *scores, const int *perm) {
    int i = blockIdx.x * 64 + threadIdx.x;
    int row = blockIdx.y;
    x += row * 2688;
    y += row * 2688;
    scores += row * 6;

    float v = 0;
    if (experts)
        for (int e = 0; e < 6; e++)
            v += experts[(perm ? perm[row * 6 + e] : row * 6 + e) * 2688 + i] * scores[e];
    x[i] += v + y[i];
}
// F32 router weights must not be rounded to q8.
__global__ void router(float *out, const float *x, const float *w) {
    int h = blockIdx.x, t = blockIdx.y;
    float s = 0;
    for (int i = threadIdx.x; i < 2688; i += 64)
        s = fmaf(x[t * 2688 + i], w[h * 2688 + i], s);
    s = sum64(s);
    if (!threadIdx.x)
        out[t * 128 + h] = s;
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
template <bool Relu, bool Even>
__global__ void pack(const float *x, Activation *out, int n, const int *used_rows = nullptr, int cols = 0) {
    int limit = used_rows ? (*used_rows * cols) : n;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= limit)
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
__global__ void square(float *x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = fmaxf(x[i], 0.f);
        x[i] = v * v;
    }
}
// Scatter into contiguous, independently padded expert rows. The inverse
// permutation lets the residual sum in the original selection order.
// Tail slots in [total, max_n) are marked with expert = -1 so downstream
// kernels exit immediately without a host hipStreamSynchronize.
__global__ void group(const int *ids, int count, int width, int up, int down, int max_n, int *perm, int *src, int2 *iu,
                      int2 *idn, int *total) {
    __shared__ int counts[128], offset[128], begin[128], s_total;
    int e = threadIdx.x;
    counts[e] = 0;
    offset[e] = 0;
    __syncthreads();
    for (int j = e; j < count; j += 128)
        atomicAdd(counts + ids[j], 1);
    __syncthreads();
    int start = 0;
    for (int j = 0; j < e; j++)
        start += (counts[j] + width - 1) / width * width;
    int end = start + (counts[e] + width - 1) / width * width;
    begin[e] = start;
    for (int i = start; i < end; i += up)
        iu[i / up] = make_int2(e, i);
    for (int i = start; i < end; i += down)
        idn[i / down] = make_int2(e, i);
    for (int i = start + counts[e]; i < end; i++)
        src[i] = 0;
    if (e == 127) {
        *total = end;
        s_total = end;
    }
    __syncthreads();
    for (int k = s_total / up + e; k < max_n / up; k += 128)
        iu[k] = make_int2(-1, 0);
    for (int k = s_total / down + e; k < max_n / down; k += 128)
        idn[k] = make_int2(-1, 0);
    for (int j = e; j < count; j += 128) {
        int h = ids[j], r = begin[h] + atomicAdd(offset + h, 1);
        perm[j] = r;
        src[r] = j / 6;
    }
}
__global__ void gather(const int *src, const int *x, int *out, const int *used) {
    int t = blockIdx.x;
    if (t >= *used)
        return;
    for (int i = threadIdx.x; i < 756; i += 256)
        out[t * 756 + i] = x[src[t] * 756 + i];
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
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2)))
attention_keys(float *__restrict__ part, const float *__restrict__ q, const __half *__restrict__ cache, const int *base, int first) {
    constexpr int HD = 128, G = 16;
    __shared__ float weight[64][G];
    const int kh = blockIdx.x, row = blockIdx.y, piece = blockIdx.z, lane = threadIdx.x;
    const int n = *base + first + row + 1;
    const int len = ((n + PARTS - 1) / PARTS + 63) / 64 * 64, j0 = min(n, piece * len), j1 = min(n, j0 + len);
    float *p = part + (((size_t)row * PARTS + piece) * 32 + kh * G) * PART;
    if (j0 >= j1) {
        if (lane < G) {
            p[lane * PART + HD] = -INFINITY;
            p[lane * PART + HD + 1] = 0;
        }
        return;
    }
    const CASCADE_CONST float *qs = (const CASCADE_CONST float *)(q + ((size_t)row * 32 + kh * G) * HD);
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
// Query-tiled, GQA-shared (G=16) FP16 FlashPrefill for Cascade-3 (NoPE, H=32, HK=2, D=128).
// Each 512-thread block owns 1 KV head x 8 query tokens x 16 GQA heads = 128 query vectors,
// sharing each 64-key KV tile across all 128 queries via GFX906 fdot2 (128x less KV HBM traffic).
constexpr int PF2_TQ = 8;
constexpr int PF2_THREADS = 512;
typedef _Float16 pf2_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 pf2_h8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ pf2_h2 pf2_pair(pf2_h8 x, int i) {
    return pf2_h2{x[2 * i], x[2 * i + 1]};
}

template<bool Fold=false>
__global__ void __launch_bounds__(PF2_THREADS, 1) attention_pf2(
        float * __restrict__ out, const float * __restrict__ q, const __half * __restrict__ cache,
        int pos0, int T, FoldTileView tile={}) {
    constexpr int H = 32, G = 16, D = 128, KT = 64, N = PF2_THREADS / 16;
    constexpr float scale = 0.08838834765f;
    static_assert(N * 4 == PF2_TQ * G && N * 2 == KT && sizeof(pf2_h8) == 16, "Cascade PF2 tile");
    __shared__ pf2_h8 qs[N * 4 * 16];   // 32 KiB: [group][head in group][8 dims]
    __shared__ pf2_h8 kp[KT * 16];      // 16 KiB: K [key][8 dims] or P [group][key pair]
    __shared__ pf2_h8 vs[N * 2 * 16];   // 16 KiB: [key pair][low/high four dims][lane]

    const int tid = threadIdx.x, group = tid >> 4, lane = tid & 15;
    const int hk = blockIdx.x, t0 = blockIdx.y * PF2_TQ;
    const int t = t0 + (group >> 2), h0 = hk * G + (group & 3) * 4;
    const int tq = min(t, T - 1);
    const int pos = pos0 + tq, first = pos0 + t0, last = pos0 + (min(t0 + PF2_TQ, T) - 1);

    const int qxor = group & 7, kxor = lane & 7;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 * src = (const float4 *) (q + ((int64_t) tq * H + h0 + g) * D + lane * 8);
        const float4 a = src[0], b = src[1];
        qs[group * 64 + g * 16 + (lane ^ qxor)] =
            pf2_h8{(_Float16) a.x, (_Float16) a.y, (_Float16) a.z, (_Float16) a.w,
                   (_Float16) b.x, (_Float16) b.y, (_Float16) b.z, (_Float16) b.w};
    }

    constexpr float initial = -1.0e30f, masked = -2.0e30f;
    float m[4], z[4], acc[4][8];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        m[g] = initial;
        z[g] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[g][d] = 0.0f;
    }

    // Cascade KV cache layout: [pos, 512] halves = [pos, 64] pf2_h8 packets; K at +hk*16, V at +32+hk*16.
    const pf2_h8 * keys = (const pf2_h8 *) (cache + hk * 128);
    const pf2_h8 * vals = keys + 32;
    const int kw = group * 32 + (lane ^ ((group >> 1) & 7));
    const int pwxor = (group & 1) << 2;
    const int pw = group * 32 + (lane ^ pwxor);

    auto row_pair = [&](int kb) -> int2 {
        const int kp_idx = kb + min(2 * group, last - kb);
        return make_int2(kp_idx, kp_idx + (kp_idx < last));
    };
    int2 rows = row_pair(0);
    pf2_h8 k0={}, k1={};
    if constexpr (!Fold) {
        k0=keys[(int64_t)rows.x*64+lane];
        k1=keys[(int64_t)rows.y*64+lane];
    }

#pragma unroll 1
    for (int kb = 0; ; kb += KT) {
        const bool more = last - kb >= KT;
        __syncthreads();
        pf2_h8 v0={}, v1={};
        if constexpr (Fold) {
            // Four full 128-channel rows per iteration. Preserve the PF2
            // swizzles for K and interleaved even/odd V pairs in LDS.
            const int col=tid%128, packet=col/8;
#pragma unroll 1
            for (int r=tid/128;r<KT;r+=4) {
                float x,y;
                tile.load(min(kb+r,last),hk,col,x,y);
                const int ki=r*16+(packet^((r>>2)&7));
                const int vi=(r/2)*32+packet+((col&4) ? 16 : 0);
                reinterpret_cast<_Float16*>(kp)[ki*8+col%8]=(_Float16)x;
                reinterpret_cast<_Float16*>(vs)[vi*8+2*(col%4)+r%2]=(_Float16)y;
            }
        } else {
            kp[kw] = k0;
            kp[kw + 16] = k1;
            v0=vals[(int64_t)rows.x*64+lane];
            v1=vals[(int64_t)rows.y*64+lane];
        }
        __syncthreads();
        float s[4][4] = {};
#pragma unroll 1
        for (int c = 0; c < 16; ++c) {
            pf2_h8 qr[4], kr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qr[i] = qs[group * 64 + i * 16 + (c ^ qxor)];
                kr[i] = kp[lane * 64 + i * 16 + (c ^ kxor)];
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const pf2_h2 a = pf2_pair(qr[g], e);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        s[g][j] = __builtin_amdgcn_fdot2(a, pf2_pair(kr[j], e), s[g][j], false);
                }
            }
        }

        if constexpr (!Fold) vs[group * 32 + lane] = __builtin_shufflevector(v0, v1, 0, 8, 1, 9, 2, 10, 3, 11);
        if constexpr (!Fold) vs[group * 32 + lane + 16] = __builtin_shufflevector(v0, v1, 4, 12, 5, 13, 6, 14, 7, 15);
        __syncthreads();

#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[g][j] *= scale;

        if (first - kb < KT - 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool valid = (lane * 4 + j) <= (pos - kb);
#pragma unroll
                for (int g = 0; g < 4; ++g) s[g][j] = valid ? s[g][j] : masked;
            }
        }

        pf2_h8 p0 = {}, p1 = {};
        bool group_active = false;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float mx = fmaxf(fmaxf(s[g][0], s[g][1]), fmaxf(s[g][2], s[g][3]));
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 64));
            const float mn = fmaxf(m[g], mx), cf = expf(m[g] - mn);
            if (mx > initial * 0.5f && (mx - mn) > -11.0f) group_active = true;
            m[g] = mn;
#pragma unroll
            for (int d = 0; d < 8; ++d) acc[g][d] *= cf;
            float w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = expf(s[g][j] - mn);
            z[g] = z[g] * cf + ((w[0] + w[1]) + (w[2] + w[3]));
            p0[2 * g]     = (_Float16) (w[0] * 32768.0f);
            p0[2 * g + 1] = (_Float16) (w[1] * 32768.0f);
            p1[2 * g]     = (_Float16) (w[2] * 32768.0f);
            p1[2 * g + 1] = (_Float16) (w[3] * 32768.0f);
        }
        kp[pw] = p0;
        kp[pw + 16] = p1;
        __syncthreads();

        if (!Fold && more) {
            rows = row_pair(kb + KT);
            k0 = keys[(int64_t) rows.x * 64 + lane];
            k1 = keys[(int64_t) rows.y * 64 + lane];
        }
        // SpargeAttn Stage-2 wave-uniform online softmax PV tile skip (e^-11 ~= 1.67e-5).
        if (Fold || __any(group_active)) {
#pragma unroll 1
            for (int i = 0; i < 16; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int pair = 2 * i + j;
                    const pf2_h8 p = kp[group * 32 + (i ^ pwxor) + j * 16];
                    const pf2_h8 a = vs[pair * 32 + lane], b = vs[pair * 32 + lane + 16];
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const pf2_h2 w = pf2_pair(p, g);
#pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            acc[g][d] = __builtin_amdgcn_fdot2(w, pf2_pair(a, d), acc[g][d], false);
                            acc[g][d + 4] = __builtin_amdgcn_fdot2(w, pf2_pair(b, d), acc[g][d + 4], false);
                        }
                    }
                }
            }
        }
        if (!more) break;
    }

#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int x = 1; x < 16; x <<= 1) z[g] += __shfl_xor(z[g], x, 64);
        const float norm = (1.0f / z[g]) * (1.0f / 32768.0f);
        if (t < T) {
            float4 * dst = (float4 *) (out + ((int64_t) t * H + h0 + g) * D + lane * 8);
            dst[0] = make_float4(acc[g][0] * norm, acc[g][1] * norm, acc[g][2] * norm, acc[g][3] * norm);
            dst[1] = make_float4(acc[g][4] * norm, acc[g][5] * norm, acc[g][6] * norm, acc[g][7] * norm);
        }
    }
}
__global__ void save(__half *dst, const float *src, int batch, const int *pos) {
    if (pos) dst += size_t(*pos) * 512;
    int i = blockIdx.x * 64 + threadIdx.x;
    dst[blockIdx.y * 512 + i] = __half(src[(i / 256 * batch + blockIdx.y) * 256 + i % 256]);
}
__global__ void save_slot(__half *dst, const float *src, int slot) {
    dst += size_t(slot) * 512;
    int i = blockIdx.x * 64 + threadIdx.x;
    dst[i] = __half(src[i]);
}
constexpr int recurrent = 4096 * 128 + 6144 * 3;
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
        bool affine;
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
    bool wide, even, mixed, keys, f32_float_gemm;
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
                l.upWidth = mv_q8_items_nt(*l.up);
                l.downWidth = mv_q8_items_nt(*l.down);
                if (!l.upWidth || !l.downWidth || l.upWidth > 8 || l.downWidth > 8)
                    throw std::runtime_error("Cascade needs packed expert weights");
            }
        }
        step.alloc();
        input.alloc(chunk * 4);
        keys = !getenv("G9_CASCADE_KEYS") || atoi(getenv("G9_CASCADE_KEYS")) != 0;   // attention_keys; 0: the attention of 2.2.4
        f32_float_gemm = !getenv("G9_CASCADE_SSM_OUT_F32") || atoi(getenv("G9_CASCADE_SSM_OUT_F32")) != 0;
        G9_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        // Passes of 16 tokens or more go through the GEMMs (G9_CASCADE_GEMM=0: the decode kernels for every pass,
        // which replay byte for byte). Their activation arithmetic differs from the decode kernels', as on the other models.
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
Cascade::Cascade(const GGUFFile &f, int ctx, bool kv_fold) : capacity(ctx), kv_fold_(false) {
    auto mc = load_config(f);
    std::vector<const TensorInfo *> tensors;
    size_t bytes = validate(f, mc, tensors);
    if (ctx <= 0)
        throw std::invalid_argument("invalid Cascade context");
    if (kv_fold || fold_kv_enabled(0)) {
        fold_kv_resolve_fallback("cascade", fold_kv_fallback_type(), 1 << FOLD_FALLBACK_F16, true);
        kv_fold_ = fold_kv_should_enable("cascade", 6, 32, 2, 128, ctx, false, FOLD_FALLBACK_F16, true);
    }
    size_t free, total;
    G9_CK(hipMemGetInfo(&free, &total));
    auto plan = plan_memory(mc, bytes, kv_fold_ ? (~size_t(0) / 4) : free, ctx, 1, KvType::F16, 0);
    if (!kv_fold_)
        fprintf(stderr, "%s\n", plan.summary().c_str());
    work.alloc(plan.scratch);
    state.alloc(plan.state_per_slot);
    if (kv_fold_) {
        kv_rows_per_layer = std::min(ctx, FOLD_HOT_RING_CAP);
        kv.alloc(size_t(6) * size_t(kv_rows_per_layer) * 512 * 2);
        fold_pf.alloc(size_t(FOLD_HOT_RING_CAP) * 512 * 2);
        fold_kv.resize(6);
        size_t fold_bytes = 0;
        for (int ai = 0; ai < 6; ++ai) {
            fold_kv[ai] = std::make_unique<FoldKvCache>();
            if (!fold_kv[ai]->init(32, 2, 128, ctx))
                throw std::runtime_error("cascade: Fold-KV allocation or configuration failed");
            fold_bytes += fold_kv[ai]->bytes();
        }
        fprintf(stderr, "cascade: Fold-KV v5 active on 6 NoPE attention layers (Hkv=2, G=16, ctx=%d, ring_hot=%d, archive=%.1f MB + pf_scratch=%.1f MB)\n",
                ctx, kv_rows_per_layer, fold_bytes / 1048576.0, fold_pf.n / 1048576.0);
    } else {
        kv_rows_per_layer = ctx;
        kv.alloc(ctx * plan.kv_per_token);
    }
    engine = std::make_unique<Engine>(f);
    reset();
}
Cascade::~Cascade() {
    if (engine)
        (void)hipStreamSynchronize(engine->stream);
}
void Cascade::reset() {
    history.clear();
    slim_past.clear();
    G9_CK(hipMemsetAsync(state.p, 0, state.n, engine->stream));
    if (kv_fold_) {
        for (auto &fk : fold_kv)
            if (fk) fk->reset();
    }
}
hipStream_t Cascade::stream() const { return engine->stream; }
FitPlan Cascade::fit(const GGUFFile &f, const ModelConfig &mc, bool card, bool kv_fold) {
    std::vector<const TensorInfo *> tensors;
    FitPlan p;
    p.weights = validate(f, mc, tensors);
    const auto plan = plan_memory(mc, p.weights, ~size_t(0) / 4, 1024, 1, KvType::F16, 0);
    const bool use_fold = kv_fold || fold_kv_enabled(0);
    if (use_fold) {
        // Two 128-channel slices per layer. Scratch scales with the batch.
        p.per_token = 6 * 2 * 144;
        p.per_slot = plan.state_per_slot + (size_t(7)*FOLD_HOT_RING_CAP+4096)*1024
                   + 6*32*(FOLD_MAX_K+12)*130*sizeof(float);
    } else {
        p.per_token = plan.kv_per_token;
        p.per_slot = plan.state_per_slot;
    }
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
void Cascade::forward(const int32_t *tokens, int batch, bool output) {
    auto &e = *engine;
    auto stream = e.stream;
    int pos = history.size();
    // DStepBuf is ordered by the stream. This avoids a pageable host
    // copy racing the first kernel in a replayed graph.
    e.step.set(stream, 0, tokens[0], pos);
    if (batch > 1)
        G9_CK(hipMemcpyAsync(e.input.p, tokens, batch * 4, hipMemcpyHostToDevice, stream));
    auto run = [&] {
        // Each expert wastes at most seven rows when both item widths are
        // powers of two <= 8. Only real rows appear in the inverse map.
        constexpr int padded = chunk * 6 + 128 * 7;
        auto logits = work.as<float>(), x = logits + 131072, y = x + chunk * 2688, z = y + chunk * 2688,
             a = z + chunk * 2688, b = a + chunk * 10304, c = b + padded * 1856, qbuf = c + padded * 2688,
             tmp = qbuf + chunk * 4096, scores = tmp + padded * 756;
        int *ids = (int *)(scores + 6 * chunk), *perm = ids + 6 * chunk, *src = perm + 6 * chunk,
            *used = src + padded;
        auto iu = reinterpret_cast<int2 *>(used + 2), idn = iu + padded;
        // behind them: attention_keys' pieces
        constexpr size_t main_floats = 131072 + chunk * (3 * 2688 + 10304 + 4096 + 18) + padded * (1856 + 2688 + 756 + 5) + 2;
        constexpr size_t part_floats = (size_t)ROWS * PARTS * 32 * PART;
        static_assert((main_floats + part_floats) * 4 <= scratch_bytes);
        float *part = logits + main_floats;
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
                if (!m->quant() && e.f32_float_gemm)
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
        embed<<<dim3(42, batch), 64, 0, stream>>>(x, e.embedding.as<float>(), e.type,
                                                  batch == 1 ? e.step.tok() : e.input.as<int>());
        auto st = state.as<float>();
        auto cache = kv.as<__half>();
        int ai = 0;
        const FoldKvLayout cascade_lay{512, 128};
        auto run_attn_keys = [&](const __half *kv_buf, int n_rows) {
            for (int r = 0; r < n_rows; r += ROWS) {
                const int nr = std::min(ROWS, n_rows - r);
                attention_keys<<<dim3(2, nr, PARTS), 64, 0, stream>>>(part, a + (size_t)r * 4096, kv_buf, base, r);
                attention_sum<<<dim3(32, nr), 256, 0, stream>>>(c + (size_t)r * 4096, part, base, r);
            }
        };
        constexpr int n_layers = (int) (sizeof(e.layers) / sizeof(e.layers[0]));
        const bool slim_on = kv_fold_ && fold_kv_slim_enabled();
        if (slim_on && (int) slim_past.size() != n_layers) slim_past.assign(n_layers, pos);
        const bool do_slim = slim_on && batch >= 256;
        const int slim_start = fold_kv_slim_start_layer(n_layers);
        int nt_cur = batch;
        for (int li = 0; li < n_layers; ++li) {
            auto &l = e.layers[li];
            if (do_slim && li == slim_start) {
                nt_cur = fold_kv_slim_compact(x, x, nt_cur, 2688, pos, fold_kv_slim_keep_ratio(), stream);
            }
            const int pos_l = slim_on ? slim_past[li] : pos;
            norm<<<nt_cur, 64, 0, stream>>>(y, x, l.norm, 2688);
            lap("norm");
            if (l.in) {
                dense(l.in, a, y, nt_cur);
                lap("S in");
                conv<<<96, 64, 0, stream>>>(b, st, a + 4096, l.conv, l.bias, nt_cur);
                lap("S conv");
                scan<<<4096, 64, 0, stream>>>(c, st + 6144 * 3, a, b, l.a, l.d, l.dt, nt_cur);
                lap("S scan");
                norm<<<8 * nt_cur, 64, 0, stream>>>(b, c, l.groupNorm, 512, 8);
                dense(l.out, z, b, nt_cur);
                lap("S out");
                st += recurrent;
            } else if (l.q) {
                if (nt_cur >= 16 && e.wide) {
                    const DevMat *m[] = {l.q, l.k, l.v};
                    float *o[] = {a, b, b + nt_cur * 256};
                    e.gemm->run_multi(m, 3, y, 2688, o, nt_cur);
                } else {
                    dense(l.q, a, y, nt_cur);
                    if (!l.q->quant())
                        quant(y, qbuf, 2688, nt_cur);   // k and v read it
                    if (nt_cur != 1 || !l.k->quant() || !l.v->quant() || !mv_q8_pair(*l.k, qbuf, b, *l.v, qbuf, b + 256, stream)) {
                        dense(l.k, b, y, nt_cur, true);
                        dense(l.v, b + 256 * nt_cur, y, nt_cur, true);
                    }
                }
                lap("A qkv");
                static const bool use_pf2 = !getenv("G9_CASCADE_PF2") || atoi(getenv("G9_CASCADE_PF2")) != 0;
                const bool pf2_now = nt_cur >= 16 && e.wide && use_pf2;
                if (kv_fold_) {
                    if (nt_cur==1) fold_kv[ai]->prepare_ring(cache,cache+256,pos_l,stream,cascade_lay);
                    if (pos_l != pos) e.step.set(stream, 0, tokens[0], pos_l);
                    if (nt_cur == 1) {
                        int slot = fold_hot_slot(pos_l, FOLD_HOT_SINK_CAP);
                        save_slot<<<8, 64, 0, stream>>>(cache, b, slot);
                        fold_kv[ai]->ingest(cache, cache + 256, pos_l, stream, true, cascade_lay);
                        if (!fold_kv[ai]->decode_attn(a, cache, cache + 256, nullptr, c, pos_l + 1, 0.08838834765f, stream, true, cascade_lay)) {
                            if (e.keys)
                                run_attn_keys(cache, 1);
                            else
                                attention<<<dim3(32, 1), 512, 0, stream>>>(c, a, cache, base);
                        }
                    } else {
                        fold_reserve(fold_pf,size_t(nt_cur+FOLD_HOT_RING_CAP)*512*2);
                        auto *pf=fold_pf.as<__half>();
                        auto tile=fold_kv[ai]->begin_prefill(pf,pf+256,cache,cache+256,pos_l,stream,cascade_lay,cascade_lay);
                        save<<<dim3(8,nt_cur),64,0,stream>>>(pf+size_t(tile.prefix)*512,b,nt_cur,nullptr);
                        if (use_pf2)
                            attention_pf2<true><<<dim3(2,(nt_cur+PF2_TQ-1)/PF2_TQ),PF2_THREADS,0,stream>>>(
                                c,a,pf,pos_l,nt_cur,tile);
                        else
                            tile.attend(a,c,nt_cur,32,2,128,0.08838834765f,stream);
                        fold_kv[ai]->ingest_prefill(pf,pf+256,cache,cache+256,pos_l,nt_cur,stream,
                                                    cascade_lay,cascade_lay,tile.prefix);
                    }
                    lap("A attention");
                    dense(l.out, z, c, nt_cur);
                    lap("A out");
                    cache += size_t(kv_rows_per_layer) * 512;
                    ++ai;
                } else {
                    save<<<dim3(8, nt_cur), 64, 0, stream>>>(cache, b, nt_cur, base);
                    if (pf2_now)
                        attention_pf2<false><<<dim3(2, (nt_cur + PF2_TQ - 1) / PF2_TQ), PF2_THREADS, 0, stream>>>(c, a, cache, pos_l, nt_cur);
                    else if (e.keys)
                        run_attn_keys(cache, nt_cur);
                    else
                        attention<<<dim3(32, nt_cur), 512, 0, stream>>>(c, a, cache, base);
                    lap("A attention");
                    dense(l.out, z, c, nt_cur);
                    lap("A out");
                    cache += size_t(capacity) * 512;
                    ++ai;
                }
            } else {
                router<<<dim3(128, nt_cur), 64, 0, stream>>>(a, y, l.router);
                route<<<nt_cur, 64, 0, stream>>>(a, l.correction, ids, scores);
                quant(y, qbuf, 2688, nt_cur);
                lap("E router");
                if (l.affine) {
                    if (l.up->L.type == GGML_TYPE_Q5_1)
                        affine_dot<<<dim3(1856 / 8, 6 * nt_cur), 64, 0, stream>>>(l.up->d, (Activation *)qbuf, b,
                                                                                 2688, 1856, ids, true);
                    else {
                        for (int j = 0; j < nt_cur; j++)
                            mv_q8_ids(*l.up, ids + 6 * j, 6, (Activation *)qbuf + 84 * j, 0, b + 6 * j * 1856,
                                      1856, stream);
                    }
                    quant(b, tmp, 1856, nt_cur * 6, true);
                    if (l.down->L.type == GGML_TYPE_Q5_1)
                        affine_dot<<<dim3(2688 / 8, 6 * nt_cur), 64, 0, stream>>>(l.down->d, (Activation *)tmp, c,
                                                                                 1856, 2688, ids, false);
                    else
                        mv_q8_ids(*l.down, ids, nt_cur * 6, tmp, 58, c, 2688, stream);
                } else if (nt_cur == 1) {
                    mv_q8_ids(*l.up, ids, 6, qbuf, 0, b, 1856, stream);
                    quant(b, tmp, 1856, 6, true);
                    mv_q8_ids(*l.down, ids, 6, tmp, 1856 / 32, c, 2688, stream);
                } else {
                    const int width = std::max(l.upWidth, l.downWidth);
                    const int max_n = std::min(padded, ((nt_cur * 6 + std::min(128, nt_cur * 6) * (width - 1)) / width) * width);
                    group<<<1, 128, 0, stream>>>(ids, 6 * nt_cur, width, l.upWidth, l.downWidth, max_n, perm, src, iu, idn,
                                                 used);
                    lap("E group");
                    gather<<<max_n, 256, 0, stream>>>(src, (int *)qbuf, (int *)tmp, used);
                    mv_q8_items(*l.up, (int *)iu, max_n / l.upWidth, tmp, 2688 / 32, b, 1856, stream);
                    lap("E experts up");
                    if (e.even)
                        pack<true, true><<<(max_n * 1856 + 255) / 256, 256, 0, stream>>>(
                            b, reinterpret_cast<Activation *>(tmp), max_n * 1856, used, 1856);
                    else
                        pack<true, false><<<(max_n * 1856 + 255) / 256, 256, 0, stream>>>(
                            b, reinterpret_cast<Activation *>(tmp), max_n * 1856, used, 1856);
                    mv_q8_items(*l.down, (int *)idn, max_n / l.downWidth, tmp, 1856 / 32, c, 2688, stream);
                    lap("E experts down");
                }
                dense(l.sharedUp, a, y, nt_cur, true);
                lap("E shared up");
                if (nt_cur >= 16 && e.wide)
                    square<<<(nt_cur * 3712 + 255) / 256, 256, 0, stream>>>(a, nt_cur * 3712);
                else
                    quant(a, qbuf, 3712, nt_cur, true);
                dense(l.sharedDown, z, a, nt_cur, true);
                lap("E shared down");
            }
            residual<<<dim3(42, nt_cur), 64, 0, stream>>>(x, z, l.up ? c : nullptr, scores,
                                                         nt_cur > 1 && !l.affine ? perm : nullptr);
            lap("residual");
            if (slim_on) slim_past[li] += nt_cur;
        }
        if (output) {
            norm<<<1, 64, 0, stream>>>(y, x + (nt_cur - 1) * 2688, e.finalNorm, 2688);
            dense(e.head, logits, y, 1);
        }
    };
    if (batch == 1 && !kv_fold_ && DGraphs::enabled())
        e.graph.launch(DGraphs::key(1, output ? 1 : 0), stream, run);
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
