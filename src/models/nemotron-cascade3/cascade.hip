#include "cascade.h"
#include "dgraph.h"
#include "gemm.h"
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

__global__ void embed(float *x, const float *w, int t, const int *tokens, int stride) {   // stride: ints from a row's token to the next
    int id = tokens[blockIdx.y * stride];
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
__global__ void square(float *x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = fmaxf(x[i], 0.f);
        x[i] = v * v;
    }
}
// Scatter into contiguous, independently padded expert rows. The inverse
// permutation lets the residual sum in the original selection order.
__global__ void group(const int *ids, int count, int width, int up, int down, int *perm, int *src, int2 *iu,
                      int2 *idn, int *total) {
    __shared__ int counts[128], offset[128], begin[128];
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
    if (e == 127)
        *total = end;
    __syncthreads();
    for (int j = e; j < count; j += 128) {
        int h = ids[j], r = begin[h] + atomicAdd(offset + h, 1);
        perm[j] = r;
        src[r] = j / 6;
    }
}
__global__ void gather(const int *src, const int *x, int *out) {
    int t = blockIdx.x;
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
// The same scan with the state in registers for the whole pass. scan above takes a block a channel and goes to memory for its 128
// state values at every row, with a reduction over the lanes a row. Here a wave is the 64 channels of one head (a lane a channel) and a
// quarter of the state: 32 values a lane stay in registers from the first row to the last. dt, the decay and the group's B and C are
// the same for the whole wave: scalar loads. A row's four partial sums are added by scan_out.
constexpr int SCAN_W = 4, SCAN_J = 128 / SCAN_W;
// dt and exp(dt A) of every head of every row: step [row][2][64]
__global__ void scan_dt(float *step, const float *z, const float *A, const float *bias) {
    const int h = threadIdx.x, row = blockIdx.x;
    float dt = z[(size_t)row * 10304 + 10240 + h] + bias[h];
    if (dt < 20)
        dt = log1pf(expf(dt));
    step[row * 128 + h] = dt;
    step[row * 128 + 64 + h] = expf(dt * A[h]);
}
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2)))
scan_rows(float *__restrict__ part, float *__restrict__ st, const float *__restrict__ x, const float *__restrict__ step, int batch) {
    const int h = blockIdx.x, w = blockIdx.y, i = h * 64 + threadIdx.x, g = h / 8;
    float *mine = st + (size_t)128 * i + w * SCAN_J;
    float v[SCAN_J];
#pragma unroll
    for (int j = 0; j < SCAN_J; ++j)
        v[j] = mine[j];
    part += (size_t)w * batch * 4096;
    for (int row = 0; row < batch; ++row, x += 6144) {
        const CASCADE_CONST float *bc = (const CASCADE_CONST float *)(x + 4096 + 128 * g + w * SCAN_J);
        const CASCADE_CONST float *sd = (const CASCADE_CONST float *)(step + row * 128);
        const float dt = sd[h], decay = sd[64 + h], t = x[i] * dt;
        float s = 0;
#pragma unroll
        for (int j = 0; j < SCAN_J; ++j) {
            v[j] = fmaf(v[j], decay, t * bc[j]);
            s = fmaf(v[j], bc[1024 + j], s);
        }
        part[(size_t)row * 4096 + i] = s;
    }
#pragma unroll
    for (int j = 0; j < SCAN_J; ++j)
        mine[j] = v[j];
}
// A draft check's scan: scan's own arithmetic, bit for bit, with the state in registers from the first row to the last (scan goes to
// memory for a channel's 128 values at every row: 48 MB a row over the 23 layers). scan's lane t holds values t and t + 64 and
// sum64 adds lanes 32 apart first and neighbours last, so a wave here takes the lanes of one parity: its 64 values a channel, their
// 32 pair sums and all of sum64's levels but the last, which scan_out<2> does.
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2)))
scan_same(float *__restrict__ part, float *__restrict__ st, const float *__restrict__ x, const float *__restrict__ step, int batch) {
    const int h = blockIdx.x, w = blockIdx.y, i = h * 64 + threadIdx.x, g = h / 8;
    float *mine = st + (size_t)128 * i + w;
    float v[64];
#pragma unroll
    for (int m = 0; m < 32; ++m) {
        v[2 * m] = mine[2 * m];
        v[2 * m + 1] = mine[2 * m + 64];
    }
    part += (size_t)w * batch * 4096;
    for (int row = 0; row < batch; ++row, x += 6144) {
        const CASCADE_CONST float *bc = (const CASCADE_CONST float *)(x + 4096 + 128 * g + w);
        const CASCADE_CONST float *sd = (const CASCADE_CONST float *)(step + row * 128);
        const float dt = sd[h], decay = sd[64 + h], xi = x[i];
        float p[32];
#pragma unroll
        for (int m = 0; m < 32; ++m) {
            float s = 0;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float a = v[2 * m + u] * decay + xi * dt * bc[2 * m + 64 * u];
                v[2 * m + u] = a;
                s += a * bc[1024 + 2 * m + 64 * u];
            }
            p[m] = s;
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
#pragma unroll
            for (int m = 0; m < d; ++m)
                p[m] += p[m + d];
        part[(size_t)row * 4096 + i] = p[0];
    }
#pragma unroll
    for (int m = 0; m < 32; ++m) {
        mine[2 * m] = v[2 * m];
        mine[2 * m + 64] = v[2 * m + 1];
    }
}
template <int SCAN_W = g9::SCAN_W>
__global__ void scan_out(float *out, const float *part, const float *z, const float *x, const float *D, int batch) {
    const int i = blockIdx.x * 64 + threadIdx.x, row = blockIdx.y;
    const size_t at = (size_t)row * 4096 + i, plane = (size_t)batch * 4096;
    float s = part[at];
#pragma unroll
    for (int w = 1; w < SCAN_W; ++w)
        s += part[w * plane + at];
    const float zi = z[(size_t)row * 10304 + i];
    out[at] = (s + x[(size_t)row * 6144 + i] * D[i / 64]) * (zi / (1 + expf(-zi)));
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
__global__ void save(__half *dst, const float *src, int batch, const int *pos) {
    dst += 512 * (*pos);
    int i = blockIdx.x * 64 + threadIdx.x;
    dst[blockIdx.y * 512 + i] = __half(src[(i / 256 * batch + blockIdx.y) * 256 + i % 256]);
}
constexpr int recurrent = 4096 * 128 + 6144 * 3;
constexpr int padded_rows = Cascade::chunk * 6 + 128 * 7;
constexpr size_t work_main = 131072 + Cascade::chunk * (3 * 2688 + 10304 + 4096 + 18) + (size_t)padded_rows * (1856 + 2688 + 756 + 5) + 2;
constexpr size_t work_part = (size_t)ROWS * PARTS * 32 * PART, work_scan = (size_t)SCAN_W * Cascade::chunk * 4096 + (size_t)Cascade::chunk * 128;
// the work buffer after a pass's own buffers: the attention's pieces, the scan's partial sums, a copy of the state for a check, a
// check's logits
constexpr size_t snap_floats = (size_t)23 * recurrent;
constexpr size_t check_snap = (work_main + work_part + work_scan) * 4;   // bytes into the work buffer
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
    // G9_CASCADE_CHECK_GROUP=0: a check's experts a row, as a decode step. G9_CASCADE_CHECK_SCAN=0: its scan through memory.
    const bool check_group = !getenv("G9_CASCADE_CHECK_GROUP") || atoi(getenv("G9_CASCADE_CHECK_GROUP")) != 0;
    const bool check_scan = !getenv("G9_CASCADE_CHECK_SCAN") || atoi(getenv("G9_CASCADE_CHECK_SCAN")) != 0;
    bool narrow = true;   // every expert matrix has the two-column item kernels
    bool wide, even, mixed, keys;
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
                narrow = narrow && mv_q8_items_w_ok(*l.up) && mv_q8_items_w_ok(*l.down);
                if (!l.upWidth || !l.downWidth || l.upWidth > 8 || l.downWidth > 8)
                    throw std::runtime_error("Cascade needs packed expert weights");
            }
        }
        step.alloc();
        input.alloc(chunk * 4);
        keys = !getenv("G9_CASCADE_KEYS") || atoi(getenv("G9_CASCADE_KEYS")) != 0;   // attention_keys; 0: the attention of 2.2.4
        G9_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        // Passes of 16 tokens or more go through the GEMMs and scan_rows (G9_CASCADE_GEMM=0: the decode kernels for every pass,
        // which replay byte for byte). Their activation arithmetic differs from the decode kernels', as on the other models.
        wide = !getenv("G9_CASCADE_GEMM") || atoi(getenv("G9_CASCADE_GEMM")) != 0;
        if (wide) {
            try {
                gemm = std::make_unique<Gemm>(stream);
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
    auto run = [&] {
        // Each expert wastes at most seven rows when both item widths are
        // powers of two <= 8. Only real rows appear in the inverse map.
        constexpr int padded = padded_rows;
        auto logits = work.as<float>(), x = logits + 131072, y = x + chunk * 2688, z = y + chunk * 2688,
             a = z + chunk * 2688, b = a + chunk * 10304, c = b + padded * 1856, qbuf = c + padded * 2688,
             tmp = qbuf + chunk * 4096, scores = tmp + padded * 756;
        int *ids = (int *)(scores + 6 * chunk), *perm = ids + 6 * chunk, *src = perm + 6 * chunk,
            *used = src + padded;
        auto iu = reinterpret_cast<int2 *>(used + 2), idn = iu + padded;
        // behind them: attention_keys' pieces, then scan_rows' partial sums and steps
        constexpr size_t main_floats = work_main, part_floats = work_part, scan_floats = work_scan;
        static_assert((main_floats + part_floats + scan_floats + snap_floats + (size_t)few * 131072 + top_floats) * 4 <= scratch_bytes);
        float *part = logits + main_floats, *sp = part + part_floats, *sd = sp + (size_t)SCAN_W * chunk * 4096;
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
        for (auto &l : e.layers) {
            norm<<<batch, 64, 0, stream>>>(y, x, l.norm, 2688);
            lap("norm");
            if (l.in) {
                dense(l.in, a, y, batch);
                lap("S in");
                conv<<<96, 64, 0, stream>>>(b, st, a + 4096, l.conv, l.bias, batch);
                lap("S conv");
                if (e.keys && e.wide && batch >= 16) {   // fewer rows: scan, with decode's own sums
                    scan_dt<<<batch, 64, 0, stream>>>(sd, a, l.a, l.dt);
                    scan_rows<<<dim3(64, SCAN_W), 64, 0, stream>>>(sp, st + 6144 * 3, b, sd, batch);
                    scan_out<><<<dim3(64, batch), 64, 0, stream>>>(c, sp, a, b, l.d, batch);
                } else if (all && batch > 1 && e.check_scan) {   // a check: scan's own sums, the state read and written once
                    scan_dt<<<batch, 64, 0, stream>>>(sd, a, l.a, l.dt);
                    scan_same<<<dim3(64, 2), 64, 0, stream>>>(sp, st + 6144 * 3, b, sd, batch);
                    scan_out<2><<<dim3(64, batch), 64, 0, stream>>>(c, sp, a, b, l.d, batch);
                } else
                    scan<<<4096, 64, 0, stream>>>(c, st + 6144 * 3, a, b, l.a, l.d, l.dt, batch);
                lap("S scan");
                norm<<<8 * batch, 64, 0, stream>>>(b, c, l.groupNorm, 512, 8);
                dense(l.out, z, b, batch);
                lap("S out");
                st += recurrent;
            } else if (l.q) {
                if (batch >= 16 && e.wide) {
                    const DevMat *m[] = {l.q, l.k, l.v};
                    float *o[] = {a, b, b + batch * 256};
                    e.gemm->run_multi(m, 3, y, 2688, o, batch);
                } else {
                    dense(l.q, a, y, batch);
                    if (!l.q->quant())
                        quant(y, qbuf, 2688, batch);   // k and v read it
                    if (batch != 1 || !l.k->quant() || !l.v->quant() || !mv_q8_pair(*l.k, qbuf, b, *l.v, qbuf, b + 256, stream)) {
                        dense(l.k, b, y, batch, true);
                        dense(l.v, b + 256 * batch, y, batch, true);
                    }
                }
                lap("A qkv");
                save<<<dim3(8, batch), 64, 0, stream>>>(cache, b, batch, base);
                if (e.keys)
                    for (int r = 0; r < batch; r += ROWS) {
                        const int nr = std::min(ROWS, batch - r);
                        attention_keys<<<dim3(2, nr, PARTS), 64, 0, stream>>>(part, a + (size_t)r * 4096, cache, base, r);
                        attention_sum<<<dim3(32, nr), 256, 0, stream>>>(c + (size_t)r * 4096, part, base, r);
                    }
                else
                    attention<<<dim3(32, batch), 512, 0, stream>>>(c, a, cache, base);
                lap("A attention");
                dense(l.out, z, c, batch);
                lap("A out");
                cache += capacity * 512;
            } else {
                router<<<dim3(128, batch), 64, 0, stream>>>(a, y, l.router);
                route<<<batch, 64, 0, stream>>>(a, l.correction, ids, scores);
                quant(y, qbuf, 2688, batch);
                lap("E router");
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
                    const int uw = small ? 2 : l.upWidth, dw = small ? 2 : l.downWidth;
                    int width = std::max(uw, dw), n = 0;
                    group<<<1, 128, 0, stream>>>(ids, 6 * batch, width, uw, dw, perm, src, iu, idn, used);
                    G9_CK(hipMemcpyAsync(&n, used, 4, hipMemcpyDeviceToHost, stream));
                    G9_CK(hipStreamSynchronize(stream));
                    if (n < batch * 6 || n > padded || n % width)
                        throw std::runtime_error("Cascade invalid expert group size");
                    lap("E group");
                    gather<<<n, 256, 0, stream>>>(src, (int *)qbuf, (int *)tmp);
                    if (small)
                        mv_q8_items_w(*l.up, (int *)iu, n / uw, tmp, 2688 / 32, b, 1856, stream, uw);
                    else
                        mv_q8_items(*l.up, (int *)iu, n / uw, tmp, 2688 / 32, b, 1856, stream);
                    lap("E experts up");
                    quant(b, tmp, 1856, n, true);
                    if (small)
                        mv_q8_items_w(*l.down, (int *)idn, n / dw, tmp, 1856 / 32, c, 2688, stream, dw);
                    else
                        mv_q8_items(*l.down, (int *)idn, n / dw, tmp, 1856 / 32, c, 2688, stream);
                    lap("E experts down");
                }
                dense(l.sharedUp, a, y, batch, true);
                lap("E shared up");
                if (batch >= 16 && e.wide)
                    square<<<(batch * 3712 + 255) / 256, 256, 0, stream>>>(a, batch * 3712);
                else
                    quant(a, qbuf, 3712, batch, true);
                dense(l.sharedDown, z, a, batch, true);
                lap("E shared down");
            }
            residual<<<dim3(42, batch), 64, 0, stream>>>(x, z, l.up ? c : nullptr, scores,
                                                         grouped && !l.affine ? perm : nullptr);
            lap("residual");
        }
        if (output && all) {   // a check: every row's logits
            norm<<<batch, 64, 0, stream>>>(y, x, e.finalNorm, 2688);
            dense(e.head, logits + main_floats + part_floats + scan_floats + snap_floats, y, batch);
        } else if (output) {
            norm<<<1, 64, 0, stream>>>(y, x + (batch - 1) * 2688, e.finalNorm, 2688);
            dense(e.head, logits, y, 1);
        }
    };
    if (small && !grouped && !e.prof && DGraphs::enabled())
        e.graph.launch(DGraphs::key(batch, (output ? 1 : 0) | (all ? 2 : 0)), stream, run);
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
