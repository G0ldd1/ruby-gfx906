#include "nemochonk.h"
#include <filesystem>
#include "device.h"
#include "mv.h"
#include "dgraph.h"
#include "gemm.h"
#include "mmq_iq.h"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace g9 {
namespace {

constexpr int block = 256;
__global__ void mtp_embedding(const uint8_t *, float *, int, bool);
__global__ void mtp_argmax(const float *, int, int *);
__global__ void mtp_argmax_val(const float *, int, int, NemoArgmax *);
int grid(int n) { return (n + block - 1) / block; }

template<int N>
__device__ float sum_block(float value, float * scratch) {
    const int lane = threadIdx.x;
    for (int offset = 32; offset; offset /= 2) value += __shfl_xor(value, offset, 64);
    if (lane % 64 == 0) scratch[lane/64] = value;
    __syncthreads();
    value = scratch[0];
    for (int w = 1; w < N/64; ++w) value += scratch[w];
    __syncthreads();
    return value;
}

__global__ void replicate(const float * x, float * streams, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x += blockIdx.y * n;
    streams += blockIdx.y * 3 * n;
    if (i < n) for (int j = 0; j < 3; ++j) streams[j * n + i] = x[i];
}

__global__ void weighted_read(const float * x, const float * read, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x += blockIdx.y * 3 * n;
    y += blockIdx.y * n;
    if (i < n) y[i] = read[0] * x[i] + read[1] * x[n + i] + read[2] * x[2 * n + i];
}

__global__ void weighted_write(float * x, const float * update, const float * write, const float * mix, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x += blockIdx.y * 3 * n;
    update += blockIdx.y * n;
    const float a = x[i], b = x[n + i], c = x[2 * n + i];
    for (int j = 0; j < 3; ++j)
        x[j * n + i] = mix[3 * j] * a + mix[3 * j + 1] * b + mix[3 * j + 2] * c + write[j] * update[i];
}

__global__ void norm(float * x, const float * weight, const float * bias, float eps, int n) {
    __shared__ float scratch[block];
    x += blockIdx.x * n;
    const int lane = threadIdx.x;
    float mean = 0;
    if (bias) {
        for (int i = lane; i < n; i += block) mean += x[i];
        mean = sum_block<block>(mean, scratch) / n;
    }
    float squares = 0;
    for (int i = lane; i < n; i += block) {
        const float v = x[i] - mean;
        squares += v * v;
    }
    const float inverse = rsqrtf(sum_block<block>(squares, scratch) / n + eps);
    for (int i = lane; i < n; i += block) {
        float v = (x[i] - mean) * inverse;
        if (weight) v *= weight[i];
        if (bias) v += bias[i];
        x[i] = v;
    }
}

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ float silu(float x) { return x * sigmoid(x); }

__global__ void convolve(const float * input, const float * weights, float * history, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = history[i], b = history[n + i], c = history[2 * n + i], d = input[i];
    const float * w = weights + 4 * i;
    y[i] = silu(a * w[0] + b * w[1] + c * w[2] + d * w[3]);
    history[i] = b;
    history[n + i] = c;
    history[2 * n + i] = d;
}

__global__ void gdp(float * state, const float * mixed, const float * alpha, const float * beta,
                    const float * rate, const float * dt_bias, float decay_min, const float * gate,
                    float * out, int heads, int rows = 1, float * checkpoint = nullptr) {
    constexpr int d = NemoChonkConfig::state_width, v = NemoChonkConfig::value_width;
    constexpr int steps = NemoChonkConfig::gdp_steps;
    __shared__ float scratch[d];
    const int head = blockIdx.x, col = blockIdx.y, i = threadIdx.x;
    float * cell = state + (head * v + col) * d + i;
    float value = *cell;
    for (int t = 0; t < rows; ++t) {
        const float q = mixed[head * d + i];
        const float * keys = mixed + heads * d;
        const float * vals = mixed + (1 + steps) * heads * d;
        const float dt = alpha[head] + dt_bias[head];
        const float softplus = fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt)));
        float g = softplus * rate[head];
        if (decay_min < 0.0f) g = fminf(0.0f, fmaxf(decay_min, g));
        value *= expf(g);
        for (int step = 0; step < steps; ++step) {
            const int group = step * heads + head;
            float k = keys[group * d + i];
            k *= rsqrtf(sum_block<d>(k * k, scratch) + 1e-6f);
            const float dot = sum_block<d>(value * k, scratch);
            const float delta = (vals[group * v + col] - dot) * sigmoid(beta[group]);
            value += k * delta;
        }
        const float qscale = rsqrtf(sum_block<d>(q * q, scratch) + 1e-6f) * rsqrtf(float(d));
        const float result = sum_block<d>(value * q * qscale, scratch);
        if (i == 0) out[head * v + col] = result * silu(gate[head * v + col]);
        if (checkpoint && t == 0) checkpoint[cell - state] = value;
        mixed += heads * ((1 + steps) * d + steps * v);
        alpha += heads;
        beta += steps * heads;
        gate += heads * v;
        out += heads * v;
    }
    *cell = value;
}

// The same for a run of prompt tokens. gdp_unit first scales every key (and the query) of `mixed` as gdp does; then a head is one
// wave, a lane a value column with its 128 states in registers, and the keys are the same for all lanes. The sums run over the
// states in order, not as sum_block's tree: G9_NEMO_UB=64 keeps gdp.
__global__ void gdp_unit(float * mixed, int heads) {
    constexpr int d = NemoChonkConfig::state_width;
    constexpr int row = (1 + NemoChonkConfig::gdp_steps) * d + NemoChonkConfig::gdp_steps * NemoChonkConfig::value_width;
    float * x = mixed + size_t(blockIdx.y) * heads * row + blockIdx.x * d + threadIdx.x;
    float a = x[0], b = x[64], sum = a * a + b * b;
    for (int offset = 32; offset; offset /= 2) sum += __shfl_xor(sum, offset, 64);
    float scale = rsqrtf(sum + 1e-6f);
    if (blockIdx.x < heads) scale *= rsqrtf(float(d));
    x[0] = a * scale;
    x[64] = b * scale;
}
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(1))) gdp_rows(
        float * __restrict__ state, const float * __restrict__ mixed, const float * __restrict__ alpha,
        const float * __restrict__ beta, const float * __restrict__ rate, const float * __restrict__ dt_bias, float decay_min,
        const float * __restrict__ gate, float * __restrict__ out, int heads, int rows) {
    constexpr int d = NemoChonkConfig::state_width, v = NemoChonkConfig::value_width, steps = NemoChonkConfig::gdp_steps;
    static_assert(v == 64 && d == 128 && steps == 3);
    typedef const __attribute__((address_space(4))) float * Uniform;
    const int head = blockIdx.x, col = threadIdx.x;
    float * cell = state + size_t(head * v + col) * d;
    float s[d];
#pragma unroll
    for (int i = 0; i < d; ++i) s[i] = cell[i];
    const float r = rate[head], bias = dt_bias[head];
    for (int t = 0; t < rows; ++t) {
        const float dt = alpha[head] + bias;
        float g = (fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt)))) * r;
        if (decay_min < 0.0f) g = fminf(0.0f, fmaxf(decay_min, g));
        const float keep = expf(g);
        const float * vals = mixed + (1 + steps) * heads * d + head * v + col;
        const Uniform q = (Uniform) (mixed + head * d);
        const Uniform k0 = (Uniform) (mixed + (heads + head) * d);
        const Uniform k1 = k0 + heads * d, k2 = k1 + heads * d;
        // one word of every cache line of the next token's keys: the loads wait together here, not one after another below
        uint32_t ahead = 0;
        if (t + 1 < rows) {
            const Uniform n = q + heads * ((1 + steps) * d + steps * v);
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
                for (int c = 0; c < d; c += 16) ahead ^= __float_as_uint(n[s4 * heads * d + c]);
        }
        // each pass applies the step before and gathers the next step's dot product
        float dot = 0;
#pragma unroll
        for (int i = 0; i < d; ++i) { s[i] *= keep; dot = fmaf(s[i], k0[i], dot); }
        float delta = (vals[0] - dot) * sigmoid(beta[head]);
        dot = 0;
#pragma unroll
        for (int i = 0; i < d; ++i) { s[i] = fmaf(k0[i], delta, s[i]); dot = fmaf(s[i], k1[i], dot); }
        delta = (vals[heads * v] - dot) * sigmoid(beta[heads + head]);
        dot = 0;
#pragma unroll
        for (int i = 0; i < d; ++i) { s[i] = fmaf(k1[i], delta, s[i]); dot = fmaf(s[i], k2[i], dot); }
        delta = (vals[2 * heads * v] - dot) * sigmoid(beta[2 * heads + head]);
        dot = 0;
#pragma unroll
        for (int i = 0; i < d; ++i) { s[i] = fmaf(k2[i], delta, s[i]); dot = fmaf(s[i], q[i], dot); }
        out[head * v + col] = dot * silu(gate[head * v + col]);
        asm volatile("" :: "s"(ahead));
        mixed += heads * ((1 + steps) * d + steps * v);
        alpha += heads;
        beta += steps * heads;
        gate += heads * v;
        out += heads * v;
    }
#pragma unroll
    for (int i = 0; i < d; ++i) cell[i] = s[i];
}

__global__ void put_half(const float * x, __half * dst, int n, const int * position = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[(position ? size_t(*position) * n : 0) + i] = __float2half_rn(x[i]);
}

__global__ void index_scores(const float * q, const float * weights, const __half * keys,
                             float * scores, int dim, int heads, const int * position = nullptr,
                             int base = 0, int stride = 0) {
    __shared__ float scratch[block];
    const int pos = blockIdx.x, lane = threadIdx.x;
    const int query = blockIdx.y;
    // Must match select_keys's count = (position ? *position : base + query) + 1 so unwritten tails are never read.
    if ((position || stride) && pos > (position ? *position : base + query)) return;
    q += query * dim * heads;
    weights += query * heads;
    scores += size_t(query) * stride;
    const float k = lane < dim ? __half2float(keys[size_t(pos) * dim + lane]) : 0;
    float score = 0;
    for (int h = 0; h < heads; ++h) {
        const float qk = lane < dim ? q[h * dim + lane] * k : 0;
        score += fmaxf(0, sum_block<block>(qk, scratch)) * weights[h];
    }
    if (lane == 0) scores[pos] = score * rsqrtf(float(dim * heads));
}

constexpr int attention_tile = 32;

__global__ void attention_tiles(const float * q, const __half * k, const __half * v, const int * positions,
                                float * partials, int dim, int top, const int * position, int base = 0) {
    __shared__ float wave[4];
    const int h = blockIdx.x, tile = blockIdx.y, lane = threadIdx.x;
    const int query_row = blockIdx.z;
    const int pos = position ? *position : base + query_row;
    const int lo = tile * attention_tile, hi = min(lo + attention_tile, min(top, pos + 1));
    q += size_t(query_row) * gridDim.x * dim;
    if (positions) positions += size_t(query_row) * top;
    float * out = partials + ((size_t(query_row) * gridDim.x + h) * gridDim.y + tile) * (dim + 2);
    if (lo >= hi) return;
    const float query = lane < dim ? q[h*dim+lane] : 0.0f;
    const float scale = rsqrtf(float(dim));
    float maximum = -INFINITY, total = 0, result = 0;
    for (int i = lo; i < hi; ++i) {
        const size_t row = size_t(positions ? positions[i] : i) * dim;
        float dot = lane < dim ? query * __half2float(k[row+lane]) : 0.0f;
        for (int offset = 32; offset; offset /= 2) dot += __shfl_xor(dot, offset, 64);
        if (lane % 64 == 0) wave[lane/64] = dot;
        __syncthreads();
        const float score = ((wave[0]+wave[1])+(wave[2]+wave[3])) * scale;
        const float next = fmaxf(maximum, score);
        const float carry = expf(maximum-next), add = expf(score-next);
        total = total * carry + add;
        if (lane < dim) result = result * carry + add * __half2float(v[row+lane]);
        maximum = next;
        __syncthreads();
    }
    if (lane < dim) out[lane] = result;
    if (lane == 0) {
        out[dim] = maximum;
        out[dim+1] = total;
    }
}

__global__ void merge_attention(const float * partials, float * out, int dim, int top, int stride,
                                const int * position, int base = 0) {
    const int head = blockIdx.x, lane = threadIdx.x, query = blockIdx.y;
    if (lane >= dim) return;
    const int pos = position ? *position : base + query;
    const int tiles = (min(top, pos + 1) + attention_tile - 1) / attention_tile;
    const size_t head_row = size_t(query) * gridDim.x + head;
    const float * row = partials + head_row * stride * (dim + 2);
    float maximum = -INFINITY, total = 0, result = 0;
    for (int t = 0; t < tiles; ++t, row += dim + 2) {
        const float next = fmaxf(maximum, row[dim]);
        const float carry = expf(maximum-next), add = expf(row[dim]-next);
        total = total * carry + row[dim+1] * add;
        result = result * carry + row[lane] * add;
        maximum = next;
    }
    out[head_row*dim+lane] = result / total;
}

// attention_tiles for heads of 128 (R = 2) and 256 (R = 4) values: a tile is one wave with R values a lane, so no barriers. The same
// sums in the same order.
template <int R>
__global__ void __launch_bounds__(64) attention_tiles_wave(const float * q, const __half * k, const __half * v, const int * positions,
                                float * partials, int top, int base) {
    constexpr int dim = 64 * R;
    const int h = blockIdx.x, tile = blockIdx.y, lane = threadIdx.x, query_row = blockIdx.z;
    const int lo = tile * attention_tile, hi = min(lo + attention_tile, min(top, base + query_row + 1));
    if (lo >= hi) return;
    q += size_t(query_row) * gridDim.x * dim + h * dim + lane;
    positions += size_t(query_row) * top;
    float * out = partials + ((size_t(query_row) * gridDim.x + h) * gridDim.y + tile) * (dim + 2);
    const float scale = rsqrtf(float(dim));
    float query[R], result[R], maximum = -INFINITY, total = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) { query[r] = q[64 * r]; result[r] = 0; }
    for (int i = lo; i < hi; ++i) {
        const size_t row = size_t(positions[i]) * dim + lane;
        float part[R], value[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { part[r] = query[r] * __half2float(k[row + 64 * r]); value[r] = __half2float(v[row + 64 * r]); }
#pragma unroll
        for (int offset = 32; offset; offset /= 2)
#pragma unroll
            for (int r = 0; r < R; ++r) part[r] += __shfl_xor(part[r], offset, 64);
        float dot = part[0] + part[1];
        if constexpr (R == 4) dot += part[2] + part[3];
        const float score = dot * scale;
        const float next = fmaxf(maximum, score);
        const float carry = expf(maximum-next), add = expf(score-next);
        total = total * carry + add;
#pragma unroll
        for (int r = 0; r < R; ++r) result[r] = result[r] * carry + add * value[r];
        maximum = next;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) out[lane + 64 * r] = result[r];
    if (lane == 0) {
        out[dim] = maximum;
        out[dim+1] = total;
    }
}

#define NEMO_CONST __attribute__((address_space(4)))
template <int C> __device__ __forceinline__ float nemo_dpp(float v) {
#ifdef __HIP_DEVICE_COMPILE__
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), C, 0xF, 0xF, false));
#else
    return v;
#endif
}
__device__ __forceinline__ float nemo_lane_at(float v, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), lane));
#else
    return v;
#endif
}
template <class F> __device__ __forceinline__ float nemo_fold64(float a, F f) {
    a = f(a, nemo_dpp<0xB1>(a));
    a = f(a, nemo_dpp<0x4E>(a));
    a = f(a, nemo_dpp<0x141>(a));
    a = f(a, nemo_dpp<0x128>(a));
    return f(f(nemo_lane_at(a, 0), nemo_lane_at(a, 16)), f(nemo_lane_at(a, 32), nemo_lane_at(a, 48)));
}
struct NemoFMax { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };
struct NemoFAdd { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };

// Lane-per-key, Q-head-shared (G=16) MQA attention for NemoChonk (Hkv=1, D=128 or 256).
// Eliminates per-key __shfl_xor + __syncthreads() LDS stalls and shares each K/V row across 16 Q heads.
// Uses parts = (limit + 63) / 64 <= (limit + 31) / 32, fitting inside the existing partials buffer.
template <int D>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2)))
attention_keys(const float * __restrict__ q, const __half * __restrict__ k_cache, const __half * __restrict__ v_cache,
               const int * __restrict__ positions, float * __restrict__ partials, int heads, int limit,
               const int * position, int base) {
    constexpr int G = 16;
    constexpr int V = D / 64;   // 2 for D=128, 4 for D=256
    __shared__ float weight[64][G];
    __shared__ int s_idx[64];
    const int hg = blockIdx.x, row = blockIdx.y, piece = blockIdx.z, lane = threadIdx.x;
    const int h0 = hg * G, gn = min(G, heads - h0);
    const int parts = gridDim.z;
    const int pos = position ? *position : base + row;
    const int n = min(limit, pos + 1);
    const int j0 = piece * 64, j1 = min(n, j0 + 64);
    if (j0 >= j1) {
        if (lane < gn) {
            float * p = partials + (((size_t)row * heads + (h0 + lane)) * parts + piece) * (D + 2);
            p[D] = -INFINITY;
            p[D + 1] = 0.0f;
        }
        return;
    }
    const int cnt = j1 - j0;
    const bool mine = lane < cnt;
    const int * pos_row = positions ? (positions + (size_t)row * limit) : nullptr;
    const int key_idx = pos_row ? pos_row[j0 + (mine ? lane : 0)] : (j0 + (mine ? lane : 0));
    s_idx[lane] = key_idx;

    const NEMO_CONST float * qs = (const NEMO_CONST float *)(q + ((size_t)row * heads + h0) * D);
    const __half * kp = k_cache + (size_t)key_idx * D;
    float s[G];
#pragma unroll
    for (int g = 0; g < G; ++g) s[g] = 0.0f;
    for (int i = 0; i < D; i += 32) {
        uint4 b[4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
            b[c] = *(const uint4 *)(kp + i + 8 * c);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t h[4] = {b[c].x, b[c].y, b[c].z, b[c].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(__builtin_bit_cast(__half2, h[j]));
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const int gh = min(g, gn - 1);
                    s[g] = fmaf(f.y, qs[gh * D + i + 8 * c + 2 * j + 1], fmaf(f.x, qs[gh * D + i + 8 * c + 2 * j], s[g]));
                }
            }
        }
    }

    const float scale = rsqrtf(float(D));
    float m[G], d_sum[G], a[G][V];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float sc = s[g] * scale;
        const float mx = nemo_fold64(mine ? sc : -INFINITY, NemoFMax());
        const float e = mine ? expf(sc - mx) : 0.0f;
        weight[lane][g] = e;
        m[g] = mx;
        d_sum[g] = nemo_fold64(e, NemoFAdd());
#pragma unroll
        for (int u = 0; u < V; ++u) a[g][u] = 0.0f;
    }
    __syncthreads();

    for (int j = 0; j < cnt; j += 4) {
        if constexpr (V == 2) {
            uint32_t b[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                b[c] = ((const uint32_t *)(v_cache + (size_t)s_idx[min(j + c, cnt - 1)] * D))[lane];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 f = __half22float2(__builtin_bit_cast(__half2, b[c]));
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float e = weight[j + c][g];
                    a[g][0] = fmaf(f.x, e, a[g][0]);
                    a[g][1] = fmaf(f.y, e, a[g][1]);
                }
            }
        } else {
            uint2 b[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                b[c] = ((const uint2 *)(v_cache + (size_t)s_idx[min(j + c, cnt - 1)] * D))[lane];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 f0 = __half22float2(__builtin_bit_cast(__half2, b[c].x));
                const float2 f1 = __half22float2(__builtin_bit_cast(__half2, b[c].y));
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float e = weight[j + c][g];
                    a[g][0] = fmaf(f0.x, e, a[g][0]);
                    a[g][1] = fmaf(f0.y, e, a[g][1]);
                    a[g][2] = fmaf(f1.x, e, a[g][2]);
                    a[g][3] = fmaf(f1.y, e, a[g][3]);
                }
            }
        }
    }

#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= gn) break;
        float * p = partials + (((size_t)row * heads + (h0 + g)) * parts + piece) * (D + 2);
#pragma unroll
        for (int u = 0; u < V; ++u) p[V * lane + u] = a[g][u];
        if (lane == 0) {
            p[D] = m[g];
            p[D + 1] = d_sum[g];
        }
    }
}

template <int D>
__global__ void __launch_bounds__(256)
attention_sum(const float * __restrict__ partials, float * __restrict__ out, int limit, int stride,
              const int * position, int base) {
    constexpr int V = D / 64;
    __shared__ float l[4], sum[4][D];
    const int head = blockIdx.x, row = blockIdx.y, wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int pos = position ? *position : base + row;
    const int n = min(limit, pos + 1);
    const int used = (n + 63) / 64;
    const int each = (used + 3) / 4, j0 = min(used, wave * each), j1 = min(used, j0 + each);
    const float * p = partials + ((size_t)row * gridDim.x + head) * stride * (D + 2);
    const size_t step = D + 2;
    float mx = -INFINITY;
    for (int j = j0 + lane; j < j1; j += 64)
        mx = fmaxf(mx, p[j * step + D]);
    mx = nemo_fold64(mx, NemoFMax());
    if (!lane) l[wave] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(l[0], l[1]), fmaxf(l[2], l[3]));
    __syncthreads();
    float a[V] = {}, d = 0.0f;
    for (int j = j0; j < j1; j += 4) {
        float m[4], t[4], v[4][V];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float * o = p + min(j + c, j1 - 1) * step;
            m[c] = o[D];
            t[c] = o[D + 1];
#pragma unroll
            for (int u = 0; u < V; ++u) v[c][u] = o[u * 64 + lane];
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (j + c >= j1) break;
            const float u = expf(m[c] - mx);
            d += t[c] * u;
#pragma unroll
            for (int k = 0; k < V; ++k) a[k] = fmaf(v[c][k], u, a[k]);
        }
    }
    if (!lane) l[wave] = d;
#pragma unroll
    for (int k = 0; k < V; ++k) sum[wave][k * 64 + lane] = a[k];
    __syncthreads();
    d = l[0] + l[1] + l[2] + l[3];
    const int i = threadIdx.x;
    if (i < D)
        out[((size_t)row * gridDim.x + head) * D + i] = (sum[0][i] + sum[1][i] + sum[2][i] + sum[3][i]) / d;
}

static bool nemo_keys_enabled() {
    static const bool on = !getenv("G9_NEMO_KEYS") || atoi(getenv("G9_NEMO_KEYS")) != 0;
    return on;
}

static void launch_nemo_attention(const float * q, const __half * k, const __half * v, const int * positions,
                                  float * partials, float * out, int heads, int dim, int limit,
                                  const int * position, int base, int n_queries, hipStream_t stream) {
    if (nemo_keys_enabled() && (dim == 128 || dim == 256)) {
        const int parts = (limit + 63) / 64;
        const dim3 grid_k((heads + 15) / 16, n_queries, parts);
        const dim3 grid_s(heads, n_queries);
        if (dim == 128) {
            attention_keys<128><<<grid_k, 64, 0, stream>>>(q, k, v, positions, partials, heads, limit, position, base);
            attention_sum<128><<<grid_s, 256, 0, stream>>>(partials, out, limit, parts, position, base);
        } else {
            attention_keys<256><<<grid_k, 64, 0, stream>>>(q, k, v, positions, partials, heads, limit, position, base);
            attention_sum<256><<<grid_s, 256, 0, stream>>>(partials, out, limit, parts, position, base);
        }
        return;
    }
    const int tiles = (limit + attention_tile - 1) / attention_tile;
    if (positions && !position && dim == 128)
        attention_tiles_wave<2><<<dim3(heads, tiles, n_queries), 64, 0, stream>>>(q, k, v, positions, partials, limit, base);
    else if (positions && !position && dim == 256)
        attention_tiles_wave<4><<<dim3(heads, tiles, n_queries), 64, 0, stream>>>(q, k, v, positions, partials, limit, base);
    else
        attention_tiles<<<dim3(heads, tiles, n_queries), block, 0, stream>>>(q, k, v, positions, partials, dim, limit, position, base);
    merge_attention<<<dim3(heads, n_queries), block, 0, stream>>>(partials, out, dim, limit, tiles, position, base);
}

// index_scores with a key in one wave, R values a lane: the same sums in the same order
template <int R>
__global__ void __launch_bounds__(64) index_scores_wave(const float * q, const float * weights, const __half * keys,
                                                        float * scores, int heads, int base, int stride) {
    constexpr int dim = 64 * R;
    const int pos = blockIdx.x, lane = threadIdx.x, query = blockIdx.y;
    if (pos > base + query) return;
    q += query * dim * heads + lane;
    weights += query * heads;
    float k[R], score = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) k[r] = __half2float(keys[size_t(pos) * dim + lane + 64 * r]);
    for (int h = 0; h < heads; ++h) {
        float part[R];
#pragma unroll
        for (int r = 0; r < R; ++r) part[r] = q[h * dim + 64 * r] * k[r];
#pragma unroll
        for (int offset = 32; offset; offset /= 2)
#pragma unroll
            for (int r = 0; r < R; ++r) part[r] += __shfl_xor(part[r], offset, 64);
        float dot = part[0];
#pragma unroll
        for (int r = 1; r < R; ++r) dot += part[r];
        score += fmaxf(0, dot) * weights[h];
    }
    if (lane == 0) scores[size_t(query) * stride + pos] = score * rsqrtf(float(dim * heads));
}

__global__ void relu_square(float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float & value = x[blockIdx.y * n + i];
    // The reference applies tanh soft clipping before the rectifier.
    const float rectified = fmaxf(0.0f, 16.0f * tanhf(value / 16.0f));
    value = rectified * rectified;
}

__global__ void route(const float * logits, const float * bias, int n, int top,
                      bool normalize, bool bias_on_logits, float scale, int * ids, float * weights) {
    __shared__ float scores[1024], best[block];
    __shared__ int index[block];
    __shared__ bool used[1024];
    logits += blockIdx.x * n;
    ids += blockIdx.x * top;
    weights += blockIdx.x * top;
    const int lane = threadIdx.x;
    for (int i = lane; i < n; i += block) {
        const float score = (bias_on_logits ? logits[i] : sigmoid(logits[i])) + bias[i];
        scores[i] = isnan(score) ? -INFINITY : score;
        used[i] = false;
    }
    __syncthreads();
    float total = 0;
    for (int j = 0; j < top; ++j) {
        float score = -INFINITY;
        int winner = n;
        for (int i = lane; i < n; i += block) {
            if (!used[i] && (winner == n || scores[i] > score)) {
                score = scores[i];
                winner = i;
            }
        }
        best[lane] = score;
        index[lane] = winner;
        __syncthreads();
        for (int offset = block/2; offset; offset /= 2) {
            if (lane < offset && (best[lane+offset] > best[lane] ||
                    (best[lane+offset] == best[lane] && index[lane+offset] < index[lane]))) {
                best[lane] = best[lane+offset];
                index[lane] = index[lane+offset];
            }
            __syncthreads();
        }
        if (lane == 0) {
            const int chosen = index[0];
            ids[j] = chosen;
            const float w = sigmoid(logits[chosen]);
            weights[j] = w;
            total += w;
            used[chosen] = true;
        }
        __syncthreads();
    }
    if (lane == 0) {
        const float factor = normalize ? scale / fmaxf(total, 6.103515625e-5f) : scale;
        for (int i = 0; i < top; ++i) weights[i] *= factor;
    }
}

__global__ void expert_sum(const float * x, const float * weights, float * y, int n, int top) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float total = 0;
    for (int j = 0; j < top; ++j) total += x[j * n + i] * weights[j];
    y[i] = total;
}

template<bool Multiply>
__global__ void combine(float * x, const float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if constexpr (Multiply) x[blockIdx.y*n+i] *= y[i];
        else x[blockIdx.y*n+i] += y[blockIdx.y*n+i];
    }
}

__global__ void convolve_rows(const float * q, const float * k, const float * v, int nq, int nk, int nv,
                             const float * weights, float * history, float * y, int rows, float * checkpoint = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = nq + nk + nv;
    if (i >= n) return;
    const float * input = i < nq ? q + i : i < nq + nk ? k + i - nq : v + i - nq - nk;
    const int stride = i < nq ? nq : i < nq + nk ? nk : nv;
    float a = history[i], b = history[n+i], c = history[2*n+i];
    const float * w = weights + 4*i;
    for (int t = 0; t < rows; ++t) {
        const float x = input[t * stride];
        y[t*n+i] = silu(a*w[0] + b*w[1] + c*w[2] + x*w[3]);
        a = b;
        b = c;
        c = x;
        if (checkpoint && t == 0) {
            checkpoint[i] = a;
            checkpoint[n+i] = b;
            checkpoint[2*n+i] = c;
        }
    }
    history[i] = a;
    history[n+i] = b;
    history[2*n+i] = c;
}

__global__ void count_experts(const int * ids, int items, int experts, int * counts) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= experts) return;
    int count = 0;
    for (int i = 0; i < items; ++i) count += ids[i] == e;
    counts[e] = count;
}

__global__ void expert_tiles(const int * counts, int experts, int up_tile, int down_tile,
                             int * full_offsets, int * tail_offsets, int2 * up, int2 * down, int * sizes) {
    const int tile = max(up_tile, down_tile);
    int full = 0;
    for (int e = 0; e < experts; ++e) full += counts[e] / tile * tile;
    int row = 0, tail = full, u = 0, d = 0;
    for (int e = 0; e < experts; ++e) {
        const int bulk = counts[e] / tile * tile;
        full_offsets[e] = row;
        tail_offsets[e] = tail;
        for (int i = 0; i < bulk; i += up_tile) up[u++] = make_int2(e, row+i);
        for (int i = 0; i < bulk; i += down_tile) down[d++] = make_int2(e, row+i);
        row += bulk;
        tail += counts[e] - bulk;
    }
    sizes[0] = full;
    sizes[1] = u;
    sizes[2] = d;
}

__global__ void group_experts(const float * x, const int * ids, const int * counts, const int * full_offsets,
                              const int * tail_offsets, int * inverse, int * tail_ids, float * grouped,
                              int width, int top, int tile, int full) {
    __shared__ int row;
    const int item = blockIdx.x;
    if (threadIdx.x == 0) {
        const int expert = ids[item], bulk = counts[expert] / tile * tile;
        int rank = 0;
        for (int i = 0; i < item; ++i) rank += ids[i] == expert;
        row = rank < bulk ? full_offsets[expert] + rank : tail_offsets[expert] + rank - bulk;
        if (rank >= bulk) tail_ids[row-full] = expert;
        inverse[item] = row;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        grouped[row * width+i] = x[item / top * width+i];
}

__global__ void ungroup_experts(const float * x, const int * inverse, const float * weights,
                                float * y, int width, int top) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= width) return;
    float sum = 0;
    for (int j = 0; j < top; ++j) {
        const int item = t*top+j;
        sum += weights[item] * x[inverse[item]*width+i];
    }
    y[t*width+i] = sum;
}

class Stream {
public:
    Stream() { G9_CK(hipStreamCreateWithFlags(&value, hipStreamNonBlocking)); }
    ~Stream() { (void) hipStreamDestroy(value); }
    hipStream_t value = nullptr;
};

// Radix-select the cutoff score, then keep the lowest positions at its tie.
__device__ uint32_t score_key(float score) {
    if (isnan(score)) score = -INFINITY;
    if (score == 0.0f) score = 0.0f; // both signed zeros are equal
    const uint32_t u = __float_as_uint(score);
    return u ^ (u & 0x80000000u ? 0xffffffffu : 0x80000000u);
}

__global__ void select_keys(const float * scores, int * positions, const int * position, int top,
                            int base = 0, int stride = 0, int * nonfinite = nullptr) {
    __shared__ float sums[block];
    const int query = blockIdx.x;
    // Must match index_scores's early-return predicate so only written prefix [0, count) is read.
    const int count = (position ? *position : base + query) + 1;
    scores += size_t(query) * stride;
    positions += size_t(query) * top;
    int rank = min(top, count);
    uint32_t prefix = 0, mask = 0;
    for (uint32_t bit = 0x80000000u; bit; bit >>= 1) {
        int ones = 0;
        for (int i = threadIdx.x; i < count; i += block) {
            const float s = scores[i];
            if (nonfinite && bit == 0x80000000u && !isfinite(s)) atomicOr(nonfinite, 1);
            ones += (score_key(s) & (mask | bit)) == (prefix | bit);
        }
        const int n = int(sum_block<block>(ones, sums));
        if (n >= rank) prefix |= bit;
        else rank -= n;
        mask |= bit;
    }
    // the kept positions in rising order, a block of rows at a time: a lane counts the kept ones before it
    __shared__ int wave_eq[4], wave_keep[4];
    const int lane = threadIdx.x, w = lane >> 6, l = lane & 63;
    int written = 0;
    for (int first = 0; first < count; first += block) {
        const int i = first + lane;
        const bool valid = i < count;
        const uint32_t key = valid ? score_key(scores[i]) : 0u;
        const bool is_eq = valid && key == prefix;
        int eq_before = __popcll(__ballot(is_eq) & ((1ULL << l) - 1));
        if (l == 63) wave_eq[w] = eq_before + int(is_eq);
        __syncthreads();
        for (int k = 0; k < w; ++k) eq_before += wave_eq[k];
        const int equal = wave_eq[0] + wave_eq[1] + wave_eq[2] + wave_eq[3];
        const bool keep = valid && (key > prefix || (is_eq && eq_before < rank));
        int keep_before = __popcll(__ballot(keep) & ((1ULL << l) - 1));
        if (l == 63) wave_keep[w] = keep_before + int(keep);
        __syncthreads();
        for (int k = 0; k < w; ++k) keep_before += wave_keep[k];
        if (keep) positions[written + keep_before] = i;
        written += wave_keep[0] + wave_keep[1] + wave_keep[2] + wave_keep[3];
        rank = max(0, rank - equal);
        __syncthreads();
    }
}

constexpr int NEMO_TS_NB = 8;
constexpr int NEMO_TS_FS = 16;
constexpr size_t NEMO_TS_SMALL = 8192;       // Channel 0: decode & MTP verify (n <= 8192, 1 block)
constexpr size_t NEMO_TS_PIECE = 1u << 18;   // Channel 1: batched prefill (262144 floats = 1 MiB, 8 blocks)
constexpr int NEMO_TS_ERR = 16;

// Graph-safe in-kernel two-card all-reduce.
// Each block keeps its own device sequence counter d_seq[blockIdx.x], so the kernel has no host-side sequence
// argument and can be captured and replayed inside HIP Graphs (DGraphs). Both ranks add rank 0 + rank 1 in
// identical fp32 order so mirrored state stays bit-identical across cards.
__global__ void __launch_bounds__(256)
k_nemo_allreduce(float * __restrict__ x, float * __restrict__ mine_base, const float * __restrict__ other_base,
                 int n, int slot_stride, int * __restrict__ fm_base, const int * __restrict__ fo_base,
                 int * __restrict__ d_seq, int * __restrict__ err, unsigned long long limit, int rank) {
    __shared__ int sh_seq;
    const int tid = threadIdx.x, b = blockIdx.x;
    if (tid == 0) {
        const int sq = d_seq[b] + 1;
        d_seq[b] = sq;
        sh_seq = sq;
    }
    __syncthreads();
    const int seq = sh_seq;
    const int slot = seq & 1;
    float * __restrict__ mine = mine_base + size_t(slot) * slot_stride;
    const float * __restrict__ other = other_base + size_t(slot) * slot_stride;
    const int gt = b * 256 + tid, gn = gridDim.x * 256, n4 = n / 4;
    for (int i = gt; i < n4; i += gn) ((float4 *) mine)[i] = ((const float4 *) x)[i];
    if (gt < n - 4 * n4) mine[4 * n4 + gt] = x[4 * n4 + gt];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const int foff = (slot * NEMO_TS_NB + b) * NEMO_TS_FS;
        *(volatile int *) (fm_base + foff) = seq;
        __threadfence_system();
        const volatile int * fo = fo_base + foff;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) {
                *(volatile int *) err = seq;
                __threadfence_system();
                break;
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < n4; i += gn) {
        const float4 a = ((const float4 *) x)[i], o = ((const float4 *) other)[i];
        float4 s;
        if (rank == 0) { s.x = a.x + o.x; s.y = a.y + o.y; s.z = a.z + o.z; s.w = a.w + o.w; }
        else           { s.x = o.x + a.x; s.y = o.y + a.y; s.z = o.z + a.z; s.w = o.w + a.w; }
        ((float4 *) x)[i] = s;
    }
    if (gt < n - 4 * n4) {
        const int idx = 4 * n4 + gt;
        x[idx] = rank == 0 ? (x[idx] + other[idx]) : (other[idx] + x[idx]);
    }
}

struct NemoComm {
    int dev[2] = {0, 0};
    unsigned long long limit[2] = {0, 0};
    float * buf0[2] = {}, * buf1[2] = {};
    int * flags0 = nullptr, * flags1 = nullptr, * err = nullptr;
    float * dbuf0[2][2] = {}, * dbuf1[2][2] = {};
    int * dfl0[2][2] = {}, * dfl1[2][2] = {};
    int * derr[2] = {};
    int * d_seq0[2] = {}, * d_seq1[2] = {};
    void * p2p_mem = nullptr;
    int p2p_dev = -1;

    static constexpr size_t FLAG_INTS = size_t(2) * 2 * NEMO_TS_NB * NEMO_TS_FS;

    NemoComm(int a, int b) {
        dev[0] = a; dev[1] = b;
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipHostMalloc((void **) &buf0[r], 2 * NEMO_TS_SMALL * sizeof(float), fl));
            G9_CK(hipHostMalloc((void **) &buf1[r], 2 * NEMO_TS_PIECE * sizeof(float), fl));
        }
        G9_CK(hipHostMalloc((void **) &flags0, FLAG_INTS * sizeof(int), fl));
        G9_CK(hipHostMalloc((void **) &flags1, FLAG_INTS * sizeof(int), fl));
        G9_CK(hipHostMalloc((void **) &err, 2 * NEMO_TS_ERR * sizeof(int), fl));
        std::memset(flags0, 0, FLAG_INTS * sizeof(int));
        std::memset(flags1, 0, FLAG_INTS * sizeof(int));
        std::memset(err, 0, 2 * NEMO_TS_ERR * sizeof(int));
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipSetDevice(dev[r]));
            for (int q = 0; q < 2; ++q) {
                G9_CK(hipHostGetDevicePointer((void **) &dbuf0[r][q], buf0[q], 0));
                G9_CK(hipHostGetDevicePointer((void **) &dbuf1[r][q], buf1[q], 0));
            }
            int * df0 = nullptr, * df1 = nullptr;
            G9_CK(hipHostGetDevicePointer((void **) &df0, flags0, 0));
            G9_CK(hipHostGetDevicePointer((void **) &df1, flags1, 0));
            for (int q = 0; q < 2; ++q) {
                dfl0[r][q] = df0 + size_t(q) * 2 * NEMO_TS_NB * NEMO_TS_FS;
                dfl1[r][q] = df1 + size_t(q) * 2 * NEMO_TS_NB * NEMO_TS_FS;
            }
            G9_CK(hipHostGetDevicePointer((void **) &derr[r], err, 0));
            derr[r] += r * NEMO_TS_ERR;
            G9_CK(hipMalloc((void **) &d_seq0[r], NEMO_TS_NB * sizeof(int)));
            G9_CK(hipMalloc((void **) &d_seq1[r], NEMO_TS_NB * sizeof(int)));
            G9_CK(hipMemset(d_seq0[r], 0, NEMO_TS_NB * sizeof(int)));
            G9_CK(hipMemset(d_seq1[r], 0, NEMO_TS_NB * sizeof(int)));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev[r]));
            limit[r] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;
        }
        p2p_init();
        G9_CK(hipSetDevice(dev[0]));
    }

    ~NemoComm() {
        if (p2p_mem) {
            (void) hipSetDevice(p2p_dev);
            (void) hipFree(p2p_mem);
            p2p_mem = nullptr;
        }
        for (int r = 0; r < 2; ++r) {
            (void) hipSetDevice(dev[r]);
            if (d_seq0[r]) (void) hipFree(d_seq0[r]);
            if (d_seq1[r]) (void) hipFree(d_seq1[r]);
        }
        for (int r = 0; r < 2; ++r) {
            if (buf0[r]) (void) hipHostFree(buf0[r]);
            if (buf1[r]) (void) hipHostFree(buf1[r]);
        }
        if (flags0) (void) hipHostFree(flags0);
        if (flags1) (void) hipHostFree(flags1);
        if (err) (void) hipHostFree(err);
        (void) hipSetDevice(dev[0]);
    }

    // Asymmetric-BAR safe P2P (matching src/models/qwen3.8-27b/rs_p2p.inc): if at least one card can reach
    // the other's VRAM, rank B's mailboxes and flags live in card A's uncached/fine-grained VRAM while rank A
    // stays in host memory. Never uses hipMemcpyPeer. G9_RS_P2P=0 forces host memory for both.
    void p2p_init() {
        const char * e = getenv("G9_RS_P2P");
        if (e && !atoi(e)) return;
        int can[2] = {0, 0};
        for (int r = 0; r < 2; ++r)
            if (dev[0] == dev[1] || hipDeviceCanAccessPeer(&can[r], dev[r], dev[r ^ 1]) != hipSuccess) {
                (void) hipGetLastError();
                can[r] = 0;
            }
        auto host = [&](const char * why) {
            fprintf(stderr, "NemoChonk G9_RS_P2P: %s (can-access-peer %d->%d %d, %d->%d %d): exchanges through host memory\n",
                    why, dev[0], dev[1], can[0], dev[1], dev[0], can[1]);
            G9_CK(hipSetDevice(dev[0]));
        };
        if (!can[0] && !can[1]) return host("neither card reaches the other's memory");
        const int b = can[1] ? 1 : 0, a = b ^ 1;
        G9_CK(hipSetDevice(dev[b]));
        const hipError_t pe = hipDeviceEnablePeerAccess(dev[a], 0);
        if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
            (void) hipGetLastError();
            return host("peer access refused");
        }
        (void) hipGetLastError();
        G9_CK(hipSetDevice(dev[a]));
        const size_t nb0 = 2 * NEMO_TS_SMALL * sizeof(float);
        const size_t nb1 = 2 * NEMO_TS_PIECE * sizeof(float);
        const size_t nf = size_t(2) * NEMO_TS_NB * NEMO_TS_FS * sizeof(int);
        const size_t total = nb0 + nb1 + 2 * nf;
        void * p = nullptr;
        const char * kind = "uncached";
#ifdef hipDeviceMallocUncached
        if (hipExtMallocWithFlags(&p, total, hipDeviceMallocUncached) != hipSuccess) {
            (void) hipGetLastError();
            p = nullptr;
        }
#endif
        if (!p) {
            kind = "fine-grained";
            if (hipExtMallocWithFlags(&p, total, hipDeviceMallocFinegrained) != hipSuccess) {
                (void) hipGetLastError();
                return host("no fine-grained memory");
            }
        }
        G9_CK(hipMemset(p, 0, total));
        G9_CK(hipDeviceSynchronize());
        p2p_mem = p;
        p2p_dev = dev[a];
        char * c = static_cast<char *>(p);
        for (int r = 0; r < 2; ++r) {
            dbuf0[r][b] = reinterpret_cast<float *>(c);
            dbuf1[r][b] = reinterpret_cast<float *>(c + nb0);
            dfl0[r][b] = reinterpret_cast<int *>(c + nb0 + nb1);
            dfl1[r][b] = reinterpret_cast<int *>(c + nb0 + nb1 + nf);
        }
        fprintf(stderr, "NemoChonk G9_RS_P2P: rank %d (card %d) writes halves and flags into card %d's VRAM (%s; peer %d->%d %d, %d->%d %d)\n",
                b, dev[b], dev[a], kind, dev[0], dev[1], can[0], dev[1], dev[0], can[1]);
        G9_CK(hipSetDevice(dev[0]));
    }

    void sum(int r, float * x, size_t n, hipStream_t st) const {
        if (!n) return;
        if (n <= NEMO_TS_SMALL) {
            k_nemo_allreduce<<<1, 256, 0, st>>>(x, dbuf0[r][r], dbuf0[r][r ^ 1], int(n), int(NEMO_TS_SMALL),
                                                dfl0[r][r], dfl0[r][r ^ 1], d_seq0[r], derr[r], limit[r], r);
            return;
        }
        for (size_t o = 0; o < n; o += NEMO_TS_PIECE) {
            const int m = int(std::min(NEMO_TS_PIECE, n - o));
            k_nemo_allreduce<<<NEMO_TS_NB, 256, 0, st>>>(x + o, dbuf1[r][r], dbuf1[r][r ^ 1], m, int(NEMO_TS_PIECE),
                                                         dfl1[r][r], dfl1[r][r ^ 1], d_seq1[r], derr[r], limit[r], r);
        }
    }

    void check() const {
        const int e0 = ((volatile int *) err)[0];
        const int e1 = ((volatile int *) err)[NEMO_TS_ERR];
        if (e0 || e1) {
            fprintf(stderr, "NemoChonk two-card exchange timed out (card %d seq=%d, card %d seq=%d)\n",
                    dev[0], e0, dev[1], e1);
            abort();
        }
    }
};

class NemoWorker {
public:
    explicit NemoWorker(int dev)
        : bal_(!getenv("G9_RS_BAL") || atoi(getenv("G9_RS_BAL")) != 0),
          th_([this, dev] { loop(dev); }) {}
    ~NemoWorker() {
        { std::lock_guard<std::mutex> l(m_); quit_.store(true, std::memory_order_release); posted_.fetch_add(1, std::memory_order_release); }
        cv_.notify_one();
        if (th_.joinable()) th_.join();
    }
    void post(std::function<void()> fn) {
        err_ = nullptr;
        fn_ = std::move(fn);
        const uint32_t next = posted_.load(std::memory_order_relaxed) + 1;
        if (bal_) {
            posted_.store(next, std::memory_order_release);
        } else {
            { std::lock_guard<std::mutex> l(m_); posted_.store(next, std::memory_order_release); }
            cv_.notify_one();
        }
    }
    std::exception_ptr wait() {
        const uint32_t target = posted_.load(std::memory_order_relaxed);
        if (bal_) {
            while (done_.load(std::memory_order_acquire) != target) pause();
        } else {
            std::unique_lock<std::mutex> l(m_);
            cv_done_.wait(l, [&] { return done_.load(std::memory_order_acquire) == target; });
        }
        return err_;
    }
private:
    static void pause() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    void loop(int dev) {
        G9_CK(hipSetDevice(dev));
        uint32_t seen = 0;
        for (;;) {
            if (bal_) {
                while (posted_.load(std::memory_order_acquire) == seen) pause();
            } else {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load(std::memory_order_acquire) != seen; });
            }
            ++seen;
            if (quit_.load(std::memory_order_acquire)) return;
            try { fn_(); } catch (...) { err_ = std::current_exception(); }
            if (bal_) {
                done_.store(seen, std::memory_order_release);
            } else {
                { std::lock_guard<std::mutex> l(m_); done_.store(seen, std::memory_order_release); }
                cv_done_.notify_one();
            }
        }
    }
    bool bal_ = true;
    std::atomic<bool> quit_{false};
    std::atomic<uint32_t> posted_{0}, done_{0};
    std::mutex m_;
    std::condition_variable cv_, cv_done_;
    std::function<void()> fn_;
    std::exception_ptr err_;
    std::thread th_;
};

struct NemoPeerArg {
    NemoComm * comm = nullptr;
    int rank = 0;
    int dev = 0;
};

} // namespace

class NemoChonk::Impl {
public:
    Impl(const GGUFFile & f, int ctx, bool side = false, const NemoPeerArg * peer_arg = nullptr)
        : file(f), full_cfg(load_nemochonk_config(f)),
          n_cards(init_cards(peer_arg, side, rank, dev, peer_dev)),
          cfg(n_cards == 2 ? split_nemochonk_config(full_cfg) : full_cfg),
          context(ctx) {
        if (full_cfg.draft_only != side || full_cfg.nextn != int(side))
            throw std::runtime_error("NemoChonk expected separate trunk and single-block draft GGUFs");
        if (ctx < 1 || ctx > full_cfg.max_ctx)
            throw std::runtime_error("NemoChonk context is outside the trained range");

        G9_CK(hipSetDevice(dev));
        if (peer_arg) comm = peer_arg->comm;
        mv_set_multi(true);
        const auto plan = fit_nemochonk(f, full_cfg, n_cards);
        const auto free = device_free_bytes();
        const size_t payload = plan.bytes(ctx);
        fprintf(stderr, "NemoChonk%s fit: weights=%zu state=%zu scratch=%zu cache_per_token=%zu context=%d"
                        " payload=%zu reserve=%zu free=%zu total=%zu\n",
                n_cards == 2 ? (rank ? " [card 1]" : " [card 0]") : "",
                plan.weights, plan.state, plan.scratch, plan.cache_per_token, ctx,
                payload, plan.reserve, free, device_total_bytes());
        if (ctx > plan.max_ctx(free, full_cfg.max_ctx))
            throw std::runtime_error("NemoChonk VRAM fit refused: max context " + std::to_string(plan.max_ctx(free, full_cfg.max_ctx)));

        stream = std::make_unique<Stream>();
        weights.alloc(plan.weights);
        upload();
        bind_weights();
        memory.alloc(plan.state + plan.scratch + plan.cache_per_token * ctx);
        assign_memory();
        pinned_tokens.alloc(cfg.width);
        index_nonfinite_dev.alloc(sizeof(int));
        index_nonfinite_host.alloc(1);
        *index_nonfinite_host.data = 0;
        step_params.alloc();
        if (rank == 0) logits.resize(full_cfg.vocab);
        else rank_logits.resize(cfg.vocab);
        reset_local();
        fprintf(stderr, "NemoChonk%s loaded: %s, free_after=%zu\n",
                n_cards == 2 ? (rank ? " [card 1]" : " [card 0]") : "",
                device_caps_line().c_str(), device_free_bytes());

        if (!peer_arg && n_cards == 2) {
            owned_comm = std::make_unique<NemoComm>(dev, peer_dev);
            comm = owned_comm.get();
            worker = std::make_unique<NemoWorker>(peer_dev);
            NemoPeerArg arg{comm, 1, peer_dev};
            worker->post([&] { peer = std::make_unique<Impl>(f, ctx, side, &arg); });
            if (auto e = worker->wait()) std::rethrow_exception(e);
            G9_CK(hipSetDevice(dev));
        }
    }

    ~Impl() {
        draft.reset();
        if (peer && worker) {
            worker->post([this] { peer.reset(); });
            (void) worker->wait();
        }
        worker.reset();
        owned_comm.reset();
        (void) hipSetDevice(dev);
    }

    void attach(const std::string & path) {
        if (path.empty()) return;
        side_file = std::make_unique<GGUFFile>();
        side_file->open(path);
        const auto c = load_nemochonk_config(*side_file);
        if (!c.draft_only || c.layers != full_cfg.layers || c.width != full_cfg.width || c.vocab != full_cfg.vocab ||
            c.scratch_width() < 2 * c.width || c.head_dim != full_cfg.head_dim || c.heads != full_cfg.heads ||
            c.experts != full_cfg.experts || c.latent != full_cfg.latent)
            throw std::runtime_error("incompatible NemoChonk --mtp-file");
        if (n_cards == 2) {
            const auto sc = split_nemochonk_config(c);
            if (sc.scratch_width() < 2 * sc.width)
                throw std::runtime_error("incompatible NemoChonk --mtp-file for two-card split");
            NemoPeerArg a0{comm, 0, dev}, a1{comm, 1, peer->dev};
            G9_CK(hipSetDevice(dev));
            draft = std::make_unique<Impl>(*side_file, context, true, &a0);
            worker->post([&] { peer->draft = std::make_unique<Impl>(*side_file, context, true, &a1); });
            if (auto e = worker->wait()) std::rethrow_exception(e);
            G9_CK(hipSetDevice(dev));
            run_both([](Impl & m) { m.prepare_pair(); });
        } else {
            draft = std::make_unique<Impl>(*side_file, context, true);
            prepare_pair();
        }
    }

    bool has_draft() const { return bool(draft); }
    NemoMtpResult verify_pair(int32_t committed, NemoMtpStats & stats);
    int32_t verify(int32_t committed, NemoMtpStats & stats, int32_t top[2]);
    void settle(bool hit, NemoMtpStats & stats);
    void pair_logits(int row, float * dst);

    const std::vector<float> & read(const int32_t * ids, int n, bool want) {
        if (!ids || n < 1 || n > context - pos) throw std::runtime_error("NemoChonk read outside the context");
        for (int i = 0; i < n; ++i) check_token(ids[i]);
        if (n >= 16 && start_batch())
            for (int i = 0; i < n; i += batch_size) {
                const int nt = std::min(batch_size, n - i);
                forward_chunk(ids + i, nt, want && i + nt == n);
            }
        else for (int i = 0; i < n; ++i) step(ids[i], want && i + 1 == n);
        return logits;
    }
    void resume(int n) {
        if (n < 0 || n > context) throw std::runtime_error("NemoChonk resume outside the context");
        auto one = [n](Impl & m) {
            m.pos = n;
            m.saved_pos = 0;
            if (m.draft) m.draft->pos = std::max(0, n - 1);   // the head's rows trail the trunk's by one
        };
        one(*this);
        if (peer) one(*peer);
    }
    int n_past() const { return pos; }
    // the recurrent state, and the trunk's last output (the head's next input)
    std::vector<StateRegion> state_regions() const {
        std::vector<StateRegion> r;
        if (state_bytes) r.push_back({memory.p, state_bytes, nullptr});
        if (draft) r.push_back({work[0], cfg.width * sizeof(float), nullptr});
        if (peer) {
            if (peer->state_bytes) r.push_back({peer->memory.p, peer->state_bytes, peer->s()});
            if (peer->draft) r.push_back({peer->work[0], peer->cfg.width * sizeof(float), peer->s()});
        }
        return r;
    }
    hipStream_t stream_handle() const { return s(); }
    static constexpr int small_chunk = 64;    // the size, and up to it the kernels, of the releases up to 2.2.4
    static size_t batch_bytes(const NemoChonkConfig & cfg, int context, bool with_draft, int batch_size);
    static constexpr int sparse_rows = 64;    // queries whose index scores and partial sums are held at once
    // floats a token in each of Batch::work, by what batch_recurrent, batch_attend, batch_ffn and ingest put there
    static std::array<size_t, 10> batch_widths(const NemoChonkConfig & c) {
        const int h = c.gdp_heads, d = c.state_width, v = c.value_width, q = c.heads * c.head_dim, e = c.width;
        const std::array<int, 10> w = {e, e,
            std::max({e, h*d, q, c.max_ff()}),
            std::max({e, c.gdp_steps*h*d, c.head_dim, c.experts}),
            std::max({2*e, c.gdp_steps*h*v, c.head_dim, c.latent}),
            std::max({e, h, c.index_dim}),
            std::max({c.gdp_steps*h, q, c.head_dim}),
            std::max({h*v, c.index_heads, c.head_dim}),
            std::max({c.conv_channels(), c.index_heads*c.index_dim, c.index_dim}),
            h*v};
        std::array<size_t, 10> padded;
        for (int i = 0; i < 10; ++i) padded[i] = (size_t(w[i]) + 63) / 64 * 64;
        return padded;
    }
    static size_t batch_rows(const NemoChonkConfig & cfg, int batch_size) {   // a chunk's expert rows, padded by group_rows
        return size_t(batch_size) * cfg.active_experts + (batch_size > small_chunk ? 7 * size_t(cfg.experts) : 0);
    }

    void save_prompt() {
        if (!pos) throw std::logic_error("empty NemoChonk checkpoint");
        run_both([](Impl & m) { m.save_prompt_local(); });
        saved_logits = logits;
    }

    const std::vector<float> & restore_prompt() {
        if (!saved_pos) throw std::logic_error("no NemoChonk checkpoint");
        run_both([](Impl & m) { m.restore_prompt_local(); });
        logits = saved_logits;
        return logits;
    }

    void reset() {
        run_both([](Impl & m) { m.reset_local(); });
    }

    const std::vector<float> & prefill(const std::vector<int32_t> & ids) {
        return forward_tokens(ids.data(), ids.size(), nullptr);
    }

    const std::vector<float> & forward_tokens(const int32_t * ids, size_t n, float * all_logits) {
        if (!ids || !n || n > size_t(context - pos))
            throw std::runtime_error("NemoChonk forward needs nonempty tokens within the remaining context");
        for (size_t i = 0; i < n; ++i) check_token(ids[i]);
        if (!all_logits && n >= 16 && start_batch()) {
            for (size_t i = 0; i < n; i += batch_size) {
                const int nt = std::min<size_t>(batch_size, n - i);
                forward_chunk(ids + i, nt, i + nt == n);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                step(ids[i], all_logits || i + 1 == n);
                if (all_logits) std::copy(logits.begin(), logits.end(), all_logits + i * full_cfg.vocab);
            }
        }
        return logits;
    }

    const std::vector<float> & decode(int32_t id) {
        if (pos >= context) throw std::runtime_error("NemoChonk context exhausted");
        check_token(id);
        step(id, true);
        return logits;
    }

private:
    struct HyperWeights {
        const float *read = nullptr, *write = nullptr, *mix = nullptr;
    };

    struct LayerWeights {
        HyperWeights attn, ffn;
        const DevMat * attn_gate = nullptr;
        const DevMat * attn_k = nullptr;
        const DevMat * attn_output = nullptr;
        const DevMat * attn_q = nullptr;
        const DevMat * attn_v = nullptr;
        const DevMat * ffn_down = nullptr;
        const DevMat * ffn_down_exps = nullptr;
        const DevMat * ffn_down_shexp = nullptr;
        const DevMat * ffn_gate_inp = nullptr;
        const DevMat * ffn_latent_down = nullptr;
        const DevMat * ffn_latent_up = nullptr;
        const DevMat * ffn_up = nullptr;
        const DevMat * ffn_up_exps = nullptr;
        const DevMat * ffn_up_shexp = nullptr;
        const DevMat * indexer_attn_k = nullptr;
        const DevMat * indexer_attn_q_b = nullptr;
        const DevMat * indexer_proj = nullptr;
        const DevMat * nextn_eh_proj = nullptr;
        const DevMat * ssm_alpha = nullptr;
        const DevMat * ssm_beta = nullptr;
        const float * _mix = nullptr;
        const float * _write = nullptr;
        const float * attn_norm = nullptr;
        const float * exp_probs_b_bias = nullptr;
        const float * ffn_norm = nullptr;
        const float * ffn_pre_exp_norm = nullptr;
        const float * ffn_routed_norm = nullptr;
        const float * hc_moe_read = nullptr;
        const float * indexer_k_norm_bias = nullptr;
        const float * indexer_k_norm = nullptr;
        const float * indexer_q_norm_bias = nullptr;
        const float * indexer_q_norm = nullptr;
        const float * nextn_enorm = nullptr;
        const float * nextn_hnorm = nullptr;
        const float * nextn_shared_head_norm = nullptr;
        const float * ssm_a = nullptr;
        const float * ssm_conv1d = nullptr;
        const float * ssm_dt_bias = nullptr;
        const float * ssm_norm = nullptr;
    };

    std::vector<LayerWeights> layer_weights;
    const DevMat * head = nullptr;
    const float *head_read = nullptr, *output_norm = nullptr;
    const TensorInfo * embedding_table = nullptr;

    struct LayerMemory {
        float * state = nullptr, * history = nullptr;
        __half * k = nullptr, * v = nullptr, * idx = nullptr;
    };

    const GGUFFile & file;
    const NemoChonkConfig full_cfg;
    int rank = 0, dev = 0, peer_dev = 0;
    const int n_cards;
    const NemoChonkConfig cfg;
    const int context;
    std::unique_ptr<NemoComm> owned_comm;
    NemoComm * comm = nullptr;
    std::unique_ptr<NemoWorker> worker;
    std::unique_ptr<Impl> peer;
    std::unique_ptr<GGUFFile> side_file;
    std::unique_ptr<Impl> draft;
    int pos = 0, saved_pos = 0;
    std::vector<uint8_t> saved_state;
    std::vector<float> saved_hidden, saved_logits;
    std::unique_ptr<Stream> stream;
    DevBuf weights, memory;
    DevBuf pair_memory, device_embedding;
    void prepare_pair();
    void pair_layers(bool sparse0, bool sparse1, int limit);
    void verify_local(int32_t committed, int32_t proposed, bool sparse0, bool sparse1, int limit);
    void settle_local(int32_t proposed, bool hit);
    int32_t pending_draft = -1;      // between verify and settle
    float * pair_rows = nullptr;     // the pair's two rows of logits
    struct Batch;
    void ingest(const int32_t * ids, int nt, const float * hid, Batch & b, hipStream_t st);
    std::unordered_map<std::string, DevMat> tensors;
    std::vector<LayerMemory> layers;
    template <typename T>
    struct PinnedBuffer {
        T * data = nullptr;
        void alloc(size_t count) {
            G9_CK(hipHostMalloc(reinterpret_cast<void **>(&data), count * sizeof(T), hipHostMallocDefault));
        }
        ~PinnedBuffer() { if (data) (void) hipHostFree(data); }
    };
    int batch_size = NemoChonk::chunk();
    struct Batch {
        explicit Batch(hipStream_t s) : gemm(s) {}
        Gemm gemm;
        PinnedBuffer<float> tokens, draft_tokens;
        float * hidden = nullptr;   // with an MTP head: the trunk's output before each token, one row more than a chunk
        PinnedBuffer<int> counts;
        DevBuf arena, sizes;
        float *work[10]{}, *streams = nullptr, *route_weights = nullptr;
        float *grouped = nullptr, *up = nullptr, *down = nullptr, *scores = nullptr, *partials = nullptr;
        int *ids = nullptr, *inverse = nullptr, *counts_dev = nullptr, *offsets = nullptr, *positions = nullptr;
        int *tail_offsets = nullptr, *tail_ids = nullptr, *src = nullptr;
        int2 *up_tiles = nullptr, *down_tiles = nullptr;
        void * quant = nullptr;
    };
    std::unique_ptr<Batch> batch;
    PinnedBuffer<float> pinned_tokens;
    PinnedBuffer<int> winners;
    PinnedBuffer<NemoArgmax> winners_pair;
    DevBuf index_nonfinite_dev;
    PinnedBuffer<int> index_nonfinite_host;
    std::vector<float> logits, rank_logits;
    DStepBuf step_params;
    DGraphs graphs;
    size_t state_bytes = 0;
    float * work[8]{}, * streams = nullptr, * output = nullptr, * expert_up = nullptr, * expert_down = nullptr;
    float * route_weights = nullptr, * device_scores = nullptr, * attention_partials = nullptr;
    int * route_ids = nullptr, * device_positions = nullptr;
    void * quant = nullptr;

    static int init_cards(const NemoPeerArg * peer_arg, bool side, int & rank_out, int & dev_out, int & peer_dev_out) {
        if (peer_arg) {
            rank_out = peer_arg->rank;
            dev_out = peer_arg->dev;
            peer_dev_out = peer_arg->dev;
            return 2;
        }
        int cur = 0;
        G9_CK(hipGetDevice(&cur));
        rank_out = 0;
        dev_out = cur;
        peer_dev_out = cur;
        if (side) return 1;
        const char * rs = getenv("G9_RSPLIT");
        if (!rs || !*rs || std::strcmp(rs, "0") == 0) return 1;
        int nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        if (parse_nemochonk_rsplit(rs, nd, dev_out, peer_dev_out)) return 2;
        return 1;
    }

    template <class F>
    void run_both(F && f) {
        if (!peer) { f(*this); return; }
        G9_CK(hipSetDevice(dev));
        worker->post([&] { f(*peer); });
        std::exception_ptr e0;
        try { f(*this); } catch (...) { e0 = std::current_exception(); }
        std::exception_ptr e1 = worker->wait();
        if (comm) comm->check();
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
    }

    void allreduce(float * ptr, size_t n) {
        if (comm) comm->sum(rank, ptr, n, s());
    }

    void save_prompt_local() {
        saved_pos = 0;
        saved_state.resize(state_bytes);
        G9_CK(hipMemcpy(saved_state.data(), memory.p, state_bytes, hipMemcpyDeviceToHost));
        if (draft) {
            saved_hidden.resize(cfg.width);
            G9_CK(hipMemcpy(saved_hidden.data(), work[0], cfg.width * sizeof(float), hipMemcpyDeviceToHost));
        }
        saved_pos = pos;
    }

    void restore_prompt_local() {
        // KV and index rows are append-only. Rewinding the cursors hides every
        // later row. GDP and convolution history are updated in place.
        G9_CK(hipMemcpy(memory.p, saved_state.data(), state_bytes, hipMemcpyHostToDevice));
        if (draft) {
            G9_CK(hipMemcpy(work[0], saved_hidden.data(), cfg.width * sizeof(float), hipMemcpyHostToDevice));
            draft->pos = saved_pos - 1;
        }
        pos = saved_pos;
    }

    void reset_local() {
        saved_pos = 0;
        if (draft) draft->reset_local();
        if (state_bytes) G9_CK(hipMemsetAsync(memory.p, 0, state_bytes, s()));
        G9_CK(hipStreamSynchronize(s()));
        pos = 0;
    }

    hipStream_t s() const { return stream->value; }

    void upload() {
        std::vector<uint8_t> sliced, packed;
        for (const auto & w : plan_nemochonk_weights(file, full_cfg, n_cards)) {
            auto * target = weights.as<uint8_t>() + w.offset;
            const auto * source = file.data(*w.tensor);
            if (w.slice != NemoSlice::NONE) {
                slice_nemochonk_tensor(w, source, rank, full_cfg, sliced);
                source = sliced.data();
            }
            if (w.layout.blck) {
                packed.resize(w.bytes);
                v4_pack(w.layout, source, packed.data());
                G9_CK(hipMemcpy(target, packed.data(), w.bytes, hipMemcpyHostToDevice));
            } else if (w.tensor->type == GGML_TYPE_F16) {
                std::vector<float> expanded(w.bytes / sizeof(float));
                ggml_get_type_traits(GGML_TYPE_F16)->to_float(source, expanded.data(), expanded.size());
                G9_CK(hipMemcpy(target, expanded.data(), w.bytes, hipMemcpyHostToDevice));
            } else {
                G9_CK(hipMemcpy(target, source, w.bytes, hipMemcpyHostToDevice));
            }
            tensors.emplace(w.tensor->name, DevMat{w.layout, target});
        }
    }

    void assign_memory() {
        uint8_t * p = memory.as<uint8_t>();
        auto take = [&p](size_t bytes) { auto * start = p; p += bytes; return start; };
        auto floats = [&](size_t count) { return reinterpret_cast<float *>(take(count * sizeof(float))); };
        auto halves = [&](size_t count) { return reinterpret_cast<__half *>(take(count * sizeof(__half))); };
        layers.resize(cfg.layers + cfg.nextn);
        for (int i = 0; !cfg.draft_only && i < cfg.layers; ++i) {
            if (cfg.kv_heads[i]) continue;
            layers[i].state = floats(cfg.gdp_heads * cfg.state_width * cfg.value_width);
            layers[i].history = floats((cfg.conv_width - 1) * cfg.conv_channels());
        }
        state_bytes = p - memory.as<uint8_t>();
        const int n = cfg.scratch_width(), top = cfg.active_experts;
        for (auto & b : work) b = floats(n);
        streams = floats(cfg.streams * cfg.width);
        output = floats(cfg.vocab);
        expert_up = floats(top * cfg.max_ff());
        expert_down = floats(top * cfg.latent);
        route_weights = floats(top);
        route_ids = reinterpret_cast<int *>(floats(top));
        device_positions = reinterpret_cast<int *>(floats(cfg.index_top));
        device_scores = floats(context);
        attention_partials = floats(size_t(cfg.heads) * ((cfg.index_top + attention_tile - 1) / attention_tile) *
                                    (cfg.head_dim + 2));
        quant = take(top * q8_bytes((n + 31) / 32 * 32));
        for (int i = cfg.draft_only ? cfg.layers : 0; i < int(layers.size()); ++i) {
            if (!cfg.kv_heads[i]) continue;
            layers[i].k = halves(size_t(context) * cfg.head_dim);
            layers[i].v = halves(size_t(context) * cfg.head_dim);
            layers[i].idx = halves(size_t(context) * cfg.index_dim);
        }
        if (size_t(p - memory.as<uint8_t>()) != memory.n) throw std::logic_error("NemoChonk fit and allocation disagree");
    }

    void check_token(int32_t id) const {
        if (id < 0 || id >= full_cfg.vocab) throw std::runtime_error("NemoChonk token outside vocabulary");
    }

    void bind_weights() {
        auto mat = [&](const std::string & name) -> const DevMat * {
            auto it = tensors.find(name);
            return it == tensors.end() ? nullptr : &it->second;
        };
        auto vec = [&](const std::string & name) -> const float * {
            const auto * w = mat(name);
            return w ? reinterpret_cast<const float *>(w->d) : nullptr;
        };
        embedding_table = &file.at("token_embd.weight");
        head = mat("output.weight");
        head_read = vec("hc_head_read.weight");
        output_norm = vec("output_norm.weight");
        layer_weights.resize(cfg.layers + cfg.nextn);
        for (int i = cfg.draft_only ? cfg.layers : 0; i < int(layer_weights.size()); ++i) {
            auto & w = layer_weights[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            auto hyper = [&](const std::string & name) {
                return HyperWeights{vec(p + name + "_read.weight"), vec(p + name + "_write.weight"),
                                    vec(p + name + "_mix.weight")};
            };
            w.attn = hyper("hc_attn");
            w.ffn = hyper("hc_ffn");
            w.attn_gate = mat(p + "attn_gate.weight");
            w.attn_k = mat(p + "attn_k.weight");
            w.attn_output = mat(p + "attn_output.weight");
            w.attn_q = mat(p + "attn_q.weight");
            w.attn_v = mat(p + "attn_v.weight");
            w.ffn_down = mat(p + "ffn_down.weight");
            w.ffn_down_exps = mat(p + "ffn_down_exps.weight");
            w.ffn_down_shexp = mat(p + "ffn_down_shexp.weight");
            w.ffn_gate_inp = mat(p + "ffn_gate_inp.weight");
            w.ffn_latent_down = mat(p + "ffn_latent_down.weight");
            w.ffn_latent_up = mat(p + "ffn_latent_up.weight");
            w.ffn_up = mat(p + "ffn_up.weight");
            w.ffn_up_exps = mat(p + "ffn_up_exps.weight");
            w.ffn_up_shexp = mat(p + "ffn_up_shexp.weight");
            w.indexer_attn_k = mat(p + "indexer.attn_k.weight");
            w.indexer_attn_q_b = mat(p + "indexer.attn_q_b.weight");
            w.indexer_proj = mat(p + "indexer.proj.weight");
            w.nextn_eh_proj = mat(p + "nextn.eh_proj.weight");
            w.ssm_alpha = mat(p + "ssm_alpha.weight");
            w.ssm_beta = mat(p + "ssm_beta.weight");
            w._mix = vec(p + "_mix.weight");
            w._write = vec(p + "_write.weight");
            w.attn_norm = vec(p + "attn_norm.weight");
            w.exp_probs_b_bias = vec(p + "exp_probs_b.bias");
            w.ffn_norm = vec(p + "ffn_norm.weight");
            w.ffn_pre_exp_norm = vec(p + "ffn_pre_exp_norm.weight");
            w.ffn_routed_norm = vec(p + "ffn_routed_norm.weight");
            w.hc_moe_read = vec(p + "hc_moe_read.weight");
            w.indexer_k_norm_bias = vec(p + "indexer.k_norm.bias");
            w.indexer_k_norm = vec(p + "indexer.k_norm.weight");
            w.indexer_q_norm_bias = vec(p + "indexer.q_norm.bias");
            w.indexer_q_norm = vec(p + "indexer.q_norm.weight");
            w.nextn_enorm = vec(p + "nextn.enorm.weight");
            w.nextn_hnorm = vec(p + "nextn.hnorm.weight");
            w.nextn_shared_head_norm = vec(p + "nextn.shared_head_norm.weight");
            w.ssm_a = vec(p + "ssm_a.weight");
            w.ssm_conv1d = vec(p + "ssm_conv1d.weight");
            w.ssm_dt_bias = vec(p + "ssm_dt.bias");
            w.ssm_norm = vec(p + "ssm_norm.weight");
        }
    }

    void mv(const DevMat * weight, const float * x, float * y, bool prepared = false) {
        const auto & w = *weight;
        if (w.quant()) {
            if (!prepared) quantize_q8_1(x, quant, w.L.K, 1, s());
            mv_q8(w, 0, quant, w.L.K / 32, y, w.L.N, 1, s());
        } else {
            mv_f32(w, 0, x, w.L.K, y, w.L.N, 1, s());
        }
    }

    struct Projection { const DevMat * weight; float * out; };

    void project(const float * x, std::initializer_list<Projection> jobs) {
        // Every job sees the same input row. Float jobs can run directly,
        // while quantized jobs share one activation buffer.
        const Projection * packed[6]{};
        int count = 0;
        for (const auto & job : jobs) {
            if (job.weight->quant()) packed[count++] = &job;
            else mv(job.weight, x, job.out);
        }
        if (!count) return;
        const int width = packed[0]->weight->L.K;
        quantize_q8_1(x, quant, width, 1, s());
        for (int i = 0; i < count; ++i) {
            if (!packed[i]) continue;
            const auto & first = *packed[i];
            const auto & layout = first.weight->L;
            int group[4]{i};
            int size = 1;
            for (int j = i + 1; j < count && size < 4; ++j) {
                if (!packed[j]) continue;
                const auto & other = packed[j]->weight->L;
                if (!layout.row && !other.row && layout.type == other.type && layout.K == other.K &&
                    layout.rg_bytes == other.rg_bytes && layout.n_rg == other.n_rg)
                    group[size++] = j;
            }
            if (size == 4) {
                const DevMat * weights[4];
                const void * inputs[4];
                float * outputs[4];
                for (int k = 0; k < 4; ++k) {
                    weights[k] = packed[group[k]]->weight;
                    inputs[k] = quant;
                    outputs[k] = packed[group[k]]->out;
                }
                if (mv_q8_quad(weights, inputs, outputs, s())) {
                    for (int k = 1; k < 4; ++k) packed[group[k]] = nullptr;
                    continue;
                }
            }
            if (size >= 2) {
                const auto & next = *packed[group[1]];
                if (mv_q8_pair(*first.weight, quant, first.out, *next.weight, quant, next.out, s())) {
                    packed[group[1]] = nullptr;
                    continue;
                }
            }
            mv(first.weight, x, first.out, true);
        }
    }

    void read(const float * hc, const float * weight, float * y) {
        weighted_read<<<grid(cfg.width), block, 0, s()>>>(streams, hc, y, cfg.width);
        norm<<<1, block, 0, s()>>>(y, weight, nullptr, cfg.rms_eps, cfg.width);
    }

    void write(const HyperWeights & w, const float * update) {
        weighted_write<<<grid(cfg.width), block, 0, s()>>>(streams, update, w.write, w.mix, cfg.width);
    }

    void recurrent(const LayerWeights & w, LayerMemory & cache) {
        const int h = cfg.gdp_heads, d = cfg.state_width, v = cfg.value_width;
        float * x = work[0], * packed = work[2], * mixed = work[3];
        project(x, {{w.attn_q, packed}, {w.attn_k, packed + d * h}, {w.attn_v, packed + 4 * d * h},
                    {w.ssm_alpha, work[4]}, {w.ssm_beta, work[5]}, {w.attn_gate, work[6]}});
        convolve<<<grid(cfg.conv_channels()), block, 0, s()>>>(
            packed, w.ssm_conv1d, cache.history, mixed, cfg.conv_channels());
        gdp<<<dim3(h, v), d, 0, s()>>>(cache.state, mixed, work[4], work[5], w.ssm_a,
            w.ssm_dt_bias, cfg.decay_min, work[6], work[7], h);
        norm<<<h, block, 0, s()>>>(work[7], nullptr, nullptr, cfg.rms_eps, v);
        combine<true><<<grid(h * v), block, 0, s()>>>(work[7], w.ssm_norm, h * v);
        mv(w.attn_output, work[7], x);
        allreduce(x, cfg.width);
    }

    void attend(const LayerWeights & w, LayerMemory & cache, bool sparse, int limit) {
        float * x = work[0], * q = work[2], * tmp = work[3], * aq = work[4], * aw = work[5];
        const int d = cfg.head_dim, index = cfg.index_dim;
        const int * position = step_params.pos();
        if (sparse)
            project(x, {{w.attn_q, q}, {w.attn_k, tmp}, {w.attn_v, tmp + d}, {w.indexer_attn_k, tmp + 2*d},
                        {w.indexer_proj, aw}});
        else
            project(x, {{w.attn_q, q}, {w.attn_k, tmp}, {w.attn_v, tmp + d}, {w.indexer_attn_k, tmp + 2*d}});
        put_half<<<grid(d), block, 0, s()>>>(tmp, cache.k, d, position);
        put_half<<<grid(d), block, 0, s()>>>(tmp + d, cache.v, d, position);
        norm<<<1, block, 0, s()>>>(tmp + 2*d, w.indexer_k_norm, w.indexer_k_norm_bias, cfg.index_eps, index);
        put_half<<<grid(index), block, 0, s()>>>(tmp + 2*d, cache.idx, index, position);
        if (sparse) {
            norm<<<1, block, 0, s()>>>(x, w.indexer_q_norm, w.indexer_q_norm_bias, cfg.index_eps, cfg.width);
            mv(w.indexer_attn_q_b, x, aq);
            index_scores<<<context, block, 0, s()>>>(aq, aw, cache.idx, device_scores, index, cfg.index_heads, position);
            select_keys<<<1, block, 0, s()>>>(device_scores, device_positions, position, cfg.index_top, 0, 0, index_nonfinite_dev.as<int>());
        }
        launch_nemo_attention(q, cache.k, cache.v, sparse ? device_positions : nullptr, attention_partials, tmp, cfg.heads, d, limit,
                              position, 0, 1, s());
        mv(w.attn_output, tmp, x);
        allreduce(x, cfg.width);
    }

    void ffn(const LayerWeights & w, int layer) {
        float * x = work[0], * tmp = work[2];
        if (const int dense = cfg.dense_ff[layer]) {
            mv(w.ffn_up, x, tmp);
            relu_square<<<grid(dense), block, 0, s()>>>(tmp, dense);
            mv(w.ffn_down, tmp, x);
            allreduce(x, cfg.width);
            return;
        }
        const int h = cfg.expert_ff[layer], l = cfg.latent, top = cfg.active_experts;
        float * shortcut = work[1], * gate = work[3], * latent = work[4], * routed = work[5];
        project(shortcut, {{w.ffn_gate_inp, gate}, {w.ffn_latent_down, latent}});
        route<<<1, block, 0, s()>>>(gate, w.exp_probs_b_bias, cfg.experts, top,
            cfg.norm_experts, cfg.bias_on_logits, cfg.expert_scale, route_ids, route_weights);
        quantize_q8_1(latent, quant, l, 1, s());
        const auto & up = *w.ffn_up_exps;
        const auto & down = *w.ffn_down_exps;
        if (!mv_q8_ids(up, route_ids, top, quant, 0, expert_up, h, s()))
            throw std::runtime_error("NemoChonk expert up matvec rejected its layout");
        relu_square<<<dim3(grid(h), top), block, 0, s()>>>(expert_up, h);
        quantize_q8_1(expert_up, quant, h, top, s());
        if (!mv_q8_ids(down, route_ids, top, quant, h / 32, expert_down, l, s()))
            throw std::runtime_error("NemoChonk expert down matvec rejected its layout");
        expert_sum<<<grid(l), block, 0, s()>>>(expert_down, route_weights, latent, l, top);
        allreduce(latent, l);
        norm<<<1, block, 0, s()>>>(latent, w.ffn_routed_norm, nullptr, cfg.rms_eps, l);
        mv(w.ffn_latent_up, latent, routed);
        mv(w.ffn_up_shexp, x, tmp);
        relu_square<<<grid(h), block, 0, s()>>>(tmp, h);
        mv(w.ffn_down_shexp, tmp, x);
        allreduce(x, cfg.width);
        combine<false><<<grid(cfg.width), block, 0, s()>>>(x, routed, cfg.width);
    }

    void embedding_row(int32_t id, float * dst) {
        const auto & emb = *embedding_table;
        const auto * row = file.data(emb) + size_t(id) * emb.row_bytes();
        if (emb.type == GGML_TYPE_F32) std::memcpy(dst, row, cfg.width * sizeof(float));
        else ggml_get_type_traits(emb.type)->to_float(row, dst, cfg.width);
    }

    void embedding(int32_t id) {
        if (device_embedding.p) {
            mtp_embedding<<<grid(cfg.width), block, 0, s()>>>(
                device_embedding.as<uint8_t>() + size_t(id) * embedding_table->row_bytes(),
                work[0], cfg.width, embedding_table->type == GGML_TYPE_Q8_0);
            return;
        }
        embedding_row(id, pinned_tokens.data);
        G9_CK(hipMemcpyAsync(work[0], pinned_tokens.data, cfg.width * sizeof(float), hipMemcpyHostToDevice, s()));
    }

    bool start_batch() {
        if (batch) return true;
        constexpr size_t gemm_reserve = 512ull << 20;
        size_t free_min = device_free_bytes();
        if (peer) {
            size_t peer_free = 0;
            worker->post([&] { peer_free = device_free_bytes(); });
            if (auto e = worker->wait()) std::rethrow_exception(e);
            G9_CK(hipSetDevice(dev));
            free_min = std::min(free_min, peer_free);
        }
        // a card with little left reads in smaller pieces rather than a token at a time
        while (batch_size > small_chunk && free_min <= batch_bytes(cfg, context, bool(draft), batch_size) + gemm_reserve)
            batch_size = std::max(small_chunk, batch_size / 2);
        const size_t bytes = batch_bytes(cfg, context, bool(draft), batch_size);
        if (free_min <= bytes + gemm_reserve) return false;
        const int chosen = batch_size;
        run_both([chosen](Impl & m) { m.start_batch_local(chosen); });
        return true;
    }

    void start_batch_local(int chosen) {
        batch_size = chosen;
        const size_t e = cfg.width, top = cfg.active_experts, max_rows = batch_rows(cfg, batch_size);
        const size_t partials_per_row = size_t(cfg.heads) * ((cfg.index_top + attention_tile - 1) / attention_tile) *
                                        (cfg.head_dim + 2);
        const size_t bytes = batch_bytes(cfg, context, bool(draft), batch_size);
        batch = std::make_unique<Batch>(s());
        batch->arena.alloc(bytes);
        batch->tokens.alloc(batch_size * e);
        batch->counts.alloc(3);
        float * next = batch->arena.as<float>();
        auto take = [&next](size_t count) { auto * buf = next; next += count; return buf; };
        const auto widths = batch_widths(cfg);
        for (int i = 0; i < 10; ++i) batch->work[i] = take(batch_size*widths[i]);
        batch->streams = take(batch_size * 3 * e);
        batch->route_weights = take(batch_size * top);
        batch->grouped = take(small_chunk * top * cfg.latent);   // floats by expert, or a larger chunk's packed latents
        batch->up = take(max_rows * cfg.max_ff());
        batch->down = take(max_rows * cfg.latent);
        batch->ids = reinterpret_cast<int *>(take(batch_size * top));
        batch->inverse = reinterpret_cast<int *>(take(batch_size * top));
        batch->counts_dev = reinterpret_cast<int *>(take(cfg.experts));
        batch->offsets = reinterpret_cast<int *>(take(cfg.experts));
        batch->tail_offsets = reinterpret_cast<int *>(take(cfg.experts));
        batch->tail_ids = reinterpret_cast<int *>(take(batch_size * top));
        if (reinterpret_cast<uintptr_t>(next) % alignof(int2)) take(1);
        batch->src = reinterpret_cast<int *>(take(max_rows));
        batch->up_tiles = reinterpret_cast<int2 *>(take(2 * max_rows));
        batch->down_tiles = reinterpret_cast<int2 *>(take(2 * max_rows));
        batch->scores = take(sparse_rows * size_t(context));
        batch->partials = take(sparse_rows * partials_per_row);
        batch->positions = reinterpret_cast<int *>(take(sparse_rows * cfg.index_top));
        if (draft) { batch->hidden = take((batch_size + 1) * e); batch->draft_tokens.alloc(batch_size * e); }
        batch->quant = next;
        batch->sizes.alloc(3 * sizeof(int));
        fprintf(stderr, "NemoChonk%s prompt workspace: %zu B, chunk=%d\n",
                n_cards == 2 ? (rank ? " [card 1]" : " [card 0]") : "",
                bytes + 3 * sizeof(int), batch_size);
    }

    void batch_mv(const DevMat * w, const float * x, float * y, int nt) {
        batch->gemm.run(*w, x, w->L.K, y, w->L.N, nt);
    }

    void batch_project(const float * x, std::initializer_list<Projection> jobs, int nt) {
        const DevMat * weights[4]{};
        float * outputs[4]{};
        int n = 0;
        for (const auto & job : jobs) {
            weights[n] = job.weight;
            outputs[n++] = job.out;
        }
        batch->gemm.run_multi(weights, n, x, weights[0]->L.K, outputs, nt);
    }

    void batch_recurrent(const LayerWeights & w, LayerMemory & cache, int nt) {
        auto & b = *batch;
        const int h = cfg.gdp_heads, d = cfg.state_width, v = cfg.value_width;
        auto * x = b.work[0];
        batch_project(x, {{w.attn_q, b.work[2]}, {w.attn_k, b.work[3]}, {w.attn_v, b.work[4]}}, nt);
        batch_project(x, {{w.ssm_alpha, b.work[5]}, {w.ssm_beta, b.work[6]}, {w.attn_gate, b.work[7]}}, nt);
        convolve_rows<<<grid(cfg.conv_channels()), block, 0, s()>>>(
            b.work[2], b.work[3], b.work[4], d*h, 3*d*h, 3*v*h,
            w.ssm_conv1d, cache.history, b.work[8], nt);
        if (batch_size > small_chunk) {
            gdp_unit<<<dim3((1 + cfg.gdp_steps) * h, nt), 64, 0, s()>>>(b.work[8], h);
            gdp_rows<<<h, 64, 0, s()>>>(cache.state, b.work[8], b.work[5], b.work[6], w.ssm_a,
                                        w.ssm_dt_bias, cfg.decay_min, b.work[7], b.work[9], h, nt);
        } else
        gdp<<<dim3(h, v), d, 0, s()>>>(cache.state, b.work[8], b.work[5], b.work[6], w.ssm_a,
                                      w.ssm_dt_bias, cfg.decay_min, b.work[7], b.work[9], h, nt);
        norm<<<h*nt, block, 0, s()>>>(b.work[9], nullptr, nullptr, cfg.rms_eps, v);
        combine<true><<<dim3(grid(h*v), nt), block, 0, s()>>>(b.work[9], w.ssm_norm, h*v);
        batch_mv(w.attn_output, b.work[9], x, nt);
        allreduce(x, size_t(nt) * cfg.width);
    }

    void batch_attend(const LayerWeights & w, LayerMemory & cache, int nt) {
        auto & b = *batch;
        const int d = cfg.head_dim, index = cfg.index_dim;
        auto * x = b.work[0];
        batch_project(x, {{w.attn_q, b.work[2]}, {w.attn_k, b.work[3]}, {w.attn_v, b.work[4]},
                          {w.indexer_attn_k, b.work[5]}}, nt);
        norm<<<nt, block, 0, s()>>>(b.work[5], w.indexer_k_norm, w.indexer_k_norm_bias, cfg.index_eps, index);
        put_half<<<grid(nt*d), block, 0, s()>>>(b.work[3], cache.k + size_t(pos)*d, nt*d);
        put_half<<<grid(nt*d), block, 0, s()>>>(b.work[4], cache.v + size_t(pos)*d, nt*d);
        put_half<<<grid(nt*index), block, 0, s()>>>(b.work[5], cache.idx + size_t(pos)*index, nt*index);
        const int dense = std::clamp(cfg.index_top - pos, 0, nt);
        if (dense) b.gemm.attn(b.work[2], cache.k, cache.v, nullptr, b.work[6], dense, pos,
                               cfg.heads, 1, d, 1.0f / std::sqrt(float(d)));
        if (dense < nt) {
            batch_mv(w.indexer_proj, x, b.work[7], nt);
            norm<<<nt, block, 0, s()>>>(x, w.indexer_q_norm, w.indexer_q_norm_bias, cfg.index_eps, cfg.width);
            batch_mv(w.indexer_attn_q_b, x, b.work[8], nt);
            for (int row = dense; row < nt; row += sparse_rows) {
                const int sparse = std::min(sparse_rows, nt - row), base = pos + row, count = base + sparse;
                const float * iq = b.work[8] + row*index*cfg.index_heads, * iw = b.work[7] + row*cfg.index_heads;
                static const bool by_gemm = !getenv("G9_NEMO_SCORES") || atoi(getenv("G9_NEMO_SCORES")) != 0;
                if (by_gemm && batch_size > small_chunk)   // one matrix product; the queries are rounded to fp16
                    b.gemm.index_scores(iq, iw, cache.idx, b.scores, sparse, count, base, cfg.index_heads, index);
                else if (index == 128)
                    index_scores_wave<2><<<dim3(count, sparse), 64, 0, s()>>>(iq, iw, cache.idx, b.scores, cfg.index_heads, base, count);
                else if (index == 256)
                    index_scores_wave<4><<<dim3(count, sparse), 64, 0, s()>>>(iq, iw, cache.idx, b.scores, cfg.index_heads, base, count);
                else
                index_scores<<<dim3(count, sparse), block, 0, s()>>>(b.work[8] + row*index*cfg.index_heads,
                    b.work[7] + row*cfg.index_heads, cache.idx, b.scores, index, cfg.index_heads, nullptr, base, count);
                select_keys<<<sparse, block, 0, s()>>>(b.scores, b.positions, nullptr, cfg.index_top, base, count, index_nonfinite_dev.as<int>());
                launch_nemo_attention(b.work[2] + row*d*cfg.heads, cache.k, cache.v, b.positions, b.partials, b.work[6] + row*d*cfg.heads,
                                      cfg.heads, d, cfg.index_top, nullptr, base, sparse, s());
            }
        }
        batch_mv(w.attn_output, b.work[6], x, nt);
        allreduce(x, size_t(nt) * cfg.width);
    }

    void batch_ffn(const LayerWeights & w, int layer, int nt) {
        auto & b = *batch;
        auto * x = b.work[0], * tmp = b.work[2];
        if (const int dense = cfg.dense_ff[layer]) {
            batch_mv(w.ffn_up, x, tmp, nt);
            relu_square<<<dim3(grid(dense), nt), block, 0, s()>>>(tmp, dense);
            batch_mv(w.ffn_down, tmp, x, nt);
            allreduce(x, size_t(nt) * cfg.width);
            return;
        }
        const int h = cfg.expert_ff[layer], l = cfg.latent, top = cfg.active_experts, items = nt*top;
        auto * latent = b.work[4];
        batch_project(b.work[1], {{w.ffn_gate_inp, b.work[3]}, {w.ffn_latent_down, latent}}, nt);
        route<<<nt, block, 0, s()>>>(b.work[3], w.exp_probs_b_bias, cfg.experts, top,
            cfg.norm_experts, cfg.bias_on_logits, cfg.expert_scale, b.ids, b.route_weights);
        const auto up_items = expert_items(*w.ffn_up_exps, true), down_items = expert_items(*w.ffn_down_exps, true);
        if (nt > small_chunk && up_items.width && down_items.width && (up_items.mmq || down_items.mmq)) {
            group_rows(b.ids, items, top, cfg.experts, up_items, down_items, b.inverse, b.src, reinterpret_cast<int *>(b.up_tiles),
                       reinterpret_cast<int *>(b.down_tiles), b.sizes.as<int>(), s());
            G9_CK(hipMemcpyAsync(b.counts.data, b.sizes.p, b.sizes.n, hipMemcpyDeviceToHost, s()));
            G9_CK(hipStreamSynchronize(s()));
            const int rows = b.counts.data[0], nu = b.counts.data[1], nd = b.counts.data[2];
            if (rows < items || size_t(rows) > batch_rows(cfg, nt) || nu < 1 || nd < 1)
                throw std::logic_error("invalid NemoChonk expert groups");
            quantize_q8_1(latent, b.grouped, l, nt, s());
            gather_rows(b.src, b.grouped, b.quant, l/32*9, rows, s());
            bool ran = run_expert_items(*w.ffn_up_exps, up_items, reinterpret_cast<const int *>(b.up_tiles), nu, b.quant, l/32, b.up, h, s());
            relu_square<<<dim3(grid(h), rows), block, 0, s()>>>(b.up, h);
            quantize_q8_1(b.up, b.quant, h, rows, s());
            ran &= run_expert_items(*w.ffn_down_exps, down_items, reinterpret_cast<const int *>(b.down_tiles), nd, b.quant, h/32, b.down, l, s());
            if (!ran) throw std::runtime_error("NemoChonk batched expert layout refused");
            finish_ffn(w, h, nt);
            return;
        }
        const int up_tile = mv_q8_items_nt(*w.ffn_up_exps), down_tile = mv_q8_items_nt(*w.ffn_down_exps);
        if (!up_tile || !down_tile || up_tile > 8 || down_tile > 8)
            throw std::runtime_error("NemoChonk batched experts require supported v4 items");
        count_experts<<<grid(cfg.experts), block, 0, s()>>>(b.ids, items, cfg.experts, b.counts_dev);
        expert_tiles<<<1,1,0,s()>>>(b.counts_dev, cfg.experts, up_tile, down_tile, b.offsets,
                                     b.tail_offsets, b.up_tiles, b.down_tiles, b.sizes.as<int>());
        G9_CK(hipMemcpyAsync(b.counts.data, b.sizes.p, b.sizes.n, hipMemcpyDeviceToHost, s()));
        G9_CK(hipStreamSynchronize(s()));
        const int * sizes = b.counts.data;
        const int full = sizes[0], tail = items - full;
        if (full < 0 || tail < 0) throw std::logic_error("invalid NemoChonk expert tile count");
        group_experts<<<items, block, 0, s()>>>(latent, b.ids, b.counts_dev, b.offsets, b.tail_offsets,
            b.inverse, b.tail_ids, b.grouped, l, top, std::max(up_tile, down_tile), full);
        auto experts = [&](const DevMat & w, const int2 * tiles, int count, int k, int n, float * out) {
            const bool groups_ok = !count || mv_q8_items(w, reinterpret_cast<const int *>(tiles), count,
                                                       b.quant, k/32, out, n, s());
            const auto * tail_input = static_cast<const uint8_t *>(b.quant) + size_t(full)*q8_bytes(k);
            const bool tails_ok = !tail || mv_q8_ids(w, b.tail_ids, tail, tail_input, k/32, out + full*n, n, s());
            if (!groups_ok || !tails_ok) throw std::runtime_error("NemoChonk batched expert layout refused");
        };
        quantize_q8_1(b.grouped, b.quant, l, items, s());
        experts(*w.ffn_up_exps, b.up_tiles, sizes[1], l, h, b.up);
        relu_square<<<dim3(grid(h), items), block, 0, s()>>>(b.up, h);
        quantize_q8_1(b.up, b.quant, h, items, s());
        experts(*w.ffn_down_exps, b.down_tiles, sizes[2], h, l, b.down);
        finish_ffn(w, h, nt);
    }

    // the experts' rows back to their tokens, and the shared expert
    void finish_ffn(const LayerWeights & w, int h, int nt) {
        auto & b = *batch;
        const int l = cfg.latent, top = cfg.active_experts;
        auto * x = b.work[0], * tmp = b.work[2], * latent = b.work[4], * routed = b.work[5];
        ungroup_experts<<<dim3(grid(l), nt), block, 0, s()>>>(b.down, b.inverse, b.route_weights, latent, l, top);
        allreduce(latent, size_t(nt) * l);
        norm<<<nt, block, 0, s()>>>(latent, w.ffn_routed_norm, nullptr, cfg.rms_eps, l);
        batch_mv(w.ffn_latent_up, latent, routed, nt);
        batch_mv(w.ffn_up_shexp, x, tmp, nt);
        relu_square<<<dim3(grid(h), nt), block, 0, s()>>>(tmp, h);
        batch_mv(w.ffn_down_shexp, tmp, x, nt);
        allreduce(x, size_t(nt) * cfg.width);
        combine<false><<<dim3(grid(cfg.width), nt), block, 0, s()>>>(x, routed, cfg.width);
    }

    void forward_chunk(const int32_t * ids, int nt, bool score_last) {
        run_both([&](Impl & m) { m.forward_chunk_local(ids, nt, score_last); });
        if (peer && score_last)
            std::memcpy(logits.data() + cfg.vocab, peer->rank_logits.data(), size_t(cfg.vocab) * sizeof(float));
    }

    void forward_chunk_local(const int32_t * ids, int nt, bool score_last) {
        auto & b = *batch;
        const int e = cfg.width;
        const bool check_index = pos + nt > cfg.index_top;
        if (check_index) G9_CK(hipMemsetAsync(index_nonfinite_dev.p, 0, sizeof(int), s()));
        for (int t = 0; t < nt; ++t) embedding_row(ids[t], b.tokens.data + t*e);
        auto * x = b.work[0];
        G9_CK(hipMemcpyAsync(x, b.tokens.data, size_t(nt)*e*sizeof(float), hipMemcpyHostToDevice, s()));
        b.gemm.begin();
        replicate<<<dim3(grid(e), nt), block, 0, s()>>>(x, b.streams, e);
        auto read_rows = [&](const float * hc, const float * weight, float * y) {
            weighted_read<<<dim3(grid(e), nt), block, 0, s()>>>(b.streams, hc, y, e);
            norm<<<nt, block, 0, s()>>>(y, weight, nullptr, cfg.rms_eps, e);
        };
        auto write_rows = [&](const HyperWeights & w) {
            weighted_write<<<dim3(grid(e), nt), block, 0, s()>>>(b.streams, x, w.write, w.mix, e);
        };
        for (int i = 0; i < cfg.layers; ++i) {
            const auto & w = layer_weights[i];
            read_rows(w.attn.read, w.attn_norm, x);
            if (cfg.expert_ff[i]) read_rows(w.hc_moe_read, w.ffn_pre_exp_norm, b.work[1]);
            if (cfg.kv_heads[i]) batch_attend(w, layers[i], nt);
            else batch_recurrent(w, layers[i], nt);
            write_rows(w.attn);
            if (cfg.dense_ff[i] || cfg.expert_ff[i]) {
                read_rows(w.ffn.read, w.ffn_norm, x);
                batch_ffn(w, i, nt);
                write_rows(w.ffn);
            }
        }
        if (draft) {   // every row's output: the head pairs each with the token after it
            G9_CK(hipMemcpyAsync(b.hidden, work[0], e*sizeof(float), hipMemcpyDeviceToDevice, s()));
            read_rows(head_read, output_norm, b.hidden + e);
            G9_CK(hipMemcpyAsync(work[0], b.hidden + size_t(nt)*e, e*sizeof(float), hipMemcpyDeviceToDevice, s()));
            const int first = pos == 0;   // the first token of all has none before it
            if (nt > first) draft->ingest(ids + first, nt - first, b.hidden + size_t(first)*e, b, s());
        } else if (score_last) {
            weighted_read<<<grid(e), block, 0, s()>>>(b.streams + (nt-1)*3*e, head_read, work[0], e);
            norm<<<1, block, 0, s()>>>(work[0], output_norm, nullptr, cfg.rms_eps, e);
        }
        if (score_last) {
            mv(head, work[0], output);
            float * dst = rank == 0 ? logits.data() : rank_logits.data();
            G9_CK(hipMemcpyAsync(dst, output, size_t(cfg.vocab)*sizeof(float), hipMemcpyDeviceToHost, s()));
        }
        if (check_index)
            G9_CK(hipMemcpyAsync(index_nonfinite_host.data, index_nonfinite_dev.p, sizeof(int), hipMemcpyDeviceToHost, s()));
        G9_CK(hipGetLastError());
        G9_CK(hipStreamSynchronize(s()));
        if (check_index && *index_nonfinite_host.data)
            throw std::runtime_error("NemoChonk indexer produced a non-finite score");
        pos += nt;
    }

    // Pair the previous normalized trunk output with the next committed token.
    // During prompt ingestion only the draft attention cache is needed.
    int32_t predict(int32_t id, const float * hidden, bool score) {
        const int e = cfg.width;
        const auto & w = layer_weights.back();
        embedding(id);
        float * x = work[0], * residual = streams;
        auto copy = [&](float * dst, const float * src) {
            G9_CK(hipMemcpyAsync(dst, src, e * sizeof(float), hipMemcpyDeviceToDevice, s()));
        };
        auto rms = [&](float * v, const float * weight) {
            norm<<<1, block, 0, s()>>>(v, weight, nullptr, cfg.rms_eps, e);
        };
        copy(x + e, hidden);
        const bool sparse = pos >= cfg.index_top;
        if (sparse) G9_CK(hipMemsetAsync(index_nonfinite_dev.p, 0, sizeof(int), s()));
        step_params.set(s(), 0, id, pos);
        const int limit = std::min(cfg.index_top, pos < 32 ? 32 : pos < 128 ? 128 : pos < 512 ? 512 : cfg.index_top);
        // Dynamic hidden input was copied above. Only fixed device addresses are captured.
        auto run = [&] {
            rms(x, w.nextn_enorm);
            rms(x + e, w.nextn_hnorm);
            mv(w.nextn_eh_proj, x, residual);
            copy(x, residual);
            rms(x, w.attn_norm);
            attend(w, layers.back(), sparse, limit);
            if (score) {
                copy(work[1], residual);
                combine<false><<<grid(e), block, 0, s()>>>(residual, x, e);
                copy(x, residual);
                rms(x, w.ffn_norm);
                if (w.ffn_pre_exp_norm) rms(work[1], w.ffn_pre_exp_norm);
                else copy(work[1], x);
                ffn(w, cfg.layers);
                combine<false><<<grid(e), block, 0, s()>>>(x, residual, e);
                rms(x, w.nextn_shared_head_norm);
                mv(head, x, output);
                if (n_cards == 2)
                    mtp_argmax_val<<<1, block, 0, s()>>>(output, cfg.vocab, rank * cfg.vocab,
                                                         reinterpret_cast<NemoArgmax *>(work[1]));
                else
                    mtp_argmax<<<1, block, 0, s()>>>(output, cfg.vocab, route_ids);
            }
        };
        if (DGraphs::enabled())
            graphs.launch(DGraphs::key(1, (limit << 2) | (int(sparse) << 1) | int(score)), s(), run);
        else run();
        if (score) {
            if (n_cards == 2)
                G9_CK(hipMemcpyAsync(winners_pair.data, work[1], sizeof(NemoArgmax), hipMemcpyDeviceToHost, s()));
            else
                G9_CK(hipMemcpyAsync(winners.data, route_ids, sizeof(int), hipMemcpyDeviceToHost, s()));
        }
        if (sparse)
            G9_CK(hipMemcpyAsync(index_nonfinite_host.data, index_nonfinite_dev.p, sizeof(int), hipMemcpyDeviceToHost, s()));
        G9_CK(hipGetLastError());
        G9_CK(hipStreamSynchronize(s()));
        if (sparse && *index_nonfinite_host.data)
            throw std::runtime_error("NemoChonk indexer produced a non-finite score");
        ++pos;
        if (score && n_cards == 1) {
            if (winners.data[0] < 0) throw std::runtime_error("NemoChonk draft produced non-finite logits");
            return winners.data[0];
        }
        return -1;
    }

    void step(int32_t id, bool want_logits) {
        run_both([&](Impl & m) { m.step_local(id, want_logits); });
        if (peer && want_logits)
            std::memcpy(logits.data() + cfg.vocab, peer->rank_logits.data(), size_t(cfg.vocab) * sizeof(float));
    }

    void step_local(int32_t id, bool want_logits) {
        const int e = cfg.width;
        if (draft && pos) draft->predict(id, work[0], false);
        embedding(id);
        const bool sparse = pos >= cfg.index_top;
        if (sparse) G9_CK(hipMemsetAsync(index_nonfinite_dev.p, 0, sizeof(int), s()));
        step_params.set(s(), 0, id, pos);
        const int limit = std::min(cfg.index_top, pos < 32 ? 32 : pos < 128 ? 128 : pos < 512 ? 512 : cfg.index_top);
        auto run = [&] {
            replicate<<<grid(e), block, 0, s()>>>(work[0], streams, e);
            for (int i = 0; i < cfg.layers; ++i) {
                const auto & w = layer_weights[i];
                read(w.attn.read, w.attn_norm, work[0]);
                if (cfg.expert_ff[i]) read(w.hc_moe_read, w.ffn_pre_exp_norm, work[1]);
                if (cfg.kv_heads[i]) attend(w, layers[i], sparse, limit);
                else recurrent(w, layers[i]);
                write(w.attn, work[0]);
                if (cfg.dense_ff[i] || cfg.expert_ff[i]) {
                    read(w.ffn.read, w.ffn_norm, work[0]);
                    ffn(w, i);
                    write(w.ffn, work[0]);
                }
            }
            if (want_logits || draft) read(head_read, output_norm, work[0]);
            if (want_logits) mv(head, work[0], output);
        };
        if (want_logits && DGraphs::enabled())
            graphs.launch(DGraphs::key(1, (limit << 2) | (int(sparse) << 1) | int(bool(draft))), s(), run);
        else run();
        if (want_logits) {
            float * dst = rank == 0 ? logits.data() : rank_logits.data();
            G9_CK(hipMemcpyAsync(dst, output, size_t(cfg.vocab) * sizeof(float), hipMemcpyDeviceToHost, s()));
        }
        if (sparse) {
            G9_CK(hipMemcpyAsync(index_nonfinite_host.data, index_nonfinite_dev.p, sizeof(int), hipMemcpyDeviceToHost, s()));
        }
        G9_CK(hipGetLastError());
        G9_CK(hipStreamSynchronize(s()));
        if (sparse && *index_nonfinite_host.data)
            throw std::runtime_error("NemoChonk indexer produced a non-finite score");
        ++pos;
    }
};

#include "nemochonk_mtp.hip"

NemoChonk::NemoChonk(const GGUFFile & file, int context, const std::string & draft)
    : impl_(std::make_unique<Impl>(file, context)) { impl_->attach(draft); }
NemoChonk::~NemoChonk() = default;
void NemoChonk::save_prompt() { impl_->save_prompt(); }
const std::vector<float> & NemoChonk::restore_prompt() { return impl_->restore_prompt(); }
void NemoChonk::reset() { impl_->reset(); }
const std::vector<float> & NemoChonk::prefill(const std::vector<int32_t> & tokens) { return impl_->prefill(tokens); }
const std::vector<float> & NemoChonk::forward_tokens(const int32_t * ids, size_t n, float * all_logits) {
    return impl_->forward_tokens(ids, n, all_logits);
}
const std::vector<float> & NemoChonk::decode(int32_t token) { return impl_->decode(token); }
const std::vector<float> & NemoChonk::read(const int32_t * ids, int n, bool logits) { return impl_->read(ids, n, logits); }
void NemoChonk::resume(int n) { impl_->resume(n); }
int NemoChonk::n_past() const { return impl_->n_past(); }
std::vector<StateRegion> NemoChonk::state_regions() const { return impl_->state_regions(); }
hipStream_t NemoChonk::stream() const { return impl_->stream_handle(); }
int32_t NemoChonk::verify(int32_t committed, NemoMtpStats & stats, int32_t top[2]) { return impl_->verify(committed, stats, top); }
void NemoChonk::settle(bool kept, NemoMtpStats & stats) { impl_->settle(kept, stats); }
void NemoChonk::pair_logits(int row, float * dst) { impl_->pair_logits(row, dst); }

int NemoChonk::chunk() {
    static const int n = getenv("G9_NEMO_UB") ? std::clamp(atoi(getenv("G9_NEMO_UB")) / 64 * 64, 64, 1024) : 512;
    return n;
}

size_t NemoChonk::Impl::batch_bytes(const NemoChonkConfig & cfg, int context, bool with_draft, int batch_size) {
    const size_t e = cfg.width, top = cfg.active_experts;
    size_t n = 0;
    for (const size_t w : batch_widths(cfg)) n += w;
    // Full expert tiles and the individual tail rows share a compact arena.
    const size_t max_rows = batch_rows(cfg, batch_size);
    const size_t partials_per_row = size_t(cfg.heads) * ((cfg.index_top + attention_tile - 1) / attention_tile) *
                                    (cfg.head_dim + 2);
    const size_t floats = (with_draft ? (batch_size + 1) * e : 0) + batch_size * (n + 3 * e + top) + sparse_rows * (context + partials_per_row) +
                          small_chunk * top * cfg.latent + max_rows * (cfg.latent + cfg.max_ff());
    const size_t integers = 3 * batch_size * top + 3 * cfg.experts + 1 + 5 * max_rows + sparse_rows * cfg.index_top;
    const size_t qbytes = max_rows * q8_bytes((std::max(cfg.latent, cfg.max_ff()) + 31) / 32 * 32);
    const size_t bytes = floats * sizeof(float) + integers * sizeof(int) + qbytes;
    return bytes;
}

FitPlan NemoChonk::fit_split(const GGUFFile & file, const NemoChonkConfig & full, const std::string & draft,
                             int n_cards, bool card) {
    const NemoChonkConfig cfg = n_cards == 2 ? split_nemochonk_config(full) : full;
    const auto trunk = fit_nemochonk(file, full, n_cards);
    FitPlan p;
    p.weights = trunk.weights;
    p.per_token = trunk.cache_per_token + Impl::sparse_rows * sizeof(float);   // and the index scores of a run of queries
    p.per_slot = trunk.state;
    // the smallest piece: start_batch takes larger ones only from memory the context leaves
    p.fixed = trunk.scratch + Impl::batch_bytes(cfg, 0, !draft.empty(), Impl::small_chunk) + (size_t(512) << 20) + NemoChonkFit::reserve;   // 512 MB: the GEMM's
    if (!draft.empty()) {
        GGUFFile side;
        side.open(draft);
        const auto c = load_nemochonk_config(side);
        const auto head = fit_nemochonk(side, c, n_cards);
        const size_t n = cfg.scratch_width(), top = cfg.active_experts;
        p.weights += head.weights;
        p.per_token += head.cache_per_token;
        // the head's buffers and the pair pass (prepare_pair); its reserve is the one above
        p.fixed += head.state + head.scratch + trunk.state + 2 * sizeof(float) * (10*n + cfg.streams*cfg.width + cfg.vocab +
                   top*(cfg.max_ff() + cfg.latent + 2)) + 2*top*q8_bytes((n+31)/32*32);
    }
    if (card) {
        if (n_cards == 2) {
            int nd = 0, a = 0, b = 1, prev = 0;
            G9_CK(hipGetDeviceCount(&nd));
            G9_CK(hipGetDevice(&prev));
            if (!parse_nemochonk_rsplit(getenv("G9_RSPLIT"), nd, a, b))
                throw std::runtime_error("NemoChonk two-card fit requires G9_RSPLIT=a,b");
            G9_CK(hipSetDevice(a));
            const size_t fa = device_free_bytes(), ta = device_total_bytes();
            G9_CK(hipSetDevice(b));
            const size_t fb = device_free_bytes(), tb = device_total_bytes();
            G9_CK(hipSetDevice(prev));
            fprintf(stderr, "fit: NemoChonk G9_RSPLIT=%d,%d: card %d free %zu / %zu, card %d free %zu / %zu\n",
                    a, b, a, fa, ta, b, fb, tb);
            if (fa <= fb) { p.free = fa; p.total = ta; }
            else          { p.free = fb; p.total = tb; }
        } else {
            p.free = device_free_bytes();
            p.total = device_total_bytes();
        }
    }
    return p;
}

FitPlan NemoChonk::fit(const GGUFFile & file, const NemoChonkConfig & cfg, const std::string & draft, bool card) {
    const char * rs = getenv("G9_RSPLIT");
    const int n_cards = (rs && *rs && std::strcmp(rs, "0") != 0) ? 2 : 1;
    return fit_split(file, cfg, draft, n_cards, card);
}

std::string NemoChonk::find_draft(const std::string & model, const NemoChonkConfig & cfg, const std::string & arg) {
    if (arg == "none") return "";
    if (!arg.empty()) return arg;   // attach() checks it
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::path(model).parent_path();
    if (dir.empty()) dir = ".";
    std::vector<std::string> ok;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().string();
        if (n.rfind("mtp-", 0) != 0 || e.path().extension() != ".gguf" || !e.is_regular_file(ec)) continue;
        try {
            GGUFFile f;
            f.open(e.path().string());
            if (f.arch() != "nemochonk") continue;
            const auto c = load_nemochonk_config(f);
            if (c.draft_only && c.layers == cfg.layers && c.width == cfg.width && c.vocab == cfg.vocab) ok.push_back(e.path().string());
        } catch (const std::exception & x) { fprintf(stderr, "NemoChonk: skipped %s: %s\n", n.c_str(), x.what()); }
    }
    if (ok.size() > 1) { fprintf(stderr, "NemoChonk: several MTP heads fit the model: none loaded, pass --mtp-file\n"); return ""; }
    return ok.empty() ? "" : ok[0];
}

namespace {

DevBuf upload_f32(const std::vector<float> & values) {
    DevBuf b(values.size() * sizeof(float));
    G9_CK(hipMemcpy(b.p, values.data(), b.n, hipMemcpyHostToDevice));
    return b;
}

std::vector<float> fetch_f32(const DevBuf & b) {
    std::vector<float> result(b.n / sizeof(float));
    G9_CK(hipMemcpy(result.data(), b.p, b.n, hipMemcpyDeviceToHost));
    return result;
}

double compare(const char * stage, const std::vector<float> & gpu, const std::vector<double> & cpu) {
    double worst = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        const double err = std::abs(gpu.at(i) - cpu[i]);
        if (!std::isfinite(err) || err > 2e-6 + 2e-5 * std::abs(cpu[i]))
            throw std::runtime_error(std::string(stage) + " differs at index " + std::to_string(i));
        worst = std::max(worst, err);
    }
    printf("PASS %s %zu elements max_abs=%.9g\n", stage, cpu.size(), worst);
    return worst;
}

void test_recurrent() {
    constexpr int d = 128, v = 64, h = 2, channels = h * (4 * d + 3 * v);
    std::vector<float> input(channels), kernel(4 * channels), gate(h * v);
    std::vector<float> alpha{0.4f, -0.3f}, rate{-0.8f, -0.7f}, dt{0.06f, 0.12f};
    std::vector<float> beta{-0.5f, 0.2f, -0.8f, 0.4f, 0.7f, -0.15f};
    for (int i = 0; i < 4 * channels; ++i) kernel[i] = float(std::cos(i * 0.13) * 0.30);
    for (int i = 0; i < h * v; ++i) gate[i] = float(std::cos(i * 0.57));
    auto wk = upload_f32(kernel), ga = upload_f32(gate), al = upload_f32(alpha);
    auto be = upload_f32(beta), ra = upload_f32(rate), bias = upload_f32(dt);
    DevBuf in(channels * 4), mixed(channels * 4), history(3 * channels * 4), state(h * v * d * 4), out(h * v * 4);
    G9_CK(hipMemset(history.p, 0, history.n));
    G9_CK(hipMemset(state.p, 0, state.n));
    std::vector<double> history_ref(3 * channels), mixed_ref(channels), state_ref(h * v * d), out_ref(h * v);
    auto sigmoid_ref = [](double x) { return 1 / (1 + std::exp(-x)); };
    for (int t = 0; t < 5; ++t) {
        for (int i = 0; i < channels; ++i) {
            input[i] = float(std::sin(0.43 * t + i * 0.31) * 0.8);
            double w = double(input[i]) * kernel[4 * i + 3];
            for (int j = 0; j < 3; ++j) w += history_ref[j * channels + i] * kernel[4 * i + j];
            mixed_ref[i] = w * sigmoid_ref(w);
            history_ref[i] = history_ref[channels + i];
            history_ref[channels + i] = history_ref[2 * channels + i];
            history_ref[2 * channels + i] = input[i];
        }
        for (int head = 0; head < h; ++head) {
            const double decay = std::exp(std::log1p(std::exp(double(alpha[head]) + dt[head])) * rate[head]);
            const auto * q = &mixed_ref[head * d];
            const double qnorm = std::sqrt(std::inner_product(q, q + d, q, 1e-6) * d);
            for (int col = 0; col < v; ++col) {
                double * row = &state_ref[(head * v + col) * d];
                for (int i = 0; i < d; ++i) row[i] *= decay;
                for (int r = 0; r < 3; ++r) {
                    const int group = r * h + head;
                    const auto * k = &mixed_ref[(h + group) * d];
                    const double knorm = std::sqrt(std::inner_product(k, k + d, k, 1e-6));
                    const double dot = std::inner_product(k, k + d, row, 0.0) / knorm;
                    const double delta = (mixed_ref[4 * h * d + group * v + col] - dot) * sigmoid_ref(beta[group]);
                    for (int i = 0; i < d; ++i) row[i] += k[i] * delta / knorm;
                }
                const int i = head * v + col;
                out_ref[i] = std::inner_product(q, q + d, row, 0.0) / qnorm * gate[i] * sigmoid_ref(gate[i]);
            }
        }
        G9_CK(hipMemcpy(in.p, input.data(), in.n, hipMemcpyHostToDevice));
        convolve<<<grid(channels), block>>>(in.as<float>(), wk.as<float>(), history.as<float>(), mixed.as<float>(), channels);
        gdp<<<dim3(h, v), d>>>(state.as<float>(), mixed.as<float>(), al.as<float>(), be.as<float>(),
                             ra.as<float>(), bias.as<float>(), 0.0f, ga.as<float>(), out.as<float>(), h);
        G9_CK(hipGetLastError());
        compare("GDP conv", fetch_f32(mixed), mixed_ref);
        compare("GDP state", fetch_f32(state), state_ref);
        compare("GDP readout", fetch_f32(out), out_ref);
    }
}

void test_indexed_attention(int rows, int top) {
    constexpr int d = 128, heads = 4;
    fprintf(stderr, "indexed attention fixture: %d rows, top %d\n", rows, top);
    std::vector<float> q(d * heads), k(d * rows), v(d * rows), weight{0.27f, -0.71f, 0.24f, 0.38f};
    for (int i = 0; i < d * heads; ++i) q[i] = float(std::sin(i * 0.29));
    for (int i = 0; i < d * rows; ++i) {
        k[i] = float(std::cos(i * 0.51));
        v[i] = float(std::sin(i * 0.39));
    }
    auto dev_q = upload_f32(q), dev_k = upload_f32(k), dev_v = upload_f32(v), dev_w = upload_f32(weight);
    DevBuf kh(2 * d * rows), vh(2 * d * rows), sc(rows * 4), selection(top * 4), out(d * heads * 4);
    put_half<<<grid(d * rows), block>>>(dev_k.as<float>(), kh.as<__half>(), d * rows);
    put_half<<<grid(d * rows), block>>>(dev_v.as<float>(), vh.as<__half>(), d * rows);
    index_scores<<<rows, block>>>(dev_q.as<float>(), dev_w.as<float>(), kh.as<__half>(), sc.as<float>(), d, heads);
    G9_CK(hipGetLastError());
    std::vector<double> ref(rows);
    for (int row = 0; row < rows; ++row) {
        for (int head = 0; head < heads; ++head) {
            double dot = 0;
            for (int i = 0; i < d; ++i)
                dot += double(q[head * d + i]) * ggml_fp16_to_fp32(ggml_fp32_to_fp16(k[row * d + i]));
            ref[row] += std::max(0.0, dot) * weight[head] / std::sqrt(double(d * heads));
        }
    }
    const auto scores = fetch_f32(sc);
    compare("lightning indexer", scores, ref);
    std::vector<int> observed(top), ranked(rows);
    std::iota(ranked.begin(), ranked.end(), 0);
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    std::sort(ranked.begin(), ranked.begin() + top);
    select_keys<<<1, block>>>(sc.as<float>(), selection.as<int>(), nullptr, top, rows - 1, rows);
    G9_CK(hipGetLastError());
    G9_CK(hipMemcpy(observed.data(), selection.p, selection.n, hipMemcpyDeviceToHost));
    if (!std::equal(ranked.begin(), ranked.begin() + top, observed.begin()))
        throw std::runtime_error("GPU lightning indexer selected different positions");
    {
        DevBuf nf(sizeof(int));
        int flag = 0;
        G9_CK(hipMemset(nf.p, 0, sizeof(int)));
        select_keys<<<1, block>>>(sc.as<float>(), selection.as<int>(), nullptr, top, rows - 1, rows, nf.as<int>());
        G9_CK(hipMemcpy(&flag, nf.p, sizeof(int), hipMemcpyDeviceToHost));
        if (flag != 0) throw std::runtime_error("GPU lightning indexer flagged finite scores as non-finite");
        std::vector<float> bad = scores;
        bad[rows / 2] = std::numeric_limits<float>::quiet_NaN();
        auto dev_bad = upload_f32(bad);
        DevBuf bad_sel(top * 4);
        select_keys<<<1, block>>>(dev_bad.as<float>(), bad_sel.as<int>(), nullptr, top, rows - 1, rows, nf.as<int>());
        G9_CK(hipMemcpy(&flag, nf.p, sizeof(int), hipMemcpyDeviceToHost));
        if (flag == 0) throw std::runtime_error("GPU lightning indexer missed a non-finite score");
    }
    const int tiles = (top + attention_tile - 1) / attention_tile;
    DevBuf partials(sizeof(float) * heads * tiles * (d + 2));
    attention_tiles<<<dim3(heads, tiles), block>>>(dev_q.as<float>(), kh.as<__half>(), vh.as<__half>(),
        selection.as<int>(), partials.as<float>(), d, top, nullptr, rows - 1);
    merge_attention<<<heads, block>>>(partials.as<float>(), out.as<float>(), d, top, tiles, nullptr, rows - 1);
    G9_CK(hipGetLastError());
    std::vector<double> values(d * heads);
    for (int head = 0; head < heads; ++head) {
        double total = 0;
        for (int j = 0; j < top; ++j) {
            const int row = ranked[j];
            double dot = 0;
            for (int i = 0; i < d; ++i)
                dot += double(q[head * d + i]) * ggml_fp16_to_fp32(ggml_fp32_to_fp16(k[row * d + i]));
            const double p = std::exp(dot / std::sqrt(double(d)));
            total += p;
            for (int i = 0; i < d; ++i)
                values[head * d + i] += p * ggml_fp16_to_fp32(ggml_fp32_to_fp16(v[row * d + i]));
        }
        for (int i = 0; i < d; ++i) values[head * d + i] /= total;
    }
    compare("indexed MQA", fetch_f32(out), values);
    launch_nemo_attention(dev_q.as<float>(), kh.as<__half>(), vh.as<__half>(), selection.as<int>(), partials.as<float>(), out.as<float>(),
                          heads, d, top, nullptr, rows - 1, 1, nullptr);
    G9_CK(hipGetLastError());
    compare("indexed MQA keys", fetch_f32(out), values);
}

// Gemm::index_scores against the sums in double: the queries are rounded to fp16, and keys a query must not see stay as they were
void test_index_gemm() {
    constexpr int d = 128, heads = 4, queries = 5, rows = 9001, base = rows - queries;
    std::vector<float> q(queries * heads * d), w(queries * heads), k(size_t(rows) * d);
    uint32_t seed = 23;
    auto next = [&] { seed = seed * 1664525u + 1013904223u; return float(int(seed >> 12) % 2001 - 1000) * 1e-3f; };
    for (auto * x : {&q, &w, &k}) for (auto & e : *x) e = next();
    auto dq = upload_f32(q), dw = upload_f32(w), dk = upload_f32(k);
    auto got_dev = upload_f32(std::vector<float>(size_t(queries) * rows, 77.0f));
    DevBuf kh(k.size() * 2);
    put_half<<<grid(rows * d), block>>>(dk.as<float>(), kh.as<__half>(), rows * d);
    Gemm gemm(nullptr);
    gemm.index_scores(dq.as<float>(), dw.as<float>(), kh.p, got_dev.as<float>(), queries, rows, base, heads, d);
    G9_CK(hipDeviceSynchronize());
    const auto got = fetch_f32(got_dev);
    double worst = 0;
    for (int t = 0; t < queries; ++t)
        for (int r = 0; r < rows; ++r) {
            const float seen = got[size_t(t) * rows + r];
            if (r > base + t) { if (seen != 77.0f) throw std::runtime_error("index_scores wrote past a query's last key"); continue; }
            double score = 0;
            for (int h = 0; h < heads; ++h) {
                double dot = 0;
                for (int i = 0; i < d; ++i) dot += double(q[(t * heads + h) * d + i]) * ggml_fp16_to_fp32(ggml_fp32_to_fp16(k[size_t(r) * d + i]));
                score += std::max(0.0, dot) * w[t * heads + h];
            }
            worst = std::max(worst, std::fabs(score / std::sqrt(double(d * heads)) - seen));
        }
    if (!(worst < 1e-3)) throw std::runtime_error("index_scores is off by " + std::to_string(worst));
    fprintf(stderr, "PASS index scores as one matrix product, max_abs=%.3g\n", worst);
}

// select_keys on several queries at once, with many equal scores, both zeros and lengths around a block's: the best `top` of each, the
// earlier of equal ones, in rising order
void test_select_keys() {
    for (const int top : {7, 256, 1024})
        for (const int rows : {1024, 1025, 1279, 1280, 5003, 16385}) {
            constexpr int queries = 5;
            std::vector<float> scores(size_t(queries) * rows);
            uint32_t seed = 17 + rows + top;
            for (int q = 0; q < queries; ++q)
                for (int i = 0; i < rows; ++i) {
                    seed = seed * 1664525u + 1013904223u;
                    // few values (many ties), all equal, all different, rising
                    const int r = int(seed >> 16);
                    scores[size_t(q) * rows + i] = q == 0 ? float(r % 5 - 2) * 0.5f : q == 1 ? 0.25f : q == 2 ? (r & 1 ? 0.0f : -0.0f) :
                                                   q == 3 ? float(r) * 1e-3f : float(i);
                }
            auto dev = upload_f32(scores);
            DevBuf got(size_t(queries) * top * sizeof(int));
            const int base = rows - queries;   // query q sees base + q + 1 rows
            select_keys<<<queries, block>>>(dev.as<float>(), got.as<int>(), nullptr, top, base, rows);
            G9_CK(hipGetLastError());
            std::vector<int> observed(size_t(queries) * top);
            G9_CK(hipMemcpy(observed.data(), got.p, got.n, hipMemcpyDeviceToHost));
            for (int q = 0; q < queries; ++q) {
                const int count = base + q + 1, keep = std::min(top, count);
                const float * s = &scores[size_t(q) * rows];
                std::vector<int> want(count);
                std::iota(want.begin(), want.end(), 0);
                std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return s[a] > s[b]; });
                std::sort(want.begin(), want.begin() + keep);
                if (!std::equal(want.begin(), want.begin() + keep, observed.begin() + size_t(q) * top))
                    throw std::runtime_error("select_keys: wrong positions (query " + std::to_string(q) + ", " + std::to_string(count) +
                                             " rows, top " + std::to_string(top) + ")");
            }
        }
    fprintf(stderr, "select_keys: 90 selections with ties, as a stable sort\n");
}

void test_activation() {
    const std::vector<float> inputs{-32, -16, -1, 0, 0.5f, 4, 8, 16, 24, 32};
    auto values = upload_f32(inputs);
    relu_square<<<1, block>>>(values.as<float>(), int(inputs.size()));
    G9_CK(hipGetLastError());
    std::vector<double> expected;
    for (double input : inputs) {
        const double limited = 16 * std::tanh(std::max(0.0, input) / 16);
        expected.push_back(limited * limited);
    }
    compare("soft-clipped squared ReLU", fetch_f32(values), expected);
}

void test_route() {
    auto logits = upload_f32({0, 1, -1, 0.5f, -0.5f, 0.9f});
    auto bias = upload_f32({0, -0.125f, 0.9f, -1, 0, -1});
    DevBuf ids(3 * sizeof(int)), weights(3 * sizeof(float));
    for (bool logit : {false, true}) {
        const std::vector<int> expected = logit ? std::vector<int>{1, 0, 2} : std::vector<int>{2, 1, 0};
        route<<<1, block>>>(logits.as<float>(), bias.as<float>(), 6, 3, true, logit, 3.16f,
                        ids.as<int>(), weights.as<float>());
        G9_CK(hipGetLastError());
        std::vector<int> observed(3);
        G9_CK(hipMemcpy(observed.data(), ids.p, ids.n, hipMemcpyDeviceToHost));
        if (observed != expected) throw std::runtime_error("router selected different expert IDs");
        const double raw[] = {0.5, 1 / (1 + std::exp(-1.0)), 1 / (1 + std::exp(1.0))};
        std::vector<double> ref;
        for (const auto id : expected) ref.push_back(3.16 * raw[id] / 1.5);
        compare(logit ? "MoE weights logit bias" : "MoE weights score bias", fetch_f32(weights), ref);
    }
}

} // namespace

void test_nemochonk_gpu_math() {
    test_recurrent();
    test_indexed_attention(11, 5);
    test_indexed_attention(8192, 2048);
    test_indexed_attention(16384, 2048);
    test_route();
    test_select_keys();
    test_index_gemm();
    test_activation();
}

} // namespace g9
