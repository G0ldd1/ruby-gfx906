#include "nemochonk.h"
#include <filesystem>
#include "device.h"
#include "fit.h"
#include "fold_kv.h"
#include "mv.h"
#include "dgraph.h"
#include "gemm.h"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace g9 {
namespace {

constexpr int block = 256;
__global__ void mtp_embedding(const uint8_t *, float *, int, bool);
__global__ void mtp_argmax(const float *, int, int *);
unsigned grid(size_t n) { return unsigned((n + block - 1) / block); }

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
    float value = __builtin_nontemporal_load(cell);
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
        if (checkpoint && t == 0) __builtin_nontemporal_store(value, checkpoint + (cell - state));
        mixed += heads * ((1 + steps) * d + steps * v);
        alpha += heads;
        beta += steps * heads;
        gate += heads * v;
        out += heads * v;
    }
    __builtin_nontemporal_store(value, cell);
}

__global__ void gdp_norm_scale(float * __restrict__ x, const float * __restrict__ weight,
                               float eps, int heads) {
    constexpr int v = NemoChonkConfig::value_width;
    static_assert(v == 64, "gdp_norm_scale assumes wave64 == value_width");
    const int head = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const int off = head * v + lane;
    float * row = x + size_t(t) * heads * v + off;
    const float val = *row;
    float sq = val * val;
#pragma unroll
    for (int o = 32; o; o >>= 1) sq += __shfl_xor(sq, o, 64);
    *row = val * rsqrtf(sq / float(v) + eps) * weight[off];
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
    attention_tiles<<<dim3(heads, tiles, n_queries), block, 0, stream>>>(q, k, v, positions, partials, dim, limit, position, base);
    merge_attention<<<dim3(heads, n_queries), block, 0, stream>>>(partials, out, dim, limit, tiles, position, base);
}

__global__ void relu_square(float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float & value = x[size_t(blockIdx.y) * n + i];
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

__global__ void convolve_rows_par(const float * q, const float * k, const float * v, int nq, int nk, int nv,
                                  const float * weights, const float * history, float * y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = nq + nk + nv;
    if (i >= n) return;
    const int t = blockIdx.y;
    const float * input = i < nq ? q + i : i < nq + nk ? k + i - nq : v + i - nq - nk;
    const int stride = i < nq ? nq : i < nq + nk ? nk : nv;
    const float * w = weights + 4 * i;
    const float a = t >= 3 ? input[size_t(t - 3) * stride] : history[size_t(t) * n + i];
    const float b = t >= 2 ? input[size_t(t - 2) * stride] : history[size_t(t + 1) * n + i];
    const float c = t >= 1 ? input[size_t(t - 1) * stride] : history[size_t(t + 2) * n + i];
    const float x = input[size_t(t) * stride];
    y[size_t(t) * n + i] = silu(a * w[0] + b * w[1] + c * w[2] + x * w[3]);
}

__global__ void convolve_history_save(const float * q, const float * k, const float * v, int nq, int nk, int nv,
                                      float * history, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = nq + nk + nv;
    if (i >= n) return;
    const float * input = i < nq ? q + i : i < nq + nk ? k + i - nq : v + i - nq - nk;
    const int stride = i < nq ? nq : i < nq + nk ? nk : nv;
    const float a = rows >= 3 ? input[size_t(rows - 3) * stride] : history[size_t(rows) * n + i];
    const float b = rows >= 2 ? input[size_t(rows - 2) * stride] : history[size_t(rows + 1) * n + i];
    const float c = input[size_t(rows - 1) * stride];
    history[i] = a;
    history[n + i] = b;
    history[2 * n + i] = c;
}

struct NemoQ8 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(NemoQ8) == Q8_BYTES);

// Device-side MoE grouping for mv_mmq_items (experts <= 1024, no host sync).
__global__ void __launch_bounds__(1024) moe_group_mmq(const int * __restrict__ ids, int items, int top, int experts,
        int up_nc, int dn_nc, int up_max, int dn_max, int * __restrict__ inverse, int * __restrict__ src,
        int2 * __restrict__ up_tiles, int2 * __restrict__ dn_tiles, int * __restrict__ used) {
    __shared__ int c[1024], off[1025], ou[1025], od[1025], ws[3][16];
    const int tid = threadIdx.x, ln = tid & 63, wv = tid >> 6;
    if (tid < experts) c[tid] = 0;
    __syncthreads();
    for (int i = tid; i < items; i += 1024) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    int v[3] = {0, 0, 0}, s[3];
    if (tid < experts) {
        const int p = (c[tid] + 7) & ~7;
        v[0] = p;
        v[1] = (p + up_nc - 1) / up_nc;
        v[2] = (p + dn_nc - 1) / dn_nc;
    }
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        int x = v[a];
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (ln >= o) x += y; }
        s[a] = x;
        if (ln == 63) ws[a][wv] = x;
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        int pre = 0;
        for (int w = 0; w < wv; ++w) pre += ws[a][w];
        s[a] += pre;
    }
    if (tid < experts) {
        off[tid] = s[0] - v[0];
        ou[tid]  = s[1] - v[1];
        od[tid]  = s[2] - v[2];
    }
    if (tid == experts - 1) {
        off[experts] = s[0];
        ou[experts]  = s[1];
        od[experts]  = s[2];
        *used = s[0];
    }
    __syncthreads();
    if (tid < experts) {
        const int e = tid, r0 = off[e], r1 = off[e + 1];
        for (int r = r0 + c[e]; r < r1; ++r) src[r] = 0;
        for (int r = r0, k = ou[e]; r < r1; r += up_nc, ++k)
            up_tiles[k] = make_int2(e | (min(up_nc, r1 - r) << 16), r);
        for (int r = r0, k = od[e]; r < r1; r += dn_nc, ++k)
            dn_tiles[k] = make_int2(e | (min(dn_nc, r1 - r) << 16), r);
    }
    for (int k = ou[experts] + tid; k < up_max; k += 1024) up_tiles[k] = make_int2(0, 0);
    for (int k = od[experts] + tid; k < dn_max; k += 1024) dn_tiles[k] = make_int2(0, 0);
    __syncthreads();
    if (tid < experts) c[tid] = off[tid];
    __syncthreads();
    for (int i = tid; i < items; i += 1024) {
        const int r = atomicAdd(&c[ids[i]], 1);
        inverse[i] = r;
        src[r] = i / top;
    }
}

// Zero-host-sync MoE expert grouping: pads each active expert to a multiple of `width`
// (LCM of up_tile and down_tile), marks unused tail tiles in [total, max_n) with expert = -1
// so mv_q8_items exits immediately without a host hipStreamSynchronize.
__global__ void group_expert_tiles(const int * __restrict__ ids, int items, int experts, int top,
                                   int width, int up_tile, int down_tile, int max_n,
                                   int * __restrict__ inverse, int * __restrict__ src,
                                   int2 * __restrict__ up_tiles, int2 * __restrict__ down_tiles,
                                   int * __restrict__ used) {
    __shared__ int counts[1024], offset[1024], begin[1024], s_total;
    const int tid = threadIdx.x;
    for (int e = tid; e < experts; e += blockDim.x) {
        counts[e] = 0;
        offset[e] = 0;
    }
    __syncthreads();
    for (int j = tid; j < items; j += blockDim.x)
        atomicAdd(counts + ids[j], 1);
    __syncthreads();
    if (tid == 0) {
        int row = 0;
        for (int e = 0; e < experts; ++e) {
            begin[e] = row;
            row += (counts[e] + width - 1) / width * width;
        }
        *used = row;
        s_total = row;
    }
    __syncthreads();
    for (int e = tid; e < experts; e += blockDim.x) {
        const int start = begin[e];
        const int c = counts[e];
        const int end = start + (c + width - 1) / width * width;
        for (int i = start; i < end; i += up_tile) up_tiles[i / up_tile] = make_int2(e, i);
        for (int i = start; i < end; i += down_tile) down_tiles[i / down_tile] = make_int2(e, i);
        for (int i = start + c; i < end; ++i) src[i] = 0;
    }
    for (int k = s_total / up_tile + tid; k < max_n / up_tile; k += blockDim.x)
        up_tiles[k] = make_int2(-1, 0);
    for (int k = s_total / down_tile + tid; k < max_n / down_tile; k += blockDim.x)
        down_tiles[k] = make_int2(-1, 0);
    for (int j = tid; j < items; j += blockDim.x) {
        const int h = ids[j];
        const int r = begin[h] + atomicAdd(offset + h, 1);
        inverse[j] = r;
        src[r] = j / top;
    }
}

__global__ void gather_q8(const int * __restrict__ src, const int * __restrict__ x, int * __restrict__ out,
                          const int * __restrict__ used, int q8_ints) {
    const int t = blockIdx.x;
    if (t >= *used) return;
    const int s = src[t];
    for (int i = threadIdx.x; i < q8_ints; i += blockDim.x)
        out[(size_t)t * q8_ints + i] = x[(size_t)s * q8_ints + i];
}

// Fused tanh-softclipped ReLU^2 + Q8_1 quantization matching relu_square + k_quantize_q8_1,
// gated on device *used so uninitialized padded tail rows are never read.
__global__ void relu_square_q8_used(const float * __restrict__ x, NemoQ8 * __restrict__ y,
                                    int K, const int * __restrict__ used) {
    const int64_t limit = (int64_t)(*used) * K;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= limit) return;
    const float rect = fmaxf(0.0f, 16.0f * tanhf(x[i] / 16.0f));
    const float v = rect * rect;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    y[i / 32].qs[i % 32] = q;
    if ((i & 31) == 0) y[i / 32].ds = make_half2(d, d * (float)sum);
}

__global__ void ungroup_experts(const float * x, const int * inverse, const float * weights,
                                float * y, int width, int top) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= width) return;
    float sum = 0;
    for (int j = 0; j < top; ++j) {
        const int item = t*top+j;
        sum += weights[item] * x[size_t(inverse[item]) * width + i];
    }
    y[size_t(t) * width + i] = sum;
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
    __shared__ int wave_eq[4], wave_keep[4];
    const int lane = threadIdx.x, w = lane >> 6, l = lane & 63;
    int written = 0, rem_rank = rank;
    for (int base_i = 0; base_i < count; base_i += block) {
        const int i = base_i + lane;
        const bool valid = i < count;
        const uint32_t key = valid ? score_key(scores[i]) : 0u;
        const bool is_gt = valid && key > prefix;
        const bool is_eq = valid && key == prefix;
        const uint64_t eq_mask = __ballot(is_eq);
        const int eq_in_wave = __popcll(eq_mask & ((1ULL << l) - 1));
        if (l == 63) wave_eq[w] = eq_in_wave + int(is_eq);
        __syncthreads();
        int eq_before = eq_in_wave;
        for (int k = 0; k < w; ++k) eq_before += wave_eq[k];
        const int chunk_eq = wave_eq[0] + wave_eq[1] + wave_eq[2] + wave_eq[3];
        const bool keep = is_gt || (is_eq && eq_before < rem_rank);
        const uint64_t keep_mask = __ballot(keep);
        const int keep_in_wave = __popcll(keep_mask & ((1ULL << l) - 1));
        if (l == 63) wave_keep[w] = keep_in_wave + int(keep);
        __syncthreads();
        int keep_before = keep_in_wave;
        for (int k = 0; k < w; ++k) keep_before += wave_keep[k];
        if (keep) positions[written + keep_before] = i;
        written += wave_keep[0] + wave_keep[1] + wave_keep[2] + wave_keep[3];
        rem_rank = max(0, rem_rank - chunk_eq);
        __syncthreads();
    }
}


} // namespace

static bool nemochonk_should_fold(const NemoChonkConfig & cfg, int ctx, bool side, bool kv_fold) {
    if (!((kv_fold || fold_kv_enabled(0)) && !side && (cfg.head_dim % 128 == 0))) return false;
    fold_kv_resolve_fallback("NemoChonk", fold_kv_fallback_type(), 1 << FOLD_FALLBACK_F16, true);
    const int n_folded = cfg.n_attention() + (!cfg.draft_only ? cfg.nextn : 0);
    const int hkv_fold = cfg.head_dim / 128;
    return fold_kv_should_enable("NemoChonk", n_folded, hkv_fold, hkv_fold, 128, ctx, /*skip_radar=*/true, FOLD_FALLBACK_F16, true);
}

class NemoChonk::Impl {
public:
    Impl(const GGUFFile & f, int ctx, bool side = false, bool kv_fold = false)
        : file(f), cfg(load_nemochonk_config(f)), context(ctx),
          kv_fold_(nemochonk_should_fold(cfg, ctx, side, kv_fold)),
          kv_hot_rows(kv_fold_ ? std::min(ctx, FOLD_HOT_RING_CAP) : ctx) {
        if (cfg.draft_only != side || cfg.nextn != int(side))
            throw std::runtime_error("NemoChonk expected separate trunk and single-block draft GGUFs");
        if (ctx < 1 || ctx > cfg.max_ctx)
            throw std::runtime_error("NemoChonk context is outside the trained range");

        mv_set_multi(true);
        const auto plan = fit_nemochonk(f, cfg, kv_fold_);
        const auto base_plan = kv_fold_ ? fit_nemochonk(f, cfg, false) : plan;
        const auto free = device_free_bytes();
        const size_t payload = plan.bytes(ctx);
        fprintf(stderr, "NemoChonk fit (%s): weights=%zu state=%zu scratch=%zu cache_per_token=%zu context=%d"
                        " payload=%zu reserve=%zu free=%zu total=%zu\n",
                kv_fold_ ? "fold-kv" : "f16",
                plan.weights, plan.state, plan.scratch, plan.cache_per_token, ctx,
                payload, plan.reserve, free, device_total_bytes());
        if (ctx > plan.max_ctx(free, cfg.max_ctx))
            throw std::runtime_error("NemoChonk VRAM fit refused: max context " + std::to_string(plan.max_ctx(free, cfg.max_ctx)));

        stream = std::make_unique<Stream>();
        weights.alloc(plan.weights);
        upload();
        bind_weights();
        const int attention = cfg.n_attention() + (!cfg.draft_only ? cfg.nextn : 0);
        const size_t kv_mem_bytes = size_t(attention) * (size_t(kv_hot_rows) * 2 * cfg.head_dim + size_t(ctx) * cfg.index_dim) * sizeof(uint16_t)
                                  + size_t(ctx) * sizeof(float);
        memory.alloc(base_plan.state + base_plan.scratch + kv_mem_bytes);
        assign_memory();
        if (kv_fold_) {
            fold_k_buf.alloc(size_t(std::max(cfg.index_top,NemoChonk::max_chunk+FOLD_HOT_RING_CAP)) * cfg.head_dim * sizeof(__half));
            fold_v_buf.alloc(size_t(std::max(cfg.index_top,NemoChonk::max_chunk+FOLD_HOT_RING_CAP)) * cfg.head_dim * sizeof(__half));
            fold_kv.resize(layers.size());
            size_t fold_bytes = 0;
            int n_folded = 0;
            const int hkv_fold = cfg.head_dim / 128;
            for (int i = cfg.draft_only ? cfg.layers : 0; i < int(layers.size()); ++i) {
                if (!cfg.kv_heads[i]) continue;
                fold_kv[i] = std::make_unique<FoldKvCache>();
                if (!fold_kv[i]->init(hkv_fold, hkv_fold, 128, ctx, 0, 10000.0f, /*skip_radar=*/true))
                    throw std::runtime_error("nemochonk: Fold-KV allocation or configuration failed");
                fold_bytes += fold_kv[i]->bytes();
                ++n_folded;
            }
            fprintf(stderr, "NemoChonk: Fold-KV KIVI-3 archive active on %d attention layers (d=%d, hkv_fold=%d, ctx=%d, ring_hot=%d, archive=%.1f MB + scratch=%.1f MB)\n",
                    n_folded, cfg.head_dim, hkv_fold, ctx, kv_hot_rows,
                    fold_bytes / 1048576.0, (fold_k_buf.n + fold_v_buf.n) / 1048576.0);
        }
        pinned_tokens.alloc(cfg.width);
        index_nonfinite_dev.alloc(sizeof(int));
        index_nonfinite_host.alloc(1);
        *index_nonfinite_host.data = 0;
        step_params.alloc();
        logits.resize(cfg.vocab);
        reset();
        fprintf(stderr, "NemoChonk loaded: %s, free_after=%zu\n", device_caps_line().c_str(), device_free_bytes());
    }

    void attach(const std::string & path) {
        if (path.empty()) return;
        if (kv_fold_) throw std::runtime_error("NemoChonk: --kv fold does not support --mtp-file speculative decoding (pass --mtp-file none)");
        side_file = std::make_unique<GGUFFile>();
        side_file->open(path);
        const auto c = load_nemochonk_config(*side_file);
        if (!c.draft_only || c.layers != cfg.layers || c.width != cfg.width || c.vocab != cfg.vocab ||
            c.scratch_width() < 2 * c.width || c.head_dim != cfg.head_dim || c.heads != cfg.heads ||
            c.experts != cfg.experts || c.latent != cfg.latent)
            throw std::runtime_error("incompatible NemoChonk --mtp-file");
        draft = std::make_unique<Impl>(*side_file, context, true);
        prepare_pair();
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
        pos = n;
        saved_pos = 0;
        if (draft) draft->pos = std::max(0, n - 1);   // the head's rows trail the trunk's by one
    }
    int n_past() const { return pos; }
    // the recurrent state, and the trunk's last output (the head's next input)
    std::vector<StateRegion> state_regions() const {
        std::vector<StateRegion> r;
        if (state_bytes) r.push_back({memory.p, state_bytes});
        if (draft) r.push_back({work[0], cfg.width * sizeof(float)});
        return r;
    }
    hipStream_t stream_handle() const { return s(); }
    static constexpr int sparse_tile = 64;
    static constexpr size_t gemm_reserve = 512ull << 20;
    static size_t batch_bytes(const NemoChonkConfig & cfg, int context, bool with_draft, int chunk_size);
    int chunk() const {
        if (batch) return batch_size;
        const int bs = pick_batch_size(device_free_bytes());
        return bs > 0 ? bs : NemoChonk::min_chunk;
    }

    void save_prompt() {
        if (!pos) throw std::logic_error("empty NemoChonk checkpoint");
        saved_pos = 0;
        saved_state.resize(state_bytes);
        G9_CK(hipMemcpy(saved_state.data(), memory.p, state_bytes, hipMemcpyDeviceToHost));
        if (draft) {
            saved_hidden.resize(cfg.width);
            G9_CK(hipMemcpy(saved_hidden.data(), work[0], cfg.width * sizeof(float), hipMemcpyDeviceToHost));
        }
        saved_logits = logits;
        saved_pos = pos;
    }

    const std::vector<float> & restore_prompt() {
        if (!saved_pos) throw std::logic_error("no NemoChonk checkpoint");
        // KV and index rows are append-only. Rewinding the cursors hides every
        // later row. GDP and convolution history are updated in place.
        G9_CK(hipMemcpy(memory.p, saved_state.data(), state_bytes, hipMemcpyHostToDevice));
        if (draft) {
            G9_CK(hipMemcpy(work[0], saved_hidden.data(), cfg.width * sizeof(float), hipMemcpyHostToDevice));
            draft->pos = saved_pos - 1;
        }
        pos = saved_pos;
        logits = saved_logits;
        return logits;
    }

    void reset() {
        saved_pos = 0;
        if (draft) draft->reset();
        if (state_bytes) G9_CK(hipMemsetAsync(memory.p, 0, state_bytes, s()));
        if (kv_fold_) {
            for (auto & fk : fold_kv) if (fk) fk->reset();
        }
        slim_past.clear();
        G9_CK(hipStreamSynchronize(s()));
        pos = 0;
    }

    const std::vector<float> & prefill(const std::vector<int32_t> & ids) {
        return forward_tokens(ids.data(), ids.size(), nullptr);
    }

    const std::vector<float> & forward_tokens(const int32_t * ids, size_t n, float * all_logits) {
        if (!ids || !n || n > size_t(context - pos))
            throw std::runtime_error("NemoChonk forward needs nonempty tokens within the remaining context");
        for (size_t i = 0; i < n; ++i) check_token(ids[i]);
        if (!all_logits && n >= 16 && start_batch()) {
            const bool trace = getenv("G9_NEMO_TRACE") != nullptr;
            for (size_t i = 0; i < n; i += batch_size) {
                const int nt = std::min<size_t>(batch_size, n - i);
                forward_chunk(ids + i, nt, i + nt == n);
                if (trace && (i == 0 || i + nt == n || i / 65536 != (i + nt) / 65536))
                    fprintf(stderr, "NemoChonk prompt %zu/%zu rows, %zu MiB free\n",
                            i + nt, n, device_free_bytes() >> 20);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                step(ids[i], all_logits || i + 1 == n);
                if (all_logits) std::copy(logits.begin(), logits.end(), all_logits + i * cfg.vocab);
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

    std::unique_ptr<GGUFFile> side_file;
    std::unique_ptr<Impl> draft;
    const GGUFFile & file;
    const NemoChonkConfig cfg;
    const int context;
    const bool kv_fold_ = false;
    const int kv_hot_rows = 0;
    int pos = 0, saved_pos = 0;
    std::vector<std::unique_ptr<FoldKvCache>> fold_kv;
    std::vector<int> slim_past;
    DevBuf fold_k_buf, fold_v_buf;
    std::vector<uint8_t> saved_state;
    std::vector<float> saved_hidden, saved_logits;
    std::unique_ptr<Stream> stream;
    DevBuf weights, memory;
    DevBuf pair_memory, device_embedding;
    void prepare_pair();
    void pair_layers(bool sparse0, bool sparse1, int limit);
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
    int batch_size = NemoChonk::max_chunk;
    struct Batch {
        explicit Batch(hipStream_t s) : gemm(s, true) {}
        Gemm gemm;
        PinnedBuffer<float> tokens, draft_tokens;
        float * hidden = nullptr;   // with an MTP head: the trunk's output before each token, one row more than a chunk
        DevBuf arena;
        int index_tile_keys = 0;
        float *work[10]{}, *streams = nullptr, *route_weights = nullptr;
        float *up = nullptr, *down = nullptr, *scores = nullptr, *partials = nullptr;
        int *ids = nullptr, *inverse = nullptr, *src = nullptr, *used = nullptr, *positions = nullptr;
        int2 *up_tiles = nullptr, *down_tiles = nullptr;
        void * q_latent = nullptr;
        void * quant = nullptr;
    };
    std::unique_ptr<Batch> batch;
    PinnedBuffer<float> pinned_tokens;
    PinnedBuffer<int> winners;
    DevBuf index_nonfinite_dev;
    PinnedBuffer<int> index_nonfinite_host;
    std::vector<float> logits;
    DStepBuf step_params;
    DGraphs graphs;
    size_t state_bytes = 0;
    float * work[8]{}, * streams = nullptr, * output = nullptr, * expert_up = nullptr, * expert_down = nullptr;
    float * route_weights = nullptr, * device_scores = nullptr, * attention_partials = nullptr;
    int * route_ids = nullptr, * device_positions = nullptr;
    void * quant = nullptr;

    hipStream_t s() const { return stream->value; }

    void upload() {
        std::vector<uint8_t> packed;
        for (const auto & w : plan_nemochonk_weights(file, cfg)) {
            auto * target = weights.as<uint8_t>() + w.offset;
            const auto * source = file.data(*w.tensor);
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
            layers[i].k = halves(size_t(kv_hot_rows) * cfg.head_dim);
            layers[i].v = halves(size_t(kv_hot_rows) * cfg.head_dim);
            layers[i].idx = halves(size_t(context) * cfg.index_dim);
        }
        if (size_t(p - memory.as<uint8_t>()) != memory.n) throw std::logic_error("NemoChonk fit and allocation disagree");
    }

    void check_token(int32_t id) const {
        if (id < 0 || id >= cfg.vocab) throw std::runtime_error("NemoChonk token outside vocabulary");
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
        gdp_norm_scale<<<dim3(h, 1), v, 0, s()>>>(work[7], w.ssm_norm, cfg.rms_eps, h);
        mv(w.attn_output, work[7], x);
    }

    void attend(const LayerWeights & w, LayerMemory & cache, bool sparse, int limit, int layer_idx = -1) {
        float * x = work[0], * q = work[2], * tmp = work[3], * aq = work[4], * aw = work[5];
        const int d = cfg.head_dim, index = cfg.index_dim;
        const bool use_fold = kv_fold_ && layer_idx >= 0 && layer_idx < int(fold_kv.size()) && fold_kv[layer_idx];
        const int p_l = (use_fold && layer_idx >= 0 && layer_idx < int(slim_past.size())) ? slim_past[layer_idx] : pos;
        const bool slimmed = (p_l != pos);
        const int * position = slimmed ? nullptr : step_params.pos();
        const bool use_sparse = slimmed ? (p_l + 1 > cfg.index_top) : sparse;
        const int use_limit = slimmed ? std::min(p_l + 1, cfg.index_top) : limit;
        if (use_sparse)
            project(x, {{w.attn_q, q}, {w.attn_k, tmp}, {w.attn_v, tmp + d}, {w.indexer_attn_k, tmp + 2*d},
                        {w.indexer_proj, aw}});
        else
            project(x, {{w.attn_q, q}, {w.attn_k, tmp}, {w.attn_v, tmp + d}, {w.indexer_attn_k, tmp + 2*d}});
        const FoldKvLayout fold_lay{size_t(d), size_t(128)};
        if (use_fold) {
            fold_kv[layer_idx]->prepare_ring(cache.k,cache.v,p_l,s(),fold_lay);
            const int slot = fold_hot_slot(p_l, FOLD_HOT_SINK_CAP);
            put_half<<<grid(d), block, 0, s()>>>(tmp, cache.k + size_t(slot) * d, d);
            put_half<<<grid(d), block, 0, s()>>>(tmp + d, cache.v + size_t(slot) * d, d);
            fold_kv[layer_idx]->ingest(cache.k, cache.v, p_l, s(), true, fold_lay);
        } else {
            put_half<<<grid(d), block, 0, s()>>>(tmp, cache.k, d, position);
            put_half<<<grid(d), block, 0, s()>>>(tmp + d, cache.v, d, position);
        }
        norm<<<1, block, 0, s()>>>(tmp + 2*d, w.indexer_k_norm, w.indexer_k_norm_bias, cfg.index_eps, index);
        if (slimmed) put_half<<<grid(index), block, 0, s()>>>(tmp + 2*d, cache.idx + size_t(p_l) * index, index);
        else         put_half<<<grid(index), block, 0, s()>>>(tmp + 2*d, cache.idx, index, position);
        if (use_sparse) {
            norm<<<1, block, 0, s()>>>(x, w.indexer_q_norm, w.indexer_q_norm_bias, cfg.index_eps, cfg.width);
            mv(w.indexer_attn_q_b, x, aq);
            if (slimmed) {
                index_scores<<<p_l + 1, block, 0, s()>>>(aq, aw, cache.idx, device_scores, index, cfg.index_heads, nullptr, p_l, p_l + 1);
                select_keys<<<1, block, 0, s()>>>(device_scores, device_positions, nullptr, cfg.index_top, p_l, p_l + 1, index_nonfinite_dev.as<int>());
            } else {
                index_scores<<<context, block, 0, s()>>>(aq, aw, cache.idx, device_scores, index, cfg.index_heads, position);
                select_keys<<<1, block, 0, s()>>>(device_scores, device_positions, position, cfg.index_top, 0, 0, index_nonfinite_dev.as<int>());
            }
        }
        if (use_fold) {
            const int tiles = (use_limit + attention_tile - 1) / attention_tile;
            const bool fused = fold_kv[layer_idx]->indexed_mqa_decode(
                q, use_sparse ? device_positions : nullptr,
                cache.k, cache.v, attention_partials,
                cfg.heads, d, use_limit, p_l + 1, s(), true, fold_lay);
            if (fused) {
                merge_attention<<<cfg.heads, block, 0, s()>>>(attention_partials, tmp, d, use_limit, tiles, position, slimmed ? p_l : 0);
            } else {
                const int n_gather = std::min(use_limit, p_l + 1);
                fold_kv[layer_idx]->gather_kv(use_sparse ? device_positions : nullptr, n_gather,
                                              cache.k, cache.v, fold_k_buf.as<__half>(), fold_v_buf.as<__half>(),
                                              p_l + 1, s(), true, fold_lay);
                launch_nemo_attention(q, fold_k_buf.as<__half>(), fold_v_buf.as<__half>(), nullptr,
                                      attention_partials, tmp, cfg.heads, d, use_limit, position, slimmed ? p_l : 0, 1, s());
            }
        } else {
            launch_nemo_attention(q, cache.k, cache.v, use_sparse ? device_positions : nullptr,
                                  attention_partials, tmp, cfg.heads, d, use_limit, position, 0, 1, s());
        }
        mv(w.attn_output, tmp, x);
    }

    void ffn(const LayerWeights & w, int layer) {
        float * x = work[0], * tmp = work[2];
        if (const int dense = cfg.dense_ff[layer]) {
            mv(w.ffn_up, x, tmp);
            relu_square<<<grid(dense), block, 0, s()>>>(tmp, dense);
            mv(w.ffn_down, tmp, x);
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
        norm<<<1, block, 0, s()>>>(latent, w.ffn_routed_norm, nullptr, cfg.rms_eps, l);
        mv(w.ffn_latent_up, latent, routed);
        mv(w.ffn_up_shexp, x, tmp);
        relu_square<<<grid(h), block, 0, s()>>>(tmp, h);
        mv(w.ffn_down_shexp, tmp, x);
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

    int pick_batch_size(size_t free_bytes) const {
        if (const char * env = getenv("G9_PCHUNK")) {
            const int req = atoi(env);
            if (req <= 0) return 0;
            const int bs = std::min(req, NemoChonk::max_chunk);
            return batch_bytes(cfg, context, bool(draft), bs) + gemm_reserve < free_bytes ? bs : 0;
        }
        for (int bs = NemoChonk::max_chunk; bs >= NemoChonk::min_chunk; bs /= 2) {
            if (batch_bytes(cfg, context, bool(draft), bs) + gemm_reserve < free_bytes) return bs;
        }
        return 0;
    }

    bool start_batch() {
        if (batch) return true;
        const size_t free_bytes = device_free_bytes();
        const int bs = pick_batch_size(free_bytes);
        if (bs <= 0) {
            static std::once_flag warned;
            std::call_once(warned, [free_bytes] {
                fprintf(stderr, "g9-server: NemoChonk: chunked prefill unavailable (free_vram=%zu bytes < min_chunk+reserve); falling back to single-token step()\n", free_bytes);
            });
            return false;
        }
        batch_size = bs;
        const size_t n = cfg.scratch_width(), e = cfg.width, top = cfg.active_experts;
        const size_t items_max = size_t(batch_size) * top;
        const size_t max_padded = items_max + std::min<size_t>(cfg.experts, items_max) * 7;
        const size_t sparse_rows = std::min(size_t(batch_size), size_t(sparse_tile));
        const size_t partials_per_row = size_t(cfg.heads) * ((cfg.index_top + attention_tile - 1) / attention_tile) *
                                        (cfg.head_dim + 2);
        const size_t bytes = batch_bytes(cfg, context, bool(draft), batch_size);
        batch = std::make_unique<Batch>(s());
        batch->arena.alloc(bytes);
        batch->tokens.alloc(size_t(batch_size) * e);
        float * next = batch->arena.as<float>();
        auto take = [&next](size_t count) { auto * buf = next; next += count; return buf; };
        for (auto & ptr : batch->work) ptr = take(size_t(batch_size) * n);
        batch->streams = take(size_t(batch_size) * 3 * e);
        batch->route_weights = take(items_max);
        batch->up = take(max_padded * cfg.max_ff());
        batch->down = take(max_padded * cfg.latent);
        batch->ids = reinterpret_cast<int *>(take(items_max));
        batch->inverse = reinterpret_cast<int *>(take(items_max));
        batch->src = reinterpret_cast<int *>(take(max_padded));
        batch->used = reinterpret_cast<int *>(take(1));
        if (reinterpret_cast<uintptr_t>(next) % alignof(int2)) take(1);
        batch->up_tiles = reinterpret_cast<int2 *>(take(2 * max_padded));
        batch->down_tiles = reinterpret_cast<int2 *>(take(2 * max_padded));
        batch->scores = take(sparse_rows * size_t(context));
        // Index scoring, selection and attention execute in order on s(). Reuse the
        // attention partials for the per-head score tile, even on the direct Fold path.
        batch->partials = take(sparse_rows * partials_per_row);
        batch->index_tile_keys = int(std::min<size_t>(65536, partials_per_row / cfg.index_heads));
        batch->positions = reinterpret_cast<int *>(take(sparse_rows * cfg.index_top));
        if (draft) { batch->hidden = take((size_t(batch_size) + 1) * e); batch->draft_tokens.alloc(size_t(batch_size) * e); }
        auto * qptr = reinterpret_cast<uint8_t *>(next);
        batch->q_latent = qptr;
        qptr += size_t(batch_size) * q8_bytes((cfg.latent + 31) / 32 * 32);
        batch->quant = qptr;
        fprintf(stderr, "NemoChonk prompt workspace: %zu B, chunk=%d\n", bytes, batch_size);
        return true;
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
        convolve_rows_par<<<dim3(grid(cfg.conv_channels()), nt), block, 0, s()>>>(
            b.work[2], b.work[3], b.work[4], d*h, 3*d*h, 3*v*h,
            w.ssm_conv1d, cache.history, b.work[8]);
        convolve_history_save<<<grid(cfg.conv_channels()), block, 0, s()>>>(
            b.work[2], b.work[3], b.work[4], d*h, 3*d*h, 3*v*h,
            cache.history, nt);
        gdp<<<dim3(h, v), d, 0, s()>>>(cache.state, b.work[8], b.work[5], b.work[6], w.ssm_a,
                                      w.ssm_dt_bias, cfg.decay_min, b.work[7], b.work[9], h, nt);
        gdp_norm_scale<<<dim3(h, nt), v, 0, s()>>>(b.work[9], w.ssm_norm, cfg.rms_eps, h);
        batch_mv(w.attn_output, b.work[9], x, nt);
    }

    void batch_attend(const LayerWeights & w, LayerMemory & cache, int nt, int layer_idx = -1, int pos_l = -1) {
        auto & b = *batch;
        const int d = cfg.head_dim, index = cfg.index_dim;
        const int p0 = (pos_l >= 0) ? pos_l : pos;
        auto * x = b.work[0];
        const bool use_fold = kv_fold_ && layer_idx >= 0 && layer_idx < int(fold_kv.size()) && fold_kv[layer_idx];
        const FoldKvLayout fold_lay{size_t(d), size_t(128)};
        FoldTileView tile{};
        if (use_fold) {
            const size_t bytes=size_t(nt+FOLD_HOT_RING_CAP)*d*sizeof(__half);
            fold_reserve(fold_k_buf,bytes);
            fold_reserve(fold_v_buf,bytes);
            tile=fold_kv[layer_idx]->begin_prefill(fold_k_buf.as<__half>(),fold_v_buf.as<__half>(),
                                                   cache.k,cache.v,p0,s(),fold_lay,fold_lay);
        }
        __half *k_lin=use_fold ? fold_k_buf.as<__half>() : cache.k;
        __half *v_lin=use_fold ? fold_v_buf.as<__half>() : cache.v;
        const int dst=use_fold ? tile.prefix : p0;
        batch_project(x, {{w.attn_q, b.work[2]}, {w.attn_k, b.work[3]}, {w.attn_v, b.work[4]},
                          {w.indexer_attn_k, b.work[5]}}, nt);
        norm<<<nt, block, 0, s()>>>(b.work[5], w.indexer_k_norm, w.indexer_k_norm_bias, cfg.index_eps, index);
        put_half<<<grid(size_t(nt)*d), block, 0, s()>>>(b.work[3], k_lin + size_t(dst)*d, nt*d);
        put_half<<<grid(size_t(nt)*d), block, 0, s()>>>(b.work[4], v_lin + size_t(dst)*d, nt*d);
        put_half<<<grid(size_t(nt)*index), block, 0, s()>>>(b.work[5], cache.idx + size_t(p0)*index, nt*index);
        const int dense = std::clamp(cfg.index_top - p0, 0, nt);
        if (dense && use_fold)
            tile.attend(b.work[2],b.work[6],dense,cfg.heads,1,d,1.f/std::sqrt(float(d)),s());
        else if (dense) b.gemm.attn(b.work[2], k_lin, v_lin, nullptr, b.work[6], dense, p0,
                               cfg.heads, 1, d, 1.0f / std::sqrt(float(d)));
        if (dense < nt) {
            batch_mv(w.indexer_proj, x, b.work[7], nt);
            norm<<<nt, block, 0, s()>>>(x, w.indexer_q_norm, w.indexer_q_norm_bias, cfg.index_eps, cfg.width);
            batch_mv(w.indexer_attn_q_b, x, b.work[8], nt);
            for (int off = dense; off < nt; off += sparse_tile) {
                const int sub = std::min(sparse_tile, nt - off);
                const int base = p0 + off, count = base + sub;
                b.gemm.index_scores(
                    b.work[8] + size_t(off) * index * cfg.index_heads,
                    b.work[7] + size_t(off) * cfg.index_heads,
                    cache.idx, b.scores, b.partials, b.index_tile_keys, sub, count, base, cfg.index_heads, index);
                select_keys<<<sub, block, 0, s()>>>(b.scores, b.positions, nullptr, cfg.index_top, base, count, index_nonfinite_dev.as<int>());
                if (use_fold) {
                    const size_t start=size_t(off)*d*cfg.heads;
                    tile.attend(b.work[2]+start,b.work[6]+start,sub,cfg.heads,1,d,1.f/std::sqrt(float(d)),s(),
                                nullptr,nullptr,nullptr,0,0,b.positions,cfg.index_top,off);
                } else launch_nemo_attention(b.work[2] + size_t(off) * d * cfg.heads, k_lin, v_lin, b.positions,
                    b.partials, b.work[6] + size_t(off) * d * cfg.heads, cfg.heads, d, cfg.index_top, nullptr, base, sub, s());
            }
        }
        if (use_fold)
            fold_kv[layer_idx]->ingest_prefill(k_lin,v_lin,cache.k,cache.v,p0,nt,s(),fold_lay,fold_lay);
        batch_mv(w.attn_output, b.work[6], x, nt);
    }

    void batch_ffn(const LayerWeights & w, int layer, int nt) {
        auto & b = *batch;
        auto * x = b.work[0], * tmp = b.work[2];
        if (const int dense = cfg.dense_ff[layer]) {
            batch_mv(w.ffn_up, x, tmp, nt);
            relu_square<<<dim3(grid(dense), nt), block, 0, s()>>>(tmp, dense);
            batch_mv(w.ffn_down, tmp, x, nt);
            return;
        }
        const int h = cfg.expert_ff[layer], l = cfg.latent, top = cfg.active_experts, items = nt*top;
        auto * latent = b.work[4], * routed = b.work[5];
        batch_project(b.work[1], {{w.ffn_gate_inp, b.work[3]}, {w.ffn_latent_down, latent}}, nt);
        route<<<nt, block, 0, s()>>>(b.work[3], w.exp_probs_b_bias, cfg.experts, top,
            cfg.norm_experts, cfg.bias_on_logits, cfg.expert_scale, b.ids, b.route_weights);
        const int up_mmq = mv_mmq_cols(*w.ffn_up_exps), down_mmq = mv_mmq_cols(*w.ffn_down_exps);
        if (up_mmq && down_mmq && cfg.experts <= 1024) {
            const int active_max = std::min(cfg.experts, items);
            const int up_max = items / up_mmq + active_max;
            const int dn_max = items / down_mmq + active_max;
            const int max_padded = items + active_max * 7;
            moe_group_mmq<<<1, 1024, 0, s()>>>(b.ids, items, top, cfg.experts, up_mmq, down_mmq, up_max, dn_max,
                b.inverse, b.src, b.up_tiles, b.down_tiles, b.used);
            quantize_q8_1(latent, b.q_latent, l, nt, s());
            const int q8_ints = int(q8_bytes(l) / sizeof(int));
            gather_q8<<<max_padded, block, 0, s()>>>(b.src, reinterpret_cast<const int *>(b.q_latent),
                                                     reinterpret_cast<int *>(b.quant), b.used, q8_ints);
            if (!mv_mmq_items(*w.ffn_up_exps, reinterpret_cast<const int *>(b.up_tiles), up_max,
                              b.quant, l / 32, b.up, h, s()))
                throw std::runtime_error("NemoChonk MMQ expert up refused");
            relu_square_q8_used<<<grid(size_t(max_padded) * h), block, 0, s()>>>(
                b.up, reinterpret_cast<NemoQ8 *>(b.quant), h, b.used);
            if (!mv_mmq_items(*w.ffn_down_exps, reinterpret_cast<const int *>(b.down_tiles), dn_max,
                              b.quant, h / 32, b.down, l, s()))
                throw std::runtime_error("NemoChonk MMQ expert down refused");
        } else {
            const int up_tile = mv_q8_items_nt(*w.ffn_up_exps), down_tile = mv_q8_items_nt(*w.ffn_down_exps);
            const int width = (up_tile && down_tile) ? std::lcm(up_tile, down_tile) : 0;
            if (!up_tile || !down_tile || width > 8)
                throw std::runtime_error("NemoChonk batched experts require supported v4 items");
            const int max_padded = batch_size * top + std::min(cfg.experts, batch_size * top) * 7;
            const int max_n = std::min(max_padded, ((items + std::min(cfg.experts, items) * (width - 1)) / width) * width);
            group_expert_tiles<<<1, block, 0, s()>>>(b.ids, items, cfg.experts, top, width, up_tile, down_tile, max_n,
                                                     b.inverse, b.src, b.up_tiles, b.down_tiles, b.used);
            quantize_q8_1(latent, b.q_latent, l, nt, s());
            const int q8_ints = int(q8_bytes(l) / sizeof(int));
            gather_q8<<<max_n, block, 0, s()>>>(b.src, reinterpret_cast<const int *>(b.q_latent),
                                                reinterpret_cast<int *>(b.quant), b.used, q8_ints);
            if (!mv_q8_items(*w.ffn_up_exps, reinterpret_cast<const int *>(b.up_tiles), max_n / up_tile,
                             b.quant, l / 32, b.up, h, s()))
                throw std::runtime_error("NemoChonk batched expert up layout refused");
            relu_square_q8_used<<<grid(size_t(max_n) * h), block, 0, s()>>>(
                b.up, reinterpret_cast<NemoQ8 *>(b.quant), h, b.used);
            if (!mv_q8_items(*w.ffn_down_exps, reinterpret_cast<const int *>(b.down_tiles), max_n / down_tile,
                             b.quant, h / 32, b.down, l, s()))
                throw std::runtime_error("NemoChonk batched expert down layout refused");
        }
        ungroup_experts<<<dim3(grid(l), nt), block, 0, s()>>>(b.down, b.inverse, b.route_weights, latent, l, top);
        norm<<<nt, block, 0, s()>>>(latent, w.ffn_routed_norm, nullptr, cfg.rms_eps, l);
        batch_mv(w.ffn_latent_up, latent, routed, nt);
        batch_mv(w.ffn_up_shexp, x, tmp, nt);
        relu_square<<<dim3(grid(h), nt), block, 0, s()>>>(tmp, h);
        batch_mv(w.ffn_down_shexp, tmp, x, nt);
        combine<false><<<dim3(grid(cfg.width), nt), block, 0, s()>>>(x, routed, cfg.width);
    }

    void forward_chunk(const int32_t * ids, int nt, bool score_last) {
        auto & b = *batch;
        const int e = cfg.width;
        const bool check_index = pos + nt > cfg.index_top;
        if (check_index) G9_CK(hipMemsetAsync(index_nonfinite_dev.p, 0, sizeof(int), s()));
        for (int t = 0; t < nt; ++t) embedding_row(ids[t], b.tokens.data + size_t(t) * e);
        auto * x = b.work[0];
        G9_CK(hipMemcpyAsync(x, b.tokens.data, size_t(nt)*e*sizeof(float), hipMemcpyHostToDevice, s()));
        b.gemm.begin();
        replicate<<<dim3(grid(e), nt), block, 0, s()>>>(x, b.streams, e);
        const bool slim_on = kv_fold_ && !draft && fold_kv_slim_enabled();
        if (slim_on && (int) slim_past.size() != cfg.layers) slim_past.assign(cfg.layers, pos);
        const bool do_slim = slim_on && nt >= 256;
        const int slim_start = fold_kv_slim_start_layer(cfg.layers);
        int nt_cur = nt;
        auto read_rows = [&](const float * hc, const float * weight, float * y) {
            weighted_read<<<dim3(grid(e), nt_cur), block, 0, s()>>>(b.streams, hc, y, e);
            norm<<<nt_cur, block, 0, s()>>>(y, weight, nullptr, cfg.rms_eps, e);
        };
        auto write_rows = [&](const HyperWeights & w) {
            weighted_write<<<dim3(grid(e), nt_cur), block, 0, s()>>>(b.streams, x, w.write, w.mix, e);
        };
        for (int i = 0; i < cfg.layers; ++i) {
            if (do_slim && i == slim_start) {
                nt_cur = fold_kv_slim_compact(b.streams, b.streams, nt_cur, 3 * e, pos,
                                              fold_kv_slim_keep_ratio(), s());
            }
            const auto & w = layer_weights[i];
            read_rows(w.attn.read, w.attn_norm, x);
            if (cfg.expert_ff[i]) read_rows(w.hc_moe_read, w.ffn_pre_exp_norm, b.work[1]);
            if (cfg.kv_heads[i]) batch_attend(w, layers[i], nt_cur, i, slim_on ? slim_past[i] : pos);
            else batch_recurrent(w, layers[i], nt_cur);
            write_rows(w.attn);
            if (cfg.dense_ff[i] || cfg.expert_ff[i]) {
                read_rows(w.ffn.read, w.ffn_norm, x);
                batch_ffn(w, i, nt_cur);
                write_rows(w.ffn);
            }
            if (slim_on) slim_past[i] += nt_cur;
        }
        if (draft) {   // every row's output: the head pairs each with the token after it
            G9_CK(hipMemcpyAsync(b.hidden, work[0], e*sizeof(float), hipMemcpyDeviceToDevice, s()));
            read_rows(head_read, output_norm, b.hidden + e);
            G9_CK(hipMemcpyAsync(work[0], b.hidden + size_t(nt_cur)*e, e*sizeof(float), hipMemcpyDeviceToDevice, s()));
            const int first = pos == 0;   // the first token of all has none before it
            if (nt_cur > first) draft->ingest(ids + first, nt_cur - first, b.hidden + size_t(first)*e, b, s());
        } else if (score_last) {
            weighted_read<<<grid(e), block, 0, s()>>>(b.streams + size_t(nt_cur - 1) * 3 * e, head_read, work[0], e);
            norm<<<1, block, 0, s()>>>(work[0], output_norm, nullptr, cfg.rms_eps, e);
        }
        if (score_last) {
            mv(head, work[0], output);
            G9_CK(hipMemcpyAsync(logits.data(), output, logits.size()*sizeof(float), hipMemcpyDeviceToHost, s()));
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
                mtp_argmax<<<1, block, 0, s()>>>(output, cfg.vocab, route_ids);
            }
        };
        if (DGraphs::enabled())
            graphs.launch(DGraphs::key(1, (limit << 2) | (int(sparse) << 1) | int(score)), s(), run);
        else run();
        if (score) G9_CK(hipMemcpyAsync(winners.data, route_ids, sizeof(int), hipMemcpyDeviceToHost, s()));
        if (sparse)
            G9_CK(hipMemcpyAsync(index_nonfinite_host.data, index_nonfinite_dev.p, sizeof(int), hipMemcpyDeviceToHost, s()));
        G9_CK(hipGetLastError());
        G9_CK(hipStreamSynchronize(s()));
        if (sparse && *index_nonfinite_host.data)
            throw std::runtime_error("NemoChonk indexer produced a non-finite score");
        ++pos;
        if (score && winners.data[0] < 0) throw std::runtime_error("NemoChonk draft produced non-finite logits");
        return score ? winners.data[0] : -1;
    }

    void step(int32_t id, bool want_logits) {
        const int e = cfg.width;
        if (draft && pos) draft->predict(id, work[0], false);
        embedding(id);
        const bool sparse = pos >= cfg.index_top;
        if (sparse) G9_CK(hipMemsetAsync(index_nonfinite_dev.p, 0, sizeof(int), s()));
        step_params.set(s(), 0, id, pos);
        const int limit = std::min(cfg.index_top, pos < 32 ? 32 : pos < 128 ? 128 : pos < 512 ? 512 : cfg.index_top);
        auto run = [&] {
            if ((int) slim_past.size() != cfg.layers) slim_past.assign(cfg.layers, pos);
            replicate<<<grid(e), block, 0, s()>>>(work[0], streams, e);
            for (int i = 0; i < cfg.layers; ++i) {
                const auto & w = layer_weights[i];
                read(w.attn.read, w.attn_norm, work[0]);
                if (cfg.expert_ff[i]) read(w.hc_moe_read, w.ffn_pre_exp_norm, work[1]);
                if (cfg.kv_heads[i]) attend(w, layers[i], sparse, limit, i);
                else recurrent(w, layers[i]);
                write(w.attn, work[0]);
                if (cfg.dense_ff[i] || cfg.expert_ff[i]) {
                    read(w.ffn.read, w.ffn_norm, work[0]);
                    ffn(w, i);
                    write(w.ffn, work[0]);
                }
                slim_past[i] += 1;
            }
            if (want_logits || draft) read(head_read, output_norm, work[0]);
            if (want_logits) mv(head, work[0], output);
        };
        if (want_logits && !kv_fold_ && DGraphs::enabled())
            graphs.launch(DGraphs::key(1, (limit << 2) | (int(sparse) << 1) | int(bool(draft))), s(), run);
        else run();
        if (want_logits) {
            G9_CK(hipMemcpyAsync(logits.data(), output, logits.size() * sizeof(float), hipMemcpyDeviceToHost, s()));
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

NemoChonk::NemoChonk(const GGUFFile & file, int context, const std::string & draft, bool kv_fold)
    : impl_(std::make_unique<Impl>(file, context, false, kv_fold)) { impl_->attach(draft); }
NemoChonk::~NemoChonk() = default;
void NemoChonk::save_prompt() { impl_->save_prompt(); }
const std::vector<float> & NemoChonk::restore_prompt() { return impl_->restore_prompt(); }
void NemoChonk::reset() { impl_->reset(); }
const std::vector<float> & NemoChonk::prefill(const std::vector<int32_t> & tokens) { return impl_->prefill(tokens); }
const std::vector<float> & NemoChonk::forward_tokens(const int32_t * ids, size_t n, float * all_logits) {
    return impl_->forward_tokens(ids, n, all_logits);
}
const std::vector<float> & NemoChonk::decode(int32_t token) { return impl_->decode(token); }
int NemoChonk::chunk() const { return impl_->chunk(); }
const std::vector<float> & NemoChonk::read(const int32_t * ids, int n, bool logits) { return impl_->read(ids, n, logits); }
void NemoChonk::resume(int n) { impl_->resume(n); }
int NemoChonk::n_past() const { return impl_->n_past(); }
std::vector<StateRegion> NemoChonk::state_regions() const { return impl_->state_regions(); }
hipStream_t NemoChonk::stream() const { return impl_->stream_handle(); }
int32_t NemoChonk::verify(int32_t committed, NemoMtpStats & stats, int32_t top[2]) { return impl_->verify(committed, stats, top); }
void NemoChonk::settle(bool kept, NemoMtpStats & stats) { impl_->settle(kept, stats); }
void NemoChonk::pair_logits(int row, float * dst) { impl_->pair_logits(row, dst); }

size_t NemoChonk::Impl::batch_bytes(const NemoChonkConfig & cfg, int context, bool with_draft, int chunk_size) {
    const size_t n = cfg.scratch_width(), e = cfg.width, top = cfg.active_experts;
    // Padded expert tiles (up to width=8) eliminate per-layer host syncs and separate tail launches.
    const size_t items_max = size_t(chunk_size) * top;
    const size_t max_padded = items_max + std::min<size_t>(cfg.experts, items_max) * 7;
    const size_t sparse_rows = std::min(size_t(chunk_size), size_t(sparse_tile));
    const size_t partials_per_row = size_t(cfg.heads) * ((cfg.index_top + attention_tile - 1) / attention_tile) *
                                    (cfg.head_dim + 2);
    const size_t floats = (with_draft ? (size_t(chunk_size) + 1) * e : 0) +
                          size_t(chunk_size) * (10 * n + 3 * e + top) +
                          sparse_rows * (size_t(context) + partials_per_row) +
                          max_padded * (cfg.latent + cfg.max_ff());
    const size_t integers = 2 * items_max + max_padded + 2 + 4 * max_padded + sparse_rows * cfg.index_top;
    const size_t qbytes = size_t(chunk_size) * q8_bytes((cfg.latent + 31) / 32 * 32) +
                          max_padded * q8_bytes((std::max(cfg.latent, cfg.max_ff()) + 31) / 32 * 32);
    const size_t bytes = floats * sizeof(float) + integers * sizeof(int) + qbytes;
    return bytes;
}

FitPlan NemoChonk::fit(const GGUFFile & file, const NemoChonkConfig & cfg, const std::string & draft, bool card, bool kv_fold) {
    const bool use_fold = kv_fold || fold_kv_enabled(0);
    const auto trunk = fit_nemochonk(file, cfg, use_fold);
    FitPlan p;
    p.weights = trunk.weights;
    p.per_token = trunk.cache_per_token + Impl::sparse_tile * sizeof(float);   // and a sparse tile's index scores
    p.per_slot = trunk.state;
    p.fixed = trunk.scratch + Impl::batch_bytes(cfg, 0, !draft.empty(), min_chunk) + Impl::gemm_reserve + NemoChonkFit::reserve;   // 512 MB: the GEMM's
    if (!draft.empty()) {
        GGUFFile side;
        side.open(draft);
        const auto c = load_nemochonk_config(side);
        const auto head = fit_nemochonk(side, c);
        const size_t n = cfg.scratch_width(), top = cfg.active_experts;
        p.weights += head.weights;
        p.per_token += head.cache_per_token;
        // the head's buffers and the pair pass (prepare_pair); its reserve is the one above
        p.fixed += head.state + head.scratch + trunk.state + 2 * sizeof(float) * (10*n + cfg.streams*cfg.width + cfg.vocab +
                   top*(cfg.max_ff() + cfg.latent + 2)) + 2*top*q8_bytes((n+31)/32*32);
        // MTP attach() also copies quantized trunk/head embedding tables onto the GPU (Q8_0 / Q4_K).
        if (const auto * emb = file.find("token_embd.weight")) {
            if (emb->type == GGML_TYPE_Q8_0 || emb->type == GGML_TYPE_Q4_K) p.fixed += emb->nbytes;
        }
        if (const auto * emb = side.find("token_embd.weight")) {
            if (emb->type == GGML_TYPE_Q8_0 || emb->type == GGML_TYPE_Q4_K) p.fixed += emb->nbytes;
        }
    }
    if (card) { p.free = device_free_bytes(); p.total = device_total_bytes(); }
    return p;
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

// FP16-exact inputs keep this test independent of the GEMM reduction order.
void test_index_tiles(int count, int nt, int tile_keys) {
    constexpr int heads = 4, dim = 128;
    const int base = count - nt;
    const size_t tile_floats = size_t(nt) * heads * tile_keys;
    std::vector<float> q(nt * heads * dim, 0.f), weights(nt * heads);
    for (int t = 0; t < nt; ++t) {
        for (int h = 0; h < heads; ++h) {
            q[(t * heads + h) * dim + h] = float(1 + (t + h) % 3);
            weights[t * heads + h] = (h & 1 ? -0.25f : 0.5f) * (1 + t % 5);
        }
    }
    // Include the absolute position in the data so stale tiles cannot pass.
    auto key = [](int p, int h) { return float((p * (h+1) + 7*h) % 101 - 50); };
    std::vector<__half> keys(size_t(count) * dim, __float2half(0.f));
    for (int pos = 0; pos < count; ++pos)
        for (int h = 0; h < heads; ++h) keys[size_t(pos) * dim + h] = __float2half(key(pos,h));
    auto dq = upload_f32(q), dw = upload_f32(weights);
    DevBuf dk(keys.size() * sizeof(__half)), output(size_t(nt) * count * sizeof(float));
    DevBuf scratch((tile_floats + 16) * sizeof(float));
    G9_CK(hipMemcpy(dk.p, keys.data(), dk.n, hipMemcpyHostToDevice));
    G9_CK(hipMemset(scratch.p, 0xFF, scratch.n));
    G9_CK(hipMemset(output.p, 0xFF, output.n));
    Gemm gemm(nullptr);
    gemm.index_scores(dq.as<float>(), dw.as<float>(), dk.p, output.as<float>(),
                      scratch.as<float>(), tile_keys, nt, count, base, heads, dim);
    G9_CK(hipGetLastError());
    const auto scores = fetch_f32(output);
    const float scale = 1.f / std::sqrt(float(dim * heads));
    for (int t = 0; t < nt; ++t) {
        for (int pos = 0; pos < count; ++pos) {
            const float got = scores[size_t(t)*count + pos];
            if (pos > base+t) {
                if (!std::isnan(got)) throw std::runtime_error("index tile overwrote masked position");
                continue;
            }
            float sum = 0;
            for (int h = 0; h < heads; ++h)
                sum += std::max(0.f, q[(t*heads+h)*dim+h] * key(pos,h)) * weights[t*heads+h];
            if (!std::isfinite(got) || std::abs(got-sum*scale) > 2e-5f)
                throw std::runtime_error("index tile score differs at position " + std::to_string(pos));
        }
    }
    float guard[16];
    G9_CK(hipMemcpy(guard, scratch.as<float>()+tile_floats, sizeof(guard), hipMemcpyDeviceToHost));
    for (float v : guard) if (!std::isnan(v)) throw std::runtime_error("index tile scratch overflow");
    printf("PASS index tiles count=%d nt=%d tile=%d scratch=%zu bytes\n",
           count, nt, tile_keys, tile_floats * sizeof(float));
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
    launch_nemo_attention(dev_q.as<float>(), kh.as<__half>(), vh.as<__half>(),
        selection.as<int>(), partials.as<float>(), out.as<float>(), heads, d, top, nullptr, rows - 1, 1, nullptr);
    G9_CK(hipGetLastError());
    compare("indexed MQA keys", fetch_f32(out), values);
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
    test_index_tiles(1033, 17, 257);
    test_index_tiles(1048576, 64, 65536);
    test_indexed_attention(11, 5);
    test_indexed_attention(8192, 2048);
    test_indexed_attention(16384, 2048);
    test_route();
    test_activation();
}

} // namespace g9
