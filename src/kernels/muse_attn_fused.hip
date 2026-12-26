#include "muse_attn_fused.h"
#include <hip/hip_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <algorithm>

namespace g9 {
namespace {
__device__ inline float read_plane(MusePlane p, int64_t i) {
    if (!p.scales) return __half2float(static_cast<const __half *>(p.data)[i]);
    const float s = __half2float(static_cast<const __half *>(p.scales)[i / 32]);
    return __half2float(__float2half(s * static_cast<const signed char *>(p.data)[i]));
}

__device__ inline float gated(float x, const float * gate, int64_t i) {
    return gate ? x * (1.0f / (1.0f + expf(-gate[i]))) : x;
}

// Four wave64s per group. A 16-lane subgroup owns one query head.
// Each lane computes one score and keeps eight output dimensions per row.
// Padding rotates the banks for reads down a column of the K tile.
using Pair = _Float16 __attribute__((ext_vector_type(2)));
template<int R>
__global__ void __launch_bounds__(256) online(const float * q, MusePlane k, MusePlane v,
        const float * gate, float * out, int rows, int prefix, int win, float * partial) {
    __shared__ float queries[R*16][129], keys[16][129];
    __shared__ Pair values[16][64];
    const int t = threadIdx.x, lane = t % 16, h = blockIdx.y * 16 + t / 16;
    const int row = blockIdx.x * R, first = max(0, win ? prefix + row + 1 - win : 0);
    const int end = prefix + min(rows, row + R);
    const int start = first + (end - first) * int(blockIdx.z) / int(gridDim.z);
    const int stop = first + (end - first) * int(blockIdx.z + 1) / int(gridDim.z);
    float m[R], l[R] = {}, acc[R][8] = {};
    #pragma unroll
    for (int r = 0; r < R; ++r) m[r] = -INFINITY;
    for (int i = t; i < R*16*64; i += 256) {
        const int a = i/64, d = i%64;
        const int64_t head = int64_t(min(rows-1,row+a/16))*32 + blockIdx.y*16 + a%16;
        float2 x = reinterpret_cast<const float2 *>(q)[head*64+d];
        queries[a][2*d] = __half2float(__float2half(x.x));
        queries[a][2*d+1] = __half2float(__float2half(x.y));
    }
    for (int base = start; base < stop; base += 16) {
        __syncthreads();
        const int a = t/16, col = lane*4;
        const int64_t idx = int64_t(base+a)*256 + blockIdx.y*128 + col*2;
        Pair key[4] = {}, val[4] = {};
        if (base+a < stop) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t d = idx + 2*j;
                key[j] = Pair{(_Float16)read_plane(k,d),(_Float16)read_plane(k,d+1)};
                val[j] = Pair{(_Float16)read_plane(v,d),(_Float16)read_plane(v,d+1)};
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            keys[a][2*(col+j)] = float(key[j].x);
            keys[a][2*(col+j)+1] = float(key[j].y);
            values[a][col+j] = val[j];
        }
        __syncthreads();
        float dot[R] = {};
        // Round Q/K once to binary16, then accumulate scalar products in
        // dimension order. Paired dot products changed mixed-KV greedy IDs.
        #pragma unroll 16
        for (int j = 0; j < 128; ++j) {
            float x = keys[lane][j];
            #pragma unroll
            for (int r = 0; r < R; ++r)
                dot[r] = fmaf(queries[r*16+t/16][j],x,dot[r]);
        }
        float prob[R] = {};
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int key = base + lane, nv = prefix + row + r + 1;
            const bool valid = key < stop && key < nv && (!win || key >= nv-win);
            const float s = valid ? dot[r] * 0.08838834764831845f : -INFINITY;
            float mx = fmaxf(s,m[r]);
            #pragma unroll
            for (int d = 8; d; d >>= 1) mx = fmaxf(mx,__shfl_xor(mx,d,16));
            if (mx == -INFINITY) continue;
            const float keep = expf(m[r]-mx);
            const float p = valid ? expf(s-mx) : 0;
            float sum = p;
            #pragma unroll
            for (int d = 8; d; d >>= 1) sum += __shfl_xor(sum,d,16);
            l[r] = l[r]*keep + sum;
            m[r] = mx;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][j] *= keep;
            prob[r] = p;
        }
        #pragma unroll 4
        for (int u = 0; u < 16; ++u) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                Pair x = values[u][lane*4+j];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    float w = __shfl(prob[r],u,16);
                    acc[r][2*j] = fmaf(w,float(x.x),acc[r][2*j]);
                    acc[r][2*j+1] = fmaf(w,float(x.y),acc[r][2*j+1]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row+r >= rows) continue;
        const int64_t head = int64_t(row+r)*32 + h;
        if (gridDim.z > 1) {
            const int64_t off = (head * int64_t(gridDim.z) + int64_t(blockIdx.z)) * 130;
            if (lane == 0) {
                partial[off+128] = m[r];
                partial[off+129] = l[r];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane*8+j;
                partial[off+d] = acc[r][j];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane*8+j;
                const int64_t i = head*128 + d;
                out[i] = gated(acc[r][j]/l[r],gate,i);
            }
        }
    }
}

// Bounded split-K for small batches. Each split has its own softmax
// origin, so convert to the common maximum before normalizing.
__global__ void merge(const float * partial, int n, const float * gate, float * out) {
    const int64_t i = int64_t(blockIdx.x)*128 + threadIdx.x;
    const float * src = partial + int64_t(blockIdx.x)*int64_t(n)*130;
    float m = -INFINITY, l = 0, a = 0;
    for (int j = 0; j < n; ++j) m = fmaxf(m,src[j*130+128]);
    for (int j = 0; j < n; ++j) {
        float w = expf(src[j*130+128]-m);
        l += w*src[j*130+129];
        a += w*src[j*130+threadIdx.x];
    }
    out[i] = gated(a/l,gate,i);
}
void check() {
    auto e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
}
void muse_attn_fused(hipStream_t st, const float * q, MusePlane k, MusePlane v,
                     const float * gate, float * out, int rows, int prefix, int win, float * scratch) {
    if (!q || !k.data || !v.data || !out || !scratch || rows < 1 || rows > 524288 ||
        prefix < 0 || prefix > 524288-rows || win < 0 || (k.scales && !v.scales))
        throw std::invalid_argument("invalid Muse attention geometry or plane");
    int visible = win ? std::min(win,prefix+1) : prefix+1;
    int n = std::max(1,std::min(128/rows, (visible+31)/32));
    if (rows == 1)
        online<1><<<dim3(rows,2,n),256,0,st>>>(q,k,v,gate,out,rows,prefix,win,scratch);
    else
        online<2><<<dim3((rows+1)/2,2,n),256,0,st>>>(q,k,v,gate,out,rows,prefix,win,scratch);
    check();
    if (n > 1) {
        merge<<<rows*32,128,0,st>>>(scratch,n,gate,out);
        check();
    }
}
}
