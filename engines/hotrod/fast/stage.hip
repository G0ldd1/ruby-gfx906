#include <chrono>
#include <stdexcept>
// G9_R27_HC: two stream-ordered stages for the Qwen4 inject mixer.
// Only inject launches come here. No cross-TU device references or RDC.
#include "device.h"
#include "mv.h"
#include <hip/hip_fp16.h>
#include <cmath>

namespace g9 {
struct block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36 && Q8_BYTES == 36 && QK8 == 32);
#define Q4_HC_Q8_ONLY
#include "qwen4_dec.inc"
#undef Q4_HC_Q8_ONLY
#include "qwen4_r27_asm.inc"


// Scheduling boundary only. The compiler tracks the C++ loads and drains
// them at actual workgroup barriers, as required on gfx906.
static __device__ __forceinline__ void r27_issue() {
    __asm__ volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

static __device__ __forceinline__ void r27_read8(const float * p, float (&v)[8]) {
    const float4 * f = (const float4 *) p;
    const float4 a = f[0], b = f[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// Match roundf(y/d), including negative ties. z is the original binary32
// quotient. Doubling is exact in this range. Odd trunc(2*z) rounds away
// from zero. The zero block uses divisor 1, avoiding eight EXEC toggles.
static __device__ __forceinline__ int r27_q(float y, float divisor) {
    const float z = y / divisor;
    const int n = (int) (z + z);
    return (n + 1 + (n >> 31)) >> 1;
}

// These two LDS rows only feed q8v4_dot. It reads d and qs, never d*sum.
// The external qo still gets both halfwords from the original q8_1_store_f.
static __device__ __forceinline__ void r27_store8(const float (&y)[8], block_q8_1 * row, unsigned tid) {
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(y[k]));
    m = fmaxf(m, __int_as_float(q4_dppi<0xB1>(__float_as_int(m))));
    m = fmaxf(m, __int_as_float(q4_dppi<0x4E>(__float_as_int(m))));
    const float d = m / 127.0f, divisor = m == 0.0f ? 1.0f : d;
    block_q8_1 & q = row[tid / 4];
    uint32_t * dst = (uint32_t *) q.qs + 2 * (tid % 4);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t pk = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) pk |= (uint32_t)(uint8_t)r27_q(y[4*j+k], divisor) << (8*k);
        dst[j] = pk;
    }
    if (tid % 4 == 0) q.ds = make_half2(d, 0.0f);
}

static __device__ __forceinline__ void r27_store1(float y, block_q8_1 * row, unsigned tid) {
    const float m = q4_max32(fabsf(y)), d = m / 127.0f;
    block_q8_1 & q = row[tid / 32];
    q.qs[tid % 32] = (int8_t) r27_q(y, m == 0.0f ? 1.0f : d);
    if (tid % 32 == 0) q.ds = make_half2(d, 0.0f);
}

// Retire a superblock across all columns before reusing its weight registers.
// Keep each column's two dot4s per FMA and its exact original j,h order.
template <int NT, int NB>
static __device__ __forceinline__ void r27_dot(const uint32_t (&words)[17], const block_q8_1 (&y)[NT][NB],
        unsigned js, float (&acc)[NT]) {
    // every column's 72 bytes in one go, then the arithmetic without a stop
    typedef uint32_t u2 __attribute__((ext_vector_type(2)));
    int yy[NT][18];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const u2 * p = (const u2 *) (y[t] + 2 * js);
#pragma unroll
        for (int i = 0; i < 9; ++i) { const u2 v = p[i]; yy[t][2*i] = v.x; yy[t][2*i+1] = v.y; }
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        q8v4_dot(words, yy[t], acc[t]);
        __asm__ volatile("" : "+v"(acc[t]));
    }
}

template <int NT, bool Produce>
__global__ void __launch_bounds__(256, 1) k_q4_r27_hc(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    static_assert(NT >= 1 && NT <= 3 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    constexpr unsigned NL = 260, PS = NT * NL;
    const unsigned tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64, b = blockIdx.x;
    if constexpr (Produce) {
        const bool tail = b >= 48, live = !tail || lane < 12;
        const unsigned s = tail ? b - 48 : b / 12, rg = tail ? 4 : b % 4;
        const unsigned split = b / 4 % 3, p = tail ? lane / 4 : split, r = tail ? lane % 4 : lane;
        const unsigned js = p * 4 + wave;
        __shared__ float sh[NT][4], red[NT][4][64];
        __shared__ alignas(8) block_q8_1 yq[NT][Q4_E / 32];

        float x[NT][8], wv[8], bias[NT][8], z[NT], ss[NT];
        r27_read8(w + s * Q4_E + 8 * tid, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) r27_read8(R + (4*t+s)*Q4_E + 8*tid, x[t]);
        if (bo) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                z[t] = inj[4*t+s];
                r27_read8(bo + t*Q4_E + 8*tid, bias[t]);
            }
            r27_issue();
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float wi = 2.0f * (1.0f / (1.0f + expf(-z[t])));
#pragma unroll
                for (int k = 0; k < 8; ++k) x[t][k] = fmaf(wi, bias[t][k], x[t][k]);
            }
        }
        r27_sums(x, (lane ^ 32u) * 4, ss);
        if (!lane) {
#pragma unroll
            for (int t = 0; t < NT; ++t) sh[t][wave] = ss[t];
        }
        __syncthreads();

        // No more than 34 weight words across the expensive divides. At
        // width 3 wait until x[0] dies before introducing the second bank.
        const uint8_t * base = Wd + (size_t) rg * rg_bytes;
        uint32_t wd[3][17];
        if (live) {
            q8v4_load(base + (s*32 + js)*4352, r, wd[0]);
            if constexpr (NT < 3) q8v4_load(base + (s*32 + js + 12)*4352, r, wd[1]);
        }
        r27_issue();
        // One wave covers 8 superblocks, i.e. two consecutive sets of
        // four. Their split IDs are (2*wave + {0,1}) % 3. Tail needs all.
        const bool needed = tail || split != (2*wave + 2) % 3;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) sum += sh[t][k];
            const float sc = rsqrtf(fmaf(sum, 1.0f / Q4_E, eps));
            if (!tail && b % 12 == 0 && !tid) scb[t * 4 + s] = sc;
            if (needed) {
                float y[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = sc * x[t][k] * wv[k];
                r27_store8(y, yq[t], tid);
            }
            if constexpr (NT == 3) {
                if (t == 0) {
                    r27_issue();
                    if (live) q8v4_load(base + (s*32 + js + 12)*4352, r, wd[1]);
                    r27_issue();
                }
            }
        }
        __syncthreads();
        if (live) {
            if (p < 2) q8v4_load(base + (s*32 + js + 24)*4352, r, wd[2]);
            r27_issue();
            float acc[NT] = {};
            r27_dot(wd[0], yq, js, acc);
            r27_dot(wd[1], yq, js+12, acc);
            if (p < 2) r27_dot(wd[2], yq, js+24, acc);
#pragma unroll
            for (int t = 0; t < NT; ++t) red[t][wave][lane] = acc[t];
        }
        __syncthreads();
        if (wave == 0 && live) {
            const unsigned row = rg * 64 + r;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                part[(3*s+p)*PS + t*NL + row] =
                    ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
        }
        return;
    }

    const unsigned tile = b, c = tile * 64 + lane, off = wave * Q4_E + c;
    const uint8_t * base = Wu + (size_t) (wave * 32 + tile) * rgu_bytes;
    uint32_t wu[4][17];
    q8v4_load(base, lane, wu[0]);
    q8v4_load(base + 4352, lane, wu[1]);
    const float wc = w[off];
    float x[NT], bias[NT], z[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) x[t] = R[t * 4 * Q4_E + off];
    if (bo) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            bias[t] = bo[t * Q4_E + c];
            z[t] = inj[t * 4 + wave];
        }
        r27_issue();
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = fmaf(2.0f * (1.0f / (1.0f + expf(-z[t]))), bias[t], x[t]);
    }
    r27_issue();
    __shared__ alignas(8) block_q8_1 yl[NT][Q4_RK / 32];
    __shared__ float gs[NT][Q4_HC][64];
    float xn[NT], lo[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (bo) R[t * 4 * Q4_E + off] = x[t];
        xn[t] = scb[t * 4 + wave] * x[t] * wc;
    }
    r27_partials(part, tid, lo);
    q8v4_load(base + 2*4352, lane, wu[2]);
    r27_issue();
#pragma unroll
    for (int t = 0; t < NT; ++t) r27_store1(lo[t] / (1.0f + expf(-lo[t])), yl[t], tid);
    __syncthreads();

    float g[NT] = {};
    r27_dot(wu[0], yl, 0, g);
    r27_issue();
    q8v4_load(base + 3*4352, lane, wu[3]);
    r27_issue();
#pragma unroll
    for (int j = 1; j < 4; ++j) r27_dot(wu[j], yl, j, g);
#pragma unroll
    for (int t = 0; t < NT; ++t) gs[t][wave][lane] = xn[t] * (1.0f / (1.0f + expf(-g[t])));
    __syncthreads();
    if (wave < NT) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[wave][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[wave * Q4_E + c] = a;
        q8_1_store_f(a, qo + wave * (Q4_E / 32), c);
    } else if (wave == 3 && tile < NT && lane < Q4_HC) {
        float pv[12], a = 0.0f;
#pragma unroll
        for (int q = 0; q < 12; ++q)
            pv[q] = part[q*PS + tile*NL + Q4_RK + lane];
#pragma unroll
        for (int q = 0; q < 12; ++q) a += pv[q];
        inj_new[tile * Q4_HC + lane] = a * 0.25f;
    }
}

template <int NT, bool Produce>
__global__ void __launch_bounds__(512, 1) k_lab_halfpair(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    static_assert(NT >= 1 && NT <= 3 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    constexpr unsigned NL = 260, PS = NT * NL;
    
    const unsigned halfid=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
    const unsigned tid=threadIdx.x%256, wave=__builtin_amdgcn_readfirstlane(tid/64), lane=tid%64, b=blockIdx.x;
    if constexpr (Produce) {
        const unsigned local=b%7, s=b/7;
        const bool tail=local==6, live=!tail || (!halfid && lane<12);
        const unsigned split=local/2, rg=tail?4:(2*local+halfid)%4;
        const unsigned p=tail?lane/4:split, r=tail?lane%4:lane;
        const unsigned js = p * 4 + wave;
        __shared__ float sh[NT][4], red[2][NT][4][64];
        __shared__ alignas(8) block_q8_1 yq[NT][Q4_E / 32];

        float x[NT][8], wv[8], bias[NT][8], z[NT], ss[NT];
        if(!halfid){
        r27_read8(w + s * Q4_E + 8 * tid, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) r27_read8(R + (4*t+s)*Q4_E + 8*tid, x[t]);
        if (bo) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                z[t] = inj[4*t+s];
                r27_read8(bo + t*Q4_E + 8*tid, bias[t]);
            }
            r27_issue();
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float wi = 2.0f * (1.0f / (1.0f + expf(-z[t])));
#pragma unroll
                for (int k = 0; k < 8; ++k) x[t][k] = fmaf(wi, bias[t][k], x[t][k]);
            }
        }
        r27_sums(x, (lane ^ 32u) * 4, ss);
        if (!lane) {
#pragma unroll
            for (int t = 0; t < NT; ++t) sh[t][wave] = ss[t];
        }
        }
        __syncthreads();

        // No more than 34 weight words across the expensive divides. At
        // width 3 wait until x[0] dies before introducing the second bank.
        const uint8_t * base = Wd + (size_t) rg * rg_bytes;
        uint32_t wd[3][17];
        if (live) {
            q8v4_load(base + (s*32 + js)*4352, r, wd[0]);
            if constexpr (NT < 3) q8v4_load(base + (s*32 + js + 12)*4352, r, wd[1]);
        }
        r27_issue();
        // One wave covers 8 superblocks, i.e. two consecutive sets of
        // four. Their split IDs are (2*wave + {0,1}) % 3. Tail needs all.
        const bool needed = tail || split != (2*wave + 2) % 3;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) sum += sh[t][k];
            const float sc = rsqrtf(fmaf(sum, 1.0f / Q4_E, eps));
            if (!local && !halfid && !tid) scb[t * 4 + s] = sc;
            if (!halfid && needed) {
                float y[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = sc * x[t][k] * wv[k];
                r27_store8(y, yq[t], tid);
            }
            if constexpr (NT == 3) {
                if (t == 0) {
                    r27_issue();
                    if (live) q8v4_load(base + (s*32 + js + 12)*4352, r, wd[1]);
                    r27_issue();
                }
            }
        }
        __syncthreads();
        if (live) {
            if (p < 2) q8v4_load(base + (s*32 + js + 24)*4352, r, wd[2]);
            r27_issue();
            float acc[NT] = {};
            r27_dot(wd[0], yq, js, acc);
            r27_dot(wd[1], yq, js+12, acc);
            if (p < 2) r27_dot(wd[2], yq, js+24, acc);
#pragma unroll
            for (int t = 0; t < NT; ++t) red[halfid][t][wave][lane] = acc[t];
        }
        __syncthreads();
        if (wave == 0 && live) {
            const unsigned row = rg * 64 + r;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                part[(3*s+p)*PS + t*NL + row] =
                    ((red[halfid][t][0][lane] + red[halfid][t][1][lane]) + red[halfid][t][2][lane]) + red[halfid][t][3][lane];
        }
        return;
    }

    const unsigned tile = b, c = tile * 64 + lane, off = wave * Q4_E + c;
    const uint8_t * base = Wu + (size_t) (wave * 32 + tile) * rgu_bytes;

    __shared__ alignas(8) block_q8_1 yl[NT][Q4_RK / 32];
    __shared__ float gs[NT][Q4_HC][64];
    float xn[NT], lo[NT];
    uint32_t wu[4][17];
    if(!halfid){

    q8v4_load(base, lane, wu[0]);
    q8v4_load(base + 4352, lane, wu[1]);
    const float wc = w[off];
    float x[NT], bias[NT], z[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) x[t] = R[t * 4 * Q4_E + off];
    if (bo) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            bias[t] = bo[t * Q4_E + c];
            z[t] = inj[t * 4 + wave];
        }
        r27_issue();
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = fmaf(2.0f * (1.0f / (1.0f + expf(-z[t]))), bias[t], x[t]);
    }
    r27_issue();



#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (bo) R[t * 4 * Q4_E + off] = x[t];
        xn[t] = scb[t * 4 + wave] * x[t] * wc;
    }
    q8v4_load(base + 2*4352, lane, wu[2]);
    r27_issue();
    } else {
    r27_partials(part, tid, lo);

    r27_issue();
#pragma unroll
    for (int t = 0; t < NT; ++t) r27_store1(lo[t] / (1.0f + expf(-lo[t])), yl[t], tid);
    }
    __syncthreads();
    if(!halfid) {
    float g[NT] = {};
    r27_dot(wu[0], yl, 0, g);
    r27_issue();
    q8v4_load(base + 3*4352, lane, wu[3]);
    r27_issue();
#pragma unroll
    for (int j = 1; j < 4; ++j) r27_dot(wu[j], yl, j, g);
#pragma unroll
    for (int t = 0; t < NT; ++t) gs[t][wave][lane] = xn[t] * (1.0f / (1.0f + expf(-g[t])));
    }
    __syncthreads();
    if(halfid)return;
    if (wave < NT) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[wave][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[wave * Q4_E + c] = a;
        q8_1_store_f(a, qo + wave * (Q4_E / 32), c);
    } else if (wave == 3 && tile < NT && lane < Q4_HC) {
        float pv[12], a = 0.0f;
#pragma unroll
        for (int q = 0; q < 12; ++q)
            pv[q] = part[q*PS + tile*NL + Q4_RK + lane];
#pragma unroll
        for (int q = 0; q < 12; ++q) a += pv[q];
        inj_new[tile * Q4_HC + lane] = a * 0.25f;
    }
}

template <int NT>
__global__ void __launch_bounds__(512, 1) k_fuse330(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo, uint32_t *flag330, uint32_t need330) {
    static_assert(NT >= 1 && NT <= 3 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    constexpr unsigned NL = 260, PS = NT * NL;
    
    const unsigned halfid=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
    const unsigned tid=threadIdx.x%256, wave=__builtin_amdgcn_readfirstlane(tid/64), lane=tid%64, b=blockIdx.x<28?blockIdx.x:blockIdx.x-28;
    if(blockIdx.x<28){
        const unsigned local=b%7, s=b/7;
        const bool tail=local==6, live=!tail || (!halfid && lane<12);
        const unsigned split=local/2, rg=tail?4:(2*local+halfid)%4;
        const unsigned p=tail?lane/4:split, r=tail?lane%4:lane;
        const unsigned js = p * 4 + wave;
        __shared__ float sh[NT][4], red[2][NT][4][64];
        __shared__ block_q8_1 yq[NT][Q4_E / 32];

        float x[NT][8], wv[8], bias[NT][8], z[NT], ss[NT];
        if(!halfid){
        r27_read8(w + s * Q4_E + 8 * tid, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) r27_read8(R + (4*t+s)*Q4_E + 8*tid, x[t]);
        if (bo) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                z[t] = inj[4*t+s];
                r27_read8(bo + t*Q4_E + 8*tid, bias[t]);
            }
            r27_issue();
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float wi = 2.0f * (1.0f / (1.0f + expf(-z[t])));
#pragma unroll
                for (int k = 0; k < 8; ++k) x[t][k] = fmaf(wi, bias[t][k], x[t][k]);
            }
        }
        r27_sums(x, (lane ^ 32u) * 4, ss);
        if (!lane) {
#pragma unroll
            for (int t = 0; t < NT; ++t) sh[t][wave] = ss[t];
        }
        }
        __syncthreads();

        // No more than 34 weight words across the expensive divides. At
        // width 3 wait until x[0] dies before introducing the second bank.
        const uint8_t * base = Wd + (size_t) rg * rg_bytes;
        uint32_t wd[3][17];
        if (live) {
            q8v4_load(base + (s*32 + js)*4352, r, wd[0]);
            if constexpr (NT < 3) q8v4_load(base + (s*32 + js + 12)*4352, r, wd[1]);
        }
        r27_issue();
        // One wave covers 8 superblocks, i.e. two consecutive sets of
        // four. Their split IDs are (2*wave + {0,1}) % 3. Tail needs all.
        const bool needed = tail || split != (2*wave + 2) % 3;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) sum += sh[t][k];
            const float sc = rsqrtf(fmaf(sum, 1.0f / Q4_E, eps));
            if (!local && !halfid && !tid) scb[t * 4 + s] = sc;
            if (!halfid && needed) {
                float y[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = sc * x[t][k] * wv[k];
                r27_store8(y, yq[t], tid);
            }
            if constexpr (NT == 3) {
                if (t == 0) {
                    r27_issue();
                    if (live) q8v4_load(base + (s*32 + js + 12)*4352, r, wd[1]);
                    r27_issue();
                }
            }
        }
        __syncthreads();
        if (live) {
            if (p < 2) q8v4_load(base + (s*32 + js + 24)*4352, r, wd[2]);
            r27_issue();
            float acc[NT] = {};
            r27_dot(wd[0], yq, js, acc);
            r27_dot(wd[1], yq, js+12, acc);
            if (p < 2) r27_dot(wd[2], yq, js+24, acc);
#pragma unroll
            for (int t = 0; t < NT; ++t) red[halfid][t][wave][lane] = acc[t];
        }
        __syncthreads();
        if (wave == 0 && live) {
            const unsigned row = rg * 64 + r;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                part[(3*s+p)*PS + t*NL + row] =
                    ((red[halfid][t][0][lane] + red[halfid][t][1][lane]) + red[halfid][t][2][lane]) + red[halfid][t][3][lane];
        }
        __threadfence();if(!wave&&!lane)atomicAdd(flag330,1u);
        return;
    }

    const unsigned tile = b, c = tile * 64 + lane, off = wave * Q4_E + c;
    const uint8_t * base = Wu + (size_t) (wave * 32 + tile) * rgu_bytes;

    __shared__ block_q8_1 yl[NT][Q4_RK / 32];
    __shared__ float gs[NT][Q4_HC][64];
    float xn[NT], lo[NT];
    uint32_t wu[4][17];
    float wc=0,x[NT]={},bias[NT]={},z[NT]={};
    if(!halfid){
    q8v4_load(base, lane, wu[0]);q8v4_load(base + 4352, lane, wu[1]);q8v4_load(base + 2*4352, lane, wu[2]);q8v4_load(base + 3*4352, lane, wu[3]);
    wc = w[off];
    
#pragma unroll
    for (int t = 0; t < NT; ++t) x[t] = R[t * 4 * Q4_E + off];
    if (bo) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            bias[t] = bo[t * Q4_E + c];
            z[t] = inj[t * 4 + wave];
        }
        r27_issue();
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = fmaf(2.0f * (1.0f / (1.0f + expf(-z[t]))), bias[t], x[t]);
    }
    r27_issue();



    }
    if(threadIdx.x==0)while((int)(atomicAdd(flag330,0u)-need330)<0)__asm__ volatile("s_sleep 1");
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if(!halfid){
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (bo) R[t * 4 * Q4_E + off] = x[t];
        xn[t] = scb[t * 4 + wave] * x[t] * wc;
    }
    r27_issue();
    } else {
    r27_partials(part, tid, lo);

    r27_issue();
#pragma unroll
    for (int t = 0; t < NT; ++t) r27_store1(lo[t] / (1.0f + expf(-lo[t])), yl[t], tid);
    }
    __syncthreads();
    if(!halfid) {
    float g[NT] = {};
    r27_dot(wu[0], yl, 0, g);
    r27_issue();
    r27_issue();
#pragma unroll
    for (int j = 1; j < 4; ++j) r27_dot(wu[j], yl, j, g);
#pragma unroll
    for (int t = 0; t < NT; ++t) gs[t][wave][lane] = xn[t] * (1.0f / (1.0f + expf(-g[t])));
    }
    __syncthreads();
    if(halfid)return;
    if (wave < NT) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[wave][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[wave * Q4_E + c] = a;
        q8_1_store_f(a, qo + wave * (Q4_E / 32), c);
    } else if (wave == 3 && tile < NT && lane < Q4_HC) {
        float pv[12], a = 0.0f;
#pragma unroll
        for (int q = 0; q < 12; ++q)
            pv[q] = part[q*PS + tile*NL + Q4_RK + lane];
#pragma unroll
        for (int q = 0; q < 12; ++q) a += pv[q];
        inj_new[tile * Q4_HC + lane] = a * 0.25f;
    }
}

// Two physical waves, each hosting two independent 32-channel groups.
__global__ void __launch_bounds__(128, 3) k_q4_r27_up32(
    const uint8_t *weights, float *residual, const float *bias, const float *inject,
    float *next_inject, const float *norm, const float *part, const float *scale,
    float *output, block_q8_1 *quantized) {
    constexpr unsigned Tile = 32, PackedSuperblock = 68 * 64, Partial = 260;
    const unsigned thread = threadIdx.x, group = thread / Tile, lane = thread % Tile;
    const unsigned channel = blockIdx.x * Tile + lane, offset = group * Q4_E + channel;
    // The two half-tiles address the same native v4 rows. Keeping the
    // 64-row packing lets every other mixer path use this same tensor.
    const uint8_t *base = weights + (group * 32 + blockIdx.x / 2) * 4 * PackedSuperblock;
    const unsigned row = (blockIdx.x % 2) * Tile + lane;
    __shared__ block_q8_1 activation[8];
    __shared__ float products[4][Tile];

    uint32_t words[17];
    const auto read = [&](unsigned chunk) {
        q8v4_load(base + chunk * PackedSuperblock, row, words);
    };
    read(0);
    float x = residual[offset];
    const float coefficient = norm[offset];
    if (bias) {
        const float b = bias[channel], z = inject[group];
        r27_issue();
        x = fmaf(2.0f * (1.0f / (1.0f + expf(-z))), b, x);
        residual[offset] = x;
    }
    const float normalized = scale[group] * x * coefficient;

    float low[1], high[1];
    r27_partials(part, thread, low);
    r27_store1(low[0] / (1.0f + expf(-low[0])), activation, thread);
    r27_partials(part, thread + 128, high);
    r27_store1(high[0] / (1.0f + expf(-high[0])), activation, thread + 128);
    __syncthreads();

    float value = 0.0f;
#pragma unroll
    for (unsigned chunk = 0; chunk < 4; ++chunk) {
        if (chunk != 0) read(chunk);
        q8v4_dot(words, reinterpret_cast<const int *>(activation + 2 * chunk), value);
    }
    products[group][lane] = normalized * (1.0f / (1.0f + expf(-value)));
    __syncthreads();

    if (group == 0) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned g = 0; g < 4; ++g) sum += products[g][lane];
        sum *= 0.25f;
        output[channel] = sum;
        q8_1_store_f(sum, quantized, channel);
    } else if (blockIdx.x == 0 && group == 3 && lane < 4) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned p = 0; p < 12; ++p) sum += part[p * Partial + 256 + lane];
        next_inject[lane] = sum * 0.25f;
    }
}

// Each CTA owns 32 output channels across both verified columns. The producer
// remains ordered on this stream. Both halves independently read its 12 partials.
// Only CTA zero writes the next injection. Each weight row serves both columns.
// This preserves the original producer-to-consumer boundary and argument ABI.
__global__ void __launch_bounds__(128,3) k_q4_w2_r27(
    const uint8_t *,size_t,const uint8_t *Wu,size_t rgu_bytes,float *R,const float *bo,
    const float *inj,float *inj_new,const float *norm,const float *part,const float *scale,
    float,float *xo,block_q8_1 *qo) {
    static_assert(Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    const unsigned thread=threadIdx.x, group=thread/32, lane=thread%32;
    const unsigned channel=32*blockIdx.x+lane, row=32*(blockIdx.x%2)+lane;
    const unsigned offset=group*Q4_E+channel;
    const uint8_t *base=Wu+size_t(group*32+blockIdx.x/2)*rgu_bytes;
    __shared__ alignas(8) block_q8_1 yl[2][8];
    __shared__ float products[2][4][32];
    uint32_t words[17];
    q8v4_load(base,row,words);
    const float coefficient=norm[offset];
    float xn[2];
#pragma unroll
    for (unsigned t=0;t<2;++t) {
        float x=R[t*4*Q4_E+offset];
        if(bo) {
            const float b=bo[t*Q4_E+channel],z=inj[4*t+group];
            x=fmaf(2.0f*(1.0f/(1.0f+expf(-z))),b,x);
            R[t*4*Q4_E+offset]=x;
        }
        xn[t]=scale[4*t+group]*x*coefficient;
    }
    float low[2];
    r27_partials(part,thread,low);
#pragma unroll
    for(unsigned t=0;t<2;++t)
        r27_store1(low[t]/(1.0f+expf(-low[t])),yl[t],thread);
    r27_partials(part,thread+128,low);
#pragma unroll
    for(unsigned t=0;t<2;++t)
        r27_store1(low[t]/(1.0f+expf(-low[t])),yl[t],thread+128);
    __syncthreads();
    float acc[2]={};
#pragma unroll 1
    for(unsigned chunk=0;chunk<4;++chunk) {
        if(chunk) q8v4_load(base+chunk*4352,row,words);
        r27_dot(words,yl,chunk,acc);
    }
#pragma unroll
    for(unsigned t=0;t<2;++t)
        products[t][group][lane]=xn[t]*(1.0f/(1.0f+expf(-acc[t])));
    __syncthreads();
    if(group<2) {
        float a=0.0f;
#pragma unroll
        for(unsigned k=0;k<4;++k) a+=products[group][k][lane];
        a*=0.25f;
        xo[group*Q4_E+channel]=a;
        q8_1_store_f(a,qo+group*(Q4_E/32),channel);
    }
    if(blockIdx.x==0 && group==3 && lane<4) {
#pragma unroll
        for(unsigned t=0;t<2;++t) {
            float a=0.0f;
#pragma unroll
            for(unsigned k=0;k<12;++k) a+=part[k*520+t*260+256+lane];
            inj_new[t*4+lane]=a*0.25f;
        }
    }
}


struct alignas(256) ConsumerProof {
  float residual[3*8192],xo[3*2048],inj[3*4];
  block_q8_1 qo[3*64];
  unsigned bad;
};
static thread_local ConsumerProof *proof16=nullptr;
static thread_local size_t checked16=0;
__global__ void k_lab16_cmp(ConsumerProof *p,const float *R,const float *xo,const float *inj,const block_q8_1 *qo,int n){
    int i=blockIdx.x*256+threadIdx.x; bool bad=false;
    if(i<n*8192)bad=__float_as_uint(p->residual[i])!=__float_as_uint(R[i]);
    if(i<n*2048)bad|=__float_as_uint(p->xo[i])!=__float_as_uint(xo[i]);
    if(i<n*4)bad|=__float_as_uint(p->inj[i])!=__float_as_uint(inj[i]);
    if(i<n*64*9)bad|=((const uint32_t*)p->qo)[i]!=((const uint32_t*)qo)[i];
    if(bad)atomicAdd(&p->bad,1u);
}
void check16(hipStream_t st){
    if(!proof16)return;
    unsigned bad=0;
    G9_CK(hipMemcpyAsync(&bad,&proof16->bad,4,hipMemcpyDeviceToHost,st));
    G9_CK(hipStreamSynchronize(st));
    fprintf(stderr,"BYTES16 %zu bad=%u\n",checked16,bad);
    if(bad)throw std::runtime_error("consumer mismatch");
}
thread_local int lab_pair=0,lab_calls=0;
bool mix_join_on(int);void mix_join(int,const uint8_t*,const uint8_t*,float*,const float*,const float*,float*,const float*,float*,float*,float,float*,block_q8_1*,hipStream_t);

// the finished producers so far, counted on the card, and what the host has asked for
struct Join330 { uint32_t* done=nullptr; uint32_t asked=0; };
static thread_local Join330 join330;
static uint32_t* join_flag(uint32_t more,hipStream_t st){
    if(!join330.done){G9_CK(hipMalloc((void**)&join330.done,64));G9_CK(hipMemsetAsync(join330.done,0,64,st));}
    join330.asked+=more;return join330.done;
}
static bool join_three(){static const bool on=getenv("G9_JOIN330")&&atoi(getenv("G9_JOIN330"))==3;return on;}   // no gain at three
static bool join_on(){static const bool on=!getenv("G9_JOIN330")||atoi(getenv("G9_JOIN330"));return on;}
void q4_r27_hc(int nt, const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes,
        float * R, const float * bo, const float * inj, float * inj_new, const float * w, float * part,
        float * scb, float eps, float * xo, block_q8_1 * qo, hipStream_t st, bool tile32, bool half_pair) {
    static const int logged = fprintf(stderr, "qwen4: G9_R27_HC=1 R6 inject mixer, first nt=%d\n", nt);
    (void) logged;
    // A kernel boundary orders all old R reads and scratch writes before
    // the consumer updates R. HIP preserves that ordering during graph replay.
    auto * produce = nt == 1 ? k_q4_r27_hc<1, true> : nt == 2 ? k_q4_r27_hc<2, true> : k_q4_r27_hc<3, true>;
    auto * consume = nt == 1 ? k_q4_r27_hc<1, false> : nt == 2 ? k_q4_r27_hc<2, false> : k_q4_r27_hc<3, false>;

    if(lab_pair) {
        if(nt!=lab_pair || (nt!=2&&nt!=3) || tile32 || half_pair || rg_bytes!=128*4352 || rgu_bytes!=4*4352)throw std::runtime_error("pair dispatch");
        lab_calls++;

        static const bool debug=getenv("G9_LAB_SHADOW")&&atoi(getenv("G9_LAB_SHADOW"));
        if(debug && !proof16){
            G9_CK(hipMalloc((void**)&proof16,sizeof(ConsumerProof)));
            G9_CK(hipMemsetAsync(proof16,0,sizeof(ConsumerProof),st));
        }
        if(!debug&&nt==3&&inj_new&&mix_join_on(3)){mix_join(3,Wd,Wu,R,bo,inj,inj_new,w,part,scb,eps,xo,qo,st);return;}
        if(!debug&&join_on()&&(nt==2||join_three())){
            uint32_t* flag=join_flag(56,st);
            if(nt==2)k_fuse330<2><<<60,512,0,st>>>(Wd,rg_bytes,Wu,rgu_bytes,R,bo,inj,inj_new,w,part,scb,eps,xo,qo,flag,join330.asked);
            else k_fuse330<3><<<60,512,0,st>>>(Wd,rg_bytes,Wu,rgu_bytes,R,bo,inj,inj_new,w,part,scb,eps,xo,qo,flag,join330.asked);
            G9_CK(hipGetLastError());
            return;
        }
        produce<<<52,256,0,st>>>(Wd,rg_bytes,Wu,rgu_bytes,R,bo,inj,inj_new,w,part,scb,eps,xo,qo);
        G9_CK(hipGetLastError());
        if(debug){
            G9_CK(hipMemcpyAsync(proof16->residual,R,size_t(nt)*8192*4,hipMemcpyDeviceToDevice,st));
            consume<<<32,256,0,st>>>(Wd,rg_bytes,Wu,rgu_bytes,proof16->residual,bo,inj,proof16->inj,w,part,scb,eps,proof16->xo,proof16->qo);
            G9_CK(hipGetLastError());
        }
        consume=nt==2?k_lab_halfpair<2,false>:k_lab_halfpair<3,false>;
        consume<<<32,512,0,st>>>(Wd,rg_bytes,Wu,rgu_bytes,R,bo,inj,inj_new,w,part,scb,eps,xo,qo);
        G9_CK(hipGetLastError());
        if(debug){
            k_lab16_cmp<<<32*nt,256,0,st>>>(proof16,R,xo,inj_new,qo,nt);
            G9_CK(hipGetLastError());
            checked16+=nt*4*(8192+2048+4+64*9);
        }
        return;
    }
    static const bool join_one=getenv("G9_JOIN1")&&atoi(getenv("G9_JOIN1"));
    if(nt==1&&join_one&&!half_pair&&!tile32&&rg_bytes==128*4352&&rgu_bytes==4*4352){
        uint32_t* flag=join_flag(56,st);
        k_fuse330<1><<<60,512,0,st>>>(Wd,rg_bytes,Wu,rgu_bytes,R,bo,inj,inj_new,w,part,scb,eps,xo,qo,flag,join330.asked);
        G9_CK(hipGetLastError());
        return;
    }
    produce<<<52, 256, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, R, bo, inj, inj_new, w, part, scb, eps, xo, qo);
    G9_CK(hipGetLastError());
    if (half_pair && nt == 2) {
        k_q4_w2_r27<<<64, 128, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, R, bo, inj, inj_new, w, part, scb, eps, xo, qo);
        static const int receipt = fprintf(stderr, "qwen4: G9_Q4_W2_R27=1 dispatched paired half-row R27 (nt=2)\n");
        (void) receipt;
    } else if (tile32) {
        k_q4_r27_up32<<<64, 128, 0, st>>>(Wu, R, bo, inj, inj_new, w, part, scb, xo, qo);
        static const int receipt = fprintf(stderr, "qwen4: Q4 R27 tile32 dispatched (native v4, extra weight bytes=0)\n");
        (void) receipt;
    } else {
        consume<<<32, 256, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, R, bo, inj, inj_new, w, part, scb, eps, xo, qo);
    }
    G9_CK(hipGetLastError());
}
static __device__ __forceinline__ void r27_sums(const float (&x)[4][8], unsigned peer, float (&ss)[4]) {
#pragma unroll
    for(int j=0;j<2;j++){
        float p[2][8],z[2];
#pragma unroll
        for(int i=0;i<2;i++){
#pragma unroll
            for(int k=0;k<8;k++)p[i][k]=x[2*j+i][k];
        }
        r27_sums(p,peer,z);ss[2*j]=z[0];ss[2*j+1]=z[1];
    }
}
static __device__ __forceinline__ void r27_partials(const float* part,unsigned tid,float (&lo)[4]){
#pragma unroll
    for(int t=0;t<4;t++){
        float v[12],a=0.f;
#pragma unroll
        for(int k=0;k<12;k++)v[k]=part[(k*4+t)*260+tid];
#pragma unroll
        for(int k=0;k<12;k++)a+=v[k];
        lo[t]=a*.25f;
    }
}
template <int NT>
static __device__ __forceinline__ void down21(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    static_assert(NT >= 1 && NT <= 4 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    constexpr unsigned NL = 260, PS = NT * NL;
    const unsigned tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64, b = blockIdx.x;
     {
        const bool tail = b >= 48, live = !tail || lane < 12;
        const unsigned s = tail ? b - 48 : b / 12, rg = tail ? 4 : b % 4;
        const unsigned split = b / 4 % 3, p = tail ? lane / 4 : split, r = tail ? lane % 4 : lane;
        const unsigned js = p * 4 + wave;
        __shared__ float sh[NT][4], red[NT][4][64];
        __shared__ alignas(8) block_q8_1 yq[NT][Q4_E / 32];

        float x[NT][8], wv[8], bias[NT][8], z[NT], ss[NT];
        r27_read8(w + s * Q4_E + 8 * tid, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) r27_read8(R + (4*t+s)*Q4_E + 8*tid, x[t]);
        if (bo) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                z[t] = inj[4*t+s];
                r27_read8(bo + t*Q4_E + 8*tid, bias[t]);
            }
            r27_issue();
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float wi = 2.0f * (1.0f / (1.0f + expf(-z[t])));
#pragma unroll
                for (int k = 0; k < 8; ++k) x[t][k] = fmaf(wi, bias[t][k], x[t][k]);
            }
        }
        r27_sums(x, (lane ^ 32u) * 4, ss);
        if (!lane) {
#pragma unroll
            for (int t = 0; t < NT; ++t) sh[t][wave] = ss[t];
        }
        __syncthreads();

        // No more than 34 weight words across the expensive divides. At
        // width 3 wait until x[0] dies before introducing the second bank.
        const uint8_t * base = Wd + (size_t) rg * rg_bytes;
        uint32_t wd[3][17];
        if (live) {
            q8v4_load(base + (s*32 + js)*4352, r, wd[0]);
            if constexpr (NT < 3) q8v4_load(base + (s*32 + js + 12)*4352, r, wd[1]);
        }
        r27_issue();
        // One wave covers 8 superblocks, i.e. two consecutive sets of
        // four. Their split IDs are (2*wave + {0,1}) % 3. Tail needs all.
        const bool needed = tail || split != (2*wave + 2) % 3;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) sum += sh[t][k];
            const float sc = rsqrtf(fmaf(sum, 1.0f / Q4_E, eps));
            if (!tail && b % 12 == 0 && !tid) scb[t * 4 + s] = sc;
            if (needed) {
                float y[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = sc * x[t][k] * wv[k];
                r27_store8(y, yq[t], tid);
            }
            if constexpr (NT >= 3) {
                if (t == 0) {
                    r27_issue();
                    if (live) q8v4_load(base + (s*32 + js + 12)*4352, r, wd[1]);
                    r27_issue();
                }
            }
        }
        __syncthreads();
        if (live) {
            if (p < 2) q8v4_load(base + (s*32 + js + 24)*4352, r, wd[2]);
            r27_issue();
            float acc[NT] = {};
            r27_dot(wd[0], yq, js, acc);
            r27_dot(wd[1], yq, js+12, acc);
            if (p < 2) r27_dot(wd[2], yq, js+24, acc);
#pragma unroll
            for (int t = 0; t < NT; ++t) red[t][wave][lane] = acc[t];
        }
        __syncthreads();
        if (wave == 0 && live) {
            const unsigned row = rg * 64 + r;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                part[(3*s+p)*PS + t*NL + row] =
                    ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
        }
        return;
    }


}

template <int NT>
static __device__ __forceinline__ void up21(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    static_assert(NT >= 1 && NT <= 4 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    constexpr unsigned NL = 260, PS = NT * NL;
    
    const unsigned halfid=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
    const unsigned tid=threadIdx.x%256, wave=__builtin_amdgcn_readfirstlane(tid/64), lane=tid%64, b=blockIdx.x;
    const unsigned tile = b, c = tile * 64 + lane, off = wave * Q4_E + c;
    const uint8_t * base = Wu + (size_t) (wave * 32 + tile) * rgu_bytes;

    __shared__ alignas(8) block_q8_1 yl[NT][Q4_RK / 32];
    __shared__ float gs[NT][Q4_HC][64];
    float xn[NT], lo[NT];
    uint32_t wu[4][17];
    if(!halfid){

    q8v4_load(base, lane, wu[0]);
    q8v4_load(base + 4352, lane, wu[1]);
    const float wc = w[off];
    float x[NT], bias[NT], z[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) x[t] = R[t * 4 * Q4_E + off];
    if (bo) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            bias[t] = bo[t * Q4_E + c];
            z[t] = inj[t * 4 + wave];
        }
        r27_issue();
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = fmaf(2.0f * (1.0f / (1.0f + expf(-z[t]))), bias[t], x[t]);
    }
    r27_issue();



#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (bo) R[t * 4 * Q4_E + off] = x[t];
        xn[t] = scb[t * 4 + wave] * x[t] * wc;
    }
    q8v4_load(base + 2*4352, lane, wu[2]);
    r27_issue();
    } else {
    r27_partials(part, tid, lo);

    r27_issue();
#pragma unroll
    for (int t = 0; t < NT; ++t) r27_store1(lo[t] / (1.0f + expf(-lo[t])), yl[t], tid);
    }
    __syncthreads();
    if(!halfid) {
    float g[NT] = {};
    r27_dot(wu[0], yl, 0, g);
    r27_issue();
    q8v4_load(base + 3*4352, lane, wu[3]);
    r27_issue();
#pragma unroll
    for (int j = 1; j < 4; ++j) r27_dot(wu[j], yl, j, g);
#pragma unroll
    for (int t = 0; t < NT; ++t) gs[t][wave][lane] = xn[t] * (1.0f / (1.0f + expf(-g[t])));
    }
    __syncthreads();
    if(halfid)return;
    if (wave < NT) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[wave][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[wave * Q4_E + c] = a;
        q8_1_store_f(a, qo + wave * (Q4_E / 32), c);
    }
    if (wave == 3 && tile < NT && lane < Q4_HC) {
        float pv[12], a = 0.0f;
#pragma unroll
        for (int q = 0; q < 12; ++q)
            pv[q] = part[q*PS + tile*NL + Q4_RK + lane];
#pragma unroll
        for (int q = 0; q < 12; ++q) a += pv[q];
        inj_new[tile * Q4_HC + lane] = a * 0.25f;
    }
}
template<int N,bool Out>
__global__ void __launch_bounds__(Out?512:256,1) tile21(const uint8_t *Wd,const uint8_t *Wu,
    float *R,const float *bo,const float *inj,float *inn,const float *nw,float *hl,float *sc,float eps,float *xo,block_q8_1 *qo){
    constexpr int M=(N==4||N==8)?4:3;
    unsigned x=blockIdx.y*M;
#define PART21(K) if constexpr(Out){up21<K>(Wd,128*4352,Wu,4*4352,R+x*8192,bo?bo+x*2048:nullptr,inj+x*4,inn+x*4,nw,hl+x*3120,sc+x*4,eps,xo+x*2048,qo+x*64);}else{down21<K>(Wd,128*4352,Wu,4*4352,R+x*8192,bo?bo+x*2048:nullptr,inj+x*4,inn+x*4,nw,hl+x*3120,sc+x*4,eps,xo+x*2048,qo+x*64);}
    if constexpr(N==5){
        if(blockIdx.y==1){PART21(2) return;}
    }
    PART21(M)
#undef PART21
}




// Two independent row groups use the same token-normalized Q8 for a split.
// Each 256-lane half normalizes its own tokens. All eight waves then switch
// to independent row groups and compute every real token of this panel.
// No counter, cross-CTA dependency, extra launch, repack or new UP code.
template<int W,int NT>
static __device__ __forceinline__ void duo_panel(const uint8_t * __restrict__ Wd,
        const float * __restrict__ R,const float * __restrict__ bo,
        const float * __restrict__ inj,const float * __restrict__ w,
        float * __restrict__ part,float * __restrict__ scb,float eps){
    static_assert(W==4 || W==5 || W==6 || W==8);
    static_assert(NT>=2 && NT<=4);
    constexpr unsigned H=(NT+1)/2;
    constexpr bool canonical=W==4 || W==8;
    constexpr unsigned PS=260*(canonical?W:NT);
    const unsigned first=blockIdx.y*((W+1)/2);
    const unsigned s=blockIdx.x/7,local=blockIdx.x%7;
    const unsigned team=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
    const unsigned tid=threadIdx.x%256,lane=tid%64;
    const unsigned wave=__builtin_amdgcn_readfirstlane(tid/64);
    const bool tail=local==6,live=!tail || (team==0 && lane<12);
    const unsigned split=local/2,rg=tail?4:(2*local+team)%4;
    const unsigned p=tail?lane/4:split,r=tail?lane%4:lane;
    const unsigned js=p*4+wave;
    __shared__ float sh[NT][4],red[2][NT][4][64];
    __shared__ alignas(8) block_q8_1 yq[NT][64];

    float x[H][8],wv[8],bias[H][8],z[H],ss[H];
    r27_read8(w+s*2048+8*tid,wv);
#pragma unroll
    for(unsigned a=0;a<H;a++){
        const unsigned t=2*a+team;
        if(t<NT)r27_read8(R+((first+t)*4+s)*2048+8*tid,x[a]);
    }
    if(bo){
#pragma unroll
        for(unsigned a=0;a<H;a++){
            const unsigned t=2*a+team;
            if(t<NT){
                z[a]=inj[(first+t)*4+s];
                r27_read8(bo+(first+t)*2048+8*tid,bias[a]);
            }
        }
        r27_issue();
#pragma unroll
        for(unsigned a=0;a<H;a++)if(2*a+team<NT){
            const float wi=2.0f*(1.0f/(1.0f+expf(-z[a])));
#pragma unroll
            for(int k=0;k<8;k++)x[a][k]=fmaf(wi,bias[a][k],x[a][k]);
        }
    }
    if constexpr(NT==3){
        if(!team)r27_sums(x,(lane^32u)*4,ss);
        else{
            float v[1][8],a[1];
#pragma unroll
            for(int k=0;k<8;k++)v[0][k]=x[0][k];
            r27_sums(v,(lane^32u)*4,a);ss[0]=a[0];
        }
    }else r27_sums(x,(lane^32u)*4,ss);
    if(!lane){
#pragma unroll
        for(unsigned a=0;a<H;a++)if(2*a+team<NT)sh[2*a+team][wave]=ss[a];
    }
    __syncthreads();
    const uint8_t *base=Wd+(rg*128+s*32+js)*4352;
    uint32_t wd[3][17];
    if(live){
        q8v4_load(base,r,wd[0]);
        if constexpr(H==1)q8v4_load(base+12*4352,r,wd[1]);
    }
    r27_issue();
    const bool needed=tail || split!=(2*wave+2)%3;
#pragma unroll
    for(unsigned a=0;a<H;a++){
        const unsigned t=2*a+team;
        if(t<NT){
            float sum=0.0f;
#pragma unroll
            for(int k=0;k<4;k++)sum+=sh[t][k];
            const float sc=rsqrtf(fmaf(sum,1.0f/2048,eps));
            if(!local && !tid)scb[(first+t)*4+s]=sc;
            if(needed){
                float y[8];
#pragma unroll
                for(int k=0;k<8;k++)y[k]=sc*x[a][k]*wv[k];
                r27_store8(y,yq[t],tid);
            }
        }
        if constexpr(H==2){
            if(!a){
                r27_issue();
                if(live)q8v4_load(base+12*4352,r,wd[1]);
                r27_issue();
            }
        }
    }
    __syncthreads();
    if(live){
        if(p<2)q8v4_load(base+24*4352,r,wd[2]);
        r27_issue();
        float acc[NT]={};
        r27_dot(wd[0],yq,js,acc);
        r27_dot(wd[1],yq,js+12,acc);
        if(p<2)r27_dot(wd[2],yq,js+24,acc);
#pragma unroll
        for(int t=0;t<NT;t++)red[team][t][wave][lane]=acc[t];
    }
    __syncthreads();
    if(!wave && live){
        const unsigned row=64*rg+r;
        const unsigned origin=first*(canonical?260:3120);
#pragma unroll
        for(int t=0;t<NT;t++){
            const float a=((red[team][t][0][lane]+red[team][t][1][lane])+red[team][t][2][lane])+red[team][t][3][lane];
            part[origin+(3*s+p)*PS+t*260+row]=a;
        }
    }
}

template<int W>
__global__ void __launch_bounds__(512,1) duo_pair(const uint8_t *Wd,const float *R,
        const float *bo,const float *inj,const float *w,float *hl,float *sc,float eps){
    if constexpr(W==5){
        if(blockIdx.y==1){duo_panel<5,2>(Wd,R,bo,inj,w,hl,sc,eps);return;}
    }
    duo_panel<W,(W+1)/2>(Wd,R,bo,inj,w,hl,sc,eps);
}

bool mix_join_on(int);void mix_join(int,const uint8_t*,const uint8_t*,float*,const float*,const float*,float*,const float*,float*,float*,float,float*,block_q8_1*,hipStream_t);void duo_count(int);
struct DuoCheck {
    float h[8*3120],s[8*4];
    unsigned bad[2],words[9];
};
static thread_local DuoCheck *duo_check=nullptr;
static thread_local unsigned duo_calls[9]={};
static bool duo_proof(int nt){
    static const bool p=getenv("G9_LAB_COMPARE40")!=nullptr;
    static const bool w=getenv("G9_LAB_COMPARE18")!=nullptr;
    return p || ((nt==5 || nt==6) && w);
}
bool duo_enabled(int nt){
    static const int mask=[](){
        const char *v=getenv("G9_MIX_DUO");
        if(!v || !*v || (*v=='0' && !v[1]))return 0;
        if(!v[1] && (*v=='4'||*v=='5'||*v=='6'||*v=='8'))return 1<<(*v-'0');
        if(v[0]=='w'&&v[1]=='i'&&v[2]=='d'&&v[3]=='e'&&!v[4])return 96;
        if(v[0]=='a'&&v[1]=='l'&&v[2]=='l'&&!v[3])return 368;
        throw std::runtime_error("G9_MIX_DUO expects 0,4,5,6,8,wide,all");
    }();
    if(nt<4 || nt>8 || !(mask&(1<<nt)))return false;
    static thread_local bool valid=[](){
        int device=-1;hipDeviceProp_t p{};
        G9_CK(hipGetDevice(&device));G9_CK(hipGetDeviceProperties(&p,device));
        const char *a=p.gcnArchName;
        return p.warpSize==64 && p.multiProcessorCount==60 && p.totalGlobalMem>=30ull*1024*1024*1024 &&
            a[0]=='g'&&a[1]=='f'&&a[2]=='x'&&a[3]=='9'&&a[4]=='0'&&a[5]=='6'&&(!a[6]||a[6]==':');
    }();
    return valid;
}
__global__ void duo_cmp(DuoCheck *b,const float *h,const float *s,int nt){
    const int i=threadIdx.x+256*blockIdx.x;
    if(i<nt*3120 && __float_as_uint(b->h[i])!=__float_as_uint(h[i]))atomicAdd(b->bad,1u);
    if(i<nt*4 && __float_as_uint(b->s[i])!=__float_as_uint(s[i]))atomicAdd(b->bad+1,1u);
    if(i==0)atomicAdd(b->words+nt,unsigned(nt*3124));
}
void duo_count(int n){++duo_calls[n];}
void duo_launch(int n,const uint8_t *Wd,const float *R,const float *bo,const float *inj,
        const float *w,float *hl,float *sc,float eps,hipStream_t st){
    if(!Wd||!R||!inj||!w||!hl||!sc||!duo_enabled(n))throw std::runtime_error("duo pointers");
    const bool proof=duo_proof(n);
    if(proof){
        if(!duo_check){
            G9_CK(hipMalloc((void**)&duo_check,sizeof(DuoCheck)));
            G9_CK(hipMemsetAsync(duo_check,0,sizeof(DuoCheck),st));
        }
        G9_CK(hipMemcpyAsync(duo_check->h,hl,n*3120*4,hipMemcpyDeviceToDevice,st));
        G9_CK(hipMemcpyAsync(duo_check->s,sc,n*4*4,hipMemcpyDeviceToDevice,st));
        G9_CK(hipMemsetAsync(hl,0xff,n*3120*4,st));
        G9_CK(hipMemsetAsync(sc,0xff,n*4*4,st));
    }
    auto *kernel=n==4?duo_pair<4>:n==5?duo_pair<5>:n==6?duo_pair<6>:duo_pair<8>;
    kernel<<<dim3(28,2),512,0,st>>>(Wd,R,bo,inj,w,hl,sc,eps);
    G9_CK(hipGetLastError());
    ++duo_calls[n];
    if(proof){
        duo_cmp<<<(n*3120+255)/256,256,0,st>>>(duo_check,hl,sc,n);
        G9_CK(hipGetLastError());
    }
}
void duo_report(hipStream_t st,const unsigned *tot){
    const int widths[]={4,5,6,8};
    unsigned bad[2]={},words[9]={};
    if(duo_check){
        G9_CK(hipMemcpyAsync(bad,duo_check->bad,sizeof(bad),hipMemcpyDeviceToHost,st));
        G9_CK(hipMemcpyAsync(words,duo_check->words,sizeof(words),hipMemcpyDeviceToHost,st));
        G9_CK(hipMemsetAsync(duo_check,0,sizeof(DuoCheck),st));
        G9_CK(hipStreamSynchronize(st));
    }
    bool failed=bad[0]||bad[1];
    fprintf(stderr,"CHECK_DUO");
    for(int w:widths){
        const unsigned expect=duo_enabled(w)?tot[w]/24*80:0;
        if((duo_enabled(w)&&tot[w]%24) || duo_calls[w]!=expect ||
           words[w]!=(duo_proof(w)?expect*w*3124ull:0ull))failed=true;
        fprintf(stderr," %u",duo_calls[w]);duo_calls[w]=0;
    }
    for(int w:widths)fprintf(stderr," %llu",4ull*words[w]);
    fprintf(stderr," %u %u\n",bad[0],bad[1]);
    if(failed)throw std::runtime_error("duo coverage or bits");
}

extern thread_local int live40;
thread_local int trial18=0,count18=0;
struct alignas(256) Ref18 {
  float residual[8*8192],xo[8*2048],inj[8*4];
  block_q8_1 qo[8*64]; unsigned bad;
};
__global__ void compare18(Ref18 *p,const float *R,const float *xo,const float *inj,const block_q8_1 *qo,int n){
    int i=blockIdx.x*256+threadIdx.x; bool bad=false;
    if(i<n*8192)bad=__float_as_uint(p->residual[i])!=__float_as_uint(R[i]);
    if(i<n*2048)bad|=__float_as_uint(p->xo[i])!=__float_as_uint(xo[i]);
    if(i<n*4)bad|=__float_as_uint(p->inj[i])!=__float_as_uint(inj[i]);
    if(i<n*64*9)bad|=((const uint32_t*)p->qo)[i]!=((const uint32_t*)qo)[i];
    if(bad)atomicAdd(&p->bad,1u);
}
static thread_local Ref18 *ref18=nullptr;

static thread_local bool once21=false;
static thread_local size_t bytes18=0;
static thread_local long long setup18=0;
bool proof_start18(int n,float *R,float *&r,float *&i,float *&x,block_q8_1 *&q,hipStream_t st){
    if(!once21){
        once21=true;
        auto start=std::chrono::steady_clock::now();
        size_t freeb,tot;G9_CK(hipMemGetInfo(&freeb,&tot));
        if(tot<30ull*1024*1024*1024||freeb<(getenv("G9_LAB_COMPARE18")||!getenv("G9_LINE80_LAYERS")?1024ull:128ull)*1024*1024)throw std::runtime_error("18 space");
        if(getenv("G9_LAB_COMPARE18")){
            G9_CK(hipMalloc((void**)&ref18,sizeof(Ref18)));
            G9_CK(hipMemsetAsync(ref18,0,sizeof(Ref18),st));
        }
        G9_CK(hipStreamSynchronize(st));
        setup18+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
    }
    if(!ref18)return false;
    r=ref18->residual;x=ref18->xo;i=ref18->inj;q=ref18->qo;
    G9_CK(hipMemcpyAsync(r,R,4*n*8192,hipMemcpyDeviceToDevice,st));
    return true;
}
void trial_step18(int nt,const uint8_t *Wd,const uint8_t *Wu,float *R,const float *bo,const float *inj,float *inn,const float *nw,float *hl,float *sc,float eps,float *xo,block_q8_1 *qo,hipStream_t st){
    int k=count18++;
    if(k>=96||trial18!=nt)throw std::runtime_error("18 count");
    if((nt==5||nt==6)&&mix_join_on(nt)&&live40==nt&&duo_enabled(nt)&&!duo_proof(nt)&&!ref18){duo_count(nt);mix_join(nt,Wd,Wu,R,bo,inj,inn,nw,hl,sc,eps,xo,qo,st);return;}


#define DUO_WIDE(N) case N: { \
    const bool use=live40==N && duo_enabled(N); \
    if(!use || duo_proof(N)){ \
        tile21<N,false><<<dim3(52,2),256,0,st>>>(Wd,Wu,R,bo,inj,inn,nw,hl,sc,eps,xo,qo); \
        G9_CK(hipGetLastError()); \
    } \
    if(use)duo_launch(N,Wd,R,bo,inj,nw,hl,sc,eps,st); \
    tile21<N,true><<<dim3(32,2),512,0,st>>>(Wd,Wu,R,bo,inj,inn,nw,hl,sc,eps,xo,qo); \
    break; \
}

#define TILE21(N) case N: {constexpr int groups=N==4?1:2; tile21<N,false><<<dim3(52,groups),256,0,st>>>(Wd,Wu,R,bo,inj,inn,nw,hl,sc,eps,xo,qo); tile21<N,true><<<dim3(32,groups),512,0,st>>>(Wd,Wu,R,bo,inj,inn,nw,hl,sc,eps,xo,qo); break;}
    switch(nt){ TILE21(4) DUO_WIDE(5) DUO_WIDE(6) TILE21(8) default:throw std::runtime_error("18 unsupported"); }
#undef TILE21
#undef DUO_WIDE
    G9_CK(hipGetLastError());
    if(ref18){
        compare18<<<32*nt,256,0,st>>>(ref18,R,xo,inn,qo,nt);
        G9_CK(hipGetLastError());
        bytes18+=nt*4*(8192+2048+4+64*9);
    }
}
void report18(hipStream_t st){
    unsigned bad=0;
    if(ref18){G9_CK(hipMemcpyAsync(&bad,&ref18->bad,4,hipMemcpyDeviceToHost,st));G9_CK(hipStreamSynchronize(st));}
    fprintf(stderr,"CHECK18 %d %zu %lld bad=%u\n",int(once21),bytes18,setup18,bad);
    if(bad)throw std::runtime_error("18 shadow mismatch");
}


} // namespace g9
