// G9_R27_HC: R6's 52 producers and 32 consumers, one unshared gfx906.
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

struct Q4R27Epoch { unsigned long long tickets, done; };
__device__ Q4R27Epoch q4_r27_epoch;  // ordered launches including graph replays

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
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        q8v4_dot(words, (const int *) (y[t] + 2 * js), acc[t]);
        __asm__ volatile("" : "+v"(acc[t]) :: "memory");
    }
}

template <int NT>
__global__ void __launch_bounds__(256, 3) k_q4_r27_hc(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    static_assert(NT >= 1 && NT <= 3 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    constexpr unsigned D = 52, NL = 260, PS = NT * NL;
    const unsigned tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64, b = blockIdx.x;
    Q4R27Epoch & epoch = q4_r27_epoch;
    if (b < D) {
        const bool tail = b >= 48, live = !tail || lane < 12;
        const unsigned s = tail ? b - 48 : b / 12, rg = tail ? 4 : b % 4;
        const unsigned split = b / 4 % 3, p = tail ? lane / 4 : split, r = tail ? lane % 4 : lane;
        const unsigned js = p * 4 + wave;
        __shared__ float sh[NT][4], red[NT][4][64];
        __shared__ block_q8_1 yq[NT][Q4_E / 32];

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
        // All old R reads are finished. Wave 0 is the sole writer of both
        // scb and part. Reconverge the whole wave (also for the tail),
        // fence its stores, then release exactly once as in R6.
        if (wave == 0) {
            if (live) {
                const unsigned row = rg * 64 + r;
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    part[(3*s+p)*PS + t*NL + row] =
                        ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
            }
            __threadfence();
            __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
            __builtin_amdgcn_wave_barrier();
            if (tid == 0) __hip_atomic_fetch_add(&epoch.done, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    const unsigned tile = b - D, c = tile * 64 + lane, off = wave * Q4_E + c;
    unsigned long long target = 0;
    if (tid == 0) target = (atomicAdd(&epoch.tickets, 1ull) / 32ull + 1ull) * D;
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
    if (tid == 0) {
        while (__hip_atomic_load(&epoch.done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target)
            __builtin_amdgcn_s_sleep(1);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    __shared__ block_q8_1 yl[NT][Q4_RK / 32];
    __shared__ float gs[NT][Q4_HC][64];
    float xn[NT], lo[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (bo) R[t * 4 * Q4_E + off] = x[t];
        xn[t] = __hip_atomic_load(scb + t * 4 + wave, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) * x[t] * wc;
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
            pv[q] = __hip_atomic_load(part + q*PS + tile*NL + Q4_RK + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll
        for (int q = 0; q < 12; ++q) a += pv[q];
        inj_new[tile * Q4_HC + lane] = a * 0.25f;
    }
}

void q4_r27_hc(int nt, const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes,
        float * R, const float * bo, const float * inj, float * inj_new, const float * w, float * part,
        float * scb, float eps, float * xo, block_q8_1 * qo, hipStream_t st) {
    static const int logged = fprintf(stderr, "qwen4: G9_R27_HC=1 R6 inject mixer, first nt=%d\n", nt);
    (void) logged;
    auto * hc = nt == 1 ? k_q4_r27_hc<1> : nt == 2 ? k_q4_r27_hc<2> : k_q4_r27_hc<3>;
    hc<<<52 + 32, 256, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, R, bo, inj, inj_new, w, part, scb, eps, xo, qo);
}
} // namespace g9
