// Qwen4 decode. Start BF16 and K/V before the 128 Q groups. Every branch
// before the reductions is uniform across a workgroup.
#include "r23_qgrid.h"
#include <cmath>
#define G9_R22_BODY_ONLY
#include "mv_r22.hip"   // device template only, no duplicate kernels or host entry points
#undef G9_R22_BODY_ONLY

namespace g9 {

using QGridQuad = uint32_t __attribute__((ext_vector_type(4)));
using Index16 = float __attribute__((ext_vector_type(16), aligned(4)));

// Keep mv_f32's 4/2/1 chunks. Widths 1..6 need one or two chunks,
// each with two 64-row groups. The larger chunk goes first.
template <int NT> struct Grid60Index {
    static_assert(NT >= 1 && NT <= 6);
    static constexpr int first = NT >= 4 ? 4 : NT >= 2 ? 2 : 1;
    static constexpr int rest = NT - first;
    static constexpr unsigned groups = rest ? 4 : 2;
};

// k_mv_f<BF16>. A wave shares x. With just four physical waves, walk
// two complete, independent segments per wave before the same S=8 sum.
template <int C, int P>
static __device__ __forceinline__ void index60(const uint8_t * __restrict__ W,
        const float * __restrict__ x, float * __restrict__ out, unsigned rg) {
    extern __shared__ float red[];
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const uint8_t * base = W + rg * (32 * 8192);
#pragma unroll 1
    for (unsigned p = 0; p < P; ++p) {
        const unsigned seg = wave * P + p;
        float acc[C] = {};
#pragma unroll 1
        for (unsigned j = seg; j < 32; j += 8) {
            const uint8_t * sb = base + j * 8192;
            QGridQuad w[8];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                w[i] = __builtin_nontemporal_load((const __attribute__((address_space(1))) QGridQuad *)
                                                   (sb + i * 1024) + lane);
#pragma unroll
            for (unsigned h = 0; h < 4; ++h) {
                Index16 a[C];
#pragma unroll
                for (int t = 0; t < C; ++t) a[t] = *(const __attribute__((address_space(4))) Index16 *) (x + t * 2048 + j * 64 + h * 16);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    const uint32_t bits = w[h * 2 + (i >> 2)][i & 3];
                    const float lo = __uint_as_float(bits << 16);
                    const float hi = __uint_as_float(bits & 0xffff0000u);
#pragma unroll
                    for (int t = 0; t < C; ++t) {
                        acc[t] = fmaf(lo, a[t][i * 2], acc[t]);
                        acc[t] = fmaf(hi, a[t][i * 2 + 1], acc[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < C; ++t) red[(t * 8 + seg) * 64 + lane] = acc[t];
    }
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int t = 0; t < C; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum += red[(t * 8 + i) * 64 + lane];
            out[t * 128 + rg * 64 + lane] = sum;
        }
    }
}

template <int NT, int P>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(2)))
k_grid60(const uint8_t * q, const uint8_t * k, const uint8_t * v, const uint8_t * idx,
           const float * x, const void * y, float * qo, float * ko, float * vo, float * io) {
    using I = Grid60Index<NT>;
    const unsigned g = blockIdx.x;
    if (g < I::groups) {
        if constexpr (I::rest) {
            if (g >= 2) {
                index60<I::rest, P>(idx, x + I::first * 2048, io + I::first * 128, g - 2);
                return;
            }
        }
        index60<I::first, P>(idx, x, io, g);
        return;
    }
    const unsigned job = g - I::groups;
    const bool query = job >= 16;
    const unsigned rg = query ? job - 16 : job & 7;
    const uint8_t * W = query ? q : job < 8 ? k : v;
    float * out = query ? qo : job < 8 ? ko : vo;
    r22_body<NT, P>(W, y, 64 * Q8_BYTES, out, query ? 8192 : 512, 32, 1, rg);
}

// At the default target (960), all three shapes use S=8. R17's half
// views of K and V keep the full N for tuning and also default to S=8.
static bool qgrid_layout(const DevMat & m, int rows) {
    const V4Layout & a = m.L;
    const bool bf = rows == 128;
    const int words = bf ? 32 : 17;
    return m.d && a.type == (bf ? GGML_TYPE_BF16 : GGML_TYPE_Q8_0) && !a.row && !a.r11 && !a.r4 &&
           a.K == 2048 && a.N == rows && a.cut == 1 && a.n_mat == 1 && a.n_rg == rows / 64 &&
           a.blck == (bf ? 1 : 32) && a.bs == (bf ? 2 : 34) && a.g == (bf ? 64 : 2) &&
           a.W == words && a.nsb_full == 32 && !a.rem && !a.W_tail &&
           a.rg_bytes == size_t(32 * words * 256) && a.mat_bytes == a.n_rg * a.rg_bytes && a.bytes == a.mat_bytes;
}

static bool qgrid_s8(const V4Layout & a) {
    const int s = tune_get(TUNE_MV_S, a.type, a.N, a.K);   // live table, as in waves_for
    return s <= 0 || s >= 8;
}

template <int NT>
static void qgrid_launch(const DevMat & q, const DevMat & k, const DevMat & v, const DevMat & idx,
        const float * x, const void * y, float * qo, float * ko, float * vo, float * io, hipStream_t s) {
    constexpr int P = NT >= 4 ? 1 : 2;   // r22_proj for 8192 rows
    constexpr int groups = Grid60Index<NT>::groups + 8 + 8 + 128;
    constexpr size_t sm = NT == 1 ? 65536 : NT * 8 * 64 * sizeof(float);
    k_grid60<NT, P><<<groups, P == 1 ? 512 : 256, sm, s>>>(q.d, k.d, v.d, idx.d, x, y, qo, ko, vo, io);
}

bool launch60(const DevMat & q, const DevMat & k, const DevMat & v, const DevMat & idx,
               const float * x, const void * y, float * qo, float * ko, float * vo, float * io,
               int nt, hipStream_t s) {
    static const char * const pair = getenv("G9_PAIR");
    static const bool disabled = getenv("G9_WAVES") || getenv("G9_GENERIC") || (pair && !atoi(pair));
    if (disabled || nt < 1 || nt > 6 || !x || !y || !qo || !ko || !vo || !io ||
        !qgrid_layout(q, 8192) || !qgrid_layout(k, 512) || !qgrid_layout(v, 512) || !qgrid_layout(idx, 128) ||
        !qgrid_s8(q.L) || !qgrid_s8(k.L) || !qgrid_s8(idx.L)) return false;
#define QGRID(N) case N: qgrid_launch<N>(q, k, v, idx, x, y, qo, ko, vo, io, s); return true
    switch (nt) { QGRID(2); QGRID(3); QGRID(4); QGRID(5); QGRID(6); default: return false; }
#undef QGRID
}

} // namespace g9
