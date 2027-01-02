// Qwen4 decode. Start BF16 and K/V before the 128 Q groups. Every branch
// before the reductions is uniform across a workgroup.
#include "r23_qgrid.h"
#include <cmath>
#include <cstring>
#define G9_R22_BODY_ONLY
#include "mv_r22.hip"   // device template only, no duplicate kernels or host entry points
#undef G9_R22_BODY_ONLY

namespace g9 {

using QGridQuad = uint32_t __attribute__((ext_vector_type(4)));

// Keep mv_f32's 4/2/1 chunks. Widths 1..6 need one or two chunks,
// each with two 64-row groups. The larger chunk goes first.
template <int NT> struct LabGridIndex {
    static_assert(NT == 8);
    static constexpr int first = NT >= 4 ? 4 : NT >= 2 ? 2 : 1;
    static constexpr int rest = NT - first;
    static constexpr unsigned groups = rest ? 4 : 2;
};

// k_mv_f<BF16>. A wave shares x. With just four physical waves, walk
// two complete, independent segments per wave before the same S=8 sum.
template <int C, int P>
static __device__ __forceinline__ void qgrid_index(const uint8_t * __restrict__ W,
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
            for (unsigned i = 0; i < 32; ++i) {
                const uint32_t bits = w[i >> 2][i & 3];
                const float lo = __uint_as_float(bits << 16);
                const float hi = __uint_as_float(bits & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < C; ++t) {
                    const float * a = x + t * 2048 + j * 64 + i * 2;
                    acc[t] = fmaf(lo, a[0], acc[t]);
                    acc[t] = fmaf(hi, a[1], acc[t]);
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

// JOINT_K32: eight groups of 32 rows by four tokens. A wave holds two segments side by side, 32 lanes each, where qgrid_index
// walks them one after the other, so every sum has half the turns to wait for. The same eight ordered sums, added 0 to 7.
static __device__ __forceinline__ void qgrid_index32(const uint8_t * __restrict__ W,
        const float * __restrict__ x, float * __restrict__ out, unsigned g) {
    extern __shared__ float red[];
    const unsigned i = threadIdx.x, seg = i >> 5, row = 32 * (g & 3) + (i & 31);
    const uint8_t * base = W + (row >> 6) * (32 * 8192);
    x += (g >> 2) * 4 * 2048;
    out += (g >> 2) * 4 * 128;
    float acc[4] = {};
#pragma unroll 1
    for (unsigned n = 0; n < 4; ++n) {
        const unsigned j = seg + n * 8;
        QGridQuad w[8];
#pragma unroll
        for (unsigned q = 0; q < 8; ++q)
            w[q] = __builtin_nontemporal_load((const __attribute__((address_space(1))) QGridQuad *)
                                               (base + j * 8192 + q * 1024) + (row & 63));
#pragma unroll
        for (unsigned q = 0; q < 32; q += 2) {   // four inputs a load
            const uint32_t b0 = w[q >> 2][q & 3], b1 = w[q >> 2][(q & 3) + 1];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float4 a = *(const float4 *) (x + t * 2048 + j * 64 + q * 2);
                acc[t] = fmaf(__uint_as_float(b0 << 16), a.x, acc[t]);
                acc[t] = fmaf(__uint_as_float(b0 & 0xffff0000u), a.y, acc[t]);
                acc[t] = fmaf(__uint_as_float(b1 << 16), a.z, acc[t]);
                acc[t] = fmaf(__uint_as_float(b1 & 0xffff0000u), a.w, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) red[t * 256 + i] = acc[t];
    __syncthreads();
    if (i < 32) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) sum += red[t * 256 + s * 32 + i];
            out[t * 128 + row] = sum;
        }
    }
}

__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(2)))
k_joint_grid8(const uint8_t * q, const uint8_t * k, const uint8_t * v, const uint8_t * idx,
           const float * x, const void * y, float * qo, float * ko, float * vo, float * io) {
    const unsigned g = blockIdx.x;
    if (g < 8) { qgrid_index32(idx, x, io, g); return; }
    const unsigned job = g - 8;
    const bool query = job >= 16;
    const unsigned rg = query ? job - 16 : job & 7;
    const uint8_t * W = query ? q : job < 8 ? k : v;
    float * out = query ? qo : job < 8 ? ko : vo;
    r22_body<8, 2>(W, y, 64 * Q8_BYTES, out, query ? 8192 : 512, 32, 1, rg);
}

template <int NT, int P>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(2)))
k_lab_grid8(const uint8_t * q, const uint8_t * k, const uint8_t * v, const uint8_t * idx,
           const float * x, const void * y, float * qo, float * ko, float * vo, float * io) {
    using I = LabGridIndex<NT>;
    const unsigned g = blockIdx.x;
    if (g < I::groups) {
        if constexpr (I::rest) {
            if (g >= 2) {
                qgrid_index<I::rest, P>(idx, x + I::first * 2048, io + I::first * 128, g - 2);
                return;
            }
        }
        qgrid_index<I::first, P>(idx, x, io, g);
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
    constexpr int P = NT >= 4 ? 2 : 1;   // r22_proj for 8192 rows
    constexpr int groups = LabGridIndex<NT>::groups + 8 + 8 + 128;
    constexpr size_t sm = NT == 1 ? 65536 : NT * 8 * 64 * sizeof(float);
    k_lab_grid8<NT, P><<<groups, P == 1 ? 512 : 256, sm, s>>>(q.d, k.d, v.d, idx.d, x, y, qo, ko, vo, io);
}

bool lab_grid8(const DevMat & q, const DevMat & k, const DevMat & v, const DevMat & idx,
               const float * x, const void * y, float * qo, float * ko, float * vo, float * io,
               int nt, hipStream_t s) {
    static const char * const pair = getenv("G9_PAIR");
    static const bool disabled = getenv("G9_WAVES") || getenv("G9_GENERIC") || (pair && !atoi(pair));
    if (disabled || nt != 8 || !x || !y || !qo || !ko || !vo || !io ||
        !qgrid_layout(q, 8192) || !qgrid_layout(k, 512) || !qgrid_layout(v, 512) || !qgrid_layout(idx, 128) ||
        !qgrid_s8(q.L) || !qgrid_s8(k.L) || !qgrid_s8(idx.L)) return false;
    static const char * const split = getenv("JOINT_K32");
    if (split && !strcmp(split, "1") && !((uintptr_t) x & 15)) {
        k_joint_grid8<<<8 + 8 + 8 + 128, 256, 8 * 8 * 64 * sizeof(float), s>>>(q.d, k.d, v.d, idx.d, x, y, qo, ko, vo, io);
        return true;
    }
#define QGRID(N) case N: qgrid_launch<N>(q, k, v, idx, x, y, qo, ko, vo, io, s); return true
    switch (nt) { QGRID(8); default: return false; }
#undef QGRID
}

} // namespace g9
