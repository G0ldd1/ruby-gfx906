// Standalone prefill MMQ kernels for IQ3_XXS / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S (v4 layout, G9_R4=0).
// Separate TU from mv.hip so LLVM compiles these 5 codebook-grid types in seconds with per-chunk sched_barrier(0)
// to prevent cross-chunk VGPR hoisting / spilling and O(N^2) scheduler blowup.
#include "common.cuh"
#include "vecdotq.cuh"
#include "mmq_iq.h"
#include "device.h"
#include <algorithm>
#include <cstdlib>

namespace g9 {

namespace {

template <ggml_type T> struct QT;
#define G9_MQ_QT(T, BLK) template <> struct QT<T> { \
    static constexpr int bs = sizeof(BLK); static constexpr int qk = ggml_cuda_type_traits<T>::qk; };
G9_MQ_QT(GGML_TYPE_IQ2_XXS, block_iq2_xxs)
G9_MQ_QT(GGML_TYPE_IQ2_XS,  block_iq2_xs)
G9_MQ_QT(GGML_TYPE_IQ2_S,   block_iq2_s)
G9_MQ_QT(GGML_TYPE_IQ3_XXS, block_iq3_xxs)
G9_MQ_QT(GGML_TYPE_IQ3_S,   block_iq3_s)
G9_MQ_QT(GGML_TYPE_IQ1_S,   block_iq1_s)
#undef G9_MQ_QT

static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))
#define CAS __attribute__((address_space(4)))

#ifndef G9_MMQIQ_WPE
#define G9_MMQIQ_WPE 2
#endif

static __device__ __forceinline__ uint32_t rd32_(const uint32_t * w, int B) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
static __device__ __forceinline__ uint32_t rd16_(const uint32_t * w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFFFu; }
static __device__ __forceinline__ uint32_t rd8_(const uint32_t * w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
static __device__ __forceinline__ float h2f_bits(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }
static __device__ __forceinline__ uint32_t ksigns8(uint32_t s7) { return s7 | ((__builtin_popcount(s7) & 1u) << 7); }

// 4-VALU sign negation via v_perm_b32 (all 5 IQ2/IQ3 grids have strictly positive nonzero bytes 1..62)
static __device__ __forceinline__ int apply_sgn(uint32_t v, uint32_t nib) {
    const uint32_t sel = (__umul24(nib, 0x00810204u) & 0x04040404u) | 0x03020100u;
    return (int) __builtin_amdgcn_perm(0x01010100u - v, v, sel);
}

#define MQ(ib, i) yq[(ib) * 9 + 1 + (i)]
#define MD(ib) h2f_bits((uint32_t) yq[(ib) * 9] & 0xFFFFu)

template <class YP>
static __device__ __forceinline__ void dot_32(const int (&q)[16], const float (&s)[4], YP yq, float & acc) {
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {
        int t = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), t, false);
        acc = fmaf(s[ib] * (float) t, MD(ib), acc);
    }
}

template <class YP>
static __device__ __forceinline__ void dot_16(const int (&q)[16], const float (&s)[4], YP yq, float & acc) {
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {
        int ta = 0, tb = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) ta = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), ta, false);
#pragma unroll
        for (int i = 4; i < 8; ++i) tb = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), tb, false);
        acc = fmaf(fmaf(s[2 * ib + 1], (float) tb, s[2 * ib] * (float) ta), MD(ib), acc);
    }
}

#undef MQ
#undef MD

template <ggml_type T> struct MmqIq;

template <> struct MmqIq<GGML_TYPE_IQ3_XXS> {
    static constexpr int lds_words = 256;
    static __device__ __forceinline__ void init(uint32_t * lds) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) lds[i] = iq3xxs_grid[i];
    }
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4], const uint32_t * lds) {
        const float d = h2f_bits(rd16_(w, B0));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t aux = rd32_(w, B0 + 66 + 4 * j);
            const uint32_t qa = rd32_(w, B0 + 2 + 8 * j), qb = rd32_(w, B0 + 6 + 8 * j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                q[8 * k + 2 * l]     = apply_sgn(lds[(qq >> (16 * (l & 1))) & 0xFF], s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[(qq >> (16 * (l & 1) + 8)) & 0xFF], s8 >> 4);
            }
            s[k] = d * (0.5f * (float) (aux >> 28) + 0.25f);
        }
        s[2] = s[3] = 0.0f;
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[4], YP yq, float & acc) { dot_32(q, s, yq, acc); }
};

template <> struct MmqIq<GGML_TYPE_IQ3_S> {
    static constexpr int lds_words = 512;
    static __device__ __forceinline__ void init(uint32_t * lds) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) lds[i] = iq3s_grid[i];
    }
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4], const uint32_t * lds) {
        const float d = h2f_bits(rd16_(w, B0));
        const uint32_t sc = rd8_(w, B0 + 106 + c);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qh = rd8_(w, B0 + 66 + j), sg = rd32_(w, B0 + 74 + 4 * j);
            const uint32_t qa = rd32_(w, B0 + 2 + 8 * j), qb = rd32_(w, B0 + 6 + 8 * j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t i1 = ((qq >> (16 * (l & 1))) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
                const uint32_t i2 = ((qq >> (16 * (l & 1) + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
                q[8 * k + 2 * l]     = apply_sgn(lds[i1], __builtin_amdgcn_ubfe(sg, 8 * l, 4));
                q[8 * k + 2 * l + 1] = apply_sgn(lds[i2], __builtin_amdgcn_ubfe(sg, 8 * l + 4, 4));
            }
            s[k] = d * (float) (1 + 2 * (int) ((sc >> (4 * k)) & 0x0F));
        }
        s[2] = s[3] = 0.0f;
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[4], YP yq, float & acc) { dot_32(q, s, yq, acc); }
};

template <> struct MmqIq<GGML_TYPE_IQ2_XXS> {
    static constexpr int lds_words = 512;
    static __device__ __forceinline__ void init(uint32_t * lds) {
        const uint2 * g = (const uint2 *) iq2xxs_grid;
        uint2 * d = (uint2 *) lds;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) d[i] = g[i];
    }
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4], const uint32_t * lds) {
        const float d = h2f_bits(rd16_(w, B0));
        const uint2 * g2 = (const uint2 *) lds;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t q2 = rd32_(w, B0 + 2 + 8 * j), aux = rd32_(w, B0 + 6 + 8 * j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint2 gv = g2[(q2 >> (8 * l)) & 0xFF];
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                q[8 * k + 2 * l]     = apply_sgn(gv.x, s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(gv.y, s8 >> 4);
            }
            s[k] = d * (0.125f * (float) ((aux >> 27) | 1u));
        }
        s[2] = s[3] = 0.0f;
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[4], YP yq, float & acc) { dot_32(q, s, yq, acc); }
};

template <> struct MmqIq<GGML_TYPE_IQ2_XS> {
    static constexpr int lds_words = 1024;
    static __device__ __forceinline__ void init(uint32_t * lds) {
        const uint2 * g = (const uint2 *) iq2xs_grid;
        uint2 * d = (uint2 *) lds;
        for (int i = threadIdx.x; i < 512; i += blockDim.x) d[i] = g[i];
    }
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4], const uint32_t * lds) {
        const float d = h2f_bits(rd16_(w, B0));
        const uint2 * g2 = (const uint2 *) lds;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qa = rd32_(w, B0 + 2 + 8 * j), qb = rd32_(w, B0 + 6 + 8 * j);
            const uint32_t sc = rd8_(w, B0 + 66 + j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qv = ((l < 2 ? qa : qb) >> (16 * (l & 1))) & 0xFFFF;
                const uint2 gv = g2[qv & 0x1FF];
                const uint32_t s8 = ksigns8(qv >> 9);
                q[8 * k + 2 * l]     = apply_sgn(gv.x, s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(gv.y, s8 >> 4);
            }
            s[2 * k + 0] = d * (0.25f * (float) (sc & 0x0Fu) + 0.125f);
            s[2 * k + 1] = d * (0.25f * (float) (sc >> 4) + 0.125f);
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[4], YP yq, float & acc) { dot_16(q, s, yq, acc); }
};

template <> struct MmqIq<GGML_TYPE_IQ2_S> {
    static constexpr int lds_words = 2048;
    static __device__ __forceinline__ void init(uint32_t * lds) {
        const uint2 * g = (const uint2 *) iq2s_grid;
        uint2 * d = (uint2 *) lds;
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) d[i] = g[i];
    }
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4], const uint32_t * lds) {
        const float d = h2f_bits(rd16_(w, B0));
        const uint2 * g2 = (const uint2 *) lds;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qs = rd32_(w, B0 + 2 + 4 * j), sg = rd32_(w, B0 + 34 + 4 * j);
            const uint32_t qh = rd8_(w, B0 + 66 + j), sc = rd8_(w, B0 + 74 + j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
                const uint2 gv = g2[gi];
                q[8 * k + 2 * l]     = apply_sgn(gv.x, __builtin_amdgcn_ubfe(sg, 8 * l, 4));
                q[8 * k + 2 * l + 1] = apply_sgn(gv.y, __builtin_amdgcn_ubfe(sg, 8 * l + 4, 4));
            }
            s[2 * k + 0] = d * (0.25f * (float) (sc & 0x0Fu) + 0.125f);
            s[2 * k + 1] = d * (0.25f * (float) (sc >> 4) + 0.125f);
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[4], YP yq, float & acc) { dot_16(q, s, yq, acc); }
};

// value dl (g + delta), g in {-1, 0, 1}, delta = +-1/8: the integers 8 g +- 1, the scale dl / 8 (exact)
template <> struct MmqIq<GGML_TYPE_IQ1_S> {
    static constexpr int lds_words = 2048;
    static __device__ __forceinline__ void init(uint32_t * lds) {
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) lds[i] = iq1s_grid_gpu[i];
    }
    static __device__ __forceinline__ int bytes(uint32_t g, uint32_t off) {   // g + 1 in a byte's low nibble -> 8 g +- 1
        return (int) ((((g & 0x0F0F0F0Fu) << 3 | 0x80808080u) - off) ^ 0x80808080u);
    }
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4], const uint32_t * lds) {
        const float d = h2f_bits(rd16_(w, B0));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qs = rd32_(w, B0 + 2 + 4 * j), qh = rd16_(w, B0 + 34 + 2 * j);
            const uint32_t off = qh & 0x8000u ? 0x09090909u : 0x07070707u;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g = lds[((qs >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8)];
                q[8 * k + 2 * l]     = bytes(g, off);
                q[8 * k + 2 * l + 1] = bytes(g >> 4, off);
            }
            s[k] = d * (0.125f * (float) (2 * ((qh >> 12) & 7) + 1));
        }
        s[2] = s[3] = 0.0f;
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[4], YP yq, float & acc) { dot_32(q, s, yq, acc); }
};

template <int W, int A, int NW>
static __device__ __forceinline__ void mmqiq_load(const uint8_t * sb, int lane, uint32_t (&wv)[NW]) {
    constexpr int Q = W / 4;
    static_assert(A % 4 == 0, "group aligned");
#pragma unroll
    for (int g = A / 4; g < Q && 4 * g < A + NW; ++g) {
        const u32x4 v = ((const GAS u32x4 *) (sb + g * 1024))[lane];
        const int o = 4 * g - A;
        if (o + 0 < NW) wv[o + 0] = v.x;
        if (o + 1 < NW) wv[o + 1] = v.y;
        if (o + 2 < NW) wv[o + 2] = v.z;
        if (o + 3 < NW) wv[o + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * Q; w < W; ++w)
        if (w >= A && w < A + NW) wv[w - A] = ((const GAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256))[lane];
}

template <ggml_type T, int NC, int TB>
static __device__ __forceinline__ void mmqiq_chunk_dot(const int (&q)[16], const float (&s)[4],
        const CAS int * yj, int64_t yc, int nr, float (&acc)[NC]) {
#pragma unroll
    for (int cc = 0; cc < NC / 8; ++cc)
        if (cc * 8 < nr) {
            if constexpr (TB == 1) {
#pragma unroll
                for (int t = 0; t < 8; ++t) MmqIq<T>::dot(q, s, yj + (int64_t) (cc * 8 + t) * yc, acc[cc * 8 + t]);
            } else {
#pragma unroll
                for (int t0 = 0; t0 < 8; t0 += TB) {
                    int yv[TB][18];
#pragma unroll
                    for (int u = 0; u < TB; ++u)
#pragma unroll
                        for (int i = 0; i < 18; ++i) yv[u][i] = yj[(int64_t) (cc * 8 + t0 + u) * yc + i];
#pragma unroll
                    for (int u = 0; u < TB; ++u) MmqIq<T>::dot(q, s, (const int *) yv[u], acc[cc * 8 + t0 + u]);
                }
            }
        }
}

template <ggml_type T, int NC, int b, int TB>
static __device__ __forceinline__ void mmqiq_block(const uint8_t * sb, int lane, const CAS int * yb, int64_t yc, int nr,
        float (&acc)[NC], const uint32_t * lds) {
    constexpr int BS = QT<T>::bs, W = g_of(BS) * BS / 4;
    constexpr int A = (b * BS / 4) / 4 * 4, END = ((b + 1) * BS + 3) / 4;
    constexpr int NW = (END <= W / 4 * 4 ? (END + 3) / 4 * 4 : END) - A;
    uint32_t wv[NW];
    mmqiq_load<W, A, NW>(sb, lane, wv);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int q[16];
        float s[4];
        MmqIq<T>::decode(wv, b * BS - 4 * A, c, q, s, lds);
        mmqiq_chunk_dot<T, NC, TB>(q, s, yb + (b * 8 + 2 * c) * 9, yc, nr, acc);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <ggml_type T, int NC, int TB>
static __device__ __forceinline__ void mmqiq_block_tail(const uint8_t * sb, int lane, const CAS int * yb, int64_t yc, int nr,
        float (&acc)[NC], const uint32_t * lds, int W_tail) {
    constexpr int BS = QT<T>::bs, NW = (BS + 3) / 4;
    uint32_t wv[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + (size_t) w * 256))[lane] : 0u;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int q[16];
        float s[4];
        MmqIq<T>::decode(wv, 0, c, q, s, lds);
        mmqiq_chunk_dot<T, NC, TB>(q, s, yb + (2 * c) * 9, yc, nr, acc);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <ggml_type T, int NC, int TB, bool REM, int WPE = (NC == 16 && MmqIq<T>::lds_words <= 1024 ? 3 : G9_MMQIQ_WPE)>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(WPE))) k_mmq_iq_items(
        const uint8_t * __restrict__ W0, size_t mat_bytes, const int2 * __restrict__ items,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os,
        int N, int nsb, size_t rg_bytes, int W_tail, const int * __restrict__ slot_table) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4;
    static_assert(G == 2 && QT<T>::qk == 256, "IQ2/IQ3 MMQ: G=2, 256-weight blocks");
    const int2 it = items[blockIdx.y];
    const int e0 = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y;
    if (nr == 0) return;
    const int e = slot_table ? slot_table[e0] : e0;
    if (e < 0) return;
    const int lane = threadIdx.x;
    const uint8_t * base = W0 + (size_t) e * mat_bytes + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) (y + (int64_t) r0 * ys);
    const int64_t yc = ys * 9;
    __shared__ alignas(8) uint32_t lgrid[MmqIq<T>::lds_words];
    MmqIq<T>::init(lgrid);
    __syncthreads();
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    for (int j = 0; j < nsb; ++j) {
        const uint8_t * sb = base + (size_t) j * W * 256;
        const CAS int * yj = y0 + (int64_t) j * G * 8 * 9;
        mmqiq_block<T, NC, 0, TB>(sb, lane, yj, yc, nr, acc, lgrid);
        mmqiq_block<T, NC, 1, TB>(sb, lane, yj, yc, nr, acc, lgrid);
    }
    if constexpr (REM) {
        mmqiq_block_tail<T, NC, TB>(base + (size_t) nsb * W * 256, lane, y0 + (int64_t) nsb * G * 8 * 9, yc, nr, acc, lgrid, W_tail);
    }
    const int row = blockIdx.x * 64 + lane;
    if (row >= N) return;
    float * o = out + (int64_t) r0 * os + row;
#pragma unroll
    for (int c = 0; c < NC / 8; ++c)
        if (c * 8 < nr)
#pragma unroll
            for (int t = 0; t < 8; ++t) o[(int64_t) (c * 8 + t) * os] = acc[c * 8 + t];
}

// IQ4_NL: blocks of 32 weights, 18 bytes, two a superblock
static __device__ __forceinline__ int nl4(uint32_t n) {   // four nibbles, a byte each -> kvalues_iq4nl
    const uint32_t i = n & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, i), hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, i);
    const uint32_t m = __builtin_amdgcn_perm(0u, 0u, ((n >> 3) & 0x01010101u) + 0x0C0C0C0Cu);   // 0x0c -> 0x00, 0x0d -> 0xff
    return (int) ((lo & ~m) | (hi & m));
}
template <int NC, int TB, int NW>
static __device__ __forceinline__ void nl_block(const uint32_t (&w)[NW], int B0, const CAS int * yb, int64_t yc, int nr, float (&acc)[NC]) {
    int q[8];
    const float s = h2f_bits(rd16_(w, B0));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = rd32_(w, B0 + 2 + 4 * i);
        q[i] = nl4(n & 0x0F0F0F0Fu);
        q[i + 4] = nl4((n >> 4) & 0x0F0F0F0Fu);
    }
#pragma unroll
    for (int cc = 0; cc < NC / 8; ++cc)
        if (cc * 8 < nr) {
#pragma unroll
            for (int t0 = 0; t0 < 8; t0 += TB) {
                int y[TB][9];
#pragma unroll
                for (int u = 0; u < TB; ++u)
#pragma unroll
                    for (int i = 0; i < 9; ++i) y[u][i] = yb[(int64_t) (cc * 8 + t0 + u) * yc + i];
#pragma unroll
                for (int u = 0; u < TB; ++u) {
                    int t = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_sdot4(q[i], y[u][1 + i], t, false);
                    acc[cc * 8 + t0 + u] = fmaf(s * (float) t, h2f_bits((uint32_t) y[u][0] & 0xFFFFu), acc[cc * 8 + t0 + u]);
                }
            }
        }
    __builtin_amdgcn_sched_barrier(0);
}
// Q2_0: blocks of 64 weights, 18 bytes: a scale and 64 two-bit codes (crumb k of byte i: weight 4 i + k), value code - 1
static __device__ __forceinline__ int crumbs(uint32_t b) {   // one byte's four codes -> four int8
    b = (b | (b << 12)) & 0x000F000Fu;
    b = (b | (b << 6)) & 0x03030303u;
    return (int) (((b | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
}
template <int NC, int TB, int NW>
static __device__ __forceinline__ void q2_block(const uint32_t (&w)[NW], int B0, const CAS int * yb, int64_t yc, int nr, float (&acc)[NC]) {
    const float s = h2f_bits(rd16_(w, B0));
#pragma unroll
    for (int h = 0; h < 2; ++h) {   // 32 weights, one activation block
        int q[8];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t n = rd32_(w, B0 + 2 + 8 * h + 4 * i);
#pragma unroll
            for (int j = 0; j < 4; ++j) q[4 * i + j] = crumbs(__builtin_amdgcn_ubfe(n, 8 * j, 8));
        }
#pragma unroll
        for (int cc = 0; cc < NC / 8; ++cc)
            if (cc * 8 < nr) {
#pragma unroll
                for (int t0 = 0; t0 < 8; t0 += TB) {
                    int y[TB][9];
#pragma unroll
                    for (int u = 0; u < TB; ++u)
#pragma unroll
                        for (int i = 0; i < 9; ++i) y[u][i] = yb[(int64_t) (cc * 8 + t0 + u) * yc + 9 * h + i];
#pragma unroll
                    for (int u = 0; u < TB; ++u) {
                        int t = 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_sdot4(q[i], y[u][1 + i], t, false);
                        acc[cc * 8 + t0 + u] = fmaf(s * (float) t, h2f_bits((uint32_t) y[u][0] & 0xFFFFu), acc[cc * 8 + t0 + u]);
                    }
                }
            }
        __builtin_amdgcn_sched_barrier(0);
    }
}
// Q2: Q2_0's blocks, else IQ4_NL's; both are 18 bytes, two a superblock
template <bool Q2, int NC, int TB, int NW>
static __device__ __forceinline__ void b18_block(const uint32_t (&w)[NW], int B0, const CAS int * yb, int64_t yc, int nr, float (&acc)[NC]) {
    if constexpr (Q2) q2_block<NC, TB, NW>(w, B0, yb, yc, nr, acc);
    else nl_block<NC, TB, NW>(w, B0, yb, yc, nr, acc);
}
template <bool Q2, int NC, int TB, bool REM>
__global__ void __launch_bounds__(64) k_mmq_nl_items(
        const uint8_t * __restrict__ W0, size_t mat_bytes, const int2 * __restrict__ items,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os,
        int N, int nsb, size_t rg_bytes, int W_tail, const int * __restrict__ slot_table) {
    const int2 it = items[blockIdx.y];
    const int e0 = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y;
    if (nr == 0) return;
    const int e = slot_table ? slot_table[e0] : e0;
    if (e < 0) return;
    const int lane = threadIdx.x;
    const uint8_t * base = W0 + (size_t) e * mat_bytes + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) (y + (int64_t) r0 * ys);
    const int64_t yc = ys * 9;
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    for (int j = 0; j < nsb; ++j) {
        uint32_t w[9];
        mmqiq_load<9, 0, 9>(base + (size_t) j * 9 * 256, lane, w);
        constexpr int YB = Q2 ? 18 : 9;   // activation words a block
        const CAS int * yj = y0 + (int64_t) j * 2 * YB;
        b18_block<Q2, NC, TB, 9>(w, 0, yj, yc, nr, acc);
        b18_block<Q2, NC, TB, 9>(w, 18, yj + YB, yc, nr, acc);
    }
    if constexpr (REM) {
        uint32_t w[5];
        const uint8_t * sb = base + (size_t) nsb * 9 * 256;
#pragma unroll
        for (int i = 0; i < 5; ++i) w[i] = i < W_tail ? ((const GAS uint32_t *) (sb + (size_t) i * 256))[lane] : 0u;
        b18_block<Q2, NC, TB, 5>(w, 0, y0 + (int64_t) nsb * 2 * (Q2 ? 18 : 9), yc, nr, acc);
    }
    const int row = blockIdx.x * 64 + lane;
    if (row >= N) return;
    float * o = out + (int64_t) r0 * os + row;
#pragma unroll
    for (int c = 0; c < NC / 8; ++c)
        if (c * 8 < nr)
#pragma unroll
            for (int t = 0; t < 8; ++t) o[(int64_t) (c * 8 + t) * os] = acc[c * 8 + t];
}

template <bool Q2>
static void dispatch_mmq_nl(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys,
                            float * out, int64_t os, hipStream_t s, const int * slot_table) {
    const V4Layout & L = W.L;
    for (int i0 = 0; i0 < n; i0 += 65535) {
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
#define G9_NLA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes, L.W_tail, slot_table
        if (L.rem) {
            if (nc == 32) k_mmq_nl_items<Q2, 32, 4, true><<<grid, 64, 0, s>>>(G9_NLA);
            else          k_mmq_nl_items<Q2, 16, 4, true><<<grid, 64, 0, s>>>(G9_NLA);
        } else {
            if (nc == 32) k_mmq_nl_items<Q2, 32, 4, false><<<grid, 64, 0, s>>>(G9_NLA);
            else          k_mmq_nl_items<Q2, 16, 4, false><<<grid, 64, 0, s>>>(G9_NLA);
        }
#undef G9_NLA
    }
}

__global__ void k_group_rows(const int * ids, int count, int top, int experts, int up, bool up_mmq, int down, bool down_mmq,
                             int * perm, int * src, int2 * iu, int2 * idn, int * total, int pad) {
    __shared__ int counts[1024], next[1024];
    const int lane = threadIdx.x, lanes = blockDim.x;
    for (int e = lane; e < experts; e += lanes) counts[e] = 0;
    __syncthreads();
    for (int j = lane; j < count; j += lanes) atomicAdd(counts + ids[j], 1);
    __syncthreads();
    auto padded = [&](int c) { return (c + pad - 1) / pad * pad; };
    // an item of a prompt kernel says how many rows it has, the others always take full tiles of the padded rows
    auto items = [&](int c, int w, bool mmq) { return ((mmq ? c : padded(c)) + w - 1) / w; };
    int row = 0, u = 0, d = 0, at = 0;
    for (int e = lane; e < experts; e += lanes) {
        for (; at < e; ++at) {
            row += padded(counts[at]);
            u += items(counts[at], up, up_mmq);
            d += items(counts[at], down, down_mmq);
        }
        const int c = counts[e], end = padded(c), nu = items(c, up, up_mmq), nd = items(c, down, down_mmq);
        for (int i = 0; i < nu; ++i) iu[u + i] = make_int2(up_mmq ? e | min(up, c - i * up) << 16 : e, row + i * up);
        for (int i = 0; i < nd; ++i) idn[d + i] = make_int2(down_mmq ? e | min(down, c - i * down) << 16 : e, row + i * down);
        for (int i = c; i < end; ++i) src[row + i] = 0;
        next[e] = row;
        if (e == experts - 1) {
            total[0] = row + end;
            total[1] = u + nu;
            total[2] = d + nd;
        }
    }
    __syncthreads();
    for (int j = lane; j < count; j += lanes) {
        const int r = atomicAdd(next + ids[j], 1);
        perm[j] = r;
        src[r] = j / top;
    }
}
__global__ void k_gather_rows(const int * src, const int * x, int * out, int words) {
    const int r = blockIdx.x;
    const int * from = x + (size_t) src[r] * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) out[(size_t) r * words + i] = from[i];
}

template <ggml_type T>
static void dispatch_mmq_iq(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys,
                            float * out, int64_t os, hipStream_t s, const int * slot_table) {
    const V4Layout & L = W.L;
    static const int tb = getenv("G9_MMQK_TB") ? atoi(getenv("G9_MMQK_TB")) : 4;
    for (int i0 = 0; i0 < n; i0 += 65535) {
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
#define G9_MQA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes, L.W_tail, slot_table
        if (L.rem) {
            if (nc == 32)       k_mmq_iq_items<T, 32, 1, true><<<grid, 64, 0, s>>>(G9_MQA);
            else if (tb == 4)   k_mmq_iq_items<T, 16, 4, true><<<grid, 64, 0, s>>>(G9_MQA);
            else                k_mmq_iq_items<T, 16, 1, true><<<grid, 64, 0, s>>>(G9_MQA);
        } else {
            if (nc == 32)       k_mmq_iq_items<T, 32, 1, false><<<grid, 64, 0, s>>>(G9_MQA);
            else if (tb == 4)   k_mmq_iq_items<T, 16, 4, false><<<grid, 64, 0, s>>>(G9_MQA);
            else                k_mmq_iq_items<T, 16, 1, false><<<grid, 64, 0, s>>>(G9_MQA);
        }
#undef G9_MQA
    }
}

} // namespace

int mmq_iq_cols(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.row || !W.quant()) return 0;
    switch (L.type) {
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_0:
            break;
        default:
            return 0;
    }
    static const int env = getenv("G9_MMQIQ_NC") ? atoi(getenv("G9_MMQIQ_NC")) : 16;
    return (env == 32) ? 32 : 16;
}

bool launch_mmq_iq(const DevMat & W, int nc, const int * items, int n, const void * y, int64_t ys,
                   float * out, int64_t os, hipStream_t s, const int * slot_table) {
    if (n < 1 || nc < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (W.L.type) {
        case GGML_TYPE_IQ3_XXS: dispatch_mmq_iq<GGML_TYPE_IQ3_XXS>(W, nc, it, n, yb, ys, out, os, s, slot_table); return true;
        case GGML_TYPE_IQ3_S:   dispatch_mmq_iq<GGML_TYPE_IQ3_S>  (W, nc, it, n, yb, ys, out, os, s, slot_table); return true;
        case GGML_TYPE_IQ2_XXS: dispatch_mmq_iq<GGML_TYPE_IQ2_XXS>(W, nc, it, n, yb, ys, out, os, s, slot_table); return true;
        case GGML_TYPE_IQ2_XS:  dispatch_mmq_iq<GGML_TYPE_IQ2_XS> (W, nc, it, n, yb, ys, out, os, s, slot_table); return true;
        case GGML_TYPE_IQ2_S:   dispatch_mmq_iq<GGML_TYPE_IQ2_S>  (W, nc, it, n, yb, ys, out, os, s, slot_table); return true;
        case GGML_TYPE_IQ1_S:   dispatch_mmq_iq<GGML_TYPE_IQ1_S>  (W, nc, it, n, yb, ys, out, os, s, slot_table); return true;
        case GGML_TYPE_Q2_0:    dispatch_mmq_nl<true>(W, nc, it, n, yb, ys, out, os, s, slot_table); return true;
        case GGML_TYPE_IQ4_NL:  dispatch_mmq_nl<false>(W, nc, it, n, yb, ys, out, os, s, slot_table); return true;
        default: return false;
    }
}

ExpertItems expert_items(const DevMat & W, bool allow_mmq) {
    if (allow_mmq) {
        if (const int nc = mmq_iq_cols(W)) return {nc, true};
        if (const int nc = mv_mmq_cols(W)) return {nc, true};
    }
    const int nt = mv_q8_items_nt(W);
    return {nt == 1 || nt == 2 || nt == 4 || nt == 8 ? nt : 0, false};
}
void group_rows(const int * ids, int rows, int top, int experts, ExpertItems up, ExpertItems down, int * perm, int * src,
                int * up_items, int * down_items, int * total, hipStream_t s, int pad) {
    k_group_rows<<<1, 256, 0, s>>>(ids, rows, top, experts, up.width, up.mmq, down.width, down.mmq, perm, src,
                                   (int2 *) up_items, (int2 *) down_items, total, pad);
}
void gather_rows(const int * src, const void * x, void * out, int words, int rows, hipStream_t s) {
    k_gather_rows<<<rows, 256, 0, s>>>(src, (const int *) x, (int *) out, words);
}
bool run_expert_items(const DevMat & W, ExpertItems e, const int * items, int n, const void * y, int64_t ys, float * out,
                      int64_t os, hipStream_t s) {
    if (!e.mmq) return mv_q8_items(W, items, n, y, ys, out, os, s);
    if (mmq_iq_cols(W)) return launch_mmq_iq(W, e.width, items, n, y, ys, out, os, s);
    return mv_mmq_items(W, items, n, y, ys, out, os, s);
}

} // namespace g9
