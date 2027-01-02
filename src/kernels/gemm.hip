// Batched prefill matmuls (ruby): fp16 dequantisation of any weight layout + rocBLAS GEMM. The per-type value
// formulas are ggml's dequantize_row_* (ggml-quants.c, MIT), one 32-weight sub-block a thread.
#include "q4v.h"
#include "common.cuh"
#include "gemm.h"
#include "kv_tq4.cuh"
#include <hip/hip_fp16.h>
#include "device.h"
#include "mv.h"
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace g9 {

struct DqP {
    int64_t N, K;
    size_t row_bytes;      // ROW / R4: bytes a row
    int layout;            // 0 ROW, 1 v4, 2 R4
    int r4;                // R4 kind (row4_layout)
    int W;                 // v4: dwords a full superblock
    int64_t nsb_full;
    size_t rg_bytes;
    int blck, bs;          // ggml block: elements, bytes
    int64_t ldo;           // trans: fp16 values between k rows of out
};

template <class Bytes>
static __device__ __forceinline__ uint32_t ld16(Bytes p) { return (uint32_t) p[0] | (uint32_t) p[1] << 8; }
template <class Bytes>
static __device__ __forceinline__ uint32_t ld32(Bytes p) { return ld16(p) | ld16(p + 2) << 16; }
template <class Bytes>
static __device__ __forceinline__ float ldh(Bytes p) { __half_raw h; h.x = (uint16_t) ld16(p); return __half2float(__half(h)); }

// byte offset of (row, superblock sb, word w) in a v4 matrix (repack.h v4_word_offset)
static __device__ __forceinline__ size_t v4_off(const DqP & p, int64_t row, int64_t sb, int w) {
    const int64_t rg = row / 64, lane = row % 64;
    const size_t base = (size_t) rg * p.rg_bytes + (size_t) sb * p.W * 256;
    if (sb >= p.nsb_full) return base + (size_t) w * 256 + lane * 4;
    const int Q = p.W / 4;
    if (w < 4 * Q) return base + (size_t) (w / 4) * 1024 + lane * 16 + (w % 4) * 4;
    return base + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + lane * 4;
}
// the dword holding byte `byte` of row `row` (GGUF row order) in a v4 matrix
static __device__ __forceinline__ uint32_t v4_word(const uint8_t * mat, const DqP & p, int64_t row, int64_t byte) {
    const int64_t w = byte / 4;
    return *(const uint32_t *) (mat + v4_off(p, row, w / p.W, (int) (w % p.W)));
}

template <ggml_type T> struct DQ;
#define G9_DQ(T, QK, BS) template <> struct DQ<T> { static constexpr int qk = QK, bs = BS; \
    static __device__ __forceinline__ void run(const uint8_t * b, int s, float * y); }; \
    __device__ __forceinline__ void DQ<T>::run(const uint8_t * b, int s, float * y)

// These decoders also accept a v4 byte reader so the fused path only
// loads fields used by its sub-block, without a thread-local block copy.
#define G9_DQ_BYTES(T, QK, BS) template <> struct DQ<T> { static constexpr int qk = QK, bs = BS; \
    template <class Bytes, class Values> static __device__ __forceinline__ void run(Bytes b, int s, Values y); }; \
    template <class Bytes, class Values> __device__ __forceinline__ void DQ<T>::run(Bytes b, int s, Values y)

G9_DQ_BYTES(GGML_TYPE_Q8_0, 32, 34) {
    const float d = ldh(b);
#pragma unroll
    for (int j = 0; j < 32; ++j) y[j] = (float) (int8_t) b[2 + j] * d;
}
G9_DQ(GGML_TYPE_Q4_0, 32, 18) {
    const float d = ldh(b);
    for (int j = 0; j < 16; ++j) { y[j] = ((int) (b[2 + j] & 0xF) - 8) * d; y[j + 16] = ((int) (b[2 + j] >> 4) - 8) * d; }
}
G9_DQ(GGML_TYPE_Q4_1, 32, 20) {
    const float d = ldh(b), m = ldh(b + 2);
    for (int j = 0; j < 16; ++j) { y[j] = (b[4 + j] & 0xF) * d + m; y[j + 16] = (b[4 + j] >> 4) * d + m; }
}
G9_DQ(GGML_TYPE_Q5_0, 32, 22) {
    const float d = ldh(b); const uint32_t qh = ld32(b + 2);
    for (int j = 0; j < 16; ++j) {
        const int x0 = ((b[6 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16, x1 = ((b[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
        y[j] = x0 * d; y[j + 16] = x1 * d;
    }
}
G9_DQ(GGML_TYPE_Q5_1, 32, 24) {
    const float d = ldh(b), m = ldh(b + 2); const uint32_t qh = ld32(b + 4);
    for (int j = 0; j < 16; ++j) {
        const int x0 = (b[8 + j] & 0xF) | (((qh >> j) << 4) & 0x10), x1 = (b[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
        y[j] = x0 * d + m; y[j + 16] = x1 * d + m;
    }
}
G9_DQ(GGML_TYPE_IQ4_NL, 32, 18) {
    const float d = ldh(b);
    for (int j = 0; j < 16; ++j) { y[j] = d * kvalues_iq4nl[b[2 + j] & 0xF]; y[j + 16] = d * kvalues_iq4nl[b[2 + j] >> 4]; }
}
G9_DQ_BYTES(GGML_TYPE_IQ4_XS, 256, 136) {
    const float d = ldh(b);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 0xF) | (((ld16(b + 2) >> 2 * s) & 3) << 4);
    const float dl = d * (ls - 32);
    const auto q = b + 8 + 16 * s;
#pragma unroll
    for (int j = 0; j < 16; ++j) { y[j] = dl * kvalues_iq4nl[q[j] & 0xF]; y[j + 16] = dl * kvalues_iq4nl[q[j] >> 4]; }
}
// Q2_0 (ggml-common.h QK2_0 = 64): one fp16 scale, then 16 packed bytes - 64 two-bit codes, so 18 B a block and two
// 32-value sub-blocks. Codes 00, 01, 10, 11 give -d, 0, +d, +2d (ggml-quants.c dequantize_row_q2_0). A block spans two
// sub-blocks, so a caller whose tile covers several blocks must hand over the BLOCK's first byte: see k_dqt's QK == 64
// arm. b is that byte, s is the sub-block inside it (0 or 1) - the same contract every other body here has.
G9_DQ(GGML_TYPE_Q2_0, 64, 18) {
    const float d = ldh(b);
    const uint8_t * q = b + 2 + 8 * s;
    for (int j = 0; j < 32; ++j) y[j] = (float) ((int) ((q[j >> 2] >> (2 * (j & 3))) & 3) - 1) * d;
}
G9_DQ(GGML_TYPE_Q2_K, 256, 84) {
    const float d = ldh(b + 80), mn = ldh(b + 82);
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    for (int h = 0; h < 2; ++h) {
        const uint8_t sc = b[8 * n + 2 * j4 + h];
        const float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
        const uint8_t * q = b + 16 + 32 * n + 16 * h;
        for (int l = 0; l < 16; ++l) y[16 * h + l] = dl * ((int8_t) ((q[l] >> sh) & 3)) - ml;
    }
}
G9_DQ(GGML_TYPE_Q3_K, 256, 110) {
    const float dall = ldh(b + 108);
    uint32_t aux[4];
    aux[0] = ld32(b + 96); aux[1] = ld32(b + 100); const uint32_t tmp = ld32(b + 104);
    const uint32_t km1 = 0x03030303, km2 = 0x0f0f0f0f;
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    const int8_t * sc = (const int8_t *) aux;
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    const uint8_t m = (uint8_t) (1u << (4 * n + j4));
    for (int h = 0; h < 2; ++h) {
        const float dl = dall * (sc[8 * n + 2 * j4 + h] - 32);
        const uint8_t * q = b + 32 + 32 * n + 16 * h, * hm = b + 16 * h;
        for (int l = 0; l < 16; ++l) y[16 * h + l] = dl * ((int8_t) ((q[l] >> sh) & 3) - ((hm[l] & m) ? 0 : 4));
    }
}
template <class Bytes>
static __device__ __forceinline__ void scale_min_k4(int j, Bytes q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
G9_DQ_BYTES(GGML_TYPE_Q4_K, 256, 144) {
    const float d = ldh(b), mn = ldh(b + 2);
    int sc, m; scale_min_k4(s, b + 4, sc, m);
    const float d1 = d * sc, m1 = mn * m;
    const auto q = b + 16 + 32 * (s / 2);
#pragma unroll
    for (int l = 0; l < 32; ++l) y[l] = d1 * ((s & 1) ? q[l] >> 4 : q[l] & 0xF) - m1;
}
G9_DQ(GGML_TYPE_Q5_K, 256, 176) {
    const float d = ldh(b), mn = ldh(b + 2);
    int sc, m; scale_min_k4(s, b + 4, sc, m);
    const float d1 = d * sc, m1 = mn * m;
    const uint8_t * q = b + 48 + 32 * (s / 2), * qh = b + 16;
    for (int l = 0; l < 32; ++l) y[l] = d1 * (((s & 1) ? q[l] >> 4 : q[l] & 0xF) + ((qh[l] >> s) & 1 ? 16 : 0)) - m1;
}
G9_DQ_BYTES(GGML_TYPE_Q6_K, 256, 210) {
    const float d = ldh(b + 208);
    const int n = s / 4, k = s % 4;
    const auto ql = b + 64 * n + (k & 1) * 32, qh = b + 128 + 32 * n;
    const auto sc = b + 192 + 8 * n;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int nib = k >= 2 ? ql[l] >> 4 : ql[l] & 0xF;
        const int q = (int8_t) ((nib | (((qh[l] >> (2 * k)) & 3) << 4))) - 32;
        y[l] = d * (int8_t) sc[l / 16 + 2 * k] * q;
    }
}
G9_DQ_BYTES(GGML_TYPE_IQ2_XXS, 256, 66) {
    const float d = ldh(b);
    const uint32_t a0 = ld32(b + 2 + 8 * s), a1 = ld32(b + 6 + 8 * s);
    const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + ((a0 >> 8 * l) & 255));
        const uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
#pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ_BYTES(GGML_TYPE_IQ2_XS, 256, 74) {
    const float d = ldh(b);
    const float db[2] = {d * (0.5f + (b[66 + s] & 0xF)) * 0.25f, d * (0.5f + (b[66 + s] >> 4)) * 0.25f};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = ld16(b + 2 + 2 * (4 * s + l));
        const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (q & 511));
        const uint8_t signs = ksigns_iq2xs[q >> 9];
#pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ_BYTES(GGML_TYPE_IQ2_S, 256, 82) {
    const float d = ldh(b);
    const float db[2] = {d * (0.5f + (b[74 + s] & 0xF)) * 0.25f, d * (0.5f + (b[74 + s] >> 4)) * 0.25f};
    const auto qs = b + 2 + 4 * s, sg = b + 34 + 4 * s;
    const uint32_t qh = b[66 + s];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));
#pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db[l / 2] * grid[j] * (sg[l] & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ_BYTES(GGML_TYPE_IQ3_XXS, 256, 98) {
    const float d = ldh(b);
    const auto qs = b + 2 + 8 * s;
    const uint32_t a = ld32(b + 66 + 4 * s);
    const float db = d * (0.5f + (a >> 28)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
        const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + qs[2 * l]), * g2 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * g1[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y[8 * l + j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
    }
}
G9_DQ(GGML_TYPE_IQ3_S, 256, 110) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s, * sg = b + 74 + 4 * s;
    const uint32_t qh = b[66 + s];
    const float db = d * (1 + 2 * ((b[106 + s / 2] >> 4 * (s & 1)) & 0xF));
    for (int l = 0; l < 4; ++l) {
        const uint8_t * g1 = (const uint8_t *) (iq3s_grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
        const uint8_t * g2 = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * g1[j] * (sg[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y[8 * l + j + 4] = db * g2[j] * (sg[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
    }
}

// iq1s_grid value j (-1, 0, 1) from the GPU table (nibbles: values 0-3 low, 4-7 high; stored + 1)
static __device__ __forceinline__ int g1(uint32_t g, int j) { return (int) ((g >> (j < 4 ? 8 * j : 8 * (j - 4) + 4)) & 0xF) - 1; }
G9_DQ(GGML_TYPE_IQ1_S, 256, 50) {
    const float d = ldh(b);
    const uint32_t qh = ld16(b + 34 + 2 * s);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1), delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[b[2 + 4 * s + l] | (((qh >> 3 * l) & 7) << 8)];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * (g1(g, j) + delta);
    }
}
G9_DQ(GGML_TYPE_IQ1_M, 256, 56) {
    uint32_t sc[4];
    for (int k = 0; k < 4; ++k) sc[k] = ld16(b + 48 + 2 * k);
    __half_raw hr; hr.x = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = __half2float(__half(hr));
    const float dl1 = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 0)) & 7) + 1), dl2 = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 3)) & 7) + 1);
    const uint8_t * qs = b + 4 * s, * qh = b + 32 + 2 * s;
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    const float dlt[4] = {qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA,
                          qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA};
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[idx[l]];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = (l < 2 ? dl1 : dl2) * (g1(g, j) + dlt[l]);
    }
}

// R4 super-block (repack.h): d, 2 zero bytes, scales, then 16 code bytes a sub-block.
static __device__ __forceinline__ float r4_value(int kind, float d, int scale, int code) {
    const float db = kind == 1 ? d * (0.5f + (float) scale) * 0.5f :
                     kind == 2 ? d * (float) (1 + 2 * scale) : d * (0.5f + (float) scale) * 0.25f;
    const int mi = code & 7;
    const int mag = kind == 1 ? (mi == 7 ? 62 : 4 + 8 * mi) :
                    kind == 2 ? 1 + 2 * mi : (mi == 0 ? 8 : mi == 1 ? 25 : 43);   // repack.cpp MX / MS / M2
    return db * (float) (code & 8 ? -mag : mag);
}

template <class Values>
static __device__ __forceinline__ void dq_r4(const uint8_t * b, int kind, int s, Values y) {
    const float d = ldh(b);
    const bool H = kind >= 4;
    const int scales = H ? b[4 + s] : (ld32(b + 4) >> (4 * s)) & 15;
    const uint8_t * q = b + (H ? 16 : 8) + 16 * s;
    for (int j = 0; j < 32; ++j) {
        const int shift = j < 16 ? 0 : 4;
        const int scale = (H ? scales >> shift : scales) & 15;
        y[j] = r4_value(kind, d, scale, (q[j & 15] >> shift) & 15);
    }
}

static __device__ __forceinline__ void put32(__half * out, const DqP & p, int64_t n, int s, const float * y, bool trans) {
    if (trans) {
        __half * o = out + (int64_t) s * 32 * p.ldo + n;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.ldo] = __float2half(y[j]);
    } else {
        __half2 * o = (__half2 *) (out + n * p.K + (int64_t) s * 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = __floats2half2_rn(y[2 * j], y[2 * j + 1]);
    }
}

// one 32-weight sub-block a thread; trans: consecutive threads take consecutive rows (coalesced [K][N] stores)
template <ggml_type T>
__global__ void __launch_bounds__(256) k_dq(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out, int trans) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = trans ? i % p.N : i / ns;
    const int s = (int) (trans ? i / p.N : i % ns);
    float y[32];
    if (p.layout == 2) {
        const int rbs = p.r4 >= 4 ? 144 : 136;
        dq_r4(mat + n * p.row_bytes + (int64_t) (s / 8) * rbs, p.r4, s % 8, y);
    } else {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs;
        const int64_t blk = (int64_t) s * 32 / QK;
        const int sub = (s * 32 % QK) / 32;
        if (p.layout == 0) DQ<T>::run(mat + n * p.row_bytes + blk * BS, sub, y);
        else {
            uint32_t lb[(BS + 3) / 4 + 1];
            const int64_t off = blk * BS, w0 = off / 4, w1 = (off + BS - 1) / 4;
            for (int64_t w = w0; w <= w1; ++w) lb[w - w0] = v4_word(mat, p, n, 4 * w);
            DQ<T>::run((const uint8_t *) lb + (off & 3), sub, y);
        }
    }
    put32(out, p, n, s, y, trans);
}

#undef G9_DQ_BYTES
#include "gemm_skinny.inc"

// transposed dequant of ROW / R4 matrices, tiled: a block takes 64 rows x 256 k; the tile's raw bytes are staged in LDS
// with coalesced 16-bit loads (each row's 256 k are contiguous), then wave w decodes sub-blocks 2w, 2w + 1 of every
// row (lane = row) and stores them as [k][N] (a wave writes 128 contiguous bytes an instruction).
template <ggml_type T, bool R4>
__global__ void __launch_bounds__(256) k_dqt(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out) {
    constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs, RB = R4 ? 144 : (256 / QK) * BS;
    __shared__ uint16_t raw[64 * RB / 2];
    const int t = threadIdx.x;
    const int64_t n0 = (int64_t) blockIdx.x * 64, kt = blockIdx.y;
    const int rbt = R4 ? (p.r4 >= 4 ? 144 : 136) : RB;   // bytes of this tile in a row
    for (int i = t; i < 64 * rbt / 2; i += 256) {
        const int r = i / (rbt / 2), c = i % (rbt / 2);
        if (n0 + r < p.N) raw[r * (RB / 2) + c] = ((const uint16_t *) (mat + (n0 + r) * p.row_bytes + kt * rbt))[c];
    }
    __syncthreads();
    const int r = t & 63, w = t >> 6;
    if (n0 + r >= p.N) return;
    const uint8_t * rb = (const uint8_t *) raw + r * RB;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int sl = 2 * w + u;
        float y[32];
        if (R4) dq_r4(rb, p.r4, sl, y);
        else if (QK == 32) DQ<T>::run(rb + sl * BS, 0, y);
        else if (QK == 64) DQ<T>::run(rb + (sl >> 1) * BS, sl & 1, y);   // a 256-k tile is 4 blocks of 18 B: hand over the block, pass the sub-block
        else DQ<T>::run(rb, sl, y);                                       // QK == 256: a 256-k tile IS one block, so rb is already its first byte
        __half * o = out + (kt * 256 + sl * 32) * p.ldo + n0 + r;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.ldo] = __float2half(y[j]);
    }
}

// fp32 / fp16 / bf16 weights
template <int E>   // 0 f32, 1 f16, 2 bf16
__global__ void __launch_bounds__(256) k_dq_f(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out, int trans) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = trans ? i % p.N : i / ns;
    const int s = (int) (trans ? i / p.N : i % ns);
    constexpr int ES = E == 0 ? 4 : 2;
    float y[32];
    for (int j = 0; j < 32; ++j) {
        const int64_t byte = ((int64_t) s * 32 + j) * ES;
        uint32_t u;
        if (p.layout == 0) u = ES == 4 ? ld32(mat + n * p.row_bytes + byte) : ld16(mat + n * p.row_bytes + byte);
        else { u = v4_word(mat, p, n, byte); if (ES == 2) u = (byte & 2) ? u >> 16 : u & 0xFFFF; }
        if (E == 0) y[j] = __uint_as_float(u);
        else if (E == 1) { __half_raw h; h.x = (uint16_t) u; y[j] = __half2float(__half(h)); }
        else y[j] = __uint_as_float(u << 16);
    }
    put32(out, p, n, s, y, trans);
}

// fp32 / fp16 / bf16 weights -> fp32 [N][K] row-major for rocblas_sgemm(T, N)
template <int E>   // 0 f32, 1 f16, 2 bf16
__global__ void __launch_bounds__(256) k_dq_f32(const uint8_t * __restrict__ mat, DqP p, float * __restrict__ out) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = i / ns;
    const int s = (int) (i % ns);
    constexpr int ES = E == 0 ? 4 : 2;
    float * o = out + n * p.K + (int64_t) s * 32;
    for (int j = 0; j < 32; ++j) {
        const int64_t byte = ((int64_t) s * 32 + j) * ES;
        uint32_t u;
        if (p.layout == 0) u = ES == 4 ? ld32(mat + n * p.row_bytes + byte) : ld16(mat + n * p.row_bytes + byte);
        else { u = v4_word(mat, p, n, byte); if (ES == 2) u = (byte & 2) ? u >> 16 : u & 0xFFFF; }
        if (E == 0) o[j] = __uint_as_float(u);
        else if (E == 1) { __half_raw h; h.x = (uint16_t) u; o[j] = __half2float(__half(h)); }
        else o[j] = __uint_as_float(u << 16);
    }
}

// k_dq<Q4_K> of a v4 matrix, transposed, in the layout's own shape: a wave takes one 64-row group and one 256-weight
// superblock, reads its 9 coalesced quads a lane (no LDS) and stores each k's 64 fp16 values as one 128-byte run.
__global__ void __launch_bounds__(64) k_dq_q4kv4(const uint8_t * __restrict__ mat, size_t rg_bytes, int N, int64_t ldo, __half * __restrict__ out) {
    const unsigned lane = threadIdx.x & 63u;
    const int r0 = blockIdx.x * 64;
    if (r0 + (int) lane >= N) return;
    const int sb = blockIdx.y;
    const uint8_t * b = mat + (size_t) blockIdx.x * rg_bytes + (size_t) sb * 36 * 256;
    uint32_t w[36];
#pragma unroll
    for (int q = 0; q < 9; ++q) {
        const uint4 v = ((const uint4 *) (b + q * 1024))[lane];
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
    __half_raw hd, hm;
    hd.x = (uint16_t) (w[0] & 0xFFFFu);
    hm.x = (uint16_t) (w[0] >> 16);
    const float d = __half2float(__half(hd)), mn = __half2float(__half(hm));
    const auto S = [&](int k) { return (int) ((w[1 + (k >> 2)] >> (8 * (k & 3))) & 255u); };
    __half * o = out + (int64_t) (sb * 256) * ldo + r0;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int sc = s < 4 ? (S(s) & 63) : ((S(s + 4) & 0xF) | ((S(s - 4) >> 6) << 4));
        const int m  = s < 4 ? (S(s + 4) & 63) : ((S(s + 4) >> 4) | ((S(s) >> 6) << 4));
        const float d1 = d * (float) sc, m1 = mn * (float) m;
        const int sh = 4 * (s & 1);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint32_t v = w[4 + 8 * (s >> 1) + c] >> sh;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float y = d1 * (float) ((v >> (8 * e)) & 0xFu) - m1;
                o[(int64_t) (s * 32 + 4 * c + e) * ldo + lane] = __float2half(y);
            }
        }
    }
}

bool dq_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M:
        case GGML_TYPE_Q2_0: return true;
        default: return false;
    }
}

void dq_f16(const DevMat & W, int64_t m, void * outv, bool trans, hipStream_t st, int64_t ldo) {
    __half * out = (__half *) outv;
    const V4Layout & L = W.L;
    if (L.K % 32) throw std::runtime_error("dq_f16: K % 32");
    DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1, L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs, ldo > 0 ? ldo : L.N};
    const int64_t n = L.N * (L.K / 32);
    const dim3 gr((unsigned) ((n + 255) / 256));
    const uint8_t * mat = W.mat(m);
    const int tr = trans ? 1 : 0;
    if (trans && L.type == GGML_TYPE_Q4_K && !L.row && L.g == 1 && L.W == 36 && L.rem == 0 && L.n_rg <= 65535 && L.nsb_full <= 65535) {
        k_dq_q4kv4<<<dim3((unsigned) L.n_rg, (unsigned) L.nsb_full), 64, 0, st>>>(mat, L.rg_bytes, (int) L.N, p.ldo, out);
        return;
    }
    static const bool tiled = getenv("G9_DQ_UNTILED") == nullptr;
    // Q3_K: the tiled kernel's results differ from ggml (cause not found yet; the untiled kernel is exact) -> untiled
    if (tiled && trans && L.row && L.K % 256 == 0 && L.type != GGML_TYPE_F32 && L.type != GGML_TYPE_F16 && L.type != GGML_TYPE_BF16 &&
        L.type != GGML_TYPE_Q3_K) {
        const dim3 gt((unsigned) ((L.N + 63) / 64), (unsigned) (L.K / 256));
        if (L.r4) { k_dqt<GGML_TYPE_IQ3_XXS, true><<<gt, 256, 0, st>>>(mat, p, out); return; }
        switch (L.type) {
#define G9_C(T) case T: k_dqt<T, false><<<gt, 256, 0, st>>>(mat, p, out); return;
            G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
            G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
            G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
            G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M) G9_C(GGML_TYPE_Q2_0)
#undef G9_C
            default: break;
        }
    }
    switch (L.type) {
#define G9_C(T) case T: k_dq<T><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M) G9_C(GGML_TYPE_Q2_0)
#undef G9_C
        case GGML_TYPE_F32:  k_dq_f<0><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        case GGML_TYPE_F16:  k_dq_f<1><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        case GGML_TYPE_BF16: k_dq_f<2><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        default: throw std::runtime_error(std::string("dq_f16: type ") + ggml_type_name(L.type));
    }
}

__global__ void k_f2h(const float * __restrict__ x, int64_t ldx, __half * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = __float2half(x[(i / K) * ldx + i % K]);
}
__global__ void k_h2f(const __half * __restrict__ x, int64_t N, float * __restrict__ y, int64_t ldo, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[(i / N) * ldo + i % N] = __half2float(x[i]);
}
// bank-conflict-free 32x32 tiled fp16 transpose: src [rows][cols] -> dst [cols][rows]
__global__ void __launch_bounds__(256) k_h_trans(const __half * __restrict__ src, __half * __restrict__ dst, int rows, int cols, int ld) {
    __shared__ __half tile[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int c_in = blockIdx.x * 32 + tx, r0_in = blockIdx.y * 32 + ty;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = r0_in + u * 8;
        if (r < rows && c_in < cols) tile[ty + u * 8][tx] = src[(int64_t) r * cols + c_in];
    }
    __syncthreads();
    const int r_out = blockIdx.y * 32 + tx, c0_out = blockIdx.x * 32 + ty;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = c0_out + u * 8;
        if (c < cols && r_out < rows) dst[(int64_t) c * ld + r_out] = tile[tx][ty + u * 8];
    }
}
void h_trans(const void * src, void * dst, int rows, int cols, hipStream_t s, int ld) {
    if (rows <= 0 || cols <= 0) return;
    k_h_trans<<<dim3((unsigned) ((cols + 31) / 32), (unsigned) ((rows + 31) / 32)), dim3(32, 8), 0, s>>>(
        (const __half *) src, (__half *) dst, rows, cols, ld ? ld : rows);
}
struct SplitOut { float * y[4]; int64_t c0[5]; int n; };   // output j: columns c0[j] .. c0[j + 1] - 1 (ld = its width)
__global__ void k_h2f_split(const __half * __restrict__ x, int64_t N, SplitOut so, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / N, col = i % N;
    int j = 0;
    while (j + 1 < so.n && col >= so.c0[j + 1]) ++j;
    const int64_t w = so.c0[j + 1] - so.c0[j];
    so.y[j][t * w + col - so.c0[j]] = __half2float(x[i]);
}

// ---- int8 weights (ruby): sub-block s (32 weights) of a ggml block -> q[32] (|q| <= 127), sc[2] (scale of weights
// 0-15, 16-31), mn[2] (added constant, affine types). w = sc * q + mn is ggml's value (same scale formula).
template <ggml_type T> struct DQ8;
#define G9_DQ8(T, S16, MIN) template <> struct DQ8<T> { static constexpr bool s16 = S16, mn = MIN; \
    static __device__ __forceinline__ void run(const uint8_t * b, int s, int * q, float * sc, float * mn_); }; \
    __device__ __forceinline__ void DQ8<T>::run(const uint8_t * b, int s, int * q, float * sc, float * mn_)

G9_DQ8(GGML_TYPE_Q8_0, false, false) { sc[0] = sc[1] = ldh(b); for (int j = 0; j < 32; ++j) q[j] = (int8_t) b[2 + j]; }
G9_DQ8(GGML_TYPE_Q4_0, false, false) {
    sc[0] = sc[1] = ldh(b);
    for (int j = 0; j < 16; ++j) { q[j] = (int) (b[2 + j] & 0xF) - 8; q[j + 16] = (int) (b[2 + j] >> 4) - 8; }
}
G9_DQ8(GGML_TYPE_Q4_1, false, true) {
    sc[0] = sc[1] = ldh(b); mn_[0] = mn_[1] = ldh(b + 2);
    for (int j = 0; j < 16; ++j) { q[j] = b[4 + j] & 0xF; q[j + 16] = b[4 + j] >> 4; }
}
G9_DQ8(GGML_TYPE_Q5_0, false, false) {
    sc[0] = sc[1] = ldh(b); const uint32_t qh = ld32(b + 2);
    for (int j = 0; j < 16; ++j) {
        q[j] = ((b[6 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16; q[j + 16] = ((b[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
    }
}
G9_DQ8(GGML_TYPE_Q5_1, false, true) {
    sc[0] = sc[1] = ldh(b); mn_[0] = mn_[1] = ldh(b + 2); const uint32_t qh = ld32(b + 4);
    for (int j = 0; j < 16; ++j) {
        q[j] = (b[8 + j] & 0xF) | (((qh >> j) << 4) & 0x10); q[j + 16] = (b[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
    }
}
G9_DQ8(GGML_TYPE_IQ4_NL, false, false) {
    sc[0] = sc[1] = ldh(b);
    for (int j = 0; j < 16; ++j) { q[j] = kvalues_iq4nl[b[2 + j] & 0xF]; q[j + 16] = kvalues_iq4nl[b[2 + j] >> 4]; }
}
G9_DQ8(GGML_TYPE_IQ4_XS, false, false) {
    const float d = ldh(b);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 0xF) | (((ld16(b + 2) >> 2 * s) & 3) << 4);
    sc[0] = sc[1] = d * (ls - 32);
    const uint8_t * qq = b + 8 + 16 * s;
    for (int j = 0; j < 16; ++j) { q[j] = kvalues_iq4nl[qq[j] & 0xF]; q[j + 16] = kvalues_iq4nl[qq[j] >> 4]; }
}
G9_DQ8(GGML_TYPE_Q2_K, true, true) {
    const float d = ldh(b + 80), mn = ldh(b + 82);
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    for (int h = 0; h < 2; ++h) {
        const uint8_t scb = b[8 * n + 2 * j4 + h];
        sc[h] = d * (scb & 0xF); mn_[h] = -(mn * (scb >> 4));
        const uint8_t * qq = b + 16 + 32 * n + 16 * h;
        for (int l = 0; l < 16; ++l) q[16 * h + l] = (qq[l] >> sh) & 3;
    }
}
G9_DQ8(GGML_TYPE_Q3_K, true, false) {
    const float dall = ldh(b + 108);
    uint32_t aux[4];
    aux[0] = ld32(b + 96); aux[1] = ld32(b + 100); const uint32_t tmp = ld32(b + 104);
    const uint32_t km1 = 0x03030303, km2 = 0x0f0f0f0f;
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    const int8_t * scs = (const int8_t *) aux;
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    const uint8_t m = (uint8_t) (1u << (4 * n + j4));
    for (int h = 0; h < 2; ++h) {
        sc[h] = dall * (scs[8 * n + 2 * j4 + h] - 32);
        const uint8_t * qq = b + 32 + 32 * n + 16 * h, * hm = b + 16 * h;
        for (int l = 0; l < 16; ++l) q[16 * h + l] = (int) ((qq[l] >> sh) & 3) - ((hm[l] & m) ? 0 : 4);
    }
}
G9_DQ8(GGML_TYPE_Q4_K, false, true) {
    const float d = ldh(b), mn = ldh(b + 2);
    int scv, m; scale_min_k4(s, b + 4, scv, m);
    sc[0] = sc[1] = d * scv; mn_[0] = mn_[1] = -(mn * m);
    const uint8_t * qq = b + 16 + 32 * (s / 2);
    for (int l = 0; l < 32; ++l) q[l] = (s & 1) ? qq[l] >> 4 : qq[l] & 0xF;
}
G9_DQ8(GGML_TYPE_Q5_K, false, true) {
    const float d = ldh(b), mn = ldh(b + 2);
    int scv, m; scale_min_k4(s, b + 4, scv, m);
    sc[0] = sc[1] = d * scv; mn_[0] = mn_[1] = -(mn * m);
    const uint8_t * qq = b + 48 + 32 * (s / 2), * qh = b + 16;
    for (int l = 0; l < 32; ++l) q[l] = ((s & 1) ? qq[l] >> 4 : qq[l] & 0xF) + ((qh[l] >> s) & 1 ? 16 : 0);
}
G9_DQ8(GGML_TYPE_Q6_K, true, false) {
    const float d = ldh(b + 208);
    const int n = s / 4, k = s % 4;
    const uint8_t * ql = b + 64 * n + (k & 1) * 32, * qh = b + 128 + 32 * n;
    const int8_t * scs = (const int8_t *) (b + 192 + 8 * n);
    sc[0] = d * scs[2 * k]; sc[1] = d * scs[1 + 2 * k];
    for (int l = 0; l < 32; ++l) {
        const int nib = k >= 2 ? ql[l] >> 4 : ql[l] & 0xF;
        q[l] = (int8_t) ((nib | (((qh[l] >> (2 * k)) & 3) << 4))) - 32;
    }
}
G9_DQ8(GGML_TYPE_IQ2_XXS, false, false) {
    const float d = ldh(b);
    const uint32_t a0 = ld32(b + 2 + 8 * s), a1 = ld32(b + 6 + 8 * s);
    sc[0] = sc[1] = d * (0.5f + (a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + ((a0 >> 8 * l) & 255));
        const uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ2_XS, true, false) {
    const float d = ldh(b);
    sc[0] = d * (0.5f + (b[66 + s] & 0xF)) * 0.25f; sc[1] = d * (0.5f + (b[66 + s] >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint32_t qv = ld16(b + 2 + 2 * (4 * s + l));
        const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (qv & 511));
        const uint8_t signs = ksigns_iq2xs[qv >> 9];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ2_S, true, false) {
    const float d = ldh(b);
    sc[0] = d * (0.5f + (b[74 + s] & 0xF)) * 0.25f; sc[1] = d * (0.5f + (b[74 + s] >> 4)) * 0.25f;
    const uint8_t * qs = b + 2 + 4 * s, * sg = b + 34 + 4 * s;
    const uint32_t qh = b[66 + s];
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));
        for (int j = 0; j < 8; ++j) q[8 * l + j] = sg[l] & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ3_XXS, false, false) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s;
    const uint32_t a = ld32(b + 66 + 4 * s);
    sc[0] = sc[1] = d * (0.5f + (a >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
        const uint8_t * g1p = (const uint8_t *) (iq3xxs_grid + qs[2 * l]), * g2p = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
        for (int j = 0; j < 4; ++j) {
            q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) g1p[j] : (int) g1p[j];
            q[8 * l + j + 4] = signs & kmask_iq2xs[j + 4] ? -(int) g2p[j] : (int) g2p[j];
        }
    }
}
G9_DQ8(GGML_TYPE_IQ3_S, false, false) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s, * sg = b + 74 + 4 * s;
    const uint32_t qh = b[66 + s];
    sc[0] = sc[1] = d * (1 + 2 * ((b[106 + s / 2] >> 4 * (s & 1)) & 0xF));
    for (int l = 0; l < 4; ++l) {
        const uint8_t * g1p = (const uint8_t *) (iq3s_grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
        const uint8_t * g2p = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
            q[8 * l + j] = sg[l] & kmask_iq2xs[j] ? -(int) g1p[j] : (int) g1p[j];
            q[8 * l + j + 4] = sg[l] & kmask_iq2xs[j + 4] ? -(int) g2p[j] : (int) g2p[j];
        }
    }
}
// IQ1: value dl (g + delta), g in {-1, 0, 1}, delta = +-1/8 -> q = 8 g +- 1, scale dl / 8 (exact: a power of two)
G9_DQ8(GGML_TYPE_IQ1_S, false, false) {
    const float d = ldh(b);
    const uint32_t qh = ld16(b + 34 + 2 * s);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1);
    const int dq = qh & 0x8000 ? -1 : 1;
    sc[0] = sc[1] = dl * 0.125f;
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[b[2 + 4 * s + l] | (((qh >> 3 * l) & 7) << 8)];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = 8 * g1(g, j) + dq;
    }
}
G9_DQ8(GGML_TYPE_IQ1_M, true, false) {
    uint32_t scw[4];
    for (int k = 0; k < 4; ++k) scw[k] = ld16(b + 48 + 2 * k);
    __half_raw hr; hr.x = (uint16_t) ((scw[0] >> 12) | ((scw[1] >> 8) & 0x00f0) | ((scw[2] >> 4) & 0x0f00) | (scw[3] & 0xf000));
    const float d = __half2float(__half(hr));
    sc[0] = d * (2 * ((scw[s / 2] >> (6 * (s % 2) + 0)) & 7) + 1) * 0.125f;
    sc[1] = d * (2 * ((scw[s / 2] >> (6 * (s % 2) + 3)) & 7) + 1) * 0.125f;
    const uint8_t * qs = b + 4 * s, * qh = b + 32 + 2 * s;
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    const int dq[4] = {qh[0] & 0x08 ? -1 : 1, qh[0] & 0x80 ? -1 : 1, qh[1] & 0x08 ? -1 : 1, qh[1] & 0x80 ? -1 : 1};
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[idx[l]];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = 8 * g1(g, j) + dq[l];
    }
}
// V3 (ruby): D of the 256-weight superblock at b such that every sub-block scale is D times a small integer, exactly
// (the 0.5 / 0.25 / 0.125 factors are powers of two). The per-16 GEMM then accumulates integer sub-scale products in
// units of D and rescales once a superblock. QK-32 types (Q8_0, Q4_0, ...) have a scale a block: not V3.
template <ggml_type T> struct DQ8D { static constexpr bool ok = false; static __device__ __forceinline__ float d(const uint8_t *) { return 0.0f; } };
#define G9_DQ8D(T, EXPR) template <> struct DQ8D<T> { static constexpr bool ok = true; \
    static __device__ __forceinline__ float d(const uint8_t * b) { return EXPR; } };
G9_DQ8D(GGML_TYPE_Q2_K, ldh(b + 80))
G9_DQ8D(GGML_TYPE_Q3_K, ldh(b + 108))
G9_DQ8D(GGML_TYPE_Q4_K, ldh(b))
G9_DQ8D(GGML_TYPE_Q5_K, ldh(b))
G9_DQ8D(GGML_TYPE_Q6_K, ldh(b + 208))
G9_DQ8D(GGML_TYPE_IQ4_XS, ldh(b))
G9_DQ8D(GGML_TYPE_IQ2_XXS, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ2_XS, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ2_S, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ3_XXS, ldh(b) * 0.25f)
G9_DQ8D(GGML_TYPE_IQ3_S, ldh(b))
G9_DQ8D(GGML_TYPE_IQ1_S, ldh(b) * 0.125f)
#undef G9_DQ8D
template <> struct DQ8D<GGML_TYPE_IQ1_M> { static constexpr bool ok = true;
    static __device__ __forceinline__ float d(const uint8_t * b) {
        uint32_t scw[4];
        for (int k = 0; k < 4; ++k) scw[k] = ld16(b + 48 + 2 * k);
        __half_raw hr; hr.x = (uint16_t) ((scw[0] >> 12) | ((scw[1] >> 8) & 0x00f0) | ((scw[2] >> 4) & 0x0f00) | (scw[3] & 0xf000));
        return __half2float(__half(hr)) * 0.125f;
    } };
static __device__ __forceinline__ float dq8d_r4(const uint8_t * b, int kind) {   // R4: kind 1 IQ3_XXS, 2 IQ3_S, else IQ2
    const float d = ldh(b);
    return kind == 1 ? d * 0.25f : kind == 2 ? d : d * 0.125f;
}

static __device__ __forceinline__ void dq8_r4(const uint8_t * b, int kind, int s, int * q, float * sc) {
    const float d = ldh(b);
    const bool H = kind >= 4;
    int s0, s1;
    if (H) { s0 = b[4 + s] & 15; s1 = b[4 + s] >> 4; }
    else   { s0 = s1 = (ld32(b + 4) >> 4 * s) & 15; }
    for (int h = 0; h < 2; ++h) {
        const int sh = h ? s1 : s0;
        sc[h] = kind == 1 ? d * (0.5f + (float) sh) * 0.5f : kind == 2 ? d * (float) (1 + 2 * sh) : d * (0.5f + (float) sh) * 0.25f;
    }
    const uint8_t * qq = b + (H ? 16 : 8) + 16 * s;
    for (int j = 0; j < 32; ++j) {
        const int code = (qq[j & 15] >> (j < 16 ? 0 : 4)) & 15, mi = code & 7;
        const int mag = kind == 1 ? (mi == 7 ? 62 : 4 + 8 * mi) : kind == 2 ? 1 + 2 * mi : (mi == 0 ? 8 : mi == 1 ? 25 : 43);
        q[j] = code & 8 ? -mag : mag;
    }
}

// one 32-weight sub-block a thread (consecutive threads: consecutive sub-blocks of a row). wq [N][K]; ws [N][K/32 * SP];
// wm [N][K/16] (nullptr: none)
// V3 (wsi != nullptr): wsi int8 [N][K/16] sub-scales and wsd [N][K/256] superblock D instead of ws
// STG (ruby): the block's ggml blocks (R4: superblocks) are first staged in LDS, one load a word (the 8 threads of a
// superblock each read all of it before, and v4 went through a 64-bit division a word into a scratch array), then
// decoded from LDS. Same bytes, same decode. ROW needs row_bytes % 4 == 0 (dq8 checks).
template <ggml_type T, bool STG>
__global__ void __launch_bounds__(256) k_q8w(const uint8_t * __restrict__ mat, DqP p, int8_t * __restrict__ wq, float * __restrict__ ws,
                                             float * __restrict__ wm, int sp, int8_t * __restrict__ wsi, float * __restrict__ wsd) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    int q[32];
    float sc[2], mn[2] = {0.0f, 0.0f}, D = 0.0f;
    int64_t n;
    int s;
    if (STG) {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs, SPB = QK / 32, NB = 256 / SPB;
        constexpr int WPB = QK == 256 && (BS + 3) / 4 + 1 < 36 ? 36 : (BS + 3) / 4 + 1;
        __shared__ uint32_t sw[NB][WPB];
        const int nbr = (int) (p.K / QK), NR = (int) p.N, gb0 = blockIdx.x * NB, n0 = gb0 / nbr, r0 = gb0 % nbr;
        const int rbs = p.r4 >= 4 ? 144 : 136;
        for (int u = threadIdx.x; u < NB * WPB; u += 256) {
            const int lb = u / WPB, w = u % WPB;
            int rr = r0 + lb, nn = n0;
            while (rr >= nbr) { rr -= nbr; ++nn; }
            if (nn >= NR) continue;
            uint32_t v = 0;
            if (p.layout == 2) {
                if (w < rbs / 4) v = *(const uint32_t *) (mat + (int64_t) nn * p.row_bytes + (int64_t) rr * rbs + 4 * w);
            } else {
                const int off = rr * BS, wb = off / 4 + w;
                if (wb <= (off + BS - 1) / 4) {
                    if (p.layout == 0) v = *(const uint32_t *) (mat + (int64_t) nn * p.row_bytes + 4 * (int64_t) wb);
                    else v = *(const uint32_t *) (mat + v4_off(p, nn, wb / p.W, wb % p.W));
                }
            }
            sw[lb][w] = v;
        }
        __syncthreads();
        if (i >= p.N * ns) return;
        n = (int) i / (int) ns; s = (int) i % (int) ns;
        const uint8_t * sb = (const uint8_t *) sw[threadIdx.x / SPB];
        if (p.layout == 2) {
            dq8_r4(sb, p.r4, s % 8, q, sc);
            if (wsi) D = dq8d_r4(sb, p.r4);
        } else {
            const int blk = s * 32 / QK, sub = (s * 32 % QK) / 32;
            sb += (blk * BS) & 3;
            DQ8<T>::run(sb, sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d(sb);
        }
    } else {
    if (i >= p.N * ns) return;
    n = i / ns;
    s = (int) (i % ns);
    if (p.layout == 2) {
        const int rbs = p.r4 >= 4 ? 144 : 136;
        const uint8_t * b = mat + n * p.row_bytes + (int64_t) (s / 8) * rbs;
        dq8_r4(b, p.r4, s % 8, q, sc);
        if (wsi) D = dq8d_r4(b, p.r4);
    } else {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs;
        const int64_t blk = (int64_t) s * 32 / QK;
        const int sub = (s * 32 % QK) / 32;
        if (p.layout == 0) {
            DQ8<T>::run(mat + n * p.row_bytes + blk * BS, sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d(mat + n * p.row_bytes + blk * BS);
        } else {
            uint32_t lb[(BS + 3) / 4 + 1];
            const int64_t off = blk * BS, w0 = off / 4, w1 = (off + BS - 1) / 4;
            for (int64_t w = w0; w <= w1; ++w) lb[w - w0] = v4_word(mat, p, n, 4 * w);
            DQ8<T>::run((const uint8_t *) lb + (off & 3), sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d((const uint8_t *) lb + (off & 3));
        }
    }
    }
    int pk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) pk[k] = (q[4 * k] & 0xFF) | (q[4 * k + 1] & 0xFF) << 8 | (q[4 * k + 2] & 0xFF) << 16 | (q[4 * k + 3] & 0xFF) << 24;
    int4 * o = (int4 *) (wq + n * p.K + (int64_t) s * 32);
    o[0] = make_int4(pk[0], pk[1], pk[2], pk[3]); o[1] = make_int4(pk[4], pk[5], pk[6], pk[7]);
    if (wsi) {   // sc = D * integer exactly; a zero superblock gets zero sub-scales (k_wr replaces its D)
        wsi[n * (p.K / 16) + 2 * s] = (int8_t) (D == 0.0f ? 0 : (int) rintf(sc[0] / D));
        wsi[n * (p.K / 16) + 2 * s + 1] = (int8_t) (D == 0.0f ? 0 : (int) rintf(sc[1] / D));
        if (s % 8 == 0) wsd[n * (p.K / 256) + s / 8] = D;
    } else {
        float * so = ws + n * (ns * sp) + (int64_t) s * sp;
        so[0] = sc[0];
        if (sp == 2) so[1] = sc[1];
    }
    if (wm) { wm[n * (p.K / 16) + 2 * s] = mn[0]; wm[n * (p.K / 16) + 2 * s + 1] = mn[1]; }
}

// activations: x [T][K] (ldx) -> xq int8 [T][K], xd [T][K/32] (amax / 127, q8_1's math), xs [T][K/16] = xd * sum16 q
template <bool Even>   // halves to even, and x times 127 / amax instead of x over d, as Cascade-3's decode does
__global__ void k_qx(const float * __restrict__ x, int64_t ldx, int64_t K, int64_t n, int8_t * __restrict__ xq, float * __restrict__ xd,
                     float * __restrict__ xs) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;   // (t, 32-block)
    if (i >= n) return;
    const int64_t ns = K / 32, t = i / ns, b = i % ns;
    const float * xr = x + t * ldx + b * 32;
    float v[32], amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) { v[j] = xr[j]; amax = fmaxf(amax, fabsf(v[j])); }
    const float d = amax / 127.0f;
    const float inv = Even && amax != 0.0f ? 127.0f / amax : 0.0f;
    int q[32], s0 = 0, s1 = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) { q[j] = amax == 0.0f ? 0 : (int) (Even ? nearbyintf(v[j] * inv) : roundf(v[j] / d)); if (j < 16) s0 += q[j]; else s1 += q[j]; }
    int pk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) pk[k] = (q[4 * k] & 0xFF) | (q[4 * k + 1] & 0xFF) << 8 | (q[4 * k + 2] & 0xFF) << 16 | (q[4 * k + 3] & 0xFF) << 24;
    int4 * o = (int4 *) (xq + t * K + b * 32);
    o[0] = make_int4(pk[0], pk[1], pk[2], pk[3]); o[1] = make_int4(pk[4], pk[5], pk[6], pk[7]);
    xd[i] = d;
    if (xs) { xs[2 * i] = d * (float) s0; xs[2 * i + 1] = d * (float) s1; }
}
template <bool Even>
static void launch_qx(const float * x, int64_t ldx, int64_t K, int64_t n, int8_t * xq, float * xd, float * xs, hipStream_t st) {
    k_qx<Even><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(x, ldx, K, n, xq, xd, xs);
}

// out (split by rows into SplitOut) [t][n] = sum_b ws[n][b] * xd[t][b] * (int8 dot of the 32 (SP 1) or 16 (SP 2) weights)
// tile 128 rows x 64 tokens, 128 k a step; thread: rows rg + 16 i (i < 8), tokens tg + 16 j (j < 4). K % 128 == 0.
// LD (ruby): every global load of a k-slice is issued before the LDS stores (the copy loops waited on each load in
// turn: ~9 dependent round trips a step). swz: 1-D grid, token tiles fastest, so the resident blocks share weight rows.
// Both leave each output's order unchanged. Isolated kernel benchmark: -11 to -13 % on the big Qwen shapes.
// Split-K (ruby): part != nullptr: block z = blockIdx.z sums k in [z kc, z kc + kc) into part [z][T][N]; k_mmq_red adds
// the ks partials in z order (a few-block shape such as N 260 x K 8192 otherwise runs 24 blocks on 60 CUs).
// Q8V (ruby): the weights come straight from Q8_0 v4 matrices (q8: up to 4 stacked; superblock = 2 blocks, 17 words a
// lane: 4 dword-4 groups + a tail word), realigned in registers into the same LDS tiles and scales k_q8w would have
// written (block 0's qs start at byte 2): the same products and sums, without the per-chunk int8 copy.
struct Q8Src { const uint8_t * base[4]; size_t rg_bytes[4]; int64_t c0[5]; int n; };
template <int SP, bool LD, bool Q8V = false>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2), amdgpu_num_vgpr(128)))
k_mmq(const int8_t * __restrict__ wq, const float * __restrict__ ws, const int8_t * __restrict__ xq, const float * __restrict__ xd,
      SplitOut so, int N, int K, int T, int swz, int kc, float * __restrict__ part, Q8Src q8) {
    constexpr int BN = 128, BT = 64, KS = 128, KB = KS / 32;
    __shared__ int4 lw[BN][KS / 16 + 1];
    __shared__ int4 lx[BT][KS / 16 + 1];
    __shared__ float lws[KB * SP][BN], lxd[KB][BT];   // transposed: no padding needed; 32 KB in all -> 2 blocks a CU
    const int tid = threadIdx.x, gy = (T + BT - 1) / BT;
    const int n0 = (swz ? blockIdx.x / gy : blockIdx.x) * BN, t0 = (swz ? blockIdx.x % gy : blockIdx.y) * BT;
    const int rg = tid % 16, tg = tid / 16;
    float acc[8][4] = {};
    const int kb = blockIdx.z * kc, ke = min(K, kb + kc);
    for (int k0 = kb; k0 < ke; k0 += KS) {
      if constexpr (Q8V) {   // unit: row tid % BN, superblock tid / BN of this k step (2 x 64 k)
        static_assert(SP == 1 && KS == 128 && BN * 2 == 256, "Q8V tiles");
        const int r = tid % BN, s = tid / BN;
        const int64_t n = min(n0 + r, N - 1);
        int jj = 0;
        while (jj + 1 < q8.n && n >= q8.c0[jj + 1]) ++jj;
        const int64_t nr = n - q8.c0[jj];
        const int lane = (int) (nr % 64);
        const uint8_t * sb = q8.base[jj] + (size_t) (nr / 64) * q8.rg_bytes[jj] + (size_t) (k0 / 64 + s) * (17 * 256);
        uint32_t w[17];
#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int4 v = ((const int4 *) (sb + gi * 1024))[lane];
            w[4 * gi] = v.x; w[4 * gi + 1] = v.y; w[4 * gi + 2] = v.z; w[4 * gi + 3] = v.w;
        }
        w[16] = ((const uint32_t *) (sb + 4096))[lane];
        int4 rx[BT * KS / 16 / 256];
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, rr = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + rr, T - 1) * K + k0 + c * 16);
        }
        const float rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
        int q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = (int) __builtin_amdgcn_alignbyte(w[i + 1], w[i], 2);
        __half_raw h0, h1; h0.x = (uint16_t) (w[0] & 0xFFFFu); h1.x = (uint16_t) (w[8] >> 16);
        lw[r][4 * s] = make_int4(q[0], q[1], q[2], q[3]);
        lw[r][4 * s + 1] = make_int4(q[4], q[5], q[6], q[7]);
        lw[r][4 * s + 2] = make_int4((int) w[9], (int) w[10], (int) w[11], (int) w[12]);
        lw[r][4 * s + 3] = make_int4((int) w[13], (int) w[14], (int) w[15], (int) w[16]);
        lws[2 * s][r] = __half2float(__half(h0));
        lws[2 * s + 1][r] = __half2float(__half(h1));
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
        lxd[tid % KB][tid / KB] = rd;
      } else if (LD) {
        int4 rw[BN * KS / 16 / 256], rx[BT * KS / 16 / 256];
        float rs[BN * KB * SP / 256], rd;
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rw[u] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BN * KB * SP / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KB * SP), c = i % (KB * SP);
            rs[u] = ws[(size_t) min(n0 + r, N - 1) * (K / 32 * SP) + k0 / 32 * SP + c];
        }
        rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lw[i / (KS / 16)][i % (KS / 16)] = rw[u]; }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
#pragma unroll
        for (int u = 0; u < BN * KB * SP / 256; ++u) { const int i = tid + 256 * u; lws[i % (KB * SP)][i / (KB * SP)] = rs[u]; }
        lxd[tid % KB][tid / KB] = rd;
      } else {
        for (int i = tid; i < BN * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lw[r][c] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BT * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lx[r][c] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BN * KB * SP; i += 256) {
            const int r = i / (KB * SP), c = i % (KB * SP);
            lws[c][r] = ws[(size_t) min(n0 + r, N - 1) * (K / 32 * SP) + k0 / 32 * SP + c];
        }
        for (int i = tid; i < BT * KB; i += 256) { const int r = i / KB, c = i % KB; lxd[c][r] = xd[(size_t) min(t0 + r, T - 1) * (K / 32) + k0 / 32 + c]; }
      }
        __syncthreads();
        if (SP == 1) {
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                int4 x[4][2];
                float d[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { x[j][0] = lx[tg + 16 * j][2 * b]; x[j][1] = lx[tg + 16 * j][2 * b + 1]; d[j] = lxd[b][tg + 16 * j]; }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int4 w0 = lw[rg + 16 * i][2 * b], w1 = lw[rg + 16 * i][2 * b + 1];
                    const float sa = lws[b][rg + 16 * i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int s0 = 0;
                        s0 = __builtin_amdgcn_sdot4(w0.x, x[j][0].x, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w0.y, x[j][0].y, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w0.z, x[j][0].z, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w0.w, x[j][0].w, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w1.x, x[j][1].x, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w1.y, x[j][1].y, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w1.z, x[j][1].z, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w1.w, x[j][1].w, s0, false);
                        acc[i][j] = fmaf(sa * d[j], (float) s0, acc[i][j]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int hb = 0; hb < 2 * KB; ++hb) {
                int4 x[4];
                float d[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { x[j] = lx[tg + 16 * j][hb]; d[j] = lxd[hb / 2][tg + 16 * j]; }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int4 w = lw[rg + 16 * i][hb];
                    const float sa = lws[hb][rg + 16 * i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int s0 = 0;
                        s0 = __builtin_amdgcn_sdot4(w.x, x[j].x, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w.y, x[j].y, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w.z, x[j].z, s0, false);
                        s0 = __builtin_amdgcn_sdot4(w.w, x[j].w, s0, false);
                        acc[i][j] = fmaf(sa * d[j], (float) s0, acc[i][j]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (part) {
        float * pz = part + (size_t) blockIdx.z * T * N;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int n = n0 + rg + 16 * i;
            if (n >= N) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + tg + 16 * j;
                if (t < T) pz[(int64_t) t * N + n] = acc[i][j];
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = n0 + rg + 16 * i;
        if (n >= N) continue;
        int jj = 0;
        while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
        const int64_t w = so.c0[jj + 1] - so.c0[jj];
        float * y = so.y[jj] + (n - so.c0[jj]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + tg + 16 * j;
            if (t < T) y[(int64_t) t * w] = acc[i][j];
        }
    }
}

// split-K: out (SplitOut) [t][n] = sum over z = 0 .. ks - 1 in order of part [z][t][n]
__global__ void k_mmq_red(const float * __restrict__ part, int ks, int N, int T, SplitOut so) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, NT = (int64_t) N * T;
    if (i >= NT) return;
    const int t = (int) (i / N), n = (int) (i % N);
    float s = part[i];
    for (int z = 1; z < ks; ++z) s += part[z * NT + i];
    int jj = 0;
    while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
    so.y[jj][(int64_t) t * (so.c0[jj + 1] - so.c0[jj]) + (n - so.c0[jj])] = s;
}

#include "mmq_pf.inc"   // G9_PF_MMQ: k_mmq<1, true, true> with the next k-slice in flight
#include "mmq_sg.inc"   // G9_MMQ_SG: the big Q8_0 v4 prompt GEMMs with the activations in SGPRs, no LDS

// V3: wr [N][nsb + 1] from wsd [N][nsb]: wr[s] = D'(s - 1) / D'(s) (wr[0] = 1), wr[nsb] = D'(nsb - 1); D' = the last
// nonzero D (zero superblocks have zero sub-scales, so any D' works for them)
__global__ void k_wr(const float * __restrict__ wsd, float * __restrict__ wr, int N, int nsb) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float prev = 1.0f;
    for (int s = 0; s < nsb; ++s) {
        const float d = wsd[(size_t) n * nsb + s], de = d != 0.0f ? d : prev;
        wr[(size_t) n * (nsb + 1) + s] = s ? prev / de : 1.0f;
        prev = de;
    }
    wr[(size_t) n * (nsb + 1) + nsb] = prev;
}

// V3 per-16 GEMM (ruby): as k_mmq<2>, but the sub-scales are int8 in units of the superblock D: a 16-weight dot times
// its sub-scale is an integer, the two of a 32-block are summed as ints and take one fmaf with the activation scale;
// acc is rescaled by D_prev / D_cur at every superblock and multiplied by the last D at the end. 18.1 vs 15.5 TOPS in
// isolation (scratch mmq5). K % 256 == 0.
template <bool LD>   // LD and swz: as k_mmq
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2), amdgpu_num_vgpr(128)))
k_mmq3(const int8_t * __restrict__ wq, const int8_t * __restrict__ wsi, const float * __restrict__ wr, const int8_t * __restrict__ xq,
       const float * __restrict__ xd, SplitOut so, int N, int K, int T, int swz) {
    constexpr int BN = 128, BT = 64, KS = 128, KB = KS / 32;
    __shared__ int4 lw[BN][KS / 16 + 1];
    __shared__ int4 lx[BT][KS / 16 + 1];
    __shared__ short lsm[KB * 2][BN];
    __shared__ float lxd[KB][BT], lr[BN];
    const int tid = threadIdx.x, gy = (T + BT - 1) / BT;
    const int n0 = (swz ? blockIdx.x / gy : blockIdx.x) * BN, t0 = (swz ? blockIdx.x % gy : blockIdx.y) * BT;
    const int rg = tid % 16, tg = tid / 16;
    const int nsb = K / 256;
    float acc[8][4] = {};
    for (int k0 = 0; k0 < K; k0 += KS) {
      const bool sb = (k0 & 255) == 0;
      if (LD) {
        int4 rw[BN * KS / 16 / 256], rx[BT * KS / 16 / 256];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rw[u] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        const int v = *(const int *) (wsi + (size_t) min(n0 + tid / 2, N - 1) * (K / 16) + k0 / 16 + 4 * (tid % 2));
        const float rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
        float rr = 0.0f;
        if (sb && tid < BN) rr = wr[(size_t) min(n0 + tid, N - 1) * (nsb + 1) + k0 / 256];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lw[i / (KS / 16)][i % (KS / 16)] = rw[u]; }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
#pragma unroll
        for (int e = 0; e < 4; ++e) lsm[4 * (tid % 2) + e][tid / 2] = (short) (int8_t) (v >> 8 * e);
        lxd[tid % KB][tid / KB] = rd;
        if (sb && tid < BN) lr[tid] = rr;
      } else {
        for (int i = tid; i < BN * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lw[r][c] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BT * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lx[r][c] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        {   // 8 sub-scales a row: two ints a row, one a thread
            const int r = tid / 2, c = tid % 2;
            const int v = *(const int *) (wsi + (size_t) min(n0 + r, N - 1) * (K / 16) + k0 / 16 + 4 * c);
#pragma unroll
            for (int e = 0; e < 4; ++e) lsm[4 * c + e][r] = (short) (int8_t) (v >> 8 * e);
        }
        for (int i = tid; i < BT * KB; i += 256) { const int r = i / KB, c = i % KB; lxd[c][r] = xd[(size_t) min(t0 + r, T - 1) * (K / 32) + k0 / 32 + c]; }
        if (sb && tid < BN) lr[tid] = wr[(size_t) min(n0 + tid, N - 1) * (nsb + 1) + k0 / 256];
      }
        __syncthreads();
        if (sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float r = lr[rg + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] *= r;
            }
        }
#pragma unroll
        for (int b = 0; b < KB; ++b) {
            int4 x[4][2];
            float d[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { x[j][0] = lx[tg + 16 * j][2 * b]; x[j][1] = lx[tg + 16 * j][2 * b + 1]; d[j] = lxd[b][tg + 16 * j]; }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int4 w0 = lw[rg + 16 * i][2 * b], w1 = lw[rg + 16 * i][2 * b + 1];
                const int m0 = lsm[2 * b][rg + 16 * i], m1 = lsm[2 * b + 1][rg + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int s0 = 0, s1 = 0;
                    s0 = __builtin_amdgcn_sdot4(w0.x, x[j][0].x, s0, false); s0 = __builtin_amdgcn_sdot4(w0.y, x[j][0].y, s0, false);
                    s0 = __builtin_amdgcn_sdot4(w0.z, x[j][0].z, s0, false); s0 = __builtin_amdgcn_sdot4(w0.w, x[j][0].w, s0, false);
                    s1 = __builtin_amdgcn_sdot4(w1.x, x[j][1].x, s1, false); s1 = __builtin_amdgcn_sdot4(w1.y, x[j][1].y, s1, false);
                    s1 = __builtin_amdgcn_sdot4(w1.z, x[j][1].z, s1, false); s1 = __builtin_amdgcn_sdot4(w1.w, x[j][1].w, s1, false);
                    const int sm = __mul24(s0, m0) + __mul24(s1, m1);   // |sm| < 2^24 for every V3 type: exact as a float
                    acc[i][j] = fmaf((float) sm, d[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = n0 + rg + 16 * i;
        if (n >= N) continue;
        const float D = wr[(size_t) n * (nsb + 1) + nsb];
        int jj = 0;
        while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
        const int64_t w = so.c0[jj + 1] - so.c0[jj];
        float * y = so.y[jj] + (n - so.c0[jj]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + tg + 16 * j;
            if (t < T) y[(int64_t) t * w] = acc[i][j] * D;
        }
    }
}

bool dq8_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: return true;
        default: return false;
    }
}
static bool dq8_s16(const V4Layout & L) {
    if (L.row && L.r4) return L.r4 >= 4;
    switch (L.type) {
#define G9_C(T) case T: return DQ8<T>::s16;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: return true;
    }
}
static bool dq8_min(const V4Layout & L) {
    if (L.row && L.r4) return false;
    switch (L.type) {
        case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_1: case GGML_TYPE_Q2_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: return true;
        default: return false;
    }
}
bool dq8_v3(const V4Layout & L) {   // superblock D x integer sub-scales (k_mmq3)
    if (L.K % 256) return false;
    if (L.row && L.r4) return true;
    switch (L.type) {
#define G9_C(T) case T: return DQ8D<T>::ok;
        G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K) G9_C(GGML_TYPE_IQ4_XS)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: return false;
    }
}
// matrix 0 of W -> int8 weights at wq (+ scales ws, SP a 32-block; mins wm if not null). V3 (wsi): int8 sub-scales a 16
// at wsi [N][K/16] and the superblock D at wsd [N][K/256] instead of ws (sp must be 2)
void dq8(const DevMat & W, int8_t * wq, float * ws, float * wm, int sp, hipStream_t st, int8_t * wsi, float * wsd) {
    const V4Layout & L = W.L;
    if (L.K % 32) throw std::runtime_error("dq8: K % 32");
    if (sp == 1 && dq8_s16(L)) throw std::runtime_error("dq8: a scale a 16 weights needs SP 2");
    if (wsi && (sp != 2 || !dq8_v3(L))) throw std::runtime_error("dq8: V3 needs SP 2 and a superblock type");
    DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1, L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs, L.N};
    const int64_t n = L.N * (L.K / 32);
    const dim3 gr((unsigned) ((n + 255) / 256));
    const uint8_t * mat = W.mat(0);
    float * m = dq8_min(L) ? wm : nullptr;
    static const bool stg_env = !(getenv("G9_Q8W_STG") && !strcmp(getenv("G9_Q8W_STG"), "0"));   // LDS-staged k_q8w
    const bool stg = stg_env && (p.layout != 0 || p.row_bytes % 4 == 0);
    switch (L.type) {
#define G9_C(T) case T: if (stg) k_q8w<T, true><<<gr, 256, 0, st>>>(mat, p, wq, ws, m, sp, wsi, wsd); \
                        else k_q8w<T, false><<<gr, 256, 0, st>>>(mat, p, wq, ws, m, sp, wsi, wsd); break;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: throw std::runtime_error(std::string("dq8: type ") + ggml_type_name(L.type));
    }
}

void f32_to_f16(const float * x, void * y, int64_t n, hipStream_t s) {
    k_f2h<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n, (__half *) y, n, n);
}

#define G9_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) \
    throw std::runtime_error(std::string("rocblas: ") + rocblas_status_to_string(e_) + " at " #x); } while (0)

hipStream_t stream_own_queue(int n) {
    int dev = 0, cu = 60;
    G9_CK(hipGetDevice(&dev));
    G9_CK(hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev));
    if (n <= 0 || n > cu) n = cu;
    uint32_t mk[2] = {0, 0};   // bit i: CU i in the driver's order, round robin over the shader engines
    for (int i = 0; i < n && i < 64; ++i) mk[i / 32] |= 1u << (i % 32);
    hipStream_t s = nullptr;
    G9_CK(hipExtStreamCreateWithCUMask(&s, 2, mk));
    return s;
}

Gemm::Gemm(hipStream_t s, bool own_queue) : st_(s) {
    rocblas_handle h;
    G9_RB(rocblas_create_handle(&h));
    G9_RB(rocblas_set_stream(h, s));
    h_ = h;
    prof_ = getenv("G9_GEMM_PROF") != nullptr;
    const char * skinny = getenv("G9_GEMM_SKINNY");
    skinny_ = skinny && !strcmp(skinny, "1");
    pipe_ = getenv("G9_GEMM_SYNC") == nullptr && !prof_;
    { if (own_queue) sdq_ = stream_own_queue(0); else G9_CK(hipStreamCreateWithFlags(&sdq_, hipStreamNonBlocking)); }
    for (int i = 0; i < 2; ++i) { G9_CK(hipEventCreateWithFlags(&ev_dq_[i], hipEventDisableTiming)); G9_CK(hipEventCreateWithFlags(&ev_mm_[i], hipEventDisableTiming)); }
}
void Gemm::set_stream(hipStream_t s) {
    st_ = s;
    if (h_ && rocblas_set_stream((rocblas_handle) h_, s) != rocblas_status_success) throw std::runtime_error("gemm: rocblas_set_stream");
}

Gemm::~Gemm() {
    if (getenv("G9_GEMM_SKINNY_TRACE")) {
        std::fprintf(stderr, "gemm: fused skinny launches %llu\n", skinny_dispatches_);
    }
    if (h_) rocblas_destroy_handle((rocblas_handle) h_);
    for (int i = 0; i < 2; ++i) { (void) hipEventDestroy(ev_dq_[i]); (void) hipEventDestroy(ev_mm_[i]); }
    if (sdq_) (void) hipStreamDestroy(sdq_);
}

static void grow(DevBuf & b, size_t bytes, hipStream_t s) {
    if (b.n >= bytes) return;
    G9_CK(hipStreamSynchronize(s));
    b.alloc(bytes);
}

// q4v: the group's int8 rows as one Q8_0 v4 matrix (64-row groups; a superblock is 2 x (fp16 scale, 32 int8), 17 words a lane).
// Scales are stored times Q4V_S and the activations' scales divided by it, so small ones stay normal fp16 numbers.
static constexpr float Q4V_S = 256.0f;
__global__ void k_q4v_pack(const int8_t * __restrict__ wq, const float * __restrict__ ws, const float * __restrict__ wm, float * __restrict__ wm32,
           uint8_t * __restrict__ v4, int64_t N, int K) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;   // lane = row % 64: 64 rows of one superblock a wave
    const int nsb = K / 64, lane = (int) (i % 64);
    const int64_t g = i / 64 / nsb, n = g * 64 + lane;
    const int sb = (int) (i / 64 % nsb);
    if (n >= N) return;
    const int4 * q = (const int4 *) (wq + n * K + sb * 64);
    const int4 a = q[0], b = q[1], c = q[2], d = q[3];
    const float * sc = ws + n * (K / 32) + 2 * sb;
    if (wm) {   // the two 16-halves of a 32-block share one min
        const float * m = wm + n * (K / 16) + 4 * sb;
        const float m0 = m[0], m1 = m[2];
        float * o32 = wm32 + n * (K / 32) + 2 * sb;
        o32[0] = m0; o32[1] = m1;
    }
    const __half f0 = __float2half(sc[0] * Q4V_S), f1 = __float2half(sc[1] * Q4V_S);
    const uint32_t v[16] = {(uint32_t) a.x, (uint32_t) a.y, (uint32_t) a.z, (uint32_t) a.w, (uint32_t) b.x, (uint32_t) b.y, (uint32_t) b.z, (uint32_t) b.w,
                            (uint32_t) c.x, (uint32_t) c.y, (uint32_t) c.z, (uint32_t) c.w, (uint32_t) d.x, (uint32_t) d.y, (uint32_t) d.z, (uint32_t) d.w};
    uint32_t w[17];
    q4v_words(*(const uint16_t *) &f0, *(const uint16_t *) &f1, v, w);
    uint8_t * o = v4 + ((size_t) g * nsb + sb) * 4352;
#pragma unroll
    for (int k = 0; k < 4; ++k) ((int4 *) (o + 1024 * k))[lane] = make_int4((int) w[4 * k], (int) w[4 * k + 1], (int) w[4 * k + 2], (int) w[4 * k + 3]);
    ((uint32_t *) (o + 4096))[lane] = w[16];
}
__global__ void k_q4v_xd(float * __restrict__ xd, const float * __restrict__ xs, float * __restrict__ xs32, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    xd[i] *= 1.0f / Q4V_S;
    if (xs) xs32[i] = xs[2 * i] + xs[2 * i + 1];
}

// q4s: a Q4_K / Q5_K matrix straight from its v4 bytes to k_mmq_sg<true>'s layout: k_q4v_pack's, with whole quants and, in
// the tail word, the two blocks' integer sub-scales and once in 256 k D / D_next (mmq_sg_asm.py). A wave: one 256-k
// superblock of the 64 rows of a row group, so every load and store is contiguous. c: the matrix's first row in the group.
// wm: the mins times Q4S_WS in fp16, then the X outlier columns' weights, then zeros up to a multiple of 32 columns (q4s_qp):
// [row group][columns / 8][64 rows][8], as the second loop of k_mmq_sg<true> reads them.
static constexpr float Q4S_WS = 256.0f;   // small mins stay normal fp16 numbers; the largest may be 255
__host__ __device__ static inline int q4s_qp(int K, int X) { return (K / 32 + X + 31) / 32 * 32; }
static bool q4s_type(const V4Layout & L) {
    return (L.type == GGML_TYPE_Q4_K || L.type == GGML_TYPE_Q5_K) && !L.row && !L.r11 && !L.r4 && L.K % 256 == 0 && L.g == 1 && L.rem == 0;
}
template <ggml_type T>
__global__ void __launch_bounds__(256) k_q4s(const uint8_t * __restrict__ mat, int64_t N, int K, size_t rg_bytes, int64_t c, __half * __restrict__ wm,
                                             uint8_t * __restrict__ v4, int X = 0, const float * __restrict__ wx = nullptr) {
    constexpr int W = T == GGML_TYPE_Q5_K ? 44 : 36, QW = W - 32;   // words a superblock; the first word of the low nibbles
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, u = i / 64;
    const int nb = K / 256, lane = (int) (i % 64), b = (int) (u % nb);
    const int64_t rg = u / nb, nr = rg * 64 + lane, n = c + nr;
    if (nr >= N) return;
    const uint8_t * src = mat + (size_t) rg * rg_bytes + (size_t) b * (W * 256);
    uint32_t w[W];
#pragma unroll
    for (int q = 0; q < W / 4; ++q) {
        const int4 v = ((const int4 *) (src + q * 1024))[lane];
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
    // D of superblock j, a zero one's replaced by the last one's before it that is not (1: none), as k_wr does
    const auto head = [&](int j) { return ((const int4 *) (src + ((int64_t) j - b) * (W * 256)))[lane].x; };
    const auto half = [](uint32_t v) { __half_raw h; h.x = (uint16_t) v; return __half2float(__half(h)); };
    float d = half(w[0]);
    for (int j = b - 1; d == 0.0f && j >= 0; --j) d = half(head(j));
    if (d == 0.0f) d = 1.0f;
    float r = d;
    if (b + 1 < nb) { const float dn = half(head(b + 1)); r = dn != 0.0f ? d / dn : 1.0f; }
    const uint32_t rb = __float_as_uint(r);
    const bool zero = (w[0] & 0x7FFF) == 0;
    const float mn = half(w[0] >> 16);
    // scales and mins, 6 bits each (scale_min_k4): blocks 0 .. 3 in words 1 and 2, the upper ones in word 3 and the top bits
    const uint32_t s0 = w[1] & 0x3F3F3F3F, m0 = w[2] & 0x3F3F3F3F;
    const uint32_t s1 = (w[3] & 0x0F0F0F0F) | ((w[1] >> 2) & 0x30303030), m1 = ((w[3] >> 4) & 0x0F0F0F0F) | ((w[2] >> 2) & 0x30303030);
    const int ol = (int) (n % 64), Qp = q4s_qp(K, X);
    __half * om = wm + n / 64 * 64 * Qp + ol * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) om[b * 512 + j] = __float2half(-(mn * (float) (((j < 4 ? m0 : m1) >> 8 * (j & 3)) & 0xFF)) * Q4S_WS);
    if (b == 0) for (int j = 0; j < Qp - K / 32; ++j) om[(nb + j / 8) * 512 + j % 8] = __float2half(j < X ? wx[n * X + j] * Q4S_WS : 0.0f);
    uint8_t * o = v4 + ((size_t) (n / 64) * (K / 64) + 4 * b) * 4352;
#pragma unroll
    for (int h = 0; h < 4; ++h, o += 4352) {   // 64 weights: blocks 2 h (low nibbles) and 2 h + 1 (high)
        uint32_t q[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t v = w[QW + 8 * h + j];
            q[j] = v & 0x0F0F0F0F; q[8 + j] = (v >> 4) & 0x0F0F0F0F;
            if constexpr (T == GGML_TYPE_Q5_K) {
                q[j] |= ((w[4 + j] >> 2 * h) & 0x01010101) << 4;
                q[8 + j] |= ((w[4 + j] >> (2 * h + 1)) & 0x01010101) << 4;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) ((int4 *) (o + j * 1024))[ol] = make_int4((int) q[4 * j], (int) q[4 * j + 1], (int) q[4 * j + 2], (int) q[4 * j + 3]);
        const uint32_t l = zero ? 0 : ((h < 2 ? s0 : s1) >> 16 * (h & 1)) & 0xFFFF;
        ((uint32_t *) (o + 4096))[ol] = h == 3 ? l << 16 | rb >> 16 : h == 2 ? l | rb << 16 : l;
    }
}
// q4s activations: SwiGLU for k_qx64<true>, and k_glu, the same as a pass of its own for the paths without q4s
__device__ __forceinline__ static float glu_silu(float g) { return g / (1.0f + expf(-g)); }
__global__ void k_glu(float * __restrict__ x, const float * __restrict__ u, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = glu_silu(x[i]) * u[i];
}
// k_qx64: k_qx with a scale per 64 k; xs [T][K/32 + X]: xd * sum32 q, then the X outlier columns as they are, which are
// 0 in the int8 rows. xq, xd: in tiles of 32 tokens, a tile's [K/64][32][64] and [K/64][32], as k_mmq_sg<true> reads them; a last
// tile that is not full has room for all 32 (qx_for). Four floats a lane and 64 k every 16 lanes, so a wave reads 1 KB in one
// piece: with 32 floats a thread every lane read a line of its own, and the kernel took 3 to 4 times as long (the same bits).
// GLU: the rows are silu(x) u (k_gl_silu_mul's numbers), multiplied here instead of in a pass of its own over memory.
template <bool GLU>
__global__ void __launch_bounds__(256) k_qx64(const float * __restrict__ x, const float * __restrict__ u, int64_t ldx, int K, int nt, int8_t * __restrict__ xq,
                                              float * __restrict__ xd, float * __restrict__ xs, int X, const int * __restrict__ idx, const uint32_t * __restrict__ mask) {
    const int e = threadIdx.x % 16, i = (int) blockIdx.x * 16 + threadIdx.x / 16, S = K / 64, t = i / S, b = i % S;   // token t, 64-k block b
    if (t >= nt) return;
    const float4 f = *(const float4 *) (x + (int64_t) t * ldx + b * 64 + 4 * e);
    float v[4] = {f.x, f.y, f.z, f.w};
    if constexpr (GLU) {
        const float4 h = *(const float4 *) (u + (int64_t) t * ldx + b * 64 + 4 * e);
        v[0] = glu_silu(v[0]) * h.x; v[1] = glu_silu(v[1]) * h.y; v[2] = glu_silu(v[2]) * h.z; v[3] = glu_silu(v[3]) * h.w;
    }
    if (X) {
        const uint32_t out = mask[2 * b + e / 8] >> 4 * (e % 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) if (out >> j & 1) v[j] = 0.0f;
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 64));
    const float d = amax / 127.0f;
    int s = 0, pk = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = amax == 0.0f ? 0 : (int) roundf(v[j] / d);
        s += q; pk |= (q & 0xFF) << 8 * j;
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);   // over the 32 k
    const int64_t line = (int64_t) (t / 32 * 32) * S + b * 32 + t % 32;   // the 64 k's place
    ((int *) (xq + line * 64))[e] = pk;
    if (e == 0) xd[line] = d;
    if (e % 8 == 0) {
        const int c = 2 * b + e / 8;
        float * xr = xs + (int64_t) t * (2 * S + X);
        xr[c] = d * (float) s;
        if (c < X) {   // X <= K / 32
            const int64_t at = (int64_t) t * ldx + idx[c];
            xr[2 * S + c] = GLU ? glu_silu(x[at]) * u[at] : x[at];
        }
    }
}
// q4s: the sums xs [T][Q] for k_mmq_sg<true>'s second loop: fp16, [tile of 32 tokens][Qp / 32][32 tokens][32], columns past Q 0.
// A token's row is scaled by the power of two that brings its largest value to 2^13 .. 2^14; mf[t] is that times Q4S_WS.
__global__ void __launch_bounds__(64) k_xs16(const float * __restrict__ xs, int Q, int Qp, int T, uint32_t * __restrict__ xm, float * __restrict__ mf) {
    const int t = blockIdx.x, l = threadIdx.x;
    if (t >= T) return;
    const float * x = xs + (int64_t) t * Q;
    float m = 0.0f;
    for (int i = l; i < Q; i += 64) m = fmaxf(m, fabsf(x[i]));
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    const float f = m > 0.0f && m < 1e30f ? ldexpf(1.0f, max(-100, min(100, 13 - ilogbf(m)))) : 1.0f;
    uint32_t * o = xm + (int64_t) (t / 32 * 32) * (Qp / 2) + (t % 32) * 16;
    for (int i = l; i < Qp / 2; i += 64) {
        const __half a = __float2half(2 * i < Q ? x[2 * i] * f : 0.0f), b = __float2half(2 * i + 1 < Q ? x[2 * i + 1] * f : 0.0f);
        o[i / 16 * 512 + i % 16] = (uint32_t) *(const uint16_t *) &a | (uint32_t) *(const uint16_t *) &b << 16;
    }
    if (l == 0) mf[t] = f * Q4S_WS;
}
// columns idx[0 .. X) of a Q4_K / Q5_K v4 matrix in fp32: w[c + n][X] (k_q4s's layout of the source)
template <ggml_type T>
__global__ void k_q4col(const uint8_t * __restrict__ mat, int64_t N, int K, size_t rg_bytes, int64_t c, const int * __restrict__ idx, int X, float * __restrict__ w) {
    constexpr int W = T == GGML_TYPE_Q5_K ? 44 : 36, QW = W - 32;
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, n = i / X;
    if (n >= N) return;
    const int k = idx[i % X], lane = (int) (n % 64), B = k % 256 / 32, p = k % 32;   // block B of the superblock, weight p of it
    const uint8_t * src = mat + (size_t) (n / 64) * rg_bytes + (size_t) (k / 256) * (W * 256);
    const auto word = [&](int j) { return *(const uint32_t *) (src + j / 4 * 1024 + lane * 16 + j % 4 * 4); };
    const auto half = [](uint32_t v) { __half_raw h; h.x = (uint16_t) v; return __half2float(__half(h)); };
    const uint32_t w0 = word(0), w1 = word(1), w2 = word(2), w3 = word(3);
    const uint32_t s = B < 4 ? w1 & 0x3F3F3F3F : (w3 & 0x0F0F0F0F) | ((w1 >> 2) & 0x30303030);
    const uint32_t m = B < 4 ? w2 & 0x3F3F3F3F : ((w3 >> 4) & 0x0F0F0F0F) | ((w2 >> 2) & 0x30303030);
    uint32_t q = word(QW + B / 2 * 8 + p / 4) >> (8 * (p % 4) + 4 * (B & 1)) & 15;
    if constexpr (T == GGML_TYPE_Q5_K) q |= (word(4 + p / 4) >> (8 * (p % 4) + B) & 1) << 4;
    const int sh = 8 * (B & 3);
    w[(c + n) * X + i % X] = half(w0) * (float) ((s >> sh & 0xFF) * q) - half(w0 >> 16) * (float) (m >> sh & 0xFF);
}

void Gemm::calibrate(bool on, int64_t max_k) {
    calib_ = on; calib_k_ = max_k;
    if (on) return;
    calib_done_ = true;
    G9_CK(hipStreamSynchronize(st_)); G9_CK(hipStreamSynchronize(sdq_));
    sched_.clear(); cur_.clear();   // groups without their columns
    slot_mat_[0] = slot_mat_[1] = Grp(); slot_pos_[0] = slot_pos_[1] = -1;
}

// The scale of a 64-block is its largest value. A column's worth: the sum over the tokens in which it is that value of its
// square less the square of the runner-up. The best XC / 4 columns leave, then the rest is weighed again.
void Gemm::pick_columns(const Grp & g, const float * x, int64_t ldx, int nt) {
    const int64_t K = g.w[0]->L.K;
    std::vector<float> h((size_t) nt * ldx);
    G9_CK(hipStreamSynchronize(st_));
    G9_CK(hipMemcpy(h.data(), x, ((size_t) (nt - 1) * ldx + K) * 4, hipMemcpyDeviceToHost));
    std::vector<int> idx;
    std::vector<uint32_t> mask(K / 32, 0);
    while ((int) idx.size() < XC) {
        std::vector<double> worth(K, 0.0);
        for (int t = 0; t < nt; ++t)
            for (int64_t b = 0; b < K; b += 64) {
                const float * v = h.data() + t * ldx + b;
                int at = 0; float m1 = 0.0f, m2 = 0.0f;
                for (int j = 0; j < 64; ++j) {
                    const float a = fabsf(v[j]);
                    if (a > m1) { m2 = m1; m1 = a; at = j; } else if (a > m2) m2 = a;
                }
                worth[b + at] += (double) m1 * m1 - (double) m2 * m2;
            }
        for (int r = 0; r < XC / 4; ++r) {
            int k = (int) (std::max_element(worth.begin(), worth.end()) - worth.begin());
            if (worth[k] <= 0.0) for (k = 0; mask[k / 32] >> k % 32 & 1; ) ++k;   // nothing left to gain: any column not taken yet
            worth[k] = -1.0;
            idx.push_back(k);
            mask[k / 32] |= 1u << k % 32;
            for (int t = 0; t < nt; ++t) h[t * ldx + k] = 0.0f;
        }
    }
    auto c = std::make_unique<XCol>();
    c->w.alloc((size_t) g.N() * XC * 4); c->idx.alloc(XC * 4); c->mask.alloc(mask.size() * 4);
    G9_CK(hipMemcpy(c->idx.p, idx.data(), XC * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(c->mask.p, mask.data(), mask.size() * 4, hipMemcpyHostToDevice));
    int64_t at = 0;
    for (int j = 0; j < g.n; ++j) {
        const V4Layout & L = g.w[j]->L;
        const unsigned gr = (unsigned) ((L.N * XC + 255) / 256);
        if (L.type == GGML_TYPE_Q5_K) k_q4col<GGML_TYPE_Q5_K><<<gr, 256, 0, st_>>>(g.w[j]->mat(0), L.N, (int) K, L.rg_bytes, at, c->idx.as<int>(), XC, c->w.as<float>());
        else k_q4col<GGML_TYPE_Q4_K><<<gr, 256, 0, st_>>>(g.w[j]->mat(0), L.N, (int) K, L.rg_bytes, at, c->idx.as<int>(), XC, c->w.as<float>());
        at += L.N;
    }
    G9_CK(hipStreamSynchronize(st_));
    xcol_[g.w[0]] = std::move(c);
}

size_t Gemm::Grp::raw_bytes() const {
    const int64_t Nt = N(), K = w[0]->L.K;
    return (size_t) Nt * K + (size_t) Nt * (K / 32) * sp * 4 + (mn ? (size_t) Nt * (K / 16) * 4 : 0);
}
size_t Gemm::Grp::m32_off() const { return (size_t) ((N() + 63) / 64) * (size_t) (w[0]->L.K / 64) * 4352; }
size_t Gemm::Grp::bytes() const {
    if (q4s) return m32_off() + (size_t) ((N() + 63) / 64 * 64) * q4s_qp((int) w[0]->L.K, xc ? XC : 0) * 2;
    if (q4v) return m32_off() + (mn ? (size_t) N() * mk() * 4 : 0);
    const int64_t Nt = N(), K = w[0]->L.K;
    if (!i8) return (size_t) Nt * K * 2;
    if (v3) return (size_t) Nt * K + (mn ? (size_t) Nt * (K / 16) * 4 : 0) + (size_t) Nt * (K / 16) + (size_t) Nt * (K / 256) * 4 +
                   (size_t) Nt * (K / 256 + 1) * 4;
    return raw_bytes();
}

void Gemm::dq_group(const Grp & g, void * dst, bool trans, hipStream_t s) {
    const int64_t Nt = g.N(), K = g.w[0]->L.K;
    if (g.q4s) {   // [Q8_0 v4 with sub-scales][wm32 Nt x K/32]
        int64_t c = 0;
        for (int j = 0; j < g.n; ++j) {
            const V4Layout & L = g.w[j]->L;
            const unsigned gr = (unsigned) (((L.N + 63) / 64 * (K / 256) * 64 + 255) / 256);
            __half * wm = (__half *) ((uint8_t *) dst + g.m32_off());
            const int X = g.xc ? XC : 0;
            const float * wx = g.xc ? g.xc->w.as<float>() : nullptr;
            if (L.type == GGML_TYPE_Q5_K) k_q4s<GGML_TYPE_Q5_K><<<gr, 256, 0, s>>>(g.w[j]->mat(0), L.N, (int) K, L.rg_bytes, c, wm, (uint8_t *) dst, X, wx);
            else k_q4s<GGML_TYPE_Q4_K><<<gr, 256, 0, s>>>(g.w[j]->mat(0), L.N, (int) K, L.rg_bytes, c, wm, (uint8_t *) dst, X, wx);
            c += L.N;
        }
        return;
    }
    if (g.i8 && g.v3) {   // [wq Nt x K][wm Nt x K/16 f32 (affine only)][wsi Nt x K/16 i8][wsd Nt x K/256][wr Nt x (K/256 + 1)]
        int8_t * wq = (int8_t *) dst;
        float * wm = (float *) (wq + (size_t) Nt * K);
        int8_t * wsi = (int8_t *) (wm + (g.mn ? (size_t) Nt * (K / 16) : 0));
        float * wsd = (float *) (wsi + (size_t) Nt * (K / 16)), * wr = wsd + (size_t) Nt * (K / 256);
        int64_t c = 0;
        for (int j = 0; j < g.n; ++j) {
            dq8(*g.w[j], wq + (size_t) c * K, nullptr, g.mn ? wm + (size_t) c * (K / 16) : nullptr, 2, s, wsi + (size_t) c * (K / 16),
                wsd + (size_t) c * (K / 256));
            c += g.w[j]->L.N;
        }
        k_wr<<<(unsigned) ((Nt + 255) / 256), 256, 0, s>>>(wsd, wr, (int) Nt, (int) (K / 256));
        return;
    }
    if (g.i8) {   // [wq Nt x K][ws Nt x K/32 sp][wm Nt x K/16]
        int8_t * wq = g.q4v ? raw_.as<int8_t>() : (int8_t *) dst;
        float * ws = (float *) (wq + (size_t) Nt * K), * wm = g.mn ? ws + (size_t) Nt * (K / 32) * g.sp : nullptr;
        int64_t c = 0;
        for (int j = 0; j < g.n; ++j) {
            dq8(*g.w[j], wq + (size_t) c * K, ws + (size_t) c * (K / 32) * g.sp, wm ? wm + (size_t) c * (K / 16) : nullptr, g.sp, s);
            c += g.w[j]->L.N;
        }
        if (g.q4v) {
            const int64_t n = (Nt + 63) / 64 * 64 * (K / 64);
            k_q4v_pack<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(wq, ws, wm, (float *) ((uint8_t *) dst + g.m32_off()), (uint8_t *) dst, Nt, (int) K);
        }
        return;
    }
    int64_t c = 0;
    for (int j = 0; j < g.n; ++j) {
        dq_f16(*g.w[j], 0, (__half *) dst + (trans ? c : c * K), trans, s, trans ? Nt : 0);
        c += g.w[j]->L.N;
    }
}

// slot i & 1 <- group i of the schedule, on the dequant stream, once GEMM i - 2 (the slot's last reader) is done
void Gemm::prefetch(int i) {
    if (!pipe_ || i >= (int) sched_.size()) return;
    const int s = i & 1;
    const Grp & g = sched_[i];
    if (g.q8v) return;   // read in place: nothing to dequantise; run_i8 prefetches i + 1 when it runs
    if (g.q4s) return;   // packed in turn by run_i8: beside the prompt's kernels k_q4s slowed them by more than it takes alone
    const size_t bytes = g.bytes();
    if (slot_[s].n < bytes) {   // grow: both streams idle first
        G9_CK(hipStreamSynchronize(st_)); G9_CK(hipStreamSynchronize(sdq_));
        slot_[s].alloc(bytes);
    }
    if (g.q4v) {
        if (raw_.n < g.raw_bytes()) {
            G9_CK(hipStreamSynchronize(st_)); G9_CK(hipStreamSynchronize(sdq_));
            raw_.alloc(g.raw_bytes());
        }
        if (s) G9_CK(hipStreamWaitEvent(sdq_, ev_mm_[0], 0));   // an off-schedule chunk filled raw_ on st_, always for slot 0
    }
    G9_CK(hipStreamWaitEvent(sdq_, ev_mm_[s], 0));
    dq_group(g, slot_[s].p, true, sdq_);
    G9_CK(hipEventRecord(ev_dq_[s], sdq_));
    slot_mat_[s] = g; slot_pos_[s] = i;
}

void Gemm::begin() {
    if (!cur_.empty()) sched_ = cur_;   // the order the last chunk ran its matmuls in
    cur_.clear(); pos_ = 0; off_ = false;
    slot_mat_[0] = slot_mat_[1] = Grp(); slot_pos_[0] = slot_pos_[1] = -1;
    prefetch(0);
}

void Gemm::run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt) {
    if (ldo != W.L.N && ldo >= W.L.N && skinny_ && !xjoin && (skinny_force_ || int8_path(W))) {
        const auto route = skinny_route(W.L, ldx, nt, skinny_force_);
        if (route != SkinnyRoute::None) {
            run_skinny(W, x, ldx, out, ldo, nt, route, st_);
            ++skinny_dispatches_;
            return;
        }
    }
    if (ldo != W.L.N) throw std::runtime_error("gemm: ldo != N");
    const DevMat * w1 = &W;
    run_multi(&w1, 1, x, ldx, &out, nt);
}

void Gemm::run_glu(const DevMat & W, float * g, const float * u, float * out, int nt) {
    glu_u_ = u;
    const DevMat * w1 = &W;
    run_multi(&w1, 1, g, W.L.K, &out, nt);
    glu_u_ = nullptr;
}

void Gemm::run_f32(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt) {
    const V4Layout & L = W.L;
    if (L.K % 32 || (L.type != GGML_TYPE_F32 && L.type != GGML_TYPE_F16 && L.type != GGML_TYPE_BF16)) return run(W, x, ldx, out, ldo, nt);
    grow(wf32_, (size_t) L.N * L.K * 4, st_);
    const DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1, L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs, L.N};
    const dim3 grid((unsigned) ((L.N * (L.K / 32) + 255) / 256));
    float * w = wf32_.as<float>();
    if (L.type == GGML_TYPE_F32) k_dq_f32<0><<<grid, 256, 0, st_>>>(W.mat(0), p, w);
    else if (L.type == GGML_TYPE_F16) k_dq_f32<1><<<grid, 256, 0, st_>>>(W.mat(0), p, w);
    else k_dq_f32<2><<<grid, 256, 0, st_>>>(W.mat(0), p, w);
    const float one = 1.0f, zero = 0.0f;
    G9_RB(rocblas_sgemm((rocblas_handle) h_, rocblas_operation_transpose, rocblas_operation_none, (rocblas_int) L.N, nt, (rocblas_int) L.K,
                        &one, w, (rocblas_int) L.K, x, (rocblas_int) ldx, &zero, out, (rocblas_int) ldo));
}

static bool gemm_i8on() { static const bool v = !(getenv("G9_GEMM_I8") && !strcmp(getenv("G9_GEMM_I8"), "0")); return v; }
bool Gemm::int8_path(const DevMat & W) { return gemm_i8on() && W.L.K % 128 == 0 && dq8_supported(W.L.type); }

void Gemm::run_multi(const DevMat * const * W, int nw, const float * x, int64_t ldx, float * const * out, int nt) {
    if (nw < 1 || nw > 4) throw std::runtime_error("gemm: 1 .. 4 matrices");
    Grp g; g.n = nw;
    g.i8 = gemm_i8on() && W[0]->L.K % 128 == 0;
    for (int j = 0; j < nw; ++j) {
        g.w[j] = W[j];
        if (W[j]->L.K != W[0]->L.K) throw std::runtime_error("gemm: K differs in a group");
        g.i8 = g.i8 && dq8_supported(W[j]->L.type);
    }
    const auto glu = [&] {   // the SwiGLU product, for the paths that read it from x
        if (!glu_u_) return;
        k_glu<<<(unsigned) (((int64_t) nt * W[0]->L.K + 255) / 256), 256, 0, st_>>>(const_cast<float *>(x), glu_u_, (int64_t) nt * W[0]->L.K);
        glu_u_ = nullptr;
    };
    // Benchmark controls can force a route. Normal dispatch admits the
    // entire group against the native int8 crossover before any launch.
    if (skinny_ && !xjoin && (skinny_force_ || g.i8)) {
        SkinnyRoute routes[4];
        bool supported = true;
        for (int j = 0; j < nw; ++j) {
            routes[j] = skinny_route(W[j]->L, ldx, nt, skinny_force_);
            supported &= routes[j] != SkinnyRoute::None;
        }
        if (supported) {
            glu();
            for (int j = 0; j < nw; ++j) run_skinny(*W[j], x, ldx, out[j], W[j]->L.N, nt, routes[j], st_);
            skinny_dispatches_ += nw;
            return;
        }
    }
    if (g.i8)
        for (int j = 0; j < nw; ++j) { if (dq8_s16(W[j]->L)) g.sp = 2; if (dq8_min(W[j]->L)) g.mn = true; }
    static const bool v3on = !(getenv("G9_GEMM_V3") && !strcmp(getenv("G9_GEMM_V3"), "0"));   // per-16 groups on k_mmq3
    if (g.i8 && g.sp == 2 && v3on) {
        g.v3 = true;
        for (int j = 0; j < nw; ++j) g.v3 = g.v3 && dq8_v3(W[j]->L);
    }
    static const bool q8von = !(getenv("G9_MMQ_Q8V") && !strcmp(getenv("G9_MMQ_Q8V"), "0"));   // Q8_0 v4 read in k_mmq
    if (g.i8 && !g.v3 && g.sp == 1 && !g.mn && q8von) {
        g.q8v = true;
        for (int j = 0; j < nw; ++j) {
            const V4Layout & L = W[j]->L;
            g.q8v = g.q8v && L.type == GGML_TYPE_Q8_0 && !L.row && L.g == 2 && L.W == 17 && L.rem == 0 && L.K % 128 == 0;
        }
    }
    static const char * q4ve = getenv("G9_MMQ_Q4V");   // repack for the Q8_0 v4 kernels
    const bool q4von = q4ve && *q4ve ? strcmp(q4ve, "0") != 0 : q4v_def_;
    g.q4v = g.i8 && !g.v3 && !g.q8v && g.sp == 1 && q4von;
    for (int j = 0; j < nw; ++j) g.q4v = g.q4v && (W[j]->L.type == GGML_TYPE_Q4_K || W[j]->L.type == GGML_TYPE_Q5_K);   // the others are not measured
    const int64_t N = g.N(), K = W[0]->L.K;
    // integer sub-scales on k_mmq_sg<true>: the shapes that kernel is for, and enough tokens that split-K would be off
    static const bool q4son = !(getenv("G9_MMQ_Q4S") && !strcmp(getenv("G9_MMQ_Q4S"), "0"));
    if (g.q4v && q4son && calib_done_ && !xjoin && N >= 2048 && (N + 127) / 128 * ((nt + 63) / 64) >= 120 && (int64_t) nt * K < ((int64_t) 1 << 31) &&
        (size_t) (K / 64) * 4352 * (size_t) ((N + 63) / 64) < ((size_t) 1 << 32)) {
        g.q4s = true;
        for (int j = 0; j < nw; ++j) g.q4s = g.q4s && q4s_type(W[j]->L);
        g.q4v = !g.q4s;
    }
    if (!g.q4s) glu();
    if (g.i8 && K % 256 == 0 && K / 32 >= XC && !xjoin) {   // outlier columns: of the same matrices, whatever nt is
        const auto it = xcol_.find(W[0]);
        if (g.q4s && it != xcol_.end() && it->second->w.n == (size_t) N * XC * 4) g.xc = it->second.get();
        bool all = calib_ && it == xcol_.end() && K <= calib_k_ && N >= 2048;
        for (int j = 0; j < nw; ++j) all = all && q4s_type(W[j]->L);
        if (all) pick_columns(g, x, ldx, nt);
    }
    static const bool f32out = getenv("G9_GEMM_OUT") && !strcmp(getenv("G9_GEMM_OUT"), "f32");
    static const bool notrans = getenv("G9_GEMM_NT") != nullptr;   // weights [N][K] (T, N GEMM) instead of [K][N] (N, N)
    if (f32out && nw > 1) throw std::runtime_error("gemm: G9_GEMM_OUT=f32 with a group");
    if (g.i8) { run_i8(g, x, ldx, out, nt); return; }
    if (xjoin) throw std::runtime_error("gemm: a split input needs the int8 path");
    grow(xh_, (size_t) nt * K * 2, st_);
    if (!f32out) grow(oh_, (size_t) nt * N * 2, st_);
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nx = (int64_t) nt * K;
    k_f2h<<<(unsigned) ((nx + 255) / 256), 256, 0, st_>>>(x, ldx, xh_.as<__half>(), K, nx);
    const int i = pos_++;
    cur_.push_back(g);
    const void * wp;
    int slot = -1;
    if (pipe_ && !notrans && !off_ && slot_pos_[i & 1] == i && slot_mat_[i & 1] == g) {   // prefetched
        slot = i & 1;
        G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));
        wp = slot_[slot].p;
        prefetch(i + 1);
    } else {   // off the schedule (first chunk, or a different order): dequantise here into slot 0, no more prefetch this chunk
        if (!off_) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
        grow(slot_[0], (size_t) N * K * 2, st_);
        dq_group(g, slot_[0].p, !notrans, st_);
        wp = slot_[0].p;
    }
    if (prof_) G9_CK(hipEventRecord(e1, st_));
    const float a = 1.0f, b = 0.0f;
    const rocblas_operation opA = notrans ? rocblas_operation_transpose : rocblas_operation_none;
    const rocblas_int lda = notrans ? (rocblas_int) K : (rocblas_int) N;
    rocblas_handle h = (rocblas_handle) h_;
    if (f32out)
        G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &a, wp, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, &b, out[0], rocblas_datatype_f32_r, (rocblas_int) N, out[0], rocblas_datatype_f32_r,
            (rocblas_int) N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    else {
        G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &a, wp, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, &b, oh_.p, rocblas_datatype_f16_r, (rocblas_int) N, oh_.p, rocblas_datatype_f16_r,
            (rocblas_int) N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        const int64_t no = (int64_t) nt * N;
        if (nw == 1) k_h2f<<<(unsigned) ((no + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, out[0], N, no);
        else {
            SplitOut so{};
            so.n = nw; so.c0[0] = 0;
            for (int j = 0; j < nw; ++j) { so.y[j] = out[j]; so.c0[j + 1] = so.c0[j] + W[j]->L.N; }
            k_h2f_split<<<(unsigned) ((no + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, so, no);
        }
    }
    // slot 0 on the off path too: a later prefetch into it (the next chunk's begin) must wait for this read
    G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));
    if (prof_) {
        G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
        float t1, t2; G9_CK(hipEventElapsedTime(&t1, e0, e1)); G9_CK(hipEventElapsedTime(&t2, e1, e2));
        dq_ms += t1; mm_ms += t2;
        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1); (void) hipEventDestroy(e2);
    }
}

void Gemm::run_h(const DevMat & W, const void * x, void * out, int nt) {
    const DevMat * w1 = &W;
    run_multi_h(&w1, 1, x, out, nt);
}

void Gemm::run_multi_h(const DevMat * const * W, int nw, const void * x, void * out, int nt) {
    if (nw < 1 || nw > 4) throw std::runtime_error("gemm: 1 .. 4 matrices");
    Grp g; g.n = nw;
    for (int j = 0; j < nw; ++j) {
        g.w[j] = W[j];
        if (W[j]->L.K != W[0]->L.K) throw std::runtime_error("gemm: K differs in a group");
    }
    const int64_t N = g.N(), K = W[0]->L.K;
    const int i = pos_++;
    cur_.push_back(g);
    const void * wp = nullptr;
    int slot = -1;
    if (pipe_ && !off_ && slot_pos_[i & 1] == i && slot_mat_[i & 1] == g) {
        slot = i & 1;
        G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));
        wp = slot_[slot].p;
        prefetch(i + 1);
    } else {
        if (!off_) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
        grow(slot_[0], (size_t) N * K * 2, st_);
        dq_group(g, slot_[0].p, true, st_);
        wp = slot_[0].p;
    }
    const uint16_t ah = 0x3C00, bh = 0;
    // G9_GEMM_BTRANS: transpose B (x [nt][K] -> [K][nt]) and run rocBLAS NT instead of NN (helps gfx900 medium-N tiles).
    static const int btrans_env = getenv("G9_GEMM_BTRANS") ? atoi(getenv("G9_GEMM_BTRANS")) : 0;
    const bool use_nt = btrans_env == 2 || (btrans_env == 1 && nt >= 32 && N <= 12288 && !(K <= 2048 && nt >= 1024));
    rocblas_handle h = (rocblas_handle) h_;
    if (use_nt) {
        grow(xh_, (size_t) nt * K * 2, st_);
        h_trans(x, xh_.p, nt, (int) K, st_);
        G9_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose, (rocblas_int) N, nt, (rocblas_int) K,
            &ah, wp, rocblas_datatype_f16_r, (rocblas_int) N, xh_.p, rocblas_datatype_f16_r, nt,
            &bh, out, rocblas_datatype_f16_r, (rocblas_int) N, out, rocblas_datatype_f16_r, (rocblas_int) N,
            rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0));
    } else {
        G9_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K,
            &ah, wp, rocblas_datatype_f16_r, (rocblas_int) N, x, rocblas_datatype_f16_r, (rocblas_int) K,
            &bh, out, rocblas_datatype_f16_r, (rocblas_int) N, out, rocblas_datatype_f16_r, (rocblas_int) N,
            rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0));
    }
    G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));
}


// LoRA beside the weights. A [r][K]; B in groups of four rows, [r / 4][N][4], r a multiple of 4: a lane reads 8 bytes at a time,
// and the loads of several steps are in flight together (reading by twos and row by row took 3 to 4 times as long).
typedef _Float16 lr_h4 __attribute__((ext_vector_type(4)));
typedef float lr_f4 __attribute__((ext_vector_type(4)));
typedef const __attribute__((address_space(4))) float * lr_cptr;   // the same for every lane: scalar loads

// Two rows of A a group: the lanes' partial sums, then a tree of 16 x 16 (a fixed order).
__global__ void k_lora_a(LowRankMul m, const float * __restrict__ x, float * __restrict__ ax) {
    __shared__ float l[2][256];
    const int tid = threadIdx.x, row = 2 * blockIdx.x, t = blockIdx.y, R = m.r0[m.n];
    int j = 0;
    while (row >= m.r0[j + 1]) ++j;   // r is a multiple of 4: both rows are pair j's
    const int K4 = m.K / 4;
    const lr_h4 * A0 = (const lr_h4 *) m.A[j] + (size_t) (row - m.r0[j]) * K4, * A1 = A0 + K4;
    const lr_f4 * v = (const lr_f4 *) (x + (size_t) t * m.K);
    lr_f4 s0 = 0.0f, s1 = 0.0f;
#pragma unroll 6
    for (int k = tid; k < K4; k += 256) {
        const lr_f4 y = v[k];
        s0 += __builtin_convertvector(A0[k], lr_f4) * y;
        s1 += __builtin_convertvector(A1[k], lr_f4) * y;
    }
    float a[2] = {(s0.x + s0.y) + (s0.z + s0.w), (s1.x + s1.y) + (s1.z + s1.w)};
    l[0][tid] = a[0]; l[1][tid] = a[1];
    __syncthreads();
    if (tid < 16)
        for (int q = 0; q < 2; ++q) { float s = 0; for (int i = 0; i < 16; ++i) s += l[q][tid + 16 * i]; a[q] = s; }
    __syncthreads();
    if (tid < 16) { l[0][tid] = a[0]; l[1][tid] = a[1]; }
    __syncthreads();
    if (tid < 2) { float s = 0; for (int i = 0; i < 16; ++i) s += l[tid][i]; ax[(size_t) t * R + row + tid] = s; }
}

// sum over r of B[r][n] * y[r]
__device__ __forceinline__ float lora_row(const void * B, int N, int n, int r, const float * y) {
    const lr_h4 * b = (const lr_h4 *) B + n;
    lr_cptr c = (lr_cptr) y;
    float a = 0;
#pragma unroll 12
    for (int i = 0; i < r / 4; ++i) {
        const lr_f4 w = __builtin_convertvector(b[(size_t) i * N], lr_f4);
        a += w.x * c[4 * i] + w.y * c[4 * i + 1] + w.z * c[4 * i + 2] + w.w * c[4 * i + 3];
    }
    return a;
}

__global__ void k_lora_b(LowRankMul m, const float * __restrict__ ax) {
    const int g = blockIdx.x, t = blockIdx.y;
    int j = 0;
    while (g >= m.g0[j + 1]) ++j;
    const int N = m.N[j], n = (g - m.g0[j]) * 256 + threadIdx.x;
    if (n >= N) return;
    m.y[j][(size_t) t * N + n] += m.s[j] * lora_row(m.B[j], N, n, m.r0[j + 1] - m.r0[j], ax + (size_t) t * m.r0[m.n] + m.r0[j]);
}

// gate (pair 0) and up (pair 1) plus their LoRA, the SwiGLU, its fp32 (down's LoRA reads it) and its q8_1
__global__ void k_lora_glu(LowRankMul m, const float * __restrict__ ax, float * __restrict__ h, block_q8_1 * __restrict__ q) {
    const int t = blockIdx.y, N = m.N[0], n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;   // N % 32 == 0: whole blocks
    const float * y = ax + (size_t) t * m.r0[2];
    const float g = m.y[0][(size_t) t * N + n] + m.s[0] * lora_row(m.B[0], N, n, m.r0[1], y);
    const float u = m.y[1][(size_t) t * N + n] + m.s[1] * lora_row(m.B[1], N, n, m.r0[2] - m.r0[1], y + m.r0[1]);
    const float x = (g / (1.0f + expf(-g))) * u;
    h[(size_t) t * N + n] = x;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t c = amax == 0.0f ? 0 : roundf(x / d);
    int sum = c;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = q + (size_t) t * (N / 32) + n / 32;
    b->qs[n % 32] = c;
    if (n % 32 == 0) b->ds = make_half2(d, d * sum);
}

// B's [r / 4][N][4] fp16 -> [r][N] fp32, for the GEMM
__global__ void k_lora_b32(const __half * __restrict__ x, float * __restrict__ y, int N, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int64_t g = i / 4 / N, c = i / 4 % N;
    y[(g * 4 + i % 4) * N + c] = __half2float(x[i]);
}

void low_rank_glu(const LowRankMul & m, const float * x, float * ax, float * h, void * q8, int nt, hipStream_t s) {
    low_rank_ax(m, x, ax, nt, s);
    k_lora_glu<<<dim3((m.N[0] + 255) / 256, nt), 256, 0, s>>>(m, ax, h, (block_q8_1 *) q8);
}

void low_rank_ax(const LowRankMul & m, const float * x, float * ax, int nt, hipStream_t s) {
    k_lora_a<<<dim3((m.r0[m.n] + 1) / 2, nt), 256, 0, s>>>(m, x, ax);
}

void low_rank_mv(const LowRankMul & m, const float * x, float * ax, int nt, hipStream_t s) {
    low_rank_ax(m, x, ax, nt, s);
    k_lora_b<<<dim3(m.g0[m.n], nt), 256, 0, s>>>(m, ax);
}

void Gemm::low_rank(const LowRankMul & m, const float * x, int nt) {
    rocblas_handle h = (rocblas_handle) h_;
    const int R = m.r0[m.n], K = m.K;
    size_t nb = 0;
    for (int j = 0; j < m.n; ++j) nb = std::max(nb, (size_t) m.N[j] * (m.r0[j + 1] - m.r0[j]));
    grow(lra_, (size_t) R * K * 4, st_);
    grow(lrb_, nb * 4, st_);
    grow(lry_, (size_t) nt * R * 4, st_);
    for (int j = 0; j < m.n; ++j) {
        const int64_t n = (int64_t) (m.r0[j + 1] - m.r0[j]) * K;
        k_h2f<<<(unsigned) ((n + 255) / 256), 256, 0, st_>>>((const __half *) m.A[j], K, lra_.as<float>() + (size_t) m.r0[j] * K, K, n);
    }
    const float one = 1.0f, zero = 0.0f;
    G9_RB(rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, R, nt, K, &one, lra_.as<float>(), K, x, K, &zero, lry_.as<float>(), R));
    for (int j = 0; j < m.n; ++j) {
        const int r = m.r0[j + 1] - m.r0[j], N = m.N[j];
        const int64_t n = (int64_t) r * N;
        k_lora_b32<<<(unsigned) ((n + 255) / 256), 256, 0, st_>>>((const __half *) m.B[j], lrb_.as<float>(), N, n);
        G9_RB(rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, N, nt, r, &m.s[j], lrb_.as<float>(), N, lry_.as<float>() + m.r0[j], R, &one, m.y[j], N));
    }
}

void Gemm::qx_for(int nt, int64_t K, int8_t ** xq, float ** xd, float ** xs, bool need_xs) {
    const size_t nt32 = ((size_t) nt + 31) / 32 * 32;   // whole tiles (k_qx64)
    const size_t xqb = nt32 * K, xdb = nt32 * (K / 32) * 4, xsb = need_xs ? (size_t) nt * (K / 16) * 4 : 0;
    grow(qx_, xqb + xdb + xsb + 64, st_);
    *xq = qx_.as<int8_t>();
    *xd = (float *) (*xq + xqb); *xs = need_xs ? (float *) ((uint8_t *) *xd + xdb) : nullptr;
}

void Gemm::run_i8(const Grp & g, const float * x, int64_t ldx, float * const * out, int nt) {
    const int64_t N = g.N(), K = g.w[0]->L.K;
    const bool pre = !g.q4s && pq_x_ == x && pq_nt_ == nt && pq_K_ == K && ldx == K && !xjoin;   // x's int8 rows are in qx_ already
    pq_x_ = nullptr;
    const size_t xqb = (size_t) nt * K, xdb = (size_t) nt * (K / 32) * 4, xsb = g.mn ? (size_t) nt * (K / 16) * 4 : 0;
    int8_t * xq; float * xd, * xs;
    qx_for(nt, K, &xq, &xd, &xs, g.mn || pre);
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nb = (int64_t) nt * (K / 32);
    if (xjoin) {
        grow(qh_, (xqb + xdb + xsb) / 2 + 64, st_);
        int8_t * hq = qh_.as<int8_t>();
        float * hd = (float *) (hq + xqb / 2), * hs = g.mn ? (float *) ((uint8_t *) hd + xdb / 2) : nullptr;
        (even_ ? launch_qx<true> : launch_qx<false>)(x, K / 2, K / 2, nb / 2, hq, hd, hs, st_);
        const int nr = (int) (nt * (K / 2 / xj_kd));
        xjoin(hq, xq, xj_kd / 4, nr);
        xjoin(hd, xd, xj_kd / 32, nr);
        if (g.mn) xjoin(hs, xs, xj_kd / 16, nr);
    } else if (g.q4s)
    (glu_u_ ? k_qx64<true> : k_qx64<false>)<<<(unsigned) ((nb / 2 + 15) / 16), 256, 0, st_>>>(x, glu_u_, ldx, (int) K, nt, xq, xd, xs, g.xc ? XC : 0,
        g.xc ? g.xc->idx.as<int>() : nullptr, g.xc ? g.xc->mask.as<uint32_t>() : nullptr);
    else if (!pre)
    (even_ ? launch_qx<true> : launch_qx<false>)(x, ldx, K, nb, xq, xd, g.mn ? xs : nullptr, st_);
    const int i = pos_++;
    cur_.push_back(g);
    const void * wp = nullptr;
    int slot = -1;
    if (g.q8v) {   // no slot: matmul i + 1's weights may go into slot (i + 1) & 1 now (its last reader, i - 1, is queued)
        if (pipe_ && !off_ && i < (int) sched_.size() && sched_[i] == g) prefetch(i + 1);
    } else if (g.q4s && !off_) {   // in matmul i's own slot: a prefetch for i + 1 fills the other
        slot = i & 1;
        if (slot_pos_[slot] >= 0) G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));   // another group was prefetched into it
        slot_pos_[slot] = -1;
        grow(slot_[slot], g.bytes(), st_);
        dq_group(g, slot_[slot].p, true, st_);
        wp = slot_[slot].p;
        if (pipe_ && i < (int) sched_.size() && sched_[i] == g) prefetch(i + 1);
    } else if (pipe_ && !off_ && slot_pos_[i & 1] == i && slot_mat_[i & 1] == g) {   // prefetched
        slot = i & 1;
        G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));
        wp = slot_[slot].p;
        prefetch(i + 1);
    } else {
        if (!off_) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
        grow(slot_[0], g.bytes(), st_);
        if (g.q4v) grow(raw_, g.raw_bytes(), st_);
        dq_group(g, slot_[0].p, true, st_);
        wp = slot_[0].p;
    }
    if (prof_) G9_CK(hipEventRecord(e1, st_));
    const int8_t * wq = (const int8_t *) wp;
    const float * ws = wq ? (const float *) (wq + (size_t) N * K) : nullptr, * wm = !ws || g.v3 ? ws : ws + (size_t) N * (K / 32) * g.sp;
    Q8Src q8{};
    if (g.q8v) {
        q8.n = g.n; q8.c0[0] = 0;
        for (int j = 0; j < g.n; ++j) { q8.base[j] = g.w[j]->mat(0); q8.rg_bytes[j] = g.w[j]->L.rg_bytes; q8.c0[j + 1] = q8.c0[j] + g.w[j]->L.N; }
    }
    if (g.q4s) {
        q8.n = 1; q8.c0[0] = 0; q8.c0[1] = N; q8.base[0] = (const uint8_t *) wp; q8.rg_bytes[0] = (size_t) (K / 64) * 4352;
    }
    if (g.q4v) {   // the whole group is one matrix
        q8.n = 1; q8.c0[0] = 0; q8.c0[1] = N; q8.base[0] = (const uint8_t *) wp; q8.rg_bytes[0] = (size_t) (K / 64) * 4352;
        if (g.mn) grow(xs32_, (size_t) nb * 4, st_);
        k_q4v_xd<<<(unsigned) ((nb + 255) / 256), 256, 0, st_>>>(xd, g.mn ? xs : nullptr, xs32_.as<float>(), nb);
    }
    SplitOut so{};
    so.n = g.n; so.c0[0] = 0;
    for (int j = 0; j < g.n; ++j) { so.y[j] = out[j]; so.c0[j + 1] = so.c0[j] + g.w[j]->L.N; }
    static const bool ld = !(getenv("G9_MMQ_LD") && !strcmp(getenv("G9_MMQ_LD"), "0"));     // slice loads in flight
    static const int swz = !(getenv("G9_MMQ_SWZ") && !strcmp(getenv("G9_MMQ_SWZ"), "0"));   // token tiles fastest
    const unsigned gx = (unsigned) ((N + 127) / 128), gy = (unsigned) ((nt + 63) / 64);
    const dim3 gr = swz ? dim3(gx * gy) : dim3(gx, gy);
    // split-K (k_mmq only): tune gks (type/NxK), else G9_GEMM_KS (1 = off), else double ks while the grid is under two
    // rounds of resident blocks (2 a CU) and each split keeps >= 2 k-steps of 128
    int ks = 1, kc = (int) K;
    if (!g.v3 && !g.q4s) {
        static const int ks_env = getenv("G9_GEMM_KS") ? atoi(getenv("G9_GEMM_KS")) : -1;
        static int slots = 0;
        if (!slots) { int dev = 0, cu = 60; (void) hipGetDevice(&dev); (void) hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev); slots = 2 * cu; }
        int64_t Nf = 0;   // the whole matrices' rows (row split: a cut one sums in the same order)
        for (int j = 0; j < g.n; ++j) Nf += g.w[j]->L.Nf();
        const int64_t gf = (Nf + 127) / 128;
        const int nsl = (int) (K / 128), tk = tune_get(TUNE_GKS, g.w[0]->L.type, Nf, K);
        if (tk >= 1) ks = tk;
        else if (ks_env >= 1) ks = ks_env;
        else while (gf * gy * ks < 2 * slots && ks < 16 && nsl / (2 * ks) >= 2) ks *= 2;
        ks = std::max(1, std::min(ks, std::min(nsl, 16)));
        if (ks > 1) { const int spl = (nsl + ks - 1) / ks; kc = spl * 128; ks = (nsl + spl - 1) / spl; }
    }
    float * part = nullptr;
    if (ks > 1) { grow(part_, (size_t) ks * nt * N * 4, st_); part = part_.as<float>(); }
    const dim3 grk(gr.x, gr.y, (unsigned) ks);
    if (g.q4s) {   // with the mins
        const int Q = (int) g.mk(), Qp = q4s_qp((int) K, g.xc ? XC : 0), nt32 = (nt + 31) / 32 * 32;
        grow(xs32_, (size_t) nt32 * (Qp * 2 + 4), st_);
        uint32_t * xm = xs32_.as<uint32_t>();
        float * mf = (float *) (xm + (size_t) nt32 * (Qp / 2));
        k_xs16<<<(unsigned) nt, 64, 0, st_>>>(xs, Q, Qp, nt, xm, mf);
        k_mmq_sg<true><<<dim3((unsigned) ((nt + 31) / 32), (unsigned) ((N + 255) / 256)), 256, 0, st_>>>(xq, xd, so, (int) N, (int) K, nt, kc, nullptr, q8,
                                                                                                        (const uint8_t *) wp + g.m32_off(), xm, mf, Qp);
    } else if (g.v3) {
        const int8_t * wsi = (const int8_t *) (ws + (g.mn ? (size_t) N * (K / 16) : 0));
        const float * wr = (const float *) (wsi + (size_t) N * (K / 16)) + (size_t) N * (K / 256);
        if (ld) k_mmq3<true><<<gr, 256, 0, st_>>>(wq, wsi, wr, xq, xd, so, (int) N, (int) K, nt, swz);
        else k_mmq3<false><<<gr, 256, 0, st_>>>(wq, wsi, wr, xq, xd, so, (int) N, (int) K, nt, swz);
    } else if (g.q8v || g.q4v) {
        static const bool pfon = !(getenv("G9_PF_MMQ") && !strcmp(getenv("G9_PF_MMQ"), "0"));   // next k-slice in flight
        bool pf = pfon && (int64_t) nt * K < ((int64_t) 1 << 31);   // k_mmq_pf: 32-bit offsets, one matrix a 128-row tile
        if (g.q4v) pf = pf && q8.rg_bytes[0] * (size_t) ((N + 63) / 64) < ((size_t) 1 << 32);
        for (int j = 0; j < g.n && pf && g.q8v; ++j)
            pf = q8.c0[j] % 128 == 0 && (uint64_t) q8.rg_bytes[j] * (uint64_t) ((g.w[j]->L.N + 63) / 64) < ((uint64_t) 1 << 32);
        static const bool pfasm = !(getenv("G9_PF_ASM") && !strcmp(getenv("G9_PF_ASM"), "0"));   // k_mmq_pf's hand-scheduled loop
        // k_mmq_sg: same bits as k_mmq_pf, less energy per output (faster at the power cap); N >= 2048 and no split-K, where
        // its 32-token x 256-row blocks fill the card
        static const bool sgon = !(getenv("G9_MMQ_SG") && !strcmp(getenv("G9_MMQ_SG"), "0"));
        if (pf && pfasm && sgon && K % 128 == 0 && N >= 2048 && ks == 1)
            k_mmq_sg<false><<<dim3((unsigned) ((nt + 31) / 32), (unsigned) ((N + 255) / 256)), 256, 0, st_>>>(xq, xd, so, (int) N, (int) K, nt, kc, part, q8);
        else if (pf && pfasm && K % 128 == 0) k_mmq_pf<true><<<grk, 256, 0, st_>>>(xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
        else if (pf) k_mmq_pf<false><<<grk, 256, 0, st_>>>(xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
        else k_mmq<1, true, true><<<grk, 256, 0, st_>>>(nullptr, nullptr, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
    } else if (g.sp == 2) {
        if (ld) k_mmq<2, true><<<grk, 256, 0, st_>>>(wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
        else k_mmq<2, false><<<grk, 256, 0, st_>>>(wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
    } else {
        if (ld) k_mmq<1, true><<<grk, 256, 0, st_>>>(wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
        else k_mmq<1, false><<<grk, 256, 0, st_>>>(wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
    }
    if (part) k_mmq_red<<<(unsigned) (((int64_t) N * nt + 255) / 256), 256, 0, st_>>>(part, ks, (int) N, nt, so);
    if (g.mn && !g.q4s) {   // + sum_k16 wm[n][k16] xs[t][k16], per affine member
        rocblas_handle h = (rocblas_handle) h_;
        const float one = 1.0f;
        for (int j = 0; j < g.n; ++j) {
            if (!dq8_min(g.w[j]->L)) continue;
            const int Nj = (int) g.w[j]->L.N, K16 = (int) (g.q4v ? g.mk() : K / 16);
            const float * wmj = g.q4v ? (const float *) ((const uint8_t *) wp + g.m32_off()) : wm, * xsj = g.q4v ? xs32_.as<float>() : xs;
            G9_RB(rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, Nj, nt, K16, &one, wmj + (size_t) so.c0[j] * K16, K16,
                                xsj, K16, &one, out[j], Nj));
        }
    }
    // slot 0 on the off path too: a later prefetch into it (the next chunk's begin) must wait for this read
    if (!g.q8v) G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));   // q8v read no slot
    if (prof_) {
        G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
        float t1, t2; G9_CK(hipEventElapsedTime(&t1, e0, e1)); G9_CK(hipEventElapsedTime(&t2, e1, e2));
        dq_ms += t1; mm_ms += t2;
        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1); (void) hipEventDestroy(e2);
    }
}

// ---- prefill attention (ruby) ----
// qh[r][d], r = (tk - t0) * G + j: query head g * G + j of token tk
__global__ void k_attn_q2h(const float * __restrict__ q, __half * __restrict__ qh, int t0, int rows, int G, int g, int n_head, int hd) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * hd) return;
    const int r = (int) (i / hd), d = (int) (i % hd), tk = t0 + r / G, j = r % G;
    qh[i] = __float2half(q[((int64_t) tk * n_head + g * G + j) * hd + d]);
}
// row r: keys 0 .. pbase + tk; p = exp(s - max) / sum (fp16), 0 past the causal edge (up to nk)
__global__ void __launch_bounds__(256) k_attn_softmax(const float * __restrict__ S, __half * __restrict__ P, int nk, int pbase, int t0, int G) {
    __shared__ float red[4];
    const int r = blockIdx.x, t = threadIdx.x;
    const int nv = pbase + t0 + r / G + 1;
    const float * s = S + (int64_t) r * nk;
    __half * p = P + (int64_t) r * nk;
    float m = -INFINITY;
    for (int k = t; k < nv; k += 256) m = fmaxf(m, s[k]);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    if ((t & 63) == 0) red[t / 64] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.0f;
    for (int k = t; k < nv; k += 256) sum += expf(s[k] - m);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if ((t & 63) == 0) red[t / 64] = sum;
    __syncthreads();
    const float inv = 1.0f / (red[0] + red[1] + red[2] + red[3]);
    for (int k = t; k < nk; k += 256) p[k] = __float2half(k < nv ? expf(s[k] - m) * inv : 0.0f);
}
__global__ void k_attn_gate(const float * __restrict__ O, const float * __restrict__ gate, float * __restrict__ ao, int t0, int rows,
                            int G, int g, int n_head, int hd) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * hd) return;
    const int r = (int) (i / hd), d = (int) (i % hd), tk = t0 + r / G, j = r % G;
    const int64_t o = ((int64_t) tk * n_head + g * G + j) * hd + d;
    ao[o] = gate ? O[i] * (1.0f / (1.0f + expf(-gate[o]))) : O[i];   // no gate (plain attention): the output as is
}

// Dequantize every KV head of a q8_0 KV cache ([nk][n_head_kv][16 + hd]) into contiguous fp16
// [n_head_kv][nk][hd] in one launch (grid nk * n_head_kv: block (g, row), head g's rows land together).
// Per element the same math the per-head unpack did; head g's GEMM reads the block at g * nk with ld hd.
__global__ void __launch_bounds__(256) k_attn_q8_to_f16(const uint8_t * __restrict__ src, __half * __restrict__ dst,
                                                        int nk, int n_head_kv, int hd) {
    const int t = threadIdx.x;
    const int g = (int) (blockIdx.x / (unsigned) nk);
    const int64_t row_idx = (int64_t) (blockIdx.x % (unsigned) nk);
    const uint8_t * row = src + (row_idx * n_head_kv + g) * (16 + hd);
    const float d = __half2float(((const __half *) row)[t >> 5]);
    dst[((int64_t) g * nk + row_idx) * hd + t] = __float2half((float) (int8_t) row[16 + t] * d);
}

// Dequantize every KV head of a TQ4 KV cache ([nk][n_head_kv][136]) into rotated fp16 [n_head_kv][nk][hd]
// (hd = 256), one launch, the q8 kernel's layout
__global__ void __launch_bounds__(256) k_attn_tq4_to_f16(const uint8_t * __restrict__ src, __half * __restrict__ dst,
                                                         int nk, int n_head_kv, int hd) {
    const int t = threadIdx.x;
    const int g = (int) (blockIdx.x / (unsigned) nk);
    const int64_t row_idx = (int64_t) (blockIdx.x % (unsigned) nk);
    const uint8_t * row = src + (row_idx * n_head_kv + g) * TQ4_RB;
    const float d = __half2float(((const __half *) row)[t >> 6]);
    const int q = tq4_nibble_i8(tq4_get_nibble(row + 8, t));
    dst[((int64_t) g * nk + row_idx) * hd + t] = __float2half((float) q * d);
}

// the score + probability budget of the prefill attention (S + P bytes a tile; G9_ATTN_PF_MB)
static size_t attn_pf_budget() {
    static const size_t budget = (getenv("G9_ATTN_PF_MB") ? atoll(getenv("G9_ATTN_PF_MB")) : 512) << 20;
    return budget;
}

// the buffer sizes Gemm::attn will ask grow() for, taken up front for a whole prompt (G9_PF_PIPE): a grow syncs the
// stream it runs on, and mid-prompt that stream's tail is the hop of the chunk before -- the host would fall back on the
// serial chunk schedule. nt_max / nk_max upper-bound every attn() call of the prompt (tb shrinks as nkmax grows, so the
// score buffers' ask is monotonically covered); grow() no-ops once a buffer covers the ask.
void Gemm::attn_reserve(int nt_max, int nk_max, int n_head, int n_head_kv, int hd, int kv_type) {
    const int G = n_head / n_head_kv;
    const int tb = (int) std::min<int64_t>(nt_max, std::max<int64_t>(1, (int64_t) (attn_pf_budget() / ((size_t) G * nk_max * 6))));
    grow(aq_, (size_t) G * tb * hd * 2, st_);
    grow(as_, (size_t) G * tb * nk_max * 4, st_);
    grow(ap_, (size_t) G * tb * nk_max * 2, st_);
    grow(ao_, (size_t) G * tb * hd * 4, st_);
    if (kv_type != 0) {
        grow(ak_, (size_t) n_head_kv * nk_max * hd * 2, st_);
        grow(av_, (size_t) n_head_kv * nk_max * hd * 2, st_);
    }
}

void Gemm::attn(const float * q, const void * kc, const void * vc, const float * gate, float * ao, int nt, int pbase,
                int n_head, int n_head_kv, int hd, float scale, int kv_type, int64_t stride, size_t budget_mb) {
    const int G = n_head / n_head_kv;
    const int64_t L = stride ? stride : (int64_t) n_head_kv * hd, nkmax = pbase + nt;
    const size_t budget = budget_mb ? budget_mb << 20 : attn_pf_budget();   // S + P bytes
    int tb = (int) std::min<int64_t>(nt, std::max<int64_t>(1, (int64_t) (budget / ((size_t) G * nkmax * 6))));
    grow(aq_, (size_t) G * tb * hd * 2, st_);
    grow(as_, (size_t) G * tb * nkmax * 4, st_);
    grow(ap_, (size_t) G * tb * nkmax * 2, st_);
    grow(ao_, (size_t) G * tb * hd * 4, st_);
    if (kv_type != 0) {
        grow(ak_, (size_t) n_head_kv * nkmax * hd * 2, st_);
        grow(av_, (size_t) n_head_kv * nkmax * hd * 2, st_);
        // one launch unpacks every KV head into [g][nkmax][hd] (the per-head loop used to launch 2 * n_head_kv of them)
        const unsigned blocks = (unsigned) nkmax * (unsigned) n_head_kv;
        if (kv_type == 1) {
            k_attn_q8_to_f16<<<blocks, (unsigned) hd, 0, st_>>>((const uint8_t *) kc, ak_.as<__half>(), (int) nkmax, n_head_kv, hd);
            k_attn_q8_to_f16<<<blocks, (unsigned) hd, 0, st_>>>((const uint8_t *) vc, av_.as<__half>(), (int) nkmax, n_head_kv, hd);
        } else if (kv_type == 2) {
            k_attn_tq4_to_f16<<<blocks, (unsigned) hd, 0, st_>>>((const uint8_t *) kc, ak_.as<__half>(), (int) nkmax, n_head_kv, hd);
            k_attn_tq4_to_f16<<<blocks, (unsigned) hd, 0, st_>>>((const uint8_t *) vc, av_.as<__half>(), (int) nkmax, n_head_kv, hd);
        }
    }
    rocblas_handle h = (rocblas_handle) h_;
    const float one = 1.0f, zero = 0.0f;
    for (int g = 0; g < n_head_kv; ++g) {
        const __half * kh = (const __half *) kc + (int64_t) g * hd;
        const __half * vh = (const __half *) vc + (int64_t) g * hd;
        rocblas_int ldkv = (rocblas_int) L;
        if (kv_type != 0) {   // head g's [nkmax][hd] block of the unpacked scratch, ld hd
            kh = ak_.as<__half>() + (int64_t) g * nkmax * hd;
            vh = av_.as<__half>() + (int64_t) g * nkmax * hd;
            ldkv = (rocblas_int) hd;
        }
        for (int t0 = 0; t0 < nt; t0 += tb) {
            const int t1 = std::min(nt, t0 + tb), rows = G * (t1 - t0);
            const int nk = pbase + t1;
            const int64_t nq = (int64_t) rows * hd;
            k_attn_q2h<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(q, aq_.as<__half>(), t0, rows, G, g, n_head, hd);
            // S[r][key] (column-major C(key, r)) = K(key, :) . Q(r, :)
            G9_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, nk, rows, hd, &scale,
                kh, rocblas_datatype_f16_r, ldkv, aq_.p, rocblas_datatype_f16_r, hd,
                &zero, as_.p, rocblas_datatype_f32_r, nk, as_.p, rocblas_datatype_f32_r, nk, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));
            k_attn_softmax<<<rows, 256, 0, st_>>>(as_.as<float>(), ap_.as<__half>(), nk, pbase, t0, G);
            // O[r][d] (column-major C(d, r)) = sum_key V(key, d) P(r, key)
            G9_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, hd, rows, nk, &one,
                vh, rocblas_datatype_f16_r, ldkv, ap_.p, rocblas_datatype_f16_r, nk,
                &zero, ao_.p, rocblas_datatype_f32_r, hd, ao_.p, rocblas_datatype_f32_r, hd, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));
            k_attn_gate<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(ao_.as<float>(), gate, ao, t0, rows, G, g, n_head, hd);
        }
    }
}

__global__ void k_index_reduce(const float * __restrict__ S, const float * __restrict__ weights,
                               float * __restrict__ scores, int count, int base, int heads, float inv_scale) {
    const int pos = blockIdx.x * 256 + threadIdx.x;
    const int q = blockIdx.y;
    if (pos >= count || pos > base + q) return;
    const float * w = weights + (int64_t) q * heads;
    const float * s = S + (int64_t) q * heads * count + pos;
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h) acc += fmaxf(0.0f, s[(int64_t) h * count]) * w[h];
    scores[(int64_t) q * count + pos] = acc * inv_scale;
}

void Gemm::index_scores(const float * q, const float * weights, const void * keys, float * scores,
                        int nt, int count, int base, int heads, int dim) {
    const int rows = nt * heads;
    grow(aq_, (size_t) rows * dim * sizeof(__half), st_);
    grow(as_, (size_t) rows * ((count + 8191) & ~8191) * sizeof(float), st_);   // a chat grows by a few keys a call: not a new buffer each time
    f32_to_f16(q, aq_.p, (int64_t) rows * dim, st_);
    const float one = 1.0f, zero = 0.0f;
    rocblas_handle h = (rocblas_handle) h_;
    // S[r][pos] (column-major C(pos, r)) = K(pos, :) . Q(r, :)
    G9_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, count, rows, dim, &one,
        keys, rocblas_datatype_f16_r, dim, aq_.p, rocblas_datatype_f16_r, dim,
        &zero, as_.p, rocblas_datatype_f32_r, count, as_.p, rocblas_datatype_f32_r, count, rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));
    const float inv_scale = 1.0f / std::sqrt(float(dim * heads));
    k_index_reduce<<<dim3((unsigned) ((count + 255) / 256), (unsigned) nt), 256, 0, st_>>>(
        as_.as<float>(), weights, scores, count, base, heads, inv_scale);
}

} // namespace g9
