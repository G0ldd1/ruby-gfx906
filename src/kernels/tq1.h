// TQ1_0 (ggml's 1.6875-bit ternary type) for ruby: the block, a bit-exact host dequantiser (ggml's
// dequantize_row_tq1_0, re-derived, no ggml needed), and the 2-bit "TQ1R" repack the drafter's matvecs read.
//
// A TQ1_0 block is 256 weights in 54 bytes: qs[48] (5 trits a byte), qh[4] (4 trits a byte), d (fp16). Weight value =
// (trit - 1) * d, trit in {0, 1, 2}. Trit n of byte b is ((uint8_t) (b * 3^n) * 3) >> 8 (b stores the trits as a
// base-3 fixed-point fraction, rounded up). Weight order inside a block (ggml's):
//   e <  160: byte qs[e % 32],              trit e / 32
//   e <  240: byte qs[32 + (e - 160) % 16], trit (e - 160) / 16
//   e >= 240: byte qh[(e - 240) % 4],        trit (e - 240) / 4
//
// TQ1R (lossless): per block 16 dwords of 2-bit codes (trit = value + 1; dword w holds weights 16 w .. 16 w + 15, weight
// 16 w + j at bits 2 j) and the scale as fp32. Two arrays, so that a lane's 32 weights are one aligned 8-byte load:
//   codes [N][nb][16] uint32, d [N][nb] float (nb = K / 256 blocks a row). 4.125 bits a weight with the scale.
#pragma once
#include <cstdint>
#include <cstring>
#include <cstddef>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define G9_TQ1_HD __host__ __device__ __forceinline__
#else
#define G9_TQ1_HD inline
#endif

namespace g9 {

constexpr int TQ1_QK = 256;              // weights a block
constexpr int TQ1_BYTES = 54;            // bytes a block
constexpr int TQ1R_WORDS = 16;           // code dwords a block (TQ1R)

struct tq1_block {
    uint8_t  qs[48];
    uint8_t  qh[4];
    uint16_t d;                          // fp16 bits
};
static_assert(sizeof(tq1_block) == TQ1_BYTES, "tq1_block must be ggml's block_tq1_0 (54 bytes)");

// fp16 bits -> fp32, exactly (every fp16 value, subnormals, inf and NaN included)
G9_TQ1_HD float tq1_h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, u;
    if (e == 0) {
        if (m == 0) u = s;
        else {                                            // subnormal: normalise
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((uint32_t) (127 - 15 + 1 - sh) << 23) | (m << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// trit n (0..4) of a packed byte, as ggml decodes it
G9_TQ1_HD int tq1_trit(uint8_t b, int n) {
    const uint8_t p = (uint8_t) (n == 0 ? 1 : n == 1 ? 3 : n == 2 ? 9 : n == 3 ? 27 : 81);
    const uint8_t q = (uint8_t) (b * p);
    return (int) (((uint16_t) q * 3) >> 8);
}

// where weight e (0..255) of a block lives: *byte = offset in the 52 code bytes (qs then qh), *n = its trit
G9_TQ1_HD void tq1_src(int e, int * byte, int * n) {
    if (e < 160)      { *byte = e % 32;                 *n = e / 32; }
    else if (e < 240) { *byte = 32 + (e - 160) % 16;    *n = (e - 160) / 16; }
    else              { *byte = 48 + (e - 240) % 4;     *n = (e - 240) / 4; }
}

// trit (0..2) of weight e of a raw TQ1_0 block (bytes as in the file)
G9_TQ1_HD int tq1_code(const uint8_t * blk, int e) {
    int b, n;
    tq1_src(e, &b, &n);
    return tq1_trit(blk[b], n);
}

// weight e of a raw TQ1_0 block, as ggml's dequantize_row_tq1_0 gives it: (float) (trit - 1) * d
G9_TQ1_HD float tq1_value(const uint8_t * blk, int e) {
    uint16_t dh;
    memcpy(&dh, blk + 52, 2);
    return (float) (tq1_code(blk, e) - 1) * tq1_h2f(dh);
}

// TQ1R: weight j (0..15) of a code dword as an int in {-1, 0, 1}
G9_TQ1_HD int tq1r_w(uint32_t c, int j) { return (int) ((c >> (2 * j)) & 3u) - 1; }

// TQ1R: sum over 32 weights of one lane (codes c0 = weights 0..15, c1 = 16..31) times x[0..31], no scale.
// The order of the sum is fixed (j ascending), so the host mirror and the kernel give the same float.
G9_TQ1_HD float tq1r_dot32(uint32_t c0, uint32_t c1, const float * x) {
    float s = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int j = 0; j < 16; ++j) s += (float) tq1r_w(c0, j) * x[j];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int j = 0; j < 16; ++j) s += (float) tq1r_w(c1, j) * x[16 + j];
    return s;
}

// ---- host ----

// ggml's dequantize_row_tq1_0, re-derived: k weights (k % 256 == 0) from k / 256 raw blocks
inline void tq1_dequant_row(const void * src, float * y, int64_t k) {
    const uint8_t * p = (const uint8_t *) src;
    for (int64_t i = 0; i < k / TQ1_QK; ++i, p += TQ1_BYTES)
        for (int e = 0; e < TQ1_QK; ++e) y[i * TQ1_QK + e] = tq1_value(p, e);
}

// raw TQ1_0 rows [N][K] -> TQ1R codes [N][K / 256][16] and scales [N][K / 256]
inline void tq1r_pack(const void * src, int64_t K, int64_t N, uint32_t * codes, float * d) {
    const int64_t nb = K / TQ1_QK;
    const uint8_t * p = (const uint8_t *) src;
    for (int64_t r = 0; r < N; ++r)
        for (int64_t b = 0; b < nb; ++b, p += TQ1_BYTES) {
            uint32_t * c = codes + (r * nb + b) * TQ1R_WORDS;
            for (int w = 0; w < TQ1R_WORDS; ++w) {
                uint32_t v = 0;
                for (int j = 0; j < 16; ++j) v |= (uint32_t) tq1_code(p, 16 * w + j) << (2 * j);
                c[w] = v;
            }
            uint16_t dh;
            memcpy(&dh, p + 52, 2);
            d[r * nb + b] = tq1_h2f(dh);
        }
}

// TQ1R row r -> K floats (the values ggml's dequantiser gives, bit for bit)
inline void tq1r_unpack_row(const uint32_t * codes, const float * d, int64_t K, int64_t r, float * y) {
    const int64_t nb = K / TQ1_QK;
    for (int64_t b = 0; b < nb; ++b) {
        const uint32_t * c = codes + (r * nb + b) * TQ1R_WORDS;
        const float s = d[r * nb + b];
        for (int e = 0; e < TQ1_QK; ++e) y[b * TQ1_QK + e] = (float) tq1r_w(c[e / 16], e % 16) * s;
    }
}

inline size_t tq1r_code_bytes(int64_t K, int64_t N) { return (size_t) N * (K / TQ1_QK) * TQ1R_WORDS * 4; }
inline size_t tq1r_scale_bytes(int64_t K, int64_t N) { return (size_t) N * (K / TQ1_QK) * 4; }

} // namespace g9
