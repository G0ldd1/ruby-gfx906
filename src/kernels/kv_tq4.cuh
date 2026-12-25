// TQ4: 4-bit rotated KV cache for gfx906 (136 B / head at head_dim = 256: 4 x fp16 per-64 scales + 128 B nibbles).
// Orthogonal transform R = H_256 * diag(s) (orthonormal Walsh-Hadamard with deterministic balanced +/-1 sign mask)
// spreads channel outliers uniformly across all 256 dims into a near-Gaussian distribution quantized with an optimal
// 16-level symmetric Gaussian Lloyd-Max codebook packed as signed int8 magnitudes for hardware v_perm_b32 + v_dot4_i32_i8.
//
// Row layout (TQ4_RB = 136 B, 8-byte aligned for every head and row):
//   [0..7]   : 4 x __half scales d[0..3] (one per 64-dim group, 1-step least-squares optimal unbiased scale)
//   [8..135] : 32 x uint32_t nibble words (word u = 0..31 holds dims 8u..8u+7):
//              low nibbles  of bytes 0..3 = dims 8u+0 .. 8u+3  (w & 0x0F0F0F0Fu)
//              high nibbles of bytes 0..3 = dims 8u+4 .. 8u+7  ((w >> 4) & 0x0F0F0F0Fu)
//              each nibble n = (sign << 3) | mag_idx, mag_idx in 0..7 -> magnitude TQ4_MAG[mag_idx].
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace g9 {

enum KvType : int {
    KV_F16 = 0,
    KV_Q8  = 1,
    KV_TQ4 = 2,
};

static constexpr int TQ4_HD = 256;
static constexpr int TQ4_RB = 8 + TQ4_HD / 2;   // 136 bytes (exact half of q8_0 272 B)

static __host__ __device__ __forceinline__ int kv_row_bytes(int kv_type, int hd) {
    return kv_type == KV_TQ4 ? 8 + hd / 2 : (kv_type == KV_Q8 ? 16 + hd : 2 * hd);
}

// Optimal 16-level symmetric Gaussian N(0,1) Lloyd-Max codebook quantized to int8 magnitudes [1..127]:
//   q[0..7] = {6, 18, 30, 43, 57, 73, 93, 123}, alpha = 0.02216835 (SQNR = 20.219 dB vs 20.222 dB FP64 optimum).
// Packed into two 32-bit inline constants for single-cycle v_perm_b32 lookup on gfx906 (0 LDS, 0 VGPR tables).
static constexpr uint32_t TQ4_LUT_LO = 0x2B1E1206u;   // bytes 0..3:  6, 18, 30, 43
static constexpr uint32_t TQ4_LUT_HI = 0x7B5D4939u;   // bytes 4..7: 57, 73, 93, 123
static constexpr float    TQ4_ALPHA  = 0.02216835f;

// Deterministic balanced 256-bit +/-1 sign vector (each 32-bit word has popcount == 16, sum(s_i) == 0).
static __device__ __forceinline__ float tq4_sign(int d) {
    constexpr uint32_t M[8] = {
        0x6996A55Au, 0x5A9669A5u, 0x965AA569u, 0xA5695A96u,
        0x3CC3C33Cu, 0xC33C5AA5u, 0x69A5965Au, 0xA55A3CC3u
    };
    const uint32_t w = M[(d >> 5) & 7];
    return ((w >> (d & 31)) & 1u) ? -1.0f : 1.0f;
}

// GFX906 DPP / ds_swizzle XOR helpers (zero ds_bpermute for masks 1, 2, 4, 8, 16).
static __device__ __forceinline__ float tq4_xor1(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false));
#else
    return __shfl_xor(v, 1, 64);
#endif
}
static __device__ __forceinline__ float tq4_xor2(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, false));
#else
    return __shfl_xor(v, 2, 64);
#endif
}
static __device__ __forceinline__ float tq4_xor4(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
#else
    return __shfl_xor(v, 4, 64);
#endif
}
static __device__ __forceinline__ float tq4_xor8(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xF, 0xF, false));
#else
    return __shfl_xor(v, 8, 64);
#endif
}
static __device__ __forceinline__ float tq4_xor16(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
#else
    return __shfl_xor(v, 16, 64);
#endif
}
static __device__ __forceinline__ float tq4_xor32(float v) {
    return __shfl_xor(v, 32, 64);
}
static __device__ __forceinline__ uint32_t tq4_xor4_u32(uint32_t v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return (uint32_t) __builtin_amdgcn_ds_swizzle((int) v, 0x101F);
#else
    return (uint32_t) __shfl_xor((int) v, 4, 64);
#endif
}

static __device__ __forceinline__ float tq4_sum64(float v) {
    v += tq4_xor16(v);
    v += tq4_xor8(v);
    v += tq4_xor4(v);
    v += tq4_xor2(v);
    v += tq4_xor1(v);
    v += tq4_xor32(v);
    return v;
}

static __device__ __forceinline__ float tq4_max64(float v) {
    v = fmaxf(v, tq4_xor16(v));
    v = fmaxf(v, tq4_xor8(v));
    v = fmaxf(v, tq4_xor4(v));
    v = fmaxf(v, tq4_xor2(v));
    v = fmaxf(v, tq4_xor1(v));
    v = fmaxf(v, tq4_xor32(v));
    return v;
}

// Decode 4 nibbles packed in low 4 bits of each byte of `sel` into 4 packed signed int8s for v_dot4_i32_i8.
// Uses two 1-cycle v_perm_b32 instructions on gfx906 (0 LDS, 0 32-bit integer multiplies, 0 branches).
static __device__ __forceinline__ int tq4_lut4_i8(uint32_t sel) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t mag = __builtin_amdgcn_perm(TQ4_LUT_HI, TQ4_LUT_LO, sel & 0x07070707u);
    const uint32_t sb  = (sel & 0x08080808u) >> 3;
    const uint32_t m   = __builtin_amdgcn_perm(0u, 0x0000FF00u, sb);
    return (int) ((mag ^ m) + sb);
#else
    uint32_t out = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t nb = (sel >> (8 * i)) & 0xFu;
        const uint32_t idx = nb & 7u;
        const uint32_t w = (idx < 4u) ? TQ4_LUT_LO : TQ4_LUT_HI;
        int v = (int) ((w >> (8u * (idx & 3u))) & 0xFFu);
        if (nb & 8u) v = -v;
        out |= ((uint32_t) (uint8_t) (int8_t) v) << (8 * i);
    }
    return (int) out;
#endif
}

// Decode a single 4-bit nibble to its signed integer centroid in {-123..-6, +6..+123}.
static __device__ __forceinline__ int tq4_nibble_i8(uint32_t nb) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    const int m = (int) (__builtin_amdgcn_perm(TQ4_LUT_HI, TQ4_LUT_LO, nb & 7u) & 0xFFu);
    return (nb & 8u) ? -m : m;
#else
    const uint32_t idx = nb & 7u;
    const uint32_t w = (idx < 4u) ? TQ4_LUT_LO : TQ4_LUT_HI;
    const int m = (int) ((w >> (8u * (idx & 3u))) & 0xFFu);
    return (nb & 8u) ? -m : m;
#endif
}

// Read the 4-bit nibble for dim d in [0..255] from a row's nibble bytes (row + 8).
static __device__ __forceinline__ uint32_t tq4_get_nibble(const uint8_t * nibs, int d) {
    const uint8_t b = nibs[((d & ~7) >> 1) | (d & 3)];
    return (uint32_t) ((b >> (d & 4)) & 0xFu);
}

// 256-point orthonormal rotated FWHT using 256 threads and a 256-float shared scratch `sh[256]`.
// Forward (inv=false): y = H_256 (S x).  Inverse (inv=true): y = S (H_256 x).
// Stages 1..32 run completely in-register via DPP + ds_swizzle + 1x shfl_xor(32); only ONE __syncthreads() for stages 64 & 128.
// Note: caller must ensure sh[0..255] is safe to overwrite before calling (no concurrent reader of sh).
static __device__ __forceinline__ float tq4_fwht256_block(float v, float * sh, int t, bool inv) {
    if (!inv) v *= tq4_sign(t);
    { float p = tq4_xor1(v);  v = (t & 1)  ? (p - v) : (v + p); }
    { float p = tq4_xor2(v);  v = (t & 2)  ? (p - v) : (v + p); }
    { float p = tq4_xor4(v);  v = (t & 4)  ? (p - v) : (v + p); }
    { float p = tq4_xor8(v);  v = (t & 8)  ? (p - v) : (v + p); }
    { float p = tq4_xor16(v); v = (t & 16) ? (p - v) : (v + p); }
    { float p = tq4_xor32(v); v = (t & 32) ? (p - v) : (v + p); }
    sh[t] = v;
    __syncthreads();
    const int q = t & 63, w = t >> 6;
    const float a0 = sh[q], a1 = sh[64 + q], a2 = sh[128 + q], a3 = sh[192 + q];
    const float b0 = (w & 1) ? (a0 - a1) : (a0 + a1);
    const float b1 = (w & 1) ? (a2 - a3) : (a2 + a3);
    float y = ((w & 2) ? (b0 - b1) : (b0 + b1)) * 0.0625f;
    if (inv) y *= tq4_sign(t);
    return y;
}

// 256-point orthonormal rotated FWHT inside a single Wave64 (0 LDS, 0 barriers).
// Lane `lane` in [0..63] holds 4 contiguous dims v[0..3] = dims 4*lane + 0..3.
static __device__ __forceinline__ void tq4_fwht256_wave64(float (&v)[4], int lane, bool inv) {
    if (!inv) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= tq4_sign(4 * lane + i);
    }
    // Stride 1 and stride 2 in registers
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    // Strides 4, 8, 16, 32, 64, 128 across the 64 lanes (lane XOR 1, 2, 4, 8, 16, 32)
#pragma unroll
    for (int i = 0; i < 4; ++i) { float p = tq4_xor1(v[i]);  v[i] = (lane & 1)  ? (p - v[i]) : (v[i] + p); }
#pragma unroll
    for (int i = 0; i < 4; ++i) { float p = tq4_xor2(v[i]);  v[i] = (lane & 2)  ? (p - v[i]) : (v[i] + p); }
#pragma unroll
    for (int i = 0; i < 4; ++i) { float p = tq4_xor4(v[i]);  v[i] = (lane & 4)  ? (p - v[i]) : (v[i] + p); }
#pragma unroll
    for (int i = 0; i < 4; ++i) { float p = tq4_xor8(v[i]);  v[i] = (lane & 8)  ? (p - v[i]) : (v[i] + p); }
#pragma unroll
    for (int i = 0; i < 4; ++i) { float p = tq4_xor16(v[i]); v[i] = (lane & 16) ? (p - v[i]) : (v[i] + p); }
#pragma unroll
    for (int i = 0; i < 4; ++i) { float p = tq4_xor32(v[i]); v[i] = (lane & 32) ? (p - v[i]) : (v[i] + p); }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= 0.0625f;
        if (inv) v[i] *= tq4_sign(4 * lane + i);
    }
}

// Quantize a rotated 256-dim vector (thread t holds element t) into a 136-byte TQ4 row (0 LDS, 0 barriers).
// Each Wave64 handles one 64-dim group independently with 1-step least-squares optimal unbiased scale.
static __device__ __forceinline__ void tq4_quantize_row_256(float x, uint8_t * dst, int t) {
    const int lane = t & 63, g = t >> 6;
    const float sum_sq = tq4_sum64(x * x);
    const float amax   = tq4_max64(fabsf(x));
    const float rms    = sqrtf(sum_sq * (1.0f / 64.0f));
    const float d0     = fmaxf(TQ4_ALPHA * rms, amax * (1.0f / 180.0f));
    const float inv_d  = d0 > 0.0f ? (1.0f / d0) : 0.0f;
    const float ax     = fabsf(x) * inv_d;
    // Branchless nearest-centroid index against exact midpoints of {6, 18, 30, 43, 57, 73, 93, 123}
    const uint32_t idx = (uint32_t) ((ax >= 12.0f) + (ax >= 24.0f) + (ax >= 36.5f) + (ax >= 50.0f) +
                                     (ax >= 65.0f) + (ax >= 83.0f) + (ax >= 108.0f));
    const uint32_t nb  = idx | (x < 0.0f ? 8u : 0u);
    // 1-step LS optimal unbiased scale: d_opt = sum(x * q) / sum(q^2)
    const float qf  = (float) tq4_nibble_i8(nb);
    const float num = tq4_sum64(x * qf);
    const float den = tq4_sum64(qf * qf);
    const float d   = (d0 > 0.0f && den > 0.0f) ? fmaxf(num / den, 0.0f) : 0.0f;
    // Pack dim t (low nibble, (t & 4) == 0) with dim t + 4 (high nibble) via 1-cycle ds_swizzle
    const uint32_t nb_hi = tq4_xor4_u32(nb);
    if ((t & 4) == 0) {
        dst[8 + (((t & ~7) >> 1) | (t & 3))] = (uint8_t) (nb | (nb_hi << 4));
    }
    if (lane == 0) {
        ((__half *) dst)[g] = __float2half(d);
    }
}

} // namespace g9
