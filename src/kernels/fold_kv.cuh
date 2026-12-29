// MonoidFoldCache (Fold-KV v3.1) experimental device primitives for AMD Instinct MI50 (gfx906 / Wave64).
//
// Design alignment with gfx906 (Vega 20):
//   - Wave64 native execution maps 1:1 to C = B = 64 chunk/block geometry (register-only DPP/swizzle reductions).
//   - 3-bit KIVI cold archive packs 10 codes per uint32_t word (zero cross-word straddling) for single-cycle
//     v_bfe_u32 (__builtin_amdgcn_ubfe) unpacking.
//   - Query-whitened rank-(d/8) INT8 sketch radar uses hardware v_dot4_i32_i8 (__builtin_amdgcn_sdot4).
//   - Exact FP64 additive monoid sums and Edmundson-Madansky Z_g^+ certificates exploit MI50's 1:2 FP64 ALU rate.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>

namespace g9 {

static constexpr int FOLD_CHUNK_SIZE   = 64;   // C = 64 (1 Wave64 wavefront)
static constexpr int FOLD_V_GROUP_SIZE = 32;   // KIVI per-token V quantization group size
static constexpr int FOLD_MAX_D        = 256;  // max supported head_dim
static constexpr int FOLD_MAX_SKETCH_R = 32;   // max sketch rank (d/8 for d<=256)
static constexpr int FOLD_MAX_BEAM_J   = 32;   // max dyadic beam width in on-chip LDS
static constexpr int FOLD_MAX_G        = 16;   // max GQA query heads per KV head

// 10 x 3-bit codes per uint32_t word (bits [3*k .. 3*k+2], k=0..9).
static __host__ __device__ __forceinline__ int fold_kivi3_words(int d) {
    return (d + 9) / 10;
}

// Byte stride of one packed KIVI-3 cold chunk (C=64 tokens, 64-byte aligned).
static __host__ __device__ __forceinline__ size_t fold_kivi3_chunk_bytes(int d) {
    const size_t words_per_tok = (size_t) fold_kivi3_words(d);
    const size_t k_codes = (size_t) FOLD_CHUNK_SIZE * words_per_tok * sizeof(uint32_t);
    const size_t k_meta  = (size_t) d * 2 * sizeof(__half); // k_low[d], k_alpha[d]
    const size_t v_codes = (size_t) FOLD_CHUNK_SIZE * words_per_tok * sizeof(uint32_t);
    const size_t v_meta  = (size_t) FOLD_CHUNK_SIZE * (size_t) (d / FOLD_V_GROUP_SIZE) * 2 * sizeof(__half);
    const size_t raw     = k_codes + k_meta + v_codes + v_meta;
    return (raw + 63u) & ~size_t(63u);
}

// GFX906 single-cycle 3-bit unsigned bitfield extract (v_bfe_u32).
static __device__ __forceinline__ uint32_t fold_ubfe3(uint32_t word, uint32_t bit_offset) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ubfe(word, bit_offset, 3u);
#else
    return (word >> bit_offset) & 7u;
#endif
}

// GFX906 4-way signed INT8 dot product accumulate (v_dot4_i32_i8).
static __device__ __forceinline__ int32_t fold_sdot4(int32_t a4, int32_t b4, int32_t acc) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a4, b4, acc, false);
#else
    const int8_t a0 = (int8_t) (a4 & 0xFF);
    const int8_t a1 = (int8_t) ((a4 >> 8) & 0xFF);
    const int8_t a2 = (int8_t) ((a4 >> 16) & 0xFF);
    const int8_t a3 = (int8_t) ((a4 >> 24) & 0xFF);
    const int8_t b0 = (int8_t) (b4 & 0xFF);
    const int8_t b1 = (int8_t) ((b4 >> 8) & 0xFF);
    const int8_t b2 = (int8_t) ((b4 >> 16) & 0xFF);
    const int8_t b3 = (int8_t) ((b4 >> 24) & 0xFF);
    return acc + (int32_t) a0 * b0 + (int32_t) a1 * b1 + (int32_t) a2 * b2 + (int32_t) a3 * b3;
#endif
}

// GFX906 Wave64 DPP/swizzle XOR helpers (mirrors kv_tq4.cuh).
static __device__ __forceinline__ float fold_xor1(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false));
#else
    return __shfl_xor(v, 1, 64);
#endif
}
static __device__ __forceinline__ float fold_xor2(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, false));
#else
    return __shfl_xor(v, 2, 64);
#endif
}
static __device__ __forceinline__ float fold_xor4(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
#else
    return __shfl_xor(v, 4, 64);
#endif
}
static __device__ __forceinline__ float fold_xor8(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xF, 0xF, false));
#else
    return __shfl_xor(v, 8, 64);
#endif
}
static __device__ __forceinline__ float fold_xor16(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
#else
    return __shfl_xor(v, 16, 64);
#endif
}
static __device__ __forceinline__ float fold_xor32(float v) {
    return __shfl_xor(v, 32, 64);
}

static __device__ __forceinline__ float fold_sum64(float v) {
    v += fold_xor16(v);
    v += fold_xor8(v);
    v += fold_xor4(v);
    v += fold_xor2(v);
    v += fold_xor1(v);
    v += fold_xor32(v);
    return v;
}

static __device__ __forceinline__ float fold_max64(float v) {
    v = fmaxf(v, fold_xor16(v));
    v = fmaxf(v, fold_xor8(v));
    v = fmaxf(v, fold_xor4(v));
    v = fmaxf(v, fold_xor2(v));
    v = fmaxf(v, fold_xor1(v));
    v = fmaxf(v, fold_xor32(v));
    return v;
}

static __device__ __forceinline__ float fold_min64(float v) {
    v = fminf(v, fold_xor16(v));
    v = fminf(v, fold_xor8(v));
    v = fminf(v, fold_xor4(v));
    v = fminf(v, fold_xor2(v));
    v = fminf(v, fold_xor1(v));
    v = fminf(v, fold_xor32(v));
    return v;
}

static __device__ __forceinline__ int32_t fold_min64_i32(int32_t v) {
    v = min(v, __shfl_xor(v, 32, 64));
    v = min(v, __shfl_xor(v, 16, 64));
    v = min(v, __shfl_xor(v, 8, 64));
    v = min(v, __shfl_xor(v, 4, 64));
    v = min(v, __shfl_xor(v, 2, 64));
    v = min(v, __shfl_xor(v, 1, 64));
    return v;
}

static __device__ __forceinline__ double fold_sum64_d(double v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

// Overflow-safe FP64 logaddexp.
static __host__ __device__ __forceinline__ double fold_logaddexp_d(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    const double hi = a > b ? a : b;
    const double lo = a > b ? b : a;
    return hi + log1p(exp(lo - hi));
}

// Overflow-safe FP64 Edmundson-Madansky secant log c(z; l, h).
static __host__ __device__ __forceinline__ double fold_log_em_d(double z, double lo, double hi) {
    if (hi <= lo + 1e-15) return hi;
    const double zc = z < lo ? lo : (z > hi ? hi : z);
    const double span = hi - lo;
    const double w_lo = (hi - zc) / span;
    const double w_hi = (zc - lo) / span;
    const double t_lo = w_lo > 0.0 ? (log(w_lo) + lo) : -INFINITY;
    const double t_hi = w_hi > 0.0 ? (log(w_hi) + hi) : -INFINITY;
    return fold_logaddexp_d(t_lo, t_hi);
}

static __host__ __device__ __forceinline__ double fold_psi0_d(double u) {
    const double up = u > 0.0 ? u : 0.0;
    return -expm1(-up);
}

static __host__ __device__ __forceinline__ double fold_psi1_d(double u) {
    const double up = u > 0.0 ? u : 0.0;
    const double a = sqrt(0.5 * up);
    const double b = sqrt(fmax(0.0, -expm1(-up)));
    return a < b ? a : b;
}

// End-to-end FP L2 error certificate for head g (Fold-KV v3.1).
static __host__ __device__ __forceinline__ double fold_certified_fp_l2_d(
    double kl_upper_L, double delta_g, int eta_g, double eps_v, double v_delta
) {
    const double psi_eta = (eta_g == 1) ? fold_psi1_d(kl_upper_L) : fold_psi0_d(kl_upper_L);
    const double b1 = fold_psi1_d(kl_upper_L + 2.0 * delta_g);
    const double b2 = psi_eta + tanh(0.5 * delta_g);
    return eps_v + v_delta * (b1 < b2 ? b1 : b2);
}

// Rotate pair (x0, x1) by angle ang = pos * theta_m (FP64 trig, used in chunk packing).
static __host__ __device__ __forceinline__ void fold_rope_pair(
    float x0, float x1, double ang, float & out0, float & out1
) {
    const double c = cos(ang);
    const double s = sin(ang);
    out0 = (float) (c * (double) x0 - s * (double) x1);
    out1 = (float) (s * (double) x0 + c * (double) x1);
}

// Fast FP32 hardware trig RoPE rotation for decode (angle reduced in FP64 before sincosf).
static __device__ __forceinline__ void fold_rope_pair_fast(
    float x0, float x1, double ang, float & out0, float & out1
) {
    float s, c;
    sincosf((float) ang, &s, &c);
    out0 = c * x0 - s * x1;
    out1 = s * x0 + c * x1;
}

// Outward-rounded FP32 -> FP16 conversions for guaranteed-sound AABB interval bounds.
static __host__ __device__ __forceinline__ __half fold_f32_to_f16_down(float x) {
    __half h = __float2half(x);
    if (__half2float(h) > x) {
        uint16_t bits;
        memcpy(&bits, &h, 2);
        if ((bits & 0x7FFFu) == 0u) bits = 0x8001u;
        else if (bits & 0x8000u)    ++bits;
        else                        --bits;
        memcpy(&h, &bits, 2);
    }
    return h;
}

static __host__ __device__ __forceinline__ __half fold_f32_to_f16_up(float x) {
    __half h = __float2half(x);
    if (__half2float(h) < x) {
        uint16_t bits;
        memcpy(&bits, &h, 2);
        if ((bits & 0x7FFFu) == 0u) bits = 0x0001u;
        else if (bits & 0x8000u)    --bits;
        else                        ++bits;
        memcpy(&h, &bits, 2);
    }
    return h;
}

} // namespace g9
