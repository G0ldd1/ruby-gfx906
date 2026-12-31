// Fold-KV v4 device primitives for AMD Instinct MI50 (gfx906 / Wave64).
//
// Paradigm (llama.cpp-fold adapted to gfx906):
//   - Pre-RoPE KIVI-3 cold archive (10 x 3-bit codes per uint32_t word for single-cycle v_bfe_u32).
//   - Pre-RoPE RoPE-invariant subspace (M_IR) 16-token sub-block centered INT8 radar (v_dot4_i32_i8).
//   - Z-scored Participation-Ratio adaptive page selection k_eff in [k_min, k_max].
//   - GQA-shared Split-K Wave64 FlashDecode (in-place FP16 hot + on-the-fly RoPE KIVI-3 cold pages).
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>

namespace g9 {

static constexpr int FOLD_CHUNK_SIZE   = 64;   // B = 64 tokens per cold page (1 Wave64)
static constexpr int FOLD_SUBBLOCKS    = 4;    // M = 4 sub-blocks of 16 tokens per page
static constexpr int FOLD_SUBBLOCK_TOK = FOLD_CHUNK_SIZE / FOLD_SUBBLOCKS; // 16
static constexpr int FOLD_V_GROUP_SIZE = 32;   // KIVI per-token V quantization group size
static constexpr int FOLD_MAX_D        = 256;  // max supported head_dim
static constexpr int FOLD_MAX_G        = 16;   // max GQA query heads per KV head in split-K decode
static constexpr int FOLD_MAX_K        = 32;   // max adaptive unfolded cold pages per KV head (decode)
static constexpr int FOLD_PF_QGROUPS   = 16;   // max XAttention strided + tail-dense query probes per chunk for block-sparse prefill radar
static constexpr int FOLD_MAX_PF_K     = 256;  // max selected cold pages per KV head during block-sparse prefill
static constexpr int FOLD_RES_SPLITS   = 4;    // parallel zero-drop residual splits per KV head
static constexpr int FOLD_HOT_SINK_CAP = 4;    // sink tokens [0..S-1]
static constexpr int FOLD_HOT_RING_LEN = 1024; // power-of-2 hot ring length (>> W*64 + 64)
static constexpr int FOLD_HOT_RING_CAP = FOLD_HOT_SINK_CAP + FOLD_HOT_RING_LEN; // 1028 rows

static __host__ __device__ __forceinline__ int fold_hot_slot(int pos, int S) {
    return (pos < S) ? pos : (S + ((pos - S) & (FOLD_HOT_RING_LEN - 1)));
}

// 10 x 3-bit codes per uint32_t word (bits [3*k .. 3*k+2], k=0..9).
static __host__ __device__ __forceinline__ int fold_kivi3_words(int d) {
    return (d + 9) / 10;
}

// 16 x 2-bit codes per uint32_t word (bits [2*k .. 2*k+1], k=0..15) for asymmetric K3/V2 mode.
static __host__ __device__ __forceinline__ int fold_v2_words(int d) {
    return (d + 15) >> 4;
}

// Optimal 8-level (3-bit) Gaussian Lloyd-Max centroids for N(0, 1) (Max 1960 / PhaseAttn phase_q3).
// Symmetric midpoints: +/-0.5005497, +/-1.0499572, +/-1.7479510, 0.0.
static __device__ __forceinline__ uint32_t fold_lm3_quant(float z) {
    if (z >= 0.0f) {
        if (z >= 1.0499572f) return (z >= 1.7479510f) ? 7u : 6u;
        return (z >= 0.5005497f) ? 5u : 4u;
    } else {
        if (z < -1.0499572f) return (z < -1.7479510f) ? 0u : 1u;
        return (z < -0.5005497f) ? 2u : 3u;
    }
}

static __device__ __forceinline__ float fold_lm3_dequant(uint32_t c) {
    switch (c & 7u) {
        case 0u: return -2.1519927f;
        case 1u: return -1.3439092f;
        case 2u: return -0.7560052f;
        case 3u: return -0.2450942f;
        case 4u: return  0.2450942f;
        case 5u: return  0.7560052f;
        case 6u: return  1.3439092f;
        default: return  2.1519927f;
    }
}

// Optimal 4-level (2-bit) Gaussian Lloyd-Max centroids for N(0, 1) (Max 1960 / PhaseAttn phase_q2).
// Symmetric midpoints: +/-0.9815988, 0.0.
static __device__ __forceinline__ uint32_t fold_lm2_quant(float z) {
    if (z >= 0.0f) return (z >= 0.9815988f) ? 3u : 2u;
    return (z < -0.9815988f) ? 0u : 1u;
}

static __device__ __forceinline__ float fold_lm2_dequant(uint32_t c) {
    switch (c & 3u) {
        case 0u: return -1.5104176f;
        case 1u: return -0.4527800f;
        case 2u: return  0.4527800f;
        default: return  1.5104176f;
    }
}

// GFX906 single-cycle 3-bit / 2-bit unsigned bitfield extract (v_bfe_u32).
static __device__ __forceinline__ uint32_t fold_ubfe3(uint32_t word, uint32_t bit_offset) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ubfe(word, bit_offset, 3u);
#else
    return (word >> bit_offset) & 7u;
#endif
}

static __device__ __forceinline__ uint32_t fold_ubfe2(uint32_t word, uint32_t bit_offset) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ubfe(word, bit_offset, 2u);
#else
    return (word >> bit_offset) & 3u;
#endif
}

#if defined(__HIPCC__)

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

// GFX906 Wave64 DPP/swizzle XOR helpers.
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

static __device__ __forceinline__ int32_t fold_sum64_i32(int32_t v) {
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}

static __device__ __forceinline__ float fold_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

static __device__ __forceinline__ int32_t fold_sum32_i32(int32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

static __device__ __forceinline__ float fold_min32(float v) {
    v = fminf(v, __shfl_xor(v, 16, 32));
    v = fminf(v, __shfl_xor(v, 8, 32));
    v = fminf(v, __shfl_xor(v, 4, 32));
    v = fminf(v, __shfl_xor(v, 2, 32));
    v = fminf(v, __shfl_xor(v, 1, 32));
    return v;
}

static __device__ __forceinline__ float fold_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

// Normalized order-32 Sylvester-Hadamard transform (H32 = 2^(-5/2) H_2^{\otimes 5}).
// Symmetric and involutory (H^T = H, H^2 = I_32); operates independently on each 32-lane sub-warp.
static __device__ __forceinline__ float fold_h32(float v, int lane32) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float o = __shfl_xor(v, step, 32);
        v = ((lane32 & step) == 0) ? (v + o) : (o - v);
    }
    return v * 0.17677669529663688f; // 1 / sqrt(32)
}

// Deterministic Philox4x32-10 single-word uniform float in [0, 1) for systematic PPS tail sampling.
static __device__ __forceinline__ float fold_philox_u01(uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1) {
    uint32_t x0 = c0, x1 = c1, x2 = 0u, x3 = 0u;
    uint32_t rk0 = k0, rk1 = k1;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) 0xD2511F53u * (uint64_t) x0;
        const uint64_t p1 = (uint64_t) 0xCD9E8D57u * (uint64_t) x2;
        const uint32_t hi0 = (uint32_t) (p0 >> 32);
        const uint32_t lo0 = (uint32_t) p0;
        const uint32_t hi1 = (uint32_t) (p1 >> 32);
        const uint32_t lo1 = (uint32_t) p1;
        x0 = hi1 ^ x1 ^ rk0;
        x1 = lo1;
        x2 = hi0 ^ x3 ^ rk1;
        x3 = lo0;
        rk0 += 0x9E3779B9u;
        rk1 += 0xBB67AE85u;
    }
    return (float) (x0 >> 8) * (1.0f / 16777216.0f);
}

#endif // defined(__HIPCC__)

} // namespace g9
