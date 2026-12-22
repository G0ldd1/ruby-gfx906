// muse_qknorm.hip - standalone weighted Q/K RMSNorm at row length head_dim = 128.
//
// Status: authored for the BL-60 pre-freeze check. NEVER EXECUTED. No GPU work was authorised for it.
// It exists so the actual launch dimensions and the emitted arithmetic can be compared against the
// derivation in artifacts/bl60-n128-derivation before any numeric freeze (review 48 step 3, review 49).
//
// Build identity: compiled as part of g9core with the project HIP flags, AND with -ffp-contract=off for
// this file only (CMakeLists.txt, next to the existing mv.hip rule). Review 49 item (iii) requires that
// the band be derived against a stated arithmetic order rather than one discovered in the ISA.
//
// Selected shape (review 48 step 1): one 128-thread block per token/head row; on gfx906 a wavefront is
// 64 lanes, so the block is exactly two wave64 groups; each lane handles exactly one element; the two
// wave partials are combined through shared memory in a fixed order with an explicit barrier. Q and K are
// normalised independently, before interleaved RoPE.
//
// Named intermediates, so each rounding is visible in the source:
//   sq       = f32(x*x)                        one rounded square per lane
//   sum      = wave64 butterfly (6 adds) then sh[0]+sh[1] (1 add)
//   mean     = sum * (1/128)                   exact: 128 is a power of two
//   radicand = f32(mean + eps)                 the single epsilon rounding
//   root     = rsqrtf(radicand)                bounded by the measured rho probe, nothing else
//   scaled   = f32(root * x)                   output multiply 1
//   out      = f32(scaled * w)                 output multiply 2
//
// It deliberately does NOT reuse m_block_sum<256> from muse_diag.hip: that helper always folds four
// shared partials. Under a 128-thread launch only two of them are ever written, so a four-partial fold
// would read TWO UNINITIALIZED shared slots - not zeros - and the result would be undefined rather than
// merely imprecise (review 49). The two-partial combine below is therefore required, not stylistic.

#include <hip/hip_runtime.h>

#define QK_HEAD_DIM 128

__device__ __forceinline__ float qk_block_sum_128(float sq, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 64);   // 6 butterfly additions, width 64
    __syncthreads();
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = sq;         // exactly two wave partials
    __syncthreads();
    return sh[0] + sh[1];                                          // 1 cross-wave addition
}

// one block per row, one element per lane: blockDim.x == QK_HEAD_DIM is not negotiable here
__global__ void __launch_bounds__(QK_HEAD_DIM)
k_m_qk_norm(const float * __restrict__ x, const float * __restrict__ w,
            float * __restrict__ y, int rows, float eps) {
    __shared__ float sh[2];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int col = threadIdx.x;                                   // one element per lane, no loop
    const int64_t idx = (int64_t) row * QK_HEAD_DIM + col;

    const float xv  = x[idx];
    const float sq  = xv * xv;                                     // rounded square
    const float sum = qk_block_sum_128(sq, sh);
    const float mean = sum * (1.0f / 128.0f);                      // exact by construction
    const float radicand = mean + eps;                             // one epsilon rounding
    const float root = rsqrtf(radicand);                           // rho only
    const float scaled = root * xv;                                // output multiply 1
    y[idx] = scaled * w[col];                                      // output multiply 2
}

int muse_qk_norm_launch(const float * x, const float * w, float * y, int rows, float eps,
                        hipStream_t st) {
    if (rows <= 0) return -1;
    k_m_qk_norm<<<rows, QK_HEAD_DIM, 0, st>>>(x, w, y, rows, eps);   // launch: rows blocks x 128 threads
    return (int) hipGetLastError();
}
