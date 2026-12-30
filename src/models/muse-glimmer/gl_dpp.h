// Reductions over the 32 lanes of a q8_1 block, for kernels that write such blocks.
#pragma once
#include <hip/hip_runtime.h>

#if defined(__HIPCC__) || defined(__HIP__)
namespace g9 {
// reductions over 32 lanes: four steps inside a row of 16 without the LDS unit's latency (dpp), one exchange
template <int C> __device__ __forceinline__ int gl_dpp(int x) { return __builtin_amdgcn_update_dpp(x, x, C, 0xf, 0xf, false); }
constexpr int DPP_SWAP1 = 0xB1, DPP_SWAP2 = 0x4E, DPP_MIRROR8 = 0x141, DPP_MIRROR16 = 0x140;
__device__ __forceinline__ float gl_max32(float a) {
    a = fmaxf(a, __int_as_float(gl_dpp<DPP_SWAP1>(__float_as_int(a))));
    a = fmaxf(a, __int_as_float(gl_dpp<DPP_SWAP2>(__float_as_int(a))));
    a = fmaxf(a, __int_as_float(gl_dpp<DPP_MIRROR8>(__float_as_int(a))));
    a = fmaxf(a, __int_as_float(gl_dpp<DPP_MIRROR16>(__float_as_int(a))));
    return fmaxf(a, __shfl_xor(a, 16, 32));
}
__device__ __forceinline__ int gl_sum32(int q) {
    q += gl_dpp<DPP_SWAP1>(q); q += gl_dpp<DPP_SWAP2>(q); q += gl_dpp<DPP_MIRROR8>(q); q += gl_dpp<DPP_MIRROR16>(q);
    return q + __shfl_xor(q, 16, 32);
}
} // namespace g9
#endif
