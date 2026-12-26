#pragma once

#if defined(__HIPCC__)
#define G9_IQ3_ITEM_INLINE __host__ __device__ __forceinline__
#else
#define G9_IQ3_ITEM_INLINE inline
#endif

// The items matvec applies the sub-block scale in integer arithmetic, then
// rounds d * dy and its product separately. mv.hip disables FP contraction.
template <bool XXS>
G9_IQ3_ITEM_INLINE float iq3_items_term(float d, float dy, int ls, int dot) {
    if constexpr (XXS) dot = (ls * dot + dot / 2) / 2;
    else dot *= 1 + 2 * ls;
    return (d * dy) * dot;
}

#undef G9_IQ3_ITEM_INLINE
