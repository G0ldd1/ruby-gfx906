#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
namespace g9 {
// Separate scale region, one binary16 per 32 signed codes. Null scales
// designate a contiguous half plane. Both layouts use two KV heads of 128.
struct MusePlane { const void * data; const void * scales; };
constexpr size_t muse_attn_workspace = 128 * 32 * 130 * sizeof(float);
void muse_attn_fused(hipStream_t st, const float * q, MusePlane k, MusePlane v,
                     const float * gate, float * out, int rows, int prefix,
                     int win, float * scratch);
}
