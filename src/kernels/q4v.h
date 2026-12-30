#pragma once
// Two q8_0 blocks (fp16 scale, 32 int8) as the 17 words a lane has in the v4 layout: what the prompt GEMM packs Q4_K and Q5_K
// rows into (gemm.hip k_q4v_pack). No HIP needed: tests/test_q4v.cpp holds it against v4_pack on the CPU.
#include <cstdint>
#ifdef __HIP__
#define G9_Q4V_FN __attribute__((host, device, always_inline)) inline
#else
#define G9_Q4V_FN inline
#endif
namespace g9 {
// h0, h1: the scales; v: 64 int8 as 16 words
static G9_Q4V_FN void q4v_words(uint32_t h0, uint32_t h1, const uint32_t v[16], uint32_t w[17]) {
    w[0] = h0 | v[0] << 16;
    for (int k = 1; k < 8; ++k) w[k] = v[k - 1] >> 16 | v[k] << 16;
    w[8] = v[7] >> 16 | h1 << 16;
    for (int k = 0; k < 8; ++k) w[9 + k] = v[8 + k];
}
}
