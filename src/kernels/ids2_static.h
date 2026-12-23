#pragma once
#include "repack.h"

namespace g9::ids2_static {
// Narrow HIP alternative inspired by aberthondeleo's #65. All memory stays
// with the normal HIP launch. No packet hooks or executable rewriting.
constexpr int rows = 512, blocks = 4, stride = 64;
constexpr size_t group_bytes = 107520, matrix_bytes = group_bytes * 8;
inline bool layout(const V4Layout & l) {
    return l.type == GGML_TYPE_Q6_K && l.K == 2048 && l.N == rows && l.n_mat == 256 &&
           l.blck == 256 && l.bs == 210 && l.g == 2 && l.W == 105 && l.nsb_full == blocks &&
           !l.rem && !l.W_tail && l.n_rg == 8 && l.rg_bytes == group_bytes &&
           l.mat_bytes == matrix_bytes && l.bytes == matrix_bytes * 256 &&
           !l.row && !l.r11 && !l.row_bytes && !l.r4 && l.cut == 1;
}
inline bool eligible(const V4Layout & a, const V4Layout & b, int nz, int64_t yz, int64_t oz) {
    return nz >= 8 && nz <= 64 && nz % 8 == 0 && yz == (nz == 8 ? 0 : stride) &&
           oz == rows && layout(a) && layout(b);
}
#ifdef __HIPCC__
__host__ __device__
#endif
inline constexpr int input_step(int nz) { return nz == 8 ? 0 : stride; }
}
