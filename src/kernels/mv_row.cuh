// The ROW layout's matvecs (mv_row.inc: kernels and launches), for the mv/mv_row_*.hip units.
#pragma once
#include "mv_common.cuh"

namespace g9 {

#include "mv_row.inc"

// ---- shims (mv_common.cuh)
template <ggml_type T, int NC> bool mvk_row G9_MVK_ROW { return row_launch<T, NC>(vx, y, dst, K, N, rb, ys, os, s); }
template <ggml_type T> bool mvk_row_glu G9_MVK_ROW_GLU { return row_launch_glu<T>(vup, vgate, y, dst, K, N, rb, s); }

#define G9_INST_ROW(T, NC) template bool mvk_row<T, NC> G9_MVK_ROW;
#define G9_INST_ROW_GLU(T) template bool mvk_row_glu<T> G9_MVK_ROW_GLU;

} // namespace g9
