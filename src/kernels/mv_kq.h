// Dense v4 Q4_K / Q5_K matvecs (mv_kq.hip), G9_MV_KQ=1. Off by default.
#pragma once
#include "mv.h"

namespace g9 {
// mv_q8's arguments plus S, the waves a row group (mv.hip's waves_for). The same bits as k_mv_q8 with that S and ks.
// false (nothing run): the switch is off, or not a dense Q4_K / Q5_K matrix of whole superblocks in the v4 layout.
bool mv_kq(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int nt, int S, int ks, int64_t ps, hipStream_t s);
} // namespace g9
