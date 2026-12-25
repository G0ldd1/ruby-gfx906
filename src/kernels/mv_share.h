#pragma once
#include "mv.h"

namespace g9 {

// G9_MMQK_SHARE (on by default; 0: off): MMQ items of K-quant experts (mv_mmq.inc) with an item's activations read once for four row
// groups (mv_share.hip). Same bits as k_mmqk_items / k_r23_tail4. L: Q4_K / Q5_K / Q6_K in v4 or R11 form; items as
// mv_mmq_items, of up to nc rows. False: switched off or a case it does not cover (another type, nc other than 16 or, for
// Q4_K / Q5_K, 8, a partial superblock), nothing launched: use the ordinary kernel.
bool mv_mmqk_share(const V4Layout & L, const void * W, int nc, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);

} // namespace g9
