// Standalone prefill MMQ kernels for IQ3_XXS / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S (v4 layout, G9_R4=0).
// Supports both even-K (rem=0, e.g. K=4096) and odd-K (rem=1, e.g. NemoChonk ffn_up_exps K=768)
// as well as optional slot_table[e] indirection (slot < 0 skips cold CPU experts for SpillMoe).
#pragma once
#include <hip/hip_runtime.h>
#include "mv.h"

namespace g9 {

int mmq_iq_cols(const DevMat & W);
bool launch_mmq_iq(const DevMat & W, int nc, const int * items, int n, const void * y, int64_t ys,
                   float * out, int64_t os, hipStream_t s, const int * slot_table = nullptr);

} // namespace g9
