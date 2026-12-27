// G9_RS_FOLD: the row split join folded into k_mv_fast (rs_fold.inc's kernel and launcher).
#include "mv_fast.cuh"

namespace g9 {

#define G9_RS_FOLD_MV_TU
#include "../models/qwen4-35b-a3b/rs_fold.inc"
#undef G9_RS_FOLD_MV_TU

} // namespace g9
