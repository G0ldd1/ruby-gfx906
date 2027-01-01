// A Cascade-3 expert layer's matvecs, the picked experts and the shared one in one launch (cascade_mv.hip).
#pragma once
#include <hip/hip_runtime.h>
#include "model.h"

namespace g9 {
// out[e] = A[ids[e]] y[e] for six experts (ye: q8_1 blocks from one expert's activations to the next, 0: all read y) and os = B ys, one
// column. The same sums as mv_q8_ids and mv_q8 apart. ok: the pair's types and shapes are covered.
bool cascade_mv_ok(const DevMat &A, const DevMat &B);
void cascade_mv(const DevMat &A, const int *ids, const void *y, int ye, float *out, int stride, const DevMat &B, const void *ys, float *os, hipStream_t s);
} // namespace g9
