#pragma once
#include <hip/hip_runtime.h>
#include "model.h"

namespace g9 {
// The chosen experts of one matrix: row z of out (os floats apart) = W[ids[z]] . row z / top of y (ys blocks apart).
// The integer sums are mv_q8_ids' own, the float ones are taken in another order. false: no kernel for this type
bool g4_ids_ok(const DevMat & W);
bool g4_ids(const DevMat & W, const int * ids, int nz, int top, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);
// The experts of a prompt pass: items[n] = (expert | rows << 16, first row), at most g4_mmq_rows(W) rows, a multiple of 8 (0: not this
// type). Q4_K: the bits of mv_mmq_items
int g4_mmq_rows(const DevMat & W);
void g4_mmq(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);
} // namespace g9
