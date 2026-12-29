// G9_FN_XG (default 1; 0: off): the routed experts of 2..5 tokens grouped by expert, each distinct expert read once (mv_xg.inc).
// Bit-identical to the launches replaced. *_ok false: not covered (switch, nt, types, shapes), take those launches.
#pragma once
#include "mv.h"

namespace g9 {

int mv_ids_waves(const V4Layout & L);   // the waves a block mv_q8_ids / mv_q8_ids2 use for L (they set the order of the sums)

// gate + up of the nz = nt K pairs (ids: matrix a pair, K a token) on the nt q8_1 rows y (yz blocks apart), SwiGLU, q8_1 into hq
// (a row a pair, hz blocks apart): k_moe_rows + mv_q8_ids2 + k_swiglu_q8 in one launch
bool xg_gu_ok(const DevMat & G, const DevMat & U, int nt, int K);
void xg_gu(const DevMat & G, const DevMat & U, const int * idg, const int * idu, int nt, int K, const void * y, int64_t yz, void * hq, int64_t hz, hipStream_t s);

// down of the nz hidden rows y, then out[t] = sum_k w[t K + k] dn[t K + k] + sh[t] sg[t] (out and sh rows os floats apart):
// mv_q8_ids + k_moe_out in one launch. dn: scratch, nz rows of N floats; cnt: N / 64 ints, 0 before (and after)
bool xg_dn_ok(const DevMat & W, int nt, int K);
void xg_dn(const DevMat & W, const int * ids, int nt, int K, const void * y, int64_t yz, float * dn, int * cnt, const float * w, const float * sh, const float * sg,
           float * out, int64_t os, hipStream_t s);

} // namespace g9
