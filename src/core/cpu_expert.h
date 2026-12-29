// One routed expert on the CPU (the CPU expert tier, qwen4_cputier.inc; tools/g9-cttest): ggml-cpu's vec_dot on the
// host copy of the weights, in the engine's layout (ROW as stored, v4 gathered a row at a time).
//   out[E] = down . q(silu(gate . q(x)) * (up . q(x)))     q: ggml's vec_dot type of the matrix (q8_K / q8_0 ...)
// Not the GPU path's bits (the GPU quantises x to q8_1): the tier is gated by KLD, not by identity.
#pragma once
#include "repack.h"
#include <cstddef>
#include <cstdint>

namespace g9 {

// the CPU can run this matrix: a vec_dot for its type, K a multiple of the vec_dot type's block, not R4
bool cx_supported(const V4Layout & L);
// x (E floats) in the gate's and the up's vec_dot types, one after the other; cx_qx_bytes: their size
size_t cx_qx_bytes(const V4Layout & Lg, const V4Layout & Lu);
size_t cx_qx_up(const V4Layout & Lg);   // offset of the up's part in qx
void cx_quant_x(const V4Layout & Lg, const V4Layout & Lu, const float * x, uint8_t * qx);
// o[r] = row r of mat (one expert's matrix, layout L) . q, for r in [r0, r1); q in the matrix's vec_dot type
void cx_rows(const V4Layout & L, const uint8_t * mat, int r0, int r1, const uint8_t * q, float * o);
// h = silu(g) * u (F floats), in the down's vec_dot type; cx_qh_bytes: its size
size_t cx_qh_bytes(const V4Layout & Ld);
void cx_swiglu_q(const V4Layout & Ld, const float * g, const float * u, uint8_t * qh);
// a whole expert, single-threaded (tests; the tier splits the rows over its pool)
void cx_expert(const V4Layout & Lg, const V4Layout & Lu, const V4Layout & Ld, const uint8_t * g, const uint8_t * u,
               const uint8_t * d, const float * x, float * out);

}  // namespace g9
