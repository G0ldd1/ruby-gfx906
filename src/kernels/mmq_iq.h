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

// A chunk's rows by expert, for a MoE layer's up and down matrices. width: the rows an item of W takes; mmq: through a prompt
// kernel (this file's or mv_mmq_items), else mv_q8_items. allow_mmq false: always mv_q8_items, whose columns are bit for bit
// the decode kernels'. width 0: neither takes W.
struct ExpertItems { int width = 0; bool mmq = false; };
ExpertItems expert_items(const DevMat & W, bool allow_mmq);
// ids [rows]: the expert of each (token, choice), `top` choices a token. Every expert's rows are contiguous and
// padded to `pad`, a multiple of the widths that are not a prompt kernel's.
// perm [rows]: where a row went; src: the token each grouped row reads; up / down: the items (int2) of both matrices;
// total [3]: grouped rows, up items, down items. At most 1,024 experts; at most rows + 7 * experts grouped rows.
void group_rows(const int * ids, int rows, int top, int experts, ExpertItems up, ExpertItems down, int * perm, int * src,
                int * up_items, int * down_items, int * total, hipStream_t s, int pad = 8);
// out[i] = x[src[i]], rows of `words` 32-bit words
void gather_rows(const int * src, const void * x, void * out, int words, int rows, hipStream_t s);
bool run_expert_items(const DevMat & W, ExpertItems e, const int * items, int n, const void * y, int64_t ys, float * out,
                      int64_t os, hipStream_t s);

} // namespace g9
