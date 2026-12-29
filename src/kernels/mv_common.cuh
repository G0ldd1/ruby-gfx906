// Shared by the matvec units: mv.hip (the dispatch), mv_wide.hip, mv_ink.hip, mv_rs_fold.hip and the kernels by quant type in
// mv/*.hip. Not a public header: callers include mv.h.
//
// The kernels are templates over the quant type, too many for one unit to compile in reasonable time. mv.hip launches them through
// the shims below (mvk_x: the launch k_mv_x<<<grid, block, lds, s>>> as a function), which it only sees declared. Each
// is instantiated in exactly one unit (G9_INST_* in the .cuh of its family): a kernel without a unit is a link error.
// Every unit is built with -ffp-contract=off (G9_MV_UNITS in CMakeLists.txt): fast and generic kernels must give the same bits.
// Written by scripts/split_mv.py; scripts/mv_units_check.sh compares the kernels of two trees.
#pragma once
#include "common.cuh"
#include "vecdotq.cuh"
#include "mv.h"
#include "device.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace g9 {

template <ggml_type T> struct QT;
#define G9_QT(T, BLK, VD, VDR) template <> struct QT<T> { \
    static constexpr int bs = sizeof(BLK); static constexpr int qk = ggml_cuda_type_traits<T>::qk; \
    static constexpr int qi = ggml_cuda_type_traits<T>::qi; static constexpr int vdr = VDR; \
    static __device__ __forceinline__ float vd(const void * x, const block_q8_1 * y, int iqs) { return VD(x, y, 0, iqs); } };
G9_QT(GGML_TYPE_Q4_0,    block_q4_0,    vec_dot_q4_0_q8_1,    VDR_Q4_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_1,    block_q4_1,    vec_dot_q4_1_q8_1,    VDR_Q4_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_0,    block_q5_0,    vec_dot_q5_0_q8_1,    VDR_Q5_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_1,    block_q5_1,    vec_dot_q5_1_q8_1,    VDR_Q5_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q8_0,    block_q8_0,    vec_dot_q8_0_q8_1,    VDR_Q8_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q1_0,    block_q1_0,    vec_dot_q1_0_q8_1,    VDR_Q1_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_0,    block_q2_0,    vec_dot_q2_0_q8_1,    VDR_Q2_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_MXFP4,   block_mxfp4,   vec_dot_mxfp4_q8_1,   VDR_MXFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_NVFP4,   block_nvfp4,   vec_dot_nvfp4_q8_1,   VDR_NVFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_K,    block_q2_K,    vec_dot_q2_K_q8_1,    VDR_Q2_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q3_K,    block_q3_K,    vec_dot_q3_K_q8_1,    VDR_Q3_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_K,    block_q4_K,    vec_dot_q4_K_q8_1,    VDR_Q4_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_K,    block_q5_K,    vec_dot_q5_K_q8_1,    VDR_Q5_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q6_K,    block_q6_K,    vec_dot_q6_K_q8_1,    VDR_Q6_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XXS, block_iq2_xxs, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XS,  block_iq2_xs,  vec_dot_iq2_xs_q8_1,  VDR_IQ2_XS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_S,   block_iq2_s,   vec_dot_iq2_s_q8_1,   VDR_IQ2_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_XXS, block_iq3_xxs, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_S,   block_iq3_s,   vec_dot_iq3_s_q8_1,   VDR_IQ3_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_S,   block_iq1_s,   vec_dot_iq1_s_q8_1,   VDR_IQ1_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_M,   block_iq1_m,   vec_dot_iq1_m_q8_1,   VDR_IQ1_M_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_NL,  block_iq4_nl,  vec_dot_iq4_nl_q8_1,  VDR_IQ4_NL_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_XS,  block_iq4_xs,  vec_dot_iq4_xs_q8_1,  VDR_IQ4_XS_Q8_1_MMVQ)

static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))

// load one superblock's W words for this lane (full superblock: quads then dwords)
template <int W>
static __device__ __forceinline__ void load_sb(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4, R = W % 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = __builtin_nontemporal_load((const GAS u32x4 *) (sb + q * 1024) + lane);
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) wv[4 * Q + r] = __builtin_nontemporal_load((const GAS uint32_t *) (sb + Q * 1024 + r * 256) + lane);
}

// ---- code objects
// HIP loads a unit's code object at its first launch on a card. One unit loaded once, at the first matvec; many would load one
// by one in the middle of decode, where a queued sum can be waiting for the other card: a two-card row split with
// G9_KV_HOST=0 hung that way. mv_units_load, first in every function that launches, loads them all at the first call on a card.
void mv_unit_add(const void * kernel);
void mv_units_load();
// Never launched: mv_unit_add asks for its attributes. Its calls keep the machine code of the other kernels as it was in one unit:
// before inlining a helper, clang folds into it what every call in the unit agrees on, and one quant type's calls agree where all
// types' did not (__shfl_xor's width, the bits __vcmpne4 can get, gridDim's x or y). The results are the same without them,
// the instructions are not; scripts/mv_units_check.sh compares those.
static __global__ void k_unit(int * p, float * q, int n) {
    *p = __shfl_xor(*p, 1, n) + (int) __vcmpne4((unsigned) *p, (unsigned) n) + (int) (gridDim.x + gridDim.y);
    *q = __shfl_xor(*q, 1, n);
}
static const bool g_unit_added = (mv_unit_add((const void *) k_unit), true);

// ---- the choices of mv.hip that other units read
extern bool g_generic;               // mv_force_generic
int waves_for(const V4Layout & L);   // waves a block of a matvec; counts a tune lookup, so call it once a launch
int ids_waves(const V4Layout & L);   // and of the MoE decode kernels

// ---- shims. The parameter lists, shared by the declarations here, the definitions and the instances
#define G9_MVK_LAUNCH dim3 grid, dim3 block, size_t lds, hipStream_t s
#define G9_MVK_V4 int N, int nsb_full, int rem, int W_tail, size_t rg_bytes
#define G9_MVK_MV (G9_MVK_LAUNCH, const uint8_t * W, const block_q8_1 * y, int64_t ys, float * out, int64_t os, G9_MVK_V4, int64_t ps)
#define G9_MVK_IDS (G9_MVK_LAUNCH, const uint8_t * W, size_t mat_bytes, const int * ids, const block_q8_1 * y, int64_t yz, float * out, int64_t oz, G9_MVK_V4)
#define G9_MVK_IDS2 (G9_MVK_LAUNCH, const uint8_t * Wa, const uint8_t * Wb, size_t mat_bytes, const int * ids, int nz, const block_q8_1 * y, int64_t yz, \
                     float * oa, float * ob, int64_t oz, G9_MVK_V4, const int * idb)
#define G9_MVK_ITEMS (G9_MVK_LAUNCH, const uint8_t * W, size_t mat_bytes, const int2 * items, const block_q8_1 * y, int64_t ys, float * out, int64_t os, G9_MVK_V4)
#define G9_MVK_PAIR (G9_MVK_LAUNCH, const uint8_t * W0, const uint8_t * W1, const block_q8_1 * y0, const block_q8_1 * y1, float * o0, float * o1, G9_MVK_V4)
#define G9_MVK_QUAD (G9_MVK_LAUNCH, QuadArgs a, int nsb_full, int rem, int W_tail, size_t rg_bytes)
#define G9_MVK_ROW (const uint8_t * vx, const block_q8_1 * y, float * dst, int K, int N, size_t rb, int64_t ys, int64_t os, hipStream_t s)
#define G9_MVK_ROW_GLU (const uint8_t * vup, const uint8_t * vgate, const block_q8_1 * y, float * dst, int K, int N, size_t rb, hipStream_t s)
#define G9_MVK_MMQ (const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s)

// mv_generic.cuh: any quant type
template <ggml_type T, int NT> void mvk_q8 G9_MVK_MV;
template <ggml_type T, int NT> int mvk_q8_scratch();   // k_mv_q8's scratch, bytes a lane
template <ggml_type T> void mvk_q8_ids G9_MVK_IDS;
template <ggml_type T> void mvk_q8_ids2 G9_MVK_IDS2;
template <ggml_type T, int NT> void mvk_q8_items G9_MVK_ITEMS;
void mvk_q6_static_pair(G9_MVK_LAUNCH, const uint8_t * wa, const uint8_t * wb, const int * ids, int nz, const block_q8_1 * y, float * oa, float * ob);
// mv_fast.cuh: Fast<T>::ok
struct QuadArgs { const uint8_t * W[4]; const block_q8_1 * y[4]; float * o[4]; int N[4]; int nrg[4]; F32Jobs f; int64_t ys[4]; };
template <ggml_type T, int NT> void mvk_fast G9_MVK_MV;
template <ggml_type T, int NT, int V> void mvk_fastn G9_MVK_MV;
template <ggml_type T> void mvk_fast_ids G9_MVK_IDS;
template <ggml_type T> void mvk_fast_ids2 G9_MVK_IDS2;
template <ggml_type T> void mvk_fast_pair G9_MVK_PAIR;
template <ggml_type T, int NT> void mvk_fast_quad G9_MVK_QUAD;
template <ggml_type T, int NT> void mvk_fastn_items G9_MVK_ITEMS;
template <ggml_type T> void mvk_gate8 G9_MVK_IDS;
// mv_wide.hip
template <int NT> void mvk_q4kn(G9_MVK_LAUNCH, const uint8_t * W, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int N, int nsb, size_t rg_bytes, int64_t ps);
// mv_row.cuh: RowOk<T>::ok. False when the row is too long for the activations in registers
template <ggml_type T, int NC> bool mvk_row G9_MVK_ROW;
template <ggml_type T> bool mvk_row_glu G9_MVK_ROW_GLU;
// mv_mmq.cuh: k_mmq_items (NVFP4, Q8_0); k_mmqk_items and k_mmq_kq (the K-quants and IQ types; R11: G9_R11_PACK's layout)
template <ggml_type T> void mvk_mmq G9_MVK_MMQ;
template <ggml_type T, bool R11 = false> void mvk_mmqk G9_MVK_MMQ;

} // namespace g9
