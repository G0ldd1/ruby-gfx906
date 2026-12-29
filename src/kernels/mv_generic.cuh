// Generic v4 matvec: one lane per row, split-K over the waves of a block, LDS reduce (no float atomics: gfx906 has
// none, they become CAS loops). The per-block arithmetic is ggml-cuda's vec_dot_*_q8_1 (vecdotq.cuh, vendored,
// MIT), so the result is llama.cpp's MMVQ math up to float summation order. Fast per-type kernels (LDS grids,
// v_perm sign decode) replace these for the hot types; this one is the exact-math baseline and the fallback.
#pragma once
#include "mv_common.cuh"

namespace g9 {

template <ggml_type T>
static __device__ __forceinline__ float block_dot(const void * x, const block_q8_1 * y) {
    float s = 0.0f;
#pragma unroll
    for (int kqs = 0; kqs < QT<T>::qi; kqs += QT<T>::vdr) s += QT<T>::vd(x, y, kqs);
    return s;
}

template <ggml_type T, int NT>
static __device__ __forceinline__ void mv_q8_body(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < G; ++b)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int b = 0; b < G - 1; ++b)
            if (b < rem)
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
        }
    }
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    mv_q8_body<T, NT>(Wm, y, ystride, out, ostride, N, nsb_full, rem, W_tail, rg_bytes, pstride);
}

// MoE decode: the selected experts in one launch, blockIdx.z = the slot, its matrix ids[z] (read on the device)
template <ggml_type T>
__global__ void __launch_bounds__(512) k_mv_q8_ids(const uint8_t * __restrict__ W0, size_t mat_bytes, const int * __restrict__ ids,
        const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    mv_q8_body<T, 1>(W0 + (size_t) ids[z] * mat_bytes, y + z * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T>
__global__ void __launch_bounds__(512) k_mv_q8_ids2(const uint8_t * __restrict__ Wa, const uint8_t * __restrict__ Wb, size_t mat_bytes,
        const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ oa, float * __restrict__ ob,
        int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, const int * __restrict__ idb) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    mv_q8_body<T, 1>((b ? Wb : Wa) + (size_t) (b ? idb : ids)[z] * mat_bytes, y + z * yz, 0, (b ? ob : oa) + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8_items(const uint8_t * __restrict__ W0, size_t mat_bytes, const int2 * __restrict__ items,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    mv_q8_body<T, NT>(W0 + (size_t) it.x * mat_bytes, y + (int64_t) it.y * ys, ys, out + (int64_t) it.y * os, os, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

// Column counts the v4 path may launch at once, as a bit mask (bit c = c columns). The per-type fast kernels take
// 1/2/3/4/8. The generic k_mv_q8 (K-quants and the other types without a fast kernel) spills at high column counts:
// Q4_K / Q5_K at 3 columns spill ~470 B a lane and run 13-14x the one-column time (2 + 1 launches: ~2.8x). A count is
// allowed when its scratch is at most G9_V4_SPILL bytes (default 256) over the one-column kernel's; the rest split.
template <ggml_type T, int NT> static int q8_scratch() {
    static const int r = [] { hipFuncAttributes a{};
        return hipFuncGetAttributes(&a, (const void *) k_mv_q8<T, NT>) == hipSuccess ? (int) a.localSizeBytes : 0; }();
    return r;
}

// ---- shims (mv_common.cuh)
template <ggml_type T, int NT> void mvk_q8 G9_MVK_MV {
    k_mv_q8<T, NT><<<grid, block, lds, s>>>(W, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes, ps);
}
template <ggml_type T, int NT> int mvk_q8_scratch() { return q8_scratch<T, NT>(); }
template <ggml_type T> void mvk_q8_ids G9_MVK_IDS {
    k_mv_q8_ids<T><<<grid, block, lds, s>>>(W, mat_bytes, ids, y, yz, out, oz, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T> void mvk_q8_ids2 G9_MVK_IDS2 {
    k_mv_q8_ids2<T><<<grid, block, lds, s>>>(Wa, Wb, mat_bytes, ids, nz, y, yz, oa, ob, oz, N, nsb_full, rem, W_tail, rg_bytes, idb);
}
template <ggml_type T, int NT> void mvk_q8_items G9_MVK_ITEMS {
    k_mv_q8_items<T, NT><<<grid, block, lds, s>>>(W, mat_bytes, items, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes);
}

#define G9_INST_GEN(T, NT) template void mvk_q8<T, NT> G9_MVK_MV; template int mvk_q8_scratch<T, NT>();
#define G9_INST_GEN_DENSE(T) G9_INST_GEN(T, 1) G9_INST_GEN(T, 2) G9_INST_GEN(T, 3) G9_INST_GEN(T, 4) G9_INST_GEN(T, 8)
#define G9_INST_GEN_ITEMS(T, NT) template void mvk_q8_items<T, NT> G9_MVK_ITEMS;
#define G9_INST_GEN_MOE(T) template void mvk_q8_ids<T> G9_MVK_IDS; template void mvk_q8_ids2<T> G9_MVK_IDS2; \
    G9_INST_GEN_ITEMS(T, 1) G9_INST_GEN_ITEMS(T, 2) G9_INST_GEN_ITEMS(T, 4) G9_INST_GEN_ITEMS(T, 8)

} // namespace g9
