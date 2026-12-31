// The fast v4 matvecs (mv_fast.inc) and the MoE, pair and quad launches built on them, for the mv/mv_fast_*.hip units.
#pragma once
#include "mv_common.cuh"

namespace g9 {

#include "mv_fast.inc"

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_ids(const uint8_t * __restrict__ W0, size_t mat_bytes,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    mv_fast_body<T, 1, 0>(W0 + (size_t) ids[z] * mat_bytes, y + z * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

// two expert matrices of one type and layout (MoE gate and up) in one launch: blockIdx.z < nz the first, else the second
template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_ids2(const uint8_t * __restrict__ Wa,
        const uint8_t * __restrict__ Wb, size_t mat_bytes, const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz,
        float * __restrict__ oa, float * __restrict__ ob, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    mv_fast_body<T, 1, 0>((b ? Wb : Wa) + (size_t) ids[z] * mat_bytes, y + z * yz, 0, (b ? ob : oa) + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_pair(const uint8_t * __restrict__ W0,
        const uint8_t * __restrict__ W1, const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1, float * __restrict__ o0,
        float * __restrict__ o1, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = blockIdx.z != 0;
    mv_fast_body<T, 1, 0>(b ? W1 : W0, b ? y1 : y0, 0, b ? o1 : o0, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

// z >= 4: the fp32 jobs, RB = blockDim / 256 rows a block; each row's 256 threads sum as k_mv_f32_multi (thread t:
// k = t, t + 256, .. in 9-stride batches, one FMA chain; then the wave sums, then the 4 waves in order)
__device__ __forceinline__ void quad_f32(const F32Jobs & f, int z) {
    __shared__ float sh[8];
    const int RB = blockDim.x >> 8, h = threadIdx.x >> 8, t = threadIdx.x & 255, nr = f.n0[f.nj], nc = f.nt > 1 ? f.nt : 1;
    const int r0 = ((z - 4) * (int) gridDim.x + (int) blockIdx.x) * RB;
    if (r0 >= nr * nc) return;   // the whole block
    const int ra = r0 + h, col = ra / nr, rg = ra - col * nr;   // nt columns: rows nr apart a column
    const bool ok = ra < nr * nc;
    int i = 0;
    float s = 0.0f;
    if (ok) {
        while (i + 1 < f.nj && rg >= f.n0[i + 1]) ++i;
        const float * __restrict__ w = f.W[i] + (int64_t) (rg - f.n0[i]) * f.K, * __restrict__ x = f.x[i] + (int64_t) col * f.K;
        const int n = f.K;
        for (int k0 = t; k0 < n; k0 += 9 * 256) {
            float va[9], vb[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) { const int k = k0 + u * 256; va[u] = k < n ? w[k] : 0.0f; vb[u] = k < n ? x[k] : 0.0f; }
#pragma unroll
            for (int u = 0; u < 9; ++u) if (k0 + u * 256 < n) s = fmaf(va[u], vb[u], s);   // mv.hip is built without contraction: the FMA of inkling.hip's strided_dot by hand
        }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = s;
    __syncthreads();
    if (t == 0 && ok) {
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) a += sh[4 * h + j];
        f.y[i][(int64_t) col * (f.n0[i + 1] - f.n0[i]) + rg - f.n0[i]] = a;
    }
}
template <ggml_type T, int NT = 1>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_quad(QuadArgs a, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    if (z >= 4) { quad_f32(a.f, z); return; }
    if ((int) blockIdx.x >= a.nrg[z]) return;   // the whole block: past this matrix's row groups
    mv_fast_body<T, NT, 0>(a.W[z], a.y[z], NT > 1 ? a.ys[z] : 0, a.o[z], NT > 1 ? a.N[z] : 0, a.N[z], nsb_full, rem, W_tail, rg_bytes, 0);
}

// MoE prefill: items (expert, first row) of NT rows each, blockIdx.z = the item
template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE))) k_mv_fastn_items(const uint8_t * __restrict__ W0,
        size_t mat_bytes, const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N,
        int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    mv_fast_body<T, NT, 0>(W0 + (size_t) it.x * mat_bytes, y + (int64_t) it.y * ys, ys, out + (int64_t) it.y * os, os, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_gate8(const uint8_t * __restrict__ W0, size_t mat_bytes,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    mv_fast_body<T, 1, 0>(W0 + (size_t) ids[z] * mat_bytes, y + (z / 8) * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

// ---- shims (mv_common.cuh)
template <ggml_type T, int NT> void mvk_fast G9_MVK_MV {
    k_mv_fast<T, NT><<<grid, block, lds, s>>>(W, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes, ps);
}
template <ggml_type T, int NT, int V> void mvk_fastn G9_MVK_MV {
    k_mv_fastn<T, NT, V><<<grid, block, lds, s>>>(W, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes, ps);
}
template <ggml_type T> void mvk_fast_ids G9_MVK_IDS {
    k_mv_fast_ids<T><<<grid, block, lds, s>>>(W, mat_bytes, ids, y, yz, out, oz, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T> void mvk_fast_ids2 G9_MVK_IDS2 {
    k_mv_fast_ids2<T><<<grid, block, lds, s>>>(Wa, Wb, mat_bytes, ids, nz, y, yz, oa, ob, oz, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T> void mvk_fast_pair G9_MVK_PAIR {
    k_mv_fast_pair<T><<<grid, block, lds, s>>>(W0, W1, y0, y1, o0, o1, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T, int NT> void mvk_fast_quad G9_MVK_QUAD {
    k_mv_fast_quad<T, NT><<<grid, block, lds, s>>>(a, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T, int NT> void mvk_fastn_items G9_MVK_ITEMS {
    k_mv_fastn_items<T, NT><<<grid, block, lds, s>>>(W, mat_bytes, items, y, ys, out, os, N, nsb_full, rem, W_tail, rg_bytes);
}
template <ggml_type T> void mvk_gate8 G9_MVK_IDS {
    k_mv_gate8<T><<<grid, block, lds, s>>>(W, mat_bytes, ids, y, yz, out, oz, N, nsb_full, rem, W_tail, rg_bytes);
}

#define G9_INST_FAST(T, NT) template void mvk_fast<T, NT> G9_MVK_MV;
#define G9_INST_FASTN(T, NT, V) template void mvk_fastn<T, NT, V> G9_MVK_MV;
// 1 to 4 columns: every G9_FASTN_V variant
#define G9_INST_FASTN_ALL(T, NT) G9_INST_FASTN(T, NT, 0) G9_INST_FASTN(T, NT, 1) G9_INST_FASTN(T, NT, 2) G9_INST_FASTN(T, NT, 3) G9_INST_FASTN(T, NT, 4)
#define G9_INST_FAST_DENSE(T) G9_INST_FAST(T, 1) G9_INST_FAST(T, 2) G9_INST_FAST(T, 3) G9_INST_FAST(T, 4) G9_INST_FAST(T, 8) \
    G9_INST_FASTN_ALL(T, 1) G9_INST_FASTN_ALL(T, 2) G9_INST_FASTN_ALL(T, 3) G9_INST_FASTN_ALL(T, 4) G9_INST_FASTN(T, 8, 0)
#define G9_INST_FAST_QUAD(T, NT) template void mvk_fast_quad<T, NT> G9_MVK_QUAD;
// the MoE decode launches, the prefill items, the pair and the quad
#define G9_INST_FAST_MOE(T) template void mvk_fast_ids<T> G9_MVK_IDS; template void mvk_fast_ids2<T> G9_MVK_IDS2; \
    template void mvk_fast_pair<T> G9_MVK_PAIR; template void mvk_fastn_items<T, 8> G9_MVK_ITEMS; \
    template void mvk_fastn_items<T, 1> G9_MVK_ITEMS; template void mvk_fastn_items<T, 2> G9_MVK_ITEMS; template void mvk_fastn_items<T, 4> G9_MVK_ITEMS; \
    G9_INST_FAST_QUAD(T, 1) G9_INST_FAST_QUAD(T, 2) G9_INST_FAST_QUAD(T, 3) G9_INST_FAST_QUAD(T, 4) \
    G9_INST_FAST_QUAD(T, 5) G9_INST_FAST_QUAD(T, 6) G9_INST_FAST_QUAD(T, 7) G9_INST_FAST_QUAD(T, 8)
#define G9_INST_GATE8(T) template void mvk_gate8<T> G9_MVK_IDS;

} // namespace g9
