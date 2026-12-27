// The two-column Q4_K kernel of mv_wide.inc (mv_q4kn).
#include "mv_fast.cuh"

namespace g9 {

// v4 Q4_K, NT columns: vec_dot_q4_K_q8_1's arithmetic and order a column, each nibble word and scale decoded once. The
// plain kernel (k_mv_q8) decodes a column at a time and spills from 3 columns on, so mv_q8 runs it 2 + 2 + ..
template <int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE))) k_mv_q4kn(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y,
        int64_t ystride, float * __restrict__ out, int64_t ostride, int N, int nsb, size_t rg_bytes, int64_t pstride) {
    constexpr int W = sizeof(block_q4_K) / 4;
    extern __shared__ float red[];
    const int S = blockDim.x / 64, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) y;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb; j += SG) {
        uint32_t w[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, w);
        const half2 dm = *(const half2 *) w;
        const float2 dmf = __half22float2(dm);
        const uint32_t s01 = w[1], s23 = w[2], s45 = w[3];   // scales[0..5], 16 bits each
        const uint32_t sc16[6] = {s01 & 0xFFFFu, s01 >> 16, s23 & 0xFFFFu, s23 >> 16, s45 & 0xFFFFu, s45 >> 16};
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {   // sub-blocks 2p, 2p + 1
            const int jm = p & 1;
            const uint32_t a0 = sc16[jm], a2 = sc16[jm + 2], a4 = sc16[jm + 4];
            const uint32_t x0 = p < 2 ? a0 & 0x3f3f : (a4 & 0x0f0f) | ((a0 & 0xc0c0) >> 2), x1 = p < 2 ? a2 & 0x3f3f : ((a4 >> 4) & 0x0f0f) | ((a2 & 0xc0c0) >> 2);
            const int sc[2] = {(int) (x0 & 255u), (int) (x0 >> 8)}, m[2] = {(int) (x1 & 255u), (int) (x1 >> 8)};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v0 = w[4 + 8 * p + k], v1 = w[4 + 8 * p + k + 4];
                const int g[4] = {(int) (v0 & 0x0F0F0F0Fu), (int) (v1 & 0x0F0F0F0Fu), (int) ((v0 >> 4) & 0x0F0F0F0Fu), (int) ((v1 >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const CAS int * yq = y0 + (t * ystride + (int64_t) j * 8 + 2 * p) * 9;
                    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int u0 = YQ(i, k), u1 = YQ(i, k + 4);
                        const int dot1 = __builtin_amdgcn_sdot4(g[2 * i + 1], u1, __builtin_amdgcn_sdot4(g[2 * i], u0, 0, false), false);
                        const int dot2 = __builtin_amdgcn_sdot4(0x01010101, u1, __builtin_amdgcn_sdot4(0x01010101, u0, 0, false), false);
                        sumf_d += YD(i) * (dot1 * sc[i]);
                        sumf_m += YD(i) * (dot2 * m[i]);
                    }
                    s[t] += dmf.x * sumf_d - dmf.y * sumf_m;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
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

template <int NT> void mvk_q4kn(G9_MVK_LAUNCH, const uint8_t * W, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int N, int nsb, size_t rg_bytes, int64_t ps) {
    k_mv_q4kn<NT><<<grid, block, lds, s>>>(W, y, ys, out, os, N, nsb, rg_bytes, ps);
}
template void mvk_q4kn<2>(G9_MVK_LAUNCH, const uint8_t * W, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int N, int nsb, size_t rg_bytes, int64_t ps);

} // namespace g9
