#pragma once

// Matrix product of a vision encoder on gfx906: fp16 weights, fp32 activations rounded to fp16, fp32 sums.
//
// rocBLAS's kernels for these types (HS_HPA) take one v_fma_mix_f32 a product, half the rate of its fp16 kernels. Here
// every sum goes through v_dot2_f32_f16: two products an instruction, and the sum stays in fp32.
//
// A block computes 64 rows of the weights x 64 tokens, 64 of the K inputs a step. Lane (mg, ng) holds rows 4 mg .. 4 mg + 3
// of tokens 4 ng .. 4 ng + 3. LDS packets of 4 dwords [pair][row/4], XORed as in g906-vit-attn.cuh. (128 rows a block read
// LDS less but were slower at nearly every size: fewer waves cover the waits.)

#include "g906-vit-attn.cuh" // g906_h2, g906_h8, g906_dot2

template <bool BF16>
static __device__ __forceinline__ g906_h2 g906_weight_pair(const uint32_t w) {
    if constexpr (BF16) {
        return g906_h2{(_Float16) __builtin_bit_cast(float, w << 16), (_Float16) __builtin_bit_cast(float, w & 0xffff0000u)};
    } else {
        return __builtin_bit_cast(g906_h2, w);
    }
}

// w: [M][K], x: [N][K], dst: [N][M], strides in elements; K a multiple of 8. Grid (ceil(M/64), ceil(N/64)).
template <bool BF16>
__launch_bounds__(256, 2)
static __global__ void k_g906_vit_mm(
        const uint16_t * __restrict__ w, const float * __restrict__ x, float * __restrict__ dst,
        const int64_t w_row, const int64_t x_row, const int64_t dst_row, const int K, const int M, const int N) {
    constexpr int KP = 32; // pairs of inputs a step

    __shared__ g906_h8 ws[KP*16];
    __shared__ g906_h8 xs[KP*16];
    g906_h2 * wsd = (g906_h2 *) ws;
    g906_h2 * xsd = (g906_h2 *) xs;

    const int tid = threadIdx.x, mg = tid >> 4, ng = tid & 15;
    const int m0 = blockIdx.x*64, n0 = blockIdx.y*64;

    // loads: a lane takes 16 inputs of one row of each, run c of the step's four
    const int row = tid >> 2, c0 = tid & 3;
    const int slot = (((row >> 2) ^ (c0 << 1)) << 2) + (row & 3);
    const uint16_t * w_src = w + (int64_t) min(m0 + row, M - 1)*w_row;
    const float    * x_src = x + (int64_t) min(n0 + row, N - 1)*x_row;

    uint32_t wr[8];
    float    xr[16];
    // Runs of 8 inputs. One past K reads the last run instead and is zeroed when it is stored, not here: touching a
    // loaded value would wait for it, and the loads are meant to run behind the sums.
    const auto load = [&](const int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t * a = (const uint32_t *) (w_src + min(k0 + c0*16 + 8*u, K - 8));
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                wr[4*u + p] = a[p];
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const float * b = x_src + min(k0 + c0*16 + 8*u, K - 8);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                xr[8*u + p] = b[p];
            }
        }
    };

    float s[4][4] = {};
    load(0);

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 2*KP) {
        __syncthreads(); // the last step is read
        if (K - k0 < 2*KP) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                wr[p] = k0 + c0*16 + 2*p < K ? wr[p] : 0u;
            }
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                xr[p] = k0 + c0*16 + p < K ? xr[p] : 0.0f;
            }
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            wsd[(c0*8 + p)*64 + slot] = g906_weight_pair<BF16>(wr[p]);
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            xsd[(c0*8 + p)*64 + slot] = g906_h2{(_Float16) xr[2*p], (_Float16) xr[2*p + 1]};
        }
        __syncthreads();

        if (k0 + 2*KP < K) { // the next step's loads run behind this one's sums
            load(k0 + 2*KP);
        }

        // The packets of pair e + 1 are fetched before the sums of pair e: a fetch takes longer than 16 sums.
        g906_h8 wv = ws[mg], xv = xs[ng];
#pragma unroll 1
        for (int c = 0; c < KP/8; ++c) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int e = (c*8 + p + 1) % KP; // after the last pair: pair 0 again, unused
                const int f = (p < 7 ? c : (c + 1) % (KP/8)) << 1;
                const g906_h8 wn = ws[e*16 + (mg ^ f)];
                const g906_h8 xn = xs[e*16 + (ng ^ f)];
#pragma unroll
                for (int a = 0; a < 4; ++a) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        s[a][b] = g906_dot2(g906_pair(wv, a), g906_pair(xv, b), s[a][b]);
                    }
                }
                wv = wn;
                xv = xn;
            }
        }
    }

#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int n = n0 + 4*ng + b;
        if (n < N) {
            float * out = dst + (int64_t) n*dst_row + m0 + 4*mg;
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                if (m0 + 4*mg + a < M) {
                    out[a] = s[a][b];
                }
            }
        }
    }
}
