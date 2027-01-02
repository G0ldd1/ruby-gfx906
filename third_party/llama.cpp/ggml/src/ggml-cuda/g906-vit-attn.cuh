#pragma once

// Flash attention of a vision encoder on gfx906: fp16 K and V, no mask, every token sees every token, heads of 64 or 72.
//
// The tile kernel (fattn-tile.cuh) spreads a query's V over 32 lanes, two or four values a lane, so a head of 72 costs as
// much as one of 128, and its p.V sums take one instruction a product once they are in fp32. Here both products go
// through v_dot2_f32_f16 (two products and an fp32 sum an instruction), p.V over two keys at a time, and a lane holds
// 4 queries x 4 or 5 values.
//
// A block takes 64 queries of one head and walks all keys, 64 a step. Lane (qg, g) scores queries 4 qg .. 4 qg + 3
// against keys 4 g .. 4 g + 3, then sums their values X g .. X g + X - 1. The weights are kept in fp16 times 2^15: a
// long image has many weights below fp16's smallest normal number (6e-5).
//
// LDS packets are 4 dwords. Their index is XORed so that the lanes of a store hit different banks; all lanes of a load
// read the same depth, where the XOR only permutes them.

typedef _Float16 g906_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 g906_h8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ g906_h2 g906_pair(const g906_h8 x, const int i) {
    return g906_h2{x[2*i], x[2*i + 1]};
}

static __device__ __forceinline__ float g906_dot2(const g906_h2 a, const g906_h2 b, const float c) {
#if defined(__gfx906__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return (float) a[0]*(float) b[0] + (float) a[1]*(float) b[1] + c;
#endif // defined(__gfx906__)
}

// exp(x) for x <= 0, 1 ulp of 2^(x log2(e)); what is too small ends as 0
static __device__ __forceinline__ float g906_exp_neg(const float x) {
    const float y = x*1.44269504f;
#if defined(__gfx906__)
    float r;
    asm("v_exp_f32_e32 %0, %1" : "=v"(r) : "v"(y));
    return r;
#else
    return exp2f(y);
#endif // defined(__gfx906__)
}

// q: [head][token][D] fp32, k and v: the same in fp16, strides in elements. dst: [token][head][D]. Grid (ceil(N/64), H).
template <int D>
__launch_bounds__(256, 2)
static __global__ void k_g906_vit_attn(
        const float * __restrict__ q, const _Float16 * __restrict__ k, const _Float16 * __restrict__ v, float * __restrict__ dst,
        const int64_t q_row, const int64_t q_head, const int64_t k_row, const int64_t k_head, const int64_t v_row, const int64_t v_head,
        const int N, const int H, const float scale) {
    static_assert(D == 64 || D == 72, "head size");
    constexpr int P   = D/2;                // pairs of a row
    constexpr int X   = (D + 15)/16;        // values of V a lane (D = 72: 80 slots, the last 8 idle)
    constexpr int CP  = D == 72 ? 3 : 4;    // pairs of Q or K a load
    constexpr int NL  = P/(4*CP);           // loads a lane
    constexpr int VC  = D == 72 ? 12 : 8;   // values of V a load
    constexpr int KT  = 64;                 // keys a step

    __shared__ g906_h8 qs[P*16];            // [pair][query/4]
    __shared__ g906_h8 ks[(P > KT/2 ? P : KT/2)*16]; // K [pair][key/4], then the weights [key/2][query/4]
    __shared__ g906_h2 vs[(KT/2)*X*16];     // [key/2][x][g]: V of two keys at value X g + x

    const int tid = threadIdx.x, qg = tid >> 4, g = tid & 15;
    const int t0 = blockIdx.x*64, h = blockIdx.y;
    const int row = tid >> 2, lc = tid & 3; // Q and K loads: this lane's row and its first chunk

    const float    * qh = q + h*q_head;
    const _Float16 * kh = k + h*k_head;
    const _Float16 * vh = v + h*v_head;

    // where chunk lc + 4 i goes; the XOR depends on lc alone
    const int slot = (((row >> 2) ^ (lc << 1)) << 2) + (row & 3);
    g906_h2 * qsd = (g906_h2 *) qs;
    g906_h2 * ksd = (g906_h2 *) ks;

    {
        const float * src = qh + (int64_t) min(t0 + row, N - 1)*q_row;
#pragma unroll
        for (int i = 0; i < NL; ++i) {
#pragma unroll
            for (int p = 0; p < CP; ++p) {
                const int e = (lc + 4*i)*CP + p;
                qsd[e*64 + slot] = g906_h2{(_Float16) (src[2*e]*scale), (_Float16) (src[2*e + 1]*scale)};
            }
        }
    }

    float m[4], z[4], acc[4][X];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        m[a] = -1.0e30f;
        z[a] = 0.0f;
#pragma unroll
        for (int x = 0; x < X; ++x) {
            acc[a][x] = 0.0f;
        }
    }

    // V loads: two keys and one run of VC values a lane (D = 72: 6 runs, two lanes of eight idle)
    const int  vp = tid >> 3, vc = tid & 7;
    const bool von = vc < D/VC;
    uint32_t vslot[VC/2]; // where the values go, two 16-bit indices a register
#pragma unroll
    for (int y = 0; y < VC/2; ++y) {
        const int d0 = vc*VC + 2*y, d1 = d0 + 1;
        vslot[y] = ((vp*X + d0 % X)*16 + d0/X) | ((vp*X + d1 % X)*16 + d1/X) << 16;
    }

    g906_h2 kr[NL*CP];
    {
        const g906_h2 * src = (const g906_h2 *) (kh + (int64_t) min(row, N - 1)*k_row);
#pragma unroll
        for (int i = 0; i < NL; ++i) {
#pragma unroll
            for (int p = 0; p < CP; ++p) {
                kr[i*CP + p] = src[(lc + 4*i)*CP + p];
            }
        }
    }

#pragma unroll 1
    for (int kb = 0; kb < N; kb += KT) {
        __syncthreads(); // the last step's weights and values are read
#pragma unroll
        for (int i = 0; i < NL; ++i) {
#pragma unroll
            for (int p = 0; p < CP; ++p) {
                ksd[((lc + 4*i)*CP + p)*64 + slot] = kr[i*CP + p];
            }
        }
        __syncthreads();

        g906_h2 va[VC/2], vb[VC/2];
        if (von) {
            const g906_h2 * a = (const g906_h2 *) (vh + (int64_t) min(kb + 2*vp,     N - 1)*v_row) + vc*(VC/2);
            const g906_h2 * b = (const g906_h2 *) (vh + (int64_t) min(kb + 2*vp + 1, N - 1)*v_row) + vc*(VC/2);
#pragma unroll
            for (int y = 0; y < VC/2; ++y) {
                va[y] = a[y];
                vb[y] = b[y];
            }
        }

        float s[4][4] = {};
#pragma unroll 1
        for (int c = 0; c < P/CP; ++c) {
            const int f = (c & 3) << 1;
#pragma unroll
            for (int p = 0; p < CP; ++p) {
                const g906_h8 qv = qs[(c*CP + p)*16 + (qg ^ f)];
                const g906_h8 kv = ks[(c*CP + p)*16 + (g  ^ f)];
#pragma unroll
                for (int a = 0; a < 4; ++a) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        s[a][j] = g906_dot2(g906_pair(qv, a), g906_pair(kv, j), s[a][j]);
                    }
                }
            }
        }

        if (von) {
#pragma unroll
            for (int y = 0; y < VC; ++y) {
                vs[vslot[y/2] >> 16*(y & 1) & 0xffff] = g906_h2{va[y/2][y & 1], vb[y/2][y & 1]};
            }
        }

        if (N - kb < KT) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool in = kb + 4*g + j < N;
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    s[a][j] = in ? s[a][j] : -2.0e30f;
                }
            }
        }

        g906_h8 w0, w1;
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            float mx = fmaxf(fmaxf(s[a][0], s[a][1]), fmaxf(s[a][2], s[a][3]));
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, x, 64));
            }
            const float mn = fmaxf(m[a], mx);
            const float cf = g906_exp_neg(m[a] - mn);
            m[a] = mn;
#pragma unroll
            for (int x = 0; x < X; ++x) {
                acc[a][x] *= cf;
            }
            float w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                w[j] = g906_exp_neg(s[a][j] - mn)*32768.0f;
            }
            z[a] = z[a]*cf + ((w[0] + w[1]) + (w[2] + w[3]));
            w0[2*a] = (_Float16) w[0]; w0[2*a + 1] = (_Float16) w[1];
            w1[2*a] = (_Float16) w[2]; w1[2*a + 1] = (_Float16) w[3];
        }
        __syncthreads(); // all lanes are done with K
        ks[(2*g    )*16 + (qg ^ (g & 7))] = w0;
        ks[(2*g + 1)*16 + (qg ^ (g & 7))] = w1;
        __syncthreads();

        if (kb + KT < N) { // the next keys come while the values are summed
            const g906_h2 * src = (const g906_h2 *) (kh + (int64_t) min(kb + KT + row, N - 1)*k_row);
#pragma unroll
            for (int i = 0; i < NL; ++i) {
#pragma unroll
                for (int p = 0; p < CP; ++p) {
                    kr[i*CP + p] = src[(lc + 4*i)*CP + p];
                }
            }
        }

        g906_h8 wv = ks[qg];
        g906_h2 vv[X];
#pragma unroll
        for (int x = 0; x < X; ++x) {
            vv[x] = vs[x*16 + g];
        }
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int e = (2*i + j + 1) % (KT/2);
                const g906_h8 wn = ks[e*16 + (qg ^ ((e >> 1) & 7))];
                g906_h2 vn[X];
#pragma unroll
                for (int x = 0; x < X; ++x) {
                    vn[x] = vs[(e*X + x)*16 + g];
                }
#pragma unroll
                for (int x = 0; x < X; ++x) {
#pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        acc[a][x] = g906_dot2(g906_pair(wv, a), vv[x], acc[a][x]);
                    }
                }
                wv = wn;
#pragma unroll
                for (int x = 0; x < X; ++x) {
                    vv[x] = vn[x];
                }
            }
        }
    }

#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int x = 1; x < 16; x <<= 1) {
            z[a] += __shfl_xor(z[a], x, 64);
        }
        const int t = t0 + 4*qg + a;
        if (t < N) {
            const float norm = 1.0f/z[a]; // z carries the weights' 2^15 too
            float * out = dst + ((int64_t) t*H + h)*D + g*X;
#pragma unroll
            for (int x = 0; x < X; ++x) {
                if (X*16 == D || g*X + x < D) {
                    out[x] = acc[a][x]*norm;
                }
            }
        }
    }
}
