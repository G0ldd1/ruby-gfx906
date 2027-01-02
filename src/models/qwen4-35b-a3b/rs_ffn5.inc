// G9_RS_FFN5 (default on; =0: k_ffn): k_ffn5 = k_ffn's arithmetic bit for bit (same lanes, same order, same launch),
// with less VGPR state: k_ffn sat at its 128-VGPR cap (512 threads) and spilled ~42 VGPRs a lane, the stores before gate + up
// and ~40 reloads inside its weight stream (a scratch reload shares vmcnt with the weight loads, so each one waited for them).
// The wave index and each item's expert id are wave-uniform (readfirstlane), so row bases are SGPRs and only lane offsets
// take VGPRs. Included by qwen4_rsplit.inc inside namespace rs, after k_ffn.
// Layers with Q4_K gate, up and down (half of Agnes 3.1 Flash's): one card runs them in layer_moe's own order of sums (qwen4_q4x.inc),
// not in k_q4_gu's, so k_ffn5 does too: X4 below. Here q4x_sb on the file's own word order (a row split packs no experts).
static __device__ __forceinline__ float x4_sb(const uint8_t * sb, int lane, const int * y) {
#pragma clang fp contract(off)
    uint32_t w[36];
    v4_words<36>(sb, lane, w);
    const float d = q8_h2f(w[0] & 0xffffu), dm = q8_h2f(w[0] >> 16);
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int sc[2], mn[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int ib = 2 * p + i;
            if (ib < 4) { sc[i] = q4rd8(w, 4 + ib) & 63; mn[i] = q4rd8(w, 8 + ib) & 63; }
            else {
                sc[i] = (q4rd8(w, 8 + ib) & 15) | ((q4rd8(w, ib) >> 6) << 4);
                mn[i] = (q4rd8(w, 8 + ib) >> 4) | ((q4rd8(w, 4 + ib) >> 6) << 4);
            }
            d8[i] = q8_h2f((uint32_t) y[9 * ib] & 0xffffu);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sd = 0.0f, sm = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ib = 2 * p + i, u0 = y[9 * ib + 1 + j], u1 = y[9 * ib + 5 + j];
                int dot = __builtin_amdgcn_sdot4((int) ((w[4 + 8 * p + j] >> (4 * i)) & 0x0f0f0f0fu), u0, 0, false);
                dot = __builtin_amdgcn_sdot4((int) ((w[8 + 8 * p + j] >> (4 * i)) & 0x0f0f0f0fu), u1, dot, false);
                const int sum = __builtin_amdgcn_sdot4(0x01010101, u1, __builtin_amdgcn_sdot4(0x01010101, u0, 0, false), false);
                sd += q6x_product(d8[i], (float) (dot * sc[i]));
                sm += q6x_product(d8[i], (float) (sum * mn[i]));
            }
            s += q6x_product(d, sd) - q6x_product(dm, sm);
        }
    }
    return s;
}
// k_q4x_router's sums: a row by 64 strided partial sums, the shared expert's gate by 256
static __device__ __forceinline__ float x4_route(const float * w, const float * x, int lane, bool gate) {
    float a = 0.0f;
    if (!gate) {
#pragma unroll 8
        for (int k = lane; k < Q4_E; k += 64) a += w[k] * x[k];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
        return a;
    }
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
        float d = 0.0f;
        for (int i = 64 * q + lane; i < Q4_E; i += 256) d += w[i] * x[i];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) d += __shfl_xor(d, o, 64);
        a += d;
    }
    return a;
}

template <ggml_type TG, ggml_type TD>
__global__ void __launch_bounds__(BT) k_ffn5(FfnArgs A, int C, unsigned gen, int seq) {
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    constexpr bool X4 = TG == GGML_TYPE_Q4_K && TD == GGML_TYPE_Q4_K;
    RS_ST(0);
    // ---- router logits: a wave a row, all columns (the weights read once)
    for (int n = b * 8 + wave; n < NE + 1; n += 8 * G) {
        if constexpr (X4) {
            for (int t = 0; t < C; ++t) {
                const float a = x4_route(n < NE ? A.Wr + (size_t) n * Q4_E : A.ws, A.x + (size_t) t * Q4_E, lane, n == NE);
                if (lane == 0) { if (n < NE) A.lg[t * NE + n] = a; else A.sg[t] = 1.0f / (1.0f + expf(-a)); }
            }
            continue;
        }
        const float4 * w4 = (const float4 *) (n < NE ? A.Wr + (size_t) n * Q4_E : A.ws);
        float4 a4[Q4_E / 256];
#pragma unroll
        for (int k = 0; k < Q4_E / 256; ++k) a4[k] = w4[k * 64 + lane];
        for (int t = 0; t < C; ++t) {
            const float4 * x4 = (const float4 *) (A.x + (size_t) t * Q4_E);
            float4 b4[Q4_E / 256];
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) b4[k] = x4[k * 64 + lane];
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
            if (lane == 0) { if (n < NE) A.lg[t * NE + n] = a; else A.sg[t] = 1.0f / (1.0f + expf(-a)); }
        }
    }
    RS_ST(1);
    gbar(A, gen++);
    RS_ST(2);
    // ---- route: block t picks column t's experts (k_q4_router's selection)
    if (b < C) {
        __shared__ float sh[9], pv[256];
        const int t = b, e = tid;
        const float l = e < NE ? A.lg[t * NE + e] : -INFINITY;
        const float mx = block_max<256>(l, sh), ex = e < NE ? expf(l - mx) : 0.0f, p = ex * (1.0f / block_sum<256>(ex, sh));
        if (e < 256) pv[e] = p;
        __syncthreads();
        if (e < 64) {
            float kv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = pv[e + 64 * j];
            int myid = 0; float myw = 0.0f, s = 0.0f;
            for (int k = 0; k < KX; ++k) {
                float bv = kv[0]; int bj = 0;
#pragma unroll
                for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
                float m = bv;
#pragma unroll
                for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
                int bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long msk = __ballot(bv == m && bj == j);
                    if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
                }
                if (e == k) { myid = bi; myw = m; }
                s += m;
            }
            if (e < KX) { A.ids[t * KX + e] = myid; A.wts[t * KX + e] = myw / fmaxf(s, 6.103515625e-5f) * A.scale; }
        }
    }
    RS_ST(3);
    gbar(A, gen++);
    RS_ST(4);
    // ---- gate + up: items (expert row z of 9 C, row group), 8 waves each (k_q4_gu's body)
    const int nrg = A.two ? FF / 128 : FF / 64, r0 = A.two ? A.card * nrg : 0;
    const int nz = C * KX, nit = (nz + C) * nrg;
    {
        __shared__ int yi[Q4_E / 32 * 9], ysum[Q4_E / 32], ys16[Q4_E / 16];
        __shared__ float rg[8][64], ru[8][64];
        __shared__ int lh[MR * 18];
        int lt = -1, nr = 0;
        for (int i = b; i < nit; i += G, ++nr) {
            const int z = i / nrg, r = r0 + i % nrg;
            const bool shx = z >= nz;
            const int t = shx ? z - nz : z / KX;
            if (t != lt) { __syncthreads(); q4_yload(A.y + (size_t) t * (Q4_E / 32), Q4_E / 32, yi, ysum, ys16); lt = t; }
            float ag = 0.0f, au = 0.0f;
            if (wave < 8) {
                if constexpr (X4) {
                    const int ez = shx ? 0 : __builtin_amdgcn_readfirstlane(A.ids[z]);
                    const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : A.Wg + (size_t) ez * A.gm + (size_t) r * A.gr;
                    const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : A.Wu + (size_t) ez * A.gm + (size_t) r * A.gr;
                    ag = shx ? q6x_shared<false, 32>(wg, lane, yi, wave) : x4_sb(wg + wave * 36 * 256, lane, yi + wave * 72);
                    au = shx ? q6x_shared<false, 32>(wu, lane, yi, wave) : x4_sb(wu + wave * 36 * 256, lane, yi + wave * 72);
                } else if (TG == GGML_TYPE_Q8_0 || shx) {
                    const int ez = shx ? 0 : __builtin_amdgcn_readfirstlane(A.ids[z]);
                    const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : A.Wg + (size_t) ez * A.gm + (size_t) r * A.gr;
                    const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : A.Wu + (size_t) ez * A.gm + (size_t) r * A.gr;
#pragma unroll
                    for (int q = 0; q < Q4_E / 512; ++q) {
                        const int sb = wave + 8 * q;
                        uint32_t wv[17], wx[17];
                        q8v4_load(wg + (size_t) sb * 17 * 256, lane, wv); q8v4_load(wu + (size_t) sb * 17 * 256, lane, wx);
                        q8v4_dot(wv, yi + sb * 2 * 9, ag); q8v4_dot(wx, yi + sb * 2 * 9, au);
                    }
                } else if constexpr (TG != GGML_TYPE_Q8_0) {
                    constexpr int W = Q4K<TG>::W, GG = Q4K<TG>::G;
                    const size_t off = (size_t) __builtin_amdgcn_readfirstlane(A.ids[z]) * A.gm + (size_t) r * A.gr;
                    for (int sb = wave; sb < Q4_E / (256 * GG); sb += 8) {
                        kq_sb<TG>(A.Wg + off + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ysum + sb * 8 * GG, ys16 + sb * 16 * GG, ag);
                        kq_sb<TG>(A.Wu + off + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ysum + sb * 8 * GG, ys16 + sb * 16 * GG, au);
                    }
                }
                rg[wave][lane] = ag; ru[wave][lane] = au;
            }
            __syncthreads();
            if (wave == 0) {
                float g = 0.0f, u = 0.0f;
                if (X4 && !shx) {   // ids_waves == 3: wave k adds superblocks k, k + 3, k + 6
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        float ga = 0.0f, ua = 0.0f;
#pragma unroll
                        for (int q = k; q < 8; q += 3) { ga += rg[q][lane]; ua += ru[q][lane]; }
                        g += ga; u += ua;
                    }
                } else
#pragma unroll
                for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
                q8_1_store_f((g / (1.0f + expf(-g))) * u, (block_q8_1 *) (lh + nr * 18), lane);
            }
            __syncthreads();
        }
        auto put = [&](int rr) {   // the items' q8_1 blocks to VRAM; rr: their first row group (mine, then the other card's)
            for (int k = tid; k < nr * 18; k += BT) {
                const int i = b + (k / 18) * G, z = i / nrg, r = rr + i % nrg;
                int * d = (int *) (z >= nz ? A.shq + (size_t) (z - nz) * (FF / 32) : A.hq + (size_t) z * (FF / 32)) + r * 18;
                d[k % 18] = lh[k];
            }
        };
        RS_ST(5);
        put(r0);
        if (A.two) { if (nr) { xswap(A, lh, nr * 18, 256, seq); put(nrg - r0); } ++seq; }
    }
    RS_ST(6);
    gbar(A, gen++);
    RS_ST(7);
    // ---- down: items (column, row group), a wave an expert + the shared one (k_q4_down's body)
    {
        constexpr int NB = FF / 32;
        __shared__ int yi[KX * NB * 9], ysum[KX * NB], ys16[KX * NB * 2];
        __shared__ float dn[8][64];
        __shared__ float lo[MR * 64];
        const int ng = A.two ? Q4_E / 128 : Q4_E / 64, g0 = A.two ? A.card * ng : 0, k = wave;
        int nr = 0, lt = -1;
        for (int i = b; i < C * ng; i += G, ++nr) {
            const int t = i / ng, r = g0 + i % ng;
            if (t != lt) {
                __syncthreads();
                const int * s0 = (const int *) (A.hq + (size_t) t * KX * NB);
                for (int q = tid; q < KX * NB * 9; q += BT) yi[q] = s0[q];
                __syncthreads();
                for (int q = tid; q < KX * NB; q += BT) {
                    int l0 = 0, h0 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { l0 = __builtin_amdgcn_sdot4(0x01010101, yi[q * 9 + 1 + j], l0, false); h0 = __builtin_amdgcn_sdot4(0x01010101, yi[q * 9 + 5 + j], h0, false); }
                    ysum[q] = l0 + h0; ys16[2 * q] = l0; ys16[2 * q + 1] = h0;
                }
                __syncthreads();
                lt = t;
            }
            float a = 0.0f;
            const int * yb = yi + k * NB * 9;
            if constexpr (X4) {
                const uint8_t * base = A.Wd + (size_t) __builtin_amdgcn_readfirstlane(A.ids[t * KX + k]) * A.dm + (size_t) r * A.dr;
                float p[2];
#pragma unroll 1
                for (int sb = 0; sb < 2; ++sb) p[sb] = x4_sb(base + sb * 36 * 256, lane, yb + sb * 72);
                a = (0.0f + (0.0f + p[0])) + (0.0f + p[1]);   // ids_waves == 2
            } else if (TD == GGML_TYPE_Q8_0) {
                const uint8_t * base = A.Wd + (size_t) __builtin_amdgcn_readfirstlane(A.ids[t * KX + k]) * A.dm + (size_t) r * A.dr;
#pragma unroll
                for (int sb = 0; sb < FF / 64; sb += 2) {
                    uint32_t wv[17], wx[17];
                    q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
            } else if constexpr (TD != GGML_TYPE_Q8_0) {
                constexpr int W = Q4K<TD>::W, GG = Q4K<TD>::G;
                const uint8_t * base = A.Wd + (size_t) __builtin_amdgcn_readfirstlane(A.ids[t * KX + k]) * A.dm + (size_t) r * A.dr;
#pragma unroll
                for (int sb = 0; sb < FF / (256 * GG); ++sb)
                    kq_sb<TD>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * GG * 9, ysum + k * NB + sb * 8 * GG, ys16 + 2 * k * NB + sb * 16 * GG, a);
            }
            dn[k][lane] = a;
            __syncthreads();
            if (k == 0) {
                float s = 0.0f;
                for (int j = 0; j < KX; ++j) s += A.wts[t * KX + j] * dn[j][lane];
                lo[nr * 64 + lane] = s;
            }
            __syncthreads();
        }
        // the shared expert: item j of this block in wave j % 8, all at once
        for (int j = wave; j < nr; j += 8) {
            const int i = b + j * G, t = i / ng, r = g0 + i % ng;
            const uint8_t * base = A.Sd + (size_t) r * A.sdr;
            const int * yb = (const int *) (A.shq + (size_t) t * NB);
            float a = 0.0f;
            if constexpr (X4) {
#pragma unroll 1
                for (int q = 0; q < 8; ++q) a += q6x_shared<false, 8>(base, lane, yb, q);
                lo[j * 64 + lane] += a * A.sg[t];
                continue;
            }
#pragma unroll 2   // k_ffn: all 4 (136 words in flight: the spills); the same order
            for (int sb = 0; sb < FF / 64; sb += 2) {
                uint32_t wv[17], wx[17];
                q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
            }
            lo[j * 64 + lane] += a * A.sg[t];
        }
        __syncthreads();
        RS_ST(8);
        auto put = [&](int gg) { for (int q = tid; q < nr * 64; q += BT) { const int i = b + (q / 64) * G; A.out[(size_t) (i / ng) * Q4_E + (gg + i % ng) * 64 + q % 64] = lo[q]; } };
        put(g0);
        if (A.two) { if (nr) { xswap(A, (int *) lo, nr * 64, 1024, seq); put(ng - g0); } ++seq; }
    }
    RS_ST(9);
}

