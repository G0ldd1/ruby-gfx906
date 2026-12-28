// G9_RS_FFN6 (default off; =1: the K-quant layers): k_ffn6 = k_ffn5's arithmetic in the same order, with the activations read
// by scalar loads. Every lane of a wave dots its weights with the same 8-bit activations, so y, hq and shq go to SGPRs instead of
// through LDS: no staging copy, no barriers for it, fewer VGPRs. The block sums are taken where they are used.
// hq / shq are written in this same launch: the scalar cache is dropped after the grid barrier, and the pointers are made opaque
// there so that no (invariant) constant-space load moves above it. Included by qwen4_rsplit.inc inside namespace rs, after k_ffn5.
#define CAS6 __attribute__((address_space(4)))
namespace sv {
static __device__ __forceinline__ int ysh(const CAS6 int * b, int h) {
    int a = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) a = __builtin_amdgcn_sdot4(0x01010101, b[1 + 4 * h + k], a, false);
    return a;
}
static __device__ __forceinline__ void q8v4_dot(const uint32_t (&w)[17], const CAS6 int * yb, float & acc) {
    {
        const float dw = q8_h2f(w[0] & 0xFFFFu), dy = q8_h2f((uint32_t) yb[0] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int a0 = (int) __builtin_amdgcn_alignbyte(w[2 * h + 1], w[2 * h], 2);
            const int a1 = (int) __builtin_amdgcn_alignbyte(w[2 * h + 2], w[2 * h + 1], 2);
            int sumi = __builtin_amdgcn_sdot4(a0, yb[1 + 2 * h], 0, false);
            sumi = __builtin_amdgcn_sdot4(a1, yb[2 + 2 * h], sumi, false);
            acc += dw * dy * sumi;
        }
    }
    {
        const float dw = q8_h2f(w[8] >> 16), dy = q8_h2f((uint32_t) yb[9] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int sumi = __builtin_amdgcn_sdot4((int) w[9 + 2 * h], yb[10 + 2 * h], 0, false);
            sumi = __builtin_amdgcn_sdot4((int) w[10 + 2 * h], yb[11 + 2 * h], sumi, false);
            acc += dw * dy * sumi;
        }
    }
}
template <ggml_type T, int W, int BO>
static __device__ __forceinline__ float q4k_blk(const uint32_t (&w)[W], const CAS6 int * yb) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int QS = BO + (q5 ? 48 : 16), SC = BO + 4;
    const float d = q8_h2f(q4rd16(w, BO)), dmin = q8_h2f(q4rd16(w, BO + 2));
    float sd = 0.0f, sm = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int j = ib / 2, sub = ib % 2;
        int sc, m;
        if (ib < 4) { sc = q4rd8(w, SC + ib) & 63; m = q4rd8(w, SC + ib + 4) & 63; }
        else {
            sc = (q4rd8(w, SC + ib + 4) & 0xF) | ((q4rd8(w, SC + ib - 4) >> 6) << 4);
            m = (q4rd8(w, SC + ib + 4) >> 4) | ((q4rd8(w, SC + ib) >> 6) << 4);
        }
        int dot = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t q = (q4rd32(w, QS + 32 * j + 4 * k) >> (4 * sub)) & 0x0F0F0F0Fu;
            if constexpr (q5) q |= ((q4rd32(w, BO + 16 + 4 * k) >> ib) & 0x01010101u) << 4;
            dot = __builtin_amdgcn_sdot4((int) q, yb[ib * 9 + 1 + k], dot, false);
        }
        const float d8 = q8_h2f((uint32_t) yb[ib * 9] & 0xFFFFu);
        sd += d8 * (float) (dot * sc);
        sm += d8 * (float) ((ysh(yb + ib * 9, 0) + ysh(yb + ib * 9, 1)) * m);
    }
    return d * sd - dmin * sm;
}

// Q6_K (ql @0, qh @128, int8 scales @192, d @208; value d sc (q - 32)): d sum d8 sc (dot(q, y) - 32 ysum16), per 16 values
template <int W, int BO>
static __device__ __forceinline__ float q6k_blk(const uint32_t (&w)[W], const CAS6 int * yb) {
    const float d = q8_h2f(q4rd16(w, BO + 208));
    float sf = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int n = ib / 4, g = ib % 4;
        const int QL = BO + 64 * n + (g & 1) * 32, QH = BO + 128 + 32 * n;
        const float d8 = q8_h2f((uint32_t) yb[ib * 9] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int dot = 0;
#pragma unroll
            for (int k = 4 * h; k < 4 * h + 4; ++k) {
                const uint32_t q = ((q4rd32(w, QL + 4 * k) >> ((g >> 1) * 4)) & 0x0F0F0F0Fu) | (((q4rd32(w, QH + 4 * k) >> (2 * g)) & 0x03030303u) << 4);
                dot = __builtin_amdgcn_sdot4((int) q, yb[ib * 9 + 1 + k], dot, false);
            }
            const int sc = (int) (int8_t) q4rd8(w, BO + 192 + 8 * n + 2 * g + h);
            sf += d8 * (float) ((dot - 32 * ysh(yb + ib * 9, h)) * sc);
        }
    }
    return d * sf;
}

// one v4 superblock (256 G values) of type T . y (8 G q8_1 blocks from yb), accumulated into acc
template <ggml_type T>
static __device__ __forceinline__ void kq_sb(const uint8_t * __restrict__ sb, int lane, const CAS6 int * yb,
                                             float & acc) {
    constexpr int W = Q4K<T>::W;
    uint32_t w[W];
    v4_words<W>(sb, lane, w);
    if constexpr (T == GGML_TYPE_Q6_K) {
        acc += q6k_blk<W, 0>(w, yb);
        acc += q6k_blk<W, 210>(w, yb + 8 * 9);
    } else acc += q4k_blk<T, W, 0>(w, yb);
}

}   // namespace sv

template <ggml_type TG, ggml_type TD>
__global__ void __launch_bounds__(BT) k_ffn6(FfnArgs A, int C, unsigned gen, int seq) {
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    RS_ST(0);
    // ---- router logits: a wave a row, all columns (the weights read once)
    for (int n = b * 8 + wave; n < NE + 1; n += 8 * G) {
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
        __shared__ float rg[8][64], ru[8][64];
        __shared__ int lh[MR * 18];
        int nr = 0;
        for (int i = b; i < nit; i += G, ++nr) {
            const int z = i / nrg, r = r0 + i % nrg;
            const bool shx = z >= nz;
            const int t = shx ? z - nz : z / KX;
            const CAS6 int * yi = (const CAS6 int *) (A.y + (size_t) t * (Q4_E / 32));   // wave-uniform: scalar loads
            float ag = 0.0f, au = 0.0f;
            if (wave < 8) {
                if (TG == GGML_TYPE_Q8_0 || shx) {
                    const int ez = shx ? 0 : __builtin_amdgcn_readfirstlane(A.ids[z]);
                    const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : A.Wg + (size_t) ez * A.gm + (size_t) r * A.gr;
                    const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : A.Wu + (size_t) ez * A.gm + (size_t) r * A.gr;
#pragma unroll
                    for (int q = 0; q < Q4_E / 512; ++q) {
                        const int sb = wave + 8 * q;
                        uint32_t wv[17], wx[17];
                        q8v4_load(wg + (size_t) sb * 17 * 256, lane, wv); q8v4_load(wu + (size_t) sb * 17 * 256, lane, wx);
                        sv::q8v4_dot(wv, yi + sb * 2 * 9, ag); sv::q8v4_dot(wx, yi + sb * 2 * 9, au);
                    }
                } else if constexpr (TG != GGML_TYPE_Q8_0) {
                    constexpr int W = Q4K<TG>::W, GG = Q4K<TG>::G;
                    const size_t off = (size_t) __builtin_amdgcn_readfirstlane(A.ids[z]) * A.gm + (size_t) r * A.gr;
                    for (int sb = wave; sb < Q4_E / (256 * GG); sb += 8) {
                        sv::kq_sb<TG>(A.Wg + off + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ag);
                        sv::kq_sb<TG>(A.Wu + off + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, au);
                    }
                }
                rg[wave][lane] = ag; ru[wave][lane] = au;
            }
            __syncthreads();
            if (wave == 0) {
                float g = 0.0f, u = 0.0f;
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
    __builtin_amdgcn_s_dcache_inv();   // hq / shq were written in this launch; gbar drops the vector cache only
    uint64_t hqp = (uint64_t) A.hq, shqp = (uint64_t) A.shq;
    asm volatile("" : "+s"(hqp), "+s"(shqp));   // constant-space loads are invariant: keep them below the barrier (rs_fold.inc)
    RS_ST(7);
    // ---- down: items (column, row group), a wave an expert + the shared one (k_q4_down's body)
    {
        constexpr int NB = FF / 32;
        __shared__ float dn[8][64];
        __shared__ float lo[MR * 64];
        const int ng = A.two ? Q4_E / 128 : Q4_E / 64, g0 = A.two ? A.card * ng : 0, k = wave;
        int nr = 0;
        for (int i = b; i < C * ng; i += G, ++nr) {
            const int t = i / ng, r = g0 + i % ng;
            float a = 0.0f;
            const CAS6 int * yb = (const CAS6 int *) ((const block_q8_1 *) hqp + (size_t) (t * KX + k) * NB);
            if (TD == GGML_TYPE_Q8_0) {
                const uint8_t * base = A.Wd + (size_t) __builtin_amdgcn_readfirstlane(A.ids[t * KX + k]) * A.dm + (size_t) r * A.dr;
#pragma unroll
                for (int sb = 0; sb < FF / 64; sb += 2) {
                    uint32_t wv[17], wx[17];
                    q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                    sv::q8v4_dot(wv, yb + sb * 2 * 9, a); sv::q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
            } else if constexpr (TD != GGML_TYPE_Q8_0) {
                constexpr int W = Q4K<TD>::W, GG = Q4K<TD>::G;
                const uint8_t * base = A.Wd + (size_t) __builtin_amdgcn_readfirstlane(A.ids[t * KX + k]) * A.dm + (size_t) r * A.dr;
#pragma unroll
                for (int sb = 0; sb < FF / (256 * GG); ++sb)
                    sv::kq_sb<TD>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * GG * 9, a);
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
            const CAS6 int * yb = (const CAS6 int *) ((const block_q8_1 *) shqp + (size_t) t * NB);
            float a = 0.0f;
#pragma unroll 2   // k_ffn: all 4 (136 words in flight: the spills); the same order
            for (int sb = 0; sb < FF / 64; sb += 2) {
                uint32_t wv[17], wx[17];
                q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                sv::q8v4_dot(wv, yb + sb * 2 * 9, a); sv::q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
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
#undef CAS6
