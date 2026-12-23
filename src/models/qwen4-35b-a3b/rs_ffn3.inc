// G9_RS_FFN3=1 (default off): k_ffn3 = k_ffn's arithmetic bit for bit (every number is computed by the same lane
// in the same order), with less on the critical path. Included by qwen4_rsplit.inc inside namespace rs, after k_ffn.
//  - The shared expert's gate + up does not depend on the routing: blocks RB0.. (no router row at G = 60) run its items
//    while blocks 0 .. RB0 - 1 compute the router rows, so the gate + up phase holds the routed items only.
//  - Every block routes the columns it needs itself after bar1 (no bar2): softmax with block_max / block_sum's order, then
//    the top 8 by ranks (each value's rank in its wave, then among the 32 candidates; key = p's bits, ties to the lower
//    index as k_q4_router's pick). The weights sum the picks in pick order. Block t writes column t's ids / wts as before.
//  - The router blocks load y before bar1, so the gate + up items start with their weight loads.
//  - Down items go to the blocks from G - 1 down, which at 1 column have no routed gate + up item: those load their down
//    words (routed: registers, shared: LDS) right after routing, so the down phase starts with its weights at hand.
// Two grid barriers a launch (k_ffn: three): the host adds 2 to rs_gen_.
constexpr int RB0 = (NE + 1 + 7) / 8;   // blocks with router rows (8 a block); 60 > RB0: the others run the shared gate + up
template <ggml_type TG, ggml_type TD>
__global__ void __launch_bounds__(BT) k_ffn3(FfnArgs A, int C, unsigned gen, int seq) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    RS_ST(0);
    const int nrg = A.two ? FF / 128 : FF / 64, r0 = A.two ? A.card * nrg : 0;
    const int nz = C * KX, nru = nz * nrg, nsh = C * nrg;                  // routed / shared gate + up items
    const int ng = A.two ? Q4_E / 128 : Q4_E / 64, g0 = A.two ? A.card * ng : 0, ndn = C * ng, i0 = G - 1 - b;   // down items
    __shared__ int yi[Q4_E / 32 * 9], ysum[Q4_E / 32], ys16[Q4_E / 16];
    __shared__ float rg[8][64], ru[8][64];
    __shared__ int lh[MR * 18], lz[MR], lr[MR];
    __shared__ int sid[16 * KX];
    __shared__ float swt[16 * KX];
    int nr = 0, lt = -1;
    // one gate + up item (k_q4_gu's body): z < nz the routed row z, else the shared expert of column z - nz; rl: row group
    // in this card's half. Its q8_1 blocks -> lh slot nr.
    auto gu = [&](int z, int rl) {
        const bool shx = z >= nz;
        const int t = shx ? z - nz : z / KX, r = r0 + rl;
        if (t != lt) { __syncthreads(); q4_yload(A.y + (size_t) t * (Q4_E / 32), Q4_E / 32, yi, ysum, ys16); lt = t; }
        float ag = 0.0f, au = 0.0f;
        if (TG == GGML_TYPE_Q8_0 || shx) {
            const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : A.Wg + (size_t) sid[z] * A.gm + (size_t) r * A.gr;
            const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : A.Wu + (size_t) sid[z] * A.gm + (size_t) r * A.gr;
#pragma unroll
            for (int q = 0; q < Q4_E / 512; ++q) {
                const int sb = wave + 8 * q;
                uint32_t wv[17], wx[17];
                q8v4_load(wg + (size_t) sb * 17 * 256, lane, wv); q8v4_load(wu + (size_t) sb * 17 * 256, lane, wx);
                q8v4_dot(wv, yi + sb * 2 * 9, ag); q8v4_dot(wx, yi + sb * 2 * 9, au);
            }
        } else if constexpr (TG != GGML_TYPE_Q8_0) {
            constexpr int W = Q4K<TG>::W, GG = Q4K<TG>::G, NS = Q4_E / (256 * GG);
            const size_t off = (size_t) sid[z] * A.gm + (size_t) r * A.gr;
            for (int sb = wave; sb < NS; sb += 8) {
                kq_sb<TG>(A.Wg + off + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ysum + sb * 8 * GG, ys16 + sb * 16 * GG, ag);
                kq_sb<TG>(A.Wu + off + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ysum + sb * 8 * GG, ys16 + sb * 16 * GG, au);
            }
        }
        rg[wave][lane] = ag; ru[wave][lane] = au;
        __syncthreads();
        if (wave == 0) {
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
            q8_1_store_f((g / (1.0f + expf(-g))) * u, (block_q8_1 *) (lh + nr * 18), lane);
        }
        if (tid == 0) { lz[nr] = z; lr[nr] = rl; }
        ++nr;
        __syncthreads();
    };
    // ---- router logits (k_ffn's): a wave a row, blocks 0 .. RB0 - 1; then their y. Blocks RB0..: the shared gate + up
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
    if (b >= RB0) { for (int j = b - RB0; j < nsh; j += G - RB0) gu(nz + j / nrg, j % nrg); }
    else { __syncthreads(); q4_yload(A.y, Q4_E / 32, yi, ysum, ys16); lt = 0; }
    RS_ST(1);
    gbar(A, gen);
    RS_ST(2);
    // ---- route: every block the columns it needs (two at a time, 256 threads a column)
    {
        unsigned need = b < C ? 1u << b : 0u;
        for (int i = b; i < nru; i += G) need |= 1u << (i / nrg / KX);
        for (int i = i0; i < ndn; i += G) need |= 1u << (i / ng);
        __shared__ unsigned long long rk[2][256], ck[2][32];
        __shared__ float rmx[8], rsm[8], sv[2][KX];
        __shared__ int si[2][KX];
        const int h = tid >> 8, e = tid & 255, w4 = wave & 3;
        while (need) {
            const int ta = __ffs(need) - 1; need &= need - 1;
            const int tb = need ? __ffs(need) - 1 : -1; if (need) need &= need - 1;
            const int t = h ? tb : ta;
            const float l = t >= 0 ? A.lg[t * NE + e] : 0.0f;
            float v = l;   // block_max<256> / block_sum<256> of the column's 4 waves, their order
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
            if (lane == 0) rmx[wave] = v;
            __syncthreads();
            float mx = rmx[h * 4];
            for (int i = 1; i < 4; ++i) mx = fmaxf(mx, rmx[h * 4 + i]);
            const float ex = expf(l - mx);
            float s = ex;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
            if (lane == 0) rsm[wave] = s;
            __syncthreads();
            float S = 0.0f;
            for (int i = 0; i < 4; ++i) S += rsm[h * 4 + i];
            const float p = ex * (1.0f / S);
            // p >= 0: its bits order as the values; the low byte 255 - e puts the lower index first among equal values
            const unsigned long long key = (unsigned long long) __float_as_uint(p) << 8 | (unsigned) (255 - e);
            rk[h][e] = key;
            __syncthreads();
            int rn = 0;
            const unsigned long long * q = rk[h] + w4 * 64;
#pragma unroll 16
            for (int f = 0; f < 64; ++f) rn += q[f] > key;
            if (rn < KX) ck[h][w4 * KX + rn] = key;
            __syncthreads();
            if (w4 == 0 && lane < 4 * KX) {
                const unsigned long long kc = ck[h][lane];
                int g = 0;
#pragma unroll
                for (int f = 0; f < 4 * KX; ++f) g += ck[h][f] > kc;
                if (g < KX) { sv[h][g] = __uint_as_float((unsigned) (kc >> 8)); si[h][g] = 255 - (int) (kc & 255); }
            }
            __syncthreads();
            if (w4 == 0 && lane < KX && t >= 0) {
                float s8 = 0.0f;
                for (int j = 0; j < KX; ++j) s8 += sv[h][j];
                const int id = si[h][lane];
                const float wt = sv[h][lane] / fmaxf(s8, 6.103515625e-5f) * A.scale;
                sid[t * KX + lane] = id; swt[t * KX + lane] = wt;
                if (t == b) { A.ids[t * KX + lane] = id; A.wts[t * KX + lane] = wt; }
            }
        }
        __syncthreads();
    }
    RS_ST(3);
    RS_ST(4);
    // ---- gate + up: the routed items, block b: b, b + G, ..
    for (int i = b; i < nru; i += G) gu(i / nrg, i % nrg);
    // a block with no routed item loads its first down item's words now: routed expert `wave` into registers, the shared
    // expert's superblock `wave` into LDS
    constexpr bool KD = TD != GGML_TYPE_Q8_0;
    constexpr int DW = Q4K<TD>::W, DG = Q4K<TD>::G, DS = FF / (256 * DG);
    const bool pf = KD && b >= nru && i0 < ndn;
    uint32_t pw[DS][DW];
    __shared__ uint32_t sdw[FF / 64 * 17 * 64];
    if constexpr (KD) if (pf) {
        const int t = i0 / ng, r = g0 + i0 % ng;
        {
            uint32_t sw[17];
            q8v4_load(A.Sd + (size_t) r * A.sdr + (size_t) wave * 17 * 256, lane, sw);
#pragma unroll
            for (int k = 0; k < 17; ++k) sdw[(wave * 17 + k) * 64 + lane] = sw[k];
        }
        __syncthreads();   // sw is dead before pw is loaded (these blocks wait for bar3 anyway)
        const uint8_t * base = A.Wd + (size_t) sid[t * KX + wave] * A.dm + (size_t) r * A.dr;
#pragma unroll
        for (int sb = 0; sb < DS; ++sb) v4_words<DW>(base + (size_t) sb * DW * 256, lane, pw[sb]);
    }
    {
        auto put = [&](int rr) {   // the items' q8_1 blocks to VRAM; rr: the first row group (mine, then the other card's)
            for (int k = tid; k < nr * 18; k += BT) {
                const int s = k / 18, z = lz[s], r = rr + lr[s];
                int * d = (int *) (z >= nz ? A.shq + (size_t) (z - nz) * (FF / 32) : A.hq + (size_t) z * (FF / 32)) + r * 18;
                d[k % 18] = lh[k];
            }
        };
        RS_ST(5);
        put(r0);
        if (A.two) { if (nr) { xswap(A, lh, nr * 18, 256, seq); put(nrg - r0); } ++seq; }
    }
    RS_ST(6);
    gbar(A, gen + 1);
    RS_ST(7);
    // ---- down: items (column, row group) on blocks G - 1, G - 2, .., a wave an expert + the shared one (k_q4_down's body)
    {
        constexpr int NB = FF / 32;
        __shared__ int dyi[KX * NB * 9], dysum[KX * NB], dys16[KX * NB * 2];
        __shared__ float dn[8][64];
        __shared__ float lo[MR * 64];
        const int k = wave;
        int dr = 0, dlt = -1;
        auto yload = [&](int t) {
            if (t == dlt) return;
            __syncthreads();
            const int * s0 = (const int *) (A.hq + (size_t) t * KX * NB);
            for (int q = tid; q < KX * NB * 9; q += BT) dyi[q] = s0[q];
            __syncthreads();
            for (int q = tid; q < KX * NB; q += BT) {
                int l0 = 0, h0 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) { l0 = __builtin_amdgcn_sdot4(0x01010101, dyi[q * 9 + 1 + j], l0, false); h0 = __builtin_amdgcn_sdot4(0x01010101, dyi[q * 9 + 5 + j], h0, false); }
                dysum[q] = l0 + h0; dys16[2 * q] = l0; dys16[2 * q + 1] = h0;
            }
            __syncthreads();
            dlt = t;
        };
        auto fin = [&](int t, float a) {   // the weighted sum of the 8 experts in k_ffn's order
            dn[k][lane] = a;
            __syncthreads();
            if (k == 0) {
                float s = 0.0f;
                for (int j = 0; j < KX; ++j) s += swt[t * KX + j] * dn[j][lane];
                lo[dr * 64 + lane] = s;
            }
            __syncthreads();
        };
        int i = i0;
        if constexpr (KD) if (pf) {
            const int t = i / ng;
            yload(t);
            float a = 0.0f;
            const int * yb = dyi + k * NB * 9;
#pragma unroll
            for (int sb = 0; sb < DS; ++sb)
                kq_sbw<TD, DW>(pw[sb], yb + sb * 8 * DG * 9, dysum + k * NB + sb * 8 * DG, dys16 + 2 * k * NB + sb * 16 * DG, a);
            fin(t, a);
            ++dr; i += G;
        }
        for (; i < ndn; i += G, ++dr) {
            const int t = i / ng, r = g0 + i % ng;
            yload(t);
            float a = 0.0f;
            const int * yb = dyi + k * NB * 9;
            if (TD == GGML_TYPE_Q8_0) {
                const uint8_t * base = A.Wd + (size_t) sid[t * KX + k] * A.dm + (size_t) r * A.dr;
#pragma unroll
                for (int sb = 0; sb < FF / 64; sb += 2) {
                    uint32_t wv[17], wx[17];
                    q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
            } else if constexpr (KD) {
                const uint8_t * base = A.Wd + (size_t) sid[t * KX + k] * A.dm + (size_t) r * A.dr;
#pragma unroll
                for (int sb = 0; sb < DS; ++sb)
                    kq_sb<TD>(base + (size_t) sb * DW * 256, lane, yb + sb * 8 * DG * 9, dysum + k * NB + sb * 8 * DG, dys16 + 2 * k * NB + sb * 16 * DG, a);
            }
            fin(t, a);
        }
        // the shared expert: item j of this block in wave j % 8 (the first from LDS when loaded early)
        for (int j = wave; j < dr; j += 8) {
            const int ii = i0 + j * G, t = ii / ng, r = g0 + ii % ng;
            const int * yb = (const int *) (A.shq + (size_t) t * NB);
            float a = 0.0f;
            if (pf && j == 0) {
#pragma unroll
                for (int sb = 0; sb < FF / 64; ++sb) {
                    uint32_t wv[17];
#pragma unroll
                    for (int q = 0; q < 17; ++q) wv[q] = sdw[(sb * 17 + q) * 64 + lane];
                    q8v4_dot(wv, yb + sb * 2 * 9, a);
                }
            } else {
                const uint8_t * base = A.Sd + (size_t) r * A.sdr;
#pragma unroll
                for (int sb = 0; sb < FF / 64; sb += 2) {
                    uint32_t wv[17], wx[17];
                    q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
            }
            lo[j * 64 + lane] += a * A.sg[t];
        }
        __syncthreads();
        RS_ST(8);
        auto put = [&](int gg) { for (int q = tid; q < dr * 64; q += BT) { const int ii = i0 + (q / 64) * G; A.out[(size_t) (ii / ng) * Q4_E + (gg + ii % ng) * 64 + q % 64] = lo[q]; } };
        put(g0);
        if (A.two) { if (dr) { xswap(A, (int *) lo, dr * 64, 1024, seq); put(ng - g0); } ++seq; }
    }
    RS_ST(9);
}
