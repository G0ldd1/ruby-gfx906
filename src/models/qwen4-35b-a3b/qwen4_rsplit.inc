// Two-card row split (G9_RSPLIT=a,b), included by qwen35.hip after tsplit.inc (inside namespace g9).
//
// Two ranks as in tsplit.inc, but every matrix is cut by its OUTPUT rows and the halves are exchanged whole: each number is
// computed by one card with the one-card arithmetic, so the result is the one-card result bit for bit. Cut so far: the
// trunk's routed experts (most of the weights); everything else is mirrored.
//
// k_ffn is a layer's router, routed + shared experts and their sum in one launch (the arithmetic of k_q4_router, k_q4_gu
// and k_q4_down), with both exchanges inside: 60 blocks of 8 waves that pass grid barriers together, so all must be
// resident at once (one block a CU; a block that cannot start would keep the others waiting: every wait has a deadline).

namespace rs {
constexpr int BT = 512, NE = 256, KX = 8, FF = 512, FS = TS_FS;
enum { RS_TAG = 2 };
struct FfnArgs {
    const float * Wr, * ws; const uint8_t * Wg, * Wu, * Wd, * Sg, * Su, * Sd;
    size_t gm, gr, dm, dr, sgr, sdr;        // matrix and row-group bytes: gate / up, down, shared gate, shared down
    const float * x; const block_q8_1 * y; float * lg; int * ids; float * wts, * sg; block_q8_1 * hq, * shq; float * out;
    unsigned * bar; int card, two;          // two: rows split over 2 cards; bit 1 (RS_TAG): xswap's data carries the exchange number
    int * mine; const int * other; int * fm; const int * fo; int * err; unsigned long long lim; float scale;
    unsigned long long * st;                // G9_RS_STAMP: block 0's clock at each phase end (host memory), else null
};
// G9_RS_STAMP=1: block 0 of k_ffn writes wall_clock64() at the end of each phase; printed at exit, by card and columns
#define RS_ST(i) do { if (A.st && tid == 0) { if (b == 0) A.st[i] = wall_clock64(); if (i == 0 || i == 9) A.st[16 + 2 * b + (i == 9)] = wall_clock64(); } } while (0)
__device__ __forceinline__ void gbar(const FfnArgs & A, unsigned gen) {
    unsigned * c = A.bar;
    __threadfence(); __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(c, 1u);
        const unsigned long long t0 = wall_clock64();   // a block that never starts (grid not resident at once) must not hang the card
        while ((int) (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - gen * gridDim.x) < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}
// this block's n ints at src (LDS) to the other card's block with the same index, and its ints back into src
// RS_TAG (G9_RS_TAG, a bit of A.two, so the kernels' arguments stay as they were): three ints and seq in one 16-byte store, so the data is its own flag: the reader takes a group once its fourth int
// is seq. One trip over the bus an exchange, not two (the flag, then the data). A group left from an earlier exchange has an
// older number, so nothing is cleared. The slots are 1024 ints a block in both phases: 12 items of 64 values are 256 groups.
typedef int xs_i4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void xswap(const FfnArgs & A, int * src, int n, int cap, int seq) {
    if (A.two & RS_TAG) {
        const int base = (seq & 1) * (1 << 17) + blockIdx.x * 1024, g = threadIdx.x, ng = (n + 2) / 3;
        if (g < ng) {   // n <= 768: a group a thread
            xs_i4 v = {src[3 * g], 3 * g + 1 < n ? src[3 * g + 1] : 0, 3 * g + 2 < n ? src[3 * g + 2] : 0, seq};
            *(volatile xs_i4 *) (A.mine + base + 4 * g) = v;
        }
        __syncthreads();   // src is read
        if (g < ng) {
            const volatile xs_i4 * p = (const volatile xs_i4 *) (A.other + base + 4 * g);
            const unsigned long long t0 = wall_clock64();
            xs_i4 v = *p;
            while (v.w != seq) {
                if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
                v = *p;
            }
            src[3 * g] = v.x;
            if (3 * g + 1 < n) src[3 * g + 1] = v.y;
            if (3 * g + 2 < n) src[3 * g + 2] = v.z;
        }
        __syncthreads();
        return;
    }
    const int b = blockIdx.x, o = (seq & 1) * (1 << 17) + b * cap;
    for (int i = threadIdx.x; i < n; i += BT) A.mine[o + i] = src[i];
    __threadfence_system(); __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(A.fm + (b * 2 + (seq & 1)) * FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const unsigned long long t0 = wall_clock64();
        while (__hip_atomic_load(A.fo + (b * 2 + (seq & 1)) * FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
        }
    }
    __syncthreads(); __threadfence_system();
    for (int i = threadIdx.x; i < n; i += BT) src[i] = A.other[o + i];
    __syncthreads();
}
constexpr int MR = 12;   // most rounds (items a block) of a phase
static_assert(MR * 64 <= 768 && (MR * 64 + 2) / 3 <= BT, "xswap: the tagged form");
template <ggml_type TG, ggml_type TD>
__global__ void __launch_bounds__(BT) k_ffn(FfnArgs A, int C, unsigned gen, int seq) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, G = gridDim.x, b = blockIdx.x;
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
                if (TG == GGML_TYPE_Q8_0 || shx) {
                    const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : A.Wg + (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
                    const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : A.Wu + (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
#pragma unroll
                    for (int q = 0; q < Q4_E / 512; ++q) {
                        const int sb = wave + 8 * q;
                        uint32_t wv[17], wx[17];
                        q8v4_load(wg + (size_t) sb * 17 * 256, lane, wv); q8v4_load(wu + (size_t) sb * 17 * 256, lane, wx);
                        q8v4_dot(wv, yi + sb * 2 * 9, ag); q8v4_dot(wx, yi + sb * 2 * 9, au);
                    }
                } else if constexpr (TG != GGML_TYPE_Q8_0) {
                    constexpr int W = Q4K<TG>::W, GG = Q4K<TG>::G;
                    const size_t off = (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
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
            if (TD == GGML_TYPE_Q8_0) {
                const uint8_t * base = A.Wd + (size_t) A.ids[t * KX + k] * A.dm + (size_t) r * A.dr;
#pragma unroll
                for (int sb = 0; sb < FF / 64; sb += 2) {
                    uint32_t wv[17], wx[17];
                    q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
            } else if constexpr (TD != GGML_TYPE_Q8_0) {
                constexpr int W = Q4K<TD>::W, GG = Q4K<TD>::G;
                const uint8_t * base = A.Wd + (size_t) A.ids[t * KX + k] * A.dm + (size_t) r * A.dr;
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
#pragma unroll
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

// ---- G9_RS_FFN2=1: k_ffn2 = k_ffn's arithmetic bit for bit, as wave tasks with no grid barrier. Each wave of k_ffn's
// block items (a row group's superblock of gate + up; an expert of a down row group) is its own task, spread over all 480
// waves; the last task of an item (a counter) sums the partials in k_ffn's order. The router rows are counted; every block
// routes the columns itself (a wave a column, block_max / block_sum's order). The other card's halves come through host
// memory with a flag per item, read where needed: the down tasks wait only for the gate + up items of their row.
constexpr int NW = 60 * 8, C2 = 8;                       // waves of the grid; most columns
constexpr int XG = 65536, XD = XG + 8192, XFG = XG + 20480, XFD = XG + 25088;   // in a parity half of rb: past k_ffn's xswap
constexpr size_t SPG = 0, SPD = 1179648, SCG = 1474560, SCD = 1475712, SFG = 1476224, SFR = 1477376, SRC = 1478528, SCR = 1478592;
struct Ffn2 { float * pgu, * pdn; unsigned * cgu, * cdn, * fgu, * frg; unsigned long long * rc, * ev; unsigned long long rtarget; };
// G9_RS_STAMP=1: the latest wall clock of each event of a launch (VRAM, atomicMax), folded at exit
#define EV2(i) do { if (S.ev && lane == 0) atomicMax(S.ev + (i), (unsigned long long) wall_clock64()); } while (0)
__device__ __forceinline__ void wsync() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront"); __builtin_amdgcn_wave_barrier(); }
template <ggml_type TG, ggml_type TD>
__global__ void __launch_bounds__(BT) k_ffn2(FfnArgs A, Ffn2 S, int C, int seq) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, b = blockIdx.x, gw = wave * 60 + b;
    __shared__ int yi[C2][Q4_E / 32 * 9], ysum[C2][Q4_E / 32], ys16[C2][Q4_E / 16];
    __shared__ int sid[C2 * KX]; __shared__ float swt[C2 * KX];
    __shared__ int wy[8][16 * 9 + 16 + 32];
    const int o = ((seq >> 1) & 1) * (1 << 17);
    int * mine = A.mine + o; const int * other = A.other + o;
    if (S.ev && b == 0 && tid == 0) S.ev[0] = wall_clock64();
    // ---- router logits: a wave a row (k_ffn's arithmetic), counted
    for (int n = gw; n < NE + 1; n += NW) {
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
            for (int o2 = 32; o2 > 0; o2 >>= 1) a += __shfl_xor(a, o2, 64);
            if (lane == 0) { if (n < NE) A.lg[t * NE + n] = a; else A.sg[t] = 1.0f / (1.0f + expf(-a)); }
        }
        __threadfence();
        if (lane == 0) atomicAdd(S.rc, 1ull);
    }
    for (int t = 0; t < C; ++t) q4_yload(A.y + (size_t) t * (Q4_E / 32), Q4_E / 32, yi[t], ysum[t], ys16[t]);
    if (tid == 0) {
        const unsigned long long t0 = wall_clock64();
        while ((long long) (__hip_atomic_load(S.rc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - S.rtarget) < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    // ---- route: wave t picks column t's experts (k_q4_router's selection; block_max<256> / block_sum<256>'s order)
    if (wave < C) {
        const int t = wave;
        float kv[4], mx;
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = A.lg[t * NE + 64 * j + lane];
        {
            float m4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { float v = kv[j];
#pragma unroll
                for (int o2 = 32; o2 > 0; o2 >>= 1) v = fmaxf(v, __shfl_xor(v, o2, 64));
                m4[j] = v; }
            mx = m4[0];
#pragma unroll
            for (int j = 1; j < 4; ++j) mx = fmaxf(mx, m4[j]);
        }
        float ex[4], tot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) ex[j] = expf(kv[j] - mx);
        {
            float s4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { float v = ex[j];
#pragma unroll
                for (int o2 = 32; o2 > 0; o2 >>= 1) v += __shfl_xor(v, o2, 64);
                s4[j] = v; }
            tot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) tot += s4[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = ex[j] * (1.0f / tot);
        const int e = lane;
        int myid = 0; float myw = 0.0f, s = 0.0f;
        for (int k = 0; k < KX; ++k) {
            float bv = kv[0]; int bj = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
            float m = bv;
#pragma unroll
            for (int o2 = 32; o2 > 0; o2 >>= 1) m = fmaxf(m, __shfl_xor(m, o2, 64));
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned long long msk = __ballot(bv == m && bj == j);
                if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
            }
            if (e == k) { myid = bi; myw = m; }
            s += m;
        }
        if (e < KX) {
            const float wt = myw / fmaxf(s, 6.103515625e-5f) * A.scale;
            sid[t * KX + e] = myid; swt[t * KX + e] = wt;
            if (b == 0) { A.ids[t * KX + e] = myid; A.wts[t * KX + e] = wt; }
        }
    }
    __syncthreads();
    EV2(1);
    // ---- gate + up: task (item, wave w of k_ffn's item); the item's last task: SwiGLU -> q8_1 -> hq / shq and the other card
    const int nrg = FF / 128, r0 = A.card * nrg, nz = C * KX, nit = (nz + C) * nrg;
    int * ly = wy[wave];
    for (int i = gw; i < nit * 8; i += NW) {
        const int it = i / 8, w = i % 8, z = it / nrg, r = r0 + it % nrg;
        const bool shx = z >= nz;
        const int t = shx ? z - nz : z / KX;
        float ag = 0.0f, au = 0.0f;
        if (TG == GGML_TYPE_Q8_0 || shx) {
            const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : A.Wg + (size_t) sid[z] * A.gm + (size_t) r * A.gr;
            const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : A.Wu + (size_t) sid[z] * A.gm + (size_t) r * A.gr;
#pragma unroll
            for (int q = 0; q < Q4_E / 512; ++q) {
                const int sb = w + 8 * q;
                uint32_t wv[17], wx[17];
                q8v4_load(wg + (size_t) sb * 17 * 256, lane, wv); q8v4_load(wu + (size_t) sb * 17 * 256, lane, wx);
                q8v4_dot(wv, yi[t] + sb * 2 * 9, ag); q8v4_dot(wx, yi[t] + sb * 2 * 9, au);
            }
        } else if constexpr (TG != GGML_TYPE_Q8_0) {
            constexpr int W = Q4K<TG>::W, GG = Q4K<TG>::G;
            const size_t off = (size_t) sid[z] * A.gm + (size_t) r * A.gr;
            for (int sb = w; sb < Q4_E / (256 * GG); sb += 8) {
                kq_sb<TG>(A.Wg + off + (size_t) sb * W * 256, lane, yi[t] + sb * 8 * GG * 9, ysum[t] + sb * 8 * GG, ys16[t] + sb * 16 * GG, ag);
                kq_sb<TG>(A.Wu + off + (size_t) sb * W * 256, lane, yi[t] + sb * 8 * GG * 9, ysum[t] + sb * 8 * GG, ys16[t] + sb * 16 * GG, au);
            }
        }
        float * pp = S.pgu + (size_t) it * 1024;
        pp[w * 64 + lane] = ag; pp[512 + w * 64 + lane] = au;
        __threadfence();
        unsigned old = 0;
        if (lane == 0) old = atomicAdd(S.cgu + it, 1u);
        old = __shfl(old, 0, 64);
        if (old == 7) {
            if (lane == 0) S.cgu[it] = 0;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            const float * vp = pp;
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) { g += vp[k * 64 + lane]; u += vp[512 + k * 64 + lane]; }
            q8_1_store_f((g / (1.0f + expf(-g))) * u, (block_q8_1 *) ly, lane);
            wsync();
            int * d = (int *) (shx ? A.shq + (size_t) (z - nz) * (FF / 32) : A.hq + (size_t) z * (FF / 32)) + r * 18;
            if (lane < 18) { const int v = ly[lane]; d[lane] = v; mine[XG + it * 18 + lane] = v; }
            wsync();
            __threadfence_system();
            if (lane == 0) {
                __hip_atomic_store(S.fgu + it, (unsigned) seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(mine + XFG + it * TS_FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            EV2(2);
        }
    }
    // ---- the copier (the grid's last wave): the other card's gate + up items into hq / shq as they come, a VRAM flag each,
    // so the down tasks poll VRAM only (one wave reads host memory instead of every down task)
    if (gw == NW - 1) {
        const unsigned long long t0 = wall_clock64();
        for (int b0 = 0; b0 < nit; b0 += 64) {
            const int it = b0 + lane;
            bool done = it >= nit;
            while (true) {
                if (!done && __hip_atomic_load(other + XFG + it * TS_FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq >= 0) {
                    const int z = it / nrg, rr = it % nrg;
                    int * d = (int *) (z >= nz ? A.shq + (size_t) (z - nz) * (FF / 32) : A.hq + (size_t) z * (FF / 32)) + ((A.card ^ 1) * nrg + rr) * 18;
#pragma unroll
                    for (int j = 0; j < 18; ++j) d[j] = other[XG + it * 18 + j];
                    __threadfence();
                    __hip_atomic_store(S.frg + it, (unsigned) seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    done = true;
                }
                if (__all(done)) break;
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > A.lim) { if (lane == 0) atomicAdd(A.err, 1); break; }
            }
        }
        EV2(3);
    }
    // ---- down: task (row group item, expert k of 8 or the shared one); the item's last task: the weighted sum -> out + the other card
    constexpr int NB = FF / 32;
    const int ng = Q4_E / 128, g0 = A.card * ng, nd = C * ng;
    int * ys = ly + 144, * y16 = ys + 16;
    for (int i = gw; i < nd * 9; i += NW) {
        const int di = i / 9, k = i % 9, t = di / ng, r = g0 + di % ng;
        const int z = k < KX ? t * KX + k : nz + t;
        {   // this card's and the other card's gate + up items of row z
            const unsigned long long t0 = wall_clock64();
            while (true) {
                int f = seq;
                if (lane < nrg) f = (int) __hip_atomic_load(S.fgu + z * nrg + lane, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                else if (lane < 2 * nrg) f = (int) __hip_atomic_load(S.frg + z * nrg + lane - nrg, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (__all(f - seq >= 0)) break;
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > A.lim) { if (lane == 0) atomicAdd(A.err, 1); break; }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int * loc = (const int *) (k < KX ? A.hq + (size_t) z * NB : A.shq + (size_t) t * NB);
        for (int q = lane; q < NB * 9; q += 64) {
            ly[q] = loc[q];
        }
        wsync();
        if (lane < NB) {
            int l0 = 0, h0 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) { l0 = __builtin_amdgcn_sdot4(0x01010101, ly[lane * 9 + 1 + j], l0, false); h0 = __builtin_amdgcn_sdot4(0x01010101, ly[lane * 9 + 5 + j], h0, false); }
            ys[lane] = l0 + h0; y16[2 * lane] = l0; y16[2 * lane + 1] = h0;
        }
        wsync();
        float a = 0.0f;
        if (k < KX) {
            const uint8_t * base = A.Wd + (size_t) sid[t * KX + k] * A.dm + (size_t) r * A.dr;
            if (TD == GGML_TYPE_Q8_0) {
#pragma unroll
                for (int sb = 0; sb < FF / 64; sb += 2) {
                    uint32_t wv[17], wx[17];
                    q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                    q8v4_dot(wv, ly + sb * 2 * 9, a); q8v4_dot(wx, ly + (sb + 1) * 2 * 9, a);
                }
            } else if constexpr (TD != GGML_TYPE_Q8_0) {
                constexpr int W = Q4K<TD>::W, GG = Q4K<TD>::G;
#pragma unroll
                for (int sb = 0; sb < FF / (256 * GG); ++sb)
                    kq_sb<TD>(base + (size_t) sb * W * 256, lane, ly + sb * 8 * GG * 9, ys + sb * 8 * GG, y16 + sb * 16 * GG, a);
            }
        } else {
            const uint8_t * base = A.Sd + (size_t) r * A.sdr;
#pragma unroll
            for (int sb = 0; sb < FF / 64; sb += 2) {
                uint32_t wv[17], wx[17];
                q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                q8v4_dot(wv, ly + sb * 2 * 9, a); q8v4_dot(wx, ly + (sb + 1) * 2 * 9, a);
            }
        }
        wsync();   // ly is read above; the next task overwrites it
        float * pp = S.pdn + (size_t) di * 576;
        pp[k * 64 + lane] = a;
        __threadfence();
        unsigned old = 0;
        if (lane == 0) old = atomicAdd(S.cdn + di, 1u);
        old = __shfl(old, 0, 64);
        if (old == 8) {
            if (lane == 0) S.cdn[di] = 0;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            const float * vp = pp;
            float s = 0.0f;
            for (int j = 0; j < KX; ++j) s += swt[t * KX + j] * vp[j * 64 + lane];
            float v = s;
            v += vp[8 * 64 + lane] * A.sg[t];
            A.out[(size_t) t * Q4_E + r * 64 + lane] = v;
            mine[XD + di * 64 + lane] = __float_as_int(v);
            __threadfence_system();
            if (lane == 0) __hip_atomic_store(mine + XFD + di * TS_FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            EV2(4);
        }
    }
    // ---- the other card's row groups of out
    for (int i = gw; i < nd; i += NW) {
        const int t = i / ng, rr = i % ng;
        const unsigned long long t0 = wall_clock64();
        while (true) {
            const int f = lane == 0 ? __hip_atomic_load(other + XFD + i * TS_FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) : seq;
            if (__all(f - seq >= 0)) break;
            __builtin_amdgcn_s_sleep(4);
            if (wall_clock64() - t0 > A.lim) { if (lane == 0) atomicAdd(A.err, 1); break; }
        }
        __threadfence_system();
        A.out[(size_t) t * Q4_E + ((A.card ^ 1) * ng + rr) * 64 + lane] = __int_as_float(other[XD + i * 64 + lane]);
        EV2(5);
    }
    EV2(6);
}
struct Ev2 {   // k_ffn2's events, the first NL launches of a rank
    static constexpr int NL = 8192;
    unsigned long long * d = nullptr; int n = 0, card = 0; double us = 0.04; std::vector<int> nts;
    ~Ev2() {
        if (!d) return;
        (void) hipDeviceSynchronize();
        std::vector<unsigned long long> h((size_t) n * 8);
        if (hipMemcpy(h.data(), d, h.size() * 8, hipMemcpyDeviceToHost) != hipSuccess) return;
        struct A7 { double v[7] = {}; };
        std::map<int, std::pair<long, A7>> m;
        for (int i = 0; i < n; ++i) {
            const unsigned long long * x = &h[(size_t) i * 8];
            if (!x[0] || !x[6]) continue;
            auto & e = m[nts[i]]; ++e.first;
            for (int k = 1; k < 7; ++k) e.second.v[k] += x[k] ? (double) ((long long) (x[k] - x[0])) * us : 0.0;
        }
        for (auto & kv : m) {
            const double c = kv.second.first; const double * v = kv.second.second.v;
            fprintf(stderr, "rs ffn2 events: card %d, %d columns, %ld launches, us after block 0 starts: route %.1f, my gate+up %.1f, other's gate+up in %.1f, my down %.1f, other's down in %.1f, end %.1f\n",
                    card, kv.first, kv.second.first, v[1] / c, v[2] / c, v[3] / c, v[4] / c, v[5] / c, v[6] / c);
        }
    }
};

// the stamps: a slot of 16 a launch (10 phase ends + columns), summed by (card, columns) at exit
struct Stamps {
    static constexpr int NS = 1 << 12, SW = 144;   // slot: 10 block-0 phase ends, [15] columns, [16 + 2 b] block b start / end
    unsigned long long * h = nullptr; unsigned long long * d = nullptr; unsigned n = 0; int card = 0; double us = 0.01;
    struct D10 { double v[14] = {}; };
    std::map<int, std::pair<long, D10>> sum;
    void fold() {
        for (unsigned i = 0; i < std::min(n, (unsigned) NS); ++i) {
            unsigned long long * x = h + (size_t) i * SW;
            if (!x[9] || x[9] < x[0]) continue;
            unsigned long long s0 = ~0ull, s1 = 0, e0 = ~0ull, e1 = 0; bool ok = true;
            for (int b = 0; b < 60; ++b) { const unsigned long long a = x[16 + 2 * b], e = x[17 + 2 * b]; if (!a || e < a) { ok = false; break; } s0 = std::min(s0, a); s1 = std::max(s1, a); e0 = std::min(e0, e); e1 = std::max(e1, e); }
            if (!ok) continue;
            auto & s = sum[(int) x[15]]; ++s.first;
            for (int k = 1; k < 10; ++k) s.second.v[k] += (double) (x[k] - x[k - 1]) * us;
            s.second.v[10] += (double) (s1 - s0) * us; s.second.v[11] += (double) (e1 - e0) * us; s.second.v[12] += (double) (e1 - s0) * us;
            s.second.v[13] += (double) (x[0] - s0) * us;
        }
        n = 0;
    }
    ~Stamps() {
        if (!h) return;
        (void) hipDeviceSynchronize(); fold();
        static const char * nm[10] = {"", "router", "bar1", "route", "bar2", "gate+up", "xchg1", "bar3", "down", "xchg2"};
        for (auto & kv : sum) {
            std::string l; double all = 0;
            for (int k = 1; k < 10; ++k) { const double v = kv.second.second.v[k] / kv.second.first; all += v; char c[48]; snprintf(c, 48, " %s %.1f", nm[k], v); l += c; }
            const double n = kv.second.first; const double * v = kv.second.second.v;
            fprintf(stderr, "rs stamps: card %d, %d columns, %ld launches, us a launch (block 0) %.1f:%s | all blocks: start spread %.1f, end spread %.1f, first start to last end %.1f, block 0 starts %.1f after first\n",
                    card, kv.first, kv.second.first, all, l.c_str(), v[10] / n, v[11] / n, v[12] / n, v[13] / n);
        }
        (void) hipHostFree(h);
    }
};
#include "rs_ffn3.inc"   // G9_RS_FFN3: k_ffn3
#include "rs_ffn5.inc"   // G9_RS_FFN5: k_ffn5
} // namespace rs

// tsplit.inc: Qwen4's routed experts, the shape k_ffn (q4_moe_rs) runs (Flash-Next: 512 / 10 / 640 / 2560, not)
static bool rs_q4_shape(const QwenConfig & c) {
    return c.n_expert == rs::NE && c.n_expert_used == rs::KX && c.expert_ff == rs::FF && c.n_embd == Q4_E;
}

// src [n][w ints, ss apart] is this rank's half of the rows of dst (ds apart): rank r's half starts at int r w. Both halves -> dst
__global__ void __launch_bounds__(256) k_rs_join(const int * __restrict__ src, int64_t ss, int * __restrict__ dst, int64_t ds, int w, int n, int rank,
        int * __restrict__ mine, const int * __restrict__ other, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int g0 = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n4 = n * w / 4, w4 = w / 4;
    const bool put = src != dst + rank * w;
    for (int i = g0; i < n4; i += gn) {
        const int r = i / w4, c = (i % w4) * 4;
        const int4 v = *(const int4 *) (src + r * ss + c);
        ((int4 *) mine)[i] = v;
        if (put) *(int4 *) (dst + r * ds + rank * w + c) = v;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = g0; i < n4; i += gn) *(int4 *) (dst + (i / w4) * ds + (rank ^ 1) * w + (i % w4) * 4) = ((const int4 *) other)[i];
}

// rows src [n][w ints, ss apart] -> dst (ds apart)
__global__ void __launch_bounds__(256) k_rs_copy(const int * __restrict__ src, int64_t ss, int * __restrict__ dst, int64_t ds, int w, int n) {
    const int w4 = w / 4;
    const int64_t n4 = (int64_t) n * w4;
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n4; i += (int64_t) gridDim.x * 256)
        *(int4 *) (dst + (i / w4) * ds + (i % w4) * 4) = *(const int4 *) (src + (i / w4) * ss + (i % w4) * 4);
}

// k_rs_join / k_rs_copy with int loads: a width or stride not a multiple of 4 ints (Flash-Next's MoE half rows: 320 q8_1
// values = 90 ints). Same flags and sequence numbers; the int4 kernels above keep every other width
__global__ void __launch_bounds__(256) k_rs_join1(const int * __restrict__ src, int64_t ss, int * __restrict__ dst, int64_t ds, int w, int n, int rank,
        int * __restrict__ mine, const int * __restrict__ other, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int g0 = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n1 = n * w;
    const bool put = src != dst + rank * w;
    for (int i = g0; i < n1; i += gn) {
        const int r = i / w, c = i % w;
        const int v = src[r * ss + c];
        mine[i] = v;
        if (put) dst[r * ds + rank * w + c] = v;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = g0; i < n1; i += gn) dst[(i / w) * ds + (rank ^ 1) * w + i % w] = other[i];
}

__global__ void __launch_bounds__(256) k_rs_copy1(const int * __restrict__ src, int64_t ss, int * __restrict__ dst, int64_t ds, int w, int n) {
    const int64_t n1 = (int64_t) n * w;
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n1; i += (int64_t) gridDim.x * 256)
        dst[(i / w) * ds + i % w] = src[(i / w) * ss + i % w];
}

#include "rs_pf.inc"   // G9_RS_PF: the large exchanges out and in at once

// shares TsComm::sum's buffers, flags and sequence numbers. From G9_RS_DMA KiB (default 128; 0: never) the halves move with
// the copy engine: a kernel writes host memory at a third of the link's rate
// A width or stride not a multiple of 4 ints takes the int kernels (k_rs_join1 / k_rs_copy1; G9_RS_JOIN1=0: refused)
void TsComm::join(int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s) {
    const bool one = ((int64_t) w | ss | ds) % 4 != 0;
    if (one) {
        static const bool on1 = !getenv("G9_RS_JOIN1") || atoi(getenv("G9_RS_JOIN1")) != 0;
        if (!on1) throw std::runtime_error("row split: an exchange of " + std::to_string(w) + " ints a row (not a multiple of 4) and G9_RS_JOIN1=0");
    }
    if (!one && rs_pf_join(*this, r, src, ss, dst, ds, w, n, s)) return;
    const int step = (int) (TS_FLOATS / w);
    for (int o = 0; o < n; o += step) {
        const int m = std::min(step, n - o);
        const uint32_t q = ++seq[r];
        const int slot = q & 1, nb = std::max(1, std::min(TS_NB, (m * w + 2047) / 2048));
        int * fm = fl(r, r, slot), * fo = fl(r, r ^ 1, slot);
        static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
        const size_t by = (size_t) m * w * 4;
        if (dma && by >= dma) {
            const int * sp = (const int *) src + o * ss;
            int * dp = (int *) dst + o * ds, * out = (int *) stg[r], * in = out + TS_FLOATS;
            const unsigned gb = (unsigned) std::min<size_t>(240, (by / 16 + 255) / 256);
            if (one) {   // the same steps with the int kernels (the n = 0 join only posts and waits for the flags)
                if (ss != w) { k_rs_copy1<<<gb, 256, 0, s>>>(sp, ss, out, w, w, m); } else out = (int *) sp;
                G9_CK(hipMemcpyAsync(buf[r] + slot * TS_FLOATS, out, by, hipMemcpyDeviceToHost, s));
                k_rs_join1<<<1, 256, 0, s>>>(sp, ss, dp, ds, w, 0, r, (int *) dbuf[r][r], (const int *) dbuf[r][r ^ 1], fm, fo, (int) q, derr[r], limit[r]);
                G9_CK(hipMemcpyAsync(in, buf[r ^ 1] + slot * TS_FLOATS, by, hipMemcpyHostToDevice, s));
                if (sp != dp + r * w) k_rs_copy1<<<gb, 256, 0, s>>>(out, w, dp + r * w, ds, w, m);
                k_rs_copy1<<<gb, 256, 0, s>>>(in, w, dp + (r ^ 1) * w, ds, w, m);
                continue;
            }
            if (ss != w) { k_rs_copy<<<gb, 256, 0, s>>>(sp, ss, out, w, w, m); } else out = (int *) sp;
            G9_CK(hipMemcpyAsync(buf[r] + slot * TS_FLOATS, out, by, hipMemcpyDeviceToHost, s));
            k_rs_join<<<1, 256, 0, s>>>(sp, ss, dp, ds, w, 0, r, (int *) dbuf[r][r], (const int *) dbuf[r][r ^ 1], fm, fo, (int) q, derr[r], limit[r]);
            G9_CK(hipMemcpyAsync(in, buf[r ^ 1] + slot * TS_FLOATS, by, hipMemcpyHostToDevice, s));
            if (sp != dp + r * w) k_rs_copy<<<gb, 256, 0, s>>>(out, w, dp + r * w, ds, w, m);
            k_rs_copy<<<gb, 256, 0, s>>>(in, w, dp + (r ^ 1) * w, ds, w, m);
            continue;
        }
        if (one)
            k_rs_join1<<<nb, 256, 0, s>>>((const int *) src + o * ss, ss, (int *) dst + o * ds, ds, w, m, r, (int *) dbuf[r][r] + slot * TS_FLOATS,
                                          (const int *) dbuf[r][r ^ 1] + slot * TS_FLOATS, fm, fo, (int) q, derr[r], limit[r]);
        else
        k_rs_join<<<nb, 256, 0, s>>>((const int *) src + o * ss, ss, (int *) dst + o * ds, ds, w, m, r, (int *) dbuf[r][r] + slot * TS_FLOATS,
                                     (const int *) dbuf[r][r ^ 1] + slot * TS_FLOATS, fm, fo, (int) q, derr[r], limit[r]);
    }
}

// layer il's FFN on xn_ (nt columns) -> t_, both cards; false: not applicable (nothing run)
bool Qwen35::q4_moe_rs(int il, int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
    if (K != rs::KX || F != rs::FF || E != Q4_E || c.n_expert != rs::NE || !ws || nt > 16) return false;
    auto ok = [](const DevMat & W, int64_t K_, int64_t N_, bool shared) {
        const ggml_type t = W.L.type;
        const int sb = t == GGML_TYPE_Q8_0 ? 64 : t == GGML_TYPE_Q6_K ? 512 : 256;
        return !W.L.row && (t == GGML_TYPE_Q8_0 || (!shared && (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K))) && W.L.K == K_ &&
               W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / sb && W.L.n_rg == N_ / 64 && (!shared || W.L.n_mat == 1);
    };
    if (!ok(Wg, E, F / 2, false) || !ok(Wu, E, F / 2, false) || !ok(Wd, F, E / 2, false) || !ok(Sg, E, F, true) || !ok(Su, E, F, true) || !ok(Sd, F, E, true) ||
        Wg.L.type != Wu.L.type || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes || Sg.L.rg_bytes != Su.L.rg_bytes) return false;
    const ggml_type tg = Wg.L.type, td = Wd.L.type;
    auto * kern = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K> : nullptr;
    if (!kern) return false;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    const int r = ts_rank_;
    TsComm & C = *comm_;
    if (!rs_bar_.p) { rs_bar_.alloc(256); G9_CK(hipMemsetAsync(rs_bar_.p, 0, 256, st_)); }
    rs::FfnArgs A{};
    A.Wr = Vv(L(il, "ffn_gate_inp.weight")); A.ws = ws;
    A.gm = Wg.L.mat_bytes; A.gr = Wg.L.rg_bytes; A.dm = Wd.L.mat_bytes; A.dr = Wd.L.rg_bytes; A.sgr = Sg.L.rg_bytes; A.sdr = Sd.L.rg_bytes;
    // the kernel counts row groups over the whole matrix; the routed experts hold this rank's half only
    A.Wg = Wg.d - (size_t) r * (F / 128) * A.gr; A.Wu = Wu.d - (size_t) r * (F / 128) * A.gr; A.Wd = Wd.d - (size_t) r * (E / 128) * A.dr;
    A.Sg = Sg.mat(0); A.Su = Su.mat(0); A.Sd = Sd.mat(0);
    A.x = x; A.y = (const block_q8_1 *) q8_.p; A.lg = mlog_.as<float>();
    A.ids = msel_.as<int>(); A.wts = (float *) (A.ids + (size_t) mnb_ * K); A.sg = A.wts + (size_t) mnb_ * K;
    A.hq = (block_q8_1 *) mhq_.p; A.shq = (block_q8_1 *) q8b_.p; A.out = t_.as<float>();
    A.bar = rs_bar_.as<unsigned>(); A.card = r; A.two = 1;
    A.mine = C.rb[r][r]; A.other = C.rb[r][r ^ 1]; A.fm = C.rf[r][r]; A.fo = C.rf[r][r ^ 1]; A.err = C.derr[r] + 1; A.lim = C.limit[r];
    A.scale = c.expert_weights_scale;
    static const bool tag = !getenv("G9_RS_TAG") || atoi(getenv("G9_RS_TAG"));   // both ranks run in this process: always the same form
    if (tag) A.two |= rs::RS_TAG;
    static const bool stamp = getenv("G9_RS_STAMP") && atoi(getenv("G9_RS_STAMP"));
    if (stamp) {
        static thread_local rs::Stamps S;   // one a rank: each rank runs on its own host thread
        if (!S.h) {
            G9_CK(hipHostMalloc((void **) &S.h, (size_t) rs::Stamps::NS * rs::Stamps::SW * 8, hipHostMallocMapped | hipHostMallocCoherent));
            memset(S.h, 0, (size_t) rs::Stamps::NS * rs::Stamps::SW * 8); G9_CK(hipHostGetDevicePointer((void **) &S.d, S.h, 0)); S.card = r;
            int khz = 0; G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, C.dev[r])); if (khz > 0) S.us = 1000.0 / khz;
            fprintf(stderr, "rs stamps: card %d wall clock %d kHz\n", r, khz);
        }
        if (S.n == rs::Stamps::NS) { G9_CK(hipStreamSynchronize(st_)); S.fold(); memset(S.h, 0, (size_t) rs::Stamps::NS * rs::Stamps::SW * 8); }
        S.h[(size_t) S.n * rs::Stamps::SW + 15] = (unsigned long long) nt;
        A.st = S.d + (size_t) S.n++ * rs::Stamps::SW;
    }
    static const bool ffn2 = getenv("G9_RS_FFN2") && atoi(getenv("G9_RS_FFN2"));
    if (ffn2 && nt <= rs::C2) {
        auto * kern2 = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn2<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                     : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffn2<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                     : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffn2<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                     : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffn2<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                     : rs::k_ffn2<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>;
        static thread_local unsigned char * scr = nullptr;   // a rank's: each rank runs on its own host thread
        static thread_local unsigned long long nl = 0;
        static const bool stamp2 = getenv("G9_RS_STAMP") && atoi(getenv("G9_RS_STAMP"));
        static thread_local rs::Ev2 E;
        unsigned long long * ev = nullptr;
        if (stamp2) {
            if (!E.d) {
                G9_CK(hipMalloc((void **) &E.d, (size_t) rs::Ev2::NL * 64)); G9_CK(hipMemsetAsync(E.d, 0, (size_t) rs::Ev2::NL * 64, st_)); E.card = r;
                int khz = 0; G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, C.dev[r])); if (khz > 0) E.us = 1000.0 / khz;
            }
            if (E.n < rs::Ev2::NL) { ev = E.d + (size_t) E.n++ * 8; E.nts.push_back(nt); }
        }
        if (!scr) { G9_CK(hipMalloc((void **) &scr, rs::SCR)); G9_CK(hipMemsetAsync(scr, 0, rs::SCR, st_)); }
        const rs::Ffn2 S{(float *) (scr + rs::SPG), (float *) (scr + rs::SPD), (unsigned *) (scr + rs::SCG), (unsigned *) (scr + rs::SCD),
                         (unsigned *) (scr + rs::SFG), (unsigned *) (scr + rs::SFR), (unsigned long long *) (scr + rs::SRC), ev, ++nl * (unsigned long long) (rs::NE + 1)};
        kern2<<<60, rs::BT, 0, st_>>>(A, S, nt, (int) (C.seq2[r] + 1));
        C.seq2[r] += 2;
        return true;
    }
    static const bool ffn3 = getenv("G9_RS_FFN3") && atoi(getenv("G9_RS_FFN3"));   // default off (round 1: slower than k_ffn); =1: k_ffn3
    if (ffn3) {
        auto * kern3 = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn3<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                     : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffn3<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                     : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffn3<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                     : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffn3<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                     : rs::k_ffn3<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>;
        kern3<<<60, rs::BT, 0, st_>>>(A, nt, rs_gen_ + 1, (int) (C.seq2[r] + 1));   // 60 > rs::RB0: blocks RB0.. run the shared gate + up
        rs_gen_ += 2; C.seq2[r] += 2;   // two grid barriers
        return true;
    }
    static const bool ffn5 = !getenv("G9_RS_FFN5") || atoi(getenv("G9_RS_FFN5"));   // default on; =0: k_ffn
    if (ffn5) kern = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn5<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                   : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffn5<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                   : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffn5<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                   : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffn5<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                   : rs::k_ffn5<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>;
    kern<<<60, rs::BT, 0, st_>>>(A, nt, rs_gen_ + 1, (int) (C.seq2[r] + 1));
    rs_gen_ += 3; C.seq2[r] += 2;
    return true;
}
