// fn-hc1 (G9_FN_HC1, default 1; 0: k_fn_hcnorm, k_fnhcv_down<NT>, k_fnhcv_up<NT>): the Flash-Next GSQ hc mixer in ONE launch.
// nt 2 .. 5 columns; every sum and its order as in the three launches, so the same bits. Blocks, in index order:
//   [0, 4 NT)  norm of (stream, column)     waits for nothing                  -> hxn, cnt[0]
//   60         down (row group, 1/12 of x)  waits for every norm block         -> partials, lo2, cnt[1 + row group]
//   0 or 1     inject rows                  waits for every norm block
//   40         up + mix of 64 elements      waits for the down row groups      -> xo, q
// Why a wait always ends. Not because all blocks are resident: at 2 waves a SIMD a compute unit holds one block of 8 waves, so
// about 60 of the 117 are. Blocks are dispatched in index order and every block waits only for blocks of a LOWER index. So when a
// block runs, the ones it waits for have all been dispatched before it and hold their own waves. By induction: the lowest
// unfinished block waits for nothing unfinished, so it runs to its end, and then the next. No wait is inside a barrier pair that a
// waited-for block needs. This needs fewer free waves than one block a card, but it does need one launch at a time: the counters
// are one set a card, so the caller must not use it where two streams of a card can overlap (card_shared, as k_fnhcv_*).
// The last up / inject block puts the counters back to 0; every wait of the launch is behind it then.
typedef float hc1_f8 __attribute__((ext_vector_type(8)));
#define HC1_CAS __attribute__((address_space(4)))   // constant memory: a uniform address reads through s_load
struct Hc1A {
    const uint8_t * Wd, * Wu; size_t rgd, rgu;          // hc_*_down (5 row groups x 160 superblocks), hc_*_up (160 x 5), BF16 v4
    float * R; const float * bo; const float * w;       // residual [NT][4][E] (combined in place), block output (or null), norm
    float * inj; const float * IW;                      // inject rows [NT][4] in place (the old ones are read by the norm); IW null: no inject
    float * hxn, * part, * lo2, * xo; block_q8_1 * q;   // scratch [NT][4][E], [12][NT][320], [NT][320]; out [NT][E], its q8_1
    float eps; int pad;
};
// [0]: norm waves done; [1, 6): down row groups' columns ready; [6]: blocks past their waits; [8, 33): partials (row group, column)
__device__ unsigned int g9_fnhc1_cnt[40];
static __device__ __forceinline__ q4u4 hc1_quad(const uint8_t * rg, int q, int lane) {   // quad q of a row group (superblock q / 8)
    return __builtin_nontemporal_load((const Q4G q4u4 *) (rg + (size_t) q * 1024) + lane);
}
static __device__ __forceinline__ float hc1_lo(uint32_t w) { return __uint_as_float(w << 16); }
static __device__ __forceinline__ float hc1_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
static __device__ __forceinline__ void hc1_wait(int c, unsigned n) {
    while (__builtin_amdgcn_readfirstlane(__hip_atomic_load(&g9_fnhc1_cnt[c], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) < n) __builtin_amdgcn_s_sleep(1);
}
// the address after a wait: no read through it can be moved above the wait
static __device__ __forceinline__ const HC1_CAS float * hc1_sptr(const float * p) {
    uint64_t a = (uint64_t) p;
    __asm__ volatile("" : "+s"(a));
    return (const HC1_CAS float *) a;
}
// One superblock chain: quads w[q0 .. q0 + 8) of every lane's row against x[NT][64] (x + t xs), each column its own fma chain.
// Each step asks for the next 8 x of every column (SGPRs) while it sums the 8 it has; the empty asm ties the order (the reads
// are of constant memory, so the compiler would gather them all at the top). PF(q): the weight loads that follow step q.
template <int NT> static __device__ __forceinline__ void hc1_x8(const HC1_CAS float * x, int xs, hc1_f8 (&v)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) v[t] = *(const HC1_CAS hc1_f8 *) (x + t * xs);
}
template <int NT, class PF> static __device__ __forceinline__ void hc1_chain(q4u4 * w, int q0, const HC1_CAS float * x, int xs, float (&acc)[NT], PF pf) {
    hc1_f8 v[NT], n[NT];
    hc1_x8<NT>(x, xs, v);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (q < 7) {
            uint64_t a = (uint64_t) (x + 8 * (q + 1));
            __asm__ volatile("" : "+s"(a) : "v"(acc[0]));
            hc1_x8<NT>((const HC1_CAS float *) a, xs, n);
        }
        const q4u4 wq = w[q0 + q];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lo = hc1_lo(wq[i]), hi = hc1_hi(wq[i]);
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fmaf(lo, v[t][2 * i], acc[t]);
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fmaf(hi, v[t][2 * i + 1], acc[t]);
        }
        pf(q0 + q);
#pragma unroll
        for (int t = 0; t < NT; ++t) v[t] = n[t];
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) __asm__ volatile("" : "+v"(acc[t]));   // the sums are done here, not sunk to their use
}
// hc_*_up: superblocks V0 .. V0 + NV - 1 of a row group, r[v][t]: superblock V0 + v's sum for column t
template <int NT, int V0, int NV, int DU> static __device__ __forceinline__ void hc1_up(const uint8_t * rg, const float * lo2, int lane, float (&r)[NV][NT]) {
    constexpr int NQ = 8 * NV;
    q4u4 w[NQ];
#pragma unroll
    for (int q = 0; q < DU && q < NQ; ++q) w[q] = hc1_quad(rg, 8 * V0 + q, lane);
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        hc1_wait(1 + V0 + v, NT);
#pragma unroll
        for (int t = 0; t < NT; ++t) r[v][t] = 0.0f;
        hc1_chain<NT>(w, 8 * v, hc1_sptr(lo2 + (V0 + v) * 64), 320, r[v], [&](int q) { if (q + DU < NQ) w[q + DU] = hc1_quad(rg, 8 * V0 + q + DU, lane); });
    }
}

// Waves a SIMD and the quads of weights a down / up wave holds. Measured at nt 4 (kl): 2 waves, 16 / 24: 33 us; 3 waves, 16 / 16: 35;
// 4 waves, 12 / 12: 45; the three launches: 50
#define HC1_WPE 2
#define HC1_DD 16
#define HC1_DU 24
template <int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(HC1_WPE))) k_fn_hc1(Hc1A A) {
    constexpr int E = 2560, HC = 4, HW = HC * E, S = 8, KS = 12, SG = S * KS, NSB = HW / 64, NL = 320, NG = E / 64;
    constexpr int B0 = HC * NT, B1 = B0 + 5 * KS;
    constexpr unsigned NW = B0 * 5;   // norm waves
    __shared__ union {
        struct { float4 xs[E / 4]; float sh[4]; } n;
        float red[NT][S][64];
        struct { float r[2][NT][HC][64]; float sg[NT][HC][64]; } u;
    } L;
    const int b = blockIdx.x, tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    if (b < B0) {
        // ---- k_fn_hcnorm's block (stream s, column t); its q8_1 of hxn is not made (nothing reads it in this path)
        const int s = b % HC, t = b / HC, g = tid;
        if (wave < 5) {
            const int64_t row = (int64_t) t * HC + s;
            float4 * xr = (float4 *) (A.R + row * E) + 2 * g;
            const float4 * wr = (const float4 *) (A.w + (int64_t) s * E) + 2 * g;
            float4 x0 = xr[0], x1 = xr[1];
            const float4 w0 = wr[0], w1 = wr[1];
            if (A.bo) {
                const float4 * br = (const float4 *) (A.bo + (int64_t) t * E) + 2 * g;
                const float4 b0 = br[0], b1 = br[1];
                const float wi = 2.0f * (1.0f / (1.0f + expf(-A.inj[row])));
                x0.x = fmaf(b0.x, wi, x0.x); x0.y = fmaf(b0.y, wi, x0.y); x0.z = fmaf(b0.z, wi, x0.z); x0.w = fmaf(b0.w, wi, x0.w);
                x1.x = fmaf(b1.x, wi, x1.x); x1.y = fmaf(b1.y, wi, x1.y); x1.z = fmaf(b1.z, wi, x1.z); x1.w = fmaf(b1.w, wi, x1.w);
            }
            L.n.xs[2 * g] = x0; L.n.xs[2 * g + 1] = x1;
            __syncthreads();
            if (wave < 4) {
                const float * xf = (const float *) L.n.xs;
                float v[E / 256], ss = 0.0f;
#pragma unroll
                for (int j = 0; j < E / 256; ++j) v[j] = xf[j * 256 + g];
#pragma unroll
                for (int j = 0; j < E / 256; ++j) ss = fmaf(v[j], v[j], ss);
                ss = fnhcn_tree(ss);
                if (lane == 0) L.n.sh[wave] = ss;
            }
            __syncthreads();
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += L.n.sh[i];
            const float sc = rsqrtf(ss / (float) E + A.eps);
            float4 * yr = (float4 *) (A.hxn + row * E) + 2 * g;
            yr[0] = make_float4(sc * x0.x * w0.x, sc * x0.y * w0.y, sc * x0.z * w0.z, sc * x0.w * w0.w);
            yr[1] = make_float4(sc * x1.x * w1.x, sc * x1.y * w1.y, sc * x1.z * w1.z, sc * x1.w * w1.w);
            __threadfence();
            if (lane == 0) atomicAdd(&g9_fnhc1_cnt[0], 1u);
            if (A.bo) { xr[0] = x0; xr[1] = x1; }
        } else { __syncthreads(); __syncthreads(); }
        return;
    }
    if (b < B1) {
        // ---- k_fnhcv_down's block (rg, ks): wave: superblock j0 then j1, a chain a column, x through SGPRs
        const int d = b - B0, rg = d / KS, ks = d % KS;
        const int j0 = ks * S + wave;
        const bool h1 = j0 + SG < NSB;
        const uint8_t * W0 = A.Wd + (size_t) rg * A.rgd + (size_t) j0 * 8192, * W1 = W0 + (size_t) SG * 8192;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        q4u4 w[16];
#pragma unroll
        for (int q = 0; q < 8; ++q) w[q] = hc1_quad(W0, q, lane);
        if (h1) {
#pragma unroll
            for (int q = 8; q < HC1_DD; ++q) w[q] = hc1_quad(W1, q - 8, lane);
            hc1_wait(0, NW);
            const HC1_CAS float * x = hc1_sptr(A.hxn + (size_t) j0 * 64);
            hc1_chain<NT>(w, 0, x, HW, acc, [&](int q) { if (q + HC1_DD < 16) w[q + HC1_DD] = hc1_quad(W1, q + HC1_DD - 8, lane); });
            hc1_chain<NT>(w, 8, x + SG * 64, HW, acc, [](int) {});
        } else {
            hc1_wait(0, NW);
            hc1_chain<NT>(w, 0, hc1_sptr(A.hxn + (size_t) j0 * 64), HW, acc, [](int) {});
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) L.red[t][wave][lane] = acc[t];
        __syncthreads();
        if (wave >= NT) return;
        // wave t: column t's partial (the 8 waves in order); the last of the row group's 12 does the column's rank rows
        const int t = wave, row = rg * 64 + lane;
        float s = 0.0f;
#pragma unroll
        for (int v = 0; v < S; ++v) s += L.red[t][v][lane];
        float * pt = A.part + (int64_t) t * NL + row;
        pt[(int64_t) ks * NT * NL] = s;
        __threadfence();
        unsigned prev = 0;
        if (lane == 0) prev = atomicAdd(&g9_fnhc1_cnt[8 + rg * 5 + t], 1u);
        prev = __builtin_amdgcn_readfirstlane(prev);
        if (prev != KS - 1) return;
        float p[KS], a = 0.0f;
#pragma unroll
        for (int k = 0; k < KS; ++k) p[k] = __hip_atomic_load(pt + (int64_t) k * NT * NL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll
        for (int k = 0; k < KS; ++k) a += p[k];
        const float v = a * (1.0f / (float) HC);
        A.lo2[t * NL + row] = v / (1.0f + expf(-v));
        __threadfence();
        if (lane == 0) atomicAdd(&g9_fnhc1_cnt[1 + rg], 1u);
        return;
    }
    const int nin = A.IW ? 1 : 0, g = b - B1 - nin;
    if (g < 0) {
        // ---- the inject rows (k_router_f32w<10>'s sums): wave s, row s . hxn[t], x 1 / hc
        if (wave < HC) {
            const float4 * w4 = (const float4 *) (A.IW + (int64_t) wave * HW) + lane;
            float a[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) a[t] = 0.0f;
            hc1_wait(0, NW);
            const float4 * x4 = (const float4 *) (const float *) hc1_sptr(A.hxn) + lane;
#pragma nounroll
            for (int c = 0; c < 8; ++c, w4 += 5 * 64, x4 += 5 * 64) {
                float4 wv[5];
#pragma unroll
                for (int k = 0; k < 5; ++k) wv[k] = w4[k * 64];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    float4 xv[5];
#pragma unroll
                    for (int k = 0; k < 5; ++k) xv[k] = x4[k * 64 + t * (HW / 4)];
#pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        a[t] = fmaf(wv[k].x, xv[k].x, a[t]); a[t] = fmaf(wv[k].y, xv[k].y, a[t]);
                        a[t] = fmaf(wv[k].z, xv[k].z, a[t]); a[t] = fmaf(wv[k].w, xv[k].w, a[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float r = fnhcn_tree(a[t]);
                if (lane == 0) A.inj[t * HC + wave] = r * (1.0f / (float) HC);
            }
        }
    } else {
        // ---- hc_*_up, elements 64 g .. of the 4 streams: waves 2 s (superblocks 0..2) and 2 s + 1 (3, 4) sum stream s's row
        // group for every column; then wave 2 s adds the 5 superblocks in order, wave t mixes column t
        const int s = wave / 2, h = wave % 2;
        const uint8_t * W = A.Wu + (size_t) (s * NG + g) * A.rgu;
        float S_[NT];
        if (h) {
            float r[2][NT];
            hc1_up<NT, 3, 2, HC1_DU>(W, A.lo2, lane, r);
#pragma unroll
            for (int t = 0; t < NT; ++t) { L.u.r[0][t][s][lane] = r[0][t]; L.u.r[1][t][s][lane] = r[1][t]; }
        } else {
            float r[3][NT];
            hc1_up<NT, 0, 3, HC1_DU>(W, A.lo2, lane, r);
#pragma unroll
            for (int t = 0; t < NT; ++t) S_[t] = 0.0f + r[0][t] + r[1][t] + r[2][t];
        }
        const int i = g * 64 + lane;
        float xv[HC];
        if (wave < NT) {
            const float * xp = (const float *) hc1_sptr(A.hxn + (int64_t) wave * HW) + i;
#pragma unroll
            for (int u = 0; u < HC; ++u) xv[u] = xp[u * E];
        }
        __syncthreads();
        if (!h) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float gg = S_[t] + L.u.r[0][t][s][lane] + L.u.r[1][t][s][lane];
                L.u.sg[t][s][lane] = 1.0f / (1.0f + expf(-gg));
            }
        }
        __syncthreads();
        if (wave < NT) {
            float a = 0.0f;
#pragma unroll
            for (int u = 0; u < HC; ++u) a = fmaf(xv[u], L.u.sg[wave][u][lane], a);
            a *= 1.0f / (float) HC;
            A.xo[(int64_t) wave * E + i] = a;
            q8_1_store_f(a, A.q + (int64_t) wave * (E / 32), i);
        }
    }
    __syncthreads();
    // every wait of this block is behind it; the last block puts the counters back for the next launch (stream-ordered)
    if (tid == 0 && atomicAdd(&g9_fnhc1_cnt[6], 1u) == (unsigned) (NG + nin - 1))
        for (int k = 0; k < 40; ++k) __hip_atomic_store(&g9_fnhc1_cnt[k], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// one mixer site for nt = 2 .. 5 columns (the caller checks the shapes: qwen4_host.inc hc_pre)
static inline void fn_hc1(const Hc1A & A, int nt, hipStream_t st) {
    const int nb = 4 * nt + 60 + (A.IW ? 1 : 0) + 40;
    switch (nt) {
        case 2: k_fn_hc1<2><<<nb, 512, 0, st>>>(A); break;
        case 3: k_fn_hc1<3><<<nb, 512, 0, st>>>(A); break;
        case 4: k_fn_hc1<4><<<nb, 512, 0, st>>>(A); break;
        default: k_fn_hc1<5><<<nb, 512, 0, st>>>(A);
    }
}
