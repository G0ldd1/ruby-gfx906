// fn-vhc (G9_FN_VHC, default 1; 0: the old nt > 1 path): the Flash-Next GSQ hc mixer for NT = 2 .. 5 columns (MTP verify,
// decode_batch, short prefill tails) in the nt = 1 fused path's 3 launches: k_hc_post_norm (as it is, grid (hc, nt)),
// k_fnhcv_down<NT>, k_fnhcv_up<NT>. Each hc weight is read once for all NT columns (the old path: mv_f32 / mv_f32_splitk
// in chunks of 4 / 2 / 1 columns, so nt 3 and 5 read each matrix twice, plus k_sum_parts, the inject router, k_hc_lo or
// k_hc_lo_fused and k_hc_mix: 5 launches at nt 2 / 4, 10 at nt 3 / 5). Bit-identical, per column, to k_fnhc_down (pre) /
// k_fnhc_up and so to the old kernels: each column keeps its own fmaf chain in k_mv_f's superblock order, its own
// wave-order LDS sum, the partials summed in split-K order, the inject rows as k_router_f32w<10>, k_hc_mix's sum.
// The inject is written in place (q4_inj(), as k_hc_lo_fused at nt > 1): k_hc_post_norm read the old one before.
// Counters reset by the last arriver; no block waits for another (any residency works).

__device__ unsigned int g9_fnhcv_cnt[64];   // [0, 5): down row groups; [8, 48): up element groups

// E 2560, hc 4, rank 320, hc_*_down BF16 v4 (5 row groups x 160 superblocks), split-K 12, 8 waves; hxn and R ready
// (k_hc_post_norm ran). part [KS][NT][320]; lo2 [NT][320].
template <int NT>
__global__ void __launch_bounds__(512) k_fnhcv_down(const uint8_t * __restrict__ Wd, size_t rg_bytes, const float * __restrict__ hxn,
        float * __restrict__ part, float * __restrict__ lo2, int hc) {
    constexpr int CE = 2560, HW = 4 * CE, NSB = HW / 64, S = 8, KS = 12, SG = S * KS, NL = 320;
    __shared__ float xs[NT][2][S][64];
    __shared__ float red[NT][S][64];
    const int rg = blockIdx.x, ks = blockIdx.y, tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    const int j0 = ks * S + wave, j1 = j0 + SG;
    const bool h1 = j1 < NSB;
    const uint8_t * base = Wd + (size_t) rg * rg_bytes;
    uint32_t w0[32], w1[32];
    v4_words<32>(base + (size_t) j0 * 32 * 256, lane, w0);
    if (h1) v4_words<32>(base + (size_t) j1 * 32 * 256, lane, w1);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        xs[t][0][wave][lane] = hxn[(int64_t) t * HW + j0 * 64 + lane];
        if (h1) xs[t][1][wave][lane] = hxn[(int64_t) t * HW + j1 * 64 + lane];
    }
    __syncthreads();
    // k_mv_f<BF16, NT>'s block (rg, ks): each column its own fmaf chain, superblock j0 then j1
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        const float wv = fnhc_bf16(w0, i);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(wv, xs[t][0][wave][i], acc[t]);
    }
    if (h1) {
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            const float wv = fnhc_bf16(w1, i);
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fmaf(wv, xs[t][1][wave][i], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[t][wave][lane] = acc[t];
    __syncthreads();
    if (wave != 0) return;
    const int row = rg * 64 + lane;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = 0.0f;
        for (int v = 0; v < S; ++v) s += red[t][v][lane];
        part[(ks * NT + t) * NL + row] = s;
    }
    // the last of the row group's KS blocks: k_hc_lo_fused's rank rows (partials in order, / hc, silu), each column
    __threadfence();
    unsigned prev = 0;
    if (lane == 0) prev = atomicAdd(&g9_fnhcv_cnt[rg], 1u);
    prev = __shfl(prev, 0, 64);
    if (prev != KS - 1) return;
    __threadfence();
    if (lane == 0) g9_fnhcv_cnt[rg] = 0;
    const float sc = 1.0f / (float) hc;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float a = 0.0f;
        for (int k = 0; k < KS; ++k) a += __hip_atomic_load(part + (k * NT + t) * NL + row, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float v = a * sc;
        lo2[t * NL + row] = v / (1.0f + expf(-v));
    }
}

// hc_*_up BF16 v4 (160 row groups x 5 superblocks, 5 waves). inj (not null): blocks 0 .. NT - 1 are column t's inject
// rows (k_router_f32w<10>'s sums, x 1 / hc, to inj[t hc + s]); then one block a row group: wave v sums superblock v for
// every column, wave t (< NT) sums column t's waves in order; the last of an element group's 4 stream blocks does
// k_hc_mix for its 64 elements, wave t column t (fp32 and q8_1).
template <int NT>
__global__ void __launch_bounds__(320) k_fnhcv_up(const uint8_t * __restrict__ Wu, size_t rg_bytes, const float * __restrict__ lo2,
        float * __restrict__ inj, const float * __restrict__ IW, const float * __restrict__ hxn, float * __restrict__ hg,
        float * __restrict__ xo, block_q8_1 * __restrict__ q, int E, int hc) {
    constexpr int CE = 2560, HW = 4 * CE, S = 5, NG = CE / 64, RK = 320;
    __shared__ float red[NT][S][64];
    __shared__ unsigned last;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    const int b = (int) blockIdx.x - (inj ? NT : 0);
    if (b < 0) {
        // k_hc_lo_fused's inject rows for column t = blockIdx.x: wave s, row s . hxn[t]
        if (wave >= 4) return;
        const int t = (int) blockIdx.x;
        constexpr int NV = 10;
        const float4 * w4 = (const float4 *) (IW + (int64_t) wave * HW), * x4 = (const float4 *) (hxn + (int64_t) t * HW);
        const int nc = HW / (NV * 256);
        float a = 0.0f;
        for (int c = 0; c < nc; ++c, w4 += NV * 64, x4 += NV * 64) {
            float4 a4[NV], b4[NV];
#pragma unroll
            for (int k = 0; k < NV; ++k) { a4[k] = w4[k * 64 + lane]; b4[k] = x4[k * 64 + lane]; }
#pragma unroll
            for (int k = 0; k < NV; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
        const float sc = 1.0f / (float) hc;
        if (lane == 0) inj[t * hc + wave] = a * sc;
        return;
    }
    const int s = b / NG, g = b - s * NG, i = g * 64 + lane;
    uint32_t wv[32];
    v4_words<32>(Wu + (size_t) b * rg_bytes + (size_t) wave * 32 * 256, lane, wv);
    // k_mv_f<BF16, NT>'s block b: wave v sums superblock v (lo2[t][64 v ..]) for each column
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const float * xt = lo2 + wave * 64;
#pragma unroll
    for (int k = 0; k < 64; ++k) {
        const float w = fnhc_bf16(wv, k);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(w, xt[t * RK + k], acc[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[t][wave][lane] = acc[t];
    __syncthreads();
    if (wave < NT) {
        float a = 0.0f;
        for (int v = 0; v < S; ++v) a += red[wave][v][lane];
        hg[((int64_t) wave * hc + s) * E + i] = a;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&g9_fnhcv_cnt[8 + g], 1u);
    __syncthreads();
    if (last != 3) return;
    __threadfence();
    if (tid == 0) g9_fnhcv_cnt[8 + g] = 0;
    if (wave >= NT) return;
    // k_hc_mix for column t = wave, elements g 64 .. g 64 + 63
    const int t = wave;
    const int64_t bt = (int64_t) t * hc * E + i;
    float a = 0.0f;
    for (int u = 0; u < hc; ++u) {
        const float gg = __hip_atomic_load(hg + bt + (int64_t) u * E, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        a += hxn[bt + (int64_t) u * E] * (1.0f / (1.0f + expf(-gg)));
    }
    a *= 1.0f / (float) hc;
    xo[(int64_t) t * E + i] = a;
    if (q) q8_1_store(a, q + (int64_t) t * (E / 32), i);
}
