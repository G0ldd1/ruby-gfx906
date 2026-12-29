// fn-hc (G9_FN_HC, default 1): the Flash-Next GSQ hc mixer for one column (decode) in 2 launches instead of 5
// (k_hc_post_norm, mv_f32_splitk's k_mv_f<BF16, 1> on the hc_*_down, k_hc_lo_fused, mv_f32's k_mv_f<BF16, 1> on the
// hc_*_up, k_hc_mix). Bit-identical: every value is computed with those kernels' expressions in their order:
//   k_fnhc_down, grid (5 row groups, 12 split-K blocks), 512 threads: each block redoes the 4 streams' sums of squares
//     (k_hc_post_norm's thread mapping and block_sum<256> order, two streams side by side), makes the hxn of its own 16
//     superblocks (the rg 0 blocks also store hxn and its q8_1 as k_hc_post_norm did), runs its k_mv_f block (the
//     same waves, superblocks and wave-order LDS sum) and writes the partial; the last of a row group's 12 blocks sums
//     the partials in order -> scale -> silu (k_hc_lo_fused's rank rows).
//   k_fnhc_up, grid (1 +) 160 row groups, 320 threads: block 0 (inject) is k_hc_lo_fused's inject rows; the others run
//     k_mv_f's block of the hc_*_up (5 waves, one superblock each), write R's combine for their stream slice
//     (k_hc_post_norm's write-back, from the OLD inject), and the last of an element group's 4 stream blocks does
//     k_hc_mix for its 64 elements (fp32 and q8_1).
// The new inject goes to the other hinj_ half (q4_inj ping-pong); the old one stays readable for the combine.
// Counters reset by the last arriver; no block waits for another (any residency works).

__device__ unsigned int g9_fnhc_cnt[64];   // [0, 5): down row groups; [8, 48): up element groups

static __device__ __forceinline__ float fnhc_bf16(const uint32_t (&w)[32], int i) {
    return __uint_as_float((i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu) << 16);
}

// E 2560, hc 4, rank 320, hc_*_down BF16 v4 (5 row groups x 160 superblocks), split-K 12, 8 waves (mv's waves_for)
__global__ void __launch_bounds__(512) k_fnhc_down(const uint8_t * __restrict__ Wd, size_t rg_bytes, const float * __restrict__ R,
        const float * __restrict__ bo, const float * __restrict__ inj, const float * __restrict__ w, float * __restrict__ hxn,
        block_q8_1 * __restrict__ q, float * __restrict__ part, float * __restrict__ lo2, int E, int hc, float eps, int pre) {
    constexpr int CE = 2560, NJ = CE / 256, NSB = 4 * CE / 64, S = 8, KS = 12, SG = S * KS, NL = 320;
    __shared__ float sh[2][8];
    __shared__ float xs[2][S][64];
    __shared__ float red[S * 64];
    const int rg = blockIdx.x, ks = blockIdx.y, tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    const int j0 = ks * S + wave, j1 = j0 + SG;
    const bool h1 = j1 < NSB;
    // this wave's weights first: in flight during the norm
    const uint8_t * base = Wd + (size_t) rg * rg_bytes;
    uint32_t w0[32], w1[32];
    v4_words<32>(base + (size_t) j0 * 32 * 256, lane, w0);
    if (h1) v4_words<32>(base + (size_t) j1 * 32 * 256, lane, w1);
    // k_hc_post_norm's sums of squares: threads 0..255 streams 0 and 2, 256..511 streams 1 and 3 (thread t of a stream
    // sums i = t, t + 256, .. in order; then block_sum<256>'s wave tree and its 4 wave sums in order)
    const int hf = tid / 256, t = tid % 256;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        // pre: k_hc_post_norm ran before this launch (hxn and its q8_1 are there, R combined): read, not made
        if (pre) break;
        const int s = 2 * p + hf;
        const float * xr = R + (int64_t) s * E;
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[s]))) : 0.0f;
        float ss = 0.0f;
        for (int j = 0; j < NJ; ++j) {
            const int i = j * 256 + t;
            float x = xr[i];
            if (bo) { x += bo[i] * wi; }
            ss += x * x;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 64);
        if (lane == 0) sh[p][wave] = ss;   // waves 0..3: stream 2p, 4..7: stream 2p + 1
    }
    __syncthreads();
    // hxn of this wave's superblocks (k_hc_post_norm's o = sc v w)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        if (u == 1 && !h1) break;
        const int k = (u ? j1 : j0) * 64 + lane, s = k / CE, i = k - s * CE;
        if (pre) { xs[u][wave][lane] = hxn[k]; continue; }
        float a = 0.0f;
        for (int m = 0; m < 4; ++m) a += sh[s / 2][(s % 2) * 4 + m];
        const float sc = rsqrtf(a / E + eps);
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[s]))) : 0.0f;
        float x = R[(int64_t) s * E + i];
        if (bo) { x += bo[i] * wi; }
        const float o = sc * x * w[(int64_t) s * E + i];
        xs[u][wave][lane] = o;
        if (rg == 0) {
            hxn[k] = o;
            if (q) q8_1_store(o, q + (int64_t) s * (CE / 32), i);
        }
    }
    __syncthreads();
    // k_mv_f<BF16, 1>'s block (rg, ks): superblocks j0 then j1, a fmaf chain; the waves summed in order
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 64; ++i) acc = fmaf(fnhc_bf16(w0, i), xs[0][wave][i], acc);
    if (h1) {
#pragma unroll
        for (int i = 0; i < 64; ++i) acc = fmaf(fnhc_bf16(w1, i), xs[1][wave][i], acc);
    }
    red[wave * 64 + lane] = acc;
    __syncthreads();
    if (wave != 0) return;
    const int row = rg * 64 + lane;
    {
        float s = 0.0f;
        for (int v = 0; v < S; ++v) s += red[v * 64 + lane];
        part[ks * NL + row] = s;
    }
    // the last of the row group's KS blocks: k_hc_lo_fused's rank rows (partials in order, / hc, silu)
    __threadfence();
    unsigned prev = 0;
    if (lane == 0) prev = atomicAdd(&g9_fnhc_cnt[rg], 1u);
    prev = __shfl(prev, 0, 64);
    if (prev != KS - 1) return;
    __threadfence();
    if (lane == 0) g9_fnhc_cnt[rg] = 0;
    const float sc = 1.0f / (float) hc;
    float a = 0.0f;
    for (int k = 0; k < KS; ++k) a += __hip_atomic_load(part + k * NL + row, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const float v = a * sc;
    lo2[row] = v / (1.0f + expf(-v));
}

// hc_*_up BF16 v4 (160 row groups x 5 superblocks, 5 waves: mv's waves_for); inn (not null): the inject rows' block 0
__global__ void __launch_bounds__(320) k_fnhc_up(const uint8_t * __restrict__ Wu, size_t rg_bytes, const float * __restrict__ lo2,
        float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj, float * __restrict__ inn,
        const float * __restrict__ IW, const float * __restrict__ hxn, float * __restrict__ hg, float * __restrict__ xo,
        block_q8_1 * __restrict__ q, int E, int hc) {
    constexpr int CE = 2560, S = 5, NG = CE / 64;
    __shared__ float red[S * 64];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    const int b = (int) blockIdx.x - (inn ? 1 : 0);
    if (b < 0) {
        // k_hc_lo_fused's inject rows (k_router_f32w<10>'s sums): wave s, row s . hxn, x 1 / hc
        if (wave >= 4) return;
        constexpr int NV = 10;
        const float4 * w4 = (const float4 *) (IW + (int64_t) wave * 4 * CE), * x4 = (const float4 *) hxn;
        const int nc = 4 * E / (NV * 256);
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
        if (lane == 0) inn[wave] = a * sc;
        return;
    }
    const int s = b / NG, g = b - s * NG, i = g * 64 + lane;
    uint32_t wv[32];
    v4_words<32>(Wu + (size_t) b * rg_bytes + (size_t) wave * 32 * 256, lane, wv);
    // k_hc_post_norm's write-back of the combine (this block's stream, its 64 elements), the old inject
    if (bo && wave == S - 1) {
        const float wi = 2.0f * (1.0f / (1.0f + expf(-inj[s])));
        float * xr = R + (int64_t) s * E;
        float x = xr[i];
        x += bo[i] * wi;
        xr[i] = x;
    }
    // k_mv_f<BF16, 1>'s block b: wave v sums superblock v (lo2[64 v ..]); the waves in order
    float acc = 0.0f;
    const float * xt = lo2 + wave * 64;
#pragma unroll
    for (int k = 0; k < 64; ++k) acc = fmaf(fnhc_bf16(wv, k), xt[k], acc);
    red[wave * 64 + lane] = acc;
    __syncthreads();
    if (wave != 0) return;
    {
        float a = 0.0f;
        for (int v = 0; v < S; ++v) a += red[v * 64 + lane];
        hg[(int64_t) s * E + i] = a;
    }
    __threadfence();
    unsigned prev = 0;
    if (lane == 0) prev = atomicAdd(&g9_fnhc_cnt[8 + g], 1u);
    prev = __shfl(prev, 0, 64);
    if (prev != 3) return;
    __threadfence();
    if (lane == 0) g9_fnhc_cnt[8 + g] = 0;
    // k_hc_mix for elements g 64 .. g 64 + 63
    float a = 0.0f;
    for (int u = 0; u < hc; ++u) {
        const float gg = __hip_atomic_load(hg + (int64_t) u * E + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        a += hxn[(int64_t) u * E + i] * (1.0f / (1.0f + expf(-gg)));
    }
    a *= 1.0f / (float) hc;
    xo[i] = a;
    if (q) q8_1_store(a, q, i);
}

// fn-hcn (G9_FN_HCN, default 1; 0: k_hc_post_norm<256>): k_hc_post_norm<256> for E = 2560, bit-identical, grid (hc, nt),
// block 320. k_hc_post_norm took 20 us a launch for 37 KB (row split kmap 18 Dec, 1.94 ms a token): each of a thread's
// 10 values waited for its own loads and stores and made its q8_1 block with 10 dependent ds_bpermute. Unrolling that
// kernel (10 values a thread, loads first) gave 12.3 us with 6.5 KB of straight-line code. Here a thread holds 8
// consecutive values (two float4 of x, bo and w, all loaded at once), so a q8_1 block is 4 lanes (q8_1_store8).
// The sum of squares keeps k_hc_post_norm's order: the combined x go through LDS, thread t < 256 sums x[t], x[t + 256], ..
// with fma from 0, then the wave's tree (lanes xor 32, 16, 8, 4, 2, 1; DPP / swizzle for the last five, the partner's value
// being the same) and the 4 wave sums in order.
static __device__ __forceinline__ float fnhcn_tree(float v) {   // lane 0: block_sum's wave sum
    v += __shfl_xor(v, 32, 64);
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));   // xor 16
    v += __int_as_float(q4_dppi<0x128>(__float_as_int(v)));   // row_ror 8 = xor 8
    v += __int_as_float(q4_dppi<0x124>(__float_as_int(v)));   // row_ror 4: lanes 8 apart are equal, so = xor 4
    v += __int_as_float(q4_dppi<0x4E>(__float_as_int(v)));    // xor 2
    v += __int_as_float(q4_dppi<0xB1>(__float_as_int(v)));    // xor 1
    return v;
}
__global__ void __launch_bounds__(320) k_fn_hcnorm(float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, float * __restrict__ y, block_q8_1 * __restrict__ q, float eps) {
    constexpr int E = 2560, NJ = E / 256;
    __shared__ float4 xs[E / 4];
    __shared__ float sh[4];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x, g = threadIdx.x;
    const int64_t row = (int64_t) t * hc + s;
    float4 * xr = (float4 *) (R + row * E) + 2 * g;
    const float4 * wr = (const float4 *) (w + (int64_t) s * E) + 2 * g;
    float4 x0 = xr[0], x1 = xr[1];
    const float4 w0 = wr[0], w1 = wr[1];
    if (bo) {
        const float4 * br = (const float4 *) (bo + (int64_t) t * E) + 2 * g;
        const float4 b0 = br[0], b1 = br[1];
        const float wi = 2.0f * (1.0f / (1.0f + expf(-inj[row])));
        x0.x = fmaf(b0.x, wi, x0.x); x0.y = fmaf(b0.y, wi, x0.y); x0.z = fmaf(b0.z, wi, x0.z); x0.w = fmaf(b0.w, wi, x0.w);
        x1.x = fmaf(b1.x, wi, x1.x); x1.y = fmaf(b1.y, wi, x1.y); x1.z = fmaf(b1.z, wi, x1.z); x1.w = fmaf(b1.w, wi, x1.w);
    }
    xs[2 * g] = x0; xs[2 * g + 1] = x1;
    __syncthreads();
    if (g < 256) {   // whole waves
        const float * xf = (const float *) xs;
        float v[NJ], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < NJ; ++j) v[j] = xf[j * 256 + g];
#pragma unroll
        for (int j = 0; j < NJ; ++j) ss = fmaf(v[j], v[j], ss);
        ss = fnhcn_tree(ss);
        if (g % 64 == 0) sh[g / 64] = ss;
    }
    __syncthreads();
    if (bo) { xr[0] = x0; xr[1] = x1; }   // after the barriers: they wait for the stores before them
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss += sh[i];
    const float sc = rsqrtf(ss / (float) E + eps);
    const float o[8] = {sc * x0.x * w0.x, sc * x0.y * w0.y, sc * x0.z * w0.z, sc * x0.w * w0.w,
                        sc * x1.x * w1.x, sc * x1.y * w1.y, sc * x1.z * w1.z, sc * x1.w * w1.w};
    float4 * yr = (float4 *) (y + row * E) + 2 * g;
    yr[0] = make_float4(o[0], o[1], o[2], o[3]); yr[1] = make_float4(o[4], o[5], o[6], o[7]);
    if (q) q8_1_store8(o, q + row * (E / 32), g);
}
