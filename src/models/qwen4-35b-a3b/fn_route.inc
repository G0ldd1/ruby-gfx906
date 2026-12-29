// ---------------------------------------------------------------- Flash-Next router + route in one launch (G9_FN_ROUTE)
// Flash-Next's general MoE path ran k_router_f32w<10> (grid (128, nt): every column's blocks read the 5.2 MB of router
// rows again) and then k_moe_route2<512> (one 512-thread block a column: block barriers around 10 argmax rounds, 26.3 us
// a launch in the 10 Dec map). k_fn_route, grid nrb + nq (nrb = N / 4, nq = (nt + 3) / 4), block 256:
//  - blocks 0 .. nrb - 1: 4 rows each, a wave a row, the row's 10 float4 loaded once for every column; each (row,
//    column) sum is k_router_f32w<10>'s (same loads, same fma chain, same shuffle tree). Then a counter.
//  - wave w of block nrb + q routes column t = 4 q + w on its own (no block barriers): first the shared-expert gate (no
//    dependence on the logits, so it runs while the rows are summed), then it waits for the counter and runs
//    k_moe_route2<512>'s softmax and top K. Lane l holds experts l + 64 j (j = 0..7): j is k_moe_route2's wave, so the
//    sums of block_sum<512> are the same shuffle trees and the same wave order; the top K picks the largest p, the
//    lower id on ties, as k_moe_route2's rounds do; the weights are the picked p summed in pick order. Bit-identical.
// All blocks are resident (< 140 blocks of 256 threads, few registers) and the route blocks are dispatched last, so the
// wait cannot hang. Counters: [cb] row blocks done, [cb + 1] route waves past the wait (the last one resets both; the
// next launch is stream-ordered after this one). cb = 2 for a reader instance, which can run beside the decoding one.
// N = 512, E = 2560, K <= 32, nt <= 8 (the host checks).
__device__ unsigned int fn_route_cnt[4];

static __device__ __forceinline__ float fn_wave_max(float v) {   // max of the wave, every lane (order-free)
    v = fmaxf(v, __int_as_float(q4_dppi<0xB1>(__float_as_int(v))));    // quad_perm xor 1
    v = fmaxf(v, __int_as_float(q4_dppi<0x4E>(__float_as_int(v))));    // quad_perm xor 2
    v = fmaxf(v, __int_as_float(q4_dppi<0x141>(__float_as_int(v))));   // row_half_mirror
    v = fmaxf(v, __int_as_float(q4_dppi<0x140>(__float_as_int(v))));   // row_mirror: every lane has its row max
    const int mi = __float_as_int(v);
    return fmaxf(fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 0)), __int_as_float(__builtin_amdgcn_readlane(mi, 16))),
                 fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 32)), __int_as_float(__builtin_amdgcn_readlane(mi, 48))));
}

// block_sum<512> of the 512 values v[j] at lane l (value of thread l + 64 j): each wave's shuffle tree (block_sum's
// order: xor 32 first), then 0 + wave 0 + .. + wave 7
static __device__ __forceinline__ float fn_sum512(float (&v)[8]) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] += __shfl_xor(v[j], o, 64);
    }
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += v[j];
    return s;
}

__global__ void __launch_bounds__(256) k_fn_route(const float * __restrict__ W, const float * __restrict__ x, int E, int N, float * lg, int K,
        float scale, const float * __restrict__ ws, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg, int nrb, int nt, int cb) {
    const int l = threadIdx.x % 64, w = threadIdx.x / 64;
    if ((int) blockIdx.x < nrb) {
        const int n = blockIdx.x * 4 + w;
        if (n < N) {
            const float4 * w4 = (const float4 *) (W + (int64_t) n * E);
            float4 a4[10];
#pragma unroll
            for (int k = 0; k < 10; ++k) a4[k] = w4[k * 64 + l];
            for (int t = 0; t < nt; ++t) {
                const float4 * x4 = (const float4 *) (x + (int64_t) t * E);
                float4 b4[10];
#pragma unroll
                for (int k = 0; k < 10; ++k) b4[k] = x4[k * 64 + l];
                float a = 0.0f;
#pragma unroll
                for (int k = 0; k < 10; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
#pragma unroll
                for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
                if (l == 0) lg[(int64_t) t * N + n] = a;
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(&fn_route_cnt[cb], 1u);
        return;
    }
    const int t = ((int) blockIdx.x - nrb) * 4 + w;
    if (t >= nt) return;
    __shared__ float pw[4][32];
    __shared__ int pid[4][32];
    // the shared-expert gate, k_moe_route2<512>'s: thread v = l + 64 j sums ws[i] x[i] for i = v, v + 512, ..
    if (ws) {
        const float * xt = x + (int64_t) t * E;
        float wv[8][5], xv[8][5], d[8];   // E = 2560: i = v + 512 c, c = 0..4, all 80 loads issued before the sums
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 5; ++c) { wv[j][c] = ws[l + 64 * j + 512 * c]; xv[j][c] = xt[l + 64 * j + 512 * c]; }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d[j] = 0.0f;
#pragma unroll
            for (int c = 0; c < 5; ++c) d[j] += wv[j][c] * xv[j][c];
        }
        const float s = fn_sum512(d);
        if (l == 0) sg[t] = 1.0f / (1.0f + expf(-s));
    }
    while (__hip_atomic_load(&fn_route_cnt[cb], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) nrb) __builtin_amdgcn_s_sleep(1);
    if (l == 0 && atomicAdd(&fn_route_cnt[cb + 1], 1u) == (unsigned) nt - 1) { atomicExch(&fn_route_cnt[cb + 1], 0u); atomicExch(&fn_route_cnt[cb], 0u); }
    __threadfence();
    // k_moe_route2<512>: softmax over the N = 512 logits (other CUs wrote them: agent-scope loads)
    const float * lgt = lg + (int64_t) t * N;
    float lv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) lv[j] = __hip_atomic_load(lgt + l + 64 * j, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    float m = lv[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) m = fmaxf(m, lv[j]);
    const float mx = fn_wave_max(m);
    float ex[8], es[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { ex[j] = expf(lv[j] - mx); es[j] = ex[j]; }
    const float r = 1.0f / fn_sum512(es);
    float kv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) kv[j] = ex[j] * r;
    // top K: each round the largest p, the lower id on ties (lane: the lowest j holding its max; wave: the lowest j,
    // then the lowest lane, among the lanes holding the wave max; ids l + 64 j grow with j before l)
    for (int k = 0; k < K; ++k) {
        float bv = kv[0]; int bj = 0;
#pragma unroll
        for (int j = 1; j < 8; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
        const float bm = fn_wave_max(bv);
        int bi = -1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned long long msk = __ballot(bv == bm && bj == j);
            if (msk) {
                const int ln = __ffsll((long long) msk) - 1;
                bi = ln + 64 * j;
                if (l == ln) { pw[w][k] = bv; kv[j] = -INFINITY; }
                break;
            }
        }
        if (bi < 0 && l == 0) pw[w][k] = 0.0f;   // no pick (NaN logits): a valid id, no weight
        if (l == 0) pid[w][k] = bi < 0 ? 0 : bi;
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
    __builtin_amdgcn_wave_barrier();
    if (l < K) {   // slot l: each sums the weights in slot order (the same sum)
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += pw[w][k];
        ids[t * K + l] = pid[w][l]; wts[t * K + l] = pw[w][l] / fmaxf(s, 6.103515625e-5f) * scale;
    }
}

// router logits + route for Flash-Next's 512 experts (see k_fn_route); false: the caller runs the old two launches
static inline bool fn_route(const float * W, const float * x, int E, int N, float * lg, int K, float scale, const float * ws,
                            int * ids, float * wts, float * sg, int nt, bool reader, hipStream_t st) {
    static const bool on = !getenv("G9_FN_ROUTE") || atoi(getenv("G9_FN_ROUTE")) != 0;
    static const bool wide = !getenv("G9_ROUTER_WIDE") || atoi(getenv("G9_ROUTER_WIDE")) != 0;   // router_f32's switch: its sums
    if (!on || !wide || E != 2560 || N != 512 || K < 1 || K > 32 || nt < 1 || nt > 8 || ((uintptr_t) W | (uintptr_t) x) % 16) return false;
    const int nrb = N / 4;
    k_fn_route<<<nrb + (nt + 3) / 4, 256, 0, st>>>(W, x, E, N, lg, K, scale, ws, ids, wts, sg, nrb, nt, reader ? 2 : 0);
    return true;
}
