// rs_hc: the one-column hc mixer (k_q4_hcf<3>, qwen4_dec.inc) with its weight stream kept in flight. G9_RS_HC (default 1;
// 0: k_q4_hcf exactly as in v2). Every value is k_q4_hcf's: the same operations in the same order per output element.
//
// Why k_q4_hcf sits at ~300 GB/s: on gfx906 every s_barrier (__syncthreads) and every agent fence first waits for all of
// the wave's outstanding loads (s_waitcnt vmcnt(0): the target has no barrier back-off), and vmcnt counts in issue order.
// k_q4_hcf issues the up weights first, so the norm, block_sum, the down dot and the grid barrier all wait for the
// whole 5 MB: load, then a serial chain of norm, dot, barrier, up.
//
// k_rshc_f, same grid (n_rg 12 blocks, all resident, 256 threads), wave roles fixed per wave (readfirstlane: uniform):
//   - loads in the order they are needed: the norm inputs and the up half's column values, the down weights, then the
//     up weights; inside the down half the waves sync through an LDS counter (lgkmcnt only), never s_barrier, so the
//     norm and the down dot wait only for their own loads while the up weights stream;
//   - wave 0 holds no up weights: it writes the partials, does the agent fence and the grid barrier (its fence and spin
//     wait for nothing but its own stores) while waves 1 .. 3 still receive up weights; wave 1 computes the gates of
//     streams 1 and 0 (stream 0's weights are issued right after its down dot), waves 2 and 3 their own stream;
//   - blocks without an up part (blockIdx >= E / 64) arrive at the grid barrier and leave without waiting.
// Every spin has a deadline (wall clock, 30 s) and counts a miss in err; the host aborts on a non-zero err.

__device__ unsigned long long g9_rshc_arrive[64];   // indexed by gridDim.x (at most 60); never reset, as k_q4_hcf's

static __device__ __forceinline__ void rshc_arrive(unsigned * cnt) {
    __asm__ volatile("" ::: "memory");
    if ((threadIdx.x & 63) == 0) __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    __asm__ volatile("" ::: "memory");
}
// wait until the LDS counter reaches target (the block's waves only; LDS operations of a wave execute in order)
static __device__ __forceinline__ void rshc_wait(unsigned * cnt, unsigned target, int * err, unsigned long long lim) {
    __asm__ volatile("" ::: "memory");
    const unsigned long long t0 = wall_clock64();
    while (__builtin_amdgcn_readfirstlane(__hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)) < target) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > lim) { if ((threadIdx.x & 63) == 0) atomicAdd(err, 1); break; }
    }
    __asm__ volatile("" ::: "memory");
}

struct RsHcLds {
    unsigned sb, gd;                   // down-half sync counter; grid barrier passed (wave 0 -> the others)
    float sh[4];
    block_q8_1 yq[Q4_E / 32];
    float red[4][64];
    block_q8_1 yl[Q4_RK / 32];
    float gs[Q4_HC][64];
};

// ROLE 0: wave 0 (no up weights; partials, grid barrier, final mix); 1: wave 1 (gates of streams 1 and 0); 2: waves 2, 3
template <bool UP, int ROLE>
static __device__ __forceinline__ void rshc_f_body(RsHcLds & L, const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, int n_rg, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w, float * __restrict__ part, int64_t ps,
        int NL, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int * err, unsigned long long lim,
        int wave) {
    constexpr int m = 3, ks = 4 * m;
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);
    constexpr int NS = ROLE == 0 ? 0 : ROLE == 1 ? 2 : 1;   // up streams of this wave (role 1: [0] = stream 1, [1] = stream 0)
    const int tid = threadIdx.x, lane = tid % 64;
    const int bx = blockIdx.x % n_rg, by = blockIdx.x / n_rg;
    const int s = by / m, p = by % m;
    const int c = blockIdx.x * 64 + lane;   // up column (UP blocks)
    // ---- 1. small loads first: the norm inputs (k_q4_hcdown's), then the up half's column values (k_q4_hcup's)
    const float * xr = R + (int64_t) s * Q4_E, * wr = w + (int64_t) s * Q4_E;
    const float4 * x4 = (const float4 *) xr + 2 * tid, * w4 = (const float4 *) wr + 2 * tid;
    const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
    float4 ba = make_float4(0.0f, 0.0f, 0.0f, 0.0f), bb = ba;
    float wi = 0.0f;
    if (bo) {
        const float4 * b4 = (const float4 *) bo + 2 * tid;
        ba = b4[0]; bb = b4[1];
        wi = 2.0f * (1.0f / (1.0f + expf(-inj[s])));
    }
    float ux[NS > 0 ? NS : 1], ub[NS > 0 ? NS : 1], uw[NS > 0 ? NS : 1], ui[NS > 0 ? NS : 1];
    if (UP) {
#pragma unroll
        for (int u = 0; u < NS; ++u) {
            const int su = ROLE == 1 ? 1 - u : wave;
            ux[u] = R[(int64_t) su * Q4_E + c];
            uw[u] = w[(int64_t) su * Q4_E + c];
            ub[u] = 0.0f; ui[u] = 0.0f;
            if (bo) { ub[u] = bo[c]; ui[u] = inj[su]; }
        }
    }
    // ---- 2. the down weights (k_q4_hcdown<3>'s superblocks of this wave)
    uint32_t wv[NI][17];
    {
        const uint8_t * base = Wd + (size_t) bx * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]);
        }
    }
    // ---- 3. the up weights of this wave's own stream (role 1: stream 1; stream 0 follows its down dot)
    uint32_t wu[NS > 0 ? NS : 1][Q4_RK / 64][17];
    if (UP && NS > 0) {
        const int su = ROLE == 1 ? 1 : wave;
        const uint8_t * base = Wu + (size_t) (su * (Q4_E / 64) + blockIdx.x) * rgu_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wu[0][j]);
    }
    // ---- 4. norm (k_q4_hcdown's per-thread code; block_sum<256>'s order: wave butterfly, then 0 + w0 + w1 + w2 + w3)
    float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    if (bo) {
        const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 64);
    if (lane == 0) L.sh[wave] = ss;
    rshc_arrive(&L.sb);
    rshc_wait(&L.sb, 4, err, lim);
    ss = 0.0f;
    for (int i = 0; i < 4; ++i) ss += L.sh[i];
    const float sc = rsqrtf(ss / Q4_E + eps);
    if (ROLE == 0 && bx == 0 && p == 0 && tid == 0) scb[s] = sc;
    {
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, L.yq, tid);
    }
    rshc_arrive(&L.sb);
    rshc_wait(&L.sb, 8, err, lim);
    // ---- 5. down dot, the wave sums in k_q4_hcdown's order
    {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_dot(wv[i], (const int *) (L.yq + 2 * js), acc);
        }
        L.red[wave][lane] = acc;
    }
    rshc_arrive(&L.sb);
    if (ROLE != 0) {
        if (!UP) return;
        if (ROLE == 1) {   // stream 0's up weights, in flight during the grid barrier
            const uint8_t * base = Wu + (size_t) (0 * (Q4_E / 64) + blockIdx.x) * rgu_bytes;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wu[NS > 1 ? 1 : 0][j]);
        }
        rshc_wait(&L.gd, 1, err, lim);
    } else {
        rshc_wait(&L.sb, 12, err, lim);
        {
            const float a = ((L.red[0][lane] + L.red[1][lane]) + L.red[2][lane]) + L.red[3][lane];
            const int row = bx * 64 + lane;
            if (row < NL) part[by * ps + row] = a;
        }
        // ---- grid barrier (k_q4_hcf's counting: each launch waits for the next multiple of its grid)
        __threadfence();
        if (!UP) {
            if (lane == 0) atomicAdd(&g9_rshc_arrive[gridDim.x], 1ull);
            return;
        }
        if (lane == 0) {
            const unsigned long long a = atomicAdd(&g9_rshc_arrive[gridDim.x], 1ull), G = gridDim.x, target = (a / G + 1) * G;
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(&g9_rshc_arrive[gridDim.x], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > lim) { atomicAdd(err, 1); break; }
            }
        }
        __builtin_amdgcn_buffer_wbinvl1();   // the partials and scb were written by other CUs
        __asm__ volatile("" ::: "memory");
        if (lane == 0) __hip_atomic_store(&L.gd, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    if (!UP) return;
    // (the cross-CU reads below are agent-scope atomic loads: no L1; wave 0 invalidated the CU's L1 above as k_q4_hcf does)
    // ---- 6. k_q4_hcup<12>'s block blockIdx.x, t = 0 (lo, silu, q8_1; gates; mix), every wave
    {
        const float * b = part;
        float pv[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = __hip_atomic_load(b + q * ps + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float vv = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(vv / (1.0f + expf(-vv)), L.yl, tid);
        if (inj_new && blockIdx.x == 0 && tid < Q4_HC) {
            float ci = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) ci += __hip_atomic_load(b + q * ps + Q4_RK + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            inj_new[tid] = ci * (1.0f / (float) Q4_HC);
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NS; ++u) {
        const int su = ROLE == 1 ? 1 - u : wave;
        float g = 0.0f;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[u][j], (const int *) (L.yl + 2 * j), g);
        float x = ux[u];
        if (bo) {
            const float wis = 2.0f * (1.0f / (1.0f + expf(-ui[u])));
            x += ub[u] * wis;
            R[(int64_t) su * Q4_E + c] = x;
        }
        const float xn = __hip_atomic_load(scb + su, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) * x * uw[u];
        L.gs[su][lane] = xn * (1.0f / (1.0f + expf(-g)));
    }
    __syncthreads();
    if (ROLE == 0) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += L.gs[k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[c] = a;
        q8_1_store_f(a, qo, c);
    }
}

__global__ void __launch_bounds__(256) k_rshc_f(const uint8_t * __restrict__ Wd, size_t rg_bytes, const uint8_t * __restrict__ Wu,
        size_t rgu_bytes, int n_rg, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        float * __restrict__ inj_new, const float * __restrict__ w, float * __restrict__ part, int64_t ps, int NL,
        float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int * err, unsigned long long lim) {
    __shared__ RsHcLds L;
    if (threadIdx.x == 0) { L.sb = 0u; L.gd = 0u; }
    __syncthreads();   // before any load is issued: costs no wait
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
#define RSHC_B(U_, R_) rshc_f_body<U_, R_>(L, Wd, rg_bytes, Wu, rgu_bytes, n_rg, R, bo, inj, inj_new, w, part, ps, NL, scb, eps, xo, qo, err, lim, wave)
    if (blockIdx.x < Q4_E / 64) {
        if (wave == 0) RSHC_B(true, 0); else if (wave == 1) RSHC_B(true, 1); else RSHC_B(true, 2);
    } else {
        if (wave == 0) RSHC_B(false, 0); else if (wave == 1) RSHC_B(false, 1); else RSHC_B(false, 2);
    }
#undef RSHC_B
}

// ---------------------------------------------------------------- the MTP mixer, NT = 2 .. 8 columns (k_hcfn<NT>, qwen4_mixn.inc)
// k_rshc_fn<NT>: G9_RS_HC_FN (default 1; 0: k_hcfn as in v2). Same grid (60 blocks: 5 down row groups x 12, all resident),
// same phases and every value k_hcfn's, in its order. What differs, for the reason given at the top of this file:
//   - the up weights are issued at the start (after the small norm inputs and the down weights, which are needed first),
//     not after the down dot, so they stream through the norm and the three grid barriers;
//   - waves sync through LDS counters, never s_barrier, until the up dot; wave 0 holds no up weights and does every grid
//     barrier and every global store the barriers publish (the norm's R and q8_1 row, staged in LDS by all waves; the
//     down partials), so its fences wait for nothing but those stores; wave 0 also loads the down dot's q8_1 slices for
//     all four waves (k_hcfn's waves load their own: behind the up weights here);
//   - one arrival counter per barrier (each block arrives once at each), so a block that need not wait just arrives:
//     barrier 2 is waited for by the lo blocks only, barrier 3 by the up blocks only; the rest leave early.
// NORM blocks (b < 4 NT) are all up blocks, lo blocks (b >= 60 - NT) none (NT <= 8).
__device__ unsigned long long g9_rshcn_arrive[3];

template <int NT> struct RsHcnLds {
    unsigned sb, f0;                   // all-wave sync counter; wave 0 -> the others (1: q8_1 slices in yl, 2: past the last barrier)
    float sh[4], scs[NT * Q4_HC];
    block_q8_1 yqs[Q4_E / 32];         // the norm's q8_1 row and x (NORM blocks), staged for wave 0's stores
    float xs[Q4_E];                    // phase 4: the columns' x, [t][stream][64]
    int yl[NT][4][(Q4_E / 64 + 11) / 12][18];
    float red[NT][4][64];
    int yg[NT * (Q4_RK / 32 * 9)];
    float gs[NT][Q4_HC][64];
};

// wave 0: publish this wave's stores, arrive at cnt; wait: until every block of the launch has arrived, then drop L1
static __device__ __forceinline__ void rshcn_gbar(unsigned long long * cnt, bool wait, int * err, unsigned long long lim) {
    __asm__ volatile("" ::: "memory");
    __threadfence();
    if ((threadIdx.x & 63) == 0) {
        if (!wait) atomicAdd(cnt, 1ull);
        else {
            const unsigned long long a = atomicAdd(cnt, 1ull), G = gridDim.x, target = (a / G + 1) * G;
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > lim) { atomicAdd(err, 1); break; }
            }
        }
    }
    if (wait) __builtin_amdgcn_buffer_wbinvl1();
    __asm__ volatile("" ::: "memory");
}
static __device__ __forceinline__ void rshcn_signal(unsigned * f, unsigned v) {
    __asm__ volatile("" ::: "memory");
    if ((threadIdx.x & 63) == 0) __hip_atomic_store(f, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    __asm__ volatile("" ::: "memory");
}

template <int NT, bool UP, int ROLE>
static __device__ __forceinline__ void rshc_fn_body(RsHcnLds<NT> & L, const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        float * __restrict__ inj_new, const float * __restrict__ w, block_q8_1 * yq, float * part, int64_t ps, int NL, float * scb, float eps,
        block_q8_1 * yl8, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int * err, unsigned long long lim, int wave) {
    constexpr int m = 3, ks = 12, NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m), NY = Q4_RK / 32 * 9;
    constexpr int NS = ROLE == 0 ? 0 : ROLE == 1 ? 2 : 1;   // up streams of this wave (role 1: [0] = stream 1, [1] = stream 0)
    const int tid = threadIdx.x, lane = tid % 64, b = blockIdx.x;
    const int bx = b % 5, by = b / 5, s = by / m, p = by % m;
    const bool norm = UP && b < NT * Q4_HC, lo_b = !UP && b >= 60 - NT;
    const int c = b * 64 + lane;   // up column (UP blocks)
    unsigned nsb = 0;
    // ---- loads: the norm inputs (NORM blocks), the up columns' w, the down weights, the up weights of this wave's stream
    const int tn = b / Q4_HC, cn = b % Q4_HC;
    float4 xa = make_float4(0.0f, 0.0f, 0.0f, 0.0f), xb = xa, wa = xa, wb = xa, ba = xa, bb = xa;
    float wi = 0.0f;
    if (norm) {
        const float4 * x4 = (const float4 *) (R + ((int64_t) tn * Q4_HC + cn) * Q4_E) + 2 * tid;
        const float4 * w4 = (const float4 *) (w + (int64_t) cn * Q4_E) + 2 * tid;
        wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[tn * Q4_HC + cn]))) : 0.0f;
        xa = x4[0]; xb = x4[1]; wa = w4[0]; wb = w4[1];
        if (bo) { const float4 * b4 = (const float4 *) (bo + (int64_t) tn * Q4_E) + 2 * tid; ba = b4[0]; bb = b4[1]; }
    }
    float uwc[NS > 0 ? NS : 1];
    if (UP) {
#pragma unroll
        for (int u = 0; u < NS; ++u) uwc[u] = w[(int64_t) (ROLE == 1 ? 1 - u : wave) * Q4_E + c];
    }
    uint32_t wv[NI][17];
    {
        const uint8_t * base = Wd + (size_t) bx * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) { const int js = p * 4 + wave + i * 4 * m; if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]); }
    }
    uint32_t wu[NS > 0 ? NS : 1][Q4_RK / 64][17];
    if (UP && NS > 0) {
        const uint8_t * bu = Wu + (size_t) ((ROLE == 1 ? 1 : wave) * (Q4_E / 64) + b) * rgu_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(bu + (size_t) j * 17 * 256, lane, wu[0][j]);
    }
    // ---- phase 1 (NORM blocks): norm + q8_1 of stream cn of column tn (block_sum<256>'s order), staged in LDS
    if (norm) {
        float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        if (bo) {
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
#pragma unroll
            for (int k = 0; k < 8; ++k) L.xs[8 * tid + k] = v[k];
        }
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 64);
        if (lane == 0) L.sh[wave] = ss;
        nsb += 4; rshc_arrive(&L.sb); rshc_wait(&L.sb, nsb, err, lim);
        ss = 0.0f;
        for (int i = 0; i < 4; ++i) ss += L.sh[i];
        const float sc = rsqrtf(ss / Q4_E + eps);
        if (ROLE == 0 && tid == 0) scb[tn * Q4_HC + cn] = sc;
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, L.yqs, tid);
        nsb += 4; rshc_arrive(&L.sb);
        if (ROLE == 0) {
            rshc_wait(&L.sb, nsb, err, lim);
            int * dq = (int *) (yq + ((int64_t) tn * Q4_HC + cn) * (Q4_E / 32));
            const int * sq = (const int *) L.yqs;
            for (int k = lane; k < Q4_E / 32 * 9; k += 64) dq[k] = sq[k];
            if (bo) {
                float4 * dx = (float4 *) (R + ((int64_t) tn * Q4_HC + cn) * Q4_E);
                for (int k = lane; k < Q4_E / 4; k += 64) dx[k] = make_float4(L.xs[4 * k], L.xs[4 * k + 1], L.xs[4 * k + 2], L.xs[4 * k + 3]);
            }
        }
    }
    // ---- barrier 1; wave 0 loads the q8_1 slices of all four waves (k_hcfn's per-wave copy)
    if (ROLE == 0) {
        rshcn_gbar(&g9_rshcn_arrive[0], true, err, lim);
        for (int w4 = 0; w4 < 4; ++w4)
            for (int k = lane; k < NT * NI * 18; k += 64) {
                const int t = k / (NI * 18), i = k / 18 % NI, js = p * 4 + w4 + i * 4 * m;
                if (js < NSB) L.yl[t][w4][i][k % 18] = ((const int *) (yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32) + 2 * js))[k % 18];
            }
        rshcn_signal(&L.f0, 1u);
    } else rshc_wait(&L.f0, 1u, err, lim);
    // ---- phase 2: down, split-K 12, for all NT columns
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NI; ++i) if (p * 4 + wave + i * 4 * m < NSB) q8v4_dot(wv[i], L.yl[t][wave][i], acc);
        L.red[t][wave][lane] = acc;
    }
    nsb += 4; rshc_arrive(&L.sb);
    if (ROLE != 0) {
        if (UP) {
            if (ROLE == 1) {   // stream 0's up weights
                const uint8_t * bu = Wu + (size_t) (0 * (Q4_E / 64) + b) * rgu_bytes;
#pragma unroll
                for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(bu + (size_t) j * 17 * 256, lane, wu[NS > 1 ? 1 : 0][j]);
            }
        } else if (!lo_b) return;
        rshc_wait(&L.f0, 2u, err, lim);
        if (!UP) __builtin_amdgcn_buffer_wbinvl1();   // no up weights in flight here
    } else {
        rshc_wait(&L.sb, nsb, err, lim);
        const int row = bx * 64 + lane;
        if (row < NL)
            for (int t = 0; t < NT; ++t) part[by * ps + (int64_t) t * NL + row] = ((L.red[t][0][lane] + L.red[t][1][lane]) + L.red[t][2][lane]) + L.red[t][3][lane];
        if (UP) {
            rshcn_gbar(&g9_rshcn_arrive[1], false, err, lim);
            rshcn_gbar(&g9_rshcn_arrive[2], true, err, lim);
        } else if (!lo_b) {
            rshcn_gbar(&g9_rshcn_arrive[1], false, err, lim);
            rshcn_gbar(&g9_rshcn_arrive[2], false, err, lim);
            return;
        } else rshcn_gbar(&g9_rshcn_arrive[1], true, err, lim);
        rshcn_signal(&L.f0, 2u);
    }
    if (!UP) {
        // ---- phase 3 (lo blocks): column t's partial sums, silu, q8_1 and the new inject (k_hcfn's lo)
        const int t = 59 - b;
        const float * q0 = part + (int64_t) t * NL;
        float pv[ks], pi[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = q0[q * ps + tid];
        const bool in = tid < Q4_HC;
        if (in) {
#pragma unroll
            for (int q = 0; q < ks; ++q) pi[q] = q0[q * ps + Q4_RK + tid];
        }
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float vv = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(vv / (1.0f + expf(-vv)), yl8 + t * (Q4_RK / 32), tid);
        if (in) {
            float e = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) e += pi[q];
            inj_new[t * Q4_HC + tid] = e * (1.0f / (float) Q4_HC);
        }
        __threadfence();   // this wave's stores (nothing else in flight in a block without up weights)
        nsb += 4; rshc_arrive(&L.sb);
        if (ROLE == 0) { rshc_wait(&L.sb, nsb, err, lim); rshcn_gbar(&g9_rshcn_arrive[2], false, err, lim); }
        return;
    }
    // ---- phase 4 (up blocks): gates of every column, mix (k_hcfn's; cross-CU reads as agent-scope atomic loads)
    for (int k = tid; k < NT * NY; k += 256) L.yg[k] = __hip_atomic_load((int *) yl8 + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    // the columns' sc and x through LDS (L.xs is free again: NT hc 64 <= E), so the gate loop holds only the up weights
#pragma unroll
    for (int u = 0; u < NS; ++u) {
        const int su = ROLE == 1 ? 1 - u : wave;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            L.xs[(t * Q4_HC + su) * 64 + lane] = __hip_atomic_load(R + ((int64_t) t * Q4_HC + su) * Q4_E + c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (lane < NT) L.scs[lane * Q4_HC + su] = __hip_atomic_load(scb + lane * Q4_HC + su, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NS; ++u) {
        const int su = ROLE == 1 ? 1 - u : wave;
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            float g = 0.0f;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[u][j], L.yg + t * NY + j * 18, g);
            const float xn = L.scs[t * Q4_HC + su] * L.xs[(t * Q4_HC + su) * 64 + lane] * uwc[u];
            L.gs[t][su][lane] = xn * (1.0f / (1.0f + expf(-g)));
        }
    }
    __syncthreads();
    for (int t = wave; t < NT; t += 4) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += L.gs[t][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[(int64_t) t * Q4_E + c] = a;
        q8_1_store_f(a, qo + (int64_t) t * (Q4_E / 32), c);
    }
}

template <int NT> __global__ void __launch_bounds__(256) k_rshc_fn(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        float * __restrict__ inj_new, const float * __restrict__ w, block_q8_1 * yq, float * part, int64_t ps, int NL, float * scb, float eps,
        block_q8_1 * yl8, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int * err, unsigned long long lim) {
    static_assert(NT >= 2 && NT * Q4_HC <= Q4_E / 64 && 60 - NT >= Q4_E / 64, "k_rshc_fn: NORM blocks must be up blocks, lo blocks not");
    __shared__ RsHcnLds<NT> L;
    if (threadIdx.x == 0) { L.sb = 0u; L.f0 = 0u; }
    __syncthreads();   // before any load is issued: costs no wait
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
#define RSHCN_B(U_, R_) rshc_fn_body<NT, U_, R_>(L, Wd, rg_bytes, Wu, rgu_bytes, R, bo, inj, inj_new, w, yq, part, ps, NL, scb, eps, yl8, xo, qo, err, lim, wave)
    if (blockIdx.x < Q4_E / 64) {
        if (wave == 0) RSHCN_B(true, 0); else if (wave == 1) RSHCN_B(true, 1); else RSHCN_B(true, 2);
    } else {
        if (wave == 0) RSHCN_B(false, 0); else if (wave == 1) RSHCN_B(false, 1); else RSHCN_B(false, 2);
    }
#undef RSHCN_B
}

// ---------------------------------------------------------------- host
static bool rs_hc_on() { static const bool on = getenv("G9_RS_HC") && atoi(getenv("G9_RS_HC")) != 0; return on; }
static bool rs_hc_fn_on() { static const bool on = getenv("G9_RS_HC_FN") && atoi(getenv("G9_RS_HC_FN")) != 0; return on; }

// the current device's spin deadline and miss counter (pinned host int, 30 s of wall clock); aborts on an earlier miss
static bool rs_hc_dev(int *& derr_out, unsigned long long & lim_out) {
    static std::mutex mu;
    static int * herr = nullptr;
    static int * derr[64] = {};
    static unsigned long long lim[64] = {};
    int dev = 0;
    G9_CK(hipGetDevice(&dev));
    if (dev < 0 || dev >= 64) return false;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (!herr) {
            G9_CK(hipHostMalloc((void **) &herr, 64, hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped));
            *(volatile int *) herr = 0;
        }
        if (!derr[dev]) {
            G9_CK(hipHostGetDevicePointer((void **) &derr[dev], herr, 0));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
            lim[dev] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;   // 30 s
        }
    }
    if (*(volatile int *) herr) {
        fprintf(stderr, "g9: hc mixer (G9_RS_HC / G9_RS_HC_FN): a barrier waited 30 s (%d misses): not all 60 blocks resident? "
                        "=0 runs v2's k_q4_hcf / k_hcfn\n", *(volatile int *) herr);
        abort();
    }
    derr_out = derr[dev]; lim_out = lim[dev];
    return true;
}

// k_rshc_f in place of k_q4_hcf<3> (same arguments, same conditions at the call); false: G9_RS_HC=0, the caller runs k_q4_hcf
static bool rs_hc_f(const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes, int n_rg, float * R, const float * bo,
        const float * inj, float * inj_new, const float * w, float * part, int64_t ps, int NL, float * scb, float eps, float * xo,
        block_q8_1 * qo, hipStream_t st) {
    if (!rs_hc_on()) return false;
    int * derr = nullptr; unsigned long long lim = 0;
    if (!rs_hc_dev(derr, lim)) return false;
    k_rshc_f<<<dim3((unsigned) n_rg * 12), 256, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, n_rg, R, bo, inj, inj_new, w, part, ps, NL, scb, eps,
                                                         xo, qo, derr, lim);
    return true;
}

// k_rshc_fn<nt> in place of k_hcfn<nt> (same arguments, same conditions at the call: 60 blocks, n_rg 5); false: G9_RS_HC_FN=0
static bool rs_hc_fn(int nt, const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes, float * R, const float * bo,
        const float * inj, float * inj_new, const float * w, block_q8_1 * yq, float * part, int64_t ps, int NL, float * scb, float eps,
        block_q8_1 * yl8, float * xo, block_q8_1 * qo, hipStream_t st) {
    if (!rs_hc_fn_on() || nt < 2 || nt > 8) return false;
    int * derr = nullptr; unsigned long long lim = 0;
    if (!rs_hc_dev(derr, lim)) return false;
#define RSHCN_L(N_) case N_: k_rshc_fn<N_><<<60, 256, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, R, bo, inj, inj_new, w, yq, part, ps, NL, scb, eps, \
                                                               yl8, xo, qo, derr, lim); break;
    switch (nt) { RSHCN_L(2) RSHCN_L(3) RSHCN_L(4) RSHCN_L(5) RSHCN_L(6) RSHCN_L(7) default: RSHCN_L(8) }
#undef RSHCN_L
    return true;
}
