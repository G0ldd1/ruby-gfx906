// All-Q6_K decode. Only the matvecs use mv.hip's contraction policy.
// The router, SwiGLU, quantizer and final weighted sum keep the model TU's.

// k_router_f32 gives lane l elements l + 64*j, unlike the float4 routers.
// The last block of each column routes it, using the same two counter banks
// as k_q4_router. No block waits for an unscheduled producer.
__global__ void __launch_bounds__(256, 4) k_q6x_router(const float * __restrict__ W, const float * __restrict__ x,
        int N, float * lg, float scale, const float * __restrict__ ws, int * __restrict__ ids,
        float * __restrict__ wts, float * __restrict__ sg, int cb) {
    const int t = blockIdx.x, e = threadIdx.x, lane = e % 64, n = blockIdx.y * 4 + e / 64;
    x += t * Q4_E;
    lg += t * N;
    if (n < N) {
        float a = 0.0f;
#pragma unroll 8
        for (int k = lane; k < Q4_E; k += 64) a += W[n * Q4_E + k] * x[k];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
        if (lane == 0) lg[n] = a;
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(&q4_route_cnt[cb + t], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (e == 0) q4_route_cnt[cb + t] = 0;

    // k_moe_route2 softmax and shared gate. Rank the rounded probabilities
    // as in k_moe_route, breaking ties by lower expert id, then sum in rank order.
    __shared__ float sh[4], keys[256], pw[8];
    const float l = e < N ? __hip_atomic_load(lg + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
    const float mx = block_max<256>(l, sh);
    const float ex = e < N ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / block_sum<256>(ex, sh));
    keys[e] = p;
    __syncthreads();
    if (e < N) {
        int rank = 0;
#pragma unroll 8
        for (int j = 0; j < N; ++j) rank += j < e ? !(keys[j] < p) : keys[j] > p;
        if (rank < 8) { ids[t * 8 + rank] = e; pw[rank] = p; }
    }
    __syncthreads();
    if (e < 8) {
        float s = 0.0f;
        for (int j = 0; j < 8; ++j) s += pw[j];
        wts[t * 8 + e] = pw[e] / fmaxf(s, 6.103515625e-5f) * scale;
    }
    if (ws) {
        float d = 0.0f;
        for (int i = e; i < Q4_E; i += 256) d += ws[i] * x[i];
        d = block_sum<256>(d, sh);
        if (e == 0) sg[t] = 1.0f / (1.0f + expf(-d));
    }
}

static void q6x_router(int nt, const float * W, const float * x, int N, float * lg, float scale, const float * ws,
        int * ids, float * wts, float * sg, int cb, hipStream_t st) {
    k_q6x_router<<<dim3(nt, (N + 3) / 4), 256, 0, st>>>(W, x, N, lg, scale, ws, ids, wts, sg, cb);
}

// Materialize each product in a VGPR before the add, even with a compiler
// mode that contracts across statements or ignores the local FP pragma.
static __device__ __forceinline__ float q6x_product(float a, float b) {
    float p = a * b;
    asm("" : "+v"(p));
    return p;
}

// Half of block_dot<Q6_K>. Continue the same accumulator into the next
// 128 values. In iqs order ggml pairs q8 blocks (0,2), then (1,3).
template <bool Cached>
static __device__ __forceinline__ void q6x_128(const uint32_t * w, uint32_t sc0, uint32_t sc1,
        const int * y, float d, float & acc) {
#pragma clang fp contract(off)
    const uint32_t sc[2] = {sc0, sc1};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int b = g + 2 * i;
                int dot = 0;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int q = (int) q4_r11_code<GGML_TYPE_Q6_K>(w + 6 * b, k + j);
                    const int u = y[9 * b + 1 + k + j];
                    dot = __builtin_amdgcn_sdot4(q, u, dot, false);
                    dot = __builtin_amdgcn_sdot4((int) 0xe0e0e0e0u, u, dot, false);
                }
                const int scale = (int8_t) q4rd8(sc, 2 * b + k / 4);
                sumf += q6x_product(q8_h2f(y[9 * b] & 0xffffu), (float) (dot * scale));
            }
            acc += q6x_product(d, sumf);
            // Limit live activation reads to two eight-value groups per q8 block.
            if constexpr (!Cached) if (k == 2 || k == 6) __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// R11 words 0..47, 53..100 are codes. Stream 24 at a time, keeping
// the three words crossing a quad boundary for the next window.
template <bool Cached>
static __device__ __forceinline__ float2 q6x_pair(const uint8_t * sb, int lane, const int * y) {
    uint32_t mid[8];  // 48..55: scales A, dA|dB, first three words of B
    q4_r11_load<Cached>(sb + 12 * 1024, lane, mid);
    const float da = q8_h2f(mid[4] & 0xffffu), db = q8_h2f(mid[4] >> 16);
    float a = 0.0f, b = 0.0f;
#pragma unroll 1
    for (int c = 0; c < 2; ++c) {
        uint32_t w[24];
        q4_r11_load<Cached>(sb + c * 6 * 1024, lane, w);
        q6x_128<Cached>(w, c ? mid[2] : mid[0], c ? mid[3] : mid[1], y + c * 36, da, a);
    }
    uint32_t end[5], p[24], q[20], w[24];
    q4_r11_load<Cached>(sb + 25 * 1024, lane, end);  // 100..104, including the v4 tail
    q4_r11_load<Cached>(sb + 14 * 1024, lane, p);    // 56..79
#pragma unroll
    for (int j = 0; j < 24; ++j) w[j] = j < 3 ? mid[5 + j] : p[j - 3];
    q6x_128<Cached>(w, end[1], end[2], y + 72, db, b);
    q4_r11_load<Cached>(sb + 20 * 1024, lane, q);    // 80..99
#pragma unroll
    for (int j = 0; j < 23; ++j) w[j] = j < 3 ? p[21 + j] : q[j - 3];
    w[23] = end[0];
    q6x_128<Cached>(w, end[3], end[4], y + 108, db, b);
    return make_float2(a, b);
}

// Fast<Q8_0>::block, including the separate four-term sum per 32 weights.
template <bool Cached, int Count>
static __device__ __forceinline__ float q6x_shared(const uint8_t * base, int lane, const int * y, int wave) {
#pragma clang fp contract(off)
    float acc = 0.0f;
#pragma unroll 1
    for (int sb = wave; sb < Count; sb += 8) {
        uint32_t w[17];
        q4_r11_load<Cached>(base + sb * 17 * 256, lane, w);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int * u = y + (sb * 2 + b) * 9;
            const float dw = q8_h2f(q4rd16(w, 34 * b)), dy = q8_h2f(u[0] & 0xffffu);
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int off = 34 * b + 2 + 8 * h;
                int dot = __builtin_amdgcn_sdot4((int) q4rd32(w, off), u[1 + 2 * h], 0, false);
                dot = __builtin_amdgcn_sdot4((int) q4rd32(w, off + 4), u[2 + 2 * h], dot, false);
                s += q6x_product(dw * dy, (float) dot);
            }
            acc += s;
        }
    }
    return acc;
}

static __device__ __forceinline__ float q6x_reduce(const float (&p)[8][64], int lane, bool shared) {
    float s = 0.0f;
    if (shared) {
#pragma unroll
        for (int w = 0; w < 8; ++w) s += p[w][lane];
    } else {
        // ids_waves == 3. Wave zero takes sb 0 then 3 without an intervening reduction.
        float w0 = 0.0f;
        w0 += p[0][lane]; w0 += p[1][lane]; w0 += p[6][lane]; w0 += p[7][lane];
        s += w0;
        s += (0.0f + p[2][lane]) + p[3][lane];
        s += (0.0f + p[4][lane]) + p[5][lane];
    }
    return s;
}

template <bool Cached>
__global__ void __launch_bounds__(512, 4) k_q6x_gu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    const int t = Cached ? blockIdx.x : 0, r = Cached ? blockIdx.z : blockIdx.x;
    const int rank = (int) blockIdx.y - (Cached ? 1 : 0);
    const bool shared = Cached ? rank < 0 : rank == 8;
    const int z = shared ? t : t * 8 + rank;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[64 * 9];
    __shared__ float part[2][8][64];
    const int * src = (const int *) (y + t * 64);
    yi[tid] = src[tid];
    if (tid < 64) yi[512 + tid] = src[512 + tid];
    __syncthreads();

    if (shared) {
#pragma unroll 1
        for (int up = 0; up < 2; ++up)
            part[up][wave][lane] = q6x_shared<Cached, 32>((up ? Su : Sg) + r * srg_bytes, lane, yi, wave);
    } else {
        const int sb = wave % 4, up = wave / 4;
        const size_t off = (size_t) ids[z] * mat_bytes + r * rg_bytes + sb * 105 * 256;
        const float2 ab = q6x_pair<Cached>((up ? Wu : Wg) + off, lane, yi + sb * 144);
        part[up][2 * sb][lane] = ab.x;
        part[up][2 * sb + 1][lane] = ab.y;
    }
    __syncthreads();
    if (wave == 0) {
        const float g = q6x_reduce(part[0], lane, shared), u = q6x_reduce(part[1], lane, shared);
        q8_1_store_f((g / (1.0f + expf(-g))) * u, (shared ? shq : hq) + z * 16, r * 64 + lane);
    }
}

// Wave k owns routed rank k and superblock k of the shared projection.
template <bool Cached>
__global__ void __launch_bounds__(512, Cached ? 2 : 4) k_q6x_down(const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ ids, const float * __restrict__ wts, const float * __restrict__ sg,
        const block_q8_1 * __restrict__ hq, const uint8_t * __restrict__ Sd, size_t srg_bytes,
        const block_q8_1 * __restrict__ shq, float * __restrict__ out) {
    const int t = Cached ? blockIdx.x : 0, r = Cached ? blockIdx.y : blockIdx.x;
    const int tid = threadIdx.x, k = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[9 * 144];
    __shared__ float dn[8][64], sh[8][64];
    const int * src = (const int *) (hq + t * 8 * 16), * ss = (const int *) (shq + t * 16);
    for (int i = tid; i < 9 * 144; i += 512) yi[i] = i < 8 * 144 ? src[i] : ss[i - 8 * 144];
    const int expert = __builtin_amdgcn_readfirstlane(ids[t * 8 + k]);
    __syncthreads();

    const float2 ab = q6x_pair<Cached>(Wd + (size_t) expert * mat_bytes + r * rg_bytes, lane, yi + k * 144);
    dn[k][lane] = 0.0f + ((0.0f + ab.x) + ab.y);
    sh[k][lane] = q6x_shared<Cached, 8>(Sd + r * srg_bytes, lane, yi + 8 * 144, k);
    __syncthreads();
    if (k == 0) {
        float a = 0.0f, s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a += wts[8 * t + j] * dn[j][lane];
            s += sh[j][lane];
        }
        out[t * Q4_E + r * 64 + lane] = a + s * sg[t];
    }
}

static void q6x_moe(int nt, const DevMat & Wg, const DevMat & Wu, const DevMat & Wd, const DevMat & Sg,
        const DevMat & Su, const DevMat & Sd, const int * ids, const float * wts, const float * sg, const block_q8_1 * y,
        block_q8_1 * hq, block_q8_1 * shq, float * out, hipStream_t st) {
    auto * gu = nt > 1 ? k_q6x_gu<true> : k_q6x_gu<false>;
    auto * dn = nt > 1 ? k_q6x_down<true> : k_q6x_down<false>;
    const dim3 gg = nt > 1 ? dim3(nt, 9, 8) : dim3(8, 9);
    const dim3 gd = nt > 1 ? dim3(nt, 32) : dim3(32);
    gu<<<gg, 512, 0, st>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y,
                           Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq);
    dn<<<gd, 512, 0, st>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq,
                           Sd.mat(0), Sd.L.rg_bytes, shq, out);
}
