// Q4_K gate, up and down experts in layer_moe's own rounding (Agnes 3.1 Flash, G9_Q4_DOWN4), as qwen4_q6x.inc does for
// Q6_K: the router of k_router_f32, vec_dot_q4_K_q8_1's sixteen partial sums a superblock, 3 waves for gate / up, 2 for down.
template <bool Packed>
__global__ void __launch_bounds__(256, 4) k_q4x_router(const void * __restrict__ W, const float * __restrict__ x,
        int N, float * lg, float scale, const float * __restrict__ ws, int * __restrict__ ids,
        float * __restrict__ wts, float * __restrict__ sg) {
    const int t = blockIdx.x, e = threadIdx.x, lane = e % 64, n = blockIdx.y * 4 + e / 64;
    x += t * Q4_E;
    lg += t * N;
    if (n < N) {
        float a = 0.0f;
#pragma unroll 8
        for (int k = lane; k < Q4_E; k += 64) a += q4_router_weight<Packed>(W, int64_t(n) * Q4_E + k) * x[k];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
        if (lane == 0) lg[n] = a;
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(&q4_route_cnt[t], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (e == 0) q4_route_cnt[t] = 0;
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

// One superblock: block_dot<Q4_K> in iqs order. ys: the byte sums of y's words j and j + 4, four a q8_1 block (null: made here).
template <bool Cached>
static __device__ __forceinline__ float q4x_sb(const uint8_t * sb, int lane, const int * y, const int * ys) {
#pragma clang fp contract(off)
    uint32_t w[36];
    q4_r11_load<Cached>(sb, lane, w);
    const float d = q8_h2f(w[0] & 0xffffu), dm = q8_h2f(w[0] >> 16);
    float s = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int sc[2], mn[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int ib = 2 * p + i;
            sc[i] = q4_r11_field(w, 2 * ib); mn[i] = q4_r11_field(w, 2 * ib + 1);
            d8[i] = q8_h2f((uint32_t) y[9 * ib] & 0xffffu);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sd = 0.0f, sm = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ib = 2 * p + i, u0 = y[9 * ib + 1 + j], u1 = y[9 * ib + 5 + j];
                const uint32_t * q = w + 4 + 4 * ib;
                int dot = __builtin_amdgcn_sdot4((int) q4_r11_code<GGML_TYPE_Q4_K>(q, j), u0, 0, false);
                dot = __builtin_amdgcn_sdot4((int) q4_r11_code<GGML_TYPE_Q4_K>(q, j + 4), u1, dot, false);
                const int sum = ys ? ys[4 * ib + j] : __builtin_amdgcn_sdot4(0x01010101, u1, __builtin_amdgcn_sdot4(0x01010101, u0, 0, false), false);
                sd += q6x_product(d8[i], (float) (dot * sc[i]));
                sm += q6x_product(d8[i], (float) (sum * mn[i]));
            }
            s += q6x_product(d, sd) - q6x_product(dm, sm);
        }
    }
    return s;
}

template <bool Cached>
__global__ void __launch_bounds__(512, 4) k_q4x_gu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    const int t = Cached ? blockIdx.x : 0, r = Cached ? blockIdx.z : blockIdx.x;
    const int rank = (int) blockIdx.y - (Cached ? 1 : 0);
    const bool shared = Cached ? rank < 0 : rank == 8;
    const int z = shared ? t : t * 8 + rank;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[64 * 9], ys[64 * 4];
    __shared__ float part[2][8][64];
    const int * src = (const int *) (y + t * 64);
    const int b = tid / 8, j = tid % 8, q = src[9 * b + 1 + j];
    yi[9 * b + 1 + j] = q;
    if (tid < 64) yi[9 * tid] = src[9 * tid];
    int sum = __builtin_amdgcn_sdot4(0x01010101, q, 0, false);
    sum += __shfl_xor(sum, 4, 64);
    if (j < 4) ys[4 * b + j] = sum;
    __syncthreads();

#pragma unroll 1
    for (int up = 0; up < 2; ++up) {
        part[up][wave][lane] = shared ? q6x_shared<Cached, 32>((up ? Su : Sg) + r * srg_bytes, lane, yi, wave)
            : q4x_sb<Cached>((up ? Wu : Wg) + (size_t) ids[z] * mat_bytes + r * rg_bytes + wave * 36 * 256, lane, yi + wave * 72, ys + wave * 32);
    }
    __syncthreads();
    if (wave == 0) {
        float v[2];
#pragma unroll
        for (int up = 0; up < 2; ++up) {
            float s = 0.0f;
            if (shared) {
#pragma unroll
                for (int k = 0; k < 8; ++k) s += part[up][k][lane];
            } else {
#pragma unroll
                for (int k = 0; k < 3; ++k) {   // ids_waves == 3: wave k adds superblocks k, k + 3, k + 6
                    float a = 0.0f;
#pragma unroll
                    for (int i = k; i < 8; i += 3) a += part[up][i][lane];
                    s += a;
                }
            }
            v[up] = s;
        }
        q8_1_store_f((v[0] / (1.0f + expf(-v[0]))) * v[1], (shared ? shq : hq) + z * 16, r * 64 + lane);
    }
}

// Wave k owns routed rank k and superblock k of the shared projection.
template <bool Cached>
__global__ void __launch_bounds__(512, 4) k_q4x_down(const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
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

    const uint8_t * w = Wd + (size_t) expert * mat_bytes + r * rg_bytes;
    float p[2];
#pragma unroll 1
    for (int i = 0; i < 2; ++i) p[i] = q4x_sb<Cached>(w + i * 36 * 256, lane, yi + k * 144 + i * 72, nullptr);
    dn[k][lane] = (0.0f + (0.0f + p[0])) + (0.0f + p[1]);   // ids_waves == 2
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

static void q4x_router(int nt, const void * W, bool packed, const float * x, int N, float * lg, float scale, const float * ws,
        int * ids, float * wts, float * sg, hipStream_t st) {
    auto * k = packed ? k_q4x_router<true> : k_q4x_router<false>;
    k<<<dim3(nt, (N + 3) / 4), 256, 0, st>>>(W, x, N, lg, scale, ws, ids, wts, sg);
}

static void q4x_moe(int nt, const DevMat & Wg, const DevMat & Wu, const DevMat & Wd, const DevMat & Sg,
        const DevMat & Su, const DevMat & Sd, const int * ids, const float * wts, const float * sg, const block_q8_1 * y,
        block_q8_1 * hq, block_q8_1 * shq, float * out, hipStream_t st) {
    auto * gu = nt > 1 ? k_q4x_gu<true> : k_q4x_gu<false>;
    auto * dn = nt > 1 ? k_q4x_down<true> : k_q4x_down<false>;
    gu<<<nt > 1 ? dim3(nt, 9, 8) : dim3(8, 9), 512, 0, st>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y,
                                                             Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq);
    dn<<<nt > 1 ? dim3(nt, 32) : dim3(32), 512, 0, st>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq,
                                                         Sd.mat(0), Sd.L.rg_bytes, shq, out);
}
