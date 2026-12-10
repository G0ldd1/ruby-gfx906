// q4-slotsmax: kernels for decode_batch with B > 1 columns (included at the end of qwen4.inc, after qwen4_dec.inc). Each
// column's arithmetic is the one-column kernel's (the same sums in the same order), so every slot keeps the tokens and
// logits it gets alone (g9-gen --batch checks it). The B = 1 kernels are not touched.

// set while q4_decode_batch runs a step: the B > 1 kernels below apply to it only (forward_n / MTP verify keep theirs)
static bool g_q4_slots = false;

// ---------------------------------------------------------------- router + route, the weights read once for all columns
// k_q4_router runs grid (65, nt): every column's blocks read the 2.1 MB of router weights again (B = 8: 41 us a call vs
// 17.7 at B = 1). k_q4_router_b, grid nrb + nt: blocks 0 .. nrb - 1 take 4 rows each (a wave a row) for every column, the
// row's 8 float4 loads once; blocks nrb + t wait for them (all blocks are resident: 256 threads, few registers, < 80 blocks)
// and run k_q4_router's route for column t. Counters: [0] row blocks done, [1] route blocks past the wait (the last one
// resets both; the next launch is stream-ordered after this one).
__device__ unsigned int q4_rb_cnt[2];

__global__ void __launch_bounds__(256) k_q4_router_b(const float * __restrict__ W, const float * __restrict__ x, int N, float * lg, int K,
        float scale, const float * __restrict__ ws, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg, int nrb, int nt) {
    if ((int) blockIdx.x < nrb) {
        const int n = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64;
        const float * wr = n < N ? W + (int64_t) n * Q4_E : (n == N ? ws : nullptr);
        if (wr) {
            const float4 * w4 = (const float4 *) wr;
            float4 a4[Q4_E / 256];
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) a4[k] = w4[k * 64 + l];
            for (int t = 0; t < nt; ++t) {
                const float4 * x4 = (const float4 *) (x + (int64_t) t * Q4_E);
                float4 b4[Q4_E / 256];
#pragma unroll
                for (int k = 0; k < Q4_E / 256; ++k) b4[k] = x4[k * 64 + l];
                float a = 0.0f;
#pragma unroll
                for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
#pragma unroll
                for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
                if (l == 0) {
                    if (n < N) lg[(int64_t) t * N + n] = a;
                    else sg[t] = 1.0f / (1.0f + expf(-a));
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(&q4_rb_cnt[0], 1u);
        return;
    }
    const int t = blockIdx.x - nrb;
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(&q4_rb_cnt[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) nrb) __builtin_amdgcn_s_sleep(1);
        if (atomicAdd(&q4_rb_cnt[1], 1u) == (unsigned) nt - 1) { atomicExch(&q4_rb_cnt[1], 0u); atomicExch(&q4_rb_cnt[0], 0u); }
    }
    __syncthreads();
    __threadfence();
    // k_q4_router's route for column t (copied: the same operations in the same order)
    __shared__ float sh[4];
    const int e = threadIdx.x;
    const float * lgt = lg + (int64_t) t * N;
    ids += t * K; wts += t * K;
    const float l = e < N ? __hip_atomic_load(lgt + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
    const float mx = block_max<256>(l, sh);
    const float ex = e < N ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / block_sum<256>(ex, sh));
    __shared__ float pv[256];
    pv[e] = e < N ? p : -INFINITY;
    __syncthreads();
    if (e < 64) {
        float kv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = pv[e + 64 * j];
        int myid = 0; float myw = 0.0f, s = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = kv[0]; int bj = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
            float m = bv;
            m = fmaxf(m, __int_as_float(q4_dppi<0xB1>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x4E>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x141>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x140>(__float_as_int(m))));
            const int mi = __float_as_int(m);
            const float mx2 = fmaxf(fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 0)), __int_as_float(__builtin_amdgcn_readlane(mi, 16))),
                                    fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 32)), __int_as_float(__builtin_amdgcn_readlane(mi, 48))));
            int bi = 0x7fffffff;
            if (mx2 != -INFINITY) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long msk = __ballot(bv == mx2 && bj == j);
                    if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
                }
            }
            if (e == k) { myid = bi; myw = mx2; }
            s += mx2;
        }
        if (e < K) { ids[e] = myid; wts[e] = myw / fmaxf(s, 6.103515625e-5f) * scale; }
    }
}

// ---------------------------------------------------------------- hc mixer for B columns in 3 launches (G9_HC_B, default on)
// k_q4_hcdown<3, C> / k_q4_hcup<12, C> run each column's chain (norm, q8_1, barrier, dot, barrier) one column after the
// other inside a block (B = 8: ~27 + 27 us a mixer, 81 mixers a step; hcup at 168 VGPRs is one block a CU). Here:
//  k_hc_norm_b, grid (hc, nt): k_q4_hcdown's norm + q8_1 of stream s of column t, once (hcdown did it in each of the
//    15 blocks of that stream), into yq [nt][hc][E / 32] (global) and scb;
//  k_hc_down_b, grid (down row groups, 4 m): k_q4_hcdown's weights and dots for every column on the same registers, one
//    barrier for all columns -> the same split-K partials;
//  k_hc_up_b, grid (E / 64): k_q4_hcup's prologue (partials -> silu -> q8_1) for every column, one barrier, the gate dots,
//    the epilogue (combine, norm scale, gated mix) for every column, one barrier, the stream sum + q8_1.
// Every value comes from the original kernels' operations in their order, so the step is bit-identical.
__global__ void __launch_bounds__(256) k_hc_norm_b(const float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, block_q8_1 * __restrict__ yq, float * __restrict__ scb, float eps) {
    __shared__ float sh[4];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float * xr = R + ((int64_t) t * Q4_HC + s) * Q4_E, * wr = w + (int64_t) s * Q4_E;
    const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + s]))) : 0.0f;
    const float4 * x4 = (const float4 *) xr + 2 * tid, * w4 = (const float4 *) wr + 2 * tid;
    const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
    float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    if (bo) {
        const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid;
        const float4 ba = b4[0], bb = b4[1];
        const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    ss = block_sum<256>(ss, sh);
    const float sc = rsqrtf(ss / Q4_E + eps);
    if (tid == 0) scb[t * Q4_HC + s] = sc;
    float y[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
    q8_1_store8(y, yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32), tid);
}

template <int m, int NC>
__global__ void __launch_bounds__(256) k_hc_down_b(const uint8_t * __restrict__ Wd, size_t rg_bytes, const block_q8_1 * __restrict__ yq,
        float * __restrict__ part, int64_t ps, int NL, int nt) {
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);
    __shared__ float red[NC][4][64];
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64, s = blockIdx.y / m, p = blockIdx.y % m;
    uint32_t wv[NI][17];
    {
        const uint8_t * base = Wd + (size_t) blockIdx.x * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]);
        }
    }
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        if (t >= nt) break;
        const int * yb = (const int *) (yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32));
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_dot(wv[i], yb + 2 * js * 9, acc);
        }
        red[t][wave][lane] = acc;
    }
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        if (row < NL) {
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                if (t >= nt) break;
                const float a = ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
                part[blockIdx.y * ps + (int64_t) t * NL + row] = a;
            }
        }
    }
}
