// G9_R5_ROUTER: 256 experts, K = 8, E = 2048. Like k_q4_router_b even for one column:
// 64 non-waiting blocks publish four logits each per column. Block 64 + t routes column t.
// Only the primary instance uses q4_rb_cnt, in stream order with the old batched kernel.
template <bool Compact>
__global__ void __launch_bounds__(256) k_q4_router_r5(const float * __restrict__ W, const float * __restrict__ x,
        float * lg, float scale, const float * __restrict__ ws, int * __restrict__ ids, float * __restrict__ wts,
        float * __restrict__ sg, int nt) {
    const int b = blockIdx.x, e = threadIdx.x, lane = e & 63;
    const int wave = __builtin_amdgcn_readfirstlane(e >> 6);
    const bool rows = b < 64;
    // In a route block wave 1 computes the independent sigmoid while wave 0 polls.
    // Only the expert rows participate in the counter. Keep the original lane and FMA order.
    if (rows || wave == 1) {
        const int n = 4 * b + wave;
        const float4 * w4 = (const float4 *) (rows ? W + n * Q4_E : ws);
        float4 a4[Q4_E / 256];
#pragma unroll
        for (int k = 0; k < Q4_E / 256; ++k) a4[k] = w4[k * 64 + lane];
        const int first = rows ? 0 : b - 64, end = rows ? nt : first + 1;
        for (int t = first; t < end; ++t) {
            const float4 * x4 = (const float4 *) (x + t * Q4_E);
            float4 b4[Q4_E / 256];
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) b4[k] = x4[k * 64 + lane];
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
            if (lane == 0) {
                if (rows) lg[t * 256 + n] = a;
                else sg[t] = 1.0f / (1.0f + expf(-a));
            }
        }
    }
    if (rows) {
        __threadfence();
        __syncthreads();
        if (e == 0) atomicAdd(&q4_rb_cnt[0], 1u);  // no producer needs the old value
        return;
    }
    if (e == 0) {
        while (__hip_atomic_load(&q4_rb_cnt[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < 64u)
            __builtin_amdgcn_s_sleep(1);
        // Only reset after all nt waiters saw 64. One waiter needs no second counter.
        if (nt == 1) atomicExch(&q4_rb_cnt[0], 0u);
        else if (atomicAdd(&q4_rb_cnt[1], 1u) == (unsigned) nt - 1) {
            atomicExch(&q4_rb_cnt[1], 0u);
            atomicExch(&q4_rb_cnt[0], 0u);
        }
    }
    __syncthreads();
    __threadfence();
    const int t = b - 64;
    __shared__ float sh[4], pv[256], cand[64], win[8];
    __shared__ int cid[64], wid[8];
    const float l = __hip_atomic_load(lg + t * 256 + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const float mx = block_max<256>(l, sh);
    const float ex = expf(l - mx);
    const float p = ex * (1.0f / block_sum<256>(ex, sh));
    pv[e] = p;
    __syncthreads();

    // Rank the rounded probabilities within eight contiguous groups of 32. Anyone
    // dropped already has eight better peers. A lower id wins unless strictly
    // worse. This also keeps ranks unique if a NaN sum makes every p unordered.
    const int base = e & ~31;
    int r = 0;
    // Roll only the LDS comparisons. Weight and token vectors stay register-indexed.
    constexpr int A = Compact ? 4 : 32;
#pragma nounroll
    for (int j0 = 0; j0 < 32; j0 += A) {
#pragma unroll
        for (int k = 0; k < A; ++k) {
            const int j = base + j0 + k;
            const float v = pv[j];
            r += (j < e) ? !(v < p) : v > p;
        }
    }
    if (r < 8) {
        const int i = (e >> 5) * 8 + r;
        cand[i] = p;
        cid[i] = e;
    }
    __syncthreads();

    // Four consecutive lanes per candidate, 16 comparisons each. Among equal
    // probabilities the candidate slots are still in expert-id order, even within
    // one group. Sum each quad's rank with DPP xor 1, xor 2, all lanes active.
    const int i = e >> 2, q = e & 3;
    const float v = cand[i];
    int rank = 0;
    constexpr int B = Compact ? 4 : 16;
#pragma nounroll
    for (int k0 = 0; k0 < 16; k0 += B) {
#pragma unroll
        for (int k = 0; k < B; ++k) {
            const int j = (k0 + k) * 4 + q;
            const float other = cand[j];
            rank += (j < i) ? !(other < v) : other > v;
        }
    }
    rank += q4_dppi<0xB1>(rank);
    rank += q4_dppi<0x4E>(rank);
    if (q == 0 && rank < 8) { win[rank] = v; wid[rank] = cid[i]; }
    __syncthreads();
    if (e < 8) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += win[j];
        ids[t * 8 + e] = wid[e];
        wts[t * 8 + e] = win[e] / fmaxf(s, 6.103515625e-5f) * scale;
    }
}

// Diagnostic only. The unfused shared-output buffer msh_ is idle here. Put the
// legacy result in its first 17 * nt words and compare the live entries bitwise.
static void q4_r5_check(const float * W, const float * x, float * lg, float scale, const float * ws,
        const int * ids, const float * wts, const float * sg, int * ref, int il, int nt, hipStream_t st) {
    const int nz = 8 * nt;
    float * rw = (float *) (ref + nz), * rs = rw + nz;
    if (nt == 1)
        k_q4_router<<<65, 256, 0, st>>>(W, x, 256, lg, 8, scale, ws, ref, rw, rs, 0);
    else
        k_q4_router_b<<<65 + nt, 256, 0, st>>>(W, x, 256, lg, 8, scale, ws, ref, rw, rs, 65, nt);
    unsigned int want[17 * 8], got[17 * 8];
    G9_CK(hipMemcpyAsync(want, ref, 17 * nt * sizeof(int), hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(got, ids, nz * sizeof(int), hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(got + nz, wts, nz * sizeof(float), hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(got + 2 * nz, sg, nt * sizeof(float), hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));
    for (int j = 0; j < 17 * nt; ++j) if (want[j] != got[j]) {
        const char * field = j < nz ? "ids" : (j < 2 * nz ? "wts" : "sg");
        fprintf(stderr, "qwen4: R5 mismatch layer %d nt=%d %s[%d] old=%08x new=%08x\n",
                il, nt, field, j % nz, want[j], got[j]);
        throw std::runtime_error("qwen4: G9_R5_CHECK failed");
    }
}
