// G9_R6_HC: one-card HC, v4 Q8_0, split-K 3 per stream. Down and up
// are different workgroups in ONE launch. A down barrier cannot drain an
// up wave's weight loads. Only the 32 up blocks wait, and only for down
// blocks, which never wait for the grid. The usual 60 resident blocks
// suffice even if every consumer is scheduled first.
//
// Stream-ordered launches on an unshared card. Each launch takes exactly
// 32 tickets and publishes exactly D completions. Keep independent epochs
// for D=48 and D=52, including across graph replays and changes of NT.
struct Q4R6Epoch { unsigned long long tickets, done; };
__device__ Q4R6Epoch q4_r6_epoch[2];

// Sum the 12 partials in the reference order, including for inject rows.
static __device__ __forceinline__ float q4_r6_lo(const float * b, int stride) {
    float pv[12];
#pragma unroll
    for (int q = 0; q < 12; ++q)
        pv[q] = __hip_atomic_load(b + q * stride, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    float a = 0.0f;
#pragma unroll
    for (int q = 0; q < 12; ++q) a += pv[q];
    return a * (1.0f / (float) Q4_HC);
}

template <int NT, bool INJECT>
__global__ void __launch_bounds__(256, 2) k_q4_r6_hc(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    static_assert(NT >= 1 && NT <= 3 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256, "R6 HC layout");
    constexpr int D = INJECT ? 52 : 48, NL = INJECT ? 260 : 256, PS = NT * NL;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64, b = blockIdx.x;
    Q4R6Epoch & epoch = q4_r6_epoch[INJECT ? 1 : 0];
    if (b < D) {
        // 48 full blocks: [stream][split][group]. The 4 extra inject blocks,
        // one per stream, pack (split,row) into lanes 4*p + r. Keep the
        // same four waves and js sequence, skipping all 60 padded rows.
        const bool tail = b >= 48;
        const int s = tail ? b - 48 : b / 12, rg = tail ? 4 : b % 4;
        const int p = tail ? lane / 4 : b / 4 % 3, r = tail ? lane % 4 : lane;
        const bool live = !tail || lane < 12;
        __shared__ float sh[NT][4], red[NT][4][64];
        __shared__ block_q8_1 yq[NT][Q4_E / 32];
        const float4 * w4 = (const float4 *) (w + s * Q4_E) + 2 * tid;
        const float4 wa = w4[0], wb = w4[1];
        const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        float v[NT][8];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int ts = t * Q4_HC + s;
            const float4 * x4 = (const float4 *) (R + ts * Q4_E) + 2 * tid;
            const float4 xa = x4[0], xb = x4[1];
            v[t][0] = xa.x; v[t][1] = xa.y; v[t][2] = xa.z; v[t][3] = xa.w;
            v[t][4] = xb.x; v[t][5] = xb.y; v[t][6] = xb.z; v[t][7] = xb.w;
            if (bo) {
                const float wi = 2.0f * (1.0f / (1.0f + expf(-inj[ts])));
                const float4 * b4 = (const float4 *) (bo + t * Q4_E) + 2 * tid;
                const float4 ba = b4[0], bb = b4[1];
                const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) v[t][k] += bv[k] * wi;
            }
            // block_sum<256>'s butterfly. Each column has fresh sh, so
            // there is no previous reader to synchronize before writing.
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) ss += v[t][k] * v[t][k];
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 64);
            if (lane == 0) sh[t][wave] = ss;
        }
        __syncthreads();
        // Issue Wd here so only the small norm inputs precede that first
        // barrier. Quantize while the 2 or 3 superblocks are in flight.
        uint32_t wd[3][17];
        const uint8_t * base = Wd + (size_t) rg * rg_bytes;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int js = p * 4 + wave + i * 12;
            if (live && js < 32) q8v4_load(base + (size_t) (s * 32 + js) * 17 * 256, r, wd[i]);
        }
        __asm__ volatile("" ::: "memory");   // keep the weight reads ahead of the LDS work
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float ss = 0.0f;
            for (int k = 0; k < 4; ++k) ss += sh[t][k];
            const float sc = rsqrtf(ss / Q4_E + eps);
            if (b % 12 == 0 && !tail && tid == 0) scb[t * Q4_HC + s] = sc;
            float y[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) y[k] = sc * v[t][k] * wv8[k];
            q8_1_store8(y, yq[t], tid);
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int js = p * 4 + wave + i * 12;
                    if (js < 32) q8v4_dot(wd[i], (const int *) (yq[t] + 2 * js), acc);
                }
                red[t][wave][lane] = acc;
            }
        }
        __syncthreads();
        if (wave == 0 && live) {
            const int row = rg * 64 + r;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                part[(3 * s + p) * PS + t * NL + row] =
                    ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
        }
        // No R store here. All readers of the old R must finish first.
        __threadfence();
        __syncthreads();
        if (tid == 0) __hip_atomic_fetch_add(&epoch.done, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }

    const int tile = b - D, c = tile * 64 + lane;
    unsigned long long target = 0;
    if (tid == 0) target = (atomicAdd(&epoch.tickets, 1ull) / 32ull + 1ull) * D;
    // One wave per stream. R is read-only until every producer exits
    // its publication barrier. Each consumer owns its 64 columns.
    const int off = wave * Q4_E + c;
    const float wc = w[off];
    float x[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        x[t] = R[t * Q4_HC * Q4_E + off];
        if (bo) {
            const float wi = 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + wave])));
            x[t] += bo[t * Q4_E + c] * wi;
        }
    }
    uint32_t wu[4][17];
    const uint8_t * base = Wu + (size_t) (wave * 32 + tile) * rgu_bytes;
#pragma unroll
    for (int j = 0; j < 4; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wu[j]);
    __asm__ volatile("" ::: "memory");
    if (tid == 0) {
        while (__hip_atomic_load(&epoch.done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target)
            __builtin_amdgcn_s_sleep(1);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    __shared__ block_q8_1 yl[NT][Q4_RK / 32];
    __shared__ float gs[NT][Q4_HC][64];
    float xn[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (bo) R[t * Q4_HC * Q4_E + off] = x[t];
        xn[t] = __hip_atomic_load(scb + t * Q4_HC + wave, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) * x[t] * wc;
        const float v = q4_r6_lo(part + t * NL + tid, PS);
        q8_1_store_f(v / (1.0f + expf(-v)), yl[t], tid);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float g = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) q8v4_dot(wu[j], (const int *) (yl[t] + 2 * j), g);
        gs[t][wave][lane] = xn[t] * (1.0f / (1.0f + expf(-g)));
    }
    __syncthreads();
    if (wave < NT) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[wave][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[wave * Q4_E + c] = a;
        q8_1_store_f(a, qo + wave * (Q4_E / 32), c);
    } else if (INJECT && wave == 3 && tile < NT && lane < Q4_HC) {
        // The idle fourth wave of tile t handles t's inject off the gate path.
        inj_new[tile * Q4_HC + lane] = q4_r6_lo(part + tile * NL + Q4_RK + lane, PS);
    }
}

static void q4_r6_hc(int nt, const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes,
        float * R, const float * bo, const float * inj, float * inj_new, const float * w, float * part,
        float * scb, float eps, float * xo, block_q8_1 * qo, hipStream_t st) {
    static const int logged = fprintf(stderr, "qwen4: G9_R6_HC=1 active (one-card Q8_0 mixer, first nt=%d)\n", nt);
    (void) logged;
#define Q4_R6_LAUNCH(N_, I_) \
    k_q4_r6_hc<N_, I_><<<((I_) ? 52 : 48) + 32, 256, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, R, bo, inj, inj_new, w, part, scb, eps, xo, qo)
    if (!inj_new) { Q4_R6_LAUNCH(1, false); }
    else if (nt == 1) { Q4_R6_LAUNCH(1, true); }
    else if (nt == 2) { Q4_R6_LAUNCH(2, true); }
    else { Q4_R6_LAUNCH(3, true); }
#undef Q4_R6_LAUNCH
}

// G9_R17_HC: overlap wide HC norm with down weight reads. Each model
// owns 3 widths x 4 HC streams of counters outside the gate scratch.
// Ordered launches (including graph replays) need no counter resets.
struct Q4R17HCState { Q4R6Epoch epoch[3][Q4_HC]; };
static Q4R17HCState * q4_r17_state(const DevBuf & gate) {
    return (Q4R17HCState *) (gate.as<uint8_t>() + gate.n - sizeof(Q4R17HCState));
}

template <int NT>
__global__ void __launch_bounds__(256, 2) k_q4_r17_hc(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, block_q8_1 * yq, float * __restrict__ scb, float eps, float * __restrict__ part,
        Q4R17HCState * state) {
    constexpr int NL = Q4_RK + Q4_HC, NY = Q4_E / 32 * 9, groups = NT + 3 * 5;
    static_assert(Q4_HC == 4 && Q4_E == 2048 && Q4_RK == 256 && NT >= 4 && NT <= 6, "wide HC layout");
    const int tid = threadIdx.x, s = blockIdx.x;
    Q4R6Epoch & epoch = state->epoch[NT - 4][s];
    // The first NT resident groups per HC stream are producers, so a
    // consumer never waits for a group that has yet to be scheduled.
    __shared__ int role;
    unsigned long long target = 0;
    if (tid == 0) {
        const unsigned long long ticket = atomicAdd(&epoch.tickets, 1ull), gen = ticket / groups;
        role = (int) (ticket - gen * groups);
        target = (gen + 1ull) * NT;
    }
    __syncthreads();
    const int job = __builtin_amdgcn_readfirstlane(role), b = job - NT;
    if (b < 0) {
        __shared__ float sh[4];
        q4_hc_norm_row(R, bo, inj, w, yq, scb, eps, sh, job);
        __threadfence();
        __syncthreads();
        if (tid == 0) __hip_atomic_fetch_add(&epoch.done, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }

    // One group per (split, row group), same wave assignment as k_hc_down_b.
    const int wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    const int p = b / 5, rg = b % 5, row = rg * 64 + lane;
    uint32_t wd[3][17];
    const uint8_t * base = Wd + (size_t) rg * rg_bytes;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int js = p * 4 + wave + i * 12;
        if (row < NL && js < 32) q8v4_load(base + (size_t) (s * 32 + js) * 17 * 256, lane, wd[i]);
    }
    __asm__ volatile("" ::: "memory");
    if (tid == 0) {
        while (__hip_atomic_load(&epoch.done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target)
            __builtin_amdgcn_s_sleep(1);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Only the three runs of four superblocks used by split p. Stage with
    // lane-varying agent loads after publication, avoiding stale scalar reads.
    __shared__ int ys[NT][3 * 72];
    __shared__ float red[NT][4][64];
    const int k = (3 * (tid / 72) + p) * 72 + tid % 72;
    if (tid < 3 * 72 && k < NY) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int * src = (const int *) (yq + (t * Q4_HC + s) * (Q4_E / 32));
            ys[t][tid] = __hip_atomic_load(src + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (row < NL) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 3; ++i)
                if (p * 4 + wave + i * 12 < 32) q8v4_dot(wd[i], ys[t] + i * 72 + wave * 18, acc);
            red[t][wave][lane] = acc;
        }
    }
    __syncthreads();
    if (wave == 0 && row < NL) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            part[((3 * s + p) * NT + t) * NL + row] =
                ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
    }
}
