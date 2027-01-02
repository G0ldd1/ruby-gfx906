// One token's small steps (G9_INK_ONE, default 1; 0: the kernels of inkling.hip they stand in for). The same arithmetic in the
// same order, so the same bits; what changes is when the memory is asked: every load of a step is issued before its first wait,
// and blocks beside the step fetch the start of the next matrix into the card's L2 while the step leaves the memory idle.
// Included by inkling.hip inside its anonymous namespace.

#define INK_CONST __attribute__((address_space(4)))

// 16 KB of the next matrix a wave; nothing reads the values
__device__ __forceinline__ void fetch_wave(const uint8_t * p) {
#ifdef __HIP_DEVICE_COMPILE__
    p += (threadIdx.x & 63) * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t * q = p + i * 4096;
        asm volatile("global_load_dwordx4 v[40:43], %0, off\n global_load_dwordx4 v[40:43], %0, off offset:1024\n"
                     " global_load_dwordx4 v[40:43], %0, off offset:2048\n global_load_dwordx4 v[40:43], %0, off offset:3072\n"
                     :: "v"(q) : "v40", "v41", "v42", "v43", "memory");
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}
using Ahead = InkAhead;   // block b of a launch's fetching blocks takes the next waves of its pieces
__device__ __forceinline__ void fetch_block(const Ahead & a, int b) {
    int w = b * (int) (blockDim.x >> 6) + (int) (threadIdx.x >> 6);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (w < a.waves[i]) { fetch_wave(a.p[i] + (size_t) w * 16384); return; }
        w -= a.waves[i];
    }
}

// k_rms_q8 for one token, n = 2304: blocks 0 .. 9 nr - 1 (blockIdx.x), the others fetch
__global__ void __launch_bounds__(256) k_rms_q8_1(RmsRows r, int nr, float eps, Ahead ah) {
    constexpr int n = 2304;
    __shared__ float sh[4];
    if ((int) blockIdx.x >= 9 * nr) { fetch_block(ah, blockIdx.x - 9 * nr); return; }
    const int j = blockIdx.x / 9, c = blockIdx.x % 9, t = threadIdx.x, i = c * 256 + t;
    const float * x = r.x[j], * w = r.w[j];
    float v[9];
#pragma unroll
    for (int u = 0; u < 9; ++u) v[u] = x[t + u * 256];
    const float wi = w[i], xi = x[i];
    float s = v[0] * v[0];
    asm("" : "+v"(s));   // the first product rounded, as in strided_dot; else the compiler rounds the second and fuses this one
#pragma unroll
    for (int u = 1; u < 9; ++u) s += v[u] * v[u];
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    const float yi = xi * sc * wi;
    r.y[j][i] = yi;
    q8_store(yi, r.q[j], i);
}

// this thread's value of the state the pending conv (and expert sum) makes: k_ares_dot's arithmetic
__device__ __forceinline__ float pending_value(const ConvP & cv, int n, int i, float * __restrict__ dst) {
    float d[8], m;
    const float x0 = cv.st[i], x1 = cv.st[n + i], x2 = cv.st[2 * n + i], r = cv.res ? cv.res[i] : 0.0f;
    const float4 w = *(const float4 *) (cv.w + i * 4);
    if (cv.dn) {
#pragma unroll
        for (int z = 0; z < 8; ++z) d[z] = cv.dn[z * n + i];
        const INK_CONST int * id = (const INK_CONST int *) cv.ids;
        const INK_CONST float * mw = (const INK_CONST float *) cv.mw, * sc = (const INK_CONST float *) cv.sc;
        float f[8];
#pragma unroll
        for (int z = 0; z < 8; ++z) f[z] = mw[z] * (cv.sc ? sc[id[z]] : 1.0f);
        m = 0.0f;
#pragma unroll
        for (int z = 0; z < 8; ++z) m += f[z] * d[z];
        const_cast<float *>(cv.x)[i] = m;
    } else m = cv.x[i];
    const float y = w.x * x0 + w.y * x1 + w.z * x2 + w.w * m;
    cv.st[i] = x1; cv.st[n + i] = x2; cv.st[2 * n + i] = m;
    float a = cv.scale * (m + y);
    asm("" : "+v"(a));   // rounded before the residual is added, as conv1's
    const float v = cv.res ? r + a : a;
    dst[i] = v;
    return v;
}

// k_ares_dot for one token, n = 2304, Q queries
template <int Q>
__global__ void __launch_bounds__(256) k_ares_dot_1(Ptrs st, const float * __restrict__ q, float * __restrict__ part, ConvP cv) {
    constexpr int n = 2304;
    __shared__ float sh[Q + 1][4];
    const int s = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, i = ch * 256 + t;
    float a[Q + 1], qv[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) qv[j] = q[j * n + i];
    const float v = cv.x && s == (int) gridDim.x - 1 ? pending_value(cv, n, i, const_cast<float *>(st.p[s])) : st.p[s][i];
    a[0] = v * v;
#pragma unroll
    for (int j = 0; j < Q; ++j) a[1 + j] = qv[j] * v;
#pragma unroll
    for (int j = 0; j <= Q; ++j) { asm("" : "+v"(a[j])); a[j] = wave_sum(a[j]); if ((t & 63) == 0) sh[j][t >> 6] = a[j]; }   // the product rounded, as k_ares_dot's
    __syncthreads();
    if (t <= Q) part[(s * 9 + ch) * 5 + t] = sh[t][0] + sh[t][1] + sh[t][2] + sh[t][3];
}

// the loop messages of a whole pass at once: every core block mixes the same states (the last pass's) with its own 4 queries.
// Pass 1, a block a (state, chunk): part[g][state][chunk][5] as k_ares_dot's of block g.
constexpr int MSG_G = 12;
struct MsgQ { const float * q[MSG_G]; };
__global__ void __launch_bounds__(256) k_msg_dot(Ptrs st, MsgQ qs, float * __restrict__ part, ConvP cv) {
    constexpr int n = 2304;
    __shared__ float sh[MSG_G][4][4], sq[4];
    const int s = blockIdx.x, ch = blockIdx.y, S = gridDim.x, t = threadIdx.x, i = ch * 256 + t;
    float a[MSG_G][4];
#pragma unroll
    for (int g = 0; g < MSG_G; ++g)
#pragma unroll
            for (int j = 0; j < 4; ++j) a[g][j] = qs.q[g][j * n + i];
    const float v = cv.x && s == S - 1 ? pending_value(cv, n, i, const_cast<float *>(st.p[s])) : st.p[s][i];
    float vv = v * v;
    asm("" : "+v"(vv));
    vv = wave_sum(vv);
    if ((t & 63) == 0) sq[t >> 6] = vv;
#pragma unroll
    for (int g = 0; g < MSG_G; ++g)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float p = a[g][j] * v;
                asm("" : "+v"(p));
                p = wave_sum(p);
                if ((t & 63) == 0) sh[g][j][t >> 6] = p;
            }
    __syncthreads();
    if (t < MSG_G * 5) {
        const int g = t / 5, j = t % 5;
        const float * p = j ? sh[g][j - 1] : sq;
        part[((g * S + s) * 9 + ch) * 5 + j] = p[0] + p[1] + p[2] + p[3];
    }
}
// Pass 2, blocks (chunk, g): k_ares_out's of block g, out [g][4][n]
template <int S>
__global__ void __launch_bounds__(256) k_msg_out(Ptrs st, const float * __restrict__ part, float eps, float * __restrict__ out) {
    constexpr int n = 2304, CH = 9, nq = 4;
    __shared__ float wt[nq][S], lg[nq][S], scs[S], pv[S * CH * 5];
    const int t = threadIdx.x, g = blockIdx.y, i = blockIdx.x * 256 + t;
    part += g * S * CH * 5;
    float v[S];
#pragma unroll
    for (int s = 0; s < S; ++s) v[s] = st.p[s][i];
    for (int k = t; k < S * CH * 5; k += 256) pv[k] = part[k];
    __syncthreads();
    if (t < S) {
        float a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = 0; ch < CH; ++ch)
#pragma unroll
            for (int j = 0; j < 5; ++j) a[j] += pv[(t * CH + ch) * 5 + j];
        const float sc = rsqrtf(a[0] / n + eps);
        scs[t] = sc;
        for (int j = 0; j < nq; ++j) lg[j][t] = a[1 + j] * sc * rsqrtf((float) n);
    }
    __syncthreads();
    if (t < nq) {
        const int j = t;
        float m = -INFINITY;
        for (int s = 0; s < S; ++s) m = fmaxf(m, lg[j][s]);
        float z = 0.0f;
        for (int s = 0; s < S; ++s) { const float e = expf(lg[j][s] - m); wt[j][s] = e; z += e; }
        for (int s = 0; s < S; ++s) wt[j][s] = wt[j][s] / z * scs[s];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < nq; ++j) {
        float a = wt[j][0] * v[0];
        asm("" : "+v"(a));   // as k_ares_out's: the first product rounded
#pragma unroll
        for (int s = 1; s < S; ++s) a += wt[j][s] * v[s];
        out[(size_t) (g * nq + j) * n + i] = a;
    }
}

// k_situ for one token: rows z = blockIdx.y of F; blocks past F fetch the start of row z's down expert, kb KB of it
__global__ void __launch_bounds__(256) k_situ_1(const float * __restrict__ gu, int F, const int * __restrict__ ex, const float * __restrict__ sc,
        float cg, float cu, Q8B * __restrict__ hq, const uint8_t * W, size_t mat) {
    const int i = blockIdx.x * 256 + threadIdx.x, z = blockIdx.y, nbF = (F + 255) / 256;
    const int e = ((const INK_CONST int *) ex)[z];
    if ((int) blockIdx.x >= nbF) { fetch_wave(W + (size_t) e * mat + (size_t) (((int) blockIdx.x - nbF) * 4 + (threadIdx.x >> 6)) * 16384); return; }
    if (i >= F) return;
    const float gr = gu[(int64_t) z * 2 * F + i], ur = gu[(int64_t) z * 2 * F + F + i];
    const float s = sc ? ((const INK_CONST float *) sc)[e] : 1.0f;
    const float g = gr * s, u = ur * s;
    const float v = cg * tanhf(g / cg) / (1.0f + expf(-g)) * cu * tanhf(u / cu);
    q8_store(v, hq + (int64_t) z * (F / 32), i);
}

// the embedding row of a BF16 table in host memory (the table is 0.9 GB: it stays off the card)
__global__ void k_embed_bf16(const uint16_t * __restrict__ emb, const int * __restrict__ st, float * __restrict__ out, int E) {
    const uint32_t * row = (const uint32_t *) (emb + (size_t) st[0] * E);
    for (int i = threadIdx.x; i < E / 2; i += blockDim.x) {
        const uint32_t u = row[i];
        out[2 * i] = __uint_as_float(u << 16);
        out[2 * i + 1] = __uint_as_float(u & 0xffff0000u);
    }
    if (threadIdx.x == 0) ((int *) out)[E] = st[1];
}
