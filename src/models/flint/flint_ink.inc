// Kernels shared with Inkling 2 Mini, copied unchanged from src/models/inkling-2-mini/inkling.hip (same arithmetic):
// reductions, RMS norm + q8_1, fp32 matvecs (router), sigmoid router, expert sum, MoE row grouping, top-K, q8_0 embedding.
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

template <int BS>
__device__ float block_sum(float v, float * sh);

// sum over k = threadIdx.x, + 256, .. < n of a[k] * b[k], in that order and as a += a[k] * b[k] (a 256-thread block's
// per-thread part of a row's dot product, the arithmetic of the plain loop); the loads of 9 strides are issued first
__device__ __forceinline__ float strided_dot(int n, const float * __restrict__ a, const float * __restrict__ b) {
    float s = 0.0f;
    for (int k0 = threadIdx.x; k0 < n; k0 += 9 * 256) {
        float va[9], vb[9];
#pragma unroll
        for (int u = 0; u < 9; ++u) { const int k = k0 + u * 256; va[u] = k < n ? a[k] : 0.0f; vb[u] = k < n ? b[k] : 0.0f; }
#pragma unroll
        for (int u = 0; u < 9; ++u) if (k0 + u * 256 < n) s += va[u] * vb[u];
    }
    return s;
}

template <int BS>
__device__ float block_sum(float v, float * sh) {
    v = wave_sum(v);
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < BS / 64; ++i) s += sh[i];
    return s;
}

// y[row] = x[row] * rsqrt(mean(x[row]^2) + eps) (* w); a block a row, rows n apart
__global__ void k_rms(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    x += (int64_t) blockIdx.x * n; y += (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += x[i] * x[i];
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) y[i] = w ? x[i] * sc * w[i] : x[i] * sc;
}

// q8_1 (the layout of ggml's block_q8_1: half2 (d, d * sum q) + 32 int8), the math of mv.hip's k_quantize_q8_1:
// called by 32 consecutive lanes holding one 32-block, k the element index within the row
struct Q8B { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q8B) == 36, "q8_1 block");
__device__ __forceinline__ void q8_store(float xi, Q8B * __restrict__ row, int k) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    Q8B * b = row + k / 32;
    b->qs[k % 32] = q;
    if (k % 32 == 0) b->ds = make_half2(d, d * sum);   // as mv.hip (round to nearest)
}

// k_rms for up to 3 inputs (blockIdx.y) of [T][n] (token blockIdx.z), blocks over n: each block redoes the row's sum of
// squares (k_rms's order, so the same scale), then writes its slice of y and of y's q8_1 (n % 32 == 0). x and y must
// not overlap.
struct RmsRows { const float * x[3]; const float * w[3]; float * y[3]; Q8B * q[3]; };
__global__ void k_rms_q8(RmsRows r, int n, float eps) {
    __shared__ float sh[4];
    const int j = blockIdx.y, t = blockIdx.z;
    const float * x = r.x[j] + (int64_t) t * n;
    float s = strided_dot(n, x, x);
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;   // whole 32-groups exit together
    const float * w = r.w[j];
    const float yi = w ? x[i] * sc * w[i] : x[i] * sc;
    r.y[j][(int64_t) t * n + i] = yi;
    q8_store(yi, r.q[j] + (int64_t) t * (n / 32), i);
}
// y[t][r] = sum_k W[r][k] x[t][k], fp32, a wave a row (token blockIdx.y)
__global__ void k_mv_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6), l = threadIdx.x & 63;
    if (r >= N) return;
    x += (int64_t) blockIdx.y * K; y += (int64_t) blockIdx.y * N;
    const float * w = W + (int64_t) r * K;
    float a = 0.0f;
    for (int k = l; k < K; k += 64) a += w[k] * x[k];
    a = wave_sum(a);
    if (l == 0) y[r] = a;
}

// the same, a block a row (long rows: the router, the control down projections)
__global__ void k_mv_f32_blk(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    __shared__ float sh[4];
    x += (int64_t) blockIdx.y * K; y += (int64_t) blockIdx.y * N;
    const float * w = W + (int64_t) blockIdx.x * K;
    float a = strided_dot(K, w, x);
    a = block_sum<256>(a, sh);
    if (threadIdx.x == 0) y[blockIdx.x] = a;
}

// decode: up to 4 fp32 matvecs (same K, own weights / input / output) in one launch, a block a row as in
// k_mv_f32_blk (the same per-row sum: bit-identical); job i owns rows [n0[i], n0[i + 1])
struct MvJobs { const float * W[4]; const float * x[4]; float * y[4]; int n0[5]; int nj; };
__global__ void k_mv_f32_multi(MvJobs J, int K) {
    __shared__ float sh[4];
    int i = 0;
    while (i + 1 < J.nj && (int) blockIdx.x >= J.n0[i + 1]) ++i;
    const int r = blockIdx.x - J.n0[i];
    const float * w = J.W[i] + (int64_t) r * K, * x = J.x[i];
    float a = strided_dot(K, w, x);
    a = block_sum<256>(a, sh);
    if (threadIdx.x == 0) J.y[i][r] = a;
}

// prefill fp32 projections as a GEMM: y[t][n] = sum_k W[n][k] x[t][k] (W [N][K], x [T][K], y [T][N]); a block a tile of
// 64 tokens x 64 rows, K in steps of 32 through LDS (both operands k-major), a thread 4 tokens x 4 rows; each sum in k
// order (one FMA chain). k_mv_f32_blk8 read each weight row once a group of 8 tokens: here once a group of 64.
__global__ void __launch_bounds__(256) k_gemm_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                  int K, int N, int T) {
    __shared__ float4 xs[32][16 + 1], ws[32][16 + 1];   // [k][4 tokens / 4 rows]
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 64, tid = threadIdx.x, tr = tid >> 4, tc = tid & 15;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    float * xsf = (float *) xs, * wsf = (float *) ws;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = tid; i < 64 * 32; i += 256) {   // row r (token / weight row), column k: 32 consecutive k a row
            const int r = i >> 5, k = i & 31, kk = k0 + k;
            const int o = k * 68 + (r >> 2) * 4 + (r & 3);   // [k][r / 4] float4 (17 a k row), lane r & 3
            xsf[o] = t0 + r < T && kk < K ? x[(int64_t) (t0 + r) * K + kk] : 0.0f;
            wsf[o] = n0 + r < N && kk < K ? W[(int64_t) (n0 + r) * K + kk] : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float4 a = xs[k][tr], b = ws[k][tc];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tt = t0 + tr * 4 + i;
        if (tt >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (n0 + tc * 4 + j < N) y[(int64_t) tt * N + n0 + tc * 4 + j] = acc[i][j];
    }
}

// prefill: k_mv_f32_blk for up to 8 tokens a block (blockIdx.y = token group) and RB rows (blockIdx.x * RB ..): the
// weight rows read once for the 8 tokens, the tokens' activations once for the RB rows; each (row, token) sum in
// k_mv_f32_blk's order (the same thread strides, wave sums, then the 4 waves): bit-identical for every RB
template <int RB>
__global__ void k_mv_f32_blk8(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N, int T) {
    __shared__ float sh[RB][8][4];
    const int t0 = blockIdx.y * 8, nt = min(8, T - t0), r0 = blockIdx.x * RB;
    x += (int64_t) t0 * K; y += (int64_t) t0 * N;
    const float * w = W + (int64_t) r0 * K;
    float a[RB][8];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) a[r][t] = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        float wk[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) wk[r] = r0 + r < N ? w[(int64_t) r * K + k] : 0.0f;
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < nt) {
                const float xv = x[(int64_t) t * K + k];
#pragma unroll
                for (int r = 0; r < RB; ++r) a[r][t] += wk[r] * xv;
            }
    }
    const int wv = threadIdx.x >> 6, l = threadIdx.x & 63;
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) { a[r][t] = wave_sum(a[r][t]); if (l == 0) sh[r][t][wv] = a[r][t]; }
    __syncthreads();
    if (threadIdx.x < RB * 8) {
        const int r = threadIdx.x / 8, t = threadIdx.x % 8;
        if (t < nt && r0 + r < N) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) s += sh[r][t][i];
            y[(int64_t) t * N + r0 + r] = s;
        }
    }
}


// router, token blockIdx.x: s = sigmoid(l); the K largest s + b (ties: lower id), in that order; weights
// s / (sum + 1e-20) * scale. A block of 256 (n <= 256): each expert counts the keys ranked above it.
__global__ void __launch_bounds__(256) k_route(const float * __restrict__ lg, const float * __restrict__ b, int n, int K, float scale,
                                               int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ __attribute__((aligned(16))) float ks[256];
    __shared__ float pw[32];
    __shared__ int pid[32];
    const int e = threadIdx.x;
    lg += (int64_t) blockIdx.x * n; ids += blockIdx.x * K; wts += blockIdx.x * K;
    const float sv = e < n ? 1.0f / (1.0f + expf(-lg[e])) : 0.0f;
    const float key = e < n ? sv + (b ? b[e] : 0.0f) : -INFINITY;
    ks[e] = key;
    __syncthreads();
    if (e < n) {   // keys read 4 at a time (kernel lab 6: 8.2 -> 6.9 us with the slot writes below; the same ranks)
        int rank = 0, j = 0;
        const float4 * k4 = (const float4 *) ks;
#pragma unroll 8
        for (; j + 4 <= n; j += 4) {
            const float4 q = k4[j / 4];
            rank += q.x > key || (q.x == key && j + 0 < e);
            rank += q.y > key || (q.y == key && j + 1 < e);
            rank += q.z > key || (q.z == key && j + 2 < e);
            rank += q.w > key || (q.w == key && j + 3 < e);
        }
        for (; j < n; ++j) { const float kj = ks[j]; rank += kj > key || (kj == key && j < e); }
        if (rank < K) { pid[rank] = e; pw[rank] = sv; }
    }
    __syncthreads();
    if (e < K) {   // slot e: each sums the weights in slot order (the same sum)
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += pw[k];
        ids[e] = pid[e]; wts[e] = pw[e] / (sum + 1e-20f) * scale;
    }
}

// SiTU for row z = blockIdx.y: h = cg tanh(g / cg) sigmoid(g) * cu tanh(u / cu), g and u (rows [0, F) and [F, 2F)
// token t = blockIdx.y: out[t] = sum over its slots k, in slot order, of (w[t][k] * sc[ids[t][k]]) * dn[row], row =
// srow[t][k] (null: t K + k). (Fusing the ffn post conv in here changed the results in the last bits, cause not
// found; kept separate so the arithmetic stays that of k_conv.)
__global__ void k_moe_sum(const float * __restrict__ dn, int K, int n, const int * __restrict__ ids, const float * __restrict__ w,
                          const float * __restrict__ sc, const int * __restrict__ srow, float * __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    ids += t * K; w += t * K;
    float a = 0.0f;
    for (int z = 0; z < K; ++z) {
        const int64_t row = srow ? srow[t * K + z] : (int64_t) t * K + z;
        a += (w[z] * (sc ? sc[ids[z]] : 1.0f)) * dn[row * n + i];
    }
    out[(int64_t) t * n + i] = a;
}

// prefill MoE: dst row r = src row tok[r] (q8_1 rows of nw 4-byte words)
__global__ void k_gather(const uint32_t * __restrict__ src, const int * __restrict__ tok, int nw, uint32_t * __restrict__ dst,
                         const int * __restrict__ nrp = nullptr) {
    if (nrp && (int) blockIdx.x >= *nrp) return;
    const uint32_t * s = src + (int64_t) tok[blockIdx.x] * nw;
    uint32_t * d = dst + (int64_t) blockIdx.x * nw;
    for (int i = threadIdx.x; i < nw; i += 256) d[i] = s[i];
}

// prefill MoE on the device: the ns (token, slot) pairs (ids, K a token) grouped by expert into rows, each expert's rows
// padded to 8 (pad rows: token 0, outputs unused); MMQ items of up to mg / md rows (e | rows << 16, r0) in expert
// order, then (0, 0) items (rows 0: the kernel returns) up to gmax / dmax; cnt = rows, gate_up items, down items. The
// rows of an expert are in atomic order (a row's values do not depend on its place: the same results as the host build).
__global__ void __launch_bounds__(1024) k_moe_group(const int * __restrict__ ids, int ns, int K, int ne, int mg, int md, int gmax, int dmax,
        int * __restrict__ rtok, int * __restrict__ rexp, int * __restrict__ srow, int2 * __restrict__ igu, int2 * __restrict__ idn,
        int * __restrict__ cnt) {
    __shared__ int c[256], off[257], og[257], od[257];
    const int tid = threadIdx.x;
    for (int e = tid; e < ne; e += 1024) c[e] = 0;
    __syncthreads();
    for (int i = tid; i < ns; i += 1024) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int r = 0, g = 0, d = 0;
        for (int e = 0; e < ne; ++e) {
            off[e] = r; og[e] = g; od[e] = d;
            const int p = (c[e] + 7) & ~7;
            r += p; g += (p + mg - 1) / mg; d += (p + md - 1) / md;
        }
        off[ne] = r; og[ne] = g; od[ne] = d;
        cnt[0] = r; cnt[1] = g; cnt[2] = d;
    }
    __syncthreads();
    const int nr = off[ne];
    for (int r = tid; r < nr; r += 1024) {   // every row: its expert (the last e with off[e] <= r), token 0 until filled
        int lo = 0, hi = ne;
        while (hi - lo > 1) { const int m = (lo + hi) >> 1; if (off[m] <= r) lo = m; else hi = m; }
        rtok[r] = 0; rexp[r] = lo;
    }
    for (int e = tid; e < ne; e += 1024) {
        for (int r = off[e], k = og[e]; r < off[e + 1]; r += mg, ++k) igu[k] = make_int2(e | min(mg, off[e + 1] - r) << 16, r);
        for (int r = off[e], k = od[e]; r < off[e + 1]; r += md, ++k) idn[k] = make_int2(e | min(md, off[e + 1] - r) << 16, r);
    }
    for (int k = og[ne] + tid; k < gmax; k += 1024) igu[k] = make_int2(0, 0);
    for (int k = od[ne] + tid; k < dmax; k += 1024) idn[k] = make_int2(0, 0);
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) c[e] = off[e];   // c: the next free row of each expert
    __syncthreads();
    for (int i = tid; i < ns; i += 1024) { const int r = atomicAdd(&c[ids[i]], 1); rtok[r] = i / K; srow[i] = r; }
}

__global__ void k_softcap(float * __restrict__ x, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

inline unsigned nb(int64_t n) { return (unsigned) ((n + 255) / 256); }
// top-K, two passes (Qwen35's k_topk): blocks of 1024 threads x P values in registers, K rounds of a block argmax
// (ties: the lower id), the winner knocked out each round
template <int P>
__global__ void __launch_bounds__(1024) k_topk(const float * __restrict__ x, const int * __restrict__ xi, int n, int K,
                                               float * __restrict__ ov, int * __restrict__ oi) {
    __shared__ float rv[16]; __shared__ int ri[16]; __shared__ int win;
    const int t = threadIdx.x, base = blockIdx.x * 1024 * P;
    float v[P]; int id[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = base + p * 1024 + t;
        v[p] = i < n ? x[i] : -INFINITY; id[p] = i < n ? (xi ? xi[i] : i) : 0x7fffffff;
    }
    for (int k = 0; k < K; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int p = 1; p < P; ++p) if (v[p] > bv || (v[p] == bv && id[p] < bi)) { bv = v[p]; bi = id[p]; }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        if ((t & 63) == 0) { rv[t >> 6] = bv; ri[t >> 6] = bi; }
        __syncthreads();
        if (t < 64) {
            bv = t < 16 ? rv[t] : -INFINITY; bi = t < 16 ? ri[t] : 0x7fffffff;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
                if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
            }
            if (t == 0) { ov[blockIdx.x * K + k] = bv; oi[blockIdx.x * K + k] = bi; win = bi; }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}

// greedy chain: the larger (value, index), the lower index among equal values (llama.cpp's greedy: first maximum)
__device__ __forceinline__ void am_take(float & v, int & id, float v2, int id2) {
    if (v2 > v || (v2 == v && id2 < id)) { v = v2; id = id2; }
}
// a 256-thread block's (value, index) maximum, to thread 0
__device__ __forceinline__ void am_block(float & v, int & id, float * sv, int * si) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) am_take(v, id, __shfl_xor(v, o, 64), __shfl_xor(id, o, 64));
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
    __syncthreads();
    if (l == 0) { sv[w] = v; si[w] = id; }
    __syncthreads();
    if (threadIdx.x == 0) for (int k = 1; k < 4; ++k) am_take(v, id, sv[k], si[k]);
}
// the decode graph's input from the device: out[0 .. E) = the q8_0 embedding row of st[0] (d * q, ggml's to_float),
// out[E] = st[1] (the position, int bits)
__global__ void k_embed_q8(const uint8_t * __restrict__ emb, int64_t rb, const int * __restrict__ st, float * __restrict__ out, int E) {
    const uint8_t * row = emb + (int64_t) st[0] * rb;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const uint8_t * b = row + (int64_t) (i / 32) * 34;
        out[i] = (float) (int8_t) b[2 + i % 32] * __half2float(*(const __half *) b);
    }
    if (threadIdx.x == 0) ((int *) out)[E] = st[1];
}
