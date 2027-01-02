// k_attn_gq's split count of a key count (4 kv heads: 4 x 30 = 120 blocks, 2 a CU)
__host__ __device__ inline int gq_ns(int nk) { return nk <= 128 ? 1 : nk <= 256 ? 2 : nk <= 512 ? 4 : nk <= 1024 ? 8 : nk <= 2048 ? 15 : 30; }
constexpr int GQ_NSMAX = 30;

// decode attention for one token with the G q heads of a kv head together (Inkling's k_attn_dec for G = 8, no relative
// table, no gate): a block a (kv head blockIdx.x, key split blockIdx.y), each K and V row read once for the G heads
// (k_attn: once a q head). Chunks of CK = 64 keys; thread (key slot g = tid / 16, 8 dims part = tid % 16) issues its
// NI = 4 K and V rows at once. Scores by fdot2 (q rounded to f16), summed over the 16 parts by a halving exchange (each
// step keeps half the heads: 8 shuffles for 8 heads instead of 32), lanes 2h / 2h + 1 hold head h. Waves w take heads w
// and w + 4: max / exp / sum, the running (M, Z). p . V from registers, the key slots summed (shuffles, LDS). NS 1: the
// sink here; else the split's (max, sum, acc) to pb and the last block of the kv head (counter cnt[hk], reset by it)
// merges the NS splits with the sink. o fp32 [H][128] and its q8_1. Keys kp0 .. pos as k_attn (any NS is correct).
template <int G>
__global__ void __launch_bounds__(256) k_attn_gq(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos, int nswa, int ring, int R, float scale, const float * __restrict__ sink, float * __restrict__ o, Q8B * __restrict__ oq,
        float * __restrict__ pb, unsigned * __restrict__ cnt, const int * __restrict__ dpos) {
    static_assert(G == 8, "k_attn_gq: the halving exchange is written for 8 heads");
    constexpr int CK = 64, D = 128, NI = CK / 16;
    __shared__ float sc[G][CK];
    __shared__ float rm[G], rz[G], rc[G];
    __shared__ float sa[4][G][D];
    __shared__ float sw[G][GQ_NSMAX + 2];
    __shared__ int slast;
    if (dpos) pos = *dpos;
    if (blockIdx.z) {   // verify batch: token z at pos + z with its own q, o, oq rows, partials and counters
        const int tz = blockIdx.z, Hq = G * gridDim.x;
        pos += tz; q += (int64_t) tz * Hq * D; o += (int64_t) tz * Hq * D; oq += (int64_t) tz * (Hq * D / 32);
        pb += (int64_t) tz * Hq * GQ_NSMAX * (D + 2); cnt += tz * gridDim.x;
    }
    const int hk = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x, w = tid >> 6, l = tid & 63;
    const int kp0 = nswa ? max(0, pos - nswa + 1) : 0, nk = pos - kp0 + 1;
    const int NS = min((int) gridDim.y, gq_ns(nk)), ch = (nk + NS - 1) / NS;
    if (sp >= NS) return;
    const int ks = kp0 + sp * ch, ke = min(pos, ks + ch - 1);
    const int g = tid >> 4, part = tid & 15;
    h2t qh[G][4];
#pragma unroll
    for (int gg = 0; gg < G; ++gg) {
        const float4 * qp = (const float4 *) (q + (hk * G + gg) * D + part * 8);
        const float4 a = qp[0], b = qp[1];
        qh[gg][0] = h2t{(_Float16) a.x, (_Float16) a.y}; qh[gg][1] = h2t{(_Float16) a.z, (_Float16) a.w};
        qh[gg][2] = h2t{(_Float16) b.x, (_Float16) b.y}; qh[gg][3] = h2t{(_Float16) b.z, (_Float16) b.w};
    }
    float M[2] = {-INFINITY, -INFINITY}, Z[2] = {0.0f, 0.0f};   // wave w: heads w and w + 4 (all lanes)
    float ac[G][8];
#pragma unroll
    for (int gg = 0; gg < G; ++gg)
#pragma unroll
        for (int j = 0; j < 8; ++j) ac[gg][j] = 0.0f;
    const __half * kb = kc + (int64_t) hk * R * D + part * 8, * vb = vc + (int64_t) hk * R * D + part * 8;
    const bool b3 = part & 8, b2 = part & 4, b1 = part & 2;
    for (int c0 = ks; c0 <= ke; c0 += CK) {
        const int cn = min(CK, ke - c0 + 1);
        uint4 kr[NI], vr[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int k = g + 16 * i, kp = c0 + min(k, cn - 1), row = ring ? kp % ring : kp;
            kr[i] = *(const uint4 *) (kb + (int64_t) row * D);
            vr[i] = *(const uint4 *) (vb + (int64_t) row * D);
        }
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const h2t * hh = (const h2t *) &kr[i];
            float v[G];
#pragma unroll
            for (int gg = 0; gg < G; ++gg) {
                float t = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) t = __builtin_amdgcn_fdot2(qh[gg][j], hh[j], t, false);
                v[gg] = t;
            }
            float u[4], x2[2];
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float kp = b3 ? v[j + 4] : v[j], se = b3 ? v[j] : v[j + 4]; u[j] = kp + __shfl_xor(se, 8, 64); }
#pragma unroll
            for (int j = 0; j < 2; ++j) { const float kp = b2 ? u[j + 2] : u[j], se = b2 ? u[j] : u[j + 2]; x2[j] = kp + __shfl_xor(se, 4, 64); }
            float x = (b1 ? x2[1] : x2[0]) + __shfl_xor(b1 ? x2[0] : x2[1], 2, 64);
            x += __shfl_xor(x, 1, 64);
            const int k = g + 16 * i;
            if (!(part & 1) && k < cn) sc[part >> 1][k] = x * scale;   // head (b3 4 + b2 2 + b1) = part / 2
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int h = w + 4 * r;
            const float a = l < cn ? sc[h][l] : -INFINITY;
            float mx = a;
#pragma unroll
            for (int o2 = 1; o2 < 64; o2 <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o2, 64));
            const float mn = fmaxf(M[r], mx), cf = M[r] == -INFINITY ? 0.0f : expf(M[r] - mn);
            const float pa = l < cn ? expf(a - mn) : 0.0f;
            if (l < cn) sc[h][l] = pa;
            float zs = pa;
#pragma unroll
            for (int o2 = 1; o2 < 64; o2 <<= 1) zs += __shfl_xor(zs, o2, 64);
            Z[r] = Z[r] * cf + zs; M[r] = mn;
            if (l == 0) { rc[h] = cf; rm[h] = mn; rz[h] = Z[r]; }
        }
        __syncthreads();
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const float cf = rc[gg];
#pragma unroll
            for (int j = 0; j < 8; ++j) ac[gg][j] *= cf;
        }
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int k = g + 16 * i;
            if (k >= cn) continue;
            const __half2 * hh = (const __half2 *) &vr[i];
            float2 f[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) f[j] = __half22float2(hh[j]);
#pragma unroll
            for (int gg = 0; gg < G; ++gg) {
                const float p = sc[gg][k];
#pragma unroll
                for (int j = 0; j < 4; ++j) { ac[gg][2 * j] += p * f[j].x; ac[gg][2 * j + 1] += p * f[j].y; }
            }
        }
        __syncthreads();
    }
    // the 16 key slots: 4 in the wave (lanes part, part + 16, + 32, + 48), then the 4 waves
#pragma unroll
    for (int gg = 0; gg < G; ++gg)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = ac[gg][j];
            v += __shfl_xor(v, 16, 64);
            v += __shfl_xor(v, 32, 64);
            ac[gg][j] = v;
        }
    if (l < 16) {
#pragma unroll
        for (int gg = 0; gg < G; ++gg)
#pragma unroll
            for (int j = 0; j < 8; ++j) sa[w][gg][part * 8 + j] = ac[gg][j];
    }
    __syncthreads();
    if (NS == 1) {
#pragma unroll
        for (int r = 0; r < G * D / 256; ++r) {
            const int j = tid + 256 * r, gg = j / D, d = j % D, h = hk * G + gg;
            const float sk = sink[h], Mx = fmaxf(rm[gg], sk), c = expf(rm[gg] - Mx), zz = rz[gg] * c + expf(sk - Mx);
            const float val = ((sa[0][gg][d] + sa[1][gg][d]) + (sa[2][gg][d] + sa[3][gg][d])) * (c / zz);
            o[h * D + d] = val;
            q8_store(val, oq, h * D + d);
        }
        return;
    }
    for (int j = tid; j < G * D; j += 256) {
        const int gg = j / D, d = j % D;
        float * pp = pb + ((int64_t) (hk * G + gg) * NS + sp) * (D + 2);
        pp[2 + d] = (sa[0][gg][d] + sa[1][gg][d]) + (sa[2][gg][d] + sa[3][gg][d]);
        if (d == 0) { pp[0] = ks <= ke ? rm[gg] : -INFINITY; pp[1] = ks <= ke ? rz[gg] : 0.0f; }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) slast = atomicAdd(cnt + hk, 1u) == (unsigned) (NS - 1);
    __syncthreads();
    if (!slast) return;
    if (tid == 0) cnt[hk] = 0;   // the next call's count
    __threadfence();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = l, h = hk * G + w + 4 * r;
        const float * vp = pb + (int64_t) h * NS * (D + 2);
        const float Mi = i < NS ? vp[i * (D + 2)] : -INFINITY, Zi = i < NS ? vp[i * (D + 2) + 1] : 0.0f, skh = sink[h];
        float Mx = fmaxf(Mi, skh);
#pragma unroll
        for (int o2 = 1; o2 < 64; o2 <<= 1) Mx = fmaxf(Mx, __shfl_xor(Mx, o2, 64));
        const float c = Mi == -INFINITY ? 0.0f : expf(Mi - Mx);
        float zz = Zi * c;
#pragma unroll
        for (int o2 = 1; o2 < 64; o2 <<= 1) zz += __shfl_xor(zz, o2, 64);
        zz += expf(skh - Mx);
        if (i < NS) sw[w + 4 * r][i] = c / zz;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < G * D / 256; ++r) {
        const int j = tid + 256 * r, gg = j / D, d = j % D, h = hk * G + gg;
        const float * vp = pb + (int64_t) h * NS * (D + 2) + 2 + d;
        float b = 0.0f;
        for (int i = 0; i < NS; ++i) b += vp[i * (D + 2)] * sw[gg][i];
        o[h * D + d] = b;
        q8_store(b, oq, h * D + d);
    }
}
