// Include after h2t, Q8B and q8_store. One CTA per (KV head, key split).
constexpr int VT_NSMAX = 30;
constexpr int VT_PB_FLOATS = 8 * 32 * VT_NSMAX * (128 + 2);
__host__ __device__ inline int vt_ns(int nk) {
    return nk <= 128 ? 1 : nk <= 256 ? 2 : nk <= 512 ? 4 :
           nk <= 1024 ? 8 : nk <= 2048 ? 15 : VT_NSMAX;
}

typedef _Float16 vt_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 vt_h4 __attribute__((ext_vector_type(4)));
typedef float vt_f2 __attribute__((ext_vector_type(2)));
typedef float vt_f4 __attribute__((ext_vector_type(4)));

// 16 groups of 16 lanes. A group owns H heads, a lane scores K keys per
// head and accumulates 8 output dimensions. K and V reuse the same storage.
template<int H, int K, class P>
struct vt_tile {
    vt_h8 q[16 * H * 16];       // [group][head][depth packet]
    vt_h8 kv[16 * K * 16];      // K [key][packet] or V [pair][half][lane]
    P p[16 * (K / 2) * 16];    // [group][pair within lane][source lane]
};

union vt_lds {
    vt_tile<1, 4, vt_f2> small;
    vt_tile<2, 4, vt_h4> medium;
    vt_tile<4, 2, vt_h8> large;
    float direct[64][128];
    struct {
        int last;
        float weight[64][32];
    } merge;
};
static_assert(sizeof(vt_lds) == 32768 && VT_NSMAX <= 32, "VT LDS / merge shape");

__device__ __forceinline__ h2t vt_pair(vt_h8 a, int j) {
    return h2t{a[2 * j], a[2 * j + 1]};
}

// Loader group g covers K consecutive keys. All groups load, even if they
// have no query. A short tile is zero-filled without reading past the split.
template<int K>
__device__ __forceinline__ void vt_load(const vt_h8 *src, unsigned base, int left,
        int ring, int group, int lane, vt_h8 (&v)[K]) {
    if (!ring && left >= 16 * K) {
        const vt_h8 *a = src + (int64_t) (base + group * K) * 16 + lane;
#pragma unroll
        for (int j = 0; j < K; ++j) v[j] = a[j * 16];
        return;
    }
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int k = group * K + j;
        v[j] = vt_h8{};
        if (k < left) {
            const unsigned kp = base + k, row = ring ? kp % (unsigned) ring : kp;
            v[j] = src[(int64_t) row * 16 + lane];
        }
    }
}

// For one head per group reproduce gq's four dot2s per depth packet,
// then add packets in XOR order 8,4,2,1. The four components are four keys.
__device__ __forceinline__ vt_f4 vt_part(const vt_h8 *q, const vt_h8 *k, int qc, int kc) {
    const vt_h8 a = q[qc];
    vt_f4 x = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const vt_h8 b = k[j * 16 + kc];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            x[j] = __builtin_amdgcn_fdot2(vt_pair(a, e), vt_pair(b, e), x[j], false);
    }
    return x;
}

template<int H, int K>
__device__ __forceinline__ void vt_scores(const vt_h8 *q, const vt_h8 *k,
        int qx, int kx, float (&s)[H][K]) {
    if (H == 1) {
        vt_f4 even = {}, odd = {}, prev = {};
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int c = ((i >> 1) + 4 * (i & 1));
            const vt_f4 a = vt_part(q, k, c ^ qx, c ^ kx)
                          + vt_part(q, k, (c + 8) ^ qx, (c + 8) ^ kx);
            if (!(i & 1)) prev = a;
            else if (i & 2) odd += prev + a;
            else even += prev + a;
        }
        const vt_f4 x = even + odd;
#pragma unroll
        for (int j = 0; j < K; ++j) s[0][j] = x[j];
        return;
    }
    // Keep only one depth slice live. A Q packet feeds K keys and a K
    // packet feeds H heads, with the same K tile shared across all groups.
#pragma unroll 1
    for (int c = 0; c < 16; ++c) {
        vt_h8 a[H], b[K];
#pragma unroll
        for (int g = 0; g < H; ++g) a[g] = q[g * 16 + (c ^ qx)];
#pragma unroll
        for (int j = 0; j < K; ++j) b[j] = k[j * 16 + (c ^ kx)];
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int g = 0; g < H; ++g)
#pragma unroll
                for (int j = 0; j < K; ++j)
                    s[g][j] = __builtin_amdgcn_fdot2(vt_pair(a[g], e), vt_pair(b[j], e), s[g][j], false);
    }
}

// P is a float pair for T <= 2, otherwise H pairs of scaled halves.
__device__ __forceinline__ float vt_pv(vt_f2 p, int, h2t v, float a) {
    return fmaf(p[1], (float) v[1], fmaf(p[0], (float) v[0], a));
}
template<class P>
__device__ __forceinline__ float vt_pv(P p, int g, h2t v, float a) {
    return __builtin_amdgcn_fdot2(h2t{p[2 * g], p[2 * g + 1]}, v, a, false);
}

template<int H, int K, class P>
__device__ __forceinline__ void vt_split(vt_tile<H, K, P> &tile, vt_lds &sm,
        const float *q, const __half *kc, const __half *vc, int T, int pos0,
        int nswa, int ring, int R, float scale, const float *sink, float *part, float *stats) {
    constexpr int KT = 16 * K;
    constexpr float ps = H == 1 ? 1.0f : 32768.0f;
    const int hk = blockIdx.x, sp = blockIdx.y, ns = gridDim.y;
    const int group = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const int t = group * H / 8, h0 = hk * 8 + (group * H) % 8;
    const bool live = t < T;

    // Work in offsets from kp0(0). Only cache loads need absolute positions.
    const int first = nswa ? max(0, pos0 - nswa + 1) : 0;
    const int end0 = pos0 - first, n = end0 + T;
    const int ch = 1 + (n - 1) / ns, ks = min(n, sp * ch), ke = ks + min(ch, n - ks);
    const int pos = end0 + min(t, T - 1), lo = nswa ? max(0, pos - nswa + 1) : 0;
    const int common = nswa ? max(0, n - nswa) : 0;
    const int qx = group & 7, kx = lane & 7;
    const int px = (group & 3) * (sizeof(P) == 16 ? 2 : 4);
    if (live && ks < ke) {
#pragma unroll
        for (int g = 0; g < H; ++g) {
            const float4 *src = (const float4 *) (q + (t * 32 + h0 + g) * 128 + lane * 8);
            const float4 a = src[0], b = src[1];
            tile.q[(group * H + g) * 16 + (lane ^ qx)] =
                vt_h8{(_Float16) a.x, (_Float16) a.y, (_Float16) a.z, (_Float16) a.w,
                      (_Float16) b.x, (_Float16) b.y, (_Float16) b.z, (_Float16) b.w};
        }
    }
    float m[H], z[H] = {}, acc[H][8] = {};
#pragma unroll
    for (int g = 0; g < H; ++g) m[g] = -INFINITY;
    const vt_h8 *keys = (const vt_h8 *) (kc + (int64_t) hk * R * 128);
    const vt_h8 *vals = (const vt_h8 *) (vc + (int64_t) hk * R * 128);
    vt_h8 next[K];
    if (ks < ke) vt_load(keys, (unsigned) first + ks, ke - ks, ring, group, lane, next);
#pragma unroll 1
    for (int kb = ks; kb < ke; kb += KT) {
        const int left = ke - kb, cn = min(KT, left);
        const bool use = live && kb <= pos && lo < kb + cn;
        __syncthreads();  // done reading V from the preceding tile
#pragma unroll
        for (int j = 0; j < K; ++j)
            tile.kv[(group * K + j) * 16 + (lane ^ qx)] = next[j];
        __syncthreads();  // K and Q ready

        vt_h8 v[K];
        vt_load(vals, (unsigned) first + kb, left, ring, group, lane, v);
        float s[H][K] = {};
        if (use) vt_scores(tile.q + group * H * 16, tile.kv + lane * K * 16, qx, kx, s);
        __syncthreads();  // release K before writing V
#pragma unroll
        for (int j = 0; j < K; j += 2) {
            const int i = (group * K + j) * 16 + lane;
            tile.kv[i] = __builtin_shufflevector(v[j], v[j + 1], 0, 8, 1, 9, 2, 10, 3, 11);
            tile.kv[i + 16] = __builtin_shufflevector(v[j], v[j + 1], 4, 12, 5, 13, 6, 14, 7, 15);
        }

        // The entire 16-lane group skips an empty intersection. Otherwise
        // it has a finite maximum, even if this lane has no valid keys.
        if (use) {
#pragma unroll
            for (int g = 0; g < H; ++g)
#pragma unroll
                for (int j = 0; j < K; ++j) s[g][j] *= scale;
            if (cn < KT || kb < common || end0 - kb < KT - 1) {
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    const int k = lane * K + j;
                    const bool ok = k < cn && k >= lo - kb && k <= pos - kb;
#pragma unroll
                    for (int g = 0; g < H; ++g) if (!ok) s[g][j] = -INFINITY;
                }
            }
            P p[K / 2] = {};
#pragma unroll
            for (int g = 0; g < H; ++g) {
                float mx = s[g][0];
#pragma unroll
                for (int j = 1; j < K; ++j) mx = fmaxf(mx, s[g][j]);
#pragma unroll
                for (int x = 1; x < 16; x <<= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 64));
                const float mn = fmaxf(m[g], mx), cf = expf(m[g] - mn);
                m[g] = mn;
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[g][d] *= cf;
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    const float w = expf(s[g][j] - mn);
                    sum += w;
                    p[j / 2][2 * g + (j & 1)] = w * ps;
                }
                z[g] = z[g] * cf + sum;
            }
#pragma unroll
            for (int j = 0; j < K / 2; ++j)
                tile.p[(group * (K / 2) + j) * 16 + (lane ^ px)] = p[j];
        }
        __syncthreads();  // P and V ready
        if (left > KT)
            vt_load(keys, (unsigned) first + kb + KT, left - KT, ring, group, lane, next);
        if (use) {
#pragma unroll 1
            for (int i = 0; i < 16; ++i) {
#pragma unroll
                for (int j = 0; j < K / 2; ++j) {
                    const P p = tile.p[(group * (K / 2) + j) * 16 + (i ^ px)];
                    const int r = (i * K + 2 * j) * 16 + lane;
                    const vt_h8 a = tile.kv[r], b = tile.kv[r + 16];
#pragma unroll
                    for (int g = 0; g < H; ++g)
#pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            acc[g][d] = vt_pv(p, g, vt_pair(a, d), acc[g][d]);
                            acc[g][d + 4] = vt_pv(p, g, vt_pair(b, d), acc[g][d + 4]);
                        }
                }
            }
        }
        if (left <= KT) break;
    }

    if (ns == 1) __syncthreads();  // reuse the tile for contiguous q8_store lanes
    if (live) {
#pragma unroll
        for (int g = 0; g < H; ++g) {
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) z[g] += __shfl_xor(z[g], x, 64);
            const int row = group * H + g, slot = row * ns + sp;
            float norm = 1.0f / ps;
            float *out;
            if (ns == 1) {
                const float sk = sink[h0 + g], mx = fmaxf(m[g], sk), c = expf(m[g] - mx);
                norm *= c / (z[g] * c + expf(sk - mx));
                out = sm.direct[row];
            } else {
                if (!lane) { stats[2 * slot] = m[g]; stats[2 * slot + 1] = z[g]; }
                out = part + slot * 128;
            }
            float4 *dst = (float4 *) (out + lane * 8);
#pragma unroll
            for (int i = 0; i < 8; i += 4)
                dst[i / 4] = make_float4(acc[g][i] * norm, acc[g][i + 1] * norm,
                                         acc[g][i + 2] * norm, acc[g][i + 3] * norm);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_attn_vt(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int T, int pos0, int nswa, int ring, int R, float scale, const float * __restrict__ sink,
        float * __restrict__ o, Q8B * __restrict__ oq, float * __restrict__ pb, unsigned * __restrict__ cnt) {
    __shared__ vt_lds sm;
    const int tid = threadIdx.x, hk = blockIdx.x, ns = gridDim.y;
    // Within a KV head: [64][ns][128] numerators, then [64][ns][2] (M,Z).
    float *part = pb + hk * 64 * ns * 130, *stats = part + 64 * ns * 128;
    if (T <= 2) vt_split(sm.small, sm, q, kc, vc, T, pos0, nswa, ring, R, scale, sink, part, stats);
    else if (T <= 4) vt_split(sm.medium, sm, q, kc, vc, T, pos0, nswa, ring, R, scale, sink, part, stats);
    else vt_split(sm.large, sm, q, kc, vc, T, pos0, nswa, ring, R, scale, sink, part, stats);

    if (ns > 1) {
        __threadfence();  // every writer publishes before the CTA signals
        __syncthreads();
        if (!tid) sm.merge.last = atomicAdd(cnt + hk, 1u) == (unsigned) (ns - 1);
        __syncthreads();
        if (!sm.merge.last) return;
        if (!tid) cnt[hk] = 0;
        __threadfence();

        // One half-wave per head, one lane per split. Include the sink in
        // the maximum, and add its mass once after reducing the real keys.
        const int g = tid >> 5, i = tid & 31;
        const float sk = sink[hk * 8 + g];
        const volatile float *ms = stats;
        for (int t = 0; t < T; ++t) {
            const int row = t * 8 + g, j = 2 * (row * ns + i);
            const float mi = i < ns ? ms[j] : -INFINITY, zi = i < ns ? ms[j + 1] : 0.0f;
            float mx = fmaxf(mi, sk);
#pragma unroll
            for (int x = 1; x < 32; x <<= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 64));
            const float c = zi == 0.0f ? 0.0f : expf(mi - mx);
            float den = zi * c;
#pragma unroll
            for (int x = 1; x < 32; x <<= 1) den += __shfl_xor(den, x, 64);
            if (i < ns) sm.merge.weight[row][i] = c / (den + expf(sk - mx));
        }
    }
    __syncthreads();  // normalized split weights, or the direct output

    // Two waves per head, four heads per thread. Every 32-lane group
    // quantizes one contiguous, aligned block within a single token.
    const int d = tid & 127, parity = tid >> 7;
    const volatile float *num = part;
    for (int t = 0; t < T; ++t) {
        float b[4] = {};
        if (ns > 1) {
#pragma unroll 4
            for (int i = 0; i < ns; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row = t * 8 + parity + 2 * j;
                    b[j] += num[(row * ns + i) * 128 + d] * sm.merge.weight[row][i];
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sm.direct[t * 8 + parity + 2 * j][d];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h = hk * 8 + parity + 2 * j, col = h * 128 + d;
            o[t * 4096 + col] = b[j];
            q8_store(b[j], oq + t * (4096 / 32), col);
        }
    }
}
