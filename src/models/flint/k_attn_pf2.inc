// Include next to k_attn_gq.inc, after flint.hip's h2t typedef.
// One (KV head, 16 tokens) block, 8 wave64s. Each 16-lane group owns
// four heads of one token. Each lane computes 4 x 4 scores and 4 x 8 outputs.
constexpr int PF2_TQ = 16;
constexpr int PF2_THREADS = 512;
typedef _Float16 pf2_h8 __attribute__((ext_vector_type(8)));

// Two consecutive logical keys, possibly on opposite sides of the ring.
// Duplicate the last real row for padding. Its padded logits are masked.
__device__ __forceinline__ int2 pf2_rows(int kb, int last, int pair, int ring) {
    const int kp = kb + min(2 * pair, last - kb);
    const int a = ring ? kp % ring : kp;
    const int b = a + (kp < last);
    return make_int2(a, ring && b == ring ? 0 : b);
}

__device__ __forceinline__ h2t pf2_pair(pf2_h8 x, int i) {
    return h2t{x[2 * i], x[2 * i + 1]};
}

__global__ void __launch_bounds__(PF2_THREADS, 2) k_attn_pf2(
        const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int H, int T, int pos0, int nswa, int ring, int R, const float * __restrict__ sink,
        float scale, float * __restrict__ o) {
    constexpr int D = 128, G = 8, KT = 64, N = PF2_THREADS / 16;
    static_assert(N * 4 == PF2_TQ * G && N * 2 == KT && sizeof(pf2_h8) == 16, "PF2 tile");
    // Exactly 32 + 16 + 16 KiB. K and the packed probabilities have
    // disjoint lifetimes. LDS indices count 16-byte packets.
    __shared__ pf2_h8 qs[N * 4 * 16];   // [group][head in group][8 dims]
    __shared__ pf2_h8 kp[KT * 16];      // K [key][8 dims] or P [group][key pair]
    __shared__ pf2_h8 vs[N * 2 * 16];   // [key pair][low/high four dims][lane]

    const int tid = threadIdx.x, group = tid >> 4, lane = tid & 15;
    const int hk = blockIdx.x, t0 = blockIdx.y * PF2_TQ;
    const int t = t0 + (group >> 1), h0 = hk * G + (group & 1) * 4;
    // Inactive groups still stage K/V and participate in every barrier.
    const int tq = min(t, T - 1);
    const int pos = pos0 + tq, first = pos0 + t0, last = pos0 + (min(t0 + PF2_TQ, T) - 1);
    const int lo = nswa ? max(0, pos - nswa + 1) : 0;
    const int start = nswa ? max(0, first - nswa + 1) : 0;
    const int common = nswa ? max(0, last - nswa + 1) : 0;

    // XOR within each eight-packet bank cycle. At a fixed depth the
    // four Q rows broadcast within a group, and lane i reads keys 4i..4i+3.
    const int qxor = group & 7, kxor = lane & 7;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 * src = (const float4 *) (q + ((int64_t) tq * H + h0 + g) * D + lane * 8);
        const float4 a = src[0], b = src[1];
        qs[group * 64 + g * 16 + (lane ^ qxor)] =
            pf2_h8{(_Float16) a.x, (_Float16) a.y, (_Float16) a.z, (_Float16) a.w,
                   (_Float16) b.x, (_Float16) b.y, (_Float16) b.z, (_Float16) b.w};
    }

    // Both sentinels are far below any scaled dot of finite halves. On an
    // empty tile the max stays put and exp(masked - m) underflows to zero.
    constexpr float initial = -1.0e30f, masked = -2.0e30f;
    float m[4], z[4], acc[4][8];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        m[g] = initial;
        z[g] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[g][d] = 0.0f;
    }

    const pf2_h8 * keys = (const pf2_h8 *) (kc + (int64_t) hk * R * D);
    const pf2_h8 * vals = (const pf2_h8 *) (vc + (int64_t) hk * R * D);
    // Group u loads keys 2u and 2u+1. Both are scored by lane u/2.
    const int kw = group * 32 + (lane ^ ((group >> 1) & 7));
    const int pwxor = (group & 1) << 2;
    const int pw = group * 32 + (lane ^ pwxor);
    // Rotate K/V tile traversal order across query-tile blocks for higher L2 cache hit rate
    // (ported from llama.cpp #32407 / 054a1babf). Online softmax is invariant to tile order.
    const int n_tiles = (last - start) / KT + 1;
    int tile_i = (n_tiles > 4) ? ((int) blockIdx.y % n_tiles) : 0;
    int kb = start + tile_i * KT;
    int2 rows = pf2_rows(kb, last, group, ring);
    pf2_h8 k0 = keys[(int64_t) rows.x * 16 + lane];
    pf2_h8 k1 = keys[(int64_t) rows.y * 16 + lane];

#pragma unroll 1
    for (int it = 0; it < n_tiles; ++it) {
        const bool more = (it + 1) < n_tiles;
        const int next_tile = (tile_i + 1 == n_tiles) ? 0 : (tile_i + 1);
        const int kb_next = start + next_tile * KT;
        __syncthreads();  // previous P and V reads finished
        kp[kw] = k0;
        kp[kw + 16] = k1;
        __syncthreads();  // Q and K ready

        // Fetch V while computing QK. Each group loads two whole cache rows.
        const pf2_h8 v0 = vals[(int64_t) rows.x * 16 + lane];
        const pf2_h8 v1 = vals[(int64_t) rows.y * 16 + lane];
        float s[4][4] = {};
        // Eight packet reads feed 64 dot2 instructions. Keep just one
        // depth slice in the source loop to bound the number of live VGPRs.
#pragma unroll 1
        for (int c = 0; c < 16; ++c) {
            pf2_h8 qr[4], kr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qr[i] = qs[group * 64 + i * 16 + (c ^ qxor)];
                kr[i] = kp[lane * 64 + i * 16 + (c ^ kxor)];
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const h2t a = pf2_pair(qr[g], e);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        s[g][j] = __builtin_amdgcn_fdot2(a, pf2_pair(kr[j], e), s[g][j], false);
                }
            }
        }

        // V[pair][d] holds (V[2*pair][d], V[2*pair+1][d]).
        vs[group * 32 + lane] = __builtin_shufflevector(v0, v1, 0, 8, 1, 9, 2, 10, 3, 11);
        vs[group * 32 + lane + 16] = __builtin_shufflevector(v0, v1, 4, 12, 5, 13, 6, 14, 7, 15);
        __syncthreads();  // all waves are done with K, kp can now hold P

#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[g][j] *= scale;

        // The intersection of all live rows' valid intervals is [common, first].
        // Compare relative positions so the last padded key need never be formed.
        if (kb < common || first - kb < KT - 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = lane * 4 + j;
                const bool valid = k >= lo - kb && k <= pos - kb;
#pragma unroll
                for (int g = 0; g < 4; ++g) s[g][j] = valid ? s[g][j] : masked;
            }
        }

        // Packet j from lane i contains four heads' weights for key
        // pair 2*i+j. The two halves of each group's LDS row hold j=0,1.
        pf2_h8 p0 = {}, p1 = {};
        bool group_active = false;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float mx = fmaxf(fmaxf(s[g][0], s[g][1]), fmaxf(s[g][2], s[g][3]));
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 64));
            const float mn = fmaxf(m[g], mx), cf = expf(m[g] - mn);
            if (mx > initial * 0.5f && (mx - mn) > -11.0f) group_active = true;
            m[g] = mn;
#pragma unroll
            for (int d = 0; d < 8; ++d) acc[g][d] *= cf;
            float w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = expf(s[g][j] - mn);
            // The common max lets each lane carry its share of Z to the end.
            z[g] = z[g] * cf + ((w[0] + w[1]) + (w[2] + w[3]));
            // Round P only for PV. Scale by 2^15 to retain small weights
            // in half precision and undo the scaling once after the loop.
            p0[2 * g]     = (_Float16) (w[0] * 32768.0f);
            p0[2 * g + 1] = (_Float16) (w[1] * 32768.0f);
            p1[2 * g]     = (_Float16) (w[2] * 32768.0f);
            p1[2 * g + 1] = (_Float16) (w[3] * 32768.0f);
        }
        kp[pw] = p0;
        kp[pw + 16] = p1;
        __syncthreads();  // P and V ready

        // Start the next K loads before the independent PV work.
        if (more) {
            rows = pf2_rows(kb_next, last, group, ring);
            k0 = keys[(int64_t) rows.x * 16 + lane];
            k1 = keys[(int64_t) rows.y * 16 + lane];
        }
        // SpargeAttn Stage-2 wave-uniform online softmax PV tile skip (e^-11 ~= 1.67e-5).
        if (__any(group_active)) {
#pragma unroll 1
            for (int i = 0; i < 16; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int pair = 2 * i + j;
                    const pf2_h8 p = kp[group * 32 + (i ^ pwxor) + j * 16];
                    const pf2_h8 a = vs[pair * 32 + lane], b = vs[pair * 32 + lane + 16];
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const h2t w = pf2_pair(p, g);
#pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            acc[g][d] = __builtin_amdgcn_fdot2(w, pf2_pair(a, d), acc[g][d], false);
                            acc[g][d + 4] = __builtin_amdgcn_fdot2(w, pf2_pair(b, d), acc[g][d + 4], false);
                        }
                    }
                }
            }
        }
        if (!more) break;
        tile_i = next_tile;
        kb = kb_next;
    }

    // XORs stay inside a complete group of 16. The sink has no numerator.
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int x = 1; x < 16; x <<= 1) z[g] += __shfl_xor(z[g], x, 64);
        const float sk = sink[h0 + g], mx = fmaxf(m[g], sk), cm = expf(m[g] - mx);
        const float norm = (cm / (z[g] * cm + expf(sk - mx))) * (1.0f / 32768.0f);
        if (t < T) {
            float4 * dst = (float4 *) (o + ((int64_t) t * H + h0 + g) * D + lane * 8);
            dst[0] = make_float4(acc[g][0] * norm, acc[g][1] * norm, acc[g][2] * norm, acc[g][3] * norm);
            dst[1] = make_float4(acc[g][4] * norm, acc[g][5] * norm, acc[g][6] * norm, acc[g][7] * norm);
        }
    }
}
