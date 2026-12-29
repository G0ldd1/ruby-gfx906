// MoE prefill MMQ (Inkling expert matrices). Included by mv_mmq.cuh after mv_fast.inc (uses its helpers).
//
// One item = (expert e, first row r0, rows nr <= NC) of the rows gathered by expert (inkling.hip). One wave a block,
// one lane a weight row (a v4 64-row group, blockIdx.x), so a lane's weights are its own registers as in the matvecs.
// Per superblock (64 weights for NVFP4 and Q8_0) the lane loads its row's words once, decodes them once to 16 int8
// dwords + the block scales, then dots them against all nr columns; the columns' q8_1 activations go through scalar
// loads (uniform addresses: SGPR operands of v_dot4, shared by the 64 lanes, no LDS). The next superblock's words are
// loaded while this one is computed. The weight tile is reused NC times (the items kernel: 8 times, and it decodes the
// weights once a column unless the compiler merges the decodes), there is no split-K and no reduction.
//
// Arithmetic: integer sums of 16 (NVFP4, one ue4m3 scale each) or 32 (Q8_0) weights, then float scaling; the K order
// is sequential (the matvecs split K over the waves of a block), so the results differ from the matvec path by
// rounding only (KLD gate, not bit-identity).
//   NVFP4, a q8_1 block ib (32 weights, halves a / b): acc += (dw_a * float(sum_a) + dw_b * float(sum_b)) * dy
//   Q8_0,  a q8_1 block ib (one Q8_0 block):            acc += (dw * dy) * float(sum)

#ifndef G9_MMQ_WPE
#define G9_MMQ_WPE 2   // waves per SIMD the MMQ kernels are built for (2: <= 128 VGPRs; 3 (<= 84) may fit NC <= 32: try it)
#endif

// plain (temporal) loads: unlike the matvecs, an expert's next item reads the same weights again, so let L2 keep them
template <int W>
static __device__ __forceinline__ void mmq_load(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = ((const GAS u32x4 *) (sb + q * 1024))[lane];
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * Q; w < W; ++w) wv[w] = ((const GAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256))[lane];
}

// a column's q8_1 block ib of the superblock: yq[ib * 9] = ds (half2: d, d * sum), yq[ib * 9 + 1 + i] = qs ints
#define MQ(ib, i) yq[(ib) * 9 + 1 + (i)]
#define MD(ib) h2f_bits((uint32_t) yq[(ib) * 9] & 0xFFFFu)

template <ggml_type T> struct Mmq { static constexpr bool ok = false; };
// 64-weight parts a superblock (decoded and dotted one at a time): 1, Q2_0 2 (its blocks are 64 weights, g = 2)
template <ggml_type T> constexpr int mmq_parts = 1;
template <> inline constexpr int mmq_parts<GGML_TYPE_Q2_0> = 2;

// ---- NVFP4 (g = 1, W = 9): d[4] ue4m3 @0 (one a 16 weights), qs[32] @4. Sub-block is (16 weights): bytes 4 + 8 is ..
// + 7, low nibbles weights 0..7, high nibbles 8..15 (Fast<NVFP4>::block). q[8 ib + i] pairs with the q8_1 int MQ(ib, i).
template <> struct Mmq<GGML_TYPE_NVFP4> {
    static constexpr bool ok = true;
    static constexpr int NS = 4;
    static __device__ __forceinline__ void decode(const uint32_t * w, int (&q)[16], float (&d)[NS]) {
        const uint32_t t[4] = {0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu};   // kvalues_fp4 (as Fast<NVFP4>)
#pragma unroll
        for (int is = 0; is < 4; ++is) {
            const uint32_t q0 = w[1 + 2 * is], q1 = w[2 + 2 * is];
            q[4 * is + 0] = tab16(q0 & 0x0F0F0F0Fu, t);          // weights 0..3   <-> MQ(ib, i8 + 0)
            q[4 * is + 1] = tab16(q1 & 0x0F0F0F0Fu, t);          // weights 4..7   <-> MQ(ib, i8 + 1)
            q[4 * is + 2] = tab16((q0 >> 4) & 0x0F0F0F0Fu, t);   // weights 8..11  <-> MQ(ib, i8 + 2)
            q[4 * is + 3] = tab16((q1 >> 4) & 0x0F0F0F0Fu, t);   // weights 12..15 <-> MQ(ib, i8 + 3)
            d[is] = ggml_cuda_ue4m3_to_fp32((uint8_t) (w[0] >> (8 * is)));   // ggml's conversion (the Fast LDS table's)
        }
    }
    static __device__ __forceinline__ void dot(const int (&q)[16], const float (&d)[NS], const CAS int * yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int sa = 0, sb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) sa = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), sa, false);
#pragma unroll
            for (int i = 4; i < 8; ++i) sb = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), sb, false);
            const float c = fmaf(d[2 * ib + 1], (float) sb, d[2 * ib] * (float) sa);
            acc = fmaf(c, MD(ib), acc);
        }
    }
};

// ---- Q8_0 (g = 2, W = 17): block 0 d @0, qs @2..33 (unaligned: alignbyte); block 1 d @34, qs @36..67 (aligned)
template <> struct Mmq<GGML_TYPE_Q8_0> {
    static constexpr bool ok = true;
    static constexpr int NS = 2;
    static __device__ __forceinline__ void decode(const uint32_t * w, int (&q)[16], float (&d)[NS]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { q[i] = (int) rd32_(w, 2 + 4 * i); q[8 + i] = (int) w[9 + i]; }
        d[0] = h2f_bits(w[0] & 0xFFFFu);
        d[1] = h2f_bits(w[8] >> 16);
    }
    static __device__ __forceinline__ void dot(const int (&q)[16], const float (&d)[NS], const CAS int * yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), s, false);
            acc = fmaf(d[ib] * MD(ib), (float) s, acc);
        }
    }
};
// ---- IQ4_NL (g = 2, W = 9): block 0 d @0, qs[16] @2 (unaligned: alignbyte); block 1 d @18, qs @20 (aligned). qs byte i:
// low nibble = weight i, high nibble = weight 16 + i, each an index into kvalues_iq4nl (Fast<IQ4_NL>::block's tab16).
// One integer sum a q8_1 block (the matvec sums its two 16-weight halves in float), then acc += (d dy) * float(sum) as Q8_0.
template <> struct Mmq<GGML_TYPE_IQ4_NL> {
    static constexpr bool ok = true;
    static constexpr int NS = 2;
    static __device__ __forceinline__ void decode(const uint32_t * w, int (&q)[16], float (&d)[NS]) {
        const uint32_t t[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};   // kvalues_iq4nl
#pragma unroll
        for (int ib = 0; ib < 2; ++ib)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = rd32_(w, 18 * ib + 2 + 4 * i);
                q[8 * ib + i] = tab16(v & 0x0F0F0F0Fu, t);              // weights 4i .. 4i + 3       <-> MQ(ib, i)
                q[8 * ib + 4 + i] = tab16((v >> 4) & 0x0F0F0F0Fu, t);   // weights 16 + 4i .. 19 + 4i <-> MQ(ib, 4 + i)
            }
        d[0] = h2f_bits(w[0] & 0xFFFFu);
        d[1] = h2f_bits(w[4] >> 16);
    }
    static __device__ __forceinline__ void dot(const int (&q)[16], const float (&d)[NS], const CAS int * yq, float & acc) {
        Mmq<GGML_TYPE_Q8_0>::dot(q, d, yq, acc);
    }
};

// ---- Q2_0 (g = 2, W = 9): 64-weight blocks, so a superblock is 4 q8_1 blocks, taken as two parts (mmq_parts = 2), part
// p = block p: d @18p, qs[16] @18p + 2 (block 0 unaligned: alignbyte). Crumb k of qs byte m = weight 4m + k, value
// crumb - 1 (ggml's vec_dot_q2_0_q8_1 table 0x020100FF); q[m] = byte m's 4 weights (MQ(m / 8, m % 8)): the crumbs of a
// word's 4 bytes split by k, mapped, then a 4 x 4 byte transpose (v_perm). acc += (d dy) * float(sum) a q8_1 block.
template <> struct Mmq<GGML_TYPE_Q2_0> {
    static constexpr bool ok = true;
    static constexpr int NS = 1;
    static __device__ __forceinline__ void decode(const uint32_t * w, int p, int (&q)[16], float (&d)[NS]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = rd32_(w, 18 * p + 2 + 4 * i);   // qs bytes 4i .. 4i + 3
            uint32_t c[4];   // byte b of c[k] = crumb k of byte b of v, as int8 crumb - 1
#pragma unroll
            for (int k = 0; k < 4; ++k) c[k] = __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, (v >> (2 * k)) & 0x03030303u);
            const uint32_t lo01 = __builtin_amdgcn_perm(c[1], c[0], 0x05010400u), hi01 = __builtin_amdgcn_perm(c[1], c[0], 0x07030602u);
            const uint32_t lo23 = __builtin_amdgcn_perm(c[3], c[2], 0x05010400u), hi23 = __builtin_amdgcn_perm(c[3], c[2], 0x07030602u);
            q[4 * i + 0] = (int) __builtin_amdgcn_perm(lo23, lo01, 0x05040100u);   // byte 4i:     crumbs 0..3
            q[4 * i + 1] = (int) __builtin_amdgcn_perm(lo23, lo01, 0x07060302u);   // byte 4i + 1
            q[4 * i + 2] = (int) __builtin_amdgcn_perm(hi23, hi01, 0x05040100u);   // byte 4i + 2
            q[4 * i + 3] = (int) __builtin_amdgcn_perm(hi23, hi01, 0x07060302u);   // byte 4i + 3
        }
        d[0] = h2f_bits(p == 0 ? (w[0] & 0xFFFFu) : (w[4] >> 16));
    }
    static __device__ __forceinline__ void dot(const int (&q)[16], const float (&d)[NS], const CAS int * yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), s, false);
            acc = fmaf(d[0] * MD(ib), (float) s, acc);
        }
    }
};
#undef MQ
#undef MD

// items[blockIdx.y] = (e | nr << 16, r0); out row r0 + t (os floats apart), weight row blockIdx.x * 64 + lane
template <ggml_type T, int NC>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(G9_MMQ_WPE))) k_mmq_items(const uint8_t * __restrict__ W0,
        size_t mat_bytes, const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os,
        int N, int nsb, size_t rg_bytes) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1, SBQ = G * BPQ;
    static_assert(SBQ == 2 * mmq_parts<T> && mmq_parts<T> <= 2 && W * 4 == G * BS, "MMQ: a superblock is one or two 64-weight parts, whole words");
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y;
    if (nr == 0) return;   // a (0, 0) filler item: item lists built on the device, launched with an upper-bound count
    const int lane = threadIdx.x;
    const uint8_t * base = W0 + (size_t) e * mat_bytes + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) (y + (int64_t) r0 * ys);
    const int64_t yc = ys * 9;   // ints between columns
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    uint32_t wa[W], wb[W];
    mmq_load<W>(base, lane, wa);
    for (int j = 0; j < nsb; ++j) {
        if (j + 1 < nsb) mmq_load<W>(base + (size_t) (j + 1) * W * 256, lane, wb);
        int q[16];
        float d[Mmq<T>::NS];
        if constexpr (mmq_parts<T> == 1) Mmq<T>::decode(wa, q, d);
        else Mmq<T>::decode(wa, 0, q, d);
        const CAS int * yj = y0 + (int64_t) j * SBQ * 9;
#pragma unroll
        for (int c = 0; c < NC / 8; ++c)
            if (c * 8 < nr)   // uniform: nr is a multiple of 8 (rows padded by expert)
#pragma unroll
                for (int t = 0; t < 8; ++t) Mmq<T>::dot(q, d, yj + (int64_t) (c * 8 + t) * yc, acc[c * 8 + t]);
        if constexpr (mmq_parts<T> == 2) {   // Q2_0: the superblock's second 64-weight part (one part: the code above only)
            Mmq<T>::decode(wa, 1, q, d);
#pragma unroll
            for (int c = 0; c < NC / 8; ++c)
                if (c * 8 < nr)
#pragma unroll
                    for (int t = 0; t < 8; ++t) Mmq<T>::dot(q, d, yj + 2 * 9 + (int64_t) (c * 8 + t) * yc, acc[c * 8 + t]);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) wa[w] = wb[w];
    }
    const int row = blockIdx.x * 64 + lane;
    if (row >= N) return;
    float * o = out + (int64_t) r0 * os + row;
#pragma unroll
    for (int c = 0; c < NC / 8; ++c)
        if (c * 8 < nr)
#pragma unroll
            for (int t = 0; t < 8; ++t) o[(int64_t) (c * 8 + t) * os] = acc[c * 8 + t];
}

// ---- K-quant MMQ (Qwen4-35B-A3B experts: Q4_K / Q5_K gate and up, Q5_K / Q6_K down). Same scheme as k_mmq_items (a
// lane a weight row, an item (expert, r0, nr <= NC columns), activations through scalar loads), but a block is 256
// weights: it is decoded in 64-weight chunks (two q8_1 blocks: 16 int8 dwords + 4 floats), each chunk dotted against
// every column before the next is decoded. A block's words are loaded once (the v4 groups that cover it).
// Arithmetic (integer sums of 32 (Q4_K / Q5_K) or 16 (Q6_K) weights, then float scaling) differs from the matvec path
// (ggml's vec_dot_*_q8_1 order) by rounding only: KLD gate.
//   Q4_K / Q5_K, q8_1 block ib (one sub-block j):  acc += (d sc_j * sum) dy - dmin m_j (dy sum_y)   [q8_1 ds.y = dy sum_y]
//   Q6_K, q8_1 block ib (two 16-weight halves):    acc += (d sc_a * sum_a + d sc_b * sum_b) dy      [q - 32 in the bytes]

#ifndef G9_MMQK_WPE
#define G9_MMQK_WPE 2
#endif

#define MQ(ib, i) yq[(ib) * 9 + 1 + (i)]
#define MD(ib) h2f_bits((uint32_t) yq[(ib) * 9] & 0xFFFFu)
#define MS(ib) h2f_bits((uint32_t) yq[(ib) * 9] >> 16)

template <ggml_type T> struct Mmqk { static constexpr bool ok = false; };

// get_scale_min_k4 (ggml): sub-block j's 6-bit scale and min from the 12 scale bytes at byte S of w
static __device__ __forceinline__ void mmqk_scale_min(const uint32_t * w, int S, int j, int & sc, int & m) {
    if (j < 4) { sc = (int) rd8_(w, S + j) & 63; m = (int) rd8_(w, S + j + 4) & 63; }
    else {
        sc = ((int) rd8_(w, S + j + 4) & 0xF) | (((int) rd8_(w, S + j - 4) >> 6) << 4);
        m = ((int) rd8_(w, S + j + 4) >> 4) | (((int) rd8_(w, S + j) >> 6) << 4);
    }
}

// Q4_K (144 bytes): dm (half2: d, dmin) @0, scales[12] @4, qs[128] @16. Chunk c: qs bytes 32c .. 32c + 31, low nibbles
// = sub-block 2c (q8_1 block 0 of the chunk), high nibbles = sub-block 2c + 1.
template <> struct Mmqk<GGML_TYPE_Q4_K> {
    static constexpr bool ok = true;
    static constexpr int NS = 4;   // scale array size (the caller's float s[NS])
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[NS]) {
        const uint32_t dm = rd32_(w, B0);
        const float d = h2f_bits(dm & 0xFFFFu), dmin = h2f_bits(dm >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = rd32_(w, B0 + 16 + 32 * c + 4 * i);
            q[i] = (int) (v & 0x0F0F0F0Fu);
            q[8 + i] = (int) ((v >> 4) & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int sc, m;
            mmqk_scale_min(w, B0 + 4, 2 * c + k, sc, m);
            s[k] = d * (float) sc; s[2 + k] = dmin * (float) m;
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[NS], YP yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int t = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), t, false);
            acc = fmaf(s[ib] * (float) t, MD(ib), acc);
            acc = fmaf(-s[2 + ib], MS(ib), acc);
        }
    }
};

// Q5_K (176 bytes): dm @0, scales[12] @4, qh[32] @16, qs[128] @48. Weight l of sub-block 2c: low nibble of qs[32c + l]
// | bit 2c of qh[l] << 4; of sub-block 2c + 1: high nibble | bit 2c + 1 of qh[l] << 4.
template <> struct Mmqk<GGML_TYPE_Q5_K> {
    static constexpr bool ok = true;
    static constexpr int NS = 4;   // scale array size (the caller's float s[NS])
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[NS]) {
        const uint32_t dm = rd32_(w, B0);
        const float d = h2f_bits(dm & 0xFFFFu), dmin = h2f_bits(dm >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = rd32_(w, B0 + 48 + 32 * c + 4 * i), h = rd32_(w, B0 + 16 + 4 * i);
            q[i] = (int) ((v & 0x0F0F0F0Fu) | (((h >> (2 * c)) & 0x01010101u) << 4));
            q[8 + i] = (int) (((v >> 4) & 0x0F0F0F0Fu) | (((h >> (2 * c + 1)) & 0x01010101u) << 4));
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int sc, m;
            mmqk_scale_min(w, B0 + 4, 2 * c + k, sc, m);
            s[k] = d * (float) sc; s[2 + k] = dmin * (float) m;
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[NS], YP yq, float & acc) {
        Mmqk<GGML_TYPE_Q4_K>::dot(q, s, yq, acc);
    }
};

// Q6_K (210 bytes): ql[128] @0, qh[64] @128, scales[16] (int8) @192, d (half) @208. Half n (128 weights), l < 32:
// q1 = weight 128n + l (ql[64n + l] low, qh[32n + l] bits 0-1), q2 = + 32 (ql[64n + 32 + l] low, bits 2-3), q3 = + 64
// (ql[64n + l] high, bits 4-5), q4 = + 96 (ql[64n + 32 + l] high, bits 6-7); scale sc[8n + l / 16 + 0 / 2 / 4 / 6].
// Chunk c = 2n + hi: q8_1 block 0 = q1 (hi 0) / q3 (hi 1), block 1 = q2 / q4.
template <> struct Mmqk<GGML_TYPE_Q6_K> {
    static constexpr bool ok = true;
    static constexpr int NS = 4;   // scale array size (the caller's float s[NS])
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[NS]) {
        const int n = c >> 1, hi = c & 1;
        const float d = h2f_bits(rd16_(w, B0 + 208));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t l0 = rd32_(w, B0 + 64 * n + 4 * i), l1 = rd32_(w, B0 + 64 * n + 32 + 4 * i), h = rd32_(w, B0 + 128 + 32 * n + 4 * i);
            const uint32_t r0 = ((hi ? l0 >> 4 : l0) & 0x0F0F0F0Fu) | (((h >> (4 * hi)) & 0x03030303u) << 4);
            const uint32_t r1 = ((hi ? l1 >> 4 : l1) & 0x0F0F0F0Fu) | (((h >> (4 * hi + 2)) & 0x03030303u) << 4);
            q[i] = (int) (((r0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);   // bytes q - 32 (0..63 -> -32..31)
            q[8 + i] = (int) (((r1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        const int o = 8 * n + 4 * hi;   // block 0: sc[o], sc[o + 1]; block 1: sc[o + 2], sc[o + 3]
#pragma unroll
        for (int k = 0; k < 4; ++k) s[k] = d * (float) (int8_t) rd8_(w, B0 + 192 + o + k);
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[NS], YP yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int ta = 0, tb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) ta = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), ta, false);
#pragma unroll
            for (int i = 4; i < 8; ++i) tb = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), tb, false);
            acc = fmaf(fmaf(s[2 * ib + 1], (float) tb, s[2 * ib] * (float) ta), MD(ib), acc);
        }
    }
};
// IQ4_XS (136 bytes): d (half) @0, scales_h (u16) @2, scales_l[4] @4, qs[128] @8. Sub-block j (32 weights): qs bytes
// 16j .. 16j + 15, low nibbles = weights 0 .. 15, high = 16 .. 31, each an index into kvalues_iq4nl; scale d (ls_j - 32),
// ls_j = 4 bits of scales_l[j / 2] | 2 bits of scales_h << 4. Chunk c = sub-blocks 2c, 2c + 1. No mins.
// 3-perm hardware lookup (v_perm_b32): ignores high nibbles, no integer multiply.
static __device__ __forceinline__ int iq4nl_lut(uint32_t q) {
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel);   // -127 -104 -83 -65 | -49 -35 -22 -10
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);   //    1   13  25  38 |  53  69  89 113
    const uint32_t fs = ((q >> 1) & 0x04040404u) | 0x03020100u;
    return (int) __builtin_amdgcn_perm(hi, lo, fs);
}
template <> struct Mmqk<GGML_TYPE_IQ4_XS> {
    static constexpr bool ok = true;
    static constexpr int NS = 4;   // scale array size (the caller's float s[NS])
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[NS]) {
        const uint32_t w0 = rd32_(w, B0), sl = rd32_(w, B0 + 4);
        const float d = h2f_bits(w0 & 0xFFFFu);
        const uint32_t sh = w0 >> 16;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = rd32_(w, B0 + 8 + 16 * j + 4 * i);
                q[8 * k + i] = iq4nl_lut(v);
                q[8 * k + 4 + i] = iq4nl_lut(v >> 4);
            }
            const int ls = (int) ((sl >> (4 * j)) & 0xFu) | (int) (((sh >> (2 * j)) & 3u) << 4);
            s[k] = d * (float) (ls - 32);
        }
        s[2] = s[3] = 0.0f;
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[NS], YP yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int t = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), t, false);
            acc = fmaf(s[ib] * (float) t, MD(ib), acc);
        }
    }
};

// Q3_K (110 bytes, G = 2): hmask[32] @0, qs[64] @32, scales[12] @96, d (half) @108. Signed weights q - 4 in int8 (-4..3),
// 16 signed scales (sc - 32) per 16 weights: dot matches Q6_K (two 16-weight halves per q8_1 block, no min term).
template <> struct Mmqk<GGML_TYPE_Q3_K> {
    static constexpr bool ok = true;
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4]) {
        const float d = h2f_bits(rd16_(w, B0 + 108));
        const uint32_t s0 = rd32_(w, B0 + 96), s1 = rd32_(w, B0 + 100), s2 = rd32_(w, B0 + 104);
        const uint32_t km1 = 0x03030303u, km2 = 0x0F0F0F0Fu;
        uint32_t aux[4];
        aux[0] = (s0 & km2) | (((s2 >> 0) & km1) << 4);
        aux[1] = (s1 & km2) | (((s2 >> 2) & km1) << 4);
        aux[2] = ((s0 >> 4) & km2) | (((s2 >> 4) & km1) << 4);
        aux[3] = ((s1 >> 4) & km2) | (((s2 >> 6) & km1) << 4);
        const int n = c >> 1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int ib = 2 * c + k, j4 = ib & 3, sh = 2 * j4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t qsw = rd32_(w, B0 + 32 + 32 * n + 4 * i);
                const uint32_t hmw = rd32_(w, B0 + 4 * i);
                const uint32_t qu = ((qsw >> sh) & 0x03030303u) | (((hmw >> ib) & 0x01010101u) << 2);
                q[8 * k + i] = (int) (((qu | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int idx = 2 * ib + h;
                const int sc = (int) ((aux[idx >> 2] >> (8 * (idx & 3))) & 0xFFu) - 32;
                s[2 * k + h] = d * (float) sc;
            }
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[4], YP yq, float & acc) {
        Mmqk<GGML_TYPE_Q6_K>::dot(q, s, yq, acc);
    }
};

// Q2_K (84 bytes, G = 1): scales[16] @0 (lo4 scale, hi4 min per 16 weights), qs[64] @16, dm (d, dmin) @80.
// Per-16-weight mins need two 16-weight activation sums per q8_1 block (computed via sdot4 with 0x01010101).
template <> struct Mmqk<GGML_TYPE_Q2_K> {
    static constexpr bool ok = true;
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[8]) {
        const uint32_t dm = rd32_(w, B0 + 80);
        const float d = h2f_bits(dm & 0xFFFFu), dmin = h2f_bits(dm >> 16);
        const int n = c >> 1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int ib = 2 * c + k, j4 = ib & 3, sh = 2 * j4;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                q[8 * k + i] = (int) ((rd32_(w, B0 + 16 + 32 * n + 4 * i) >> sh) & 0x03030303u);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sc = rd8_(w, B0 + 2 * ib + h);
                s[2 * k + h] = d * (float) (sc & 0xFu);
                s[4 + 2 * k + h] = dmin * (float) (sc >> 4);
            }
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[8], YP yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int ta = 0, tb = 0, sa = 0, sb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int yv = MQ(ib, i);
                ta = __builtin_amdgcn_sdot4(q[8 * ib + i], yv, ta, false);
                sa = __builtin_amdgcn_sdot4(0x01010101, yv, sa, false);
            }
#pragma unroll
            for (int i = 4; i < 8; ++i) {
                const int yv = MQ(ib, i);
                tb = __builtin_amdgcn_sdot4(q[8 * ib + i], yv, tb, false);
                sb = __builtin_amdgcn_sdot4(0x01010101, yv, sb, false);
            }
            const float v = fmaf(s[2 * ib + 1], (float) tb, s[2 * ib] * (float) ta)
                          - fmaf(s[4 + 2 * ib + 1], (float) sb, s[4 + 2 * ib] * (float) sa);
            acc = fmaf(v, MD(ib), acc);
        }
    }
};

// codebook-grid types: the grid sits in LDS (k_mmqk_items loads it), decode takes it as lds
template <ggml_type T> constexpr int mmqk_lds = 0;
template <> inline constexpr int mmqk_lds<GGML_TYPE_IQ3_XXS> = 256;
template <> inline constexpr int mmqk_lds<GGML_TYPE_IQ3_S> = 512;
template <> inline constexpr int mmqk_lds<GGML_TYPE_IQ2_XXS> = 512;
template <> inline constexpr int mmqk_lds<GGML_TYPE_IQ2_XS> = 1024;
template <> inline constexpr int mmqk_lds<GGML_TYPE_IQ2_S> = 2048;

// IQ3_XXS (98 bytes): d (half) @0, qs[64] @2 (grid indices, 8 a sub-block), aux32[8] @66 (4 x 7 sign bits + 4-bit ls).
// Sub-block j: 8 grid words (4 weights each), signs from aux_j; scale d (ls + 0.5) / 2 (ggml dequant). No mins.
template <> struct Mmqk<GGML_TYPE_IQ3_XXS> {
    static constexpr bool ok = true;
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4], const uint32_t * lds) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t aux = rd32_(w, B0 + 66 + 4 * j);
            const uint32_t qa = rd32_(w, B0 + 2 + 8 * j), qb = rd32_(w, B0 + 6 + 8 * j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                q[8 * k + 2 * l] = apply_sgn(lds[(qq >> (16 * (l & 1))) & 0xFF], s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[(qq >> (16 * (l & 1) + 8)) & 0xFF], s8 >> 4);
            }
            s[k] = (float) (aux >> 28);
        }
        s[2] = s[3] = 0.0f;
    }
};

// IQ3_S (110 bytes): d @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106. Sub-block j: 9-bit indices (qs byte |
// qh_j bit << 8), sign bytes signs[4j .. 4j + 3]; scale d (1 + 2 sc_j). No mins.
template <> struct Mmqk<GGML_TYPE_IQ3_S> {
    static constexpr bool ok = true;
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[4], const uint32_t * lds) {
        const uint32_t sc = rd8_(w, B0 + 106 + c);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qh = rd8_(w, B0 + 66 + j), sg = rd32_(w, B0 + 74 + 4 * j);
            const uint32_t qa = rd32_(w, B0 + 2 + 8 * j), qb = rd32_(w, B0 + 6 + 8 * j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t i1 = ((qq >> (16 * (l & 1))) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
                const uint32_t i2 = ((qq >> (16 * (l & 1) + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                q[8 * k + 2 * l] = apply_sgn(lds[i1], sp & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[i2], sp >> 4);
            }
            s[k] = (float) ((sc >> (4 * k)) & 0x0F);
        }
        s[2] = s[3] = 0.0f;
    }
};
// IQ2_XXS / IQ2_XS / IQ2_S (codebook grids of 8 magnitudes, two words a grid entry in LDS): the integer scale math of
// Fast<T>::block (the matvec path), so each sub-block's integer sum is the same; s[4] = d, the ls values in s[0..3]
// (NS = 6; the other types keep NS = 4, so their code is unchanged).
// IQ2_XXS (66 bytes): d @0, per sub-block j 8 bytes @2 + 8j: 4 grid indices + aux32 (4 x 7 sign bits, ls in the top 4).
template <> struct Mmqk<GGML_TYPE_IQ2_XXS> {
    static constexpr bool ok = true;
    static constexpr int NS = 6;
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[NS], const uint32_t * lds) {
        s[4] = h2f_bits(rd16_(w, B0));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t q2 = rd32_(w, B0 + 2 + 8 * j), aux = rd32_(w, B0 + 6 + 8 * j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = (q2 >> (8 * l)) & 0xFF;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                q[8 * k + 2 * l] = apply_sgn(lds[2 * gi], s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[2 * gi + 1], s8 >> 4);
            }
            s[k] = (float) (int) (aux >> 27 | 1);
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[NS], YP yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int t = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), t, false);
            const int sumi = t * (int) s[ib] / 8;
            acc = fmaf(s[4] * (float) sumi, MD(ib), acc);
        }
    }
};
// two 16-weight halves a sub-block, ls0 / ls1 (s[2k], s[2k + 1]): (s0 ls0 + s1 ls1 + (s0 + s1) / 2) / 4
template <class YP> static __device__ __forceinline__ void mmqk_iq2_dot(const int (&q)[16], const float (&s)[6], YP yq, float & acc) {
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) s0 = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), s0, false);
#pragma unroll
        for (int i = 4; i < 8; ++i) s1 = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), s1, false);
        const int sumi = (s0 * (int) s[2 * ib] + s1 * (int) s[2 * ib + 1] + (s0 + s1) / 2) / 4;
        acc = fmaf(s[4] * (float) sumi, MD(ib), acc);
    }
}
// IQ2_XS (74 bytes): d @0, qs[32] u16 @2 (9-bit grid index | 7 sign bits << 9), scales[8] @66 (ls0 low nibble, ls1 high).
template <> struct Mmqk<GGML_TYPE_IQ2_XS> {
    static constexpr bool ok = true;
    static constexpr int NS = 6;
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[NS], const uint32_t * lds) {
        s[4] = h2f_bits(rd16_(w, B0));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qa = rd32_(w, B0 + 2 + 8 * j), qb = rd32_(w, B0 + 6 + 8 * j), sc = rd8_(w, B0 + 66 + j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t v = ((l < 2 ? qa : qb) >> (16 * (l & 1))) & 0xFFFF;
                const uint32_t gi = v & 0x1FF, s8 = ksigns8(v >> 9);
                q[8 * k + 2 * l] = apply_sgn(lds[2 * gi], s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[2 * gi + 1], s8 >> 4);
            }
            s[2 * k] = (float) (int) (sc & 0x0F);
            s[2 * k + 1] = (float) (int) (sc >> 4);
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[NS], YP yq, float & acc) { mmqk_iq2_dot(q, s, yq, acc); }
};
// IQ2_S (82 bytes): d @0, qs[32] @2 (grid low bytes), signs[32] @34, qh[8] @66 (2 high index bits each), scales[8] @74.
template <> struct Mmqk<GGML_TYPE_IQ2_S> {
    static constexpr bool ok = true;
    static constexpr int NS = 6;
    static __device__ __forceinline__ void decode(const uint32_t * w, int B0, int c, int (&q)[16], float (&s)[NS], const uint32_t * lds) {
        s[4] = h2f_bits(rd16_(w, B0));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qs = rd32_(w, B0 + 2 + 4 * j), sg = rd32_(w, B0 + 34 + 4 * j);
            const uint32_t qh = rd8_(w, B0 + 66 + j), sc = rd8_(w, B0 + 74 + j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                q[8 * k + 2 * l] = apply_sgn(lds[2 * gi], sp & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[2 * gi + 1], sp >> 4);
            }
            s[2 * k] = (float) (int) (sc & 0x0F);
            s[2 * k + 1] = (float) (int) (sc >> 4);
        }
    }
    template <class YP> static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[NS], YP yq, float & acc) { mmqk_iq2_dot(q, s, yq, acc); }
};
template <ggml_type T> static __device__ __forceinline__ void mmqk_lds_init(uint32_t * lds) {
    if constexpr (T == GGML_TYPE_IQ3_XXS) for (int i = threadIdx.x; i < 256; i += blockDim.x) lds[i] = iq3xxs_grid[i];
    if constexpr (T == GGML_TYPE_IQ3_S) for (int i = threadIdx.x; i < 512; i += blockDim.x) lds[i] = iq3s_grid[i];
    if constexpr (T == GGML_TYPE_IQ2_XXS) for (int i = threadIdx.x; i < 512; i += blockDim.x) lds[i] = ((const uint32_t *) iq2xxs_grid)[i];
    if constexpr (T == GGML_TYPE_IQ2_XS) for (int i = threadIdx.x; i < 1024; i += blockDim.x) lds[i] = ((const uint32_t *) iq2xs_grid)[i];
    if constexpr (T == GGML_TYPE_IQ2_S) for (int i = threadIdx.x; i < 2048; i += blockDim.x) lds[i] = ((const uint32_t *) iq2s_grid)[i];
}

#undef MQ
#undef MD
#undef MS

// the words [A, A + NW) of a lane's row in a v4 superblock of W words (Q = W / 4 dword-4 groups, then W % 4 tail words)
template <int W, int A, int NW>
static __device__ __forceinline__ void mmqk_load(const uint8_t * sb, int lane, uint32_t (&wv)[NW]) {
    constexpr int Q = W / 4;
    static_assert(A % 4 == 0, "group aligned");
#pragma unroll
    for (int g = A / 4; g < Q && 4 * g < A + NW; ++g) {
        const u32x4 v = ((const GAS u32x4 *) (sb + g * 1024))[lane];
        const int o = 4 * g - A;
        if (o + 0 < NW) wv[o + 0] = v.x;
        if (o + 1 < NW) wv[o + 1] = v.y;
        if (o + 2 < NW) wv[o + 2] = v.z;
        if (o + 3 < NW) wv[o + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * Q; w < W; ++w)
        if (w >= A && w < A + NW) wv[w - A] = ((const GAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256))[lane];
}

#define G9_R11_MMQ
#include "qwen4_r11.inc"
#undef G9_R11_MMQ

template <ggml_type T> constexpr int mmqk_ns = (T == GGML_TYPE_Q2_K ? 8 : T == GGML_TYPE_IQ2_XXS || T == GGML_TYPE_IQ2_XS || T == GGML_TYPE_IQ2_S ? 6 : 4);
template <ggml_type T> constexpr bool mmqk_iq3 = T == GGML_TYPE_IQ3_XXS || T == GGML_TYPE_IQ3_S;

template <ggml_type T, class YP>
static __device__ __forceinline__ void mmqk_accumulate(const int (&q)[16], const float (&s)[mmqk_ns<T>],
        YP yq, float dw, float & acc) {
    if constexpr (mmqk_iq3<T>) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                dot = __builtin_amdgcn_sdot4(q[8 * k + i], yq[9 * k + 1 + i], dot, false);
            acc += iq3_items_term<T == GGML_TYPE_IQ3_XXS>(dw, h2f_bits((uint32_t) yq[9 * k]),
                                                          (int) s[k], dot);
        }
    } else {
        Mmqk<T>::dot(q, s, yq, acc);
    }
}

// block b of a v4 superblock: decode its 4 chunks, dot each against the nr columns. TAIL: v4's partial superblock of one
// block (rem 1 of a two-block K-quant: Q6_K, IQ3_XXS, IQ3_S), a word every 256 bytes (v4_word_offset)
template <ggml_type T, int NC, int b, int TB = 1, bool R11 = false, bool TAIL = false>
static __device__ __forceinline__ void mmqk_block(const uint8_t * sb, int lane, const CAS int * yb, int64_t yc, int nr, float (&acc)[NC],
        const uint32_t * lds) {
    constexpr int BS = QT<T>::bs, W = g_of(BS) * BS / 4;
    constexpr int A = (b * BS / 4) / 4 * 4, END = ((b + 1) * BS + 3) / 4;
    constexpr int NW = (END <= W / 4 * 4 ? (END + 3) / 4 * 4 : END) - A;
    uint32_t wv[NW];
    if constexpr (TAIL) {
        static_assert(b == 0 && A == 0, "tail: the first block");
#pragma unroll
        for (int w = 0; w < NW; ++w) wv[w] = w < END ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
    } else {
        mmqk_load<W, A, NW>(sb, lane, wv);
    }
    const float dw = mmqk_iq3<T> ? h2f_bits(rd16_(wv, b * BS - 4 * A)) : 0.0f;
    float block[mmqk_iq3<T> ? NC : 1] = {};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int q[16];
        float s[mmqk_ns<T>];
        if constexpr (R11) q4_r11_mmq_decode<T, b>(wv, c, q, s);
        else if constexpr (mmqk_lds<T> > 0) Mmqk<T>::decode(wv, b * BS - 4 * A, c, q, s, lds);
        else Mmqk<T>::decode(wv, b * BS - 4 * A, c, q, s);
        const CAS int * yj = yb + (b * 8 + 2 * c) * 9;
#pragma unroll
        for (int cc = 0; cc < NC / 8; ++cc)
            if (cc * 8 < nr) {
                if constexpr (TB == 1) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int col = cc * 8 + t;
                        mmqk_accumulate<T>(q, s, yj + (int64_t) col * yc, dw,
                                          mmqk_iq3<T> ? block[col] : acc[col]);
                    }
                } else {   // TB tokens' 18 words loaded together (one s_waitcnt), then their dots in the same order
#pragma unroll
                    for (int t0 = 0; t0 < 8; t0 += TB) {
                        int yv[TB][18];
#pragma unroll
                        for (int u = 0; u < TB; ++u)
#pragma unroll
                            for (int i = 0; i < 18; ++i) yv[u][i] = yj[(int64_t) (cc * 8 + t0 + u) * yc + i];
#pragma unroll
                        for (int u = 0; u < TB; ++u)
                            mmqk_accumulate<T>(q, s, (const int *) yv[u], dw, acc[cc * 8 + t0 + u]);
                    }
                }
            }
    }
    if constexpr (mmqk_iq3<T>)
#pragma unroll
        for (int i = 0; i < NC; ++i) acc[i] += block[i];
}

// Streamed IQ4_XS MMQ kernel: loads only 2 quads (8 words) per 64-weight chunk instead of all 34 words up front,
// pipelining the next chunk's global loads across the current chunk's sdot4 loop. Cuts VGPRs below 64 (NC<=16) /
// 84 (NC=32) for higher wave occupancy on gfx906 with zero spills. Bit-identical to k_mmqk_items<IQ4_XS>.
template <int NC, int TB = 4, int WPE = (NC <= 16 ? 3 : 2)>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(WPE))) k_mmqk_iq4xs(const uint8_t * __restrict__ W0,
        size_t mat_bytes, const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os,
        int N, int nsb, size_t rg_bytes) {
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y;
    if (nr == 0) return;
    const int lane = threadIdx.x;
    const uint8_t * base = W0 + (size_t) e * mat_bytes + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) (y + (int64_t) r0 * ys);
    const int64_t yc = ys * 9;
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    // Prefetch first superblock's header quad + chunk 0 quads
    u32x4 nq0 = ((const GAS u32x4 *) (base + 0 * 1024))[lane];
    u32x4 nq1 = ((const GAS u32x4 *) (base + 1 * 1024))[lane];
    u32x4 nq2 = ((const GAS u32x4 *) (base + 2 * 1024))[lane];
    for (int j = 0; j < nsb; ++j) {
        const uint8_t * sb = base + (size_t) j * 34 * 256;
        const CAS int * yb = y0 + (int64_t) j * 8 * 9;
        const float d = h2f_bits(nq0.x & 0xFFFFu);
        const uint32_t sh = nq0.x >> 16, sl = nq0.y;
        uint32_t c0 = nq0.z, c1 = nq0.w;
        u32x4 curA = nq1, curB = nq2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t cw[8] = {c0, c1, curA.x, curA.y, curA.z, curA.w, curB.x, curB.y};
            c0 = curB.z; c1 = curB.w;
            // Issue next chunk's loads BEFORE decoding & dotting current chunk so memory latency hides behind sdot4
            u32x4 nxA{}, nxB{};
            if (c == 0) {
                nxA = ((const GAS u32x4 *) (sb + 3 * 1024))[lane];
                nxB = ((const GAS u32x4 *) (sb + 4 * 1024))[lane];
            } else if (c == 1) {
                nxA = ((const GAS u32x4 *) (sb + 5 * 1024))[lane];
                nxB = ((const GAS u32x4 *) (sb + 6 * 1024))[lane];
            } else if (c == 2) {
                nxA = ((const GAS u32x4 *) (sb + 7 * 1024))[lane];
                nxB.x = ((const GAS uint32_t *) (sb + 8 * 1024))[lane];
                nxB.y = ((const GAS uint32_t *) (sb + 8 * 1024 + 256))[lane];
            } else if (j + 1 < nsb) {
                const uint8_t * nsb_p = base + (size_t) (j + 1) * 34 * 256;
                nq0 = ((const GAS u32x4 *) (nsb_p + 0 * 1024))[lane];
                nq1 = ((const GAS u32x4 *) (nsb_p + 1 * 1024))[lane];
                nq2 = ((const GAS u32x4 *) (nsb_p + 2 * 1024))[lane];
            }
            int q[16];
            float s[4];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int jj = 2 * c + k;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t v = cw[4 * k + i];
                    q[8 * k + i] = iq4nl_lut(v);
                    q[8 * k + 4 + i] = iq4nl_lut(v >> 4);
                }
                const int ls = (int) ((sl >> (4 * jj)) & 0xFu) | (int) (((sh >> (2 * jj)) & 3u) << 4);
                s[k] = d * (float) (ls - 32);
            }
            s[2] = s[3] = 0.0f;
            const CAS int * yj = yb + 2 * c * 9;
#pragma unroll
            for (int cc = 0; cc < NC / 8; ++cc)
                if (cc * 8 < nr) {
                    if constexpr (TB == 1) {
#pragma unroll
                        for (int t = 0; t < 8; ++t) Mmqk<GGML_TYPE_IQ4_XS>::dot(q, s, yj + (int64_t) (cc * 8 + t) * yc, acc[cc * 8 + t]);
                    } else {
#pragma unroll
                        for (int t0 = 0; t0 < 8; t0 += TB) {
                            int yv[TB][18];
#pragma unroll
                            for (int u = 0; u < TB; ++u)
#pragma unroll
                                for (int i = 0; i < 18; ++i) yv[u][i] = yj[(int64_t) (cc * 8 + t0 + u) * yc + i];
#pragma unroll
                            for (int u = 0; u < TB; ++u) Mmqk<GGML_TYPE_IQ4_XS>::dot(q, s, (const int *) yv[u], acc[cc * 8 + t0 + u]);
                        }
                    }
                }
            curA = nxA; curB = nxB;
        }
    }
    const int row = blockIdx.x * 64 + lane;
    if (row >= N) return;
    float * o = out + (int64_t) r0 * os + row;
#pragma unroll
    for (int c = 0; c < NC / 8; ++c)
        if (c * 8 < nr)
#pragma unroll
            for (int t = 0; t < 8; ++t) o[(int64_t) (c * 8 + t) * os] = acc[c * 8 + t];
}

// items[blockIdx.y] = (e | nr << 16, r0); out row r0 + t (os floats apart), weight row blockIdx.x * 64 + lane
template <ggml_type T, int NC, int TB = 1, bool R11 = false>
__global__ void __launch_bounds__(mmqk_iq3<T> ? 512 : 64)
__attribute__((amdgpu_waves_per_eu(mmqk_iq3<T> ? 2 : G9_MMQK_WPE))) k_mmqk_items(const uint8_t * __restrict__ W0,
        size_t mat_bytes, const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os,
        int N, int nsb, size_t rg_bytes, int tail) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4;
    static_assert(QT<T>::qk == 256, "K-quant MMQ: 256-weight blocks");
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y;
    if (nr == 0) return;
    const int lane = threadIdx.x % 64;
    const int waves = mmqk_iq3<T> ? blockDim.x / 64 : 1;
    const int wave = mmqk_iq3<T> ? __builtin_amdgcn_readfirstlane(threadIdx.x / 64) : 0;
    const uint8_t * base = W0 + (size_t) e * mat_bytes + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) (y + (int64_t) r0 * ys);
    const int64_t yc = ys * 9;
    constexpr int LW = mmqk_lds<T>;
    __shared__ uint32_t lgrid[LW > 0 ? LW : 1];
    if constexpr (LW > 0) { mmqk_lds_init<T>(lgrid); __syncthreads(); }
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    for (int j = wave; j < nsb; j += waves) {
        const uint8_t * sb = base + (size_t) j * W * 256;
        const CAS int * yj = y0 + (int64_t) j * G * 8 * 9;
        mmqk_block<T, NC, 0, TB, R11>(sb, lane, yj, yc, nr, acc, lgrid);
        if constexpr (G > 1) mmqk_block<T, NC, 1, TB, R11>(sb, lane, yj, yc, nr, acc, lgrid);
        static_assert(G <= 2, "K-quant MMQ: at most 2 blocks a v4 superblock");
    }
    if constexpr (G == 2 && !R11)   // mv_mmq_cols: rem 1 at most, non-R11
        if (tail && wave == nsb % waves) mmqk_block<T, NC, 0, TB, false, true>(base + (size_t) nsb * W * 256, lane, y0 + (int64_t) nsb * G * 8 * 9, yc, nr, acc, lgrid);
    const int row = blockIdx.x * 64 + lane;
    float * o = out + (int64_t) r0 * os + row;
    if constexpr (mmqk_iq3<T>) {
        // Match the items matvec's wave order. Reuse the LDS for each group
        // of eight padded rows so NC=64 does not multiply the LDS footprint.
        extern __shared__ float red[];
        for (int c = 0; c < NC && c < nr; c += 8) {
#pragma unroll
            for (int t = 0; t < 8; ++t) red[(t * waves + wave) * 64 + lane] = acc[c + t];
            __syncthreads();
            if (wave == 0 && row < N) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    float sum = 0.0f;
                    for (int w = 0; w < waves; ++w) sum += red[(t * waves + w) * 64 + lane];
                    o[(int64_t) (c + t) * os] = sum;
                }
            }
            __syncthreads();
        }
        return;
    }
    if (row >= N) return;
#pragma unroll
    for (int c = 0; c < NC / 8; ++c)
        if (c * 8 < nr)
#pragma unroll
            for (int t = 0; t < 8; ++t) o[(int64_t) (c * 8 + t) * os] = acc[c * 8 + t];
}
