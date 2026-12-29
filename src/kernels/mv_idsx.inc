// G9_FN_EXP (default on; =0: k_mv_fast_ids / ids2 and k_mv_q8_ids / ids2 as before): the grouped one-column decode
// matvecs (MoE experts, blockIdx.z = the slot) for the g = 2 IQ grid types and Q2_0, with the same lanes, the same
// superblocks a wave and the same summation order as those kernels (acc += each block in (superblock, block) order,
// then wave 0 sums the waves in order), so the output is bit-identical. What differs is when the loads go out:
//  - the wave's first superblock is loaded before the LDS grid fill and its barrier (the old kernels started the
//    weight stream only after both);
//  - the grid fill issues all its loads, then all its LDS writes (the old loop waited for each load: IQ2_S 11 serial
//    L2 round trips a block at 3 waves);
//  - both blocks of a superblock are issued together, held by a scheduling barrier (the old ones loaded block 1 only
//    after block 0's products, and the last dword of a superblock (IQ2_S word 40) just before its first use: three
//    exposed DRAM waits a superblock, one here);
//  - waves_per_eu 3 (<= 84 VGPRs) instead of 4: a whole superblock in registers with no scratch (the old kernels
//    spill: k_mv_fast_ids2<IQ3_XXS> 19 VGPRs, <IQ2_XXS> 14, <IQ3_S> 9, <IQ2_S> 5). Flash-Next's gate/up (10 row groups
//    x 20 matrices at 3 waves) is still resident at once at 3 waves a SIMD (4 blocks a CU, 240 >= 200).
//    Not done: the next superblock in flight under this one (a test compile spilled 60-220 VGPRs: the block bodies
//    hoist their LDS grid reads, ~40 VGPRs, on top of two blocks' words).
// Q2_0 (generic vec_dot math, W = 9, no LDS): a wave's first two superblocks are both in flight before the first is used.
#ifndef G9_X_WPE
#define G9_X_WPE 3
#endif

template <ggml_type T> struct XT { static constexpr bool ok = false; };
#define G9_XT(T) template <> struct XT<T> { static constexpr bool ok = true; };
G9_XT(GGML_TYPE_IQ2_XXS) G9_XT(GGML_TYPE_IQ2_XS) G9_XT(GGML_TYPE_IQ2_S) G9_XT(GGML_TYPE_IQ3_XXS) G9_XT(GGML_TYPE_IQ3_S) G9_XT(GGML_TYPE_Q2_0)
#undef G9_XT

template <ggml_type T, bool = Fast<T>::ok> struct XLds { static constexpr int n = 0; };
template <ggml_type T> struct XLds<T, true> { static constexpr int n = Fast<T>::lds_words; };

// the codebook each Fast<T>::init copies (same words, same count)
template <ggml_type T> static __device__ __forceinline__ const uint32_t * x_grid() {
    if constexpr (T == GGML_TYPE_IQ3_XXS) return (const uint32_t *) iq3xxs_grid;
    else if constexpr (T == GGML_TYPE_IQ3_S) return (const uint32_t *) iq3s_grid;
    else if constexpr (T == GGML_TYPE_IQ2_S) return (const uint32_t *) iq2s_grid;
    else if constexpr (T == GGML_TYPE_IQ2_XXS) return (const uint32_t *) iq2xxs_grid;
    else if constexpr (T == GGML_TYPE_IQ2_XS) return (const uint32_t *) iq2xs_grid;
    else return nullptr;
}

// mv_generic.cuh's block_dot (that header is its own unit's)
template <ggml_type T>
static __device__ __forceinline__ float x_block_dot(const void * x, const block_q8_1 * y) {
    float s = 0.0f;
#pragma unroll
    for (int kqs = 0; kqs < QT<T>::qi; kqs += QT<T>::vdr) s += QT<T>::vd(x, y, kqs);
    return s;
}

// one block's products (the old kernels' Fast<T>::block or block_dot); BO: the block's byte offset in the superblock
template <ggml_type T, int BO>
static __device__ __forceinline__ float x_blk(const uint32_t * wv, const block_q8_1 * __restrict__ yb, const uint32_t * lds) {
    if constexpr (Fast<T>::ok) return Fast<T>::template block<BO>(wv, (const CAS int *) yb, lds);
    else return x_block_dot<T>((const uint8_t *) wv + BO, yb);
}

template <ggml_type T>
static __device__ __forceinline__ void x_body(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, float * __restrict__ out,
        int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    static_assert(G == 2, "x_body: two blocks a superblock");
    constexpr int H0 = (BS + 3) / 4, L1 = BS / 4;   // block 0: words [0, H0); block 1: words [L1, W)
    constexpr int LW = XLds<T>::n;
    constexpr bool PB = W > 24;                      // a block at a time (IQ: 33..55 words a superblock); else whole superblocks
    extern __shared__ float red[];
    __shared__ uint32_t lds[LW > 0 ? LW : 1];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    int j = wave;
    uint32_t w0[W], w1[W];   // PB: block 0 / block 1 words; else the first / the second superblock
    // the grid fill's loads first (it is waited for first), then this wave's first superblock, then the LDS writes
    constexpr int U = LW > 0 ? ((LW + 191) / 192 < 12 ? (LW + 191) / 192 : 12) : 1;
    uint32_t gv[U];
    const uint32_t * grid = x_grid<T>();
    (void) gv; (void) grid;
    if constexpr (LW > 0) {
#pragma unroll
        for (int u = 0; u < U; ++u) { const int i = threadIdx.x + u * blockDim.x; gv[u] = grid[i < LW ? i : LW - 1]; }   // no branch a load
    }
    if constexpr (PB) if (j < nsb_full) {
        const uint8_t * sb = base + (size_t) j * W * 256;
        load_words<W, 0, H0>(sb, lane, w0);
        load_words<W, L1, W>(sb, lane, w1);
    }
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (LW > 0) {
#pragma unroll
        for (int u = 0; u < U; ++u) { const int i = threadIdx.x + u * blockDim.x; if (i < LW) lds[i] = gv[u]; }
        for (int i = threadIdx.x + U * blockDim.x; i < LW; i += blockDim.x) lds[i] = grid[i];   // fewer than 192 threads only
        __syncthreads();
    }
    float acc = 0.0f;
    for (; j < nsb_full; j += S) {
        const int jn = j + S;
        const block_q8_1 * yb = y + (int64_t) j * G * BPQ;
        if constexpr (PB) {
            if (j != wave) {   // a later superblock: both blocks' words out together (the first one is already in)
                const uint8_t * sc = base + (size_t) j * W * 256;
                load_words<W, 0, H0>(sc, lane, w0);
                load_words<W, L1, W>(sc, lane, w1);
                __builtin_amdgcn_sched_barrier(0);
            }
            acc += x_blk<T, 0>(w0, yb, lds);
            acc += x_blk<T, BS>(w1, yb + BPQ, lds);
        } else if (j == wave) {
            // the first two superblocks: both issued before either is used, with no branch between the loads (a
            // conditional load made the wait counter conservative: vmcnt(0)); a wave with one re-reads it as the
            // second (an L2 hit, not used)
            const int jb = jn < nsb_full ? jn : j;
            load_words<W, 0, W>(base + (size_t) j * W * 256, lane, w0);
            load_words<W, 0, W>(base + (size_t) jb * W * 256, lane, w1);
            __builtin_amdgcn_sched_barrier(0);
            acc += x_blk<T, 0>(w0, yb, lds);
            acc += x_blk<T, BS>(w0, yb + BPQ, lds);
            if (jn < nsb_full) {
                const block_q8_1 * yn = y + (int64_t) jn * G * BPQ;
                acc += x_blk<T, 0>(w1, yn, lds);
                acc += x_blk<T, BS>(w1, yn + BPQ, lds);
            }
            j = jn;   // the loop's j += S then moves past both
        } else {   // a third superblock and on (more than two a wave)
            load_words<W, 0, W>(base + (size_t) j * W * 256, lane, w0);
            acc += x_blk<T, 0>(w0, yb, lds);
            acc += x_blk<T, BS>(w0, yb + BPQ, lds);
        }
    }
    if (rem && wave == nsb_full % S) {   // the partial superblock: rem (< G) blocks, after this wave's full ones (as before)
        const uint8_t * sb = base + (size_t) nsb_full * W * 256;
        uint32_t wv[W];
#pragma unroll
        for (int w = 0; w < H0; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
        acc += x_blk<T, 0>(wv, y + (int64_t) nsb_full * G * BPQ, lds);   // G = 2: rem = 1, block 0 only
    }
    red[wave * 64 + lane] = acc;
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        float s = 0.0f;
        for (int w = 0; w < S; ++w) s += red[w * 64 + lane];
        if (row < N) out[row] = s;
    }
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_X_WPE))) k_mv_x_ids(const uint8_t * __restrict__ W0, size_t mat_bytes,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    x_body<T>(W0 + (size_t) ids[z] * mat_bytes, y + z * yz, out + z * oz, N, nsb_full, rem, W_tail, rg_bytes);
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_X_WPE))) k_mv_x_ids2(const uint8_t * __restrict__ Wa,
        const uint8_t * __restrict__ Wb, size_t mat_bytes, const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz,
        float * __restrict__ oa, float * __restrict__ ob, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes,
        const int * __restrict__ idb) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    x_body<T>((b ? Wb : Wa) + (size_t) (b ? idb : ids)[z] * mat_bytes, y + z * yz, (b ? ob : oa) + z * oz, N, nsb_full, rem, W_tail, rg_bytes);
}

static bool x_on() {
    static const bool on = !getenv("G9_FN_EXP") || atoi(getenv("G9_FN_EXP")) != 0;
    return on;
}

// launch the exp kernel when it covers the type (same grid, block and dynamic LDS as the kernel it replaces)
template <ggml_type T>
static bool x_ids(const V4Layout & L, int S, const uint8_t * W0, const int * ids, const block_q8_1 * y, int64_t yz, float * out, int64_t oz,
                  int nz, hipStream_t s) {
    if constexpr (!XT<T>::ok) return false;
    else {
        k_mv_x_ids<T><<<dim3((unsigned) L.n_rg, 1, (unsigned) nz), 64 * S, S * 64 * sizeof(float), s>>>(W0, L.mat_bytes, ids, y, yz, out, oz,
            (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
        return true;
    }
}
template <ggml_type T>
static bool x_ids2(const V4Layout & L, int S, const uint8_t * Wa, const uint8_t * Wb, const int * ids, int nz, const block_q8_1 * y, int64_t yz,
                   float * oa, float * ob, int64_t oz, const int * idb, hipStream_t s) {
    if constexpr (!XT<T>::ok) return false;
    else {
        k_mv_x_ids2<T><<<dim3((unsigned) L.n_rg, 1, (unsigned) (2 * nz)), 64 * S, S * 64 * sizeof(float), s>>>(Wa, Wb, L.mat_bytes, ids, nz, y, yz,
            oa, ob, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, idb);
        return true;
    }
}
static bool x_ids_any(const V4Layout & L, int S, const uint8_t * W0, const int * ids, const block_q8_1 * y, int64_t yz, float * out, int64_t oz,
                      int nz, hipStream_t s) {
#define F(T) x_ids<T>(L, S, W0, ids, y, yz, out, oz, nz, s)
    switch (L.type) {
        case GGML_TYPE_IQ2_XXS: return F(GGML_TYPE_IQ2_XXS); case GGML_TYPE_IQ2_XS: return F(GGML_TYPE_IQ2_XS);
        case GGML_TYPE_IQ2_S: return F(GGML_TYPE_IQ2_S); case GGML_TYPE_IQ3_XXS: return F(GGML_TYPE_IQ3_XXS);
        case GGML_TYPE_IQ3_S: return F(GGML_TYPE_IQ3_S); case GGML_TYPE_Q2_0: return F(GGML_TYPE_Q2_0);
        default: return false;
    }
#undef F
}
static bool x_ids2_any(const V4Layout & L, int S, const uint8_t * Wa, const uint8_t * Wb, const int * ids, int nz, const block_q8_1 * y, int64_t yz,
                       float * oa, float * ob, int64_t oz, const int * idb, hipStream_t s) {
#define F(T) x_ids2<T>(L, S, Wa, Wb, ids, nz, y, yz, oa, ob, oz, idb, s)
    switch (L.type) {
        case GGML_TYPE_IQ2_XXS: return F(GGML_TYPE_IQ2_XXS); case GGML_TYPE_IQ2_XS: return F(GGML_TYPE_IQ2_XS);
        case GGML_TYPE_IQ2_S: return F(GGML_TYPE_IQ2_S); case GGML_TYPE_IQ3_XXS: return F(GGML_TYPE_IQ3_XXS);
        case GGML_TYPE_IQ3_S: return F(GGML_TYPE_IQ3_S); case GGML_TYPE_Q2_0: return F(GGML_TYPE_Q2_0);
        default: return false;
    }
#undef F
}

int mv_ids_waves(const V4Layout & L) { return ids_waves(L); }   // mv_xg.h: the grouped kernels keep these kernels' sums
