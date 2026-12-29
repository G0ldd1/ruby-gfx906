// G9_FN_RSX (row split, Flash-Next decode and short columns): the small exchanges with the data as its own flag.
// Included by qwen35.hip after rs_fold.inc (inside namespace g9); TsComm's ll_* members (tsplit.inc).
//
// TsComm::join (k_rs_join / k_rs_join1) writes a card's half, fences (system scope), raises a flag, spins on the other
// card's flag, fences again and only then reads the other half: card 2 (the one that reads host memory) pays a round trip
// over the link for the flag and another for the data. kmap fnr1-90413e4 MTP 0: 108 such launches a token, 1.77 ms on
// card 1 (8.3 us each when neither waits). Here every 32-bit word travels with the exchange's sequence number in one
// 64-bit store ((seq << 32) | word, one transaction); the reader spins on the word itself. No flag, no fence, one trip.
//  - k_rs_join_ll: TsComm::join's steps for one exchange in one launch (attention's q8_1 halves, the MoE output t_,
//    out_gdn's q8_1 halves);
//  - k_swiglu_q8_post + k_rs_join_wait: the MoE hidden halves. k_swiglu_q8's SwiGLU (same expression, same q8_1 store)
//    also sends its block's q8_1 rows; layer_moe runs the shared expert (mirrored, independent of the routed rows) while
//    they travel and then k_rs_join_wait takes the other half. As many launches as k_swiglu_q8 + k_rs_join1; the
//    exchange's latency sits under the shared expert's kernels.
// Only bits are copied: every value is the one the one-card path computes. Buffers: per rank 2 slots of LL_INTS pairs, the
// slot q & 1 of sequence number q from TsComm::seq (shared with join: a rank is at most one exchange ahead of its peer, so
// slot q & 1 is free again once exchange q - 1 completed on both cards). Rank B's pairs live in A's VRAM when G9_RS_P2P put
// B's halves there (B writes them over PCIe, A spins in its own memory), the rest in pinned host memory.
// Both cards make the same choice for every exchange (same switches, sizes, configuration), so the protocols always pair.
// G9_FN_RSX=0 (default: one kmap, 60.6 -> 61.0 tok/s, within noise): nothing here runs (no buffers; every exchange is TsComm::join as before). Flash-Next only (qwen4exp with
// experts not of Qwen4's shape): Qwen4's row split keeps its kernels.

namespace rsx {
__device__ __forceinline__ unsigned long long ll_ld(const unsigned long long * p) { return *(const volatile unsigned long long *) p; }
__device__ __forceinline__ void ll_st(unsigned long long * p, unsigned long long v) { *(volatile unsigned long long *) p = v; }
// the other card's word of pair p, once its sequence number is q. After the deadline (TsComm::limit) err is set (TsComm::check
// aborts the run) and the thread's later waits give up at once (dead): the card never hangs. The spin reads only p (card 2
// reads it over the link: no second load a round)
__device__ __forceinline__ int ll_get(const unsigned long long * p, uint32_t q, int * err, unsigned long long limit, bool & dead) {
    unsigned long long v = ll_ld(p);
    if ((uint32_t) (v >> 32) != q && !dead) {
        const unsigned long long t0 = wall_clock64();
        do {
            __builtin_amdgcn_s_sleep(1);
            v = ll_ld(p);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = (int) q; dead = true; break; }
        } while ((uint32_t) (v >> 32) != q);
    }
    return (int) (uint32_t) v;
}
} // namespace rsx

// src [n][w ints, ss apart] is this rank's half of dst's rows (ds apart, rank r's half at int r w): out gets it as pairs of
// sequence number q, in the other card's pairs the other half (one int a thread: the launch has n w / 256 blocks)
__global__ void __launch_bounds__(256) k_rs_join_ll(const int * src, int64_t ss, int * dst, int64_t ds, int w, int n, int rank,
        unsigned long long * out, const unsigned long long * in, uint32_t q, int * err, unsigned long long limit) {
    const int g0 = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n1 = n * w;
    const unsigned long long hi = (unsigned long long) q << 32;
    const bool put = src != dst + rank * w;
    for (int i = g0; i < n1; i += gn) {
        const int r = i / w, c = i % w;
        const int v = src[r * ss + c];
        rsx::ll_st(out + i, hi | (uint32_t) v);
        if (put) dst[r * ds + rank * w + c] = v;
    }
    bool dead = false;
    for (int i = g0; i < n1; i += gn) dst[(i / w) * ds + (rank ^ 1) * w + i % w] = rsx::ll_get(in + i, q, err, limit, dead);
}

// the other half of a k_swiglu_q8_post exchange into dst; src (null: already in place) this card's half, copied to its place
__global__ void __launch_bounds__(256) k_rs_join_wait(const unsigned long long * in, uint32_t q, const int * src, int64_t ss, int * dst, int64_t ds,
        int w, int n, int rank, int * err, unsigned long long limit) {
    const int g0 = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n1 = n * w;
    bool dead = false;
    for (int i = g0; i < n1; i += gn) {
        const int r = i / w, c = i % w;
        if (src) dst[r * ds + rank * w + c] = src[r * ss + c];
        dst[r * ds + (rank ^ 1) * w + c] = rsx::ll_get(in + i, q, err, limit, dead);
    }
}

// k_swiglu_q8 (grid (F / 256 rounded up, rows), F % 32 == 0, no row count) with the same expression and q8_1 store, then
// each block sends the q8_1 blocks it wrote (row z, ints z w + 9 b for its q8_1 blocks b; w = F / 32 * 9) as pairs of q
__global__ void __launch_bounds__(256) k_swiglu_q8_post(const float * __restrict__ g, const float * __restrict__ u, int F, int64_t ls, block_q8_1 * __restrict__ hq,
        unsigned long long * __restrict__ out, uint32_t q) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int64_t z = blockIdx.y;
    if (i < F) {   // F % 32 == 0: whole 32-groups take part together
        const float gg = g[z * ls + i];
        q8_1_store((gg / (1.0f + expf(-gg))) * u[z * ls + i], hq + z * (F / 32), i);
    }
    __syncthreads();
    const int w = F / 32 * 9, b0 = blockIdx.x * 8, b1 = min(F / 32, b0 + 8), t = threadIdx.x;
    if (t < (b1 - b0) * 9) {
        const int64_t k = z * w + b0 * 9 + t;
        rsx::ll_st(out + k, ((unsigned long long) q << 32) | (uint32_t) ((const int *) hq)[k]);
    }
}

inline void TsComm::ll_init() {
    if (llh[0]) return;
    int cur = 0;
    G9_CK(hipGetDevice(&cur));
    const size_t by = 2 * LL_INTS * 8;   // 2 slots a rank
    const unsigned f = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
    for (int r = 0; r < 2; ++r) { G9_CK(hipHostMalloc((void **) &llh[r], by, f)); memset(llh[r], 0, by); }
    for (int r = 0; r < 2; ++r) {
        G9_CK(hipSetDevice(dev[r]));
        for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &ll[r][q], llh[q], 0));
    }
    const char * kind = "host memory";
    if (p2p_mem) {   // as rs_p2p.inc: rank B's pairs in A's VRAM (uncached, else fine-grained), the same address on both cards
        G9_CK(hipSetDevice(p2p_dev));
        void * p = nullptr;
#ifdef hipDeviceMallocUncached
        if (hipExtMallocWithFlags(&p, by, hipDeviceMallocUncached) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
#endif
        if (!p && hipExtMallocWithFlags(&p, by, hipDeviceMallocFinegrained) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
        if (p) {
            G9_CK(hipMemset(p, 0, by));
            G9_CK(hipDeviceSynchronize());
            ll_mem = p;
            for (int r = 0; r < 2; ++r) ll[r][p2p_b] = (unsigned long long *) p;
            kind = "rank B's in card A's VRAM";
        }
    }
    fprintf(stderr, "g9: G9_FN_RSX: small row-split exchanges as (sequence, word) pairs (%s)\n", kind);
    G9_CK(hipSetDevice(cur));
}
inline void TsComm::ll_free() {
    for (int r = 0; r < 2; ++r) if (llh[r]) { (void) hipHostFree(llh[r]); llh[r] = nullptr; }
    if (ll_mem) {
        int cur = 0;
        (void) hipGetDevice(&cur);
        (void) hipSetDevice(p2p_dev);
        (void) hipFree(ll_mem);
        ll_mem = nullptr;
        (void) hipSetDevice(cur);
    }
}
inline void TsComm::ll_join(int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s) {
    const uint32_t q = ++seq[r];
    const size_t o = (size_t) (q & 1) * LL_INTS;
    k_rs_join_ll<<<(unsigned) ((n * w + 255) / 256), 256, 0, s>>>((const int *) src, ss, (int *) dst, ds, w, n, r, ll[r][r] + o, ll[r][r ^ 1] + o, q,
                                                                 derr[r], limit[r]);
}
inline void TsComm::ll_wait(int r, uint32_t q, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s) {
    const int * sp = (const int *) src == (const int *) dst + r * w ? nullptr : (const int *) src;
    k_rs_join_wait<<<(unsigned) ((n * w + 255) / 256), 256, 0, s>>>(ll[r][r ^ 1] + (size_t) (q & 1) * LL_INTS, q, sp, ss, (int *) dst, ds, w, n, r,
                                                                   derr[r], limit[r]);
}
