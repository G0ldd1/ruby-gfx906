// G9_RS_FOLD (row split, Qwen4-35B-A3B decode): the join of the heads' halves folded into the matvec that reads them.
//
// v2 runs, for every GDN and attention block of a one-column step, k_rs_join (this card's half to host memory, a flag,
// a spin for the other card's flag, its half into the joined vector) and then the output matvec as a second launch
// (k_mv_fast; attention: k_quantize_q8_1 of the joined floats first). With the fold the matvec does the join itself:
// block 0 runs k_rs_join's steps (one block, flag 0 of the slot), then raises a VRAM flag; the other blocks wait for that
// flag and then run k_mv_fast's body unchanged on the joined vector. Attention quantises its own half first (q8_1 blocks
// are 32 values each, the halves are whole blocks, so the joined q8_1 vector is the one-card one), then folds.
// Same values in, same arithmetic: bit-identical. Off by default (G9_RS_FOLD=1: on); off is the v2 path exactly.
//
// Included twice: by src/kernels/mv_rs_fold.hip (G9_RS_FOLD_MV_TU: the kernel and its launcher, beside k_mv_fast) and by
// qwen35.hip after qwen4_rsplit.inc (the host side, which owns TsComm). Both inside namespace g9.

// the join's buffers for one launch (TsComm::join's, slot and flag 0 of the sequence number seq) + this rank's VRAM flag
struct RsFoldArgs {
    const int * src; int64_t ss; int * dst; int64_t ds; int w, n, rank;
    int * mine; const int * other; int * f_mine; const int * f_other; int seq; int * err; unsigned long long limit;
    int * rdy;
};
bool mv_q8_fold_ok(const DevMat & W);   // mv_q8 with one column would launch k_mv_fast (the fold's matvec)
void mv_q8_fold(const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, const RsFoldArgs & J, hipStream_t s);

#ifdef G9_RS_FOLD_MV_TU
// ---------------------------------------------------------------- device side (mv_rs_fold.hip)
static __device__ __forceinline__ void rs_fold_join(const RsFoldArgs & J) {
    const int tid = threadIdx.x, nth = blockDim.x;
    if (blockIdx.x == 0 && blockIdx.y == 0) {   // k_rs_join's steps, one block
        const int n4 = J.n * J.w / 4, w4 = J.w / 4;
        const bool put = J.src != J.dst + J.rank * J.w;
        for (int i = tid; i < n4; i += nth) {
            const int r = i / w4, c = (i % w4) * 4;
            const int4 v = *(const int4 *) (J.src + r * J.ss + c);
            ((int4 *) J.mine)[i] = v;
            if (put) *(int4 *) (J.dst + r * J.ds + J.rank * J.w + c) = v;
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            *(volatile int *) J.f_mine = J.seq;
            __threadfence_system();
            const volatile int * fo = J.f_other;
            const unsigned long long t0 = wall_clock64();
            while (*fo - J.seq < 0) {
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > J.limit) { *(volatile int *) J.err = J.seq; break; }   // never hang the card
            }
        }
        __syncthreads();
        __threadfence_system();
        for (int i = tid; i < n4; i += nth) *(int4 *) (J.dst + (i / w4) * J.ds + (J.rank ^ 1) * J.w + (i % w4) * 4) = ((const int4 *) J.other)[i];
        __threadfence();
        __syncthreads();
        if (tid == 0) __hip_atomic_store(J.rdy, J.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (tid == 0) {   // the joined vector is block 0's: wait for its VRAM flag (block 0 is dispatched first)
        const unsigned long long t0 = wall_clock64();
        while (__hip_atomic_load(J.rdy, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - J.seq < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > J.limit) { *(volatile int *) J.err = J.seq; break; }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    __builtin_amdgcn_s_dcache_inv();   // the body reads y through the scalar cache
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_rs_fold_mv(const uint8_t * __restrict__ Wm, const block_q8_1 * y,
        int64_t ystride, float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride, RsFoldArgs J) {
    rs_fold_join(J);
    // y is read through the constant address space (invariant loads): the asm makes its address depend on a point after
    // the wait, so no load of it can be scheduled above the join
    uint64_t yp = (uint64_t) y;
    asm volatile("" : "+s"(yp));
    mv_fast_body<T, 1, 0>(Wm, (const block_q8_1 *) yp, ystride, out, ostride, N, nsb_full, rem, W_tail, rg_bytes, pstride);
}

template <ggml_type T> static bool rs_fold_ok_t() { if constexpr (Fast<T>::ok) return true; else return false; }
template <ggml_type T>
static void rs_fold_launch(const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, const RsFoldArgs & J, hipStream_t s) {
    if constexpr (Fast<T>::ok) {   // launch_q8<T, 1>'s k_mv_fast launch (ks 1, ps 0)
        const V4Layout & L = W.L;
        const int S = waves_for(L);
        k_rs_fold_mv<T><<<dim3((unsigned) L.n_rg, 1), 64 * S, S * 64 * sizeof(float), s>>>(W.mat(0), (const block_q8_1 *) y, ys, out, os,
            (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, 0, J);
    }
}
#define G9_RS_FOLD_TYPES(C) C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) \
    C(GGML_TYPE_Q2_0) C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) \
    C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S) \
    C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
// mv_q8 (nt 1, ks 1): not ROW -> dispatch_q8<1> -> launch_q8<T, 1> -> k_mv_fast<T, 1> when Fast<T>::ok and not generic
bool mv_q8_fold_ok(const DevMat & W) {
    if (W.L.row || g_generic || !W.quant()) return false;
    switch (W.L.type) {
#define C(T) case T: return rs_fold_ok_t<T>();
        G9_RS_FOLD_TYPES(C)
#undef C
        default: return false;
    }
}
void mv_q8_fold(const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, const RsFoldArgs & J, hipStream_t s) {
    mv_units_load();
    switch (W.L.type) {
#define C(T) case T: rs_fold_launch<T>(W, y, ys, out, os, J, s); break;
        G9_RS_FOLD_TYPES(C)
#undef C
        default: break;
    }
}
#undef G9_RS_FOLD_TYPES

#else
// ---------------------------------------------------------------- host side (qwen35.hip, after TsComm)
static bool rs_fold_on() {
    static const bool on = getenv("G9_RS_FOLD") && atoi(getenv("G9_RS_FOLD")) != 0;   // off until built and micro-tested on two cards
    return on;
}

// rank r's VRAM flag of comm C (the blocks of a fold wait for block 0's sequence number in it)
static int * rs_fold_rdy(TsComm * C, int r, uint32_t q, hipStream_t s) {
    struct E { int * p = nullptr; uint32_t last = 0; };
    static std::mutex m;
    static std::map<std::pair<const TsComm *, int>, E> all;
    std::lock_guard<std::mutex> l(m);
    E & e = all[{C, r}];
    if (!e.p) {
        int cur = 0;
        G9_CK(hipGetDevice(&cur));
        G9_CK(hipSetDevice(C->dev[r]));
        G9_CK(hipMalloc((void **) &e.p, 256));
        G9_CK(hipMemsetAsync(e.p, 0, 256, s));
        G9_CK(hipSetDevice(cur));
    } else if ((int) (q - e.last) <= 0) G9_CK(hipMemsetAsync(e.p, 0, 256, s));   // a new comm at an old address: its numbers start again
    e.last = q;
    return e.p;
}

// TsComm::join(r, src, ss, dst, ds, w, n) followed by mv_q8(W, 0, dst, ys, out, os, 1) can be one launch. The answer is the
// same on both ranks (mirrored matrices, same sizes), so both take the same path and the join sequence stays in step
static bool rs_fold_can(const DevMat & W, int64_t ss, int64_t ds, int w, int n) {
    if (!rs_fold_on() || n < 1 || w < 4 || w % 4 || ss % 4 || ds % 4 || (size_t) n * w > TS_FLOATS || !mv_q8_fold_ok(W)) return false;
    static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;   // TsComm::join's copy-engine path
    return !(dma && (size_t) n * w * 4 >= dma);
}
static void rs_fold_mv(TsComm & C, int r, const DevMat & W, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, int64_t ys,
                       float * out, int64_t os, hipStream_t s) {
    const uint32_t q = ++C.seq[r];   // TsComm::join's sequence number, slot and flags (block 0's)
    const int slot = q & 1;
    RsFoldArgs J{};
    J.src = (const int *) src; J.ss = ss; J.dst = (int *) dst; J.ds = ds; J.w = w; J.n = n; J.rank = r;
    J.mine = (int *) C.dbuf[r][r] + slot * TS_FLOATS; J.other = (const int *) C.dbuf[r][r ^ 1] + slot * TS_FLOATS;
    J.f_mine = C.fl(r, r, slot); J.f_other = C.fl(r, r ^ 1, slot);
    J.seq = (int) q; J.err = C.derr[r]; J.limit = C.limit[r];
    J.rdy = rs_fold_rdy(&C, r, q, s);
    mv_q8_fold(W, dst, ys, out, os, J, s);
}

// out_gdn, one column: the q8_1 halves of the GDN output (w ints a row, n rows) joined into dst, ssm_out on it. false: nothing run
static bool rs_fold_gdn(TsComm & C, int r, const DevMat & Wo, const void * y, int w, int n, void * dst, float * out, int nt, hipStream_t s) {
    if (nt != 1 || !rs_fold_can(Wo, w, 2 * w, w, n)) return false;
    rs_fold_mv(C, r, Wo, y, w, dst, 2 * w, w, n, Wo.L.K / QK8, out, Wo.L.N, s);
    return true;
}

// out_attn, one column: this card's K floats of ao -> its q8_1 half of q8 (in place), joined, attn_output on it. The caller
// clears q8_src_. false: nothing run
static bool rs_fold_attn(TsComm & C, int r, const DevMat & W, const float * ao, int K, void * q8, float * out, int nt, hipStream_t s) {
    const int w = K / QK8 * 9;
    if (nt != 1 || K % 128 || W.L.K != 2 * (int64_t) K || !rs_fold_can(W, w, 2 * w, w, 1)) return false;
    int * dst = (int *) q8, * mine = dst + r * w;
    quantize_q8_1(ao, mine, K, 1, s);
    rs_fold_mv(C, r, W, mine, w, dst, 2 * w, w, 1, W.L.K / QK8, out, W.L.N, s);
    return true;
}
#endif
