// Two-card tensor split for Glimmer (G9_TSPLIT=a,b), included by glimmer.hip (inside namespace g9).
//
// The same scheme as qwen3.8-27b/tsplit.inc (Qwen35's), cut down to what a dense attention model needs: two Glimmer
// objects ("ranks"), each a half-width copy (glimmer_ts_config / glimmer_ts_slice, tsplit_cut.h). The residual stream,
// the norms and so every layer's input are mirrored; only the attention output projection and the FFN down projection
// give partial rows, which ts_sum adds after each (two all-reduces a layer). Rank 0 is the object the tools hold; it runs
// each public call on the caller's thread while a worker thread runs the same call on rank 1. Only rank 0 has the lm head.
//
// The all-reduce: one kernel a rank: its blocks copy their share of x out, raise a flag each, spin for the peer's flag of the
// same block, add. Both ranks add the same two fp32 numbers, so their results are bit-identical and the mirrored residual
// cannot drift. Where the buffers live (G9_RS_P2P, qwen3.8-27b/rs_p2p.inc's scheme, Wave 10):
//   2 (default) symmetric: rank q's slots and flags in card q^1's VRAM (uncached, else fine-grained) when each card reaches the
//               other's: the writer's stores go over P2P (posted writes), the reader polls and reads its own memory. Two MI25s
//               with a 16 GiB BAR each reach each other; on the 27B row split this cut 0.17 - 1.07 ms a decode pass.
//   1 one way: only the rank whose card reaches the other's moves its buffers (rank 1 when both do).
//   0 pinned host memory for both (Wave 1: no peer copies, they fault on a box with a 16 GB BAR on one card only).
// Only pointers change: the kernel, slots, sequence numbers, deadline and sum order are the host path's. err stays in host
// memory (the host reads it: check()).

constexpr int GTS_NB = 64;                        // blocks of the all-reduce kernel at most (each with its own flag)
constexpr int GTS_FS = 16;                        // ints between flags (a cache line)
constexpr size_t GTS_FLOATS = (size_t) 1 << 21;   // floats a launch (8 MiB); covers 512 x 6656 halves in 1 launch
constexpr size_t GTS_HALVES = GTS_FLOATS * 2;     // halves a launch in the same 8 MiB slot (prefill fp16 all-reduce)

__global__ void __launch_bounds__(256) k_gl_ts_sum(float * __restrict__ x, float * __restrict__ mine, const float * __restrict__ other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int sl = seq & 1;
    mine += sl * GTS_FLOATS; other += sl * GTS_FLOATS; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int n4 = n / 4, ch = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = (int) blockIdx.x * ch, hi = min(n4, lo + ch), tid = threadIdx.x;
    for (int i = lo + tid; i < hi; i += 256) ((float4 *) mine)[i] = ((const float4 *) x)[i];
    if (blockIdx.x == 0 && tid < n - 4 * n4) mine[4 * n4 + tid] = x[4 * n4 + tid];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile int *) (f_mine + blockIdx.x * GTS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * GTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = lo + tid; i < hi; i += 256) {
        const float4 a = ((const float4 *) x)[i], b = ((const float4 *) other)[i];
        ((float4 *) x)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (blockIdx.x == 0 && tid < n - 4 * n4) x[4 * n4 + tid] += other[4 * n4 + tid];
}

// prefill fp16 all-reduce: transfers x_in (__half, half the PCIe bytes of fp32) in contiguous per-block PCIe bursts
// and writes the exact fp32 sum into out. Exact for fp16 GEMM outputs, no fp16 overflow on the sum, bit-identical.
__global__ void __launch_bounds__(256) k_gl_ts_sum_h(const __half * __restrict__ x_in, float * __restrict__ out,
        __half * __restrict__ mine, const __half * __restrict__ other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int sl = seq & 1;
    mine += sl * GTS_HALVES; other += sl * GTS_HALVES; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int n8 = n / 8, ch = (n8 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = (int) blockIdx.x * ch, hi = min(n8, lo + ch), tid = threadIdx.x;
    for (int i = lo + tid; i < hi; i += 256) ((uint4 *) mine)[i] = ((const uint4 *) x_in)[i];
    if (blockIdx.x == 0 && tid < n - 8 * n8) mine[8 * n8 + tid] = x_in[8 * n8 + tid];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile int *) (f_mine + blockIdx.x * GTS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * GTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = lo + tid; i < hi; i += 256) {
        const uint4 a = ((const uint4 *) x_in)[i], b = ((const uint4 *) other)[i];
        const __half2 * ah = (const __half2 *) &a, * bh = (const __half2 *) &b;
        float4 o0, o1;
        { const float2 fa = __half22float2(ah[0]), fb = __half22float2(bh[0]); o0.x = fa.x + fb.x; o0.y = fa.y + fb.y; }
        { const float2 fa = __half22float2(ah[1]), fb = __half22float2(bh[1]); o0.z = fa.x + fb.x; o0.w = fa.y + fb.y; }
        { const float2 fa = __half22float2(ah[2]), fb = __half22float2(bh[2]); o1.x = fa.x + fb.x; o1.y = fa.y + fb.y; }
        { const float2 fa = __half22float2(ah[3]), fb = __half22float2(bh[3]); o1.z = fa.x + fb.x; o1.w = fa.y + fb.y; }
        ((float4 *) out)[2 * i]     = o0;
        ((float4 *) out)[2 * i + 1] = o1;
    }
    if (blockIdx.x == 0 && tid < n - 8 * n8) out[8 * n8 + tid] = __half2float(x_in[8 * n8 + tid]) + __half2float(other[8 * n8 + tid]);
}

// G9_GL_PF_TS16: the int8 prefill path's fp32 partial rows cross as fp16 (half the bytes over the link). A rank rounds its own
// half the way it rounds the one it sends, so both ranks still add the same two numbers and stay bit-identical to each other;
// against the fp32 exchange the sum differs by that rounding. In place on x. |x| past the fp16 range is clamped, never inf.
// The peer's flag is behind sum seq: the difference is taken unsigned (flags wrap; a signed overflow is undefined).
static __device__ __forceinline__ bool gl_ts_behind(int have, int seq) { return (int32_t) ((uint32_t) have - (uint32_t) seq) < 0; }
static __device__ __forceinline__ __half2 gl_ts_r16(float a, float b) {
    return __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
}
__global__ void __launch_bounds__(256) k_gl_ts_sum_f16x(float * __restrict__ x, __half * __restrict__ mine, const __half * __restrict__ other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {   // n % 8 == 0
    const int sl = seq & 1;
    mine += sl * GTS_HALVES; other += sl * GTS_HALVES; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int n8 = n / 8, ch = (n8 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = (int) blockIdx.x * ch, hi = min(n8, lo + ch), tid = threadIdx.x;
    for (int i = lo + tid; i < hi; i += 256) {
        const float4 a = ((const float4 *) x)[2 * i], b = ((const float4 *) x)[2 * i + 1];
        ((uint4 *) mine)[i] = make_uint4(__builtin_bit_cast(uint32_t, gl_ts_r16(a.x, a.y)), __builtin_bit_cast(uint32_t, gl_ts_r16(a.z, a.w)),
                                         __builtin_bit_cast(uint32_t, gl_ts_r16(b.x, b.y)), __builtin_bit_cast(uint32_t, gl_ts_r16(b.z, b.w)));
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile int *) (f_mine + blockIdx.x * GTS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * GTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (gl_ts_behind(*fo, seq)) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = lo + tid; i < hi; i += 256) {
        const uint4 o = ((const uint4 *) other)[i];
        const float4 a = ((const float4 *) x)[2 * i], b = ((const float4 *) x)[2 * i + 1];
        const float2 m0 = __half22float2(gl_ts_r16(a.x, a.y)), m1 = __half22float2(gl_ts_r16(a.z, a.w));
        const float2 m2 = __half22float2(gl_ts_r16(b.x, b.y)), m3 = __half22float2(gl_ts_r16(b.z, b.w));
        const float2 o0 = __half22float2(__builtin_bit_cast(__half2, o.x)), o1 = __half22float2(__builtin_bit_cast(__half2, o.y));
        const float2 o2 = __half22float2(__builtin_bit_cast(__half2, o.z)), o3 = __half22float2(__builtin_bit_cast(__half2, o.w));
        ((float4 *) x)[2 * i]     = make_float4(m0.x + o0.x, m0.y + o0.y, m1.x + o1.x, m1.y + o1.y);
        ((float4 *) x)[2 * i + 1] = make_float4(m2.x + o2.x, m2.y + o2.y, m3.x + o3.x, m3.y + o3.y);
    }
}

// G9_GL_TS_OVERLAP=np: k_gl_ts_sum_f16x with a block's share cut into np pieces: piece p + 1 goes out while the peer's piece p comes
// in, so the link carries both directions at once instead of all of one, then all of the other. Same rounding, same two numbers
// added: the bits of k_gl_ts_sum_f16x. Its flags are its own (the other kernels' hold seq, these seq * 32 + pieces written).
// 1 <= np <= 16, n % 8 == 0.
__global__ void __launch_bounds__(256) k_gl_ts_sum_f16g(float * __restrict__ x, __half * mine, const __half * other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit, int np) {
    const int sl = seq & 1;
    mine += sl * GTS_HALVES; other += sl * GTS_HALVES; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int n8 = n / 8, ch = (n8 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = (int) blockIdx.x * ch, hi = min(n8, lo + ch), tid = threadIdx.x;
    const int pc = ((ch + np - 1) / np + 255) & ~255;   // a piece: whole rows of 256 threads
    const int fb = (int) ((uint32_t) seq * 32u);
    for (int p = 0; p <= np; ++p) {
        const int w0 = lo + p * pc, w1 = p < np ? min(hi, w0 + pc) : w0;   // written this round: piece p
        const int r0 = w0 - pc, r1 = p > 0 ? min(hi, w0) : r0;             // added this round: piece p - 1
        for (int k = tid; k < pc; k += 256) {
            if (w0 + k < w1) {
                const int i = w0 + k;
                const float4 a = ((const float4 *) x)[2 * i], b = ((const float4 *) x)[2 * i + 1];
                ((uint4 *) mine)[i] = make_uint4(__builtin_bit_cast(uint32_t, gl_ts_r16(a.x, a.y)), __builtin_bit_cast(uint32_t, gl_ts_r16(a.z, a.w)),
                                                 __builtin_bit_cast(uint32_t, gl_ts_r16(b.x, b.y)), __builtin_bit_cast(uint32_t, gl_ts_r16(b.z, b.w)));
            }
            if (r0 + k < r1) {
                const int i = r0 + k;
                const uint4 o = ((const uint4 *) other)[i];
                const float4 a = ((const float4 *) x)[2 * i], b = ((const float4 *) x)[2 * i + 1];
                const float2 m0 = __half22float2(gl_ts_r16(a.x, a.y)), m1 = __half22float2(gl_ts_r16(a.z, a.w));
                const float2 m2 = __half22float2(gl_ts_r16(b.x, b.y)), m3 = __half22float2(gl_ts_r16(b.z, b.w));
                const float2 o0 = __half22float2(__builtin_bit_cast(__half2, o.x)), o1 = __half22float2(__builtin_bit_cast(__half2, o.y));
                const float2 o2 = __half22float2(__builtin_bit_cast(__half2, o.z)), o3 = __half22float2(__builtin_bit_cast(__half2, o.w));
                ((float4 *) x)[2 * i]     = make_float4(m0.x + o0.x, m0.y + o0.y, m1.x + o1.x, m1.y + o1.y);
                ((float4 *) x)[2 * i + 1] = make_float4(m2.x + o2.x, m2.y + o2.y, m3.x + o3.x, m3.y + o3.y);
            }
        }
        if (p == np) break;
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            *(volatile int *) (f_mine + blockIdx.x * GTS_FS) = fb + p + 1;
            __threadfence_system();
            const volatile int * fo = f_other + blockIdx.x * GTS_FS;
            const unsigned long long t0 = wall_clock64();
            while (gl_ts_behind(*fo, fb + p + 1)) {
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
            }
        }
        __syncthreads();
        __threadfence_system();
    }
}

// the pinned buffers: per rank 2 slots (a rank is at most one sum ahead of its peer: the next sum waits for the peer's
// flags of this one) and their flags. Slot = seq & 1.
struct GlTsComm {
    int dev[2] = {0, 1};
    float * buf[2] = {};      // host: 2 slots of GTS_FLOATS a rank
    int * flags = nullptr;    // [rank][slot][GTS_NB] x GTS_FS, twice: the second set is k_gl_ts_sum_f16g's
    int * err = nullptr;
    float * dbuf[2][2] = {};  // device pointers: [card of rank r][buffer of rank q]
    int * dfl[2][2] = {};     // [card of rank r][flags of rank q]
    int * derr[2] = {};
    unsigned long long limit[2] = {};
    uint32_t seq[2] = {0, 0};
    int ovl = 0;                // G9_GL_TS_OVERLAP: pieces a block of sum_f16x (0: k_gl_ts_sum_f16x, one piece)
    bool pf16 = false;          // G9_GL_PF_TS16: the int8 prefill path's sums cross as fp16 (sum_f16x)
    bool p2p[2] = {};           // rank q's slots and flags are in card q^1's VRAM (p2p_mem[q])
    void * p2p_mem[2] = {};
    static constexpr size_t FLAG_INTS = (size_t) 2 * 2 * GTS_NB * GTS_FS;

    GlTsComm(int a, int b) {
        dev[0] = a; dev[1] = b;
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (int r = 0; r < 2; ++r) G9_CK(hipHostMalloc((void **) &buf[r], 2 * GTS_FLOATS * 4, fl));
        G9_CK(hipHostMalloc((void **) &flags, 2 * FLAG_INTS * 4, fl));
        G9_CK(hipHostMalloc((void **) &err, 64, fl));
        memset(flags, 0, 2 * FLAG_INTS * 4);
        *err = 0;
        int prev = 0;
        G9_CK(hipGetDevice(&prev));
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipSetDevice(dev[r]));
            int * df = nullptr;
            for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &dbuf[r][q], buf[q], 0));
            G9_CK(hipHostGetDevicePointer((void **) &df, flags, 0));
            for (int q = 0; q < 2; ++q) dfl[r][q] = df + (size_t) q * 2 * GTS_NB * GTS_FS;
            G9_CK(hipHostGetDevicePointer((void **) &derr[r], err, 0));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev[r]));
            limit[r] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;   // 30 s
        }
        p2p_init();
        G9_CK(hipSetDevice(prev));
        pf16 = env_int("G9_GL_PF_TS16", 0) != 0;
        if (pf16) fprintf(stderr, "g9: glimmer G9_GL_PF_TS16: prefill sums cross as fp16\n");
        ovl = std::max(0, std::min(16, env_int("G9_GL_TS_OVERLAP", 0)));
        if (ovl && (!pf16 || p2p[0] || p2p[1])) {   // its flags are host memory only (not measured over P2P)
            fprintf(stderr, "g9: glimmer G9_GL_TS_OVERLAP=%d: off (%s)\n", ovl, pf16 ? "the sums go over P2P" : "needs G9_GL_PF_TS16=1");
            ovl = 0;
        }
        if (ovl) fprintf(stderr, "g9: glimmer G9_GL_TS_OVERLAP=%d: prefill sums overlap both directions\n", ovl);
    }
    void p2p_init() {
        const char * e = getenv("G9_RS_P2P");
        const int want = e && *e ? atoi(e) : 2;
        if (want <= 0 || dev[0] == dev[1]) return;
        int can[2] = {0, 0};   // can[r]: rank r's card reaches the other card's VRAM
        for (int r = 0; r < 2; ++r)
            if (hipDeviceCanAccessPeer(&can[r], dev[r], dev[r ^ 1]) != hipSuccess) { (void) hipGetLastError(); can[r] = 0; }
        bool mv[2] = {false, false};   // rank q's buffers move into card q^1's VRAM (q's card writes them over P2P)
        if (want >= 2 && can[0] && can[1]) mv[0] = mv[1] = true;
        else if (can[1]) mv[1] = true;
        else if (can[0]) mv[0] = true;
        const size_t nb = 2 * GTS_FLOATS * 4, nf = (size_t) 2 * GTS_NB * GTS_FS * 4;   // a rank's 2 slots, its 2 slots' flags
        for (int q = 0; q < 2; ++q) {
            if (!mv[q]) continue;
            const int w = dev[q], h = dev[q ^ 1];   // writer's card, holder's (reader's)
            G9_CK(hipSetDevice(w));
            const hipError_t pe = hipDeviceEnablePeerAccess(h, 0);
            (void) hipGetLastError();
            if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
                fprintf(stderr, "g9: glimmer G9_RS_P2P: card %d refused peer access to card %d (%s): rank %d's sums through host memory\n", w, h,
                        hipGetErrorString(pe), q);
                continue;
            }
            G9_CK(hipSetDevice(h));
            void * p = nullptr;
            const char * kind = "uncached";
#ifdef hipDeviceMallocUncached
            if (hipExtMallocWithFlags(&p, nb + nf, hipDeviceMallocUncached) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
#endif
            if (!p) {
                kind = "fine-grained";
                if (hipExtMallocWithFlags(&p, nb + nf, hipDeviceMallocFinegrained) != hipSuccess) {
                    (void) hipGetLastError();
                    fprintf(stderr, "g9: glimmer G9_RS_P2P: no uncached / fine-grained memory on card %d: rank %d's sums through host memory\n", h, q);
                    continue;
                }
            }
            G9_CK(hipMemset(p, 0, nb + nf));   // flags start at 0, as the host ones
            G9_CK(hipDeviceSynchronize());
            p2p_mem[q] = p; p2p[q] = true;
            for (int r = 0; r < 2; ++r) {   // the same address on both cards (the writer maps the holder's memory at its addresses)
                dbuf[r][q] = (float *) p;
                dfl[r][q] = (int *) ((char *) p + nb);
            }
            fprintf(stderr, "g9: glimmer G9_RS_P2P: rank %d (card %d) writes its sums into card %d's VRAM (%s, %.1f MiB)\n", q, w, h, kind,
                    (nb + nf) / 1048576.0);
        }
        if (e || p2p[0] || p2p[1])
            fprintf(stderr, "g9: glimmer G9_RS_P2P=%d: %s (can-access-peer %d->%d %d, %d->%d %d)\n", want,
                    p2p[0] && p2p[1] ? "symmetric" : p2p[0] || p2p[1] ? "one way" : "host memory", dev[0], dev[1], can[0], dev[1], dev[0], can[1]);
    }
    ~GlTsComm() {
        int prev = 0;
        (void) hipGetDevice(&prev);
        for (int q = 0; q < 2; ++q)
            if (p2p_mem[q]) { (void) hipSetDevice(dev[q ^ 1]); (void) hipFree(p2p_mem[q]); }
        (void) hipSetDevice(prev);   // the Glimmer destructor goes on with rank 0's card
        for (int r = 0; r < 2; ++r) if (buf[r]) (void) hipHostFree(buf[r]);
        if (flags) (void) hipHostFree(flags);
        if (err) (void) hipHostFree(err);
    }
    // rank r's partial x[0, n) plus the other rank's, in place, on stream s of rank r's card
    void sum(int r, float * x, size_t n, hipStream_t s) {
        for (size_t o = 0; o < n; o += GTS_FLOATS) {
            const int m = (int) std::min(GTS_FLOATS, n - o);
            const uint32_t q = ++seq[r];
            const int cap = m <= 16384 ? 8 : GTS_NB;
            const int nb = std::max(1, std::min(cap, (m + 1023) / 1024));
            k_gl_ts_sum<<<nb, 256, 0, s>>>(x + o, dbuf[r][r], dbuf[r][r ^ 1], m, dfl[r][r], dfl[r][r ^ 1], (int) q, derr[r], limit[r]);
        }
    }
    // fp16 transfer (half the PCIe bytes) -> fp32 sum in out[0, n) (x_in must not alias out)
    void sum_h(int r, const __half * x_in, float * out, size_t n, hipStream_t s) {
        for (size_t o = 0; o < n; o += GTS_HALVES) {
            const int m = (int) std::min(GTS_HALVES, n - o);
            const uint32_t q = ++seq[r];
            const int nb = std::max(1, std::min(GTS_NB, (m + 2047) / 2048));
            k_gl_ts_sum_h<<<nb, 256, 0, s>>>(x_in + o, out + o, (__half *) dbuf[r][r], (const __half *) dbuf[r][r ^ 1], m,
                                             dfl[r][r], dfl[r][r ^ 1], (int) q, derr[r], limit[r]);
        }
    }
    // sum() with the halves sent as fp16 (G9_GL_PF_TS16: whole rows of the int8 prefill path, n % 8 == 0)
    void sum_f16x(int r, float * x, size_t n, hipStream_t s) {
        for (size_t o = 0; o < n; o += GTS_HALVES) {
            const int m = (int) std::min(GTS_HALVES, n - o);
            const uint32_t q = ++seq[r];
            const int nb = std::max(1, std::min(GTS_NB, (m + 2047) / 2048));
            if (ovl && nb == GTS_NB)
                k_gl_ts_sum_f16g<<<nb, 256, 0, s>>>(x + o, (__half *) dbuf[r][r], (const __half *) dbuf[r][r ^ 1], m,
                                                    dfl[r][r] + FLAG_INTS, dfl[r][r ^ 1] + FLAG_INTS, (int) q, derr[r], limit[r], ovl);
            else
                k_gl_ts_sum_f16x<<<nb, 256, 0, s>>>(x + o, (__half *) dbuf[r][r], (const __half *) dbuf[r][r ^ 1], m,
                                                    dfl[r][r], dfl[r][r ^ 1], (int) q, derr[r], limit[r]);
        }
    }
    void check() const {
        if (*(volatile int *) err) {
            fprintf(stderr, "g9: glimmer tensor split: an all-reduce waited 30 s for the other card (sum %d): the two ranks diverged\n", *err);
            abort();
        }
    }
};

// rank 1's host thread: one job at a time
class GlTsWorker {
public:
    explicit GlTsWorker(int dev) : th_([this, dev] { loop(dev); }) {}
    ~GlTsWorker() {
        { std::lock_guard<std::mutex> l(m_); quit_ = true; posted_.fetch_add(1); }
        cv_.notify_one();
        th_.join();
    }
    void post(std::function<void()> f) {
        { std::lock_guard<std::mutex> l(m_); job_ = std::move(f); posted_.fetch_add(1); }
        cv_.notify_one();
    }
    // waits for the posted job; returns what it threw (null: nothing)
    std::exception_ptr wait() {
        while (done_.load(std::memory_order_acquire) != posted_.load()) std::this_thread::yield();
        std::exception_ptr e = ex_;
        ex_ = nullptr;
        return e;
    }
private:
    void loop(int dev) {
        G9_CK(hipSetDevice(dev));
        uint64_t seen = 0;
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();   // spin a little (decode posts every few ms), then sleep
            while (posted_.load() == seen && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                std::this_thread::yield();
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen; });
                seen = posted_.load();
                if (quit_) return;
                f = std::move(job_);
            }
            try { f(); } catch (...) { ex_ = std::current_exception(); }
            done_.store(seen, std::memory_order_release);
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::atomic<uint64_t> posted_{0}, done_{0};
    std::exception_ptr ex_;
    bool quit_ = false;
    std::thread th_;   // last: starts after the members above exist
};

// what rank 0 owns. Destroyed cleanly: stop worker, drain & destroy peer on card 1, drain card 0, then free comm
struct GlTsGroup {
    GlTsComm comm;
    std::unique_ptr<Glimmer> peer;
    std::unique_ptr<GlTsWorker> worker;
    bool inside = false;   // a fanned-out call is running: its inner calls (prefill -> pass ..) stay local
    GlTsGroup(int a, int b) : comm(a, b) {}
    ~GlTsGroup() {
        worker.reset();
        int prev = -1;
        (void) hipGetDevice(&prev);
        (void) hipSetDevice(comm.dev[1]);
        (void) hipDeviceSynchronize();
        peer.reset();
        (void) hipSetDevice(comm.dev[0]);
        (void) hipDeviceSynchronize();
        if (prev >= 0 && prev != comm.dev[0]) (void) hipSetDevice(prev);
    }
};
