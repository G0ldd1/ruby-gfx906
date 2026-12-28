// Two-card tensor split (G9_TSPLIT=a,b), included by qwen35.hip (inside namespace g9).
//
// Two Qwen35 instances ("ranks"), one a card, each a half-width copy of the model: half the attention heads, half the
// GDN heads, half of every FFN / expert hidden width (llama.cpp -sm tensor's cut). Norms, hc mixers, PLE, the router and
// the QSA indexer are mirrored. Only each block's output (t_, nt x n_embd floats) is partial: ts_sum adds the two halves
// after every token mixer and every FFN. Rank 0 is the object the tools hold; it runs every call on the caller's thread
// while a worker thread runs the same call on rank 1.
//
// The all-reduce goes through pinned host memory (as llama.cpp's internal one): no peer copies, which segfault on a
// box with a 16 GB BAR on one card. One kernel a rank writes its half, raises a flag, spins for the peer's flag, adds.
// Both ranks add the same two fp32 numbers, so their results are bit-identical and the mirrored state cannot drift.
// (G9_TS_EXCH=f16/bf16 moves the halves of the partials instead, i8 quantized values -- ts_exch's comment below.)

constexpr int TS_NB = 8;                        // blocks of the all-reduce kernel (each with its own flag)
constexpr int TS_FS = 16;                       // ints between flags (a cache line)
constexpr size_t TS_FLOATS = (size_t) 1 << 18;  // floats a launch (1 MiB); longer sums take several
// G9_TS_KB (KiB a launch, default 1024 = TS_FLOATS, clamped 64..65536): the pieces are strictly serial on the summing
// card's stream -- every k_ts_sum spins in-kernel for the peer's write of the same piece before it adds, so a 20 MB
// prefill sum pays 20 flag round trips a launch size of 1 MiB (x2 sums x64 layers x every chunk: ~2560 a prompt of 4
// chunks). Fewer, bigger pieces trade launch count for one longer spin a piece; the adds stay per-element (float4 at
// the same places), so the result is bit-identical at any size. Measure before keeping a different value: decode sums
// are 20 KB and never split, so this knob is a prefill (and forward_n) one.
static size_t ts_piece() {
    static const size_t v = [] { long kb = getenv("G9_TS_KB") ? atol(getenv("G9_TS_KB")) : 1024; return (size_t) std::min(std::max(kb, 64L), 65536L) * 1024 / 4; } ();
    return v;
}
// G9_TS_EXCH: the width of what the all-reduce moves over the link. Unset or 0: fp32, as always (bit-identical logs and
// replies). "f16" (or 1): a rank stores half(partial) in the exchange buffer and, after the peer's flag, adds
// to_f32(its half) + to_f32(the peer's) in fp32 -- both ranks run that same formula, so the fp32 add's commutativity keeps
// them bit-identical; neither rank reuses its unrounded fp32 value (x + round(other) and round(other) + x differ when
// round(x) != x, and the ranks would drift). The write halves its bytes; the add now reads both halves (2 + 2 instead of
// the peer's 4), so through host memory the exchange goes 8 -> 6 bytes an element, and with G9_RS_P2P rank B's 12 -> 6
// (the gfx906 test box refuses peer access: 8 -> 6 there). The numbers change at the f16 mantissa. "bf16": the same with
// bf16 (round to nearest even). "i8" (or int8): per-row symmetric int8, k_ts_sum_q below.
static int ts_exch() {
    static const int m = [] {
        const char * e = getenv("G9_TS_EXCH");
        if (!e || !*e) return 0;
        if (!strcmp(e, "f16") || !strcmp(e, "1")) return 1;
        if (!strcmp(e, "bf16")) return 2;
        if (!strcmp(e, "i8") || !strcmp(e, "int8")) return 3;
        fprintf(stderr, "g9: G9_TS_EXCH='%s': f16, bf16 or i8, else the fp32 exchange\n", e);
        return 0;
    } ();
    return m;
}

__global__ void __launch_bounds__(256) k_ts_sum(float * __restrict__ x, float * __restrict__ mine, const float * __restrict__ other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int gt = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n4 = n / 4;
    for (int i = gt; i < n4; i += gn) ((float4 *) mine)[i] = ((const float4 *) x)[i];
    if (gt < n - 4 * n4) mine[4 * n4 + gt] = x[4 * n4 + gt];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < n4; i += gn) {
        const float4 a = ((const float4 *) x)[i], b = ((const float4 *) other)[i];
        ((float4 *) x)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (gt < n - 4 * n4) x[4 * n4 + gt] += other[4 * n4 + gt];
}

// the half-width exchange's rounding (G9_TS_EXCH): f16 rounds to nearest even (__float2half), bf16 through the standard
// round-to-nearest-even add of the low half; +-inf and NaN keep their class in both.
template <bool BF> struct TsEx {
    static __device__ uint16_t cvt(float v) {
        if (!BF) { const __half h = __float2half(v); const __half_raw r = h; return r.x; }
        uint32_t x;
        __builtin_memcpy(&x, &v, 4);
        x += 0x7fff + ((x >> 16) & 1);   // round to nearest even, then keep the top half
        return (uint16_t) (x >> 16);
    }
    static __device__ float unc(uint16_t b) {
        if (!BF) { __half_raw r; r.x = b; return __half2float(__half(r)); }
        const uint32_t x = (uint32_t) b << 16;
        float f;
        __builtin_memcpy(&f, &x, 4);
        return f;
    }
};

// the same exchange as k_ts_sum, but what crosses the link is 8 halves (16 B) a round: half the fp32 bytes. The write phase
// stores round(partial); after the peer's flag both ranks add the two halves' fp32 values (never the unrounded fp32 x:
// the two ranks must run the same formula to stay bit-identical). Flags, slots, deadline and launch count are k_ts_sum's.
template <bool BF> __global__ void __launch_bounds__(256) k_ts_sum_h(float * __restrict__ x, uint16_t * __restrict__ mine, const uint16_t * __restrict__ other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    using E = TsEx<BF>;
    const int gt = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n8 = n / 8;
    for (int i = gt; i < n8; i += gn) {
        const float4 a = ((const float4 *) x)[2 * i], b = ((const float4 *) x)[2 * i + 1];
        const float s[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        uint4 u;
        uint16_t * h = (uint16_t *) &u;
        for (int j = 0; j < 8; ++j) h[j] = E::cvt(s[j]);
        ((uint4 *) mine)[i] = u;
    }
    if (gt < n - 8 * n8) mine[8 * n8 + gt] = E::cvt(x[8 * n8 + gt]);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < n8; i += gn) {
        const uint4 um = ((const uint4 *) mine)[i], uo = ((const uint4 *) other)[i];
        const uint16_t * hm = (const uint16_t *) &um, * ho = (const uint16_t *) &uo;
        float4 o0, o1;
        o0.x = E::unc(hm[0]) + E::unc(ho[0]); o0.y = E::unc(hm[1]) + E::unc(ho[1]);
        o0.z = E::unc(hm[2]) + E::unc(ho[2]); o0.w = E::unc(hm[3]) + E::unc(ho[3]);
        o1.x = E::unc(hm[4]) + E::unc(ho[4]); o1.y = E::unc(hm[5]) + E::unc(ho[5]);
        o1.z = E::unc(hm[6]) + E::unc(ho[6]); o1.w = E::unc(hm[7]) + E::unc(ho[7]);
        ((float4 *) x)[2 * i] = o0;
        ((float4 *) x)[2 * i + 1] = o1;
    }
    if (gt < n - 8 * n8) x[8 * n8 + gt] = E::unc(mine[8 * n8 + gt]) + E::unc(other[8 * n8 + gt]);
}

// the int8 exchange (G9_TS_EXCH=i8): what crosses the link is a byte a value plus an fp32 scale a row (a row is roww
// floats, one token; a piece may cut the last of its rows and both ranks then quantize the same sub-row bounds, each the
// max-abs of its own part). A rank quantizes its OWN partial per row: scale = max|x| / 127 (an all-zero row keeps scale 1:
// q is 0 anyway), q = round-to-nearest-even(x / scale) clamped to +-127 -- the rule is the same on both ranks, the numbers
// are each rank's. After the peer's flag both ranks add float(rank0_q) * rank0_scale + float(rank1_q) * rank1_scale: the
// same two products of the same stored bytes in a fixed rank order on both -- an own-first order would let a fused
// multiply-add keep the unrounded own product on one rank only, and the ranks would drift -- so they stay bit-identical;
// neither rank reuses its unquantized fp32 x. The values and the scales share the half exchanges' slots: the values first
// (a slot holds ts_piece*4 bytes and a piece writes at most ts_piece of them), the scales a fixed ts_piece bytes into the
// slot (4 bytes a row: rows*4 = 4*piece/roww or so, far under the 3*piece of bytes left, and the next slot's values start
// at piece*4). Flags, slots, deadline and launch count are k_ts_sum's. roww must be a multiple of 16 and fit the shared
// row (TsComm checks both). Error: per-row int8 keeps ~7 bits an element before the add (~0.4 % relative).
__global__ void __launch_bounds__(256) k_ts_sum_q(float * __restrict__ x, int8_t * __restrict__ mine, float * __restrict__ ms,
        const int8_t * __restrict__ q0, const float * __restrict__ s0, const int8_t * __restrict__ q1, const float * __restrict__ s1,
        int n, int roww, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    extern __shared__ float sv[];   // the row being quantized (roww floats)
    __shared__ float sm[256];       // its max-abs reduction
    const int nrows = (n + roww - 1) / roww;
    for (int row = blockIdx.x; row < nrows; row += gridDim.x) {
        const int r0 = row * roww, rl = roww < n - r0 ? roww : n - r0, nv = rl & ~15;
        float mx = 0.f;
        for (int c = threadIdx.x; c < nv / 16; c += 256) {   // the row into shared, |.| reduced on the way
            const float4 a = ((const float4 *) (x + r0))[4 * c], b = ((const float4 *) (x + r0))[4 * c + 1];
            const float4 d = ((const float4 *) (x + r0))[4 * c + 2], e = ((const float4 *) (x + r0))[4 * c + 3];
            float * t = sv + 16 * c;
            t[0] = a.x; t[1] = a.y; t[2] = a.z; t[3] = a.w; t[4] = b.x; t[5] = b.y; t[6] = b.z; t[7] = b.w;
            t[8] = d.x; t[9] = d.y; t[10] = d.z; t[11] = d.w; t[12] = e.x; t[13] = e.y; t[14] = e.z; t[15] = e.w;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fmaxf(fabsf(d.z), fabsf(d.w))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(e.x), fabsf(e.y)), fmaxf(fabsf(e.z), fabsf(e.w))));
        }
        for (int i = nv + threadIdx.x; i < rl; i += 256) {
            const float v = x[r0 + i];
            sv[i] = v;
            mx = fmaxf(mx, fabsf(v));
        }
        sm[threadIdx.x] = mx;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
            __syncthreads();
        }
        const float sc = sm[0] > 0.f ? sm[0] / 127.f : 1.f;
        if (threadIdx.x == 0) ms[row] = sc;
        for (int c = threadIdx.x; c < nv / 16; c += 256) {   // quantize out of shared
            const float * t = sv + 16 * c;
            uint4 u;
            int8_t * h = (int8_t *) &u;
            for (int j = 0; j < 16; ++j) {
                const int v = (int) rintf(t[j] / sc);
                h[j] = (int8_t) (v < -127 ? -127 : v > 127 ? 127 : v);
            }
            ((uint4 *) (mine + r0))[c] = u;
        }
        for (int i = nv + threadIdx.x; i < rl; i += 256) {
            const int v = (int) rintf(sv[i] / sc);
            mine[r0 + i] = (int8_t) (v < -127 ? -127 : v > 127 ? 127 : v);
        }
        __syncthreads();   // the row's shared floats are dead: the next iteration may rewrite sv
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int row = blockIdx.x; row < nrows; row += gridDim.x) {
        const int r0 = row * roww, rl = roww < n - r0 ? roww : n - r0, nv = rl & ~15;
        const float a0 = s0[row], a1 = s1[row];
        for (int c = threadIdx.x; c < nv / 16; c += 256) {
            const uint4 u0 = ((const uint4 *) (q0 + r0))[c], u1 = ((const uint4 *) (q1 + r0))[c];
            const int8_t * h0 = (const int8_t *) &u0, * h1 = (const int8_t *) &u1;
            float4 * d = (float4 *) (x + r0) + 4 * c;
            d[0] = make_float4((float) h0[0] * a0 + (float) h1[0] * a1, (float) h0[1] * a0 + (float) h1[1] * a1,
                               (float) h0[2] * a0 + (float) h1[2] * a1, (float) h0[3] * a0 + (float) h1[3] * a1);
            d[1] = make_float4((float) h0[4] * a0 + (float) h1[4] * a1, (float) h0[5] * a0 + (float) h1[5] * a1,
                               (float) h0[6] * a0 + (float) h1[6] * a1, (float) h0[7] * a0 + (float) h1[7] * a1);
            d[2] = make_float4((float) h0[8] * a0 + (float) h1[8] * a1, (float) h0[9] * a0 + (float) h1[9] * a1,
                               (float) h0[10] * a0 + (float) h1[10] * a1, (float) h0[11] * a0 + (float) h1[11] * a1);
            d[3] = make_float4((float) h0[12] * a0 + (float) h1[12] * a1, (float) h0[13] * a0 + (float) h1[13] * a1,
                               (float) h0[14] * a0 + (float) h1[14] * a1, (float) h0[15] * a0 + (float) h1[15] * a1);
        }
        for (int i = nv + threadIdx.x; i < rl; i += 256) x[r0 + i] = (float) q0[r0 + i] * a0 + (float) q1[r0 + i] * a1;
    }
}

// the pinned buffers of the all-reduce: per rank 2 slots (a rank is at most one sum ahead of its peer) and their flags
struct TsComm {
    int dev[2] = {0, 1};
    int roww = 0;             // the exchange's row width (a token's n_embd; i8 quantizes per row)
    float * buf[2] = {};      // host pointers: 2 slots of ts_piece floats a rank (G9_TS_EXCH keeps its halves in the same bytes,
                              // i8 its values + an fp32 scale a row a fixed ts_piece bytes into each slot)
    int * flags = nullptr;    // [rank][slot][TS_NB] x TS_FS
    int * err = nullptr;      // ts_wait.h: TS_ERR ints a rank
    float * dbuf[2][2] = {};  // device pointers: [card of rank r][buffer of rank q]
    int * dflags[2] = {};
    int * dfl[2][2] = {};     // [card of rank r][flags of rank q], slot 0 (rs_p2p.inc may move rank B's into A's VRAM)
    int * derr[2] = {};
    unsigned long long limit[2] = {};
    uint32_t seq[2] = {0, 0};
    // the row split's FFN kernel (qwen4_rsplit.inc): its own buffers, flags and sequence. [card of rank r][buffer of rank q]
    static constexpr size_t RS_INTS = (size_t) 1 << 18, RS_FLAGS = (size_t) 2 * 64 * TS_FS;
    int * rbuf[2] = {}, * rflg[2] = {}, * rb[2][2] = {}, * rf[2][2] = {};
    uint32_t seq2[2] = {0, 0};
    float * stg[2] = {};      // join through the copy engine: per rank [its packed half][the other half], TS_FLOATS each
    static constexpr size_t FLAG_INTS = (size_t) 2 * 2 * TS_NB * TS_FS;
    void * p2p_mem = nullptr; int p2p_dev = -1, p2p_b = -1;   // G9_RS_P2P (rs_p2p.inc): rank B's buffers in A's VRAM, B's rank
    void p2p_init();
    void p2p_free();
    int * fl(int r, int q, int slot) const { return dfl[r][q] + (size_t) slot * TS_NB * TS_FS; }

    TsComm(int a, int b, int roww_ = 0) : roww(roww_) {
        dev[0] = a; dev[1] = b;
        if (ts_exch()) fprintf(stderr, "g9: tensor split: %s all-reduce exchange (G9_TS_EXCH)\n",
                               ts_exch() == 1 ? "f16" : ts_exch() == 2 ? "bf16" : "i8 (per-row scale)");
        if (ts_exch() == 3) {
            if (roww < 16 || roww % 16) throw std::runtime_error("G9_TS_EXCH=i8 needs n_embd a multiple of 16");
            int sh = 0;
            G9_CK(hipDeviceGetAttribute(&sh, hipDeviceAttributeMaxSharedMemoryPerBlock, dev[0]));
            if (roww * 4 + 1024 > sh) throw std::runtime_error("G9_TS_EXCH=i8: n_embd " + std::to_string(roww) +
                                                               " does not fit the quantize kernel's shared row");
        }
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipHostMalloc((void **) &rbuf[r], RS_INTS * 4, fl));
            G9_CK(hipHostMalloc((void **) &rflg[r], RS_FLAGS * 4, fl));
            memset(rflg[r], 0, RS_FLAGS * 4);
            memset(rbuf[r], 0, RS_INTS * 4);   // k_ffn2's flags live in it
        }
        for (int r = 0; r < 2; ++r) G9_CK(hipHostMalloc((void **) &buf[r], 2 * ts_piece() * 4, fl));
        G9_CK(hipHostMalloc((void **) &flags, FLAG_INTS * 4, fl));
        G9_CK(hipHostMalloc((void **) &err, 2 * TS_ERR * 4, fl));
        memset(flags, 0, FLAG_INTS * 4);
        memset(err, 0, 2 * TS_ERR * 4);
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipSetDevice(dev[r]));
            for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &dbuf[r][q], buf[q], 0));
            for (int q = 0; q < 2; ++q) {
                G9_CK(hipHostGetDevicePointer((void **) &rb[r][q], rbuf[q], 0));
                G9_CK(hipHostGetDevicePointer((void **) &rf[r][q], rflg[q], 0));
            }
            G9_CK(hipHostGetDevicePointer((void **) &dflags[r], flags, 0));
            for (int q = 0; q < 2; ++q) dfl[r][q] = dflags[r] + (size_t) q * 2 * TS_NB * TS_FS;
            G9_CK(hipHostGetDevicePointer((void **) &derr[r], err, 0));
            derr[r] += r * TS_ERR;
            G9_CK(hipMalloc((void **) &stg[r], 2 * TS_FLOATS * 4));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev[r]));
            limit[r] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;   // 30 s
        }
        p2p_init();
        G9_CK(hipSetDevice(dev[0]));
    }
    ~TsComm() {
        p2p_free();
        for (int r = 0; r < 2; ++r) if (buf[r]) (void) hipHostFree(buf[r]);
        for (int r = 0; r < 2; ++r) { if (rbuf[r]) (void) hipHostFree(rbuf[r]); if (rflg[r]) (void) hipHostFree(rflg[r]); }
        for (int r = 0; r < 2; ++r) if (stg[r]) (void) hipFree(stg[r]);
        if (flags) (void) hipHostFree(flags);
        if (err) (void) hipHostFree(err);
    }
    // rank r's half of x[0, n) plus the other's, in place, on stream s of rank r's card
    void sum(int r, float * x, size_t n, hipStream_t s) {
        const int ex = ts_exch();
        const size_t piece = ts_piece();
        for (size_t o = 0; o < n; o += piece) {
            const int m = (int) std::min(piece, n - o);
            const uint32_t q = ++seq[r];
            const int slot = q & 1;
            const int nb = std::max(1, std::min(TS_NB, (m + 2047) / 2048));
            int * fm = fl(r, r, slot);
            int * fo = fl(r, r ^ 1, slot);
            if (!ex) k_ts_sum<<<nb, 256, 0, s>>>(x + o, dbuf[r][r] + slot * piece, dbuf[r][r ^ 1] + slot * piece, m, fm, fo, (int) q,
                                                 derr[r], limit[r]);
            else if (ex == 1) k_ts_sum_h<false><<<nb, 256, 0, s>>>(x + o, (uint16_t *) dbuf[r][r] + slot * piece,
                                                                   (const uint16_t *) dbuf[r][r ^ 1] + slot * piece, m, fm, fo, (int) q,
                                                                   derr[r], limit[r]);   // halves: the same buffer, half the bytes a slot
            else if (ex == 2) k_ts_sum_h<true><<<nb, 256, 0, s>>>(x + o, (uint16_t *) dbuf[r][r] + slot * piece,
                                                                   (const uint16_t *) dbuf[r][r ^ 1] + slot * piece, m, fm, fo, (int) q, derr[r],
                                                                   limit[r]);
            else {
                // i8: the values at the slot's start, the scales a fixed piece of bytes in (k_ts_sum_q's comment); the adds
                // read both ranks' bytes in rank 0's order, so a fused multiply-add cannot make the ranks drift
                char * mb = (char *) dbuf[r][r] + (size_t) slot * piece * 4, * ob = (char *) dbuf[r][r ^ 1] + (size_t) slot * piece * 4;
                k_ts_sum_q<<<nb, 256, (size_t) roww * 4, s>>>(x + o, (int8_t *) mb, (float *) (mb + piece), (const int8_t *) (r ? ob : mb),
                        (const float *) ((r ? ob : mb) + piece), (const int8_t *) (r ? mb : ob), (const float *) ((r ? mb : ob) + piece),
                        m, roww, fm, fo, (int) q, derr[r], limit[r]);
            }
        }
    }
    void join(int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s);   // qwen4_rsplit.inc
    void check() const {
        int e[2 * TS_ERR];
        for (int i = 0; i < 2 * TS_ERR; ++i) e[i] = ((volatile int *) err)[i];
        const std::string why = ts_wait_error(e, dev);
        if (!why.empty()) { fprintf(stderr, "g9: tensor split: %s\n", why.c_str()); abort(); }
    }
};
#include "rs_p2p.inc"   // G9_RS_P2P

// rank 1's host thread: one job at a time
// bal (G9_RS_BAL, row split, default on): the two host threads wait for each other spinning on the CPU's pause instruction
// instead of yielding. Traces of the row split's decode (kmap rounds 2c, 15-16 Dec) show both cards' kernels equally long
// (within 0.2 %): the card whose host thread is late (most often card 2, the worker's) waits less at the exchanges and the
// other waits for it. A yield on a loaded box can hand the core away, and the posted job starts late. =0: yield as before.
class TsWorker {
public:
    explicit TsWorker(int dev, bool bal = false) : bal_(bal), th_([this, dev] { loop(dev); }) {}
    ~TsWorker() {
        { std::lock_guard<std::mutex> l(m_); quit_ = true; posted_.fetch_add(1); }
        cv_.notify_one();
        th_.join();
    }
    // returns the job's ticket (wait's argument)
    uint64_t post(std::function<void()> f) {
        uint64_t t;
        { std::lock_guard<std::mutex> l(m_); job_ = std::move(f); t = posted_.fetch_add(1) + 1; }
        cv_.notify_one();
        return t;
    }
    // waits for job t; returns what it threw (null: nothing). done_ is the ticket of the job that ended last: jobs run inside
    // a job (serve) end before it, so done_ == t only once t itself ended
    std::exception_ptr wait(uint64_t t) {
        while (done_.load(std::memory_order_acquire) != t) relax();
        std::exception_ptr e = ex_;
        ex_ = nullptr;
        return e;
    }
    // row split, a prefill between two chunks (Qwen35::pf_yield). Rank 1's job (its prefill) calls serve() there: it runs
    // the jobs rank 0 posts meanwhile (rank 0's yield_fn: decode rounds, another prompt's read, each call fanned out as at
    // the top level) until rank 0 calls release(); false: rank 0's yield threw (rank 1 then stops its read too). Rank 0
    // first waits in arrive() until rank 1 is there (nothing of rank 1's chunk still runs on the host: rank 0's calls may
    // use rank 1's stream and shared state, as when the worker is idle); false: job t (rank 1's prefill) ended instead.
    bool serve() {
        arrived_.store(true, std::memory_order_release);
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            while (posted_.load() == seen_ && !rel_.load() && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                relax();
            std::function<void()> f;
            uint64_t t;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen_ || rel_.load(); });
                if (posted_.load() == seen_) return rel_.exchange(0) == 1;   // rank 0 posts nothing after release
                t = seen_ = posted_.load();
                f = std::move(job_);
            }
            run(f, t);
        }
    }
    bool arrive(uint64_t t) {
        for (;;) {
            if (arrived_.exchange(false, std::memory_order_acq_rel)) return true;
            if (done_.load(std::memory_order_acquire) == t) return false;
            relax();
        }
    }
    void release(bool stop) {
        { std::lock_guard<std::mutex> l(m_); rel_.store(stop ? 2 : 1); }
        cv_.notify_one();
    }
private:
    void relax() const {
        if (bal_) { for (int i = 0; i < 16; ++i) __builtin_ia32_pause(); }
        else std::this_thread::yield();
    }
    void run(std::function<void()> & f, uint64_t t) {
        try { f(); } catch (...) { ex_ = std::current_exception(); }
        done_.store(t, std::memory_order_release);
    }
    void loop(int dev) {
        G9_CK(hipSetDevice(dev));
        for (;;) {
            // spin a little (decode posts every few ms), then sleep
            const auto t0 = std::chrono::steady_clock::now();
            while (posted_.load() == seen_ && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                relax();
            std::function<void()> f;
            uint64_t t;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen_; });
                t = seen_ = posted_.load();
                if (quit_) return;
                f = std::move(job_);
            }
            run(f, t);
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::atomic<uint64_t> posted_{0}, done_{0};
    uint64_t seen_ = 0;                  // the worker thread's: the last job it took (loop or serve)
    std::atomic<bool> arrived_{false};   // serve: rank 1 is at the chunk boundary
    std::atomic<int> rel_{0};            // release: 1 go on, 2 stop
    std::exception_ptr ex_;
    bool quit_ = false;
    const bool bal_;
    std::thread th_;   // last: starts after the members above exist
};

// the row split's cut (G9_RSPLIT): the heads' input rows, the trunk's routed experts' and the lm head's output rows
static bool rs_mtp_cut(const QwenConfig & c, const TensorInfo & t);   // rs_mtp.inc
static TensorSlice rs_slice(const QwenConfig & c, const TensorInfo & t) {
    TensorSlice s;
    auto has = [&](const char * n) { return t.name.find(n) != std::string::npos; };
    if (t.name == "output.weight" || t.name == "token_embd.weight") s = {1, 2 * Qwen35::RS_RUN};
    else if (t.name.rfind("blk.", 0) != 0) return {};
    else if (has(".attn_q.weight") || has(".attn_k.weight") || has(".attn_v.weight")) s = ts_slice(c, t);   // the MTP block's too
    else if (!c.moe && (has(".ffn_gate.weight") || has(".ffn_up.weight") || has(".ffn_down.weight"))) s = {1, t.ne[1]};   // Qwen3.8-27B, its MTP block's too
    else if (rs_mtp_cut(c, t)) s = {1, t.ne[1]};   // rs_mtp.inc (G9_RS_MTP): the MTP block's routed experts, cut as the trunk's
    else if (std::stoi(t.name.substr(4)) >= c.n_layer || has(".attn_output.weight") || has(".ssm_out.weight")) return {};   // these two read whole rows of heads
    else if (has(".ffn_gate_exps.weight") || has(".ffn_up_exps.weight") || has(".ffn_down_exps.weight")) s = {1, t.ne[1]};
    else if (has(".attn_") || has(".ssm_")) s = ts_slice(c, t);
    s.same = true;
    s.full = !c.moe;
    return s;
}

// what rank 0 owns
struct TsGroup {
    TsComm comm;
    std::unique_ptr<Qwen35> peer;
    std::unique_ptr<TsWorker> worker;
    bool inside = false;   // a fanned-out call is running: its inner calls (prefill -> forward_n -> ..) stay local
    uint64_t job = 0;      // its ticket (TsWorker::post)
    TsGroup(int a, int b, int roww) : comm(a, b, roww) {}
};

// ts_config, ts_slice: tsplit_cut.h (the fit check uses them too)
