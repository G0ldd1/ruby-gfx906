// Row split, prompt reading (G9_RS_PF=1, default 0): the large exchanges of TsComm::join on two streams, so one card's half
// goes out (device -> host) while the other card's half comes in (host -> device). Included by qwen4_rsplit.inc before
// TsComm::join (inside namespace g9).
//
// What the row split's prefill does (v2): every routed expert's gate / up / down rows, half of the attention and GDN heads
// and half of the lm head on each card, as llama.cpp's row split does for a prompt; the hc mixers, the router, the shared
// expert and the two output matrices (whose inputs are joined first) on both. A layer of a prompt chunk exchanges the
// head outputs (int8), the experts' SwiGLU rows (q8_1) and the FFN output (fp32): about 8.5 KB a token a card, each
// through pinned host memory with the copy engine, out and back in one after the other on the layer's stream.
//
// Here (exchanges of G9_RS_DMA KiB and more, up to CAP): the rows are cut into k pieces (G9_RS_PF_K, default: one a MiB,
// 2 .. 8). The layer's stream copies piece i out and raises a flag; a second stream of the same card waits for the other
// card's flag of piece i and copies it in, so the way in of piece i runs while piece i + 1 goes out. The layer's stream
// waits for the second one before it places the halves. Only bytes move: the numbers are v2's, bit for bit.
// G9_RS_PF=0 or unset: TsComm::join as in v2.

namespace rspf {
constexpr size_t CAP = (size_t) 8 << 20;   // bytes of one card's half an exchange (more: v2's join)
constexpr int FS = 32;                     // ints between the two cards' flags (separate cache lines)

__global__ void k_pf_flag(int * f, int v) {
    __threadfence_system();
    if (threadIdx.x == 0) __hip_atomic_store(f, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
// waits until the other card's piece counter reaches v (30 s deadline as k_rs_join: err, never hang the card)
__global__ void k_pf_wait(const int * f, int v, int * err, unsigned long long limit) {
    if (threadIdx.x == 0) {
        const unsigned long long t0 = wall_clock64();
        while (__hip_atomic_load(f, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - v < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = v; break; }
        }
    }
    __threadfence_system();
}

// both cards' pinned buffers (host): [card][set] CAP bytes; set = exchange & 1. The piece counters: [card] FS ints apart
struct Shared {
    uint8_t * hb[2][2] = {};
    int * flg = nullptr;   // kept to the end of the process (no HIP calls at exit)
};
// one card's: its second stream, events, device staging (its packed half, the other half), counters
struct Rank {
    hipStream_t s2 = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    uint8_t * out = nullptr, * in = nullptr;
    int * dflg[2] = {};          // the counters' device pointers on this card
    uint32_t xn = 0;             // exchanges so far
    int pieces = 0;              // pieces so far (both cards count the same sequence)
};
struct State { Shared sh; Rank rk[2]; std::once_flag once; std::once_flag ronce[2]; std::atomic<bool> ok{true}; };

inline State & state(const TsComm & C) {
    static std::mutex m;
    static std::map<const TsComm *, State *> all;   // never freed (see Shared)
    std::lock_guard<std::mutex> l(m);
    auto & p = all[&C];
    if (!p) p = new State();
    return *p;
}

// the switch, read once
inline bool on() { static const bool v = getenv("G9_RS_PF") && atoi(getenv("G9_RS_PF")) != 0; return v; }
} // namespace rspf

// rank r's join on stream s (TsComm::join's arguments): true when done here, false: v2's join runs
static bool rs_pf_join(TsComm & C, int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s) {
    using namespace rspf;
    if (!on() || n < 1 || w < 4 || w % 4) return false;
    static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
    const size_t by = (size_t) n * w * 4;
    if (!dma || by < dma || by > CAP) return false;   // the same answer on both cards: the halves have one shape
    State & S = state(C);
    std::call_once(S.once, [&] {
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (auto & c : S.sh.hb) for (auto *& p : c) if (hipHostMalloc((void **) &p, CAP, fl) != hipSuccess) { p = nullptr; S.ok = false; }
        if (hipHostMalloc((void **) &S.sh.flg, 2 * FS * 4, fl) != hipSuccess) { S.sh.flg = nullptr; S.ok = false; }
        else memset(S.sh.flg, 0, 2 * FS * 4);
    });
    Rank & R = S.rk[r];
    std::call_once(S.ronce[r], [&] {
        if (!S.ok) return;
        int cur = 0;
        G9_CK(hipGetDevice(&cur));
        G9_CK(hipSetDevice(C.dev[r]));
        bool ok = hipStreamCreateWithFlags(&R.s2, hipStreamNonBlocking) == hipSuccess &&
                  hipEventCreateWithFlags(&R.e0, hipEventDisableTiming) == hipSuccess &&
                  hipEventCreateWithFlags(&R.e1, hipEventDisableTiming) == hipSuccess &&
                  hipMalloc((void **) &R.out, CAP) == hipSuccess && hipMalloc((void **) &R.in, CAP) == hipSuccess;
        int * f = nullptr;
        ok = ok && hipHostGetDevicePointer((void **) &f, S.sh.flg, 0) == hipSuccess;
        if (ok) for (int q = 0; q < 2; ++q) R.dflg[q] = f + q * FS;
        G9_CK(hipSetDevice(cur));
        if (!ok) { fprintf(stderr, "g9: G9_RS_PF: no room for the exchange buffers on card %d\n", C.dev[r]); S.ok = false; }
    });
    // a failed allocation stops the process: the two cards must never take different paths
    if (!S.ok) { fprintf(stderr, "g9: G9_RS_PF: exchange buffers missing (set G9_RS_PF=0)\n"); abort(); }
    static const int kenv = getenv("G9_RS_PF_K") ? atoi(getenv("G9_RS_PF_K")) : 0;
    int k = kenv > 0 ? kenv : (int) ((by + ((size_t) 1 << 20) - 1) >> 20);
    k = std::max(2, std::min(8, std::min(k, n)));
    const int pr = (n + k - 1) / k;   // rows a piece
    k = (n + pr - 1) / pr;
    const int set = (int) (R.xn++ & 1);
    uint8_t * mine = S.sh.hb[r][set];
    const uint8_t * theirs = S.sh.hb[r ^ 1][set];
    const int * sp = (const int *) src;
    // the packed half: the rows contiguous (w ints a row)
    const uint8_t * pk = (const uint8_t *) src;
    if (ss != w) {
        const unsigned gb = (unsigned) std::min<size_t>(240, (by / 16 + 255) / 256);
        k_rs_copy<<<gb, 256, 0, s>>>(sp, ss, (int *) R.out, w, w, n);
        pk = R.out;
    }
    // the second stream starts after everything queued so far on s (the last exchange's placement read R.in)
    G9_CK(hipEventRecord(R.e0, s));
    G9_CK(hipStreamWaitEvent(R.s2, R.e0, 0));
    const int p0 = R.pieces;
    for (int i = 0; i < k; ++i) {
        const int a = i * pr, m = std::min(pr, n - a);
        const size_t o = (size_t) a * w * 4, b = (size_t) m * w * 4;
        G9_CK(hipMemcpyAsync(mine + o, pk + o, b, hipMemcpyDeviceToHost, s));
        k_pf_flag<<<1, 64, 0, s>>>(R.dflg[r], p0 + i + 1);
    }
    for (int i = 0; i < k; ++i) {
        const int a = i * pr, m = std::min(pr, n - a);
        const size_t o = (size_t) a * w * 4, b = (size_t) m * w * 4;
        k_pf_wait<<<1, 64, 0, R.s2>>>(R.dflg[r ^ 1], p0 + i + 1, C.derr[r], C.limit[r]);
        G9_CK(hipMemcpyAsync(R.in + o, theirs + o, b, hipMemcpyHostToDevice, R.s2));
    }
    R.pieces = p0 + k;
    G9_CK(hipEventRecord(R.e1, R.s2));
    G9_CK(hipStreamWaitEvent(s, R.e1, 0));
    // the halves into place: this card's at int r w of each dst row, the other card's at (r ^ 1) w
    const unsigned gb = (unsigned) std::min<size_t>(240, (by / 16 + 255) / 256);
    int * dp = (int *) dst;
    if (sp != dp + (size_t) r * w) k_rs_copy<<<gb, 256, 0, s>>>(sp, ss, dp + (size_t) r * w, ds, w, n);
    k_rs_copy<<<gb, 256, 0, s>>>((const int *) R.in, w, dp + (size_t) (r ^ 1) * w, ds, w, n);
    return true;
}
