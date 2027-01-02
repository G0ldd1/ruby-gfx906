// A deadline for one-card waits between the blocks of a launch (the row-split kernels have their own). A block that waits
// for a counter longer than G9_WAIT_LIMIT seconds (30; 0: no limit) writes which kernel, block and counter it was to host
// memory and goes on, and every later wait gives up at once, so the queue drains. The launch's numbers are then wrong:
// wait_check() runs wherever the host is about to use results, prints the record and aborts.
// Include after hip_runtime.h, in one translation unit (it defines the device variable).
#pragma once
#include <cstdio>
#include <cstdlib>
#include <mutex>

enum WaitSite : int { WAIT_HCF = 1, WAIT_HCFN, WAIT_ROUTER_B, WAIT_R5, WAIT_R6, WAIT_CHAIN };

struct WaitRec { int stuck, site; unsigned block, blocks; unsigned long long have, want; };   // pinned host memory, one a card
struct WaitDev { WaitRec * rec; unsigned long long lim; unsigned claim, pad; };               // lim: wall_clock64() ticks
__device__ WaitDev g9_wait_dev;

// one thread of a block: until *p >= want. The clock is read every 1024 polls, so a normal wait only polls.
template <class T>
static __device__ __forceinline__ void wait_ge(T * p, T want, int site) {
    unsigned long long t0 = 0;
    T have;
    for (unsigned n = 1; (have = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) < want; ++n) {
        __builtin_amdgcn_s_sleep(1);
        if (n & 1023u) continue;
        const unsigned long long lim = g9_wait_dev.lim, now = wall_clock64();
        if (!lim) continue;
        if (__hip_atomic_load(&g9_wait_dev.claim, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
        if (!t0) t0 = now;
        if (now - t0 <= lim) continue;
        if (atomicCAS(&g9_wait_dev.claim, 0u, 1u) == 0u) {   // the first one reports; plain stores: no PCIe atomics needed
            WaitRec * r = g9_wait_dev.rec;
            // gridDim.x would add HIP's 256 hidden argument bytes to every launch of the kernel. The packet has it: threads / block size.
            // volatile: the packet is in host memory, and the compiler must not move this read (1.3 us) to before the loop
            const auto * pkt = (const volatile unsigned *) __builtin_amdgcn_dispatch_ptr();
            r->site = site; r->block = blockIdx.x; r->blocks = pkt[3] / (pkt[1] & 0xffffu); r->have = have; r->want = want;
            __hip_atomic_store(&r->stuck, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
}

// ---------------------------------------------------------------- host
constexpr int WAIT_DEVS = 64;
inline WaitRec * g_wait_recs = nullptr;   // [WAIT_DEVS], pinned

inline int wait_limit_s() {
    const char * v = getenv("G9_WAIT_LIMIT");
    if (!v || !*v) return 30;
    char * e = nullptr;
    const long s = strtol(v, &e, 10);
    if (*e || s < 0 || s > 3600) { fprintf(stderr, "g9: G9_WAIT_LIMIT=%s is not 0 .. 3600 seconds: 30 is used\n", v); return 30; }
    return (int) s;
}

inline const char * wait_site_name(int site) {
    switch (site) {
        case WAIT_HCF: return "k_q4_hcf (mixer, one column)";
        case WAIT_HCFN: return "k_hcfn (mixer, several columns)";
        case WAIT_ROUTER_B: return "k_q4_router_b (router, several columns)";
        case WAIT_R5: return "k_q4_router_r5 (G9_R5_ROUTER)";
        case WAIT_R6: return "k_q4_r6_hc (G9_R6_HC)";
        case WAIT_CHAIN: return "the two-queue step (G9_Q4_CHAIN)";
        default: return "an unknown kernel";
    }
}

// false: nothing is stuck
inline bool wait_report(const WaitRec * recs, int n, FILE * out) {
    bool any = false;
    for (int d = 0; recs && d < n; ++d) {
        if (!__atomic_load_n(&recs[d].stuck, __ATOMIC_ACQUIRE)) continue;
        any = true;
        fprintf(out, "g9: a GPU kernel waited longer than %d s and gave up: %s, card %d, block %u of %u, counter %llu, needed %llu. "
                     "Its results are not usable, so this process stops. Please report this line.\n", wait_limit_s(),
                wait_site_name(recs[d].site), d, recs[d].block, recs[d].blocks, recs[d].have, recs[d].want);
    }
    return any;
}
inline void wait_check() {
    if (wait_report(g_wait_recs, WAIT_DEVS, stderr)) { fflush(stderr); abort(); }
}

#ifndef WAIT_LIMIT_NO_HOST
// the current card's deadline; once a card, before its first launch
inline void wait_arm() {
    static std::mutex mu;
    static bool armed[WAIT_DEVS] = {};
    std::lock_guard<std::mutex> lk(mu);
    int dev = 0;
    G9_CK(hipGetDevice(&dev));
    if (dev < 0 || dev >= WAIT_DEVS || armed[dev]) return;
    armed[dev] = true;
    const int s = wait_limit_s();
    if (!s) return;
    if (!g_wait_recs) {
        WaitRec * r = nullptr;
        G9_CK(hipHostMalloc((void **) &r, sizeof(WaitRec) * WAIT_DEVS, hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped));
        for (int i = 0; i < WAIT_DEVS; ++i) r[i] = {};
        g_wait_recs = r;
    }
    int khz = 0;
    G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
    WaitDev d = {};
    G9_CK(hipHostGetDevicePointer((void **) &d.rec, g_wait_recs, 0));
    d.rec += dev;
    d.lim = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * (unsigned) s;
    G9_CK(hipMemcpyToSymbol(HIP_SYMBOL(g9_wait_dev), &d, sizeof d));
}
#endif
