// R23: make a launch cheaper on a card whose PCIe window covers only part of its VRAM (MI50: 16 of 32 GB).
//
// 1. Arguments. HIP keeps kernel arguments in host memory there (HIP_FORCE_DEV_KERNARG needs a full window), so the first scalar load of
//    every launch crosses PCIe (~0.7 us). Here a CPU-visible, GPU-uncached VRAM buffer (amdgpu GEM) is mapped by both sides. Just before
//    the doorbell each packet's argument block is copied into it, the host data path is flushed, and the packet points at the copy.
// 2. Code. Instructions are fetched one 64-byte line at a time. The weights streamed by the previous launches push code out of L2, and
//    each missing line then costs an HBM access. Every kernel gets a short stub that runs first: one wave loads the kernel's code as data,
//    64 lines per instruction, then jumps to it.
//
// The HSA entry points below are found before libhsa-runtime64's own ones (they live in the executable, or in a preloaded library).
// G9_R23_KARG=1 and G9_R23_CODE=1 turn the parts on; g9-server has them on for Qwen4. If anything fails during set-up, HIP is left as it is. x86-64, gfx906 only.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <emmintrin.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
namespace {
constexpr uint32_t SLOT = 512;                       // argument slot
constexpr uint32_t STUB = 256, KD = 192, PAGE = 4096;   // stub slot: code, then its kernel descriptor
int env(const char * n, int d) { const char * v = getenv(n); return v ? atoi(v) : d; }
bool want_karg = env("G9_R23_KARG", 0) == 1, want_code = env("G9_R23_CODE", 0) == 1, on = want_karg || want_code;   // set before the first HIP call, never after
const bool stats = env("G9_R23_STATS", 0) == 1;
struct Kernel { uint32_t args = 0, size = 0; uint64_t entry = 0, stub = 0, owner = 0; };
struct Card { hsa_agent_t gpu{}; hsa_amd_hdp_flush_t hdp{}; int render = -1; char * pool = nullptr; size_t pool_size = 0, pool_used = 0; };
Card cards[4]; int n_cards = 0;   // every gfx906 the process sees; more than four: the others keep HIP's own path
struct Queue { hsa_queue_t * q; uint64_t bell, next, slots; char * cpu, * gpu; bool tried; uint64_t * filled, * fence; uint64_t last_fence; Card * card; };   // q null: free; its window waits for the next queue of that size on that card
Queue queues[16]{}; std::atomic<int> n_queues{0}; std::mutex mu;
std::unordered_map<uint64_t, Kernel> & kernels() { static auto * m = new std::unordered_map<uint64_t, Kernel>; return *m; }   // never destroyed: HIP still launches from late destructors
long n_all = 0, n_vram = 0, n_stub = 0;

template <class F> F real(const char * n) { return (F) dlsym(RTLD_NEXT, n); }
void report() { if (stats) fprintf(stderr, "r23: %ld launches, %ld with arguments in VRAM, %ld with their code prefetched\n", n_all, n_vram, n_stub); }
bool fail(const char * w) { fprintf(stderr, "r23: %s failed, launch arguments stay in host memory\n", w); return false; }

bool window(Queue & q) {
    if (q.cpu) return true;   // kept from a destroyed queue
    Card & cd = *q.card; hsa_agent_t gpu = cd.gpu; auto & hdp = cd.hdp; int & render = cd.render;
    q.tried = true; q.slots = 2ull * q.q->size; const size_t bytes = q.slots * SLOT;   // reused two queue lengths later, and only when the launch is known to be done (doorbell)
    if (!hdp.HDP_MEM_FLUSH_CNTL && (hsa_agent_get_info(gpu, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_HDP_FLUSH, &hdp) || !hdp.HDP_MEM_FLUSH_CNTL)) return fail("HDP flush register");
    if (render < 0) {
        uint32_t bdf = 0, dom = 0; hsa_agent_get_info(gpu, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_BDFID, &bdf); hsa_agent_get_info(gpu, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_DOMAIN, &dom);
        char want[32], p[64], l[256]; snprintf(want, sizeof want, "%04x:%02x:%02x.%u", dom, bdf >> 8 & 255, bdf >> 3 & 31, bdf & 7);
        for (int i = 128; i < 192 && render < 0; ++i) {   // the render node of this very card
            snprintf(p, sizeof p, "/sys/class/drm/renderD%d/device", i); const ssize_t n = readlink(p, l, sizeof l - 1); if (n <= 0) continue; l[n] = 0;
            if (const char * b = strrchr(l, '/'); b && !strcmp(b + 1, want)) { snprintf(p, sizeof p, "/dev/dri/renderD%d", i); render = open(p, O_RDWR | O_CLOEXEC); break; }
        }
        if (render < 0) return fail("opening the render node");
    }
    // Linux up to 6.17 refuses COHERENT at creation (EINVAL): then the same buffer without it. G9_R23_COHERENT=0 goes there straight away (tests)
    static const bool coherent = !getenv("G9_R23_COHERENT") || strcmp(getenv("G9_R23_COHERENT"), "0");
    drm_amdgpu_gem_create c{};
    auto create = [&](uint64_t extra) {
        c = {}; c.in.bo_size = bytes; c.in.alignment = 2 << 20; c.in.domains = AMDGPU_GEM_DOMAIN_VRAM; c.in.domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | extra;
        return ioctl(render, DRM_IOCTL_AMDGPU_GEM_CREATE, &c) == 0;
    };
    bool made = coherent && create(AMDGPU_GEM_CREATE_COHERENT);
    if (!made && (!coherent || errno == EINVAL)) made = create(0);
    if (!made) return fail("allocating the window");
    drm_amdgpu_gem_mmap m{}; m.in.handle = c.out.handle; drm_prime_handle ph{}; ph.handle = c.out.handle; ph.flags = DRM_CLOEXEC | DRM_RDWR; ph.fd = -1;
    void * cpu = ioctl(render, DRM_IOCTL_AMDGPU_GEM_MMAP, &m) ? MAP_FAILED : mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, render, m.out.addr_ptr);
    const bool shared = cpu != MAP_FAILED && !ioctl(render, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph);
    drm_gem_close h{}; h.handle = c.out.handle; ioctl(render, DRM_IOCTL_GEM_CLOSE, &h);   // the two mappings keep the buffer
    size_t sz = 0; void * g = nullptr; const bool mapped = shared && !hsa_amd_interop_map_buffer(1, &gpu, ph.fd, 0, &sz, &g, nullptr, nullptr) && g;
    if (ph.fd >= 0) close(ph.fd);
    if (!mapped || sz < bytes || (uintptr_t) g % SLOT) { if (mapped) hsa_amd_interop_unmap_buffer(g); if (cpu != MAP_FAILED) munmap(cpu, bytes); return fail("mapping the window"); }
    q.gpu = (char *) g; q.cpu = (char *) cpu; return true;
}

// ---- stubs
hsa_status_t vram_pool(hsa_amd_memory_pool_t p, void * d) {
    hsa_amd_segment_t g; uint32_t f = 0; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &g); hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &f);
    if (g != HSA_AMD_SEGMENT_GLOBAL || !(f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)) return HSA_STATUS_SUCCESS;
    *(hsa_amd_memory_pool_t *) d = p; return HSA_STATUS_INFO_BREAK;
}
// kd: the kernel's descriptor. Fills one STUB-byte slot (code first, descriptor at KD). False: the kernel keeps its own entry.
bool make_stub(const uint32_t * kd, const Kernel & k, uint32_t * w) {
    const uint32_t rsrc1 = kd[12], rsrc2 = kd[13], size = k.size, n = ((rsrc1 & 63) + 1) * 4, sgprs = 16 * (1 + (rsrc1 >> 7 & 7)), user = rsrc2 >> 1 & 31;
    const uint32_t ids = __builtin_popcount(rsrc2 >> 7 & 7), live = user + ids + (rsrc2 >> 10 & 1) + (rsrc2 & 1);
    if (size < 256 || n < 8 || !ids || live + 2 > sgprs) return false;   // vcc is the last two scalar registers: they must not hold an input
    const uint32_t a = n - 2, v = n - 1, chunks = std::min((size + PAGE - 1) / PAGE, 64u);   // v0..v2 are inputs, the last two registers are not
    uint32_t p = 0; auto o = [&](uint32_t x) { w[p++] = x; }; auto inl = [](uint32_t x) { return 128 + x; };   // inline constant 0..64
    constexpr uint32_t M0 = 124;
    auto enter = [&] { o(0xBEEA00FF); o((uint32_t) k.entry); o(0xBEEB00FF); o((uint32_t) (k.entry >> 32)); o(0xBE801D6A); };   // vcc = entry; s_setpc vcc
    o(0x7ED40500); o(0xBF07806A); o(0xBF840005);                                     // vcc_lo = first lane's v0; s_cmp_lg vcc_lo, 0; s_cbranch_scc0 +5: first wave of the group
    const uint32_t out = p; enter();                                                 // every other wave leaves within the first 64 bytes
    o(0xBEFC0000 | user);                                                            // m0 = x + y + z of the group
    for (uint32_t i = 1; i < ids; ++i) o(0x80000000 | M0 << 16 | (user + i) << 8 | M0);
    o(0xBF080000 | inl(chunks - 1) << 8 | M0); o(0xBF850000 | ((out - p - 1) & 0xffff));   // groups 0..chunks-1 fetch 4 KB each
    const uint32_t start = size < PAGE ? 0 : size - PAGE;
    o(0x8E7C8C7C); o(0x83FCFF7C); o(start); o(0x806AFF7C); o((uint32_t) k.entry); o(0x826BFF80); o((uint32_t) (k.entry >> 32));   // vcc = entry + min(m0 << 12, start)
    o(0xD28C0000 | a); o(0x000100C1); o(0xD28D0000 | a); o(0x000200C1 | (256 + a) << 9); o(0x24000000 | a << 17 | a << 9 | inl(6));   // v[a] = lane * 64
    if (size < PAGE) { o(0x1C0000FF | a << 17 | a << 9); o((size - 4) & ~63u); }     // stay inside a short kernel
    o(0xDC508000); o(0x006A0000 | v << 24 | a); o(0xBF8C0F70);                       // global_load_dword v[v], v[a], vcc; s_waitcnt vmcnt(0)
    enter();
    if (p * 4 > KD) return false;
    memcpy(w + KD / 4, kd, 64); const int64_t back = -(int64_t) KD; memcpy(w + KD / 4 + 4, &back, 8);
    return true;
}
struct Found { std::vector<uint64_t> kd; };
hsa_status_t collect(hsa_executable_t e, hsa_agent_t, hsa_executable_symbol_t y, void * d) {
    hsa_symbol_kind_t kind; uint64_t kd = 0; if (hsa_executable_symbol_get_info(y, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind) || kind != HSA_SYMBOL_KIND_KERNEL) return HSA_STATUS_SUCCESS;
    uint32_t n = 0; if (hsa_executable_symbol_get_info(y, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kd) || hsa_executable_symbol_get_info(y, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &n)) return HSA_STATUS_SUCCESS;
    Kernel & k = kernels()[kd]; k = {}; k.owner = e.handle; k.args = n; ((Found *) d)->kd.push_back(kd); return HSA_STATUS_SUCCESS;
}
hsa_status_t each_gpu(hsa_agent_t a, void *) {
    hsa_device_type_t t; char nm[64] = {}; if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) || t != HSA_DEVICE_TYPE_GPU || hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, nm) || strcmp(nm, "gfx906")) return HSA_STATUS_SUCCESS;
    if (n_cards < 4) cards[n_cards++].gpu = a;
    return HSA_STATUS_SUCCESS;
}
bool target() { if (!n_cards) hsa_iterate_agents(each_gpu, nullptr); return n_cards > 0; }
Card * card_of(hsa_agent_t a) { if (target()) for (int i = 0; i < n_cards; ++i) if (cards[i].gpu.handle == a.handle) return &cards[i]; return nullptr; }
void loaded_on(hsa_executable_t e, Card & cd) {   // mu is held
    const hsa_agent_t gpu = cd.gpu; char * & pool = cd.pool; size_t & pool_size = cd.pool_size, & pool_used = cd.pool_used;
    Found f; hsa_executable_iterate_agent_symbols(e, gpu, collect, &f); if (f.kd.size() < 2 || !want_code) return;
    const uint64_t lo = *std::min_element(f.kd.begin(), f.kd.end()), hi = *std::max_element(f.kd.begin(), f.kd.end()) + 64;
    hsa_amd_pointer_info_t pi{}; pi.size = sizeof pi; if (hsa_amd_pointer_info((void *) lo, &pi, nullptr, nullptr, nullptr)) return;
    const uint64_t base = (uint64_t) pi.agentBaseAddress, end = base + pi.sizeInBytes; if (!base || base > lo || hi > end || hi - lo > (64u << 20)) return;   // one allocation
    std::vector<uint32_t> kd((hi - lo) / 4); if (hsa_memory_copy(kd.data(), (void *) lo, hi - lo)) return;
    std::vector<uint64_t> at; std::vector<uint64_t> entry;
    for (uint64_t d : f.kd) { int64_t delta; memcpy(&delta, &kd[(d - lo) / 4 + 4], 8); const uint64_t x = d + delta; if (x < base || x >= end || x % 256) return; entry.push_back(x); }
    at = entry; std::sort(at.begin(), at.end());
    const size_t need = f.kd.size() * STUB; if (pool_used + need > pool_size) {
        hsa_amd_memory_pool_t p{}; hsa_amd_agent_iterate_memory_pools(gpu, vram_pool, &p); pool_size = (std::max<size_t>(need, 2 << 20) + 0x1fffff) & ~0x1fffffull; pool_used = 0;
        if (!p.handle || hsa_amd_memory_pool_allocate(p, pool_size, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, (void **) &pool)) { pool_size = 0; return; }
    }
    std::vector<uint32_t> w(need / 4); std::vector<std::pair<uint64_t, uint64_t>> made;
    for (size_t i = 0; i < f.kd.size(); ++i) {
        const auto nx = std::upper_bound(at.begin(), at.end(), entry[i]); if (nx == at.end() || *nx - entry[i] > (1u << 20)) continue;   // the last kernel's size is unknown
        Kernel & k = kernels()[f.kd[i]]; k.entry = entry[i]; k.size = *nx - entry[i];   // up to the next kernel, at most 255 bytes of padding too many
        if (make_stub(&kd[(f.kd[i] - lo) / 4], k, &w[made.size() * STUB / 4])) made.push_back({f.kd[i], (uint64_t) pool + pool_used + made.size() * STUB});
    }
    if (made.empty() || hsa_memory_copy(pool + pool_used, w.data(), made.size() * STUB)) return;
    for (auto & m : made) kernels()[m.first].stub = m.second;
    pool_used += made.size() * STUB;
}
void loaded(hsa_executable_t e) { std::lock_guard<std::mutex> g(mu); if (target()) for (int i = 0; i < n_cards; ++i) loaded_on(e, cards[i]); }

const Kernel * known(const hsa_kernel_dispatch_packet_t * p) { auto it = kernels().find(p->kernel_object); return it == kernels().end() ? nullptr : &it->second; }
void doorbell(hsa_signal_t s, int64_t v) {
    for (int i = 0; i < n_queues; ++i) if (__atomic_load_n(&queues[i].bell, __ATOMIC_RELAXED) == s.handle) {
        std::lock_guard<std::mutex> g(mu); Queue & q = queues[i]; if (!q.q) return; const uint64_t from = q.next; bool any = false;
        auto each = [&](auto f) {
            for (uint64_t at = from; (int64_t) at <= v; ++at) {
                auto * p = (hsa_kernel_dispatch_packet_t *) q.q->base_address + (at & (q.q->size - 1));
                if ((__atomic_load_n(&p->header, __ATOMIC_ACQUIRE) & 255) == HSA_PACKET_TYPE_KERNEL_DISPATCH) if (const Kernel * k = known(p)) f(p, *k, at);
            }
        };
        auto fits = [&](const hsa_kernel_dispatch_packet_t * p, const Kernel & k) { return want_karg && p->kernarg_address && (uintptr_t) p->kernarg_address % 16 == 0 && k.args && k.args <= SLOT; };
        if (want_karg && !q.tried) window(q);
        // Two passes. Another thread can publish a packet between them, so only the packets copied by the first are redirected by the second.
        if (q.cpu && !q.filled && (!(q.filled = (uint64_t *) calloc(q.slots, 8)) || !(q.fence = (uint64_t *) calloc(q.slots, 8)))) q.cpu = nullptr;   // never freed: HIP still launches from late destructors
        // When packet `at` is written, the card has taken packet at - size (the queue has no other free place). A packet with the barrier
        // bit is taken only after all before it are done, so one in (at - slots, at - size] means the slot's last launch, at - slots, is
        // done too. fence[i]: 1 + the last such packet up to i. Without one the arguments stay where HIP put them.
        if (q.cpu) for (uint64_t at = from; (int64_t) at <= v; ++at) {
            const uint16_t h = __atomic_load_n(&((hsa_kernel_dispatch_packet_t *) q.q->base_address + (at & (q.q->size - 1)))->header, __ATOMIC_ACQUIRE);
            if ((h & 255) != HSA_PACKET_TYPE_INVALID && (h >> HSA_PACKET_HEADER_BARRIER & 1)) q.last_fence = at + 1;
            q.fence[at % q.slots] = q.last_fence;
        }
        auto done = [&](uint64_t at) { return at < q.slots || q.fence[(at - q.q->size) % q.slots] > at - q.slots + 1; };
        if (q.cpu) each([&](hsa_kernel_dispatch_packet_t * p, const Kernel & k, uint64_t at) {
            if (!fits(p, k) || !done(at)) return;
            q.filled[at % q.slots] = at + 1; __m128i * d = (__m128i *) (q.cpu + at % q.slots * SLOT); const __m128i * a = (const __m128i *) p->kernarg_address; any = true;
            for (uint32_t n = 0; n < (k.args + 15) / 16; ++n) _mm_stream_si128(d + n, _mm_loadu_si128(a + n));
        });
        if (any) { _mm_sfence(); auto * f = (volatile uint32_t *) q.card->hdp.HDP_MEM_FLUSH_CNTL; *f = 1; (void) *f; }   // read back: the copies are in VRAM from here on
        each([&](hsa_kernel_dispatch_packet_t * p, const Kernel & k, uint64_t at) {
            ++n_all; if (q.cpu && q.filled[at % q.slots] == at + 1) { p->kernarg_address = q.gpu + at % q.slots * SLOT; ++n_vram; }
            if (k.stub) { p->kernel_object = k.stub + KD; ++n_stub; }
        });
        if ((int64_t) q.next <= v) q.next = v + 1;
        return;
    }
}
} // namespace
// both parts on unless the environment says otherwise: before the first HIP call of the process
namespace g9 { void launch_vram_default() { want_karg = env("G9_R23_KARG", 1) == 1; want_code = env("G9_R23_CODE", 1) == 1; on = want_karg || want_code; } }
namespace g9 { int launch_vram_on() { return want_karg | want_code << 1; } }   // called at start-up: keeps this file in the link

#define G9_HSA extern "C" __attribute__((visibility("default")))
G9_HSA hsa_status_t hsa_queue_create(hsa_agent_t a, uint32_t size, hsa_queue_type32_t t, void (*cb)(hsa_status_t, hsa_queue_t *, void *), void * d, uint32_t ps, uint32_t gs, hsa_queue_t ** q) {
    static const auto f = real<decltype(&hsa_queue_create)>("hsa_queue_create"); const hsa_status_t r = f(a, size, t, cb, d, ps, gs, q);
    if (on && r == HSA_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> g(mu); Card * cd = card_of(a); if (!cd) return r;
        int at = -1; for (int i = 0; i < 16; ++i) if (!queues[i].q && (!queues[i].cpu || (queues[i].card == cd && queues[i].slots == 2ull * (*q)->size))) { at = i; break; }
        if (at < 0) return r;   // more than 16 queues: the others keep HIP's own path
        Queue & x = queues[at]; if (!x.cpu) x.tried = false; x.card = cd; x.q = *q; x.next = 0; x.last_fence = 0; if (x.filled) { memset(x.filled, 0, x.slots * 8); memset(x.fence, 0, x.slots * 8); } __atomic_store_n(&x.bell, (*q)->doorbell_signal.handle, __ATOMIC_RELAXED); if (at >= n_queues) n_queues = at + 1;
        static const int once = atexit(report); (void) once;
    }
    return r;
}
G9_HSA hsa_status_t hsa_queue_destroy(hsa_queue_t * q) {
    static const auto f = real<decltype(&hsa_queue_destroy)>("hsa_queue_destroy");   // forget it first: a new queue may get the same address
    if (on) { std::lock_guard<std::mutex> g(mu); for (Queue & x : queues) if (x.q == q) { x.q = nullptr; __atomic_store_n(&x.bell, 0, __ATOMIC_RELAXED); } }
    return f(q);
}
G9_HSA hsa_status_t hsa_executable_destroy(hsa_executable_t e) {
    static const auto f = real<decltype(&hsa_executable_destroy)>("hsa_executable_destroy");
    if (on) { std::lock_guard<std::mutex> g(mu); for (auto i = kernels().begin(); i != kernels().end();) if (i->second.owner == e.handle) i = kernels().erase(i); else ++i; }
    return f(e);
}
G9_HSA hsa_status_t hsa_executable_freeze(hsa_executable_t e, const char * o) {
    static const auto f = real<decltype(&hsa_executable_freeze)>("hsa_executable_freeze"); const hsa_status_t r = f(e, o); if (on && r == HSA_STATUS_SUCCESS) loaded(e); return r;
}
G9_HSA void hsa_signal_store_screlease(hsa_signal_t s, hsa_signal_value_t v) { static const auto f = real<decltype(&hsa_signal_store_screlease)>("hsa_signal_store_screlease"); if (on) doorbell(s, v); f(s, v); }
G9_HSA void hsa_signal_store_relaxed(hsa_signal_t s, hsa_signal_value_t v) { static const auto f = real<decltype(&hsa_signal_store_relaxed)>("hsa_signal_store_relaxed"); if (on) doorbell(s, v); f(s, v); }
