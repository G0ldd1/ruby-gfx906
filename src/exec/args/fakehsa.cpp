// A stand-in for ROCr with real threads: each queue has a packet processor that reads a packet early or late and its arguments later still.
// Checks every launch: the bytes at its argument address must be the ones the program wrote. FAKE_EAGER=1: packets are read as soon as
// their header is valid, before the doorbell, which HSA allows. Copies land after a delay and stay invisible to the card until a packet with
// system acquire runs there, like lines in an L2 that the copy engine doesn't update.
#include "fake.h"
#include <hsa/hsa_ext_amd.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
#include <sys/mman.h>
namespace fake {
std::atomic<uint64_t> bad{0}, ran{0}, on_card{0}; std::atomic<bool> eager{false};
struct Mem { size_t n; int owner; }; std::map<uintptr_t, Mem> mem; std::mutex mm;                // owner 1 = CPU, 2.. = cards
struct Sig { std::atomic<int64_t> v; struct Q * q = nullptr; };
struct Copy { char * to; std::vector<char> bytes; Sig * done; }; std::mutex cm[4]; std::vector<Copy> hidden[4];
struct Q { hsa_queue_t h{}; int card; std::atomic<uint64_t> wr{0}, rd{0}, fin{0}; std::atomic<int64_t> bell{-1}; std::atomic<bool> stop{false}; std::thread t; };
void * map(size_t n, int owner, int prot) { void * p = mmap(nullptr, n, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); std::lock_guard<std::mutex> l(mm); mem[(uintptr_t) p] = {n, owner}; return p; }
bool find(uintptr_t a, uintptr_t & lo, Mem & m) { std::lock_guard<std::mutex> l(mm); auto i = mem.upper_bound(a); if (i == mem.begin()) return false; --i; lo = i->first; m = i->second; return a < lo + m.n; }
uint64_t finished(hsa_queue_t * h) { return ((Q *) h)->fin.load(std::memory_order_acquire); }
static void nap(unsigned & r, int us) { r = r * 1103515245 + 12345; if ((r >> 16) % 16 == 0) std::this_thread::sleep_for(std::chrono::microseconds((r >> 20) % (unsigned) us)); }
static void cp(Q * q) {
    unsigned r = (unsigned) (uintptr_t) q; struct Late { const char * a; Want * w; }; std::vector<Late> flight;
    const auto drain = [&] {
        for (auto & l : flight) {
            uintptr_t lo; Mem m{}; if (!find((uintptr_t) l.a, lo, m)) ++bad;
            else if (l.w->untouched) { if (l.a != l.w->at) ++bad; }
            else { if (m.owner > 1) { ++on_card; if (m.owner != q->card) ++bad; } if (memcmp(l.a, l.w->bytes.data(), l.w->bytes.size())) ++bad; }
            delete l.w; ++ran;
        }
        q->fin.fetch_add(flight.size(), std::memory_order_release); flight.clear();
    };
    for (;;) {
        const uint64_t at = q->rd.load(); auto * p = (hsa_kernel_dispatch_packet_t *) q->h.base_address + (at & (q->h.size - 1));
        const uint32_t hd = __atomic_load_n((uint32_t *) p, __ATOMIC_ACQUIRE);
        if ((hd & 255) == HSA_PACKET_TYPE_INVALID || (!(eager && at < q->wr.load()) && (int64_t) at > q->bell.load(std::memory_order_acquire))) { drain(); if (q->stop) return; std::this_thread::yield(); continue; }
        nap(r, 50);
        if ((hd & 255) == HSA_PACKET_TYPE_KERNEL_DISPATCH) flight.push_back({(const char *) __atomic_load_n(&p->kernarg_address, __ATOMIC_ACQUIRE), (Want *) p->reserved2});
        else {
            const auto b = *(hsa_barrier_and_packet_t *) p; drain();
            if (b.dep_signal[0].handle) while (((Sig *) b.dep_signal[0].handle)->v.load(std::memory_order_acquire) > 0) std::this_thread::yield();
            nap(r, 400);
            if ((hd >> HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE & 3) == HSA_FENCE_SCOPE_SYSTEM) { std::lock_guard<std::mutex> l(cm[q->card]); for (auto & c : hidden[q->card]) memcpy(c.to, c.bytes.data(), c.bytes.size()); hidden[q->card].clear(); }
            q->fin.fetch_add(1, std::memory_order_release); if (b.completion_signal.handle) ((Sig *) b.completion_signal.handle)->v.fetch_sub(1, std::memory_order_release);
        }
        __atomic_store_n((uint32_t *) p, HSA_PACKET_TYPE_INVALID, __ATOMIC_RELEASE); q->rd.store(at + 1, std::memory_order_release);
        if (flight.size() >= 24) { nap(r, 300); drain(); }
    }
}
} // namespace fake
using namespace fake;
#define OK HSA_STATUS_SUCCESS
extern "C" {
hsa_status_t hsa_shut_down() { return OK; }
hsa_status_t hsa_iterate_agents(hsa_status_t (*f)(hsa_agent_t, void *), void * d) { for (uint64_t i = 1; i <= 3; ++i) if (auto s = f({i}, d)) return s; return OK; }
hsa_status_t hsa_agent_get_info(hsa_agent_t a, hsa_agent_info_t i, void * v) { if (i == HSA_AGENT_INFO_DEVICE) *(hsa_device_type_t *) v = a.handle == 1 ? HSA_DEVICE_TYPE_CPU : HSA_DEVICE_TYPE_GPU; else if (i == HSA_AGENT_INFO_NAME) strcpy((char *) v, a.handle == 1 ? "cpu" : "gfx906"); else return HSA_STATUS_ERROR; return OK; }
hsa_status_t hsa_amd_agent_iterate_memory_pools(hsa_agent_t a, hsa_status_t (*f)(hsa_amd_memory_pool_t, void *), void * d) { return f({a.handle}, d); }
hsa_status_t hsa_amd_memory_pool_get_info(hsa_amd_memory_pool_t p, hsa_amd_memory_pool_info_t i, void * v) {
    if (i == HSA_AMD_MEMORY_POOL_INFO_SEGMENT) *(hsa_amd_segment_t *) v = HSA_AMD_SEGMENT_GLOBAL; else if (i == HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED) *(bool *) v = true;
    else if (i == HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS) *(uint32_t *) v = p.handle == 1 ? HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED : HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED; else return HSA_STATUS_ERROR;
    return OK; }
hsa_status_t hsa_amd_memory_pool_allocate(hsa_amd_memory_pool_t p, size_t n, uint32_t, void ** o) { if (p.handle > 1 && getenv("FAKE_NO_MEMORY")) return HSA_STATUS_ERROR_OUT_OF_RESOURCES; *o = map(n, (int) p.handle, PROT_READ | PROT_WRITE); if (p.handle > 1) memset(*o, 0xCC, n); return OK; }
hsa_status_t hsa_amd_memory_pool_free(void * p) { std::lock_guard<std::mutex> l(mm); auto i = mem.find((uintptr_t) p); munmap(p, i->second.n); mem.erase(i); return OK; }
hsa_status_t hsa_amd_agents_allow_access(uint32_t, const hsa_agent_t *, const uint32_t *, const void *) { return OK; }
hsa_status_t hsa_amd_pointer_info(const void * p, hsa_amd_pointer_info_t * i, void * (*)(size_t), uint32_t *, hsa_agent_t **) { uintptr_t lo; Mem m; if (!find((uintptr_t) p, lo, m)) { i->type = HSA_EXT_POINTER_TYPE_UNKNOWN; return OK; } i->type = HSA_EXT_POINTER_TYPE_HSA; i->agentBaseAddress = i->hostBaseAddress = (void *) lo; i->sizeInBytes = m.n; i->agentOwner = {(uint64_t) m.owner}; return OK; }
hsa_status_t hsa_signal_create(hsa_signal_value_t v, uint32_t, const hsa_agent_t *, hsa_signal_t * s) { Sig * x = new Sig; x->v = v; s->handle = (uint64_t) x; return OK; }
hsa_signal_value_t hsa_signal_load_scacquire(hsa_signal_t s) { return ((Sig *) s.handle)->v.load(std::memory_order_acquire); }
void hsa_signal_store_screlease(hsa_signal_t s, hsa_signal_value_t v) { Sig * x = (Sig *) s.handle; if (!x->q) { x->v.store(v, std::memory_order_release); return; } int64_t o = x->q->bell.load(); while (o < v && !x->q->bell.compare_exchange_weak(o, v, std::memory_order_release)) {} }
void hsa_signal_store_relaxed(hsa_signal_t s, hsa_signal_value_t v) { hsa_signal_store_screlease(s, v); }
hsa_status_t hsa_amd_memory_async_copy(void * d, hsa_agent_t a, const void * s, hsa_agent_t, size_t n, uint32_t, const hsa_signal_t *, hsa_signal_t done) {
    std::thread([=] { std::this_thread::sleep_for(std::chrono::microseconds(300)); Copy c{(char *) d, std::vector<char>((const char *) s, (const char *) s + n), nullptr}; { std::lock_guard<std::mutex> l(cm[a.handle]); hidden[a.handle].push_back(std::move(c)); } ((Sig *) done.handle)->v.fetch_sub(1, std::memory_order_release); }).detach(); return OK; }
hsa_status_t hsa_queue_create(hsa_agent_t a, uint32_t n, hsa_queue_type32_t, void (*)(hsa_status_t, hsa_queue_t *, void *), void *, uint32_t, uint32_t, hsa_queue_t ** o) {
    Q * q = new Q; q->card = (int) a.handle; q->h.size = n; q->h.base_address = aligned_alloc(4096, std::max<size_t>(4096, n * 64)); for (uint32_t i = 0; i < n; ++i) { memset((char *) q->h.base_address + i * 64, 0, 64); *(uint32_t *) ((char *) q->h.base_address + i * 64) = HSA_PACKET_TYPE_INVALID; }
    Sig * b = new Sig; b->q = q; b->v = 0; q->h.doorbell_signal.handle = (uint64_t) b; q->t = std::thread(cp, q); *o = &q->h; return OK; }
hsa_status_t hsa_queue_destroy(hsa_queue_t * h) { Q * q = (Q *) h; q->stop = true; q->t.join(); free(h->base_address); delete (Sig *) h->doorbell_signal.handle; delete q; return OK; }
uint64_t hsa_queue_add_write_index_relaxed(const hsa_queue_t * h, uint64_t n) { return ((Q *) h)->wr.fetch_add(n); }
uint64_t hsa_queue_load_read_index_scacquire(const hsa_queue_t * h) { return ((Q *) h)->rd.load(std::memory_order_acquire); }
hsa_status_t hsa_executable_symbol_get_info(hsa_executable_symbol_t y, hsa_executable_symbol_info_t i, void * v) { if (i == HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT) *(uint64_t *) v = y.handle; else if (i == HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE) *(uint32_t *) v = (uint32_t) (y.handle & 0xffff); else return HSA_STATUS_ERROR; return OK; }
}
