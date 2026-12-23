// launch_args: launch arguments in card memory, for HIP on gfx906. Preload it (LD_PRELOAD) or link it into the program.
// STATUS: UNTESTED ON A CARD (23 Dec 2026). CPU tests: build.sh in this folder.
//
// HIP keeps every launch's argument block in host memory on this card, so the first scalar load of a kernel crosses PCIe. An LLM engine
// launches the same kernels with the same arguments token after token. So: blocks seen before are kept in card memory, and just before the
// doorbell a packet whose bytes match a kept block is pointed at the kept block.
//
// Why this is safe without owning the packets:
//  - A kept block is never changed, reused or freed while the program runs. HIP's block and the kept block hold the same bytes, so it does
//    not matter which address the packet processor reads, or when. There is no lifetime to track across wraps, slow kernels or teardown.
//  - Only the 8-byte argument address is changed, by compare-and-swap against the address whose bytes were compared.
//  - A block is used only after its copy has finished AND a later packet with system acquire has emptied the card's L2 of old lines.
//  - Exactly the size the loader reports is read, and only from host memory. Blocks HIP already keeps in card memory are left alone.
//  - Every card has its own store. No large PCIe window, render node, HDP flush or driver call is needed. Any failure leaves HIP as it is.
//
// G9_LAUNCH_ARGS=1 on, 2 on with a count every 65,536 launches and at exit. Off by default.
// The goal and the proof that it pays are aberthondeleo's (G0ldd1/ruby-gfx906 PR 65); this is a separate design and shares no code with it.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {
constexpr size_t STORE = 2u << 20, STAGE = 256u << 10, ALIGN = 256;   // per card: kept blocks; bytes a copy; no two blocks share a cache line
constexpr uint32_t MAX_ARGS = 4096, SEEN = 1u << 14, WAIT_BELLS = 64; // seen-once table; a small batch is sent after this many doorbells
const int mode = [] { const char * v = getenv("G9_LAUNCH_ARGS"); return v ? atoi(v) : 0; }();

template <class F> F real(const char * n) { F f = (F) dlsym(RTLD_NEXT, n); if (!f) { fprintf(stderr, "launch_args: %s not found\n", n); abort(); } return f; }
#define REAL(f) ([] { static const auto p = real<decltype(&::f)>(#f); return p; }())

struct Block { uint64_t hash; uint32_t size; bool ready = false; char * card; Block * follows = nullptr; std::unique_ptr<char[]> bytes; };
struct Card {
    hsa_agent_t agent{}; bool tried = false, on = false, busy = false, full = false;
    char * store = nullptr, * stage = nullptr; size_t used = 0;
    hsa_queue_t * q = nullptr; uint64_t at = 0; hsa_signal_t copied{0}, usable{0};
    std::unordered_multimap<uint64_t, Block *> find; std::vector<Block *> wait, sent; uint32_t bells = 0;
    std::vector<uint64_t> once = std::vector<uint64_t>(SEEN);
};
struct Queue { hsa_queue_t * q; Card * card; uint64_t next = 0; Block * last = nullptr; };
struct Range { uintptr_t lo, hi; bool host; };
struct State {
    std::mutex mx; std::vector<std::unique_ptr<Queue>> queues; std::vector<std::unique_ptr<Card>> cards;
    std::unordered_map<uint64_t, uint32_t> size; std::vector<Range> ranges;   // kernel object -> argument bytes; where argument blocks live
    uint64_t launches = 0, kept = 0, card_already = 0, unknown = 0;
};
State & S() { static State * s = new State; return *s; }   // never destroyed: HIP may launch from late destructors
// Held while our own state is used. HSA calls made from in here may come back through the functions below: those then pass straight on.
thread_local bool inside = false;
struct Lock { std::lock_guard<std::mutex> l; explicit Lock(std::mutex & m) : l(m) { inside = true; } ~Lock() { inside = false; } };

bool fail(Card & c, const char * what) { fprintf(stderr, "launch_args: %s failed, arguments stay in host memory\n", what); c.on = false; return false; }

struct Pools { hsa_amd_memory_pool_t p{0}; uint32_t want; };
hsa_status_t pick(hsa_amd_memory_pool_t p, void * d) {
    hsa_amd_segment_t g; uint32_t f = 0; bool can = false; auto & w = *(Pools *) d;
    if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &g) || g != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &f) || !(f & w.want)) return HSA_STATUS_SUCCESS;
    if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &can) || !can) return HSA_STATUS_SUCCESS;
    w.p = p; return HSA_STATUS_INFO_BREAK;
}
hsa_status_t first_cpu(hsa_agent_t a, void * d) { hsa_device_type_t t; if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) || t != HSA_DEVICE_TYPE_CPU) return HSA_STATUS_SUCCESS; *(hsa_agent_t *) d = a; return HSA_STATUS_INFO_BREAK; }

bool open(Card & c) {
    c.tried = true; char name[64] = {};
    if (hsa_agent_get_info(c.agent, HSA_AGENT_INFO_NAME, name) || strcmp(name, "gfx906")) return false;   // the only card this was written for
    hsa_agent_t cpu{0}; hsa_iterate_agents(first_cpu, &cpu); Pools v{{0}, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED}, h{{0}, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED};
    if (!cpu.handle) return fail(c, "finding the CPU");
    hsa_amd_agent_iterate_memory_pools(c.agent, pick, &v); hsa_amd_agent_iterate_memory_pools(cpu, pick, &h);
    if (!v.p.handle || !h.p.handle) return fail(c, "finding memory");
    if (hsa_amd_memory_pool_allocate(v.p, STORE, 0, (void **) &c.store) || hsa_amd_memory_pool_allocate(h.p, STAGE, 0, (void **) &c.stage) || hsa_amd_agents_allow_access(1, &c.agent, nullptr, c.stage)) return fail(c, "allocating memory");
    if (hsa_signal_create(0, 0, nullptr, &c.copied) || hsa_signal_create(0, 0, nullptr, &c.usable)) return fail(c, "creating a signal");
    if (REAL(hsa_queue_create)(c.agent, 64, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, 0, 0, &c.q)) return fail(c, "creating a queue");
    return c.on = true;
}

// Sends the waiting blocks: one copy, then a barrier packet whose system acquire empties the L2. Both only signal; nothing waits here.
void send(Card & c) {
    hsa_agent_t cpu{0}; hsa_iterate_agents(first_cpu, &cpu); size_t n = 0, k = 0; char * const to = c.store + c.used;
    for (; k < c.wait.size(); ++k) {
        Block * b = c.wait[k]; const size_t s = (b->size + ALIGN - 1) & ~(ALIGN - 1);
        if (c.used + n + s > STORE) { c.full = true; break; }
        if (n + s > STAGE) break;
        memcpy(c.stage + n, b->bytes.get(), b->size); b->card = to + n; n += s; c.sent.push_back(b);
    }
    c.wait.erase(c.wait.begin(), c.wait.begin() + (long) k); if (c.full) c.wait.clear();   // these stay in host memory for good
    c.bells = 0; if (!n) return;
    c.used += n; REAL(hsa_signal_store_relaxed)(c.copied, 1); REAL(hsa_signal_store_relaxed)(c.usable, 1);
    if (hsa_amd_memory_async_copy(to, c.agent, c.stage, cpu, n, 0, nullptr, c.copied)) { c.sent.clear(); fail(c, "a copy"); return; }
    auto * p = (hsa_barrier_and_packet_t *) c.q->base_address + (c.at & (c.q->size - 1));   // one packet in flight at a time: always room
    const uint64_t at = hsa_queue_add_write_index_relaxed(c.q, 1); c.at = at + 1;
    memset((char *) p + 4, 0, 60); p->dep_signal[0] = c.copied; p->completion_signal = c.usable;
    const uint32_t hd = HSA_PACKET_TYPE_BARRIER_AND | 1 << HSA_PACKET_HEADER_BARRIER | HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE | HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
    __atomic_store_n((uint32_t *) p, hd, __ATOMIC_RELEASE);
    REAL(hsa_signal_store_screlease)(c.q->doorbell_signal, (hsa_signal_value_t) at); c.busy = true;
}

uint64_t mix(const char * p, uint32_t n) {
    uint64_t h = n * 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < n; i += 8) { uint64_t w = 0; memcpy(&w, p + i, std::min<uint32_t>(8, n - i)); h = (h ^ w) * 0xD6E8FEB86659FD93ull; h ^= h >> 32; }
    return h ? h : 1;
}
bool in_host(State & s, const void * p, uint32_t n) {
    const uintptr_t a = (uintptr_t) p; for (auto & r : s.ranges) if (a >= r.lo && a + n <= r.hi) return r.host;
    hsa_amd_pointer_info_t i{}; i.size = sizeof i; hsa_device_type_t t = HSA_DEVICE_TYPE_GPU;
    if (hsa_amd_pointer_info(p, &i, nullptr, nullptr, nullptr) || i.type == HSA_EXT_POINTER_TYPE_UNKNOWN || !i.agentBaseAddress) return false;
    const uintptr_t lo = (uintptr_t) i.agentBaseAddress; if (a < lo || a + n > lo + i.sizeInBytes) return false;
    const bool host = i.type == HSA_EXT_POINTER_TYPE_HSA && !hsa_agent_get_info(i.agentOwner, HSA_AGENT_INFO_DEVICE, &t) && t == HSA_DEVICE_TYPE_CPU && i.hostBaseAddress == i.agentBaseAddress;
    s.ranges.push_back({lo, lo + i.sizeInBytes, host}); return host;
}

Block * match(Queue & q, const char * a, uint32_t n) {   // the kept block with these bytes, or null; notes blocks worth keeping
    Card & c = *q.card; Block * g = q.last ? q.last->follows : nullptr;
    if (!g || g->size != n || memcmp(g->bytes.get(), a, n)) {   // not the launch that came next last time
        const uint64_t h = mix(a, n); g = nullptr;
        for (auto r = c.find.equal_range(h); r.first != r.second; ++r.first) if (r.first->second->size == n && !memcmp(r.first->second->bytes.get(), a, n)) { g = r.first->second; break; }
        if (!g) {
            uint64_t & o = c.once[h & (SEEN - 1)];
            if (c.full) return nullptr;
            if (o != h) { o = h; return nullptr; }              // first time: many blocks never come back
            g = new Block{h, n, false, nullptr, nullptr, std::unique_ptr<char[]>(new char[n])}; memcpy(g->bytes.get(), a, n); c.find.emplace(h, g); c.wait.push_back(g);
        }
        if (q.last) q.last->follows = g;
    }
    q.last = g; return g;
}

void print(State & s) {
    size_t n = 0, b = 0; for (auto & c : s.cards) { n += c->find.size(); b += c->used; }
    fprintf(stderr, "launch_args: %lu launches, %lu with arguments in card memory; %zu blocks, %zu KB kept; %lu were in card memory already, %lu unknown\n",
            (unsigned long) s.launches, (unsigned long) s.kept, n, b >> 10, (unsigned long) s.card_already, (unsigned long) s.unknown);
}
void before_doorbell(State & s, Queue & q, uint64_t v) {
    Card & c = *q.card; if (!c.tried) open(c);
    const uint64_t size = q.q->size; uint64_t at = q.next; if ((int64_t) (v - at) < 0) return;
    q.next = v + 1; if (!c.on) return;
    if (v - at >= size) at = v + 1 - size;
    if (c.busy && hsa_signal_load_scacquire(c.usable) < 1) { for (Block * b : c.sent) b->ready = true; c.sent.clear(); c.busy = false; }
    at = std::max(at, hsa_queue_load_read_index_scacquire(q.q));
    for (; at <= v; ++at) {
        auto * p = (hsa_kernel_dispatch_packet_t *) q.q->base_address + (at & (size - 1));
        if ((__atomic_load_n((uint32_t *) p, __ATOMIC_ACQUIRE) & 255) != HSA_PACKET_TYPE_KERNEL_DISPATCH) continue;   // a barrier, or another thread's unfinished packet
        ++s.launches; void * a = __atomic_load_n(&p->kernarg_address, __ATOMIC_RELAXED);
        const auto k = s.size.find(__atomic_load_n(&p->kernel_object, __ATOMIC_RELAXED));
        if (k == s.size.end() || !a || !k->second || k->second > MAX_ARGS) { ++s.unknown; continue; }
        if (!in_host(s, a, k->second)) { ++s.card_already; continue; }
        const Block * b = match(q, (const char *) a, k->second);
        if (b && b->ready && __atomic_compare_exchange_n(&p->kernarg_address, &a, (void *) b->card, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) ++s.kept;
    }
    if (!c.busy && !c.wait.empty() && (++c.bells >= WAIT_BELLS || c.wait.size() >= 256)) send(c);
    static uint64_t next = 1 << 16; if (mode > 1 && s.launches >= next) { next = s.launches + (1 << 16); print(s); }   // g9-server never reaches atexit
}
void ring(hsa_signal_t s, hsa_signal_value_t v) {
    State & t = S(); Lock l(t.mx);
    for (auto & q : t.queues) if (q->q->doorbell_signal.handle == s.handle) { before_doorbell(t, *q, (uint64_t) v); return; }
}
void report() { State & s = S(); Lock l(s.mx); print(s); }
const int started = mode > 0 ? (fprintf(stderr, "launch_args: on (UNTESTED ON A CARD)\n"), mode > 1 ? atexit(report) : 0) : 0;
} // namespace

#define API extern "C" __attribute__((visibility("default")))
API hsa_status_t hsa_queue_create(hsa_agent_t a, uint32_t n, hsa_queue_type32_t t, void (*cb)(hsa_status_t, hsa_queue_t *, void *), void * d, uint32_t ps, uint32_t gs, hsa_queue_t ** q) {
    const hsa_status_t r = REAL(hsa_queue_create)(a, n, t, cb, d, ps, gs, q); if (mode <= 0 || inside || r != HSA_STATUS_SUCCESS) return r;
    State & s = S(); Lock l(s.mx); Card * c = nullptr; for (auto & x : s.cards) if (x->agent.handle == a.handle) c = x.get();
    if (!c) { s.cards.push_back(std::make_unique<Card>()); c = s.cards.back().get(); c->agent = a; }
    s.queues.push_back(std::make_unique<Queue>(Queue{*q, c})); return r;
}
API hsa_status_t hsa_queue_destroy(hsa_queue_t * q) {   // forgotten first: a new queue may get the same address
    if (mode > 0 && !inside) { State & s = S(); Lock l(s.mx); for (auto i = s.queues.begin(); i != s.queues.end(); ++i) if ((*i)->q == q) { s.queues.erase(i); break; } }
    return REAL(hsa_queue_destroy)(q);
}
API hsa_status_t hsa_executable_symbol_get_info(hsa_executable_symbol_t y, hsa_executable_symbol_info_t i, void * v) {   // a kernel is looked up here before its first launch
    const hsa_status_t r = REAL(hsa_executable_symbol_get_info)(y, i, v); uint32_t n = 0;
    if (mode > 0 && !inside && r == HSA_STATUS_SUCCESS && i == HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT) {
        const bool ok = REAL(hsa_executable_symbol_get_info)(y, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &n) == HSA_STATUS_SUCCESS;
        uint64_t kd; memcpy(&kd, v, 8); State & s = S(); Lock l(s.mx); s.size[kd] = ok ? n : 0;
    }
    return r;
}
API hsa_status_t hsa_amd_memory_pool_free(void * p) { if (mode > 0 && !inside) { State & s = S(); Lock l(s.mx); s.ranges.clear(); } return REAL(hsa_amd_memory_pool_free)(p); }
API hsa_status_t hsa_shut_down() {
    if (mode > 0 && !inside) { State & s = S(); Lock l(s.mx); for (auto & c : s.cards) if (c->on) { c->on = false; REAL(hsa_queue_destroy)(c->q); } }   // from here on plain HIP; kept blocks stay
    return REAL(hsa_shut_down)();
}
API void hsa_signal_store_screlease(hsa_signal_t s, hsa_signal_value_t v) { if (mode > 0 && !inside) ring(s, v); REAL(hsa_signal_store_screlease)(s, v); }
API void hsa_signal_store_relaxed(hsa_signal_t s, hsa_signal_value_t v) { if (mode > 0 && !inside) ring(s, v); REAL(hsa_signal_store_relaxed)(s, v); }
