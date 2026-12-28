// Launches from several threads on several queues and two cards, the way HIP makes them, with launch_args in between.
#include "fake.h"
#include <hsa/hsa_ext_amd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <unistd.h>
#include <sys/mman.h>
using namespace fake;
static const uint32_t SIZES[] = {8, 40, 72, 100, 136, 264, 520, 1304};
static uint64_t kd(int k) { uint64_t v; hsa_executable_symbol_t y{(uint64_t) (k + 1) << 32 | SIZES[k]}; hsa_executable_symbol_get_info(y, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &v); return v; }
struct Shared { hsa_queue_t * q; std::mutex mx; };
// one stream: `steps` steps of 60 launches; launch j repeats its bytes every step unless j % 7 == 3 (its position changes) or a new shape begins
static void stream(Shared & s, int id, int steps, bool shared_ring) {
    std::mt19937 r((unsigned) id); constexpr size_t RING = 1 << 17; const size_t pg = (size_t) getpagesize();
    char * ring = (char *) map(RING + pg, 1, PROT_READ | PROT_WRITE); mprotect(ring + RING, pg, PROT_NONE);          // a read past the last block faults
    char * vram = (char *) map(1 << 16, 2, PROT_NONE);                                                              // arguments HIP keeps on the card: never to be read
    struct Used { uint64_t at; size_t lo, hi; }; std::vector<Used> used; size_t pos = 0; int64_t owed = -1;
    const auto bell = [&] { if (owed >= 0) hsa_signal_store_screlease(s.q->doorbell_signal, owed); owed = -1; };
    for (int st = 0; st < steps; ++st) for (int j = 0; j < 60; ++j) {
        const int k = (j * 5 + id) % 8, shape = st / 150 % 3; const uint32_t n = SIZES[k]; Want * w = new Want{std::vector<char>(n), nullptr, j == 59 && st % 10 == 0};
        std::mt19937 c((unsigned) (id * 1000003 + shape * 1009 + j)); for (char & x : w->bytes) x = (char) c(); if (j % 7 == 3) memcpy(w->bytes.data(), &st, 4);
        size_t end = pos + ((n + 15) & ~15u); if (end > RING) { pos = 0; end = (n + 15) & ~15u; }
        size_t lo = pos; if (end + 1400 > RING && n % 16 == 0) lo = pos = RING - n;                                  // some blocks end exactly at the guard page
        if (n == 1304 || n == 520 || n == 264 || n == 136 || n == 72 || n == 40 || n == 8) if (end + 1400 > RING) lo = (RING - n) & ~(size_t) 7;
        const size_t hi = lo + n; pos = std::max(end, (hi + 15) & ~(size_t) 15); if (pos >= RING) pos = 0;
        for (size_t u = 0; u < used.size();) {                                                                        // HIP reuses a block once its launch is done, and only then
            if (used[u].lo < hi + 16 && lo < used[u].hi + 16) { if (finished(s.q) <= used[u].at) bell(); while (finished(s.q) <= used[u].at) std::this_thread::yield(); memset(ring + used[u].lo, 0xDD, used[u].hi - used[u].lo); }
            if (finished(s.q) > used[u].at) { used[u] = used.back(); used.pop_back(); } else ++u;
        }
        memcpy(ring + lo, w->bytes.data(), n); char * a = w->untouched ? vram + 64 * j : ring + lo; w->at = a;
        std::unique_lock<std::mutex> l(s.mx, std::defer_lock); if (!shared_ring) l.lock();
        const uint64_t at = hsa_queue_add_write_index_relaxed(s.q, 1); if (at - hsa_queue_load_read_index_scacquire(s.q) >= s.q->size) bell();
        while (at - hsa_queue_load_read_index_scacquire(s.q) >= s.q->size) std::this_thread::yield();
        auto * p = (hsa_kernel_dispatch_packet_t *) s.q->base_address + (at & (s.q->size - 1));
        __atomic_store_n(&p->kernel_object, kd(k), __ATOMIC_RELAXED); __atomic_store_n(&p->kernarg_address, (void *) a, __ATOMIC_RELAXED); p->reserved2 = (uint64_t) w; p->completion_signal.handle = 0;
        __atomic_store_n((uint32_t *) p, (uint32_t) (HSA_PACKET_TYPE_KERNEL_DISPATCH | 1 << HSA_PACKET_HEADER_BARRIER), __ATOMIC_RELEASE);
        owed = (int64_t) at; if (r() % 4 || shared_ring || j == 59) bell();   // sometimes one doorbell for several launches
        used.push_back({at, lo, hi});
    }
    for (auto & u : used) while (finished(s.q) <= u.at) std::this_thread::yield();
    memset(ring, 0xDD, RING);
}
int main(int argc, char ** argv) {
    const int steps = argc > 1 ? atoi(argv[1]) : 600; const double want = argc > 2 ? atof(argv[2]) : 0.6; for (int k = 0; k < 8; ++k) kd(k);
    for (int e = 0; e < 2; ++e) {
        eager = e == 1; const uint64_t r0 = ran, c0 = on_card, b0 = bad;
        for (int round = 0; round < 3; ++round) {                                    // queues come and go, at addresses used before
            Shared q[4]; for (int i = 0; i < 4; ++i) hsa_queue_create({(uint64_t) (2 + i % 2)}, i == 1 ? 64 : 256, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &q[i].q);
            std::vector<std::thread> t; for (int i = 0; i < 6; ++i) t.emplace_back([&, i] { stream(q[std::min(i, 3)], i, steps, i >= 3); });   // the last three share one queue
            for (auto & x : t) x.join();
            for (auto & x : q) hsa_queue_destroy(x.q);
        }
        const double part = (double) (on_card - c0) / (double) (ran - r0);
        printf("%s: %lu launches, %.0f %% read their arguments from the card, %lu wrong\n", e ? "packets read before the doorbell" : "packets read after the doorbell", (unsigned long) (ran - r0), 100 * part, (unsigned long) (bad - b0)); fflush(stdout);
        if (bad != b0 || part < want * (e ? 0.3 : 1) || (want == 0 && !getenv("G9_LAUNCH_ARGS"))) { printf("FAIL\n"); _exit(1); }
    }
    printf("PASS\n"); fflush(stdout); hsa_shut_down(); return 0;
}
