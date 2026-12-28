// src/core/wait_limit.h on the CPU: the wait loop with a fake counter and clock, the record, the report and the setting.
//   g++ -std=c++17 -Wall -Wextra -Isrc/core tests/wait_limit.cpp -o /tmp/wait_limit && /tmp/wait_limit
#define __device__
#define __forceinline__ inline
#define __HIP_MEMORY_SCOPE_AGENT 0
#define __HIP_MEMORY_SCOPE_SYSTEM 0
#define WAIT_LIMIT_NO_HOST
#include <cstring>
#include <string>
static unsigned long long t_clock, t_step, t_polls, t_finish_at;   // the clock moves t_step a read; the counter is ready at poll t_finish_at
struct { unsigned x; } blockIdx{7}, gridDim{84};
static unsigned long long wall_clock64() { return t_clock += t_step; }
static void __builtin_amdgcn_s_sleep(int) {}
static unsigned atomicCAS(unsigned * p, unsigned a, unsigned b) { const unsigned o = *p; if (o == a) *p = b; return o; }
static void __hip_atomic_store(int * p, int v, int, int) { *p = v; }
static unsigned __hip_atomic_load(unsigned * p, int, int) { return *p; }
static unsigned long long __hip_atomic_load(unsigned long long * p, int, int) { return ++t_polls >= t_finish_at ? *p + 1 : *p; }
#include "wait_limit.h"

static int bad = 0;
#define CHECK(x) do { if (!(x)) { ++bad; printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)

static std::string report(const WaitRec * r, int n) {
    char * b = nullptr; size_t z = 0;
    FILE * f = open_memstream(&b, &z);
    wait_report(r, n, f);
    fclose(f);
    std::string s(b, z);
    free(b);
    return s;
}

int main() {
    WaitRec rec[2] = {};
    unsigned long long cnt = 51;
    const auto run = [&](unsigned long long finish, unsigned long long lim) {
        t_clock = 1000; t_step = 10; t_polls = 0; t_finish_at = finish;
        g9_wait_dev.rec = rec + 1; g9_wait_dev.lim = lim;
        wait_ge(&cnt, 52ull, (int) WAIT_R6);
    };
    run(1, 100); CHECK(t_polls == 1 && !rec[1].stuck);              // ready at once
    run(5000, 100); CHECK(t_polls == 5000 && !rec[1].stuck);        // late, but inside the limit
    run(100000, 0); CHECK(t_polls == 100000 && !rec[1].stuck);      // no limit: waits on
    CHECK(report(rec, 2).empty() && !g9_wait_dev.claim);
    run(~0ull, 100);                                                // never ready
    CHECK(rec[1].stuck == 1 && rec[1].site == WAIT_R6 && rec[1].block == 7 && rec[1].blocks == 84 && rec[1].have == 51 && rec[1].want == 52);
    CHECK(t_polls >= 1024 * 11 && t_polls <= 1024 * 13);            // 100 ticks at 10 a read
    CHECK(!rec[0].stuck && g9_wait_dev.claim == 1);
    rec[1] = {};
    run(~0ull, 100); CHECK(t_polls == 1024 && !rec[1].stuck);       // the next stuck wait gives up at its first clock read
    run(3, 100); CHECK(t_polls == 3);                               // a good one is not cut short
    rec[1] = {1, WAIT_R5, 64, 65, 63, 64};
    const std::string s = report(rec, 2);
    CHECK(s.find("k_q4_router_r5 (G9_R5_ROUTER), card 1, block 64 of 65, counter 63, needed 64") != std::string::npos);
    CHECK(report(nullptr, 2).empty());
    unsetenv("G9_WAIT_LIMIT"); CHECK(wait_limit_s() == 30);
    setenv("G9_WAIT_LIMIT", "0", 1); CHECK(wait_limit_s() == 0);
    setenv("G9_WAIT_LIMIT", "5", 1); CHECK(wait_limit_s() == 5);
    for (const char * v : {"-1", "x", "5s", "99999"}) { setenv("G9_WAIT_LIMIT", v, 1); CHECK(wait_limit_s() == 30); }
    printf(bad ? "%d checks failed\n" : "wait_limit: all checks passed\n", bad);
    return bad != 0;
}
