// g9-read-order-test: core/read_order.h (CPU). A 50K prompt beside three clients that send another prompt as soon as the last
// one was read: how many tokens are read before the long one is done, with and without the bound
#include "read_order.h"
#include <cstdio>
#include <random>
#include <vector>

struct Sim {
    static constexpr size_t CHUNK = 1024;
    std::vector<size_t> wait, over;   // a slot's waiting prompt (0: none), tokens read ahead of its prompt
    std::mt19937 rng;
    size_t lo, hi, total = 0; bool bound;
    Sim(unsigned seed, size_t lo_, size_t hi_, bool b) : wait(4), over(4), rng(seed), lo(lo_), hi(hi_), bound(b) { for (int s = 1; s < 4; ++s) refill(s); }
    void refill(int s) { wait[s] = lo + rng() % (hi - lo + 1); }
    int next(size_t limit) { int b = -1; for (int s = 0; s < 4; ++s) if (wait[s] && wait[s] < limit && (b < 0 || wait[s] < wait[b])) b = s; return b; }
    bool read(int s, size_t need) {   // the server's read_prompt and breathe; false: given up
        wait[s] = 0; over[s] = 0;
        for (size_t left = need; left;) {
            const size_t n = std::min(left, CHUNK);
            left -= n; total += n;
            if (total > 20000000) return false;
            if (!left) break;
            const int p = next(bound ? g9::read_first_under(left, need, over[s], CHUNK) : left);
            if (p < 0) continue;
            const size_t w = wait[p];
            if (!read(p, w)) return false;
            over[s] += w + over[p];
        }
        if (s) refill(s);   // its client's next prompt
        return true;
    }
};

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char * what) { if (!ok) { ++bad; printf("FAIL %s\n", what); } };
    using g9::read_first_under;
    check(read_first_under(50000, 50000, 0, 1024) == 50000, "a new read lets a shorter prompt go first");
    check(read_first_under(40000, 50000, 18191, 1024) == 40000, "still under the bound");
    check(read_first_under(40000, 50000, 18192, 1024) == 1025, "at the bound only a prompt of one chunk");
    check(read_first_under(500, 50000, 900000, 1024) == 500, "never one that is longer than what is left");
    check(read_first_under(60000, 50000, 0, 1024) == 60000, "an estimate that was too small");
    const size_t N = 50000;
    for (auto [lo, hi] : {std::pair<size_t, size_t>{200, 1024}, {1500, 4000}, {8000, 30000}}) {
        size_t most = 0; int starved = 0;
        for (unsigned seed = 0; seed < 200; ++seed) {
            Sim a(seed, lo, hi, true), b(seed, lo, hi, false);
            check(a.read(0, N), "the long prompt is never read");
            most = std::max(most, a.total); starved += !b.read(0, N) || b.total > 4 * N;
        }
        printf("prompts of %zu to %zu tokens: a %zu token prompt is done after at most %zu tokens; without the bound over %zu in %d of 200 runs\n", lo, hi, N, most, 4 * N, starved);
        check(most <= 3 * N + g9::READ_AHEAD, "a long prompt waits too long");
    }
    printf("%s\n", bad ? "FAIL" : "ok read order");
    return bad ? 1 : 0;
}
