// tools/g9-fit-test.cpp: the per-position cache charge the fit plan uses, on the eight-block DSA shape of ticket 3
// and on the raw-key term the live QSA path charges. No GPU and no model needed.
#include "fit.h"
#include <cstdio>
#include <string>

static int ran = 0, bad = 0;

static void check(const char * name, bool ok, const std::string & detail) {
    ++ran;
    if (ok) printf("  ok   %-58s %s\n", name, detail.c_str());
    else { ++bad; printf("  FAIL %-58s %s\n", name, detail.c_str()); }
}

int main() {
    const g9::CacheCharge dsa = g9::cache_charge(8, 512, 128, 1);   // eight blocks: 256 K + 256 V elements, one 128-wide fp8 key
    check("eight DSA blocks charge 4,096 B/token of K/V", dsa.kv == 4096, std::to_string(dsa.kv) + " B");
    check("and 1,024 B/token of shared indexer keys", dsa.indexer == 1024, std::to_string(dsa.indexer) + " B");
    check("the position costs 5,120 B/token in total", dsa.total() == 5120, std::to_string(dsa.total()) + " B");

    const g9::CacheCharge no_indexer = g9::cache_charge(8, 512, 0, 1);
    check("a helper that lost the indexer key would charge differently",
          no_indexer.total() != dsa.total() && no_indexer.total() == 4096, std::to_string(no_indexer.total()) + " B");
    const g9::CacheCharge four_keys = g9::cache_charge(8, 512, 4 * 128, 1);
    check("counting four keys per position instead of one charges more",
          four_keys.total() != dsa.total() && four_keys.indexer == 4096, std::to_string(four_keys.total()) + " B");
    const g9::CacheCharge fp8_vs_bf16 = g9::cache_charge(8, 512, 128, 2);
    check("an fp8 key is half a bf16 row", fp8_vs_bf16.total() == 2 * dsa.total(), std::to_string(fp8_vs_bf16.total()) + " B");

    const g9::CacheCharge qsa = g9::cache_charge(16, 0, 128, 2);   // the raw-key term of fit.cpp's QSA path: n_attn x idx_dim x 2
    check("the same helper gives the live QSA raw-key term", qsa.indexer == 16 * 128 * 2 && qsa.kv == 0, std::to_string(qsa.indexer) + " B");
    const g9::CacheCharge none = g9::cache_charge(0, 512, 128, 1);
    check("a model with no sparse blocks charges nothing", none.total() == 0, "0 B");

    printf("== fit-test: %d/%d checks as expected\n", ran - bad, ran);
    return bad ? 1 : 0;
}
