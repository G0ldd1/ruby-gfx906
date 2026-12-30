// CPU only, no model: the words the prompt GEMM packs Q4_K / Q5_K rows into (src/kernels/q4v.h) are the q8_0 v4 layout that
// k_mmq_sg and k_mmq_pf read, as v4_pack writes it; and G9_MMQ_Q4V's room in a slot covers the padded last group.
#include "../src/core/repack.h"
#include "../src/kernels/q4v.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace g9;
int main() {
    int bad = 0;
    std::mt19937 rng(7);
    for (int64_t K : {128, 6656}) for (int64_t N : {64, 100, 2048, 2049}) {
        const V4Layout L = v4_layout(GGML_TYPE_Q8_0, K, N);
        if (L.row || L.g != 2 || L.W != 17 || L.rem) { printf("  FAIL layout %ld x %ld\n", (long) N, (long) K); ++bad; continue; }
        const size_t rb = (size_t) (K / 32) * 34;
        std::vector<uint8_t> src((size_t) N * rb), want(L.bytes), got(L.bytes, 0);
        for (auto & b : src) b = (uint8_t) rng();
        v4_pack(L, src.data(), want.data());
        const int64_t nsb = K / 64;
        for (int64_t n = 0; n < N; ++n) for (int64_t sb = 0; sb < nsb; ++sb) {
            const uint8_t * b = src.data() + n * rb + sb * 68;
            uint16_t h0, h1; uint32_t v[16], w[17];
            memcpy(&h0, b, 2); memcpy(v, b + 2, 32); memcpy(&h1, b + 34, 2); memcpy(v + 8, b + 36, 32);
            q4v_words(h0, h1, v, w);
            uint8_t * o = got.data() + ((size_t) (n / 64) * nsb + sb) * 4352;   // k_q4v_pack's places
            const int64_t lane = n % 64;
            for (int k = 0; k < 4; ++k) memcpy(o + 1024 * k + lane * 16, w + 4 * k, 16);
            memcpy(o + 4096 + lane * 4, w + 16, 4);
        }
        const bool ok = L.bytes == (size_t) ((N + 63) / 64) * nsb * 4352 && got == want;
        printf("  %s %ld x %ld\n", ok ? "ok  " : "FAIL", (long) N, (long) K);
        bad += !ok;
    }
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}
