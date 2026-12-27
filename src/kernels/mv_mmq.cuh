// The MoE prefill MMQ kernels (mv_mmq.inc, mmq_kq.inc) and their launches, for the mv/mv_mmq_*.hip units.
#pragma once
#include "mv_fast.cuh"   // mv_mmq.inc uses mv_fast.inc's helpers
#include "mv_share.h"   // launch_mmqk tries mv_mmqk_share first (G9_MMQK_SHARE)

namespace g9 {

#include "mv_mmq.inc"
#include "mmq_kq.inc"

template <ggml_type T, bool R11 = false>
static void launch_mmqk(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    static const int kq_env = getenv("G9_MMQ_KQ") ? atoi(getenv("G9_MMQ_KQ")) : 0;
    const int tk = tune_get(TUNE_MMQ_K, L.type, L.N, L.K);
    if constexpr (!R11 && (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K || T == GGML_TYPE_Q6_K))
    if ((tk >= 0 ? tk : kq_env) == 1 && L.rem == 0) {   // k_mmq_kq: 128-row tiles, 256 threads (no partial superblock)
        for (int i0 = 0; i0 < n; i0 += 65535) {
            const dim3 grid((unsigned) (L.n_rg + 1) / 2, (unsigned) std::min(65535, n - i0)), blk(64, KQ_NW);
#define G9_KA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.n_rg, (int) L.nsb_full, L.rg_bytes
            if (nc == 8) k_mmq_kq<T, 8><<<grid, blk, 0, s>>>(G9_KA);
            else if (nc == 16) k_mmq_kq<T, 16><<<grid, blk, 0, s>>>(G9_KA);
            else if (nc == 64) k_mmq_kq<T, 64><<<grid, blk, 0, s>>>(G9_KA);
            else k_mmq_kq<T, 32><<<grid, blk, 0, s>>>(G9_KA);
#undef G9_KA
        }
        return;
    }
    if (mv_mmqk_share(L, W.d, nc, (const int *) it, n, y, ys, out, os, s)) return;   // G9_MMQK_SHARE
    const int waves = mmqk_iq3<T> ? waves_for(L) : 1;
    const size_t red = mmqk_iq3<T> ? 8 * waves * 64 * sizeof(float) : 0;
    for (int i0 = 0; i0 < n; i0 += 65535) {   // grid y <= 65535
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
#define G9_MA_BASE W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes
#define G9_MA G9_MA_BASE, L.rem
        // G9_MMQK_TB (K-quants + IQ4_XS, NC 8 / 16, plus streamed IQ4_XS NC 32): the activation words of TB tokens loaded behind one wait (default 4; 1: one
        // a token). Qwen4 35B pp ABBA vs 1: 512 +4.4 %, 1024 +3.5 %, 4K +2.8 %, 16K +1.2 %, 32K +1.6 %; bit-identical
        static const int tb = getenv("G9_MMQK_TB") ? atoi(getenv("G9_MMQK_TB")) : 4;
        static const bool iq4_str = getenv("G9_IQ4_STREAM") && !strcmp(getenv("G9_IQ4_STREAM"), "1");
        if constexpr (T == GGML_TYPE_IQ4_XS && !R11) {
            if (iq4_str && !L.rem && (nc == 16 || nc == 32) && (tb == 2 || tb == 4)) {
                if (tb == 4 && nc == 16)      k_mmqk_iq4xs<16, 4><<<grid, 64, 0, s>>>(G9_MA_BASE);
                else if (tb == 2 && nc == 16) k_mmqk_iq4xs<16, 2><<<grid, 64, 0, s>>>(G9_MA_BASE);
                else                          k_mmqk_iq4xs<32, 2><<<grid, 64, 0, s>>>(G9_MA_BASE);
                continue;
            }
        }
        if constexpr (T == GGML_TYPE_Q2_K || T == GGML_TYPE_Q3_K) {
            if (tb == 4 && nc == 16)      k_mmqk_items<T, 16, 4, false><<<grid, 64, 0, s>>>(G9_MA);
            else if (nc == 32)            k_mmqk_items<T, 32, 1, false><<<grid, 64, 0, s>>>(G9_MA);
            else                          k_mmqk_items<T, 16, 1, false><<<grid, 64, 0, s>>>(G9_MA);
            continue;
        }
        constexpr bool kq3 = T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K || T == GGML_TYPE_Q6_K;
        const bool kq_tb = kq3 || (iq4_str && T == GGML_TYPE_IQ4_XS);
        if (kq3 && tb == 2 && nc == 8) k_mmqk_items<T, 8, kq3 ? 2 : 1, R11><<<grid, 64 * waves, red, s>>>(G9_MA);
        else if (kq3 && tb == 4 && nc == 8) k_mmqk_items<T, 8, kq3 ? 4 : 1, R11><<<grid, 64 * waves, red, s>>>(G9_MA);
        else if (kq3 && tb == 2 && nc == 16) k_mmqk_items<T, 16, kq3 ? 2 : 1, R11><<<grid, 64 * waves, red, s>>>(G9_MA);
        else if (kq_tb && tb == 4 && nc == 16) k_mmqk_items<T, 16, (kq3 || T == GGML_TYPE_IQ4_XS) ? 4 : 1, R11><<<grid, 64 * waves, red, s>>>(G9_MA);
        else if (nc == 8) k_mmqk_items<T, 8, 1, R11><<<grid, 64 * waves, red, s>>>(G9_MA);
        else if (nc == 16) k_mmqk_items<T, 16, 1, R11><<<grid, 64 * waves, red, s>>>(G9_MA);
        else if (nc == 64) k_mmqk_items<T, 64, 1, R11><<<grid, 64 * waves, red, s>>>(G9_MA);
        else k_mmqk_items<T, 32, 1, R11><<<grid, 64 * waves, red, s>>>(G9_MA);
#undef G9_MA_BASE
#undef G9_MA
    }
}

template <ggml_type T>
static void launch_mmq(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    for (int i0 = 0; i0 < n; i0 += 65535) {   // grid y <= 65535
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
#define G9_MA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes
        if (nc == 8) k_mmq_items<T, 8><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 16) k_mmq_items<T, 16><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 64) k_mmq_items<T, 64><<<grid, 64, 0, s>>>(G9_MA);
        else k_mmq_items<T, 32><<<grid, 64, 0, s>>>(G9_MA);
#undef G9_MA_BASE
#undef G9_MA
    }
}

// ---- shims (mv_common.cuh)
template <ggml_type T> void mvk_mmq G9_MVK_MMQ { launch_mmq<T>(W, nc, it, n, y, ys, out, os, s); }
template <ggml_type T, bool R11> void mvk_mmqk G9_MVK_MMQ { launch_mmqk<T, R11>(W, nc, it, n, y, ys, out, os, s); }

#define G9_INST_MMQ(T) template void mvk_mmq<T> G9_MVK_MMQ;
#define G9_INST_MMQK(T, R11) template void mvk_mmqk<T, R11> G9_MVK_MMQ;

} // namespace g9
