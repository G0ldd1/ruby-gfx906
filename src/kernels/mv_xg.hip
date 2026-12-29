// Flash-Next's routed experts grouped by expert at an MTP verify (G9_FN_XG): the kernels are in mv_xg.inc. Their own file, so a
// change here leaves mv.hip's object (17 min to compile) alone. Compiled with -ffp-contract=off like mv.hip.
#include "common.cuh"
#include "vecdotq.cuh"
#include "mv.h"
#include "mv_xg.h"
#include "device.h"

namespace g9 {

#include "mv_xg.inc"

static bool xg_on() {
    static const bool on = !getenv("G9_FN_XG") || atoi(getenv("G9_FN_XG")) != 0;
    return on;
}

bool xg_gu_ok(const DevMat & G, const DevMat & U, int nt, int K) {
    const V4Layout & L = G.L, & M = U.L;
    if (!xg_on() || nt < 2 || nt > 5 || nt * K > 64 || !G.quant() || L.row || M.row || L.rem || L.N % 32 || L.nsb_full != XG_NSB || mv_ids_waves(L) != 3 || L.type != M.type || L.N != M.N || L.K != M.K
        || L.mat_bytes != M.mat_bytes || L.rg_bytes != M.rg_bytes) return false;
    switch (L.type) {
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: return true;
        default: return false;
    }
}

template <ggml_type T>
static void gu_launch(const V4Layout & L, const XgGu & a, int nt, hipStream_t s) {
    const dim3 grid((unsigned) (L.N / 32), 1, (unsigned) a.nz);
    if (nt <= 4) k_xg_gu<T, 4><<<grid, 64 * XG_NSB, 0, s>>>(a);
    else k_xg_gu<T, 5><<<grid, 64 * XG_NSB, 0, s>>>(a);
}

void xg_gu(const DevMat & G, const DevMat & U, const int * idg, const int * idu, int nt, int K, const void * y, int64_t yz, void * hq, int64_t hz, hipStream_t s) {
    const V4Layout & L = G.L;
    const XgGu a{G.d, U.d, idg, idu, L.mat_bytes, L.rg_bytes, (const block_q8_1 *) y, (block_q8_1 *) hq, yz, hz, nt * K, 65536 / K + 1};
    switch (L.type) {
        case GGML_TYPE_IQ2_XXS: gu_launch<GGML_TYPE_IQ2_XXS>(L, a, nt, s); break;
        case GGML_TYPE_IQ2_XS: gu_launch<GGML_TYPE_IQ2_XS>(L, a, nt, s); break;
        case GGML_TYPE_IQ2_S: gu_launch<GGML_TYPE_IQ2_S>(L, a, nt, s); break;
        case GGML_TYPE_IQ3_XXS: gu_launch<GGML_TYPE_IQ3_XXS>(L, a, nt, s); break;
        case GGML_TYPE_IQ3_S: gu_launch<GGML_TYPE_IQ3_S>(L, a, nt, s); break;
        default: break;
    }
}

template <ggml_type T> static bool dn_fits(const V4Layout & L) { return L.nsb_full == XgD<T>::NS && mv_ids_waves(L) == XgD<T>::S; }

bool xg_dn_ok(const DevMat & W, int nt, int K) {
    const V4Layout & L = W.L;
    if (!xg_on() || nt < 2 || nt > 5 || K != XG_K || L.row || L.rem || L.N % 64) return false;
    return L.type == GGML_TYPE_IQ4_NL ? dn_fits<GGML_TYPE_IQ4_NL>(L) : L.type == GGML_TYPE_Q2_0 && dn_fits<GGML_TYPE_Q2_0>(L);
}

template <ggml_type T>
static void dn_launch(const V4Layout & L, const XgDn & a, hipStream_t s) {
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) a.nz);
    if (a.nt <= 4) k_xg_dn<T, 4><<<grid, 64 * XgD<T>::P, 0, s>>>(a);
    else k_xg_dn<T, 5><<<grid, 64 * XgD<T>::P, 0, s>>>(a);
}

void xg_dn(const DevMat & W, const int * ids, int nt, int K, const void * y, int64_t yz, float * dn, int * cnt, const float * w, const float * sh, const float * sg,
           float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    const XgDn a{W.d, ids, L.mat_bytes, L.rg_bytes, (const block_q8_1 *) y, dn, cnt, w, sh, sg, out, yz, os, nt * K, K, nt, (int) L.N};
    if (L.type == GGML_TYPE_IQ4_NL) dn_launch<GGML_TYPE_IQ4_NL>(L, a, s);
    else dn_launch<GGML_TYPE_Q2_0>(L, a, s);
}

} // namespace g9
