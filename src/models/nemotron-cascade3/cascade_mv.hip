// The picked experts and the shared expert read different matrices and do not wait for each other: in one launch the shared expert's
// blocks fill the compute units the experts' last blocks leave, and a layer has two starts and two ends fewer.
#include "cascade_mv.h"
#include "../../kernels/mv_fast.cuh"
#include "../../kernels/mv.h"

namespace g9 {
namespace {
struct Side {
    const uint8_t *W;
    size_t mat, group;
    const block_q8_1 *y;
    float *out;
    int blocks, rows;
};
// grid (the experts' row groups, 1, 6 + n): a z slice an expert, then n slices of the shared matrix's row groups
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_cascade_mv(Side a, const int *__restrict__ ids, int ye, int stride, Side b) {
    const int z = blockIdx.z;
    const bool e = z < 6;
    const int g = (z - 6) * (int)gridDim.x;
    if (!e && g * 64 + (int)blockIdx.x * 64 >= b.rows)
        return;
    const uint8_t *W = e ? a.W + (size_t)ids[z] * a.mat : b.W + (size_t)g * b.group;
    mv_fast_body<GGML_TYPE_IQ4_NL, 1, 0>(W, e ? a.y + z * ye : b.y, 0, e ? a.out + z * stride : b.out + g * 64, 0, e ? a.rows : b.rows - g * 64,
                                         e ? a.blocks : b.blocks, 0, 0, e ? a.group : b.group, 0);
}
Side side(const DevMat &M, const void *y, float *out) {
    return {M.d, M.L.mat_bytes, M.L.rg_bytes, (const block_q8_1 *)y, out, (int)M.L.nsb_full, (int)M.L.N};
}
} // namespace
bool cascade_mv_ok(const DevMat &A, const DevMat &B) {
    for (const DevMat *M : {&A, &B})
        if (M->L.type != GGML_TYPE_IQ4_NL || M->L.row || M->L.rem)
            return false;
    return mv_q8_waves(A.L, true) == 8 && mv_q8_waves(B.L, false) == 8;
}
void cascade_mv(const DevMat &A, const int *ids, const void *y, int ye, float *out, int stride, const DevMat &B, const void *ys, float *os, hipStream_t s) {
    mv_units_load();
    const unsigned n = (B.L.n_rg + A.L.n_rg - 1) / A.L.n_rg;
    k_cascade_mv<<<dim3(A.L.n_rg, 1, 6 + n), 512, 8 * 64 * sizeof(float), s>>>(side(A, y, out), ids, ye, stride, side(B, ys, os));
}
} // namespace g9
