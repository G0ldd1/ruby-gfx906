// Generic v4 matvecs: Q6_K, the MoE launches and mv_q6_static_pair's kernel
#include "../mv_generic.cuh"
#include "ids2_static.h"

namespace g9 {
G9_INST_GEN_MOE(GGML_TYPE_Q6_K)

// Fold the V4 descriptor into the launch. HIP still owns the entire argument lifetime.
__global__ void __launch_bounds__(512) k_q6_static_pair(const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb,
        const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, float * __restrict__ oa, float * __restrict__ ob) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    mv_q8_body<GGML_TYPE_Q6_K, 1>((b ? wb : wa) + (size_t) ids[z] * ids2_static::matrix_bytes,
        y + z * ids2_static::input_step(nz), 0, (b ? ob : oa) + z * ids2_static::rows, 0,
        ids2_static::rows, ids2_static::blocks, 0, 0, ids2_static::group_bytes, 0);
}
void mvk_q6_static_pair(G9_MVK_LAUNCH, const uint8_t * wa, const uint8_t * wb, const int * ids, int nz, const block_q8_1 * y, float * oa, float * ob) {
    k_q6_static_pair<<<grid, block, lds, s>>>(wa, wb, ids, nz, y, oa, ob);
}
} // namespace g9
