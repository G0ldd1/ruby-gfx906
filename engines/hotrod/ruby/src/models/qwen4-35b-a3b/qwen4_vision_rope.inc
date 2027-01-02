// The indexer rotates query rows and pooled keys using the same M-RoPE
// sections as the regular attention heads.
static __device__ __forceinline__ int q4_index_position(const int * pos, int text_pos, int i, RopeP rp) {
    if (!pos) return text_pos;
    const int sector = i % (rp.sec[0] + rp.sec[1] + rp.sec[2] + rp.sec[3]);
    if (sector % 3 == 0 && sector < 3 * rp.sec[0]) return pos[0];
    if (sector % 3 == 1 && sector < 3 * rp.sec[1]) return pos[1];
    if (sector % 3 == 2 && sector < 3 * rp.sec[2]) return pos[2];
    return pos[3];
}

// Each pool starts at KV row j * pool. Save that member's position even
// when the pool will only be completed by a subsequent text or image chunk.
__global__ void k_q4_pool_positions(int4 * out, int first, int count, int pool,
                                   int pbase, int pos_off, const int4 * image) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int j = first + i;
    const int row = j * pool;
    const int p = row + pos_off;
    out[j] = image ? image[row - pbase] : make_int4(p, p, p, p);
}
