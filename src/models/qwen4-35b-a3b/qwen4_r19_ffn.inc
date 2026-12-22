// Decode only. Keep the unpack and dot loops statically indexed. Q6's two
// 52-word payloads share one dot body, with d0/d1 together in word 52.
template <ggml_type T, bool Cached>
static __device__ __forceinline__ void q4_r19_sb(const uint8_t * sb, int lane, const int * y, const int * sums, float & a) {
    if constexpr (T == GGML_TYPE_Q6_K) {
        uint32_t mid[4];
        q4_r11_load<Cached>(sb + 13 * 1024, lane, mid); // 52..55
#pragma unroll 1
        for (int b = 0; b < 2; ++b) {
            uint32_t w[53];
            if (b == 0) {
                uint32_t lo[52];
                q4_r11_load<Cached>(sb, lane, lo); // 0..51
#pragma unroll
                for (int j = 0; j < 52; ++j) w[j] = lo[j];
            } else {
                uint32_t hi[49];
                q4_r11_load<Cached>(sb + 14 * 1024, lane, hi); // 56..103 and the v4 tail at 104
#pragma unroll
                for (int j = 0; j < 3; ++j) w[j] = mid[1 + j];
#pragma unroll
                for (int j = 0; j < 49; ++j) w[3 + j] = hi[j];
            }
            w[52] = mid[0] >> (16 * b);
            a = q4_r11_q6<0, true>(w, y + b * 72, sums + b * 16, a);
        }
    } else {
        q4_r11_sb<T, Cached>(sb, lane, y, sums, a);
    }
}

// One Q8 shared-expert dot body. GU takes every eighth superblock,
// down takes consecutive superblocks in wave 8.
template <bool Cached, int End, int Step>
static __device__ __forceinline__ float q4_r19_shared(const uint8_t * base, int lane, const int * yi, int first) {
    float a = 0.0f;
#pragma unroll 1
    for (int sb = first; sb < End; sb += Step) {
        uint32_t w[17];
        q4_r11_load<Cached>(base + (size_t) sb * 17 * 256, lane, w);
        q8v4_dot(w, yi + sb * 18, a);
    }
    return a;
}
