// One-card Qwen4, E=2048, F=512, K=8, nt=2..5. Keep the two expert launches
// and the original token-major hq/shq layout. No global workspace or counters.
//
// Grid (8, nz + ceil(nt/2)), 8 waves. Pair consecutive occurrences of each
// routed expert, even if its rank changes. Every wave ballots the same list
// of <=40 ids, so the skip is uniform across the block, before any barrier.
// Shared blocks just take consecutive tokens. Up to two rows per block keeps
// both accumulators and the final reduction bounded even on a very hot expert.
template <ggml_type TG>
__global__ void __launch_bounds__(512) k_q4_gu_pair(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    static_assert(TG == GGML_TYPE_Q4_K || TG == GGML_TYPE_Q5_K || TG == GGML_TYPE_IQ4_XS, "one 256-value block per wave");
    constexpr int NB = Q4_E / 32, W = Q4K<TG>::W;
    constexpr bool need_sum = TG != GGML_TYPE_IQ4_XS;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    const int z = blockIdx.y, r = blockIdx.x;
    const bool shared = z >= nz;
    int a, b, e = 0;
    if (shared) {
        a = 2 * (z - nz);
        b = a + 1 < nz / 8 ? a + 1 : -1;
    } else {
        e = ids[z];
        const int probe = lane < nz ? ids[lane] : -1;
        const unsigned long long hits = __ballot(probe == e);
        const unsigned long long bit = 1ull << z;
        if (__popcll(hits & (bit - 1ull)) & 1) return;
        const unsigned long long later = hits & ~(bit | (bit - 1ull));
        a = z;
        b = later ? __ffsll((long long) later) - 1 : -1;
    }
    const bool two = b >= 0;
    const int t0 = shared ? a : a / 8, t1 = shared ? b : b / 8;
    __shared__ int yi[2][NB * 9], sum[2][need_sum ? NB : 1];
    __shared__ float rg[2][8][64], ru[2][8][64];
    const int * src = (const int *) y;
    for (int i = tid; i < NB * 9; i += 512) {
        yi[0][i] = src[t0 * NB * 9 + i];
        if (two) yi[1][i] = src[t1 * NB * 9 + i];
    }
    __syncthreads();
    if constexpr (need_sum) {
        if (!shared && tid < (two ? 2 : 1) * NB) {
            const int j = tid / NB, i = tid % NB;
            int s = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) s = __builtin_amdgcn_sdot4(0x01010101, yi[j][9 * i + 1 + k], s, false);
            sum[j][i] = s;
        }
        __syncthreads();
    }
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    if (!shared) {
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) wave * W * 256;
        const int i = wave * 8;
        uint32_t w[W];
        v4_words<W>(Wg + off, lane, w);
        kq_sbw<TG, W>(w, yi[0] + 9 * i, sum[0] + i, nullptr, g0);
        if (two) kq_sbw<TG, W>(w, yi[1] + 9 * i, sum[1] + i, nullptr, g1);
        v4_words<W>(Wu + off, lane, w);
        kq_sbw<TG, W>(w, yi[0] + 9 * i, sum[0] + i, nullptr, u0);
        if (two) kq_sbw<TG, W>(w, yi[1] + 9 * i, sum[1] + i, nullptr, u1);
    } else {
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            const size_t off = (size_t) r * srg_bytes + (size_t) sb * 17 * 256;
            uint32_t w[17];
            q8v4_load(Sg + off, lane, w);
            q8v4_dot(w, yi[0] + sb * 18, g0);
            if (two) q8v4_dot(w, yi[1] + sb * 18, g1);
            q8v4_load(Su + off, lane, w);
            q8v4_dot(w, yi[0] + sb * 18, u0);
            if (two) q8v4_dot(w, yi[1] + sb * 18, u1);
        }
    }
    rg[0][wave][lane] = g0; ru[0][wave][lane] = u0;
    if (two) { rg[1][wave][lane] = g1; ru[1][wave][lane] = u1; }
    __syncthreads();
    if (wave == 0 || (two && wave == 1)) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[wave][k][lane]; u += ru[wave][k][lane]; }
        block_q8_1 * dst = (shared ? shq : hq) + (wave == 0 ? a : b) * (512 / 32);
        q8_1_store_f((g / (1.0f + expf(-g))) * u, dst, r * 64 + lane);
    }
}

// Same v4 quads and trailing words as v4_words, with ordinary global loads
// (as in mv_mmq.inc). Nearby blocks may use the very same down rows.
template <int W>
static __device__ __forceinline__ void q4_r3_load(const uint8_t * sb, int lane, uint32_t (&w)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const q4u4 v = ((const Q4G q4u4 *) (sb + q * 1024))[lane];
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int i = Q * 4; i < W; ++i) w[i] = ((const Q4G uint32_t *) (sb + Q * 1024 + (i - Q * 4) * 256))[lane];
}

// Grid (nt,32), block 576. Put all tokens for a 64-row tile next to one
// another. Each wave stages its own 16 q8_1 blocks, wave 8 is shared Q8_0.
template <ggml_type TD>
__global__ void __launch_bounds__(576) k_q4_down_tile(const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ ids, const float * __restrict__ wts, const float * __restrict__ sg,
        const block_q8_1 * __restrict__ hq, const uint8_t * __restrict__ Sd, size_t srg_bytes,
        const block_q8_1 * __restrict__ shq, float * __restrict__ out) {
    static_assert(TD == GGML_TYPE_Q4_K || TD == GGML_TYPE_Q5_K || TD == GGML_TYPE_Q6_K || TD == GGML_TYPE_IQ4_XS, "K-quant / IQ4_XS down");
    constexpr int NB = 512 / 32, W = Q4K<TD>::W, G = Q4K<TD>::G;
    constexpr bool need_sum = TD != GGML_TYPE_IQ4_XS;
    const int t = blockIdx.x, r = blockIdx.y;
    const int k = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    __shared__ int yi[9][NB * 9], sum[8][need_sum ? NB : 1], halfsum[8][TD == GGML_TYPE_Q6_K ? NB * 2 : 1];
    __shared__ float dn[9][64];
    const int * src = (const int *) (k < 8 ? hq + (8 * t + k) * NB : shq + t * NB);
    const int e = k < 8 ? __builtin_amdgcn_readfirstlane(ids[8 * t + k]) : 0;
    for (int i = lane; i < NB * 9; i += 64) yi[k][i] = src[i];
    __syncthreads();
    if constexpr (need_sum) {
        if (k < 8 && lane < NB) {
            int lo = 0, hi = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lo = __builtin_amdgcn_sdot4(0x01010101, yi[k][lane * 9 + 1 + i], lo, false);
                hi = __builtin_amdgcn_sdot4(0x01010101, yi[k][lane * 9 + 5 + i], hi, false);
            }
            if constexpr (TD == GGML_TYPE_Q6_K) { halfsum[k][2 * lane] = lo; halfsum[k][2 * lane + 1] = hi; }
            else sum[k][lane] = lo + hi;
        }
        __syncthreads();
    }
    float a = 0.0f;
    if (k < 8) {
        const uint8_t * base = Wd + (size_t) e * mat_bytes + (size_t) r * rg_bytes;
#pragma unroll
        for (int sb = 0; sb < 2 / G; ++sb) {
            uint32_t w[W];
            q4_r3_load<W>(base + (size_t) sb * W * 256, lane, w);
            const int i = sb * 8 * G;
            kq_sbw<TD, W>(w, yi[k] + i * 9, sum[k] + i, halfsum[k] + 2 * i, a);
        }
    } else {
        const uint8_t * base = Sd + (size_t) r * srg_bytes;
#pragma unroll 2
        for (int sb = 0; sb < 512 / 64; ++sb) {
            uint32_t w[17];
            q4_r3_load<17>(base + (size_t) sb * 17 * 256, lane, w);
            q8v4_dot(w, yi[k] + sb * 18, a);
        }
    }
    dn[k][lane] = a;
    __syncthreads();
    if (k == 0) {
        float s = 0.0f;
        for (int j = 0; j < 8; ++j) s += wts[8 * t + j] * dn[j][lane];
        out[t * Q4_E + r * 64 + lane] = s + dn[8][lane] * sg[t];
    }
}
