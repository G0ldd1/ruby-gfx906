// G9_R9_VER: k_q4_gu for the trunk at nt=2..5, K=8, E=2048, F=512.
// Grid (token, shared then ranks 0..7, 64-row tile). Keep copies of a
// shared tile adjacent and all ranks of the tile close, with R3's ordinary
// v4 loads. Every block still owns just one token and one output tile.
template <ggml_type TG>
__global__ void __launch_bounds__(512) k_q4_r9_gu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    static_assert(TG == GGML_TYPE_Q4_K || TG == GGML_TYPE_Q5_K || TG == GGML_TYPE_Q6_K ||
                  TG == GGML_TYPE_IQ4_XS || TG == GGML_TYPE_Q3_K || TG == GGML_TYPE_Q2_K, "R9 routed type");
    constexpr int NB = Q4_E / 32, W = Q4K<TG>::W, G = Q4K<TG>::G;
    constexpr bool need_sum = TG != GGML_TYPE_IQ4_XS;
    constexpr bool sum16 = TG == GGML_TYPE_Q6_K || TG == GGML_TYPE_Q3_K || TG == GGML_TYPE_Q2_K;
    const int t = blockIdx.x, rank = (int) blockIdx.y - 1, r = blockIdx.z;
    const bool shared = rank < 0;
    const int z = shared ? t : t * 8 + rank;
    const int e = shared ? 0 : ids[z];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[NB * 9], sums[need_sum ? (sum16 ? NB * 2 : NB) : 1];
    __shared__ float rg[8][64], ru[8][64];

    // Eight lanes per q8_1 block. Build the integer corrections directly
    // from the loaded words, so staging needs only one block barrier.
    const int * src = (const int *) (y + t * NB);
    const int b = tid / 8, j = tid % 8, i = b * 9 + 1 + j;
    const int q = src[i];
    yi[i] = q;
    if (tid < NB) yi[9 * tid] = src[9 * tid];
    if constexpr (need_sum) {
        if (!shared) {
            int s = __builtin_amdgcn_sdot4(0x01010101, q, 0, false);
            s += q4_dppi<0xB1>(s);
            s += q4_dppi<0x4E>(s);
            if constexpr (sum16) {
                if ((j & 3) == 0) sums[tid / 4] = s;   // two signed sums of 16
            } else {
                s += __shfl_xor(s, 4, 64);
                if (j == 0) sums[b] = s;                // one signed sum of 32
            }
        }
    }
    __syncthreads();

    float ag = 0.0f, au = 0.0f;
    int up_wave = wave;
    if (shared) {
        // Same four superblocks per wave and same dot order as k_q4_gu.
#pragma unroll 2
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            const size_t off = (size_t) r * srg_bytes + (size_t) sb * 17 * 256;
            uint32_t w[17];
            q4_r3_load<17>(Sg + off, lane, w);
            q8v4_dot(w, yi + sb * 18, ag);
            q4_r3_load<17>(Su + off, lane, w);
            q8v4_dot(w, yi + sb * 18, au);
        }
    } else if constexpr (G == 2) {
        // Four 512-value superblocks (Q6_K / Q3_K). Waves 0..3 take gate, 4..7 take up.
        // Map up back to slots 0..3 and write +0 to slots 4..7 of both.
        const int sb = wave & 3;
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
        uint32_t w[W];
        q4_r3_load<W>((wave < 4 ? Wg : Wu) + off, lane, w);
        float a = 0.0f;
        kq_sbw<TG, W>(w, yi + sb * 16 * 9, nullptr, sums + sb * 32, a);
        if (wave < 4) ag = a;
        else au = a;
        up_wave = wave ^ 4;
    } else {
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) wave * W * 256;
        uint32_t w[W];
        q4_r3_load<W>(Wg + off, lane, w);
        kq_sbw<TG, W>(w, yi + wave * 8 * 9, sums + wave * 8, sums + wave * 16, ag);
        q4_r3_load<W>(Wu + off, lane, w);
        kq_sbw<TG, W>(w, yi + wave * 8 * 9, sums + wave * 8, sums + wave * 16, au);
    }
    rg[wave][lane] = ag;
    ru[up_wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        block_q8_1 * dst = (shared ? shq : hq) + z * (512 / 32);
        q8_1_store_f((g / (1.0f + expf(-g))) * u, dst, r * 64 + lane);
    }
}

static void q4_r9_gu(int nt, const DevMat & Wg, const DevMat & Wu, const int * ids, const block_q8_1 * y,
        const DevMat & Sg, const DevMat & Su, block_q8_1 * hq, block_q8_1 * shq, hipStream_t st) {
    static const int logged = fprintf(stderr, "qwen4: G9_R9_VER=1 active (tile-major gate/up, first nt=%d)\n", nt);
    (void) logged;
    auto * gu = Wg.L.type == GGML_TYPE_IQ4_XS ? k_q4_r9_gu<GGML_TYPE_IQ4_XS> :
                Wg.L.type == GGML_TYPE_Q4_K   ? k_q4_r9_gu<GGML_TYPE_Q4_K> :
                Wg.L.type == GGML_TYPE_Q5_K   ? k_q4_r9_gu<GGML_TYPE_Q5_K> :
                Wg.L.type == GGML_TYPE_Q3_K   ? k_q4_r9_gu<GGML_TYPE_Q3_K> :
                Wg.L.type == GGML_TYPE_Q2_K   ? k_q4_r9_gu<GGML_TYPE_Q2_K> : k_q4_r9_gu<GGML_TYPE_Q6_K>;
    gu<<<dim3(nt, 9, 512 / 64), 512, 0, st>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y,
                                               Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq);
}
