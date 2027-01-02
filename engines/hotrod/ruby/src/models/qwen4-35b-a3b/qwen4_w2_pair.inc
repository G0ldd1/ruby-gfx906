// G9_Q4_W2_PAIR: two-column paired gate/up for the packed Q4_K R11 verifier.
static constexpr size_t Q4_W2_PAIR_G_SB = 36 * 256, Q4_W2_PAIR_S_SB = 17 * 256;
static constexpr size_t Q4_W2_PAIR_G_RG = 8 * Q4_W2_PAIR_G_SB, Q4_W2_PAIR_S_RG = 32 * Q4_W2_PAIR_S_SB;
static constexpr size_t Q4_W2_PAIR_G_MAT = 8 * Q4_W2_PAIR_G_RG, Q4_W2_PAIR_S_MAT = 8 * Q4_W2_PAIR_S_RG;

// R11 Q4_K v4 stores one 16-byte header and eight 16-byte code groups
// per lane. Consume a code group for both tokens before advancing.
static __device__ __forceinline__ void q4_w2_pair_sb(
        const uint8_t *sb, int lane, const int *y0, const int *y1,
        const int *sum0, const int *sum1, bool pair, float &a, float &b) {
    const auto *weights = (const Q4G q4u4 *) sb;
    const q4u4 header = weights[lane];
    const float d = q8_h2f(header.x & 0xffffu), dmin = q8_h2f(header.x >> 16);
    uint32_t fields = header.y, next = header.z, last = header.w;
    float sd0 = 0.f, sm0 = 0.f, sd1 = 0.f, sm1 = 0.f;
#pragma unroll 1
    for (int group = 0; group < 8; ++group) {
        const int scale = fields & 63u, minimum = (fields >> 6) & 63u;
        fields = (fields >> 12) | (next << 20);
        next = (next >> 12) | (last << 20);
        last >>= 12;

        const q4u4 codes = weights[(group + 1) * 64 + lane];
        int dot0 = 0, dot1 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = (codes[k & 3] >> (4 * (k >> 2))) & 0x0f0f0f0fu;
            dot0 = __builtin_amdgcn_sdot4(int(q), y0[group * 9 + 1 + k], dot0, false);
            if (pair)
                dot1 = __builtin_amdgcn_sdot4(int(q), y1[group * 9 + 1 + k], dot1, false);
        }
        const float d0 = q8_h2f(uint32_t(y0[group * 9]) & 0xffffu);
        sd0 += d0 * float(dot0 * scale);
        sm0 += d0 * float(sum0[group] * minimum);
        if (pair) {
            const float d1 = q8_h2f(uint32_t(y1[group * 9]) & 0xffffu);
            sd1 += d1 * float(dot1 * scale);
            sm1 += d1 * float(sum1[group] * minimum);
        }
    }
    a += d * sd0 - dmin * sm0;
    if (pair) b += d * sd1 - dmin * sm1;
}

// G9_Q4_W2_Q5_GU: two-column paired gate/up for the packed Q5_K R11 verifier.
static constexpr size_t Q5_W2_PAIR_G_SB = 44 * 256;
static constexpr size_t Q5_W2_PAIR_G_RG = 8 * Q5_W2_PAIR_G_SB;
static constexpr size_t Q5_W2_PAIR_G_MAT = 8 * Q5_W2_PAIR_G_RG;

// R11 Q5_K v4 stores one 16-byte header and ten 16-byte code vectors
// per lane. Retire four groups at a time for both tokens.
static __device__ __forceinline__ void q5_w2_pair_sb(
        const uint8_t *sb, int lane, const int *y0, const int *y1,
        const int *sum0, const int *sum1, bool pair, float &a, float &b) {
    const auto *weights = (const Q4G q4u4 *) sb;
    const q4u4 header = weights[lane];
    const float d = q8_h2f(header.x & 0xffffu), dmin = q8_h2f(header.x >> 16);
    uint32_t fields = header.y, next = header.z, last = header.w;
    float sd0 = 0.f, sm0 = 0.f, sd1 = 0.f, sm1 = 0.f;
    // 4 groups per bank. The 5 packed quads are reused across both columns.
#pragma unroll 1
    for (int halfid = 0; halfid < 2; ++halfid) {
        uint32_t codes[20];
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const q4u4 pack = weights[(1 + 5 * halfid + t) * 64 + lane];
#pragma unroll
            for (int u = 0; u < 4; ++u) codes[t * 4 + u] = pack[u];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int group = halfid * 4 + j;
            const int scale = fields & 63u, minimum = (fields >> 6) & 63u;
            fields = (fields >> 12) | (next << 20);
            next = (next >> 12) | (last << 20);
            last >>= 12;


            int dot0 = 0, dot1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t q = q4_r11_code<GGML_TYPE_Q5_K>(codes + 5 * j, k);
                dot0 = __builtin_amdgcn_sdot4(int(q), y0[group * 9 + 1 + k], dot0, false);
                if (pair)
                    dot1 = __builtin_amdgcn_sdot4(int(q), y1[group * 9 + 1 + k], dot1, false);
            }
            const float d0 = q8_h2f(uint32_t(y0[group * 9]) & 0xffffu);
            sd0 += d0 * float(dot0 * scale);
            sm0 += d0 * float(sum0[group] * minimum);
            if (pair) {
                const float d1 = q8_h2f(uint32_t(y1[group * 9]) & 0xffffu);
                sd1 += d1 * float(dot1 * scale);
                sm1 += d1 * float(sum1[group] * minimum);
            }
        }
    }
    a += d * sd0 - dmin * sm0;
    if (pair) b += d * sd1 - dmin * sm1;
}

// Retain R11's token-major Q8_1 rows and eight-term reduction order.
template<bool Q5>
static __device__ __forceinline__ void w2_pair_gu_body(
        const uint8_t *wg, const uint8_t *wu, const uint8_t *sg, const uint8_t *su,
        const int *ids, const block_q8_1 *y, block_q8_1 *hq, block_q8_1 *shq) {
    constexpr int NB = Q4_E / 32;
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int z = (int) blockIdx.y - 1;
    const bool shared = z < 0;
    int expert = 0, second = 1;
    if (!shared) {
        expert = __builtin_amdgcn_readfirstlane(ids[z]);
        const int other = z < 8 ? 8 : 0;
        const int probe = lane < 8 ? ids[other + lane] : -1;
        const auto hits = __ballot(probe == expert);
        // A repeated expert is handled by its first-column block, regardless of rank.
        if (z >= 8 && hits) return;
        second = hits ? 8 + __ffsll(hits) - 1 : -1;
    }
    const bool pair = second >= 0;
    const int slot[2] = {shared ? 0 : z, second};
    __shared__ int yi[2][NB * 9], sum[2][NB];
    __shared__ float gate[2][8][64], up[2][8][64];
    const int live = pair ? 2 : 1;
    for (int t = 0; t < live; ++t) {
        const auto *src = reinterpret_cast<const int *>(y + (shared ? slot[t] : slot[t] / 8) * NB);
        for (int i = tid; i < NB * 9; i += 512) yi[t][i] = src[i];
        if (!shared && tid < NB) {
            int s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s = __builtin_amdgcn_sdot4(0x01010101, src[9 * tid + 1 + j], s, false);
            sum[t][tid] = s;
        }
    }
    __syncthreads();
    // Retire each projection into LDS before loading the next bank.
#pragma unroll 1
    for (int projection = 0; projection < 2; ++projection) {
        float a = 0.f, b = 0.f;
        if (shared) {
            const auto *base = projection ? su : sg;
#pragma unroll 1
            for (int sb = wave; sb < Q4_E / 64; sb += 8) {
                const size_t off = (row * (Q4_E / 64) + sb) * Q4_W2_PAIR_S_SB;
                uint32_t w[17];
                q4_r11_load<true>(base + off, lane, w);
                q8v4_dot(w, yi[0] + sb * 18, a);
                q8v4_dot(w, yi[1] + sb * 18, b);
            }
        } else {
            const auto *base = projection ? wu : wg;
            constexpr size_t mat = Q5 ? Q5_W2_PAIR_G_MAT : Q4_W2_PAIR_G_MAT;
            constexpr size_t stride = Q5 ? Q5_W2_PAIR_G_SB : Q4_W2_PAIR_G_SB;
            const size_t off = expert * mat + (row * 8 + wave) * stride;
            if constexpr (Q5)
                q5_w2_pair_sb(base + off, lane, yi[0] + wave * 72, yi[1] + wave * 72,
                              sum[0] + wave * 8, sum[1] + wave * 8, pair, a, b);
            else
                q4_w2_pair_sb(base + off, lane, yi[0] + wave * 72, yi[1] + wave * 72,
                              sum[0] + wave * 8, sum[1] + wave * 8, pair, a, b);
        }
        auto *dst = projection ? up : gate;
        dst[0][wave][lane] = a;
        if (pair) dst[1][wave][lane] = b;
    }
    __syncthreads();
    if (wave < live) {
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a += gate[wave][k][lane];
            b += up[wave][k][lane];
        }
        auto *dst = (shared ? shq : hq) + slot[wave] * (512 / 32);
        q8_1_store_f((a / (1.f + expf(-a))) * b, dst, row * 64 + lane);
    }
}

__global__ void __launch_bounds__(512) k_q4_w2_pair_gu(
        const uint8_t *wg, const uint8_t *wu, const uint8_t *sg, const uint8_t *su,
        const int *ids, const block_q8_1 *y, block_q8_1 *hq, block_q8_1 *shq) {
    w2_pair_gu_body<false>(wg, wu, sg, su, ids, y, hq, shq);
}

__global__ void __launch_bounds__(512) k_q5_w2_pair_gu(
        const uint8_t *wg, const uint8_t *wu, const uint8_t *sg, const uint8_t *su,
        const int *ids, const block_q8_1 *y, block_q8_1 *hq, block_q8_1 *shq) {
    w2_pair_gu_body<true>(wg, wu, sg, su, ids, y, hq, shq);
}

static void q4_w2_pair_gu(const DevMat & wg, const DevMat & wu, const DevMat & sg, const DevMat & su,
        const int * ids, const block_q8_1 * y, block_q8_1 * hq, block_q8_1 * shq, hipStream_t st) {
    k_q4_w2_pair_gu<<<dim3(8, 17), 512, 0, st>>>(wg.d, wu.d, sg.mat(0), su.mat(0), ids, y, hq, shq);
}

static bool q4_w2_pair_layout(const V4Layout & l, bool shared) {
    return !l.row && l.cut == 1 && l.rem == 0 && l.K == Q4_E && l.N == 512 && l.n_rg == 8 &&
           (shared ? l.type == GGML_TYPE_Q8_0 && !l.r11 && l.n_mat == 1 && l.W == 17 &&
                         l.nsb_full == 32 && l.rg_bytes == Q4_W2_PAIR_S_RG && l.mat_bytes == Q4_W2_PAIR_S_MAT
                   : l.type == GGML_TYPE_Q4_K && l.r11 && l.n_mat == 256 && l.W == 36 &&
                         l.nsb_full == 8 && l.rg_bytes == Q4_W2_PAIR_G_RG && l.mat_bytes == Q4_W2_PAIR_G_MAT);
}

static bool q5_w2_pair_layout(const V4Layout & l) {
    return !l.row && l.cut == 1 && l.rem == 0 && l.K == Q4_E && l.N == 512 && l.n_rg == 8 &&
           l.type == GGML_TYPE_Q5_K && l.r11 && l.n_mat == 256 && l.W == 44 &&
           l.nsb_full == 8 && l.rg_bytes == Q5_W2_PAIR_G_RG && l.mat_bytes == Q5_W2_PAIR_G_MAT;
}
