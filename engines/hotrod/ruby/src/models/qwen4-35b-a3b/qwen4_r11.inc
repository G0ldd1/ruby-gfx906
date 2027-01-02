// G9_R11_PACK. Shared by the Qwen4 decode TU and (G9_R11_MMQ) mv.hip.
// All offsets below index a single lane after normal v4 quad/tail loads.
// Each group of 32 consecutive weights supplies eight int8x4 operands.
// p points at that group's 4, 5 or 6 words. k is constant after unrolling.
template <ggml_type T>
static __device__ __forceinline__ uint32_t q4_r11_code(const uint32_t * p, int k) {
    if constexpr (T == GGML_TYPE_Q4_K) {
        return (p[k & 3] >> (4 * (k >> 2))) & 0x0f0f0f0fu;
    } else if constexpr (T == GGML_TYPE_Q5_K) {
        if (k < 5) return p[k] & 0x1f1f1f1fu;
        const uint32_t lo = (p[k - 5] >> 5) & 0x07070707u;
        if (k < 7) return lo | ((p[k - 2] >> 2) & 0x18181818u);
        return lo | ((p[3] >> 4) & 0x08080808u) | ((p[4] >> 3) & 0x10101010u);
    } else {
        static_assert(T == GGML_TYPE_Q6_K, "R11 K-quant type");
        p += 3 * (k >> 2);
        if ((k & 3) < 3) return p[k & 3] & 0x3f3f3f3fu;
        return ((p[0] >> 6) & 0x03030303u) | ((p[1] >> 4) & 0x0c0c0c0cu) | ((p[2] >> 2) & 0x30303030u);
    }
}

// sc0, min0, ... sc7, min7 in words 1..3. Only fields 5 and 10 straddle.
static __device__ __forceinline__ int q4_r11_field(const uint32_t * w, int i) {
    const int j = 1 + (6 * i) / 32, s = (6 * i) % 32;
    uint32_t v = w[j] >> s;
    if (s > 26) v |= w[j + 1] << (32 - s);
    return (int) (v & 63u);
}

static __device__ __forceinline__ int q4_r11_sc6(const uint32_t * p, int i) {
    return (int) (int8_t) (p[48 + i / 4] >> (8 * (i % 4)));
}

#ifdef G9_R11_MMQ
// Keep the prefill kernel's chunk order and Mmqk<T>::dot, including its
// rounded q8_1 sum and its signed Q6 codes. mmqk_load starts at word 0
// for b=0 and word 52 for b=1, so both windows see the packed half pair.
template <ggml_type T, int b>
static __device__ __forceinline__ void q4_r11_mmq_decode(const uint32_t * w, int c, int (&q)[16], float (&s)[4]) {
    if constexpr (T == GGML_TYPE_Q6_K) {
        const uint32_t * p = w + b;
        const float d = h2f_bits((w[b ? 0 : 52] >> (16 * b)) & 0xffffu);
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j] = d * (float) q4_r11_sc6(p, 4 * c + j);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t v = q4_r11_code<T>(p + 6 * (2 * c + i / 8), i % 8);
            q[i] = (int) (((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
    } else {
        constexpr int stride = T == GGML_TYPE_Q5_K ? 5 : 4;
        const float d = h2f_bits(w[0] & 0xffffu), dmin = h2f_bits(w[0] >> 16);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ib = 2 * c + j;
            s[j] = d * (float) q4_r11_field(w, 2 * ib);
            s[j + 2] = dmin * (float) q4_r11_field(w, 2 * ib + 1);
#pragma unroll
            for (int k = 0; k < 8; ++k) q[8 * j + k] = (int) q4_r11_code<T>(w + 4 + stride * ib, k);
        }
    }
}
#else

// Mirror q4k_blk / q6k_blk expressions, including integer scale products
// before conversion to float. y is the same nine LDS words per q8_1 block.
template <ggml_type T>
static __device__ __forceinline__ float q4_r11_q45(const uint32_t * w, const int * y, const int * sum) {
    constexpr int stride = T == GGML_TYPE_Q5_K ? 5 : 4;
    const float d = q8_h2f(w[0] & 0xffffu), dmin = q8_h2f(w[0] >> 16);
    float sd = 0.0f, sm = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int sc = q4_r11_field(w, 2 * ib), m = q4_r11_field(w, 2 * ib + 1);
        int dot = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = q4_r11_code<T>(w + 4 + stride * ib, k);
            dot = __builtin_amdgcn_sdot4((int) q, y[ib * 9 + 1 + k], dot, false);
        }
        const float d8 = q8_h2f((uint32_t) y[ib * 9] & 0xffffu);
        sd += d8 * (float) (dot * sc);
        sm += d8 * (float) (sum[ib] * m);
    }
    return d * sd - dmin * sm;
}

template <int b, bool Accumulate = false>
static __device__ __forceinline__ float q4_r11_q6(const uint32_t * w, const int * y, const int * sum16, float acc = 0.0f) {
    const uint32_t * p = w + 53 * b;
    const float d = q8_h2f((w[52] >> (16 * b)) & 0xffffu);
    float sf = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const float d8 = q8_h2f((uint32_t) y[ib * 9] & 0xffffu);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int dot = 0;
#pragma unroll
            for (int k = 4 * h; k < 4 * h + 4; ++k) {
                const uint32_t q = q4_r11_code<GGML_TYPE_Q6_K>(p + 6 * ib, k);
                dot = __builtin_amdgcn_sdot4((int) q, y[ib * 9 + 1 + k], dot, false);
            }
            const int sc = q4_r11_sc6(p, 2 * ib + h);
            sf += d8 * (float) ((dot - 32 * sum16[2 * ib + h]) * sc);
        }
    }
    if constexpr (Accumulate) return fmaf(sf, d, acc); // R17 ISA: v_fma_mix_f32 on both halves
    else return d * sf;
}

// Stream a single column. Use R3/R9's ordinary loads across adjacent tokens.
template <bool Cached, int W>
static __device__ __forceinline__ void q4_r11_load(const uint8_t * sb, int lane, uint32_t (&w)[W]) {
    if constexpr (Cached) q4_r3_load<W>(sb, lane, w);
    else v4_words<W>(sb, lane, w);
}

template <ggml_type T, bool Cached>
static __device__ __forceinline__ void q4_r11_sb(const uint8_t * sb, int lane, const int * y, const int * sums, float & a) {
    uint32_t w[Q4K<T>::W];
    q4_r11_load<Cached>(sb, lane, w);
    if constexpr (T == GGML_TYPE_Q6_K) {
        a += q4_r11_q6<0>(w, y, sums);
        a += q4_r11_q6<1>(w, y + 8 * 9, sums + 16);
    } else a += q4_r11_q45<T>(w, y, sums);
}

#include "qwen4_r19_ffn.inc"

// One column keeps k_q4_gu's (8, 9) grid and q4_yload. R9 has the
// shared row first and columns adjacent in its (nt, 9, 8) grid.
template <ggml_type T, bool Cached, bool Compact>
__global__ void __launch_bounds__(512) k_q4_r11_gu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    constexpr int NB = Q4_E / 32, W = Q4K<T>::W, G = Q4K<T>::G;
    const int t = Cached ? blockIdx.x : 0, r = Cached ? blockIdx.z : blockIdx.x;
    const int rank = (int) blockIdx.y - (Cached ? 1 : 0);
    const bool shared = Cached ? rank < 0 : rank == 8;
    const int z = shared ? t : t * 8 + rank;
    const int e = shared ? 0 : ids[z];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[NB * 9], ysum[NB], ys16[NB * 2];
    __shared__ float rg[8][64], ru[8][64];

    if constexpr (!Cached) {
        q4_yload(y, NB, yi, ysum, ys16);
    } else {
        const int * src = (const int *) (y + t * NB);
        const int b = tid / 8, j = tid % 8, i = b * 9 + 1 + j;
        const int q = src[i];
        yi[i] = q;
        if (tid < NB) yi[9 * tid] = src[9 * tid];
        if (!shared) {
            int s = __builtin_amdgcn_sdot4(0x01010101, q, 0, false);
            s += q4_dppi<0xB1>(s);
            s += q4_dppi<0x4E>(s);
            if constexpr (T == GGML_TYPE_Q6_K) {
                if ((j & 3) == 0) ys16[tid / 4] = s;
            } else {
                s += __shfl_xor(s, 4, 64);
                if (j == 0) ysum[b] = s;
            }
        }
        __syncthreads();
    }

    float ag = 0.0f, au = 0.0f;
    int up_wave = wave;
    if constexpr (Compact) {
        // Loop gate then up, except where R9 assigns them to different waves.
        const bool split = Cached && G == 2 && !shared;
        if (split) up_wave = wave ^ 4;
        if (shared || split || wave < 8 / G) {
#pragma unroll 1
            for (int pass = 0; pass < (split ? 1 : 2); ++pass) {
                const bool up = split ? wave >= 4 : pass != 0;
                float a = 0.0f;
                if (shared) {
                    const uint8_t * base = (up ? Su : Sg) + (size_t) r * srg_bytes;
                    a = q4_r19_shared<Cached, Q4_E / 64, 8>(base, lane, yi, wave);
                } else {
                    const int sb = wave % (8 / G);
                    const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
                    const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
                    q4_r19_sb<T, Cached>((up ? Wu : Wg) + off, lane, yi + sb * 8 * G * 9, sy, a);
                }
                if (up) au = a;
                else ag = a;
            }
        }
    } else if (shared) {
#pragma unroll 2
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            const size_t off = (size_t) r * srg_bytes + (size_t) sb * 17 * 256;
            uint32_t w[17];
            q4_r11_load<Cached>(Sg + off, lane, w);
            q8v4_dot(w, yi + sb * 18, ag);
            q4_r11_load<Cached>(Su + off, lane, w);
            q8v4_dot(w, yi + sb * 18, au);
        }
    } else {
        const int sb = wave % (8 / G);
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
        const int * yb = yi + sb * 8 * G * 9;
        const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
        if constexpr (Cached && T == GGML_TYPE_Q6_K) {
            // Gate and up both occupy slots 0..3, each followed by four +0s.
            float a = 0.0f;
            q4_r11_sb<T, Cached>((wave < 4 ? Wg : Wu) + off, lane, yb, sy, a);
            if (wave < 4) ag = a;
            else au = a;
            up_wave = wave ^ 4;
        } else if (wave < 8 / G) {
            q4_r11_sb<T, Cached>(Wg + off, lane, yb, sy, ag);
            q4_r11_sb<T, Cached>(Wu + off, lane, yb, sy, au);
        }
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

// One column stages the nine rows linearly as in k_q4_down. R3 uses
// (nt, 32) and lets each wave stage its own 16 q8_1 blocks.
template <ggml_type T, bool Cached, bool Compact, bool Stage = false>
__global__ void __launch_bounds__(576) k_q4_r11_down(const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ ids, const float * __restrict__ wts, const float * __restrict__ sg,
        const block_q8_1 * __restrict__ hq, const uint8_t * __restrict__ Sd, size_t srg_bytes,
        const block_q8_1 * __restrict__ shq, float * __restrict__ out) {
    constexpr int NB = 512 / 32, W = Q4K<T>::W, G = Q4K<T>::G;
    const int t = Cached ? blockIdx.x : 0, r = Cached ? blockIdx.y : blockIdx.x;
    const int tid = threadIdx.x;
    const int k = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    __shared__ int yi[9 * NB * 9], sums[8][NB * G];
    __shared__ float dn[9][64];
    int * yb = yi + k * NB * 9;
    const int e = k < 8 ? __builtin_amdgcn_readfirstlane(ids[8 * t + k]) : 0;
    if constexpr (Cached) {
        const int * src = (const int *) (k < 8 ? hq + (8 * t + k) * NB : shq + t * NB);
        if constexpr (Stage) {
            // Three independent loads under one lane mask. Each wave owns one row.
            constexpr int span = 48;
            static_assert(NB * 9 == 3 * span, "R12 activation row");
            if (lane < span) {
                const int a = src[lane], b = src[lane + span], c = src[lane + 2 * span];
                yb[lane] = a;
                yb[lane + span] = b;
                yb[lane + 2 * span] = c;
            }
        } else {
            for (int i = lane; i < NB * 9; i += 64) yb[i] = src[i];
        }
    } else {
        const int * s0 = (const int *) hq, * s1 = (const int *) shq;
        for (int i = tid; i < 9 * NB * 9; i += 576)
            yi[i] = i < 8 * NB * 9 ? s0[i] : s1[i - 8 * NB * 9];
    }
    __syncthreads();
    const int row = Cached ? k : tid / NB, b = Cached ? lane : tid % NB;
    if (row < 8 && b < NB) {
        const int * qs = yi + (row * NB + b) * 9 + 1;
        int lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo = __builtin_amdgcn_sdot4(0x01010101, qs[i], lo, false);
            hi = __builtin_amdgcn_sdot4(0x01010101, qs[4 + i], hi, false);
        }
        if constexpr (T == GGML_TYPE_Q6_K) { sums[row][2 * b] = lo; sums[row][2 * b + 1] = hi; }
        else sums[row][b] = lo + hi;
    }
    __syncthreads();
    float a = 0.0f;
    if constexpr (Compact) {
        if (k < 8) {
            const uint8_t * base = Wd + (size_t) e * mat_bytes + (size_t) r * rg_bytes;
#pragma unroll 1
            for (int sb = 0; sb < 2 / G; ++sb) {
                const int i = sb * 8 * G;
                q4_r19_sb<T, Cached>(base + (size_t) sb * W * 256, lane, yb + i * 9, sums[k] + i * G, a);
            }
        } else {
            a = q4_r19_shared<Cached, 512 / 64, 1>(Sd + (size_t) r * srg_bytes, lane, yb, 0);
        }
    } else if (k < 8) {
        const uint8_t * base = Wd + (size_t) e * mat_bytes + (size_t) r * rg_bytes;
#pragma unroll
        for (int sb = 0; sb < 2 / G; ++sb) {
            const int i = sb * 8 * G;
            q4_r11_sb<T, Cached>(base + (size_t) sb * W * 256, lane, yb + i * 9, sums[k] + i * G, a);
        }
    } else {
        const uint8_t * base = Sd + (size_t) r * srg_bytes;
#pragma unroll 2
        for (int sb = 0; sb < 512 / 64; ++sb) {
            uint32_t w[17];
            q4_r11_load<Cached>(base + (size_t) sb * 17 * 256, lane, w);
            q8v4_dot(w, yb + sb * 18, a);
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

template <bool Cached, bool Compact>
static void q4_r11_moe(int nt, const DevMat & Wg, const DevMat & Wu, const DevMat & Wd, const DevMat & Sg,
        const DevMat & Su, const DevMat & Sd, const int * ids, const float * wts, const float * sg, const block_q8_1 * y,
        block_q8_1 * hq, block_q8_1 * shq, float * out, hipStream_t st, bool paired = false) {
    auto * gu = Wg.L.type == GGML_TYPE_Q4_K ? k_q4_r11_gu<GGML_TYPE_Q4_K, Cached, Compact> :
                Wg.L.type == GGML_TYPE_Q5_K ? k_q4_r11_gu<GGML_TYPE_Q5_K, Cached, Compact> : k_q4_r11_gu<GGML_TYPE_Q6_K, Cached, Compact>;
    auto * dn = Wd.L.type == GGML_TYPE_Q5_K ? k_q4_r11_down<GGML_TYPE_Q5_K, Cached, false> : k_q4_r11_down<GGML_TYPE_Q6_K, Cached, false>;   // rolled loops lose here
    const dim3 gg = Cached ? dim3(nt, 9, 512 / 64) : dim3(512 / 64, 9);
    const dim3 gd = Cached ? dim3(nt, Q4_E / 64) : dim3(Q4_E / 64, 1);
    if constexpr (Cached) {
        static const bool stage = getenv("G9_R12_DOWN") && !strcmp(getenv("G9_R12_DOWN"), "1");
        if (stage && nt >= 2 && nt <= 5)
            dn = Wd.L.type == GGML_TYPE_Q5_K ? k_q4_r11_down<GGML_TYPE_Q5_K, true, false, true> :
                                               k_q4_r11_down<GGML_TYPE_Q6_K, true, false, true>;
    }
    // G9_R12_Q6_GU is dormant: Q6_K gate/up stays on the 2.2.1 stock expert path.
    // Only the measured cached grids. One 512-thread group is the
    // minimum even at CAP=4. Only one of ysum / ys16 is live here.
    size_t lds = 0;
    if constexpr (Cached) {
        if (Wg.L.type == GGML_TYPE_Q5_K && (nt == 2 || nt == 3))
            lds = r19_lds(4, 512, 6656);
        if (Wg.L.type == GGML_TYPE_Q6_K && ((nt >= 2 && nt <= 4) || nt == 6))
            lds = r19_lds(24, 512, 6912);
    }
    if (!paired)
        gu<<<gg, 512, lds, st>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y,
                                Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq);
    dn<<<gd, 576, 0, st>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq,
                            Sd.mat(0), Sd.L.rg_bytes, shq, out);
}
#endif // G9_R11_MMQ
