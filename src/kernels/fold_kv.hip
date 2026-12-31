// Fold-KV v4 HIP kernels for AMD Instinct MI50 (gfx906 / Wave64).
#include "fold_kv.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace g9 {
namespace {

static constexpr int FOLD_MAX_WORDS = (FOLD_MAX_D + 9) / 10; // 26 for d=256
static constexpr int FOLD_MAX_VG    = FOLD_MAX_D / FOLD_V_GROUP_SIZE; // 8 for d=256

struct FoldV4Strides {
    size_t k_codes    = 0; // [max_chunks, 64, k_words]
    size_t v_codes    = 0; // [max_chunks, 64, v_words]
    size_t k_meta     = 0; // [max_chunks, d] (also used for d_v_page_mean)
    size_t v_meta     = 0; // [max_chunks, 64, n_vg]
    size_t c_cent_i8  = 0; // [max_chunks, 4, d]
    size_t c_scale    = 0; // [max_chunks, 4]
    size_t page_sc    = 0; // [max_chunks]
};

// Block-wide (256 threads = 4 Wave64s) sum reduction using s_red[4].
static __device__ __forceinline__ float block_sum256(float v, float * s_red) {
    v = fold_sum64(v);
    if ((threadIdx.x & 63) == 0) s_red[threadIdx.x >> 6] = v;
    __syncthreads();
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    __syncthreads();
    return tot;
}

// Block-wide (256 threads = 4 Wave64s) max reduction using s_red[4].
static __device__ __forceinline__ float block_max256(float v, float * s_red) {
    v = fold_max64(v);
    if ((threadIdx.x & 63) == 0) s_red[threadIdx.x >> 6] = v;
    __syncthreads();
    const float mx = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    __syncthreads();
    return mx;
}

// ============================================================================
// 1. Initialize per-KV-head IR-subspace mean mu_h from the first calibration pages
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_init_mu(
    const __half * __restrict__ d_K,         // post-RoPE FP16 (linear or ring)
    const float  * __restrict__ d_rope_freq, // [rope_dims/2]
    const float  * __restrict__ d_ir_mask,   // [d]
    float        * __restrict__ d_mu,        // [Hkv, d]
    int Hkv, int d, int rope_dims, int S, int n_calib_pages, int hot_ring_mask,
    size_t k_rs, size_t k_hs
) {
    const int h    = blockIdx.x;
    const int t    = threadIdx.x;
    const int half = rope_dims >> 1;

    __shared__ float s_row[FOLD_MAX_D];
    __shared__ float s_red[4];

    const float mask = (t < d) ? d_ir_mask[t] : 0.0f;
    const int   ri   = (t < half) ? t : (t - half);
    float dsn = 0.0f, dcs = 1.0f, freq = 0.0f;
    if (t < rope_dims) {
        freq = d_rope_freq[ri];
        sincosf(freq, &dsn, &dcs);
    }
    float mu_acc = 0.0f;
    const int n_sb = n_calib_pages * FOLD_SUBBLOCKS;

    for (int ci = 0; ci < n_calib_pages; ++ci) {
        for (int sb = 0; sb < FOLD_SUBBLOCKS; ++sb) {
            float dir_sum  = 0.0f;
            float norm_sum = 0.0f;
            const int base_pos = S + ci * FOLD_CHUNK_SIZE + sb * FOLD_SUBBLOCK_TOK;
            float sn = 0.0f, cs = 1.0f;
            if (t < rope_dims) {
                sincosf((float) base_pos * freq, &sn, &cs);
            }
            for (int r = 0; r < FOLD_SUBBLOCK_TOK; ++r) {
                const int pos  = base_pos + r;
                const int slot = (hot_ring_mask && pos >= S) ? (S + ((pos - S) & hot_ring_mask)) : pos;
                const float val = (t < d) ? __half2float(d_K[(size_t) slot * k_rs + (size_t) h * k_hs + t]) : 0.0f;
                if (t < d) s_row[t] = val;
                __syncthreads();

                float pre = val;
                if (t < rope_dims) {
                    const float y0 = s_row[ri];
                    const float y1 = s_row[ri + half];
                    pre = (t < half) ? (y0 * cs + y1 * sn) : (-y0 * sn + y1 * cs);
                    const float ncs = cs * dcs - sn * dsn;
                    const float nsn = sn * dcs + cs * dsn;
                    cs = ncs;
                    sn = nsn;
                }
                const float x = pre * mask;
                const float nrm = sqrtf(fmaxf(block_sum256(x * x, s_red), 1e-12f));
                dir_sum  += x / nrm;
                norm_sum += nrm;
            }
            const float c_raw = (dir_sum * (1.0f / FOLD_SUBBLOCK_TOK)) * (norm_sum * (1.0f / FOLD_SUBBLOCK_TOK));
            mu_acc += c_raw;
        }
    }

    if (t < d) {
        d_mu[(size_t) h * d + t] = (n_sb > 0) ? (mu_acc / (float) n_sb) : 0.0f;
    }
}

// ============================================================================
// 2. Pack cold pages: Pre-RoPE KIVI-3 K/V + 16-token M_IR centered INT8 radar
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_pack_batch(
    const __half * __restrict__ d_K,          // post-RoPE FP16 (linear or ring)
    const __half * __restrict__ d_V,          // FP16 (linear or ring)
    const float  * __restrict__ d_rope_freq,  // [rope_dims/2]
    const float  * __restrict__ d_ir_mask,    // [d]
    const float  * __restrict__ d_mu,         // [Hkv, d]
    uint32_t     * __restrict__ d_k_codes,
    __half       * __restrict__ d_k_low,
    __half       * __restrict__ d_k_alpha,
    uint32_t     * __restrict__ d_v_codes,
    __half       * __restrict__ d_v_low,
    __half       * __restrict__ d_v_alpha,
    __half       * __restrict__ d_v_page_mean, // [Hkv, max_chunks, d] (nullable when skip_radar)
    int8_t       * __restrict__ d_c_cent_i8,
    float        * __restrict__ d_c_scale,
    float        * __restrict__ d_c_spread,    // [Hkv, max_chunks, 4] isotropic within-sub-block variance (nullable)
    FoldV4Strides st,
    int Hkv, int d, int rope_dims, int S, int start_ci, int hot_ring_mask,
    size_t kv_rs, size_t kv_hs, int skip_radar, int v2bit,
    int h32_k_start, int use_h32, float inv_n_ir, int src_pos_bias = 0
) {
    const int ci      = start_ci + blockIdx.x;
    const int h       = blockIdx.y;
    const int t       = threadIdx.x;
    const int half    = rope_dims >> 1;
    const int words   = fold_kivi3_words(d);
    const int v_words = v2bit ? fold_v2_words(d) : words;
    const int n_vg    = d / FOLD_V_GROUP_SIZE;

    __shared__ float s_row[FOLD_MAX_D]; // 1 KB
    __shared__ float s_red[4];
    __shared__ float s_k_low[FOLD_MAX_D];
    __shared__ float s_k_alpha[FOLD_MAX_D];
    __shared__ uint8_t s_q3[FOLD_SUBBLOCK_TOK][FOLD_MAX_D]; // 4 KB

    const float mask = (!skip_radar && t < d) ? d_ir_mask[t] : 0.0f;
    const float mu   = (!skip_radar && t < d) ? d_mu[(size_t) h * d + t] : 0.0f;
    const int   ri   = (t < half) ? t : (t - half);
    float dsn = 0.0f, dcs = 1.0f, freq = 0.0f;
    if (t < rope_dims) {
        freq = d_rope_freq[ri];
        sincosf(freq, &dsn, &dcs);
    }

    // Welford online per-page, per-channel pre-RoPE mean & variance (in H32 domain for NoPE dims)
    float ch_mean = 0.0f;
    float ch_m2   = 0.0f;
    int   ch_cnt  = 0;

    // Pass 1: inverse-RoPE K in 16-token sub-blocks -> channel mean/std + centered M_IR INT8 radar + spread
    for (int sb = 0; sb < FOLD_SUBBLOCKS; ++sb) {
        const int base_pos = S + ci * FOLD_CHUNK_SIZE + sb * FOLD_SUBBLOCK_TOK;
        float dir_sum  = 0.0f;
        float norm_sum = 0.0f;
        float sum_x    = 0.0f;
        float sum_nrm2 = 0.0f;
        float sn = 0.0f, cs = 1.0f;
        if (t < rope_dims) {
            sincosf((float) base_pos * freq, &sn, &cs);
        }

        for (int r = 0; r < FOLD_SUBBLOCK_TOK; ++r) {
            const int pos  = base_pos + r;
            const int slot = (hot_ring_mask && pos >= S) ? (S + ((pos - S) & hot_ring_mask)) : (pos + src_pos_bias);
            const float val = (t < d) ? __half2float(d_K[(size_t) slot * kv_rs + (size_t) h * kv_hs + t]) : 0.0f;
            if (t < d) s_row[t] = val;
            __syncthreads();

            float pre = val;
            if (t < rope_dims) {
                const float y0 = s_row[ri];
                const float y1 = s_row[ri + half];
                pre = (t < half) ? (y0 * cs + y1 * sn) : (-y0 * sn + y1 * cs);
                const float ncs = cs * dcs - sn * dsn;
                const float nsn = sn * dcs + cs * dsn;
                cs = ncs;
                sn = nsn;
            }
            __syncthreads();
            if (t < d) {
                const float pre_q = (use_h32 && t >= h32_k_start) ? fold_h32(pre, t & 31) : pre;
                ++ch_cnt;
                const float delta = pre_q - ch_mean;
                ch_mean += delta / (float) ch_cnt;
                ch_m2   += delta * (pre_q - ch_mean);
            }
            if (!skip_radar) {
                const float x    = pre * mask;
                const float nrm2 = block_sum256(x * x, s_red);
                const float nrm  = sqrtf(fmaxf(nrm2, 1e-12f));
                dir_sum  += x / nrm;
                norm_sum += nrm;
                sum_x    += x;
                sum_nrm2 += nrm2;
            }
        }

        if (!skip_radar) {
            const float c_raw  = (dir_sum * (1.0f / FOLD_SUBBLOCK_TOK)) * (norm_sum * (1.0f / FOLD_SUBBLOCK_TOK));
            const float c_cent = (c_raw - mu) * mask;
            const float c_amax = block_max256((t < d) ? fabsf(c_cent) : 0.0f, s_red);
            const float c_qsc  = fmaxf(c_amax, 1e-6f) / 127.0f;

            const float bar_x     = sum_x * (1.0f / FOLD_SUBBLOCK_TOK);
            const float bar_x_sq  = block_sum256((t < d) ? (bar_x * bar_x) : 0.0f, s_red);
            const float mean_nrm2 = sum_nrm2 * (1.0f / FOLD_SUBBLOCK_TOK);
            const float var_sb    = fmaxf(mean_nrm2 - bar_x_sq, 0.0f) * inv_n_ir;

            if (t < d) {
                int qv = __float2int_rn(c_cent / c_qsc);
                qv = max(-127, min(127, qv));
                const size_t sb_idx = ((size_t) ci * FOLD_SUBBLOCKS + sb);
                d_c_cent_i8[(size_t) h * st.c_cent_i8 + sb_idx * d + t] = (int8_t) qv;
                if (t == 0) {
                    d_c_scale[(size_t) h * st.c_scale + sb_idx] = c_qsc;
                    if (d_c_spread) d_c_spread[(size_t) h * st.c_scale + sb_idx] = var_sb;
                }
            }
        }
    }

    if (t < d) {
        const float ch_std = sqrtf(fmaxf(ch_m2 * (1.0f / FOLD_CHUNK_SIZE), 0.0f));
        const __half h_low = __float2half(ch_mean);
        const __half h_alp = __float2half(ch_std);
        d_k_low  [(size_t) h * st.k_meta + (size_t) ci * d + t] = h_low;
        d_k_alpha[(size_t) h * st.k_meta + (size_t) ci * d + t] = h_alp;
        s_k_low[t]   = __half2float(h_low);
        s_k_alpha[t] = __half2float(h_alp);
    }
    __syncthreads();

    uint32_t * k_out_base = d_k_codes + (size_t) h * st.k_codes + (size_t) ci * FOLD_CHUNK_SIZE * words;
    uint32_t * v_out_base = d_v_codes + (size_t) h * st.v_codes + (size_t) ci * FOLD_CHUNK_SIZE * v_words;
    __half   * v_low_base = d_v_low   + (size_t) h * st.v_meta  + (size_t) ci * FOLD_CHUNK_SIZE * n_vg;
    __half   * v_alp_base = d_v_alpha + (size_t) h * st.v_meta  + (size_t) ci * FOLD_CHUNK_SIZE * n_vg;

    const int total_pack_words   = FOLD_SUBBLOCK_TOK * words;
    const int total_pack_v_words = FOLD_SUBBLOCK_TOK * v_words;
    const float inv_k_std = (t < d && s_k_alpha[t] > 1e-7f) ? (1.0f / s_k_alpha[t]) : 0.0f;
    float v_page_sum = 0.0f;

    // Pass 2: pack mean-centered Gaussian Lloyd-Max 3-bit K & V codes (H32-rotated on V and NoPE K)
    for (int sb = 0; sb < FOLD_SUBBLOCKS; ++sb) {
        const int tok_off  = sb * FOLD_SUBBLOCK_TOK;
        const int base_pos = S + ci * FOLD_CHUNK_SIZE + tok_off;

        // 2a. Pre-RoPE K codes (mean-centered Gaussian Lloyd-Max 3-bit, H32 on NoPE dims)
        float sn = 0.0f, cs = 1.0f;
        if (t < rope_dims) {
            sincosf((float) base_pos * freq, &sn, &cs);
        }
        for (int r = 0; r < FOLD_SUBBLOCK_TOK; ++r) {
            const int pos  = base_pos + r;
            const int slot = (hot_ring_mask && pos >= S) ? (S + ((pos - S) & hot_ring_mask)) : (pos + src_pos_bias);
            const float val = (t < d) ? __half2float(d_K[(size_t) slot * kv_rs + (size_t) h * kv_hs + t]) : 0.0f;
            if (t < d) s_row[t] = val;
            __syncthreads();

            float pre = val;
            if (t < rope_dims) {
                const float y0 = s_row[ri];
                const float y1 = s_row[ri + half];
                pre = (t < half) ? (y0 * cs + y1 * sn) : (-y0 * sn + y1 * cs);
                const float ncs = cs * dcs - sn * dsn;
                const float nsn = sn * dcs + cs * dsn;
                cs = ncs;
                sn = nsn;
            }
            if (t < d) {
                const float pre_q = (use_h32 && t >= h32_k_start) ? fold_h32(pre, t & 31) : pre;
                const uint32_t q = fold_lm3_quant((pre_q - s_k_low[t]) * inv_k_std);
                s_q3[r][t] = (uint8_t) q;
            }
            __syncthreads();
        }

        for (int idx = t; idx < total_pack_words; idx += blockDim.x) {
            const int r = idx / words;
            const int w = idx - r * words;
            const int d0 = w * 10;
            uint32_t packed = 0u;
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                if (d0 + k < d) packed |= ((uint32_t) s_q3[r][d0 + k]) << (3 * k);
            }
            k_out_base[(size_t) (tok_off + r) * words + w] = packed;
        }
        __syncthreads();

        // 2b. Per-token per-32-group H32-rotated V codes (mean-centered Gaussian Lloyd-Max + 1-step LSQ scale)
        for (int r = 0; r < FOLD_SUBBLOCK_TOK; ++r) {
            const int pos  = base_pos + r;
            const int slot = (hot_ring_mask && pos >= S) ? (S + ((pos - S) & hot_ring_mask)) : (pos + src_pos_bias);
            const float val_raw = (t < d) ? __half2float(d_V[(size_t) slot * kv_rs + (size_t) h * kv_hs + t]) : 0.0f;
            v_page_sum += val_raw;
            const float val   = (use_h32 && t < d) ? fold_h32(val_raw, t & 31) : val_raw;
            const float vmean = fold_sum32(val) * (1.0f / FOLD_V_GROUP_SIZE);
            const float dv    = val - vmean;
            const float vstd  = sqrtf(fmaxf(fold_sum32(dv * dv) * (1.0f / FOLD_V_GROUP_SIZE), 0.0f));
            const float inv_s = (vstd > 1e-7f) ? (1.0f / vstd) : 0.0f;
            const uint32_t q  = v2bit ? fold_lm2_quant(dv * inv_s) : fold_lm3_quant(dv * inv_s);
            const float qc    = v2bit ? fold_lm2_dequant(q) : fold_lm3_dequant(q);
            const float num   = fold_sum32(dv * qc);
            const float den   = fold_sum32(qc * qc);
            const float valp  = (vstd > 1e-7f && den > 1e-7f) ? fmaxf(num / den, 0.0f) : 0.0f;
            if (t < d) {
                if ((t & 31) == 0) {
                    const int vg = t >> 5;
                    v_low_base[(size_t) (tok_off + r) * n_vg + vg] = __float2half(vmean);
                    v_alp_base[(size_t) (tok_off + r) * n_vg + vg] = __float2half(valp);
                }
                s_q3[r][t] = (uint8_t) q;
            }
        }
        __syncthreads();

        if (v2bit) {
            for (int idx = t; idx < total_pack_v_words; idx += blockDim.x) {
                const int r  = idx / v_words;
                const int w  = idx - r * v_words;
                const int d0 = w * 16;
                uint32_t packed = 0u;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (d0 + k < d) packed |= ((uint32_t) s_q3[r][d0 + k]) << (2 * k);
                }
                v_out_base[(size_t) (tok_off + r) * v_words + w] = packed;
            }
        } else {
            for (int idx = t; idx < total_pack_v_words; idx += blockDim.x) {
                const int r  = idx / v_words;
                const int w  = idx - r * v_words;
                const int d0 = w * 10;
                uint32_t packed = 0u;
#pragma unroll
                for (int k = 0; k < 10; ++k) {
                    if (d0 + k < d) packed |= ((uint32_t) s_q3[r][d0 + k]) << (3 * k);
                }
                v_out_base[(size_t) (tok_off + r) * v_words + w] = packed;
            }
        }
        __syncthreads();
    }

    if (!skip_radar && d_v_page_mean && t < d) {
        d_v_page_mean[(size_t) h * st.k_meta + (size_t) ci * d + t] = __float2half(v_page_sum * (1.0f / FOLD_CHUNK_SIZE));
    }
}

// ============================================================================
// 2c. Prefill ring-mode helpers: unpack KIVI-3 cold archive + copy hot ring
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_unpack_cold(
    const uint32_t * __restrict__ d_k_codes,
    const __half   * __restrict__ d_k_low,
    const __half   * __restrict__ d_k_alpha,
    const uint32_t * __restrict__ d_v_codes,
    const __half   * __restrict__ d_v_low,
    const __half   * __restrict__ d_v_alpha,
    const float    * __restrict__ d_rope_freq,
    __half         * __restrict__ d_K_lin,
    __half         * __restrict__ d_V_lin,
    FoldV4Strides st,
    int Hkv, int d, int rope_dims, int S,
    size_t lin_rs, size_t lin_hs, int v2bit, int h32_k_start, int use_h32,
    const int32_t * __restrict__ d_sel_pages = nullptr, int sel_stride = 0,
    float cold_k_gain = 1.0f, int ci_base = 0
) {
    const int out_slot = blockIdx.x;
    const int h        = blockIdx.y;
    const int ci       = d_sel_pages ? d_sel_pages[(size_t) h * sel_stride + out_slot] : (ci_base + out_slot);
    const int t        = threadIdx.x;
    const int half    = rope_dims >> 1;
    const int words   = fold_kivi3_words(d);
    const int v_words = v2bit ? fold_v2_words(d) : words;
    const int n_vg    = d / FOLD_V_GROUP_SIZE;

    __shared__ float    s_k_low[FOLD_MAX_D];
    __shared__ float    s_k_alpha[FOLD_MAX_D];
    __shared__ float    s_row[FOLD_MAX_D];
    __shared__ uint32_t s_codes[FOLD_MAX_WORDS];
    __shared__ float    s_v_low[FOLD_MAX_VG];
    __shared__ float    s_v_alpha[FOLD_MAX_VG];

    if (t < d) {
        s_k_low[t]   = __half2float(d_k_low  [(size_t) h * st.k_meta + (size_t) ci * d + t]);
        s_k_alpha[t] = __half2float(d_k_alpha[(size_t) h * st.k_meta + (size_t) ci * d + t]);
    }
    __syncthreads();

    const uint32_t * k_page = d_k_codes + (size_t) h * st.k_codes + (size_t) ci * FOLD_CHUNK_SIZE * words;
    const uint32_t * v_page = d_v_codes + (size_t) h * st.v_codes + (size_t) ci * FOLD_CHUNK_SIZE * v_words;
    const __half   * vl_pg  = d_v_low   + (size_t) h * st.v_meta  + (size_t) ci * FOLD_CHUNK_SIZE * n_vg;
    const __half   * va_pg  = d_v_alpha + (size_t) h * st.v_meta  + (size_t) ci * FOLD_CHUNK_SIZE * n_vg;

    const int w_t  = t / 10;
    const int b_t  = (t % 10) * 3;
    const int w_vt = v2bit ? (t >> 4) : w_t;
    const int b_vt = v2bit ? ((t & 15) << 1) : b_t;
    const int vg_t = t >> 5;
    const int ri   = (t < half) ? t : (t - half);
    float dsn = 0.0f, dcs = 1.0f, freq = 0.0f;
    if (t < rope_dims) {
        freq = d_rope_freq[ri];
        sincosf(freq, &dsn, &dcs);
    }

    float sn = 0.0f, cs = 1.0f;
    for (int tok = 0; tok < FOLD_CHUNK_SIZE; ++tok) {
        const int pos     = S + ci * FOLD_CHUNK_SIZE + tok;
        const int dst_pos = S + out_slot * FOLD_CHUNK_SIZE + tok;
        const size_t dst  = (size_t) dst_pos * lin_rs + (size_t) h * lin_hs + t;
        if ((tok & 15) == 0 && t < rope_dims) {
            sincosf((float) pos * freq, &sn, &cs);
        }

        // Unpack K + forward RoPE
        if (t < words) s_codes[t] = k_page[(size_t) tok * words + t];
        __syncthreads();

        float pre = 0.0f;
        if (t < d) {
            const uint32_t c = fold_ubfe3(s_codes[w_t], b_t);
            pre = s_k_low[t] + fold_lm3_dequant(c) * s_k_alpha[t];
            if (use_h32 && t >= h32_k_start) pre = fold_h32(pre, t & 31);
            s_row[t] = pre;
        }
        __syncthreads();

        if (t < d) {
            float y = pre;
            if (t < rope_dims) {
                const float x0 = s_row[ri];
                const float x1 = s_row[ri + half];
                y = (t < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
                const float ncs = cs * dcs - sn * dsn;
                const float nsn = sn * dcs + cs * dsn;
                cs = ncs;
                sn = nsn;
            }
            d_K_lin[dst] = __float2half(y * cold_k_gain);
        }
        __syncthreads();

        // Unpack V (+ inverse H32)
        if (t < v_words) s_codes[t] = v_page[(size_t) tok * v_words + t];
        if (t < n_vg) {
            s_v_low[t]   = __half2float(vl_pg[(size_t) tok * n_vg + t]);
            s_v_alpha[t] = __half2float(va_pg[(size_t) tok * n_vg + t]);
        }
        __syncthreads();

        if (t < d) {
            const float vc_f = v2bit ? fold_lm2_dequant(fold_ubfe2(s_codes[w_vt], b_vt))
                                     : fold_lm3_dequant(fold_ubfe3(s_codes[w_vt], b_vt));
            float vv = s_v_low[vg_t] + vc_f * s_v_alpha[vg_t];
            if (use_h32) vv = fold_h32(vv, t & 31);
            d_V_lin[dst] = __float2half(vv);
        }
        __syncthreads();
    }
}

// QSA in-VRAM block fill: unpacks d_st[1] missed P-token QSA blocks (P divides 64, S = 0)
// directly from the KIVI-3 cold archive into d_K_cache/d_V_cache at rows (Wb + slot) * P + r.
__global__ void __launch_bounds__(256) k_fold_v4_unpack_qsa_blocks(
    const uint32_t * __restrict__ d_k_codes,
    const __half   * __restrict__ d_k_low,
    const __half   * __restrict__ d_k_alpha,
    const uint32_t * __restrict__ d_v_codes,
    const __half   * __restrict__ d_v_low,
    const __half   * __restrict__ d_v_alpha,
    const float    * __restrict__ d_rope_freq,
    __half         * __restrict__ d_K_cache,
    __half         * __restrict__ d_V_cache,
    const int32_t  * __restrict__ d_st,
    const int32_t  * __restrict__ d_miss,
    FoldV4Strides st,
    int Hkv, int d, int rope_dims, int MM, int Wb, int P,
    size_t kv_rs, size_t kv_hs, int v2bit, int h32_k_start, int use_h32,
    float cold_k_gain
) {
    const int n_miss = d_st[1];
    if (n_miss <= 0) return;

    const int h       = blockIdx.y;
    const int t       = threadIdx.x;
    const int half    = rope_dims >> 1;
    const int words   = fold_kivi3_words(d);
    const int v_words = v2bit ? fold_v2_words(d) : words;
    const int n_vg    = d / FOLD_V_GROUP_SIZE;

    __shared__ float    s_k_low[FOLD_MAX_D];
    __shared__ float    s_k_alpha[FOLD_MAX_D];
    __shared__ float    s_row[FOLD_MAX_D];
    __shared__ uint32_t s_codes[FOLD_MAX_WORDS];
    __shared__ float    s_v_low[FOLD_MAX_VG];
    __shared__ float    s_v_alpha[FOLD_MAX_VG];

    const int w_t  = t / 10;
    const int b_t  = (t % 10) * 3;
    const int w_vt = v2bit ? (t >> 4) : w_t;
    const int b_vt = v2bit ? ((t & 15) << 1) : b_t;
    const int vg_t = t >> 5;
    const int ri   = (t < half) ? t : (t - half);
    float dsn = 0.0f, dcs = 1.0f, freq = 0.0f;
    if (t < rope_dims) {
        freq = d_rope_freq[ri];
        sincosf(freq, &dsn, &dcs);
    }

    for (int m = blockIdx.x; m < n_miss; m += gridDim.x) {
        const int id   = d_miss[m];
        const int slot = d_miss[MM + m];
        const int pos0 = id * P;
        const int ci   = pos0 >> 6;
        const int tok0 = pos0 & 63;

        if (t < d) {
            s_k_low[t]   = __half2float(d_k_low  [(size_t) h * st.k_meta + (size_t) ci * d + t]);
            s_k_alpha[t] = __half2float(d_k_alpha[(size_t) h * st.k_meta + (size_t) ci * d + t]);
        }
        __syncthreads();

        const uint32_t * k_page = d_k_codes + (size_t) h * st.k_codes + (size_t) ci * FOLD_CHUNK_SIZE * words;
        const uint32_t * v_page = d_v_codes + (size_t) h * st.v_codes + (size_t) ci * FOLD_CHUNK_SIZE * v_words;
        const __half   * vl_pg  = d_v_low   + (size_t) h * st.v_meta  + (size_t) ci * FOLD_CHUNK_SIZE * n_vg;
        const __half   * va_pg  = d_v_alpha + (size_t) h * st.v_meta  + (size_t) ci * FOLD_CHUNK_SIZE * n_vg;

        float sn = 0.0f, cs = 1.0f;
        if (t < rope_dims) sincosf((float) pos0 * freq, &sn, &cs);

        for (int r = 0; r < P; ++r) {
            const int tok     = tok0 + r;
            const int dst_row = (Wb + slot) * P + r;
            const size_t dst  = (size_t) dst_row * kv_rs + (size_t) h * kv_hs + t;

            // Unpack K + forward RoPE
            if (t < words) s_codes[t] = k_page[(size_t) tok * words + t];
            __syncthreads();

            float pre = 0.0f;
            if (t < d) {
                const uint32_t c = fold_ubfe3(s_codes[w_t], b_t);
                pre = s_k_low[t] + fold_lm3_dequant(c) * s_k_alpha[t];
                if (use_h32 && t >= h32_k_start) pre = fold_h32(pre, t & 31);
                s_row[t] = pre;
            }
            __syncthreads();

            if (t < d) {
                float y = pre;
                if (t < rope_dims) {
                    const float x0 = s_row[ri];
                    const float x1 = s_row[ri + half];
                    y = (t < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
                    const float ncs = cs * dcs - sn * dsn;
                    const float nsn = sn * dcs + cs * dsn;
                    cs = ncs;
                    sn = nsn;
                }
                d_K_cache[dst] = __float2half(y * cold_k_gain);
            }
            __syncthreads();

            // Unpack V (+ inverse H32)
            if (t < v_words) s_codes[t] = v_page[(size_t) tok * v_words + t];
            if (t < n_vg) {
                s_v_low[t]   = __half2float(vl_pg[(size_t) tok * n_vg + t]);
                s_v_alpha[t] = __half2float(va_pg[(size_t) tok * n_vg + t]);
            }
            __syncthreads();

            if (t < d) {
                const float vc_f = v2bit ? fold_lm2_dequant(fold_ubfe2(s_codes[w_vt], b_vt))
                                         : fold_lm3_dequant(fold_ubfe3(s_codes[w_vt], b_vt));
                float vv = s_v_low[vg_t] + vc_f * s_v_alpha[vg_t];
                if (use_h32) vv = fold_h32(vv, t & 31);
                d_V_cache[dst] = __float2half(vv);
            }
            __syncthreads();
        }
    }
}

// FlashPrefill V2 zero-order mean-correction summary page: packs n_sum <= 64 synthetic
// (mean K, mean V) tokens covering all M - k_pf unselected cold pages into d_K_lin/d_V_lin
// at [dst_base .. dst_base + n_sum - 1] with forward RoPE at each bucket's midpoint.
__global__ void __launch_bounds__(256) k_fold_v4_pack_pf_mean_summary(
    const __half  * __restrict__ d_k_low,        // [Hkv, max_chunks, d]
    const __half  * __restrict__ d_v_page_mean,  // [Hkv, max_chunks, d]
    const float   * __restrict__ d_rope_freq,    // [rope_dims/2]
    const int32_t * __restrict__ d_pf_sel_pages, // [Hkv, FOLD_MAX_PF_K] sorted ascending
    __half        * __restrict__ d_K_lin,
    __half        * __restrict__ d_V_lin,
    FoldV4Strides st,
    int Hkv, int d, int rope_dims, int S, int M, int k_pf, int n_sum, int dst_base,
    size_t lin_rs, size_t lin_hs, int h32_k_start, int use_h32, float cold_k_gain
) {
    const int slot    = blockIdx.x;
    const int h       = blockIdx.y;
    const int t       = threadIdx.x;
    const int n_unsel = M - k_pf;
    if (slot >= n_sum || n_unsel <= 0) return;

    __shared__ int32_t s_sel[FOLD_MAX_PF_K];
    __shared__ float   s_row[FOLD_MAX_D];

    if (t < k_pf) {
        s_sel[t] = d_pf_sel_pages[(size_t) h * FOLD_MAX_PF_K + t];
    }
    __syncthreads();

    const int u0 = (slot * n_unsel) / n_sum;
    const int u1 = ((slot + 1) * n_unsel) / n_sum;
    const int cnt = max(1, u1 - u0);

    // Binary search for smallest index sp in [0..k_pf] where s_sel[sp] > u0 + sp.
    int lo = 0, hi = k_pf;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (s_sel[mid] <= u0 + mid) lo = mid + 1;
        else hi = mid;
    }
    int sp = lo;

    const __half * k_low_h = d_k_low       + (size_t) h * st.k_meta;
    const __half * v_mn_h  = d_v_page_mean + (size_t) h * st.k_meta;

    float k_sum = 0.0f;
    float v_sum = 0.0f;
    int first_ci = -1;
    int last_ci  = 0;

    for (int u = u0; u < u1; ++u) {
        while (sp < k_pf && s_sel[sp] <= u + sp) ++sp;
        const int ci = u + sp;
        if (first_ci < 0) first_ci = ci;
        last_ci = ci;
        if (t < d) {
            k_sum += __half2float(k_low_h[(size_t) ci * d + t]);
            v_sum += __half2float(v_mn_h [(size_t) ci * d + t]);
        }
    }

    const float inv_cnt = 1.0f / (float) cnt;
    float k_pre = (t < d) ? (k_sum * inv_cnt) : 0.0f;
    const float v_out = (t < d) ? (v_sum * inv_cnt) : 0.0f;

    if (t < d && use_h32 && t >= h32_k_start) {
        k_pre = fold_h32(k_pre, t & 31);
    }
    if (t < d) s_row[t] = k_pre;
    __syncthreads();

    if (t < d) {
        float k_out = k_pre;
        if (t < rope_dims) {
            const int half    = rope_dims >> 1;
            const int ri      = (t < half) ? t : (t - half);
            const int mid_ci  = (first_ci + last_ci) >> 1;
            const int mid_pos = S + mid_ci * FOLD_CHUNK_SIZE + (FOLD_CHUNK_SIZE >> 1);
            float sn = 0.0f, cs = 1.0f;
            sincosf((float) mid_pos * d_rope_freq[ri], &sn, &cs);
            const float x0 = s_row[ri];
            const float x1 = s_row[ri + half];
            k_out = (t < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        const size_t dst = (size_t) (dst_base + slot) * lin_rs + (size_t) h * lin_hs + t;
        d_K_lin[dst] = __float2half(k_out * cold_k_gain);
        d_V_lin[dst] = __float2half(v_out);
    }
}

__global__ void __launch_bounds__(256) k_fold_v4_copy_hot_to_lin(
    const __half * __restrict__ d_K_hot,
    const __half * __restrict__ d_V_hot,
    __half       * __restrict__ d_K_lin,
    __half       * __restrict__ d_V_lin,
    int Hkv, int d, int S, int cold_end, int n_hot,
    size_t hot_rs, size_t hot_hs, size_t lin_rs, size_t lin_hs,
    int dst_tail_base = -1
) {
    const int idx = blockIdx.x;
    const int h   = blockIdx.y;
    const int t   = threadIdx.x;
    if (idx >= n_hot || t >= d) return;

    const int pos     = (idx < S) ? idx : (cold_end + (idx - S));
    const int dst_pos = (idx < S) ? idx : ((dst_tail_base >= 0 ? dst_tail_base : cold_end) + (idx - S));
    const int slot    = fold_hot_slot(pos, S);
    const size_t src  = (size_t) slot    * hot_rs + (size_t) h * hot_hs + t;
    const size_t dst  = (size_t) dst_pos * lin_rs + (size_t) h * lin_hs + t;
    d_K_lin[dst] = d_K_hot[src];
    d_V_lin[dst] = d_V_hot[src];
}

__global__ void __launch_bounds__(256) k_fold_v4_copy_lin_to_lin(
    __half * __restrict__ d_K_lin,
    __half * __restrict__ d_V_lin,
    int Hkv, int d, int src_start, int dst_start, int count,
    size_t lin_rs, size_t lin_hs
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int t = threadIdx.x;
    if (i >= count || t >= d) return;

    const size_t src = (size_t) (src_start + i) * lin_rs + (size_t) h * lin_hs + t;
    const size_t dst = (size_t) (dst_start + i) * lin_rs + (size_t) h * lin_hs + t;
    d_K_lin[dst] = d_K_lin[src];
    d_V_lin[dst] = d_V_lin[src];
}

__global__ void __launch_bounds__(256) k_fold_v4_copy_lin_to_hot(
    const __half * __restrict__ d_K_lin,
    const __half * __restrict__ d_V_lin,
    __half       * __restrict__ d_K_hot,
    __half       * __restrict__ d_V_hot,
    int Hkv, int d, int S, int start_pos, int count,
    size_t lin_rs, size_t lin_hs, size_t hot_rs, size_t hot_hs
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int t = threadIdx.x;
    if (i >= count || t >= d) return;

    const int pos  = start_pos + i;
    const int slot = fold_hot_slot(pos, S);
    const size_t src = (size_t) pos  * lin_rs + (size_t) h * lin_hs + t;
    const size_t dst = (size_t) slot * hot_rs + (size_t) h * hot_hs + t;
    d_K_hot[dst] = d_K_lin[src];
    d_V_hot[dst] = d_V_lin[src];
}

// Gather arbitrary token positions (from d_positions, or 0..n_pos-1 if null) from KIVI-3 + hot ring
// into contiguous token-major FP16 buffers d_K_out/d_V_out [n_pos, Hkv, d].
__global__ void __launch_bounds__(256) k_fold_v4_gather_kv(
    const int32_t  * __restrict__ d_positions, // [n_pos] (nullable)
    const __half   * __restrict__ d_K_hot,
    const __half   * __restrict__ d_V_hot,
    const uint32_t * __restrict__ d_k_codes,
    const __half   * __restrict__ d_k_low,
    const __half   * __restrict__ d_k_alpha,
    const uint32_t * __restrict__ d_v_codes,
    const __half   * __restrict__ d_v_low,
    const __half   * __restrict__ d_v_alpha,
    const float    * __restrict__ d_rope_freq,
    __half         * __restrict__ d_K_out,
    __half         * __restrict__ d_V_out,
    FoldV4Strides st,
    int Hkv, int d, int rope_dims, int S, int cold_end, int n_pos,
    int hot_ring_mask, size_t hot_rs, size_t hot_hs, int v2bit, int h32_k_start, int use_h32,
    float cold_k_gain = 1.0f
) {
    const int out_idx = blockIdx.x;
    const int h       = blockIdx.y;
    const int t       = threadIdx.x;
    if (out_idx >= n_pos || t >= d) return;

    const int pos = d_positions ? d_positions[out_idx] : out_idx;
    const size_t dst = ((size_t) out_idx * Hkv + h) * d + t;

    if (pos < S || pos >= cold_end) {
        const int slot = (hot_ring_mask && pos >= S) ? (S + ((pos - S) & hot_ring_mask)) : pos;
        const size_t src = (size_t) slot * hot_rs + (size_t) h * hot_hs + t;
        d_K_out[dst] = d_K_hot[src];
        d_V_out[dst] = d_V_hot[src];
        return;
    }

    const int words   = fold_kivi3_words(d);
    const int v_words = v2bit ? fold_v2_words(d) : words;
    const int n_vg    = d / FOLD_V_GROUP_SIZE;
    const int rel     = pos - S;
    const int ci      = rel / FOLD_CHUNK_SIZE;
    const int tok     = rel - ci * FOLD_CHUNK_SIZE;
    const int w_t     = t / 10;
    const int b_t     = (t % 10) * 3;
    const int w_vt    = v2bit ? (t >> 4) : w_t;
    const int b_vt    = v2bit ? ((t & 15) << 1) : b_t;
    const int vg_t    = t >> 5;

    const uint32_t kword = d_k_codes[(size_t) h * st.k_codes + ((size_t) ci * FOLD_CHUNK_SIZE + tok) * words + w_t];
    const uint32_t kc    = fold_ubfe3(kword, b_t);
    const float    kl    = __half2float(d_k_low  [(size_t) h * st.k_meta + (size_t) ci * d + t]);
    const float    ka    = __half2float(d_k_alpha[(size_t) h * st.k_meta + (size_t) ci * d + t]);
    float          kv    = kl + fold_lm3_dequant(kc) * ka;
    if (use_h32 && t >= h32_k_start) kv = fold_h32(kv, t & 31);

    if (rope_dims > 0) {
        __shared__ float s_row[FOLD_MAX_D];
        s_row[t] = kv;
        __syncthreads();
        if (t < rope_dims) {
            const int half = rope_dims >> 1;
            const int i = (t < half) ? t : (t - half);
            const float theta = (float) pos * d_rope_freq[i];
            float sn, cs;
            sincosf(theta, &sn, &cs);
            const float x0 = s_row[i];
            const float x1 = s_row[i + half];
            kv = (t < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
    }
    d_K_out[dst] = __float2half(kv * cold_k_gain);

    const uint32_t vword = d_v_codes[(size_t) h * st.v_codes + ((size_t) ci * FOLD_CHUNK_SIZE + tok) * v_words + w_vt];
    const float    vc_f  = v2bit ? fold_lm2_dequant(fold_ubfe2(vword, b_vt))
                                 : fold_lm3_dequant(fold_ubfe3(vword, b_vt));
    const float    vl    = __half2float(d_v_low  [(size_t) h * st.v_meta + ((size_t) ci * FOLD_CHUNK_SIZE + tok) * n_vg + vg_t]);
    const float    va    = __half2float(d_v_alpha[(size_t) h * st.v_meta + ((size_t) ci * FOLD_CHUNK_SIZE + tok) * n_vg + vg_t]);
    float          vv    = vl + vc_f * va;
    if (use_h32) vv = fold_h32(vv, t & 31);
    d_V_out[dst] = __float2half(vv);
}

// ============================================================================
// 3. Prepare query: post-RoPE scaled q + pre-RoPE M_IR INT8 query for sdot4 radar
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_prep_q(
    const float * __restrict__ d_q,          // [n_head, d] post-RoPE FP32
    const float * __restrict__ d_rope_freq,  // [rope_dims/2]
    const float * __restrict__ d_ir_mask,    // [d]
    float       * __restrict__ d_q_scaled,   // [Hkv, G, d]
    float       * __restrict__ d_q_pre_ir,   // [Hkv, G, d] scaled pre-RoPE M_IR query for residual
    int8_t      * __restrict__ d_q_ir_i8,    // [Hkv, G, d]
    float       * __restrict__ d_q_ir_scale, // [Hkv, G]
    float       * __restrict__ d_q_ir_nrm2,  // [Hkv, G] ||q_ir||^2 for log-normal spread bonus
    int G, int d, int rope_dims, int q_pos, float attn_scale
) {
    const int g    = blockIdx.x;
    const int h    = blockIdx.y;
    const int t    = threadIdx.x;
    const int half = rope_dims >> 1;
    const int qh   = h * G + g;

    __shared__ float s_q[FOLD_MAX_D];
    __shared__ float s_red[4];

    const float q_post = (t < d) ? d_q[(size_t) qh * d + t] : 0.0f;
    if (t < d) {
        d_q_scaled[(size_t) qh * d + t] = q_post * attn_scale;
        s_q[t] = q_post;
    }
    __syncthreads();

    float q_pre = q_post;
    if (t < rope_dims) {
        const int i = (t < half) ? t : (t - half);
        const float theta = (float) q_pos * d_rope_freq[i];
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float y0 = s_q[i];
        const float y1 = s_q[i + half];
        q_pre = (t < half) ? (y0 * cs + y1 * sn) : (-y0 * sn + y1 * cs);
    }

    const float q_ir      = (t < d) ? (q_pre * d_ir_mask[t]) : 0.0f;
    const float q_amax    = block_max256(fabsf(q_ir), s_red);
    const float q_ir_nrm2 = block_sum256(q_ir * q_ir, s_red);
    const float q_sc      = fmaxf(q_amax, 1e-6f) / 127.0f;

    if (t < d) {
        d_q_pre_ir[(size_t) qh * d + t] = q_ir * attn_scale;
        int qv = __float2int_rn(q_ir / q_sc);
        qv = max(-127, min(127, qv));
        d_q_ir_i8[(size_t) qh * d + t] = (int8_t) qv;
        if (t == 0) {
            d_q_ir_scale[qh] = q_sc;
            if (d_q_ir_nrm2) d_q_ir_nrm2[qh] = q_ir_nrm2;
        }
    }
}

// ============================================================================
// 4. Flat hardware sdot4 sub-block radar scoring (1 Wave64 per cold page)
//    Includes Flat Inference log-normal within-sub-block spread bonus (+ sigma^2 / 2).
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_score_pages(
    const int8_t * __restrict__ d_q_ir_i8,    // [Hkv, G, d]
    const float  * __restrict__ d_q_ir_scale, // [Hkv, G]
    const float  * __restrict__ d_q_ir_nrm2,  // [Hkv, G]
    const int8_t * __restrict__ d_c_cent_i8,  // [Hkv, max_chunks, 4, d]
    const float  * __restrict__ d_c_scale,    // [Hkv, max_chunks, 4]
    const float  * __restrict__ d_c_spread,   // [Hkv, max_chunks, 4] (nullable when spread off)
    float        * __restrict__ d_page_scores,// [Hkv, max_chunks]
    FoldV4Strides st,
    int G, int d, int M, float attn_scale
) {
    const int h     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wave  = tid >> 6;  // 0..3
    const int lane  = tid & 63;  // 0..63
    const int ci    = blockIdx.x * 4 + wave;
    const int n_i32 = d >> 2;

    __shared__ int32_t s_q4[FOLD_MAX_G][64];
    __shared__ float   s_qsc[FOLD_MAX_G];
    __shared__ float   s_qnrm2[FOLD_MAX_G];

    const int total_q4 = G * n_i32;
    const int32_t * q4_base = reinterpret_cast<const int32_t *>(d_q_ir_i8 + (size_t) h * G * d);
    for (int idx = tid; idx < total_q4; idx += blockDim.x) {
        const int g = idx / n_i32;
        const int j = idx - g * n_i32;
        s_q4[g][j] = q4_base[idx];
    }
    if (tid < G) {
        s_qsc[tid]   = d_q_ir_scale[h * G + tid];
        s_qnrm2[tid] = d_q_ir_nrm2 ? d_q_ir_nrm2[h * G + tid] : 0.0f;
    }
    __syncthreads();

    if (ci >= M) return;

    float best = -INFINITY;
    const int8_t * c_page_i8  = d_c_cent_i8 + (size_t) h * st.c_cent_i8 + (size_t) ci * FOLD_SUBBLOCKS * d;
    const float  * c_page_sc  = d_c_scale   + (size_t) h * st.c_scale   + (size_t) ci * FOLD_SUBBLOCKS;
    const float  * c_page_var = d_c_spread ? (d_c_spread + (size_t) h * st.c_scale + (size_t) ci * FOLD_SUBBLOCKS) : nullptr;
    const float    a2         = attn_scale * attn_scale;
    const float    inv_a      = (attn_scale > 1e-7f) ? (1.0f / attn_scale) : 0.0f;

    if (n_i32 <= 32) {
        // Pack 2 sub-blocks per Wave64 (lanes 0..31 = sb0, lanes 32..63 = sb1) for 100% SIMD on d=128
        const int half_sb = lane >> 5;
        const int lane32  = lane & 31;
#pragma unroll
        for (int sb_base = 0; sb_base < FOLD_SUBBLOCKS; sb_base += 2) {
            const int sb = sb_base + half_sb;
            const int32_t * c4_ptr = reinterpret_cast<const int32_t *>(c_page_i8 + (size_t) sb * d);
            const int32_t c4   = (lane32 < n_i32) ? c4_ptr[lane32] : 0;
            const float   csc  = c_page_sc[sb];
            const float   cvar = c_page_var ? c_page_var[sb] : 0.0f;
            for (int g = 0; g < G; ++g) {
                int32_t acc = (lane32 < n_i32) ? fold_sdot4(c4, s_q4[g][lane32], 0) : 0;
                acc = fold_sum32_i32(acc);
                float sc = (float) acc * s_qsc[g] * csc;
                if (cvar > 0.0f) {
                    const float sig2 = a2 * s_qnrm2[g] * cvar;
                    sc += fminf(0.5f * sig2, 4.0f) * inv_a;
                }
                best = fmaxf(best, sc);
            }
        }
        best = fmaxf(best, __shfl_xor(best, 32, 64));
    } else {
#pragma unroll
        for (int sb = 0; sb < FOLD_SUBBLOCKS; ++sb) {
            const int32_t * c4_ptr = reinterpret_cast<const int32_t *>(c_page_i8 + (size_t) sb * d);
            const int32_t c4   = (lane < n_i32) ? c4_ptr[lane] : 0;
            const float   csc  = c_page_sc[sb];
            const float   cvar = c_page_var ? c_page_var[sb] : 0.0f;
            for (int g = 0; g < G; ++g) {
                int32_t acc = (lane < n_i32) ? fold_sdot4(c4, s_q4[g][lane], 0) : 0;
                acc = fold_sum64_i32(acc);
                float sc = (float) acc * s_qsc[g] * csc;
                if (cvar > 0.0f) {
                    const float sig2 = a2 * s_qnrm2[g] * cvar;
                    sc += fminf(0.5f * sig2, 4.0f) * inv_a;
                }
                best = fmaxf(best, sc);
            }
        }
    }

    if (lane == 0) {
        d_page_scores[(size_t) h * st.page_sc + ci] = best;
    }
}

// ============================================================================
// 5. Z-scored Participation-Ratio adaptive page selection (k_eff in [k_min, k_max])
//    + optional exact systematic PPS Horvitz-Thompson tail survey (ht_tail > 0).
//    When d_cand_map != nullptr, scores[0..M-1] correspond to global page IDs
//    d_cand_map[h * cand_stride + i] (already sorted ascending for L2 locality).
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_select_pages(
    const float   * __restrict__ d_page_scores, // [Hkv, page_sc_stride]
    int32_t       * __restrict__ d_sel_pages,   // [Hkv, FOLD_MAX_K]
    float         * __restrict__ d_sel_delta,   // [Hkv, FOLD_MAX_K] (0 for exact top-k, -log(pi) for HT tail)
    int32_t       * __restrict__ d_k_eff,       // [Hkv]
    size_t page_sc_stride,
    int M, int k_min, int k_max, float pr_tau, float pr_gamma,
    int ht_tail, uint32_t step_seed,
    const int32_t * __restrict__ d_cand_map = nullptr,
    int cand_stride = 0
) {
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const float * scores = d_page_scores + (size_t) h * page_sc_stride;

    __shared__ float   s_red[4];
    __shared__ float   s_wval[4];
    __shared__ int32_t s_wtid[4];
    __shared__ int32_t s_top_idx[FOLD_MAX_K];
    __shared__ float   s_top_val[FOLD_MAX_K];

    const int K = min(M, min(k_max, FOLD_MAX_K));

    // 1. Single-pass thread-local top-K fused with sum for mean
    float   loc_v[FOLD_MAX_K];
    int32_t loc_i[FOLD_MAX_K];
    int     loc_n = 0;
    float local_sum = 0.0f;
    for (int ci = tid; ci < M; ci += blockDim.x) {
        const float v = scores[ci];
        local_sum += v;
        if (loc_n < K) {
            int pos = loc_n++;
            while (pos > 0 && v > loc_v[pos - 1]) {
                loc_v[pos] = loc_v[pos - 1];
                loc_i[pos] = loc_i[pos - 1];
                --pos;
            }
            loc_v[pos] = v;
            loc_i[pos] = ci;
        } else if (K > 0 && v > loc_v[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && v > loc_v[pos - 1]) {
                loc_v[pos] = loc_v[pos - 1];
                loc_i[pos] = loc_i[pos - 1];
                --pos;
            }
            loc_v[pos] = v;
            loc_i[pos] = ci;
        }
    }
    const float mean = block_sum256(local_sum, s_red) / (float) max(M, 1);

    float local_var = 0.0f;
    for (int ci = tid; ci < M; ci += blockDim.x) {
        const float diff = scores[ci] - mean;
        local_var += diff * diff;
    }
    const float sigma = sqrtf(fmaxf(block_sum256(local_var, s_red) / (float) max(M, 1), 1e-12f));
    const float inv_sigma = 1.0f / fmaxf(sigma, 1e-6f);

    // 2. Exact global top-K merge across 256 threads via Wave64 + 4-wave argmax
    int ptr = 0;
    for (int r = 0; r < K; ++r) {
        float   w_val = (ptr < loc_n) ? loc_v[ptr] : -INFINITY;
        int32_t w_tid = tid;
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(w_val, off, 64);
            const int32_t ot = __shfl_xor(w_tid, off, 64);
            if (ov > w_val || (ov == w_val && ot < w_tid)) {
                w_val = ov;
                w_tid = ot;
            }
        }
        if (lane == 0) {
            s_wval[wave] = w_val;
            s_wtid[wave] = w_tid;
        }
        __syncthreads();

        float   best_v   = s_wval[0];
        int32_t best_tid = s_wtid[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_wval[w] > best_v || (s_wval[w] == best_v && s_wtid[w] < best_tid)) {
                best_v   = s_wval[w];
                best_tid = s_wtid[w];
            }
        }
        if (tid == best_tid) {
            s_top_val[r] = (best_v - mean) * inv_sigma; // z-score
            s_top_idx[r] = (ptr < loc_n) ? loc_i[ptr] : -1;
            ++ptr;
        }
        __syncthreads();
    }

    // 3. Participation Ratio on top-K z-scores -> adaptive k_eff
    if (tid == 0) {
        const float z0 = (K > 0) ? s_top_val[0] : 0.0f;
        const float inv_tau = 1.0f / fmaxf(pr_tau, 1e-4f);
        float w[FOLD_MAX_K];
        float sum_w = 0.0f;
        for (int r = 0; r < K; ++r) {
            w[r] = expf((s_top_val[r] - z0) * inv_tau);
            sum_w += w[r];
        }
        float sum_p2 = 0.0f;
        const float inv_sw = 1.0f / fmaxf(sum_w, 1e-12f);
        for (int r = 0; r < K; ++r) {
            const float p = w[r] * inv_sw;
            sum_p2 += p * p;
        }
        const float pr = 1.0f / fmaxf(sum_p2, 1e-12f);
        int k_eff = (int) ceilf(pr_gamma * pr);
        k_eff = max(min(k_min, K), min(K, k_eff));

        // Sort selected page indices ascending for L2 locality
        for (int i = 1; i < k_eff; ++i) {
            const int32_t key = s_top_idx[i];
            int j = i - 1;
            while (j >= 0 && s_top_idx[j] > key) {
                s_top_idx[j + 1] = s_top_idx[j];
                --j;
            }
            s_top_idx[j + 1] = key;
        }
        const int32_t * cand_map = d_cand_map ? (d_cand_map + (size_t) h * cand_stride) : nullptr;
        for (int i = 0; i < k_eff; ++i) {
            d_sel_pages[(size_t) h * FOLD_MAX_K + i] = cand_map ? cand_map[s_top_idx[i]] : s_top_idx[i];
            d_sel_delta[(size_t) h * FOLD_MAX_K + i] = 0.0f;
        }

        int total_sel = k_eff;
        if (ht_tail > 0 && M > k_eff && k_eff < FOLD_MAX_K) {
            const int n_rem  = M - k_eff;
            const int r_tail = min(ht_tail, min(n_rem, FOLD_MAX_K - k_eff));
            // Pass A: max unopened score
            float max_rem = -INFINITY;
            int sp = 0;
            for (int ci = 0; ci < M; ++ci) {
                while (sp < k_eff && s_top_idx[sp] < ci) ++sp;
                if (sp < k_eff && s_top_idx[sp] == ci) { ++sp; continue; }
                max_rem = fmaxf(max_rem, scores[ci]);
            }
            // Pass B: sum of softmax priorities among unopened pages
            float sum_exp = 0.0f;
            sp = 0;
            for (int ci = 0; ci < M; ++ci) {
                while (sp < k_eff && s_top_idx[sp] < ci) ++sp;
                if (sp < k_eff && s_top_idx[sp] == ci) { ++sp; continue; }
                sum_exp += expf((scores[ci] - max_rem) * inv_sigma * inv_tau);
            }
            const float inv_se  = 1.0f / fmaxf(sum_exp, 1e-12f);
            const float inv_nr  = 1.0f / (float) n_rem;
            const float p_cap   = 0.9999f / (float) r_tail;
            // Pass C: capped defensively-floored weights so r_tail * w_j / sum_w < 1 (strictly duplicate-free PPS)
            float sum_w_cap = 0.0f;
            sp = 0;
            for (int ci = 0; ci < M; ++ci) {
                while (sp < k_eff && s_top_idx[sp] < ci) ++sp;
                if (sp < k_eff && s_top_idx[sp] == ci) { ++sp; continue; }
                const float pj = 0.1f * inv_nr + 0.9f * expf((scores[ci] - max_rem) * inv_sigma * inv_tau) * inv_se;
                sum_w_cap += fminf(pj, p_cap);
            }
            const float u0   = fold_philox_u01(step_seed, (uint32_t) h, (uint32_t) M, 0x9E3779B9u);
            const float step = sum_w_cap / (float) r_tail;
            float next_tau   = u0 * step;
            float cdf        = 0.0f;
            int   drawn      = 0;
            sp = 0;
            for (int ci = 0; ci < M && drawn < r_tail; ++ci) {
                while (sp < k_eff && s_top_idx[sp] < ci) ++sp;
                if (sp < k_eff && s_top_idx[sp] == ci) { ++sp; continue; }
                const float pj = 0.1f * inv_nr + 0.9f * expf((scores[ci] - max_rem) * inv_sigma * inv_tau) * inv_se;
                const float wj = fminf(pj, p_cap);
                cdf += wj;
                if (cdf >= next_tau) {
                    const float pi_j = fminf(1.0f, fmaxf((float) r_tail * wj / fmaxf(sum_w_cap, 1e-12f), 1e-6f));
                    d_sel_pages[(size_t) h * FOLD_MAX_K + total_sel] = cand_map ? cand_map[ci] : ci;
                    d_sel_delta[(size_t) h * FOLD_MAX_K + total_sel] = -logf(pi_j);
                    ++total_sel;
                    ++drawn;
                    next_tau += step;
                }
            }
        }
        d_k_eff[h] = total_sel;
    }
}

// ============================================================================
// 5b. Block-Sparse Prefill Radar
//     - XAttention exact unaveraged strided query probes (up to 16 probes/chunk,
//       always including tok=0 and tok=nt-1; eliminates query-averaging dilution).
//     - Prism spectral RMS energy calibration (alpha_prism = clamp(sqrt(||q||^2/||q_IR||^2), 1, 2.5)).
//     - Hardware sdot4 scoring with bath-centered K (SageAttn) + variance protection (SpargeAttn).
//     - FlashPrefill V2 64-bin histogram single-pass selection + edge pinning (0, M-2, M-1).
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_prep_q_prefill(
    const void  * __restrict__ d_q,             // post-RoPE query (FP32 or FP16)
    const float * __restrict__ d_rope_freq,     // [rope_dims/2]
    const float * __restrict__ d_ir_mask,       // [d]
    int8_t      * __restrict__ d_pf_q_ir_i8,    // [Hkv, n_qgroups, G, d]
    float       * __restrict__ d_pf_q_ir_scale, // [Hkv, n_qgroups, G]
    float       * __restrict__ d_pf_q_ir_nrm2,  // [Hkv, n_qgroups, G]
    int H, int G, int d, int rope_dims, int pbase, int nt, int n_qgroups, int q_is_f16,
    size_t q_tok_stride, size_t q_hkv_stride
) {
    const int b    = blockIdx.x;
    const int g    = blockIdx.y;
    const int h    = blockIdx.z;
    const int t    = threadIdx.x;
    const int half = rope_dims >> 1;
    const int ri   = (t < half) ? t : (t - half);

    // XAttention exact unaveraged probes: first half strided across [0 .. nt-1] (covers 0),
    // second half densely covering the chunk tail [max(0, nt - 64) .. nt - 1] so questions/instructions
    // at the end of the final prompt chunk always score and retain their needle pages.
    int tok = nt - 1;
    if (n_qgroups > 1) {
        const int n_stride = n_qgroups >> 1;
        const int n_tail   = n_qgroups - n_stride;
        if (b < n_stride) {
            tok = (n_stride <= 1) ? 0 : ((b * (nt - 1)) / n_stride);
        } else {
            const int tb   = b - n_stride;
            const int span = min(nt - 1, 63);
            const int t0   = (nt - 1) - span;
            tok = (n_tail <= 1) ? (nt - 1) : (t0 + (tb * span) / (n_tail - 1));
        }
    }

    __shared__ float s_q[FOLD_MAX_D];
    __shared__ float s_red[4];

    const float  * q_f32 = reinterpret_cast<const float  *>(d_q);
    const __half * q_f16 = reinterpret_cast<const __half *>(d_q);
    const size_t q_off = (size_t) tok * q_tok_stride + (size_t) h * q_hkv_stride + (size_t) g * d + t;
    const float q_post = (t < d) ? (q_is_f16 ? __half2float(q_f16[q_off]) : q_f32[q_off]) : 0.0f;
    if (t < d) s_q[t] = q_post;
    __syncthreads();

    float q_pre = q_post;
    if (t < rope_dims) {
        float sn = 0.0f, cs = 1.0f;
        sincosf((float) (pbase + tok) * d_rope_freq[ri], &sn, &cs);
        const float y0 = s_q[ri];
        const float y1 = s_q[ri + half];
        q_pre = (t < half) ? (y0 * cs + y1 * sn) : (-y0 * sn + y1 * cs);
    }

    // Prism spectral RMS energy calibration: restores full-head query energy when high-freq
    // RoPE dims are masked out by M_IR (reduces identically to 1.0 on NoPE).
    const float q_ir_raw      = (t < d) ? (q_pre * d_ir_mask[t]) : 0.0f;
    const float q_full_nrm2   = block_sum256((t < d) ? (q_pre * q_pre) : 0.0f, s_red);
    const float q_ir_nrm2_raw = block_sum256(q_ir_raw * q_ir_raw, s_red);
    const float alpha_prism   = (q_ir_nrm2_raw > 1e-8f)
        ? fminf(2.5f, fmaxf(1.0f, sqrtf(q_full_nrm2 / q_ir_nrm2_raw)))
        : 1.0f;

    const float q_amax   = block_max256(fabsf(q_ir_raw), s_red);
    const float q_sc_raw = fmaxf(q_amax, 1e-6f) / 127.0f;

    if (t < d) {
        const size_t qg_idx = (size_t) (h * n_qgroups + b) * G + g;
        int qv = __float2int_rn(q_ir_raw / q_sc_raw);
        qv = max(-127, min(127, qv));
        d_pf_q_ir_i8[qg_idx * d + t] = (int8_t) qv;
        if (t == 0) {
            d_pf_q_ir_scale[qg_idx] = q_sc_raw * alpha_prism;
            if (d_pf_q_ir_nrm2) d_pf_q_ir_nrm2[qg_idx] = q_ir_nrm2_raw * alpha_prism * alpha_prism;
        }
    }
}

__global__ void __launch_bounds__(256) k_fold_v4_score_pages_prefill(
    const int8_t * __restrict__ d_pf_q_ir_i8,    // [Hkv, n_qgroups, G, d]
    const float  * __restrict__ d_pf_q_ir_scale, // [Hkv, n_qgroups, G]
    const float  * __restrict__ d_pf_q_ir_nrm2,  // [Hkv, n_qgroups, G]
    const int8_t * __restrict__ d_c_cent_i8,     // [Hkv, max_chunks, 4, d]
    const float  * __restrict__ d_c_scale,       // [Hkv, max_chunks, 4]
    const float  * __restrict__ d_c_spread,      // [Hkv, max_chunks, 4] (nullable)
    float        * __restrict__ d_page_scores,   // [Hkv, max_chunks]
    FoldV4Strides st,
    int G, int d, int M, int n_qgroups, float attn_scale
) {
    const int h     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int ci    = blockIdx.x * 4 + wave;
    const int n_i32 = d >> 2;

    __shared__ int32_t s_q4[FOLD_MAX_G][64];
    __shared__ float   s_qsc[FOLD_MAX_G];
    __shared__ float   s_qnrm2[FOLD_MAX_G];

    const int total_q4 = G * n_i32;
    const int8_t * c_page_i8  = (ci < M) ? (d_c_cent_i8 + (size_t) h * st.c_cent_i8 + (size_t) ci * FOLD_SUBBLOCKS * d) : nullptr;
    const float  * c_page_sc  = (ci < M) ? (d_c_scale   + (size_t) h * st.c_scale   + (size_t) ci * FOLD_SUBBLOCKS) : nullptr;
    const float  * c_page_var = (ci < M && d_c_spread) ? (d_c_spread + (size_t) h * st.c_scale + (size_t) ci * FOLD_SUBBLOCKS) : nullptr;
    const float    a2         = attn_scale * attn_scale;
    const float    inv_a      = (attn_scale > 1e-7f) ? (1.0f / attn_scale) : 0.0f;

    float best = -INFINITY;

    for (int b = 0; b < n_qgroups; ++b) {
        const size_t qg_base = (size_t) (h * n_qgroups + b) * G;
        const int32_t * q4_base = reinterpret_cast<const int32_t *>(d_pf_q_ir_i8 + qg_base * d);
        for (int idx = tid; idx < total_q4; idx += blockDim.x) {
            const int g = idx / n_i32;
            const int j = idx - g * n_i32;
            s_q4[g][j] = q4_base[idx];
        }
        if (tid < G) {
            s_qsc[tid]   = d_pf_q_ir_scale[qg_base + tid];
            s_qnrm2[tid] = d_pf_q_ir_nrm2 ? d_pf_q_ir_nrm2[qg_base + tid] : 0.0f;
        }
        __syncthreads();

        if (ci < M) {
            if (n_i32 <= 32) {
                const int half_sb = lane >> 5;
                const int lane32  = lane & 31;
#pragma unroll
                for (int sb_base = 0; sb_base < FOLD_SUBBLOCKS; sb_base += 2) {
                    const int sb = sb_base + half_sb;
                    const int32_t * c4_ptr = reinterpret_cast<const int32_t *>(c_page_i8 + (size_t) sb * d);
                    const int32_t c4   = (lane32 < n_i32) ? c4_ptr[lane32] : 0;
                    const float   csc  = c_page_sc[sb];
                    const float   cvar = c_page_var ? c_page_var[sb] : 0.0f;
                    for (int g = 0; g < G; ++g) {
                        int32_t acc = (lane32 < n_i32) ? fold_sdot4(c4, s_q4[g][lane32], 0) : 0;
                        acc = fold_sum32_i32(acc);
                        float sc = (float) acc * s_qsc[g] * csc;
                        if (cvar > 0.0f) {
                            const float sig2 = a2 * s_qnrm2[g] * cvar;
                            sc += fminf(0.5f * sig2, 4.0f) * inv_a;
                        }
                        best = fmaxf(best, sc);
                    }
                }
            } else {
#pragma unroll
                for (int sb = 0; sb < FOLD_SUBBLOCKS; ++sb) {
                    const int32_t * c4_ptr = reinterpret_cast<const int32_t *>(c_page_i8 + (size_t) sb * d);
                    const int32_t c4   = (lane < n_i32) ? c4_ptr[lane] : 0;
                    const float   csc  = c_page_sc[sb];
                    const float   cvar = c_page_var ? c_page_var[sb] : 0.0f;
                    for (int g = 0; g < G; ++g) {
                        int32_t acc = (lane < n_i32) ? fold_sdot4(c4, s_q4[g][lane], 0) : 0;
                        acc = fold_sum64_i32(acc);
                        float sc = (float) acc * s_qsc[g] * csc;
                        if (cvar > 0.0f) {
                            const float sig2 = a2 * s_qnrm2[g] * cvar;
                            sc += fminf(0.5f * sig2, 4.0f) * inv_a;
                        }
                        best = fmaxf(best, sc);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (ci < M) {
        if (n_i32 <= 32) best = fmaxf(best, __shfl_xor(best, 32, 64));
        if (lane == 0) {
            d_page_scores[(size_t) h * st.page_sc + ci] = best;
        }
    }
}

__global__ void __launch_bounds__(256) k_fold_v4_select_pages_prefill(
    float   * __restrict__ d_page_scores,  // [Hkv, max_chunks]
    int32_t * __restrict__ d_pf_sel_pages, // [Hkv, FOLD_MAX_PF_K]
    size_t page_sc_stride, int M, int k_pf
) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const float * scores = d_page_scores + (size_t) h * page_sc_stride;
    const int K   = min(M, min(k_pf, FOLD_MAX_PF_K));
    int32_t * out = d_pf_sel_pages + (size_t) h * FOLD_MAX_PF_K;

    if (M <= K) {
        if (tid < K) out[tid] = tid;
        return;
    }

    constexpr int NBINS = 64;
    __shared__ float   s_red[4];
    __shared__ int32_t s_hist[NBINS];
    __shared__ int32_t s_sel[FOLD_MAX_PF_K];
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_bcut;

    // Pin prompt-start page (0) and local-boundary pages (M-2, M-1) when K >= 4.
    const bool pin_edges = (K >= 4);
    const int  n_pin     = pin_edges ? 3 : 0;
    const int  K_rem     = K - n_pin;

    if (tid < NBINS) s_hist[tid] = 0;
    if (tid == 0) {
        if (pin_edges) {
            s_sel[0] = 0;
            s_sel[1] = M - 2;
            s_sel[2] = M - 1;
        }
        s_cnt  = n_pin;
        s_bcut = 0;
    }

    // Pass 1: single coalesced scan for [g_min, g_max] over non-pinned pages.
    float l_min =  INFINITY;
    float l_max = -INFINITY;
    for (int ci = tid; ci < M; ci += blockDim.x) {
        if (pin_edges && (ci == 0 || ci >= M - 2)) continue;
        const float v = scores[ci];
        if (isfinite(v)) {
            l_min = fminf(l_min, v);
            l_max = fmaxf(l_max, v);
        }
    }
    const float g_max    = block_max256(l_max, s_red);
    const float g_min    = -block_max256(-l_min, s_red);
    const float span     = g_max - g_min;
    const float inv_span = (span > 1e-6f) ? ((float) (NBINS - 1) / span) : 0.0f;

    // Pass 2: 64-bin score histogram (FlashPrefill V2 O(M) dynamic cutoff).
    for (int ci = tid; ci < M; ci += blockDim.x) {
        if (pin_edges && (ci == 0 || ci >= M - 2)) continue;
        const float v = scores[ci];
        int bin = 0;
        if (isfinite(v)) {
            bin = (inv_span > 0.0f) ? __float2int_rd((v - g_min) * inv_span) : (NBINS - 1);
            bin = max(0, min(NBINS - 1, bin));
        }
        atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cum  = 0;
        int bcut = 0;
        for (int b = NBINS - 1; b >= 0; --b) {
            cum += s_hist[b];
            if (cum >= K_rem) {
                bcut = b;
                break;
            }
        }
        s_bcut = bcut;
    }
    __syncthreads();

    const int bcut = s_bcut;

    // Pass 3a: collect all pages strictly above cutoff bin.
    for (int ci = tid; ci < M; ci += blockDim.x) {
        if (pin_edges && (ci == 0 || ci >= M - 2)) continue;
        const float v = scores[ci];
        int bin = 0;
        if (isfinite(v)) {
            bin = (inv_span > 0.0f) ? __float2int_rd((v - g_min) * inv_span) : (NBINS - 1);
            bin = max(0, min(NBINS - 1, bin));
        }
        if (bin > bcut) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < K) s_sel[pos] = ci;
        }
    }
    __syncthreads();

    // Pass 3b: fill remaining slots from cutoff bin (newest pages first for recency).
    if (s_cnt < K) {
        for (int ci = M - 1 - tid; ci >= 0; ci -= blockDim.x) {
            if (pin_edges && (ci == 0 || ci >= M - 2)) continue;
            const float v = scores[ci];
            int bin = 0;
            if (isfinite(v)) {
                bin = (inv_span > 0.0f) ? __float2int_rd((v - g_min) * inv_span) : (NBINS - 1);
                bin = max(0, min(NBINS - 1, bin));
            }
            if (bin == bcut) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < K) s_sel[pos] = ci;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        // Insertion sort ascending so cold pages are unpacked in chronological order.
        for (int i = 1; i < K; ++i) {
            const int32_t key = s_sel[i];
            int j = i - 1;
            while (j >= 0 && s_sel[j] > key) {
                s_sel[j + 1] = s_sel[j];
                --j;
            }
            s_sel[j + 1] = key;
        }
        for (int i = 0; i < K; ++i) out[i] = s_sel[i];
    }
}

// ============================================================================
// 5c. Stage-1.5 Exact Cold-Token + Coherent-Pair Pre-RoPE Refinement
//     (coherence-llm v1.4): unpacks ONLY KIVI-3 K on the coarse candidate pool
//     (zero RoPE sincosf, zero V unpack), bath-centers in FP32, and scores
//     (1 - pair_blend) * max_t s_t + pair_blend * max_t 0.5*(s_t + s_{t+1}).
// ============================================================================
template <int G>
__global__ void __launch_bounds__(256) k_fold_v4_refine_s15(
    const float    * __restrict__ d_q_pre_ir,   // [Hkv, G, d] scaled pre-RoPE M_IR query
    const float    * __restrict__ d_mu,         // [Hkv, d] pre-RoPE bath mean
    const uint32_t * __restrict__ d_k_codes,
    const __half   * __restrict__ d_k_low,
    const __half   * __restrict__ d_k_alpha,
    const int32_t  * __restrict__ d_cand_pages, // [Hkv, FOLD_MAX_PF_K]
    float          * __restrict__ d_s15_scores, // [Hkv, FOLD_MAX_PF_K]
    FoldV4Strides st,
    int d, int h32_k_start, int use_h32, float inv_attn_scale, float pair_blend
) {
    const int cand_idx = blockIdx.x;
    const int h        = blockIdx.y;
    const int tid      = threadIdx.x;
    const int key      = tid >> 3; // 0..31
    const int p8       = tid & 7;  // 0..7
    const int words    = fold_kivi3_words(d);
    const int ci       = d_cand_pages[(size_t) h * FOLD_MAX_PF_K + cand_idx];

    __shared__ float    s_q[G][FOLD_MAX_D];
    __shared__ float    s_sc[G][FOLD_CHUNK_SIZE];
    __shared__ float    s_k_low[FOLD_MAX_D];
    __shared__ float    s_k_alpha[FOLD_MAX_D];
    __shared__ uint32_t s_codes[32][FOLD_MAX_WORDS];

    const float * q_base = d_q_pre_ir + (size_t) h * G * d;
    for (int g = 0; g < G; ++g) {
        if (tid < d) {
            float qv = q_base[(size_t) g * d + tid];
            if (use_h32 && tid >= h32_k_start) qv = fold_h32(qv, tid & 31);
            s_q[g][tid] = qv;
        }
    }
    if (tid < d) {
        float mu = d_mu[(size_t) h * d + tid];
        if (use_h32 && tid >= h32_k_start) mu = fold_h32(mu, tid & 31);
        s_k_low[tid]   = __half2float(d_k_low  [(size_t) h * st.k_meta + (size_t) ci * d + tid]) - mu;
        s_k_alpha[tid] = __half2float(d_k_alpha[(size_t) h * st.k_meta + (size_t) ci * d + tid]);
    }
    __syncthreads();

    const uint32_t * k_page = d_k_codes + (size_t) h * st.k_codes + (size_t) ci * FOLD_CHUNK_SIZE * words;
    const int total_w32 = 32 * words;

    for (int step = 0; step < 2; ++step) {
        const int tok0 = step * 32;
        const uint32_t * k_src = k_page + (size_t) tok0 * words;
        for (int idx = tid; idx < total_w32; idx += blockDim.x) {
            const int r = idx / words;
            const int w = idx - r * words;
            s_codes[r][w] = k_src[idx];
        }
        __syncthreads();

        float dot[G];
#pragma unroll
        for (int g = 0; g < G; ++g) dot[g] = 0.0f;

        int wj = 0, bj = p8 * 3;
        for (int j = p8; j < d; j += 8) {
            const uint32_t c = fold_ubfe3(s_codes[key][wj], bj);
            const float kv   = s_k_low[j] + fold_lm3_dequant(c) * s_k_alpha[j];
#pragma unroll
            for (int g = 0; g < G; ++g) dot[g] += s_q[g][j] * kv;
            bj += 24;
            if (bj >= 30) { bj -= 30; ++wj; }
        }

#pragma unroll
        for (int g = 0; g < G; ++g) {
            dot[g] += __shfl_xor(dot[g], 1, 64);
            dot[g] += __shfl_xor(dot[g], 2, 64);
            dot[g] += __shfl_xor(dot[g], 4, 64);
            if (p8 == 0) s_sc[g][tok0 + key] = dot[g];
        }
        __syncthreads();
    }

    if (tid < FOLD_CHUNK_SIZE) {
        float best = -INFINITY;
        const float w1 = 1.0f - pair_blend;
        for (int g = 0; g < G; ++g) {
            const float s0  = s_sc[g][tid];
            const float sc1 = fold_max64(s0);
            const float sp  = (tid < FOLD_CHUNK_SIZE - 1) ? (0.5f * (s0 + s_sc[g][tid + 1])) : -INFINITY;
            const float sc2 = fold_max64(sp);
            best = fmaxf(best, w1 * sc1 + pair_blend * sc2);
        }
        if (tid == 0) {
            d_s15_scores[(size_t) h * FOLD_MAX_PF_K + cand_idx] = best * inv_attn_scale;
        }
    }
}

// ============================================================================
// 6. GQA-shared Split-K Decode (in-place FP16 hot + on-the-fly RoPE KIVI-3 cold)
// ============================================================================
template <int G>
__global__ void __launch_bounds__(256) k_fold_v4_decode_split(
    const float    * __restrict__ d_q_scaled,   // [Hkv, G, d] post-RoPE scaled
    const __half   * __restrict__ d_K,          // post-RoPE FP16 (linear or ring, for hot sinks/tail)
    const __half   * __restrict__ d_V,          // FP16 (linear or ring, for hot sinks/tail)
    const float    * __restrict__ d_rope_freq,  // [rope_dims/2]
    const uint32_t * __restrict__ d_k_codes,
    const __half   * __restrict__ d_k_low,
    const __half   * __restrict__ d_k_alpha,
    const uint32_t * __restrict__ d_v_codes,
    const __half   * __restrict__ d_v_low,
    const __half   * __restrict__ d_v_alpha,
    const int32_t  * __restrict__ d_sel_pages,  // [Hkv, FOLD_MAX_K]
    const float    * __restrict__ d_sel_delta,  // [Hkv, FOLD_MAX_K] (0 or -log(pi_j) for HT tail)
    const int32_t  * __restrict__ d_k_eff,      // [Hkv]
    float          * __restrict__ d_part_acc,   // [Hkv, max_splits, G, d]
    float          * __restrict__ d_part_ml,    // [Hkv, max_splits, G, 2]
    FoldV4Strides st,
    int Hkv, int d, int rope_dims, int S, int cold_end, int n_hot,
    int n_hot_splits, int max_splits, int hot_ring_mask,
    size_t kv_rs, size_t kv_hs, int v2bit, int h32_k_start, int use_h32,
    float cold_k_gain = 1.0f,
    const float * __restrict__ d_rel_tbl = nullptr, int rel_ext = 0, int q_pos = 0
) {
    const int h   = blockIdx.x;
    const int sp  = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int key = tid >> 3;    // 0..31 (32 keys per step)
    const int p8  = tid & 7;     // 0..7  (8 lanes per key)
    const int half    = rope_dims >> 1;
    const int words   = fold_kivi3_words(d);
    const int v_words = v2bit ? fold_v2_words(d) : words;
    const int n_vg    = d / FOLD_V_GROUP_SIZE;

    const int k_eff = d_k_eff[h];
    const size_t ml_base  = ((size_t) h * max_splits + sp) * G * 2;
    const size_t acc_base = ((size_t) h * max_splits + sp) * G * d;

    if (sp >= n_hot_splits + k_eff) {
        if (tid < G) {
            d_part_ml[ml_base + tid * 2 + 0] = -INFINITY;
            d_part_ml[ml_base + tid * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ float    s_q[G][FOLD_MAX_D];          // <= 8 KB
    __shared__ float    s_sc[G][32];                 // <= 1 KB
    __shared__ float    s_m[G];
    __shared__ float    s_l[G];
    __shared__ float    s_rs[G];
    __shared__ float    s_k_low[FOLD_MAX_D];         // 1 KB
    __shared__ float    s_k_alpha[FOLD_MAX_D];       // 1 KB
    __shared__ uint32_t s_codes[32][FOLD_MAX_WORDS]; // 3.3 KB
    __shared__ float    s_v_low[32][FOLD_MAX_VG];    // 1 KB
    __shared__ float    s_v_alpha[32][FOLD_MAX_VG];  // 1 KB

    const bool  is_cold = (sp >= n_hot_splits);
    const float q_gain  = is_cold ? cold_k_gain : 1.0f;
    const float * q_base = d_q_scaled + (size_t) h * G * d;
    for (int g = 0; g < G; ++g) {
        if (tid < d) {
            float qv = q_base[(size_t) g * d + tid] * q_gain;
            if (use_h32 && is_cold && tid >= h32_k_start) {
                qv = fold_h32(qv, tid & 31);
            }
            s_q[g][tid] = qv;
        }
    }
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = 0.0f;

    if (sp < n_hot_splits) {
        // ---- Hot split: read FP16 sinks [0..S-1] and tail [cold_end..n_kv-1] directly ----
        const int idx0 = sp * FOLD_CHUNK_SIZE;
        const int idx1 = min(n_hot, idx0 + FOLD_CHUNK_SIZE);

        for (int base = idx0; base < idx1; base += 32) {
            const int idx   = base + key;
            const bool valid = idx < idx1;
            const int pos   = (idx < S) ? idx : (cold_end + (idx - S));
            const int slot  = (hot_ring_mask && pos >= S) ? (S + ((pos - S) & hot_ring_mask)) : pos;

            float dot[G];
#pragma unroll
            for (int g = 0; g < G; ++g) dot[g] = 0.0f;

            if (valid) {
                const __half * kr = d_K + (size_t) slot * kv_rs + (size_t) h * kv_hs;
                for (int j = p8; j < d; j += 8) {
                    const float kv = __half2float(kr[j]);
#pragma unroll
                    for (int g = 0; g < G; ++g) dot[g] += s_q[g][j] * kv;
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                dot[g] += __shfl_xor(dot[g], 1, 64);
                dot[g] += __shfl_xor(dot[g], 2, 64);
                dot[g] += __shfl_xor(dot[g], 4, 64);
                if (p8 == 0) {
                    const int dist = q_pos - pos;
                    const float rb = (d_rel_tbl && valid && dist >= 0 && dist < rel_ext)
                                   ? d_rel_tbl[((size_t) h * G + g) * rel_ext + dist] : 0.0f;
                    s_sc[g][key] = valid ? (dot[g] + rb) : -INFINITY;
                }
            }
            __syncthreads();

            // Online softmax across the 32 keys in parallel across 8 half-waves (32 lanes per head)
            {
                const int hw = tid >> 5; // 0..7
                const int hl = tid & 31; // 0..31
                for (int g = hw; g < G; g += 8) {
                    const float x = s_sc[g][hl];
                    float mx = x;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
                    const float mo = s_m[g];
                    const float mn = fmaxf(mo, mx);
                    const float e  = (x == -INFINITY) ? 0.0f : expf(x - mn);
                    float sm = e;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor(sm, o, 32);
                    s_sc[g][hl] = e;
                    if (hl == 0) {
                        const float rs = (mo == -INFINITY) ? 0.0f : expf(mo - mn);
                        s_rs[g] = rs;
                        s_m[g]  = mn;
                        s_l[g]  = s_l[g] * rs + sm;
                    }
                }
            }
            __syncthreads();

            const int k_end = min(32, idx1 - base);
            if (tid < d) {
#pragma unroll
                for (int g = 0; g < G; ++g) acc[g] *= s_rs[g];
                for (int k = 0; k < k_end; ++k) {
                    const int id_k = base + k;
                    const int p_k  = (id_k < S) ? id_k : (cold_end + (id_k - S));
                    const int s_k  = (hot_ring_mask && p_k >= S) ? (S + ((p_k - S) & hot_ring_mask)) : p_k;
                    const float vv = __half2float(d_V[(size_t) s_k * kv_rs + (size_t) h * kv_hs + tid]);
#pragma unroll
                    for (int g = 0; g < G; ++g) acc[g] += s_sc[g][k] * vv;
                }
            }
            __syncthreads();
        }
    } else {
        // ---- Cold split: 1 selected KIVI-3 page (64 tokens), pre-RoPE K -> forward RoPE ----
        const int sel_idx    = sp - n_hot_splits;
        const int ci         = d_sel_pages[(size_t) h * FOLD_MAX_K + sel_idx];
        const float ht_delta = d_sel_delta ? d_sel_delta[(size_t) h * FOLD_MAX_K + sel_idx] : 0.0f;
        if (tid < d) {
            s_k_low[tid]   = __half2float(d_k_low  [(size_t) h * st.k_meta + (size_t) ci * d + tid]);
            s_k_alpha[tid] = __half2float(d_k_alpha[(size_t) h * st.k_meta + (size_t) ci * d + tid]);
        }
        __syncthreads();

        const uint32_t * k_page = d_k_codes + (size_t) h * st.k_codes + (size_t) ci * FOLD_CHUNK_SIZE * words;
        const uint32_t * v_page = d_v_codes + (size_t) h * st.v_codes + (size_t) ci * FOLD_CHUNK_SIZE * v_words;
        const __half   * vl_pg  = d_v_low   + (size_t) h * st.v_meta  + (size_t) ci * FOLD_CHUNK_SIZE * n_vg;
        const __half   * va_pg  = d_v_alpha + (size_t) h * st.v_meta  + (size_t) ci * FOLD_CHUNK_SIZE * n_vg;

        const int total_w32   = 32 * words;
        const int total_vw32  = 32 * v_words;
        const int total_vg    = 32 * n_vg;
        const int w_vtid      = v2bit ? (tid >> 4) : (tid / 10);
        const int b_vtid      = v2bit ? ((tid & 15) << 1) : ((tid % 10) * 3);
        const int vg_tid      = tid >> 5;

        // Precompute initial 3-bit word/bit indices once (step +8 dims -> +24 bits mod 30, zero /10 %10 in inner loop)
        const int w1_init = (half + p8) / 10;
        const int b1_init = ((half + p8) - w1_init * 10) * 3;
        const int wj_init = (rope_dims + p8) / 10;
        const int bj_init = ((rope_dims + p8) - wj_init * 10) * 3;

        for (int step = 0; step < 2; ++step) {
            const int tok0 = step * 32;
            const int pos  = S + ci * FOLD_CHUNK_SIZE + tok0 + key;

            // Load 32 tokens' packed K codes into LDS
            const uint32_t * k_src = k_page + (size_t) tok0 * words;
            for (int idx = tid; idx < total_w32; idx += blockDim.x) {
                const int r = idx / words;
                const int w = idx - r * words;
                s_codes[r][w] = k_src[idx];
            }
            __syncthreads();

            float dot[G];
#pragma unroll
            for (int g = 0; g < G; ++g) dot[g] = 0.0f;

            // RoPE-rotated dims [0..rope_dims-1]: each lane owns full pairs (i, i + half)
            {
                int w0 = 0,       b0 = p8 * 3;
                int w1 = w1_init, b1 = b1_init;
                for (int i = p8; i < half; i += 8) {
                    const int i1 = i + half;
                    const uint32_t c0 = fold_ubfe3(s_codes[key][w0], b0);
                    const uint32_t c1 = fold_ubfe3(s_codes[key][w1], b1);
                    const float x0 = s_k_low[i]  + fold_lm3_dequant(c0) * s_k_alpha[i];
                    const float x1 = s_k_low[i1] + fold_lm3_dequant(c1) * s_k_alpha[i1];
                    const float theta = (float) pos * d_rope_freq[i];
                    float sn, cs;
                    sincosf(theta, &sn, &cs);
                    const float y0 = x0 * cs - x1 * sn;
                    const float y1 = x0 * sn + x1 * cs;
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        dot[g] += s_q[g][i] * y0 + s_q[g][i1] * y1;
                    }
                    b0 += 24; if (b0 >= 30) { b0 -= 30; ++w0; }
                    b1 += 24; if (b1 >= 30) { b1 -= 30; ++w1; }
                }
            }

            // Unrotated dims [rope_dims..d-1]
            {
                int wj = wj_init, bj = bj_init;
                for (int j = rope_dims + p8; j < d; j += 8) {
                    const uint32_t c = fold_ubfe3(s_codes[key][wj], bj);
                    const float kv = s_k_low[j] + fold_lm3_dequant(c) * s_k_alpha[j];
#pragma unroll
                    for (int g = 0; g < G; ++g) dot[g] += s_q[g][j] * kv;
                    bj += 24; if (bj >= 30) { bj -= 30; ++wj; }
                }
            }

#pragma unroll
            for (int g = 0; g < G; ++g) {
                dot[g] += __shfl_xor(dot[g], 1, 64);
                dot[g] += __shfl_xor(dot[g], 2, 64);
                dot[g] += __shfl_xor(dot[g], 4, 64);
                if (p8 == 0) {
                    const int dist = q_pos - pos;
                    const float rb = (d_rel_tbl && dist >= 0 && dist < rel_ext)
                                   ? d_rel_tbl[((size_t) h * G + g) * rel_ext + dist] : 0.0f;
                    s_sc[g][key] = dot[g] + ht_delta + rb;
                }
            }
            __syncthreads();

            // Online softmax across the 32 keys in parallel across 8 half-waves
            {
                const int hw = tid >> 5;
                const int hl = tid & 31;
                for (int g = hw; g < G; g += 8) {
                    const float x = s_sc[g][hl];
                    float mx = x;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
                    const float mo = s_m[g];
                    const float mn = fmaxf(mo, mx);
                    const float e  = expf(x - mn);
                    float sm = e;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor(sm, o, 32);
                    s_sc[g][hl] = e;
                    if (hl == 0) {
                        const float rs = (mo == -INFINITY) ? 0.0f : expf(mo - mn);
                        s_rs[g] = rs;
                        s_m[g]  = mn;
                        s_l[g]  = s_l[g] * rs + sm;
                    }
                }
            }
            __syncthreads();

            // Load 32 tokens' packed V codes & per-group scales into LDS
            const uint32_t * v_src = v_page + (size_t) tok0 * v_words;
            for (int idx = tid; idx < total_vw32; idx += blockDim.x) {
                const int r = idx / v_words;
                const int w = idx - r * v_words;
                s_codes[r][w] = v_src[idx];
            }
            const __half * vl_src = vl_pg + (size_t) tok0 * n_vg;
            const __half * va_src = va_pg + (size_t) tok0 * n_vg;
            for (int idx = tid; idx < total_vg; idx += blockDim.x) {
                const int r  = idx / n_vg;
                const int vg = idx - r * n_vg;
                s_v_low[r][vg]   = __half2float(vl_src[idx]);
                s_v_alpha[r][vg] = __half2float(va_src[idx]);
            }
            __syncthreads();

            if (tid < d) {
#pragma unroll
                for (int g = 0; g < G; ++g) acc[g] *= s_rs[g];
                if (v2bit) {
                    for (int k = 0; k < 32; ++k) {
                        const uint32_t c = fold_ubfe2(s_codes[k][w_vtid], b_vtid);
                        const float vv = s_v_low[k][vg_tid] + fold_lm2_dequant(c) * s_v_alpha[k][vg_tid];
#pragma unroll
                        for (int g = 0; g < G; ++g) acc[g] += s_sc[g][k] * vv;
                    }
                } else {
                    for (int k = 0; k < 32; ++k) {
                        const uint32_t c = fold_ubfe3(s_codes[k][w_vtid], b_vtid);
                        const float vv = s_v_low[k][vg_tid] + fold_lm3_dequant(c) * s_v_alpha[k][vg_tid];
#pragma unroll
                        for (int g = 0; g < G; ++g) acc[g] += s_sc[g][k] * vv;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < d) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float out_acc = acc[g];
            if (use_h32 && is_cold) out_acc = fold_h32(out_acc, tid & 31);
            d_part_acc[acc_base + (size_t) g * d + tid] = out_acc;
        }
    }
    if (tid < G) {
        d_part_ml[ml_base + tid * 2 + 0] = s_m[tid];
        d_part_ml[ml_base + tid * 2 + 1] = s_l[tid];
    }
}

// ============================================================================
// 6b. Zero-Drop Value Moment Residual (+ optional 2nd-order diagonal variance)
//     Wave64 zero-barrier loop: each of the 4 waves processes independent
//     pruned pages with fold_sum64 (zero __syncthreads() per page), then
//     merges the 4 waves once at the end.
// ============================================================================
template <int G>
__global__ void __launch_bounds__(256) k_fold_v4_residual_split(
    const float   * __restrict__ d_q_pre_ir,    // [Hkv, G, d] scaled pre-RoPE M_IR query
    const __half  * __restrict__ d_k_low,       // [Hkv, max_chunks, d] per-page pre-RoPE key mean
    const __half  * __restrict__ d_k_alpha,     // [Hkv, max_chunks, d] per-page pre-RoPE key std
    const __half  * __restrict__ d_v_page_mean, // [Hkv, max_chunks, d] per-page value mean
    const int32_t * __restrict__ d_sel_pages,   // [Hkv, FOLD_MAX_K] sorted ascending
    const int32_t * __restrict__ d_k_eff,       // [Hkv]
    float         * __restrict__ d_part_acc,    // [Hkv, max_splits, G, d]
    float         * __restrict__ d_part_ml,     // [Hkv, max_splits, G, 2]
    FoldV4Strides st,
    int d, int M, int n_hot_splits, int max_splits, float res_var_scale,
    int h32_k_start, int use_h32
) {
    const int h     = blockIdx.x;
    const int rp    = blockIdx.y; // 0 .. FOLD_RES_SPLITS - 1
    const int tid   = threadIdx.x;
    const int wave  = tid >> 6;   // 0..3
    const int wl    = tid & 63;   // 0..63
    const int n_vec = d >> 6;     // 1..4 (d is multiple of 64, <= 256)

    const int k_eff = d_k_eff[h];
    const int sp    = n_hot_splits + k_eff + rp;
    const size_t ml_base  = ((size_t) h * max_splits + sp) * G * 2;
    const size_t acc_base = ((size_t) h * max_splits + sp) * G * d;

    __shared__ float   s_q[G][FOLD_MAX_D];
    __shared__ int32_t s_sel[FOLD_MAX_K];
    __shared__ float   s_wm[4][G];
    __shared__ float   s_wl[4][G];
    __shared__ float   s_wacc[4][64];

    const float * q_base = d_q_pre_ir + (size_t) h * G * d;
    for (int g = 0; g < G; ++g) {
        if (tid < d) {
            float qv = q_base[(size_t) g * d + tid];
            if (use_h32 && tid >= h32_k_start) qv = fold_h32(qv, tid & 31);
            s_q[g][tid] = qv;
        }
    }
    if (tid < k_eff) {
        s_sel[tid] = d_sel_pages[(size_t) h * FOLD_MAX_K + tid];
    }
    __syncthreads();

    float m[G];
    float l[G];
    float acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[g][k] = 0.0f;
    }

    const __half * k_mu_h = d_k_low       + (size_t) h * st.k_meta;
    const __half * k_sd_h = d_k_alpha     + (size_t) h * st.k_meta;
    const __half * v_mn_h = d_v_page_mean + (size_t) h * st.k_meta;
    const bool use_var    = (res_var_scale > 0.0f);
    constexpr float kLogPage = 4.1588831f; // logf(64.0f)

    int sel_ptr = 0;
    for (int ci = rp * 4 + wave; ci < M; ci += FOLD_RES_SPLITS * 4) {
        while (sel_ptr < k_eff && s_sel[sel_ptr] < ci) ++sel_ptr;
        if (sel_ptr < k_eff && s_sel[sel_ptr] == ci) {
            ++sel_ptr;
            continue;
        }

        float mu[4], sd[4], vb[4];
        const size_t row = (size_t) ci * d + wl;
        for (int k = 0; k < n_vec; ++k) {
            const size_t off = row + ((size_t) k << 6);
            mu[k] = __half2float(k_mu_h[off]);
            vb[k] = __half2float(v_mn_h[off]);
            if (use_var) sd[k] = __half2float(k_sd_h[off]);
        }

#pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot_mu = 0.0f;
            float dot_v2 = 0.0f;
            for (int k = 0; k < n_vec; ++k) {
                const float qv = s_q[g][wl + (k << 6)];
                dot_mu += qv * mu[k];
                if (use_var) {
                    const float qs = qv * sd[k];
                    dot_v2 += qs * qs;
                }
            }
            dot_mu = fold_sum64(dot_mu);
            float var_term = 0.0f;
            if (use_var) {
                dot_v2 = fold_sum64(dot_v2);
                var_term = fminf(res_var_scale * 0.5f * dot_v2, 2.0f);
            }
            const float logit = kLogPage + dot_mu + var_term;
            const float mn    = fmaxf(m[g], logit);
            const float rs    = (m[g] == -INFINITY) ? 0.0f : expf(m[g] - mn);
            const float w     = expf(logit - mn);
            m[g] = mn;
            l[g] = l[g] * rs + w;
            for (int k = 0; k < n_vec; ++k) {
                acc[g][k] = acc[g][k] * rs + w * vb[k];
            }
        }
    }

    // Merge the 4 independent waves once after the page loop
    if (wl == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            s_wm[wave][g] = m[g];
            s_wl[wave][g] = l[g];
        }
    }
    __syncthreads();

    for (int g = 0; g < G; ++g) {
        float m_tot = fmaxf(fmaxf(s_wm[0][g], s_wm[1][g]), fmaxf(s_wm[2][g], s_wm[3][g]));
        const float w_self = (l[g] > 0.0f && m[g] > -INFINITY) ? expf(m[g] - m_tot) : 0.0f;

        if (tid == 0) {
            float l_tot = 0.0f;
#pragma unroll
            for (int wv = 0; wv < 4; ++wv) {
                if (s_wl[wv][g] > 0.0f && s_wm[wv][g] > -INFINITY) {
                    l_tot += s_wl[wv][g] * expf(s_wm[wv][g] - m_tot);
                }
            }
            d_part_ml[ml_base + g * 2 + 0] = m_tot;
            d_part_ml[ml_base + g * 2 + 1] = l_tot;
        }

        for (int k = 0; k < n_vec; ++k) {
            s_wacc[wave][wl] = w_self * acc[g][k];
            __syncthreads();
            if (wave == 0) {
                const float sum = s_wacc[0][wl] + s_wacc[1][wl] + s_wacc[2][wl] + s_wacc[3][wl];
                d_part_acc[acc_base + (size_t) g * d + wl + (k << 6)] = sum;
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 7. Combine split-K partial outputs & apply optional sigmoid gate
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_combine(
    const float   * __restrict__ d_part_acc, // [Hkv, max_splits, G, d]
    const float   * __restrict__ d_part_ml,  // [Hkv, max_splits, G, 2]
    const int32_t * __restrict__ d_k_eff,    // [Hkv]
    const float   * __restrict__ d_gate,     // [n_head, d] (nullable)
    const float   * __restrict__ d_sink,     // [n_head] learned attention sink logit (nullable)
    float         * __restrict__ d_out,      // [n_head, d]
    int G, int d, int n_hot_splits, int res_splits, int max_splits
) {
    const int qh  = blockIdx.x;
    const int h   = qh / G;
    const int g   = qh - h * G;
    const int tid = threadIdx.x;
    if (tid >= d) return;

    const int n_active = n_hot_splits + d_k_eff[h] + res_splits;
    // Low-register 32-bit pointer stepping (ported from llama.cpp #32741 flash_attn_combine_results)
    const size_t ml_stride  = (size_t) G * 2;
    const size_t acc_stride = (size_t) G * d;
    const float * p_ml  = d_part_ml  + (size_t) h * max_splits * ml_stride  + (size_t) g * 2;
    const float * p_acc = d_part_acc + (size_t) h * max_splits * acc_stride + (size_t) g * d + tid;

    float m_max = d_sink ? d_sink[qh] : -INFINITY;
    for (int sp = 0; sp < n_active; ++sp) {
        const float m = p_ml[(size_t) sp * ml_stride];
        m_max = fmaxf(m_max, m);
    }

    float acc = 0.0f;
    float l_sum = d_sink ? __expf(d_sink[qh] - m_max) : 0.0f;
    for (int sp = 0; sp < n_active; ++sp) {
        const size_t ml_i = (size_t) sp * ml_stride;
        const float m = p_ml[ml_i + 0];
        const float l = p_ml[ml_i + 1];
        if (l > 0.0f && m > -INFINITY) {
            const float w = __expf(m - m_max);
            acc   += w * p_acc[(size_t) sp * acc_stride];
            l_sum += w * l;
        }
    }

    float out = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    if (d_gate) {
        const float gg = d_gate[(size_t) qh * d + tid];
        out *= 1.0f / (1.0f + __expf(-gg));
    }
    d_out[(size_t) qh * d + tid] = out;
}

// ============================================================================
// 8. Fused Lloyd-Max Indexed MQA Decode Tiles (NoPE, full_dim = Hkv * sub_d <= 256)
//    Directly dequantizes hot-ring FP16 + cold Lloyd-Max K/V in registers and
//    writes partials in [n_heads, tiles, full_dim + 2] layout (tile = 32).
// ============================================================================
__global__ void __launch_bounds__(256) k_fold_v4_indexed_mqa_tiles(
    const float    * __restrict__ d_q,         // [n_heads, full_dim]
    const int32_t  * __restrict__ d_positions, // [limit] (nullable -> 0..limit-1)
    const __half   * __restrict__ d_K_hot,
    const __half   * __restrict__ d_V_hot,
    const uint32_t * __restrict__ d_k_codes,
    const __half   * __restrict__ d_k_low,
    const __half   * __restrict__ d_k_alpha,
    const uint32_t * __restrict__ d_v_codes,
    const __half   * __restrict__ d_v_low,
    const __half   * __restrict__ d_v_alpha,
    float          * __restrict__ d_partials,  // [n_heads, gridDim.y, full_dim + 2]
    FoldV4Strides st,
    int sub_d, int full_dim, int S, int cold_end, int limit, int n_kv,
    int hot_ring_mask, size_t hot_rs, size_t hot_hs, int v2bit, int use_h32,
    float cold_k_gain = 1.0f
) {
    __shared__ float s_red[4];
    const int h    = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x;

    const int count = min(limit, n_kv);
    const int lo    = tile * 32;
    const int hi    = min(lo + 32, count);
    if (lo >= hi) return;

    const bool active    = lane < full_dim;
    const float query    = active ? d_q[(size_t) h * full_dim + lane] : 0.0f;
    const float q_cold   = query * cold_k_gain;
    const float query_h  = (use_h32 && active) ? fold_h32(q_cold, lane & 31) : q_cold;
    const float scale    = rsqrtf((float) full_dim);

    const int hf      = active ? (lane / sub_d) : 0;
    const int ts      = active ? (lane - hf * sub_d) : 0;
    const int words   = fold_kivi3_words(sub_d);
    const int v_words = v2bit ? fold_v2_words(sub_d) : words;
    const int n_vg    = sub_d / FOLD_V_GROUP_SIZE;
    const int w_k     = ts / 10;
    const int b_k     = (ts - w_k * 10) * 3;
    const int w_v     = v2bit ? (ts >> 4) : w_k;
    const int b_v     = v2bit ? ((ts & 15) << 1) : b_k;
    const int vg      = ts >> 5;

    const uint32_t * kc_h = d_k_codes + (size_t) hf * st.k_codes;
    const __half   * kl_h = d_k_low   + (size_t) hf * st.k_meta;
    const __half   * ka_h = d_k_alpha + (size_t) hf * st.k_meta;
    const uint32_t * vc_h = d_v_codes + (size_t) hf * st.v_codes;
    const __half   * vl_h = d_v_low   + (size_t) hf * st.v_meta;
    const __half   * va_h = d_v_alpha + (size_t) hf * st.v_meta;
    const size_t hot_off  = (size_t) hf * hot_hs + ts;

    float maximum  = -INFINITY;
    float total    = 0.0f;
    float res_hot  = 0.0f;
    float res_cold = 0.0f;

    for (int i = lo; i < hi; ++i) {
        // Branchless clamped sparse index (llama.cpp #32741)
        const int pos = d_positions ? max(d_positions[i], 0) : i;
        const bool is_hot = (pos < S || pos >= cold_end);
        float kv = 0.0f;
        float vv = 0.0f;
        if (active) {
            if (is_hot) {
                const int slot = (hot_ring_mask && pos >= S) ? (S + ((pos - S) & hot_ring_mask)) : pos;
                const size_t off = (size_t) slot * hot_rs + hot_off;
                kv = __half2float(d_K_hot[off]);
                vv = __half2float(d_V_hot[off]);
            } else {
                const int rel = pos - S;
                const int ci  = rel / FOLD_CHUNK_SIZE;
                const int tok = rel - ci * FOLD_CHUNK_SIZE;
                const size_t row_tok = (size_t) ci * FOLD_CHUNK_SIZE + tok;
                const size_t km_off  = (size_t) ci * sub_d + ts;
                const uint32_t ck    = fold_ubfe3(kc_h[row_tok * words + w_k], b_k);
                kv = __half2float(kl_h[km_off]) + fold_lm3_dequant(ck) * __half2float(ka_h[km_off]);
                const size_t vm_off  = row_tok * n_vg + vg;
                const uint32_t vw    = vc_h[row_tok * v_words + w_v];
                const float vq       = v2bit ? fold_lm2_dequant(fold_ubfe2(vw, b_v))
                                             : fold_lm3_dequant(fold_ubfe3(vw, b_v));
                vv = __half2float(vl_h[vm_off]) + vq * __half2float(va_h[vm_off]);
            }
        }
        const float q_use = is_hot ? query : query_h;
        const float score = block_sum256(q_use * kv, s_red) * scale;
        const float next  = fmaxf(maximum, score);
        const float carry = (maximum == -INFINITY) ? 0.0f : expf(maximum - next);
        const float add   = expf(score - next);
        total = total * carry + add;
        if (active) {
            if (is_hot) {
                res_hot  = res_hot * carry + add * vv;
                res_cold = res_cold * carry;
            } else {
                res_hot  = res_hot * carry;
                res_cold = res_cold * carry + add * vv;
            }
        }
        maximum = next;
    }

    const float result = active ? (res_hot + (use_h32 ? fold_h32(res_cold, lane & 31) : res_cold)) : 0.0f;
    float * out = d_partials + ((size_t) h * gridDim.y + tile) * (full_dim + 2);
    if (active) out[lane] = result;
    if (lane == 0) {
        out[full_dim]     = maximum;
        out[full_dim + 1] = total;
    }
}

} // namespace

// ============================================================================
// FoldKvCache::Impl
// ============================================================================
struct FoldKvCache::Impl {
    FoldKvConfig  cfg{};
    FoldV4Strides st{};
    int    n_head          = 0;
    int    n_head_kv       = 0;
    int    head_dim        = 0;
    int    max_ctx         = 0;
    int    max_splits      = 0;
    int    packed_chunks   = 0;
    int    sel_stride      = 1;
    int    sel_stride_step = 0;
    int    sel_valid_M     = -1;
    int    h32_k_start     = 0;
    int    ht_tail         = 0;
    float  inv_n_ir        = 0.0f;
    size_t alloc_bytes     = 0;
    bool   skip_radar      = false;
    bool   v2bit           = false;
    bool   use_h32          = true;
    bool   use_spread       = true;
    bool   use_residual     = false;
    bool   use_sparse_pf    = true;
    int    pf_k             = 48;
    bool   use_async_ingest = true;
    float  cold_k_gain      = 1.0172f;
    int    s15_k            = 24;
    float  s15_pair_blend   = 0.5f;
    int    device_id        = 0;
    bool   pipe_retained    = false;
    float  res_var_scale    = 0.0f;
    bool   mu_ready        = false;
    bool   ready           = false;

    // Precomputed RoPE frequencies & M_IR mask
    float * d_rope_freq = nullptr; // [rope_dims/2]
    float * d_ir_mask   = nullptr; // [d]
    float * d_mu        = nullptr; // [Hkv, d]

    // Pre-RoPE Lloyd-Max 3-bit K / (3-bit or 2-bit) V cold archive
    uint32_t * d_k_codes     = nullptr;
    __half   * d_k_low       = nullptr;
    __half   * d_k_alpha     = nullptr;
    uint32_t * d_v_codes     = nullptr;
    __half   * d_v_low       = nullptr;
    __half   * d_v_alpha     = nullptr;
    __half   * d_v_page_mean = nullptr; // [Hkv, max_chunks, d] (for zero-drop residual)

    // 16-token sub-block centered M_IR INT8 radar + isotropic variance spread
    int8_t * d_c_cent_i8 = nullptr;
    float  * d_c_scale   = nullptr;
    float  * d_c_spread  = nullptr;

    // Per-decode-step routing & split-K scratch
    float   * d_q_scaled    = nullptr; // [Hkv, G, d]
    float   * d_q_pre_ir    = nullptr; // [Hkv, G, d]
    int8_t  * d_q_ir_i8     = nullptr; // [Hkv, G, d]
    float   * d_q_ir_scale  = nullptr; // [Hkv, G]
    float   * d_q_ir_nrm2   = nullptr; // [Hkv, G]
    float   * d_page_scores = nullptr; // [Hkv, max_chunks]
    int32_t * d_sel_pages   = nullptr; // [Hkv, FOLD_MAX_K]
    float   * d_sel_delta   = nullptr; // [Hkv, FOLD_MAX_K]
    int32_t * d_k_eff       = nullptr; // [Hkv]
    float   * d_part_acc    = nullptr; // [Hkv, max_splits, G, d]
    float   * d_part_ml     = nullptr; // [Hkv, max_splits, G, 2]

    // Block-sparse prefill radar & Stage-1.5 candidate refinement scratch
    int8_t  * d_pf_q_ir_i8    = nullptr; // [Hkv, FOLD_PF_QGROUPS, G, d]
    float   * d_pf_q_ir_scale = nullptr; // [Hkv, FOLD_PF_QGROUPS, G]
    float   * d_pf_q_ir_nrm2  = nullptr; // [Hkv, FOLD_PF_QGROUPS, G]
    int32_t * d_pf_sel_pages  = nullptr; // [Hkv, FOLD_MAX_PF_K]
    float   * d_s15_scores    = nullptr; // [Hkv, FOLD_MAX_PF_K]

    void free_all() {
        auto ff = [](auto *& p) { if (p) { (void) hipFree(p); p = nullptr; } };
        ff(d_rope_freq); ff(d_ir_mask); ff(d_mu);
        ff(d_k_codes); ff(d_k_low); ff(d_k_alpha);
        ff(d_v_codes); ff(d_v_low); ff(d_v_alpha); ff(d_v_page_mean);
        ff(d_c_cent_i8); ff(d_c_scale); ff(d_c_spread);
        ff(d_q_scaled); ff(d_q_pre_ir); ff(d_q_ir_i8); ff(d_q_ir_scale); ff(d_q_ir_nrm2);
        ff(d_page_scores); ff(d_sel_pages); ff(d_sel_delta); ff(d_k_eff);
        ff(d_part_acc); ff(d_part_ml);
        ff(d_pf_q_ir_i8); ff(d_pf_q_ir_scale); ff(d_pf_q_ir_nrm2); ff(d_pf_sel_pages); ff(d_s15_scores);
        packed_chunks = 0;
        sel_stride = 1;
        sel_stride_step = 0;
        sel_valid_M = -1;
        h32_k_start = 0;
        ht_tail = 0;
        inv_n_ir = 0.0f;
        alloc_bytes = 0;
        skip_radar = false;
        v2bit = false;
        use_h32 = true;
        use_spread = true;
        use_residual = false;
        use_sparse_pf = true;
        pf_k = 48;
        use_async_ingest = true;
        cold_k_gain = 1.0172f;
        s15_k = 24;
        s15_pair_blend = 0.5f;
        res_var_scale = 0.0f;
        mu_ready = false;
        ready = false;
    }

    ~Impl() { free_all(); }
};

struct FoldKvIngestPipe {
    hipStream_t stream   = nullptr;
    hipEvent_t  ev_ready = nullptr;
    hipEvent_t  ev_done  = nullptr;
    bool        inited   = false;
    bool        pending  = false;
    int         refcount = 0;

    void retain() { ++refcount; }

    void release() {
        sync_host();
        if (refcount > 0 && --refcount == 0) {
            if (ev_ready) { (void) hipEventDestroy(ev_ready); ev_ready = nullptr; }
            if (ev_done)  { (void) hipEventDestroy(ev_done);  ev_done  = nullptr; }
            if (stream)   { (void) hipStreamDestroy(stream);  stream   = nullptr; }
            inited = false;
        }
    }

    bool ensure(int dev) {
        if (inited) return stream != nullptr;
        inited = true;
        int prev_dev = -1;
        (void) hipGetDevice(&prev_dev);
        if (prev_dev != dev) (void) hipSetDevice(dev);
        const hipError_t e1 = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        const hipError_t e2 = hipEventCreateWithFlags(&ev_ready, hipEventDisableTiming);
        const hipError_t e3 = hipEventCreateWithFlags(&ev_done,  hipEventDisableTiming);
        if (e1 != hipSuccess || e2 != hipSuccess || e3 != hipSuccess) {
            if (stream)   { (void) hipStreamDestroy(stream);  stream   = nullptr; }
            if (ev_ready) { (void) hipEventDestroy(ev_ready); ev_ready = nullptr; }
            if (ev_done)  { (void) hipEventDestroy(ev_done);  ev_done  = nullptr; }
        }
        if (prev_dev >= 0 && prev_dev != dev) (void) hipSetDevice(prev_dev);
        return stream != nullptr;
    }

    void wait_on(hipStream_t caller_stream) {
        if (!pending || !ev_done) return;
        (void) hipStreamWaitEvent(caller_stream, ev_done, 0);
        pending = false;
    }

    void sync_host() {
        if (!pending || !stream) return;
        (void) hipStreamSynchronize(stream);
        pending = false;
    }
};

static constexpr int FOLD_MAX_DEVS = 16;
static FoldKvIngestPipe g_fold_ingest_pipes[FOLD_MAX_DEVS];

static inline int fold_current_dev() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= FOLD_MAX_DEVS) return 0;
    return dev;
}

static inline void resolve_layout(FoldKvLayout l, int Hkv, int d, size_t & rs, size_t & hs) {
    rs = l.row_stride  ? l.row_stride  : (size_t) Hkv * d;
    hs = l.head_stride ? l.head_stride : (size_t) d;
}

FoldKvCache::FoldKvCache() : impl_(new Impl()) {}
FoldKvCache::~FoldKvCache() {
    if (impl_) {
        if (impl_->pipe_retained) {
            g_fold_ingest_pipes[impl_->device_id].release();
            impl_->pipe_retained = false;
        } else {
            g_fold_ingest_pipes[impl_->device_id].sync_host();
        }
        delete impl_;
    }
}

void FoldKvCache::wait_prefill_ingest(hipStream_t stream) {
    g_fold_ingest_pipes[fold_current_dev()].wait_on(stream);
}

size_t FoldKvCache::bytes() const { return impl_->alloc_bytes; }
int    FoldKvCache::packed_chunks() const { return impl_->packed_chunks; }

bool FoldKvCache::init(int n_head, int n_head_kv, int head_dim, int max_ctx,
                       int rope_dims, float rope_base, bool skip_radar) {
    if (impl_->pipe_retained) {
        g_fold_ingest_pipes[impl_->device_id].release();
        impl_->pipe_retained = false;
    } else {
        g_fold_ingest_pipes[impl_->device_id].sync_host();
    }
    impl_->free_all();
    if (n_head_kv <= 0 || head_dim <= 0 || head_dim > FOLD_MAX_D || (head_dim % 64) != 0) return false;
    const int G = n_head / n_head_kv;
    if (!skip_radar && (G <= 0 || G > FOLD_MAX_G || n_head != G * n_head_kv)) return false;

    impl_->n_head     = n_head;
    impl_->n_head_kv  = n_head_kv;
    impl_->head_dim   = head_dim;
    impl_->max_ctx    = max_ctx;
    impl_->skip_radar = skip_radar;

    FoldKvConfig & cfg = impl_->cfg;
    cfg.d             = head_dim;
    cfg.n_query_heads = std::max(1, G);
    cfg.S             = FOLD_HOT_SINK_CAP;
    cfg.C             = FOLD_CHUNK_SIZE;
    cfg.W             = 4;
    cfg.k_min         = 8;
    cfg.k_max         = 16;
    cfg.pr_tau        = 0.7f;
    cfg.pr_gamma      = 1.5f;
    if (const char * e = std::getenv("G9_FOLD_KMIN")) {
        cfg.k_min = std::max(1, std::min(FOLD_MAX_K, std::atoi(e)));
    }
    if (const char * e = std::getenv("G9_FOLD_KMAX")) {
        cfg.k_max = std::max(cfg.k_min, std::min(FOLD_MAX_K, std::atoi(e)));
    }
    if (const char * e = std::getenv("G9_FOLD_PR_TAU")) {
        const float v = std::strtof(e, nullptr);
        if (v > 0.01f) cfg.pr_tau = v;
    }
    impl_->v2bit = (std::getenv("G9_FOLD_V2") && std::atoi(std::getenv("G9_FOLD_V2")) != 0);
    impl_->use_h32 = true;
    if (const char * e = std::getenv("G9_FOLD_H32")) {
        impl_->use_h32 = (std::atoi(e) != 0);
    }
    impl_->use_spread = true;
    if (const char * e = std::getenv("G9_FOLD_SPREAD")) {
        impl_->use_spread = (std::atoi(e) != 0);
    }
    impl_->ht_tail = 0;
    if (const char * e = std::getenv("G9_FOLD_HT_TAIL")) {
        impl_->ht_tail = std::max(0, std::min(8, std::atoi(e)));
    }
    impl_->use_residual = false;
    if (const char * e = std::getenv("G9_FOLD_RESIDUAL")) {
        impl_->use_residual = (std::atoi(e) != 0);
    }
    impl_->res_var_scale = 0.0f;
    if (const char * e = std::getenv("G9_FOLD_RES_VAR")) {
        impl_->res_var_scale = std::max(0.0f, std::min(1.0f, std::strtof(e, nullptr)));
    }
    impl_->sel_stride = 1;
    if (const char * e = std::getenv("G9_FOLD_STRIDE")) {
        impl_->sel_stride = std::max(1, std::min(16, std::atoi(e)));
    }
    impl_->use_sparse_pf = true;
    if (const char * e = std::getenv("G9_FOLD_PF_SPARSE")) {
        impl_->use_sparse_pf = (std::atoi(e) != 0);
    }
    impl_->pf_k = 48;
    if (const char * e = std::getenv("G9_FOLD_PF_K")) {
        impl_->pf_k = std::max(8, std::min(FOLD_MAX_PF_K, std::atoi(e)));
    }
    impl_->use_async_ingest = true;
    if (const char * e = std::getenv("G9_FOLD_ASYNC_INGEST")) {
        impl_->use_async_ingest = (std::atoi(e) != 0);
    }
    impl_->cold_k_gain = 1.0172f;
    if (const char * e = std::getenv("G9_FOLD_COLD_K_GAIN")) {
        const float v = std::strtof(e, nullptr);
        if (v >= 0.5f && v <= 2.0f) impl_->cold_k_gain = v;
    }
    impl_->s15_k = 24;
    if (const char * e = std::getenv("G9_FOLD_S15_K")) {
        impl_->s15_k = std::max(0, std::min(FOLD_MAX_PF_K, std::atoi(e)));
    }
    impl_->s15_pair_blend = 0.5f;
    if (const char * e = std::getenv("G9_FOLD_S15_PAIR")) {
        impl_->s15_pair_blend = std::max(0.0f, std::min(1.0f, std::strtof(e, nullptr)));
    }
    impl_->device_id = fold_current_dev();
    impl_->sel_stride_step = 0;
    impl_->sel_valid_M     = -1;
    cfg.rope_dims     = std::max(0, std::min(head_dim, rope_dims & ~1));
    impl_->h32_k_start = (cfg.rope_dims + 31) & ~31;
    cfg.rope_base     = (rope_base > 0.0f) ? rope_base : 10000.0f;
    cfg.max_chunks    = std::max(16, (max_ctx + FOLD_CHUNK_SIZE - 1) / FOLD_CHUNK_SIZE + 2);

    const int words     = fold_kivi3_words(head_dim);
    const int v_words   = impl_->v2bit ? fold_v2_words(head_dim) : words;
    const int n_vg      = head_dim / FOLD_V_GROUP_SIZE;
    const int max_hot_s = (cfg.S + (cfg.W + 2) * cfg.C + FOLD_CHUNK_SIZE - 1) / FOLD_CHUNK_SIZE;
    const int max_cold_s = std::min(FOLD_MAX_K, cfg.k_max + impl_->ht_tail);
    impl_->max_splits   = max_hot_s + max_cold_s + (impl_->use_residual ? FOLD_RES_SPLITS : 0);

    FoldV4Strides & st = impl_->st;
    st.k_codes   = (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * words;
    st.v_codes   = (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * v_words;
    st.k_meta    = (size_t) cfg.max_chunks * head_dim;
    st.v_meta    = (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * n_vg;
    st.c_cent_i8 = (size_t) cfg.max_chunks * FOLD_SUBBLOCKS * head_dim;
    st.c_scale   = (size_t) cfg.max_chunks * FOLD_SUBBLOCKS;
    st.page_sc   = (size_t) cfg.max_chunks;

    const size_t Hkv = (size_t) n_head_kv;
    const int half   = cfg.rope_dims >> 1;

    size_t total = 0;
    auto alloc = [&](auto *& ptr, size_t nbytes) -> bool {
        if (hipMalloc(&ptr, nbytes) != hipSuccess) return false;
        total += nbytes;
        return true;
    };

    if (!alloc(impl_->d_rope_freq,   (size_t) std::max(1, half) * sizeof(float)) ||
        !alloc(impl_->d_k_codes,     Hkv * st.k_codes   * sizeof(uint32_t)) ||
        !alloc(impl_->d_k_low,       Hkv * st.k_meta    * sizeof(__half)) ||
        !alloc(impl_->d_k_alpha,     Hkv * st.k_meta    * sizeof(__half)) ||
        !alloc(impl_->d_v_codes,     Hkv * st.v_codes   * sizeof(uint32_t)) ||
        !alloc(impl_->d_v_low,       Hkv * st.v_meta    * sizeof(__half)) ||
        !alloc(impl_->d_v_alpha,     Hkv * st.v_meta    * sizeof(__half))) {
        impl_->free_all();
        return false;
    }

    if (!skip_radar) {
        if (!alloc(impl_->d_ir_mask,     (size_t) head_dim * sizeof(float)) ||
            !alloc(impl_->d_mu,          Hkv * head_dim * sizeof(float)) ||
            !alloc(impl_->d_v_page_mean, Hkv * st.k_meta * sizeof(__half)) ||
            !alloc(impl_->d_c_cent_i8,   Hkv * st.c_cent_i8 * sizeof(int8_t)) ||
            !alloc(impl_->d_c_scale,     Hkv * st.c_scale   * sizeof(float)) ||
            (impl_->use_spread && !alloc(impl_->d_c_spread, Hkv * st.c_scale * sizeof(float))) ||
            !alloc(impl_->d_q_scaled,    Hkv * G * head_dim * sizeof(float)) ||
            !alloc(impl_->d_q_pre_ir,    Hkv * G * head_dim * sizeof(float)) ||
            !alloc(impl_->d_q_ir_i8,     Hkv * G * head_dim * sizeof(int8_t)) ||
            !alloc(impl_->d_q_ir_scale,  Hkv * G * sizeof(float)) ||
            !alloc(impl_->d_q_ir_nrm2,   Hkv * G * sizeof(float)) ||
            !alloc(impl_->d_page_scores, Hkv * st.page_sc * sizeof(float)) ||
            !alloc(impl_->d_sel_pages,   Hkv * FOLD_MAX_K * sizeof(int32_t)) ||
            !alloc(impl_->d_sel_delta,   Hkv * FOLD_MAX_K * sizeof(float)) ||
            !alloc(impl_->d_k_eff,       Hkv * sizeof(int32_t)) ||
            !alloc(impl_->d_part_acc,      Hkv * impl_->max_splits * G * head_dim * sizeof(float)) ||
            !alloc(impl_->d_part_ml,       Hkv * impl_->max_splits * G * 2 * sizeof(float)) ||
            !alloc(impl_->d_pf_q_ir_i8,    Hkv * FOLD_PF_QGROUPS * G * head_dim * sizeof(int8_t)) ||
            !alloc(impl_->d_pf_q_ir_scale, Hkv * FOLD_PF_QGROUPS * G * sizeof(float)) ||
            !alloc(impl_->d_pf_q_ir_nrm2,  Hkv * FOLD_PF_QGROUPS * G * sizeof(float)) ||
            !alloc(impl_->d_pf_sel_pages,  Hkv * FOLD_MAX_PF_K * sizeof(int32_t)) ||
            !alloc(impl_->d_s15_scores,    Hkv * FOLD_MAX_PF_K * sizeof(float))) {
            impl_->free_all();
            return false;
        }
    }

    // Build RoPE frequencies and RoPE-invariant subspace mask M_IR:
    // I = { j < d_r/2 : theta_j * (B - 1) < pi/2 }, M_IR = I U (I + d_r/2) U [d_r, d_h).
    std::vector<float> h_freq(std::max(1, half), 0.0f);
    std::vector<float> h_mask(head_dim, 1.0f);
    const float theta_scale = (cfg.rope_dims > 0) ? powf(cfg.rope_base, -2.0f / (float) cfg.rope_dims) : 0.0f;
    int n_ir_dims = head_dim;
    for (int i = 0; i < half; ++i) {
        const float f = powf(theta_scale, (float) i);
        h_freq[i] = f;
        if (f * (float) (FOLD_CHUNK_SIZE - 1) >= 1.57079632679f) {
            h_mask[i]        = 0.0f;
            h_mask[i + half] = 0.0f;
            n_ir_dims -= 2;
        }
    }
    if (n_ir_dims <= 0) {
        std::fill(h_mask.begin(), h_mask.end(), 1.0f);
        n_ir_dims = head_dim;
    }
    impl_->inv_n_ir = 1.0f / (float) std::max(1, n_ir_dims);

    auto ok = [](hipError_t e) { return e == hipSuccess; };
    if (!ok(hipMemcpy(impl_->d_rope_freq, h_freq.data(), h_freq.size() * sizeof(float), hipMemcpyHostToDevice))) {
        impl_->free_all();
        return false;
    }
    if (!skip_radar) {
        if (!ok(hipMemcpy(impl_->d_ir_mask, h_mask.data(), h_mask.size() * sizeof(float), hipMemcpyHostToDevice)) ||
            !ok(hipMemset(impl_->d_mu, 0, Hkv * head_dim * sizeof(float)))) {
            impl_->free_all();
            return false;
        }
    }

    impl_->alloc_bytes = total;
    impl_->ready = true;
    g_fold_ingest_pipes[impl_->device_id].retain();
    impl_->pipe_retained = true;
    return true;
}

void FoldKvCache::reset() {
    if (!impl_->ready) return;
    g_fold_ingest_pipes[impl_->device_id].sync_host();
    impl_->packed_chunks   = 0;
    impl_->sel_stride_step = 0;
    impl_->sel_valid_M     = -1;
    impl_->mu_ready        = false;
}

void FoldKvCache::ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream,
                         bool is_ring, FoldKvLayout layout) {
    if (!impl_->ready) return;
    g_fold_ingest_pipes[impl_->device_id].wait_on(stream);
    const FoldKvConfig & cfg = impl_->cfg;
    const int d   = impl_->head_dim;
    const int Hkv = impl_->n_head_kv;
    const int s   = std::min(cfg.S, n_kv);
    const int M   = std::max(0, ((n_kv - s + cfg.C - 1) / cfg.C) - cfg.W);
    const int target_chunks = std::min(M, cfg.max_chunks);
    const int ring_mask = is_ring ? (FOLD_HOT_RING_LEN - 1) : 0;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    if (target_chunks < impl_->packed_chunks) {
        reset();
    }
    if (impl_->packed_chunks >= target_chunks) return;

    const int start_ci = impl_->packed_chunks;
    const int num_new  = target_chunks - start_ci;

    if (!impl_->skip_radar && !impl_->mu_ready) {
        const int n_calib = std::min(target_chunks, 64);
        hipLaunchKernelGGL(
            k_fold_v4_init_mu, dim3(Hkv), dim3(256), 0, stream,
            d_K, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
            Hkv, d, cfg.rope_dims, s, n_calib, ring_mask, kv_rs, kv_hs
        );
        impl_->mu_ready = true;
    }

    hipLaunchKernelGGL(
        k_fold_v4_pack_batch, dim3(num_new, Hkv), dim3(256), 0, stream,
        d_K, d_V, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha, impl_->d_v_page_mean,
        impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->st,
        Hkv, d, cfg.rope_dims, s, start_ci, ring_mask,
        kv_rs, kv_hs, impl_->skip_radar ? 1 : 0, impl_->v2bit ? 1 : 0,
        impl_->h32_k_start, impl_->use_h32 ? 1 : 0, impl_->inv_n_ir, 0
    );

    impl_->packed_chunks = target_chunks;
}

void FoldKvCache::materialize_prefill(__half * d_K_lin, __half * d_V_lin,
                                      const __half * d_K_hot, const __half * d_V_hot,
                                      int pbase, hipStream_t stream,
                                      FoldKvLayout lin_layout, FoldKvLayout hot_layout) {
    if (!impl_->ready || pbase <= 0) return;
    g_fold_ingest_pipes[impl_->device_id].wait_on(stream);
    const FoldKvConfig & cfg = impl_->cfg;
    const int d   = impl_->head_dim;
    const int Hkv = impl_->n_head_kv;
    const int s   = std::min(cfg.S, pbase);
    const int n_cold = impl_->packed_chunks;
    size_t lin_rs, lin_hs, hot_rs, hot_hs;
    resolve_layout(lin_layout, Hkv, d, lin_rs, lin_hs);
    resolve_layout(hot_layout, Hkv, d, hot_rs, hot_hs);

    if (n_cold > 0) {
        hipLaunchKernelGGL(
            k_fold_v4_unpack_cold, dim3(n_cold, Hkv), dim3(256), 0, stream,
            impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
            impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
            impl_->d_rope_freq, d_K_lin, d_V_lin, impl_->st,
            Hkv, d, cfg.rope_dims, s, lin_rs, lin_hs, impl_->v2bit ? 1 : 0,
            impl_->h32_k_start, impl_->use_h32 ? 1 : 0,
            (const int32_t *) nullptr, 0, impl_->cold_k_gain
        );
    }

    const int cold_end = s + n_cold * cfg.C;
    const int tail_n   = std::max(0, pbase - cold_end);
    const int n_hot    = s + tail_n;
    if (n_hot > 0) {
        hipLaunchKernelGGL(
            k_fold_v4_copy_hot_to_lin, dim3(n_hot, Hkv), dim3(256), 0, stream,
            d_K_hot, d_V_hot, d_K_lin, d_V_lin,
            Hkv, d, s, cold_end, n_hot, hot_rs, hot_hs, lin_rs, lin_hs, -1
        );
    }
}

int FoldKvCache::materialize_sparse_prefill(const void * d_q, bool q_is_f16,
                                            __half * d_K_lin, __half * d_V_lin,
                                            const __half * d_K_hot, const __half * d_V_hot,
                                            int pbase, int nt, float attn_scale, hipStream_t stream,
                                            FoldKvLayout lin_layout, FoldKvLayout hot_layout,
                                            size_t q_tok_stride, size_t q_hkv_stride,
                                            bool strict_causal) {
    if (!impl_->ready || pbase <= 0) return pbase;
    g_fold_ingest_pipes[impl_->device_id].wait_on(stream);
    const FoldKvConfig & cfg = impl_->cfg;
    const int d   = impl_->head_dim;
    const int G   = cfg.n_query_heads;
    const int H   = impl_->n_head;
    const int Hkv = impl_->n_head_kv;
    const int s   = std::min(cfg.S, pbase);
    const int M   = impl_->packed_chunks;
    const int cold_end         = s + M * cfg.C;
    const int tail_n           = std::max(0, pbase - cold_end);
    static const bool pf_k_fixed    = std::getenv("G9_FOLD_PF_K_FIXED") && std::atoi(std::getenv("G9_FOLD_PF_K_FIXED")) != 0;
    static const bool pf_mean_sum   = std::getenv("G9_FOLD_PF_MEAN_SUM") && std::atoi(std::getenv("G9_FOLD_PF_MEAN_SUM")) != 0;
    static const bool pf_causal     = std::getenv("G9_FOLD_CAUSAL") && std::atoi(std::getenv("G9_FOLD_CAUSAL")) != 0;
    const int k_pf             = pf_k_fixed ? impl_->pf_k
                                            : std::min(FOLD_MAX_PF_K, std::max(impl_->pf_k, (M + 2) / 3));
    const int n_sum            = (pf_mean_sum && M > k_pf && impl_->d_v_page_mean) ? std::min(cfg.C, M - k_pf) : 0;
    const int summary_base     = s + k_pf * cfg.C;
    const int sparse_tail_base = summary_base + n_sum;
    const int n_sparse_prefix  = sparse_tail_base + tail_n;

    if (strict_causal || pf_causal || !impl_->use_sparse_pf || impl_->skip_radar || !d_q || nt <= 0 ||
        M <= k_pf || (n_sparse_prefix + nt) > pbase) {
        materialize_prefill(d_K_lin, d_V_lin, d_K_hot, d_V_hot, pbase, stream, lin_layout, hot_layout);
        return pbase;
    }

    size_t lin_rs, lin_hs, hot_rs, hot_hs;
    resolve_layout(lin_layout, Hkv, d, lin_rs, lin_hs);
    resolve_layout(hot_layout, Hkv, d, hot_rs, hot_hs);

    static bool s_logged_pf = false;
    if (!s_logged_pf) {
        s_logged_pf = true;
        fprintf(stderr, "fold_kv: active block-sparse prefill (pbase=%d -> %d, cold_pages=%d -> k_pf=%d + %d mean_sum, nt=%d, d=%d, G=%d, Hkv=%d)\n",
                pbase, n_sparse_prefix, M, k_pf, n_sum, nt, d, G, Hkv);
    }

    const int n_qgroups = std::max(1, std::min(FOLD_PF_QGROUPS, nt));
    const size_t q_ts = q_tok_stride ? q_tok_stride : (size_t) H * d;
    const size_t q_hs = q_hkv_stride ? q_hkv_stride : (size_t) G * d;

    // 1. Extract XAttention unaveraged strided probes + Prism spectral RMS energy calibration
    hipLaunchKernelGGL(
        k_fold_v4_prep_q_prefill, dim3(n_qgroups, G, Hkv), dim3(256), 0, stream,
        d_q, impl_->d_rope_freq, impl_->d_ir_mask,
        impl_->d_pf_q_ir_i8, impl_->d_pf_q_ir_scale, impl_->d_pf_q_ir_nrm2,
        H, G, d, cfg.rope_dims, pbase, nt, n_qgroups, q_is_f16 ? 1 : 0,
        q_ts, q_hs
    );

    // 2. Hardware sdot4 radar scoring over all M cold pages (bath-centered K + variance protection)
    hipLaunchKernelGGL(
        k_fold_v4_score_pages_prefill, dim3((M + 3) / 4, Hkv), dim3(256), 0, stream,
        impl_->d_pf_q_ir_i8, impl_->d_pf_q_ir_scale, impl_->d_pf_q_ir_nrm2,
        impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->d_page_scores,
        impl_->st, G, d, M, n_qgroups, attn_scale
    );

    // 3. FlashPrefill V2 64-bin histogram single-pass selection + edge pinning (sorted ascending)
    hipLaunchKernelGGL(
        k_fold_v4_select_pages_prefill, dim3(Hkv), dim3(256), 0, stream,
        impl_->d_page_scores, impl_->d_pf_sel_pages, impl_->st.page_sc, M, k_pf
    );

    // 4. Unpack ONLY the k_pf selected cold pages into [S .. S + k_pf*64 - 1]
    hipLaunchKernelGGL(
        k_fold_v4_unpack_cold, dim3(k_pf, Hkv), dim3(256), 0, stream,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        impl_->d_rope_freq, d_K_lin, d_V_lin, impl_->st,
        Hkv, d, cfg.rope_dims, s, lin_rs, lin_hs, impl_->v2bit ? 1 : 0,
        impl_->h32_k_start, impl_->use_h32 ? 1 : 0,
        impl_->d_pf_sel_pages, FOLD_MAX_PF_K, impl_->cold_k_gain
    );

    // 4b. FlashPrefill V2 zero-order mean-correction summary page for unselected cold pages
    if (n_sum > 0) {
        hipLaunchKernelGGL(
            k_fold_v4_pack_pf_mean_summary, dim3(n_sum, Hkv), dim3(256), 0, stream,
            impl_->d_k_low, impl_->d_v_page_mean, impl_->d_rope_freq, impl_->d_pf_sel_pages,
            d_K_lin, d_V_lin, impl_->st,
            Hkv, d, cfg.rope_dims, s, M, k_pf, n_sum, summary_base,
            lin_rs, lin_hs, impl_->h32_k_start, impl_->use_h32 ? 1 : 0, impl_->cold_k_gain
        );
    }

    // 5. Copy hot sinks [0..S-1] and hot tail [cold_end..pbase-1] -> [sparse_tail_base..n_sparse_prefix-1]
    const int n_hot = s + tail_n;
    if (n_hot > 0) {
        hipLaunchKernelGGL(
            k_fold_v4_copy_hot_to_lin, dim3(n_hot, Hkv), dim3(256), 0, stream,
            d_K_hot, d_V_hot, d_K_lin, d_V_lin,
            Hkv, d, s, cold_end, n_hot, hot_rs, hot_hs, lin_rs, lin_hs, sparse_tail_base
        );
    }

    // 6. Copy newly projected chunk [pbase..pbase+nt-1] -> [n_sparse_prefix..n_sparse_prefix+nt-1]
    hipLaunchKernelGGL(
        k_fold_v4_copy_lin_to_lin, dim3(nt, Hkv), dim3(256), 0, stream,
        d_K_lin, d_V_lin, Hkv, d, pbase, n_sparse_prefix, nt, lin_rs, lin_hs
    );

    return n_sparse_prefix;
}

void FoldKvCache::ingest_prefill(const __half * d_K_lin, const __half * d_V_lin,
                                 __half * d_K_hot, __half * d_V_hot,
                                 int pbase, int nt, hipStream_t stream,
                                 FoldKvLayout lin_layout, FoldKvLayout hot_layout,
                                 int sparse_prefix) {
    if (!impl_->ready || nt <= 0) return;
    const FoldKvConfig & cfg = impl_->cfg;
    const int d    = impl_->head_dim;
    const int Hkv  = impl_->n_head_kv;
    const int n_kv = pbase + nt;
    size_t lin_rs, lin_hs, hot_rs, hot_hs;
    resolve_layout(lin_layout, Hkv, d, lin_rs, lin_hs);
    resolve_layout(hot_layout, Hkv, d, hot_rs, hot_hs);

    FoldKvIngestPipe & pipe = g_fold_ingest_pipes[impl_->device_id];
    const bool do_async = impl_->use_async_ingest && pipe.ensure(impl_->device_id);
    hipStream_t work_stream = stream;
    if (do_async) {
        (void) hipEventRecord(pipe.ev_ready, stream);
        (void) hipStreamWaitEvent(pipe.stream, pipe.ev_ready, 0);
        work_stream = pipe.stream;
    }

    // 1. Pack any newly aged-out cold pages from linear prefill scratch into KIVI-3
    const int s             = std::min(cfg.S, n_kv);
    const int M_new         = std::max(0, ((n_kv - s + cfg.C - 1) / cfg.C) - cfg.W);
    const int target_chunks = std::min(M_new, cfg.max_chunks);
    if (target_chunks < impl_->packed_chunks) {
        impl_->packed_chunks   = 0;
        impl_->sel_stride_step = 0;
        impl_->sel_valid_M     = -1;
        impl_->mu_ready        = false;
    }
    if (impl_->packed_chunks < target_chunks) {
        const int start_ci = impl_->packed_chunks;
        const int num_new  = target_chunks - start_ci;
        int src_pos_bias   = 0;
        if (sparse_prefix >= 0 && sparse_prefix < pbase) {
            const int cold_end_old     = s + start_ci * cfg.C;
            const int tail_n_old       = std::max(0, pbase - cold_end_old);
            const int sparse_tail_base = sparse_prefix - tail_n_old;
            src_pos_bias               = sparse_tail_base - cold_end_old;
        }
        if (!impl_->skip_radar && !impl_->mu_ready) {
            const int n_calib = std::min(target_chunks, 64);
            hipLaunchKernelGGL(
                k_fold_v4_init_mu, dim3(Hkv), dim3(256), 0, work_stream,
                d_K_lin, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
                Hkv, d, cfg.rope_dims, s, n_calib, 0, lin_rs, lin_hs
            );
            impl_->mu_ready = true;
        }
        hipLaunchKernelGGL(
            k_fold_v4_pack_batch, dim3(num_new, Hkv), dim3(256), 0, work_stream,
            d_K_lin, d_V_lin, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
            impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
            impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha, impl_->d_v_page_mean,
            impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->st,
            Hkv, d, cfg.rope_dims, s, start_ci, 0,
            lin_rs, lin_hs, impl_->skip_radar ? 1 : 0, impl_->v2bit ? 1 : 0,
            impl_->h32_k_start, impl_->use_h32 ? 1 : 0, impl_->inv_n_ir, src_pos_bias
        );
        impl_->packed_chunks = target_chunks;
    }

    // 2. Copy newly written tokens into compact FP16 hot ring buffer
    if (n_kv <= FOLD_HOT_RING_CAP) {
        hipLaunchKernelGGL(
            k_fold_v4_copy_lin_to_hot, dim3(nt, Hkv), dim3(256), 0, work_stream,
            d_K_lin, d_V_lin, d_K_hot, d_V_hot,
            Hkv, d, cfg.S, pbase, nt, lin_rs, lin_hs, hot_rs, hot_hs
        );
    } else {
        if (pbase < cfg.S) {
            const int n_sink = std::min(cfg.S, n_kv) - pbase;
            if (n_sink > 0) {
                hipLaunchKernelGGL(
                    k_fold_v4_copy_lin_to_hot, dim3(n_sink, Hkv), dim3(256), 0, work_stream,
                    d_K_lin, d_V_lin, d_K_hot, d_V_hot,
                    Hkv, d, cfg.S, pbase, n_sink, lin_rs, lin_hs, hot_rs, hot_hs
                );
            }
        }
        const int cold_end  = cfg.S + impl_->packed_chunks * cfg.C;
        const int tail_from = std::max(pbase, cold_end);
        const int tail_cnt  = n_kv - tail_from;
        if (tail_cnt > 0) {
            hipLaunchKernelGGL(
                k_fold_v4_copy_lin_to_hot, dim3(tail_cnt, Hkv), dim3(256), 0, work_stream,
                d_K_lin, d_V_lin, d_K_hot, d_V_hot,
                Hkv, d, cfg.S, tail_from, tail_cnt, lin_rs, lin_hs, hot_rs, hot_hs
            );
        }
    }

    if (do_async) {
        (void) hipEventRecord(pipe.ev_done, pipe.stream);
        pipe.pending = true;
    }
}

void FoldKvCache::gather_kv(const int32_t * d_positions, int n_pos,
                            const __half * d_K_hot, const __half * d_V_hot,
                            __half * d_K_out, __half * d_V_out,
                            int n_kv, hipStream_t stream,
                            bool is_ring, FoldKvLayout hot_layout) {
    if (!impl_->ready || n_pos <= 0) return;
    g_fold_ingest_pipes[impl_->device_id].wait_on(stream);
    const FoldKvConfig & cfg = impl_->cfg;
    const int d         = impl_->head_dim;
    const int Hkv       = impl_->n_head_kv;
    const int s         = std::min(cfg.S, n_kv);
    const int cold_end  = s + impl_->packed_chunks * cfg.C;
    const int ring_mask = is_ring ? (FOLD_HOT_RING_LEN - 1) : 0;
    size_t hot_rs, hot_hs;
    resolve_layout(hot_layout, Hkv, d, hot_rs, hot_hs);

    if (impl_->packed_chunks > 0) {
        static bool s_logged_gather = false;
        if (!s_logged_gather) {
            s_logged_gather = true;
            fprintf(stderr, "fold_kv: active decode (v4.1 gather_kv, n_kv=%d, cold_pages=%d, n_pos=%d, d=%d, n_kv_heads=%d, ring=%d)\n",
                    n_kv, impl_->packed_chunks, n_pos, d, Hkv, is_ring ? 1 : 0);
        }
    }

    hipLaunchKernelGGL(
        k_fold_v4_gather_kv, dim3(n_pos, Hkv), dim3(256), 0, stream,
        d_positions, d_K_hot, d_V_hot,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        impl_->d_rope_freq, d_K_out, d_V_out, impl_->st,
        Hkv, d, cfg.rope_dims, s, cold_end, n_pos,
        ring_mask, hot_rs, hot_hs, impl_->v2bit ? 1 : 0,
        impl_->h32_k_start, impl_->use_h32 ? 1 : 0, impl_->cold_k_gain
    );
}

void FoldKvCache::pack_pages_range(const __half * d_K_ring, const __half * d_V_ring,
                                   int start_pos, int n_rows, int ring_offset, hipStream_t stream,
                                   FoldKvLayout layout) {
    if (!impl_->ready || n_rows <= 0) return;
    const FoldKvConfig & cfg = impl_->cfg;
    const int d        = impl_->head_dim;
    const int Hkv      = impl_->n_head_kv;
    const int start_ci = start_pos / FOLD_CHUNK_SIZE;
    const int num_new  = n_rows / FOLD_CHUNK_SIZE;
    if (num_new <= 0 || start_ci + num_new > cfg.max_chunks) return;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    hipLaunchKernelGGL(
        k_fold_v4_pack_batch, dim3(num_new, Hkv), dim3(256), 0, stream,
        d_K_ring, d_V_ring, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha, impl_->d_v_page_mean,
        impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->st,
        Hkv, d, cfg.rope_dims, 0, start_ci, 0,
        kv_rs, kv_hs, 1, impl_->v2bit ? 1 : 0,
        impl_->h32_k_start, impl_->use_h32 ? 1 : 0, impl_->inv_n_ir,
        ring_offset - start_pos
    );
    impl_->packed_chunks = std::max(impl_->packed_chunks, start_ci + num_new);
}

void FoldKvCache::unpack_pages_range(__half * d_K_dst, __half * d_V_dst,
                                     int start_pos, int n_rows, hipStream_t stream,
                                     FoldKvLayout layout) {
    if (!impl_->ready || n_rows <= 0) return;
    const FoldKvConfig & cfg = impl_->cfg;
    const int d        = impl_->head_dim;
    const int Hkv      = impl_->n_head_kv;
    const int start_ci = start_pos / FOLD_CHUNK_SIZE;
    const int n_pages  = n_rows / FOLD_CHUNK_SIZE;
    if (n_pages <= 0 || start_ci + n_pages > cfg.max_chunks) return;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    hipLaunchKernelGGL(
        k_fold_v4_unpack_cold, dim3(n_pages, Hkv), dim3(256), 0, stream,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        impl_->d_rope_freq, d_K_dst, d_V_dst, impl_->st,
        Hkv, d, cfg.rope_dims, 0, kv_rs, kv_hs, impl_->v2bit ? 1 : 0,
        impl_->h32_k_start, impl_->use_h32 ? 1 : 0,
        (const int32_t *) nullptr, 0, impl_->cold_k_gain, start_ci
    );
    impl_->packed_chunks = std::min(impl_->packed_chunks, start_ci);
}

void FoldKvCache::unpack_qsa_blocks(__half * d_K_cache, __half * d_V_cache,
                                    const int32_t * d_st, const int32_t * d_miss,
                                    int MM, int Wb, int P, int max_blocks, hipStream_t stream,
                                    FoldKvLayout layout) {
    if (!impl_->ready || max_blocks <= 0) return;
    const FoldKvConfig & cfg = impl_->cfg;
    const int d   = impl_->head_dim;
    const int Hkv = impl_->n_head_kv;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    hipLaunchKernelGGL(
        k_fold_v4_unpack_qsa_blocks, dim3(std::min(max_blocks, 240), Hkv), dim3(256), 0, stream,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        impl_->d_rope_freq, d_K_cache, d_V_cache, d_st, d_miss, impl_->st,
        Hkv, d, cfg.rope_dims, MM, Wb, P, kv_rs, kv_hs, impl_->v2bit ? 1 : 0,
        impl_->h32_k_start, impl_->use_h32 ? 1 : 0, impl_->cold_k_gain
    );
}

bool FoldKvCache::indexed_mqa_decode(const float * d_q, const int32_t * d_positions,
                                     const __half * d_K_hot, const __half * d_V_hot,
                                     float * d_partials, int n_heads, int full_dim,
                                     int limit, int n_kv, hipStream_t stream,
                                     bool is_ring, FoldKvLayout hot_layout) {
    if (!impl_->ready || n_heads <= 0 || limit <= 0 || n_kv <= 0) return false;
    g_fold_ingest_pipes[impl_->device_id].wait_on(stream);
    const FoldKvConfig & cfg = impl_->cfg;
    const int sub_d = impl_->head_dim;
    const int Hkv   = impl_->n_head_kv;
    if (cfg.rope_dims != 0 || full_dim <= 0 || full_dim > FOLD_MAX_D || Hkv * sub_d != full_dim) {
        return false;
    }

    const int s         = std::min(cfg.S, n_kv);
    const int cold_end  = s + impl_->packed_chunks * cfg.C;
    const int ring_mask = is_ring ? (FOLD_HOT_RING_LEN - 1) : 0;
    const int tiles     = (limit + 31) / 32;
    size_t hot_rs, hot_hs;
    resolve_layout(hot_layout, Hkv, sub_d, hot_rs, hot_hs);

    if (impl_->packed_chunks > 0) {
        static bool s_logged_mqa = false;
        if (!s_logged_mqa) {
            s_logged_mqa = true;
            fprintf(stderr, "fold_kv: active decode (v4.4 fused indexed_mqa, n_kv=%d, cold_pages=%d, limit=%d, full_dim=%d, n_heads=%d, v=%db, h32=%d, k_gain=%.4f, ring=%d)\n",
                    n_kv, impl_->packed_chunks, limit, full_dim, n_heads, impl_->v2bit ? 2 : 3, impl_->use_h32 ? 1 : 0, impl_->cold_k_gain, is_ring ? 1 : 0);
        }
    }

    hipLaunchKernelGGL(
        k_fold_v4_indexed_mqa_tiles, dim3(n_heads, tiles), dim3(256), 0, stream,
        d_q, d_positions, d_K_hot, d_V_hot,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        d_partials, impl_->st,
        sub_d, full_dim, s, cold_end, limit, n_kv,
        ring_mask, hot_rs, hot_hs, impl_->v2bit ? 1 : 0, impl_->use_h32 ? 1 : 0, impl_->cold_k_gain
    );
    return true;
}

bool FoldKvCache::decode_attn(
    const float  * d_q,
    const __half * d_K,
    const __half * d_V,
    const float  * d_gate,
    float        * d_out,
    int            n_kv,
    float          attn_scale,
    hipStream_t    stream,
    bool           is_ring,
    FoldKvLayout   layout,
    const float  * d_sink,
    const float  * d_rel_tbl,
    int            rel_ext
) {
    if (!impl_->ready || impl_->skip_radar) return false;
    g_fold_ingest_pipes[impl_->device_id].wait_on(stream);
    const FoldKvConfig & cfg = impl_->cfg;
    const int d   = impl_->head_dim;
    const int G   = cfg.n_query_heads;
    const int Hkv = impl_->n_head_kv;
    const int s   = std::min(cfg.S, n_kv);
    const int M   = std::max(0, ((n_kv - s + cfg.C - 1) / cfg.C) - cfg.W);
    // Activate once cold pages exceed 8 (covers g9-kld c=1024 at n_kv=773 and all long contexts).
    if (M <= 8) return false;

    const int cold_end       = s + M * cfg.C;
    const int tail_n         = n_kv - cold_end;
    const int n_hot          = s + tail_n;
    const int n_hot_splits   = (n_hot + FOLD_CHUNK_SIZE - 1) / FOLD_CHUNK_SIZE;
    const int res_splits     = (impl_->use_residual && M > cfg.k_min) ? FOLD_RES_SPLITS : 0;
    const int max_cold_s     = std::min(M, std::min(FOLD_MAX_K, cfg.k_max + impl_->ht_tail));
    const int max_dec_splits = n_hot_splits + max_cold_s;
    const int max_splits     = max_dec_splits + res_splits;
    const int ring_mask      = is_ring ? (FOLD_HOT_RING_LEN - 1) : 0;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    static bool s_logged_active = false;
    if (!s_logged_active) {
        s_logged_active = true;
        fprintf(stderr, "fold_kv: active decode (v4.4, n_kv=%d, cold_pages=%d, n_hot=%d, d=%d, G=%d, n_kv_heads=%d, rope_dims=%d, k_eff=[%d,%d], tau=%.2f, ring=%d, v=%db, h32=%d, spread=%d, ht=%d, res=%d, stride=%d, k_gain=%.4f, s15=%d/%.2f)\n",
                n_kv, M, n_hot, d, G, Hkv, cfg.rope_dims, cfg.k_min, cfg.k_max, cfg.pr_tau,
                is_ring ? 1 : 0, impl_->v2bit ? 2 : 3, impl_->use_h32 ? 1 : 0,
                impl_->use_spread ? 1 : 0, impl_->ht_tail, res_splits > 0 ? 1 : 0, impl_->sel_stride,
                impl_->cold_k_gain, impl_->s15_k, impl_->s15_pair_blend);
    }

    // 1. Pack any newly aged-out cold pages (prompt pages already packed incrementally during prefill)
    ingest(d_K, d_V, n_kv, stream, is_ring, layout);

    // 2. Prepare scaled post-RoPE query + scaled pre-RoPE M_IR query + INT8 radar query
    hipLaunchKernelGGL(
        k_fold_v4_prep_q, dim3(G, Hkv), dim3(256), 0, stream,
        d_q, impl_->d_rope_freq, impl_->d_ir_mask,
        impl_->d_q_scaled, impl_->d_q_pre_ir, impl_->d_q_ir_i8, impl_->d_q_ir_scale, impl_->d_q_ir_nrm2,
        G, d, cfg.rope_dims, n_kv - 1, attn_scale
    );

    const int h32_flag = impl_->use_h32 ? 1 : 0;

    // 3 & 4. Flat hardware sdot4 radar (+ log-normal spread bonus) + optional Stage-1.5 exact cold-K
    //        + coherent-pair refinement + Z-scored PR top-k_eff (+ optional HT tail)
    //        (optionally amortized across G9_FOLD_STRIDE decode steps when M is unchanged)
    const bool reuse_sel = (impl_->sel_stride > 1) &&
                           (impl_->sel_valid_M == M) &&
                           ((impl_->sel_stride_step % impl_->sel_stride) != 0);
    if (!reuse_sel) {
        hipLaunchKernelGGL(
            k_fold_v4_score_pages, dim3((M + 3) / 4, Hkv), dim3(256), 0, stream,
            impl_->d_q_ir_i8, impl_->d_q_ir_scale, impl_->d_q_ir_nrm2,
            impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->d_page_scores,
            impl_->st, G, d, M, attn_scale
        );

        const bool run_s15 = (impl_->s15_k > cfg.k_max) && (M > cfg.k_max);
        if (run_s15) {
            const int M_c = std::min(M, impl_->s15_k);
            hipLaunchKernelGGL(
                k_fold_v4_select_pages_prefill, dim3(Hkv), dim3(256), 0, stream,
                impl_->d_page_scores, impl_->d_pf_sel_pages, impl_->st.page_sc, M, M_c
            );
            const float inv_attn = (attn_scale > 1e-7f) ? (1.0f / attn_scale) : 1.0f;
            const dim3 gr_s15(M_c, Hkv);
#define FOLD_V4_S15(GG)                                                                         \
    hipLaunchKernelGGL(                                                                         \
        k_fold_v4_refine_s15<GG>, gr_s15, dim3(256), 0, stream,                                 \
        impl_->d_q_pre_ir, impl_->d_mu,                                                         \
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,                                     \
        impl_->d_pf_sel_pages, impl_->d_s15_scores,                                             \
        impl_->st, d, impl_->h32_k_start, h32_flag, inv_attn, impl_->s15_pair_blend)
            switch (G) {
                case 1:  FOLD_V4_S15(1);  break;
                case 2:  FOLD_V4_S15(2);  break;
                case 3:  FOLD_V4_S15(3);  break;
                case 4:  FOLD_V4_S15(4);  break;
                case 5:  FOLD_V4_S15(5);  break;
                case 6:  FOLD_V4_S15(6);  break;
                case 7:  FOLD_V4_S15(7);  break;
                case 8:  FOLD_V4_S15(8);  break;
                case 12: FOLD_V4_S15(12); break;
                case 16: FOLD_V4_S15(16); break;
                default: return false;
            }
#undef FOLD_V4_S15
            hipLaunchKernelGGL(
                k_fold_v4_select_pages, dim3(Hkv), dim3(256), 0, stream,
                impl_->d_s15_scores, impl_->d_sel_pages, impl_->d_sel_delta, impl_->d_k_eff,
                (size_t) FOLD_MAX_PF_K, M_c, cfg.k_min, cfg.k_max, cfg.pr_tau, cfg.pr_gamma,
                impl_->ht_tail, (uint32_t) n_kv, impl_->d_pf_sel_pages, FOLD_MAX_PF_K
            );
        } else {
            hipLaunchKernelGGL(
                k_fold_v4_select_pages, dim3(Hkv), dim3(256), 0, stream,
                impl_->d_page_scores, impl_->d_sel_pages, impl_->d_sel_delta, impl_->d_k_eff,
                impl_->st.page_sc, M, cfg.k_min, cfg.k_max, cfg.pr_tau, cfg.pr_gamma,
                impl_->ht_tail, (uint32_t) n_kv, (const int32_t *) nullptr, 0
            );
        }
        impl_->sel_valid_M = M;
    }
    impl_->sel_stride_step++;

    // 5. GQA-shared Split-K decode (in-place FP16 hot + on-the-fly RoPE H32 Lloyd-Max cold pages)
    //    + 5b. Optional Zero-Drop Value Moment Residual over all M - k_eff pruned pages
    const dim3 gr(Hkv, max_dec_splits);
    const dim3 gr_res(Hkv, FOLD_RES_SPLITS);
    const int  v2_flag = impl_->v2bit ? 1 : 0;
#define FOLD_V4_DEC(GG) do {                                                                     \
    hipLaunchKernelGGL(                                                                          \
        k_fold_v4_decode_split<GG>, gr, dim3(256), 0, stream,                                    \
        impl_->d_q_scaled, d_K, d_V, impl_->d_rope_freq,                                         \
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,                                      \
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,                                      \
        impl_->d_sel_pages, impl_->d_sel_delta, impl_->d_k_eff, impl_->d_part_acc, impl_->d_part_ml, \
        impl_->st, Hkv, d, cfg.rope_dims, s, cold_end, n_hot, n_hot_splits, max_splits,          \
        ring_mask, kv_rs, kv_hs, v2_flag, impl_->h32_k_start, h32_flag, impl_->cold_k_gain,      \
        d_rel_tbl, rel_ext, n_kv - 1);                                                           \
    if (res_splits > 0) {                                                                        \
        hipLaunchKernelGGL(                                                                      \
            k_fold_v4_residual_split<GG>, gr_res, dim3(256), 0, stream,                          \
            impl_->d_q_pre_ir, impl_->d_k_low, impl_->d_k_alpha, impl_->d_v_page_mean,           \
            impl_->d_sel_pages, impl_->d_k_eff, impl_->d_part_acc, impl_->d_part_ml,             \
            impl_->st, d, M, n_hot_splits, max_splits, impl_->res_var_scale,                     \
            impl_->h32_k_start, h32_flag);                                                       \
    }                                                                                            \
} while (0)

    switch (G) {
        case 1:  FOLD_V4_DEC(1);  break;
        case 2:  FOLD_V4_DEC(2);  break;
        case 3:  FOLD_V4_DEC(3);  break;
        case 4:  FOLD_V4_DEC(4);  break;
        case 5:  FOLD_V4_DEC(5);  break;
        case 6:  FOLD_V4_DEC(6);  break;
        case 7:  FOLD_V4_DEC(7);  break;
        case 8:  FOLD_V4_DEC(8);  break;
        case 12: FOLD_V4_DEC(12); break;
        case 16: FOLD_V4_DEC(16); break;
        default: return false;
    }
#undef FOLD_V4_DEC

    // 6. Combine split-K partial outputs (+ zero-drop residual splits) & apply optional sigmoid gate / sink
    hipLaunchKernelGGL(
        k_fold_v4_combine, dim3(impl_->n_head), dim3(d), 0, stream,
        impl_->d_part_acc, impl_->d_part_ml, impl_->d_k_eff, d_gate, d_sink, d_out,
        G, d, n_hot_splits, res_splits, max_splits
    );

    return true;
}

// ============================================================================
// Tier 3 (Opt-In): SlimInfer B=64 Dynamic Block Pruning (arXiv:2508.06447)
//   After early Preserve layers, scores B=64 token blocks by activation L2
//   energy, preserves block 0 (when pbase == 0) + final block (nt - 1) +
//   top-scoring blocks up to keep_ratio, and compacts them chronologically
//   into contiguous rows [0 .. nt_slim - 1].
// ============================================================================

static constexpr int FOLD_SLIM_BLOCK = 64;

__global__ void __launch_bounds__(256) k_fold_slim_block_energy(
    const float * __restrict__ d_x,
    const float * __restrict__ d_pend,
    float       * __restrict__ d_scores,
    int nt, int E
) {
    const int b   = blockIdx.x;
    const int t0  = b * FOLD_SLIM_BLOCK;
    const int t1  = min(nt, t0 + FOLD_SLIM_BLOCK);
    const int tid = threadIdx.x;
    const int n_tok = t1 - t0;
    if (n_tok <= 0) {
        if (tid == 0) d_scores[b] = 0.0f;
        return;
    }

    float sum2 = 0.0f;
    for (int t = t0; t < t1; ++t) {
        const float * row = d_x + (size_t) t * E;
        const float * pr  = d_pend ? (d_pend + (size_t) t * E) : nullptr;
        for (int j = tid; j < E; j += 256) {
            const float v = pr ? (row[j] + pr[j]) : row[j];
            sum2 += v * v;
        }
    }

    __shared__ float s_w[4];
    const float wsum = fold_sum64(sum2);
    if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        d_scores[b] = tot / (float) (n_tok * E);
    }
}

__global__ void __launch_bounds__(256) k_fold_slim_gather_f32(
    const float   * __restrict__ d_in,
    const float   * __restrict__ d_pend,
    float         * __restrict__ d_out,
    const int32_t * __restrict__ d_sel_blocks,
    int k_keep, int nt, int E
) {
    const int k   = blockIdx.x; // 0 .. k_keep - 1
    const int sb  = d_sel_blocks[k];
    const int t0  = sb * FOLD_SLIM_BLOCK;
    const int t1  = min(nt, t0 + FOLD_SLIM_BLOCK);
    const int len = t1 - t0;
    const int dst0 = k * FOLD_SLIM_BLOCK;
    const int tid = threadIdx.x;

    for (int r = 0; r < len; ++r) {
        const float * src = d_in   + (size_t) (t0 + r)   * E;
        const float * pr  = d_pend ? (d_pend + (size_t) (t0 + r) * E) : nullptr;
        float       * dst = d_out  + (size_t) (dst0 + r) * E;
        for (int j = tid; j < E; j += 256) {
            dst[j] = pr ? (src[j] + pr[j]) : src[j];
        }
    }
}

struct FoldSlimScratch {
    float   * d_scores = nullptr;
    int32_t * d_sel    = nullptr;
    float   * d_tmp    = nullptr;
    int       blk_cap  = 0;
    size_t    tmp_cap  = 0;

    ~FoldSlimScratch() {
        if (d_scores) (void) hipFree(d_scores);
        if (d_sel)    (void) hipFree(d_sel);
        if (d_tmp)    (void) hipFree(d_tmp);
    }

    bool ensure(int n_blocks, size_t n_floats) {
        if (n_blocks > blk_cap) {
            if (d_scores) (void) hipFree(d_scores);
            if (d_sel)    (void) hipFree(d_sel);
            d_scores = nullptr; d_sel = nullptr; blk_cap = 0;
            const int cap = std::max(64, n_blocks);
            if (hipMalloc(&d_scores, (size_t) cap * sizeof(float)) != hipSuccess ||
                hipMalloc(&d_sel,    (size_t) cap * sizeof(int32_t)) != hipSuccess) {
                if (d_scores) { (void) hipFree(d_scores); d_scores = nullptr; }
                if (d_sel)    { (void) hipFree(d_sel);    d_sel    = nullptr; }
                return false;
            }
            blk_cap = cap;
        }
        if (n_floats > tmp_cap) {
            if (d_tmp) (void) hipFree(d_tmp);
            d_tmp = nullptr; tmp_cap = 0;
            if (hipMalloc(&d_tmp, n_floats * sizeof(float)) != hipSuccess) return false;
            tmp_cap = n_floats;
        }
        return true;
    }
};

static FoldSlimScratch g_fold_slim_scratch[FOLD_MAX_DEVS];

bool fold_kv_slim_enabled() {
    const char * e = std::getenv("G9_FOLD_PF_SLIM");
    return e && std::atoi(e) != 0;
}

float fold_kv_slim_keep_ratio() {
    const char * e = std::getenv("G9_FOLD_PF_SLIM_KEEP");
    if (!e || !*e) return 0.50f;
    const float v = std::strtof(e, nullptr);
    return std::max(0.15f, std::min(0.95f, v));
}

int fold_kv_slim_start_layer(int n_layers) {
    if (n_layers <= 1) return 1;
    const char * e = std::getenv("G9_FOLD_PF_SLIM_LAYER");
    if (e && *e) {
        return std::max(1, std::min(n_layers - 1, std::atoi(e)));
    }
    return std::max(1, n_layers / 4);
}

int fold_kv_slim_compact(const float * d_x_in, float * d_x_out, int nt, int E, int pbase,
                         float keep_ratio, hipStream_t stream, const float * d_pend) {
    if (!d_x_in || !d_x_out || nt < 4 * FOLD_SLIM_BLOCK || E <= 0) return nt;
    const int n_blocks = (nt + FOLD_SLIM_BLOCK - 1) / FOLD_SLIM_BLOCK;
    const int min_keep = (pbase == 0) ? 2 : 1;
    int k_keep = (int) lroundf((float) n_blocks * keep_ratio);
    k_keep = std::max(min_keep + 1, std::min(n_blocks, k_keep));
    if (k_keep >= n_blocks) return nt;

    const int last_blk = n_blocks - 1;
    const int last_len = nt - last_blk * FOLD_SLIM_BLOCK;
    const int nt_slim  = (k_keep - 1) * FOLD_SLIM_BLOCK + last_len;

    FoldSlimScratch & sc = g_fold_slim_scratch[fold_current_dev()];
    const bool in_place  = (d_x_in == d_x_out);
    if (!sc.ensure(n_blocks, in_place ? (size_t) nt_slim * E : 0)) return nt;

    hipLaunchKernelGGL(
        k_fold_slim_block_energy, dim3(n_blocks), dim3(256), 0, stream,
        d_x_in, d_pend, sc.d_scores, nt, E
    );

    std::vector<float> h_scores(n_blocks);
    if (hipMemcpyAsync(h_scores.data(), sc.d_scores, (size_t) n_blocks * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return nt;
    }

    std::vector<int32_t> sel;
    sel.reserve(k_keep);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        if ((pbase == 0 && b == 0) || b == last_blk) {
            sel.push_back(b);
        } else {
            cand.push_back({h_scores[b], b});
        }
    }
    const int need = k_keep - (int) sel.size();
    if (need > 0 && need < (int) cand.size()) {
        std::nth_element(cand.begin(), cand.begin() + need, cand.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
    }
    for (int i = 0; i < std::min(need, (int) cand.size()); ++i) {
        sel.push_back(cand[i].second);
    }
    std::sort(sel.begin(), sel.end());

    if (hipMemcpyAsync(sc.d_sel, sel.data(), (size_t) k_keep * sizeof(int32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return nt;
    }

    float * dst = in_place ? sc.d_tmp : d_x_out;
    hipLaunchKernelGGL(
        k_fold_slim_gather_f32, dim3(k_keep), dim3(256), 0, stream,
        d_x_in, d_pend, dst, sc.d_sel, k_keep, nt, E
    );
    if (in_place) {
        (void) hipMemcpyAsync(d_x_out, sc.d_tmp, (size_t) nt_slim * E * sizeof(float),
                              hipMemcpyDeviceToDevice, stream);
    }

    static bool s_logged_slim = false;
    if (!s_logged_slim) {
        s_logged_slim = true;
        fprintf(stderr, "fold_kv: active Tier-3 SlimInfer B=64 block pruning (nt=%d -> %d, blocks=%d -> %d, keep=%.2f)\n",
                nt, nt_slim, n_blocks, k_keep, keep_ratio);
    }

    return nt_slim;
}

int fold_kv_slim_compact_multi(const float * d_score_x, float ** d_bufs, int n_bufs, int nt, int E, int pbase,
                               float keep_ratio, hipStream_t stream, const float * d_pend) {
    if (!d_score_x || !d_bufs || n_bufs <= 0 || nt < 4 * FOLD_SLIM_BLOCK || E <= 0) return nt;
    const int n_blocks = (nt + FOLD_SLIM_BLOCK - 1) / FOLD_SLIM_BLOCK;
    const int min_keep = (pbase == 0) ? 2 : 1;
    int k_keep = (int) lroundf((float) n_blocks * keep_ratio);
    k_keep = std::max(min_keep + 1, std::min(n_blocks, k_keep));
    if (k_keep >= n_blocks) return nt;

    const int last_blk = n_blocks - 1;
    const int last_len = nt - last_blk * FOLD_SLIM_BLOCK;
    const int nt_slim  = (k_keep - 1) * FOLD_SLIM_BLOCK + last_len;

    FoldSlimScratch & sc = g_fold_slim_scratch[fold_current_dev()];
    if (!sc.ensure(n_blocks, (size_t) nt_slim * E)) return nt;

    hipLaunchKernelGGL(
        k_fold_slim_block_energy, dim3(n_blocks), dim3(256), 0, stream,
        d_score_x, d_pend, sc.d_scores, nt, E
    );

    std::vector<float> h_scores(n_blocks);
    if (hipMemcpyAsync(h_scores.data(), sc.d_scores, (size_t) n_blocks * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return nt;
    }

    std::vector<int32_t> sel;
    sel.reserve(k_keep);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        if ((pbase == 0 && b == 0) || b == last_blk) {
            sel.push_back(b);
        } else {
            cand.push_back({h_scores[b], b});
        }
    }
    const int need = k_keep - (int) sel.size();
    if (need > 0 && need < (int) cand.size()) {
        std::nth_element(cand.begin(), cand.begin() + need, cand.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
    }
    for (int i = 0; i < std::min(need, (int) cand.size()); ++i) {
        sel.push_back(cand[i].second);
    }
    std::sort(sel.begin(), sel.end());

    if (hipMemcpyAsync(sc.d_sel, sel.data(), (size_t) k_keep * sizeof(int32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return nt;
    }

    for (int bi = 0; bi < n_bufs; ++bi) {
        float * buf = d_bufs[bi];
        if (!buf) continue;
        hipLaunchKernelGGL(
            k_fold_slim_gather_f32, dim3(k_keep), dim3(256), 0, stream,
            buf, (buf == d_score_x) ? d_pend : nullptr, sc.d_tmp, sc.d_sel, k_keep, nt, E
        );
        (void) hipMemcpyAsync(buf, sc.d_tmp, (size_t) nt_slim * E * sizeof(float),
                              hipMemcpyDeviceToDevice, stream);
    }

    static bool s_logged_slim_m = false;
    if (!s_logged_slim_m) {
        s_logged_slim_m = true;
        fprintf(stderr, "fold_kv: active Tier-3 SlimInfer B=64 block pruning (nt=%d -> %d, blocks=%d -> %d, keep=%.2f, bufs=%d)\n",
                nt, nt_slim, n_blocks, k_keep, keep_ratio, n_bufs);
    }

    return nt_slim;
}

} // namespace g9
