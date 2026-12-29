// Experimental MonoidFoldCache (Fold-KV v3.1) Wave64 HIP kernels for AMD Instinct MI50 (gfx906).
#include "fold_kv.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

namespace g9 {
namespace {

static constexpr int FOLD_ROUTE_WARPS = 8; // 512 threads (8 Wave64s)
static constexpr int FOLD_DEC_WARPS   = 4; // 256 threads per tile workgroup

static __device__ __forceinline__ float atomic_max_f32_nonneg(float * addr, float val) {
    int * addr_i = reinterpret_cast<int *>(addr);
    int old = *addr_i;
    while (__int_as_float(old) < val) {
        int assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
    return __int_as_float(old);
}

// Deterministic full-d Rademacher (+1/-1) sign for Johnson-Lindenstrauss sketch projection
static __device__ __forceinline__ float fold_rademacher_sign(int r, int m) {
    uint32_t h = (uint32_t) (r * 73856093u) ^ (uint32_t) (m * 19349663u) ^ 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

// Per-KV-head element strides for batched multi-head grid launches (all 0 for single-head API)
struct FoldHeadStrides {
    size_t x_g        = 0;
    size_t zeta_i8    = 0;
    size_t zeta_scale = 0;
    size_t zeta_f32   = 0;
    size_t hot_kv     = 0;
    size_t k_codes    = 0;
    size_t k_meta     = 0;
    size_t v_meta     = 0;
    size_t tree_vec   = 0;
    size_t tree_i32   = 0;
    size_t leaf_ids   = 0;
    size_t radar_vec  = 0;
    size_t radar_sc   = 0;
    size_t sel_chunks = 0;
    size_t bin_ids    = 0;
    size_t counts     = 0;
    size_t part_tiles = 0;
    size_t part_acc   = 0;
    size_t out_y      = 0;
    size_t cert_g     = 0;
};

// ============================================================================
// Kernel 0: Pack one 64-token FP16 chunk into KIVI-3 + ULP-widened AABB + FP64 monoid
// Launch: <<<1, 64>>> (lane t owns token t in [0..63])
// ============================================================================
__global__ void __launch_bounds__(64) k_fold_pack_kivi3_leaf(
    const __half * __restrict__ k0_chunk,   // [64, d]
    const __half * __restrict__ v_chunk,    // [64, d]
    const double * __restrict__ theta,      // [d/2] (nullable => post-RoPE identity)
    int d,
    int chunk_idx,
    int tok_start,
    int leaf_node_id,
    FoldColdArchiveView cold,
    FoldTreeDeviceView  tree,
    float * __restrict__ eps_out            // [3]: {eps_k, eps_v, max_v_norm}
) {
    const int t = threadIdx.x; // 0..63
    const int words = fold_kivi3_words(d);
    const int n_v_groups = d / FOLD_V_GROUP_SIZE;
    const double pos = (double) (tok_start + t);

    uint32_t * k_codes_row = cold.k_codes + ((size_t) chunk_idx * FOLD_CHUNK_SIZE + (size_t) t) * (size_t) words;
    __half   * k_low_row   = cold.k_low   + (size_t) chunk_idx * (size_t) d;
    __half   * k_alpha_row = cold.k_alpha + (size_t) chunk_idx * (size_t) d;

    uint32_t * v_codes_row = cold.v_codes + ((size_t) chunk_idx * FOLD_CHUNK_SIZE + (size_t) t) * (size_t) words;
    __half   * v_low_row   = cold.v_low   + ((size_t) chunk_idx * FOLD_CHUNK_SIZE + (size_t) t) * (size_t) n_v_groups;
    __half   * v_alpha_row = cold.v_alpha + ((size_t) chunk_idx * FOLD_CHUNK_SIZE + (size_t) t) * (size_t) n_v_groups;

    __half * node_k_min = tree.k_min + (size_t) leaf_node_id * (size_t) d;
    __half * node_k_max = tree.k_max + (size_t) leaf_node_id * (size_t) d;
    double * node_sum_k = tree.sum_k + (size_t) leaf_node_id * (size_t) d;
    double * node_sum_v = tree.sum_v + (size_t) leaf_node_id * (size_t) d;

    // 1. KIVI per-channel 3-bit key quantization + post-RoPE AABB & FP64 sum_k
    uint32_t cur_k_word = 0u;
    int k_word_idx = 0;
    int k_slot = 0;
    double err_k_sq = 0.0;

    for (int m = 0; m < d / 2; ++m) {
        const int c0 = 2 * m;
        const int c1 = c0 + 1;

        const float kf0 = __half2float(k0_chunk[t * d + c0]);
        const float kf1 = __half2float(k0_chunk[t * d + c1]);

        const float lo0_f = fold_min64(kf0);
        const float hi0_f = fold_max64(kf0);
        const float lo1_f = fold_min64(kf1);
        const float hi1_f = fold_max64(kf1);

        const __half h_lo0 = __float2half(lo0_f);
        const __half h_lo1 = __float2half(lo1_f);
        const float lo0 = __half2float(h_lo0);
        const float lo1 = __half2float(h_lo1);
        const float span0 = hi0_f - lo0;
        const float span1 = hi1_f - lo1;
        const __half h_al0 = __float2half(span0 > 0.0f ? (span0 / 7.0f) : 0.0f);
        const __half h_al1 = __float2half(span1 > 0.0f ? (span1 / 7.0f) : 0.0f);
        const float al0 = __half2float(h_al0);
        const float al1 = __half2float(h_al1);

        if (t == 0) {
            k_low_row[c0] = h_lo0; k_alpha_row[c0] = h_al0;
            k_low_row[c1] = h_lo1; k_alpha_row[c1] = h_al1;
        }

        const uint32_t q0 = (al0 > 0.0f)
            ? (uint32_t) min(7, max(0, (int) floorf((kf0 - lo0) / al0 + 0.5f)))
            : 0u;
        const uint32_t q1 = (al1 > 0.0f)
            ? (uint32_t) min(7, max(0, (int) floorf((kf1 - lo1) / al1 + 0.5f)))
            : 0u;

        // Pack q0 then q1 into 10-codes-per-uint32 stream
        cur_k_word |= (q0 << (k_slot * 3));
        if (++k_slot == 10) {
            k_codes_row[k_word_idx++] = cur_k_word;
            cur_k_word = 0u;
            k_slot = 0;
        }
        cur_k_word |= (q1 << (k_slot * 3));
        if (++k_slot == 10) {
            k_codes_row[k_word_idx++] = cur_k_word;
            cur_k_word = 0u;
            k_slot = 0;
        }

        const double kq0 = (double) lo0 + (double) q0 * (double) al0;
        const double kq1 = (double) lo1 + (double) q1 * (double) al1;

        double fp_r0 = (double) kf0, fp_r1 = (double) kf1;
        double q_r0  = kq0,          q_r1  = kq1;
        if (theta != nullptr) {
            const double ang = pos * theta[m];
            const double cs = cos(ang);
            const double sn = sin(ang);
            fp_r0 = cs * (double) kf0 - sn * (double) kf1;
            fp_r1 = sn * (double) kf0 + cs * (double) kf1;
            q_r0  = cs * kq0 - sn * kq1;
            q_r1  = sn * kq0 + cs * kq1;
        }

        const double dk0 = q_r0 - fp_r0;
        const double dk1 = q_r1 - fp_r1;
        err_k_sq += dk0 * dk0 + dk1 * dk1;

        const float min_r0 = fold_min64((float) q_r0);
        const float max_r0 = fold_max64((float) q_r0);
        const float min_r1 = fold_min64((float) q_r1);
        const float max_r1 = fold_max64((float) q_r1);
        const double sum_r0 = fold_sum64_d(q_r0);
        const double sum_r1 = fold_sum64_d(q_r1);

        if (t == 0) {
            node_k_min[c0] = fold_f32_to_f16_down(nextafterf(min_r0, -INFINITY));
            node_k_max[c0] = fold_f32_to_f16_up(nextafterf(max_r0,  INFINITY));
            node_k_min[c1] = fold_f32_to_f16_down(nextafterf(min_r1, -INFINITY));
            node_k_max[c1] = fold_f32_to_f16_up(nextafterf(max_r1,  INFINITY));
            node_sum_k[c0] = sum_r0;
            node_sum_k[c1] = sum_r1;
        }
    }
    if (k_slot > 0) {
        k_codes_row[k_word_idx] = cur_k_word;
    }

    // 2. KIVI per-token group-32 3-bit value quantization + FP64 sum_v
    uint32_t cur_v_word = 0u;
    int v_word_idx = 0;
    int v_slot = 0;
    double err_v_sq = 0.0;
    double norm_v_sq = 0.0;

    for (int g = 0; g < n_v_groups; ++g) {
        const int base_c = g * FOLD_V_GROUP_SIZE;
        float vlo = INFINITY;
        float vhi = -INFINITY;
        for (int i = 0; i < FOLD_V_GROUP_SIZE; ++i) {
            const float vf = __half2float(v_chunk[t * d + base_c + i]);
            vlo = fminf(vlo, vf);
            vhi = fmaxf(vhi, vf);
        }
        const __half h_vlo = __float2half(vlo);
        const float lo_q = __half2float(h_vlo);
        const float vspan = vhi - lo_q;
        const __half h_val = __float2half(vspan > 0.0f ? (vspan / 7.0f) : 0.0f);
        const float al_q = __half2float(h_val);
        v_low_row[g]   = h_vlo;
        v_alpha_row[g] = h_val;

        for (int i = 0; i < FOLD_V_GROUP_SIZE; ++i) {
            const int c = base_c + i;
            const float vf = __half2float(v_chunk[t * d + c]);
            const uint32_t qv = (al_q > 0.0f)
                ? (uint32_t) min(7, max(0, (int) floorf((vf - lo_q) / al_q + 0.5f)))
                : 0u;
            cur_v_word |= (qv << (v_slot * 3));
            if (++v_slot == 10) {
                v_codes_row[v_word_idx++] = cur_v_word;
                cur_v_word = 0u;
                v_slot = 0;
            }
            const double vq = (double) lo_q + (double) qv * (double) al_q;
            const double dv = vq - (double) vf;
            err_v_sq += dv * dv;
            norm_v_sq += vq * vq;

            const double sum_vc = fold_sum64_d(vq);
            if (t == 0) {
                node_sum_v[c] = sum_vc;
            }
        }
    }
    if (v_slot > 0) {
        v_codes_row[v_word_idx] = cur_v_word;
    }

    const float chunk_eps_k = fold_max64((float) sqrt(err_k_sq));
    const float chunk_eps_v = fold_max64((float) sqrt(err_v_sq));
    const float chunk_vmax  = fold_max64((float) sqrt(norm_v_sq));

    if (t == 0) {
        tree.count[leaf_node_id]       = FOLD_CHUNK_SIZE;
        tree.tok_start[leaf_node_id]   = tok_start;
        tree.chunk_start[leaf_node_id] = chunk_idx;
        tree.left[leaf_node_id]        = -1;
        tree.right[leaf_node_id]       = -1;
        tree.leaf_ids[chunk_idx]       = leaf_node_id;

        if (eps_out != nullptr) {
            atomic_max_f32_nonneg(eps_out + 0, chunk_eps_k);
            atomic_max_f32_nonneg(eps_out + 1, chunk_eps_v);
            atomic_max_f32_nonneg(eps_out + 2, chunk_vmax);
        }
    }
}

// ============================================================================
// Kernel 1 (Zero-Spill 8-Wave64): Dyadic AABB beam search + v_dot4_i32_i8 INT8 radar
// Launch: <<<1, 512>>> (8 Wave64s, float4 coalesced AABB reads, zero local scratch spills,
// parallel Wave64 argmax/ballot top-k & __popcll pruned-bin compaction)
// ============================================================================
__global__ void __launch_bounds__(512) k_fold_route(
    FoldKvConfig cfg,
    const float   * __restrict__ d_x_g,          // [G, d]
    const int8_t  * __restrict__ d_zeta_i8,      // [G, r_sk]
    const float   * __restrict__ d_zeta_scale,   // [G]
    const float   * __restrict__ d_zeta_f32,     // [G, r_sk]
    const float   * __restrict__ d_mu_term,      // [G]
    const float   * __restrict__ d_w_o_op_norms, // [G]
    const uint8_t * __restrict__ d_lru_resident, // [max_chunks] or nullptr
    float lru_lambda,
    int root_node_id,
    int num_cold_chunks,
    int decode_step_t,
    int eff_P,
    FoldTreeDeviceView tree,
    FoldRadarView      radar,
    FoldRouteResult    route_out,
    FoldHeadStrides    hs
) {
    const int kvh  = blockIdx.x;
    if (kvh > 0) {
        d_x_g              += (size_t) kvh * hs.x_g;
        d_zeta_i8          += (size_t) kvh * hs.zeta_i8;
        d_zeta_scale       += (size_t) kvh * hs.zeta_scale;
        d_zeta_f32         += (size_t) kvh * hs.zeta_f32;
        tree.k_min         += (size_t) kvh * hs.tree_vec;
        tree.k_max         += (size_t) kvh * hs.tree_vec;
        tree.sum_k         += (size_t) kvh * hs.tree_vec;
        tree.sum_v         += (size_t) kvh * hs.tree_vec;
        tree.count         += (size_t) kvh * hs.tree_i32;
        tree.tok_start     += (size_t) kvh * hs.tree_i32;
        tree.chunk_start   += (size_t) kvh * hs.tree_i32;
        tree.left          += (size_t) kvh * hs.tree_i32;
        tree.right         += (size_t) kvh * hs.tree_i32;
        tree.leaf_ids      += (size_t) kvh * hs.leaf_ids;
        radar.sketch_a_i8  += (size_t) kvh * hs.radar_vec;
        radar.sketch_scale += (size_t) kvh * hs.radar_sc;
        radar.sketch_std   += (size_t) kvh * hs.radar_vec;
        route_out.selected_chunks += (size_t) kvh * hs.sel_chunks;
        route_out.bin_node_ids    += (size_t) kvh * hs.bin_ids;
        route_out.counts          += (size_t) kvh * hs.counts;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 6;  // 0..7
    const int lane = tid & 63;  // 0..63
    const int G = cfg.n_query_heads;
    const int d = cfg.d;
    const int d8 = d >> 3;
    const int lanes_per_node = (d <= 128) ? 16 : 32;
    const int nodes_per_warp = 64 / lanes_per_node;
    const int node_sub       = lane / lanes_per_node;
    const int node_slane     = lane & (lanes_per_node - 1);
    const int node_stride    = FOLD_ROUTE_WARPS * nodes_per_warp;
    const int J = cfg.J < FOLD_MAX_BEAM_J ? cfg.J : FOLD_MAX_BEAM_J;

    __shared__ alignas(16) float   s_unit_x[FOLD_MAX_G * FOLD_MAX_D];
    __shared__ int32_t s_frontier[FOLD_MAX_BEAM_J];
    __shared__ int32_t s_front_tstart[FOLD_MAX_BEAM_J];
    __shared__ int32_t s_front_cidx[FOLD_MAX_BEAM_J];
    __shared__ int32_t s_expanded[2 * FOLD_MAX_BEAM_J];
    __shared__ float   s_exp_score[2 * FOLD_MAX_BEAM_J];
    __shared__ int32_t s_exp_tstart[2 * FOLD_MAX_BEAM_J];
    __shared__ float   s_scores[FOLD_MAX_G * FOLD_MAX_BEAM_J];
    __shared__ float   s_scores_ir[FOLD_MAX_G * FOLD_MAX_BEAM_J];
    __shared__ float   s_shared_sc[FOLD_MAX_BEAM_J];
    __shared__ int32_t s_selected_idx[FOLD_MAX_BEAM_J];
    __shared__ uint8_t s_is_selected[FOLD_MAX_BEAM_J];
    __shared__ int32_t s_rr_order[FOLD_MAX_G];
    __shared__ int32_t s_head_picked[FOLD_MAX_G];
    __shared__ int32_t s_meta[4]; // n_front, n_exp, n_bins, nodes_visited

    if (num_cold_chunks <= 0 || root_node_id < 0) {
        if (tid == 0) {
            route_out.counts[0] = 0;
            route_out.counts[1] = 0;
            route_out.counts[2] = 0;
            route_out.counts[3] = 0;
        }
        return;
    }

    int H = 0;
    {
        int tmp = num_cold_chunks - 1;
        while (tmp > 0) { tmp >>= 1; ++H; }
    }

    // 1. Precompute unit(x_g) in LDS (8 warps in parallel over G heads)
    for (int g = warp; g < G; g += FOLD_ROUTE_WARPS) {
        float norm_sq = 0.0f;
        for (int c = lane; c < d; c += 64) {
            const float v = d_x_g[g * d + c];
            norm_sq += v * v;
        }
        const float nrm = sqrtf(fold_sum64(norm_sq));
        const float inv = nrm > 0.0f ? (1.0f / nrm) : 0.0f;
        for (int c = lane; c < d; c += 64) {
            s_unit_x[g * d + c] = d_x_g[g * d + c] * inv;
        }
    }

    if (tid == 0) {
        s_frontier[0] = root_node_id;
        s_meta[0] = 1; // n_front
        s_meta[2] = 0; // n_bins
        if (H == 0) {
            s_meta[1] = 0;
            s_meta[3] = 1;
            s_front_tstart[0] = tree.tok_start[root_node_id];
            s_front_cidx[0]   = tree.chunk_start[root_node_id];
            s_is_selected[0]  = 0;
        } else {
            const int lch = tree.left[root_node_id];
            if (lch < 0) {
                s_expanded[0] = root_node_id;
                s_meta[1] = 1;
                s_meta[3] = 2;
            } else {
                s_expanded[0] = lch;
                s_expanded[1] = tree.right[root_node_id];
                s_meta[1] = 2;
                s_meta[3] = 3;
            }
        }
    }
    __syncthreads();

    // 2. Top-down O(J log M) dyadic FP16 AABB beam search:
    //    Sub-warp parallel scoring (4 nodes/Wave64 for d<=128, 2 nodes/Wave64 for d<=256),
    //    single uint4 (8 x __half) load per bound, 2 barriers/level, zero scratch spills.
    for (int lvl = 0; lvl < H; ++lvl) {
        const int ne = s_meta[1];
        for (int e = warp * nodes_per_warp + node_sub; e < ne; e += node_stride) {
            const int nid = s_expanded[e];
            const bool active_c = (node_slane < d8);
            union { uint4 u4; __half2 h2[4]; } lo_u, hi_u;
            if (active_c) {
                lo_u.u4 = reinterpret_cast<const uint4 *>(tree.k_min + (size_t) nid * (size_t) d)[node_slane];
                hi_u.u4 = reinterpret_cast<const uint4 *>(tree.k_max + (size_t) nid * (size_t) d)[node_slane];
            } else {
                lo_u.u4 = make_uint4(0u, 0u, 0u, 0u);
                hi_u.u4 = make_uint4(0u, 0u, 0u, 0u);
            }
            const float2 l0 = __half22float2(lo_u.h2[0]), h0 = __half22float2(hi_u.h2[0]);
            const float2 l1 = __half22float2(lo_u.h2[1]), h1 = __half22float2(hi_u.h2[1]);
            const float2 l2 = __half22float2(lo_u.h2[2]), h2 = __half22float2(hi_u.h2[2]);
            const float2 l3 = __half22float2(lo_u.h2[3]), h3 = __half22float2(hi_u.h2[3]);

            float best_g = -INFINITY;
            for (int g = 0; g < G; ++g) {
                float acc = 0.0f;
                if (active_c) {
                    const float4 * ux4 = reinterpret_cast<const float4 *>(s_unit_x + g * d);
                    const float4 u0 = ux4[node_slane * 2];
                    const float4 u1 = ux4[node_slane * 2 + 1];
                    acc = fmaxf(u0.x * l0.x, u0.x * h0.x) + fmaxf(u0.y * l0.y, u0.y * h0.y)
                        + fmaxf(u0.z * l1.x, u0.z * h1.x) + fmaxf(u0.w * l1.y, u0.w * h1.y)
                        + fmaxf(u1.x * l2.x, u1.x * h2.x) + fmaxf(u1.y * l2.y, u1.y * h2.y)
                        + fmaxf(u1.z * l3.x, u1.z * h3.x) + fmaxf(u1.w * l3.y, u1.w * h3.y);
                }
                acc += fold_xor1(acc);
                acc += fold_xor2(acc);
                acc += fold_xor4(acc);
                acc += fold_xor8(acc);
                if (lanes_per_node == 32) acc += fold_xor16(acc);
                best_g = fmaxf(best_g, acc);
            }
            if (node_slane == 0) {
                s_exp_score[e]  = best_g;
                s_exp_tstart[e] = tree.tok_start[nid];
            }
        }
        __syncthreads();

        // Parallel Wave64 top-J selection + __popcll pruned-bin compaction + fused next-level expand
        if (warp == 0) {
            const int take = ne < J ? ne : J;
            bool active = (lane < ne);
            const float sc = active ? s_exp_score[lane] : -INFINITY;
            const int32_t ts = active ? s_exp_tstart[lane] : 0x7FFFFFFF;
            for (int k = 0; k < take; ++k) {
                const float max_sc = fold_max64(active ? sc : -INFINITY);
                const bool is_max = active && (sc == max_sc);
                const int32_t min_ts = fold_min64_i32(is_max ? ts : 0x7FFFFFFF);
                const unsigned long long mask = __ballot(is_max && ts == min_ts);
                const int win = __ffsll(mask) - 1;
                if (lane == win) {
                    active = false;
                    s_frontier[k] = s_expanded[win];
                }
            }
            const unsigned long long rem_mask = __ballot(active);
            const int nb = s_meta[2];
            if (active) {
                const unsigned long long lower = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
                const int off = __popcll(rem_mask & lower);
                route_out.bin_node_ids[nb + off] = s_expanded[lane];
            }
            if (lane == 0) {
                s_meta[0] = take;
                s_meta[2] = nb + __popcll(rem_mask);
            }
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_wave_barrier();
#endif
            if (lvl + 1 < H) {
                if (lane == 0) {
                    int ne_next = 0;
                    for (int i = 0; i < take; ++i) {
                        const int nid = s_frontier[i];
                        const int lch = tree.left[nid];
                        if (lch < 0) {
                            s_expanded[ne_next++] = nid;
                        } else {
                            s_expanded[ne_next++] = lch;
                            s_expanded[ne_next++] = tree.right[nid];
                        }
                    }
                    s_meta[1] = ne_next;
                    s_meta[3] += ne_next;
                }
            } else if (lane < take) {
                const int lnid = s_frontier[lane];
                s_front_tstart[lane] = tree.tok_start[lnid];
                s_front_cidx[lane]   = tree.chunk_start[lnid];
                s_is_selected[lane]  = 0;
            }
        }
        __syncthreads();
    }

    const int n_leaves = s_meta[0];
    const int cap_P = eff_P < n_leaves ? eff_P : n_leaves;

    // 3. Leaf radar scoring parallelized across all 512 threads over (g, leaf) pairs
    const int r_sk = cfg.sketch_rank;
    const float log_B = logf((float) FOLD_CHUNK_SIZE);

    for (int idx = tid; idx < G * n_leaves; idx += 512) {
        const int g = idx / n_leaves;
        const int j = idx - g * n_leaves;
        const int c_idx = s_front_cidx[j];

        float sc_sk = 0.0f;
        if (cfg.radar_mode == FOLD_RADAR_INT8_SKETCH || cfg.radar_mode == FOLD_RADAR_HYBRID) {
            const int8_t * a_i8  = radar.sketch_a_i8 + (size_t) c_idx * (size_t) r_sk;
            const float    a_sc  = radar.sketch_scale[c_idx];
            const __half * std_h = radar.sketch_std  + (size_t) c_idx * (size_t) r_sk;
            const int8_t * z_i8  = d_zeta_i8  + g * r_sk;
            const float  * z_f   = d_zeta_f32 + g * r_sk;
            int32_t dot_i32 = 0;
            for (int k = 0; k < r_sk; k += 4) {
                int32_t za, ab;
                memcpy(&za, z_i8 + k, 4);
                memcpy(&ab, a_i8 + k, 4);
                dot_i32 = fold_sdot4(za, ab, dot_i32);
            }
            float var_term = 0.0f;
            for (int k = 0; k < r_sk; ++k) {
                const float zs = z_f[k] * __half2float(std_h[k]);
                var_term += zs * zs;
            }
            sc_sk = log_B + d_mu_term[g]
                  + (float) dot_i32 * d_zeta_scale[g] * a_sc
                  + 0.5f * var_term;
        }
        s_scores[idx] = sc_sk;
        if (radar.ir_scores != nullptr) {
            s_scores_ir[idx] = radar.ir_scores[g * cfg.max_chunks + c_idx];
        } else if (cfg.radar_mode == FOLD_RADAR_INT8_SKETCH) {
            s_scores_ir[idx] = sc_sk;
        }
    }
    if (radar.ir_scores == nullptr && cfg.radar_mode != FOLD_RADAR_INT8_SKETCH) {
        // Compute exact per-head leaf AABB upper bound (hot in L2 from final tree level)
        // so sharp single-token needle outliers are not diluted by 64-token chunk-mean averaging.
        for (int j = warp * nodes_per_warp + node_sub; j < n_leaves; j += node_stride) {
            const int lnid = s_frontier[j];
            const bool active_c = (node_slane < d8);
            union { uint4 u4; __half2 h2[4]; } lo_u, hi_u;
            if (active_c) {
                lo_u.u4 = reinterpret_cast<const uint4 *>(tree.k_min + (size_t) lnid * (size_t) d)[node_slane];
                hi_u.u4 = reinterpret_cast<const uint4 *>(tree.k_max + (size_t) lnid * (size_t) d)[node_slane];
            } else {
                lo_u.u4 = make_uint4(0u, 0u, 0u, 0u);
                hi_u.u4 = make_uint4(0u, 0u, 0u, 0u);
            }
            const float2 l0 = __half22float2(lo_u.h2[0]), h0 = __half22float2(hi_u.h2[0]);
            const float2 l1 = __half22float2(lo_u.h2[1]), h1 = __half22float2(hi_u.h2[1]);
            const float2 l2 = __half22float2(lo_u.h2[2]), h2 = __half22float2(hi_u.h2[2]);
            const float2 l3 = __half22float2(lo_u.h2[3]), h3 = __half22float2(hi_u.h2[3]);

            for (int g = 0; g < G; ++g) {
                float acc = 0.0f;
                if (active_c) {
                    const float4 * ux4 = reinterpret_cast<const float4 *>(s_unit_x + g * d);
                    const float4 u0 = ux4[node_slane * 2];
                    const float4 u1 = ux4[node_slane * 2 + 1];
                    acc = fmaxf(u0.x * l0.x, u0.x * h0.x) + fmaxf(u0.y * l0.y, u0.y * h0.y)
                        + fmaxf(u0.z * l1.x, u0.z * h1.x) + fmaxf(u0.w * l1.y, u0.w * h1.y)
                        + fmaxf(u1.x * l2.x, u1.x * h2.x) + fmaxf(u1.y * l2.y, u1.y * h2.y)
                        + fmaxf(u1.z * l3.x, u1.z * h3.x) + fmaxf(u1.w * l3.y, u1.w * h3.y);
                }
                acc += fold_xor1(acc);
                acc += fold_xor2(acc);
                acc += fold_xor4(acc);
                acc += fold_xor8(acc);
                if (lanes_per_node == 32) acc += fold_xor16(acc);
                if (node_slane == 0) {
                    s_scores_ir[g * n_leaves + j] = acc;
                }
            }
        }
    }
    __syncthreads();

    // 4. Hybrid guarded z-score blend (parallel over heads G)
    if (cfg.radar_mode == FOLD_RADAR_IR_Q4) {
        for (int idx = tid; idx < G * n_leaves; idx += 512) s_scores[idx] = s_scores_ir[idx];
    } else if (cfg.radar_mode == FOLD_RADAR_HYBRID && tid < G) {
        const int g = tid;
        const float w_sk = cfg.hybrid_sketch_w;
        float mu_ir = 0.0f, mu_sk = 0.0f;
        for (int j = 0; j < n_leaves; ++j) {
            mu_ir += s_scores_ir[g * n_leaves + j];
            mu_sk += s_scores[g * n_leaves + j];
        }
        mu_ir /= (float) n_leaves;
        mu_sk /= (float) n_leaves;
        float sd_ir = 0.0f, sd_sk = 0.0f;
        for (int j = 0; j < n_leaves; ++j) {
            const float di = s_scores_ir[g * n_leaves + j] - mu_ir;
            const float ds = s_scores[g * n_leaves + j] - mu_sk;
            sd_ir += di * di;
            sd_sk += ds * ds;
        }
        sd_ir = sqrtf(sd_ir / (float) n_leaves);
        sd_sk = sqrtf(sd_sk / (float) n_leaves);
        for (int j = 0; j < n_leaves; ++j) {
            const float z_ir = sd_ir > 1e-9f ? (s_scores_ir[g * n_leaves + j] - mu_ir) / sd_ir : 0.0f;
            const float z_sk = sd_sk > 1e-9f ? (s_scores[g * n_leaves + j] - mu_sk) / sd_sk : 0.0f;
            s_scores[g * n_leaves + j] = (1.0f - w_sk) * z_ir + w_sk * z_sk;
        }
    }
    __syncthreads();

    // 5. LRU hysteresis + ||W_h||_op shared/RR selection (100% LDS, zero scratch spills)
    if (tid == 0) {
        if (d_lru_resident != nullptr && lru_lambda > 0.0f) {
            for (int j = 0; j < n_leaves; ++j) {
                if (d_lru_resident[s_front_cidx[j]]) {
                    for (int g = 0; g < G; ++g) s_scores[g * n_leaves + j] += lru_lambda;
                }
            }
        }

        float w_max = 1e-12f;
        for (int g = 0; g < G; ++g) w_max = fmaxf(w_max, d_w_o_op_norms[g]);
        for (int j = 0; j < n_leaves; ++j) s_shared_sc[j] = -INFINITY;
        for (int g = 0; g < G; ++g) {
            float mn = INFINITY;
            for (int j = 0; j < n_leaves; ++j) mn = fminf(mn, s_scores[g * n_leaves + j]);
            const float w_rel = d_w_o_op_norms[g] / w_max;
            for (int j = 0; j < n_leaves; ++j) {
                s_shared_sc[j] = fmaxf(s_shared_sc[j], (s_scores[g * n_leaves + j] - mn) * w_rel);
            }
        }

        int n_sel = 0;
        const int take_ks = cfg.k_s < cap_P ? cfg.k_s : cap_P;
        for (int k = 0; k < take_ks; ++k) {
            int best = -1;
            float bval = -INFINITY;
            int bts = 0x7FFFFFFF;
            for (int j = 0; j < n_leaves; ++j) {
                if (s_is_selected[j]) continue;
                const float sc = s_shared_sc[j];
                const int ts = s_front_tstart[j];
                if (best < 0 || sc > bval || (sc == bval && ts < bts)) {
                    best = j; bval = sc; bts = ts;
                }
            }
            if (best >= 0) {
                s_is_selected[best] = 1;
                s_selected_idx[n_sel++] = best;
            }
        }

        for (int i = 0; i < G; ++i) {
            s_rr_order[i] = (decode_step_t + i) % G;
            s_head_picked[i] = 0;
        }
        for (int i = 1; i < G; ++i) {
            const int key = s_rr_order[i];
            int j = i - 1;
            while (j >= 0 && d_w_o_op_norms[s_rr_order[j]] < d_w_o_op_norms[key]) {
                s_rr_order[j + 1] = s_rr_order[j];
                --j;
            }
            s_rr_order[j + 1] = key;
        }

        while (n_sel < cap_P) {
            bool progressed = false;
            for (int oi = 0; oi < G && n_sel < cap_P; ++oi) {
                const int g = s_rr_order[oi];
                if (s_head_picked[g] >= cfg.k_g) continue;
                int best = -1;
                float bval = -INFINITY;
                int bts = 0x7FFFFFFF;
                for (int j = 0; j < n_leaves; ++j) {
                    if (s_is_selected[j]) continue;
                    const float sc = s_scores[g * n_leaves + j];
                    const int ts = s_front_tstart[j];
                    if (best < 0 || sc > bval || (sc == bval && ts < bts)) {
                        best = j; bval = sc; bts = ts;
                    }
                }
                if (best >= 0) {
                    s_is_selected[best] = 1;
                    s_selected_idx[n_sel++] = best;
                    s_head_picked[g]++;
                    progressed = true;
                }
            }
            if (!progressed) break;
        }

        for (int i = 1; i < n_sel; ++i) {
            const int key = s_selected_idx[i];
            const int kts = s_front_tstart[key];
            int j = i - 1;
            while (j >= 0 && s_front_tstart[s_selected_idx[j]] > kts) {
                s_selected_idx[j + 1] = s_selected_idx[j];
                --j;
            }
            s_selected_idx[j + 1] = key;
        }
        for (int i = 0; i < n_sel; ++i) {
            route_out.selected_chunks[i] = s_front_cidx[s_selected_idx[i]];
        }
        int nb = s_meta[2];
        for (int j = 0; j < n_leaves; ++j) {
            if (!s_is_selected[j]) {
                route_out.bin_node_ids[nb++] = s_frontier[j];
            }
        }
        route_out.counts[0] = n_sel;
        route_out.counts[1] = nb;
        route_out.counts[2] = s_meta[3];
        route_out.counts[3] = n_leaves;
    }
}

// ============================================================================
// Kernel 2A (Multi-CU Split-Tile): Flash-Decode across ~40 MI50 CUs simultaneously
// Launch: <<<dim3(G, n_tiles), 256>>>
//   - Tiles [0 .. n_hot_tiles - 1]         : FP16 hot tokens (4 Wave64s/WG)
//   - Tiles [n_hot_tiles .. n_hot+max_sel-1]: 1 dedicated WG per unfolded KIVI-3 cold chunk
//       * K phase: 256 threads = 64 tokens x 4 lanes/tok (3-4 words/thread, 2 XOR shuffles)
//       * V phase: 256 threads = 64 tokens x 4 v_groups/tok -> bank-conflict-free LDS transpose
//   - Tile  [n_hot_tiles + max_sel]         : FP64 summary bins (+log|D|) & EM Z_g^+
// ============================================================================
struct FoldSplitPartials {
    double * m;    // [G, n_tiles]
    double * l;    // [G, n_tiles]
    double * lzp;  // [G, n_tiles]
    float  * acc;  // [G, n_tiles, d]
};

__global__ void __launch_bounds__(256) k_fold_decode_split(
    FoldKvConfig cfg,
    const float   * __restrict__ d_x_g,
    const double  * __restrict__ d_theta,
    const __half  * __restrict__ d_hot_k0,
    const __half  * __restrict__ d_hot_v,
    const int32_t * __restrict__ d_hot_pos,
    int n_hot,
    int n_hot_tiles,
    int hot_per_tile,
    int max_sel,
    int n_tiles,
    FoldColdArchiveView cold,
    FoldTreeDeviceView  tree,
    FoldRouteResult     route_in,
    FoldSplitPartials   parts,
    FoldHeadStrides     hs
) {
    const int kvh     = blockIdx.z;
    if (kvh > 0) {
        d_x_g             += (size_t) kvh * hs.x_g;
        d_hot_k0          += (size_t) kvh * hs.hot_kv;
        d_hot_v           += (size_t) kvh * hs.hot_kv;
        cold.k_codes      += (size_t) kvh * hs.k_codes;
        cold.k_low        += (size_t) kvh * hs.k_meta;
        cold.k_alpha      += (size_t) kvh * hs.k_meta;
        cold.v_codes      += (size_t) kvh * hs.k_codes;
        cold.v_low        += (size_t) kvh * hs.v_meta;
        cold.v_alpha      += (size_t) kvh * hs.v_meta;
        tree.k_min        += (size_t) kvh * hs.tree_vec;
        tree.k_max        += (size_t) kvh * hs.tree_vec;
        tree.sum_k        += (size_t) kvh * hs.tree_vec;
        tree.sum_v        += (size_t) kvh * hs.tree_vec;
        tree.count        += (size_t) kvh * hs.tree_i32;
        tree.tok_start    += (size_t) kvh * hs.tree_i32;
        tree.chunk_start  += (size_t) kvh * hs.tree_i32;
        tree.left         += (size_t) kvh * hs.tree_i32;
        tree.right        += (size_t) kvh * hs.tree_i32;
        tree.leaf_ids     += (size_t) kvh * hs.leaf_ids;
        route_in.selected_chunks += (size_t) kvh * hs.sel_chunks;
        route_in.bin_node_ids    += (size_t) kvh * hs.bin_ids;
        route_in.counts          += (size_t) kvh * hs.counts;
        parts.m           += (size_t) kvh * hs.part_tiles;
        parts.l           += (size_t) kvh * hs.part_tiles;
        parts.lzp         += (size_t) kvh * hs.part_tiles;
        parts.acc         += (size_t) kvh * hs.part_acc;
    }
    const int g       = blockIdx.x;
    const int tile_id = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 6; // 0..3
    const int lane    = tid & 63; // 0..63
    const int d       = cfg.d;
    const int words   = fold_kivi3_words(d);
    const int n_v_groups = d / FOLD_V_GROUP_SIZE;
    const int c_iters = d >> 6;
    constexpr int MAX_C_ITERS = FOLD_MAX_D / 64;

    const size_t pt_idx  = (size_t) g * (size_t) n_tiles + (size_t) tile_id;
    float * dst_acc = parts.acc + pt_idx * (size_t) d;

    __shared__ float  s_x[FOLD_MAX_D];
    __shared__ double s_theta[FOLD_MAX_D / 2];
    __shared__ float  s_w[FOLD_DEC_WARPS][64];
    __shared__ __half s_klow[FOLD_MAX_D];
    __shared__ __half s_kalpha[FOLD_MAX_D];
    __shared__ __half s_v_tile[64][130]; // 16.25 KiB, odd 65-bank stride -> 0 conflicts
    __shared__ float  s_v_half[128];
    __shared__ double s_warp_m[FOLD_DEC_WARPS];
    __shared__ double s_warp_l[FOLD_DEC_WARPS];
    __shared__ double s_warp_lzp[FOLD_DEC_WARPS];
    __shared__ float  s_warp_acc[FOLD_DEC_WARPS][FOLD_MAX_D];

    const int bin_tile = n_hot_tiles + max_sel;

    // Early exit for unused cold tiles (zero GPU->CPU sync required)
    if (tile_id >= n_hot_tiles && tile_id < bin_tile) {
        const int si = tile_id - n_hot_tiles;
        if (si >= route_in.counts[0]) {
            if (tid == 0) {
                parts.m[pt_idx]   = -INFINITY;
                parts.l[pt_idx]   = 0.0;
                parts.lzp[pt_idx] = -INFINITY;
            }
            return;
        }
    }

    for (int c = tid; c < d; c += 256) {
        s_x[c] = d_x_g[g * d + c];
    }
    if (!cfg.post_rope_keys && d_theta != nullptr) {
        for (int m = tid; m < d / 2; m += 256) {
            s_theta[m] = d_theta[m];
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Case A: Hot-token tile [0 .. n_hot_tiles - 1]
    // ------------------------------------------------------------------------
    if (tile_id < n_hot_tiles) {
        const int t_start = tile_id * hot_per_tile;
        const int t_end   = min(n_hot, t_start + hot_per_tile);
        double m_w = -INFINITY;
        double l_w = 0.0;
        float  acc_v[MAX_C_ITERS];
#pragma unroll
        for (int ci = 0; ci < MAX_C_ITERS; ++ci) acc_v[ci] = 0.0f;

        for (int base = t_start + warp * 64; base < t_end; base += FOLD_DEC_WARPS * 64) {
            const int idx = base + lane;
            const int tile_n = min(64, t_end - base);
            float dot = -INFINITY;
            if (idx < t_end) {
                const __half * k_row = d_hot_k0 + (size_t) idx * (size_t) d;
                float acc_k = 0.0f;
                if (cfg.post_rope_keys || d_theta == nullptr) {
                    for (int c = 0; c < d; c += 2) {
                        acc_k += s_x[c] * __half2float(k_row[c]) + s_x[c + 1] * __half2float(k_row[c + 1]);
                    }
                } else {
                    const double pos = (double) d_hot_pos[idx];
                    for (int m = 0; m < d / 2; ++m) {
                        const float k0 = __half2float(k_row[2 * m]);
                        const float k1 = __half2float(k_row[2 * m + 1]);
                        float kr0, kr1;
                        fold_rope_pair_fast(k0, k1, pos * s_theta[m], kr0, kr1);
                        acc_k += s_x[2 * m] * kr0 + s_x[2 * m + 1] * kr1;
                    }
                }
                dot = acc_k;
            }

            const double tile_m = (double) fold_max64(dot);
            const double new_m  = tile_m > m_w ? tile_m : m_w;
            const double rescale = (m_w == -INFINITY) ? 0.0 : exp(m_w - new_m);
            const float  wf = (idx < t_end) ? expf((float) ((double) dot - new_m)) : 0.0f;
            const double tile_sum = (double) fold_sum64(wf);

            s_w[warp][lane] = wf;
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_wave_barrier();
#endif
            if (rescale != 1.0) {
                const float rs_f = (float) rescale;
                for (int ci = 0; ci < c_iters; ++ci) acc_v[ci] *= rs_f;
            }
            for (int t = 0; t < tile_n; ++t) {
                const float wt = s_w[warp][t];
                const __half * v_row = d_hot_v + (size_t) (base + t) * (size_t) d;
                for (int ci = 0; ci < c_iters; ++ci) {
                    acc_v[ci] += wt * __half2float(v_row[lane + ci * 64]);
                }
            }
            m_w = new_m;
            l_w = l_w * rescale + tile_sum;
        }

        if (lane == 0) {
            s_warp_m[warp] = m_w;
            s_warp_l[warp] = l_w;
        }
        for (int ci = 0; ci < c_iters; ++ci) {
            s_warp_acc[warp][lane + ci * 64] = acc_v[ci];
        }
        __syncthreads();

        if (warp == 0) {
            double m_all = -INFINITY;
            for (int w = 0; w < FOLD_DEC_WARPS; ++w) if (s_warp_m[w] > m_all) m_all = s_warp_m[w];
            double l_all = 0.0;
            double ws[FOLD_DEC_WARPS];
            for (int w = 0; w < FOLD_DEC_WARPS; ++w) {
                ws[w] = (s_warp_m[w] == -INFINITY) ? 0.0 : exp(s_warp_m[w] - m_all);
                l_all += s_warp_l[w] * ws[w];
            }
            for (int ci = 0; ci < c_iters; ++ci) {
                const int c = lane + ci * 64;
                float sum_c = 0.0f;
                for (int w = 0; w < FOLD_DEC_WARPS; ++w) sum_c += s_warp_acc[w][c] * (float) ws[w];
                dst_acc[c] = sum_c;
            }
            if (lane == 0) {
                parts.m[pt_idx]   = m_all;
                parts.l[pt_idx]   = l_all;
                parts.lzp[pt_idx] = -INFINITY;
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Case B: Dedicated 1-WG-per-cold-chunk tile (256 threads = 64 tok x 4 lanes)
    // ------------------------------------------------------------------------
    if (tile_id < bin_tile) {
        const int si       = tile_id - n_hot_tiles;
        const int c_idx    = route_in.selected_chunks[si];
        const int leaf_nid = tree.leaf_ids[c_idx];
        const int tok_base = tree.tok_start[leaf_nid];

        const __half * k_low_g   = cold.k_low   + (size_t) c_idx * (size_t) d;
        const __half * k_alpha_g = cold.k_alpha + (size_t) c_idx * (size_t) d;
        for (int c = tid; c < d; c += 256) {
            s_klow[c]   = k_low_g[c];
            s_kalpha[c] = k_alpha_g[c];
        }
        __syncthreads();

        // K dot product: 4 threads per token (each unpacks 3-4 words)
        const int tok = tid >> 2; // 0..63
        const int sub = tid & 3;  // 0..3
        const double pos = (double) (tok_base + tok);
        const uint32_t * k_codes = cold.k_codes + ((size_t) c_idx * FOLD_CHUNK_SIZE + (size_t) tok) * (size_t) words;

        float dot = 0.0f;
        for (int wi = sub; wi < words; wi += 4) {
            const uint32_t kw = k_codes[wi];
            int c_cur = wi * 10;
#pragma unroll
            for (int pair = 0; pair < 5; ++pair) {
                if (c_cur >= d) break;
                const int m = c_cur >> 1;
                const uint32_t q0 = fold_ubfe3(kw, (uint32_t) ((pair * 2) * 3));
                const uint32_t q1 = fold_ubfe3(kw, (uint32_t) ((pair * 2 + 1) * 3));
                const float k0 = __half2float(s_klow[c_cur])     + (float) q0 * __half2float(s_kalpha[c_cur]);
                const float k1 = __half2float(s_klow[c_cur + 1]) + (float) q1 * __half2float(s_kalpha[c_cur + 1]);
                if (cfg.post_rope_keys || d_theta == nullptr) {
                    dot += s_x[c_cur] * k0 + s_x[c_cur + 1] * k1;
                } else {
                    float kr0, kr1;
                    fold_rope_pair_fast(k0, k1, pos * s_theta[m], kr0, kr1);
                    dot += s_x[c_cur] * kr0 + s_x[c_cur + 1] * kr1;
                }
                c_cur += 2;
            }
        }
        dot += fold_xor1(dot);
        dot += fold_xor2(dot);
        if (sub == 0) {
            s_w[0][tok] = dot;
        }
        __syncthreads();

        // Wave 0 computes exact chunk softmax weights
        if (warp == 0) {
            const float d_tok = s_w[0][lane];
            const double tile_m = (double) fold_max64(d_tok);
            const float wf = expf((float) ((double) d_tok - tile_m));
            const double tile_sum = (double) fold_sum64(wf);
            s_w[1][lane] = wf;
            if (lane == 0) {
                parts.m[pt_idx]   = tile_m;
                parts.l[pt_idx]   = tile_sum;
                parts.lzp[pt_idx] = -INFINITY;
            }
        }
        __syncthreads();

        // V unpack + bank-conflict-free LDS transpose in 128-channel blocks
        const uint32_t * v_codes = cold.v_codes + ((size_t) c_idx * FOLD_CHUNK_SIZE + (size_t) tok) * (size_t) words;
        const __half   * v_low   = cold.v_low   + ((size_t) c_idx * FOLD_CHUNK_SIZE + (size_t) tok) * (size_t) n_v_groups;
        const __half   * v_alpha = cold.v_alpha + ((size_t) c_idx * FOLD_CHUNK_SIZE + (size_t) tok) * (size_t) n_v_groups;

        for (int c_blk = 0; c_blk < d; c_blk += 128) {
            const int gv = (c_blk >> 5) + sub;
            if (gv < n_v_groups) {
                const float vlo = __half2float(v_low[gv]);
                const float val = __half2float(v_alpha[gv]);
                const int base_c = gv * FOLD_V_GROUP_SIZE;
                int v_wi   = base_c / 10;
                int v_slot = base_c % 10;
                uint32_t v_word = v_codes[v_wi];
                const int dst_col = sub * FOLD_V_GROUP_SIZE;
#pragma unroll
                for (int i = 0; i < FOLD_V_GROUP_SIZE; ++i) {
                    const uint32_t qv = fold_ubfe3(v_word, (uint32_t) (v_slot * 3));
                    s_v_tile[tok][dst_col + i] = __float2half(vlo + (float) qv * val);
                    if (++v_slot == 10) {
                        v_slot = 0;
                        ++v_wi;
                        if (v_wi < words) v_word = v_codes[v_wi];
                    }
                }
            }
            __syncthreads();

            const int ch     = tid & 127;
            const int half_t = tid >> 7; // 0: t=0..31, 1: t=32..63
            const int t0     = half_t * 32;
            float sum = 0.0f;
            if (c_blk + ch < d) {
#pragma unroll 8
                for (int t = 0; t < 32; ++t) {
                    sum += s_w[1][t0 + t] * __half2float(s_v_tile[t0 + t][ch]);
                }
            }
            if (half_t == 1) s_v_half[ch] = sum;
            __syncthreads();
            if (half_t == 0 && c_blk + ch < d) {
                dst_acc[c_blk + ch] = sum + s_v_half[ch];
            }
            if (c_blk + 128 < d) __syncthreads();
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Case C: Multi-tile summary-bin tiles (tile_id >= bin_tile)
    // ------------------------------------------------------------------------
    const int n_bin_tiles = n_tiles - bin_tile;
    const int b_tile      = tile_id - bin_tile;
    const int n_bins      = route_in.counts[1];
    double m_bw = -INFINITY;
    double l_bw = 0.0;
    double lzp_w = -INFINITY;
    float  acc_v[MAX_C_ITERS];
#pragma unroll
    for (int ci = 0; ci < MAX_C_ITERS; ++ci) acc_v[ci] = 0.0f;

    for (int bi = b_tile * FOLD_DEC_WARPS + warp; bi < n_bins; bi += n_bin_tiles * FOLD_DEC_WARPS) {
        const int nid = route_in.bin_node_ids[bi];
        const double cnt = (double) tree.count[nid];
        const double inv_cnt = 1.0 / cnt;
        const double * sk     = tree.sum_k + (size_t) nid * (size_t) d;
        const double * sv_bin = tree.sum_v + (size_t) nid * (size_t) d;
        const __half * kmin   = tree.k_min + (size_t) nid * (size_t) d;
        const __half * kmax   = tree.k_max + (size_t) nid * (size_t) d;

        double part_z = 0.0, part_lo = 0.0, part_hi = 0.0;
        for (int ci = 0; ci < c_iters; ++ci) {
            const int c = lane + ci * 64;
            const double xc = (double) s_x[c];
            part_z += xc * (sk[c] * inv_cnt);
            const double p0 = xc * (double) __half2float(kmin[c]);
            const double p1 = xc * (double) __half2float(kmax[c]);
            part_lo += p0 < p1 ? p0 : p1;
            part_hi += p0 > p1 ? p0 : p1;
        }
        const double z_bar = fold_sum64_d(part_z);
        const double lo    = fold_sum64_d(part_lo);
        const double hi    = fold_sum64_d(part_hi);
        const double log_cnt = log(cnt);

        const double em_term = log_cnt + fold_log_em_d(z_bar, lo, hi);
        lzp_w = fold_logaddexp_d(lzp_w, em_term);

        if (cfg.eta == 1) {
            const double z_bin_w = z_bar + log_cnt;
            const double new_m   = z_bin_w > m_bw ? z_bin_w : m_bw;
            const double rescale = (m_bw == -INFINITY) ? 0.0 : exp(m_bw - new_m);
            const double wb      = exp(z_bin_w - new_m);
            const float  rs_f    = (float) rescale;
            const float  wb_f    = (float) (wb * inv_cnt);
            for (int ci = 0; ci < c_iters; ++ci) {
                const int c = lane + ci * 64;
                acc_v[ci] = acc_v[ci] * rs_f + wb_f * (float) sv_bin[c];
            }
            m_bw = new_m;
            l_bw = l_bw * rescale + wb;
        }
    }

    if (lane == 0) {
        s_warp_m[warp]   = m_bw;
        s_warp_l[warp]   = l_bw;
        s_warp_lzp[warp] = lzp_w;
    }
    for (int ci = 0; ci < c_iters; ++ci) {
        s_warp_acc[warp][lane + ci * 64] = acc_v[ci];
    }
    __syncthreads();

    if (warp == 0) {
        double m_all = -INFINITY;
        double lzp_all = -INFINITY;
        for (int w = 0; w < FOLD_DEC_WARPS; ++w) {
            if (s_warp_m[w] > m_all) m_all = s_warp_m[w];
            lzp_all = fold_logaddexp_d(lzp_all, s_warp_lzp[w]);
        }
        double l_all = 0.0;
        double ws[FOLD_DEC_WARPS];
        for (int w = 0; w < FOLD_DEC_WARPS; ++w) {
            ws[w] = (s_warp_m[w] == -INFINITY) ? 0.0 : exp(s_warp_m[w] - m_all);
            l_all += s_warp_l[w] * ws[w];
        }
        for (int ci = 0; ci < c_iters; ++ci) {
            const int c = lane + ci * 64;
            float sum_c = 0.0f;
            for (int w = 0; w < FOLD_DEC_WARPS; ++w) sum_c += s_warp_acc[w][c] * (float) ws[w];
            dst_acc[c] = sum_c;
        }
        if (lane == 0) {
            parts.m[pt_idx]   = m_all;
            parts.l[pt_idx]   = l_all;
            parts.lzp[pt_idx] = lzp_all;
        }
    }
}

// ============================================================================
// Kernel 2B (Fused): Combine Split-Tile Partials in FP64 + Emit Output, EM & W_O Layer Certs
// Launch: <<<1, G * 64>>> (1 Wave64 per query head, zero 3rd kernel launch)
// ============================================================================
__global__ void __launch_bounds__(1024) k_fold_decode_combine(
    FoldKvConfig cfg,
    const float * __restrict__ d_x_g,
    const float * __restrict__ d_w_o_op_norms,
    int n_tiles,
    int bin_tile,
    double eps_k,
    double eps_v,
    double v_delta,
    FoldRouteResult   route_in,
    FoldSplitPartials parts,
    const float     * __restrict__ d_gate,
    float           * __restrict__ d_out_y,
    FoldCertDeviceOut cert_out,
    FoldHeadStrides   hs
) {
    const int kvh  = blockIdx.x;
    if (kvh > 0) {
        d_x_g                 += (size_t) kvh * hs.x_g;
        route_in.counts       += (size_t) kvh * hs.counts;
        parts.m               += (size_t) kvh * hs.part_tiles;
        parts.l               += (size_t) kvh * hs.part_tiles;
        parts.lzp             += (size_t) kvh * hs.part_tiles;
        parts.acc             += (size_t) kvh * hs.part_acc;
        if (d_gate) d_gate    += (size_t) kvh * hs.out_y;
        d_out_y               += (size_t) kvh * hs.out_y;
        if (cert_out.log_z_hat)   cert_out.log_z_hat   += (size_t) kvh * hs.cert_g;
        if (cert_out.log_z_plus)  cert_out.log_z_plus  += (size_t) kvh * hs.cert_g;
        if (cert_out.kl_upper_L)  cert_out.kl_upper_L  += (size_t) kvh * hs.cert_g;
        if (cert_out.fp_l2_bound) cert_out.fp_l2_bound += (size_t) kvh * hs.cert_g;
    }
    const int tid  = threadIdx.x;
    const int g    = tid >> 6;
    const int lane = tid & 63;
    const int G    = cfg.n_query_heads;
    const int d    = cfg.d;
    const int c_iters = d >> 6;
    const size_t base_pt = (size_t) g * (size_t) n_tiles;

    __shared__ double s_ynorm[FOLD_MAX_G];
    __shared__ double s_fpb[FOLD_MAX_G];
    __shared__ double s_kl[FOLD_MAX_G];

    // 1. Merge active tiles [0 .. bin_tile - 1] (hot + cold) -> exact log_z_I
    double m_act = -INFINITY;
    for (int t = 0; t < bin_tile; ++t) {
        const double mt = parts.m[base_pt + t];
        if (mt > m_act) m_act = mt;
    }
    double sum_exp_act = 0.0;
    for (int t = 0; t < bin_tile; ++t) {
        const double mt = parts.m[base_pt + t];
        if (mt != -INFINITY) sum_exp_act += parts.l[base_pt + t] * exp(mt - m_act);
    }
    const double log_z_I = m_act + log(sum_exp_act);

    // 2. Merge multi-tile summary bins [bin_tile .. n_tiles - 1]
    const int n_bins = route_in.counts[1];
    double m_bin   = -INFINITY;
    double lzp_bin = -INFINITY;
    for (int t = bin_tile; t < n_tiles; ++t) {
        const double mt = parts.m[base_pt + t];
        if (mt > m_bin) m_bin = mt;
        lzp_bin = fold_logaddexp_d(lzp_bin, parts.lzp[base_pt + t]);
    }
    const double log_z_plus = fold_logaddexp_d(log_z_I, lzp_bin);

    const bool use_bin = (cfg.eta == 1 && n_bins > 0 && m_bin != -INFINITY);
    const double m_all = (use_bin && m_bin > m_act) ? m_bin : m_act;

    double sum_exp_all = 0.0;
    const int end_t = use_bin ? n_tiles : bin_tile;
    for (int t = 0; t < end_t; ++t) {
        const double mt = parts.m[base_pt + t];
        if (mt != -INFINITY) sum_exp_all += parts.l[base_pt + t] * exp(mt - m_all);
    }
    const double inv_z = 1.0 / sum_exp_all;

    double x_norm_sq = 0.0;
    double y_norm_sq = 0.0;
    for (int ci = 0; ci < c_iters; ++ci) {
        const int c = lane + ci * 64;
        double sum_c = 0.0;
        for (int t = 0; t < end_t; ++t) {
            const double mt = parts.m[base_pt + t];
            if (mt != -INFINITY) {
                const double wt = exp(mt - m_all);
                sum_c += (double) parts.acc[(base_pt + t) * (size_t) d + (size_t) c] * wt;
            }
        }
        const float yv = (float) (sum_c * inv_z);
        float out_v = yv;
        if (d_gate != nullptr) {
            out_v *= 1.0f / (1.0f + expf(-d_gate[g * d + c]));
        }
        d_out_y[g * d + c] = out_v;
        const double yd = (double) yv;
        y_norm_sq += yd * yd;
        const double xc = (double) d_x_g[g * d + c];
        x_norm_sq += xc * xc;
    }
    const double x_norm = sqrt(fold_sum64_d(x_norm_sq));
    const double y_norm = sqrt(fold_sum64_d(y_norm_sq));

    if (lane == 0) {
        const double log_z_hat = use_bin ? (m_all + log(sum_exp_all)) : log_z_I;
        const double kl_L = fmax(0.0, log_z_plus - log_z_hat);
        const double delta_g = x_norm * eps_k;
        const double fp_b = fold_certified_fp_l2_d(kl_L, delta_g, cfg.eta, eps_v, v_delta);
        if (cert_out.log_z_hat)   cert_out.log_z_hat[g]   = log_z_hat;
        if (cert_out.log_z_plus)  cert_out.log_z_plus[g]  = log_z_plus;
        if (cert_out.kl_upper_L)  cert_out.kl_upper_L[g]  = kl_L;
        if (cert_out.fp_l2_bound) cert_out.fp_l2_bound[g] = fp_b;
        s_ynorm[g] = y_norm;
        s_fpb[g]   = fp_b;
        s_kl[g]    = kl_L;
    }

    if (cert_out.layer_abs_l2 != nullptr && d_w_o_op_norms != nullptr) {
        __syncthreads();
        if (tid == 0) {
            double abs_b = 0.0;
            double ref_norm_lo = 0.0;
            double max_kl = 0.0;
            bool rel_ok = true;
            for (int hg = 0; hg < G; ++hg) {
                const double wg = (double) d_w_o_op_norms[hg];
                const double eb = s_fpb[hg];
                const double kl = s_kl[hg];
                abs_b += wg * eb;
                if (kl > max_kl) max_kl = kl;
                if (rel_ok) {
                    if (s_ynorm[hg] > eb) ref_norm_lo += wg * (s_ynorm[hg] - eb);
                    else                  rel_ok = false;
                }
            }
            cert_out.layer_abs_l2[0]  = abs_b;
            cert_out.layer_rel_l2[0]  = (rel_ok && ref_norm_lo > 0.0) ? (abs_b / ref_norm_lo) : -1.0;
            cert_out.max_head_kl_L[0] = max_kl;
        }
    }
}

struct FoldSplitScratchBuf {
    double * m   = nullptr;
    double * l   = nullptr;
    double * lzp = nullptr;
    float  * acc = nullptr;
    size_t   cap_tiles = 0;
    size_t   cap_acc   = 0;
    int      dev       = -1;

    hipError_t ensure(size_t need_tiles, size_t need_acc) {
        int cur_dev = 0;
        hipError_t e = hipGetDevice(&cur_dev);
        if (e != hipSuccess) return e;
        if (dev != cur_dev) {
            if (m)   (void) hipFree(m);
            if (l)   (void) hipFree(l);
            if (lzp) (void) hipFree(lzp);
            if (acc) (void) hipFree(acc);
            m = l = lzp = nullptr;
            acc = nullptr;
            cap_tiles = cap_acc = 0;
            dev = cur_dev;
        }
        if (need_tiles > cap_tiles) {
            if (m)   (void) hipFree(m);
            if (l)   (void) hipFree(l);
            if (lzp) (void) hipFree(lzp);
            cap_tiles = std::max<size_t>(need_tiles, 512);
            e = hipMalloc(&m,   cap_tiles * sizeof(double)); if (e != hipSuccess) return e;
            e = hipMalloc(&l,   cap_tiles * sizeof(double)); if (e != hipSuccess) return e;
            e = hipMalloc(&lzp, cap_tiles * sizeof(double)); if (e != hipSuccess) return e;
        }
        if (need_acc > cap_acc) {
            if (acc) (void) hipFree(acc);
            cap_acc = std::max<size_t>(need_acc, 512 * 256);
            e = hipMalloc(&acc, cap_acc * sizeof(float)); if (e != hipSuccess) return e;
        }
        return hipSuccess;
    }
};

static FoldSplitScratchBuf g_fold_split_scratch;

} // namespace

hipError_t fold_kv_pack_kivi3_leaf(
    const __half * d_k0_chunk,
    const __half * d_v_chunk,
    const double * d_theta,
    int            d,
    int            chunk_idx,
    int            tok_start,
    int            leaf_node_id,
    FoldColdArchiveView cold,
    FoldTreeDeviceView  tree,
    float        * d_eps_out,
    hipStream_t    stream
) {
    hipLaunchKernelGGL(
        k_fold_pack_kivi3_leaf, dim3(1), dim3(64), 0, stream,
        d_k0_chunk, d_v_chunk, d_theta, d, chunk_idx, tok_start, leaf_node_id,
        cold, tree, d_eps_out
    );
    return hipGetLastError();
}

hipError_t fold_kv_route(
    const FoldKvConfig & cfg,
    const float        * d_x_g,
    const int8_t       * d_zeta_i8,
    const float        * d_zeta_scale,
    const float        * d_zeta_f32,
    const float        * d_mu_term,
    const float        * d_w_o_op_norms,
    const uint8_t      * d_lru_resident,
    float                lru_lambda,
    int                  root_node_id,
    int                  num_cold_chunks,
    int                  decode_step_t,
    int                  eff_P,
    FoldTreeDeviceView   tree,
    FoldRadarView        radar,
    FoldRouteResult      route_out,
    hipStream_t          stream
) {
    hipLaunchKernelGGL(
        k_fold_route, dim3(1), dim3(512), 0, stream,
        cfg, d_x_g, d_zeta_i8, d_zeta_scale, d_zeta_f32, d_mu_term,
        d_w_o_op_norms, d_lru_resident, lru_lambda, root_node_id,
        num_cold_chunks, decode_step_t, eff_P, tree, radar, route_out,
        FoldHeadStrides{}
    );
    return hipGetLastError();
}

hipError_t fold_kv_decode(
    const FoldKvConfig & cfg,
    const float        * d_x_g,
    const double       * d_theta,
    const float        * d_w_o_op_norms,
    const __half       * d_hot_k0,
    const __half       * d_hot_v,
    const int32_t      * d_hot_pos,
    int                  n_hot,
    double               eps_k,
    double               eps_v,
    double               v_delta,
    FoldColdArchiveView  cold,
    FoldTreeDeviceView   tree,
    FoldRouteResult      route_in,
    float              * d_out_y,
    FoldCertDeviceOut    cert_out,
    hipStream_t          stream
) {
    const int n_hot_tiles  = std::max(1, std::min(8, (n_hot + 127) / 128));
    const int hot_per_tile = ((n_hot + n_hot_tiles - 1) / n_hot_tiles + 63) & ~63;
    const int max_sel      = std::min(cfg.P, FOLD_MAX_BEAM_J);
    const int bin_tile     = n_hot_tiles + max_sel;
    const int n_bin_tiles  = 4;
    const int n_tiles      = bin_tile + n_bin_tiles;

    const size_t total_tiles = (size_t) cfg.n_query_heads * (size_t) n_tiles;
    hipError_t err = g_fold_split_scratch.ensure(total_tiles, total_tiles * (size_t) cfg.d);
    if (err != hipSuccess) return err;

    FoldSplitPartials parts{
        g_fold_split_scratch.m,
        g_fold_split_scratch.l,
        g_fold_split_scratch.lzp,
        g_fold_split_scratch.acc
    };

    hipLaunchKernelGGL(
        k_fold_decode_split, dim3(cfg.n_query_heads, n_tiles, 1), dim3(256), 0, stream,
        cfg, d_x_g, d_theta, d_hot_k0, d_hot_v, d_hot_pos,
        n_hot, n_hot_tiles, hot_per_tile, max_sel, n_tiles,
        cold, tree, route_in, parts, FoldHeadStrides{}
    );
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        k_fold_decode_combine, dim3(1), dim3(cfg.n_query_heads * 64), 0, stream,
        cfg, d_x_g, d_w_o_op_norms, n_tiles, bin_tile, eps_k, eps_v, v_delta,
        route_in, parts, nullptr, d_out_y, cert_out, FoldHeadStrides{}
    );
    return hipGetLastError();
}

// ============================================================================
// g9core Stateful Batched FoldKvCache runtime helpers (all n_head_kv in parallel)
// ============================================================================
namespace {

// Fused batched KIVI-3 pack + outward FP16 AABB + FP64 monoid + full-d Rademacher sketch & std
// Launch: <<<dim3(num_new_chunks, n_head_kv), 64>>> (zero intermediate chunk gather!)
__global__ void __launch_bounds__(64) k_fold_pack_batch(
    const __half * __restrict__ d_K, // [n_kv, n_head_kv, d]
    const __half * __restrict__ d_V, // [n_kv, n_head_kv, d]
    int n_head_kv,
    int d,
    int r_sk,
    int s_sink,
    int start_chunk,
    FoldColdArchiveView cold,
    FoldTreeDeviceView  tree,
    FoldRadarView       radar,
    FoldHeadStrides     hs
) {
    const int ci  = start_chunk + blockIdx.x;
    const int kvh = blockIdx.y;
    const int t   = threadIdx.x; // 0..63
    const int tok_start    = s_sink + ci * FOLD_CHUNK_SIZE;
    const int leaf_node_id = ci; // leaves live permanently at [0 .. max_chunks - 1]
    const int words        = fold_kivi3_words(d);
    const int n_v_groups   = d / FOLD_V_GROUP_SIZE;

    if (kvh > 0) {
        cold.k_codes      += (size_t) kvh * hs.k_codes;
        cold.k_low        += (size_t) kvh * hs.k_meta;
        cold.k_alpha      += (size_t) kvh * hs.k_meta;
        cold.v_codes      += (size_t) kvh * hs.k_codes;
        cold.v_low        += (size_t) kvh * hs.v_meta;
        cold.v_alpha      += (size_t) kvh * hs.v_meta;
        tree.k_min        += (size_t) kvh * hs.tree_vec;
        tree.k_max        += (size_t) kvh * hs.tree_vec;
        tree.sum_k        += (size_t) kvh * hs.tree_vec;
        tree.sum_v        += (size_t) kvh * hs.tree_vec;
        tree.count        += (size_t) kvh * hs.tree_i32;
        tree.tok_start    += (size_t) kvh * hs.tree_i32;
        tree.chunk_start  += (size_t) kvh * hs.tree_i32;
        tree.left         += (size_t) kvh * hs.tree_i32;
        tree.right        += (size_t) kvh * hs.tree_i32;
        tree.leaf_ids     += (size_t) kvh * hs.leaf_ids;
        radar.sketch_a_i8  += (size_t) kvh * hs.radar_vec;
        radar.sketch_scale += (size_t) kvh * hs.radar_sc;
        radar.sketch_std   += (size_t) kvh * hs.radar_vec;
    }

    const size_t tok_stride = (size_t) n_head_kv * (size_t) d;
    const __half * k_src = d_K + (size_t) (tok_start + t) * tok_stride + (size_t) kvh * (size_t) d;
    const __half * v_src = d_V + (size_t) (tok_start + t) * tok_stride + (size_t) kvh * (size_t) d;

    uint32_t * k_codes_row = cold.k_codes + ((size_t) ci * FOLD_CHUNK_SIZE + (size_t) t) * (size_t) words;
    __half   * k_low_c     = cold.k_low   + (size_t) ci * (size_t) d;
    __half   * k_alpha_c   = cold.k_alpha + (size_t) ci * (size_t) d;
    uint32_t * v_codes_row = cold.v_codes + ((size_t) ci * FOLD_CHUNK_SIZE + (size_t) t) * (size_t) words;
    __half   * v_low_row   = cold.v_low   + ((size_t) ci * FOLD_CHUNK_SIZE + (size_t) t) * (size_t) n_v_groups;
    __half   * v_alpha_row = cold.v_alpha + ((size_t) ci * FOLD_CHUNK_SIZE + (size_t) t) * (size_t) n_v_groups;

    __half * node_k_min = tree.k_min + (size_t) leaf_node_id * (size_t) d;
    __half * node_k_max = tree.k_max + (size_t) leaf_node_id * (size_t) d;
    double * node_sum_k = tree.sum_k + (size_t) leaf_node_id * (size_t) d;
    double * node_sum_v = tree.sum_v + (size_t) leaf_node_id * (size_t) d;

    // Accumulate full-d Rademacher sketch projection per token (r in [0..r_sk-1])
    float tok_sk[FOLD_MAX_SKETCH_R];
    for (int r = 0; r < r_sk; ++r) tok_sk[r] = 0.0f;

    uint32_t cur_k_word = 0u;
    int k_word_idx = 0;
    int k_slot = 0;

    for (int c = 0; c < d; ++c) {
        const float kf = __half2float(k_src[c]);
        const float lo_f = fold_min64(kf);
        const float hi_f = fold_max64(kf);
        const __half h_lo = __float2half(lo_f);
        const float lo_q = __half2float(h_lo);
        const float span = hi_f - lo_q;
        const __half h_al = __float2half(span > 0.0f ? (span / 7.0f) : 0.0f);
        const float al_q = __half2float(h_al);

        if (t == 0) {
            k_low_c[c]   = h_lo;
            k_alpha_c[c] = h_al;
        }
        const uint32_t qk = (al_q > 0.0f)
            ? (uint32_t) min(7, max(0, (int) floorf((kf - lo_q) / al_q + 0.5f)))
            : 0u;
        cur_k_word |= (qk << (k_slot * 3));
        if (++k_slot == 10) {
            k_codes_row[k_word_idx++] = cur_k_word;
            cur_k_word = 0u;
            k_slot = 0;
        }

        const double kq = (double) lo_q + (double) qk * (double) al_q;
        const int r = c & (r_sk - 1);
        const int m = c / r_sk;
        tok_sk[r] += fold_rademacher_sign(r, m) * (float) kq;

        const float min_r = fold_min64((float) kq);
        const float max_r = fold_max64((float) kq);
        const double sum_r = fold_sum64_d(kq);
        if (t == 0) {
            node_k_min[c] = fold_f32_to_f16_down(nextafterf(min_r, -INFINITY));
            node_k_max[c] = fold_f32_to_f16_up(nextafterf(max_r,  INFINITY));
            node_sum_k[c] = sum_r;
        }
    }
    if (k_slot > 0) k_codes_row[k_word_idx] = cur_k_word;

    // Emit full-d Rademacher chunk mean & exact per-chunk std into radar
    __shared__ float s_sk_mean[FOLD_MAX_SKETCH_R];
    __shared__ float s_sk_std[FOLD_MAX_SKETCH_R];
    for (int r = 0; r < r_sk; ++r) {
        const float v = tok_sk[r];
        const float mean_r = fold_sum64(v) * (1.0f / (float) FOLD_CHUNK_SIZE);
        const float diff = v - mean_r;
        const float var_r = fold_sum64(diff * diff) * (1.0f / (float) FOLD_CHUNK_SIZE);
        if (t == 0) {
            s_sk_mean[r] = mean_r;
            s_sk_std[r]  = sqrtf(fmaxf(0.0f, var_r));
        }
    }
    __syncthreads();
    {
        const float mv = (t < r_sk) ? s_sk_mean[t] : 0.0f;
        const float amax = fmaxf(1e-6f, fold_max64(fabsf(mv)));
        const float sc = amax / 127.0f;
        if (t == 0) radar.sketch_scale[ci] = sc;
        if (t < r_sk) {
            radar.sketch_a_i8[(size_t) ci * r_sk + t] = (int8_t) min(127, max(-127, (int) lrintf(mv / sc)));
            radar.sketch_std[(size_t) ci * r_sk + t]  = __float2half(s_sk_std[t]);
        }
    }

    // KIVI per-token group-32 3-bit value quantization + FP64 sum_v
    uint32_t cur_v_word = 0u;
    int v_word_idx = 0;
    int v_slot = 0;
    for (int g = 0; g < n_v_groups; ++g) {
        const int base_c = g * FOLD_V_GROUP_SIZE;
        float vlo = INFINITY, vhi = -INFINITY;
        for (int i = 0; i < FOLD_V_GROUP_SIZE; ++i) {
            const float vf = __half2float(v_src[base_c + i]);
            vlo = fminf(vlo, vf);
            vhi = fmaxf(vhi, vf);
        }
        const __half h_vlo = __float2half(vlo);
        const float lo_q = __half2float(h_vlo);
        const float vspan = vhi - lo_q;
        const __half h_val = __float2half(vspan > 0.0f ? (vspan / 7.0f) : 0.0f);
        const float al_q = __half2float(h_val);
        v_low_row[g]   = h_vlo;
        v_alpha_row[g] = h_val;
        for (int i = 0; i < FOLD_V_GROUP_SIZE; ++i) {
            const int c = base_c + i;
            const float vf = __half2float(v_src[c]);
            const uint32_t qv = (al_q > 0.0f)
                ? (uint32_t) min(7, max(0, (int) floorf((vf - lo_q) / al_q + 0.5f)))
                : 0u;
            cur_v_word |= (qv << (v_slot * 3));
            if (++v_slot == 10) {
                v_codes_row[v_word_idx++] = cur_v_word;
                cur_v_word = 0u;
                v_slot = 0;
            }
            const double vq = (double) lo_q + (double) qv * (double) al_q;
            const double sum_vc = fold_sum64_d(vq);
            if (t == 0) node_sum_v[c] = sum_vc;
        }
    }
    if (v_slot > 0) v_codes_row[v_word_idx] = cur_v_word;

    if (t == 0) {
        tree.count[leaf_node_id]       = FOLD_CHUNK_SIZE;
        tree.tok_start[leaf_node_id]   = tok_start;
        tree.chunk_start[leaf_node_id] = ci;
        tree.left[leaf_node_id]        = -1;
        tree.right[leaf_node_id]       = -1;
        tree.leaf_ids[ci]              = leaf_node_id;
    }
}

__global__ void __launch_bounds__(64) k_fold_merge_tree_level_batch(
    FoldTreeDeviceView tree,
    FoldHeadStrides    hs,
    int d,
    const int3 * __restrict__ jobs,
    int n_jobs
) {
    const int job_idx = blockIdx.x;
    if (job_idx >= n_jobs) return;
    const int kvh  = blockIdx.y;
    const int lane = threadIdx.x;
    const int3 job = jobs[job_idx];
    const int l_nid = job.x, r_nid = job.y, dst_nid = job.z;
    if (kvh > 0) {
        tree.k_min       += (size_t) kvh * hs.tree_vec;
        tree.k_max       += (size_t) kvh * hs.tree_vec;
        tree.sum_k       += (size_t) kvh * hs.tree_vec;
        tree.sum_v       += (size_t) kvh * hs.tree_vec;
        tree.count       += (size_t) kvh * hs.tree_i32;
        tree.tok_start   += (size_t) kvh * hs.tree_i32;
        tree.chunk_start += (size_t) kvh * hs.tree_i32;
        tree.left        += (size_t) kvh * hs.tree_i32;
        tree.right       += (size_t) kvh * hs.tree_i32;
    }
    for (int c = lane; c < d; c += 64) {
        const __half lmin = tree.k_min[(size_t) l_nid * d + c], rmin = tree.k_min[(size_t) r_nid * d + c];
        const __half lmax = tree.k_max[(size_t) l_nid * d + c], rmax = tree.k_max[(size_t) r_nid * d + c];
        tree.k_min[(size_t) dst_nid * d + c] = (__half2float(lmin) < __half2float(rmin)) ? lmin : rmin;
        tree.k_max[(size_t) dst_nid * d + c] = (__half2float(lmax) > __half2float(rmax)) ? lmax : rmax;
        tree.sum_k[(size_t) dst_nid * d + c] = tree.sum_k[(size_t) l_nid * d + c] + tree.sum_k[(size_t) r_nid * d + c];
        tree.sum_v[(size_t) dst_nid * d + c] = tree.sum_v[(size_t) l_nid * d + c] + tree.sum_v[(size_t) r_nid * d + c];
    }
    if (lane == 0) {
        tree.count[dst_nid]       = tree.count[l_nid] + tree.count[r_nid];
        tree.tok_start[dst_nid]   = tree.tok_start[l_nid];
        tree.chunk_start[dst_nid] = tree.chunk_start[l_nid];
        tree.left[dst_nid]        = l_nid;
        tree.right[dst_nid]       = r_nid;
    }
}

struct FoldSpineIds {
    int ids[24];
    int count;
};

__global__ void __launch_bounds__(64) k_fold_build_spine_batch(
    FoldTreeDeviceView tree,
    FoldHeadStrides    hs,
    int d,
    FoldSpineIds       sp,
    int spine_base
) {
    if (sp.count <= 1) return;
    const int kvh  = blockIdx.y;
    const int lane = threadIdx.x;
    if (kvh > 0) {
        tree.k_min       += (size_t) kvh * hs.tree_vec;
        tree.k_max       += (size_t) kvh * hs.tree_vec;
        tree.sum_k       += (size_t) kvh * hs.tree_vec;
        tree.sum_v       += (size_t) kvh * hs.tree_vec;
        tree.count       += (size_t) kvh * hs.tree_i32;
        tree.tok_start   += (size_t) kvh * hs.tree_i32;
        tree.chunk_start += (size_t) kvh * hs.tree_i32;
        tree.left        += (size_t) kvh * hs.tree_i32;
        tree.right       += (size_t) kvh * hs.tree_i32;
    }
    for (int c = lane; c < d; c += 64) {
        const int r0 = sp.ids[sp.count - 1];
        __half cur_min = tree.k_min[(size_t) r0 * d + c];
        __half cur_max = tree.k_max[(size_t) r0 * d + c];
        double cur_sk  = tree.sum_k[(size_t) r0 * d + c];
        double cur_sv  = tree.sum_v[(size_t) r0 * d + c];
        int sp_nid = spine_base;
        for (int fi = sp.count - 2; fi >= 0; --fi) {
            const int l_id = sp.ids[fi];
            const __half lmin = tree.k_min[(size_t) l_id * d + c];
            const __half lmax = tree.k_max[(size_t) l_id * d + c];
            cur_min = (__half2float(lmin) < __half2float(cur_min)) ? lmin : cur_min;
            cur_max = (__half2float(lmax) > __half2float(cur_max)) ? lmax : cur_max;
            cur_sk += tree.sum_k[(size_t) l_id * d + c];
            cur_sv += tree.sum_v[(size_t) l_id * d + c];
            const int dst_nid = sp_nid++;
            tree.k_min[(size_t) dst_nid * d + c] = cur_min;
            tree.k_max[(size_t) dst_nid * d + c] = cur_max;
            tree.sum_k[(size_t) dst_nid * d + c] = cur_sk;
            tree.sum_v[(size_t) dst_nid * d + c] = cur_sv;
        }
    }
    if (lane == 0) {
        int r_id = sp.ids[sp.count - 1];
        int cur_cnt = tree.count[r_id];
        int sp_nid = spine_base;
        for (int fi = sp.count - 2; fi >= 0; --fi) {
            const int l_id = sp.ids[fi];
            const int dst_nid = sp_nid++;
            cur_cnt += tree.count[l_id];
            tree.count[dst_nid]       = cur_cnt;
            tree.tok_start[dst_nid]   = tree.tok_start[l_id];
            tree.chunk_start[dst_nid] = tree.chunk_start[l_id];
            tree.left[dst_nid]        = l_id;
            tree.right[dst_nid]       = r_id;
            r_id = dst_nid;
        }
    }
}

__global__ void __launch_bounds__(256) k_fold_gather_hot_batch(
    const __half * __restrict__ d_K,   // [n_kv, n_head_kv, d]
    const __half * __restrict__ d_V,   // [n_kv, n_head_kv, d]
    __half       * __restrict__ hot_k, // [n_head_kv, max_hot, d]
    __half       * __restrict__ hot_v, // [n_head_kv, max_hot, d]
    int n_head_kv,
    int d,
    int s_sink,
    int cold_end,
    int n_hot,
    size_t hot_kv_stride
) {
    const int kvh   = blockIdx.y;
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_hot * d;
    if (tid < total) {
        const int htok = tid / d;
        const int c    = tid - htok * d;
        const int src_tok = (htok < s_sink) ? htok : (cold_end + (htok - s_sink));
        const size_t src_idx = ((size_t) src_tok * (size_t) n_head_kv + (size_t) kvh) * (size_t) d + (size_t) c;
        const size_t dst_idx = (size_t) kvh * hot_kv_stride + (size_t) tid;
        hot_k[dst_idx] = d_K[src_idx];
        hot_v[dst_idx] = d_V[src_idx];
    }
}

__global__ void __launch_bounds__(64) k_fold_prep_q_batch(
    const float * __restrict__ d_q,     // [n_head, d]
    int G,
    int d,
    int r_sk,
    float scale,
    float  * __restrict__ d_x_g,        // [n_head_kv, G, d]
    int8_t * __restrict__ d_zeta_i8,    // [n_head_kv, G, r_sk]
    float  * __restrict__ d_zeta_scale, // [n_head_kv, G]
    float  * __restrict__ d_zeta_f32    // [n_head_kv, G, r_sk]
) {
    const int g    = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int lane = threadIdx.x;
    const int qh   = kvh * G + g;
    const float * q_row = d_q + (size_t) qh * (size_t) d;
    float * x_dst = d_x_g + (size_t) qh * (size_t) d;

    for (int c = lane; c < d; c += 64) {
        x_dst[c] = q_row[c] * scale;
    }
    // Full-d Rademacher projection matching k_fold_pack_batch
    float zv = 0.0f;
    if (lane < r_sk) {
        const int n_folds = d / r_sk;
        for (int m = 0; m < n_folds; ++m) {
            zv += fold_rademacher_sign(lane, m) * (q_row[m * r_sk + lane] * scale);
        }
    }
    const float amax = fmaxf(1e-6f, fold_max64(fabsf(zv)));
    const float sc = amax / 127.0f;
    if (lane == 0) d_zeta_scale[qh] = sc;
    if (lane < r_sk) {
        d_zeta_f32[(size_t) qh * r_sk + lane] = zv;
        d_zeta_i8[(size_t) qh * r_sk + lane]  = (int8_t) min(127, max(-127, (int) lrintf(zv / sc)));
    }
}

} // namespace

struct FoldKvCache::Impl {
    FoldKvConfig cfg{};
    FoldHeadStrides hs{};
    int n_head    = 0;
    int n_head_kv = 0;
    int head_dim  = 0;
    int max_ctx   = 0;
    int max_nodes = 0;
    int spine_base = 0;
    int packed_chunks = 0;
    int next_internal_nid = 0;
    int merge_cursor = 0;
    int root_id   = -1;
    bool spine_dirty = false;
    std::vector<std::pair<int, int>> forest;
    std::vector<int3> h_merge_jobs;
    int3 * d_merge_jobs = nullptr;
    bool ready    = false;

    // Contiguous [n_head_kv, ...] slabs for single-launch batched execution
    FoldColdArchiveView cold{};
    FoldTreeDeviceView  tree{};
    FoldRadarView       radar{};
    __half  * d_hot_k   = nullptr, * d_hot_v   = nullptr;
    int32_t * d_hot_pos = nullptr;
    float   * d_x_g     = nullptr, * d_zscale  = nullptr, * d_zf32 = nullptr;
    float   * d_mut     = nullptr, * d_wo      = nullptr;
    int8_t  * d_zi8     = nullptr;
    FoldRouteResult   route{};
    FoldCertDeviceOut cert{};

    void free_all() {
        auto ff = [](auto *& p) { if (p) { (void) hipFree(p); p = nullptr; } };
        ff(cold.k_codes); ff(cold.k_low); ff(cold.k_alpha);
        ff(cold.v_codes); ff(cold.v_low); ff(cold.v_alpha);
        ff(tree.k_min); ff(tree.k_max); ff(tree.sum_k); ff(tree.sum_v);
        ff(tree.count); ff(tree.tok_start); ff(tree.chunk_start);
        ff(tree.left); ff(tree.right); ff(tree.leaf_ids);
        ff(radar.sketch_a_i8); ff(radar.sketch_scale); ff(radar.sketch_std);
        ff(d_hot_k); ff(d_hot_v); ff(d_hot_pos);
        ff(d_x_g); ff(d_zscale); ff(d_zf32); ff(d_mut); ff(d_wo); ff(d_zi8);
        ff(route.selected_chunks); ff(route.bin_node_ids); ff(route.counts);
        ff(cert.log_z_hat); ff(cert.log_z_plus); ff(cert.kl_upper_L); ff(cert.fp_l2_bound);
        ff(d_merge_jobs);
        h_merge_jobs.clear();
        packed_chunks = 0; next_internal_nid = 0; merge_cursor = 0; root_id = -1; spine_dirty = false; forest.clear();
        ready = false;
    }

    ~Impl() { free_all(); }
};

FoldKvCache::FoldKvCache() : impl_(new Impl()) {}
FoldKvCache::~FoldKvCache() { delete impl_; }

bool FoldKvCache::init(int n_head, int n_head_kv, int head_dim, int max_ctx) {
    impl_->free_all();
    if (n_head_kv <= 0 || head_dim <= 0 || head_dim > FOLD_MAX_D || (head_dim % 64) != 0) return false;
    const int G = n_head / n_head_kv;
    if (G <= 0 || G > FOLD_MAX_G || n_head != G * n_head_kv) return false;

    impl_->n_head    = n_head;
    impl_->n_head_kv = n_head_kv;
    impl_->head_dim  = head_dim;
    impl_->max_ctx   = max_ctx;

    FoldKvConfig & cfg = impl_->cfg;
    cfg.d               = head_dim;
    cfg.n_query_heads   = G;
    cfg.S               = 4;
    cfg.C               = FOLD_CHUNK_SIZE;
    cfg.W               = 4;
    cfg.J               = 16; // 2x beam width so full-d radar filters 16 -> P=8 sharp leaves
    cfg.P               = 8;
    cfg.k_s             = 2;
    cfg.k_g             = 2;
    cfg.sketch_rank     = std::max(4, std::min(FOLD_MAX_SKETCH_R, (head_dim / 8) & ~3));
    cfg.eta             = 1;
    cfg.radar_mode      = FOLD_RADAR_HYBRID;
    cfg.hybrid_sketch_w = 0.5f;
    cfg.max_chunks      = std::max(16, (max_ctx + FOLD_CHUNK_SIZE - 1) / FOLD_CHUNK_SIZE + 2);
    cfg.post_rope_keys  = true;

    const int words      = fold_kivi3_words(head_dim);
    const int n_v_groups = head_dim / FOLD_V_GROUP_SIZE;
    const int max_hot    = cfg.S + (cfg.W + 2) * cfg.C;
    const size_t bin_cap = (size_t) (1 + 2 * FOLD_MAX_BEAM_J * 16);
    impl_->spine_base    = 2 * cfg.max_chunks;
    impl_->max_nodes     = impl_->spine_base + 32;
    impl_->next_internal_nid = cfg.max_chunks;

    FoldHeadStrides & hs = impl_->hs;
    hs.x_g        = (size_t) G * head_dim;
    hs.zeta_i8    = (size_t) G * cfg.sketch_rank;
    hs.zeta_scale = (size_t) G;
    hs.zeta_f32   = (size_t) G * cfg.sketch_rank;
    hs.hot_kv     = (size_t) max_hot * head_dim;
    hs.k_codes    = (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * words;
    hs.k_meta     = (size_t) cfg.max_chunks * head_dim;
    hs.v_meta     = (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * n_v_groups;
    hs.tree_vec   = (size_t) impl_->max_nodes * head_dim;
    hs.tree_i32   = (size_t) impl_->max_nodes;
    hs.leaf_ids   = (size_t) cfg.max_chunks;
    hs.radar_vec  = (size_t) cfg.max_chunks * cfg.sketch_rank;
    hs.radar_sc   = (size_t) cfg.max_chunks;
    hs.sel_chunks = (size_t) FOLD_MAX_BEAM_J;
    hs.bin_ids    = bin_cap;
    hs.counts     = 4;
    hs.out_y      = (size_t) G * head_dim;
    hs.cert_g     = (size_t) G;

    const size_t Hkv = (size_t) n_head_kv;
    auto ok = [](hipError_t e) { return e == hipSuccess; };
    if (!ok(hipMalloc(&impl_->cold.k_codes, Hkv * hs.k_codes * sizeof(uint32_t))) ||
        !ok(hipMalloc(&impl_->cold.k_low,   Hkv * hs.k_meta  * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->cold.k_alpha, Hkv * hs.k_meta  * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->cold.v_codes, Hkv * hs.k_codes * sizeof(uint32_t))) ||
        !ok(hipMalloc(&impl_->cold.v_low,   Hkv * hs.v_meta  * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->cold.v_alpha, Hkv * hs.v_meta  * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->tree.k_min,       Hkv * hs.tree_vec * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->tree.k_max,       Hkv * hs.tree_vec * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->tree.sum_k,       Hkv * hs.tree_vec * sizeof(double))) ||
        !ok(hipMalloc(&impl_->tree.sum_v,       Hkv * hs.tree_vec * sizeof(double))) ||
        !ok(hipMalloc(&impl_->tree.count,       Hkv * hs.tree_i32 * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->tree.tok_start,   Hkv * hs.tree_i32 * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->tree.chunk_start, Hkv * hs.tree_i32 * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->tree.left,        Hkv * hs.tree_i32 * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->tree.right,       Hkv * hs.tree_i32 * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->tree.leaf_ids,    Hkv * hs.leaf_ids * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->radar.sketch_a_i8,  Hkv * hs.radar_vec * sizeof(int8_t))) ||
        !ok(hipMalloc(&impl_->radar.sketch_scale, Hkv * hs.radar_sc  * sizeof(float))) ||
        !ok(hipMalloc(&impl_->radar.sketch_std,   Hkv * hs.radar_vec * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->d_hot_k,   Hkv * hs.hot_kv * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->d_hot_v,   Hkv * hs.hot_kv * sizeof(__half))) ||
        !ok(hipMalloc(&impl_->d_hot_pos, (size_t) max_hot * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->d_x_g,     Hkv * hs.x_g * sizeof(float))) ||
        !ok(hipMalloc(&impl_->d_zi8,     Hkv * hs.zeta_i8 * sizeof(int8_t))) ||
        !ok(hipMalloc(&impl_->d_zscale,  Hkv * hs.zeta_scale * sizeof(float))) ||
        !ok(hipMalloc(&impl_->d_zf32,    Hkv * hs.zeta_f32 * sizeof(float))) ||
        !ok(hipMalloc(&impl_->d_mut,     (size_t) G * sizeof(float))) ||
        !ok(hipMalloc(&impl_->d_wo,      (size_t) G * sizeof(float))) ||
        !ok(hipMalloc(&impl_->route.selected_chunks, Hkv * hs.sel_chunks * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->route.bin_node_ids,    Hkv * hs.bin_ids    * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->route.counts,          Hkv * hs.counts     * sizeof(int32_t))) ||
        !ok(hipMalloc(&impl_->cert.log_z_hat,        Hkv * hs.cert_g     * sizeof(double))) ||
        !ok(hipMalloc(&impl_->cert.log_z_plus,       Hkv * hs.cert_g     * sizeof(double))) ||
        !ok(hipMalloc(&impl_->cert.kl_upper_L,       Hkv * hs.cert_g     * sizeof(double))) ||
        !ok(hipMalloc(&impl_->cert.fp_l2_bound,      Hkv * hs.cert_g     * sizeof(double))) ||
        !ok(hipMalloc(&impl_->d_merge_jobs,          (size_t) cfg.max_chunks * sizeof(int3)))) {
        impl_->free_all();
        return false;
    }
    impl_->h_merge_jobs.resize((size_t) cfg.max_chunks);

    std::vector<float> h_zeros(G, 0.0f), h_ones(G, 1.0f);
    if (!ok(hipMemcpy(impl_->d_mut, h_zeros.data(), (size_t) G * sizeof(float), hipMemcpyHostToDevice)) ||
        !ok(hipMemcpy(impl_->d_wo,  h_ones.data(),  (size_t) G * sizeof(float), hipMemcpyHostToDevice))) {
        impl_->free_all();
        return false;
    }

    impl_->ready = true;
    return true;
}

void FoldKvCache::reset() {
    if (!impl_->ready) return;
    impl_->packed_chunks = 0;
    impl_->next_internal_nid = impl_->cfg.max_chunks;
    impl_->merge_cursor = 0;
    impl_->root_id = -1;
    impl_->spine_dirty = false;
    impl_->forest.clear();
}

void FoldKvCache::ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream) {
    if (!impl_->ready) return;
    const FoldKvConfig & cfg = impl_->cfg;
    const int d   = impl_->head_dim;
    const int Hkv = impl_->n_head_kv;
    const int s   = std::min(cfg.S, n_kv);
    const int M   = std::max(0, ((n_kv - s + cfg.C - 1) / cfg.C) - cfg.W);
    const int target_chunks = std::min(M, cfg.max_chunks);
    if (target_chunks < impl_->packed_chunks) {
        reset();
    }
    if (impl_->packed_chunks >= target_chunks) return;

    const int start_ci = impl_->packed_chunks;
    const int num_new  = target_chunks - start_ci;
    hipLaunchKernelGGL(
        k_fold_pack_batch, dim3(num_new, Hkv), dim3(64), 0, stream,
        d_K, d_V, Hkv, d, cfg.sketch_rank, s, start_ci,
        impl_->cold, impl_->tree, impl_->radar, impl_->hs
    );

    // Group all dyadic tree merges by level so every merge at level L executes in 1 launch (O(log M) total).
    std::vector<std::vector<int3>> merges_by_lvl;
    int total_merges = 0;
    for (int ci = start_ci; ci < target_chunks; ++ci) {
        int lvl = 0, cur = ci;
        while (!impl_->forest.empty() && impl_->forest.back().first == lvl) {
            const int l_nid = impl_->forest.back().second;
            impl_->forest.pop_back();
            const int dst_nid = impl_->next_internal_nid++;
            if (lvl >= (int) merges_by_lvl.size()) merges_by_lvl.resize(lvl + 1);
            merges_by_lvl[lvl].push_back(make_int3(l_nid, cur, dst_nid));
            ++total_merges;
            cur = dst_nid;
            ++lvl;
        }
        impl_->forest.push_back({lvl, cur});
    }
    if (total_merges > 0) {
        const int base_off = impl_->merge_cursor;
        int cur_off = base_off;
        std::vector<std::pair<int, int>> lvl_slices;
        lvl_slices.reserve(merges_by_lvl.size());
        for (const auto & v : merges_by_lvl) {
            if (v.empty()) continue;
            lvl_slices.push_back({cur_off, (int) v.size()});
            for (const int3 & job : v) impl_->h_merge_jobs[cur_off++] = job;
        }
        impl_->merge_cursor = cur_off;
        (void) hipMemcpyAsync(
            impl_->d_merge_jobs + base_off, impl_->h_merge_jobs.data() + base_off,
            (size_t) total_merges * sizeof(int3),
            hipMemcpyHostToDevice, stream
        );
        for (const auto & sl : lvl_slices) {
            hipLaunchKernelGGL(
                k_fold_merge_tree_level_batch, dim3(sl.second, Hkv), dim3(64), 0, stream,
                impl_->tree, impl_->hs, d, impl_->d_merge_jobs + sl.first, sl.second
            );
        }
    }
    impl_->packed_chunks = target_chunks;
    impl_->spine_dirty   = true;
}

bool FoldKvCache::decode_attn(
    const float  * d_q,
    const __half * d_K,
    const __half * d_V,
    const float  * d_gate,
    float        * d_out,
    int            n_kv,
    float          attn_scale,
    hipStream_t    stream
) {
    if (!impl_->ready) return false;
    const FoldKvConfig & cfg = impl_->cfg;
    const int d   = impl_->head_dim;
    const int G   = cfg.n_query_heads;
    const int Hkv = impl_->n_head_kv;
    const int s   = std::min(cfg.S, n_kv);
    const int M   = std::max(0, ((n_kv - s + cfg.C - 1) / cfg.C) - cfg.W);
    if (M <= cfg.P) return false; // short context: let dense FP16 FlashDecode handle it

    const int cold_end = s + M * cfg.C;
    const int tail_n   = n_kv - cold_end;
    const int n_hot    = s + tail_n;

    static bool s_logged_active = false;
    if (!s_logged_active) {
        s_logged_active = true;
        fprintf(stderr, "fold_kv: active decode (n_kv=%d, cold_chunks=%d, n_hot=%d, d=%d, G=%d, n_kv_heads=%d, J=%d, P=%d, radar=%d)\n",
                n_kv, M, n_hot, d, G, Hkv, cfg.J, cfg.P, cfg.radar_mode);
    }

    // 1. Pack & level-batch merge any newly aged-out chunks (already done during prefill for prompt tokens)
    ingest(d_K, d_V, n_kv, stream);
    if (impl_->spine_dirty) {
        if (impl_->forest.size() == 1) {
            impl_->root_id = impl_->forest[0].second;
        } else {
            FoldSpineIds sp{};
            sp.count = std::min((int) impl_->forest.size(), 24);
            for (int fi = 0; fi < sp.count; ++fi) sp.ids[fi] = impl_->forest[fi].second;
            hipLaunchKernelGGL(
                k_fold_build_spine_batch, dim3(1, Hkv), dim3(64), 0, stream,
                impl_->tree, impl_->hs, d, sp, impl_->spine_base
            );
            impl_->root_id = impl_->spine_base + sp.count - 2;
        }
        impl_->spine_dirty = false;
    }

    // 2. Gather hot sinks + tail for all n_head_kv heads in 1 launch
    hipLaunchKernelGGL(
        k_fold_gather_hot_batch, dim3((n_hot * d + 255) / 256, Hkv), dim3(256), 0, stream,
        d_K, d_V, impl_->d_hot_k, impl_->d_hot_v, Hkv, d, s, cold_end, n_hot, impl_->hs.hot_kv
    );

    // 3. Scale query heads & compute full-d Rademacher INT8 sketch for all n_head_kv heads in 1 launch
    hipLaunchKernelGGL(
        k_fold_prep_q_batch, dim3(G, Hkv), dim3(64), 0, stream,
        d_q, G, d, cfg.sketch_rank, attn_scale,
        impl_->d_x_g, impl_->d_zi8, impl_->d_zscale, impl_->d_zf32
    );

    // 4. Batched dyadic route across all n_head_kv heads in 1 launch
    const int n_hot_tiles  = std::max(1, std::min(8, (n_hot + 127) / 128));
    const int hot_per_tile = ((n_hot + n_hot_tiles - 1) / n_hot_tiles + 63) & ~63;
    const int max_sel      = std::min(cfg.P, FOLD_MAX_BEAM_J);
    const int bin_tile     = n_hot_tiles + max_sel;
    const int n_bin_tiles  = 4;
    const int n_tiles      = bin_tile + n_bin_tiles;

    FoldHeadStrides hs = impl_->hs;
    hs.part_tiles = (size_t) G * (size_t) n_tiles;
    hs.part_acc   = hs.part_tiles * (size_t) d;
    const size_t total_tiles = (size_t) Hkv * hs.part_tiles;
    if (g_fold_split_scratch.ensure(total_tiles, total_tiles * (size_t) d) != hipSuccess) return false;

    FoldSplitPartials parts{
        g_fold_split_scratch.m,
        g_fold_split_scratch.l,
        g_fold_split_scratch.lzp,
        g_fold_split_scratch.acc
    };

    hipLaunchKernelGGL(
        k_fold_route, dim3(Hkv), dim3(512), 0, stream,
        cfg, impl_->d_x_g, impl_->d_zi8, impl_->d_zscale, impl_->d_zf32,
        impl_->d_mut, impl_->d_wo, nullptr, 0.0f,
        impl_->root_id, impl_->packed_chunks, n_kv - 1, cfg.P,
        impl_->tree, impl_->radar, impl_->route, hs
    );

    // 5. Batched split-KV decode across all n_head_kv heads in 1 launch
    hipLaunchKernelGGL(
        k_fold_decode_split, dim3(G, n_tiles, Hkv), dim3(256), 0, stream,
        cfg, impl_->d_x_g, nullptr, impl_->d_hot_k, impl_->d_hot_v, impl_->d_hot_pos,
        n_hot, n_hot_tiles, hot_per_tile, max_sel, n_tiles,
        impl_->cold, impl_->tree, impl_->route, parts, hs
    );

    // 6. Batched combine + fused sigmoid gate directly into d_out in 1 launch
    hipLaunchKernelGGL(
        k_fold_decode_combine, dim3(Hkv), dim3(G * 64), 0, stream,
        cfg, impl_->d_x_g, impl_->d_wo, n_tiles, bin_tile, 0.0, 0.0, 0.0,
        impl_->route, parts, d_gate, d_out, impl_->cert, hs
    );
    return true;
}

} // namespace g9
