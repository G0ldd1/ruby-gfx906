// Experimental MonoidFoldCache (Fold-KV v3.1) Wave64 HIP kernels for AMD Instinct MI50 (gfx906).
#include "fold_kv.h"
#include <cmath>
#include <cstdint>

namespace g9 {
namespace {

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

// ============================================================================
// Kernel 0: Pack one 64-token FP16 chunk into KIVI-3 + ULP-widened AABB + FP64 monoid
// Launch: <<<1, 64>>> (lane t owns token t in [0..63])
// ============================================================================
__global__ void __launch_bounds__(64) k_fold_pack_kivi3_leaf(
    const __half * __restrict__ k0_chunk,   // [64, d]
    const __half * __restrict__ v_chunk,    // [64, d]
    const double * __restrict__ theta,      // [d/2]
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

    float  * node_k_min = tree.k_min + (size_t) leaf_node_id * (size_t) d;
    float  * node_k_max = tree.k_max + (size_t) leaf_node_id * (size_t) d;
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

        // Post-RoPE FP & quantized keys (in FP64 for exact monoid and ULP-widened AABB)
        const double ang = pos * theta[m];
        const double cs = cos(ang);
        const double sn = sin(ang);

        const double fp_r0 = cs * (double) kf0 - sn * (double) kf1;
        const double fp_r1 = sn * (double) kf0 + cs * (double) kf1;
        const double q_r0  = cs * kq0 - sn * kq1;
        const double q_r1  = sn * kq0 + cs * kq1;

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
            node_k_min[c0] = nextafterf(min_r0, -INFINITY);
            node_k_max[c0] = nextafterf(max_r0,  INFINITY);
            node_k_min[c1] = nextafterf(min_r1, -INFINITY);
            node_k_max[c1] = nextafterf(max_r1,  INFINITY);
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
// Kernel 1: Dyadic AABB beam search + v_dot4_i32_i8 INT8 sketch / hybrid radar
// Launch: <<<1, 64>>> (single Wave64 wavefront, zero host round-trips)
// ============================================================================
__global__ void __launch_bounds__(64) k_fold_route(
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
    FoldRouteResult    route_out
) {
    const int lane = threadIdx.x; // 0..63
    const int G = cfg.n_query_heads;
    const int d = cfg.d;
    const int J = cfg.J < FOLD_MAX_BEAM_J ? cfg.J : FOLD_MAX_BEAM_J;

    __shared__ float s_unit_x[FOLD_MAX_G * FOLD_MAX_D];
    __shared__ int32_t s_frontier[FOLD_MAX_BEAM_J];
    __shared__ int32_t s_expanded[2 * FOLD_MAX_BEAM_J];
    __shared__ float   s_exp_score[2 * FOLD_MAX_BEAM_J];
    __shared__ int32_t s_exp_tstart[2 * FOLD_MAX_BEAM_J];
    __shared__ float   s_scores[FOLD_MAX_G * FOLD_MAX_BEAM_J];
    __shared__ float   s_scores_ir[FOLD_MAX_G * FOLD_MAX_BEAM_J];
    __shared__ int32_t s_selected_idx[FOLD_MAX_BEAM_J];
    __shared__ uint8_t s_is_selected[FOLD_MAX_BEAM_J];
    __shared__ int32_t s_meta[4]; // n_front, n_exp, n_bins, nodes_visited

    if (num_cold_chunks <= 0 || root_node_id < 0) {
        if (lane == 0) {
            route_out.counts[0] = 0;
            route_out.counts[1] = 0;
            route_out.counts[2] = 0;
            route_out.counts[3] = 0;
        }
        return;
    }

    // 1. Precompute unit(x_g) in LDS
    for (int g = 0; g < G; ++g) {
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

    if (lane == 0) {
        s_frontier[0] = root_node_id;
        s_meta[0] = 1; // n_front
        s_meta[1] = 0; // n_exp
        s_meta[2] = 0; // n_bins
        s_meta[3] = 1; // nodes_visited
    }
    __syncthreads();

    // Tree height H = ceil(log2(max(1, M)))
    int H = 0;
    {
        int tmp = num_cold_chunks - 1;
        while (tmp > 0) { tmp >>= 1; ++H; }
    }

    // 2. Top-down O(J log M) dyadic AABB beam search
    for (int lvl = 0; lvl < H; ++lvl) {
        if (lane == 0) {
            const int nf = s_meta[0];
            int ne = 0;
            for (int i = 0; i < nf; ++i) {
                const int nid = s_frontier[i];
                const int lch = tree.left[nid];
                if (lch < 0) {
                    s_expanded[ne++] = nid;
                } else {
                    s_expanded[ne++] = lch;
                    s_expanded[ne++] = tree.right[nid];
                }
            }
            s_meta[1] = ne;
            s_meta[3] += ne;
        }
        __syncthreads();

        const int ne = s_meta[1];
        // Score each expanded node across all G heads in parallel over d
        for (int e = 0; e < ne; ++e) {
            const int nid = s_expanded[e];
            const float * kmin = tree.k_min + (size_t) nid * (size_t) d;
            const float * kmax = tree.k_max + (size_t) nid * (size_t) d;
            float best_g = -INFINITY;
            for (int g = 0; g < G; ++g) {
                float acc = 0.0f;
                for (int c = lane; c < d; c += 64) {
                    const float ux = s_unit_x[g * d + c];
                    acc += fmaxf(ux * kmin[c], ux * kmax[c]);
                }
                const float sup = fold_sum64(acc);
                best_g = fmaxf(best_g, sup);
            }
            if (lane == 0) {
                s_exp_score[e] = best_g;
                s_exp_tstart[e] = tree.tok_start[nid];
            }
        }
        __syncthreads();

        // Deterministic Top_J selection on lane 0 (ne <= 2*J <= 64)
        if (lane == 0) {
            int take = ne < J ? ne : J;
            uint8_t kept[2 * FOLD_MAX_BEAM_J] = {};
            for (int k = 0; k < take; ++k) {
                int best_idx = -1;
                float best_val = -INFINITY;
                int best_ts = 0x7FFFFFFF;
                for (int e = 0; e < ne; ++e) {
                    if (kept[e]) continue;
                    const float sc = s_exp_score[e];
                    const int ts = s_exp_tstart[e];
                    if (best_idx < 0 || sc > best_val || (sc == best_val && ts < best_ts)) {
                        best_idx = e; best_val = sc; best_ts = ts;
                    }
                }
                kept[best_idx] = 1;
                s_frontier[k] = s_expanded[best_idx];
            }
            int nb = s_meta[2];
            for (int e = 0; e < ne; ++e) {
                if (!kept[e]) {
                    route_out.bin_node_ids[nb++] = s_expanded[e];
                }
            }
            s_meta[0] = take;
            s_meta[2] = nb;
        }
        __syncthreads();
    }

    const int n_leaves = s_meta[0];
    const int cap_P = eff_P < n_leaves ? eff_P : n_leaves;

    // 3. Leaf radar scoring: v_dot4_i32_i8 whitened INT8 sketch + optional IR-Q4 hybrid
    const int r_sk = cfg.sketch_rank;
    const float log_B = logf((float) FOLD_CHUNK_SIZE);

    if (lane < n_leaves) {
        const int leaf_nid = s_frontier[lane];
        const int c_idx = tree.chunk_start[leaf_nid];
        const int8_t * a_i8 = radar.sketch_a_i8 + (size_t) c_idx * (size_t) r_sk;
        const float a_sc = radar.sketch_scale[c_idx];
        const __half * std_h = radar.sketch_std + (size_t) c_idx * (size_t) r_sk;

        for (int g = 0; g < G; ++g) {
            float sc_sk = 0.0f;
            if (cfg.radar_mode == FOLD_RADAR_INT8_SKETCH || cfg.radar_mode == FOLD_RADAR_HYBRID) {
                const int8_t * z_i8 = d_zeta_i8 + g * r_sk;
                const float  * z_f  = d_zeta_f32 + g * r_sk;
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
            s_scores[g * n_leaves + lane] = sc_sk;
            if (radar.ir_scores != nullptr) {
                s_scores_ir[g * n_leaves + lane] = radar.ir_scores[g * cfg.max_chunks + c_idx];
            } else {
                s_scores_ir[g * n_leaves + lane] = sc_sk;
            }
        }
        s_is_selected[lane] = 0;
    }
    __syncthreads();

    // 4. Hybrid guarded z-score blend + LRU hysteresis + ||W_h||_op shared/RR selection on lane 0
    if (lane == 0) {
        if (cfg.radar_mode == FOLD_RADAR_IR_Q4) {
            for (int i = 0; i < G * n_leaves; ++i) s_scores[i] = s_scores_ir[i];
        } else if (cfg.radar_mode == FOLD_RADAR_HYBRID) {
            const float w_sk = cfg.hybrid_sketch_w;
            for (int g = 0; g < G; ++g) {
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
        }

        // LRU hysteresis bonus
        if (d_lru_resident != nullptr && lru_lambda > 0.0f) {
            for (int j = 0; j < n_leaves; ++j) {
                const int c_idx = tree.chunk_start[s_frontier[j]];
                if (d_lru_resident[c_idx]) {
                    for (int g = 0; g < G; ++g) s_scores[g * n_leaves + j] += lru_lambda;
                }
            }
        }

        // Shared top-k_s weighted by normalized ||W_h||_op (shifted >= 0)
        float w_max = 1e-12f;
        for (int g = 0; g < G; ++g) w_max = fmaxf(w_max, d_w_o_op_norms[g]);
        float shared_sc[FOLD_MAX_BEAM_J];
        for (int j = 0; j < n_leaves; ++j) shared_sc[j] = -INFINITY;
        for (int g = 0; g < G; ++g) {
            float mn = INFINITY;
            for (int j = 0; j < n_leaves; ++j) mn = fminf(mn, s_scores[g * n_leaves + j]);
            const float w_rel = d_w_o_op_norms[g] / w_max;
            for (int j = 0; j < n_leaves; ++j) {
                shared_sc[j] = fmaxf(shared_sc[j], (s_scores[g * n_leaves + j] - mn) * w_rel);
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
                const float sc = shared_sc[j];
                const int ts = tree.tok_start[s_frontier[j]];
                if (best < 0 || sc > bval || (sc == bval && ts < bts)) {
                    best = j; bval = sc; bts = ts;
                }
            }
            if (best >= 0) {
                s_is_selected[best] = 1;
                s_selected_idx[n_sel++] = best;
            }
        }

        // Rotating Round-Robin ordered by (-w_h, (t + i) % G)
        int rr_order[FOLD_MAX_G];
        for (int i = 0; i < G; ++i) rr_order[i] = (decode_step_t + i) % G;
        for (int i = 1; i < G; ++i) {
            const int key = rr_order[i];
            int j = i - 1;
            while (j >= 0 && d_w_o_op_norms[rr_order[j]] < d_w_o_op_norms[key]) {
                rr_order[j + 1] = rr_order[j];
                --j;
            }
            rr_order[j + 1] = key;
        }

        int head_picked[FOLD_MAX_G] = {};
        while (n_sel < cap_P) {
            bool progressed = false;
            for (int oi = 0; oi < G && n_sel < cap_P; ++oi) {
                const int g = rr_order[oi];
                if (head_picked[g] >= cfg.k_g) continue;
                int best = -1;
                float bval = -INFINITY;
                int bts = 0x7FFFFFFF;
                for (int j = 0; j < n_leaves; ++j) {
                    if (s_is_selected[j]) continue;
                    const float sc = s_scores[g * n_leaves + j];
                    const int ts = tree.tok_start[s_frontier[j]];
                    if (best < 0 || sc > bval || (sc == bval && ts < bts)) {
                        best = j; bval = sc; bts = ts;
                    }
                }
                if (best >= 0) {
                    s_is_selected[best] = 1;
                    s_selected_idx[n_sel++] = best;
                    head_picked[g]++;
                    progressed = true;
                }
            }
            if (!progressed) break;
        }

        // Sort selected chunks by tok_start and emit remaining unselected leaves into summary bins
        for (int i = 1; i < n_sel; ++i) {
            const int key = s_selected_idx[i];
            const int kts = tree.tok_start[s_frontier[key]];
            int j = i - 1;
            while (j >= 0 && tree.tok_start[s_frontier[s_selected_idx[j]]] > kts) {
                s_selected_idx[j + 1] = s_selected_idx[j];
                --j;
            }
            s_selected_idx[j + 1] = key;
        }
        for (int i = 0; i < n_sel; ++i) {
            route_out.selected_chunks[i] = tree.chunk_start[s_frontier[s_selected_idx[i]]];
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
// Kernel 2: Fused Wave64 Flash-Decode (FP16 hot + KIVI-3 cold + FP64 bins + EM cert)
// Launch: <<<G, 64>>> (one Wave64 wavefront per query head g)
// ============================================================================
__global__ void __launch_bounds__(64) k_fold_decode(
    FoldKvConfig cfg,
    const float   * __restrict__ d_x_g,
    const double  * __restrict__ d_theta,
    const __half  * __restrict__ d_hot_k0,
    const __half  * __restrict__ d_hot_v,
    const int32_t * __restrict__ d_hot_pos,
    int n_hot,
    double eps_k,
    double eps_v,
    double v_delta,
    FoldColdArchiveView cold,
    FoldTreeDeviceView  tree,
    FoldRouteResult     route_in,
    float             * __restrict__ d_out_y,
    FoldCertDeviceOut   cert_out
) {
    const int g = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    const int d = cfg.d;
    const int words = fold_kivi3_words(d);
    const int n_v_groups = d / FOLD_V_GROUP_SIZE;

    __shared__ float s_x[FOLD_MAX_D];
    __shared__ double s_acc_v[FOLD_MAX_D];

    for (int c = lane; c < d; c += 64) {
        s_x[c] = d_x_g[g * d + c];
        s_acc_v[c] = 0.0;
    }
    __syncthreads();

    const int n_sel  = route_in.counts[0];
    const int n_bins = route_in.counts[1];

    // Online softmax accumulators (in FP64 for exactness with EM certificate)
    double m_act = -INFINITY;
    double sum_exp_act = 0.0;

    // --- Pass 1: Hot tokens (FP16) ---
    for (int base = 0; base < n_hot; base += 64) {
        const int idx = base + lane;
        double z = -INFINITY;
        if (idx < n_hot) {
            const double pos = (double) d_hot_pos[idx];
            const __half * k_row = d_hot_k0 + (size_t) idx * (size_t) d;
            double dot = 0.0;
            for (int m = 0; m < d / 2; ++m) {
                const float k0 = __half2float(k_row[2 * m]);
                const float k1 = __half2float(k_row[2 * m + 1]);
                float kr0, kr1;
                fold_rope_pair(k0, k1, pos * d_theta[m], kr0, kr1);
                dot += (double) s_x[2 * m] * (double) kr0 + (double) s_x[2 * m + 1] * (double) kr1;
            }
            z = dot;
        }
        const float z_max_f = fold_max64((float) z);
        const double tile_m = (double) z_max_f;
        const double new_m = tile_m > m_act ? tile_m : m_act;
        const double rescale = (m_act == -INFINITY) ? 0.0 : exp(m_act - new_m);
        const double w = (idx < n_hot) ? exp(z - new_m) : 0.0;
        const double tile_sum = fold_sum64_d(w);

        if (rescale != 1.0) {
            for (int c = lane; c < d; c += 64) s_acc_v[c] *= rescale;
            __syncthreads();
        }
        // Accumulate V across 64 lanes via Wave64 sum
        for (int c = 0; c < d; ++c) {
            const double vc = (idx < n_hot) ? (w * (double) __half2float(d_hot_v[(size_t) idx * (size_t) d + c])) : 0.0;
            const double sv = fold_sum64_d(vc);
            if (lane == 0) s_acc_v[c] += sv;
        }
        __syncthreads();
        m_act = new_m;
        sum_exp_act = sum_exp_act * rescale + tile_sum;
    }

    // --- Pass 2: Unfolded 3-bit KIVI cold chunks (1 Wave64 = 1 64-token chunk, v_bfe_u32 unpack) ---
    for (int si = 0; si < n_sel; ++si) {
        const int c_idx = route_in.selected_chunks[si];
        const int leaf_nid = tree.leaf_ids[c_idx];
        const double pos = (double) (tree.tok_start[leaf_nid] + lane);

        const uint32_t * k_codes = cold.k_codes + ((size_t) c_idx * FOLD_CHUNK_SIZE + (size_t) lane) * (size_t) words;
        const __half   * k_low   = cold.k_low   + (size_t) c_idx * (size_t) d;
        const __half   * k_alpha = cold.k_alpha + (size_t) c_idx * (size_t) d;

        double dot = 0.0;
        for (int m = 0; m < d / 2; ++m) {
            const int c0 = 2 * m;
            const int c1 = c0 + 1;
            const uint32_t q0 = fold_ubfe3(k_codes[c0 / 10], (uint32_t) ((c0 % 10) * 3));
            const uint32_t q1 = fold_ubfe3(k_codes[c1 / 10], (uint32_t) ((c1 % 10) * 3));
            const float k0 = __half2float(k_low[c0]) + (float) q0 * __half2float(k_alpha[c0]);
            const float k1 = __half2float(k_low[c1]) + (float) q1 * __half2float(k_alpha[c1]);
            float kr0, kr1;
            fold_rope_pair(k0, k1, pos * d_theta[m], kr0, kr1);
            dot += (double) s_x[c0] * (double) kr0 + (double) s_x[c1] * (double) kr1;
        }

        const double tile_m = (double) fold_max64((float) dot);
        const double new_m = tile_m > m_act ? tile_m : m_act;
        const double rescale = (m_act == -INFINITY) ? 0.0 : exp(m_act - new_m);
        const double w = exp(dot - new_m);
        const double tile_sum = fold_sum64_d(w);

        if (rescale != 1.0) {
            for (int c = lane; c < d; c += 64) s_acc_v[c] *= rescale;
            __syncthreads();
        }

        const uint32_t * v_codes = cold.v_codes + ((size_t) c_idx * FOLD_CHUNK_SIZE + (size_t) lane) * (size_t) words;
        const __half   * v_low   = cold.v_low   + ((size_t) c_idx * FOLD_CHUNK_SIZE + (size_t) lane) * (size_t) n_v_groups;
        const __half   * v_alpha = cold.v_alpha + ((size_t) c_idx * FOLD_CHUNK_SIZE + (size_t) lane) * (size_t) n_v_groups;

        for (int c = 0; c < d; ++c) {
            const int vg = c / FOLD_V_GROUP_SIZE;
            const uint32_t qv = fold_ubfe3(v_codes[c / 10], (uint32_t) ((c % 10) * 3));
            const double vq = (double) __half2float(v_low[vg]) + (double) qv * (double) __half2float(v_alpha[vg]);
            const double sv = fold_sum64_d(w * vq);
            if (lane == 0) s_acc_v[c] += sv;
        }
        __syncthreads();
        m_act = new_m;
        sum_exp_act = sum_exp_act * rescale + tile_sum;
    }

    const double log_z_I = m_act + log(sum_exp_act);
    double log_z_plus = log_z_I;
    double m_all = m_act;
    double sum_exp_all = sum_exp_act;

    // --- Pass 3: Summary bins (+log|D|) & Edmundson-Madansky Z_g^+ ---
    for (int bi = 0; bi < n_bins; ++bi) {
        const int nid = route_in.bin_node_ids[bi];
        const double cnt = (double) tree.count[nid];
        const double inv_cnt = 1.0 / cnt;
        const double * sk = tree.sum_k + (size_t) nid * (size_t) d;
        const double * sv_bin = tree.sum_v + (size_t) nid * (size_t) d;
        const float  * kmin = tree.k_min + (size_t) nid * (size_t) d;
        const float  * kmax = tree.k_max + (size_t) nid * (size_t) d;

        double part_z = 0.0, part_lo = 0.0, part_hi = 0.0;
        for (int c = lane; c < d; c += 64) {
            const double xc = (double) s_x[c];
            part_z += xc * (sk[c] * inv_cnt);
            const double p0 = xc * (double) kmin[c];
            const double p1 = xc * (double) kmax[c];
            part_lo += p0 < p1 ? p0 : p1;
            part_hi += p0 > p1 ? p0 : p1;
        }
        const double z_bar = fold_sum64_d(part_z);
        const double lo = fold_sum64_d(part_lo);
        const double hi = fold_sum64_d(part_hi);
        const double log_cnt = log(cnt);

        const double em_term = log_cnt + fold_log_em_d(z_bar, lo, hi);
        log_z_plus = fold_logaddexp_d(log_z_plus, em_term);

        if (cfg.eta == 1) {
            const double z_bin_w = z_bar + log_cnt;
            const double new_m = z_bin_w > m_all ? z_bin_w : m_all;
            const double rescale = exp(m_all - new_m);
            const double wb = exp(z_bin_w - new_m);
            for (int c = lane; c < d; c += 64) {
                s_acc_v[c] = s_acc_v[c] * rescale + wb * (sv_bin[c] * inv_cnt);
            }
            __syncthreads();
            m_all = new_m;
            sum_exp_all = sum_exp_all * rescale + wb;
        }
    }

    const double inv_z = 1.0 / sum_exp_all;
    double x_norm_sq = 0.0;
    for (int c = lane; c < d; c += 64) {
        d_out_y[g * d + c] = (float) (s_acc_v[c] * inv_z);
        const double xc = (double) s_x[c];
        x_norm_sq += xc * xc;
    }
    const double x_norm = sqrt(fold_sum64_d(x_norm_sq));

    if (lane == 0) {
        const double log_z_hat = (cfg.eta == 1 && n_bins > 0) ? (m_all + log(sum_exp_all)) : log_z_I;
        const double kl_L = fmax(0.0, log_z_plus - log_z_hat);
        const double delta_g = x_norm * eps_k;
        const double fp_b = fold_certified_fp_l2_d(kl_L, delta_g, cfg.eta, eps_v, v_delta);
        cert_out.log_z_hat[g]   = log_z_hat;
        cert_out.log_z_plus[g]  = log_z_plus;
        cert_out.kl_upper_L[g]  = kl_L;
        cert_out.fp_l2_bound[g] = fp_b;
    }
}

// Aggregate per-head certificates into layer-level W_O absolute & dimensionless relative bounds (v3.1).
__global__ void __launch_bounds__(64) k_fold_layer_cert(
    int G,
    int d,
    const float  * __restrict__ d_out_y,
    const float  * __restrict__ d_w_o_op_norms,
    FoldCertDeviceOut cert_out
) {
    const int lane = threadIdx.x;
    double abs_b = 0.0;
    double ref_norm_lo = 0.0;
    double max_kl = 0.0;
    bool rel_ok = true;

    for (int g = 0; g < G; ++g) {
        double y_sq = 0.0;
        for (int c = lane; c < d; c += 64) {
            const double yv = (double) d_out_y[g * d + c];
            y_sq += yv * yv;
        }
        const double y_norm = sqrt(fold_sum64_d(y_sq));
        if (lane == 0) {
            const double wg = (double) d_w_o_op_norms[g];
            const double eb = cert_out.fp_l2_bound[g];
            const double kl = cert_out.kl_upper_L[g];
            abs_b += wg * eb;
            if (kl > max_kl) max_kl = kl;
            if (rel_ok) {
                if (y_norm > eb) {
                    ref_norm_lo += wg * (y_norm - eb);
                } else {
                    rel_ok = false;
                }
            }
        }
    }
    if (lane == 0) {
        cert_out.layer_abs_l2[0]  = abs_b;
        cert_out.layer_rel_l2[0]  = (rel_ok && ref_norm_lo > 0.0) ? (abs_b / ref_norm_lo) : -1.0;
        cert_out.max_head_kl_L[0] = max_kl;
    }
}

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
        k_fold_route, dim3(1), dim3(64), 0, stream,
        cfg, d_x_g, d_zeta_i8, d_zeta_scale, d_zeta_f32, d_mu_term,
        d_w_o_op_norms, d_lru_resident, lru_lambda, root_node_id,
        num_cold_chunks, decode_step_t, eff_P, tree, radar, route_out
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
    hipLaunchKernelGGL(
        k_fold_decode, dim3(cfg.n_query_heads), dim3(64), 0, stream,
        cfg, d_x_g, d_theta, d_hot_k0, d_hot_v, d_hot_pos, n_hot,
        eps_k, eps_v, v_delta, cold, tree, route_in, d_out_y, cert_out
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        k_fold_layer_cert, dim3(1), dim3(64), 0, stream,
        cfg.n_query_heads, cfg.d, d_out_y, d_w_o_op_norms, cert_out
    );
    return hipGetLastError();
}

} // namespace g9
