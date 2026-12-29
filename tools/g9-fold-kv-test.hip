// Standalone GPU correctness & latency test for MonoidFoldCache (Fold-KV v3.1) on MI50 (gfx906).
// Build: cmake --build build --target g9-fold-kv-test
#include "fold_kv.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define FOLD_CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); \
    return 1; } } while (0)

using namespace g9;

static int run_case(int T, bool check_cpu_oracle) {
    FoldKvConfig cfg;
    cfg.d = 128;
    cfg.n_query_heads = 4;
    cfg.S = 4;
    cfg.C = FOLD_CHUNK_SIZE;
    cfg.W = 4;
    cfg.J = 8;
    cfg.P = 8;
    cfg.k_s = 2;
    cfg.k_g = 2;
    cfg.sketch_rank = 16;
    cfg.eta = 1;
    cfg.radar_mode = FOLD_RADAR_INT8_SKETCH;
    cfg.max_chunks = 1024;

    const int d = cfg.d;
    const int G = cfg.n_query_heads;
    const int s = std::min(cfg.S, T);
    const int M = std::max(0, ((T - s + cfg.C - 1) / cfg.C) - cfg.W);
    const int cold_end = s + M * cfg.C;
    const int n_hot = s + (T - cold_end);
    const int words = fold_kivi3_words(d);
    const int n_v_groups = d / FOLD_V_GROUP_SIZE;
    const int max_nodes = 2 * cfg.max_chunks + 32;

    std::mt19937 rng(2026 + T);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<double> h_theta(d / 2);
    for (int m = 0; m < d / 2; ++m) {
        h_theta[m] = pow(500000.0, -2.0 * (double) m / (double) d);
    }

    // Generate smooth-drift low-frequency LLM-like keys and values
    std::vector<__half> h_k0((size_t) T * d);
    std::vector<__half> h_v((size_t) T * d);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < d; ++c) {
            const float freq_w = 0.15f + 0.85f * (float) (c / 2) / (float) (d / 2);
            h_k0[(size_t) t * d + c] = __float2half(nd(rng) * freq_w);
            h_v[(size_t) t * d + c]  = __float2half(nd(rng) * 0.6f);
        }
    }

    std::vector<float> h_x_g((size_t) G * d);
    std::vector<float> h_w_o = {1.8f, 1.2f, 0.9f, 0.5f};
    for (int g = 0; g < G; ++g) {
        for (int c = 0; c < d; ++c) h_x_g[g * d + c] = nd(rng) / sqrtf((float) d);
    }

    // Allocate device buffers
    double * d_theta = nullptr;
    __half * d_chunk_k = nullptr, * d_chunk_v = nullptr;
    float  * d_eps = nullptr;
    FOLD_CK(hipMalloc(&d_theta, (size_t) (d / 2) * sizeof(double)));
    FOLD_CK(hipMalloc(&d_chunk_k, (size_t) FOLD_CHUNK_SIZE * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_chunk_v, (size_t) FOLD_CHUNK_SIZE * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_eps, 3 * sizeof(float)));
    FOLD_CK(hipMemset(d_eps, 0, 3 * sizeof(float)));
    FOLD_CK(hipMemcpy(d_theta, h_theta.data(), (size_t) (d / 2) * sizeof(double), hipMemcpyHostToDevice));

    FoldColdArchiveView cold{};
    FOLD_CK(hipMalloc(&cold.k_codes, (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * words * sizeof(uint32_t)));
    FOLD_CK(hipMalloc(&cold.k_low,   (size_t) cfg.max_chunks * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&cold.k_alpha, (size_t) cfg.max_chunks * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&cold.v_codes, (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * words * sizeof(uint32_t)));
    FOLD_CK(hipMalloc(&cold.v_low,   (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * n_v_groups * sizeof(__half)));
    FOLD_CK(hipMalloc(&cold.v_alpha, (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * n_v_groups * sizeof(__half)));

    FoldTreeDeviceView tree{};
    FOLD_CK(hipMalloc(&tree.k_min,       (size_t) max_nodes * d * sizeof(float)));
    FOLD_CK(hipMalloc(&tree.k_max,       (size_t) max_nodes * d * sizeof(float)));
    FOLD_CK(hipMalloc(&tree.sum_k,       (size_t) max_nodes * d * sizeof(double)));
    FOLD_CK(hipMalloc(&tree.sum_v,       (size_t) max_nodes * d * sizeof(double)));
    FOLD_CK(hipMalloc(&tree.count,       (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.tok_start,   (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.chunk_start, (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.left,        (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.right,       (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.leaf_ids,    (size_t) cfg.max_chunks * sizeof(int32_t)));

    // Pack all M cold chunks on GPU
    for (int ci = 0; ci < M; ++ci) {
        const int ts = s + ci * cfg.C;
        FOLD_CK(hipMemcpy(d_chunk_k, h_k0.data() + (size_t) ts * d, (size_t) FOLD_CHUNK_SIZE * d * sizeof(__half), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(d_chunk_v, h_v.data()  + (size_t) ts * d, (size_t) FOLD_CHUNK_SIZE * d * sizeof(__half), hipMemcpyHostToDevice));
        FOLD_CK(fold_kv_pack_kivi3_leaf(d_chunk_k, d_chunk_v, d_theta, d, ci, ts, ci, cold, tree, d_eps, nullptr));
    }
    FOLD_CK(hipDeviceSynchronize());

    // Pull leaf nodes to host to build binary-counter dyadic internal nodes + spine, then upload
    std::vector<float>   h_kmin((size_t) max_nodes * d, 0.0f);
    std::vector<float>   h_kmax((size_t) max_nodes * d, 0.0f);
    std::vector<double>  h_sumk((size_t) max_nodes * d, 0.0);
    std::vector<double>  h_sumv((size_t) max_nodes * d, 0.0);
    std::vector<int32_t> h_cnt(max_nodes, 0), h_ts(max_nodes, 0), h_cs(max_nodes, 0);
    std::vector<int32_t> h_left(max_nodes, -1), h_right(max_nodes, -1);

    if (M > 0) {
        FOLD_CK(hipMemcpy(h_kmin.data(), tree.k_min, (size_t) M * d * sizeof(float), hipMemcpyDeviceToHost));
        FOLD_CK(hipMemcpy(h_kmax.data(), tree.k_max, (size_t) M * d * sizeof(float), hipMemcpyDeviceToHost));
        FOLD_CK(hipMemcpy(h_sumk.data(), tree.sum_k, (size_t) M * d * sizeof(double), hipMemcpyDeviceToHost));
        FOLD_CK(hipMemcpy(h_sumv.data(), tree.sum_v, (size_t) M * d * sizeof(double), hipMemcpyDeviceToHost));
        FOLD_CK(hipMemcpy(h_cnt.data(),  tree.count, (size_t) M * sizeof(int32_t), hipMemcpyDeviceToHost));
        FOLD_CK(hipMemcpy(h_ts.data(),   tree.tok_start, (size_t) M * sizeof(int32_t), hipMemcpyDeviceToHost));
        FOLD_CK(hipMemcpy(h_cs.data(),   tree.chunk_start, (size_t) M * sizeof(int32_t), hipMemcpyDeviceToHost));
    }

    int next_nid = M;
    auto merge_nodes = [&](int l, int r) -> int {
        const int dst = next_nid++;
        for (int c = 0; c < d; ++c) {
            h_kmin[(size_t) dst * d + c] = std::min(h_kmin[(size_t) l * d + c], h_kmin[(size_t) r * d + c]);
            h_kmax[(size_t) dst * d + c] = std::max(h_kmax[(size_t) l * d + c], h_kmax[(size_t) r * d + c]);
            h_sumk[(size_t) dst * d + c] = h_sumk[(size_t) l * d + c] + h_sumk[(size_t) r * d + c];
            h_sumv[(size_t) dst * d + c] = h_sumv[(size_t) l * d + c] + h_sumv[(size_t) r * d + c];
        }
        h_cnt[dst]   = h_cnt[l] + h_cnt[r];
        h_ts[dst]    = h_ts[l];
        h_cs[dst]    = h_cs[l];
        h_left[dst]  = l;
        h_right[dst] = r;
        return dst;
    };

    std::vector<std::pair<int, int>> forest;
    for (int ci = 0; ci < M; ++ci) {
        int lvl = 0, cur = ci;
        while (!forest.empty() && forest.back().first == lvl) {
            int l = forest.back().second;
            forest.pop_back();
            cur = merge_nodes(l, cur);
            ++lvl;
        }
        forest.push_back({lvl, cur});
    }
    int root_id = -1;
    if (!forest.empty()) {
        root_id = forest.back().second;
        for (int i = (int) forest.size() - 2; i >= 0; --i) {
            root_id = merge_nodes(forest[i].second, root_id);
        }
    }

    if (next_nid > M) {
        const size_t n_new = (size_t) (next_nid - M);
        FOLD_CK(hipMemcpy(tree.k_min + (size_t) M * d, h_kmin.data() + (size_t) M * d, n_new * d * sizeof(float), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.k_max + (size_t) M * d, h_kmax.data() + (size_t) M * d, n_new * d * sizeof(float), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.sum_k + (size_t) M * d, h_sumk.data() + (size_t) M * d, n_new * d * sizeof(double), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.sum_v + (size_t) M * d, h_sumv.data() + (size_t) M * d, n_new * d * sizeof(double), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.count + M,       h_cnt.data() + M,   n_new * sizeof(int32_t), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.tok_start + M,   h_ts.data() + M,    n_new * sizeof(int32_t), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.chunk_start + M, h_cs.data() + M,    n_new * sizeof(int32_t), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.left + M,        h_left.data() + M,  n_new * sizeof(int32_t), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.right + M,       h_right.data() + M, n_new * sizeof(int32_t), hipMemcpyHostToDevice));
    }

    // Build simple INT8 sketches from first sketch_rank coordinates of chunk means
    FoldRadarView radar{};
    FOLD_CK(hipMalloc(&radar.sketch_a_i8,  (size_t) cfg.max_chunks * cfg.sketch_rank * sizeof(int8_t)));
    FOLD_CK(hipMalloc(&radar.sketch_scale, (size_t) cfg.max_chunks * sizeof(float)));
    FOLD_CK(hipMalloc(&radar.sketch_std,   (size_t) cfg.max_chunks * cfg.sketch_rank * sizeof(__half)));
    std::vector<int8_t> h_ai8((size_t) cfg.max_chunks * cfg.sketch_rank, 0);
    std::vector<float>  h_asc(cfg.max_chunks, 1.0f);
    std::vector<__half> h_astd((size_t) cfg.max_chunks * cfg.sketch_rank, __float2half(0.1f));
    for (int ci = 0; ci < M; ++ci) {
        float ma = 1e-6f;
        for (int r = 0; r < cfg.sketch_rank; ++r) {
            ma = std::max(ma, fabsf((float) (h_sumk[(size_t) ci * d + r] / (double) cfg.C)));
        }
        h_asc[ci] = ma / 127.0f;
        for (int r = 0; r < cfg.sketch_rank; ++r) {
            float v = (float) (h_sumk[(size_t) ci * d + r] / (double) cfg.C);
            h_ai8[(size_t) ci * cfg.sketch_rank + r] = (int8_t) std::max(-127, std::min(127, (int) lrintf(v / h_asc[ci])));
        }
    }
    FOLD_CK(hipMemcpy(radar.sketch_a_i8,  h_ai8.data(),  h_ai8.size() * sizeof(int8_t), hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(radar.sketch_scale, h_asc.data(),  h_asc.size() * sizeof(float),  hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(radar.sketch_std,   h_astd.data(), h_astd.size() * sizeof(__half), hipMemcpyHostToDevice));

    // Hot KV buffers
    std::vector<__half>  h_hot_k((size_t) n_hot * d), h_hot_v((size_t) n_hot * d);
    std::vector<int32_t> h_hot_pos(n_hot);
    int hp = 0;
    for (int j = 0; j < s; ++j) {
        h_hot_pos[hp] = j;
        memcpy(h_hot_k.data() + (size_t) hp * d, h_k0.data() + (size_t) j * d, d * sizeof(__half));
        memcpy(h_hot_v.data() + (size_t) hp * d, h_v.data()  + (size_t) j * d, d * sizeof(__half));
        ++hp;
    }
    for (int j = cold_end; j < T; ++j) {
        h_hot_pos[hp] = j;
        memcpy(h_hot_k.data() + (size_t) hp * d, h_k0.data() + (size_t) j * d, d * sizeof(__half));
        memcpy(h_hot_v.data() + (size_t) hp * d, h_v.data()  + (size_t) j * d, d * sizeof(__half));
        ++hp;
    }

    float   * d_x_g = nullptr, * d_zscale = nullptr, * d_zf32 = nullptr, * d_mut = nullptr, * d_wo = nullptr, * d_out_y = nullptr;
    int8_t  * d_zi8 = nullptr;
    __half  * d_hot_k = nullptr, * d_hot_v = nullptr;
    int32_t * d_hot_pos = nullptr;
    FOLD_CK(hipMalloc(&d_x_g,    (size_t) G * d * sizeof(float)));
    FOLD_CK(hipMalloc(&d_zi8,    (size_t) G * cfg.sketch_rank * sizeof(int8_t)));
    FOLD_CK(hipMalloc(&d_zscale, (size_t) G * sizeof(float)));
    FOLD_CK(hipMalloc(&d_zf32,   (size_t) G * cfg.sketch_rank * sizeof(float)));
    FOLD_CK(hipMalloc(&d_mut,    (size_t) G * sizeof(float)));
    FOLD_CK(hipMalloc(&d_wo,     (size_t) G * sizeof(float)));
    FOLD_CK(hipMalloc(&d_out_y,  (size_t) G * d * sizeof(float)));
    FOLD_CK(hipMalloc(&d_hot_k,  (size_t) n_hot * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_hot_v,  (size_t) n_hot * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_hot_pos,(size_t) n_hot * sizeof(int32_t)));

    std::vector<int8_t> h_zi8((size_t) G * cfg.sketch_rank, 0);
    std::vector<float>  h_zsc(G, 1.0f), h_zf((size_t) G * cfg.sketch_rank, 0.0f), h_mut(G, 0.0f);
    for (int g = 0; g < G; ++g) {
        float ma = 1e-6f;
        for (int r = 0; r < cfg.sketch_rank; ++r) {
            h_zf[g * cfg.sketch_rank + r] = h_x_g[g * d + r];
            ma = std::max(ma, fabsf(h_x_g[g * d + r]));
        }
        h_zsc[g] = ma / 127.0f;
        for (int r = 0; r < cfg.sketch_rank; ++r) {
            h_zi8[g * cfg.sketch_rank + r] = (int8_t) std::max(-127, std::min(127, (int) lrintf(h_zf[g * cfg.sketch_rank + r] / h_zsc[g])));
        }
    }

    FOLD_CK(hipMemcpy(d_x_g,     h_x_g.data(),    h_x_g.size() * sizeof(float),    hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_zi8,     h_zi8.data(),    h_zi8.size() * sizeof(int8_t),   hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_zscale,  h_zsc.data(),    h_zsc.size() * sizeof(float),    hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_zf32,    h_zf.data(),     h_zf.size() * sizeof(float),     hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_mut,     h_mut.data(),    h_mut.size() * sizeof(float),    hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_wo,      h_w_o.data(),    h_w_o.size() * sizeof(float),    hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_hot_k,   h_hot_k.data(),  h_hot_k.size() * sizeof(__half), hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_hot_v,   h_hot_v.data(),  h_hot_v.size() * sizeof(__half), hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_hot_pos, h_hot_pos.data(),h_hot_pos.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    FoldRouteResult route{};
    FOLD_CK(hipMalloc(&route.selected_chunks, (size_t) FOLD_MAX_BEAM_J * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&route.bin_node_ids,    (size_t) (1 + 2 * FOLD_MAX_BEAM_J * 16) * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&route.counts,          4 * sizeof(int32_t)));

    FoldCertDeviceOut cert{};
    FOLD_CK(hipMalloc(&cert.log_z_hat,     (size_t) G * sizeof(double)));
    FOLD_CK(hipMalloc(&cert.log_z_plus,    (size_t) G * sizeof(double)));
    FOLD_CK(hipMalloc(&cert.kl_upper_L,    (size_t) G * sizeof(double)));
    FOLD_CK(hipMalloc(&cert.fp_l2_bound,   (size_t) G * sizeof(double)));
    FOLD_CK(hipMalloc(&cert.layer_abs_l2,  sizeof(double)));
    FOLD_CK(hipMalloc(&cert.layer_rel_l2,  sizeof(double)));
    FOLD_CK(hipMalloc(&cert.max_head_kl_L, sizeof(double)));

    float h_eps[3] = {};
    FOLD_CK(hipMemcpy(h_eps, d_eps, 3 * sizeof(float), hipMemcpyDeviceToHost));
    float hot_vmax = 0.0f;
    for (int j = 0; j < n_hot; ++j) {
        double sq = 0.0;
        for (int c = 0; c < d; ++c) {
            double v = (double) __half2float(h_hot_v[(size_t) j * d + c]);
            sq += v * v;
        }
        hot_vmax = std::max(hot_vmax, (float) sqrt(sq));
    }
    const double v_delta = 2.0 * (double) std::max(hot_vmax, h_eps[2]);

    // Warmup + timed run
    hipEvent_t ev0, ev1, ev2;
    FOLD_CK(hipEventCreate(&ev0));
    FOLD_CK(hipEventCreate(&ev1));
    FOLD_CK(hipEventCreate(&ev2));

    FOLD_CK(fold_kv_route(cfg, d_x_g, d_zi8, d_zscale, d_zf32, d_mut, d_wo, nullptr, 0.0f,
                          root_id, M, T - 1, cfg.P, tree, radar, route, nullptr));
    FOLD_CK(fold_kv_decode(cfg, d_x_g, d_theta, d_wo, d_hot_k, d_hot_v, d_hot_pos, n_hot,
                           (double) h_eps[0], (double) h_eps[1], v_delta, cold, tree, route,
                           d_out_y, cert, nullptr));
    FOLD_CK(hipDeviceSynchronize());

    FOLD_CK(hipEventRecord(ev0));
    FOLD_CK(fold_kv_route(cfg, d_x_g, d_zi8, d_zscale, d_zf32, d_mut, d_wo, nullptr, 0.0f,
                          root_id, M, T - 1, cfg.P, tree, radar, route, nullptr));
    FOLD_CK(hipEventRecord(ev1));
    FOLD_CK(fold_kv_decode(cfg, d_x_g, d_theta, d_wo, d_hot_k, d_hot_v, d_hot_pos, n_hot,
                           (double) h_eps[0], (double) h_eps[1], v_delta, cold, tree, route,
                           d_out_y, cert, nullptr));
    FOLD_CK(hipEventRecord(ev2));
    FOLD_CK(hipEventSynchronize(ev2));

    float route_ms = 0.0f, dec_ms = 0.0f;
    FOLD_CK(hipEventElapsedTime(&route_ms, ev0, ev1));
    FOLD_CK(hipEventElapsedTime(&dec_ms, ev1, ev2));

    int32_t h_counts[4] = {};
    std::vector<float>  h_out_y((size_t) G * d);
    std::vector<double> h_kl(G), h_fpb(G);
    double h_labs = 0.0, h_lrel = 0.0, h_mkl = 0.0;
    FOLD_CK(hipMemcpy(h_counts, route.counts, 4 * sizeof(int32_t), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(h_out_y.data(), d_out_y, (size_t) G * d * sizeof(float), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(h_kl.data(),  cert.kl_upper_L,  (size_t) G * sizeof(double), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(h_fpb.data(), cert.fp_l2_bound, (size_t) G * sizeof(double), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(&h_labs, cert.layer_abs_l2,  sizeof(double), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(&h_lrel, cert.layer_rel_l2,  sizeof(double), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(&h_mkl,  cert.max_head_kl_L, sizeof(double), hipMemcpyDeviceToHost));

    int violations = 0;
    double max_true_err = 0.0;
    if (check_cpu_oracle) {
        for (int g = 0; g < G; ++g) {
            std::vector<double> logits(T);
            double mx = -INFINITY;
            for (int j = 0; j < T; ++j) {
                double dot = 0.0;
                for (int m = 0; m < d / 2; ++m) {
                    const double k0 = (double) __half2float(h_k0[(size_t) j * d + 2 * m]);
                    const double k1 = (double) __half2float(h_k0[(size_t) j * d + 2 * m + 1]);
                    const double ang = (double) j * h_theta[m];
                    const double cs = cos(ang), sn = sin(ang);
                    const double r0 = cs * k0 - sn * k1;
                    const double r1 = sn * k0 + cs * k1;
                    dot += (double) h_x_g[g * d + 2 * m] * r0 + (double) h_x_g[g * d + 2 * m + 1] * r1;
                }
                logits[j] = dot;
                if (dot > mx) mx = dot;
            }
            double zsum = 0.0;
            std::vector<double> y_ref(d, 0.0);
            for (int j = 0; j < T; ++j) {
                const double w = exp(logits[j] - mx);
                zsum += w;
                for (int c = 0; c < d; ++c) y_ref[c] += w * (double) __half2float(h_v[(size_t) j * d + c]);
            }
            double sq = 0.0;
            for (int c = 0; c < d; ++c) {
                const double diff = (double) h_out_y[g * d + c] - (y_ref[c] / zsum);
                sq += diff * diff;
            }
            const double err = sqrt(sq);
            max_true_err = std::max(max_true_err, err);
            if (err > h_fpb[g] + 1e-6) ++violations;
        }
    }

    printf("T=%5d M=%3d | sel=%2d bins=%3d nodes=%3d | route=%.3fms decode=%.3fms | max_KL_L=%.4f | layer_abs=%.4f rel=%.4f",
           T, M, h_counts[0], h_counts[1], h_counts[2], route_ms, dec_ms, h_mkl, h_labs, h_lrel);
    if (check_cpu_oracle) {
        printf(" | max_true_L2=%.5f violations=%d", max_true_err, violations);
    }
    printf("\n");

    FOLD_CK(hipEventDestroy(ev0)); FOLD_CK(hipEventDestroy(ev1)); FOLD_CK(hipEventDestroy(ev2));
    FOLD_CK(hipFree(d_theta)); FOLD_CK(hipFree(d_chunk_k)); FOLD_CK(hipFree(d_chunk_v)); FOLD_CK(hipFree(d_eps));
    FOLD_CK(hipFree(cold.k_codes)); FOLD_CK(hipFree(cold.k_low)); FOLD_CK(hipFree(cold.k_alpha));
    FOLD_CK(hipFree(cold.v_codes)); FOLD_CK(hipFree(cold.v_low)); FOLD_CK(hipFree(cold.v_alpha));
    FOLD_CK(hipFree(tree.k_min)); FOLD_CK(hipFree(tree.k_max)); FOLD_CK(hipFree(tree.sum_k)); FOLD_CK(hipFree(tree.sum_v));
    FOLD_CK(hipFree(tree.count)); FOLD_CK(hipFree(tree.tok_start)); FOLD_CK(hipFree(tree.chunk_start));
    FOLD_CK(hipFree(tree.left)); FOLD_CK(hipFree(tree.right)); FOLD_CK(hipFree(tree.leaf_ids));
    FOLD_CK(hipFree(radar.sketch_a_i8)); FOLD_CK(hipFree(radar.sketch_scale)); FOLD_CK(hipFree(radar.sketch_std));
    FOLD_CK(hipFree(d_x_g)); FOLD_CK(hipFree(d_zi8)); FOLD_CK(hipFree(d_zscale)); FOLD_CK(hipFree(d_zf32));
    FOLD_CK(hipFree(d_mut)); FOLD_CK(hipFree(d_wo)); FOLD_CK(hipFree(d_out_y));
    FOLD_CK(hipFree(d_hot_k)); FOLD_CK(hipFree(d_hot_v)); FOLD_CK(hipFree(d_hot_pos));
    FOLD_CK(hipFree(route.selected_chunks)); FOLD_CK(hipFree(route.bin_node_ids)); FOLD_CK(hipFree(route.counts));
    FOLD_CK(hipFree(cert.log_z_hat)); FOLD_CK(hipFree(cert.log_z_plus)); FOLD_CK(hipFree(cert.kl_upper_L));
    FOLD_CK(hipFree(cert.fp_l2_bound)); FOLD_CK(hipFree(cert.layer_abs_l2)); FOLD_CK(hipFree(cert.layer_rel_l2));
    FOLD_CK(hipFree(cert.max_head_kl_L));

    return violations == 0 ? 0 : 2;
}

int main() {
    printf("=== g9-fold-kv-test (MonoidFoldCache Fold-KV v3.1 gfx906 Wave64) ===\n");
    if (run_case(4096,  true)  != 0) return 1;
    if (run_case(32768, false) != 0) return 1;
    if (run_case(62000, false) != 0) return 1;
    printf("ALL PASSED\n");
    return 0;
}
