// Standalone GPU correctness & latency test for MonoidFoldCache (Fold-KV v3.1) on MI50 (gfx906),
// including an apples-to-apples split-K Dense FP16 FlashDecode baseline.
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

// ============================================================================
// Split-K Dense FP16 FlashDecode baseline (d = 128, 256 threads = 4 Wave64s)
// Stores post-RoPE FP16 K[T, d] and V[T, d] in HBM2 (standard FlashDecode layout).
// ============================================================================
static constexpr int FD_SPLIT_CH = 512;

__global__ void __launch_bounds__(256) k_dense_fp16_flashdecode_split(
    const float  * __restrict__ d_x_g,     // [G, 128] scaled post-RoPE query
    const __half * __restrict__ d_K,       // [T, 128] post-RoPE FP16 keys
    const __half * __restrict__ d_V,       // [T, 128] FP16 values
    int T,
    int n_splits,
    float * __restrict__ d_part_acc,       // [n_splits, G, 128]
    float * __restrict__ d_part_ml         // [n_splits, G, 2] -> {m, l}
) {
    constexpr int HD = 128;
    const int g   = blockIdx.x;
    const int sp  = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int key = tid >> 3;    // 0..31 (32 keys per step)
    const int p8  = tid & 7;     // 0..7  (8 lanes per key, 16 halves = 2 uint4s per lane)

    __shared__ float s_q[HD];
    __shared__ float s_sc[32];
    __shared__ float s_m_old;
    __shared__ float s_m_new;
    __shared__ float s_l_tot;
    __shared__ float s_v_part[2][HD]; // 2 halves of 128 threads accumulate V[0..15] and V[16..31]

    if (tid < HD) s_q[tid] = d_x_g[g * HD + tid];
    if (tid == 0) {
        s_m_old = -INFINITY;
        s_m_new = -INFINITY;
        s_l_tot = 0.0f;
    }
    __syncthreads();

    const int p0 = sp * FD_SPLIT_CH;
    const int p1 = min(T, p0 + FD_SPLIT_CH);

    // Each thread tid in [0..127] owns channel tid for keys [0..15]; [128..255] owns channel tid-128 for keys [16..31].
    const int v_half = tid >> 7;   // 0 or 1
    const int v_ch   = tid & 127;  // 0..127
    float acc = 0.0f;

    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        float dot = 0.0f;
        if (p < p1) {
            const uint4 * kr = reinterpret_cast<const uint4 *>(d_K + (size_t) p * HD);
            const uint4 w0 = kr[p8];
            const uint4 w1 = kr[p8 + 8];
            const __half2 * h0 = reinterpret_cast<const __half2 *>(&w0);
            const __half2 * h1 = reinterpret_cast<const __half2 *>(&w1);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f0 = __half22float2(h0[e]);
                const float2 f1 = __half22float2(h1[e]);
                const int i0 = p8 * 8 + 2 * e;
                const int i1 = (p8 + 8) * 8 + 2 * e;
                dot += s_q[i0] * f0.x + s_q[i0 + 1] * f0.y;
                dot += s_q[i1] * f1.x + s_q[i1 + 1] * f1.y;
            }
        }
        dot += __shfl_xor(dot, 1, 64);
        dot += __shfl_xor(dot, 2, 64);
        dot += __shfl_xor(dot, 4, 64);
        if (p8 == 0) s_sc[key] = (p < p1) ? dot : -INFINITY;
        __syncthreads();

        if (tid < 32) {
            float x = s_sc[tid];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = s_m_old;
            const float mn = fmaxf(mo, mx);
            const float e  = (x == -INFINITY) ? 0.0f : expf(x - mn);
            float sm = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor(sm, o, 64);
            s_sc[tid] = e;
            if (tid == 0) {
                const float rs = (mo == -INFINITY) ? 0.0f : expf(mo - mn);
                s_m_new = mn;
                s_l_tot = s_l_tot * rs + sm;
            }
        }
        __syncthreads();

        const float rs = (s_m_old == -INFINITY) ? 0.0f : expf(s_m_old - s_m_new);
        acc *= rs;
        const int k_start = v_half * 16;
        const int k_end   = min(16, max(0, p1 - (pb + k_start)));
        for (int k = 0; k < k_end; ++k) {
            const float w = s_sc[k_start + k];
            acc += w * __half2float(d_V[(size_t) (pb + k_start + k) * HD + v_ch]);
        }
        __syncthreads();
        if (tid == 0) s_m_old = s_m_new;
        __syncthreads();
    }

    s_v_part[v_half][v_ch] = acc;
    __syncthreads();

    if (tid < HD) {
        d_part_acc[((size_t) sp * gridDim.x + g) * HD + tid] = s_v_part[0][tid] + s_v_part[1][tid];
    }
    if (tid == 0) {
        d_part_ml[((size_t) sp * gridDim.x + g) * 2 + 0] = s_m_old;
        d_part_ml[((size_t) sp * gridDim.x + g) * 2 + 1] = s_l_tot;
    }
}

__global__ void __launch_bounds__(128) k_dense_fp16_flashdecode_combine(
    const float * __restrict__ d_part_acc,
    const float * __restrict__ d_part_ml,
    int G,
    int n_splits,
    float * __restrict__ d_out_y
) {
    constexpr int HD = 128;
    const int g = blockIdx.x;
    const int c = threadIdx.x;

    float m_all = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_all = fmaxf(m_all, d_part_ml[((size_t) sp * G + g) * 2 + 0]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ms = d_part_ml[((size_t) sp * G + g) * 2 + 0];
        const float ls = d_part_ml[((size_t) sp * G + g) * 2 + 1];
        if (ms > -INFINITY) {
            const float sc = expf(ms - m_all);
            l_all += ls * sc;
            acc   += d_part_acc[((size_t) sp * G + g) * HD + c] * sc;
        }
    }
    d_out_y[g * HD + c] = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
}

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
    cfg.post_rope_keys = false;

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

    // Generate smooth-drift low-frequency LLM-like keys (pre-RoPE + post-RoPE for dense baseline) and values
    std::vector<__half> h_k0((size_t) T * d);
    std::vector<__half> h_k_rot((size_t) T * d);
    std::vector<__half> h_v((size_t) T * d);
    for (int t = 0; t < T; ++t) {
        for (int m = 0; m < d / 2; ++m) {
            const float freq_w = 0.15f + 0.85f * (float) m / (float) (d / 2);
            const float k0 = nd(rng) * freq_w;
            const float k1 = nd(rng) * freq_w;
            h_k0[(size_t) t * d + 2 * m]     = __float2half(k0);
            h_k0[(size_t) t * d + 2 * m + 1] = __float2half(k1);
            const double ang = (double) t * h_theta[m];
            const double cs = cos(ang), sn = sin(ang);
            const float rk0 = (float) (cs * (double) __half2float(h_k0[(size_t) t * d + 2 * m]) - sn * (double) __half2float(h_k0[(size_t) t * d + 2 * m + 1]));
            const float rk1 = (float) (sn * (double) __half2float(h_k0[(size_t) t * d + 2 * m]) + cs * (double) __half2float(h_k0[(size_t) t * d + 2 * m + 1]));
            h_k_rot[(size_t) t * d + 2 * m]     = __float2half(rk0);
            h_k_rot[(size_t) t * d + 2 * m + 1] = __float2half(rk1);
            h_v[(size_t) t * d + 2 * m]     = __float2half(nd(rng) * 0.6f);
            h_v[(size_t) t * d + 2 * m + 1] = __float2half(nd(rng) * 0.6f);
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
    __half * d_dense_k = nullptr, * d_dense_v = nullptr;
    float  * d_eps = nullptr, * d_dense_out = nullptr, * d_fd_acc = nullptr, * d_fd_ml = nullptr;
    const int n_splits = (T + FD_SPLIT_CH - 1) / FD_SPLIT_CH;
    FOLD_CK(hipMalloc(&d_theta,     (size_t) (d / 2) * sizeof(double)));
    FOLD_CK(hipMalloc(&d_chunk_k,   (size_t) FOLD_CHUNK_SIZE * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_chunk_v,   (size_t) FOLD_CHUNK_SIZE * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_dense_k,   (size_t) T * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_dense_v,   (size_t) T * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_dense_out, (size_t) G * d * sizeof(float)));
    FOLD_CK(hipMalloc(&d_fd_acc,    (size_t) n_splits * G * d * sizeof(float)));
    FOLD_CK(hipMalloc(&d_fd_ml,     (size_t) n_splits * G * 2 * sizeof(float)));
    FOLD_CK(hipMalloc(&d_eps, 3 * sizeof(float)));
    FOLD_CK(hipMemset(d_eps, 0, 3 * sizeof(float)));
    FOLD_CK(hipMemcpy(d_theta,   h_theta.data(), (size_t) (d / 2) * sizeof(double), hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_dense_k, h_k_rot.data(), (size_t) T * d * sizeof(__half),   hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_dense_v, h_v.data(),     (size_t) T * d * sizeof(__half),   hipMemcpyHostToDevice));

    FoldColdArchiveView cold{};
    FOLD_CK(hipMalloc(&cold.k_codes, (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * words * sizeof(uint32_t)));
    FOLD_CK(hipMalloc(&cold.k_low,   (size_t) cfg.max_chunks * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&cold.k_alpha, (size_t) cfg.max_chunks * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&cold.v_codes, (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * words * sizeof(uint32_t)));
    FOLD_CK(hipMalloc(&cold.v_low,   (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * n_v_groups * sizeof(__half)));
    FOLD_CK(hipMalloc(&cold.v_alpha, (size_t) cfg.max_chunks * FOLD_CHUNK_SIZE * n_v_groups * sizeof(__half)));

    FoldTreeDeviceView tree{};
    FOLD_CK(hipMalloc(&tree.k_min,       (size_t) max_nodes * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&tree.k_max,       (size_t) max_nodes * d * sizeof(__half)));
    FOLD_CK(hipMalloc(&tree.sum_k,       (size_t) max_nodes * d * sizeof(double)));
    FOLD_CK(hipMalloc(&tree.sum_v,       (size_t) max_nodes * d * sizeof(double)));
    FOLD_CK(hipMalloc(&tree.count,       (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.tok_start,   (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.chunk_start, (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.left,        (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.right,       (size_t) max_nodes * sizeof(int32_t)));
    FOLD_CK(hipMalloc(&tree.leaf_ids,    (size_t) cfg.max_chunks * sizeof(int32_t)));

    for (int ci = 0; ci < M; ++ci) {
        const int ts = s + ci * cfg.C;
        FOLD_CK(hipMemcpy(d_chunk_k, h_k0.data() + (size_t) ts * d, (size_t) FOLD_CHUNK_SIZE * d * sizeof(__half), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(d_chunk_v, h_v.data()  + (size_t) ts * d, (size_t) FOLD_CHUNK_SIZE * d * sizeof(__half), hipMemcpyHostToDevice));
        FOLD_CK(fold_kv_pack_kivi3_leaf(d_chunk_k, d_chunk_v, d_theta, d, ci, ts, ci, cold, tree, d_eps, nullptr));
    }
    FOLD_CK(hipDeviceSynchronize());

    std::vector<__half>  h_kmin((size_t) max_nodes * d, __float2half(0.0f));
    std::vector<__half>  h_kmax((size_t) max_nodes * d, __float2half(0.0f));
    std::vector<double>  h_sumk((size_t) max_nodes * d, 0.0);
    std::vector<double>  h_sumv((size_t) max_nodes * d, 0.0);
    std::vector<int32_t> h_cnt(max_nodes, 0), h_ts(max_nodes, 0), h_cs(max_nodes, 0);
    std::vector<int32_t> h_left(max_nodes, -1), h_right(max_nodes, -1);

    if (M > 0) {
        FOLD_CK(hipMemcpy(h_kmin.data(), tree.k_min, (size_t) M * d * sizeof(__half), hipMemcpyDeviceToHost));
        FOLD_CK(hipMemcpy(h_kmax.data(), tree.k_max, (size_t) M * d * sizeof(__half), hipMemcpyDeviceToHost));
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
            const __half lmin = h_kmin[(size_t) l * d + c], rmin = h_kmin[(size_t) r * d + c];
            const __half lmax = h_kmax[(size_t) l * d + c], rmax = h_kmax[(size_t) r * d + c];
            h_kmin[(size_t) dst * d + c] = (__half2float(lmin) < __half2float(rmin)) ? lmin : rmin;
            h_kmax[(size_t) dst * d + c] = (__half2float(lmax) > __half2float(rmax)) ? lmax : rmax;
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
        FOLD_CK(hipMemcpy(tree.k_min + (size_t) M * d, h_kmin.data() + (size_t) M * d, n_new * d * sizeof(__half), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.k_max + (size_t) M * d, h_kmax.data() + (size_t) M * d, n_new * d * sizeof(__half), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.sum_k + (size_t) M * d, h_sumk.data() + (size_t) M * d, n_new * d * sizeof(double), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.sum_v + (size_t) M * d, h_sumv.data() + (size_t) M * d, n_new * d * sizeof(double), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.count + M,       h_cnt.data() + M,   n_new * sizeof(int32_t), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.tok_start + M,   h_ts.data() + M,    n_new * sizeof(int32_t), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.chunk_start + M, h_cs.data() + M,    n_new * sizeof(int32_t), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.left + M,        h_left.data() + M,  n_new * sizeof(int32_t), hipMemcpyHostToDevice));
        FOLD_CK(hipMemcpy(tree.right + M,       h_right.data() + M, n_new * sizeof(int32_t), hipMemcpyHostToDevice));
    }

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

    hipEvent_t ev0, ev1, ev2, ev3;
    FOLD_CK(hipEventCreate(&ev0));
    FOLD_CK(hipEventCreate(&ev1));
    FOLD_CK(hipEventCreate(&ev2));
    FOLD_CK(hipEventCreate(&ev3));

    // Warmup both Dense FP16 FlashDecode and Fold-KV
    for (int w = 0; w < 3; ++w) {
        hipLaunchKernelGGL(k_dense_fp16_flashdecode_split, dim3(G, n_splits), dim3(256), 0, 0,
                           d_x_g, d_dense_k, d_dense_v, T, n_splits, d_fd_acc, d_fd_ml);
        FOLD_CK(hipGetLastError());
        hipLaunchKernelGGL(k_dense_fp16_flashdecode_combine, dim3(G), dim3(128), 0, 0,
                           d_fd_acc, d_fd_ml, G, n_splits, d_dense_out);
        FOLD_CK(hipGetLastError());
        FOLD_CK(fold_kv_route(cfg, d_x_g, d_zi8, d_zscale, d_zf32, d_mut, d_wo, nullptr, 0.0f,
                              root_id, M, T - 1, cfg.P, tree, radar, route, nullptr));
        FOLD_CK(fold_kv_decode(cfg, d_x_g, d_theta, d_wo, d_hot_k, d_hot_v, d_hot_pos, n_hot,
                               (double) h_eps[0], (double) h_eps[1], v_delta, cold, tree, route,
                               d_out_y, cert, nullptr));
    }
    FOLD_CK(hipDeviceSynchronize());

    // Timed runs (average over ITERS)
    constexpr int ITERS = 20;
    FOLD_CK(hipEventRecord(ev0));
    for (int it = 0; it < ITERS; ++it) {
        hipLaunchKernelGGL(k_dense_fp16_flashdecode_split, dim3(G, n_splits), dim3(256), 0, 0,
                           d_x_g, d_dense_k, d_dense_v, T, n_splits, d_fd_acc, d_fd_ml);
        FOLD_CK(hipGetLastError());
        hipLaunchKernelGGL(k_dense_fp16_flashdecode_combine, dim3(G), dim3(128), 0, 0,
                           d_fd_acc, d_fd_ml, G, n_splits, d_dense_out);
        FOLD_CK(hipGetLastError());
    }
    FOLD_CK(hipEventRecord(ev1));
    for (int it = 0; it < ITERS; ++it) {
        FOLD_CK(fold_kv_route(cfg, d_x_g, d_zi8, d_zscale, d_zf32, d_mut, d_wo, nullptr, 0.0f,
                              root_id, M, T - 1, cfg.P, tree, radar, route, nullptr));
    }
    FOLD_CK(hipEventRecord(ev2));
    for (int it = 0; it < ITERS; ++it) {
        FOLD_CK(fold_kv_decode(cfg, d_x_g, d_theta, d_wo, d_hot_k, d_hot_v, d_hot_pos, n_hot,
                               (double) h_eps[0], (double) h_eps[1], v_delta, cold, tree, route,
                               d_out_y, cert, nullptr));
    }
    FOLD_CK(hipEventRecord(ev3));
    FOLD_CK(hipEventSynchronize(ev3));

    float dense_ms = 0.0f, route_ms = 0.0f, dec_ms = 0.0f;
    FOLD_CK(hipEventElapsedTime(&dense_ms, ev0, ev1));
    FOLD_CK(hipEventElapsedTime(&route_ms, ev1, ev2));
    FOLD_CK(hipEventElapsedTime(&dec_ms,   ev2, ev3));
    dense_ms /= (float) ITERS;
    route_ms /= (float) ITERS;
    dec_ms   /= (float) ITERS;
    const float fold_tot_ms = route_ms + dec_ms;
    const float speedup = fold_tot_ms > 0.0f ? (dense_ms / fold_tot_ms) : 0.0f;

    int32_t h_counts[4] = {};
    std::vector<float>  h_out_y((size_t) G * d), h_dense_y((size_t) G * d);
    std::vector<double> h_kl(G), h_fpb(G);
    double h_labs = 0.0, h_lrel = 0.0, h_mkl = 0.0;
    FOLD_CK(hipMemcpy(h_counts, route.counts, 4 * sizeof(int32_t), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(h_out_y.data(),   d_out_y,     (size_t) G * d * sizeof(float), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(h_dense_y.data(), d_dense_out, (size_t) G * d * sizeof(float), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(h_kl.data(),  cert.kl_upper_L,  (size_t) G * sizeof(double), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(h_fpb.data(), cert.fp_l2_bound, (size_t) G * sizeof(double), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(&h_labs, cert.layer_abs_l2,  sizeof(double), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(&h_lrel, cert.layer_rel_l2,  sizeof(double), hipMemcpyDeviceToHost));
    FOLD_CK(hipMemcpy(&h_mkl,  cert.max_head_kl_L, sizeof(double), hipMemcpyDeviceToHost));

    int violations = 0;
    double max_true_err = 0.0;
    double max_dense_err = 0.0;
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
            double sq_fold = 0.0, sq_dense = 0.0;
            for (int c = 0; c < d; ++c) {
                const double yr = y_ref[c] / zsum;
                const double df = (double) h_out_y[g * d + c] - yr;
                const double dd = (double) h_dense_y[g * d + c] - yr;
                sq_fold  += df * df;
                sq_dense += dd * dd;
            }
            const double err = sqrt(sq_fold);
            max_true_err  = std::max(max_true_err, err);
            max_dense_err = std::max(max_dense_err, sqrt(sq_dense));
            if (err > h_fpb[g] + 1e-6) ++violations;
        }
        if (max_dense_err > 1e-3) ++violations;
    }

    printf("T=%5d M=%3d | sel=%2d bins=%3d | dense_fp16=%.3fms | route=%.3fms decode=%.3fms total=%.3fms (%.2fx) | max_KL_L=%.4f",
           T, M, h_counts[0], h_counts[1], dense_ms, route_ms, dec_ms, fold_tot_ms, speedup, h_mkl);
    if (check_cpu_oracle) {
        printf(" | fold_L2=%.5f dense_L2=%.6f violations=%d", max_true_err, max_dense_err, violations);
    }
    printf("\n");

    FOLD_CK(hipEventDestroy(ev0)); FOLD_CK(hipEventDestroy(ev1)); FOLD_CK(hipEventDestroy(ev2)); FOLD_CK(hipEventDestroy(ev3));
    FOLD_CK(hipFree(d_theta)); FOLD_CK(hipFree(d_chunk_k)); FOLD_CK(hipFree(d_chunk_v)); FOLD_CK(hipFree(d_eps));
    FOLD_CK(hipFree(d_dense_k)); FOLD_CK(hipFree(d_dense_v)); FOLD_CK(hipFree(d_dense_out));
    FOLD_CK(hipFree(d_fd_acc)); FOLD_CK(hipFree(d_fd_ml));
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
    printf("=== g9-fold-kv-test (MonoidFoldCache Fold-KV v3.1 vs Dense FP16 FlashDecode, gfx906) ===\n");
    if (run_case(4096,  true)  != 0) return 1;
    if (run_case(32768, false) != 0) return 1;
    if (run_case(62000, false) != 0) return 1;
    printf("ALL PASSED\n");
    return 0;
}
