// Standalone GPU correctness & latency test for Fold-KV v5 on MI50 (gfx906).
// Build: cmake --build build --target g9-fold-kv-test
#include "fold_kv.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define FOLD_CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); \
    return 1; } } while (0)

using namespace g9;

static void apply_rope_host(std::vector<float> & v, int pos, int rope_dims, float rope_base) {
    const int half = rope_dims / 2;
    const float ts = powf(rope_base, -2.0f / (float) rope_dims);
    for (int i = 0; i < half; ++i) {
        const float th = (float) pos * powf(ts, (float) i);
        const float cs = cosf(th), sn = sinf(th);
        const float x0 = v[i], x1 = v[i + half];
        v[i]        = x0 * cs - x1 * sn;
        v[i + half] = x0 * sn + x1 * cs;
    }
}

int main(int argc, char ** argv) {
    const int n_kv      = (argc > 1) ? std::atoi(argv[1]) : 4096;
    // Optional second argument selects a prompt-depth percentile for a zone sweep.
    const int percent = argc > 2 ? std::atoi(argv[2]) : -1;
    if (n_kv < 773 || percent < -1 || percent > 99) return 2;
    const int needle_pos = percent < 0 ? n_kv/3 : int(int64_t(n_kv)*percent/100);
    printf("needle position %d of %d\n",needle_pos,n_kv);
    const int n_head    = 24;
    const int n_head_kv = 4;
    const int G         = n_head / n_head_kv;
    const int d         = 256;
    const int rope_dims = 64;
    const float rope_base = 10000000.0f;
    const float scale   = 1.0f / sqrtf((float) d);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<__half> h_K((size_t) n_kv * n_head_kv * d);
    std::vector<__half> h_V((size_t) n_kv * n_head_kv * d);
    std::vector<float>  h_q((size_t) n_head * d);

    std::vector<float> needle_k_pre(d), needle_v(d);
    for (int i = 0; i < d; ++i) {
        needle_k_pre[i] = nd(rng) * 3.0f;
        needle_v[i]     = (i % 2 == 0) ? 1.5f : -1.5f;
    }

    std::vector<float> tmp(d);
    for (int p = 0; p < n_kv; ++p) {
        for (int h = 0; h < n_head_kv; ++h) {
            if (p >= needle_pos && p < needle_pos + 8) {
                tmp = needle_k_pre;
            } else {
                for (int i = 0; i < d; ++i) tmp[i] = nd(rng);
            }
            apply_rope_host(tmp, p, rope_dims, rope_base);
            for (int i = 0; i < d; ++i) {
                h_K[((size_t) p * n_head_kv + h) * d + i] = __float2half(tmp[i]);
                h_V[((size_t) p * n_head_kv + h) * d + i] = __float2half((p >= needle_pos && p < needle_pos + 8) ? needle_v[i] : nd(rng));
            }
        }
    }

    // Align query with needle_k_pre
    for (int qh = 0; qh < n_head; ++qh) {
        tmp = needle_k_pre;
        apply_rope_host(tmp, n_kv - 1, rope_dims, rope_base);
        for (int i = 0; i < d; ++i) h_q[(size_t) qh * d + i] = tmp[i];
    }

    // Host dense FP16 reference for head 0
    std::vector<float> ref(d, 0.0f);
    {
        float mx = -INFINITY;
        std::vector<float> sc(n_kv);
        for (int p = 0; p < n_kv; ++p) {
            float dot = 0.0f;
            for (int i = 0; i < d; ++i) dot += h_q[i] * __half2float(h_K[((size_t) p * n_head_kv) * d + i]);
            sc[p] = dot * scale;
            mx = std::max(mx, sc[p]);
        }
        float sm = 0.0f;
        for (int p = 0; p < n_kv; ++p) { sc[p] = expf(sc[p] - mx); sm += sc[p]; }
        for (int p = 0; p < n_kv; ++p) {
            const float w = sc[p] / sm;
            for (int i = 0; i < d; ++i) ref[i] += w * __half2float(h_V[((size_t) p * n_head_kv) * d + i]);
        }
    }

    __half * d_K = nullptr, * d_V = nullptr;
    float  * d_q = nullptr, * d_out = nullptr;
    FOLD_CK(hipMalloc(&d_K, h_K.size() * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_V, h_V.size() * sizeof(__half)));
    FOLD_CK(hipMalloc(&d_q, h_q.size() * sizeof(float)));
    FOLD_CK(hipMalloc(&d_out, (size_t) n_head * d * sizeof(float)));
    FOLD_CK(hipMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__half), hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__half), hipMemcpyHostToDevice));
    FOLD_CK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));

    FoldKvCache cache;
    if (!cache.init(n_head, n_head_kv, d, n_kv + 256, rope_dims, rope_base)) {
        fprintf(stderr, "FoldKvCache::init failed\n");
        return 1;
    }
    cache.ingest(d_K, d_V, n_kv, nullptr);
    FOLD_CK(hipDeviceSynchronize());

    // Warmup + correctness check
    if (!cache.decode_attn(d_q, d_K, d_V, nullptr, d_out, n_kv, scale, nullptr)) {
        fprintf(stderr, "decode_attn returned false\n");
        return 1;
    }
    FOLD_CK(hipDeviceSynchronize());

    std::vector<float> h_out((size_t) n_head * d);
    FOLD_CK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), hipMemcpyDeviceToHost));

    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < d; ++i) {
        const double diff = (double) h_out[i] - (double) ref[i];
        err2 += diff * diff;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    const double rel_l2 = sqrt(err2 / std::max(ref2, 1e-12));

    // Benchmark 50 decode calls
    hipEvent_t ev0, ev1;
    FOLD_CK(hipEventCreate(&ev0));
    FOLD_CK(hipEventCreate(&ev1));
    FOLD_CK(hipEventRecord(ev0));
    const int iters = 50;
    for (int it = 0; it < iters; ++it) {
        cache.decode_attn(d_q, d_K, d_V, nullptr, d_out, n_kv, scale, nullptr);
    }
    FOLD_CK(hipEventRecord(ev1));
    FOLD_CK(hipEventSynchronize(ev1));
    float ms = 0.0f;
    FOLD_CK(hipEventElapsedTime(&ms, ev0, ev1));

    printf("Fold-KV v5 (n_kv=%d, H=%d/%d, d=%d, G=%d): rel_l2=%.5f, latency=%.3f ms/layer\n",
           n_kv, n_head, n_head_kv, d, G, rel_l2, ms / iters);

    FOLD_CK(hipEventDestroy(ev0));
    FOLD_CK(hipEventDestroy(ev1));
    FOLD_CK(hipFree(d_K));
    FOLD_CK(hipFree(d_V));
    FOLD_CK(hipFree(d_q));
    FOLD_CK(hipFree(d_out));
    return (rel_l2 < 0.15) ? 0 : 1;
}
