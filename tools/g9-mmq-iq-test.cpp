// The prompt kernels of src/kernels/mmq_iq.hip against the items kernels on random weights: the same rows to rounding, whatever
// the item's length, and the time of a layer's worth of rows. No model needed.
#include "device.h"
#include "ggml.h"
#include "mmq_iq.h"
#include "mv.h"
#include "repack.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace g9;

static bool test(ggml_type t, int K, int N, int experts, int tokens, int top, hipStream_t s) {
    std::mt19937 rng(7u * t + K);
    const size_t bs = ggml_type_size(t), rb = ggml_row_size(t, K);
    std::vector<uint8_t> raw(rb * N * experts);
    for (auto & b : raw) b = (uint8_t) rng();   // every pattern is a legal block of these types, but for the scale
    for (size_t b = 0; b < raw.size(); b += bs) {
        const uint16_t d = ggml_fp32_to_fp16(0.001f + 0.00001f * (rng() % 1000));
        memcpy(&raw[b], &d, 2);
    }
    const V4Layout L = v4_layout(t, K, N, experts);
    std::vector<uint8_t> packed(L.bytes);
    v4_pack(L, raw.data(), packed.data());
    DevBuf w(L.bytes);
    G9_CK(hipMemcpy(w.p, packed.data(), L.bytes, hipMemcpyHostToDevice));
    const DevMat W{L, w.as<uint8_t>()};

    const int items = tokens * top, room = items + 7 * experts;
    std::vector<int> id(items);
    for (int i = 0; i < tokens; ++i)   // distinct experts for a token, some experts far more often than others
        for (int j = 0; j < top; ++j)
            for (bool again = true; again;) {
                id[i * top + j] = std::min<int>(experts - 1, int(experts * std::pow((rng() % 10000) / 10000.0, 1.5)));
                again = std::find(&id[i * top], &id[i * top + j], id[i * top + j]) != &id[i * top + j];
            }
    std::vector<float> x((size_t) tokens * K);
    std::normal_distribution<float> nd;
    for (auto & v : x) v = nd(rng);
    DevBuf ids(items * 4), dx(x.size() * 4), q((size_t) tokens * q8_bytes(K)), gathered((size_t) room * q8_bytes(K));
    DevBuf perm(items * 4), src(room * 4), up(room * 8), down(room * 8), total(12), out((size_t) room * N * 4);
    G9_CK(hipMemcpy(ids.p, id.data(), items * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), q.p, K, tokens, s);

    std::vector<float> rows[2];
    double us[2];
    int n[3], width[2];
    for (int fast = 0; fast < 2; ++fast) {
        const auto e = expert_items(W, fast);
        width[fast] = e.width;
        if (!e.width || e.mmq != bool(fast)) { printf("%s K=%d N=%d: no kernel\n", ggml_type_name(t), K, N); return false; }
        group_rows(ids.as<int>(), items, top, experts, e, e, perm.as<int>(), src.as<int>(), up.as<int>(), down.as<int>(), total.as<int>(), s);
        G9_CK(hipStreamSynchronize(s));
        G9_CK(hipMemcpy(n, total.p, 12, hipMemcpyDeviceToHost));
        if (n[0] < items || n[0] > room || n[1] != n[2]) { printf("bad totals %d %d %d\n", n[0], n[1], n[2]); return false; }
        gather_rows(src.as<int>(), q.p, gathered.p, K / 32 * 9, n[0], s);
        us[fast] = 1e30;
        for (int r = 0; r < 12; ++r) {
            G9_CK(hipStreamSynchronize(s));
            const auto a = std::chrono::steady_clock::now();
            if (!run_expert_items(W, e, up.as<int>(), n[1], gathered.p, K / 32, out.as<float>(), N, s)) return false;
            G9_CK(hipStreamSynchronize(s));
            us[fast] = std::min(us[fast], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
        }
        std::vector<float> all((size_t) n[0] * N);
        std::vector<int> where(items);
        G9_CK(hipMemcpy(all.data(), out.p, all.size() * 4, hipMemcpyDeviceToHost));
        G9_CK(hipMemcpy(where.data(), perm.p, items * 4, hipMemcpyDeviceToHost));
        rows[fast].resize((size_t) items * N);
        for (int i = 0; i < items; ++i) memcpy(&rows[fast][(size_t) i * N], &all[(size_t) where[i] * N], N * 4);
    }
    // both against the exact sum: the weights as ggml's CPU code expands them, the packed activations, in double
    std::vector<uint8_t> packed_x((size_t) tokens * q8_bytes(K));
    G9_CK(hipMemcpy(packed_x.data(), q.p, packed_x.size(), hipMemcpyDeviceToHost));
    std::vector<float> weights(K);
    double error[2] = {}, scale = 0, apart = 0;
    for (int i = 0; i < items; i += std::max(1, items / 97))
        for (int r = 0; r < N; r += std::max(1, N / 61)) {
            ggml_get_type_traits(t)->to_float(&raw[((size_t) id[i] * N + r) * rb], weights.data(), K);
            const uint8_t * a = &packed_x[(size_t) (i / top) * q8_bytes(K)];
            double sum = 0;
            for (int b = 0; b < K / 32; ++b, a += 36) {
                uint16_t h;
                memcpy(&h, a, 2);
                double part = 0;
                for (int j = 0; j < 32; ++j) part += (double) weights[32 * b + j] * (int8_t) a[4 + j];
                sum += part * ggml_fp16_to_fp32(h);
            }
            scale = std::max(scale, std::fabs(sum));
            for (int f = 0; f < 2; ++f) error[f] = std::max(error[f], std::fabs(rows[f][(size_t) i * N + r] - sum));
        }
    size_t same = 0;
    for (size_t i = 0; i < rows[0].size(); ++i) {
        apart = std::max<double>(apart, std::fabs((double) rows[0][i] - rows[1][i]));
        same += rows[0][i] == rows[1][i];
    }
    // the prompt kernel: single-precision rounding from the exact sum in the sample, and no row anywhere further from the items
    // kernel than the two errors allow
    const bool ok = scale > 0 && std::isfinite(apart) && error[1] <= 2e-6 * scale && apart <= 4 * (error[0] + error[1]) + 2e-6 * scale;
    printf("%-8s K=%-5d N=%-5d %5d rows: items of %d %8.0f us, prompt kernel of %d %8.0f us, x%.2f; error %.1e and %.1e of the largest value, %.1e apart, %.1f %% identical  %s\n",
           ggml_type_name(t), K, N, items, width[0], us[0], width[1], us[1], us[0] / us[1], error[0] / scale, error[1] / scale, apart / scale, 100.0 * same / rows[0].size(), ok ? "ok" : "FAIL");
    return ok;
}

int main() {
    mv_set_multi(true);
    hipStream_t s;
    G9_CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    bool ok = test(GGML_TYPE_IQ4_NL, 2688, 1856, 128, 512, 6, s);   // Cascade-3's experts
    ok &= test(GGML_TYPE_IQ4_NL, 1856, 2688, 128, 512, 6, s);
    ok &= test(GGML_TYPE_IQ4_NL, 96, 320, 16, 100, 3, s);           // an odd number of blocks
    ok &= test(GGML_TYPE_IQ4_NL, 1152, 2304, 128, 512, 8, s);       // Inkling's
    ok &= test(GGML_TYPE_Q2_0, 1152, 2304, 128, 512, 8, s);
    for (auto t : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S})
        ok &= test(t, 2304, 2304, 128, 512, 8, s);
    for (auto t : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
        ok &= test(t, 768, 4096, 128, 128, 10, s);                  // NemoChonk's, with fewer experts
        ok &= test(t, 4096, 768, 128, 128, 10, s);
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
